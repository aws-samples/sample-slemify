// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

package cmd

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/s3"

	"github.com/aws-samples/sample-slemify/pkg/build"
	"github.com/aws-samples/sample-slemify/pkg/config"
	"github.com/aws-samples/sample-slemify/pkg/data"
	"github.com/aws-samples/sample-slemify/pkg/k8s"
	"github.com/aws-samples/sample-slemify/pkg/pipeline"
	"github.com/aws-samples/sample-slemify/pkg/serving"
	"github.com/aws-samples/sample-slemify/pkg/training"
	"github.com/spf13/cobra"
)

// autoModeNodeClass is the eks.amazonaws.com NodeClass the NodePool references on
// EKS Auto Mode. Auto Mode owns the NodeClass (AMI, storage, networking), so
// Slemify does not create one there; it points at the cluster's.
var autoModeNodeClass string

var deployCmd = &cobra.Command{
	Use:   "deploy",
	Short: "Run the full pipeline: data → training → quantize → serving",
	RunE: func(cmd *cobra.Command, args []string) error {
		stage, _ := cmd.Flags().GetString("stage")
		dryRun, _ := cmd.Flags().GetBool("dry-run")
		ctx := cmd.Context()

		cfg, warnings, err := config.Load(cfgFile)
		if err != nil {
			return fmt.Errorf("failed to load config: %w", err)
		}
		for _, w := range warnings {
			fmt.Printf("⚠ Warning: %s\n", w)
		}
		if errs := config.Validate(cfg); len(errs) > 0 {
			for _, e := range errs {
				fmt.Printf("  ✗ %s: %s\n", e.Field, e.Message)
			}
			return fmt.Errorf("config has %d validation error(s)", len(errs))
		}

		return deploySingleExpert(ctx, cmd, cfg, stage, dryRun)
	},
}

func deploySingleExpert(ctx context.Context, cmd *cobra.Command, cfg *config.ExpertConfig, stage string, dryRun bool) error {
	sized := config.AutoSizeForTask(cfg.Model, cfg.Data, cfg.Training, cfg.Project.Task)

	// Load output token stats from S3 (written by data pipeline)
	// These drive max_tokens and reasoning_budget for inference
	if !dryRun {
		if stats, err := loadOutputStats(ctx, cfg); err == nil {
			sized.MaxOutputTokens = stats.P95 + stats.P95/5 // p95 + 20% headroom
			if cfg.Project.IsFreeForm() {
				sized.ReasoningBudget = stats.Avg / 2
			}
		}
	}

	// Load persisted state from S3 (enables resume after crashes). A dry run
	// touches nothing: it neither reads nor writes the persisted state, so it
	// cannot leave a "completed" record behind that a later real deploy skips.
	state := pipeline.NewState(cfg.Project.Name)
	var store *pipeline.StateStore
	if !dryRun {
		if s, err := pipeline.NewStateStore(ctx, cfg.Data.Bucket); err == nil {
			store = s
			if loaded, err := store.Load(ctx, cfg.Project.Name); err == nil && loaded != nil {
				state = loaded
			}
		}
	}

	runner := pipeline.NewRunner(cfg.Project.Name, state)
	if store != nil {
		runner.SetStateStore(store)
	}

	hashes, err := stageInputHashes(cfg, sized)
	if err != nil {
		return err
	}
	runner.SetInputHashes(hashes)

	pc := pipeline.NewPipelineContext()
	if awsCfg, err := awsconfig.LoadDefaultConfig(ctx); err == nil {
		pc.Region = awsCfg.Region
	}

	// Set image registry for all stages
	// Auto-detect ECR registry from AWS account when not explicitly set
	if imageRegistry == "" && !dryRun {
		ecrMgr, err := build.NewECRManager(ctx)
		if err == nil {
			imageRegistry = ecrMgr.RegistryURL() + "/slemify"
			fmt.Printf("Auto-detected ECR registry: %s\n", imageRegistry)
		} else {
			return fmt.Errorf("no --image-registry specified and ECR auto-detection failed: %w", err)
		}
	}
	if imageRegistry != "" {
		// ECR repos are under slemify/ prefix (e.g., 123456.dkr.ecr.../slemify/data-pipeline)
		if !strings.HasSuffix(imageRegistry, "/slemify") && strings.Contains(imageRegistry, ".ecr.") {
			imageRegistry = imageRegistry + "/slemify"
		}
		pc.Registry = imageRegistry
	}

	var client *k8s.Client
	if !dryRun {
		var err error
		client, err = k8s.NewClient(kubeconfig, namespace)
		if err != nil {
			return fmt.Errorf("connecting to the Kubernetes cluster: %w\n\n"+
				"If you intended a dry run, pass --dry-run explicitly. A connectivity "+
				"failure is now a hard error rather than an implicit dry run: the state "+
				"store and ECR auto-detection above are gated on the --dry-run flag, not "+
				"on cluster reachability, so they already ran as if this were a real "+
				"deploy. Silently downgrading to dry-run here used to leave real "+
				"stage-completion markers in S3 that a later real deploy would then skip", err)
		}
	}

	if !dryRun {
		if err := setupClusterInfrastructure(ctx, client, cfg, sized, pc); err != nil {
			return err
		}
		if cfg.Project.IsGeneration() {
			// Generation is served stock: no synthetic-data step, no fine-tuning.
			// DATA is a no-op; the convert stage downloads the base, converts to
			// GGUF, and quantizes it on CPU.
			runner.RegisterStage(pipeline.StageData, func(ctx context.Context) ([]string, error) { return nil, nil })
		} else {
			runner.RegisterStage(pipeline.StageData, data.Stage(client, cfg, namespace, pc))
		}
		if cfg.Project.IsEncoderHead() || cfg.Project.IsEmbedding() {
			// Encoder family (classification/scoring/embedding): train on CPU
			// (frozen-head fit or contrastive fine-tune) and export ONNX. No GPU,
			// no GGUF quantize.
			runner.RegisterStage(pipeline.StageTraining, training.ClassifierStage(client, cfg, namespace, pc))
			runner.RegisterStage(pipeline.StageQuantize, func(ctx context.Context) ([]string, error) { return nil, nil })
			runner.RegisterStage(pipeline.StageServing, serving.Stage(client, cfg, sized, namespace, pc))
		} else {
			// Generation: CPU convert (download base -> GGUF -> quantize -> S3).
			// No fine-tuning. Quantize is a no-op (folded into convert); serving
			// reads the GGUF from S3 unchanged.
			runner.RegisterStage(pipeline.StageTraining, training.ConvertStage(client, cfg, sized, namespace, pc))
			runner.RegisterStage(pipeline.StageQuantize, func(ctx context.Context) ([]string, error) { return nil, nil })
			runner.RegisterStage(pipeline.StageServing, serving.Stage(client, cfg, sized, namespace, pc))
		}
	} else {
		fmt.Printf("Dry run: showing what would be deployed without connecting to a cluster\n\n")
		registerDryRunStages(runner, cfg, sized, pc)
	}

	fmt.Printf("Deploying %s (%s)\n", cfg.Project.Name, cfg.Project.Domain)
	modelLabel := cfg.Model.Base
	if modelLabel == "" {
		// Extraction (feature tagger) has no base encoder.
		modelLabel = "feature token tagger"
	}
	fmt.Printf("Model: %s → %s (training) → %s (inference)\n",
		modelLabel, sized.TrainingInstance, sized.InferenceInstance)
	fmt.Printf("Namespace: %s\n\n", namespace)

	var startStage pipeline.Stage
	if stage != "" {
		var err error
		startStage, err = pipeline.ParseStage(stage)
		if err != nil {
			return err
		}
	}

	noWait, _ := cmd.Flags().GetBool("no-wait")
	if noWait {
		if startStage == "" {
			return fmt.Errorf("--no-wait requires --stage to specify which stage to submit")
		}
		pc.NoWait = true
		runner.SetNoWait(true)
	}
	until, _ := cmd.Flags().GetString("until")
	var stopAfter pipeline.Stage
	if until != "" {
		var err error
		stopAfter, err = pipeline.ParseStage(until)
		if err != nil {
			return err
		}
		if startStage != "" && pipeline.StageIndex(stopAfter) < pipeline.StageIndex(startStage) {
			return fmt.Errorf("--until %s comes before --stage %s", until, stage)
		}
		runner.SetStopAfter(stopAfter)
	}

	if err := runner.Run(ctx, startStage); err != nil {
		return err
	}
	if stopAfter != "" && stopAfter != pipeline.StageServing {
		next := pipeline.StageOrder[pipeline.StageIndex(stopAfter)+1]
		fmt.Printf("\n✅ %s prepared through the %s stage. Continue with:\n", cfg.Project.Name, stopAfter)
		fmt.Printf("   slemify deploy --config <expert.yaml> --stage %s\n", strings.ToLower(string(next)))
		return nil
	}

	if noWait {
		fmt.Printf("\n📤 Stage %s submitted. Check progress with:\n", startStage)
		fmt.Printf("   slemify status %s\n", cfg.Project.Name)
		if startStage == pipeline.StageTraining {
			fmt.Println("When TRAINING shows completed, run slemify deploy to serve it.")
		}
		return nil
	}

	fmt.Printf("\n✅ %s deployed successfully\n", cfg.Project.Name)
	fmt.Printf("   Inference:     %s-inference.%s.svc.cluster.local:8080\n", cfg.Project.Name, namespace)
	// The model line is task-aware: only generation produces a quantized GGUF.
	// Encoder-head/embedding serve ONNX on CPU; extraction is a feature tagger
	// with no encoder at all.
	switch {
	case cfg.Project.IsExtraction():
		fmt.Printf("   Model:         feature token tagger → %s (CPU, no encoder)\n", sized.InferenceInstance)
	case cfg.Project.IsEmbedding():
		fmt.Printf("   Model:         %s → %s (tuned encoder, ONNX, CPU)\n", cfg.Model.Base, sized.InferenceInstance)
	case cfg.Project.IsEncoderHead():
		fmt.Printf("   Model:         %s → %s (encoder + %s head, ONNX, CPU)\n", cfg.Model.Base, sized.InferenceInstance, cfg.Model.HeadType())
	default:
		fmt.Printf("   Model:         %s → %s (%s GGUF)\n", cfg.Model.Base, sized.InferenceInstance, cfg.Model.QuantizeLabel())
	}
	fmt.Printf("\n   Next: slemify analyze --config %s\n", cfgFile)
	return nil
}

// setupClusterInfrastructure creates the namespace, Pod Identity, the CPU
// NodePools (for EKS Auto Mode or self-managed Karpenter, whichever the cluster
// runs), and detects CSI driver availability.
func setupClusterInfrastructure(ctx context.Context, client *k8s.Client, cfg *config.ExpertConfig, sized config.SizedConfig, pc *pipeline.PipelineContext) error {
	if err := client.EnsureNamespace(ctx); err != nil {
		return fmt.Errorf("creating namespace %s: %w", namespace, err)
	}

	fmt.Println("Verifying S3 bucket encryption...")
	if err := client.EnsureBucketEncryption(ctx, cfg.Data.Bucket); err != nil {
		fmt.Printf("  ⚠ Could not verify bucket encryption: %v\n", err)
		fmt.Println("  Ensure server-side encryption is enabled on your bucket.")
	} else {
		fmt.Println("  S3 bucket encryption verified")
	}
	fmt.Println()

	fmt.Println("Setting up Pod Identity...")
	clusterName, err := k8s.DetectClusterName(kubeconfig)
	if err != nil {
		return fmt.Errorf("detecting cluster name: %w", err)
	}
	nodeRole := client.DetectNodeRole(ctx, clusterName)
	podID, err := client.EnsurePodIdentity(ctx, clusterName, cfg.Data.Bucket, cfg.Project.Name)
	if err != nil {
		return fmt.Errorf("setting up Pod Identity: %w", err)
	}
	pc.ServiceAccount = podID.ServiceAccountName
	fmt.Println()

	// Who provisions nodes decides what Slemify creates. Both self-managed
	// Karpenter and EKS Auto Mode take karpenter.sh/v1 NodePools; only Karpenter
	// needs Slemify's own EC2NodeClass. Three pools either way: the newest
	// instance generation (weight 100), the one before it (weight 75), and the
	// two before that (weight 50), so the provisioner reaches for the newest
	// silicon first and still launches when that generation has no capacity or
	// is not offered in the Region.
	var opts serving.NodePoolOptions
	if client.IsAutoMode(ctx) {
		fmt.Println("Setting up NodePools (EKS Auto Mode)...")
		nodeClass := autoModeNodeClass
		if !client.AutoModeNodeClassExists(ctx, nodeClass) {
			return fmt.Errorf("EKS Auto Mode detected but NodeClass %q not found; "+
				"set --auto-mode-nodeclass to an existing eks.amazonaws.com NodeClass", nodeClass)
		}
		opts = serving.NodePoolOptions{Provisioner: serving.ProvisionerAutoMode, NodeClassName: nodeClass}
		fmt.Printf("  Pools reference NodeClass %s (AWS-managed AMI and lifecycle)\n", nodeClass)
	} else {
		fmt.Println("Setting up NodePools (Karpenter)...")
		opts = serving.NodePoolOptions{Provisioner: serving.ProvisionerKarpenter}
		slmNodeClass := serving.SLMEC2NodeClassManifest(clusterName, nodeRole, cfg.Project.Name)
		if err := client.ApplyYAML(ctx, []byte(slmNodeClass)); err != nil {
			return fmt.Errorf("applying slemify-slm EC2NodeClass: %w", err)
		}
	}
	for _, doc := range pipeline.SplitYAMLDocs(serving.SLMNodePoolManifests(sized, opts)) {
		if err := client.ApplyYAML(ctx, []byte(doc)); err != nil {
			return fmt.Errorf("applying NodePool: %w", err)
		}
	}
	fmt.Println("  NodePools applied: slemify-slm (gen 9, preferred), slemify-slm-previous (gen 8), slemify-slm-fallback (gen 6-7)")
	fmt.Println()

	fmt.Println("Checking Mountpoint for S3 CSI driver...")
	if client.IsMountpointCSIEnabled(ctx) {
		pc.UseS3Mount = true
		fmt.Println("  Mountpoint CSI driver detected: models will be mounted directly from S3")
		fmt.Println("  (no init container download, llama.cpp reads via mmap)")
	} else {
		pc.UseS3Mount = false
		fmt.Println("  Mountpoint CSI driver not found: models will be downloaded via init container")
		fmt.Println("  Install it for faster pod startup: https://docs.aws.amazon.com/eks/latest/userguide/s3-csi-create.html")
	}
	fmt.Println()
	return nil
}

func registerDryRunStages(runner *pipeline.Runner, cfg *config.ExpertConfig, sized config.SizedConfig, pc *pipeline.PipelineContext) {
	if cfg.Project.IsGeneration() {
		// Generation is served stock: no synthetic-data step, no fine-tuning.
		runner.RegisterStage(pipeline.StageData, func(ctx context.Context) ([]string, error) {
			fmt.Printf("  Data: n/a (generation is served stock; no synthetic data)\n")
			return nil, nil
		})
	} else {
		runner.RegisterStage(pipeline.StageData, func(ctx context.Context) ([]string, error) {
			fmt.Printf("  Bucket: s3://%s/%s\n", cfg.Data.Bucket, cfg.Data.Path)
			fmt.Printf("  Sources: %d\n", len(cfg.Data.Sources))
			fmt.Printf("  Synthetic: %d pairs via %s\n", cfg.Data.Synthetic.Pairs, cfg.Data.Synthetic.Model)
			return []string{
				fmt.Sprintf("s3://%s/%s/processed/train.jsonl", cfg.Data.Bucket, cfg.Project.Name),
				fmt.Sprintf("s3://%s/%s/processed/eval.jsonl", cfg.Data.Bucket, cfg.Project.Name),
			}, nil
		})
	}

	if cfg.Project.IsEncoderHead() || cfg.Project.IsEmbedding() {
		// Encoder family (classification/scoring/embedding): CPU training + ONNX,
		// no GPU, no GGUF quantization.
		runner.RegisterStage(pipeline.StageTraining, func(ctx context.Context) ([]string, error) {
			if cfg.Project.IsExtraction() {
				fmt.Printf("  Tagger: feature-based token classifier (CPU, no encoder)\n")
				fmt.Printf("  Engine: encoder-head family (CPU, no GPU)\n")
			} else {
				fmt.Printf("  Encoder: %s (managed TEI, CPU)\n", cfg.Model.Base)
				fmt.Printf("  Head: %s\n", cfg.Model.HeadType())
				fmt.Printf("  Engine: encoder-head (CPU, no GPU)\n")
			}
			return []string{
				fmt.Sprintf("s3://%s/models/%s/head.json", cfg.Data.Bucket, cfg.Project.Name),
			}, nil
		})
		runner.RegisterStage(pipeline.StageQuantize, func(ctx context.Context) ([]string, error) {
			fmt.Printf("  Quantization: n/a (encoder-head model)\n")
			return nil, nil
		})
		runner.RegisterStage(pipeline.StageServing, func(ctx context.Context) ([]string, error) {
			fmt.Printf("  Instance: %s\n", sized.InferenceInstance)
			fmt.Printf("  Encoder + classifier head served on CPU\n")
			return []string{
				fmt.Sprintf("%s-inference.%s.svc.cluster.local:8080", cfg.Project.Name, namespace),
			}, nil
		})
		return
	}

	runner.RegisterStage(pipeline.StageTraining, func(ctx context.Context) ([]string, error) {
		fmt.Printf("  Base model: %s\n", cfg.Model.Base)
		fmt.Printf("  Engine: download base -> convert to GGUF -> quantize (CPU, no GPU, no fine-tuning)\n")
		fmt.Printf("  Instance: %s\n", sized.TrainingInstance)
		fmt.Printf("  Quantization: %s\n", cfg.Model.QuantizeLabel())
		fmt.Printf("  Memory: %s, Ephemeral storage: %s\n", sized.ConvertMemory, sized.ConvertEphemeralStorage)
		return []string{
			fmt.Sprintf("s3://%s/models/%s/%s", cfg.Data.Bucket, cfg.Project.Name, cfg.Model.GGUFFilename()),
		}, nil
	})
	runner.RegisterStage(pipeline.StageQuantize, func(ctx context.Context) ([]string, error) {
		fmt.Printf("  Quantization: %s (folded into the convert stage)\n", cfg.Model.QuantizeLabel())
		return []string{
			fmt.Sprintf("s3://%s/models/%s/%s", cfg.Data.Bucket, cfg.Project.Name, cfg.Model.GGUFFilename()),
		}, nil
	})
	runner.RegisterStage(pipeline.StageServing, func(ctx context.Context) ([]string, error) {
		m := serving.GenerateInferenceManifests(cfg, sized, namespace, pc)
		fmt.Printf("  Instance: %s\n", sized.InferenceInstance)
		fmt.Printf("  Deployment: %s\n", m.Deployment.Name)
		fmt.Printf("  Service: %s (ClusterIP:8080)\n", m.Service.Name)
		fmt.Printf("  PDB: minAvailable=1\n")
		fmt.Printf("  Metrics: /metrics (Prometheus-compatible)\n")
		return []string{
			fmt.Sprintf("%s-inference.%s.svc.cluster.local:8080", cfg.Project.Name, namespace),
		}, nil
	})
}

func init() {
	deployCmd.Flags().String("stage", "", "Start from a specific stage (data, training, quantize, serving)")
	deployCmd.Flags().String("until", "", "Stop after this stage completes (data, training, quantize); later stages are left for a later run")
	deployCmd.Flags().Bool("dry-run", false, "Show what would be deployed without connecting to a cluster")
	deployCmd.Flags().StringVar(&autoModeNodeClass, "auto-mode-nodeclass", "default",
		"On EKS Auto Mode, the existing eks.amazonaws.com NodeClass the slemify-slm NodePool references")
	deployCmd.Flags().Bool("no-wait", false, "Submit the stage and exit without waiting for completion (use with --stage)")
	rootCmd.AddCommand(deployCmd)
}

// outputStats holds token statistics from the data pipeline.
type outputStats struct {
	Max int `json:"max_output_tokens"`
	Avg int `json:"avg_output_tokens"`
	P95 int `json:"p95_output_tokens"`
}

// loadOutputStats reads output_stats.json from S3 (written by data pipeline).
func loadOutputStats(ctx context.Context, cfg *config.ExpertConfig) (*outputStats, error) {
	key := fmt.Sprintf("%s/processed/output_stats.json", cfg.Project.Name)

	awsCfg, err := awsconfig.LoadDefaultConfig(ctx)
	if err != nil {
		return nil, err
	}
	s3Client := s3.NewFromConfig(awsCfg)
	result, err := s3Client.GetObject(ctx, &s3.GetObjectInput{
		Bucket: &cfg.Data.Bucket,
		Key:    &key,
	})
	if err != nil {
		return nil, err
	}
	defer result.Body.Close()

	var stats outputStats
	if err := json.NewDecoder(result.Body).Decode(&stats); err != nil {
		return nil, err
	}
	fmt.Printf("Output stats from data: max=%d, avg=%d, p95=%d tokens\n", stats.Max, stats.Avg, stats.P95)
	return &stats, nil
}

// stageInputHashes returns the input hash of each pipeline stage, computed
// from the config sections that stage reads. The runner skips a completed
// stage only when its stored hash matches. A later stage also re-runs when an
// earlier one produced new artifacts, so each hash covers only its own inputs.
//
// The config has no serving section: the serving values come from the
// autosizer (sized), so SERVING hashes those together with the project and
// report config. TRAINING also hashes project and data, because the autosizer
// derives the training values from them, and in generation mode DATA returns
// no artifacts that would force TRAINING to run again.
// QUANTIZE reads model.quantize, so it hashes the model section. Today the
// QUANTIZE stage returns no artifacts, so it is never skipped and its hash
// has no effect; it is kept so the stage is covered if that changes.
func stageInputHashes(cfg *config.ExpertConfig, sized config.SizedConfig) (map[pipeline.Stage]string, error) {
	// MaxOutputTokens and ReasoningBudget come from output_stats.json in S3,
	// not from the config, and fall back to 0 when the read fails. Leave them
	// out of the hash, so a missing or unreadable stats file does not redeploy
	// SERVING. New stats come with new data, and a DATA run already re-runs
	// SERVING.
	servingSized := sized
	servingSized.MaxOutputTokens = 0
	servingSized.ReasoningBudget = 0
	sections := map[pipeline.Stage][]any{
		pipeline.StageData:     {cfg.Project, cfg.Data},
		pipeline.StageTraining: {cfg.Project, cfg.Data, cfg.Model, cfg.Training},
		pipeline.StageQuantize: {cfg.Model},
		pipeline.StageServing:  {cfg.Project, servingSized, cfg.Report},
	}
	hashes := make(map[pipeline.Stage]string, len(sections))
	for stage, parts := range sections {
		h, err := config.InputHash(parts...)
		if err != nil {
			return nil, fmt.Errorf("hashing %s inputs: %w", stage, err)
		}
		hashes[stage] = h
	}
	return hashes, nil
}
