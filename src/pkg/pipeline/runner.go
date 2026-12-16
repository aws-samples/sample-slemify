// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

// Package pipeline implements the stage sequencer and state machine
// for the Slemify pipeline: INIT → DATA → TRAINING → QUANTIZE → SERVING → COMPLETE.
package pipeline

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// Stage represents a pipeline stage name.
type Stage string

const (
	StageData     Stage = "DATA"
	StageTraining Stage = "TRAINING"
	StageQuantize Stage = "QUANTIZE"
	StageServing  Stage = "SERVING"
)

// StageOrder defines the execution sequence.
var StageOrder = []Stage{StageData, StageTraining, StageQuantize, StageServing}

// Status represents the status of a pipeline stage.
type Status string

const (
	StatusPending    Status = "pending"
	StatusInProgress Status = "in_progress"
	StatusCompleted  Status = "completed"
	StatusFailed     Status = "failed"
)

// StageResult holds the outcome of a single stage execution.
type StageResult struct {
	Stage       Stage     `json:"stage"`
	Status      Status    `json:"status"`
	StartedAt   time.Time `json:"started_at,omitempty"`
	CompletedAt time.Time `json:"completed_at,omitempty"`
	Artifacts   []string  `json:"artifacts,omitempty"`
	Error       string    `json:"error,omitempty"`
	// InputHash is the hash of the config inputs the stage ran with. It is
	// empty when no hash was set, as in a state written before input hashes
	// existed.
	InputHash string `json:"input_hash,omitempty"`
}

// StageFunc is the function signature for a stage executor.
// It receives context and returns artifact paths or an error.
type StageFunc func(ctx context.Context) (artifacts []string, err error)

// Runner orchestrates pipeline stage execution.
type Runner struct {
	project     string
	stages      map[Stage]StageFunc
	state       *State
	store       *StateStore
	noWait      bool
	stopAfter   Stage
	onProgress  func(stage Stage, status Status, msg string)
	inputHashes map[Stage]string
}

// NewRunner creates a pipeline runner for the given project.
func NewRunner(project string, state *State) *Runner {
	return &Runner{
		project: project,
		stages:  make(map[Stage]StageFunc),
		state:   state,
		onProgress: func(stage Stage, status Status, msg string) {
			fmt.Printf("  [%s] %s: %s\n", stage, status, msg)
		},
	}
}

// RegisterStage registers an executor function for a pipeline stage.
func (r *Runner) RegisterStage(stage Stage, fn StageFunc) {
	r.stages[stage] = fn
}

// SetProgressCallback sets a callback for stage progress updates.
func (r *Runner) SetProgressCallback(fn func(Stage, Status, string)) {
	r.onProgress = fn
}

// SetStateStore attaches an S3-backed state store for persistence.
// When set, pipeline state is saved after each stage transition,
// enabling resume after CLI crashes or Spot interruptions.
func (r *Runner) SetStateStore(store *StateStore) {
	r.store = store
}

// SetNoWait makes the runner execute only the first stage and return.
// Used with --no-wait to submit a Job and exit without blocking.
func (r *Runner) SetNoWait(noWait bool) {
	r.noWait = noWait
}

// SetInputHashes sets the input hash of each stage. The runner compares it
// with the hash stored in the pipeline state to decide if a stage can be skipped.
func (r *Runner) SetInputHashes(inputHashes map[Stage]string) {
	r.inputHashes = inputHashes
}

// SetStopAfter makes the runner return once the given stage has completed,
// leaving the later stages untouched. Used with --until to prepare a project
// part-way (for example, run the data stage ahead of a workshop so attendees
// start at training). An empty stage means run to the end.
func (r *Runner) SetStopAfter(stage Stage) {
	r.stopAfter = stage
}

// persistState saves current state to the store if one is configured.
func (r *Runner) persistState(ctx context.Context) {
	if r.store == nil {
		return
	}
	if err := r.store.Save(ctx, r.state); err != nil {
		r.onProgress(r.state.CurrentStage, StatusInProgress, fmt.Sprintf("warning: failed to persist state: %v", err))
	}
}

// Run executes the pipeline from the given start stage through completion.
// If startStage is empty, starts from the beginning.
// Stages with status "completed" and valid artifacts are skipped, unless an
// earlier stage in this run produced artifacts or the stage's input hash
// changed. A state without an input hash is trusted, with one warning.
// A stage that runs and returns no artifacts (a no-op) does not force the
// later stages.
func (r *Runner) Run(ctx context.Context, startStage Stage) error {
	startIdx := 0
	explicitStart := startStage != ""
	if explicitStart {
		for i, s := range StageOrder {
			if s == startStage {
				startIdx = i
				break
			}
		}
	}

	// Set once a stage in this run produces artifacts. The later stages consume
	// that output, so their saved completion no longer describes it (for
	// example, a new encoder must restart the serving pod).
	rerunRest := false
	warnedNoHash := false

	for i := startIdx; i < len(StageOrder); i++ {
		stage := StageOrder[i]

		// Check if stage can be skipped: it completed with artifacts and, when
		// input hashes are set, its stored hash matches. A state without a
		// hash is trusted, with one warning.
		// When the user explicitly requests a start stage, force it (and the
		// stages after it) to re-run rather than trusting persisted state -
		// the prior artifacts may have been removed or regenerated out of band.
		if !(explicitStart && i >= startIdx) && !rerunRest {
			if result, ok := r.state.Stages[stage]; ok {
				if result.Status == StatusCompleted && len(result.Artifacts) > 0 {
					current := r.inputHashes[stage]
					stored := result.InputHash

					skip := false
					if current == "" {
						skip = true
					} else if stored == "" {
						if !warnedNoHash {
							r.onProgress(stage, StatusCompleted, "warning: state has no input hash; skipping stages with existing artifacts")
							warnedNoHash = true
						}
						skip = true
					} else if stored == current {
						skip = true
					} else {
						r.onProgress(stage, StatusPending, "inputs changed since last run; re-running")
					}

					if skip {
						r.onProgress(stage, StatusCompleted, "skipped (artifacts exist)")
						if stage == r.stopAfter {
							return nil
						}
						continue
					}
				}
			}
		}

		fn, ok := r.stages[stage]
		if !ok {
			return fmt.Errorf("no executor registered for stage %s", stage)
		}

		// A plain run that reaches a stage an earlier --no-wait run submitted
		// tells the stage it is resuming that submission, so the stage can use
		// a Job that already finished instead of running it again. A forced
		// stage (explicit --stage) or one after a stage that produced new
		// artifacts in this run is a fresh run and is not told.
		stageCtx := ctx
		recordHash := r.inputHashes[stage]
		if !(explicitStart && i >= startIdx) && !rerunRest {
			if prev, ok := r.state.Stages[stage]; ok && prev.Status == StatusInProgress && hasSubmission(prev.Artifacts) {
				current := r.inputHashes[stage]
				if prev.InputHash == "" || current == "" || prev.InputHash == current {
					stageCtx = withResumingSubmission(ctx)
				} else {
					// SubmitJob attaches to a Job of the same name that is still
					// running, so the stage may return the output of the earlier
					// submission. Record that submission's hash: the next deploy
					// then sees the change and runs the stage again.
					recordHash = prev.InputHash
					r.onProgress(stage, StatusPending, "inputs changed since the --no-wait submission; a still-running Job from it may be reused, so the stage runs again on the next deploy")
				}
			}
		}

		// Mark in-progress
		r.state.CurrentStage = stage
		r.state.Stages[stage] = StageResult{
			Stage:     stage,
			Status:    StatusInProgress,
			StartedAt: time.Now().UTC(),
		}
		r.persistState(ctx)
		r.onProgress(stage, StatusInProgress, "starting")

		// Execute
		artifacts, err := fn(stageCtx)
		if err != nil {
			r.state.Stages[stage] = StageResult{
				Stage:       stage,
				Status:      StatusFailed,
				StartedAt:   r.state.Stages[stage].StartedAt,
				CompletedAt: time.Now().UTC(),
				Error:       err.Error(),
			}
			r.persistState(ctx)
			r.onProgress(stage, StatusFailed, err.Error())
			return fmt.Errorf("stage %s failed: %w", stage, err)
		}

		// In no-wait mode the stage function returns as soon as the job is
		// submitted; nothing has been produced yet. Leave the stage in_progress
		// (with the submission noted) so the next run re-executes it instead of
		// skipping a stage whose "artifacts" are a job name.
		if r.noWait {
			r.state.Stages[stage] = StageResult{
				Stage:     stage,
				Status:    StatusInProgress,
				StartedAt: r.state.Stages[stage].StartedAt,
				Artifacts: artifacts,
				InputHash: recordHash,
			}
			r.persistState(ctx)
			r.onProgress(stage, StatusInProgress, "submitted; not waiting")
			return nil
		}

		// Mark completed
		r.state.Stages[stage] = StageResult{
			Stage:       stage,
			Status:      StatusCompleted,
			StartedAt:   r.state.Stages[stage].StartedAt,
			CompletedAt: time.Now().UTC(),
			Artifacts:   artifacts,
			InputHash:   recordHash,
		}
		r.persistState(ctx)
		if len(artifacts) > 0 {
			rerunRest = true
		}

		duration := r.state.Stages[stage].CompletedAt.Sub(r.state.Stages[stage].StartedAt)
		r.onProgress(stage, StatusCompleted, fmt.Sprintf("done (%s)", duration.Round(time.Second)))

		if stage == r.stopAfter {
			r.onProgress(stage, StatusCompleted, fmt.Sprintf("stopping after %s as requested", stage))
			return nil
		}
	}

	return nil
}

type resumingSubmissionKey struct{}

func withResumingSubmission(ctx context.Context) context.Context {
	return context.WithValue(ctx, resumingSubmissionKey{}, true)
}

// ResumingSubmission reports whether the stage runs as the follow-up to an
// earlier --no-wait submission of the same stage. A stage may then use the
// output of that submission's Job if the Job already succeeded.
func ResumingSubmission(ctx context.Context) bool {
	v, _ := ctx.Value(resumingSubmissionKey{}).(bool)
	return v
}

// hasSubmission reports whether the artifacts hold the "job/<name> submitted"
// note that a --no-wait stage returns.
func hasSubmission(artifacts []string) bool {
	for _, a := range artifacts {
		if strings.HasPrefix(a, "job/") && strings.HasSuffix(a, " submitted") {
			return true
		}
	}
	return false
}

// StageIndex returns the position of a stage in StageOrder, or -1 if unknown.
func StageIndex(stage Stage) int {
	for i, s := range StageOrder {
		if s == stage {
			return i
		}
	}
	return -1
}

// ParseStage converts a string to a Stage, returning an error if invalid.
func ParseStage(s string) (Stage, error) {
	mapping := map[string]Stage{
		"data":     StageData,
		"training": StageTraining,
		"quantize": StageQuantize,
		"serving":  StageServing,
	}
	if stage, ok := mapping[s]; ok {
		return stage, nil
	}
	return "", fmt.Errorf("unknown stage %q (valid: data, training, quantize, serving)", s)
}
