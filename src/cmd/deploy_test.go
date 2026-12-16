// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

package cmd

import (
	"testing"

	"github.com/aws-samples/sample-slemify/pkg/config"
	"github.com/aws-samples/sample-slemify/pkg/pipeline"
)

func mustStageHashes(t *testing.T, cfg *config.ExpertConfig, sized config.SizedConfig) map[pipeline.Stage]string {
	t.Helper()
	hashes, err := stageInputHashes(cfg, sized)
	if err != nil {
		t.Fatal(err)
	}
	return hashes
}

// MaxOutputTokens and ReasoningBudget come from S3 stats and fall back to 0,
// so they must not change the SERVING hash.
func TestServingHashIgnoresOutputStats(t *testing.T) {
	cfg := &config.ExpertConfig{Data: config.DataConfig{Bucket: "b"}}
	before := mustStageHashes(t, cfg, config.SizedConfig{})
	after := mustStageHashes(t, cfg, config.SizedConfig{MaxOutputTokens: 512, ReasoningBudget: 1024})
	if before[pipeline.StageServing] != after[pipeline.StageServing] {
		t.Error("SERVING hash changed when only output stats changed")
	}
}

// The autosizer derives training values from data, so TRAINING hashes it.
func TestTrainingHashChangesWithData(t *testing.T) {
	a := mustStageHashes(t, &config.ExpertConfig{Data: config.DataConfig{Bucket: "one"}}, config.SizedConfig{})
	b := mustStageHashes(t, &config.ExpertConfig{Data: config.DataConfig{Bucket: "two"}}, config.SizedConfig{})
	if a[pipeline.StageTraining] == b[pipeline.StageTraining] {
		t.Error("TRAINING hash did not change when data changed")
	}
}

// The report runs after serving, so SERVING hashes the report section.
func TestServingHashChangesWithReport(t *testing.T) {
	a := mustStageHashes(t, &config.ExpertConfig{}, config.SizedConfig{})
	b := mustStageHashes(t, &config.ExpertConfig{Report: config.ReportConfig{LLMBaseline: true}}, config.SizedConfig{})
	if a[pipeline.StageServing] == b[pipeline.StageServing] {
		t.Error("SERVING hash did not change when report changed")
	}
}
