// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

package cmd

import (
	"errors"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime/schema"

	"github.com/aws-samples/sample-slemify/pkg/pipeline"
)

func TestStatusIcon(t *testing.T) {
	cases := []struct {
		status string
		stage  pipeline.Stage
		want   string
	}{
		// A training Job that is still running is work in progress.
		{"running", pipeline.StageTraining, "🔄"},
		{"running", pipeline.StageData, "🔄"},
		{"running", pipeline.StageQuantize, "🔄"},
		// The serving Deployment reports running once its replicas are ready.
		{"running", pipeline.StageServing, "✅"},
		{"completed", pipeline.StageTraining, "✅"},
		{"failed", pipeline.StageTraining, "❌"},
		{"starting", pipeline.StageServing, "🔄"},
		{"pending", pipeline.StageTraining, "⏳"},
		{"skipped", pipeline.StageQuantize, "⏭"},
	}
	for _, c := range cases {
		if got := statusIcon(c.status, c.stage); got != c.want {
			t.Errorf("statusIcon(%q, %q) = %q, want %q", c.status, c.stage, got, c.want)
		}
	}
}

func TestQuantizeSkipped(t *testing.T) {
	notFound := apierrors.NewNotFound(schema.GroupResource{Group: "batch", Resource: "jobs"}, "p-quantize")
	if !quantizeSkipped(notFound) {
		t.Error("a missing quantize Job should be skipped")
	}
	if quantizeSkipped(nil) {
		t.Error("an existing quantize Job is not skipped")
	}
	if quantizeSkipped(errors.New("connection refused")) {
		t.Error("an API error is not a skipped stage")
	}
}

func TestNextHint(t *testing.T) {
	stages := func(training, serving string) []stageResult {
		return []stageResult{
			{Name: string(pipeline.StageData), Status: "completed"},
			{Name: string(pipeline.StageTraining), Status: training},
			{Name: string(pipeline.StageQuantize), Status: "skipped"},
			{Name: string(pipeline.StageServing), Status: serving},
		}
	}
	cases := []struct {
		training, serving, config, want string
	}{
		{"completed", "pending", "retriever/expert.yaml", "Next: slemify deploy --config retriever/expert.yaml serves the trained model."},
		{"completed", "pending", "", "Next: slemify deploy --config <expert.yaml> serves the trained model."},
		{"running", "pending", "", ""},
		{"completed", "starting", "", ""},
		{"completed", "running", "", ""},
	}
	for _, c := range cases {
		if got := nextHint(stages(c.training, c.serving), c.config); got != c.want {
			t.Errorf("nextHint(%s, %s, %q) = %q, want %q", c.training, c.serving, c.config, got, c.want)
		}
	}
}
