// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
package cmd

import (
	"bytes"
	"strings"
	"testing"
)

func TestVersionLine(t *testing.T) {
	if got, want := versionLine("0.3.3", ""), "slemify 0.3.3"; got != want {
		t.Errorf("versionLine without commit = %q, want %q", got, want)
	}
	if got, want := versionLine("dev", "abc1234"), "slemify dev (commit abc1234)"; got != want {
		t.Errorf("versionLine with commit = %q, want %q", got, want)
	}
}

func TestVersionCommandAndFlag(t *testing.T) {
	old := rootCmd.Version
	t.Cleanup(func() { SetVersion(old); rootCmd.SetArgs(nil); rootCmd.SetOut(nil) })
	SetVersion("9.9.9")
	for _, args := range [][]string{{"version"}, {"--version"}} {
		var out bytes.Buffer
		rootCmd.SetOut(&out)
		rootCmd.SetArgs(args)
		if err := rootCmd.Execute(); err != nil {
			t.Fatalf("slemify %v: %v", args, err)
		}
		got := out.String()
		if !strings.HasPrefix(got, "slemify 9.9.9") {
			t.Errorf("slemify %v printed %q, want a line starting with %q", args, got, "slemify 9.9.9")
		}
		if strings.Count(got, "\n") != 1 || !strings.HasSuffix(got, "\n") {
			t.Errorf("slemify %v printed %q, want exactly one line", args, got)
		}
	}
}
