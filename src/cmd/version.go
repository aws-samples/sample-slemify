// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
package cmd

import (
	"fmt"
	"runtime/debug"

	"github.com/spf13/cobra"
)

// SetVersion records the build version (injected by GoReleaser through
// -ldflags "-X main.version=...") and enables the --version flag.
func SetVersion(v string) {
	rootCmd.Version = v
	rootCmd.SetVersionTemplate(versionLine(v, buildCommit()) + "\n")
}

// buildCommit returns the short VCS revision stamped into the binary by
// `go build`, or "" when the build carries none.
func buildCommit() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	for _, s := range info.Settings {
		if s.Key == "vcs.revision" {
			if len(s.Value) > 7 {
				return s.Value[:7]
			}
			return s.Value
		}
	}
	return ""
}

// versionLine formats the single, greppable version line:
// "slemify <version>" or "slemify <version> (commit <sha>)".
func versionLine(v, commit string) string {
	if commit == "" {
		return "slemify " + v
	}
	return fmt.Sprintf("slemify %s (commit %s)", v, commit)
}

var versionCmd = &cobra.Command{
	Use:   "version",
	Short: "Print the slemify version",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		fmt.Fprintln(cmd.OutOrStdout(), versionLine(rootCmd.Version, buildCommit()))
	},
}

func init() {
	rootCmd.AddCommand(versionCmd)
}
