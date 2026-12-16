// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

package config

import "testing"

func TestInputHashIgnoresYAMLLayout(t *testing.T) {
	a, _, err := Parse([]byte("apiVersion: slemify/v1\nproject:\n name: p\n task: classification\ndata:\n bucket: b\n"))
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := Parse([]byte("# a comment\napiVersion: slemify/v1\ndata:\n bucket: b\nproject:\n task: classification\n name: p\n"))
	if err != nil {
		t.Fatal(err)
	}
	ha, err := InputHash(a.Project, a.Data)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := InputHash(b.Project, b.Data)
	if err != nil {
		t.Fatal(err)
	}
	if ha != hb {
		t.Errorf("hash changed with YAML layout only: %s != %s", ha, hb)
	}
}

func TestInputHashChangesWithValue(t *testing.T) {
	a := DataConfig{Bucket: "one"}
	b := DataConfig{Bucket: "two"}
	ha, err := InputHash(a)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := InputHash(b)
	if err != nil {
		t.Fatal(err)
	}
	if ha == hb {
		t.Error("different data configs produced the same hash")
	}
}

// ApplyDefaults fills model.base for a classification task, so leaving it
// out and writing the default value give the same hash.
func TestInputHashUsesDefaults(t *testing.T) {
	const base = "apiVersion: slemify/v1\nproject:\n name: p\n task: classification\ndata:\n bucket: b\n"
	a, _, err := Parse([]byte(base))
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := Parse([]byte(base + "model:\n base: " + DefaultEncoderBase + "\n"))
	if err != nil {
		t.Fatal(err)
	}
	ha, err := InputHash(a.Model)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := InputHash(b.Model)
	if err != nil {
		t.Fatal(err)
	}
	if ha != hb {
		t.Errorf("hash changed when a default was written out: %s != %s", ha, hb)
	}
}
