// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

package config

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

// InputHash returns the hex SHA-256 of the JSON encoding of each section, in order.
// Callers pass the parsed config after defaults, so YAML layout and comments
// do not change it.
func InputHash(sections ...any) (string, error) {
	h := sha256.New()
	for i, s := range sections {
		b, err := json.Marshal(s)
		if err != nil {
			return "", fmt.Errorf("hashing config section %d: %w", i, err)
		}
		h.Write(b)
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
