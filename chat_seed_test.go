package kjarni

import (
	"testing"
	"unsafe"
)

// The seed's place in the C struct and its conversion; no model needed.
func TestGenerationSeedReachesTheCConfig(t *testing.T) {
	var c ffiGenerationConfig
	if got := unsafe.Sizeof(c); got != 40 {
		t.Fatalf("ffiGenerationConfig is %d bytes, the C struct 40", got)
	}
	if got := unsafe.Offsetof(c.Seed); got != 32 {
		t.Fatalf("Seed at offset %d, the C struct has it at 32", got)
	}
	if got := toFFIGenConfig(DefaultGenerationConfig()).Seed; got != -1 {
		t.Fatalf("no seed gave %d, want -1", got)
	}
	config := DefaultGenerationConfig()
	seed := int64(1234)
	config.Seed = &seed
	if got := toFFIGenConfig(config).Seed; got != 1234 {
		t.Fatalf("seed 1234 gave %d", got)
	}
	negative := int64(-7)
	config.Seed = &negative
	if got := toFFIGenConfig(config).Seed; got != -1 {
		t.Fatalf("seed -7 gave %d, want -1", got)
	}
}
