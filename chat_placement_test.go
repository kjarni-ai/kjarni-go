package kjarni

import (
	"testing"
	"unsafe"
)

// The placement fields' place in the C struct; no model needed.
func TestChatPlacementFieldsSitWhereTheCStructHasThem(t *testing.T) {
	var c ffiChatConfig
	if got := unsafe.Sizeof(c); got != 64 {
		t.Fatalf("ffiChatConfig is %d bytes, the C struct 64", got)
	}
	for name, got := range map[string]uintptr{
		"CPUMoE":        unsafe.Offsetof(c.CPUMoE),
		"NCPUMoE":       unsafe.Offsetof(c.NCPUMoE),
		"CPUEmbeddings": unsafe.Offsetof(c.CPUEmbeddings),
	} {
		want := map[string]uintptr{"CPUMoE": 52, "NCPUMoE": 56, "CPUEmbeddings": 60}[name]
		if got != want {
			t.Errorf("%s at offset %d, the C struct has it at %d", name, got, want)
		}
	}
	o := chatOptions{}
	for _, opt := range []ChatOption{WithCPUMoE(true), WithNCPUMoE(12), WithCPUEmbeddings(true)} {
		opt(&o)
	}
	if !o.cpuMoE || o.nCPUMoE != 12 || !o.cpuEmbeddings {
		t.Fatalf("options not recorded: %+v", o)
	}
}
