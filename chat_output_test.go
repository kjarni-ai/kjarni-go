package kjarni

import (
	"testing"
	"unsafe"
)

// The output format's place in the C struct and its conversion; no model needed.
func TestOutputFormatReachesTheCConfig(t *testing.T) {
	var c ffiGenerationConfig
	if got := unsafe.Offsetof(c.OutputFormat); got != 40 {
		t.Fatalf("OutputFormat at offset %d, the C struct has it at 40", got)
	}
	if got := unsafe.Offsetof(c.OutputSpec); got != 48 {
		t.Fatalf("OutputSpec at offset %d, the C struct has it at 48", got)
	}
	if none, keep := toFFIGenConfig(nil); none != nil {
		t.Fatal("no config should give none")
	} else {
		keep()
	}
	for _, tc := range []struct {
		output *OutputFormat
		format int32
		spec   string
	}{
		{nil, 0, ""},
		{JSONOutput(), 1, ""},
		{JSONSchemaOutput(`{"type": "array"}`), 2, `{"type": "array"}`},
		{LarkOutput(`start: "yes"`), 3, `start: "yes"`},
	} {
		config := DefaultGenerationConfig()
		config.Output = tc.output
		got, keep := toFFIGenConfig(&config)
		if got.OutputFormat != tc.format {
			t.Fatalf("%+v gave format %d, want %d", tc.output, got.OutputFormat, tc.format)
		}
		if (got.OutputSpec != 0) != (tc.spec != "") {
			t.Fatalf("%+v gave spec %d", tc.output, got.OutputSpec)
		}
		if tc.spec != "" && goString(got.OutputSpec) != tc.spec {
			t.Fatalf("%+v gave spec %q", tc.output, goString(got.OutputSpec))
		}
		keep()
	}
}
