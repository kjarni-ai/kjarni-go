//go:build integration

package kjarni

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestReplyIsHeldToASchema(t *testing.T) {
	skipHeavy(t)
	chat, err := NewChat("qwen2.5-0.5b-instruct", WithQuiet(true))
	if err != nil {
		t.Fatal(err)
	}
	defer chat.Close()
	config := GreedyGenerationConfig()
	config.MaxNewTokens = 60
	config.Output = JSONSchemaOutput(`{"type": "object",
		"properties": {"city": {"type": "string", "maxLength": 20}, "country": {"enum": ["France", "Spain"]}},
		"required": ["city", "country"], "additionalProperties": false}`)
	reply, err := chat.SendWithConfig("Tell me about the capital of France in a sentence.", &config)
	if err != nil {
		t.Fatal(err)
	}
	var place struct{ City, Country string }
	if err := json.Unmarshal([]byte(reply), &place); err != nil {
		t.Fatalf("%v: %s", err, reply)
	}
	if place.Country != "France" || place.City == "" {
		t.Fatalf("got %s", reply)
	}

	config.Output = LarkOutput(`start: "yes" | "no"`)
	if reply, err = chat.SendWithConfig("Is Paris in France?", &config); err != nil || (reply != "yes" && reply != "no") {
		t.Fatalf("got %q, %v", reply, err)
	}

	config.Output = JSONSchemaOutput(`{"type": "nonsense"}`)
	if _, err = chat.SendWithConfig("Hi", &config); err == nil || !strings.Contains(err.Error(), "nonsense") {
		t.Fatalf("an invalid schema gave %v", err)
	}
}

func TestChatSaysWhatItRunsAndFallsBackToTheCPU(t *testing.T) {
	skipHeavy(t)
	// One byte of free VRAM: the chat runs on the CPU and says why.
	chat, err := NewChat("qwen2.5-0.5b-instruct-gguf", WithQuiet(true), WithDevice("gpu"), WithGPUFallback(1))
	if err != nil {
		t.Fatal(err)
	}
	defer chat.Close()
	if got := chat.WeightsName(); got != "qwen2.5-0.5b-instruct-gguf" {
		t.Errorf("WeightsName = %q", got)
	}
	if got := chat.WeightsPrecision(); got != "Q4_K_M" {
		t.Errorf("WeightsPrecision = %q", got)
	}
	if !chat.IsGguf() || chat.OnGpu() {
		t.Errorf("IsGguf = %v, OnGpu = %v", chat.IsGguf(), chat.OnGpu())
	}
	if r := chat.FallbackReason(); !strings.HasSuffix(r, "running on the CPU, which is slower") {
		t.Errorf("FallbackReason = %q", r)
	}
}
