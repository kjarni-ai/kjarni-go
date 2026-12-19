//go:build integration

package kjarni

import (
	"math"
	"testing"
)

// Silero VAD's own segments for two_speakers.flac, from the official
// get_speech_timestamps (silero-vad 6.3) with its defaults, in samples at
// 16 kHz (the Rust tests pin the same values).
const (
	twoSpeakerSegments = 13
	firstSpeechStart   = 4640.0 / 16000
	firstSpeechEnd     = 35296.0 / 16000
)

func TestVoiceDetectorGivesTheOfficialSegments(t *testing.T) {
	skipHeavy(t)
	v, err := NewVoiceDetector(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewVoiceDetector: %v", err)
	}
	defer v.Close()
	got, err := v.DetectFile(repoFixture(t, "crates/kjarni/tests/fixtures/two_speakers.flac"))
	if err != nil {
		t.Fatalf("DetectFile: %v", err)
	}
	if len(got.Segments) != twoSpeakerSegments || math.Abs(float64(got.Duration-35)) > 0.05 {
		t.Fatalf("%d segments over %v s", len(got.Segments), got.Duration)
	}
	first := got.Segments[0]
	if math.Abs(float64(first.Start)-firstSpeechStart) > 1e-4 || math.Abs(float64(first.End)-firstSpeechEnd) > 1e-4 {
		t.Errorf("first segment %+v", first)
	}
	if s := got.SpeechSecs(); s <= 0 || s >= got.Duration {
		t.Errorf("speech %v s of %v", s, got.Duration)
	}

	silence, err := v.Detect(make([]float32, 32000), 16000)
	if err != nil || len(silence.Segments) != 0 || silence.Duration != 2 {
		t.Errorf("silence: %+v, %v", silence, err)
	}
	if _, err := v.DetectFile("/no/such/file.wav"); err == nil {
		t.Error("a missing file was read")
	}
	if _, err := NewVoiceDetector(WithQuiet(true), WithSpeechThreshold(2)); err == nil {
		t.Error("threshold 2 was taken")
	}
}

func TestVoiceStreamScoresEvery32msAndOutlivesItsDetector(t *testing.T) {
	skipHeavy(t)
	v, err := NewVoiceDetector(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewVoiceDetector: %v", err)
	}
	stream, err := v.Stream(16000)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	v.Close()
	audio := make([]float32, 5000)
	for i := range audio {
		audio[i] = float32(math.Sin(float64(i)*0.05) * 0.1)
	}
	var probs []float32
	for at := 0; at < len(audio); at += 700 {
		p, err := stream.Push(audio[at:min(at+700, len(audio))])
		if err != nil {
			t.Fatalf("Push: %v", err)
		}
		probs = append(probs, p...)
	}
	if len(probs) != 5000/512 {
		t.Fatalf("%d probabilities from pushes", len(probs))
	}
	last, err := stream.Finish()
	if err != nil || len(last) != 1 {
		t.Fatalf("Finish: %v, %v", last, err)
	}
	for _, p := range append(probs, last...) {
		if p < 0 || p > 1 {
			t.Errorf("probability %v", p)
		}
	}
}
