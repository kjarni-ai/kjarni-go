//go:build integration

package kjarni

import (
	"math"
	"strings"
	"testing"
)

// transformers 5.25.1's extract_speaker_dict on two_speakers.flac: Kennedy,
// a LibriVox reader, then Kennedy again.
var twoSpeakerTurns = []SpeakerTurn{
	{0.32, 2.35, 0}, {3.28, 4.77, 0}, {5.36, 10.64, 0}, {11.75, 13.40, 1},
	{15.34, 29.00, 1}, {29.81, 31.84, 0}, {32.79, 34.16, 0}, {34.88, 35.00, 0},
}

func TestDiarizerMatchesTransformers(t *testing.T) {
	skipHeavy(t)
	audio := repoFixture(t, "crates/kjarni/tests/fixtures/two_speakers.flac")
	d, err := NewDiarizer(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewDiarizer: %v", err)
	}
	defer d.Close()
	got, err := d.DiarizeFile(audio)
	if err != nil {
		t.Fatalf("DiarizeFile: %v", err)
	}
	if got.Speakers != 2 || math.Abs(float64(got.Duration-35)) > 0.05 {
		t.Fatalf("%d speakers over %v s", got.Speakers, got.Duration)
	}
	if len(got.Turns) != len(twoSpeakerTurns) {
		t.Fatalf("turns: %+v", got.Turns)
	}
	for i, want := range twoSpeakerTurns {
		turn := got.Turns[i]
		if turn.Speaker != want.Speaker ||
			math.Abs(float64(turn.Start-want.Start)) > 0.015 ||
			math.Abs(float64(turn.End-want.End)) > 0.015 {
			t.Errorf("turn %d: %+v, not %+v", i, turn, want)
		}
	}
	rttm, err := got.RTTM("two_speakers")
	if err != nil {
		t.Fatalf("RTTM: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(rttm), "\n")
	if want := "SPEAKER two_speakers 1 11.750 1.650 <NA> <NA> speaker_2 <NA> <NA>"; lines[3] != want {
		t.Errorf("RTTM line 4: %q, not %q", lines[3], want)
	}

	if _, err := d.DiarizeFile("/no/such/file.wav"); err == nil {
		t.Error("a missing file was diarized")
	}
	silence, err := d.Diarize(make([]float32, 16000), 16000)
	if err != nil || len(silence.Turns) != 0 || silence.Speakers != 0 {
		t.Errorf("silence: %+v, %v", silence, err)
	}
}

func TestDiarizerMaxSpeakers(t *testing.T) {
	skipHeavy(t)
	audio := repoFixture(t, "crates/kjarni/tests/fixtures/two_speakers.flac")
	d, err := NewDiarizer(WithQuiet(true), WithMaxSpeakers(1))
	if err != nil {
		t.Fatalf("NewDiarizer: %v", err)
	}
	defer d.Close()
	got, err := d.DiarizeFile(audio)
	if err != nil {
		t.Fatalf("DiarizeFile: %v", err)
	}
	if got.Speakers != 1 {
		t.Errorf("%d speakers", got.Speakers)
	}
	for _, turn := range got.Turns {
		if turn.Speaker != 0 {
			t.Errorf("turn %+v is not speaker 0's", turn)
		}
	}
	if _, err := NewDiarizer(WithMaxSpeakers(-1)); err == nil {
		t.Error("a negative limit was taken")
	}
}

func TestDiarizerVoicesNameSpeakersAndAnExactCountSplitsThem(t *testing.T) {
	skipHeavy(t)
	speech := repoFixture(t, "crates/kjarni/tests/fixtures/speech.wav")
	two := repoFixture(t, "crates/kjarni/tests/fixtures/two_speakers.flac")
	d, err := NewDiarizer(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewDiarizer: %v", err)
	}
	alone, err := d.DiarizeFile(speech)
	d.Close()
	if err != nil || len(alone.Voices) != 1 {
		t.Fatalf("speech.wav: %v, %d voices", err, len(alone.Voices))
	}
	named, err := NewDiarizer(WithQuiet(true), WithKnownVoices(map[string][]float32{"Kennedy": alone.Voices[0].Embedding}))
	if err != nil {
		t.Fatalf("NewDiarizer with known voices: %v", err)
	}
	got, err := named.DiarizeFile(two)
	named.Close()
	if err != nil || len(got.Voices) != 2 || got.Voices[0].Name == nil || *got.Voices[0].Name != "Kennedy" || got.Voices[1].Name != nil {
		t.Fatalf("named voices: %v, %+v", err, got.Voices)
	}
	three, err := NewDiarizer(WithQuiet(true), WithNumSpeakers(3))
	if err != nil {
		t.Fatalf("NewDiarizer with 3 speakers: %v", err)
	}
	defer three.Close()
	got, err = three.DiarizeFile(two)
	if err != nil || got.Speakers != 3 || len(got.Voices) != 3 {
		t.Fatalf("3 speakers: %v, %d speakers, %d voices", err, got.Speakers, len(got.Voices))
	}
	for i, want := range []float32{12.32, 13.81, 1.5} {
		if math.Abs(float64(got.Voices[i].SpeechSecs-want)) > 0.05 {
			t.Errorf("voice %d: %v s, not %v", i, got.Voices[i].SpeechSecs, want)
		}
	}
}
