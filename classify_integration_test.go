//go:build integration

package kjarni

import (
	"math"
	"testing"
)

// A batch must give each text exactly what classifying it alone gives.
func TestClassifyBatchMatchesSingle(t *testing.T) {
	c, err := NewClassifier("distilbert-sentiment", WithQuiet(true))
	if err != nil {
		t.Fatalf("NewClassifier: %v", err)
	}
	defer c.Close()

	texts := []string{
		"I love this product, it's absolutely amazing!",
		"Worst purchase of my life.",
		"It is fine I guess.",
		"Quick delivery, but the colour is not what the photos showed and setup took ages.",
	}
	batch, err := c.ClassifyBatch(texts)
	if err != nil {
		t.Fatalf("ClassifyBatch: %v", err)
	}
	if len(batch) != len(texts) {
		t.Fatalf("got %d results for %d texts", len(batch), len(texts))
	}
	for i, text := range texts {
		single, err := c.Classify(text)
		if err != nil {
			t.Fatalf("Classify(%q): %v", text, err)
		}
		if single.Label != batch[i].Label || math.Abs(float64(single.Score-batch[i].Score)) > 1e-5 {
			t.Errorf("%q: batch %s %.6f, alone %s %.6f", text, batch[i].Label, batch[i].Score, single.Label, single.Score)
		}
	}

	empty, err := c.ClassifyBatch(nil)
	if err != nil || len(empty) != 0 {
		t.Errorf("ClassifyBatch(nil) = %v, %v; want empty", empty, err)
	}
}

// With a zero-shot model, WithLabels gives the labels to choose from.
// Scores are transformers 4.57's zero-shot pipeline with
// cross-encoder/nli-MiniLM2-L6-H768.
func TestZeroShotLabels(t *testing.T) {
	c, err := NewClassifier("minilm-zeroshot", WithQuiet(true),
		WithLabels("sizing", "shipping", "price", "quality"))
	if err != nil {
		t.Fatalf("NewClassifier: %v", err)
	}
	defer c.Close()

	r, err := c.Classify("Arrived two weeks late and the box was crushed.")
	if err != nil {
		t.Fatalf("Classify: %v", err)
	}
	want := []LabelScore{{"shipping", 0.496644}, {"price", 0.215547}, {"quality", 0.178925}, {"sizing", 0.108884}}
	if len(r.AllScores) != len(want) {
		t.Fatalf("got %v", r.AllScores)
	}
	for i, w := range want {
		g := r.AllScores[i]
		if g.Label != w.Label || math.Abs(float64(g.Score-w.Score)) > 1e-4 {
			t.Errorf("%d: got %s %.6f, want %s %.6f", i, g.Label, g.Score, w.Label, w.Score)
		}
	}

	multi, err := NewClassifier("minilm-zeroshot", WithQuiet(true), WithMultiLabel(true),
		WithLabels("sizing", "shipping", "price", "quality", "customer service"))
	if err != nil {
		t.Fatalf("NewClassifier: %v", err)
	}
	defer multi.Close()
	r, err = multi.Classify("I emailed support three times and nobody answered.")
	if err != nil {
		t.Fatalf("Classify: %v", err)
	}
	if r.AllScores[0].Label != "customer service" || math.Abs(float64(r.AllScores[0].Score-0.844133)) > 1e-4 {
		t.Errorf("multi-label: got %v", r.AllScores)
	}
}
