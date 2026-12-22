package kjarni

import (
	"context"
	"testing"
)

func requireModelCache(t *testing.T) {
	t.Helper()
	if err := ensureInit(); err != nil {
		t.Fatalf("ensureInit: %v", err)
	}
	if _modelDownloadSym == 0 {
		t.Skip("embedded library lacks the model cache functions; stage freshly built kjarni_ffi to run")
	}
}

func TestUnknownModelsAreErrors(t *testing.T) {
	requireModelCache(t)
	if _, err := IsModelDownloaded("no-such-model"); err == nil {
		t.Error("IsModelDownloaded accepted an unknown model")
	}
	if _, err := ModelDownloadBytes("no-such-model"); err == nil {
		t.Error("ModelDownloadBytes accepted an unknown model")
	}
	if err := DownloadModel(context.Background(), "no-such-model", nil); err == nil {
		t.Error("DownloadModel accepted an unknown model")
	}
}

func TestTheRegistryGivesAModelsSize(t *testing.T) {
	requireModelCache(t)
	if n, err := ModelDownloadBytes(SpeakerModel); err != nil || n != 397_000_000 {
		t.Errorf("ModelDownloadBytes = (%d, %v)", n, err)
	}
}

func TestADownloadedModelIsNotFetchedAgain(t *testing.T) {
	requireModelCache(t)
	if err := DownloadModel(context.Background(), "whisper-small", nil); err != nil {
		t.Fatalf("DownloadModel: %v", err)
	}
	reports := 0
	if err := DownloadModel(context.Background(), "whisper-small", func(DownloadProgress) { reports++ }); err != nil {
		t.Fatalf("DownloadModel: %v", err)
	}
	if reports != 0 {
		t.Errorf("%d reports for a downloaded model", reports)
	}
}
