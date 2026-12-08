package kjarni

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeModel leaves in dir what a download of minilm-l6-v2 does: config,
// tokenizer and the smallest safetensors file.
func writeModel(t *testing.T, dir string) {
	t.Helper()
	header := []byte(`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	weights := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	weights = append(weights, header...)
	weights = binary.LittleEndian.AppendUint32(weights, math.Float32bits(1))
	for name, data := range map[string][]byte{
		"config.json":       []byte("{}"),
		"tokenizer.json":    []byte("{}"),
		"model.safetensors": weights,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func code(err error) ErrorCode {
	var k *KjarniError
	if errors.As(err, &k) {
		return k.Code
	}
	return -1
}

// TestTheModelCacheCanBeManaged points the process at a temporary cache, so it
// must not run in parallel with tests that load models.
func TestTheModelCacheCanBeManaged(t *testing.T) {
	requireModelCache(t)
	if _modelImportSym == 0 {
		t.Skip("embedded library lacks the model management functions; stage freshly built kjarni_ffi to run")
	}
	const name = "minilm-l6-v2"
	cache := t.TempDir()
	if err := SetModelCacheDir(cache); err != nil {
		t.Fatal(err)
	}
	defer SetModelCacheDir("")
	if dir, err := ModelCacheDir(); err != nil || dir != cache {
		t.Fatalf("ModelCacheDir = %q, %v; want %q", dir, err, cache)
	}
	folder, err := ModelFolder(name)
	if err != nil || !strings.HasPrefix(folder, cache) {
		t.Fatalf("ModelFolder = %q, %v", folder, err)
	}

	// A partial download.
	if err := os.MkdirAll(folder, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(folder, "model.safetensors.part"), make([]byte, 10), 0o644); err != nil {
		t.Fatal(err)
	}
	if partial, err := IsModelPartial(name); err != nil || !partial {
		t.Fatalf("IsModelPartial = %v, %v", partial, err)
	}
	if n, err := ModelBytesOnDisk(name); err != nil || n != 10 {
		t.Fatalf("ModelBytesOnDisk = %d, %v", n, err)
	}
	if deleted, err := DeleteModel(name); err != nil || !deleted {
		t.Fatalf("DeleteModel = %v, %v", deleted, err)
	}

	// With automatic downloads off, creating the model fails at once.
	if err := SetAutoDownload(false); err != nil {
		t.Fatal(err)
	}
	_, err = NewEmbedder(name, WithQuiet(true))
	SetAutoDownload(true)
	if code(err) != ErrModelNotDownloaded || !strings.Contains(err.Error(), "not downloaded") {
		t.Fatalf("NewEmbedder with downloads off: %v", err)
	}
	if on, _ := AutoDownload(); !on {
		t.Fatal("AutoDownload stayed off")
	}

	// Import: refused without weights, taken whole.
	source := t.TempDir()
	if err := os.WriteFile(filepath.Join(source, "config.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := ImportModel(name, source); code(err) != ErrInvalidConfig {
		t.Fatalf("ImportModel without weights: %v", err)
	}
	writeModel(t, source)
	if err := ImportModel(name, source); err != nil {
		t.Fatal(err)
	}
	if ok, err := IsModelDownloaded(name); err != nil || !ok {
		t.Fatalf("IsModelDownloaded after import = %v, %v", ok, err)
	}
	if deleted, err := DeleteModel(name); err != nil || !deleted {
		t.Fatalf("DeleteModel = %v, %v", deleted, err)
	}
}
