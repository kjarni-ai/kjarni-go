package kjarni

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// SpeakerModel is the model WithSpeakers loads to tell speakers apart.
const SpeakerModel = "nemotron-diarization"

// DownloadProgress is how far a model download has got.
type DownloadProgress struct {
	// File is the file arriving.
	File string
	// FileDone is its bytes on disk, including any from an earlier,
	// interrupted download.
	FileDone uint64
	// FileTotal is its size; 0 when the server does not say.
	FileTotal uint64
	// Done is the bytes this download has fetched so far, across its files.
	Done uint64
}

var errNoModelCache = errors.New("this Kjarni library cannot manage the model cache; update it")

// IsModelDownloaded says whether the model name, such as "whisper-small", is
// in the model cache.
func IsModelDownloaded(name string) (bool, error) {
	if err := ensureInit(); err != nil {
		return false, err
	}
	if _modelIsDownloadedSym == 0 {
		return false, errNoModelCache
	}
	namePtr, keep := cString(name)
	defer keep()
	var out int32
	r1, _, _ := purego.SyscallN(_modelIsDownloadedSym, namePtr, uintptr(unsafe.Pointer(&out)))
	if code := int32(r1); code != 0 {
		return false, lastError(code)
	}
	return out != 0, nil
}

// callModels runs sym with args, returning the engine's error for a non-zero code.
func callModels(sym uintptr, args ...uintptr) error {
	if err := ensureInit(); err != nil {
		return err
	}
	if sym == 0 {
		return errNoModelCache
	}
	if code := int32(callSym(sym, args...)); code != 0 {
		return lastError(code)
	}
	return nil
}

func callSym(sym uintptr, args ...uintptr) uintptr {
	r1, _, _ := purego.SyscallN(sym, args...)
	return r1
}

// ModelCacheDir is the model cache folder in use: the one SetModelCacheDir
// set, else KJARNI_CACHE_DIR, else the platform's cache folder.
func ModelCacheDir() (string, error) {
	var out uintptr
	if err := callModels(_modelsCacheDirSym, uintptr(unsafe.Pointer(&out))); err != nil {
		return "", err
	}
	return takeString(out), nil
}

// SetModelCacheDir makes dir the model cache for this process, for models
// created afterwards; "" goes back to KJARNI_CACHE_DIR and the default.
func SetModelCacheDir(dir string) error {
	dirPtr, keep := cStringOrNull(dir)
	defer keep()
	return callModels(_modelsSetCacheDirSym, dirPtr)
}

// AutoDownload says whether creating a model downloads it when it is missing,
// which is the default.
func AutoDownload() (bool, error) {
	if err := ensureInit(); err != nil {
		return false, err
	}
	if _modelsAutoDlSym == 0 {
		return false, errNoModelCache
	}
	return int32(callSym(_modelsAutoDlSym)) != 0, nil
}

// SetAutoDownload with false makes creating a model that is not downloaded
// fail at once with ErrModelNotDownloaded, rather than fetch it: download it
// first with DownloadModel.
func SetAutoDownload(on bool) error {
	if err := ensureInit(); err != nil {
		return err
	}
	if _modelsSetAutoDlSym == 0 {
		return errNoModelCache
	}
	var v uintptr
	if on {
		v = 1
	}
	callSym(_modelsSetAutoDlSym, v)
	return nil
}

// ModelFolder is the model's folder in the cache, whether or not it is there.
func ModelFolder(name string) (string, error) {
	namePtr, keep := cString(name)
	defer keep()
	var out uintptr
	if err := callModels(_modelFolderSym, namePtr, uintptr(unsafe.Pointer(&out))); err != nil {
		return "", err
	}
	return takeString(out), nil
}

// ModelBytesOnDisk is the bytes in the model's folder, a partial download
// included.
func ModelBytesOnDisk(name string) (uint64, error) {
	namePtr, keep := cString(name)
	defer keep()
	var out uint64
	err := callModels(_modelBytesOnDiskSym, namePtr, uintptr(unsafe.Pointer(&out)))
	return out, err
}

// IsModelPartial says whether the model's folder holds an interrupted
// download, which the next DownloadModel resumes.
func IsModelPartial(name string) (bool, error) {
	namePtr, keep := cString(name)
	defer keep()
	var out int32
	err := callModels(_modelIsPartialSym, namePtr, uintptr(unsafe.Pointer(&out)))
	return out != 0, err
}

// DeleteModel deletes the model from the cache, a partial download included,
// and says whether there was anything to delete. It fails with ErrModelInUse
// while the model is loaded in this process.
func DeleteModel(name string) (bool, error) {
	namePtr, keep := cString(name)
	defer keep()
	var out int32
	err := callModels(_modelDeleteSym, namePtr, uintptr(unsafe.Pointer(&out)))
	return out != 0, err
}

// ImportModel copies a model into the cache from folder, for a machine with no
// connection. folder holds what a download leaves: config.json, the tokenizer,
// and model.safetensors or a sharded index with every shard. It fails with
// ErrInvalidConfig when files are missing, and ErrModelInUse while the model
// is loaded.
func ImportModel(name, folder string) error {
	namePtr, keepName := cString(name)
	defer keepName()
	folderPtr, keepFolder := cString(folder)
	defer keepFolder()
	return callModels(_modelImportSym, namePtr, folderPtr)
}

// ModelDownloadBytes is about how many bytes downloading name fetches.
func ModelDownloadBytes(name string) (uint64, error) {
	if err := ensureInit(); err != nil {
		return 0, err
	}
	if _modelDownloadBytesSym == 0 {
		return 0, errNoModelCache
	}
	namePtr, keep := cString(name)
	defer keep()
	var out uint64
	r1, _, _ := purego.SyscallN(_modelDownloadBytesSym, namePtr, uintptr(unsafe.Pointer(&out)))
	if code := int32(r1); code != 0 {
		return 0, lastError(code)
	}
	return out, nil
}

// DownloadModel downloads name into the model cache unless it is there,
// resuming an interrupted or cancelled download. onProgress, which may be nil,
// is told about every megabyte, on the calling goroutine. When ctx is done the
// download stops, keeps what arrived, and ctx.Err() is returned. A panic in
// onProgress stops it and is raised again here.
func DownloadModel(ctx context.Context, name string, onProgress func(DownloadProgress)) error {
	if err := ensureInit(); err != nil {
		return err
	}
	if _modelDownloadSym == 0 || _cancelTokenNewSym == 0 {
		return errNoModelCache
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	namePtr, keep := cString(name)
	defer keep()
	token, _, _ := purego.SyscallN(_cancelTokenNewSym)
	defer purego.SyscallN(_cancelTokenFreeSym, token)

	stop := make(chan struct{})
	watching := make(chan struct{})
	go func() {
		defer close(watching)
		select {
		case <-ctx.Done():
			purego.SyscallN(_cancelTokenCancelSym, token)
		case <-stop:
		}
	}()

	state := &downloadState{fn: onProgress, token: token}
	var cb, userData uintptr
	release := func() {}
	if onProgress != nil {
		cb, userData, release = registerDownload(state)
	}
	r1, _, _ := purego.SyscallN(_modelDownloadSym, namePtr, cb, userData, token)
	runtime.KeepAlive(state)
	release()
	close(stop)
	<-watching

	if state.panicked {
		panic(state.panicValue)
	}
	code := int32(r1)
	if code == errCancelled && ctx.Err() != nil {
		return ctx.Err()
	}
	if code != 0 {
		return lastError(code)
	}
	return nil
}

type downloadState struct {
	fn         func(DownloadProgress)
	token      uintptr
	panicked   bool
	panicValue any
}

// Download callbacks share one trampoline, as progress callbacks do.
var (
	downloadOnce sync.Once
	downloadCB   uintptr
	downloadMu   sync.Mutex
	downloadFns  = map[uintptr]*downloadState{}
	downloadNext uintptr
)

func registerDownload(state *downloadState) (cb uintptr, userData uintptr, release func()) {
	downloadOnce.Do(func() {
		downloadCB = purego.NewCallback(func(file, fileDone, fileTotal, done, userData uintptr) uintptr {
			downloadMu.Lock()
			s := downloadFns[userData]
			downloadMu.Unlock()
			if s == nil || s.panicked {
				return 0
			}
			defer func() {
				if v := recover(); v != nil {
					s.panicked, s.panicValue = true, v
					purego.SyscallN(_cancelTokenCancelSym, s.token)
				}
			}()
			s.fn(DownloadProgress{
				File:      goString(file),
				FileDone:  uint64(fileDone),
				FileTotal: uint64(fileTotal),
				Done:      uint64(done),
			})
			return 0
		})
	})
	downloadMu.Lock()
	downloadNext++
	id := downloadNext
	downloadFns[id] = state
	downloadMu.Unlock()
	return downloadCB, id, func() {
		downloadMu.Lock()
		delete(downloadFns, id)
		downloadMu.Unlock()
	}
}
