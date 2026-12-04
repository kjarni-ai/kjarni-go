package kjarni

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// TranscriptionStage is what a transcription is doing.
type TranscriptionStage int

const (
	// StageLoadingAudio is reading and resampling the file.
	StageLoadingAudio TranscriptionStage = iota
	// StageEncoding is encoding 30-second window Current of Total.
	StageEncoding
	// StageDecoding is decoding from window Current, of Total. Most of the
	// time goes here.
	StageDecoding
	// StageStitching is joining the windows' text.
	StageStitching
	// StageFindingSpeakers is finding who speaks, chunk Current of Total,
	// with WithSpeakers.
	StageFindingSpeakers
)

// TranscriptionProgress is how far a transcription has got.
type TranscriptionProgress struct {
	Stage TranscriptionStage
	// Current is the items of this stage done, counted from 0.
	Current int
	// Total is the items in this stage; 0 when not known.
	Total int
}

// errCancelled is the C API's KJARNI_ERROR_CANCELLED.
const errCancelled = 8

// TranscribeFileContext transcribes a file as TranscribeFile does, telling
// onProgress, which may be nil, how far it has got, on the calling goroutine.
// When ctx is done the transcription stops, within a token while Whisper
// decodes and at the next chunk otherwise, and ctx.Err() is returned. A panic
// in onProgress stops the transcription and is raised again here.
func (t *Transcriber) TranscribeFileContext(ctx context.Context, path string, onProgress func(TranscriptionProgress)) (*Transcript, error) {
	if _transcriberTranscribeFileWithSym == 0 {
		return nil, errors.New("this Kjarni library cannot report transcription progress; update it")
	}
	pathPtr, keepPath := cString(path)
	defer keepPath()
	return t.controlled(ctx, onProgress, func(cb, userData, token uintptr, raw *ffiTranscription) uintptr {
		r1, _, _ := purego.SyscallN(_transcriberTranscribeFileWithSym, t.handle, pathPtr, cb, userData, token,
			uintptr(unsafe.Pointer(raw)))
		return r1
	})
}

// TranscribeContext transcribes samples as Transcribe does, with progress and
// cancellation as for TranscribeFileContext.
func (t *Transcriber) TranscribeContext(ctx context.Context, samples []float32, sampleRate int, onProgress func(TranscriptionProgress)) (*Transcript, error) {
	if _transcriberTranscribePCMWithSym == 0 {
		return nil, errors.New("this Kjarni library cannot report transcription progress; update it")
	}
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be positive")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	result, err := t.controlled(ctx, onProgress, func(cb, userData, token uintptr, raw *ffiTranscription) uintptr {
		r1, _, _ := purego.SyscallN(_transcriberTranscribePCMWithSym, t.handle, data, uintptr(len(samples)),
			uintptr(sampleRate), cb, userData, token, uintptr(unsafe.Pointer(raw)))
		return r1
	})
	runtime.KeepAlive(samples)
	return result, err
}

// controlled runs call with the shared progress callback, user data naming
// this call's handler, and a native cancel token that ctx cancels.
func (t *Transcriber) controlled(
	ctx context.Context,
	onProgress func(TranscriptionProgress),
	call func(cb, userData, token uintptr, raw *ffiTranscription) uintptr,
) (*Transcript, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil, errors.New("transcriber is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r1, _, _ := purego.SyscallN(_cancelTokenNewSym)
	token := r1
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

	state := &progressState{fn: onProgress, token: token}
	var cb, userData uintptr
	release := func() {}
	if onProgress != nil {
		cb, userData, release = registerProgress(state)
	}
	var raw ffiTranscription
	code := int32(call(cb, userData, token, &raw))
	release()
	close(stop)
	<-watching

	if state.panicked {
		callWithStruct(_transcriptionFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
		panic(state.panicValue)
	}
	if code == errCancelled && ctx.Err() != nil {
		callWithStruct(_transcriptionFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
		return nil, ctx.Err()
	}
	if code != 0 {
		callWithStruct(_transcriptionFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
		return nil, lastError(code)
	}
	return takeTranscription(raw), nil
}

// progressState is one call's progress handler, and the panic it raised.
type progressState struct {
	fn         func(TranscriptionProgress)
	token      uintptr
	panicked   bool
	panicValue any
}

// Progress callbacks share one trampoline, as streaming does: purego never
// releases a callback, and allows about two thousand per process.
var (
	progressOnce sync.Once
	progressCB   uintptr
	progressMu   sync.Mutex
	progressFns  = map[uintptr]*progressState{}
	progressNext uintptr
)

func registerProgress(state *progressState) (cb uintptr, userData uintptr, release func()) {
	progressOnce.Do(func() {
		progressCB = purego.NewCallback(func(stage, current, total, userData uintptr) uintptr {
			progressMu.Lock()
			s := progressFns[userData]
			progressMu.Unlock()
			if s == nil || s.panicked {
				return 0
			}
			// A panic cannot unwind through the C frames below; it is kept,
			// the work cancelled, and raised again once the call returns.
			defer func() {
				if v := recover(); v != nil {
					s.panicked, s.panicValue = true, v
					purego.SyscallN(_cancelTokenCancelSym, s.token)
				}
			}()
			// The stage is a C enum, 32 bits; the rest of its register is not defined.
			s.fn(TranscriptionProgress{
				Stage:   TranscriptionStage(int32(uint32(stage))),
				Current: int(current),
				Total:   int(total),
			})
			return 0
		})
	})
	progressMu.Lock()
	progressNext++
	id := progressNext
	progressFns[id] = state
	progressMu.Unlock()
	return progressCB, id, func() {
		progressMu.Lock()
		delete(progressFns, id)
		progressMu.Unlock()
	}
}
