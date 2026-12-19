package kjarni

import (
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type ffiVadConfig struct {
	Threshold     float32
	MinSpeechMs   uint32
	MinSilenceMs  uint32
	SpeechPadMs   uint32
	MaxSpeechSecs float32
	Quiet         int32
}

type ffiSpeechSegment struct {
	Start float32
	End   float32
}

type ffiSpeechDetection struct {
	Segments     uintptr
	Len          uintptr
	DurationSecs float32
	_            int32 // padding
}

// SpeechSegment is one stretch of speech, in seconds from the start of the
// recording.
type SpeechSegment struct {
	Start, End float32
}

// SpeechDetection is when anyone speaks in a recording.
type SpeechDetection struct {
	// Segments are in order and do not overlap.
	Segments []SpeechSegment
	// Duration is the recording's length in seconds.
	Duration float32
}

// SpeechSecs is the seconds of speech in all.
func (d *SpeechDetection) SpeechSecs() float32 {
	var total float32
	for _, s := range d.Segments {
		total += s.End - s.Start
	}
	return total
}

// VoiceDetector finds when anyone speaks in a recording or a stream, with
// Silero VAD (1.2 MB, one CPU thread).
type VoiceDetector struct {
	handle    uintptr
	threshold float32
	mu        sync.Mutex
	closed    bool
}

func errNoVad() error {
	return errors.New("this Kjarni library has no voice detection; update it")
}

// NewVoiceDetector loads Silero VAD, downloading it (1.2 MB) on first use.
// WithSpeechThreshold, WithMinSpeech, WithMinSilence, WithSpeechPad and
// WithMaxSpeech change Silero's defaults; WithQuiet hides download progress.
func NewVoiceDetector(opts ...Option) (*VoiceDetector, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _vadNewSym == 0 {
		return nil, errNoVad()
	}
	o := applyOptions(opts)
	config := ffiVadConfig{
		Threshold:    0.5,
		MinSpeechMs:  250,
		MinSilenceMs: 100,
		SpeechPadMs:  30,
		Quiet:        boolToInt(o.quiet),
	}
	if o.speechThreshold != nil {
		config.Threshold = *o.speechThreshold
	}
	for _, f := range []struct {
		value *int
		into  *uint32
		name  string
	}{
		{o.minSpeechMs, &config.MinSpeechMs, "min speech"},
		{o.minSilenceMs, &config.MinSilenceMs, "min silence"},
		{o.speechPadMs, &config.SpeechPadMs, "speech pad"},
	} {
		if f.value == nil {
			continue
		}
		if *f.value < 0 {
			return nil, errors.New(f.name + " must not be negative")
		}
		*f.into = uint32(*f.value)
	}
	if o.maxSpeechSecs < 0 {
		return nil, errors.New("max speech must be above 0")
	}
	config.MaxSpeechSecs = o.maxSpeechSecs
	var handle uintptr
	r1, ffiErr := ffiCall(_vadNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &VoiceDetector{handle: handle, threshold: config.Threshold}, nil
}

// takeSpeechDetection copies out and frees what the library wrote.
func takeSpeechDetection(raw *ffiSpeechDetection) *SpeechDetection {
	defer callWithStruct(_speechDetectionFreeSym, unsafe.Pointer(raw), unsafe.Sizeof(*raw))
	d := &SpeechDetection{
		Segments: make([]SpeechSegment, int(raw.Len)),
		Duration: raw.DurationSecs,
	}
	if raw.Len == 0 || raw.Segments == 0 {
		return d
	}
	for i, s := range unsafe.Slice((*ffiSpeechSegment)(unsafe.Pointer(raw.Segments)), int(raw.Len)) {
		d.Segments[i] = SpeechSegment{Start: s.Start, End: s.End}
	}
	return d
}

// DetectFile finds when anyone speaks in an audio file (WAV, MP3, FLAC, OGG
// and others).
func (v *VoiceDetector) DetectFile(path string) (*SpeechDetection, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, errors.New("voice detector is closed")
	}
	pathPtr, keepPath := cString(path)
	defer keepPath()
	var raw ffiSpeechDetection
	r1, ffiErr := ffiCall(_vadDetectFileSym, v.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	result := takeSpeechDetection(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Detect finds when anyone speaks in mono samples in -1..1 at any sample
// rate.
func (v *VoiceDetector) Detect(samples []float32, sampleRate int) (*SpeechDetection, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, errors.New("voice detector is closed")
	}
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var raw ffiSpeechDetection
	r1, ffiErr := ffiCall(_vadDetectAudioSym, v.handle, data, uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	result := takeSpeechDetection(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Stream starts voice detection over a stream of mono audio at sampleRate.
// The stream outlives the detector; close it when done.
func (v *VoiceDetector) Stream(sampleRate int) (*VoiceStream, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, errors.New("voice detector is closed")
	}
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var handle uintptr
	r1, ffiErr := ffiCall(_vadStreamNewSym, v.handle, uintptr(sampleRate), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &VoiceStream{handle: handle, threshold: v.threshold}, nil
}

// Close releases the model. Streams made from it keep working. Safe to call
// more than once.
func (v *VoiceDetector) Close() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil
	}
	v.closed = true
	purego.SyscallN(_vadFreeSym, v.handle)
	v.handle = 0
	return nil
}

// VoiceStream is voice detection over a stream: push samples as they arrive,
// in any amounts, and get a probability of speech for every 32 ms.
type VoiceStream struct {
	handle    uintptr
	threshold float32
	mu        sync.Mutex
	closed    bool
}

func takeProbabilities(arr *ffiFloatArray) []float32 {
	defer freeFloatArray(*arr)
	out := make([]float32, int(arr.Len))
	if arr.Len > 0 && arr.Data != 0 {
		copy(out, unsafe.Slice((*float32)(unsafe.Pointer(arr.Data)), int(arr.Len)))
	}
	return out
}

// Push gives the probabilities of the 32 ms frames samples complete, often
// none.
func (s *VoiceStream) Push(samples []float32) ([]float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, errors.New("voice stream is closed")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var arr ffiFloatArray
	r1, ffiErr := ffiCall(_vadStreamPushSym, s.handle, data, uintptr(len(samples)), uintptr(unsafe.Pointer(&arr)))
	runtime.KeepAlive(samples)
	probs := takeProbabilities(&arr)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return probs, nil
}

// Finish gives the last frames' probabilities, the final one padded with
// silence.
func (s *VoiceStream) Finish() ([]float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, errors.New("voice stream is closed")
	}
	var arr ffiFloatArray
	r1, ffiErr := ffiCall(_vadStreamFinishSym, s.handle, uintptr(unsafe.Pointer(&arr)))
	probs := takeProbabilities(&arr)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return probs, nil
}

// IsSpeech says whether a probability counts as speech, by the detector's
// threshold.
func (s *VoiceStream) IsSpeech(probability float32) bool {
	return probability >= s.threshold
}

// Close releases the stream. Safe to call more than once.
func (s *VoiceStream) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	purego.SyscallN(_vadStreamFreeSym, s.handle)
	s.handle = 0
	return nil
}
