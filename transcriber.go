package kjarni

import (
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Segment is one timed piece of a transcript, in seconds from the start.
type Segment struct {
	Start float32
	End   float32
	Text  string
	// Speaker says who said it, numbered from 0 in the order speakers are
	// first heard, with WithSpeakers; otherwise nil. Subtitles label a
	// segment with a speaker as "Speaker 1", numbered from 1.
	Speaker *int
	// Words are its words, with WithWordTimestamps or WithSpeakers.
	Words []Word
}

// Word is a word of a transcript and when it was spoken, in seconds from the
// start.
type Word struct {
	// Text is the word with its leading space and attached punctuation.
	Text  string
	Start float32
	End   float32
	// Speaker says who said it, as in Segment.Speaker.
	Speaker *int
	// Probability is how sure the model was of the word, 0 to 1: Whisper's
	// mean probability of its tokens. Nil for models that give none (Kyutai).
	Probability *float32
}

// Transcript is the result of transcribing audio.
type Transcript struct {
	Text string
	// Language is the ISO code transcribed: the one given, or the one detected.
	Language     string
	DurationSecs float32
	Segments     []Segment
}

// ToSRT formats the transcript as SubRip (.srt) subtitle text. A transcript
// with text but no segments becomes one cue from 0 to its duration.
func (t *Transcript) ToSRT() (string, error) {
	return t.subtitles(_transcriptionSRTSym)
}

// ToVTT formats the transcript as WebVTT (.vtt) subtitle text. A transcript
// with text but no segments becomes one cue from 0 to its duration.
func (t *Transcript) ToVTT() (string, error) {
	return t.subtitles(_transcriptionVTTSym)
}

func (t *Transcript) subtitles(sym uintptr) (string, error) {
	if err := ensureInit(); err != nil {
		return "", err
	}
	if sym == 0 {
		return "", errors.New("this Kjarni library cannot format a whole transcript; update it")
	}
	if t == nil {
		t = &Transcript{}
	}

	textPtr, keepText := cString(t.Text)
	defer keepText()
	languagePtr, keepLanguage := cString(t.Language)
	defer keepLanguage()

	var raw []ffiTranscriptionSegment
	keeps := make([]func(), len(t.Segments))
	if len(t.Segments) > 0 {
		raw = make([]ffiTranscriptionSegment, len(t.Segments))
		for i, seg := range t.Segments {
			var p uintptr
			p, keeps[i] = cString(seg.Text)
			raw[i] = ffiTranscriptionSegment{Start: seg.Start, End: seg.End, Text: p, Speaker: speakerCode(seg.Speaker)}
		}
	}
	defer func() {
		for _, k := range keeps {
			k()
		}
	}()

	c := ffiTranscription{
		Text:         textPtr,
		Language:     languagePtr,
		DurationSecs: t.DurationSecs,
		Len:          uintptr(len(raw)),
	}
	if len(raw) > 0 {
		c.Segments = uintptr(unsafe.Pointer(&raw[0]))
	}

	var out uintptr
	r1, _, _ := purego.SyscallN(sym, uintptr(unsafe.Pointer(&c)), uintptr(unsafe.Pointer(&out)))
	runtime.KeepAlive(raw)
	runtime.KeepAlive(&c)
	if code := int32(r1); code != 0 {
		return "", lastError(code)
	}
	return takeString(out), nil
}

// SegmentsToSRT formats timed segments as SubRip (.srt) subtitle text.
// Long segments are wrapped on word boundaries at around 42 characters per
// line and at most 2 lines per cue, with timestamps split proportionally.
func SegmentsToSRT(segments []Segment) (string, error) {
	return formatSubtitles(segments, _transcriptionToSRTSym)
}

// SegmentsToVTT formats timed segments as WebVTT (.vtt) subtitle text.
// Always starts with the WEBVTT header. Long segments are wrapped on word
// boundaries at around 42 characters per line and at most 2 lines per cue,
// with timestamps split proportionally.
func SegmentsToVTT(segments []Segment) (string, error) {
	return formatSubtitles(segments, _transcriptionToVTTSym)
}

func formatSubtitles(segments []Segment, sym uintptr) (string, error) {
	if err := ensureInit(); err != nil {
		return "", err
	}
	if sym == 0 {
		return "", errors.New("this Kjarni library has no subtitle formatting; update it")
	}

	var data uintptr
	var raw []ffiTranscriptionSegment
	var keeps []func()
	if len(segments) > 0 {
		raw = make([]ffiTranscriptionSegment, len(segments))
		keeps = make([]func(), len(segments))
		for i, seg := range segments {
			var textPtr uintptr
			textPtr, keeps[i] = cString(seg.Text)
			raw[i] = ffiTranscriptionSegment{
				Start:   seg.Start,
				End:     seg.End,
				Text:    textPtr,
				Speaker: speakerCode(seg.Speaker),
			}
		}
		data = uintptr(unsafe.Pointer(&raw[0]))
	}

	var out uintptr
	r1, _, _ := purego.SyscallN(sym, data, uintptr(len(raw)), uintptr(unsafe.Pointer(&out)))
	for _, keep := range keeps {
		keep()
	}
	runtime.KeepAlive(raw)

	if code := int32(r1); code != 0 {
		return "", lastError(code)
	}
	return takeString(out), nil
}

type ffiTranscriberConfig struct {
	Device    int32
	_         int32 // padding
	ModelName uintptr
	Language  uintptr
	Translate int32
	Quiet     int32
	ModelPath uintptr
	// Word times and speakers.
	WordTimestamps int32
	Speakers       int32
	Prompt         uintptr
	MaxSpeakers    int32
	_              int32 // padding
}

type ffiTranscriptionSegment struct {
	Start   float32
	End     float32
	Text    uintptr
	Speaker int32
	_       int32 // padding
}

type ffiTranscriptionWord struct {
	Start       float32
	End         float32
	Text        uintptr
	Speaker     int32
	Probability float32
	Segment     uintptr
}

type ffiTranscription struct {
	Text         uintptr
	Language     uintptr
	DurationSecs float32
	_            int32 // padding
	Segments     uintptr
	Len          uintptr
	Words        uintptr
	WordsLen     uintptr
}

// speakerCode is a speaker as the C API takes it: -1 for none.
func speakerCode(speaker *int) int32 {
	if speaker == nil || *speaker < 0 {
		return -1
	}
	return int32(*speaker)
}

// speakerOf is a speaker from the C API, where -1 is none.
func speakerOf(code int32) *int {
	if code < 0 {
		return nil
	}
	s := int(code)
	return &s
}

// probabilityOf is a word's probability from the C API, where -1 is none.
func probabilityOf(p float32) *float32 {
	if p < 0 {
		return nil
	}
	return &p
}

// Transcriber turns speech into text with Whisper, Kyutai or Qwen3-ASR.
type Transcriber struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// NewTranscriber loads a speech-to-text model (Whisper, Kyutai or Qwen3-ASR),
// downloading it on first use. Pass "" for whisper-small. When WithModelPath
// is given, the model name is ignored and the folder's own config decides the
// model family: config-moshi-server.toml (in the folder or model/) or
// config.json with "model_type": "stt" loads Kyutai, "whisper" loads Whisper,
// and "qwen3_asr" loads Qwen3-ASR. For example, a local Icelandic Kyutai
// fine-tune loads with NewTranscriber("", WithModelPath("/path/to/kyutai-icelandic"))
// and works with Live. See WithLanguage and WithTranslate.
func NewTranscriber(model string, opts ...Option) (*Transcriber, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	o := applyOptions(opts)

	modelPtr, keepModel := cStringOrNull(model)
	defer keepModel()
	languagePtr, keepLanguage := cStringOrNull(o.language)
	defer keepLanguage()
	modelPath, keepModelPath := cStringOrNull(o.modelPath)
	defer keepModelPath()
	prompt, keepPrompt := cStringOrNull(o.prompt)
	defer keepPrompt()

	config := ffiTranscriberConfig{
		Device:    deviceCode(o.device),
		ModelName: modelPtr,
		Language:  languagePtr,
		Translate: boolToInt(o.translate),
		Quiet:     boolToInt(o.quiet),
		ModelPath: modelPath,

		WordTimestamps: boolToInt(o.wordTimestamps),
		Speakers:       boolToInt(o.speakers),
		Prompt:         prompt,
		MaxSpeakers:    int32(o.maxSpeakers),
	}
	var handle uintptr
	r1, _, _ := purego.SyscallN(_transcriberNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	return &Transcriber{handle: handle}, nil
}

// TranscribeFile transcribes a wav, mp3, flac, ogg, oga, opus, m4a, mp4, aac, webm, weba or mkv file.
func (t *Transcriber) TranscribeFile(path string) (*Transcript, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil, errors.New("transcriber is closed")
	}

	pathPtr, keepPath := cString(path)
	defer keepPath()
	var raw ffiTranscription
	r1, _, _ := purego.SyscallN(_transcriberTranscribeFileSym, t.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	return takeTranscription(raw), nil
}

// Transcribe transcribes mono samples in -1..1 at any sample rate.
func (t *Transcriber) Transcribe(samples []float32, sampleRate int) (*Transcript, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil, errors.New("transcriber is closed")
	}
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be positive")
	}

	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var raw ffiTranscription
	r1, _, _ := purego.SyscallN(_transcriberTranscribePCMSym, t.handle, data, uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	return takeTranscription(raw), nil
}

// Close releases the model. Safe to call more than once.
func (t *Transcriber) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	t.closed = true
	_transcriberFree(t.handle)
	t.handle = 0
	return nil
}

func takeTranscription(raw ffiTranscription) *Transcript {
	defer callWithStruct(_transcriptionFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))

	out := &Transcript{
		Text:         goString(raw.Text),
		Language:     goString(raw.Language),
		DurationSecs: raw.DurationSecs,
		Segments:     make([]Segment, raw.Len),
	}
	if raw.Len > 0 {
		segs := unsafe.Slice((*ffiTranscriptionSegment)(unsafe.Pointer(raw.Segments)), raw.Len)
		for i, s := range segs {
			out.Segments[i] = Segment{Start: s.Start, End: s.End, Text: goString(s.Text), Speaker: speakerOf(s.Speaker)}
		}
	}
	if raw.WordsLen > 0 {
		words := unsafe.Slice((*ffiTranscriptionWord)(unsafe.Pointer(raw.Words)), raw.WordsLen)
		for _, w := range words {
			if w.Segment < raw.Len {
				seg := &out.Segments[w.Segment]
				seg.Words = append(seg.Words, Word{Text: goString(w.Text), Start: w.Start, End: w.End, Speaker: speakerOf(w.Speaker), Probability: probabilityOf(w.Probability)})
			}
		}
	}
	return out
}
