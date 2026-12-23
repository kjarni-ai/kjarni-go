package kjarni

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"
	"unsafe"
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
	// Voices are each speaker's voice, with WithSpeakers, for those heard
	// alone for at least a second.
	Voices []SpeakerVoice
}

// VoiceEmbeddingDim is the count of numbers in a voice embedding.
const VoiceEmbeddingDim = 192

// SameSpeakerThreshold is the VoiceSimilarity above which two voices are
// taken for the same speaker. Measured on LibriSpeech test-clean: 1% of
// different speakers' 3 s clips score above it.
const SameSpeakerThreshold float32 = 0.30

// SpeakerVoice is a speaker's voice in a transcript, to recognise them in
// another.
type SpeakerVoice struct {
	// Speaker is the speaker, as numbered in segments and words.
	Speaker int
	// Embedding is ECAPA-TDNN's 192 numbers for the voice; compare two with
	// VoiceSimilarity, or pass them back with WithKnownVoices.
	Embedding []float32
	// SpeechSecs is the seconds of the speaker's speech, heard alone, it was
	// taken from.
	SpeechSecs float32
	// Name is the known voice it matched, or nil.
	Name *string
}

// VoiceSimilarity is how alike two voice embeddings are, from -1 to 1
// (cosine similarity); 0 when their lengths differ or either is all zeros.
func VoiceSimilarity(a, b []float32) float32 {
	if len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return float32(dot / math.Sqrt(na*nb))
}

// ToSRT formats the transcript as SubRip (.srt) subtitle text. A transcript
// with text but no segments becomes one cue from 0 to its duration. A speaker
// whose voice in Voices has a Name is labelled with it ("Host: "); the others
// "Speaker 1: ".
func (t *Transcript) ToSRT() (string, error) {
	return t.subtitles(_transcriptionSRTSym)
}

// ToVTT formats the transcript as WebVTT (.vtt) subtitle text. A transcript
// with text but no segments becomes one cue from 0 to its duration. A speaker
// whose voice in Voices has a Name has it in the voice span ("<v Host>"); the
// others "<v Speaker 1>".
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

	// Speakers' names, for the labels; the embeddings are not needed.
	var voices []ffiSpeakerVoice
	for _, v := range t.Voices {
		if v.Name == nil || *v.Name == "" {
			continue
		}
		p, keep := cString(*v.Name)
		defer keep()
		voices = append(voices, ffiSpeakerVoice{Speaker: int32(v.Speaker), SpeechSecs: v.SpeechSecs, Name: p})
	}

	c := ffiTranscription{
		Text:         textPtr,
		Language:     languagePtr,
		DurationSecs: t.DurationSecs,
		Len:          uintptr(len(raw)),
		VoicesLen:    uintptr(len(voices)),
	}
	if len(raw) > 0 {
		c.Segments = uintptr(unsafe.Pointer(&raw[0]))
	}
	if len(voices) > 0 {
		c.Voices = uintptr(unsafe.Pointer(&voices[0]))
	}

	var out uintptr
	r1, ffiErr := ffiCall(sym, uintptr(unsafe.Pointer(&c)), uintptr(unsafe.Pointer(&out)))
	runtime.KeepAlive(raw)
	runtime.KeepAlive(voices)
	runtime.KeepAlive(&c)
	if code := int32(r1); code != 0 {
		return "", ffiErr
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
	r1, ffiErr := ffiCall(sym, data, uintptr(len(raw)), uintptr(unsafe.Pointer(&out)))
	for _, keep := range keeps {
		keep()
	}
	runtime.KeepAlive(raw)

	if code := int32(r1); code != 0 {
		return "", ffiErr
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
	NumSpeakers    int32
	// Known voices: names, embeddings one after another, and their count.
	KnownVoiceNames      uintptr
	KnownVoiceEmbeddings uintptr
	KnownVoicesLen       uintptr
}

type ffiSpeakerVoice struct {
	Speaker    int32
	SpeechSecs float32
	Name       uintptr
	Embedding  [VoiceEmbeddingDim]float32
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
	Voices       uintptr
	VoicesLen    uintptr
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
		NumSpeakers:    int32(o.numSpeakers),
	}
	known, err := newKnownVoices(o.knownVoices)
	if err != nil {
		return nil, err
	}
	defer known.release()
	config.KnownVoiceNames, config.KnownVoiceEmbeddings, config.KnownVoicesLen = known.pointers()
	var handle uintptr
	r1, ffiErr := ffiCall(_transcriberNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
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
	r1, ffiErr := ffiCall(_transcriberTranscribeFileSym, t.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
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
	r1, ffiErr := ffiCall(_transcriberTranscribePCMSym, t.handle, data, uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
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
	out.Voices = takeVoices(raw.Voices, raw.VoicesLen)
	return out
}

// takeVoices copies out n voices at ptr; the library frees them.
func takeVoices(ptr, n uintptr) []SpeakerVoice {
	if n == 0 || ptr == 0 {
		return nil
	}
	var out []SpeakerVoice
	for _, v := range unsafe.Slice((*ffiSpeakerVoice)(unsafe.Pointer(ptr)), n) {
		voice := SpeakerVoice{
			Speaker:    int(v.Speaker),
			Embedding:  append([]float32(nil), v.Embedding[:]...),
			SpeechSecs: v.SpeechSecs,
		}
		if v.Name != 0 {
			name := goString(v.Name)
			voice.Name = &name
		}
		out = append(out, voice)
	}
	return out
}

// knownVoices holds known voices as the C arrays the library reads, until
// release.
type knownVoices struct {
	names   []uintptr
	numbers []float32
	keep    []func()
}

func newKnownVoices(voices map[string][]float32) (*knownVoices, error) {
	k := &knownVoices{}
	for _, name := range sortedNames(voices) {
		embedding := voices[name]
		if len(embedding) != VoiceEmbeddingDim {
			k.release()
			return nil, fmt.Errorf("the voice %q has %d numbers, not %d", name, len(embedding), VoiceEmbeddingDim)
		}
		ptr, keep := cString(name)
		k.keep = append(k.keep, keep)
		k.names = append(k.names, ptr)
		k.numbers = append(k.numbers, embedding...)
	}
	return k, nil
}

// pointers are the names, the embeddings and how many, for a config.
func (k *knownVoices) pointers() (uintptr, uintptr, uintptr) {
	if len(k.names) == 0 {
		return 0, 0, 0
	}
	return uintptr(unsafe.Pointer(&k.names[0])), uintptr(unsafe.Pointer(&k.numbers[0])), uintptr(len(k.names))
}

func (k *knownVoices) release() {
	for _, keep := range k.keep {
		keep()
	}
	runtime.KeepAlive(k.names)
	runtime.KeepAlive(k.numbers)
}

// sortedNames are the keys of voices in order, so a config is the same from
// run to run.
func sortedNames(voices map[string][]float32) []string {
	names := make([]string, 0, len(voices))
	for name := range voices {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
