package kjarni

import (
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// LiveWord is a word heard live, and when it was spoken, in seconds from the
// start of the session.
type LiveWord struct {
	Text  string
	Start float32
	// IsFinal tells whether the word is settled. Words that are not come
	// last in a push and may still change: the next push's replace them.
	IsFinal bool
	// Speaker says who said it, with WithSpeakers: numbered from 0 in the
	// order the session's words first name them. Nil without speakers, when
	// no one was heard, and on a word not final that the speaker model has
	// not heard to its end. A word stays not final until it has, about a
	// second, and its speaker then does not change.
	Speaker *int
}

type ffiLiveWord struct {
	Start   float32
	IsFinal bool
	Speaker int8
	_       [2]byte // padding
	Text    uintptr
}

type ffiLiveWords struct {
	Words uintptr
	Len   uintptr
}

// LiveTranscription is a transcription fed audio as it is recorded, from
// Transcriber.Live. Close it when done; call Finish first for the words after
// the last of the audio.
type LiveTranscription struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// Live starts transcribing audio as it is recorded, such as from a microphone:
// push mono samples at sampleRate as they arrive and get back the words they
// complete. A Kyutai model, such as "kyutai-stt-1b-en-fr", gives each word
// once, final, about half a second behind the speech. Whisper and Qwen3-ASR
// give words tentative first and final a second or more later: a push returns
// the newly final words, then the tentative ones, which replace the previous
// push's.
//
// The session keeps the model loaded, so the transcriber may be closed first.
func (t *Transcriber) Live(sampleRate int) (*LiveTranscription, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil, errors.New("transcriber is closed")
	}
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be positive")
	}
	if _transcriberLiveSym == 0 {
		return nil, errors.New("this build of the kjarni library has no live transcription; update it")
	}
	var handle uintptr
	r1, ffiErr := ffiCall(_transcriberLiveSym, t.handle, uintptr(sampleRate), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	l := &LiveTranscription{handle: handle}
	runtime.SetFinalizer(l, (*LiveTranscription).Close)
	return l, nil
}

// Push adds mono samples in -1..1 at the session's sample rate, any number at a
// time, and returns the words they complete, possibly none.
func (l *LiveTranscription) Push(samples []float32) ([]LiveWord, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil, errors.New("live transcription is closed")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var raw ffiLiveWords
	r1, ffiErr := ffiCall(_livePushSym, l.handle, data, uintptr(len(samples)), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	words := takeLiveWords(raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return words, nil
}

// Finish ends the session and returns the words still to come. Pushing
// afterwards is an error.
func (l *LiveTranscription) Finish() ([]LiveWord, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil, errors.New("live transcription is closed")
	}
	var raw ffiLiveWords
	r1, ffiErr := ffiCall(_liveFinishSym, l.handle, uintptr(unsafe.Pointer(&raw)))
	words := takeLiveWords(raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return words, nil
}

// Close releases the session. Safe to call more than once.
func (l *LiveTranscription) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	purego.SyscallN(_liveFreeSym, l.handle)
	l.handle = 0
	runtime.SetFinalizer(l, nil)
	return nil
}

// takeLiveWords copies the words out and frees them.
func takeLiveWords(raw ffiLiveWords) []LiveWord {
	defer callWithStruct(_liveWordsFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
	out := make([]LiveWord, raw.Len)
	if raw.Len > 0 {
		words := unsafe.Slice((*ffiLiveWord)(unsafe.Pointer(raw.Words)), raw.Len)
		for i, w := range words {
			out[i] = LiveWord{Text: goString(w.Text), Start: w.Start, IsFinal: w.IsFinal}
			if w.Speaker >= 0 {
				speaker := int(w.Speaker)
				out[i].Speaker = &speaker
			}
		}
	}
	return out
}

// TranslatedCaption is a caption of a live transcription and its translation,
// from LiveTranscription.Captions.
type TranslatedCaption struct {
	// Text is what was said, its final words joined by spaces.
	Text string
	// Translation is Text in the target language.
	Translation string
	// Start and End are when its first and last words were spoken, in
	// seconds from the start of the session.
	Start, End float32
	// Speaker says who said it, as LiveWord.Speaker.
	Speaker *int
}

type ffiTranslatedCaption struct {
	Start       float32
	End         float32
	Speaker     int32
	_           [4]byte // padding
	Text        uintptr
	Translation uintptr
}

type ffiTranslatedCaptions struct {
	Captions uintptr
	Len      uintptr
}

// Translate also translates the session's captions from `from` into `to`, each
// once its words are final: a sentence, a speaker's words up to a new speaker,
// or 60 words. Collect them with Captions after a push or finish. The session
// shares the translator's model, so the translator may be closed first.
func (l *LiveTranscription) Translate(translator *Translator, from, to string) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return errors.New("live transcription is closed")
	}
	if _liveTranslateSym == 0 {
		return errors.New("this build of the kjarni library has no live translation; update it")
	}
	translator.mu.Lock()
	defer translator.mu.Unlock()
	if translator.closed {
		return errors.New("translator is closed")
	}
	cFrom, keepFrom := cString(from)
	defer keepFrom()
	cTo, keepTo := cString(to)
	defer keepTo()
	r1, ffiErr := ffiCall(_liveTranslateSym, l.handle, translator.handle, cFrom, cTo)
	if code := int32(r1); code != 0 {
		return ffiErr
	}
	return nil
}

// Captions returns the captions translated since the last call, in order. A
// translation that failed is the error here, once; the captions after it are
// not translated.
func (l *LiveTranscription) Captions() ([]TranslatedCaption, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil, errors.New("live transcription is closed")
	}
	if _liveCaptionsSym == 0 {
		return nil, nil
	}
	var raw ffiTranslatedCaptions
	r1, ffiErr := ffiCall(_liveCaptionsSym, l.handle, uintptr(unsafe.Pointer(&raw)))
	captions := takeCaptions(raw)
	if code := int32(r1); code != 0 {
		return captions, ffiErr
	}
	return captions, nil
}

// takeCaptions copies the captions out and frees them.
func takeCaptions(raw ffiTranslatedCaptions) []TranslatedCaption {
	defer callWithStruct(_captionsFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
	out := make([]TranslatedCaption, raw.Len)
	if raw.Len > 0 {
		captions := unsafe.Slice((*ffiTranslatedCaption)(unsafe.Pointer(raw.Captions)), raw.Len)
		for i, c := range captions {
			out[i] = TranslatedCaption{
				Text:        goString(c.Text),
				Translation: goString(c.Translation),
				Start:       c.Start,
				End:         c.End,
			}
			if c.Speaker >= 0 {
				speaker := int(c.Speaker)
				out[i].Speaker = &speaker
			}
		}
	}
	return out
}
