package kjarni

import (
	"errors"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type ffiPronouncerConfig struct {
	Device    int32
	_         int32 // padding
	CacheDir  uintptr
	ModelName uintptr
	ModelPath uintptr
	Quiet     int32
	_2        int32 // padding
}

type ffiStringArray struct {
	Strings uintptr
	Len     uintptr
}

// Pronouncer turns words into their pronunciation in IPA with a
// grapheme-to-phoneme model. Decoding is greedy, so the output is what
// transformers gives with one beam.
type Pronouncer struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// NewPronouncer loads a grapheme-to-phoneme model, downloading it on first use.
// Pass "" for byt5-g2p, CharsiuG2P's model for about 100 languages.
// WithModelPath loads a ByT5 grapheme-to-phoneme model from a folder instead.
func NewPronouncer(model string, opts ...Option) (*Pronouncer, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _pronouncerNewSym == 0 {
		return nil, errors.New("this Kjarni library has no pronunciation; update it")
	}
	o := applyOptions(opts)

	modelPtr, keepModel := cStringOrNull(model)
	defer keepModel()
	cacheDir, keepCacheDir := cStringOrNull(o.cacheDir)
	defer keepCacheDir()
	modelPath, keepModelPath := cStringOrNull(o.modelPath)
	defer keepModelPath()

	config := ffiPronouncerConfig{
		Device:    deviceCode(o.device),
		CacheDir:  cacheDir,
		ModelName: modelPtr,
		ModelPath: modelPath,
		Quiet:     boolToInt(o.quiet),
	}
	var handle uintptr
	r1, _, _ := purego.SyscallN(_pronouncerNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	return &Pronouncer{handle: handle}, nil
}

// Pronounce returns the pronunciation of word in IPA. language is a CharsiuG2P
// language code such as "eng-us", "eng-uk", "ice" or "ger", with or without
// angle brackets.
func (p *Pronouncer) Pronounce(word, language string) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return "", errors.New("pronouncer is closed")
	}

	wordPtr, keepWord := cString(word)
	defer keepWord()
	langPtr, keepLang := cString(language)
	defer keepLang()
	var out uintptr
	r1, _, _ := purego.SyscallN(_pronouncerPronounceSym, p.handle, wordPtr, langPtr, uintptr(unsafe.Pointer(&out)))
	if code := int32(r1); code != 0 {
		return "", lastError(code)
	}
	return takeString(out), nil
}

// PronounceBatch returns the pronunciation of each word, in order, all in
// language. Each is the same as Pronounce gives for that word.
func (p *Pronouncer) PronounceBatch(words []string, language string) ([]string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, errors.New("pronouncer is closed")
	}
	if len(words) == 0 {
		return []string{}, nil
	}

	wordsPtr, keepWords := cStringArray(words)
	defer keepWords()
	langPtr, keepLang := cString(language)
	defer keepLang()
	var arr ffiStringArray
	r1, _, _ := purego.SyscallN(_pronouncerPronounceBatchSym, p.handle, wordsPtr, uintptr(len(words)), langPtr,
		uintptr(unsafe.Pointer(&arr)))
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	defer callWithStruct(_stringArrayFreeSym, unsafe.Pointer(&arr), unsafe.Sizeof(arr))

	out := make([]string, int(arr.Len))
	if arr.Len == 0 || arr.Strings == 0 {
		return out, nil
	}
	for i, s := range unsafe.Slice((*uintptr)(unsafe.Pointer(arr.Strings)), int(arr.Len)) {
		out[i] = goString(s)
	}
	return out, nil
}

// Close releases the model. Safe to call more than once.
func (p *Pronouncer) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil
	}
	p.closed = true
	purego.SyscallN(_pronouncerFreeSym, p.handle)
	p.handle = 0
	return nil
}
