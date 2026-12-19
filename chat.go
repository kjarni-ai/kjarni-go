package kjarni

import (
	"runtime"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// ChatMode picks a chat's sampling defaults.
type ChatMode int32

const (
	// ChatDefault samples at temperature 0.7, up to 512 new tokens.
	ChatDefault ChatMode = 0
	// ChatCreative samples at temperature 0.9, up to 1024 new tokens.
	ChatCreative ChatMode = 1
	// ChatReasoning samples at temperature 0.3, up to 2048 new tokens.
	ChatReasoning ChatMode = 2
)

// GenerationConfig controls how a reply is generated. A negative value keeps
// the model's default for that field.
type GenerationConfig struct {
	// Temperature: higher is more random.
	Temperature float32
	// TopK samples only from the k most likely tokens.
	TopK int32
	// TopP samples from the smallest set of tokens whose probability sums to p.
	TopP float32
	// MinP drops tokens less likely than this fraction of the most likely one.
	MinP float32
	// RepetitionPenalty above 1 discourages repeating earlier tokens; 1 disables it.
	RepetitionPenalty float32
	// MaxNewTokens caps the length of the reply.
	MaxNewTokens int32
	// DoSample is 1 to sample, 0 to decode greedily, -1 for the default.
	DoSample int32
	// Seed seeds the sampler, so the same seed, prompt, model and device give
	// the same tokens. Nil draws a fresh seed for every reply.
	Seed *int64
	// Output holds the reply to a format: JSONOutput, JSONSchemaOutput or
	// LarkOutput. Nil leaves it free.
	Output *OutputFormat
}

// OutputFormat is what a reply is held to; tokens that cannot continue it are
// never chosen. A model that reasons in a <think> block first does so freely,
// and the reply is held from where the block closes; a Lark grammar applies
// from the start. The reply can still be cut short by MaxNewTokens.
type OutputFormat struct {
	kind int32
	spec string
}

// JSONOutput holds the reply to any JSON object.
func JSONOutput() *OutputFormat { return &OutputFormat{kind: 1} }

// JSONSchemaOutput holds the reply to JSON valid under a JSON Schema, given as
// JSON text. Generating with an invalid schema returns an error saying why.
func JSONSchemaOutput(schema string) *OutputFormat { return &OutputFormat{kind: 2, spec: schema} }

// LarkOutput holds the reply to a grammar in llguidance's Lark dialect, such
// as `start: "yes" | "no"`.
func LarkOutput(grammar string) *OutputFormat { return &OutputFormat{kind: 3, spec: grammar} }

// DefaultGenerationConfig keeps every model default.
func DefaultGenerationConfig() GenerationConfig {
	return GenerationConfig{
		Temperature:     -1.0,
		TopK:            -1,
		TopP:            -1.0,
		MinP:            -1.0,
		RepetitionPenalty: -1.0,
		MaxNewTokens:    -1,
		DoSample:        -1,
	}
}

// GreedyGenerationConfig always picks the most likely token, so the same
// prompt gives the same reply every time.
func GreedyGenerationConfig() GenerationConfig {
	return GenerationConfig{
		Temperature:     0.0,
		TopK:            -1,
		TopP:            -1.0,
		MinP:            -1.0,
		RepetitionPenalty: -1.0,
		MaxNewTokens:    -1,
		DoSample:        0,
	}
}

// CreativeGenerationConfig samples at temperature 0.9 with top-k 50 and
// top-p 0.95.
func CreativeGenerationConfig() GenerationConfig {
	return GenerationConfig{
		Temperature:     0.9,
		TopK:            50,
		TopP:            0.95,
		MinP:            -1.0,
		RepetitionPenalty: -1.0,
		MaxNewTokens:    -1,
		DoSample:        1,
	}
}

//  struct layouts

type ffiChatConfig struct {
	Device       int32
	_            int32 // padding
	CacheDir     uintptr
	ModelName    uintptr
	ModelPath    uintptr
	SystemPrompt uintptr
	Mode         int32
	Quiet        int32
	Quantized    int32
	CPUMoE       int32
	NCPUMoE      int32
	CPUEmbeddings int32
}

type ffiGenerationConfig struct {
	Temperature     float32
	TopK            int32
	TopP            float32
	MinP            float32
	RepetitionPenalty float32
	MaxNewTokens    int32
	DoSample        int32
	Seed            int64
	OutputFormat    int32
	_               int32 // padding
	OutputSpec      uintptr
}

// ChatOption configures NewChat.
type ChatOption func(*chatOptions)

type chatOptions struct {
	quiet        bool
	device       string
	systemPrompt string
	mode         ChatMode
	quantized    bool
	cpuMoE       bool
	nCPUMoE      int
	cpuEmbeddings bool
	fallback      bool
	freeMemory    uint64
	cacheDir     string
	modelPath    string
}

// WithSystemPrompt sets the instructions the model sees before every message.
func WithSystemPrompt(prompt string) ChatOption {
	return func(o *chatOptions) {
		o.systemPrompt = prompt
	}
}

// WithQuantized loads the model's 4-bit GGUF weights instead of full precision:
// a fraction of the memory and several times faster to generate on a CPU.
func WithQuantized(quantized bool) ChatOption {
	return func(o *chatOptions) {
		o.quantized = quantized
	}
}

// WithCPUMoE, with the GPU, keeps a mixture of experts' routed experts in RAM
// and runs them on the CPU, with everything else on the GPU. The experts are
// most of such a model, so it fits a far smaller card.
func WithCPUMoE(cpuMoE bool) ChatOption {
	return func(o *chatOptions) {
		o.cpuMoE = cpuMoE
	}
}

// WithNCPUMoE, with the GPU, keeps the routed experts of the first layers
// layers in RAM and the rest on the GPU, for a mixture of experts that almost
// fits. WithCPUMoE takes precedence.
func WithNCPUMoE(layers int) ChatOption {
	return func(o *chatOptions) {
		o.nCPUMoE = layers
	}
}

// WithGPUFallback lets a chat on the GPU fall back when the model would not fit
// in free VRAM: its GGUF on the GPU, and if that would not fit either, the CPU.
// freeMemory is free VRAM in bytes to decide by; 0 asks nvidia-smi, and when
// neither is known the model loads as asked. A build named in the model name
// ("-full", "-gguf") is kept and only the device changes. WeightsName, OnGpu
// and FallbackReason say what was chosen.
func WithGPUFallback(freeMemory uint64) ChatOption {
	return func(o *chatOptions) {
		o.fallback = true
		o.freeMemory = freeMemory
	}
}

// WithCPUEmbeddings, with the GPU, keeps the token embedding table in RAM and
// looks tokens up on the CPU. Qwen 3.5 models for now.
func WithCPUEmbeddings(cpuEmbeddings bool) ChatOption {
	return func(o *chatOptions) {
		o.cpuEmbeddings = cpuEmbeddings
	}
}

// WithChatMode picks the sampling defaults; see ChatMode.
func WithChatMode(mode ChatMode) ChatOption {
	return func(o *chatOptions) {
		o.mode = mode
	}
}

// Chat runs a local language model in-process. It is safe for concurrent use;
// calls are serialized. Close releases the model.
type Chat struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// NewChat loads a chat model by registry name, for example
// "llama3.2-3b-instruct", downloading it on first use. With WithModelPath it
// loads a local Hugging Face model folder instead, model may be empty, and the
// conversation is formatted with the folder's own chat template.
//
// opts takes ChatOption values (WithSystemPrompt, WithChatMode, WithQuantized,
// WithCPUMoE, WithNCPUMoE, WithCPUEmbeddings)
// and, of the shared options, WithQuiet, WithDevice, WithCacheDir and
// WithModelPath.
func NewChat(model string, opts ...interface{}) (*Chat, error) {
	var initErr error
	ffiOnce.Do(func() { initErr = initFFI() })
	if initErr != nil {
		return nil, fmt.Errorf("initializing kjarni: %w", initErr)
	}

	co := chatOptions{device: "cpu"}
	for _, opt := range opts {
		switch o := opt.(type) {
		case Option:
			// standard options
			var stdOpts options
			o(&stdOpts)
			if stdOpts.quiet {
				co.quiet = true
			}
			if stdOpts.device != "" {
				co.device = stdOpts.device
			}
			if stdOpts.cacheDir != "" {
				co.cacheDir = stdOpts.cacheDir
			}
			if stdOpts.modelPath != "" {
				co.modelPath = stdOpts.modelPath
			}
		case ChatOption:
			o(&co)
		}
	}

	if model == "" && co.modelPath == "" {
		return nil, fmt.Errorf("NewChat needs a model name or WithModelPath")
	}
	modelStr, keepModel := cStringOrNull(model)
	defer keepModel()
	modelPath, keepModelPath := cStringOrNull(co.modelPath)
	defer keepModelPath()
	cacheDir, keepCacheDir := cStringOrNull(co.cacheDir)
	defer keepCacheDir()

	var config ffiChatConfig
	config.Device = deviceCode(co.device)
	config.ModelName = modelStr
	config.ModelPath = modelPath
	config.CacheDir = cacheDir
	config.Mode = int32(co.mode)
	config.Quiet = boolToInt(co.quiet)
	config.Quantized = boolToInt(co.quantized)
	config.CPUMoE = boolToInt(co.cpuMoE)
	config.NCPUMoE = int32(co.nCPUMoE)
	config.CPUEmbeddings = boolToInt(co.cpuEmbeddings)

	if co.systemPrompt != "" {
		sp, keepSP := cString(co.systemPrompt)
		defer keepSP()
		config.SystemPrompt = sp
	}

	var handle uintptr
	var err error
	if co.fallback {
		_, err = ffiCall(
			_chatNewFittedSym,
			uintptr(unsafe.Pointer(&config)),
			uintptr(co.freeMemory),
			uintptr(unsafe.Pointer(&handle)),
		)
	} else {
		_, err = ffiCall(
			_chatNewSym,
			uintptr(unsafe.Pointer(&config)),
			uintptr(unsafe.Pointer(&handle)),
		)
	}
	if err != nil {
		return nil, err
	}

	return &Chat{handle: handle}, nil
}

// sends a message and returns the full response, blocking
func (c *Chat) Send(message string) (string, error) {
	return c.SendWithConfig(message, nil)
}

//  sends a message with custom generation config
func (c *Chat) SendWithConfig(message string, config *GenerationConfig) (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return "", errors.New("chat is closed")
	}

	msgPtr, keepMsg := cString(message)
	defer keepMsg()

	ffiConfig, keepConfig := toFFIGenConfig(config)
	defer keepConfig()
	configPtr := uintptr(unsafe.Pointer(ffiConfig))

	var resultPtr uintptr
	r1, ffiErr := ffiCall(
		_chatSendSym,
		c.handle,
		msgPtr,
		configPtr,
		uintptr(unsafe.Pointer(&resultPtr)),
	)

	code := int32(r1)
	if code != 0 {
		return "", ffiErr
	}

	if resultPtr == 0 {
		return "", nil
	}
	result := goString(resultPtr)
	// Free the string allocated by Rust
	purego.SyscallN(_stringFreeSym, resultPtr)
	return result, nil
}

// Stream sends a message and calls onToken for each generated token.
// Return false from onToken to stop generation.
func (c *Chat) Stream(message string, onToken func(token string) bool) error {
	return c.StreamWithConfig(message, nil, onToken)
}

// streams with custom generation config.
func (c *Chat) StreamWithConfig(message string, config *GenerationConfig, onToken func(token string) bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return errors.New("chat is closed")
	}

	msgPtr, keepMsg := cString(message)
	defer keepMsg()

	ffiConfig, keepConfig := toFFIGenConfig(config)
	defer keepConfig()
	configPtr := uintptr(unsafe.Pointer(ffiConfig))

	cb, userData, release := registerStream(onToken)
	defer release()

	r1, ffiErr := ffiCall(
		_chatStreamSym,
		c.handle,
		msgPtr,
		configPtr,
		cb,
		userData,
		0, // cancelToken
	)

	code := int32(r1)
	if code != 0 {
		return ffiErr
	}
	return nil
}

// returns model name
func (c *Chat) ModelName() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ""
	}

	needed, _, _ := purego.SyscallN(_chatModelNameSym, c.handle, 0, 0)
	if needed == 0 {
		return ""
	}

	buf := make([]byte, needed+1)
	purego.SyscallN(_chatModelNameSym, c.handle, uintptr(unsafe.Pointer(&buf[0])), needed+1)
	return string(buf[:needed])
}

// WeightsName is the name that loads exactly the weights this chat runs, such
// as "qwen3.5-4b-gguf" or "qwen3.5-4b-full"; for a model loaded by path, its
// folder or file name.
func (c *Chat) WeightsName() string {
	return c.text(_chatWeightsNameSym)
}

// WeightsPrecision is the precision of the weights on disk: a GGUF's
// quantisation, such as "Q4_K_M", or the original weights' type, such as
// "BF16"; empty when unknown.
func (c *Chat) WeightsPrecision() string {
	return c.text(_chatWeightsPrecisionSym)
}

// IsGguf says whether this chat runs a GGUF rather than the original weights.
func (c *Chat) IsGguf() bool {
	return c.flag(_chatWeightsIsGgufSym)
}

// FallbackReason says why this chat runs other weights or another device than
// asked for, when it was made WithGPUFallback and fell back; empty otherwise.
func (c *Chat) FallbackReason() string {
	return c.text(_chatFallbackReasonSym)
}

// OnGpu says whether this chat runs on the GPU.
func (c *Chat) OnGpu() bool {
	return c.flag(_chatOnGpuSym)
}

func (c *Chat) text(sym uintptr) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ""
	}
	needed, _, _ := purego.SyscallN(sym, c.handle, 0, 0)
	if needed == 0 {
		return ""
	}
	buf := make([]byte, needed+1)
	purego.SyscallN(sym, c.handle, uintptr(unsafe.Pointer(&buf[0])), needed+1)
	return string(buf[:needed])
}

func (c *Chat) flag(sym uintptr) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return false
	}
	r, _, _ := purego.SyscallN(sym, c.handle)
	return int32(r) != 0
}

// returns the model's context window size
func (c *Chat) ContextSize() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0
	}
	r, _, _ := purego.SyscallN(_chatContextSizeSym, c.handle)
	return int(r)
}

// CountTokens says how many tokens text takes for this model, as a prompt is
// encoded for generation: for fitting text into ContextSize, such as a long
// transcript cut into parts that fit.
func (c *Chat) CountTokens(text string) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0, errors.New("chat is closed")
	}
	if _chatCountTokensSym == 0 {
		return 0, errors.New("this Kjarni library has no kjarni_chat_count_tokens; update it")
	}
	textPtr, keepText := cString(text)
	defer keepText()
	var count uintptr
	r1, ffiErr := ffiCall(_chatCountTokensSym, c.handle, textPtr, uintptr(unsafe.Pointer(&count)))
	if code := int32(r1); code != 0 {
		return 0, ffiErr
	}
	return int(count), nil
}

// create a stateful conversation with history management
func (c *Chat) Conversation() (*ChatConversation, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil, errors.New("chat is closed")
	}

	var handle uintptr
	r1, ffiErr := ffiCall(
		_chatConversationNewSym,
		c.handle,
		uintptr(unsafe.Pointer(&handle)),
	)

	code := int32(r1)
	if code != 0 {
		return nil, ffiErr
	}

	return &ChatConversation{handle: handle, chat: c}, nil
}

//releases the Chat resources
func (c *Chat) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil
	}
	c.closed = true
	_chatFree(c.handle)
	c.handle = 0
	return nil
}

// ChatConversation maintains chat history
// parent Chat must outlive this object
type ChatConversation struct {
	handle uintptr
	chat   *Chat // prevent parent GC
	mu     sync.Mutex
	closed bool
}

// Send sends a message and returns a response
// Both user message and response are added to history
func (cc *ChatConversation) Send(message string) (string, error) {
	return cc.SendWithConfig(message, nil)
}

// send with custom generation config.
func (cc *ChatConversation) SendWithConfig(message string, config *GenerationConfig) (string, error) {
	cc.mu.Lock()
	defer cc.mu.Unlock()

	if cc.closed {
		return "", errors.New("conversation is closed")
	}

	msgPtr, keepMsg := cString(message)
	defer keepMsg()

	ffiConfig, keepConfig := toFFIGenConfig(config)
	defer keepConfig()
	configPtr := uintptr(unsafe.Pointer(ffiConfig))

	var resultPtr uintptr
	r1, ffiErr := ffiCall(
		_chatConversationSendSym,
		cc.handle,
		msgPtr,
		configPtr,
		uintptr(unsafe.Pointer(&resultPtr)),
	)

	code := int32(r1)
	if code != 0 {
		return "", ffiErr
	}

	if resultPtr == 0 {
		return "", nil
	}
	result := goString(resultPtr)
	purego.SyscallN(_stringFreeSym, resultPtr)
	return result, nil
}

// streams a response. Message and full response are added to history
func (cc *ChatConversation) Stream(message string, onToken func(token string) bool) error {
	cc.mu.Lock()
	defer cc.mu.Unlock()

	if cc.closed {
		return errors.New("conversation is closed")
	}

	msgPtr, keepMsg := cString(message)
	defer keepMsg()

	cb, userData, release := registerStream(onToken)
	defer release()

	r1, ffiErr := ffiCall(
		_chatConversationStreamSym,
		cc.handle,
		msgPtr,
		0, // default genConfig
		cb,
		userData,
		0, // cancelToken
	)

	code := int32(r1)
	if code != 0 {
		return ffiErr
	}
	return nil
}

// returns the number of messages in history
func (cc *ChatConversation) Length() int {
	cc.mu.Lock()
	defer cc.mu.Unlock()
	if cc.closed {
		return 0
	}
	r, _, _ := purego.SyscallN(_chatConversationLenSym, cc.handle)
	return int(r)
}

// clear the conversation history
func (cc *ChatConversation) Clear(keepSystem bool) {
	cc.mu.Lock()
	defer cc.mu.Unlock()
	if cc.closed {
		return
	}
	ks := uintptr(0)
	if keepSystem {
		ks = 1
	}
	purego.SyscallN(_chatConversationClearSym, cc.handle, ks)
}

// release the conversation resources
func (cc *ChatConversation) Close() error {
	cc.mu.Lock()
	defer cc.mu.Unlock()

	if cc.closed {
		return nil
	}
	cc.closed = true
	_chatConversationFree(cc.handle)
	cc.handle = 0
	return nil
}

// toFFIGenConfig is config as the C API takes it, nil for nil. Call keep once
// the native call has returned.
func toFFIGenConfig(config *GenerationConfig) (c *ffiGenerationConfig, keep func()) {
	if config == nil {
		return nil, func() {}
	}
	c = &ffiGenerationConfig{
		Temperature:     config.Temperature,
		TopK:            config.TopK,
		TopP:            config.TopP,
		MinP:            config.MinP,
		RepetitionPenalty: config.RepetitionPenalty,
		MaxNewTokens:    config.MaxNewTokens,
		DoSample:        config.DoSample,
		Seed:            ffiSeed(config.Seed),
	}
	keepSpec := func() {}
	if config.Output != nil {
		c.OutputFormat = config.Output.kind
		if config.Output.kind != 1 {
			c.OutputSpec, keepSpec = cString(config.Output.spec)
		}
	}
	return c, func() {
		keepSpec()
		runtime.KeepAlive(c)
	}
}

// ffiSeed is the C API's seed: -1 for a fresh seed each reply.
func ffiSeed(seed *int64) int64 {
	if seed == nil || *seed < 0 {
		return -1
	}
	return *seed
}
// ChatRole is who wrote a turn of a transcript.
type ChatRole int32

const (
	RoleSystem    ChatRole = 0
	RoleUser      ChatRole = 1
	RoleAssistant ChatRole = 2
)

// ChatTurn is one message of a transcript the caller keeps.
type ChatTurn struct {
	Role    ChatRole
	Content string
}

// history lays out a transcript as the parallel arrays the C API takes.
func history(turns []ChatTurn) (roles uintptr, contents uintptr, keep func()) {
	if len(turns) == 0 {
		return 0, 0, func() {}
	}
	r := make([]int32, len(turns))
	texts := make([]string, len(turns))
	for i, t := range turns {
		r[i] = int32(t.Role)
		texts[i] = t.Content
	}
	contents, keepContents := cStringArray(texts)
	return uintptr(unsafe.Pointer(&r[0])), contents, func() {
		keepContents()
		runtime.KeepAlive(r)
	}
}

// SendWithHistory replies to message given prior turns, oldest first, without
// keeping any state. It suits callers that own the transcript and replay it every
// turn; ChatConversation is simpler otherwise. A RoleSystem turn replaces the
// system prompt given to NewChat. config may be nil for the defaults.
func (c *Chat) SendWithHistory(turns []ChatTurn, message string, config *GenerationConfig) (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return "", errors.New("chat is closed")
	}

	roles, contents, keepHistory := history(turns)
	defer keepHistory()
	msgPtr, keepMsg := cString(message)
	defer keepMsg()
	ffiConfig, keepConfig := toFFIGenConfig(config)
	defer keepConfig()
	configPtr := uintptr(unsafe.Pointer(ffiConfig))

	var resultPtr uintptr
	r1, ffiErr := ffiCall(_chatSendWithHistorySym, c.handle, roles, contents, uintptr(len(turns)),
		msgPtr, configPtr, uintptr(unsafe.Pointer(&resultPtr)))
	if code := int32(r1); code != 0 {
		return "", ffiErr
	}
	return takeString(resultPtr), nil
}

// StreamWithHistory is SendWithHistory, streamed through onToken. Return false
// from onToken to stop.
func (c *Chat) StreamWithHistory(turns []ChatTurn, message string, config *GenerationConfig, onToken func(token string) bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return errors.New("chat is closed")
	}

	roles, contents, keepHistory := history(turns)
	defer keepHistory()
	msgPtr, keepMsg := cString(message)
	defer keepMsg()
	ffiConfig, keepConfig := toFFIGenConfig(config)
	defer keepConfig()
	configPtr := uintptr(unsafe.Pointer(ffiConfig))
	cb, userData, release := registerStream(onToken)
	defer release()

	r1, ffiErr := ffiCall(_chatStreamWithHistorySym, c.handle, roles, contents, uintptr(len(turns)),
		msgPtr, configPtr, cb, userData, 0)
	if code := int32(r1); code != 0 {
		return ffiErr
	}
	return nil
}
