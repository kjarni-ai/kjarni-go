package kjarni

import (
	"errors"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// IndexStats holds statistics from an indexing operation.
type IndexStats struct {
	DocumentsIndexed int
	ChunksCreated    int
	Dimension        int
	SizeBytes        uint64
	FilesProcessed   int
	FilesSkipped     int
	ElapsedMs        uint64
}

// SyncStats says what Sync changed.
type SyncStats struct {
	// FilesAdded is how many files were not in the index before.
	FilesAdded int
	// FilesUpdated is how many files changed size or modification time and were embedded again.
	FilesUpdated int
	// FilesRemoved is how many indexed files were gone, their chunks removed.
	FilesRemoved int
	// FilesUnchanged is how many files were left as they were.
	FilesUnchanged int
	// ChunksAdded is how many chunks were embedded.
	ChunksAdded int
}

type ffiSyncStats struct {
	FilesAdded     uintptr
	FilesUpdated   uintptr
	FilesRemoved   uintptr
	FilesUnchanged uintptr
	ChunksAdded    uintptr
}

type ffiIndexerConfig struct {
	Device          int32
	_               int32 // padding
	CacheDir        uintptr
	ModelName       uintptr
	ChunkSize       uintptr
	ChunkOverlap    uintptr
	BatchSize       uintptr
	Extensions      uintptr
	ExcludePatterns uintptr
	Recursive       int32
	IncludeHidden   int32
	MaxFileSize     uintptr
	Quiet           int32
	_2              int32 // padding
}

type ffiIndexStats struct {
	DocumentsIndexed uintptr
	ChunksCreated    uintptr
	Dimension        uintptr
	SizeBytes        uint64
	FilesProcessed   uintptr
	FilesSkipped     uintptr
	ElapsedMs        uint64
}

// Indexer creates search indexes from files in a directory.
type Indexer struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// NewIndexer creates an indexer using the given embedding model.
// The model is used to generate vectors for each text chunk during indexing.
func NewIndexer(model string, opts ...Option) (*Indexer, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}

	o := applyOptions(opts)

	modelStr, keepModel := cString(model)
	defer keepModel()
	cacheDir, keepCacheDir := cStringOrNull(o.cacheDir)
	defer keepCacheDir()
	extensions, keepExtensions := cStringOrNull(strings.Join(o.extensions, ","))
	defer keepExtensions()
	exclude, keepExclude := cStringOrNull(strings.Join(o.exclude, ","))
	defer keepExclude()

	var config ffiIndexerConfig
	config.Device = deviceCode(o.device)
	config.CacheDir = cacheDir
	config.ModelName = modelStr
	config.ChunkSize = 512
	config.ChunkOverlap = 100
	if o.chunkSize > 0 {
		config.ChunkSize = uintptr(o.chunkSize)
		config.ChunkOverlap = uintptr(o.chunkOverlap)
	}
	config.BatchSize = 32
	config.Extensions = extensions
	config.ExcludePatterns = exclude
	config.Recursive = boolToInt(!o.notRecursive)
	config.IncludeHidden = boolToInt(o.includeHidden)
	config.MaxFileSize = 10 * 1024 * 1024
	config.Quiet = boolToInt(o.quiet)

	var handle uintptr
	r1, _, _ := purego.SyscallN(
		_indexerNewSym,
		uintptr(unsafe.Pointer(&config)),
		uintptr(unsafe.Pointer(&handle)),
	)

	code := int32(r1)
	if code != 0 {
		return nil, lastError(code)
	}

	return &Indexer{handle: handle}, nil
}

// Create builds a new search index at indexPath from the given files and
// directories. Files are chunked, embedded, and stored for later retrieval with a
// Searcher. It fails if an index already exists there; see Recreate.
func (idx *Indexer) Create(indexPath string, inputs []string) (*IndexStats, error) {
	return idx.create(indexPath, inputs, false)
}

// Recreate is Create, replacing any index already at indexPath.
func (idx *Indexer) Recreate(indexPath string, inputs []string) (*IndexStats, error) {
	return idx.create(indexPath, inputs, true)
}

// Add indexes more files and directories into the existing index at indexPath,
// returning how many chunks were added. Every file given is embedded again and
// a file already in the index has its chunks replaced; files deleted from disk
// stay in the index. To keep an index in step with a folder, use Sync.
func (idx *Indexer) Add(indexPath string, inputs []string) (int, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if idx.closed {
		return 0, errors.New("indexer is closed")
	}
	if len(inputs) == 0 {
		return 0, errors.New("no input paths given")
	}

	pathPtr, keepPath := cString(indexPath)
	defer keepPath()
	inputsPtr, keepInputs := cStringArray(inputs)
	defer keepInputs()

	var added uintptr
	r1, _, _ := purego.SyscallN(_indexerAddSym, idx.handle, pathPtr, inputsPtr, uintptr(len(inputs)),
		uintptr(unsafe.Pointer(&added)))
	if code := int32(r1); code != 0 {
		return 0, lastError(code)
	}
	return int(added), nil
}

// Sync brings the index at indexPath up to date with its files: it embeds new
// files and files whose size or modification time changed, removes the chunks
// of indexed files that are gone from under inputs, and leaves unchanged files
// alone. It creates the index when there is none.
func (idx *Indexer) Sync(indexPath string, inputs []string) (*SyncStats, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if idx.closed {
		return nil, errors.New("indexer is closed")
	}
	if _indexerSyncSym == 0 {
		return nil, errors.New("this Kjarni library cannot sync an index; update it")
	}
	if len(inputs) == 0 {
		return &SyncStats{}, nil
	}

	pathPtr, keepPath := cString(indexPath)
	defer keepPath()
	inputsPtr, keepInputs := cStringArray(inputs)
	defer keepInputs()

	var stats ffiSyncStats
	// No progress callback and no cancel token.
	r1, _, _ := purego.SyscallN(_indexerSyncSym, idx.handle, pathPtr, inputsPtr, uintptr(len(inputs)),
		0, 0, 0, uintptr(unsafe.Pointer(&stats)))
	if code := int32(r1); code != 0 {
		return nil, lastError(code)
	}
	return &SyncStats{
		FilesAdded:     int(stats.FilesAdded),
		FilesUpdated:   int(stats.FilesUpdated),
		FilesRemoved:   int(stats.FilesRemoved),
		FilesUnchanged: int(stats.FilesUnchanged),
		ChunksAdded:    int(stats.ChunksAdded),
	}, nil
}

func (idx *Indexer) create(indexPath string, inputs []string, force bool) (*IndexStats, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	if idx.closed {
		return nil, errors.New("indexer is closed")
	}
	// The C call reads the first input unconditionally through &cStrs[0].
	if len(inputs) == 0 {
		return nil, errors.New("no input paths given")
	}

	pathPtr, keepPath := cString(indexPath)
	defer keepPath()

	cStrs := make([]uintptr, len(inputs))
	keeps := make([]func(), len(inputs))
	for i, s := range inputs {
		cStrs[i], keeps[i] = cString(s)
	}
	defer func() {
		for _, k := range keeps {
			k()
		}
	}()

	var stats ffiIndexStats
	r1, _, _ := purego.SyscallN(
		_indexerCreateSym,
		idx.handle,
		pathPtr,
		uintptr(unsafe.Pointer(&cStrs[0])),
		uintptr(len(inputs)),
		uintptr(boolToInt(force)),
		uintptr(unsafe.Pointer(&stats)),
	)

	code := int32(r1)
	if code != 0 {
		return nil, lastError(code)
	}

	return &IndexStats{
		DocumentsIndexed: int(stats.DocumentsIndexed),
		ChunksCreated:    int(stats.ChunksCreated),
		Dimension:        int(stats.Dimension),
		SizeBytes:        stats.SizeBytes,
		FilesProcessed:   int(stats.FilesProcessed),
		FilesSkipped:     int(stats.FilesSkipped),
		ElapsedMs:        stats.ElapsedMs,
	}, nil
}

// RemoveFromIndex removes files from the index at indexPath without rebuilding
// it: every chunk that came from the given files, or from any file under the
// given folders, is dropped. The files need not still exist, and no model is
// loaded. It returns how many chunks were removed.
func RemoveFromIndex(indexPath string, paths []string) (int, error) {
	if err := ensureInit(); err != nil {
		return 0, err
	}
	if _indexRemoveSym == 0 {
		return 0, errors.New("this Kjarni library cannot remove files from an index; update it")
	}
	pathPtr, keepPath := cString(indexPath)
	defer keepPath()
	pathsPtr, keepPaths := cStringArray(paths)
	defer keepPaths()

	var removed uintptr
	r1, _, _ := purego.SyscallN(_indexRemoveSym, pathPtr, pathsPtr, uintptr(len(paths)),
		uintptr(unsafe.Pointer(&removed)))
	if code := int32(r1); code != 0 {
		return 0, lastError(code)
	}
	return int(removed), nil
}

// Close releases the indexer resources. Safe to call multiple times.
func (idx *Indexer) Close() error {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	if idx.closed {
		return nil
	}
	idx.closed = true
	_indexerFree(idx.handle)
	idx.handle = 0
	return nil
}