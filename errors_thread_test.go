package kjarni

import (
	"runtime"
	"strings"
	"sync"
	"testing"
)

// Under load, a failed call gets the name it was given and its message reaches
// the caller. Two things break this: reading the message on another thread
// than the call (Kjarni keeps it per thread, and goroutines move between
// threads), and passing C a string on a goroutine stack, which moves.
func TestAnErrorKeepsItsMessageUnderLoad(t *testing.T) {
	if err := ensureInit(); err != nil {
		t.Fatal(err)
	}
	if _modelDownloadBytesSym == 0 {
		t.Skip("this Kjarni library cannot manage the model cache")
	}
	old := runtime.GOMAXPROCS(8)
	defer runtime.GOMAXPROCS(old)
	// Yield between the call and reading its message, where a goroutine that
	// is not pinned to its thread may resume on another one.
	testHookBeforeMessage = runtime.Gosched
	defer func() { testHookBeforeMessage = func() {} }()
	var wg sync.WaitGroup
	var mu sync.Mutex
	lost := 0
	for g := 0; g < 64; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 3000; i++ {
				_, err := ModelDownloadBytes("no-such-model-anywhere")
				if err == nil || !strings.Contains(err.Error(), "no-such-model-anywhere") {
					mu.Lock()
					if lost < 3 {
						t.Logf("lost: %#v", err)
					}
					lost++
					mu.Unlock()
				}
				runtime.Gosched()
			}
		}()
	}
	wg.Wait()
	if lost > 0 {
		t.Fatalf("%d of %d errors lost their message", lost, 64*3000)
	}
}
