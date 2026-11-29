package kjarni

import (
	"embed"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

//go:embed lib/*
var libFS embed.FS

var (
	libOnce sync.Once
	libErr  error
	lib     uintptr
)

func loadLibrary() (uintptr, error) {
	libOnce.Do(func() {
		lib, libErr = doLoadLibrary()
	})
	return lib, libErr
}

// embeddedLibrary is the native library the module ships for goos/goarch: its
// path inside libFS and its file name once written out.
func embeddedLibrary(goos, goarch string) (embeddedPath, fileName string, err error) {
	switch goos + "/" + goarch {
	case "linux/amd64":
		return "lib/linux_amd64/libkjarni_ffi.so", "libkjarni_ffi.so", nil
	case "windows/amd64":
		return "lib/windows_amd64/kjarni_ffi.dll", "kjarni_ffi.dll", nil
	}
	return "", "", fmt.Errorf("unsupported platform: %s/%s (the Go module ships linux/amd64 and windows/amd64)", goos, goarch)
}

func doLoadLibrary() (uintptr, error) {
	embeddedPath, fileName, err := embeddedLibrary(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return 0, err
	}

	data, err := libFS.ReadFile(embeddedPath)
	if err != nil {
		return 0, fmt.Errorf("reading embedded library: %w", err)
	}

	tmpDir, err := os.MkdirTemp("", "kjarni-*")
	if err != nil {
		return 0, fmt.Errorf("creating temp dir: %w", err)
	}

	libPath := filepath.Join(tmpDir, fileName)
	if err := os.WriteFile(libPath, data, 0755); err != nil {
		return 0, fmt.Errorf("writing library: %w", err)
	}

	handle, err := openLibrary(libPath)
	if err != nil {
		return 0, fmt.Errorf("loading library: %w", err)
	}

	return handle, nil
}
