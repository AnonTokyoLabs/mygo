//go:build !windows

package render

// HasDirectNVENC reports whether direct zero-copy GPU->NVENC encoding is
// available on the current platform.
func HasDirectNVENC(ffmpegBin string) bool { return false }
