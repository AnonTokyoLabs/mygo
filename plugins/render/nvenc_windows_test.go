//go:build windows

package render

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	s "github.com/egoist/mygo/style"
	"github.com/egoist/mygo/ui"
)

func TestNVEncDirectVideo(t *testing.T) {
	if !HasDirectNVENC("") {
		t.Skip("direct D3D11->NVENC unavailable on this host")
	}

	comp := Composition{
		Width:  320,
		Height: 180,
		FPS:    30,
		Frames: 24,
		View: func(f Frame) {
			// Exercise both changing frames (0..15) and static held frames (16..23)
			// to verify ring pipelining and CopyTarget hold() path.
			ui.Box().Style(s.Dynamic(func() s.Attr {
				step := min(f.Index(), 15)
				return s.Of(s.Background(s.RGB(uint8(30+step*10), 120, 220)), s.Size(320, 180))
			}))
		},
	}

	for _, tc := range []struct {
		name      string
		codec     Codec
		wantCodec string
	}{
		{"H264", H264, "h264"},
		{"HEVC", HEVC, "hevc"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out-"+tc.wantCodec+".mp4")
			if err := Video(context.Background(), comp, out, Options{
				Renderer: GPU,
				Codec:    tc.codec,
			}); err != nil {
				t.Fatalf("Video(%s): %v", tc.name, err)
			}
			fi, err := os.Stat(out)
			if err != nil || fi.Size() < 1024 {
				t.Fatalf("unexpected output file stat: fi=%v err=%v", fi, err)
			}
			if ffprobe, err := exec.LookPath("ffprobe"); err == nil {
				raw, err := exec.Command(ffprobe,
					"-v", "error", "-select_streams", "v:0",
					"-show_entries", "stream=codec_name,width,height,nb_frames,color_space",
					"-of", "csv=p=0", out,
				).Output()
				if err != nil {
					t.Fatalf("ffprobe failed: %v", err)
				}
				got := strings.TrimSpace(string(raw))
				want := tc.wantCodec + ",320,180,bt709,24"
				if got != want {
					t.Fatalf("ffprobe stream = %q, want %q", got, want)
				}
			}
		})
	}
}

func TestNVEncDisableEnvFallback(t *testing.T) {
	t.Setenv("MYGO_DISABLE_NVENC", "1")
	if HasDirectNVENC("") {
		t.Fatal("HasDirectNVENC should be false when MYGO_DISABLE_NVENC=1")
	}
	comp := Composition{
		Width:  320,
		Height: 180,
		FPS:    30,
		Frames: 6,
		View: func(f Frame) {
			ui.Box().Style(s.Background(s.RGB(40, 140, 200)), s.Size(320, 180))
		},
	}
	out := filepath.Join(t.TempDir(), "fallback-mf.mp4")
	if err := Video(context.Background(), comp, out, Options{Renderer: GPU}); err != nil {
		t.Fatalf("Video fallback to Media Foundation failed: %v", err)
	}
	if fi, err := os.Stat(out); err != nil || fi.Size() < 512 {
		t.Fatalf("unexpected fallback output: fi=%v err=%v", fi, err)
	}
}
