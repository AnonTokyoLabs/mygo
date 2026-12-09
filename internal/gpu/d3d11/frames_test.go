//go:build windows

package d3d11

import (
	"bytes"
	"cmp"
	"fmt"
	"runtime"
	"sync"
	"testing"

	"github.com/egoist/mygo/internal/gpu/d3d11/device"
	"github.com/egoist/mygo/internal/gpu/gputest"
)

// TestFramesOnThreads draws the frames of videos with Frames on several
// threads at once, as plugins/render's workers do, and requires the bytes
// one Frames draws alone: each has a device of its own, whose immediate
// context no other thread draws with.
func TestFramesOnThreads(t *testing.T) {
	const threads, steps = 4, 12
	compositor, _ := device.AcquireOnGPU()
	if compositor != nil {
		defer compositor.Release()
	}
	draw := func(seed uint64, each func(step int, pix []byte)) error {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		m := gputest.NewChanging(seed)
		s := m.Scene()
		f, err := NewFrames(s.Width, s.Height)
		if err != nil {
			return err
		}
		defer f.Release()
		if compositor != nil && (f.r.device == compositor.Device || f.r.ctx == compositor.Context) {
			t.Error("Frames borrowed the device or context of the compositor")
		}
		pix := make([]byte, 4*s.Width*s.Height)
		for step := range steps {
			if step > 0 {
				m.Change(s)
			}
			if err := f.Draw(s); err != nil {
				return err
			}
			if err := f.Read(pix, s.Width, s.Height); err != nil {
				return err
			}
			each(step, pix)
		}
		return nil
	}
	want := make([][][]byte, threads)
	for k := range threads {
		if err := draw(uint64(k), func(_ int, pix []byte) { want[k] = append(want[k], bytes.Clone(pix)) }); err != nil {
			t.Skip("no Direct3D 11:", err)
		}
	}
	var wg sync.WaitGroup
	errs := make([]error, threads)
	for k := range threads {
		wg.Go(func() {
			var differs error
			err := draw(uint64(k), func(step int, pix []byte) {
				if differs == nil && !bytes.Equal(pix, want[k][step]) {
					differs = fmt.Errorf("thread %d, step %d: %d bytes differ from the frame drawn alone", k, step, differing(pix, want[k][step]))
				}
			})
			errs[k] = cmp.Or(err, differs)
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Error(err)
		}
	}
}

// TestFramesPipelined verifies that alternating double-buffered Draw +
// PixelsPrev / Pixels produces bit-identical bytes to sequential Draw + Read.
func TestFramesPipelined(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	const steps = 10
	m := gputest.NewChanging(42)
	s := m.Scene()
	f, err := NewFrames(s.Width, s.Height)
	if err != nil {
		t.Skip("no Direct3D 11:", err)
	}
	defer f.Release()

	want := make([][]byte, steps)
	pix := make([]byte, 4*s.Width*s.Height)
	for step := range steps {
		if step > 0 {
			m.Change(s)
		}
		if err := f.Draw(s); err != nil {
			t.Fatal(err)
		}
		if err := f.Read(pix, s.Width, s.Height); err != nil {
			t.Fatal(err)
		}
		want[step] = bytes.Clone(pix)
	}

	f2, err := NewFrames(s.Width, s.Height)
	if err != nil {
		t.Fatal(err)
	}
	defer f2.Release()

	m2 := gputest.NewChanging(42)
	s2 := m2.Scene()
	for step := range steps {
		if step > 0 {
			m2.Change(s2)
		}
		if err := f2.Draw(s2); err != nil {
			t.Fatal(err)
		}
		if step > 0 {
			got, err := f2.PixelsPrev(s2.Width, s2.Height)
			if err != nil {
				t.Fatalf("step %d PixelsPrev: %v", step, err)
			}
			if !bytes.Equal(got, want[step-1]) {
				t.Fatalf("step %d PixelsPrev: %d bytes differ", step-1, differing(got, want[step-1]))
			}
		}
	}
	got, err := f2.Pixels(s2.Width, s2.Height)
	if err != nil {
		t.Fatalf("final Pixels: %v", err)
	}
	if !bytes.Equal(got, want[steps-1]) {
		t.Fatalf("step %d Pixels: %d bytes differ", steps-1, differing(got, want[steps-1]))
	}
}
