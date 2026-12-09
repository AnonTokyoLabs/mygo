//go:build windows

package render

import (
	"github.com/egoist/mygo/internal/gpu/d3d11"
	"github.com/egoist/mygo/internal/scene"
)

// d3dDrawer draws frames with Direct3D 11, into a window that never shows,
// reading them back directly from alternating mapped staging textures.
type d3dDrawer struct {
	f    *d3d11.Frames
	gpu  string
	w, h int
}

// newGPUDrawer returns a Direct3D 11 drawer. Without a GPU, Direct3D draws
// with WARP, on the CPU, slower than MyGo's own CPU renderer, which
// redraws only what changed: Auto takes that instead, GPU takes WARP.
func newGPUDrawer(w, h int, required bool) (drawer, error) {
	f, err := d3d11.NewFrames(w, h)
	if err != nil {
		return nil, err
	}
	if f.Software() && !required {
		f.Release()
		return nil, nil
	}
	f.SetSweep(offscreenSweepEvery, offscreenSweepKeep)
	return &d3dDrawer{f: f, gpu: f.Name(), w: w, h: h}, nil
}

func (d *d3dDrawer) submit(s *scene.Scene) error { return d.f.Draw(s) }
func (d *d3dDrawer) pixels() ([]byte, error)     { return d.f.Pixels(d.w, d.h) }
func (d *d3dDrawer) pixelsPrev() ([]byte, error) { return d.f.PixelsPrev(d.w, d.h) }

func (d *d3dDrawer) name() string { return "Direct3D 11 (" + d.gpu + ")" }
func (d *d3dDrawer) release()     { d.f.Release() }
