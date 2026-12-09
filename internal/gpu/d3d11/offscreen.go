//go:build windows

package d3d11

import (
	"errors"
	"fmt"
	"runtime"
	"syscall"
	"time"
	"unsafe"

	"github.com/egoist/mygo/internal/scene"
)

// RenderOffscreen draws s with a renderer of its own into a window that
// never shows, and returns the premultiplied BGRA rows of its back buffer
// and their stride: for tests, as packages drawing effects have.
func RenderOffscreen(s *scene.Scene) ([]byte, int, error) {
	hwnd, err := newHiddenWindow(s.Width, s.Height)
	if err != nil {
		return nil, 0, err
	}
	defer destroyWindow(hwnd)
	r, err := New(hwnd)
	if err != nil {
		return nil, 0, err
	}
	defer r.Release()
	if err := r.draw(s); err != nil {
		return nil, 0, err
	}
	return r.read()
}

// newHiddenWindow creates a window that never shows, for a swap chain.
func newHiddenWindow(w, h int) (uintptr, error) {
	class, _ := syscall.UTF16PtrFromString("STATIC")
	const wsPopup = 0x80000000
	hwnd, _, err := user32.NewProc("CreateWindowExW").Call(0, uintptr(unsafe.Pointer(class)), 0, wsPopup, 0, 0, uintptr(w), uintptr(h), 0, 0, 0, 0)
	if hwnd == 0 {
		return 0, fmt.Errorf("d3d11: cannot create a window: %w", err)
	}
	return hwnd, nil
}

func destroyWindow(hwnd uintptr) { user32.NewProc("DestroyWindow").Call(hwnd) }

// read copies the back buffer to memory: BGRA rows and their stride.
func (r *Renderer) read() ([]byte, int, error) { return r.readPart(r.w, r.h) }

// readPart copies the w×h pixels at the top left of the back buffer to
// memory, as read.
func (r *Renderer) readPart(w, h int) ([]byte, int, error) {
	var back, staging uintptr
	if hr := call(r.swapChain, scGetBuffer, 0, uintptr(unsafe.Pointer(&iidID3D11Texture2D)), uintptr(unsafe.Pointer(&back))); failed(hr) {
		return nil, 0, fmt.Errorf("d3d11: no back buffer: %#x", uint32(hr))
	}
	defer free(&back)
	const usageStaging, cpuAccessRead, mapRead, ctxCopyResource = 3, 0x20000, 1, 47
	desc := texture2DDesc{Width: uint32(r.bw), Height: uint32(r.bh), MipLevels: 1, ArraySize: 1, Format: formatB8G8R8A8Unorm,
		SampleCount: 1, Usage: usageStaging, CPUAccessFlags: cpuAccessRead}
	if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&desc)), 0, uintptr(unsafe.Pointer(&staging))); failed(hr) {
		return nil, 0, fmt.Errorf("d3d11: no staging texture: %#x", uint32(hr))
	}
	defer free(&staging)
	call(r.ctx, ctxCopyResource, staging, back)
	var m mapped
	if hr := call(r.ctx, ctxMap, staging, 0, mapRead, 0, uintptr(unsafe.Pointer(&m))); failed(hr) {
		return nil, 0, fmt.Errorf("d3d11: cannot map: %#x", uint32(hr))
	}
	defer call(r.ctx, ctxUnmap, staging, 0)
	pix := make([]byte, w*h*4)
	for y := range h {
		copy(pix[y*w*4:], unsafe.Slice((*byte)(ptr(m.Data+uintptr(y)*uintptr(m.RowPitch))), w*4))
	}
	return pix, w * 4, nil
}

// Offscreen draws scenes into a window that never shows, timing each on
// the GPU, for measurements (BenchmarkStressFrameGPU).
type Offscreen struct {
	r                *Renderer
	hwnd             uintptr
	disjoint, t0, t1 uintptr
}

// NewOffscreen returns an Offscreen drawing frames of w×h pixels.
func NewOffscreen(w, h int) (*Offscreen, error) {
	hwnd, err := newHiddenWindow(w, h)
	if err != nil {
		return nil, err
	}
	r, err := New(hwnd)
	if err != nil {
		destroyWindow(hwnd)
		return nil, err
	}
	o := &Offscreen{r: r, hwnd: hwnd}
	const queryTimestamp, queryTimestampDisjoint = 2, 3
	for _, q := range []struct {
		kind uint32
		out  *uintptr
	}{{queryTimestampDisjoint, &o.disjoint}, {queryTimestamp, &o.t0}, {queryTimestamp, &o.t1}} {
		desc := [2]uint32{q.kind, 0}
		if hr := call(r.device, devCreateQuery, uintptr(unsafe.Pointer(&desc)), uintptr(unsafe.Pointer(q.out))); failed(hr) {
			o.Release()
			return nil, fmt.Errorf("d3d11: cannot create a query: %#x", uint32(hr))
		}
	}
	return o, nil
}

// Render draws s whole and returns the time the GPU spent drawing it, once
// it is done.
func (o *Offscreen) Render(s *scene.Scene) (time.Duration, error) {
	ctx := o.r.ctx
	call(ctx, ctxBegin, o.disjoint)
	call(ctx, ctxEnd, o.t0)
	if err := o.r.draw(s); err != nil {
		return 0, err
	}
	call(ctx, ctxEnd, o.t1)
	call(ctx, ctxEnd, o.disjoint)
	call(ctx, ctxFlush)
	var clock struct {
		Frequency uint64
		Disjoint  int32
		_         int32
	}
	var start, end uint64
	get := func(q uintptr, out unsafe.Pointer, size uintptr) {
		// S_FALSE, 1, until the GPU gets there.
		for call(ctx, ctxGetData, q, uintptr(out), size, 0) == 1 {
			runtime.Gosched()
		}
	}
	get(o.disjoint, unsafe.Pointer(&clock), unsafe.Sizeof(clock))
	get(o.t0, unsafe.Pointer(&start), 8)
	get(o.t1, unsafe.Pointer(&end), 8)
	if clock.Disjoint != 0 || clock.Frequency == 0 {
		return 0, nil
	}
	return time.Duration(float64(end-start) / float64(clock.Frequency) * float64(time.Second)), nil
}

// Release frees what the Offscreen holds.
func (o *Offscreen) Release() {
	free(&o.t1)
	free(&o.t0)
	free(&o.disjoint)
	o.r.Release()
	destroyWindow(o.hwnd)
}

// Frames draws frames one after another into a window that never shows,
// for videos (plugins/render): Draw draws one and copies it into one of
// two alternating staging textures kept from frame to frame, without
// waiting for the GPU; Pixels/PixelsPrev map a staging texture directly
// (zero-copy when RowPitch matches 4×w), letting the caller submit frame i
// before reading frame i-1. Each Frames has a device of its own (ownDevice),
// so that Frames on several threads draw at once, beside the windows'
// renderers.
type Frames struct {
	r          *Renderer
	hwnd       uintptr
	staging    [2]uintptr
	last       int
	mappedIdx  int
	mappedData uintptr
	mappedRow  uint32
	scratch    []byte
	w, h       int
}

// NewFrames returns a Frames drawing frames of w×h pixels.
func NewFrames(w, h int) (*Frames, error) {
	hwnd, err := newHiddenWindow(w, h)
	if err != nil {
		return nil, err
	}
	r, err := newRenderer(hwnd, false, true)
	if err != nil {
		destroyWindow(hwnd)
		return nil, err
	}
	return &Frames{r: r, hwnd: hwnd, last: -1, mappedIdx: -1}, nil
}

// Software reports whether the frames draw with WARP, Windows' software
// rasterizer, for a system without a GPU.
func (f *Frames) Software() bool { return f.r.warp }

// SetSweep overrides how often Frames sweeps unused GPU images and canvases
// (every frames) and how many frames an unused image stays cached (keep).
// Zero leaves each parameter at the default.
func (f *Frames) SetSweep(every, keep uint64) {
	if f != nil && f.r != nil {
		f.r.setSweep(every, keep)
	}
}

// Name returns the description of the adapter, as "NVIDIA GeForce RTX 4070".
func (f *Frames) Name() string {
	var dxgiDev, adapter uintptr
	if failed(call(f.r.device, 0, uintptr(unsafe.Pointer(&iidIDXGIDevice)), uintptr(unsafe.Pointer(&dxgiDev)))) {
		return ""
	}
	defer free(&dxgiDev)
	if failed(call(dxgiDev, dxgiDevGetAdapter, uintptr(unsafe.Pointer(&adapter)))) {
		return ""
	}
	defer free(&adapter)
	// DXGI_ADAPTER_DESC begins with its description, in 128 WCHARs.
	var desc [512]byte
	const adapterGetDesc = 8
	if failed(call(adapter, adapterGetDesc, uintptr(unsafe.Pointer(&desc[0])))) {
		return ""
	}
	return syscall.UTF16ToString(unsafe.Slice((*uint16)(unsafe.Pointer(&desc[0])), 128))
}

func (f *Frames) unmap() {
	if f.mappedIdx >= 0 {
		call(f.r.ctx, ctxUnmap, f.staging[f.mappedIdx], 0)
		f.mappedIdx = -1
		f.mappedData = 0
		f.mappedRow = 0
	}
}

// Draw draws s whole, and copies it into the next staging slot for
// Pixels/PixelsPrev/Read without waiting for the GPU.
func (f *Frames) Draw(s *scene.Scene) error {
	r := f.r
	if err := r.draw(s); err != nil {
		return err
	}
	if f.w != r.bw || f.h != r.bh {
		f.unmap()
		free(&f.staging[0])
		free(&f.staging[1])
		f.w, f.h = r.bw, r.bh
		f.last = -1
	}
	i := (f.last + 1) % len(f.staging)
	if f.mappedIdx == i {
		f.unmap()
	}
	if f.staging[i] == 0 {
		const usageStaging, cpuAccessRead = 3, 0x20000
		desc := texture2DDesc{Width: uint32(r.bw), Height: uint32(r.bh), MipLevels: 1, ArraySize: 1, Format: formatB8G8R8A8Unorm,
			SampleCount: 1, Usage: usageStaging, CPUAccessFlags: cpuAccessRead}
		if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&desc)), 0, uintptr(unsafe.Pointer(&f.staging[i]))); failed(hr) {
			return fmt.Errorf("d3d11: no staging texture: %#x", uint32(hr))
		}
	}
	var back uintptr
	if hr := call(r.swapChain, scGetBuffer, 0, uintptr(unsafe.Pointer(&iidID3D11Texture2D)), uintptr(unsafe.Pointer(&back))); failed(hr) {
		return fmt.Errorf("d3d11: no back buffer: %#x", uint32(hr))
	}
	defer free(&back)
	const ctxCopyResource = 47
	call(r.ctx, ctxCopyResource, f.staging[i], back)
	r.sweepIfDue()
	call(r.ctx, ctxFlush)
	f.last = i
	return nil
}

// Pixels waits for the frame Draw drew last and returns a direct view of its
// mapped staging texture (zero-copy when RowPitch == 4×w), valid until the
// second subsequent Draw reuses that slot.
func (f *Frames) Pixels(w, h int) ([]byte, error) { return f.pixelsAt(f.last, w, h) }

// PixelsPrev waits for the frame before the one Draw drew last and returns a
// direct view of its mapped staging texture, letting a caller submit frame i
// before reading frame i-1.
func (f *Frames) PixelsPrev(w, h int) ([]byte, error) {
	if f.last < 0 {
		return nil, errors.New("d3d11: no frame to read")
	}
	return f.pixelsAt((f.last+1)%len(f.staging), w, h)
}

func (f *Frames) pixelsAt(i, w, h int) ([]byte, error) {
	if i < 0 || i >= len(f.staging) || f.staging[i] == 0 || w <= 0 || h <= 0 || w > f.w || h > f.h {
		return nil, errors.New("d3d11: no frame to read")
	}
	if f.mappedIdx != i {
		f.unmap()
		const mapRead = 1
		var m mapped
		if hr := call(f.r.ctx, ctxMap, f.staging[i], 0, mapRead, 0, uintptr(unsafe.Pointer(&m))); failed(hr) {
			return nil, fmt.Errorf("d3d11: cannot map: %#x", uint32(hr))
		}
		f.mappedIdx, f.mappedData, f.mappedRow = i, m.Data, m.RowPitch
	}
	rowBytes := w * 4
	n := rowBytes * h
	if int(f.mappedRow) == rowBytes {
		return unsafe.Slice((*byte)(ptr(f.mappedData)), n), nil
	}
	if len(f.scratch) < n {
		f.scratch = make([]byte, n)
	}
	for y := range h {
		copy(f.scratch[y*rowBytes:(y+1)*rowBytes], unsafe.Slice((*byte)(ptr(f.mappedData+uintptr(y)*uintptr(f.mappedRow))), rowBytes))
	}
	f.unmap()
	return f.scratch[:n], nil
}

// Read copies the pixels of the frame Draw drew last, w×h, into dst:
// premultiplied BGRA rows from the top, 4×w bytes each. It waits for the
// GPU to finish the frame.
func (f *Frames) Read(dst []byte, w, h int) error {
	if w <= 0 || h <= 0 || len(dst) < 4*w*h {
		return errors.New("d3d11: no frame to read, or too small a buffer")
	}
	pix, err := f.Pixels(w, h)
	if err != nil {
		return err
	}
	copy(dst[:len(pix)], pix)
	f.unmap()
	return nil
}

// Device returns the ID3D11Device* and ID3D11DeviceContext* owned by Frames,
// for zero-copy GPU encoders (such as NVENC DirectX interop) sharing the same
// device.
func (f *Frames) Device() (device, ctx uintptr) {
	return f.r.device, f.r.ctx
}

// ReleaseCOM releases a COM interface pointer and zeroes it.
func ReleaseCOM(p *uintptr) { free(p) }

// CopyTarget performs a GPU-only VRAM-to-VRAM CopyResource from srcTex to dstTex.
func (f *Frames) CopyTarget(dstTex, srcTex uintptr) {
	const ctxCopyResource = 47
	call(f.r.ctx, ctxCopyResource, dstTex, srcTex)
}

// CreateTarget allocates a w×h B8G8R8A8_UNORM D3D11 Texture2D usable as both
// render target and shader resource / GPU encoder input, along with its
// ID3D11RenderTargetView.
func (f *Frames) CreateTarget(w, h int) (tex, rtv uintptr, err error) {
	desc := texture2DDesc{
		Width: uint32(w), Height: uint32(h),
		MipLevels: 1, ArraySize: 1,
		Format: formatB8G8R8A8Unorm, SampleCount: 1,
		Usage:     usageDefault,
		BindFlags: bindRenderTarget | bindShaderResource,
	}
	if hr := call(f.r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&desc)), 0, uintptr(unsafe.Pointer(&tex))); failed(hr) {
		return 0, 0, fmt.Errorf("d3d11: cannot create %dx%d target texture: %#x", w, h, uint32(hr))
	}
	if hr := call(f.r.device, devCreateRenderTargetView, tex, 0, uintptr(unsafe.Pointer(&rtv))); failed(hr) {
		free(&tex)
		return 0, 0, fmt.Errorf("d3d11: cannot create target RTV: %#x", uint32(hr))
	}
	return tex, rtv, nil
}

// DrawTarget draws s directly into the caller's render target view rtv on the
// GPU without touching a swap chain or staging texture, unbinds the render
// target so an external GPU encoder can safely read the backing texture, and
// flushes the immediate context.
func (f *Frames) DrawTarget(s *scene.Scene, rtv uintptr) error {
	r := f.r
	defer r.releaseShared()
	r.frame++
	r.used = 0
	if err := r.syncAtlas(&r.mask, s.MaskAtlas, formatR8Unorm); err != nil {
		return err
	}
	if err := r.syncAtlas(&r.color, s.ColorAtlas, formatR8G8B8A8Unorm); err != nil {
		return err
	}
	r.atlases = [2]*scene.Atlas{s.MaskAtlas, s.ColorAtlas}
	if err := r.drawCanvases(s); err != nil {
		return err
	}
	if err := r.drawScene(s, &r.b, rtv); err != nil {
		return err
	}
	var noRTV uintptr
	call(r.ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&noRTV)), 0)
	r.sweepIfDue()
	call(r.ctx, ctxFlush)
	return nil
}

// Release frees what the Frames hold.
func (f *Frames) Release() {
	f.unmap()
	free(&f.staging[0])
	free(&f.staging[1])
	f.r.Release()
	destroyWindow(f.hwnd)
}
