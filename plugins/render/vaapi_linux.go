//go:build linux && !android && (amd64 || arm64)

package render

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/egoist/mygo/internal/gpu/vulkan"
	"github.com/egoist/mygo/internal/scene"
)

// vaapi_linux.go implements a zero-copy Vulkan -> VA-API sceneSink on Linux in
// pure Go (CGO_ENABLED=0). Frames are rendered by vulkan.Frames into a ring of
// GPU-resident linear NV12 DMA-BUF buffers, imported directly into VA-API as
// VASurfaceIDs (DRM_PRIME_2), and encoded by libavcodec's h264_vaapi/hevc_vaapi
// on a dedicated goroutine. Only the compressed Annex-B bitstream (~10 KB/frame
// instead of 3.1 MB/frame raw NV12) is muxed with optional audio via ffmpeg -c:v copy.

const (
	vaapiRingSize = 5

	vaInvalidSurface              = ^uint32(0)
	vaRTFormatYUV420              = 0x00000001
	vaSurfAttribPixelFormat       = 1
	vaSurfAttribMemoryType        = 6
	vaSurfAttribExtBufDesc        = 7
	vaSurfAttribSettable          = 2
	vaGenericValInt               = 1
	vaGenericValPointer           = 3
	vaMemTypeDRMPrime2            = 0x40000000
	vaFourCCNV12                  = 'N' | ('V' << 8) | ('1' << 16) | ('2' << 24)
	avHWDeviceTypeVAAPI           = 3
	avOptSearchChildren           = 1
	avNoPTSValue            int64 = -1 << 63
)

type vaDRMPrimeObject struct {
	fd       int32
	size     uint32
	modifier uint64
}

type vaDRMPrimeLayer struct {
	drmFormat   uint32
	numPlanes   uint32
	objectIndex [4]uint32
	offset      [4]uint32
	pitch       [4]uint32
}

type vaDRMPrimeDesc struct {
	fourcc     uint32
	width      uint32
	height     uint32
	numObjects uint32
	objects    [4]vaDRMPrimeObject
	numLayers  uint32
	layers     [4]vaDRMPrimeLayer
}

type vaSurfaceAttrib struct {
	typ     uint32
	flags   uint32
	valType uint32
	_       uint32
	val     uintptr
}

var (
	vaapiLoadOnce sync.Once
	vaapiLoadErr  error

	vaCreateSurfaces  func(dpy uintptr, fmt uint32, w, h uint32, surfs *uint32, n uint32, attrs *vaSurfaceAttrib, numAttrs uint32) int32
	vaDestroySurfaces func(dpy uintptr, surfs *uint32, n int32) int32

	avHWDeviceCtxCreate  func(ctx *uintptr, typ int32, dev string, opts uintptr, flags int32) int32
	avHWFrameCtxAlloc    func(devRef uintptr) uintptr
	avHWFrameCtxInit     func(framesRef uintptr) int32
	avHWFrameGetBuffer   func(framesRef, frame uintptr, flags int32) int32
	avBufferRef          func(buf uintptr) uintptr
	avBufferUnref        func(buf *uintptr)
	avFrameAlloc         func() uintptr
	avFrameFree          func(frame *uintptr)
	avFrameUnref         func(frame uintptr)
	avGetPixFmt          func(name string) int32
	avOptFind            func(obj uintptr, name string, unit uintptr, optFlags, searchFlags int32) uintptr
	avOptSet             func(obj uintptr, name, val string, searchFlags int32) int32
	avOptSetInt          func(obj uintptr, name string, val int64, searchFlags int32) int32
	avCodecFindEncByName func(name string) uintptr
	avCodecAllocContext3 func(codec uintptr) uintptr
	avCodecFreeContext   func(ctx *uintptr)
	avCodecOpen2         func(ctx, codec, opts uintptr) int32
	avCodecSendFrame     func(ctx, frame uintptr) int32
	avCodecReceivePacket func(ctx, pkt uintptr) int32
	avPacketAlloc        func() uintptr
	avPacketFree         func(pkt *uintptr)
	avPacketUnref        func(pkt uintptr)
)

func loadVAAPI() error {
	vaapiLoadOnce.Do(func() {
		libVA, err := purego.Dlopen("libva.so.2", purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err != nil {
			vaapiLoadErr = err
			return
		}
		var libAVU, libAVC uintptr
		for _, pair := range [][2]string{
			{"libavutil.so.59", "libavcodec.so.61"},
			{"libavutil.so.60", "libavcodec.so.62"},
			{"libavutil.so.58", "libavcodec.so.60"},
		} {
			u, err1 := purego.Dlopen(pair[0], purego.RTLD_NOW|purego.RTLD_LOCAL)
			if err1 != nil {
				continue
			}
			c, err2 := purego.Dlopen(pair[1], purego.RTLD_NOW|purego.RTLD_LOCAL)
			if err2 != nil {
				_ = purego.Dlclose(u)
				continue
			}
			libAVU, libAVC = u, c
			break
		}
		if libAVU == 0 || libAVC == 0 {
			vaapiLoadErr = errors.New("render: vaapi: libavcodec/libavutil not found")
			return
		}
		defer func() {
			if v := recover(); v != nil {
				vaapiLoadErr = fmt.Errorf("render: vaapi: %v", v)
			}
		}()
		purego.RegisterLibFunc(&vaCreateSurfaces, libVA, "vaCreateSurfaces")
		purego.RegisterLibFunc(&vaDestroySurfaces, libVA, "vaDestroySurfaces")

		purego.RegisterLibFunc(&avHWDeviceCtxCreate, libAVU, "av_hwdevice_ctx_create")
		purego.RegisterLibFunc(&avHWFrameCtxAlloc, libAVU, "av_hwframe_ctx_alloc")
		purego.RegisterLibFunc(&avHWFrameCtxInit, libAVU, "av_hwframe_ctx_init")
		purego.RegisterLibFunc(&avHWFrameGetBuffer, libAVU, "av_hwframe_get_buffer")
		purego.RegisterLibFunc(&avBufferRef, libAVU, "av_buffer_ref")
		purego.RegisterLibFunc(&avBufferUnref, libAVU, "av_buffer_unref")
		purego.RegisterLibFunc(&avFrameAlloc, libAVU, "av_frame_alloc")
		purego.RegisterLibFunc(&avFrameFree, libAVU, "av_frame_free")
		purego.RegisterLibFunc(&avFrameUnref, libAVU, "av_frame_unref")
		purego.RegisterLibFunc(&avGetPixFmt, libAVU, "av_get_pix_fmt")
		purego.RegisterLibFunc(&avOptFind, libAVU, "av_opt_find")
		purego.RegisterLibFunc(&avOptSet, libAVU, "av_opt_set")
		purego.RegisterLibFunc(&avOptSetInt, libAVU, "av_opt_set_int")

		purego.RegisterLibFunc(&avCodecFindEncByName, libAVC, "avcodec_find_encoder_by_name")
		purego.RegisterLibFunc(&avCodecAllocContext3, libAVC, "avcodec_alloc_context3")
		purego.RegisterLibFunc(&avCodecFreeContext, libAVC, "avcodec_free_context")
		purego.RegisterLibFunc(&avCodecOpen2, libAVC, "avcodec_open2")
		purego.RegisterLibFunc(&avCodecSendFrame, libAVC, "avcodec_send_frame")
		purego.RegisterLibFunc(&avCodecReceivePacket, libAVC, "avcodec_receive_packet")
		purego.RegisterLibFunc(&avPacketAlloc, libAVC, "av_packet_alloc")
		purego.RegisterLibFunc(&avPacketFree, libAVC, "av_packet_free")
		purego.RegisterLibFunc(&avPacketUnref, libAVC, "av_packet_unref")
	})
	return vaapiLoadErr
}

type vaapiSlot struct {
	dma  *vulkan.DMABUFNV12
	surf uint32
}

type vaapiJob struct {
	idx  int // slot index in vaapiSink.slots, or -1 for hold
	hold bool
}

type vaapiSink struct {
	spec   videoSpec
	frames *vulkan.Frames

	hwDevRef    uintptr
	vaDpy       uintptr
	hwFramesRef uintptr
	avCtx       uintptr
	avFrame     uintptr
	avPkt       uintptr
	framePTSOff int

	slots   [vaapiRingSize]vaapiSlot
	prevIdx int // last Vulkan-submitted slot not yet handed to encoder goroutine

	freeCh  chan int
	encCh   chan vaapiJob
	stopCh  chan struct{}
	encDone chan struct{}
	encErr  error
	closed  bool
	aborted bool

	cmd   *exec.Cmd
	in    io.WriteCloser
	w     *bufio.Writer
	errs  bytes.Buffer
	sound string
}

func findDRMRenderNode() string {
	const primary = "/dev/dri/renderD128"
	if _, err := os.Stat(primary); err == nil {
		return primary
	}
	if matches, err := filepath.Glob("/dev/dri/renderD*"); err == nil && len(matches) > 0 {
		return matches[0]
	}
	return ""
}

func newVAAPISink(spec videoSpec, d drawer) (sink, error) {
	if spec.codec != H264 && spec.codec != HEVC {
		return nil, errors.ErrUnsupported
	}
	if spec.alpha || (spec.container != mp4 && spec.container != mov) {
		return nil, errors.ErrUnsupported
	}
	vd, ok := d.(*vkDrawer)
	if !ok || vd == nil || !vd.f.CanDMABUFNV12() {
		return nil, errors.ErrUnsupported
	}
	drmNode := findDRMRenderNode()
	if drmNode == "" {
		return nil, errors.ErrUnsupported
	}
	bin := spec.ffmpeg
	if bin == "" {
		bin = "ffmpeg"
	}
	ffmpegPath, err := exec.LookPath(bin)
	if err != nil {
		return nil, err
	}
	if err := loadVAAPI(); err != nil {
		return nil, err
	}
	s := &vaapiSink{spec: spec, frames: vd.f, prevIdx: -1}
	for i := range s.slots {
		s.slots[i].surf = vaInvalidSurface
	}
	if err := s.open(drmNode, ffmpegPath); err != nil {
		s.abort()
		return nil, err
	}
	return s, nil
}

func (s *vaapiSink) open(drmNode, ffmpegPath string) error {
	if rc := avHWDeviceCtxCreate(&s.hwDevRef, avHWDeviceTypeVAAPI, drmNode, 0, 0); rc < 0 || s.hwDevRef == 0 {
		return fmt.Errorf("render: vaapi: av_hwdevice_ctx_create failed (%d)", rc)
	}
	hwDevData := *(*uintptr)(unsafe.Add(cptr(s.hwDevRef), 8))
	var vaHWCtx uintptr
	switch {
	case *(*int32)(unsafe.Add(cptr(hwDevData), 8)) == avHWDeviceTypeVAAPI:
		vaHWCtx = *(*uintptr)(unsafe.Add(cptr(hwDevData), 16))
	case *(*int32)(unsafe.Add(cptr(hwDevData), 16)) == avHWDeviceTypeVAAPI:
		vaHWCtx = *(*uintptr)(unsafe.Add(cptr(hwDevData), 24))
	default:
		return errors.New("render: vaapi: unrecognized AVHWDeviceContext layout")
	}
	s.vaDpy = *(*uintptr)(cptr(vaHWCtx))
	if s.vaDpy == 0 {
		return errors.New("render: vaapi: null VADisplay")
	}

	// Allocate Vulkan DMA-BUF NV12 ring buffers and import each as a VASurfaceID.
	for i := range s.slots {
		dma, err := s.frames.NewDMABUFNV12()
		if err != nil {
			return err
		}
		s.slots[i].dma = dma
		surf, err := importDMABUFToVASurface(s.vaDpy, dma)
		if err != nil {
			return err
		}
		s.slots[i].surf = surf
	}

	s.hwFramesRef = avHWFrameCtxAlloc(s.hwDevRef)
	if s.hwFramesRef == 0 {
		return errors.New("render: vaapi: av_hwframe_ctx_alloc failed")
	}
	hwfData := *(*uintptr)(unsafe.Add(cptr(s.hwFramesRef), 8))
	var fBase uintptr
	switch {
	case *(*uintptr)(unsafe.Add(cptr(hwfData), 16)) == hwDevData:
		fBase = 56 // FFmpeg 7 / 8
	case *(*uintptr)(unsafe.Add(cptr(hwfData), 24)) == hwDevData:
		fBase = 64 // FFmpeg 6
	default:
		return errors.New("render: vaapi: unrecognized AVHWFramesContext layout")
	}
	pixVAAPI := avGetPixFmt("vaapi")
	pixNV12 := avGetPixFmt("nv12")
	if pixVAAPI < 0 || pixNV12 < 0 {
		return errors.New("render: vaapi: missing vaapi/nv12 pixel formats")
	}
	*(*int32)(unsafe.Add(cptr(hwfData), fBase+0)) = 4 // initial_pool_size
	*(*int32)(unsafe.Add(cptr(hwfData), fBase+4)) = pixVAAPI
	*(*int32)(unsafe.Add(cptr(hwfData), fBase+8)) = pixNV12
	*(*int32)(unsafe.Add(cptr(hwfData), fBase+12)) = int32(s.spec.w)
	*(*int32)(unsafe.Add(cptr(hwfData), fBase+16)) = int32(s.spec.h)
	if rc := avHWFrameCtxInit(s.hwFramesRef); rc < 0 {
		return fmt.Errorf("render: vaapi: av_hwframe_ctx_init failed (%d)", rc)
	}

	codecName := "h264_vaapi"
	if s.spec.codec == HEVC {
		codecName = "hevc_vaapi"
	}
	codec := avCodecFindEncByName(codecName)
	if codec == 0 {
		return fmt.Errorf("render: vaapi: encoder %s not found", codecName)
	}
	s.avCtx = avCodecAllocContext3(codec)
	if s.avCtx == 0 {
		return errors.New("render: vaapi: avcodec_alloc_context3 failed")
	}

	gop := max(int64(30), 2*(s.spec.num+s.spec.den/2)/s.spec.den)
	for _, kv := range [][2]string{
		{"video_size", fmt.Sprintf("%dx%d", s.spec.w, s.spec.h)},
		{"pixel_format", "vaapi"},
		{"time_base", fmt.Sprintf("%d/%d", s.spec.den, s.spec.num)},
		{"color_primaries", "bt709"},
		{"color_trc", "bt709"},
		{"colorspace", "bt709"},
		{"color_range", "mpeg"},
	} {
		if rc := avOptSet(s.avCtx, kv[0], kv[1], 0); rc < 0 {
			return fmt.Errorf("render: vaapi: set %s=%s failed (%d)", kv[0], kv[1], rc)
		}
	}
	_ = avOptSetInt(s.avCtx, "g", gop, 0)
	_ = avOptSetInt(s.avCtx, "bf", 0, 0)
	if s.spec.explicitBitrate && s.spec.bitrate > 0 {
		_ = avOptSetInt(s.avCtx, "b", int64(s.spec.bitrate), 0)
	} else {
		qp := int64(21)
		if s.spec.codec == HEVC {
			qp = 24
		}
		_ = avOptSet(s.avCtx, "rc_mode", "CQP", avOptSearchChildren)
		_ = avOptSetInt(s.avCtx, "qp", qp, avOptSearchChildren)
	}

	opt := avOptFind(s.avCtx, "hwaccel_flags", 0, 0, 0)
	if opt == 0 {
		return errors.New("render: vaapi: hwaccel_flags option not found")
	}
	hwFramesOff := uintptr(*(*int32)(unsafe.Add(cptr(opt), 16))) - 16
	*(*uintptr)(unsafe.Add(cptr(s.avCtx), hwFramesOff)) = avBufferRef(s.hwFramesRef)
	if rc := avCodecOpen2(s.avCtx, codec, 0); rc < 0 {
		return fmt.Errorf("render: vaapi: avcodec_open2(%s) failed (%d)", codecName, rc)
	}

	s.avFrame = avFrameAlloc()
	s.avPkt = avPacketAlloc()
	if s.avFrame == 0 || s.avPkt == 0 {
		return errors.New("render: vaapi: frame/packet alloc failed")
	}
	s.framePTSOff = findAVFramePTSOffset(s.avFrame)
	if s.framePTSOff < 0 {
		return errors.New("render: vaapi: unrecognized AVFrame.pts layout")
	}

	// Launch lightweight ffmpeg -c:v copy muxer receiving ONLY compressed Annex-B bitstream.
	inFmt := "h264"
	if s.spec.codec == HEVC {
		inFmt = "hevc"
	}
	args := []string{
		"-hide_banner", "-loglevel", "error", "-nostdin", "-y",
		"-f", inFmt, "-framerate", fmt.Sprintf("%d/%d", s.spec.num, s.spec.den),
		"-i", "pipe:0",
	}
	if s.spec.sound != nil {
		var err error
		if s.sound, err = writeRaw(filepath.Dir(s.spec.path), s.spec.sound); err != nil {
			return err
		}
		args = append(args,
			"-f", "s16le", "-ar", strconv.Itoa(sampleRate), "-ac", "2", "-i", s.sound,
			"-map", "0:v", "-map", "1:a",
			"-c:a", "aac", "-b:a", strconv.Itoa(s.spec.audioBitrate),
		)
	}
	args = append(args, "-c:v", "copy",
		"-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv")
	if s.spec.codec == HEVC {
		args = append(args, "-tag:v", "hvc1")
	}
	if s.spec.container == mp4 {
		args = append(args, "-video_track_timescale", "15360", "-movflags", "+faststart")
	}
	args = append(args, s.spec.path)

	ctx := s.spec.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	s.cmd = exec.CommandContext(ctx, ffmpegPath, args...)
	s.cmd.Stderr = &s.errs
	var err error
	if s.in, err = s.cmd.StdinPipe(); err != nil {
		return err
	}
	if err = s.cmd.Start(); err != nil {
		return fmt.Errorf("render: vaapi muxer start: %w", err)
	}
	s.w = bufio.NewWriterSize(s.in, 256<<10)

	s.freeCh = make(chan int, vaapiRingSize)
	for i := range vaapiRingSize {
		s.freeCh <- i
	}
	s.encCh = make(chan vaapiJob, vaapiRingSize)
	s.stopCh = make(chan struct{})
	s.encDone = make(chan struct{})
	go s.runEncoder()
	return nil
}

func importDMABUFToVASurface(vaDpy uintptr, dma *vulkan.DMABUFNV12) (uint32, error) {
	desc := vaDRMPrimeDesc{
		fourcc:     vaFourCCNV12,
		width:      uint32(dma.Width),
		height:     uint32(dma.Height),
		numObjects: 1,
		numLayers:  1,
	}
	desc.objects[0] = vaDRMPrimeObject{fd: int32(dma.FD), size: dma.Size, modifier: 0}
	desc.layers[0] = vaDRMPrimeLayer{
		drmFormat: vaFourCCNV12,
		numPlanes: 2,
		offset:    [4]uint32{0, dma.UVOffset, 0, 0},
		pitch:     [4]uint32{dma.Pitch, dma.Pitch, 0, 0},
	}
	attrs := [3]vaSurfaceAttrib{
		{typ: vaSurfAttribPixelFormat, flags: vaSurfAttribSettable, valType: vaGenericValInt, val: vaFourCCNV12},
		{typ: vaSurfAttribMemoryType, flags: vaSurfAttribSettable, valType: vaGenericValInt, val: vaMemTypeDRMPrime2},
		{typ: vaSurfAttribExtBufDesc, flags: vaSurfAttribSettable, valType: vaGenericValPointer, val: uintptr(unsafe.Pointer(&desc))},
	}
	var surf uint32
	if rc := vaCreateSurfaces(vaDpy, vaRTFormatYUV420, uint32(dma.Width), uint32(dma.Height), &surf, 1, &attrs[0], uint32(len(attrs))); rc != 0 {
		return 0, fmt.Errorf("render: vaapi: vaCreateSurfaces(DRM_PRIME_2) failed (%d)", rc)
	}
	return surf, nil
}

func findAVFramePTSOffset(frame uintptr) int {
	for off := 120; off <= 200; off += 8 {
		if *(*int64)(unsafe.Add(cptr(frame), uintptr(off))) == avNoPTSValue {
			return off
		}
	}
	return -1
}

func (s *vaapiSink) runEncoder() {
	defer close(s.encDone)
	var encErr error
	var pts int64
	heldIdx := -1

	encodeSurf := func(surf uint32) error {
		if rc := avHWFrameGetBuffer(s.hwFramesRef, s.avFrame, 0); rc < 0 {
			return fmt.Errorf("render: vaapi: av_hwframe_get_buffer failed (%d)", rc)
		}
		*(*uintptr)(unsafe.Add(cptr(s.avFrame), 24)) = uintptr(surf)
		*(*int64)(unsafe.Add(cptr(s.avFrame), uintptr(s.framePTSOff))) = pts
		pts++
		rc := avCodecSendFrame(s.avCtx, s.avFrame)
		avFrameUnref(s.avFrame)
		if rc < 0 {
			return fmt.Errorf("render: vaapi: avcodec_send_frame failed (%d)", rc)
		}
		return s.drainPackets()
	}

loop:
	for {
		select {
		case <-s.stopCh:
			break loop
		case job, ok := <-s.encCh:
			if !ok {
				break loop
			}
			if job.hold {
				if heldIdx >= 0 && encErr == nil {
					encErr = encodeSurf(s.slots[heldIdx].surf)
				}
			} else {
				if encErr == nil {
					encErr = encodeSurf(s.slots[job.idx].surf)
				}
				if heldIdx >= 0 {
					s.freeCh <- heldIdx
				}
				heldIdx = job.idx
			}
			if encErr != nil {
				break loop
			}
		}
	}

	if encErr == nil {
		select {
		case <-s.stopCh:
		default:
			if rc := avCodecSendFrame(s.avCtx, 0); rc >= 0 {
				encErr = s.drainPackets()
			}
			if encErr == nil {
				encErr = s.w.Flush()
			}
		}
	}
	_ = s.in.Close()
	waitErr := s.cmd.Wait()
	if encErr != nil {
		s.encErr = encErr
	} else if waitErr != nil {
		s.encErr = waitErr
	}
}

func (s *vaapiSink) drainPackets() error {
	for {
		rc := avCodecReceivePacket(s.avCtx, s.avPkt)
		if rc < 0 {
			return nil
		}
		dataPtr := *(*uintptr)(unsafe.Add(cptr(s.avPkt), 24))
		size := *(*int32)(unsafe.Add(cptr(s.avPkt), 32))
		var writeErr error
		if dataPtr != 0 && size > 0 {
			_, writeErr = s.w.Write(unsafe.Slice((*byte)(cptr(dataPtr)), int(size)))
		}
		avPacketUnref(s.avPkt)
		if writeErr != nil {
			return writeErr
		}
	}
}

// scene renders sc into the next free VRAM DMA-BUF NV12 slot and hands the
// previously rendered slot to the background VA-API encoder goroutine.
func (s *vaapiSink) scene(_ int, sc *scene.Scene) error {
	var idx int
	select {
	case idx = <-s.freeCh:
	case <-s.encDone:
		return s.formatErr(s.encErr)
	}
	if err := s.frames.DrawToDMABUFNV12(sc, s.slots[idx].dma); err != nil {
		s.freeCh <- idx
		return err
	}
	if s.prevIdx >= 0 {
		prev := s.prevIdx
		s.prevIdx = -1
		if err := s.frames.WaitDMABUFNV12(s.slots[prev].dma); err != nil {
			s.freeCh <- prev
			s.freeCh <- idx
			return err
		}
		select {
		case s.encCh <- vaapiJob{idx: prev}:
		case <-s.encDone:
			return s.formatErr(s.encErr)
		}
	}
	s.prevIdx = idx
	return nil
}

func (s *vaapiSink) flush() error {
	if s.prevIdx < 0 {
		return nil
	}
	prev := s.prevIdx
	s.prevIdx = -1
	if err := s.frames.WaitDMABUFNV12(s.slots[prev].dma); err != nil {
		return err
	}
	select {
	case s.encCh <- vaapiJob{idx: prev}:
		return nil
	case <-s.encDone:
		return s.formatErr(s.encErr)
	}
}

func (s *vaapiSink) hold(_ int) error {
	if err := s.flush(); err != nil {
		return err
	}
	select {
	case s.encCh <- vaapiJob{idx: -1, hold: true}:
		return nil
	case <-s.encDone:
		return s.formatErr(s.encErr)
	}
}

func (s *vaapiSink) frame(_ int, _ []byte) error {
	return errors.New("render: vaapi: unexpected pixel frame call")
}

func (s *vaapiSink) formatErr(err error) error {
	if msg := strings.TrimSpace(s.errs.String()); msg != "" {
		return errors.New("render: vaapi muxer: " + msg)
	}
	if err == nil {
		return errors.New("render: vaapi: encoder stopped unexpectedly")
	}
	return err
}

func (s *vaapiSink) close() error {
	defer s.cleanup()
	if err := s.flush(); err != nil {
		return err
	}
	if !s.closed {
		s.closed = true
		close(s.encCh)
	}
	<-s.encDone
	if s.encErr != nil {
		return s.formatErr(s.encErr)
	}
	return nil
}

func (s *vaapiSink) abort() {
	if s.encDone != nil {
		if !s.aborted {
			s.aborted = true
			close(s.stopCh)
			if s.cmd != nil && s.cmd.Process != nil {
				_ = s.cmd.Process.Kill()
			}
		}
		<-s.encDone
	} else {
		if s.in != nil {
			_ = s.in.Close()
		}
		if s.cmd != nil && s.cmd.Process != nil {
			_ = s.cmd.Process.Kill()
			_ = s.cmd.Wait()
		}
	}
	s.cleanup()
}

func (s *vaapiSink) cleanup() {
	if s.avPkt != 0 {
		avPacketFree(&s.avPkt)
	}
	if s.avFrame != 0 {
		avFrameFree(&s.avFrame)
	}
	if s.avCtx != 0 {
		avCodecFreeContext(&s.avCtx)
	}
	if s.hwFramesRef != 0 {
		avBufferUnref(&s.hwFramesRef)
	}
	for i := range s.slots {
		if s.slots[i].surf != vaInvalidSurface && s.vaDpy != 0 {
			surf := s.slots[i].surf
			vaDestroySurfaces(s.vaDpy, &surf, 1)
			s.slots[i].surf = vaInvalidSurface
		}
		if s.slots[i].dma != nil {
			s.frames.FreeDMABUFNV12(s.slots[i].dma)
			s.slots[i].dma = nil
		}
	}
	if s.hwDevRef != 0 {
		avBufferUnref(&s.hwDevRef)
	}
	s.vaDpy = 0
	if s.sound != "" {
		_ = os.Remove(s.sound)
		s.sound = ""
	}
}
