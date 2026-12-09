//go:build windows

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
	"syscall"
	"unsafe"

	"github.com/egoist/mygo/internal/gpu/d3d11"
	"github.com/egoist/mygo/internal/gpu/d3d11/device"
	"github.com/egoist/mygo/internal/scene"
)

// nvenc_windows.go implements a zero-copy Direct3D 11 -> NVENC (nvEncodeAPI64.dll)
// sceneSink in pure Go (CGO_ENABLED=0). Frames are rendered directly by d3d11.Frames
// into a ring of ID3D11Texture2D render targets in VRAM and encoded directly from
// those textures by NVENC hardware silicon (with native GPU BGRA -> BT.709 NV12
// color space conversion). Only the tiny compressed Annex-B bitstream (~5-15 KB/frame
// instead of 8.3 MB/frame raw BGRA) is muxed with optional audio via ffmpeg -c:v copy.

const (
	nvencAPIMajorVersion = 12
	nvencAPIMinorVersion = 1
	nvencAPIVersion      = nvencAPIMajorVersion | (nvencAPIMinorVersion << 24)

	nvencFuncListVer     = nvencAPIVersion | (2 << 16) | (0x7 << 28)
	nvencOpenSessExVer   = nvencAPIVersion | (1 << 16) | (0x7 << 28)
	nvencPresetConfigVer = nvencAPIVersion | (4 << 16) | (0x7 << 28) | (1 << 31)
	nvencConfigVer       = nvencAPIVersion | (8 << 16) | (0x7 << 28) | (1 << 31)
	nvencRCParamsVer     = nvencAPIVersion | (1 << 16) | (0x7 << 28)
	nvencInitParamsVer   = nvencAPIVersion | (6 << 16) | (0x7 << 28) | (1 << 31)
	nvencCreateBSBufVer  = nvencAPIVersion | (1 << 16) | (0x7 << 28)
	nvencRegResVer       = nvencAPIVersion | (4 << 16) | (0x7 << 28)
	nvencMapResVer       = nvencAPIVersion | (4 << 16) | (0x7 << 28)
	nvencPicParamsVer    = nvencAPIVersion | (6 << 16) | (0x7 << 28) | (1 << 31)
	nvencLockBSVer       = nvencAPIVersion | (1 << 16) | (0x7 << 28) | (1 << 31)

	nvencSuccess           = 0
	nvencErrNeedMoreInput  = 17
	nvencDeviceTypeDirectX = 0
	nvencInputResDirectX   = 0
	nvencBufferUsageInput  = 0
	nvencBufferFmtARGB     = 0x01000000 // little-endian B8G8R8A8 (DXGI_FORMAT_B8G8R8A8_UNORM)
	nvencPicStructFrame    = 0x01
	nvencPicFlagEOS        = 0x08
	nvencFrameFieldFrame   = 0x01
	nvencRCModeVBR         = 0x01
	nvencTuningHighQuality = 1
	nvencVUIFormatUnspec   = 5
	nvencVUIBT709          = 1
	nvencEntropyCABAC      = 1
	nvencMultiPassDisabled = 0
	nvencRingSize          = 8
)

var (
	nvencCodecH264GUID = guid{0x6bc82762, 0x4e63, 0x4ca4, [8]byte{0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf}}
	nvencCodecHEVCGUID = guid{0x790cdc88, 0x4522, 0x4d7b, [8]byte{0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03}}

	nvencH264ProfileHighGUID = guid{0xe7cbc309, 0x4f7a, 0x4b89, [8]byte{0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10}}
	nvencHEVCProfileMainGUID = guid{0xb514c39a, 0xb55b, 0x40fa, [8]byte{0x87, 0x8f, 0xf1, 0x25, 0x3b, 0x4d, 0xfd, 0xec}}

	nvencPresetP1GUID = guid{0xfc0a8d3e, 0x45f8, 0x4cf8, [8]byte{0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf}}
	nvencPresetP2GUID = guid{0xf581cfb8, 0x88d6, 0x4381, [8]byte{0x93, 0xf0, 0xdf, 0x13, 0xf9, 0xc2, 0x7d, 0xab}}
	nvencPresetP3GUID = guid{0x36850110, 0x3a07, 0x441f, [8]byte{0x94, 0xd5, 0x36, 0x70, 0x63, 0x1f, 0x91, 0xf6}}
	nvencPresetP4GUID = guid{0x90a7b826, 0xdf06, 0x4862, [8]byte{0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81}}
	nvencPresetP5GUID = guid{0x21c6e6b4, 0x297a, 0x4cba, [8]byte{0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3}}
	nvencPresetP6GUID = guid{0x8e75c279, 0x6299, 0x4ab6, [8]byte{0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5}}
	nvencPresetP7GUID = guid{0x84848c12, 0x6f71, 0x4c13, [8]byte{0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74}}
)

// ABI-exact NVENC SDK 12.1 structures (Windows x86_64).

type nvEncFunctionList struct {
	Version                        uint32
	Reserved                       uint32
	NvEncOpenEncodeSession         uintptr
	NvEncGetEncodeGUIDCount        uintptr
	NvEncGetEncodeProfileGUIDCount uintptr
	NvEncGetEncodeProfileGUIDs     uintptr
	NvEncGetEncodeGUIDs            uintptr
	NvEncGetInputFormatCount       uintptr
	NvEncGetInputFormats           uintptr
	NvEncGetEncodeCaps             uintptr
	NvEncGetEncodePresetCount      uintptr
	NvEncGetEncodePresetGUIDs      uintptr
	NvEncGetEncodePresetConfig     uintptr
	NvEncInitializeEncoder         uintptr
	NvEncCreateInputBuffer         uintptr
	NvEncDestroyInputBuffer        uintptr
	NvEncCreateBitstreamBuffer     uintptr
	NvEncDestroyBitstreamBuffer    uintptr
	NvEncEncodePicture             uintptr
	NvEncLockBitstream             uintptr
	NvEncUnlockBitstream           uintptr
	NvEncLockInputBuffer           uintptr
	NvEncUnlockInputBuffer         uintptr
	NvEncGetEncodeStats            uintptr
	NvEncGetSequenceParams         uintptr
	NvEncRegisterAsyncEvent        uintptr
	NvEncUnregisterAsyncEvent      uintptr
	NvEncMapInputResource          uintptr
	NvEncUnmapInputResource        uintptr
	NvEncDestroyEncoder            uintptr
	NvEncInvalidateRefFrames       uintptr
	NvEncOpenEncodeSessionEx       uintptr
	NvEncRegisterResource          uintptr
	NvEncUnregisterResource        uintptr
	NvEncReconfigureEncoder        uintptr
	Reserved1                      uintptr
	NvEncCreateMVBuffer            uintptr
	NvEncDestroyMVBuffer           uintptr
	NvEncRunMotionEstimationOnly   uintptr
	NvEncGetLastErrorString        uintptr
	NvEncSetIOCudaStreams          uintptr
	NvEncGetEncodePresetConfigEx   uintptr
	NvEncGetSequenceParamEx        uintptr
	NvEncRestoreEncoderState       uintptr
	NvEncLookaheadPicture          uintptr
	Reserved2                      [275]uintptr
}

type nvEncOpenSessionExParams struct {
	Version    uint32
	DeviceType uint32
	Device     uintptr
	Reserved   uintptr
	APIVersion uint32
	Reserved1  [253]uint32
	Reserved2  [64]uintptr
}

type nvEncQP struct {
	QPInterP uint32
	QPInterB uint32
	QPIntra  uint32
}

type nvEncRCParams struct {
	Version                uint32
	RateControlMode        uint32
	ConstQP                nvEncQP
	AverageBitRate         uint32
	MaxBitRate             uint32
	VBVBufferSize          uint32
	VBVInitialDelay        uint32
	BitFields              uint32
	MinQP                  nvEncQP
	MaxQP                  nvEncQP
	InitialRCQP            nvEncQP
	TemporalLayerIdxMask   uint32
	TemporalLayerQP        [8]uint8
	TargetQuality          uint8
	TargetQualityLSB       uint8
	LookaheadDepth         uint16
	LowDelayKeyFrameScale  uint8
	YDcQPIndexOffset       int8
	UDcQPIndexOffset       int8
	VDcQPIndexOffset       int8
	QPMapMode              uint32
	MultiPass              uint32
	AlphaLayerBitrateRatio uint32
	CbQPIndexOffset        int8
	CrQPIndexOffset        int8
	Reserved2              uint16
	Reserved               [4]uint32
}

type nvEncVUIParams struct {
	OverscanInfoPresentFlag      uint32
	OverscanInfo                 uint32
	VideoSignalTypePresentFlag   uint32
	VideoFormat                  uint32
	VideoFullRangeFlag           uint32
	ColourDescriptionPresentFlag uint32
	ColourPrimaries              uint32
	TransferCharacteristics      uint32
	ColourMatrix                 uint32
	ChromaSampleLocationFlag     uint32
	ChromaSampleLocationTop      uint32
	ChromaSampleLocationBot      uint32
	BitstreamRestrictionFlag     uint32
	TimingInfoPresentFlag        uint32
	NumUnitInTicks               uint32
	TimeScale                    uint32
	Reserved                     [12]uint32
}

type nvEncConfigH264 struct {
	BitFields                  uint32
	Level                      uint32
	IDRPeriod                  uint32
	SeparateColourPlaneFlag    uint32
	DisableDeblockingFilterIDC uint32
	NumTemporalLayers          uint32
	SPSId                      uint32
	PPSId                      uint32
	AdaptiveTransformMode      uint32
	FMOMode                    uint32
	BDirectMode                uint32
	EntropyCodingMode          uint32
	StereoMode                 uint32
	IntraRefreshPeriod         uint32
	IntraRefreshCnt            uint32
	MaxNumRefFrames            uint32
	SliceMode                  uint32
	SliceModeData              uint32
	H264VUIParameters          nvEncVUIParams
	LTRNumFrames               uint32
	LTRTrustMode               uint32
	ChromaFormatIDC            uint32
	MaxTemporalLayers          uint32
	UseBFramesAsRef            uint32
	NumRefL0                   uint32
	NumRefL1                   uint32
	Reserved1                  [267]uint32
	Reserved2                  [64]uintptr
}

type nvEncConfigHEVC struct {
	Level                   uint32
	Tier                    uint32
	MinCUSize               uint32
	MaxCUSize               uint32
	BitFields               uint32
	IDRPeriod               uint32
	IntraRefreshPeriod      uint32
	IntraRefreshCnt         uint32
	MaxNumRefFramesInDPB    uint32
	LTRNumFrames            uint32
	VPSId                   uint32
	SPSId                   uint32
	PPSId                   uint32
	SliceMode               uint32
	SliceModeData           uint32
	MaxTemporalLayersMinus1 uint32
	HEVCVUIParameters       nvEncVUIParams
	LTRTrustMode            uint32
	UseBFramesAsRef         uint32
	NumRefL0                uint32
	NumRefL1                uint32
	Reserved1               [214]uint32
	Reserved2               [64]uintptr
}

type nvEncConfig struct {
	Version            uint32
	ProfileGUID        guid
	GOPLength          uint32
	FrameIntervalP     int32
	MonoChromeEncoding uint32
	FrameFieldMode     uint32
	MVPrecision        uint32
	RCParams           nvEncRCParams
	EncodeCodecConfig  [224]uint64 // union NV_ENC_CODEC_CONFIG (1792 bytes, 8-byte aligned)
	Reserved           [278]uint32
	Reserved2          [64]uintptr
}

type nvEncPresetConfig struct {
	Version   uint32
	_         uint32 // alignment padding before 8-byte aligned nvEncConfig
	PresetCfg nvEncConfig
	Reserved1 [255]uint32
	_         uint32 // alignment padding before Reserved2
	Reserved2 [64]uintptr
}

type nvEncMEHintCounts struct {
	BitFields uint32
	Reserved1 [3]uint32
}

type nvEncInitializeParams struct {
	Version                 uint32
	EncodeGUID              guid
	PresetGUID              guid
	EncodeWidth             uint32
	EncodeHeight            uint32
	DARWidth                uint32
	DARHeight               uint32
	FrameRateNum            uint32
	FrameRateDen            uint32
	EnableEncodeAsync       uint32
	EnablePTD               uint32
	BitFields               uint32
	PrivDataSize            uint32
	_                       uint32 // align PrivData to 8
	PrivData                uintptr
	EncodeConfig            *nvEncConfig
	MaxEncodeWidth          uint32
	MaxEncodeHeight         uint32
	MaxMEHintCountsPerBlock [2]nvEncMEHintCounts
	TuningInfo              uint32
	BufferFormat            uint32
	NumStateBuffers         uint32
	OutputStatsLevel        uint32
	Reserved                [285]uint32
	_                       uint32 // align Reserved2 to 8
	Reserved2               [64]uintptr
}

type nvEncCreateBitstreamBuffer struct {
	Version            uint32
	Size               uint32
	MemoryHeap         uint32
	Reserved           uint32
	BitstreamBuffer    uintptr
	BitstreamBufferPtr uintptr
	Reserved1          [58]uint32
	Reserved2          [64]uintptr
}

type nvEncRegisterResource struct {
	Version            uint32
	ResourceType       uint32
	Width              uint32
	Height             uint32
	Pitch              uint32
	SubResourceIndex   uint32
	ResourceToRegister uintptr
	RegisteredResource uintptr
	BufferFormat       uint32
	BufferUsage        uint32
	InputFencePoint    uintptr
	ChromaOffset       [2]uint32
	Reserved1          [245]uint32
	_                  uint32 // align Reserved2 to 8
	Reserved2          [61]uintptr
}

type nvEncMapInputResource struct {
	Version            uint32
	SubResourceIndex   uint32
	InputResource      uintptr
	RegisteredResource uintptr
	MappedResource     uintptr
	MappedBufferFmt    uint32
	Reserved1          [251]uint32
	Reserved2          [63]uintptr
}

type nvEncPicParams struct {
	Version              uint32
	InputWidth           uint32
	InputHeight          uint32
	InputPitch           uint32
	EncodePicFlags       uint32
	FrameIdx             uint32
	InputTimeStamp       uint64
	InputDuration        uint64
	InputBuffer          uintptr
	OutputBitstream      uintptr
	CompletionEvent      uintptr
	BufferFmt            uint32
	PictureStruct        uint32
	PictureType          uint32
	_                    uint32      // align CodecPicParams to 8
	CodecPicParams       [194]uint64 // union NV_ENC_CODEC_PIC_PARAMS (1552 bytes, 8-byte aligned)
	MEHintCountsPerBlock [2]nvEncMEHintCounts
	MEExternalHints      uintptr
	Reserved1            [6]uint32
	Reserved2            [2]uintptr
	QPDeltaMap           uintptr
	QPDeltaMapSize       uint32
	ReservedBitFields    uint32
	MEHintRefPicDist     [2]uint16
	_                    uint32 // align AlphaBuffer to 8
	AlphaBuffer          uintptr
	MEExternalSbHints    uintptr
	MESbHintsCount       uint32
	StateBufferIdx       uint32
	OutputReconBuffer    uintptr
	Reserved3            [284]uint32
	Reserved4            [57]uintptr
}

type nvEncLockBitstream struct {
	Version               uint32
	BitFields             uint32
	OutputBitstream       uintptr
	SliceOffsets          uintptr
	FrameIdx              uint32
	HWEncodeStatus        uint32
	NumSlices             uint32
	BitstreamSizeInBytes  uint32
	OutputTimeStamp       uint64
	OutputDuration        uint64
	BitstreamBufferPtr    uintptr
	PictureType           uint32
	PictureStruct         uint32
	FrameAvgQP            uint32
	FrameSatd             uint32
	LTRFrameIdx           uint32
	LTRFrameBitmap        uint32
	TemporalId            uint32
	IntraMBCount          uint32
	InterMBCount          uint32
	AverageMVX            int32
	AverageMVY            int32
	AlphaLayerSizeInBytes uint32
	OutputStatsPtrSize    uint32
	_                     uint32 // align OutputStatsPtr to 8
	OutputStatsPtr        uintptr
	FrameIdxDisplay       uint32
	Reserved1             [220]uint32
	_                     uint32 // align Reserved2 to 8
	Reserved2             [63]uintptr
	ReservedInternal      [8]uint32
}

// Compile-time ABI size assertions against NVENC SDK 12.1 x86_64 MSVC layout.
const (
	_ = uint(0) - uint(unsafe.Sizeof(nvEncRCParams{})-128)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncVUIParams{})-112)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncConfigH264{})-1792)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncConfigHEVC{})-1560)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncConfig{})-3584)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncPresetConfig{})-5128)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncInitializeParams{})-1808)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncOpenSessionExParams{})-1552)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncRegisterResource{})-1536)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncMapInputResource{})-1544)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncPicParams{})-3360)
	_ = uint(0) - uint(unsafe.Sizeof(nvEncLockBitstream{})-1552)
)

var (
	nvencOnce     sync.Once
	nvencErr      error
	nvencFuncs    nvEncFunctionList
	nvencDLL      = syscall.NewLazyDLL(device.SystemDir() + `\nvEncodeAPI64.dll`)
	nvencCreateFn = nvencDLL.NewProc("NvEncodeAPICreateInstance")
)

func loadNVEnc() error {
	nvencOnce.Do(func() {
		if err := nvencCreateFn.Find(); err != nil {
			nvencErr = fmt.Errorf("render: nvenc unavailable: %w", err)
			return
		}
		nvencFuncs.Version = nvencFuncListVer
		st, _, _ := nvencCreateFn.Call(uintptr(unsafe.Pointer(&nvencFuncs)))
		if st != nvencSuccess {
			nvencErr = fmt.Errorf("render: NvEncodeAPICreateInstance failed (status=%d)", st)
			return
		}
		if nvencFuncs.NvEncOpenEncodeSessionEx == 0 || nvencFuncs.NvEncInitializeEncoder == 0 ||
			nvencFuncs.NvEncEncodePicture == 0 || nvencFuncs.NvEncLockBitstream == 0 {
			nvencErr = errors.New("render: nvEncodeAPI64.dll missing required entrypoints")
		}
	})
	return nvencErr
}

// HasDirectNVENC reports whether direct zero-copy D3D11->NVENC encoding is
// available on this Windows host (nvEncodeAPI64.dll loaded and ffmpeg muxer
// reachable in PATH).
func HasDirectNVENC(ffmpegBin string) bool {
	if os.Getenv("MYGO_DISABLE_NVENC") == "1" {
		return false
	}
	if err := loadNVEnc(); err != nil {
		return false
	}
	if ffmpegBin == "" {
		ffmpegBin = "ffmpeg"
	}
	_, err := exec.LookPath(ffmpegBin)
	return err == nil
}

type nvencSlot struct {
	tex    uintptr // ID3D11Texture2D
	rtv    uintptr // ID3D11RenderTargetView
	reg    uintptr // NV_ENC_REGISTERED_PTR
	bs     uintptr // NV_ENC_OUTPUT_PTR
	mapped uintptr // NV_ENC_INPUT_PTR (non-zero while in-flight)
	inUse  bool
}

// nvencSink renders frames directly into D3D11 VRAM textures and encodes them
// with hardware NVENC without any CPU pixel readback or raw-frame pipe.
type nvencSink struct {
	spec    videoSpec
	frames  *d3d11.Frames
	encoder uintptr
	slots   [nvencRingSize]nvencSlot
	next    int
	last    int   // index of slot holding the most recently drawn frame (-1 if none)
	flight  []int // FIFO queue of in-flight slot indices awaiting lock+write
	frameNo uint32

	// Lightweight ffmpeg -c:v copy muxer receiving only compressed Annex-B packets.
	cmd   *exec.Cmd
	in    io.WriteCloser
	w     *bufio.Writer
	errs  bytes.Buffer
	sound string
}

func nvencPresetGUID() guid {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("MYGO_NVENC_PRESET"))) {
	case "p1":
		return nvencPresetP1GUID
	case "p2":
		return nvencPresetP2GUID
	case "p3":
		return nvencPresetP3GUID
	case "p5":
		return nvencPresetP5GUID
	case "p6":
		return nvencPresetP6GUID
	case "p7":
		return nvencPresetP7GUID
	default:
		return nvencPresetP4GUID
	}
}

func newNVEncSink(spec videoSpec, d drawer) (sink, error) {
	if spec.container != mp4 && spec.container != mov {
		return nil, errors.ErrUnsupported
	}
	if spec.codec != H264 && spec.codec != HEVC {
		return nil, errors.ErrUnsupported
	}
	if spec.alpha {
		return nil, errors.ErrUnsupported
	}
	dd, ok := d.(*d3dDrawer)
	if !ok || dd == nil || dd.f == nil || dd.f.Software() {
		return nil, errors.ErrUnsupported
	}
	if err := loadNVEnc(); err != nil {
		return nil, err
	}
	ffmpegBin := spec.ffmpeg
	if ffmpegBin == "" {
		ffmpegBin = "ffmpeg"
	}
	ffmpegPath, err := exec.LookPath(ffmpegBin)
	if err != nil {
		return nil, fmt.Errorf("render: nvenc muxer requires ffmpeg: %w", err)
	}

	s := &nvencSink{
		spec:   spec,
		frames: dd.f,
		last:   -1,
		flight: make([]int, 0, nvencRingSize),
	}
	if err := s.open(ffmpegPath); err != nil {
		s.abort()
		return nil, err
	}
	return s, nil
}

func (s *nvencSink) open(ffmpegPath string) error {
	dev, _ := s.frames.Device()
	if dev == 0 {
		return errors.New("render: nvenc: missing D3D11 device")
	}

	// 1. Open NVENC DirectX session bound directly to d3d11.Frames' ID3D11Device.
	openParams := nvEncOpenSessionExParams{
		Version:    nvencOpenSessExVer,
		DeviceType: nvencDeviceTypeDirectX,
		Device:     dev,
		APIVersion: nvencAPIVersion,
	}
	st, _, _ := syscall.SyscallN(nvencFuncs.NvEncOpenEncodeSessionEx,
		uintptr(unsafe.Pointer(&openParams)),
		uintptr(unsafe.Pointer(&s.encoder)))
	if st != nvencSuccess || s.encoder == 0 {
		return fmt.Errorf("render: nvenc: OpenEncodeSessionEx failed (status=%d)", st)
	}

	codecGUID := nvencCodecH264GUID
	profileGUID := nvencH264ProfileHighGUID
	if s.spec.codec == HEVC {
		codecGUID = nvencCodecHEVCGUID
		profileGUID = nvencHEVCProfileMainGUID
	}
	presetGUID := nvencPresetGUID()

	// 2. Query preset defaults (note: Windows x64 ABI passes 16-byte GUIDs by hidden pointer).
	var presetCfg nvEncPresetConfig
	presetCfg.Version = nvencPresetConfigVer
	presetCfg.PresetCfg.Version = nvencConfigVer
	st, _, _ = syscall.SyscallN(nvencFuncs.NvEncGetEncodePresetConfigEx,
		s.encoder,
		uintptr(unsafe.Pointer(&codecGUID)),
		uintptr(unsafe.Pointer(&presetGUID)),
		uintptr(nvencTuningHighQuality),
		uintptr(unsafe.Pointer(&presetCfg)))
	if st != nvencSuccess {
		return fmt.Errorf("render: nvenc: GetEncodePresetConfigEx failed (status=%d)", st)
	}

	// 3. Configure encoder: zero B-frame reorder delay (IPP) for clean Annex-B
	// timestamps + BT.709 VUI + CQ VBR (or explicit bitrate) + Spatial AQ.
	cfg := presetCfg.PresetCfg
	cfg.Version = nvencConfigVer
	cfg.ProfileGUID = profileGUID
	gop := max(uint32(s.spec.num/max(s.spec.den, 1))*2, 30)
	cfg.GOPLength = gop
	cfg.FrameIntervalP = 1 // IPP: DTS == PTS, zero reorder latency, instant seeking
	cfg.FrameFieldMode = nvencFrameFieldFrame
	cfg.RCParams.Version = nvencRCParamsVer
	cfg.RCParams.RateControlMode = nvencRCModeVBR
	cfg.RCParams.MultiPass = nvencMultiPassDisabled
	cfg.RCParams.BitFields |= 1 << 3  // enableAQ = 1 (Spatial AQ)
	cfg.RCParams.BitFields &^= 1 << 5 // enableLookahead = 0 (keep low ring latency)
	if s.spec.explicitBitrate && s.spec.bitrate > 0 {
		cfg.RCParams.AverageBitRate = uint32(s.spec.bitrate)
		cfg.RCParams.MaxBitRate = uint32(s.spec.bitrate) * 3 / 2
		cfg.RCParams.TargetQuality = 0
	} else {
		cfg.RCParams.AverageBitRate = 0
		cfg.RCParams.MaxBitRate = 0
		if s.spec.codec == HEVC {
			cfg.RCParams.TargetQuality = 22
		} else {
			cfg.RCParams.TargetQuality = 19
		}
		cfg.RCParams.TargetQualityLSB = 0
	}

	vui := nvEncVUIParams{
		VideoSignalTypePresentFlag:   1,
		VideoFormat:                  nvencVUIFormatUnspec,
		VideoFullRangeFlag:           0, // limited range 16..235 (standard BT.709)
		ColourDescriptionPresentFlag: 1,
		ColourPrimaries:              nvencVUIBT709,
		TransferCharacteristics:      nvencVUIBT709,
		ColourMatrix:                 nvencVUIBT709,
	}
	if s.spec.codec == H264 {
		h264 := (*nvEncConfigH264)(unsafe.Pointer(&cfg.EncodeCodecConfig[0]))
		h264.IDRPeriod = gop
		h264.ChromaFormatIDC = 1
		h264.EntropyCodingMode = nvencEntropyCABAC
		h264.BitFields |= 1 << 12 // repeatSPSPPS = 1
		h264.H264VUIParameters = vui
	} else {
		hevc := (*nvEncConfigHEVC)(unsafe.Pointer(&cfg.EncodeCodecConfig[0]))
		hevc.IDRPeriod = gop
		hevc.BitFields |= 1 << 7  // repeatSPSPPS = 1
		hevc.BitFields &^= 3 << 9 // chromaFormatIDC bits 9..10
		hevc.BitFields |= 1 << 9  // chromaFormatIDC = 1 (4:2:0)
		hevc.HEVCVUIParameters = vui
	}

	initParams := nvEncInitializeParams{
		Version:         nvencInitParamsVer,
		EncodeGUID:      codecGUID,
		PresetGUID:      presetGUID,
		EncodeWidth:     uint32(s.spec.w),
		EncodeHeight:    uint32(s.spec.h),
		DARWidth:        uint32(s.spec.w),
		DARHeight:       uint32(s.spec.h),
		FrameRateNum:    uint32(s.spec.num),
		FrameRateDen:    uint32(s.spec.den),
		EnablePTD:       1,
		EncodeConfig:    &cfg,
		MaxEncodeWidth:  uint32(s.spec.w),
		MaxEncodeHeight: uint32(s.spec.h),
		TuningInfo:      nvencTuningHighQuality,
	}
	st, _, _ = syscall.SyscallN(nvencFuncs.NvEncInitializeEncoder,
		s.encoder,
		uintptr(unsafe.Pointer(&initParams)))
	if st != nvencSuccess {
		return fmt.Errorf("render: nvenc: InitializeEncoder failed (status=%d)", st)
	}

	// 4. Allocate ring of D3D11 render target textures + register with NVENC + bitstream buffers.
	for i := range s.slots {
		slot := &s.slots[i]
		tex, rtv, err := s.frames.CreateTarget(s.spec.w, s.spec.h)
		if err != nil {
			return err
		}
		slot.tex, slot.rtv = tex, rtv

		reg := nvEncRegisterResource{
			Version:            nvencRegResVer,
			ResourceType:       nvencInputResDirectX,
			Width:              uint32(s.spec.w),
			Height:             uint32(s.spec.h),
			Pitch:              0, // DirectX requires pitch = 0
			ResourceToRegister: tex,
			BufferFormat:       nvencBufferFmtARGB,
			BufferUsage:        nvencBufferUsageInput,
		}
		st, _, _ = syscall.SyscallN(nvencFuncs.NvEncRegisterResource,
			s.encoder,
			uintptr(unsafe.Pointer(&reg)))
		if st != nvencSuccess || reg.RegisteredResource == 0 {
			return fmt.Errorf("render: nvenc: RegisterResource[%d] failed (status=%d)", i, st)
		}
		slot.reg = reg.RegisteredResource

		bs := nvEncCreateBitstreamBuffer{Version: nvencCreateBSBufVer}
		st, _, _ = syscall.SyscallN(nvencFuncs.NvEncCreateBitstreamBuffer,
			s.encoder,
			uintptr(unsafe.Pointer(&bs)))
		if st != nvencSuccess || bs.BitstreamBuffer == 0 {
			return fmt.Errorf("render: nvenc: CreateBitstreamBuffer[%d] failed (status=%d)", i, st)
		}
		slot.bs = bs.BitstreamBuffer
	}

	// 5. Launch lightweight ffmpeg -c:v copy muxer receiving ONLY compressed Annex-B bitstream.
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
	args = append(args, "-c:v", "copy")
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
		return fmt.Errorf("render: nvenc muxer start: %w", err)
	}
	s.w = bufio.NewWriterSize(s.in, 256<<10)
	return nil
}

// scene renders sc straight into the next free VRAM texture and submits it to NVENC.
func (s *nvencSink) scene(_ int, sc *scene.Scene) error {
	idx := s.next
	s.next = (s.next + 1) % nvencRingSize
	for s.slots[idx].inUse {
		if err := s.drainOne(); err != nil {
			return err
		}
	}
	slot := &s.slots[idx]
	if err := s.frames.DrawTarget(sc, slot.rtv); err != nil {
		return err
	}
	if err := s.submitSlot(idx); err != nil {
		return err
	}
	s.last = idx
	// Keep up to nvencRingSize-1 frames overlapped in flight for maximum GPU/NVENC concurrency.
	if len(s.flight) >= nvencRingSize-1 {
		if err := s.drainOne(); err != nil {
			return err
		}
	}
	return nil
}

// hold copies the last VRAM texture to the next free ring slot on the GPU
// (VRAM-to-VRAM CopyResource, ~10us) and submits it to NVENC without stalling
// or flushing the in-flight pipeline, preserving strict CFR frame count.
func (s *nvencSink) hold(_ int) error {
	if s.last < 0 {
		return nil
	}
	idx := s.next
	s.next = (s.next + 1) % nvencRingSize
	for s.slots[idx].inUse {
		if err := s.drainOne(); err != nil {
			return err
		}
	}
	s.frames.CopyTarget(s.slots[idx].tex, s.slots[s.last].tex)
	if err := s.submitSlot(idx); err != nil {
		return err
	}
	s.last = idx
	if len(s.flight) >= nvencRingSize-1 {
		if err := s.drainOne(); err != nil {
			return err
		}
	}
	return nil
}

func (s *nvencSink) submitSlot(idx int) error {
	slot := &s.slots[idx]
	m := nvEncMapInputResource{
		Version:            nvencMapResVer,
		RegisteredResource: slot.reg,
	}
	st, _, _ := syscall.SyscallN(nvencFuncs.NvEncMapInputResource,
		s.encoder,
		uintptr(unsafe.Pointer(&m)))
	if st != nvencSuccess || m.MappedResource == 0 {
		return fmt.Errorf("render: nvenc: MapInputResource failed (status=%d)", st)
	}
	slot.mapped = m.MappedResource

	pic := nvEncPicParams{
		Version:         nvencPicParamsVer,
		InputWidth:      uint32(s.spec.w),
		InputHeight:     uint32(s.spec.h),
		InputPitch:      0,
		FrameIdx:        s.frameNo,
		InputTimeStamp:  uint64(s.frameNo),
		InputBuffer:     slot.mapped,
		OutputBitstream: slot.bs,
		BufferFmt:       m.MappedBufferFmt,
		PictureStruct:   nvencPicStructFrame,
	}
	s.frameNo++

	st, _, _ = syscall.SyscallN(nvencFuncs.NvEncEncodePicture,
		s.encoder,
		uintptr(unsafe.Pointer(&pic)))
	if st != nvencSuccess && st != nvencErrNeedMoreInput {
		syscall.SyscallN(nvencFuncs.NvEncUnmapInputResource, s.encoder, slot.mapped)
		slot.mapped = 0
		return fmt.Errorf("render: nvenc: EncodePicture failed (status=%d)", st)
	}
	slot.inUse = true
	s.flight = append(s.flight, idx)
	return nil
}

func (s *nvencSink) drainOne() error {
	if len(s.flight) == 0 {
		return nil
	}
	idx := s.flight[0]
	s.flight = s.flight[1:]
	slot := &s.slots[idx]

	lock := nvEncLockBitstream{
		Version:         nvencLockBSVer,
		OutputBitstream: slot.bs,
	}
	st, _, _ := syscall.SyscallN(nvencFuncs.NvEncLockBitstream,
		s.encoder,
		uintptr(unsafe.Pointer(&lock)))
	if st != nvencSuccess {
		s.unmapSlot(slot)
		return fmt.Errorf("render: nvenc: LockBitstream failed (status=%d)", st)
	}

	var writeErr error
	if lock.BitstreamSizeInBytes > 0 && lock.BitstreamBufferPtr != 0 {
		pkt := unsafe.Slice((*byte)(cptr(lock.BitstreamBufferPtr)), lock.BitstreamSizeInBytes)
		_, writeErr = s.w.Write(pkt)
	}
	syscall.SyscallN(nvencFuncs.NvEncUnlockBitstream, s.encoder, slot.bs)
	s.unmapSlot(slot)
	if writeErr != nil {
		return s.muxFailed(writeErr)
	}
	return nil
}

func (s *nvencSink) unmapSlot(slot *nvencSlot) {
	if slot.mapped != 0 {
		syscall.SyscallN(nvencFuncs.NvEncUnmapInputResource, s.encoder, slot.mapped)
		slot.mapped = 0
	}
	slot.inUse = false
}

func (s *nvencSink) flush() error {
	if s.encoder != 0 {
		eos := nvEncPicParams{
			Version:        nvencPicParamsVer,
			EncodePicFlags: nvencPicFlagEOS,
		}
		syscall.SyscallN(nvencFuncs.NvEncEncodePicture, s.encoder, uintptr(unsafe.Pointer(&eos)))
	}
	for len(s.flight) > 0 {
		if err := s.drainOne(); err != nil {
			return err
		}
	}
	return nil
}

func (s *nvencSink) frame(int, []byte) error {
	return errors.New("render: nvencSink expects GPU scenes, not CPU pixel buffers")
}

func (s *nvencSink) muxFailed(err error) error {
	if s.in != nil {
		s.in.Close()
	}
	if s.cmd != nil {
		s.cmd.Wait()
	}
	if msg := strings.TrimSpace(s.errs.String()); msg != "" {
		return errors.New("render: nvenc muxer: " + msg)
	}
	return fmt.Errorf("render: nvenc muxer: %w", err)
}

func (s *nvencSink) close() error {
	defer s.releaseNVEnc()
	defer s.removeSound()
	if err := s.flush(); err != nil {
		return err
	}
	if s.w != nil {
		if err := s.w.Flush(); err != nil {
			return s.muxFailed(err)
		}
	}
	if s.in != nil {
		s.in.Close()
		s.in = nil
	}
	if s.cmd != nil {
		if err := s.cmd.Wait(); err != nil {
			return s.muxFailed(err)
		}
		s.cmd = nil
	}
	return nil
}

func (s *nvencSink) abort() {
	s.releaseNVEnc()
	if s.in != nil {
		s.in.Close()
		s.in = nil
	}
	if s.cmd != nil && s.cmd.Process != nil {
		s.cmd.Process.Kill()
		s.cmd.Wait()
		s.cmd = nil
	}
	s.removeSound()
}

func (s *nvencSink) removeSound() {
	if s.sound != "" {
		os.Remove(s.sound)
		s.sound = ""
	}
}

func (s *nvencSink) releaseNVEnc() {
	for i := range s.slots {
		slot := &s.slots[i]
		if s.encoder != 0 {
			if slot.mapped != 0 {
				syscall.SyscallN(nvencFuncs.NvEncUnmapInputResource, s.encoder, slot.mapped)
				slot.mapped = 0
			}
			if slot.bs != 0 {
				syscall.SyscallN(nvencFuncs.NvEncDestroyBitstreamBuffer, s.encoder, slot.bs)
				slot.bs = 0
			}
			if slot.reg != 0 {
				syscall.SyscallN(nvencFuncs.NvEncUnregisterResource, s.encoder, slot.reg)
				slot.reg = 0
			}
		}
		d3d11.ReleaseCOM(&slot.rtv)
		d3d11.ReleaseCOM(&slot.tex)
		slot.inUse = false
	}
	s.flight = nil
	if s.encoder != 0 {
		syscall.SyscallN(nvencFuncs.NvEncDestroyEncoder, s.encoder)
		s.encoder = 0
	}
}
