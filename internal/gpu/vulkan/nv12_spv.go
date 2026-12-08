//go:build linux && !android && (amd64 || arm64)

package vulkan

import "math"

// buildNV12SPIRV emits a minimal SPIR-V 1.3 fragment shader that reads a
// combined image sampler (set 0, binding 0) and writes either BT.709
// limited-range luma (chroma=false -> R8_UNORM) or 2x2 box-averaged chroma
// (chroma=true -> R8G8_UNORM).
func buildNV12SPIRV(chroma bool) []uint32 {
	const (
		spvMagic     = 0x07230203
		spvVersion13 = 0x00010300

		opMemoryModel        = 14
		opEntryPoint         = 15
		opExecutionMode      = 16
		opCapability         = 17
		opTypeVoid           = 19
		opTypeInt            = 21
		opTypeFloat          = 22
		opTypeVector         = 23
		opTypeImage          = 25
		opTypeSampledImage   = 27
		opTypePointer        = 32
		opTypeFunction       = 33
		opConstant           = 43
		opConstantComposite  = 44
		opFunction           = 54
		opFunctionEnd        = 56
		opVariable           = 59
		opLoad               = 61
		opStore              = 62
		opDecorate           = 71
		opVectorShuffle      = 79
		opCompositeConstruct = 80
		opImageFetch         = 95
		opImage              = 100
		opConvertFToS        = 110
		opIAdd               = 128
		opFAdd               = 129
		opVectorTimesScalar  = 142
		opDot                = 148
		opLabel              = 248
		opReturn             = 253

		capShader          = 1
		execModelFragment  = 4
		execModeOriginUL   = 7
		scUniformConstant  = 0
		scInput            = 1
		scOutput           = 3
		decBuiltIn         = 11
		decLocation        = 30
		decBinding         = 33
		decDescriptorSet   = 34
		builtInFragCoord   = 15
		imageOperandsLod   = 0x2
	)

	var w []uint32
	emit := func(op uint32, args ...uint32) {
		w = append(w, uint32(len(args)+1)<<16|op)
		w = append(w, args...)
	}
	nextID := uint32(1)
	id := func() uint32 {
		r := nextID
		nextID++
		return r
	}

	// Reserve 5-word SPIR-V header; fill bound at the end.
	w = append(w, spvMagic, spvVersion13, 0, 0, 0)

	mainID := id()
	tVoid := id()
	tFn := id()
	tF32 := id()
	tI32 := id()
	tVec2 := id()
	tVec3 := id()
	tVec4 := id()
	tIVec2 := id()
	tImg := id()
	tSampledImg := id()
	tPtrInputVec4 := id()
	tPtrOutputVec4 := id()
	tPtrUniformImg := id()
	vFragCoord := id()
	vOutColor := id()
	vSrc := id()

	emit(opCapability, capShader)
	emit(opMemoryModel, 0, 1) // Logical, GLSL450
	// "main\0" encoded little-endian as 2 words.
	emit(opEntryPoint, execModelFragment, mainID, 0x6e69616d, 0x00000000, vFragCoord, vOutColor)
	emit(opExecutionMode, mainID, execModeOriginUL)

	// Decorations
	emit(opDecorate, vFragCoord, decBuiltIn, builtInFragCoord)
	emit(opDecorate, vOutColor, decLocation, 0)
	emit(opDecorate, vSrc, decDescriptorSet, 0)
	emit(opDecorate, vSrc, decBinding, 0)

	// Types
	emit(opTypeVoid, tVoid)
	emit(opTypeFunction, tFn, tVoid)
	emit(opTypeFloat, tF32, 32)
	emit(opTypeInt, tI32, 32, 1)
	emit(opTypeVector, tVec2, tF32, 2)
	emit(opTypeVector, tVec3, tF32, 3)
	emit(opTypeVector, tVec4, tF32, 4)
	emit(opTypeVector, tIVec2, tI32, 2)
	emit(opTypeImage, tImg, tF32, 1, 0, 0, 0, 1, 0) // 2D, sampled, unknown format
	emit(opTypeSampledImage, tSampledImg, tImg)
	emit(opTypePointer, tPtrInputVec4, scInput, tVec4)
	emit(opTypePointer, tPtrOutputVec4, scOutput, tVec4)
	emit(opTypePointer, tPtrUniformImg, scUniformConstant, tSampledImg)

	// Constants
	cF32 := func(v float32) uint32 {
		r := id()
		emit(opConstant, tF32, r, math.Float32bits(v))
		return r
	}
	cI32 := func(v int32) uint32 {
		r := id()
		emit(opConstant, tI32, r, uint32(v))
		return r
	}
	cVec3 := func(x, y, z float32) uint32 {
		a, b, c := cF32(x), cF32(y), cF32(z)
		r := id()
		emit(opConstantComposite, tVec3, r, a, b, c)
		return r
	}

	cI0 := cI32(0)
	cF0 := cF32(0)
	cF1 := cF32(1)

	var cYVec, cYOff uint32
	var cCbVec, cCrVec, cCOff, cF025, cIV10, cIV01, cIV11 uint32
	if !chroma {
		cYVec = cVec3(0.18258588, 0.61423059, 0.06200706)
		cYOff = cF32(16.0 / 255.0)
	} else {
		cCbVec = cVec3(-0.10064373, -0.33857195, 0.43921569)
		cCrVec = cVec3(0.43921569, -0.39894216, -0.04027352)
		cCOff = cF32(128.0 / 255.0)
		cF025 = cF32(0.25)
		cI1 := cI32(1)
		cIV10 = id()
		emit(opConstantComposite, tIVec2, cIV10, cI1, cI0)
		cIV01 = id()
		emit(opConstantComposite, tIVec2, cIV01, cI0, cI1)
		cIV11 = id()
		emit(opConstantComposite, tIVec2, cIV11, cI1, cI1)
	}

	// Global interface variables
	emit(opVariable, tPtrInputVec4, vFragCoord, scInput)
	emit(opVariable, tPtrOutputVec4, vOutColor, scOutput)
	emit(opVariable, tPtrUniformImg, vSrc, scUniformConstant)

	// void main()
	emit(opFunction, tVoid, mainID, 0, tFn)
	emit(opLabel, id())

	fc := id()
	emit(opLoad, tVec4, fc, vFragCoord)
	fcXY := id()
	emit(opVectorShuffle, tVec2, fcXY, fc, fc, 0, 1)
	coord := id()
	emit(opConvertFToS, tIVec2, coord, fcXY)

	si := id()
	emit(opLoad, tSampledImg, si, vSrc)
	img := id()
	emit(opImage, tImg, img, si)

	if !chroma {
		tex := id()
		emit(opImageFetch, tVec4, tex, img, coord, imageOperandsLod, cI0)
		rgb := id()
		emit(opVectorShuffle, tVec3, rgb, tex, tex, 0, 1, 2)
		yd := id()
		emit(opDot, tF32, yd, rgb, cYVec)
		y := id()
		emit(opFAdd, tF32, y, yd, cYOff)
		out := id()
		emit(opCompositeConstruct, tVec4, out, y, cF0, cF0, cF1)
		emit(opStore, vOutColor, out)
	} else {
		p := id()
		emit(opIAdd, tIVec2, p, coord, coord)
		p10 := id()
		emit(opIAdd, tIVec2, p10, p, cIV10)
		p01 := id()
		emit(opIAdd, tIVec2, p01, p, cIV01)
		p11 := id()
		emit(opIAdd, tIVec2, p11, p, cIV11)

		t00 := id()
		emit(opImageFetch, tVec4, t00, img, p, imageOperandsLod, cI0)
		t10 := id()
		emit(opImageFetch, tVec4, t10, img, p10, imageOperandsLod, cI0)
		t01 := id()
		emit(opImageFetch, tVec4, t01, img, p01, imageOperandsLod, cI0)
		t11 := id()
		emit(opImageFetch, tVec4, t11, img, p11, imageOperandsLod, cI0)

		s0 := id()
		emit(opFAdd, tVec4, s0, t00, t10)
		s1 := id()
		emit(opFAdd, tVec4, s1, t01, t11)
		sum := id()
		emit(opFAdd, tVec4, sum, s0, s1)
		avg := id()
		emit(opVectorTimesScalar, tVec4, avg, sum, cF025)
		rgb := id()
		emit(opVectorShuffle, tVec3, rgb, avg, avg, 0, 1, 2)

		cbd := id()
		emit(opDot, tF32, cbd, rgb, cCbVec)
		cb := id()
		emit(opFAdd, tF32, cb, cbd, cCOff)

		crd := id()
		emit(opDot, tF32, crd, rgb, cCrVec)
		cr := id()
		emit(opFAdd, tF32, cr, crd, cCOff)

		out := id()
		emit(opCompositeConstruct, tVec4, out, cb, cr, cF0, cF1)
		emit(opStore, vOutColor, out)
	}

	emit(opReturn)
	emit(opFunctionEnd)

	w[3] = nextID
	return w
}
