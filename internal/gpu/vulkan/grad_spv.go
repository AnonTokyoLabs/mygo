//go:build linux && !android && (amd64 || arm64)

package vulkan

import "math"

// buildLinearGradSPIRV emits a minimal SPIR-V 1.3 fragment shader for an
// unclipped axis-aligned 2-to-4-stop sRGB linear gradient. All parameters live
// in a 112-byte PushConstant block (0 SSBO reads, 0 texture reads):
//
//	v0: (g.x, g.y, dx/len2, dy/len2)
//	v1: (at0, at1, at2, 0)
//	v2: (invSpan0, invSpan1, invSpan2, 0)
//	c0..c3: premultiplied RGBA stop colors (already scaled by opacity)
func buildLinearGradSPIRV() []uint32 {
	const (
		spvMagic     = 0x07230203
		spvVersion13 = 0x00010300

		opExtInstImport      = 11
		opExtInst            = 12
		opMemoryModel        = 14
		opEntryPoint         = 15
		opExecutionMode      = 16
		opCapability         = 17
		opTypeVoid           = 19
		opTypeInt            = 21
		opTypeFloat          = 22
		opTypeVector         = 23
		opTypeStruct         = 30
		opTypePointer        = 32
		opTypeFunction       = 33
		opConstant           = 43
		opConstantComposite  = 44
		opFunction           = 54
		opFunctionEnd        = 56
		opVariable           = 59
		opLoad               = 61
		opStore              = 62
		opAccessChain        = 65
		opDecorate           = 71
		opMemberDecorate     = 72
		opVectorShuffle      = 79
		opCompositeConstruct = 80
		opFSub               = 131
		opFMul               = 133
		opDot                = 148
		opLabel              = 248
		opReturn             = 253

		capShader         = 1
		execModelFragment = 4
		execModeOriginUL  = 7
		scInput           = 1
		scOutput          = 3
		scPushConstant    = 9
		decBlock          = 2
		decBuiltIn        = 11
		decLocation       = 30
		decOffset         = 35
		builtInFragCoord  = 15

		glslFClamp = 43
		glslFMix   = 46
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

	glslExt := id()
	mainID := id()
	tVoid := id()
	tFn := id()
	tF32 := id()
	tI32 := id()
	tVec2 := id()
	tVec3 := id()
	tVec4 := id()
	tPushStruct := id()
	tPtrInputVec4 := id()
	tPtrOutputVec4 := id()
	tPtrPushStruct := id()
	tPtrPushVec4 := id()
	vFragCoord := id()
	vOutColor := id()
	vPush := id()

	emit(opCapability, capShader)
	// "GLSL.std.450\0" little-endian (4 words).
	emit(opExtInstImport, glslExt, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000)
	emit(opMemoryModel, 0, 1) // Logical, GLSL450
	// "main\0" little-endian (2 words). SPIR-V 1.3 lists only Input/Output.
	emit(opEntryPoint, execModelFragment, mainID, 0x6e69616d, 0x00000000, vFragCoord, vOutColor)
	emit(opExecutionMode, mainID, execModeOriginUL)

	// Decorations
	emit(opDecorate, vFragCoord, decBuiltIn, builtInFragCoord)
	emit(opDecorate, vOutColor, decLocation, 0)
	emit(opDecorate, tPushStruct, decBlock)
	for i := uint32(0); i < 7; i++ {
		emit(opMemberDecorate, tPushStruct, i, decOffset, i*16)
	}

	// Types
	emit(opTypeVoid, tVoid)
	emit(opTypeFunction, tFn, tVoid)
	emit(opTypeFloat, tF32, 32)
	emit(opTypeInt, tI32, 32, 1)
	emit(opTypeVector, tVec2, tF32, 2)
	emit(opTypeVector, tVec3, tF32, 3)
	emit(opTypeVector, tVec4, tF32, 4)
	emit(opTypeStruct, tPushStruct, tVec4, tVec4, tVec4, tVec4, tVec4, tVec4, tVec4)
	emit(opTypePointer, tPtrInputVec4, scInput, tVec4)
	emit(opTypePointer, tPtrOutputVec4, scOutput, tVec4)
	emit(opTypePointer, tPtrPushStruct, scPushConstant, tPushStruct)
	emit(opTypePointer, tPtrPushVec4, scPushConstant, tVec4)

	// Constants
	cF0 := id()
	emit(opConstant, tF32, cF0, math.Float32bits(0))
	cF1 := id()
	emit(opConstant, tF32, cF1, math.Float32bits(1))
	cV3Zero := id()
	emit(opConstantComposite, tVec3, cV3Zero, cF0, cF0, cF0)
	cV3One := id()
	emit(opConstantComposite, tVec3, cV3One, cF1, cF1, cF1)

	var cI [7]uint32
	for i := range cI {
		cI[i] = id()
		emit(opConstant, tI32, cI[i], uint32(i))
	}

	// Global interface variables
	emit(opVariable, tPtrInputVec4, vFragCoord, scInput)
	emit(opVariable, tPtrOutputVec4, vOutColor, scOutput)
	emit(opVariable, tPtrPushStruct, vPush, scPushConstant)

	// void main()
	emit(opFunction, tVoid, mainID, 0, tFn)
	emit(opLabel, id())

	loadPush := func(idx int) uint32 {
		ptr := id()
		emit(opAccessChain, tPtrPushVec4, ptr, vPush, cI[idx])
		val := id()
		emit(opLoad, tVec4, val, ptr)
		return val
	}
	v0 := loadPush(0)
	v1 := loadPush(1)
	v2 := loadPush(2)
	c0 := loadPush(3)
	c1 := loadPush(4)
	c2 := loadPush(5)
	c3 := loadPush(6)

	fc := id()
	emit(opLoad, tVec4, fc, vFragCoord)
	p := id()
	emit(opVectorShuffle, tVec2, p, fc, fc, 0, 1)

	origin := id()
	emit(opVectorShuffle, tVec2, origin, v0, v0, 0, 1)
	dir := id()
	emit(opVectorShuffle, tVec2, dir, v0, v0, 2, 3)
	diff := id()
	emit(opFSub, tVec2, diff, p, origin)
	t := id()
	emit(opDot, tF32, t, diff, dir)

	t3 := id()
	emit(opCompositeConstruct, tVec3, t3, t, t, t)
	at3 := id()
	emit(opVectorShuffle, tVec3, at3, v1, v1, 0, 1, 2)
	inv3 := id()
	emit(opVectorShuffle, tVec3, inv3, v2, v2, 0, 1, 2)
	dt3 := id()
	emit(opFSub, tVec3, dt3, t3, at3)
	raw3 := id()
	emit(opFMul, tVec3, raw3, dt3, inv3)
	f3 := id()
	emit(opExtInst, tVec3, f3, glslExt, glslFClamp, raw3, cV3Zero, cV3One)

	fx := id()
	emit(opVectorShuffle, tVec4, fx, f3, f3, 0, 0, 0, 0)
	fy := id()
	emit(opVectorShuffle, tVec4, fy, f3, f3, 1, 1, 1, 1)
	fz := id()
	emit(opVectorShuffle, tVec4, fz, f3, f3, 2, 2, 2, 2)

	col1 := id()
	emit(opExtInst, tVec4, col1, glslExt, glslFMix, c0, c1, fx)
	col2 := id()
	emit(opExtInst, tVec4, col2, glslExt, glslFMix, col1, c2, fy)
	col3 := id()
	emit(opExtInst, tVec4, col3, glslExt, glslFMix, col2, c3, fz)

	emit(opStore, vOutColor, col3)
	emit(opReturn)
	emit(opFunctionEnd)

	w[3] = nextID
	return w
}
