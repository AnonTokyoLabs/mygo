//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"unsafe"

	"github.com/egoist/mygo/internal/gpu"
)

// canNV12 reports whether the device can render to R8_UNORM and R8G8_UNORM
// color attachments for GPU-side BGRA->NV12 conversion.
func (r *Renderer) canNV12() bool {
	const need = formatFeatureColor
	for _, f := range []uint32{formatR8Unorm, formatR8G8Unorm} {
		var fp formatProperties
		call(r.d.inst.getPhysicalDeviceFormatProperties, r.d.phys, uintptr(f), uintptr(unsafe.Pointer(&fp)))
		if fp.optimal&need != need {
			return false
		}
	}
	return true
}

// nv12Pipes lazily creates the graphics pipelines converting BGRA to BT.709
// limited-range NV12 luma (R8) and 2x2 subsampled chroma (R8G8).
func (d *device) nv12Pipes() (yPipe, uvPipe uintptr, err error) {
	d.mu.Lock()
	yPipe, uvPipe = d.nv12YPipe, d.nv12UVPipe
	d.mu.Unlock()
	if yPipe != 0 && uvPipe != 0 {
		return yPipe, uvPipe, nil
	}
	yMod, err := d.shaderModule(buildNV12SPIRV(false))
	if err != nil {
		return 0, 0, err
	}
	uvMod, err := d.shaderModule(buildNV12SPIRV(true))
	if err != nil {
		call(d.vk.destroyShaderModule, d.dev, yMod, 0)
		return 0, 0, err
	}
	main := cstr("main")
	blend := pipelineColorBlendAttachmentState{writeMask: colorComponentAll}
	yStages := [2]pipelineShaderStageCreateInfo{
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageVertex, module: d.passVS, name: main},
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageFragment, module: yMod, name: main},
	}
	yP, err := d.graphicsPipeline(yStages[:], d.passLayout, formatR8Unorm, &blend)
	if err != nil {
		call(d.vk.destroyShaderModule, d.dev, yMod, 0)
		call(d.vk.destroyShaderModule, d.dev, uvMod, 0)
		return 0, 0, err
	}
	uvStages := [2]pipelineShaderStageCreateInfo{
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageVertex, module: d.passVS, name: main},
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageFragment, module: uvMod, name: main},
	}
	uvP, err := d.graphicsPipeline(uvStages[:], d.passLayout, formatR8G8Unorm, &blend)
	if err != nil {
		call(d.vk.destroyPipeline, d.dev, yP, 0)
		call(d.vk.destroyShaderModule, d.dev, yMod, 0)
		call(d.vk.destroyShaderModule, d.dev, uvMod, 0)
		return 0, 0, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.nv12YPipe != 0 && d.nv12UVPipe != 0 {
		call(d.vk.destroyPipeline, d.dev, yP, 0)
		call(d.vk.destroyPipeline, d.dev, uvP, 0)
		call(d.vk.destroyShaderModule, d.dev, yMod, 0)
		call(d.vk.destroyShaderModule, d.dev, uvMod, 0)
		return d.nv12YPipe, d.nv12UVPipe, nil
	}
	d.nv12Y, d.nv12UV = yMod, uvMod
	d.nv12YPipe, d.nv12UVPipe = yP, uvP
	d.cacheSaveDirty = true
	return yP, uvP, nil
}

// readBackNV12 converts src (BGRA) into yImg (R8) and uvImg (R8G8) on the GPU,
// then copies the tightly packed NV12 planes into buf (Y at 0, UV at w*h).
func (r *Renderer) readBackNV12(src, yImg, uvImg *vkImage, buf uintptr) error {
	return r.readBackNV12Strided(src, yImg, uvImg, buf, 0, uint32(yImg.w*yImg.h), true)
}

// readBackNV12Strided converts src (BGRA) into BT.709 limited-range NV12 planes
// and copies them into buf with row pitch (in bytes, 0 = tightly packed) and UV
// plane byte offset uvOffset. When hostVisible is true, adds a transfer->host
// barrier for CPU readback; otherwise leaves the buffer GPU-resident for DMA-BUF
// consumers (synchronized via the slot fence).
func (r *Renderer) readBackNV12Strided(src, yImg, uvImg *vkImage, buf uintptr, pitch, uvOffset uint32, hostVisible bool) error {
	d := r.d
	yPipe, uvPipe, err := d.nv12Pipes()
	if err != nil {
		return err
	}
	set, err := r.descriptorSet(d.passSetLayout)
	if err != nil {
		return err
	}
	r.barrier(src, layoutShaderRead)
	r.writeSet(set, []uintptr{src.view}, 0, nil, nil, 0)
	vk := &d.vk

	drawPlane := func(dst *vkImage, pipe uintptr) {
		r.barrier(dst, layoutColor)
		r.scratch.color = renderingAttachmentInfo{sType: stRenderingAttachmentInfo, view: dst.view, layout: layoutColor, loadOp: loadOpDontCare, storeOp: storeOpStore}
		r.scratch.rendering = renderingInfo{sType: stRenderingInfo, area: rect2D{w: uint32(dst.w), h: uint32(dst.h)}, layerCount: 1, colorCount: 1, colors: unsafe.Pointer(&r.scratch.color)}
		call(vk.cmdBeginRendering, r.cb, uintptr(unsafe.Pointer(&r.scratch.rendering)))
		r.scratch.viewport = viewport{w: float32(dst.w), h: float32(dst.h), maxDepth: 1}
		call(vk.cmdSetViewport, r.cb, 0, 1, uintptr(unsafe.Pointer(&r.scratch.viewport)))
		r.setScissor(gpu.Scissor{Right: int32(dst.w), Bottom: int32(dst.h)})
		call(vk.cmdBindPipeline, r.cb, pipelineBindGraphics, pipe)
		r.scratch.sets[0] = set
		call(vk.cmdBindDescriptorSets, r.cb, pipelineBindGraphics, d.passLayout, 0, 1, uintptr(unsafe.Pointer(&r.scratch.sets[0])), 0, 0)
		call(vk.cmdDraw, r.cb, 4, 1, 0, 0)
		call(vk.cmdEndRendering, r.cb)
	}

	drawPlane(yImg, yPipe)
	drawPlane(uvImg, uvPipe)

	r.barrier(yImg, layoutTransferSrc)
	r.scratch.copy = bufferImageCopy{
		offset:            0,
		rowLength:         pitch, // R8_UNORM: 1 byte/texel, so rowLength in texels == pitch in bytes
		subresourceLayers: subresourceLayers{aspect: aspectColor, layers: 1},
		imageExtent:       extent3D{uint32(yImg.w), uint32(yImg.h), 1},
	}
	call(vk.cmdCopyImageToBuffer, r.cb, yImg.img, layoutTransferSrc, buf, 1, uintptr(unsafe.Pointer(&r.scratch.copy)))

	r.barrier(uvImg, layoutTransferSrc)
	r.scratch.copy = bufferImageCopy{
		offset:            uint64(uvOffset),
		rowLength:         pitch / 2, // R8G8_UNORM: 2 bytes/texel, so rowLength in texels == pitch/2
		subresourceLayers: subresourceLayers{aspect: aspectColor, layers: 1},
		imageExtent:       extent3D{uint32(uvImg.w), uint32(uvImg.h), 1},
	}
	call(vk.cmdCopyImageToBuffer, r.cb, uvImg.img, layoutTransferSrc, buf, 1, uintptr(unsafe.Pointer(&r.scratch.copy)))

	if hostVisible {
		mb := memoryBarrier{sType: stMemoryBarrier, src: accessTransferWrite, dst: accessHostRead}
		call(vk.cmdPipelineBarrier, r.cb, stageTransfer, stageHost, 0, 1, uintptr(unsafe.Pointer(&mb)), 0, 0, 0, 0)
	}
	return nil
}
