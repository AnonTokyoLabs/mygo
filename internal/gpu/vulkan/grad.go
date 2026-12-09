//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"math"
	"unsafe"

	"github.com/egoist/mygo/internal/gpu"
	"github.com/egoist/mygo/internal/scene"
)

// gradPush is the 112-byte PushConstant block for buildLinearGradSPIRV.
type gradPush struct {
	v0 [4]float32 // (g.x, g.y, dx/len2, dy/len2)
	v1 [4]float32 // (at0, at1, at2, 0)
	v2 [4]float32 // (invSpan0, invSpan1, invSpan2, 0)
	c  [4][4]float32
}

// gradPipes lazily creates the minimal pipeline layout and BGRA8 pipelines
// (opaque & alpha-blended) for fast 2-to-4-stop sRGB linear gradients.
func (d *device) gradPipes() (opaquePipe, blendPipe uintptr, err error) {
	d.mu.Lock()
	opaquePipe, blendPipe = d.gradOpaquePipe, d.gradBlendPipe
	d.mu.Unlock()
	if opaquePipe != 0 && blendPipe != 0 {
		return opaquePipe, blendPipe, nil
	}
	pcr := pushConstantRange{stages: shaderStageFragment, size: uint32(unsafe.Sizeof(gradPush{}))}
	lci := pipelineLayoutCreateInfo{
		sType:      stPipelineLayoutCreateInfo,
		rangeCount: 1,
		ranges:     unsafe.Pointer(&pcr),
	}
	var layout uintptr
	if err := check("vkCreatePipelineLayout", call(d.vk.createPipelineLayout, d.dev, uintptr(unsafe.Pointer(&lci)), 0, uintptr(unsafe.Pointer(&layout)))); err != nil {
		return 0, 0, err
	}
	fsMod, err := d.shaderModule(buildLinearGradSPIRV())
	if err != nil {
		call(d.vk.destroyPipelineLayout, d.dev, layout, 0)
		return 0, 0, err
	}
	main := cstr("main")
	stages := [2]pipelineShaderStageCreateInfo{
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageVertex, module: d.passVS, name: main},
		{sType: stPipelineShaderStageCreateInfo, stage: shaderStageFragment, module: fsMod, name: main},
	}
	opaqueBlend := pipelineColorBlendAttachmentState{writeMask: colorComponentAll}
	opP, err := d.graphicsPipeline(stages[:], layout, formatB8G8R8A8Unorm, &opaqueBlend)
	if err != nil {
		call(d.vk.destroyShaderModule, d.dev, fsMod, 0)
		call(d.vk.destroyPipelineLayout, d.dev, layout, 0)
		return 0, 0, err
	}
	overBlend := pipelineColorBlendAttachmentState{
		enable:    1,
		srcColor:  blendOne,
		dstColor:  blendOneMinusSrcAlpha,
		srcAlpha:  blendOne,
		dstAlpha:  blendOneMinusSrcAlpha,
		writeMask: colorComponentAll,
	}
	blP, err := d.graphicsPipeline(stages[:], layout, formatB8G8R8A8Unorm, &overBlend)
	if err != nil {
		call(d.vk.destroyPipeline, d.dev, opP, 0)
		call(d.vk.destroyShaderModule, d.dev, fsMod, 0)
		call(d.vk.destroyPipelineLayout, d.dev, layout, 0)
		return 0, 0, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.gradOpaquePipe != 0 && d.gradBlendPipe != 0 {
		call(d.vk.destroyPipeline, d.dev, opP, 0)
		call(d.vk.destroyPipeline, d.dev, blP, 0)
		call(d.vk.destroyShaderModule, d.dev, fsMod, 0)
		call(d.vk.destroyPipelineLayout, d.dev, layout, 0)
		return d.gradOpaquePipe, d.gradBlendPipe, nil
	}
	d.gradLayout = layout
	d.gradFS = fsMod
	d.gradOpaquePipe, d.gradBlendPipe = opP, blP
	d.cacheSaveDirty = true
	return opP, blP, nil
}

// fastLinearGrad reports whether batch i is a single unclipped integer-rect
// 2-to-4-stop sRGB linear gradient that can run on the push-constant fast path.
func (r *Renderer) fastLinearGrad(d *drawState, i int) (push gradPush, rectSc gpu.Scissor, opaque, ok bool) {
	if r.cur.format != formatB8G8R8A8Unorm || d.b.Wide {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	b := d.b.Batches[i]
	if b.Count != 1 || b.Effect != nil || b.Backdrop != 0 || b.ClipMask != 0 || b.Image != 0 || b.Hole {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	in := &d.b.Instances[b.Start]
	if in.Params[0] != 0 || in.Params[1] != 0 {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	if in.Radii != ([4]float32{}) || in.UV != ([4]float32{}) {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	if in.Transform0[3] != 0 || in.Transform0[0] != 1 || in.Transform0[1] != 0 || in.Transform0[2] != 0 ||
		in.Transform1[0] != 0 || in.Transform1[1] != 1 || in.Transform1[2] != 0 || in.Transform2 != ([4]float32{}) {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	rx, ry, rw, rh := in.Rect[0], in.Rect[1], in.Rect[2], in.Rect[3]
	if rw <= 0 || rh <= 0 ||
		rx != float32(math.Floor(float64(rx))) || ry != float32(math.Floor(float64(ry))) ||
		rw != float32(math.Floor(float64(rw))) || rh != float32(math.Floor(float64(rh))) {
		return gradPush{}, gpu.Scissor{}, false, false
	}
	if in.Transform1[3] != 3 {
		if in.ClipRadii != ([4]float32{}) ||
			in.Clip[0] > rx || in.Clip[1] > ry ||
			in.Clip[0]+in.Clip[2] < rx+rw || in.Clip[1]+in.Clip[3] < ry+rh {
			return gradPush{}, gpu.Scissor{}, false, false
		}
	}

	op := in.Params[3]
	var n int
	var at [4]float32
	var cols [4][4]float32
	switch in.Params[2] {
	case float32(scene.PaintLinear):
		n = 2
		at[0], at[1] = 0, 1
		cols[0], cols[1] = in.Color, in.Color2
	case float32(scene.PaintLinearStops):
		first := int(in.Color2[0])
		n = int(in.Color2[1])
		if n < 2 || n > 4 || first < 0 || (first+n)*8 > len(d.b.Stops) {
			return gradPush{}, gpu.Scissor{}, false, false
		}
		for k := range n {
			s := d.b.Stops[(first+k)*8:]
			cols[k] = [4]float32{s[0], s[1], s[2], s[3]}
			at[k] = s[4]
		}
	default:
		return gradPush{}, gpu.Scissor{}, false, false
	}

	opaque = true
	for k := range n {
		c := cols[k]
		a := c[3] * op
		if a < 1 {
			opaque = false
		}
		push.c[k] = [4]float32{c[0] * a, c[1] * a, c[2] * a, a}
	}
	for k := 0; k < n-1; k++ {
		span := at[k+1] - at[k]
		if span <= 1e-6 {
			return gradPush{}, gpu.Scissor{}, false, false
		}
		push.v1[k] = at[k]
		push.v2[k] = 1.0 / span
	}

	dx := in.Grad[2] - in.Grad[0]
	dy := in.Grad[3] - in.Grad[1]
	lenSq := dx*dx + dy*dy
	if lenSq < 0.0001 {
		lenSq = 0.0001
	}
	invLenSq := 1.0 / lenSq
	push.v0 = [4]float32{in.Grad[0], in.Grad[1], dx * invLenSq, dy * invLenSq}
	rectSc = gpu.Scissor{Left: int32(rx), Top: int32(ry), Right: int32(rx + rw), Bottom: int32(ry + rh)}
	return push, rectSc, opaque, true
}

// fullOpaqueLinearGrad reports whether batch 0 is an unclipped opaque linear
// gradient covering the entire frame, allowing loadOpDontCare.
func (r *Renderer) fullOpaqueLinearGrad(s *scene.Scene, d *drawState) bool {
	if len(d.b.Batches) == 0 {
		return false
	}
	sc := frameScissor(d.b.Batches[0].Scissor, s)
	if sc.Left > 0 || sc.Top > 0 || sc.Right < int32(s.Width) || sc.Bottom < int32(s.Height) {
		return false
	}
	_, rectSc, opaque, ok := r.fastLinearGrad(d, 0)
	if !ok || !opaque {
		return false
	}
	return rectSc.Left <= 0 && rectSc.Top <= 0 && rectSc.Right >= int32(s.Width) && rectSc.Bottom >= int32(s.Height)
}

// drawFastLinearGrad records a fast push-constant linear gradient draw and
// restores the main pipeline layout's push constants and descriptor set 0.
func (r *Renderer) drawFastLinearGrad(d *drawState, st *passState, sc gpu.Scissor, areas []gpu.Scissor, push *gradPush, opaque bool) error {
	if sc.Empty() || !meets(sc, areas) {
		return nil
	}
	opaquePipe, blendPipe, err := r.d.gradPipes()
	if err != nil {
		return err
	}
	pipe := blendPipe
	if opaque {
		pipe = opaquePipe
	}
	vk := &r.d.vk
	call(vk.cmdBindPipeline, r.cb, pipelineBindGraphics, pipe)
	call(vk.cmdPushConstants, r.cb, r.d.gradLayout, shaderStageFragment, 0, uintptr(unsafe.Sizeof(*push)), uintptr(unsafe.Pointer(push)))
	for _, a := range areas {
		in := sc.Intersect(a)
		if in.Empty() {
			continue
		}
		if in != st.scissor {
			st.scissor = in
			r.setScissor(in)
		}
		call(vk.cmdDraw, r.cb, 4, 1, 0, 0)
	}
	// gradLayout has a different push-constant range than d.layout, which
	// disturbs d.layout's push constants and descriptor sets: restore globals
	// and set 0 immediately and clear st so subsequent batches rebind cleanly.
	call(vk.cmdPushConstants, r.cb, r.d.layout, shaderStageVertex|shaderStageFragment, 0, 16, uintptr(unsafe.Pointer(&r.scratch.globals)))
	r.scratch.sets[0] = d.set
	call(vk.cmdBindDescriptorSets, r.cb, pipelineBindGraphics, r.d.layout, 0, 1, uintptr(unsafe.Pointer(&r.scratch.sets[0])), 0, 0)
	st.pipe, st.set, st.shader = 0, 0, 0
	return nil
}
