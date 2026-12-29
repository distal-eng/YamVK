/*
 * MVKCmdDraw.h
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
#pragma once

#include "MVKCommand.h"
#include "MVKMTLResourceBindings.h"
#include "MVKSmallVector.h"

#import <Metal/Metal.h>


#pragma mark -
#pragma mark MVKCmdBindVertexBuffers

/**
 * Vulkan command to bind buffers containing vertex content.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdBindVertexBuffers : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t firstBinding,
						uint32_t bindingCount,
						const VkBuffer* pBuffers,
						const VkDeviceSize* pOffsets,
						const VkDeviceSize* pSizes,
						const VkDeviceSize* pStrides);

    void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	uint32_t _firstBinding;
	uint32_t _sparseAliasedMask = 0;
    MVKSmallVector<MVKVertexMTLBufferBinding, N> _bindings;
};

// Concrete template class implementations.
typedef MVKCmdBindVertexBuffers<1> MVKCmdBindVertexBuffers1;
typedef MVKCmdBindVertexBuffers<2> MVKCmdBindVertexBuffers2;
typedef MVKCmdBindVertexBuffers<8> MVKCmdBindVertexBuffersMulti;


#pragma mark -
#pragma mark MVKCmdBindIndexBuffer

class MVKCmdBindIndexBuffer : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						VkIndexType indexType);

	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						VkDeviceSize size,
						VkIndexType indexType);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindBindIndexBuffer; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override {
		return (_binding.vkIndexType != VK_INDEX_TYPE_UINT8) ? MVKCoalesceGapRole::Safe : MVKCoalesceGapRole::Stop;
	}
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;
	VkIndexType getVkIndexType() const { return _binding.vkIndexType; }

	/**
	 * The recorded binding (read by encode-time look-ahead scans). ⚠ mtlBuffer is nil for a
	 * null VkBuffer until encode() substitutes a per-encode placeholder — a scan seeing nil
	 * cannot predict what the draw will bind and must treat the binding as unknown.
	 */
	const MVKIndexMTLBufferBinding& getBinding() const { return _binding; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    MVKIndexMTLBufferBinding _binding;
	bool _isSparseAliased = false;
};


#pragma mark -
#pragma mark MVKIndirectCountDrawParams

/**
 * The app-side arguments of a vkCmdDraw[Indexed]IndirectCount, as the count-draw prep hoist
 * (MVKCmdDraw.mm mvkPlanIndirectCountPrep) reads them off the recorded command during its
 * look-ahead over a render pass. Everything the clamp / ICB-build kernels consume that does
 * NOT depend on encoder state.
 */
struct MVKIndirectCountDrawParams {
	id<MTLBuffer> appIndirectBuffer;
	VkDeviceSize appIndirectBufferOffset;
	uint32_t appIndirectStride;
	id<MTLBuffer> countBuffer;
	VkDeviceSize countBufferOffset;
	uint32_t maxDrawCount;
};


#pragma mark -
#pragma mark MVKCmdDraw

class MVKCmdDraw : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t vertexCount,
						uint32_t instanceCount,
						uint32_t firstVertex,
						uint32_t firstInstance);

    void encode(MVKCommandEncoder* cmdEncoder) override;
	void encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder);
	bool encodesMetalRenderDraw() const override { return _vertexCount > 0 && _instanceCount > 0; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdDraw; }
	void getDrawParams(uint32_t& vertexCount, uint32_t& instanceCount, uint32_t& firstVertex, uint32_t& firstInstance) const {
		vertexCount = _vertexCount;
		instanceCount = _instanceCount;
		firstVertex = _firstVertex;
		firstInstance = _firstInstance;
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	uint32_t _firstVertex;
	uint32_t _vertexCount;
	uint32_t _firstInstance;
	uint32_t _instanceCount;
};


#pragma mark -
#pragma mark MVKCmdDrawIndexed

class MVKCmdDrawIndexed : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t indexCount,
						uint32_t instanceCount,
						uint32_t firstIndex,
						int32_t vertexOffset,
						uint32_t firstInstance);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool encodesMetalRenderDraw() const override { return _indexCount > 0 && _instanceCount > 0; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdDrawIndexed; }
	void getDrawIndexedParams(uint32_t& indexCount, uint32_t& instanceCount, uint32_t& firstIndex, int32_t& vertexOffset, uint32_t& firstInstance) const {
		indexCount = _indexCount;
		instanceCount = _instanceCount;
		firstIndex = _firstIndex;
		vertexOffset = _vertexOffset;
		firstInstance = _firstInstance;
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder);

	uint32_t _firstIndex;
	uint32_t _indexCount;
	int32_t	_vertexOffset;
	uint32_t _firstInstance;
	uint32_t _instanceCount;
};


#pragma mark -
#pragma mark MVKCmdDrawIndirect

class MVKCmdDrawIndirect : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						uint32_t count,
						uint32_t stride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindDrawIndirect; }
	bool encodesMetalRenderDraw() const override { return _drawCount > 0; }

	/** The recorded app arguments (read by the draw-prep hoist's look-ahead). */
	MVKIndirectCountDrawParams getIndirectParams() const {
		return { _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
				 nil, 0, _drawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder);
	void encodeLoop(MVKCommandEncoder* cmdEncoder);

	id<MTLBuffer> _mtlIndirectBuffer;
	VkDeviceSize _mtlIndirectBufferOffset;
	uint32_t _mtlIndirectBufferStride;
	id<MTLBuffer> _appIndirectBuffer;
	VkDeviceSize _appIndirectBufferOffset;
	// Absolute MTLBuffer offset one past the end of the APP's VkBuffer range. A VkBuffer is routinely
	// a suballocation of a much larger heap MTLBuffer, so [buff length] is not the app's range and is
	// far too permissive a bound for the encode-time firstInstance read. 0 == not known.
	VkDeviceSize _appIndirectBufferEnd = 0;
	uint32_t _appIndirectStride;
	uint32_t _drawCount;
	uint32_t _directCmdFirstInstance = 0;
	// Transform feedback: set (unconditionally, per encode) by MVKCmdDrawIndirectByteCount when it has
	// already encoded the draw's xfb capture — the base encode then skips the vertex (capture)
	// stage and its indirect-xfb structured reject. Plain MVKCmdDrawIndirect never sets it.
	bool _xfbCaptureEncoded = false;
	bool _hasSparseAliasedBuffer = false;
};


#pragma mark -
#pragma mark MVKCmdDrawIndexedIndirect

class MVKCmdDrawIndexedIndirect : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						uint32_t count,
						uint32_t stride);

	VkResult setContent(MVKCommandBuffer* cmdBuff,
						id<MTLBuffer> indirectMTLBuff,
						VkDeviceSize indirectMTLBuffOffset,
						uint32_t drawCount,
						uint32_t stride,
						uint32_t directCmdFirstInstance);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindDrawIndexedIndirect; }
	bool encodesMetalRenderDraw() const override { return _drawCount > 0; }
	void encode(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibbOrig);

	/** The recorded app arguments (read by the draw-prep hoist's look-ahead). */
	MVKIndirectCountDrawParams getIndirectParams() const {
		return { _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
				 nil, 0, _drawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void encodeLoop(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibbOrig);
	// Emulated geometry shader: vkCmdDrawIndexedIndirect through the emulated geometry-shader chain (non-restart);
	// the restart variant adds a GPU copy+sanitize + segmented scan (gatherMode is MVKGSGatherMode).
	void encodeGeometry(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibb);
	void encodeGeometryRestart(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibb, uint32_t gatherMode);

	id<MTLBuffer> _mtlIndirectBuffer;
	VkDeviceSize _mtlIndirectBufferOffset;
	uint32_t _mtlIndirectBufferStride;
	id<MTLBuffer> _appIndirectBuffer;
	VkDeviceSize _appIndirectBufferOffset;
	// See MVKCmdDrawIndirect::_appIndirectBufferEnd. 0 == not known.
	VkDeviceSize _appIndirectBufferEnd = 0;
	uint32_t _appIndirectStride;
	uint32_t _drawCount;
	uint32_t _directCmdFirstInstance = 0;
	bool _hasSparseAliasedBuffer = false;
};


#pragma mark -
#pragma mark MVKCmdDrawIndirectByteCount

/**
 * Vulkan command for vkCmdDrawIndirectByteCountEXT (D3D DrawAuto — VK_EXT_transform_feedback).
 * A compute prepass turns the captured byte count held in a counter buffer (put
 * there by a prior vkCmdEndTransformFeedbackEXT store-back) into a draw-primitives indirect-args
 * block, then the base MVKCmdDrawIndirect draws it as a single indirect draw.
 */
class MVKCmdDrawIndirectByteCount : public MVKCmdDrawIndirect {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t instanceCount,
						uint32_t firstInstance,
						VkBuffer counterBuffer,
						VkDeviceSize counterBufferOffset,
						uint32_t counterOffset,
						uint32_t vertexStride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	// Allocates a compute conversion prepass and restarts the render pass before encoding via MVKCmdDrawIndirect,
	// so lookahead scans must treat it as an opaque pass-restarting command rather than a plain indirect draw.
	MVKCommandKind getKind() const override { return kMVKCommandKindRenderPassDisqualifying; }
	bool mayRestartMetalRenderPass() const override { return true; }
	bool encodesMetalRenderDraw() const override { return _vertexStride > 0; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _counterMTLBuffer;
	VkDeviceSize _counterMTLBufferOffset;
	uint32_t _counterOffset;
	uint32_t _vertexStride;
	uint32_t _instanceCount;
	uint32_t _firstInstance;
};


#pragma mark -
#pragma mark MVKCmdDrawIndirectCount

/**
 * Vulkan command for vkCmdDrawIndirectCount (Vulkan 1.2 / KHR_draw_indirect_count).
 * The draw count is GPU-side, so a compute prepass (the shared cmdClampIndirectDrawCount kernel)
 * compacts the app indirect buffer against min(*countBuffer, maxDrawCount) into a temp buffer of
 * maxDrawCount tightly-packed 16 B blocks (tail zeroed = no-op draws); the base MVKCmdDrawIndirect
 * then draws it as a maxDrawCount-wide multi-draw. Composes with the GS/tess/xfb/multiview chains.
 */
class MVKCmdDrawIndirectCount : public MVKCmdDrawIndirect {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						VkBuffer countBuffer,
						VkDeviceSize countBufferOffset,
						uint32_t maxDrawCount,
						uint32_t stride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindDrawIndirectCount; }
	bool encodesMetalRenderDraw() const override { return _maxDrawCount > 0; }

	/** The recorded app arguments (read by the count-draw prep hoist's look-ahead). */
	MVKIndirectCountDrawParams getIndirectCountParams() const {
		return { _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
				 _countMTLBuffer, _countMTLBufferOffset, _maxDrawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _countMTLBuffer;
	VkDeviceSize _countMTLBufferOffset;
	uint32_t _maxDrawCount;
};


#pragma mark -
#pragma mark MVKCmdDrawIndexedIndirectCount

/**
 * Vulkan command for vkCmdDrawIndexedIndirectCount (Vulkan 1.2 / KHR_draw_indirect_count). As MVKCmdDrawIndirectCount, but the clamp kernel packs 20 B blocks and the base
 * MVKCmdDrawIndexedIndirect draws them (picking up the currently-bound index buffer).
 */
class MVKCmdDrawIndexedIndirectCount : public MVKCmdDrawIndexedIndirect {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						VkBuffer countBuffer,
						VkDeviceSize countBufferOffset,
						uint32_t maxDrawCount,
						uint32_t stride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindDrawIndexedIndirectCount; }
	bool encodesMetalRenderDraw() const override { return _maxDrawCount > 0; }

	/** The recorded app arguments (read by the count-draw prep hoist's look-ahead). */
	MVKIndirectCountDrawParams getIndirectCountParams() const {
		return { _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
				 _countMTLBuffer, _countMTLBufferOffset, _maxDrawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _countMTLBuffer;
	VkDeviceSize _countMTLBufferOffset;
	uint32_t _maxDrawCount;
};


#pragma mark -
#pragma mark MVKCmdDrawMeshTasks

/**
 * Vulkan command for vkCmdDrawMeshTasksEXT (VK_EXT_mesh_shader, Mesh shader). Dispatches a mesh
 * pipeline as one drawMeshThreadgroups on the open render encoder: the (x,y,z) group count is the
 * Metal object grid when a task stage exists, else the mesh grid directly.
 */
class MVKCmdDrawMeshTasks : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t groupCountX,
						uint32_t groupCountY,
						uint32_t groupCountZ);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool encodesMetalRenderDraw() const override { return _groupCountX > 0 && _groupCountY > 0 && _groupCountZ > 0; }
	bool encodesMetalMeshDraw() const override { return encodesMetalRenderDraw(); }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	uint32_t _groupCountX;
	uint32_t _groupCountY;
	uint32_t _groupCountZ;
};


#pragma mark -
#pragma mark MVKCmdDrawMeshTasksIndirect

/**
 * Vulkan command for vkCmdDrawMeshTasksIndirectEXT (VK_EXT_mesh_shader, Mesh shader). Loops
 * drawMeshThreadgroupsWithIndirectBuffer at 12 B stride (the VkDrawMeshTasksIndirectCommandEXT
 * layout is bit-identical to MTLDispatchThreadgroupsIndirectArguments).
 */
class MVKCmdDrawMeshTasksIndirect : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						uint32_t drawCount,
						uint32_t stride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindDrawMeshTasksIndirectCount; }
	bool mayRestartMetalRenderPass() const override { return true; }
	bool encodesMetalRenderDraw() const override { return _drawCount > 0; }
	bool encodesMetalMeshDraw() const override { return encodesMetalRenderDraw(); }
	virtual bool hasIndirectCountBuffer() const { return false; }
	virtual MVKIndirectCountDrawParams getIndirectCountParams() const {
		return { _mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
				 nil, 0, _drawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _mtlIndirectBuffer;
	VkDeviceSize _mtlIndirectBufferOffset;
	uint32_t _mtlIndirectBufferStride;
	uint32_t _drawCount;
	bool _hasSparseAliasedBuffer = false;
};


#pragma mark -
#pragma mark MVKCmdDrawMeshTasksIndirectCount

/**
 * Vulkan command for vkCmdDrawMeshTasksIndirectCountEXT (VK_EXT_mesh_shader, Mesh shader). A shared
 * clamp kernel (cmdClampIndirectDrawCount) compacts min(count,maxDrawCount) 12 B arg blocks, then
 * the multi-draw loop dispatches them. Requires the drawIndirectCount feature.
 */
class MVKCmdDrawMeshTasksIndirectCount : public MVKCmdDrawMeshTasksIndirect {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkBuffer buffer,
						VkDeviceSize offset,
						VkBuffer countBuffer,
						VkDeviceSize countBufferOffset,
						uint32_t maxDrawCount,
						uint32_t stride);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool encodesMetalRenderDraw() const override { return _maxDrawCount > 0; }
	bool encodesMetalMeshDraw() const override { return encodesMetalRenderDraw(); }
	bool hasIndirectCountBuffer() const override { return true; }
	MVKIndirectCountDrawParams getIndirectCountParams() const override {
		return { _mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
				 _mtlCountBuffer, _mtlCountBufferOffset, _maxDrawCount };
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _mtlCountBuffer;
	VkDeviceSize _mtlCountBufferOffset;
	uint32_t _maxDrawCount;
};


#pragma mark -
#pragma mark MVKCmdBindTransformFeedbackBuffers

/** Vulkan command to bind transform-feedback capture buffers (VK_EXT_transform_feedback, Transform feedback). */
class MVKCmdBindTransformFeedbackBuffers : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t firstBinding,
						uint32_t bindingCount,
						const VkBuffer* pBuffers,
						const VkDeviceSize* pOffsets,
						const VkDeviceSize* pSizes);

	void encode(MVKCommandEncoder* cmdEncoder) override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKXfbMTLBufferBinding _bindings[kMVKMaxTransformFeedbackBuffers];
	uint32_t _firstBinding;
	uint32_t _bindingCount;
	uint8_t _sparseAliasedMask = 0;
};


#pragma mark -
#pragma mark MVKCmdBeginTransformFeedback

/**
 * Abstract Vulkan command holding the counter-buffer set shared by the
 * begin/end transform-feedback commands (VK_EXT_transform_feedback, Transform feedback).
 */
class MVKCmdTransformFeedbackCounters : public MVKCommand {

protected:
	VkResult setCounterContent(MVKCommandBuffer* cmdBuff,
							   const char* cmdName,
							   uint32_t firstCounterBuffer,
							   uint32_t counterBufferCount,
							   const VkBuffer* pCounterBuffers,
							   const VkDeviceSize* pCounterBufferOffsets);

	MVKXfbCounterMTLBufferBinding _counters[kMVKMaxTransformFeedbackBuffers];
	uint32_t _firstCounterBuffer;
	uint32_t _counterBufferCount;
	bool _hasSparseAliasedCounter = false;
};

/** Vulkan command to begin transform feedback (VK_EXT_transform_feedback, Transform feedback). */
class MVKCmdBeginTransformFeedback : public MVKCmdTransformFeedbackCounters {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t firstCounterBuffer,
						uint32_t counterBufferCount,
						const VkBuffer* pCounterBuffers,
						const VkDeviceSize* pCounterBufferOffsets);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
};


#pragma mark -
#pragma mark MVKCmdEndTransformFeedback

/** Vulkan command to end transform feedback (VK_EXT_transform_feedback, Transform feedback). */
class MVKCmdEndTransformFeedback : public MVKCmdTransformFeedbackCounters {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t firstCounterBuffer,
						uint32_t counterBufferCount,
						const VkBuffer* pCounterBuffers,
						const VkDeviceSize* pCounterBufferOffsets);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindTransformFeedbackRestart; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
};


#pragma mark -
#pragma mark Indirect-count draw prep hoist

/**
 * Called by MVKCommandEncoder::setSubpass, after the subpass dependency barriers and BEFORE the
 * Metal render pass opens: looks ahead over the recorded commands of the subpass that starts at
 * passCmd (vkCmdBeginRendering / vkCmdBeginRenderPass / vkCmdNextSubpass), predicts for every
 * vkCmdDraw[Indexed]IndirectCount the encoder state its GPU-side prep depends on, and encodes all
 * of that prep now — ONE compute encoder (clamp / ICB-build dispatches; the ICB builds reset
 * their pooled slots in-kernel, so there is no blit encoder) — so the draws
 * execute in-pass without a store + render-pass restart each. Each draw verifies the prediction against the live encoder state at its own
 * position (MVKCommandEncoder::takeHoistedCountDraw) and takes the per-draw path on a mismatch.
 * No-op for secondary-buffer contents, multiview passes, immediate-prefill encoding (the chain
 * does not exist yet), MVK_DISABLE_INDIRECT_COUNT_HOIST=1, and while MVK_ARG_OBS_FILE is armed
 * (that instrument's late re-read is defined relative to the draw position).
 */
/**
 * Shared pre-pass compute encoder session passed across subpass-entry planners
 * (mvkPlanIndirectCountPrep and future hoisted GS prep) in MVKCommandEncoder::setSubpass(),
 * finalized unconditionally by a single post-planner block before beginMetalRenderPass().
 */
struct MVKPrePassComputeSession {
	id<MTLComputeCommandEncoder> enc = nil;
	bool isConcurrent = false;
	bool hasHoistedGS = false;
};

class MVKCmdBeginRenderingBase;

/** Returns whether indirect-count draw prep hoisting is enabled (not disabled by env or arg-obs). */
bool mvkIsIndirectCountHoistAvailable();

/**
 * Pure Pass-1 feasibility & hoisted-ICB-budget dry-run over a candidate coalesced dynamic
 * rendering chain passes[0..passCount-1] BEFORE mergedInfo / MVKRenderPass construction.
 * Allocates zero GPU/ICB/temp resources and has zero getSubpass() dependency.
 * Returns the trimmed pass count in [1, passCount]: if pass passes[m] (m in [1, passCount-1])
 * has an unhoistable indirect-count/ICB draw or exceeds maxHoistedDraws, truncates to passes[0..m-1]
 * (returning m); if passes[0] itself cannot hoist or exceeds budget, returns 1.
 */
uint32_t mvkTrimCoalescedChainForIndirectCountPrep(MVKCommandEncoder* cmdEncoder,
												   const MVKCmdBeginRenderingBase* const* passes,
												   uint32_t passCount,
												   uint32_t maxHoistedDraws);

void mvkPlanIndirectCountPrep(MVKCommandEncoder* cmdEncoder, MVKCommand* passCmd,
							  VkSubpassContents contents, MVKPrePassComputeSession& prePass);

/**
 * Called by MVKCommandEncoder::setSubpass right after mvkPlanIndirectCountPrep
 * (sharing the same MVKPrePassComputeSession and single unconditional finalize block): looks ahead over
 * the recorded subpass commands, batches eligible direct GS Feeder VS + Gather dispatches into Phase 0/1/2
 * before beginMetalRenderPass(), and publishes verified MVKHoistedGSDraw slices so multi-draw GS subpasses
 * execute in a single Metal render encoder without mid-pass TBDR restarts.
 */
void mvkPlanSubpassGSPrep(MVKCommandEncoder* cmdEncoder, MVKCommand* subpassCmd,
						  VkSubpassContents contents, MVKPrePassComputeSession& prePass);
