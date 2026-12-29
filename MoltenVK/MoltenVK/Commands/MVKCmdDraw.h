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
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override {
		return (_binding.vkIndexType != VK_INDEX_TYPE_UINT8) ? MVKCoalesceGapRole::Safe : MVKCoalesceGapRole::Stop;
	}
	VkIndexType getVkIndexType() const { return _binding.vkIndexType; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    MVKIndexMTLBufferBinding _binding;
	bool _isSparseAliased = false;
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

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder);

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

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _mtlIndirectBuffer;
	VkDeviceSize _mtlIndirectBufferOffset;
	uint32_t _mtlIndirectBufferStride;
	id<MTLBuffer> _appIndirectBuffer;
	VkDeviceSize _appIndirectBufferOffset;
	// See MVKCmdDrawIndirect::_appIndirectBufferEnd. 0 == not known.
	VkDeviceSize _appIndirectBufferEnd = 0;
	uint32_t _appIndirectStride;
	uint32_t _drawCount;
	uint32_t _directCmdFirstInstance;
	bool _hasSparseAliasedBuffer = false;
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
