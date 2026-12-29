/*
 * MVKCmdPipeline.h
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
#include "MVKSync.h"
#include "MVKSmallVector.h"

class MVKCommandBuffer;
class MVKPipeline;
class MVKPipelineLayout;
class MVKDescriptorSet;
class MVKDescriptorUpdateTemplate;
class MVKCmdBeginRenderingBase;


#pragma mark -
#pragma mark MVKCmdExecuteCommands

/**
 * Vulkan command to execute secondary command buffers.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdExecuteCommands : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t commandBuffersCount,
						const VkCommandBuffer* pCommandBuffers);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindExecuteCommands; }
	MVKArrayRef<const MVKCommandBuffer*const> getSecondaryCommandBuffers() const override {
		return MVKArrayRef<const MVKCommandBuffer*const>(_secondaryCommandBuffers.data(), _secondaryCommandBuffers.size());
	}

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKSmallVector<MVKCommandBuffer*, N> _secondaryCommandBuffers;
};

// Concrete template class implementations.
typedef MVKCmdExecuteCommands<1> MVKCmdExecuteCommands1;
typedef MVKCmdExecuteCommands<16> MVKCmdExecuteCommandsMulti;


#pragma mark -
#pragma mark MVKCmdPipelineBarrierBase

/**
 * Abstract base class of MVKCmdPipelineBarrier.
 * Exposes read-only barrier accessors independent of inline vector capacity.
 */
class MVKCmdPipelineBarrierBase : public MVKCommand {

public:
	virtual MVKArrayRef<const MVKPipelineBarrier> getBarriers() const = 0;
	VkDependencyFlags getDependencyFlags() const { return _dependencyFlags; }
	bool hasBarrierLayoutChange(size_t idx) const { return barrierHasLayoutChange(idx); }
	bool hasOnlyZeroSourceBarriers() const;
	bool canAbsorbZeroSourceGapBarrier(const MVKCommandEncoder* cmdEncoder, const MVKCmdBeginRenderingBase* p1) const;

	MVKCommandKind getKind() const override { return kMVKCommandKindSyncInsidePass; }
	bool isPipelineBarrier() const override { return true; }
	bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Barrier; }

protected:
	bool barrierHasLayoutChange(size_t idx) const {
		return (idx < 64u) ? ((_imageLayoutChangeMask & (1ull << idx)) != 0u) : _overflowImageLayoutChange;
	}

	VkDependencyFlags _dependencyFlags = 0;
	uint64_t _imageLayoutChangeMask = 0;
	bool _overflowImageLayoutChange = false;
};


#pragma mark -
#pragma mark MVKCmdPipelineBarrier

/**
 * Vulkan command to add a pipeline barrier.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdPipelineBarrier : public MVKCmdPipelineBarrierBase {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						const VkDependencyInfo* pDependencyInfo);

	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineStageFlags srcStageMask,
						VkPipelineStageFlags dstStageMask,
						VkDependencyFlags dependencyFlags,
						uint32_t memoryBarrierCount,
						const VkMemoryBarrier* pMemoryBarriers,
						uint32_t bufferMemoryBarrierCount,
						const VkBufferMemoryBarrier* pBufferMemoryBarriers,
						uint32_t imageMemoryBarrierCount,
						const VkImageMemoryBarrier* pImageMemoryBarriers);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool provablyConsolidatesIntoOpenCompute(MVKCommandEncoder* cmdEncoder) override;
	MVKArrayRef<const MVKPipelineBarrier> getBarriers() const override { return _barriers.contents(); }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	bool coversTextures();

	MVKSmallVector<MVKPipelineBarrier, N> _barriers;
};

// Concrete template class implementations.
typedef MVKCmdPipelineBarrier<1> MVKCmdPipelineBarrier1;
typedef MVKCmdPipelineBarrier<4> MVKCmdPipelineBarrier4;
typedef MVKCmdPipelineBarrier<32> MVKCmdPipelineBarrierMulti;


#pragma mark -
#pragma mark MVKCmdBindPipeline

/** Abstract Vulkan command to bind a pipeline. */
class MVKCmdBindPipeline : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff, VkPipeline pipeline);

	virtual bool isTessellationPipeline() const { return false; };
	bool isTimestampPassSafeState() const override { return true; }

	/** The recorded pipeline (read by encode-time look-ahead scans). */
	MVKPipeline* getPipeline() const { return _pipeline; }

protected:
	MVKPipeline* _pipeline;

};


#pragma mark -
#pragma mark MVKCmdBindGraphicsPipeline

class MVKCmdBindGraphicsPipeline : public MVKCmdBindPipeline {

public:
	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindBindGraphicsPipeline; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::CheckRestart; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

	bool isTessellationPipeline() const override;
	bool isGeometryPipeline() const;
	bool isXfbPipeline() const;
	VkPrimitiveTopology getVkPrimitiveTopology() const;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

};


#pragma mark -
#pragma mark MVKCmdBindComputePipeline

class MVKCmdBindComputePipeline : public MVKCmdBindPipeline {

public:
	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

};


#pragma mark -
#pragma mark MVKCmdBindRayTracingPipeline

class MVKCmdBindRayTracingPipeline : public MVKCmdBindPipeline {

public:
	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

};


#pragma mark -
#pragma mark MVKCmdBindDescriptorSetsStatic

/**
 * Vulkan command to bind descriptor sets without dynamic offsets.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdBindDescriptorSetsStatic : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineBindPoint pipelineBindPoint,
						VkPipelineLayout layout,
						uint32_t firstSet,
						uint32_t setCount,
						const VkDescriptorSet* pDescriptorSets);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool isTimestampPassSafeState() const override { return true; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

	~MVKCmdBindDescriptorSetsStatic() override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void encode(MVKCommandEncoder* cmdEncoder, MVKArrayRef<uint32_t> dynamicOffsets);

	MVKSmallVector<MVKDescriptorSet*, N> _descriptorSets;
	MVKPipelineLayout* _pipelineLayout = nullptr;
	VkPipelineBindPoint _pipelineBindPoint;
	uint32_t _firstSet;
};

// Concrete template class implementations.
typedef MVKCmdBindDescriptorSetsStatic<1> MVKCmdBindDescriptorSetsStatic1;
typedef MVKCmdBindDescriptorSetsStatic<4> MVKCmdBindDescriptorSetsStatic4;
typedef MVKCmdBindDescriptorSetsStatic<8> MVKCmdBindDescriptorSetsStaticMulti;


#pragma mark -
#pragma mark MVKCmdBindDescriptorSetsDynamic

/**
 * Vulkan command to bind descriptor sets with dynamic offsets.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdBindDescriptorSetsDynamic : public MVKCmdBindDescriptorSetsStatic<N> {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineBindPoint pipelineBindPoint,
						VkPipelineLayout layout,
						uint32_t firstSet,
						uint32_t setCount,
						const VkDescriptorSet* pDescriptorSets,
						uint32_t dynamicOffsetCount,
						const uint32_t* pDynamicOffsets);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKSmallVector<uint32_t, N> _dynamicOffsets;
};

// Concrete template class implementations.
typedef MVKCmdBindDescriptorSetsDynamic<4> MVKCmdBindDescriptorSetsDynamic4;
typedef MVKCmdBindDescriptorSetsDynamic<8> MVKCmdBindDescriptorSetsDynamicMulti;


#pragma mark -
#pragma mark MVKCmdPushConstants

/**
 * Vulkan command to bind push constants.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdPushConstants : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineLayout layout,
						VkShaderStageFlags stageFlags,
						uint32_t offset,
						uint32_t size,
						const void* pValues);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool isTimestampPassSafeState() const override { return true; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKSmallVector<char, N> _pushConstants;
	VkShaderStageFlags _stageFlags;
	uint32_t _offset;
};

// Concrete template class implementations.
typedef MVKCmdPushConstants<64> MVKCmdPushConstants64;
typedef MVKCmdPushConstants<128> MVKCmdPushConstants128;
typedef MVKCmdPushConstants<512> MVKCmdPushConstantsMulti;


#pragma mark -
#pragma mark MVKCmdPushDescriptorSet

class MVKCmdPushDescriptorSet : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineBindPoint pipelineBindPoint,
						VkPipelineLayout layout,
						uint32_t set,
						uint32_t descriptorWriteCount,
						const VkWriteDescriptorSet* pDescriptorWrites);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool isTimestampPassSafeState() const override { return true; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

	~MVKCmdPushDescriptorSet() override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	void clearDescriptorWrites();

	MVKSmallVector<VkWriteDescriptorSet, 1> _descriptorWrites;
	MVKPipelineLayout* _pipelineLayout = nullptr;
	VkPipelineBindPoint _pipelineBindPoint;
	uint32_t _set;
};


#pragma mark -
#pragma mark MVKCmdPushDescriptorSetWithTemplate

class MVKCmdPushDescriptorSetWithTemplate : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkDescriptorUpdateTemplate descUpdateTemplate,
						VkPipelineLayout layout,
						uint32_t set,
						const void* pData);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	bool isTimestampPassSafeState() const override { return true; }
	MVKCoalesceGapRole getRenderPassCoalesceGapRole() const override { return MVKCoalesceGapRole::Safe; }
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdStateUpdate; }
	uint8_t applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk, MVKVulkanSharedCommandEncoderState& shared,
								 bool& outIbUnknown, bool& outPushDescMutated, bool& outXfbActive) const override;

	~MVKCmdPushDescriptorSetWithTemplate() override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKDescriptorUpdateTemplate* _descUpdateTemplate = nullptr;
	MVKPipelineLayout* _pipelineLayout = nullptr;
	void* _pData = nullptr;
	size_t _dataSize = 0;
	uint32_t _set = 0;
};


#pragma mark -
#pragma mark MVKCmdSetEvent

class MVKCmdSetEvent : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkEvent event,
						const VkDependencyInfo* pDependencyInfo);

	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkEvent event,
						VkPipelineStageFlags stageMask);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindSyncInsidePass; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKEvent* _mvkEvent;
};


#pragma mark -
#pragma mark MVKCmdResetEvent

class MVKCmdResetEvent : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkEvent event,
						VkPipelineStageFlags2 stageMask);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindSyncInsidePass; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKEvent* _mvkEvent;
};


#pragma mark -
#pragma mark MVKCmdWaitEvents

/** Vulkan command to wait for an event to be signaled. */
/**
 * Vulkan command to wait for an event to be signaled.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKCmdWaitEvents : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t eventCount,
						const VkEvent* pEvents,
						const VkDependencyInfo* pDependencyInfos);

	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t eventCount,
						const VkEvent* pEvents,
						VkPipelineStageFlags srcStageMask,
						VkPipelineStageFlags dstStageMask,
						uint32_t memoryBarrierCount,
						const VkMemoryBarrier* pMemoryBarriers,
						uint32_t bufferMemoryBarrierCount,
						const VkBufferMemoryBarrier* pBufferMemoryBarriers,
						uint32_t imageMemoryBarrierCount,
						const VkImageMemoryBarrier* pImageMemoryBarriers);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindSyncInsidePass; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;
	bool barrierHasLayoutChange(size_t idx) const {
		return (idx < 64u) ? ((_imageLayoutChangeMask & (1ull << idx)) != 0u) : _overflowImageLayoutChange;
	}

	MVKSmallVector<MVKEvent*, N> _mvkEvents;
	MVKSmallVector<MVKPipelineBarrier, 4> _barriers;
	VkPipelineStageFlags _srcStageMask = 0;
	VkPipelineStageFlags _dstStageMask = 0;
	uint64_t _imageLayoutChangeMask = 0;
	bool _overflowImageLayoutChange = false;

};

// Concrete template class implementations.
typedef MVKCmdWaitEvents<1> MVKCmdWaitEvents1;
typedef MVKCmdWaitEvents<8> MVKCmdWaitEventsMulti;


#pragma mark -
#pragma mark MVKCmdBindDescriptorBuffers

/** Vulkan command to bind descriptor buffers (VK_EXT_descriptor_buffer). */
class MVKCmdBindDescriptorBuffers : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t bufferCount,
						const VkDescriptorBufferBindingInfoEXT* pBindingInfos);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdDescriptorBufferUpdate; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKSmallVector<VkDescriptorBufferBindingInfoEXT, 4> _bindingInfos;
};


#pragma mark -
#pragma mark MVKCmdSetDescriptorBufferOffsets

/** Vulkan command to set descriptor buffer offsets (VK_EXT_descriptor_buffer). */
class MVKCmdSetDescriptorBufferOffsets : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineBindPoint pipelineBindPoint,
						VkPipelineLayout layout,
						uint32_t firstSet,
						uint32_t setCount,
						const uint32_t* pBufferIndices,
						const VkDeviceSize* pOffsets);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdDescriptorBufferUpdate; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKSmallVector<uint32_t, kMVKMaxDescriptorSetCount> _bufferIndices;
	MVKSmallVector<VkDeviceSize, kMVKMaxDescriptorSetCount> _offsets;
	VkPipelineBindPoint _pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	uint32_t _firstSet = 0;
};


#pragma mark -
#pragma mark MVKCmdBindDescriptorBufferEmbeddedSamplers

/** Vulkan command to bind embedded immutable samplers (VK_EXT_descriptor_buffer). */
class MVKCmdBindDescriptorBufferEmbeddedSamplers : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						VkPipelineBindPoint pipelineBindPoint,
						VkPipelineLayout layout,
						uint32_t set);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKGSHoistCmdOp getGSHoistCmdOp() const override { return kMVKGSHoistCmdDescriptorBufferUpdate; }

	~MVKCmdBindDescriptorBufferEmbeddedSamplers() override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKEmbeddedSamplerSlice* _slice = nullptr;
	VkPipelineBindPoint _pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	uint32_t _set = 0;
};
