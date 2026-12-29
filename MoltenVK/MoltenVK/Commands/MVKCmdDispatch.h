/*
 * MVKCmdDispatch.h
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

#import <Metal/Metal.h>


#pragma mark -
#pragma mark MVKCmdDispatch

class MVKCmdDispatch : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						uint32_t baseGroupX, uint32_t baseGroupY, uint32_t baseGroupZ,
						uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ);

    void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindComputeWork; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	uint32_t _baseGroupX;
	uint32_t _baseGroupY;
	uint32_t _baseGroupZ;
	uint32_t _groupCountX;
	uint32_t _groupCountY;
	uint32_t _groupCountZ;
};


#pragma mark -
#pragma mark MVKCmdDispatchIndirect

class MVKCmdDispatchIndirect : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff, VkBuffer buffer, VkDeviceSize offset);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindComputeWork; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	id<MTLBuffer> _mtlIndirectBuffer;
	VkDeviceSize _mtlIndirectBufferOffset;
	bool _hasSparseAliasedBuffer = false;
};


#pragma mark -
#pragma mark MVKCmdTraceRays

/**
 * Vulkan command to dispatch a ray tracing pipeline (vkCmdTraceRaysKHR).
 * Executes as a Metal compute dispatch of the pipeline's scheduler kernel
 */
class MVKCmdTraceRays : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
						uint32_t width, uint32_t height, uint32_t depth);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindComputeWork; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	/**
	 * Encodes the scheduler dispatch. For direct traces launchSizeAddress is zero and
	 * _width/_height/_depth are dispatched; for indirect traces it is the device address
	 * of the VkTraceRaysIndirectCommandKHR, converted on-GPU to threadgroup counts.
	 * For vkCmdTraceRaysIndirect2KHR, indirectCommand2Address is the device address of
	 * the VkTraceRaysIndirectCommand2KHR; the scheduler reads all four SBT regions from
	 * it, and launchSizeAddress points at its width/height/depth tail.
	 */
	void encodeLaunch(MVKCommandEncoder* cmdEncoder, uint64_t launchSizeAddress, uint64_t indirectCommand2Address = 0);

	VkStridedDeviceAddressRegionKHR _raygenSBT;
	VkStridedDeviceAddressRegionKHR _missSBT;
	VkStridedDeviceAddressRegionKHR _hitSBT;
	VkStridedDeviceAddressRegionKHR _callableSBT;
	uint32_t _width;
	uint32_t _height;
	uint32_t _depth;
};


#pragma mark -
#pragma mark MVKCmdTraceRaysIndirect

/**
 * Vulkan command to dispatch a ray tracing pipeline with GPU-side launch dimensions
 * (vkCmdTraceRaysIndirectKHR). A small conversion dispatch turns the
 * VkTraceRaysIndirectCommandKHR thread counts into Metal threadgroup counts, then the
 * scheduler kernel is dispatched indirectly and reads the launch size via device address.
 */
class MVKCmdTraceRaysIndirect : public MVKCmdTraceRays {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff,
						const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
						const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
						VkDeviceAddress indirectDeviceAddress);

	void encode(MVKCommandEncoder* cmdEncoder) override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	VkDeviceAddress _indirectDeviceAddress;
};


#pragma mark -
#pragma mark MVKCmdTraceRaysIndirect2

/**
 * Vulkan command to dispatch a ray tracing pipeline with the launch dimensions AND all
 * four SBT regions read on-GPU from a VkTraceRaysIndirectCommand2KHR
 * (vkCmdTraceRaysIndirect2KHR, VK_KHR_ray_tracing_maintenance1).
 */
class MVKCmdTraceRaysIndirect2 : public MVKCmdTraceRays {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff, VkDeviceAddress indirectDeviceAddress);

	void encode(MVKCommandEncoder* cmdEncoder) override;

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	VkDeviceAddress _indirectDeviceAddress;
};

/**
 * Returns true when MVK_RTPIPE_TEST_TG_SHAPE was armed at process start, so RT scheduler PSO
 * creation leaves maxTotalThreadsPerThreadgroup uncapped (allowing shapes such as 32x32).
 */
bool mvkRTPipeTestTgShapeArmed();

