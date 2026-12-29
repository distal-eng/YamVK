/*
 * MVKCmdDispatch.mm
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
#include "MVKCmdDispatch.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKAccelerationStructure.h"
#include "MVKBuffer.h"
#include "MVKDescriptorSet.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "mvk_datatypes.hpp"


#pragma mark -
#pragma mark MVKCmdDispatch

VkResult MVKCmdDispatch::setContent(MVKCommandBuffer* cmdBuff,
									uint32_t baseGroupX, uint32_t baseGroupY, uint32_t baseGroupZ,
									uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
	_baseGroupX = baseGroupX;
	_baseGroupY = baseGroupY;
	_baseGroupZ = baseGroupZ;

	_groupCountX = groupCountX;
	_groupCountY = groupCountY;
	_groupCountZ = groupCountZ;

	return VK_SUCCESS;
}

void MVKCmdDispatch::encode(MVKCommandEncoder* cmdEncoder) {
	MTLRegion mtlThreadgroupCount = MTLRegionMake3D(_baseGroupX, _baseGroupY, _baseGroupZ, _groupCountX, _groupCountY, _groupCountZ);
	cmdEncoder->finalizeDispatchState();	// Ensure all updated state has been submitted to Metal
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
	auto* pipeline = cmdEncoder->getComputePipeline();
	if (pipeline->allowsDispatchBase()) {
		// We'll use the stage-input region to pass the base along to the shader.
		// Hopefully Metal won't complain that we didn't set up a stage-input descriptor.
		[mtlEncoder setStageInRegion: mtlThreadgroupCount];
	}
	[mtlEncoder dispatchThreadgroups: mtlThreadgroupCount.size
			   threadsPerThreadgroup: pipeline->getThreadgroupSize()];
	// Long-command-buffer attribution: name the kernel and its launch size (X.d). No-op unless armed.
	cmdEncoder->journalDispatch(pipeline->getShaderHash(), mtlThreadgroupCount.size, pipeline->getThreadgroupSize(), false);
	// Producer attribution: sample every watched indirect-draw count word right after this
	// dispatch, tagged with the shader that just ran. See MVKCommandEncoder::observeProducerDispatch.
	cmdEncoder->observeProducerDispatch(mtlEncoder, pipeline->getShaderHash());
}


#pragma mark -
#pragma mark MVKCmdDispatchIndirect

VkResult MVKCmdDispatchIndirect::setContent(MVKCommandBuffer* cmdBuff, VkBuffer buffer, VkDeviceSize offset) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased());
	_mtlIndirectBuffer = mvkBuffer->getMTLBuffer();
	_mtlIndirectBufferOffset = mvkBuffer->getMTLBufferOffset() + offset;

	return VK_SUCCESS;
}

void MVKCmdDispatchIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }
    cmdEncoder->finalizeDispatchState();	// Ensure all updated state has been submitted to Metal
    id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
    [mtlEncoder dispatchThreadgroupsWithIndirectBuffer: _mtlIndirectBuffer
								 indirectBufferOffset: _mtlIndirectBufferOffset
								threadsPerThreadgroup: cmdEncoder->getComputePipeline()->getThreadgroupSize()];
	// The launch size of an indirect dispatch lives in GPU memory: say so rather than print a guess.
	cmdEncoder->journalDispatch(cmdEncoder->getComputePipeline()->getShaderHash(), MTLSizeMake(0, 0, 0),
								cmdEncoder->getComputePipeline()->getThreadgroupSize(), true);
	cmdEncoder->observeProducerDispatch(mtlEncoder, cmdEncoder->getComputePipeline()->getShaderHash());
}

static constexpr VkShaderStageFlags kMVKAllRTShaderStages =
	VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
	VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
	VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
