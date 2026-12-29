/*
 * mvk_datatypes.hpp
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
#ifndef __mvkDataTypes_hpp_
#define __mvkDataTypes_hpp_ 1


#include "mvk_datatypes.h"

#include <functional>
#include <spirv.hpp>

class MVKBaseObject;
class MVKPixelFormats;

/*
 * This header file should be used internally within MoltenVK in place of mvk_datatypes.h,
 * which is part of the public external MoltenVK C API.
 */

#pragma mark -
#pragma mark Support for VK_EXT_debug_report extension

/*
 * The following function declarations are variations of functions declared in mvk_datatypes.h.
 *
 * Each function variation declared here accepts an MVKBaseObject instance, which, if not nil,
 * allows calls to MVKBaseObject::reportError() to be made from within these functions to perform
 * debug report callbacks in support of the VK_EXT_debug_report extension.
 *
 * The original functions in mvk_datatypes.h are redefined here to redirect to the equivalent
 * functions declared here, passing the calling instance, which is assumed to be an instance
 * of an MVKBaseObject subclass, which is true for all but static calling functions.
 */

MTLTextureType mvkMTLTextureTypeFromVkImageTypeObj(VkImageType vkImageType, uint32_t arraySize, bool isMultisample, MVKBaseObject* mvkObj);
#define mvkMTLTextureTypeFromVkImageType(vkImageType, arraySize, isMultisample) mvkMTLTextureTypeFromVkImageTypeObj(vkImageType, arraySize, isMultisample, this)

MTLTextureType mvkMTLTextureTypeFromVkImageViewTypeObj(VkImageViewType vkImageViewType, bool isMultisample, MVKBaseObject* mvkObj);
#define mvkMTLTextureTypeFromVkImageViewType(vkImageViewType, isMultisample) mvkMTLTextureTypeFromVkImageViewTypeObj(vkImageViewType, isMultisample, this)

MTLPrimitiveType mvkMTLPrimitiveTypeFromVkPrimitiveTopologyInObj(VkPrimitiveTopology vkTopology, MVKBaseObject* mvkObj);
#define mvkMTLPrimitiveTypeFromVkPrimitiveTopology(vkTopology) mvkMTLPrimitiveTypeFromVkPrimitiveTopologyInObj(vkTopology, this)

MTLPrimitiveTopologyClass mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopologyInObj(VkPrimitiveTopology vkTopology, MVKBaseObject* mvkObj);
#define mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopology(vkTopology) mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopologyInObj(vkTopology, this)

MTLTriangleFillMode mvkMTLTriangleFillModeFromVkPolygonModeInObj(VkPolygonMode vkFillMode, MVKBaseObject* mvkObj);
#define mvkMTLTriangleFillModeFromVkPolygonMode(vkFillMode) mvkMTLTriangleFillModeFromVkPolygonModeInObj(vkFillMode, this)

MTLLoadAction mvkMTLLoadActionFromVkAttachmentLoadOpInObj(VkAttachmentLoadOp vkLoadOp, MVKBaseObject* mvkObj);
#define mvkMTLLoadActionFromVkAttachmentLoadOp(vkLoadOp) mvkMTLLoadActionFromVkAttachmentLoadOpInObj(vkLoadOp, this)

MTLStoreAction mvkMTLStoreActionFromVkAttachmentStoreOpInObj(VkAttachmentStoreOp vkStoreOp, bool hasResolveAttachment, bool canResolveFormat, MVKBaseObject* mvkObj);
#define mvkMTLStoreActionFromVkAttachmentStoreOp(vkStoreOp, hasResolveAttachment, canResolveFormat) mvkMTLStoreActionFromVkAttachmentStoreOpInObj(vkStoreOp, hasResolveAttachment, canResolveFormat, this)

MTLMultisampleDepthResolveFilter mvkMTLMultisampleDepthResolveFilterFromVkResolveModeFlagBitsInObj(VkResolveModeFlagBits vkResolveMode, MVKBaseObject* mvkObj);
#define mvkMTLMultisampleDepthResolveFilterFromVkResolveModeFlagBits(vkResolveMode) mvkMTLMultisampleDepthResolveFilterFromVkResolveModeFlagBitsInObj(vkResolveMode, this)

MTLMultisampleStencilResolveFilter mvkMTLMultisampleStencilResolveFilterFromVkResolveModeFlagBitsInObj(VkResolveModeFlagBits vkResolveMode, MVKBaseObject* mvkObj);
#define mvkMTLMultisampleStencilResolveFilterFromVkResolveModeFlagBits(vkResolveMode) mvkMTLMultisampleStencilResolveFilterFromVkResolveModeFlagBitsInObj(vkResolveMode, this)

MVKShaderStage mvkShaderStageFromVkShaderStageFlagBitsInObj(VkShaderStageFlagBits vkStage, MVKBaseObject* mvkObj);
#define mvkShaderStageFromVkShaderStageFlagBits(vkStage) mvkShaderStageFromVkShaderStageFlagBitsInObj(vkStage, this)

MTLWinding mvkMTLWindingFromSpvExecutionModeInObj(uint32_t spvMode, MVKBaseObject* mvkObj);
#define mvkMTLWindingFromSpvExecutionMode(spvMode) mvkMTLWindingFromSpvExecutionModeInObj(spvMode, this)

MTLTessellationPartitionMode mvkMTLTessellationPartitionModeFromSpvExecutionModeInObj(uint32_t spvMode, MVKBaseObject* mvkObj);
#define mvkMTLTessellationPartitionModeFromSpvExecutionMode(spvMode) mvkMTLTessellationPartitionModeFromSpvExecutionModeInObj(spvMode, this)

class MVKDevice;
bool mvkBarrierTestFoldMeshToFragment();
uint64_t mvkBarrierStagesFromPipelineStageFlags(VkPipelineStageFlags2 flags, const MVKDevice* device, bool* outOmittedObjectMesh = nullptr);

/**
 * Maps a first-synchronization-scope (srcStageMask) to Metal barrier stages.
 * Per Vulkan 1.3 §7.4, TOP_OF_PIPE_BIT in the first sync scope specifies no stages
 * (equivalent to NONE), while BOTTOM_OF_PIPE_BIT still expands to all stages.
 */
static inline uint64_t mvkBarrierSrcStagesFromPipelineStageFlags(VkPipelineStageFlags2 vkStages,
                                                                 const MVKDevice* device) {
	return mvkBarrierStagesFromPipelineStageFlags(
		vkStages & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, device);
}

/**
 * Maps a second-synchronization-scope (dstStageMask) to Metal barrier stages.
 * Per Vulkan 1.3 §7.4, BOTTOM_OF_PIPE_BIT in the second sync scope specifies no stages
 * (equivalent to NONE), while TOP_OF_PIPE_BIT still expands to all stages.
 */
static inline uint64_t mvkBarrierDstStagesFromPipelineStageFlags(VkPipelineStageFlags2 vkStages,
                                                                 const MVKDevice* device,
                                                                 bool* outOmittedObjectMesh = nullptr) {
	return mvkBarrierStagesFromPipelineStageFlags(
		vkStages & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, device, outOmittedObjectMesh);
}

static constexpr VkShaderStageFlags kMVKShaderStageRayTracingMask =
	VK_SHADER_STAGE_RAYGEN_BIT_KHR |
	VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
	VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
	VK_SHADER_STAGE_MISS_BIT_KHR |
	VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
	VK_SHADER_STAGE_CALLABLE_BIT_KHR;

static constexpr VkShaderStageFlags kMVKShaderStageAllGraphicsMask =
	VK_SHADER_STAGE_ALL_GRAPHICS |
	VK_SHADER_STAGE_TASK_BIT_EXT |
	VK_SHADER_STAGE_MESH_BIT_EXT;

static inline VkShaderStageFlags mvkVkStageFlagForRTExecModel(spv::ExecutionModel execModel) {
	switch (execModel) {
		case spv::ExecutionModelRayGenerationKHR: return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
		case spv::ExecutionModelAnyHitKHR:        return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
		case spv::ExecutionModelClosestHitKHR:    return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
		case spv::ExecutionModelMissKHR:          return VK_SHADER_STAGE_MISS_BIT_KHR;
		case spv::ExecutionModelIntersectionKHR:  return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
		case spv::ExecutionModelCallableKHR:      return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
		default:                                 return 0;
	}
}

#endif
