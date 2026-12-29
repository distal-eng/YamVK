/*
 * MVKPipeline.mm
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
#include "MVKPipeline.h"
#include "MVKCmdDispatch.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandEncodingPool.h"
#include "MVKCommandResourceFactory.h"
#include "MVKInlineObjectConstructor.h"
#include "MVKImage.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "MVKStrings.h"
#include "MTLRenderPipelineDescriptor+MoltenVK.h"
#include "mvk_datatypes.hpp"
#include <sys/stat.h>
#include <atomic>
#include <sstream>
#include <unistd.h>

#ifndef MVK_USE_CEREAL
#define MVK_USE_CEREAL (1)
#endif

#if MVK_USE_CEREAL
#include <cereal/archives/binary.hpp>
#include <cereal/types/map.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/utility.hpp>
#include <cereal/types/vector.hpp>
#endif

using namespace std;

// Subgroup-reduction A/B (converter audit): MVK_CONFIG_SAFE_SUBGROUP_REDUCE=1 makes
// SPIRV-Cross lower integer subgroup add-reduce/exclusive-scan to an explicit fold over
// the lanes simd_active_threads_mask() reports active, instead of simd_sum() /
// simd_prefix_exclusive_sum(). SPIR-V defines those ops over ACTIVE lanes only; the
// direct mapping inherits whatever the hardware does with inactive ones. The fold
// cannot observe an inactive lane's register residue by construction, so artifacts
// that change under this knob implicate exactly that class of defect — the remaining
// way our stack could produce counted-but-unwritten indirect-draw records.
// Costs a 32-step fold per reduction; diagnostic only, never a shipping default.
static bool mvkGetSafeSubgroupReduce() {
	static const bool enabled = [] {
		const char* s = getenv("MVK_CONFIG_SAFE_SUBGROUP_REDUCE");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return enabled;
}

// . macOS 27's Metal compiler folds two textually identical simd_* subgroup operations into
// one even when they execute under different ACTIVE-LANE MASKS, so the second silently returns the
// first one's result. A separator after each mask-reading subgroup op prevents it: a fence on MSL
// 3.2+, a simdgroup_barrier below. Measurements: tests
//
// ⚠ DEFAULTS ON, unlike mvkGetSafeSubgroupReduce above. That one is a diagnostic lowering and is
// opt-in; this is a correctness workaround for a defect present on the shipping OS, so the safe
// state is armed and the knob exists to turn it OFF -- for an A/B, and for the day the platform is
// fixed and the separators become pure cost.
static bool mvkGetSubgroupOpBarrier() {
	static const bool enabled = [] {
		const char* s = getenv("MVK_CONFIG_SUBGROUP_OP_BARRIER");
		return s ? (strtoul(s, nullptr, 0) != 0) : true;
	}();
	return enabled;
}
using namespace mvk;
using namespace SPIRV_CROSS_NAMESPACE;

// Width probe (internal architecturestep 0): when MVK_WIDTH_PROBE_FILE
// names a file, every compute-PSO creation appends one line with the SIMD width Metal
// actually compiled at (threadExecutionWidth: 16 or 32 by register pressure), while the
// driver advertises subgroupSize==32 unconditionally. A 16-wide culling kernel that
// believes it has 32 lanes does half-empty ballots — the disappearing-objects hypothesis.
static const char* mvkWidthProbeFile() {
	static const char* path = getenv("MVK_WIDTH_PROBE_FILE");
	return (path && *path) ? path : nullptr;
}

// Occupancy instrumentation (deliberately separate from MVK_WIDTH_PROBE_FILE so `cap=`
// lines here never mix with compute width-probe parsers): records mesh/compute PSO occupancy hints
// (payloadMemoryLength, tg caps, tgmult flags, maxCallStackDepth, threadExecutionWidth). Non-static
// so in-process harnesses can redirect/clear across subtests. Zero overhead when unset.
static const char* mvkOccupancyObsFile() {
	const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
	return (path && *path) ? path : nullptr;
}






static uint32_t mvkDefaultFixedSubgroupSize(const MVKPhysicalDeviceMetalFeatures& mtlFeats,
											VkPipelineShaderStageCreateFlags stageFlags) {
	if (mvkIsAnyFlagEnabled(stageFlags, VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT)) {
		return 0;
	}
	if (false) {
		return mtlFeats.maxSubgroupSize;
	}
	uint32_t minSubgroupSize = false ? 8u : mtlFeats.minSubgroupSize;
	return (minSubgroupSize == mtlFeats.maxSubgroupSize) ? mtlFeats.maxSubgroupSize : 0;
}

static bool mvkExtractRequiredSubgroupSize(const VkPipelineShaderStageCreateInfo* pSS, uint32_t& outReqSize) {
	outReqSize = 0;
	if (!pSS) { return false; }
	for (const auto* next = (const VkBaseInStructure*)pSS->pNext; next; next = next->pNext) {
		if ((uint32_t)next->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
			auto* pReqSize = (const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*)next;
			outReqSize = pReqSize->requiredSubgroupSize;
			return true;
		}
	}
	return false;
}

static uint32_t mvkExtractRequiredSubgroupSizeOrZero(const VkPipelineShaderStageCreateInfo* pSS) {
	uint32_t reqSize = 0;
	return mvkExtractRequiredSubgroupSize(pSS, reqSize) ? reqSize : 0u;
}

// Validate any chained VkPipelineShaderStageRequiredSubgroupSizeCreateInfo against
// mtlFeats.maxSubgroupSize and resolve the effective CompilerMSL::Options::fixed_subgroup_size
// across Compute, Task, and Mesh stages.
static bool mvkResolveStageFixedSubgroupSize(MVKPipeline* pipeline,
											 const MVKPhysicalDeviceMetalFeatures& mtlFeats,
											 const VkPipelineShaderStageCreateInfo* pSS,
											 const char* apiName,
											 bool isTwinCompile,
											 uint32_t* pOutFixedSubgroupSize,
											 bool* pOutHasReq = nullptr,
											 uint32_t* pOutReqSize = nullptr) {
	uint32_t reqSize = 0;
	bool hasReq = mvkExtractRequiredSubgroupSize(pSS, reqSize);
	uint32_t resolved = 0;
	if (hasReq) {
		if (reqSize != mtlFeats.maxSubgroupSize) {
			if (!isTwinCompile && pipeline) {
				pipeline->setConfigurationResult(pipeline->reportError(
					VK_ERROR_INITIALIZATION_FAILED,
					"%s: Metal executes SIMD-groups at exactly %u lanes; a requiredSubgroupSize of %u cannot be honored.",
					apiName, mtlFeats.maxSubgroupSize, reqSize));
			}
			return false;
		}
		resolved = mtlFeats.maxSubgroupSize;
	} else {
		resolved = mvkDefaultFixedSubgroupSize(mtlFeats, pSS ? pSS->flags : 0u);
	}
	if (pOutFixedSubgroupSize) { *pOutFixedSubgroupSize = resolved; }
	if (pOutHasReq) { *pOutHasReq = hasReq; }
	if (pOutReqSize) { *pOutReqSize = hasReq ? mtlFeats.maxSubgroupSize : 0u; }
	return true;
}

// ICB retry ICB-retry test knobs (mvkICBTestForcePSOFail, mvkICBTestNoICBRetry,




#pragma mark - MVKPipelineLayout

bool MVKPipelineLayout::stageUsesPushConstants(MVKShaderStage stage) const {
	// Deliberately uses the single-bit form: _pushConstantStages is normalized at creation
	// (createPipelineLayout() folds TASK->Vertex and MESH->Geometry into it), so the push-constant
	// path relies on that fold while descriptor filters use mvkVkShaderStageFlagsFromMVKShaderStage().
	return mvkIsAnyFlagEnabled(_pushConstantStages, mvkVkShaderStageFlagBitsFromMVKShaderStage(stage));
}

/** Gets the layout for use with the Metal binding API (rather than argument buffers). */
static MVKDescriptorGPULayout getBindingLayout(const MVKDescriptorBinding& binding) {
	bool hasSampler = (binding.perDescriptorResourceCount.sampler > 0) | binding.hasImmutableSamplers();
	bool hasTexture = binding.perDescriptorResourceCount.texture > 0;
	bool hasBuffer = binding.perDescriptorResourceCount.buffer > 0;
	if (hasSampler) {
		return hasTexture ? MVKDescriptorGPULayout::TexSampSoA : MVKDescriptorGPULayout::Sampler;
	} else if (hasBuffer) {
		return hasTexture ? MVKDescriptorGPULayout::TexBufSoA  : MVKDescriptorGPULayout::Buffer;
	} else  {
		return hasTexture ? MVKDescriptorGPULayout::Texture    : MVKDescriptorGPULayout::None;
	}
}

static spv::ExecutionModel spvExecModelForStage(MVKShaderStage stage) {
	switch (stage) {
		case kMVKShaderStageVertex:   return spv::ExecutionModelVertex;
		case kMVKShaderStageTessCtl:  return spv::ExecutionModelTessellationControl;
		case kMVKShaderStageTessEval: return spv::ExecutionModelTessellationEvaluation;
		case kMVKShaderStageGeometry: return spv::ExecutionModelGeometry;
		case kMVKShaderStageFragment: return spv::ExecutionModelFragment;
		case kMVKShaderStageCompute:  return spv::ExecutionModelGLCompute;
		case kMVKShaderStageCount:
			break;
	}
	assert(!"Invalid stage");
	return spv::ExecutionModelMax;
}

static mvk::MSLResourceBinding makeResourceBinding(const MVKShaderStageResourceBinding& binding,
                                                   MVKShaderStage stage,
                                                   uint32_t descriptorSetIndex,
                                                   uint32_t bindingIndex,
                                                   uint32_t count,
                                                   SPIRV_CROSS_NAMESPACE::SPIRType::BaseType type,
                                                   MVKSampler* immutableSampler)
{
	mvk::MSLResourceBinding rb;
	auto& rbb = rb.resourceBinding;
	rbb.stage = spvExecModelForStage(stage);
	rbb.basetype = type;
	rbb.desc_set = descriptorSetIndex;
	rbb.binding = bindingIndex;
	rbb.count = count;
	rbb.msl_buffer = binding.bufferIndex;
	rbb.msl_texture = binding.textureIndex;
	rbb.msl_sampler = binding.samplerIndex;
	if (immutableSampler) { immutableSampler->getConstexprSampler(rb); }
	return rb;
}

static mvk::DescriptorBinding makeDescriptorBinding(MVKShaderStage stage, uint32_t descriptorSetIndex, uint32_t bindingIndex, uint32_t dynamicOffsetIndex) {
	mvk::DescriptorBinding db;
	db.stage = spvExecModelForStage(stage);
	db.descriptorSet = descriptorSetIndex;
	db.binding = bindingIndex;
	db.index = dynamicOffsetIndex;
	return db;
}

static void addResourceBindingToShaderConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                             const MVKShaderStageResourceBinding& binding,
                                             MVKShaderStage stage,
                                             uint32_t descriptorSetIndex,
                                             uint32_t bindingIndex,
                                             uint32_t count,
                                             MVKDescriptorGPULayout layout,
                                             MVKSampler* immutableSampler = nullptr)
{
	using SPIRV_CROSS_NAMESPACE::SPIRType;
	if (count == 0) { return; }

	switch (layout) {
		case MVKDescriptorGPULayout::Texture:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Image, immutableSampler));
			break;
		case MVKDescriptorGPULayout::Sampler:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Sampler, immutableSampler));
			break;
		case MVKDescriptorGPULayout::Buffer:
		case MVKDescriptorGPULayout::BufferAuxSize:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Void, immutableSampler));
			break;
		case MVKDescriptorGPULayout::OutlinedData:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, 1, SPIRType::Void, immutableSampler));
			break;
		case MVKDescriptorGPULayout::TexBufSoA:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Image, immutableSampler));
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Void,  immutableSampler));
			break;
		case MVKDescriptorGPULayout::TexSampSoA:
		case MVKDescriptorGPULayout::Tex2SampSoA:
		case MVKDescriptorGPULayout::Tex3SampSoA:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::SampledImage, immutableSampler));
			break;

		case MVKDescriptorGPULayout::None:
			return;

		case MVKDescriptorGPULayout::InlineData:
			assert(!"SPIRV-Cross doesn't currently support inline data");
			return;
	}
}

void MVKPipelineLayout::populateShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                       bool forRayTracing,
                                                       VkShaderStageFlags activeStages) const {
	if (false) {
		activeStages = VK_SHADER_STAGE_ALL;
	}
	shaderConfig.resourceBindings.clear();
	shaderConfig.discreteDescriptorSets.clear();
	shaderConfig.dynamicBufferDescriptors.clear();

	// Add any resource bindings used by push-constants.
	for (uint32_t i = 0; i < kMVKShaderStageCount; i++) {
		auto stage = static_cast<MVKShaderStage>(i);
		if (!mvkIsAnyFlagEnabled(activeStages, mvkVkShaderStageFlagsFromMVKShaderStage(stage))) { continue; }
		if (stageUsesPushConstants(stage)) {
			MVKShaderStageResourceBinding binding = {};
			binding.bufferIndex = getPushConstantResourceIndex(stage);
			addResourceBindingToShaderConfig(shaderConfig, binding, stage, kPushConstDescSet, kPushConstBinding, 1, MVKDescriptorGPULayout::Buffer);
		}
	}

	for (uint32_t dslIdx = 0; dslIdx < _descriptorSetLayouts.size(); dslIdx++) {
		// Ray tracing and overflowing discrete push sets read through `argBufTwin()`; fitting
		// non-RT push sets and ordinary sets keep the layout as created without creating a twin.
		(void)forRayTracing; MVKDescriptorSetLayout* layout = _descriptorSetLayouts[dslIdx];
		MVKShaderResourceBinding binding = _resourceIndexOffsets[dslIdx];
		uint32_t argBufResIdx = 0;
		bool argbuf = layout->argBufMode() != MVKArgumentBufferMode::Off;
		const bool isMetal3DB = argbuf && false && layout->argBufMode() == MVKArgumentBufferMode::Metal3;
		if (isMetal3DB) {
		}
		if (argbuf) {
			if (layout->needsSizeBuf()) {
				argBufResIdx++;
				for (uint32_t i = 0; i < kMVKShaderStageCount; i++) {
					auto stage = static_cast<MVKShaderStage>(i);
					if (!mvkIsAnyFlagEnabled(activeStages, mvkVkShaderStageFlagsFromMVKShaderStage(stage))) { continue; }
					addResourceBindingToShaderConfig(shaderConfig, {}, stage, dslIdx, kBufferSizeBufferBinding, 1, MVKDescriptorGPULayout::Buffer);
				}
			}
		}
		for (const MVKDescriptorBinding& desc : layout->bindings()) {
			if (isMetal3DB && desc.descriptorCount == 0) { continue; }
			MVKShaderStageResourceBinding resCount = desc.totalResourceCount();
			uint32_t dbBaseSlot = 0;
			for (uint32_t i = 0; i < kMVKShaderStageCount; i++) {
				auto stage = static_cast<MVKShaderStage>(i);
				if (!mvkIsAnyFlagEnabled(activeStages, mvkVkShaderStageFlagsFromMVKShaderStage(stage))) { continue; }
				// Use the stage-mask form (mesh->Geometry, task->Vertex). `used` controls both the
				// dynamicBufferDescriptors entry for offset emission and the non-argument-buffer skip below.
				bool used = mvkIsAnyFlagEnabled(desc.stageFlags, mvkVkShaderStageFlagsFromMVKShaderStage(stage));
				if (argbuf) {
					const uint32_t baseSlot = isMetal3DB ? dbBaseSlot : argBufResIdx;
					binding.stages[stage].textureIndex = baseSlot;
					binding.stages[stage].bufferIndex = baseSlot + resCount.textureIndex;
					binding.stages[stage].samplerIndex = baseSlot + resCount.textureIndex;
				} else if (!used) {
					continue;
				}

				MVKSampler*const* immSamp = layout->getImmutableSampler(desc);
				MVKDescriptorGPULayout gpuLayout = argbuf ? desc.gpuLayout : getBindingLayout(desc);
				addResourceBindingToShaderConfig(shaderConfig, binding.stages[stage], stage, dslIdx, desc.binding, desc.descriptorCount, gpuLayout, immSamp ? *immSamp : nullptr);
				if (desc.perDescriptorResourceCount.dynamicOffset != 0 && used) {
					shaderConfig.dynamicBufferDescriptors.push_back(makeDescriptorBinding(stage, dslIdx, desc.binding, binding.stages[stage].dynamicOffsetBufferIndex));
				}
				if (argbuf) {
					if (used && desc.perDescriptorResourceCount.dynamicOffset)
						binding.stages[stage].dynamicOffsetBufferIndex += desc.descriptorCount;
				} else {
					binding.stages[stage] += resCount;
				}
			}
			argBufResIdx += resCount.textureIndex + resCount.bufferIndex + resCount.samplerIndex;
		}
		if (isUsingMetalArgumentBuffers() && !argbuf) {
			shaderConfig.discreteDescriptorSets.push_back(dslIdx);
		}
	}
}

static bool hasDynamicBuffer(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
			return true;
		default:
			return false;
	}
}

static bool hasBuffer(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::Buffer:
		case MVKDescriptorGPULayout::BufferAuxSize:
		case MVKDescriptorGPULayout::TexBufSoA:
			return true;
		default:
			return false;
	}
}

static bool isWriteable(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
			return true;
		default:
			return false;
	}
}

// ⚠ bind and count are uint64_t, and that is the whole point of this function's signature. Both
// values reach here from application data — `count` is VkDescriptorSetLayoutBinding::
// descriptorCount, and `bind` can be a msl_texture base plus a wrapping i*nbind product — so with
// uint32_t parameters `bind + count > limit` is a modular sum: bind = 0xFFFFFFF0, count = 0x20
// gives 0x10, which passes the guard whose ENTIRE PURPOSE is rejecting an out-of-range Metal
// binding slot. Widening the parameters (rather than rewriting the comparison as
// `bind > limit || count > limit - bind`) also makes the callers' own arithmetic exact, which the
// subtracting form alone would not: see the (uint64_t) base computation in populateBindOperations.
// The caller may cast a value back down to uint32_t only AFTER this returns true, since limit is
// then an upper bound on it.
bool MVKPipelineLayout::boundsCheckBindOp(uint64_t bind, uint64_t count, uint32_t limit, const char *type) {
	// Subtracting form as well as the widening: total for every uint64_t pair, so no caller can
	// reintroduce the wrap by growing its own arithmetic. The left disjunct short-circuits, so
	// `limit - bind` is only evaluated when it cannot underflow.
	if (bind > limit || count > limit - bind) {
		char desc[48];
		if (count > 1)
			snprintf(desc, sizeof(desc), "%llu-%llu", bind, bind + count - 1);
		else
			snprintf(desc, sizeof(desc), "%llu", bind);
		MVKLogError("Pipeline wants to bind %s %s which goes above the limit %d, skipping...", type, desc, limit);
		return false;
	}
	return true;
}

bool MVKPipelineLayout::stageUsesWritableDescriptor(const SPIRVToMSLConversionConfiguration& shaderConfig, spv::ExecutionModel execModel) const {
	for (const auto& mslBinding : shaderConfig.resourceBindings) {
		if (mslBinding.resourceBinding.stage != execModel || !mslBinding.outIsUsedByShader) { continue; }
		uint32_t set = mslBinding.resourceBinding.desc_set;
		uint32_t binding = mslBinding.resourceBinding.binding;
		if (set == kPushConstDescSet) { continue; }
		if (set >= _descriptorSetLayouts.size()) { return true; }
		if (binding == kBufferSizeBufferBinding) { continue; }
		MVKDescriptorSetLayout* layout = _descriptorSetLayouts[set];
		if (!layout) { return true; }
		uint32_t descIdx = layout->getBindingIndex(binding);
		if (descIdx >= layout->bindings().size()) { return true; }
		const MVKDescriptorBinding& desc = layout->bindings()[descIdx];
		if (desc.descriptorCount == 0u) { continue; }
		if (isWriteable(desc.descriptorType) || desc.descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
			return true;
		}
	}
	return false;
}

void MVKPipelineLayout::populateBindOperations(MVKPipelineBindScript& script,
                                               const SPIRVToMSLConversionConfiguration& shaderConfig,
                                               spv::ExecutionModel execModel,
                                               bool forceDirectBind) {
	assert(script.ops.empty());

	for (const auto& mslBinding : shaderConfig.resourceBindings) {
		if (mslBinding.resourceBinding.stage != execModel || !mslBinding.outIsUsedByShader) { continue; }
		uint32_t set = mslBinding.resourceBinding.desc_set;
		uint32_t binding = mslBinding.resourceBinding.binding;
		if (set >= _descriptorSetLayouts.size()) { assert(set == kPushConstDescSet); continue; }
		// Aux buffers are always allocated out of the same buffer as the descriptor set itself, so they'll already be resident
		if (binding == kBufferSizeBufferBinding) { continue; }
		MVKDescriptorSetLayout* layout = _descriptorSetLayouts[set];
		uint32_t descIdx = layout->getBindingIndex(binding);
		if (descIdx >= layout->bindings().size()) { assert(!"Binding missing from layout"); continue; }
		const MVKDescriptorBinding& desc = layout->bindings()[descIdx];
		auto counts = desc.perDescriptorResourceCount;
		uint32_t nonTexOffset = counts.texture * sizeof(id);
		if (!desc.descriptorCount) { continue; }
		bool partiallyBound = mvkIsAnyFlagEnabled(desc.flags, MVK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT) || getMVKConfig().liveCheckAllResources;

		if (layout->argBufMode() == MVKArgumentBufferMode::Off || forceDirectBind) {
			if (desc.cpuLayout == MVKDescriptorCPULayout::InlineData) {
				if (boundsCheckBindOp(mslBinding.resourceBinding.msl_buffer, 1, kMVKMaxBufferCount, "buffer"))
					script.ops.push_back({ MVKDescriptorBindOperationCode::BindBytes, set, mslBinding.resourceBinding.msl_buffer, descIdx });
			} else if (desc.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
				// Binds the structure's storage MTLBuffer at the structure's offset to a Metal buffer
				// slot (internal architecture: the bound pointer IS the device address the
				// converter's `const device ulong* <name>_ptr [[buffer(n)]]` alias reads), but from a
				// OneID CPU layout holding the MVKAccelerationStructure*, so the buffer bind ops don't
				// apply; one slot per element of an array (target + i).
				if (boundsCheckBindOp(mslBinding.resourceBinding.msl_buffer, desc.descriptorCount, kMVKMaxBufferCount, "buffer"))
					script.ops.push_back({ MVKDescriptorBindOperationCode::BindAccelerationStructure, set, mslBinding.resourceBinding.msl_buffer, descIdx });
			} else {
				MVKDescriptorBindOperationCode bindTex  = partiallyBound ? MVKDescriptorBindOperationCode::BindTextureWithLiveCheck : MVKDescriptorBindOperationCode::BindTexture;
				MVKDescriptorBindOperationCode bindBuf  = partiallyBound ? MVKDescriptorBindOperationCode::BindBufferWithLiveCheck  : MVKDescriptorBindOperationCode::BindBuffer ;
				MVKDescriptorBindOperationCode bindSamp = partiallyBound ? MVKDescriptorBindOperationCode::BindSamplerWithLiveCheck : MVKDescriptorBindOperationCode::BindSampler;
				MVKDescriptorBindOperationCode bindBufDyn = partiallyBound ? MVKDescriptorBindOperationCode::BindBufferDynamicWithLiveCheck : MVKDescriptorBindOperationCode::BindBufferDynamic;
				uint32_t nbind = desc.descriptorCount;
				for (uint32_t i = 0; i < counts.texture; i++) {
					// uint64_t, not uint32_t: `i * nbind` is a uint32_t product of a loop index
					// and an application-supplied descriptorCount, so it wraps before the base is
					// even formed — a second instance of the same class as the guard itself. The
					// cast back is safe only because boundsCheckBindOp returned true.
					uint64_t base = (uint64_t)mslBinding.resourceBinding.msl_texture + (uint64_t)i * nbind;
					if (boundsCheckBindOp(base, nbind, kMVKMaxTextureCount, "texture"))
						script.ops.push_back({ bindTex, set, (uint32_t)base, descIdx, sizeof(id) * i });
				}

				if (hasDynamicBuffer(desc.descriptorType)) {
					uint32_t dynOffset = 0;
					auto it = std::find_if(shaderConfig.dynamicBufferDescriptors.begin(), shaderConfig.dynamicBufferDescriptors.end(), [&](auto& dynBuf){
						return dynBuf.stage == execModel && dynBuf.descriptorSet == set && dynBuf.binding == binding;
					});
					if (it == shaderConfig.dynamicBufferDescriptors.end()) {
						assert(0);
					} else {
						dynOffset = it->index;
					}
					if (boundsCheckBindOp(mslBinding.resourceBinding.msl_buffer, nbind, kMVKMaxBufferCount, "buffer"))
						script.ops.push_back({ bindBufDyn, set, mslBinding.resourceBinding.msl_buffer, descIdx, nonTexOffset, dynOffset });
				} else if (counts.buffer > 0) {
					if (boundsCheckBindOp(mslBinding.resourceBinding.msl_buffer, nbind, kMVKMaxBufferCount, "buffer"))
						script.ops.push_back({ bindBuf, set, mslBinding.resourceBinding.msl_buffer, descIdx, nonTexOffset });
				}
				if (counts.sampler > 0) {
					if (desc.hasImmutableSamplers())
						bindSamp = MVKDescriptorBindOperationCode::BindImmutableSampler;
					if (boundsCheckBindOp(mslBinding.resourceBinding.msl_sampler, nbind, kMVKMaxSamplerCount, "sampler"))
						script.ops.push_back({ bindSamp, set, mslBinding.resourceBinding.msl_sampler, descIdx, nonTexOffset });
				}
			}
		} else if (!_device->hasResidencySet()) {
			MVKDescriptorBindOperationCode useTex = partiallyBound ? MVKDescriptorBindOperationCode::UseTextureWithLiveCheck : MVKDescriptorBindOperationCode::UseResource;
			MVKDescriptorBindOperationCode useBuf = partiallyBound ? MVKDescriptorBindOperationCode::UseBufferWithLiveCheck  : MVKDescriptorBindOperationCode::UseResource;
			MVKDescriptorGPULayout gpuLayout = desc.gpuLayout;
			uint32_t target = isWriteable(desc.descriptorType);
			for (uint32_t i = 0, n = descriptorTextureCount(gpuLayout); i < n; i++) {
				script.ops.push_back({ useTex, set, target, descIdx, sizeof(id) * i });
			}
			if (hasBuffer(gpuLayout)) {
				script.ops.push_back({ useBuf, set, target, descIdx, nonTexOffset });
			}
		}
	}
}

MVKPipelineLayout::MVKPipelineLayout(MVKDevice* device): MVKVulkanAPIDeviceObject(device) {}

MVKPipelineLayout* MVKPipelineLayout::Create(MVKDevice* device, const VkPipelineLayoutCreateInfo* pCreateInfo) {
	using Constructor = MVKInlineObjectConstructor<MVKPipelineLayout>;
	MVKArrayRef layouts(reinterpret_cast<MVKDescriptorSetLayout*const*>(pCreateInfo->pSetLayouts), pCreateInfo->setLayoutCount);

	MVKPipelineLayout* ret = Constructor::Create(
		std::tuple {
			Constructor::Copy(&MVKPipelineLayout::_descriptorSetLayouts, layouts),
			Constructor::Uninit(&MVKPipelineLayout::_resourceIndexOffsets, layouts.size()),
		},
		device
	);

	for (const VkPushConstantRange& range : MVKArrayRef(pCreateInfo->pPushConstantRanges, pCreateInfo->pushConstantRangeCount)) {
		ret->_pushConstantStages |= range.stageFlags;
		ret->_pushConstantsLength = std::max(ret->_pushConstantsLength, range.offset + range.size);
	}

	// MSL structs can have a larger size than the equivalent C struct due to MSL alignment needs.
	// Typically any MSL struct that contains a float4 will also have a size that is rounded up to a multiple of a float4 size.
	// Ensure that we pass along enough content to cover this extra space even if it is never actually accessed by the shader.
	ret->_pushConstantsLength = static_cast<uint32_t>(mvkAlignByteCount(ret->_pushConstantsLength, 16));

	// We do not need to do anything special for pipeline layout compatibility, as the state tracker handles rebinding as necessary.
	// However, if we try to bind things in a way that would support direct layout compatibility, the state tracker will need to do less rebinding of buffers.
	// So consume the Metal resource indexes in this order:
	//   - Fixed count of argument buffers for descriptor sets (if using Metal argument buffers).
	//   - Push constants
	//   - Descriptor set content

	// If we are using Metal argument buffers, consume a fixed number of buffer indices for the Metal argument buffers themselves.
	for (const MVKDescriptorSetLayout* layout : layouts) {
		if (layout->argBufMode() != MVKArgumentBufferMode::Off) {
			ret->_mtlResourceCounts.addArgumentBuffers(kMVKMaxDescriptorSetCount);
			break;
		}
	}

	for (uint32_t stage = 0; stage < kMVKShaderStageCount; stage++) {
		ret->_pushConstantResourceIndices[stage] = static_cast<uint8_t>(ret->_mtlResourceCounts.stages[stage].bufferIndex);
		if (ret->stageUsesPushConstants(static_cast<MVKShaderStage>(stage)))
			++ret->_mtlResourceCounts.stages[stage].bufferIndex;
	}

	for (size_t i = 0; i < layouts.size(); i++) {
		layouts[i]->retain();
		ret->_resourceIndexOffsets[i] = ret->_mtlResourceCounts;
		MVKShaderResourceBinding count = layouts[i]->totalResourceCount();
		if (layouts[i]->argBufMode() != MVKArgumentBufferMode::Off)
			count.clearArgumentBufferResources();
		ret->_mtlResourceCounts += count;
		if (layouts[i]->isPushDescriptorSetLayout())
			ret->_pushDescriptor = i;
	}

	return ret;
}

MVKPipelineLayout::~MVKPipelineLayout() {
	for (auto dsl : _descriptorSetLayouts) { dsl->release(); }
}

#pragma mark -
#pragma mark MVKPipeline

MVKPipeline::MVKPipeline(MVKDevice* device, MVKPipelineCache* pipelineCache, MVKPipelineLayout* layout,
						 VkPipelineCreateFlags2 flags, MVKPipeline* parent) :
	MVKVulkanAPIDeviceObject(device),
	_layout(layout),
	_pipelineCache(pipelineCache),
	_flags(flags),
	_descriptorSetCount(static_cast<uint32_t>(layout->getDescriptorSetCount())) {

		layout->retain();

		// Establish descriptor counts and push constants use.
		for (uint32_t stage = kMVKShaderStageVertex; stage < kMVKShaderStageCount; stage++) {
			_descriptorBufferCounts.stages[stage] = layout->getResourceCounts().stages[stage].bufferIndex;
			_stageUsesPushConstants[stage] = layout->stageUsesPushConstants((MVKShaderStage)stage);
		}
	}


MVKPipeline::~MVKPipeline() {
	_layout->release();
}

void MVKPipeline::configureAppleSiliconMSLOptions(SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& mslOpts,
												  bool isRayTracing) const {
	const bool isAppleGPU = getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU;
	mslOpts.subgroup_ballot_32bit = isAppleGPU && getMetalFeatures().simdPermute && !false;

	// Apple Silicon GPUs (Apple9/10/11) have a fixed 512 B (256 x u16) uniform register file.
	// Supply Apple Silicon policy floors for non-RT stages; SPIRV-Cross defaults all 4 to 0.
	constexpr uint8_t  kMVKAppleLargeUBODeviceDemoteMinUBOs        = 2u;
	(void)isRayTracing;
	if (isRayTracing) {
	}
}

#pragma mark -
#pragma mark MVKGraphicsPipeline

void MVKMeshSlabCompanionSlot::detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) {
	auto take = [&](auto& obj) {
		if (obj) {
			outMetalObjs.push_back(obj);
			obj = nil;
		}
	};
	std::lock_guard<std::mutex> lk(lock);
	take(companionDesc);
	take(mslLibrary);
	take(slabMTLFunction);
	take(slabPSO);
	take(icbPSO);
	companionTried = false;
	publishedSlabPSO.store(nil, std::memory_order_relaxed);
	slabReady.store(false, std::memory_order_relaxed);
	publishedICBPSO.store(nil, std::memory_order_relaxed);
	icbState.store(0, std::memory_order_relaxed);
}

void MVKGSArgBufFallbackSlot::detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) {
	std::lock_guard<std::mutex> lk(lock);
	if (templateDesc) {
		outMetalObjs.push_back(templateDesc);
		templateDesc = nil;
	}
	if (pso) {
		outMetalObjs.push_back(pso);
		pso = nil;
	}
	publishedPSO.store(nil, std::memory_order_relaxed);
	spvSnapshot.reset();
	specEntries.clear();
	specData.clear();
	livePipelineCache.reset();
	compileState.store(0u, std::memory_order_relaxed);
}

struct MVKGraphicsCompileContext {
	MVKPipelineStageResourceInfo stageResources[kMVKShaderStageFragment + 1] = {};
	id<MTLRenderPipelineState> mainPSO = nil;
	std::unordered_map<uint32_t, id<MTLRenderPipelineState>> multiviewPSOs;
	id<MTLComputePipelineState> tessVertexStageState = nil;
	id<MTLComputePipelineState> tessVertexStageIndex16State = nil;
	id<MTLComputePipelineState> tessVertexStageIndex32State = nil;
	MTLComputePipelineDescriptor* lazyFeederDesc16 = nil;	// retained (lazy UInt16)
	id<MTLComputePipelineState> tessControlStageState = nil;

	MTLMeshRenderPipelineDescriptor* meshSlabCompanionDesc = nil;
	id<MTLLibrary> meshSlabMSLLibrary = nil;
	id<MTLFunction> meshSlabMTLFunction = nil;
	id<MTLRenderPipelineState> meshSlabCompanionPSO = nil;
	id<MTLRenderPipelineState> meshICBCompanionPSO = nil;
	bool meshSlabCompanionTried = false;
	uint8_t meshICBCompanionState = 0;
	std::string meshSlabFnName;
	MVKSmallVector<VkSpecializationMapEntry> meshSlabSpecEntries;
	MVKSmallVector<char> meshSlabSpecData;
	bool meshSlabEmitsDispatch = false;
	bool meshSlabNeedsSpecConst = false;
	uint32_t meshSlabSpecConstID = 0;

	uint32_t gsMeshThreadsPerThreadgroup = 0;
	uint32_t gsInputVertsPerPrim = 0;
	uint32_t gsInputRecordStride = 0;
	std::vector<mvk::MVKGSRecordNode> gsRecordNodes;
	uint32_t gsInputBuiltins = 0;
	uint32_t gsInputClipDistances = 0;
	uint32_t gsInputCullDistances = 0;
	bool gsInputIsAdjacency = false;
	uint32_t gsInvocations = 1;
	uint32_t gsRasterizationStream = 0;
	std::unique_ptr<MVKGSArgBufFallbackSlot> gsArgBufFallback;

	bool plainPSOSupportsICB = false;
	bool meshPSOSupportsICB = false;
	bool hasValidPSOs = true;
	bool writesLayer = true;	// Fail-closed structural default until shader outputs are reflected.
	bool hasDemotedFramebufferFetchInput = false;

	uint8_t loweringMask = 0;
	bool isTwinCompile = false;
	bool robustBufferAccess = false;
	bool hasActiveLodBiasMask = false;
	bool hasActiveReductionMask = false;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> activeLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> activeReductionMask = {};
	std::array<std::array<uint64_t, kMVKMaxDescriptorSetCount>, kMVKShaderStageFragment + 1> stageMutableLodBiasMask = {};
	std::array<std::array<uint64_t, kMVKMaxDescriptorSetCount>, kMVKShaderStageFragment + 1> stageMutableReductionMask = {};
	uint8_t stageImmMask[kMVKShaderStageFragment + 1] = {};
	uint8_t stageMutMask[kMVKShaderStageFragment + 1] = {};
	uint32_t stageDirectBufferCounts[kMVKShaderStageFragment + 1] = {};

	MVKShaderModule* vertexModule = nullptr;
	MVKShaderModule* tessCtlModule = nullptr;
	MVKShaderModule* tessEvalModule = nullptr;
	MVKShaderModule* geometryModule = nullptr;
	MVKShaderModule* fragmentModule = nullptr;
	MVKShaderModule* taskModule = nullptr;
	MVKShaderModule* meshModule = nullptr;

	// plain-raster sampler-record FC specialization capture ([0]=Vertex, [1]=Fragment).
	bool allowSamplerRecordFC = false;
	MTLRenderPipelineDescriptor* renderTemplateDesc = nil;
	id<MTLLibrary> specStageMTLLib[2] = { nil, nil };
	MTLFunctionConstantValues* specStageBaseFCVals[2] = { nil, nil };
	std::string specStageFnName[2];

	void releaseSpecCapture(id<MTLDevice> mtlDev) {
		MVKSmallVector<id, 8> specObjs;
		auto take = [&](auto& obj) {
			if (obj) {
				specObjs.push_back(obj);
				obj = nil;
			}
		};
		take(renderTemplateDesc);
		for (uint32_t i = 0; i < 2u; ++i) {
			take(specStageMTLLib[i]);
			take(specStageBaseFCVals[i]);
			specStageFnName[i].clear();
		}
		if (!specObjs.empty()) {
			if (mtlDev) {
				@synchronized (mtlDev) {
					for (id obj : specObjs) { [obj release]; }
				}
			} else {
				for (id obj : specObjs) { [obj release]; }
			}
		}
	}

	void releasePSOsAndSlab(id<MTLDevice> mtlDev) {
		MVKSmallVector<id, 32> metalObjs;
		for (auto& kv : multiviewPSOs) {
			if (kv.second && kv.second != mainPSO) {
				metalObjs.push_back(kv.second);
			}
		}
		multiviewPSOs.clear();
		auto take = [&](auto& obj) {
			if (obj) {
				metalObjs.push_back(obj);
				obj = nil;
			}
		};
		take(mainPSO);
		take(tessVertexStageState);
		take(tessVertexStageIndex16State);
		take(tessVertexStageIndex32State);
		take(lazyFeederDesc16);
		take(tessControlStageState);
		take(meshSlabCompanionDesc);
		take(meshSlabMSLLibrary);
		take(meshSlabMTLFunction);
		take(meshSlabCompanionPSO);
		take(meshICBCompanionPSO);
		if (gsArgBufFallback) {
			gsArgBufFallback->detachMetalObjects(metalObjs);
			gsArgBufFallback.reset();
		}
		if (!metalObjs.empty()) {
			@synchronized (mtlDev) {
				for (id obj : metalObjs) {
					[obj release];
				}
			}
		}
		meshSlabCompanionTried = false;
		meshICBCompanionState = 0;
		meshSlabFnName.clear();
		meshSlabSpecEntries.clear();
		meshSlabSpecData.clear();
		meshSlabEmitsDispatch = false;
		meshSlabNeedsSpecConst = false;
		meshSlabSpecConstID = 0;
		releaseSpecCapture(mtlDev);
	}
};

namespace {
struct MVKScopedModuleSPIRV {
	const std::vector<uint32_t>* ptr;

	explicit MVKScopedModuleSPIRV(MVKShaderModule* mod)
		: ptr(mod ? &mod->getSPIRV() : nullptr) {}

	const std::vector<uint32_t>& get() const {
		static const std::vector<uint32_t> kEmpty;
		return ptr ? *ptr : kEmpty;
	}
};

static MVKShaderStage mvkSlotStageForExecModel(spv::ExecutionModel execModel) {
	switch (execModel) {
		case spv::ExecutionModelVertex:
		case spv::ExecutionModelTaskEXT:
			return kMVKShaderStageVertex;
		case spv::ExecutionModelTessellationControl:
			return kMVKShaderStageTessCtl;
		case spv::ExecutionModelTessellationEvaluation:
			return kMVKShaderStageTessEval;
		case spv::ExecutionModelGeometry:
		case spv::ExecutionModelMeshEXT:
			return kMVKShaderStageGeometry;
		case spv::ExecutionModelFragment:
			return kMVKShaderStageFragment;
		default:
			return kMVKShaderStageVertex;
	}
}
} // anonymous namespace

/** Populate a MVKStageResourceBits based on the resources used by the given shader info. */
static void populateResourceUsage(MVKPipelineStageResourceInfo& dst, SPIRVToMSLConversionConfiguration& src, SPIRVToMSLConversionResultInfo& results, spv::ExecutionModel stage, const MVKPipeline* pipeline = nullptr) { (void)pipeline;
	// cardinality-limited emulated-64-bit-atomics warnings (once per
	// device per flavor; every pipeline type and stage funnels through here).
	dst.usesPhysicalStorageBufferAddresses |= results.usesPhysicalStorageBufferAddressesCapability;
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::Swizzle,       results.needsSwizzleBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::Output,        results.needsOutputBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::PatchOutput,   results.needsPatchOutputBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::BufferSize,    results.needsBufferSizeBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DynamicOffset, results.needsDynamicOffsetBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DispatchBase,  results.needsDispatchBaseBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::ViewRange,     results.needsViewRangeBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DrawId,        results.needsDrawId);

	typedef SPIRV_CROSS_NAMESPACE::SPIRType SPIRType;
	bool isArgBuf[kMVKMaxDescriptorSetCount] = {};
	bool isUsed[kMVKMaxDescriptorSetCount] = {};
	if (src.options.mslOptions.argument_buffers) {
		std::fill(std::begin(isArgBuf), std::end(isArgBuf), true);
		for (uint32_t set : src.discreteDescriptorSets)
			isArgBuf[set] = false;
	}
	for (const auto& binding : src.resourceBindings) {
		if (!binding.outIsUsedByShader)
			continue;
		if (binding.resourceBinding.stage != stage)
			continue;
		if (binding.resourceBinding.desc_set == kPushConstDescSet) {
			dst.implicitBuffers.needed.add(MVKImplicitBuffer::PushConstant);
			continue;
		}
		assert(binding.resourceBinding.desc_set < kMVKMaxDescriptorSetCount);
		isUsed[binding.resourceBinding.desc_set] = true;
		if (isArgBuf[binding.resourceBinding.desc_set])
			continue;
		uint32_t count = binding.resourceBinding.count;
		switch (binding.resourceBinding.basetype) {
			case SPIRType::Image:
			case SPIRType::SampledImage:
			case SPIRType::Sampler:
				if (binding.requiresConstExprSampler) {
					assert(binding.resourceBinding.basetype != SPIRType::Image);
					count *= std::max(binding.constExprSampler.planes, 1u);
					dst.resources.textures.setRange(binding.resourceBinding.msl_texture, binding.resourceBinding.msl_texture + count);
				} else {
					if (binding.resourceBinding.basetype != SPIRType::Image)
						dst.resources.samplers.setRange(binding.resourceBinding.msl_sampler, binding.resourceBinding.msl_sampler + count);
					if (binding.resourceBinding.basetype != SPIRType::Sampler)
						dst.resources.textures.setRange(binding.resourceBinding.msl_texture, binding.resourceBinding.msl_texture + count);
				}
				break;

			default:
				dst.resources.buffers.setRange(binding.resourceBinding.msl_buffer, binding.resourceBinding.msl_buffer + count);
				break;
		}
	}
	for (uint32_t i = 0; i < kMVKMaxDescriptorSetCount; i++) {
		if (isArgBuf[i] && isUsed[i]) {
			dst.resources.buffers.set(i);
			dst.resources.descriptorSetData.set(i);
		}
	}
}

// Do updates that may require a render pass restart immediately on bind.
void MVKGraphicsPipeline::wasBound(MVKCommandEncoder* cmdEncoder) {
	if (_hasRemappedAttachmentLocations) {
		cmdEncoder->updateColorAttachmentLocations(_colorAttachmentLocations.contents());
	}
}

void MVKGraphicsPipeline::getStages(MVKPiplineStages& stages) {
    if (isXfbPipeline()) {
        // Transform feedback: the VS-as-compute capture pass. Under rasterizerDiscardEnable (tier A) it is
        // the whole draw; when the pipeline also rasterizes (tier B) a rasterization stage follows
        // that draws the same geometry through the render pipeline built alongside the capture pass.
        stages.push_back(kMVKGraphicsStageVertex);
        if (_isRasterizing) { stages.push_back(kMVKGraphicsStageRasterization); }
        return;
    }
    if (isMeshShaderPipeline()) {
        // Mesh shader: a mesh pipeline has no pre-raster compute stage — the whole draw is one
        // drawMeshThreadgroups on the render encoder (the rasterization stage).
        stages.push_back(kMVKGraphicsStageRasterization);
        return;
    }
    if (isTessellationPipeline()) {
        stages.push_back(kMVKGraphicsStageVertex);
        stages.push_back(kMVKGraphicsStageTessControl);
    } else if (isGeometryPipeline()) {
        stages.push_back(kMVKGraphicsStageVertex);	// the VS-as-compute feeder pass
    }
    stages.push_back(kMVKGraphicsStageRasterization);
}

static const char vtxCompilerType[] = "Vertex stage pipeline for tessellation";

bool MVKGraphicsPipeline::compileTessVertexStageState(MTLComputePipelineDescriptor* vtxPLDesc,
													  MVKMTLFunction* pVtxFunctions,
													  VkPipelineCreationFeedback* pVertexFB,
													  MVKGraphicsCompileContext& ctx) {
	uint64_t startTime = 0;
    if (pVertexFB) {
		startTime = mvkGetTimestamp();
	}

	// the three feeder variants
	// (non-indexed / idx16 / idx32) are independent Metal compiles; build all three descriptors
	// up front (-copy deep-copies stageInputDescriptor) and compile them
	// concurrently, mirroring the concurrent dispatch_apply pattern. The serial mutation order is
	// preserved by construction: the idx32 descriptor is copied FROM the idx16 one, inheriting
	// its step-function flips plus its own index type. Jobs write only job-local state; the
	// members and _hasValidMTLPipelineStates are merged serially below (they, like
	// setConfigurationResult, are not thread-safe). Externally-synchronized pipeline caches take
	// the serial path — MoltenVK must not internally thread through such a cache. The creation-
	// feedback duration becomes the region's wall time (was the serial sum; informational).
	vtxPLDesc.computeFunction = pVtxFunctions[0].getMTLFunction();

	MTLComputePipelineDescriptor* vtxPLDesc16 = [vtxPLDesc copy];		// temp retained
	vtxPLDesc16.computeFunction = pVtxFunctions[1].getMTLFunction();
	vtxPLDesc16.stageInputDescriptor.indexType = MTLIndexTypeUInt16;
	for (uint32_t i = 0; i < 31; i++) {
		MTLBufferLayoutDescriptor* blDesc = vtxPLDesc16.stageInputDescriptor.layouts[i];
		if (blDesc.stepFunction == MTLStepFunctionThreadPositionInGridX) {
			blDesc.stepFunction = MTLStepFunctionThreadPositionInGridXIndexed;
		}
	}
	MTLComputePipelineDescriptor* vtxPLDesc32 = [vtxPLDesc16 copy];		// temp retained
	vtxPLDesc32.computeFunction = pVtxFunctions[2].getMTLFunction();
	vtxPLDesc32.stageInputDescriptor.indexType = MTLIndexTypeUInt32;

	MTLComputePipelineDescriptor* plDescs[3] = { vtxPLDesc, vtxPLDesc16, vtxPLDesc32 };
	id<MTLComputePipelineState> plStates[3] = { nil, nil, nil };
	if ( !(!ctx.isTwinCompile && _pipelineCache && _pipelineCache->isExternallySynchronized()) ) {
		// Blocks cannot capture C arrays; capture pointers to the stack storage instead
		// (dispatch_apply is synchronous, so the stack outlives every job).
		MTLComputePipelineDescriptor** pDescs = plDescs;
		id<MTLComputePipelineState>* pStates = plStates;
		MVKGraphicsCompileContext* pCtx = &ctx;
		dispatch_apply(3, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t jobIdx) {
			@autoreleasepool { pStates[jobIdx] = compileComputePipeline(pDescs[jobIdx], vtxCompilerType, *pCtx); }
		});
	} else {
		for (uint32_t i = 0; i < 3; i++) { plStates[i] = compileComputePipeline(plDescs[i], vtxCompilerType, ctx); }
	}
	[vtxPLDesc16 release];
	[vtxPLDesc32 release];

	ctx.tessVertexStageState        = plStates[0];		// retained (by the compiler)
	ctx.tessVertexStageIndex16State = plStates[1];
	ctx.tessVertexStageIndex32State = plStates[2];
	bool res = true;
	for (uint32_t i = 0; i < 3; i++) {
		if (!plStates[i]) {
			res = false;
			ctx.hasValidPSOs = false;
		}
	}

	if (pVertexFB) {
		if (!res) {
			// Compilation of the shader will have enabled the flag, so I need to turn it off.
			mvkDisableFlags(pVertexFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		}
		pVertexFB->duration += mvkGetElapsedNanoseconds(startTime);
	}
	return res;
}

bool MVKGraphicsPipeline::compileTessControlStageState(MTLComputePipelineDescriptor* tcPLDesc,
													   VkPipelineCreationFeedback* pTessCtlFB,
													   MVKGraphicsCompileContext& ctx) {
	uint64_t startTime = 0;
    if (pTessCtlFB) {
		startTime = mvkGetTimestamp();
	}
    bool res = !!getOrCompilePipeline(tcPLDesc, ctx.tessControlStageState, "Tessellation control", ctx);
	if (pTessCtlFB) {
		if (!res) {
			mvkDisableFlags(pTessCtlFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		}
		pTessCtlFB->duration += mvkGetElapsedNanoseconds(startTime);
	}
	return res;
}


#pragma mark Construction

// Extracts and returns a VkPipelineRenderingCreateInfo from the renderPass or pNext
// chain of pCreateInfo, or returns an empty struct if neither of those are found.
// Although the Vulkan spec is vague and unclear, there are CTS that set both renderPass
// and VkPipelineRenderingCreateInfo to null in VkGraphicsPipelineCreateInfo.
static const VkPipelineRenderingCreateInfo* getRenderingCreateInfo(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	if (pCreateInfo->renderPass) {
		return ((MVKRenderPass*)pCreateInfo->renderPass)->getSubpass(pCreateInfo->subpass)->getPipelineRenderingCreateInfo();
	}
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO: return (VkPipelineRenderingCreateInfo*)next;
			default: break;
		}
	}
	static VkPipelineRenderingCreateInfo emptyRendInfo = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	return &emptyRendInfo;
}

template <typename T>
static const VkPipelineRobustnessCreateInfo* getRobustnessCreateInfo(const T* pCreateInfo) {
	const VkPipelineRobustnessCreateInfo* pRobustnessInfo = nullptr;
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO:
				pRobustnessInfo = (VkPipelineRobustnessCreateInfo*)next;
				break;
			default:
				break;
		}
	}
	return pRobustnessInfo;
}

// whether this pipeline's shaders get robustBufferAccess2's bounds
// checks, and (mvkPipelineNeedsVertexInputRobustness) whether its vertex fetch gets the
// guard.
//
// The device decides the default: `robustBufferAccess` (the Vulkan 1.0 feature has no
// knob. removed two further sources, the ENABLED `robustBufferAccess2` and `nullDescriptor`,
// the second of which used to force the clamps on whatever else was asked (a null BUFFER descriptor
// was represented as `sizeBytes == 0`, and only the clamps turned that into the zero loads and
// discarded stores Vulkan required of it).
//
// a chained VkPipelineRobustnessCreateInfo then narrows or widens that default for ONE
// pipeline. This device advertises `pipelineRobustness` (the corresponding implementation), so an app that
// enabled it may chain the structure on the pipeline create info or on any of its stages
// (vk.xml: it extends the three pipeline create infos AND VkPipelineShaderStageCreateInfo).  Per
// member, a stage-level value that is not DEVICE_DEFAULT wins over the pipeline-level one, and
// DEVICE_DEFAULT at both levels means the device decides.  The converter has ONE switch for
// storage and uniform buffers and ONE for vertex inputs, so a pipeline whose stages or members
// disagree gets the union: DISABLED turns a switch off only when nothing else asks for it, and
// ROBUST_BUFFER_ACCESS / ROBUST_BUFFER_ACCESS_2 turn it on even when the device enabled nothing.
// Quoted out of validusage.json rather than remembered:
// `VUID-VkPipelineRobustnessCreateInfo-robustBufferAccess2-06931` gates the `_2` value on the
// feature being SUPPORTED, not enabled, so that widening is a legal request that no enabled feature
// announces — ignoring it left such a pipeline unbounded
// on every build before this one).  Over-robust is conformant, so the union errs that way; ignoring
// a DISABLED request was conformant too, and cost +4.7..6.0 percent on a vertex-bound
// synthetic for nothing.  `images` is not read: Metal bounds every texture access itself, so no
// pipeline is less robust for images than it asked.
static bool mvkRobustBehaviorOn(VkPipelineRobustnessBufferBehavior stageLevel,
								VkPipelineRobustnessBufferBehavior pipelineLevel,
								bool deviceDefault) {
	auto b = (stageLevel != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT) ? stageLevel : pipelineLevel;
	switch (b) {
		case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED:               return false;
		case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS:   return true;
		case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2: return true;
		default:                                                            return deviceDefault;
	}
}

enum class MVKRobustnessMember { Buffers, VertexInputs };

// The union over `stageCount` stages of one member's resolved request.  With no structure chained
// anywhere, or under the fault-injection knob, this is exactly the device's default.
static bool mvkPipelineRobustnessResolves(MVKPipeline* pipeline, MVKRobustnessMember member,
										  const VkPipelineRobustnessCreateInfo* pPipelineInfo,
										  const VkPipelineShaderStageCreateInfo* pStages, uint32_t stageCount) {
	// ONE definition, on the device (MVKDevice:robustBufferAccessByDefault), which incorporates
	// MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS for the v1 robustBufferAccess default.  Explicit
	// per-pipeline VkPipelineRobustnessCreateInfo overrides (ROBUST_BUFFER_ACCESS[_2] or DISABLED)
	// are always honored regardless of the global opt-in unless the test knob ignores them.
	bool deviceDefault = pipeline->getDevice()->robustBufferAccessByDefault();
	if (false) { return deviceDefault; }	// the fault-injection knob
	static const VkPipelineRobustnessCreateInfo kAllDefault = { VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO };
	const VkPipelineRobustnessCreateInfo& pipe = pPipelineInfo ? *pPipelineInfo : kAllDefault;
	auto on = [&](const VkPipelineRobustnessCreateInfo& stage) {
		if (member == MVKRobustnessMember::VertexInputs) {
			return mvkRobustBehaviorOn(stage.vertexInputs, pipe.vertexInputs, deviceDefault);
		}
		return mvkRobustBehaviorOn(stage.storageBuffers, pipe.storageBuffers, deviceDefault) ||
			   mvkRobustBehaviorOn(stage.uniformBuffers, pipe.uniformBuffers, deviceDefault);
	};
	if (stageCount == 0) { return on(kAllDefault); }
	bool needs = false;
	for (uint32_t i = 0; i < stageCount; i++) {
		const VkPipelineRobustnessCreateInfo* pStageInfo = getRobustnessCreateInfo(&pStages[i]);
		needs |= on(pStageInfo ? *pStageInfo : kAllDefault);
	}
	return needs;
}

static bool mvkPipelineNeedsRobustBufferAccess(MVKPipeline* pipeline,
											   const VkPipelineRobustnessCreateInfo* pPipelineInfo,
											   const VkPipelineShaderStageCreateInfo* pStages, uint32_t stageCount) {
	if (false) { return false; }			// the regression fault-injection knob
	return mvkPipelineRobustnessResolves(pipeline, MVKRobustnessMember::Buffers, pPipelineInfo, pStages, stageCount);
}

static inline MTLPrimitiveTopologyClass mvkMTLPrimitiveTopologyClassFromMTLPrimitiveType(MTLPrimitiveType primType) {
	switch (primType) {
		case MTLPrimitiveTypePoint:
			return MTLPrimitiveTopologyClassPoint;
		case MTLPrimitiveTypeLine:
		case MTLPrimitiveTypeLineStrip:
			return MTLPrimitiveTopologyClassLine;
		case MTLPrimitiveTypeTriangle:
		case MTLPrimitiveTypeTriangleStrip:
			return MTLPrimitiveTopologyClassTriangle;
		default:
			return MTLPrimitiveTopologyClassUnspecified;
	}
}

MTLPrimitiveType MVKGraphicsPipeline::getEffectiveOutputPrimitiveType(const MVKVulkanGraphicsCommandEncoderState& vk) const {
	if (_rasterOutputTopology != VK_PRIMITIVE_TOPOLOGY_MAX_ENUM &&
		(_isMeshShaderPipeline || !false)) {
		switch (_rasterOutputTopology) {
			case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return MTLPrimitiveTypePoint;
			case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:      return MTLPrimitiveTypeLine;
			case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return MTLPrimitiveTypeLineStrip;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:  return MTLPrimitiveTypeTriangle;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return MTLPrimitiveTypeTriangleStrip;
			default: break;
		}
	}
	return _dynamicStateFlags.has(MVKRenderStateFlag::PrimitiveTopology)
		? static_cast<MTLPrimitiveType>(vk._renderState.primitiveType)
		: static_cast<MTLPrimitiveType>(_staticStateData.primitiveType);
}

MTLPrimitiveTopologyClass MVKGraphicsPipeline::getEffectiveOutputTopologyClass(const MVKVulkanGraphicsCommandEncoderState& vk) const {
	if (_outputPrimitiveTopologyClass != MTLPrimitiveTopologyClassUnspecified &&
		(_isMeshShaderPipeline || !false)) {
		return _outputPrimitiveTopologyClass;
	}
	return mvkMTLPrimitiveTopologyClassFromMTLPrimitiveType(getEffectiveOutputPrimitiveType(vk));
}

// The vertex guard's half of the same decision.  Only the vertex stage fetches vertex inputs, so
// only its stage-level structure can speak for the `vertexInputs` member.
static bool mvkPipelineNeedsVertexInputRobustness(MVKGraphicsPipeline* pipeline, const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	if (!pCreateInfo || pipeline->isMeshShaderPipeline() || false) { return false; }
	const VkPipelineShaderStageCreateInfo* pVtxStage = nullptr;
	for (uint32_t i = 0; pCreateInfo && i < pCreateInfo->stageCount; i++) {
		if (pCreateInfo->pStages[i].stage == VK_SHADER_STAGE_VERTEX_BIT) { pVtxStage = &pCreateInfo->pStages[i]; break; }
	}
	return mvkPipelineRobustnessResolves(pipeline, MVKRobustnessMember::VertexInputs,
										 pCreateInfo ? getRobustnessCreateInfo(pCreateInfo) : nullptr,
										 pVtxStage, pVtxStage ? 1 : 0);
}

template <typename T>
static void warnIfUnsupportedRobustnessEnabled(MVKPipeline* pipeline, const T* pCreateInfo) {
	if (!pCreateInfo || pipeline->isAppleGPU()) return;

	const VkPipelineRobustnessCreateInfo* pRobustnessInfo = getRobustnessCreateInfo(pCreateInfo);
	if (!pRobustnessInfo) return;

	if (pRobustnessInfo->storageBuffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS ||
		pRobustnessInfo->uniformBuffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS ||
		pRobustnessInfo->vertexInputs == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS ||
		pRobustnessInfo->images == VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS) {
		pipeline->reportWarning(VK_ERROR_FEATURE_NOT_PRESENT, "Non-Apple GPUs do not fully support robustness.");
	}
}

static MVKShaderModule* getOrCreateShaderModule(MVKPipeline* pipeline, MVKDevice* device, const VkPipelineShaderStageCreateInfo* pCreateInfo, bool& ownsModule);
[[maybe_unused]] static MVKShaderModule* getOrCreateShaderModule(MVKDevice* device, const VkPipelineShaderStageCreateInfo* pCreateInfo, bool& ownsModule) {
	return getOrCreateShaderModule(nullptr, device, pCreateInfo, ownsModule);
}
static MVKShaderModule* getOrCreateShaderModule(MVKPipeline* pipeline, MVKDevice* device,
                                                const VkPipelineShaderStageCreateInfo* pCreateInfo,
                                                bool& ownsShaderModule) {
	if (pCreateInfo && pCreateInfo->module == VK_NULL_HANDLE) {
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: {
					ownsShaderModule = true;
					MVKShaderModule* mod = new MVKShaderModule(device, (VkShaderModuleCreateInfo*)next);
					if (pipeline && mod && !mod->wasConfigurationSuccessful()) {
						pipeline->setConfigurationResult(mod->getConfigurationResult());
					}
					return mod;
				}
				default:
					break;
			}
		}
	}
	ownsShaderModule = false;
	return pCreateInfo ? (MVKShaderModule*)pCreateInfo->module : nullptr;
}

static MVKRenderStateFlags getRenderStateFlags(VkDynamicState vk) {
	switch (vk) {
		case VK_DYNAMIC_STATE_BLEND_CONSTANTS:             return MVKRenderStateFlag::BlendConstants;
		case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:    return MVKRenderStateFlag::ColorBlend;
		case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:      return MVKRenderStateFlag::ColorBlendEnable;
		case VK_DYNAMIC_STATE_CULL_MODE:                   return MVKRenderStateFlag::CullMode;
		case VK_DYNAMIC_STATE_DEPTH_BIAS:                  return MVKRenderStateFlag::DepthBias;
		case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:           return MVKRenderStateFlag::DepthBiasEnable;
		case VK_DYNAMIC_STATE_DEPTH_BOUNDS:                return MVKRenderStateFlag::DepthBounds;
		case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:    return MVKRenderStateFlag::DepthBoundsTestEnable;
		case VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT:      return MVKRenderStateFlag::DepthClipEnable;
		case VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT:       return MVKRenderStateFlag::DepthClipEnable;
		case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:            return MVKRenderStateFlag::DepthCompareOp;
		case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:           return MVKRenderStateFlag::DepthTestEnable;
		case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:          return MVKRenderStateFlag::DepthWriteEnable;
		case VK_DYNAMIC_STATE_FRONT_FACE:                  return MVKRenderStateFlag::FrontFace;
		case VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT: return MVKRenderStateFlag::LineRasterizationMode;
		case VK_DYNAMIC_STATE_LINE_WIDTH:                  return MVKRenderStateFlag::LineWidth;
		case VK_DYNAMIC_STATE_LOGIC_OP_EXT:                return MVKRenderStateFlag::LogicOp;
		case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:         return MVKRenderStateFlag::LogicOpEnable;
		case VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT:    return MVKRenderStateFlag::PatchControlPoints;
		case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:            return MVKRenderStateFlag::PolygonMode;
		case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:    return MVKRenderStateFlag::PrimitiveRestartEnable;
		case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:          return MVKRenderStateFlag::PrimitiveTopology;
		case VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT:   return MVKRenderStateFlag::ProvokingVertexMode;
		case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:   return MVKRenderStateFlag::RasterizerDiscardEnable;
		case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT:        return MVKRenderStateFlag::SampleLocations;
		case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT: return MVKRenderStateFlag::SampleLocationsEnable;
		case VK_DYNAMIC_STATE_SCISSOR:                     return MVKRenderStateFlag::Scissors;
		case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:          return MVKRenderStateFlag::Scissors;
		case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:        return MVKRenderStateFlag::StencilCompareMask;
		case VK_DYNAMIC_STATE_STENCIL_OP:                  return MVKRenderStateFlag::StencilOp;
		case VK_DYNAMIC_STATE_STENCIL_REFERENCE:           return MVKRenderStateFlag::StencilReference;
		case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:         return MVKRenderStateFlag::StencilTestEnable;
		case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:          return MVKRenderStateFlag::StencilWriteMask;
		case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE: return MVKRenderStateFlag::VertexStride;
		case VK_DYNAMIC_STATE_VIEWPORT:                    return MVKRenderStateFlag::Viewports;
		case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:         return MVKRenderStateFlag::Viewports;
		default:                                           return {};
	}
}

static void loadStencil(MVKMTLStencilDescriptorData& mtl, const VkStencilOpState& vk) {
	mtl.readMask = vk.compareMask;
	mtl.writeMask = vk.writeMask;
	mtl.op.stencilCompareFunction = mvkMTLCompareFunctionFromVkCompareOp(vk.compareOp);
	mtl.op.stencilFailureOperation = mvkMTLStencilOperationFromVkStencilOp(vk.failOp);
	mtl.op.depthFailureOperation = mvkMTLStencilOperationFromVkStencilOp(vk.depthFailOp);
	mtl.op.depthStencilPassOperation = mvkMTLStencilOperationFromVkStencilOp(vk.passOp);
}

static bool usesConstantColor(VkBlendFactor factor) {
	switch (factor) {
		case VK_BLEND_FACTOR_CONSTANT_COLOR:
		case VK_BLEND_FACTOR_CONSTANT_ALPHA:
		case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
		case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
			return true;
		default:
			return false;
	}
}

static bool usesConstantColor(MVKRenderStateFlags dynamic, const VkPipelineColorBlendStateCreateInfo* info) {
	if (dynamic.has(MVKRenderStateFlag::ColorBlend))
		return true;
	for (const auto& attachment : MVKArrayRef(info->pAttachments, info->attachmentCount)) {
		if (usesConstantColor(attachment.srcColorBlendFactor)) return true;
		if (usesConstantColor(attachment.dstColorBlendFactor)) return true;
		if (usesConstantColor(attachment.srcAlphaBlendFactor)) return true;
		if (usesConstantColor(attachment.dstAlphaBlendFactor)) return true;
	}
	return false;
}

MVKGraphicsPipeline::MVKGraphicsPipeline(MVKDevice* device,
										 MVKPipelineCache* pipelineCache,
										 MVKPipeline* parent,
										 const VkGraphicsPipelineCreateInfo* pCreateInfo) :
	MVKPipeline(device, pipelineCache, (MVKPipelineLayout*)pCreateInfo->layout, getPipelineCreateFlags(pCreateInfo), parent)
{
	struct ConstructorExitGuard {
		MVKGraphicsPipeline* self;
		~ConstructorExitGuard() { (void)self; }
	} exitGuard{this};

	// Extract dynamic state first, as it can affect many configurations.
	initDynamicState(pCreateInfo);

	const VkPipelineCreationFeedbackCreateInfo* pFeedbackInfo = nullptr;
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO:
				pFeedbackInfo = (VkPipelineCreationFeedbackCreateInfo*)next;
				break;
			default:
				break;
		}
	}

	// Initialize feedback. The VALID bit must be initialized, either set or cleared.
	// We'll set the VALID bits later, after successful compilation.
	VkPipelineCreationFeedback* pPipelineFB = nullptr;
	if (pFeedbackInfo) {
		pPipelineFB = pFeedbackInfo->pPipelineCreationFeedback;
		// n.b. Do *NOT* use mvkClear(). That would also clear the sType and pNext fields.
		if (pPipelineFB) {
			pPipelineFB->flags = 0;
			pPipelineFB->duration = 0;
		}
		if (pFeedbackInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t i = 0; i < pFeedbackInfo->pipelineStageCreationFeedbackCount; ++i) {
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].flags = 0;
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].duration = 0;
			}
		}
	}

	// Get the shader stages once, upfront, so stage classification and early combination checks
	// run before topology/rasterization state inspection or device registration.
	const VkPipelineShaderStageCreateInfo* pVertexSS = nullptr;
	const VkPipelineShaderStageCreateInfo* pTessCtlSS = nullptr;
	const VkPipelineShaderStageCreateInfo* pTessEvalSS = nullptr;
	const VkPipelineShaderStageCreateInfo* pGeometrySS = nullptr;
	const VkPipelineShaderStageCreateInfo* pFragmentSS = nullptr;
	const VkPipelineShaderStageCreateInfo* pTaskSS = nullptr;	// Mesh shader: VK_EXT_mesh_shader (task/object stage)
	const VkPipelineShaderStageCreateInfo* pMeshSS = nullptr;	// Mesh shader: VK_EXT_mesh_shader (mesh stage)
	VkPipelineCreationFeedback* pVertexFB = nullptr;
	VkPipelineCreationFeedback* pTessCtlFB = nullptr;
	VkPipelineCreationFeedback* pTessEvalFB = nullptr;
	VkPipelineCreationFeedback* pGeometryFB = nullptr;
	VkPipelineCreationFeedback* pFragmentFB = nullptr;
	VkPipelineCreationFeedback* pTaskFB = nullptr;
	VkPipelineCreationFeedback* pMeshFB = nullptr;
	for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
		const auto* pSS = &pCreateInfo->pStages[i];
		switch (pSS->stage) {
			case VK_SHADER_STAGE_VERTEX_BIT:
				pVertexSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pVertexFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
				pTessCtlSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pTessCtlFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
				pTessEvalSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pTessEvalFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_GEOMETRY_BIT:
				pGeometrySS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pGeometryFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_FRAGMENT_BIT:
				pFragmentSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pFragmentFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_TASK_BIT_EXT:
				pTaskSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pTaskFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			case VK_SHADER_STAGE_MESH_BIT_EXT:
				pMeshSS = pSS;
				if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && i < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
					pMeshFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[i];
				}
				break;
			default:
				break;
		}
	}

	const VkPipelineRenderingCreateInfo* pRendInfo = getRenderingCreateInfo(pCreateInfo);

	// Emulated geometry shader: a geometry pipeline is emulated as a VS-as-compute feeder + a Metal mesh
	// stage (the GS lowered by the GS->mesh transform). Combinations the emulation cannot
	// express are rejected up front with a structured error — never garbage.
	_isGeometryPipeline = (pGeometrySS != nullptr);
	_isMeshShaderPipeline = (pMeshSS != nullptr);
	_hasTaskStage = (pTaskSS != nullptr);
	// T1.4 (VUID-VkGraphicsPipelineCreateInfo-pStages-02095): mesh/task stages are mutually
	// exclusive with vertex/tessellation/geometry stages. Reject before registering or inspecting IA/VI.
	if ((_isMeshShaderPipeline || _hasTaskStage) &&
		(pVertexSS || pTessCtlSS || pTessEvalSS || pGeometrySS)) {
		_hasValidMTLPipelineStates = false;
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "Mesh and task shader stages cannot be combined with vertex, tessellation, or geometry shader stages (VUID-VkGraphicsPipelineCreateInfo-pStages-02095)."));
		return;
	}
	if (_isGeometryPipeline) {
		if (pTessCtlSS || pTessEvalSS) {
			_hasValidMTLPipelineStates = false;
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Geometry shaders combined with tessellation are not supported by this geometry-shader emulation."));
			return;
		}
		if (mvkIsMultiview(pRendInfo->viewMask)) {
			_hasValidMTLPipelineStates = false;
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Geometry shaders combined with multiview rendering are not supported by this geometry-shader emulation."));
			return;
		}
	}

	// Mesh shader (VK_EXT_mesh_shader): a mesh pipeline is ONE MTLMeshRenderPipelineDescriptor
	// ({object,}mesh,fragment). A mesh pipeline can never carry vertex/tess/geometry stages
	// (API-static), so the Vertex/Geometry stage slots are free for the task/mesh stages.
	// Combinations the Metal mesh stage cannot express are structured rejects (never garbage).
	if (_isMeshShaderPipeline) {
		if (!getEnabledMeshShaderFeatures().meshShader) {
			_hasValidMTLPipelineStates = false;
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT,
											   "Mesh shader pipelines require VkPhysicalDeviceMeshShaderFeaturesEXT::meshShader to be enabled (VUID-VkPipelineShaderStageCreateInfo-stage-02091)."));
			return;
		}
		if (_hasTaskStage && !getEnabledMeshShaderFeatures().taskShader) {
			_hasValidMTLPipelineStates = false;
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT,
											   "Task shader pipelines require VkPhysicalDeviceMeshShaderFeaturesEXT::taskShader to be enabled (VUID-VkPipelineShaderStageCreateInfo-stage-02092)."));
			return;
		}
		if (mvkIsMultiview(pRendInfo->viewMask)) {
			_hasValidMTLPipelineStates = false;
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Mesh shaders combined with multiview rendering are not supported (multiviewMeshShader is not enabled)."));
			return;
		}
	} else if (_hasTaskStage) {
		// A task stage without a mesh stage is invalid Vulkan; reject defensively rather than crash.
		_hasValidMTLPipelineStates = false;
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "A task shader requires a mesh shader in the same pipeline."));
		return;
	}

	if (isAnyMeshRasterPipeline()) {
		_device->registerObjectMeshPipeline();
		_registeredObjectMeshPipeline = true;
	}

	auto extractStageSPIRV = [](const VkPipelineShaderStageCreateInfo* pSS,
								MVKScopedModuleSPIRV& scopedSPV,
								const uint32_t*& outCode,
								size_t& outWords) {
		outCode = nullptr;
		outWords = 0;
		if (!pSS) { return; }
		if (pSS->module != VK_NULL_HANDLE) {
			const auto& spv = scopedSPV.get();
			outCode = spv.data();
			outWords = spv.size();
		} else {
			for (const auto* next = (VkBaseInStructure*)pSS->pNext; next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
					auto* pModInfo = (const VkShaderModuleCreateInfo*)next;
					outCode = pModInfo->pCode;
					outWords = pModInfo->codeSize / 4;
					break;
				}
			}
		}
	};

	_primitiveTopologyClass = MTLPrimitiveTopologyClassUnspecified;
	if (_isMeshShaderPipeline) {
		// Mesh shader: an app-mesh pipeline has no input-assembly topology (VUID-02097:
		// pInputAssemblyState is ignored and may be an unmapped/garbage non-null pointer).
		// Reflect output topology from the mesh module and strip IA-only dynamic states.
		const uint32_t* code = nullptr;
		size_t wordCount = 0;
		MVKScopedModuleSPIRV meshSPV(pMeshSS->module != VK_NULL_HANDLE ? (MVKShaderModule*)pMeshSS->module : nullptr);
		extractStageSPIRV(pMeshSS, meshSPV, code, wordCount);
		spv::ExecutionMode meshTopo;
		if (mvk::getMeshOutputTopology(code, wordCount, pMeshSS->pName ? pMeshSS->pName : "", meshTopo)) {
			switch (meshTopo) {
				case spv::ExecutionModeOutputTrianglesEXT: _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
				case spv::ExecutionModeOutputLinesEXT:     _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
				default:                                   _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
			}
		}
		_outputPrimitiveTopologyClass = hasFixedRasterOutputTopology()
			? mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopology(_rasterOutputTopology)
			: MTLPrimitiveTopologyClassPoint;
		_primitiveTopologyClass = _outputPrimitiveTopologyClass;
		_dynamicStateFlags.removeAll({ MVKRenderStateFlag::PrimitiveTopology,
									   MVKRenderStateFlag::PrimitiveRestartEnable,
									   MVKRenderStateFlag::PatchControlPoints,
									   MVKRenderStateFlag::VertexStride });
	} else {
		// Reflect post-pre-rasterization output topology from GS or TessEval before
		// _primitiveTopologyClass / _isRasterizing / state pruning read it, keeping
		// _vkPrimitiveTopology untouched for IA input validation.
		if (_isGeometryPipeline && pGeometrySS) {
			const uint32_t* code = nullptr;
			size_t wordCount = 0;
			MVKScopedModuleSPIRV gsSPV(pGeometrySS->module != VK_NULL_HANDLE ? (MVKShaderModule*)pGeometrySS->module : nullptr);
			extractStageSPIRV(pGeometrySS, gsSPV, code, wordCount);
			const char* epName = pGeometrySS->pName ? pGeometrySS->pName : "";
			spv::ExecutionMode gsTopo;
			if (mvk::getGeometryOutputTopology(code, wordCount, epName, gsTopo)) {
				switch (gsTopo) {
					case spv::ExecutionModeOutputTriangleStrip: _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
					case spv::ExecutionModeOutputLineStrip:     _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
					case spv::ExecutionModeOutputPoints:        _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
					default: break;
				}
			}
			// reflect ExecutionModeXfb before initReservedVertexAttributeBufferCount so
			// non-XFB GS reserves 2 top slots (29..30) instead of 8 (23..30), freeing +6 direct slots.
			// Fail-safe to 8 when SPIR-V is unavailable (direct MSL).
			_gsHasXfb = (!code || wordCount == 0)
				? true
				: mvk::hasExecutionMode(code, wordCount, spv::ExecutionModelGeometry, epName, spv::ExecutionModeXfb);
		} else if (pTessEvalSS || pTessCtlSS) {
			// Vulkan §23.2 permits PointMode and the tessellation domain on either TCS or TES;
			// scan both stages so PointMode on either stage takes precedence over domain.
			bool tessPointMode = false;
			spv::ExecutionMode tessDomain = spv::ExecutionModeMax;
			auto scanTessStage = [&](const VkPipelineShaderStageCreateInfo* pStage, spv::ExecutionModel model) {
				if (!pStage) { return; }
				const uint32_t* code = nullptr;
				size_t wordCount = 0;
				MVKScopedModuleSPIRV spv(pStage->module != VK_NULL_HANDLE ? (MVKShaderModule*)pStage->module : nullptr);
				extractStageSPIRV(pStage, spv, code, wordCount);
				spv::ExecutionMode mode;
				if (mvk::getTessStageOutputTopology(code, wordCount, model, pStage->pName ? pStage->pName : "", mode)) {
					if (mode == spv::ExecutionModePointMode) {
						tessPointMode = true;
					} else if (tessDomain == spv::ExecutionModeMax) {
						tessDomain = mode;
					}
				}
			};
			scanTessStage(pTessEvalSS, spv::ExecutionModelTessellationEvaluation);
			scanTessStage(pTessCtlSS, spv::ExecutionModelTessellationControl);
			if (tessPointMode) {
				_rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
			} else if (tessDomain != spv::ExecutionModeMax) {
				switch (tessDomain) {
					case spv::ExecutionModeIsolines:  _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
					case spv::ExecutionModeTriangles:
					case spv::ExecutionModeQuads:     _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
					default: break;
				}
			}
		}
		if (hasFixedRasterOutputTopology()) {
			_outputPrimitiveTopologyClass = mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopology(_rasterOutputTopology);
		}
		if (!false && hasFixedRasterOutputTopology()) {
			_primitiveTopologyClass = _outputPrimitiveTopologyClass;
		} else if (pCreateInfo->pInputAssemblyState) {
			_primitiveTopologyClass = mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopology(pCreateInfo->pInputAssemblyState->topology);
		}
	}
	// Static POINT fill switches the draw primitive to points on the vertex path — impossible
	// for a mesh or emulated-GS draw (the topology is baked into the mesh function), so those
	// pipelines keep their reflected class and bindState degrades the fill to Lines with a warning.
	if (!_dynamicStateFlags.has(MVKRenderStateFlag::PolygonMode) && pCreateInfo->pRasterizationState->polygonMode == VK_POLYGON_MODE_POINT &&
		!isAnyMeshRasterPipeline())
		_primitiveTopologyClass = MTLPrimitiveTopologyClassPoint;

	// Determine rasterization early, as various other structs are validated and interpreted in this context.
	_isRasterizing = !isRasterizationDisabled(pCreateInfo);
	_isRasterizingColor = _isRasterizing && mvkHasColorAttachments(pRendInfo);
	populateRenderingAttachmentInfo(pCreateInfo);

	warnIfUnsupportedRobustnessEnabled(this, pCreateInfo);

	_vertexModule = getOrCreateShaderModule(this, device, pVertexSS, _ownsVertexModule);
	_tessCtlModule = getOrCreateShaderModule(this, device, pTessCtlSS, _ownsTessCtlModule);
	_tessEvalModule = getOrCreateShaderModule(this, device, pTessEvalSS, _ownsTessEvalModule);
	_geometryModule = getOrCreateShaderModule(this, device, pGeometrySS, _ownsGeometryModule);
	_fragmentModule = getOrCreateShaderModule(this, device, pFragmentSS, _ownsFragmentModule);
	_taskModule = getOrCreateShaderModule(this, device, pTaskSS, _ownsTaskModule);
	_meshModule = getOrCreateShaderModule(this, device, pMeshSS, _ownsMeshModule);
	if (!wasConfigurationSuccessful()) {
		_hasValidMTLPipelineStates = false;
		return;
	}
	// Phase 2 (VK_KHR_dynamic_rendering_local_read): if VkRenderingInputAttachmentIndexInfo omitted
	// pColorAttachmentInputIndices (default identity mapping per Vulkan spec), only populate
	// fbFetchSlotMap.subpassInputs when the fragment SPIR-V actually declares DimSubpassData so
	// standard dynamic-rendering pipelines keep canonical identity shader-cache keys (0% duplication).
	// Uses MVKShaderModule::hasSubpassInput() precomputed once at module creation (lock-free, zero LZFSE decompress).
	if (!pCreateInfo->renderPass &&
		_fbFetchSnapshot.usesLocalReadAttIdxOrder &&
		!_hasExplicitColorAttachmentInputIndices &&
		_fragmentModule &&
		_fragmentModule->hasSubpassInput()) {
		MVKPixelFormats* pixFmts = getPixelFormats();
		for (uint32_t attIdx = 0; attIdx < _fbFetchSnapshot.unifiedColorSlotCount; ++attIdx) {
			VkFormat fmt = _fbFetchSnapshot.unifiedColorFormats[attIdx];
			if (fmt != VK_FORMAT_UNDEFINED) {
				MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(fmt);
				if (mtlFmt != MTLPixelFormatInvalid && !pixFmts->isDepthFormat(mtlFmt) && !pixFmts->isStencilFormat(mtlFmt)) {
					if (_fbFetchSnapshot.fbFetchSlotMap.subpassInputCount < kMVKMaxColorAttachmentCount) {
						_fbFetchSnapshot.fbFetchSlotMap.subpassInputs[_fbFetchSnapshot.fbFetchSlotMap.subpassInputCount++] = {
							static_cast<uint8_t>(attIdx), static_cast<uint8_t>(attIdx)
						};
					}
				}
			}
		}
	}

	warnIfUnsupportedRobustnessEnabled(this, pVertexSS);
	warnIfUnsupportedRobustnessEnabled(this, pTessCtlSS);
	warnIfUnsupportedRobustnessEnabled(this, pTessEvalSS);
	warnIfUnsupportedRobustnessEnabled(this, pGeometrySS);
	warnIfUnsupportedRobustnessEnabled(this, pFragmentSS);
	warnIfUnsupportedRobustnessEnabled(this, pTaskSS);
	warnIfUnsupportedRobustnessEnabled(this, pMeshSS);

	// Get the tessellation parameters from the shaders.
	SPIRVTessReflectionData reflectData;
	std::string reflectErrorLog;
	if (pTessCtlSS && pTessEvalSS) {
		_isTessellationPipeline = true;

		if (!_tessCtlModule || !_tessEvalModule) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Tessellation shader stage is missing a shader module."));
			return;
		}
		MVKScopedModuleSPIRV tcSPV(_tessCtlModule);
		MVKScopedModuleSPIRV teSPV(_tessEvalModule);
		if (!getTessReflectionData(tcSPV.get(), pTessCtlSS->pName, teSPV.get(), pTessEvalSS->pName, reflectData, reflectErrorLog) ) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to reflect tessellation shaders: %s", reflectErrorLog.c_str()));
			return;
		}
		// Unfortunately, we can't support line tessellation at this time.
		if (reflectData.patchKind == spv::ExecutionModeIsolines) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Metal does not support isoline tessellation."));
			return;
		}
	}

	// Transform feedback tier A: a vertex shader declaring the Xfb execution mode captures its outputs to
	// the bound transform-feedback buffers. Metal has no stream-out stage, so the VS is run as
	// compute — the same VS-as-compute machinery the tessellation vertex stage and the GS feeder
	// use — with the capture stores emitted by SPIRV-Cross. Shapes tier A cannot express are
	// rejected up front with a structured error, never garbage.
	// Per VUID-VkGraphicsPipelineCreateInfo-pStages-02317/02318, ExecutionMode Xfb is only active
	// on the last pre-rasterization stage; ignore dead VS Xfb when GS or Tessellation is present.
	if (pVertexSS) {
		if (!_vertexModule) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Vertex shader stage is missing a shader module."));
			return;
		}
		MVKScopedModuleSPIRV vtxSPV(_vertexModule);
		if (!_isGeometryPipeline && !_isTessellationPipeline) {
			std::string xfbErrorLog;
			if ( !getShaderXfbCapture(vtxSPV.get(), spv::ExecutionModelVertex, pVertexSS->pName,
									  _isXfbPipeline, _xfbStrides, kMVKMaxTransformFeedbackBuffers, xfbErrorLog) ) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to reflect vertex shader transform-feedback state: %s", xfbErrorLog.c_str()));
				return;
			}
		} else if (mvk::hasExecutionMode(vtxSPV.get().data(), vtxSPV.get().size(),
										 spv::ExecutionModelVertex,
										 pVertexSS->pName ? pVertexSS->pName : "",
										 spv::ExecutionModeXfb)) {
			reportWarning(VK_ERROR_FEATURE_NOT_PRESENT,
						  "Vertex shader declares ExecutionMode Xfb in a pipeline with tessellation or geometry stages (VUID-VkGraphicsPipelineCreateInfo-pStages-02317/02318); ignoring dead VS Xfb capture.");
		}
	}
	// Transform feedback: a tessellation-evaluation shader can carry the Xfb execution mode
	// (D3D11 DS->SO). Metal's fixed-function tessellator does not expose its primitive
	// enumeration, so a conformant tese capture would need software re-tessellation — a
	// documented gap (not supported natively on Metal). Record the fact here; the DRAW paths
	// structured-reject capture-ACTIVE draws (a create-and-rasterize-only pipeline stays legal),
	// replacing the previous SILENT no-capture whose counters read plausibly.
	if (pTessEvalSS) {
		if (!_tessEvalModule) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Tessellation evaluation shader stage is missing a shader module."));
			return;
		}
		std::string teseXfbErrorLog;
		uint32_t teseXfbStrides[kMVKMaxTransformFeedbackBuffers];
		MVKScopedModuleSPIRV teSPV(_tessEvalModule);
		if ( !getShaderXfbCapture(teSPV.get(), spv::ExecutionModelTessellationEvaluation, pTessEvalSS->pName,
								  _teseCarriesXfb, teseXfbStrides, kMVKMaxTransformFeedbackBuffers, teseXfbErrorLog) ) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to reflect tessellation-evaluation shader transform-feedback state: %s", teseXfbErrorLog.c_str()));
			return;
		}
	}
	if (_isXfbPipeline) {
		if (_isTessellationPipeline || _isGeometryPipeline) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Transform feedback combined with tessellation or geometry shaders is not supported by this transform-feedback emulation."));
			return;
		}
		if (_dynamicStateFlags.has(MVKRenderStateFlag::RasterizerDiscardEnable)) {
			// A dynamic VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE leaves _isRasterizing true (the
			// discard cannot be proven at creation), so whether the draw captures only (tier A) or
			// captures AND rasterizes (tier B) cannot be classified here — and the two build
			// different pipeline-state sets. Refuse rather than guess.
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Transform feedback with a dynamic rasterizerDiscardEnable is not supported by this transform-feedback emulation; set it statically."));
			return;
		}
		// A statically-rasterizing xfb pipeline (tier B) captures AND rasterizes: the VS-as-compute
		// capture pass runs, then a normal render pipeline rasterizes the same geometry. _isRasterizing
		// drives building the render pipeline alongside the capture pass below.
		if (mvkIsMultiview(getRenderingCreateInfo(pCreateInfo)->viewMask)) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Transform feedback combined with multiview rendering is not supported by this transform-feedback emulation."));
			return;
		}
	}

	// Tessellation - must ignore allowed bad pTessellationState pointer if not tess pipeline
	_outputControlPointCount = reflectData.numControlPoints;
	if (_isTessellationPipeline && pCreateInfo->pTessellationState)
		_staticStateData.patchControlPoints = pCreateInfo->pTessellationState->patchControlPoints;

	if (const VkPipelineRasterizationStateCreateInfo* rs = pCreateInfo->pRasterizationState) {
		_staticStateData.enable.set(MVKRenderStateEnableFlag::DepthClamp, rs->depthClampEnable);
		_staticStateData.enable.set(MVKRenderStateEnableFlag::DepthBias, rs->depthBiasEnable);
		_staticStateData.setCullMode(rs->cullMode);
		_staticStateData.setFrontFace(rs->frontFace);
		_staticStateData.setPolygonMode(rs->polygonMode);
		_staticStateData.depthBias.depthBiasClamp = rs->depthBiasClamp;
		_staticStateData.depthBias.depthBiasSlopeFactor = rs->depthBiasSlopeFactor;
		_staticStateData.depthBias.depthBiasConstantFactor = rs->depthBiasConstantFactor;
		_staticStateData.lineWidth = rs->lineWidth;
		if (const auto* line = mvkFindStructInChain<VkPipelineRasterizationLineStateCreateInfo>(rs, VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO)) {
			_staticStateData.setLineRasterizationMode(line->lineRasterizationMode);
		}
#if MVK_USE_METAL_PRIVATE_API
		if (const auto* provokingVertex = mvkFindStructInChain<VkPipelineRasterizationProvokingVertexStateCreateInfoEXT>(rs, VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT)) {
			_staticStateData.provokingVertexMode = mvkMTLProvokingVertexModeFromVkProvokingVertexMode(provokingVertex->provokingVertexMode);
		}
#endif
	}

	bool isRasterizingDepthStencil = _isRasterizing && (pRendInfo->depthAttachmentFormat || pRendInfo->stencilAttachmentFormat);
	if (const VkPipelineDepthStencilStateCreateInfo* ds = isRasterizingDepthStencil ? pCreateInfo->pDepthStencilState : nullptr) {
		_staticStateData.enable.set(MVKRenderStateEnableFlag::DepthTest, ds->depthTestEnable);
		_staticStateData.enable.set(MVKRenderStateEnableFlag::DepthBoundsTest, ds->depthBoundsTestEnable);
		_staticStateData.stencilReference.backFaceValue = ds->back.reference;
		_staticStateData.stencilReference.frontFaceValue = ds->front.reference;
		_staticStateData.depthBounds.minDepthBound = ds->minDepthBounds;
		_staticStateData.depthBounds.maxDepthBound = ds->maxDepthBounds;
		_staticStateData.depthStencil.stencilTestEnabled = ds->stencilTestEnable;
		_staticStateData.depthStencil.depthWriteEnabled = ds->depthWriteEnable;
		_staticStateData.depthStencil.depthCompareFunction = mvkMTLCompareFunctionFromVkCompareOp(ds->depthCompareOp);
		loadStencil(_staticStateData.depthStencil.frontFaceStencilData, ds->front);
		loadStencil(_staticStateData.depthStencil.backFaceStencilData, ds->back);
	}

	// Depth-bounds usage tracking (MVK_DEPTHBOUNDS_OBS_FILE): no-op unless armed. Placed
	// OUTSIDE the `if (ds)` block above so the dynamic declarations are recorded even for a
	// pipeline with no depth/stencil attachment (which skips that block entirely), and
	// before initMTLRenderPipelineState so a pipeline that fails to compile still counts.
	// `isRasterizingDepthStencil` still guards the pDepthStencilState dereference, which the
	// spec allows to be garbage without an attachment.
	mvkDepthBoundsObsNotePipeline((isRasterizingDepthStencil &&
								   pCreateInfo->pDepthStencilState &&
								   pCreateInfo->pDepthStencilState->depthBoundsTestEnable),
								  _dynamicStateFlags.has(MVKRenderStateFlag::DepthBoundsTestEnable),
								  _dynamicStateFlags.has(MVKRenderStateFlag::DepthBounds));

	// Render pipeline state. Do this as early as possible, to fail fast if pipeline requires a fail on cache-miss.
	initMTLRenderPipelineState(pCreateInfo, reflectData, pPipelineFB, pVertexSS, pVertexFB, pTessCtlSS, pTessCtlFB, pTessEvalSS, pTessEvalFB, pGeometrySS, pGeometryFB, pFragmentSS, pFragmentFB, pTaskSS, pTaskFB, pMeshSS, pMeshFB);
	if ( !_hasValidMTLPipelineStates ) { return; }

	// Blending - must ignore allowed bad pColorBlendState pointer if rasterization disabled or no color attachments
	if (_isRasterizingColor && pCreateInfo->pColorBlendState) {
		mvkCopy(_staticStateData.blendConstants.float32, pCreateInfo->pColorBlendState->blendConstants, 4);
	}

	// Topology
	_vkPrimitiveTopology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
	bool primitiveRestart = true; // Always enabled in Metal
	if (_isMeshShaderPipeline) {
		// App-mesh pipelines ignore pInputAssemblyState (VUID-02097); the reflected mesh output
		// topology stands in for the absent IA topology, and primitive restart never applies.
		if (hasFixedRasterOutputTopology())
			_vkPrimitiveTopology = _rasterOutputTopology;
	} else if (pCreateInfo->pInputAssemblyState) {
		_vkPrimitiveTopology = pCreateInfo->pInputAssemblyState->topology;
		primitiveRestart = pCreateInfo->pInputAssemblyState->primitiveRestartEnable;
	}

	_staticStateData.primitiveType = mvkMTLPrimitiveTypeFromVkPrimitiveTopology(_vkPrimitiveTopology);
	_staticStateData.enable.set(MVKRenderStateEnableFlag::PrimitiveRestart, primitiveRestart);

#if MVK_USE_METAL_PRIVATE_API
	if (!getMVKConfig().useMetalPrivateAPI) {
#endif
		// In Metal, primitive restart cannot be disabled, so issue a warning if the app
		// has disabled it statically, or indicates that it might do so dynamically.
		// Just issue a warning here, as it is very likely the app is not actually
		// expecting to use primitive restart at all, and is disabling it "just-in-case".
		// As such, forcing an error here would be unexpected to the app (including CTS).
		// BTW, although Metal docs avoid mentioning it, testing shows that Metal does not support primitive
		// restart for list topologies, meaning VK_EXT_primitive_topology_list_restart cannot be supported.
		if (!_isMeshShaderPipeline &&
			(!primitiveRestart || _dynamicStateFlags.has(MVKRenderStateFlag::PrimitiveRestartEnable)) &&
			 (_vkPrimitiveTopology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
			  _vkPrimitiveTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
			  _vkPrimitiveTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
			  _dynamicStateFlags.has(MVKRenderStateFlag::PrimitiveTopology))) {
			reportWarning(VK_ERROR_FEATURE_NOT_PRESENT, "Metal does not support disabling primitive restart.");
		}
#if MVK_USE_METAL_PRIVATE_API
	}
#endif

	// Must run after _isRasterizing and _dynamicState are populated
	initSampleLocations(pCreateInfo);

	// Viewports and scissors - must ignore allowed bad pViewportState pointer if rasterization is disabled
	if (auto pVPState = _isRasterizing ? pCreateInfo->pViewportState : nullptr) {
		// If viewports are dynamic, ignore them here.
		if (!_dynamicStateFlags.has(MVKRenderStateFlag::Viewports)) {
			uint32_t numViewports = std::min(pVPState->viewportCount, kMVKMaxViewportScissorCount);
			_staticStateData.numViewports = numViewports;
			mvkCopy(_viewports, pVPState->pViewports, numViewports);
		}

		// If scissors are dynamic, ignore them here.
		if (!_dynamicStateFlags.has(MVKRenderStateFlag::Scissors)) {
			uint32_t numScissors = std::min(pVPState->scissorCount, kMVKMaxViewportScissorCount);
			_staticStateData.numScissors = numScissors;
			mvkCopy(_scissors, pVPState->pScissors, numScissors);
		}
	}

	// Remove unneeded state
	MVKRenderStateFlags needed = MVKRenderStateFlags::all();
	if (!_dynamicStateFlags.has(MVKRenderStateFlag::StencilTestEnable) && !_staticStateData.depthStencil.stencilTestEnabled)
		needed.remove(MVKRenderStateFlag::StencilReference);
	if (!_isRasterizingColor || !usesConstantColor(_dynamicStateFlags, pCreateInfo->pColorBlendState))
		needed.remove(MVKRenderStateFlag::BlendConstants);
	if (_primitiveTopologyClass == MTLPrimitiveTopologyClassPoint || _primitiveTopologyClass == MTLPrimitiveTopologyClassLine)
		needed.removeAll({ MVKRenderStateFlag::CullMode, MVKRenderStateFlag::FrontFace });
	if (_primitiveTopologyClass == MTLPrimitiveTopologyClassPoint || _primitiveTopologyClass == MTLPrimitiveTopologyClassTriangle)
		needed.remove(MVKRenderStateFlag::LineWidth);
	if (!_isRasterizing) {
		needed &= {
			MVKRenderStateFlag::PatchControlPoints,
			MVKRenderStateFlag::PrimitiveRestartEnable,
			MVKRenderStateFlag::PrimitiveTopology,
			MVKRenderStateFlag::RasterizerDiscardEnable,
			MVKRenderStateFlag::VertexStride,
		};
	}
	_staticStateFlags = needed.removingAll(_dynamicStateFlags);
	_dynamicStateFlags &= needed;

	for (uint32_t stage = kMVKShaderStageVertex; stage < std::size(_stageResources); stage++) {
		if (!_stageResources[stage].usesStageDirectBind) {
			_stageResources[stage].implicitBuffers.ids[MVKImplicitBuffer::PushConstant] = _layout->getPushConstantResourceIndex(static_cast<MVKShaderStage>(stage));
		}
	}
}

// This is executed first during pipeline creation. Do not depend on any internal state here.
void MVKGraphicsPipeline::initDynamicState(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	const auto* pDS = pCreateInfo->pDynamicState;
	if ( !pDS ) { return; }

	for (VkDynamicState s : MVKArrayRef(pDS->pDynamicStates, pDS->dynamicStateCount))
		_dynamicStateFlags |= getRenderStateFlags(s);

	// Some dynamic states have other restrictions
	if (_dynamicStateFlags.has(MVKRenderStateFlag::VertexStride)) {
		if ( !getMetalFeatures().dynamicVertexStride ) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "This device and platform does not support VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE (macOS 14.0 or iOS/tvOS 17.0, plus either Apple4 or Mac2 GPU)."));
			_dynamicStateFlags.remove(MVKRenderStateFlag::VertexStride);
		}
	}
}

static inline bool mvkBlendFactorUsesDualSource(VkBlendFactor factor) {
	switch (factor) {
		case VK_BLEND_FACTOR_SRC1_COLOR:
		case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR:
		case VK_BLEND_FACTOR_SRC1_ALPHA:
		case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA:
			return true;
		default:
			return false;
	}
}

void MVKGraphicsPipeline::populateRenderingAttachmentInfo(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	const uint32_t* pColorAttLocs = nullptr;
	uint32_t colorAttLocCnt = 0;
	const uint32_t* pColorAttInpIdxs = nullptr;
	uint32_t colorAttInpIdxCnt = 0;
	MVKRenderSubpass* legacySubpass = nullptr;
	if (pCreateInfo->renderPass) {
		legacySubpass = ((MVKRenderPass*)pCreateInfo->renderPass)->getSubpass(pCreateInfo->subpass);
		_inputAttachmentIsDSAttachment = legacySubpass->isInputAttachmentDepthStencilAttachment();
	} else {
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO: {
					const auto* pRendAttLocInfo = (VkRenderingAttachmentLocationInfo*)next;
					pColorAttLocs = pRendAttLocInfo->pColorAttachmentLocations;
					colorAttLocCnt = pRendAttLocInfo->colorAttachmentCount;
					break;
				}
				case VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO: {
					const auto* pRendInpAttIdxInfo = (VkRenderingInputAttachmentIndexInfo*)next;
					pColorAttInpIdxs = pRendInpAttIdxInfo->pColorAttachmentInputIndices;
					colorAttInpIdxCnt = pRendInpAttIdxInfo->colorAttachmentCount;
					_inputAttachmentIsDSAttachment = ((pRendInpAttIdxInfo->pDepthInputAttachmentIndex && *pRendInpAttIdxInfo->pDepthInputAttachmentIndex != VK_ATTACHMENT_UNUSED) ||
													  (pRendInpAttIdxInfo->pStencilInputAttachmentIndex && *pRendInpAttIdxInfo->pStencilInputAttachmentIndex != VK_ATTACHMENT_UNUSED));
					break;
				}
				default:
					break;
			}
		}
	}

	// Map the attachment locations from the collection defined by VkRenderingAttachmentLocationInfo.
	// If there is no VkRenderingAttachmentLocationInfo, this is just a basic copy to _colorAttachmentFormats.
	const VkPipelineRenderingCreateInfo* pRendInfo = getRenderingCreateInfo(pCreateInfo);
	auto attCnt = pRendInfo->colorAttachmentCount;
	for (uint32_t attIdx = 0; attIdx < attCnt; attIdx++) {
		_colorAttachmentLocations.push_back((pColorAttLocs && attIdx < colorAttLocCnt) ? pColorAttLocs[attIdx] : attIdx);
	}
	_hasRemappedAttachmentLocations = (attCnt && pColorAttLocs && colorAttLocCnt > 0);

	if (pColorAttInpIdxs && colorAttInpIdxCnt > 0) {
		_colorAttachmentInputIndices.assign(pColorAttInpIdxs, pColorAttInpIdxs + colorAttInpIdxCnt);
		_hasExplicitColorAttachmentInputIndices = true;
	}

	// Snapshot unified/group attachment metadata by value (zero post-ctor MVKRenderPass* derefs).
	MVKPixelFormats* pixFmts = getPixelFormats();
	_fbFetchSnapshot = {};
	_fbFetchSnapshot.subpassHasDepth = pixFmts->isDepthFormat(pixFmts->getMTLPixelFormat(pRendInfo->depthAttachmentFormat));
	_fbFetchSnapshot.subpassHasStencil = pixFmts->isStencilFormat(pixFmts->getMTLPixelFormat(pRendInfo->stencilAttachmentFormat));
	_fbFetchSnapshot.groupDepthFormat = pRendInfo->depthAttachmentFormat;
	_fbFetchSnapshot.groupStencilFormat = pRendInfo->stencilAttachmentFormat;
	_fbFetchSnapshot.unifiedColorSlotCount = static_cast<uint8_t>(std::min(attCnt, kMVKMaxColorAttachmentCount));
	for (uint32_t u = 0; u < _fbFetchSnapshot.unifiedColorSlotCount; ++u) {
		_fbFetchSnapshot.unifiedColorFormats[u] = pRendInfo->pColorAttachmentFormats ? pRendInfo->pColorAttachmentFormats[u] : VK_FORMAT_UNDEFINED;
	}

	// Phase 1: Legacy multi-subpass color framebuffer-fetch fusion snapshot & requiresUnfusedSubpassSplit() predicate.
	if (legacySubpass && legacySubpass->isFusedSubpass()) {
		const MVKFusedSubpassGroup& group = legacySubpass->getFusedSubpassGroup();
		mvk::MSLFramebufferFetchSlotMap slotMap;
		const uint32_t caCnt = std::min(legacySubpass->getColorAttachmentCount(), kMVKMaxColorAttachmentCount);
		for (uint32_t caIdx = 0; caIdx < caCnt; ++caIdx) {
			uint8_t u = legacySubpass->getUnifiedColorSlotForColorAttachment(caIdx);
			slotMap.fragOutputColorSlots[caIdx] = (u < kMVKMaxColorAttachmentCount) ? u : 0xFFu;
		}
		// Trailing [caCnt..7] stay identity {caCnt..7} for canonical Subpass-0 shader-cache sharing.
		const uint32_t inCnt = legacySubpass->getInputAttachmentCount();
		for (uint32_t inIdx = 0; inIdx < inCnt; ++inIdx) {
			uint8_t u = legacySubpass->getUnifiedColorSlotForInputAttachment(inIdx);
			if (u < kMVKMaxColorAttachmentCount && inIdx <= 254u && slotMap.subpassInputCount < kMVKMaxColorAttachmentCount) {
				slotMap.subpassInputs[slotMap.subpassInputCount++] = { static_cast<uint8_t>(inIdx), u };
			}
		}

		const bool hasA2C = _isRasterizing && pCreateInfo->pMultisampleState && pCreateInfo->pMultisampleState->alphaToCoverageEnable;
		const bool hasA2O = _isRasterizing && pCreateInfo->pMultisampleState && pCreateInfo->pMultisampleState->alphaToOneEnable;
		bool hasDualSrc = false;
		if (_isRasterizingColor && pCreateInfo->pColorBlendState && pCreateInfo->pColorBlendState->pAttachments) {
			for (uint32_t caIdx = 0; caIdx < pCreateInfo->pColorBlendState->attachmentCount; ++caIdx) {
				const VkPipelineColorBlendAttachmentState& ca = pCreateInfo->pColorBlendState->pAttachments[caIdx];
				if (mvkBlendFactorUsesDualSource(ca.srcColorBlendFactor) ||
					mvkBlendFactorUsesDualSource(ca.dstColorBlendFactor) ||
					mvkBlendFactorUsesDualSource(ca.srcAlphaBlendFactor) ||
					mvkBlendFactorUsesDualSource(ca.dstAlphaBlendFactor)) {
					hasDualSrc = true;
					break;
				}
			}
		}
		const bool loc0NotSlotZero = (caCnt == 0u) || (slotMap.fragOutputColorSlots[0] != 0u);
		// Locked per empirical hardware measurements:
		//  - alphaToCoverage & alphaToOne strictly operate on [[color(0)]] -> split when Loc0 -> slot != 0.
		//  - dualSrcBlend rejects slot > 0 and SIGABRTs on > 1 color attachment -> split when slots > 1 || Loc0 -> slot != 0.
		//  - logicOpEnable stays fused (writeMask=None protects other slots cleanly).
		const bool needsUnfused = (hasA2C && loc0NotSlotZero) ||
								  (hasA2O && loc0NotSlotZero) ||
								  (hasDualSrc && (group.unifiedColorSlotCount > 1u || loc0NotSlotZero));

		_fbFetchSnapshot.useFramebufferFetch = true;
		_fbFetchSnapshot.requiresUnfusedSubpassSplit = needsUnfused;
		if (!needsUnfused) {
			_fbFetchSnapshot.fbFetchSlotMap = slotMap;
			_fbFetchSnapshot.unifiedColorSlotCount = static_cast<uint8_t>(group.unifiedColorSlotCount);
			for (uint32_t u = 0; u < group.unifiedColorSlotCount; ++u) {
				_fbFetchSnapshot.unifiedColorFormats[u] = legacySubpass->getUnifiedColorAttachmentFormat(u);
			}
			_fbFetchSnapshot.groupDepthFormat = legacySubpass->getGroupDepthFormat();
			_fbFetchSnapshot.groupStencilFormat = legacySubpass->getGroupStencilFormat();
		}
	} else if (!legacySubpass &&
			   _device &&
			   getPhysicalDevice()->supportsFramebufferFetchSubpasses() &&
			   !false &&
			   !false &&
			   !mvkIsMultiview(pRendInfo->viewMask) &&
			   attCnt > 0u && attCnt <= kMVKMaxColorAttachmentCount &&
			   (!_isRasterizing || !pCreateInfo->pMultisampleState ||
			    pCreateInfo->pMultisampleState->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT)) {
		// Phase 2: VK_KHR_dynamic_rendering_local_read in-encoder attIdx-ordered color FB-fetch eligibility.
		const auto gpuCaps = getPhysicalDevice()->getMTLDeviceCapabilities();
		const uint32_t maxColorTileBytes = gpuCaps.supportsApple9 ? 128u : 32u;
		const bool noSlotRemap = false;
		bool canUseAttIdx = true;
		uint32_t totalTileBytes = 0u;

		mvk::MSLFramebufferFetchSlotMap slotMap;
		bool mappedLocUsed[kMVKMaxColorAttachmentCount] = {};
		bool hasNonIdentityRemap = false;
		for (uint32_t attIdx = 0; attIdx < attCnt; ++attIdx) {
			VkFormat fmt = pRendInfo->pColorAttachmentFormats ? pRendInfo->pColorAttachmentFormats[attIdx] : VK_FORMAT_UNDEFINED;
			uint32_t caLoc = _colorAttachmentLocations[attIdx];
			if (caLoc == VK_ATTACHMENT_UNUSED) {
				// In attIdx mode, the Metal render pass keeps attIdx attached, so UNUSED slots
				// MUST carry a concrete VkFormat (VK_FORMAT_UNDEFINED falls back cleanly to legacy mode).
				if (fmt == VK_FORMAT_UNDEFINED) {
					canUseAttIdx = false;
					break;
				}
				hasNonIdentityRemap = true;
			} else {
				if (caLoc >= kMVKMaxColorAttachmentCount || mappedLocUsed[caLoc]) {
					canUseAttIdx = false;
					break;
				}
				if (caLoc != attIdx) { hasNonIdentityRemap = true; }
				slotMap.fragOutputColorSlots[caLoc] = static_cast<uint8_t>(attIdx);
				mappedLocUsed[caLoc] = true;
			}
			if (fmt != VK_FORMAT_UNDEFINED) {
				if (pixFmts->getChromaSubsamplingPlaneCount(fmt) > 1u) { canUseAttIdx = false; break; }
				MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(fmt);
				if (mtlFmt == MTLPixelFormatInvalid || pixFmts->isDepthFormat(mtlFmt) || pixFmts->isStencilFormat(mtlFmt)) {
					canUseAttIdx = false;
					break;
				}
				if (!mvkAreAllFlagsEnabled(pixFmts->getCapabilities(mtlFmt), kMVKMTLFmtCapsColorAtt)) {
					canUseAttIdx = false;
					break;
				}
				VkExtent2D blk = pixFmts->getBlockTexelSize(mtlFmt);
				uint32_t bpp = pixFmts->getBytesPerBlock(mtlFmt);
				if (blk.width != 1u || blk.height != 1u || bpp == 0u) { canUseAttIdx = false; break; }
				totalTileBytes += bpp;
			}
		}
		if (totalTileBytes > maxColorTileBytes) { canUseAttIdx = false; }
		if (noSlotRemap && hasNonIdentityRemap) { canUseAttIdx = false; }

		if (canUseAttIdx) {
			for (uint32_t loc = 0; loc < attCnt; ++loc) {
				if (!mappedLocUsed[loc]) { slotMap.fragOutputColorSlots[loc] = 0xFFu; }
			}
		}

		// Explicit pColorAttachmentInputIndices -> canonically sorted subpassInputs (D/S stay unmapped on texture2d).
		if (canUseAttIdx && _hasExplicitColorAttachmentInputIndices) {
			uint32_t lim = std::min(uint32_t(_colorAttachmentInputIndices.size()), attCnt);
			for (uint32_t attIdx = 0; attIdx < lim; ++attIdx) {
				uint32_t inIdx = _colorAttachmentInputIndices[attIdx];
				if (inIdx == VK_ATTACHMENT_UNUSED) { continue; }
				if (inIdx > 254u || slotMap.subpassInputCount >= kMVKMaxColorAttachmentCount) {
					canUseAttIdx = false;
					break;
				}
				VkFormat fmt = pRendInfo->pColorAttachmentFormats ? pRendInfo->pColorAttachmentFormats[attIdx] : VK_FORMAT_UNDEFINED;
				if (fmt == VK_FORMAT_UNDEFINED) { continue; }
				slotMap.subpassInputs[slotMap.subpassInputCount++] = {
					static_cast<uint8_t>(inIdx), static_cast<uint8_t>(attIdx)
				};
			}
			// Sort by inputIndex for deterministic memcmp cache keys and reject duplicate inputIndex.
			if (canUseAttIdx && slotMap.subpassInputCount > 1u) {
				std::sort(slotMap.subpassInputs, slotMap.subpassInputs + slotMap.subpassInputCount,
					[](const mvk::MSLSubpassInputColorEntry& a, const mvk::MSLSubpassInputColorEntry& b) {
						return a.inputIndex < b.inputIndex;
					});
				for (uint32_t i = 1u; i < slotMap.subpassInputCount; ++i) {
					if (slotMap.subpassInputs[i].inputIndex == slotMap.subpassInputs[i - 1u].inputIndex) {
						canUseAttIdx = false;
						break;
					}
				}
			}
		}

		// Hardware quirk guards (alphaToCoverage/alphaToOne on Loc0->attIdx!=0, dualSrcBlend on slots>1||Loc0!=0;
		// logicOpEnable stays in attIdx mode).
		if (canUseAttIdx) {
			const bool hasA2C = _isRasterizing && pCreateInfo->pMultisampleState && pCreateInfo->pMultisampleState->alphaToCoverageEnable;
			const bool hasA2O = _isRasterizing && pCreateInfo->pMultisampleState && pCreateInfo->pMultisampleState->alphaToOneEnable;
			bool hasDualSrc = false;
			if (_isRasterizingColor && pCreateInfo->pColorBlendState && pCreateInfo->pColorBlendState->pAttachments) {
				for (uint32_t caIdx = 0; caIdx < pCreateInfo->pColorBlendState->attachmentCount; ++caIdx) {
					const VkPipelineColorBlendAttachmentState& ca = pCreateInfo->pColorBlendState->pAttachments[caIdx];
					if (mvkBlendFactorUsesDualSource(ca.srcColorBlendFactor) ||
						mvkBlendFactorUsesDualSource(ca.dstColorBlendFactor) ||
						mvkBlendFactorUsesDualSource(ca.srcAlphaBlendFactor) ||
						mvkBlendFactorUsesDualSource(ca.dstAlphaBlendFactor)) {
						hasDualSrc = true;
						break;
					}
				}
			}
			const bool loc0NotSlotZero = (slotMap.fragOutputColorSlots[0] != 0u);
			if ((hasA2C && loc0NotSlotZero) ||
				(hasA2O && loc0NotSlotZero) ||
				(hasDualSrc && (attCnt > 1u || loc0NotSlotZero))) {
				canUseAttIdx = false;
			}
		}

		if (canUseAttIdx) {
			_fbFetchSnapshot.usesLocalReadAttIdxOrder = true;
			_fbFetchSnapshot.fbFetchSlotMap = slotMap;
		}
	}
}

static void mvkArchiveCompiledMeshDescriptor(id<MTLDevice> mtlDev,
											 MTLMeshRenderPipelineDescriptor* desc,
											 const MVKBinaryArchiveSnapshot& snap,
											 std::string& outWarning);
static void mvkArchiveCompiledComputeDescriptor(id<MTLDevice> mtlDev,
												MTLComputePipelineDescriptor* desc,
												const MVKBinaryArchiveSnapshot& snap,
												std::string& outWarning);

// Either returns an existing pipeline state or compiles a new one.
id<MTLRenderPipelineState> MVKGraphicsPipeline::getOrCompilePipeline(MTLRenderPipelineDescriptor* plDesc,
																	 id<MTLRenderPipelineState>& plState,
																	 MVKGraphicsCompileContext& ctx) {
	if ( !plState ) {
		VkResult preCompileResult = getConfigurationResult();
			MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(this);
		plState = plc->newMTLRenderPipelineState(plDesc);
		plc->destroy();
		if ( !plState && plDesc.supportIndirectCommandBuffers ) {
			plDesc.supportIndirectCommandBuffers = NO;
			plDesc.binaryArchives = nil;
					ctx.plainPSOSupportsICB = false;
			MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(this);
			plState = plcRetry->newMTLRenderPipelineState(plDesc);
			plcRetry->destroy();
			if (plState && preCompileResult == VK_SUCCESS) { clearConfigurationResult(); }
		}
	}
	return plState;
}

void MVKLazyFeederSlotBank::storeEager(uint32_t mode, id<MTLComputePipelineState> pso) {
	if (mode >= 3u) { return; }
	std::lock_guard<std::mutex> lk(_waitLock);
	_psos[mode] = pso;
	_publishedPSOs[mode].store(pso, std::memory_order_relaxed);
	_state[mode].store(pso ? kReady : kFailed, std::memory_order_release);
}

void MVKLazyFeederSlotBank::armLazyIndex16(MTLComputePipelineDescriptor* desc16Copy,
										   std::shared_ptr<MVKLivePipelineCacheHandle> liveCache,
										   bool hasShaderSubstitute) {
	std::lock_guard<std::mutex> lk(_waitLock);
	_lazyDesc16 = desc16Copy;
	_livePipelineCache = std::move(liveCache);
	_hasShaderSubstitute = hasShaderSubstitute;
	_publishedPSOs[1].store(nil, std::memory_order_relaxed);
	_state[1].store(desc16Copy ? kUncompiled : kFailed, std::memory_order_release);
}

id<MTLComputePipelineState> MVKLazyFeederSlotBank::getOrCompile(uint32_t mode, MVKDevice* device) {
	(void)device;
	if (mode >= 3u) { return nil; }
	return _publishedPSOs[mode].load(std::memory_order_acquire);
}

void MVKLazyFeederSlotBank::detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) {
	std::lock_guard<std::mutex> lk(_waitLock);
	for (uint32_t i = 0; i < 3u; i++) {
		if (_psos[i]) {
			outMetalObjs.push_back(_psos[i]);
			_psos[i] = nil;
		}
		_publishedPSOs[i].store(nil, std::memory_order_relaxed);
		_state[i].store(kUncompiled, std::memory_order_release);
	}
	if (_lazyDesc16) {
		outMetalObjs.push_back(_lazyDesc16);
		_lazyDesc16 = nil;
	}
	_livePipelineCache.reset();
}

id<MTLRenderPipelineState> MVKGraphicsPipeline::getOrCompilePipeline(MTLMeshRenderPipelineDescriptor* plDesc,
																	 id<MTLRenderPipelineState>& plState,
																	 MVKGraphicsCompileContext& ctx) {
	if ( !plState ) {
		VkResult preCompileResult = getConfigurationResult();
			MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(this);
		plState = plc->newMTLRenderPipelineState(plDesc);
		plc->destroy();
		if ( !plState && plDesc.supportIndirectCommandBuffers ) {
			plDesc.supportIndirectCommandBuffers = NO;
			plDesc.binaryArchives = nil;
					ctx.meshPSOSupportsICB = false;
			MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(this);
			plState = plcRetry->newMTLRenderPipelineState(plDesc);
			plcRetry->destroy();
			if (plState && preCompileResult == VK_SUCCESS) { clearConfigurationResult(); }
		}
	}
	return plState;
}

bool MVKGraphicsPipeline::isMeshICBEligible() const {
	if (!meshPSOSupportsICB()) { return false; }
	if (_hasTaskStage) { return true; }
	return _meshSlabSlot.icbState.load(std::memory_order_acquire) != 2u;
}

static inline void mvkParkRetiredSlabCompanionPSO(const MVKGraphicsPipeline*, id<MTLRenderPipelineState>) {}
static inline void mvkReleaseRetiredSlabCompanionPSOs(MVKGraphicsPipeline*) {}

// the archive-apply + compile half of the compute getOrCompilePipeline, WITHOUT the
// member/flag writes — safe from concurrent jobs (archive application is internally locked for
// non-externally-synchronized caches; the compiler instance is per-call). The caller merges the
// returned state and _hasValidMTLPipelineStates serially. Design:
id<MTLComputePipelineState> MVKGraphicsPipeline::compileComputePipeline(MTLComputePipelineDescriptor* plDesc,
																		const char* compilerType,
																		MVKGraphicsCompileContext& ctx) {
	(void)ctx;
	MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(this, compilerType);
	id<MTLComputePipelineState> plState = plc->newMTLComputePipelineState(plDesc);
	plc->destroy();
	return plState;
}

// Either returns an existing pipeline state or compiles a new one.
id<MTLComputePipelineState> MVKGraphicsPipeline::getOrCompilePipeline(MTLComputePipelineDescriptor* plDesc,
																	  id<MTLComputePipelineState>& plState,
																	  const char* compilerType,
																	  MVKGraphicsCompileContext& ctx) {
	if ( !plState ) {
		plState = compileComputePipeline(plDesc, compilerType, ctx);
		if ( !plState ) { ctx.hasValidPSOs = false; }
	}
	return plState;
}

// Must run after _isRasterizing and _dynamicState are populated
void MVKGraphicsPipeline::initSampleLocations(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	// Must ignore allowed bad pMultisampleState pointer if rasterization disabled
	if ( !(_isRasterizing && pCreateInfo->pMultisampleState) ) { return; }

	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pMultisampleState->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT: {
				auto* pSampLocnsCreateInfo = (VkPipelineSampleLocationsStateCreateInfoEXT*)next;
				uint32_t numLocs = std::min(pSampLocnsCreateInfo->sampleLocationsInfo.sampleLocationsCount, kMVKMaxSampleCount);
				for (uint32_t slIdx = 0; slIdx < numLocs; slIdx++) {
					VkSampleLocationEXT sl = pSampLocnsCreateInfo->sampleLocationsInfo.pSampleLocations[slIdx];
					_sampleLocations[slIdx] = MTLSamplePositionMake(
						mvkClamp(sl.x, kMVKMinSampleLocationCoordinate, kMVKMaxSampleLocationCoordinate),
						mvkClamp(sl.y, kMVKMinSampleLocationCoordinate, kMVKMaxSampleLocationCoordinate));
				}
				_staticStateData.numSampleLocations = numLocs;
				_staticStateData.enable.set(MVKRenderStateEnableFlag::SampleLocations, pSampLocnsCreateInfo->sampleLocationsEnable);
				return;
			}
			default:
				break;
		}
	}
}

bool MVKGraphicsPipeline::shouldAbortForFBFetchDemotion(const MVKGraphicsCompileContext& ctx) const {
	return !ctx.isTwinCompile && ctx.hasDemotedFramebufferFetchInput &&
		   ((_fbFetchSnapshot.useFramebufferFetch && !_fbFetchSnapshot.requiresUnfusedSubpassSplit) ||
			_fbFetchSnapshot.usesLocalReadAttIdxOrder);
}

void MVKGraphicsPipeline::compileGraphicsPipeline(const VkGraphicsPipelineCreateInfo* pCreateInfo,
												  const SPIRVTessReflectionData& reflectData,
												  MVKGraphicsCompileContext& ctx,
												  const VkPipelineShaderStageCreateInfo* pVertexSS,
												  VkPipelineCreationFeedback* pVertexFB,
												  const VkPipelineShaderStageCreateInfo* pTessCtlSS,
												  VkPipelineCreationFeedback* pTessCtlFB,
												  const VkPipelineShaderStageCreateInfo* pTessEvalSS,
												  VkPipelineCreationFeedback* pTessEvalFB,
												  const VkPipelineShaderStageCreateInfo* pGeometrySS,
												  VkPipelineCreationFeedback* pGeometryFB,
												  const VkPipelineShaderStageCreateInfo* pFragmentSS,
												  VkPipelineCreationFeedback* pFragmentFB,
												  const VkPipelineShaderStageCreateInfo* pTaskSS,
												  VkPipelineCreationFeedback* pTaskFB,
												  const VkPipelineShaderStageCreateInfo* pMeshSS,
												  VkPipelineCreationFeedback* pMeshFB) {
	if (isMeshShaderPipeline()) {
		// Mesh shader (VK_EXT_mesh_shader): an app mesh pipeline is ONE MTLMeshRenderPipelineDescriptor
		// ({object,}mesh,fragment) compiled through the shared getOrCompilePipeline seam — no feeder,
		// no gather, no render-pass restart (simpler than the GS path). The mesh module takes the STOCK
		// spirv-cross mesh path (converter prepareAppMeshModule); the optional task module is the
		// Metal object stage.
		SPIRVToMSLConversionConfiguration shaderConfig;
		initShaderConversionConfig(shaderConfig, pCreateInfo, reflectData, ctx);
		// Cull-to-clip/mesh lowering: the MeshEXT stage now TAKES the cull->clip lowering — a raw
		// per-vertex CullDistance in a mesh vertex struct compiles as [[cull_distance]] but is
		// inert at raster time (mesh_shader.ext.builtin.cull_distance mis-rendered) — so the
		// whole app-mesh pipeline converts with the merged clip/cull interface, exactly like a
		// plain pipeline: the mesh copy-out saturates the cull-born clip elements in the
		// hardware slot and the fragment stage reads the raw values from the user(clipN)
		// varyings. (Suppression stays ON only for GS pipelines, whose cull rides the
		// per-primitive CullPrimitiveEXT rider.)

		MTLMeshRenderPipelineDescriptor* meshPLDesc = newMTLMeshRasterStageDescriptor(pCreateInfo, shaderConfig, ctx, pTaskSS, pTaskFB, pMeshSS, pMeshFB, pFragmentSS, pFragmentFB);	// temp retained
		if (meshPLDesc && !shouldAbortForFBFetchDemotion(ctx)) {
			getOrCompilePipeline(meshPLDesc, ctx.mainPSO, ctx);
		} else {
			ctx.hasValidPSOs = false;
		}
		[meshPLDesc release];		// temp release
	} else if (isGeometryPipeline()) {
		// Emulated geometry shader: two Metal pipelines — a mesh render pipeline whose mesh function is the
		// GS lowered by the GS->mesh transform, and the VS-as-compute feeder (three index
		// variants, same machinery and state fields as the tessellation vertex stage). The mesh
		// stage converts FIRST: the lowering reports the input record's member list, which
		// shapes the feeder's masked/padded output interface.
		SPIRVToMSLConversionConfiguration shaderConfig;
		initShaderConversionConfig(shaderConfig, pCreateInfo, reflectData, ctx);
		// Cull-to-clip/GS lowering: every stage of a geometry pipeline keeps the RAW clip/cull interface —
		// the GS's cull rides the mesh transform's per-primitive CullPrimitiveEXT, the feeder VS
		// captures unmerged gl_in values, and the fragment stage consumes raw user(clip/cull)
		// varyings — so the cull->clip lowering pre-pass is suppressed pipeline-wide.
		shaderConfig.gsSuppressCullToClipLowering = true;

		MVKMTLFunction vtxFunctions[3] = {};
		MTLMeshRenderPipelineDescriptor* meshPLDesc = newMTLGSMeshRasterStageDescriptor(pCreateInfo, shaderConfig, ctx, pGeometrySS, pGeometryFB, pFragmentSS, pFragmentFB);	// temp retained
		MTLComputePipelineDescriptor* feederPLDesc = (meshPLDesc && !shouldAbortForFBFetchDemotion(ctx)) ? newMTLGSFeederStageDescriptor(pCreateInfo, shaderConfig, ctx, pVertexSS, pVertexFB, vtxFunctions) : nil;	// temp retained
		if (feederPLDesc && meshPLDesc && !shouldAbortForFBFetchDemotion(ctx)) {
			if (compileTessVertexStageState(feederPLDesc, vtxFunctions, pVertexFB, ctx)) {
				getOrCompilePipeline(meshPLDesc, ctx.mainPSO, ctx);
			}
		} else {
			ctx.hasValidPSOs = false;
		}
		[feederPLDesc release];		// temp release
		[meshPLDesc release];		// temp release
	} else if (isXfbPipeline()) {
		// Transform feedback: the VS-as-compute capture pass writes the Xfb-decorated outputs to the bound
		// buffers, using the same three-index-variant machinery and state field as the tessellation
		// vertex stage. Under rasterizerDiscardEnable (tier A) that pass IS the whole draw.
		SPIRVToMSLConversionConfiguration shaderConfig;
		initShaderConversionConfig(shaderConfig, pCreateInfo, reflectData, ctx);

		MVKMTLFunction vtxFunctions[3] = {};
		MTLComputePipelineDescriptor* vtxPLDesc = newMTLXfbCaptureStageDescriptor(pCreateInfo, shaderConfig, ctx, pVertexSS, pVertexFB, vtxFunctions);	// temp retained
		if (vtxPLDesc) {
			compileTessVertexStageState(vtxPLDesc, vtxFunctions, pVertexFB, ctx);
		} else {
			ctx.hasValidPSOs = false;
		}
		[vtxPLDesc release];		// temp release

		if (_isRasterizing) {
			// Transform feedback tier B: the pipeline also rasterizes, so build a normal render pipeline
			// alongside the capture pass. Its vertex shader is a separate compile with xfb capture
			// OFF (newMTLRenderPipelineDescriptor's addVertexShaderToPipeline never sets it) that
			// rasterizes the same geometry after it is captured. Multiview is rejected above, so only
			// the single (non-view-adjusted) render pipeline is needed.
			MTLRenderPipelineDescriptor* rastPLDesc = newMTLRenderPipelineDescriptor(pCreateInfo, reflectData, ctx, pVertexSS, pVertexFB, pFragmentSS, pFragmentFB);	// temp retained
			if (rastPLDesc && !shouldAbortForFBFetchDemotion(ctx)) {
				getOrCompilePipeline(rastPLDesc, ctx.mainPSO, ctx);
			} else {
				ctx.hasValidPSOs = false;
			}
			[rastPLDesc release];		// temp release
		} else {
			// Static rasterizerDiscardEnable XFB-only pipeline runs purely on compute and never rasterizes a layer.
			ctx.writesLayer = false;
		}
	} else if (!isTessellationPipeline()) {
		MTLRenderPipelineDescriptor* plDesc = newMTLRenderPipelineDescriptor(pCreateInfo, reflectData, ctx, pVertexSS, pVertexFB, pFragmentSS, pFragmentFB);	// temp retain
		if (plDesc && !shouldAbortForFBFetchDemotion(ctx)) {
			auto viewMask = getRenderingCreateInfo(pCreateInfo)->viewMask;
			if (mvkIsMultiview(viewMask)) {
				// We need to adjust the step rate for per-instance attributes to account for the
				// extra instances needed to render all views. But, there's a problem: vertex input
				// descriptions are static pipeline state. If we need multiple passes, and some have
				// different numbers of views to render than others, then the step rate must be different
				// for these passes. We'll need to make a pipeline for every pass view count we can see
				// in the render pass. This really sucks.
				std::unordered_set<uint32_t> viewCounts;
				auto passCnt = getDevice()->getMultiviewMetalPassCount(viewMask);
				for (uint32_t passIdx = 0; passIdx < passCnt; ++passIdx) {
					viewCounts.insert(getDevice()->getViewCountInMetalPass(viewMask, passIdx));
				}
				auto count = viewCounts.cbegin();
				adjustVertexInputForMultiview(plDesc.vertexDescriptor, pCreateInfo->pVertexInputState, *count);
				getOrCompilePipeline(plDesc, ctx.mainPSO, ctx);
				if (viewCounts.size() > 1) {
					ctx.multiviewPSOs[*count] = ctx.mainPSO;
					uint32_t oldCount = *count++;
					for (auto last = viewCounts.cend(); count != last; ++count) {
						if (ctx.multiviewPSOs.count(*count)) { continue; }
						adjustVertexInputForMultiview(plDesc.vertexDescriptor, pCreateInfo->pVertexInputState, *count, oldCount);
						getOrCompilePipeline(plDesc, ctx.multiviewPSOs[*count], ctx);
						oldCount = *count;
					}
				}
			} else {
				getOrCompilePipeline(plDesc, ctx.mainPSO, ctx);
			}
		} else {
			ctx.hasValidPSOs = false;
		}
		[plDesc release];																				// temp release
	} else {
		// In this case, we need to create three render pipelines. But, the way Metal handles
		// index buffers for compute stage-in means we have to create three pipelines for
		// stage 1 (five pipelines in total).
		SPIRVToMSLConversionConfiguration shaderConfig;
		initShaderConversionConfig(shaderConfig, pCreateInfo, reflectData, ctx);

		MVKMTLFunction vtxFunctions[3] = {};
		MTLComputePipelineDescriptor* vtxPLDesc = newMTLTessVertexStageDescriptor(pCreateInfo, reflectData, shaderConfig, ctx, pVertexSS, pVertexFB, pTessCtlSS, vtxFunctions);					// temp retained
		MTLComputePipelineDescriptor* tcPLDesc = newMTLTessControlStageDescriptor(pCreateInfo, reflectData, shaderConfig, ctx, pTessCtlSS, pTessCtlFB, pVertexSS, pTessEvalSS);					// temp retained
		MTLRenderPipelineDescriptor* rastPLDesc = newMTLTessRasterStageDescriptor(pCreateInfo, reflectData, shaderConfig, ctx, pTessEvalSS, pTessEvalFB, pFragmentSS, pFragmentFB, pTessCtlSS);	// temp retained
		if (vtxPLDesc && tcPLDesc && rastPLDesc && !shouldAbortForFBFetchDemotion(ctx)) {
			if (compileTessVertexStageState(vtxPLDesc, vtxFunctions, pVertexFB, ctx)) {
				if (compileTessControlStageState(tcPLDesc, pTessCtlFB, ctx)) {
					getOrCompilePipeline(rastPLDesc, ctx.mainPSO, ctx);
				}
			}
		} else {
			ctx.hasValidPSOs = false;
		}
		[vtxPLDesc release];	// temp release
		[tcPLDesc release];		// temp release
		[rastPLDesc release];	// temp release
	}
}

// Constructs the underlying Metal render pipeline.
void MVKGraphicsPipeline::initMTLRenderPipelineState(const VkGraphicsPipelineCreateInfo* pCreateInfo,
													 const SPIRVTessReflectionData& reflectData,
													 VkPipelineCreationFeedback* pPipelineFB,
													 const VkPipelineShaderStageCreateInfo* pVertexSS,
													 VkPipelineCreationFeedback* pVertexFB,
													 const VkPipelineShaderStageCreateInfo* pTessCtlSS,
													 VkPipelineCreationFeedback* pTessCtlFB,
													 const VkPipelineShaderStageCreateInfo* pTessEvalSS,
													 VkPipelineCreationFeedback* pTessEvalFB,
													 const VkPipelineShaderStageCreateInfo* pGeometrySS,
													 VkPipelineCreationFeedback* pGeometryFB,
													 const VkPipelineShaderStageCreateInfo* pFragmentSS,
													 VkPipelineCreationFeedback* pFragmentFB,
													 const VkPipelineShaderStageCreateInfo* pTaskSS,
													 VkPipelineCreationFeedback* pTaskFB,
													 const VkPipelineShaderStageCreateInfo* pMeshSS,
													 VkPipelineCreationFeedback* pMeshFB) {
	_mtlTessControlStageState = nil;
	_mtlPipelineState = nil;
	uint64_t pipelineStart = pPipelineFB ? mvkGetTimestamp() : 0;
	MVKGraphicsCompileContext ctx;
	ctx.vertexModule = _vertexModule;
	compileGraphicsPipeline(pCreateInfo, reflectData, ctx,
							pVertexSS, pVertexFB, pTessCtlSS, pTessCtlFB, pTessEvalSS, pTessEvalFB,
							pGeometrySS, pGeometryFB, pFragmentSS, pFragmentFB, pTaskSS, pTaskFB, pMeshSS, pMeshFB);
	for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
		_stageResources[s] = std::move(ctx.stageResources[s]);
	}
	_usesGSDirectBind = _stageResources[kMVKShaderStageGeometry].usesStageDirectBind;
	_gsArgBufFallback = std::move(ctx.gsArgBufFallback);
	_mtlPipelineState = ctx.mainPSO;
	_multiviewMTLPipelineStates = std::move(ctx.multiviewPSOs);
	if (ctx.tessVertexStageState) { _feederBank.storeEager(0u, ctx.tessVertexStageState); ctx.tessVertexStageState = nil; }
	if (ctx.tessVertexStageIndex16State) { _feederBank.storeEager(1u, ctx.tessVertexStageIndex16State); ctx.tessVertexStageIndex16State = nil; }
	if (ctx.tessVertexStageIndex32State) { _feederBank.storeEager(2u, ctx.tessVertexStageIndex32State); ctx.tessVertexStageIndex32State = nil; }
	_mtlTessControlStageState = ctx.tessControlStageState;
	{
		std::lock_guard<std::mutex> slabLock(_meshSlabSlot.lock);
		_meshSlabSlot.companionDesc = ctx.meshSlabCompanionDesc;
		_meshSlabSlot.mslLibrary = ctx.meshSlabMSLLibrary;
		_meshSlabSlot.slabMTLFunction = ctx.meshSlabMTLFunction;
		_meshSlabSlot.slabPSO = ctx.meshSlabCompanionPSO;
		_meshSlabSlot.icbPSO = ctx.meshICBCompanionPSO;
		_meshSlabSlot.companionTried = ctx.meshSlabCompanionTried;
		_meshSlabSlot.fnName = std::move(ctx.meshSlabFnName);
		_meshSlabSlot.specEntries = std::move(ctx.meshSlabSpecEntries);
		_meshSlabSlot.specData = std::move(ctx.meshSlabSpecData);
		_meshSlabSlot.emitsDispatch = ctx.meshSlabEmitsDispatch;
		_meshSlabSlot.needsSpecConst = ctx.meshSlabNeedsSpecConst;
		_meshSlabSlot.specConstID = ctx.meshSlabSpecConstID;
		_meshSlabSlot.publishedSlabPSO.store(_meshSlabSlot.slabPSO, std::memory_order_relaxed);
		_meshSlabSlot.slabReady.store(_meshSlabSlot.companionTried, std::memory_order_release);
		_meshSlabSlot.publishedICBPSO.store(_meshSlabSlot.icbPSO, std::memory_order_relaxed);
		_meshSlabSlot.icbState.store(ctx.meshICBCompanionState, std::memory_order_release);
	}
	_plainPSOSupportsICB = ctx.plainPSOSupportsICB;
	_meshPSOSupportsICB = ctx.meshPSOSupportsICB;
	_writesLayer = ctx.writesLayer;
	_hasValidMTLPipelineStates = ctx.hasValidPSOs;
	if (pPipelineFB) {
		if ( _hasValidMTLPipelineStates ) { mvkEnableFlags(pPipelineFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT); }
		pPipelineFB->duration = mvkGetElapsedNanoseconds(pipelineStart);
	}
}

// Returns a retained MTLRenderPipelineDescriptor constructed from this instance, or nil if an error occurs.
// It is the responsibility of the caller to release the returned descriptor.
MTLRenderPipelineDescriptor* MVKGraphicsPipeline::newMTLRenderPipelineDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																				 const SPIRVTessReflectionData& reflectData,
																				 MVKGraphicsCompileContext& ctx,
																				 const VkPipelineShaderStageCreateInfo* pVertexSS,
																				 VkPipelineCreationFeedback* pVertexFB,
																				 const VkPipelineShaderStageCreateInfo* pFragmentSS,
																				 VkPipelineCreationFeedback* pFragmentFB) {
	SPIRVToMSLConversionConfiguration shaderConfig;
	initShaderConversionConfig(shaderConfig, pCreateInfo, reflectData, ctx);

	MTLRenderPipelineDescriptor* plDesc = [MTLRenderPipelineDescriptor new];	// retained

	// plain-raster PSOs support ICB execution so the indirect-count fast path can
	// executeCommandsInBuffer with inheritPipelineState (flag cost is negligible).
	plDesc.supportIndirectCommandBuffers = YES;
	ctx.plainPSOSupportsICB = true;

	SPIRVShaderOutputs vtxOutputs;
	std::string errorLog;
	MVKScopedModuleSPIRV vtxSPV(ctx.vertexModule);
	SPIRVToMSLConversionConfiguration vtxReflectCfg;
	vtxReflectCfg.options.entryPointStage = spv::ExecutionModelVertex;
	vtxReflectCfg.options.entryPointName = pVertexSS->pName;
	if (!getShaderOutputs(vtxSPV.get(), spv::ExecutionModelVertex, pVertexSS->pName, vtxOutputs, errorLog,
						  vtxReflectCfg.fixedSpecConstants, /*split64BitIntStageIO=*/true) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get vertex outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get vertex outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}

	// Add shader stages. Compile vertex shader before others just in case conversion changes anything...like rasterizaion disable.
	if (!addVertexShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, pVertexSS, pVertexFB, pFragmentSS)) { [plDesc release]; return nil; }

	// Vertex input
	// This needs to happen before compiling the fragment shader, or we'll lose information on vertex attributes.
	if (!addVertexInputToPipeline(plDesc.vertexDescriptor, pCreateInfo->pVertexInputState, shaderConfig, ctx)) { [plDesc release]; return nil; }

	// Fragment shader - only add if rasterization is enabled
	if (!addFragmentShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, vtxOutputs, pFragmentSS, pFragmentFB)) { [plDesc release]; return nil; }

	// Output
	addFragmentOutputToPipeline(plDesc, pCreateInfo, ctx);

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	return plDesc;
}

// Returns a retained MTLComputePipelineDescriptor for the vertex stage of a tessellated draw constructed from this instance, or nil if an error occurs.
// It is the responsibility of the caller to release the returned descriptor.
MTLComputePipelineDescriptor* MVKGraphicsPipeline::newMTLTessVertexStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																				   const SPIRVTessReflectionData& reflectData,
																				   SPIRVToMSLConversionConfiguration& shaderConfig,
																				   MVKGraphicsCompileContext& ctx,
																				   const VkPipelineShaderStageCreateInfo* pVertexSS,
																				   VkPipelineCreationFeedback* pVertexFB,
																				   const VkPipelineShaderStageCreateInfo* pTessCtlSS,
																				   MVKMTLFunction* pVtxFunctions) {
	MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// retained

	SPIRVShaderInputs tcInputs;
	std::string errorLog;
	MVKScopedModuleSPIRV tcSPV(ctx.tessCtlModule);
	if (!getShaderInputs(tcSPV.get(), spv::ExecutionModelTessellationControl, pTessCtlSS->pName, tcInputs, errorLog) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get tessellation control inputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get tessellation control inputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}

	// Filter out anything but builtins. We couldn't do this before because we needed to make sure
	// locations were assigned correctly.
	tcInputs.erase(std::remove_if(tcInputs.begin(), tcInputs.end(), [](const SPIRVShaderInterfaceVariable& var) {
		return var.builtin != spv::BuiltInPosition && var.builtin != spv::BuiltInPointSize && var.builtin != spv::BuiltInClipDistance && var.builtin != spv::BuiltInCullDistance;
	}), tcInputs.end());

	// Add shader stages.
	if (!addVertexShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, tcInputs, pVertexSS, pVertexFB, pVtxFunctions)) { [plDesc release]; return nil; }

	// Vertex input
	plDesc.stageInputDescriptor = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	if (!addVertexInputToPipeline(plDesc.stageInputDescriptor, pCreateInfo->pVertexInputState, shaderConfig, ctx)) { [plDesc release]; return nil; }
	plDesc.stageInputDescriptor.indexBufferIndex = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids[MVKImplicitBuffer::Index];

	plDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	return plDesc;
}

static VkFormat mvkFormatFromOutput(const SPIRVShaderOutput& output) {
	switch (output.baseType) {
		case SPIRType::SByte:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R8_SINT;
				case 2: return VK_FORMAT_R8G8_SINT;
				case 3: return VK_FORMAT_R8G8B8_SINT;
				case 4: return VK_FORMAT_R8G8B8A8_SINT;
			}
			break;
		case SPIRType::UByte:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R8_UINT;
				case 2: return VK_FORMAT_R8G8_UINT;
				case 3: return VK_FORMAT_R8G8B8_UINT;
				case 4: return VK_FORMAT_R8G8B8A8_UINT;
			}
			break;
		case SPIRType::Short:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R16_SINT;
				case 2: return VK_FORMAT_R16G16_SINT;
				case 3: return VK_FORMAT_R16G16B16_SINT;
				case 4: return VK_FORMAT_R16G16B16A16_SINT;
			}
			break;
		case SPIRType::UShort:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R16_UINT;
				case 2: return VK_FORMAT_R16G16_UINT;
				case 3: return VK_FORMAT_R16G16B16_UINT;
				case 4: return VK_FORMAT_R16G16B16A16_UINT;
			}
			break;
		case SPIRType::Half:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R16_SFLOAT;
				case 2: return VK_FORMAT_R16G16_SFLOAT;
				case 3: return VK_FORMAT_R16G16B16_SFLOAT;
				case 4: return VK_FORMAT_R16G16B16A16_SFLOAT;
			}
			break;
		case SPIRType::Int:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R32_SINT;
				case 2: return VK_FORMAT_R32G32_SINT;
				case 3: return VK_FORMAT_R32G32B32_SINT;
				case 4: return VK_FORMAT_R32G32B32A32_SINT;
			}
			break;
		case SPIRType::UInt:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R32_UINT;
				case 2: return VK_FORMAT_R32G32_UINT;
				case 3: return VK_FORMAT_R32G32B32_UINT;
				case 4: return VK_FORMAT_R32G32B32A32_UINT;
			}
			break;
		case SPIRType::Float:
			switch (output.vecWidth) {
				case 1: return VK_FORMAT_R32_SFLOAT;
				case 2: return VK_FORMAT_R32G32_SFLOAT;
				case 3: return VK_FORMAT_R32G32B32_SFLOAT;
				case 4: return VK_FORMAT_R32G32B32A32_SFLOAT;
			}
			break;
		default:
			break;
	}
	return VK_FORMAT_UNDEFINED;
}

// Returns a format of the same base type with vector length adjusted to fit size.
static MTLVertexFormat mvkAdjustFormatVectorToSize(MTLVertexFormat format, uint32_t size) {
#define MVK_ADJUST_FORMAT_CASE(size_1, type, suffix) \
	case MTLVertexFormat##type##4##suffix: if (size >= 4 * (size_1)) { return MTLVertexFormat##type##4##suffix; } \
	case MTLVertexFormat##type##3##suffix: if (size >= 3 * (size_1)) { return MTLVertexFormat##type##3##suffix; } \
	case MTLVertexFormat##type##2##suffix: if (size >= 2 * (size_1)) { return MTLVertexFormat##type##2##suffix; } \
	case MTLVertexFormat##type##suffix:    if (size >= 1 * (size_1)) { return MTLVertexFormat##type##suffix; } \
	return MTLVertexFormatInvalid;

	switch (format) {
		MVK_ADJUST_FORMAT_CASE(1, UChar, )
		MVK_ADJUST_FORMAT_CASE(1, Char, )
		MVK_ADJUST_FORMAT_CASE(1, UChar, Normalized)
		MVK_ADJUST_FORMAT_CASE(1, Char, Normalized)
		MVK_ADJUST_FORMAT_CASE(2, UShort, )
		MVK_ADJUST_FORMAT_CASE(2, Short, )
		MVK_ADJUST_FORMAT_CASE(2, UShort, Normalized)
		MVK_ADJUST_FORMAT_CASE(2, Short, Normalized)
		MVK_ADJUST_FORMAT_CASE(2, Half, )
		MVK_ADJUST_FORMAT_CASE(4, Float, )
		MVK_ADJUST_FORMAT_CASE(4, UInt, )
		MVK_ADJUST_FORMAT_CASE(4, Int, )
		default: return format;
	}
#undef MVK_ADJUST_FORMAT_CASE
}

// Returns a retained MTLComputePipelineDescriptor for the tess. control stage of a tessellated draw constructed from this instance, or nil if an error occurs.
// It is the responsibility of the caller to release the returned descriptor.
MTLComputePipelineDescriptor* MVKGraphicsPipeline::newMTLTessControlStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																					const SPIRVTessReflectionData& reflectData,
																					SPIRVToMSLConversionConfiguration& shaderConfig,
																					MVKGraphicsCompileContext& ctx,
																					const VkPipelineShaderStageCreateInfo* pTessCtlSS,
																					VkPipelineCreationFeedback* pTessCtlFB,
																					const VkPipelineShaderStageCreateInfo* pVertexSS,
																					const VkPipelineShaderStageCreateInfo* pTessEvalSS) {
	MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];		// retained

	SPIRVShaderOutputs vtxOutputs;
	SPIRVShaderInputs teInputs;
	std::string errorLog;
	MVKScopedModuleSPIRV vtxSPV(ctx.vertexModule);
	if (!getShaderOutputs(vtxSPV.get(), spv::ExecutionModelVertex, pVertexSS->pName, vtxOutputs, errorLog) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get vertex outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get vertex outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}
	MVKScopedModuleSPIRV teSPV(ctx.tessEvalModule);
	if (!getShaderInputs(teSPV.get(), spv::ExecutionModelTessellationEvaluation, pTessEvalSS->pName, teInputs, errorLog) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get tessellation evaluation inputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get tessellation evaluation inputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}

	// Filter out anything but builtins. We couldn't do this before because we needed to make sure
	// locations were assigned correctly.
	teInputs.erase(std::remove_if(teInputs.begin(), teInputs.end(), [](const SPIRVShaderInterfaceVariable& var) {
		return var.builtin != spv::BuiltInPosition && var.builtin != spv::BuiltInPointSize && var.builtin != spv::BuiltInClipDistance && var.builtin != spv::BuiltInCullDistance;
	}), teInputs.end());

	// Add shader stages.
	if (!addTessCtlShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, vtxOutputs, teInputs, pTessCtlSS, pTessCtlFB)) {
		[plDesc release];
		return nil;
	}

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	return plDesc;
}

// Returns a retained MTLRenderPipelineDescriptor for the last stage of a tessellated draw constructed from this instance, or nil if an error occurs.
// It is the responsibility of the caller to release the returned descriptor.
MTLRenderPipelineDescriptor* MVKGraphicsPipeline::newMTLTessRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																				  const SPIRVTessReflectionData& reflectData,
																				  SPIRVToMSLConversionConfiguration& shaderConfig,
																				  MVKGraphicsCompileContext& ctx,
																				  const VkPipelineShaderStageCreateInfo* pTessEvalSS,
																				  VkPipelineCreationFeedback* pTessEvalFB,
																				  const VkPipelineShaderStageCreateInfo* pFragmentSS,
																				  VkPipelineCreationFeedback* pFragmentFB,
																				  const VkPipelineShaderStageCreateInfo* pTessCtlSS) {
	MTLRenderPipelineDescriptor* plDesc = [MTLRenderPipelineDescriptor new];	// retained

	SPIRVShaderOutputs tcOutputs, teOutputs;
	SPIRVShaderInputs teInputs;
	std::string errorLog;
	MVKScopedModuleSPIRV tcSPV(ctx.tessCtlModule);
	if (!getShaderOutputs(tcSPV.get(), spv::ExecutionModelTessellationControl, pTessCtlSS->pName, tcOutputs, errorLog) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get tessellation control outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get tessellation control outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}
	MVKScopedModuleSPIRV teSPV(ctx.tessEvalModule);
	SPIRVToMSLConversionConfiguration teReflectCfg;
	teReflectCfg.options.entryPointStage = spv::ExecutionModelTessellationEvaluation;
	teReflectCfg.options.entryPointName = pTessEvalSS->pName;
	if (!getShaderOutputs(teSPV.get(), spv::ExecutionModelTessellationEvaluation, pTessEvalSS->pName, teOutputs, errorLog,
						  teReflectCfg.fixedSpecConstants, /*split64BitIntStageIO=*/true) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get tessellation evaluation outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get tessellation evaluation outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release]; return nil;
	}

	// Add shader stages. Compile tessellation evaluation shader before others just in case conversion changes anything...like rasterizaion disable.
	if (!addTessEvalShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, tcOutputs, pTessEvalSS, pTessEvalFB, pFragmentSS)) {
		[plDesc release];
		return nil;
	}

	// Fragment shader - only add if rasterization is enabled
	if (!addFragmentShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, teOutputs, pFragmentSS, pFragmentFB)) {
		[plDesc release];
		return nil;
	}

	// Tessellation state
	addTessellationToPipeline(plDesc, reflectData, pCreateInfo->pTessellationState);

	// Output
	addFragmentOutputToPipeline(plDesc, pCreateInfo, ctx);

	return plDesc;
}

// Returns a retained MTLComputePipelineDescriptor for the VS-as-compute feeder stage of an
// emulated geometry-shader draw, or nil if an error occurs. The feeder captures post-VS vertex
// records into the buffer the lowered GS (mesh stage) reads, so the vertex output interface is
// forced to be exactly the record's members: VS outputs the record does not contain are masked
// out, and the record's members are declared as next-stage inputs (padding any the VS lacks).
// The record member list comes from the GS->mesh lowering itself (_gsRecordNodes — the GS
// module's own reflection flattens per-vertex arrays, so it cannot provide true locations or
// recursive C++ struct layout), which is why the mesh stage must be converted before this is called.
// It is the responsibility of the caller to release the returned descriptor.
MTLComputePipelineDescriptor* MVKGraphicsPipeline::newMTLGSFeederStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																				 SPIRVToMSLConversionConfiguration& shaderConfig,
																				 MVKGraphicsCompileContext& ctx,
																				 const VkPipelineShaderStageCreateInfo* pVertexSS,
																				 VkPipelineCreationFeedback* pVertexFB,
																				 MVKMTLFunction* pVtxFunctions) {
	MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// retained
	shaderConfig.gsMaskedVertexOutputLocComps.clear();

	SPIRVShaderOutputs vtxOutputs;
	std::string errorLog;
	MVKScopedModuleSPIRV vtxSPV(ctx.vertexModule);
	SPIRVToMSLConversionConfiguration vtxReflectCfg;
	vtxReflectCfg.options.entryPointStage = spv::ExecutionModelVertex;
	vtxReflectCfg.options.entryPointName = pVertexSS->pName;
	if (!getShaderOutputs(vtxSPV.get(), spv::ExecutionModelVertex, pVertexSS->pName, vtxOutputs, errorLog,
						  vtxReflectCfg.fixedSpecConstants, /*split64BitIntStageIO=*/false) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get vertex outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get vertex outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release];
		return nil;
	}

	auto isCompositeKind = [](mvk::GSRecordNodeKind k) {
		return k == mvk::GSRecordNodeKind::Struct ||
		       k == mvk::GSRecordNodeKind::Array ||
		       k == mvk::GSRecordNodeKind::Matrix ||
		       k == mvk::GSRecordNodeKind::EmptyStruct1B;
	};
	auto spirBaseTypeForRecordScalar = [](mvk::GSRecordScalarKind s) -> SPIRType::BaseType {
		switch (s) {
			case mvk::GSRecordScalarKind::Float32: return SPIRType::Float;
			case mvk::GSRecordScalarKind::Int32:   return SPIRType::Int;
			case mvk::GSRecordScalarKind::UInt32:  return SPIRType::UInt;
			case mvk::GSRecordScalarKind::Float16: return SPIRType::Half;
			case mvk::GSRecordScalarKind::Int16:   return SPIRType::Short;
			case mvk::GSRecordScalarKind::UInt16:  return SPIRType::UShort;
			case mvk::GSRecordScalarKind::Int8:    return SPIRType::SByte;
			case mvk::GSRecordScalarKind::UInt8:   return SPIRType::UByte;
			case mvk::GSRecordScalarKind::Int64:   return SPIRType::Int64;
			case mvk::GSRecordScalarKind::UInt64:  return SPIRType::UInt64;
			case mvk::GSRecordScalarKind::Float64: return SPIRType::Double;
		}
		return SPIRType::Float;
	};

	std::vector<uint32_t> gsRootIndices;
	bool hasCompositeGSRoot = false;
	for (uint32_t ni = 0; ni < ctx.gsRecordNodes.size(); ++ni) {
		if (ctx.gsRecordNodes[ni].isRoot) {
			gsRootIndices.push_back(ni);
			if (isCompositeKind(ctx.gsRecordNodes[ni].kind)) { hasCompositeGSRoot = true; }
		}
	}

	// Fast O(types-section) word scan stopping at the first OpFunction (< 5 us): returns true
	// iff the VS declares any non-builtin Output variable whose pointee is OpTypeArray,
	// OpTypeMatrix, or a non-builtin OpTypeStruct (including EmptyStruct1B). Skips the full
	// SPIRV-Tools BuildModule double-parse on simple scalar/vector VSes when !hasCompositeGSRoot.
	auto spirvMayHaveCompositeOutput = [](const std::vector<uint32_t>& spv) -> bool {
		if (spv.size() < 5u || spv[0] != 0x07230203u) { return true; }
		std::unordered_set<uint32_t> builtinIds, structHasBuiltin, structHasLoc, compositeTypes;
		std::unordered_map<uint32_t, uint32_t> outPtrPointee;
		std::vector<std::pair<uint32_t, uint32_t>> outVars;  // (ptrTypeId, varId)
		size_t idx = 5u;
		while (idx < spv.size()) {
			uint32_t hdr = spv[idx];
			uint32_t wc = hdr >> 16;
			uint32_t op = hdr & 0xFFFFu;
			if (wc == 0u || wc > spv.size() - idx) { return true; }
			if (op == uint32_t(spv::OpFunction)) { break; }
			switch (op) {
				case uint32_t(spv::OpGroupDecorate):
				case uint32_t(spv::OpGroupMemberDecorate):
					return true;  // conservative fallback for decoration groups
				case uint32_t(spv::OpDecorate):
					if (wc >= 3u && spv[idx + 2u] == uint32_t(spv::DecorationBuiltIn)) {
						builtinIds.insert(spv[idx + 1u]);
					}
					break;
				case uint32_t(spv::OpMemberDecorate):
					if (wc >= 4u) {
						uint32_t dec = spv[idx + 3u];
						if (dec == uint32_t(spv::DecorationBuiltIn)) { structHasBuiltin.insert(spv[idx + 1u]); }
						else if (dec == uint32_t(spv::DecorationLocation)) { structHasLoc.insert(spv[idx + 1u]); }
					}
					break;
				case uint32_t(spv::OpTypeArray):
				case uint32_t(spv::OpTypeMatrix):
					if (wc >= 2u) { compositeTypes.insert(spv[idx + 1u]); }
					break;
				case uint32_t(spv::OpTypeStruct):
					if (wc >= 2u) {
						uint32_t sid = spv[idx + 1u];
						if (!structHasBuiltin.count(sid) || structHasLoc.count(sid)) {
							compositeTypes.insert(sid);
						}
					}
					break;
				case uint32_t(spv::OpTypePointer):
					if (wc >= 4u && spv[idx + 2u] == uint32_t(spv::StorageClassOutput)) {
						outPtrPointee[spv[idx + 1u]] = spv[idx + 3u];
					}
					break;
				case uint32_t(spv::OpVariable):
					if (wc >= 4u && spv[idx + 3u] == uint32_t(spv::StorageClassOutput)) {
						outVars.emplace_back(spv[idx + 1u], spv[idx + 2u]);
					}
					break;
				default:
					break;
			}
			idx += wc;
		}
		if (compositeTypes.empty()) { return false; }
		for (const auto& ov : outVars) {
			if (builtinIds.count(ov.second)) { continue; }
			auto pit = outPtrPointee.find(ov.first);
			if (pit != outPtrPointee.end() && compositeTypes.count(pit->second)) { return true; }
		}
		return false;
	};

	// Reflect VS recursive output nodes for composite VS<->GS ABI parity & EmptyStruct1B detection.
	std::vector<mvk::MVKGSRecordNode> vsNodes;
	std::vector<uint32_t> vsRootIndices;
	bool hasVSNodes = false;
	if (hasCompositeGSRoot || ((!gsRootIndices.empty() || !vtxOutputs.empty()) && spirvMayHaveCompositeOutput(vtxSPV.get()))) {
		std::string vsNodeErr;
		if (mvk::getShaderOutputRecordNodes(vtxSPV.get(), spv::ExecutionModelVertex, pVertexSS->pName,
											vsNodes, vsNodeErr, vtxReflectCfg.fixedSpecConstants,
											shaderConfig.options.mslOptions.demote_fp64_to_fp32)) {
			hasVSNodes = true;
			for (uint32_t ni = 0; ni < vsNodes.size(); ++ni) {
				if (vsNodes[ni].isRoot) { vsRootIndices.push_back(ni); }
			}
		} else if (hasCompositeGSRoot) {
			if (!ctx.isTwinCompile) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "Failed to reflect vertex composite output layout: %s", vsNodeErr.c_str()));
			}
			[plDesc release];
			return nil;
		}
	}

	// Mask every VS user output (location, component) whose 32-bit component occupancy does not
	// overlap any GS record root node covering that location (eliminates partial-
	// location over-emission shear when VS writes extra components at a shared Location).
	auto outOverlapsGSRecord = [&](uint32_t outLoc, uint32_t outComp, uint32_t outVecWidth, SPIRType::BaseType baseType) -> bool {
		bool is64 = (baseType == SPIRType::Int64 || baseType == SPIRType::UInt64 || baseType == SPIRType::Double);
		uint32_t compWidth = is64 ? std::min<uint32_t>(std::max<uint32_t>(outVecWidth, 1u) * 2u, 4u)
		                          : std::max<uint32_t>(outVecWidth, 1u);
		uint8_t outMask = (outComp < 4u) ? uint8_t((((1u << compWidth) - 1u) << outComp) & 0x0Fu) : 0x0Fu;
		uint32_t outSpan = (is64 && outVecWidth >= 3u) ? 2u : 1u;
		for (uint32_t ri : gsRootIndices) {
			const auto& gn = ctx.gsRecordNodes[ri];
			uint32_t span = mvk::gsRecordNodeLocationSpan(ctx.gsRecordNodes, ri);
			if (gn.kind == mvk::GSRecordNodeKind::EmptyStruct1B) {
				if (outLoc == gn.location) { return true; }
				continue;
			}
			if (span == 0u) { continue; }
			if (outLoc + outSpan <= gn.location || outLoc >= gn.location + span) { continue; }
			if (span > 1u || outSpan > 1u || isCompositeKind(gn.kind)) { return true; }
			if ((gn.componentMask & outMask) != 0u) { return true; }
		}
		return false;
	};
	for (auto& out : vtxOutputs) {
		if (out.builtin != spv::BuiltInMax) { continue; }		// builtins are masked via the flag below
		if (outOverlapsGSRecord(out.location, out.component, out.vecWidth, out.baseType)) { continue; }
		std::pair<uint32_t, uint32_t> locComp{ out.location, out.component };
		if ( !mvkContains(shaderConfig.gsMaskedVertexOutputLocComps, locComp) ) {
			shaderConfig.gsMaskedVertexOutputLocComps.push_back(locComp);
		}
	}
	// Also mask any VS EmptyStruct1B output absent from the GS record (flatten-based vtxOutputs
	// omits 0-leaf empty structs, while CompilerMSL still emits 1 B `struct _N {}` in main0_out).
	std::vector<uint32_t> vsEmptyStructLocs;
	if (hasVSNodes) {
		for (uint32_t vri : vsRootIndices) {
			const auto& vn = vsNodes[vri];
			if (vn.kind != mvk::GSRecordNodeKind::EmptyStruct1B) { continue; }
			bool gsHasEmptyAtLoc = false;
			for (uint32_t gri : gsRootIndices) {
				if (ctx.gsRecordNodes[gri].location == vn.location &&
					ctx.gsRecordNodes[gri].kind == mvk::GSRecordNodeKind::EmptyStruct1B) {
					gsHasEmptyAtLoc = true;
					break;
				}
			}
			if (gsHasEmptyAtLoc) {
				vsEmptyStructLocs.push_back(vn.location);
			} else {
				std::pair<uint32_t, uint32_t> locComp{ vn.location, 0u };
				if ( !mvkContains(shaderConfig.gsMaskedVertexOutputLocComps, locComp) ) {
					shaderConfig.gsMaskedVertexOutputLocComps.push_back(locComp);
				}
			}
		}
	}

	// Verify composite VS<->GS layout parity for all unmasked composite roots so nested-struct
	// alignment or tail-padding mismatches fail cleanly instead of silently shearing main0_out.
	if (hasVSNodes && !gsRootIndices.empty()) {
		auto alignUp = [](uint32_t v, uint32_t a) -> uint32_t {
			return (a <= 1u) ? v : ((v + a - 1u) & ~(a - 1u));
		};
		auto isVSRootMasked = [&](uint32_t vri) -> bool {
			const auto& vn = vsNodes[vri];
			if (vn.kind == mvk::GSRecordNodeKind::EmptyStruct1B) {
				return mvkContains(shaderConfig.gsMaskedVertexOutputLocComps, std::pair<uint32_t, uint32_t>{ vn.location, 0u });
			}
			if (vn.kind == mvk::GSRecordNodeKind::ComponentVec) {
				for (uint32_t ci = 0; ci < vn.arrayCount && (vn.firstChild + ci) < vsNodes.size(); ++ci) {
					const auto& ch = vsNodes[vn.firstChild + ci];
					if (!mvkContains(shaderConfig.gsMaskedVertexOutputLocComps,
									 std::pair<uint32_t, uint32_t>{ ch.location, uint32_t(ch.component) })) {
						return false;
					}
				}
				return true;
			}
			return mvkContains(shaderConfig.gsMaskedVertexOutputLocComps,
							   std::pair<uint32_t, uint32_t>{ vn.location, uint32_t(vn.component) });
		};
		for (uint32_t gri : gsRootIndices) {
			const auto& gn = ctx.gsRecordNodes[gri];
			if (!isCompositeKind(gn.kind)) { continue; }
			uint32_t gSpan = mvk::gsRecordNodeLocationSpan(ctx.gsRecordNodes, gri);
			std::vector<uint32_t> overlapVS;
			for (uint32_t vri : vsRootIndices) {
				if (isVSRootMasked(vri)) { continue; }
				const auto& vn = vsNodes[vri];
				uint32_t vSpan = mvk::gsRecordNodeLocationSpan(vsNodes, vri);
				if (gn.kind == mvk::GSRecordNodeKind::EmptyStruct1B) {
					if (vn.location == gn.location) { overlapVS.push_back(vri); }
				} else if (vSpan > 0u && !(vn.location + vSpan <= gn.location || vn.location >= gn.location + gSpan)) {
					overlapVS.push_back(vri);
				}
			}
			if (overlapVS.empty()) { continue; }	// Wholly omitted by VS -> synthesized via composite_byte_size/align
			bool match = false;
			if (overlapVS.size() == 1u) {
				const auto& vn = vsNodes[overlapVS[0]];
				uint32_t vSpan = mvk::gsRecordNodeLocationSpan(vsNodes, overlapVS[0]);
				if (vn.location == gn.location && vSpan == gSpan &&
					vn.byteSize == gn.byteSize && vn.byteAlign == gn.byteAlign) {
					match = true;
				}
			} else {
				// Multiple VS roots spanning a composite GS root (e.g. VS flat members vs GS Array/Matrix):
				// verify exact packed Metal C++ footprint & alignment parity.
				uint32_t cursor = 0u, maxAl = 1u;
				for (uint32_t vri : overlapVS) {
					const auto& vn = vsNodes[vri];
					uint32_t al = std::max<uint32_t>(vn.byteAlign, 1u);
					cursor = alignUp(cursor, al) + vn.byteSize;
					maxAl = std::max(maxAl, al);
				}
				uint32_t packedSize = alignUp(cursor, maxAl);
				if (vsNodes[overlapVS.front()].location == gn.location &&
					cursor == gn.byteSize && packedSize == gn.byteSize && maxAl == gn.byteAlign) {
					match = true;
				}
			}
			if (!match) {
				if (!ctx.isTwinCompile) {
					setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
													   "Vertex-to-geometry composite varying layout mismatch at location %u (GS expects %u B align %u).",
													   gn.location, gn.byteSize, gn.byteAlign));
				}
				[plDesc release];
				return nil;
			}
		}
		// Also guard the symmetric case: an unmasked VS composite root overlapping >= 1 GS root
		// (including 1-root subset reads where masking higher locations cannot shrink a composite
		// rooted at vn.location in CompilerMSL's main0_out).
		for (uint32_t vri : vsRootIndices) {
			if (isVSRootMasked(vri)) { continue; }
			const auto& vn = vsNodes[vri];
			if (!isCompositeKind(vn.kind) || vn.kind == mvk::GSRecordNodeKind::EmptyStruct1B) { continue; }
			uint32_t vSpan = mvk::gsRecordNodeLocationSpan(vsNodes, vri);
			std::vector<uint32_t> overlapGS;
			for (uint32_t gri : gsRootIndices) {
				const auto& gn = ctx.gsRecordNodes[gri];
				uint32_t gSpan = mvk::gsRecordNodeLocationSpan(ctx.gsRecordNodes, gri);
				if (gSpan > 0u && !(gn.location + gSpan <= vn.location || gn.location >= vn.location + vSpan)) {
					overlapGS.push_back(gri);
				}
			}
			if (!overlapGS.empty()) {
				uint32_t cursor = 0u, maxAl = 1u;
				for (uint32_t gri : overlapGS) {
					const auto& gn = ctx.gsRecordNodes[gri];
					uint32_t al = std::max<uint32_t>(gn.byteAlign, 1u);
					cursor = alignUp(cursor, al) + gn.byteSize;
					maxAl = std::max(maxAl, al);
				}
				uint32_t packedSize = alignUp(cursor, maxAl);
				if (ctx.gsRecordNodes[overlapGS.front()].location != vn.location ||
					cursor != vn.byteSize || packedSize != vn.byteSize || maxAl != vn.byteAlign) {
					if (!ctx.isTwinCompile) {
						setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
														   "Vertex composite output at location %u (%u B align %u) does not match geometry input layout (%u B align %u).",
														   vn.location, vn.byteSize, vn.byteAlign, packedSize, maxAl));
					}
					[plDesc release];
					return nil;
				}
			}
		}
	}

	shaderConfig.gsMaskVertexOutputBuiltins = true;
	// gl_in builtins the GS reads (beyond gl_Position) are record members: keep the matching VS
	// outputs unmasked so the capture carries their values (gl_in plumb-through).
	shaderConfig.gsKeptVertexOutputBuiltins = ctx.gsInputBuiltins;

	// Helper: when the VS partially writes a location L, inherit the VS's existing scalar baseType
	// so CompilerMSL widens meta.location_meta[L] without a heterogeneous type conflict.
	auto inheritedVSBaseTypeAt = [&](uint32_t loc, SPIRType::BaseType fallback) -> SPIRType::BaseType {
		for (const auto& out : vtxOutputs) {
			if (out.builtin == spv::BuiltInMax && out.location == loc &&
				!mvkContains(shaderConfig.gsMaskedVertexOutputLocComps,
							 std::pair<uint32_t, uint32_t>{ out.location, out.component })) {
				return out.baseType;
			}
		}
		return fallback;
	};

	// Next-stage inputs = the record's user root nodes + gl_Position + plumbed gl_in builtins.
	SPIRVShaderInputs recordInputs;
	uint32_t maxRecordLoc = 0;
	for (uint32_t gri : gsRootIndices) {
		const auto& gn = ctx.gsRecordNodes[gri];
		uint32_t span = mvk::gsRecordNodeLocationSpan(ctx.gsRecordNodes, gri);
		maxRecordLoc = std::max(maxRecordLoc, gn.location + (span > 0u ? span - 1u : 0u));
		if (gn.kind == mvk::GSRecordNodeKind::ScalarOrVector) {
			SPIRVShaderInterfaceVariable var = {};
			var.baseType = inheritedVSBaseTypeAt(gn.location, spirBaseTypeForRecordScalar(gn.scalar));
			var.vecWidth = gn.vecWidth ? gn.vecWidth : 1u;
			var.location = gn.location;
			var.component = gn.component;
			var.builtin = spv::BuiltInMax;
			var.isUsed = true;
			recordInputs.push_back(var);
		} else if (gn.kind == mvk::GSRecordNodeKind::ComponentVec) {
			for (uint32_t ci = 0; ci < gn.arrayCount && (gn.firstChild + ci) < ctx.gsRecordNodes.size(); ++ci) {
				const auto& ch = ctx.gsRecordNodes[gn.firstChild + ci];
				SPIRVShaderInterfaceVariable var = {};
				var.baseType = inheritedVSBaseTypeAt(ch.location, spirBaseTypeForRecordScalar(ch.scalar));
				var.vecWidth = ch.vecWidth ? ch.vecWidth : 1u;
				var.location = ch.location;
				var.component = ch.component;
				var.builtin = spv::BuiltInMax;
				var.isUsed = true;
				recordInputs.push_back(var);
			}
		} else {
			// Composite root (Struct, Array, Matrix, EmptyStruct1B):
			// If VS already declares an EmptyStruct1B at this location, do NOT emit a synthetic
			// 1 B pad (location_outputs_in_use does not track 0-location structs, so emitting a pad
			// would duplicate the 1-byte member). For all other wholly-unwritten composites,
			// compositeByteSize/Align causes spirv_msl.cpp to synthesize spvUnsafeArray<T_Al, Sz/Al>.
			if (gn.kind == mvk::GSRecordNodeKind::EmptyStruct1B && mvkContains(vsEmptyStructLocs, gn.location)) {
				continue;
			}
			SPIRVShaderInterfaceVariable var = {};
			var.baseType = SPIRType::UInt;
			var.vecWidth = 1;
			var.location = gn.location;
			var.component = 0;
			var.builtin = spv::BuiltInMax;
			var.compositeByteSize = gn.byteSize;
			var.compositeByteAlign = gn.byteAlign;
			var.isUsed = true;
			recordInputs.push_back(var);
		}
	}
	{
		SPIRVShaderInterfaceVariable pos = {};
		pos.baseType = SPIRType::Float;
		pos.vecWidth = 4;
		pos.location = gsRootIndices.empty() ? 0 : maxRecordLoc + 1;	// non-colliding; matched by builtin
		pos.builtin = spv::BuiltInPosition;
		pos.isUsed = true;
		recordInputs.push_back(pos);
	}
	if (ctx.gsInputBuiltins & mvk::kGSInputBuiltinPointSize) {
		// The GS reads gl_in[].gl_PointSize: a float record member follows gl_Position, so the
		// capture struct must declare (and pad, if the VS never writes it) the PointSize builtin.
		SPIRVShaderInterfaceVariable ps = {};
		ps.baseType = SPIRType::Float;
		ps.vecWidth = 1;
		ps.location = recordInputs.back().location + 1;	// non-colliding; matched by builtin
		ps.builtin = spv::BuiltInPointSize;
		ps.isUsed = true;
		recordInputs.push_back(ps);
	}
	// The GS reads gl_in[].gl_ClipDistance / gl_CullDistance: the record carries one scalar float
	// member per element after gl_Position (+PointSize), byte-matching the capture struct's
	// spvUnsafeArray<float, N>. Declared per-element, the shape the tess input path already feeds
	// through add_msl_shader_output. Unlike PointSize there is no single-float pad for a missing
	// VS output, so the VS must declare the same array — verified against its reflection: a
	// length mismatch would silently shear every record member after the array.
	auto addDistanceInputs = [&](spv::BuiltIn builtin, uint32_t gsLen, const char* name) -> bool {
		uint32_t vsLen = 0;
		for (auto& out : vtxOutputs) { if (out.builtin == builtin) { vsLen++; } }
		if (vsLen != gsLen) {
			if (!ctx.isTwinCompile) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "Geometry shader reads gl_in %s[%u] but the vertex shader declares %u element(s).",
												   name, gsLen, vsLen));
			}
			return false;
		}
		for (uint32_t i = 0; i < gsLen; ++i) {
			SPIRVShaderInterfaceVariable dv = {};
			dv.baseType = SPIRType::Float;
			dv.vecWidth = 1;
			dv.location = recordInputs.back().location + 1;	// non-colliding; matched by builtin
			dv.builtin = builtin;
			dv.isUsed = true;
			recordInputs.push_back(dv);
		}
		return true;
	};
	if (ctx.gsInputBuiltins & mvk::kGSInputBuiltinClipDistance) {
		if (!addDistanceInputs(spv::BuiltInClipDistance, ctx.gsInputClipDistances, "gl_ClipDistance")) {
			[plDesc release];
			return nil;
		}
	}
	if (ctx.gsInputBuiltins & mvk::kGSInputBuiltinCullDistance) {
		if (!addDistanceInputs(spv::BuiltInCullDistance, ctx.gsInputCullDistances, "gl_CullDistance")) {
			[plDesc release];
			return nil;
		}
	}

	// Add shader stages.
	if (!addVertexShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, recordInputs, pVertexSS, pVertexFB, pVtxFunctions)) {
		[plDesc release];
		return nil;
	}

	// The GS draw path unconditionally binds the captured-record buffer to the mesh stage
	// (mvkEncodeGSMeshDispatch dereferences it): a VS with NO outputs at all (a class-2 GS
	// synthesizes its own positions and reads nothing) reflects no capture struct, so the
	// Output implicit buffer would stay unmarked and the draw would deref a null allocation.
	// Mark it needed for every geometry pipeline; the capture-less feeder simply never writes it.
	ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.add(MVKImplicitBuffer::Output);

	// Vertex input
	plDesc.stageInputDescriptor = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	if (!addVertexInputToPipeline(plDesc.stageInputDescriptor, pCreateInfo->pVertexInputState, shaderConfig, ctx)) {
		[plDesc release];
		return nil;
	}
	plDesc.stageInputDescriptor.indexBufferIndex = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids[MVKImplicitBuffer::Index];

	plDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	return plDesc;
}

// Returns a retained MTLComputePipelineDescriptor for the VS-as-compute capture stage of a
// transform-feedback draw (Transform feedback tier A), or nil if an error occurs. Unlike the tessellation
// vertex stage and the GS feeder, nothing downstream consumes the captured records — the capture
// buffer exists only because capture_output_to_buffer is what establishes the record index, which
// doubles as the transform-feedback vertex index. So no next-stage input list is supplied, and
// SPIRV-Cross shapes the record from the VS's own outputs.
// It is the responsibility of the caller to release the returned descriptor.
MTLComputePipelineDescriptor* MVKGraphicsPipeline::newMTLXfbCaptureStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																				   SPIRVToMSLConversionConfiguration& shaderConfig,
																				   MVKGraphicsCompileContext& ctx,
																				   const VkPipelineShaderStageCreateInfo* pVertexSS,
																				   VkPipelineCreationFeedback* pVertexFB,
																				   MVKMTLFunction* pVtxFunctions) {
	MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// retained

	SPIRVShaderInputs noNextStageInputs;
	if (!addVertexShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, noNextStageInputs, pVertexSS, pVertexFB, pVtxFunctions)) {
		[plDesc release];
		return nil;
	}

	// Vertex input
	plDesc.stageInputDescriptor = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	if (!addVertexInputToPipeline(plDesc.stageInputDescriptor, pCreateInfo->pVertexInputState, shaderConfig, ctx)) {
		[plDesc release];
		return nil;
	}
	plDesc.stageInputDescriptor.indexBufferIndex = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids[MVKImplicitBuffer::Index];

	plDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	return plDesc;
}

// Returns a retained MTLMeshRenderPipelineDescriptor for the render stage of an emulated
// geometry-shader draw (mesh function = the GS lowered by the GS->mesh transform), or nil if an
// error occurs. It is the responsibility of the caller to release the returned descriptor.
MTLMeshRenderPipelineDescriptor* MVKGraphicsPipeline::newMTLGSMeshRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																						SPIRVToMSLConversionConfiguration& shaderConfig,
																						MVKGraphicsCompileContext& ctx,
																						const VkPipelineShaderStageCreateInfo* pGeometrySS,
																						VkPipelineCreationFeedback* pGeometryFB,
																						const VkPipelineShaderStageCreateInfo* pFragmentSS,
																						VkPipelineCreationFeedback* pFragmentFB) {
	MTLMeshRenderPipelineDescriptor* plDesc = [MTLMeshRenderPipelineDescriptor new];	// retained

	SPIRVShaderOutputs gsOutputs;
	std::string errorLog;
	MVKScopedModuleSPIRV gsSPV(ctx.geometryModule);
	SPIRVToMSLConversionConfiguration gsReflectCfg;
	gsReflectCfg.options.entryPointStage = spv::ExecutionModelGeometry;
	gsReflectCfg.options.entryPointName = pGeometrySS->pName;
	if (!getShaderOutputs(gsSPV.get(), spv::ExecutionModelGeometry, pGeometrySS->pName, gsOutputs, errorLog,
						  gsReflectCfg.fixedSpecConstants, /*split64BitIntStageIO=*/true) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get geometry outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get geometry outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release];
		return nil;
	}

	// Add shader stages. Compile the geometry (mesh) function before the fragment stage just in
	// case conversion changes anything...like rasterization disable.
	if (!addGeometryShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, pGeometrySS, pGeometryFB, pFragmentSS)) {
		[plDesc release];
		return nil;
	}

	// Fragment shader - only add if rasterization is enabled
	if (!addFragmentShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, gsOutputs, pFragmentSS, pFragmentFB)) {
		[plDesc release];
		return nil;
	}

	// Output
	addFragmentOutputToPipeline(plDesc, pCreateInfo, ctx);

	// Metal does not allow the name of the pipeline to be changed after it has been created,
	// and we need to create the Metal pipeline immediately to provide error feedback to app.
	// The best we can do at this point is set the pipeline name from the layout.
	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	// capture the fully populated MTLMeshRenderPipelineDescriptor (with fragment
	// shader, attachment formats, blending, rasterizationEnabled, and TG hints) for lazy argbuf
	// fallback if a bound GS set is later copy-tainted via vkCopyDescriptorSets(!GS -> GS).
	if (ctx.gsArgBufFallback) {
		MTLMeshRenderPipelineDescriptor* tmpl = [plDesc copy];	// retained
		tmpl.meshFunction = nil;
		tmpl.binaryArchives = nil;
		std::lock_guard<std::mutex> fbLk(ctx.gsArgBufFallback->lock);
		ctx.gsArgBufFallback->templateDesc = tmpl;
	}

	return plDesc;
}

static constexpr const char* getImplicitBufferName(MVKImplicitBuffer buffer) {
	switch (buffer) {
		case MVKImplicitBuffer::PushConstant:   return "push constant";
		case MVKImplicitBuffer::Swizzle:        return "swizzle";
		case MVKImplicitBuffer::BufferSize:     return "buffer size";
		case MVKImplicitBuffer::DynamicOffset:  return "dynamic offset";
		case MVKImplicitBuffer::ViewRange:      return "view range";
		case MVKImplicitBuffer::EmulatedReversedDepthViewport: return "emulated reversed-depth viewport";
		case MVKImplicitBuffer::Atomic64LockTable: return "atomic64 lock-table address";
		case MVKImplicitBuffer::RobustZero:     return "robust zero";
		case MVKImplicitBuffer::IndirectParams: return "indirect parameter";
		case MVKImplicitBuffer::Output:         return "per-vertex output";
		case MVKImplicitBuffer::PatchOutput:    return "per-patch output";
		case MVKImplicitBuffer::TessLevel:      return "tessellation level";
		case MVKImplicitBuffer::Index:          return "index";
		case MVKImplicitBuffer::DispatchBase:   return "dispatch base";
		case MVKImplicitBuffer::DrawId:         return "draw ID";
		case MVKImplicitBuffer::VertexRobustness: return "vertex-input bounds";
		case MVKImplicitBuffer::XfbBuffer0:     return "transform-feedback capture 0";
		case MVKImplicitBuffer::XfbBuffer1:     return "transform-feedback capture 1";
		case MVKImplicitBuffer::XfbBuffer2:     return "transform-feedback capture 2";
		case MVKImplicitBuffer::XfbBuffer3:     return "transform-feedback capture 3";
		case MVKImplicitBuffer::XfbParams:      return "transform-feedback parameter";
		case MVKImplicitBuffer::Count:          break;
	}
	assert(0);
	return "unknown";
}

static bool verifyImplicitBuffers(MVKImplicitBufferBindings& buffers, const char* stageName, uint32_t limit, MVKPipeline* pipeline, bool setPipelineResult = true) {
	static constexpr MVKImplicitBufferList ignored = MVKImplicitBuffer::PushConstant; // Push constants are in the main buffer area
	for (MVKImplicitBuffer needed : buffers.needed.removingAll(ignored)) {
		// Below limit means the index collides with the descriptor buffers; the sentinel means the
		// slot ran off the end of the Metal buffer range. Either way there is nowhere to bind it.
		if (buffers.ids[needed] == kMVKImplicitBufferIndexInvalid || buffers.ids[needed] < limit) {
			VkResult err = pipeline->reportError(VK_ERROR_INITIALIZATION_FAILED, "%s shader requires %s buffer, but there is no free slot to pass it.", stageName, getImplicitBufferName(needed));
			if (setPipelineResult) {
				pipeline->setConfigurationResult(err);
			}
			return false;
		}
	}
	return true;
}

static void addCommonImplicitBuffersToShaderConfig(SPIRVToMSLConversionConfiguration& dst, const MVKOnePerEnumEntry<uint8_t, MVKImplicitBuffer>& src) {
	dst.options.mslOptions.swizzle_buffer_index = src[MVKImplicitBuffer::Swizzle];
	dst.options.mslOptions.buffer_size_buffer_index = src[MVKImplicitBuffer::BufferSize];
	dst.options.mslOptions.dynamic_offsets_buffer_index = src[MVKImplicitBuffer::DynamicOffset];
}

static void setEmulatedReversedDepthViewportConfig(SPIRVToMSLConversionConfiguration& shaderConfig, const MVKOnePerEnumEntry<uint8_t, MVKImplicitBuffer>& implicit, bool enable) {
	shaderConfig.options.mslOptions.emulate_reversed_depth_viewport = enable;
	shaderConfig.options.mslOptions.reversed_depth_viewport_buffer_index = enable ? implicit[MVKImplicitBuffer::EmulatedReversedDepthViewport] : 0;
}

bool MVKGraphicsPipeline::verifyImplicitBuffers(MVKShaderStage stage, MVKGraphicsCompileContext& ctx) {
	const char* stageNames[] = {
		_isMeshShaderPipeline ? "Task" : "Vertex",
		"Tessellation control",
		"Tessellation evaluation",
		_isMeshShaderPipeline ? "Mesh" : "Geometry",
		"Fragment"
	};

	return ::verifyImplicitBuffers(ctx.stageResources[stage].implicitBuffers, stageNames[stage], ctx.stageDirectBufferCounts[stage], this, !ctx.isTwinCompile);
}

// Adds a vertex shader to the pipeline description.
bool MVKGraphicsPipeline::addVertexShaderToPipeline(MTLRenderPipelineDescriptor* plDesc,
													const VkGraphicsPipelineCreateInfo* pCreateInfo,
													SPIRVToMSLConversionConfiguration& shaderConfig,
													MVKGraphicsCompileContext& ctx,
													const VkPipelineShaderStageCreateInfo* pVertexSS,
													VkPipelineCreationFeedback* pVertexFB,
													const VkPipelineShaderStageCreateInfo*& pFragmentSS) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelVertex;
	shaderConfig.options.entryPointName = pVertexSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.shader_output_buffer_index = implicit[MVKImplicitBuffer::Output];
	shaderConfig.options.mslOptions.view_mask_buffer_index = implicit[MVKImplicitBuffer::ViewRange];
	shaderConfig.options.mslOptions.draw_id_buffer_index = implicit[MVKImplicitBuffer::DrawId];
	shaderConfig.options.mslOptions.capture_output_to_buffer = false;
	shaderConfig.options.mslOptions.disable_rasterization = !_isRasterizing;
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, getPhysicalDevice()->shouldEmulateReversedDepthViewport());
	addVertexInputToShaderConversionConfig(shaderConfig, pCreateInfo, ctx);

	// Whether this buffer is needed is a device/config answer rather than a reflected one, so mark
	// it and verify before compiling: its index has already been baked into the config above, and
	// verifying only afterwards lets an unassigned index reach the shader, where it surfaces as the
	// Metal compiler rejecting an out-of-range buffer() instead of as the reject naming the buffer
	// that had no slot. The buffers only reflection can answer for are left to the verify below.
	ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.set(MVKImplicitBuffer::EmulatedReversedDepthViewport, shaderConfig.options.mslOptions.emulate_reversed_depth_viewport);
	if ( !verifyImplicitBuffers(kMVKShaderStageVertex, ctx) ) { return false; }

	id<MTLLibrary> rawMTLLib = nil;
	MTLFunctionConstantValues* baseFCVals = nil;
	MVKMTLFunction func = getMTLFunction(shaderConfig, pVertexSS, pVertexFB, ctx.vertexModule, "Vertex", ctx,
										 ctx.allowSamplerRecordFC ? &rawMTLLib : nullptr,
										 nullptr,
										 ctx.allowSamplerRecordFC ? &baseFCVals : nullptr);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	plDesc.vertexFunction = mtlFunc;
	if ( !mtlFunc ) {
		if (baseFCVals) {
			@synchronized (getMTLDevice()) { [baseFCVals release]; }
		}
		return false;
	}

	auto& funcRslts = func.shaderConversionResults;
	if (baseFCVals) {
		@synchronized (getMTLDevice()) { [baseFCVals release]; }
	}
	plDesc.rasterizationEnabled = !funcRslts.isRasterizationDisabled;
	populateResourceUsage(ctx.stageResources[kMVKShaderStageVertex], shaderConfig, funcRslts, spv::ExecutionModelVertex, this);
	_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageVertex].bindScript, shaderConfig, spv::ExecutionModelVertex);

	if (funcRslts.isRasterizationDisabled) {
		pFragmentSS = nullptr;
	}

	return verifyImplicitBuffers(kMVKShaderStageVertex, ctx);
}

// Adds a vertex shader compiled as a compute kernel to the pipeline description.
bool MVKGraphicsPipeline::addVertexShaderToPipeline(MTLComputePipelineDescriptor* plDesc,
													const VkGraphicsPipelineCreateInfo* pCreateInfo,
													SPIRVToMSLConversionConfiguration& shaderConfig,
													MVKGraphicsCompileContext& ctx,
													SPIRVShaderInputs& tcInputs,
													const VkPipelineShaderStageCreateInfo* pVertexSS,
													VkPipelineCreationFeedback* pVertexFB,
													MVKMTLFunction* pVtxFunctions) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids;
	struct MVKScopedComputeVertexDrawIdGuard {
		SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& opts;
		uint32_t priorDrawIdIdx;
		explicit MVKScopedComputeVertexDrawIdGuard(SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& o)
			: opts(o), priorDrawIdIdx(o.draw_id_buffer_index) {}
		~MVKScopedComputeVertexDrawIdGuard() { opts.draw_id_buffer_index = priorDrawIdIdx; }
	};
	MVKScopedComputeVertexDrawIdGuard drawIdGuard(shaderConfig.options.mslOptions);
	shaderConfig.options.entryPointStage = spv::ExecutionModelVertex;
	shaderConfig.options.entryPointName = pVertexSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.draw_id_buffer_index = implicit[MVKImplicitBuffer::DrawId];
	shaderConfig.options.mslOptions.shader_index_buffer_index = implicit[MVKImplicitBuffer::Index];
	shaderConfig.options.mslOptions.shader_output_buffer_index = implicit[MVKImplicitBuffer::Output];
	shaderConfig.options.mslOptions.capture_output_to_buffer = true;
	shaderConfig.options.mslOptions.vertex_for_tessellation = true;
	shaderConfig.options.mslOptions.disable_rasterization = true;
	// This stage does not rasterize, so a fragment fixed sample mask is meaningless here — but it is
	// not inert: SPIRV-Cross's build_implicit_builtins() injects a gl_SampleMask OUTPUT whenever one
	// is set, and on a capture pass that output joins the captured record, widening its stride (32 ->
	// 48 B for a {int, float4} record) past the stride the consuming stage was lowered against.
	// shaderConfig is shared across stages and addFragmentShaderToPipeline only ever SETS this field,
	// so on the GS path — where the mesh raster descriptor, fragment included, is built before the
	// feeder by design (the lowering shapes the feeder's record) — the fragment's mask leaks in here
	// and silently corrupts every record after index 0. The mask is emitted by the fragment shader,
	// which is where it belongs. Tess/xfb convert this stage before the fragment one, so for them
	// clearing it is a no-op.
	shaderConfig.options.mslOptions.additional_fixed_sample_mask = 0xffffffffu;
	// Transform feedback tier A: on an xfb pipeline this same VS-as-compute capture pass also stores the
	// Xfb-decorated outputs to the bound capture buffers. The record index the capture establishes
	// is the transform-feedback vertex index, which is why xfb rides this path and not the raster
	// vertex stage. Buffer b is addressed at base + b — the assignment of these implicit buffer
	// entries guarantees that contiguity.
	shaderConfig.options.mslOptions.capture_xfb_outputs = _isXfbPipeline;
	if (_isXfbPipeline) {
		// The reflected stride set is a superset of the buffers the conversion declares, so
		// reserving exactly it cannot leave a declared capture buffer unbound, and costs no
		// binding space for buffers this shader never captures to.
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.set(getXfbCaptureImplicitBuffer(xfbBuff), _xfbStrides[xfbBuff] != 0);
		}
		ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.add(MVKImplicitBuffer::XfbParams);
		shaderConfig.options.mslOptions.xfb_buffer_index_base = implicit[getXfbCaptureImplicitBuffer(0)];
		shaderConfig.options.mslOptions.xfb_params_buffer_index = implicit[MVKImplicitBuffer::XfbParams];
	}
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
    addVertexInputToShaderConversionConfig(shaderConfig, pCreateInfo, ctx);
	addNextStageInputToShaderConversionConfig(shaderConfig, tcInputs);

	// Every implicit buffer whose need is knowable without compiling is marked by now: the capture
	// block from the reflected xfb strides, and the index buffer from the vertex attributes that
	// addVertexInputToShaderConversionConfig just collected. Verify here, because the indices above
	// are baked into the MSL the compile below generates — verifying only afterwards lets an
	// unassigned index reach the shader, where it surfaces as the Metal compiler rejecting an
	// out-of-range buffer() instead of as the reject naming the buffer that had no slot. The
	// buffers only reflection can answer for are left to the verify at the end.
	ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.set(MVKImplicitBuffer::Index, !shaderConfig.shaderInputs.empty());
	if ( !verifyImplicitBuffers(kMVKShaderStageVertex, ctx) ) { return false; }

	// We need to compile this function three times, with no indexing, 16-bit indices, and 32-bit indices.
	static const CompilerMSL::Options::IndexType indexTypes[] = {
		CompilerMSL::Options::IndexType::None,
		CompilerMSL::Options::IndexType::UInt16,
		CompilerMSL::Options::IndexType::UInt32,
	};
	MVKMTLFunction func;
	for (uint32_t i = 0; i < sizeof(indexTypes)/sizeof(indexTypes[0]); i++) {
		shaderConfig.options.mslOptions.vertex_index_type = indexTypes[i];
		func = getMTLFunction(shaderConfig, pVertexSS, pVertexFB, ctx.vertexModule, "Vertex", ctx);
		if ( !func.getMTLFunction() ) { return false; }

		pVtxFunctions[i] = func;

		auto& funcRslts = func.shaderConversionResults;
		populateResourceUsage(ctx.stageResources[kMVKShaderStageVertex], shaderConfig, funcRslts, spv::ExecutionModelVertex, this);
	}

	_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageVertex].bindScript, shaderConfig, spv::ExecutionModelVertex);

	return verifyImplicitBuffers(kMVKShaderStageVertex, ctx);
}

bool MVKGraphicsPipeline::addTessCtlShaderToPipeline(MTLComputePipelineDescriptor* plDesc,
													 const VkGraphicsPipelineCreateInfo* pCreateInfo,
													 SPIRVToMSLConversionConfiguration& shaderConfig,
													 MVKGraphicsCompileContext& ctx,
													 SPIRVShaderOutputs& vtxOutputs,
													 SPIRVShaderInputs& teInputs,
													 const VkPipelineShaderStageCreateInfo* pTessCtlSS,
													 VkPipelineCreationFeedback* pTessCtlFB) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageTessCtl].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelTessellationControl;
	shaderConfig.options.entryPointName = pTessCtlSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.indirect_params_buffer_index = implicit[MVKImplicitBuffer::IndirectParams];
	shaderConfig.options.mslOptions.shader_input_buffer_index = getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding);
	shaderConfig.options.mslOptions.shader_output_buffer_index = implicit[MVKImplicitBuffer::Output];
	shaderConfig.options.mslOptions.shader_patch_output_buffer_index = implicit[MVKImplicitBuffer::PatchOutput];
	shaderConfig.options.mslOptions.shader_tess_factor_buffer_index = implicit[MVKImplicitBuffer::TessLevel];
	shaderConfig.options.mslOptions.capture_output_to_buffer = true;
	shaderConfig.options.mslOptions.multi_patch_workgroup = true;
	shaderConfig.options.mslOptions.fixed_subgroup_size = mvkDefaultFixedSubgroupSize(getMetalFeatures(), pTessCtlSS->flags);
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
	addPrevStageOutputToShaderConversionConfig(shaderConfig, vtxOutputs);
	addNextStageInputToShaderConversionConfig(shaderConfig, teInputs);

	MVKMTLFunction func = getMTLFunction(shaderConfig, pTessCtlSS, pTessCtlFB, ctx.tessCtlModule, "Tessellation control", ctx);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	if ( !mtlFunc ) { return false; }
	plDesc.computeFunction = mtlFunc;

	auto& funcRslts = func.shaderConversionResults;
	ctx.stageResources[kMVKShaderStageTessCtl].implicitBuffers.needed.addAll({ // Always needed
		MVKImplicitBuffer::IndirectParams,
		MVKImplicitBuffer::TessLevel,
	});
	populateResourceUsage(ctx.stageResources[kMVKShaderStageTessCtl], shaderConfig, funcRslts, spv::ExecutionModelTessellationControl, this);
	_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageTessCtl].bindScript, shaderConfig, spv::ExecutionModelTessellationControl);

	return verifyImplicitBuffers(kMVKShaderStageTessCtl, ctx);
}

bool MVKGraphicsPipeline::addTessEvalShaderToPipeline(MTLRenderPipelineDescriptor* plDesc,
													  const VkGraphicsPipelineCreateInfo* pCreateInfo,
													  SPIRVToMSLConversionConfiguration& shaderConfig,
													  MVKGraphicsCompileContext& ctx,
													  SPIRVShaderOutputs& tcOutputs,
													  const VkPipelineShaderStageCreateInfo* pTessEvalSS,
													  VkPipelineCreationFeedback* pTessEvalFB,
													  const VkPipelineShaderStageCreateInfo*& pFragmentSS) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageTessEval].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelTessellationEvaluation;
	shaderConfig.options.entryPointName = pTessEvalSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.shader_input_buffer_index = getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalInputBufferBinding);
	shaderConfig.options.mslOptions.shader_patch_input_buffer_index = getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalPatchInputBufferBinding);
	shaderConfig.options.mslOptions.shader_tess_factor_buffer_index = getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalLevelBufferBinding);
	shaderConfig.options.mslOptions.capture_output_to_buffer = false;
	shaderConfig.options.mslOptions.raw_buffer_tese_input = true;
	shaderConfig.options.mslOptions.disable_rasterization = !_isRasterizing;
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, getPhysicalDevice()->shouldEmulateReversedDepthViewport());
	addPrevStageOutputToShaderConversionConfig(shaderConfig, tcOutputs);

	MVKMTLFunction func = getMTLFunction(shaderConfig, pTessEvalSS, pTessEvalFB, ctx.tessEvalModule, "Tessellation evaluation", ctx);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	plDesc.vertexFunction = mtlFunc;	// Yeah, you read that right. Tess. eval functions are a kind of vertex function in Metal.
	if ( !mtlFunc ) { return false; }

	auto& funcRslts = func.shaderConversionResults;
	plDesc.rasterizationEnabled = !funcRslts.isRasterizationDisabled;
	populateResourceUsage(ctx.stageResources[kMVKShaderStageTessEval], shaderConfig, funcRslts, spv::ExecutionModelTessellationEvaluation, this);
	ctx.stageResources[kMVKShaderStageTessEval].implicitBuffers.needed.set(MVKImplicitBuffer::EmulatedReversedDepthViewport, shaderConfig.options.mslOptions.emulate_reversed_depth_viewport);
	_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageTessEval].bindScript, shaderConfig, spv::ExecutionModelTessellationEvaluation);

	if (funcRslts.isRasterizationDisabled) {
		pFragmentSS = nullptr;
	}

	return verifyImplicitBuffers(kMVKShaderStageTessEval, ctx);
}

// Adds the geometry shader — lowered by the converter to a MeshEXT (Metal mesh) function — to
// the mesh render pipeline description of an emulated geometry-shader draw.
bool MVKGraphicsPipeline::addGeometryShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc,
													  const VkGraphicsPipelineCreateInfo* pCreateInfo,
													  SPIRVToMSLConversionConfiguration& shaderConfig,
													  MVKGraphicsCompileContext& ctx,
													  const VkPipelineShaderStageCreateInfo* pGeometrySS,
													  VkPipelineCreationFeedback* pGeometryFB,
													  const VkPipelineShaderStageCreateInfo*& pFragmentSS) {
	// Save and restore all GS-mutated fields on shaderConfig via RAII so subsequent
	// Fragment and Feeder VS conversions never hash poisoned gs* options or lose pipeline-wide
	// dynamicBufferDescriptors / resourceBindings / discreteDescriptorSets.
	struct MVKScopedGeometryShaderConfigGuard {
		SPIRVToMSLConversionConfiguration& cfg;
		SPIRVToMSLConversionOptions savedOptions;
		std::vector<uint32_t> savedDiscreteSets;
		std::vector<mvk::MSLResourceBinding> savedResourceBindings;
		std::vector<mvk::DescriptorBinding> savedDynamicBufferDescriptors;

		explicit MVKScopedGeometryShaderConfigGuard(SPIRVToMSLConversionConfiguration& c)
			: cfg(c),
			  savedOptions(c.options),
			  savedDiscreteSets(c.discreteDescriptorSets),
			  savedResourceBindings(c.resourceBindings),
			  savedDynamicBufferDescriptors(c.dynamicBufferDescriptors) {}

		~MVKScopedGeometryShaderConfigGuard() {
			if (false) {
				cfg.options.mslOptions.enable_point_size_builtin = savedOptions.mslOptions.enable_point_size_builtin;
				cfg.options.mslOptions.enable_point_size_default = savedOptions.mslOptions.enable_point_size_default;
				return;
			}
			cfg.options = std::move(savedOptions);
			cfg.discreteDescriptorSets = std::move(savedDiscreteSets);
			cfg.resourceBindings = std::move(savedResourceBindings);
			cfg.dynamicBufferDescriptors = std::move(savedDynamicBufferDescriptors);
			cfg.outFallbackUsedBindings.clear();
			cfg.shaderInputs.clear();
			cfg.shaderOutputs.clear();
		}
	};
	MVKScopedGeometryShaderConfigGuard gsCfgGuard(shaderConfig);

	const auto& implicit = ctx.stageResources[kMVKShaderStageGeometry].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelGeometry;	// the converter runs the GS->mesh transform
	shaderConfig.options.entryPointName = pGeometrySS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.draw_id_buffer_index = implicit[MVKImplicitBuffer::DrawId];
	shaderConfig.options.mslOptions.capture_output_to_buffer = false;
	shaderConfig.options.mslOptions.disable_rasterization = !_isRasterizing;
	// A points-OUTPUT GS writing gl_PointSize must keep [[point_size]] regardless of the
	// pipeline's INPUT topology (initShaderConversionConfig keys this on isRenderingPoints,
	// which reads the input topology). The stock backend auto-drops the attribute for
	// non-point mesh output topologies, so unconditional-true is safe here. default is ALSO
	// on: Metal's rasterized size for a mesh point with no [[point_size]] member is UNDEFINED
	// (previously: 11/12 reps rasterized, 1 did not — the prior claim here that
	// "Metal defaults the raster size to 1.0" was wrong), so the backend synthesizes the member
	// and stores default_point_size (1.0) in the set_vertex copy-out for points-output modules
	// that never write PointSize. Scoped via MVKScopedGeometryShaderConfigGuard above.
	shaderConfig.options.mslOptions.enable_point_size_builtin = true;
	shaderConfig.options.mslOptions.enable_point_size_default = true;
	// Not plumbed through the mesh path; the transform handles the Y-flip / clip fixup instead,
	// and reversed-depth-viewport emulation is a non-Apple-GPU workaround this path never needs.
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
	// The feeder's vertex-stage state must not leak into this (or the fragment) conversion.
	shaderConfig.gsMaskedVertexOutputLocComps.clear();
	shaderConfig.gsMaskVertexOutputBuiltins = false;
	shaderConfig.shaderInputs.clear();
	shaderConfig.shaderOutputs.clear();
	// Reserved Metal buffer indices for the transform's synthetic input SSBO + primCount UBO
	// (Phase B remaps (syntheticSet, 0/1) onto these). Populate XFB indices only when the
	// active Geometry entry point carries OpExecutionMode Xfb (_gsHasXfb == true) so non-XFB
	// pipelines reserving only 2 top slots (29..30) never alias implicit/direct slots 23..28.
	shaderConfig.options.gsMeshInputBufferIndex = getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshInputBufferBinding);
	shaderConfig.options.gsMeshPrimCountBufferIndex = getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshPrimCountBufferBinding);
	if (_gsHasXfb) {
		shaderConfig.options.gsXfbParamsBufferIndex = getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbParamsBufferBinding);
		shaderConfig.options.gsXfbBufferIndexBase = getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbBufferBindingBase + 3);
		shaderConfig.options.gsXfbCountsBufferIndex = getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbCountsBufferBinding);
	} else {
		shaderConfig.options.gsXfbParamsBufferIndex = 0;
		shaderConfig.options.gsXfbBufferIndexBase = 0;
		shaderConfig.options.gsXfbCountsBufferIndex = 0;
	}
	// Propagate static/dynamic VK_EXT_provoking_vertex mode into
	// GS->MeshEXT lowering (elides runtime flags.bit0 select on static First/Last pipelines).
	if (_dynamicStateFlags.has(MVKRenderStateFlag::ProvokingVertexMode)) {
		shaderConfig.options.gsProvokingVertexMode = mvk::GSProvokingVertexMode::Dynamic;
	} else {
#if MVK_USE_METAL_PRIVATE_API
		const bool isStaticProvLast = (_staticStateData.provokingVertexMode == MTLProvokingVertexModeLast);
#else
		const bool isStaticProvLast = (_staticStateData.provokingVertexMode != 0);
#endif
		shaderConfig.options.gsProvokingVertexMode = isStaticProvLast
			? mvk::GSProvokingVertexMode::Last
			: mvk::GSProvokingVertexMode::First;
	}
	// Transform feedback: the rasterizing vertex stream, from the rasterization state's pNext
	// chain (default 0). The transform routes that stream's markers to the mesh outputs.
	shaderConfig.options.gsRasterizationStream = 0;
	if (pCreateInfo->pRasterizationState) {
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pRasterizationState->pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT) {
				shaderConfig.options.gsRasterizationStream = ((VkPipelineRasterizationStateStreamCreateInfoEXT*)next)->rasterizationStream;
				break;
			}
		}
	}
	ctx.gsRasterizationStream = shaderConfig.options.gsRasterizationStream;
	if (!ctx.isTwinCompile) {
		_gsRasterizationStream = ctx.gsRasterizationStream;
	}

	// Stage-scoped direct Metal binding for GS->Mesh.
	// Uses a Twin-invariant ceiling so Primary and lazy sampler-lowering twins always agree on
	// useGSDirectBind and never collide with DrawId/SamplerRecords/BufferSize/RobustZero slots.
	bool useGSDirectBind = shaderConfig.options.mslOptions.argument_buffers &&
	                       !false &&
	                       !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
	                       true &&
	                       ctx.geometryModule && !ctx.geometryModule->hasDirectMSLLibrary();
	std::shared_ptr<const std::vector<uint32_t>> gsSPVSnap =
		useGSDirectBind ? std::make_shared<const std::vector<uint32_t>>(ctx.geometryModule->getSPIRV()) : nullptr;
	if (!gsSPVSnap || gsSPVSnap->empty()) {
		useGSDirectBind = false;
	}
	const uint32_t maxCompactImplicit = ctx.robustBufferAccess
		? 5u
		: ((getDevice()->getAtomic64LockTableAddress() != 0) ? 4u : 3u);
	const uint32_t gsDirectBufferCeiling = getImplicitBufferIndex(kMVKShaderStageGeometry, maxCompactImplicit);
	const uint32_t hasPushConstant = _layout->stageUsesPushConstants(kMVKShaderStageGeometry) ? 1u : 0u;
	const uint32_t maxTexSlots = std::min<uint32_t>(getMetalFeatures().maxPerStageTextureCount, kMVKMaxTextureCount);
	const uint32_t maxSampSlots = std::min<uint32_t>(getMetalFeatures().maxPerStageSamplerCount, kMVKMaxSamplerCount);
	if (useGSDirectBind && gsDirectBufferCeiling == kMVKImplicitBufferIndexInvalid) {
		useGSDirectBind = false;
	}

	uint32_t gsDirectBuffers = 0u, gsDirectTextures = 0u, gsDirectSamplers = 0u;
	bool hasAnyMetal3GSVisibleSet = false;
	if (useGSDirectBind) {
		const size_t setCount = _layout->getDescriptorSetCount();
		for (uint32_t s = 0; s < setCount && useGSDirectBind; s++) {
			const MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(s);
			if (!dsl) { continue; }
			const MVKArgumentBufferMode mode = dsl->argBufMode();
			if (mode == MVKArgumentBufferMode::ArgEncoder) {
				useGSDirectBind = false;
				break;
			}
			const bool isMetal3 = (mode == MVKArgumentBufferMode::Metal3);
			const auto& bindings = dsl->bindings();
			for (size_t dIdx = 0, dCnt = bindings.size(); dIdx < dCnt; dIdx++) {
				const MVKDescriptorBinding& desc = bindings[dIdx];
				if (!desc.descriptorCount || !mvkIsAnyFlagEnabled(desc.stageFlags, VK_SHADER_STAGE_GEOMETRY_BIT)) {
					continue;
				}
				if (s >= kMVKMaxDescriptorSetCount || dIdx > UINT16_MAX) {
					useGSDirectBind = false;
					break;
				}
				if (isMetal3) {
					if (!false) {
						useGSDirectBind = false;
						break;
					}
					hasAnyMetal3GSVisibleSet = true;
				}
				if (desc.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK && desc.descriptorCount > 4096u) {
					useGSDirectBind = false;
					break;
				}
				MVKShaderStageResourceBinding resCount = desc.totalResourceCount();
				if (resCount.bufferIndex > gsDirectBufferCeiling || gsDirectBuffers > gsDirectBufferCeiling - resCount.bufferIndex ||
				    resCount.textureIndex > maxTexSlots || gsDirectTextures > maxTexSlots - resCount.textureIndex ||
				    resCount.samplerIndex > maxSampSlots || gsDirectSamplers > maxSampSlots - resCount.samplerIndex) {
					useGSDirectBind = false;
					break;
				}
				gsDirectBuffers += resCount.bufferIndex;
				gsDirectTextures += resCount.textureIndex;
				gsDirectSamplers += resCount.samplerIndex;
			}
		}
		if (useGSDirectBind && (hasPushConstant > gsDirectBufferCeiling || gsDirectBuffers > gsDirectBufferCeiling - hasPushConstant)) {
			useGSDirectBind = false;
		}
	}

	const uint32_t totalGSDirectBuffers = gsDirectBuffers + hasPushConstant;
	SPIRVToMSLConversionConfiguration fallbackCfgSnap;
	bool captureFallbackSlot = false;
	if (useGSDirectBind) {
		if (hasAnyMetal3GSVisibleSet) {
			fallbackCfgSnap = shaderConfig;
			populateStageSamplerAndRobustConfig(fallbackCfgSnap, kMVKShaderStageGeometry, ctx,
			                                    _descriptorBufferCounts.stages[kMVKShaderStageGeometry]);
			fallbackCfgSnap.options.mslOptions.force_position_invariant =
				getMVKConfig().forcePositionInvariant &&
				_isRasterizing &&
				(fallbackCfgSnap.options.mslOptions.msl_version >= SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::make_msl_version(2, 1)) &&
				!fallbackCfgSnap.options.mslOptions.capture_output_to_buffer &&
				!fallbackCfgSnap.options.mslOptions.disable_rasterization;
			captureFallbackSlot = true;
		}

		shaderConfig.resourceBindings.erase(
			std::remove_if(shaderConfig.resourceBindings.begin(), shaderConfig.resourceBindings.end(),
			               [](const mvk::MSLResourceBinding& rb) {
			                   return rb.resourceBinding.stage == spv::ExecutionModelGeometry;
			               }),
			shaderConfig.resourceBindings.end());
		shaderConfig.discreteDescriptorSets.clear();
		shaderConfig.options.mslOptions.argument_buffers = false;
		shaderConfig.options.mslOptions.pad_argument_buffer_resources = false;

		MVKShaderStageResourceBinding cur = {};
		const size_t setCount = _layout->getDescriptorSetCount();
		for (uint32_t s = 0; s < setCount; s++) {
			const MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(s);
			if (!dsl) { continue; }
			for (const MVKDescriptorBinding& desc : dsl->bindings()) {
				if (!desc.descriptorCount || !mvkIsAnyFlagEnabled(desc.stageFlags, VK_SHADER_STAGE_GEOMETRY_BIT)) {
					continue;
				}
				MVKSampler* const* immSamp = dsl->getImmutableSampler(desc);
				MVKDescriptorGPULayout directLayout = getBindingLayout(desc);
				uint32_t bindCount = desc.getDescriptorCount(desc.descriptorCount);
				addResourceBindingToShaderConfig(shaderConfig, cur, kMVKShaderStageGeometry,
				                                 s, desc.binding, bindCount, directLayout,
				                                 immSamp ? *immSamp : nullptr);
				cur += desc.totalResourceCount();
			}
		}
		if (hasPushConstant) {
			MVKShaderStageResourceBinding pcBind = {};
			pcBind.bufferIndex = cur.bufferIndex;
			addResourceBindingToShaderConfig(shaderConfig, pcBind, kMVKShaderStageGeometry,
			                                 kPushConstDescSet, kPushConstBinding, 1,
			                                 MVKDescriptorGPULayout::Buffer);
			ctx.stageResources[kMVKShaderStageGeometry].implicitBuffers.ids[MVKImplicitBuffer::PushConstant] = cur.bufferIndex;
		}
		ctx.stageDirectBufferCounts[kMVKShaderStageGeometry] = totalGSDirectBuffers;
	}

	MVKMTLFunction func = getMTLFunction(shaderConfig, pGeometrySS, pGeometryFB, ctx.geometryModule, "Geometry", ctx);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	plDesc.meshFunction = mtlFunc;
	if ( !mtlFunc ) { return false; }

	auto& funcRslts = func.shaderConversionResults;
	const bool isGSRasterDisabled = !_isRasterizing || funcRslts.isRasterizationDisabled;
	plDesc.rasterizationEnabled = !isGSRasterDisabled;
	if (!ctx.isTwinCompile && isGSRasterDisabled && _isRasterizing) {
		// Shader-intrinsic rasterization disable (e.g. non-rasterizing GS stream):
		// synchronize _isRasterizing/_isRasterizingColor so pipeline->isRasterizationDisabled()
		// agrees 1:1 with the Metal PSO.
		_isRasterizing = false;
		_isRasterizingColor = false;
	}
	ctx.gsMeshThreadsPerThreadgroup = funcRslts.gsMeshThreadsPerThreadgroup;
	ctx.gsInputVertsPerPrim = funcRslts.gsInputVertsPerPrim;
	ctx.gsInputRecordStride = funcRslts.gsInputRecordStride;
	ctx.gsRecordNodes = funcRslts.gsRecordNodes;
	ctx.gsInputBuiltins = funcRslts.gsInputBuiltins;
	ctx.gsInputClipDistances = funcRslts.gsInputClipDistances;
	ctx.gsInputCullDistances = funcRslts.gsInputCullDistances;
	ctx.gsInputIsAdjacency = funcRslts.gsInputIsAdjacency;
	ctx.gsInvocations = std::max<uint32_t>(funcRslts.gsInvocations, 1u);
	if (ctx.gsMeshThreadsPerThreadgroup == 0 || ctx.gsInputVertsPerPrim == 0 || ctx.gsInputRecordStride == 0) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Geometry shader lowering reported no batch geometry (B=%u IVP=%u stride=%u).",
											   ctx.gsMeshThreadsPerThreadgroup, ctx.gsInputVertsPerPrim, ctx.gsInputRecordStride));
		}
		return false;
	}
	if (funcRslts.gsHasXfb && !_gsHasXfb) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
			                                   "Geometry shader transform-feedback reflection disagreed with entry-point OpExecutionMode Xfb reservation."));
		}
		return false;
	}
	if (!ctx.isTwinCompile) {
		_gsMeshThreadsPerThreadgroup = ctx.gsMeshThreadsPerThreadgroup;
		_gsInputVertsPerPrim = ctx.gsInputVertsPerPrim;
		_gsInputRecordStride = ctx.gsInputRecordStride;
		_gsRecordNodes = ctx.gsRecordNodes;
		_gsInputBuiltins = ctx.gsInputBuiltins;
		_gsInputClipDistances = ctx.gsInputClipDistances;
		_gsInputCullDistances = ctx.gsInputCullDistances;
		_gsInputIsAdjacency = ctx.gsInputIsAdjacency;
		_gsInvocations = ctx.gsInvocations;
		// Transform feedback: reflect the capture interface. The strides land in _xfbStrides so
		// the draw-time counter accounting (mvkXfbDrawBytes / encodeXfbBuildParams) reuses the same
		// accessor as the VS capture path.
		_gsHasXfb = funcRslts.gsHasXfb;
		if (_gsHasXfb) {
			_gsXfbDynamic = funcRslts.gsXfbDynamic;   // scratch capture + post-draw scan/compact
			for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
				_xfbStrides[b] = funcRslts.gsXfbStrides[b];
				_gsXfbBufferStream[b] = funcRslts.gsXfbBufferStream[b];               // multi-stream
				_gsXfbStreamRecordsPerInputPrim[b] = funcRslts.gsXfbStreamRecordsPerInputPrim[b];
			}
			_gsXfbVertsPerOutPrim = funcRslts.gsXfbVertsPerOutPrim;
			_gsXfbRecordsPerInputPrim = funcRslts.gsXfbRecordsPerInputPrim;
			if (_gsXfbVertsPerOutPrim == 0 || _gsXfbRecordsPerInputPrim == 0) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Geometry-shader transform feedback reported no capture geometry (K=%u rpp=%u).",
												   _gsXfbVertsPerOutPrim, _gsXfbRecordsPerInputPrim));
				return false;
			}
		}
	} else if (funcRslts.gsHasXfb && (funcRslts.gsXfbVertsPerOutPrim == 0 || funcRslts.gsXfbRecordsPerInputPrim == 0)) {
		return false;
	}
	// The lowered mesh MSL carries no max_total_threads attribute; the PSO must pin it to B.
	plDesc.maxTotalThreadsPerMeshThreadgroup = ctx.gsMeshThreadsPerThreadgroup;
	plDesc.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth =
		!false &&
		getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU &&
		(ctx.gsMeshThreadsPerThreadgroup % 32 == 0);
	auto& gsStageRes = ctx.stageResources[kMVKShaderStageGeometry];
	populateResourceUsage(gsStageRes, shaderConfig, funcRslts, spv::ExecutionModelGeometry, this);
	_layout->populateBindOperations(gsStageRes.bindScript, shaderConfig, spv::ExecutionModelGeometry, useGSDirectBind);
	gsStageRes.usesStageDirectBind = useGSDirectBind;
	gsStageRes.directBufferSizeOps.clear();
	if (useGSDirectBind && gsStageRes.implicitBuffers.needed.has(MVKImplicitBuffer::BufferSize)) {
		gsStageRes.directBindBufferSizeCount = static_cast<uint8_t>(totalGSDirectBuffers);
		const size_t layoutSetCount = _layout->getDescriptorSetCount();
		for (const auto& mslBinding : shaderConfig.resourceBindings) {
			if (mslBinding.resourceBinding.stage != spv::ExecutionModelGeometry || !mslBinding.outIsUsedByShader) { continue; }
			const uint32_t set = mslBinding.resourceBinding.desc_set;
			const uint32_t binding = mslBinding.resourceBinding.binding;
			if (set >= layoutSetCount || set >= kMVKMaxDescriptorSetCount) { continue; }
			if (binding == kBufferSizeBufferBinding) { continue; }
			const MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(set);
			if (!dsl) { continue; }
			const uint32_t descIdx = dsl->getBindingIndex(binding);
			if (descIdx >= dsl->bindings().size() || descIdx > UINT16_MAX) { continue; }
			const MVKDescriptorBinding& desc = dsl->bindings()[descIdx];
			if (desc.totalResourceCount().bufferIndex > 0 && mslBinding.resourceBinding.msl_buffer < totalGSDirectBuffers) {
				bool dup = false;
				for (const auto& existing : gsStageRes.directBufferSizeOps) {
					if (existing.set == set && existing.descIdx == descIdx) { dup = true; break; }
				}
				if (!dup) {
					gsStageRes.directBufferSizeOps.push_back({
						static_cast<uint8_t>(set),
						static_cast<uint8_t>(mslBinding.resourceBinding.msl_buffer),
						static_cast<uint16_t>(descIdx)
					});
				}
			}
		}
	} else {
		gsStageRes.directBindBufferSizeCount = 0;
	}

	if (isGSRasterDisabled) {
		pFragmentSS = nullptr;
	}

	if (!verifyImplicitBuffers(kMVKShaderStageGeometry, ctx)) {
		return false;
	}

	if (captureFallbackSlot) {
		auto fbSlot = std::make_unique<MVKGSArgBufFallbackSlot>();
		{
			std::lock_guard<std::mutex> fbLk(fbSlot->lock);
			fbSlot->spvSnapshot = std::move(gsSPVSnap);
			fbSlot->fallbackConfig = std::move(fallbackCfgSnap);
			fbSlot->baseImplicitIds = gsStageRes.implicitBuffers.ids;
			if (const VkSpecializationInfo* sp = pGeometrySS->pSpecializationInfo) {
				if (sp->mapEntryCount && sp->pMapEntries) {
					fbSlot->specEntries.assign(sp->pMapEntries, sp->pMapEntries + sp->mapEntryCount);
				}
				if (sp->dataSize && sp->pData) {
					const char* bytes = static_cast<const char*>(sp->pData);
					fbSlot->specData.assign(bytes, bytes + sp->dataSize);
				}
			}
			if (!ctx.isTwinCompile) {
				fbSlot->livePipelineCache = (_pipelineCache && !_pipelineCache->isExternallySynchronized())
					? _pipelineCache->getLiveHandle()
					: nullptr;
			} else {
				fbSlot->livePipelineCache = nullptr;
			}
		}
		ctx.gsArgBufFallback = std::move(fbSlot);
	}

	return true;
}

// Mesh shader (VK_EXT_mesh_shader): compile an app mesh module onto the Geometry stage slot.
// Mirrors addGeometryShaderToPipeline minus the GS-transform pieces (no synthetic input SSBO /
// primCount / xfb reserved indices — those stay free for descriptors). The mesh module takes the
// STOCK spirv-cross mesh path (converter prepareAppMeshModule: LocalSizeId resolve + rejects).
bool MVKGraphicsPipeline::addAppMeshShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc,
													 const VkGraphicsPipelineCreateInfo* pCreateInfo,
													 SPIRVToMSLConversionConfiguration& shaderConfig,
													 MVKGraphicsCompileContext& ctx,
													 const VkPipelineShaderStageCreateInfo* pMeshSS,
													 VkPipelineCreationFeedback* pMeshFB,
													 const VkPipelineShaderStageCreateInfo*& pFragmentSS,
													 bool enableSlabDispatch) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageGeometry].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelMeshEXT;	// stock spirv-cross mesh path
	shaderConfig.options.entryPointName = pMeshSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.capture_output_to_buffer = false;
	shaderConfig.options.mslOptions.disable_rasterization = !_isRasterizing;
	struct MVKScopedMeshStageOptionsGuard {
		SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& opts;
		bool priorPointSizeBuiltin;
		bool priorPointSizeDefault;
		uint32_t priorFixedSubgroupSize;

		explicit MVKScopedMeshStageOptionsGuard(SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& o)
			: opts(o),
			  priorPointSizeBuiltin(o.enable_point_size_builtin),
			  priorPointSizeDefault(o.enable_point_size_default),
			  priorFixedSubgroupSize(o.fixed_subgroup_size) {}

		~MVKScopedMeshStageOptionsGuard() {
			opts.enable_point_size_builtin = priorPointSizeBuiltin;
			opts.enable_point_size_default = priorPointSizeDefault;
			opts.mesh_slab_dispatch = false;
			opts.draw_id_buffer_index = 0;
			opts.fixed_subgroup_size = priorFixedSubgroupSize;
		}
	};
	MVKScopedMeshStageOptionsGuard stageOptsGuard(shaderConfig.options.mslOptions);

	uint32_t fixedSubgroupSize = 0;
	if (!mvkResolveStageFixedSubgroupSize(this, getMetalFeatures(), pMeshSS,
										  "vkCreateGraphicsPipelines(Mesh)",
										  ctx.isTwinCompile, &fixedSubgroupSize)) {
		return false;
	}
	shaderConfig.options.mslOptions.fixed_subgroup_size = fixedSubgroupSize;

	// gl_DrawID rides the stock spvDrawIndex emulation; the draw commands bind the per-draw
	// index at this slot when reflection reports needsDrawId.
	shaderConfig.options.mslOptions.draw_id_buffer_index = implicit[MVKImplicitBuffer::DrawId];
	// A mesh pipeline has no INPUT topology to key point-size on; the stock backend keeps
	// [[point_size]] only for a points-output mesh and drops it otherwise, so force-on is safe.
	// default is ALSO on: Metal's rasterized size for a mesh point with no [[point_size]] member
	// is UNDEFINED, while VK_KHR_maintenance5 requires an unwritten
	// PointSize to behave as 1.0 — the backend synthesizes the member + a default_point_size
	// store in the set_vertex copy-out for points-output modules that never write it.
	// Scoped to this conversion via MVKScopedMeshStageOptionsGuard — the same shaderConfig feeds
	// the task/fragment conversions next, whose cache keys must keep the values initShaderConversionConfig derived.
	shaderConfig.options.mslOptions.enable_point_size_builtin = true;
	shaderConfig.options.mslOptions.enable_point_size_default = true;
	// Mesh shader slab dispatch: mesh-ONLY pipelines (no task stage) get the function-constant-gated
	// slab payload machinery, so the slab-companion PSO can be specialized from the SAME library.
	// The plain PSO's function leaves the gate constant unset — the remap folds away, and the
	// sub-cap dispatch path is unchanged. Scoped via MVKScopedMeshStageOptionsGuard.
	shaderConfig.options.mslOptions.mesh_slab_dispatch = enableSlabDispatch;
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
	// Not a GS: no feeder vertex-stage state, no synthetic input SSBO / primCount / xfb.
	shaderConfig.gsMaskedVertexOutputLocComps.clear();
	shaderConfig.gsMaskVertexOutputBuiltins = false;
	shaderConfig.shaderInputs.clear();
	shaderConfig.shaderOutputs.clear();

	id<MTLLibrary> meshMTLLib = nil;
	MVKMTLFunction func = getMTLFunction(shaderConfig, pMeshSS, pMeshFB, ctx.meshModule, "Mesh", ctx,
										 enableSlabDispatch ? &meshMTLLib : nullptr);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	plDesc.meshFunction = mtlFunc;
	if ( !mtlFunc ) { return false; }

	// Capture companion metadata and specialize ctx.meshSlabMTLFunction right here INSIDE
	// MVKScopedMeshStageOptionsGuard (bit-identical shaderConfig -> 100% MVKShaderLibraryCache hit,
	// preserving pNext RequiredSubgroupSize & flags, recording canonicalFCKey into Entry Type 7,
	// and aborting early on FAIL_ON_PIPELINE_COMPILE_REQUIRED before getOrCompilePipeline runs).
	if (enableSlabDispatch && meshMTLLib && func.shaderConversionResults.emitsMeshSlabDispatch) {
		ctx.meshSlabMSLLibrary = [meshMTLLib retain];
		ctx.meshSlabFnName = func.shaderConversionResults.entryPoint.mtlFunctionName;
		ctx.meshSlabEmitsDispatch = func.shaderConversionResults.emitsMeshSlabDispatch;
		ctx.meshSlabNeedsSpecConst = func.shaderConversionResults.needsMeshSlabSpecConstant;
		ctx.meshSlabSpecConstID = func.shaderConversionResults.meshSlabSpecConstantID;
		const VkSpecializationInfo* pSpec = pMeshSS->pSpecializationInfo;
		if (pSpec && pSpec->mapEntryCount > 0 && pSpec->pData) {
			ctx.meshSlabSpecEntries.assign(pSpec->pMapEntries, pSpec->pMapEntries + pSpec->mapEntryCount);
			auto* pData = (const char*)pSpec->pData;
			ctx.meshSlabSpecData.assign(pData, pData + pSpec->dataSize);
		}
		if (!false) {
			if (!func.shaderConversionResults.needsMeshSlabSpecConstant) {
				// (b) zero-grid-builtin / unused-payload fast path: 0 extra function compiles.
				ctx.meshSlabMTLFunction = [mtlFunc retain];
			} else {
				MVKSmallVector<VkSpecializationMapEntry> slabEntries;
				slabEntries.reserve(ctx.meshSlabSpecEntries.size() + 1);
				for (const auto& me : ctx.meshSlabSpecEntries) {
					if (me.constantID != func.shaderConversionResults.meshSlabSpecConstantID) {
						slabEntries.push_back(me);
					}
				}
				MVKSmallVector<char> slabData;
				slabData.assign(ctx.meshSlabSpecData.begin(), ctx.meshSlabSpecData.end());
				size_t alignedOfst = (slabData.size() + 3u) & ~size_t(3u);
				slabData.resize(alignedOfst + sizeof(VkBool32), 0);
				VkBool32 kTrue = VK_TRUE;
				memcpy(slabData.data() + alignedOfst, &kTrue, sizeof(VkBool32));
				VkSpecializationMapEntry gateEntry = {};
				gateEntry.constantID = func.shaderConversionResults.meshSlabSpecConstantID;
				gateEntry.offset = static_cast<uint32_t>(alignedOfst);
				gateEntry.size = sizeof(VkBool32);
				slabEntries.push_back(gateEntry);

				VkSpecializationInfo slabSpecInfo = {};
				slabSpecInfo.mapEntryCount = static_cast<uint32_t>(slabEntries.size());
				slabSpecInfo.pMapEntries = slabEntries.data();
				slabSpecInfo.dataSize = slabData.size();
				slabSpecInfo.pData = slabData.data();

				VkPipelineShaderStageCreateInfo slabStageInfo = *pMeshSS;
				slabStageInfo.pSpecializationInfo = &slabSpecInfo;

				VkPipelineCreationFeedback slabFB = {};
				const bool failOnCompile = !ctx.isTwinCompile && shouldFailOnPipelineCompileRequired();
				MVKMTLFunction slabFunc = getMTLFunction(shaderConfig, &slabStageInfo,
														 pMeshFB ? &slabFB : nullptr,
														 ctx.meshModule, "MeshSlabCompanion", ctx);

				if (pMeshFB) {
					pMeshFB->duration += slabFB.duration;
					if (!mvkIsAnyFlagEnabled(slabFB.flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT)) {
						mvkDisableFlags(pMeshFB->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
					}
				}
				if (slabFunc.getMTLFunction()) {
					ctx.meshSlabMTLFunction = [slabFunc.getMTLFunction() retain];
				} else if (failOnCompile) {
					if (pMeshFB) {
						pMeshFB->flags = 0;
						pMeshFB->duration = 0;
					}
					return false;
				}
			}
		}
	}

	auto& funcRslts = func.shaderConversionResults;
	const bool rastDisabled = !_isRasterizing || funcRslts.isRasterizationDisabled;
	plDesc.rasterizationEnabled = !rastDisabled;
	if (!ctx.isTwinCompile && rastDisabled && _isRasterizing) {
		// Shader-intrinsic rasterization disable (e.g. auto_disable_rasterization while pipeline
		// state had rasterizerDiscardEnable == VK_FALSE): synchronize _isRasterizing/_isRasterizingColor
		// so addFragmentOutputToPipeline skips pColorBlendState/pMultisampleState and
		// pipeline->isRasterizationDisabled() agrees 1:1 with the PSO.
		_isRasterizing = false;
		_isRasterizingColor = false;
	}
	// Spec-resolved size — see the matching comment on _taskThreadsPerThreadgroup below.
	// The knob substitutes the converter's RAW (un-specialized) reflection for it.
	MTLSize meshTGSize = false
		? MTLSizeMake(funcRslts.entryPoint.workgroupSize.width.size,
					  funcRslts.entryPoint.workgroupSize.height.size,
					  funcRslts.entryPoint.workgroupSize.depth.size)
		: func.threadGroupSize;
	uint32_t meshTG[3] = {
		std::max((uint32_t)meshTGSize.width,  1u),
		std::max((uint32_t)meshTGSize.height, 1u),
		std::max((uint32_t)meshTGSize.depth,  1u)
	};
	if (!ctx.isTwinCompile) {
		_meshThreadsPerThreadgroup[0] = meshTG[0];
		_meshThreadsPerThreadgroup[1] = meshTG[1];
		_meshThreadsPerThreadgroup[2] = meshTG[2];
	}
	// The stock mesh MSL carries no max_total_threads attribute; the PSO must pin it to LocalSize.
	NSUInteger meshTgThreads = (NSUInteger)meshTG[0] * meshTG[1] * meshTG[2];
	plDesc.maxTotalThreadsPerMeshThreadgroup = meshTgThreads;
	plDesc.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth =
		!false &&
		(mvkIsAnyFlagEnabled(pMeshSS->flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ||
		 (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU && meshTgThreads % 32 == 0));

	// The mesh module rides the Geometry slot; its resource bindings carry the Geometry tag (slot
	// alias) and the converter re-tags a copy to MeshEXT for spirv-cross — so populate on Geometry.
	// The knob moves BOTH calls to the Vertex slot together — self-consistent, and exactly
	// the shape a copy-paste regression from the task site below would take.
	MVKShaderStage meshSlot = false ? kMVKShaderStageVertex : kMVKShaderStageGeometry;
	populateResourceUsage(ctx.stageResources[meshSlot], shaderConfig, funcRslts, spv::ExecutionModelGeometry, this);
	_layout->populateBindOperations(ctx.stageResources[meshSlot].bindScript, shaderConfig, spv::ExecutionModelGeometry);

	if (rastDisabled) {
		pFragmentSS = nullptr;
	}
	if ( !verifyImplicitBuffers(kMVKShaderStageGeometry, ctx) ) { return false; }
	// Mark ONLY the device-immutable RobustZero buffer slot immutable (all descriptor sets,
	// discrete UBOs/SSBOs, and set*Bytes implicit slots remain MTLMutabilityDefault due to pooled
	// MTLDescriptorPool sub-allocation and dynamic bytes uploads).
	return true;
}

// Mesh shader (VK_EXT_mesh_shader): compile an app TASK module onto the Metal object function of
// the mesh render pipeline. The task rides the Vertex stage slot (slot alias) — free in a mesh
// pipeline — and takes the STOCK spirv-cross object path (converter prepareAppMeshModule: LocalSizeId
// resolve + payload reflection). Resource-free core: Metal carries the payload object->mesh
// automatically, so the object stage binds nothing here (the Object binder for task-stage descriptors
// is a follow-on refinement — see the / future work).
bool MVKGraphicsPipeline::addTaskShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc,
												  const VkGraphicsPipelineCreateInfo* pCreateInfo,
												  SPIRVToMSLConversionConfiguration& shaderConfig,
												  MVKGraphicsCompileContext& ctx,
												  const VkPipelineShaderStageCreateInfo* pTaskSS,
												  VkPipelineCreationFeedback* pTaskFB) {
	const auto& implicit = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.ids;
	shaderConfig.options.entryPointStage = spv::ExecutionModelTaskEXT;	// stock spirv-cross object path
	shaderConfig.options.entryPointName = pTaskSS->pName;
	addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
	shaderConfig.options.mslOptions.capture_output_to_buffer = false;
	struct MVKScopedTaskStageOptionsGuard {
		SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& opts;
		uint32_t priorFixedSubgroupSize;
		explicit MVKScopedTaskStageOptionsGuard(SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& o)
			: opts(o), priorFixedSubgroupSize(o.fixed_subgroup_size) {}
		~MVKScopedTaskStageOptionsGuard() {
			opts.draw_id_buffer_index = 0;
			opts.fixed_subgroup_size = priorFixedSubgroupSize;
		}
	};
	MVKScopedTaskStageOptionsGuard taskStageOptsGuard(shaderConfig.options.mslOptions);
	uint32_t fixedSubgroupSize = 0;
	if (!mvkResolveStageFixedSubgroupSize(this, getMetalFeatures(), pTaskSS,
										  "vkCreateGraphicsPipelines(Task)",
										  ctx.isTwinCompile, &fixedSubgroupSize)) {
		return false;
	}
	shaderConfig.options.mslOptions.fixed_subgroup_size = fixedSubgroupSize;
	// gl_DrawID in the task stage rides the stock spvDrawIndex emulation (Vertex-slot DrawId id);
	// the draw commands bind the per-draw index when reflection reports needsDrawId.
	shaderConfig.options.mslOptions.draw_id_buffer_index = implicit[MVKImplicitBuffer::DrawId];
	// The object stage never rasterizes and has no vertex/point-size interface; the point-size /
	// prev-stage riders that the mesh conversion needs do not apply here.
	setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
	shaderConfig.gsMaskedVertexOutputLocComps.clear();
	shaderConfig.gsMaskVertexOutputBuiltins = false;
	shaderConfig.shaderInputs.clear();
	shaderConfig.shaderOutputs.clear();

	MVKMTLFunction func = getMTLFunction(shaderConfig, pTaskSS, pTaskFB, ctx.taskModule, "Task", ctx);
	id<MTLFunction> mtlFunc = func.getMTLFunction();
	plDesc.objectFunction = mtlFunc;
	if ( !mtlFunc ) { return false; }

	auto& funcRslts = func.shaderConversionResults;
	// ⚠ Take the size from func.threadGroupSize, NOT from funcRslts.meshTaskThreadsPerThreadgroup.
	// The latter is raw reflection, and for the SPIR-V 1.6 `LocalSizeId` form whose three ids are
	// SPECIALIZATION constants it reports their DEFAULTS — the app's VkSpecializationInfo values are
	// applied later, in MVKShaderLibrary::getMTLFunction, and only threadGroupSize carries them.
	// (dEQP mesh_shader.ext.misc.local_size_id_task specializes SpecId 10 to 32 against a default of
	// 1, so the raw value dispatched 1 thread where 32 were needed.) The MSL itself is unaffected:
	// spec constants become Metal [[function_constant]]s and resolve at MTLFunction creation.
	MTLSize taskTGSize = false		// see the mesh site
		? MTLSizeMake(funcRslts.entryPoint.workgroupSize.width.size,
					  funcRslts.entryPoint.workgroupSize.height.size,
					  funcRslts.entryPoint.workgroupSize.depth.size)
		: func.threadGroupSize;
	uint32_t taskTG[3] = {
		std::max((uint32_t)taskTGSize.width,  1u),
		std::max((uint32_t)taskTGSize.height, 1u),
		std::max((uint32_t)taskTGSize.depth,  1u)
	};
	uint32_t taskPayloadSize = funcRslts.taskPayloadSize;
	if (!ctx.isTwinCompile) {
		_taskThreadsPerThreadgroup[0] = taskTG[0];
		_taskThreadsPerThreadgroup[1] = taskTG[1];
		_taskThreadsPerThreadgroup[2] = taskTG[2];
		_taskPayloadSize = taskPayloadSize;
	}
	// The stock object MSL carries no max_total_threads attribute; the PSO must pin it to LocalSize.
	NSUInteger taskTgThreads = (NSUInteger)taskTG[0] * taskTG[1] * taskTG[2];
	plDesc.maxTotalThreadsPerObjectThreadgroup = taskTgThreads;
	plDesc.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth =
		!false &&
		(mvkIsAnyFlagEnabled(pTaskSS->flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ||
		 (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU && taskTgThreads % 32 == 0));
	// payloadMemoryLength matches the reflected TaskPayloadWorkgroupEXT block (0 when the task
	// stage declares no reachable payload so Metal does not reserve 16 KiB per object threadgroup;
	// non-zero payloads are rounded up to 16 B for Metal's payload alignment requirement).
	plDesc.payloadMemoryLength = (taskPayloadSize == 0)
		? (false ? 16384 : 0)
		: (((NSUInteger)taskPayloadSize + 15u) & ~(NSUInteger)15u);
	// Per MTLRenderPipeline.h, 0 uses [[max_total_threadgroups_per_mesh_grid(N)]] or the
	// device maximum (1,048,576 on Apple Silicon), avoiding exceeding the Metal Feature Set Table limit.
	plDesc.maxTotalThreadgroupsPerMeshGrid = 0;

	// The task module rides the Vertex slot; its resource bindings carry the Vertex tag (slot alias)
	// and the converter re-tags a copy to TaskEXT for spirv-cross — so populate/bind on the Vertex
	// slot. The draw routes the Vertex slot to the Metal object stage (MVKObjectBinder). A
	// resource-free task produces an empty bindScript and no needed implicit buffers (verify passes).
	populateResourceUsage(ctx.stageResources[kMVKShaderStageVertex], shaderConfig, funcRslts, spv::ExecutionModelVertex, this);
	_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageVertex].bindScript, shaderConfig, spv::ExecutionModelVertex);
	if ( !verifyImplicitBuffers(kMVKShaderStageVertex, ctx) ) { return false; }
	// Mark ONLY the device-immutable RobustZero buffer slot immutable.
	return true;
}

// Mesh shader (VK_EXT_mesh_shader): build the ONE MTLMeshRenderPipelineDescriptor for an app mesh
// pipeline. Simpler than the GS variant — no feeder, no synthetic input SSBO/primCount, no xfb.
MTLMeshRenderPipelineDescriptor* MVKGraphicsPipeline::newMTLMeshRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo,
																					  SPIRVToMSLConversionConfiguration& shaderConfig,
																					  MVKGraphicsCompileContext& ctx,
																					  const VkPipelineShaderStageCreateInfo* pTaskSS,
																					  VkPipelineCreationFeedback* pTaskFB,
																					  const VkPipelineShaderStageCreateInfo* pMeshSS,
																					  VkPipelineCreationFeedback* pMeshFB,
																					  const VkPipelineShaderStageCreateInfo* pFragmentSS,
																					  VkPipelineCreationFeedback* pFragmentFB) {
	MTLMeshRenderPipelineDescriptor* plDesc = [MTLMeshRenderPipelineDescriptor new];	// retained

	// app-mesh PSOs support ICB execution so the indirect-count fast path can
	// executeCommandsInBuffer with inheritPipelineState (flag cost is negligible).
	plDesc.supportIndirectCommandBuffers = YES;
	ctx.meshPSOSupportsICB = true;

	SPIRVShaderOutputs meshOutputs;
	std::string errorLog;
	MVKScopedModuleSPIRV meshSPV(ctx.meshModule);
	SPIRVToMSLConversionConfiguration meshReflectCfg;
	meshReflectCfg.options.entryPointStage = spv::ExecutionModelMeshEXT;
	meshReflectCfg.options.entryPointName = pMeshSS->pName;
	if (!getShaderOutputs(meshSPV.get(), spv::ExecutionModelMeshEXT, pMeshSS->pName, meshOutputs, errorLog,
						  meshReflectCfg.fixedSpecConstants, /*split64BitIntStageIO=*/true) ) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to get mesh outputs: %s", errorLog.c_str()));
		} else {
			MVKLogError("Failed to get mesh outputs for sampler-reduction twin: %s", errorLog.c_str());
		}
		[plDesc release];
		return nil;
	}

	// The mesh function converts first (it may change rasterization-disable, which nulls pFragmentSS).
	// Slab dispatch applies only to mesh-ONLY pipelines: with a task stage the [[payload]]
	// slot carries the app's task payload, and the app's own amplification already spawns per-object
	// mesh grids that Metal caps individually.
	if (!addAppMeshShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, pMeshSS, pMeshFB, pFragmentSS, !pTaskSS)) {
		[plDesc release];
		return nil;
	}
	// Mesh shader: the optional task (Metal object) stage. It amplifies to the mesh grid and
	// passes a payload the mesh stage reads; both are glued by the descriptor's payloadMemoryLength.
	if (pTaskSS) {
		if (!addTaskShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, pTaskSS, pTaskFB)) {
			[plDesc release];
			return nil;
		}
	}

	// Fragment — only added if rasterization is enabled (addAppMeshShaderToPipeline nulls pFragmentSS
	// when the mesh module disables rasterization).
	if (!addFragmentShaderToPipeline(plDesc, pCreateInfo, shaderConfig, ctx, meshOutputs, pFragmentSS, pFragmentFB)) {
		[plDesc release];
		return nil;
	}

	addFragmentOutputToPipeline(plDesc, pCreateInfo, ctx);

	((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

	// Mesh shader slab dispatch: snapshot the finished descriptor as the slab-companion template
	// (mesh-only pipelines whose conversion captured the slab library above). Only a descriptor
	// copy — the object stub, the slabbed mesh specialization and the PSO compile are deferred
	// to getMeshSlabCompanionPSO() so the pipeline-creation path pays no extra Metal compiles.
	// The copy must happen HERE, before getOrCompilePipeline's ICB-retry can mutate plDesc.
	if (!pTaskSS && ctx.meshSlabMSLLibrary) {
		ctx.meshSlabCompanionDesc = [plDesc copy];		// retained
		ctx.meshSlabCompanionDesc.payloadMemoryLength = 32;	// MVKMeshSlabPayload = 6x uint32, rounded up
		ctx.meshSlabCompanionDesc.maxTotalThreadsPerObjectThreadgroup = 1;	// one-thread stub
		// Each slab-stub object TG spawns <= kMVKMeshSlabSpawnBudget (2^20 - 1) mesh TGs.
		// Keep objectBuffers[0].mutability at Default (bound via setObjectBytes / indirect arg buffer).
		ctx.meshSlabCompanionDesc.maxTotalThreadgroupsPerMeshGrid = kMVKMeshSlabSpawnBudget;
		// Inherits meshThreadgroupSizeIsMultipleOfThreadExecutionWidth from plDesc; because !pTaskSS
		// skipped addTaskShaderToPipeline, objectThreadgroupSizeIsMultipleOfThreadExecutionWidth stays NO.
		// Companion draws are CPU-encoded object dispatches; they never ride an ICB.
		ctx.meshSlabCompanionDesc.supportIndirectCommandBuffers = NO;
	}
	return plDesc;
}

template<typename Vo>
static bool mvkShaderOutputsWriteLayer(const Vo& outputs) {
	for (const auto& out : outputs) {
		if (out.builtin == spv::BuiltInLayer && out.isUsed) { return true; }
	}
	return false;
}

template<class T>
static inline bool mvkDescriptorSupportsPrivateSampleMask(T* plDesc, bool usePrivateAPI) {
#if MVK_USE_METAL_PRIVATE_API
	return usePrivateAPI && plDesc.supportsSampleMaskMVK;
#else
	(void)plDesc; (void)usePrivateAPI;
	return false;
#endif
}

static inline uint32_t mvkEffectiveFixedSampleMask(const VkPipelineMultisampleStateCreateInfo* pMS) {
	if (!pMS || !pMS->pSampleMask) { return 0xFFFFFFFFu; }
	const uint32_t sc = (uint32_t)mvkSampleCountFromVkSampleCountFlagBits(pMS->rasterizationSamples);
	const uint32_t fullMask = (sc >= 32u) ? 0xFFFFFFFFu : ((1u << sc) - 1u);
	const uint32_t effMask = pMS->pSampleMask[0] & fullMask;
	return (effMask == fullMask) ? 0xFFFFFFFFu : effMask;
}

template<class T>
bool MVKGraphicsPipeline::addFragmentShaderToPipeline(T* plDesc,
													  const VkGraphicsPipelineCreateInfo* pCreateInfo,
													  SPIRVToMSLConversionConfiguration& shaderConfig,
													  MVKGraphicsCompileContext& ctx,
													  SPIRVShaderOutputs& shaderOutputs,
													  const VkPipelineShaderStageCreateInfo* pFragmentSS,
													  VkPipelineCreationFeedback* pFragmentFB) {
	// Classify layer writes BEFORE `if (pFragmentSS)` so fragmentless VS/TES/GS/Mesh pipelines are covered.
	ctx.writesLayer = mvkShaderOutputsWriteLayer(shaderOutputs);
	const auto& implicit = ctx.stageResources[kMVKShaderStageFragment].implicitBuffers.ids;
	auto& mtlFeats = getMetalFeatures();
	if (pFragmentSS) {
		// Scope Fragment stage shaderConfig mutations via RAII so GS pipelines (which compile
		// Fragment before Feeder VS on the same shaderConfig) never leak fixed_subgroup_size or
		// fragment-only mslOptions/shaderInputs/samplerRecordDescriptors into Feeder VS codegen or cache keys.
		struct MVKScopedFragmentShaderConfigGuard {
			SPIRVToMSLConversionConfiguration& cfg;
			SPIRVToMSLConversionOptions savedOptions;
			std::vector<uint32_t> savedDiscreteSets;
			std::vector<mvk::MSLResourceBinding> savedResourceBindings;
			std::vector<mvk::DescriptorBinding> savedDynamicBufferDescriptors;
				mvk::MSLFramebufferFetchSlotMap savedFBFetchSlotMap;
			bool savedPrevStageOutputsComplete;

			explicit MVKScopedFragmentShaderConfigGuard(SPIRVToMSLConversionConfiguration& c)
				: cfg(c),
				  savedOptions(c.options),
				  savedDiscreteSets(c.discreteDescriptorSets),
				  savedResourceBindings(c.resourceBindings),
				  savedDynamicBufferDescriptors(c.dynamicBufferDescriptors),
				  savedFBFetchSlotMap(c.fbFetchSlotMap),
				  savedPrevStageOutputsComplete(c.prevStageOutputsComplete) {}

			~MVKScopedFragmentShaderConfigGuard() {
				cfg.options = std::move(savedOptions);
				cfg.discreteDescriptorSets = std::move(savedDiscreteSets);
				cfg.resourceBindings = std::move(savedResourceBindings);
				cfg.dynamicBufferDescriptors = std::move(savedDynamicBufferDescriptors);
					cfg.outFallbackUsedBindings.clear();
				cfg.fbFetchSlotMap = savedFBFetchSlotMap;
				cfg.prevStageOutputsComplete = savedPrevStageOutputsComplete;
				cfg.shaderInputs.clear();
				cfg.shaderOutputs.clear();
			}
		};
		MVKScopedFragmentShaderConfigGuard fsCfgGuard(shaderConfig);

		shaderConfig.options.entryPointStage = spv::ExecutionModelFragment;
		addCommonImplicitBuffersToShaderConfig(shaderConfig, implicit);
		shaderConfig.options.mslOptions.view_mask_buffer_index = implicit[MVKImplicitBuffer::ViewRange];
		shaderConfig.options.entryPointName = pFragmentSS->pName;
		shaderConfig.options.mslOptions.capture_output_to_buffer = false;
		shaderConfig.options.mslOptions.draw_id_buffer_index = 0;
		shaderConfig.options.mslOptions.fixed_subgroup_size = mvkDefaultFixedSubgroupSize(mtlFeats, pFragmentSS->flags);
		setEmulatedReversedDepthViewportConfig(shaderConfig, implicit, false);
		/* check_discarded_frag_stores emits simd_is_helper_thread() guards around discarded fragment stores,
		 * and is intended for Apple GPUs. On non-Apple GPUs, this can trigger a Metal compiler error on
		 * Mac1 NVIDIA, and can classify covered fragments as helpers on legacy AMD Mac2. */
		shaderConfig.options.mslOptions.check_discarded_frag_stores = getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU;

		/* Enabling makes dEQP-VK.fragment_shader_interlock.basic.discard.image.pixel_ordered.1xaa.no_sample_shading.1024x1024 and similar tests fail. Requires investigation */
		shaderConfig.options.mslOptions.force_fragment_with_side_effects_execution = false;
		shaderConfig.options.mslOptions.input_attachment_is_ds_attachment = _inputAttachmentIsDSAttachment;
		const MVKGraphicsPipelineFBFetchSnapshot& fbSnap = _fbFetchSnapshot;
		if ((fbSnap.useFramebufferFetch && !fbSnap.requiresUnfusedSubpassSplit) || fbSnap.usesLocalReadAttIdxOrder) {
			shaderConfig.options.mslOptions.use_framebuffer_fetch_subpasses = (fbSnap.fbFetchSlotMap.subpassInputCount > 0u);
			shaderConfig.fbFetchSlotMap = fbSnap.fbFetchSlotMap;
		}
		shaderConfig.options.mslOptions.enable_per_vertex_inputs = getPhysicalDevice()->supportsFragmentShaderBarycentric();
		if (mtlFeats.needsSampleDrefLodArrayWorkaround) {
			shaderConfig.options.mslOptions.sample_dref_lod_array_as_grad = true;
		}
		shaderConfig.options.mslOptions.additional_fixed_sample_mask = 0xFFFFFFFFu;
		if (_isRasterizing && pCreateInfo->pMultisampleState) {		// Must ignore allowed bad pMultisampleState pointer if rasterization disabled
			if (!mvkDescriptorSupportsPrivateSampleMask(plDesc, getMVKConfig().useMetalPrivateAPI)) {
				uint32_t effMask = mvkEffectiveFixedSampleMask(pCreateInfo->pMultisampleState);
				if (effMask != 0xFFFFFFFFu) {
					shaderConfig.options.mslOptions.additional_fixed_sample_mask = effMask;
				}
			}
			shaderConfig.options.mslOptions.force_sample_rate_shading = pCreateInfo->pMultisampleState->sampleShadingEnable && pCreateInfo->pMultisampleState->minSampleShading != 0.0f;
		}
		if (std::any_of(shaderOutputs.begin(), shaderOutputs.end(), [](const SPIRVShaderOutput& output) { return output.builtin == spv::BuiltInLayer; })) {
			shaderConfig.options.mslOptions.arrayed_subpass_input = true;
		}
		// Cross-stage harmonization: on plain VS->FS and app-MeshEXT->FS paths, the reflected outputs are a
		// complete description of the previous stage's user-location interface, enabling
		// fragment harmonization zero-fill for unbound varyings. Tessellation and GS paths
		// remain conservative until their output reflections cover every lowered slot.
		shaderConfig.prevStageOutputsComplete =
			(std::is_same<T, MTLRenderPipelineDescriptor>::value && !isTessellationPipeline()) ||
			(std::is_same<T, MTLMeshRenderPipelineDescriptor>::value && !isGeometryPipeline());
		addPrevStageOutputToShaderConversionConfig(shaderConfig, shaderOutputs);

		const bool captureFragSRFC = std::is_same<T, MTLRenderPipelineDescriptor>::value && ctx.allowSamplerRecordFC;
		id<MTLLibrary> rawMTLLib = nil;
		MTLFunctionConstantValues* baseFCVals = nil;
		MVKMTLFunction func = getMTLFunction(shaderConfig, pFragmentSS, pFragmentFB, ctx.fragmentModule, "Fragment", ctx,
											 captureFragSRFC ? &rawMTLLib : nullptr,
											 nullptr,
											 captureFragSRFC ? &baseFCVals : nullptr);
		id<MTLFunction> mtlFunc = func.getMTLFunction();
		plDesc.fragmentFunction = mtlFunc;
		if ( !mtlFunc ) {
			if (baseFCVals) {
				@synchronized (getMTLDevice()) { [baseFCVals release]; }
			}
			return false;
		}

		auto& funcRslts = func.shaderConversionResults;
		if (baseFCVals) {
			@synchronized (getMTLDevice()) { [baseFCVals release]; }
		}
		if (funcRslts.hasDemotedFramebufferFetchInput) {
			ctx.hasDemotedFramebufferFetchInput = true;
		}
		populateResourceUsage(ctx.stageResources[kMVKShaderStageFragment], shaderConfig, funcRslts, spv::ExecutionModelFragment, this);
		ctx.stageResources[kMVKShaderStageFragment].usesWritableResources =
			funcRslts.usesPhysicalStorageBufferAddressesCapability ||
			(ctx.fragmentModule && ctx.fragmentModule->hasDirectMSLLibrary()) ||
			hasShaderSubstitute() ||
			!_layout ||
			_layout->stageUsesWritableDescriptor(shaderConfig, spv::ExecutionModelFragment);
		_layout->populateBindOperations(ctx.stageResources[kMVKShaderStageFragment].bindScript, shaderConfig, spv::ExecutionModelFragment);
	}
	return verifyImplicitBuffers(kMVKShaderStageFragment, ctx);
}


template<class T>
bool MVKGraphicsPipeline::addVertexInputToPipeline(T* inputDesc,
												   const VkPipelineVertexInputStateCreateInfo* pVI,
												   const SPIRVToMSLConversionConfiguration& shaderConfig,
												   MVKGraphicsCompileContext& ctx) {
	if (!pVI) { return true; }
	MVKSmallVector<MVKTranslatedVertexBinding> localTranslatedBindings;
	auto& translatedBindings = ctx.isTwinCompile ? localTranslatedBindings : _translatedVertexBindings;

    // Collect extension structures
    VkPipelineVertexInputDivisorStateCreateInfo* pVertexInputDivisorState = nullptr;
	for (const auto* next = (VkBaseInStructure*)pVI->pNext; next; next = next->pNext) {
        switch (next->sType) {
        case VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO:
            pVertexInputDivisorState = (VkPipelineVertexInputDivisorStateCreateInfo*)next;
            break;
        default:
            break;
        }
    }

    // Vertex buffer bindings
	bool isVtxStrideStatic = !_dynamicStateFlags.has(MVKRenderStateFlag::VertexStride);
	int32_t maxBinding = -1;
	uint32_t vbCnt = pVI->vertexBindingDescriptionCount;
    for (uint32_t i = 0; i < vbCnt; i++) {
        const VkVertexInputBindingDescription* pVKVB = &pVI->pVertexBindingDescriptions[i];
        if (shaderConfig.isVertexBufferUsed(pVKVB->binding)) {

			// Vulkan allows any stride, but Metal requires multiples of 4 on older GPUs.
            if (isVtxStrideStatic && (pVKVB->stride % getMetalFeatures().vertexStrideAlignment) != 0) {
				if (!ctx.isTwinCompile) {
					setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Under Metal, vertex attribute binding strides must be aligned to %llu bytes.", getMetalFeatures().vertexStrideAlignment));
				}
                return false;
            }

			maxBinding = max<int32_t>(pVKVB->binding, maxBinding);
			uint32_t vbIdx = getMetalBufferIndexForVertexAttributeBinding(pVKVB->binding);
			if (!ctx.isTwinCompile) {
				_mtlVertexBuffers.set(vbIdx);
				_vkVertexBuffers.set(pVKVB->binding);
				if (pVKVB->binding < kMVKMaxBufferCount) {
					_vkVertexBufferStrides[pVKVB->binding] = isVtxStrideStatic ? pVKVB->stride : 0u;
				}
			}
			auto vbDesc = inputDesc.layouts[vbIdx];
			if (isVtxStrideStatic && pVKVB->stride == 0) {
				// Stride can't be 0, it will be set later to attributes' maximum offset + size
				// to prevent it from being larger than the underlying buffer permits.
				vbDesc.stride = 0;
				vbDesc.stepFunction = (decltype(vbDesc.stepFunction))MTLStepFunctionConstant;
				vbDesc.stepRate = 0;
			} else {
				vbDesc.stride = isVtxStrideStatic ? pVKVB->stride : MTLBufferLayoutStrideDynamic;
				// A vertex shader run as a compute kernel (tessellation, emulated geometry, and the
				// transform-feedback capture pass) fetches through a compute stage-in descriptor,
				// which needs compute-style step functions; a real render vertex descriptor needs
				// render-style ones. The descriptor TYPE is the exact signal — keying on the pipeline
				// kind instead mis-stamps the render pipeline an xfb-while-rasterizing draw also builds.
				constexpr bool vertexAsCompute = std::is_same<T, MTLStageInputOutputDescriptor>::value;
				vbDesc.stepFunction = (decltype(vbDesc.stepFunction))mvkMTLStepFunctionFromVkVertexInputRate(pVKVB->inputRate, vertexAsCompute);
				vbDesc.stepRate = 1;
			}
        }
    }

    // Vertex buffer divisors (step rates)
    std::unordered_set<uint32_t> zeroDivisorBindings;
    if (pVertexInputDivisorState) {
        uint32_t vbdCnt = pVertexInputDivisorState->vertexBindingDivisorCount;
        for (uint32_t i = 0; i < vbdCnt; i++) {
            const VkVertexInputBindingDivisorDescription* pVKVB = &pVertexInputDivisorState->pVertexBindingDivisors[i];
            if (shaderConfig.isVertexBufferUsed(pVKVB->binding)) {
                uint32_t vbIdx = getMetalBufferIndexForVertexAttributeBinding(pVKVB->binding);
                if ((NSUInteger)inputDesc.layouts[vbIdx].stepFunction == MTLStepFunctionPerInstance ||
					(NSUInteger)inputDesc.layouts[vbIdx].stepFunction == MTLStepFunctionThreadPositionInGridY) {
                    if (pVKVB->divisor == 0) {
                        inputDesc.layouts[vbIdx].stepFunction = (decltype(inputDesc.layouts[vbIdx].stepFunction))MTLStepFunctionConstant;
                        zeroDivisorBindings.insert(pVKVB->binding);
                    }
                    inputDesc.layouts[vbIdx].stepRate = pVKVB->divisor;
                }
            }
        }
    }

	// Vertex attributes
	// whether an attribute wider than its binding's static stride keeps its full Metal format (Apple GPUs)
	bool truncateWide = !isAppleGPU() || false;
	std::unordered_map<uint32_t, uint32_t> bindingMaxAttrEnd;
	uint32_t vaCnt = pVI->vertexAttributeDescriptionCount;
	for (uint32_t i = 0; i < vaCnt; i++) {
		const VkVertexInputAttributeDescription* pVKVA = &pVI->pVertexAttributeDescriptions[i];
		if (shaderConfig.isShaderInputLocationUsed(pVKVA->location)) {
			// An attribute whose binding has no VkVertexInputBindingDescription is invalid input
			// (VUID-VkPipelineVertexInputStateCreateInfo-binding-00615), so this cannot fire on a valid pipeline.
			// Passed through, it reaches Metal as an attribute on a layout that was never given a stride, and Metal's
			// vertex-descriptor validation aborts the process inside newRenderPipelineStateWithDescriptor ("Attribute at
			// index 0 references a buffer at index 30 that has no stride", SIGABRT; previously empirically,
			// arm64 and x86_64). Refuse the pipeline instead, whatever the vertex-stride dynamic state. pVertexInputState
			// is always consumed here: VK_EXT_vertex_input_dynamic_state and VK_EXT_graphics_pipeline_library are not
			// advertised, and mesh pipelines never reach this function; a fork that adopts either must skip this check
			// when the vertex-input state is dynamic or not part of the pipeline.
			bool vaBindingFound = false;
			for (uint32_t j = 0; j < vbCnt && !vaBindingFound; j++) {
				vaBindingFound = (pVI->pVertexBindingDescriptions[j].binding == pVKVA->binding);
			}
			if ( !vaBindingFound ) {
				if (!ctx.isTwinCompile) {
					setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Vertex attribute at location %u names vertex binding %u, but pVertexBindingDescriptions contains no such binding (VUID-VkPipelineVertexInputStateCreateInfo-binding-00615).", pVKVA->location, pVKVA->binding));
				}
				return false;
			}
			uint32_t vaBinding = pVKVA->binding;
			uint32_t vaOffset = pVKVA->offset;
			auto vaDesc = inputDesc.attributes[pVKVA->location];
			auto mtlFormat = (decltype(vaDesc.format))getPixelFormats()->getMTLVertexFormat(pVKVA->format);
			uint32_t attrSize = getPixelFormats()->getBytesPerBlock(pVKVA->format);

			// Vulkan allows offsets to exceed the buffer stride, but Metal doesn't.
			// If this is the case, fetch a translated artificial buffer binding, using the same MTLBuffer,
			// but that is translated so that the reduced VA offset fits into the binding stride.
			if (isVtxStrideStatic) {
				const VkVertexInputBindingDescription* pVKVB = pVI->pVertexBindingDescriptions;
				for (uint32_t j = 0; j < vbCnt; j++, pVKVB++) {
					if (pVKVB->binding == pVKVA->binding) {
						if (pVKVB->stride == 0) {
							// The step is set to constant, but we need to change stride to be non-zero for metal.
							// Look for the maximum offset + size to set as the stride.
							uint32_t vbIdx = getMetalBufferIndexForVertexAttributeBinding(pVKVB->binding);
							auto vbDesc = inputDesc.layouts[vbIdx];
							uint32_t strideLowBound = vaOffset + attrSize;
							if (vbDesc.stride < strideLowBound) vbDesc.stride = strideLowBound;
						} else if (vaOffset && vaOffset + attrSize > pVKVB->stride) {
							// Move vertex attribute offset into the stride. This vertex attribute may be
							// combined with other vertex attributes into the same translated buffer binding.
							// But if the reduced offset combined with the vertex attribute size still won't
							// fit into the buffer binding stride, force the vertex attribute offset to zero,
							// effectively dedicating this vertex attribute to its own buffer binding.
							uint32_t origOffset = vaOffset;
							vaOffset %= pVKVB->stride;
							if (vaOffset + attrSize > pVKVB->stride) {
								vaOffset = 0;
							}
							vaBinding = getTranslatedVertexBinding(vaBinding, origOffset - vaOffset, maxBinding, translatedBindings);
							if (zeroDivisorBindings.count(pVKVB->binding)) {
								zeroDivisorBindings.insert(vaBinding);
							}
						}
						break;
					}
				}
				if (attrSize && pVKVB->stride && attrSize > pVKVB->stride) {	// attrSize stays 0 when no binding matched (invalid input, VUID-VkPipelineVertexInputStateCreateInfo-binding-00615), and pVKVB then points one past the app's array, or is NULL
					/* Vulkan permits an attribute wider than its binding's stride (vertexAttributeAccessBeyondStride is
					 * advertised, MVKDevice.mm) as long as its address is component-aligned (VUID-vkCmdDraw-format-10390).
					 * Upstream e7c49d4e (2020) truncated the Metal format because Metal then asserted on overlapping
					 * attribute loads. previously on Apple silicon, both slices, debug layer armed, render and
					 * compute stage-in, rasterization on and off: the untruncated format creates and reads every component,
					 * and a fetch past the MTLBuffer's end is bounded per byte (tests).
					 * So Apple GPUs pass the format through; non-Apple GPUs (unmeasured) keep the truncation. */
					if (truncateWide) {
						MTLVertexFormat newFormat = mvkAdjustFormatVectorToSize((MTLVertexFormat)mtlFormat, pVKVB->stride);
						if (!ctx.isTwinCompile) {
							reportError(VK_SUCCESS, "Found attribute with size (%u) larger than it's binding's stride (%u). Changing descriptor format from %s to %s.",
										attrSize, pVKVB->stride, getPixelFormats()->getName((MTLVertexFormat)mtlFormat), getPixelFormats()->getName(newFormat));
						}
						mtlFormat = (decltype(vaDesc.format))newFormat;
					} else if (!ctx.isTwinCompile) {
						reportMessage(MVK_CONFIG_LOG_LEVEL_DEBUG, "Vertex attribute at location %u (%u bytes) is wider than its binding's stride (%u): keeping Metal format %s, which reads every component.",
									  pVKVA->location, attrSize, pVKVB->stride, getPixelFormats()->getName((MTLVertexFormat)mtlFormat));
					}
				}
			}

			uint64_t attrEnd64 = uint64_t(vaOffset) + uint64_t(attrSize);
			uint32_t& curMaxEnd = bindingMaxAttrEnd[vaBinding];
			curMaxEnd = std::max<uint32_t>(curMaxEnd, uint32_t(std::min<uint64_t>(attrEnd64, UINT32_MAX)));

			vaDesc.format = mtlFormat;
			vaDesc.bufferIndex = (decltype(vaDesc.bufferIndex))getMetalBufferIndexForVertexAttributeBinding(vaBinding);
			vaDesc.offset = vaOffset;
		}
	}

	// Run through the vertex bindings. Add a new Metal vertex layout for each translated binding,
	// identical to the original layout. The translated binding will index into the same MTLBuffer,
	// but at an offset that is one or more strides away from the original.
	for (uint32_t i = 0; i < vbCnt; i++) {
		const VkVertexInputBindingDescription* pVKVB = &pVI->pVertexBindingDescriptions[i];
		uint32_t vbVACnt = shaderConfig.countShaderInputsAt(pVKVB->binding);
		if (vbVACnt > 0) {
			uint32_t vbIdx = getMetalBufferIndexForVertexAttributeBinding(pVKVB->binding);
			auto vbDesc = inputDesc.layouts[vbIdx];

			uint32_t xldtVACnt = 0;
			for (auto& xltdBind : translatedBindings) {
				if (xltdBind.binding == pVKVB->binding) {
					uint32_t vbXltdIdx = getMetalBufferIndexForVertexAttributeBinding(xltdBind.translationBinding);
					auto vbXltdDesc = inputDesc.layouts[vbXltdIdx];
					vbXltdDesc.stride = vbDesc.stride;
					vbXltdDesc.stepFunction = vbDesc.stepFunction;
					vbXltdDesc.stepRate = vbDesc.stepRate;
					xldtVACnt += xltdBind.mappedAttributeCount;
					if (!ctx.isTwinCompile) {
						_mtlVertexBuffers.set(vbXltdIdx);
					}
				}
			}

			// If all of the vertex attributes at this vertex buffer binding have been translated, remove it.
			if (xldtVACnt == vbVACnt) { vbDesc.stride = 0; }
		}
	}

    // Collect all bindings with zero divisors (resolving translated bindings to their source
    // Vulkan binding + translationOffset, and recording maxAttrEnd for vertexAttributeAccessBeyondStride).
	if (!ctx.isTwinCompile) {
		for (uint32_t binding : zeroDivisorBindings) {
			uint32_t stride = (uint32_t)inputDesc.layouts[getMetalBufferIndexForVertexAttributeBinding(binding)].stride;
			uint32_t srcBinding = binding;
			uint32_t translationOffset = 0u;
			for (const auto& xltdBind : translatedBindings) {
				if (xltdBind.translationBinding == binding) {
					srcBinding = xltdBind.binding;
					translationOffset = xltdBind.translationOffset;
					break;
				}
			}
			auto endIt = bindingMaxAttrEnd.find(binding);
			uint32_t maxAttrEnd = (endIt != bindingMaxAttrEnd.end()) ? endIt->second : 0u;
			if (maxAttrEnd == 0u && stride == 0u) { continue; }
			_zeroDivisorVertexBindings.push_back({ binding, stride, srcBinding, translationOffset, maxAttrEnd });
		}
	}

	return true;
}

// Adjusts step rates for per-instance vertex buffers based on the number of views to be drawn.
void MVKGraphicsPipeline::adjustVertexInputForMultiview(MTLVertexDescriptor* inputDesc, const VkPipelineVertexInputStateCreateInfo* pVI, uint32_t viewCount, uint32_t oldViewCount) {
	uint32_t vbCnt = pVI->vertexBindingDescriptionCount;
	const VkVertexInputBindingDescription* pVKVB = pVI->pVertexBindingDescriptions;
	for (uint32_t i = 0; i < vbCnt; ++i, ++pVKVB) {
		uint32_t vbIdx = getMetalBufferIndexForVertexAttributeBinding(pVKVB->binding);
		if (inputDesc.layouts[vbIdx].stepFunction == MTLVertexStepFunctionPerInstance) {
			inputDesc.layouts[vbIdx].stepRate = inputDesc.layouts[vbIdx].stepRate / oldViewCount * viewCount;
			for (auto& xltdBind : _translatedVertexBindings) {
				if (xltdBind.binding == pVKVB->binding) {
					uint32_t vbXltdIdx = getMetalBufferIndexForVertexAttributeBinding(xltdBind.translationBinding);
					inputDesc.layouts[vbXltdIdx].stepRate = inputDesc.layouts[vbXltdIdx].stepRate / oldViewCount * viewCount;
				}
			}
		}
	}
}

// Returns a translated binding for the existing binding and translation offset, creating it if needed.
uint32_t MVKGraphicsPipeline::getTranslatedVertexBinding(uint32_t binding, uint32_t translationOffset, uint32_t maxBinding, MVKSmallVector<MVKTranslatedVertexBinding>& translatedBindings) {
	// See if a translated binding already exists (for example if more than one VA needs the same translation).
	for (auto& xltdBind : translatedBindings) {
		if (xltdBind.binding == binding && xltdBind.translationOffset == translationOffset) {
			xltdBind.mappedAttributeCount++;
			return xltdBind.translationBinding;
		}
	}

	// Get next available binding point and add a translation binding description for it
	uint16_t xltdBindPt = (uint16_t)(maxBinding + translatedBindings.size() + 1);
	translatedBindings.push_back( {.binding = (uint16_t)binding, .translationBinding = xltdBindPt, .translationOffset = translationOffset, .mappedAttributeCount = 1u} );

	return xltdBindPt;
}

void MVKGraphicsPipeline::addTessellationToPipeline(MTLRenderPipelineDescriptor* plDesc,
													const SPIRVTessReflectionData& reflectData,
													const VkPipelineTessellationStateCreateInfo* pTS) {

	VkPipelineTessellationDomainOriginStateCreateInfo* pTessDomainOriginState = nullptr;
	if (pTS && reflectData.patchKind == spv::ExecutionModeTriangles) {
		for (const auto* next = (VkBaseInStructure*)pTS->pNext; next; next = next->pNext) {
			switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO:
				pTessDomainOriginState = (VkPipelineTessellationDomainOriginStateCreateInfo*)next;
				break;
			default:
				break;
			}
		}
	}

	plDesc.maxTessellationFactor = getDeviceProperties().limits.maxTessellationGenerationLevel;
	plDesc.tessellationFactorFormat = MTLTessellationFactorFormatHalf;  // FIXME Use Float when it becomes available
	plDesc.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
	plDesc.tessellationOutputWindingOrder = mvkMTLWindingFromSpvExecutionMode(reflectData.windingOrder);
	if (pTessDomainOriginState && pTessDomainOriginState->domainOrigin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT) {
		// Reverse the winding order for triangle patches with lower-left domains.
		if (plDesc.tessellationOutputWindingOrder == MTLWindingClockwise) {
			plDesc.tessellationOutputWindingOrder = MTLWindingCounterClockwise;
		} else {
			plDesc.tessellationOutputWindingOrder = MTLWindingClockwise;
		}
	}
	plDesc.tessellationPartitionMode = mvkMTLTessellationPartitionModeFromSpvExecutionMode(reflectData.partitionMode);
}

// Property shims for descriptor kinds that lack a given property. MTLMeshRenderPipelineDescriptor
// has no inputPrimitiveTopology (the mesh function fixes the topology), while both
// MTLRenderPipelineDescriptor and MTLMeshRenderPipelineDescriptor support private-API sampleMask
// and logicOperation categories via MTLRenderPipelineDescriptor+MoltenVK.h.
static inline void mvkSetInputPrimitiveTopology(MTLRenderPipelineDescriptor* plDesc, MTLPrimitiveTopologyClass topo) { plDesc.inputPrimitiveTopology = topo; }
static inline void mvkSetInputPrimitiveTopology(MTLMeshRenderPipelineDescriptor* plDesc, MTLPrimitiveTopologyClass topo) {}
#if MVK_USE_METAL_PRIVATE_API
template<class T>
static inline void mvkSetLogicOperationMVK(T* plDesc, bool enable, NSUInteger op) {
	if (plDesc.supportsLogicOperationMVK) {
		plDesc.logicOperationEnabledMVK = enable;
		plDesc.logicOperationMVK = op;
	}
}
template<class T>
static inline void mvkSetSampleMaskMVK(T* plDesc, NSUInteger mask) {
	if (plDesc.supportsSampleMaskMVK) {
		plDesc.sampleMaskMVK = mask;
	}
}
#endif

template<class T>
void MVKGraphicsPipeline::addFragmentOutputToPipeline(T* plDesc,
													  const VkGraphicsPipelineCreateInfo* pCreateInfo,
													  MVKGraphicsCompileContext& ctx) {
	// Topology
	if (!_isMeshShaderPipeline && pCreateInfo->pInputAssemblyState)
		mvkSetInputPrimitiveTopology(plDesc, getPrimitiveTopologyClass());

	const VkPipelineRenderingCreateInfo* pRendInfo = getRenderingCreateInfo(pCreateInfo);
	MVKPixelFormats* pixFmts = getPixelFormats();
	const MVKGraphicsPipelineFBFetchSnapshot& fbSnap = _fbFetchSnapshot;
	const bool useUnifiedOutputs = (fbSnap.useFramebufferFetch && !fbSnap.requiresUnfusedSubpassSplit) || fbSnap.usesLocalReadAttIdxOrder;

	if (useUnifiedOutputs) {
		for (uint32_t u = 0; u < fbSnap.unifiedColorSlotCount; ++u) {
			MTLRenderPipelineColorAttachmentDescriptor* colorDesc = plDesc.colorAttachments[u];
			colorDesc.pixelFormat = pixFmts->getMTLPixelFormat(fbSnap.unifiedColorFormats[u]);
			colorDesc.writeMask = MTLColorWriteMaskNone;
			colorDesc.blendingEnabled = NO;
		}
	}

	// Color attachments - must ignore bad pColorBlendState pointer if rasterization is disabled or subpass has no color attachments
    if (_isRasterizingColor && pCreateInfo->pColorBlendState) {
        const bool logicOpRequested = pCreateInfo->pColorBlendState->logicOpEnable;
#if MVK_USE_METAL_PRIVATE_API
        bool hasLogicOpEligibleAttachment = false;
        bool hasSRGBAttachment = false;
#endif
        for (uint32_t caIdx = 0; caIdx < pCreateInfo->pColorBlendState->attachmentCount; caIdx++) {
            const VkPipelineColorBlendAttachmentState* pCA = &pCreateInfo->pColorBlendState->pAttachments[caIdx];

			uint32_t caLoc = _colorAttachmentLocations[caIdx];
			if (caLoc == VK_ATTACHMENT_UNUSED) { continue; }

			uint32_t targetSlot = caLoc;
			if (useUnifiedOutputs) {
				if (fbSnap.usesLocalReadAttIdxOrder) {
					targetSlot = caIdx;
				} else {
					uint8_t mappedSlot = (caIdx < kMVKMaxColorAttachmentCount) ? fbSnap.fbFetchSlotMap.fragOutputColorSlots[caIdx] : 0xFFu;
					if (mappedSlot >= kMVKMaxColorAttachmentCount) { continue; }
					targetSlot = mappedSlot;
				}
			}

			VkFormat attachFmt = pRendInfo->pColorAttachmentFormats[caIdx];
			MTLPixelFormat mtlPixFmt = pixFmts->getMTLPixelFormat(attachFmt);
			bool supportsBlend = pixFmts->getCapabilities(mtlPixFmt) & kMVKMTLFmtCapsBlend;
			MTLRenderPipelineColorAttachmentDescriptor* colorDesc = plDesc.colorAttachments[targetSlot];
            colorDesc.pixelFormat = mtlPixFmt;

#if MVK_USE_METAL_PRIVATE_API
			if (logicOpRequested && mtlPixFmt != MTLPixelFormatInvalid) {
				if (pixFmts->isSRGBFormat(mtlPixFmt)) {
					hasSRGBAttachment = true;
				} else if (!pixFmts->isFloatingPointColorFormat(mtlPixFmt)) {
					hasLogicOpEligibleAttachment = true; // UINT, SINT, UNORM, SNORM
				}
			}
#endif

			if (colorDesc.pixelFormat == MTLPixelFormatRGB9E5Float) {
                // Metal doesn't allow disabling individual channels for a RGB9E5 render target.
                // Either all must be disabled or none must be disabled.
                // TODO: Use framebuffer fetch to support this anyway. I don't understand why Apple doesn't
                // support it, given that the only GPUs that support this in Metal also support framebuffer fetch.
                colorDesc.writeMask = mvkIsAnyFlagEnabled(pCA->colorWriteMask, VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT) ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
            } else {
                colorDesc.writeMask = mvkMTLColorWriteMaskFromVkChannelFlags(pCA->colorWriteMask);
            }
            // Don't set the blend state if we're not using this attachment.
            // The pixel format will be MTLPixelFormatInvalid in that case, and
            // Metal asserts if we turn on blending with that pixel format.
            // Metal will also assert if we turn on blending for any format that
            // does not support it. This is UB since we advertise it in feature
            // bits, but some applications will not bother to check. We can just
            // skip and log a warning in this case to avoid crashing.
            if (mtlPixFmt && supportsBlend) {
                // Vulkan §27.1: when logicOpEnable is VK_TRUE, blending is disabled for all attachments.
                colorDesc.blendingEnabled = !logicOpRequested && pCA->blendEnable;
                colorDesc.rgbBlendOperation = mvkMTLBlendOperationFromVkBlendOp(pCA->colorBlendOp);
                colorDesc.sourceRGBBlendFactor = mvkMTLBlendFactorFromVkBlendFactor(pCA->srcColorBlendFactor);
                colorDesc.destinationRGBBlendFactor = mvkMTLBlendFactorFromVkBlendFactor(pCA->dstColorBlendFactor);
                colorDesc.alphaBlendOperation = mvkMTLBlendOperationFromVkBlendOp(pCA->alphaBlendOp);
                colorDesc.sourceAlphaBlendFactor = mvkMTLBlendFactorFromVkBlendFactor(pCA->srcAlphaBlendFactor);
                colorDesc.destinationAlphaBlendFactor = mvkMTLBlendFactorFromVkBlendFactor(pCA->dstAlphaBlendFactor);
            } else if (!ctx.isTwinCompile && mtlPixFmt && !supportsBlend && !logicOpRequested && pCA->blendEnable) {
                reportWarning(VK_ERROR_FEATURE_NOT_PRESENT, "Blending is enabled for attachment with format %s, which does not support it.", pixFmts->getName(attachFmt));
            }
        }
#if MVK_USE_METAL_PRIVATE_API
        // Metal applies logicOperation to UINT/SINT/UNORM/SNORM
        // and leaves floating-point attachments unmodified even in mixed MRTs (0 validation errors), but
        // actively applies logicOperation to sRGB formats. Skip when no eligible attachment exists (pure
        // float/sRGB/0-attachment passes) so sRGB attachments stay unmodified per Vulkan §27.1.
        if (getMVKConfig().useMetalPrivateAPI && logicOpRequested && hasLogicOpEligibleAttachment) {
            if (!ctx.isTwinCompile && hasSRGBAttachment) {
                reportWarning(VK_ERROR_FEATURE_NOT_PRESENT,
                              "Metal applies logic operations pipeline-wide, including sRGB color attachments in mixed MRT passes.");
            }
            mvkSetLogicOperationMVK(plDesc, true,
                                    mvkMTLLogicOperationFromVkLogicOp(pCreateInfo->pColorBlendState->logicOp));
        }
#endif
    }

    // Depth & stencil attachment formats
	VkFormat vkDepthFmt = useUnifiedOutputs ? fbSnap.groupDepthFormat : pRendInfo->depthAttachmentFormat;
	VkFormat vkStencilFmt = useUnifiedOutputs ? fbSnap.groupStencilFormat : pRendInfo->stencilAttachmentFormat;
	MTLPixelFormat mtlDepthPixFmt = pixFmts->getMTLPixelFormat(vkDepthFmt);
	MTLPixelFormat mtlStencilPixFmt = pixFmts->getMTLPixelFormat(vkStencilFmt);

	if (pixFmts->isDepthFormat(mtlDepthPixFmt)) {
		plDesc.depthAttachmentPixelFormat = mtlDepthPixFmt;
	} else if (pixFmts->isDepthFormat(mtlStencilPixFmt)) {
		plDesc.depthAttachmentPixelFormat = mtlStencilPixFmt;
	}

	if (pixFmts->isStencilFormat(mtlStencilPixFmt)) {
		plDesc.stencilAttachmentPixelFormat = mtlStencilPixFmt;
	} else if (pixFmts->isStencilFormat(mtlDepthPixFmt)) {
		plDesc.stencilAttachmentPixelFormat = mtlDepthPixFmt;
	}

    // Multisampling - must ignore allowed bad pMultisampleState pointer if rasterization disabled
    if (_isRasterizing && pCreateInfo->pMultisampleState) {
        plDesc.rasterSampleCount = mvkSampleCountFromVkSampleCountFlagBits(pCreateInfo->pMultisampleState->rasterizationSamples);
#if MVK_USE_METAL_PRIVATE_API
        if (mvkDescriptorSupportsPrivateSampleMask(plDesc, getMVKConfig().useMetalPrivateAPI) &&
            pCreateInfo->pMultisampleState->pSampleMask) {
            uint32_t effMask = mvkEffectiveFixedSampleMask(pCreateInfo->pMultisampleState);
            if (effMask != 0xFFFFFFFFu) {
                mvkSetSampleMaskMVK(plDesc, effMask);
            }
        }
#endif
        plDesc.alphaToCoverageEnabled = pCreateInfo->pMultisampleState->alphaToCoverageEnable;
        plDesc.alphaToOneEnabled = pCreateInfo->pMultisampleState->alphaToOneEnable;

		// If the pipeline uses a specific render subpass, set its default sample count
		if (!ctx.isTwinCompile && pCreateInfo->renderPass) {
			((MVKRenderPass*)pCreateInfo->renderPass)->getSubpass(pCreateInfo->subpass)->setDefaultSampleCount(pCreateInfo->pMultisampleState->rasterizationSamples);
		}
    }
}

// the vertex-input bounds table's implicit-buffer offsets above the
// reserved vertex bindings. 14 is its FIXED slot and is what every pipeline gets when it fits; 6 is
// the one offset no vertex-stage implicit buffer uses (see the assignments below), and is taken
// only when 14 has no room (collectVertexRobustnessAttrs).
static constexpr uint32_t kMVKVertexRobustnessImplicitOffset = 14;

// Initializes the shader conversion config used to prepare the MSL library used by this pipeline.
void MVKGraphicsPipeline::initShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
													 const VkGraphicsPipelineCreateInfo* pCreateInfo,
													 const SPIRVTessReflectionData& reflectData,
													 MVKGraphicsCompileContext& ctx) {

	// Tessellation - must ignore allowed bad pTessellationState pointer if not tess pipeline
    VkPipelineTessellationDomainOriginStateCreateInfo* pTessDomainOriginState = nullptr;
    if (isTessellationPipeline() && pCreateInfo->pTessellationState) {
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pTessellationState->pNext; next; next = next->pNext) {
            switch (next->sType) {
            case VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO:
                pTessDomainOriginState = (VkPipelineTessellationDomainOriginStateCreateInfo*)next;
                break;
            default:
                break;
            }
        }
    }

	auto& mtlFeats = getMetalFeatures();
	auto& mvkCfg = getMVKConfig();
    shaderConfig.options.mslOptions.msl_version = mtlFeats.mslVersion;
    shaderConfig.options.mslOptions.texel_buffer_texture_width = mtlFeats.maxTextureDimension;
    shaderConfig.options.mslOptions.r32ui_linear_texture_alignment = (uint32_t)_device->getVkFormatTexelBufferAlignment(VK_FORMAT_R32_UINT, this);
    shaderConfig.options.mslOptions.swizzle_texture_samples = !mtlFeats.nativeTextureSwizzle;
	shaderConfig.options.mslOptions.texture_buffer_native = true;

	bool useMetalArgBuff = isUsingMetalArgumentBuffers();
	shaderConfig.options.mslOptions.argument_buffers = useMetalArgBuff;
	shaderConfig.options.mslOptions.force_active_argument_buffer_resources = false;
	shaderConfig.options.mslOptions.pad_argument_buffer_resources = useMetalArgBuff;
	shaderConfig.options.mslOptions.argument_buffers_tier = (SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::ArgumentBuffersTier)getMetalFeatures().argumentBuffersTier;
	shaderConfig.options.mslOptions.agx_manual_cube_grad_fixup = mtlFeats.needsCubeGradWorkaround;
	shaderConfig.options.mslOptions.agx_sanitize_infinite_position_w = getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU;
	// Apple9's whole 64-bit atomic surface (void unsigned min/max on device memory) — lets
	// the converter lower the InterlockedMax-without-return idiom instead of failing the
	// pipeline. NOT the shaderBufferInt64Atomics feature (see MVKDevice.mm).
	// full 64-bit atomic emulation (lock table; internal architecture).
	// Keyed off the table's EXISTENCE, not the knob: that folds in the Apple7 and
	// Xcode-16 gates and stays correct if the knob is toggled after device creation
	// (the lowering carries no zero-address guard). Single-owner rule: when emulating,
	// the native unused-result min/max fast path must be OFF — a native atomic_max and
	// a lock-table op on the same address would not exclude each other.
	// Diagnostic A/B (MVK_CONFIG_SAFE_SUBGROUP_REDUCE): lower integer subgroup
	// add-reduce/exclusive-scan to an explicit fold over the reported active lanes
	// instead of simd_sum()/simd_prefix_exclusive_sum(). Isolates inactive-lane
	// contamination as a cause of counted-but-unwritten indirect-draw records.
	// Costs a 32-step fold per reduction — never a shipping default.
	shaderConfig.options.mslOptions.safe_subgroup_reduce = mvkGetSafeSubgroupReduce();
	shaderConfig.options.mslOptions.subgroup_op_barrier = mvkGetSubgroupOpBarrier();
	configureAppleSiliconMSLOptions(shaderConfig.options.mslOptions, /*isRayTracing=*/false);
	// MSL has no double on any Metal device and shaderFloat64 is never advertised, so a
	// double-carrying module is already outside the Vulkan contract. Demote layout-free
	// scalar doubles to float (id Tech 8 exposure-average loops); layout-bearing shapes
	// keep their structured reject.
	shaderConfig.options.mslOptions.demote_fp64_to_fp32 = true;
	// robustBufferAccess2's clamps. The FEATURE bit is still false
	// (the CTS families that would adjudicate it skip on every
	// portability-subset implementation), so in a shipping run this is off and costs nothing;
	// `getEnabledRobustness2Features().robustBufferAccess2` is what turns it on.

	VkShaderStageFlags activeStages = 0;
	if (pCreateInfo->pStages) {
		for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
			activeStages |= pCreateInfo->pStages[i].stage;
		}
	}
	if (activeStages == 0) { activeStages = VK_SHADER_STAGE_ALL; }
	MVKPipelineLayout* layout = (MVKPipelineLayout*)pCreateInfo->layout;
	layout->populateShaderConversionConfig(shaderConfig, /*forRayTracing=*/false, activeStages);

	// Set implicit buffer indices
	// FIXME: Many of these are optional. We shouldn't set the ones that aren't
	// present--or at least, we should move the ones that are down to avoid running over
	// the limit of available buffers. But we can't know that until we compile the shaders.
	if (!ctx.isTwinCompile) {
		initReservedVertexAttributeBufferCount(pCreateInfo);
	}
	for (uint32_t i = 0; i < std::size(ctx.stageResources); i++) {
		MVKShaderStage stage = (MVKShaderStage)i;
		ctx.stageDirectBufferCounts[stage] = _descriptorBufferCounts.stages[stage];
		auto& ids = ctx.stageResources[stage].implicitBuffers.ids;
		std::fill(std::begin(ids.elements), std::end(ids.elements), kMVKImplicitBufferIndexInvalid);

		if (isMeshShaderPipeline() && (stage == kMVKShaderStageVertex || stage == kMVKShaderStageGeometry)) {
			// Compact 6-slot table (offsets 0..5 -> Metal slots 30..25), leaving 25 contiguous slots 0..24
			// (up to 31 slots 0..30 when implicits are unused). All unused Vertex/Tess/GS/XFB/VertexRobustness
			// entries stay kMVKImplicitBufferIndexInvalid (0xFF).
			ids[MVKImplicitBuffer::DynamicOffset]     = getImplicitBufferIndex(stage, 0); // slot 30
			ids[MVKImplicitBuffer::BufferSize]        = getImplicitBufferIndex(stage, 1); // slot 29
			ids[MVKImplicitBuffer::Swizzle]           = getImplicitBufferIndex(stage, 2); // slot 28 (SamplerRecords)
			ids[MVKImplicitBuffer::DrawId]            = getImplicitBufferIndex(stage, 3); // slot 27
			ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 4); // slot 26
			ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 5); // slot 25
			continue;
		}
		if (stage == kMVKShaderStageGeometry) {
			// Unified 6-slot (0..5) GS implicit table omitting EmulatedReversedDepthViewport (0xFF,
			// Slots sit directly below (30 - gsReserved).
			ids[MVKImplicitBuffer::DynamicOffset]     = getImplicitBufferIndex(stage, 0);
			ids[MVKImplicitBuffer::BufferSize]        = getImplicitBufferIndex(stage, 1);
			ids[MVKImplicitBuffer::Swizzle]           = getImplicitBufferIndex(stage, 2);
			ids[MVKImplicitBuffer::DrawId]            = getImplicitBufferIndex(stage, 3);
			ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 4);
			ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 5);
			continue;
		}
		ids[MVKImplicitBuffer::DynamicOffset]  = getImplicitBufferIndex(stage, 0);
		ids[MVKImplicitBuffer::BufferSize]     = getImplicitBufferIndex(stage, 1);
		ids[MVKImplicitBuffer::Swizzle]        = getImplicitBufferIndex(stage, 2);
		ids[MVKImplicitBuffer::Output]         = getImplicitBufferIndex(stage, 4);
		ids[MVKImplicitBuffer::EmulatedReversedDepthViewport] = getImplicitBufferIndex(stage, 7);
		uint32_t extra = getImplicitBufferIndex(stage, 3);
		switch (stage) {
			case kMVKShaderStageVertex:
				// Since we currently can't use multiview with tessellation or geometry shaders,
				// to conserve the number of buffer bindings, use the same bindings for the
				// view range buffer as for the tessellation index buffer.
				ids[MVKImplicitBuffer::ViewRange] = extra;
				ids[MVKImplicitBuffer::Index]     = extra;
				ids[MVKImplicitBuffer::DrawId]    = getImplicitBufferIndex(stage, 5);
				// Transform feedback: SPIRV-Cross addresses xfb capture buffer b at
				// xfb_buffer_index_base + b, so the four must form one contiguous ASCENDING index
				// block. getImplicitBufferIndex() descends as the slot rises, so buffer 0 takes the
				// highest slot. Only an xfb pipeline marks these needed, so every other pipeline
				// keeps its binding space (verifyImplicitBuffers rejects if a slot has no room).
				for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
					ids[getXfbCaptureImplicitBuffer(xfbBuff)] = getImplicitBufferIndex(stage, 12 - xfbBuff);
				}
				ids[MVKImplicitBuffer::XfbParams] = getImplicitBufferIndex(stage, 8);
				ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 13);
				ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 15);
				// the vertex-input bounds table. Vertex stage only — it is
				// the only stage with a stage-in fetch from a Vulkan vertex binding — and marked
				// `needed` only when the pipeline was built with the robustness option on, so a
				// pipeline without it keeps every slot it has today. : this is its FIXED slot;
				// collectVertexRobustnessAttrs() moves it to kMVKVertexRobustnessFallbackOffset
				// only when this one has no room.
				ids[MVKImplicitBuffer::VertexRobustness] = getImplicitBufferIndex(stage, kMVKVertexRobustnessImplicitOffset);
				break;
			case kMVKShaderStageFragment:
				ids[MVKImplicitBuffer::ViewRange] = extra;
				ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 6);
				ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 5);
				break;
			case kMVKShaderStageTessCtl:
				ids[MVKImplicitBuffer::PatchOutput]    = getImplicitBufferIndex(stage, 5);
				ids[MVKImplicitBuffer::TessLevel]      = getImplicitBufferIndex(stage, 6);
				ids[MVKImplicitBuffer::IndirectParams] = extra;
				ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 9);
				ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 10);
				break;
			case kMVKShaderStageTessEval:
				ids[MVKImplicitBuffer::IndirectParams] = extra;
				ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(stage, 6);
				ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(stage, 8);
				break;
			default:
				break;
		}
	}

	const VkPipelineRenderingCreateInfo* pRendInfo = getRenderingCreateInfo(pCreateInfo);
	MVKPixelFormats* pixFmts = getPixelFormats();

	// Disable any unused color attachments, because Metal validation can complain if the
	// fragment shader outputs a color value without a corresponding color attachment.
	// However, if alpha-to-coverage is enabled, we must enable the fragment shader first color output,
	// even without a color attachment present or in use, so that coverage can be calculated.
	// Must ignore allowed bad pMultisampleState pointer if rasterization disabled
	bool hasA2C = _isRasterizing && pCreateInfo->pMultisampleState && pCreateInfo->pMultisampleState->alphaToCoverageEnable;
	shaderConfig.options.mslOptions.enable_frag_output_mask = hasA2C ? 1 : 0;
	if (_isRasterizingColor && pCreateInfo->pColorBlendState) {
		if (false) {
			for (uint32_t caIdx = 0; caIdx < pCreateInfo->pColorBlendState->attachmentCount; caIdx++) {
				if (mvkIsColorAttachmentUsed(pRendInfo, caIdx)) {
					mvkEnableFlags(shaderConfig.options.mslOptions.enable_frag_output_mask, 1u << caIdx);
				}
			}
		} else {
			for (uint32_t caIdx = 0; caIdx < pCreateInfo->pColorBlendState->attachmentCount; caIdx++) {
				uint32_t caLoc = (caIdx < _colorAttachmentLocations.size()) ? _colorAttachmentLocations[caIdx] : caIdx;
				if (caLoc != VK_ATTACHMENT_UNUSED && caLoc < kMVKMaxColorAttachmentCount && mvkIsColorAttachmentUsed(pRendInfo, caIdx)) {
					mvkEnableFlags(shaderConfig.options.mslOptions.enable_frag_output_mask, 1u << caLoc);
				}
			}
		}
	}

	shaderConfig.options.mslOptions.ios_support_base_vertex_instance = mtlFeats.baseVertexInstanceDrawing;
	shaderConfig.options.mslOptions.texture_1D_as_2D = mvkCfg.texture1DAs2D;
	shaderConfig.options.mslOptions.enable_point_size_builtin = isRenderingPoints() || reflectData.pointMode;
	shaderConfig.options.mslOptions.enable_point_size_default = shaderConfig.options.mslOptions.enable_point_size_builtin;
	shaderConfig.options.mslOptions.default_point_size = 1.0f; // See VK_KHR_maintenance5
	shaderConfig.options.mslOptions.enable_frag_depth_builtin = pixFmts->isDepthFormat(pixFmts->getMTLPixelFormat(pRendInfo->depthAttachmentFormat));
	shaderConfig.options.mslOptions.enable_frag_stencil_ref_builtin = pixFmts->isStencilFormat(pixFmts->getMTLPixelFormat(pRendInfo->stencilAttachmentFormat));
    shaderConfig.options.shouldFlipVertexY = mvkCfg.shaderConversionFlipVertexY;
    shaderConfig.options.shouldFixupClipSpace = isDepthClipNegativeOneToOne(pCreateInfo);
    shaderConfig.options.mslOptions.tess_domain_origin_lower_left = pTessDomainOriginState && pTessDomainOriginState->domainOrigin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
    shaderConfig.options.mslOptions.multiview = mvkIsMultiview(pRendInfo->viewMask);
    shaderConfig.options.mslOptions.multiview_layered_rendering = getPhysicalDevice()->canUseInstancingForMultiview();
    shaderConfig.options.mslOptions.view_index_from_device_index = mvkAreAllFlagsEnabled(_flags, VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT);
	shaderConfig.options.mslOptions.replace_recursive_inputs = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0);
#if MVK_MACOS
    shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.simdPermute;
#else
    shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.quadPermute;
    shaderConfig.options.mslOptions.ios_use_simdgroup_functions = !!mtlFeats.simdPermute;
#endif

    shaderConfig.options.tessPatchKind = reflectData.patchKind;
    shaderConfig.options.numTessControlPoints = reflectData.numControlPoints;
}

uint32_t MVKGraphicsPipeline::getImplicitBufferIndex(MVKShaderStage stage, uint32_t bufferIndexOffset) {
	// getMetalBufferIndexForVertexAttributeBinding() counts down from the top of the Metal buffer
	// range and is unsigned, so a binding at or past maxPerStageBufferCount wraps to a huge value.
	// Truncated into ids it reads as a high index, which is indistinguishable from a real one to
	// verifyImplicitBuffers()' "is it above the descriptor buffers" test — so the buffer passes as
	// placed and the bogus index goes on to be baked into the MSL or bound. Detect the exhaustion
	// here instead, and leave a sentinel for verifyImplicitBuffers() to reject.
	uint64_t binding = (uint64_t)_reservedVertexAttributeBufferCount.stages[stage] + bufferIndexOffset;
	if (binding >= getMetalFeatures().maxPerStageBufferCount) { return kMVKImplicitBufferIndexInvalid; }
	return getMetalBufferIndexForVertexAttributeBinding((uint32_t)binding);
}

// Set the number of vertex attribute buffers consumed by this pipeline at each stage.
// Any implicit buffers needed by this pipeline will be assigned indexes below the range
// defined by this count below the max number of Metal buffer bindings per stage.
// Must be called before any calls to getImplicitBufferIndex().
void MVKGraphicsPipeline::initReservedVertexAttributeBufferCount(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	int32_t maxBinding = -1;
	uint32_t xltdBuffCnt = 0;

	// A mesh-shader pipeline (Mesh shader) has no vertex-input stage — per Vulkan spec
	// pVertexInputState is ignored and is null in practice (dEQP mesh_shader.* passes it as null).
	// VK_DYNAMIC_STATE_VERTEX_INPUT_EXT likewise permits a null pVertexInputState. In either case
	// there are no vertex buffers to reserve, so skip the scan (leaving maxBinding=-1, xltdBuffCnt=0
	// -> zero reserved vertex buffers) instead of dereferencing null (was an EXC_BAD_ACCESS crash in
	// initShaderConversionConfig for every extended_dynamic_state.mesh_shader.* case).
	const VkPipelineVertexInputStateCreateInfo* pVI = isMeshShaderPipeline() ? nullptr : pCreateInfo->pVertexInputState;
	if (pVI) {
		uint32_t vaCnt = pVI->vertexAttributeDescriptionCount;
		uint32_t vbCnt = pVI->vertexBindingDescriptionCount;

		// Determine the highest binding number used by the vertex buffers
		for (uint32_t vbIdx = 0; vbIdx < vbCnt; vbIdx++) {
			const VkVertexInputBindingDescription* pVKVB = &pVI->pVertexBindingDescriptions[vbIdx];
			maxBinding = max<int32_t>(pVKVB->binding, maxBinding);

			// Iterate through the vertex attributes and determine if any need a synthetic binding buffer to
			// accommodate offsets that are outside the stride, which Vulkan supports, but Metal does not.
			// This value will be worst case, as some synthetic buffers may end up being shared.
			for (uint32_t vaIdx = 0; vaIdx < vaCnt; vaIdx++) {
				const VkVertexInputAttributeDescription* pVKVA = &pVI->pVertexAttributeDescriptions[vaIdx];

				if (pVKVA->binding == pVKVB->binding) {
					uint32_t attrSize = getPixelFormats()->getBytesPerBlock(pVKVA->format);
					uint32_t vaOffset = pVKVA->offset;
					if (vaOffset && vaOffset + attrSize > pVKVB->stride) {
						xltdBuffCnt++;
					}
				}
			}
		}
	}

	// The number of reserved bindings we need for the vertex stage is determined from the largest vertex
	// attribute binding number, plus any synthetic buffer bindings created to support translated offsets.
	mvkClear<uint32_t>(_reservedVertexAttributeBufferCount.stages, kMVKShaderStageCount);
	_reservedVertexAttributeBufferCount.stages[kMVKShaderStageVertex]   = isMeshShaderPipeline() ? 0 : ((maxBinding + 1) + xltdBuffCnt);
	_reservedVertexAttributeBufferCount.stages[kMVKShaderStageTessCtl]  = isTessellationPipeline() ? kMVKTessCtlNumReservedBuffers : 0;
	_reservedVertexAttributeBufferCount.stages[kMVKShaderStageTessEval] = isTessellationPipeline() ? kMVKTessEvalNumReservedBuffers : 0;
	_reservedVertexAttributeBufferCount.stages[kMVKShaderStageGeometry] =
		isGeometryPipeline() ? (_gsHasXfb ? kMVKGeometryNumReservedBuffers : kMVKGeometryNonXfbNumReservedBuffers) : 0;
}

// Initializes the vertex attributes in a shader conversion configuration.
void MVKGraphicsPipeline::addVertexInputToShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                                 const VkGraphicsPipelineCreateInfo* pCreateInfo,
                                                                 MVKGraphicsCompileContext& ctx) {
    // Set the shader conversion config vertex attribute information
    shaderConfig.shaderInputs.clear();
    const VkPipelineVertexInputStateCreateInfo* pVI = isMeshShaderPipeline() ? nullptr : pCreateInfo->pVertexInputState;
    uint32_t vaCnt = pVI ? pVI->vertexAttributeDescriptionCount : 0;
    for (uint32_t vaIdx = 0; vaIdx < vaCnt; vaIdx++) {
        const VkVertexInputAttributeDescription* pVKVA = &pVI->pVertexAttributeDescriptions[vaIdx];

        // Set binding and offset from Vulkan vertex attribute
        mvk::MSLShaderInput si;
        si.shaderVar.location = pVKVA->location;
        si.binding = pVKVA->binding;

        // Metal can't do signedness conversions on vertex buffers (rdar://45922847). If the shader
        // and the vertex attribute have mismatched signedness, we have to fix the shader
        // to match the vertex attribute. So tell SPIRV-Cross if we're expecting an unsigned format.
        // Only do this if the attribute could be reasonably expected to fit in the shader's
        // declared type. Programs that try to invoke undefined behavior are on their own.
        switch (getPixelFormats()->getFormatType(pVKVA->format) ) {
        case kMVKFormatColorUInt8:
            si.shaderVar.format = MSL_SHADER_VARIABLE_FORMAT_UINT8;
            break;

        case kMVKFormatColorUInt16:
            si.shaderVar.format = MSL_SHADER_VARIABLE_FORMAT_UINT16;
            break;

        case kMVKFormatDepthStencil:
            // Only some depth/stencil formats have unsigned components.
            switch (pVKVA->format) {
            case VK_FORMAT_S8_UINT:
            case VK_FORMAT_D16_UNORM_S8_UINT:
            case VK_FORMAT_D24_UNORM_S8_UINT:
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
                si.shaderVar.format = MSL_SHADER_VARIABLE_FORMAT_UINT8;
                break;

            default:
                break;
            }
            break;

        default:
            break;

        }

        shaderConfig.shaderInputs.push_back(si);
    }

}

// Initializes the shader outputs in a shader conversion config from the next stage input.
void MVKGraphicsPipeline::addNextStageInputToShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                                    SPIRVShaderInputs& shaderInputs) {
    shaderConfig.shaderOutputs.clear();

	mvk::MSLShaderInterfaceVariable so;
	auto& sosv = so.shaderVar;
	for (auto& si : shaderInputs) {
		if ( !si.isUsed ) { continue; }

        sosv.location = si.location;
		sosv.component = si.component;
        sosv.builtin = si.builtin;
        sosv.vecsize = si.vecWidth;
		sosv.rate = si.perPatch ? MSL_SHADER_VARIABLE_RATE_PER_PATCH : MSL_SHADER_VARIABLE_RATE_PER_VERTEX;
		sosv.composite_byte_size = si.compositeByteSize;
		sosv.composite_byte_align = si.compositeByteAlign;

        switch (si.baseType) {
            case SPIRType::SByte:
            case SPIRType::UByte:
                sosv.format = MSL_SHADER_VARIABLE_FORMAT_ANY8;
                break;

            case SPIRType::UShort:
                sosv.format = MSL_SHADER_VARIABLE_FORMAT_UINT16;
                break;

			case SPIRType::Half:
			case SPIRType::Short:
				sosv.format = MSL_SHADER_VARIABLE_FORMAT_ANY16;
				break;

			case SPIRType::Float:
			case SPIRType::Int:
			case SPIRType::UInt:
				sosv.format = MSL_SHADER_VARIABLE_FORMAT_ANY32;
				break;

			case SPIRType::Int64:
			case SPIRType::UInt64:
			case SPIRType::Double:
				sosv.format = MSL_SHADER_VARIABLE_FORMAT_ANY64;
				break;

            default:
				sosv.format = MSL_SHADER_VARIABLE_FORMAT_OTHER;
                break;
        }

        shaderConfig.shaderOutputs.push_back(so);
    }
}

// Initializes the shader inputs in a shader conversion config from the previous stage output.
void MVKGraphicsPipeline::addPrevStageOutputToShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                                     SPIRVShaderOutputs& shaderOutputs) {
    shaderConfig.shaderInputs.clear();

	mvk::MSLShaderInput si;
	auto& sisv = si.shaderVar;
	for (auto& so : shaderOutputs) {
		if ( !so.isUsed ) { continue; }

        sisv.location = so.location;
		sisv.component = so.component;
        sisv.builtin = so.builtin;
        sisv.vecsize = so.vecWidth;
		sisv.rate = so.perPatch ? MSL_SHADER_VARIABLE_RATE_PER_PATCH
			: (so.perPrimitive ? MSL_SHADER_VARIABLE_RATE_PER_PRIMITIVE : MSL_SHADER_VARIABLE_RATE_PER_VERTEX);
		// 64-bit integer fragment-input harmonization: previous stage's scalar base type at this
		// location (0 = other, 1 = f32, 2 = i32, 3 = u32, 4 = i64_slot, 5 = u64_slot).
		if (so.isSplit64BitInt) {
			si.prevStageBaseType = so.isSigned64BitInt ? 4 : 5;
		} else {
			switch (so.baseType) {
				case SPIRV_CROSS_NAMESPACE::SPIRType::Float: si.prevStageBaseType = 1; break;
				case SPIRV_CROSS_NAMESPACE::SPIRType::Int:   si.prevStageBaseType = 2; break;
				case SPIRV_CROSS_NAMESPACE::SPIRType::UInt:  si.prevStageBaseType = 3; break;
				default:                                     si.prevStageBaseType = 0; break;
			}
		}

        switch (getPixelFormats()->getFormatType(mvkFormatFromOutput(so) ) ) {
            case kMVKFormatColorUInt8:
                sisv.format = MSL_SHADER_VARIABLE_FORMAT_UINT8;
                break;

            case kMVKFormatColorUInt16:
                sisv.format = MSL_SHADER_VARIABLE_FORMAT_UINT16;
                break;

			case kMVKFormatColorHalf:
			case kMVKFormatColorInt16:
				sisv.format = MSL_SHADER_VARIABLE_FORMAT_ANY16;
				break;

			case kMVKFormatColorFloat:
			case kMVKFormatColorInt32:
			case kMVKFormatColorUInt32:
				sisv.format = MSL_SHADER_VARIABLE_FORMAT_ANY32;
				break;

            default:
				sisv.format = MSL_SHADER_VARIABLE_FORMAT_OTHER;
                break;
        }

        shaderConfig.shaderInputs.push_back(si);
    }
}

// We render points if either the static topology or static polygon-mode dictate it.
// The topology class must be the same between static and dynamic, so point topology
// in static also implies point topology in dynamic.
// Metal does not support VK_POLYGON_MODE_POINT, but it can be emulated if the polygon mode
// is static, which allows both the topology and the pipeline topology-class to be set to points.
// This cannot be accomplished if the dynamic polygon mode has been changed to points when the
// pipeline is expecting triangles or lines, because the pipeline topology class will be incorrect.
bool MVKGraphicsPipeline::isRenderingPoints() {
	return getPrimitiveTopologyClass() == MTLPrimitiveTopologyClassPoint || getPrimitiveTopologyClass() == MTLPrimitiveTopologyClassUnspecified;
}

// We disable rasterization if either static rasterizerDiscard is enabled or the static cull mode dictates it.
bool MVKGraphicsPipeline::isRasterizationDisabled(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	if (!_dynamicStateFlags.has(MVKRenderStateFlag::RasterizerDiscardEnable) && pCreateInfo->pRasterizationState->rasterizerDiscardEnable)
		return true;
	if (!_dynamicStateFlags.has(MVKRenderStateFlag::CullMode) && pCreateInfo->pRasterizationState->cullMode == VK_CULL_MODE_FRONT_AND_BACK) {
		bool isTriangleOut = false;
		if ((_isMeshShaderPipeline || !false) && hasFixedRasterOutputTopology()) {
			isTriangleOut = (_outputPrimitiveTopologyClass == MTLPrimitiveTopologyClassTriangle);
		} else if (!_isMeshShaderPipeline && pCreateInfo->pInputAssemblyState) {
			// dynamicPrimitiveTopologyUnrestricted is false (VUID-03420), so even with
			// VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY a non-mesh pipeline stays in its static
			// topology class and can safely disable rasterization at PSO level.
			isTriangleOut = (mvkMTLPrimitiveTopologyClassFromVkPrimitiveTopology(
				pCreateInfo->pInputAssemblyState->topology) == MTLPrimitiveTopologyClassTriangle);
		}
		return isTriangleOut;
	}
	return false;
}

// We ask SPIRV-Cross to fix up the clip space from [-w, w] to [0, w] if a
// VkPipelineViewportDepthClipControlCreateInfoEXT is provided with negativeOneToOne enabled.
// Must ignore allowed bad pViewportState pointer if rasterization is disabled.
bool MVKGraphicsPipeline::isDepthClipNegativeOneToOne(const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	if (_isRasterizing && pCreateInfo->pViewportState ) {
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pViewportState->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT: return ((VkPipelineViewportDepthClipControlCreateInfoEXT*)next)->negativeOneToOne;
				default: break;
			}
		}
	}
	return false;
}

uint8_t MVKGraphicsPipeline::populateStageSamplerAndRobustConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
																 MVKShaderStage slotStage,
																 const MVKGraphicsCompileContext& ctx,
																 uint32_t descBufferCount) {
	(void)shaderConfig; (void)slotStage; (void)ctx; (void)descBufferCount;
	return 0;
}

MVKMTLFunction MVKGraphicsPipeline::getMTLFunction(SPIRVToMSLConversionConfiguration& shaderConfig,
												   const VkPipelineShaderStageCreateInfo* pShaderStage,
												   VkPipelineCreationFeedback* pStageFB,
												   MVKShaderModule* pShaderModule,
												   const char* pStageName,
												   MVKGraphicsCompileContext& ctx,
												   id<MTLLibrary>* pOutMTLLib,
												   MVKVulkanAPIDeviceObject* compileErrorOwnerOverride,
												   MTLFunctionConstantValues** pOutBaseFCValues) {
	MVKShaderStage slotStage = mvkSlotStageForExecModel(shaderConfig.options.entryPointStage);
	uint8_t activeStageMask = populateStageSamplerAndRobustConfig(shaderConfig, slotStage, ctx, ctx.stageDirectBufferCounts[slotStage]);

	if (!pShaderModule) {
		if (!ctx.isTwinCompile) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "%s shader stage is missing a shader module.", pStageName));
		}
		return MVKMTLFunctionNull;
	}
	auto isRasterPositionStage = [](spv::ExecutionModel stage) -> bool {
		return stage == spv::ExecutionModelVertex ||
			   stage == spv::ExecutionModelTessellationEvaluation ||
			   stage == spv::ExecutionModelGeometry ||
			   stage == spv::ExecutionModelMeshEXT;
	};
	struct ScopedForcePositionInvariant {
		bool& flag;
		bool prior;
		ScopedForcePositionInvariant(bool& f, bool enable) : flag(f), prior(f) { flag = enable; }
		~ScopedForcePositionInvariant() { flag = prior; }
	};
	const bool forcePosInv =
		getMVKConfig().forcePositionInvariant &&
		_isRasterizing &&
		(shaderConfig.options.mslOptions.msl_version >= SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::make_msl_version(2, 1)) &&
		!shaderConfig.options.mslOptions.capture_output_to_buffer &&
		!shaderConfig.options.mslOptions.disable_rasterization &&
		isRasterPositionStage(shaderConfig.options.entryPointStage);
	ScopedForcePositionInvariant posInvGuard(shaderConfig.options.mslOptions.force_position_invariant, forcePosInv);
	(void)pOutMTLLib; (void)compileErrorOwnerOverride; (void)pOutBaseFCValues;
	MVKMTLFunction func = pShaderModule->getMTLFunction(&shaderConfig, pShaderStage->pSpecializationInfo, this, pStageFB);
	if ( !func.getMTLFunction() ) {
		if (!ctx.isTwinCompile) {
			if (shouldFailOnPipelineCompileRequired()) {
				setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
			} else if (!compileErrorOwnerOverride) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "%s shader function could not be compiled into pipeline. See previous logged error.", pStageName));
			}
		} else {
			MVKLogError("%s lazy sampler-lowering twin function could not be compiled.", pStageName);
		}
		return func;
	}

	if (activeStageMask != 0) {
		MVKLogDebug("Sampler emulation: lowered %s shader (mask=0x%x, needsSamplerRecordsBuffer=%u).",
					pStageName, activeStageMask, 0u);
	}
	return func;
}

MVKGraphicsPipeline::~MVKGraphicsPipeline() {
	if (_registeredObjectMeshPipeline) { _device->unregisterObjectMeshPipeline(); }
	MVKSmallVector<id, 32> loweredMetalObjs;
	_meshSlabSlot.detachMetalObjects(loweredMetalObjs);
	_feederBank.detachMetalObjects(loweredMetalObjs);
	if (_gsArgBufFallback) {
		_gsArgBufFallback->detachMetalObjects(loweredMetalObjs);
	}
	mvkReleaseRetiredSlabCompanionPSOs(this);
	@synchronized (getMTLDevice()) {
		for (id obj : loweredMetalObjs) {
			[obj release];
		}
		for (auto& kv : _multiviewMTLPipelineStates) {
			if (kv.second && kv.second != _mtlPipelineState) {
				[kv.second release];
			}
		}
		[_mtlTessControlStageState release];
		[_mtlPipelineState release];
	}
	_multiviewMTLPipelineStates.clear();
	if (_ownsVertexModule && _vertexModule) { _vertexModule->destroy(); }
	if (_ownsTessCtlModule && _tessCtlModule) { _tessCtlModule->destroy(); }
	if (_ownsTessEvalModule && _tessEvalModule) { _tessEvalModule->destroy(); }
	if (_ownsGeometryModule && _geometryModule) { _geometryModule->destroy(); }
	if (_ownsFragmentModule && _fragmentModule) { _fragmentModule->destroy(); }
	if (_ownsMeshModule && _meshModule) { _meshModule->destroy(); }
	if (_ownsTaskModule && _taskModule) { _taskModule->destroy(); }
}


#pragma mark -
#pragma mark MVKComputePipeline

MVKComputePipeline::MVKComputePipeline(MVKDevice* device,
									   MVKPipelineCache* pipelineCache,
									   MVKPipeline* parent,
									   const VkComputePipelineCreateInfo* pCreateInfo) :
	MVKPipeline(device, pipelineCache, (MVKPipelineLayout*)pCreateInfo->layout, getPipelineCreateFlags(pCreateInfo), parent) {

	_allowsDispatchBase = mvkAreAllFlagsEnabled(_flags, VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT);

	const VkPipelineCreationFeedbackCreateInfo* pFeedbackInfo = nullptr;
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO:
				pFeedbackInfo = (VkPipelineCreationFeedbackCreateInfo*)next;
				break;
			default:
				break;
		}
	}

	warnIfUnsupportedRobustnessEnabled(this, pCreateInfo);

	// Initialize feedback. The VALID bit must be initialized, either set or cleared.
	// We'll set the VALID bit on the stage feedback when we compile it.
	VkPipelineCreationFeedback* pPipelineFB = nullptr;
	VkPipelineCreationFeedback* pStageFB = nullptr;
	uint64_t pipelineStart = 0;
	if (pFeedbackInfo) {
		pPipelineFB = pFeedbackInfo->pPipelineCreationFeedback;
		// n.b. Do *NOT* use mvkClear().
		pPipelineFB->flags = 0;
		pPipelineFB->duration = 0;
		for (uint32_t i = 0; i < pFeedbackInfo->pipelineStageCreationFeedbackCount; ++i) {
			pFeedbackInfo->pPipelineStageCreationFeedbacks[i].flags = 0;
			pFeedbackInfo->pPipelineStageCreationFeedbacks[i].duration = 0;
		}
		pStageFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[0];
		pipelineStart = mvkGetTimestamp();
	}

	MVKMTLFunction func = getMTLFunction(pCreateInfo, pStageFB);
	_mtlThreadgroupSize = func.threadGroupSize;
	_mtlPipelineState = nil;

	id<MTLFunction> mtlFunc = func.getMTLFunction();
	if (mtlFunc) {
		MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// temp retain
		plDesc.computeFunction = mtlFunc;
		plDesc.maxTotalThreadsPerThreadgroup = _mtlThreadgroupSize.width * _mtlThreadgroupSize.height * _mtlThreadgroupSize.depth;
		plDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = mvkIsAnyFlagEnabled(pCreateInfo->stage.flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT);

		// Metal does not allow the name of the pipeline to be changed after it has been created,
		// and we need to create the Metal pipeline immediately to provide error feedback to app.
		// The best we can do at this point is set the pipeline name from the layout.
		setMetalObjectLabel(plDesc, ((MVKPipelineLayout*)pCreateInfo->layout)->getDebugName());

		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(this);
		_mtlPipelineState = plc->newMTLComputePipelineState(plDesc);	// retained
		plc->destroy();
		[plDesc release];															// temp release

		if ( !_mtlPipelineState ) { _hasValidMTLPipelineStates = false; }
	} else {
		_hasValidMTLPipelineStates = false;
	}
	if (pPipelineFB) {
		if (_hasValidMTLPipelineStates) { mvkEnableFlags(pPipelineFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT); }
		pPipelineFB->duration = mvkGetElapsedNanoseconds(pipelineStart);
	}

	_stageResources.implicitBuffers.ids[MVKImplicitBuffer::PushConstant] = _layout->getPushConstantResourceIndex(kMVKShaderStageCompute);
	verifyImplicitBuffers(_stageResources.implicitBuffers, "Compute", _descriptorBufferCounts.stages[kMVKShaderStageCompute], this);
}

// Returns a MTLFunction to use when creating the MTLComputePipelineState.
MVKMTLFunction MVKComputePipeline::getMTLFunction(const VkComputePipelineCreateInfo* pCreateInfo,
												  VkPipelineCreationFeedback* pStageFB) {

    const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->stage;
    if ( !mvkAreAllFlagsEnabled(pSS->stage, VK_SHADER_STAGE_COMPUTE_BIT) ) { return MVKMTLFunctionNull; }

	_module = getOrCreateShaderModule(_device, pSS, _ownsModule);

	warnIfUnsupportedRobustnessEnabled(this, pSS);

	auto& mtlFeats = getMetalFeatures();
	auto& mvkCfg = getMVKConfig();
    SPIRVToMSLConversionConfiguration shaderConfig;
	shaderConfig.options.entryPointName = pCreateInfo->stage.pName;
	shaderConfig.options.entryPointStage = spv::ExecutionModelGLCompute;
    shaderConfig.options.mslOptions.msl_version = mtlFeats.mslVersion;
    shaderConfig.options.mslOptions.texel_buffer_texture_width = mtlFeats.maxTextureDimension;
    shaderConfig.options.mslOptions.r32ui_linear_texture_alignment = (uint32_t)_device->getVkFormatTexelBufferAlignment(VK_FORMAT_R32_UINT, this);
    shaderConfig.options.mslOptions.swizzle_texture_samples = !mtlFeats.nativeTextureSwizzle;
	shaderConfig.options.mslOptions.texture_buffer_native = true;
	shaderConfig.options.mslOptions.dispatch_base = _allowsDispatchBase;
	shaderConfig.options.mslOptions.texture_1D_as_2D = mvkCfg.texture1DAs2D;
    shaderConfig.options.mslOptions.fixed_subgroup_size = mvkIsAnyFlagEnabled(pSS->flags, VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) ? 0 : mtlFeats.maxSubgroupSize;

	bool useMetalArgBuff = isUsingMetalArgumentBuffers();
	shaderConfig.options.mslOptions.argument_buffers = useMetalArgBuff;
	shaderConfig.options.mslOptions.force_active_argument_buffer_resources = false;
	shaderConfig.options.mslOptions.pad_argument_buffer_resources = useMetalArgBuff;
	shaderConfig.options.mslOptions.argument_buffers_tier = (SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::ArgumentBuffersTier)getMetalFeatures().argumentBuffersTier;

#if MVK_MACOS
    shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.simdPermute;
#else
    shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.quadPermute;
    shaderConfig.options.mslOptions.ios_use_simdgroup_functions = !!mtlFeats.simdPermute;
#endif

	MVKPipelineLayout* layout = (MVKPipelineLayout*)pCreateInfo->layout;
	layout->populateShaderConversionConfig(shaderConfig);

	// Set implicit buffer indices
	// FIXME: Many of these are optional. We shouldn't set the ones that aren't
	// present--or at least, we should move the ones that are down to avoid running over
	// the limit of available buffers. But we can't know that until we compile the shaders.
	_stageResources.implicitBuffers.ids[MVKImplicitBuffer::DynamicOffset] = getImplicitBufferIndex(0);
	_stageResources.implicitBuffers.ids[MVKImplicitBuffer::BufferSize]    = getImplicitBufferIndex(1);
	_stageResources.implicitBuffers.ids[MVKImplicitBuffer::Swizzle]       = getImplicitBufferIndex(2);
	_stageResources.implicitBuffers.ids[MVKImplicitBuffer::DispatchBase]  = getImplicitBufferIndex(3);

	addCommonImplicitBuffersToShaderConfig(shaderConfig, _stageResources.implicitBuffers.ids);
	shaderConfig.options.mslOptions.indirect_params_buffer_index = _stageResources.implicitBuffers.ids[MVKImplicitBuffer::DispatchBase];
	shaderConfig.options.mslOptions.replace_recursive_inputs = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0);

    MVKMTLFunction func = _module->getMTLFunction(&shaderConfig, pSS->pSpecializationInfo, this, pStageFB);
	if ( !func.getMTLFunction() ) {
		if (shouldFailOnPipelineCompileRequired()) {
			setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
		} else {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Compute shader function could not be compiled into pipeline. See previous logged error."));
		}
	}
	auto& funcRslts = func.shaderConversionResults;
	populateResourceUsage(_stageResources, shaderConfig, funcRslts, spv::ExecutionModelGLCompute);
	_layout->populateBindOperations(_stageResources.bindScript, shaderConfig, spv::ExecutionModelGLCompute);

	return func;
}

uint32_t MVKComputePipeline::getImplicitBufferIndex(uint32_t bufferIndexOffset) {
	return getMetalFeatures().maxPerStageBufferCount - (bufferIndexOffset + 1);
}

MVKComputePipeline::~MVKComputePipeline() {
	@synchronized (getMTLDevice()) {
		[_mtlPipelineState release];
		if (_ownsModule) delete _module;
	}
}

// With Metal3 argument buffers, the [[id(n)]] layout within each descriptor set's
// argument buffer is identical for every stage (indices derive from the set layout,
// not the stage), so the compute-stage bindings describe the ray tracing stages too.
// SPIRV-Cross matches bindings by execution model, so add retagged copies for the
// RT stage being converted.
static void addRTStageResourceBindings(SPIRVToMSLConversionConfiguration& shaderConfig, spv::ExecutionModel stage) {
	if (false) {
		size_t rbCnt = shaderConfig.resourceBindings.size();
		for (size_t i = 0; i < rbCnt; i++) {
			auto rb = shaderConfig.resourceBindings[i];
			if (rb.resourceBinding.stage != spv::ExecutionModelGLCompute) { continue; }
			rb.resourceBinding.stage = stage;
			rb.outIsUsedByShader = false;
			shaderConfig.resourceBindings.push_back(rb);
		}
		size_t dbCnt = shaderConfig.dynamicBufferDescriptors.size();
		for (size_t i = 0; i < dbCnt; i++) {
			auto db = shaderConfig.dynamicBufferDescriptors[i];
			if (db.stage != spv::ExecutionModelGLCompute) { continue; }
			db.stage = stage;
			shaderConfig.dynamicBufferDescriptors.push_back(db);
		}
		return;
	}
	for (auto& rb : shaderConfig.resourceBindings) {
		if (rb.resourceBinding.stage == spv::ExecutionModelGLCompute) {
			rb.resourceBinding.stage = stage;
			rb.outIsUsedByShader = false;
		}
	}
	for (auto& db : shaderConfig.dynamicBufferDescriptors) {
		if (db.stage == spv::ExecutionModelGLCompute) {
			db.stage = stage;
		}
	}
}


#pragma mark -
#pragma mark MVKPipelineCache

// Return a shader library from the specified shader conversion configuration sourced from the specified shader module.
MVKShaderLibrary* MVKPipelineCache::getShaderLibrary(SPIRVToMSLConversionConfiguration* pContext,
													 MVKShaderModule* shaderModule,
													 MVKPipeline* pipeline,
													 VkPipelineCreationFeedback* pShaderFeedback,
													 uint64_t startTime) {
	if (_isExternallySynchronized) {
		return getShaderLibraryImpl(pContext, shaderModule, pipeline, pShaderFeedback, startTime);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		return getShaderLibraryImpl(pContext, shaderModule, pipeline, pShaderFeedback, startTime);
	}
}

MVKShaderLibrary* MVKPipelineCache::getShaderLibraryImpl(SPIRVToMSLConversionConfiguration* pContext,
														 MVKShaderModule* shaderModule,
														 MVKPipeline* pipeline,
														 VkPipelineCreationFeedback* pShaderFeedback,
														 uint64_t startTime) {
	bool wasAdded = false;
	MVKShaderLibraryCache* slCache = getShaderLibraryCache(shaderModule->getKey());
	MVKShaderLibrary* shLib = slCache->getShaderLibrary(pContext, shaderModule, pipeline, &wasAdded, pShaderFeedback, startTime);
	if (wasAdded) { markDirty(); }
	else if (pShaderFeedback) { mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT); }
	return shLib;
}

// Returns a shader library cache for the specified shader module key, creating it if necessary.
MVKShaderLibraryCache* MVKPipelineCache::getShaderLibraryCache(MVKShaderModuleKey smKey) {
	MVKShaderLibraryCache* slCache = _shaderCache[smKey];
	if ( !slCache ) {
		slCache = new MVKShaderLibraryCache(this);
		_shaderCache[smKey] = slCache;
	}
	return slCache;
}


#pragma mark Streaming pipeline cache to and from offline memory

#if MVK_USE_CEREAL
static uint32_t kDataHeaderSize = (sizeof(uint32_t) * 4) + VK_UUID_SIZE;
#endif

// Entry type markers to be inserted into data stream
typedef enum {
	MVKPipelineCacheEntryTypeEOF = 0,
	MVKPipelineCacheEntryTypeShaderLibrary = 1,
} MVKPipelineCacheEntryType;

// Helper class to iterate through the shader libraries in a shader library cache in order to serialize them.
// Needs to support input of null shader library cache.
class MVKShaderCacheIterator : public MVKBaseObject {

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _pSLCache->getVulkanAPIObject(); };

protected:
	friend MVKPipelineCache;

	bool next() { return (++_index < (_pSLCache ? _pSLCache->_shaderLibraries.size() : 0)); }
	SPIRVToMSLConversionConfiguration& getShaderConversionConfig() { return _pSLCache->_shaderLibraries[_index].first; }
	MVKCompressor<std::string>& getCompressedMSL() { return _pSLCache->_shaderLibraries[_index].second->getCompressedMSL(); }
	SPIRVToMSLConversionResultInfo& getShaderConversionResultInfo() { return _pSLCache->_shaderLibraries[_index].second->_shaderConversionResultInfo; }
	MVKShaderCacheIterator(MVKShaderLibraryCache* pSLCache) : _pSLCache(pSLCache) {}

	MVKShaderLibraryCache* _pSLCache;
	size_t _count = 0;
	int32_t _index = -1;
};

VkResult MVKPipelineCache::writeData(size_t* pDataSize, void* pData) {
	if (_isExternallySynchronized) {
		return writeDataImpl(pDataSize, pData);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		return writeDataImpl(pDataSize, pData);
	}
}

#if MVK_USE_CEREAL

#endif

// Brings _dataSize up to date: after this returns, _dataSize is the exact byte count writeData()
// will emit for the cache's CURRENT contents, and _mtlBinaryArchiveData / _mtlBinaryArchiveRTData
// hold the snapshots that count refers to (the counting pass is what refreshes them —
// see writeData(ostream&, bool), and serializing a Metal archive is not byte-idempotent).
//
// ⚠ THE ZERO IS A SENTINEL, AND IT IS UNAMBIGUOUS. writeData() emits the 32-byte header
// (kDataHeaderSize / version / vendorID / deviceID / pipelineCacheUUID) unconditionally, so any
// counted cache — even a completely empty one — has _dataSize > 0. `_dataSize == 0` therefore
// means exactly "not counted since the last markDirty()", which is why no separate validity flag
// is needed. Caller must hold _shaderCacheLock (or the cache is externally synchronized).
void MVKPipelineCache::ensureDataSizeImpl() {
#if MVK_USE_CEREAL
	if (_dataSize != 0 && _mtlBinaryArchive && _binaryArchiveGate) {
		uint64_t curGen = _binaryArchiveGate->addGeneration.load(std::memory_order_acquire);
		if (curGen > 0 && curGen != _mtlBinaryArchiveSerializedGen) {
			markDirty();
		}
	}
	if (_dataSize == 0) {
		mvk::countbuf cb;
		ostream outStream(&cb);
		writeData(outStream, true);
		_dataSize = cb.buffSize;
	}
#endif
}

// If pData is not null, serializes at most pDataSize bytes of the contents of the cache into that
// memory location, and returns the number of bytes serialized in pDataSize. If pData is null,
// returns the number of bytes required to serialize the contents of this pipeline cache.
// This is the compliment of the readData() function. The two must be kept aligned.
VkResult MVKPipelineCache::writeDataImpl(size_t* pDataSize, void* pData) {
#if MVK_USE_CEREAL
	try {

		if ( !pDataSize ) { return VK_SUCCESS; }

		if (pData) {
			if (*pDataSize >= _dataSize) {
				mvk::membuf mb((char*)pData, _dataSize);
				ostream outStream(&mb);
				writeData(outStream);
				*pDataSize = _dataSize;
				return VK_SUCCESS;
			} else {
				*pDataSize = 0;
				return VK_INCOMPLETE;
			}
		} else {
			if (_dataSize == 0) {
				mvk::countbuf cb;
				ostream outStream(&cb);
				writeData(outStream, true);
				_dataSize = cb.buffSize;
			}
			*pDataSize = _dataSize;
			return VK_SUCCESS;
		}

	} catch (cereal::Exception& ex) {
		*pDataSize = 0;
		return reportError(VK_INCOMPLETE, "Error writing pipeline cache data: %s", ex.what());
	}
#else
	*pDataSize = 0;
	return reportError(VK_INCOMPLETE, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build MoltenVK with MVK_USE_CEREAL=1 build setting.");
#endif
}

// Serializes the data in this cache to a stream
void MVKPipelineCache::writeData(ostream& outstream, bool isCounting) {
#if MVK_USE_CEREAL
	MVKPerformanceTracker& perfTracker = isCounting
		? getPerformanceStats().pipelineCache.sizePipelineCache
		: getPerformanceStats().pipelineCache.writePipelineCache;

	uint32_t cacheEntryType;
	cereal::BinaryOutputArchive writer(outstream);

	// Write the data header...after ensuring correct byte-order.
	auto& devProps = getDeviceProperties();
	writer(NSSwapHostIntToLittle(kDataHeaderSize));
	writer(NSSwapHostIntToLittle(VK_PIPELINE_CACHE_HEADER_VERSION_ONE));
	writer(NSSwapHostIntToLittle(devProps.vendorID));
	writer(NSSwapHostIntToLittle(devProps.deviceID));
	writer(devProps.pipelineCacheUUID);

	// Shader libraries
	// Output a cache entry for each shader library, including the shader module key in each entry.
	cacheEntryType = MVKPipelineCacheEntryTypeShaderLibrary;
	for (auto& scPair : _shaderCache) {
		MVKShaderModuleKey smKey = scPair.first;
		MVKShaderCacheIterator cacheIter(scPair.second);
		while (cacheIter.next()) {
			uint64_t startTime = getPerformanceTimestamp();
			writer(cacheEntryType);
			writer(smKey);
			writer(cacheIter.getShaderConversionConfig());
			writer(cacheIter.getShaderConversionResultInfo());
			writer(cacheIter.getCompressedMSL());
			addPerformanceInterval(perfTracker, startTime);
		}
	}

	// Mark the end of the archive
	cacheEntryType = MVKPipelineCacheEntryTypeEOF;
	writer(cacheEntryType);
#else
	MVKAssert(false, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build MoltenVK with MVK_USE_CEREAL=1 build setting.");
#endif
}

// Loads any data indicated by the creation info.
// This is the compliment of the writeData() function. The two must be kept aligned.
void MVKPipelineCache::readData(const VkPipelineCacheCreateInfo* pCreateInfo) {
#if MVK_USE_CEREAL
	try {

		size_t byteCount = pCreateInfo->initialDataSize;
		uint32_t cacheEntryType;

		// Must be able to read the header and at least one cache entry type.
		if (byteCount < kDataHeaderSize + sizeof(cacheEntryType)) { return; }

		mvk::membuf mb((char*)pCreateInfo->pInitialData, byteCount);
		istream inStream(&mb);
		cereal::BinaryInputArchive reader(inStream);

		// Read the data header...and ensure correct byte-order.
		uint32_t hdrComponent;
		uint8_t pcUUID[VK_UUID_SIZE];
		auto& dvcProps = getDeviceProperties();

		reader(hdrComponent);	// Header size
		if (NSSwapLittleIntToHost(hdrComponent) !=  kDataHeaderSize) { return; }

		reader(hdrComponent);	// Header version
		if (NSSwapLittleIntToHost(hdrComponent) !=  VK_PIPELINE_CACHE_HEADER_VERSION_ONE) { return; }

		reader(hdrComponent);	// Vendor ID
		if (NSSwapLittleIntToHost(hdrComponent) !=  dvcProps.vendorID) { return; }

		reader(hdrComponent);	// Device ID
		if (NSSwapLittleIntToHost(hdrComponent) !=  dvcProps.deviceID) { return; }

		reader(pcUUID);			// Pipeline cache UUID
		if ( !mvkAreEqual(pcUUID, dvcProps.pipelineCacheUUID, VK_UUID_SIZE) ) { return; }

		bool done = false;
		while ( !done ) {
			reader(cacheEntryType);
			switch (cacheEntryType) {
				case MVKPipelineCacheEntryTypeShaderLibrary: {
					uint64_t startTime = getPerformanceTimestamp();

					MVKShaderModuleKey smKey;
					reader(smKey);

					SPIRVToMSLConversionConfiguration shaderConversionConfig;
					reader(shaderConversionConfig);

					SPIRVToMSLConversionResultInfo resultInfo;
					reader(resultInfo);

					MVKCompressor<std::string> compressedMSL;
					reader(compressedMSL);

					// Add the shader library to the staging cache.
					MVKShaderLibraryCache* slCache = getShaderLibraryCache(smKey);
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					slCache->addShaderLibrary(&shaderConversionConfig, resultInfo, compressedMSL);

					break;
				}

				default: {
					done = true;
					break;
				}
			}
		}

	} catch (cereal::Exception& ex) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Error reading pipeline cache data: %s", ex.what()));
	}
#else
	setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build MoltenVK with MVK_USE_CEREAL=1 build setting."));
#endif
}

// Mark the cache as dirty, so that existing streaming info is released
//
// ⚠ THE ARCHIVE SNAPSHOTS ARE DELIBERATELY *NOT* DROPPED HERE. They are
// not stale streaming state that a counting pass can rebuild on demand: Metal grants exactly one
// serializeToURL: per successful add*PipelineFunctions, so dropping a
// snapshot after, say, a vkMergePipelineCaches — which touches no archive at all — destroyed the
// only copy of the cache's GPU binaries. `_dataSize = 0` is still the whole dirty signal; the
// counting pass in writeData(ostream&, bool) decides for itself whether to re-serialize, keyed on
// _mtlBinaryArchive*Changed. Everything a markDirty() caller actually mutates (the shader
// libraries) is re-walked by that pass regardless.
void MVKPipelineCache::markDirty() {
	_dataSize = 0;
	_specializedFunctionKeysSnapshot.clear();
#if MVK_USE_CEREAL
	if (false) {		// gate-only: restore the legacy drop
		_mtlBinaryArchiveData.clear();
		_mtlBinaryArchiveRTData.clear();
	}
#endif
}

void MVKPipelineCache::markDirtySynchronized() {
	lock_guard<mutex> lock(_shaderCacheLock);
	markDirty();
}

MVKBinaryArchiveGate::~MVKBinaryArchiveGate() {
	if (tempURL) {
		@autoreleasepool {
			[NSFileManager.defaultManager removeItemAtURL: tempURL error: nil];
		}
		[tempURL release];
		tempURL = nil;
	}
}

MVKBinaryArchiveSnapshot MVKPipelineCache::snapshotMTLBinaryArchive(MVKDeferredCompileDiagnostics& deferredDiag,
																	MVKVulkanAPIDeviceObject* warningTarget) {
	MVKBinaryArchiveSnapshot snap;
	std::string warning;
	auto captureLocked = [&]() {
		@autoreleasepool {
			id<MTLBinaryArchive> arch = getMTLBinaryArchive(warning);
			if (arch) {
				snap.gate = _binaryArchiveGate;
				snap.archive = [arch retain];
				snap.hasContent = _mtlBinaryArchiveHasContent ||
					(_binaryArchiveGate && _binaryArchiveGate->addGeneration.load(std::memory_order_acquire) > 0);
			}
			std::string asyncWarn = takeAsyncArchiveWarning();
			if (warning.empty() && !asyncWarn.empty()) { warning = std::move(asyncWarn); }
		}
	};
	if (_isExternallySynchronized) {
		captureLocked();
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		captureLocked();
	}
	if (!warning.empty()) {
		deferredDiag.recordWarning(warningTarget ? warningTarget : this, std::move(warning));
	}
	return snap;
}

void MVKPipelineCache::recordAsyncArchiveWarning(std::string&& warning) {
	if (warning.empty()) { return; }
	lock_guard<mutex> lock(_archiveWarningLock);
	if (_deferredAsyncArchiveWarning.empty()) {
		_deferredAsyncArchiveWarning = std::move(warning);
	}
}

std::string MVKPipelineCache::takeAsyncArchiveWarning() {
	std::string out;
	lock_guard<mutex> lock(_archiveWarningLock);
	out.swap(_deferredAsyncArchiveWarning);
	return out;
}

void MVKPipelineCache::drainArchiveAddQueue() {
	if (_archiveAddQueue) {
		dispatch_sync(_archiveAddQueue, ^{});
	}
}

void MVKPipelineCache::commitMTLBinaryArchiveAdd() {
	auto commitLocked = [&]() {
		if (!_binaryArchiveGate) { return; }
		const uint64_t curGen = _binaryArchiveGate->addGeneration.load(std::memory_order_acquire);
		if (curGen > 0) {
			_mtlBinaryArchiveHasContent = true;
		}
		if (curGen > 0 && curGen != _mtlBinaryArchiveSerializedGen) {
			_mtlBinaryArchiveChanged = true;
			markDirty();
		}
	};
	if (_isExternallySynchronized) {
		commitLocked();
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		commitLocked();
	}
}

static void mvkCaptureArchiveWarning(std::string& outWarning, const char* prefix, NSError* err) {
	if (!outWarning.empty()) { return; }
	@autoreleasepool {
		NSString* desc = err.localizedDescription;
		NSString* formatted = [NSString stringWithFormat: @"%s: %s", prefix, desc ? desc.UTF8String : "(null)"];
		if (formatted) { outWarning = formatted.UTF8String; }
	}
}

static void mvkArchiveCompiledMeshDescriptor(id<MTLDevice> mtlDev,
											 MTLMeshRenderPipelineDescriptor* desc,
											 const MVKBinaryArchiveSnapshot& snap,
											 std::string& outWarning) {
	if (!desc || !snap) { return; }
	@autoreleasepool {
		std::unique_lock<std::shared_mutex> ioLk(snap.gate->ioLock);
		if (true) {
			// If a concurrent serializeToURL: already consumed Metal's 1-serialize-per-add
			// budget at addGeneration, verify (~0.05 ms) whether another thread already
			// archived this exact descriptor so duplicate addMesh* never triggers a
			// spurious "The file ... doesn't exist" serialize error.
			uint64_t curGen = snap.gate->addGeneration.load(std::memory_order_acquire);
			if (curGen > 0 && curGen == snap.gate->serializedGeneration) {
				MTLMeshRenderPipelineDescriptor* probeDesc = [desc copy];
				probeDesc.binaryArchives = @[ snap.archive ];
				NSError* probeErr = nil;
				id<MTLRenderPipelineState> hitPS = nil;
				@synchronized (mtlDev) {
					hitPS = [mtlDev newRenderPipelineStateWithMeshDescriptor: probeDesc
																	 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																  reflection: nil
																	   error: &probeErr];
				}
				[probeDesc release];
				if (hitPS) {
					@synchronized (mtlDev) {
						[hitPS release];
					}
					return;
				}
			}
		}
		NSError* addErr = nil;
		MTLMeshRenderPipelineDescriptor* addDesc = [desc copy];
		addDesc.binaryArchives = nil;
		bool added = !false &&
					 [snap.archive addMeshRenderPipelineFunctionsWithDescriptor: addDesc error: &addErr];
		[addDesc release];
		if (added) {
			snap.gate->addGeneration.fetch_add(1, std::memory_order_release);
		} else {
			mvkCaptureArchiveWarning(outWarning,
									 "Could not add mesh render pipeline to pipeline cache MTLBinaryArchive",
									 addErr);
		}
	}
}

static void mvkArchiveCompiledComputeDescriptor(id<MTLDevice> mtlDev,
												MTLComputePipelineDescriptor* desc,
												const MVKBinaryArchiveSnapshot& snap,
												std::string& outWarning) {
	if (!desc || !snap) { return; }
	@autoreleasepool {
		std::unique_lock<std::shared_mutex> ioLk(snap.gate->ioLock);
		if (true) {
			uint64_t curGen = snap.gate->addGeneration.load(std::memory_order_acquire);
			if (curGen > 0 && curGen == snap.gate->serializedGeneration) {
				MTLComputePipelineDescriptor* probeDesc = [desc copy];
				probeDesc.binaryArchives = @[ snap.archive ];
				NSError* probeErr = nil;
				id<MTLComputePipelineState> hitPS = nil;
				@synchronized (mtlDev) {
					hitPS = [mtlDev newComputePipelineStateWithDescriptor: probeDesc
																  options: MTLPipelineOptionFailOnBinaryArchiveMiss
															   reflection: nil
																	error: &probeErr];
				}
				[probeDesc release];
				if (hitPS) {
					@synchronized (mtlDev) {
						[hitPS release];
					}
					return;
				}
			}
		}
		NSError* addErr = nil;
		MTLComputePipelineDescriptor* addDesc = [desc copy];
		addDesc.binaryArchives = nil;
		bool added = !false &&
					 [snap.archive addComputePipelineFunctionsWithDescriptor: addDesc error: &addErr];
		[addDesc release];
		if (added) {
			snap.gate->addGeneration.fetch_add(1, std::memory_order_release);
		} else {
			mvkCaptureArchiveWarning(outWarning,
									 "Could not add compute pipeline to pipeline cache MTLBinaryArchive",
									 addErr);
		}
	}
}

// Lazily creates this cache's Metal binary archive. Returns nil, with a deferred warning, on failure.
id<MTLBinaryArchive> MVKPipelineCache::getMTLBinaryArchive(std::string& outWarning) {
	if (getMVKConfig().disableBinaryArchives || [MTLCaptureManager sharedCaptureManager].isCapturing) { return nil; }
	if ( !_mtlBinaryArchive ) {
		NSError* err = nil;
		MTLBinaryArchiveDescriptor* baDesc = [MTLBinaryArchiveDescriptor new];
		_mtlBinaryArchive = [getMTLDevice() newBinaryArchiveWithDescriptor: baDesc error: &err];	// retained
		[baDesc release];
		if ( !_mtlBinaryArchive ) {
			mvkCaptureArchiveWarning(outWarning, "Could not create pipeline cache MTLBinaryArchive", err);
		}
	}
	return _mtlBinaryArchive;
}

void MVKPipelineCache::applyMTLBinaryArchiveImpl(MTLComputePipelineDescriptor* plDesc, std::string& outWarning) {
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		// Compiles the pipeline into the archive when absent (the archive-attached
		// PSO creation that follows then reuses it, so the cold cost stays a single
		// compile), or returns quickly when already archived.
		NSError* err = nil;
		bool added = false;
		{
			std::unique_lock<std::shared_mutex> ioLk(_binaryArchiveGate->ioLock);
			added = [_mtlBinaryArchive addComputePipelineFunctionsWithDescriptor: plDesc error: &err];
			if (added) {
				_binaryArchiveGate->addGeneration.fetch_add(1, std::memory_order_release);
			}
		}
		if (added) {
			plDesc.binaryArchives = @[ _mtlBinaryArchive ];
			_mtlBinaryArchiveHasContent = true;
			_mtlBinaryArchiveChanged = true;		// re-arms one serialization; see writeData(ostream&, bool)
			markDirty();
		} else {
			mvkCaptureArchiveWarning(outWarning, "Could not add compute pipeline to pipeline cache MTLBinaryArchive", err);
		}
	}
}

void MVKPipelineCache::applyMTLBinaryArchiveImpl(MTLRenderPipelineDescriptor* plDesc, std::string& outWarning) {
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		NSError* err = nil;
		bool added = false;
		{
			std::unique_lock<std::shared_mutex> ioLk(_binaryArchiveGate->ioLock);
			added = [_mtlBinaryArchive addRenderPipelineFunctionsWithDescriptor: plDesc error: &err];
			if (added) {
				_binaryArchiveGate->addGeneration.fetch_add(1, std::memory_order_release);
			}
		}
		if (added) {
			plDesc.binaryArchives = @[ _mtlBinaryArchive ];
			_mtlBinaryArchiveHasContent = true;
			_mtlBinaryArchiveChanged = true;		// re-arms one serialization; see writeData(ostream&, bool)
			markDirty();
		} else {
			mvkCaptureArchiveWarning(outWarning, "Could not add render pipeline to pipeline cache MTLBinaryArchive", err);
		}
	}
}

void MVKPipelineCache::applyMTLBinaryArchiveImpl(MTLMeshRenderPipelineDescriptor* plDesc, std::string& outWarning) {
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		NSError* err = nil;
		bool added = false;
		{
			std::unique_lock<std::shared_mutex> ioLk(_binaryArchiveGate->ioLock);
			added = [_mtlBinaryArchive addMeshRenderPipelineFunctionsWithDescriptor: plDesc error: &err];
			if (added) {
				_binaryArchiveGate->addGeneration.fetch_add(1, std::memory_order_release);
			}
		}
		if (added) {
			plDesc.binaryArchives = @[ _mtlBinaryArchive ];
			_mtlBinaryArchiveHasContent = true;
			_mtlBinaryArchiveChanged = true;		// re-arms one serialization; see writeData(ostream&, bool)
			markDirty();
		} else {
			mvkCaptureArchiveWarning(outWarning, "Could not add mesh render pipeline to pipeline cache MTLBinaryArchive", err);
		}
	}
}

VkResult MVKPipelineCache::mergePipelineCaches(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches) {
	if (!_isMergeInternallySynchronized) {
		return mergePipelineCachesImpl(srcCacheCount, pSrcCaches);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		return mergePipelineCachesImpl(srcCacheCount, pSrcCaches);
	}
}

VkResult MVKPipelineCache::mergePipelineCachesImpl(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches) {
	for (uint32_t srcIdx = 0; srcIdx < srcCacheCount; srcIdx++) {
		MVKPipelineCache* srcPLC = (MVKPipelineCache*)pSrcCaches[srcIdx];
		for (auto& srcPair : srcPLC->_shaderCache) {
			getShaderLibraryCache(srcPair.first)->merge(srcPair.second);
		}
	}
	markDirty();

	return VK_SUCCESS;
}


#pragma mark Cereal archive definitions

namespace SPIRV_CROSS_NAMESPACE {

	template<class Archive>
	void serialize(Archive & archive, CompilerMSL::Options& opt) {
		archive(opt.platform,
				opt.msl_version,
				opt.texel_buffer_texture_width,
				opt.r32ui_linear_texture_alignment,
				opt.r32ui_alignment_constant_id,
				opt.swizzle_buffer_index,
				opt.indirect_params_buffer_index,
				opt.shader_output_buffer_index,
				opt.shader_patch_output_buffer_index,
				opt.shader_tess_factor_buffer_index,
				opt.buffer_size_buffer_index,
				opt.view_mask_buffer_index,
				opt.dynamic_offsets_buffer_index,
				opt.shader_input_buffer_index,
				opt.shader_index_buffer_index,
				opt.shader_patch_input_buffer_index,
				opt.draw_id_buffer_index,
				opt.reversed_depth_viewport_buffer_index,
				opt.shader_input_wg_index,
				opt.device_index,
				opt.enable_frag_output_mask,
				opt.additional_fixed_sample_mask,
				opt.enable_point_size_builtin,
				opt.enable_point_size_default,
				opt.default_point_size,
				opt.enable_frag_depth_builtin,
				opt.enable_frag_stencil_ref_builtin,
				opt.disable_rasterization,
				opt.capture_output_to_buffer,
				opt.swizzle_texture_samples,
				opt.tess_domain_origin_lower_left,
				opt.multiview,
				opt.multiview_layered_rendering,
				opt.view_index_from_device_index,
				opt.dispatch_base,
				opt.texture_1D_as_2D,
				opt.emulate_reversed_depth_viewport,
				opt.argument_buffers,
				opt.argument_buffers_tier,
				opt.runtime_array_rich_descriptor,
				opt.enable_base_index_zero,
				opt.pad_fragment_output_components,
				opt.ios_support_base_vertex_instance,
				opt.use_framebuffer_fetch_subpasses,
				opt.invariant_float_math,
				opt.emulate_cube_array,
				opt.enable_decoration_binding,
				opt.texture_buffer_native,
				opt.force_active_argument_buffer_resources,
				opt.pad_argument_buffer_resources,
				opt.force_native_arrays,
				opt.enable_clip_distance_user_varying,
				opt.multi_patch_workgroup,
				opt.raw_buffer_tese_input,
				opt.vertex_for_tessellation,
				opt.arrayed_subpass_input,
				opt.ios_use_simdgroup_functions,
				opt.emulate_subgroups,
				opt.fixed_subgroup_size,
				opt.vertex_index_type,
				opt.force_sample_rate_shading,
				opt.manual_helper_invocation_updates,
				opt.check_discarded_frag_stores,
				opt.sample_dref_lod_array_as_grad,
				opt.readwrite_texture_fences,
				// keyed, and it MUST be. The memory-model fences change the emitted MSL of every
				// module with an ordered atomic or a texel availability/visibility operand, and their only
				// entry made under the knob must never be served to a run without it.
				opt.memory_model_fences,
				opt.replace_recursive_inputs,
				opt.agx_manual_cube_grad_fixup,
				// keyed — the same vertex module converts with and without
				// the vertex-input guard, and the guard's buffer index and table size are baked
				// into the MSL, so all three belong in the cache key.
				opt.safe_subgroup_reduce,
				opt.subgroup_op_barrier,
				opt.demote_fp64_to_fp32,
				opt.force_fragment_with_side_effects_execution,
				opt.input_attachment_is_ds_attachment,
				opt.auto_disable_rasterization,
				opt.use_fast_math_pragmas,
				// keyed, and it MUST be. The null-record guard changes the emitted MSL,
				// and its only "off" state is a test knob that reproduces a GPU hang — a
				// cache entry made under the knob must never be served to a run without it.
				// keyed, and it MUST be. The caller-ray-state policy changes the emitted
				// MSL of every trace helper, and two of its three values are test knobs — one
				// that reproduces the emission for an A/B and one that is a recursion
				// defect on purpose. A cache entry made under either must never be served to a
				// run without it.
				// Keyed, and it must be, for the same reason as the payload
				// capacity above — it changes the `ray_data spvTravPayload` layout every stage
				// module of the pipeline is compiled against, and two pipelines with different
				// way to move it.
				// Transform feedback. These must be keyed: the same vertex module can be converted both
				// with and without xfb capture (an xfb pipeline vs. a tessellation pipeline's vertex
				// stage) at otherwise identical options, and would otherwise collide in the shader
				// cache. mvkValidateCerealArchiveSize() also requires every member to be archived —
				// an unarchived one has to be absorbed into a struct's "padding" count, which then
				// silently drifts from the real padding.
				opt.capture_xfb_outputs,
				opt.xfb_buffer_index_base,
				opt.xfb_params_buffer_index,
				// Cull-to-clip lowering: module-derived (the cull->clip pass reports them), but archived
				// so the cache key is exact and the archive-size validator stays satisfied.
				opt.cull_clip_saturate_first,
				opt.cull_clip_saturate_end,
				// Mesh shader slab dispatch: keyed — the same mesh module converts with the slab
				// machinery in a mesh-only pipeline and without it under a task stage.
				opt.mesh_slab_dispatch,
				opt.enable_per_vertex_inputs,
				opt.subgroup_ballot_32bit,
				opt.agx_sanitize_infinite_position_w,
				opt.force_position_invariant);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLShaderInterfaceVariable& si) {
		archive(si.location,
				si.component,
				si.format,
				si.builtin,
				si.vecsize,
				si.rate,
				si.composite_byte_size,
				si.composite_byte_align);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLResourceBinding& rb) {
		archive(rb.stage,
				rb.basetype,
				rb.desc_set,
				rb.binding,
				rb.count,
				rb.msl_buffer,
				rb.msl_texture,
				rb.msl_sampler);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLConstexprSampler& cs) {
		archive(cs.coord,
				cs.min_filter,
				cs.mag_filter,
				cs.mip_filter,
				cs.s_address,
				cs.t_address,
				cs.r_address,
				cs.compare_func,
				cs.border_color,
				cs.lod_clamp_min,
				cs.lod_clamp_max,
				cs.max_anisotropy,
				cs.planes,
				cs.resolution,
				cs.chroma_filter,
				cs.x_chroma_offset,
				cs.y_chroma_offset,
				cs.swizzle,
				cs.ycbcr_model,
				cs.ycbcr_range,
				cs.bpc,
				cs.compare_enable,
				cs.lod_clamp_enable,
				cs.anisotropy_enable,
				cs.ycbcr_conversion_enable);
	}

}

namespace mvk {

	template<class Archive>
	void serialize(Archive & archive, SPIRVWorkgroupSizeDimension& wsd) {
		archive(wsd.size,
				wsd.specializationID,
				wsd.isSpecialized);
	}

	template<class Archive>
	void serialize(Archive & archive, SPIRVEntryPoint& ep) {
		archive(ep.mtlFunctionName,
				ep.workgroupSize.width,
				ep.workgroupSize.height,
				ep.workgroupSize.depth,
				ep.fpFastMathFlags);
	}

	template<class Archive>
	void serialize(Archive & archive, SPIRVToMSLConversionOptions& opt) {
		archive(opt.mslOptions,
				opt.entryPointName,
				opt.entryPointStage,
				opt.tessPatchKind,
				opt.numTessControlPoints,
				opt.shouldFlipVertexY,
				opt.shouldFixupClipSpace,
				opt.gsMeshInputBufferIndex,
				opt.gsMeshPrimCountBufferIndex,
				opt.gsXfbParamsBufferIndex,
				opt.gsXfbBufferIndexBase,
				opt.gsXfbCountsBufferIndex,
				opt.gsRasterizationStream,
				opt.gsProvokingVertexMode);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLShaderInterfaceVariable& si) {
		archive(si.shaderVar,
				si.binding,
				si.prevStageBaseType,
				si.outIsUsedByShader);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLResourceBinding& rb) {
		archive(rb.resourceBinding,
				rb.constExprSampler,
				rb.requiresConstExprSampler,
				rb.outIsUsedByShader);
	}

	template<class Archive>
	void serialize(Archive & archive, DescriptorBinding& db) {
		archive(db.stage,
				db.descriptorSet,
				db.binding,
				db.index);
	}


	template<class Archive>
	void serialize(Archive & archive, MSLFallbackUsedBinding& fb) {
		archive(fb.stage,
				fb.descriptorSet,
				fb.binding);
	}

	template<class Archive>
	void serialize(Archive & archive, MVKGSRecordNode& rn) {
		archive(rn.location,
				rn.byteOffset,
				rn.byteSize,
				rn.arrayCount,
				rn.firstChild,
				rn.byteAlign,
				rn.component,
				rn.vecWidth,
				rn.columns,
				rn.kind,
				rn.scalar,
				rn.componentMask,
				rn.isRoot);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLSubpassInputColorEntry& entry) {
		archive(entry.inputIndex,
				entry.metalColorIndex);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLFramebufferFetchSlotMap& fm) {
		archive(fm.fragOutputColorSlots,
				fm.subpassInputCount,
				fm.subpassInputs);
	}

	template<class Archive>
	void serialize(Archive & archive, SPIRVToMSLConversionConfiguration& cfg) {
		archive(cfg.options,
				cfg.shaderInputs,
				cfg.shaderOutputs,
				cfg.resourceBindings,
				cfg.discreteDescriptorSets,
				cfg.dynamicBufferDescriptors,
				cfg.gsMaskedVertexOutputLocComps,
				cfg.gsMaskVertexOutputBuiltins,
				cfg.prevStageOutputsComplete,
				cfg.gsKeptVertexOutputBuiltins,
				cfg.gsSuppressCullToClipLowering,
				cfg.fixedSpecConstants,
				cfg.outFallbackUsedBindings,
				cfg.fbFetchSlotMap);
	}


	template<class Archive>
	void serialize(Archive & archive, SPIRVToMSLConversionResultInfo& scr) {
		archive(scr.entryPoint,
				scr.specializationMacros,
				scr.isRasterizationDisabled,
				scr.isPositionInvariant,
				scr.needsSwizzleBuffer,
				scr.needsOutputBuffer,
				scr.needsPatchOutputBuffer,
				scr.needsBufferSizeBuffer,
				scr.needsDynamicOffsetBuffer,
				scr.needsInputThreadgroupMem,
				scr.needsDispatchBaseBuffer,
				scr.needsViewRangeBuffer,
				scr.needsDrawId,
				scr.usesPhysicalStorageBufferAddressesCapability,
				scr.emitsMeshSlabDispatch,
				scr.needsMeshSlabSpecConstant,
				scr.hasDemotedFramebufferFetchInput,
				scr.gsMeshThreadsPerThreadgroup,
				scr.gsInputVertsPerPrim,
				scr.gsInputRecordStride,
				scr.gsRecordNodes,
				scr.gsInputBuiltins,
				scr.gsInputClipDistances,
				scr.gsInputCullDistances,
				scr.gsHasXfb,
				scr.gsXfbDynamic,
				scr.gsInputIsAdjacency,
				scr.gsInvocations,
				scr.gsXfbStrides,
				scr.gsXfbVertsPerOutPrim,
				scr.gsXfbRecordsPerInputPrim,
				scr.gsXfbBufferStream,
				scr.gsXfbStreamRecordsPerInputPrim,
				scr.taskPayloadSize,
				scr.meshSlabSpecConstantID);
	}

	template<class Archive>
	void serialize(Archive & archive, MSLSpecializationMacroInfo& info) {
		archive(info.name,
				info.isFloat,
				info.isSigned);
	}

}

template<class Archive>
void serialize(Archive & archive, MVKShaderModuleKey& k) {
	archive(k.codeSize,
			k.codeHash);
}

template<class Archive, class C>
void serialize(Archive & archive, MVKCompressor<C>& comp) {
	archive(comp._compressed,
			comp._uncompressedSize,
			comp._algorithm);
}


#pragma mark Construction

MVKPipelineCache::MVKPipelineCache(MVKDevice* device, const VkPipelineCacheCreateInfo* pCreateInfo) :
	MVKVulkanAPIDeviceObject(device),
	_isExternallySynchronized(getEnabledPipelineCreationCacheControlFeatures().pipelineCreationCacheControl &&
							  mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT)),
	_isMergeInternallySynchronized(getEnabledPipelineCreationCacheControlFeatures().pipelineCreationCacheControl &&
								   mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_PIPELINE_CACHE_CREATE_INTERNALLY_SYNCHRONIZED_MERGE_BIT_KHR)) {

	readData(pCreateInfo);
}

MVKPipelineCache::~MVKPipelineCache() {
	for (auto& pair : _shaderCache) { pair.second->destroy(); }
	_shaderCache.clear();
}


#pragma mark -
#pragma mark MVKRenderPipelineCompiler

id<MTLRenderPipelineState> MVKRenderPipelineCompiler::newMTLRenderPipelineState(MTLRenderPipelineDescriptor* mtlRPLDesc,
																					   MVKDeferredCompileDiagnostics* pDeferredDiag) {
	// compile runs entirely under _completionLock, so its Y observation record is
	// captured here and written after the scope ends.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLRenderPipelineDescriptor* descCopy = [mtlRPLDesc copy];
	std::string compObs;
	id<MTLRenderPipelineState> rps = nil;
	{
		unique_lock<mutex> lock(_completionLock);

		compile(lock, compObs, ^{
			@synchronized (mtlDev) {
				[mtlDev newRenderPipelineStateWithDescriptor: descCopy
										   completionHandler: ^(id<MTLRenderPipelineState> ps, NSError* error) {
											   bool isLate = compileComplete(ps, error);
											   if (isLate) { destroy(); }
										   }];
			}
		}, pDeferredDiag);

		rps = [_mtlRenderPipelineState retain];
	}
	[descCopy release];
	if (pDeferredDiag) {
		if (!compObs.empty()) { pDeferredDiag->compileObs.push_back(std::move(compObs)); }
	} else {
		mvkEmitMetalCompileObs(compObs);		// outside the lock scope
	}
	return rps;
}

static void mvkAppendBoundedObsLine(std::string& dst, const char* line, int snprintfRet, size_t lineCap) {
	if (snprintfRet <= 0) { return; }
	// Reserve the newline: snprintf truncates WITHOUT it, so an over-long record would
	// concatenate with the next one and corrupt both.
	dst.append(line, (size_t)std::min(snprintfRet, (int)lineCap - 1));
	if (dst.empty() || dst.back() != '\n') { dst += '\n'; }
}

// must only be called outside any lock scope.
static void mvkWriteProbeObsLine(const char* path, const std::string& obs) {
	if (!path || obs.empty()) { return; }
	if (FILE* f = fopen(path, "a")) {
		fwrite(obs.data(), 1, obs.size(), f);
		fclose(f);
	}
}

id<MTLRenderPipelineState> MVKRenderPipelineCompiler::newMTLRenderPipelineState(MTLMeshRenderPipelineDescriptor* mtlRPLDesc,
																					   MVKDeferredCompileDiagnostics* pDeferredDiag) {
	// as above — Y and occupancy records captured under the lock, written after it.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLMeshRenderPipelineDescriptor* descCopy = [mtlRPLDesc copy];
	std::string compObs;
	std::string occObs;
	id<MTLRenderPipelineState> rps = nil;
	{	// the lock scope
	unique_lock<mutex> lock(_completionLock);

	compile(lock, compObs, ^{
		@synchronized (mtlDev) {
			[mtlDev newRenderPipelineStateWithMeshDescriptor: descCopy
													 options: MTLPipelineOptionNone
										   completionHandler: ^(id<MTLRenderPipelineState> ps, MTLRenderPipelineReflection*, NSError* error) {
											   bool isLate = compileComplete(ps, error);
											   if (isLate) { destroy(); }
										   }];
		}
	}, pDeferredDiag);

	if (mvkOccupancyObsFile()) {
		id<MTLRenderPipelineState> ps = _mtlRenderPipelineState;
		NSUInteger objTEW = 0, meshTEW = 0, objCap = 0, meshCap = 0;
		if (ps) {
			if (@available(macOS 13.0, iOS 16.0, *)) {
				objTEW = descCopy.objectFunction ? ps.objectThreadExecutionWidth : 0;
				meshTEW = ps.meshThreadExecutionWidth;
				objCap = descCopy.objectFunction ? ps.maxTotalThreadsPerObjectThreadgroup : 0;
				meshCap = ps.maxTotalThreadsPerMeshThreadgroup;
			}
		}
		char line[512];
		int n = snprintf(line, sizeof(line),
						 "mesh payload=%lu obj_tg=%lu mesh_tg=%lu obj_mult=%d mesh_mult=%d obj_tew=%lu mesh_tew=%lu obj_cap=%lu mesh_cap=%lu\n",
						 (unsigned long)descCopy.payloadMemoryLength,
						 (unsigned long)descCopy.maxTotalThreadsPerObjectThreadgroup,
						 (unsigned long)descCopy.maxTotalThreadsPerMeshThreadgroup,
						 descCopy.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
						 descCopy.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
						 (unsigned long)objTEW,
						 (unsigned long)meshTEW,
						 (unsigned long)objCap,
						 (unsigned long)meshCap);
		mvkAppendBoundedObsLine(occObs, line, n, sizeof(line));
	}

	rps = [_mtlRenderPipelineState retain];
	}	// _completionLock released here
	[descCopy release];
	if (pDeferredDiag) {
		if (!compObs.empty()) { pDeferredDiag->compileObs.push_back(std::move(compObs)); }
		if (!occObs.empty()) { pDeferredDiag->fileObs.emplace_back(mvkOccupancyObsFile(), std::move(occObs)); }
	} else {
		mvkEmitMetalCompileObs(compObs);
		mvkWriteProbeObsLine(mvkOccupancyObsFile(), occObs);
	}
	return rps;
}

id<MTLRenderPipelineState> MVKRenderPipelineCompiler::awaitMTLRenderPipelineState(MVKDeferredCompileDiagnostics& deferredDiag,
																				  bool* pOutBinaryArchiveHit) {
	if (pOutBinaryArchiveHit) { *pOutBinaryArchiveHit = false; }
	std::string compObs;
	std::string occObs;
	id<MTLRenderPipelineState> rps = nil;
	{
		unique_lock<mutex> lock(_completionLock);

		awaitCompile(lock, compObs, deferredDiag);

		// Only read worker-written state when _isCompileDone == true (formal happens-before edge
		// via compileComplete -> _completionLock). On timeout (!_isCompileDone) the worker may
		// still be executing on getMVKCompileInitQueue().
		if (_isCompileDone) {
			if (pOutBinaryArchiveHit) { *pOutBinaryArchiveHit = _asyncBinaryArchiveHit; }
			if (!_asyncSuppressOccupancyObs && mvkOccupancyObsFile() && _asyncMeshDescCopy) {
				id<MTLRenderPipelineState> ps = _mtlRenderPipelineState;
				NSUInteger objTEW = 0, meshTEW = 0, objCap = 0, meshCap = 0;
				if (ps) {
					if (@available(macOS 13.0, iOS 16.0, *)) {
						objTEW = _asyncMeshDescCopy.objectFunction ? ps.objectThreadExecutionWidth : 0;
						meshTEW = ps.meshThreadExecutionWidth;
						objCap = _asyncMeshDescCopy.objectFunction ? ps.maxTotalThreadsPerObjectThreadgroup : 0;
						meshCap = ps.maxTotalThreadsPerMeshThreadgroup;
					}
				}
				char line[512];
				int n = snprintf(line, sizeof(line),
								 "mesh payload=%lu obj_tg=%lu mesh_tg=%lu obj_mult=%d mesh_mult=%d obj_tew=%lu mesh_tew=%lu obj_cap=%lu mesh_cap=%lu\n",
								 (unsigned long)_asyncMeshDescCopy.payloadMemoryLength,
								 (unsigned long)_asyncMeshDescCopy.maxTotalThreadsPerObjectThreadgroup,
								 (unsigned long)_asyncMeshDescCopy.maxTotalThreadsPerMeshThreadgroup,
								 _asyncMeshDescCopy.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
								 _asyncMeshDescCopy.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
								 (unsigned long)objTEW,
								 (unsigned long)meshTEW,
								 (unsigned long)objCap,
								 (unsigned long)meshCap);
				mvkAppendBoundedObsLine(occObs, line, n, sizeof(line));
			}
		}

		rps = [_mtlRenderPipelineState retain];
	}
	if (!compObs.empty()) { deferredDiag.compileObs.push_back(std::move(compObs)); }
	if (!occObs.empty()) { deferredDiag.fileObs.emplace_back(mvkOccupancyObsFile(), std::move(occObs)); }
	return rps;
}

bool MVKRenderPipelineCompiler::compileComplete(id<MTLRenderPipelineState> mtlRenderPipelineState, NSError* compileError) {
	lock_guard<mutex> lock(_completionLock);

	_mtlRenderPipelineState = [mtlRenderPipelineState retain];		// retained
	return endCompile(compileError);
}

#pragma mark Construction

MVKRenderPipelineCompiler::~MVKRenderPipelineCompiler() {
	if (_mtlRenderPipelineState || _asyncRenderDescCopy) {
		@synchronized (_mtlDevice) {
			[_mtlRenderPipelineState release];
			[_asyncRenderDescCopy release];
		}
	}
	[_asyncMeshDescCopy release];
	[_asyncBinArch release];
	_asyncBinArchGate.reset();	// MUST run after [_asyncBinArch release] so tempURL outlives archive
}


#pragma mark -
#pragma mark MVKComputePipelineCompiler

id<MTLComputePipelineState> MVKComputePipelineCompiler::newMTLComputePipelineState(MTLComputePipelineDescriptor* plDesc,
																						 MVKDeferredCompileDiagnostics* pDeferredDiag) {
	// compile runs entirely under _completionLock, and so did the width-probe / occupancy
	// records below — an fopen()/fwrite()/fclose() on the same lock the Metal compile-completion
	// handler takes. All records are now FORMATTED under the lock and WRITTEN after it.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLComputePipelineDescriptor* descCopy = [plDesc copy];
	std::string compObs;
	std::string widthObs;
	std::string occObs;
	id<MTLComputePipelineState> cps = nil;
	{
		unique_lock<mutex> lock(_completionLock);

		compile(lock, compObs, ^{
			@synchronized (mtlDev) {
				[mtlDev newComputePipelineStateWithDescriptor: descCopy
													  options: MTLPipelineOptionNone
											completionHandler: ^(id<MTLComputePipelineState> ps, MTLComputePipelineReflection*, NSError* error) {
												bool isLate = compileComplete(ps, error);
												if (isLate) { destroy(); }
											}];
			}
		}, pDeferredDiag);

		if (mvkWidthProbeFile()) {
			id<MTLComputePipelineState> ps = _mtlComputePipelineState;	// still under _completionLock
			char line[512];
			int n = snprintf(line, sizeof(line), "tew=%lu tg=%lu cap=%lu fn=%s label=%s\n",
							 ps ? (unsigned long)ps.threadExecutionWidth : 0ul,
							 (unsigned long)descCopy.maxTotalThreadsPerThreadgroup,
							 ps ? (unsigned long)ps.maxTotalThreadsPerThreadgroup : 0ul,
							 descCopy.computeFunction.name.UTF8String ?: "?",
							 descCopy.label.UTF8String ?: "-");
			mvkAppendBoundedObsLine(widthObs, line, n, sizeof(line));
		}

		if (mvkOccupancyObsFile()) {
			id<MTLComputePipelineState> ps = _mtlComputePipelineState;	// still under _completionLock
			char line[512];
			int n = snprintf(line, sizeof(line), "compute tg=%lu cap=%lu tew=%lu stack=%lu tgmult=%d fn=%s\n",
							 (unsigned long)descCopy.maxTotalThreadsPerThreadgroup,
							 ps ? (unsigned long)ps.maxTotalThreadsPerThreadgroup : 0ul,
							 ps ? (unsigned long)ps.threadExecutionWidth : 0ul,
							 (unsigned long)descCopy.maxCallStackDepth,
							 descCopy.threadGroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
							 descCopy.computeFunction.name.UTF8String ?: "?");
			mvkAppendBoundedObsLine(occObs, line, n, sizeof(line));
		}

		cps = [_mtlComputePipelineState retain];
	}
	[descCopy release];
	if (pDeferredDiag) {
		if (!compObs.empty()) { pDeferredDiag->compileObs.push_back(std::move(compObs)); }
		if (!widthObs.empty()) { pDeferredDiag->fileObs.emplace_back(mvkWidthProbeFile(), std::move(widthObs)); }
		if (!occObs.empty()) { pDeferredDiag->fileObs.emplace_back(mvkOccupancyObsFile(), std::move(occObs)); }
	} else {
		mvkEmitMetalCompileObs(compObs);		// outside the lock scope
		mvkWriteProbeObsLine(mvkWidthProbeFile(), widthObs);
		mvkWriteProbeObsLine(mvkOccupancyObsFile(), occObs);
	}
	return cps;
}

void MVKComputePipelineCompiler::beginAsyncMTLComputePipelineState(MTLComputePipelineDescriptor* plDesc,
																   const MVKBinaryArchiveSnapshot* pBinArchSnap) {
	_asyncComputeDescCopy = [plDesc copy];		// retained until ~MVKComputePipelineCompiler()
	_asyncBinaryArchiveHit = false;

	if (pBinArchSnap && pBinArchSnap->archive && pBinArchSnap->gate) {
		_asyncBinArch = [pBinArchSnap->archive retain];
		_asyncBinArchGate = pBinArchSnap->gate;
	}

	id<MTLDevice> blockDev = [_mtlDevice retain];
	MTLComputePipelineDescriptor* blockDesc = [_asyncComputeDescCopy retain];
	std::shared_ptr<MVKBinaryArchiveSnapshot> blockSnap;
	if (_asyncBinArch && _asyncBinArchGate) {
		blockSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
		blockSnap->archive = [_asyncBinArch retain];
		blockSnap->gate = _asyncBinArchGate;
		blockSnap->hasContent = pBinArchSnap->hasContent;
	}

	beginAsyncCompile(^{
		@autoreleasepool {
			if (blockSnap && *blockSnap &&
				blockSnap->gate->wasRehydrated.load(std::memory_order_acquire)) {
				id<MTLComputePipelineState> hitPS = nil;
				{
					std::shared_lock<std::shared_mutex> ioLk(blockSnap->gate->ioLock);
					blockDesc.binaryArchives = @[ blockSnap->archive ];
					NSError* hitErr = nil;
					hitPS = [blockDev newComputePipelineStateWithDescriptor: blockDesc
																	options: MTLPipelineOptionFailOnBinaryArchiveMiss
																 reflection: nil
																	  error: &hitErr];
					blockDesc.binaryArchives = nil;
				}
				if (hitPS) {
					_asyncBinaryArchiveHit = true;
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
					}
					if (isLate) { destroy(); }
					[blockDesc release];
					[blockDev release];
					return;
				}
			}
			@synchronized (blockDev) {
				[blockDev newComputePipelineStateWithDescriptor: blockDesc
														options: MTLPipelineOptionNone
											  completionHandler: ^(id<MTLComputePipelineState> ps, MTLComputePipelineReflection*, NSError* error) {
												  bool isLate = compileComplete(ps, error);
												  if (isLate) { destroy(); }
											  }];
			}
			[blockDesc release];
			[blockDev release];
		}
	});
}

id<MTLComputePipelineState> MVKComputePipelineCompiler::awaitMTLComputePipelineState(MVKDeferredCompileDiagnostics& deferredDiag,
																					 bool* pOutBinaryArchiveHit) {
	if (pOutBinaryArchiveHit) { *pOutBinaryArchiveHit = false; }
	std::string compObs;
	std::string widthObs;
	std::string occObs;
	id<MTLComputePipelineState> cps = nil;
	{
		unique_lock<mutex> lock(_completionLock);

		awaitCompile(lock, compObs, deferredDiag);

		if (_isCompileDone) {
			if (pOutBinaryArchiveHit) { *pOutBinaryArchiveHit = _asyncBinaryArchiveHit; }
			if (mvkWidthProbeFile() && _asyncComputeDescCopy) {
				id<MTLComputePipelineState> ps = _mtlComputePipelineState;
				char line[512];
				int n = snprintf(line, sizeof(line), "tew=%lu tg=%lu cap=%lu fn=%s label=%s\n",
								 ps ? (unsigned long)ps.threadExecutionWidth : 0ul,
								 (unsigned long)_asyncComputeDescCopy.maxTotalThreadsPerThreadgroup,
								 ps ? (unsigned long)ps.maxTotalThreadsPerThreadgroup : 0ul,
								 _asyncComputeDescCopy.computeFunction.name.UTF8String ?: "?",
								 _asyncComputeDescCopy.label.UTF8String ?: "-");
				mvkAppendBoundedObsLine(widthObs, line, n, sizeof(line));
			}
			if (mvkOccupancyObsFile() && _asyncComputeDescCopy) {
				id<MTLComputePipelineState> ps = _mtlComputePipelineState;
				char line[512];
				int n = snprintf(line, sizeof(line), "compute tg=%lu cap=%lu tew=%lu stack=%lu tgmult=%d fn=%s\n",
								 (unsigned long)_asyncComputeDescCopy.maxTotalThreadsPerThreadgroup,
								 ps ? (unsigned long)ps.maxTotalThreadsPerThreadgroup : 0ul,
								 ps ? (unsigned long)ps.threadExecutionWidth : 0ul,
								 (unsigned long)_asyncComputeDescCopy.maxCallStackDepth,
								 _asyncComputeDescCopy.threadGroupSizeIsMultipleOfThreadExecutionWidth ? 1 : 0,
								 _asyncComputeDescCopy.computeFunction.name.UTF8String ?: "?");
				mvkAppendBoundedObsLine(occObs, line, n, sizeof(line));
			}
		}

		cps = [_mtlComputePipelineState retain];
	}
	if (!compObs.empty()) { deferredDiag.compileObs.push_back(std::move(compObs)); }
	if (!widthObs.empty()) { deferredDiag.fileObs.emplace_back(mvkWidthProbeFile(), std::move(widthObs)); }
	if (!occObs.empty()) { deferredDiag.fileObs.emplace_back(mvkOccupancyObsFile(), std::move(occObs)); }
	return cps;
}

bool MVKComputePipelineCompiler::compileComplete(id<MTLComputePipelineState> mtlComputePipelineState, NSError* compileError) {
	lock_guard<mutex> lock(_completionLock);

	_mtlComputePipelineState = [mtlComputePipelineState retain];		// retained
	return endCompile(compileError);
}

#pragma mark Construction

MVKComputePipelineCompiler::~MVKComputePipelineCompiler() {
	if (_mtlComputePipelineState) {
		@synchronized (_mtlDevice) {
			[_mtlComputePipelineState release];
		}
	}
	[_asyncComputeDescCopy release];
	[_asyncBinArch release];
	_asyncBinArchGate.reset();	// MUST run after [_asyncBinArch release] so tempURL outlives archive
}


#pragma mark -
#pragma mark Support functions

// Validate that the Cereal Archive covers the entire struct, to ensure consistency and accuracy.
// Ideally this should be a compile-time validation, but that doesn't appear to be possible, so we
// validate by serializing a struct and seeing if all the bytes of the struct have been serialized.
// Since sizeof() also includes gaps between the struct members, padByteCnt can be used to specify
// the amount of padding in the struct. This function works best for simple data structs. Care should
// be taken with structs that contain strings or collections, as streaming size depends on contents,
// and potentially an upgrade to the stdc++ library. Changes to basic struct sizes may affect the
// padding of aggregate structs that contain them.
// ⚠ Returns int64_t, NOT size_t. A negative result (padByteCnt overstated) wrapped to a huge
// unsigned value, and the caller's running total is only meaningful if under- and
// over-coverage keep their signs: with size_t, an overstated constant here silently CANCELS a
// genuine omission of the same size in another struct, which is the one thing this whole
// function exists to prevent.
template<class C>
static int64_t mvkValidateCerealArchiveSize(size_t padByteCnt = 0) {
	int64_t missingBytes = 0;
#if MVK_USE_CEREAL
	mvk::countbuf cb;
	ostream outStream(&cb);
	cereal::BinaryOutputArchive writer(outStream);
	C obj = C();
	writer(obj);
	missingBytes = int64_t(sizeof(C)) - int64_t(cb.buffSize + padByteCnt);
	if (missingBytes) {
		printf("[MVK-BUILD-ERROR] Cereal serialization Archive for %s is not completely defined."
			   " %s by %lld bytes. Struct size is %zu (including an expected %zu bytes of padding)"
			   " and Cereal Archive size is %zu. %s\n",
			   mvk::getTypeName(&obj).c_str(), missingBytes > 0 ? "Missing" : "Over-padded",
			   missingBytes > 0 ? missingBytes : -missingBytes, sizeof(C), padByteCnt, cb.buffSize,
			   missingBytes > 0 ? "The Cereal Archive definition may be missing members."
								: "The expected padding above is too large by that many bytes"
								  " — correct it to sizeof minus the Archive size.");
	}
#endif
	return missingBytes;
}

// ⚠ DIRECTION RULE, because getting it backwards is what broke this. Each constant below is
// `sizeof(struct) - archiveSize`, i.e. the struct's REAL internal padding. Adding a member
// makes the archive BIGGER, so the constant must go DOWN by the member's serialized size —
// and down again in every aggregate that contains the struct. an earlier change added one bool to
// CompilerMSL::Options and moved its constant 15 -> 16 instead of 15 -> 14, and left the two
// containing aggregates untouched, so all three read over-padded (-2, -1, -1).
//
// Why that is worth more than the log noise it produced: this check exists to catch a member
// added to a struct but NOT to its Archive, which would key the shader/pipeline cache on
// incomplete data and rehydrate the wrong MSL. An overstated constant makes an omission of
// exactly that size compute to zero — so the check was blind to a 1-2 byte omission, which
// is the overwhelmingly likely shape, since nearly every new option is a bool.
void mvkValidateCeralArchiveDefinitions() {
	[[maybe_unused]] int64_t missingBytes = 0;
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::CompilerMSL::Options>(9);		// sizeof 184, archive 175, pad 9
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLShaderInterfaceVariable>();
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLResourceBinding>();
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLConstexprSampler>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVWorkgroupSizeDimension>(3);		// sizeof 12, archive 9, pad 3
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVEntryPoint>(20);		// sizeof 64, archive 44, pad 20 (contains string)
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionOptions>(34);		// sizeof 256, archive 222, pad 34 (contains strings)
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLShaderInterfaceVariable>(3);		// sizeof 44, archive 41, pad 3
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLResourceBinding>(2);		// sizeof 136, archive 134, pad 2
	missingBytes += mvkValidateCerealArchiveSize<mvk::DescriptorBinding>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLFallbackUsedBinding>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLSubpassInputColorEntry>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLFramebufferFetchSlotMap>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MVKGSRecordNode>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionConfiguration>(178);		// sizeof 496, archive 318, pad 178 (contains collections)
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionResultInfo>(57);		// sizeof 224, archive 167, pad 57 (contains collections)
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLSpecializationMacroInfo>(22);		// sizeof 32, archive 10, pad 22 (contains string)
	missingBytes += mvkValidateCerealArchiveSize<MVKShaderModuleKey>();
	missingBytes += mvkValidateCerealArchiveSize<MVKCompressor<std::string>>(20);				// Contains collection
	assert(missingBytes == 0 && "Cereal Archive definitions incomplete. See previous logged errors.");
}
