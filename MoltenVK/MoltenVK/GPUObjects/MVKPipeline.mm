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
#include "MVKPersistentBinaryArchiveCache.h"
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
#include <algorithm>
#include <atomic>
#include <functional>
#include <sstream>
#include <unistd.h>
#include <vector>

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
bool mvkGetSafeSubgroupReduce() {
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
bool mvkGetSubgroupOpBarrier() {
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

#pragma mark - Mesh/task & ICB test knobs (centralized in MVKTestKnobs.h)

// Diagnostic toggle: disable device-side branchless robust-zero SSBO fast path.
static bool mvkRobustTestNoDeviceZero() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_ROBUST_TEST_NO_DEVICE_ZERO"));
#else
	return false;
#endif
}

// Fault-injection hook: disable 32-bit Apple-GPU subgroup ballot narrowing.
static bool mvkSubgroupTestNoBallot32() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SUBGROUP_TEST_NO_BALLOT32"));
#else
	return false;
#endif
}

// Fault-injection hook: simulate minSubgroupSize != maxSubgroupSize (Intel SIMD8..32) on Apple Silicon
// so regression proves fixed_subgroup_size falls back to 0 ([[threads_per_simdgroup]]) across
// Compute, Fragment, and Tessellation Control unless hasReqSubgroupSize overrides it.
static bool mvkSubgroupTestVaryingDeviceWidth() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SUBGROUP_TEST_VARYING_DEVICE_WIDTH"));
#else
	return false;
#endif
}

// Fault-injection hook: disable the minSubgroupSize == maxSubgroupSize guard, restoring pre-fix
// fixed_subgroup_size = mtlFeats.maxSubgroupSize even when minSubgroupSize != maxSubgroupSize.
static bool mvkSubgroupTestNoVaryingGuard() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SUBGROUP_TEST_NO_VARYING_GUARD"));
#else
	return false;
#endif
}

static uint32_t mvkDefaultFixedSubgroupSize(const MVKPhysicalDeviceMetalFeatures& mtlFeats,
											VkPipelineShaderStageCreateFlags stageFlags) {
	if (mvkIsAnyFlagEnabled(stageFlags, VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT)) {
		return 0;
	}
	if (mvkSubgroupTestNoVaryingGuard()) {
		return mtlFeats.maxSubgroupSize;
	}
	uint32_t minSubgroupSize = mvkSubgroupTestVaryingDeviceWidth() ? 8u : mtlFeats.minSubgroupSize;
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
// mvkICBTestNoClearCfgResult) live centrally in MVKTestKnobs.h.

// Diagnostic toggle: disables the TASK->Vertex and MESH->Geometry fold applied to
// VkPushConstantRange::stageFlags. Kept separate from mvkVkShaderStageFlagsFromMVKShaderStage()
// because stageUsesPushConstants() checks single-bit stage flags.
static bool mvkPipelineTestNoMeshPushFold() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noPushFold = [] {
		const char* s = getenv("MVK_PIPELINE_TEST_NO_MESH_PUSH_FOLD");
		return mvkTestKnobOn(s);
	}();
	return noPushFold;
#else
	return false;
#endif
}

// Diagnostic toggle — disable pipeline-stage scoping in populateShaderConversionConfig
// and in-place RT stage rewrite in addRTStageResourceBindings(), restoring all-6-stage
// resourceBindings entries and duplicate GLCompute entries in RT.
static bool mvkPipelineTestNoStageConfigScope() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noStageScope = [] {
		const char* s = getenv("MVK_PIPELINE_TEST_NO_STAGE_CONFIG_SCOPE");
		return mvkTestKnobOn(s);
	}();
	return noStageScope;
#else
	return false;
#endif
}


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
		case MVKDescriptorGPULayout::BufferSized:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Void, immutableSampler));
			break;
		case MVKDescriptorGPULayout::AccelStruct:
			// Acceleration structures consume the buffer resource index (SPIRV-Cross assigns [[buffer(n)]] / argument buffer [[id(n)]] from msl_buffer).
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::AccelerationStructure, immutableSampler));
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
		case MVKDescriptorGPULayout::PlanarTex2SampSoA:
		case MVKDescriptorGPULayout::PlanarTex3SampSoA:
			shaderConfig.resourceBindings.push_back(makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::SampledImage, immutableSampler));
			break;

		case MVKDescriptorGPULayout::None:
			return;

		case MVKDescriptorGPULayout::InlineData: {
			mvk::MSLResourceBinding rb = makeResourceBinding(binding, stage, descriptorSetIndex, bindingIndex, count, SPIRType::Void, immutableSampler);
			rb.isInlineUniformBlock = true;
			shaderConfig.resourceBindings.push_back(rb);
			break;
		}
	}
}

void MVKPipelineLayout::populateShaderConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                       bool forRayTracing,
                                                       VkShaderStageFlags activeStages) const {
	if (mvkPipelineTestNoStageConfigScope()) {
		activeStages = VK_SHADER_STAGE_ALL;
	}
	shaderConfig.resourceBindings.clear();
	shaderConfig.discreteDescriptorSets.clear();
	shaderConfig.dynamicBufferDescriptors.clear();
	shaderConfig.samplerRecordDescriptors.clear();
	shaderConfig.sizedBufferDescriptorSetMask = 0;
	shaderConfig.elementMajorPlanarDescriptorSetMask = 0;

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
		MVKDescriptorSetLayout* layout = getEffectiveDescriptorSetLayout(dslIdx, forRayTracing);
		MVKShaderResourceBinding binding = _resourceIndexOffsets[dslIdx];
		uint32_t argBufResIdx = 0;
		bool argbuf = layout->argBufMode() != MVKArgumentBufferMode::Off;
		const bool isMetal3DB = argbuf && layout->isDescriptorBuffer() && layout->argBufMode() == MVKArgumentBufferMode::Metal3;
		if (isMetal3DB) {
			shaderConfig.sizedBufferDescriptorSetMask |= (1u << dslIdx);
			shaderConfig.elementMajorPlanarDescriptorSetMask |= (1u << dslIdx);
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
			if (isMetal3DB) {
				assert((desc.gpuOffset % 8u) == 0);
				dbBaseSlot = desc.gpuOffset / 8u;
			}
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

static void populateStageSamplerRecordDescriptors(const MVKPipelineLayout* layout,
												  const MVKPipelineLayoutSamplerInfo* layoutInfo,
												  bool forRayTracing,
												  SPIRVToMSLConversionConfiguration& shaderConfig,
												  spv::ExecutionModel spvStage,
												  VkShaderStageFlags vkStageMask,
												  uint8_t activeLoweringMask,
												  const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet,
												  const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet) {
	if (!layout || !layoutInfo || vkStageMask == 0 || activeLoweringMask == 0) { return; }
	const bool coupleAxes = mvkSamplerTestCoupleReductionAndBias();
	const size_t setCount = layout->getDescriptorSetCount();

	for (uint32_t dslIdx = 0; dslIdx < setCount; dslIdx++) {
		const MVKDescriptorSetLayout* dsl = layout->getEffectiveDescriptorSetLayout(dslIdx, forRayTracing);
		const auto* dslInfo = dsl ? dsl->samplerInfo() : nullptr;
		if (!dslInfo) { continue; }
		uint32_t setDynBase = layoutInfo->setDynamicRecordOffsets[dslIdx];
		for (const auto& sb : dslInfo->bindings) {
			if (!mvkIsAnyFlagEnabled(sb.stageFlags, vkStageMask)) { continue; }
			if (sb.isConstant) {
				if (!sb.constantRecord.isNonZero()) { continue; }
				SamplerRecordDescriptor sr;
				sr.stage = spvStage;
				sr.descriptorSet = dslIdx;
				sr.binding = sb.binding;
				sr.indexOrWord0 = sb.constantRecord.x;
				sr.word1 = sb.constantRecord.y;
				sr.isConstant = true;
				shaderConfig.samplerRecordDescriptors.push_back(sr);
			} else {
				if (dslIdx < kMVKMaxDescriptorSetCount && !coupleAxes) {
					bool keepBias = (activeLoweringMask & kMVKSamplerLowerLodBias) != 0;
					bool keepRed = (activeLoweringMask & kMVKSamplerLowerReduction) != 0;
					if (sb.isImmutableArray) {
						keepBias = keepBias && ((sb.immutableLoweringMask & kMVKSamplerLowerLodBias) != 0);
						keepRed = keepRed && ((sb.immutableLoweringMask & kMVKSamplerLowerReduction) != 0);
					} else {
						uint64_t bitMask = uint64_t(1) << std::min<uint32_t>(sb.dynamicOrdinal, 63u);
						if (keepBias && activeLodBiasMaskPerSet) {
							keepBias = ((*activeLodBiasMaskPerSet)[dslIdx] & bitMask) != 0;
						}
						if (keepRed && activeReductionMaskPerSet) {
							keepRed = ((*activeReductionMaskPerSet)[dslIdx] & bitMask) != 0;
						}
					}
					if (!keepBias && !keepRed) { continue; }
				}
				SamplerRecordDescriptor sr;
				sr.stage = spvStage;
				sr.descriptorSet = dslIdx;
				sr.binding = sb.binding;
				sr.indexOrWord0 = setDynBase + sb.localRecordOffset;
				sr.word1 = 0;
				sr.isConstant = false;
				shaderConfig.samplerRecordDescriptors.push_back(sr);
			}
		}
	}
}

void MVKPipelineLayout::populateSamplerRecordDescriptors(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                         MVKShaderStage stage,
                                                         uint8_t activeLoweringMask,
                                                         const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet,
                                                         const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet) const {
	populateStageSamplerRecordDescriptors(this, samplerInfo(), /*forRayTracing=*/false,
	                                      shaderConfig, spvExecModelForStage(stage),
	                                      mvkVkShaderStageFlagsFromMVKShaderStage(stage),
	                                      activeLoweringMask,
	                                      activeLodBiasMaskPerSet,
	                                      activeReductionMaskPerSet);
}

void MVKPipelineLayout::populateRTSamplerRecordDescriptors(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                           spv::ExecutionModel execModel,
                                                           uint8_t activeLoweringMask,
                                                           const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet,
                                                           const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet) const {
	VkShaderStageFlags vkStageMask = mvkVkStageFlagForRTExecModel(execModel);
	if (vkStageMask == 0) { return; }
	populateStageSamplerRecordDescriptors(this, samplerInfo(), /*forRayTracing=*/true,
	                                      shaderConfig, execModel, vkStageMask,
	                                      activeLoweringMask,
	                                      activeLodBiasMaskPerSet,
	                                      activeReductionMaskPerSet);
}

void MVKPipelineLayout::populateRTDynamicBufferDescriptors(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                           spv::ExecutionModel execModel) const {
	shaderConfig.dynamicBufferDescriptors.clear();
	if (getRTDynamicOffsetTotalCount() == 0) { return; }
	VkShaderStageFlags stageFilter = mvkVkStageFlagForRTExecModel(execModel);
	if (stageFilter == 0) { return; }
	for (uint32_t dslIdx = 0; dslIdx < _descriptorSetLayouts.size() && dslIdx < kMVKMaxDescriptorSetCount; dslIdx++) {
		MVKDescriptorSetLayout* layout = getEffectiveDescriptorSetLayout(dslIdx, /*forRayTracing=*/true);
		if (!layout) { continue; }
		if (layout->argBufMode() == MVKArgumentBufferMode::Off) { continue; }
		uint32_t rtDynIdx = getRTDynamicOffsetBase(dslIdx);
		for (const MVKDescriptorBinding& desc : layout->bindings()) {
			if (!desc.isDynamicBuffer() || !desc.descriptorCount) { continue; }
			if (!mvkIsAnyFlagEnabled(desc.stageFlags, kMVKShaderStageRayTracingMask)) { continue; }
			if (mvkIsAnyFlagEnabled(desc.stageFlags, stageFilter)) {
				mvk::DescriptorBinding db;
				db.stage = execModel;
				db.descriptorSet = dslIdx;
				db.binding = desc.binding;
				db.index = rtDynIdx;
				shaderConfig.dynamicBufferDescriptors.push_back(db);
			}
			rtDynIdx += desc.descriptorCount;
		}
	}
}

static bool mvkIsRayTracingExecModel(spv::ExecutionModel execModel) {
	switch (execModel) {
		case spv::ExecutionModelRayGenerationKHR:
		case spv::ExecutionModelAnyHitKHR:
		case spv::ExecutionModelClosestHitKHR:
		case spv::ExecutionModelMissKHR:
		case spv::ExecutionModelIntersectionKHR:
		case spv::ExecutionModelCallableKHR:
			return true;
		default:
			return false;
	}
}

static VkShaderStageFlags mvkVkStageMaskForExecModel(spv::ExecutionModel execModel) {
	switch (execModel) {
		case spv::ExecutionModelVertex:                 return VK_SHADER_STAGE_VERTEX_BIT;
		case spv::ExecutionModelTessellationControl:    return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
		case spv::ExecutionModelTessellationEvaluation: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
		case spv::ExecutionModelGeometry:               return VK_SHADER_STAGE_GEOMETRY_BIT;
		case spv::ExecutionModelFragment:               return VK_SHADER_STAGE_FRAGMENT_BIT;
		case spv::ExecutionModelTaskEXT:                return VK_SHADER_STAGE_TASK_BIT_EXT;
		case spv::ExecutionModelMeshEXT:                return VK_SHADER_STAGE_MESH_BIT_EXT;
		case spv::ExecutionModelGLCompute:              return VK_SHADER_STAGE_COMPUTE_BIT;
		case spv::ExecutionModelRayGenerationKHR:       return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
		case spv::ExecutionModelAnyHitKHR:              return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
		case spv::ExecutionModelClosestHitKHR:          return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
		case spv::ExecutionModelMissKHR:                return VK_SHADER_STAGE_MISS_BIT_KHR;
		case spv::ExecutionModelIntersectionKHR:        return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
		case spv::ExecutionModelCallableKHR:            return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
		default:                                        return 0;
	}
}

static uint8_t mvkEffectiveDeviceSamplerLoweringMask(const MVKDevice* device) {
	return (device->usesSamplerLodBiasLowering() ? kMVKSamplerLowerLodBias : 0u) |
		   (device->usesSamplerReductionLowering() ? kMVKSamplerLowerReduction : 0u);
}

static uint8_t mvkApplySamplerLoweringCoupling(uint8_t stageLoweringMask, const MVKDevice* device) {
	uint8_t deviceMask = mvkEffectiveDeviceSamplerLoweringMask(device);
	uint8_t applied = stageLoweringMask & deviceMask;
	if (applied != 0 && mvkSamplerTestCoupleReductionAndBias()) {
		return deviceMask;
	}
	return applied;
}

static inline bool mvkAnySamplerBit(const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask) {
	for (uint64_t w : mask) {
		if (w != 0) { return true; }
	}
	return false;
}

static inline bool mvkCoversSamplerMask(const std::array<uint64_t, kMVKMaxDescriptorSetCount>& req,
										const std::array<uint64_t, kMVKMaxDescriptorSetCount>& covered) {
	for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
		if ((req[s] & ~covered[s]) != 0) { return false; }
	}
	return true;
}

static inline void mvkFnvMix64(uint64_t& h, uint64_t val) {
	for (uint32_t i = 0; i < 8; i++) {
		h ^= (val >> (i * 8u)) & 0xFFull;
		h *= 1099511628211ULL;
	}
}

static inline void mvkFnvMixBytes(uint64_t& h, const void* data, size_t size) {
	const uint8_t* p = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < size; i++) {
		h ^= p[i];
		h *= 1099511628211ULL;
	}
}

static void mvkMixStageLoweringKey(uint64_t& h,
								   uint32_t stageTag,
								   MVKShaderModule* mod,
								   const char* entryName,
								   VkPipelineShaderStageCreateFlags flags,
								   const VkSpecializationInfo* pSpec,
								   uint32_t reqSubgroupSize = 0) {
	if (!mod) { return; }
	MVKShaderModuleKey smKey = mod->getKey();
	const char* entry = (entryName && *entryName) ? entryName : "main";
	mvkFnvMix64(h, stageTag);
	mvkFnvMix64(h, smKey.codeSize);
	mvkFnvMix64(h, smKey.codeHash);
	mvkFnvMixBytes(h, entry, strlen(entry));
	mvkFnvMix64(h, flags);
	if (pSpec) {
		mvkFnvMix64(h, pSpec->mapEntryCount);
		if (pSpec->mapEntryCount > 0 && pSpec->pMapEntries) {
			mvkFnvMixBytes(h, pSpec->pMapEntries, pSpec->mapEntryCount * sizeof(VkSpecializationMapEntry));
		}
		mvkFnvMix64(h, pSpec->dataSize);
		if (pSpec->dataSize > 0 && pSpec->pData) {
			mvkFnvMixBytes(h, pSpec->pData, pSpec->dataSize);
		}
	}
	mvkFnvMix64(h, reqSubgroupSize);
}

static uint64_t mvkStartPipelineLoweringKey(uint8_t pipelineKind,
											const MVKPipelineLayout* layout,
											bool forRayTracing = false) {
	uint64_t h = 14695981039346656037ULL;
	mvkFnvMix64(h, pipelineKind);
	if (layout) {
		uint32_t setCnt = static_cast<uint32_t>(layout->getDescriptorSetCount());
		mvkFnvMix64(h, setCnt);
		for (uint32_t s = 0; s < setCnt && s < kMVKMaxDescriptorSetCount; s++) {
			const MVKDescriptorSetLayout* dsl = layout->getEffectiveDescriptorSetLayout(s, forRayTracing);
			mvkFnvMix64(h, dsl ? dsl->samplerLayoutHash() : 0ull);
		}
	}
	return h;
}

static inline uint64_t mvkFinishPipelineLoweringKey(uint64_t h) {
	return (h != 0ull) ? h : 1ull;
}

static void mvkRecordLiveCachePipelineLodBiasMask(const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
												  uint64_t pipelineKey,
												  const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask) {
	if (!liveCache || pipelineKey == 0) { return; }
	std::shared_lock<std::shared_mutex> lk(liveCache->lock);
	if (MVKPipelineCache* pc = liveCache->cache) {
		pc->recordPipelineLodBiasMask(pipelineKey, mask);
	}
}

static void mvkRecordLiveCachePipelineReductionMask(const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
													uint64_t pipelineKey,
													const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask) {
	if (!liveCache || pipelineKey == 0) { return; }
	std::shared_lock<std::shared_mutex> lk(liveCache->lock);
	if (MVKPipelineCache* pc = liveCache->cache) {
		pc->recordPipelineReductionMask(pipelineKey, mask);
	}
}

/**
 * Exception-safe RAII guard for shader modules retained via retainForLazySamplerLowering().
 * Callers populate all fallible state containers FIRST and then transfer ownership via a
 * strictly noexcept detach() loop right before publishing _samplerLowering / pendingLazyState.
 */
struct MVKScopedLazyModuleRetainList {
	MVKSmallVector<MVKShaderModule*, 8> _modules;

	MVKScopedLazyModuleRetainList() = default;
	MVKScopedLazyModuleRetainList(const MVKScopedLazyModuleRetainList&) = delete;
	MVKScopedLazyModuleRetainList& operator=(const MVKScopedLazyModuleRetainList&) = delete;
	MVKScopedLazyModuleRetainList(MVKScopedLazyModuleRetainList&& other) noexcept
		: _modules(std::move(other._modules)) {
		other._modules.clear();
	}
	MVKScopedLazyModuleRetainList& operator=(MVKScopedLazyModuleRetainList&& other) noexcept {
		if (this != &other) {
			releaseAll();
			_modules = std::move(other._modules);
			other._modules.clear();
		}
		return *this;
	}
	~MVKScopedLazyModuleRetainList() { releaseAll(); }

	bool retainModule(MVKShaderModule* mod) {
		if (!mod || !mod->retainForLazySamplerLowering()) { return false; }
		try {
			_modules.push_back(mod);
		} catch (...) {
			mod->releaseFromLazySamplerLowering();
			throw;
		}
		return true;
	}

	MVKShaderModule* detach(size_t idx) noexcept {
		MVKShaderModule* mod = _modules[idx];
		_modules[idx] = nullptr;
		return mod;
	}

	size_t size() const noexcept { return _modules.size(); }
	bool empty() const noexcept { return _modules.empty(); }

	void releaseAll() noexcept {
		for (MVKShaderModule* mod : _modules) {
			if (mod) {
				mod->releaseFromLazySamplerLowering();
			}
		}
		_modules.clear();
	}
};

static void mvkRecordCapFallbackPipelineSamplerMasks(MVKDevice* device,
													 MVKPipelineCache* cache,
													 uint64_t pipelineKey,
													 uint8_t pipelineMutMask,
													 const std::array<uint64_t, kMVKMaxDescriptorSetCount>& lodBiasMask,
													 const std::array<uint64_t, kMVKMaxDescriptorSetCount>& reductionMask) {
	// U2 retained-SPIR-V cap exhaustion is a transient per-device budget outcome, not an observation
	// that a biased or min/max reduction sampler was ever bound. Writing static mutable masks into
	// VkPipelineCache permanently forces subsequent warm runs off FastPath even when headroom recovers.
	if (!cache || !device || !device->isSamplerTestPoisonCacheOnCap()) { return; }
	if (((pipelineMutMask & kMVKSamplerLowerLodBias) != 0) && mvkAnySamplerBit(lodBiasMask)) {
		cache->recordPipelineLodBiasMask(pipelineKey, lodBiasMask);
	}
	if (((pipelineMutMask & kMVKSamplerLowerReduction) != 0) && mvkAnySamplerBit(reductionMask)) {
		cache->recordPipelineReductionMask(pipelineKey, reductionMask);
	}
}

static bool mvkModuleNeedsCapFallbackUnderFailOnCompile(const MVKDevice* device, MVKShaderModule* mod) {
	if (!mod || mod->hasDirectMSLLibrary()) { return true; }
	if (!device || !device->isRetainedSPIRVCapLikelyExhaustedForFailOnCompile(mod->getKey().codeSize)) { return false; }
	// Shared-module parity: an already-retained module reuses its existing compressed SPIR-V
	// at 0 new bytes (matching Run-1 FastPath caching), so only unretained modules fall back.
	return !mod->hasReservedLazySPIRV();
}

struct MVKPipelineLoweringPlan {
	uint8_t primaryMask = 0;
	uint8_t twinC13Mask = 0;
	uint8_t twinC13WideMask = 0;
	uint8_t twinRedMask = 0;
	uint8_t twinRedWideMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> primaryLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> primaryReductionMask = {};
	bool needTwinC13 = false;
	bool needTwinC13Wide = false;
	bool needTwinRed = false;
	bool needTwinRedWide = false;
};

static MVKPipelineLoweringPlan mvkComputePipelineLoweringPlan(
	uint8_t pipelineImmMask,
	uint8_t pipelineMutMask,
	const std::array<uint64_t, kMVKMaxDescriptorSetCount>& usedMutableLodBiasMask,
	bool hasWarmBiasMask,
	const std::array<uint64_t, kMVKMaxDescriptorSetCount>& warmBiasMask,
	const std::array<uint64_t, kMVKMaxDescriptorSetCount>& usedMutableReductionMask,
	bool hasWarmReductionMask,
	const std::array<uint64_t, kMVKMaxDescriptorSetCount>& warmReductionMask) {
	MVKPipelineLoweringPlan plan;
	uint8_t primaryMask = pipelineImmMask;
	if ((pipelineMutMask & kMVKSamplerLowerLodBias) != 0 && hasWarmBiasMask) {
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			plan.primaryLodBiasMask[s] = warmBiasMask[s] & usedMutableLodBiasMask[s];
		}
		if (mvkAnySamplerBit(plan.primaryLodBiasMask)) {
			primaryMask |= kMVKSamplerLowerLodBias;
		}
	}
	if ((pipelineMutMask & kMVKSamplerLowerReduction) != 0 && hasWarmReductionMask) {
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			plan.primaryReductionMask[s] = warmReductionMask[s] & usedMutableReductionMask[s];
		}
		if (mvkAnySamplerBit(plan.primaryReductionMask)) {
			primaryMask |= kMVKSamplerLowerReduction;
		}
	}
	plan.primaryMask = primaryMask;

	const bool missingBias = ((pipelineMutMask & kMVKSamplerLowerLodBias) != 0) &&
	                         !mvkCoversSamplerMask(usedMutableLodBiasMask, plan.primaryLodBiasMask);
	const bool missingRed  = ((pipelineMutMask & kMVKSamplerLowerReduction) != 0) &&
	                         !mvkCoversSamplerMask(usedMutableReductionMask, plan.primaryReductionMask);
	plan.needTwinC13 = missingBias && !mvkAnySamplerBit(plan.primaryLodBiasMask);
	plan.needTwinC13Wide = missingBias;
	plan.needTwinRed = missingRed && !mvkAnySamplerBit(plan.primaryReductionMask);
	plan.needTwinRedWide = missingRed;
	if (plan.needTwinC13) { plan.twinC13Mask = primaryMask | kMVKSamplerLowerLodBias; }
	if (plan.needTwinC13Wide) { plan.twinC13WideMask = primaryMask | kMVKSamplerLowerLodBias; }
	if (plan.needTwinRed) { plan.twinRedMask = primaryMask | pipelineMutMask; }
	if (plan.needTwinRedWide) { plan.twinRedWideMask = primaryMask | pipelineMutMask; }
	return plan;
}

MVKStageSamplerLoweringMasks MVKPipelineLayout::computeStageSamplerLoweringMasks(MVKShaderModule* module,
																				   const char* entryPointName,
																				   spv::ExecutionModel execModel,
																				   bool texture1DAs2D,
																				   bool emulateCubeArray,
																				   uint8_t deviceLoweringMask) const {
	MVKStageSamplerLoweringMasks out;
	if (!hasSamplerRecordBindings() || deviceLoweringMask == 0 || !module) { return out; }

	const char* entry = (entryPointName && *entryPointName) ? entryPointName : "main";
	MVKSamplerLoweringUsage usage = module->getSamplerLoweringUsage(execModel, entry, texture1DAs2D, emulateCubeArray);
	const bool coupleBiasAndRed = mvkSamplerTestCoupleReductionAndBias();
	const bool forRayTracing = mvkIsRayTracingExecModel(execModel);

	if (!usage.valid) {
		VkShaderStageFlags stageFlags = mvkVkStageMaskForExecModel(execModel);
		for (uint32_t set = 0; set < _descriptorSetLayouts.size() && set < kMVKMaxDescriptorSetCount; set++) {
			const MVKDescriptorSetLayout* dsl = getEffectiveDescriptorSetLayout(set, forRayTracing);
			const auto* dslInfo = dsl ? dsl->samplerInfo() : nullptr;
			if (!dslInfo) { continue; }
			for (const auto& sb : dslInfo->bindings) {
				if (!mvkIsAnyFlagEnabled(sb.stageFlags, stageFlags)) { continue; }
				if (sb.isConstant || sb.isImmutableArray) {
					out.immutableMask |= (sb.immutableLoweringMask & deviceLoweringMask);
				} else {
					uint32_t bit = std::min<uint32_t>(sb.dynamicOrdinal, 63u);
					if ((deviceLoweringMask & kMVKSamplerLowerLodBias) != 0) {
						out.mutableLodBiasMask[set] |= (uint64_t(1) << bit);
						out.mutableMask |= kMVKSamplerLowerLodBias;
					}
					if ((deviceLoweringMask & kMVKSamplerLowerReduction) != 0) {
						out.mutableReductionMask[set] |= (uint64_t(1) << bit);
						out.mutableMask |= kMVKSamplerLowerReduction;
					}
				}
			}
		}
		return out;
	}

	for (const auto& ub : usage.bindings) {
		uint8_t effMask = ub.loweringMask & deviceLoweringMask;
		if (effMask == 0) { continue; }
		if (coupleBiasAndRed) { effMask = deviceLoweringMask; }
		if (ub.descriptorSet >= _descriptorSetLayouts.size() || ub.descriptorSet >= kMVKMaxDescriptorSetCount) { continue; }
		const MVKDescriptorSetLayout* dsl = getEffectiveDescriptorSetLayout(ub.descriptorSet, forRayTracing);
		const auto* dslInfo = dsl ? dsl->samplerInfo() : nullptr;
		if (!dslInfo) { continue; }
		uint32_t descIdx = dsl->getBindingIndex(ub.binding);
		if (descIdx >= dslInfo->bindingIndexToSamplerInfo.size()) { continue; }
		uint32_t sbIdx = dslInfo->bindingIndexToSamplerInfo[descIdx];
		if (sbIdx == ~0u || sbIdx >= dslInfo->bindings.size()) { continue; }
		const auto& sb = dslInfo->bindings[sbIdx];
		if (sb.isConstant || sb.isImmutableArray) {
			out.immutableMask |= (sb.immutableLoweringMask & effMask);
		} else {
			uint32_t bit = std::min<uint32_t>(sb.dynamicOrdinal, 63u);
			if ((effMask & kMVKSamplerLowerLodBias) != 0) {
				out.mutableLodBiasMask[ub.descriptorSet] |= (uint64_t(1) << bit);
				out.mutableMask |= kMVKSamplerLowerLodBias;
			}
			if ((effMask & kMVKSamplerLowerReduction) != 0) {
				out.mutableReductionMask[ub.descriptorSet] |= (uint64_t(1) << bit);
				out.mutableMask |= kMVKSamplerLowerReduction;
			}
		}
	}
	return out;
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
		case MVKDescriptorGPULayout::BufferSized:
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
		if (binding == kBufferSizeBufferBinding || binding == kSamplerRecordsBufferBinding) { continue; }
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
		if (binding == kBufferSizeBufferBinding || binding == kSamplerRecordsBufferBinding) { continue; }
		MVKDescriptorSetLayout* layout = getEffectiveDescriptorSetLayout(set);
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

	// GPUScore Option A: a layout with more sets than the converter can lower (SPIRV-Cross
	// argument-buffer sets are fixed at kMVKMaxDescriptorSetCount) previously emitted silently
	// invalid MSL — sets >= 8 degraded to direct [[buffer/texture(N)]] args whose set-relative
	// indices collide and blow Metal's 31-buffer cap (GPUScore Relic of Life binds 12 sets).
	// Reject at creation, matching the advertised maxBoundDescriptorSets. Option C (set-table
	// indirection for sets 8..15) lifts this properly; see internal architecture.
	if (pCreateInfo->setLayoutCount > kMVKMaxDescriptorSetCount) {
		// The destructor releases every _descriptorSetLayouts entry, and the normal retain loop
		// below is skipped by this early return — balance it here.
		for (auto* layout : layouts) { layout->retain(); }
		ret->setConfigurationResult(ret->reportError(VK_ERROR_INITIALIZATION_FAILED,
			"vkCreatePipelineLayout(): This device supports a maximum of %u descriptor sets per pipeline layout (setLayoutCount = %u).",
			kMVKMaxDescriptorSetCount, pCreateInfo->setLayoutCount));
		return ret;
	}

	for (const VkPushConstantRange& range : MVKArrayRef(pCreateInfo->pPushConstantRanges, pCreateInfo->pushConstantRangeCount)) {
		VkShaderStageFlags stageFlags = range.stageFlags;
		// Mesh shader: the mesh/task stages ride the Geometry/Vertex slots, and
		// stageUsesPushConstants() keys on the SLOT's VK stage bit. Fold TASK->Vertex and MESH->Geometry
		// so a push-constant range visible only to a task/mesh shader still registers on its slot (else
		// the object/mesh function never receives it). Harmless for a layout also used by a real
		// vertex/geometry pipeline — that shader just won't reference the constants (outIsUsedByShader).
		if ( !mvkPipelineTestNoMeshPushFold() ) {
			if (mvkIsAnyFlagEnabled(stageFlags, VK_SHADER_STAGE_TASK_BIT_EXT)) { stageFlags = (stageFlags & ~VK_SHADER_STAGE_TASK_BIT_EXT) | VK_SHADER_STAGE_VERTEX_BIT; }
			if (mvkIsAnyFlagEnabled(stageFlags, VK_SHADER_STAGE_MESH_BIT_EXT)) { stageFlags = (stageFlags & ~VK_SHADER_STAGE_MESH_BIT_EXT) | VK_SHADER_STAGE_GEOMETRY_BIT; }
		}
		ret->_pushConstantStages |= stageFlags;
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
		if (layout && (layout->argBufMode() != MVKArgumentBufferMode::Off || layout->pushUsesArgumentBuffer())) {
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
		if (layouts[i]->argBufMode() != MVKArgumentBufferMode::Off || layouts[i]->pushUsesArgumentBuffer())
			count.clearArgumentBufferResources();
		ret->_mtlResourceCounts += count;
		if (layouts[i]->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
			ret->_layoutFlags |= MVKPipelineLayout::FlagHasArgEncoder;
		}
		if (layouts[i]->isDescriptorBuffer()) {
			ret->_layoutFlags |= MVKPipelineLayout::FlagHasDescriptorBuffer;
		}
		if (layouts[i]->isEmbeddedImmutableSamplers()) {
			ret->_layoutFlags |= MVKPipelineLayout::FlagHasEmbeddedImmutableSamplers;
		}
		if (layouts[i]->isPushDescriptorSetLayout()) {
			ret->_pushDescriptor = i;
			if (layouts[i]->pushUsesArgumentBuffer())
				ret->_layoutFlags |= MVKPipelineLayout::FlagPushUsesArgumentBuffer;
		}
	}

	uint32_t rtDynBases[kMVKMaxDescriptorSetCount + 1] = {};
	uint32_t rtDynOffset = 0;
	for (size_t i = 0; i < layouts.size() && i < kMVKMaxDescriptorSetCount; i++) {
		rtDynBases[i] = rtDynOffset;
		if (layouts[i] && layouts[i]->dynamicOffsetCount(1) > 0) {
			rtDynOffset += layouts[i]->computeRTDynamicOffsetCount();
		}
	}
	rtDynBases[std::min<size_t>(layouts.size(), kMVKMaxDescriptorSetCount)] = rtDynOffset;

	bool anySamplerLayout = false;
	if (device->usesSamplerRecords()) {
		for (size_t i = 0; i < layouts.size(); i++) {
			const MVKDescriptorSetLayout* eff = ret->getEffectiveDescriptorSetLayout(i);
			if (eff && eff->hasSamplerRecordBindings()) {
				anySamplerLayout = true;
				break;
			}
		}
	}
	if (anySamplerLayout || rtDynOffset > 0) {
		auto sInfo = std::make_unique<MVKPipelineLayoutSamplerInfo>();
		if (rtDynOffset > 0) {
			memcpy(sInfo->rtDynamicOffsetBases, rtDynBases, sizeof(sInfo->rtDynamicOffsetBases));
		}
		if (anySamplerLayout) {
			uint32_t runningDynOffset = 0;
			for (size_t i = 0; i < layouts.size(); i++) {
				sInfo->setDynamicRecordOffsets[i] = runningDynOffset;
				if (const MVKDescriptorSetLayout* eff = ret->getEffectiveDescriptorSetLayout(i)) {
					if (const auto* dslInfo = eff->samplerInfo()) {
						runningDynOffset += dslInfo->maxDynamicRecordCount;
						if (eff->hasNonZeroImmutableSamplerRecord()) {
							sInfo->hasNonZeroImmutableSamplerRecord = true;
							sInfo->nonZeroImmutableStageFlags |= dslInfo->nonZeroImmutableStageFlags;
						}
					}
				}
			}
			sInfo->totalMaxDynamicRecords = runningDynOffset;
			sInfo->layoutSamplerID = device->nextPipelineLayoutSamplerID();
			ret->_layoutFlags |= MVKPipelineLayout::FlagHasSamplerRecordBindings;
		}
		ret->_samplerInfo = std::move(sInfo);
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
	mslOpts.subgroup_ballot_32bit = isAppleGPU && getMetalFeatures().simdPermute && !mvkSubgroupTestNoBallot32();

	// Apple Silicon GPUs (Apple9/10/11) have a fixed 512 B (256 x u16) uniform register file.
	// Supply Apple Silicon policy floors for non-RT stages; SPIRV-Cross defaults all 4 to 0.
	constexpr uint32_t kMVKAppleLargeUBODeviceDemoteBytes          = 576u;
	constexpr uint16_t kMVKAppleLargeUBODeviceDemoteMinDescriptors = 40u;
	constexpr uint16_t kMVKAppleLargeUBODeviceDemoteMinLoads       = 280u;
	constexpr uint8_t  kMVKAppleLargeUBODeviceDemoteMinUBOs        = 2u;
	const bool demoteLargeUBO = isAppleGPU && !isRayTracing && !getDevice()->isUBOTestNoDeviceDemote();
	mslOpts.constant_buffer_device_demote_bytes           = demoteLargeUBO ? kMVKAppleLargeUBODeviceDemoteBytes : 0u;
	mslOpts.constant_buffer_device_demote_min_descriptors = demoteLargeUBO ? kMVKAppleLargeUBODeviceDemoteMinDescriptors : 0u;
	mslOpts.constant_buffer_device_demote_min_loads       = demoteLargeUBO ? kMVKAppleLargeUBODeviceDemoteMinLoads : 0u;
	mslOpts.constant_buffer_device_demote_min_ubos        = demoteLargeUBO ? kMVKAppleLargeUBODeviceDemoteMinUBOs : 0u;
	if (isRayTracing) {
		mslOpts.sampler_record_function_constants = false;
		mslOpts.sampler_reduce_mip0_gather = false;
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

void MVKGraphicsPipelineSamplerLoweringState::TwinSlot::detachPSOs(MVKSmallVector<id, 32>& outMetalObjs) {
	for (auto& kv : multiviewMTLPipelineStates) {
		if (kv.second && kv.second != mtlPipelineState) {
			outMetalObjs.push_back(kv.second);
		}
	}
	multiviewMTLPipelineStates.clear();
	auto take = [&](auto& obj) {
		if (obj) {
			outMetalObjs.push_back(obj);
			obj = nil;
		}
	};
	take(mtlPipelineState);
	feederBank.detachMetalObjects(outMetalObjs);
	take(tessControlStageState);
	meshSlabSlot.detachMetalObjects(outMetalObjs);
	if (gsArgBufFallback) {
		gsArgBufFallback->detachMetalObjects(outMetalObjs);
	}
	if (specCache) {
		specCache->cancel();
		specCache.reset();
	}
}

void MVKGraphicsPipelineSamplerLoweringState::TwinSlot::releasePSOs(id<MTLDevice> mtlDev) {
	MVKSmallVector<id, 32> metalObjs;
	detachPSOs(metalObjs);
	if (metalObjs.empty()) { return; }
	if (mtlDev) {
		@synchronized (mtlDev) {
			for (id obj : metalObjs) {
				[obj release];
			}
		}
	} else {
		for (id obj : metalObjs) {
			[obj release];
		}
	}
}

void MVKGraphicsPipelineSamplerLoweringState::releaseRetainedModules() {
	MVKShaderModule* toRelease[kStageCount] = {};
	{
		std::lock_guard<std::mutex> guard(retainReleaseLock);
		for (uint32_t i = 0; i < kStageCount; i++) {
			toRelease[i] = stages[i].retainedModule;
			stages[i].retainedModule = nullptr;
		}
		pendingModuleSlotsMask = 0;
	}
	for (uint32_t i = 0; i < kStageCount; i++) {
		if (toRelease[i]) {
			toRelease[i]->releaseFromLazySamplerLowering();
		}
	}
}

MVKGraphicsPipelineSamplerLoweringState::~MVKGraphicsPipelineSamplerLoweringState() {
	releaseRetainedModules();
	slots[0].releasePSOs(mtlDevice);
	slots[1].releasePSOs(mtlDevice);
	slots[2].releasePSOs(mtlDevice);
	slots[3].releasePSOs(mtlDevice);
	[mtlDevice release];
	mtlDevice = nil;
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
	std::vector<mvk::SPIRVToMSLSamplerRecordFC> meshSlabSamplerRecordFCs;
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
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache;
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
	std::vector<mvk::SPIRVToMSLSamplerRecordFC> specStageSRFCs[2];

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
			specStageSRFCs[i].clear();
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
	std::shared_ptr<const std::vector<uint32_t>> snap;

	explicit MVKScopedModuleSPIRV(MVKShaderModule* mod)
		: snap(mod ? mod->getSPIRVSnapshot() : nullptr) {}

	const std::vector<uint32_t>& get() const {
		static const std::vector<uint32_t> kEmpty;
		return snap ? *snap : kEmpty;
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
static void populateResourceUsage(MVKPipelineStageResourceInfo& dst, SPIRVToMSLConversionConfiguration& src, SPIRVToMSLConversionResultInfo& results, spv::ExecutionModel stage, const MVKPipeline* pipeline) {
	// cardinality-limited emulated-64-bit-atomics warnings (once per
	// device per flavor; every pipeline type and stage funnels through here).
	if (results.usesEmulatedInt64Atomics)
		pipeline->getDevice()->warnAtomic64EmulationUse(results.emulatedInt64AtomicsMinMaxOnly);
	dst.usesPhysicalStorageBufferAddresses |= results.usesPhysicalStorageBufferAddressesCapability;
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::Swizzle,       results.needsSwizzleBuffer || results.needsSamplerRecordsBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::Output,        results.needsOutputBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::PatchOutput,   results.needsPatchOutputBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::BufferSize,    results.needsBufferSizeBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DynamicOffset, results.needsDynamicOffsetBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DispatchBase,  results.needsDispatchBaseBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::ViewRange,     results.needsViewRangeBuffer);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::DrawId,        results.needsDrawId);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::Atomic64LockTable,  results.needsAtomic64LockTable);
	dst.implicitBuffers.needed |= MVKImplicitBufferList(MVKImplicitBuffer::RobustZero,        results.needsRobustZeroBuffer);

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
// other implementation here — these clamps are it) or MVK_ROBUST_TEST_FORCE_CLAMP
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
	if (mvkRobustBufferAccessTestIgnorePipelineInfo()) { return deviceDefault; }	// the fault-injection knob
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
	if (mvkRobustBufferAccessTestNoClamp()) { return false; }			// diagnostic toggle: disable buffer clamps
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
		(_isMeshShaderPipeline || !mvkGSTestUseInputTopologyRaster())) {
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
		(_isMeshShaderPipeline || !mvkGSTestUseInputTopologyRaster())) {
		return _outputPrimitiveTopologyClass;
	}
	return mvkMTLPrimitiveTopologyClassFromMTLPrimitiveType(getEffectiveOutputPrimitiveType(vk));
}

// The vertex guard's half of the same decision.  Only the vertex stage fetches vertex inputs, so
// only its stage-level structure can speak for the `vertexInputs` member.
static bool mvkPipelineNeedsVertexInputRobustness(MVKGraphicsPipeline* pipeline, const VkGraphicsPipelineCreateInfo* pCreateInfo) {
	if (!pCreateInfo || pipeline->isMeshShaderPipeline() || mvkRobustBufferAccessTestNoClamp()) { return false; }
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
		~ConstructorExitGuard() { self->finalizeConstructorModuleAndCacheState(); }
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
		if (!mvkGSTestUseInputTopologyRaster() && hasFixedRasterOutputTopology()) {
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

void MVKGraphicsPipeline::finalizeConstructorModuleAndCacheState() {
	// Do not retain a raw VkPipelineCache pointer or creation-only FAIL_ON_PIPELINE_COMPILE_REQUIRED
	// flag past vkCreateGraphicsPipelines; the app may destroy or externally-synchronize the cache
	// once creation returns, and draw-time lazy sampler-reduction twins must never treat that
	// creation-time cache-control bit as a draw refusal.
	_pipelineCache = nullptr;
	mvkDisableFlags(_flags, VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);

	if (!_hasValidMTLPipelineStates) {
		if (_primarySpecCache) {
			_primarySpecCache->cancel();
			_primarySpecCache.reset();
		}
		if (_samplerLowering) {
			_samplerLowering->releaseRetainedModules();
			_samplerLowering.reset();
		}
	}

	auto finishModule = [&](MVKShaderModule*& mod, bool& owns) {
		if (!mod) { return; }
		if (owns) {
			if (_samplerLowering) {
				mod->destroy();
				mod = nullptr;
				owns = false;
			}
		} else {
			mod = nullptr;
		}
	};
	finishModule(_vertexModule, _ownsVertexModule);
	finishModule(_tessCtlModule, _ownsTessCtlModule);
	finishModule(_tessEvalModule, _ownsTessEvalModule);
	finishModule(_geometryModule, _ownsGeometryModule);
	finishModule(_fragmentModule, _ownsFragmentModule);
	finishModule(_taskModule, _ownsTaskModule);
	finishModule(_meshModule, _ownsMeshModule);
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
			   !_device->isFBFetchTestDisabled() &&
			   !mvkOs27TestNoLocalReadFix() &&
			   !mvkIsMultiview(pRendInfo->viewMask) &&
			   attCnt > 0u && attCnt <= kMVKMaxColorAttachmentCount &&
			   (!_isRasterizing || !pCreateInfo->pMultisampleState ||
			    pCreateInfo->pMultisampleState->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT)) {
		// Phase 2: VK_KHR_dynamic_rendering_local_read in-encoder attIdx-ordered color FB-fetch eligibility.
		const auto gpuCaps = getPhysicalDevice()->getMTLDeviceCapabilities();
		const uint32_t maxColorTileBytes = gpuCaps.supportsApple9 ? 128u : 32u;
		const bool noSlotRemap = _device->isFBFetchTestNoSlotRemap();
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
static void mvkArchiveCompiledRenderDescriptor(id<MTLDevice> mtlDev,
											   MTLRenderPipelineDescriptor* desc,
											   const MVKBinaryArchiveSnapshot& snap,
											   std::string& outWarning);

static inline void mvkArchiveCompiledDescriptor(id<MTLDevice> mtlDev,
												MTLComputePipelineDescriptor* desc,
												const MVKBinaryArchiveSnapshot& snap,
												std::string& outWarning) {
	mvkArchiveCompiledComputeDescriptor(mtlDev, desc, snap, outWarning);
}
static inline void mvkArchiveCompiledDescriptor(id<MTLDevice> mtlDev,
												MTLRenderPipelineDescriptor* desc,
												const MVKBinaryArchiveSnapshot& snap,
												std::string& outWarning) {
	mvkArchiveCompiledRenderDescriptor(mtlDev, desc, snap, outWarning);
}
static inline void mvkArchiveCompiledDescriptor(id<MTLDevice> mtlDev,
												MTLMeshRenderPipelineDescriptor* desc,
												const MVKBinaryArchiveSnapshot& snap,
												std::string& outWarning) {
	mvkArchiveCompiledMeshDescriptor(mtlDev, desc, snap, outWarning);
}

static MVKBinaryArchiveSnapshot mvkSnapshotLiveBinaryArchive(
	const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
	MVKPipelineCache* rawCache,
	bool hasShaderSubstitute,
	MVKDeferredCompileDiagnostics& deferredDiag,
	MVKVulkanAPIDeviceObject* warningTarget) {
	MVKBinaryArchiveSnapshot snap;
	if (hasShaderSubstitute) { return snap; }
	if (liveCache) {
		std::shared_lock<std::shared_mutex> cacheLock(liveCache->lock);
		if (MVKPipelineCache* livePC = liveCache->cache) {
			snap = livePC->snapshotMTLBinaryArchive(deferredDiag, warningTarget);
		}
	} else if (rawCache) {
		snap = rawCache->snapshotMTLBinaryArchive(deferredDiag, warningTarget);
	}
	return snap;
}

// Records, on the REQUESTING thread, that a post-compile archive add was queued, applied or run
// inline. A vkGetPipelineCacheData size poll compares enqueueGeneration against the value it saw
// last time to tell a burst still adding GPU binaries from a save that follows the burst.
static void mvkNoteArchiveAddRequested(MVKBinaryArchiveGate* gate) {
	if ( !gate ) { return; }
	gate->enqueueGeneration.fetch_add(1, std::memory_order_release);
	gate->lastActivityTimestamp.store(mvkGetTimestamp(), std::memory_order_release);
}

#if MVK_ENABLE_TEST_KNOBS
// MVK_PIPECACHE_TEST_OBS_SERIALIZE counters, process-wide and cumulative; each PCSER record carries
// all three so a probe reads deltas between records. Bumped with no I/O, emitted strictly unlocked.
static std::atomic<uint64_t> gMVKPipeCacheObsSerializeCount{0};
static std::atomic<uint64_t> gMVKPipeCacheObsAsyncEnqueues{0};
static std::atomic<uint64_t> gMVKPipeCacheObsSyncApplies{0};
#define MVK_PIPECACHE_OBS_BUMP(ctr) do { if (mvkPipeCacheTestObsSerialize()) { (ctr).fetch_add(1, std::memory_order_relaxed); } } while (0)
#else
#define MVK_PIPECACHE_OBS_BUMP(ctr) do {} while (0)
#endif

template<typename MTLDescPtr>
static void mvkCommitLiveBinaryArchiveAdd(
	id<MTLDevice> mtlDev,
	MTLDescPtr desc,
	const MVKBinaryArchiveSnapshot& binArchSnap,
	const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
	MVKPipelineCache* rawCache,
	MVKDeferredCompileDiagnostics& deferredDiag,
	MVKVulkanAPIDeviceObject* warningTarget) {
	if (!desc || !binArchSnap || !mtlDev) { return; }
	bool needInline = true;
	if (liveCache) {
		std::shared_lock<std::shared_mutex> cacheLock(liveCache->lock);
		if (MVKPipelineCache* livePC = liveCache->cache) {
			if (livePC->tryEnqueueArchiveAddAsync(mtlDev, desc, binArchSnap)) {
				needInline = false;
			}
		} else {
			needInline = false;	// cache destroyed mid-compile
		}
	} else if (rawCache) {
		if (rawCache->tryEnqueueArchiveAddAsync(mtlDev, desc, binArchSnap)) {
			needInline = false;
		}
	}
	if (needInline) {
		std::string archWarn;
		mvkNoteArchiveAddRequested(binArchSnap.gate.get());
		mvkArchiveCompiledDescriptor(mtlDev, desc, binArchSnap, archWarn);
		if (liveCache) {
			std::shared_lock<std::shared_mutex> cacheLock(liveCache->lock);
			if (MVKPipelineCache* livePC = liveCache->cache) {
				livePC->commitMTLBinaryArchiveAdd();
			}
		} else if (rawCache) {
			rawCache->commitMTLBinaryArchiveAdd();
		}
		if (!archWarn.empty() && warningTarget) {
			deferredDiag.recordWarning(warningTarget, std::move(archWarn));
		}
	}
}

static bool mvkGraphicsCtxHasDirectMSLLibrary(const MVKGraphicsCompileContext& ctx) {
	return (ctx.vertexModule && ctx.vertexModule->hasDirectMSLLibrary()) ||
		   (ctx.tessCtlModule && ctx.tessCtlModule->hasDirectMSLLibrary()) ||
		   (ctx.tessEvalModule && ctx.tessEvalModule->hasDirectMSLLibrary()) ||
		   (ctx.geometryModule && ctx.geometryModule->hasDirectMSLLibrary()) ||
		   (ctx.fragmentModule && ctx.fragmentModule->hasDirectMSLLibrary()) ||
		   (ctx.taskModule && ctx.taskModule->hasDirectMSLLibrary()) ||
		   (ctx.meshModule && ctx.meshModule->hasDirectMSLLibrary());
}

// Either returns an existing pipeline state or compiles a new one.
id<MTLRenderPipelineState> MVKGraphicsPipeline::getOrCompilePipeline(MTLRenderPipelineDescriptor* plDesc,
																	 id<MTLRenderPipelineState>& plState,
																	 MVKGraphicsCompileContext& ctx) {
	if ( !plState ) {
		// Plain-raster PSO ICB support: supportIndirectCommandBuffers is set YES on plain-raster PSOs to
		// enable the indirect-count ICB fast path, but some fragment shaders are ICB-INCOMPATIBLE
		// (Metal rejects them: "Fragment shader cannot be used with indirect command buffers", or a
		// generic "Internal error during function compilation" with multisample/MRT). Such a pipeline
		// simply can't be executed from an ICB — it does not need to be. Retry once WITHOUT the flag so
		// it compiles (dropping off the ICB fast path) instead of failing pipeline creation outright.
		// This fixed dEQP regressions vs upstream (binding_model.shader_access.*.with_push*,
		// pipeline.monolithic.multisample.misc.*). A failed compile calls MVKMetalCompiler::handleError
		// -> setConfigurationResult, so on a successful retry we must clear that spurious error (only
		// when nothing had failed before this compile), else pipeline creation still reports failure.
		VkResult preCompileResult = getConfigurationResult();
		MVKSamplerReductionCompileSink* localSink = ctx.isTwinCompile ? new MVKSamplerReductionCompileSink(_device) : nullptr;
		MVKVulkanAPIDeviceObject* owner = localSink ? static_cast<MVKVulkanAPIDeviceObject*>(localSink) : static_cast<MVKVulkanAPIDeviceObject*>(this);
		if (!ctx.isTwinCompile) {
			const bool failOnCompile = shouldFailOnPipelineCompileRequired();
			const bool hasSubst = hasShaderSubstitute();
			MVKDeferredCompileDiagnostics deferredDiag;
			MVKBinaryArchiveLookupSet lookup;
			if (!hasSubst) {
				if (_pipelineCache) {
					lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
				}
				lookup.devCache = _device->getPersistentBinaryArchiveCache();
				lookup.domain = MVKPersistDomain::General;
				lookup.failOnCompileRequired = failOnCompile;
				lookup.directMSLLibraryWithoutAppCache = (_pipelineCache == nullptr) && mvkGraphicsCtxHasDirectMSLLibrary(ctx);
			}
			const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
			uint32_t hitMask = kMVKArchiveHitNone;
			uint64_t devSnapEpoch = 0;

			// No cold-miss app-archive apply: a miss compiles the PSO without the archive, and the GPU
			// binary is archived after the compile, off this thread (mvkCommitLiveBinaryArchiveAdd below).
			MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(owner);
			plState = plc->newMTLRenderPipelineState(plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, /*pColdMissAppCache=*/nullptr);	// retained
			plc->destroy();
#if MVK_ENABLE_TEST_KNOBS
			if (plState && plDesc.supportIndirectCommandBuffers && mvkICBTestForcePSOFail()) {	// ICB retry arm-enabling knob
				[plState release];
				plState = nil;
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "MVK_ICB_TEST_FORCE_PSO_FAIL: forced ICB-capable render PSO compile failure."));
			}
#endif
			if ( !plState && plDesc.supportIndirectCommandBuffers && !mvkICBTestNoICBRetry() ) {
				plDesc.supportIndirectCommandBuffers = NO;
				plDesc.binaryArchives = nil;
				ctx.plainPSOSupportsICB = false;   // gates the indirect-count ICB fast path -> non-ICB fallback
				hitMask = kMVKArchiveHitNone;
				devSnapEpoch = 0;
				MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(owner);
				plState = plcRetry->newMTLRenderPipelineState(plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, /*pColdMissAppCache=*/nullptr);	// retained
				plcRetry->destroy();
				if (plState && preCompileResult == VK_SUCCESS && !mvkICBTestNoClearCfgResult()) { clearConfigurationResult(); }
			}
			if (plState && !hasSubst && !failOnCompile) {
				if ((hitMask & kMVKArchiveHitApp) == 0 && lookup.appSnap && _pipelineCache) {
					mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, nullptr, _pipelineCache, deferredDiag, _pipelineCache);
				}
				if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
					lookup.devCache->enqueueRecordRender(MVKPersistDomain::General, plDesc, devSnapEpoch);
				}
			}
			lookup.appSnap.release();
			deferredDiag.emit();
		} else {
			// Persist lazy graphics TwinSlot PSOs into live VkPipelineCache and persistent archive
			// strictly outside _shaderCacheLock / liveCache->lock via unlocked snapshot + commit.
			const bool hasSubst = hasShaderSubstitute();
			MVKDeferredCompileDiagnostics deferredDiag;
			MVKBinaryArchiveLookupSet lookup;
			if (!hasSubst) {
				lookup.appSnap = mvkSnapshotLiveBinaryArchive(
					ctx.livePipelineCache, nullptr, false, deferredDiag, owner);
				lookup.devCache = _device->getPersistentBinaryArchiveCache();
				lookup.domain = MVKPersistDomain::General;
			}
			const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
			uint32_t hitMask = kMVKArchiveHitNone;
			uint64_t devSnapEpoch = 0;
			MVKDeferredCompileDiagnostics mainDiag;
			MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(owner);
			plc->beginAsyncMTLRenderPipelineState(plDesc, pLookup, /*suppressOccupancyObs=*/false, &devSnapEpoch);
			plState = plc->awaitMTLRenderPipelineState(mainDiag, &hitMask);	// retained
			plc->destroy();
			if (plState && plDesc.supportIndirectCommandBuffers && mvkICBTestForcePSOFail()) {
				@synchronized (getMTLDevice()) {
					[plState release];
				}
				plState = nil;
			}
			bool ranICBRetry = false;
			MVKDeferredCompileDiagnostics retryDiag;
			if ( !plState && plDesc.supportIndirectCommandBuffers && !mvkICBTestNoICBRetry() ) {
				ranICBRetry = true;
				plDesc.supportIndirectCommandBuffers = NO;
				plDesc.binaryArchives = nil;
				ctx.plainPSOSupportsICB = false;
				hitMask = kMVKArchiveHitNone;
				devSnapEpoch = 0;
				MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(owner);
				plcRetry->beginAsyncMTLRenderPipelineState(plDesc, pLookup, /*suppressOccupancyObs=*/false, &devSnapEpoch);
				plState = plcRetry->awaitMTLRenderPipelineState(retryDiag, &hitMask);	// retained
				plcRetry->destroy();
			}
			if (ranICBRetry && plState) {
				mainDiag.clearEntries();
			}
			deferredDiag.appendFrom(mainDiag);
			if (ranICBRetry) {
				deferredDiag.appendFrom(retryDiag);
			}
			if (plState && !hasSubst) {
				if (lookup.appSnap && (hitMask & kMVKArchiveHitApp) == 0) {
					mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, ctx.livePipelineCache, nullptr, deferredDiag, owner);
				}
				if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
					lookup.devCache->enqueueRecordRender(MVKPersistDomain::General, plDesc, devSnapEpoch);
				}
			}
			lookup.appSnap.release();
			deferredDiag.emit();
			if (plState) {
				char obsLine[96];
				snprintf(obsLine, sizeof(obsLine), "TWINARCH kind=graphics archive_hit=%u", (hitMask != kMVKArchiveHitNone) ? 1u : 0u);
				mvkRecordSamplerObsLine(obsLine);
			}
		}
		if (localSink) { localSink->destroy(); }
		if ( !plState ) { ctx.hasValidPSOs = false; }
	}
	return plState;
}

// Either returns an existing pipeline state or compiles a new one (mesh variant — app VK_EXT_mesh_shader
// or emulated GS->Mesh). Uses unlocked snapshotMTLBinaryArchive -> parallel beginAsync/await across
// getMVKCompileInitQueue() -> commitMTLBinaryArchiveAdd so neither _shaderCacheLock nor liveCache->lock
// is held across Metal XPC compilation, and pre-warms mesh-only slab + ICB companions in parallel with
// mainPSO.

#pragma mark -
#pragma mark MVKSamplerRecordSpecCache

MVKSamplerRecordSpecCache::State::~State() {
	if (mtlDevice) {
		@synchronized (mtlDevice) {
			for (uint32_t i = 0; i < kMVKMaxSamplerRecordSpecVariants; ++i) {
				if (variants[i].pso) {
					[variants[i].pso release];
					variants[i].pso = nil;
				}
			}
			for (uint32_t s = 0; s < 2u; ++s) {
				if (stages[s].mtlLibrary) {
					[stages[s].mtlLibrary release];
					stages[s].mtlLibrary = nil;
				}
				if (stages[s].baseFCValues) {
					[stages[s].baseFCValues release];
					stages[s].baseFCValues = nil;
				}
			}
			if (templateDesc) {
				[templateDesc release];
				templateDesc = nil;
			}
		}
		[mtlDevice release];
		mtlDevice = nil;
	}
}

MVKSamplerRecordSpecCache::~MVKSamplerRecordSpecCache() {
	cancel();
}

void MVKSamplerRecordSpecCache::cancel() {
	if (_state) {
		_state->cancelled.store(true, std::memory_order_release);
	}
}

uint8_t MVKSamplerRecordSpecCache::watchedSetMask() const {
	return _state ? _state->watchedSetMask : 0u;
}

uint32_t MVKSamplerRecordSpecCache::publishedEpoch() const {
	return _state ? _state->publishedEpoch.load(std::memory_order_acquire) : 0u;
}

std::unique_ptr<MVKSamplerRecordSpecCache> MVKSamplerRecordSpecCache::createCompute(
	MVKDevice* device,
	const MVKPipelineLayout* layout,
	MTLComputePipelineDescriptor* templateDesc,
	const StageInit& computeStage,
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
	bool hasShaderSubstitute,
	uint64_t hashKey) {
	StageInit emptyStage;
	return createImpl(device, layout, false, templateDesc, false,
					  computeStage, emptyStage, std::move(livePipelineCache), hasShaderSubstitute, hashKey);
}

std::unique_ptr<MVKSamplerRecordSpecCache> MVKSamplerRecordSpecCache::createGraphics(
	MVKDevice* device,
	const MVKPipelineLayout* layout,
	MTLRenderPipelineDescriptor* templateDesc,
	bool requiredPlainPSOSupportsICB,
	const StageInit& vertexStage,
	const StageInit& fragmentStage,
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
	bool hasShaderSubstitute,
	uint64_t hashKey) {
	return createImpl(device, layout, true, templateDesc, requiredPlainPSOSupportsICB,
					  vertexStage, fragmentStage, std::move(livePipelineCache), hasShaderSubstitute, hashKey);
}

std::unique_ptr<MVKSamplerRecordSpecCache> MVKSamplerRecordSpecCache::createImpl(
	MVKDevice* device,
	const MVKPipelineLayout* layout,
	bool isGraphics,
	id templateDesc,
	bool requiredPlainPSOSupportsICB,
	const StageInit& stage0,
	const StageInit& stage1,
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
	bool hasShaderSubstitute,
	uint64_t hashKey) {
	if (!device || !layout || !templateDesc || layout->hasDescriptorBuffer() || layout->hasArgEncoder()) { return nullptr; }
	const size_t setCount = layout->getDescriptorSetCount();

	const StageInit* stageInits[2] = { &stage0, &stage1 };
	MVKSmallVector<Entry, kMVKMaxSamplerRecordSpecFCs> entries;
	uint8_t watchedMask = 0u;
	bool anyUAB = false;
	bool stageHasEntries[2] = { false, false };

	for (uint8_t stIdx = 0; stIdx < (isGraphics ? 2u : 1u); ++stIdx) {
		const StageInit& si = *stageInits[stIdx];
		if (si.samplerRecordFCs.size() == 0) { continue; }
		if (!si.mtlLibrary || si.functionName.empty()) { return nullptr; }
		for (const auto& srFC : si.samplerRecordFCs) {
			if (entries.size() >= kMVKMaxSamplerRecordSpecFCs) { return nullptr; }
			if (srFC.descriptorSet >= setCount || srFC.descriptorSet >= kMVKMaxDescriptorSetCount) {
				return nullptr;
			}
			const MVKDescriptorSetLayout* dsl = layout->getEffectiveDescriptorSetLayout(srFC.descriptorSet);
			const MVKDescriptorSetLayoutSamplerInfo* sInfo = dsl ? dsl->samplerInfo() : nullptr;
			if (!sInfo) { return nullptr; }
			const MVKDescriptorSetLayoutSamplerBindingInfo* matchedBI = nullptr;
			for (const auto& bi : sInfo->bindings) {
				if (bi.binding == srFC.binding) {
					matchedBI = &bi;
					break;
				}
			}
			if (!matchedBI || matchedBI->isConstant || matchedBI->isImmutableArray || matchedBI->localRecordOffset == ~0u) {
				return nullptr;
			}
			bool isUAB = false;
			for (const MVKDescriptorBinding& db : dsl->bindings()) {
				if (db.binding == srFC.binding) {
					isUAB = mvkIsAnyFlagEnabled(db.flags,
						MVK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
						MVK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT);
					break;
				}
			}
			Entry e;
			e.stageIdx = stIdx;
			e.descriptorSet = static_cast<uint8_t>(srFC.descriptorSet);
			e.isUpdateAfterBind = isUAB;
			e.recordOffsetInSet = matchedBI->localRecordOffset;
			e.constantIdX = srFC.constantIdX;
			e.constantIdY = srFC.constantIdY;
			e.usageFlags = srFC.usageFlags;
			entries.push_back(e);
			watchedMask |= static_cast<uint8_t>(1u << srFC.descriptorSet);
			anyUAB |= isUAB;
			stageHasEntries[stIdx] = true;
		}
	}

	if (entries.empty()) { return nullptr; }

	auto st = std::make_shared<State>();
	st->device = device;
	st->mtlDevice = [device->getPhysicalDevice()->getMTLDevice() retain];
	st->livePipelineCache = std::move(livePipelineCache);
	st->hashKey = hashKey;
	st->isGraphics = isGraphics;
	st->requiredPlainPSOSupportsICB = requiredPlainPSOSupportsICB;
	st->hasShaderSubstitute = hasShaderSubstitute;
	st->hasAnyUpdateAfterBind = anyUAB;
	st->watchedSetMask = watchedMask;
	st->entries = std::move(entries);

	if (isGraphics) {
		MTLRenderPipelineDescriptor* descCopy = [(MTLRenderPipelineDescriptor*)templateDesc copy];
		if (!descCopy) { return nullptr; }
		descCopy.binaryArchives = nil;
		st->templateDesc = descCopy;
	} else {
		MTLComputePipelineDescriptor* descCopy = [(MTLComputePipelineDescriptor*)templateDesc copy];
		if (!descCopy) { return nullptr; }
		descCopy.binaryArchives = nil;
		st->templateDesc = descCopy;
	}

	for (uint8_t stIdx = 0; stIdx < (isGraphics ? 2u : 1u); ++stIdx) {
		if (!stageHasEntries[stIdx]) { continue; }
		const StageInit& si = *stageInits[stIdx];
		st->stages[stIdx].hasEntries = true;
		st->stages[stIdx].mtlLibrary = [si.mtlLibrary retain];
		st->stages[stIdx].baseFCValues = si.baseFCValues ? [si.baseFCValues copy] : [MTLFunctionConstantValues new];
		st->stages[stIdx].functionName = si.functionName;
	}

	return std::unique_ptr<MVKSamplerRecordSpecCache>(new MVKSamplerRecordSpecCache(std::move(st)));
}

bool MVKSamplerRecordSpecCache::extractKey(const State& st,
										   MVKArrayRef<MVKDescriptorSet* const> vkDescSets,
										   MVKSamplerRecordSpecKey& outKey,
										   const MVKDescriptorSetSamplerRecords* (&outSrPtrs)[kMVKMaxDescriptorSetCount],
										   uint64_t (&outRevisions)[kMVKMaxDescriptorSetCount]) {
	outKey.count = static_cast<uint8_t>(st.entries.size());
	uint32_t cachedVarCounts[kMVKMaxDescriptorSetCount] = {};
	uint8_t m = st.watchedSetMask;
	while (m) {
		uint32_t s = static_cast<uint32_t>(__builtin_ctz(m));
		m &= static_cast<uint8_t>(m - 1u);
		const MVKDescriptorSet* ds = (s < vkDescSets.size()) ? vkDescSets[s] : nullptr;
		if (!ds || !ds->layout || ds->layout->isDescriptorBuffer() || ds->layout->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
			return false;
		}
		cachedVarCounts[s] = ds->layout->dynamicSamplerRecordCount(ds->variableDescriptorCount);
		const MVKDescriptorSetSamplerRecords* sr = ds->getColdRecords();
		outSrPtrs[s] = sr;
		outRevisions[s] = sr ? sr->recordRevision.load(std::memory_order_acquire) : 0u;
	}
	for (uint8_t i = 0; i < outKey.count; ++i) {
		const Entry& e = st.entries[i];
		if (e.recordOffsetInSet >= cachedVarCounts[e.descriptorSet]) {
			return false;
		}
		MVKSamplerRecord rawRec{ 0u, 0u };
		const MVKDescriptorSetSamplerRecords* sr = outSrPtrs[e.descriptorSet];
		if (sr && sr->records && e.recordOffsetInSet < sr->recordCount) {
			rawRec = sr->loadRecord(e.recordOffsetInSet, std::memory_order_acquire);
		}
		outKey.records[i] = mvkCanonicalizeSamplerRecordForFC(rawRec, e.usageFlags);
	}
	return true;
}

id MVKSamplerRecordSpecCache::compileVariantAsync(const State& st,
												  uint32_t claimIdx,
												  MVKSamplerReductionCompileSink* sink,
												  MVKDeferredCompileDiagnostics& deferredDiag,
												  bool& outArchiveHit) {
	outArchiveHit = false;
	const MVKSamplerRecordSpecKey& key = st.variants[claimIdx].key;
	MVKBinaryArchiveSnapshot binArchSnap = mvkSnapshotLiveBinaryArchive(
		st.livePipelineCache, nullptr, st.hasShaderSubstitute, deferredDiag, sink);

	id<MTLFunction> specFns[2] = { nil, nil };
	auto releaseSpecFns = [&]() {
		if (specFns[0] || specFns[1]) {
			@synchronized (st.mtlDevice) {
				if (specFns[0]) { [specFns[0] release]; specFns[0] = nil; }
				if (specFns[1]) { [specFns[1] release]; specFns[1] = nil; }
			}
		}
	};

	for (uint8_t stIdx = 0; stIdx < (st.isGraphics ? 2u : 1u); ++stIdx) {
		const StageTemplate& stTmpl = st.stages[stIdx];
		if (!stTmpl.hasEntries) { continue; }
		MTLFunctionConstantValues* fcVals = [stTmpl.baseFCValues copy];
		if (!fcVals) {
			releaseSpecFns();
			return nil;
		}
		for (uint8_t eIdx = 0; eIdx < key.count; ++eIdx) {
			const Entry& e = st.entries[eIdx];
			if (e.stageIdx != stIdx) { continue; }
			uint32_t wx = key.records[eIdx].x;
			uint32_t wy = key.records[eIdx].y;
			[fcVals setConstantValue: &wx type: MTLDataTypeUInt atIndex: e.constantIdX];
			[fcVals setConstantValue: &wy type: MTLDataTypeUInt atIndex: e.constantIdY];
		}
		NSString* fnName = @(stTmpl.functionName.c_str());
		MVKFunctionSpecializer* fs = new MVKFunctionSpecializer(sink);
		specFns[stIdx] = fs->newMTLFunction(stTmpl.mtlLibrary, fnName, fcVals, &deferredDiag); // +1 retained
		fs->destroy();
		[fcVals release];
		if (!specFns[stIdx]) {
			releaseSpecFns();
			return nil;
		}
	}

	MVKBinaryArchiveLookupSet lookup;
	if (!st.hasShaderSubstitute) {
		lookup.appSnap = std::move(binArchSnap);
		lookup.devCache = st.device ? st.device->getPersistentBinaryArchiveCache() : nullptr;
		lookup.domain = MVKPersistDomain::General;
	}
	const MVKBinaryArchiveLookupSet* pLookup = (!st.hasShaderSubstitute && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;

	id compiledPSO = nil;
	if (!st.isGraphics) {
		MTLComputePipelineDescriptor* descCopy = [(MTLComputePipelineDescriptor*)st.templateDesc copy];
		if (descCopy) {
			descCopy.computeFunction = specFns[0];
			descCopy.binaryArchives = nil;
			uint32_t hitMask = kMVKArchiveHitNone;
			uint64_t devSnapEpoch = 0;
			MVKDeferredCompileDiagnostics plcDiag;
			MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(sink);
			plc->beginAsyncMTLComputePipelineState(descCopy, pLookup, &devSnapEpoch);
			compiledPSO = plc->awaitMTLComputePipelineState(plcDiag, &hitMask); // +1 retained
			plc->destroy();
			deferredDiag.appendFrom(plcDiag);
			outArchiveHit = (hitMask != kMVKArchiveHitNone);
			if (compiledPSO && !st.hasShaderSubstitute) {
				if ((hitMask & kMVKArchiveHitApp) == 0 && lookup.appSnap) {
					mvkCommitLiveBinaryArchiveAdd(st.mtlDevice, descCopy, lookup.appSnap, st.livePipelineCache, nullptr, deferredDiag, sink);
				}
				if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
					lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, descCopy, devSnapEpoch);
				}
			}
			@synchronized (st.mtlDevice) {
				[descCopy release];
			}
		}
	} else {
		MTLRenderPipelineDescriptor* descCopy = [(MTLRenderPipelineDescriptor*)st.templateDesc copy];
		if (descCopy) {
			if (specFns[0]) { descCopy.vertexFunction = specFns[0]; }
			if (specFns[1]) { descCopy.fragmentFunction = specFns[1]; }
			descCopy.supportIndirectCommandBuffers = st.requiredPlainPSOSupportsICB ? YES : NO;
			descCopy.binaryArchives = nil;
			uint32_t hitMask = kMVKArchiveHitNone;
			uint64_t devSnapEpoch = 0;
			MVKDeferredCompileDiagnostics plcDiag;
			MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(sink);
			plc->beginAsyncMTLRenderPipelineState(descCopy, pLookup, /*suppressOccupancyObs=*/true, &devSnapEpoch);
			compiledPSO = plc->awaitMTLRenderPipelineState(plcDiag, &hitMask); // +1 retained
			plc->destroy();
			deferredDiag.appendFrom(plcDiag);
			outArchiveHit = (hitMask != kMVKArchiveHitNone);
			// Graphics ICB parity guard: never retry with supportIndirectCommandBuffers = NO;
			// returning nil marks this slot kFailed so callers stay on the ICB-capable fallbackPSO.
			if (compiledPSO && !st.hasShaderSubstitute) {
				if ((hitMask & kMVKArchiveHitApp) == 0 && lookup.appSnap) {
					mvkCommitLiveBinaryArchiveAdd(st.mtlDevice, descCopy, lookup.appSnap, st.livePipelineCache, nullptr, deferredDiag, sink);
				}
				if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
					lookup.devCache->enqueueRecordRender(MVKPersistDomain::General, descCopy, devSnapEpoch);
				}
			}
			@synchronized (st.mtlDevice) {
				[descCopy release];
			}
		}
	}

	lookup.appSnap.release();
	releaseSpecFns();
	return compiledPSO;
}

id MVKSamplerRecordSpecCache::resolveState(const MVKSamplerRecordSpecKey& key,
										   id fallbackPSO) {
	State* stPtr = _state.get();
	if (!stPtr) { return fallbackPSO; }
	State& st = *stPtr;

	// Tier 0: lock-free fast-path check of last ready variant.
	int32_t fastIdx = st.fastVariantIdx.load(std::memory_order_acquire);
	if (fastIdx >= 0 && fastIdx < static_cast<int32_t>(kMVKMaxSamplerRecordSpecVariants)) {
		const VariantSlot& vs = st.variants[fastIdx];
		if (vs.state.load(std::memory_order_acquire) == VariantSlot::kReady && vs.key == key) {
			return vs.pso;
		}
	}

	// Tier 1: lock-free scan of all ready variants.
	for (uint32_t i = 0; i < kMVKMaxSamplerRecordSpecVariants; ++i) {
		const VariantSlot& vs = st.variants[i];
		if (vs.state.load(std::memory_order_acquire) == VariantSlot::kReady && vs.key == key) {
			st.fastVariantIdx.store(static_cast<int32_t>(i), std::memory_order_release);
			return vs.pso;
		}
	}

	// Tier 2: claim a fresh variant slot under leaf st.lock (never waits).
	uint32_t claimIdx = kMVKMaxSamplerRecordSpecVariants;
	{
		std::lock_guard<std::mutex> lk(st.lock);
		if (st.cancelled.load(std::memory_order_acquire)) {
			return fallbackPSO;
		}
		for (uint32_t i = 0; i < st.claimedCount; ++i) {
			if (st.variants[i].key == key) {
				if (st.variants[i].state.load(std::memory_order_acquire) == VariantSlot::kReady) {
					st.fastVariantIdx.store(static_cast<int32_t>(i), std::memory_order_release);
					return st.variants[i].pso;
				}
				return fallbackPSO;
			}
		}
		if (st.claimedCount >= kMVKMaxSamplerRecordSpecVariants) {
			return fallbackPSO;
		}
		claimIdx = st.claimedCount++;
		st.variants[claimIdx].key = key;
		st.variants[claimIdx].state.store(VariantSlot::kCompiling, std::memory_order_release);
	}

	// Tier 3: uniform zero-hitch async specialization on dedicated overcommit serial pool.
	MVKDevice* dev = st.device;
	dev->beginAsyncCompletion();
	auto* stateBox = new std::shared_ptr<State>(_state);
	dispatch_async(mvkGetSamplerSpecAsyncQueue(st.hashKey ^ static_cast<uint64_t>(claimIdx)), ^{
		struct EndAsyncGuard {
			MVKDevice* d;
			~EndAsyncGuard() { d->endAsyncCompletion(); }
		} endGuard{dev};
		std::shared_ptr<State> localState = std::move(*stateBox);
		delete stateBox;
		@autoreleasepool {
			MVKSamplerReductionCompileSink* sink = new MVKSamplerReductionCompileSink(dev);
			MVKDeferredCompileDiagnostics deferredDiag;
			bool publishedReady = false;
			bool archiveHit = false;
			if (!localState->cancelled.load(std::memory_order_acquire)) {
				id compiledPSO = compileVariantAsync(*localState, claimIdx, sink, deferredDiag, archiveHit);
				bool discard = false;
				{
					std::lock_guard<std::mutex> lk(localState->lock);
					if (compiledPSO && !localState->cancelled.load(std::memory_order_acquire)) {
						localState->variants[claimIdx].pso = compiledPSO;
						localState->variants[claimIdx].state.store(VariantSlot::kReady, std::memory_order_release);
						localState->fastVariantIdx.store(static_cast<int32_t>(claimIdx), std::memory_order_release);
						localState->publishedEpoch.fetch_add(1u, std::memory_order_release);
						publishedReady = true;
					} else {
						discard = (compiledPSO != nil);
						localState->variants[claimIdx].state.store(VariantSlot::kFailed, std::memory_order_release);
					}
				}
				if (discard) {
					@synchronized (localState->mtlDevice) {
						[compiledPSO release];
					}
				}
			}
			// Background specialization is non-blocking (0.00 ms caller stall): suppress Y stall
			// records so async jobs never pollute in_play_Y, while preserving deferredDiag.entries.
			deferredDiag.compileObs.clear();
			deferredDiag.emit();
			if (!localState->cancelled.load(std::memory_order_acquire)) {
				char obsLine[128];
				snprintf(obsLine, sizeof(obsLine), "FCSPEC kind=%s variant=%u ready=%u archive_hit=%u",
						 localState->isGraphics ? "graphics" : "compute",
						 claimIdx, publishedReady ? 1u : 0u, archiveHit ? 1u : 0u);
				mvkRecordSamplerObsLine(obsLine);
			}
			sink->destroy();
		}
	});
	return fallbackPSO;
}

id MVKSamplerRecordSpecCache::resolveMemoized(MVKSamplerRecordSpecMemo& memo,
											  id fallbackPSO,
											  const MVKCommandEncoder& mvkEncoder,
											  MVKArrayRef<MVKDescriptorSet* const> vkDescSets) {
	const State* stPtr = _state.get();
	if (!stPtr || !fallbackPSO) { return fallbackPSO; }
	const State& st = *stPtr;

	if (st.hasAnyUpdateAfterBind && mvkEncoder.isPrefillingCommandBuffer()) {
		memo.allowFastHit = false;
		memo.skipSetCheckOnFastHit = false;
		return fallbackPSO;
	}

	const uint32_t curEpoch = st.publishedEpoch.load(std::memory_order_acquire);
	const uint8_t mask = st.watchedSetMask;
	const bool allowMemo = !mvkEncoder.samplerTestNoRevisionCache();
	const bool canSkipSetCheck = (!st.hasAnyUpdateAfterBind && !mvkEncoder.isPrefillingCommandBuffer());
	if (allowMemo &&
		memo.specCache == this &&
		memo.fallbackPSO == fallbackPSO &&
		memo.publishedEpoch == curEpoch &&
		memo.watchedSetMask == mask) {
		bool match = true;
		const MVKDescriptorSetSamplerRecords* matchedSrPtrs[kMVKMaxDescriptorSetCount] = {};
		uint8_t m = mask;
		while (m) {
			uint32_t s = static_cast<uint32_t>(__builtin_ctz(m));
			m &= static_cast<uint8_t>(m - 1u);
			const MVKDescriptorSet* ds = (s < vkDescSets.size()) ? vkDescSets[s] : nullptr;
			if (ds != memo.sets[s]) { match = false; break; }
			uint64_t rev = 0u;
			const MVKDescriptorSetSamplerRecords* sr = nullptr;
			if (ds) {
				sr = ds->getColdRecords();
				if (sr) {
					rev = sr->recordRevision.load(std::memory_order_acquire);
				}
			}
			matchedSrPtrs[s] = sr;
			if (rev != memo.revisions[s]) { match = false; break; }
		}
		if (match) {
			memo.publishedEpochPtr = &st.publishedEpoch;
			m = mask;
			while (m) {
				uint32_t s = static_cast<uint32_t>(__builtin_ctz(m));
				m &= static_cast<uint8_t>(m - 1u);
				memo.srPtrs[s] = matchedSrPtrs[s];
			}
			memo.allowFastHit = true;
			memo.skipSetCheckOnFastHit = canSkipSetCheck;
			return memo.resolvedPSO;
		}
	}

	MVKSamplerRecordSpecKey key;
	const MVKDescriptorSetSamplerRecords* curSrPtrs[kMVKMaxDescriptorSetCount] = {};
	uint64_t curRevisions[kMVKMaxDescriptorSetCount] = {};
	if (!extractKey(st, vkDescSets, key, curSrPtrs, curRevisions)) {
		memo.allowFastHit = false;
		memo.skipSetCheckOnFastHit = false;
		return fallbackPSO;
	}

	id resolved = resolveState(key, fallbackPSO);
	if (allowMemo) {
		memo.specCache = this;
		memo.fallbackPSO = fallbackPSO;
		memo.resolvedPSO = resolved;
		memo.publishedEpochPtr = &st.publishedEpoch;
		memo.publishedEpoch = curEpoch;
		memo.watchedSetMask = mask;
		uint8_t m = mask;
		while (m) {
			uint32_t s = static_cast<uint32_t>(__builtin_ctz(m));
			m &= static_cast<uint8_t>(m - 1u);
			memo.sets[s] = (s < vkDescSets.size()) ? vkDescSets[s] : nullptr;
			memo.srPtrs[s] = curSrPtrs[s];
			memo.revisions[s] = curRevisions[s];
		}
		memo.allowFastHit = true;
		memo.skipSetCheckOnFastHit = canSkipSetCheck;
	} else {
		memo.allowFastHit = false;
		memo.skipSetCheckOnFastHit = false;
	}
	return resolved;
}

id<MTLComputePipelineState> MVKSamplerRecordSpecCache::resolveComputeMemoized(
	MVKSamplerRecordSpecMemo& memo,
	id<MTLComputePipelineState> fallbackPSO,
	const MVKCommandEncoder& mvkEncoder,
	MVKArrayRef<MVKDescriptorSet* const> vkDescSets) {
	return (id<MTLComputePipelineState>)resolveMemoized(memo, fallbackPSO, mvkEncoder, vkDescSets);
}

id<MTLRenderPipelineState> MVKSamplerRecordSpecCache::resolveRenderMemoized(
	MVKSamplerRecordSpecMemo& memo,
	id<MTLRenderPipelineState> fallbackPSO,
	const MVKCommandEncoder& mvkEncoder,
	MVKArrayRef<MVKDescriptorSet* const> vkDescSets) {
	return (id<MTLRenderPipelineState>)resolveMemoized(memo, fallbackPSO, mvkEncoder, vkDescSets);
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
	if (mode >= 3u) { return nil; }
	uint8_t cur = _state[mode].load(std::memory_order_acquire);
	if (cur == kReady) {
		return _publishedPSOs[mode].load(std::memory_order_relaxed);
	}
	if (cur == kFailed || mode != 1u || !device) {
		return nil;
	}

	uint8_t expected = kUncompiled;
	if (_state[1].compare_exchange_strong(expected, kCompiling, std::memory_order_acq_rel)) {
		id<MTLComputePipelineState> compiledPSO = nil;
		@autoreleasepool {
			MTLComputePipelineDescriptor* descCopy = nil;
			std::shared_ptr<MVKLivePipelineCacheHandle> liveCache;
			bool hasSub = false;
			{
				std::lock_guard<std::mutex> lk(_waitLock);
				if (_lazyDesc16) {
					descCopy = [_lazyDesc16 copy];
					liveCache = _livePipelineCache;
					hasSub = _hasShaderSubstitute;
				}
			}

			MVKDeferredCompileDiagnostics deferredDiag;
			id<MTLDevice> mtlDev = device ? device->getPhysicalDevice()->getMTLDevice() : nil;
			MVKSamplerReductionCompileSink* sink = (descCopy && mtlDev) ? new MVKSamplerReductionCompileSink(device) : nullptr;
			if (descCopy && sink) {
				MVKBinaryArchiveLookupSet lookup;
				if (!hasSub) {
					if (liveCache) {
						std::shared_lock<std::shared_mutex> cacheLock(liveCache->lock);
						if (MVKPipelineCache* livePC = liveCache->cache) {
							lookup.appSnap = livePC->snapshotMTLBinaryArchive(deferredDiag, sink);
						}
					}
					lookup.devCache = device->getPersistentBinaryArchiveCache();
					lookup.domain = MVKPersistDomain::General;
				}
				const MVKBinaryArchiveLookupSet* pLookup = (!hasSub && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;

				MVKDeferredCompileDiagnostics plcDiag;
				uint32_t hitMask = kMVKArchiveHitNone;
				uint64_t devSnapEpoch = 0;
				MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(sink, "Vertex stage pipeline for tessellation");
				plc->beginAsyncMTLComputePipelineState(descCopy, pLookup, &devSnapEpoch);
				compiledPSO = plc->awaitMTLComputePipelineState(plcDiag, &hitMask);	// retained
				plc->destroy();
				deferredDiag.appendFrom(plcDiag);

				if (compiledPSO && !hasSub) {
					if (lookup.appSnap && (hitMask & kMVKArchiveHitApp) == 0) {
						mvkCommitLiveBinaryArchiveAdd(mtlDev, descCopy, lookup.appSnap, liveCache, nullptr, deferredDiag, sink);
					}
					if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
						lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, descCopy, devSnapEpoch);
					}
				}
				lookup.appSnap.release();
				@synchronized (mtlDev) {
					[descCopy release];
				}
			} else if (descCopy) {
				if (mtlDev) {
					@synchronized (mtlDev) {
						[descCopy release];
					}
				} else {
					[descCopy release];
				}
			}

			MTLComputePipelineDescriptor* oldDesc = nil;
			{
				std::lock_guard<std::mutex> lk(_waitLock);
				_psos[1] = compiledPSO;
				_publishedPSOs[1].store(compiledPSO, std::memory_order_relaxed);
				_state[1].store(compiledPSO ? kReady : kFailed, std::memory_order_release);
				oldDesc = _lazyDesc16;
				_lazyDesc16 = nil;
				_livePipelineCache.reset();
			}
			_waitCV.notify_all();

			if (oldDesc) {
				if (mtlDev) {
					@synchronized (mtlDev) {
						[oldDesc release];
					}
				} else {
					[oldDesc release];
				}
			}
			deferredDiag.emit();
			if (sink) { sink->destroy(); }
		}
		return compiledPSO;
	}

	std::unique_lock<std::mutex> waitLk(_waitLock);
	_waitCV.wait(waitLk, [&] {
		uint8_t s = _state[1].load(std::memory_order_acquire);
		return s == kReady || s == kFailed;
	});
	return (_state[1].load(std::memory_order_acquire) == kReady)
		? _publishedPSOs[1].load(std::memory_order_relaxed)
		: nil;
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
		// Mesh PSO ICB fallback: retry once
		// without supportIndirectCommandBuffers when an ICB-incompatible fragment shader makes the
		// compile fail, clear _meshPSOSupportsICB so the indirect-count path falls back to non-ICB
		// execution for this PSO, and clear the spurious config-result error on a successful retry.
		VkResult preCompileResult = getConfigurationResult();
		const bool failOnCompile = !ctx.isTwinCompile && shouldFailOnPipelineCompileRequired();
		const bool hasSubst = hasShaderSubstitute();
		MVKDeferredCompileDiagnostics deferredDiag;
		MVKSamplerReductionCompileSink* localSink = ctx.isTwinCompile ? new MVKSamplerReductionCompileSink(_device) : nullptr;
		MVKVulkanAPIDeviceObject* mainOwner = localSink ? static_cast<MVKVulkanAPIDeviceObject*>(localSink) : static_cast<MVKVulkanAPIDeviceObject*>(this);
		MVKBinaryArchiveLookupSet lookup;
		if (!hasSubst) {
			if (!ctx.isTwinCompile && _pipelineCache) {
				lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
			} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
				std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
				if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
					lookup.appSnap = livePC->snapshotMTLBinaryArchive(deferredDiag, mainOwner);
				}
			}
			lookup.devCache = _device->getPersistentBinaryArchiveCache();
			lookup.domain = MVKPersistDomain::General;
			lookup.failOnCompileRequired = failOnCompile;
			lookup.directMSLLibraryWithoutAppCache = (!ctx.isTwinCompile && _pipelineCache == nullptr) && mvkGraphicsCtxHasDirectMSLLibrary(ctx);
		}

		bool wantSlabCompanion = isMeshShaderPipeline() && !hasTaskStage() &&
								 ctx.meshSlabCompanionDesc && ctx.meshSlabMTLFunction &&
								 ctx.meshSlabEmitsDispatch && !mvkMeshTestNoSlabCompanion();
		bool wantICBCompanion = isMeshShaderPipeline() && !hasTaskStage() &&
								ctx.meshSlabCompanionDesc && ctx.meshSlabMTLFunction &&
								ctx.meshSlabEmitsDispatch && ctx.meshPSOSupportsICB &&
								(!_device->disableIndirectCountICB() || mvkICBTestForceEligible(1)) &&
								!mvkICBTestNoMeshOnlySlab();
		bool icbCompanionBlockedBeforeCompile = false;
		id<MTLFunction> slabStub = wantSlabCompanion ? getDevice()->getCommandResourceFactory()->newMeshSlabObjectStubFunction() : nil;
		if (!slabStub) { wantSlabCompanion = false; }
		id<MTLFunction> icbStub = wantICBCompanion ? getDevice()->getCommandResourceFactory()->newMeshICBObjectStubFunction() : nil;
		if (wantICBCompanion && !icbStub) {
			wantICBCompanion = false;
			icbCompanionBlockedBeforeCompile = true;
		}

		MTLMeshRenderPipelineDescriptor* slabDesc = nil;
		MTLMeshRenderPipelineDescriptor* icbDesc = nil;
		if (wantSlabCompanion) {
			slabDesc = [ctx.meshSlabCompanionDesc copy];
			slabDesc.objectFunction = slabStub;
			slabDesc.meshFunction = ctx.meshSlabMTLFunction;
		}
		if (wantICBCompanion) {
			if (@available(macOS 14.0, iOS 17.0, tvOS 18.1, visionOS 2.1, *)) {
				icbDesc = [ctx.meshSlabCompanionDesc copy];
				icbDesc.objectFunction = icbStub;
				icbDesc.meshFunction = ctx.meshSlabMTLFunction;
				icbDesc.payloadMemoryLength = 32;
				icbDesc.maxTotalThreadsPerObjectThreadgroup = 1;
				icbDesc.maxTotalThreadgroupsPerMeshGrid = 1;
				icbDesc.supportIndirectCommandBuffers = YES;
			} else {
				wantICBCompanion = false;
				icbCompanionBlockedBeforeCompile = true;
			}
		}

		MVKSamplerReductionCompileSink* compSink = (wantSlabCompanion || wantICBCompanion) ? new MVKSamplerReductionCompileSink(_device) : nullptr;

		const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
		const bool useParallelAppProbe = ((wantSlabCompanion && slabDesc) || (wantICBCompanion && icbDesc)) &&
										 !(!ctx.isTwinCompile && _pipelineCache && _pipelineCache->isExternallySynchronized());
		uint64_t mainEpoch = 0, slabEpoch = 0, icbEpoch = 0;
		MVKRenderPipelineCompiler* mainPLC = new MVKRenderPipelineCompiler(mainOwner);
		mainPLC->beginAsyncMTLRenderPipelineState(plDesc, pLookup, /*suppressOccupancyObs=*/false, &mainEpoch, useParallelAppProbe);

		MVKRenderPipelineCompiler* slabPLC = nullptr;
		if (wantSlabCompanion && slabDesc) {
			slabPLC = new MVKRenderPipelineCompiler(compSink);
			slabPLC->beginAsyncMTLRenderPipelineState(slabDesc, pLookup, /*suppressOccupancyObs=*/true, &slabEpoch, useParallelAppProbe);
		}
		MVKRenderPipelineCompiler* icbPLC = nullptr;
		if (wantICBCompanion && icbDesc) {
			icbPLC = new MVKRenderPipelineCompiler(compSink);
			icbPLC->beginAsyncMTLRenderPipelineState(icbDesc, pLookup, /*suppressOccupancyObs=*/true, &icbEpoch, useParallelAppProbe);
		}

		// Local stubs have been retained by slabDesc/icbDesc; keep slabDesc/icbDesc alive until
		// post-compile binary archive insertion completes, then release under @synchronized(mtlDev).
		if (slabStub || icbStub) {
			@synchronized (getMTLDevice()) {
				[slabStub release];
				[icbStub release];
			}
		}

		MVKDeferredCompileDiagnostics mainDiag;
		MVKDeferredCompileDiagnostics retryDiag;
		MVKDeferredCompileDiagnostics slabDiag;
		MVKDeferredCompileDiagnostics icbDiag;
		uint32_t mainHitMask = kMVKArchiveHitNone, slabHitMask = kMVKArchiveHitNone, icbHitMask = kMVKArchiveHitNone;
		std::string mainArchWarn, slabArchWarn, icbArchWarn;

		plState = mainPLC->awaitMTLRenderPipelineState(mainDiag, &mainHitMask, &mainEpoch);	// retained
		mainPLC->destroy();
		if (slabPLC) {
			ctx.meshSlabCompanionPSO = slabPLC->awaitMTLRenderPipelineState(slabDiag, &slabHitMask, &slabEpoch);	// retained
			slabPLC->destroy();
		}
		if (icbPLC) {
			ctx.meshICBCompanionPSO = icbPLC->awaitMTLRenderPipelineState(icbDiag, &icbHitMask, &icbEpoch);	// retained
			icbPLC->destroy();
		}

#if MVK_ENABLE_TEST_KNOBS
		if (plState && plDesc.supportIndirectCommandBuffers && mvkICBTestForcePSOFail()) {	// ICB retry arm-enabling knob
			@synchronized (getMTLDevice()) {
				[plState release];
			}
			plState = nil;
			if (!ctx.isTwinCompile) {
				setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
				mainDiag.recordDiagnostic(this, false,
										  "MVK_ICB_TEST_FORCE_PSO_FAIL: forced ICB-capable mesh PSO compile failure.");
			}
		}
#endif

		bool droppedICBForRetry = false;
		if ( !plState && plDesc.supportIndirectCommandBuffers && !mvkICBTestNoICBRetry() ) {
			if (ctx.meshICBCompanionPSO) {
				@synchronized (getMTLDevice()) {
					[ctx.meshICBCompanionPSO release];
				}
				ctx.meshICBCompanionPSO = nil;
			}
			ctx.meshICBCompanionState = 0;
			droppedICBForRetry = true;

			plDesc.supportIndirectCommandBuffers = NO;
			plDesc.binaryArchives = nil;
			ctx.meshPSOSupportsICB = false;
			mainHitMask = kMVKArchiveHitNone;
			mainEpoch = 0;
			MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(mainOwner);
			plcRetry->beginAsyncMTLRenderPipelineState(plDesc, pLookup, /*suppressOccupancyObs=*/false, &mainEpoch);
			plState = plcRetry->awaitMTLRenderPipelineState(retryDiag, &mainHitMask);	// retained
			plcRetry->destroy();
			if (!ctx.isTwinCompile && plState && preCompileResult == VK_SUCCESS && !mvkICBTestNoClearCfgResult()) {
				clearConfigurationResult();
			}
		}

		if (wantSlabCompanion) {
			ctx.meshSlabCompanionTried = true;
		} else if (isMeshShaderPipeline() && !hasTaskStage() && mvkMeshTestNoSlabCompanion()) {
			ctx.meshSlabCompanionTried = true;
		}
		if (!droppedICBForRetry && ctx.meshPSOSupportsICB) {
			if (wantICBCompanion) {
				ctx.meshICBCompanionState = (ctx.meshICBCompanionPSO != nil) ? 1u : 2u;
			} else if (icbCompanionBlockedBeforeCompile) {
				ctx.meshICBCompanionState = 2u;
			} else if (isMeshShaderPipeline() && !hasTaskStage() && !ctx.meshSlabEmitsDispatch) {
				ctx.meshICBCompanionState = 1u;
			}
		}

		// Populate MTLBinaryArchive strictly outside _shaderCacheLock / liveCache->lock.
		// Non-EXTERNALLY_SYNCHRONIZED caches offload addMesh* asynchronously onto per-cache
		// serial overcommit _archiveAddQueue (Branch B); EXTERNALLY_SYNCHRONIZED caches
		// and fault-injection runs execute inline under leaf lookup.appSnap.gate->ioLock.
		bool needMainArch = (plState && (mainHitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
		bool needSlabArch = (ctx.meshSlabCompanionPSO && slabDesc && (slabHitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
		bool needICBArch  = (!droppedICBForRetry && ctx.meshICBCompanionPSO && icbDesc && (icbHitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
		bool ranInlineArch = false;
		if (lookup.appSnap && (needMainArch || needSlabArch || needICBArch)) {
			auto tryDispatchAll = [&](MVKPipelineCache* pc) {
				if (needMainArch && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), plDesc, lookup.appSnap))   { needMainArch = false; }
				if (needSlabArch && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), slabDesc, lookup.appSnap)) { needSlabArch = false; }
				if (needICBArch  && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), icbDesc, lookup.appSnap))  { needICBArch  = false; }
			};
			if (!ctx.isTwinCompile && _pipelineCache) {
				tryDispatchAll(_pipelineCache);
			} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
				std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
				if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
					tryDispatchAll(livePC);
				} else {
					needMainArch = needSlabArch = needICBArch = false;	// cache destroyed mid-compile
				}
			}
			if (needMainArch) { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledMeshDescriptor(getMTLDevice(), plDesc, lookup.appSnap, mainArchWarn); ranInlineArch = true; }
			if (needSlabArch) { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledMeshDescriptor(getMTLDevice(), slabDesc, lookup.appSnap, slabArchWarn); ranInlineArch = true; }
			if (needICBArch)  { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledMeshDescriptor(getMTLDevice(), icbDesc, lookup.appSnap, icbArchWarn); ranInlineArch = true; }
		}

		if (lookup.devCache && !hasSubst && !failOnCompile && !mvkPipeCacheTestFailGeneralAdd()) {
			if (plState && mainHitMask == kMVKArchiveHitNone) {
				lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, plDesc, mainEpoch);
			}
			if (ctx.meshSlabCompanionPSO && slabDesc && slabHitMask == kMVKArchiveHitNone) {
				lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, slabDesc, slabEpoch);
			}
			if (!droppedICBForRetry && ctx.meshICBCompanionPSO && icbDesc && icbHitMask == kMVKArchiveHitNone) {
				lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, icbDesc, icbEpoch);
			}
		}

		if (slabDesc || icbDesc) {
			@synchronized (getMTLDevice()) {
				[slabDesc release];
				[icbDesc release];
			}
		}

		std::string archWarn;
		if (!mainArchWarn.empty()) { archWarn = std::move(mainArchWarn); }
		else if (!slabArchWarn.empty()) { archWarn = std::move(slabArchWarn); }
		else if (!droppedICBForRetry && !icbArchWarn.empty()) { archWarn = std::move(icbArchWarn); }

		if (lookup.appSnap) {
			if (ranInlineArch || !archWarn.empty()) {
				if (!ctx.isTwinCompile && _pipelineCache) {
					if (ranInlineArch) { _pipelineCache->commitMTLBinaryArchiveAdd(); }
					if (!archWarn.empty()) { deferredDiag.recordWarning(_pipelineCache, std::move(archWarn)); }
				} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
					std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
					if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
						if (ranInlineArch) { livePC->commitMTLBinaryArchiveAdd(); }
						if (!archWarn.empty()) { deferredDiag.recordWarning(mainOwner, std::move(archWarn)); }
					}
				}
			}
			lookup.appSnap.release();
		}

		deferredDiag.appendFrom(mainDiag);
		deferredDiag.appendFrom(retryDiag);
		deferredDiag.appendFrom(slabDiag);
		if (!droppedICBForRetry) {
			deferredDiag.appendFrom(icbDiag);
		}
		deferredDiag.emit();

		if (compSink) { compSink->destroy(); }
		if (localSink) { localSink->destroy(); }
		if ( !plState ) { ctx.hasValidPSOs = false; }
	}
	return plState;
}

// Overlapped GS Metal PSO wave — dispatches mainMeshPSO (meshPLDesc),
// feeder[0] (None), and feeder[2] (UInt32) concurrently on getMVKCompileInitQueue() with a single
// < 1 us unlocked MTLBinaryArchive snapshot, while deferring feeder[1] (UInt16) into ctx.lazyFeederDesc16
// for lock-dropped single-flight draw-time compilation in MVKLazyFeederSlotBank.
void MVKGraphicsPipeline::compileGSOverlappedFeederAndMesh(MTLComputePipelineDescriptor* feederPLDesc,
														   MVKMTLFunction* pVtxFunctions,
														   VkPipelineCreationFeedback* pVertexFB,
														   MTLMeshRenderPipelineDescriptor* meshPLDesc,
														   MVKGraphicsCompileContext& ctx) {
	uint64_t startTime = pVertexFB ? mvkGetTimestamp() : 0;
	VkResult preCompileResult = getConfigurationResult();

	feederPLDesc.computeFunction = pVtxFunctions[0].getMTLFunction();

	MTLComputePipelineDescriptor* vtxPLDesc16 = [feederPLDesc copy];		// temp retained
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

	MVKDeferredCompileDiagnostics deferredDiag;
	MVKSamplerReductionCompileSink* localSink = ctx.isTwinCompile ? new MVKSamplerReductionCompileSink(_device) : nullptr;
	MVKVulkanAPIDeviceObject* mainOwner = localSink ? static_cast<MVKVulkanAPIDeviceObject*>(localSink) : static_cast<MVKVulkanAPIDeviceObject*>(this);
	MVKSamplerReductionCompileSink* f0Sink = new MVKSamplerReductionCompileSink(_device);
	MVKSamplerReductionCompileSink* f32Sink = new MVKSamplerReductionCompileSink(_device);

	const bool failOnCompile = !ctx.isTwinCompile && shouldFailOnPipelineCompileRequired();
	const bool hasSubst = hasShaderSubstitute();
	MVKBinaryArchiveLookupSet lookup;
	if (!hasSubst) {
		if (!ctx.isTwinCompile && _pipelineCache) {
			lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
		} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
			std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
			if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
				lookup.appSnap = livePC->snapshotMTLBinaryArchive(deferredDiag, mainOwner);
			}
		}
		lookup.devCache = _device->getPersistentBinaryArchiveCache();
		lookup.domain = MVKPersistDomain::General;
		lookup.failOnCompileRequired = failOnCompile;
		lookup.directMSLLibraryWithoutAppCache = (!ctx.isTwinCompile && _pipelineCache == nullptr) && mvkGraphicsCtxHasDirectMSLLibrary(ctx);
	}
	const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;

	// Externally-synchronized caches take the sequential lane order (never touch cache across workers).
	const bool canParallel = !(!ctx.isTwinCompile && _pipelineCache && _pipelineCache->isExternallySynchronized());

	MVKDeferredCompileDiagnostics mainDiag, retryDiag, f0Diag, f32Diag;
	uint32_t mainHitMask = kMVKArchiveHitNone, f0HitMask = kMVKArchiveHitNone, f32HitMask = kMVKArchiveHitNone;
	uint64_t mainEpoch = 0, f0Epoch = 0, f32Epoch = 0;

	if (canParallel) {
		MVKRenderPipelineCompiler* mainPLC = new MVKRenderPipelineCompiler(mainOwner);
		MVKComputePipelineCompiler* f0PLC = new MVKComputePipelineCompiler(f0Sink, vtxCompilerType);
		MVKComputePipelineCompiler* f32PLC = new MVKComputePipelineCompiler(f32Sink, vtxCompilerType);

		mainPLC->beginAsyncMTLRenderPipelineState(meshPLDesc, pLookup, /*suppressOccupancyObs=*/false, &mainEpoch, /*parallelAppProbe=*/true);
		f0PLC->beginAsyncMTLComputePipelineState(feederPLDesc, pLookup, &f0Epoch, /*parallelAppProbe=*/true);
		f32PLC->beginAsyncMTLComputePipelineState(vtxPLDesc32, pLookup, &f32Epoch, /*parallelAppProbe=*/true);

		ctx.mainPSO = mainPLC->awaitMTLRenderPipelineState(mainDiag, &mainHitMask, &mainEpoch);				// retained
		mainPLC->destroy();
		ctx.tessVertexStageState = f0PLC->awaitMTLComputePipelineState(f0Diag, &f0HitMask, &f0Epoch);		// retained
		f0PLC->destroy();
		ctx.tessVertexStageIndex32State = f32PLC->awaitMTLComputePipelineState(f32Diag, &f32HitMask, &f32Epoch);	// retained
		f32PLC->destroy();
	} else {
		MVKRenderPipelineCompiler* mainPLC = new MVKRenderPipelineCompiler(mainOwner);
		mainPLC->beginAsyncMTLRenderPipelineState(meshPLDesc, pLookup, /*suppressOccupancyObs=*/false, &mainEpoch);
		ctx.mainPSO = mainPLC->awaitMTLRenderPipelineState(mainDiag, &mainHitMask);
		mainPLC->destroy();

		MVKComputePipelineCompiler* f0PLC = new MVKComputePipelineCompiler(f0Sink, vtxCompilerType);
		f0PLC->beginAsyncMTLComputePipelineState(feederPLDesc, pLookup, &f0Epoch);
		ctx.tessVertexStageState = f0PLC->awaitMTLComputePipelineState(f0Diag, &f0HitMask);
		f0PLC->destroy();

		MVKComputePipelineCompiler* f32PLC = new MVKComputePipelineCompiler(f32Sink, vtxCompilerType);
		f32PLC->beginAsyncMTLComputePipelineState(vtxPLDesc32, pLookup, &f32Epoch);
		ctx.tessVertexStageIndex32State = f32PLC->awaitMTLComputePipelineState(f32Diag, &f32HitMask);
		f32PLC->destroy();
	}

#if MVK_ENABLE_TEST_KNOBS
	if (ctx.mainPSO && meshPLDesc.supportIndirectCommandBuffers && mvkICBTestForcePSOFail()) {
		@synchronized (getMTLDevice()) {
			[ctx.mainPSO release];
		}
		ctx.mainPSO = nil;
		if (!ctx.isTwinCompile) {
			setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
			mainDiag.recordDiagnostic(this, false,
									  "MVK_ICB_TEST_FORCE_PSO_FAIL: forced ICB-capable mesh PSO compile failure.");
		}
	}
#endif

	if (!ctx.mainPSO && meshPLDesc.supportIndirectCommandBuffers && !mvkICBTestNoICBRetry()) {
		meshPLDesc.supportIndirectCommandBuffers = NO;
		meshPLDesc.binaryArchives = nil;
		ctx.meshPSOSupportsICB = false;
		mainHitMask = kMVKArchiveHitNone;
		mainEpoch = 0;
		MVKRenderPipelineCompiler* plcRetry = new MVKRenderPipelineCompiler(mainOwner);
		plcRetry->beginAsyncMTLRenderPipelineState(meshPLDesc, pLookup, /*suppressOccupancyObs=*/false, &mainEpoch);
		ctx.mainPSO = plcRetry->awaitMTLRenderPipelineState(retryDiag, &mainHitMask);
		plcRetry->destroy();
		if (!ctx.isTwinCompile && ctx.mainPSO && preCompileResult == VK_SUCCESS && !mvkICBTestNoClearCfgResult()) {
			clearConfigurationResult();
		}
	}

	std::string mainArchWarn, f0ArchWarn, f32ArchWarn;
	bool needMainArch = (ctx.mainPSO && (mainHitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
	bool needF0Arch   = (ctx.tessVertexStageState && (f0HitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
	bool needF32Arch  = (ctx.tessVertexStageIndex32State && (f32HitMask & kMVKArchiveHitApp) == 0 && !failOnCompile);
	bool ranInlineArch = false;
	if (lookup.appSnap && (needMainArch || needF0Arch || needF32Arch)) {
		auto tryDispatchAll = [&](MVKPipelineCache* pc) {
			if (needMainArch && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), meshPLDesc, lookup.appSnap))   { needMainArch = false; }
			if (needF0Arch   && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), feederPLDesc, lookup.appSnap)) { needF0Arch   = false; }
			if (needF32Arch  && pc->tryEnqueueArchiveAddAsync(getMTLDevice(), vtxPLDesc32, lookup.appSnap))  { needF32Arch  = false; }
		};
		if (!ctx.isTwinCompile && _pipelineCache) {
			tryDispatchAll(_pipelineCache);
		} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
			std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
			if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
				tryDispatchAll(livePC);
			} else {
				needMainArch = needF0Arch = needF32Arch = false;
			}
		}
		if (needMainArch) { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledMeshDescriptor(getMTLDevice(), meshPLDesc, lookup.appSnap, mainArchWarn); ranInlineArch = true; }
		if (needF0Arch)   { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledComputeDescriptor(getMTLDevice(), feederPLDesc, lookup.appSnap, f0ArchWarn); ranInlineArch = true; }
		if (needF32Arch)  { mvkNoteArchiveAddRequested(lookup.appSnap.gate.get()); mvkArchiveCompiledComputeDescriptor(getMTLDevice(), vtxPLDesc32, lookup.appSnap, f32ArchWarn); ranInlineArch = true; }
	}

	if (lookup.devCache && !hasSubst && !failOnCompile && !mvkPipeCacheTestFailGeneralAdd()) {
		if (ctx.mainPSO && mainHitMask == kMVKArchiveHitNone) {
			lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, meshPLDesc, mainEpoch);
		}
		if (ctx.tessVertexStageState && f0HitMask == kMVKArchiveHitNone) {
			lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, feederPLDesc, f0Epoch);
		}
		if (ctx.tessVertexStageIndex32State && f32HitMask == kMVKArchiveHitNone) {
			lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, vtxPLDesc32, f32Epoch);
		}
	}

	@synchronized (getMTLDevice()) {
		[vtxPLDesc32 release];
	}

	const bool feederOK = (ctx.tessVertexStageState != nil) && (ctx.tessVertexStageIndex32State != nil);
	const bool mainOK = (ctx.mainPSO != nil);
	if (feederOK && mainOK) {
		ctx.lazyFeederDesc16 = vtxPLDesc16;		// transfers +1 retain to MVKLazyFeederSlotBank
		vtxPLDesc16 = nil;
	} else {
		ctx.hasValidPSOs = false;
		@synchronized (getMTLDevice()) {
			[vtxPLDesc16 release];
		}
		vtxPLDesc16 = nil;
	}

	std::string archWarn;
	if (!mainArchWarn.empty()) { archWarn = std::move(mainArchWarn); }
	else if (!f0ArchWarn.empty()) { archWarn = std::move(f0ArchWarn); }
	else if (!f32ArchWarn.empty()) { archWarn = std::move(f32ArchWarn); }

	if (lookup.appSnap) {
		if (ranInlineArch || !archWarn.empty()) {
			if (!ctx.isTwinCompile && _pipelineCache) {
				if (ranInlineArch) { _pipelineCache->commitMTLBinaryArchiveAdd(); }
				if (!archWarn.empty()) { deferredDiag.recordWarning(_pipelineCache, std::move(archWarn)); }
			} else if (ctx.isTwinCompile && ctx.livePipelineCache) {
				std::shared_lock<std::shared_mutex> cacheLock(ctx.livePipelineCache->lock);
				if (MVKPipelineCache* livePC = ctx.livePipelineCache->cache) {
					if (ranInlineArch) { livePC->commitMTLBinaryArchiveAdd(); }
					if (!archWarn.empty()) { deferredDiag.recordWarning(mainOwner, std::move(archWarn)); }
				}
			}
		}
		lookup.appSnap.release();
	}

	deferredDiag.appendFrom(mainDiag);
	deferredDiag.appendFrom(retryDiag);
	deferredDiag.appendFrom(f0Diag);
	deferredDiag.appendFrom(f32Diag);
	deferredDiag.emit();

	if (!ctx.isTwinCompile && !feederOK && getConfigurationResult() == VK_SUCCESS) {
		setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
	}
	f0Sink->destroy();
	f32Sink->destroy();
	if (localSink) { localSink->destroy(); }

	if (pVertexFB) {
		if (!feederOK) {
			mvkDisableFlags(pVertexFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		}
		pVertexFB->duration += mvkGetElapsedNanoseconds(startTime);
	}
}

MVKGraphicsPipelineSamplerLoweringState::TwinSlot* MVKGraphicsPipeline::readyTwinSlot(MVKSamplerLoweringSlot slot) {
	uint32_t idx = mvkSamplerTwinSlotIndex(slot);
	if (idx >= 4u || !_samplerLowering) { return nullptr; }
	auto& ts = _samplerLowering->slots[idx];
	return (ts.compileState.load(std::memory_order_acquire) == 2 && ts.hasValidPSOs) ? &ts : nullptr;
}

const MVKGraphicsPipelineSamplerLoweringState::TwinSlot* MVKGraphicsPipeline::readyTwinSlot(MVKSamplerLoweringSlot slot) const {
	uint32_t idx = mvkSamplerTwinSlotIndex(slot);
	if (idx >= 4u || !_samplerLowering) { return nullptr; }
	const auto& ts = _samplerLowering->slots[idx];
	return (ts.compileState.load(std::memory_order_acquire) == 2 && ts.hasValidPSOs) ? &ts : nullptr;
}

bool MVKGraphicsPipeline::isMeshICBEligible(MVKSamplerLoweringSlot slot) const {
	if (!meshPSOSupportsICB(slot) && !mvkICBTestForceEligible(3)) { return false; }
	if (_hasTaskStage || mvkICBTestNoMeshOnlySlab()) { return true; }
	if (slot != MVKSamplerLoweringSlot::Primary) {
		if (const auto* ts = readyTwinSlot(slot)) {
			return ts->meshSlabSlot.icbState.load(std::memory_order_acquire) != 2u;
		}
		// unhydrated twin stays side-effect-free during planning; draw-time will hydrate.
		return true;
	}
	return _meshSlabSlot.icbState.load(std::memory_order_acquire) != 2u;
}

id<MTLRenderPipelineState> MVKGraphicsPipeline::compileMeshCompanionPSO(MTLMeshRenderPipelineDescriptor* descTmpl,
																		id<MTLLibrary> slabLib,
																		id<MTLFunction> preSpecializedMeshFn,
																		const std::string& fnNameStr,
																		const MVKSmallVector<VkSpecializationMapEntry>& specEntries,
																		const MVKSmallVector<char>& specData,
																		bool emitsSlabDispatch,
																		bool needsSpecConst,
																		uint32_t slabSpecConstID,
																		bool loweredActive,
																		bool forICB,
																		bool* outCompiled,
																		const char** outErr,
																		bool* outHasSlabGate,
																		MVKDeferredCompileDiagnostics* pDeferredDiag,
																		MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC> reservedSamplerRecordFCs) {
	(void)loweredActive;
	if (outCompiled) { *outCompiled = false; }
	if (outHasSlabGate) { *outHasSlabGate = false; }
	if ( !descTmpl || !emitsSlabDispatch || (!preSpecializedMeshFn && !slabLib) ) { return nil; }
	if (outHasSlabGate) { *outHasSlabGate = true; }	// fail closed until proven !hasSlabGate
	id<MTLRenderPipelineState> compiledPSO = nil;
	@autoreleasepool {
		id<MTLFunction> stub = forICB
			? [getDevice()->getCommandResourceFactory()->newMeshICBObjectStubFunction() autorelease]
			: [getDevice()->getCommandResourceFactory()->newMeshSlabObjectStubFunction() autorelease];
		if ( !stub ) {
			if (outErr) {
				*outErr = forICB
					? "Mesh ICB companion: object stub function unavailable."
					: "Mesh slab companion: object stub function unavailable.";
			}
			return nil;
		}

		// Use a disposable sink for lazy draw-time companions so any compile failure never mutates
		// a live pipeline's configuration result while still forwarding errors.
		MVKSamplerReductionCompileSink* localSink = new MVKSamplerReductionCompileSink(_device);
		MVKVulkanAPIDeviceObject* owner = static_cast<MVKVulkanAPIDeviceObject*>(localSink);

		id<MTLFunction> meshFn = preSpecializedMeshFn;
		if (!meshFn) {
			if (!needsSpecConst) {
				// (b) / zero-grid-builtin mesh-only shaders omit spvMeshSlabOn completely
				// while keeping const object_data spvMeshSlabArgs& spvMeshSlab [[payload]] in main0.
				// Link the already app-specialized descTmpl.meshFunction directly (0 extra function compiles!).
				meshFn = descTmpl.meshFunction;
				if ( !meshFn ) {
					localSink->destroy();
					return nil;
				}
			} else {
				// Fallback specialization path when pre-specialized meshFn was not cached (e.g.
				// MVK_MESH_TEST_NO_SLAB_MEMO=1 or creation-time degradation).
				NSString* fnName = @(fnNameStr.c_str());
				id<MTLFunction> protoFn = nil;
				MVKSmallVector<MVKReflectedFunctionConstant, 16> reflectedFCs;
				@synchronized (getMTLDevice()) {
					protoFn = [[slabLib newFunctionWithName: fnName] autorelease];
					NSArray<MTLFunctionConstant*>* protoFCs = protoFn ? protoFn.functionConstantsDictionary.allValues : nil;
					mvkSnapshotReflectedFunctionConstants(protoFCs, reflectedFCs);
				}
				if ( !protoFn ) {
					localSink->destroy();
					return nil;
				}
				MTLFunctionConstantValues* fcVals = [[MTLFunctionConstantValues new] autorelease];
				bool hasSlabGate = false;
				mvkPopulateMTLFunctionConstantValues(
					reflectedFCs,
					specEntries.data(),
					static_cast<uint32_t>(specEntries.size()),
					specData.data(),
					specData.size(),
					fcVals,
					nullptr,
					nullptr,
					slabSpecConstID,
					&hasSlabGate,
					reservedSamplerRecordFCs);
				if (outHasSlabGate) { *outHasSlabGate = hasSlabGate; }
				if ( !hasSlabGate ) {
					localSink->destroy();
					return nil;
				}

				MVKFunctionSpecializer* fs = new MVKFunctionSpecializer(owner);
				meshFn = [fs->newMTLFunction(slabLib, fnName, fcVals, pDeferredDiag) autorelease];
				fs->destroy();
				if ( !meshFn ) {
					localSink->destroy();
					return nil;
				}
			}
		}

		// Always clone descTmpl so concurrent or retry draw-time companion compiles never mutate
		// the shared descriptor template on MVKGraphicsPipeline or TwinSlot.
		MTLMeshRenderPipelineDescriptor* targetDesc = [[descTmpl copy] autorelease];
		targetDesc.objectFunction = stub;
		targetDesc.meshFunction = meshFn;
		if (forICB) {
			targetDesc.payloadMemoryLength = 32; // MVKMeshSlabPayload = 6x uint32, rounded up to 16 B
			targetDesc.maxTotalThreadsPerObjectThreadgroup = 1;
			// descTmpl comes from a !hasTaskStage() mesh-only pipeline, where the object
			// execution-width multiple hint is already default NO (1-thread object stub).
			if (@available(macOS 14.0, iOS 17.0, tvOS 18.1, visionOS 2.1, *)) {
				targetDesc.maxTotalThreadgroupsPerMeshGrid = 1;
				targetDesc.supportIndirectCommandBuffers = YES;
			} else {
				localSink->destroy();
				return nil;
			}
		}
		if (outCompiled) { *outCompiled = true; }
		const bool hasSubst = hasShaderSubstitute();
		MVKBinaryArchiveLookupSet lookup;
		if (!hasSubst) {
			lookup.devCache = _device->getPersistentBinaryArchiveCache();
			lookup.domain = MVKPersistDomain::General;
		}
		const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && lookup.devCache) ? &lookup : nullptr;
		uint32_t hitMask = kMVKArchiveHitNone;
		uint64_t devSnapEpoch = 0;
		MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(owner);
		plc->beginAsyncMTLRenderPipelineState(targetDesc, pLookup, /*suppressOccupancyObs=*/true, &devSnapEpoch);
		MVKDeferredCompileDiagnostics localDiag;
		compiledPSO = plc->awaitMTLRenderPipelineState(pDeferredDiag ? *pDeferredDiag : localDiag, &hitMask);	// retained
		plc->destroy();
		if (compiledPSO && !hasSubst && hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
			lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, targetDesc, devSnapEpoch);
		}
		if (!pDeferredDiag) { localDiag.emit(); }
		localSink->destroy();
	}
	return compiledPSO;
}

#if MVK_ENABLE_TEST_KNOBS
// Under MVK_MESH_TEST_NO_SLAB_MEMO=1, an unretained MTLCommandBuffer (commandBufferWithUnretainedReferences)
// may still reference a previously compiled companion PSO from an earlier draw in the same submission.
// Park superseded PSOs until this MVKGraphicsPipeline is destroyed so they neither UAF in flight nor leak,
// without growing MVKGraphicsPipeline or adding any lock traffic when the test knob is off.
static std::atomic<bool> sHasRetiredSlabCompanionPSOs{false};
static std::mutex sRetiredSlabCompanionLock;
static std::unordered_map<const MVKGraphicsPipeline*, std::vector<id<MTLRenderPipelineState>>>
	sRetiredSlabCompanionPSOs MVK_GUARDED_BY(sRetiredSlabCompanionLock);

static void mvkParkRetiredSlabCompanionPSO(const MVKGraphicsPipeline* owner, id<MTLRenderPipelineState> pso) {
	if ( !pso ) { return; }
	{
		std::lock_guard<std::mutex> lock(sRetiredSlabCompanionLock);
		sRetiredSlabCompanionPSOs[owner].push_back(pso);
	}
	sHasRetiredSlabCompanionPSOs.store(true, std::memory_order_release);
}

static void mvkReleaseRetiredSlabCompanionPSOs(MVKGraphicsPipeline* owner) {
	if ( !sHasRetiredSlabCompanionPSOs.load(std::memory_order_acquire) ) { return; }
	std::vector<id<MTLRenderPipelineState>> toRelease;
	{
		std::lock_guard<std::mutex> lock(sRetiredSlabCompanionLock);
		auto it = sRetiredSlabCompanionPSOs.find(owner);
		if (it != sRetiredSlabCompanionPSOs.end()) {
			toRelease = std::move(it->second);
			sRetiredSlabCompanionPSOs.erase(it);
		}
	}
	if (!toRelease.empty()) {
		auto mtlDev = owner->getMTLDevice();
		@synchronized (mtlDev) {
			for (id<MTLRenderPipelineState> pso : toRelease) {
				[pso release];
			}
		}
	}
}
#else
static inline void mvkParkRetiredSlabCompanionPSO(const MVKGraphicsPipeline*, id<MTLRenderPipelineState>) {}
static inline void mvkReleaseRetiredSlabCompanionPSOs(MVKGraphicsPipeline*) {}
#endif

// Mesh shader slab dispatch: returns the mesh-only slab-companion PSO (pre-warmed at pipeline
// creation / twin hydration; draw-time fallback under MVK_MESH_TEST_NO_SLAB_MEMO compiles strictly
// outside slabSlot.lock so _meshSlabSlot.lock remains a pure < 1 us leaf lock).
id<MTLRenderPipelineState> MVKGraphicsPipeline::getMeshSlabCompanionPSO(MVKSamplerLoweringSlot slot) {
	auto* ts = readyTwinSlot(slot);
	bool loweredActive = (ts != nullptr);
	MVKMeshSlabCompanionSlot& slabSlot = loweredActive ? ts->meshSlabSlot : _meshSlabSlot;

	// Lock-free hot path: once pre-warmed (or lazily published), skip mutex and container setup
	// unless test knobs request forced recompilation or MSLAB call-count observation.
	bool noSlabMemo = mvkMeshTestNoSlabMemo();
	if (!noSlabMemo && !mvkMeshTestObsSlab() &&
		slabSlot.slabReady.load(std::memory_order_acquire)) {
		return slabSlot.publishedSlabPSO.load(std::memory_order_relaxed);
	}

#if MVK_ENABLE_TEST_KNOBS
	bool obsWanted = false, obsMemo = false, obsCompiled = false;
	uint32_t obsCalls = 0;
	id<MTLRenderPipelineState> obsPSO = nil;
#endif
	const char* obsErr = nullptr;
	id<MTLRenderPipelineState> retiredPSO = nil;
	id<MTLRenderPipelineState> duplicatePSO = nil;
	MVKDeferredCompileDiagnostics deferredDiag;

	id<MTLRenderPipelineState> result = nil;
	MTLMeshRenderPipelineDescriptor* descCopy = nil;
	id<MTLLibrary> libCopy = nil;
	id<MTLFunction> fnCopy = nil;
	std::string fnNameCopy;
	MVKSmallVector<VkSpecializationMapEntry> specEntriesCopy;
	MVKSmallVector<char> specDataCopy;
	std::vector<mvk::SPIRVToMSLSamplerRecordFC> samplerRecordFCsCopy;
	bool needCompile = false;

#if MVK_ENABLE_TEST_KNOBS
#define MVK_MSLAB_OBS(memo, compiled, pso) do { if (mvkMeshTestObsSlab()) { \
		obsWanted = true; \
		obsMemo = (memo) != 0; obsCompiled = (compiled) != 0; obsPSO = (pso); } } while (0)
#else
#define MVK_MSLAB_OBS(memo, compiled, pso) do { (void)(memo); (void)(compiled); (void)(pso); } while (0)
#endif

	// 1. Snapshot under leaf slabSlot.lock (< 1 us).
	{
		std::lock_guard<std::mutex> lock(slabSlot.lock);
#if MVK_ENABLE_TEST_KNOBS
		slabSlot.companionCalls++;
		obsCalls = slabSlot.companionCalls;
#endif
		if (slabSlot.companionTried && !noSlabMemo) {
			result = slabSlot.slabPSO;
			MVK_MSLAB_OBS(1, 0, result);
		} else if (mvkMeshTestNoSlabCompanion() || !slabSlot.companionDesc || (!slabSlot.slabMTLFunction && !slabSlot.mslLibrary)) {
			slabSlot.companionTried = true;
			slabSlot.publishedSlabPSO.store(nil, std::memory_order_relaxed);
			slabSlot.slabReady.store(true, std::memory_order_release);
			MVK_MSLAB_OBS(0, 0, nil);
		} else {
			descCopy = [slabSlot.companionDesc copy];
			libCopy = [slabSlot.mslLibrary retain];
			fnCopy = [slabSlot.slabMTLFunction retain];
			if (!fnCopy) {
				fnNameCopy = slabSlot.fnName;
				specEntriesCopy.assign(slabSlot.specEntries.begin(), slabSlot.specEntries.end());
				specDataCopy.assign(slabSlot.specData.begin(), slabSlot.specData.end());
				samplerRecordFCsCopy = slabSlot.samplerRecordFCs;
			}
			needCompile = true;
		}
	}

	// 2. Compile strictly OUTSIDE slabSlot.lock.
	if (needCompile) {
		bool didCompile = false;
		id<MTLRenderPipelineState> nextPSO = compileMeshCompanionPSO(descCopy, libCopy, fnCopy, fnNameCopy,
																	 specEntriesCopy, specDataCopy,
																	 slabSlot.emitsDispatch, slabSlot.needsSpecConst, slabSlot.specConstID,
																	 loweredActive, false, &didCompile, &obsErr,
																	 nullptr, &deferredDiag,
																	 MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
																		 samplerRecordFCsCopy.data(), samplerRecordFCsCopy.size()));
		@synchronized (getMTLDevice()) {
			[descCopy release];
			[libCopy release];
			[fnCopy release];
		}

		// 3. Publish winner under leaf slabSlot.lock (< 1 us).
		{
			std::lock_guard<std::mutex> lock(slabSlot.lock);
			if (!noSlabMemo && slabSlot.companionTried && slabSlot.slabPSO) {
				duplicatePSO = nextPSO;
				result = slabSlot.slabPSO;
				MVK_MSLAB_OBS(1, 0, result);
			} else {
				slabSlot.companionTried = true;
				if (didCompile) {
					retiredPSO = slabSlot.slabPSO;
					slabSlot.slabPSO = nextPSO;		// already retained
					result = slabSlot.slabPSO;
					slabSlot.publishedSlabPSO.store(result, std::memory_order_relaxed);
					slabSlot.slabReady.store(true, std::memory_order_release);
					MVK_MSLAB_OBS(0, 1, result);
				} else {
					duplicatePSO = nextPSO;
					slabSlot.publishedSlabPSO.store(slabSlot.slabPSO, std::memory_order_relaxed);
					slabSlot.slabReady.store(true, std::memory_order_release);
					MVK_MSLAB_OBS(0, 0, nil);
				}
			}
		}
	}
#undef MVK_MSLAB_OBS

	if (duplicatePSO) {
		@synchronized (getMTLDevice()) {
			[duplicatePSO release];
		}
	}
	if (retiredPSO) {
		mvkParkRetiredSlabCompanionPSO(this, retiredPSO);
	}
	// ---- outside all locks from here: deferred compile diagnostics + blocking emitters ----
	deferredDiag.emit();
#if MVK_ENABLE_TEST_KNOBS
	if (obsWanted) {
		fprintf(stderr, "MSLAB call=%u memo=%d compiled=%d pso=%d\n",
				obsCalls, (int)obsMemo, (int)obsCompiled, obsPSO ? 1 : 0);
		fflush(stderr);
	}
#endif
	if (obsErr) { reportError(VK_ERROR_INITIALIZATION_FAILED, "%s", obsErr); }
	return result;
}

// Returns the buffer-free object+mesh ICB companion PSO (pre-warmed at pipeline
// creation / twin hydration; any lazy fallback compiles strictly outside slabSlot.lock).
// Deliberately does NOT touch companionCalls so MSLAB counts remain exact.
id<MTLRenderPipelineState> MVKGraphicsPipeline::getMeshICBCompanionPSO(MVKSamplerLoweringSlot slot,
																	   bool* outRequiredButFailed) {
	if (outRequiredButFailed) { *outRequiredButFailed = false; }
	if ( !meshPSOSupportsICB(slot) ) { return nil; }
	auto* ts = readyTwinSlot(slot);
	bool loweredActive = (ts != nullptr);
	MVKMeshSlabCompanionSlot& slabSlot = loweredActive ? ts->meshSlabSlot : _meshSlabSlot;

	// Lock-free hot path: icbState is write-once (0 -> 1 or 2) with publishedICBPSO stored
	// strictly before the release store to icbState.
	uint8_t fastState = slabSlot.icbState.load(std::memory_order_acquire);
	if (fastState != 0u) {
		if (outRequiredButFailed) { *outRequiredButFailed = (fastState == 2u); }
		return (fastState == 1u) ? slabSlot.publishedICBPSO.load(std::memory_order_relaxed) : nil;
	}

	const char* obsErr = nullptr;
	id<MTLRenderPipelineState> result = nil;
	id<MTLRenderPipelineState> duplicatePSO = nil;
	uint8_t state = 0;
	MVKDeferredCompileDiagnostics deferredDiag;

	MTLMeshRenderPipelineDescriptor* descCopy = nil;
	id<MTLLibrary> libCopy = nil;
	id<MTLFunction> fnCopy = nil;
	std::string fnNameCopy;
	MVKSmallVector<VkSpecializationMapEntry> specEntriesCopy;
	MVKSmallVector<char> specDataCopy;
	std::vector<mvk::SPIRVToMSLSamplerRecordFC> samplerRecordFCsCopy;
	bool needCompile = false;

	// 1. Fast-path lookup or snapshot under leaf slabSlot.lock (< 1 us).
	{
		std::lock_guard<std::mutex> lock(slabSlot.lock);
		state = slabSlot.icbState.load(std::memory_order_relaxed);
		if (state != 0) {
			result = slabSlot.icbPSO;
		} else if (!slabSlot.companionDesc || (!slabSlot.slabMTLFunction && !slabSlot.mslLibrary) || !slabSlot.emitsDispatch) {
			state = 1u;
			slabSlot.publishedICBPSO.store(nil, std::memory_order_relaxed);
			slabSlot.icbState.store(state, std::memory_order_release);
		} else {
			descCopy = [slabSlot.companionDesc copy];
			libCopy = [slabSlot.mslLibrary retain];
			fnCopy = [slabSlot.slabMTLFunction retain];
			if (!fnCopy) {
				fnNameCopy = slabSlot.fnName;
				specEntriesCopy.assign(slabSlot.specEntries.begin(), slabSlot.specEntries.end());
				specDataCopy.assign(slabSlot.specData.begin(), slabSlot.specData.end());
				samplerRecordFCsCopy = slabSlot.samplerRecordFCs;
			}
			needCompile = true;
		}
	}

	// 2. Compile strictly OUTSIDE slabSlot.lock.
	if (needCompile) {
		bool hasSlabGate = false;
		id<MTLRenderPipelineState> nextPSO = compileMeshCompanionPSO(descCopy, libCopy, fnCopy, fnNameCopy,
																	 specEntriesCopy, specDataCopy,
																	 slabSlot.emitsDispatch, slabSlot.needsSpecConst, slabSlot.specConstID,
																	 loweredActive, true, nullptr, &obsErr, &hasSlabGate, &deferredDiag,
																	 MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
																		 samplerRecordFCsCopy.data(), samplerRecordFCsCopy.size()));
		@synchronized (getMTLDevice()) {
			[descCopy release];
			[libCopy release];
			[fnCopy release];
		}

		// 3. Publish winner under leaf slabSlot.lock (< 1 us).
		{
			std::lock_guard<std::mutex> lock(slabSlot.lock);
			uint8_t curState = slabSlot.icbState.load(std::memory_order_relaxed);
			if (curState != 0) {
				duplicatePSO = nextPSO;
				state = curState;
				result = slabSlot.icbPSO;
			} else {
				slabSlot.icbPSO = nextPSO;
				result = nextPSO;
				state = (result != nil || !hasSlabGate) ? 1u : 2u;
				slabSlot.publishedICBPSO.store(result, std::memory_order_relaxed);
				slabSlot.icbState.store(state, std::memory_order_release);
			}
		}
	}

	if (duplicatePSO) {
		@synchronized (getMTLDevice()) {
			[duplicatePSO release];
		}
	}
	if (outRequiredButFailed) { *outRequiredButFailed = (state == 2); }
	deferredDiag.emit();
	if (obsErr) { reportError(VK_ERROR_INITIALIZATION_FAILED, "%s", obsErr); }
	return result;
}

// the archive-apply + compile half of the compute getOrCompilePipeline, WITHOUT the
// member/flag writes — safe from concurrent jobs (archive application is internally locked for
// non-externally-synchronized caches; the compiler instance is per-call). The caller merges the
// returned state and _hasValidMTLPipelineStates serially. Design:
id<MTLComputePipelineState> MVKGraphicsPipeline::compileComputePipeline(MTLComputePipelineDescriptor* plDesc,
																		const char* compilerType,
																		MVKGraphicsCompileContext& ctx) {
	MVKSamplerReductionCompileSink* localSink = ctx.isTwinCompile ? new MVKSamplerReductionCompileSink(_device) : nullptr;
	MVKVulkanAPIDeviceObject* owner = localSink ? static_cast<MVKVulkanAPIDeviceObject*>(localSink) : static_cast<MVKVulkanAPIDeviceObject*>(this);
	id<MTLComputePipelineState> plState = nil;
	if (!ctx.isTwinCompile) {
		const bool failOnCompile = shouldFailOnPipelineCompileRequired();
		const bool hasSubst = hasShaderSubstitute();
		MVKDeferredCompileDiagnostics deferredDiag;
		MVKBinaryArchiveLookupSet lookup;
		if (!hasSubst) {
			if (_pipelineCache) {
				lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
			}
			lookup.devCache = _device->getPersistentBinaryArchiveCache();
			lookup.domain = MVKPersistDomain::General;
			lookup.failOnCompileRequired = failOnCompile;
			lookup.directMSLLibraryWithoutAppCache = (_pipelineCache == nullptr) && mvkGraphicsCtxHasDirectMSLLibrary(ctx);
		}
		const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
		uint32_t hitMask = kMVKArchiveHitNone;
		uint64_t devSnapEpoch = 0;
		// No cold-miss app-archive apply; the GPU binary is archived after the compile, off this thread.
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(owner, compilerType);
		plState = plc->newMTLComputePipelineState(plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, /*pColdMissAppCache=*/nullptr, false);	// retained
		plc->destroy();
		if (plState && !hasSubst && !failOnCompile) {
			if ((hitMask & kMVKArchiveHitApp) == 0 && lookup.appSnap && _pipelineCache) {
				mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, nullptr, _pipelineCache, deferredDiag, _pipelineCache);
			}
			if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
				lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, plDesc, devSnapEpoch);
			}
		}
		lookup.appSnap.release();
		deferredDiag.emit();
	} else {
		// Persist lazy graphics compute-stage TwinSlot PSOs into live VkPipelineCache and persistent archive.
		const bool hasSubst = hasShaderSubstitute();
		MVKDeferredCompileDiagnostics deferredDiag;
		MVKBinaryArchiveLookupSet lookup;
		if (!hasSubst) {
			lookup.appSnap = mvkSnapshotLiveBinaryArchive(
				ctx.livePipelineCache, nullptr, false, deferredDiag, owner);
			lookup.devCache = _device->getPersistentBinaryArchiveCache();
			lookup.domain = MVKPersistDomain::General;
		}
		const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
		uint32_t hitMask = kMVKArchiveHitNone;
		uint64_t devSnapEpoch = 0;
		MVKDeferredCompileDiagnostics plcDiag;
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(owner, compilerType);
		plc->beginAsyncMTLComputePipelineState(plDesc, pLookup, &devSnapEpoch);
		plState = plc->awaitMTLComputePipelineState(plcDiag, &hitMask);	// retained
		plc->destroy();
		deferredDiag.appendFrom(plcDiag);
		if (plState && !hasSubst) {
			if (lookup.appSnap && (hitMask & kMVKArchiveHitApp) == 0) {
				mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, ctx.livePipelineCache, nullptr, deferredDiag, owner);
			}
			if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
				lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, plDesc, devSnapEpoch);
			}
		}
		lookup.appSnap.release();
		deferredDiag.emit();
		if (plState) {
			char obsLine[96];
			snprintf(obsLine, sizeof(obsLine), "TWINARCH kind=graphics_compute archive_hit=%u", (hitMask != kMVKArchiveHitNone) ? 1u : 0u);
			mvkRecordSamplerObsLine(obsLine);
		}
	}
	if (localSink) { localSink->destroy(); }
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
			const bool eagerFeeder = (!ctx.isTwinCompile && shouldFailOnPipelineCompileRequired()) ||
									 mvkGSTestEagerFeederPSOs();
			if (eagerFeeder) {
				if (compileTessVertexStageState(feederPLDesc, vtxFunctions, pVertexFB, ctx)) {
					getOrCompilePipeline(meshPLDesc, ctx.mainPSO, ctx);
				}
			} else {
				compileGSOverlappedFeederAndMesh(feederPLDesc, vtxFunctions, pVertexFB, meshPLDesc, ctx);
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
				if (ctx.mainPSO && ctx.allowSamplerRecordFC &&
				    (!ctx.specStageSRFCs[0].empty() || !ctx.specStageSRFCs[1].empty())) {
					ctx.renderTemplateDesc = [plDesc copy];
					if (ctx.renderTemplateDesc) {
						ctx.renderTemplateDesc.binaryArchives = nil;
					}
				}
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

	uint64_t pipelineStart = 0;
	if (pPipelineFB) {
		pipelineStart = mvkGetTimestamp();
	}

	const char* dumpDir = mvkShaderDumpDir();	// getenv, NOT getMVKConfig() — see MVKShaderModule.mm
	if (dumpDir && *dumpDir) {
		char filename[PATH_MAX];
		char text[1024];
		char* ptext = text;
		size_t full_hash = 0;
		const char* type = pTessCtlSS && pTessEvalSS ? "-tess" : (pGeometrySS ? "-geom" : (pMeshSS ? "-mesh" : ""));
		auto addShader = [&](const char* type, MVKShaderModule* module) {
			if (!module) {
				return;
			}
			size_t hash = module->getKey().codeHash;
			full_hash = full_hash * 33 ^ hash;
			ptext = std::min(ptext + snprintf(ptext, std::end(text) - ptext, "%s: %016zx\n", type, hash), std::end(text) - 1);
		};
		addShader(" VS", _vertexModule);
		addShader("TCS", _tessCtlModule);
		addShader("TES", _tessEvalModule);
		addShader(" GS", _geometryModule);
		addShader(" TS", _taskModule);
		addShader(" MS", _meshModule);
		addShader(" FS", _fragmentModule);
		mkdir(dumpDir, 0755);
		snprintf(filename, sizeof(filename), "%s/pipeline%s-%016zx.txt", dumpDir, type, full_hash);
		static std::atomic<uint64_t> sPipeDumpSeq{0};
		char tmpFilename[PATH_MAX];
		int tlen = snprintf(tmpFilename, sizeof(tmpFilename), "%s.tmp.%ld.%llu",
							filename, (long)getpid(), (unsigned long long)sPipeDumpSeq.fetch_add(1, std::memory_order_relaxed));
		if (tlen > 0 && static_cast<size_t>(tlen) < sizeof(tmpFilename)) {
			FILE* file = fopen(tmpFilename, "w");
			if (file) {
				size_t len = static_cast<size_t>(ptext - text);
				bool ok = (len == 0 || fwrite(text, 1, len, file) == len);
				if (fclose(file) != 0) { ok = false; }
				if (!ok || rename(tmpFilename, filename) != 0) {
					unlink(tmpFilename);
				}
			}
		}
	}

	bool robustBufferAccess =
		mvkPipelineNeedsRobustBufferAccess(this, getRobustnessCreateInfo(pCreateInfo), pCreateInfo->pStages, pCreateInfo->stageCount);

	// compute _usesRayQuery once at pipeline creation ONLY when pooled ICBs lack
	// supportRayTracing (tvOS, pre-macOS 13/iOS 16, non-RT device, or MVK_ICB_TEST_NO_RAY_TRACING_FLAG=1).
	// On Apple Silicon macOS 13+/iOS 16+/visionOS 1+ where pooled ICBs arm supportRayTracing = YES,
	// MVKCmdDraw never consults usesRayQuery(), so skip SPIR-V decompression & reachability entirely.
	_usesRayQuery = false;
	if (getEnabledExtensions().vk_KHR_ray_query.enabled && !mvkICBPoolSupportsRayTracing(getMetalFeatures())) {
		struct {
			spv::ExecutionModel execModel;
			MVKShaderModule* mod;
			const VkPipelineShaderStageCreateInfo* pSS;
		} rqStages[] = {
			{ spv::ExecutionModelVertex,                 _vertexModule,   pVertexSS   },
			{ spv::ExecutionModelTessellationControl,    _tessCtlModule,  pTessCtlSS  },
			{ spv::ExecutionModelTessellationEvaluation, _tessEvalModule, pTessEvalSS },
			{ spv::ExecutionModelGeometry,               _geometryModule, pGeometrySS },
			{ spv::ExecutionModelFragment,               _fragmentModule, pFragmentSS },
			{ spv::ExecutionModelTaskEXT,                _taskModule,     pTaskSS     },
			{ spv::ExecutionModelMeshEXT,                _meshModule,     pMeshSS     },
		};
		for (const auto& stg : rqStages) {
			if ( !stg.mod || !stg.pSS || !stg.mod->mayUseRayQuery() ) { continue; }
			MVKScopedModuleSPIRV modSPV(stg.mod);
			const auto& spv = modSPV.get();
			if (spv.empty() ||
				mvk::rayTracingStageReachesRayQuery(spv, stg.pSS->pName ? stg.pSS->pName : "", stg.execModel)) {
				_usesRayQuery = true;
				break;
			}
		}
	}

	bool canEmulate = _device->usesSamplerRecords() && _layout->hasSamplerRecordBindings();
	uint8_t pipelineImmMask = 0;
	uint8_t pipelineMutMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableReductionMask = {};

	MVKGraphicsCompileContext ctx;
	ctx.isTwinCompile = false;
	ctx.robustBufferAccess = robustBufferAccess;
	ctx.allowSamplerRecordFC = canUseSamplerRecordFC(getRenderingCreateInfo(pCreateInfo)->viewMask);
	ctx.vertexModule = _vertexModule;
	ctx.tessCtlModule = _tessCtlModule;
	ctx.tessEvalModule = _tessEvalModule;
	ctx.geometryModule = _geometryModule;
	ctx.fragmentModule = _fragmentModule;
	ctx.taskModule = _taskModule;
	ctx.meshModule = _meshModule;

	uint64_t pipelineKey = 0;
	if (canEmulate) {
		pipelineKey = mvkStartPipelineLoweringKey(1u, _layout);
		mvkMixStageLoweringKey(pipelineKey, 0u, _vertexModule,   pVertexSS ? pVertexSS->pName : nullptr,   pVertexSS ? pVertexSS->flags : 0u,   pVertexSS ? pVertexSS->pSpecializationInfo : nullptr,   mvkExtractRequiredSubgroupSizeOrZero(pVertexSS));
		mvkMixStageLoweringKey(pipelineKey, 1u, _tessCtlModule,  pTessCtlSS ? pTessCtlSS->pName : nullptr,  pTessCtlSS ? pTessCtlSS->flags : 0u,  pTessCtlSS ? pTessCtlSS->pSpecializationInfo : nullptr,  mvkExtractRequiredSubgroupSizeOrZero(pTessCtlSS));
		mvkMixStageLoweringKey(pipelineKey, 2u, _tessEvalModule, pTessEvalSS ? pTessEvalSS->pName : nullptr, pTessEvalSS ? pTessEvalSS->flags : 0u, pTessEvalSS ? pTessEvalSS->pSpecializationInfo : nullptr, mvkExtractRequiredSubgroupSizeOrZero(pTessEvalSS));
		mvkMixStageLoweringKey(pipelineKey, 3u, _geometryModule, pGeometrySS ? pGeometrySS->pName : nullptr, pGeometrySS ? pGeometrySS->flags : 0u, pGeometrySS ? pGeometrySS->pSpecializationInfo : nullptr, mvkExtractRequiredSubgroupSizeOrZero(pGeometrySS));
		mvkMixStageLoweringKey(pipelineKey, 4u, _fragmentModule, pFragmentSS ? pFragmentSS->pName : nullptr, pFragmentSS ? pFragmentSS->flags : 0u, pFragmentSS ? pFragmentSS->pSpecializationInfo : nullptr, mvkExtractRequiredSubgroupSizeOrZero(pFragmentSS));
		mvkMixStageLoweringKey(pipelineKey, 5u, _taskModule,     pTaskSS ? pTaskSS->pName : nullptr,     pTaskSS ? pTaskSS->flags : 0u,     pTaskSS ? pTaskSS->pSpecializationInfo : nullptr,     mvkExtractRequiredSubgroupSizeOrZero(pTaskSS));
		mvkMixStageLoweringKey(pipelineKey, 6u, _meshModule,     pMeshSS ? pMeshSS->pName : nullptr,     pMeshSS ? pMeshSS->flags : 0u,     pMeshSS ? pMeshSS->pSpecializationInfo : nullptr,     mvkExtractRequiredSubgroupSizeOrZero(pMeshSS));
		mvkFnvMix64(pipelineKey, static_cast<uint64_t>(robustBufferAccess ? 1u : 0u) |
		                         (static_cast<uint64_t>(_isRasterizing ? 1u : 0u) << 1) |
		                         (static_cast<uint64_t>(_inputAttachmentIsDSAttachment ? 1u : 0u) << 2) |
		                         (static_cast<uint64_t>(_isTessellationPipeline ? 1u : 0u) << 3) |
		                         (static_cast<uint64_t>(_isGeometryPipeline ? 1u : 0u) << 4) |
		                         (static_cast<uint64_t>(_isMeshShaderPipeline ? 1u : 0u) << 5) |
		                         (static_cast<uint64_t>(_isXfbPipeline ? 1u : 0u) << 6) |
		                         (static_cast<uint64_t>(isDepthClipNegativeOneToOne(pCreateInfo) ? 1u : 0u) << 7) |
		                         (static_cast<uint64_t>(mvkPipelineNeedsVertexInputRobustness(this, pCreateInfo) ? 1u : 0u) << 8) |
		                         (static_cast<uint64_t>(_fbFetchSnapshot.useFramebufferFetch ? 1u : 0u) << 9) |
		                         (static_cast<uint64_t>(_fbFetchSnapshot.requiresUnfusedSubpassSplit ? 1u : 0u) << 10) |
		                         (static_cast<uint64_t>(_fbFetchSnapshot.usesLocalReadAttIdxOrder ? 1u : 0u) << 11));
		mvkFnvMixBytes(pipelineKey, &_fbFetchSnapshot.fbFetchSlotMap, sizeof(_fbFetchSnapshot.fbFetchSlotMap));
		mvkFnvMix64(pipelineKey, _primitiveTopologyClass);
		mvkFnvMix64(pipelineKey, _gsRasterizationStream);
		mvkFnvMix64(pipelineKey, _rasterOutputTopology);
		mvkFnvMix64(pipelineKey, _dynamicStateFlags.has(MVKRenderStateFlag::VertexStride) ? 1u : 0u);
		if (_isRasterizing && pCreateInfo->pMultisampleState) {
			const auto* pMS = pCreateInfo->pMultisampleState;
			mvkFnvMix64(pipelineKey, pMS->rasterizationSamples);
			mvkFnvMix64(pipelineKey, pMS->pSampleMask ? pMS->pSampleMask[0] : 0xffffffffu);
			mvkFnvMix64(pipelineKey, pMS->sampleShadingEnable ? 1u : 0u);
			uint32_t msBits = 0;
			memcpy(&msBits, &pMS->minSampleShading, sizeof(msBits));
			mvkFnvMix64(pipelineKey, msBits);
		}
		if (!_isMeshShaderPipeline && pCreateInfo->pVertexInputState) {
			const auto* pVI = pCreateInfo->pVertexInputState;
			mvkFnvMix64(pipelineKey, pVI->vertexBindingDescriptionCount);
			if (pVI->vertexBindingDescriptionCount && pVI->pVertexBindingDescriptions) {
				mvkFnvMixBytes(pipelineKey, pVI->pVertexBindingDescriptions,
				               pVI->vertexBindingDescriptionCount * sizeof(VkVertexInputBindingDescription));
			}
			mvkFnvMix64(pipelineKey, pVI->vertexAttributeDescriptionCount);
			if (pVI->vertexAttributeDescriptionCount && pVI->pVertexAttributeDescriptions) {
				mvkFnvMixBytes(pipelineKey, pVI->pVertexAttributeDescriptions,
				               pVI->vertexAttributeDescriptionCount * sizeof(VkVertexInputAttributeDescription));
			}
		}
		pipelineKey = mvkFinishPipelineLoweringKey(pipelineKey);

		const uint8_t deviceMask = mvkEffectiveDeviceSamplerLoweringMask(_device);
		const bool tex1DAs2D = getMVKConfig().texture1DAs2D;
		struct {
			MVKShaderStage slotStage;
			spv::ExecutionModel execModel;
			MVKShaderModule* mod;
			const VkPipelineShaderStageCreateInfo* pSS;
		} stageEntries[] = {
			{ kMVKShaderStageVertex,   spv::ExecutionModelVertex,                 _vertexModule,   pVertexSS   },
			{ kMVKShaderStageTessCtl,  spv::ExecutionModelTessellationControl,    _tessCtlModule,  pTessCtlSS  },
			{ kMVKShaderStageTessEval, spv::ExecutionModelTessellationEvaluation, _tessEvalModule, pTessEvalSS },
			{ kMVKShaderStageGeometry, spv::ExecutionModelGeometry,               _geometryModule, pGeometrySS },
			{ kMVKShaderStageFragment, spv::ExecutionModelFragment,               _fragmentModule, pFragmentSS },
			{ kMVKShaderStageVertex,   spv::ExecutionModelTaskEXT,                _taskModule,     pTaskSS     },
			{ kMVKShaderStageGeometry, spv::ExecutionModelMeshEXT,                _meshModule,     pMeshSS     },
		};
		for (const auto& se : stageEntries) {
			if (!se.mod || !se.pSS) { continue; }
			MVKStageSamplerLoweringMasks m = _layout->computeStageSamplerLoweringMasks(
				se.mod, se.pSS->pName, se.execModel, tex1DAs2D, false, deviceMask);
			ctx.stageImmMask[se.slotStage] |= m.immutableMask;
			ctx.stageMutMask[se.slotStage] |= m.mutableMask;
			pipelineImmMask |= m.immutableMask;
			pipelineMutMask |= m.mutableMask;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				usedMutableLodBiasMask[s] |= m.mutableLodBiasMask[s];
				usedMutableReductionMask[s] |= m.mutableReductionMask[s];
				ctx.stageMutableLodBiasMask[se.slotStage][s] |= m.mutableLodBiasMask[s];
				ctx.stageMutableReductionMask[se.slotStage][s] |= m.mutableReductionMask[s];
			}
		}
	}

	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmRedMask = {};
	bool hasWarmBiasMask = (canEmulate && _pipelineCache &&
	                        _pipelineCache->getPipelineLodBiasMask(pipelineKey, warmBiasMask));
	bool hasWarmRedMask = (canEmulate && _pipelineCache &&
	                       _pipelineCache->getPipelineReductionMask(pipelineKey, warmRedMask));
	MVKPipelineLoweringPlan plan = canEmulate
		? mvkComputePipelineLoweringPlan(pipelineImmMask, pipelineMutMask,
		                                 usedMutableLodBiasMask, hasWarmBiasMask, warmBiasMask,
		                                 usedMutableReductionMask, hasWarmRedMask, warmRedMask)
		: MVKPipelineLoweringPlan{};

	using SLState = MVKGraphicsPipelineSamplerLoweringState;
	const bool wantLazy = canEmulate && (plan.needTwinC13 || plan.needTwinC13Wide || plan.needTwinRed || plan.needTwinRedWide);
	const bool failOnCompile = shouldFailOnPipelineCompileRequired();
	struct {
		SLState::StageSlot slot;
		MVKShaderModule* mod;
		const VkPipelineShaderStageCreateInfo* pSS;
		VkShaderStageFlagBits stageBit;
	} lazyStages[] = {
		{ SLState::kStageVertex,   _vertexModule,   pVertexSS,   VK_SHADER_STAGE_VERTEX_BIT                  },
		{ SLState::kStageTessCtl,  _tessCtlModule,  pTessCtlSS,  VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT    },
		{ SLState::kStageTessEval, _tessEvalModule, pTessEvalSS, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT },
		{ SLState::kStageGeometry, _geometryModule, pGeometrySS, VK_SHADER_STAGE_GEOMETRY_BIT                },
		{ SLState::kStageFragment, _fragmentModule, pFragmentSS, VK_SHADER_STAGE_FRAGMENT_BIT                },
		{ SLState::kStageTask,     _taskModule,     pTaskSS,     VK_SHADER_STAGE_TASK_BIT_EXT                },
		{ SLState::kStageMesh,     _meshModule,     pMeshSS,     VK_SHADER_STAGE_MESH_BIT_EXT                },
	};
	MVKScopedLazyModuleRetainList retainedMods;
	size_t stageRetainIdx[SLState::kStageCount];
	std::fill(std::begin(stageRetainIdx), std::end(stageRetainIdx), SIZE_MAX);
	auto retainAllStages = [&]() -> bool {
		for (const auto& ls : lazyStages) {
			if (!ls.mod || !ls.pSS) { continue; }
			if (!retainedMods.retainModule(ls.mod)) {
				retainedMods.releaseAll();
				std::fill(std::begin(stageRetainIdx), std::end(stageRetainIdx), SIZE_MAX);
				return false;
			}
			stageRetainIdx[ls.slot] = retainedMods.size() - 1;
		}
		return true;
	};
	bool capFallback = false;
	if (wantLazy) {
		if (!failOnCompile) {
			// Pre-reserve retained-SPIR-V budget BEFORE primary compile so U2 cap fallback
			// compiles eagerly lowered in a single pass instead of double-compiling.
			if (!retainAllStages()) { capFallback = true; }
		} else {
			// Under FAIL_ON_PIPELINE_COMPILE_REQUIRED: 0-compression upfront cap check hits warm
			// eager cache in 1 pass when already at cap; under cap, defer retain until lookup hits.
			for (const auto& ls : lazyStages) {
				if (!ls.mod || !ls.pSS) { continue; }
				if (mvkModuleNeedsCapFallbackUnderFailOnCompile(_device, ls.mod)) {
					capFallback = true;
					break;
				}
			}
		}
	}

	const uint8_t effectivePrimaryMask = capFallback ? static_cast<uint8_t>(pipelineImmMask | pipelineMutMask) : plan.primaryMask;
	const auto& effectiveBiasMask = capFallback ? usedMutableLodBiasMask : plan.primaryLodBiasMask;
	const auto& effectiveRedMask  = capFallback ? usedMutableReductionMask : plan.primaryReductionMask;
	ctx.loweringMask = effectivePrimaryMask;
	ctx.hasActiveLodBiasMask = canEmulate;
	ctx.hasActiveReductionMask = canEmulate;
	ctx.activeLodBiasMask = effectiveBiasMask;
	ctx.activeReductionMask = effectiveRedMask;

	const VkResult preCompileResult = getConfigurationResult();
	compileGraphicsPipeline(pCreateInfo, reflectData, ctx,
							pVertexSS, pVertexFB, pTessCtlSS, pTessCtlFB, pTessEvalSS, pTessEvalFB,
							pGeometrySS, pGeometryFB, pFragmentSS, pFragmentFB, pTaskSS, pTaskFB, pMeshSS, pMeshFB);

	auto resetStageFB = [](VkPipelineCreationFeedback* fb) {
		if (fb) { fb->flags = 0; fb->duration = 0; }
	};
	auto resetAllStageFBs = [&]() {
		resetStageFB(pVertexFB);
		resetStageFB(pTessCtlFB);
		resetStageFB(pTessEvalFB);
		resetStageFB(pGeometryFB);
		resetStageFB(pFragmentFB);
		resetStageFB(pTaskFB);
		resetStageFB(pMeshFB);
	};

	// Fail-closed retry when SPIRV-Cross demoted a mapped color subpass input back to texture2d
	// (e.g., mixed helper-function param, subpass-input array, or OpImageQuerySamples):
	// recompile in unfused per-subpass mode so syncSubpassEncoderModeForBoundPipeline() flushes
	// prior writes to DRAM before texture2d reads!
	if (shouldAbortForFBFetchDemotion(ctx)) {
		ctx.releasePSOsAndSlab(getMTLDevice());
		_mtlVertexBuffers = {};
		_vkVertexBuffers = {};
		_translatedVertexBindings.clear();
		_zeroDivisorVertexBindings.clear();
		_vertexRobustnessAttrs.clear();

		resetAllStageFBs();
		if (preCompileResult == VK_SUCCESS) { clearConfigurationResult(); }

		const VkPipelineRenderingCreateInfo* pFallbackRendInfo = getRenderingCreateInfo(pCreateInfo);
		_fbFetchSnapshot.fbFetchSlotMap = {};
		_fbFetchSnapshot.requiresUnfusedSubpassSplit = _fbFetchSnapshot.useFramebufferFetch;
		_fbFetchSnapshot.usesLocalReadAttIdxOrder = false;
		_fbFetchSnapshot.groupDepthFormat = pFallbackRendInfo->depthAttachmentFormat;
		_fbFetchSnapshot.groupStencilFormat = pFallbackRendInfo->stencilAttachmentFormat;
		_fbFetchSnapshot.unifiedColorSlotCount = static_cast<uint8_t>(std::min(pFallbackRendInfo->colorAttachmentCount, kMVKMaxColorAttachmentCount));
		for (uint32_t u = 0; u < kMVKMaxColorAttachmentCount; ++u) {
			_fbFetchSnapshot.unifiedColorFormats[u] = (u < _fbFetchSnapshot.unifiedColorSlotCount && pFallbackRendInfo->pColorAttachmentFormats)
				? pFallbackRendInfo->pColorAttachmentFormats[u]
				: VK_FORMAT_UNDEFINED;
		}

		MVKGraphicsCompileContext retryCtx;
		retryCtx.loweringMask = ctx.loweringMask;
		retryCtx.isTwinCompile = false;
		retryCtx.robustBufferAccess = robustBufferAccess;
		retryCtx.allowSamplerRecordFC = canUseSamplerRecordFC(getRenderingCreateInfo(pCreateInfo)->viewMask);
		retryCtx.hasActiveLodBiasMask = ctx.hasActiveLodBiasMask;
		retryCtx.hasActiveReductionMask = ctx.hasActiveReductionMask;
		retryCtx.activeLodBiasMask = ctx.activeLodBiasMask;
		retryCtx.activeReductionMask = ctx.activeReductionMask;
		retryCtx.stageMutableLodBiasMask = ctx.stageMutableLodBiasMask;
		retryCtx.stageMutableReductionMask = ctx.stageMutableReductionMask;
		for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
			retryCtx.stageImmMask[s] = ctx.stageImmMask[s];
			retryCtx.stageMutMask[s] = ctx.stageMutMask[s];
		}
		retryCtx.vertexModule = _vertexModule;
		retryCtx.tessCtlModule = _tessCtlModule;
		retryCtx.tessEvalModule = _tessEvalModule;
		retryCtx.geometryModule = _geometryModule;
		retryCtx.fragmentModule = _fragmentModule;
		retryCtx.taskModule = _taskModule;
		retryCtx.meshModule = _meshModule;
		compileGraphicsPipeline(pCreateInfo, reflectData, retryCtx,
								pVertexSS, pVertexFB, pTessCtlSS, pTessCtlFB, pTessEvalSS, pTessEvalFB,
								pGeometrySS, pGeometryFB, pFragmentSS, pFragmentFB, pTaskSS, pTaskFB, pMeshSS, pMeshFB);
		ctx = std::move(retryCtx);
	}

	_primaryLoweringMask = effectivePrimaryMask;
	_primaryLodBiasMask = effectiveBiasMask;
	_primaryReductionMask = effectiveRedMask;
	if (wantLazy && ctx.hasValidPSOs) {
		if (!capFallback) {
			if (failOnCompile && !retainAllStages()) {
				// Rare mid-lookup concurrent cap-fill race under FAIL_ON_PIPELINE_COMPILE_REQUIRED:
				// discard primary Metal objects cleanly and return VK_PIPELINE_COMPILE_REQUIRED.
				ctx.releasePSOsAndSlab(getMTLDevice());
				ctx.hasValidPSOs = false;
				resetAllStageFBs();
				setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
			} else {
				auto state = std::make_unique<SLState>();
				state->mtlDevice = [getMTLDevice() retain];
				for (const auto& ls : lazyStages) {
					if (stageRetainIdx[ls.slot] == SIZE_MAX) { continue; }
					auto& dst = state->stages[ls.slot];
					dst.stageBit = ls.stageBit;
					dst.flags = ls.pSS->flags;
					dst.entryPointName = ls.pSS->pName ? ls.pSS->pName : "main";
					dst.hasRequiredSubgroupSize = mvkExtractRequiredSubgroupSize(ls.pSS, dst.requiredSubgroupSize);
					state->initialStagesMask |= static_cast<uint8_t>(1u << ls.slot);
					if (const VkSpecializationInfo* sp = ls.pSS->pSpecializationInfo) {
						dst.hasSpecInfo = true;
						if (sp->mapEntryCount && sp->pMapEntries) {
							dst.specEntries.assign(sp->pMapEntries, sp->pMapEntries + sp->mapEntryCount);
						}
						if (sp->dataSize && sp->pData) {
							const char* bytes = static_cast<const char*>(sp->pData);
							dst.specData.assign(bytes, bytes + sp->dataSize);
						}
					}
				}
				state->reflectData = reflectData;
				const VkPipelineRenderingCreateInfo* pRendInfo = getRenderingCreateInfo(pCreateInfo);
				state->viewMask = pRendInfo->viewMask;
				if (pRendInfo->colorAttachmentCount && pRendInfo->pColorAttachmentFormats) {
					state->colorAttachmentFormats.assign(pRendInfo->pColorAttachmentFormats,
														 pRendInfo->pColorAttachmentFormats + pRendInfo->colorAttachmentCount);
				}
				state->depthAttachmentFormat = pRendInfo->depthAttachmentFormat;
				state->stencilAttachmentFormat = pRendInfo->stencilAttachmentFormat;
				state->fbFetchSnapshot = _fbFetchSnapshot;

				if (!_isMeshShaderPipeline && pCreateInfo->pInputAssemblyState) {
					state->hasInputAssemblyState = true;
					state->iaTopology = pCreateInfo->pInputAssemblyState->topology;
					state->iaPrimitiveRestartEnable = pCreateInfo->pInputAssemblyState->primitiveRestartEnable;
				}
				if (_isTessellationPipeline && pCreateInfo->pTessellationState) {
					state->hasTessState = true;
					state->patchControlPoints = pCreateInfo->pTessellationState->patchControlPoints;
					for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pTessellationState->pNext; next; next = next->pNext) {
						if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO) {
							state->hasTessDomainOrigin = true;
							state->tessDomainOrigin = ((const VkPipelineTessellationDomainOriginStateCreateInfo*)next)->domainOrigin;
							break;
						}
					}
				}
				if (!_isMeshShaderPipeline && pCreateInfo->pVertexInputState) {
					const auto* pVI = pCreateInfo->pVertexInputState;
					state->hasVertexInputState = true;
					if (pVI->vertexBindingDescriptionCount && pVI->pVertexBindingDescriptions) {
						state->vbDescs.assign(pVI->pVertexBindingDescriptions,
											  pVI->pVertexBindingDescriptions + pVI->vertexBindingDescriptionCount);
					}
					if (pVI->vertexAttributeDescriptionCount && pVI->pVertexAttributeDescriptions) {
						state->vaDescs.assign(pVI->pVertexAttributeDescriptions,
											  pVI->pVertexAttributeDescriptions + pVI->vertexAttributeDescriptionCount);
					}
					for (const auto* next = (const VkBaseInStructure*)pVI->pNext; next; next = next->pNext) {
						if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO) {
							const auto* pDiv = (const VkPipelineVertexInputDivisorStateCreateInfo*)next;
							state->hasVbDivisors = true;
							if (pDiv->vertexBindingDivisorCount && pDiv->pVertexBindingDivisors) {
								state->vbDivisors.assign(pDiv->pVertexBindingDivisors,
														 pDiv->pVertexBindingDivisors + pDiv->vertexBindingDivisorCount);
							}
							break;
						}
					}
				}
				state->depthClipNegativeOneToOne = isDepthClipNegativeOneToOne(pCreateInfo);
				state->gsRasterizationStream = _gsRasterizationStream;
				state->robustBufferAccess = robustBufferAccess;

				if (_isRasterizing && pCreateInfo->pMultisampleState) {
					const auto* pMS = pCreateInfo->pMultisampleState;
					state->hasMultisampleState = true;
					state->rasterizationSamples = pMS->rasterizationSamples;
					if (pMS->pSampleMask) {
						state->hasSampleMask = true;
						state->sampleMask0 = pMS->pSampleMask[0];
					}
					state->alphaToCoverageEnable = pMS->alphaToCoverageEnable;
					state->alphaToOneEnable = pMS->alphaToOneEnable;
					state->sampleShadingEnable = pMS->sampleShadingEnable;
					state->minSampleShading = pMS->minSampleShading;
				}
				if (_isRasterizingColor && pCreateInfo->pColorBlendState) {
					const auto* pCB = pCreateInfo->pColorBlendState;
					state->hasColorBlendState = true;
					state->logicOpEnable = pCB->logicOpEnable;
					state->logicOp = pCB->logicOp;
					if (pCB->attachmentCount) {
						if (pCB->pAttachments) {
							state->blendAttachments.assign(pCB->pAttachments, pCB->pAttachments + pCB->attachmentCount);
						} else {
							state->blendAttachments.resize(pCB->attachmentCount);
						}
					}
				}
				state->usedMutableLodBiasMask = usedMutableLodBiasMask;
				state->usedMutableReductionMask = usedMutableReductionMask;
				state->stageMutableLodBiasMask = ctx.stageMutableLodBiasMask;
				state->stageMutableReductionMask = ctx.stageMutableReductionMask;
				for (uint32_t s = 0; s < _descriptorSetCount && s < kMVKMaxDescriptorSetCount; s++) {
					const MVKDescriptorSetLayout* dsl = _layout->getEffectiveDescriptorSetLayout(s);
					state->dslSamplerHashes[s] = dsl ? dsl->samplerLayoutHash() : 0ull;
				}
				state->pipelineLoweringKey = pipelineKey;
				state->livePipelineCache = _pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
				for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
					state->stageImmMask[s] = ctx.stageImmMask[s];
					state->stageMutMask[s] = ctx.stageMutMask[s];
				}
				state->slots[0].needed.store(plan.needTwinC13, std::memory_order_release);
				state->slots[0].loweringMask = plan.twinC13Mask;
				state->slots[1].needed.store(plan.needTwinC13Wide, std::memory_order_release);
				state->slots[1].loweringMask = plan.twinC13WideMask;
				state->slots[2].needed.store(plan.needTwinRed, std::memory_order_release);
				state->slots[2].loweringMask = plan.twinRedMask;
				state->slots[3].needed.store(plan.needTwinRedWide, std::memory_order_release);
				state->slots[3].loweringMask = plan.twinRedWideMask;
				state->pendingModuleSlotsMask = (plan.needTwinC13 ? 1u : 0u) |
				                                (plan.needTwinC13Wide ? 2u : 0u) |
				                                (plan.needTwinRed ? 4u : 0u) |
				                                (plan.needTwinRedWide ? 8u : 0u);
				for (uint32_t s = 0; s < SLState::kStageCount; s++) {
					if (stageRetainIdx[s] != SIZE_MAX) {
						state->stages[s].retainedModule = retainedMods.detach(stageRetainIdx[s]);
					}
				}
				_samplerLowering = std::move(state);
			}
		} else {
			mvkRecordCapFallbackPipelineSamplerMasks(_device, _pipelineCache, pipelineKey, pipelineMutMask,
			                                         usedMutableLodBiasMask, usedMutableReductionMask);
		}
	}

	for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
		_stageResources[s] = std::move(ctx.stageResources[s]);
	}
	_usesGSDirectBind = _stageResources[kMVKShaderStageGeometry].usesStageDirectBind;
	_gsArgBufFallback = std::move(ctx.gsArgBufFallback);
	_mtlPipelineState = ctx.mainPSO;
	_multiviewMTLPipelineStates = std::move(ctx.multiviewPSOs);
	if (ctx.tessVertexStageState) {
		_feederBank.storeEager(0u, ctx.tessVertexStageState);
		ctx.tessVertexStageState = nil;
	}
	if (ctx.lazyFeederDesc16) {
		std::shared_ptr<MVKLivePipelineCacheHandle> livePC =
			(_pipelineCache && !_pipelineCache->isExternallySynchronized()) ? _pipelineCache->getLiveHandle() : nullptr;
		_feederBank.armLazyIndex16(ctx.lazyFeederDesc16, std::move(livePC), hasShaderSubstitute());
		ctx.lazyFeederDesc16 = nil;
	} else if (ctx.tessVertexStageIndex16State) {
		_feederBank.storeEager(1u, ctx.tessVertexStageIndex16State);
		ctx.tessVertexStageIndex16State = nil;
	}
	if (ctx.tessVertexStageIndex32State) {
		_feederBank.storeEager(2u, ctx.tessVertexStageIndex32State);
		ctx.tessVertexStageIndex32State = nil;
	}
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
		_meshSlabSlot.samplerRecordFCs = std::move(ctx.meshSlabSamplerRecordFCs);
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

	if (_hasValidMTLPipelineStates && ctx.renderTemplateDesc &&
	    (!ctx.specStageSRFCs[0].empty() || !ctx.specStageSRFCs[1].empty())) {
		MVKSamplerRecordSpecCache::StageInit vsInit;
		vsInit.mtlLibrary = ctx.specStageMTLLib[0];
		vsInit.baseFCValues = ctx.specStageBaseFCVals[0];
		vsInit.functionName = ctx.specStageFnName[0];
		vsInit.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
			ctx.specStageSRFCs[0].data(), ctx.specStageSRFCs[0].size());
		MVKSamplerRecordSpecCache::StageInit fsInit;
		fsInit.mtlLibrary = ctx.specStageMTLLib[1];
		fsInit.baseFCValues = ctx.specStageBaseFCVals[1];
		fsInit.functionName = ctx.specStageFnName[1];
		fsInit.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
			ctx.specStageSRFCs[1].data(), ctx.specStageSRFCs[1].size());
		std::shared_ptr<MVKLivePipelineCacheHandle> livePC =
			_pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
		_primarySpecCache = MVKSamplerRecordSpecCache::createGraphics(
			_device, _layout, ctx.renderTemplateDesc, _plainPSOSupportsICB,
			vsInit, fsInit, std::move(livePC), hasShaderSubstitute(), pipelineKey);
	}
	ctx.releaseSpecCapture(getMTLDevice());

	if (pPipelineFB) {
		if ( _hasValidMTLPipelineStates ) {
			mvkEnableFlags(pPipelineFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		}
		pPipelineFB->duration = mvkGetElapsedNanoseconds(pipelineStart);
	}
}

MVKSamplerLoweringSlot MVKGraphicsPipeline::resolveSamplerLoweringSlot(const MVKDynamicSamplerLoweringReq& dynReq) {
	if (!_samplerLowering || dynReq.needsMask == 0) { return MVKSamplerLoweringSlot::Primary; }
	const bool needRed = ((dynReq.needsMask & kMVKSamplerLowerReduction) != 0) &&
	                     !mvkCoversSamplerMask(dynReq.activeReductionMask, _primaryReductionMask);
	const bool needBias = ((dynReq.needsMask & kMVKSamplerLowerLodBias) != 0) &&
	                      !mvkCoversSamplerMask(dynReq.activeLodBiasMask, _primaryLodBiasMask);
	if (needRed) {
		if (_samplerLowering->slots[2].needed.load(std::memory_order_acquire) &&
		    ensureLazySlotCompiled(MVKSamplerLoweringSlot::TwinRed, &dynReq.activeLodBiasMask, &dynReq.activeReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeReductionMask, _samplerLowering->slots[2].compiledReductionMask) &&
		    (((dynReq.needsMask & kMVKSamplerLowerLodBias) == 0) ||
		     mvkCoversSamplerMask(dynReq.activeLodBiasMask, _samplerLowering->slots[2].compiledBiasMask))) {
			return MVKSamplerLoweringSlot::TwinRed;
		}
		if (_samplerLowering->slots[3].needed.load(std::memory_order_acquire) &&
		    ensureLazySlotCompiled(MVKSamplerLoweringSlot::TwinRedWide, &_samplerLowering->usedMutableLodBiasMask, &_samplerLowering->usedMutableReductionMask)) {
			return MVKSamplerLoweringSlot::TwinRedWide;
		}
	}
	if (needBias && !needRed) {
		if (_samplerLowering->slots[0].needed.load(std::memory_order_acquire) &&
		    ensureLazySlotCompiled(MVKSamplerLoweringSlot::TwinC13, &dynReq.activeLodBiasMask, &_primaryReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeLodBiasMask, _samplerLowering->slots[0].compiledBiasMask)) {
			return MVKSamplerLoweringSlot::TwinC13;
		}
		if (_samplerLowering->slots[1].needed.load(std::memory_order_acquire) &&
		    ensureLazySlotCompiled(MVKSamplerLoweringSlot::TwinC13Wide, &_samplerLowering->usedMutableLodBiasMask, &_primaryReductionMask)) {
			return MVKSamplerLoweringSlot::TwinC13Wide;
		}
	}
	return MVKSamplerLoweringSlot::Primary;
}

bool MVKGraphicsPipeline::ensureLazySlotCompiled(MVKSamplerLoweringSlot slot,
												 const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerBiasMask,
												 const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerReductionMask) {
	if (slot == MVKSamplerLoweringSlot::Primary) { return _hasValidMTLPipelineStates; }
	using SLState = MVKGraphicsPipelineSamplerLoweringState;
	SLState* state = _samplerLowering.get();
	uint32_t slotIdx = mvkSamplerTwinSlotIndex(slot);
	if (!state || slotIdx >= 4u) { return false; }
	SLState::TwinSlot& ts = state->slots[slotIdx];
	if (!ts.needed.load(std::memory_order_acquire)) { return false; }
	if (ts.compileState.load(std::memory_order_acquire) == 2) {
		return ts.hasValidPSOs;
	}

	uint8_t expected = 0;
	if (ts.compileState.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
		MVKGraphicsCompileContext twinCtx;
		twinCtx.loweringMask = ts.loweringMask;
		twinCtx.isTwinCompile = true;
		twinCtx.robustBufferAccess = state->robustBufferAccess;
		twinCtx.allowSamplerRecordFC = canUseSamplerRecordFC(state->viewMask);
		twinCtx.livePipelineCache = state->livePipelineCache;
		twinCtx.stageMutableLodBiasMask = state->stageMutableLodBiasMask;
		twinCtx.stageMutableReductionMask = state->stageMutableReductionMask;
		std::array<uint64_t, kMVKMaxDescriptorSetCount> targetBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> targetRedMask = {};
		if (slot == MVKSamplerLoweringSlot::TwinC13) {
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				uint64_t obs = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
				uint64_t trig = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
				targetBiasMask[s] = (_primaryLodBiasMask[s] | obs | trig) & state->usedMutableLodBiasMask[s];
				targetRedMask[s] = _primaryReductionMask[s] & state->usedMutableReductionMask[s];
			}
		} else if (slot == MVKSamplerLoweringSlot::TwinC13Wide) {
			targetBiasMask = state->usedMutableLodBiasMask;
			targetRedMask = _primaryReductionMask;
		} else if (slot == MVKSamplerLoweringSlot::TwinRed) {
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				uint64_t obsBias = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
				uint64_t trigBias = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
				targetBiasMask[s] = (_primaryLodBiasMask[s] | obsBias | trigBias) & state->usedMutableLodBiasMask[s];
				uint64_t obsRed = _device->getObservedReductionMask(state->dslSamplerHashes[s]);
				uint64_t trigRed = triggerReductionMask ? (*triggerReductionMask)[s] : 0ull;
				targetRedMask[s] = (_primaryReductionMask[s] | obsRed | trigRed) & state->usedMutableReductionMask[s];
			}
		} else if (slot == MVKSamplerLoweringSlot::TwinRedWide) {
			targetBiasMask = state->usedMutableLodBiasMask;
			targetRedMask = state->usedMutableReductionMask;
		}
		twinCtx.hasActiveLodBiasMask = true;
		twinCtx.activeLodBiasMask = targetBiasMask;
		twinCtx.hasActiveReductionMask = true;
		twinCtx.activeReductionMask = targetRedMask;
		for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
			twinCtx.stageImmMask[s] = state->stageImmMask[s];
			twinCtx.stageMutMask[s] = state->stageMutMask[s];
		}

		MVKShaderModule* snapMods[SLState::kStageCount] = {};
		uint8_t presentMask = 0;
		bool slotActive = false;
		{
			std::lock_guard<std::mutex> modGuard(state->retainReleaseLock);
			slotActive = (state->pendingModuleSlotsMask & static_cast<uint8_t>(1u << slotIdx)) != 0;
			if (slotActive) {
				for (uint32_t i = 0; i < SLState::kStageCount; i++) {
					snapMods[i] = state->stages[i].retainedModule;
					if (snapMods[i]) {
						presentMask |= static_cast<uint8_t>(1u << i);
					}
				}
			}
		}
		bool modulesAlive = slotActive && ((presentMask & state->initialStagesMask) == state->initialStagesMask);
		twinCtx.vertexModule   = snapMods[SLState::kStageVertex];
		twinCtx.tessCtlModule  = snapMods[SLState::kStageTessCtl];
		twinCtx.tessEvalModule = snapMods[SLState::kStageTessEval];
		twinCtx.geometryModule = snapMods[SLState::kStageGeometry];
		twinCtx.fragmentModule = snapMods[SLState::kStageFragment];
		twinCtx.taskModule     = snapMods[SLState::kStageTask];
		twinCtx.meshModule     = snapMods[SLState::kStageMesh];

		if (!modulesAlive) {
			twinCtx.hasValidPSOs = false;
		} else {
		@autoreleasepool {
			VkSpecializationInfo stageSpecs[SLState::kStageCount] = {};
			VkPipelineShaderStageRequiredSubgroupSizeCreateInfo stageReqSizes[SLState::kStageCount] = {};
			VkPipelineShaderStageCreateInfo stageCIs[SLState::kStageCount] = {};
			VkPipelineShaderStageCreateInfo activeStages[SLState::kStageCount] = {};
			uint32_t activeCount = 0;
			const VkPipelineShaderStageCreateInfo* stagePtrs[SLState::kStageCount] = {};

			for (uint32_t i = 0; i < SLState::kStageCount; i++) {
				const auto& src = state->stages[i];
				if (!snapMods[i]) { continue; }
				auto& ci = stageCIs[i];
				ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
				ci.flags = src.flags;
				ci.stage = src.stageBit;
				ci.module = (VkShaderModule)snapMods[i];
				ci.pName = src.entryPointName.c_str();
				if (src.hasRequiredSubgroupSize) {
					stageReqSizes[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
					stageReqSizes[i].pNext = nullptr;
					stageReqSizes[i].requiredSubgroupSize = src.requiredSubgroupSize;
					ci.pNext = &stageReqSizes[i];
				}
				if (src.hasSpecInfo) {
					stageSpecs[i].mapEntryCount = static_cast<uint32_t>(src.specEntries.size());
					stageSpecs[i].pMapEntries = src.specEntries.data();
					stageSpecs[i].dataSize = src.specData.size();
					stageSpecs[i].pData = src.specData.data();
					ci.pSpecializationInfo = &stageSpecs[i];
				}
				stagePtrs[i] = &ci;
				activeStages[activeCount++] = ci;
			}

			VkPipelineRenderingCreateInfo synthRendInfo = {};
			synthRendInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			synthRendInfo.viewMask = state->viewMask;
			synthRendInfo.colorAttachmentCount = static_cast<uint32_t>(state->colorAttachmentFormats.size());
			synthRendInfo.pColorAttachmentFormats = state->colorAttachmentFormats.data();
			synthRendInfo.depthAttachmentFormat = state->depthAttachmentFormat;
			synthRendInfo.stencilAttachmentFormat = state->stencilAttachmentFormat;

			VkPipelineInputAssemblyStateCreateInfo synthIA = {};
			synthIA.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			synthIA.topology = state->iaTopology;
			synthIA.primitiveRestartEnable = state->iaPrimitiveRestartEnable;

			VkPipelineTessellationDomainOriginStateCreateInfo synthTessDom = {};
			synthTessDom.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO;
			synthTessDom.domainOrigin = state->tessDomainOrigin;

			VkPipelineTessellationStateCreateInfo synthTess = {};
			synthTess.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
			synthTess.pNext = state->hasTessDomainOrigin ? &synthTessDom : nullptr;
			synthTess.patchControlPoints = state->patchControlPoints;

			VkPipelineVertexInputDivisorStateCreateInfo synthVIDiv = {};
			synthVIDiv.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO;
			synthVIDiv.vertexBindingDivisorCount = static_cast<uint32_t>(state->vbDivisors.size());
			synthVIDiv.pVertexBindingDivisors = state->vbDivisors.data();

			VkPipelineVertexInputStateCreateInfo synthVI = {};
			synthVI.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			synthVI.pNext = state->hasVbDivisors ? &synthVIDiv : nullptr;
			synthVI.vertexBindingDescriptionCount = static_cast<uint32_t>(state->vbDescs.size());
			synthVI.pVertexBindingDescriptions = state->vbDescs.data();
			synthVI.vertexAttributeDescriptionCount = static_cast<uint32_t>(state->vaDescs.size());
			synthVI.pVertexAttributeDescriptions = state->vaDescs.data();

			VkPipelineViewportDepthClipControlCreateInfoEXT synthDepthClip = {};
			synthDepthClip.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT;
			synthDepthClip.negativeOneToOne = VK_TRUE;

			VkPipelineViewportStateCreateInfo synthVP = {};
			synthVP.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			synthVP.pNext = &synthDepthClip;

			VkPipelineRasterizationStateStreamCreateInfoEXT synthRastStream = {};
			synthRastStream.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT;
			synthRastStream.rasterizationStream = state->gsRasterizationStream;

			VkPipelineRasterizationStateCreateInfo synthRast = {};
			synthRast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			synthRast.pNext = (state->gsRasterizationStream != 0) ? &synthRastStream : nullptr;

			VkPipelineMultisampleStateCreateInfo synthMS = {};
			synthMS.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			synthMS.rasterizationSamples = state->rasterizationSamples;
			synthMS.sampleShadingEnable = state->sampleShadingEnable;
			synthMS.minSampleShading = state->minSampleShading;
			synthMS.pSampleMask = state->hasSampleMask ? &state->sampleMask0 : nullptr;
			synthMS.alphaToCoverageEnable = state->alphaToCoverageEnable;
			synthMS.alphaToOneEnable = state->alphaToOneEnable;

			VkPipelineColorBlendStateCreateInfo synthCB = {};
			synthCB.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			synthCB.logicOpEnable = state->logicOpEnable;
			synthCB.logicOp = state->logicOp;
			synthCB.attachmentCount = static_cast<uint32_t>(state->blendAttachments.size());
			synthCB.pAttachments = state->blendAttachments.data();

			VkGraphicsPipelineCreateInfo synthCI = {};
			synthCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			synthCI.pNext = &synthRendInfo;
			synthCI.stageCount = activeCount;
			synthCI.pStages = activeStages;
			synthCI.pVertexInputState = state->hasVertexInputState ? &synthVI : nullptr;
			synthCI.pInputAssemblyState = state->hasInputAssemblyState ? &synthIA : nullptr;
			synthCI.pTessellationState = state->hasTessState ? &synthTess : nullptr;
			synthCI.pViewportState = state->depthClipNegativeOneToOne ? &synthVP : nullptr;
			synthCI.pRasterizationState = (state->gsRasterizationStream != 0) ? &synthRast : nullptr;
			synthCI.pMultisampleState = state->hasMultisampleState ? &synthMS : nullptr;
			synthCI.pColorBlendState = state->hasColorBlendState ? &synthCB : nullptr;
			synthCI.layout = (VkPipelineLayout)_layout;
			synthCI.renderPass = VK_NULL_HANDLE;

			compileGraphicsPipeline(&synthCI, state->reflectData, twinCtx,
									stagePtrs[SLState::kStageVertex], nullptr,
									stagePtrs[SLState::kStageTessCtl], nullptr,
									stagePtrs[SLState::kStageTessEval], nullptr,
									stagePtrs[SLState::kStageGeometry], nullptr,
									stagePtrs[SLState::kStageFragment], nullptr,
									stagePtrs[SLState::kStageTask], nullptr,
									stagePtrs[SLState::kStageMesh], nullptr);

			for (uint32_t stage = kMVKShaderStageVertex; stage <= kMVKShaderStageFragment; stage++) {
				if (!twinCtx.stageResources[stage].usesStageDirectBind) {
					twinCtx.stageResources[stage].implicitBuffers.ids[MVKImplicitBuffer::PushConstant] =
						_layout->getPushConstantResourceIndex(static_cast<MVKShaderStage>(stage));
				}
			}
			if (!twinCtx.hasValidPSOs) {
				twinCtx.releasePSOsAndSlab(getMTLDevice());
				MVKLogError("Graphics lazy sampler-lowering twin (mask=0x%x) could not be compiled; falling back to primary pipeline.", ts.loweringMask);
			}
		}
		}

		std::unique_ptr<MVKSamplerRecordSpecCache> twinSpecCache;
		if (twinCtx.hasValidPSOs) {
			if (twinCtx.renderTemplateDesc &&
			    (!twinCtx.specStageSRFCs[0].empty() || !twinCtx.specStageSRFCs[1].empty())) {
				MVKSamplerRecordSpecCache::StageInit vsInit;
				vsInit.mtlLibrary = twinCtx.specStageMTLLib[0];
				vsInit.baseFCValues = twinCtx.specStageBaseFCVals[0];
				vsInit.functionName = twinCtx.specStageFnName[0];
				vsInit.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
					twinCtx.specStageSRFCs[0].data(), twinCtx.specStageSRFCs[0].size());
				MVKSamplerRecordSpecCache::StageInit fsInit;
				fsInit.mtlLibrary = twinCtx.specStageMTLLib[1];
				fsInit.baseFCValues = twinCtx.specStageBaseFCVals[1];
				fsInit.functionName = twinCtx.specStageFnName[1];
				fsInit.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
					twinCtx.specStageSRFCs[1].data(), twinCtx.specStageSRFCs[1].size());
				twinSpecCache = MVKSamplerRecordSpecCache::createGraphics(
					_device, _layout, twinCtx.renderTemplateDesc, twinCtx.plainPSOSupportsICB,
					vsInit, fsInit, state->livePipelineCache, hasShaderSubstitute(),
					state->pipelineLoweringKey ^ static_cast<uint64_t>(slotIdx + 1u));
			}
			twinCtx.releaseSpecCapture(getMTLDevice());
			// Publish companion and feeder slot fields under their leaf locks strictly BEFORE acquiring
			// waitLock to publish compileState=2 (disjoint leaf lock ordering).
			{
				std::lock_guard<std::mutex> slabLock(ts.meshSlabSlot.lock);
				ts.meshSlabSlot.companionDesc = twinCtx.meshSlabCompanionDesc;
				ts.meshSlabSlot.mslLibrary = twinCtx.meshSlabMSLLibrary;
				ts.meshSlabSlot.slabMTLFunction = twinCtx.meshSlabMTLFunction;
				ts.meshSlabSlot.slabPSO = twinCtx.meshSlabCompanionPSO;
				ts.meshSlabSlot.icbPSO = twinCtx.meshICBCompanionPSO;
				ts.meshSlabSlot.companionTried = twinCtx.meshSlabCompanionTried;
				ts.meshSlabSlot.fnName = std::move(twinCtx.meshSlabFnName);
				ts.meshSlabSlot.specEntries = std::move(twinCtx.meshSlabSpecEntries);
				ts.meshSlabSlot.specData = std::move(twinCtx.meshSlabSpecData);
				ts.meshSlabSlot.samplerRecordFCs = std::move(twinCtx.meshSlabSamplerRecordFCs);
				ts.meshSlabSlot.emitsDispatch = twinCtx.meshSlabEmitsDispatch;
				ts.meshSlabSlot.needsSpecConst = twinCtx.meshSlabNeedsSpecConst;
				ts.meshSlabSlot.specConstID = twinCtx.meshSlabSpecConstID;
				ts.meshSlabSlot.publishedSlabPSO.store(ts.meshSlabSlot.slabPSO, std::memory_order_relaxed);
				ts.meshSlabSlot.slabReady.store(ts.meshSlabSlot.companionTried, std::memory_order_release);
				ts.meshSlabSlot.publishedICBPSO.store(ts.meshSlabSlot.icbPSO, std::memory_order_relaxed);
				ts.meshSlabSlot.icbState.store(twinCtx.meshICBCompanionState, std::memory_order_release);
			}
			if (twinCtx.tessVertexStageState) {
				ts.feederBank.storeEager(0u, twinCtx.tessVertexStageState);
				twinCtx.tessVertexStageState = nil;
			}
			if (twinCtx.lazyFeederDesc16) {
				ts.feederBank.armLazyIndex16(twinCtx.lazyFeederDesc16, state->livePipelineCache, hasShaderSubstitute());
				twinCtx.lazyFeederDesc16 = nil;
			} else if (twinCtx.tessVertexStageIndex16State) {
				ts.feederBank.storeEager(1u, twinCtx.tessVertexStageIndex16State);
				twinCtx.tessVertexStageIndex16State = nil;
			}
			if (twinCtx.tessVertexStageIndex32State) {
				ts.feederBank.storeEager(2u, twinCtx.tessVertexStageIndex32State);
				twinCtx.tessVertexStageIndex32State = nil;
			}
		}
		{
			std::lock_guard<std::mutex> guard(ts.waitLock);
			if (twinCtx.hasValidPSOs) {
				for (uint32_t s = 0; s <= kMVKShaderStageFragment; s++) {
					ts.stageResources[s] = std::move(twinCtx.stageResources[s]);
				}
				ts.mtlPipelineState = twinCtx.mainPSO;
				ts.multiviewMTLPipelineStates = std::move(twinCtx.multiviewPSOs);
				ts.tessControlStageState = twinCtx.tessControlStageState;
				ts.gsArgBufFallback = std::move(twinCtx.gsArgBufFallback);
				ts.specCache = std::move(twinSpecCache);
				ts.plainPSOSupportsICB = twinCtx.plainPSOSupportsICB;
				ts.meshPSOSupportsICB = twinCtx.meshPSOSupportsICB;
				ts.compiledBiasMask = targetBiasMask;
				ts.compiledReductionMask = targetRedMask;
				ts.hasValidPSOs = true;
			} else {
				ts.hasValidPSOs = false;
			}
			ts.compileState.store(2, std::memory_order_release);
		}
		ts.waitCV.notify_all();

		if (ts.hasValidPSOs) {
			if (slot == MVKSamplerLoweringSlot::TwinC13 || slot == MVKSamplerLoweringSlot::TwinC13Wide) {
				mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
			} else if (slot == MVKSamplerLoweringSlot::TwinRed || slot == MVKSamplerLoweringSlot::TwinRedWide) {
				mvkRecordLiveCachePipelineReductionMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledReductionMask);
				if (mvkAnySamplerBit(ts.compiledBiasMask)) {
					mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
				}
			}
		}

		bool releaseNow = false;
		if (slotActive) {
			std::lock_guard<std::mutex> relGuard(state->retainReleaseLock);
			uint8_t clearBits = static_cast<uint8_t>(1u << slotIdx);
			if (slot == MVKSamplerLoweringSlot::TwinC13 && ts.hasValidPSOs &&
			    state->slots[1].compileState.load(std::memory_order_acquire) == 0 &&
			    mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask)) {
				state->slots[1].needed.store(false, std::memory_order_release);
				clearBits |= static_cast<uint8_t>(1u << 1);
			}
			if (slot == MVKSamplerLoweringSlot::TwinRed && ts.hasValidPSOs &&
			    state->slots[3].compileState.load(std::memory_order_acquire) == 0 &&
			    mvkCoversSamplerMask(state->usedMutableReductionMask, ts.compiledReductionMask) &&
			    ((state->slots[3].loweringMask & kMVKSamplerLowerLodBias) == 0 ||
			     mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask))) {
				state->slots[3].needed.store(false, std::memory_order_release);
				clearBits |= static_cast<uint8_t>(1u << 3);
			}
			state->pendingModuleSlotsMask &= static_cast<uint8_t>(~clearBits);
			releaseNow = (state->pendingModuleSlotsMask == 0);
		}
		if (releaseNow) {
			state->releaseRetainedModules();
		}
	} else {
		std::unique_lock<std::mutex> waitGuard(ts.waitLock);
		ts.waitCV.wait(waitGuard, [&] { return ts.compileState.load(std::memory_order_acquire) == 2; });
	}

	return ts.hasValidPSOs;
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
	ctx.vertexModule->populateCanonicalFixedSpecConstants(pVertexSS->pSpecializationInfo, false, &vtxReflectCfg);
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
	ctx.tessEvalModule->populateCanonicalFixedSpecConstants(pTessEvalSS->pSpecializationInfo, false, &teReflectCfg);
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
	ctx.vertexModule->populateCanonicalFixedSpecConstants(pVertexSS->pSpecializationInfo, false, &vtxReflectCfg);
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
	ctx.geometryModule->populateCanonicalFixedSpecConstants(pGeometrySS->pSpecializationInfo, false, &gsReflectCfg);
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
	dst.options.mslOptions.atomic64_lock_table_buffer_index = src[MVKImplicitBuffer::Atomic64LockTable];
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
	if (ctx.allowSamplerRecordFC && !funcRslts.samplerRecordFCs.empty() && rawMTLLib) {
		ctx.specStageMTLLib[0] = [rawMTLLib retain];
		ctx.specStageBaseFCVals[0] = baseFCVals;
		baseFCVals = nil;
		ctx.specStageFnName[0] = funcRslts.entryPoint.mtlFunctionName;
		ctx.specStageSRFCs[0] = funcRslts.samplerRecordFCs;
	}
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
		std::vector<mvk::SamplerRecordDescriptor> savedSamplerRecordDescriptors;

		explicit MVKScopedGeometryShaderConfigGuard(SPIRVToMSLConversionConfiguration& c)
			: cfg(c),
			  savedOptions(c.options),
			  savedDiscreteSets(c.discreteDescriptorSets),
			  savedResourceBindings(c.resourceBindings),
			  savedDynamicBufferDescriptors(c.dynamicBufferDescriptors),
			  savedSamplerRecordDescriptors(c.samplerRecordDescriptors) {}

		~MVKScopedGeometryShaderConfigGuard() {
			if (mvkGSTestLeakShaderConfig()) {
				cfg.options.mslOptions.enable_point_size_builtin = savedOptions.mslOptions.enable_point_size_builtin;
				cfg.options.mslOptions.enable_point_size_default = savedOptions.mslOptions.enable_point_size_default;
				return;
			}
			cfg.options = std::move(savedOptions);
			cfg.discreteDescriptorSets = std::move(savedDiscreteSets);
			cfg.resourceBindings = std::move(savedResourceBindings);
			cfg.dynamicBufferDescriptors = std::move(savedDynamicBufferDescriptors);
			cfg.samplerRecordDescriptors = std::move(savedSamplerRecordDescriptors);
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
	                       !mvkGSTestDisableDirectBind() &&
	                       !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
	                       (!_layout || !_layout->hasDescriptorBuffer()) &&
	                       ctx.geometryModule && !ctx.geometryModule->hasDirectMSLLibrary();
	std::shared_ptr<const std::vector<uint32_t>> gsSPVSnap =
		useGSDirectBind ? ctx.geometryModule->getSPIRVSnapshot() : nullptr;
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
					if (!dsl->hasGeometryDirectBindBindings()) {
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
			ctx.geometryModule->prepareShaderConfig(&fallbackCfgSnap, pGeometrySS->pSpecializationInfo);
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
				MVKDescriptorGPULayout directLayout =
					(desc.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
						? MVKDescriptorGPULayout::AccelStruct
						: getBindingLayout(desc);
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
		!mvkMeshTestNoTGMultipleHint() &&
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
			if (binding == kBufferSizeBufferBinding || binding == kSamplerRecordsBufferBinding) { continue; }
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
				fbSlot->livePipelineCache = ctx.livePipelineCache;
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
		ctx.meshSlabSamplerRecordFCs = func.shaderConversionResults.samplerRecordFCs;
		const VkSpecializationInfo* pSpec = pMeshSS->pSpecializationInfo;
		if (pSpec && pSpec->mapEntryCount > 0 && pSpec->pData) {
			ctx.meshSlabSpecEntries.assign(pSpec->pMapEntries, pSpec->pMapEntries + pSpec->mapEntryCount);
			auto* pData = (const char*)pSpec->pData;
			ctx.meshSlabSpecData.assign(pData, pData + pSpec->dataSize);
		}
		if (!mvkMeshTestNoSlabCompanion()) {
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
				MVKSamplerReductionCompileSink* slabSink = (!ctx.isTwinCompile && !failOnCompile)
					? new MVKSamplerReductionCompileSink(_device)
					: nullptr;
				MVKMTLFunction slabFunc = getMTLFunction(shaderConfig, &slabStageInfo,
														 pMeshFB ? &slabFB : nullptr,
														 ctx.meshModule, "MeshSlabCompanion", ctx,
														 nullptr, slabSink);
				if (slabSink) { slabSink->destroy(); }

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
	MTLSize meshTGSize = mvkMeshTestRawReflectTGSize()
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
		!mvkMeshTestNoTGMultipleHint() &&
		(mvkIsAnyFlagEnabled(pMeshSS->flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ||
		 (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU && meshTgThreads % 32 == 0));

	// The mesh module rides the Geometry slot; its resource bindings carry the Geometry tag (slot
	// alias) and the converter re-tags a copy to MeshEXT for spirv-cross — so populate on Geometry.
	// The knob moves BOTH calls to the Vertex slot together — self-consistent, and exactly
	// the shape a copy-paste regression from the task site below would take.
	MVKShaderStage meshSlot = mvkMeshTestMeshOnVertexSlot() ? kMVKShaderStageVertex : kMVKShaderStageGeometry;
	populateResourceUsage(ctx.stageResources[meshSlot], shaderConfig, funcRslts, spv::ExecutionModelGeometry, this);
	_layout->populateBindOperations(ctx.stageResources[meshSlot].bindScript, shaderConfig, spv::ExecutionModelGeometry);

	if (rastDisabled) {
		pFragmentSS = nullptr;
	}
	if ( !verifyImplicitBuffers(kMVKShaderStageGeometry, ctx) ) { return false; }
	// Mark ONLY the device-immutable RobustZero buffer slot immutable (all descriptor sets,
	// discrete UBOs/SSBOs, and set*Bytes implicit slots remain MTLMutabilityDefault due to pooled
	// MTLDescriptorPool sub-allocation and dynamic bytes uploads).
	if (ctx.stageResources[meshSlot].implicitBuffers.needed.has(MVKImplicitBuffer::RobustZero)) {
		uint32_t rzIdx = implicit[MVKImplicitBuffer::RobustZero];
		if (rzIdx != kMVKImplicitBufferIndexInvalid && rzIdx < getMetalFeatures().maxPerStageBufferCount) {
			plDesc.meshBuffers[rzIdx].mutability = MTLMutabilityImmutable;
		}
	}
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
	MTLSize taskTGSize = mvkMeshTestRawReflectTGSize()		// see the mesh site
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
		!mvkMeshTestNoTGMultipleHint() &&
		(mvkIsAnyFlagEnabled(pTaskSS->flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ||
		 (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU && taskTgThreads % 32 == 0));
	// payloadMemoryLength matches the reflected TaskPayloadWorkgroupEXT block (0 when the task
	// stage declares no reachable payload so Metal does not reserve 16 KiB per object threadgroup;
	// non-zero payloads are rounded up to 16 B for Metal's payload alignment requirement).
	plDesc.payloadMemoryLength = (taskPayloadSize == 0)
		? (mvkMeshTestPayloadDefault16K() ? 16384 : 0)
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
	if (ctx.stageResources[kMVKShaderStageVertex].implicitBuffers.needed.has(MVKImplicitBuffer::RobustZero)) {
		uint32_t rzIdx = implicit[MVKImplicitBuffer::RobustZero];
		if (rzIdx != kMVKImplicitBufferIndexInvalid && rzIdx < getMetalFeatures().maxPerStageBufferCount) {
			plDesc.objectBuffers[rzIdx].mutability = MTLMutabilityImmutable;
		}
	}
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
	ctx.meshModule->populateCanonicalFixedSpecConstants(pMeshSS->pSpecializationInfo, false, &meshReflectCfg);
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
			std::vector<mvk::SamplerRecordDescriptor> savedSamplerRecordDescriptors;
			mvk::MSLFramebufferFetchSlotMap savedFBFetchSlotMap;
			bool savedPrevStageOutputsComplete;

			explicit MVKScopedFragmentShaderConfigGuard(SPIRVToMSLConversionConfiguration& c)
				: cfg(c),
				  savedOptions(c.options),
				  savedDiscreteSets(c.discreteDescriptorSets),
				  savedResourceBindings(c.resourceBindings),
				  savedDynamicBufferDescriptors(c.dynamicBufferDescriptors),
				  savedSamplerRecordDescriptors(c.samplerRecordDescriptors),
				  savedFBFetchSlotMap(c.fbFetchSlotMap),
				  savedPrevStageOutputsComplete(c.prevStageOutputsComplete) {}

			~MVKScopedFragmentShaderConfigGuard() {
				cfg.options = std::move(savedOptions);
				cfg.discreteDescriptorSets = std::move(savedDiscreteSets);
				cfg.resourceBindings = std::move(savedResourceBindings);
				cfg.dynamicBufferDescriptors = std::move(savedDynamicBufferDescriptors);
				cfg.samplerRecordDescriptors = std::move(savedSamplerRecordDescriptors);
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
		const MVKGraphicsPipelineFBFetchSnapshot& fbSnap = (ctx.isTwinCompile && _samplerLowering) ? _samplerLowering->fbFetchSnapshot : _fbFetchSnapshot;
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
		if (captureFragSRFC && !funcRslts.samplerRecordFCs.empty() && rawMTLLib) {
			ctx.specStageMTLLib[1] = [rawMTLLib retain];
			ctx.specStageBaseFCVals[1] = baseFCVals;
			baseFCVals = nil;
			ctx.specStageFnName[1] = funcRslts.entryPoint.mtlFunctionName;
			ctx.specStageSRFCs[1] = funcRslts.samplerRecordFCs;
		}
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
	} else if (std::is_same<T, MTLMeshRenderPipelineDescriptor>::value && plDesc.isRasterizationEnabled) {
		// A Vulkan pipeline may legitimately have NO fragment stage (rasterizerDiscardEnable, or a
		// mesh pipeline that only writes side effects). MTLRenderPipelineDescriptor accepts a nil
		// fragmentFunction for that; MTLMeshRenderPipelineDescriptor does NOT — it fails an
		// ASSERTION inside validateWithDevice:
		//   "Mesh Render Pipeline Descriptor Validation / fragmentFunction must not be nil."
		// ⚠ THIS COMMENT USED TO ADD "even with rasterizationEnabled already NO", AND THAT CLAUSE
		// IS FALSE ON macOS 26.6.2 — measured directly against Metal in tests:
		// with rasterizationEnabled NO the nil descriptor COMPILES; only the raster-ENABLED case
		// asserts. It matters because the obvious diagnostic fixture (a rasterizer-discarding
		// mesh pipeline with no fragment stage) then lands in the one configuration Metal
		// tolerates and is green on both sides. Keep rasterization ON for that reason.
		// An assertion aborts the PROCESS, so under CTS this does not fail one test, it takes down
		// the whole batch (14 extended_dynamic_state `*_bind_unused_ms` + the mesh smoke
		// rasterization-disabled case were all this one crash).
		// Supply a cached precompiled no-op fragment function to satisfy Metal validation
		// for rasterized fragmentless mesh/GS passes (e.g. depth-only shadow passes or side-effect-only
		// mesh passes with rasterization enabled).
		uint32_t effMask = (!mvkDescriptorSupportsPrivateSampleMask(plDesc, getMVKConfig().useMetalPrivateAPI) && _isRasterizing)
			? mvkEffectiveFixedSampleMask(pCreateInfo->pMultisampleState)
			: 0xFFFFFFFFu;
		MVKVulkanAPIDeviceObject* compileOwner = ctx.isTwinCompile ? nullptr : static_cast<MVKVulkanAPIDeviceObject*>(this);
		id<MTLFunction> noOpFrag = mvkMeshTestNilNoOpFrag()
			? nil		// test diagnostic: Metal descriptor validation rejects nil fragment function
			: getDevice()->getCommandResourceFactory()->newNoOpFragmentFunctionWithSampleMask(effMask, compileOwner);	// temp retained
		plDesc.fragmentFunction = noOpFrag;
		[noOpFrag release];			// temp release (the descriptor retains it)
		if ( !noOpFrag && !mvkMeshTestNilNoOpFrag() ) {
			if (!ctx.isTwinCompile) {
				setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
			}
			return false;
		}
	}
	return verifyImplicitBuffers(kMVKShaderStageFragment, ctx);
}

// Restores the legacy behaviour for diagnostic testing: an attribute wider than its
// binding's static stride is truncated to the Metal vertex format that fits (an RGBA32 on a 4-byte stride
// then reads (x,0,0,1)). Apple GPUs read every component without it;
// non-Apple GPUs keep the truncation regardless (unmeasured here).
static bool mvkVertexWideTestTruncate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool truncate = [] {
		const char* s = getenv("MVK_VTXWIDE_TEST_TRUNCATE");
		return mvkTestKnobOn(s);
	}();
	return truncate;
#else
	return false;
#endif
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
	// or is truncated to the components that fit (non-Apple GPUs, and the MVK_VTXWIDE_TEST_TRUNCATE fault-injection check).
	bool truncateWide = !isAppleGPU() || mvkVertexWideTestTruncate();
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
	const MVKGraphicsPipelineFBFetchSnapshot& fbSnap = (ctx.isTwinCompile && _samplerLowering) ? _samplerLowering->fbFetchSnapshot : _fbFetchSnapshot;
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
static constexpr uint32_t kMVKVertexRobustnessFallbackOffset = 6;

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
	shaderConfig.options.mslOptions.supports_device_atomic64_min_max = getPhysicalDevice()->getMTLDeviceCapabilities().supportsApple9;
	// full 64-bit atomic emulation (lock table; internal architecture).
	// Keyed off the table's EXISTENCE, not the knob: that folds in the Apple7 and
	// Xcode-16 gates and stays correct if the knob is toggled after device creation
	// (the lowering carries no zero-address guard). Single-owner rule: when emulating,
	// the native unused-result min/max fast path must be OFF — a native atomic_max and
	// a lock-table op on the same address would not exclude each other.
	if (getDevice()->getAtomic64LockTableAddress() != 0) {
		shaderConfig.options.mslOptions.emulate_device_atomic64 = true;
		shaderConfig.options.mslOptions.supports_device_atomic64_min_max = false;
		shaderConfig.options.mslOptions.atomic64_lock_table_cells_log2 = mvkAtomic64LockCellsLog2();
		// Measurement mode (MVKDevice.h): drops the emitted lock, keeps every other part of
		// the lowering AND the whole driver-side lock-table plumbing, so the arms differ by one thing.
		shaderConfig.options.mslOptions.atomic64_lock_free_unsafe = getDevice()->isAtomic64LockFreeUnsafe();
	}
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
	// diagnostic checks reach it through MVK_ROBUST_TEST_FORCE_CLAMP. When the bit flips,
	// `getEnabledRobustness2Features().robustBufferAccess2` is what turns it on.
	shaderConfig.options.mslOptions.robust_buffer_access = ctx.robustBufferAccess;	//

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
		if (mvkOs27TestNoLocalReadFix()) {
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

	collectVertexRobustnessAttrs(shaderConfig, pCreateInfo, ctx);
}

// how many components a Metal vertex format supplies. Vulkan expands an
// attribute whose format has fewer than four with (0, 0, 0, 1), and that expansion is what Metal's
// own out-of-bounds vertex fetch delivers (tests test) — so this is
// exactly the bit the shader-side guard needs to reproduce it.  The list is the full set
// MVKPixelFormats maps to (`grep -o 'addMTLVertexFormatDesc( *[A-Za-z0-9_]*' MVKPixelFormats.mm`).
static uint32_t mvkMTLVertexFormatComponentCount(MTLVertexFormat mtlFmt) {
	switch (mtlFmt) {
		case MTLVertexFormatChar:                  case MTLVertexFormatCharNormalized:
		case MTLVertexFormatUChar:                 case MTLVertexFormatUCharNormalized:
		case MTLVertexFormatShort:                 case MTLVertexFormatShortNormalized:
		case MTLVertexFormatUShort:                case MTLVertexFormatUShortNormalized:
		case MTLVertexFormatHalf:                  case MTLVertexFormatFloat:
		case MTLVertexFormatInt:                   case MTLVertexFormatUInt:
			return 1;
		case MTLVertexFormatChar2:                 case MTLVertexFormatChar2Normalized:
		case MTLVertexFormatUChar2:                case MTLVertexFormatUChar2Normalized:
		case MTLVertexFormatShort2:                case MTLVertexFormatShort2Normalized:
		case MTLVertexFormatUShort2:               case MTLVertexFormatUShort2Normalized:
		case MTLVertexFormatHalf2:                 case MTLVertexFormatFloat2:
		case MTLVertexFormatInt2:                  case MTLVertexFormatUInt2:
			return 2;
		case MTLVertexFormatChar3:                 case MTLVertexFormatChar3Normalized:
		case MTLVertexFormatUChar3:                case MTLVertexFormatUChar3Normalized:
		case MTLVertexFormatShort3:                case MTLVertexFormatShort3Normalized:
		case MTLVertexFormatUShort3:               case MTLVertexFormatUShort3Normalized:
		case MTLVertexFormatHalf3:                 case MTLVertexFormatFloat3:
		case MTLVertexFormatInt3:                  case MTLVertexFormatUInt3:
		case MTLVertexFormatFloatRG11B10:          case MTLVertexFormatFloatRGB9E5:
			return 3;
		case MTLVertexFormatChar4:                 case MTLVertexFormatChar4Normalized:
		case MTLVertexFormatUChar4:                case MTLVertexFormatUChar4Normalized:
		case MTLVertexFormatUChar4Normalized_BGRA:
		case MTLVertexFormatShort4:                case MTLVertexFormatShort4Normalized:
		case MTLVertexFormatUShort4:               case MTLVertexFormatUShort4Normalized:
		case MTLVertexFormatHalf4:                 case MTLVertexFormatFloat4:
		case MTLVertexFormatInt4:                  case MTLVertexFormatUInt4:
		case MTLVertexFormatInt1010102Normalized:  case MTLVertexFormatUInt1010102Normalized:
			return 4;
		default:
			// An unmapped or substituted format. 4 means "no expansion", which leaves the
			// out-of-range value at an all-zero vector — the same answer Metal gives for a
			// four-component format, and the one that cannot invent a 1 that was never there.
			return 4;
	}
}

// capture, per attribute, the VULKAN quantities robustBufferAccess2's
// vertex bound is defined in terms of.  Deliberately taken from `pVertexInputState` rather than
// from the MTLVertexDescriptor addVertexInputToPipeline() builds: that descriptor carries
// TRANSLATED offsets and bindings (an attribute whose offset exceeds its stride is re-based onto a
// synthetic binding) and a format that may have been vector-truncated to fit the stride, none of
// which is what `VUID-vkCmdDraw-None-02721` bounds.
void MVKGraphicsPipeline::collectVertexRobustnessAttrs(SPIRVToMSLConversionConfiguration& shaderConfig,
                                                       const VkGraphicsPipelineCreateInfo* pCreateInfo,
                                                       MVKGraphicsCompileContext& ctx) {
	shaderConfig.options.mslOptions.vertex_input_robustness = false;
	shaderConfig.options.mslOptions.vertex_bounds_buffer_index = 0;
	shaderConfig.options.mslOptions.vertex_bounds_count = 0;

	uint32_t maxLocs = getDeviceProperties().limits.maxVertexInputAttributes;
	if (!ctx.isTwinCompile) {
		_vertexRobustnessAttrs.clear();

		if ( isMeshShaderPipeline() || !mvkPipelineNeedsVertexInputRobustness(this, pCreateInfo) ) { return; }	// the vertexInputs member

		const VkPipelineVertexInputStateCreateInfo* pVI = isMeshShaderPipeline() ? nullptr : pCreateInfo->pVertexInputState;
		if ( !pVI ) { return; }

		const VkPipelineVertexInputDivisorStateCreateInfo* pDivisors = nullptr;
		for (const auto* next = (VkBaseInStructure*)pVI->pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO) {
				pDivisors = (const VkPipelineVertexInputDivisorStateCreateInfo*)next;
				break;
			}
		}

		for (uint32_t vaIdx = 0; vaIdx < pVI->vertexAttributeDescriptionCount; vaIdx++) {
			const VkVertexInputAttributeDescription* pVKVA = &pVI->pVertexAttributeDescriptions[vaIdx];
			// ⚠ NOT filtered by `isShaderInputLocationUsed`. That predicate reads `outIsUsedByShader`,
			// which conversion WRITES — it is false for every input at this point, because this runs
			// before the shader is converted, and filtering on it collected nothing at all (measured:
			// the dumped MSL carried the robustBufferAccess2 clamps and no vertex guard). A location
			// the shader never reads costs one unused table slot and nothing else: the converter emits
			// a guard only for stage-in members that exist.
			// The converter refuses a location the table does not cover rather than reading past it;
			// mirror that here so the refusal cannot depend on which side noticed first.
			if (pVKVA->location >= maxLocs) { continue; }

			MVKVertexRobustnessAttr attr = {};
			attr.location = pVKVA->location;
			attr.binding = pVKVA->binding;
			attr.attrOffset = pVKVA->offset;
			attr.attrSize = getPixelFormats()->getBytesPerBlock(pVKVA->format);
			attr.divisor = 1;
			attr.staticStride = 0;
			attr.perInstance = false;
			attr.formatHasFourComponents =
				mvkMTLVertexFormatComponentCount(getPixelFormats()->getMTLVertexFormat(pVKVA->format)) >= 4;

			for (uint32_t vbIdx = 0; vbIdx < pVI->vertexBindingDescriptionCount; vbIdx++) {
				const VkVertexInputBindingDescription* pVKVB = &pVI->pVertexBindingDescriptions[vbIdx];
				if (pVKVB->binding != pVKVA->binding) { continue; }
				attr.staticStride = pVKVB->stride;
				attr.perInstance = (pVKVB->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE);
				break;
			}
			if (attr.perInstance && pDivisors) {
				for (uint32_t i = 0; i < pDivisors->vertexBindingDivisorCount; i++) {
					const auto& d = pDivisors->pVertexBindingDivisors[i];
					if (d.binding == pVKVA->binding) { attr.divisor = d.divisor; break; }
				}
			}
			_vertexRobustnessAttrs.push_back(attr);
		}
	}

	if (_vertexRobustnessAttrs.empty()) { return; }

	auto& vtxImplicit = ctx.stageResources[kMVKShaderStageVertex].implicitBuffers;
	vtxImplicit.needed.add(MVKImplicitBuffer::VertexRobustness);

	// implicit buffers sit at FIXED offsets above the reserved vertex bindings, and the guard's
	// is the highest (14), so it is the first to run out of room.  The CTS case
	// pipeline.monolithic.pipeline_cache.robustness.vertex_input: one stride-4 binding whose 16 RGBA32
	// attributes sit at offsets 4*i needs 15 translated bindings, so 16 are reserved, offset 14 is
	// vertex binding 30 = Metal buffer 0, inside the vertex stage's descriptor buffers (it reads a
	// storage buffer), and verifyImplicitBuffers() refused the pipeline ("no free slot") although most
	// of the implicit range was empty.  Whether the guard is needed is known HERE, before conversion, so it can move:
	// when — and only when — offset 14 does not fit, take offset 6, which no vertex-stage implicit
	// buffer uses (0-5, 7, 8, 9-12, 13 and 14 are the others; initShaderConversionConfig), and only if
	// THAT fits; otherwise leave it for verifyImplicitBuffers() to refuse exactly as before.
	// "Fits" is verifyImplicitBuffers()' own test, so every pipeline that created before this keeps
	// offset 14 and byte-identical MSL; only a pipeline that used to be refused sees the new slot.
	// Everything downstream reads ids[VertexRobustness]: the MSL option below (part of the shader
	// cache key, MVKPipeline.mm's cereal list) and bindVertexInputBounds() / bindMetalResources().
	// Fault-injection check: MVK_VTXROBUST_TEST_NO_RELOCATE=1 keeps offset 14 always, i.e.
	// the refusal.
#if MVK_ENABLE_TEST_KNOBS
	static const bool noRelocate = mvkTestKnobOn(getenv("MVK_VTXROBUST_TEST_NO_RELOCATE"));
#else
	static constexpr bool noRelocate = false;
#endif
	const uint32_t descBufCnt = _descriptorBufferCounts.stages[kMVKShaderStageVertex];
	auto fits = [descBufCnt](uint32_t idx) { return idx != kMVKImplicitBufferIndexInvalid && idx >= descBufCnt; };
	if ( !noRelocate && !fits(vtxImplicit.ids[MVKImplicitBuffer::VertexRobustness]) ) {
		uint32_t alt = getImplicitBufferIndex(kMVKShaderStageVertex, kMVKVertexRobustnessFallbackOffset);
		if (fits(alt)) { vtxImplicit.ids[MVKImplicitBuffer::VertexRobustness] = (uint8_t)alt; }
	}

	shaderConfig.options.mslOptions.vertex_input_robustness = true;
	shaderConfig.options.mslOptions.vertex_bounds_buffer_index = vtxImplicit.ids[MVKImplicitBuffer::VertexRobustness];
	shaderConfig.options.mslOptions.vertex_bounds_count = maxLocs;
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
		if ((_isMeshShaderPipeline || !mvkGSTestUseInputTopologyRaster()) && hasFixedRasterOutputTopology()) {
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

bool MVKGraphicsPipeline::canUseSamplerRecordFC(uint32_t viewMask) const {
	return !_device->isSamplerTestNoFCSpecialize() &&
		   !isAnyMeshRasterPipeline() &&
		   !isTessellationPipeline() &&
		   !isXfbPipeline() &&
		   !mvkIsMultiview(viewMask) &&
		   !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
		   _layout && !_layout->hasDescriptorBuffer() && !_layout->hasArgEncoder();
}

uint8_t MVKGraphicsPipeline::populateStageSamplerAndRobustConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
																 MVKShaderStage slotStage,
																 const MVKGraphicsCompileContext& ctx,
																 uint32_t descBufferCount) {
	shaderConfig.samplerRecordDescriptors.clear();
	uint8_t stageReqMask = (ctx.stageImmMask[slotStage] | ctx.stageMutMask[slotStage]) & ctx.loweringMask;
	if (!mvkSamplerTestCoupleReductionAndBias()) {
		if (ctx.hasActiveLodBiasMask &&
		    (ctx.stageImmMask[slotStage] & kMVKSamplerLowerLodBias) == 0 &&
		    (stageReqMask & kMVKSamplerLowerLodBias) != 0) {
			bool stageTouchesActiveBias = false;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if ((ctx.stageMutableLodBiasMask[slotStage][s] & ctx.activeLodBiasMask[s]) != 0) {
					stageTouchesActiveBias = true;
					break;
				}
			}
			if (!stageTouchesActiveBias) {
				stageReqMask &= static_cast<uint8_t>(~kMVKSamplerLowerLodBias);
			}
		}
		if (ctx.hasActiveReductionMask &&
		    (ctx.stageImmMask[slotStage] & kMVKSamplerLowerReduction) == 0 &&
		    (stageReqMask & kMVKSamplerLowerReduction) != 0) {
			bool stageTouchesActiveRed = false;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if ((ctx.stageMutableReductionMask[slotStage][s] & ctx.activeReductionMask[s]) != 0) {
					stageTouchesActiveRed = true;
					break;
				}
			}
			if (!stageTouchesActiveRed) {
				stageReqMask &= static_cast<uint8_t>(~kMVKSamplerLowerReduction);
			}
		}
	}
	uint8_t activeStageMask = mvkApplySamplerLoweringCoupling(stageReqMask, _device);
	if (activeStageMask != 0) {
		const bool allowFilter = !mvkSamplerTestCoupleReductionAndBias();
		_layout->populateSamplerRecordDescriptors(
			shaderConfig, slotStage, activeStageMask,
			(allowFilter && ctx.hasActiveLodBiasMask) ? &ctx.activeLodBiasMask : nullptr,
			(allowFilter && ctx.hasActiveReductionMask) ? &ctx.activeReductionMask : nullptr);
		if (shaderConfig.samplerRecordDescriptors.empty()) {
			activeStageMask = 0;
		}
	}
	if (activeStageMask != 0) {
		shaderConfig.options.mslOptions.emulate_sampler_reduction = (activeStageMask & kMVKSamplerLowerReduction) != 0;
		shaderConfig.options.mslOptions.emulate_sampler_lod_bias = (activeStageMask & kMVKSamplerLowerLodBias) != 0;
		shaderConfig.options.mslOptions.sampler_records_per_stage_buffer = true;
		shaderConfig.options.mslOptions.sampler_records_buffer_index =
			ctx.stageResources[slotStage].implicitBuffers.ids[MVKImplicitBuffer::SamplerRecords];
		shaderConfig.options.mslOptions.sampler_record_function_constants =
			ctx.allowSamplerRecordFC && (slotStage == kMVKShaderStageVertex || slotStage == kMVKShaderStageFragment);
		shaderConfig.options.mslOptions.sampler_reduce_mip0_gather =
			!_device->isSamplerTestNoReduceGather() &&
			shaderConfig.options.mslOptions.emulate_sampler_reduction &&
			shaderConfig.options.mslOptions.sampler_record_function_constants;
	} else {
		shaderConfig.options.mslOptions.emulate_sampler_reduction = false;
		shaderConfig.options.mslOptions.emulate_sampler_lod_bias = false;
		shaderConfig.options.mslOptions.sampler_records_per_stage_buffer = false;
		shaderConfig.options.mslOptions.sampler_records_buffer_index = 0;
		shaderConfig.options.mslOptions.sampler_record_function_constants = false;
		shaderConfig.options.mslOptions.sampler_reduce_mip0_gather = false;
	}
	uint32_t rzIdx = ctx.stageResources[slotStage].implicitBuffers.ids[MVKImplicitBuffer::RobustZero];
	bool useDevRobustZero = shaderConfig.options.mslOptions.robust_buffer_access &&
							!mvkRobustTestNoDeviceZero() &&
							getDevice()->getRobustZeroMTLBuffer() != nil &&
							rzIdx != kMVKImplicitBufferIndexInvalid &&
							rzIdx >= descBufferCount;
	shaderConfig.options.mslOptions.enable_device_robust_zero = useDevRobustZero;
	shaderConfig.options.mslOptions.robust_zero_buffer_index = useDevRobustZero ? rzIdx : 0;
	return activeStageMask;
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
	MVKMTLFunction func = ctx.isTwinCompile
		? pShaderModule->getTwinMTLFunction(&shaderConfig, pShaderStage->pSpecializationInfo, ctx.livePipelineCache, pOutMTLLib, pOutBaseFCValues)
		: pShaderModule->getMTLFunction(&shaderConfig, pShaderStage->pSpecializationInfo, this, pStageFB, pOutMTLLib, compileErrorOwnerOverride, pOutBaseFCValues);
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
					pStageName, activeStageMask, func.shaderConversionResults.needsSamplerRecordsBuffer ? 1u : 0u);
	}
	return func;
}

bool MVKGraphicsPipeline::shouldUseGSArgBufFallback(MVKDescriptorSet* const* descriptorSets) const {
	if (!_usesGSDirectBind || !_layout || !descriptorSets) { return false; }
	const uint32_t setCnt = std::min<uint32_t>(_descriptorSetCount, kMVKMaxDescriptorSetCount);
	for (uint32_t s = 0; s < setCnt; s++) {
		const MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(s);
		if (!dsl || !dsl->hasGeometryDirectBindBindings()) { continue; }
		const MVKDescriptorSet* set = descriptorSets[s];
		if (!set) { continue; }
		if (const MVKDescriptorSetSamplerRecords* sr = set->getColdRecords()) {
			if (sr->gsCopyTainted.load(std::memory_order_acquire) != 0) {
				return true;
			}
		}
	}
	return false;
}

bool MVKGraphicsPipeline::ensureGSArgBufFallbackCompiled(MVKSamplerLoweringSlot slot) const {
	const auto* ts = readyTwinSlot(slot);
	MVKGSArgBufFallbackSlot* fb = ts ? ts->gsArgBufFallback.get() : _gsArgBufFallback.get();
	if (!fb) { return false; }

	uint8_t state = fb->compileState.load(std::memory_order_acquire);
	if (state == 2u) { return true; }
	if (state == 3u) { return false; }

	uint8_t expected = 0u;
	if (fb->compileState.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
		@autoreleasepool {
			MTLMeshRenderPipelineDescriptor* localDesc = nil;
			std::shared_ptr<const std::vector<uint32_t>> spvSnap;
			SPIRVToMSLConversionConfiguration cfg;
			MVKSmallVector<VkSpecializationMapEntry> specEntries;
			MVKSmallVector<char> specData;
			std::shared_ptr<MVKLivePipelineCacheHandle> liveCache;
			MVKOnePerEnumEntry<uint8_t, MVKImplicitBuffer> baseImplicitIds = {};
			{
				std::lock_guard<std::mutex> lk(fb->lock);
				localDesc = fb->templateDesc ? [fb->templateDesc copy] : nil;
				spvSnap = fb->spvSnapshot;
				cfg = fb->fallbackConfig;
				specEntries.assign(fb->specEntries.begin(), fb->specEntries.end());
				specData.assign(fb->specData.begin(), fb->specData.end());
				liveCache = fb->livePipelineCache;
				baseImplicitIds = fb->baseImplicitIds;
			}

			MVKSamplerReductionCompileSink* sink = new MVKSamplerReductionCompileSink(_device);
			MVKDeferredCompileDiagnostics deferredDiag;
			id<MTLRenderPipelineState> compiledPSO = nil;
			MVKPipelineStageResourceInfo fallbackStageRes = {};

			if (localDesc && spvSnap && !spvSnap->empty()) {
				VkSpecializationInfo specInfo = {};
				const VkSpecializationInfo* pSpecInfo = nullptr;
				if (!specEntries.empty()) {
					specInfo.mapEntryCount = static_cast<uint32_t>(specEntries.size());
					specInfo.pMapEntries = specEntries.data();
					specInfo.dataSize = specData.size();
					specInfo.pData = specData.empty() ? nullptr : specData.data();
					pSpecInfo = &specInfo;
				}

				SPIRVToMSLConverter localConv;
				localConv.setSPIRV(spvSnap);
				SPIRVToMSLConversionResult convRes;
				if (localConv.convert(cfg, convRes, false, false, false)) {
					const bool needMacroMSL = pSpecInfo &&
											  pSpecInfo->mapEntryCount > 0 &&
											  !convRes.resultInfo.specializationMacros.empty();
					MVKShaderLibrary* localLib = new MVKShaderLibrary(sink, convRes, needMacroMSL, sink, &deferredDiag);
					if (localLib->hasValidMTLLibrary()) {
						MVKMTLFunction fn = localLib->getMTLFunction(pSpecInfo, nullptr, nullptr, nullptr, sink, false, nullptr, &deferredDiag);
						id<MTLFunction> mtlFunc = fn.getMTLFunction();
						if (mtlFunc) {
							localDesc.meshFunction = mtlFunc;
							fallbackStageRes.implicitBuffers.ids = baseImplicitIds;
							fallbackStageRes.implicitBuffers.ids[MVKImplicitBuffer::PushConstant] =
								_layout->getPushConstantResourceIndex(kMVKShaderStageGeometry);
							fallbackStageRes.usesStageDirectBind = false;
							fallbackStageRes.directBindBufferSizeCount = 0;
							fallbackStageRes.directBufferSizeOps.clear();
							populateResourceUsage(fallbackStageRes, cfg, fn.shaderConversionResults, spv::ExecutionModelGeometry, this);
							_layout->populateBindOperations(fallbackStageRes.bindScript, cfg, spv::ExecutionModelGeometry, /*forceDirectBind=*/false);

							bool fallbackImplicitValid = true;
							const uint32_t fallbackDescBufCount = _descriptorBufferCounts.stages[kMVKShaderStageGeometry];
							for (MVKImplicitBuffer impBuf : fallbackStageRes.implicitBuffers.needed) {
								if (impBuf == MVKImplicitBuffer::PushConstant) { continue; }
								const uint8_t impIdx = fallbackStageRes.implicitBuffers.ids[impBuf];
								if (impIdx == kMVKImplicitBufferIndexInvalid || impIdx < fallbackDescBufCount) {
									deferredDiag.recordDiagnostic(
										sink, false,
										"Geometry shader lazy argument-buffer fallback collided with reserved implicit buffer slot.");
									fallbackImplicitValid = false;
									break;
								}
							}

							if (fallbackImplicitValid) {
								const bool hasSubst = hasShaderSubstitute();
								MVKBinaryArchiveLookupSet lookup;
								if (!hasSubst) {
									if (liveCache) {
										std::shared_lock<std::shared_mutex> cacheLock(liveCache->lock);
										if (MVKPipelineCache* livePC = liveCache->cache) {
											lookup.appSnap = livePC->snapshotMTLBinaryArchive(deferredDiag, sink);
										}
									}
									lookup.devCache = _device->getPersistentBinaryArchiveCache();
									lookup.domain = MVKPersistDomain::General;
								}
								const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;

								MVKDeferredCompileDiagnostics plcDiag;
								uint32_t hitMask = kMVKArchiveHitNone;
								uint64_t devSnapEpoch = 0;
								MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(sink);
								plc->beginAsyncMTLRenderPipelineState(localDesc, pLookup, /*suppressOccupancyObs=*/true, &devSnapEpoch);
								compiledPSO = plc->awaitMTLRenderPipelineState(plcDiag, &hitMask);	// retained
								plc->destroy();
								deferredDiag.appendFrom(plcDiag);

								if (compiledPSO && !hasSubst) {
									if (lookup.appSnap && (hitMask & kMVKArchiveHitApp) == 0) {
										mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), localDesc, lookup.appSnap, liveCache, nullptr, deferredDiag, sink);
									}
									if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
										lookup.devCache->enqueueRecordMesh(MVKPersistDomain::General, localDesc, devSnapEpoch);
									}
								}
								lookup.appSnap.release();
							}
						}
					}
					localLib->destroy();
				}
			}

			if (localDesc) {
				@synchronized (getMTLDevice()) {
					[localDesc release];
				}
			}

			MTLMeshRenderPipelineDescriptor* oldTmpl = nil;
			{
				std::lock_guard<std::mutex> lk(fb->lock);
				oldTmpl = fb->templateDesc;
				fb->templateDesc = nil;
				fb->spvSnapshot.reset();
				fb->specEntries.clear();
				fb->specData.clear();
				fb->livePipelineCache.reset();
				if (compiledPSO) {
					fb->pso = compiledPSO;
					fb->stageResources = std::move(fallbackStageRes);
					fb->publishedPSO.store(compiledPSO, std::memory_order_release);
					fb->compileState.store(2u, std::memory_order_release);
				} else {
					fb->compileState.store(3u, std::memory_order_release);
				}
			}
			fb->waitCV.notify_all();

			if (oldTmpl) {
				@synchronized (getMTLDevice()) {
					[oldTmpl release];
				}
			}
			deferredDiag.emit();
			sink->destroy();
		}
	} else {
		std::unique_lock<std::mutex> waitLk(fb->lock);
		fb->waitCV.wait(waitLk, [&] {
			uint8_t s = fb->compileState.load(std::memory_order_acquire);
			return s == 2u || s == 3u;
		});
	}

	return fb->compileState.load(std::memory_order_acquire) == 2u;
}

MVKGraphicsPipeline::~MVKGraphicsPipeline() {
	if (_registeredObjectMeshPipeline) { _device->unregisterObjectMeshPipeline(); }
	if (_primarySpecCache) {
		_primarySpecCache->cancel();
		_primarySpecCache.reset();
	}
	MVKSmallVector<id, 32> loweredMetalObjs;
	if (_samplerLowering) {
		_samplerLowering->releaseRetainedModules();
		for (auto& slot : _samplerLowering->slots) {
			slot.detachPSOs(loweredMetalObjs);
		}
	}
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
	_samplerLowering.reset();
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
		if (pPipelineFB) {
			pPipelineFB->flags = 0;
			pPipelineFB->duration = 0;
		}
		if (pFeedbackInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t i = 0; i < pFeedbackInfo->pipelineStageCreationFeedbackCount; ++i) {
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].flags = 0;
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].duration = 0;
			}
			if (pFeedbackInfo->pipelineStageCreationFeedbackCount > 0) {
				pStageFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[0];
			}
		}
		pipelineStart = mvkGetTimestamp();
	}

	id<MTLLibrary> primaryMTLLib = nil;
	MTLFunctionConstantValues* primaryBaseFCVals = nil;
	std::shared_ptr<MVKLivePipelineCacheHandle> primaryLiveCache =
		_pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
	MVKMTLFunction func = getMTLFunction(pCreateInfo, pStageFB, &primaryMTLLib, &primaryBaseFCVals);
	_mtlThreadgroupSize = func.threadGroupSize;
	_mtlPipelineState = nil;

	id<MTLFunction> mtlFunc = func.getMTLFunction();
	if (mtlFunc) {
		MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// temp retain
		plDesc.computeFunction = mtlFunc;
		NSUInteger tgThreads = _mtlThreadgroupSize.width * _mtlThreadgroupSize.height * _mtlThreadgroupSize.depth;
		plDesc.maxTotalThreadsPerThreadgroup = tgThreads;
		// Metal skips per-threadgroup edge-lane masking when every threadgroup is a whole
		// number of SIMD-groups. The app can promise that with REQUIRE_FULL_SUBGROUPS, but
		// the driver also knows it statically: dispatches always use exactly
		// _mtlThreadgroupSize threads per group, so on Apple GPUs (SIMD width 16 or 32 —
		// both divide 32; AMD can run 64-wide, where this inference would be unsound) a
		// size that is a multiple of 32 satisfies the promise unconditionally.
		plDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth =
			mvkIsAnyFlagEnabled(pCreateInfo->stage.flags, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) ||
			(getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU && tgThreads % 32 == 0);

		// Metal does not allow the name of the pipeline to be changed after it has been created,
		// and we need to create the Metal pipeline immediately to provide error feedback to app.
		// The best we can do at this point is set the pipeline name from the layout.
		((MVKPipelineLayout*)pCreateInfo->layout)->setMetalObjectDebugLabel(plDesc);

		// The module hash joins probe lines to MVK_CONFIG_SHADER_DUMP_DIR files
		// (shader-cs-<hash>.spv/.metal) and names the kernel in a GPU capture.
		if (mvkWidthProbeFile()) {
			plDesc.label = [NSString stringWithFormat: @"cs-%016llx %@",
							(unsigned long long)_shaderHash, plDesc.label ?: @""];
		}

		if (_samplerLowering) { _samplerLowering->templatePipelineDesc = [plDesc copy]; }
		const bool failOnCompile = shouldFailOnPipelineCompileRequired();
		const bool hasSubst = hasShaderSubstitute();
		MVKDeferredCompileDiagnostics deferredDiag;
		MVKBinaryArchiveLookupSet lookup;
		if (!hasSubst) {
			if (_pipelineCache) {
				lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
			}
			lookup.devCache = _device->getPersistentBinaryArchiveCache();
			lookup.domain = MVKPersistDomain::General;
			lookup.failOnCompileRequired = failOnCompile;
			lookup.directMSLLibraryWithoutAppCache = (_pipelineCache == nullptr) && _module && _module->hasDirectMSLLibrary();
		}
		const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
		uint32_t hitMask = kMVKArchiveHitNone;
		uint64_t devSnapEpoch = 0;
		// No cold-miss app-archive apply; the GPU binary is archived after the compile, off this thread.
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(this);
		_mtlPipelineState = plc->newMTLComputePipelineState(plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, /*pColdMissAppCache=*/nullptr, false);	// retained
		plc->destroy();
		if (_mtlPipelineState && !hasSubst && !failOnCompile) {
			if ((hitMask & kMVKArchiveHitApp) == 0 && lookup.appSnap && _pipelineCache) {
				mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, nullptr, _pipelineCache, deferredDiag, _pipelineCache);
			}
			if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
				lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, plDesc, devSnapEpoch);
			}
		}
		lookup.appSnap.release();
		deferredDiag.emit();
		if (_mtlPipelineState &&
		    !func.shaderConversionResults.samplerRecordFCs.empty() &&
		    primaryMTLLib &&
		    !_device->isSamplerTestNoFCSpecialize() &&
		    !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
		    _layout && !_layout->hasDescriptorBuffer() && !_layout->hasArgEncoder()) {
			MVKSamplerRecordSpecCache::StageInit si;
			si.mtlLibrary = primaryMTLLib;
			si.baseFCValues = primaryBaseFCVals;
			si.functionName = func.shaderConversionResults.entryPoint.mtlFunctionName;
			si.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
				func.shaderConversionResults.samplerRecordFCs.data(),
				func.shaderConversionResults.samplerRecordFCs.size());
			_primarySpecCache = MVKSamplerRecordSpecCache::createCompute(
				_device, _layout, plDesc, si, primaryLiveCache, hasShaderSubstitute(), _shaderHash);
		}
		[plDesc release];															// temp release

		if ( !_mtlPipelineState ) { _hasValidMTLPipelineStates = false; }
	} else {
		_hasValidMTLPipelineStates = false;
	}
	if (primaryMTLLib || primaryBaseFCVals) {
		@synchronized (getMTLDevice()) {
			[primaryMTLLib release];
			[primaryBaseFCVals release];
		}
	}

	verifyImplicitBuffers(_stageResources.implicitBuffers, "Compute", _descriptorBufferCounts.stages[kMVKShaderStageCompute], this);
	if (!wasConfigurationSuccessful()) { _hasValidMTLPipelineStates = false; }

	if (pPipelineFB) {
		if (_hasValidMTLPipelineStates) { mvkEnableFlags(pPipelineFB->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT); }
		pPipelineFB->duration = mvkGetElapsedNanoseconds(pipelineStart);
	}

	// Do not retain a raw VkPipelineCache pointer or creation-only FAIL_ON_PIPELINE_COMPILE_REQUIRED
	// flag past vkCreateComputePipelines; the app may destroy or externally-synchronize the cache
	// once creation returns, and dispatch-time lazy sampler-lowering twins must never treat that
	// creation-time cache-control bit as a dispatch refusal.
	_pipelineCache = nullptr;
	mvkDisableFlags(_flags, VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);

	if (!_hasValidMTLPipelineStates) {
		if (_primarySpecCache) {
			_primarySpecCache->cancel();
			_primarySpecCache.reset();
		}
		if (_samplerLowering) {
			_samplerLowering->releaseRetainedInputs();
			_samplerLowering.reset();
		}
	}
	if (_samplerLowering && _ownsModule && _module) {
		_module->destroy();
		_module = nullptr;
		_ownsModule = false;
	}
}

MVKMTLFunction MVKComputePipeline::compileComputeStageFunction(MVKShaderModule* module,
															   const char* entryPointName,
															   VkPipelineShaderStageCreateFlags stageFlags,
															   bool hasReqSubgroupSize,
															   uint32_t reqSubgroupSize,
															   bool robustBufferAccess,
															   const VkSpecializationInfo* pSpecInfo,
															   uint8_t stageLoweringMask,
															   const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet,
															   const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet,
															   const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
															   bool isLazyTwin,
															   MVKPipelineStageResourceInfo& outStageResources,
															   VkPipelineCreationFeedback* pStageFB,
															   id<MTLLibrary>* pOutMTLLib,
															   MTLFunctionConstantValues** pOutBaseFCValues) {
	outStageResources = {};
	if (pOutMTLLib) { *pOutMTLLib = nil; }
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }
	if (!module) { return MVKMTLFunctionNull; }

	auto& mtlFeats = getMetalFeatures();
	auto& mvkCfg = getMVKConfig();
	SPIRVToMSLConversionConfiguration shaderConfig;
	shaderConfig.options.entryPointName = entryPointName;
	shaderConfig.options.entryPointStage = spv::ExecutionModelGLCompute;
	shaderConfig.options.mslOptions.msl_version = mtlFeats.mslVersion;
	shaderConfig.options.mslOptions.texel_buffer_texture_width = mtlFeats.maxTextureDimension;
	shaderConfig.options.mslOptions.r32ui_linear_texture_alignment = (uint32_t)_device->getVkFormatTexelBufferAlignment(VK_FORMAT_R32_UINT, this);
	shaderConfig.options.mslOptions.swizzle_texture_samples = !mtlFeats.nativeTextureSwizzle;
	shaderConfig.options.mslOptions.texture_buffer_native = true;
	shaderConfig.options.mslOptions.dispatch_base = _allowsDispatchBase;
	shaderConfig.options.mslOptions.texture_1D_as_2D = mvkCfg.texture1DAs2D;
	shaderConfig.options.mslOptions.fixed_subgroup_size = hasReqSubgroupSize
		? reqSubgroupSize
		: mvkDefaultFixedSubgroupSize(mtlFeats, stageFlags);

	bool useMetalArgBuff = isUsingMetalArgumentBuffers();
	shaderConfig.options.mslOptions.argument_buffers = useMetalArgBuff;
	shaderConfig.options.mslOptions.force_active_argument_buffer_resources = false;
	shaderConfig.options.mslOptions.pad_argument_buffer_resources = useMetalArgBuff;
	shaderConfig.options.mslOptions.argument_buffers_tier = (SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::ArgumentBuffersTier)getMetalFeatures().argumentBuffersTier;
	// Apple9 64-bit unsigned min/max device atomics (see the graphics-side note).
	shaderConfig.options.mslOptions.supports_device_atomic64_min_max = getPhysicalDevice()->getMTLDeviceCapabilities().supportsApple9;
	// full 64-bit atomic emulation (lock table; internal architecture).
	// Keyed off the table's EXISTENCE, not the knob: that folds in the Apple7 and
	// Xcode-16 gates and stays correct if the knob is toggled after device creation
	// (the lowering carries no zero-address guard). Single-owner rule: when emulating,
	// the native unused-result min/max fast path must be OFF — a native atomic_max and
	// a lock-table op on the same address would not exclude each other.
	if (getDevice()->getAtomic64LockTableAddress() != 0) {
		shaderConfig.options.mslOptions.emulate_device_atomic64 = true;
		shaderConfig.options.mslOptions.supports_device_atomic64_min_max = false;
		shaderConfig.options.mslOptions.atomic64_lock_table_cells_log2 = mvkAtomic64LockCellsLog2();
		// Measurement mode (MVKDevice.h): drops the emitted lock, keeps every other part of
		// the lowering AND the whole driver-side lock-table plumbing, so the arms differ by one thing.
		shaderConfig.options.mslOptions.atomic64_lock_free_unsafe = getDevice()->isAtomic64LockFreeUnsafe();
	}
	// Diagnostic A/B (MVK_CONFIG_SAFE_SUBGROUP_REDUCE): lower integer subgroup
	// add-reduce/exclusive-scan to an explicit fold over the reported active lanes
	// instead of simd_sum()/simd_prefix_exclusive_sum(). Isolates inactive-lane
	// contamination as a cause of counted-but-unwritten indirect-draw records.
	// Costs a 32-step fold per reduction — never a shipping default.
	shaderConfig.options.mslOptions.safe_subgroup_reduce = mvkGetSafeSubgroupReduce();
	shaderConfig.options.mslOptions.subgroup_op_barrier = mvkGetSubgroupOpBarrier();
	configureAppleSiliconMSLOptions(shaderConfig.options.mslOptions, /*isRayTracing=*/false);
	// Layout-free scalar fp64 demotion (see the graphics-side note).
	shaderConfig.options.mslOptions.demote_fp64_to_fp32 = true;
	shaderConfig.options.mslOptions.robust_buffer_access = robustBufferAccess;

#if MVK_MACOS
	shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.simdPermute;
#else
	shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.quadPermute;
	shaderConfig.options.mslOptions.ios_use_simdgroup_functions = !!mtlFeats.simdPermute;
#endif

	_layout->populateShaderConversionConfig(shaderConfig, /*forRayTracing=*/false, VK_SHADER_STAGE_COMPUTE_BIT);

	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::PushConstant]      = _layout->getPushConstantResourceIndex(kMVKShaderStageCompute);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::DynamicOffset]     = getImplicitBufferIndex(0);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::BufferSize]        = getImplicitBufferIndex(1);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::Swizzle]           = getImplicitBufferIndex(2);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::DispatchBase]      = getImplicitBufferIndex(3);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::Atomic64LockTable] = getImplicitBufferIndex(5);
	outStageResources.implicitBuffers.ids[MVKImplicitBuffer::RobustZero]        = getImplicitBufferIndex(4);

	addCommonImplicitBuffersToShaderConfig(shaderConfig, outStageResources.implicitBuffers.ids);
	uint32_t rzIdx = outStageResources.implicitBuffers.ids[MVKImplicitBuffer::RobustZero];
	bool useDevRobustZero = robustBufferAccess &&
							!mvkRobustTestNoDeviceZero() &&
							getDevice()->getRobustZeroMTLBuffer() != nil &&
							rzIdx != kMVKImplicitBufferIndexInvalid &&
							rzIdx >= _descriptorBufferCounts.stages[kMVKShaderStageCompute];
	shaderConfig.options.mslOptions.enable_device_robust_zero = useDevRobustZero;
	shaderConfig.options.mslOptions.robust_zero_buffer_index = useDevRobustZero ? rzIdx : 0;
	shaderConfig.options.mslOptions.indirect_params_buffer_index = outStageResources.implicitBuffers.ids[MVKImplicitBuffer::DispatchBase];
	shaderConfig.options.mslOptions.replace_recursive_inputs = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0);

	uint8_t activeMask = (stageLoweringMask != 0) ? mvkApplySamplerLoweringCoupling(stageLoweringMask, _device) : 0u;
	if (activeMask != 0) {
		const bool allowFilter = !mvkSamplerTestCoupleReductionAndBias();
		_layout->populateSamplerRecordDescriptors(
			shaderConfig, kMVKShaderStageCompute, activeMask,
			allowFilter ? activeLodBiasMaskPerSet : nullptr,
			allowFilter ? activeReductionMaskPerSet : nullptr);
		if (shaderConfig.samplerRecordDescriptors.empty()) {
			activeMask = 0;
		}
	}
	const bool allowSRFC = (activeMask != 0) &&
						   !_device->isSamplerTestNoFCSpecialize() &&
						   !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
						   _layout && !_layout->hasDescriptorBuffer() && !_layout->hasArgEncoder();
	if (activeMask != 0) {
		shaderConfig.options.mslOptions.emulate_sampler_reduction = (activeMask & kMVKSamplerLowerReduction) != 0;
		shaderConfig.options.mslOptions.emulate_sampler_lod_bias = (activeMask & kMVKSamplerLowerLodBias) != 0;
		shaderConfig.options.mslOptions.sampler_records_per_stage_buffer = true;
		shaderConfig.options.mslOptions.sampler_records_buffer_index = outStageResources.implicitBuffers.ids[MVKImplicitBuffer::SamplerRecords];
		shaderConfig.options.mslOptions.sampler_record_function_constants = allowSRFC;
		shaderConfig.options.mslOptions.sampler_reduce_mip0_gather =
			!_device->isSamplerTestNoReduceGather() &&
			shaderConfig.options.mslOptions.emulate_sampler_reduction &&
			shaderConfig.options.mslOptions.sampler_record_function_constants;
	} else {
		shaderConfig.options.mslOptions.emulate_sampler_reduction = false;
		shaderConfig.options.mslOptions.emulate_sampler_lod_bias = false;
		shaderConfig.options.mslOptions.sampler_records_per_stage_buffer = false;
		shaderConfig.options.mslOptions.sampler_records_buffer_index = 0;
		shaderConfig.options.mslOptions.sampler_record_function_constants = false;
		shaderConfig.options.mslOptions.sampler_reduce_mip0_gather = false;
	}

	id<MTLLibrary> rawMTLLib = nil;
	MVKMTLFunction func = isLazyTwin
		? module->getTwinMTLFunction(&shaderConfig, pSpecInfo, liveCache,
									 (allowSRFC && pOutMTLLib) ? &rawMTLLib : nullptr,
									 allowSRFC ? pOutBaseFCValues : nullptr)
		: module->getMTLFunction(&shaderConfig, pSpecInfo, this, pStageFB,
								 (allowSRFC && pOutMTLLib) ? &rawMTLLib : nullptr,
								 nullptr,
								 allowSRFC ? pOutBaseFCValues : nullptr);
	if (func.getMTLFunction()) {
		if (allowSRFC && pOutMTLLib && rawMTLLib) {
			*pOutMTLLib = [rawMTLLib retain];
		}
	} else {
		if (pOutBaseFCValues && *pOutBaseFCValues) {
			@synchronized (getMTLDevice()) { [*pOutBaseFCValues release]; }
			*pOutBaseFCValues = nil;
		}
		if (!isLazyTwin) {
			if (shouldFailOnPipelineCompileRequired()) {
				setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
			} else {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Compute shader function could not be compiled into pipeline. See previous logged error."));
			}
		} else {
			MVKLogError("Compute lazy sampler-lowering twin (mask=0x%x) could not be compiled for shader 0x%016llx.",
			            activeMask, (unsigned long long)_shaderHash);
		}
	}
	auto& funcRslts = func.shaderConversionResults;
	if (activeMask != 0 && func.getMTLFunction()) {
		MVKLogDebug("Sampler emulation: lowered compute shader 0x%016llx (mask=0x%x, needsSamplerRecordsBuffer=%u).",
		            (unsigned long long)_shaderHash, activeMask, funcRslts.needsSamplerRecordsBuffer ? 1u : 0u);
	}
	populateResourceUsage(outStageResources, shaderConfig, funcRslts, spv::ExecutionModelGLCompute, this);
	_layout->populateBindOperations(outStageResources.bindScript, shaderConfig, spv::ExecutionModelGLCompute);

	return func;
}

// Returns a MTLFunction to use when creating the MTLComputePipelineState.
MVKMTLFunction MVKComputePipeline::getMTLFunction(const VkComputePipelineCreateInfo* pCreateInfo,
												  VkPipelineCreationFeedback* pStageFB,
												  id<MTLLibrary>* pOutMTLLib,
												  MTLFunctionConstantValues** pOutBaseFCValues) {
	if (pOutMTLLib) { *pOutMTLLib = nil; }
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }

    const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->stage;
    if ( !mvkAreAllFlagsEnabled(pSS->stage, VK_SHADER_STAGE_COMPUTE_BIT) ) { return MVKMTLFunctionNull; }

	_module = getOrCreateShaderModule(this, _device, pSS, _ownsModule);
	if (!wasConfigurationSuccessful()) { return MVKMTLFunctionNull; }
	if (!_module) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "Compute shader stage is missing a shader module."));
		return MVKMTLFunctionNull;
	}
	// Capture the hash here, the one point where the module is guaranteed live: an
	// unowned _module belongs to the app, which may destroy it as soon as this pipeline
	// is created. Everything that wants the hash later reads _shaderHash — nothing on the
	// encode path may touch _module. See MVKComputePipeline::getShaderHash().
	if (_module) { _shaderHash = (uint64_t)_module->getKey().codeHash; }

	warnIfUnsupportedRobustnessEnabled(this, pSS);

	auto& mtlFeats = getMetalFeatures();
	bool hasReqSubgroupSize = false;
	uint32_t reqSubgroupSize = 0;
	// requiredSubgroupSizeStages advertises compute/task/mesh, so apps may chain a required
	// size here. Metal executes SIMD-groups at exactly maxSubgroupSize lanes and the kernel
	// is compiled at that fixed width, so honouring a legal request means validating it —
	// and pinning the width in case a (spec-invalid) ALLOW_VARYING flag cleared it above.
	if (!mvkResolveStageFixedSubgroupSize(this, mtlFeats, pSS,
										  "vkCreateComputePipelines()",
										  false, nullptr,
										  &hasReqSubgroupSize, &reqSubgroupSize)) {
		return MVKMTLFunctionNull;
	}

	// robustBufferAccess2's clamps. The FEATURE bit is still false
	// (the CTS families that would adjudicate it skip on every
	// portability-subset implementation), so in a shipping run this is off and costs nothing;
	// diagnostic checks reach it through MVK_ROBUST_TEST_FORCE_CLAMP. When the bit flips,
	// `getEnabledRobustness2Features().robustBufferAccess2` is what turns it on.
	bool robustBufferAccess =
		mvkPipelineNeedsRobustBufferAccess(this, getRobustnessCreateInfo(pCreateInfo), &pCreateInfo->stage, 1);	//

	bool canEmulate = _device->usesSamplerRecords() && _layout->hasSamplerRecordBindings();
	MVKStageSamplerLoweringMasks m;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableReductionMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmRedMask = {};
	bool hasWarmBiasMask = false;
	bool hasWarmRedMask = false;
	uint64_t pipelineKey = 0;
	MVKPipelineLoweringPlan plan;
	if (canEmulate) {
		pipelineKey = mvkStartPipelineLoweringKey(2u, _layout);
		mvkMixStageLoweringKey(pipelineKey, 0u, _module, pSS->pName, pSS->flags, pSS->pSpecializationInfo,
		                       hasReqSubgroupSize ? reqSubgroupSize : 0u);
		mvkFnvMix64(pipelineKey, static_cast<uint64_t>(robustBufferAccess ? 1u : 0u) |
		                         (static_cast<uint64_t>(_allowsDispatchBase ? 1u : 0u) << 1));
		pipelineKey = mvkFinishPipelineLoweringKey(pipelineKey);

		const uint8_t deviceMask = mvkEffectiveDeviceSamplerLoweringMask(_device);
		m = _layout->computeStageSamplerLoweringMasks(
			_module, pSS->pName, spv::ExecutionModelGLCompute, getMVKConfig().texture1DAs2D, false, deviceMask);
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			usedMutableLodBiasMask[s] = m.mutableLodBiasMask[s];
			usedMutableReductionMask[s] = m.mutableReductionMask[s];
		}
		hasWarmBiasMask = (_pipelineCache && _pipelineCache->getPipelineLodBiasMask(pipelineKey, warmBiasMask));
		hasWarmRedMask = (_pipelineCache && _pipelineCache->getPipelineReductionMask(pipelineKey, warmRedMask));
		plan = mvkComputePipelineLoweringPlan(m.immutableMask, m.mutableMask,
		                                      usedMutableLodBiasMask, hasWarmBiasMask, warmBiasMask,
		                                      usedMutableReductionMask, hasWarmRedMask, warmRedMask);
	}

	const bool wantLazy = canEmulate && (plan.needTwinC13 || plan.needTwinC13Wide || plan.needTwinRed || plan.needTwinRedWide);
	const bool failOnCompile = shouldFailOnPipelineCompileRequired();
	MVKScopedLazyModuleRetainList retainedMods;
	bool capFallback = false;
	if (wantLazy) {
		if (!failOnCompile) {
			if (!retainedMods.retainModule(_module)) {
				retainedMods.releaseAll();
				capFallback = true;
			}
		} else if (mvkModuleNeedsCapFallbackUnderFailOnCompile(_device, _module)) {
			capFallback = true;
		}
	}

	const uint8_t effectiveMask = capFallback ? static_cast<uint8_t>(m.immutableMask | m.mutableMask) : plan.primaryMask;
	const uint8_t primaryStageMask = static_cast<uint8_t>((m.immutableMask | m.mutableMask) & effectiveMask);
	const auto& effectiveBiasMask = capFallback ? usedMutableLodBiasMask : plan.primaryLodBiasMask;
	const auto& effectiveRedMask  = capFallback ? usedMutableReductionMask : plan.primaryReductionMask;
	MVKMTLFunction func = compileComputeStageFunction(_module,
													  pSS->pName,
													  pSS->flags,
													  hasReqSubgroupSize,
													  reqSubgroupSize,
													  robustBufferAccess,
													  pSS->pSpecializationInfo,
													  primaryStageMask,
													  canEmulate ? &effectiveBiasMask : nullptr,
													  canEmulate ? &effectiveRedMask : nullptr,
													  nullptr,
													  false,
													  _stageResources,
													  pStageFB,
													  pOutMTLLib,
													  pOutBaseFCValues);
	_primaryLoweringMask = effectiveMask;
	_primaryLodBiasMask = effectiveBiasMask;
	_primaryReductionMask = effectiveRedMask;

	if (wantLazy && func.getMTLFunction()) {
		if (!capFallback) {
			if (failOnCompile && !retainedMods.retainModule(_module)) {
				// Rare mid-lookup concurrent cap-fill race under FAIL_ON_PIPELINE_COMPILE_REQUIRED:
				// abort before MTLComputePipelineDescriptor / PSO creation and report compile-required.
				retainedMods.releaseAll();
				if ((pOutMTLLib && *pOutMTLLib) || (pOutBaseFCValues && *pOutBaseFCValues)) {
					@synchronized (getMTLDevice()) {
						if (pOutMTLLib && *pOutMTLLib) { [*pOutMTLLib release]; *pOutMTLLib = nil; }
						if (pOutBaseFCValues && *pOutBaseFCValues) { [*pOutBaseFCValues release]; *pOutBaseFCValues = nil; }
					}
				}
				if (pStageFB) {
					pStageFB->flags = 0;
					pStageFB->duration = 0;
				}
				setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
				_stageResources = {};
				return MVKMTLFunctionNull;
			}
			auto state = std::make_unique<MVKComputeSamplerLoweringState>();
			state->mtlDevice = [getMTLDevice() retain];
			state->entryPointName = pSS->pName ? pSS->pName : "main";
			state->stageFlags = pSS->flags;
			state->hasRequiredSubgroupSize = hasReqSubgroupSize;
			state->requiredSubgroupSize = reqSubgroupSize;
			state->robustBufferAccess = robustBufferAccess;
			state->stageImmMask = m.immutableMask;
			state->stageMutMask = m.mutableMask;
			state->usedMutableLodBiasMask = usedMutableLodBiasMask;
			state->usedMutableReductionMask = usedMutableReductionMask;
			for (uint32_t s = 0; s < _descriptorSetCount && s < kMVKMaxDescriptorSetCount; s++) {
				const MVKDescriptorSetLayout* dsl = _layout->getEffectiveDescriptorSetLayout(s);
				state->dslSamplerHashes[s] = dsl ? dsl->samplerLayoutHash() : 0ull;
			}
			state->pipelineLoweringKey = pipelineKey;
			state->livePipelineCache = _pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
			if (const VkSpecializationInfo* sp = pSS->pSpecializationInfo) {
				state->hasSpecInfo = true;
				if (sp->mapEntryCount && sp->pMapEntries) {
					state->specEntries.assign(sp->pMapEntries, sp->pMapEntries + sp->mapEntryCount);
				}
				if (sp->dataSize && sp->pData) {
					const char* bytes = static_cast<const char*>(sp->pData);
					state->specData.assign(bytes, bytes + sp->dataSize);
				}
			}
			state->slots[0].needed.store(plan.needTwinC13, std::memory_order_release);
			state->slots[0].loweringMask = plan.twinC13Mask;
			state->slots[1].needed.store(plan.needTwinC13Wide, std::memory_order_release);
			state->slots[1].loweringMask = plan.twinC13WideMask;
			state->slots[2].needed.store(plan.needTwinRed, std::memory_order_release);
			state->slots[2].loweringMask = plan.twinRedMask;
			state->slots[3].needed.store(plan.needTwinRedWide, std::memory_order_release);
			state->slots[3].loweringMask = plan.twinRedWideMask;
			state->pendingModuleSlotsMask = (plan.needTwinC13 ? 1u : 0u) |
			                                (plan.needTwinC13Wide ? 2u : 0u) |
			                                (plan.needTwinRed ? 4u : 0u) |
			                                (plan.needTwinRedWide ? 8u : 0u);
			state->retainedModule = retainedMods.detach(0);
			_samplerLowering = std::move(state);
		} else {
			mvkRecordCapFallbackPipelineSamplerMasks(_device, _pipelineCache, pipelineKey, m.mutableMask,
			                                         usedMutableLodBiasMask, usedMutableReductionMask);
		}
	}

	return func;
}

void MVKComputeSamplerLoweringState::releaseRetainedInputs() {
	MVKShaderModule* modToRelease = nullptr;
	MTLComputePipelineDescriptor* descToRelease = nullptr;
	{
		std::lock_guard<std::mutex> guard(retainReleaseLock);
		modToRelease = retainedModule;
		retainedModule = nullptr;
		descToRelease = templatePipelineDesc;
		templatePipelineDesc = nil;
		pendingModuleSlotsMask = 0;
	}
	if (descToRelease) {
		if (mtlDevice) {
			@synchronized (mtlDevice) {
				[descToRelease release];
			}
		} else {
			[descToRelease release];
		}
	}
	if (modToRelease) {
		modToRelease->releaseFromLazySamplerLowering();
	}
}

MVKComputeSamplerLoweringState::~MVKComputeSamplerLoweringState() {
	releaseRetainedInputs();
	for (auto& slot : slots) {
		if (slot.specCache) {
			slot.specCache->cancel();
			slot.specCache.reset();
		}
	}
	if (mtlDevice) {
		@synchronized (mtlDevice) {
			[slots[0].loweredPipelineState release];
			[slots[1].loweredPipelineState release];
			[slots[2].loweredPipelineState release];
			[slots[3].loweredPipelineState release];
		}
		[mtlDevice release];
		mtlDevice = nil;
	} else {
		[slots[0].loweredPipelineState release];
		[slots[1].loweredPipelineState release];
		[slots[2].loweredPipelineState release];
		[slots[3].loweredPipelineState release];
	}
}

uint8_t MVKComputePipeline::activeLoweringMask(MVKSamplerLoweringSlot slot) const {
	uint32_t slotIdx = mvkSamplerTwinSlotIndex(slot);
	if (slotIdx < 4u && _samplerLowering) {
		const auto& ts = _samplerLowering->slots[slotIdx];
		if (ts.loweredPipelineState) { return ts.loweringMask; }
	}
	return _primaryLoweringMask;
}

MVKSamplerLoweringSlot MVKComputePipeline::resolveSamplerLoweringSlot(const MVKDynamicSamplerLoweringReq& dynReq,
																	  id<MTLComputePipelineState>* outPSO,
																	  const MVKPipelineStageResourceInfo** outResources) {
	if (outPSO) { *outPSO = _mtlPipelineState; }
	if (outResources) { *outResources = &_stageResources; }
	MVKComputeSamplerLoweringState* state = _samplerLowering.get();
	if (!state || dynReq.needsMask == 0) { return MVKSamplerLoweringSlot::Primary; }

	auto ensureSlot = [&](MVKSamplerLoweringSlot slot,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerBiasMask,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerReductionMask) -> bool {
		uint32_t slotIdx = mvkSamplerTwinSlotIndex(slot);
		if (slotIdx >= 4u) { return false; }
		auto& ts = state->slots[slotIdx];
		if (!ts.needed.load(std::memory_order_acquire)) { return false; }
		if (ts.compileState.load(std::memory_order_acquire) == 2) {
			return ts.loweredPipelineState != nil;
		}

		uint8_t expected = 0;
		if (ts.compileState.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
			id<MTLComputePipelineState> newPSO = nil;
			MVKPipelineStageResourceInfo newRes = {};
			std::unique_ptr<MVKSamplerRecordSpecCache> newSpecCache;
			MVKShaderModule* mod = nil;
			MTLComputePipelineDescriptor* tplDesc = nil;
			bool slotActive = false;
			{
				std::lock_guard<std::mutex> guard(state->retainReleaseLock);
				slotActive = (state->pendingModuleSlotsMask & static_cast<uint8_t>(1u << slotIdx)) != 0;
				if (slotActive) {
					mod = state->retainedModule;
					tplDesc = state->templatePipelineDesc;
				}
			}
			std::array<uint64_t, kMVKMaxDescriptorSetCount> targetBiasMask = {};
			std::array<uint64_t, kMVKMaxDescriptorSetCount> targetRedMask = {};
			if (slot == MVKSamplerLoweringSlot::TwinC13) {
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					uint64_t obs = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
					uint64_t trig = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
					targetBiasMask[s] = (_primaryLodBiasMask[s] | obs | trig) & state->usedMutableLodBiasMask[s];
					targetRedMask[s] = _primaryReductionMask[s] & state->usedMutableReductionMask[s];
				}
			} else if (slot == MVKSamplerLoweringSlot::TwinC13Wide) {
				targetBiasMask = state->usedMutableLodBiasMask;
				targetRedMask = _primaryReductionMask;
			} else if (slot == MVKSamplerLoweringSlot::TwinRed) {
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					uint64_t obsBias = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
					uint64_t trigBias = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
					targetBiasMask[s] = (_primaryLodBiasMask[s] | obsBias | trigBias) & state->usedMutableLodBiasMask[s];
					uint64_t obsRed = _device->getObservedReductionMask(state->dslSamplerHashes[s]);
					uint64_t trigRed = triggerReductionMask ? (*triggerReductionMask)[s] : 0ull;
					targetRedMask[s] = (_primaryReductionMask[s] | obsRed | trigRed) & state->usedMutableReductionMask[s];
				}
			} else if (slot == MVKSamplerLoweringSlot::TwinRedWide) {
				targetBiasMask = state->usedMutableLodBiasMask;
				targetRedMask = state->usedMutableReductionMask;
			}
			const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeBiasPtr = &targetBiasMask;
			const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeRedPtr = &targetRedMask;

			if (slotActive && mod && tplDesc) {
				@autoreleasepool {
					VkSpecializationInfo specInfo = {};
					const VkSpecializationInfo* pSpec = nullptr;
					if (state->hasSpecInfo) {
						specInfo.mapEntryCount = static_cast<uint32_t>(state->specEntries.size());
						specInfo.pMapEntries = state->specEntries.data();
						specInfo.dataSize = state->specData.size();
						specInfo.pData = state->specData.data();
						pSpec = &specInfo;
					}
					uint8_t stageMask = (state->stageImmMask | state->stageMutMask) & ts.loweringMask;
					if (!mvkSamplerTestCoupleReductionAndBias()) {
						if ((state->stageImmMask & kMVKSamplerLowerLodBias) == 0 && !mvkAnySamplerBit(targetBiasMask)) {
							stageMask &= static_cast<uint8_t>(~kMVKSamplerLowerLodBias);
						}
						if ((state->stageImmMask & kMVKSamplerLowerReduction) == 0 && !mvkAnySamplerBit(targetRedMask)) {
							stageMask &= static_cast<uint8_t>(~kMVKSamplerLowerReduction);
						}
					}
					id<MTLLibrary> twinMTLLib = nil;
					MTLFunctionConstantValues* twinBaseFCVals = nil;
					MVKMTLFunction func = compileComputeStageFunction(mod,
																	  state->entryPointName.c_str(),
																	  state->stageFlags,
																	  state->hasRequiredSubgroupSize,
																	  state->requiredSubgroupSize,
																	  state->robustBufferAccess,
																	  pSpec,
																	  stageMask,
																	  activeBiasPtr,
																	  activeRedPtr,
																	  state->livePipelineCache,
																	  true,
																	  newRes,
																	  nullptr,
																	  &twinMTLLib,
																	  &twinBaseFCVals);
					if (id<MTLFunction> mtlFunc = func.getMTLFunction()) {
						MTLComputePipelineDescriptor* twinDesc = [tplDesc copy];
						if (twinDesc) {
							twinDesc.computeFunction = mtlFunc;
							twinDesc.binaryArchives = nil;
							MVKSamplerReductionCompileSink* sink = new MVKSamplerReductionCompileSink(_device);
							const bool hasSubst = hasShaderSubstitute();
							MVKDeferredCompileDiagnostics deferredDiag;
							MVKBinaryArchiveLookupSet lookup;
							if (!hasSubst) {
								lookup.appSnap = mvkSnapshotLiveBinaryArchive(
									state->livePipelineCache, nullptr, false, deferredDiag, sink);
								lookup.devCache = _device->getPersistentBinaryArchiveCache();
								lookup.domain = MVKPersistDomain::General;
							}
							const MVKBinaryArchiveLookupSet* pLookup = (!hasSubst && (lookup.appSnap || lookup.devCache)) ? &lookup : nullptr;
							uint32_t hitMask = kMVKArchiveHitNone;
							uint64_t devSnapEpoch = 0;
							MVKDeferredCompileDiagnostics plcDiag;
							MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(sink);
							plc->beginAsyncMTLComputePipelineState(twinDesc, pLookup, &devSnapEpoch);
							newPSO = plc->awaitMTLComputePipelineState(plcDiag, &hitMask);
							plc->destroy();
							deferredDiag.appendFrom(plcDiag);
							if (newPSO && !hasSubst) {
								if (lookup.appSnap && (hitMask & kMVKArchiveHitApp) == 0) {
									mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), twinDesc, lookup.appSnap, state->livePipelineCache, nullptr, deferredDiag, sink);
								}
								if (hitMask == kMVKArchiveHitNone && lookup.devCache && !mvkPipeCacheTestFailGeneralAdd()) {
									lookup.devCache->enqueueRecordCompute(MVKPersistDomain::General, twinDesc, devSnapEpoch);
								}
							}
							lookup.appSnap.release();
							deferredDiag.emit();
							if (newPSO) {
								char obsLine[96];
								snprintf(obsLine, sizeof(obsLine), "TWINARCH kind=compute archive_hit=%u", (hitMask != kMVKArchiveHitNone) ? 1u : 0u);
								mvkRecordSamplerObsLine(obsLine);
								if (!func.shaderConversionResults.samplerRecordFCs.empty() &&
								    twinMTLLib &&
								    !_device->isSamplerTestNoFCSpecialize() &&
								    !mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) &&
								    _layout && !_layout->hasDescriptorBuffer() && !_layout->hasArgEncoder()) {
									MVKSamplerRecordSpecCache::StageInit si;
									si.mtlLibrary = twinMTLLib;
									si.baseFCValues = twinBaseFCVals;
									si.functionName = func.shaderConversionResults.entryPoint.mtlFunctionName;
									si.samplerRecordFCs = MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
										func.shaderConversionResults.samplerRecordFCs.data(),
										func.shaderConversionResults.samplerRecordFCs.size());
									newSpecCache = MVKSamplerRecordSpecCache::createCompute(
										_device, _layout, twinDesc, si, state->livePipelineCache, hasShaderSubstitute(),
										_shaderHash ^ static_cast<uint64_t>(slotIdx + 1u));
								}
							}
							sink->destroy();
							@synchronized (getMTLDevice()) {
								[twinDesc release];
							}
						}
					}
					if (twinMTLLib || twinBaseFCVals) {
						@synchronized (getMTLDevice()) {
							[twinMTLLib release];
							[twinBaseFCVals release];
						}
					}
				}
				if (newPSO && !verifyImplicitBuffers(newRes.implicitBuffers, "Compute", _descriptorBufferCounts.stages[kMVKShaderStageCompute], this, false)) {
					[newPSO release];
					newPSO = nil;
					newRes = {};
					newSpecCache.reset();
				}
			}

			{
				std::lock_guard<std::mutex> guard(ts.waitLock);
				ts.loweredStageResources = std::move(newRes);
				ts.loweredPipelineState = newPSO;
				ts.specCache = std::move(newSpecCache);
				if (newPSO) {
					ts.compiledBiasMask = targetBiasMask;
					ts.compiledReductionMask = targetRedMask;
				}
				ts.compileState.store(2, std::memory_order_release);
			}
			ts.waitCV.notify_all();

			if (newPSO) {
				if (slot == MVKSamplerLoweringSlot::TwinC13 || slot == MVKSamplerLoweringSlot::TwinC13Wide) {
					mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
				} else if (slot == MVKSamplerLoweringSlot::TwinRed || slot == MVKSamplerLoweringSlot::TwinRedWide) {
					mvkRecordLiveCachePipelineReductionMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledReductionMask);
					if (mvkAnySamplerBit(ts.compiledBiasMask)) {
						mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
					}
				}
			}

			bool releaseNow = false;
			if (slotActive) {
				std::lock_guard<std::mutex> relGuard(state->retainReleaseLock);
				uint8_t clearBits = static_cast<uint8_t>(1u << slotIdx);
				if (slot == MVKSamplerLoweringSlot::TwinC13 && newPSO &&
				    state->slots[1].compileState.load(std::memory_order_acquire) == 0 &&
				    mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask)) {
					state->slots[1].needed.store(false, std::memory_order_release);
					clearBits |= static_cast<uint8_t>(1u << 1);
				}
				if (slot == MVKSamplerLoweringSlot::TwinRed && newPSO &&
				    state->slots[3].compileState.load(std::memory_order_acquire) == 0 &&
				    mvkCoversSamplerMask(state->usedMutableReductionMask, ts.compiledReductionMask) &&
				    ((state->slots[3].loweringMask & kMVKSamplerLowerLodBias) == 0 ||
				     mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask))) {
					state->slots[3].needed.store(false, std::memory_order_release);
					clearBits |= static_cast<uint8_t>(1u << 3);
				}
				state->pendingModuleSlotsMask &= static_cast<uint8_t>(~clearBits);
				releaseNow = (state->pendingModuleSlotsMask == 0);
			}
			if (releaseNow) {
				state->releaseRetainedInputs();
			}
		} else {
			std::unique_lock<std::mutex> waitGuard(ts.waitLock);
			ts.waitCV.wait(waitGuard, [&] { return ts.compileState.load(std::memory_order_acquire) == 2; });
		}
		return ts.loweredPipelineState != nil;
	};

	const bool needRed = ((dynReq.needsMask & kMVKSamplerLowerReduction) != 0) &&
	                     !mvkCoversSamplerMask(dynReq.activeReductionMask, _primaryReductionMask);
	const bool needBias = ((dynReq.needsMask & kMVKSamplerLowerLodBias) != 0) &&
	                      !mvkCoversSamplerMask(dynReq.activeLodBiasMask, _primaryLodBiasMask);
	if (needRed) {
		if (state->slots[2].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinRed, &dynReq.activeLodBiasMask, &dynReq.activeReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeReductionMask, state->slots[2].compiledReductionMask) &&
		    (((dynReq.needsMask & kMVKSamplerLowerLodBias) == 0) ||
		     mvkCoversSamplerMask(dynReq.activeLodBiasMask, state->slots[2].compiledBiasMask))) {
			if (outPSO) { *outPSO = state->slots[2].loweredPipelineState; }
			if (outResources) { *outResources = &state->slots[2].loweredStageResources; }
			return MVKSamplerLoweringSlot::TwinRed;
		}
		if (state->slots[3].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinRedWide, &state->usedMutableLodBiasMask, &state->usedMutableReductionMask)) {
			if (outPSO) { *outPSO = state->slots[3].loweredPipelineState; }
			if (outResources) { *outResources = &state->slots[3].loweredStageResources; }
			return MVKSamplerLoweringSlot::TwinRedWide;
		}
	}
	if (needBias && !needRed) {
		if (state->slots[0].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinC13, &dynReq.activeLodBiasMask, &_primaryReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeLodBiasMask, state->slots[0].compiledBiasMask)) {
			if (outPSO) { *outPSO = state->slots[0].loweredPipelineState; }
			if (outResources) { *outResources = &state->slots[0].loweredStageResources; }
			return MVKSamplerLoweringSlot::TwinC13;
		}
		if (state->slots[1].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinC13Wide, &state->usedMutableLodBiasMask, &_primaryReductionMask)) {
			if (outPSO) { *outPSO = state->slots[1].loweredPipelineState; }
			if (outResources) { *outResources = &state->slots[1].loweredStageResources; }
			return MVKSamplerLoweringSlot::TwinC13Wide;
		}
	}
	return MVKSamplerLoweringSlot::Primary;
}

uint32_t MVKComputePipeline::getImplicitBufferIndex(uint32_t bufferIndexOffset) {
	return getMetalFeatures().maxPerStageBufferCount - (bufferIndexOffset + 1);
}

MVKComputePipeline::~MVKComputePipeline() {
	if (_primarySpecCache) {
		_primarySpecCache->cancel();
		_primarySpecCache.reset();
	}
	id<MTLComputePipelineState> loweredPSO0 = nil;
	id<MTLComputePipelineState> loweredPSO1 = nil;
	id<MTLComputePipelineState> loweredPSO2 = nil;
	id<MTLComputePipelineState> loweredPSO3 = nil;
	if (_samplerLowering) {
		_samplerLowering->releaseRetainedInputs();
		for (auto& slot : _samplerLowering->slots) {
			if (slot.specCache) {
				slot.specCache->cancel();
				slot.specCache.reset();
			}
		}
		loweredPSO0 = _samplerLowering->slots[0].loweredPipelineState;
		_samplerLowering->slots[0].loweredPipelineState = nil;
		loweredPSO1 = _samplerLowering->slots[1].loweredPipelineState;
		_samplerLowering->slots[1].loweredPipelineState = nil;
		loweredPSO2 = _samplerLowering->slots[2].loweredPipelineState;
		_samplerLowering->slots[2].loweredPipelineState = nil;
		loweredPSO3 = _samplerLowering->slots[3].loweredPipelineState;
		_samplerLowering->slots[3].loweredPipelineState = nil;
	}
	@synchronized (getMTLDevice()) {
		[_mtlPipelineState release];
		[loweredPSO0 release];
		[loweredPSO1 release];
		[loweredPSO2 release];
		[loweredPSO3 release];
	}
	if (_ownsModule && _module) _module->destroy();
}


#pragma mark -
#pragma mark MVKRayTracingPipeline

// The per-pipeline scheduler kernel. It computes the launch thread, populates the
// dispatch context, reads the raygen SBT record, and calls the raygen stage through
// the visible-function table. The spvDispatchContext layout here and the one emitted
// by SPIRV-Cross (SPVFuncImplRayDispatchContext) are both printed from the frozen
// definition in internal architecture; any change is an ABI break across the two
// emitters and vkGetRayTracingShaderGroupHandlesKHR.
static NSString* const _MVKRTSchedulerShaderSource = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct spvShaderGroupHandle
{
    uint pad[4];
    uint kind;
    uint fnIndex[3];
};

struct spvDispatchContext;
using spvStageFn = void(thread spvDispatchContext&);

struct spvDispatchContext
{
    uint3 launchId;
    uint3 launchSize;
    float3 worldRayOrigin;
    float3 worldRayDirection;
    float3 objectRayOrigin;
    float3 objectRayDirection;
    float rayTMin;
    float rayTMax;
    uint incomingRayFlags;
    uint cullMask;
    uint hitKind;
    uint instanceId;
    uint instanceCustomIndex;
    uint geometryIndex;
    uint primitiveId;
    float2 barycentrics;
    float4x3 objectToWorld;
    float4x3 worldToObject;
    ulong raygenSBTAddress, raygenSBTStride, raygenSBTSize;
    ulong missSBTAddress, missSBTStride, missSBTSize;
    ulong hitSBTAddress, hitSBTStride, hitSBTSize;
    ulong callableSBTAddress, callableSBTStride, callableSBTSize;
    device uchar* shaderRecord;
    thread uchar* payload;
    thread uchar* hitAttributes;
    thread uchar* callableData;
    uint sbtRecordOffset;
    uint sbtRecordStride;
    uint missIndex;
    ulong descriptorSets[8];
    ulong pushConstants;
    visible_function_table<spvStageFn> stages;
    ulong schedulerParams;
    ulong atomic64LockTable;
};

struct spvSchedulerParams
{
    uint3 launchSize;
    ulong raygenSBTAddress, raygenSBTStride, raygenSBTSize;
    ulong missSBTAddress, missSBTStride, missSBTSize;
    ulong hitSBTAddress, hitSBTStride, hitSBTSize;
    ulong callableSBTAddress, callableSBTStride, callableSBTSize;
    ulong descriptorSets[8];
    ulong pushConstants;
    ulong launchSizeAddress;
    ulong indirectCommand2Address;
    ulong paramsAddress;
    ulong atomic64LockTable;
    ulong samplerRecords;
    ulong compactIFBAddress;
    ulong compactIFBMaxBytes;
    ulong robustZeroAddress;
    ulong dynamicOffsets;
};

kernel void spvRTScheduler(uint3 tid [[thread_position_in_grid]],
                           constant spvSchedulerParams& params [[buffer(0)]],
                           visible_function_table<spvStageFn> stages [[buffer(1)]])
{
    // Indirect traces (vkCmdTraceRaysIndirectKHR) only know the launch size on-GPU:
    // read it from the VkTraceRaysIndirectCommandKHR the app pointed us at.
    uint3 launchSize = params.launchSize;
    if (params.launchSizeAddress != 0ul) {
        device const uint* pLaunch = reinterpret_cast<device const uint*>(params.launchSizeAddress);
        launchSize = uint3(pLaunch[0], pLaunch[1], pLaunch[2]);
    }
    if (any(tid >= launchSize)) { return; }

    alignas(16) uchar hitAttributeStorage[32];

    spvDispatchContext ctx;
    ctx.launchId = tid;
    ctx.launchSize = launchSize;
    ctx.raygenSBTAddress = params.raygenSBTAddress;
    ctx.raygenSBTStride = params.raygenSBTStride;
    ctx.raygenSBTSize = params.raygenSBTSize;
    ctx.missSBTAddress = params.missSBTAddress;
    ctx.missSBTStride = params.missSBTStride;
    ctx.missSBTSize = params.missSBTSize;
    ctx.hitSBTAddress = params.hitSBTAddress;
    ctx.hitSBTStride = params.hitSBTStride;
    ctx.hitSBTSize = params.hitSBTSize;
    ctx.callableSBTAddress = params.callableSBTAddress;
    ctx.callableSBTStride = params.callableSBTStride;
    ctx.callableSBTSize = params.callableSBTSize;
    // vkCmdTraceRaysIndirect2KHR: all four SBT regions come from the
    // VkTraceRaysIndirectCommand2KHR at this device address (raygen has
    // address+size only; size doubles as its stride). The launch size was
    // already read above via launchSizeAddress = this address + 88.
    if (params.indirectCommand2Address != 0ul) {
        device const uint* pCmd2Words = reinterpret_cast<device const uint*>(params.indirectCommand2Address);
        ulong pCmd2[11];
        for (uint wi = 0u; wi < 11u; wi++) {
            pCmd2[wi] = static_cast<ulong>(pCmd2Words[wi * 2u]) | (static_cast<ulong>(pCmd2Words[wi * 2u + 1u]) << 32);
        }
        ctx.raygenSBTAddress = pCmd2[0];
        ctx.raygenSBTSize = pCmd2[1];
        ctx.raygenSBTStride = pCmd2[1];
        ctx.missSBTAddress = pCmd2[2];
        ctx.missSBTSize = pCmd2[3];
        ctx.missSBTStride = pCmd2[4];
        ctx.hitSBTAddress = pCmd2[5];
        ctx.hitSBTSize = pCmd2[6];
        ctx.hitSBTStride = pCmd2[7];
        ctx.callableSBTAddress = pCmd2[8];
        ctx.callableSBTSize = pCmd2[9];
        ctx.callableSBTStride = pCmd2[10];
    }
    for (uint i = 0; i < 8; i++) { ctx.descriptorSets[i] = params.descriptorSets[i]; }
    ctx.pushConstants = params.pushConstants;
    ctx.atomic64LockTable = params.atomic64LockTable;
    ctx.payload = nullptr;
    ctx.hitAttributes = hitAttributeStorage;
    ctx.callableData = nullptr;
    ctx.stages = stages;
    ctx.schedulerParams = params.paramsAddress;

    device const spvShaderGroupHandle* raygen =
        reinterpret_cast<device const spvShaderGroupHandle*>(ctx.raygenSBTAddress);
    ctx.shaderRecord = reinterpret_cast<device uchar*>(ctx.raygenSBTAddress + 32ul);
    // Null-record non-site 3 of 3: deliberately NOT guarded by spvRecLive(). The registry
    // defines no null RAYGEN -- there is no NO_NULL_RAYGEN_SHADERS_BIT and a trace with no
    // raygen is not a thing vkCmdTraceRaysKHR can express -- so a zeroed raygen record is
    // invalid usage rather than a legal null shader. This kernel also ships as an embedded
    // metallib, so the converter option that turns the guard off cannot reach it anyway.
    if (raygen->fnIndex[0] != 4294967295u)
        stages[raygen->fnIndex[0]](ctx);
}
)MSL";

/**
 * Note: the software-traversal scheduler VARIANT, as two exact substitutions
 * into the source above. The traversal loop and the stages it calls need two more context fields,
 * and this is how they are added FOR THOSE PIPELINES ONLY.
 *
 * ⚠⚠ THEY ARE NOT IN THE BASE STRUCT, AND THAT IS A MEASUREMENT RATHER THAN A PREFERENCE.
 * Emitting them unconditionally — 36 bytes on a thread-local struct, plus a 32-store zero-init per
 * thread — cost the plain visible-function RT path **+74%** (2.43 -> 4.23 ms/dispatch on
 * rt_pipeline_bench case A, 4 interleaved A/B reps, medians 2.50 vs 4.27), and every other
 * hardware case 3-22%. The standing constraint on is that pipelines Metal can traverse in
 * hardware carry no regression, so the hardware layout is byte-identical to what shipped before it.
 *
 * The cost of the split is one extra MSL front-end compile per device, paid only by a
 * software-traversal pipeline: the embedded metallib carries the HARDWARE variant, and the
 * software one is compiled from this source at first use.
 *
 * ⚠ Both substitutions are checked for having applied (see the getter). A silently-inert one
 * would leave the scheduler and the converted stages disagreeing about the context layout, which
 * is a stack overwrite rather than a wrong picture.
 *
 * ⚠⚠ : EACH ANCHOR MUST MATCH EXACTLY ONCE, AND THE TAIL IS THE CONTEXT STRUCT'S OWN TWO LINES.
 * previously the tail anchor was ` ulong atomic64LockTable;\n};` alone, and that text ends
 * BOTH spvDispatchContext and spvSchedulerParams. stringByReplacingOccurrencesOfString replaces
 * every occurrence, so the software variant's spvSchedulerParams silently gained the two fields
 * too — 36 bytes the CPU mirror (MVKRayTracingSchedulerParams, 224 bytes) and the params buffer
 * bound at slot 0 do not have — while the drift check below only asked whether the substitution
 * applied AT ALL. `    ulong schedulerParams;` precedes the lock table only in the context struct
 * (the params struct has `paramsAddress` there), so the two-line anchor is unique; the getter now
 * COUNTS both anchors and refuses unless each occurs once. The fields are inserted before the
 * anchor's closing `};` (mvkRTSchedulerSWTail), which is why _MVKRTSchedulerCtxTailSW holds the two
 * added lines only: keep that exact anchor literal for the software-traversal tail and
 * compares it against SPIRV-Cross's guarded fields, line by line.
 * Fault-injection, both default off: MVK_RTPIPE_TEST_SW_TAIL_ONE_LINE=1 uses the pre-fix one-line anchor
 * (counted 2, so REFUSED), and MVK_RTPIPE_TEST_SW_SUBST_UNCOUNTED=1 keeps only the old "applied at
 * all" check; both together reproduce the defect. Validated by RT scheduler parameter checks,
 * which reads the sources MVK_CONFIG_SHADER_DUMP_DIR now writes (rt-scheduler-{hw,sw}.metal).
 */
static NSString* const _MVKRTSchedulerCtxTail   = @"    ulong schedulerParams;\n"
                                                   "    ulong atomic64LockTable;\n};";
static NSString* const _MVKRTSchedulerCtxTailSW = @"    uchar rtHitAttrs[32];\n"
                                                   "    uint rtHitStatus;\n";
#if MVK_ENABLE_TEST_KNOBS
/** Diagnostic toggle only (MVK_RTPIPE_TEST_SW_TAIL_ONE_LINE): the PRE-FIX anchor, which occurs twice. */
static NSString* const _MVKRTSchedulerCtxTailOneLine = @"    ulong atomic64LockTable;\n";
#endif
static NSString* const _MVKRTSchedulerInit      = @"    ctx.schedulerParams = params.paramsAddress;\n";
static NSString* const _MVKRTSchedulerInitSW    = @"    ctx.schedulerParams = params.paramsAddress;\n"
                                                   "    ctx.rtHitStatus = 0u;\n"
                                                   "    for (uint i = 0; i < 32u; i++) { ctx.rtHitAttrs[i] = 0u; }\n";

#if MVK_ENABLE_TEST_KNOBS
/** The exact clamp statement, INCLUDING its newline, so the removal below cannot half-apply. */
static NSString* const _MVKRTSchedulerGridClampStmt = @"    if (any(tid >= launchSize)) { return; }\n";
#endif

/**
 * MVK_RTPIPE_TEST_NO_GRID_CLAMP=1 deletes `if (any(tid >= launchSize)) { return; }` from the
 * scheduler kernel — the diagnostic for testing `rt-pipeline` ray-tracing validation. Every thread the
 * dispatch launches then runs raygen with an out-of-range gl_LaunchIDEXT.
 *
 * ⚠ THE CLAMP IS DEAD CODE ON THE DIRECT PATH, as Measured:
 * MVKCmdDispatch.mm's direct branch uses `[mtlEncoder dispatchThreads:]`, Metal's NON-UNIFORM
 * threadgroup dispatch, which launches exactly _width x _height x _depth threads, so `tid` never
 * reaches `launchSize` there. Only the indirect branch
 * (`dispatchThreadgroupsWithIndirectBuffer:`) rounds up to whole threadgroups. The guard-word
 * assertions in tests therefore carry this path from the INDIRECT
 * traces ([10/26], [22/26]); the direct trace's guard check ([8/26]) is a labelled CONTROL that
 * must stay green under this knob. the ABI layout.
 *
 * ⚠ WHY A SOURCE MUTATION AND NOT A PARAMS FLAG. The clamp is one MSL statement in a kernel that
 * is otherwise byte-identical per device; a runtime flag would mean shipping a branch in the
 * production scheduler for a test's benefit. Mutating the source also forces the compile path
 * (the embedded metallib carries the UNMUTATED scheduler, so the knob must bypass it — a knob
 * that silently returned the embedded function would be armed and inert).
 */
static bool mvkRTPipeTestNoGridClamp() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_GRID_CLAMP");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * The RT-PIPELINE-CREATION diagnostic overrides (designs in
 * internal architecture). Each restores exactly the pre-fix behaviour of one
 * clause in MVKRayTracingPipeline, and each is armed by a named arm of
 * tests over tests
 * Default-off, compiled into Release, parsed using the shared boolean environment predicate.
 */

/**
 * MVK_RTPIPE_TEST_NO_REBASE=1 makes the library group-index rebase a no-op —
 * `rt-pipeline` ray-tracing validation. A linked library's groups then index the MERGED stage array with
 * library-local indices, so every library's groups select whichever stages happen to sit at
 * those positions (in the pipeline-library test's fixture, the linking pipeline's own first stage).
 */
static bool mvkRTPipeTestNoRebase() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_REBASE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_REBASE_UNUSED=1 rebases VK_SHADER_UNUSED_KHR along with everything else —
 * the OTHER half of ray-tracing validation, and it needs its own knob because NO_REBASE leaves the unused
 * sentinel alone too and so cannot discriminate this clause. A rebased sentinel turns "this
 * group has no any-hit" into "this group's any-hit is stage `stageBase`", which
 * vkGetRayTracingShaderGroupStackSizeKHR reports as a non-zero any-hit stack size.
 */
static bool mvkRTPipeTestRebaseUnused() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_REBASE_UNUSED");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NO_LIB_RETAIN=1 drops retainLibraryContent's module retain —
 * `rt-pipeline` ray-tracing validation. vkDestroyShaderModule between library creation and link then really
 * deletes the MVKShaderModule (MVKBaseObject.h's refcount mixin takes it to 0 and
 * destroy() deletes), and the link reads freed heap through rs.stageCI.module.
 * ⚠ WITHOUT libgmalloc THAT READ IS SILENT. The paired arm runs under
 * DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib, where it faults deterministically.
 */
static bool mvkRTPipeTestNoLibRetain() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_LIB_RETAIN");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NO_SPEC_COPY=1 drops retainLibraryContent()'s specialization deep-copy —
 * the SECOND defect of ray-tracing validation, split out because it fails differently. The retained stage then
 * keeps the app's own VkSpecializationInfo pointer, so the link reads whatever the app's
 * storage holds by then. That is a VALUE failure and needs no guard malloc: the pipeline-library test overwrites
 * the storage after creating the library, and the specialized constant reaches the shader wrong.
 */
static bool mvkRTPipeTestNoSpecCopy() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_SPEC_COPY");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NO_PAYLOAD_SCAN=1 skips the SPIR-V ray-payload scan —
 * ray-tracing validation — so _maxPipelineRayPayloadSize stays 0 and every consumer falls back to the 64-byte
 * floor. Observable host-side through vkGetRayTracingShaderGroupStackSizeKHR.
 * ⚠ A FIXTURE MUST NOT SUPPLY pLibraryInterface: that sets _maxPipelineRayPayloadSize before
 * the scan is reached, the `== 0` guard skips the scan on both sides, and the arm is a silent
 * pass. the pipeline-library test hard-fails on a library interface for exactly that reason.
 */
static bool mvkRTPipeTestNoPayloadScan() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_PAYLOAD_SCAN");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NO_SW_TRAVERSAL=1 forces the software traversal OFF, so a pipeline whose
 * any-hit or intersection stage reaches a ray query goes back to being converted as Metal
 * intersection functions — which SPIRV-Cross then refuses by name , exactly as it did
 * previously landed. Fault-injection toggle: with the knob armed the 144
 * `ray_query.…{ahit,isect}_shader.gpu_built.*` cases fail at `VkPipeline = 0` again.
 *
 * Note: it must produce a refusal, never a wrong picture: the whole point of the structured
 * throw is that the hardware cannot run those stages at all, so "off" can only mean "no
 * pipeline", and a green gate under this knob would mean the gate is not reaching the path.
 */
static bool mvkRTPipeTestNoSWTraversal() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_SW_TRAVERSAL");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_FORCE_SW_TRAVERSAL=1 forces the software traversal ON for EVERY ray
 * tracing pipeline with an any-hit or intersection stage, including the ones Metal can
 * traverse in hardware perfectly well.
 *
 * ⭐ This is the arm that gives the software lowering real coverage. Selected naturally, that
 * path is reached only by pipelines carrying a ray query in a traversal-time stage — a narrow
 * slice of CTS. Armed, the whole existing `ray_tracing_pipeline` and `ray_query` surface runs
 * through it, so any-hit ignore/terminate, procedural reports, SBT record selection and hit
 * attributes are all adjudicated against cases whose expected results are already known.
 *
 * ⚠ NOT a performance switch and never on in a shipping run: it moves work Metal's traversal
 * hardware does for free into a shader-side candidate loop. The standing constraint is that
 * the hardware cases carry no regression, and this knob exists to TEST the other path, not to
 * take it.
 */
static bool mvkRTPipeTestForceSWTraversal() {
#if MVK_ENABLE_TEST_KNOBS
	const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_FORCE_SW_TRAVERSAL");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

#if MVK_ENABLE_TEST_KNOBS
/**
 * MVK_RTPIPE_TEST_APPLE10_IFB_MASK64=1 models MTLGPUFamilyApple10+ (Apple10+) hardware intersection function table
 * silicon's 64-byte base-address alignment mask (& ~63) deterministically on < Apple10 hosts, both
 * in spvTraceRay's IFB binding and in MVKCmdDispatch's planar compact-IFB activation.
 * Re-read per call (non-static) so in-process env guards work cleanly.
 */
bool mvkRTPipeTestApple10IFBMask64() {
	const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_APPLE10_IFB_MASK64");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// Diagnostic toggle: disable RT dynamic buffer offsets (restores RT rejection and zero offset-table upload).
bool mvkRTPipeTestNoDynamicOffsets() {
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_NO_DYNAMIC_OFFSETS"));
}
#endif

/**
 * MVK_RTPIPE_TEST_NARROW_PLAIN_MASK=1 narrows plainTraceFlagsMask to 0x1 (RayFlagsOpaqueKHR
 * only), dropping the RayFlagsSkipAABBsKHR bit — ray-tracing validation.
 *
 * ⚠ THE HAZARD DIRECTION IS NARROWING, NOT WIDENING. SPIRV-Cross folds a trace to the
 * plain intersector iff `((constFlags | rt_pipeline_trace_flags) & mask) == mask`
 * (spirv_msl.cpp:12716-12721), i.e. the trace's flags must CONTAIN every mask bit. A too-WIDE
 * mask therefore makes folding HARDER and is safe; a too-NARROW one silently folds a trace that
 * still needs a traversal-time function. With an intersection stage present the correct mask
 * carries 0x200, so a literal-`gl_RayFlagsOpaqueEXT` trace does NOT fold; under this knob the
 * mask is 0x1, `(0x1 & 0x1) == 0x1`, and the site folds away the intersection stage.
 *
 * A boolean rather than a hex value on purpose: the shared predicate is numeric-truthy, and a
 * value knob would need its own row in the value-knob exception table. 0x1 is
 * the one narrowing that matters here, and naming it in the knob keeps the shape.
 */
static bool mvkRTPipeTestNarrowPlainMask() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NARROW_PLAIN_MASK");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NO_NULL_RECORD_GUARD=1 converts every ray tracing stage with the converter's
 * `rt_null_record_guard` OFF, i.e. with `spvRecLive` emitted as `return true;` — the
 * PRE-FIX behaviour, where a shader-binding-table record of all zeroes is dispatched as
 * "call visible function slot 0".
 *
 * ⚠ THIS IS A CONFORMANCE DEFECT ON PURPOSE, AND IT IS THE ONLY WAY THE GATE CAN HAVE FAULT-INJECTION.
 * The registry makes a zeroed entry LEGAL unless the pipeline opts out
 * (VUID-vkCmdTraceRaysKHR-flags-03511 .. -03514), so a zeroed record is a null shader and
 * nothing must run for it. The "unused" sentinel is 0xFFFFFFFF, so it cannot see that case.
 * Armed, `rtnullrec`'s raygen is re-entered through the zeroed record and its entry counter
 * reads 2 — which is exactly what the fixture refuses on.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, by design: `rt_null_record_guard` is archived with the
 * rest of CompilerMSL::Options (mvkValidateCerealArchiveSize requires every member to be), so
 * a pipeline compiled under this knob can never be served to a run without it.
 *
 * Never enable in production: disables the null-record guard and can allow a raygen shader
 * in slot 0 to be re-entered as a hit shader, causing recursive tracing until GPU timeout.
 */
static bool mvkRTPipeTestNoNullRecordGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_NULL_RECORD_GUARD");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_RAYGEN_CTX_SAVE=1 converts every ray tracing stage with the converter's
 * `rt_trace_ctx_save` set to Always — the pre-fix emission, where the trace helper saves the
 * caller's current-ray block and restores it in EVERY stage, ray generation included.
 *
 * ⚠ THIS IS THE A/B ARM, AND IT IS A CORRECT PROGRAM. Unlike the fault-injection knob below, Always ships
 * more work rather than less: it matches the prior emission byte-identically
 * to the old emitter's output for the raygen fixtures (tests, old source against
 * new). A run under it must read like the old dylib, which is what makes it usable as the arm of
 * a perf A/B in the field without rebuilding or substituting MSL.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, by design: `rt_trace_ctx_save` is archived with the rest of
 * CompilerMSL::Options (mvkValidateCerealArchiveSize requires every member to be), so a pipeline
 * compiled under this knob can never be served to a run without it.
 */
#if MVK_ENABLE_TEST_KNOBS
static bool mvkRTPipeTestRaygenCtxSave() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_RAYGEN_CTX_SAVE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

/**
 * MVK_RTPIPE_TEST_NO_CTX_SAVE=1 converts every ray tracing stage with the converter's
 * `rt_trace_ctx_save` set to Never — the trace helper saves and restores the caller's
 * current-ray block in NO stage at all, ray generation or otherwise.
 *
 * ⚠ THIS IS A RECURSION DEFECT ON PURPOSE, AND IT IS THE ONLY WAY THE GATE CAN HAVE FAULT-INJECTION.
 *  drops the block from the RAY-GENERATION flavour only, because a raygen has no caller ray
 * state to protect. The regression that change could introduce is the predicate being wrong in
 * the other direction — skipping in a closest-hit or miss stage too, where a NESTED trace would
 * then silently rewrite the calling stage's gl_WorldRayOriginEXT, gl_HitTEXT,
 * gl_InstanceCustomIndexEXT and the rest of its current-ray builtins. Armed, that is exactly
 * what happens, deterministically and without wedging the GPU, and
 * tests refuses on it.
 *
 * ⚠ NEVER ON IN A SHIPPING RUN, and unlike the raygen knob above it is not a correctness-neutral
 * A/B arm: any pipeline whose closest-hit or miss stage traces is wrong under it.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, for the same reason and by the same mechanism as the knob
 * above. If BOTH knobs are set, Never wins and the driver says so once: a run that asked for the
 *  emission and for no emission at all has asked for two different programs.
 */
static bool mvkRTPipeTestNoCtxSave() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_CTX_SAVE");
		return mvkTestKnobOn(s);
	}();
	return on;
}
#endif

/**
 * the converter's caller-ray-state policy for a ray tracing stage conversion.
 *
 * ⚠ DECIDE UNDER THE GUARD, EMIT AFTER IT IS DROPPED — the `mvkNoteRTLaunch` idiom
 * (MVKCmdDispatch.mm), and here for the same reason. The conflict warning used to live INSIDE a
 * function-local static's initializer, and `MVKBaseObject::reportMessage` does not merely write
 * stderr: it broadcasts to every registered Vulkan debug callback, which is APPLICATION code this
 * driver does not control. A callback that reaches any pipeline creation re-enters this function
 * while its guard variable is still held by the thread initializing it, and the Itanium ABI's
 * answer to recursive initialization of a non-recursive guard is a deadlock (or __cxa_guard_acquire
 * aborting), not a second initialization. Both statics below are initialized from getenv()-once
 * helpers and nothing else, so no callback can run while either guard is held; the warning is
 * emitted from ordinary function scope afterwards.
 *
 * Emitted ONCE per process, and the once-ness is load-bearing: every stage conversion of every ray
 * tracing pipeline calls this, so an unguarded emission would print per stage. The flag is a
 * constant-initialized std::atomic<bool> rather than std::call_once precisely because it must hold
 * no lock while application code runs — call_once would reintroduce the hazard this fix removes.
 * `tests`'s `emission` arm with BOTH knobs armed counts the
 * warning in the driver's captured stderr and requires exactly one across a five-stage pipeline.
 */
static SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::RTTraceCtxSave mvkRTPipeTraceCtxSave() {
	typedef SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::RTTraceCtxSave Policy;
#if MVK_ENABLE_TEST_KNOBS
	static const bool bothArmed = mvkRTPipeTestNoCtxSave() && mvkRTPipeTestRaygenCtxSave();
	static const Policy policy = mvkRTPipeTestNoCtxSave()	  ? Policy::Never
							   : mvkRTPipeTestRaygenCtxSave() ? Policy::Always
															  : Policy::SkipRaygen;
	if (bothArmed) {
		// Constant-initialized (std::atomic<bool>'s converting constructor is constexpr), so this
		// declaration emits no guard variable of its own.
		static std::atomic<bool> warned{false};
		if ( !warned.exchange(true, std::memory_order_relaxed) ) {
			// The static reportMessage form: this function is at file scope and has no
			// MVKBaseObject to log through, which is why the object-scoped MVKLogWarn macro
			// cannot be used here.
			MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_WARNING,
										 "MVK_RTPIPE_TEST_NO_CTX_SAVE and MVK_RTPIPE_TEST_RAYGEN_CTX_SAVE "
										 "are both armed; they ask for two different programs. "
										 "Using NO_CTX_SAVE.");
		}
	}
	return policy;
#else
	return Policy::SkipRaygen;
#endif
}

/**
 * MVK_RTPIPE_TEST_PAYLOAD_FLOOR64=1 restores the pre-fix app-payload capacity: the traversal
 * record's `appPayload` is floored at 64 bytes however small a payload the pipeline declares.
 *
 * ⚠ THIS IS AN A/B ARM AND A CORRECT PROGRAM, not fault-injection check. Like MVK_RTPIPE_TEST_RAYGEN_CTX_SAVE it
 * ships MORE bytes rather than fewer, so every fixture must stay green under it; what it buys is
 * the ability to measure the fix in the field, on the shipped driver, without a rebuild and
 * without substituting MSL. The size of that record is the cost of a trace close to linearly
 * (notes, earlier: 64 -> 16 payload bytes is -27.9 / -31.1 % on the bench's ifb
 * cases), so this knob is expected to read like the old driver.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, by design: rt_max_ray_payload_size is archived with the rest
 * of CompilerMSL::Options, so a pipeline compiled under this knob can never be served to a run
 * without it.
 */
static bool mvkRTPipeTestPayloadFloor64() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_PAYLOAD_FLOOR64");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_HITATTR_32=1 restores the pre-fix hit-attribute capacity: the traversal
 * record's `hitAttributes` is a fixed 32 bytes — the advertised maxRayHitAttributeSize — whatever
 * the pipeline's stages declare.
 *
 * ⚠ ALSO AN A/B ARM AND A CORRECT PROGRAM. 32 is the maximum any pipeline may ask for, so it can
 * only over-provision. Measured worth: 32 -> 16 attribute bytes is -11.9 / -10.5 % on the bench's
 * ifb cases, which is why the legacy comment claiming 32 bytes "sits below the AGX
 * traversal-payload cost plateau regardless" is refuted rather than merely superseded.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, same mechanism: rt_max_hit_attribute_size is archived.
 */
static bool mvkRTPipeTestHitAttr32() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_HITATTR_32");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 *  the app-payload capacity of the ray_data traversal record, from what the
 * pipeline DECLARES rather than from a fixed floor.
 *
 * ⚠ ZERO IS "UNKNOWN", NOT "NONE", AND THAT IS THE WHOLE SAFETY ARGUMENT. `declaredBytes` is
 * non-zero only when a library interface supplied the size or the SPIR-V payload scan RAN AND
 * MEASURED one. It is zero when MVK_RTPIPE_TEST_NO_PAYLOAD_SCAN switched the scan off (see
 * ray-tracing validation), when no stage declares a payload at all, and when the scan THREW — getRayTracingPayload-
 * ByteSize() answers 0 on any exception, so those three are indistinguishable here and must all
 * take the same conservative branch. An unknown size must NEVER shrink the field: a trace writes
 * payloadSize bytes into it, so a capacity below the real payload would corrupt it silently. 64
 * is what this driver has always reserved and can only over-provision.
 *
 * The converter rounds the result up to a 16-byte granule of its own (rt_trav_payload_bytes),
 * because traversal-time stages bind typed ray_data references over the field.
 */
static uint32_t mvkRTTravPayloadCapacity(uint32_t declaredBytes) {
	uint64_t floorBytes = (declaredBytes != 0 && !mvkRTPipeTestPayloadFloor64()) ? 16 : 64;
	return (uint32_t)std::max<uint64_t>(mvkAlignByteCount(declaredBytes, 4), floorBytes);
}

/**
 *  the committed-hit-attribute capacity of the same record, on the same rule and
 * with the same meaning for zero.
 *
 * 32 is the advertised maxRayHitAttributeSize and therefore both the cap and the unknown answer.
 * The 8-byte minimum is the triangle barycentric pair, which the committed-procedural path copies
 * back whatever the pipeline declares.
 *
 * ⚠ THE TWO HALVES ARE INDEPENDENT. A triangle-only pipeline whose any-hit never reads
 * barycentrics declares a payload and no hit attribute at all: its payload size is MEASURED and
 * its attribute size is unknown, and it must get the small field for the one and the full 32
 * bytes for the other. Deriving both from one "the scan ran" flag would have given it a
 * truncated attribute field.
 */
static uint32_t mvkRTTravHitAttrCapacity(uint32_t declaredBytes) {
	if ( declaredBytes == 0 || mvkRTPipeTestHitAttr32() ) { return 32; }
	uint32_t alignedBytes = (uint32_t)mvkAlignByteCount(declaredBytes, 8);
	return std::min<uint32_t>(std::max<uint32_t>(alignedBytes, 8), 32);
}

/**
 * MVK_RTPIPE_TEST_SHARED_ARCHIVE=1 routes the linked RT scheduler PSO through the cache's GENERAL
 * Metal binary archive (applyMTLBinaryArchive) instead of its own RT archive
 * (applyMTLBinaryArchiveRT). No type-3
 * MVKPipelineCacheEntryTypeMTLBinaryArchiveRT entry then reaches either serialized blob, because
 * _mtlBinaryArchiveRT never accepts an add and writeData(ostream&, bool) skips an archive with no
 * content.
 *
 * ⚠ THIS IS THE HALF the FIXTURE COULD NOT SUPPLY, and the distinction is the whole point.
 * cache_mix's `--no-rt --keep-rt-assert` selftest reds by SKIPPING THE RT PIPELINE — it proves the
 * assertion is not inert, but a driver that silently lost the split archive while still creating
 * the pipeline is a different tree and that arm cannot tell them apart. This knob makes the pre-fix
 * driver, not a fixture that declined to ask.
 *
 * ⚠ IT MUST NOT BE READ AS "the general archive is a fallback". Sharing one archive is exactly the
 * all-or-nothing serialize the split was introduced to escape (a single failed add poisons the
 * whole blob's GPU binaries); the isolation knob below is the other side of that same claim.
 */
static bool mvkRTPipeTestSharedArchive() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_SHARED_ARCHIVE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

#if MVK_ENABLE_TEST_KNOBS
/**
 *  fault-injection check: MVK_RTPIPE_TEST_SW_TAIL_ONE_LINE=1 anchors the software-traversal tail substitution
 * on the PRE-FIX one-line text `    ulong atomic64LockTable;\n};`, which ends both the context and
 * the params struct. Alone it must be REFUSED (the count is 2); with the knob below it reproduces
 * the defect — the params struct grows the two fields. Gate-only, never on in a shipping run.
 */
static bool mvkRTPipeTestSWTailOneLine() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_SW_TAIL_ONE_LINE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

/**
 *  fault-injection check: MVK_RTPIPE_TEST_SW_SUBST_UNCOUNTED=1 skips the exactly-once check and keeps only the
 * pre-fix one — "the substitution applied at all" (an anchor count of zero refuses). On the fixed
 * two-line anchor it changes nothing; paired with SW_TAIL_ONE_LINE it lets the double match through.
 */
static bool mvkRTPipeTestSWSubstUncounted() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_SW_SUBST_UNCOUNTED");
		return mvkTestKnobOn(s);
	}();
	return on;
}
#endif

// Fault-injection hook: leave RT linked-PSO maxTotalThreadsPerThreadgroup
// at 0 (Metal 1024-thread default) instead of capping at 128 on Apple GPUs.
static bool mvkRTPipeTestNoTgCap() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_NO_TG_CAP"));
#else
	return false;
#endif
}

// Fault-injection hook: disable SPIR-V trace/callable/traversal
// reachability pruning for maxCallStackDepth, restoring the conservative API-depth formula.
static bool mvkRTPipeTestConservativeStack() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_CONSERVATIVE_STACK"));
#else
	return false;
#endif
}

// Diagnostic toggle: disable monolithic acyclic RT compute kernel assembly, restoring linked VFT PSO.
static bool mvkRTPipeTestNoMonolithic() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_NO_MONOLITHIC"));
#else
	return false;
#endif
}

// Diagnostic toggle: disable Tier-2 single-PSO hot-RayGen hybrid specialization, keeping Tier-3 VFT.
static bool mvkRTPipeTestNoHybrid() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_NO_HYBRID"));
#else
	return false;
#endif
}

// Diagnostic toggle: disable Tier-1 per-CHIT static noinline outlining, restoring single giant noinline switch.
static bool mvkRTPipeTestNoChitOutline() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_RTPIPE_TEST_NO_CHIT_OUTLINE"));
#else
	return false;
#endif
}

// (Apple9 K=1..4 sweep on multi-RayGen RT shaders):
// K=1 keeps <256 GPRs (252) and 896B stack (0.411 ms div26, -44.5% vs VFT 0.740 ms),
// whereas K>=2 saturates 256 GPRs and +84% stack (1,648B+, >=0.436 ms).
static constexpr uint32_t kMVKMaxInlinedHotRaygens = 1u;

/** Non-overlapping, left-to-right occurrences of `needle` — the matches a replace-all rewrites. */
static NSUInteger mvkCountOccurrences(NSString* haystack, NSString* needle) {
	NSUInteger n = 0;
	NSRange range = NSMakeRange(0, haystack.length);
	while (range.length >= needle.length) {
		NSRange found = [haystack rangeOfString: needle options: NSLiteralSearch range: range];
		if (found.location == NSNotFound) { break; }
		n++;
		NSUInteger next = found.location + found.length;
		range = NSMakeRange(next, haystack.length - next);
	}
	return n;
}

/** The software-traversal replacement for a tail anchor: the fields inserted before its `};`. */
static NSString* mvkRTSchedulerSWTail(NSString* anchor) {
	if ([anchor hasSuffix: @"};"]) {
		return [[anchor substringToIndex: anchor.length - 2] stringByAppendingFormat: @"%@};", _MVKRTSchedulerCtxTailSW];
	}
	return [anchor stringByAppendingString: _MVKRTSchedulerCtxTailSW];
}

// The scheduler source above is byte-identical for every pipeline (per-pipeline variation
// enters only through MTLLinkedFunctions and maxCallStackDepth on the PSO descriptor), so
// the MSL front-end compile is shared per device; without this, every
// vkCreateRayTracingPipelinesKHR — including pipeline-cache and binary-archive hits —
// would pay a full compile of the same source. getMTLCompileOptions() captures
// fastMathEnabled at first use, which is harmless here: the scheduler contains no
// FP-sensitive math (address arithmetic and a uint3 compare).
id<MTLFunction> MVKDevice::getRTSchedulerMTLFunction(NSError** pError, bool software, bool raygenTelemetry) {
	// Nothing that can block runs between this lock and its unlock. reportError()
	// ends in fprintf(stderr) (MVKBaseObject.mm:87) AND broadcasts to app-supplied debug
	// callbacks, which are arbitrary code; _rtSchedulerLock is a non-reentrant os_unfair_lock
	// with no timeout, so holding it across either parks every concurrent
	// vkCreateRayTracingPipelinesKHR. The decision is captured here and reported after the unlock.
	if (software) { raygenTelemetry = false; }
#if MVK_ENABLE_TEST_KNOBS
	bool clampKnobInert = false;
#endif
	bool swSubstInert = false;
	bool telSubstInert = false;
	NSUInteger swTailCount = 0, swInitCount = 0;
	NSUInteger telSigCount = 0, telCallCount = 0;
#if MVK_ENABLE_TEST_KNOBS
	// Read before the lock: each is a function-local static whose first call runs getenv under its
	// own initialisation guard, and nothing that can wait belongs under _rtSchedulerLock.
	const bool swTailOneLine = mvkRTPipeTestSWTailOneLine();
	const bool swSubstUncounted = mvkRTPipeTestSWSubstUncounted();
#endif
	const char* dumpDir = mvkShaderDumpDir();	// getenv, NOT getMVKConfig() — see MVKShaderModule.mm
	// the source each variant was resolved from, dumped once per process per variant. The
	// flags are process-wide (not per device) and exchanged under the lock; the file is written
	// after the unlock, from a copy taken under it.
	static std::atomic<bool> dumpedHW{false}, dumpedSW{false}, dumpedHWTel{false};
	NSString* dumpSrc = nil;
	double compileMs = -1.0;
	os_unfair_lock_lock(&_rtSchedulerLock);
	NSString* schedSrc = _MVKRTSchedulerShaderSource;
	//  : the software-traversal variant adds two context fields. Done as substitutions on
	// the one source of record rather than a second copy of the kernel, so the two layouts cannot
	// drift apart in everything they SHARE.
	if (software) {
#if MVK_ENABLE_TEST_KNOBS
		NSString* tailAnchor = swTailOneLine ? _MVKRTSchedulerCtxTailOneLine : _MVKRTSchedulerCtxTail;
#else
		NSString* tailAnchor = _MVKRTSchedulerCtxTail;
#endif
		swTailCount = mvkCountOccurrences(schedSrc, tailAnchor);
		swInitCount = mvkCountOccurrences(schedSrc, _MVKRTSchedulerInit);
		// ⚠ An inert substitution here is NOT cosmetic: the scheduler would declare the hardware
		// context while the converted stages index the software one, and the traversal loop would
		// write rtHitAttrs PAST the end of the scheduler's struct. A DOUBLE one is not cosmetic
		// either : it grows whatever else ends in the anchor text — the params struct, once —
		// past the buffer bound to it. So each anchor must match EXACTLY once; refuse otherwise.
#if MVK_ENABLE_TEST_KNOBS
		swSubstInert = swSubstUncounted ? (swTailCount == 0 || swInitCount == 0)
										: (swTailCount != 1 || swInitCount != 1);
#else
		swSubstInert = (swTailCount != 1 || swInitCount != 1);
#endif
		if ( !swSubstInert ) {
			NSString* withTail = [schedSrc stringByReplacingOccurrencesOfString: tailAnchor
																	 withString: mvkRTSchedulerSWTail(tailAnchor)
																		options: NSLiteralSearch
																		  range: NSMakeRange(0, schedSrc.length)];
			schedSrc = [withTail stringByReplacingOccurrencesOfString: _MVKRTSchedulerInit
														   withString: _MVKRTSchedulerInitSW
															  options: NSLiteralSearch
																range: NSMakeRange(0, withTail.length)];
		}
	}
	if (raygenTelemetry) {
		NSString* telSigAnchor = @"visible_function_table<spvStageFn> stages [[buffer(1)]])";
		NSString* telCallAnchor = @"    if (raygen->fnIndex[0] != 4294967295u)";
		telSigCount = mvkCountOccurrences(schedSrc, telSigAnchor);
		telCallCount = mvkCountOccurrences(schedSrc, telCallAnchor);
		telSubstInert = (telSigCount != 1 || telCallCount != 1);
		if ( !telSubstInert ) {
			NSString* withSig = [schedSrc stringByReplacingOccurrencesOfString: telSigAnchor
																	withString: @"visible_function_table<spvStageFn> stages [[buffer(1)]],\n"
																				"                           device atomic_uint* spvRaygenTelemetry [[buffer(2)]])"
																	   options: NSLiteralSearch
																		 range: NSMakeRange(0, schedSrc.length)];
			schedSrc = [withSig stringByReplacingOccurrencesOfString: telCallAnchor
														  withString: @"    ulong spvTotalThreads = static_cast<ulong>(launchSize.x) * static_cast<ulong>(launchSize.y) * static_cast<ulong>(launchSize.z);\n"
																	  "    uint spvRgIdx = raygen->fnIndex[0];\n"
																	  "    if (all(tid == uint3(0u)) && spvTotalThreads >= 4096ul && spvRgIdx < 64u) {\n"
																	  "        uint spvWIdx = spvRgIdx >> 5;\n"
																	  "        uint spvBit = 1u << (spvRgIdx & 31u);\n"
																	  "        if ((atomic_load_explicit(&spvRaygenTelemetry[spvWIdx], memory_order_relaxed) & spvBit) == 0u) {\n"
																	  "            atomic_fetch_or_explicit(&spvRaygenTelemetry[spvWIdx], spvBit, memory_order_relaxed);\n"
																	  "        }\n"
																	  "    }\n"
																	  "    if (raygen->fnIndex[0] != 4294967295u)"
															 options: NSLiteralSearch
															   range: NSMakeRange(0, withSig.length)];
		}
	}
#if MVK_ENABLE_TEST_KNOBS
	if (mvkRTPipeTestNoGridClamp()) {
		// ⚠ CHAINS ONTO schedSrc, NOT back onto _MVKRTSchedulerShaderSource. Re-reading the
		// original here discards the software-traversal substitution above it, and the
		// result is SILENT: the scheduler then declares the hardware context while the converted
		// stages index the software one, so the traversal loop writes rtHitAttrs past the end of
		// the scheduler's local struct. Nothing faults and no test fails — the bytes land in
		// unused stack — which is exactly why it has to be right by construction rather than by
		// observation. (Found by the end-of-session review; a CTS case run under both did pass.)
		NSString* preClamp = schedSrc;
		schedSrc = [preClamp stringByReplacingOccurrencesOfString: _MVKRTSchedulerGridClampStmt
													  withString: @""];
		// The knob is armed and found nothing to remove: the statement was reformatted or
		// moved. Report rather than compile the unmutated source, which would make the
		// diagnostic arm silently green.
		clampKnobInert = (schedSrc.length == preClamp.length);
	}
#endif
	// Independently cached layouts. The plain HARDWARE one is what the embedded metallib
	// holds; SOFTWARE and HARDWARE+TELEMETRY are compiled from source once per device.
	id<MTLFunction>& cachedFunc = software ? _rtSchedulerMTLFunctionSW
	                                       : (raygenTelemetry ? _rtSchedulerMTLFunctionTelemetry : _rtSchedulerMTLFunction);
	if ( !cachedFunc && !software && !raygenTelemetry && !mvkRTPipeTestNoGridClamp() ) {
		// Prefer the build-time metallib embedded in the dylib; it carries the
		// scheduler compiled from this same source.
		// ⚠ HARDWARE LAYOUT ONLY. The metallib is built from the base string, so handing it to a
		// software-traversal or telemetry pipeline would silently drop the variant edits.
		cachedFunc = _commandResourceFactory->newEmbeddedFunctionNamed("spvRTScheduler");	// retained
	}
	if ( !cachedFunc && !swSubstInert && !telSubstInert ) {
		uint64_t startTime = _isPerformanceTracking ? mvkGetTimestamp() : 0;
		NSError* err = nil;
		id<MTLLibrary> schedLib = [_physicalDevice->getMTLDevice() newLibraryWithSource: schedSrc
																				options: getMTLCompileOptions()
																				  error: &err];	// temp retain
		if (_isPerformanceTracking) {
			compileMs = mvkGetElapsedMilliseconds(startTime);
		}
		if (schedLib && !err) {
			cachedFunc = [schedLib newFunctionWithName: @"spvRTScheduler"];					// retained
		}
		[schedLib release];																	// temp release
		if (pError) { *pError = err; }
	}
	id<MTLFunction> schedFunc = cachedFunc;
	// a refused variant is never dumped (nothing was resolved from it), and does not use up
	// the variant's once-per-process dump.
	std::atomic<bool>& dumpedFlag = software ? dumpedSW : (raygenTelemetry ? dumpedHWTel : dumpedHW);
	if ( dumpDir && !swSubstInert && !telSubstInert && !dumpedFlag.exchange(true, std::memory_order_relaxed) ) {
		dumpSrc = [schedSrc copy];		// retained; released after the write below
	}
	os_unfair_lock_unlock(&_rtSchedulerLock);
	if (compileMs >= 0.0) {
		updateActivityPerformance(_performanceStats.shaderCompilation.mslCompile, compileMs);
	}
	// MVK_CONFIG_SHADER_DUMP_DIR: the scheduler source THIS variant was resolved from — the
	// substituted software-traversal source (rt-scheduler-sw.metal), or the base source the embedded
	// metallib is built from, or that was compiled from source under a mutation knob
	// (rt-scheduler-hw.metal), or the telemetry variant (rt-scheduler-hw-tel.metal).
	if (dumpSrc) {
		mkdir(dumpDir, 0755);
		char path[PATH_MAX];
		const char* variantTag = software ? "sw" : (raygenTelemetry ? "hw-tel" : "hw");
		snprintf(path, sizeof(path), "%s/rt-scheduler-%s.metal", dumpDir, variantTag);
		if (FILE* file = fopen(path, "wb")) {
			const char* utf8 = dumpSrc.UTF8String;
			fwrite(utf8, 1, strlen(utf8), file);
			fclose(file);
		}
		[dumpSrc release];
	}
	if (swSubstInert) {
		reportError(VK_ERROR_INITIALIZATION_FAILED,
					"The software-traversal scheduler substitution must match each anchor exactly "
					"once: the context-tail anchor occurs %lu time(s) and the init anchor %lu "
					"time(s) in the scheduler source, so the kernel text and "
					"_MVKRTSchedulerCtxTail/_MVKRTSchedulerInit have drifted apart. Refusing rather "
					"than compiling a scheduler whose context or params layout disagrees with the "
					"converted stages or the params buffer (ABI 3b).",
					(unsigned long)swTailCount, (unsigned long)swInitCount);
		return nil;
	}
	if (telSubstInert) {
		reportError(VK_ERROR_INITIALIZATION_FAILED,
					"The RT RayGen telemetry scheduler substitution must match each anchor exactly "
					"once (got sig=%lu, call=%lu); refusing to compile a mismatched scheduler.",
					(unsigned long)telSigCount, (unsigned long)telCallCount);
		return nil;
	}
#if MVK_ENABLE_TEST_KNOBS
	if (clampKnobInert) {
		reportError(VK_ERROR_INITIALIZATION_FAILED,
					"MVK_RTPIPE_TEST_NO_GRID_CLAMP is armed but the grid-clamp statement was not "
					"found in the scheduler source; the knob is INERT. Re-sync "
					"_MVKRTSchedulerGridClampStmt with the kernel text.");
	}
#endif
	return schedFunc;
}

struct MVKRayTracingSamplerLoweringState {
	struct RetainedJob {
		uint32_t stageIdx = 0;
		spv::ExecutionModel execModel = spv::ExecutionModelRayGenerationKHR;
		std::string entryPointName;
		std::string mslName;
		std::string embeddedAHName;
		bool hasSpecInfo = false;
		std::vector<VkSpecializationMapEntry> specEntries;
		std::vector<char> specData;
		uint8_t immutableMask = 0;
		uint8_t mutableMask = 0;
		std::array<uint64_t, kMVKMaxDescriptorSetCount> mutableLodBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> mutableReductionMask = {};
		bool primaryNeedsSamplerRecordsBuffer = false;
		bool isVisibleMonoJob = false;
		bool isHybridInlinedJob = false;
		MVKShaderModule* retainedModule = nullptr;
		id<MTLFunction> primaryMTLFunction = nil;
	};
	struct EmbeddedPairIdx {
		uint32_t ahJobIdx = 0;
		uint32_t isectJobIdx = 0;
	};
	struct TwinSlot {
		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledReductionMask = {};
		uint8_t loweringMask = 0;
		std::atomic<bool> needed{false};
		std::atomic<uint8_t> compileState{0};
		std::mutex waitLock;
		std::condition_variable waitCV;

		id<MTLComputePipelineState> loweredPipelineState = nil;
		id<MTLVisibleFunctionTable> loweredVisibleFunctionTable = nil;
		bool loweredNeedsSamplerRecordsBuffer = false;
		MVKSmallVector<MVKRTFnHandlePair, 8> handlePairs;

		void detachPSOs(MVKSmallVector<id, 16>& outMetalObjs) {
			if (loweredVisibleFunctionTable) { outMetalObjs.push_back(loweredVisibleFunctionTable); }
			loweredVisibleFunctionTable = nil;
			if (loweredPipelineState) { outMetalObjs.push_back(loweredPipelineState); }
			loweredPipelineState = nil;
		}

		void releasePSOs(id<MTLDevice> mtlDev = nil) {
			MVKSmallVector<id, 16> metalObjs;
			detachPSOs(metalObjs);
			if (metalObjs.empty()) { return; }
			if (mtlDev) {
				@synchronized (mtlDev) {
					for (id obj : metalObjs) {
						[obj release];
					}
				}
			} else {
				for (id obj : metalObjs) {
					[obj release];
				}
			}
		}
	};

	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableReductionMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> dslSamplerHashes = {};
	uint64_t pipelineLoweringKey = 0;
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache;
	std::vector<RetainedJob> jobs;
	MVKSmallVector<uint32_t, 8> stageJobIdx;
	MVKSmallVector<VkShaderStageFlagBits, 8> stageBits;
	MVKSmallVector<uint32_t, 8> stageCanonical;
	MVKSmallVector<uint32_t, 8> stageTableIndex;
	MVKSmallVector<uint64_t, 8> plainStageIsectFnIDs;
	MVKSmallVector<EmbeddedPairIdx, 2> embeddedPairs;
	MVKSmallVector<uint64_t, 2> plainPairIsectFnIDs;

	uint32_t visibleFnCnt = 0;
	uint32_t maxCallStackDepth = 1;
	uint32_t maxTotalThreadsPerThreadgroup = 0;
	uint32_t maxRayPayloadSize = 0;
	uint32_t maxRayHitAttrSize = 0;
	uint32_t plainTraceFlagsMask = 0;
	bool hasIntersectionFnStage = false;
	bool hasIsectStage = false;
	bool robustBufferAccess = false;
	bool isMonolithic = false;
	bool isHybrid = false;
	bool inlineMiss = false;
	bool needsRaygenTelemetry = false;
	uint64_t hotRaygenMask = 0;
	bool outlineChitDispatch = false;
	bool outlineCallableDispatch = false;
	bool wantPerCallableOutline = false;
	bool anyStageReachesCallable = false;
	bool rtHasClosestHitStage = true;
	bool rtNeedsWorldSpaceData = true;

	std::mutex retainReleaseLock;
	id<MTLDevice> mtlDevice = nil;
	uint8_t pendingModuleSlotsMask = 0;
	TwinSlot slots[4]; // [0] = TwinC13, [1] = TwinC13Wide, [2] = TwinRed, [3] = TwinRedWide

	void releaseCompileInputs() {
		std::vector<RetainedJob> jobsToRelease;
		{
			std::lock_guard<std::mutex> guard(retainReleaseLock);
			jobsToRelease = std::move(jobs);
			jobs.clear();
			pendingModuleSlotsMask = 0;
		}
		MVKSmallVector<id, 8> mtlFns;
		for (auto& rj : jobsToRelease) {
			if (rj.retainedModule) {
				rj.retainedModule->releaseFromLazySamplerLowering();
				rj.retainedModule = nullptr;
			}
			if (rj.primaryMTLFunction) {
				mtlFns.push_back(rj.primaryMTLFunction);
				rj.primaryMTLFunction = nil;
			}
		}
		if (!mtlFns.empty()) {
			if (mtlDevice) {
				@synchronized (mtlDevice) {
					for (id fn : mtlFns) { [fn release]; }
				}
			} else {
				for (id fn : mtlFns) { [fn release]; }
			}
		}
	}

	~MVKRayTracingSamplerLoweringState() {
		releaseCompileInputs();
		slots[0].releasePSOs(mtlDevice);
		slots[1].releasePSOs(mtlDevice);
		slots[2].releasePSOs(mtlDevice);
		slots[3].releasePSOs(mtlDevice);
		[mtlDevice release];
		mtlDevice = nil;
	}
};

static spv::ExecutionModel spvExecModelForRTStage(VkShaderStageFlagBits stage) {
	switch (stage) {
		case VK_SHADER_STAGE_RAYGEN_BIT_KHR:       return spv::ExecutionModelRayGenerationKHR;
		case VK_SHADER_STAGE_MISS_BIT_KHR:         return spv::ExecutionModelMissKHR;
		case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:  return spv::ExecutionModelClosestHitKHR;
		case VK_SHADER_STAGE_CALLABLE_BIT_KHR:     return spv::ExecutionModelCallableKHR;
		case VK_SHADER_STAGE_ANY_HIT_BIT_KHR:      return spv::ExecutionModelAnyHitKHR;
		case VK_SHADER_STAGE_INTERSECTION_BIT_KHR: return spv::ExecutionModelIntersectionKHR;
		default:                                   return spv::ExecutionModelMax;
	}
}

// Counts statically reachable OpTraceRayKHR call sites from `epName` that do NOT pass a
// non-specialization constant RayFlagsSkipClosestHitShaderKHR (0x8u) bit. Mirrors
// MVKRTStageReachScanner call-multiplicity semantics in a single O(words) scan without re-parsing
// SPIRV-Cross IR; falls back conservatively to `fallbackTotal` on malformed or unmatched modules.
static uint32_t mvkCountNonSkipChitTraceRayCalls(const std::vector<uint32_t>& spv,
												 const char* epName,
												 spv::ExecutionModel model,
												 uint32_t fallbackTotal) {
	if (fallbackTotal == 0u) { return 0u; }
	if (spv.size() < 5u || spv[0] != 0x07230203u || !epName) { return fallbackTotal; }

	std::unordered_set<uint32_t> int32Types;
	std::unordered_map<uint32_t, uint32_t> constU32;
	std::unordered_map<uint32_t, uint32_t> fnNonSkipTraces;
	std::unordered_map<uint32_t, MVKSmallVector<uint32_t, 4>> fnCallees;
	uint32_t epFuncID = 0u;
	uint32_t curFnID = 0u;

	for (size_t i = 5u; i < spv.size(); ) {
		uint32_t wordCount = spv[i] >> 16;
		uint16_t opcode = static_cast<uint16_t>(spv[i] & 0xFFFFu);
		if (wordCount == 0u || wordCount > spv.size() - i) { return fallbackTotal; }

		switch (static_cast<spv::Op>(opcode)) {
			case spv::OpEntryPoint:
				if (wordCount >= 4u && static_cast<spv::ExecutionModel>(spv[i + 1u]) == model) {
					const char* nameBytes = reinterpret_cast<const char*>(&spv[i + 3u]);
					size_t maxNameBytes = static_cast<size_t>(wordCount - 3u) * sizeof(uint32_t);
					if (memchr(nameBytes, '\0', maxNameBytes) != nullptr && strcmp(nameBytes, epName) == 0) {
						epFuncID = spv[i + 2u];
					}
				}
				break;
			case spv::OpTypeInt:
				if (wordCount >= 4u && spv[i + 2u] == 32u) {
					int32Types.insert(spv[i + 1u]);
				}
				break;
			case spv::OpConstant:
				if (wordCount >= 4u && int32Types.count(spv[i + 1u])) {
					constU32[spv[i + 2u]] = spv[i + 3u];
				}
				break;
			case spv::OpFunction:
				if (wordCount >= 5u) { curFnID = spv[i + 2u]; }
				break;
			case spv::OpFunctionEnd:
				curFnID = 0u;
				break;
			case spv::OpFunctionCall:
				if (curFnID != 0u && wordCount >= 4u) {
					fnCallees[curFnID].push_back(spv[i + 3u]);
				}
				break;
			case spv::OpTraceRayKHR:
				if (curFnID != 0u && wordCount >= 12u) {
					uint32_t flagsID = spv[i + 2u];
					auto it = constU32.find(flagsID);
					bool constSkipChit = (it != constU32.end()) && ((it->second & 0x8u) != 0u);
					if (!constSkipChit) {
						uint32_t& cnt = fnNonSkipTraces[curFnID];
						if (cnt < UINT32_MAX) { cnt++; }
					}
				}
				break;
			default:
				break;
		}
		i += wordCount;
	}
	if (epFuncID == 0u) { return fallbackTotal; }

	std::unordered_map<uint32_t, uint32_t> memo;
	std::unordered_set<uint32_t> active;
	std::function<uint32_t(uint32_t)> dfs = [&](uint32_t fnID) -> uint32_t {
		if (active.count(fnID)) { return 0u; }
		auto mit = memo.find(fnID);
		if (mit != memo.end()) { return mit->second; }
		active.insert(fnID);
		uint32_t total = 0u;
		auto tit = fnNonSkipTraces.find(fnID);
		if (tit != fnNonSkipTraces.end()) { total = tit->second; }
		auto cit = fnCallees.find(fnID);
		if (cit != fnCallees.end()) {
			for (uint32_t callee : cit->second) {
				uint32_t sub = dfs(callee);
				total = (total > UINT32_MAX - sub) ? UINT32_MAX : (total + sub);
			}
		}
		active.erase(fnID);
		memo[fnID] = total;
		return total;
	};
	return dfs(epFuncID);
}

// With Metal3 argument buffers, the [[id(n)]] layout within each descriptor set's
// argument buffer is identical for every stage (indices derive from the set layout,
// not the stage), so the compute-stage bindings describe the ray tracing stages too.
// SPIRV-Cross matches bindings by execution model, so add retagged copies for the
// RT stage being converted.
static void addRTStageResourceBindings(SPIRVToMSLConversionConfiguration& shaderConfig, spv::ExecutionModel stage) {
	if (mvkPipelineTestNoStageConfigScope()) {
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

MVKRayTracingPipeline::MVKRayTracingPipeline(MVKDevice* device,
											 MVKPipelineCache* pipelineCache,
											 MVKPipeline* parent,
											 const VkRayTracingPipelineCreateInfoKHR* pCreateInfo) :
	MVKPipeline(device, pipelineCache, (MVKPipelineLayout*)pCreateInfo->layout, getPipelineCreateFlags(pCreateInfo), parent) {

	const VkPipelineCreationFeedbackCreateInfo* pInitFBInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
			pInitFBInfo = (const VkPipelineCreationFeedbackCreateInfo*)next;
			break;
		}
	}
	uint64_t rtInitStart = 0;
	if (pInitFBInfo) {
		if (pInitFBInfo->pPipelineCreationFeedback) {
			pInitFBInfo->pPipelineCreationFeedback->flags = 0;
			pInitFBInfo->pPipelineCreationFeedback->duration = 0;
		}
		if (pInitFBInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t i = 0; i < pInitFBInfo->pipelineStageCreationFeedbackCount; i++) {
				pInitFBInfo->pPipelineStageCreationFeedbacks[i].flags = 0;
				pInitFBInfo->pPipelineStageCreationFeedbacks[i].duration = 0;
			}
		}
		rtInitStart = mvkGetTimestamp();
	}

	bool isLibrary = mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_LIBRARY_BIT_KHR);
	bool linksLibraries = pCreateInfo->pLibraryInfo && pCreateInfo->pLibraryInfo->libraryCount > 0;
	if ((isLibrary || linksLibraries) && !getEnabledExtensions().vk_KHR_pipeline_library.enabled) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "vkCreateRayTracingPipelinesKHR(): Pipeline libraries require VK_KHR_pipeline_library to be enabled."));
		return;
	}

	// Flatten the pipeline's own stages and groups plus each included library's retained
	// (already-flattened) content into one merged create info. Group and stage indices
	// are assigned own-content-first, then per library in pLibraries order (the spec's
	// index-assignment order); each library group's stage indices are rebased onto the
	// merged stage array. A library pipeline compiles nothing — it retains the flattened
	// copy for a linking pipeline to consume — so linking runs the normal single-shot
	// path over the merged create info and everything downstream (group handles, stack
	// sizes, SBT layout) sees an ordinary monolithic pipeline.
	VkRayTracingPipelineCreateInfoKHR mergedCI;
	MVKSmallVector<VkPipelineShaderStageCreateInfo, 8> mergedStages;
	MVKSmallVector<VkRayTracingShaderGroupCreateInfoKHR, 8> mergedGroups;
	const VkRayTracingPipelineCreateInfoKHR* pCI = pCreateInfo;
	if (linksLibraries) {
		for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) { mergedStages.push_back(pCreateInfo->pStages[i]); }
		for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) { mergedGroups.push_back(pCreateInfo->pGroups[i]); }
		for (uint32_t libIdx = 0; libIdx < pCreateInfo->pLibraryInfo->libraryCount; libIdx++) {
			auto* mvkLib = (MVKRayTracingPipeline*)pCreateInfo->pLibraryInfo->pLibraries[libIdx];
			if ( !mvkLib || !mvkLib->isLibrary() ) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): pLibraries[%u] was not created with VK_PIPELINE_CREATE_LIBRARY_BIT_KHR.", libIdx));
				return;
			}
			uint32_t stageBase = (uint32_t)mergedStages.size();
			for (auto& rs : mvkLib->_libStages) { mergedStages.push_back(rs.stageCI); }
			for (auto group : mvkLib->_libGroups) {
				// A library's groups index ITS OWN stage array; the merged array concatenates
				// every library's stages after the linking pipeline's, so each library's indices
				// shift by the number of stages already merged. VK_SHADER_UNUSED_KHR is a
				// sentinel, not an index, and must survive untouched (see ray-tracing validation; the two knobs
				// break the two halves separately, because one cannot attribute both).
				auto rebase = [stageBase](uint32_t& stageIdx) {
					if (mvkRTPipeTestNoRebase()) { return; }
					if (stageIdx != VK_SHADER_UNUSED_KHR || mvkRTPipeTestRebaseUnused()) { stageIdx += stageBase; }
				};
				rebase(group.generalShader);
				rebase(group.closestHitShader);
				rebase(group.anyHitShader);
				rebase(group.intersectionShader);
				mergedGroups.push_back(group);
			}
		}
		mergedCI = *pCreateInfo;
		mergedCI.stageCount = (uint32_t)mergedStages.size();
		mergedCI.pStages = mergedStages.data();
		mergedCI.groupCount = (uint32_t)mergedGroups.size();
		mergedCI.pGroups = mergedGroups.data();
		mergedCI.pLibraryInfo = nullptr;
		pCI = &mergedCI;
	}

	if (pCI->pLibraryInterface) {
		// ⚠ THE COMMENT THAT STOOD HERE WAS REFUTED BY MEASUREMENT.
		// It said maxPipelineRayHitAttributeSize "needs no per-pipeline handling" because 32
		// attribute bytes "sit below the AGX traversal-payload cost plateau regardless". There is
		// no plateau: the traversal record's size is the cost of a trace close to linearly, and
		// hitAttributes[32] -> [16] alone is worth -10.5 / -11.9 % on the bench's ifb cases
		// (notes, "the per-ray traversal record is the cost of the flavour the
		// title uses"). Both interface sizes are now honoured, and both are KNOWN when the app
		// supplies them — a library interface is the app's own declaration of the maximum.
		_maxPipelineRayPayloadSize = pCI->pLibraryInterface->maxPipelineRayPayloadSize;
		_maxPipelineRayHitAttributeSize = pCI->pLibraryInterface->maxPipelineRayHitAttributeSize;
	}

	if (isLibrary) {
		// Group handles are not queryable from a library (VK_EXT_pipeline_library_group_handles
		// is not advertised), so _groupHandles stays empty and handle queries fail cleanly.
		retainLibraryContent(pCI);
		if (!wasConfigurationSuccessful()) {
			_hasValidMTLPipelineStates = false;
			if (pInitFBInfo && pInitFBInfo->pPipelineCreationFeedback) {
				pInitFBInfo->pPipelineCreationFeedback->duration = mvkGetElapsedNanoseconds(rtInitStart);
			}
			return;
		}
		_isLibrary = true;
		if (pInitFBInfo && pInitFBInfo->pPipelineCreationFeedback) {
			mvkEnableFlags(pInitFBInfo->pPipelineCreationFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
			pInitFBInfo->pPipelineCreationFeedback->duration = mvkGetElapsedNanoseconds(rtInitStart);
		}
		return;
	}

	// Assign each stage its slot in the function table it will occupy at dispatch:
	// raygen/miss/closest-hit/callable stages become [[visible]] functions; any-hit and
	// intersection stages become intersection functions. Slots are assigned in stage
	// declaration order, per table.
	uint32_t stageCnt = pCI->stageCount;

	// SOFTWARE TRAVERSAL SELECTION, and it has to happen HERE — before the
	// slot assignment below — because it decides which table fnIndex[1]/fnIndex[2] index.
	//
	// Metal forbids every ray-traversal builtin reached from an intersection function, across
	// the whole static call graph (measured in tests). So a
	// pipeline whose any-hit or intersection stage reaches a ray query cannot express those
	// stages as intersection functions, and instead runs them as ordinary [[visible]] stage
	// functions called from an intersection_query loop.
	//
	// ⚠ THE PREDICATE IS DELIBERATELY NARROW. It is reachability from the entry point, asked
	// only of any-hit and intersection stages, and it is the SAME traversal SPIRV-Cross's own
	// refusal uses — so the set of pipelines that change behaviour is exactly the set that
	// cannot be created at all today, and nothing Metal can traverse in hardware is touched.
	// That is the standing constraint on : the hardware cases carry no regression.
	//
	// The SPIR-V is read straight from the stage (module handle, or an inline
	// VkShaderModuleCreateInfo on the pNext chain) rather than through
	// getOrCreateShaderModule, so this costs no module object and no ownership bookkeeping —
	// compileStages() below still does that acquisition once, as it always has.
	bool hasAnyHitStage = false;
	bool hasIsectStage = false;
	bool hasClosestHitStage = false;
	bool anyNeedsWorldSpaceData = false;
	bool reachesRayQueryInTraversalStage = false;
	struct MVKRTScanKey {
		VkShaderModule mod;
		VkShaderStageFlagBits stage;
		const char* name;
		mvk::MVKRTStageReachability reach;
		uint32_t nonSkipChitTraceCalls;
	};
	MVKSmallVector<MVKRTScanKey, 8> scannedStages;
	MVKSmallVector<uint32_t, 8> stageTraceCalls;
	stageTraceCalls.resize(stageCnt, 0);
	MVKSmallVector<uint32_t, 8> stageNonSkipChitTraceCalls;
	stageNonSkipChitTraceCalls.resize(stageCnt, 0);
	MVKSmallVector<uint32_t, 8> stageCallableCalls;
	stageCallableCalls.resize(stageCnt, 0);
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		const auto& ss = pCI->pStages[stageIdx];
		if (ss.stage == VK_SHADER_STAGE_ANY_HIT_BIT_KHR) { hasAnyHitStage = true; }
		else if (ss.stage == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { hasIsectStage = true; }
		else if (ss.stage == VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) { hasClosestHitStage = true; }
		spv::ExecutionModel execModel = spvExecModelForRTStage(ss.stage);
		if (execModel == spv::ExecutionModelMax) { continue; }

		const char* epName = ss.pName ? ss.pName : "main";
		if (ss.module != VK_NULL_HANDLE) {
			bool alreadyScanned = false;
			for (const auto& k : scannedStages) {
				if (k.mod == ss.module && k.stage == ss.stage && strcmp(k.name, epName) == 0) {
					stageTraceCalls[stageIdx] = k.reach.traceRayCallCount;
					stageNonSkipChitTraceCalls[stageIdx] = k.nonSkipChitTraceCalls;
					stageCallableCalls[stageIdx] = k.reach.callableCallCount;
					alreadyScanned = true;
					break;
				}
			}
			if (alreadyScanned) { continue; }
		}

		mvk::MVKRTStageReachability reach;
		uint32_t nonSkipChitCalls = 0u;
		MVKScopedModuleSPIRV spvHolder(ss.module != VK_NULL_HANDLE ? (MVKShaderModule*)ss.module : nullptr);
		if (ss.module != VK_NULL_HANDLE) {
			const auto& spv = spvHolder.get();
			if (spv.empty()) {
				reach = { true, true, true, true, UINT32_MAX, UINT32_MAX };
				nonSkipChitCalls = UINT32_MAX;
			} else {
				reach = mvk::getRayTracingStageReachability(spv, epName, execModel);
				if (ss.stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
					nonSkipChitCalls = mvkCountNonSkipChitTraceRayCalls(spv, epName, execModel, reach.traceRayCallCount);
				}
			}
			scannedStages.push_back({ss.module, ss.stage, epName, reach, nonSkipChitCalls});
		} else {
			const uint32_t* pCode = nullptr;
			size_t codeSize = 0;
			for (const auto* next = (VkBaseInStructure*)ss.pNext; next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
					const auto* smci = (VkShaderModuleCreateInfo*)next;
					pCode = smci->pCode;
					codeSize = smci->codeSize;
					break;
				}
			}
			if ( !pCode || codeSize < sizeof(uint32_t) ) {
				reach = { true, true, true, true, UINT32_MAX, UINT32_MAX };
				nonSkipChitCalls = UINT32_MAX;
			} else {
				std::vector<uint32_t> code(pCode, pCode + codeSize / sizeof(uint32_t));
				reach = mvk::getRayTracingStageReachability(code, epName, execModel);
				if (ss.stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
					nonSkipChitCalls = mvkCountNonSkipChitTraceRayCalls(code, epName, execModel, reach.traceRayCallCount);
				}
			}
		}

		stageTraceCalls[stageIdx] = reach.traceRayCallCount;
		stageNonSkipChitTraceCalls[stageIdx] = nonSkipChitCalls;
		stageCallableCalls[stageIdx] = reach.callableCallCount;
		if (reach.readsWorldSpaceBuiltins) { anyNeedsWorldSpaceData = true; }

		if ((ss.stage == VK_SHADER_STAGE_ANY_HIT_BIT_KHR ||
			 ss.stage == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) && reach.reachesRayQuery) {
			reachesRayQueryInTraversalStage = true;
		}
		if (ss.stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
			if (reach.reachesTraceRay) { _anyRaygenTrace = true; }
		} else {
			if (reach.reachesTraceRay) { _anyNonRaygenTrace = true; }
			if (ss.stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR) {
				if (reach.reachesTraceRay) { _anyCallableTrace = true; }
				if (reach.reachesCallable) { _anyCallableReachesCallable = true; }
			}
		}
		if (reach.reachesCallable) { _anyStageReachesCallable = true; }
	}
	_rtHasClosestHitStage = isLibrary ? true : hasClosestHitStage;
	_rtNeedsWorldSpaceData = isLibrary ? true : anyNeedsWorldSpaceData;
	const bool hasTraversalTimeStage = hasAnyHitStage || hasIsectStage;
	// diagnostic mode (gate-only, never on in a shipping run), applied once AFTER the scan
	// rather than inside it so the outcome does not depend on stage order. FORCE takes any
	// pipeline that HAS such a stage down the software path, so the whole RT CTS surface
	// adjudicates that lowering; NO forces the hardware path back, which makes SPIRV-Cross
	// refuse by name again for fault-injection checks. NO wins when both are
	// armed, so the fault-injection check can never be cancelled by a stale FORCE in the environment.
	// ⚠ FORCE is guarded on hasTraversalTimeStage: a pipeline with no any-hit and no
	// intersection stage has nothing to run from a traversal loop, and switching it would only
	// measure a shape that cannot occur.
	MVKRTSWTraversalReason swReason = MVKRTSWTraversalReason::None;
	if (reachesRayQueryInTraversalStage) {
		swReason = MVKRTSWTraversalReason::RayQueryInTraversalStage;
	} else if (hasTraversalTimeStage && mvkRTPipeTestForceSWTraversal()) {
		swReason = MVKRTSWTraversalReason::ForcedByTestKnob;
	}
	if (mvkRTPipeTestNoSWTraversal()) {
		swReason = MVKRTSWTraversalReason::None;
	}
	_rtSoftwareTraversal = (swReason != MVKRTSWTraversalReason::None);
	_usesIntersectionFunctionBuffer = hasTraversalTimeStage && !_rtSoftwareTraversal;
	// every hardware-traversable RT pipeline executes 100% hardware intersection function tables across Apple9/10/11:
	//   Case A (hasIsectStage && !hasAnyHitStage): zero-copy plain triangle Pass 1 + SBT+0 procedural Pass 2.
	//   Case B (hasIsectStage && hasAnyHitStage): planar 64B-aligned 8B-stride compact IFB on Apple10+
	//     (or zero-copy SBT+8/SBT+0 on < Apple10 when stride < 4096).
	_rtPlainTrianglePass = hasIsectStage && !hasAnyHitStage && !_rtSoftwareTraversal;
	_rtDualKindHardware = hasIsectStage && hasAnyHitStage && !_rtSoftwareTraversal;
#if MVK_ENABLE_TEST_KNOBS
	_rtTestApple10IFBMask64 = mvkRTPipeTestApple10IFBMask64();
#endif
	// Identical stages (same stage bit, module, entry point, and specialization
	// data) fold into ONE conversion, Metal function, and table slot. Apps and
	// the CTS legitimately list the same module once per hit group —
	// watertightness.closedFan2.1024 lists one any-hit 1024 times, and 1026
	// separate conversions + 1026 linked functions kill the Metal compiler
	// service (XPC_ERROR_CONNECTION_INTERRUPTED). Inline-module stages (null
	// module handle) are conservatively treated as unique.
	MVKSmallVector<uint32_t, 8> stageCanonical;
	stageCanonical.resize(stageCnt);
	auto specInfoEqual = [](const VkSpecializationInfo* a, const VkSpecializationInfo* b) {
		if ( !a || !b ) { return a == b; }
		if (a->mapEntryCount != b->mapEntryCount || a->dataSize != b->dataSize) { return false; }
		if (memcmp(a->pMapEntries, b->pMapEntries, a->mapEntryCount * sizeof(VkSpecializationMapEntry)) != 0) { return false; }
		return memcmp(a->pData, b->pData, a->dataSize) == 0;
	};
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		stageCanonical[stageIdx] = stageIdx;
		const auto& ss = pCI->pStages[stageIdx];
		if (ss.module == VK_NULL_HANDLE) { continue; }
		for (uint32_t prevIdx = 0; prevIdx < stageIdx; prevIdx++) {
			const auto& ps = pCI->pStages[prevIdx];
			if (ps.stage == ss.stage && ps.module == ss.module &&
				ps.pName && ss.pName && strcmp(ps.pName, ss.pName) == 0 &&
				specInfoEqual(ps.pSpecializationInfo, ss.pSpecializationInfo)) {
				stageCanonical[stageIdx] = prevIdx;
				break;
			}
		}
	}
	auto satAddU32 = [](uint32_t a, uint32_t b) -> uint32_t {
		return (a > UINT32_MAX - b) ? UINT32_MAX : (a + b);
	};
	_totalRaygenTraceCalls = 0;
	_nonSkipChitRaygenTraceCalls = 0;
	_totalCallableCalls = 0;
	_raygenCallableCalls = 0;
	_chitCallableCalls = 0;
	_missCallableCalls = 0;
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		if (stageCanonical[stageIdx] != stageIdx) { continue; }
		const VkShaderStageFlagBits st = pCI->pStages[stageIdx].stage;
		if (st == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
			_totalRaygenTraceCalls = satAddU32(_totalRaygenTraceCalls, stageTraceCalls[stageIdx]);
			_nonSkipChitRaygenTraceCalls = satAddU32(_nonSkipChitRaygenTraceCalls, stageNonSkipChitTraceCalls[stageIdx]);
		}
		const uint32_t cc = stageCallableCalls[stageIdx];
		_totalCallableCalls = satAddU32(_totalCallableCalls, cc);
		if (st == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
			_raygenCallableCalls = satAddU32(_raygenCallableCalls, cc);
		} else if (st == VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) {
			_chitCallableCalls = satAddU32(_chitCallableCalls, cc);
		} else if (st == VK_SHADER_STAGE_MISS_BIT_KHR) {
			_missCallableCalls = satAddU32(_missCallableCalls, cc);
		}
	}

	MVKSmallVector<uint32_t, 8> stageTableIndex;
	stageTableIndex.resize(stageCnt);
	uint32_t visibleFnCnt = 0;
	uint32_t intersectionFnCnt = 0;
	bool hasRaygen = false;
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		if (stageCanonical[stageIdx] != stageIdx) {
			stageTableIndex[stageIdx] = stageTableIndex[stageCanonical[stageIdx]];
			if (pCI->pStages[stageIdx].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) { hasRaygen = true; }
			continue;
		}
		switch (pCI->pStages[stageIdx].stage) {
			case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
				hasRaygen = true;
				[[fallthrough]];
			case VK_SHADER_STAGE_MISS_BIT_KHR:
			case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:
			case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
				stageTableIndex[stageIdx] = visibleFnCnt++;
				break;
			case VK_SHADER_STAGE_ANY_HIT_BIT_KHR:
			case VK_SHADER_STAGE_INTERSECTION_BIT_KHR:
				// software traversal: these are plain visible stage functions called
				// from the traversal loop, so they take VISIBLE slots. On the hardware
				// IFB path, intersectionFnCnt assigns informational fnIndex[1..2] slots
				// for getShaderGroupStackSize() / spvRecLive() (no Metal IFT is created;
				// traversal uses handles embedded directly in the hit SBT records).
				stageTableIndex[stageIdx] = _rtSoftwareTraversal ? visibleFnCnt++ : intersectionFnCnt++;
				break;
			default:
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Stage %u is not a ray tracing shader stage.", stageIdx));
				return;
		}
	}
	if ( !hasRaygen ) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "vkCreateRayTracingPipelinesKHR(): The pipeline must contain a raygen shader stage."));
		return;
	}

	auto tableIndexForStage = [&stageTableIndex, stageCnt](uint32_t stageIdx) {
		return (stageIdx == VK_SHADER_UNUSED_KHR || stageIdx >= stageCnt) ? kMVKRTShaderIndexUnused : stageTableIndex[stageIdx];
	};

	uint32_t groupCnt = pCI->groupCount;
	_groupHandles.reserve(groupCnt);
	for (uint32_t groupIdx = 0; groupIdx < groupCnt; groupIdx++) {
		const auto& group = pCI->pGroups[groupIdx];
		MVKRayTracingShaderGroupHandle handle = {};
		handle.kind = group.type;
		switch (group.type) {
			case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
				handle.fnIndex[0] = tableIndexForStage(group.generalShader);
				handle.fnIndex[1] = kMVKRTShaderIndexUnused;
				handle.fnIndex[2] = kMVKRTShaderIndexUnused;
				break;
			case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
			case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
				handle.fnIndex[0] = tableIndexForStage(group.closestHitShader);
				handle.fnIndex[1] = tableIndexForStage(group.anyHitShader);
				handle.fnIndex[2] = tableIndexForStage(group.intersectionShader);
				break;
			default:
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Shader group %u has an unrecognized type (%u).", groupIdx, group.type));
				return;
		}
		_groupHandles.push_back(handle);
	}

	if ( !compileStages(pCI, stageTableIndex, stageCanonical, stageTraceCalls, visibleFnCnt) ) {
		_hasValidMTLPipelineStates = false;
	} else {
		_device->noteRayTracingPipelineCreated(swReason, hasIsectStage && !_rtSoftwareTraversal);
	}
	_pipelineCache = nullptr;
	mvkDisableFlags(_flags, VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
}

// Deep-copies the (already-flattened) stages and groups of a library pipeline. The
// stage create-infos are rewritten to be self-contained: the module is materialized
// and retained (so vkDestroyShaderModule before link time is safe), the entry-point
// name and specialization data move into owned storage, and the pNext chain is
// dropped (an inline VkShaderModuleCreateInfo is consumed by the materialization;
// nothing else on an RT stage chain is consumed at link time).
void MVKRayTracingPipeline::retainLibraryContent(const VkRayTracingPipelineCreateInfoKHR* pCreateInfo) {
	_libStages.reserve(pCreateInfo->stageCount);
	for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
		const VkPipelineShaderStageCreateInfo& ss = pCreateInfo->pStages[i];
		_libStages.emplace_back();
		auto& rs = _libStages.back();
		rs.stageCI = ss;
		rs.stageCI.pNext = nullptr;
		rs.module = getOrCreateShaderModule(this, _device, &ss, rs.ownsModule);
		if (!wasConfigurationSuccessful()) { return; }
		if (!rs.module) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "Ray tracing pipeline library shader stage %u is missing a shader module.", i));
			return;
		}
		// The app may legally vkDestroyShaderModule between creating a library and linking it,
		// and getOrCreateShaderModule hands back the APP's module with ownsModule=false. Without
		// this retain the refcount reaches 0 at destroy time and the link reads freed heap
		// (see ray-tracing validation; the knob restores exactly that, and the arm needs libgmalloc because a
		// POD read of freed memory is otherwise silent).
		if (rs.module && !rs.ownsModule && !mvkRTPipeTestNoLibRetain()) {
			rs.module->retainForLibrary();
			rs.retainedForLib = true;
		}
		rs.stageCI.module = (VkShaderModule)rs.module;
		if (ss.pName) {
			rs.name = ss.pName;
			rs.stageCI.pName = rs.name.c_str();
		}
		// The specialization entries and data are the APP's storage, and nothing keeps it alive
		// or unchanged until link time. Copy both into the retained stage (see ray-tracing validation; the knob
		// leaves stageCI.pSpecializationInfo pointing at the app's buffer, which the pipeline-library test then
		// overwrites, so the failure is a wrong VALUE rather than a fault).
		if (ss.pSpecializationInfo && !mvkRTPipeTestNoSpecCopy()) {
			const VkSpecializationInfo& si = *ss.pSpecializationInfo;
			rs.specEntries.assign(si.pMapEntries, si.pMapEntries + si.mapEntryCount);
			rs.specData.assign((const char*)si.pData, (const char*)si.pData + si.dataSize);
			rs.specInfo.mapEntryCount = si.mapEntryCount;
			rs.specInfo.pMapEntries = rs.specEntries.data();
			rs.specInfo.dataSize = si.dataSize;
			rs.specInfo.pData = rs.specData.data();
			rs.stageCI.pSpecializationInfo = &rs.specInfo;
		}
	}
	if (pCreateInfo->groupCount) {
		_libGroups.assign(pCreateInfo->pGroups, pCreateInfo->pGroups + pCreateInfo->groupCount);
		for (auto& group : _libGroups) { group.pNext = nullptr; }
	}
}

static uint8_t mvkComputeEffectiveRTJobMask(uint8_t immutableMask,
											uint8_t requestedMask,
											const std::array<uint64_t, kMVKMaxDescriptorSetCount>& jobBiasMask,
											const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeBiasMask,
											const std::array<uint64_t, kMVKMaxDescriptorSetCount>& jobRedMask,
											const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeRedMask) {
	uint8_t effMask = requestedMask;
	if (!mvkSamplerTestCoupleReductionAndBias()) {
		if (activeBiasMask &&
		    (immutableMask & kMVKSamplerLowerLodBias) == 0 &&
		    (effMask & kMVKSamplerLowerLodBias) != 0) {
			bool stageTouchesActiveBias = false;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if ((jobBiasMask[s] & (*activeBiasMask)[s]) != 0) {
					stageTouchesActiveBias = true;
					break;
				}
			}
			if (!stageTouchesActiveBias) {
				effMask &= static_cast<uint8_t>(~kMVKSamplerLowerLodBias);
			}
		}
		if (activeRedMask &&
		    (immutableMask & kMVKSamplerLowerReduction) == 0 &&
		    (effMask & kMVKSamplerLowerReduction) != 0) {
			bool stageTouchesActiveRed = false;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if ((jobRedMask[s] & (*activeRedMask)[s]) != 0) {
					stageTouchesActiveRed = true;
					break;
				}
			}
			if (!stageTouchesActiveRed) {
				effMask &= static_cast<uint8_t>(~kMVKSamplerLowerReduction);
			}
		}
	}
	return effMask;
}

void MVKRayTracingPipeline::initRTStageConversionConfig(SPIRVToMSLConversionConfiguration& shaderConfig,
														const std::string& entryPointName,
														spv::ExecutionModel execModel,
														const std::string& mslName,
														const std::string& embeddedAHName,
														bool robustBufferAccess,
														bool hasIntersectionFnStage,
														bool hasIsectStage,
														uint32_t maxRayPayloadSize,
														uint32_t maxRayHitAttrSize,
														uint32_t plainTraceFlagsMask,
														uint8_t stageLoweringMask,
														const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet,
														const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet) {
	auto& mtlFeats = getMetalFeatures();
	auto& mvkCfg = getMVKConfig();

	shaderConfig.options.entryPointName = entryPointName;
	shaderConfig.options.entryPointStage = execModel;
	// All stage functions of the pipeline link into one Metal pipeline,
	// so each needs a unique MSL function name.
	shaderConfig.options.mslEntryPointNameOverride = mslName;
	shaderConfig.options.rtEmbeddedAnyHitName = embeddedAHName;
	shaderConfig.options.mslOptions.msl_version = mtlFeats.mslVersion;
	shaderConfig.options.mslOptions.texel_buffer_texture_width = mtlFeats.maxTextureDimension;
	shaderConfig.options.mslOptions.r32ui_linear_texture_alignment = (uint32_t)_device->getVkFormatTexelBufferAlignment(VK_FORMAT_R32_UINT, this);
	shaderConfig.options.mslOptions.swizzle_texture_samples = !mtlFeats.nativeTextureSwizzle;
	shaderConfig.options.mslOptions.texture_buffer_native = true;
	shaderConfig.options.mslOptions.texture_1D_as_2D = mvkCfg.texture1DAs2D;
	shaderConfig.options.mslOptions.argument_buffers = true;
	shaderConfig.options.mslOptions.force_active_argument_buffer_resources = false;
	shaderConfig.options.mslOptions.pad_argument_buffer_resources = true;
	shaderConfig.options.mslOptions.argument_buffers_tier = (SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::ArgumentBuffersTier)mtlFeats.argumentBuffersTier;
	shaderConfig.options.mslOptions.replace_recursive_inputs = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0);
	shaderConfig.options.mslOptions.supports_device_atomic64_min_max = getPhysicalDevice()->getMTLDeviceCapabilities().supportsApple9;
	// full 64-bit atomic emulation (lock table; see the graphics-side note).
	if (getDevice()->getAtomic64LockTableAddress() != 0) {
		shaderConfig.options.mslOptions.emulate_device_atomic64 = true;
		shaderConfig.options.mslOptions.supports_device_atomic64_min_max = false;
		shaderConfig.options.mslOptions.atomic64_lock_table_cells_log2 = mvkAtomic64LockCellsLog2();
		// Measurement mode (MVKDevice.h): drops the emitted lock, keeps every other part of
		// the lowering AND the whole driver-side lock-table plumbing, so the arms differ by one thing.
		shaderConfig.options.mslOptions.atomic64_lock_free_unsafe = getDevice()->isAtomic64LockFreeUnsafe();
	}
	shaderConfig.options.mslOptions.safe_subgroup_reduce = mvkGetSafeSubgroupReduce();
	shaderConfig.options.mslOptions.subgroup_op_barrier = mvkGetSubgroupOpBarrier();
	configureAppleSiliconMSLOptions(shaderConfig.options.mslOptions, /*isRayTracing=*/true);
	shaderConfig.options.mslOptions.emulate_sampler_reduction = false;
	shaderConfig.options.mslOptions.emulate_sampler_lod_bias = false;
	// Layout-free scalar fp64 demotion (see the graphics-side note).
	shaderConfig.options.mslOptions.demote_fp64_to_fp32 = true;
	shaderConfig.options.mslOptions.robust_buffer_access = robustBufferAccess;
	bool useDevRobustZero = robustBufferAccess && !mvkRobustTestNoDeviceZero() && getDevice()->getRobustZeroMTLBuffer() != nil;
	shaderConfig.options.mslOptions.enable_device_robust_zero = useDevRobustZero;
	shaderConfig.options.mslOptions.robust_zero_buffer_index = 0;
	shaderConfig.options.mslOptions.rt_intersection_function_buffer = hasIntersectionFnStage;
	// a ZEROED SBT record is a null shader and must dispatch nothing. Always on in a
	// shipping run; this knob is strictly for fault-injection testing.
	shaderConfig.options.mslOptions.rt_null_record_guard = !mvkRTPipeTestNoNullRecordGuard();
	//  : the trace helper's caller-ray-state block is emitted
	// in every stage EXCEPT ray generation, which has no caller ray state to protect and paid
	// -48.6 % natively / -11 % of the title's path-traced command buffer on the built driver
	// for it (early slope; 2-5 % once the GPU is thermally limited). Always is
	// the emission and is the A/B arm; Never is the nested-trace gate's fault-injection check.
	// Pipeline-level by construction: one policy, read once per job, so every stage of a
	// pipeline converts under the same one.
	shaderConfig.options.mslOptions.rt_trace_ctx_save = mvkRTPipeTraceCtxSave();
	// the two variable-length fields of the ray_data traversal record,
	// sized from what this pipeline declares. MVK_RTPIPE_TEST_PAYLOAD_FLOOR64 /
	// MVK_RTPIPE_TEST_HITATTR_32 restore the legacy capacities for A/B comparison.
	shaderConfig.options.mslOptions.rt_max_ray_payload_size = maxRayPayloadSize;
	shaderConfig.options.mslOptions.rt_max_hit_attribute_size = (uint8_t)maxRayHitAttrSize;
	shaderConfig.options.mslOptions.rt_plain_trace_flags_mask = plainTraceFlagsMask;
	// Intersection stages switch traversal to the dual-pass, per-kind handle
	// bank scheme (see MVKRayTracingShaderGroupHandle and the group-handle
	// embedding below) so dual-role hit groups can serve both geometry kinds.
	shaderConfig.options.mslOptions.rt_procedural_hit_groups = hasIsectStage && !_rtSoftwareTraversal;
	shaderConfig.options.mslOptions.rt_plain_triangle_pass = _rtPlainTrianglePass;
	shaderConfig.options.mslOptions.rt_test_apple10_ifb_mask64 = usesApple10IFBMask64();
	shaderConfig.options.mslOptions.rt_has_closest_hit_stage = _rtHasClosestHitStage;
	shaderConfig.options.mslOptions.rt_needs_world_space_data = _rtNeedsWorldSpaceData;
	// the whole pipeline's lowering mode. Identical on every stage conversion by
	// construction — it is a pipeline-level member, read here once per job.
	shaderConfig.options.rtSoftwareTraversal = _rtSoftwareTraversal;
	// Vulkan applies the pipeline's skip-triangles/skip-AABBs create flags to
	// every trace's TRAVERSAL only — IncomingRayFlagsKHR still reads back the
	// plain trace operand without them (SPIR-V ray-flag bits
	// SkipTrianglesKHR = 0x100, SkipAABBsKHR = 0x200).
	shaderConfig.options.mslOptions.rt_pipeline_trace_flags =
		(mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) ? 0x100u : 0u) |
		(mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_RAY_TRACING_SKIP_AABBS_BIT_KHR) ? 0x200u : 0u);
#if MVK_MACOS
	shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.simdPermute;
#else
	shaderConfig.options.mslOptions.emulate_subgroups = !mtlFeats.quadPermute;
	shaderConfig.options.mslOptions.ios_use_simdgroup_functions = !!mtlFeats.simdPermute;
#endif

	_layout->populateShaderConversionConfig(shaderConfig, /*forRayTracing=*/true, VK_SHADER_STAGE_COMPUTE_BIT);
	addRTStageResourceBindings(shaderConfig, execModel);
	_layout->populateRTDynamicBufferDescriptors(shaderConfig, execModel);
	uint8_t activeMask = (stageLoweringMask != 0) ? mvkApplySamplerLoweringCoupling(stageLoweringMask, _device) : 0u;
	if (activeMask != 0) {
		const bool allowFilter = !mvkSamplerTestCoupleReductionAndBias();
		_layout->populateRTSamplerRecordDescriptors(
			shaderConfig, execModel, activeMask,
			allowFilter ? activeLodBiasMaskPerSet : nullptr,
			allowFilter ? activeReductionMaskPerSet : nullptr);
		if (!shaderConfig.samplerRecordDescriptors.empty()) {
			shaderConfig.options.mslOptions.emulate_sampler_reduction = (activeMask & kMVKSamplerLowerReduction) != 0;
			shaderConfig.options.mslOptions.emulate_sampler_lod_bias = (activeMask & kMVKSamplerLowerLodBias) != 0;
			shaderConfig.options.mslOptions.sampler_records_per_stage_buffer = true;
		}
	}
}

struct MVKMonolithicRTJobDesc {
	MVKShaderModule* module = nullptr;
	uint32_t stageIdx = 0;
	spv::ExecutionModel execModel = spv::ExecutionModelRayGenerationKHR;
	std::string entryPointName;
	std::string mslName;
	const VkSpecializationInfo* pSpecInfo = nullptr;
	SPIRVToMSLConversionConfiguration config;
};

static void mvkApplyMonolithicSpecConstants(MVKShaderModule* module,
											SPIRVToMSLConversionConfiguration& cfg,
											const VkSpecializationInfo* pSpecInfo) {
	if (module) {
		module->populateCanonicalFixedSpecConstants(pSpecInfo, true, &cfg);
		return;
	}
	if (!pSpecInfo || pSpecInfo->mapEntryCount == 0 || !pSpecInfo->pMapEntries || !pSpecInfo->pData) { return; }
	std::map<uint32_t, uint32_t> mergedSpec;
	for (const auto& kv : cfg.fixedSpecConstants) {
		mergedSpec[kv.first] = kv.second;
	}
	std::set<uint32_t> seenUserIDs;
	for (uint32_t i = 0; i < pSpecInfo->mapEntryCount; i++) {
		const VkSpecializationMapEntry& me = pSpecInfo->pMapEntries[i];
		if (!seenUserIDs.insert(me.constantID).second) { continue; }
		if (me.size == 0 || me.size > 4 || me.offset > pSpecInfo->dataSize || me.size > (pSpecInfo->dataSize - me.offset)) { continue; }
		uint32_t rawVal = 0;
		memcpy(&rawVal, static_cast<const char*>(pSpecInfo->pData) + me.offset, me.size);
		mergedSpec[me.constantID] = rawVal;
	}
	cfg.fixedSpecConstants.clear();
	cfg.fixedSpecConstants.reserve(mergedSpec.size());
	for (const auto& kv : mergedSpec) {
		cfg.fixedSpecConstants.emplace_back(kv.first, kv.second);
	}
}

static MVKShaderModuleKey mvkComputeMonolithicRTKey(const MVKSmallVector<MVKMonolithicRTJobDesc, 8>& monoJobs,
													 const MVKSmallVector<uint32_t, 8>& stageTableIndex,
													 const MVKSmallVector<uint32_t, 8>& stageCanonical,
													 const MVKSmallVector<uint32_t, 8>& stageJobIdx,
													 uint32_t stageCnt,
													 const SPIRVToMSLConversionConfiguration& monoConfig,
													 bool hasClosestHitStage,
													 bool needsWorldSpaceData,
													 uint32_t maxRayPayloadSize,
													 uint32_t maxRayHitAttrSize,
													 uint32_t plainTraceFlagsMask,
													 bool robustBufferAccess,
													 bool noNullGuard,
													 bool noGridClamp,
													 bool hasIntersectionFnStage,
													 bool hasIsectStage,
													 bool outlineChitDispatch,
													 bool noChitOutline,
													 bool outlineCallableDispatch,
													 bool wantPerCallableOutline,
													 bool anyStageReachesCallable) {
	uint64_t hA = 0xcbf29ce484222325ull;
	uint64_t hB = 0x9e3779b97f4a7c15ull;
	auto mix2 = [&](uint64_t v) {
		mvkFnvMix64(hA, v);
		mvkFnvMix64(hB, v ^ 0x517cc1b727220a95ull);
	};
	auto mixBytes2 = [&](const void* data, size_t len) {
		mvkFnvMixBytes(hA, data, len);
		mvkFnvMixBytes(hB, data, len);
	};
	static const char kDomainTag[] = "MVKRTMonoV5";
	mixBytes2(kDomainTag, sizeof(kDomainTag) - 1);
	mix2(static_cast<uint64_t>(hasClosestHitStage ? 1u : 0u) |
	     (static_cast<uint64_t>(needsWorldSpaceData ? 1u : 0u) << 1) |
	     (static_cast<uint64_t>(robustBufferAccess ? 1u : 0u) << 2) |
	     (static_cast<uint64_t>(noNullGuard ? 1u : 0u) << 3) |
	     (static_cast<uint64_t>(noGridClamp ? 1u : 0u) << 4) |
	     (static_cast<uint64_t>(hasIntersectionFnStage ? 1u : 0u) << 5) |
	     (static_cast<uint64_t>(hasIsectStage ? 1u : 0u) << 6) |
	     (static_cast<uint64_t>(outlineChitDispatch ? 1u : 0u) << 7) |
	     (static_cast<uint64_t>(noChitOutline ? 1u : 0u) << 8) |
	     (static_cast<uint64_t>(outlineCallableDispatch ? 1u : 0u) << 9) |
	     (static_cast<uint64_t>(wantPerCallableOutline ? 1u : 0u) << 10) |
	     (static_cast<uint64_t>(anyStageReachesCallable ? 1u : 0u) << 11));
	mix2(maxRayPayloadSize);
	mix2(maxRayHitAttrSize);
	mix2(plainTraceFlagsMask);

	auto mixConversionCfg = [&](const SPIRVToMSLConversionConfiguration& cfg) {
		mixBytes2(&cfg.options.mslOptions, sizeof(cfg.options.mslOptions));
		mix2(cfg.options.rtEmbeddedAnyHitName.size());
		if (!cfg.options.rtEmbeddedAnyHitName.empty()) {
			mixBytes2(cfg.options.rtEmbeddedAnyHitName.data(), cfg.options.rtEmbeddedAnyHitName.size());
		}
		mix2(cfg.options.rtSoftwareTraversal ? 1u : 0u);
		mix2(static_cast<uint64_t>(cfg.options.entryPointStage));
		mix2((cfg.options.shouldFlipVertexY ? 1u : 0u) | (cfg.options.shouldFixupClipSpace ? 2u : 0u));
		mix2(cfg.sizedBufferDescriptorSetMask);
		mix2(cfg.elementMajorPlanarDescriptorSetMask);

		mix2(cfg.discreteDescriptorSets.size());
		for (uint32_t dsIdx : cfg.discreteDescriptorSets) {
			mix2(dsIdx);
		}
		mix2(cfg.dynamicBufferDescriptors.size());
		for (const auto& db : cfg.dynamicBufferDescriptors) {
			mix2(static_cast<uint64_t>(db.stage));
			mix2(db.descriptorSet);
			mix2(db.binding);
			mix2(db.index);
		}
		mix2(cfg.resourceBindings.size());
		for (const auto& rb : cfg.resourceBindings) {
			const auto& rbb = rb.resourceBinding;
			mix2(static_cast<uint64_t>(rbb.stage));
			mix2(static_cast<uint64_t>(rbb.basetype));
			mix2(rbb.desc_set);
			mix2(rbb.binding);
			mix2(rbb.count);
			mix2(rbb.msl_buffer);
			mix2(rbb.msl_texture);
			mix2(rbb.msl_sampler);
			mix2(rb.requiresConstExprSampler ? 1u : 0u);
			mix2(rb.isInlineUniformBlock ? 1u : 0u);
			if (rb.requiresConstExprSampler) {
				const auto& cs = rb.constExprSampler;
				uint32_t lodMinBits = 0, lodMaxBits = 0;
				memcpy(&lodMinBits, &cs.lod_clamp_min, sizeof(lodMinBits));
				memcpy(&lodMaxBits, &cs.lod_clamp_max, sizeof(lodMaxBits));
				mix2(static_cast<uint64_t>(cs.coord));
				mix2(static_cast<uint64_t>(cs.min_filter));
				mix2(static_cast<uint64_t>(cs.mag_filter));
				mix2(static_cast<uint64_t>(cs.mip_filter));
				mix2(static_cast<uint64_t>(cs.s_address));
				mix2(static_cast<uint64_t>(cs.t_address));
				mix2(static_cast<uint64_t>(cs.r_address));
				mix2(static_cast<uint64_t>(cs.compare_func));
				mix2(static_cast<uint64_t>(cs.border_color));
				mix2(lodMinBits);
				mix2(lodMaxBits);
				mix2(static_cast<uint64_t>(cs.max_anisotropy));
				mix2(cs.planes);
				mix2(static_cast<uint64_t>(cs.resolution));
				mix2(static_cast<uint64_t>(cs.chroma_filter));
				mix2(static_cast<uint64_t>(cs.x_chroma_offset));
				mix2(static_cast<uint64_t>(cs.y_chroma_offset));
				for (uint32_t swIdx = 0; swIdx < 4; swIdx++) {
					mix2(static_cast<uint64_t>(cs.swizzle[swIdx]));
				}
				mix2(static_cast<uint64_t>(cs.ycbcr_model));
				mix2(static_cast<uint64_t>(cs.ycbcr_range));
				mix2(cs.bpc);
				mix2((cs.compare_enable ? 1u : 0u) |
				     (cs.lod_clamp_enable ? 2u : 0u) |
				     (cs.anisotropy_enable ? 4u : 0u) |
				     (cs.ycbcr_conversion_enable ? 8u : 0u));
			}
		}
		mix2(cfg.samplerRecordDescriptors.size());
		for (const auto& sr : cfg.samplerRecordDescriptors) {
			mix2(static_cast<uint64_t>(sr.stage));
			mix2(sr.descriptorSet);
			mix2(sr.binding);
			mix2(sr.indexOrWord0);
			mix2(sr.word1);
			mix2(sr.isConstant ? 1u : 0u);
		}
	};

	mixConversionCfg(monoConfig);
	mix2(stageCnt);
	for (uint32_t i = 0; i < stageCnt; i++) {
		mix2(stageCanonical[i]);
		mix2(stageTableIndex[i]);
		mix2(stageJobIdx[i]);
	}
	mix2(monoJobs.size());
	for (const auto& mj : monoJobs) {
		MVKShaderModuleKey sk = mj.module->getKey();
		mix2(sk.codeSize);
		mix2(sk.codeHash);
		mix2(static_cast<uint64_t>(mj.execModel));
		mix2(mj.entryPointName.size());
		mixBytes2(mj.entryPointName.data(), mj.entryPointName.size());
		mix2(mj.mslName.size());
		mixBytes2(mj.mslName.data(), mj.mslName.size());
		mix2(mj.config.fixedSpecConstants.size());
		for (const auto& sc : mj.config.fixedSpecConstants) {
			mix2(sc.first);
			mix2(sc.second);
		}
		mixConversionCfg(mj.config);
	}
	size_t keySize = static_cast<size_t>(hA) | (size_t(1) << ((sizeof(size_t) * 8) - 1));
	size_t keyHash = static_cast<size_t>(mvkFinishPipelineLoweringKey(hB));
	return MVKShaderModuleKey(keySize, keyHash);
}

static void mvkDumpRTKernelMsl(const char* prefix, const MVKShaderModuleKey& key, const std::string& msl) {
	const char* dumpDir = mvkShaderDumpDir();
	if (!dumpDir || !*dumpDir || msl.empty()) { return; }
	mkdir(dumpDir, 0755);
	char tmpPath[PATH_MAX], finalPath[PATH_MAX];
	unsigned long long kHash = static_cast<unsigned long long>(key.codeHash);
	snprintf(tmpPath, sizeof(tmpPath), "%s/%s-%016llx.metal.tmp.%d.%llu",
	         dumpDir, prefix, kHash, (int)getpid(), (unsigned long long)mvkGetTimestamp());
	snprintf(finalPath, sizeof(finalPath), "%s/%s-%016llx.metal",
	         dumpDir, prefix, kHash);
	if (FILE* f = fopen(tmpPath, "wb")) {
		size_t written = fwrite(msl.data(), 1, msl.size(), f);
		int closeRc = fclose(f);
		if (written == msl.size() && closeRc == 0) {
			if (rename(tmpPath, finalPath) != 0) { std::remove(tmpPath); }
		} else {
			std::remove(tmpPath);
		}
	}
}

static void mvkDumpMonolithicRTMsl(const MVKShaderModuleKey& key, const std::string& msl) {
	mvkDumpRTKernelMsl("rt-monolithic", key, msl);
}

static void mvkDumpHybridRTMsl(const MVKShaderModuleKey& key, const std::string& msl) {
	mvkDumpRTKernelMsl("rt-hybrid", key, msl);
}

static MVKShaderModuleKey mvkComputeHybridRTKey(const MVKSmallVector<MVKMonolithicRTJobDesc, 8>& hybridJobs,
												const MVKSmallVector<uint32_t, 8>& stageTableIndex,
												const MVKSmallVector<uint32_t, 8>& stageCanonical,
												const MVKSmallVector<uint32_t, 8>& stageJobIdx,
												uint32_t stageCnt,
												const SPIRVToMSLConversionConfiguration& hybridConfig,
												bool hasClosestHitStage,
												bool needsWorldSpaceData,
												uint32_t maxRayPayloadSize,
												uint32_t maxRayHitAttrSize,
												uint32_t plainTraceFlagsMask,
												bool robustBufferAccess,
												bool noNullGuard,
												bool noGridClamp,
												bool hasIntersectionFnStage,
												bool hasIsectStage,
												uint64_t hotRaygenMask,
												bool inlineMiss,
												bool needsRaygenTelemetry) {
	MVKShaderModuleKey baseKey = mvkComputeMonolithicRTKey(
		hybridJobs, stageTableIndex, stageCanonical, stageJobIdx, stageCnt, hybridConfig,
		hasClosestHitStage, needsWorldSpaceData, maxRayPayloadSize, maxRayHitAttrSize,
		plainTraceFlagsMask, robustBufferAccess, noNullGuard, noGridClamp,
		hasIntersectionFnStage, hasIsectStage, false, false, false, false, false);
	uint64_t hA = static_cast<uint64_t>(baseKey.codeSize);
	uint64_t hB = static_cast<uint64_t>(baseKey.codeHash);
	static const char kHybridTag[] = "MVKRTHybridV2";
	mvkFnvMixBytes(hA, kHybridTag, sizeof(kHybridTag) - 1);
	mvkFnvMixBytes(hB, kHybridTag, sizeof(kHybridTag) - 1);
	mvkFnvMix64(hA, hotRaygenMask);
	mvkFnvMix64(hB, hotRaygenMask ^ 0x517cc1b727220a95ull);
	uint64_t hFlags = (inlineMiss ? 1ull : 0ull) | (needsRaygenTelemetry ? 2ull : 0ull);
	mvkFnvMix64(hA, hFlags);
	mvkFnvMix64(hB, hFlags ^ 0x9e3779b97f4a7c15ull);
	size_t keySize = static_cast<size_t>(hA) | (size_t(1) << ((sizeof(size_t) * 8) - 1));
	size_t keyHash = static_cast<size_t>(mvkFinishPipelineLoweringKey(hB));
	return MVKShaderModuleKey(keySize, keyHash);
}

static bool mvkBuildMonolithicRTMsl(const MVKSmallVector<MVKMonolithicRTJobDesc, 8>& monoJobs,
									const MVKSmallVector<uint32_t, 8>& stageTableIndex,
									bool parallelize,
									bool noNullGuard,
									bool noGridClamp,
									bool outlineChitDispatch,
									bool noChitOutline,
									bool outlineCallableDispatch,
									bool wantPerCallableOutline,
									bool anyStageReachesCallable,
									SPIRVToMSLConversionResult& outResult,
									uint32_t& outBadStage,
									const char*& outBadBufName) {
	outBadStage = 0;
	outBadBufName = nullptr;
	size_t jobCnt = monoJobs.size();
	MVKSmallVector<SPIRVToMSLConversionResult, 8> stageResults;
	stageResults.resize(jobCnt);
	MVKSmallVector<uint8_t, 8> stageOk;
	stageOk.resize(jobCnt, 0);

	if (parallelize && jobCnt > 1) {
		const MVKMonolithicRTJobDesc* pJobs = monoJobs.data();
		SPIRVToMSLConversionResult* pRes = stageResults.data();
		uint8_t* pOk = stageOk.data();
		dispatch_apply(jobCnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
			@autoreleasepool {
				SPIRVToMSLConversionConfiguration cfgCopy = pJobs[j].config;
				pOk[j] = pJobs[j].module->convert(&cfgCopy, pRes[j], true) ? 1 : 0;
			}
		});
	} else {
		for (size_t j = 0; j < jobCnt; j++) {
			SPIRVToMSLConversionConfiguration cfgCopy = monoJobs[j].config;
			stageOk[j] = monoJobs[j].module->convert(&cfgCopy, stageResults[j], true) ? 1 : 0;
		}
	}

	outResult = {};
	outResult.resultInfo.entryPoint.mtlFunctionName = "spvRTScheduler";
	outResult.resultInfo.entryPoint.fpFastMathFlags = ~0u;
	bool anyAtomic64 = false;
	bool anyAtomic64Full = false;

	bool anyFastMathPragmas = false;
	for (size_t j = 0; j < jobCnt; j++) {
		if (!stageOk[j]) { return false; }
		const auto& rinfo = stageResults[j].resultInfo;
		const bool forbidDynOffset = mvkRTPipeTestNoDynamicOffsets();
		if (rinfo.needsSwizzleBuffer || rinfo.needsBufferSizeBuffer || (forbidDynOffset && rinfo.needsDynamicOffsetBuffer)) {
			outBadStage = monoJobs[j].stageIdx;
			outBadBufName = rinfo.needsSwizzleBuffer ? "swizzle" : rinfo.needsBufferSizeBuffer ? "buffer-size" : "dynamic-offset";
			return false;
		}
		outResult.resultInfo.entryPoint.fpFastMathFlags &= rinfo.entryPoint.fpFastMathFlags;
		outResult.resultInfo.isPositionInvariant |= rinfo.isPositionInvariant;
		outResult.resultInfo.needsDynamicOffsetBuffer |= rinfo.needsDynamicOffsetBuffer;
		outResult.resultInfo.usesPhysicalStorageBufferAddressesCapability |= rinfo.usesPhysicalStorageBufferAddressesCapability;
		outResult.resultInfo.needsAtomic64LockTable |= rinfo.needsAtomic64LockTable;
		outResult.resultInfo.needsSamplerRecordsBuffer |= rinfo.needsSamplerRecordsBuffer;
		outResult.resultInfo.needsRobustZeroBuffer |= rinfo.needsRobustZeroBuffer;
		anyFastMathPragmas |= (monoJobs[j].config.options.mslOptions.use_fast_math_pragmas &&
		                       monoJobs[j].config.options.mslOptions.supports_msl_version(3, 2));
		if (rinfo.usesEmulatedInt64Atomics) {
			anyAtomic64 = true;
			if (!rinfo.emulatedInt64AtomicsMinMaxOnly) { anyAtomic64Full = true; }
		}
	}
	outResult.resultInfo.usesEmulatedInt64Atomics = anyAtomic64;
	outResult.resultInfo.emulatedInt64AtomicsMinMaxOnly = anyAtomic64 && !anyAtomic64Full;

	std::string& msl = outResult.msl;
	msl.reserve(16384);
	msl += "#pragma clang diagnostic push\n";
	msl += "#pragma clang diagnostic ignored \"-Wunused-function\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wunused-variable\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wincompatible-pointer-types-discards-qualifiers\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wsometimes-uninitialized\"\n";
	msl += "#pragma clang diagnostic ignored \"-Waddress-of-packed-member\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wmissing-braces\"\n";
	if (anyFastMathPragmas) {
		const uint32_t fpFlags = outResult.resultInfo.entryPoint.fpFastMathFlags;
		const uint32_t relaxMask = (spv::FPFastMathModeNSZMask | spv::FPFastMathModeAllowRecipMask | spv::FPFastMathModeAllowReassocMask);
		const uint32_t fastMask = (relaxMask | spv::FPFastMathModeNotNaNMask | spv::FPFastMathModeNotInfMask);
		const char* mathMode = ((fpFlags & fastMask) == fastMask) ? "fast"
		                     : (((fpFlags & relaxMask) == relaxMask) ? "relaxed" : "safe");
		const char* contractMode = ((fpFlags & spv::FPFastMathModeAllowContractMask) == spv::FPFastMathModeAllowContractMask) ? "fast" : "off";
		msl += std::string("#pragma metal fp math_mode(") + mathMode + ")\n";
		msl += std::string("#pragma metal fp contract(") + contractMode + ")\n";
	}
	msl += "#include <metal_stdlib>\n";
	msl += "#include <simd/simd.h>\n";
	msl += "#include <metal_atomic>\n";
	msl += "#include <metal_raytracing>\n";
	msl += "#if __METAL_VERSION__ >= 310\n";
	msl += "#include <metal_simdgroup_matrix>\n";
	msl += "#endif\n";
	msl += "using namespace metal;\n";
	msl += "using namespace metal::raytracing;\n\n";
	msl += "struct spvShaderGroupHandle\n{\n    uint pad[4];\n    uint kind;\n    uint fnIndex[3];\n};\n\n";
	msl += "static inline __attribute__((always_inline)) bool spvRecLive(device const spvShaderGroupHandle* r)\n{\n";
	msl += noNullGuard ? "    return true;\n}\n\n"
	                   : "    return (r->kind | r->fnIndex[0] | r->fnIndex[1] | r->fnIndex[2]) != 0u;\n}\n\n";
	msl +=
		"struct spvDispatchContext\n{\n"
		"    uint3 launchId;\n"
		"    uint3 launchSize;\n"
		"    float3 worldRayOrigin;\n"
		"    float3 worldRayDirection;\n"
		"    float3 objectRayOrigin;\n"
		"    float3 objectRayDirection;\n"
		"    float rayTMin;\n"
		"    float rayTMax;\n"
		"    uint incomingRayFlags;\n"
		"    uint cullMask;\n"
		"    uint hitKind;\n"
		"    uint instanceId;\n"
		"    uint instanceCustomIndex;\n"
		"    uint geometryIndex;\n"
		"    uint primitiveId;\n"
		"    float2 barycentrics;\n"
		"    float4x3 objectToWorld;\n"
		"    float4x3 worldToObject;\n"
		"    ulong raygenSBTAddress, raygenSBTStride, raygenSBTSize;\n"
		"    ulong missSBTAddress, missSBTStride, missSBTSize;\n"
		"    ulong hitSBTAddress, hitSBTStride, hitSBTSize;\n"
		"    ulong callableSBTAddress, callableSBTStride, callableSBTSize;\n"
		"    device uchar* shaderRecord;\n"
		"    thread uchar* payload;\n"
		"    thread uchar* hitAttributes;\n"
		"    thread uchar* callableData;\n"
		"    uint sbtRecordOffset;\n"
		"    uint sbtRecordStride;\n"
		"    uint missIndex;\n"
		"    ulong descriptorSets[8];\n"
		"    ulong pushConstants;\n"
		"    ulong schedulerParams;\n"
		"    ulong atomic64LockTable;\n"
		"};\n\n"
		"struct spvSchedulerParams\n{\n"
		"    uint3 launchSize;\n"
		"    ulong raygenSBTAddress, raygenSBTStride, raygenSBTSize;\n"
		"    ulong missSBTAddress, missSBTStride, missSBTSize;\n"
		"    ulong hitSBTAddress, hitSBTStride, hitSBTSize;\n"
		"    ulong callableSBTAddress, callableSBTStride, callableSBTSize;\n"
		"    ulong descriptorSets[8];\n"
		"    ulong pushConstants;\n"
		"    ulong launchSizeAddress;\n"
		"    ulong indirectCommand2Address;\n"
		"    ulong paramsAddress;\n"
		"    ulong atomic64LockTable;\n"
		"    ulong samplerRecords;\n"
		"    ulong compactIFBAddress;\n"
		"    ulong compactIFBMaxBytes;\n"
		"    ulong robustZeroAddress;\n"
		"    ulong dynamicOffsets;\n"
		"};\n\n";
	MVKSmallVector<size_t, 8> matchingChits;
	MVKSmallVector<size_t, 8> matchingCallables;
	for (size_t j = 0; j < jobCnt; j++) {
		if (monoJobs[j].execModel == spv::ExecutionModelClosestHitKHR) { matchingChits.push_back(j); }
		else if (monoJobs[j].execModel == spv::ExecutionModelCallableKHR) { matchingCallables.push_back(j); }
	}
	const bool perChitOutline = outlineChitDispatch && !noChitOutline && (matchingChits.size() > 1);
	const char* chitDispAttr = (outlineChitDispatch && !perChitOutline)
		? "static __attribute__((noinline))"
		: "static inline __attribute__((always_inline))";
	const bool emitCallableDispatcher = !matchingCallables.empty() || anyStageReachesCallable;
	const bool perCallableOutline = wantPerCallableOutline && !noChitOutline && (matchingCallables.size() > 1);
	const char* callDispAttr = (outlineCallableDispatch && !perCallableOutline)
		? "static __attribute__((noinline))"
		: "static inline __attribute__((always_inline))";
	if (emitCallableDispatcher) {
		msl += std::string(callDispAttr) + " void spvDispatchCallable(uint fnIdx, thread spvDispatchContext& ctx);\n";
	}
	msl += std::string(chitDispAttr) + " void spvDispatchClosestHit(uint fnIdx, thread spvDispatchContext& ctx);\n";
	msl += "static inline __attribute__((always_inline)) void spvDispatchMiss(uint fnIdx, thread spvDispatchContext& ctx);\n\n";

	for (size_t j = 0; j < jobCnt; j++) {
		msl += "namespace spvRTStageNS_" + std::to_string(j) + " {\n";
		msl += stageResults[j].msl;
		msl += "\n}\n\n";
	}

	auto emitDispatcher = [&](const char* fnName, spv::ExecutionModel targetModel, const char* fnAttr,
	                          bool useOutlineWrappers, const char* outlinePrefix) {
		msl += fnAttr;
		msl += " void ";
		msl += fnName;
		msl += "(uint fnIdx, thread spvDispatchContext& ctx)\n{\n";
		MVKSmallVector<size_t, 8> matching;
		for (size_t j = 0; j < jobCnt; j++) {
			if (monoJobs[j].execModel == targetModel) { matching.push_back(j); }
		}
		if (matching.empty()) {
			msl += "    (void)fnIdx;\n    (void)ctx;\n";
		} else {
			msl += "    switch (fnIdx)\n    {\n";
			for (size_t j : matching) {
				if (useOutlineWrappers) {
					msl += std::string("        case ") + std::to_string(stageTableIndex[monoJobs[j].stageIdx]) + "u: " +
					       outlinePrefix + std::to_string(j) + "(ctx); break;\n";
				} else {
					const std::string& epFn = stageResults[j].resultInfo.entryPoint.mtlFunctionName;
					msl += "        case " + std::to_string(stageTableIndex[monoJobs[j].stageIdx]) + "u: spvRTStageNS_" +
					       std::to_string(j) + "::" + epFn + "(ctx); break;\n";
				}
			}
			msl += "        default: break;\n    }\n";
		}
		msl += "}\n\n";
	};

	if (emitCallableDispatcher) {
		if (perCallableOutline) {
			for (size_t j : matchingCallables) {
				const std::string& epFn = stageResults[j].resultInfo.entryPoint.mtlFunctionName;
				msl += "static __attribute__((noinline)) void spvOutlineCallable_" + std::to_string(j) +
				       "(thread spvDispatchContext& ctx)\n{\n    spvRTStageNS_" +
				       std::to_string(j) + "::" + epFn + "(ctx);\n}\n\n";
			}
		}
		emitDispatcher("spvDispatchCallable", spv::ExecutionModelCallableKHR, callDispAttr, perCallableOutline, "spvOutlineCallable_");
	}

	if (perChitOutline) {
		for (size_t j : matchingChits) {
			const std::string& epFn = stageResults[j].resultInfo.entryPoint.mtlFunctionName;
			msl += "static __attribute__((noinline)) void spvOutlineChit_" + std::to_string(j) +
			       "(thread spvDispatchContext& ctx)\n{\n    spvRTStageNS_" +
			       std::to_string(j) + "::" + epFn + "(ctx);\n}\n\n";
		}
	}

	emitDispatcher("spvDispatchClosestHit", spv::ExecutionModelClosestHitKHR, chitDispAttr, perChitOutline, "spvOutlineChit_");
	emitDispatcher("spvDispatchMiss", spv::ExecutionModelMissKHR, "static inline __attribute__((always_inline))", false, nullptr);
	emitDispatcher("spvDispatchRaygen", spv::ExecutionModelRayGenerationKHR, "static inline __attribute__((always_inline))", false, nullptr);

	msl +=
		"kernel void spvRTScheduler(uint3 tid [[thread_position_in_grid]],\n"
		"                           constant spvSchedulerParams& params [[buffer(0)]])\n{\n"
		"    uint3 launchSize = params.launchSize;\n"
		"    if (params.launchSizeAddress != 0ul) {\n"
		"        device const uint* pLaunch = reinterpret_cast<device const uint*>(params.launchSizeAddress);\n"
		"        launchSize = uint3(pLaunch[0], pLaunch[1], pLaunch[2]);\n"
		"    }\n";
	if (!noGridClamp) {
		msl += "    if (any(tid >= launchSize)) { return; }\n";
	}
	msl +=
		"    alignas(16) uchar hitAttributeStorage[32];\n"
		"    spvDispatchContext ctx;\n"
		"    ctx.launchId = tid;\n"
		"    ctx.launchSize = launchSize;\n"
		"    ctx.raygenSBTAddress = params.raygenSBTAddress;\n"
		"    ctx.raygenSBTStride = params.raygenSBTStride;\n"
		"    ctx.raygenSBTSize = params.raygenSBTSize;\n"
		"    ctx.missSBTAddress = params.missSBTAddress;\n"
		"    ctx.missSBTStride = params.missSBTStride;\n"
		"    ctx.missSBTSize = params.missSBTSize;\n"
		"    ctx.hitSBTAddress = params.hitSBTAddress;\n"
		"    ctx.hitSBTStride = params.hitSBTStride;\n"
		"    ctx.hitSBTSize = params.hitSBTSize;\n"
		"    ctx.callableSBTAddress = params.callableSBTAddress;\n"
		"    ctx.callableSBTStride = params.callableSBTStride;\n"
		"    ctx.callableSBTSize = params.callableSBTSize;\n"
		"    if (params.indirectCommand2Address != 0ul) {\n"
		"        device const uint* pCmd2Words = reinterpret_cast<device const uint*>(params.indirectCommand2Address);\n"
		"        ulong pCmd2_0  = static_cast<ulong>(pCmd2Words[0u])  | (static_cast<ulong>(pCmd2Words[1u])  << 32);\n"
		"        ulong pCmd2_1  = static_cast<ulong>(pCmd2Words[2u])  | (static_cast<ulong>(pCmd2Words[3u])  << 32);\n"
		"        ulong pCmd2_2  = static_cast<ulong>(pCmd2Words[4u])  | (static_cast<ulong>(pCmd2Words[5u])  << 32);\n"
		"        ulong pCmd2_3  = static_cast<ulong>(pCmd2Words[6u])  | (static_cast<ulong>(pCmd2Words[7u])  << 32);\n"
		"        ulong pCmd2_4  = static_cast<ulong>(pCmd2Words[8u])  | (static_cast<ulong>(pCmd2Words[9u])  << 32);\n"
		"        ulong pCmd2_5  = static_cast<ulong>(pCmd2Words[10u]) | (static_cast<ulong>(pCmd2Words[11u]) << 32);\n"
		"        ulong pCmd2_6  = static_cast<ulong>(pCmd2Words[12u]) | (static_cast<ulong>(pCmd2Words[13u]) << 32);\n"
		"        ulong pCmd2_7  = static_cast<ulong>(pCmd2Words[14u]) | (static_cast<ulong>(pCmd2Words[15u]) << 32);\n"
		"        ulong pCmd2_8  = static_cast<ulong>(pCmd2Words[16u]) | (static_cast<ulong>(pCmd2Words[17u]) << 32);\n"
		"        ulong pCmd2_9  = static_cast<ulong>(pCmd2Words[18u]) | (static_cast<ulong>(pCmd2Words[19u]) << 32);\n"
		"        ulong pCmd2_10 = static_cast<ulong>(pCmd2Words[20u]) | (static_cast<ulong>(pCmd2Words[21u]) << 32);\n"
		"        ctx.raygenSBTAddress = pCmd2_0;\n"
		"        ctx.raygenSBTSize = pCmd2_1;\n"
		"        ctx.raygenSBTStride = pCmd2_1;\n"
		"        ctx.missSBTAddress = pCmd2_2;\n"
		"        ctx.missSBTSize = pCmd2_3;\n"
		"        ctx.missSBTStride = pCmd2_4;\n"
		"        ctx.hitSBTAddress = pCmd2_5;\n"
		"        ctx.hitSBTSize = pCmd2_6;\n"
		"        ctx.hitSBTStride = pCmd2_7;\n"
		"        ctx.callableSBTAddress = pCmd2_8;\n"
		"        ctx.callableSBTSize = pCmd2_9;\n"
		"        ctx.callableSBTStride = pCmd2_10;\n"
		"    }\n"
		"    ctx.descriptorSets[0] = params.descriptorSets[0];\n"
		"    ctx.descriptorSets[1] = params.descriptorSets[1];\n"
		"    ctx.descriptorSets[2] = params.descriptorSets[2];\n"
		"    ctx.descriptorSets[3] = params.descriptorSets[3];\n"
		"    ctx.descriptorSets[4] = params.descriptorSets[4];\n"
		"    ctx.descriptorSets[5] = params.descriptorSets[5];\n"
		"    ctx.descriptorSets[6] = params.descriptorSets[6];\n"
		"    ctx.descriptorSets[7] = params.descriptorSets[7];\n"
		"    ctx.pushConstants = params.pushConstants;\n"
		"    ctx.atomic64LockTable = params.atomic64LockTable;\n"
		"    ctx.payload = nullptr;\n"
		"    ctx.hitAttributes = hitAttributeStorage;\n"
		"    ctx.callableData = nullptr;\n"
		"    ctx.schedulerParams = params.paramsAddress;\n"
		"    device const spvShaderGroupHandle* raygen =\n"
		"        reinterpret_cast<device const spvShaderGroupHandle*>(ctx.raygenSBTAddress);\n"
		"    ctx.shaderRecord = reinterpret_cast<device uchar*>(ctx.raygenSBTAddress + 32ul);\n"
		"    if (raygen->fnIndex[0] != 4294967295u)\n"
		"        spvDispatchRaygen(raygen->fnIndex[0], ctx);\n"
		"}\n"
		"#pragma clang diagnostic pop\n";
	return true;
}

// Tier-2 Single-PSO Hot-RayGen Inlined Hybrid scheduler builder:
// Inlines ONLY the selected hot RayGen stage(s) (and Miss when inlineMiss) into spvRTScheduler
// while keeping VFT-layout spvDispatchContext so ClosestHit stages and un-inlined cold RayGens
// dispatch cleanly through ctx.stages[fnIdx](ctx) with zero CPU SBT peeking.
static bool mvkBuildHybridRTMsl(const MVKSmallVector<MVKMonolithicRTJobDesc, 8>& hybridJobs,
								const MVKSmallVector<uint32_t, 8>& stageTableIndex,
								bool parallelize,
								bool noNullGuard,
								bool noGridClamp,
								bool inlineMiss,
								bool needsRaygenTelemetry,
								SPIRVToMSLConversionResult& outResult,
								uint32_t& outBadStage,
								const char*& outBadBufName) {
	outBadStage = 0;
	outBadBufName = nullptr;
	size_t jobCnt = hybridJobs.size();
	MVKSmallVector<SPIRVToMSLConversionResult, 8> stageResults;
	stageResults.resize(jobCnt);
	MVKSmallVector<uint8_t, 8> stageOk;
	stageOk.resize(jobCnt, 0);

	if (parallelize && jobCnt > 1) {
		const MVKMonolithicRTJobDesc* pJobs = hybridJobs.data();
		SPIRVToMSLConversionResult* pRes = stageResults.data();
		uint8_t* pOk = stageOk.data();
		dispatch_apply(jobCnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
			@autoreleasepool {
				SPIRVToMSLConversionConfiguration cfgCopy = pJobs[j].config;
				pOk[j] = pJobs[j].module->convert(&cfgCopy, pRes[j], true) ? 1 : 0;
			}
		});
	} else {
		for (size_t j = 0; j < jobCnt; j++) {
			SPIRVToMSLConversionConfiguration cfgCopy = hybridJobs[j].config;
			stageOk[j] = hybridJobs[j].module->convert(&cfgCopy, stageResults[j], true) ? 1 : 0;
		}
	}

	outResult = {};
	outResult.resultInfo.entryPoint.mtlFunctionName = "spvRTScheduler";
	outResult.resultInfo.entryPoint.fpFastMathFlags = ~0u;
	bool anyAtomic64 = false;
	bool anyAtomic64Full = false;
	bool anyFastMathPragmas = false;
	for (size_t j = 0; j < jobCnt; j++) {
		if (!stageOk[j]) { return false; }
		const auto& rinfo = stageResults[j].resultInfo;
		const bool forbidDynOffset = mvkRTPipeTestNoDynamicOffsets();
		if (rinfo.needsSwizzleBuffer || rinfo.needsBufferSizeBuffer || (forbidDynOffset && rinfo.needsDynamicOffsetBuffer)) {
			outBadStage = hybridJobs[j].stageIdx;
			outBadBufName = rinfo.needsSwizzleBuffer ? "swizzle" : rinfo.needsBufferSizeBuffer ? "buffer-size" : "dynamic-offset";
			return false;
		}
		outResult.resultInfo.entryPoint.fpFastMathFlags &= rinfo.entryPoint.fpFastMathFlags;
		outResult.resultInfo.isPositionInvariant |= rinfo.isPositionInvariant;
		outResult.resultInfo.needsDynamicOffsetBuffer |= rinfo.needsDynamicOffsetBuffer;
		outResult.resultInfo.usesPhysicalStorageBufferAddressesCapability |= rinfo.usesPhysicalStorageBufferAddressesCapability;
		outResult.resultInfo.needsAtomic64LockTable |= rinfo.needsAtomic64LockTable;
		outResult.resultInfo.needsSamplerRecordsBuffer |= rinfo.needsSamplerRecordsBuffer;
		outResult.resultInfo.needsRobustZeroBuffer |= rinfo.needsRobustZeroBuffer;
		anyFastMathPragmas |= (hybridJobs[j].config.options.mslOptions.use_fast_math_pragmas &&
		                       hybridJobs[j].config.options.mslOptions.supports_msl_version(3, 2));
		if (rinfo.usesEmulatedInt64Atomics) {
			anyAtomic64 = true;
			if (!rinfo.emulatedInt64AtomicsMinMaxOnly) { anyAtomic64Full = true; }
		}
	}
	outResult.resultInfo.usesEmulatedInt64Atomics = anyAtomic64;
	outResult.resultInfo.emulatedInt64AtomicsMinMaxOnly = anyAtomic64 && !anyAtomic64Full;

	std::string& msl = outResult.msl;
	msl.reserve(16384);
	msl += "#pragma clang diagnostic push\n";
	msl += "#pragma clang diagnostic ignored \"-Wunused-function\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wunused-variable\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wincompatible-pointer-types-discards-qualifiers\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wsometimes-uninitialized\"\n";
	msl += "#pragma clang diagnostic ignored \"-Waddress-of-packed-member\"\n";
	msl += "#pragma clang diagnostic ignored \"-Wmissing-braces\"\n";
	if (anyFastMathPragmas) {
		const uint32_t fpFlags = outResult.resultInfo.entryPoint.fpFastMathFlags;
		const uint32_t relaxMask = (spv::FPFastMathModeNSZMask | spv::FPFastMathModeAllowRecipMask | spv::FPFastMathModeAllowReassocMask);
		const uint32_t fastMask = (relaxMask | spv::FPFastMathModeNotNaNMask | spv::FPFastMathModeNotInfMask);
		const char* mathMode = ((fpFlags & fastMask) == fastMask) ? "fast"
		                     : (((fpFlags & relaxMask) == relaxMask) ? "relaxed" : "safe");
		const char* contractMode = ((fpFlags & spv::FPFastMathModeAllowContractMask) == spv::FPFastMathModeAllowContractMask) ? "fast" : "off";
		msl += std::string("#pragma metal fp math_mode(") + mathMode + ")\n";
		msl += std::string("#pragma metal fp contract(") + contractMode + ")\n";
	}
	msl += "#include <metal_stdlib>\n";
	msl += "#include <simd/simd.h>\n";
	msl += "#include <metal_atomic>\n";
	msl += "#include <metal_raytracing>\n";
	msl += "#if __METAL_VERSION__ >= 310\n";
	msl += "#include <metal_simdgroup_matrix>\n";
	msl += "#endif\n";
	msl += "using namespace metal;\n";
	msl += "using namespace metal::raytracing;\n\n";
	// Reuse the single source of truth for spvShaderGroupHandle,
	// spvDispatchContext, and spvSchedulerParams directly from _MVKRTSchedulerShaderSource
	// so Tier-2 Hybrid cannot drift from VFT stages.
	const char* schedSrcUTF8 = _MVKRTSchedulerShaderSource.UTF8String;
	const char* abiStart = schedSrcUTF8 ? strstr(schedSrcUTF8, "struct spvShaderGroupHandle\n") : nullptr;
	const char* abiEnd = abiStart ? strstr(abiStart, "\nkernel void spvRTScheduler(") : nullptr;
	if (!abiStart || !abiEnd || abiEnd <= abiStart) {
		return false;
	}
	msl.append(abiStart, static_cast<size_t>(abiEnd - abiStart));
	msl += "\n\nstatic inline __attribute__((always_inline)) bool spvRecLive(device const spvShaderGroupHandle* r)\n{\n";
	msl += noNullGuard ? "    return true;\n}\n\n"
	                   : "    return (r->kind | r->fnIndex[0] | r->fnIndex[1] | r->fnIndex[2]) != 0u;\n}\n\n";
	msl +=
		"static inline __attribute__((always_inline)) void spvDispatchClosestHit(uint fnIdx, thread spvDispatchContext& ctx)\n"
		"{\n"
		"    if (fnIdx != 4294967295u) { ctx.stages[fnIdx](ctx); }\n"
		"}\n\n"
		"static inline __attribute__((always_inline)) void spvDispatchMiss(uint fnIdx, thread spvDispatchContext& ctx);\n\n";

	for (size_t j = 0; j < jobCnt; j++) {
		msl += "namespace spvRTStageNS_" + std::to_string(j) + " {\n";
		msl += stageResults[j].msl;
		msl += "\n}\n\n";
	}

	msl += "static inline __attribute__((always_inline)) void spvDispatchMiss(uint fnIdx, thread spvDispatchContext& ctx)\n{\n";
	if (inlineMiss) {
		MVKSmallVector<size_t, 2> missIdx;
		for (size_t j = 0; j < jobCnt; j++) {
			if (hybridJobs[j].execModel == spv::ExecutionModelMissKHR) { missIdx.push_back(j); }
		}
		if (missIdx.empty()) {
			msl += "    (void)fnIdx;\n    (void)ctx;\n";
		} else {
			msl += "    switch (fnIdx)\n    {\n";
			for (size_t j : missIdx) {
				const std::string& epFn = stageResults[j].resultInfo.entryPoint.mtlFunctionName;
				msl += "        case " + std::to_string(stageTableIndex[hybridJobs[j].stageIdx]) + "u: spvRTStageNS_" +
				       std::to_string(j) + "::" + epFn + "(ctx); break;\n";
			}
			msl += "        default: break;\n    }\n";
		}
	} else {
		msl += "    if (fnIdx != 4294967295u) { ctx.stages[fnIdx](ctx); }\n";
	}
	msl += "}\n\n";

	msl +=
		"kernel void spvRTScheduler(uint3 tid [[thread_position_in_grid]],\n"
		"                           constant spvSchedulerParams& params [[buffer(0)]],\n"
		"                           visible_function_table<spvStageFn> stages [[buffer(1)]]";
	if (needsRaygenTelemetry) {
		msl += ",\n                           device atomic_uint* spvRaygenTelemetry [[buffer(2)]]";
	}
	msl += ")\n{\n"
		"    uint3 launchSize = params.launchSize;\n"
		"    if (params.launchSizeAddress != 0ul) {\n"
		"        device const uint* pLaunch = reinterpret_cast<device const uint*>(params.launchSizeAddress);\n"
		"        launchSize = uint3(pLaunch[0], pLaunch[1], pLaunch[2]);\n"
		"    }\n";
	if (!noGridClamp) {
		msl += "    if (any(tid >= launchSize)) { return; }\n";
	}
	msl +=
		"    alignas(16) uchar hitAttributeStorage[32];\n"
		"    spvDispatchContext ctx;\n"
		"    ctx.launchId = tid;\n"
		"    ctx.launchSize = launchSize;\n"
		"    ctx.raygenSBTAddress = params.raygenSBTAddress;\n"
		"    ctx.raygenSBTStride = params.raygenSBTStride;\n"
		"    ctx.raygenSBTSize = params.raygenSBTSize;\n"
		"    ctx.missSBTAddress = params.missSBTAddress;\n"
		"    ctx.missSBTStride = params.missSBTStride;\n"
		"    ctx.missSBTSize = params.missSBTSize;\n"
		"    ctx.hitSBTAddress = params.hitSBTAddress;\n"
		"    ctx.hitSBTStride = params.hitSBTStride;\n"
		"    ctx.hitSBTSize = params.hitSBTSize;\n"
		"    ctx.callableSBTAddress = params.callableSBTAddress;\n"
		"    ctx.callableSBTStride = params.callableSBTStride;\n"
		"    ctx.callableSBTSize = params.callableSBTSize;\n"
		"    if (params.indirectCommand2Address != 0ul) {\n"
		"        device const uint* pCmd2Words = reinterpret_cast<device const uint*>(params.indirectCommand2Address);\n"
		"        ulong pCmd2_0  = static_cast<ulong>(pCmd2Words[0u])  | (static_cast<ulong>(pCmd2Words[1u])  << 32);\n"
		"        ulong pCmd2_1  = static_cast<ulong>(pCmd2Words[2u])  | (static_cast<ulong>(pCmd2Words[3u])  << 32);\n"
		"        ulong pCmd2_2  = static_cast<ulong>(pCmd2Words[4u])  | (static_cast<ulong>(pCmd2Words[5u])  << 32);\n"
		"        ulong pCmd2_3  = static_cast<ulong>(pCmd2Words[6u])  | (static_cast<ulong>(pCmd2Words[7u])  << 32);\n"
		"        ulong pCmd2_4  = static_cast<ulong>(pCmd2Words[8u])  | (static_cast<ulong>(pCmd2Words[9u])  << 32);\n"
		"        ulong pCmd2_5  = static_cast<ulong>(pCmd2Words[10u]) | (static_cast<ulong>(pCmd2Words[11u]) << 32);\n"
		"        ulong pCmd2_6  = static_cast<ulong>(pCmd2Words[12u]) | (static_cast<ulong>(pCmd2Words[13u]) << 32);\n"
		"        ulong pCmd2_7  = static_cast<ulong>(pCmd2Words[14u]) | (static_cast<ulong>(pCmd2Words[15u]) << 32);\n"
		"        ulong pCmd2_8  = static_cast<ulong>(pCmd2Words[16u]) | (static_cast<ulong>(pCmd2Words[17u]) << 32);\n"
		"        ulong pCmd2_9  = static_cast<ulong>(pCmd2Words[18u]) | (static_cast<ulong>(pCmd2Words[19u]) << 32);\n"
		"        ulong pCmd2_10 = static_cast<ulong>(pCmd2Words[20u]) | (static_cast<ulong>(pCmd2Words[21u]) << 32);\n"
		"        ctx.raygenSBTAddress = pCmd2_0;\n"
		"        ctx.raygenSBTSize = pCmd2_1;\n"
		"        ctx.raygenSBTStride = pCmd2_1;\n"
		"        ctx.missSBTAddress = pCmd2_2;\n"
		"        ctx.missSBTSize = pCmd2_3;\n"
		"        ctx.missSBTStride = pCmd2_4;\n"
		"        ctx.hitSBTAddress = pCmd2_5;\n"
		"        ctx.hitSBTSize = pCmd2_6;\n"
		"        ctx.hitSBTStride = pCmd2_7;\n"
		"        ctx.callableSBTAddress = pCmd2_8;\n"
		"        ctx.callableSBTSize = pCmd2_9;\n"
		"        ctx.callableSBTStride = pCmd2_10;\n"
		"    }\n"
		"    ctx.descriptorSets[0] = params.descriptorSets[0];\n"
		"    ctx.descriptorSets[1] = params.descriptorSets[1];\n"
		"    ctx.descriptorSets[2] = params.descriptorSets[2];\n"
		"    ctx.descriptorSets[3] = params.descriptorSets[3];\n"
		"    ctx.descriptorSets[4] = params.descriptorSets[4];\n"
		"    ctx.descriptorSets[5] = params.descriptorSets[5];\n"
		"    ctx.descriptorSets[6] = params.descriptorSets[6];\n"
		"    ctx.descriptorSets[7] = params.descriptorSets[7];\n"
		"    ctx.pushConstants = params.pushConstants;\n"
		"    ctx.stages = stages;\n"
		"    ctx.schedulerParams = params.paramsAddress;\n"
		"    ctx.atomic64LockTable = params.atomic64LockTable;\n"
		"    ctx.payload = nullptr;\n"
		"    ctx.hitAttributes = hitAttributeStorage;\n"
		"    ctx.callableData = nullptr;\n"
		"    device const spvShaderGroupHandle* raygen =\n"
		"        reinterpret_cast<device const spvShaderGroupHandle*>(ctx.raygenSBTAddress);\n"
		"    ctx.shaderRecord = reinterpret_cast<device uchar*>(ctx.raygenSBTAddress + 32ul);\n"
		"    uint spvRgIdx = raygen->fnIndex[0];\n";
	if (needsRaygenTelemetry) {
		msl +=
			"    ulong spvTotalThreads = static_cast<ulong>(launchSize.x) * static_cast<ulong>(launchSize.y) * static_cast<ulong>(launchSize.z);\n"
			"    if (all(tid == uint3(0u)) && spvTotalThreads >= 4096ul && spvRgIdx < 64u) {\n"
			"        uint spvWIdx = spvRgIdx >> 5;\n"
			"        uint spvBit = 1u << (spvRgIdx & 31u);\n"
			"        if ((atomic_load_explicit(&spvRaygenTelemetry[spvWIdx], memory_order_relaxed) & spvBit) == 0u) {\n"
			"            atomic_fetch_or_explicit(&spvRaygenTelemetry[spvWIdx], spvBit, memory_order_relaxed);\n"
			"        }\n"
			"    }\n";
	}
	bool firstRgen = true;
	for (size_t j = 0; j < jobCnt; j++) {
		if (hybridJobs[j].execModel != spv::ExecutionModelRayGenerationKHR) { continue; }
		const std::string& epFn = stageResults[j].resultInfo.entryPoint.mtlFunctionName;
		msl += std::string("    ") + (firstRgen ? "if" : "else if") + " (spvRgIdx == " +
		       std::to_string(stageTableIndex[hybridJobs[j].stageIdx]) + "u) { spvRTStageNS_" +
		       std::to_string(j) + "::" + epFn + "(ctx); }\n";
		firstRgen = false;
	}
	msl += std::string("    ") + (firstRgen ? "if" : "else if") +
	       " (spvRgIdx != 4294967295u) { stages[spvRgIdx](ctx); }\n"
	       "}\n"
	       "#pragma clang diagnostic pop\n";
	return true;
}

id<MTLComputePipelineState> MVKRayTracingPipeline::compilePrimaryRTComputePipeline(MTLComputePipelineDescriptor* plDesc,
																				   bool hasDirectMSLLibrary) {
	if (hasShaderSubstitute()) {
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(this, "vkCreateRayTracingPipelinesKHR");
		id<MTLComputePipelineState> pso = plc->newMTLComputePipelineState(plDesc);
		plc->destroy();
		return pso;
	}

	const bool failOnCompile = shouldFailOnPipelineCompileRequired();
	const bool useShared = mvkRTPipeTestSharedArchive();
	MVKPersistentBinaryArchiveCache* devCache = _device->getPersistentBinaryArchiveCache();
	const MVKPersistDomain targetDomain = useShared ? MVKPersistDomain::General : MVKPersistDomain::RT;

	// Step [1] probes the app's populated RT (or shared general) archive via FailOnBinaryArchiveMiss
	// so multi-pipeline apps passing a VkPipelineCache still fall through to devCache and record every
	// cold RT pipeline, while warm app RT hits skip devCache hydration and recording completely.
	MVKDeferredCompileDiagnostics deferredDiag;
	MVKBinaryArchiveLookupSet lookup;
	if (_pipelineCache) {
		if (useShared) {
			lookup.appSnap = _pipelineCache->snapshotMTLBinaryArchive(deferredDiag);
		} else if (_pipelineCache->hasRTBinaryArchiveContent()) {
			lookup.appRTCache = _pipelineCache;
		}
	}
	lookup.devCache = devCache;
	lookup.domain = targetDomain;
	lookup.failOnCompileRequired = failOnCompile;
	lookup.directMSLLibraryWithoutAppCache = (_pipelineCache == nullptr) && hasDirectMSLLibrary;

	const MVKBinaryArchiveLookupSet* pLookup = (lookup.appSnap || lookup.appRTCache || lookup.devCache) ? &lookup : nullptr;
	uint32_t hitMask = kMVKArchiveHitNone;
	uint64_t devSnapEpoch = 0;
	MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(this, "vkCreateRayTracingPipelinesKHR");
	id<MTLComputePipelineState> pso = plc->newMTLComputePipelineState(
		plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, _pipelineCache, /*coldMissUseRTAppArchive=*/!useShared);
	plc->destroy();
	plDesc.binaryArchives = nil;

	if (pso && !failOnCompile) {
		if (hitMask == kMVKArchiveHitDevice && _pipelineCache) {
			if (useShared) {
				if (lookup.appSnap) {
					mvkCommitLiveBinaryArchiveAdd(getMTLDevice(), plDesc, lookup.appSnap, nullptr, _pipelineCache, deferredDiag, _pipelineCache);
				}
			} else {
				_pipelineCache->applyMTLBinaryArchiveRT(plDesc);
				plDesc.binaryArchives = nil;
			}
		}
		if (hitMask == kMVKArchiveHitNone && devCache &&
			!(targetDomain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd())) {
			devCache->enqueueRecordCompute(targetDomain, plDesc, devSnapEpoch);
		}
	}
	lookup.appSnap.release();
	deferredDiag.emit();
	return pso;
}

id<MTLComputePipelineState> MVKRayTracingPipeline::compileLazyTwinRTComputePipeline(MVKVulkanAPIDeviceObject* owner,
																					MTLComputePipelineDescriptor* plDesc) {
	if (hasShaderSubstitute()) {
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(owner, "vkCmdTraceRaysKHR");
		id<MTLComputePipelineState> pso = plc->newMTLComputePipelineState(plDesc);
		plc->destroy();
		return pso;
	}

	// Trace-time lazy twins MUST NOT dereference raw _pipelineCache (it may already be destroyed).
	MVKBinaryArchiveLookupSet lookup;
	lookup.devCache = _device->getPersistentBinaryArchiveCache();
	lookup.domain = MVKPersistDomain::RT;
	const MVKBinaryArchiveLookupSet* pLookup = lookup.devCache ? &lookup : nullptr;
	uint32_t hitMask = kMVKArchiveHitNone;
	uint64_t devSnapEpoch = 0;
	MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(owner, "vkCmdTraceRaysKHR");
	id<MTLComputePipelineState> pso = plc->newMTLComputePipelineState(
		plDesc, nullptr, pLookup, &hitMask, &devSnapEpoch, nullptr, false);
	plc->destroy();
	plDesc.binaryArchives = nil;
	if (pso && hitMask == kMVKArchiveHitNone && lookup.devCache) {
		lookup.devCache->enqueueRecordCompute(MVKPersistDomain::RT, plDesc, devSnapEpoch);
	}
	return pso;
}

// Converts each stage to MSL, compiles the scheduler kernel, links everything into
// one Metal compute pipeline, and populates the function tables that the shader
// group handles index into.
bool MVKRayTracingPipeline::compileStages(const VkRayTracingPipelineCreateInfoKHR* pCreateInfo,
										  const MVKSmallVector<uint32_t, 8>& stageTableIndex,
										  const MVKSmallVector<uint32_t, 8>& stageCanonical,
										  const MVKSmallVector<uint32_t, 8>& stageTraceCalls,
										  uint32_t visibleFnCnt) {

	if ( !isUsingMetalArgumentBuffers() ) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "vkCreateRayTracingPipelinesKHR(): Ray tracing pipelines require Metal argument buffers."));
		return false;
	}

	// Initialize feedback. The VALID bit must be initialized, either set or cleared.
	const VkPipelineCreationFeedbackCreateInfo* pFeedbackInfo = nullptr;
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
			pFeedbackInfo = (VkPipelineCreationFeedbackCreateInfo*)next;
		}
	}
	uint64_t pipelineStart = 0;
	if (pFeedbackInfo) {
		if (pFeedbackInfo->pPipelineCreationFeedback) {
			pFeedbackInfo->pPipelineCreationFeedback->flags = 0;
			pFeedbackInfo->pPipelineCreationFeedback->duration = 0;
		}
		if (pFeedbackInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t i = 0; i < pFeedbackInfo->pipelineStageCreationFeedbackCount; i++) {
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].flags = 0;
				pFeedbackInfo->pPipelineStageCreationFeedbacks[i].duration = 0;
			}
		}
		pipelineStart = mvkGetTimestamp();
	}

	auto& mvkCfg = getMVKConfig();
	uint32_t stageCnt = pCreateInfo->stageCount;
	MVKSmallVector<MVKMTLFunction, 8> stageFuncs;
	stageFuncs.resize(stageCnt);

	// Any-hit/intersection stages run during traversal via Metal intersection
	// function buffers (macOS 26). Their presence switches every stage of the
	// pipeline to the ifb trace path, whose ray_data traversal payload embeds a
	// copy of the app's ray payload — sized identically in all stage modules.
	bool hasAnyHitStage = false;
	bool hasIsectStage = false;
	bool hasCallableStage = false;
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		VkShaderStageFlagBits stage = pCreateInfo->pStages[stageIdx].stage;
		if (stage == VK_SHADER_STAGE_ANY_HIT_BIT_KHR) { hasAnyHitStage = true; }
		if (stage == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { hasIsectStage = true; }
		if (stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR) { hasCallableStage = true; }
	}
	// with software traversal there is no intersection-function buffer and
	// no per-kind handle bank — the any-hit/intersection stages are visible functions the
	// traversal loop calls, so every ifb-specific mode below is switched off. The constant
	// folded plain path (plainTraceFlagsMask) is NOT switched off: a trace whose constant ray
	// flags prove no traversal-time function can run still needs no loop, in a software
	// pipeline exactly as in a hardware one.
	bool hasIntersectionFnStage = (hasAnyHitStage || hasIsectStage) && !_rtSoftwareTraversal;
	// Both capacities are provisional here — the SPIR-V scan below can still
	// measure them when the app supplied no library interface — and are recomputed after it.
	uint32_t maxRayPayloadSize = mvkRTTravPayloadCapacity(_maxPipelineRayPayloadSize);
	uint32_t maxRayHitAttrSize = mvkRTTravHitAttrCapacity(_maxPipelineRayHitAttributeSize);

	// Constant-folded plain fast path (perf pass round 2): a trace whose constant
	// ray flags contain every bit of this mask provably never runs a traversal-time
	// function — OpaqueKHR suppresses all any-hit, SkipAABBsKHR all intersection
	// stages — so SPIRV-Cross lowers that site with the plain intersector and no
	// ray_data traversal payload (the payload combined with the closest-hit/miss
	// dispatch in one function is the dominant ifb-path cost on AGX).
	uint32_t plainTraceFlagsMask = 0;
	if (hasIntersectionFnStage || _rtSoftwareTraversal) {
		plainTraceFlagsMask = (hasAnyHitStage ? 0x1u : 0u)		// RayFlagsOpaqueKHR
							| (hasIsectStage ? 0x200u : 0u);	// RayFlagsSkipAABBsKHR
		// Narrowing the mask is the hazard direction, not widening it: the converter
		// folds iff the trace's constant flags CONTAIN every mask bit, so a dropped bit lets a
		// trace fold that still needed the stage the bit stood for.
		if (mvkRTPipeTestNarrowPlainMask()) { plainTraceFlagsMask = 0x1u; }
	}

	// robustBufferAccess2's clamps. The FEATURE bit is still false
	// (the CTS families that would adjudicate it skip on every
	// portability-subset implementation), so in a shipping run this is off and costs nothing;
	// diagnostic checks reach it through MVK_ROBUST_TEST_FORCE_CLAMP. When the bit flips,
	// `getEnabledRobustness2Features().robustBufferAccess2` is what turns it on.
	bool robustBufferAccess =
		mvkPipelineNeedsRobustBufferAccess(this, getRobustnessCreateInfo(pCreateInfo), pCreateInfo->pStages, pCreateInfo->stageCount);	//

	bool canEmulate = _device->usesSamplerRecords() && _layout && _layout->hasSamplerRecordBindings();

	MVKSmallVector<MVKShaderModule*, 8> stageModules;
	stageModules.resize(stageCnt);
	_stageCount = stageCnt;

	// One stage conversion job: the inputs and outputs of one SPIRV->MSL conversion plus
	// Metal compile. A non-empty embeddedAHName selects the embedded-any-hit conversion
	// pair: on an any-hit stage it must equal mslName (the [[visible]]
	// definition takes that name); on an intersection stage it names the extern any-hit
	// that spvReportIntersection calls before committing. Jobs are mutually independent —
	// each owns its conversion config and output slot — so they can run concurrently;
	// everything that mutates pipeline state (error reporting, resource-usage merging)
	// runs on the calling thread after all jobs complete.
	struct MVKRTConversionJob {
		uint32_t stageIdx;
		spv::ExecutionModel execModel;
		std::string mslName;
		std::string embeddedAHName;
		VkPipelineCreationFeedback* pStageFB;
		SPIRVToMSLConversionConfiguration config;
		MVKMTLFunction func;
		uint8_t immutableMask = 0;
		uint8_t mutableMask = 0;
		std::array<uint64_t, kMVKMaxDescriptorSetCount> mutableLodBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> mutableReductionMask = {};
	};

	auto convertJob = [&](MVKRTConversionJob& job,
	                      uint8_t stageLoweringMask,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeBiasMask,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeRedMask) {
		stageLoweringMask = mvkComputeEffectiveRTJobMask(
			job.immutableMask, stageLoweringMask,
			job.mutableLodBiasMask, activeBiasMask,
			job.mutableReductionMask, activeRedMask);
		const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[job.stageIdx];
		SPIRVToMSLConversionConfiguration& shaderConfig = job.config;
		// maxRayPayloadSize and maxRayHitAttrSize are captured by reference
		// so the SPIR-V scan below updates both capacities before any job runs.
		initRTStageConversionConfig(shaderConfig,
									pSS->pName ? pSS->pName : "main",
									job.execModel,
									job.mslName,
									job.embeddedAHName,
									robustBufferAccess,
									hasIntersectionFnStage,
									hasIsectStage,
									maxRayPayloadSize,
									maxRayHitAttrSize,
									plainTraceFlagsMask,
									stageLoweringMask,
									activeBiasMask,
									activeRedMask);

		job.func = stageModules[job.stageIdx]->getMTLFunction(&shaderConfig, pSS->pSpecializationInfo, this, job.pStageFB);
	};

	std::vector<MVKRTConversionJob> jobs;
	jobs.reserve(stageCnt + 4);

	// One conversion job per CANONICAL stage; duplicate stages (stageCanonical)
	// alias the canonical's module and, below, its compiled function.
	MVKSmallVector<uint32_t, 8> stageJobIdx;
	stageJobIdx.resize(stageCnt);
	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
		if (stageCanonical[stageIdx] != stageIdx) {
			stageJobIdx[stageIdx] = stageJobIdx[stageCanonical[stageIdx]];
			stageModules[stageIdx] = stageModules[stageCanonical[stageIdx]];
			continue;
		}
		const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[stageIdx];

		bool ownsModule = false;
		MVKShaderModule* module = getOrCreateShaderModule(this, _device, pSS, ownsModule);
		if (ownsModule) { _ownedModules.push_back(module); }
		if (!wasConfigurationSuccessful()) { return false; }
		if ( !module ) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "vkCreateRayTracingPipelinesKHR(): Stage %u has no shader module.", stageIdx));
			return false;
		}
		stageModules[stageIdx] = module;
		// For the long-command-buffer journal's X.r line (see getRaygenShaderHashes()).
		if (pSS->stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) { _raygenShaderHashes.push_back((uint64_t)module->getKey().codeHash); }

		warnIfUnsupportedRobustnessEnabled(this, pSS);

		VkPipelineCreationFeedback* pStageFB = nullptr;
		if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks && pFeedbackInfo->pipelineStageCreationFeedbackCount > stageIdx) {
			pStageFB = &pFeedbackInfo->pPipelineStageCreationFeedbacks[stageIdx];
		}

		stageJobIdx[stageIdx] = (uint32_t)jobs.size();
		jobs.push_back({stageIdx, spvExecModelForRTStage(pSS->stage),
						"spvRTStage" + std::to_string(stageIdx), "", pStageFB, {}, {}});
	}
	size_t stageJobCnt = jobs.size();

	// No VkRayTracingPipelineInterfaceCreateInfoKHR (it is optional for
	// non-library pipelines) means the traversal-record capacities must come from
	// the modules themselves: scan each stage's ray-payload and hit-attribute
	// declarations with its specialization values applied (payload arrays are
	// commonly spec-sized — CTS misc.raypayloadin_* uses a 2048-byte spec-sized
	// payload). convertJob captures maxRayPayloadSize and maxRayHitAttrSize by
	// reference, and no job runs before this.
	//
	// ⚠ the GUARD IS UNCHANGED, deliberately. `_maxPipelineRayPayloadSize == 0`
	// still means "no library interface told us", and a library interface that supplies a zero
	// payload size still falls through to the scan exactly as it did before — narrowing this to
	// "an interface was present" would have skipped the scan for such a pipeline and sized its
	// record from a zero. What is new is the hit-attribute half, measured in the same walk over
	// the same modules with the same specialization values.
	if (_maxPipelineRayPayloadSize == 0 && !mvkRTPipeTestNoPayloadScan()) {
		uint32_t scannedPayload = 0, scannedHitAttr = 0;
		for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
			const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[stageIdx];
			std::map<uint32_t, uint64_t> specValues;
			if (pSS->pSpecializationInfo) {
				const VkSpecializationInfo& si = *pSS->pSpecializationInfo;
				for (uint32_t entryIdx = 0; entryIdx < si.mapEntryCount; entryIdx++) {
					const VkSpecializationMapEntry& me = si.pMapEntries[entryIdx];
					uint64_t val = 0;
					memcpy(&val, (const char*)si.pData + me.offset, std::min<size_t>(me.size, 8));
					specValues[me.constantID] = val;
				}
			}
			MVKScopedModuleSPIRV stageSPV(stageModules[stageIdx]);
			const std::vector<uint32_t>& stageSPIRV = stageSPV.get();
			scannedPayload = std::max(scannedPayload, mvk::getRayTracingPayloadByteSize(stageSPIRV, specValues));
			scannedHitAttr = std::max(scannedHitAttr, mvk::getRayTracingHitAttributeByteSize(stageSPIRV, specValues));
		}
		_maxPipelineRayPayloadSize = scannedPayload;
		_maxPipelineRayHitAttributeSize = scannedHitAttr;
		maxRayPayloadSize = mvkRTTravPayloadCapacity(scannedPayload);
		maxRayHitAttrSize = mvkRTTravHitAttrCapacity(scannedHitAttr);
	}

	// Procedural hit groups with an any-hit stage: Metal intersection functions
	// cannot call traversal-time functions through tables, so each unique
	// (intersection, any-hit) pair is compiled separately — the any-hit as a
	// [[visible]] function with the frozen embedded signature, the intersection
	// with a spvReportIntersection flavor that calls it — and AIR-inlined at PSO
	// creation via MTLLinkedFunctions.privateFunctions (spike-proven:
	// tests; textual concatenation fails at PSO
	// creation). The pair-specific intersection function's handle is what such a
	// group embeds at offset 16 of its shader group handle. The stages' normal
	// conversions above remain: the same any-hit may also serve triangle groups,
	// and the same intersection stage may also serve groups without an any-hit.
	struct MVKRTEmbeddedAHPair { uint32_t isectStage, ahStage; uint32_t ahJobIdx, isectJobIdx; MVKMTLFunction isectFunc, ahFunc; };
	MVKSmallVector<MVKRTEmbeddedAHPair, 2> embeddedPairs;
	for (uint32_t groupIdx = 0; groupIdx < pCreateInfo->groupCount && !_rtSoftwareTraversal; groupIdx++) {
		const auto& group = pCreateInfo->pGroups[groupIdx];
		if (group.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR ||
			group.anyHitShader == VK_SHADER_UNUSED_KHR || group.intersectionShader == VK_SHADER_UNUSED_KHR ||
			group.anyHitShader >= stageCnt || group.intersectionShader >= stageCnt) { continue; }
		// Duplicate stages share their canonical's pair (and, below, its handle).
		uint32_t isectCanon = stageCanonical[group.intersectionShader];
		uint32_t ahCanon = stageCanonical[group.anyHitShader];
		bool havePair = false;
		for (auto& pair : embeddedPairs) {
			if (pair.isectStage == isectCanon && pair.ahStage == ahCanon) { havePair = true; break; }
		}
		if (havePair) { continue; }

		uint32_t ahJobIdx = (uint32_t)jobs.size();
		uint32_t isectJobIdx = ahJobIdx + 1;
		MVKRTEmbeddedAHPair pair = { isectCanon, ahCanon, ahJobIdx, isectJobIdx, {}, {} };
		std::string pairSuffix = std::to_string(pair.isectStage) + "_" + std::to_string(pair.ahStage);
		std::string embeddedAHName = "spvEmbeddedAH" + pairSuffix;
		jobs.push_back({pair.ahStage, spv::ExecutionModelAnyHitKHR,
						embeddedAHName, embeddedAHName, nullptr, {}, {}});
		jobs.push_back({pair.isectStage, spv::ExecutionModelIntersectionKHR,
						"spvRTStage" + pairSuffix, embeddedAHName, nullptr, {}, {}});
		embeddedPairs.push_back(pair);
	}

	// Convert and compile all jobs, concurrently where allowed. The SPIRV-Cross
	// conversion is pure CPU work (a fresh compiler instance per call over the module's
	// immutable SPIR-V), and the pipeline-cache lock covers only lookup/insert, so the
	// per-stage Metal compiles overlap across P-cores. Apps that promised external
	// synchronization of the pipeline cache
	// (VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT) get the serial path:
	// MoltenVK must not internally thread through such a cache.
	uint8_t pipelineImmMask = 0;
	uint8_t pipelineMutMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> unionMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> unionMutableReductionMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> warmRedMask = {};
	bool hasWarmBiasMask = false;
	bool hasWarmRedMask = false;
	uint64_t rtSpecKey = mvkStartPipelineLoweringKey(3u, _layout, /*forRayTracing=*/true);
	// Dedicated specialization key: preserves sampler-lowering `pipelineKey` byte-identically
	// while adding full non-sampler layout structure, push constants, and padding-free canonical
	// VkSpecializationInfo hashing so distinct RT pipelines cannot alias telemetry masks.
	uint64_t rtRaygenSpecKey = mvkStartPipelineLoweringKey(3u, _layout, /*forRayTracing=*/true);
	if (_layout) {
		mvkFnvMix64(rtRaygenSpecKey, _layout->getPushConstantsLength());
		mvkFnvMix64(rtRaygenSpecKey, _layout->stageUsesPushConstants(kMVKShaderStageCompute) ? 1ull : 0ull);
		mvkFnvMix64(rtRaygenSpecKey, _layout->hasPushDescriptor() ? (1ull + _layout->pushDescriptor()) : 0ull);
		const uint32_t setCnt = static_cast<uint32_t>(_layout->getDescriptorSetCount());
		for (uint32_t s = 0; s < setCnt && s < kMVKMaxDescriptorSetCount; s++) {
			const MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(s);
			if (!dsl) {
				mvkFnvMix64(rtRaygenSpecKey, 0ull);
				continue;
			}
			mvkFnvMix64(rtRaygenSpecKey, dsl->isPushDescriptorSetLayout() ? 1ull : 0ull);
			auto bndList = dsl->bindings();
			mvkFnvMix64(rtRaygenSpecKey, bndList.size());
			for (const auto& b : bndList) {
				mvkFnvMix64(rtRaygenSpecKey, b.binding);
				mvkFnvMix64(rtRaygenSpecKey, static_cast<uint32_t>(b.descriptorType));
				mvkFnvMix64(rtRaygenSpecKey, b.descriptorCount);
				mvkFnvMix64(rtRaygenSpecKey, b.stageFlags);
				mvkFnvMix64(rtRaygenSpecKey, b.flags);
			}
		}
	}
	mvkFnvMix64(rtSpecKey, jobs.size());
	mvkFnvMix64(rtRaygenSpecKey, jobs.size());
	for (size_t j = 0; j < jobs.size(); j++) {
		const auto& job = jobs[j];
		const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[job.stageIdx];
		mvkMixStageLoweringKey(rtSpecKey, static_cast<uint32_t>(j), stageModules[job.stageIdx],
		                       pSS->pName, pSS->flags, pSS->pSpecializationInfo);
		mvkFnvMix64(rtSpecKey, static_cast<uint32_t>(job.execModel));
		mvkFnvMixBytes(rtSpecKey, job.mslName.data(), job.mslName.size());
		mvkFnvMix64(rtSpecKey, job.embeddedAHName.size());
		if (!job.embeddedAHName.empty()) {
			mvkFnvMixBytes(rtSpecKey, job.embeddedAHName.data(), job.embeddedAHName.size());
		}

		// Canonical padding-free stage + specialization hash for rtRaygenSpecKey.
		MVKShaderModule* mod = stageModules[job.stageIdx];
		if (mod) {
			MVKShaderModuleKey smKey = mod->getKey();
			const char* entry = (pSS->pName && *pSS->pName) ? pSS->pName : "main";
			mvkFnvMix64(rtRaygenSpecKey, static_cast<uint32_t>(j));
			mvkFnvMix64(rtRaygenSpecKey, smKey.codeSize);
			mvkFnvMix64(rtRaygenSpecKey, smKey.codeHash);
			mvkFnvMixBytes(rtRaygenSpecKey, entry, strlen(entry));
			mvkFnvMix64(rtRaygenSpecKey, pSS->flags);
			const VkSpecializationInfo* pSpec = pSS->pSpecializationInfo;
			if (pSpec && pSpec->mapEntryCount > 0 && pSpec->pMapEntries) {
				MVKSmallVector<VkSpecializationMapEntry, 8> sortedEntries;
				sortedEntries.reserve(pSpec->mapEntryCount);
				for (uint32_t e = 0; e < pSpec->mapEntryCount; e++) {
					sortedEntries.push_back(pSpec->pMapEntries[e]);
				}
				std::sort(sortedEntries.begin(), sortedEntries.end(),
				          [](const VkSpecializationMapEntry& a, const VkSpecializationMapEntry& b) {
					          return a.constantID < b.constantID;
				          });
				mvkFnvMix64(rtRaygenSpecKey, sortedEntries.size());
				const char* rawData = static_cast<const char*>(pSpec->pData);
				for (const auto& me : sortedEntries) {
					mvkFnvMix64(rtRaygenSpecKey, me.constantID);
					mvkFnvMix64(rtRaygenSpecKey, me.size);
					if (rawData && me.size > 0 && me.offset <= pSpec->dataSize && me.size <= pSpec->dataSize - me.offset) {
						mvkFnvMixBytes(rtRaygenSpecKey, rawData + me.offset, me.size);
					}
				}
			} else {
				mvkFnvMix64(rtRaygenSpecKey, 0ull);
			}
		}
		mvkFnvMix64(rtRaygenSpecKey, static_cast<uint32_t>(job.execModel));
		mvkFnvMixBytes(rtRaygenSpecKey, job.mslName.data(), job.mslName.size());
		mvkFnvMix64(rtRaygenSpecKey, job.embeddedAHName.size());
		if (!job.embeddedAHName.empty()) {
			mvkFnvMixBytes(rtRaygenSpecKey, job.embeddedAHName.data(), job.embeddedAHName.size());
		}
	}
	const uint64_t rtSpecFlagBits =
		static_cast<uint64_t>(robustBufferAccess ? 1u : 0u) |
		(static_cast<uint64_t>(hasIntersectionFnStage ? 1u : 0u) << 1) |
		(static_cast<uint64_t>(hasIsectStage ? 1u : 0u) << 2) |
		(static_cast<uint64_t>(_rtSoftwareTraversal ? 1u : 0u) << 3) |
		(static_cast<uint64_t>(mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) ? 1u : 0u) << 4) |
		(static_cast<uint64_t>(mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_RAY_TRACING_SKIP_AABBS_BIT_KHR) ? 1u : 0u) << 5) |
		(static_cast<uint64_t>(_rtPlainTrianglePass ? 1u : 0u) << 6) |
		(static_cast<uint64_t>(usesApple10IFBMask64() ? 1u : 0u) << 7);
	mvkFnvMix64(rtSpecKey, maxRayPayloadSize);
	mvkFnvMix64(rtSpecKey, maxRayHitAttrSize);
	mvkFnvMix64(rtSpecKey, plainTraceFlagsMask);
	mvkFnvMix64(rtSpecKey, rtSpecFlagBits);
	rtSpecKey = mvkFinishPipelineLoweringKey(rtSpecKey);

	mvkFnvMix64(rtRaygenSpecKey, maxRayPayloadSize);
	mvkFnvMix64(rtRaygenSpecKey, maxRayHitAttrSize);
	mvkFnvMix64(rtRaygenSpecKey, plainTraceFlagsMask);
	mvkFnvMix64(rtRaygenSpecKey, rtSpecFlagBits);
	rtRaygenSpecKey = mvkFinishPipelineLoweringKey(rtRaygenSpecKey);

	uint64_t pipelineKey = canEmulate ? rtSpecKey : 0;
	if (canEmulate) {
		const uint8_t deviceMask = mvkEffectiveDeviceSamplerLoweringMask(_device);
		const bool tex1DAs2D = mvkCfg.texture1DAs2D;
		for (auto& job : jobs) {
			const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[job.stageIdx];
			MVKStageSamplerLoweringMasks m = _layout->computeStageSamplerLoweringMasks(
				stageModules[job.stageIdx], pSS->pName, job.execModel, tex1DAs2D, false, deviceMask);
			job.immutableMask = m.immutableMask;
			job.mutableMask = m.mutableMask;
			pipelineImmMask |= m.immutableMask;
			pipelineMutMask |= m.mutableMask;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				job.mutableLodBiasMask[s] = m.mutableLodBiasMask[s];
				job.mutableReductionMask[s] = m.mutableReductionMask[s];
				unionMutableLodBiasMask[s] |= m.mutableLodBiasMask[s];
				unionMutableReductionMask[s] |= m.mutableReductionMask[s];
			}
		}
		hasWarmBiasMask = (_pipelineCache && _pipelineCache->getPipelineLodBiasMask(pipelineKey, warmBiasMask));
		hasWarmRedMask = (_pipelineCache && _pipelineCache->getPipelineReductionMask(pipelineKey, warmRedMask));
	}
	MVKPipelineLoweringPlan plan;
	if (canEmulate) {
		const auto* effWarmBias = hasWarmBiasMask ? &warmBiasMask
		    : (((pipelineMutMask & kMVKSamplerLowerLodBias) != 0) ? &unionMutableLodBiasMask : nullptr);
		// Cold RT preserves upfront per-stage active lod-bias descriptors (`rt_lazy_twins == 0`),
		// while reduction lowering stays lazy until a warm cache records observed reduction bindings.
		plan = mvkComputePipelineLoweringPlan(
			pipelineImmMask, pipelineMutMask,
			unionMutableLodBiasMask, effWarmBias != nullptr, effWarmBias ? *effWarmBias : warmBiasMask,
			unionMutableReductionMask, hasWarmRedMask, warmRedMask);
	}

	const std::array<uint64_t, kMVKMaxDescriptorSetCount>* pPrimaryBiasMask =
		canEmulate ? &plan.primaryLodBiasMask : nullptr;
	const std::array<uint64_t, kMVKMaxDescriptorSetCount>* pPrimaryRedMask =
		canEmulate ? &plan.primaryReductionMask : nullptr;
	size_t jobCnt = jobs.size();
	bool parallelizeJobs = (jobCnt > 1) && !(_pipelineCache && _pipelineCache->isExternallySynchronized());

	// Partition canonical jobs into visible stages (RayGen/Miss/ClosestHit/Callable)
	// and traversal stages (AnyHit/Intersection + embedded pairs).
	MVKSmallVector<size_t, 16> visibleJobIndices;
	MVKSmallVector<size_t, 16> traversalJobIndices;
	MVKSmallVector<size_t, 8> raygenJobIndices;
	MVKSmallVector<size_t, 4> missJobIndices;
	MVKSmallVector<size_t, 8> chitJobIndices;
	MVKSmallVector<size_t, 8> callableJobIndices;
	visibleJobIndices.reserve(stageJobCnt);
	uint64_t validRaygenMask = 0;
	bool allRaygenTableIdxUnder64 = true;
	for (size_t j = 0; j < jobCnt; j++) {
		if (j < stageJobCnt &&
		    (jobs[j].execModel == spv::ExecutionModelRayGenerationKHR ||
		     jobs[j].execModel == spv::ExecutionModelMissKHR ||
		     jobs[j].execModel == spv::ExecutionModelClosestHitKHR ||
		     jobs[j].execModel == spv::ExecutionModelCallableKHR)) {
			visibleJobIndices.push_back(j);
			if (jobs[j].execModel == spv::ExecutionModelRayGenerationKHR) {
				raygenJobIndices.push_back(j);
				uint32_t tblIdx = stageTableIndex[jobs[j].stageIdx];
				if (tblIdx < 64u) { validRaygenMask |= (1ull << tblIdx); }
				else { allRaygenTableIdxUnder64 = false; }
			} else if (jobs[j].execModel == spv::ExecutionModelMissKHR) {
				missJobIndices.push_back(j);
			} else if (jobs[j].execModel == spv::ExecutionModelClosestHitKHR) {
				chitJobIndices.push_back(j);
			} else {
				callableJobIndices.push_back(j);
			}
		} else {
			traversalJobIndices.push_back(j);
		}
	}

	bool canInlineVisible = false;
	bool isMonolithic = false;
	bool isHybrid = false;
	bool inlineMiss = false;
	uint64_t hotRaygenMask = 0;
	uint64_t chitCanonicalSPIRVWords = 0;
	uint64_t missCanonicalSPIRVWords = 0;
	uint64_t callableCanonicalSPIRVWords = 0;
	std::vector<size_t> jobSPIRVWords(jobCnt, 0);
	if (!_rtSoftwareTraversal &&
		!_anyNonRaygenTrace && !_anyCallableReachesCallable &&
		!visibleJobIndices.empty() && visibleJobIndices.size() <= 128 &&
		!mvkRTPipeTestNoMonolithic() && !mvkRTPipeTestConservativeStack()) {
		uint64_t totalCanonicalSPIRVWords = 0;
		MVKSmallVector<MVKShaderModuleKey, 16> seenMonoModuleKeys;
		struct MVKChitSpecKey {
			MVKShaderModuleKey modKey;
			uint64_t specHash;
			bool operator==(const MVKChitSpecKey& o) const {
				return modKey == o.modKey && specHash == o.specHash;
			}
		};
		MVKSmallVector<MVKChitSpecKey, 16> seenChitModuleKeys;
		MVKSmallVector<MVKChitSpecKey, 16> seenMissModuleKeys;
		MVKSmallVector<MVKChitSpecKey, 16> seenCallableModuleKeys;
		bool monoBlocked = false;
		const char* substDirEnv = getenv("MVK_CONFIG_SHADER_SUBST_DIR");
		bool checkSubst = (substDirEnv && *substDirEnv);
		for (size_t j : visibleJobIndices) {
			MVKShaderModule* mod = stageModules[jobs[j].stageIdx];
			if (!mod || mod->hasDirectMSLLibrary()) {
				monoBlocked = true;
				break;
			}
			const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[jobs[j].stageIdx];
			if (pSS->pSpecializationInfo) {
				const VkSpecializationInfo& si = *pSS->pSpecializationInfo;
				for (uint32_t entryIdx = 0; entryIdx < si.mapEntryCount; entryIdx++) {
					const VkSpecializationMapEntry& me = si.pMapEntries[entryIdx];
					if (me.size == 0 || me.size > 4 || (uint64_t)me.offset + me.size > si.dataSize) {
						monoBlocked = true;
						break;
					}
				}
				if (monoBlocked) { break; }
			}
			MVKShaderModuleKey modKey = mod->getKey();
			bool seenMod = false;
			for (const auto& prevKey : seenMonoModuleKeys) {
				if (prevKey == modKey) { seenMod = true; break; }
			}
			MVKChitSpecKey chitKey = { modKey, 0ull };
			bool seenChitMod = false;
			bool seenMissMod = false;
			bool seenCallableMod = false;
			if (jobs[j].execModel == spv::ExecutionModelClosestHitKHR ||
			    jobs[j].execModel == spv::ExecutionModelMissKHR ||
			    jobs[j].execModel == spv::ExecutionModelCallableKHR) {
				uint64_t specHash = 14695981039346656037ULL;
				mvkMixStageLoweringKey(specHash, 0u, mod, pSS->pName, 0u, pSS->pSpecializationInfo);
				chitKey.specHash = specHash;
				auto& seenVec = (jobs[j].execModel == spv::ExecutionModelClosestHitKHR) ? seenChitModuleKeys
				              : (jobs[j].execModel == spv::ExecutionModelMissKHR) ? seenMissModuleKeys
				              : seenCallableModuleKeys;
				for (const auto& prevKey : seenVec) {
					if (prevKey == chitKey) {
						if (jobs[j].execModel == spv::ExecutionModelClosestHitKHR) { seenChitMod = true; }
						else if (jobs[j].execModel == spv::ExecutionModelMissKHR) { seenMissMod = true; }
						else { seenCallableMod = true; }
						break;
					}
				}
			}
			{
				MVKScopedModuleSPIRV spvHolder(mod);
				if (spvHolder.get().empty()) {
					monoBlocked = true;
					break;
				}
				const size_t spvWords = spvHolder.get().size();
				jobSPIRVWords[j] = spvWords;
				if (!seenMod) {
					seenMonoModuleKeys.push_back(modKey);
					totalCanonicalSPIRVWords += spvWords;
					if (totalCanonicalSPIRVWords > 4194304u) {
						monoBlocked = true;
						break;
					}
				}
				if (jobs[j].execModel == spv::ExecutionModelClosestHitKHR && !seenChitMod) {
					seenChitModuleKeys.push_back(chitKey);
					chitCanonicalSPIRVWords += spvWords;
				} else if (jobs[j].execModel == spv::ExecutionModelMissKHR && !seenMissMod) {
					seenMissModuleKeys.push_back(chitKey);
					missCanonicalSPIRVWords += spvWords;
				} else if (jobs[j].execModel == spv::ExecutionModelCallableKHR && !seenCallableMod) {
					seenCallableModuleKeys.push_back(chitKey);
					callableCanonicalSPIRVWords += spvWords;
				}
			}
			if (checkSubst) {
				uint8_t jobMask = (jobs[j].immutableMask | jobs[j].mutableMask) & plan.primaryMask;
				uint8_t effMask = mvkComputeEffectiveRTJobMask(
					jobs[j].immutableMask, jobMask,
					jobs[j].mutableLodBiasMask, pPrimaryBiasMask,
					jobs[j].mutableReductionMask, pPrimaryRedMask);
				SPIRVToMSLConversionConfiguration probeCfg;
				initRTStageConversionConfig(probeCfg,
											pSS->pName ? pSS->pName : "main",
											jobs[j].execModel, jobs[j].mslName, jobs[j].embeddedAHName,
											robustBufferAccess, hasIntersectionFnStage, hasIsectStage,
											maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask,
											effMask, pPrimaryBiasMask, pPrimaryRedMask);
				mod->prepareShaderConfig(&probeCfg, pSS->pSpecializationInfo);
				std::string substPath;
				if (mod->checkShaderSubstitute(&probeCfg, substPath)) {
					monoBlocked = true;
					break;
				}
				probeCfg.options.mslOptions.rt_monolithic_stage = true;
				if (mod->checkShaderSubstitute(&probeCfg, substPath)) {
					monoBlocked = true;
					break;
				}
			}
		}
		canInlineVisible = !monoBlocked;
	}

	// 3-Tier Structural RT Lowering:
	//   Tier 1: Full monolithic (+ per-CHIT / per-Callable noinline outlining) when raygenCount == 1 &&
	//           _totalRaygenTraceCalls <= 64u && _totalCallableCalls <= 64u && (chitWords + callableWords) <= 65536u.
	//   Tier 2: Single-PSO hot-RayGen inlined Hybrid + VFT fallback (non-callable only; static single-RayGen
	//           large-CHIT, or warm-cache multi-RayGen with 1 <= popcount(activeMask) <= kMVKMaxInlinedHotRaygens).
	//   Tier 3: Pure VFT + 1-thread GPU heavy-RayGen telemetry into VkPipelineCache & Darwin store.
	bool permanentlyDespecialized = false;
	if (canInlineVisible && raygenJobIndices.size() == 1 &&
		_totalRaygenTraceCalls <= 64u && _totalCallableCalls <= 64u &&
		(chitCanonicalSPIRVWords + callableCanonicalSPIRVWords) <= 65536u) {
		isMonolithic = true;
	} else if (canInlineVisible && !hasCallableStage && !_anyStageReachesCallable &&
			   !mvkRTPipeTestNoHybrid() && allRaygenTableIdxUnder64) {
		if (raygenJobIndices.size() == 1 && _totalRaygenTraceCalls <= 64u && validRaygenMask != 0) {
			isHybrid = true;
			hotRaygenMask = validRaygenMask;
		} else if (raygenJobIndices.size() > 1 && rtRaygenSpecKey != 0) {
			uint64_t warmMask = 0;
			bool haveWarmMask = (_pipelineCache && _pipelineCache->getPipelineActive2DRaygenMask(rtRaygenSpecKey, warmMask));
			uint64_t persistentMask = 0;
			if (_device && _device->getPersistentActive2DRaygenMask(rtRaygenSpecKey, persistentMask)) {
				warmMask |= persistentMask;
				haveWarmMask = true;
			}
			if (haveWarmMask) {
				uint64_t candMask = warmMask & validRaygenMask;
				uint32_t hotCnt = static_cast<uint32_t>(__builtin_popcountll(candMask));
				if (hotCnt > kMVKMaxInlinedHotRaygens) {
					permanentlyDespecialized = true;
				} else if (hotCnt >= 1u) {
					uint64_t hotTraceCalls = 0;
					uint64_t hotWords = 0;
					for (size_t j : raygenJobIndices) {
						uint32_t tblIdx = stageTableIndex[jobs[j].stageIdx];
						if (tblIdx < 64u && (candMask & (1ull << tblIdx)) != 0) {
							uint32_t tc = stageTraceCalls[jobs[j].stageIdx];
							hotTraceCalls = (tc == UINT32_MAX || hotTraceCalls > 16ull) ? 17ull : (hotTraceCalls + tc);
							hotWords += jobSPIRVWords[j];
						}
					}
					if (hotTraceCalls <= 16ull && hotWords <= 131072ull) {
						isHybrid = true;
						hotRaygenMask = candMask;
					} else {
						permanentlyDespecialized = true;
					}
				}
			}
		}
		if (isHybrid && !_pipelineCache && shouldFailOnPipelineCompileRequired()) {
			// Without a VkPipelineCache, a Tier-2 Hybrid kernel is never cached across calls;
			// fall back up front to Tier-3 VFT so warm VkShaderModules succeed without compiling.
			isHybrid = false;
			inlineMiss = false;
			hotRaygenMask = 0;
		}
		if (isHybrid) {
			inlineMiss = (missJobIndices.size() <= 2 && missCanonicalSPIRVWords <= 16384u);
		}
	}

	if (isMonolithic) {
		auto satAddU32 = [](uint32_t a, uint32_t b) -> uint32_t {
			return (a > UINT32_MAX - b) ? UINT32_MAX : (a + b);
		};
		auto satMulU32 = [](uint32_t a, uint32_t b) -> uint32_t {
			if (a == 0u || b == 0u) { return 0u; }
			return (a > UINT32_MAX / b) ? UINT32_MAX : (a * b);
		};
		const bool outlineChitDispatch = _rtHasClosestHitStage && (_nonSkipChitRaygenTraceCalls > 2u);
		const uint32_t missAmp = satMulU32(_missCallableCalls, std::max(1u, _totalRaygenTraceCalls));
		const uint32_t chitAmp = satMulU32(_chitCallableCalls, outlineChitDispatch ? 1u : std::max(1u, _nonSkipChitRaygenTraceCalls));
		const uint32_t effectiveCallableCallSites = satAddU32(_raygenCallableCalls, satAddU32(missAmp, chitAmp));
		const bool outlineCallableDispatch = hasCallableStage && (effectiveCallableCallSites > 2u);
		const bool wantPerCallableOutline = hasCallableStage && (callableJobIndices.size() > 1) &&
		                                    (outlineCallableDispatch || callableCanonicalSPIRVWords > 4096u);
		const bool wantLazy = canEmulate && (plan.needTwinC13 || plan.needTwinC13Wide || plan.needTwinRed || plan.needTwinRedWide);
		const bool failOnCompile = shouldFailOnPipelineCompileRequired();
		uint8_t effectivePipelineMask = plan.primaryMask;
		std::array<uint64_t, kMVKMaxDescriptorSetCount> effectiveBiasMask =
			canEmulate ? plan.primaryLodBiasMask : std::array<uint64_t, kMVKMaxDescriptorSetCount>{};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> effectiveRedMask =
			canEmulate ? plan.primaryReductionMask : std::array<uint64_t, kMVKMaxDescriptorSetCount>{};

		std::vector<uint8_t> isVisibleJob(jobCnt, 0);
		for (size_t j : visibleJobIndices) { isVisibleJob[j] = 1; }

		const std::array<uint64_t, kMVKMaxDescriptorSetCount> zeroSamplerMask = {};
		const auto& twinBaseBiasMask = hasWarmBiasMask ? warmBiasMask : zeroSamplerMask;
		std::vector<uint8_t> jobNeedsRetain(jobCnt, 0);
		MVKScopedLazyModuleRetainList retainedMods;
		std::vector<size_t> jobRetainIdx(jobCnt, SIZE_MAX);
		auto retainMonoJobs = [&]() -> bool {
			for (size_t j = 0; j < jobCnt; j++) {
				if (!jobNeedsRetain[j]) { continue; }
				if (!retainedMods.retainModule(stageModules[jobs[j].stageIdx])) {
					retainedMods.releaseAll();
					std::fill(jobRetainIdx.begin(), jobRetainIdx.end(), SIZE_MAX);
					return false;
				}
				jobRetainIdx[j] = retainedMods.size() - 1;
			}
			return true;
		};
		bool capFallback = false;
		if (wantLazy) {
			for (size_t j = 0; j < jobCnt; j++) {
				bool needRetain = (isVisibleJob[j] != 0);
				if (!needRetain) {
					bool mayDifferBias = (((jobs[j].immutableMask | jobs[j].mutableMask) & kMVKSamplerLowerLodBias) != 0) &&
					                     (plan.needTwinC13 || plan.needTwinC13Wide ||
					                      ((plan.needTwinRed || plan.needTwinRedWide) && !mvkCoversSamplerMask(unionMutableLodBiasMask, twinBaseBiasMask)));
					bool mayDifferRed  = (((jobs[j].immutableMask | jobs[j].mutableMask) & kMVKSamplerLowerReduction) != 0) &&
					                     (plan.needTwinRed || plan.needTwinRedWide ||
					                      ((plan.needTwinC13 || plan.needTwinC13Wide) && !mvkCoversSamplerMask(unionMutableReductionMask, plan.primaryReductionMask)));
					uint8_t missingJobMut = jobs[j].mutableMask & ~plan.primaryMask;
					needRetain = (missingJobMut != 0 || mayDifferBias || mayDifferRed);
				}
				if (needRetain) { jobNeedsRetain[j] = 1; }
			}
			if (!failOnCompile) {
				if (!retainMonoJobs()) { capFallback = true; }
			} else {
				for (size_t j = 0; j < jobCnt; j++) {
					if (!jobNeedsRetain[j]) { continue; }
					if (mvkModuleNeedsCapFallbackUnderFailOnCompile(_device, stageModules[jobs[j].stageIdx])) {
						capFallback = true;
						break;
					}
				}
			}
			if (capFallback) {
				effectivePipelineMask = pipelineImmMask | pipelineMutMask;
				effectiveBiasMask = unionMutableLodBiasMask;
				effectiveRedMask = unionMutableReductionMask;
			}
		}

		_primaryLoweringMask = effectivePipelineMask;
		_primaryLodBiasMask = effectiveBiasMask;
		_primaryReductionMask = effectiveRedMask;

		const auto* pMonoBias = canEmulate ? &effectiveBiasMask : nullptr;
		const auto* pMonoRed = canEmulate ? &effectiveRedMask : nullptr;

		MVKSmallVector<MVKMonolithicRTJobDesc, 8> monoJobs;
		monoJobs.resize(visibleJobIndices.size());
		for (size_t mi = 0; mi < visibleJobIndices.size(); mi++) {
			const auto& src = jobs[visibleJobIndices[mi]];
			const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[src.stageIdx];
			auto& dst = monoJobs[mi];
			dst.module = stageModules[src.stageIdx];
			dst.stageIdx = src.stageIdx;
			dst.execModel = src.execModel;
			dst.entryPointName = pSS->pName ? pSS->pName : "main";
			dst.mslName = src.mslName;
			dst.pSpecInfo = pSS->pSpecializationInfo;
			uint8_t jobMask = (src.immutableMask | src.mutableMask) & effectivePipelineMask;
			uint8_t effJobMask = mvkComputeEffectiveRTJobMask(
				src.immutableMask, jobMask,
				src.mutableLodBiasMask, pMonoBias,
				src.mutableReductionMask, pMonoRed);
			initRTStageConversionConfig(dst.config, dst.entryPointName, dst.execModel, dst.mslName, "",
			                            robustBufferAccess, hasIntersectionFnStage, hasIsectStage,
			                            maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask,
			                            effJobMask, pMonoBias, pMonoRed);
			dst.config.options.mslOptions.rt_monolithic_stage = true;
			dst.module->prepareShaderConfig(&dst.config, dst.pSpecInfo);
			mvkApplyMonolithicSpecConstants(dst.module, dst.config, dst.pSpecInfo);
		}

		SPIRVToMSLConversionConfiguration monoConfig;
		initRTStageConversionConfig(monoConfig, "spvRTScheduler", spv::ExecutionModelGLCompute, "spvRTScheduler", "",
		                            robustBufferAccess, hasIntersectionFnStage, hasIsectStage,
		                            maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask,
		                            effectivePipelineMask, pMonoBias, pMonoRed);
		monoConfig.options.mslOptions.rt_monolithic_stage = true;
		if (!monoJobs.empty()) {
			monoConfig.options.mslOptions.memory_model_fences = monoJobs[0].config.options.mslOptions.memory_model_fences;
		}
		bool anyMonoRed = false;
		bool anyMonoBias = false;
		bool anyMonoSW = false;
		for (const auto& mj : monoJobs) {
			anyMonoSW |= mj.config.options.rtSoftwareTraversal;
			if (!mj.config.options.rtEmbeddedAnyHitName.empty() && monoConfig.options.rtEmbeddedAnyHitName.empty()) {
				monoConfig.options.rtEmbeddedAnyHitName = mj.config.options.rtEmbeddedAnyHitName;
			}
			for (uint32_t dsIdx : mj.config.discreteDescriptorSets) {
				if (std::find(monoConfig.discreteDescriptorSets.begin(),
				              monoConfig.discreteDescriptorSets.end(), dsIdx) == monoConfig.discreteDescriptorSets.end()) {
					monoConfig.discreteDescriptorSets.push_back(dsIdx);
				}
			}
			for (const auto& db : mj.config.dynamicBufferDescriptors) {
				if (db.stage != mj.execModel) { continue; }
				mvk::DescriptorBinding dbCopy = db;
				dbCopy.stage = spv::ExecutionModelGLCompute;
				bool exists = false;
				for (const auto& prev : monoConfig.dynamicBufferDescriptors) {
					if (prev.matches(dbCopy)) { exists = true; break; }
				}
				if (!exists) { monoConfig.dynamicBufferDescriptors.push_back(dbCopy); }
			}
			for (const auto& rb : mj.config.resourceBindings) {
				if (rb.resourceBinding.stage != mj.execModel) { continue; }
				mvk::MSLResourceBinding rbCopy = rb;
				rbCopy.resourceBinding.stage = spv::ExecutionModelGLCompute;
				rbCopy.outIsUsedByShader = false;
				bool exists = false;
				for (const auto& prev : monoConfig.resourceBindings) {
					if (prev.matches(rbCopy)) { exists = true; break; }
				}
				if (!exists) { monoConfig.resourceBindings.push_back(rbCopy); }
			}
			for (const auto& sr : mj.config.samplerRecordDescriptors) {
				if (sr.stage != mj.execModel) { continue; }
				mvk::SamplerRecordDescriptor srCopy = sr;
				srCopy.stage = spv::ExecutionModelGLCompute;
				bool exists = false;
				for (const auto& prev : monoConfig.samplerRecordDescriptors) {
					if (prev.matches(srCopy)) { exists = true; break; }
				}
				if (!exists) { monoConfig.samplerRecordDescriptors.push_back(srCopy); }
			}
			anyMonoRed |= mj.config.options.mslOptions.emulate_sampler_reduction;
			anyMonoBias |= mj.config.options.mslOptions.emulate_sampler_lod_bias;
		}
		monoConfig.options.rtSoftwareTraversal = anyMonoSW;
		if (!monoConfig.samplerRecordDescriptors.empty()) {
			monoConfig.options.mslOptions.emulate_sampler_reduction = anyMonoRed;
			monoConfig.options.mslOptions.emulate_sampler_lod_bias = anyMonoBias;
			monoConfig.options.mslOptions.sampler_records_per_stage_buffer = true;
		}
		for (auto& rb : monoConfig.resourceBindings) {
			if (rb.resourceBinding.stage == spv::ExecutionModelGLCompute) {
				rb.outIsUsedByShader = true;
			}
		}

		MVKShaderModuleKey monolithicKey = mvkComputeMonolithicRTKey(
			monoJobs, stageTableIndex, stageCanonical, stageJobIdx, stageCnt, monoConfig,
			_rtHasClosestHitStage, _rtNeedsWorldSpaceData,
			maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask, robustBufferAccess,
			mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
			hasIntersectionFnStage, hasIsectStage, outlineChitDispatch, mvkRTPipeTestNoChitOutline(),
			outlineCallableDispatch, wantPerCallableOutline, _anyStageReachesCallable);

		const char* dumpDir = mvkShaderDumpDir();
		std::string dumpedMonoMSL;
		uint32_t badStageIdx = 0;
		const char* badBufName = nullptr;
		const bool parallelizeMono = (monoJobs.size() > 1) && !(_pipelineCache && _pipelineCache->isExternallySynchronized());
		auto buildMonoMSL = [&](SPIRVToMSLConversionResult& outRes) -> bool {
			return mvkBuildMonolithicRTMsl(monoJobs, stageTableIndex, parallelizeMono,
			                               mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
			                               outlineChitDispatch, mvkRTPipeTestNoChitOutline(),
			                               outlineCallableDispatch, wantPerCallableOutline, _anyStageReachesCallable,
			                               outRes, badStageIdx, badBufName);
		};

		VkPipelineCreationFeedback monoFB = {};
		uint64_t monoStart = pFeedbackInfo ? mvkGetTimestamp() : 0;
		MVKMTLFunction monoFunc = MVKMTLFunctionNull;
		if (_pipelineCache) {
			monoFunc = _pipelineCache->getMonolithicRTFunction(
				monolithicKey, &monoConfig, buildMonoMSL, this,
				pFeedbackInfo ? &monoFB : nullptr, monoStart,
				(dumpDir && *dumpDir) ? &dumpedMonoMSL : nullptr);
		} else if (!failOnCompile) {
			SPIRVToMSLConversionResult monoResult;
			if (buildMonoMSL(monoResult)) {
				if (dumpDir && *dumpDir) { dumpedMonoMSL = monoResult.msl; }
				MVKShaderLibrary* localLib = new MVKShaderLibrary(this, monoResult);
				monoFunc = localLib->getMTLFunction(nullptr, pFeedbackInfo ? &monoFB : nullptr, nullptr, nullptr);
				localLib->destroy();
			}
		}

		if (dumpDir && *dumpDir && !dumpedMonoMSL.empty()) {
			mvkDumpMonolithicRTMsl(monolithicKey, dumpedMonoMSL);
		}

		if (badBufName != nullptr) {
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "vkCreateRayTracingPipelinesKHR(): Stage %u requires an implicit %s buffer, which is not supported in ray tracing stages on this implementation.",
											   badStageIdx, badBufName));
			return false;
		}
		if (!monoFunc.getMTLFunction()) {
			if (failOnCompile) {
				setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
			} else {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Monolithic ray tracing kernel could not be compiled. See previous logged error."));
			}
			return false;
		}

		// Compile traversal-time intersection functions (AnyHit / Intersection / embedded pairs)
		// for hardware intersection function table linking alongside the monolithic visible compute kernel.
		if (hasIntersectionFnStage) {
			const bool parallelizeTrav = (traversalJobIndices.size() > 1) && !(_pipelineCache && _pipelineCache->isExternallySynchronized());
			if (parallelizeTrav) {
				MVKRTConversionJob* pJobs = jobs.data();
				const size_t* pTravIdx = traversalJobIndices.data();
				dispatch_apply(traversalJobIndices.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
					size_t j = pTravIdx[ti];
					uint8_t jobMask = (pJobs[j].immutableMask | pJobs[j].mutableMask) & effectivePipelineMask;
					@autoreleasepool { convertJob(pJobs[j], jobMask, pMonoBias, pMonoRed); }
				});
			} else {
				for (size_t j : traversalJobIndices) {
					uint8_t jobMask = (jobs[j].immutableMask | jobs[j].mutableMask) & effectivePipelineMask;
					convertJob(jobs[j], jobMask, pMonoBias, pMonoRed);
				}
			}

			for (size_t j : traversalJobIndices) {
				auto& job = jobs[j];
				if ( !job.func.getMTLFunction() ) {
					if (failOnCompile) {
						setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
					} else {
						setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
														   "vkCreateRayTracingPipelinesKHR(): Stage %u shader function could not be compiled into pipeline. See previous logged error.", job.stageIdx));
					}
					return false;
				}
				const auto& funcRslts = job.func.shaderConversionResults;
				const bool forbidDynOffset = mvkRTPipeTestNoDynamicOffsets();
				if (funcRslts.needsSwizzleBuffer || funcRslts.needsBufferSizeBuffer || (forbidDynOffset && funcRslts.needsDynamicOffsetBuffer)) {
					setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
													   "vkCreateRayTracingPipelinesKHR(): Stage %u requires an implicit %s buffer, which is not supported in ray tracing stages on this implementation.",
													   job.stageIdx, funcRslts.needsSwizzleBuffer ? "swizzle" : funcRslts.needsBufferSizeBuffer ? "buffer-size" : "dynamic-offset"));
					return false;
				}
			}

			for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
				VkShaderStageFlagBits st = pCreateInfo->pStages[stageIdx].stage;
				if (st == VK_SHADER_STAGE_ANY_HIT_BIT_KHR || st == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) {
					stageFuncs[stageIdx] = jobs[stageJobIdx[stageIdx]].func;
				}
			}
			size_t pairJobIdx = stageJobCnt;
			for (auto& pair : embeddedPairs) {
				pair.ahFunc = jobs[pairJobIdx++].func;
				pair.isectFunc = jobs[pairJobIdx++].func;
			}
		}

		// Populate pendingLazyState (and post-hit retain under FAIL_ON_PIPELINE_COMPILE_REQUIRED)
		// strictly AFTER primary monolithic + traversal lookup succeed and strictly BEFORE allocating
		// MTLComputePipelineDescriptor / _mtlPipelineState.
		std::unique_ptr<MVKRayTracingSamplerLoweringState> pendingLazyState;
		if (wantLazy) {
			if (!capFallback) {
				if (failOnCompile && !retainMonoJobs()) {
					if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks) {
						for (uint32_t s = 0; s < stageCnt && s < pFeedbackInfo->pipelineStageCreationFeedbackCount; s++) {
							pFeedbackInfo->pPipelineStageCreationFeedbacks[s].flags = 0;
							pFeedbackInfo->pPipelineStageCreationFeedbacks[s].duration = 0;
						}
					}
					setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
					return false;
				}
				pendingLazyState = std::make_unique<MVKRayTracingSamplerLoweringState>();
				pendingLazyState->mtlDevice = [getMTLDevice() retain];
				pendingLazyState->isMonolithic = true;
				pendingLazyState->outlineChitDispatch = outlineChitDispatch;
				pendingLazyState->outlineCallableDispatch = outlineCallableDispatch;
				pendingLazyState->wantPerCallableOutline = wantPerCallableOutline;
				pendingLazyState->anyStageReachesCallable = _anyStageReachesCallable;
				pendingLazyState->rtHasClosestHitStage = _rtHasClosestHitStage;
				pendingLazyState->rtNeedsWorldSpaceData = _rtNeedsWorldSpaceData;
				pendingLazyState->usedMutableLodBiasMask = unionMutableLodBiasMask;
				pendingLazyState->usedMutableReductionMask = unionMutableReductionMask;
				pendingLazyState->warmLodBiasMask = twinBaseBiasMask;
				for (uint32_t s = 0; s < _descriptorSetCount && s < kMVKMaxDescriptorSetCount; s++) {
					const MVKDescriptorSetLayout* dsl = _layout->getEffectiveDescriptorSetLayout(s, /*forRayTracing=*/true);
					pendingLazyState->dslSamplerHashes[s] = dsl ? dsl->samplerLayoutHash() : 0ull;
				}
				pendingLazyState->pipelineLoweringKey = pipelineKey;
				pendingLazyState->livePipelineCache = _pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
				pendingLazyState->jobs.resize(jobCnt);
				for (size_t j = 0; j < jobCnt; j++) {
					const auto& src = jobs[j];
					const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[src.stageIdx];
					auto& dst = pendingLazyState->jobs[j];
					dst.stageIdx = src.stageIdx;
					dst.execModel = src.execModel;
					dst.entryPointName = pSS->pName ? pSS->pName : "main";
					dst.mslName = src.mslName;
					dst.embeddedAHName = src.embeddedAHName;
					dst.immutableMask = src.immutableMask;
					dst.mutableMask = src.mutableMask;
					dst.mutableLodBiasMask = src.mutableLodBiasMask;
					dst.mutableReductionMask = src.mutableReductionMask;
					dst.isVisibleMonoJob = (isVisibleJob[j] != 0);
					if (jobRetainIdx[j] != SIZE_MAX) {
						if (const VkSpecializationInfo* sp = pSS->pSpecializationInfo) {
							dst.hasSpecInfo = true;
							if (sp->mapEntryCount && sp->pMapEntries) {
								dst.specEntries.assign(sp->pMapEntries, sp->pMapEntries + sp->mapEntryCount);
							}
							if (sp->dataSize && sp->pData) {
								const char* bytes = static_cast<const char*>(sp->pData);
								dst.specData.assign(bytes, bytes + sp->dataSize);
							}
						}
					}
				}
				if (hasIntersectionFnStage) {
					for (size_t j : traversalJobIndices) {
						pendingLazyState->jobs[j].primaryNeedsSamplerRecordsBuffer = jobs[j].func.shaderConversionResults.needsSamplerRecordsBuffer;
						pendingLazyState->jobs[j].primaryMTLFunction = [jobs[j].func.getMTLFunction() retain];
					}
				}
				pendingLazyState->stageJobIdx.assign(stageJobIdx.begin(), stageJobIdx.end());
				pendingLazyState->stageBits.resize(stageCnt);
				for (uint32_t s = 0; s < stageCnt; s++) {
					pendingLazyState->stageBits[s] = pCreateInfo->pStages[s].stage;
				}
				pendingLazyState->stageCanonical.assign(stageCanonical.begin(), stageCanonical.end());
				pendingLazyState->stageTableIndex.assign(stageTableIndex.begin(), stageTableIndex.end());
				for (const auto& pair : embeddedPairs) {
					pendingLazyState->embeddedPairs.push_back({pair.ahJobIdx, pair.isectJobIdx});
				}
				pendingLazyState->visibleFnCnt = visibleFnCnt;
				pendingLazyState->maxRayPayloadSize = maxRayPayloadSize;
				pendingLazyState->maxRayHitAttrSize = maxRayHitAttrSize;
				pendingLazyState->plainTraceFlagsMask = plainTraceFlagsMask;
				pendingLazyState->hasIntersectionFnStage = hasIntersectionFnStage;
				pendingLazyState->hasIsectStage = hasIsectStage;
				pendingLazyState->robustBufferAccess = robustBufferAccess;
				pendingLazyState->slots[0].needed.store(plan.needTwinC13, std::memory_order_release);
				pendingLazyState->slots[0].loweringMask = plan.twinC13Mask;
				pendingLazyState->slots[1].needed.store(plan.needTwinC13Wide, std::memory_order_release);
				pendingLazyState->slots[1].loweringMask = plan.twinC13WideMask;
				pendingLazyState->slots[2].needed.store(plan.needTwinRed, std::memory_order_release);
				pendingLazyState->slots[2].loweringMask = plan.twinRedMask;
				pendingLazyState->slots[3].needed.store(plan.needTwinRedWide, std::memory_order_release);
				pendingLazyState->slots[3].loweringMask = plan.twinRedWideMask;
				pendingLazyState->pendingModuleSlotsMask = (plan.needTwinC13 ? 1u : 0u) |
				                                           (plan.needTwinC13Wide ? 2u : 0u) |
				                                           (plan.needTwinRed ? 4u : 0u) |
				                                           (plan.needTwinRedWide ? 8u : 0u);
				for (size_t j = 0; j < jobCnt; j++) {
					if (jobRetainIdx[j] != SIZE_MAX) {
						pendingLazyState->jobs[j].retainedModule = retainedMods.detach(jobRetainIdx[j]);
					}
				}
			} else {
				mvkRecordCapFallbackPipelineSamplerMasks(_device, _pipelineCache, pipelineKey, pipelineMutMask,
				                                         unionMutableLodBiasMask, unionMutableReductionMask);
			}
		}

		if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t s = 0; s < stageCnt && s < pFeedbackInfo->pipelineStageCreationFeedbackCount; s++) {
				VkShaderStageFlagBits st = pCreateInfo->pStages[s].stage;
				if (st == VK_SHADER_STAGE_ANY_HIT_BIT_KHR || st == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) {
					if (stageCanonical[s] != s && stageCanonical[s] < pFeedbackInfo->pipelineStageCreationFeedbackCount) {
						pFeedbackInfo->pPipelineStageCreationFeedbacks[s] =
							pFeedbackInfo->pPipelineStageCreationFeedbacks[stageCanonical[s]];
					}
				} else {
					pFeedbackInfo->pPipelineStageCreationFeedbacks[s].flags =
						VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
						(monoFB.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
					pFeedbackInfo->pPipelineStageCreationFeedbacks[s].duration = monoFB.duration;
				}
			}
		}

		_primaryNeedsSamplerRecordsBuffer = monoFunc.shaderConversionResults.needsSamplerRecordsBuffer;
		populateResourceUsage(_stageResources, monoConfig, monoFunc.shaderConversionResults, spv::ExecutionModelGLCompute, this);
		for (size_t j : traversalJobIndices) {
			_primaryNeedsSamplerRecordsBuffer |= jobs[j].func.shaderConversionResults.needsSamplerRecordsBuffer;
			populateResourceUsage(_stageResources, jobs[j].config, jobs[j].func.shaderConversionResults, jobs[j].execModel, this);
		}

		@autoreleasepool {
			MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];
			plDesc.computeFunction = monoFunc.getMTLFunction();
			if (hasIntersectionFnStage) {
				MTLLinkedFunctions* linkedFns = [MTLLinkedFunctions linkedFunctions];
				NSMutableArray<id<MTLFunction>>* fns = [NSMutableArray arrayWithCapacity: traversalJobIndices.size()];
				for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
					if (stageCanonical[stageIdx] != stageIdx) { continue; }
					VkShaderStageFlagBits st = pCreateInfo->pStages[stageIdx].stage;
					if (st != VK_SHADER_STAGE_ANY_HIT_BIT_KHR && st != VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { continue; }
					[fns addObject: stageFuncs[stageIdx].getMTLFunction()];
				}
				for (auto& pair : embeddedPairs) {
					[fns addObject: pair.isectFunc.getMTLFunction()];
				}
				linkedFns.functions = fns;
				if ( !embeddedPairs.empty() ) {
					NSMutableArray<id<MTLFunction>>* privateFns = [NSMutableArray arrayWithCapacity: embeddedPairs.size()];
					for (auto& pair : embeddedPairs) {
						[privateFns addObject: pair.ahFunc.getMTLFunction()];
					}
					linkedFns.privateFunctions = privateFns;
				}
				plDesc.linkedFunctions = linkedFns;
			} else {
				plDesc.linkedFunctions = nil;
			}
			// Hybrid monolithic call-stack budget:
			//   1 (monolithic visible kernel) + 1 (hardware intersection function table traversal fn) + 1 (embedded AH private fn).
			// Toggling `+ (outlineChitDispatch ? 1u : 0u)` is a 1-line edit here if AGX requires it.
			uint32_t monoCallStackDepth = 1u;
			if (hasIntersectionFnStage && _anyRaygenTrace) {
				monoCallStackDepth += 1u + (!embeddedPairs.empty() ? 1u : 0u);
			}
			plDesc.maxCallStackDepth = monoCallStackDepth;
			if (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU &&
				!mvkRTPipeTestNoTgCap() &&
				!mvkRTPipeTestTgShapeArmed()) {
				plDesc.maxTotalThreadsPerThreadgroup = 128;
			}
			if (pendingLazyState) {
				pendingLazyState->maxCallStackDepth = (uint32_t)plDesc.maxCallStackDepth;
				pendingLazyState->maxTotalThreadsPerThreadgroup = (uint32_t)plDesc.maxTotalThreadsPerThreadgroup;
			}
			_layout->setMetalObjectDebugLabel(plDesc);

			bool anyDirectMSLLibrary = false;
			for (MVKShaderModule* sm : stageModules) {
				if (sm && sm->hasDirectMSLLibrary()) { anyDirectMSLLibrary = true; break; }
			}
			_mtlPipelineState = compilePrimaryRTComputePipeline(plDesc, anyDirectMSLLibrary);
			[plDesc release];

			if ( !_mtlPipelineState ) {
				if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
				return false;
			}
			_visibleFunctionTable = nil;

			if (hasIntersectionFnStage) {
				MVKSmallVector<uint64_t, 8> stageIsectFnIDs;
				stageIsectFnIDs.resize(stageCnt, 0);
				for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
					VkShaderStageFlagBits st = pCreateInfo->pStages[stageIdx].stage;
					if (st != VK_SHADER_STAGE_ANY_HIT_BIT_KHR && st != VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { continue; }
					id<MTLFunctionHandle> fnHandle = [_mtlPipelineState functionHandleWithFunction: stageFuncs[stageIdx].getMTLFunction()];
					if ( !fnHandle ) {
						if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
						setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
														   "vkCreateRayTracingPipelinesKHR(): Could not get a Metal function handle for stage %u.", stageIdx));
						return false;
					}
					MTLResourceID fnID = fnHandle.gpuResourceID;
					memcpy(&stageIsectFnIDs[stageIdx], &fnID, sizeof(uint64_t));
				}

				MVKSmallVector<uint64_t, 2> pairIsectFnIDs;
				pairIsectFnIDs.resize(embeddedPairs.size(), 0);
				for (size_t pairIdx = 0; pairIdx < embeddedPairs.size(); pairIdx++) {
					id<MTLFunctionHandle> fnHandle = [_mtlPipelineState functionHandleWithFunction: embeddedPairs[pairIdx].isectFunc.getMTLFunction()];
					if ( !fnHandle ) {
						if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
						setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
														   "vkCreateRayTracingPipelinesKHR(): Could not get a Metal function handle for the intersection+any-hit pair of stages %u and %u.",
														   embeddedPairs[pairIdx].isectStage, embeddedPairs[pairIdx].ahStage));
						return false;
					}
					MTLResourceID fnID = fnHandle.gpuResourceID;
					memcpy(&pairIsectFnIDs[pairIdx], &fnID, sizeof(uint64_t));
				}

				for (uint32_t groupIdx = 0; groupIdx < pCreateInfo->groupCount && groupIdx < _groupHandles.size(); groupIdx++) {
					const auto& group = pCreateInfo->pGroups[groupIdx];
					uint64_t triHandle = 0;
					uint64_t boxHandle = 0;
					bool isHitGroup = (group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR ||
									   group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR);
					if (isHitGroup && group.anyHitShader != VK_SHADER_UNUSED_KHR && group.anyHitShader < stageCnt) {
						triHandle = stageIsectFnIDs[group.anyHitShader];
					}
					if (group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR &&
						group.intersectionShader != VK_SHADER_UNUSED_KHR && group.intersectionShader < stageCnt) {
						boxHandle = stageIsectFnIDs[group.intersectionShader];
						if (group.anyHitShader != VK_SHADER_UNUSED_KHR) {
							for (size_t pairIdx = 0; pairIdx < embeddedPairs.size(); pairIdx++) {
								if (embeddedPairs[pairIdx].isectStage == stageCanonical[group.intersectionShader] &&
									embeddedPairs[pairIdx].ahStage == stageCanonical[group.anyHitShader]) {
									boxHandle = pairIsectFnIDs[pairIdx];
									break;
								}
							}
						}
					}
					_groupHandles[groupIdx].isectFnHandle = hasIsectStage ? boxHandle : triHandle;
					_groupHandles[groupIdx].triFnHandle = hasIsectStage ? triHandle : 0;
				}

				if (pendingLazyState) {
					pendingLazyState->plainStageIsectFnIDs = std::move(stageIsectFnIDs);
					pendingLazyState->plainPairIsectFnIDs = std::move(pairIsectFnIDs);
				}
			}

			if (pendingLazyState) {
				_samplerLowering = std::move(pendingLazyState);
			}
		}

		if (pFeedbackInfo && pFeedbackInfo->pPipelineCreationFeedback) {
			mvkEnableFlags(pFeedbackInfo->pPipelineCreationFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
			pFeedbackInfo->pPipelineCreationFeedback->duration = mvkGetElapsedNanoseconds(pipelineStart);
		}
		return true;
	}

	std::vector<uint8_t> isHybridInlinedJob(jobCnt, 0);
	MVKSmallVector<size_t, 4> hybridInlinedJobIndices;
	if (isHybrid) {
		for (size_t j : raygenJobIndices) {
			uint32_t tblIdx = stageTableIndex[jobs[j].stageIdx];
			if (tblIdx < 64u && (hotRaygenMask & (1ull << tblIdx)) != 0) {
				isHybridInlinedJob[j] = 1;
				hybridInlinedJobIndices.push_back(j);
			}
		}
		if (inlineMiss) {
			for (size_t j : missJobIndices) {
				isHybridInlinedJob[j] = 1;
				hybridInlinedJobIndices.push_back(j);
			}
		}
	}

	const bool wantLazy = canEmulate && (plan.needTwinC13 || plan.needTwinC13Wide || plan.needTwinRed || plan.needTwinRedWide);
	const bool failOnCompile = shouldFailOnPipelineCompileRequired();
	const std::array<uint64_t, kMVKMaxDescriptorSetCount> zeroSamplerMask = {};
	const auto& twinBaseBiasMask = hasWarmBiasMask ? warmBiasMask : zeroSamplerMask;
	std::vector<uint8_t> jobNeedsRetain(jobCnt, 0);
	MVKScopedLazyModuleRetainList retainedMods;
	std::vector<size_t> jobRetainIdx(jobCnt, SIZE_MAX);
	auto retainLinkedJobs = [&]() -> bool {
		for (size_t j = 0; j < jobCnt; j++) {
			if (!jobNeedsRetain[j]) { continue; }
			if (!retainedMods.retainModule(stageModules[jobs[j].stageIdx])) {
				retainedMods.releaseAll();
				std::fill(jobRetainIdx.begin(), jobRetainIdx.end(), SIZE_MAX);
				return false;
			}
			jobRetainIdx[j] = retainedMods.size() - 1;
		}
		return true;
	};
	uint8_t effectivePipelineMask = plan.primaryMask;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> effectiveBiasMask =
		canEmulate ? plan.primaryLodBiasMask : std::array<uint64_t, kMVKMaxDescriptorSetCount>{};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> effectiveRedMask =
		canEmulate ? plan.primaryReductionMask : std::array<uint64_t, kMVKMaxDescriptorSetCount>{};
	bool capFallback = false;
	if (wantLazy) {
		for (size_t j = 0; j < jobCnt; j++) {
			bool mayDifferBias = (((jobs[j].immutableMask | jobs[j].mutableMask) & kMVKSamplerLowerLodBias) != 0) &&
			                     (plan.needTwinC13 || plan.needTwinC13Wide ||
			                      ((plan.needTwinRed || plan.needTwinRedWide) && !mvkCoversSamplerMask(unionMutableLodBiasMask, twinBaseBiasMask)));
			bool mayDifferRed  = (((jobs[j].immutableMask | jobs[j].mutableMask) & kMVKSamplerLowerReduction) != 0) &&
			                     (plan.needTwinRed || plan.needTwinRedWide ||
			                      ((plan.needTwinC13 || plan.needTwinC13Wide) && !mvkCoversSamplerMask(unionMutableReductionMask, plan.primaryReductionMask)));
			uint8_t missingJobMut = jobs[j].mutableMask & ~plan.primaryMask;
			if (isHybridInlinedJob[j] || missingJobMut != 0 || mayDifferBias || mayDifferRed) {
				jobNeedsRetain[j] = 1;
			}
		}
		if (!failOnCompile) {
			if (!retainLinkedJobs()) { capFallback = true; }
		} else {
			for (size_t j = 0; j < jobCnt; j++) {
				if (!jobNeedsRetain[j]) { continue; }
				if (mvkModuleNeedsCapFallbackUnderFailOnCompile(_device, stageModules[jobs[j].stageIdx])) {
					capFallback = true;
					break;
				}
			}
		}
		if (capFallback) {
			effectivePipelineMask = pipelineImmMask | pipelineMutMask;
			effectiveBiasMask = unionMutableLodBiasMask;
			effectiveRedMask = unionMutableReductionMask;
		}
	}
	const auto* pLinkedBiasMask = canEmulate ? &effectiveBiasMask : nullptr;
	const auto* pLinkedRedMask  = canEmulate ? &effectiveRedMask : nullptr;

	if (parallelizeJobs) {
		MVKRTConversionJob* pJobs = jobs.data();
		dispatch_apply(jobCnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t jobIdx) {
			uint8_t jobMask = (pJobs[jobIdx].immutableMask | pJobs[jobIdx].mutableMask) & effectivePipelineMask;
			@autoreleasepool { convertJob(pJobs[jobIdx], jobMask, pLinkedBiasMask, pLinkedRedMask); }
		});
	} else {
		for (auto& job : jobs) {
			uint8_t jobMask = (job.immutableMask | job.mutableMask) & effectivePipelineMask;
			convertJob(job, jobMask, pLinkedBiasMask, pLinkedRedMask);
		}
	}

	auto validateJobs = [&]() -> bool {
		for (auto& job : jobs) {
			if ( !job.func.getMTLFunction() ) {
				if (failOnCompile) {
					setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
				} else {
					setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
													   "vkCreateRayTracingPipelinesKHR(): Stage %u shader function could not be compiled into pipeline. See previous logged error.", job.stageIdx));
				}
				return false;
			}

			auto& funcRslts = job.func.shaderConversionResults;
			const bool forbidDynOffset = mvkRTPipeTestNoDynamicOffsets();
			if (funcRslts.needsSwizzleBuffer || funcRslts.needsBufferSizeBuffer || (forbidDynOffset && funcRslts.needsDynamicOffsetBuffer)) {
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Stage %u requires an implicit %s buffer, which is not supported in ray tracing stages on this implementation.",
												   job.stageIdx, funcRslts.needsSwizzleBuffer ? "swizzle" : funcRslts.needsBufferSizeBuffer ? "buffer-size" : "dynamic-offset"));
				return false;
			}
		}
		return true;
	};

	if ( !validateJobs() ) { return false; }

	// Post-hit retain under FAIL_ON_PIPELINE_COMPILE_REQUIRED runs strictly BEFORE allocating
	// telBuf / pendingTelSlot / hybridFunc / MTLComputePipelineDescriptor / _mtlPipelineState / VFT.
	if (wantLazy && !capFallback && failOnCompile && !retainLinkedJobs()) {
		if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks) {
			for (uint32_t s = 0; s < stageCnt && s < pFeedbackInfo->pipelineStageCreationFeedbackCount; s++) {
				pFeedbackInfo->pPipelineStageCreationFeedbacks[s].flags = 0;
				pFeedbackInfo->pPipelineStageCreationFeedbacks[s].duration = 0;
			}
		}
		setConfigurationResult(VK_PIPELINE_COMPILE_REQUIRED);
		return false;
	}

	_primaryLoweringMask = effectivePipelineMask;
	_primaryLodBiasMask = effectiveBiasMask;
	_primaryReductionMask = effectiveRedMask;
	for (const auto& job : jobs) {
		if (job.func.shaderConversionResults.needsSamplerRecordsBuffer) {
			_primaryNeedsSamplerRecordsBuffer = true;
			break;
		}
	}

	// Gate telemetry on canInlineVisible so Tier-2-ineligible pipelines avoid slot-2 overhead,
	// while keeping MVK_RTPIPE_TEST_NO_HYBRID out so telemetry still records under the NO_HYBRID diagnostic.
	// Pre-allocate the 16-byte shared telemetry buffer BEFORE finalizing needsRaygenTelemetry so an
	// OOM allocation cleanly downgrades needsRaygenTelemetry = false instead of leaving [[buffer(2)]] unbound.
	bool needsRaygenTelemetry = canInlineVisible && !hasCallableStage && !_anyStageReachesCallable && !_rtSoftwareTraversal && !mvkRTPipeTestNoMonolithic() &&
		!permanentlyDespecialized && (raygenJobIndices.size() > 1) && allRaygenTableIdxUnder64 && (rtRaygenSpecKey != 0);
	std::shared_ptr<MVKRTRaygenTelemetrySlot> pendingTelSlot;
	if (needsRaygenTelemetry) {
		id<MTLBuffer> telBuf = [getMTLDevice() newBufferWithLength: 16 options: MTLResourceStorageModeShared];
		if (telBuf && telBuf.contents && (reinterpret_cast<uintptr_t>(telBuf.contents) % alignof(uint32_t)) == 0) {
			memset(telBuf.contents, 0, 16);
			try {
				pendingTelSlot = std::make_shared<MVKRTRaygenTelemetrySlot>();
			} catch (...) {
				[telBuf release];
				throw;
			}
			pendingTelSlot->pipelineKey = rtRaygenSpecKey;
			pendingTelSlot->validRaygenMask = validRaygenMask;
			pendingTelSlot->mtlBuffer = telBuf;	// ownership transferred (released in ~MVKRTRaygenTelemetrySlot)
		} else {
			[telBuf release];
			needsRaygenTelemetry = false;
		}
	}

	std::unique_ptr<MVKRayTracingSamplerLoweringState> pendingLazyState;
	if (wantLazy) {
		if (!capFallback) {
			pendingLazyState = std::make_unique<MVKRayTracingSamplerLoweringState>();
			pendingLazyState->mtlDevice = [getMTLDevice() retain];
			pendingLazyState->isHybrid = isHybrid;
			pendingLazyState->inlineMiss = inlineMiss;
			pendingLazyState->needsRaygenTelemetry = needsRaygenTelemetry;
			pendingLazyState->hotRaygenMask = hotRaygenMask;
			pendingLazyState->rtHasClosestHitStage = _rtHasClosestHitStage;
			pendingLazyState->rtNeedsWorldSpaceData = _rtNeedsWorldSpaceData;
			pendingLazyState->usedMutableLodBiasMask = unionMutableLodBiasMask;
			pendingLazyState->usedMutableReductionMask = unionMutableReductionMask;
			pendingLazyState->warmLodBiasMask = twinBaseBiasMask;
			for (uint32_t s = 0; s < _descriptorSetCount && s < kMVKMaxDescriptorSetCount; s++) {
				const MVKDescriptorSetLayout* dsl = _layout->getEffectiveDescriptorSetLayout(s, /*forRayTracing=*/true);
				pendingLazyState->dslSamplerHashes[s] = dsl ? dsl->samplerLayoutHash() : 0ull;
			}
			pendingLazyState->pipelineLoweringKey = pipelineKey;
			pendingLazyState->livePipelineCache = _pipelineCache ? _pipelineCache->getLiveHandle() : nullptr;
			pendingLazyState->jobs.resize(jobCnt);
			for (size_t j = 0; j < jobCnt; j++) {
				auto& src = jobs[j];
				const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[src.stageIdx];
				auto& dst = pendingLazyState->jobs[j];
				dst.stageIdx = src.stageIdx;
				dst.execModel = src.execModel;
				dst.entryPointName = pSS->pName ? pSS->pName : "main";
				dst.mslName = src.mslName;
				dst.embeddedAHName = src.embeddedAHName;
				dst.immutableMask = src.immutableMask;
				dst.mutableMask = src.mutableMask;
				dst.mutableLodBiasMask = src.mutableLodBiasMask;
				dst.mutableReductionMask = src.mutableReductionMask;
				dst.primaryNeedsSamplerRecordsBuffer = src.func.shaderConversionResults.needsSamplerRecordsBuffer;
				dst.isHybridInlinedJob = (isHybridInlinedJob[j] != 0);
				dst.primaryMTLFunction = [src.func.getMTLFunction() retain];
				if (jobRetainIdx[j] != SIZE_MAX) {
					if (const VkSpecializationInfo* sp = pSS->pSpecializationInfo) {
						dst.hasSpecInfo = true;
						if (sp->mapEntryCount && sp->pMapEntries) {
							dst.specEntries.assign(sp->pMapEntries, sp->pMapEntries + sp->mapEntryCount);
						}
						if (sp->dataSize && sp->pData) {
							const char* bytes = static_cast<const char*>(sp->pData);
							dst.specData.assign(bytes, bytes + sp->dataSize);
						}
					}
				}
			}
			pendingLazyState->stageJobIdx.assign(stageJobIdx.begin(), stageJobIdx.end());
			pendingLazyState->stageBits.resize(stageCnt);
			for (uint32_t s = 0; s < stageCnt; s++) {
				pendingLazyState->stageBits[s] = pCreateInfo->pStages[s].stage;
			}
			pendingLazyState->stageCanonical.assign(stageCanonical.begin(), stageCanonical.end());
			pendingLazyState->stageTableIndex.assign(stageTableIndex.begin(), stageTableIndex.end());
			for (const auto& pair : embeddedPairs) {
				pendingLazyState->embeddedPairs.push_back({pair.ahJobIdx, pair.isectJobIdx});
			}
			pendingLazyState->visibleFnCnt = visibleFnCnt;
			pendingLazyState->maxRayPayloadSize = maxRayPayloadSize;
			pendingLazyState->maxRayHitAttrSize = maxRayHitAttrSize;
			pendingLazyState->plainTraceFlagsMask = plainTraceFlagsMask;
			pendingLazyState->hasIntersectionFnStage = hasIntersectionFnStage;
			pendingLazyState->hasIsectStage = hasIsectStage;
			pendingLazyState->robustBufferAccess = robustBufferAccess;
			pendingLazyState->slots[0].needed.store(plan.needTwinC13, std::memory_order_release);
			pendingLazyState->slots[0].loweringMask = plan.twinC13Mask;
			pendingLazyState->slots[1].needed.store(plan.needTwinC13Wide, std::memory_order_release);
			pendingLazyState->slots[1].loweringMask = plan.twinC13WideMask;
			pendingLazyState->slots[2].needed.store(plan.needTwinRed, std::memory_order_release);
			pendingLazyState->slots[2].loweringMask = plan.twinRedMask;
			pendingLazyState->slots[3].needed.store(plan.needTwinRedWide, std::memory_order_release);
			pendingLazyState->slots[3].loweringMask = plan.twinRedWideMask;
			pendingLazyState->pendingModuleSlotsMask = (plan.needTwinC13 ? 1u : 0u) |
			                                           (plan.needTwinC13Wide ? 2u : 0u) |
			                                           (plan.needTwinRed ? 4u : 0u) |
			                                           (plan.needTwinRedWide ? 8u : 0u);
			for (size_t j = 0; j < jobCnt; j++) {
				if (jobRetainIdx[j] != SIZE_MAX) {
					pendingLazyState->jobs[j].retainedModule = retainedMods.detach(jobRetainIdx[j]);
				}
			}
		} else {
			mvkRecordCapFallbackPipelineSamplerMasks(_device, _pipelineCache, pipelineKey, pipelineMutMask,
			                                         unionMutableLodBiasMask, unionMutableReductionMask);
		}
	}

	// Merge per-stage pipeline state in deterministic job order, on this thread.
	for (auto& job : jobs) {
		populateResourceUsage(_stageResources, job.config, job.func.shaderConversionResults, job.execModel, this);
	}

	for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) { stageFuncs[stageIdx] = jobs[stageJobIdx[stageIdx]].func; }
	size_t pairJobIdx = stageJobCnt;
	for (auto& pair : embeddedPairs) {
		pair.ahFunc = jobs[pairJobIdx++].func;
		pair.isectFunc = jobs[pairJobIdx++].func;
	}

	// Tier 2: Compile the hot-RayGen inlined Hybrid scheduler compute kernel (cached in
	// MVKPipelineCache alongside individual stages) while linking all visible/traversal stages.
	MVKMTLFunction hybridFunc = MVKMTLFunctionNull;
	if (isHybrid && !hybridInlinedJobIndices.empty()) {
		const auto* pHybridBias = canEmulate ? &_primaryLodBiasMask : nullptr;
		const auto* pHybridRed = canEmulate ? &_primaryReductionMask : nullptr;
		MVKSmallVector<MVKMonolithicRTJobDesc, 8> hybridJobs;
		hybridJobs.resize(hybridInlinedJobIndices.size());
		for (size_t hi = 0; hi < hybridInlinedJobIndices.size(); hi++) {
			const auto& src = jobs[hybridInlinedJobIndices[hi]];
			const VkPipelineShaderStageCreateInfo* pSS = &pCreateInfo->pStages[src.stageIdx];
			auto& dst = hybridJobs[hi];
			dst.module = stageModules[src.stageIdx];
			dst.stageIdx = src.stageIdx;
			dst.execModel = src.execModel;
			dst.entryPointName = pSS->pName ? pSS->pName : "main";
			dst.mslName = src.mslName;
			dst.pSpecInfo = pSS->pSpecializationInfo;
			uint8_t jobMask = (src.immutableMask | src.mutableMask) & _primaryLoweringMask;
			uint8_t effJobMask = mvkComputeEffectiveRTJobMask(
				src.immutableMask, jobMask,
				src.mutableLodBiasMask, pHybridBias,
				src.mutableReductionMask, pHybridRed);
			initRTStageConversionConfig(dst.config, dst.entryPointName, dst.execModel, dst.mslName, "",
			                            robustBufferAccess, hasIntersectionFnStage, hasIsectStage,
			                            maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask,
			                            effJobMask, pHybridBias, pHybridRed);
			dst.config.options.mslOptions.rt_monolithic_stage = true;
			dst.module->prepareShaderConfig(&dst.config, dst.pSpecInfo);
			mvkApplyMonolithicSpecConstants(dst.module, dst.config, dst.pSpecInfo);
		}
		SPIRVToMSLConversionConfiguration hybridConfig = hybridJobs[0].config;
		hybridConfig.options.entryPointName = "spvRTScheduler";
		hybridConfig.options.mslEntryPointNameOverride = "spvRTScheduler";
		hybridConfig.options.entryPointStage = spv::ExecutionModelGLCompute;
		hybridConfig.options.rtEmbeddedAnyHitName.clear();
		hybridConfig.options.mslOptions.emulate_sampler_reduction = false;
		hybridConfig.options.mslOptions.emulate_sampler_lod_bias = false;
		hybridConfig.options.mslOptions.sampler_records_per_stage_buffer = false;
		hybridConfig.discreteDescriptorSets.clear();
		hybridConfig.dynamicBufferDescriptors.clear();
		hybridConfig.resourceBindings.clear();
		hybridConfig.samplerRecordDescriptors.clear();
		hybridConfig.fixedSpecConstants.clear();
		bool anyHybRed = false, anyHybBias = false;
		for (const auto& hj : hybridJobs) {
			for (uint32_t dsIdx : hj.config.discreteDescriptorSets) {
				if (std::find(hybridConfig.discreteDescriptorSets.begin(),
				              hybridConfig.discreteDescriptorSets.end(), dsIdx) == hybridConfig.discreteDescriptorSets.end()) {
					hybridConfig.discreteDescriptorSets.push_back(dsIdx);
				}
			}
			for (const auto& db : hj.config.dynamicBufferDescriptors) {
				if (db.stage != hj.execModel) { continue; }
				mvk::DescriptorBinding dbCopy = db;
				dbCopy.stage = spv::ExecutionModelGLCompute;
				bool exists = false;
				for (const auto& prev : hybridConfig.dynamicBufferDescriptors) {
					if (prev.matches(dbCopy)) { exists = true; break; }
				}
				if (!exists) { hybridConfig.dynamicBufferDescriptors.push_back(dbCopy); }
			}
			for (const auto& rb : hj.config.resourceBindings) {
				if (rb.resourceBinding.stage != hj.execModel) { continue; }
				mvk::MSLResourceBinding rbCopy = rb;
				rbCopy.resourceBinding.stage = spv::ExecutionModelGLCompute;
				rbCopy.outIsUsedByShader = false;
				bool exists = false;
				for (const auto& prev : hybridConfig.resourceBindings) {
					if (prev.matches(rbCopy)) { exists = true; break; }
				}
				if (!exists) { hybridConfig.resourceBindings.push_back(rbCopy); }
			}
			for (const auto& sr : hj.config.samplerRecordDescriptors) {
				if (sr.stage != hj.execModel) { continue; }
				mvk::SamplerRecordDescriptor srCopy = sr;
				srCopy.stage = spv::ExecutionModelGLCompute;
				bool exists = false;
				for (const auto& prev : hybridConfig.samplerRecordDescriptors) {
					if (prev.matches(srCopy)) { exists = true; break; }
				}
				if (!exists) { hybridConfig.samplerRecordDescriptors.push_back(srCopy); }
			}
			anyHybRed |= hj.config.options.mslOptions.emulate_sampler_reduction;
			anyHybBias |= hj.config.options.mslOptions.emulate_sampler_lod_bias;
		}
		if (!hybridConfig.samplerRecordDescriptors.empty()) {
			hybridConfig.options.mslOptions.emulate_sampler_reduction = anyHybRed;
			hybridConfig.options.mslOptions.emulate_sampler_lod_bias = anyHybBias;
			hybridConfig.options.mslOptions.sampler_records_per_stage_buffer = true;
		}
		for (auto& rb : hybridConfig.resourceBindings) {
			if (rb.resourceBinding.stage == spv::ExecutionModelGLCompute) { rb.outIsUsedByShader = true; }
		}

		MVKShaderModuleKey hybridKey = mvkComputeHybridRTKey(
			hybridJobs, stageTableIndex, stageCanonical, stageJobIdx, stageCnt, hybridConfig,
			_rtHasClosestHitStage, _rtNeedsWorldSpaceData,
			maxRayPayloadSize, maxRayHitAttrSize, plainTraceFlagsMask, robustBufferAccess,
			mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
			hasIntersectionFnStage, hasIsectStage, hotRaygenMask, inlineMiss, needsRaygenTelemetry);

		const char* dumpDir = mvkShaderDumpDir();
		std::string dumpedHybridMSL;
		uint32_t badStageIdx = 0;
		const char* badBufName = nullptr;
		const bool parallelizeHyb = (hybridJobs.size() > 1) && !(_pipelineCache && _pipelineCache->isExternallySynchronized());
		auto buildHybridMSL = [&](SPIRVToMSLConversionResult& outRes) -> bool {
			return mvkBuildHybridRTMsl(hybridJobs, stageTableIndex, parallelizeHyb,
			                           mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
			                           inlineMiss, needsRaygenTelemetry,
			                           outRes, badStageIdx, badBufName);
		};
		VkPipelineCreationFeedback hybFB = {};
		uint64_t hybStart = pFeedbackInfo ? mvkGetTimestamp() : 0;
		if (_pipelineCache) {
			hybridFunc = _pipelineCache->getMonolithicRTFunction(
				hybridKey, &hybridConfig, buildHybridMSL, this,
				pFeedbackInfo ? &hybFB : nullptr, hybStart,
				(dumpDir && *dumpDir) ? &dumpedHybridMSL : nullptr);
		} else if (!shouldFailOnPipelineCompileRequired()) {
			SPIRVToMSLConversionResult hybResult;
			if (buildHybridMSL(hybResult)) {
				if (dumpDir && *dumpDir) { dumpedHybridMSL = hybResult.msl; }
				MVKShaderLibrary* localLib = new MVKShaderLibrary(this, hybResult);
				hybridFunc = localLib->getMTLFunction(nullptr, pFeedbackInfo ? &hybFB : nullptr, nullptr, nullptr);
				localLib->destroy();
			}
		}
		if (dumpDir && *dumpDir && !dumpedHybridMSL.empty()) {
			mvkDumpHybridRTMsl(hybridKey, dumpedHybridMSL);
		}
		if (badBufName != nullptr) {
			if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "vkCreateRayTracingPipelinesKHR(): Stage %u requires an implicit %s buffer, which is not supported in ray tracing stages on this implementation.",
											   badStageIdx, badBufName));
			return false;
		}
		if (!hybridFunc.getMTLFunction()) {
			if (shouldFailOnPipelineCompileRequired()) {
				// Warm Run-1 cache (or warm VkShaderModules on VK_NULL_HANDLE cache) holds Tier-3 VFT
				// stages + telemetry mask, not yet Tier-2 Hybrid: degrade cleanly to cached Tier-3 VFT.
				isHybrid = false;
				if (pendingLazyState) {
					pendingLazyState->isHybrid = false;
					for (auto& rj : pendingLazyState->jobs) { rj.isHybridInlinedJob = false; }
				}
			} else {
				if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Hybrid ray tracing scheduler kernel could not be compiled. See previous logged error."));
				return false;
			}
		} else {
			if (pFeedbackInfo && pFeedbackInfo->pPipelineStageCreationFeedbacks) {
				const VkPipelineCreationFeedbackFlags hybHit =
					hybFB.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
				for (uint32_t s = 0; s < stageCnt && s < pFeedbackInfo->pipelineStageCreationFeedbackCount; s++) {
					if (isHybridInlinedJob[stageJobIdx[s]]) {
						if (!hybHit) {
							mvkDisableFlags(pFeedbackInfo->pPipelineStageCreationFeedbacks[s].flags,
											VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
						}
						pFeedbackInfo->pPipelineStageCreationFeedbacks[s].duration += hybFB.duration;
					}
				}
			}
			_primaryNeedsSamplerRecordsBuffer |= hybridFunc.shaderConversionResults.needsSamplerRecordsBuffer;
			populateResourceUsage(_stageResources, hybridConfig, hybridFunc.shaderConversionResults, spv::ExecutionModelGLCompute, this);
		}
	}

	// Fetch the scheduler kernel (Tier-2 Hybrid or device-cached Tier-3 VFT) and link all stage functions.
	@autoreleasepool {
		NSError* err = nil;
		id<MTLFunction> schedFunc = hybridFunc.getMTLFunction()
			? hybridFunc.getMTLFunction()
			: _device->getRTSchedulerMTLFunction(&err, _rtSoftwareTraversal, needsRaygenTelemetry);
		if ( !schedFunc ) {
			if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "vkCreateRayTracingPipelinesKHR(): Could not compile ray tracing scheduler kernel (Error code %li):\n%s",
											   (long)(err ? err.code : 0),
											   err ? err.localizedDescription.UTF8String
												   : "spvRTScheduler function missing from compiled library."));
			return false;
		}

		MTLLinkedFunctions* linkedFns = [MTLLinkedFunctions linkedFunctions];
		NSMutableArray<id<MTLFunction>>* fns = [NSMutableArray arrayWithCapacity: stageCnt + embeddedPairs.size()];
		for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
			if (stageCanonical[stageIdx] != stageIdx) { continue; }	// aliases the canonical's function
			[fns addObject: stageFuncs[stageIdx].getMTLFunction()];
		}
		for (auto& pair : embeddedPairs) {
			[fns addObject: pair.isectFunc.getMTLFunction()];
		}
		linkedFns.functions = fns;
		if ( !embeddedPairs.empty() ) {
			// The embedded any-hit definitions resolve the pair intersection
			// functions' extern references at AIR level (never callable through
			// tables, so never in linkedFns.functions).
			NSMutableArray<id<MTLFunction>>* privateFns = [NSMutableArray arrayWithCapacity: embeddedPairs.size()];
			for (auto& pair : embeddedPairs) {
				[privateFns addObject: pair.ahFunc.getMTLFunction()];
			}
			linkedFns.privateFunctions = privateFns;
		}

		MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];	// temp retain
		plDesc.computeFunction = schedFunc;
		plDesc.linkedFunctions = linkedFns;
		if (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU &&
			!mvkRTPipeTestNoTgCap() &&
			!mvkRTPipeTestTgShapeArmed()) {
			plDesc.maxTotalThreadsPerThreadgroup = 128;	// tew(32) * kMVKRTLaunchTgRows(4)
		}
		// scheduler -> raygen -> (closest-hit | miss) via spvTraceRay, one further
		// visible-function frame per recursion level (spvTraceRay is inlined into the
		// calling stage); budget 2 frames per level for headroom. Prune effective trace,
		// callable, and traversal frames using static SPIR-V reachability unless overridden.
		uint32_t effectiveTraceDepth = 0;
		uint32_t callableFrames = 0;
		bool hasActiveTraversal = false;
		if (mvkRTPipeTestConservativeStack()) {
			effectiveTraceDepth = std::max(pCreateInfo->maxPipelineRayRecursionDepth, 1u);
			callableFrames = hasCallableStage ? 2u : 0u;
			hasActiveTraversal = hasIntersectionFnStage || _rtSoftwareTraversal;
		} else {
			uint32_t apiDepth = std::min<uint32_t>(pCreateInfo->maxPipelineRayRecursionDepth, 4u);
			if (apiDepth > 0) {
				if (_anyRaygenTrace || (_anyStageReachesCallable && _anyCallableTrace)) {
					effectiveTraceDepth = (apiDepth == 1 || (!_anyNonRaygenTrace && !_anyCallableReachesCallable))
						? 1u : apiDepth;
				}
			}
			if (hasCallableStage && _anyStageReachesCallable) {
				if (!_anyCallableReachesCallable) {
					callableFrames = 1u;
				} else if (effectiveTraceDepth == 0) {
					callableFrames = (apiDepth >= 2) ? (1u + apiDepth) : 4u;
				} else {
					callableFrames = 2u;
				}
			}
			hasActiveTraversal = (effectiveTraceDepth > 0) && (hasIntersectionFnStage || _rtSoftwareTraversal);
		}
		plDesc.maxCallStackDepth = 1 + 2 * effectiveTraceDepth
								 + callableFrames
								 + (hasActiveTraversal && hasIntersectionFnStage ? 1 : 0)	// traversal-time fns run below the tracing stage's frame
								 + (hasActiveTraversal && !embeddedPairs.empty() ? 1 : 0)	// embedded any-hit runs below the intersection fn's frame
								 // the software traversal loop is inlined into the tracing stage, and below it
								 // sit TWO real visible-function frames — an intersection stage, and the any-hit that
								 // spvReportIntersectionSW calls from inside it. hasIntersectionFnStage is false in
								 // this mode, so this is the whole allowance, not an addition to it.
								 + (hasActiveTraversal && _rtSoftwareTraversal ? 2 : 0);
		if (pendingLazyState) {
			pendingLazyState->maxCallStackDepth = (uint32_t)plDesc.maxCallStackDepth;
			pendingLazyState->maxTotalThreadsPerThreadgroup = (uint32_t)plDesc.maxTotalThreadsPerThreadgroup;
		}
		_layout->setMetalObjectDebugLabel(plDesc);

		// Route the linked scheduler PSO through the cache's RT Metal binary archive and
		// auxiliary persistent binary archive cache (isolated RT storage domain).
		bool anyDirectMSLLibrary = false;
		for (MVKShaderModule* sm : stageModules) {
			if (sm && sm->hasDirectMSLLibrary()) { anyDirectMSLLibrary = true; break; }
		}
		_mtlPipelineState = compilePrimaryRTComputePipeline(plDesc, anyDirectMSLLibrary);	// retained
		[plDesc release];												// temp release

		if ( !_mtlPipelineState ) {
			if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
			return false;
		}

		// Function tables: place each stage function at the slot the group handles index.
		MTLVisibleFunctionTableDescriptor* vftDesc = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
		vftDesc.functionCount = std::max(visibleFnCnt, 1u);
		_visibleFunctionTable = [_mtlPipelineState newVisibleFunctionTableWithDescriptor: vftDesc];	// retained
		if ( !_visibleFunctionTable ) {
			if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "vkCreateRayTracingPipelinesKHR(): Could not create Metal visible function table."));
			return false;
		}
		MVKSmallVector<uint64_t, 8> stageIsectFnIDs;
		stageIsectFnIDs.resize(stageCnt);
		for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
			id<MTLFunctionHandle> fnHandle = [_mtlPipelineState functionHandleWithFunction: stageFuncs[stageIdx].getMTLFunction()];
			if ( !fnHandle ) {
				if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Could not get a Metal function handle for stage %u.", stageIdx));
				return false;
			}
			stageIsectFnIDs[stageIdx] = 0;
			switch (pCreateInfo->pStages[stageIdx].stage) {
				case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
				case VK_SHADER_STAGE_MISS_BIT_KHR:
				case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:
				case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
					[_visibleFunctionTable setFunction: fnHandle atIndex: stageTableIndex[stageIdx]];
					break;
				default: {
					// software traversal: any-hit and intersection stages are ordinary
					// visible functions here, dispatched by the traversal loop through
					// ctx.stages exactly like closest-hit and miss. No handle is embedded in
					// the SBT, so stageIsectFnIDs stays 0 and both handle banks below are 0.
					if (_rtSoftwareTraversal) {
						[_visibleFunctionTable setFunction: fnHandle atIndex: stageTableIndex[stageIdx]];
						break;
					}
					// Traversal-time functions are reached exclusively through the
					// intersection function buffer embedded in the group handles.
					// They are tagged intersection_function_buffer, and the AGX
					// driver crashes if such a function is placed into a legacy
					// MTLIntersectionFunctionTable, so no intersection function
					// table is created or bound.
					MTLResourceID fnID = fnHandle.gpuResourceID;
					memcpy(&stageIsectFnIDs[stageIdx], &fnID, sizeof(uint64_t));
					break;
				}
			}
		}

		// Per-pair intersection functions (procedural groups with an any-hit): the
		// group must dispatch the flavor that calls its embedded any-hit, so its
		// handle embeds the pair function's id, not the plain intersection stage's.
		MVKSmallVector<uint64_t, 2> pairIsectFnIDs;
		pairIsectFnIDs.resize(embeddedPairs.size());
		for (size_t pairIdx = 0; pairIdx < embeddedPairs.size(); pairIdx++) {
			id<MTLFunctionHandle> fnHandle = [_mtlPipelineState functionHandleWithFunction: embeddedPairs[pairIdx].isectFunc.getMTLFunction()];
			if ( !fnHandle ) {
				if (pendingLazyState) { pendingLazyState->releaseCompileInputs(); }
				setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "vkCreateRayTracingPipelinesKHR(): Could not get a Metal function handle for the intersection+any-hit pair of stages %u and %u.",
												   embeddedPairs[pairIdx].isectStage, embeddedPairs[pairIdx].ahStage));
				return false;
			}
			MTLResourceID fnID = fnHandle.gpuResourceID;
			memcpy(&pairIsectFnIDs[pairIdx], &fnID, sizeof(uint64_t));
		}

		// Embed each hit group's traversal-time function handles inside its shader
		// group handle: when the app copies handles into its SBT, the hit-SBT
		// region becomes the pipeline's Metal intersection function buffer.
		// Pipelines without intersection stages keep the single-bank layout (the
		// any-hit's triangle-kind handle at offset 16, single-pass traversal).
		// Pipelines WITH intersection stages split per kind — offset 16 = the
		// bounding-box-kind handle, offset 24 = the triangle-kind handle — because
		// a dual-role group (any-hit + intersection) legally serves both geometry
		// kinds, and a Metal entry whose function kind mismatches the candidate is
		// undefined (GPU fault; probe tests).
		// The dual-pass spvTraceRay reads the bank matching each pass's kind.
		for (uint32_t groupIdx = 0; groupIdx < pCreateInfo->groupCount && groupIdx < _groupHandles.size(); groupIdx++) {
			const auto& group = pCreateInfo->pGroups[groupIdx];
			uint64_t triHandle = 0;
			uint64_t boxHandle = 0;
			bool isHitGroup = (group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR ||
							   group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR);
			if (isHitGroup && group.anyHitShader != VK_SHADER_UNUSED_KHR && group.anyHitShader < stageCnt) {
				triHandle = stageIsectFnIDs[group.anyHitShader];
			}
			if (group.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR &&
				group.intersectionShader != VK_SHADER_UNUSED_KHR && group.intersectionShader < stageCnt) {
				boxHandle = stageIsectFnIDs[group.intersectionShader];
				if (group.anyHitShader != VK_SHADER_UNUSED_KHR) {
					for (size_t pairIdx = 0; pairIdx < embeddedPairs.size(); pairIdx++) {
						if (embeddedPairs[pairIdx].isectStage == stageCanonical[group.intersectionShader] &&
							embeddedPairs[pairIdx].ahStage == stageCanonical[group.anyHitShader]) {
							boxHandle = pairIsectFnIDs[pairIdx];
							break;
						}
					}
				}
			}
			_groupHandles[groupIdx].isectFnHandle = hasIsectStage ? boxHandle : triHandle;
			_groupHandles[groupIdx].triFnHandle = hasIsectStage ? triHandle : 0;
		}

		if (pendingLazyState) {
			pendingLazyState->plainStageIsectFnIDs = std::move(stageIsectFnIDs);
			pendingLazyState->plainPairIsectFnIDs = std::move(pairIsectFnIDs);
			_samplerLowering = std::move(pendingLazyState);
		}
		if (pendingTelSlot) {
			_raygenTelemetrySlot = pendingTelSlot;
			if (_pipelineCache) {
				_pipelineCache->registerRTRaygenTelemetrySlot(pendingTelSlot);
			}
		}
	}

	if (pFeedbackInfo && pFeedbackInfo->pPipelineCreationFeedback) {
		mvkEnableFlags(pFeedbackInfo->pPipelineCreationFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		pFeedbackInfo->pPipelineCreationFeedback->duration = mvkGetElapsedNanoseconds(pipelineStart);
	}
	return true;
}

static bool mvkSamplerReductionTestZeroSBTPatch() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_SAMPLERREDUCTION_TEST_ZERO_SBT_PATCH");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

uint64_t MVKRayTracingPipeline::getUsedMutableLodBiasMask(uint32_t setIndex) const {
	if (!_samplerLowering || setIndex >= kMVKMaxDescriptorSetCount) { return 0; }
	return _samplerLowering->usedMutableLodBiasMask[setIndex];
}

uint64_t MVKRayTracingPipeline::getUsedMutableReductionMask(uint32_t setIndex) const {
	if (!_samplerLowering || setIndex >= kMVKMaxDescriptorSetCount) { return 0; }
	return _samplerLowering->usedMutableReductionMask[setIndex];
}

MVKSamplerLoweringSlot MVKRayTracingPipeline::resolveSamplerLoweringSlot(
		const MVKDynamicSamplerLoweringReq& dynReq,
		id<MTLComputePipelineState>* outPSO,
		id<MTLVisibleFunctionTable>* outVFT,
		bool* outNeedsSamplerRecordsBuffer,
		MVKArrayRef<const MVKRTFnHandlePair>* outHandlePairs) {
	if (outPSO) { *outPSO = _mtlPipelineState; }
	if (outVFT) { *outVFT = _visibleFunctionTable; }
	if (outNeedsSamplerRecordsBuffer) { *outNeedsSamplerRecordsBuffer = _primaryNeedsSamplerRecordsBuffer; }
	if (outHandlePairs) { *outHandlePairs = MVKArrayRef<const MVKRTFnHandlePair>(); }

	MVKRayTracingSamplerLoweringState* state = _samplerLowering.get();
	if (!state || dynReq.needsMask == 0) { return MVKSamplerLoweringSlot::Primary; }

	auto fillSlotOutputs = [&](MVKSamplerLoweringSlot slot,
	                           const MVKRayTracingSamplerLoweringState::TwinSlot& ts) -> MVKSamplerLoweringSlot {
		if (!ts.loweredPipelineState) { return MVKSamplerLoweringSlot::Primary; }
		if (outPSO) { *outPSO = ts.loweredPipelineState; }
		if (outVFT) { *outVFT = ts.loweredVisibleFunctionTable; }
		if (outNeedsSamplerRecordsBuffer) { *outNeedsSamplerRecordsBuffer = ts.loweredNeedsSamplerRecordsBuffer; }
		if (outHandlePairs) { *outHandlePairs = ts.handlePairs.contents(); }
		return slot;
	};

	auto ensureSlot = [&](MVKSamplerLoweringSlot slot,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerBiasMask,
	                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerReductionMask) -> bool {
		uint32_t slotIdx = mvkSamplerTwinSlotIndex(slot);
		if (slotIdx >= 4u) { return false; }
		auto& ts = state->slots[slotIdx];
		if (!ts.needed.load(std::memory_order_acquire)) { return false; }
		if (ts.compileState.load(std::memory_order_acquire) == 2) {
			return ts.loweredPipelineState != nil;
		}

		uint8_t expected = 0;
		if (ts.compileState.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
			id<MTLComputePipelineState> newPSO = nil;
			id<MTLVisibleFunctionTable> newVFT = nil;
			bool newNeedsSR = false;
			MVKSmallVector<MVKRTFnHandlePair, 8> newHandlePairs;
			bool compileOk = true;
			std::array<uint64_t, kMVKMaxDescriptorSetCount> targetBiasMask = {};
			std::array<uint64_t, kMVKMaxDescriptorSetCount> targetRedMask = {};
			if (slot == MVKSamplerLoweringSlot::TwinC13) {
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					uint64_t obs = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
					uint64_t trig = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
					targetBiasMask[s] = (state->warmLodBiasMask[s] | obs | trig) & state->usedMutableLodBiasMask[s];
					targetRedMask[s] = _primaryReductionMask[s] & state->usedMutableReductionMask[s];
				}
			} else if (slot == MVKSamplerLoweringSlot::TwinC13Wide) {
				targetBiasMask = state->usedMutableLodBiasMask;
				targetRedMask = _primaryReductionMask;
			} else if (slot == MVKSamplerLoweringSlot::TwinRed) {
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					uint64_t obsBias = _device->getObservedLodBiasMask(state->dslSamplerHashes[s]);
					uint64_t trigBias = triggerBiasMask ? (*triggerBiasMask)[s] : 0ull;
					targetBiasMask[s] = (state->warmLodBiasMask[s] | obsBias | trigBias) & state->usedMutableLodBiasMask[s];
					uint64_t obsRed = _device->getObservedReductionMask(state->dslSamplerHashes[s]);
					uint64_t trigRed = triggerReductionMask ? (*triggerReductionMask)[s] : 0ull;
					targetRedMask[s] = (_primaryReductionMask[s] | obsRed | trigRed) & state->usedMutableReductionMask[s];
				}
			} else if (slot == MVKSamplerLoweringSlot::TwinRedWide) {
				targetBiasMask = state->usedMutableLodBiasMask;
				targetRedMask = state->usedMutableReductionMask;
			}
			const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeBiasPtr = &targetBiasMask;
			const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeRedPtr = &targetRedMask;

			bool slotActive = false;
			size_t jobCnt = 0;
			{
				std::lock_guard<std::mutex> guard(state->retainReleaseLock);
				slotActive = (state->pendingModuleSlotsMask & static_cast<uint8_t>(1u << slotIdx)) != 0;
				jobCnt = slotActive ? state->jobs.size() : 0;
			}

			if (!slotActive || jobCnt == 0) {
				compileOk = false;
			} else if (state->isMonolithic) {
			@autoreleasepool {
				MVKSmallVector<MVKMonolithicRTJobDesc, 8> monoJobs;
				MVKSmallVector<size_t, 8> travJobIndices;
				monoJobs.reserve(jobCnt);
				for (size_t j = 0; j < jobCnt; j++) {
					const auto& rj = state->jobs[j];
					if (!rj.isVisibleMonoJob) {
						travJobIndices.push_back(j);
						continue;
					}
					if (!rj.retainedModule) { compileOk = false; break; }
					uint8_t jobMask = mvkComputeEffectiveRTJobMask(
						rj.immutableMask,
						(rj.immutableMask | rj.mutableMask) & ts.loweringMask,
						rj.mutableLodBiasMask, activeBiasPtr,
						rj.mutableReductionMask, activeRedPtr);
					VkSpecializationInfo specInfo = {};
					const VkSpecializationInfo* pSpec = nullptr;
					if (rj.hasSpecInfo) {
						specInfo.mapEntryCount = static_cast<uint32_t>(rj.specEntries.size());
						specInfo.pMapEntries = rj.specEntries.data();
						specInfo.dataSize = rj.specData.size();
						specInfo.pData = rj.specData.data();
						pSpec = &specInfo;
					}
					monoJobs.emplace_back();
					auto& dst = monoJobs.back();
					dst.module = rj.retainedModule;
					dst.stageIdx = rj.stageIdx;
					dst.execModel = rj.execModel;
					dst.entryPointName = rj.entryPointName;
					dst.mslName = rj.mslName;
					dst.pSpecInfo = pSpec;
					initRTStageConversionConfig(dst.config, dst.entryPointName, dst.execModel, dst.mslName, "",
					                            state->robustBufferAccess, state->hasIntersectionFnStage, state->hasIsectStage,
					                            state->maxRayPayloadSize, state->maxRayHitAttrSize, state->plainTraceFlagsMask,
					                            jobMask, activeBiasPtr, activeRedPtr);
					dst.config.options.mslOptions.rt_monolithic_stage = true;
					dst.module->prepareShaderConfig(&dst.config, pSpec);
					mvkApplyMonolithicSpecConstants(dst.module, dst.config, pSpec);
					dst.pSpecInfo = nullptr;
				}
				if (monoJobs.empty()) { compileOk = false; }

				MVKSmallVector<MVKMTLFunction, 8> compiledTravFuncs;
				MVKSmallVector<id<MTLFunction>, 8> jobMTLFns;
				if (compileOk && state->hasIntersectionFnStage) {
					compiledTravFuncs.resize(jobCnt);
					jobMTLFns.resize(jobCnt, nil);
					std::atomic<bool> atomicCompileOk{true};
					std::atomic<bool> atomicTravNeedsSR{false};

					auto runTravTwinJob = [&](size_t j) {
						const auto& rj = state->jobs[j];
						uint8_t jobMask = mvkComputeEffectiveRTJobMask(
							rj.immutableMask,
							(rj.immutableMask | rj.mutableMask) & ts.loweringMask,
							rj.mutableLodBiasMask, activeBiasPtr,
							rj.mutableReductionMask, activeRedPtr);
						uint8_t primaryJobMask = mvkComputeEffectiveRTJobMask(
							rj.immutableMask,
							(rj.immutableMask | rj.mutableMask) & _primaryLoweringMask,
							rj.mutableLodBiasMask, &_primaryLodBiasMask,
							rj.mutableReductionMask, &_primaryReductionMask);
						bool canReusePrimary = (jobMask == primaryJobMask) &&
							((jobMask & kMVKSamplerLowerLodBias) == 0 ||
							 mvkSamplerTestCoupleReductionAndBias() ||
							 (*activeBiasPtr == _primaryLodBiasMask)) &&
							((jobMask & kMVKSamplerLowerReduction) == 0 ||
							 mvkSamplerTestCoupleReductionAndBias() ||
							 (*activeRedPtr == _primaryReductionMask));
						if (canReusePrimary) {
							jobMTLFns[j] = rj.primaryMTLFunction;
							if (!jobMTLFns[j]) {
								atomicCompileOk.store(false, std::memory_order_relaxed);
								return;
							}
							if (rj.primaryNeedsSamplerRecordsBuffer) {
								atomicTravNeedsSR.store(true, std::memory_order_relaxed);
							}
							return;
						}
						if (!rj.retainedModule) {
							atomicCompileOk.store(false, std::memory_order_relaxed);
							return;
						}
						SPIRVToMSLConversionConfiguration shaderConfig;
						initRTStageConversionConfig(shaderConfig,
													rj.entryPointName,
													rj.execModel,
													rj.mslName,
													rj.embeddedAHName,
													state->robustBufferAccess,
													state->hasIntersectionFnStage,
													state->hasIsectStage,
													state->maxRayPayloadSize,
													state->maxRayHitAttrSize,
													state->plainTraceFlagsMask,
													jobMask,
													activeBiasPtr,
													activeRedPtr);
						VkSpecializationInfo specInfo = {};
						const VkSpecializationInfo* pSpec = nullptr;
						if (rj.hasSpecInfo) {
							specInfo.mapEntryCount = static_cast<uint32_t>(rj.specEntries.size());
							specInfo.pMapEntries = rj.specEntries.data();
							specInfo.dataSize = rj.specData.size();
							specInfo.pData = rj.specData.data();
							pSpec = &specInfo;
						}
						compiledTravFuncs[j] = rj.retainedModule->getTwinMTLFunction(&shaderConfig, pSpec, state->livePipelineCache);
						jobMTLFns[j] = compiledTravFuncs[j].getMTLFunction();
						if (!jobMTLFns[j]) {
							atomicCompileOk.store(false, std::memory_order_relaxed);
							return;
						}
						const auto& funcRslts = compiledTravFuncs[j].shaderConversionResults;
						if (funcRslts.needsSwizzleBuffer || funcRslts.needsBufferSizeBuffer || (mvkRTPipeTestNoDynamicOffsets() && funcRslts.needsDynamicOffsetBuffer)) {
							atomicCompileOk.store(false, std::memory_order_relaxed);
							return;
						}
						if (funcRslts.needsSamplerRecordsBuffer) {
							atomicTravNeedsSR.store(true, std::memory_order_relaxed);
						}
					};

					if (travJobIndices.size() > 1) {
						const size_t* pTrav = travJobIndices.data();
						dispatch_apply(travJobIndices.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
							@autoreleasepool { runTravTwinJob(pTrav[ti]); }
						});
					} else {
						for (size_t j : travJobIndices) {
							runTravTwinJob(j);
						}
					}
					compileOk = atomicCompileOk.load(std::memory_order_acquire);
					newNeedsSR = atomicTravNeedsSR.load(std::memory_order_acquire);
				}

				if (compileOk) {
					SPIRVToMSLConversionResult monoResult;
					uint32_t badStageIdx = 0;
					const char* badBufName = nullptr;
					compileOk = mvkBuildMonolithicRTMsl(monoJobs, state->stageTableIndex, (monoJobs.size() > 1),
					                                    mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
					                                    state->outlineChitDispatch, mvkRTPipeTestNoChitOutline(),
					                                    state->outlineCallableDispatch, state->wantPerCallableOutline,
					                                    state->anyStageReachesCallable,
					                                    monoResult, badStageIdx, badBufName);
					if (compileOk) {
						newNeedsSR = newNeedsSR || monoResult.resultInfo.needsSamplerRecordsBuffer;
						MVKSamplerReductionCompileSink* sink = new MVKSamplerReductionCompileSink(_device);
						MVKShaderLibrary* twinLib = new MVKShaderLibrary(sink, monoResult, false);
						MVKMTLFunction twinFunc = twinLib->getMTLFunction(nullptr, nullptr, nullptr, nullptr);
						id<MTLFunction> twinSchedFn = twinFunc.getMTLFunction();
						if (!twinSchedFn) {
							compileOk = false;
						} else {
							uint32_t stageCnt = (uint32_t)state->stageBits.size();
							MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];
							plDesc.computeFunction = twinSchedFn;
							if (state->hasIntersectionFnStage) {
								MTLLinkedFunctions* linkedFns = [MTLLinkedFunctions linkedFunctions];
								NSMutableArray<id<MTLFunction>>* fns = [NSMutableArray arrayWithCapacity: travJobIndices.size()];
								for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
									if (state->stageCanonical[stageIdx] != stageIdx) { continue; }
									VkShaderStageFlagBits st = state->stageBits[stageIdx];
									if (st != VK_SHADER_STAGE_ANY_HIT_BIT_KHR && st != VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { continue; }
									[fns addObject: jobMTLFns[state->stageJobIdx[stageIdx]]];
								}
								for (const auto& ep : state->embeddedPairs) {
									[fns addObject: jobMTLFns[ep.isectJobIdx]];
								}
								linkedFns.functions = fns;
								if (!state->embeddedPairs.empty()) {
									NSMutableArray<id<MTLFunction>>* privateFns = [NSMutableArray arrayWithCapacity: state->embeddedPairs.size()];
									for (const auto& ep : state->embeddedPairs) {
										[privateFns addObject: jobMTLFns[ep.ahJobIdx]];
									}
									linkedFns.privateFunctions = privateFns;
								}
								plDesc.linkedFunctions = linkedFns;
							} else {
								plDesc.linkedFunctions = nil;
							}
							plDesc.maxCallStackDepth = state->maxCallStackDepth;
							if (state->maxTotalThreadsPerThreadgroup > 0) {
								plDesc.maxTotalThreadsPerThreadgroup = state->maxTotalThreadsPerThreadgroup;
							}
							NSString* layoutName = _layout->copyDebugName();
							setMetalObjectLabel(plDesc, layoutName);
							[layoutName release];
							newPSO = compileLazyTwinRTComputePipeline(sink, plDesc);
							[plDesc release];
							if (!newPSO) {
								compileOk = false;
							} else if (state->hasIntersectionFnStage) {
								bool zeroPatch = mvkSamplerReductionTestZeroSBTPatch();
								auto addHandlePair = [&](uint64_t plainID, uint64_t loweredID) {
									if (plainID == 0 || loweredID == 0) { return; }
									for (const auto& hp : newHandlePairs) {
										if (hp.plainID == plainID) { return; }
									}
									newHandlePairs.push_back({plainID, zeroPatch ? 0ull : loweredID});
								};
								for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
									VkShaderStageFlagBits st = state->stageBits[stageIdx];
									if (st != VK_SHADER_STAGE_ANY_HIT_BIT_KHR && st != VK_SHADER_STAGE_INTERSECTION_BIT_KHR) { continue; }
									id<MTLFunctionHandle> fnHandle = [newPSO functionHandleWithFunction: jobMTLFns[state->stageJobIdx[stageIdx]]];
									if (!fnHandle) {
										compileOk = false;
										break;
									}
									uint64_t loweredID = 0;
									MTLResourceID fnID = fnHandle.gpuResourceID;
									memcpy(&loweredID, &fnID, sizeof(uint64_t));
									addHandlePair(state->plainStageIsectFnIDs[stageIdx], loweredID);
								}
								if (compileOk) {
									for (size_t pairIdx = 0; pairIdx < state->embeddedPairs.size(); pairIdx++) {
										id<MTLFunctionHandle> fnHandle = [newPSO functionHandleWithFunction: jobMTLFns[state->embeddedPairs[pairIdx].isectJobIdx]];
										if (!fnHandle) {
											compileOk = false;
											break;
										}
										uint64_t loweredID = 0;
										MTLResourceID fnID = fnHandle.gpuResourceID;
										memcpy(&loweredID, &fnID, sizeof(uint64_t));
										addHandlePair(state->plainPairIsectFnIDs[pairIdx], loweredID);
									}
								}
							}
						}
						twinLib->destroy();
						sink->destroy();
					}
				}
				if (!compileOk) {
					if (state->mtlDevice) {
						@synchronized (state->mtlDevice) {
							[newPSO release];
						}
					} else {
						[newPSO release];
					}
					newPSO = nil;
					newVFT = nil;
					newNeedsSR = false;
					newHandlePairs.clear();
					MVKLogError("Monolithic ray tracing lazy sampler-lowering twin (mask=0x%x) could not be compiled; falling back to primary pipeline.", ts.loweringMask);
				}
			}
			} else {
			@autoreleasepool {
				MVKSmallVector<MVKMTLFunction, 8> compiledFuncs;
				compiledFuncs.resize(jobCnt);
				MVKSmallVector<id<MTLFunction>, 8> jobMTLFns;
				jobMTLFns.resize(jobCnt);
				std::atomic<bool> atomicCompileOk{true};
				std::atomic<bool> atomicNeedsSR{false};

				auto runTwinJob = [&](size_t j) {
					const auto& rj = state->jobs[j];
					uint8_t jobMask = mvkComputeEffectiveRTJobMask(
						rj.immutableMask,
						(rj.immutableMask | rj.mutableMask) & ts.loweringMask,
						rj.mutableLodBiasMask,
						activeBiasPtr,
						rj.mutableReductionMask,
						activeRedPtr);
					uint8_t primaryJobMask = mvkComputeEffectiveRTJobMask(
						rj.immutableMask,
						(rj.immutableMask | rj.mutableMask) & _primaryLoweringMask,
						rj.mutableLodBiasMask,
						&_primaryLodBiasMask,
						rj.mutableReductionMask,
						&_primaryReductionMask);
					bool canReusePrimary = (jobMask == primaryJobMask) &&
						((jobMask & kMVKSamplerLowerLodBias) == 0 ||
						 mvkSamplerTestCoupleReductionAndBias() ||
						 (*activeBiasPtr == _primaryLodBiasMask)) &&
						((jobMask & kMVKSamplerLowerReduction) == 0 ||
						 mvkSamplerTestCoupleReductionAndBias() ||
						 (*activeRedPtr == _primaryReductionMask));
					if (canReusePrimary) {
						jobMTLFns[j] = rj.primaryMTLFunction;
						if (!jobMTLFns[j]) {
							atomicCompileOk.store(false, std::memory_order_relaxed);
							return;
						}
						if (rj.primaryNeedsSamplerRecordsBuffer) {
							atomicNeedsSR.store(true, std::memory_order_relaxed);
						}
						return;
					}
					if (!rj.retainedModule) {
						atomicCompileOk.store(false, std::memory_order_relaxed);
						return;
					}

					SPIRVToMSLConversionConfiguration shaderConfig;
					initRTStageConversionConfig(shaderConfig,
												rj.entryPointName,
												rj.execModel,
												rj.mslName,
												rj.embeddedAHName,
												state->robustBufferAccess,
												state->hasIntersectionFnStage,
												state->hasIsectStage,
												state->maxRayPayloadSize,
												state->maxRayHitAttrSize,
												state->plainTraceFlagsMask,
												jobMask,
												activeBiasPtr,
												activeRedPtr);

					VkSpecializationInfo specInfo = {};
					const VkSpecializationInfo* pSpec = nullptr;
					if (rj.hasSpecInfo) {
						specInfo.mapEntryCount = static_cast<uint32_t>(rj.specEntries.size());
						specInfo.pMapEntries = rj.specEntries.data();
						specInfo.dataSize = rj.specData.size();
						specInfo.pData = rj.specData.data();
						pSpec = &specInfo;
					}

					compiledFuncs[j] = rj.retainedModule->getTwinMTLFunction(&shaderConfig, pSpec, state->livePipelineCache);
					jobMTLFns[j] = compiledFuncs[j].getMTLFunction();
					if (!jobMTLFns[j]) {
						atomicCompileOk.store(false, std::memory_order_relaxed);
						return;
					}
					const auto& funcRslts = compiledFuncs[j].shaderConversionResults;
					if (funcRslts.needsSwizzleBuffer || funcRslts.needsBufferSizeBuffer || (mvkRTPipeTestNoDynamicOffsets() && funcRslts.needsDynamicOffsetBuffer)) {
						atomicCompileOk.store(false, std::memory_order_relaxed);
						return;
					}
					if (funcRslts.needsSamplerRecordsBuffer) {
						atomicNeedsSR.store(true, std::memory_order_relaxed);
					}
				};

				bool parallelizeJobs = (jobCnt > 1);
				if (parallelizeJobs) {
					dispatch_apply(jobCnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
						@autoreleasepool { runTwinJob(j); }
					});
				} else {
					for (size_t j = 0; j < jobCnt; j++) {
						runTwinJob(j);
					}
				}
				compileOk = atomicCompileOk.load(std::memory_order_acquire);
				newNeedsSR = atomicNeedsSR.load(std::memory_order_acquire);

				if (compileOk) {
					NSError* err = nil;
					id<MTLFunction> schedFunc = nil;
					MVKSamplerReductionCompileSink* hybridTwinSink = nullptr;
					MVKShaderLibrary* hybridTwinLib = nullptr;
					MVKMTLFunction hybridTwinFunc = MVKMTLFunctionNull;
					if (state->isHybrid) {
						MVKSmallVector<MVKMonolithicRTJobDesc, 8> hybridJobs;
						for (size_t j = 0; j < jobCnt; j++) {
							const auto& rj = state->jobs[j];
							if (!rj.isHybridInlinedJob) { continue; }
							if (!rj.retainedModule) { compileOk = false; break; }
							uint8_t jobMask = mvkComputeEffectiveRTJobMask(
								rj.immutableMask,
								(rj.immutableMask | rj.mutableMask) & ts.loweringMask,
								rj.mutableLodBiasMask, activeBiasPtr,
								rj.mutableReductionMask, activeRedPtr);
							VkSpecializationInfo specInfo = {};
							const VkSpecializationInfo* pSpec = nullptr;
							if (rj.hasSpecInfo) {
								specInfo.mapEntryCount = static_cast<uint32_t>(rj.specEntries.size());
								specInfo.pMapEntries = rj.specEntries.data();
								specInfo.dataSize = rj.specData.size();
								specInfo.pData = rj.specData.data();
								pSpec = &specInfo;
							}
							hybridJobs.emplace_back();
							auto& dst = hybridJobs.back();
							dst.module = rj.retainedModule;
							dst.stageIdx = rj.stageIdx;
							dst.execModel = rj.execModel;
							dst.entryPointName = rj.entryPointName;
							dst.mslName = rj.mslName;
							dst.pSpecInfo = pSpec;
							initRTStageConversionConfig(dst.config, dst.entryPointName, dst.execModel, dst.mslName, "",
							                            state->robustBufferAccess, state->hasIntersectionFnStage, state->hasIsectStage,
							                            state->maxRayPayloadSize, state->maxRayHitAttrSize, state->plainTraceFlagsMask,
							                            jobMask, activeBiasPtr, activeRedPtr);
							dst.config.options.mslOptions.rt_monolithic_stage = true;
							dst.module->prepareShaderConfig(&dst.config, pSpec);
							mvkApplyMonolithicSpecConstants(dst.module, dst.config, pSpec);
							dst.pSpecInfo = nullptr;
						}
						if (compileOk && !hybridJobs.empty()) {
							SPIRVToMSLConversionResult hybResult;
							uint32_t badStageIdx = 0;
							const char* badBufName = nullptr;
							compileOk = mvkBuildHybridRTMsl(hybridJobs, state->stageTableIndex, (hybridJobs.size() > 1),
							                                mvkRTPipeTestNoNullRecordGuard(), mvkRTPipeTestNoGridClamp(),
							                                state->inlineMiss, state->needsRaygenTelemetry,
							                                hybResult, badStageIdx, badBufName);
							if (compileOk) {
								newNeedsSR = newNeedsSR || hybResult.resultInfo.needsSamplerRecordsBuffer;
								hybridTwinSink = new MVKSamplerReductionCompileSink(_device);
								hybridTwinLib = new MVKShaderLibrary(hybridTwinSink, hybResult, false);
								hybridTwinFunc = hybridTwinLib->getMTLFunction(nullptr, nullptr, nullptr, nullptr);
								schedFunc = hybridTwinFunc.getMTLFunction();
							}
						} else {
							compileOk = false;
						}
					} else {
						schedFunc = _device->getRTSchedulerMTLFunction(&err, _rtSoftwareTraversal, state->needsRaygenTelemetry);
					}
					if (!schedFunc) {
						compileOk = false;
					} else {
						uint32_t stageCnt = (uint32_t)state->stageBits.size();
						MTLLinkedFunctions* linkedFns = [MTLLinkedFunctions linkedFunctions];
						NSMutableArray<id<MTLFunction>>* fns = [NSMutableArray arrayWithCapacity: stageCnt + state->embeddedPairs.size()];
						for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
							if (state->stageCanonical[stageIdx] != stageIdx) { continue; }
							[fns addObject: jobMTLFns[state->stageJobIdx[stageIdx]]];
						}
						for (const auto& ep : state->embeddedPairs) {
							[fns addObject: jobMTLFns[ep.isectJobIdx]];
						}
						linkedFns.functions = fns;
						if (!state->embeddedPairs.empty()) {
							NSMutableArray<id<MTLFunction>>* privateFns = [NSMutableArray arrayWithCapacity: state->embeddedPairs.size()];
							for (const auto& ep : state->embeddedPairs) {
								[privateFns addObject: jobMTLFns[ep.ahJobIdx]];
							}
							linkedFns.privateFunctions = privateFns;
						}

						MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];
						plDesc.computeFunction = schedFunc;
						plDesc.linkedFunctions = linkedFns;
						plDesc.maxCallStackDepth = state->maxCallStackDepth;
						if (state->maxTotalThreadsPerThreadgroup > 0) {
							plDesc.maxTotalThreadsPerThreadgroup = state->maxTotalThreadsPerThreadgroup;
						}
						NSString* layoutName = _layout->copyDebugName();
						setMetalObjectLabel(plDesc, layoutName);
						[layoutName release];

						MVKSamplerReductionCompileSink* sink = new MVKSamplerReductionCompileSink(_device);
						newPSO = compileLazyTwinRTComputePipeline(sink, plDesc);
						sink->destroy();
						[plDesc release];

						if (!newPSO) {
							compileOk = false;
						} else {
							MTLVisibleFunctionTableDescriptor* vftDesc = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
							vftDesc.functionCount = std::max(state->visibleFnCnt, 1u);
							newVFT = [newPSO newVisibleFunctionTableWithDescriptor: vftDesc];
							if (!newVFT) {
								compileOk = false;
							} else {
								bool zeroPatch = mvkSamplerReductionTestZeroSBTPatch();
								auto addHandlePair = [&](uint64_t plainID, uint64_t loweredID) {
									if (plainID == 0 || loweredID == 0) { return; }
									for (const auto& hp : newHandlePairs) {
										if (hp.plainID == plainID) { return; }
									}
									newHandlePairs.push_back({plainID, zeroPatch ? 0ull : loweredID});
								};
								for (uint32_t stageIdx = 0; stageIdx < stageCnt; stageIdx++) {
									id<MTLFunctionHandle> fnHandle = [newPSO functionHandleWithFunction: jobMTLFns[state->stageJobIdx[stageIdx]]];
									if (!fnHandle) {
										compileOk = false;
										break;
									}
									switch (state->stageBits[stageIdx]) {
										case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
										case VK_SHADER_STAGE_MISS_BIT_KHR:
										case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:
										case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
											[newVFT setFunction: fnHandle atIndex: state->stageTableIndex[stageIdx]];
											break;
										default: {
											if (_rtSoftwareTraversal) {
												[newVFT setFunction: fnHandle atIndex: state->stageTableIndex[stageIdx]];
												break;
											}
											uint64_t loweredID = 0;
											MTLResourceID fnID = fnHandle.gpuResourceID;
											memcpy(&loweredID, &fnID, sizeof(uint64_t));
											addHandlePair(state->plainStageIsectFnIDs[stageIdx], loweredID);
											break;
										}
									}
								}
								if (compileOk) {
									for (size_t pairIdx = 0; pairIdx < state->embeddedPairs.size(); pairIdx++) {
										id<MTLFunctionHandle> fnHandle = [newPSO functionHandleWithFunction: jobMTLFns[state->embeddedPairs[pairIdx].isectJobIdx]];
										if (!fnHandle) {
											compileOk = false;
											break;
										}
										uint64_t loweredID = 0;
										MTLResourceID fnID = fnHandle.gpuResourceID;
										memcpy(&loweredID, &fnID, sizeof(uint64_t));
										addHandlePair(state->plainPairIsectFnIDs[pairIdx], loweredID);
									}
								}
							}
						}
					}
					if (hybridTwinLib) { hybridTwinLib->destroy(); }
					if (hybridTwinSink) { hybridTwinSink->destroy(); }
				}
				if (!compileOk) {
					if (state->mtlDevice) {
						@synchronized (state->mtlDevice) {
							[newVFT release];
							[newPSO release];
						}
					} else {
						[newVFT release];
						[newPSO release];
					}
					newVFT = nil;
					newPSO = nil;
					newNeedsSR = false;
					newHandlePairs.clear();
					MVKLogError("Ray tracing lazy sampler-lowering twin (mask=0x%x) could not be compiled; falling back to primary pipeline.", ts.loweringMask);
				}
			}
			}

			{
				std::lock_guard<std::mutex> guard(ts.waitLock);
				ts.loweredPipelineState = newPSO;
				ts.loweredVisibleFunctionTable = newVFT;
				ts.loweredNeedsSamplerRecordsBuffer = newNeedsSR;
				ts.handlePairs = std::move(newHandlePairs);
				if (newPSO) {
					ts.compiledBiasMask = targetBiasMask;
					ts.compiledReductionMask = targetRedMask;
				}
				ts.compileState.store(2, std::memory_order_release);
			}
			ts.waitCV.notify_all();

			if (newPSO) {
				if (slot == MVKSamplerLoweringSlot::TwinC13 || slot == MVKSamplerLoweringSlot::TwinC13Wide) {
					mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
				} else if (slot == MVKSamplerLoweringSlot::TwinRed || slot == MVKSamplerLoweringSlot::TwinRedWide) {
					mvkRecordLiveCachePipelineReductionMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledReductionMask);
					if (mvkAnySamplerBit(ts.compiledBiasMask)) {
						mvkRecordLiveCachePipelineLodBiasMask(state->livePipelineCache, state->pipelineLoweringKey, ts.compiledBiasMask);
					}
				}
			}

			bool releaseNow = false;
			if (slotActive) {
				std::lock_guard<std::mutex> relGuard(state->retainReleaseLock);
				uint8_t clearBits = static_cast<uint8_t>(1u << slotIdx);
				if (slot == MVKSamplerLoweringSlot::TwinC13 && newPSO &&
				    state->slots[1].compileState.load(std::memory_order_acquire) == 0 &&
				    mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask)) {
					state->slots[1].needed.store(false, std::memory_order_release);
					clearBits |= static_cast<uint8_t>(1u << 1);
				}
				if (slot == MVKSamplerLoweringSlot::TwinRed && newPSO &&
				    state->slots[3].compileState.load(std::memory_order_acquire) == 0 &&
				    mvkCoversSamplerMask(state->usedMutableReductionMask, ts.compiledReductionMask) &&
				    ((state->slots[3].loweringMask & kMVKSamplerLowerLodBias) == 0 ||
				     mvkCoversSamplerMask(state->usedMutableLodBiasMask, ts.compiledBiasMask))) {
					state->slots[3].needed.store(false, std::memory_order_release);
					clearBits |= static_cast<uint8_t>(1u << 3);
				}
				state->pendingModuleSlotsMask &= static_cast<uint8_t>(~clearBits);
				releaseNow = (state->pendingModuleSlotsMask == 0);
			}
			if (releaseNow) {
				state->releaseCompileInputs();
			}
		} else {
			std::unique_lock<std::mutex> waitGuard(ts.waitLock);
			ts.waitCV.wait(waitGuard, [&] { return ts.compileState.load(std::memory_order_acquire) == 2; });
		}
		return ts.loweredPipelineState != nil;
	};

	const bool needRed = ((dynReq.needsMask & kMVKSamplerLowerReduction) != 0) &&
	                     !mvkCoversSamplerMask(dynReq.activeReductionMask, _primaryReductionMask);
	const bool needBias = ((dynReq.needsMask & kMVKSamplerLowerLodBias) != 0) &&
	                      !mvkCoversSamplerMask(dynReq.activeLodBiasMask, _primaryLodBiasMask);
	if (needRed) {
		if (state->slots[2].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinRed, &dynReq.activeLodBiasMask, &dynReq.activeReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeReductionMask, state->slots[2].compiledReductionMask) &&
		    (((dynReq.needsMask & kMVKSamplerLowerLodBias) == 0) ||
		     mvkCoversSamplerMask(dynReq.activeLodBiasMask, state->slots[2].compiledBiasMask))) {
			return fillSlotOutputs(MVKSamplerLoweringSlot::TwinRed, state->slots[2]);
		}
		if (state->slots[3].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinRedWide, &state->usedMutableLodBiasMask, &state->usedMutableReductionMask)) {
			return fillSlotOutputs(MVKSamplerLoweringSlot::TwinRedWide, state->slots[3]);
		}
	}
	if (needBias && !needRed) {
		if (state->slots[0].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinC13, &dynReq.activeLodBiasMask, &_primaryReductionMask) &&
		    mvkCoversSamplerMask(dynReq.activeLodBiasMask, state->slots[0].compiledBiasMask)) {
			return fillSlotOutputs(MVKSamplerLoweringSlot::TwinC13, state->slots[0]);
		}
		if (state->slots[1].needed.load(std::memory_order_acquire) &&
		    ensureSlot(MVKSamplerLoweringSlot::TwinC13Wide, &state->usedMutableLodBiasMask, &_primaryReductionMask)) {
			return fillSlotOutputs(MVKSamplerLoweringSlot::TwinC13Wide, state->slots[1]);
		}
	}
	return MVKSamplerLoweringSlot::Primary;
}

void MVKRayTracingPipeline::pollAndPersistRaygenTelemetry() {
	if (!_raygenTelemetrySlot || !_device) { return; }
	uint64_t obs = _raygenTelemetrySlot->readObservedMask() & _raygenTelemetrySlot->validRaygenMask;
	if (obs == 0) { return; }
	uint64_t prev = _persistedTelemetryMask.load(std::memory_order_relaxed);
	if ((obs & ~prev) == 0) { return; }
	uint64_t old = _persistedTelemetryMask.fetch_or(obs, std::memory_order_relaxed);
	if ((obs & ~old) != 0) {
		_device->recordPersistentActive2DRaygenMask(_raygenTelemetrySlot->pipelineKey, old | obs, false);
	}
}

MVKRayTracingPipeline::~MVKRayTracingPipeline() {
	if (_raygenTelemetrySlot) {
		uint64_t obs = _raygenTelemetrySlot->readObservedMask() & _raygenTelemetrySlot->validRaygenMask;
		if (obs != 0 && _device) {
			_device->recordPersistentActive2DRaygenMask(_raygenTelemetrySlot->pipelineKey, obs, true);
		}
		// Release-store after VUID-vkDestroyPipeline-pipeline-00765 GPU quiescence so caches
		// synchronize-with pipeline destruction before performing the final telemetry harvest.
		_raygenTelemetrySlot->pipelineDestroyed.store(true, std::memory_order_release);
	}
	MVKSmallVector<id, 16> loweredMetalObjs;
	if (_samplerLowering) {
		_samplerLowering->releaseCompileInputs();
		for (auto& slot : _samplerLowering->slots) {
			slot.detachPSOs(loweredMetalObjs);
		}
	}
	@synchronized (getMTLDevice()) {
		for (id obj : loweredMetalObjs) {
			[obj release];
		}
		[_visibleFunctionTable release];
		[_mtlPipelineState release];
	}
	_samplerLowering.reset();
	for (MVKShaderModule* module : _ownedModules) {
		if (module) { module->destroy(); }
	}
	for (auto& rs : _libStages) {
		if ( !rs.module ) { continue; }
		if (rs.ownsModule) { rs.module->destroy(); }
		else if (rs.retainedForLib) { rs.module->releaseFromLibrary(); }
		else { rs.module->release(); }
	}
}

VkResult MVKRayTracingPipeline::getShaderGroupHandles(uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void* pData) {
	// ⚠ SUBTRACTING FORM, NOT `firstGroup + groupCount > size`. Both parameters are uint32_t and
	// uint32_t is unsigned int here, so no integer promotion applies and the sum is MODULAR — it
	// widens to size_t only at the comparison, by which point the wrap has already happened.
	// firstGroup = 0xFFFFFFFF with groupCount = 1 sums to 0, passes a summed guard, and the memcpy
	// below then reads from &_groupHandles[0xFFFFFFFF] — 128 GiB past the data pointer, so
	// EXC_BAD_ACCESS (ExitProcess(3) under Wine). The dataSize guard does NOT cover this: copySize
	// is 32 bytes there, exactly the advertised shaderGroupHandleSize, so the most ordinary
	// conforming caller passes it. That guard bounds HOW MUCH is copied, never WHERE FROM.
	// The left disjunct short-circuits, so the subtraction cannot underflow. Ray-tracing
	// ray-tracing validation; the same shape and the same fix appear at MVKPipelineLayout::boundsCheckBindOp.
	if (firstGroup > _groupHandles.size() || groupCount > _groupHandles.size() - firstGroup) {
		// Print the two operands separately: "%u" of firstGroup + groupCount would report the
		// WRAPPED end, i.e. a smaller number than firstGroup, in the message about the overflow.
		return reportError(VK_ERROR_INITIALIZATION_FAILED,
						   "vkGetRayTracingShaderGroupHandlesKHR(): Requested groups [%u, +%u) exceed the %zu groups in this pipeline.",
						   firstGroup, groupCount, _groupHandles.size());
	}
	size_t copySize = groupCount * sizeof(MVKRayTracingShaderGroupHandle);
	if (dataSize < copySize) {
		return reportError(VK_ERROR_INITIALIZATION_FAILED,
						   "vkGetRayTracingShaderGroupHandlesKHR(): dataSize (%zu) is smaller than %u groups of %zu bytes.",
						   dataSize, groupCount, sizeof(MVKRayTracingShaderGroupHandle));
	}
	memcpy(pData, &_groupHandles[firstGroup], copySize);
	return VK_SUCCESS;
}

VkDeviceSize MVKRayTracingPipeline::getShaderGroupStackSize(uint32_t group, VkShaderGroupShaderKHR groupShader) {
	if (group >= _groupHandles.size()) { return 0; }
	const auto& handle = _groupHandles[group];
	uint32_t fnIndex = kMVKRTShaderIndexUnused;
	switch (groupShader) {
		case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
			// fnIndex[0] is the general shader only in general groups (in hit
			// groups it holds the closest-hit shader), so filter by group kind.
			if (handle.kind == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) { fnIndex = handle.fnIndex[0]; }
			break;
		case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
			if (handle.kind != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) { fnIndex = handle.fnIndex[0]; }
			break;
		case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
			fnIndex = handle.fnIndex[1];
			break;
		case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
			fnIndex = handle.fnIndex[2];
			break;
		default:
			break;
	}
	if (fnIndex == kMVKRTShaderIndexUnused) { return 0; }

	// Metal exposes no per-function stack sizes, so these are modeled from what
	// actually rides a stage's stack frame in this implementation (documented in
	// internal architecture). They only inform the app's
	// vkCmdSetRayTracingPipelineStackSizeKHR value, which is a no-op here (the
	// scheduler sizes maxCallStackDepth itself), so self-consistency is what
	// matters, not byte accuracy.
	constexpr VkDeviceSize kBaseFrame = 256;		// locals/spill estimate for one stage frame
	constexpr VkDeviceSize kTraceCtxSave = 224;		// spvTraceRay's save/restore of the current-ray/hit context block
	// ⚠ THE TRAVERSAL RECORD'S hitAttributes FIELD SHRANK AND THIS CONSTANT DID NOT
	// FOLLOW IT, deliberately. This models the TRACING stage's own frame, where the buffer is the
	// emitted `uchar spvLocalHitAttrs[32]` — `thread` storage the invocation owns, not part of the
	// ray_data record, and unchanged by F3 (shrinking it buys none of the traversal-throughput the
	// measurement found, which is why the converter leaves it alone). A model that shrank here
	// would be describing something that did not.
	constexpr VkDeviceSize kHitAttributes = 32;		// per-trace hit-attribute buffer (maxRayHitAttributeSize)
	// spvTravPayload minus its appPayload tail, MEASURED under the Metal compiler
	// (earlier; `xcrun metal -std=metal3.0`, static_assert on the emitted shape):
	// ulong schedulerParams [0,8), ulong vk_tlas [8,16) (inline-header layout, in the alignment hole),
	// uint3 launchId [16,32), appPayload[N] from 32, uchar hitAttributes[M] from 32+N, six
	// uints, sizeof rounded to 16 = round16(56 + M) + N. So the fixed part is 96 at the MAXIMUM
	// M of 32 — `sizeof(cur<64>) - 64 == 96` holds and `== 208` does not; 208 was the
	// legacy shape this struct replaced and stayed here for two months, generous rather
	// than wrong-side (backlog , closed by ).
	//
	// ⚠ M is per-pipeline (8, 16/24 or 32 -> a fixed part of 64, 80 or 96) and
	// swaps the two fields' order so the byte-granular one comes last. This constant STAYS AT THE
	// MAXIMUM: it is a model input for a query that is advisory here (the scheduler sizes
	// maxCallStackDepth itself), 96 is a correct upper bound for every pipeline since M <= 32, and
	// keep the struct layout in sync with the scheduler MSL definition.
	// provenance is the measurement above. The payload half below uses reduced sizing, because there
	// the floor itself moved and the two must not disagree about the same field.
	constexpr VkDeviceSize kTravPayloadFixed = 96;
	VkDeviceSize payloadSize = mvkRTTravPayloadCapacity(_maxPipelineRayPayloadSize);
	switch (groupShader) {
		case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
		case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
			// Raygen/miss/closest-hit can trace (payload + attrs + context save per
			// nested call live in the caller's frame); callables are cheaper but a
			// general group can't be told apart from raygen here, so keep one bound.
			return kBaseFrame + payloadSize + kHitAttributes + kTraceCtxSave;
		case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
		case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
			// Traversal-time stages run below the tracing stage's intersect() call
			// with the ray_data traversal payload (which embeds the app payload copy).
			return kBaseFrame + kTravPayloadFixed + payloadSize;
		default:
			return 0;
	}
}


#pragma mark -
#pragma mark MVKPipelineCache

// Diagnostics for the unlocked cache-miss compile below. Both are read once
// (getenv, not MVKConfig — MVKConfig is not populated on all paths in external loaders) and are off
// in every unarmed process.
//
// MVK_PIPECACHE_TEST_OBS_ADOPT=1 emits one record per cache-miss resolution on stderr:
//
//     PCSTAT pid=<n> path=insert|adopt
//
// Distinguishes adopting a winning concurrent insert from an ordinary fast-path cache hit
// (both set VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT).
static bool mvkPipeCacheTestObsAdopt() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool obs = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_OBS_ADOPT");
		return mvkTestKnobOn(s);
	}();
	return obs;
#else
	return false;
#endif
}

// MVK_PIPECACHE_TEST_DESTROY_WINNER=1 inverts the adopt branch's resolution: it destroys the
// library that WON the race (and is already in the cache, and is about to be returned to this
// caller and to every later lookup) instead of this thread's redundant copy. The cache-miss diagnostic's
// diagnostic — it is what "adopt the winner" would mean if the two pointers were confused,
// and it is a use-after-free on a live, shared cache entry.
static bool mvkPipeCacheTestDestroyWinner() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool destroyWinner = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_DESTROY_WINNER");
		return mvkTestKnobOn(s);
	}();
	return destroyWinner;
#else
	return false;
#endif
}

// Return a shader library from the specified shader conversion configuration sourced from the
// specified shader module. On the internally synchronized path, the cache lock covers only
// lookup and insertion: the SPIR-V conversion and the Metal compile of a cache miss run
// unlocked, so concurrent pipeline creations (including the parallel RT stage compiles)
// convert and compile simultaneously instead of serializing on the cache. Two threads
// missing on the same configuration may both compile it; the loser's library is discarded
// at insertion (correctness-safe, and rare enough that it is only debug-logged).
MVKShaderLibrary* MVKPipelineCache::getShaderLibrary(SPIRVToMSLConversionConfiguration* pContext,
													 MVKShaderModule* shaderModule,
													 MVKPipeline* pipeline,
													 VkPipelineCreationFeedback* pShaderFeedback,
													 uint64_t startTime,
													 MVKVulkanAPIDeviceObject* compileErrorOwner,
													 MVKDeferredCompileDiagnostics* pDeferredDiag) {
	if (_isExternallySynchronized) {
		return getShaderLibraryImpl(pContext, shaderModule, pipeline, pShaderFeedback, startTime, compileErrorOwner, pDeferredDiag);
	}

	{
		lock_guard<mutex> lock(_shaderCacheLock);
		MVKShaderLibrary* shLib = getShaderLibraryCache(shaderModule->getKey())->findShaderLibrary(pContext, pShaderFeedback, startTime);
		if (shLib) {
			if (pShaderFeedback) { mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT); }
			return shLib;
		}
	}

	if (pipeline && pipeline->shouldFailOnPipelineCompileRequired()) { return nullptr; }

	SPIRVToMSLConversionResult conversionResult;
	if ( !shaderModule->convert(pContext, conversionResult, pipeline == nullptr) ) { return nullptr; }
	MVKVulkanAPIDeviceObject* errOwner = compileErrorOwner ? compileErrorOwner : static_cast<MVKVulkanAPIDeviceObject*>(pipeline);
	MVKShaderLibrary* newLib = new MVKShaderLibrary(this, conversionResult, true, errOwner, pDeferredDiag);	// Metal compile, unlocked
	if (!newLib->hasValidMTLLibrary()) {
		newLib->destroy();
		if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
		return nullptr;
	}

	lock_guard<mutex> lock(_shaderCacheLock);
	MVKShaderLibraryCache* slCache = getShaderLibraryCache(shaderModule->getKey());
	MVKShaderLibrary* winLib = slCache->findShaderLibrary(pContext, nullptr, getPerformanceTimestamp());
	if (mvkPipeCacheTestObsAdopt()) {
		fprintf(stderr, "PCSTAT pid=%d path=%s\n", (int)getpid(), winLib ? "adopt" : "insert");
		fflush(stderr);
	}
	if (winLib) {
		// Another thread inserted the same configuration while we compiled; adopt the winner.
		MVKLogDebug("Discarding shader library compiled concurrently with an identical one.");
		if (mvkPipeCacheTestDestroyWinner()) { winLib->destroy(); }		// diagnostic: free the live entry
		else                                 { newLib->destroy(); }
		if (pShaderFeedback) {
			mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
			pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
		}
		return winLib;
	}
	slCache->addShaderLibrary(pContext, newLib);
	markDirty();
	if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
	return newLib;
}

MVKMTLFunction MVKPipelineCache::getMonolithicRTFunction(MVKShaderModuleKey monolithicKey,
														 SPIRVToMSLConversionConfiguration* pContext,
														 const std::function<bool(SPIRVToMSLConversionResult&)>& buildMSL,
														 MVKPipeline* pipeline,
														 VkPipelineCreationFeedback* pShaderFeedback,
														 uint64_t startTime,
														 std::string* pOutCachedMSL) {
	auto finishLib = [&](MVKShaderLibrary* shLib, bool setHitBit) -> MVKMTLFunction {
		if ( !shLib ) { return MVKMTLFunctionNull; }
		if (pOutCachedMSL) { shLib->decompressMSL(*pOutCachedMSL); }
		if (setHitBit && pShaderFeedback) {
			mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
		}
		MVKMTLFunction fn = shLib->getMTLFunction(nullptr, pShaderFeedback, nullptr, nullptr,
												  pipeline ? static_cast<MVKVulkanAPIDeviceObject*>(pipeline)
														   : static_cast<MVKVulkanAPIDeviceObject*>(this),
												  pipeline && pipeline->shouldFailOnPipelineCompileRequired());
		if (!fn.getMTLFunction() && pShaderFeedback) {
			pShaderFeedback->flags = 0;
			pShaderFeedback->duration = 0;
		}
		return fn;
	};

	if (_isExternallySynchronized) {
		MVKShaderLibraryCache* slCache = getShaderLibraryCache(monolithicKey);
		MVKShaderLibrary* shLib = slCache->findShaderLibrary(pContext, pShaderFeedback, startTime);
		if (shLib) { return finishLib(shLib, true); }
		if (pipeline && pipeline->shouldFailOnPipelineCompileRequired()) { return MVKMTLFunctionNull; }
		SPIRVToMSLConversionResult conversionResult;
		if (!buildMSL(conversionResult)) { return MVKMTLFunctionNull; }
		if (pOutCachedMSL) { *pOutCachedMSL = conversionResult.msl; }
		MVKShaderLibrary* newLib = slCache->addShaderLibrary(pContext, conversionResult, pipeline);
		if (newLib) { markDirty(); }
		if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
		return finishLib(newLib, false);
	}

	MVKShaderLibrary* shLib = nullptr;
	{
		lock_guard<mutex> lock(_shaderCacheLock);
		shLib = getShaderLibraryCache(monolithicKey)->findShaderLibrary(pContext, pShaderFeedback, startTime);
	}
	if (shLib) { return finishLib(shLib, true); }

	if (pipeline && pipeline->shouldFailOnPipelineCompileRequired()) { return MVKMTLFunctionNull; }

	SPIRVToMSLConversionResult conversionResult;
	if (!buildMSL(conversionResult)) { return MVKMTLFunctionNull; }
	if (pOutCachedMSL) { *pOutCachedMSL = conversionResult.msl; }
	MVKShaderLibrary* newLib = new MVKShaderLibrary(this, conversionResult, true, pipeline);	// Metal compile, unlocked
	if (!newLib->hasValidMTLLibrary()) {
		newLib->destroy();
		if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
		return MVKMTLFunctionNull;
	}

	MVKShaderLibrary* winLib = nullptr;
	{
		lock_guard<mutex> lock(_shaderCacheLock);
		MVKShaderLibraryCache* slCache = getShaderLibraryCache(monolithicKey);
		winLib = slCache->findShaderLibrary(pContext, nullptr, getPerformanceTimestamp());
		if (!winLib) {
			slCache->addShaderLibrary(pContext, newLib);
			markDirty();
		}
	}
	if (winLib) {
		MVKLogDebug("Discarding monolithic RT shader library compiled concurrently with an identical one.");
		newLib->destroy();
		return finishLib(winLib, true);
	}
	if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
	return finishLib(newLib, false);
}

MVKShaderLibrary* MVKPipelineCache::getShaderLibraryImpl(SPIRVToMSLConversionConfiguration* pContext,
														 MVKShaderModule* shaderModule,
														 MVKPipeline* pipeline,
														 VkPipelineCreationFeedback* pShaderFeedback,
														 uint64_t startTime,
														 MVKVulkanAPIDeviceObject* compileErrorOwner,
														 MVKDeferredCompileDiagnostics* pDeferredDiag) {
	bool wasAdded = false;
	MVKShaderLibraryCache* slCache = getShaderLibraryCache(shaderModule->getKey());
	MVKShaderLibrary* shLib = slCache->getShaderLibrary(pContext, shaderModule, pipeline, &wasAdded, pShaderFeedback, startTime, compileErrorOwner, pDeferredDiag);
	if (wasAdded) { markDirty(); }
	else if (shLib && pShaderFeedback) { mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT); }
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
	MVKPipelineCacheEntryTypeMTLBinaryArchive = 2,
	MVKPipelineCacheEntryTypeMTLBinaryArchiveRT = 3,	// additive: readers before this type stop cleanly at it
	MVKPipelineCacheEntryTypeSamplerLoweringMasks = 4,
	MVKPipelineCacheEntryTypeSamplerReductionMasks = 5,
	MVKPipelineCacheEntryTypeRTActive2DRaygenMasks = 6,
	MVKPipelineCacheEntryTypeSpecializedFunctionKeys = 7,
} MVKPipelineCacheEntryType;

// MTLBinaryArchive can only serialize to and rehydrate from a file URL.
static NSURL* mvkNewTempBinaryArchiveURL() {
	NSString* name = [NSString stringWithFormat: @"MVKBinaryArchive-%08x%08x.bin", arc4random(), arc4random()];
	return [NSURL fileURLWithPath: [NSTemporaryDirectory() stringByAppendingPathComponent: name]];
}

// Helper class to iterate through the shader libraries in a shader library cache in order to serialize them.
// Needs to support input of null shader library cache.
class MVKShaderCacheIterator : public MVKBaseObject {

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _pSLCache->getVulkanAPIObject(); };

protected:
	friend MVKPipelineCache;

	bool next() { return (++_index < (_pSLCache ? _pSLCache->_shaderLibraries.size() : 0)); }
	SPIRVToMSLConversionConfiguration& getShaderConversionConfig() { return _pSLCache->_shaderLibraries[_index].first; }
	MVKShaderLibrary* getShaderLibrary() { return _pSLCache->_shaderLibraries[_index].second; }
	MVKCompressor<std::string>& getCompressedMSL() { return _pSLCache->_shaderLibraries[_index].second->getCompressedMSL(); }
	SPIRVToMSLConversionResultInfo& getShaderConversionResultInfo() { return _pSLCache->_shaderLibraries[_index].second->_shaderConversionResultInfo; }
	MVKShaderCacheIterator(MVKShaderLibraryCache* pSLCache) : _pSLCache(pSLCache) {}

	MVKShaderLibraryCache* _pSLCache;
	size_t _count = 0;
	int32_t _index = -1;
};

// ⚠ SIZE POLLS ARE COALESCED, AND THE SAVE THAT FOLLOWS THEM STILL CARRIES EVERY GPU BINARY.
// Some titles call vkGetPipelineCacheData(cache, &n, NULL) after EVERY pipeline creation. Each
// such poll used to drain the archive-add queue and, because the archive had grown, re-serialize
// the whole MTLBinaryArchive under _shaderCacheLock — O(N) serializations of an archive of size
// O(N), all on the creating thread. While a burst is still adding (the archive-add request count
// moved since the previous poll, and the last add/dirty is under 250 ms old) a size poll now
// counts against the memoized archive snapshots instead (_dataSizeDeferredArchiveRefresh). The
// archive is refreshed — queue drained, archive re-serialized — on the first poll after a write,
// on a poll with no new add request since the previous one (the size query of a save), and once
// the cache has been quiet for 250 ms — uniformly whether or not a device persistent binary archive
// cache is active (avoiding repeated serializeToURL: + removeItemAtURL: relocation loss across
// mixed creates). A write that follows a deferred size poll reuses that size, so the app's
// two-call contract never sees a spurious VK_INCOMPLETE. writeData(ostream&, bool) itself is
// untouched; the deferral lives entirely in ensureDataSizeImpl().
static constexpr double kMVKPipeCachePollQuietWindowMs = 250.0;

bool MVKPipelineCache::allowArchiveRefreshLocked(const void* pData) {
	if (mvkPipeCacheTestForcePollSerialize()) { return true; }
	if (pData) { return !(_dataSize != 0 && _dataSizeDeferredArchiveRefresh); }
	if ( !_hasUnconsumedSizePoll ) { return true; }
	if ( !_binaryArchiveGate ) { return _dataSize != 0 && _dataSizeDeferredArchiveRefresh; }
	const uint64_t curEnqGen = _binaryArchiveGate->enqueueGeneration.load(std::memory_order_acquire);
	const bool backToBackPollSave = (_dataSize != 0 && _dataSizeDeferredArchiveRefresh &&
									 curEnqGen == _binaryArchiveGate->lastPollEnqueueGen);
	if (backToBackPollSave) { return true; }
	const uint64_t lastActTs = _binaryArchiveGate->lastActivityTimestamp.load(std::memory_order_acquire);
	return lastActTs > 0 && mvkGetElapsedMilliseconds(lastActTs) >= kMVKPipeCachePollQuietWindowMs;
}

VkResult MVKPipelineCache::writeData(size_t* pDataSize, void* pData) {
	VkResult rslt = VK_SUCCESS;
	std::string warning;			// captured under the lock, reported after it
	MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4> retiredSlots;
	// Async post-compile MTLBinaryArchive insertions are drained strictly OUTSIDE _shaderCacheLock
	// (zero lock-order inversions), and only when this call will refresh the archive. Whether it
	// will is decided under the lock, so the decision is re-taken after a drain: at most two passes.
	// Acquire _shaderCacheLock unconditionally: under Vulkan, neither vkGetPipelineCacheData
	// nor vkMergePipelineCaches::pSrcCaches requires external synchronization even when the
	// cache carries VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT.
	bool didDrain = (_archiveAddQueue == nil);
	for (uint32_t pass = 0; pass < 2; pass++) {
		bool needDrain = false;
		{
			lock_guard<mutex> lock(_shaderCacheLock);
			const bool allowArchiveRefresh = allowArchiveRefreshLocked(pData);
			if (allowArchiveRefresh && !didDrain) {
				needDrain = true;
			} else {
				const uint64_t curEnqGen = _binaryArchiveGate ? _binaryArchiveGate->enqueueGeneration.load(std::memory_order_acquire) : 0;
				rslt = writeDataImpl(pDataSize, pData, retiredSlots, allowArchiveRefresh);
				if (pDataSize && !pData && rslt == VK_SUCCESS) {
					if ( !_mtlBinaryArchiveData.empty() || !_mtlBinaryArchiveRTData.empty() ) { _hasUnconsumedSizePoll = true; }
					_dataSizeDeferredArchiveRefresh = !allowArchiveRefresh;
					if (_binaryArchiveGate) { _binaryArchiveGate->lastPollEnqueueGen = curEnqGen; }
				} else if (pDataSize && pData) {
					_hasUnconsumedSizePoll = false;
					_dataSizeDeferredArchiveRefresh = false;
				}
				warning.swap(_deferredArchiveWarning);
				std::string asyncWarn = takeAsyncArchiveWarning();
				if (warning.empty() && !asyncWarn.empty()) { warning = std::move(asyncWarn); }
			}
		}
		if ( !needDrain ) { break; }
		drainArchiveAddQueue();
		didDrain = true;
	}
	retiredSlots.clear();			// release retired 16B MTLBuffers strictly outside _shaderCacheLock
#if MVK_ENABLE_TEST_KNOBS
	if (mvkPipeCacheTestObsSerialize()) {
		mvkEmitPipeCacheSerializeObs(gMVKPipeCacheObsSerializeCount.load(std::memory_order_relaxed),
									 gMVKPipeCacheObsAsyncEnqueues.load(std::memory_order_relaxed),
									 gMVKPipeCacheObsSyncApplies.load(std::memory_order_relaxed));
	}
#endif
	// OUTSIDE the lock scope. reportWarning() ends in fprintf(stderr) AND broadcasts to
	// app-supplied debug callbacks, which are arbitrary app code and may re-enter this cache;
	// _shaderCacheLock is a plain std::mutex and is not reentrant.
	if ( !warning.empty() ) { reportWarning(VK_SUCCESS, "%s", warning.c_str()); }
	return rslt;
}

#if MVK_USE_CEREAL
// MVK_PIPECACHE_TEST_NO_WRITE_RECOUNT=1 skips ensureDataSizeImpl() in writeDataImpl() so
// the write path trusts the cached _dataSize value. Read once via getenv.
static bool mvkPipeCacheTestNoWriteRecount() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noRecount = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_NO_WRITE_RECOUNT");
		return mvkTestKnobOn(s);
	}();
	return noRecount;
#else
	return false;
#endif
}

// MVK_PIPECACHE_TEST_NO_ARCHIVE_MEMO=1 disables archive-snapshot memoization: markDirty()
// drops both snapshots and the counting pass re-serializes unconditionally. Read once via getenv.
static bool mvkPipeCacheTestNoArchiveMemo() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noMemo = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_NO_ARCHIVE_MEMO");
		return mvkTestKnobOn(s);
	}();
	return noMemo;
#else
	return false;
#endif
}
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
//
// With allowArchiveRefresh false (a coalesced size poll, or the write paired with one) the cache
// is counted against the memoized archive snapshots: archive adds that landed since the last
// serialization are hidden from the counting pass for its duration, and nothing is re-serialized,
// so Metal's one-serialize-per-add budget is spent only when the archive is refreshed.
void MVKPipelineCache::ensureDataSizeImpl(bool allowArchiveRefresh) {
#if MVK_USE_CEREAL
	const uint64_t curGen = (_mtlBinaryArchive && _binaryArchiveGate)
		? _binaryArchiveGate->addGeneration.load(std::memory_order_acquire) : 0;
	if (allowArchiveRefresh && _dataSize != 0) {
		const bool hasUnserializedAdd = (curGen > 0 && curGen != _mtlBinaryArchiveSerializedGen);
		if (_dataSizeDeferredArchiveRefresh || _mtlBinaryArchiveChanged || _mtlBinaryArchiveRTChanged || hasUnserializedAdd) {
			markDirty();
		}
	}
	if (_dataSize == 0) {
		mvk::countbuf cb;
		ostream outStream(&cb);
		if (allowArchiveRefresh) {
			writeData(outStream, true);
		} else {
			// Restores the archive-change state (and stashed gate pointer on non-externally-
			// synchronized caches) on scope exit, including when cereal throws. Stashing
			// _binaryArchiveGate hides concurrent background addGeneration increments from
			// writeData(outStream, true) deterministically (every reader of this->
			// _binaryArchiveGate holds _shaderCacheLock; async workers hold their own
			// snap.gate copy). Only an archive that already has a memoized snapshot is hidden;
			// one with none is counted (and serialized) exactly as before, because there is
			// nothing to preserve.
			struct DeferredArchiveScope {
				std::shared_ptr<MVKBinaryArchiveGate>& gateSlot;
				std::shared_ptr<MVKBinaryArchiveGate> savedGate;
				uint64_t& serializedGen; bool& changed; bool& rtChanged;
				const uint64_t savedGen; const bool savedChanged; const bool savedRTChanged;
				const bool hideGen; const bool hideRT; const bool stashGate;
				~DeferredArchiveScope() {
					if (stashGate) { gateSlot = std::move(savedGate); }
					if (hideGen) { serializedGen = savedGen; changed = savedChanged; }
					if (hideRT) { rtChanged = savedRTChanged; }
				}
			} scope{ _binaryArchiveGate, nullptr,
					 _mtlBinaryArchiveSerializedGen, _mtlBinaryArchiveChanged, _mtlBinaryArchiveRTChanged,
					 _mtlBinaryArchiveSerializedGen, _mtlBinaryArchiveChanged, _mtlBinaryArchiveRTChanged,
					 !_mtlBinaryArchiveData.empty(), !_mtlBinaryArchiveRTData.empty(),
					 !_mtlBinaryArchiveData.empty() && !_isExternallySynchronized };
			if (scope.hideGen) {
				if (scope.stashGate) {
					scope.savedGate = std::move(_binaryArchiveGate);
				} else if (curGen > 0) {
					_mtlBinaryArchiveSerializedGen = curGen;
				}
				_mtlBinaryArchiveChanged = false;
			}
			if (scope.hideRT) { _mtlBinaryArchiveRTChanged = false; }
			writeData(outStream, true);
		}
		_dataSize = cb.buffSize;
	}
#endif
}

// If pData is not null, serializes at most pDataSize bytes of the contents of the cache into that
// memory location, and returns the number of bytes serialized in pDataSize. If pData is null,
// returns the number of bytes required to serialize the contents of this pipeline cache.
// This is the compliment of the readData() function. The two must be kept aligned.
//
// ⚠ BOTH BRANCHES MUST COUNT FIRST, AND THE COUNT IS HOISTED SO THEY CANNOT DIVERGE AGAIN
// (writeData counting). previously only the pData==NULL branch counted; the writing branch
// trusted whatever _dataSize happened to hold. markDirty() sets _dataSize = 0 on every shader
// library added to the cache and unconditionally on every vkMergePipelineCaches, so the ordinary
// sequence
//     vkGetPipelineCacheData(cache, &n, NULL);  <create a pipeline>;  vkGetPipelineCacheData(cache, &n, buf);
// compared `*pDataSize >= 0` — vacuously true for a size_t — and built a ZERO-LENGTH mvk::membuf
// to serialize the whole cache into.
//
// Cereal's BinaryOutputArchive::saveBinary throws on any short write, so the catch handler
// turned that zero-length membuf into VK_INCOMPLETE with *pDataSize = 0 regardless of how
// large the caller's buffer was. Recounting before the comparison routes an oversized cache
// into the buffer-too-small branch and keeps the archive snapshot synchronized with writeData().
//
// The recount is safe to do here: the public writeData(size_t*, void*) above already holds
// _shaderCacheLock across this call unless the app asked for external synchronization, so it
// cannot race a concurrent markDirty(). Nothing can span the app's TWO API calls, which is
// precisely why the second one has to be self-sufficient.
VkResult MVKPipelineCache::writeDataImpl(size_t* pDataSize, void* pData,
										 MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4>& retiredSlots,
										 bool allowArchiveRefresh) {
#if MVK_USE_CEREAL
	try {

		if ( !pDataSize ) { return VK_SUCCESS; }

		harvestRTRaygenTelemetryImpl(retiredSlots);

		if ( !(pData && mvkPipeCacheTestNoWriteRecount()) ) { ensureDataSizeImpl(allowArchiveRefresh); }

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
			*pDataSize = _dataSize;
			return VK_SUCCESS;
		}

	} catch (cereal::Exception& ex) {
		*pDataSize = 0;
		return reportError(VK_INCOMPLETE, "Error writing pipeline cache data: %s", ex.what());
	}
#else
	*pDataSize = 0;
	return reportError(VK_INCOMPLETE, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build YamVK (MoltenVK fork) with MVK_USE_CEREAL=1 build setting.");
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
	if (isCounting) { _specializedFunctionKeysSnapshot.clear(); }
	uint32_t streamLibOrdinal = 0;
	cacheEntryType = MVKPipelineCacheEntryTypeShaderLibrary;
	for (auto& scPair : _shaderCache) {
		MVKShaderModuleKey smKey = scPair.first;
		MVKShaderCacheIterator cacheIter(scPair.second);
		while (cacheIter.next()) {
			MVKShaderLibrary* shLib = cacheIter.getShaderLibrary();
			if (!shLib || !shLib->hasValidMTLLibrary()) { continue; }
			uint64_t startTime = getPerformanceTimestamp();
			writer(cacheEntryType);
			writer(smKey);
			writer(cacheIter.getShaderConversionConfig());
			writer(cacheIter.getShaderConversionResultInfo());
			writer(cacheIter.getCompressedMSL());
			if (isCounting) {
				std::vector<std::string> fcKeys = shLib->getSpecializedFunctionKeysSnapshot();
				if (!fcKeys.empty()) {
					_specializedFunctionKeysSnapshot.push_back({ streamLibOrdinal, std::move(fcKeys) });
				}
			}
			streamLibOrdinal++;
			addPerformanceInterval(perfTracker, startTime);
		}
	}

	// GPU binaries. Each archive is snapshotted once per counting pass, so the sizing and
	// writing passes agree even though serializing a Metal archive is not idempotent at the
	// byte level. What GUARANTEES that — by construction, not by inspection — is that
	// writeDataImpl() calls ensureDataSizeImpl() before it branches, and ensureDataSizeImpl()
	// runs a counting pass whenever _dataSize is 0, which is exactly the state markDirty()
	// leaves behind. previously this comment claimed "writeDataImpl always counts
	// before writing" and it was FALSE precisely when it mattered: only the sizing call
	// counted, so a markDirty() between the app's two calls left these snapshots cleared and
	// the byte count zero (writeData counting). The RT scheduler
	// binaries ride in their own archive/entry so a general-archive member Metal's
	// archiver cannot pack (its serialize is all-or-nothing) can never drop them too.
	//
	// ⚠ A COUNTING PASS RE-SERIALIZES ONLY WHEN THE ARCHIVE ITSELF CHANGED, AND THAT IS A
	// CORRECTNESS REQUIREMENT, NOT AN OPTIMIZATION. Metal will serialize an
	// MTLBinaryArchive exactly ONCE per successful add*PipelineFunctions: the second
	// serializeToURL: relocates the file produced by the prior call, so subsequent calls fail
	// once serializeMTLBinaryArchive() removes its temporary file. Because markDirty() fires
	// on every shader library addition and cache merge, re-serializing without a new archive
	// addition returns empty data and drops the serialized GPU binary archive.
	// The snapshots are therefore memoized: markDirty() no longer clears them, a failed
	// serialization never replaces a good snapshot with an empty one, and _mtlBinaryArchive*
	// Changed (set by every successful add and by rehydration) is what makes the counting pass
	// refresh them. Counting and writing still agree, because only a counting pass may write
	// these members and it now writes them strictly less often.
	if (_mtlBinaryArchive) {
		const uint64_t curGen = _binaryArchiveGate ? _binaryArchiveGate->addGeneration.load(std::memory_order_acquire) : 0;
		const bool hasContent = _mtlBinaryArchiveHasContent || (curGen > 0);
		if (hasContent && !_mtlBinaryArchiveHasContent) {
			_mtlBinaryArchiveHasContent = true;
		}
		const bool hasUnserializedAdd = (curGen > 0 && curGen != _mtlBinaryArchiveSerializedGen);
		if (isCounting && (_mtlBinaryArchiveChanged || hasUnserializedAdd || _mtlBinaryArchiveData.empty())) {
			uint64_t serializedGen = _mtlBinaryArchiveSerializedGen;
			std::string snapshot = serializeMTLBinaryArchive(_mtlBinaryArchive, hasContent, &serializedGen);
			if ( !snapshot.empty() || mvkPipeCacheTestNoArchiveMemo() ) {
				const bool gotSnapshot = !snapshot.empty();
				_mtlBinaryArchiveData = std::move(snapshot);
				_mtlBinaryArchiveChanged = false;
				if ( gotSnapshot ) {
					_mtlBinaryArchiveSerializedGen = serializedGen;
				}
			}
		}
		if ( !_mtlBinaryArchiveData.empty() ) {
			cacheEntryType = MVKPipelineCacheEntryTypeMTLBinaryArchive;
			writer(cacheEntryType);
			writer(_mtlBinaryArchiveData);
		}
	}
	if (_mtlBinaryArchiveRT) {
		if (isCounting && (_mtlBinaryArchiveRTChanged || _mtlBinaryArchiveRTData.empty())) {
			std::string snapshot = serializeMTLBinaryArchive(_mtlBinaryArchiveRT, _mtlBinaryArchiveRTHasContent);
			if ( !snapshot.empty() || mvkPipeCacheTestNoArchiveMemo() ) {
				_mtlBinaryArchiveRTData = std::move(snapshot);
				_mtlBinaryArchiveRTChanged = false;
			}
		}
		if ( !_mtlBinaryArchiveRTData.empty() ) {
			cacheEntryType = MVKPipelineCacheEntryTypeMTLBinaryArchiveRT;
			writer(cacheEntryType);
			writer(_mtlBinaryArchiveRTData);
		}
	}

	auto writeMaskMap = [&](MVKPipelineCacheEntryType entryType,
	                        const std::unordered_map<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>>& map) {
		if (map.empty()) { return; }
		static_assert(kMVKMaxDescriptorSetCount <= 8, "Widen setBitMask if kMVKMaxDescriptorSetCount exceeds 8.");
		MVKSmallVector<uint64_t, 16> maskKeys;
		maskKeys.reserve(map.size());
		for (const auto& kv : map) {
			if (kv.first != 0 && mvkAnySamplerBit(kv.second)) {
				maskKeys.push_back(kv.first);
			}
		}
		if (maskKeys.empty()) { return; }
		std::sort(maskKeys.begin(), maskKeys.end());
		cacheEntryType = entryType;
		writer(cacheEntryType);
		uint32_t maskCount = static_cast<uint32_t>(maskKeys.size());
		writer(maskCount);
		for (uint64_t key : maskKeys) {
			const auto& masks = map.at(key);
			uint8_t setBitMask = 0;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if (masks[s] != 0) { setBitMask |= static_cast<uint8_t>(1u << s); }
			}
			writer(key);
			writer(setBitMask);
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if ((setBitMask & static_cast<uint8_t>(1u << s)) != 0) {
					writer(masks[s]);
				}
			}
		}
	};
	writeMaskMap(MVKPipelineCacheEntryTypeSamplerLoweringMasks, _pipelineSamplerLodBiasMasks);
	writeMaskMap(MVKPipelineCacheEntryTypeSamplerReductionMasks, _pipelineSamplerReductionMasks);
	if (!_pipelineActive2DRaygenMasks.empty()) {
		MVKSmallVector<uint64_t, 8> rgKeys;
		rgKeys.reserve(_pipelineActive2DRaygenMasks.size());
		for (const auto& kv : _pipelineActive2DRaygenMasks) {
			if (kv.first != 0 && kv.second != 0) { rgKeys.push_back(kv.first); }
		}
		if (!rgKeys.empty()) {
			std::sort(rgKeys.begin(), rgKeys.end());
			cacheEntryType = MVKPipelineCacheEntryTypeRTActive2DRaygenMasks;
			writer(cacheEntryType);
			uint32_t rgCount = static_cast<uint32_t>(rgKeys.size());
			writer(rgCount);
			for (uint64_t key : rgKeys) {
				uint64_t mask = _pipelineActive2DRaygenMasks.at(key);
				writer(key);
				writer(mask);
			}
		}
	}

	if (!_specializedFunctionKeysSnapshot.empty()) {
		cacheEntryType = MVKPipelineCacheEntryTypeSpecializedFunctionKeys;
		writer(cacheEntryType);
		uint32_t groupCount = static_cast<uint32_t>(_specializedFunctionKeysSnapshot.size());
		writer(groupCount);
		for (const auto& grp : _specializedFunctionKeysSnapshot) {
			writer(grp.libraryOrdinal);
			uint32_t keyCount = static_cast<uint32_t>(grp.keys.size());
			writer(keyCount);
			for (const auto& k : grp.keys) {
				uint32_t kLen = static_cast<uint32_t>(k.size());
				writer(kLen);
				if (kLen > 0) {
					writer(cereal::binary_data(k.data(), kLen));
				}
			}
		}
	}

	// Mark the end of the archive
	cacheEntryType = MVKPipelineCacheEntryTypeEOF;
	writer(cacheEntryType);
#else
	MVKAssert(false, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build YamVK (MoltenVK fork) with MVK_USE_CEREAL=1 build setting.");
#endif
}

#if MVK_USE_CEREAL
namespace cereal {

template <class T>
struct MVKCerealMinWireBytes {
	static constexpr uint64_t value = (std::is_arithmetic<T>::value || std::is_enum<T>::value) ? sizeof(T) : 1ull;
};
template <class A, class B>
struct MVKCerealMinWireBytes<std::pair<A, B>> {
	static constexpr uint64_t value = MVKCerealMinWireBytes<A>::value + MVKCerealMinWireBytes<B>::value;
};
template <> struct MVKCerealMinWireBytes<mvk::MSLResourceBinding>         { static constexpr uint64_t value = 135ull; };
template <> struct MVKCerealMinWireBytes<mvk::MSLShaderInterfaceVariable> { static constexpr uint64_t value = 41ull; };
template <> struct MVKCerealMinWireBytes<mvk::MVKGSRecordNode>            { static constexpr uint64_t value = 28ull; };
template <> struct MVKCerealMinWireBytes<mvk::SamplerRecordDescriptor>    { static constexpr uint64_t value = 21ull; };
template <> struct MVKCerealMinWireBytes<mvk::SPIRVToMSLSamplerRecordFC>  { static constexpr uint64_t value = 20ull; };
template <> struct MVKCerealMinWireBytes<mvk::DescriptorBinding>          { static constexpr uint64_t value = 16ull; };
template <> struct MVKCerealMinWireBytes<mvk::MSLFallbackUsedBinding>     { static constexpr uint64_t value = 12ull; };
template <> struct MVKCerealMinWireBytes<mvk::MSLSpecializationMacroInfo> { static constexpr uint64_t value = 10ull; };

// Bounds-checked BinaryInputArchive for untrusted VkPipelineCache blobs.
// Prevents zero-byte OOM amplification on forged container lengths before resize().
class MVKBoundedBinaryInputArchive : public InputArchive<MVKBoundedBinaryInputArchive, AllowEmptyClassElision> {
public:
	MVKBoundedBinaryInputArchive(std::istream& stream, size_t initialDataSize) :
		InputArchive<MVKBoundedBinaryInputArchive, AllowEmptyClassElision>(this),
		_stream(stream),
		_allocBudget(std::max<uint64_t>(256ull * 1024ull * 1024ull,
										(static_cast<uint64_t>(initialDataSize) <= (UINT64_MAX / 4ull))
											? static_cast<uint64_t>(initialDataSize) * 4ull
											: UINT64_MAX)) {}

	~MVKBoundedBinaryInputArchive() CEREAL_NOEXCEPT = default;

	void loadBinary(void* const data, std::streamsize size) {
		if (size < 0) {
			throw Exception("Negative read size in pipeline cache stream.");
		}
		if (size == 0) { return; }
		auto const readSize = _stream.rdbuf()->sgetn(reinterpret_cast<char*>(data), size);
		if (readSize != size) {
			throw Exception("Failed to read " + std::to_string(size) + " bytes from input stream! Read " + std::to_string(readSize));
		}
	}

	uint64_t availableBytes() const {
		auto* rdb = _stream.rdbuf();
		return rdb ? static_cast<uint64_t>(std::max<std::streamsize>(0, rdb->in_avail())) : 0ull;
	}

	void reserveAllocBudget(uint64_t bytes) {
		if (bytes > _allocBudget || _allocUsed > _allocBudget - bytes) {
			throw Exception("Pipeline cache deserialization exceeded cumulative allocation budget.");
		}
		_allocUsed += bytes;
	}

private:
	std::istream& _stream;
	uint64_t _allocBudget = 0;
	uint64_t _allocUsed = 0;
};

template <class T> inline
typename std::enable_if<std::is_arithmetic<T>::value, void>::type
CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, T& t) {
	ar.loadBinary(std::addressof(t), sizeof(t));
}

template <class T> inline
void CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, NameValuePair<T>& t) {
	ar(t.value);
}

template <class T> inline
void CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, SizeTag<T>& t) {
	ar(t.size);
}

template <class T> inline
void CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, BinaryData<T>& bd) {
	ar.loadBinary(bd.data, static_cast<std::streamsize>(bd.size));
}

template <class T, class A> inline
typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, void>::type
CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, std::vector<T, A>& vector) {
	size_type count = 0;
	ar(make_size_tag(count));
	const uint64_t n = static_cast<uint64_t>(count);
	const uint64_t minWire = MVKCerealMinWireBytes<T>::value;
	if (n > ar.availableBytes() / minWire || n > UINT64_MAX / sizeof(T)) {
		throw Exception("Corrupt arithmetic vector count in pipeline cache.");
	}
	ar.reserveAllocBudget(n * sizeof(T));
	vector.resize(static_cast<std::size_t>(n));
	if (n > 0) {
		ar(binary_data(vector.data(), static_cast<std::size_t>(n) * sizeof(T)));
	}
}

template <class T, class A> inline
typename std::enable_if<!std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, void>::type
CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, std::vector<T, A>& vector) {
	size_type count = 0;
	ar(make_size_tag(count));
	const uint64_t n = static_cast<uint64_t>(count);
	const uint64_t minWire = MVKCerealMinWireBytes<T>::value;
	if (n > ar.availableBytes() / minWire || n > UINT64_MAX / sizeof(T)) {
		throw Exception("Corrupt vector count in pipeline cache.");
	}
	ar.reserveAllocBudget(n * sizeof(T));
	vector.resize(static_cast<std::size_t>(n));
	for (auto&& v : vector) {
		ar(v);
	}
}

template <class A> inline
void CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, std::vector<bool, A>& vector) {
	size_type count = 0;
	ar(make_size_tag(count));
	const uint64_t n = static_cast<uint64_t>(count);
	if (n > ar.availableBytes()) {
		throw Exception("Corrupt bool vector count in pipeline cache.");
	}
	ar.reserveAllocBudget((n + 7ull) / 8ull);
	vector.resize(static_cast<std::size_t>(n));
	for (auto&& v : vector) {
		bool b = false;
		ar(b);
		v = b;
	}
}

template <class CharT, class Traits, class Alloc> inline
void CEREAL_LOAD_FUNCTION_NAME(MVKBoundedBinaryInputArchive& ar, std::basic_string<CharT, Traits, Alloc>& str) {
	size_type count = 0;
	ar(make_size_tag(count));
	const uint64_t n = static_cast<uint64_t>(count);
	if (n > ar.availableBytes() / sizeof(CharT) || n > UINT64_MAX / sizeof(CharT)) {
		throw Exception("Corrupt string length in pipeline cache.");
	}
	ar.reserveAllocBudget(n * sizeof(CharT));
	str.resize(static_cast<std::size_t>(n));
	if (n > 0) {
		ar(binary_data(const_cast<CharT*>(str.data()), static_cast<std::size_t>(n) * sizeof(CharT)));
	}
}

namespace traits {
namespace detail {
template <>
struct get_output_from_input<MVKBoundedBinaryInputArchive> {
	using type = BinaryOutputArchive;
};
} // namespace detail
} // namespace traits

} // namespace cereal

CEREAL_REGISTER_ARCHIVE(cereal::MVKBoundedBinaryInputArchive)
#endif

// Loads any data indicated by the creation info.
// This is the compliment of the writeData() function. The two must be kept aligned.
void MVKPipelineCache::readData(const VkPipelineCacheCreateInfo* pCreateInfo) {
#if MVK_USE_CEREAL
	MVKPipelineCacheLoadCompileSink* deserSink = new MVKPipelineCacheLoadCompileSink(_device);
	struct DeserSinkGuard {
		MVKPipelineCacheLoadCompileSink* sink;
		~DeserSinkGuard() { if (sink) { sink->destroy(); } }
	} deserGuard{deserSink};

	try {

		size_t byteCount = pCreateInfo->initialDataSize;
		uint32_t cacheEntryType;

		// Must be able to read the header and at least one cache entry type.
		if (byteCount < kDataHeaderSize + sizeof(cacheEntryType)) { return; }

		mvk::membuf mb((char*)pCreateInfo->pInitialData, byteCount);
		istream inStream(&mb);
		cereal::MVKBoundedBinaryInputArchive reader(inStream, byteCount);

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

		std::vector<MVKShaderLibrary*> loadedLibrariesByOrdinal;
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

					// validate MVKCompressor metadata before any decompression allocation.
					switch (compressedMSL._algorithm) {
						case MVK_CONFIG_COMPRESSION_ALGORITHM_NONE:
						case MVK_CONFIG_COMPRESSION_ALGORITHM_LZFSE:
						case MVK_CONFIG_COMPRESSION_ALGORITHM_ZLIB:
						case MVK_CONFIG_COMPRESSION_ALGORITHM_LZ4:
						case MVK_CONFIG_COMPRESSION_ALGORITHM_LZMA:
							break;
						default:
							throw cereal::Exception("Invalid compression algorithm in pipeline cache.");
					}
					if (compressedMSL._uncompressedSize > kMVKMaxCachedMSLBytes) {
						throw cereal::Exception("Cached MSL uncompressed size exceeds maximum allowed limit.");
					}
					if (compressedMSL._algorithm == MVK_CONFIG_COMPRESSION_ALGORITHM_NONE) {
						if (compressedMSL._uncompressedSize != compressedMSL._compressed.size()) {
							throw cereal::Exception("Uncompressed cached MSL size mismatch.");
						}
					} else {
						if (compressedMSL._uncompressedSize > 0 && compressedMSL._compressed.empty()) {
							throw cereal::Exception("Empty compressed payload for non-empty cached MSL.");
						}
						const uint64_t compSz = static_cast<uint64_t>(compressedMSL._compressed.size());
						if (compSz <= (UINT64_MAX - 256ull * 1024ull) / 4096ull &&
							static_cast<uint64_t>(compressedMSL._uncompressedSize) > compSz * 4096ull + 256ull * 1024ull) {
							throw cereal::Exception("Cached MSL compression ratio exceeds maximum allowed limit.");
						}
						reader.reserveAllocBudget(static_cast<uint64_t>(compressedMSL._uncompressedSize));
					}

					// Add the shader library to the staging cache without poisoning this cache on invalid MSL.
					MVKShaderLibraryCache* slCache = getShaderLibraryCache(smKey);
					MVKDeferredCompileDiagnostics deserDiag;
					MVKShaderLibrary* shLib = slCache->addShaderLibrary(&shaderConversionConfig, resultInfo, compressedMSL, deserSink, &deserDiag);
					loadedLibrariesByOrdinal.push_back(shLib);
					for (auto& e : deserDiag.entries) {
						if (!e.message.empty()) {
							if (e.isWarningOnly) {
								reportMessage(MVK_CONFIG_LOG_LEVEL_INFO, "%s", e.message.c_str());
							} else {
								reportWarning(VK_SUCCESS, "Ignoring cached shader library during pipeline cache load: %s", e.message.c_str());
							}
						}
						if (e.owner) {
							e.owner->release();
							e.owner = nullptr;
						}
					}
					deserDiag.entries.clear();
					deserDiag.emit();
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);

					break;
				}

				case MVKPipelineCacheEntryTypeSpecializedFunctionKeys: {
					uint64_t startTime = getPerformanceTimestamp();
					uint32_t groupCount = 0;
					reader(groupCount);
					const auto avail = std::max<std::streamsize>(0, inStream.rdbuf()->in_avail());
					if (groupCount > 65536u || uint64_t(groupCount) * 8ull > static_cast<uint64_t>(avail)) {
						throw cereal::Exception("Corrupt specialized function-key group count in pipeline cache.");
					}
					for (uint32_t gi = 0; gi < groupCount; ++gi) {
						uint32_t libOrdinal = 0;
						uint32_t keyCount = 0;
						reader(libOrdinal);
						reader(keyCount);
						const auto keyAvail = std::max<std::streamsize>(0, inStream.rdbuf()->in_avail());
						if (keyCount > 65536u || uint64_t(keyCount) * 4ull > static_cast<uint64_t>(keyAvail)) {
							throw cereal::Exception("Corrupt specialized function-key entry count in pipeline cache.");
						}
						std::vector<std::string> keys;
						keys.reserve(keyCount);
						for (uint32_t ki = 0; ki < keyCount; ++ki) {
							uint32_t kLen = 0;
							reader(kLen);
							const auto strAvail = std::max<std::streamsize>(0, inStream.rdbuf()->in_avail());
							if (kLen > 65536u || static_cast<uint64_t>(kLen) > static_cast<uint64_t>(strAvail)) {
								throw cereal::Exception("Corrupt specialized function-key length in pipeline cache.");
							}
							std::string kStr(kLen, '\0');
							if (kLen > 0) {
								reader(cereal::binary_data(&kStr[0], kLen));
							}
							keys.push_back(std::move(kStr));
						}
						if (libOrdinal < loadedLibrariesByOrdinal.size() && loadedLibrariesByOrdinal[libOrdinal]) {
							loadedLibrariesByOrdinal[libOrdinal]->restoreSpecializedFunctionKeys(keys);
						}
					}
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					break;
				}

				case MVKPipelineCacheEntryTypeMTLBinaryArchive: {
					uint64_t startTime = getPerformanceTimestamp();
					std::string archiveData;
					reader(archiveData);
					_mtlBinaryArchiveHasContent = rehydrateMTLBinaryArchive(_mtlBinaryArchive, _binaryArchiveGate->tempURL, archiveData);
					if (_mtlBinaryArchiveHasContent) {
						_binaryArchiveGate->wasRehydrated.store(true, std::memory_order_release);
						_binaryArchiveGate->addGeneration.fetch_add(1, std::memory_order_release);
					}
					_mtlBinaryArchiveChanged = _mtlBinaryArchiveHasContent;		// snapshot it on the first counting pass
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					break;
				}

				case MVKPipelineCacheEntryTypeMTLBinaryArchiveRT: {
					uint64_t startTime = getPerformanceTimestamp();
					std::string archiveData;
					reader(archiveData);
					_mtlBinaryArchiveRTHasContent = rehydrateMTLBinaryArchive(_mtlBinaryArchiveRT, _mtlBinaryArchiveRTTempURL, archiveData);
					_mtlBinaryArchiveRTChanged = _mtlBinaryArchiveRTHasContent;	// snapshot it on the first counting pass
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					break;
				}

				case MVKPipelineCacheEntryTypeSamplerLoweringMasks:
				case MVKPipelineCacheEntryTypeSamplerReductionMasks: {
					uint64_t startTime = getPerformanceTimestamp();
					auto& targetMap = (cacheEntryType == MVKPipelineCacheEntryTypeSamplerReductionMasks)
					    ? _pipelineSamplerReductionMasks
					    : _pipelineSamplerLodBiasMasks;
					uint32_t maskCount = 0;
					reader(maskCount);
					const auto avail = std::max<std::streamsize>(0, inStream.rdbuf()->in_avail());
					if (maskCount > 65536u || uint64_t(maskCount) * 9ull > static_cast<uint64_t>(avail)) {
						throw cereal::Exception("Corrupt sampler mask count in pipeline cache.");
					}
					std::vector<std::pair<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>>> parsedMasks;
					parsedMasks.reserve(maskCount);
					for (uint32_t i = 0; i < maskCount; i++) {
						uint64_t key = 0;
						uint8_t setBitMask = 0;
						reader(key);
						reader(setBitMask);
						std::array<uint64_t, kMVKMaxDescriptorSetCount> masks = {};
						for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
							if ((setBitMask & static_cast<uint8_t>(1u << s)) != 0) {
								reader(masks[s]);
							}
						}
						if (key != 0 && mvkAnySamplerBit(masks)) {
							parsedMasks.emplace_back(key, masks);
						}
					}
					for (const auto& entry : parsedMasks) {
						auto& dst = targetMap[entry.first];
						for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
							dst[s] |= entry.second[s];
						}
					}
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					break;
				}

				case MVKPipelineCacheEntryTypeRTActive2DRaygenMasks: {
					uint64_t startTime = getPerformanceTimestamp();
					uint32_t rgCount = 0;
					reader(rgCount);
					const auto avail = std::max<std::streamsize>(0, inStream.rdbuf()->in_avail());
					if (rgCount > 65536u || uint64_t(rgCount) * 16ull > static_cast<uint64_t>(avail)) {
						throw cereal::Exception("Corrupt RT active raygen mask count in pipeline cache.");
					}
					std::vector<std::pair<uint64_t, uint64_t>> parsedMasks;
					parsedMasks.reserve(rgCount);
					for (uint32_t i = 0; i < rgCount; i++) {
						uint64_t key = 0;
						uint64_t mask = 0;
						reader(key);
						reader(mask);
						if (key != 0 && mask != 0) {
							parsedMasks.emplace_back(key, mask);
						}
					}
					for (const auto& entry : parsedMasks) {
						_pipelineActive2DRaygenMasks[entry.first] |= entry.second;
					}
					addPerformanceInterval(getPerformanceStats().pipelineCache.readPipelineCache, startTime);
					break;
				}

				default: {
					done = true;
					break;
				}
			}
		}

	} catch (const cereal::Exception& ex) {
		reportWarning(VK_SUCCESS, "Ignoring corrupt or incompatible pipeline cache data: %s", ex.what());
	} catch (const std::exception& ex) {
		reportWarning(VK_SUCCESS, "Ignoring corrupt or incompatible pipeline cache data: %s", ex.what());
	} catch (...) {
		reportWarning(VK_SUCCESS, "Ignoring corrupt or incompatible pipeline cache data: unknown exception");
	}
#else
	reportWarning(VK_SUCCESS, "Pipeline cache serialization is unavailable. To enable pipeline cache serialization, build YamVK (MoltenVK fork) with MVK_USE_CEREAL=1 build setting.");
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
	_dataSizeDeferredArchiveRefresh = false;
	_specializedFunctionKeysSnapshot.clear();
	if (_binaryArchiveGate) { _binaryArchiveGate->lastActivityTimestamp.store(mvkGetTimestamp(), std::memory_order_release); }
#if MVK_USE_CEREAL
	if (mvkPipeCacheTestNoArchiveMemo()) {		// diagnostic: restore the legacy drop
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

bool MVKPipelineCache::tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
												 MTLMeshRenderPipelineDescriptor* desc,
												 const MVKBinaryArchiveSnapshot& snap) {
	if (_isExternallySynchronized || !_archiveAddQueue || !mtlDev || !desc || !snap || mvkPipeCacheTestFailGeneralAdd()) {
		return false;
	}
	id<MTLDevice> blockDev = [mtlDev retain];
	MTLMeshRenderPipelineDescriptor* blockDesc = [desc copy];		// +1 retained
	if (!blockDesc) {
		[blockDev release];
		return false;
	}
	auto blockSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
	blockSnap->archive = [snap.archive retain];
	blockSnap->gate = snap.gate;
	blockSnap->hasContent = snap.hasContent;
	mvkNoteArchiveAddRequested(snap.gate.get());
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsAsyncEnqueues);
	dispatch_async(_archiveAddQueue, ^{
		@autoreleasepool {
			std::string archWarn;
			if ( !blockSnap->gate->shuttingDown.load(std::memory_order_acquire) ) {
				mvkArchiveCompiledMeshDescriptor(blockDev, blockDesc, *blockSnap, archWarn);
			}
			if (!archWarn.empty()) {
				recordAsyncArchiveWarning(std::move(archWarn));
			}
			blockSnap->release();
			@synchronized (blockDev) {
				[blockDesc release];
			}
			[blockDev release];
		}
	});
	return true;
}

bool MVKPipelineCache::tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
												 MTLComputePipelineDescriptor* desc,
												 const MVKBinaryArchiveSnapshot& snap) {
	if (_isExternallySynchronized || !_archiveAddQueue || !mtlDev || !desc || !snap || mvkPipeCacheTestFailGeneralAdd()) {
		return false;
	}
	id<MTLDevice> blockDev = [mtlDev retain];
	MTLComputePipelineDescriptor* blockDesc = [desc copy];			// +1 retained
	if (!blockDesc) {
		[blockDev release];
		return false;
	}
	auto blockSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
	blockSnap->archive = [snap.archive retain];
	blockSnap->gate = snap.gate;
	blockSnap->hasContent = snap.hasContent;
	mvkNoteArchiveAddRequested(snap.gate.get());
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsAsyncEnqueues);
	dispatch_async(_archiveAddQueue, ^{
		@autoreleasepool {
			std::string archWarn;
			if ( !blockSnap->gate->shuttingDown.load(std::memory_order_acquire) ) {
				mvkArchiveCompiledComputeDescriptor(blockDev, blockDesc, *blockSnap, archWarn);
			}
			if (!archWarn.empty()) {
				recordAsyncArchiveWarning(std::move(archWarn));
			}
			blockSnap->release();
			@synchronized (blockDev) {
				[blockDesc release];
			}
			[blockDev release];
		}
	});
	return true;
}

bool MVKPipelineCache::tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
												 MTLRenderPipelineDescriptor* desc,
												 const MVKBinaryArchiveSnapshot& snap) {
	if (_isExternallySynchronized || !_archiveAddQueue || !mtlDev || !desc || !snap || mvkPipeCacheTestFailGeneralAdd()) {
		return false;
	}
	id<MTLDevice> blockDev = [mtlDev retain];
	MTLRenderPipelineDescriptor* blockDesc = [desc copy];			// +1 retained
	if (!blockDesc) {
		[blockDev release];
		return false;
	}
	auto blockSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
	blockSnap->archive = [snap.archive retain];
	blockSnap->gate = snap.gate;
	blockSnap->hasContent = snap.hasContent;
	mvkNoteArchiveAddRequested(snap.gate.get());
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsAsyncEnqueues);
	dispatch_async(_archiveAddQueue, ^{
		@autoreleasepool {
			std::string archWarn;
			if ( !blockSnap->gate->shuttingDown.load(std::memory_order_acquire) ) {
				mvkArchiveCompiledRenderDescriptor(blockDev, blockDesc, *blockSnap, archWarn);
			}
			if (!archWarn.empty()) {
				recordAsyncArchiveWarning(std::move(archWarn));
			}
			blockSnap->release();
			@synchronized (blockDev) {
				[blockDesc release];
			}
			[blockDev release];
		}
	});
	return true;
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

void MVKPipelineCache::applyMTLBinaryArchive(MTLComputePipelineDescriptor* plDesc) {
	std::string warning;
	if (_isExternallySynchronized) {
		applyMTLBinaryArchiveImpl(plDesc, warning);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		applyMTLBinaryArchiveImpl(plDesc, warning);
	}
	if (!warning.empty()) { reportWarning(VK_SUCCESS, "%s", warning.c_str()); }
}

void MVKPipelineCache::applyMTLBinaryArchive(MTLRenderPipelineDescriptor* plDesc) {
	std::string warning;
	if (_isExternallySynchronized) {
		applyMTLBinaryArchiveImpl(plDesc, warning);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		applyMTLBinaryArchiveImpl(plDesc, warning);
	}
	if (!warning.empty()) { reportWarning(VK_SUCCESS, "%s", warning.c_str()); }
}

void MVKPipelineCache::applyMTLBinaryArchive(MTLMeshRenderPipelineDescriptor* plDesc) {
	std::string warning;
	if (_isExternallySynchronized) {
		applyMTLBinaryArchiveImpl(plDesc, warning);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		applyMTLBinaryArchiveImpl(plDesc, warning);
	}
	if (!warning.empty()) { reportWarning(VK_SUCCESS, "%s", warning.c_str()); }
}

void MVKPipelineCache::applyMTLBinaryArchiveRT(MTLComputePipelineDescriptor* plDesc) {
	std::string warning;
	if (_isExternallySynchronized) {
		applyMTLBinaryArchiveRTImpl(plDesc, warning);
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		applyMTLBinaryArchiveRTImpl(plDesc, warning);
	}
	if (!warning.empty()) { reportWarning(VK_SUCCESS, "%s", warning.c_str()); }
}

bool MVKPipelineCache::hasRTBinaryArchiveContent() {
	if (_isExternallySynchronized) {
		return _mtlBinaryArchiveRTHasContent;
	}
	lock_guard<mutex> lock(_shaderCacheLock);
	return _mtlBinaryArchiveRTHasContent;
}

id<MTLComputePipelineState> MVKPipelineCache::probeMTLBinaryArchiveRTHit(MTLComputePipelineDescriptor* plDesc) {
	if (!plDesc || getMVKConfig().disableBinaryArchives || [MTLCaptureManager sharedCaptureManager].isCapturing) {
		return nil;
	}
	id<MTLComputePipelineState> hitPS = nil;
	auto probeLocked = [&]() {
		if (!_mtlBinaryArchiveRT || !_mtlBinaryArchiveRTHasContent) { return; }
		@autoreleasepool {
			plDesc.binaryArchives = @[ _mtlBinaryArchiveRT ];
			NSError* err = nil;
			hitPS = [getMTLDevice() newComputePipelineStateWithDescriptor: plDesc
																  options: MTLPipelineOptionFailOnBinaryArchiveMiss
															   reflection: nil
																	error: &err];
			plDesc.binaryArchives = nil;
		}
	};
	if (_isExternallySynchronized) {
		probeLocked();
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		probeLocked();
	}
	return hitPS;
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
		std::lock_guard<MVKSharedMutex> ioLk(snap.gate->ioLock);
		if (!mvkPipeCacheTestFailGeneralAdd()) {
			// If a concurrent serializeToURL: already consumed Metal's 1-serialize-per-add
			// budget at addGeneration, verify (~0.05 ms) whether another thread already
			// archived this exact descriptor so duplicate addMesh* never triggers a
			// spurious "The file ... doesn't exist" serialize error.
			uint64_t curGen = snap.gate->addGeneration.load(std::memory_order_acquire);
			if (curGen > 0 && curGen == snap.gate->serializedGeneration.load(std::memory_order_acquire)) {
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
		bool added = !mvkPipeCacheTestFailGeneralAdd() &&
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
		std::lock_guard<MVKSharedMutex> ioLk(snap.gate->ioLock);
		if (!mvkPipeCacheTestFailGeneralAdd()) {
			uint64_t curGen = snap.gate->addGeneration.load(std::memory_order_acquire);
			if (curGen > 0 && curGen == snap.gate->serializedGeneration.load(std::memory_order_acquire)) {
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
		bool added = !mvkPipeCacheTestFailGeneralAdd() &&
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

static void mvkArchiveCompiledRenderDescriptor(id<MTLDevice> mtlDev,
											   MTLRenderPipelineDescriptor* desc,
											   const MVKBinaryArchiveSnapshot& snap,
											   std::string& outWarning) {
	if (!desc || !snap) { return; }
	@autoreleasepool {
		std::lock_guard<MVKSharedMutex> ioLk(snap.gate->ioLock);
		if (!mvkPipeCacheTestFailGeneralAdd()) {
			uint64_t curGen = snap.gate->addGeneration.load(std::memory_order_acquire);
			if (curGen > 0 && curGen == snap.gate->serializedGeneration.load(std::memory_order_acquire)) {
				MTLRenderPipelineDescriptor* probeDesc = [desc copy];
				probeDesc.binaryArchives = @[ snap.archive ];
				NSError* probeErr = nil;
				id<MTLRenderPipelineState> hitPS = nil;
				@synchronized (mtlDev) {
					hitPS = [mtlDev newRenderPipelineStateWithDescriptor: probeDesc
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
		MTLRenderPipelineDescriptor* addDesc = [desc copy];
		addDesc.binaryArchives = nil;
		bool added = !mvkPipeCacheTestFailGeneralAdd() &&
					 [snap.archive addRenderPipelineFunctionsWithDescriptor: addDesc error: &addErr];
		[addDesc release];
		if (added) {
			snap.gate->addGeneration.fetch_add(1, std::memory_order_release);
		} else {
			mvkCaptureArchiveWarning(outWarning,
									 "Could not add render pipeline to pipeline cache MTLBinaryArchive",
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

// As above, for the RT scheduler archive.
id<MTLBinaryArchive> MVKPipelineCache::getMTLBinaryArchiveRT(std::string& outWarning) {
	if (getMVKConfig().disableBinaryArchives || [MTLCaptureManager sharedCaptureManager].isCapturing) { return nil; }
	if ( !_mtlBinaryArchiveRT ) {
		NSError* err = nil;
		MTLBinaryArchiveDescriptor* baDesc = [MTLBinaryArchiveDescriptor new];
		_mtlBinaryArchiveRT = [getMTLDevice() newBinaryArchiveWithDescriptor: baDesc error: &err];	// retained
		[baDesc release];
		if ( !_mtlBinaryArchiveRT ) {
			mvkCaptureArchiveWarning(outWarning, "Could not create pipeline cache RT MTLBinaryArchive", err);
		}
	}
	return _mtlBinaryArchiveRT;
}

void MVKPipelineCache::applyMTLBinaryArchiveImpl(MTLComputePipelineDescriptor* plDesc, std::string& outWarning) {
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsSyncApplies);
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		mvkNoteArchiveAddRequested(_binaryArchiveGate.get());
		// Compiles the pipeline into the archive when absent (the archive-attached
		// PSO creation that follows then reuses it, so the cold cost stays a single
		// compile), or returns quickly when already archived.
		NSError* err = nil;
		bool added = false;
		{
			std::lock_guard<MVKSharedMutex> ioLk(_binaryArchiveGate->ioLock);
			// diagnostic: MVK_PIPECACHE_TEST_FAIL_GENERAL_ADD forces the error branch for binary-archive error-path testing.
			added = !mvkPipeCacheTestFailGeneralAdd() &&
					[_mtlBinaryArchive addComputePipelineFunctionsWithDescriptor: plDesc error: &err];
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
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsSyncApplies);
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		mvkNoteArchiveAddRequested(_binaryArchiveGate.get());
		NSError* err = nil;
		bool added = false;
		{
			std::lock_guard<MVKSharedMutex> ioLk(_binaryArchiveGate->ioLock);
			// diagnostic: MVK_PIPECACHE_TEST_FAIL_GENERAL_ADD forces the error branch for binary-archive error-path testing.
			added = !mvkPipeCacheTestFailGeneralAdd() &&
					[_mtlBinaryArchive addRenderPipelineFunctionsWithDescriptor: plDesc error: &err];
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
	MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsSyncApplies);
	@autoreleasepool {
		if ( !getMTLBinaryArchive(outWarning) ) { return; }
		mvkNoteArchiveAddRequested(_binaryArchiveGate.get());
		NSError* err = nil;
		bool added = false;
		{
			std::lock_guard<MVKSharedMutex> ioLk(_binaryArchiveGate->ioLock);
			// diagnostic: MVK_PIPECACHE_TEST_FAIL_GENERAL_ADD forces the error branch for binary-archive error-path testing.
			added = !mvkPipeCacheTestFailGeneralAdd() &&
					[_mtlBinaryArchive addMeshRenderPipelineFunctionsWithDescriptor: plDesc error: &err];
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

void MVKPipelineCache::applyMTLBinaryArchiveRTImpl(MTLComputePipelineDescriptor* plDesc, std::string& outWarning) {
	@autoreleasepool {
		if ( !getMTLBinaryArchiveRT(outWarning) ) { return; }
		mvkNoteArchiveAddRequested(_binaryArchiveGate.get());
		NSError* err = nil;
		if ([_mtlBinaryArchiveRT addComputePipelineFunctionsWithDescriptor: plDesc error: &err]) {
			plDesc.binaryArchives = @[ _mtlBinaryArchiveRT ];
			_mtlBinaryArchiveRTHasContent = true;
			_mtlBinaryArchiveRTChanged = true;	// re-arms one serialization; see writeData(ostream&, bool)
			markDirty();
		} else {
			mvkCaptureArchiveWarning(outWarning, "Could not add RT pipeline to pipeline cache MTLBinaryArchive", err);
		}
	}
}

// Returns the serialized bytes of a Metal binary archive, or empty on failure. An
// archive that never accepted an add (and wasn't rehydrated) is skipped silently:
// Metal errors on serializing an empty archive, and that "Nothing to serialize" /
// missing-file warning pair used to spam the log of any app whose adds all failed.
//
// Note: on Apple Silicon, serializeToURL: succeeds at most once per successful add*PipelineFunctions
// call because a second call moves the first call's output file to the new URL (same inode),
// and a third fails with "The file <destination> doesn't exist" while Metal still references the
// first path. The removeItemAtURL: below — necessary, since the bytes are already in hand and
// nothing else would ever delete the temp file — deletes exactly the file that relocation
// needs, so for this driver the budget is one serialization per add and every later attempt
// warns and returns empty. That is a property of Metal, not a bug here; what WOULD be a bug is
// letting an empty return overwrite a good snapshot, which is why writeData(ostream&, bool)
// memoizes. Keeping the file instead of deleting it buys exactly one extra serialization and the one after it still
// fails, because Metal never updates the path it holds.
std::string MVKPipelineCache::serializeMTLBinaryArchive(id<MTLBinaryArchive> mtlBinArch, bool hasContent, uint64_t* pOutSerializedGen) {
	std::string bytes;
	if ( !hasContent ) { return bytes; }
	@autoreleasepool {
		NSURL* url = mvkNewTempBinaryArchiveURL();
		NSError* err = nil;
		BOOL ok = NO;
		uint64_t serializedGen = 0;
		if (mtlBinArch == _mtlBinaryArchive && _binaryArchiveGate) {
			std::lock_guard<MVKSharedMutex> ioLk(_binaryArchiveGate->ioLock);
			serializedGen = _binaryArchiveGate->addGeneration.load(std::memory_order_acquire);
			MVK_PIPECACHE_OBS_BUMP(gMVKPipeCacheObsSerializeCount);
			ok = [mtlBinArch serializeToURL: url error: &err];
			if (ok) {
				_binaryArchiveGate->serializedGeneration.store(serializedGen, std::memory_order_release);
			}
		} else {
			ok = [mtlBinArch serializeToURL: url error: &err];
		}
		if (ok) {
			NSData* data = [NSData dataWithContentsOfURL: url];
			if (data) { bytes.assign((const char*)data.bytes, data.length); }
			if (pOutSerializedGen && !bytes.empty()) { *pOutSerializedGen = serializedGen; }
		} else {
			// NOT reported here — this runs under _shaderCacheLock (three frames below
			// writeData(size_t*, void*)), and reportWarning() runs app-supplied debug callbacks.
			// writeData(size_t*, void*) drains this after releasing the lock. Last one wins; a
			// single writeData() call can only reach this branch twice (general + RT archive),
			// and either failure has the same cause and the same remedy.
			_deferredArchiveWarning = std::string("Could not serialize pipeline cache MTLBinaryArchive: ") +
									  (err.localizedDescription.UTF8String ?: "(no description)");
		}
		[NSFileManager.defaultManager removeItemAtURL: url error: nil];
	}
	return bytes;
}

// Rehydrates serialized archive bytes into mtlBinArch. Metal only rehydrates archives
// from a file URL, and may map the file lazily, so the temp file must outlive the
// archive object (removed in the destructor via tempURL). A failed rehydration is not
// an error: the cache simply starts a fresh archive on first use.
bool MVKPipelineCache::rehydrateMTLBinaryArchive(id<MTLBinaryArchive>& mtlBinArch, NSURL*& tempURL, const std::string& archiveData) {
	bool didRehydrate = false;
	@autoreleasepool {
		NSURL* url = mvkNewTempBinaryArchiveURL();
		NSData* data = [NSData dataWithBytesNoCopy: (void*)archiveData.data()
											length: archiveData.size()
									  freeWhenDone: NO];
		if ([data writeToURL: url atomically: NO]) {
			NSError* err = nil;
			MTLBinaryArchiveDescriptor* baDesc = [[MTLBinaryArchiveDescriptor new] autorelease];
			baDesc.url = url;
			[mtlBinArch release];
			if (tempURL) {
				[NSFileManager.defaultManager removeItemAtURL: tempURL error: nil];
				[tempURL release];
				tempURL = nil;
			}
			mtlBinArch = [getMTLDevice() newBinaryArchiveWithDescriptor: baDesc error: &err];	// retained
			if (mtlBinArch) {
				tempURL = [url retain];
				didRehydrate = true;
			} else {
				reportWarning(VK_SUCCESS, "Could not rehydrate pipeline cache MTLBinaryArchive: %s",
							  err.localizedDescription.UTF8String);
				[NSFileManager.defaultManager removeItemAtURL: url error: nil];
			}
		}
	}
	return didRehydrate;
}

VkResult MVKPipelineCache::mergePipelineCaches(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches) {
	// Drain pending async archive adds strictly before acquiring _shaderCacheLock.
	drainArchiveAddQueue();
	std::vector<std::mutex*> locks;
	locks.reserve(srcCacheCount + 1);
	if (_isMergeInternallySynchronized || !_isExternallySynchronized) {
		locks.push_back(&_shaderCacheLock);
	}
	for (uint32_t srcIdx = 0; srcIdx < srcCacheCount; srcIdx++) {
		MVKPipelineCache* srcPLC = (MVKPipelineCache*)pSrcCaches[srcIdx];
		// Lock srcPLC unconditionally (in total address order): concurrent vkGetPipelineCacheData(srcPLC)
		// + vkMergePipelineCaches(dst, 1, &srcPLC) is legal even on EXTERNALLY_SYNCHRONIZED caches.
		if (srcPLC && srcPLC != this) {
			locks.push_back(&srcPLC->_shaderCacheLock);
		}
	}
	std::sort(locks.begin(), locks.end(), std::less<std::mutex*>{});
	locks.erase(std::unique(locks.begin(), locks.end()), locks.end());

	std::vector<std::unique_lock<std::mutex>> guards;
	guards.reserve(locks.size());
	for (std::mutex* mtx : locks) {
		guards.emplace_back(*mtx);
	}
	return mergePipelineCachesImpl(srcCacheCount, pSrcCaches);
}

VkResult MVKPipelineCache::mergePipelineCachesImpl(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches) {
	for (uint32_t srcIdx = 0; srcIdx < srcCacheCount; srcIdx++) {
		MVKPipelineCache* srcPLC = (MVKPipelineCache*)pSrcCaches[srcIdx];
		if (!srcPLC || srcPLC == this) { continue; }
		for (auto& srcPair : srcPLC->_shaderCache) {
			getShaderLibraryCache(srcPair.first)->merge(srcPair.second);
		}
		auto mergeMaskMap = [](std::unordered_map<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>>& dstMap,
		                       const std::unordered_map<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>>& srcMap) {
			for (const auto& maskPair : srcMap) {
				if (maskPair.first == 0 || !mvkAnySamplerBit(maskPair.second)) { continue; }
				auto& dst = dstMap[maskPair.first];
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					dst[s] |= maskPair.second[s];
				}
			}
		};
		mergeMaskMap(_pipelineSamplerLodBiasMasks, srcPLC->_pipelineSamplerLodBiasMasks);
		mergeMaskMap(_pipelineSamplerReductionMasks, srcPLC->_pipelineSamplerReductionMasks);
		// keep srcPLC strictly read-only here (concurrent vkMergePipelineCaches from an
		// externally-synchronized srcCache is valid under Vulkan). Harvest both persisted and
		// live GPU telemetry slots directly into this destination cache.
		for (const auto& rgPair : srcPLC->_pipelineActive2DRaygenMasks) {
			if (rgPair.first != 0 && rgPair.second != 0) {
				_pipelineActive2DRaygenMasks[rgPair.first] |= rgPair.second;
			}
		}
		for (const auto& slot : srcPLC->_rtRaygenTelemetrySlots) {
			if (!slot || slot->pipelineKey == 0) { continue; }
			const bool dead = slot->pipelineDestroyed.load(std::memory_order_acquire);
			uint64_t obs = slot->readObservedMask();
			if (obs != 0) {
				_pipelineActive2DRaygenMasks[slot->pipelineKey] |= obs;
			}
			// Propagate live telemetry slots into the destination cache (read-only on srcPLC)
			// so worker-thread merge-before-dispatch retains telemetry even after srcPLC is destroyed.
			if (!dead) {
				bool alreadyPresent = false;
				for (const auto& existing : _rtRaygenTelemetrySlots) {
					if (existing.get() == slot.get()) { alreadyPresent = true; break; }
				}
				if (!alreadyPresent) {
					_rtRaygenTelemetrySlots.push_back(slot);
				}
			}
		}
		// Metal binary archives cannot be merged (population requires the original
		// pipeline descriptors), so the sources' GPU binaries (both the general and
		// the RT archive) are dropped; their merged MSL still avoids reconversion,
		// and this cache's archives repopulate on the next creation of each pipeline.
	}
	_hasUnconsumedSizePoll = false;		// a merge is a fresh baseline for size-poll coalescing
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
				// "off" state is MVK_MEMSEM_TEST_NO_FENCES, which reproduces a race -- a cache
				// entry made under the knob must never be served to a run without it.
				opt.memory_model_fences,
				opt.replace_recursive_inputs,
				opt.agx_manual_cube_grad_fixup,
				opt.robust_buffer_access,
				// keyed — the same vertex module converts with and without
				// the vertex-input guard, and the guard's buffer index and table size are baked
				// into the MSL, so all three belong in the cache key.
				opt.vertex_input_robustness,
				opt.vertex_bounds_buffer_index,
				opt.vertex_bounds_count,
				opt.supports_device_atomic64_min_max,
				opt.emulate_device_atomic64,
				opt.safe_subgroup_reduce,
				opt.subgroup_op_barrier,
				opt.atomic64_lock_table_buffer_index,
				opt.atomic64_lock_table_cells_log2,
				opt.atomic64_lock_free_unsafe,
				opt.demote_fp64_to_fp32,
				opt.force_fragment_with_side_effects_execution,
				opt.input_attachment_is_ds_attachment,
				opt.auto_disable_rasterization,
				opt.use_fast_math_pragmas,
				opt.rt_intersection_function_buffer,
				// keyed, and it MUST be. The null-record guard changes the emitted MSL,
				// and its only "off" state is a test knob that reproduces a GPU hang — a
				// cache entry made under the knob must never be served to a run without it.
				opt.rt_null_record_guard,
				// keyed, and it MUST be. The caller-ray-state policy changes the emitted
				// MSL of every trace helper, and two of its three values are test knobs — one
				// that reproduces the emission for an A/B and one that is a recursion
				// defect on purpose. A cache entry made under either must never be served to a
				// run without it.
				opt.rt_trace_ctx_save,
				opt.rt_max_ray_payload_size,
				// Keyed, and it must be, for the same reason as the payload
				// capacity above — it changes the `ray_data spvTravPayload` layout every stage
				// module of the pipeline is compiled against, and two pipelines with different
				// answers must never share a cache entry. MVK_RTPIPE_TEST_HITATTR_32 is a third
				// way to move it.
				opt.rt_max_hit_attribute_size,
				opt.rt_plain_trace_flags_mask,
				opt.rt_pipeline_trace_flags,
				opt.rt_procedural_hit_groups,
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
				opt.emulate_sampler_reduction,
				opt.sampler_records_buffer_index,
				opt.sampler_records_per_stage_buffer,
				opt.emulate_sampler_lod_bias,
				opt.enable_per_vertex_inputs,
				opt.enable_device_robust_zero,
				opt.robust_zero_buffer_index,
				opt.subgroup_ballot_32bit,
				opt.rt_plain_triangle_pass,
				opt.rt_test_apple10_ifb_mask64,
				opt.agx_sanitize_infinite_position_w,
				opt.rt_has_closest_hit_stage,
				opt.rt_needs_world_space_data,
				opt.rt_monolithic_stage,
				opt.force_position_invariant,
				opt.constant_buffer_device_demote_bytes,
				opt.constant_buffer_device_demote_min_descriptors,
				opt.constant_buffer_device_demote_min_loads,
				opt.constant_buffer_device_demote_min_ubos,
				opt.sampler_record_function_constants,
				opt.sampler_reduce_mip0_gather);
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
				opt.mslEntryPointNameOverride,
				opt.rtEmbeddedAnyHitName,
				opt.rtSoftwareTraversal,	// changes two stage kinds' signatures, so it is part of the key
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
				rb.outIsUsedByShader,
				rb.isInlineUniformBlock);
	}

	template<class Archive>
	void serialize(Archive & archive, DescriptorBinding& db) {
		archive(db.stage,
				db.descriptorSet,
				db.binding,
				db.index);
	}

	template<class Archive>
	void serialize(Archive & archive, SamplerRecordDescriptor& sr) {
		archive(sr.stage,
				sr.descriptorSet,
				sr.binding,
				sr.indexOrWord0,
				sr.word1,
				sr.isConstant);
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
				cfg.sizedBufferDescriptorSetMask,
				cfg.fixedSpecConstants,
				cfg.samplerRecordDescriptors,
				cfg.outFallbackUsedBindings,
				cfg.fbFetchSlotMap,
				cfg.elementMajorPlanarDescriptorSetMask);
	}

	template<class Archive>
	void serialize(Archive & archive, SPIRVToMSLSamplerRecordFC& srfc) {
		archive(srfc.descriptorSet,
				srfc.binding,
				srfc.constantIdX,
				srfc.constantIdY,
				srfc.usageFlags);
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
				scr.needsAtomic64LockTable,
				scr.usesEmulatedInt64Atomics,
				scr.emulatedInt64AtomicsMinMaxOnly,
				scr.needsSamplerRecordsBuffer,
				scr.needsRobustZeroBuffer,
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
				scr.meshSlabSpecConstantID,
				scr.samplerRecordFCs);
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

void MVKPipelineCache::detachLiveHandle() {
	if (_liveHandle) {
		std::unique_lock<std::shared_mutex> lk(_liveHandle->lock);
		_liveHandle->cache = nullptr;
	}
}

bool MVKPipelineCache::getPipelineLodBiasMask(uint64_t pipelineKey,
											  std::array<uint64_t, kMVKMaxDescriptorSetCount>& outMask) {
	if (pipelineKey == 0) { return false; }
	auto lookup = [&]() -> bool {
		auto it = _pipelineSamplerLodBiasMasks.find(pipelineKey);
		if (it == _pipelineSamplerLodBiasMasks.end() || !mvkAnySamplerBit(it->second)) {
			return false;
		}
		outMask = it->second;
		return true;
	};
	if (_isExternallySynchronized) { return lookup(); }
	lock_guard<mutex> lock(_shaderCacheLock);
	return lookup();
}

void MVKPipelineCache::recordPipelineLodBiasMask(uint64_t pipelineKey,
												 const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask) {
	if (pipelineKey == 0 || !mvkAnySamplerBit(mask)) { return; }
	auto insert = [&]() {
		auto& dst = _pipelineSamplerLodBiasMasks[pipelineKey];
		bool changed = false;
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			uint64_t updated = dst[s] | mask[s];
			if (updated != dst[s]) {
				dst[s] = updated;
				changed = true;
			}
		}
		if (changed) { markDirty(); }
	};
	if (_isExternallySynchronized) {
		insert();
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		insert();
	}
}

bool MVKPipelineCache::getPipelineReductionMask(uint64_t pipelineKey,
												std::array<uint64_t, kMVKMaxDescriptorSetCount>& outMask) {
	if (pipelineKey == 0) { return false; }
	auto lookup = [&]() -> bool {
		auto it = _pipelineSamplerReductionMasks.find(pipelineKey);
		if (it == _pipelineSamplerReductionMasks.end() || !mvkAnySamplerBit(it->second)) {
			return false;
		}
		outMask = it->second;
		return true;
	};
	if (_isExternallySynchronized) { return lookup(); }
	lock_guard<mutex> lock(_shaderCacheLock);
	return lookup();
}

void MVKPipelineCache::recordPipelineReductionMask(uint64_t pipelineKey,
												   const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask) {
	if (pipelineKey == 0 || !mvkAnySamplerBit(mask)) { return; }
	auto insert = [&]() {
		auto& dst = _pipelineSamplerReductionMasks[pipelineKey];
		bool changed = false;
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			uint64_t updated = dst[s] | mask[s];
			if (updated != dst[s]) {
				dst[s] = updated;
				changed = true;
			}
		}
		if (changed) { markDirty(); }
	};
	if (_isExternallySynchronized) {
		insert();
	} else {
		lock_guard<mutex> lock(_shaderCacheLock);
		insert();
	}
}

void MVKPipelineCache::harvestRTRaygenTelemetryImpl(
	MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4>& outRetiredSlots) {
	if (_rtRaygenTelemetrySlots.empty()) { return; }
	bool changed = false;
	size_t writeIdx = 0;
	for (size_t readIdx = 0; readIdx < _rtRaygenTelemetrySlots.size(); readIdx++) {
		auto& slot = _rtRaygenTelemetrySlots[readIdx];
		if (!slot) { continue; }
		// Load pipelineDestroyed with acquire BEFORE reading telemetry so we synchronize-with
		// ~MVKRayTracingPipeline() (and VUID-vkDestroyPipeline-pipeline-00765 GPU quiescence)
		// and never drop a retired slot without harvesting its final GPU writes first.
		const bool dead = slot->pipelineDestroyed.load(std::memory_order_acquire);
		if (slot->pipelineKey != 0) {
			uint64_t obs = slot->readObservedMask();
			if (obs != 0) {
				uint64_t& dst = _pipelineActive2DRaygenMasks[slot->pipelineKey];
				uint64_t updated = dst | obs;
				if (updated != dst) {
					dst = updated;
					changed = true;
				}
			}
		}
		if (!dead) {
			if (writeIdx != readIdx) {
				_rtRaygenTelemetrySlots[writeIdx] = std::move(slot);
			}
			writeIdx++;
		} else {
			outRetiredSlots.push_back(std::move(slot));
		}
	}
	_rtRaygenTelemetrySlots.resize(writeIdx);
	if (changed) { markDirty(); }
}

bool MVKPipelineCache::getPipelineActive2DRaygenMask(uint64_t pipelineKey, uint64_t& outMask) {
	if (pipelineKey == 0) { return false; }
	MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4> retiredSlots;
	bool found = false;
	{
		lock_guard<mutex> lock(_shaderCacheLock);
		harvestRTRaygenTelemetryImpl(retiredSlots);
		auto it = _pipelineActive2DRaygenMasks.find(pipelineKey);
		if (it != _pipelineActive2DRaygenMasks.end() && it->second != 0) {
			outMask = it->second;
			found = true;
		}
	}
	return found;
}

void MVKPipelineCache::registerRTRaygenTelemetrySlot(const std::shared_ptr<MVKRTRaygenTelemetrySlot>& slot) {
	if (!slot || slot->pipelineKey == 0 || !slot->mtlBuffer) { return; }
	MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4> retiredSlots;
	{
		lock_guard<mutex> lock(_shaderCacheLock);
		harvestRTRaygenTelemetryImpl(retiredSlots);
		_rtRaygenTelemetrySlots.push_back(slot);
	}
}

MVKPipelineCache::MVKPipelineCache(MVKDevice* device, const VkPipelineCacheCreateInfo* pCreateInfo) :
	MVKVulkanAPIDeviceObject(device),
	_binaryArchiveGate(std::make_shared<MVKBinaryArchiveGate>()),
	_isExternallySynchronized(getEnabledPipelineCreationCacheControlFeatures().pipelineCreationCacheControl &&
							  mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT)),
	_isMergeInternallySynchronized(getEnabledPipelineCreationCacheControlFeatures().pipelineCreationCacheControl &&
								   mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_PIPELINE_CACHE_CREATE_INTERNALLY_SYNCHRONIZED_MERGE_BIT_KHR)) {

	readData(pCreateInfo);
	if (!_isExternallySynchronized) {
		// Standalone serial queue at an explicit QoS: workers holding the archive gate's ioLock must
		// not be demoted below the creating threads that later wait on that lock or on this queue.
		dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
			DISPATCH_QUEUE_SERIAL, MVK_APPLE_SILICON_ONLY ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT, 0);
		_archiveAddQueue = dispatch_queue_create("com.moltenvk.pipecache.archiveAdd", attr);
		_liveHandle = std::make_shared<MVKLivePipelineCacheHandle>();
		_liveHandle->cache = this;
	}
}

MVKPipelineCache::~MVKPipelineCache() {
	detachLiveHandle();
	// Adds still queued for this cache can no longer reach a serialized blob; skip their Metal work.
	if (_binaryArchiveGate) { _binaryArchiveGate->shuttingDown.store(true, std::memory_order_release); }
	drainArchiveAddQueue();
	if (_archiveAddQueue) {
		dispatch_release(_archiveAddQueue);
		_archiveAddQueue = nil;
	}
	for (auto& pair : _shaderCache) { pair.second->destroy(); }
	_shaderCache.clear();
	[_mtlBinaryArchive release];
	_mtlBinaryArchive = nil;
	_binaryArchiveGate.reset();		// removes & releases rehydrated general tempURL after archive drops
	[_mtlBinaryArchiveRT release];
	_mtlBinaryArchiveRT = nil;
	if (_mtlBinaryArchiveRTTempURL) {
		[NSFileManager.defaultManager removeItemAtURL: _mtlBinaryArchiveRTTempURL error: nil];
		[_mtlBinaryArchiveRTTempURL release];
	}
}


#pragma mark -
#pragma mark MVKRenderPipelineCompiler

static inline bool mvkShouldProbeAppArchive(const MVKBinaryArchiveLookupSet* pLookup) {
	return pLookup && pLookup->appSnap && !mvkPipeCacheTestFailGeneralAdd() &&
		   (pLookup->appSnap.hasContent ||
			pLookup->appSnap.gate->wasRehydrated.load(std::memory_order_acquire));
}

static inline bool mvkShouldProbeDevArchive(const MVKBinaryArchiveLookupSet* pLookup) {
	if (!pLookup || !pLookup->devCache) { return false; }
	if (pLookup->domain == MVKPersistDomain::General && mvkPipeCacheTestFailGeneralAdd()) {
		return false;
	}
	return true;
}

id<MTLRenderPipelineState> MVKRenderPipelineCompiler::newMTLRenderPipelineState(MTLRenderPipelineDescriptor* mtlRPLDesc,
																				MVKDeferredCompileDiagnostics* pDeferredDiag,
																				const MVKBinaryArchiveLookupSet* pLookup,
																				uint32_t* pOutHitMask,
																				uint64_t* pOutDevSnapEpoch,
																				MVKPipelineCache* pColdMissAppCache) {
	if (pOutHitMask) { *pOutHitMask = kMVKArchiveHitNone; }
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	// compile runs entirely under _completionLock, so its Y observation record is
	// captured here and written after the scope ends.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLRenderPipelineDescriptor* descCopy = [mtlRPLDesc copy];
	std::string compObs;
	id<MTLRenderPipelineState> rps = nil;

	bool callerHit = false;
	uint64_t hitStartTime = 0;
	uint64_t hitObsStartNs = 0;
	id<MTLRenderPipelineState> hitPS = nil;
	if (pLookup) {
		hitObsStartNs = beginCallerHitTiming(hitStartTime);
		uint32_t hitMask = kMVKArchiveHitNone;
		descCopy.binaryArchives = nil;
		if (mvkShouldProbeAppArchive(pLookup)) {
			@autoreleasepool {
				std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
				MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
				descCopy.binaryArchives = @[ pLookup->appSnap.archive ];
				NSError* hitErr = nil;
				hitPS = [mtlDev newRenderPipelineStateWithDescriptor: descCopy
															 options: MTLPipelineOptionFailOnBinaryArchiveMiss
														  reflection: nil
															   error: &hitErr];
				descCopy.binaryArchives = nil;
			}
			if (hitPS) {
				hitMask = kMVKArchiveHitApp;
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
			}
		}
		if (!hitPS && mvkShouldProbeDevArchive(pLookup)) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				hitPS = MVKPersistentBinaryArchiveCache::probeRenderPipeline(mtlDev, descCopy, devSnap);
				if (hitPS) { hitMask = kMVKArchiveHitDevice; }
			}
			devSnap.release();
		}
		if (hitPS) {
			callerHit = true;
			if (pOutHitMask) { *pOutHitMask = hitMask; }
		}
	}
	if (!callerHit && pColdMissAppCache) {
		pColdMissAppCache->applyMTLBinaryArchive(descCopy);
	}
	{
		unique_lock<mutex> lock(_completionLock);
		if (callerHit) {
			_mtlRenderPipelineState = hitPS;
			hitPS = nil;
			completeCallerHitLocked(hitStartTime, hitObsStartNs, compObs);
		} else {
			compile(lock, compObs, ^{
				@synchronized (mtlDev) {
					[mtlDev newRenderPipelineStateWithDescriptor: descCopy
											   completionHandler: ^(id<MTLRenderPipelineState> ps, NSError* error) {
												   bool isLate = compileComplete(ps, error);
												   if (isLate) { destroy(); }
											   }];
				}
			}, pDeferredDiag);
		}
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
																				MVKDeferredCompileDiagnostics* pDeferredDiag,
																				const MVKBinaryArchiveLookupSet* pLookup,
																				uint32_t* pOutHitMask,
																				uint64_t* pOutDevSnapEpoch,
																				MVKPipelineCache* pColdMissAppCache,
																				bool suppressOccupancyObs) {
	if (pOutHitMask) { *pOutHitMask = kMVKArchiveHitNone; }
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	// as above — Y and occupancy records captured under the lock, written after it.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLMeshRenderPipelineDescriptor* descCopy = [mtlRPLDesc copy];
	std::string compObs;
	std::string occObs;
	id<MTLRenderPipelineState> rps = nil;

	bool callerHit = false;
	uint64_t hitStartTime = 0;
	uint64_t hitObsStartNs = 0;
	id<MTLRenderPipelineState> hitPS = nil;
	if (pLookup) {
		hitObsStartNs = beginCallerHitTiming(hitStartTime);
		uint32_t hitMask = kMVKArchiveHitNone;
		if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
			descCopy.binaryArchives = nil;
			if (mvkShouldProbeAppArchive(pLookup)) {
				@autoreleasepool {
					std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
					MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
					descCopy.binaryArchives = @[ pLookup->appSnap.archive ];
					NSError* hitErr = nil;
					hitPS = [mtlDev newRenderPipelineStateWithMeshDescriptor: descCopy
																	 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																  reflection: nil
																	   error: &hitErr];
					descCopy.binaryArchives = nil;
				}
				if (hitPS) {
					hitMask = kMVKArchiveHitApp;
					if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
				}
			}
		}
		if (!hitPS && mvkShouldProbeDevArchive(pLookup)) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				hitPS = MVKPersistentBinaryArchiveCache::probeMeshPipeline(mtlDev, descCopy, devSnap);
				if (hitPS) { hitMask = kMVKArchiveHitDevice; }
			}
			devSnap.release();
		}
		if (hitPS) {
			callerHit = true;
			if (pOutHitMask) { *pOutHitMask = hitMask; }
		}
	}
	if (!callerHit && pColdMissAppCache) {
		pColdMissAppCache->applyMTLBinaryArchive(descCopy);
	}
	{	// the lock scope
		unique_lock<mutex> lock(_completionLock);
		if (callerHit) {
			_mtlRenderPipelineState = hitPS;
			hitPS = nil;
			completeCallerHitLocked(hitStartTime, hitObsStartNs, compObs);
		} else {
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
		}

		if (!suppressOccupancyObs && mvkOccupancyObsFile()) {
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

void MVKRenderPipelineCompiler::beginAsyncMTLRenderPipelineState(MTLMeshRenderPipelineDescriptor* mtlRPLDesc,
																 const MVKBinaryArchiveLookupSet* pLookup,
																 bool suppressOccupancyObs,
																 uint64_t* pOutDevSnapEpoch,
																 bool parallelAppProbe) {
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	_asyncMeshDescCopy = [mtlRPLDesc copy];		// retained until ~MVKRenderPipelineCompiler()
	_asyncSuppressOccupancyObs = suppressOccupancyObs;
	_asyncBinaryArchiveHitMask = kMVKArchiveHitNone;
	_asyncNeedsDevHydrateRetry = false;
	_asyncPendingDevCache = nullptr;
	_asyncPendingDomain = MVKPersistDomain::General;
	_asyncPendingDirectMSLNoApp = false;

	const bool wantAppProbe = mvkShouldProbeAppArchive(pLookup);
	const bool wantDevProbe = mvkShouldProbeDevArchive(pLookup);
	std::shared_ptr<MVKBinaryArchiveSnapshot> blockAppSnap;
	std::shared_ptr<MVKPersistentBinaryArchiveCache::DomainSnapshot> blockDevSnap;
	bool deferHydrateOnAppMiss = false;

	if (wantAppProbe && parallelAppProbe) {
		// Multi-lane parallel warm reload (mesh companions / GS overlapped wave): probe appSnap
		// concurrently across lanes on getMVKCompileInitQueue() under shared_lock(ioLock),
		// preserving 0 disk hydration on 100%-app-warm while avoiding caller-thread serialization.
		blockAppSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
		blockAppSnap->archive = [pLookup->appSnap.archive retain];
		blockAppSnap->gate = pLookup->appSnap.gate;
		blockAppSnap->hasContent = pLookup->appSnap.hasContent;
		if (pLookup->devCache) {
			_asyncPendingDevCache = pLookup->devCache;
			_asyncPendingDomain = pLookup->domain;
			_asyncPendingDirectMSLNoApp = pLookup->directMSLLibraryWithoutAppCache;
		}
		if (wantDevProbe) {
			if (pLookup->devCache->isHydrated()) {
				auto devSnap = pLookup->devCache->snapshotForLookup(
					pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
				if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
				if (devSnap.hasArchives()) {
					blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
				}
			} else if (!pLookup->failOnCompileRequired) {
				deferHydrateOnAppMiss = true;
			}
		}
	} else {
		// Step [1]: Probe populated app VkPipelineCache archive synchronously on the caller thread
		// before consulting the auxiliary persistent cache so warm app hits pay zero disk hydration.
		if (wantAppProbe) {
			uint64_t hitStartTime = 0;
			uint64_t hitObsStartNs = beginCallerHitTiming(hitStartTime);
			id<MTLRenderPipelineState> hitPS = nil;
			if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
				@autoreleasepool {
					std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
					MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
					_asyncMeshDescCopy.binaryArchives = @[ pLookup->appSnap.archive ];
					NSError* hitErr = nil;
					hitPS = [_mtlDevice newRenderPipelineStateWithMeshDescriptor: _asyncMeshDescCopy
																		 options: MTLPipelineOptionFailOnBinaryArchiveMiss
																	  reflection: nil
																		   error: &hitErr];
					_asyncMeshDescCopy.binaryArchives = nil;
				}
			}
			if (hitPS) {
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
				{
					lock_guard<mutex> lock(_completionLock);
					_mtlRenderPipelineState = hitPS;
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					completeAsyncCallerHitLocked(hitStartTime, hitObsStartNs);
				}
				return;
			}
		}

		// Step [2] snapshot: lazy single-flight disk hydration runs strictly on the API caller thread
		// before dispatching to getMVKCompileInitQueue(); the block holds zero raw device pointers.
		if (wantDevProbe) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
			}
		}
	}

	id<MTLDevice> blockDev = [_mtlDevice retain];
	MTLMeshRenderPipelineDescriptor* blockDesc = [_asyncMeshDescCopy retain];

	beginAsyncCompile(^{
		@autoreleasepool {
			if (blockAppSnap && *blockAppSnap) {
				id<MTLRenderPipelineState> hitPS = nil;
				if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
					std::shared_lock<MVKSharedMutex> ioLk(blockAppSnap->gate->ioLock);
					MVKSharedLockCapability ioCap(ioLk, blockAppSnap->gate->ioLock);
					blockDesc.binaryArchives = @[ blockAppSnap->archive ];
					NSError* hitErr = nil;
					hitPS = [blockDev newRenderPipelineStateWithMeshDescriptor: blockDesc
																	   options: MTLPipelineOptionFailOnBinaryArchiveMiss
																	reflection: nil
																		 error: &hitErr];
					blockDesc.binaryArchives = nil;
				}
				blockAppSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					if (blockDevSnap) { blockDevSnap->release(); }
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
					}
					[blockDesc release];
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
				if (deferHydrateOnAppMiss) {
					_asyncNeedsDevHydrateRetry = true;
					bool isLate = compileComplete(nil, nil);
					[blockDesc release];
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
			}
			if (blockDevSnap && blockDevSnap->hasArchives()) {
				id<MTLRenderPipelineState> hitPS =
					MVKPersistentBinaryArchiveCache::probeMeshPipeline(blockDev, blockDesc, *blockDevSnap);
				blockDevSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitDevice;
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
					}
					[blockDesc release];
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
			}
			@synchronized (blockDev) {
				[blockDev newRenderPipelineStateWithMeshDescriptor: blockDesc
														   options: MTLPipelineOptionNone
												 completionHandler: ^(id<MTLRenderPipelineState> ps, MTLRenderPipelineReflection*, NSError* error) {
													 bool isLate = compileComplete(ps, error);
													 if (isLate) { destroy(); }
												 }];
			}
			[blockDesc release];
			[blockDev release];
		}
	});
}

void MVKRenderPipelineCompiler::beginAsyncMTLRenderPipelineState(MTLRenderPipelineDescriptor* mtlRPLDesc,
																 const MVKBinaryArchiveLookupSet* pLookup,
																 bool suppressOccupancyObs,
																 uint64_t* pOutDevSnapEpoch,
																 bool parallelAppProbe) {
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	_asyncRenderDescCopy = [mtlRPLDesc copy];	// retained until ~MVKRenderPipelineCompiler()
	_asyncSuppressOccupancyObs = suppressOccupancyObs;
	_asyncBinaryArchiveHitMask = kMVKArchiveHitNone;
	_asyncNeedsDevHydrateRetry = false;
	_asyncPendingDevCache = nullptr;
	_asyncPendingDomain = MVKPersistDomain::General;
	_asyncPendingDirectMSLNoApp = false;

	const bool wantAppProbe = mvkShouldProbeAppArchive(pLookup);
	const bool wantDevProbe = mvkShouldProbeDevArchive(pLookup);
	std::shared_ptr<MVKBinaryArchiveSnapshot> blockAppSnap;
	std::shared_ptr<MVKPersistentBinaryArchiveCache::DomainSnapshot> blockDevSnap;
	bool deferHydrateOnAppMiss = false;

	if (wantAppProbe && parallelAppProbe) {
		blockAppSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
		blockAppSnap->archive = [pLookup->appSnap.archive retain];
		blockAppSnap->gate = pLookup->appSnap.gate;
		blockAppSnap->hasContent = pLookup->appSnap.hasContent;
		if (pLookup->devCache) {
			_asyncPendingDevCache = pLookup->devCache;
			_asyncPendingDomain = pLookup->domain;
			_asyncPendingDirectMSLNoApp = pLookup->directMSLLibraryWithoutAppCache;
		}
		if (wantDevProbe) {
			if (pLookup->devCache->isHydrated()) {
				auto devSnap = pLookup->devCache->snapshotForLookup(
					pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
				if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
				if (devSnap.hasArchives()) {
					blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
				}
			} else if (!pLookup->failOnCompileRequired) {
				deferHydrateOnAppMiss = true;
			}
		}
	} else {
		if (wantAppProbe) {
			uint64_t hitStartTime = 0;
			uint64_t hitObsStartNs = beginCallerHitTiming(hitStartTime);
			id<MTLRenderPipelineState> hitPS = nil;
			@autoreleasepool {
				std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
				MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
				_asyncRenderDescCopy.binaryArchives = @[ pLookup->appSnap.archive ];
				NSError* hitErr = nil;
				hitPS = [_mtlDevice newRenderPipelineStateWithDescriptor: _asyncRenderDescCopy
																 options: MTLPipelineOptionFailOnBinaryArchiveMiss
															  reflection: nil
																   error: &hitErr];
				_asyncRenderDescCopy.binaryArchives = nil;
			}
			if (hitPS) {
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
				{
					lock_guard<mutex> lock(_completionLock);
					_mtlRenderPipelineState = hitPS;
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					completeAsyncCallerHitLocked(hitStartTime, hitObsStartNs);
				}
				return;
			}
		}

		if (wantDevProbe) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
			}
		}
	}

	id<MTLDevice> blockDev = [_mtlDevice retain];
	MTLRenderPipelineDescriptor* blockDesc = [_asyncRenderDescCopy retain];

	beginAsyncCompile(^{
		@autoreleasepool {
			if (blockAppSnap && *blockAppSnap) {
				id<MTLRenderPipelineState> hitPS = nil;
				{
					std::shared_lock<MVKSharedMutex> ioLk(blockAppSnap->gate->ioLock);
					MVKSharedLockCapability ioCap(ioLk, blockAppSnap->gate->ioLock);
					blockDesc.binaryArchives = @[ blockAppSnap->archive ];
					NSError* hitErr = nil;
					hitPS = [blockDev newRenderPipelineStateWithDescriptor: blockDesc
																   options: MTLPipelineOptionFailOnBinaryArchiveMiss
																reflection: nil
																	 error: &hitErr];
					blockDesc.binaryArchives = nil;
				}
				blockAppSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					if (blockDevSnap) { blockDevSnap->release(); }
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
						[blockDesc release];
					}
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
				if (deferHydrateOnAppMiss) {
					_asyncNeedsDevHydrateRetry = true;
					bool isLate = compileComplete(nil, nil);
					@synchronized (blockDev) {
						[blockDesc release];
					}
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
			}
			if (blockDevSnap && blockDevSnap->hasArchives()) {
				id<MTLRenderPipelineState> hitPS =
					MVKPersistentBinaryArchiveCache::probeRenderPipeline(blockDev, blockDesc, *blockDevSnap);
				blockDevSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitDevice;
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
						[blockDesc release];
					}
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
			}
			@synchronized (blockDev) {
				[blockDev newRenderPipelineStateWithDescriptor: blockDesc
													   options: MTLPipelineOptionNone
											 completionHandler: ^(id<MTLRenderPipelineState> ps, MTLRenderPipelineReflection*, NSError* error) {
												 bool isLate = compileComplete(ps, error);
												 if (isLate) { destroy(); }
											 }];
			}
			@synchronized (blockDev) {
				[blockDesc release];
			}
			[blockDev release];
		}
	});
}

id<MTLRenderPipelineState> MVKRenderPipelineCompiler::awaitMTLRenderPipelineState(MVKDeferredCompileDiagnostics& deferredDiag,
																				  uint32_t* pOutBinaryArchiveHitMask,
																				  uint64_t* pOutDevSnapEpoch) {
	if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = kMVKArchiveHitNone; }
	std::string compObs;
	std::string occObs;
	id<MTLRenderPipelineState> rps = nil;
	bool needHydrateRetry = false;
	bool noteParallelAppHit = false;
	{
		unique_lock<mutex> lock(_completionLock);

		awaitCompile(lock, compObs, deferredDiag);

		// Only read worker-written state when _isCompileDone == true (formal happens-before edge
		// via compileComplete -> _completionLock). On timeout (!_isCompileDone) the worker may
		// still be executing on getMVKCompileInitQueue().
		if (_isCompileDone) {
			if (_asyncNeedsDevHydrateRetry && _asyncPendingDevCache) {
				needHydrateRetry = true;
			} else {
				if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = _asyncBinaryArchiveHitMask; }
				if ((_asyncBinaryArchiveHitMask & kMVKArchiveHitApp) != 0 && _asyncPendingDevCache) {
					noteParallelAppHit = true;
				}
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
				rps = [_mtlRenderPipelineState retain];
			}
		}
	}
	if (needHydrateRetry) {
		MVKBinaryArchiveLookupSet retryLookup;
		retryLookup.devCache = _asyncPendingDevCache;
		retryLookup.domain = _asyncPendingDomain;
		retryLookup.failOnCompileRequired = false;
		retryLookup.directMSLLibraryWithoutAppCache = _asyncPendingDirectMSLNoApp;
		uint32_t retryHitMask = kMVKArchiveHitNone;
		uint64_t retryEpoch = 0;
		MVKRenderPipelineCompiler* retryPLC = new MVKRenderPipelineCompiler(_owner);
		if (_asyncMeshDescCopy) {
			rps = retryPLC->newMTLRenderPipelineState(_asyncMeshDescCopy, &deferredDiag, &retryLookup, &retryHitMask, &retryEpoch, nullptr, _asyncSuppressOccupancyObs);
		} else if (_asyncRenderDescCopy) {
			rps = retryPLC->newMTLRenderPipelineState(_asyncRenderDescCopy, &deferredDiag, &retryLookup, &retryHitMask, &retryEpoch, nullptr);
		}
		retryPLC->destroy();
		if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = retryHitMask; }
		if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = retryEpoch; }
		return rps;
	}
	if (noteParallelAppHit) { _asyncPendingDevCache->noteAppHit(_asyncPendingDomain); }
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
}


#pragma mark -
#pragma mark MVKComputePipelineCompiler

id<MTLComputePipelineState> MVKComputePipelineCompiler::newMTLComputePipelineState(MTLComputePipelineDescriptor* plDesc,
																				   MVKDeferredCompileDiagnostics* pDeferredDiag,
																				   const MVKBinaryArchiveLookupSet* pLookup,
																				   uint32_t* pOutHitMask,
																				   uint64_t* pOutDevSnapEpoch,
																				   MVKPipelineCache* pColdMissAppCache,
																				   bool coldMissUseRTAppArchive) {
	if (pOutHitMask) { *pOutHitMask = kMVKArchiveHitNone; }
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	// compile runs entirely under _completionLock, and so did the width-probe / occupancy
	// records below — an fopen()/fwrite()/fclose() on the same lock the Metal compile-completion
	// handler takes. All records are now FORMATTED under the lock and WRITTEN after it.
	id<MTLDevice> mtlDev = _mtlDevice;
	MTLComputePipelineDescriptor* descCopy = [plDesc copy];
	std::string compObs;
	std::string widthObs;
	std::string occObs;
	id<MTLComputePipelineState> cps = nil;

	bool callerHit = false;
	uint64_t hitStartTime = 0;
	uint64_t hitObsStartNs = 0;
	id<MTLComputePipelineState> hitPS = nil;
	if (pLookup) {
		hitObsStartNs = beginCallerHitTiming(hitStartTime);
		uint32_t hitMask = kMVKArchiveHitNone;
		descCopy.binaryArchives = nil;
		if (pLookup->appRTCache) {
			hitPS = pLookup->appRTCache->probeMTLBinaryArchiveRTHit(descCopy);
			if (hitPS) {
				hitMask = kMVKArchiveHitApp;
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
			}
		} else if (mvkShouldProbeAppArchive(pLookup)) {
			@autoreleasepool {
				std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
				MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
				descCopy.binaryArchives = @[ pLookup->appSnap.archive ];
				NSError* hitErr = nil;
				hitPS = [mtlDev newComputePipelineStateWithDescriptor: descCopy
															  options: MTLPipelineOptionFailOnBinaryArchiveMiss
														   reflection: nil
																error: &hitErr];
				descCopy.binaryArchives = nil;
			}
			if (hitPS) {
				hitMask = kMVKArchiveHitApp;
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
			}
		}
		if (!hitPS && mvkShouldProbeDevArchive(pLookup)) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				hitPS = MVKPersistentBinaryArchiveCache::probeComputePipeline(mtlDev, descCopy, devSnap);
				if (hitPS) { hitMask = kMVKArchiveHitDevice; }
			}
			devSnap.release();
		}
		if (hitPS) {
			callerHit = true;
			if (pOutHitMask) { *pOutHitMask = hitMask; }
		}
	}
	if (!callerHit && pColdMissAppCache) {
		if (coldMissUseRTAppArchive) { pColdMissAppCache->applyMTLBinaryArchiveRT(descCopy); }
		else                         { pColdMissAppCache->applyMTLBinaryArchive(descCopy); }
	}
	{
		unique_lock<mutex> lock(_completionLock);
		if (callerHit) {
			_mtlComputePipelineState = hitPS;
			hitPS = nil;
			completeCallerHitLocked(hitStartTime, hitObsStartNs, compObs);
		} else {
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
		}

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
																   const MVKBinaryArchiveLookupSet* pLookup,
																   uint64_t* pOutDevSnapEpoch,
																   bool parallelAppProbe) {
	if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = 0; }
	_asyncComputeDescCopy = [plDesc copy];		// retained until ~MVKComputePipelineCompiler()
	_asyncBinaryArchiveHitMask = kMVKArchiveHitNone;
	_asyncNeedsDevHydrateRetry = false;
	_asyncPendingDevCache = nullptr;
	_asyncPendingDomain = MVKPersistDomain::General;
	_asyncPendingDirectMSLNoApp = false;

	const bool wantAppProbe = mvkShouldProbeAppArchive(pLookup);
	const bool wantDevProbe = mvkShouldProbeDevArchive(pLookup);
	std::shared_ptr<MVKBinaryArchiveSnapshot> blockAppSnap;
	std::shared_ptr<MVKPersistentBinaryArchiveCache::DomainSnapshot> blockDevSnap;
	bool deferHydrateOnAppMiss = false;

	if (wantAppProbe && parallelAppProbe) {
		blockAppSnap = std::make_shared<MVKBinaryArchiveSnapshot>();
		blockAppSnap->archive = [pLookup->appSnap.archive retain];
		blockAppSnap->gate = pLookup->appSnap.gate;
		blockAppSnap->hasContent = pLookup->appSnap.hasContent;
		if (pLookup->devCache) {
			_asyncPendingDevCache = pLookup->devCache;
			_asyncPendingDomain = pLookup->domain;
			_asyncPendingDirectMSLNoApp = pLookup->directMSLLibraryWithoutAppCache;
		}
		if (wantDevProbe) {
			if (pLookup->devCache->isHydrated()) {
				auto devSnap = pLookup->devCache->snapshotForLookup(
					pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
				if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
				if (devSnap.hasArchives()) {
					blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
				}
			} else if (!pLookup->failOnCompileRequired) {
				deferHydrateOnAppMiss = true;
			}
		}
	} else {
		if (wantAppProbe) {
			uint64_t hitStartTime = 0;
			uint64_t hitObsStartNs = beginCallerHitTiming(hitStartTime);
			id<MTLComputePipelineState> hitPS = nil;
			@autoreleasepool {
				std::shared_lock<MVKSharedMutex> ioLk(pLookup->appSnap.gate->ioLock);
				MVKSharedLockCapability ioCap(ioLk, pLookup->appSnap.gate->ioLock);
				_asyncComputeDescCopy.binaryArchives = @[ pLookup->appSnap.archive ];
				NSError* hitErr = nil;
				hitPS = [_mtlDevice newComputePipelineStateWithDescriptor: _asyncComputeDescCopy
																  options: MTLPipelineOptionFailOnBinaryArchiveMiss
															   reflection: nil
																	error: &hitErr];
				_asyncComputeDescCopy.binaryArchives = nil;
			}
			if (hitPS) {
				if (pLookup->devCache) { pLookup->devCache->noteAppHit(pLookup->domain); }
				{
					lock_guard<mutex> lock(_completionLock);
					_mtlComputePipelineState = hitPS;
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					completeAsyncCallerHitLocked(hitStartTime, hitObsStartNs);
				}
				return;
			}
		}

		if (wantDevProbe) {
			auto devSnap = pLookup->devCache->snapshotForLookup(
				pLookup->domain, pLookup->failOnCompileRequired, pLookup->directMSLLibraryWithoutAppCache);
			if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = devSnap.sealEpoch; }
			if (devSnap.hasArchives()) {
				blockDevSnap = std::make_shared<MVKPersistentBinaryArchiveCache::DomainSnapshot>(std::move(devSnap));
			}
		}
	}

	id<MTLDevice> blockDev = [_mtlDevice retain];
	MTLComputePipelineDescriptor* blockDesc = [_asyncComputeDescCopy retain];

	beginAsyncCompile(^{
		@autoreleasepool {
			if (blockAppSnap && *blockAppSnap) {
				id<MTLComputePipelineState> hitPS = nil;
				{
					std::shared_lock<MVKSharedMutex> ioLk(blockAppSnap->gate->ioLock);
					MVKSharedLockCapability ioCap(ioLk, blockAppSnap->gate->ioLock);
					blockDesc.binaryArchives = @[ blockAppSnap->archive ];
					NSError* hitErr = nil;
					hitPS = [blockDev newComputePipelineStateWithDescriptor: blockDesc
																	options: MTLPipelineOptionFailOnBinaryArchiveMiss
																 reflection: nil
																	  error: &hitErr];
					blockDesc.binaryArchives = nil;
				}
				blockAppSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitApp;
					if (blockDevSnap) { blockDevSnap->release(); }
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
					}
					[blockDesc release];
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
				if (deferHydrateOnAppMiss) {
					_asyncNeedsDevHydrateRetry = true;
					bool isLate = compileComplete(nil, nil);
					[blockDesc release];
					if (isLate) { destroy(); }
					[blockDev release];
					return;
				}
			}
			if (blockDevSnap && blockDevSnap->hasArchives()) {
				id<MTLComputePipelineState> hitPS =
					MVKPersistentBinaryArchiveCache::probeComputePipeline(blockDev, blockDesc, *blockDevSnap);
				blockDevSnap->release();
				if (hitPS) {
					_asyncBinaryArchiveHitMask = kMVKArchiveHitDevice;
					bool isLate = compileComplete(hitPS, nil);
					@synchronized (blockDev) {
						[hitPS release];
					}
					[blockDesc release];
					if (isLate) { destroy(); }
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
																					 uint32_t* pOutBinaryArchiveHitMask,
																					 uint64_t* pOutDevSnapEpoch) {
	if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = kMVKArchiveHitNone; }
	std::string compObs;
	std::string widthObs;
	std::string occObs;
	id<MTLComputePipelineState> cps = nil;
	bool needHydrateRetry = false;
	bool noteParallelAppHit = false;
	{
		unique_lock<mutex> lock(_completionLock);

		awaitCompile(lock, compObs, deferredDiag);

		if (_isCompileDone) {
			if (_asyncNeedsDevHydrateRetry && _asyncPendingDevCache) {
				needHydrateRetry = true;
			} else {
				if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = _asyncBinaryArchiveHitMask; }
				if ((_asyncBinaryArchiveHitMask & kMVKArchiveHitApp) != 0 && _asyncPendingDevCache) {
					noteParallelAppHit = true;
				}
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
				cps = [_mtlComputePipelineState retain];
			}
		}
	}
	if (needHydrateRetry) {
		MVKBinaryArchiveLookupSet retryLookup;
		retryLookup.devCache = _asyncPendingDevCache;
		retryLookup.domain = _asyncPendingDomain;
		retryLookup.failOnCompileRequired = false;
		retryLookup.directMSLLibraryWithoutAppCache = _asyncPendingDirectMSLNoApp;
		uint32_t retryHitMask = kMVKArchiveHitNone;
		uint64_t retryEpoch = 0;
		MVKComputePipelineCompiler* retryPLC = new MVKComputePipelineCompiler(_owner, _compilerType.c_str());
		if (_asyncComputeDescCopy) {
			cps = retryPLC->newMTLComputePipelineState(_asyncComputeDescCopy, &deferredDiag, &retryLookup, &retryHitMask, &retryEpoch, nullptr, false);
		}
		retryPLC->destroy();
		if (pOutBinaryArchiveHitMask) { *pOutBinaryArchiveHitMask = retryHitMask; }
		if (pOutDevSnapEpoch) { *pOutDevSnapEpoch = retryEpoch; }
		return cps;
	}
	if (noteParallelAppHit) { _asyncPendingDevCache->noteAppHit(_asyncPendingDomain); }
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
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::CompilerMSL::Options>(15);		// sizeof 256, archive 241, pad 15
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLShaderInterfaceVariable>();
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLResourceBinding>();
	missingBytes += mvkValidateCerealArchiveSize<SPIRV_CROSS_NAMESPACE::MSLConstexprSampler>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVWorkgroupSizeDimension>(3);		// sizeof 12, archive 9, pad 3
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVEntryPoint>(20);		// sizeof 64, archive 44, pad 20 (contains string)
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionOptions>(71);		// sizeof 376, archive 305, pad 71 (contains strings)
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLShaderInterfaceVariable>(3);		// sizeof 44, archive 41, pad 3
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLResourceBinding>(1);		// sizeof 136, archive 135, pad 1
	missingBytes += mvkValidateCerealArchiveSize<mvk::DescriptorBinding>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SamplerRecordDescriptor>(3);		// sizeof 24, archive 21, pad 3
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLFallbackUsedBinding>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLSubpassInputColorEntry>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLFramebufferFetchSlotMap>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::MVKGSRecordNode>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionConfiguration>(223);		// sizeof 640, archive 417, pad 223 (contains collections)
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLSamplerRecordFC>();
	missingBytes += mvkValidateCerealArchiveSize<mvk::SPIRVToMSLConversionResultInfo>(76);		// sizeof 256, archive 180, pad 76 (contains collections)
	missingBytes += mvkValidateCerealArchiveSize<mvk::MSLSpecializationMacroInfo>(22);		// sizeof 32, archive 10, pad 22 (contains string)
	missingBytes += mvkValidateCerealArchiveSize<MVKShaderModuleKey>();
	missingBytes += mvkValidateCerealArchiveSize<MVKCompressor<std::string>>(20);				// Contains collection
	assert(missingBytes == 0 && "Cereal Archive definitions incomplete. See previous logged errors.");
}
