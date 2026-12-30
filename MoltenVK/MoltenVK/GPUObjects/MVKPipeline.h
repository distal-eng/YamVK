/*
 * MVKPipeline.h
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

#include "MVKDevice.h"
#include "MVKRenderPass.h"
#include "MVKDescriptorSet.h"
#include "MVKShaderModule.h"
#include "MVKStateTracking.h"
#include "MVKSync.h"
#include "MVKSmallVector.h"
#include "MVKBitArray.h"
#include "MVKInlineArray.h"
#include "MVKTestKnobs.h"
#include <MoltenVKShaderConverter/SPIRVReflection.h>
#include <MoltenVKShaderConverter/SPIRVToMSLConverter.h>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <ostream>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>

#import <Metal/Metal.h>

class MVKCommandEncoder;
class MVKPipelineCache;
class MVKPersistentBinaryArchiveCache;
struct MVKVulkanGraphicsCommandEncoderState;

struct MVKShaderImplicitRezBinding {
	uint32_t stages[kMVKShaderStageCount];
};

#pragma mark - MVKDescriptorBindOperation

enum class MVKDescriptorBindOperationCode : uint8_t {
	BindBytes,
	BindBuffer,
	BindBufferDynamic,
	BindTexture,
	BindSampler,
	BindImmutableSampler,
	BindAccelerationStructure,
	BindBufferWithLiveCheck,
	BindBufferDynamicWithLiveCheck,
	BindTextureWithLiveCheck,
	BindSamplerWithLiveCheck,
	UseResource,
	UseBufferWithLiveCheck,
	UseTextureWithLiveCheck,
};

struct MVKDescriptorBindOperation {
	MVKDescriptorBindOperationCode opcode;
	uint8_t set : 4;
	uint8_t _offset : 4; /**< Offset into the first descriptor */
	uint8_t target;      /**< For BindX, the target bind index.  For UseX, whether the resource can be written or not */
	uint8_t target2;     /**< For BindBufferDynamic, the index of the dynamic offset */
	uint32_t bindingIdx; /**< The index of the MVKDescriptorBinding in the layout */
	MVKDescriptorBindOperation() = default;
	constexpr MVKDescriptorBindOperation(MVKDescriptorBindOperationCode opcode_, uint32_t set_, uint32_t target_, uint32_t bindingIdx_, size_t offset_ = 0, uint32_t target2_ = 0)
		: opcode(opcode_), set(set_), _offset(offset_ / sizeof(id)), target(target_), target2(target2_), bindingIdx(bindingIdx_)
	{
		assert(offset_ % sizeof(id) == 0);
		assert((offset_ / sizeof(id)) <= 15);
		assert(set_    <= 15);
		assert(target_ <= UINT8_MAX);
		assert(target2_ <= UINT8_MAX);
	}
	uint32_t offset() const { return _offset * sizeof(id); }
};

struct MVKPipelineBindScript {
	MVKSmallVector<MVKDescriptorBindOperation> ops;
};

#pragma mark - MVKPipelineLayout

/** Cold sampler-record & RT dynamic-offset layout metadata across descriptor sets of an MVKPipelineLayout. */
struct MVKPipelineLayoutSamplerInfo {
	uint32_t setDynamicRecordOffsets[kMVKMaxDescriptorSetCount] = {};
	uint32_t rtDynamicOffsetBases[kMVKMaxDescriptorSetCount + 1] = {};
	uint32_t totalMaxDynamicRecords = 0;
	uint64_t layoutSamplerID = 0;
	bool hasNonZeroImmutableSamplerRecord = false;
	VkShaderStageFlags nonZeroImmutableStageFlags = 0;
};

class MVKPipelineLayout : public MVKVulkanAPIDeviceObject, public MVKInlineConstructible {
public:
	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PIPELINE_LAYOUT; }
	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_LAYOUT_EXT; }

	/** Returns the descriptor set layout. */
	MVKDescriptorSetLayout* getDescriptorSetLayout(size_t descSetIndex) const { return _descriptorSetLayouts[descSetIndex]; }
	/**
	 * Returns the effective descriptor set layout consumed by shader conversion, bind scripts, and
	 * sampler-record lowering: substitutes `argBufTwin()` when `forRayTracing` is true or when the
	 * push descriptor set overflows discrete binding tables (`pushUsesArgumentBuffer()`), without
	 * touching `argBufTwin()` on fitting non-RT push sets.
	 */
	MVKDescriptorSetLayout* getEffectiveDescriptorSetLayout(size_t descSetIndex, bool forRayTracing = false) const {
		MVKDescriptorSetLayout* dsl = _descriptorSetLayouts[descSetIndex];
		if (dsl && (forRayTracing || dsl->pushUsesArgumentBuffer())) {
			if (MVKDescriptorSetLayout* twin = dsl->argBufTwin()) { return twin; }
		}
		return dsl;
	}
	/** Returns the starting offsets for the given descriptor set. */
	const MVKShaderResourceBinding& getResourceBindingOffsets(uint32_t descSetIndex) const { return _resourceIndexOffsets[descSetIndex]; }
	/** Returns the number of resurces for all descriptor sets combined. */
	const MVKShaderResourceBinding& getResourceCounts() const { return _mtlResourceCounts; }
	/** Returns the number of descriptor sets. */
	size_t getDescriptorSetCount() const { return _descriptorSetLayouts.size(); }
	/** Returns the list of descriptor set layouts. */
	MVKArrayRef<MVKDescriptorSetLayout*const> getDescriptorSetLayouts() const { return _descriptorSetLayouts; }
	/** Returns the size of the push constants. */
	uint32_t getPushConstantsLength() const { return _pushConstantsLength; }
	/** Returns the buffer binding index for the given push constants. */
	uint32_t getPushConstantResourceIndex(MVKShaderStage stage) const { return _pushConstantResourceIndices[stage]; }
	/** Check whether the given stage uses push constants. */
	bool stageUsesPushConstants(MVKShaderStage stage) const;
	/**
	 * Populates the specified shader conversion config for the stages in `activeStages`.
	 *
	 * Substitutes `MVKDescriptorSetLayout::argBufTwin()` when `forRayTracing` is true (RT
	 * `[[visible]]` functions have a frozen signature and reach resources only through
	 * `spvCtx.descriptorSets[]`) or when a discrete push set overflows Metal's binding tables
	 * (`pushUsesArgumentBuffer()`). Fitting non-RT push sets keep the discrete layout without
	 * instantiating a twin.
	 */
	void populateShaderConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                                    bool forRayTracing = false,
	                                    VkShaderStageFlags activeStages = VK_SHADER_STAGE_ALL) const;
	/** Populates sampler-record descriptors for a lowered conversion of `stage`. */
	void populateSamplerRecordDescriptors(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                                      MVKShaderStage stage,
	                                      uint8_t activeLoweringMask,
	                                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet = nullptr,
	                                      const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet = nullptr) const;
	/** Populates sampler-record descriptors for a lowered conversion of ray tracing `execModel`. */
	void populateRTSamplerRecordDescriptors(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                                        spv::ExecutionModel execModel,
	                                        uint8_t activeLoweringMask,
	                                        const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet = nullptr,
	                                        const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet = nullptr) const;
	/** Populates dynamic-offset buffer descriptors for ray tracing `execModel`. */
	void populateRTDynamicBufferDescriptors(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                                        spv::ExecutionModel execModel) const;
	/** Returns the starting index within the RT dynamic-offset buffer for `descSetIndex`. */
	uint32_t getRTDynamicOffsetBase(uint32_t descSetIndex) const { return _samplerInfo ? _samplerInfo->rtDynamicOffsetBases[descSetIndex] : 0; }
	/** Returns the count of RT-visible dynamic-offset slots contributed by `descSetIndex`. */
	uint32_t getRTDynamicOffsetCount(uint32_t descSetIndex) const { return _samplerInfo ? (_samplerInfo->rtDynamicOffsetBases[descSetIndex + 1] - _samplerInfo->rtDynamicOffsetBases[descSetIndex]) : 0; }
	/** Returns the total number of RT-visible dynamic-offset slots across all sets in this pipeline layout. */
	uint32_t getRTDynamicOffsetTotalCount() const { return _samplerInfo ? _samplerInfo->rtDynamicOffsetBases[std::min<size_t>(_descriptorSetLayouts.size(), kMVKMaxDescriptorSetCount)] : 0; }
	/** Reflects static SPIR-V reachability for one stage and partitions sampler lowering needs across immutable and mutable bindings. */
	struct MVKStageSamplerLoweringMasks computeStageSamplerLoweringMasks(MVKShaderModule* module,
																		 const char* entryPointName,
																		 spv::ExecutionModel execModel,
																		 bool texture1DAs2D,
																		 bool emulateCubeArray,
																		 uint8_t deviceLoweringMask) const;
	/** Adds all used bindings to the given bind script. */
	void populateBindOperations(MVKPipelineBindScript& script,
	                            const mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                            spv::ExecutionModel execModel,
	                            bool forceDirectBind = false);
	/** Returns whether any statically used descriptor binding for execModel is writable (or mutable/invalid fail-closed). */
	bool stageUsesWritableDescriptor(const mvk::SPIRVToMSLConversionConfiguration& shaderConfig, spv::ExecutionModel execModel) const;
	/** Does this pipeline layout have a push descriptor? */
	bool hasPushDescriptor() const { return _pushDescriptor >= 0; }
	/** If this pipeline layout has a push descriptor, returns the set ID of that descriptor. */
	size_t pushDescriptor() const { assert(hasPushDescriptor()); return _pushDescriptor; }
	/** Does this pipeline layout have an overflowing non-RT push descriptor backed by its Metal 3 argbuf twin? */
	bool pushUsesArgumentBuffer() const { return (_layoutFlags & FlagPushUsesArgumentBuffer) != 0; }
	/** Returns whether any descriptor set layout in this pipeline layout uses VK_EXT_descriptor_buffer. */
	bool hasDescriptorBuffer() const { return (_layoutFlags & FlagHasDescriptorBuffer) != 0; }
	/** Returns whether any descriptor set layout in this pipeline layout uses embedded immutable samplers. */
	bool hasEmbeddedImmutableSamplers() const { return (_layoutFlags & FlagHasEmbeddedImmutableSamplers) != 0; }
	/** Returns whether any descriptor set layout in this pipeline layout uses Metal 2 ArgEncoder mode. */
	bool hasArgEncoder() const { return (_layoutFlags & FlagHasArgEncoder) != 0; }
	/** Returns whether any descriptor set layout in this pipeline layout tracks sampler emulation records. */
	bool hasSamplerRecordBindings() const { return (_layoutFlags & FlagHasSamplerRecordBindings) != 0; }
	/** Returns cold sampler-record layout offsets across sets, or nullptr if none. */
	const MVKPipelineLayoutSamplerInfo* samplerInfo() const { return hasSamplerRecordBindings() ? _samplerInfo.get() : nullptr; }

	/** Constructs an instance for the specified device. */
	static MVKPipelineLayout* Create(MVKDevice* device, const VkPipelineLayoutCreateInfo* pCreateInfo);
	~MVKPipelineLayout();

private:
	/** Rejects a Metal binding range that would exceed limit. Widened to uint64_t deliberately —
	 *  see MVKPipeline.mm: with uint32_t parameters the range check is a modular sum. */
	bool boundsCheckBindOp(uint64_t bind, uint64_t count, uint32_t limit, const char *type);
	MVKInlineArray<MVKDescriptorSetLayout*> _descriptorSetLayouts;
	MVKInlineArray<MVKShaderResourceBinding> _resourceIndexOffsets;
	uint32_t _pushConstantsLength = 0;
	VkShaderStageFlags _pushConstantStages = 0;
	MVKShaderResourceBinding _mtlResourceCounts;
	uint8_t _pushConstantResourceIndices[kMVKShaderStageCount];
	enum LayoutFlag : uint8_t {
		FlagHasSamplerRecordBindings     = 1u << 0,
		FlagPushUsesArgumentBuffer       = 1u << 1,
		FlagHasDescriptorBuffer          = 1u << 2,
		FlagHasArgEncoder                = 1u << 3,
		FlagHasEmbeddedImmutableSamplers = 1u << 4,
	};
	int8_t _pushDescriptor = -1;
	uint8_t _layoutFlags = 0;
	std::unique_ptr<MVKPipelineLayoutSamplerInfo> _samplerInfo;
	void propagateDebugName() override {}
	friend class MVKInlineObjectConstructor<MVKPipelineLayout>;
	MVKPipelineLayout(MVKDevice* device);
};
static_assert(sizeof(MVKPipelineLayout) == 192, "MVKPipelineLayout is pinned to 192 bytes (3 x 64B cache lines).");

#pragma mark -
#pragma mark MVKPipeline

static const uint32_t kMVKTessCtlNumReservedBuffers = 1;
static const uint32_t kMVKTessCtlInputBufferBinding = 0;

static const uint32_t kMVKTessEvalNumReservedBuffers = 3;
static const uint32_t kMVKTessEvalInputBufferBinding = 0;
static const uint32_t kMVKTessEvalPatchInputBufferBinding = 1;
static const uint32_t kMVKTessEvalLevelBufferBinding = 2;

// Emulated geometry shader: Metal buffer indices reserved in the mesh stage of an emulated geometry
// pipeline for the GS->mesh transform's synthetic buffers (input-record SSBO + primCount UBO).
// Fed to the converter via gsMeshInputBufferIndex / gsMeshPrimCountBufferIndex (Phase B).
// Transform feedback transform feedback adds the transform-feedback capture interface: the ulong[8] capture
// params + the 4 capture buffers; multi-stream adds the dynamic-emit per-thread count SSBO. Reserved
// UNCONDITIONALLY (the reservation feeds implicit-buffer assignment before the shader compile
// reports whether the GS captures); the 6 extra slots only bind when it does.
static const uint32_t kMVKGeometryNumReservedBuffers = 8;
static const uint32_t kMVKGeometryNonXfbNumReservedBuffers = 2;
static const uint32_t kMVKGeometryMeshInputBufferBinding = 0;
static const uint32_t kMVKGeometryMeshPrimCountBufferBinding = 1;
static const uint32_t kMVKGeometryMeshXfbParamsBufferBinding = 2;
static const uint32_t kMVKGeometryMeshXfbBufferBindingBase = 3;   // ..Base+3 = xfb buffers 0..3
static const uint32_t kMVKGeometryMeshXfbCountsBufferBinding = 7; // multi-stream dynamic-emit counts

// Mesh shader slab dispatch: Metal drops a directly-dispatched mesh grid whose TOTAL threadgroup count
// reaches maxTotalThreadgroupsPerMeshGrid (2^20 on Apple silicon) — and the limit is EXCLUSIVE:
// a grid of exactly 2^20 already drops on tested hardware, so the largest usable per-spawn
// total is 2^20 - 1. Shared between MVKPipeline (slab companion descriptor) and MVKCmdDraw.
static constexpr uint64_t kMVKMeshSlabSpawnBudget = 1048575;

/** Represents an abstract Vulkan pipeline. */
class MVKPipeline : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PIPELINE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_EXT; }

	/** Returns whether all internal Metal pipeline states are valid. */
	bool hasValidMTLPipelineStates() { return _hasValidMTLPipelineStates; }

	/** Returns the number of descriptor sets in this pipeline layout. */
	uint32_t getDescriptorSetCount() const { return _descriptorSetCount; }

	/** Returns the pipeline cache used by this pipeline. */
	MVKPipelineCache* getPipelineCache() { return _pipelineCache; }

	/** Returns the pipeline layout used by this pipeline. */
	MVKPipelineLayout* getLayout() const { return _layout; }

	/** Returns the Vulkan pipeline create flags (including VkPipelineCreateFlags2). */
	VkPipelineCreateFlags2 getFlags() const { return _flags; }

	/** Records that at least one stage of this pipeline loaded an MSL substitute from MVK_CONFIG_SHADER_SUBST_DIR. */
	void markShaderSubstituteUsed() { _hasShaderSubstitute.store(true, std::memory_order_release); }

	/** Returns whether any stage of this pipeline loaded an MSL substitute from MVK_CONFIG_SHADER_SUBST_DIR. */
	bool hasShaderSubstitute() const { return _hasShaderSubstitute.load(std::memory_order_acquire); }

	/** Returns whether the pipeline creation fail if a pipeline compile is required. */
	bool shouldFailOnPipelineCompileRequired() {
		return (getEnabledPipelineCreationCacheControlFeatures().pipelineCreationCacheControl &&
				mvkIsAnyFlagEnabled(_flags, VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT));
	}

	/** Returns the pipeline create flags from a pipeline create info. */
	template <typename PipelineInfoType>
	static VkPipelineCreateFlags2 getPipelineCreateFlags(const PipelineInfoType* pCreateInfo) {
		auto flags = pCreateInfo->flags;
		for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO:
					flags |= ((VkPipelineCreateFlags2CreateInfo*)next)->flags;
					break;
				default:
					break;
			}
		}
		return flags;
	}

	/** Constructs an instance for the device. layout, and parent (which may be NULL). */
	MVKPipeline(MVKDevice* device, MVKPipelineCache* pipelineCache, MVKPipelineLayout* layout,
				VkPipelineCreateFlags2 flags, MVKPipeline* parent);

	~MVKPipeline();

protected:
	void propagateDebugName() override {}
	void configureAppleSiliconMSLOptions(SPIRV_CROSS_NAMESPACE::CompilerMSL::Options& mslOpts, bool isRayTracing) const;

	MVKPipelineLayout* _layout;
	MVKPipelineCache* _pipelineCache;
	MVKShaderImplicitRezBinding _descriptorBufferCounts;
	VkPipelineCreateFlags2 _flags;
	uint32_t _descriptorSetCount;
	bool _stageUsesPushConstants[kMVKShaderStageCount];
	bool _hasValidMTLPipelineStates = true;
	std::atomic<bool> _hasShaderSubstitute{false};

};


#pragma mark -
#pragma mark MVKGraphicsPipeline

/** Describes a buffer binding to accommodate vertex attributes with offsets greater than the stride. */
struct MVKTranslatedVertexBinding {
	uint16_t binding;
	uint16_t translationBinding;
	uint32_t translationOffset;
	uint32_t mappedAttributeCount;
};

/** Describes a vertex buffer binding whose divisor is zero (including translated bindings and max attribute extent). */
struct MVKZeroDivisorVertexBinding {
	uint32_t binding = 0;           // Effective Metal-mapped Vulkan binding (may be a translated binding)
	uint32_t stride = 0;            // Static binding stride from Metal layout (0 under dynamic stride)
	uint32_t srcBinding = 0;        // Original Vulkan binding in _vkGraphics._vertexBuffers
	uint32_t translationOffset = 0; // Byte offset added for translated bindings (0 when untranslated)
	uint32_t maxAttrEnd = 0;        // Max (vaOffset + attrSize) on `binding` (for vertexAttributeAccessBeyondStride)
};

/**
 * everything the VERTEX-INPUT robustness bound needs about one attribute,
 * captured from the VULKAN vertex-input state rather than from the Metal descriptor it becomes.
 *
 * The bound Vulkan requires is `attrOffset + elem*stride + attrSize <= bindingRange`
 * (`VUID-vkCmdDraw-None-02721`), all four quantities Vulkan's own, so the attribute-offset
 * translation MoltenVK performs for an offset that exceeds the stride (getTranslatedVertexBinding)
 * is deliberately NOT folded in: the translated binding addresses the same bytes, and the bound
 * stated in the original binding's terms is the one the spec defines.
 *
 * `divisor` is the Vulkan divisor (1 for a per-vertex attribute, which is distinguished by
 * `perInstance`); the encoder multiplies it by the Metal pass's view count, mirroring
 * adjustVertexInputForMultiview.  `formatHasFourComponents` decides the fourth component of the
 * out-of-range value: Vulkan expands a format with fewer components with (0,0,0,1), and that is
 * what Metal's own out-of-bounds fetch delivers (tests test).
 */
struct MVKVertexRobustnessAttr {
	uint32_t location;
	uint32_t binding;                 // the VULKAN binding, not the Metal buffer index
	uint32_t attrOffset;              // VkVertexInputAttributeDescription::offset, untranslated
	uint32_t attrSize;                // bytes the format occupies
	uint32_t divisor;                 // 1 for per-vertex; the VK_EXT_vertex_attribute_divisor value otherwise
	uint32_t staticStride;            // pVertexBindingDescriptions' stride; ignored under dynamic stride
	bool perInstance;
	bool formatHasFourComponents;
};

typedef MVKSmallVector<MVKGraphicsStage, 4> MVKPiplineStages;


struct MVKGSDirectBufferSizeOp {
	uint8_t set = 0;
	uint8_t mslBuffer = 0;
	uint16_t descIdx = 0;
};

struct MVKPipelineStageResourceInfo {
	MVKPipelineBindScript bindScript;
	MVKImplicitBufferBindings implicitBuffers;
	bool usesPhysicalStorageBufferAddresses = false;
	bool usesStageDirectBind = false;
	uint8_t directBindBufferSizeCount = 0;
	bool usesWritableResources = false;
	MVKStageResourceBits resources;
	MVKSmallVector<MVKGSDirectBufferSizeOp, 0> directBufferSizeOps;
};

/**
 * Cold lazy argbuf-fallback slot for a direct-bound GS->Mesh pipeline.
 * Activated only when a bound GS-direct-bind descriptor set was tainted by a cross-stage
 * vkCopyDescriptorSets(!GS -> GS) where srcSet lacked a host CPU shadow.
 * All Metal compilation runs strictly outside `lock`.
 */
struct MVKGSArgBufFallbackSlot {
	std::mutex lock;
	std::condition_variable waitCV;
	std::atomic<uint8_t> compileState{0}; // 0 = uncompiled, 1 = compiling, 2 = ready, 3 = failed
	std::atomic<id<MTLRenderPipelineState>> publishedPSO{nil};
	id<MTLRenderPipelineState> pso MVK_GUARDED_BY(lock) = nil;				// retained
	MVKPipelineStageResourceInfo stageResources = {};						// write-once before compileState==2 release
	MTLMeshRenderPipelineDescriptor* templateDesc MVK_GUARDED_BY(lock) = nil; // retained
	std::shared_ptr<const std::vector<uint32_t>> spvSnapshot MVK_GUARDED_BY(lock);
	mvk::SPIRVToMSLConversionConfiguration fallbackConfig MVK_GUARDED_BY(lock);
	MVKSmallVector<VkSpecializationMapEntry> specEntries MVK_GUARDED_BY(lock);
	MVKSmallVector<char> specData MVK_GUARDED_BY(lock);
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache MVK_GUARDED_BY(lock);
	MVKOnePerEnumEntry<uint8_t, MVKImplicitBuffer> baseImplicitIds MVK_GUARDED_BY(lock) = {};

	void detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) MVK_EXCLUDES(lock);
};

struct MVKGraphicsCompileContext;

/** Dynamic sampler-lowering requirements computed from bound descriptor sets at encode time. */
struct MVKDynamicSamplerLoweringReq {
	uint8_t needsMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> activeLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> activeReductionMask = {};
};

/** Identifies which compiled variant slot of a pipeline is active. */
enum class MVKSamplerLoweringSlot : uint8_t {
	Primary = 0,
	TwinC13 = 1,
	TwinC13Wide = 2,
	TwinRed = 3,
	TwinRedWide = 4,
};

/** Returns 0/1/2/3 index into a 4-element twin array (`slots[4]`), or `~0u` for `Primary`. */
static inline uint32_t mvkSamplerTwinSlotIndex(MVKSamplerLoweringSlot slot) {
	switch (slot) {
		case MVKSamplerLoweringSlot::TwinC13:     return 0u;
		case MVKSamplerLoweringSlot::TwinC13Wide: return 1u;
		case MVKSamplerLoweringSlot::TwinRed:     return 2u;
		case MVKSamplerLoweringSlot::TwinRedWide: return 3u;
		default:                                  return ~0u;
	}
}

/** Per-stage static sampler lowering usage partitioned across immutable and mutable bindings. */
struct MVKStageSamplerLoweringMasks {
	uint8_t immutableMask = 0; /**< MVKSamplerLoweringBits needed by statically used immutable samplers/arrays. */
	uint8_t mutableMask = 0;   /**< Union of MVKSamplerLoweringBits needed by statically used mutable samplers. */
	uint64_t mutableLodBiasMask[kMVKMaxDescriptorSetCount] = {};
	uint64_t mutableReductionMask[kMVKMaxDescriptorSetCount] = {};
};

/**
 * Per-slot (Primary or TwinSlot) mesh-only companion pipeline state and synchronization.
 * All mutable fields are guarded by `lock`, which is strictly a leaf pointer/state lock
 * (never held across Metal compilation, I/O, or callbacks).
 */
struct MVKMeshSlabCompanionSlot {
	std::mutex lock;
	MTLMeshRenderPipelineDescriptor* companionDesc MVK_GUARDED_BY(lock) = nil;	// retained
	id<MTLLibrary> mslLibrary MVK_GUARDED_BY(lock) = nil;						// retained
	id<MTLFunction> slabMTLFunction MVK_GUARDED_BY(lock) = nil;					// retained
	id<MTLRenderPipelineState> slabPSO MVK_GUARDED_BY(lock) = nil;				// retained
	id<MTLRenderPipelineState> icbPSO MVK_GUARDED_BY(lock) = nil;				// retained
	std::string fnName MVK_GUARDED_BY(lock);
	MVKSmallVector<VkSpecializationMapEntry> specEntries MVK_GUARDED_BY(lock);
	MVKSmallVector<char> specData MVK_GUARDED_BY(lock);
	std::vector<mvk::SPIRVToMSLSamplerRecordFC> samplerRecordFCs MVK_GUARDED_BY(lock);
	bool companionTried MVK_GUARDED_BY(lock) = false;
#if MVK_ENABLE_TEST_KNOBS
	// Entries into getMeshSlabCompanionPSO(), for the MVK_MESH_TEST_OBS_SLAB observation instrument only.
	uint32_t companionCalls MVK_GUARDED_BY(lock) = 0;
#endif
	// Immutable after pipeline creation / twin publish (before compileState=2 release).
	bool emitsDispatch = false;
	bool needsSpecConst = false;
	uint32_t specConstID = 0;
	// State: 0 = untried, 1 = ICB-eligible (companion ready or !hasSlabGate), 2 = required-but-failed (fallback).
	std::atomic<uint8_t> icbState{0};
	// Write-once lock-free hot-path mirrors published under `lock` strictly before the release
	// store to `slabReady` / `icbState`, and reset under `lock` in detachMetalObjects().
	std::atomic<id<MTLRenderPipelineState>> publishedSlabPSO{nil};
	std::atomic<bool> slabReady{false};
	std::atomic<id<MTLRenderPipelineState>> publishedICBPSO{nil};

	void detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) MVK_EXCLUDES(lock);
};

/**
 * : Lock-dropped, binary-archived slot bank for the 3 feeder compute
 * variants ({0 = None, 1 = UInt16, 2 = UInt32}). Hot path is a lock-free acquire load on
 * `_state[mode]`; lazy `UInt16` compiles single-flight strictly outside `_waitLock`,
 * `liveCache->lock`, and `_shaderCacheLock` via a disposable MVKSamplerReductionCompileSink.
 */
struct MVKLazyFeederSlotBank {
	static constexpr uint8_t kUncompiled = 0u;
	static constexpr uint8_t kCompiling  = 1u;
	static constexpr uint8_t kReady      = 2u;
	static constexpr uint8_t kFailed     = 3u;

	std::atomic<uint8_t> _state[3] = { { kUncompiled }, { kUncompiled }, { kUncompiled } };
	std::atomic<id<MTLComputePipelineState>> _publishedPSOs[3] = { { nil }, { nil }, { nil } };

	std::mutex _waitLock;
	std::condition_variable _waitCV;

	MTLComputePipelineDescriptor* _lazyDesc16 MVK_GUARDED_BY(_waitLock) = nil;	// retained (only when lazy UInt16 armed)
	id<MTLComputePipelineState> _psos[3] MVK_GUARDED_BY(_waitLock) = { nil, nil, nil };
	std::shared_ptr<MVKLivePipelineCacheHandle> _livePipelineCache MVK_GUARDED_BY(_waitLock);
	bool _hasShaderSubstitute MVK_GUARDED_BY(_waitLock) = false;

	/** Stores an eagerly compiled PSO (during construction / twin hydration before publish). */
	void storeEager(uint32_t mode, id<MTLComputePipelineState> pso) MVK_EXCLUDES(_waitLock);

	/** Arms lazy UInt16 compilation (takes +1 retained ownership of desc16Copy). */
	void armLazyIndex16(MTLComputePipelineDescriptor* desc16Copy,
						std::shared_ptr<MVKLivePipelineCacheHandle> liveCache,
						bool hasShaderSubstitute) MVK_EXCLUDES(_waitLock);

	/** Lock-free hot path; compiles UInt16 single-flight strictly outside all locks on first miss. */
	id<MTLComputePipelineState> getOrCompile(uint32_t mode, MVKDevice* device) MVK_EXCLUDES(_waitLock);

	/** Side-effect-free peek for pre-pass / teardown checks (never triggers compilation). */
	id<MTLComputePipelineState> peekReady(uint32_t mode) const {
		if (mode >= 3u) { return nil; }
		return (_state[mode].load(std::memory_order_acquire) == kReady)
			? _publishedPSOs[mode].load(std::memory_order_relaxed)
			: nil;
	}

	/** Moves all retained Metal objects out under `_waitLock` for post-unlock release under the MTLDevice lock. */
	void detachMetalObjects(MVKSmallVector<id, 32>& outMetalObjs) MVK_EXCLUDES(_waitLock);
};

/**
 * Hybrid function_constant specialization for scalar dynamic sampler records.
 * Lossless canonicalization collapses unused record fields so distinct samplers sharing
 * identical active behavior (e.g., mode==0 without bias -> {0,0}) share one specialized PSO.
 */
static constexpr uint32_t kMVKMaxSamplerRecordSpecFCs      = 16; // up to 8/stage (VS+FS) or 8 (CS)
static constexpr uint32_t kMVKMaxSamplerRecordSpecVariants = 4;

static inline MVKSamplerRecord mvkCanonicalizeSamplerRecordForFC(MVKSamplerRecord rec, uint32_t usageFlags) {
	const bool usedRed      = (usageFlags & mvk::kSPIRVToMSLSamplerRecordFCUsedForReduction) != 0u;
	const bool usedBias     = (usageFlags & mvk::kSPIRVToMSLSamplerRecordFCUsedForLodBias)   != 0u;
	const bool usedQueryLod = (usageFlags & mvk::kSPIRVToMSLSamplerRecordFCUsedForQueryLod)  != 0u;
	if (usedRed && (rec.y & 0x3u) != 0u) {
		return rec;
	}
	const uint32_t biasWord = rec.y & 0xFFFF0000u;
	if (usedQueryLod && biasWord != 0u) {
		return { rec.x, biasWord | (rec.y & 16u) };
	}
	if (usedBias) {
		return { 0u, biasWord };
	}
	return { 0u, 0u };
}

struct MVKSamplerRecordSpecKey {
	uint8_t count = 0;
	MVKSamplerRecord records[kMVKMaxSamplerRecordSpecFCs] = {};

	bool operator==(const MVKSamplerRecordSpecKey& other) const {
		if (count != other.count) { return false; }
		for (uint8_t i = 0; i < count; ++i) {
			if (records[i].x != other.records[i].x || records[i].y != other.records[i].y) {
				return false;
			}
		}
		return true;
	}
};

class MVKSamplerRecordSpecCache;
struct MVKDescriptorSetSamplerRecords;

/** Per-Metal-encoder fast revision memo for MVKSamplerRecordSpecCache (<= 2-3 ns steady state). */
struct MVKSamplerRecordSpecMemo {
	const MVKSamplerRecordSpecCache* specCache = nullptr;
	id fallbackPSO = nil;
	id resolvedPSO = nil;
	const std::atomic<uint32_t>* publishedEpochPtr = nullptr;
	uint32_t publishedEpoch = 0;
	uint8_t watchedSetMask = 0;
	bool allowFastHit = false;
	bool skipSetCheckOnFastHit = false;
	const MVKDescriptorSet* sets[kMVKMaxDescriptorSetCount] = {};
	const MVKDescriptorSetSamplerRecords* srPtrs[kMVKMaxDescriptorSetCount] = {};
	uint64_t revisions[kMVKMaxDescriptorSetCount] = {};

	void reset() {
		specCache = nullptr;
		fallbackPSO = nil;
		resolvedPSO = nil;
		publishedEpochPtr = nullptr;
		publishedEpoch = 0;
		watchedSetMask = 0;
		allowFastHit = false;
		skipSetCheckOnFastHit = false;
		for (uint32_t i = 0; i < kMVKMaxDescriptorSetCount; ++i) {
			sets[i] = nullptr;
			srPtrs[i] = nullptr;
			revisions[i] = 0;
		}
	}
};

/**
 * Self-contained, zero-hitch async specialization cache for scalar dynamic sampler-record
 * function constants . All claims (Variants 0..3) compile asynchronously on
 * mvkGetSamplerSpecAsyncQueue(), probing any live VkPipelineCache MTLBinaryArchive off-thread
 * via FailOnBinaryArchiveMiss and publishing lock-free via atomic state/epoch.
 */
class MVKSamplerRecordSpecCache {
public:
	struct StageInit {
		id<MTLLibrary> mtlLibrary = nil;                 /**< Unretained input; retained by create(). */
		MTLFunctionConstantValues* baseFCValues = nil;   /**< Unretained input; copied by create(). */
		std::string functionName;
		MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC> samplerRecordFCs;
	};

	static std::unique_ptr<MVKSamplerRecordSpecCache> createCompute(
		MVKDevice* device,
		const MVKPipelineLayout* layout,
		MTLComputePipelineDescriptor* templateDesc,
		const StageInit& computeStage,
		std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
		bool hasShaderSubstitute,
		uint64_t hashKey);

	static std::unique_ptr<MVKSamplerRecordSpecCache> createGraphics(
		MVKDevice* device,
		const MVKPipelineLayout* layout,
		MTLRenderPipelineDescriptor* templateDesc,
		bool requiredPlainPSOSupportsICB,
		const StageInit& vertexStage,
		const StageInit& fragmentStage,
		std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
		bool hasShaderSubstitute,
		uint64_t hashKey);

	~MVKSamplerRecordSpecCache();

	void cancel();

	uint8_t watchedSetMask() const;
	uint32_t publishedEpoch() const;

	id<MTLComputePipelineState> resolveComputeMemoized(
		MVKSamplerRecordSpecMemo& memo,
		id<MTLComputePipelineState> fallbackPSO,
		const MVKCommandEncoder& mvkEncoder,
		MVKArrayRef<MVKDescriptorSet* const> vkDescSets);

	id<MTLRenderPipelineState> resolveRenderMemoized(
		MVKSamplerRecordSpecMemo& memo,
		id<MTLRenderPipelineState> fallbackPSO,
		const MVKCommandEncoder& mvkEncoder,
		MVKArrayRef<MVKDescriptorSet* const> vkDescSets);

private:
	struct StageTemplate {
		id<MTLLibrary> mtlLibrary = nil;                 // +1 retained
		MTLFunctionConstantValues* baseFCValues = nil;   // +1 retained
		std::string functionName;
		bool hasEntries = false;
	};
	struct Entry {
		uint8_t stageIdx = 0;                            // 0 = Compute or Vertex, 1 = Fragment
		uint8_t descriptorSet = 0;
		bool isUpdateAfterBind = false;
		uint32_t recordOffsetInSet = 0;
		uint32_t constantIdX = 0;
		uint32_t constantIdY = 0;
		uint32_t usageFlags = 0;
	};
	struct VariantSlot {
		static constexpr uint8_t kEmpty     = 0u;
		static constexpr uint8_t kCompiling = 1u;
		static constexpr uint8_t kReady     = 2u;
		static constexpr uint8_t kFailed    = 3u;

		MVKSamplerRecordSpecKey key = {};
		id pso = nil;                                    // +1 retained when kReady
		std::atomic<uint8_t> state{kEmpty};
	};
	struct State {
		MVKDevice* device = nullptr;
		id<MTLDevice> mtlDevice = nil;                   // +1 retained
		std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache;
		uint64_t hashKey = 0;
		bool isGraphics = false;
		bool requiredPlainPSOSupportsICB = false;
		bool hasShaderSubstitute = false;
		bool hasAnyUpdateAfterBind = false;
		uint8_t watchedSetMask = 0;
		id templateDesc = nil;                           // +1 retained deep [desc copy]
		StageTemplate stages[2];
		MVKSmallVector<Entry, kMVKMaxSamplerRecordSpecFCs> entries;

		std::mutex lock;                                 // Strict leaf lock
		VariantSlot variants[kMVKMaxSamplerRecordSpecVariants];
		uint32_t claimedCount MVK_GUARDED_BY(lock) = 0;
		std::atomic<int32_t> fastVariantIdx{-1};
		std::atomic<uint32_t> publishedEpoch{0};
		std::atomic<bool> cancelled{false};

		~State();
	};

	explicit MVKSamplerRecordSpecCache(std::shared_ptr<State> state) : _state(std::move(state)) {}

	static std::unique_ptr<MVKSamplerRecordSpecCache> createImpl(
		MVKDevice* device,
		const MVKPipelineLayout* layout,
		bool isGraphics,
		id templateDesc,
		bool requiredPlainPSOSupportsICB,
		const StageInit& stage0,
		const StageInit& stage1,
		std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache,
		bool hasShaderSubstitute,
		uint64_t hashKey);

	id resolveMemoized(MVKSamplerRecordSpecMemo& memo,
					   id fallbackPSO,
					   const MVKCommandEncoder& mvkEncoder,
					   MVKArrayRef<MVKDescriptorSet* const> vkDescSets);
	static bool extractKey(const State& st,
						   MVKArrayRef<MVKDescriptorSet* const> vkDescSets,
						   MVKSamplerRecordSpecKey& outKey,
						   const MVKDescriptorSetSamplerRecords* (&outSrPtrs)[kMVKMaxDescriptorSetCount],
						   uint64_t (&outRevisions)[kMVKMaxDescriptorSetCount]);
	id resolveState(const MVKSamplerRecordSpecKey& key,
					id fallbackPSO);
	static id compileVariantAsync(const State& st,
								  uint32_t claimIdx,
								  MVKSamplerReductionCompileSink* sink,
								  MVKDeferredCompileDiagnostics& deferredDiag,
								  bool& outArchiveHit);

	std::shared_ptr<State> _state;
};

/** By-value snapshot of fused subpass / local-read framebuffer-fetch metadata (zero post-ctor MVKRenderPass* derefs). */
struct MVKGraphicsPipelineFBFetchSnapshot {
	mvk::MSLFramebufferFetchSlotMap fbFetchSlotMap;
	VkFormat unifiedColorFormats[kMVKMaxColorAttachmentCount] = {};
	VkFormat groupDepthFormat = VK_FORMAT_UNDEFINED;
	VkFormat groupStencilFormat = VK_FORMAT_UNDEFINED;
	uint8_t unifiedColorSlotCount = 0;
	bool useFramebufferFetch = false;
	bool subpassHasDepth = false;
	bool subpassHasStencil = false;
	bool requiresUnfusedSubpassSplit = false;
	bool usesLocalReadAttIdxOrder = false;
};

/** Cold state retained on an MVKGraphicsPipeline for lazy sampler-lowering twin compilation. */
struct MVKGraphicsPipelineSamplerLoweringState {
	enum StageSlot : uint8_t {
		kStageVertex = 0,
		kStageTessCtl,
		kStageTessEval,
		kStageGeometry,
		kStageFragment,
		kStageTask,
		kStageMesh,
		kStageCount
	};
	struct StageSnapshot {
		MVKShaderModule* retainedModule = nullptr;
		VkShaderStageFlagBits stageBit = (VkShaderStageFlagBits)0;
		VkPipelineShaderStageCreateFlags flags = 0;
		std::string entryPointName;
		bool hasSpecInfo = false;
		MVKSmallVector<VkSpecializationMapEntry> specEntries;
		MVKSmallVector<char> specData;
		bool hasRequiredSubgroupSize = false;
		uint32_t requiredSubgroupSize = 0;
	};
	struct TwinSlot {
		id<MTLRenderPipelineState> mtlPipelineState = nil;
		std::unordered_map<uint32_t, id<MTLRenderPipelineState>> multiviewMTLPipelineStates;
		MVKLazyFeederSlotBank feederBank;
		id<MTLComputePipelineState> tessControlStageState = nil;
		MVKPipelineStageResourceInfo stageResources[kMVKShaderStageFragment + 1] = {};
		bool hasValidPSOs = false;
		bool plainPSOSupportsICB = false;
		bool meshPSOSupportsICB = false;

		MVKMeshSlabCompanionSlot meshSlabSlot;
		std::unique_ptr<MVKGSArgBufFallbackSlot> gsArgBufFallback;
		std::unique_ptr<MVKSamplerRecordSpecCache> specCache;

		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledReductionMask = {};
		uint8_t loweringMask = 0;
		std::atomic<bool> needed{false};
		std::atomic<uint8_t> compileState{0}; // 0 = uncompiled, 1 = compiling, 2 = ready
		std::mutex waitLock;
		std::condition_variable waitCV;

		void releasePSOs(id<MTLDevice> mtlDev = nil);
		void detachPSOs(MVKSmallVector<id, 32>& outMetalObjs);
	};

	StageSnapshot stages[kStageCount];
	mvk::SPIRVTessReflectionData reflectData = {};

	uint32_t viewMask = 0;
	MVKSmallVector<VkFormat, kMVKDefaultAttachmentCount> colorAttachmentFormats;
	VkFormat depthAttachmentFormat = VK_FORMAT_UNDEFINED;
	VkFormat stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

	MVKGraphicsPipelineFBFetchSnapshot fbFetchSnapshot;

	bool hasInputAssemblyState = false;
	VkPrimitiveTopology iaTopology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
	VkBool32 iaPrimitiveRestartEnable = VK_FALSE;

	bool hasTessState = false;
	uint32_t patchControlPoints = 0;
	bool hasTessDomainOrigin = false;
	VkTessellationDomainOrigin tessDomainOrigin = VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT;

	bool hasVertexInputState = false;
	MVKSmallVector<VkVertexInputBindingDescription> vbDescs;
	MVKSmallVector<VkVertexInputAttributeDescription> vaDescs;
	bool hasVbDivisors = false;
	MVKSmallVector<VkVertexInputBindingDivisorDescription> vbDivisors;

	bool depthClipNegativeOneToOne = false;
	uint32_t gsRasterizationStream = 0;
	bool robustBufferAccess = false;

	bool hasMultisampleState = false;
	VkSampleCountFlagBits rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	bool hasSampleMask = false;
	VkSampleMask sampleMask0 = 0xffffffffu;
	VkBool32 alphaToCoverageEnable = VK_FALSE;
	VkBool32 alphaToOneEnable = VK_FALSE;
	VkBool32 sampleShadingEnable = VK_FALSE;
	float minSampleShading = 0.0f;

	bool hasColorBlendState = false;
	VkBool32 logicOpEnable = VK_FALSE;
	VkLogicOp logicOp = VK_LOGIC_OP_CLEAR;
	MVKSmallVector<VkPipelineColorBlendAttachmentState, kMVKDefaultAttachmentCount> blendAttachments;

	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableReductionMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> dslSamplerHashes = {};
	std::array<std::array<uint64_t, kMVKMaxDescriptorSetCount>, kMVKShaderStageFragment + 1> stageMutableLodBiasMask = {};
	std::array<std::array<uint64_t, kMVKMaxDescriptorSetCount>, kMVKShaderStageFragment + 1> stageMutableReductionMask = {};
	uint64_t pipelineLoweringKey = 0;
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache;
	uint8_t stageImmMask[kMVKShaderStageFragment + 1] = {};
	uint8_t stageMutMask[kMVKShaderStageFragment + 1] = {};

	std::mutex retainReleaseLock;
	id<MTLDevice> mtlDevice = nil;
	uint8_t initialStagesMask = 0;
	uint8_t pendingModuleSlotsMask = 0;
	TwinSlot slots[4]; // [0] = TwinC13, [1] = TwinC13Wide, [2] = TwinRed, [3] = TwinRedWide

	void releaseRetainedModules();
	~MVKGraphicsPipelineSamplerLoweringState();
};

/** Represents an Vulkan graphics pipeline. */
class MVKGraphicsPipeline : public MVKPipeline {

public:

	/** Returns the number and order of stages in this pipeline. Draws commands must encode this pipeline once per stage. */
	void getStages(MVKPiplineStages& stages);

	/** Called when the pipeline is bound to a command encoder. */
	void wasBound(MVKCommandEncoder* cmdEncoder);

	/** Returns whether this pipeline has tessellation shaders. */
	bool isTessellationPipeline() const { return _isTessellationPipeline; }

	/** Returns whether this pipeline emulates a geometry shader (VS-as-compute feeder + Metal mesh stage). */
	bool isGeometryPipeline() const { return _isGeometryPipeline; }

	/** Returns whether this is an app VK_EXT_mesh_shader pipeline (Mesh shader). */
	bool isMeshShaderPipeline() const { return _isMeshShaderPipeline; }

	/** Returns whether this pipeline drives the Metal mesh stage (emulated GS OR app mesh shader). */
	bool isAnyMeshRasterPipeline() const { return _isGeometryPipeline || _isMeshShaderPipeline; }

	/** Returns whether this pipeline fixes its rasterizer output primitive topology in SPIR-V. */
	bool hasFixedRasterOutputTopology() const { return _rasterOutputTopology != VK_PRIMITIVE_TOPOLOGY_MAX_ENUM; }

	/** Returns the fixed post-pre-rasterization output topology class, or MTLPrimitiveTopologyClassUnspecified if IA-driven. */
	MTLPrimitiveTopologyClass getOutputPrimitiveTopologyClass() const { return _outputPrimitiveTopologyClass; }

	/** Returns the effective Metal primitive type entering the rasterizer. */
	MTLPrimitiveType getEffectiveOutputPrimitiveType(const MVKVulkanGraphicsCommandEncoderState& vk) const;

	/** Returns the effective Metal primitive topology class entering the rasterizer. */
	MTLPrimitiveTopologyClass getEffectiveOutputTopologyClass(const MVKVulkanGraphicsCommandEncoderState& vk) const;

	/**
	 * TRUE iff this pipeline's indirect draws are plain Metal pass-throughs
	 * with NO per-draw convert chain, per-draw implicit-buffer updates, or CPU-side
	 * divisor-0 vertex buffer offsetting. This is the pipeline-shape half of the ICB
	 * fast-path gate (MVKCmdDraw.mm mvkCanUseICBForPlainCountDraw). IF YOU ADD A NEW EMULATED
	 * STAGE OR PER-DRAW ADJUSTMENT (a new *_isXxxPipeline flag, a new draw-time implicit
	 * buffer), it MUST be excluded here — otherwise indirect-count draws above the ICB floor
	 * silently skip your emulation.
	 */
	bool takesPlainIndirectDrawPath() {
		return !isGeometryPipeline() && !isTessellationPipeline() && !isXfbPipeline() &&
			   !isMeshShaderPipeline() && !needsDrawIdBuffer() && _zeroDivisorVertexBindings.empty();
	}

	/** For an app mesh pipeline: whether it has a task (Metal object) stage (VK_EXT_mesh_shader). */
	bool hasTaskStage() { return _hasTaskStage; }

	/** For an app mesh pipeline: the mesh module's LocalSize (the draw's threadsPerMeshThreadgroup). */
	MTLSize getMeshThreadsPerThreadgroup() { return MTLSizeMake(_meshThreadsPerThreadgroup[0], _meshThreadsPerThreadgroup[1], _meshThreadsPerThreadgroup[2]); }

	/** For an app mesh pipeline with a task stage: the task module's LocalSize (threadsPerObjectThreadgroup). */
	MTLSize getObjectThreadsPerThreadgroup() { return MTLSizeMake(_taskThreadsPerThreadgroup[0], _taskThreadsPerThreadgroup[1], _taskThreadsPerThreadgroup[2]); }

	/** whether the mesh PSO was built with supportIndirectCommandBuffers (the ICB fast-path gate). */
	bool meshPSOSupportsICB(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		if (const auto* ts = readyTwinSlot(slot)) { return ts->meshPSOSupportsICB; }
		return _meshPSOSupportsICB;
	}

	/**
	 * Mesh shader slab dispatch: the mesh-only slab-companion PSO — an object+mesh variant of this
	 * pipeline whose object stub slices an over-cap mesh grid into per-spawn slabs under
	 * Metal's maxTotalThreadgroupsPerMeshGrid (the direct >cap and ALL indirect mesh-only
	 * draws route through it). Compiled lazily on first use (never on the pipeline-creation
	 * path); returns nil when unavailable (no-task-stage precondition unmet, stub or
	 * specialization failed, or the companion compile failed) — callers then keep the plain
	 * dispatch and its documented over-cap-drop deviation.
	 */
	id<MTLRenderPipelineState> getMeshSlabCompanionPSO(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) MVK_EXCLUDES(_meshSlabSlot.lock);

	/**
	 * Mesh shader ICB companion PSO — an object+mesh variant using the buffer-free
	 * mvkMeshICBObjectStub (`inheritBuffers = YES`, `maxTotalThreadgroupsPerMeshGrid = 1`,
	 * `supportIndirectCommandBuffers = YES`) so mesh-only indirect draws >= 2^20 do not hit
	 * AGX's silent mesh-grid drop cliff. Compiled lazily and memoized on first use.
	 */
	id<MTLRenderPipelineState> getMeshICBCompanionPSO(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary,
													  bool* outRequiredButFailed = nullptr) MVK_EXCLUDES(_meshSlabSlot.lock);

	/**
	 * Pure side-effect-free predicate reporting whether `slot` is eligible to execute mesh draws
	 * through an ICB (never triggers companion PSO compilation on `Primary` or unhydrated twins).
	 */
	bool isMeshICBEligible(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const;

	/**
	 * Pure side-effect-free predicate reporting whether `slot`'s mesh stage emits the slab-dispatch
	 * payload ABI (true for mesh-only SPIR-V pipelines; false for Task+Mesh or direct-MSL pipelines).
	 */
	bool emitsMeshSlabDispatch(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		if (const auto* ts = readyTwinSlot(slot)) { return ts->meshSlabSlot.emitsDispatch; }
		return _meshSlabSlot.emitsDispatch;
	}

	/** whether any stage of this graphics pipeline reaches OpRayQueryInitializeKHR (or lacks SPIR-V when VK_KHR_ray_query is enabled). */
	bool usesRayQuery() const { return _usesRayQuery; }

	/** whether the plain-raster PSO was built with supportIndirectCommandBuffers. */
	bool plainPSOSupportsICB(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		if (const auto* ts = readyTwinSlot(slot)) { return ts->plainPSOSupportsICB; }
		return _plainPSOSupportsICB;
	}

	/**
	 * Returns whether this pipeline captures vertex outputs to transform-feedback buffers
	 * (VK_EXT_transform_feedback). Such a pipeline never rasterizes (enforced at
	 * creation), and is encoded purely as the VS-as-compute capture pass.
	 */
	bool isXfbPipeline() const { return _isXfbPipeline; }

	/**
	 * Transform feedback: whether the tessellation-evaluation module carries the Xfb execution
	 * mode. Capture from the tese is a documented gap (Metal's tessellator does not expose its
	 * primitive enumeration); capture-ACTIVE draws on such a pipeline are structured-rejected at
	 * encode, never silently un-captured.
	 */
	bool teseCarriesXfb() { return _teseCarriesXfb; }

	/** Returns true if any rasterized stage may write BuiltInLayer (fail-closed default: true). */
	bool writesLayer() const { return _writesLayer; }

	/** Returns true if this pipeline uses remapped dynamic-rendering attachment locations. */
	bool hasRemappedAttachmentLocations() const { return _hasRemappedAttachmentLocations; }

	/** Returns the Vulkan color attachment locations configured on this pipeline. */
	MVKArrayRef<uint32_t> getColorAttachmentLocations() { return _colorAttachmentLocations.contents(); }

	/** Returns true if this pipeline requires an unfused per-subpass encoder inside a fused render pass group. */
	bool requiresUnfusedSubpassSplit() const { return _fbFetchSnapshot.requiresUnfusedSubpassSplit; }

	/** Returns true if this dynamic rendering pipeline uses attIdx-ordered in-encoder local-read slots. */
	bool usesLocalReadAttIdxOrder() const { return _fbFetchSnapshot.usesLocalReadAttIdxOrder; }

	/** Returns true if this pipeline compiles against a fused framebuffer-fetch subpass group. */
	bool usesFramebufferFetch() const { return _fbFetchSnapshot.useFramebufferFetch; }

	/**
	 * For an xfb pipeline: the byte stride of transform-feedback buffer xfbBuffer, or 0 if this
	 * pipeline's vertex shader captures nothing to it. Used to advance the capture byte counters.
	 */
	uint32_t getXfbStride(uint32_t xfbBuffer) { return _xfbStrides[xfbBuffer]; }

	/** For a geometry pipeline: mesh threads per threadgroup (the GS->mesh batch factor B). */
	uint32_t getGSMeshThreadsPerThreadgroup() { return _gsMeshThreadsPerThreadgroup; }

	/** For a geometry pipeline: input vertices per input primitive (1, 2, 3, 4-adj, or 6-adj). */
	uint32_t getGSInputVertsPerPrim() { return _gsInputVertsPerPrim; }

	/** For a geometry pipeline: true for InputLinesAdjacency (IVP=4) or InputTrianglesAdjacency (IVP=6). */
	bool isGSInputAdjacency() { return _gsInputIsAdjacency; }

	/** For a geometry pipeline: GS Invocations count (1..32; 1-thread-per-(prim, inv) dispatch). */
	uint32_t getGSInvocations() { return _gsInvocations; }

	/** For a geometry pipeline: byte stride of one input-vertex record the feeder writes. */
	uint32_t getGSInputRecordStride() { return _gsInputRecordStride; }

	/** Transform feedback: whether this geometry pipeline captures to transform-feedback buffers. */
	bool isGSXfbPipeline() { return _gsHasXfb; }

	/**
	 * Transform feedback: whether this GS xfb pipeline has data-dependent emit counts — its
	 * capture bindings are redirected to a worst-case scratch buffer and each draw appends the
	 * post-draw prefix-scan + compaction chain that packs the capture gapless in primitive order.
	 */
	bool isGSXfbDynamic() { return _gsXfbDynamic; }

	/** For a GS xfb pipeline: vertices per assembled output primitive (capture record granularity). */
	uint32_t getGSXfbVertsPerOutPrim() { return _gsXfbVertsPerOutPrim; }

	/** For a GS xfb pipeline: capture records one input primitive produces per draw instance. */
	uint32_t getGSXfbRecordsPerInputPrim() { return _gsXfbRecordsPerInputPrim; }

	/**
	 * Transform feedback: capture records one input primitive produces per draw instance INTO
	 * the given xfb buffer — its stream's records (multi-stream SO partitions the buffers by
	 * stream; single-stream pipelines report the same records for every captured-to buffer).
	 */
	uint32_t getGSXfbRecordsForBuffer(uint32_t xfbBuff) { return _gsXfbStreamRecordsPerInputPrim[_gsXfbBufferStream[xfbBuff]]; }

	/** Transform feedback: capture records per input primitive on the given vertex stream. */
	uint32_t getGSXfbRecordsForStream(uint32_t stream) { return _gsXfbStreamRecordsPerInputPrim[stream]; }

	/** Transform feedback: the vertex stream captured to the given xfb buffer. */
	uint32_t getGSXfbBufferStream(uint32_t xfbBuff) { return _gsXfbBufferStream[xfbBuff]; }

	/** Transform feedback: the vertex stream that rasterizes (default 0). */
	uint32_t getGSRasterizationStream() { return _gsRasterizationStream; }

	/** Returns the number of output tessellation patch control points. */
	uint32_t getOutputControlPointCount() { return _outputControlPointCount; }

	using MVKPipeline::hasValidMTLPipelineStates;
	bool hasValidMTLPipelineStates(MVKSamplerLoweringSlot slot) const {
		if (slot == MVKSamplerLoweringSlot::Primary) { return _hasValidMTLPipelineStates; }
		return readyTwinSlot(slot) != nullptr;
	}

	/** Returns whether this pipeline retains cold lazy-twin state for sampler lowering. */
	bool hasLazySamplerLoweringTwin() const { return _samplerLowering != nullptr; }

	/** Returns whether this pipeline may execute with sampler lowering enabled. */
	bool usesSamplerLowering() const { return _primaryLoweringMask != 0 || _samplerLowering != nullptr; }

	/** Returns the active sampler-record FC specialization cache for `slot`, or nullptr if none. */
	MVKSamplerRecordSpecCache* getSamplerRecordSpecCache(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		if (slot == MVKSamplerLoweringSlot::Primary) { return _primarySpecCache.get(); }
		if (const auto* ts = readyTwinSlot(slot)) { return ts->specCache.get(); }
		return nullptr;
	}

	/** Returns the MVKSamplerLoweringBits mask baked into the primary PSOs at creation. */
	uint8_t getPrimaryLoweringMask() const { return _primaryLoweringMask; }

	/** Returns the effective MVKSamplerLoweringBits mask of the given active slot. */
	uint8_t activeLoweringMask(MVKSamplerLoweringSlot slot) const {
		if (const auto* ts = readyTwinSlot(slot)) { return ts->loweringMask; }
		return _primaryLoweringMask;
	}

	/** Returns the per-set bitmask of mutable dynamic samplers statically used with lod-bias lowering. */
	uint64_t getUsedMutableLodBiasMask(uint32_t setIndex) const {
		return (_samplerLowering && setIndex < kMVKMaxDescriptorSetCount)
		       ? _samplerLowering->usedMutableLodBiasMask[setIndex]
		       : 0;
	}

	/** Returns the per-set bitmask of mutable dynamic samplers statically used with reduction lowering. */
	uint64_t getUsedMutableReductionMask(uint32_t setIndex) const {
		return (_samplerLowering && setIndex < kMVKMaxDescriptorSetCount)
		       ? _samplerLowering->usedMutableReductionMask[setIndex]
		       : 0;
	}

	/** Ensures the requested lazy twin slot is compiled (once, single-flight) and returns the slot to execute. */
	MVKSamplerLoweringSlot resolveSamplerLoweringSlot(const MVKDynamicSamplerLoweringReq& dynReq);

	/** Lazily compiles (once, single-flight, outside any lock) the requested twin slot; returns true if valid lowered PSOs are ready. */
	bool ensureLazySlotCompiled(MVKSamplerLoweringSlot slot,
								const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerBiasMask = nullptr,
								const std::array<uint64_t, kMVKMaxDescriptorSetCount>* triggerReductionMask = nullptr);

	/** Returns whether this GS->Mesh pipeline uses stage-scoped direct Metal binding . */
	bool usesGSDirectBind() const { return _usesGSDirectBind; }

	/** Returns whether any bound GS-direct-bind descriptor set is copy-tainted and requires argbuf fallback. */
	bool shouldUseGSArgBufFallback(MVKDescriptorSet* const* descriptorSets) const;

	/** Ensures the lazy argbuf fallback PSO + paired stage resources are compiled (once, single-flight, unlocked). */
	bool ensureGSArgBufFallbackCompiled(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const;

	/** Returns the MTLRenderPipelineState for the final stage of the pipeline */
	id<MTLRenderPipelineState> getMainPipelineState(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary,
	                                                bool useGSArgBufFallback = false) const {
		if (useGSArgBufFallback) {
			if (!ensureGSArgBufFallbackCompiled(slot)) { return nil; }
			const auto* ts = readyTwinSlot(slot);
			const auto* fb = ts ? ts->gsArgBufFallback.get() : _gsArgBufFallback.get();
			return fb ? fb->publishedPSO.load(std::memory_order_acquire) : nil;
		}
		if (const auto* ts = readyTwinSlot(slot)) { return ts->mtlPipelineState; }
		return _mtlPipelineState;
	}

	/** Returns the MTLRenderPipelineState for the final stage of the pipeline */
	id<MTLRenderPipelineState> getMultiviewPipelineState(uint32_t mv,
	                                                     MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary,
	                                                     bool useGSArgBufFallback = false) const {
		if (useGSArgBufFallback) {
			if (!ensureGSArgBufFallbackCompiled(slot)) { return nil; }
			const auto* ts = readyTwinSlot(slot);
			const auto* fb = ts ? ts->gsArgBufFallback.get() : _gsArgBufFallback.get();
			return fb ? fb->publishedPSO.load(std::memory_order_acquire) : nil;
		}
		if (const auto* ts = readyTwinSlot(slot)) {
			return ts->multiviewMTLPipelineStates.empty()
			       ? ts->mtlPipelineState
			       : ts->multiviewMTLPipelineStates.find(mv)->second;
		}
		return _multiviewMTLPipelineStates.empty() ? _mtlPipelineState : _multiviewMTLPipelineStates.find(mv)->second;
	}

	/** Returns the MTLComputePipelineState object for the vertex stage of a tessellated draw with no indices.
	    A geometry pipeline's VS-as-compute feeder reuses these three states (same machinery, same bank). */
	id<MTLComputePipelineState> getTessVertexStageState(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) {
		if (auto* ts = readyTwinSlot(slot)) { return ts->feederBank.getOrCompile(0u, _device); }
		return _feederBank.getOrCompile(0u, _device);
	}

	/** Returns the MTLComputePipelineState object for the vertex stage of a tessellated draw with 16-bit indices. */
	id<MTLComputePipelineState> getTessVertexStageIndex16State(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) {
		if (auto* ts = readyTwinSlot(slot)) { return ts->feederBank.getOrCompile(1u, _device); }
		return _feederBank.getOrCompile(1u, _device);
	}

	/** Returns the MTLComputePipelineState object for the vertex stage of a tessellated draw with 32-bit indices. */
	id<MTLComputePipelineState> getTessVertexStageIndex32State(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) {
		if (auto* ts = readyTwinSlot(slot)) { return ts->feederBank.getOrCompile(2u, _device); }
		return _feederBank.getOrCompile(2u, _device);
	}

	/** Returns the MTLComputePipelineState object for the tessellation control stage of a tessellated draw. */
	id<MTLComputePipelineState> getTessControlStageState(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) {
		if (const auto* ts = readyTwinSlot(slot)) { return ts->tessControlStageState; }
		return _mtlTessControlStageState;
	}

	/** Returns true if the vertex shader needs the draw ID in a buffer. */
	bool needsDrawIdBuffer() const { return _stageResources[kMVKShaderStageVertex].implicitBuffers.needed.has(MVKImplicitBuffer::DrawId); }

	/** Returns true if the geometry/mesh stage needs the draw ID in a buffer . */
	bool needsMeshDrawIdBuffer(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		return getStageResources(kMVKShaderStageGeometry, slot).implicitBuffers.needed.has(MVKImplicitBuffer::DrawId);
	}

	/** Returns true if the vertex shader needs a buffer to store its output. */
	bool needsVertexOutputBuffer() const { return _stageResources[kMVKShaderStageVertex].implicitBuffers.needed.has(MVKImplicitBuffer::Output); }

	/** Returns true if the tessellation control shader needs a buffer to store its per-vertex output. */
	bool needsTessCtlOutputBuffer() const { return _stageResources[kMVKShaderStageTessCtl].implicitBuffers.needed.has(MVKImplicitBuffer::Output); }

	/** Returns true if the tessellation control shader needs a buffer to store its per-patch output. */
	bool needsTessCtlPatchOutputBuffer() const { return _stageResources[kMVKShaderStageTessCtl].implicitBuffers.needed.has(MVKImplicitBuffer::PatchOutput); }

	/** Returns the Vulkan primitive topology. */
	VkPrimitiveTopology getVkPrimitiveTopology() const { return _vkPrimitiveTopology; }

	/** Returns the Metal vertex buffer index to use for the specified vertex attribute binding number.  */
	uint32_t getMetalBufferIndexForVertexAttributeBinding(uint32_t binding) { return _device->getMetalBufferIndexForVertexAttributeBinding(binding); }

	/** Returns the collection of translated vertex bindings. */
	MVKArrayRef<MVKTranslatedVertexBinding> getTranslatedVertexBindings() { return _translatedVertexBindings.contents(); }

	/** Returns the collection of instance-rate vertex bindings whose divisor is zero, along with their strides. */
	MVKArrayRef<MVKZeroDivisorVertexBinding> getZeroDivisorVertexBindings() { return _zeroDivisorVertexBindings.contents(); }

	/** the vertex attributes whose fetches robustBufferAccess2 must bound. Empty unless the pipeline was built with the option on. */
	MVKArrayRef<MVKVertexRobustnessAttr> getVertexRobustnessAttrs() { return _vertexRobustnessAttrs.contents(); }

	/** true when this pipeline's vertex stage reads the vertex-input bounds table. */
	bool needsVertexInputBounds() const { return !_vertexRobustnessAttrs.empty(); }

	/** Check if rasterization is disabled. */
	bool isRasterizationDisabled() const { return !_isRasterizing; }

	/** Returns a list of implicit buffers used by the given stage. */
	const MVKImplicitBufferBindings& getImplicitBuffers(MVKShaderStage stage, MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		return getStageResources(stage, slot).implicitBuffers;
	}

	/** Returns info about the given stage's bindings. */
	const MVKPipelineStageResourceInfo& getStageResources(MVKShaderStage stage,
	                                                      MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary,
	                                                      bool useGSArgBufFallback = false) const {
		if (useGSArgBufFallback && stage == kMVKShaderStageGeometry && ensureGSArgBufFallbackCompiled(slot)) {
			const auto* ts = readyTwinSlot(slot);
			const auto* fb = ts ? ts->gsArgBufFallback.get() : _gsArgBufFallback.get();
			if (fb) { return fb->stageResources; }
		}
		if (const auto* ts = readyTwinSlot(slot)) { return ts->stageResources[stage]; }
		return _stageResources[stage];
	}

	/** Returns whether the fragment stage may write to non-attachment memory (SSBO/storage image/BDA/descbuf/direct MSL/mutable). */
	bool fragmentMayWriteNonAttachmentMemory() const { return _stageResources[kMVKShaderStageFragment].usesWritableResources; }

	/** Returns the list of state that is needed from the command encoder */
	const MVKRenderStateFlags& getDynamicStateFlags() const { return _dynamicStateFlags; }
	/** Returns the list of state that is stored on the pipeline */
	const MVKRenderStateFlags& getStaticStateFlags() const { return _staticStateFlags; }
	/** Returns the state data that is stored on the pipeline */
	const MVKRenderStateData& getStaticStateData() const { return _staticStateData; }
	/** Returns a list of the vertex buffers used by this pipeline by Vulkan buffer ID */
	const MVKStaticBitSet<kMVKMaxBufferCount>& getVkVertexBuffers() const { return _vkVertexBuffers; }
	/** Returns the static VkVertexInputBindingDescription stride for a Vulkan vertex binding (0 if unused or dynamic). */
	uint32_t getVkVertexBufferStride(uint32_t binding) const { return (binding < kMVKMaxBufferCount) ? _vkVertexBufferStrides[binding] : 0u; }
	/** Returns a list of the vertex buffers used by this pipeline by Metal buffer ID */
	const MVKStaticBitSet<kMVKMaxBufferCount>& getMtlVertexBuffers() const { return _mtlVertexBuffers; }
	const VkViewport* getViewports() const { return _viewports; }
	const VkRect2D* getScissors() const { return _scissors; }
	const MTLSamplePosition* getSampleLocations() const { return _sampleLocations; }
	const MTLPrimitiveTopologyClass getPrimitiveTopologyClass() const { return static_cast<MTLPrimitiveTopologyClass>(_primitiveTopologyClass); }

	/** Constructs an instance for the device and parent (which may be NULL). */
	MVKGraphicsPipeline(MVKDevice* device,
						MVKPipelineCache* pipelineCache,
						MVKPipeline* parent,
						const VkGraphicsPipelineCreateInfo* pCreateInfo);

	~MVKGraphicsPipeline() override;

protected:
	typedef MVKSmallVector<mvk::SPIRVShaderInterfaceVariable, 32> SPIRVShaderOutputs;
	typedef MVKSmallVector<mvk::SPIRVShaderInterfaceVariable, 32> SPIRVShaderInputs;

    id<MTLRenderPipelineState> getOrCompilePipeline(MTLRenderPipelineDescriptor* plDesc, id<MTLRenderPipelineState>& plState, MVKGraphicsCompileContext& ctx);
    id<MTLComputePipelineState> getOrCompilePipeline(MTLComputePipelineDescriptor* plDesc, id<MTLComputePipelineState>& plState, const char* compilerType, MVKGraphicsCompileContext& ctx);
	// archive-apply + compile WITHOUT touching members or _hasValidMTLPipelineStates —
	// safe to call from concurrent jobs (the caller merges results serially).
	id<MTLComputePipelineState> compileComputePipeline(MTLComputePipelineDescriptor* plDesc, const char* compilerType, MVKGraphicsCompileContext& ctx);
	id<MTLRenderPipelineState> getOrCompilePipeline(MTLMeshRenderPipelineDescriptor* plDesc, id<MTLRenderPipelineState>& plState, MVKGraphicsCompileContext& ctx);
	bool compileTessVertexStageState(MTLComputePipelineDescriptor* vtxPLDesc, MVKMTLFunction* pVtxFunctions, VkPipelineCreationFeedback* pVertexFB, MVKGraphicsCompileContext& ctx);
	void compileGSOverlappedFeederAndMesh(MTLComputePipelineDescriptor* feederPLDesc, MVKMTLFunction* pVtxFunctions, VkPipelineCreationFeedback* pVertexFB, MTLMeshRenderPipelineDescriptor* meshPLDesc, MVKGraphicsCompileContext& ctx);
	bool compileTessControlStageState(MTLComputePipelineDescriptor* tcPLDesc, VkPipelineCreationFeedback* pTessCtlFB, MVKGraphicsCompileContext& ctx);
	void initDynamicState(const VkGraphicsPipelineCreateInfo* pCreateInfo);
	void initSampleLocations(const VkGraphicsPipelineCreateInfo* pCreateInfo);
    void initMTLRenderPipelineState(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, VkPipelineCreationFeedback* pPipelineFB, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, const VkPipelineShaderStageCreateInfo* pTessCtlSS, VkPipelineCreationFeedback* pTessCtlFB, const VkPipelineShaderStageCreateInfo* pTessEvalSS, VkPipelineCreationFeedback* pTessEvalFB, const VkPipelineShaderStageCreateInfo* pGeometrySS, VkPipelineCreationFeedback* pGeometryFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB, const VkPipelineShaderStageCreateInfo* pTaskSS, VkPipelineCreationFeedback* pTaskFB, const VkPipelineShaderStageCreateInfo* pMeshSS, VkPipelineCreationFeedback* pMeshFB);
	void compileGraphicsPipeline(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, const VkPipelineShaderStageCreateInfo* pTessCtlSS, VkPipelineCreationFeedback* pTessCtlFB, const VkPipelineShaderStageCreateInfo* pTessEvalSS, VkPipelineCreationFeedback* pTessEvalFB, const VkPipelineShaderStageCreateInfo* pGeometrySS, VkPipelineCreationFeedback* pGeometryFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB, const VkPipelineShaderStageCreateInfo* pTaskSS, VkPipelineCreationFeedback* pTaskFB, const VkPipelineShaderStageCreateInfo* pMeshSS, VkPipelineCreationFeedback* pMeshFB);
	void finalizeConstructorModuleAndCacheState();
    // Mesh shader (VK_EXT_mesh_shader): build the ONE MTLMeshRenderPipelineDescriptor for an app
    // mesh pipeline ({object,}mesh,fragment), then compile it via the shared getOrCompilePipeline seam.
    MTLMeshRenderPipelineDescriptor* newMTLMeshRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pTaskSS, VkPipelineCreationFeedback* pTaskFB, const VkPipelineShaderStageCreateInfo* pMeshSS, VkPipelineCreationFeedback* pMeshFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB);
    bool addAppMeshShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pMeshSS, VkPipelineCreationFeedback* pMeshFB, const VkPipelineShaderStageCreateInfo*& pFragmentSS, bool enableSlabDispatch);
    // Mesh shader: the optional task (Metal object) stage of an app mesh pipeline — converts on the Vertex slot and sets the descriptor's object function + payload/threadgroup props.
    bool addTaskShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pTaskSS, VkPipelineCreationFeedback* pTaskFB);
    void initShaderConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig, const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, MVKGraphicsCompileContext& ctx);
	void initReservedVertexAttributeBufferCount(const VkGraphicsPipelineCreateInfo* pCreateInfo);
    void addVertexInputToShaderConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig, const VkGraphicsPipelineCreateInfo* pCreateInfo, MVKGraphicsCompileContext& ctx);
    void addNextStageInputToShaderConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig, SPIRVShaderInputs& inputs);
    void addPrevStageOutputToShaderConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig, SPIRVShaderOutputs& outputs);
    MTLRenderPipelineDescriptor* newMTLRenderPipelineDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB);
    MTLComputePipelineDescriptor* newMTLTessVertexStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, const VkPipelineShaderStageCreateInfo* pTessCtlSS, MVKMTLFunction* pVtxFunctions);
	MTLComputePipelineDescriptor* newMTLTessControlStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pTessCtlSS, VkPipelineCreationFeedback* pTessCtlFB, const VkPipelineShaderStageCreateInfo* pVertexSS, const VkPipelineShaderStageCreateInfo* pTessEvalSS);
	MTLRenderPipelineDescriptor* newMTLTessRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, const mvk::SPIRVTessReflectionData& reflectData, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pTessEvalSS, VkPipelineCreationFeedback* pTessEvalFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB, const VkPipelineShaderStageCreateInfo* pTessCtlSS);
	MTLComputePipelineDescriptor* newMTLGSFeederStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, MVKMTLFunction* pVtxFunctions);
	MTLComputePipelineDescriptor* newMTLXfbCaptureStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, MVKMTLFunction* pVtxFunctions);
	MTLMeshRenderPipelineDescriptor* newMTLGSMeshRasterStageDescriptor(const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pGeometrySS, VkPipelineCreationFeedback* pGeometryFB, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB);
	bool addVertexShaderToPipeline(MTLRenderPipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, const VkPipelineShaderStageCreateInfo*& pFragmentSS);
	bool addVertexShaderToPipeline(MTLComputePipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, SPIRVShaderInputs& nextInputs, const VkPipelineShaderStageCreateInfo* pVertexSS, VkPipelineCreationFeedback* pVertexFB, MVKMTLFunction* pVtxFunctions);
	bool addTessCtlShaderToPipeline(MTLComputePipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, SPIRVShaderOutputs& prevOutput, SPIRVShaderInputs& nextInputs, const VkPipelineShaderStageCreateInfo* pTessCtlSS, VkPipelineCreationFeedback* pTessCtlFB);
	bool addTessEvalShaderToPipeline(MTLRenderPipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, SPIRVShaderOutputs& prevOutput, const VkPipelineShaderStageCreateInfo* pTessEvalSS, VkPipelineCreationFeedback* pTessEvalFB, const VkPipelineShaderStageCreateInfo*& pFragmentSS);
	bool addGeometryShaderToPipeline(MTLMeshRenderPipelineDescriptor* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, const VkPipelineShaderStageCreateInfo* pGeometrySS, VkPipelineCreationFeedback* pGeometryFB, const VkPipelineShaderStageCreateInfo*& pFragmentSS);
	template<class T>
    bool addFragmentShaderToPipeline(T* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx, SPIRVShaderOutputs& prevOutput, const VkPipelineShaderStageCreateInfo* pFragmentSS, VkPipelineCreationFeedback* pFragmentFB);
	template<class T>
	bool addVertexInputToPipeline(T* inputDesc, const VkPipelineVertexInputStateCreateInfo* pVI, const mvk::SPIRVToMSLConversionConfiguration& shaderConfig, MVKGraphicsCompileContext& ctx);
	void adjustVertexInputForMultiview(MTLVertexDescriptor* inputDesc, const VkPipelineVertexInputStateCreateInfo* pVI, uint32_t viewCount, uint32_t oldViewCount = 1);
    void addTessellationToPipeline(MTLRenderPipelineDescriptor* plDesc, const mvk::SPIRVTessReflectionData& reflectData, const VkPipelineTessellationStateCreateInfo* pTS);
	template<class T>
    void addFragmentOutputToPipeline(T* plDesc, const VkGraphicsPipelineCreateInfo* pCreateInfo, MVKGraphicsCompileContext& ctx);
    bool isRenderingPoints();
    bool isRasterizationDisabled(const VkGraphicsPipelineCreateInfo* pCreateInfo);
    bool isDepthClipNegativeOneToOne(const VkGraphicsPipelineCreateInfo* pCreateInfo);
	bool verifyImplicitBuffers(MVKShaderStage stage, MVKGraphicsCompileContext& ctx);
	uint32_t getTranslatedVertexBinding(uint32_t binding, uint32_t translationOffset, uint32_t maxBinding, MVKSmallVector<MVKTranslatedVertexBinding>& translatedBindings);
	void collectVertexRobustnessAttrs(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
	                                  const VkGraphicsPipelineCreateInfo* pCreateInfo,
	                                  MVKGraphicsCompileContext& ctx);
	uint32_t getImplicitBufferIndex(MVKShaderStage stage, uint32_t bufferIndexOffset);
	uint8_t populateStageSamplerAndRobustConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
												MVKShaderStage slotStage,
												const MVKGraphicsCompileContext& ctx,
												uint32_t descBufferCount);
	bool canUseSamplerRecordFC(uint32_t viewMask) const;
	MVKMTLFunction getMTLFunction(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
								  const VkPipelineShaderStageCreateInfo* pShaderStage,
								  VkPipelineCreationFeedback* pStageFB,
								  MVKShaderModule* pShaderModule,
								  const char* pStageName,
								  MVKGraphicsCompileContext& ctx,
								  id<MTLLibrary>* pOutMTLLib = nullptr,
								  MVKVulkanAPIDeviceObject* compileErrorOwnerOverride = nullptr,
								  MTLFunctionConstantValues** pOutBaseFCValues = nullptr);
	void populateRenderingAttachmentInfo(const VkGraphicsPipelineCreateInfo* pCreateInfo);
	bool shouldAbortForFBFetchDemotion(const MVKGraphicsCompileContext& ctx) const;
	MVKGraphicsPipelineSamplerLoweringState::TwinSlot* readyTwinSlot(MVKSamplerLoweringSlot slot);
	const MVKGraphicsPipelineSamplerLoweringState::TwinSlot* readyTwinSlot(MVKSamplerLoweringSlot slot) const;
	id<MTLRenderPipelineState> compileMeshCompanionPSO(MTLMeshRenderPipelineDescriptor* descTmpl,
													   id<MTLLibrary> slabLib,
													   id<MTLFunction> preSpecializedMeshFn,
													   const std::string& fnName,
													   const MVKSmallVector<VkSpecializationMapEntry>& specEntries,
													   const MVKSmallVector<char>& specData,
													   bool emitsSlabDispatch,
													   bool needsSpecConst,
													   uint32_t slabSpecConstID,
													   bool loweredActive,
													   bool forICB,
													   bool* outCompiled,
													   const char** outErr,
													   bool* outHasSlabGate = nullptr,
													   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr,
													   MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC> reservedSamplerRecordFCs = {});

	MVKRenderStateFlags _dynamicStateFlags;
	MVKRenderStateFlags _staticStateFlags;
	MVKRenderStateData _staticStateData;

	VkViewport _viewports[kMVKMaxViewportScissorCount];
	VkRect2D _scissors[kMVKMaxViewportScissorCount];
	MTLSamplePosition _sampleLocations[kMVKMaxSampleCount];
	MVKSmallVector<MVKTranslatedVertexBinding> _translatedVertexBindings;
	MVKSmallVector<MVKZeroDivisorVertexBinding> _zeroDivisorVertexBindings;
	MVKSmallVector<MVKVertexRobustnessAttr> _vertexRobustnessAttrs;
	MVKSmallVector<MVKShaderStage> _stagesUsingPhysicalStorageBufferAddressesCapability;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _colorAttachmentLocations;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _colorAttachmentInputIndices;
	MVKGraphicsPipelineFBFetchSnapshot _fbFetchSnapshot;
	std::unordered_map<uint32_t, id<MTLRenderPipelineState>> _multiviewMTLPipelineStates;
	MVKStaticBitSet<kMVKMaxBufferCount> _vkVertexBuffers;
	uint32_t _vkVertexBufferStrides[kMVKMaxBufferCount] = {};
	MVKStaticBitSet<kMVKMaxBufferCount> _mtlVertexBuffers;
	MVKPipelineStageResourceInfo _stageResources[kMVKShaderStageFragment + 1] = {};

	MVKLazyFeederSlotBank _feederBank;
	id<MTLComputePipelineState> _mtlTessControlStageState = nil;
	id<MTLRenderPipelineState> _mtlPipelineState = nil;

	MVKShaderImplicitRezBinding _reservedVertexAttributeBufferCount;
	VkPrimitiveTopology _vkPrimitiveTopology;
	// Unified post-pre-rasterization output topology reflected from Mesh/GS/TessEval SPIR-V
	// (MAX_ENUM / Unspecified when IA-driven). Shared by app-mesh and GS->Mesh pipelines.
	VkPrimitiveTopology _rasterOutputTopology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
	MTLPrimitiveTopologyClass _outputPrimitiveTopologyClass = MTLPrimitiveTopologyClassUnspecified;
	uint32_t _outputControlPointCount;

	MVKShaderModule* _vertexModule = nullptr;
	MVKShaderModule* _tessCtlModule = nullptr;
	MVKShaderModule* _tessEvalModule = nullptr;
	MVKShaderModule* _geometryModule = nullptr;
	MVKShaderModule* _fragmentModule = nullptr;
	// Mesh shader: app-supplied VK_EXT_mesh_shader modules. _meshModule rides the Geometry stage
	// slot; _taskModule rides the Vertex slot.
	MVKShaderModule* _meshModule = nullptr;
	MVKShaderModule* _taskModule = nullptr;
	bool _ownsVertexModule = false;
	bool _ownsTessCtlModule = false;
	bool _ownsTessEvalModule = false;
	bool _ownsGeometryModule = false;
	bool _ownsFragmentModule = false;
	bool _ownsMeshModule = false;
	bool _ownsTaskModule = false;

	// Emulated geometry shader: reported by the GS->mesh lowering (SPIRVToMSLConversionResultInfo).
	uint32_t _gsMeshThreadsPerThreadgroup = 0;
	uint32_t _gsInputVertsPerPrim = 0;
	uint32_t _gsInputRecordStride = 0;
	std::vector<mvk::MVKGSRecordNode> _gsRecordNodes; /**< Recursive Feeder<->GS input record node arena. */
	uint32_t _gsInputBuiltins = 0;	/**< kGSInputBuiltin* bitmask: gl_in builtins plumbed through the record. */
	uint32_t _gsInputClipDistances = 0;	/**< gl_in ClipDistance length (valid iff the bitmask flag is set). */
	uint32_t _gsInputCullDistances = 0;	/**< gl_in CullDistance length (valid iff the bitmask flag is set). */
	bool _gsInputIsAdjacency = false;	/**< True for InputLinesAdjacency (IVP=4) / InputTrianglesAdjacency (IVP=6). */
	uint32_t _gsInvocations = 1;		/**< GS Invocations count (1..32; 1-thread-per-(prim,inv) dispatch). */
	bool _gsHasXfb = false;						/**< Transform feedback: the GS captures to xfb buffers (strides land in _xfbStrides). */
	bool _gsXfbDynamic = false;					/**< Transform feedback: data-dependent emit counts (scratch capture + scan/compact). */
	bool _usesGSDirectBind = false;				/**< : GS stage compiled with stage-scoped direct Metal bindings. */
	std::unique_ptr<MVKGSArgBufFallbackSlot> _gsArgBufFallback; /**< : lazy argbuf fallback for cross-stage copy-tainted sets. */
	uint32_t _gsXfbVertsPerOutPrim = 0;
	uint32_t _gsXfbRecordsPerInputPrim = 0;
	uint32_t _gsXfbBufferStream[4] = {};				/**< Transform feedback: stream captured to each xfb buffer. */
	uint32_t _gsXfbStreamRecordsPerInputPrim[4] = {};	/**< Transform feedback: capture records per input prim, per stream. */
	uint32_t _gsRasterizationStream = 0;				/**< Transform feedback: the rasterizing vertex stream. */

	// Mesh shader: app VK_EXT_mesh_shader pipeline. _meshThreadsPerThreadgroup is the mesh module's
	// LocalSize (x,y,z) — the draw's threadsPerMeshThreadgroup; its product is the PSO's
	// maxTotalThreadsPerMeshThreadgroup. _hasTaskStage marks an object-stage (task) module.
	uint32_t _meshThreadsPerThreadgroup[3] = {1, 1, 1};
	// Mesh shader: the task (Metal object) module's LocalSize (x,y,z) — the draw's
	// threadsPerObjectThreadgroup and the PSO's maxTotalThreadsPerObjectThreadgroup — and its
	// reflected TaskPayloadWorkgroupEXT block size (the PSO's payloadMemoryLength).
	uint32_t _taskThreadsPerThreadgroup[3] = {1, 1, 1};
	uint32_t _taskPayloadSize = 0;
	bool _hasTaskStage = false;
	// Mesh shader slab dispatch: primary-slot mesh-only companion state & leaf mutex.
	MVKMeshSlabCompanionSlot _meshSlabSlot;
	bool _meshPSOSupportsICB = false;	// descriptor built with supportIndirectCommandBuffers
	bool _plainPSOSupportsICB = false;	// ditto for the plain-raster descriptor
	bool _usesRayQuery = false;			// any graphics stage reaches OpRayQueryInitializeKHR

	uint8_t _primitiveTopologyClass;
	bool _isRasterizing = false;
	bool _isRasterizingColor = false;
	bool _isTessellationPipeline = false;
	bool _isGeometryPipeline = false;
	bool _isMeshShaderPipeline = false;
	bool _isXfbPipeline = false;
	bool _teseCarriesXfb = false;
	bool _writesLayer = true;
	bool _registeredObjectMeshPipeline = false;
	uint32_t _xfbStrides[kMVKMaxTransformFeedbackBuffers] = {};
	bool _inputAttachmentIsDSAttachment = false;
	bool _hasRemappedAttachmentLocations = false;
	bool _hasExplicitColorAttachmentInputIndices = false;
	uint8_t _primaryLoweringMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryReductionMask = {};
	std::unique_ptr<MVKGraphicsPipelineSamplerLoweringState> _samplerLowering;
	std::unique_ptr<MVKSamplerRecordSpecCache> _primarySpecCache;
};


#pragma mark -
#pragma mark MVKComputePipeline

/** Cold state retained on an MVKComputePipeline for lazy sampler-lowering twin compilation. */
struct MVKComputeSamplerLoweringState {
	struct TwinSlot {
		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledBiasMask = {};
		std::array<uint64_t, kMVKMaxDescriptorSetCount> compiledReductionMask = {};
		uint8_t loweringMask = 0;
		std::atomic<bool> needed{false};
		std::atomic<uint8_t> compileState{0}; // 0 = uncompiled, 1 = compiling, 2 = ready
		std::mutex waitLock;
		std::condition_variable waitCV;
		id<MTLComputePipelineState> loweredPipelineState = nil;
		MVKPipelineStageResourceInfo loweredStageResources = {};
		std::unique_ptr<MVKSamplerRecordSpecCache> specCache;
	};

	MVKShaderModule* retainedModule = nullptr;
	MTLComputePipelineDescriptor* templatePipelineDesc = nil;
	std::string entryPointName;
	VkPipelineShaderStageCreateFlags stageFlags = 0;
	uint32_t requiredSubgroupSize = 0;
	bool hasRequiredSubgroupSize = false;
	bool robustBufferAccess = false;
	bool hasSpecInfo = false;
	MVKSmallVector<VkSpecializationMapEntry> specEntries;
	MVKSmallVector<char> specData;
	uint8_t stageImmMask = 0;
	uint8_t stageMutMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> usedMutableReductionMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> dslSamplerHashes = {};
	uint64_t pipelineLoweringKey = 0;
	std::shared_ptr<MVKLivePipelineCacheHandle> livePipelineCache;
	std::mutex retainReleaseLock;
	id<MTLDevice> mtlDevice = nil;
	uint8_t pendingModuleSlotsMask = 0;
	TwinSlot slots[4]; // [0] = TwinC13, [1] = TwinC13Wide, [2] = TwinRed, [3] = TwinRedWide

	void releaseRetainedInputs();
	~MVKComputeSamplerLoweringState();
};

/** Represents an Vulkan compute pipeline. */
class MVKComputePipeline : public MVKPipeline {

public:
	/** Returns if this pipeline allows non-zero dispatch bases in vkCmdDispatchBase(). */
	bool allowsDispatchBase() { return _allowsDispatchBase; }

	/** Returns the MTLRenderPipelineState for the final stage of the pipeline */
	id<MTLComputePipelineState> getPipelineState() const { return _mtlPipelineState; }

	/** Returns whether this pipeline retains cold lazy-twin state for sampler lowering. */
	bool hasLazySamplerLoweringTwin() const { return _samplerLowering != nullptr; }

	/** Returns whether this pipeline may execute with sampler lowering enabled. */
	bool usesSamplerLowering() const { return _primaryLoweringMask != 0 || _samplerLowering != nullptr; }

	/** Returns the MVKSamplerLoweringBits mask baked into the primary PSO at creation. */
	uint8_t getPrimaryLoweringMask() const { return _primaryLoweringMask; }

	/** Returns the effective MVKSamplerLoweringBits mask of the active slot. */
	uint8_t activeLoweringMask(MVKSamplerLoweringSlot slot) const;

	/** Returns the active sampler-record FC specialization cache for `slot`, or nullptr if none. */
	MVKSamplerRecordSpecCache* getSamplerRecordSpecCache(MVKSamplerLoweringSlot slot = MVKSamplerLoweringSlot::Primary) const {
		if (slot == MVKSamplerLoweringSlot::Primary) { return _primarySpecCache.get(); }
		uint32_t slotIdx = mvkSamplerTwinSlotIndex(slot);
		if (slotIdx < 4u && _samplerLowering) {
			const auto& ts = _samplerLowering->slots[slotIdx];
			if (ts.compileState.load(std::memory_order_acquire) == 2 && ts.loweredPipelineState) {
				return ts.specCache.get();
			}
		}
		return nullptr;
	}

	/** Returns the per-set bitmask of mutable dynamic samplers statically used with lod-bias lowering. */
	uint64_t getUsedMutableLodBiasMask(uint32_t setIndex) const {
		return (_samplerLowering && setIndex < kMVKMaxDescriptorSetCount)
		       ? _samplerLowering->usedMutableLodBiasMask[setIndex]
		       : 0;
	}

	/** Returns the per-set bitmask of mutable dynamic samplers statically used with reduction lowering. */
	uint64_t getUsedMutableReductionMask(uint32_t setIndex) const {
		return (_samplerLowering && setIndex < kMVKMaxDescriptorSetCount)
		       ? _samplerLowering->usedMutableReductionMask[setIndex]
		       : 0;
	}

	/** Ensures the requested twin slot is compiled (once, single-flight) and returns the active slot, PSO, and resources. */
	MVKSamplerLoweringSlot resolveSamplerLoweringSlot(const MVKDynamicSamplerLoweringReq& dynReq,
													  id<MTLComputePipelineState>* outPSO,
													  const MVKPipelineStageResourceInfo** outResources);

	/** Returns a list of implicit buffers used by the given stage. */
	const MVKImplicitBufferBindings& getImplicitBuffers(MVKShaderStage stage = kMVKShaderStageCompute) const { return getStageResources(stage).implicitBuffers; }

	/** Returns a list of which stage resources are used by the given stage. */
	const MVKPipelineStageResourceInfo& getStageResources(MVKShaderStage stage = kMVKShaderStageCompute) const {
		assert(stage == kMVKShaderStageCompute && "Input is just for API compatibility with MVKGraphicsPipeline");
		return _stageResources;
	}

	/** Returns the threadgroup size */
	const MTLSize& getThreadgroupSize() const { return _mtlThreadgroupSize; }

	/**
	 * The shader module's code hash — the same value that names the dump files
	 * (shader-cs-<hash>.spv/.metal) and labels the PSO for a GPU capture. Producer
	 * attribution logs it per dispatch so a suspect kernel can be opened directly.
	 *
	 * ⚠ Returns a value cached at construction and does NOT touch _module. This is
	 * called on the encode path (MVKCmdDispatch/MVKCmdDispatchIndirect), and _module is
	 * not retained — getOrCreateShaderModule hands back the app's handle with
	 * _ownsModule false — while Vulkan lets the app destroy its VkShaderModule the moment
	 * vkCreateComputePipelines returns. Reading the module here was a use-after-free on
	 * every dispatch, and because the hash is passed as an ARGUMENT to
	 * observeProducerDispatch it happened even with MVK_PRODUCER_OBS_FILE unset.
	 * Gate: tests (needs guard malloc to have fault-injection check).
	 */
	uint64_t getShaderHash() const { return _shaderHash; }

	/** Constructs an instance for the device and parent (which may be NULL). */
	MVKComputePipeline(MVKDevice* device,
					   MVKPipelineCache* pipelineCache,
					   MVKPipeline* parent,
					   const VkComputePipelineCreateInfo* pCreateInfo);

	~MVKComputePipeline() override;

protected:
    MVKMTLFunction getMTLFunction(const VkComputePipelineCreateInfo* pCreateInfo,
								  VkPipelineCreationFeedback* pStageFB,
								  id<MTLLibrary>* pOutMTLLib = nullptr,
								  MTLFunctionConstantValues** pOutBaseFCValues = nullptr);
	MVKMTLFunction compileComputeStageFunction(MVKShaderModule* module,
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
											   id<MTLLibrary>* pOutMTLLib = nullptr,
											   MTLFunctionConstantValues** pOutBaseFCValues = nullptr);
	uint32_t getImplicitBufferIndex(uint32_t bufferIndexOffset);

    id<MTLComputePipelineState> _mtlPipelineState;
	MVKPipelineStageResourceInfo _stageResources = {};
    MTLSize _mtlThreadgroupSize;
	bool _allowsDispatchBase = false;

	MVKShaderModule* _module = nullptr;
	uint64_t _shaderHash = 0;		// captured while _module is live; see getShaderHash()
	bool _ownsModule = false;
	uint8_t _primaryLoweringMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryReductionMask = {};
	std::unique_ptr<MVKComputeSamplerLoweringState> _samplerLowering;
	std::unique_ptr<MVKSamplerRecordSpecCache> _primarySpecCache;
};


#pragma mark -
#pragma mark MVKRayTracingPipeline

/**
 * The opaque shader group handle returned by vkGetRayTracingShaderGroupHandlesKHR.
 * Handles index into the pipeline's Metal visible-function and intersection-function
 * tables, and are interpreted only by that pipeline's scheduler kernel.
 * The layout is frozen in internal architecture; size is the spec-constant 32 bytes.
 */
typedef struct MVKRayTracingShaderGroupHandle {
	uint64_t isectFnHandle;	/**< MTLFunctionHandle.gpuResourceID of the group's traversal-time function, or 0. Placed at offset 0 so the 64-byte-aligned hit-SBT region (shaderGroupBaseAlignment = 64) satisfies Apple10+ hardware intersection function table (& ~63 base-address alignment mask) directly without sidecar buffers. Pipelines without intersection stages: the any-hit (triangle-kind) handle, read by single-pass traversal. Pipelines WITH intersection stages: the BOUNDING-BOX-kind handle only (procedural groups' pair/intersection function; 0 for triangle groups), read by dual-pass traversal's procedural pass. */
	uint64_t triFnHandle;	/**< Pipelines with intersection stages only: the TRIANGLE-kind handle (the group's any-hit compiled as a triangle intersection function; 0 if no any-hit), at offset 8, read by dual-pass traversal's triangle pass directly on < Apple10 (stride < 4096) or compacted into the 64B-aligned planar Bank 1 of compactIFBAddress on Apple10+ / stride >= 4096. A dual-role group (any-hit + intersection) legally serves both geometry kinds, and a Metal entry kind mismatch is undefined (GPU fault — tests), hence per-kind banks. */
	uint32_t kind;			/**< VkRayTracingShaderGroupTypeKHR of the group, at offset 16. */
	uint32_t fnIndex[3];	/**< At offsets 20..31: [0] visible-fn index (general/closest-hit), [1] intersection-fn index (any-hit), [2] intersection-fn index (intersection). kMVKRTShaderIndexUnused if absent. */
} MVKRayTracingShaderGroupHandle;

static const uint32_t kMVKRTShaderIndexUnused = ~0u;

static_assert(sizeof(MVKRayTracingShaderGroupHandle) == 32, "Ray tracing shader group handles must be 32 bytes (VkPhysicalDeviceRayTracingPipelinePropertiesKHR::shaderGroupHandleSize).");

/**
 * CPU-side mirror of the scheduler kernel's spvSchedulerParams argument
 * (layout frozen in internal architecture; MSL uint3 pads to 16 bytes).
 * Populated at vkCmdTraceRaysKHR encode time.
 */
typedef struct MVKRayTracingSchedulerParams {
	uint32_t launchSize[3];
	uint32_t pad;
	uint64_t raygenSBTAddress, raygenSBTStride, raygenSBTSize;
	uint64_t missSBTAddress, missSBTStride, missSBTSize;
	uint64_t hitSBTAddress, hitSBTStride, hitSBTSize;
	uint64_t callableSBTAddress, callableSBTStride, callableSBTSize;
	uint64_t descriptorSets[kMVKMaxDescriptorSetCount];
	uint64_t pushConstants;
	uint64_t launchSizeAddress;			/**< vkCmdTraceRaysIndirectKHR: device address of VkTraceRaysIndirectCommandKHR; overrides launchSize when non-zero. For vkCmdTraceRaysIndirect2KHR this is indirectCommand2Address + 88 (the width/height/depth offset). */
	uint64_t indirectCommand2Address;	/**< vkCmdTraceRaysIndirect2KHR: device address of VkTraceRaysIndirectCommand2KHR; overrides all four SBT regions when non-zero. Also keeps sizeof a multiple of the MSL struct's 16-byte (uint3) alignment. */
	uint64_t paramsAddress;				/**< Device address of this struct itself (the params live in a temp GPU buffer). Traversal-time stages reach all per-dispatch state through it, keeping the ray_data traversal payload small. */
	uint64_t atomic64LockTable;				/**< device address of the 64-bit-atomics emulation lock table (MVK_CONFIG_EMULATE_INT64_ATOMICS); 0 when emulation is off. Appended earlier. */
	uint64_t samplerRecords;				/**< Device address of per-dispatch dynamic sampler emulation records (`constant uint2*`), or 0 when unused. */
	uint64_t compactIFBAddress;				/**< device address of per-dispatch 64B-aligned planar 8B-stride IFB handle buffer ([boxBank | triBank]) when stride >= 4096 on < Apple10, dual-kind on Apple10+, unaligned direct hit SBT, or forced for parity testing; 0 otherwise. */
	uint64_t compactIFBMaxBytes;			/**< bit-packed total planar capacity (2 * bankBytes, always % 128 == 0) OR bit 0 = compactAllStrides (minStride 32 vs 4096). Keeps sizeof == 256 with zero ABI growth. */
	uint64_t robustZeroAddress;				/**< device address of device-wide 128B zeroed storage buffer for branchless <=128B SSBO robust reads on leaf RT stages; 0 when unavailable. */
	uint64_t dynamicOffsets;				/**< device address of per-dispatch RT dynamic buffer offsets (`constant uint*`); 0 when unused. Keeps sizeof == 256 with zero implicit padding. */
} MVKRayTracingSchedulerParams;

// The two reserved SBT-offset words were removed
// `instanceSbtOffsets` and `rayQueryInstanceSbtOffsets`. appended `compactIFBAddress` and
// `compactIFBMaxBytes` (240 B); appended `robustZeroAddress` and `robustZeroPad` (replaced
// by `dynamicOffsets`:
// MSL 16 + 12*8 + 64 + 10*8 = 256 (16-byte uint3 alignment); C 16 + 96 + 64 + 80 = 256.
static_assert(sizeof(MVKRayTracingSchedulerParams) == 256, "MVKRayTracingSchedulerParams must match the MSL spvSchedulerParams layout.");

/** Metal buffer argument indices of the ray tracing scheduler kernel:
 *  0 = spvSchedulerParams, 1 = visible-function table, 2 = optional raygen telemetry buffer. */
static const uint32_t kMVKRTSchedulerBufferIndexParams = 0;
static const uint32_t kMVKRTSchedulerBufferIndexVisibleFunctionTable = 1;
static const uint32_t kMVKRTSchedulerBufferIndexRaygenTelemetry = 2;

/**
 * Shared 16-byte GPU-written 2D/heavy-RayGen bitmask slot bridging a live
 * MVKRayTracingPipeline and its MVKPipelineCache without raw cross-pointers.
 * GPU thread (0,0,0) ORs Observed fnIndex[0] bits (< 64) on heavy launches (>= 4096 threads);
 * MVKPipelineCache harvests bits on vkGetPipelineCacheData / vkMergePipelineCaches / lookup.
 */
struct MVKRTRaygenTelemetrySlot {
	uint64_t pipelineKey = 0;
	uint64_t validRaygenMask = 0;
	id<MTLBuffer> mtlBuffer = nil;	// 16-byte (2 x atomic_uint) MTLResourceStorageModeShared, retained
	std::atomic<bool> pipelineDestroyed{false};

	MVKRTRaygenTelemetrySlot() = default;
	MVKRTRaygenTelemetrySlot(const MVKRTRaygenTelemetrySlot&) = delete;
	MVKRTRaygenTelemetrySlot& operator=(const MVKRTRaygenTelemetrySlot&) = delete;
	MVKRTRaygenTelemetrySlot(MVKRTRaygenTelemetrySlot&&) = delete;
	MVKRTRaygenTelemetrySlot& operator=(MVKRTRaygenTelemetrySlot&&) = delete;

	~MVKRTRaygenTelemetrySlot() {
		[mtlBuffer release];
	}

	uint64_t readObservedMask() const {
		if (!mtlBuffer) { return 0; }
		const void* rawPtr = mtlBuffer.contents;
		if (!rawPtr || (reinterpret_cast<uintptr_t>(rawPtr) % alignof(uint32_t)) != 0) { return 0; }
		const auto* words = static_cast<const uint32_t*>(rawPtr);
		uint64_t lo = __atomic_load_n(&words[0], __ATOMIC_RELAXED);
		uint64_t hi = __atomic_load_n(&words[1], __ATOMIC_RELAXED);
		return (lo | (hi << 32)) & validRaygenMask;
	}
};

/** Maps a plain RT pipeline's intersection-function handle GPU resource ID to its lowered twin's handle. */
struct MVKRTFnHandlePair {
	uint64_t plainID;
	uint64_t loweredID;
};

struct MVKRayTracingSamplerLoweringState;

#if MVK_ENABLE_TEST_KNOBS
/** Test-only knob: models Apple10+ hardware IFB & ~63 base-address masking. */
bool mvkRTPipeTestApple10IFBMask64();

/** Test-only knob: rejects RT pipelines using dynamic buffers and suppresses offset table upload. */
bool mvkRTPipeTestNoDynamicOffsets();
#else
constexpr bool mvkRTPipeTestApple10IFBMask64() { return false; }
constexpr bool mvkRTPipeTestNoDynamicOffsets() { return false; }
#endif

/** Represents a Vulkan ray tracing pipeline. */
class MVKRayTracingPipeline : public MVKPipeline {

public:
	/** Copies the handles of groupCount shader groups, starting at firstGroup, into pData. */
	VkResult getShaderGroupHandles(uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void* pData);

	/** Returns the stack size of the specified shader within the specified group. */
	VkDeviceSize getShaderGroupStackSize(uint32_t group, VkShaderGroupShaderKHR groupShader);

	/** Returns the Metal compute pipeline state of the per-pipeline scheduler kernel. */
	id<MTLComputePipelineState> getMTLPipelineState() const { return _mtlPipelineState; }

	/** Returns the visible-function table holding the raygen/miss/closest-hit/callable stage functions. */
	id<MTLVisibleFunctionTable> getVisibleFunctionTable() const { return _visibleFunctionTable; }

	/** Returns the shared GPU telemetry buffer recording observed heavy RayGen table indices, or nil. */
	id<MTLBuffer> getRaygenTelemetryMTLBuffer() const { return _raygenTelemetrySlot ? _raygenTelemetrySlot->mtlBuffer : nil; }

	/** Lock-free poll of GPU heavy-RayGen telemetry; asynchronously persists newly observed bits to the device/Darwin store. */
	void pollAndPersistRaygenTelemetry();

	/** Returns whether this pipeline retains cold state for lazy sampler-lowering twin compilation. */
	bool hasLazySamplerLoweringTwin() const { return _samplerLowering != nullptr; }

	/** Returns whether this pipeline may execute with sampler lowering enabled. */
	bool usesSamplerLowering() const { return _primaryLoweringMask != 0 || _samplerLowering != nullptr; }

	/** Returns the bitmask of mutable dynamic samplers in `setIndex` statically used with lod-bias lowering. */
	uint64_t getUsedMutableLodBiasMask(uint32_t setIndex) const;

	/** Returns the bitmask of mutable dynamic samplers in `setIndex` statically used with reduction lowering. */
	uint64_t getUsedMutableReductionMask(uint32_t setIndex) const;

	/** Returns the MVKSamplerLoweringBits mask baked into the primary RT PSO at creation time. */
	uint8_t getPrimaryLoweringMask() const { return _primaryLoweringMask; }

	/** Returns whether the primary RT pipeline references the dynamic `samplerRecords` buffer. */
	bool primaryNeedsSamplerRecordsBuffer() const { return _primaryNeedsSamplerRecordsBuffer; }

	/** Resolves and lazily compiles (if needed) the requested twin slot for live dynamic sampler state. */
	MVKSamplerLoweringSlot resolveSamplerLoweringSlot(const MVKDynamicSamplerLoweringReq& dynReq,
													  id<MTLComputePipelineState>* outPSO,
													  id<MTLVisibleFunctionTable>* outVFT,
													  bool* outNeedsSamplerRecordsBuffer,
													  MVKArrayRef<const MVKRTFnHandlePair>* outHandlePairs);

	/** Returns the resources used by the pipeline stages (union across all stages). */
	const MVKPipelineStageResourceInfo& getStageResources() const { return _stageResources; }

	/** Returns whether any stage in this pipeline consumes dynamic-offset buffers. */
	bool needsDynamicOffsetBuffer() const { return _stageResources.implicitBuffers.needed.has(MVKImplicitBuffer::DynamicOffset); }

	/** Returns whether this pipeline is a VK_PIPELINE_CREATE_LIBRARY_BIT_KHR library. */
	bool isLibrary() const { return _isLibrary; }

	/** Returns whether this pipeline traverses hardware intersection_function_buffer handles (has traversal-time stages and not software traversal). */
	bool usesIntersectionFunctionBuffer() const { return _usesIntersectionFunctionBuffer; }

	/** Returns whether this pipeline uses Case A zero-copy plain triangle Pass 1 + SBT+0 procedural Pass 2 (hasIsectStage && !hasAnyHitStage). */
	bool usesPlainTrianglePass() const { return _rtPlainTrianglePass; }

	/** Returns whether this pipeline uses Case B dual-kind hardware IFB traversal (hasIsectStage && hasAnyHitStage). */
	bool usesDualKindHardwareIFB() const { return _rtDualKindHardware; }

	/** Returns whether the Apple10 IFB mask-64 test knob was latched active when this pipeline was created. */
#if MVK_ENABLE_TEST_KNOBS
	bool usesApple10IFBMask64() const { return _rtTestApple10IFBMask64; }
#else
	constexpr bool usesApple10IFBMask64() const { return false; }
#endif

	/**
	 * The code hashes of this pipeline's raygen stage modules, one per DISTINCT raygen stage, in
	 * stage order — the key MVK_CONFIG_SHADER_DUMP_DIR names an RT stage file by (shader-<hash>).
	 * For the long-command-buffer journal's X.r line: a launch cannot say which raygen the shader
	 * binding table will pick on the GPU, but it can say which ones it could be.
	 */
	const MVKSmallVector<uint64_t, 2>& getRaygenShaderHashes() const { return _raygenShaderHashes; }

	/** The number of shader stages linked into this pipeline, libraries included. */
	uint32_t getStageCount() const { return _stageCount; }

	/** Constructs an instance for the device and parent (which may be NULL). */
	MVKRayTracingPipeline(MVKDevice* device,
						  MVKPipelineCache* pipelineCache,
						  MVKPipeline* parent,
						  const VkRayTracingPipelineCreateInfoKHR* pCreateInfo);

	~MVKRayTracingPipeline() override;

protected:
	void initRTStageConversionConfig(mvk::SPIRVToMSLConversionConfiguration& shaderConfig,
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
									 const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeLodBiasMaskPerSet = nullptr,
									 const std::array<uint64_t, kMVKMaxDescriptorSetCount>* activeReductionMaskPerSet = nullptr);

	bool compileStages(const VkRayTracingPipelineCreateInfoKHR* pCreateInfo,
					   const MVKSmallVector<uint32_t, 8>& stageTableIndex,
					   const MVKSmallVector<uint32_t, 8>& stageCanonical,
					   const MVKSmallVector<uint32_t, 8>& stageTraceCalls,
					   uint32_t visibleFnCnt);

	id<MTLComputePipelineState> compilePrimaryRTComputePipeline(MTLComputePipelineDescriptor* plDesc,
																bool hasDirectMSLLibrary);
	id<MTLComputePipelineState> compileLazyTwinRTComputePipeline(MVKVulkanAPIDeviceObject* owner,
																 MTLComputePipelineDescriptor* plDesc);

	/**
	 * A library pipeline's retained copy of one shader stage. The create-info's
	 * pointer members point into the owning struct's storage, so the containing
	 * vector must never be resized after retainLibraryContent() populates it.
	 */
	struct MVKRetainedRTStage {
		VkPipelineShaderStageCreateInfo stageCI;
		MVKShaderModule* module = nullptr;     // retained (or owned when built from an inline module chain)
		bool ownsModule = false;
		bool retainedForLib = false;
		std::string name;
		VkSpecializationInfo specInfo = {};
		std::vector<VkSpecializationMapEntry> specEntries;
		std::vector<char> specData;
	};

	void retainLibraryContent(const VkRayTracingPipelineCreateInfoKHR* pCreateInfo);

	MVKSmallVector<MVKRayTracingShaderGroupHandle, 8> _groupHandles;
	MVKSmallVector<MVKShaderModule*, 8> _ownedModules;
	std::vector<MVKRetainedRTStage> _libStages;
	std::vector<VkRayTracingShaderGroupCreateInfoKHR> _libGroups;
	bool _isLibrary = false;
	MVKSmallVector<uint64_t, 2> _raygenShaderHashes;
	uint32_t _stageCount = 0;
	MVKPipelineStageResourceInfo _stageResources = {};
	id<MTLComputePipelineState> _mtlPipelineState = nil;
	id<MTLVisibleFunctionTable> _visibleFunctionTable = nil;
	std::shared_ptr<MVKRTRaygenTelemetrySlot> _raygenTelemetrySlot;
	std::atomic<uint64_t> _persistedTelemetryMask{0};
	uint32_t _maxPipelineRayPayloadSize = 0;
	/**
	 * Ray tracing: the largest HitAttributeKHR declaration in this pipeline, the
	 * companion of _maxPipelineRayPayloadSize above. Both size a field of the ray_data traversal
	 * record, whose size is the cost of a trace close to linearly (notes,
	 * earlier).
	 *
	 * ⚠ ZERO MEANS UNKNOWN, NOT "NONE", for both of them — which is why the flag below exists
	 * rather than a `== 0` test. A pipeline may legitimately declare a payload or an attribute of
	 * size 0 bytes, and a scan that THREW also answers 0; either read as "none" would size the
	 * record below what a trace writes into it. Unknown keeps the legacy capacities (64 and 32),
	 * which can only over-provision.
	 */
	uint32_t _maxPipelineRayHitAttributeSize = 0;
	/**
	 * this pipeline's any-hit or intersection stage reaches a ray query, so
	 * Metal cannot run those stages as intersection functions at all . They become
	 * ordinary [[visible]] stage functions in the VISIBLE function table and OpTraceRayKHR
	 * walks an intersection_query loop that calls them per candidate.
	 *
	 * ⚠ Decided BEFORE function-table slots are assigned, because it changes which table
	 * fnIndex[1] and fnIndex[2] of every hit group's handle index.
	 *
	 * ⚠ FALSE for every pipeline that works today: the stages this is true for cannot be
	 * compiled into a pipeline at all without it.
	 */
	bool _rtSoftwareTraversal = false;
	bool _usesIntersectionFunctionBuffer = false;
	bool _rtPlainTrianglePass = false;
	bool _rtDualKindHardware = false;
#if MVK_ENABLE_TEST_KNOBS
	bool _rtTestApple10IFBMask64 = false;
#endif
	bool _anyRaygenTrace = false;
	bool _anyNonRaygenTrace = false;
	bool _anyCallableTrace = false;
	bool _anyStageReachesCallable = false;
	bool _anyCallableReachesCallable = false;
	bool _rtHasClosestHitStage = true;
	bool _rtNeedsWorldSpaceData = true;
	uint32_t _totalRaygenTraceCalls = 0;
	uint32_t _nonSkipChitRaygenTraceCalls = 0;
	uint32_t _totalCallableCalls = 0;
	uint32_t _raygenCallableCalls = 0;
	uint32_t _chitCallableCalls = 0;
	uint32_t _missCallableCalls = 0;
	uint8_t _primaryLoweringMask = 0;
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryLodBiasMask = {};
	std::array<uint64_t, kMVKMaxDescriptorSetCount> _primaryReductionMask = {};
	bool _primaryNeedsSamplerRecordsBuffer = false;
	std::unique_ptr<MVKRayTracingSamplerLoweringState> _samplerLowering;
};


#pragma mark -
#pragma mark MVKPipelineCache

/**
 * Reference-counted gate synchronizing unlocked MTLBinaryArchive lookups/mutations
 * (shared reader lock for read-only FailOnBinaryArchiveMiss probes, exclusive writer lock for
 * add*PipelineFunctionsWithDescriptor: and serializeToURL:) on an MVKPipelineCache's
 * general MTLBinaryArchive, and keeping any rehydrated archive's backing temp file
 * alive until the cache and every unlocked snapshot have released the archive.
 */
struct MVKBinaryArchiveGate {
	// Reader/writer lock synchronizing Metal MTLBinaryArchive accesses strictly outside
	// MVKPipelineCache::_shaderCacheLock:
	// - shared reader lock for read-only FailOnBinaryArchiveMiss probes (no device-level ObjC monitor).
	// - exclusive writer lock for mutations (add*PipelineFunctionsWithDescriptor: and serializeToURL:).
	MVKSharedMutex ioLock;
	NSURL* tempURL = nil;	// retained; removed and released when the last holder drops
	// Monotonic generation incremented under exclusive ioLock after every successful
	// add*PipelineFunctionsWithDescriptor: (and on rehydration) so serializeToURL: under
	// exclusive ioLock records the exact serialized generation without double-serialization races.
	std::atomic<uint64_t> addGeneration{0};
	// True iff this gate's MTLBinaryArchive was rehydrated from initialData in readData().
	// Gates beginAsync* FailOnBinaryArchiveMiss pre-probes so fresh cold caches pay 0
	// guaranteed-miss probes while rehydrated caches still deliver immediate archive hits.
	std::atomic<bool> wasRehydrated{false};
	// Last addGeneration successfully written by serializeToURL: (updated under exclusive ioLock).
	std::atomic<uint64_t> serializedGeneration{0};
	// Set by ~MVKPipelineCache() before it drains its archive-add queue, so post-compile adds still
	// queued for a condemned cache skip their Metal archive work (their retains are still released).
	std::atomic<bool> shuttingDown{false};
	// Incremented on the REQUESTING thread whenever a post-compile archive add is queued, applied or
	// run inline, so a size poll can tell whether new GPU binaries were requested since the previous
	// poll without waiting for asynchronous adds to land (addGeneration moves at completion time).
	std::atomic<uint64_t> enqueueGeneration{0};
	// mvkGetTimestamp() of the most recent archive add request or cache dirtying.
	std::atomic<uint64_t> lastActivityTimestamp{0};
	// enqueueGeneration observed by the previous vkGetPipelineCacheData size poll
	// (read and written only under MVKPipelineCache::_shaderCacheLock).
	uint64_t lastPollEnqueueGen = 0;

	~MVKBinaryArchiveGate();
};

/** Isolated storage domain within the device persistent Metal binary archive cache. */
enum class MVKPersistDomain : uint8_t {
	General = 0,
	RT      = 1,
};

/** Bitmask identifying which binary archive layer served a pipeline state hit. */
enum MVKBinaryArchiveHitMask : uint32_t {
	kMVKArchiveHitNone   = 0,
	kMVKArchiveHitApp    = 1u << 0,	// Hit in app VkPipelineCache archive
	kMVKArchiveHitDevice = 1u << 1,	// Hit in device persistent binary archive cache
};

/**
 * Unlocked snapshot of an MVKPipelineCache's general MTLBinaryArchive.
 * Destroy or call release() strictly outside MVKPipelineCache / MVKLivePipelineCacheHandle locks.
 */
struct MVKBinaryArchiveSnapshot {
	std::shared_ptr<MVKBinaryArchiveGate> gate;
	id<MTLBinaryArchive> archive = nil;	// +1 retained
	bool hasContent = false;

	MVKBinaryArchiveSnapshot() = default;
	MVKBinaryArchiveSnapshot(const MVKBinaryArchiveSnapshot&) = delete;
	MVKBinaryArchiveSnapshot& operator=(const MVKBinaryArchiveSnapshot&) = delete;
	MVKBinaryArchiveSnapshot(MVKBinaryArchiveSnapshot&& other) noexcept
		: gate(std::move(other.gate)), archive(other.archive), hasContent(other.hasContent) {
		other.archive = nil;
		other.hasContent = false;
	}
	MVKBinaryArchiveSnapshot& operator=(MVKBinaryArchiveSnapshot&& other) noexcept {
		if (this != &other) {
			release();
			gate = std::move(other.gate);
			archive = other.archive;
			hasContent = other.hasContent;
			other.archive = nil;
			other.hasContent = false;
		}
		return *this;
	}
	~MVKBinaryArchiveSnapshot() { release(); }

	void release() {
		if (archive) {
			[archive release];
			archive = nil;
		}
		gate.reset();
		hasContent = false;
	}

	explicit operator bool() const { return archive != nil && gate != nullptr; }
};

/**
 * Aggregates the optional application VkPipelineCache snapshot and device persistent
 * binary archive cache participating in a pipeline compilation lookup.
 */
struct MVKBinaryArchiveLookupSet {
	MVKBinaryArchiveSnapshot appSnap;
	MVKPipelineCache* appRTCache = nullptr;
	MVKPersistentBinaryArchiveCache* devCache = nullptr;
	MVKPersistDomain domain = MVKPersistDomain::General;
	bool failOnCompileRequired = false;
	bool directMSLLibraryWithoutAppCache = false;
};

/** Represents a Vulkan pipeline cache. */
class MVKPipelineCache : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PIPELINE_CACHE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_CACHE_EXT; }

	/** 
	 * If pData is not null, serializes at most pDataSize bytes of the contents of the cache into that
	 * memory location, and returns the number of bytes serialized in pDataSize. If pData is null,
	 * returns the number of bytes required to serialize the contents of this pipeline cache.
	 */
	VkResult writeData(size_t* pDataSize, void* pData);

	/**
	 * Return a shader library for the shader conversion configuration, from the
	 * pipeline's pipeline cache, or compiled from source in the shader module.
	 */
	MVKShaderLibrary* getShaderLibrary(mvk::SPIRVToMSLConversionConfiguration* pContext,
									   MVKShaderModule* shaderModule,
									   MVKPipeline* pipeline,
									   VkPipelineCreationFeedback* pShaderFeedback = nullptr,
									   uint64_t startTime = 0,
									   MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
									   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);

	/**
	 * Return a monolithic ray-tracing scheduler function compiled from the merged
	 * stage conversion configuration, looked up and cached under `monolithicKey`.
	 */
	MVKMTLFunction getMonolithicRTFunction(MVKShaderModuleKey monolithicKey,
										   mvk::SPIRVToMSLConversionConfiguration* pContext,
										   const std::function<bool(mvk::SPIRVToMSLConversionResult&)>& buildMSL,
										   MVKPipeline* pipeline,
										   VkPipelineCreationFeedback* pShaderFeedback = nullptr,
										   uint64_t startTime = 0,
										   std::string* pOutCachedMSL = nullptr);

	/** Merges the contents of the specified number of pipeline caches into this cache. */
	VkResult mergePipelineCaches(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches);

	/**
	 * Returns whether the app has promised to externally synchronize all access to this
	 * cache (VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT). MoltenVK must not
	 * internally parallelize creation work through such a cache.
	 */
	bool isExternallySynchronized() { return _isExternallySynchronized; }

	/**
	 * Adds the pipeline described by plDesc to this cache's Metal binary archive
	 * (creating the archive on first use), then attaches the archive to plDesc so the
	 * subsequent PSO creation reuses the archived GPU binary instead of re-compiling.
	 * The archive round-trips vkGetPipelineCacheData, so rehydrated caches skip the
	 * GPU-binary work across processes.
	 */
	void applyMTLBinaryArchive(MTLComputePipelineDescriptor* plDesc);

	/** As above, for render pipeline descriptors. */
	void applyMTLBinaryArchive(MTLRenderPipelineDescriptor* plDesc);

	/** As above, for object/mesh render pipeline descriptors (the GS->mesh emulation path). */
	void applyMTLBinaryArchive(MTLMeshRenderPipelineDescriptor* plDesc);

	/**
	 * Snapshots this cache's general MTLBinaryArchive and its reader/writer gate in < 1 us under
	 * _shaderCacheLock (no XPC compile under the lock). Any creation warning is deferred into
	 * `deferredDiag`. Returns an empty snapshot when binary archives are disabled or Metal capture
	 * is active.
	 */
	MVKBinaryArchiveSnapshot snapshotMTLBinaryArchive(MVKDeferredCompileDiagnostics& deferredDiag,
													  MVKVulkanAPIDeviceObject* warningTarget = nullptr) MVK_EXCLUDES(_shaderCacheLock);

	/**
	 * Records in < 1 us under _shaderCacheLock whether any unlocked add* landed past
	 * `_mtlBinaryArchiveSerializedGen` (reconciling concurrent serializations and await timeouts),
	 * marking the cache dirty and arming serialization only when unserialized adds remain.
	 */
	void commitMTLBinaryArchiveAdd() MVK_EXCLUDES(_shaderCacheLock);

	/**
	 * Dispatches a post-compile MTLBinaryArchive add* asynchronously onto this cache's
	 * serial overcommit `_archiveAddQueue` when the cache is NOT externally synchronized
	 * (Branch B). Returns false when the caller must run inline (EXTERNALLY_SYNCHRONIZED,
	 * fault-injection knob, or descriptor copy failure). Never blocks and acquires zero locks.
	 */
	bool tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
								   MTLMeshRenderPipelineDescriptor* desc,
								   const MVKBinaryArchiveSnapshot& snap);

	/** As above, for compute pipeline descriptors. */
	bool tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
								   MTLComputePipelineDescriptor* desc,
								   const MVKBinaryArchiveSnapshot& snap);

	/** As above, for plain-raster render pipeline descriptors. */
	bool tryEnqueueArchiveAddAsync(id<MTLDevice> mtlDev,
								   MTLRenderPipelineDescriptor* desc,
								   const MVKBinaryArchiveSnapshot& snap);

	/**
	 * Drains all pending asynchronous `_archiveAddQueue` insertions before serialization,
	 * merge, or teardown. Must be called strictly outside `_shaderCacheLock`.
	 */
	void drainArchiveAddQueue() MVK_EXCLUDES(_shaderCacheLock);

	/**
	 * As above, for the RT linked scheduler PSO — kept in its OWN archive (serialized as
	 * its own cache entry) so that a general-archive member Metal's archiver cannot pack
	 * can never poison the all-or-nothing serialize of the RT GPU binaries, the costliest
	 * content the cache carries (macOS 26.5.2 produced exactly such members;
	 * item 12).
	 */
	void applyMTLBinaryArchiveRT(MTLComputePipelineDescriptor* plDesc);

	/** Returns whether this cache's RT MTLBinaryArchive already contains rehydrated or added content. */
	bool hasRTBinaryArchiveContent() MVK_EXCLUDES(_shaderCacheLock);

	/**
	 * Probes this cache's RT MTLBinaryArchive via MTLPipelineOptionFailOnBinaryArchiveMiss
	 * when RT content is present, returning a +1 retained MTLComputePipelineState on hit or
	 * nil on miss, and always resetting `plDesc.binaryArchives = nil`.
	 */
	id<MTLComputePipelineState> probeMTLBinaryArchiveRTHit(MTLComputePipelineDescriptor* plDesc) MVK_EXCLUDES(_shaderCacheLock);

	/** Returns the live thread-safe handle to this cache (null if created EXTERNALLY_SYNCHRONIZED). */
	std::shared_ptr<MVKLivePipelineCacheHandle> getLiveHandle() const { return _liveHandle; }

	/** Detaches `_liveHandle` under its exclusive lock prior to destruction. */
	void detachLiveHandle();

	/** Returns the warm per-pipeline C13 lod-bias bitmask per descriptor set if recorded in this cache. */
	bool getPipelineLodBiasMask(uint64_t pipelineKey, std::array<uint64_t, kMVKMaxDescriptorSetCount>& outMask);

	/** Records the active C13 lod-bias bitmask per descriptor set compiled for `pipelineKey`. */
	void recordPipelineLodBiasMask(uint64_t pipelineKey, const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask);

	/** Returns the warm per-pipeline C14 reduction bitmask per descriptor set if recorded in this cache. */
	bool getPipelineReductionMask(uint64_t pipelineKey, std::array<uint64_t, kMVKMaxDescriptorSetCount>& outMask);

	/** Records the active C14 reduction bitmask per descriptor set compiled for `pipelineKey`. */
	void recordPipelineReductionMask(uint64_t pipelineKey, const std::array<uint64_t, kMVKMaxDescriptorSetCount>& mask);

	/** Returns the warm observed heavy-RayGen stage-table bitmask for `pipelineKey` if recorded. */
	bool getPipelineActive2DRaygenMask(uint64_t pipelineKey, uint64_t& outMask);

	/** Registers a live RT pipeline's GPU telemetry slot for harvesting on serialization/merge/lookup. */
	void registerRTRaygenTelemetrySlot(const std::shared_ptr<MVKRTRaygenTelemetrySlot>& slot);

	/** Acquires the pipeline cache lock and clears cached serialization size. */
	void markDirtySynchronized() MVK_EXCLUDES(_shaderCacheLock);

#pragma mark Construction

	/** Constructs an instance for the specified device. */
	MVKPipelineCache(MVKDevice* device, const VkPipelineCacheCreateInfo* pCreateInfo);

	~MVKPipelineCache() override;

protected:
	void propagateDebugName() override {}
	MVKShaderLibraryCache* getShaderLibraryCache(MVKShaderModuleKey smKey);
	void readData(const VkPipelineCacheCreateInfo* pCreateInfo);
	void writeData(std::ostream& outstream, bool isCounting = false);
	MVKShaderLibrary* getShaderLibraryImpl(mvk::SPIRVToMSLConversionConfiguration* pContext,
										   MVKShaderModule* shaderModule,
										   MVKPipeline* pipeline,
										   VkPipelineCreationFeedback* pShaderFeedback,
										   uint64_t startTime,
										   MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
										   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);
	void ensureDataSizeImpl(bool allowArchiveRefresh = true);	// the ONE place a counting pass happens; see writeDataImpl()
	VkResult writeDataImpl(size_t* pDataSize, void* pData,
	                       MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4>& retiredSlots,
	                       bool allowArchiveRefresh = true);
	bool allowArchiveRefreshLocked(const void* pData);
	VkResult mergePipelineCachesImpl(uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches);
	id<MTLBinaryArchive> getMTLBinaryArchive(std::string& outWarning);
	id<MTLBinaryArchive> getMTLBinaryArchiveRT(std::string& outWarning);
	void applyMTLBinaryArchiveImpl(MTLComputePipelineDescriptor* plDesc, std::string& outWarning);
	void applyMTLBinaryArchiveImpl(MTLRenderPipelineDescriptor* plDesc, std::string& outWarning);
	void applyMTLBinaryArchiveImpl(MTLMeshRenderPipelineDescriptor* plDesc, std::string& outWarning);
	void applyMTLBinaryArchiveRTImpl(MTLComputePipelineDescriptor* plDesc, std::string& outWarning);
	std::string serializeMTLBinaryArchive(id<MTLBinaryArchive> mtlBinArch, bool hasContent, uint64_t* pOutSerializedGen = nullptr);
	bool rehydrateMTLBinaryArchive(id<MTLBinaryArchive>& mtlBinArch, NSURL*& tempURL, const std::string& archiveData);
	void recordAsyncArchiveWarning(std::string&& warning) MVK_EXCLUDES(_archiveWarningLock);
	std::string takeAsyncArchiveWarning() MVK_EXCLUDES(_archiveWarningLock);
	void markDirty();
	void harvestRTRaygenTelemetryImpl(MVKSmallVector<std::shared_ptr<MVKRTRaygenTelemetrySlot>, 4>& outRetiredSlots);

	std::unordered_map<MVKShaderModuleKey, MVKShaderLibraryCache*> _shaderCache;
	std::unordered_map<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>> _pipelineSamplerLodBiasMasks;
	std::unordered_map<uint64_t, std::array<uint64_t, kMVKMaxDescriptorSetCount>> _pipelineSamplerReductionMasks;
	std::unordered_map<uint64_t, uint64_t> _pipelineActive2DRaygenMasks;
	std::vector<std::shared_ptr<MVKRTRaygenTelemetrySlot>> _rtRaygenTelemetrySlots;
	std::shared_ptr<MVKLivePipelineCacheHandle> _liveHandle;
	size_t _dataSize = 0;
	std::mutex _shaderCacheLock;
	dispatch_queue_t _archiveAddQueue = nil;	// serial overcommit queue for async post-compile add* (null when EXTERNALLY_SYNCHRONIZED)
	std::mutex _archiveWarningLock MVK_ACQUIRED_AFTER(_shaderCacheLock);
	std::string _deferredAsyncArchiveWarning MVK_GUARDED_BY(_archiveWarningLock);
	std::shared_ptr<MVKBinaryArchiveGate> _binaryArchiveGate;	// owns ioLock + rehydrated general archive tempURL
	id<MTLBinaryArchive> _mtlBinaryArchive = nil;		// render/mesh/compute PSOs
	id<MTLBinaryArchive> _mtlBinaryArchiveRT = nil;		// RT linked scheduler PSOs only
	NSURL* _mtlBinaryArchiveRTTempURL = nil;			// backing file of a rehydrated RT archive; must outlive it
	std::string _mtlBinaryArchiveData;			// last GOOD serialization; memoized across markDirty()
	std::string _mtlBinaryArchiveRTData;		// because Metal serializes an archive once per add
	bool _mtlBinaryArchiveHasContent = false;	// accepted an add or rehydrated; empty archives
	bool _mtlBinaryArchiveRTHasContent = false;	// are never serialized (Metal errors on them)
	bool _mtlBinaryArchiveChanged = false;		// an add/rehydrate landed since the last snapshot,
	bool _mtlBinaryArchiveRTChanged = false;	// so the next counting pass must re-serialize
	uint64_t _mtlBinaryArchiveSerializedGen = 0;	// last MVKBinaryArchiveGate::addGeneration serialized into _mtlBinaryArchiveData
	// serializeMTLBinaryArchive runs three frames below writeData(size_t*, void*)'s
	// _shaderCacheLock and CANNOT be moved out of it (see the comment on serialization budget in
	// writeData(ostream&, bool) — the counting pass's snapshot must be installed atomically with
	// the count it produced). Its failure WARNING can be, and must be: reportWarning() broadcasts
	// to app-supplied VkDebugUtilsMessenger callbacks, i.e. arbitrary app code, under a lock
	// vkGetPipelineCacheData/vkMergePipelineCaches also take. Written under the lock, drained and
	// reported by writeData(size_t*, void*) after the scope ends.
	std::string _deferredArchiveWarning;
	// Base-library non-macro FC keys frozen during writeData(isCounting=true) and cleared on markDirty().
	// Macro-specialized child libraries (_specializationVariants) remain in-memory / vkMergePipelineCaches-only.
	struct MVKSpecializedFunctionKeySnapshot {
		uint32_t libraryOrdinal = 0;
		std::vector<std::string> keys;
	};
	std::vector<MVKSpecializedFunctionKeySnapshot> _specializedFunctionKeysSnapshot;
	bool _isExternallySynchronized = false;
	bool _isMergeInternallySynchronized = false;
	// Size-poll coalescing state (guarded by _shaderCacheLock); see writeData(size_t*, void*).
	bool _hasUnconsumedSizePoll = false;			// a size poll answered since the last write
	bool _dataSizeDeferredArchiveRefresh = false;	// _dataSize was counted against the memoized archive snapshots
};


#pragma mark -
#pragma mark MVKRenderPipelineCompiler

/**
 * Creates a MTLRenderPipelineState from a descriptor.
 *
 * Instances of this class are one-shot, and can only be used for a single pipeline compilation.
 */
class MVKRenderPipelineCompiler : public MVKMetalCompiler {

public:

	/**
	 * Returns a new (retained) MTLRenderPipelineState object compiled from the descriptor.
	 *
	 * If the Metal pipeline compiler does not return within MVKConfiguration::metalCompileTimeout
	 * nanoseconds, an error will be generated and logged, and nil will be returned.
	 */
	id<MTLRenderPipelineState> newMTLRenderPipelineState(MTLRenderPipelineDescriptor* mtlRPLDesc,
														 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr,
														 const MVKBinaryArchiveLookupSet* pLookup = nullptr,
														 uint32_t* pOutHitMask = nullptr,
														 uint64_t* pOutDevSnapEpoch = nullptr,
														 MVKPipelineCache* pColdMissAppCache = nullptr);

	/**
	 * As above, but compiled from an object/mesh render pipeline descriptor
	 * (the GS->mesh geometry-shader emulation path). Same one-shot contract.
	 */
	id<MTLRenderPipelineState> newMTLRenderPipelineState(MTLMeshRenderPipelineDescriptor* mtlRPLDesc,
														 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr,
														 const MVKBinaryArchiveLookupSet* pLookup = nullptr,
														 uint32_t* pOutHitMask = nullptr,
														 uint64_t* pOutDevSnapEpoch = nullptr,
														 MVKPipelineCache* pColdMissAppCache = nullptr,
														 bool suppressOccupancyObs = false);

	/**
	 * Begins an asynchronous mesh render pipeline compilation (with optional app and device
	 * binary archive lookup) on an overcommit compile-init queue without blocking the caller.
	 * Must be paired with awaitMTLRenderPipelineState() and destroy().
	 */
	void beginAsyncMTLRenderPipelineState(MTLMeshRenderPipelineDescriptor* mtlRPLDesc,
										  const MVKBinaryArchiveLookupSet* pLookup = nullptr,
										  bool suppressOccupancyObs = false,
										  uint64_t* pOutDevSnapEpoch = nullptr,
										  bool parallelAppProbe = false);

	/**
	 * Begins an asynchronous plain-raster render pipeline compilation (with optional app and
	 * device binary archive lookup) on an overcommit compile-init queue without blocking the caller.
	 * Must be paired with awaitMTLRenderPipelineState() and destroy().
	 */
	void beginAsyncMTLRenderPipelineState(MTLRenderPipelineDescriptor* mtlRPLDesc,
										  const MVKBinaryArchiveLookupSet* pLookup = nullptr,
										  bool suppressOccupancyObs = false,
										  uint64_t* pOutDevSnapEpoch = nullptr,
										  bool parallelAppProbe = false);

	/**
	 * Awaits a render pipeline compilation initiated by beginAsyncMTLRenderPipelineState().
	 * Buffers all errors and observation lines into `deferredDiag` strictly without I/O under locks.
	 * Sets `*pOutBinaryArchiveHitMask` to the MVKBinaryArchiveHitMask bitmask indicating which
	 * binary archive layer served the PSO via MTLPipelineOptionFailOnBinaryArchiveMiss.
	 */
	id<MTLRenderPipelineState> awaitMTLRenderPipelineState(MVKDeferredCompileDiagnostics& deferredDiag,
														   uint32_t* pOutBinaryArchiveHitMask = nullptr,
														   uint64_t* pOutDevSnapEpoch = nullptr);


#pragma mark Construction

	MVKRenderPipelineCompiler(MVKVulkanAPIDeviceObject* owner) : MVKMetalCompiler(owner) {
		_compilerType = "Render pipeline";
		_pPerformanceTracker = &getPerformanceStats().shaderCompilation.pipelineCompile;
	}

	~MVKRenderPipelineCompiler() override;

protected:
	bool compileComplete(id<MTLRenderPipelineState> pipelineState, NSError *error);

	id<MTLRenderPipelineState> _mtlRenderPipelineState = nil;
	MTLMeshRenderPipelineDescriptor* _asyncMeshDescCopy = nil;	// retained until ~MVKRenderPipelineCompiler()
	MTLRenderPipelineDescriptor* _asyncRenderDescCopy = nil;	// retained until ~MVKRenderPipelineCompiler()
	bool _asyncSuppressOccupancyObs = false;
	uint32_t _asyncBinaryArchiveHitMask = kMVKArchiveHitNone;
	bool _asyncNeedsDevHydrateRetry = false;
	MVKPersistentBinaryArchiveCache* _asyncPendingDevCache = nullptr;	// non-owning; API-thread only
	MVKPersistDomain _asyncPendingDomain = MVKPersistDomain::General;
	bool _asyncPendingDirectMSLNoApp = false;
};


#pragma mark -
#pragma mark MVKComputePipelineCompiler

/**
 * Creates a MTLComputePipelineState from a MTLFunction.
 *
 * Instances of this class are one-shot, and can only be used for a single pipeline compilation.
 */
class MVKComputePipelineCompiler : public MVKMetalCompiler {

public:

	/**
	 * Returns a new (retained) MTLComputePipelineState object compiled from the MTLComputePipelineDescriptor.
	 *
	 * If the Metal pipeline compiler does not return within MVKConfiguration::metalCompileTimeout
	 * nanoseconds, an error will be generated and logged, and nil will be returned.
	 */
	id<MTLComputePipelineState> newMTLComputePipelineState(MTLComputePipelineDescriptor* plDesc,
														   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr,
														   const MVKBinaryArchiveLookupSet* pLookup = nullptr,
														   uint32_t* pOutHitMask = nullptr,
														   uint64_t* pOutDevSnapEpoch = nullptr,
														   MVKPipelineCache* pColdMissAppCache = nullptr,
														   bool coldMissUseRTAppArchive = false);

	/**
	 * Initiates an asynchronous compute pipeline compilation on getMVKCompileInitQueue()
	 * without blocking the caller, probing optional app and device binary archives via
	 * FailOnBinaryArchiveMiss first. Must be paired with awaitMTLComputePipelineState().
	 */
	void beginAsyncMTLComputePipelineState(MTLComputePipelineDescriptor* plDesc,
										   const MVKBinaryArchiveLookupSet* pLookup = nullptr,
										   uint64_t* pOutDevSnapEpoch = nullptr,
										   bool parallelAppProbe = false);

	/**
	 * Awaits a compute pipeline compilation initiated by beginAsyncMTLComputePipelineState().
	 * Buffers compile/width/occupancy observations and errors into `deferredDiag`.
	 */
	id<MTLComputePipelineState> awaitMTLComputePipelineState(MVKDeferredCompileDiagnostics& deferredDiag,
															 uint32_t* pOutBinaryArchiveHitMask = nullptr,
															 uint64_t* pOutDevSnapEpoch = nullptr);


#pragma mark Construction

	MVKComputePipelineCompiler(MVKVulkanAPIDeviceObject* owner, const char* compilerType = nullptr) : MVKMetalCompiler(owner) {
		_compilerType = compilerType ? compilerType : "Compute pipeline";
		_pPerformanceTracker = &getPerformanceStats().shaderCompilation.pipelineCompile;
	}

	~MVKComputePipelineCompiler() override;

protected:
	bool compileComplete(id<MTLComputePipelineState> pipelineState, NSError *error);

	id<MTLComputePipelineState> _mtlComputePipelineState = nil;
	MTLComputePipelineDescriptor* _asyncComputeDescCopy = nil;
	uint32_t _asyncBinaryArchiveHitMask = kMVKArchiveHitNone;
	bool _asyncNeedsDevHydrateRetry = false;
	MVKPersistentBinaryArchiveCache* _asyncPendingDevCache = nullptr;	// non-owning; API-thread only
	MVKPersistDomain _asyncPendingDomain = MVKPersistDomain::General;
	bool _asyncPendingDirectMSLNoApp = false;
};


#pragma mark -
#pragma mark Support functions

/** Validate the definitions of the Cereal Archives. */
void mvkValidateCeralArchiveDefinitions();

/** Returns whether integer subgroup add-reduce/exclusive-scan lowers to an explicit active-lane fold. */
bool mvkGetSafeSubgroupReduce();

/** Returns whether a barrier/fence separator is emitted after mask-reading subgroup operations. */
bool mvkGetSubgroupOpBarrier();
