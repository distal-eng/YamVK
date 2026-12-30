/*
 * MVKCommandEncoderState.h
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

#include "MVKMTLResourceBindings.h"
#include "MVKCommandResourceFactory.h"
#include "MVKDevice.h"
#include "MVKPipeline.h"
#include "MVKSmallVector.h"
#include "MVKBitArray.h"
#include "MVKPointerGenTable.h"
#include <objc/message.h>

class MVKCommandEncoder;
class MVKGraphicsPipeline;
class MVKDescriptorSet;
class MVKOcclusionQueryPool;
class MVKMTLBufferAllocation;

struct MVKShaderImplicitRezBinding;

enum class MVKMetalGraphicsStage {
	Vertex,
	Fragment,
	Mesh,		/**< The mesh stage of an emulated geometry pipeline (Emulated geometry shader) or an app mesh shader. */
	Object,		/**< The object stage of an app VK_EXT_mesh_shader task shader (VK_EXT_mesh_shader). */
	Count
};

#pragma mark - Dynamic Resource Binders

/** Provides dynamic dispatch for binding resources to an encoder. */
struct MVKResourceBinder {
	typedef void (*UseResource)(id<MTLCommandEncoder> encoder, id<MTLResource> resource, MTLResourceUsage usage, MVKResourceUsageStages stages, bool supportsMeshStages);
	SEL _setBytes;
	SEL _setBuffer;
	SEL _setOffset;
	SEL _setTexture;
	SEL _setSampler;
	UseResource useResource;
	template <typename T> static MVKResourceBinder Create() {
		return { T::selSetBytes(), T::selSetBuffer(), T::selSetOffset(), T::selSetTexture(), T::selSetSampler(), T::useResource() };
	}
	void setBytes(id<MTLCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, const void*, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setBytes, bytes, length, index);
	}
	void setBuffer(id<MTLCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setBuffer, buffer, offset, index);
	}
	void setBufferOffset(id<MTLCommandEncoder> encoder, NSUInteger offset, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setOffset, offset, index);
	}
	void setTexture(id<MTLCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, id<MTLTexture>, NSUInteger)>(objc_msgSend)(encoder, _setTexture, texture, index);
	}
	void setSampler(id<MTLCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, id<MTLSamplerState>, NSUInteger)>(objc_msgSend)(encoder, _setSampler, sampler, index);
	}
	// inline-header layout: a directly bound acceleration structure is its
	// storage MTLBuffer at the structure's offset, bound with setBuffer — the
	// set*AccelerationStructure:atBufferIndex: selectors this binder used to carry are gone.
	enum class Stage {
		Vertex   = static_cast<uint32_t>(MVKMetalGraphicsStage::Vertex),
		Fragment = static_cast<uint32_t>(MVKMetalGraphicsStage::Fragment),
		Mesh     = static_cast<uint32_t>(MVKMetalGraphicsStage::Mesh),
		Object   = static_cast<uint32_t>(MVKMetalGraphicsStage::Object),
		Compute  = static_cast<uint32_t>(MVKMetalGraphicsStage::Count),
		Count
	};
	static const MVKResourceBinder& Get(Stage stage) GCC_CONST;
	static const MVKResourceBinder& Get(MVKMetalGraphicsStage stage) { return Get(static_cast<Stage>(stage)); }
	static const MVKResourceBinder& Vertex()   { return Get(Stage::Vertex); }
	static const MVKResourceBinder& Fragment() { return Get(Stage::Fragment); }
	static const MVKResourceBinder& Mesh()     { return Get(Stage::Mesh); }
	static const MVKResourceBinder& Object()   { return Get(Stage::Object); }
	static const MVKResourceBinder& Compute()  { return Get(Stage::Compute); }
};

/** Provides dynamic dispatch for binding vertex buffers to an encoder. */
struct MVKVertexBufferBinder {
	SEL _setBuffer;
	SEL _setOffset;
	SEL _setBufferDynamic;
	SEL _setOffsetDynamic;
	template <typename T> static MVKVertexBufferBinder Create() {
		return { T::selSetBuffer(), T::selSetOffset(), T::selSetBufferDynamic(), T::selSetOffsetDynamic() };
	}
	void setBuffer(id<MTLCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setBuffer, buffer, offset, index);
	}
	void setBufferOffset(id<MTLCommandEncoder> encoder, NSUInteger offset, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setOffset, offset, index);
	}
	void setBufferDynamic(id<MTLCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setBufferDynamic, buffer, offset, stride, index);
	}
	void setBufferOffsetDynamic(id<MTLCommandEncoder> encoder, NSUInteger offset, NSUInteger stride, NSUInteger index) const {
		reinterpret_cast<void(*)(id, SEL, NSUInteger, NSUInteger, NSUInteger)>(objc_msgSend)(encoder, _setOffsetDynamic, offset, stride, index);
	}
	enum class Stage {
		Vertex,
		Compute,
		Count
	};
	static const MVKVertexBufferBinder& Get(Stage stage) GCC_CONST;
	static const MVKVertexBufferBinder& Vertex()  { return Get(Stage::Vertex); }
	static const MVKVertexBufferBinder& Compute() { return Get(Stage::Compute); }
};

#pragma mark - Vulkan Command Encoder State Structs

/** Tracks state that's shared across both render and compute bind points. */
struct MVKVulkanSharedCommandEncoderState {
	MVKSmallVector<uint8_t, 128> _pushConstants;
	void copyFrom(const MVKVulkanSharedCommandEncoderState& other) {
		_pushConstants.assign(other._pushConstants.begin(), other._pushConstants.end());
	}
};

struct MVKImplicitBufferData {
	MVKSmallVector<uint32_t, 8> textureSwizzles;
	/**
	 * The per-descriptor metadata records for the argument-buffers-OFF path, one per Metal buffer
	 * index — the `spvDescMeta` array the converter reads as `constant uint2* spvBufferSizeConstants`.
	 * ⚠ The element is the 8-byte record, not a bare size; `bindImmediateData` sizes the binding
	 * from `sizeof(T)`, so the width follows this declaration.
	 */
	MVKSmallVector<MVKDescriptorGPUMeta, 8> bufferSizes;
	MVKSmallVector<uint32_t, 8> dynamicOffsets;
	uint32_t emulatedReversedDepthViewportMask = 0;
	void copyFrom(const MVKImplicitBufferData& other) {
		textureSwizzles.assign(other.textureSwizzles.begin(), other.textureSwizzles.end());
		bufferSizes.assign(other.bufferSizes.begin(), other.bufferSizes.end());
		dynamicOffsets.assign(other.dynamicOffsets.begin(), other.dynamicOffsets.end());
		emulatedReversedDepthViewportMask = other.emulatedReversedDepthViewportMask;
	}
};

/** Cold stage-shared dynamic sampler-record gather cache allocated lazily on Vulkan bind-point state. */
struct MVKSamplerRecordGatherState {
	uint64_t layoutSamplerID = 0;
	uint32_t wordCount = 0;
	uint32_t dirtyWordHighWater = 0;
	uint32_t setCount = 0;
	const MVKDescriptorSet* sets[kMVKMaxDescriptorSetCount] = {};
	uint64_t revisions[kMVKMaxDescriptorSetCount] = {};
	const MVKMTLBufferAllocation* cachedAlloc = nullptr;
	MVKSmallVector<uint32_t, 64> recordWords;
	MVKSamplerRecordSpecMemo specMemo;
};

/** Per-command-buffer counters for MVK_SAMPLER_TEST_OBS_GATHER (SRSTAT). */
struct MVKSamplerRecordStats {
	uint64_t scans = 0;
	uint64_t hits = 0;
	uint64_t uploads = 0;
};

/** Computes the bitmask and per-set lod-bias ordinals active on currently bound dynamic samplers. */
template <typename PipelineT>
inline MVKDynamicSamplerLoweringReq mvkComputeDynamicSamplerLoweringMask(const PipelineT* pipeline, MVKDescriptorSet* const* descriptorSets) {
	MVKDynamicSamplerLoweringReq req;
	if (!pipeline || !pipeline->hasLazySamplerLoweringTwin() || !pipeline->getDevice()->hasCreatedNonZeroSamplerRecord()) {
		return req;
	}
	uint8_t devMask = pipeline->getDevice()->getCreatedSamplerLoweringMask();
	uint32_t setCnt = std::min<uint32_t>(pipeline->getDescriptorSetCount(), kMVKMaxDescriptorSetCount);
	for (uint32_t s = 0; s < setCnt; s++) {
		const MVKDescriptorSet* set = descriptorSets[s];
		if (!set) { continue; }
		const auto* sr = set->getColdRecords();
		if (!sr) { continue; }
		if ((devMask & kMVKSamplerLowerLodBias) != 0) {
			uint64_t pipeBias = pipeline->getUsedMutableLodBiasMask(s);
			if (pipeBias != 0) {
				uint64_t setBias = sr->lodBiasBindingMask.load(std::memory_order_acquire) & pipeBias;
				if (setBias != 0) {
					req.activeLodBiasMask[s] = setBias;
					req.needsMask |= kMVKSamplerLowerLodBias;
				}
			}
		}
		if ((devMask & kMVKSamplerLowerReduction) != 0) {
			uint64_t pipeRed = pipeline->getUsedMutableReductionMask(s);
			if (pipeRed != 0) {
				uint64_t setRed = sr->reductionBindingMask.load(std::memory_order_acquire) & pipeRed;
				if (setRed != 0) {
					req.activeReductionMask[s] = setRed;
					req.needsMask |= kMVKSamplerLowerReduction;
				}
			}
		}
	}
	return req;
}

enum class MVKResourceUsageStages : uint8_t {
	Vertex   = static_cast<uint32_t>(MVKMetalGraphicsStage::Vertex),
	Fragment = static_cast<uint32_t>(MVKMetalGraphicsStage::Fragment),
	Mesh     = static_cast<uint32_t>(MVKMetalGraphicsStage::Mesh),
	Object   = static_cast<uint32_t>(MVKMetalGraphicsStage::Object),
	All      = static_cast<uint32_t>(MVKMetalGraphicsStage::Count),
	Count,
	Compute  = 0, // Aliases with Render stages
	None     = Count, // Should not be passed to MVKUseResourceHelper
};

struct MVKUseResourceHelper {
	struct Entry {
		MVKSmallVector<id<MTLResource>> read;
		MVKSmallVector<id<MTLResource>> readWrite;
		MVKSmallVector<id<MTLResource>>& get(bool write) { return write ? readWrite : read; }
	};
	struct ResourceInfo {
		MVKResourceUsageStages stages;
		bool write;
		bool deferred;
	};
	MVKOnePerEnumEntry<Entry, MVKResourceUsageStages> entries;
	// Generation-reset open addressing replaces unordered_map — the map freed and
	// re-allocated a node per resource across every Metal-encoder begin (R8 budget: ~3.6% on-CPU).
	MVKPointerGenTable<id<MTLResource>, ResourceInfo> used;
	bool hasPending() const { return used.auxFlag(); }
	void setHasPending(bool v) { used.setAuxFlag(v); }
	/** Add a resource to the list of resources to use. */
	void add(id<MTLResource> resource, MVKResourceUsageStages stage, bool write);
	/**
	 * Immediately use the given resource.
	 * (Important if you're holding a live resources lock and need to useResource before releasing the lock.)
	 */
	void addImmediate(id<MTLResource> resource, id<MTLCommandEncoder> enc, MVKResourceBinder::UseResource func, MVKResourceUsageStages stage, bool write, bool supportsMeshStages);
	void bindAndResetGraphics(id<MTLRenderCommandEncoder> encoder, bool supportsMeshStages);
	void bindAndResetCompute(id<MTLComputeCommandEncoder> encoder);
};

/**
 * Tracks state that is needed by all Vulkan command encoder state trackers but is independent.
 * (Commands that update these take a VkPipelineBindPoint to specify which state to update.)
 */
struct MVKVulkanCommonEncoderState {
	MVKPipelineLayout* _layout = nullptr;
	/**
	 * Bound descriptor sets, indexed by Vulkan set number.  A slot is null until
	 * `vkCmdBindDescriptorSets` (or `setLayout`, for the push set) fills it.
	 *
	 * ⚠ The `= {}` is load-bearing: the constructor is `= default`, so without it every unbound
	 * slot holds indeterminate bytes. A pipeline whose `descriptorSetData` names a set the app
	 * never bound then walked that garbage — the crash signature was a fault at
	 * `<garbage> + 0x28` (= `offsetof(MVKDescriptorSet, gpuBufferObject)`) inside
	 * `bindMetalResources`. Consumers must still null-check; see there.
	 */
	MVKDescriptorSet* _descriptorSets[kMVKMaxDescriptorSetCount] = {};
	MVKDescriptorSet _pushDescriptor = {};
	MVKSmallVector<uint8_t, 16> _pushDescData;
	/**
	 * Host-side staging copy of the push descriptor set's Metal 3 argument buffer, lazily laid
	 * out by the push layout's `argBufTwin()`. Filled only by ray-tracing bind-point pushes and
	 * non-RT pushes whose layout overflows the discrete binding tables (`pushUsesArgumentBuffer()`),
	 * so it stays empty — untouched, unallocated — for fitting discrete graphics and compute sets.
	 */
	MVKSmallVector<uint8_t, 16> _pushDescArgBufData;
	static constexpr uint32_t kMVKPushArgBufPendingUpload = ~0u;
	void ensurePushDescriptorSize(uint32_t size);
	void ensurePushDescriptorArgBufSize(uint32_t size);
	void preparePushDescriptorLayout(MVKDescriptorSetLayout* dsl);
	__attribute__((noinline)) void uploadPushDescriptorArgBufSlow(MVKCommandEncoder& mvkEncoder, uint32_t bindPointIdx);
	void uploadPushDescriptorArgBufIfNeeded(MVKCommandEncoder& mvkEncoder, uint32_t bindPointIdx) {
		if (_pushDescriptor.gpuBufferSize == kMVKPushArgBufPendingUpload) [[unlikely]] {
			uploadPushDescriptorArgBufSlow(mvkEncoder, bindPointIdx);
		}
	}
	static MVKDescriptorSetSamplerRecords* allocatePushSamplerRecords(void* ctx, const MVKDescriptorSetLayout* dsl, MVKDescriptorSet* set);
	void setLayout(MVKPipelineLayout* layout);
	void copyFrom(const MVKVulkanCommonEncoderState& other);
	/**
	 * Defined out-of-line rather than `= default` so that optional diagnostic poisoning
	 * (`MVK_ENCSTATE_TEST_POISON_DESC_SETS`) has somewhere to live. The default-constructed
	 * behaviour is unchanged: the NSDMI above still runs, and the body is a no-op with the knob
	 * off. See MVKCommandEncoderState.mm.
	 */
	MVKVulkanCommonEncoderState();
	~MVKVulkanCommonEncoderState();
	MVKVulkanCommonEncoderState(const MVKVulkanCommonEncoderState& other);
	MVKVulkanCommonEncoderState& operator=(const MVKVulkanCommonEncoderState& other);
};
struct MVKVulkanCommonEncoderStateSizeBaseline {
	MVKPipelineLayout* _layout;
	MVKDescriptorSet* _descriptorSets[kMVKMaxDescriptorSetCount];
	MVKDescriptorSet _pushDescriptor;
	MVKSmallVector<uint8_t, 16> _pushDescData;
	MVKSmallVector<uint8_t, 16> _pushDescArgBufData;
};
static_assert(sizeof(MVKVulkanCommonEncoderState) == sizeof(MVKVulkanCommonEncoderStateSizeBaseline),
              "MVKVulkanCommonEncoderState must not grow (+0 B for push sampler-record tail).");

/** Tracks the state of a Vulkan render encoder. */
struct MVKVulkanGraphicsCommandEncoderState: public MVKVulkanCommonEncoderState {
	MVKGraphicsPipeline* _pipeline = nullptr;
	MVKRenderStateData _renderState;
	MVKVertexMTLBufferBinding _vertexBuffers[kMVKMaxBufferCount];
	/**
	 * bumped by every write to `_vertexBuffers` that moves a binding's `size` or
	 * `stride` (there is exactly one writer, MVKCommandEncoderState::bindVertexBuffers).  The
	 * vertex-input bounds table is a pure function of the pipeline, the Metal pass's view count and
	 * those two members of each binding, so this counter is the third member of its cache key
	 * (MVKVertexBoundsKey) — a dynamic stride arrives through the same write, so it needs no member
	 * of its own.
	 */
	uint32_t _vertexBuffersGeneration = 0;
	MVKIndexMTLBufferBinding _indexBuffer;
	VkViewport _viewports[kMVKMaxViewportScissorCount];
	VkRect2D _scissors[kMVKMaxViewportScissorCount];
	MTLSamplePosition _sampleLocations[kMVKMaxSampleCount];
	MVKImplicitBufferData _implicitBufferData[kMVKShaderStageFragment + 1];

	/**
	 * Transform feedback: the dynamically-SET Vulkan topology (VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY).
	 * The MTL render state collapses fans and adjacency to plain MTLPrimitiveTypes, which the
	 * transform-feedback capture cannot classify; this shadow keeps the exact Vulkan value.
	 * MAX_ENUM until the app sets one (drawing then with a dynamic-topology pipeline is invalid
	 * usage, which the xfb validate turns into a structured reject).
	 */
	VkPrimitiveTopology _dynamicVkPrimitiveTopology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;

	/** Choose between the dynamic and pipeline render states based on whether the given state flag is marked dynamic on the pipeline. */
	const MVKRenderStateData& pickRenderState(MVKRenderStateFlag state) const {
		bool dynamic = _pipeline->getDynamicStateFlags().has(state);
		return *(dynamic ? &_renderState : &_pipeline->getStaticStateData());
	}

	/** The draw-time Vulkan primitive topology: the dynamic shadow when the pipeline marks topology dynamic, else the static value. */
	VkPrimitiveTopology getVkPrimitiveTopology() const {
		return _pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology)
			? _dynamicVkPrimitiveTopology : _pipeline->getVkPrimitiveTopology();
	}
	MVKArrayRef<const MTLSamplePosition> getSamplePositions() const;
	bool isBresenhamLines() const;
	uint32_t getPatchControlPoints() const {
		return pickRenderState(MVKRenderStateFlag::PatchControlPoints).patchControlPoints;
	}
	bool isPrimitiveRestartEnabled() const {
		return pickRenderState(MVKRenderStateFlag::PrimitiveRestartEnable).enable.has(MVKRenderStateEnableFlag::PrimitiveRestart);
	}
	bool getProvokingVertexMode() const {
		return pickRenderState(MVKRenderStateFlag::ProvokingVertexMode).provokingVertexMode;
	}

	/** Bind the given descriptor sets, placing their bindings into `_descriptorSetBindings`. */
	void bindDescriptorSets(MVKPipelineLayout* layout,
	                        uint32_t firstSet,
	                        uint32_t setCount,
	                        MVKDescriptorSet*const* sets,
	                        uint32_t dynamicOffsetCount,
	                        const uint32_t* dynamicOffsets);
	/** Updates `_vertexBuffers` and bumps `_vertexBuffersGeneration` iff any binding's size or stride changed. */
	void bindVertexBuffers(uint32_t firstBinding, MVKArrayRef<const MVKVertexMTLBufferBinding> buffers);
	/** Clones Feeder-VS-visible graphics state (deep-copying push descriptors, fresh sampler-record gather state). */
	void copyGraphicsStateFrom(const MVKVulkanGraphicsCommandEncoderState& other);

	std::unique_ptr<MVKSamplerRecordGatherState> _samplerRecordGatherState;
};

/** Tracks the state of a Vulkan compute encoder. */
struct MVKVulkanComputeCommandEncoderState: public MVKVulkanCommonEncoderState {
	MVKComputePipeline* _pipeline = nullptr;
	MVKImplicitBufferData _implicitBufferData;

	/** Bind the given descriptor sets, placing their bindings into `_descriptorSetBindings`. */
	void bindDescriptorSets(MVKPipelineLayout* layout,
	                        uint32_t firstSet,
	                        uint32_t setCount,
	                        MVKDescriptorSet*const* sets,
	                        uint32_t dynamicOffsetCount,
	                        const uint32_t* dynamicOffsets);

	std::unique_ptr<MVKSamplerRecordGatherState> _samplerRecordGatherState;
};

/**
 * Tracks the state of the Vulkan ray tracing bind point (VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR).
 * Trace dispatches execute on the Metal compute encoder through the pipeline's scheduler
 * kernel; all state here is gathered into the scheduler params at vkCmdTraceRaysKHR encode.
 */
struct MVKVulkanRayTracingCommandEncoderState: public MVKVulkanCommonEncoderState {
	MVKRayTracingPipeline* _pipeline = nullptr;
	MVKImplicitBufferData _implicitBufferData;

	/** Bind the given descriptor sets, placing their bindings into `_descriptorSetBindings`. */
	void bindDescriptorSets(MVKPipelineLayout* layout,
	                        uint32_t firstSet,
	                        uint32_t setCount,
	                        MVKDescriptorSet*const* sets,
	                        uint32_t dynamicOffsetCount,
	                        const uint32_t* dynamicOffsets);

	mutable std::unique_ptr<MVKSamplerRecordGatherState> _samplerRecordGatherState;
};

struct MVKMetalSharedCommandEncoderState {
	/** Storage space for use by various methods to reduce alloc/free. */
	MVKSmallVector<uint32_t, 8> _scratch;

	/** Storage for tracking which objects need to have useResource called on them. */
	MVKUseResourceHelper _useResource;

	/** Which GPU addressable resources have been added to `_useResource`. */
	MVKResourceUsageStages _gpuAddressableResourceStages;

	void reset() {
		_gpuAddressableResourceStages = MVKResourceUsageStages::None;
		_useResource.used.clear();
		if (__builtin_expect(_useResource.hasPending(), 0)) {
			for (auto& e : _useResource.entries.elements) {
				e.read.clear();
				e.readWrite.clear();
			}
			_useResource.setHasPending(false);
		}
	}
};

#pragma mark - MVKMetalRenderCommandEncoderState

/**
 * what the vertex-input bounds table last uploaded through ONE Metal encoder
 * state was built from.  The table is re-built and re-uploaded only when this key moved, or when
 * the Metal buffer slot no longer holds it — which the slot's own record says (a new Metal encoder
 * clears `_exists`; any other bind at that index, another pipeline's included, overwrites the
 * ImplicitBuffer(VertexRobustness) marker).  The key cannot see a slot, and the marker cannot see
 * an input, so bindVertexInputBounds() requires BOTH.
 *
 * ⚠ It lives INSIDE the memset-reset region of both Metal encoder states on purpose: a fresh Metal
 * encoder starts with no key, so `pipeline != nullptr` means "a table went through THIS encoder",
 * which is what keeps the MVK_VTXROBUST_TEST_STALE_TABLE fault-injection check from ever skipping the FIRST upload
 * of an encoder (that would leave the guard reading an unbound slot: a GPU fault, not a value).
 */
struct MVKVertexBoundsKey {
	MVKGraphicsPipeline* pipeline;
	uint32_t viewCount;
	uint32_t vertexBuffersGeneration;
	bool operator==(const MVKVertexBoundsKey& other) const {
		return pipeline == other.pipeline && viewCount == other.viewCount &&
		       vertexBuffersGeneration == other.vertexBuffersGeneration;
	}
};

struct MVKStageResourceBindings {
	id<MTLTexture> textures[kMVKMaxTextureCount];
	struct Buffer {
		id<MTLBuffer> buffer;
		VkDeviceSize offset;
		bool operator==(Buffer other) const { return std::make_pair(buffer, offset) == std::make_pair(other.buffer, other.offset); }
		bool operator!=(Buffer other) const { return !(*this == other); }
	} buffers[kMVKMaxBufferCount];
	id<MTLSamplerState> samplers[kMVKMaxSamplerCount];
	MVKBitArray descriptorSetResourceUse[kMVKMaxDescriptorSetCount];
	MVKOnePerEnumEntry<uint8_t, MVKNonVolatileImplicitBuffer> implicitBufferIndices = {};
	static Buffer ImplicitBuffer(MVKImplicitBuffer buffer) {
		return { nil, static_cast<VkDeviceSize>(buffer) + 1 };
	}
	static Buffer ImplicitBuffer(MVKNonVolatileImplicitBuffer buffer) {
		return ImplicitBuffer(static_cast<MVKImplicitBuffer>(buffer));
	}
	static Buffer NullBuffer() { return { nil, 0 }; }
	static Buffer InvalidBuffer() { return { nil, ~0ull }; }
};

template <typename T>
struct MVKOnePerGraphicsStage: public MVKOnePerEnumEntry<T, MVKMetalGraphicsStage> {
	      T& vertex()         { return (*this)[MVKMetalGraphicsStage::Vertex]; }
	const T& vertex()   const { return (*this)[MVKMetalGraphicsStage::Vertex]; }
	      T& fragment()       { return (*this)[MVKMetalGraphicsStage::Fragment]; }
	const T& fragment() const { return (*this)[MVKMetalGraphicsStage::Fragment]; }
	      T& mesh()           { return (*this)[MVKMetalGraphicsStage::Mesh]; }
	const T& mesh()     const { return (*this)[MVKMetalGraphicsStage::Mesh]; }
	      T& object()         { return (*this)[MVKMetalGraphicsStage::Object]; }
	const T& object()   const { return (*this)[MVKMetalGraphicsStage::Object]; }
};

enum class MVKMetalRenderEncoderStateFlag {
	DepthBiasEnable,
	DepthBoundsEnable,
	DepthClampEnable,
	DepthTestEnable,
	PrimitiveRestartEnable,
	RasterizationDisabledByScissor,
	ScissorDirty,
	PipelineReady,
	SamplePositionsOverridden,
	Count
};

using MVKMetalRenderEncoderStateFlags = MVKFlagList<MVKMetalRenderEncoderStateFlag>;

class MVKRenderSubpass;

/** The state for a draw inserted by MoltenVK. */
struct MVKHelperDrawState {
	id<MTLRenderPipelineState> pipeline;
	VkRect2D viewportAndScissor;
	uint32_t stencilReference;
	bool writeDepth;
	bool writeStencil;
};

/** Subset of MVKMetalGraphicsCommandEncoderState that can be reset with memset. */
struct MVKMetalGraphicsCommandEncoderStateQuickReset {
	/**
	 * If clear, ignore the binding in `bindings` and assume the Metal default value (usually nil / zero).
	 * Allows us to quickly reset to the state of a fresh command encoder without having to zero all the bindings.
	 */
	MVKOnePerGraphicsStage<MVKStageResourceBits> _exists;

	id<MTLRenderPipelineState> _pipeline;

	/** Flags that mark whether a render state matches the current Vulkan render state. */
	MVKRenderStateFlags _stateReady;
	/** Invalidates depth/stencil, depth-bias, and depth-bounds readiness across fused subpass transitions. */
	void dirtyDepthStencilRenderState() {
		_stateReady.removeAll({
			MVKRenderStateFlag::DepthCompareOp,
			MVKRenderStateFlag::DepthTestEnable,
			MVKRenderStateFlag::DepthWriteEnable,
			MVKRenderStateFlag::StencilCompareMask,
			MVKRenderStateFlag::StencilOp,
			MVKRenderStateFlag::StencilTestEnable,
			MVKRenderStateFlag::StencilWriteMask,
			MVKRenderStateFlag::DepthBias,
			MVKRenderStateFlag::DepthBiasEnable,
#if MVK_XCODE_26
			MVKRenderStateFlag::DepthBounds,
			MVKRenderStateFlag::DepthBoundsTestEnable,
#endif
		});
	}
	/** Other single-bit flags. */
	MVKMetalRenderEncoderStateFlags _flags;

	MVKStencilReference _stencilReference;
	MVKColor32 _blendConstants;
	uint8_t _numViewports;
	uint8_t _numScissors;
	uint8_t _patchControlPoints;
	uint8_t _cullMode;
	uint8_t _frontFace;
	MVKPolygonMode _polygonMode;
	uint8_t _provokingVertexMode;

	/** see MVKVertexBoundsKey. Zeroed with the rest of this struct per Metal encoder. */
	MVKVertexBoundsKey _vertexBoundsKey;

	/** : whether the last bound GS->Mesh draw used the lazy argbuf fallback PSO/resources. */
	bool _lastGSArgBufFallback;

	// Memset 0 to here to clear.
	// DO NOT memset sizeof(*this), or you'll clear padding, which is used by subclasses.
	struct {} MEMSET_RESET_LINE;
};

/** Tracks the state of a Metal render encoder. */
struct MVKMetalGraphicsCommandEncoderState : public MVKMetalGraphicsCommandEncoderStateQuickReset {
	uint8_t _primitiveType;
	uint8_t _numSamplePositions = 0;
	MVKDepthBias _depthBias;
	MVKDepthBounds _depthBounds;
	float _lineWidth;
	uint32_t _sampleCount;
	uint32_t _primitiveRestartIndex;
	MVKMTLDepthStencilDescriptorData _depthStencil;

	MVKOnePerGraphicsStage<MVKStageResourceBindings> _bindings;

	VkViewport _viewports[kMVKMaxViewportScissorCount];
	VkRect2D _scissors[kMVKMaxViewportScissorCount];
	MTLSamplePosition _samplePositions[kMVKMaxSampleCount];

	MTLPrimitiveType getPrimitiveType() const { return static_cast<MTLPrimitiveType>(_primitiveType); }

	/** For API compatibility with MVKMetalComputeCommandEncoderState. */
	MVKArrayRef<MVKStageResourceBits> exists() { return _exists.elements; }

	/** Reset to the state of a fresh Metal render encoder. */
	void reset(VkSampleCountFlags sampleCount);

	/** Mark the given pieces of render state as dirty. */
	void markDirty(MVKRenderStateFlags flags) { _stateReady.removeAll(flags); }
	/** Mark everything dirty that needs to be marked when changing pipelines. */
	void changePipeline(MVKGraphicsPipeline* from, MVKGraphicsPipeline* to);

	void bindFragmentBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index);
	void bindFragmentBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index);
	void bindFragmentTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index);
	void bindFragmentSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index);
	void bindVertexBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index);
	void bindVertexBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index);
	void bindVertexTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index);
	void bindVertexSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index);
	void bindObjectBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index);
	void bindObjectBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index);
	void bindMeshBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index);
	void bindMeshBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index);
	template <typename T> void bindFragmentStructBytes(id<MTLComputeCommandEncoder> encoder, const T& t, NSUInteger index) { bindFragmentBytes(encoder, &t, sizeof(T), index); }
	template <typename T> void bindVertexStructBytes(id<MTLComputeCommandEncoder> encoder, const T& t, NSUInteger index) { bindVertexBytes(encoder, &t, sizeof(T), index); }
	void bindStateData(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, const MVKRenderStateData& data, MVKRenderStateFlags flags, const VkViewport* viewports, const VkRect2D* scissors);
	void bindState(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, const MVKVulkanGraphicsCommandEncoderState& vkState);
	void prepareDraw(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, MVKVulkanGraphicsCommandEncoderState& vkState, const MVKVulkanSharedCommandEncoderState& vkShared);
	void prepareHelperDraw(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, const MVKHelperDrawState& state);

	/**
	 * Mesh shader slab dispatch: bind an alternate render PSO for the NEXT draw only, keeping every
	 * other piece of encoder state (unlike prepareHelperDraw, which resets raster state for a
	 * helper draw). Clearing PipelineReady makes the following prepareDraw re-bind the bound
	 * pipeline's own PSO. Used for the mesh slab-companion PSO, whose draw is an app draw with
	 * the app's full raster/depth/stencil/resource state.
	 */
	void bindOverridePipeline(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> pso) {
		_flags.remove(MVKMetalRenderEncoderStateFlag::PipelineReady);
		if (_pipeline != pso) {
			_pipeline = pso;
			[encoder setRenderPipelineState: pso];
		}
	}
};

#pragma mark - MVKMetalComputeCommandEncoderState

/** Tracks the state of a Metal compute encoder */
struct MVKMetalComputeCommandEncoderState {
	/**
	 * If clear, ignore the binding in `bindings` and assume the Metal default value (usually nil / zero).
	 * Allows us to quickly reset to the state of a fresh command encoder without having to zero all the bindings.
	 */
	MVKStageResourceBits _exists;

	id<MTLComputePipelineState> _pipeline;

	MVKPipeline* _vkPipeline;

	/** see MVKVertexBoundsKey — the vertex-as-compute path's copy. Zeroed per Metal encoder. */
	MVKVertexBoundsKey _vertexBoundsKey;

	// Everything above here can be reset by a memset from the beginning of the struct to offsetof(struct, MEMSET_RESET_LINE)
	struct {} MEMSET_RESET_LINE;

	/** The current stage being run on this compute encoder. */
	MVKShaderStage _vkStage = kMVKShaderStageCount;

	MVKStageResourceBindings _bindings;

	void bindPipeline(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline);
	void bindBuffer(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index);
	void bindBytes(id<MTLComputeCommandEncoder> encoder, const void* data, size_t size, NSUInteger index);
	void bindTexture(id<MTLComputeCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index);
	void bindSampler(id<MTLComputeCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index);
	template <typename T> void bindStructBytes(id<MTLComputeCommandEncoder> encoder, const T* t, NSUInteger index) { bindBytes(encoder, t, sizeof(T), index); }
	void prepareComputeDispatch(id<MTLComputeCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, MVKVulkanComputeCommandEncoderState& vkState, const MVKVulkanSharedCommandEncoderState& vkShared);
	void prepareRenderDispatch(id<MTLComputeCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, MVKVulkanGraphicsCommandEncoderState& vkState, const MVKVulkanSharedCommandEncoderState& vkShared, MVKShaderStage stage);
	/** Invalidates descriptor sets and non-robust implicit buffers while preserving _vertexBoundsKey & VertexRobustness cache across coalesced Feeder VS draws. */
	void invalidateNonRobustGraphicsResources(uint8_t dirtyMask = 0x3Fu);

	/** For API compatibility with MVKMetalGraphicsCommandEncoderState. */
	MVKArrayRef<MVKStageResourceBits> exists() { return {&_exists, 1}; }

	void reset();
};

#pragma mark - MVKCommandEncoderState

/** Holds both Metal and Vulkan state for both compute and graphics. */
class MVKCommandEncoderState {
	MVKVulkanSharedCommandEncoderState   _vkShared;
	MVKVulkanGraphicsCommandEncoderState _vkGraphics;
	MVKVulkanComputeCommandEncoderState  _vkCompute;
	MVKVulkanRayTracingCommandEncoderState _vkRayTracing;
	MVKMetalSharedCommandEncoderState    _mtlShared;
	MVKMetalGraphicsCommandEncoderState  _mtlGraphics;
	MVKMetalComputeCommandEncoderState   _mtlCompute;
	enum class CommandEncoderClass {
		None,
		Graphics,
		Compute
	};
	/** The type of Metal encoder, if any, that is currently active. */
	CommandEncoderClass _mtlActiveEncoder;

	/** Get the encoder state associated with the given bind point, or nullptr if the bindPoint isn't supported. */
	MVKVulkanCommonEncoderState* getVkEncoderState(VkPipelineBindPoint bindPoint);
	/** Invalidates specMemo.allowFastHit on the sampler-record gather state for `bindPoint`. */
	void invalidateSamplerRecordSpecMemo(VkPipelineBindPoint bindPoint);

public:
	/** Get a reference to the Vulkan state shared between graphics and compute.  Read-only, use methods on this class (which will invalidate associated Metal state) to modify. */
	const MVKVulkanSharedCommandEncoderState&   vkShared()   const { return _vkShared; }
	/** Get a reference to the Vulkan graphics state.  Read-only, use methods on this class (which will invalidate associated Metal state) to modify. */
	const MVKVulkanGraphicsCommandEncoderState& vkGraphics() const { return _vkGraphics; }
	/** Get a reference to the Vulkan compute state.  Read-only, use methods on this class (which will invalidate associated Metal state) to modify. */
	const MVKVulkanComputeCommandEncoderState&  vkCompute()  const { return _vkCompute; }
	/** Get a reference to the Vulkan ray tracing state.  Read-only, use methods on this class (which will invalidate associated Metal state) to modify. */
	const MVKVulkanRayTracingCommandEncoderState& vkRayTracing() const { return _vkRayTracing; }
	/** Returns a reference to the Metal state shared between graphics and compute. */
	MVKMetalSharedCommandEncoderState&   mtlShared()   { return _mtlShared; }
	/** Returns a reference to the Metal graphics state. */
	MVKMetalGraphicsCommandEncoderState& mtlGraphics() { return _mtlGraphics; }
	/** Returns a reference to the Metal compute state. */
	MVKMetalComputeCommandEncoderState&  mtlCompute()  { return _mtlCompute; }

	/**
	 * Updates the given dynamic state, invalidating the passed flags on the Metal graphics state.
	 * Use the returned reference to do the actual update to the Vulkan state.
	 */
	MVKVulkanGraphicsCommandEncoderState& updateDynamicState(MVKRenderStateFlags state) {
		_mtlGraphics.markDirty(state);
		return _vkGraphics;
	}

	/** Returns the current sample positions and marks those positions as the currently bound positions. */
	MVKArrayRef<const MTLSamplePosition> updateSamplePositions();
	/** Checks if the render pass needs to be restarted before drawing with the current graphics configuration. */
	bool needsMetalRenderPassRestart();
	/** Binds everything needed to render with the current Vulkan graphics state on the current Metal graphics state. */
	void prepareDraw(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder) {
		_mtlGraphics.prepareDraw(encoder, mvkEncoder, _vkGraphics, _vkShared);
	}
	/** Binds everything needed to dispatch a compute-based emulation of the given stage of the current Vulkan graphics state on the current Metal compute state. */
	void prepareRenderDispatch(id<MTLComputeCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder, MVKGraphicsStage stage) {
		assert(stage == kMVKGraphicsStageVertex || stage == kMVKGraphicsStageTessControl);
		MVKShaderStage shaderStage = stage == kMVKGraphicsStageVertex ? kMVKShaderStageVertex : kMVKShaderStageTessCtl;
		_mtlCompute.prepareRenderDispatch(encoder, mvkEncoder, _vkGraphics, _vkShared, shaderStage);
	}
	/** Binds everything needed to dispatch a Vulkan compute shader on the current Metal compute state. */
	void prepareComputeDispatch(id<MTLComputeCommandEncoder> encoder, MVKCommandEncoder& mvkEncoder) {
		_mtlCompute.prepareComputeDispatch(encoder, mvkEncoder, _vkCompute, _vkShared);
	}
	/** Binds the given graphics pipeline to the Vulkan graphics state, invalidating any necessary resources. */
	void bindGraphicsPipeline(MVKGraphicsPipeline* pipeline);
	/** Updates the mask of viewports whose reversed-depth range should be emulated in graphics shaders. */
	void setGraphicsEmulatedReversedDepthViewportMask(uint32_t mask);
	/** Binds the given compute pipeline to the Vulkan graphics state, invalidating any necessary resources. */
	void bindComputePipeline(MVKComputePipeline* pipeline);
	/** Binds the given ray tracing pipeline to the Vulkan ray tracing state. */
	void bindRayTracingPipeline(MVKRayTracingPipeline* pipeline);
	/** Binds the given push constants to the Vulkan state, invalidating any necessary resources. */
	void pushConstants(uint32_t offset, uint32_t size, const void* data);
	/** Binds the given descriptor sets to the Vulkan state, invalidating any necessary resources. */
	void bindDescriptorSets(VkPipelineBindPoint bindPoint,
	                        MVKPipelineLayout* layout,
	                        uint32_t firstSet,
	                        uint32_t setCount,
	                        MVKDescriptorSet*const* sets,
	                        uint32_t dynamicOffsetCount,
	                        const uint32_t* dynamicOffsets);
	/** Invalidates Metal-side descriptor-set bindings for the set bits in `affected` on `bindPoint`. */
	void invalidateDescriptorSetData(VkPipelineBindPoint bindPoint, MVKStaticBitSet<kMVKMaxDescriptorSetCount> affected);
	/** Clears bound classic descriptor sets and invalidates Metal descriptor-set bindings for bits set in `changedMask`. */
	void clearDescriptorSetsForDescriptorBuffer(VkPipelineBindPoint bindPoint, uint8_t changedMask);
	/** Invalidates active graphics/compute descriptor-set bindings and specMemo fast-hits on secondary CB boundaries. */
	void invalidateAllDescriptorSetsForDescriptorBuffer();
	/** Applies the given descriptor set writes to the push descriptor set on bindPoint. */
	void pushDescriptorSet(VkPipelineBindPoint bindPoint, MVKPipelineLayout* layout, uint32_t set, uint32_t writeCount, const VkWriteDescriptorSet* writes);
	/** Applies the given descriptor update template to the push descriptor to its specified bindPoint. */
	void pushDescriptorSet(MVKDescriptorUpdateTemplate* updateTemplate, MVKPipelineLayout* layout, uint32_t set, const void* data);

	/**
	 * republishes the pushed set's per-stage implicit metadata (buffer ranges,
	 * texel residual offsets, texture swizzles).  A push descriptor set never passes through
	 * vkCmdBindDescriptorSets, which was the only writer of that data — see the definition.
	 */
	void refreshPushDescriptorImplicitData(VkPipelineBindPoint bindPoint, MVKPipelineLayout* layout, uint32_t set);
	/** Binds the given vertex buffers to the Vulkan state, invalidating any necessary resources. */
	void bindVertexBuffers(uint32_t firstBinding, MVKArrayRef<const MVKVertexMTLBufferBinding> buffers);
	/** Binds the given index buffer to the Vulkan state, invalidating any necessary resources. */
	void bindIndexBuffer(const MVKIndexMTLBufferBinding& buffer);
	void offsetZeroDivisorVertexBuffers(MVKCommandEncoder& mvkEncoder, MVKGraphicsStage stage, MVKGraphicsPipeline* pipeline, uint32_t firstInstance);
	static void offsetZeroDivisorVertexBuffersForCompute(id<MTLComputeCommandEncoder> enc,
														 const MVKVulkanGraphicsCommandEncoderState& vkGraphics,
														 MVKMetalComputeCommandEncoderState& mtlCompute,
														 MVKGraphicsPipeline* pipeline,
														 uint32_t firstInstance);

	/** Begins tracking for a fresh MTLRenderCommandEncoder. */
	void beginGraphicsEncoding(VkSampleCountFlags sampleCount);
	/** Begins tracking for a fresh MTLComputeCommandEncoder. */
	void beginComputeEncoding();
	/** Clears per-MTLCommandBuffer temporary sampler-record buffer allocations across all bind points. */
	void clearSamplerRecordAllocCaches(bool resetRevisionKeys = false);
	/** Invalidates uploaded push-descriptor argbuf pointers after a sparse-alias MTLCommandBuffer split. */
	void invalidatePushArgBufUploadsAfterSplit();
	/** Returns the push descriptor set for `bindPoint`, or nullptr. */
	const MVKDescriptorSet* getPushDescriptorSet(VkPipelineBindPoint bindPoint) const {
		switch (bindPoint) {
			case VK_PIPELINE_BIND_POINT_GRAPHICS:        return &_vkGraphics._pushDescriptor;
			case VK_PIPELINE_BIND_POINT_COMPUTE:         return &_vkCompute._pushDescriptor;
			case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: return &_vkRayTracing._pushDescriptor;
			default:                                     return nullptr;
		}
	}

	/** Gathers and returns a temporary MTLBuffer allocation holding RT dynamic sampler records (or nullptr on OOM). */
	const MVKMTLBufferAllocation* gatherRTSamplerRecords(MVKCommandEncoder& mvkEncoder, MVKRayTracingPipeline* pipeline, uint32_t wordCount);

	/**
	 * Calls the given function on either the Metal graphics or compute state tracker, whichever one is active (or neither if neither is active).
	 * `bindPoint` can be used to only call the function if the given Vulkan pipeline is being encoded to the active encoder.
	 */
	template <typename Fn>
	void applyToActiveMTLState(VkPipelineBindPoint bindPoint, Fn&& fn);
};

#pragma mark -
#pragma mark MVKOcclusionQueryCommandEncoderState

/** Holds encoder state established by occlusion query commands. */
class MVKOcclusionQueryCommandEncoderState {

public:
	void endMetalRenderPass(MVKCommandEncoder* cmdEncoder);

	/** Begins an occlusion query. */
	void beginOcclusionQuery(MVKCommandEncoder* cmdEncoder, MVKOcclusionQueryPool* pQueryPool, uint32_t query, VkQueryControlFlags flags);

	/** Ends an occlusion query. */
	void endOcclusionQuery(MVKCommandEncoder* cmdEncoder, MVKOcclusionQueryPool* pQueryPool, uint32_t query);

	void encode(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder* mvkEncoder);

	void prepareHelperDraw(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder* mvkEncoder);

	bool hasPendingRenderPassQueries() const { return _currentPool != nullptr || !_mtlRenderPassQueries.empty(); }

	/** Flush any accumulated render-pass visibility results onto the active MTLCommandBuffer before it splits. */
	void flushBeforeCommandBufferSplit(MVKCommandEncoder* cmdEncoder) {
		if (!_mtlRenderPassQueries.empty()) {
			_shouldAccumulate = true;
			endMetalRenderPass(cmdEncoder);
		}
	}

private:
	/** Advances to the next index in the Metal visibility buffer. */
	void nextMetalQuery(MVKCommandEncoder* cmdEncoder);

	typedef struct OcclusionQueryLocation {
		MVKOcclusionQueryPool* queryPool = nullptr;
		uint32_t query = 0;
		uint32_t visibilityBufferOffset = 0;

		OcclusionQueryLocation(MVKOcclusionQueryPool* qPool, uint32_t qIdx, uint32_t vbOfst)
		: queryPool(qPool), query(qIdx), visibilityBufferOffset(vbOfst) {}

	} OcclusionQueryLocation;

	struct CopyFence {
		id<MTLFence> read;
		id<MTLFence> write;
	};

	id<MTLFence> _lastFenceUpdate = nullptr;
	// Max 3 Fences:
	// [        |        ] <- buffer
	//     00000 11111111 <loop around, update fences>
	//  222 <can't write more without starting a new render pass>
	CopyFence _copyFences[3];
	MVKSmallVector<OcclusionQueryLocation> _mtlRenderPassQueries;
	/// The pool of the current active query.
	MVKOcclusionQueryPool* _currentPool = nullptr;
	/// The index of the current active query.
	uint32_t _currentQueryIndex = 0;
	/// The visibility result mode of the current active query.
	uint8_t _currentVisibilityResultMode = MTLVisibilityResultModeDisabled;
	/// The visibility result mode of the current Metal render pass.
	uint8_t _metalVisibilityResultMode = MTLVisibilityResultModeDisabled;
	/// The number of fences that need to be waited on by the result copy shader.
	uint8_t _numCopyFences = 0;
	/// If true, accumulation will be run at the end of the next render pass.
	bool _shouldAccumulate = false;
};

/** Test diagnostic knob skipping cold IOSurface-backed texture useResource emission. */
bool mvkDescTestNoIOSurfaceUseResource();



