/*
 * MVKCommandEncoderState.mm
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
#include "MVKCommandEncoderState.h"
#include "MVKCommandEncodingPool.h"
#include "MVKCommandBuffer.h"
#include "MVKImage.h"
#include "MVKRenderPass.h"
#include "MVKPipeline.h"
#include "MVKQueryPool.h"
#include "MVKAccelerationStructure.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"

using namespace std;

#pragma mark - Test knobs

// MVK_ENCSTATE_TEST_POISON_DESC_SETS=1 fills MVKVulkanCommonEncoderState::_descriptorSets with
// 0xAB bytes at construction, undoing the `= {}` default zero-initialization.
//
// ⚠ POISON, NOT "DELETE THE `= {}`", AND THE DIFFERENCE IS THE WHOLE POINT. Removing the
// initializer leaves indeterminate bytes, and indeterminate bytes on a freshly-faulted stack page
// are very frequently ZERO — so the naive diagnostic reproduces the fixed behaviour and the
// gate goes green on the violation it exists to catch. 0xABABABABABABABAB is non-canonical on
// arm64, so the fault is deterministic rather than lucky.
//
// This only reaches anything through the loop at :750, which visits index i only when
// `descriptorSetData` has bit i — set at the corresponding implementation solely when
// `isArgBuf[i] && isUsed[i]`. Hence the probe's two hard pins: the shader must REFERENCE the
// unbound set, and MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS must be ON.
static bool mvkEncStatePoisonDescSets() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool poison = [] {
		const char* s = getenv("MVK_ENCSTATE_TEST_POISON_DESC_SETS");
		return mvkTestKnobOn(s);
	}();
	return poison;
#else
	return false;
#endif
}

// MVK_ENCSTATE_TEST_NO_BINDOP_NULL_GUARD=1 removes the `if ( !set ) { continue; }` guard in
// executeBindOps. A bind script names (set, binding) pairs the SHADER uses; the
// app is free never to have bound that set, and the very next statement reads `set->cpuBuffer`.
// With the guard gone that is a load at a fixed small offset from null — a deterministic fault,
// which is exactly why this knob exists rather than a value assertion.
//
// ⚠ REACHABLE ONLY WHERE A BIND SCRIPT HAS OPS, which is separate from argument-buffer descriptor-set checks.
// MVKPipelineLayout::populateBindOperations emits ops for a set only when that set's layout is
// `MVKArgumentBufferMode::Off` (the direct-bind ops) or when the device has no residency set (the
// useResource ops). With argument buffers ON and a residency set present — this machine's default
// — an argument-buffer set contributes NO ops at all. The probe's `bindscript` arm therefore pins
// MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0, the OPPOSITE of argument-buffer descriptor-set checks, and refuses to
// run on the wrong pin rather than passing vacuously.
//
// MEASURED, not reasoned: this knob armed on the same probe with
// MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=1 exits 0 three times out of three, and with =0 dies on
// SIGSEGV five times out of five. Without the pin the fault-injection arm would have been a silent pass.
static bool mvkEncStateNoBindOpNullGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_ENCSTATE_TEST_NO_BINDOP_NULL_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

bool mvkDescTestNoIOSurfaceUseResource() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool skip = [] {
		const char* s = getenv("MVK_DESC_TEST_NO_IOSURFACE_USERESOURCE");
		return mvkTestKnobOn(s);
	}();
	return skip;
#else
	return false;
#endif
}

bool mvkAtomic64TestNoLockBufUseResource() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool skip = [] {
		const char* s = getenv("MVK_ATOMIC64_TEST_NO_LOCKBUF_USERESOURCE");
		return mvkTestKnobOn(s);
	}();
	return skip;
#else
	return false;
#endif
}

static bool mvkEncStateTestSkipLayoutGrowthInvalidate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool skip = [] {
		const char* s = getenv("MVK_ENCSTATE_TEST_SKIP_LAYOUT_GROWTH_INVALIDATE");
		return mvkTestKnobOn(s);
	}();
	return skip;
#else
	return false;
#endif
}

#if MVK_USE_METAL_PRIVATE_API
// An extension of the MTLRenderCommandEncoder protocol to declare the setLineWidth: method.
@protocol MVKMTLRenderCommandEncoder <MTLRenderCommandEncoder>
- (void)setLineWidth:(float)width;
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index;
- (void)setProvokingVertexMode:(NSUInteger)mode;
@end
#endif

#pragma mark - Resource Binder Structs

static MTLRenderStages getMTLStages(MVKResourceUsageStages stages, bool supportsMeshStages) {
	switch (stages) {
		case MVKResourceUsageStages::Vertex:   return MTLRenderStageVertex;
		case MVKResourceUsageStages::Fragment: return MTLRenderStageFragment;
		case MVKResourceUsageStages::Mesh:     return supportsMeshStages ? MTLRenderStageMesh : 0;
		case MVKResourceUsageStages::Object:   return supportsMeshStages ? MTLRenderStageObject : 0;	// task stage
		case MVKResourceUsageStages::All:
			return MTLRenderStageVertex | MTLRenderStageFragment |
				   (supportsMeshStages ? (MTLRenderStageMesh | MTLRenderStageObject) : 0);
		case MVKResourceUsageStages::Count:    break;
	}
	assert(0);
	return 0;
}

static void useResourceGraphics(id<MTLCommandEncoder> encoder, id<MTLResource> resource, MTLResourceUsage usage, MVKResourceUsageStages stages, bool supportsMeshStages) {
	MTLRenderStages mtlStages = getMTLStages(stages, supportsMeshStages);
	if (mtlStages != 0) {
		[static_cast<id<MTLRenderCommandEncoder>>(encoder) useResource:resource usage:usage stages:mtlStages];
	}
}

static void useResourceCompute(id<MTLCommandEncoder> encoder, id<MTLResource> resource, MTLResourceUsage usage, MVKResourceUsageStages stages, bool /*supportsMeshStages*/) {
	[static_cast<id<MTLComputeCommandEncoder>>(encoder) useResource:resource usage:usage];
}

struct MVKFragmentBinder {
	static SEL selSetBytes()   { return @selector(setFragmentBytes:length:atIndex:); }
	static SEL selSetBuffer()  { return @selector(setFragmentBuffer:offset:atIndex:); }
	static SEL selSetOffset()  { return @selector(setFragmentBufferOffset:atIndex:); }
	static SEL selSetTexture() { return @selector(setFragmentTexture:atIndex:); }
	static SEL selSetSampler() { return @selector(setFragmentSamplerState:atIndex:); }
	static MVKResourceBinder::UseResource useResource() { return useResourceGraphics; }
	static void setBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
		[encoder setFragmentBuffer:buffer offset:offset atIndex:index];
	}
	static void setBufferOffset(id<MTLRenderCommandEncoder> encoder, NSUInteger offset, NSUInteger index) {
		[encoder setFragmentBufferOffset:offset atIndex:index];
	}
	static void setBytes(id<MTLRenderCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) {
		[encoder setFragmentBytes:bytes length:length atIndex:index];
	}
	static void setTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
		[encoder setFragmentTexture:texture atIndex:index];
	}
	static void setSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
		[encoder setFragmentSamplerState:sampler atIndex:index];
	}
};

struct MVKVertexBinder {
	static SEL selSetBytes()   { return @selector(setVertexBytes:length:atIndex:); }
	static SEL selSetBuffer()  { return @selector(setVertexBuffer:offset:atIndex:); }
	static SEL selSetOffset()  { return @selector(setVertexBufferOffset:atIndex:); }
	static SEL selSetTexture() { return @selector(setVertexTexture:atIndex:); }
	static SEL selSetSampler() { return @selector(setVertexSamplerState:atIndex:); }
	static MVKResourceBinder::UseResource useResource() { return useResourceGraphics; }
	static SEL selSetBufferDynamic() { return @selector(setVertexBuffer:offset:attributeStride:atIndex:); }
	static SEL selSetOffsetDynamic() { return @selector(setVertexBufferOffset:attributeStride:atIndex:); }
	static void setBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
		[encoder setVertexBuffer:buffer offset:offset atIndex:index];
	}
	static void setBufferOffset(id<MTLRenderCommandEncoder> encoder, NSUInteger offset, NSUInteger index) {
		[encoder setVertexBufferOffset:offset atIndex:index];
	}
	static void setBufferDynamic(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride, NSUInteger index) {
		[encoder setVertexBuffer:buffer offset:offset attributeStride:stride atIndex:index];
	}
	static void setBufferOffsetDynamic(id<MTLRenderCommandEncoder> encoder, NSUInteger offset, NSUInteger stride, NSUInteger index) {
		[encoder setVertexBufferOffset:offset attributeStride:stride atIndex:index];
	}
	static void setBytes(id<MTLRenderCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) {
		[encoder setVertexBytes:bytes length:length atIndex:index];
	}
	static void setTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
		[encoder setVertexTexture:texture atIndex:index];
	}
	static void setSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
		[encoder setVertexSamplerState:sampler atIndex:index];
	}
};

// The mesh stage of an emulated geometry pipeline (Emulated geometry shader). Metal has no
// setMeshAccelerationStructure; the supported GS class can never bind one, so that selector is
// registered by name only — hitting it would raise a clearly-named unrecognized-selector error.
struct MVKMeshBinder {
	static SEL selSetBytes()   { return @selector(setMeshBytes:length:atIndex:); }
	static SEL selSetBuffer()  { return @selector(setMeshBuffer:offset:atIndex:); }
	static SEL selSetOffset()  { return @selector(setMeshBufferOffset:atIndex:); }
	static SEL selSetTexture() { return @selector(setMeshTexture:atIndex:); }
	static SEL selSetSampler() { return @selector(setMeshSamplerState:atIndex:); }
	static MVKResourceBinder::UseResource useResource() { return useResourceGraphics; }
	static void setBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
		[encoder setMeshBuffer:buffer offset:offset atIndex:index];
	}
	static void setBufferOffset(id<MTLRenderCommandEncoder> encoder, NSUInteger offset, NSUInteger index) {
		[encoder setMeshBufferOffset:offset atIndex:index];
	}
	static void setBytes(id<MTLRenderCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) {
		[encoder setMeshBytes:bytes length:length atIndex:index];
	}
	static void setTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
		[encoder setMeshTexture:texture atIndex:index];
	}
	static void setSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
		[encoder setMeshSamplerState:sampler atIndex:index];
	}
};

// The object (task) stage of an app VK_EXT_mesh_shader pipeline (VK_EXT_mesh_shader). Mirrors
// MVKMeshBinder on the Metal object encoder selectors. As with the mesh stage, Metal has no
// setObjectAccelerationStructure documented for all SDKs, so that selector is registered by name.
struct MVKObjectBinder {
	static SEL selSetBytes()   { return @selector(setObjectBytes:length:atIndex:); }
	static SEL selSetBuffer()  { return @selector(setObjectBuffer:offset:atIndex:); }
	static SEL selSetOffset()  { return @selector(setObjectBufferOffset:atIndex:); }
	static SEL selSetTexture() { return @selector(setObjectTexture:atIndex:); }
	static SEL selSetSampler() { return @selector(setObjectSamplerState:atIndex:); }
	static MVKResourceBinder::UseResource useResource() { return useResourceGraphics; }
	static void setBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
		[encoder setObjectBuffer:buffer offset:offset atIndex:index];
	}
	static void setBufferOffset(id<MTLRenderCommandEncoder> encoder, NSUInteger offset, NSUInteger index) {
		[encoder setObjectBufferOffset:offset atIndex:index];
	}
	static void setBytes(id<MTLRenderCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) {
		[encoder setObjectBytes:bytes length:length atIndex:index];
	}
	static void setTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
		[encoder setObjectTexture:texture atIndex:index];
	}
	static void setSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
		[encoder setObjectSamplerState:sampler atIndex:index];
	}
};

struct MVKComputeBinder {
	static SEL selSetBytes()   { return @selector(setBytes:length:atIndex:); }
	static SEL selSetBuffer()  { return @selector(setBuffer:offset:atIndex:); }
	static SEL selSetOffset()  { return @selector(setBufferOffset:atIndex:); }
	static SEL selSetTexture() { return @selector(setTexture:atIndex:); }
	static SEL selSetSampler() { return @selector(setSamplerState:atIndex:); }
	static MVKResourceBinder::UseResource useResource() { return useResourceCompute; }
	static SEL selSetBufferDynamic() { return @selector(setBuffer:offset:attributeStride:atIndex:); }
	static SEL selSetOffsetDynamic() { return @selector(setBufferOffset:attributeStride:atIndex:); }
	static void setBuffer(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
		[encoder setBuffer:buffer offset:offset atIndex:index];
	}
	static void setBufferOffset(id<MTLComputeCommandEncoder> encoder, NSUInteger offset, NSUInteger index) {
		[encoder setBufferOffset:offset atIndex:index];
	}
	static void setBufferDynamic(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride, NSUInteger index) {
		[encoder setBuffer:buffer offset:offset attributeStride:stride atIndex:index];
	}
	static void setBufferOffsetDynamic(id<MTLComputeCommandEncoder> encoder, NSUInteger offset, NSUInteger stride, NSUInteger index) {
		[encoder setBufferOffset:offset attributeStride:stride atIndex:index];
	}
	static void setBytes(id<MTLComputeCommandEncoder> encoder, const void* bytes, NSUInteger length, NSUInteger index) {
		[encoder setBytes:bytes length:length atIndex:index];
	}
	static void setTexture(id<MTLComputeCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
		[encoder setTexture:texture atIndex:index];
	}
	static void setSampler(id<MTLComputeCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
		[encoder setSamplerState:sampler atIndex:index];
	}
};

template <typename T> struct ResourceBinderTable {
	T values[static_cast<uint32_t>(T::Stage::Count)];
	constexpr const T& operator[](typename T::Stage stage) const {
		assert(stage < T::Stage::Count);
		return values[static_cast<uint32_t>(stage)];
	}
	constexpr T& operator[](typename T::Stage stage) {
		assert(stage < T::Stage::Count);
		return values[static_cast<uint32_t>(stage)];
	}
};

static ResourceBinderTable<MVKResourceBinder> GenResourceBinders() {
	ResourceBinderTable<MVKResourceBinder> res = {};
	res[MVKResourceBinder::Stage::Vertex]   = MVKResourceBinder::Create<MVKVertexBinder>();
	res[MVKResourceBinder::Stage::Fragment] = MVKResourceBinder::Create<MVKFragmentBinder>();
	res[MVKResourceBinder::Stage::Mesh]     = MVKResourceBinder::Create<MVKMeshBinder>();
	res[MVKResourceBinder::Stage::Object]   = MVKResourceBinder::Create<MVKObjectBinder>();
	res[MVKResourceBinder::Stage::Compute]  = MVKResourceBinder::Create<MVKComputeBinder>();
	return res;
}

static ResourceBinderTable<MVKVertexBufferBinder> GenVertexBufferBinders() {
	ResourceBinderTable<MVKVertexBufferBinder> res = {};
	res[MVKVertexBufferBinder::Stage::Vertex]   = MVKVertexBufferBinder::Create<MVKVertexBinder>();
	res[MVKVertexBufferBinder::Stage::Compute]  = MVKVertexBufferBinder::Create<MVKComputeBinder>();
	return res;
}

const MVKResourceBinder& MVKResourceBinder::Get(Stage stage) {
	static const ResourceBinderTable<MVKResourceBinder> table = GenResourceBinders();
	return table[stage];
}

const MVKVertexBufferBinder& MVKVertexBufferBinder::Get(Stage stage) {
	static const ResourceBinderTable<MVKVertexBufferBinder> table = GenVertexBufferBinders();
	return table[stage];
}

#pragma mark - Resource Binding Functions

template <typename Binder, typename Encoder>
static void bindBuffer(Encoder encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index,
                       MVKStageResourceBits& exists, MVKStageResourceBindings& bindings, const Binder& binder) {
	assert(index < kMVKMaxBufferCount);
	if (buffer) {
		if (!exists.buffers.get(index) || bindings.buffers[index].buffer != buffer) {
			exists.buffers.set(index);
			binder.setBuffer(encoder, buffer, offset, index);
			bindings.buffers[index] = { buffer, offset };
		} else if (bindings.buffers[index].offset != offset) {
			binder.setBufferOffset(encoder, offset, index);
			bindings.buffers[index].offset = offset;
		}
	} else if (exists.buffers.get(index)) {
		exists.buffers.clear(index);
		binder.setBuffer(encoder, nil, 0, index);
	}
}

template <typename Binder, typename Encoder>
static void bindBytes(Encoder encoder, const void* data, size_t size, NSUInteger index,
                      MVKStageResourceBits& exists, MVKStageResourceBindings& bindings, const Binder& binder) {
	assert(index < kMVKMaxBufferCount);
	exists.buffers.set(index);
	bindings.buffers[index] = MVKStageResourceBindings::InvalidBuffer();
	binder.setBytes(encoder, data, size, index);
}

template <bool DynamicStride>
static void bindVertexBuffer(id<MTLCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, uint32_t stride, NSUInteger index,
                             MVKStageResourceBits& exists, MVKStageResourceBindings& bindings, const MVKVertexBufferBinder& binder) {
	assert(index < kMVKMaxBufferCount);
	VkDeviceSize offsetLookup = offset;
	if constexpr (DynamicStride)
		offsetLookup ^= static_cast<VkDeviceSize>(stride ^ (1u << 31)) << 32;
	if (!exists.buffers.get(index) || bindings.buffers[index].buffer != buffer) {
		exists.buffers.set(index);
		if constexpr (DynamicStride)
			binder.setBufferDynamic(encoder, buffer, offset, stride, index);
		else
			binder.setBuffer(encoder, buffer, offset, index);
		bindings.buffers[index] = { buffer, offsetLookup };
	} else if (bindings.buffers[index].offset != offsetLookup) {
		if constexpr (DynamicStride)
			binder.setBufferOffsetDynamic(encoder, offset, stride, index);
		else
			binder.setBufferOffset(encoder, offset, index);
		bindings.buffers[index].offset = offsetLookup;
	}
}

template <typename Binder, typename Encoder>
static void bindTexture(Encoder encoder, id<MTLTexture> texture, NSUInteger index,
                        MVKStageResourceBits& exists, MVKStageResourceBindings& bindings, const Binder& binder) {
	assert(index < kMVKMaxTextureCount);
	if (!exists.textures.get(index) || bindings.textures[index] != texture) {
		exists.textures.set(index);
		binder.setTexture(encoder, texture, index);
		bindings.textures[index] = texture;
	}
}

template <typename Binder, typename Encoder>
static void bindSampler(Encoder encoder, id<MTLSamplerState> sampler, NSUInteger index,
                        MVKStageResourceBits& exists, MVKStageResourceBindings& bindings, const Binder& binder) {
	assert(index < kMVKMaxSamplerCount);
	if (!exists.samplers.get(index) || bindings.samplers[index] != sampler) {
		exists.samplers.set(index);
		binder.setSampler(encoder, sampler, index);
		bindings.samplers[index] = sampler;
	}
}

static uint32_t getCPUMetaOffset(MVKDescriptorCPULayout layout) {
	switch (layout) {
		case MVKDescriptorCPULayout::OneIDMeta:  return offsetof(MVKCPUDescriptorOneIDMeta,  meta);
		case MVKDescriptorCPULayout::OneID2Meta: return offsetof(MVKCPUDescriptorOneID2Meta, meta);
		case MVKDescriptorCPULayout::TwoIDMeta:  return offsetof(MVKCPUDescriptorTwoIDMeta,  meta);
		case MVKDescriptorCPULayout::TwoID2Meta: return offsetof(MVKCPUDescriptorTwoID2Meta, meta);
		case MVKDescriptorCPULayout::None:
		case MVKDescriptorCPULayout::OneID:
		case MVKDescriptorCPULayout::InlineData:
			return 0;
	}
}

enum class ImplicitBufferData {
	BufferSize,
	TextureSwizzle,
};

static bool isTexelBuffer(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
			return true;
		default:
			return false;
	}
}
static bool isImage(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
			return true;
		default:
			return false;
	}
}

// `BufferSize` fills the per-descriptor metadata array (`spvDescMeta`, an 8-byte
// record per Metal buffer index); `TextureSwizzle` still fills a plain uint array.  The element
// type follows the data kind so neither can be written through the other's width.
template <ImplicitBufferData DataType>
struct ImplicitBufferElement;
template <> struct ImplicitBufferElement<ImplicitBufferData::BufferSize>     { using type = MVKDescriptorGPUMeta; };
template <> struct ImplicitBufferElement<ImplicitBufferData::TextureSwizzle> { using type = uint32_t; };

// texelOffsetAndFlags is a reserved zero again: both the residual and null bit
// were its two fields and both features are gone.
// The discriminator toggle substitutes an unbounded range here, so that with argument
// buffers OFF the same experiment is available as on the argument-buffer path
// (MVKDescriptorSet.mm). See mvkRobustBufferAccessTestUnboundedSizes() in MVKDevice.h.
static inline void writeImplicitBufferWord(MVKDescriptorGPUMeta& dst, uint32_t value) {
	dst = { mvkRobustBufferAccessTestUnboundedSizes() ? UINT32_MAX : value, 0 };
}
static inline void writeImplicitBufferWord(uint32_t& dst, uint32_t value) { dst = value; }


template <ImplicitBufferData DataType>
static void bindImplicitBufferData(typename ImplicitBufferElement<DataType>::type* target, MVKDescriptorSetLayout* layout, const void* descriptor, VkShaderStageFlags stage, uint32_t variableCount) {
	for (const auto& binding : layout->bindings()) {
		uint32_t count = binding.isVariable() ? variableCount : binding.descriptorCount;
		assert(count <= binding.descriptorCount);
		if (!count)
			continue;
		if (!mvkIsAnyFlagEnabled(binding.stageFlags, stage))
			continue;
		if (DataType == ImplicitBufferData::BufferSize && binding.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
			// Inline uniform blocks are bound as one buffer of size descriptorCount
			writeImplicitBufferWord(*target++, count);
			continue;
		}
		uint32_t perDescCount;
		switch (DataType) {
			case ImplicitBufferData::BufferSize:     perDescCount = binding.perDescriptorResourceCount.buffer;  break;
			case ImplicitBufferData::TextureSwizzle: perDescCount = binding.perDescriptorResourceCount.texture; break;
		}
		if (perDescCount == 0)
			continue;
		size_t stride = descriptorCPUSize(binding.cpuLayout);
		size_t metaOff = getCPUMetaOffset(binding.cpuLayout);
		if (DataType == ImplicitBufferData::TextureSwizzle && isTexelBuffer(binding.descriptorType)) {
			mvkClear(target, count);
		} else if (metaOff == 0) {
			// an acceleration-structure binding reaches here with count.buffer == 1 and a
			// OneID layout whose meta offset is 0, so it has no size to publish.  A zero record is
			// the honest answer (the shader never reads a size for an AS), and the assert that used
			// to fire on it was wrong about "all buffers".
			assert((DataType != ImplicitBufferData::BufferSize ||
			        binding.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) &&
			       "All buffers should have metadata");
			mvkClear(target, count);
		} else {
			const char* base = static_cast<const char*>(descriptor) + binding.cpuOffset + metaOff;
			for (uint32_t i = 0; i < count; i++, base += stride) {
				switch (DataType) {
					case ImplicitBufferData::BufferSize:
						// These are all at the same offset so the compiler should turn this into a single load
						if (isTexelBuffer(binding.descriptorType))
							writeImplicitBufferWord(target[i], reinterpret_cast<const MVKDescriptorMetaTexelBuffer*>(base)->size);
						else if (isImage(binding.descriptorType))
							writeImplicitBufferWord(target[i], reinterpret_cast<const MVKDescriptorMetaImage*>(base)->size);
						else
							writeImplicitBufferWord(target[i], reinterpret_cast<const MVKDescriptorMetaBuffer*>(base)->size);
						break;
					case ImplicitBufferData::TextureSwizzle:
						writeImplicitBufferWord(target[i], reinterpret_cast<const MVKDescriptorMetaImage*>(base)->swizzle);
						break;
				}
			}
		}
		target += perDescCount * count;
	}
}

struct MVKDescriptorSetLayoutScanResult {
	bool hasOffModeSet = false;
	bool hasGSDirectBindSet = false;
};

static MVKDescriptorSetLayoutScanResult scanDescriptorSetLayouts(MVKPipelineLayout* layout, uint32_t firstSet, uint32_t setCount, bool checkGSDirectBind) {
	MVKDescriptorSetLayoutScanResult res;
	if (!layout) {
		res.hasOffModeSet = true;
		return res;
	}
	const size_t layoutSetCount = layout->getDescriptorSetCount();
	for (uint32_t i = 0; i < setCount; i++) {
		MVKDescriptorSetLayout* dsl = (firstSet + i < layoutSetCount) ? layout->getDescriptorSetLayout(firstSet + i) : nullptr;
		if (!dsl || dsl->argBufMode() == MVKArgumentBufferMode::Off) {
			res.hasOffModeSet = true;
			if (!checkGSDirectBind || res.hasGSDirectBindSet) { break; }
		} else if (checkGSDirectBind && dsl->hasGeometryDirectBindBindings()) {
			res.hasGSDirectBindSet = true;
			if (res.hasOffModeSet) { break; }
		}
	}
	return res;
}

static inline bool descriptorSetsHaveOffModeSet(MVKPipelineLayout* layout, uint32_t firstSet, uint32_t setCount) {
	if (!layout) { return true; }
	const size_t layoutSetCount = layout->getDescriptorSetCount();
	for (uint32_t i = 0; i < setCount; i++) {
		MVKDescriptorSetLayout* dsl = (firstSet + i < layoutSetCount) ? layout->getDescriptorSetLayout(firstSet + i) : nullptr;
		if (!dsl || dsl->argBufMode() == MVKArgumentBufferMode::Off) {
			return true;
		}
	}
	return false;
}

static void bindDescriptorSets(MVKImplicitBufferData& target,
                               MVKShaderStage stage,
                               MVKPipelineLayout* layout,
                               uint32_t firstSet, uint32_t setCount, MVKDescriptorSet*const* sets,
                               uint32_t dynamicOffsetCount, const uint32_t* dynamicOffsets) {
	[[maybe_unused]] const uint32_t* dynamicOffsetsEnd = dynamicOffsets + dynamicOffsetCount;
	// the MASK form. This one value feeds the dynamic-offset copy filter below AND
	// bindImplicitBufferData()'s per-binding filter, so a MESH-only binding is invisible to both
	// under the single-bit form.
	VkShaderStageFlags vkStage = mvkVkShaderStageFlagsFromMVKShaderStage(stage);
	for (uint32_t i = 0; i < setCount; i++) {
		MVKDescriptorSet* set = sets[i];
		MVKDescriptorSetLayout* setLayout = layout->getDescriptorSetLayout(firstSet + i);
		if (set == nullptr) [[unlikely]] {
			dynamicOffsets += setLayout->dynamicOffsetCount(0);
			continue;
		}
		const MVKShaderStageResourceBinding& offsets = layout->getResourceBindingOffsets(firstSet + i).stages[stage];
		const MVKShaderStageResourceBinding& stride = setLayout->totalResourceCount().stages[stage];
		uint32_t varCount = set->variableDescriptorCount;
		if (uint32_t count = setLayout->dynamicOffsetCount(varCount)) {
			if (stride.dynamicOffsetBufferIndex) {
				mvkEnsureSize(target.dynamicOffsets, offsets.dynamicOffsetBufferIndex + stride.dynamicOffsetBufferIndex);
				uint32_t* write = &target.dynamicOffsets[offsets.dynamicOffsetBufferIndex];
				for (const auto& binding : setLayout->bindings()) {
					if (!binding.perDescriptorResourceCount.dynamicOffset)
						continue;
					if (binding.stageFlags & vkStage) {
						mvkCopy(write, dynamicOffsets, binding.descriptorCount);
						write += binding.descriptorCount;
					}
					dynamicOffsets += binding.descriptorCount;
				}
			} else {
				// None of the dynamic offsets are bound to this stage
				dynamicOffsets += count;
			}
		}
		if (setLayout->argBufMode() == MVKArgumentBufferMode::Off) {
			// If we grab these now, we can be guaranteed the sets are valid
			// If we wait until draw time, we can only be guaranteed statically used sets are valid
			if (!layout->getMetalFeatures().nativeTextureSwizzle && stride.textureIndex) {
				mvkEnsureSize(target.textureSwizzles, offsets.textureIndex + stride.textureIndex);
				bindImplicitBufferData<ImplicitBufferData::TextureSwizzle>(&target.textureSwizzles[offsets.textureIndex], setLayout, set->cpuBuffer, vkStage, varCount);
			}
			if (stride.bufferIndex) {
				mvkEnsureSize(target.bufferSizes, offsets.bufferIndex + stride.bufferIndex);
				bindImplicitBufferData<ImplicitBufferData::BufferSize>(&target.bufferSizes[offsets.bufferIndex], setLayout, set->cpuBuffer, vkStage, varCount);
			}
		}
	}
	assert(dynamicOffsets == dynamicOffsetsEnd && "All dynamic offsets should have been used, and no more than that");
}

static void bindRTDynamicOffsets(MVKImplicitBufferData& target,
                                 MVKPipelineLayout* layout,
                                 uint32_t firstSet, uint32_t setCount,
                                 MVKDescriptorSet*const* sets,
                                 uint32_t dynamicOffsetCount, const uint32_t* dynamicOffsets) {
	uint32_t rtTotal = layout->getRTDynamicOffsetTotalCount();
	if (rtTotal > 0) {
		mvkEnsureSize(target.dynamicOffsets, rtTotal);
	}
	uint32_t dynOffsetIdx = 0;
	for (uint32_t i = 0; i < setCount; i++) {
		uint32_t setIdx = firstSet + i;
		MVKDescriptorSet* set = sets[i];
		MVKDescriptorSetLayout* setLayout = layout->getDescriptorSetLayout(setIdx);
		uint32_t varCount = set ? set->variableDescriptorCount : 0;
		uint32_t setDynCount = setLayout->dynamicOffsetCount(varCount);
		if (!setDynCount) { continue; }
		uint32_t rtBase = layout->getRTDynamicOffsetBase(setIdx);
		uint32_t rtCnt = layout->getRTDynamicOffsetCount(setIdx);
		if (rtCnt > 0) {
			uint32_t* write = &target.dynamicOffsets[rtBase];
			[[maybe_unused]] uint32_t* writeEnd = write + rtCnt;
			for (const auto& binding : setLayout->bindings()) {
				if (!binding.isDynamicBuffer() || !binding.descriptorCount) { continue; }
				if (mvkIsAnyFlagEnabled(binding.stageFlags, kMVKShaderStageRayTracingMask)) {
					assert(write + binding.descriptorCount <= writeEnd && dynOffsetIdx + binding.descriptorCount <= dynamicOffsetCount);
					mvkCopy(write, dynamicOffsets + dynOffsetIdx, binding.descriptorCount);
					write += binding.descriptorCount;
				}
				dynOffsetIdx += binding.descriptorCount;
			}
			assert(write == writeEnd);
		} else {
			dynOffsetIdx += setDynCount;
		}
	}
	assert(dynOffsetIdx == dynamicOffsetCount && "All dynamic offsets should have been used, and no more than that");
}

static void bindImmediateData(id<MTLCommandEncoder> encoder,
                              MVKCommandEncoder& mvkEncoder,
                              const uint8_t* data, size_t size,
                              uint32_t idx,
                              const MVKResourceBinder& RESTRICT binder) {
	if (size < 4096) {
		binder.setBytes(encoder, data, size, idx);
	} else {
		const MVKMTLBufferAllocation* alloc = mvkEncoder.copyToTempMTLBufferAllocation(data, size);
		binder.setBuffer(encoder, alloc->_mtlBuffer, alloc->_offset, idx);
	}
}

// templated on the element so the `spvDescMeta` array (an 8-byte record per Metal
// buffer index) and the plain uint swizzle array both bind at their own width — `byteSize()` is
// what decides how many bytes reach the shader, so the width follows the declared element type
// and cannot drift from it.
template <typename T>
static void bindImmediateData(id<MTLCommandEncoder> encoder,
                              MVKCommandEncoder& mvkEncoder,
                              MVKArrayRef<const T> data,
                              uint32_t idx,
                              const MVKResourceBinder& RESTRICT binder) {
	bindImmediateData(encoder, mvkEncoder, reinterpret_cast<const uint8_t*>(data.data()), data.byteSize(), idx, binder);
}

/** Updates a value at the given index in the given vector, resizing if needed. */
template<class V>
static void updateImplicitBuffer(V &contents, uint32_t index, uint32_t value) {
	if (index >= contents.size()) { contents.resize(index + 1); }
	contents[index] = value;
}

static constexpr bool isUseResource(MVKDescriptorBindOperationCode op) {
	switch (op) {
		case MVKDescriptorBindOperationCode::UseBufferWithLiveCheck:
		case MVKDescriptorBindOperationCode::UseTextureWithLiveCheck:
		case MVKDescriptorBindOperationCode::UseResource:
			return true;
		default:
			return false;
	}
}

template <MVKDescriptorBindOperationCode Op>
static void executeBindOp(id<MTLCommandEncoder> encoder,
                          MVKCommandEncoder& mvkEncoder,
                          const char* src, uint32_t count, size_t stride,
                          uint32_t target, const uint32_t* dynOffsets,
                          MVKResourceUsageStages useResourceStage,
                          MVKStageResourceBits& exists,
                          MVKStageResourceBindings& bindings,
                          const MVKResourceBinder& RESTRICT binder) {
	if (Op == MVKDescriptorBindOperationCode::BindBytes) {
		MVKStageResourceBindings::Buffer buffer = { reinterpret_cast<id<MTLBuffer>>(src), 0 };
		if (!exists.buffers.get(target) || bindings.buffers[target].buffer != buffer.buffer) {
			exists.buffers.set(target);
			bindings.buffers[target] = buffer;
			bindImmediateData(encoder, mvkEncoder, reinterpret_cast<const uint8_t*>(src), count, target, binder);
		}
		return;
	}
	MVKDevice* dev = mvkEncoder.getDevice();
	bool supportsMeshStages = false;
	if constexpr (Op == MVKDescriptorBindOperationCode::UseBufferWithLiveCheck ||
	              Op == MVKDescriptorBindOperationCode::UseTextureWithLiveCheck) {
		supportsMeshStages = mvkEncoder.getPhysicalDevice()->supportsMeshShaders();
	}
	for (uint32_t i = 0; i < count; i++, src += stride) {
		id resource = *reinterpret_cast<const id*>(src);
		switch (Op) {
			case MVKDescriptorBindOperationCode::BindBytes:
				assert(0); // Handled above
				break;
			case MVKDescriptorBindOperationCode::BindBuffer:
			case MVKDescriptorBindOperationCode::BindBufferDynamic:
			case MVKDescriptorBindOperationCode::BindBufferWithLiveCheck:
			case MVKDescriptorBindOperationCode::BindBufferDynamicWithLiveCheck: {
				static_assert(offsetof(MVKCPUDescriptorOneID2Meta, offset) == offsetof(MVKCPUDescriptorOneID2Meta, a) + sizeof(id), "For the pointer arithmetic below");
				static_assert(offsetof(MVKCPUDescriptorTwoID2Meta, offset) == offsetof(MVKCPUDescriptorTwoID2Meta, b) + sizeof(id), "For the pointer arithmetic below");
				uint64_t offset = *reinterpret_cast<const uint64_t*>(src + sizeof(id));
				if (Op == MVKDescriptorBindOperationCode::BindBufferDynamic || Op == MVKDescriptorBindOperationCode::BindBufferDynamicWithLiveCheck)
					offset += dynOffsets[i];
				if ((Op == MVKDescriptorBindOperationCode::BindBufferWithLiveCheck || Op == MVKDescriptorBindOperationCode::BindBufferDynamicWithLiveCheck) && resource) {
					id<MTLBuffer> buffer = resource;
					if (exists.buffers.get(target + i) && bindings.buffers[target + i].buffer == buffer) {
						if (offset != bindings.buffers[target + i].offset) {
							bindings.buffers[target + i].offset = offset;
							binder.setBufferOffset(encoder, offset, target + i);
						}
					} else if (auto live = dev->getLiveResources().isLive(buffer)) {
						exists.buffers.set(target + i);
						bindings.buffers[target + i] = { buffer, offset };
						binder.setBuffer(encoder, buffer, offset, target + i);
					}
				} else {
					bindBuffer(encoder, static_cast<id<MTLBuffer>>(resource), offset, target + i, exists, bindings, binder);
				}
				break;
			}

			case MVKDescriptorBindOperationCode::BindTexture:
				bindTexture(encoder, static_cast<id<MTLTexture>>(resource), target + i, exists, bindings, binder);
				break;

			case MVKDescriptorBindOperationCode::BindTextureWithLiveCheck:
				if (id<MTLTexture> tex = resource) {
					if (exists.textures.get(target + i) && bindings.textures[target + i] == resource) {
						// Already bound
					} else if (auto live = dev->getLiveResources().isLive(tex)) {
						exists.textures.set(target + i);
						bindings.textures[target + i] = tex;
						binder.setTexture(encoder, tex, target + i);
					}
				} else {
					bindTexture(encoder, nullptr, target + i, exists, bindings, binder);
				}
				break;

			case MVKDescriptorBindOperationCode::BindSampler:
				bindSampler(encoder, static_cast<id<MTLSamplerState>>(resource), target + i, exists, bindings, binder);
				break;

			case MVKDescriptorBindOperationCode::BindSamplerWithLiveCheck:
				if (id<MTLSamplerState> samp = resource) {
					if (exists.samplers.get(target + i) && bindings.samplers[target + i] == resource) {
						// Already bound
					} else if (auto live = dev->getLiveResources().isLive(samp)) {
						exists.samplers.set(target + i);
						bindings.samplers[target + i] = samp;
						binder.setSampler(encoder, samp, target + i);
					}
				} else {
					bindSampler(encoder, nullptr, target + i, exists, bindings, binder);
				}
				break;

			case MVKDescriptorBindOperationCode::BindAccelerationStructure: {
				// inline-header layout: the CPU slot holds
				// the MVKAccelerationStructure*; bind its storage MTLBuffer at the structure's
				// offset — through the object's one accessor pair — so the pointer the shader's
				// `const device ulong* <name>_ptr [[buffer(n)]]` argument receives IS the Vulkan
				// device address. ⚠ A null descriptor binds the device's NULL RANGE at offset 0,
				// never nil: the shader loads the structure's header through that
				// pointer unconditionally, and nil reads as address 0 — a fault where the contract
				// is a miss. The same substitute covers an unwritten slot (the CPU slot is zeroed
				// at allocation) and a structure whose storage buffer is not bound yet.
				// Occupies a Metal buffer slot, so it is tracked in the buffer bindings for
				// redundant-bind elimination, offset included.
				auto* as = *reinterpret_cast<MVKAccelerationStructure* const*>(src);
				id<MTLBuffer> asRange = as ? as->rangeMTLBuffer() : nil;
				MVKStageResourceBindings::Buffer bound = { asRange ? asRange : dev->getNullAccelerationStructureMTLBuffer(),
				                                           asRange ? (VkDeviceSize)as->rangeMTLBufferOffset() : 0 };
				if (!exists.buffers.get(target + i) || bindings.buffers[target + i] != bound) {
					exists.buffers.set(target + i);
					bindings.buffers[target + i] = bound;
					binder.setBuffer(encoder, bound.buffer, bound.offset, target + i);
				}
				break;
			}

			case MVKDescriptorBindOperationCode::UseResource:
				if (resource)
					mvkEncoder.getState().mtlShared()._useResource.add(resource, useResourceStage, target);
				break;

			case MVKDescriptorBindOperationCode::UseBufferWithLiveCheck:
			case MVKDescriptorBindOperationCode::UseTextureWithLiveCheck:
				if (resource) {
					MVKLiveList& list = Op == MVKDescriptorBindOperationCode::UseBufferWithLiveCheck ? dev->getLiveResources().buffers : dev->getLiveResources().textures;
					if (auto live = list.isLive(resource))
						mvkEncoder.getState().mtlShared()._useResource.addImmediate(resource, encoder, binder.useResource, useResourceStage, target,
																					supportsMeshStages);
				}
				break;
		}
	}
}

static inline bool mvkIsImageBindingDescriptorType(VkDescriptorType t) {
	return t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
	       t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
	       t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
	       t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

template <MVKDescriptorBindOperationCode Op>
static __attribute__((noinline)) void executeSwapchainTextureBindOp(
	id<MTLCommandEncoder> encoder,
	MVKCommandEncoder& mvkEncoder,
	const MVKResolvedOffSwapchainSet* swapSet,
	uint32_t bindingNum,
	uint8_t planeIdx,
	const char* src,
	uint32_t count,
	size_t stride,
	uint32_t target,
	MVKResourceUsageStages useResourceStage,
	MVKStageResourceBits& exists,
	MVKStageResourceBindings& bindings,
	const MVKResourceBinder& RESTRICT binder) {
	MVKDevice* dev = mvkEncoder.getDevice();
	const bool supportsMeshStages = (Op == MVKDescriptorBindOperationCode::UseResource ||
	                                 Op == MVKDescriptorBindOperationCode::UseTextureWithLiveCheck)
		? mvkEncoder.getPhysicalDevice()->supportsMeshShaders() : false;
	for (uint32_t i = 0; i < count; i++, src += stride) {
		if (const MVKResolvedSwapchainTex* swapEntry = swapSet->find(bindingNum, i, planeIdx)) {
			id<MTLTexture> tex = swapEntry->tex;
			if constexpr (Op == MVKDescriptorBindOperationCode::BindTexture ||
			              Op == MVKDescriptorBindOperationCode::BindTextureWithLiveCheck) {
				// Bypass MVKLiveResources::isLive() for swapchain/headless textures (not in live set).
				bindTexture(encoder, tex, target + i, exists, bindings, binder);
				if (tex) { mvkEncoder.transferRetainedIOSurfaceTexture([tex retain]); }
			} else if constexpr (Op == MVKDescriptorBindOperationCode::UseResource ||
			                     Op == MVKDescriptorBindOperationCode::UseTextureWithLiveCheck) {
				if (tex) {
					mvkEncoder.getState().mtlShared()._useResource.addImmediate(
						tex, encoder, binder.useResource, useResourceStage, target, supportsMeshStages);
					mvkEncoder.transferRetainedIOSurfaceTexture([tex retain]);
				}
			}
			continue;
		}
		id resource = *reinterpret_cast<const id*>(src);
		if constexpr (Op == MVKDescriptorBindOperationCode::BindTexture) {
			bindTexture(encoder, static_cast<id<MTLTexture>>(resource), target + i, exists, bindings, binder);
		} else if constexpr (Op == MVKDescriptorBindOperationCode::BindTextureWithLiveCheck) {
			if (id<MTLTexture> tex = resource) {
				if (exists.textures.get(target + i) && bindings.textures[target + i] == resource) {
					// Already bound
				} else if (auto live = dev->getLiveResources().isLive(tex)) {
					exists.textures.set(target + i);
					bindings.textures[target + i] = tex;
					binder.setTexture(encoder, tex, target + i);
				}
			} else {
				bindTexture(encoder, nullptr, target + i, exists, bindings, binder);
			}
		} else if constexpr (Op == MVKDescriptorBindOperationCode::UseResource) {
			if (resource) {
				mvkEncoder.getState().mtlShared()._useResource.add(resource, useResourceStage, target);
			}
		} else if constexpr (Op == MVKDescriptorBindOperationCode::UseTextureWithLiveCheck) {
			if (resource) {
				if (auto live = dev->getLiveResources().textures.isLive(resource)) {
					mvkEncoder.getState().mtlShared()._useResource.addImmediate(
						resource, encoder, binder.useResource, useResourceStage, target, supportsMeshStages);
				}
			}
		}
	}
}

static void executeBindOps(id<MTLCommandEncoder> encoder,
                           MVKCommandEncoder& mvkEncoder,
                           const MVKVulkanCommonEncoderState& common,
                           const MVKImplicitBufferData& implicitBufferData,
                           MVKArrayRef<const MVKDescriptorBindOperation> ops,
                           MVKResourceUsageStages useResourceStage,
                           MVKStageResourceBits& exists,
                           MVKStageResourceBindings& bindings,
                           const MVKResourceBinder& RESTRICT binder) {
	bool didUseResource = false;
	uint8_t swapCheckedMask = 0u;
	int32_t swapIdxBySlot[kMVKMaxDescriptorSetCount];
	auto resolveSwapSetForTexOp = [&](MVKDescriptorSet* set, uint32_t setSlot, const MVKDescriptorBinding& binding, uint32_t byteOff) -> const MVKResolvedOffSwapchainSet* {
		if (!mvkIsImageBindingDescriptorType(binding.descriptorType) ||
		    (byteOff % sizeof(id)) != 0u ||
		    (byteOff / sizeof(id)) >= binding.perDescriptorResourceCount.texture) {
			return nullptr;
		}
		if (!(swapCheckedMask & (1u << setSlot))) {
			swapCheckedMask |= static_cast<uint8_t>(1u << setSlot);
			const auto* sr = set->getColdRecords();
			swapIdxBySlot[setSlot] = (sr && sr->swapchainStageMask.load(std::memory_order_acquire) != 0u)
				? mvkEncoder.getOrResolveSwapchainOffSet(set, sr)
				: -1;
		}
		return (swapIdxBySlot[setSlot] >= 0) ? mvkEncoder.getResolvedOffSwapchainSetAt(swapIdxBySlot[setSlot]) : nullptr;
	};
	for (const MVKDescriptorBindOperation& op : ops) {
		MVKDescriptorSet* set = common._descriptorSets[op.set];
		// Same contract as the argument-buffer path in bindMetalResources: a bind script can name
		// a set the app never bound, and reading `set->cpuBuffer` below would walk a null (or,
		// before `_descriptorSets` was zero-initialized, an indeterminate) pointer.
		if ( !set && !mvkEncStateNoBindOpNullGuard() ) { continue; }
		uint32_t target = op.target;
		MVKDescriptorSetLayout* setLayout = common._layout->getDescriptorSetLayout(op.set);
		const MVKDescriptorBinding& binding = setLayout->bindings()[op.bindingIdx];
		const char* src = set->cpuBuffer ? (set->cpuBuffer + binding.cpuOffset + op.offset()) : nullptr;
		if (!src && op.opcode != MVKDescriptorBindOperationCode::BindImmutableSampler) { continue; }
		const uint32_t* dynOffs = implicitBufferData.dynamicOffsets.data() + op.target2;
		uint32_t count = binding.isVariable() ? set->variableDescriptorCount : binding.descriptorCount;
		size_t stride = descriptorCPUSize(binding.cpuLayout);

		if (isUseResource(op.opcode)) {
			// Unlike binds, useResource can't be undone by binding something else
			// So we can store a list of which resources have been used in a bit array and use that to early exit on repeat binds
			// Some resources (e.g. multi-planar textures) can require multiple bind ops to fully bind, mark in a separate pass after all bind ops have executed
			if (bindings.descriptorSetResourceUse[op.set].get(op.bindingIdx))
				continue;
			didUseResource = true;
		}

		switch (op.opcode) {
#define CASE(x) case MVKDescriptorBindOperationCode::x: \
				executeBindOp<MVKDescriptorBindOperationCode::x>( \
					encoder, mvkEncoder, src, count, stride, target, dynOffs, useResourceStage, exists, bindings, binder); \
				break;
			CASE(BindBytes)
			CASE(BindBuffer)
			CASE(BindBufferDynamic)
			case MVKDescriptorBindOperationCode::BindTexture:
				if (const auto* swapSet = resolveSwapSetForTexOp(set, op.set, binding, op.offset())) {
					executeSwapchainTextureBindOp<MVKDescriptorBindOperationCode::BindTexture>(
						encoder, mvkEncoder, swapSet, binding.binding, static_cast<uint8_t>(op.offset() / sizeof(id)),
						src, count, stride, target, useResourceStage, exists, bindings, binder);
				} else {
					executeBindOp<MVKDescriptorBindOperationCode::BindTexture>(
						encoder, mvkEncoder, src, count, stride, target, dynOffs, useResourceStage, exists, bindings, binder);
				}
				break;
			CASE(BindSampler)
			CASE(BindAccelerationStructure)
			CASE(BindBufferWithLiveCheck)
			CASE(BindBufferDynamicWithLiveCheck)
			case MVKDescriptorBindOperationCode::BindTextureWithLiveCheck:
				if (const auto* swapSet = resolveSwapSetForTexOp(set, op.set, binding, op.offset())) {
					executeSwapchainTextureBindOp<MVKDescriptorBindOperationCode::BindTextureWithLiveCheck>(
						encoder, mvkEncoder, swapSet, binding.binding, static_cast<uint8_t>(op.offset() / sizeof(id)),
						src, count, stride, target, useResourceStage, exists, bindings, binder);
				} else {
					executeBindOp<MVKDescriptorBindOperationCode::BindTextureWithLiveCheck>(
						encoder, mvkEncoder, src, count, stride, target, dynOffs, useResourceStage, exists, bindings, binder);
				}
				break;
			CASE(BindSamplerWithLiveCheck)
			case MVKDescriptorBindOperationCode::UseResource:
				if (setLayout->argBufMode() != MVKArgumentBufferMode::Metal3) {
					if (const auto* swapSet = resolveSwapSetForTexOp(set, op.set, binding, op.offset())) {
						executeSwapchainTextureBindOp<MVKDescriptorBindOperationCode::UseResource>(
							encoder, mvkEncoder, swapSet, binding.binding, static_cast<uint8_t>(op.offset() / sizeof(id)),
							src, count, stride, target, useResourceStage, exists, bindings, binder);
						break;
					}
				}
				executeBindOp<MVKDescriptorBindOperationCode::UseResource>(
					encoder, mvkEncoder, src, count, stride, target, dynOffs, useResourceStage, exists, bindings, binder);
				break;
			CASE(UseBufferWithLiveCheck)
			case MVKDescriptorBindOperationCode::UseTextureWithLiveCheck:
				if (setLayout->argBufMode() != MVKArgumentBufferMode::Metal3) {
					if (const auto* swapSet = resolveSwapSetForTexOp(set, op.set, binding, op.offset())) {
						executeSwapchainTextureBindOp<MVKDescriptorBindOperationCode::UseTextureWithLiveCheck>(
							encoder, mvkEncoder, swapSet, binding.binding, static_cast<uint8_t>(op.offset() / sizeof(id)),
							src, count, stride, target, useResourceStage, exists, bindings, binder);
						break;
					}
				}
				executeBindOp<MVKDescriptorBindOperationCode::UseTextureWithLiveCheck>(
					encoder, mvkEncoder, src, count, stride, target, dynOffs, useResourceStage, exists, bindings, binder);
				break;
#undef CASE
			case MVKDescriptorBindOperationCode::BindImmutableSampler: {
				MVKSampler*const* samplers = &setLayout->immutableSamplers()[binding.immSamplerIndex];
				for (uint32_t i = 0; i < count; i++)
					bindSampler(encoder, samplers[i]->getMTLSamplerState(), target + i, exists, bindings, binder);
				break;
			}
		}
	}

	if (didUseResource) {
		for (const MVKDescriptorBindOperation& op : ops) {
			if (isUseResource(op.opcode) && !bindings.descriptorSetResourceUse[op.set].get(op.bindingIdx))
				bindings.descriptorSetResourceUse[op.set].set(op.bindingIdx);
		}
	}
}

template <typename T, int N>
static MVKArrayRef<const T> getImplicitBindingData(const MVKSmallVector<T, N>& data, size_t limit) {
	return MVKArrayRef(data.data(), std::min(data.size(), limit));
}

static MVKResourceUsageStages getUseResourceStage(MVKMetalGraphicsStage stage) {
	// The single-stage enums are the same
	return static_cast<MVKResourceUsageStages>(stage);
}

/** Check if `add` is a subset of `current` */
static bool isCompatible(MVKResourceUsageStages current, MVKResourceUsageStages add) {
	if (current == add)
		return true;
	if (current == MVKResourceUsageStages::All)
		return true;
	return false;
}

static MVKResourceUsageStages combineStages(MVKResourceUsageStages a, MVKResourceUsageStages b) {
	if (a == b)
		return a;
	return MVKResourceUsageStages::All;
}

static VkShaderStageFlags mvkVkStageMaskForUseResourceStage(MVKResourceUsageStages useResourceStage,
                                                            MVKShaderStage vkStage,
                                                            const MVKResourceBinder& binder) {
	if (vkStage == kMVKShaderStageCompute) {
		return VK_SHADER_STAGE_COMPUTE_BIT;
	}
	if (&binder == &MVKResourceBinder::Compute()) {
		return VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
	}
	switch (useResourceStage) {
		case MVKResourceUsageStages::Vertex:
			return VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
		case MVKResourceUsageStages::Fragment:
			return VK_SHADER_STAGE_FRAGMENT_BIT;
		case MVKResourceUsageStages::Mesh:
			return VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_MESH_BIT_EXT;
		case MVKResourceUsageStages::Object:
			return VK_SHADER_STAGE_TASK_BIT_EXT;
		case MVKResourceUsageStages::All:
			return VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_TASK_BIT_EXT;
		case MVKResourceUsageStages::Count:
			break;
	}
	return 0;
}

__attribute__((noinline))
static void bindDescriptorSetIOSurfaceResources(id<MTLCommandEncoder> encoder,
                                                MVKCommandEncoder& mvkEncoder,
                                                const MVKDescriptorSetSamplerRecords* sr,
                                                VkShaderStageFlags srMask,
                                                MVKShaderStage vkStage,
                                                MVKResourceUsageStages useResourceStage,
                                                const MVKResourceBinder& binder) {
	if (!mvkEncoder.getDevice()->hasResidencySet() || mvkDescTestNoIOSurfaceUseResource()) { return; }
	const VkShaderStageFlags ioSurfStageMask = mvkVkStageMaskForUseResourceStage(useResourceStage, vkStage, binder);
	if (!ioSurfStageMask || ((srMask & (ioSurfStageMask | kMVKIOSurfForceReaderLockBit)) == 0)) { return; }

	struct IOSurfSnapshot {
		id<MTLTexture> tex;
		bool writable;
	};
	MVKSmallVector<IOSurfSnapshot, 8> snapshot;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		mvkRecordIOSurfReaderLockAcquired();
		for (uint32_t eIdx = 0, eCnt = sr->ioSurfaceCount; eIdx < eCnt; eIdx++) {
			const auto& e = sr->ioSurfaceEntries[eIdx];
			if (e.isSwapchainView) { continue; }
			if (e.stageFlags & ioSurfStageMask) {
				snapshot.push_back({ [e.mtlTexture retain], e.isWritable != 0 });
			}
		}
	}
	if (!snapshot.empty()) {
		MVKMetalSharedCommandEncoderState& shared = mvkEncoder.getState().mtlShared();
		const bool supportsMeshStages = mvkEncoder.getPhysicalDevice()->supportsMeshShaders();
		for (const auto& item : snapshot) {
			shared._useResource.addImmediate(item.tex, encoder, binder.useResource, useResourceStage, item.writable, supportsMeshStages);
			mvkEncoder.transferRetainedIOSurfaceTexture(item.tex);
		}
	}
}

static inline void mvkInvalidateOverwrittenDescSetSlot(MVKStageResourceBits& exists, NSUInteger index) {
	if (__builtin_expect(index < kMVKMaxDescriptorSetCount, 0)) {
		exists.descriptorSetData.clear(index);
	}
}

static __attribute__((noinline)) void bindDescriptorSetSwapchainMetal3(id<MTLCommandEncoder> encoder,
                                                                       MVKCommandEncoder& mvkEncoder,
                                                                       MVKDescriptorSet* set,
                                                                       const MVKDescriptorSetSamplerRecords* sr,
                                                                       VkShaderStageFlags swapMask,
                                                                       uint32_t bp,
                                                                       size_t idx,
                                                                       MVKShaderStage vkStage,
                                                                       MVKResourceUsageStages useResourceStage,
                                                                       MVKStageResourceBits& exists,
                                                                       MVKStageResourceBindings& bindings,
                                                                       const MVKResourceBinder& RESTRICT binder) {
	const VkShaderStageFlags activeStageMask = mvkVkStageMaskForUseResourceStage(useResourceStage, vkStage, binder);
	const bool supportsMeshStages = mvkEncoder.getPhysicalDevice()->supportsMeshShaders();
	const bool emitUseRes = !mvkDescTestNoIOSurfaceUseResource();
	if (set->layout && set->layout->isPushDescriptorSetLayout()) {
		bindBuffer(encoder, set->gpuBufferObject, set->gpuBufferOffset, idx, exists, bindings, binder);
		if (emitUseRes && (swapMask & activeStageMask) != 0u) {
			if (const auto* entries = mvkEncoder.getPushSwapchainTexEntries(bp)) {
				MVKMetalSharedCommandEncoderState& shared = mvkEncoder.getState().mtlShared();
				for (const auto& item : *entries) {
					if (item.tex && (item.stageFlags & activeStageMask)) {
						shared._useResource.addImmediate(item.tex, encoder, binder.useResource, useResourceStage, item.isWritable != 0, supportsMeshStages);
						mvkEncoder.transferRetainedIOSurfaceTexture([item.tex retain]);
					}
				}
			}
		}
	} else {
		const MVKStagedSwapchainDescriptorSet* staged = mvkEncoder.getOrStageSwapchainMetal3Set(set, sr);
		if (staged && staged->stagedAlloc && staged->stagedAlloc->_mtlBuffer) {
			bindBuffer(encoder, staged->stagedAlloc->_mtlBuffer, staged->stagedAlloc->_offset, idx, exists, bindings, binder);
			if (emitUseRes && (swapMask & activeStageMask) != 0u) {
				MVKMetalSharedCommandEncoderState& shared = mvkEncoder.getState().mtlShared();
				for (const auto& item : staged->resolvedTextures) {
					if (item.tex && (item.stageFlags & activeStageMask)) {
						shared._useResource.addImmediate(item.tex, encoder, binder.useResource, useResourceStage, item.isWritable != 0, supportsMeshStages);
						mvkEncoder.transferRetainedIOSurfaceTexture([item.tex retain]);
					}
				}
			}
		} else {
			bindBuffer(encoder, nil, 0, idx, exists, bindings, binder);
		}
	}
}

static __attribute__((noinline)) void recordDescriptorBufferIOSurfaceSlow(id<MTLCommandEncoder> encoder,
                                                                          MVKCommandEncoder& mvkEncoder,
                                                                          MVKResourceUsageStages useResourceStage,
                                                                          const MVKResourceBinder& RESTRICT binder);

static void bindMetalResources(id<MTLCommandEncoder> encoder,
                               MVKCommandEncoder& mvkEncoder,
                               const MVKVulkanCommonEncoderState& common,
                               const MVKPipelineStageResourceInfo& resources,
                               const MVKImplicitBufferData& implicitBufferData,
                               MVKSamplerRecordGatherState* samplerGatherState,
                               const uint8_t* pushConstants,
                               MVKShaderStage vkStage,
                               MVKResourceUsageStages useResourceStage,
                               MVKStageResourceBits& exists,
                               MVKStageResourceBindings& bindings,
                               const MVKResourceBinder& RESTRICT binder) {
	// Clear descriptor set resource use bitarray for new sets and bind them.
	// Query hasResidencySet() only inside setsNeeded so steady-state draws/dispatches with
	// unchanged descriptor sets skip the 3-hop encoder->cmdBuf->pool->device indirection.
	MVKStaticBitSet<kMVKMaxDescriptorSetCount> setsNeeded = resources.resources.descriptorSetData.clearingAllIn(exists.descriptorSetData);
	exists.descriptorSetData |= resources.resources.descriptorSetData;
	if (setsNeeded.areAnyBitsSet()) {
		const bool needsResourceUseReset = !mvkEncoder.getDevice()->hasResidencySet();
		// Derive bind point directly from vkStage and hoist dbState once outside loop.
		const uint32_t bp = (vkStage == kMVKShaderStageCompute) ? 1u : 0u;
		const auto* dbState = mvkEncoder.getDescriptorBufferStateForBindPointInline(bp);
		for (size_t idx : setsNeeded) {
			MVKDescriptorSet* set = common._descriptorSets[idx];
			if (needsResourceUseReset) {
				const MVKDescriptorSetLayout* layout = common._layout->getDescriptorSetLayout(idx);
				bindings.descriptorSetResourceUse[idx].resizeAndClear(layout->bindings().size());
			}
			// A pipeline can name a set the app never bound — Vulkan leaves reading it undefined, but
			// the driver must not fault. Bind nothing rather than dereference an unbound slot.
			if ( !set ) {
				if (__builtin_expect(dbState != nullptr && (dbState->setMasks[bp] & (1u << idx)) != 0u, 0)) {
					const auto& entry = dbState->sets[bp][idx];
					bindBuffer(encoder, entry.mtlBuffer, entry.offset, idx, exists, bindings, binder);
					if ((dbState->embeddedSetMasks[bp] & (1u << idx)) == 0u) {
						recordDescriptorBufferIOSurfaceSlow(encoder, mvkEncoder, useResourceStage, binder);
					}
					continue;
				}
				bindBuffer(encoder, nil, 0, idx, exists, bindings, binder);
				continue;
			}
			const MVKDescriptorSetSamplerRecords* sr = set->getColdRecords();
			const VkShaderStageFlags swapMask = sr ? sr->swapchainStageMask.load(std::memory_order_acquire) : 0u;
			if (__builtin_expect(swapMask != 0u, 0)) {
				bindDescriptorSetSwapchainMetal3(encoder, mvkEncoder, set, sr, swapMask, bp, idx, vkStage, useResourceStage, exists, bindings, binder);
			} else {
				bindBuffer(encoder, set->gpuBufferObject, set->gpuBufferOffset, idx, exists, bindings, binder);
			}
			if (sr) {
				const VkShaderStageFlags srMask = sr->ioSurfaceStageMask.load(std::memory_order_acquire);
				if (__builtin_expect(srMask != 0, 0)) {
					bindDescriptorSetIOSurfaceResources(encoder, mvkEncoder, sr, srMask, vkStage, useResourceStage, binder);
				}
			}
		}
	}

	if (__builtin_expect(resources.usesStageDirectBind, 0)) {
		exists.descriptorSetData.reset();
	}

	if (!resources.bindScript.ops.empty()) {
		executeBindOps(encoder, mvkEncoder, common, implicitBufferData, resources.bindScript.ops.contents(), useResourceStage, exists, bindings, binder);
	}

	MVKMetalSharedCommandEncoderState& mtlShared = mvkEncoder.getState().mtlShared();
	if (resources.usesPhysicalStorageBufferAddresses &&
		(!mvkEncoder.getDevice()->hasResidencySet() || mvkEncoder.getDevice()->isResidencyTestForceBDAUseResource()) &&
		!isCompatible(mtlShared._gpuAddressableResourceStages, useResourceStage)) {
		if (mtlShared._gpuAddressableResourceStages == MVKResourceUsageStages::None)
			mtlShared._gpuAddressableResourceStages = useResourceStage;
		else
			mtlShared._gpuAddressableResourceStages = combineStages(mtlShared._gpuAddressableResourceStages, useResourceStage);
		mvkEncoder.getDevice()->encodeGPUAddressableBuffers(mtlShared._useResource, useResourceStage);
	}

	const MVKShaderStageResourceBinding& resourceCounts = common._layout->getResourceCounts().stages[vkStage];
	for (MVKImplicitBuffer buffer : resources.implicitBuffers.needed & MVKNonVolatileImplicitBuffers) {
		assert(buffer < static_cast<MVKImplicitBuffer>(MVKNonVolatileImplicitBuffer::Count));
		MVKNonVolatileImplicitBuffer nvbuffer = static_cast<MVKNonVolatileImplicitBuffer>(buffer);
		uint32_t idx = resources.implicitBuffers.ids[buffer];
		if (exists.buffers.get(idx) && bindings.buffers[idx] == MVKStageResourceBindings::ImplicitBuffer(buffer))
			continue;
		if (bindings.implicitBufferIndices[nvbuffer] != idx) {
			// Index is changing, invalidate the old buffer since it will no longer get updated by other invalidations
			uint32_t oldIndex = bindings.implicitBufferIndices[nvbuffer];
			bindings.implicitBufferIndices[nvbuffer] = idx;
			if (bindings.buffers[oldIndex] == MVKStageResourceBindings::ImplicitBuffer(buffer))
				bindings.buffers[oldIndex] = MVKStageResourceBindings::InvalidBuffer();
		}
		exists.buffers.set(resources.implicitBuffers.ids[buffer]);
		bindings.buffers[idx] = MVKStageResourceBindings::ImplicitBuffer(buffer);
		switch (nvbuffer) {
			case MVKNonVolatileImplicitBuffer::PushConstant:
				mvkInvalidateOverwrittenDescSetSlot(exists, idx);
				bindImmediateData(encoder, mvkEncoder, pushConstants, common._layout->getPushConstantsLength(), idx, binder);
				break;
			case MVKNonVolatileImplicitBuffer::Swizzle:
				if (samplerGatherState) {
					const uint8_t* bytes = reinterpret_cast<const uint8_t*>(samplerGatherState->recordWords.data());
					const size_t size = samplerGatherState->recordWords.byteSize();
					if (size < 4096) {
						binder.setBytes(encoder, bytes, size, idx);
						mvkEncoder.getSamplerRecordStats().uploads++;
					} else {
						if (!samplerGatherState->cachedAlloc) {
							samplerGatherState->cachedAlloc = mvkEncoder.copyToTempMTLBufferAllocation(bytes, size);
							mvkEncoder.getSamplerRecordStats().uploads++;
						}
						if (samplerGatherState->cachedAlloc) {
							binder.setBuffer(encoder, samplerGatherState->cachedAlloc->_mtlBuffer, samplerGatherState->cachedAlloc->_offset, idx);
						}
					}
				} else {
					bindImmediateData(encoder, mvkEncoder, getImplicitBindingData(implicitBufferData.textureSwizzles, resourceCounts.textureIndex), idx, binder);
				}
				break;
			case MVKNonVolatileImplicitBuffer::BufferSize: {
				if (resources.directBindBufferSizeCount > 0) {
					const uint32_t slotCnt = std::min<uint32_t>(resources.directBindBufferSizeCount, kMVKMaxBufferCount);
					MVKDescriptorGPUMeta gsBufSizes[kMVKMaxBufferCount] = {};
					if (resources.implicitBuffers.needed.has(MVKImplicitBuffer::PushConstant)) {
						const uint32_t pcSlot = resources.implicitBuffers.ids[MVKImplicitBuffer::PushConstant];
						if (pcSlot < slotCnt) {
							writeImplicitBufferWord(gsBufSizes[pcSlot], common._layout->getPushConstantsLength());
						}
					}
					const bool hasPush = common._layout->hasPushDescriptor();
					const size_t pushSet = hasPush ? common._layout->pushDescriptor() : ~size_t(0);
					const size_t layoutSetCount = std::min<size_t>(common._layout->getDescriptorSetCount(), kMVKMaxDescriptorSetCount);
					for (const auto& op : resources.directBufferSizeOps) {
						if (op.set >= layoutSetCount) { continue; }
						const MVKDescriptorSet* ds = nullptr;
						if (hasPush && pushSet == op.set) {
							ds = &common._pushDescriptor;
						} else {
							ds = common._descriptorSets[op.set];
							if ( !ds ) { continue; }
						}
						if ( ds->cpuBuffer == nullptr ) { continue; }
						const MVKDescriptorSetLayout* dsl = common._layout->getDescriptorSetLayout(op.set);
						if (!dsl || op.descIdx >= dsl->bindings().size()) { continue; }
						const MVKDescriptorBinding& bind = dsl->bindings()[op.descIdx];
						if (bind.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
							if (op.mslBuffer < slotCnt) {
								writeImplicitBufferWord(gsBufSizes[op.mslBuffer], bind.descriptorCount);
							}
							continue;
						}
						const size_t metaOff = getCPUMetaOffset(bind.cpuLayout);
						if (metaOff == 0) { continue; }
						const size_t stride = descriptorCPUSize(bind.cpuLayout);
						if (stride == 0 || bind.cpuOffset > ds->cpuBufferSize ||
						    bind.descriptorCount > (ds->cpuBufferSize - bind.cpuOffset) / stride) {
							continue;
						}
						const char* base = ds->cpuBuffer + bind.cpuOffset + metaOff;
						for (uint32_t i = 0; i < bind.descriptorCount && (op.mslBuffer + i) < slotCnt; i++, base += stride) {
							uint32_t sz = isTexelBuffer(bind.descriptorType)
								? reinterpret_cast<const MVKDescriptorMetaTexelBuffer*>(base)->size
								: (isImage(bind.descriptorType)
									? reinterpret_cast<const MVKDescriptorMetaImage*>(base)->size
									: reinterpret_cast<const MVKDescriptorMetaBuffer*>(base)->size);
							writeImplicitBufferWord(gsBufSizes[op.mslBuffer + i], sz);
						}
					}
					binder.setBytes(encoder, gsBufSizes, slotCnt * sizeof(MVKDescriptorGPUMeta), idx);
					break;
				}
				// ⚠ : ONE half again. gave this array a second, TEXTURE-indexed half at
				// kMVKTexelMetaIndexBase for texel-buffer residuals, and put every image's
				// null bit there too; both features are gone, so the limit is the buffer count alone
				// as it was before them.
				size_t sizeLimit = resourceCounts.bufferIndex;
				bindImmediateData(encoder, mvkEncoder, getImplicitBindingData(implicitBufferData.bufferSizes, sizeLimit), idx, binder);
				break;
			}
			case MVKNonVolatileImplicitBuffer::DynamicOffset:
				bindImmediateData(encoder, mvkEncoder, getImplicitBindingData(implicitBufferData.dynamicOffsets, resourceCounts.dynamicOffsetBufferIndex), idx, binder);
				break;
			case MVKNonVolatileImplicitBuffer::ViewRange: {
				uint32_t viewRange[] = {
					mvkEncoder.getSubpass()->getFirstViewIndexInMetalPass(mvkEncoder.getMultiviewPassIndex()),
					mvkEncoder.getSubpass()->getViewCountInMetalPass(mvkEncoder.getMultiviewPassIndex())
				};
				binder.setBytes(encoder, viewRange, sizeof(viewRange), idx);
				break;
			}
			case MVKNonVolatileImplicitBuffer::EmulatedReversedDepthViewport:
				bindImmediateData(encoder,
				                  mvkEncoder,
				                  reinterpret_cast<const uint8_t*>(&implicitBufferData.emulatedReversedDepthViewportMask),
				                  sizeof(implicitBufferData.emulatedReversedDepthViewportMask),
				                  idx,
				                  binder);
				break;
			case MVKNonVolatileImplicitBuffer::Atomic64LockTable: {
				// A per-device constant (0 only if a pipeline was somehow built with the
				// emulation option while the device lacks the table — the lowering has no
				// zero-guard, but that pairing is impossible: both derive from the knob).
				MVKDevice* mvkDevice = mvkEncoder.getDevice();
				uint64_t lockTableAddr = mvkDevice->getAtomic64LockTableAddress();
				binder.setBytes(encoder, &lockTableAddr, sizeof(lockTableAddr), idx);
				if (!mvkDevice->hasResidencySet()) {
					if (id<MTLBuffer> lockBuf = MVKDeviceAtomic64BufferAccess::getLockTableMTLBuffer(mvkDevice)) {
						if (!mvkAtomic64TestNoLockBufUseResource()) {
							mtlShared._useResource.add(lockBuf, useResourceStage, true);
						}
					}
				}
				break;
			}
			case MVKNonVolatileImplicitBuffer::RobustZero: {
				id<MTLBuffer> zeroBuf = mvkEncoder.getDevice()->getRobustZeroMTLBuffer();
				binder.setBuffer(encoder, zeroBuf, 0, idx);
				break;
			}
			case MVKNonVolatileImplicitBuffer::Count:
				assert(0);
				break;
		}
	}
	for (MVKImplicitBuffer buffer : resources.implicitBuffers.needed.removingAll(MVKNonVolatileImplicitBuffers)) {
		// Mark needed volatile implicit buffers used in buffer tracking, they'll get set during the draw
		size_t idx = resources.implicitBuffers.ids[buffer];
		// the vertex-input bounds table is volatile by CLASS — nothing in the
		// non-volatile machinery can invalidate it — but bindVertexInputBounds() caches it, and its
		// cache reads this slot's record. Overwriting a live marker here is what made the table a
		// per-draw upload whatever that function did: MEASURED, a first cache that left this loop
		// alone skipped 0 of 120,000 draws.
		if (buffer == MVKImplicitBuffer::VertexRobustness && exists.buffers.get(idx) &&
		    bindings.buffers[idx] == MVKStageResourceBindings::ImplicitBuffer(buffer)) { continue; }
		exists.buffers.set(idx);
		bindings.buffers[idx] = MVKStageResourceBindings::InvalidBuffer();
	}
}

/** If the contents of an implicit buffer changes, call this to ensure that the contents will be rebound before the next draw. */
static void invalidateImplicitBuffer(MVKMetalGraphicsCommandEncoderState& state, MVKNonVolatileImplicitBuffer buffer);
static void invalidateImplicitBuffer(MVKMetalComputeCommandEncoderState& state, MVKNonVolatileImplicitBuffer buffer);

/** Populates per-set dynamic sampler emulation records into `state.recordWords` using `dirtyWordHighWater`. */
static bool gatherSamplerRecordsWords(MVKSamplerRecordGatherState& state,
                                      uint32_t wordCount,
                                      bool compareExisting,
                                      const MVKPipeline* pipeline,
                                      MVKDescriptorSet* const* descriptorSets) {
	const uint32_t oldSize = static_cast<uint32_t>(state.recordWords.size());
	const bool resized = (oldSize != wordCount);
	if (wordCount > oldSize) {
		state.recordWords.resize(wordCount, 0u);
	} else if (wordCount < oldSize) {
		state.recordWords.resize(wordCount);
		state.dirtyWordHighWater = std::min<uint32_t>(state.dirtyWordHighWater, wordCount);
	}
	uint32_t* dst = state.recordWords.data();
	const uint32_t prevHighWater = state.dirtyWordHighWater;
	const bool checkCompare = compareExisting && !resized;

	const MVKPipelineLayout* layout = pipeline->getLayout();
	const MVKPipelineLayoutSamplerInfo* layoutInfo = layout ? layout->samplerInfo() : nullptr;
	const uint32_t setCnt = pipeline->getDescriptorSetCount();
	bool changed = resized;
	uint32_t writtenCursor = 0;
	uint32_t newHighWater = 0;

	if (layoutInfo) {
		for (uint32_t s = 0; s < setCnt; s++) {
			uint32_t setStartWord = std::min<uint32_t>(layoutInfo->setDynamicRecordOffsets[s] * 2u, wordCount);
			if (writtenCursor < setStartWord) {
				uint32_t gapEnd = std::min<uint32_t>(setStartWord, prevHighWater);
				for (uint32_t w = writtenCursor; w < gapEnd; w++) {
					if (!checkCompare || dst[w] != 0u) { dst[w] = 0u; changed = true; }
				}
				writtenCursor = setStartWord;
			}
			const MVKDescriptorSet* set = descriptorSets[s];
			const MVKDescriptorSetLayout* dsl = layout->getDescriptorSetLayout(s);
			const auto* dslInfo = dsl ? dsl->samplerInfo() : nullptr;
			uint32_t setMaxWords = dslInfo ? std::min<uint32_t>(dslInfo->maxDynamicRecordCount * 2u, wordCount - setStartWord) : 0u;
			uint32_t varBoundRecs = (set && dslInfo) ? std::min<uint32_t>(dsl->dynamicSamplerRecordCount(set->variableDescriptorCount), setMaxWords / 2u) : (setMaxWords / 2u);

			uint32_t copyRecs = 0u;
			const std::atomic<uint64_t>* src = nullptr;
			if (set) {
				if (const auto* sr = set->getColdRecords()) {
					if (sr->nonZeroBindingMask() != 0 && sr->records) {
						uint32_t nzEndRecs = sr->maxNonZeroRecordEnd.load(std::memory_order_acquire);
						copyRecs = std::min<uint32_t>({ sr->recordCount, nzEndRecs, varBoundRecs });
						src = sr->records;
					}
				}
			}
			uint32_t copyWords = copyRecs * 2u;

			if (dsl && dsl->isPushDescriptorSetLayout() && dslInfo && dslInfo->hasNonZeroImmutableArray) {
				MVKSmallVector<uint32_t, 16> setWords;
				setWords.resize(setMaxWords, 0u);
				for (uint32_t r = 0; r < copyRecs; r++) {
					MVKSamplerRecord rec = MVKDescriptorSetSamplerRecords::unpackSamplerRecord(src[r].load(std::memory_order_acquire));
					setWords[r * 2u] = rec.x;
					setWords[r * 2u + 1u] = rec.y;
				}
				const auto bindings = dsl->bindings();
				const auto immSamplers = dsl->immutableSamplers();
				uint32_t immEndWords = copyWords;
				for (size_t bIdx = 0, bEnd = bindings.size(); bIdx < bEnd; bIdx++) {
					uint32_t sbIdx = dslInfo->bindingIndexToSamplerInfo[bIdx];
					if (sbIdx == ~0u) { continue; }
					const auto& sb = dslInfo->bindings[sbIdx];
					if (!sb.isImmutableArray) { continue; }
					const MVKDescriptorBinding& b = bindings[bIdx];
					for (uint32_t elemIdx = 0; elemIdx < b.descriptorCount; elemIdx++) {
						MVKSampler* immSamp = immSamplers[b.immSamplerIndex + elemIdx];
						MVKSamplerRecord rec = immSamp ? immSamp->getSamplerRecord() : MVKSamplerRecord{};
						uint32_t localWord = (sb.localRecordOffset + elemIdx) * 2u;
						if (localWord + 1u < setMaxWords) {
							setWords[localWord] = rec.x;
							setWords[localWord + 1u] = rec.y;
							if (rec.isNonZero() && localWord + 2u > immEndWords) {
								immEndWords = localWord + 2u;
							}
						}
					}
				}
				for (uint32_t w = 0; w < immEndWords; w++) {
					uint32_t v = setWords[w];
					if (!checkCompare || dst[setStartWord + w] != v) {
						dst[setStartWord + w] = v;
						changed = true;
					}
				}
				if (immEndWords > 0u) {
					newHighWater = std::max<uint32_t>(newHighWater, setStartWord + immEndWords);
				}
				uint32_t zeroEnd = std::min<uint32_t>(setStartWord + setMaxWords, prevHighWater);
				for (uint32_t w = setStartWord + immEndWords; w < zeroEnd; w++) {
					if (!checkCompare || dst[w] != 0u) {
						dst[w] = 0u;
						changed = true;
					}
				}
			} else {
				for (uint32_t r = 0; r < copyRecs; r++) {
					MVKSamplerRecord rec = MVKDescriptorSetSamplerRecords::unpackSamplerRecord(src[r].load(std::memory_order_acquire));
					uint32_t wIdx = setStartWord + r * 2u;
					if (!checkCompare || dst[wIdx] != rec.x) {
						dst[wIdx] = rec.x;
						changed = true;
					}
					if (!checkCompare || dst[wIdx + 1u] != rec.y) {
						dst[wIdx + 1u] = rec.y;
						changed = true;
					}
				}
				if (copyWords > 0u) {
					newHighWater = std::max<uint32_t>(newHighWater, setStartWord + copyWords);
				}
				uint32_t zeroEnd = std::min<uint32_t>(setStartWord + setMaxWords, prevHighWater);
				for (uint32_t w = setStartWord + copyWords; w < zeroEnd; w++) {
					if (!checkCompare || dst[w] != 0u) {
						dst[w] = 0u;
						changed = true;
					}
				}
			}
			writtenCursor = setStartWord + setMaxWords;
		}
	}
	if (writtenCursor < prevHighWater) {
		for (uint32_t w = writtenCursor; w < prevHighWater; w++) {
			if (!checkCompare || dst[w] != 0u) { dst[w] = 0u; changed = true; }
		}
	}
	state.dirtyWordHighWater = newHighWater;
	return changed;
}

/** Gathers per-set dynamic sampler emulation records into `gatherState` keyed on layoutSamplerID and set revisions. */
static bool gatherSamplerRecords(std::unique_ptr<MVKSamplerRecordGatherState>& gatherStatePtr,
                                 MVKCommandEncoder& mvkEncoder,
                                 const MVKPipeline* pipeline,
                                 MVKDescriptorSet* const* descriptorSets,
                                 uint32_t minWords = 2u) {
	if (!gatherStatePtr) {
		gatherStatePtr = std::make_unique<MVKSamplerRecordGatherState>();
	}
	MVKSamplerRecordGatherState& state = *gatherStatePtr;
	const MVKPipelineLayout* layout = pipeline->getLayout();
	const MVKPipelineLayoutSamplerInfo* layoutInfo = layout ? layout->samplerInfo() : nullptr;
	uint64_t layoutID = layoutInfo ? layoutInfo->layoutSamplerID : 0u;
	uint32_t totalRecords = layoutInfo ? layoutInfo->totalMaxDynamicRecords : 0u;
	uint32_t wordCount = std::max<uint32_t>(totalRecords * 2u, minWords);
	uint32_t setCnt = std::min<uint32_t>(pipeline->getDescriptorSetCount(), kMVKMaxDescriptorSetCount);

	bool cacheHit = !mvkEncoder.samplerTestNoRevisionCache() &&
	                state.layoutSamplerID == layoutID &&
	                state.wordCount == wordCount &&
	                state.setCount == setCnt;
	uint64_t curRevs[kMVKMaxDescriptorSetCount] = {};
	for (uint32_t s = 0; s < setCnt; s++) {
		const MVKDescriptorSet* set = descriptorSets[s];
		uint64_t rev = 0u;
		if (set) {
			if (const auto* sr = set->getColdRecords()) {
				rev = sr->recordRevision.load(std::memory_order_acquire);
			}
		}
		curRevs[s] = rev;
		if (cacheHit && (state.sets[s] != set || state.revisions[s] != rev)) {
			cacheHit = false;
		}
	}
	if (cacheHit) {
		mvkEncoder.getSamplerRecordStats().hits++;
		return false;
	}

	mvkEncoder.getSamplerRecordStats().scans++;
	bool firstPopulate = (state.recordWords.size() != wordCount);
	state.layoutSamplerID = layoutID;
	state.wordCount = wordCount;
	state.setCount = setCnt;
	for (uint32_t s = 0; s < setCnt; s++) {
		state.sets[s] = descriptorSets[s];
		state.revisions[s] = curRevs[s];
	}
	bool changed = gatherSamplerRecordsWords(state, wordCount, !firstPopulate, pipeline, descriptorSets);
	if (changed) {
		state.cachedAlloc = nullptr;
	}
	return changed;
}

/**
 * Binds resources for running Vulkan graphics commands on a Metal render command encoder.
 *
 * Binds resources in stage `vkStage` of `vkState` to stage `mtlStage` of `mtlState`.
 */
static void bindVulkanGraphicsToMetalGraphics(
  id<MTLRenderCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  MVKVulkanGraphicsCommandEncoderState& vkState,
  const MVKVulkanSharedCommandEncoderState& vkShared,
  MVKMetalGraphicsCommandEncoderState& mtlState,
  MVKGraphicsPipeline* pipeline,
  MVKShaderStage vkStage,
  MVKMetalGraphicsStage mtlStage,
  bool useGSArgBufFallback = false) {
	MVKSamplerLoweringSlot slot = mvkEncoder.drawSamplerLoweringSlot();
	const auto& stageResources = pipeline->getStageResources(vkStage, slot, useGSArgBufFallback);
	MVKSamplerRecordGatherState* activeGatherState = nullptr;
	if (pipeline->activeLoweringMask(slot) != 0 &&
	    stageResources.implicitBuffers.needed.has(MVKImplicitBuffer::SamplerRecords)) {
		if (gatherSamplerRecords(vkState._samplerRecordGatherState, mvkEncoder, pipeline, vkState._descriptorSets)) {
			invalidateImplicitBuffer(mtlState, MVKNonVolatileImplicitBuffer::SamplerRecords);
		}
		activeGatherState = vkState._samplerRecordGatherState.get();
	}
	bindMetalResources(encoder,
	                   mvkEncoder,
	                   vkState,
	                   stageResources,
	                   vkState._implicitBufferData[vkStage],
	                   activeGatherState,
	                   vkShared._pushConstants.data(),
	                   vkStage,
	                   getUseResourceStage(mtlStage),
	                   mtlState._exists[mtlStage],
	                   mtlState._bindings[mtlStage],
	                   MVKResourceBinder::Get(mtlStage));
}

/**
 * Binds resources for running Vulkan graphics commands on a Metal compute command encoder.
 *
 * Binds resources in stage `vkStage` of `vkState` to `mtlState`.
 */
static void bindVulkanGraphicsToMetalCompute(
  id<MTLComputeCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  MVKVulkanGraphicsCommandEncoderState& vkState,
  const MVKVulkanSharedCommandEncoderState& vkShared,
  MVKMetalComputeCommandEncoderState& mtlState,
  MVKGraphicsPipeline* pipeline,
  MVKShaderStage vkStage) {
	MVKSamplerLoweringSlot slot = mvkEncoder.drawSamplerLoweringSlot();
	const auto& stageResources = pipeline->getStageResources(vkStage, slot);
	MVKSamplerRecordGatherState* activeGatherState = nullptr;
	if (pipeline->activeLoweringMask(slot) != 0 &&
	    stageResources.implicitBuffers.needed.has(MVKImplicitBuffer::SamplerRecords)) {
		if (gatherSamplerRecords(vkState._samplerRecordGatherState, mvkEncoder, pipeline, vkState._descriptorSets)) {
			invalidateImplicitBuffer(mtlState, MVKNonVolatileImplicitBuffer::SamplerRecords);
		}
		activeGatherState = vkState._samplerRecordGatherState.get();
	}
	bindMetalResources(encoder,
	                   mvkEncoder,
	                   vkState,
	                   stageResources,
	                   vkState._implicitBufferData[vkStage],
	                   activeGatherState,
	                   vkShared._pushConstants.data(),
	                   vkStage,
	                   MVKResourceUsageStages::Compute,
	                   mtlState._exists,
	                   mtlState._bindings,
	                   MVKResourceBinder::Compute());
}

/** Binds resources for running Vulkan compute commands on a Metal compute command encoder. */
static void bindVulkanComputeToMetalCompute(
  id<MTLComputeCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  const MVKVulkanComputeCommandEncoderState& vkState,
  const MVKVulkanSharedCommandEncoderState& vkShared,
  MVKMetalComputeCommandEncoderState& mtlState,
  const MVKPipelineStageResourceInfo& stageResources,
  MVKSamplerRecordGatherState* activeGatherState) {
	bindMetalResources(encoder,
	                   mvkEncoder,
	                   vkState,
	                   stageResources,
	                   vkState._implicitBufferData,
	                   activeGatherState,
	                   vkShared._pushConstants.data(),
	                   kMVKShaderStageCompute,
	                   MVKResourceUsageStages::Compute,
	                   mtlState._exists,
	                   mtlState._bindings,
	                   MVKResourceBinder::Compute());
}

template <bool DynamicStride>
static void bindVertexBuffersTemplate(id<MTLCommandEncoder> encoder,
                                      const MVKVulkanGraphicsCommandEncoderState& vkState,
                                      MVKStageResourceBits& exists,
                                      MVKStageResourceBindings& bindings,
                                      const MVKVertexBufferBinder& RESTRICT binder) {
	MVKGraphicsPipeline* pipeline = vkState._pipeline;
	for (size_t vkidx : pipeline->getVkVertexBuffers()) {
		const auto& buffer = vkState._vertexBuffers[vkidx];
		uint32_t idx = pipeline->getMetalBufferIndexForVertexAttributeBinding(static_cast<uint32_t>(vkidx));
		bindVertexBuffer<DynamicStride>(encoder, buffer.mtlBuffer, buffer.offset, buffer.stride,
		                                idx, exists, bindings, binder);
	}
	for (const auto& xltdBuffer : pipeline->getTranslatedVertexBindings()) {
		const auto& buffer = vkState._vertexBuffers[xltdBuffer.binding];
		uint32_t idx = pipeline->getMetalBufferIndexForVertexAttributeBinding(xltdBuffer.translationBinding);
		bindVertexBuffer<DynamicStride>(encoder, buffer.mtlBuffer, buffer.offset + xltdBuffer.translationOffset, buffer.stride,
		                                idx, exists, bindings, binder);
	}
}


/**
 * fill and bind the VERTEX-INPUT BOUNDS table, robustBufferAccess2's vertex
 * half (see shader-binding layout).
 *
 * One `uint4` per attribute LOCATION, read by the converter's stage-in guard:
 *
 *     .x  exclusive ELEMENT bound   .y  0 = per-vertex, d = instance divisor, ~0u = zero divisor
 *     .z  flags, bit 0 = the out-of-range value's fourth component is one    .w  reserved, 0
 *
 * The element bound comes from the VULKAN quantities, because that is what the spec bounds
 * (`VUID-vkCmdDraw-None-02721`, "any attribute data fetched must be entirely contained within the
 * corresponding vertex buffer binding"):
 *
 *     attrOffset + elem*stride + attrSize <= bindingRange
 *  => elem < (bindingRange - attrOffset - attrSize) / stride + 1,   and none at all when the
 *     binding is shorter than one attribute.
 *
 * Locations the pipeline does not describe are left at `~0u`, i.e. never out of range, so a shader
 * input with no attribute description behaves exactly as it does today.
 *
 * ⚠ `.y` carries the EFFECTIVE METAL step rate, which is the Vulkan divisor times the Metal pass's
 * view count — adjustVertexInputForMultiview() multiplies the layout's step rate the same way, and
 * the guard has to bound the element the hardware actually fetched.
 *
 *  — THE TABLE IS CACHED PER METAL ENCODER STATE, and re-built only when an input moved. It is
 * a pure function of (pipeline, view count, the vertex bindings' sizes and strides), which is
 * `cached`'s key; and it is still IN the slot only while the slot's own record says so, which is
 * the ImplicitBuffer(VertexRobustness) marker this function leaves behind. Both are required:
 *
 *     pipeline bind / vkCmdBindVertexBuffers(2) / a dynamic stride / the view count   -> the key
 *     a new Metal encoder (its `exists` bits are clear), or ANY other bind at this Metal index —
 *     another pipeline's vertex buffer, a helper draw's bytes, a poked offset          -> the marker
 *
 * ⚠ The second line is the one a key alone gets wrong: A's table slot is the Metal index of vertex binding
 * `A's reserved count + 14` (+ 6 if 14 has no room,  -- read from `ib.ids`, never recomputed), which a
 * pipeline with more bindings binds a VERTEX BUFFER to, and A -> B -> A can keep A's key (`vtxrobust cache-slotreuse`).
 *
 * MEASURED before it was designed (internal architectureaddendum E): of the ~100 ns a
 * guarded draw costs over an unguarded one, building this table is ~11 ns and uploading it ~13 ns
 * of CPU. That is all this cache recovers; the rest is what the vertex function pays for reading
 * one more buffer slot at all, however it is bound (backlog ).
 */
static void bindVertexInputBounds(id<MTLCommandEncoder> encoder,
                                  const MVKVulkanGraphicsCommandEncoderState& vkState,
                                  MVKGraphicsPipeline* pipeline, uint32_t viewCount, MVKSamplerLoweringSlot slot,
                                  MVKStageResourceBits& exists, MVKStageResourceBindings& bindings,
                                  MVKVertexBoundsKey& cached,
                                  const MVKResourceBinder& binder) {
	if ( !pipeline->needsVertexInputBounds() ) { return; }

	const MVKImplicitBufferBindings& ib = pipeline->getImplicitBuffers(kMVKShaderStageVertex, slot);
	if ( !ib.needed.has(MVKImplicitBuffer::VertexRobustness) ) { return; }
	uint32_t idx = ib.ids[MVKImplicitBuffer::VertexRobustness];
	if (idx >= kMVKMaxBufferCount) { return; }

	const MVKVertexBoundsKey key = { pipeline, viewCount, vkState._vertexBuffersGeneration };
	const MVKStageResourceBindings::Buffer marker = MVKStageResourceBindings::ImplicitBuffer(MVKImplicitBuffer::VertexRobustness);
#if MVK_ENABLE_TEST_KNOBS
	static const bool noCache = mvkTestKnobOn(getenv("MVK_VTXROBUST_TEST_NO_CACHE"));
#else
	static constexpr bool noCache = false;
#endif
	if ( !noCache && exists.buffers.get(idx) && bindings.buffers[idx] == marker && cached == key) { return; }

#if MVK_ENABLE_TEST_KNOBS
	static const bool staleTable = mvkTestKnobOn(getenv("MVK_VTXROBUST_TEST_STALE_TABLE"));
#else
	static constexpr bool staleTable = false;
#endif
	if (staleTable && cached.pipeline) { return; }

	// The table covers the DEVICE limit, not this pipeline's highest location, so the converter's
	// `vertex_bounds_count` is a device constant and the emitted MSL does not vary with it.
	constexpr uint32_t kLocs = kMVKMaxVertexInputAttributes;
	struct Entry { uint32_t limit, divisor, flags, reserved; };
	Entry table[kLocs];
	for (uint32_t i = 0; i < kLocs; i++) { table[i] = { ~0u, 0u, 0u, 0u }; }

#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = mvkTestKnobOn(getenv("MVK_VTXROBUST_TEST_NO_GUARD"));
#else
	static constexpr bool noGuard = false;
#endif
	if (noGuard) {
		bindBytes(encoder, table, sizeof(table), idx, exists, bindings, binder);
		return;
	}

	bool dynStride = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride);
	for (const auto& attr : pipeline->getVertexRobustnessAttrs()) {
		if (attr.location >= kLocs) { continue; }
		const auto& buffer = vkState._vertexBuffers[attr.binding];
		uint32_t stride = dynStride ? buffer.stride : attr.staticStride;
		uint64_t attrEnd = (uint64_t)attr.attrOffset + attr.attrSize;

		uint32_t limit;
		if (buffer.size < attrEnd) {
			limit = 0;                          // not even element 0 fits: every fetch is out of range
		} else if (stride == 0) {
			limit = ~0u;                        // every element is the same bytes, and they fit
		} else {
			uint64_t n = (uint64_t)(buffer.size - attrEnd) / stride + 1;
			limit = n > UINT32_MAX ? ~0u : (uint32_t)n;
		}

		uint32_t divisor = 0;                   // per-vertex
		if (attr.perInstance) {
			if (attr.divisor == 0) {
				divisor = ~0u;                  // the guard collapses to gl_BaseInstance
			} else {
				uint64_t d = (uint64_t)attr.divisor * (viewCount ? viewCount : 1);
				divisor = d >= UINT32_MAX ? UINT32_MAX - 1 : (uint32_t)d;
			}
		}

		table[attr.location] = { limit, divisor, attr.formatHasFourComponents ? 0u : 1u, 0u };
	}

	bindBytes(encoder, table, sizeof(table), idx, exists, bindings, binder);
	// bindBytes records the slot as unknowable bytes; say what they are, and from what.
	bindings.buffers[idx] = marker;
	cached = key;

#if MVK_ENABLE_TEST_KNOBS
	static const bool uploadObs = mvkTestKnobOn(getenv("MVK_VTXROBUST_TEST_UPLOAD_OBS"));
	if (uploadObs) { fprintf(stderr, "VTXBOUNDS upload slot=%u generation=%u views=%u\n", idx, key.vertexBuffersGeneration, viewCount); }
#endif
}

static void bindVertexBuffers(id<MTLCommandEncoder> encoder,
                              const MVKVulkanGraphicsCommandEncoderState& vkState,
                              MVKStageResourceBits& exists,
                              MVKStageResourceBindings& bindings,
                              const MVKVertexBufferBinder& RESTRICT binder) {
	if (vkState._pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride))
		bindVertexBuffersTemplate<true> (encoder, vkState, exists, bindings, binder);
	else
		bindVertexBuffersTemplate<false>(encoder, vkState, exists, bindings, binder);
}

/** If the contents of an implicit buffer changes, call this to ensure that the contents will be rebound before the next draw. */
static void invalidateImplicitBuffer(MVKStageResourceBindings& bindings, MVKNonVolatileImplicitBuffer buffer) {
	uint32_t idx = bindings.implicitBufferIndices[buffer];
	if (bindings.buffers[idx] == MVKStageResourceBindings::ImplicitBuffer(buffer)) {
		bindings.buffers[idx] = MVKStageResourceBindings::NullBuffer();
	}
}

/** If the contents of an implicit buffer changes, call this to ensure that the contents will be rebound before the next draw. */
static void invalidateImplicitBuffer(MVKMetalGraphicsCommandEncoderState& state, MVKNonVolatileImplicitBuffer buffer) {
	for (uint32_t i = 0; i < static_cast<uint32_t>(MVKMetalGraphicsStage::Count); i++) {
		MVKMetalGraphicsStage stage = static_cast<MVKMetalGraphicsStage>(i);
		invalidateImplicitBuffer(state._bindings[stage], buffer);
	}
}

/** If the contents of an implicit buffer changes, call this to ensure that the contents will be rebound before the next draw. */
static void invalidateImplicitBuffer(MVKMetalComputeCommandEncoderState& state, MVKNonVolatileImplicitBuffer buffer) {
	invalidateImplicitBuffer(state._bindings, buffer);
}

/** Invalidate the implicit buffers that depend on the contents of the bound descriptor sets. */
template <typename MTLState>
static void invalidateDescriptorSetImplicitBuffers(MTLState& state,
                                                   bool invalidateBufferSize,
                                                   bool invalidateDynamicOffset,
                                                   bool invalidateSwizzle) {
	if (invalidateBufferSize) {
		invalidateImplicitBuffer(state, MVKNonVolatileImplicitBuffer::BufferSize);
	}
	if (invalidateDynamicOffset) {
		invalidateImplicitBuffer(state, MVKNonVolatileImplicitBuffer::DynamicOffset);
	}
	if (invalidateSwizzle) {
		invalidateImplicitBuffer(state, MVKNonVolatileImplicitBuffer::Swizzle);
	}
}

template <typename MTLState>
static void invalidateDescriptorSetImplicitBuffers(MTLState& state, bool invalidateSwizzle) {
	invalidateDescriptorSetImplicitBuffers(state, true, true, invalidateSwizzle);
}

static bool isGraphicsStage(MVKShaderStage stage) {
	return stage < kMVKShaderStageCompute;
}

#pragma mark - MVKUseResourceHelper

static constexpr MTLResourceUsage MTLResourceUsageReadWrite = MTLResourceUsageRead | MTLResourceUsageWrite;

static bool isCompatible(MVKUseResourceHelper::ResourceInfo current, MVKUseResourceHelper::ResourceInfo add) {
	if (!current.write && add.write)
		return false;
	return isCompatible(current.stages, add.stages);
}

void MVKUseResourceHelper::add(id<MTLResource> resource, MVKResourceUsageStages stage, bool write) {
	ResourceInfo info { stage, write, true };
	auto res = used.lookupOrAdd(resource, info);
	if (res.second || !isCompatible(*res.first, info)) {
		ResourceInfo& stored = *res.first;
		if (!res.second) {
			stored.deferred = true;
			stored.write |= info.write;
			stored.stages = combineStages(stored.stages, info.stages);
		}
		entries[stored.stages].get(stored.write).push_back(resource);
		setHasPending(true);
	}
}

void MVKUseResourceHelper::addImmediate(id<MTLResource> resource, id<MTLCommandEncoder> enc, MVKResourceBinder::UseResource func, MVKResourceUsageStages stage, bool write, bool supportsMeshStages) {
	ResourceInfo info { stage, write, false };
	auto res = used.lookupOrAdd(resource, info);
	if (res.second || !isCompatible(*res.first, info)) {
		ResourceInfo& stored = *res.first;
		if (!res.second) {
			stored.write |= info.write;
			stored.stages = combineStages(stored.stages, info.stages);
		}
		// For ordering reasons, if it's deferred, we need to do this write deferred as well.
		// Otherwise a deferred useResource for a narrower usage could overwrite this one.
		// Conveniently, if it was deferred once, it must be staying alive, so no problems there.
		if (stored.deferred) {
			entries[stored.stages].get(stored.write).push_back(resource);
			setHasPending(true);
		} else {
			func(enc, resource, write ? MTLResourceUsageReadWrite : MTLResourceUsageRead, stored.stages, supportsMeshStages);
		}
	}
}

void MVKUseResourceHelper::bindAndResetGraphics(id<MTLRenderCommandEncoder> encoder, bool supportsMeshStages) {
	if (!hasPending()) { return; }
	setHasPending(false);
	// If a resource is used multiple times on different stages, it may appear in multiple lists.
	// As long as the iteration order hits stages that combine multiple render stages after the stages it combines,
	// this should be OK, as the last useResource will be the one for the most comprehensive list of stages.
	for (uint32_t i = 0; i < std::size(entries.elements); i++) {
		MVKResourceUsageStages stages = static_cast<MVKResourceUsageStages>(i);
		Entry& entry = entries[stages];
		if (entry.read.empty() && entry.readWrite.empty()) { continue; }
		MTLRenderStages mtlStages = getMTLStages(stages, supportsMeshStages);
		if (!entry.read.empty()) {
			if (mtlStages != 0) {
				[encoder useResources:entry.read.data() count:entry.read.size() usage:MTLResourceUsageRead stages:mtlStages];
			}
			entry.read.clear();
		}
		if (!entry.readWrite.empty()) {
			if (mtlStages != 0) {
				[encoder useResources:entry.readWrite.data() count:entry.readWrite.size() usage:MTLResourceUsageReadWrite stages:mtlStages];
			}
			entry.readWrite.clear();
		}
	}
}
void MVKUseResourceHelper::bindAndResetCompute(id<MTLComputeCommandEncoder> encoder) {
	if (!hasPending()) { return; }
	setHasPending(false);
	Entry& entry = entries[MVKResourceUsageStages::Compute];
	if (!entry.read.empty()) {
		[encoder useResources:entry.read.data() count:entry.read.size() usage:MTLResourceUsageRead];
		entry.read.clear();
	}
	if (!entry.readWrite.empty()) {
		[encoder useResources:entry.readWrite.data() count:entry.readWrite.size() usage:MTLResourceUsageReadWrite];
		entry.readWrite.clear();
	}
	for (uint32_t i = 1; i < std::size(entries.elements); i++) {
		// Compute should never fill any but the first set
		assert(entries.elements[i].read.empty());
		assert(entries.elements[i].readWrite.empty());
	}
}

#pragma mark - MVKVulkanCommonCommandEncoderState

static bool arePushLayoutsSamplerRecordCompatible(const MVKDescriptorSetLayout* a,
                                                  const MVKDescriptorSetLayout* b) {
	if (a == b) { return true; }
	if (!a || !b || a->cpuSize() != b->cpuSize()) { return false; }
	const MVKDescriptorSetLayoutSamplerInfo* sa = a->samplerInfo();
	const MVKDescriptorSetLayoutSamplerInfo* sb = b->samplerInfo();
	if (!sa || !sb) { return sa == sb; }
	if (sa->dynamicBindingCount != sb->dynamicBindingCount ||
	    sa->maxDynamicRecordCount != sb->maxDynamicRecordCount ||
	    sa->bindings.size() != sb->bindings.size()) {
		return false;
	}
	for (size_t i = 0, n = sa->bindings.size(); i < n; i++) {
		const auto& ba = sa->bindings[i];
		const auto& bb = sb->bindings[i];
		if (ba.binding != bb.binding ||
		    ba.descriptorCount != bb.descriptorCount ||
		    ba.localRecordOffset != bb.localRecordOffset ||
		    ba.dynamicOrdinal != bb.dynamicOrdinal ||
		    ba.isConstant != bb.isConstant ||
		    ba.isImmutableArray != bb.isImmutableArray) {
			return false;
		}
	}
	return true;
}

static bool arePushLayoutsColdRecordCompatible(const MVKDescriptorSetLayout* a,
                                               const MVKDescriptorSetLayout* b) {
	if (a == b) { return true; }
	if (!a || !b || a->cpuSize() != b->cpuSize()) { return false; }
	if (!arePushLayoutsSamplerRecordCompatible(a, b)) { return false; }
	if (a->hasIOSurfaceCandidateBindings() != b->hasIOSurfaceCandidateBindings()) { return false; }
	if (a->hasIOSurfaceCandidateBindings()) {
		const auto ab = a->bindings();
		const auto bb = b->bindings();
		if (ab.size() != bb.size()) { return false; }
		for (size_t i = 0, n = ab.size(); i < n; i++) {
			if (ab[i].binding != bb[i].binding ||
			    ab[i].descriptorType != bb[i].descriptorType ||
			    ab[i].descriptorCount != bb[i].descriptorCount ||
			    ab[i].stageFlags != bb[i].stageFlags ||
			    ab[i].cpuOffset != bb[i].cpuOffset ||
			    ab[i].cpuLayout != bb[i].cpuLayout ||
			    ab[i].gpuLayout != bb[i].gpuLayout ||
			    ab[i].hasImmutableSamplers() != bb[i].hasImmutableSamplers()) {
				return false;
			}
		}
	}
	return true;
}

void MVKVulkanCommonEncoderState::ensurePushDescriptorSize(uint32_t size) {
	if (size > _pushDescData.size()) {
		const size_t oldSize = _pushDescData.size();
		const uint8_t* oldBase = _pushDescData.data();
		const MVKDescriptorSetSamplerRecords* oldSR = _pushDescriptor.samplerRecords.load(std::memory_order_acquire);
		const ptrdiff_t srOff = oldSR ? (reinterpret_cast<const uint8_t*>(oldSR) - oldBase) : 0;
		const ptrdiff_t cntOff = (oldSR && oldSR->nonZeroElementCounts)
			? (reinterpret_cast<const uint8_t*>(oldSR->nonZeroElementCounts) - oldBase) : -1;
		const ptrdiff_t recOff = (oldSR && oldSR->records)
			? (reinterpret_cast<const uint8_t*>(oldSR->records) - oldBase) : -1;
		_pushDescData.resize(size);
		uint8_t* newBase = _pushDescData.data();
		if (!oldSR && size > oldSize) {
			memset(newBase + oldSize, 0, size - oldSize);
		}
		_pushDescriptor.cpuBuffer = reinterpret_cast<char*>(newBase);
		if (oldSR) {
			auto* newSR = reinterpret_cast<MVKDescriptorSetSamplerRecords*>(newBase + srOff);
			newSR->nonZeroElementCounts = (cntOff >= 0) ? reinterpret_cast<uint32_t*>(newBase + cntOff) : nullptr;
			newSR->records = (recOff >= 0) ? reinterpret_cast<std::atomic<uint64_t>*>(newBase + recOff) : nullptr;
			_pushDescriptor.samplerRecords.store(newSR, std::memory_order_release);
		}
	} else if (!_pushDescriptor.cpuBuffer && _pushDescData.size() > 0) {
		_pushDescriptor.cpuBuffer = reinterpret_cast<char*>(_pushDescData.data());
	}
}

void MVKVulkanCommonEncoderState::ensurePushDescriptorArgBufSize(uint32_t size) {
	if (size > _pushDescArgBufData.size()) {
		// Grown, never shrunk, and zero-filled: an argument buffer slot that was never written
		// must read as a null resource rather than as stale bytes from a previous layout.
		size_t oldSize = _pushDescArgBufData.size();
		_pushDescArgBufData.resize(size);
		memset(_pushDescArgBufData.data() + oldSize, 0, size - oldSize);
	}
}

static bool arePushLayoutsArgBufCompatible(const MVKDescriptorSetLayout* a,
                                           const MVKDescriptorSetLayout* b) {
	if (a == b) { return true; }
	if (!a || !b) { return false; }
	if (a->hasArgBufTwin() != b->hasArgBufTwin() ||
	    a->pushUsesArgumentBuffer() != b->pushUsesArgumentBuffer() ||
	    a->isDescriptorBuffer() != b->isDescriptorBuffer()) {
		return false;
	}
	const auto ab = a->bindings();
	const auto bb = b->bindings();
	if (ab.size() != bb.size()) { return false; }
	const auto aImm = a->immutableSamplers();
	const auto bImm = b->immutableSamplers();
	for (size_t i = 0, n = ab.size(); i < n; i++) {
		if (ab[i].binding != bb[i].binding ||
		    ab[i].descriptorType != bb[i].descriptorType ||
		    ab[i].descriptorCount != bb[i].descriptorCount ||
		    ab[i].stageFlags != bb[i].stageFlags ||
		    ab[i].hasImmutableSamplers() != bb[i].hasImmutableSamplers()) {
			return false;
		}
		if (ab[i].hasImmutableSamplers() && ab[i].descriptorCount > 0) {
			if (ab[i].immSamplerIndex == ~0u || bb[i].immSamplerIndex == ~0u) {
				if (ab[i].immSamplerIndex != bb[i].immSamplerIndex) { return false; }
			} else {
				for (uint32_t k = 0; k < ab[i].descriptorCount; k++) {
					if (aImm[ab[i].immSamplerIndex + k] != bImm[bb[i].immSamplerIndex + k]) {
						return false;
					}
				}
			}
		}
	}
	return true;
}

void MVKVulkanCommonEncoderState::preparePushDescriptorLayout(MVKDescriptorSetLayout* dsl) {
	if (_pushDescriptor.layout != dsl) {
		_pushDescriptor.gpuBufferObject = nil;
		_pushDescriptor.gpuBufferOffset = 0;
		_pushDescriptor.gpuBufferSize = 0;
		if (!_pushDescArgBufData.empty() && !arePushLayoutsArgBufCompatible(_pushDescriptor.layout, dsl)) {
			memset(_pushDescArgBufData.data(), 0, _pushDescArgBufData.size());
		}
	}
	MVKDescriptorSetSamplerRecords* curSR = _pushDescriptor.samplerRecords.load(std::memory_order_acquire);
	if (!arePushLayoutsColdRecordCompatible(_pushDescriptor.layout, dsl)) {
		if (curSR) {
			curSR->releaseIOSurfaceEntries();
			uint8_t* srPtr = reinterpret_cast<uint8_t*>(curSR);
			uint8_t* dataBegin = _pushDescData.data();
			uint8_t* dataEnd = dataBegin + _pushDescData.size();
			if (srPtr >= dataBegin && srPtr < dataEnd) {
				memset(srPtr, 0, static_cast<size_t>(dataEnd - srPtr));
			}
		}
		_pushDescriptor.samplerRecords.store(nullptr, std::memory_order_release);
	} else if (curSR && _pushDescriptor.layout != dsl && dsl) {
		curSR->recordRevision.store(dsl->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
	}
	uint32_t size = dsl->cpuSize();
	_pushDescriptor.layout = dsl;
	_pushDescriptor.cpuBufferSize = size;
	ensurePushDescriptorSize(size);
}

void MVKVulkanCommonEncoderState::uploadPushDescriptorArgBufSlow(MVKCommandEncoder& mvkEncoder, uint32_t bindPointIdx) {
	if (_pushDescriptor.gpuBufferObject) {
		if (_pushDescriptor.gpuBufferSize == kMVKPushArgBufPendingUpload) {
			_pushDescriptor.gpuBufferSize = 0;
		}
		return;
	}
	mvkEncoder.clearPushSwapchainTexEntries(bindPointIdx);
	if (!_layout || !_layout->pushUsesArgumentBuffer()) {
		_pushDescriptor.gpuBufferSize = 0;
		return;
	}
	MVKDescriptorSetLayout* dsl = _layout->getDescriptorSetLayout(_layout->pushDescriptor());
	if (!dsl || !dsl->pushUsesArgumentBuffer()) {
		_pushDescriptor.gpuBufferSize = 0;
		return;
	}
	MVKDescriptorSetLayout* twin = dsl->argBufTwin();
	if (!twin || twin->gpuSize() == 0) {
		_pushDescriptor.gpuBufferSize = 0;
		return;
	}
	const MVKMTLBufferAllocation* pdBuf = mvkUploadPushDescriptorArgBuf(
		&mvkEncoder, twin,
		_pushDescArgBufData.empty() ? nullptr : _pushDescArgBufData.data(),
		_pushDescArgBufData.size());
	if (!pdBuf) {
		_pushDescriptor.gpuBufferSize = 0;
		return;
	}
	if (const auto* sr = _pushDescriptor.getColdRecords()) {
		if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
			MVKSmallVector<MVKResolvedSwapchainTex, 2> resolved;
			mvkPatchPushArgBufSwapchainEntries(twin, static_cast<char*>(pdBuf->getContents()), pdBuf->_length, sr, resolved);
			if (!resolved.empty()) {
				mvkEncoder.setPushSwapchainTexEntries(bindPointIdx, std::move(resolved));
			}
		}
	}
	_pushDescriptor.gpuBufferObject = pdBuf->_mtlBuffer;
	_pushDescriptor.gpuBufferOffset = static_cast<uint32_t>(pdBuf->_offset);
	_pushDescriptor.gpuBufferSize = twin->gpuSize();
}

MVKDescriptorSetSamplerRecords* MVKVulkanCommonEncoderState::allocatePushSamplerRecords(
	void* ctx, const MVKDescriptorSetLayout* dsl, MVKDescriptorSet* set) {
	if (MVKDescriptorSetSamplerRecords* existing = set->samplerRecords.load(std::memory_order_acquire)) {
		return existing;
	}
	auto* self = static_cast<MVKVulkanCommonEncoderState*>(ctx);
	if (!dsl) {
		return nullptr;
	}
	const MVKDescriptorSetLayoutSamplerInfo* sInfo = dsl->samplerInfo();
	const uint32_t dynBindings = sInfo ? sInfo->dynamicBindingCount : 0;
	const uint32_t maxRecs = (dynBindings > 0) ? sInfo->maxDynamicRecordCount : 0;
	const size_t tailOffset = mvkAlignByteCount(dsl->cpuSize(), alignof(MVKDescriptorSetSamplerRecords));
	const size_t countsOffset = mvkAlignByteCount(tailOffset + sizeof(MVKDescriptorSetSamplerRecords), alignof(uint32_t));
	const size_t recordsOffset = mvkAlignByteCount(countsOffset + size_t(2u) * size_t(dynBindings) * sizeof(uint32_t), alignof(std::atomic<uint64_t>));
	const size_t totalBytes = recordsOffset + size_t(maxRecs) * sizeof(std::atomic<uint64_t>);
	if (totalBytes > self->_pushDescData.size()) {
		const size_t oldSize = self->_pushDescData.size();
		self->_pushDescData.resize(totalBytes);
		if (tailOffset > oldSize) {
			memset(self->_pushDescData.data() + oldSize, 0, tailOffset - oldSize);
		}
	}
	uint8_t* base = self->_pushDescData.data();
	self->_pushDescriptor.cpuBuffer = reinterpret_cast<char*>(base);
	memset(base + tailOffset, 0, totalBytes - tailOffset);
	auto* sr = new (base + tailOffset) MVKDescriptorSetSamplerRecords();
	sr->dynamicBindingCount = dynBindings;
	sr->recordCount = maxRecs;
	sr->nonZeroElementCounts = dynBindings ? reinterpret_cast<uint32_t*>(base + countsOffset) : nullptr;
	sr->records = maxRecs ? new (base + recordsOffset) std::atomic<uint64_t>[maxRecs]() : nullptr;
	if (mvkDescTestForceIOSurfReaderLock()) {
		sr->ioSurfaceStageMask.store(kMVKIOSurfForceReaderLockBit, std::memory_order_release);
	}
	sr->recordRevision.store(dsl->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
	set->samplerRecords.store(sr, std::memory_order_release);
	return sr;
}

void MVKVulkanCommonEncoderState::setLayout(MVKPipelineLayout* layout) {
	_layout = layout;
	if (layout && layout->hasPushDescriptor()) {
		size_t idx = layout->pushDescriptor();
		_descriptorSets[idx] = &_pushDescriptor;
		MVKDescriptorSetLayout* dsl = layout->getDescriptorSetLayout(idx);
		// The set layout is consumed by anything that walks a bound set's bindings from the
		// encoder — the ray-tracing TLAS scan in MVKCmdTraceRays does exactly that — so the
		// push set must carry it like a pool-allocated set does.
		preparePushDescriptorLayout(dsl);
		if (layout->pushUsesArgumentBuffer() && !_pushDescriptor.gpuBufferObject) {
			_pushDescriptor.gpuBufferSize = kMVKPushArgBufPendingUpload;
		} else if (_pushDescriptor.gpuBufferSize == kMVKPushArgBufPendingUpload) {
			_pushDescriptor.gpuBufferSize = 0;
		}
	} else if (_pushDescriptor.gpuBufferSize == kMVKPushArgBufPendingUpload) {
		_pushDescriptor.gpuBufferSize = 0;
	}
}

// Zero-init lives on the member declaration (MVKCommandEncoderState.h:198), so this body runs
// AFTER it, restoring the pre-fix un-bound slot bytes without touching the shipped declaration.
MVKVulkanCommonEncoderState::MVKVulkanCommonEncoderState() {
	new (&_pushDescriptor.samplerRecords) std::atomic<MVKDescriptorSetSamplerRecords*>(nullptr);
	if (mvkEncStatePoisonDescSets()) { memset(_descriptorSets, 0xAB, sizeof(_descriptorSets)); }
}

MVKVulkanCommonEncoderState::~MVKVulkanCommonEncoderState() {
	if (MVKDescriptorSetSamplerRecords* sr = _pushDescriptor.samplerRecords.exchange(nullptr, std::memory_order_acq_rel)) {
		sr->releaseIOSurfaceEntries();
	}
}

void MVKVulkanCommonEncoderState::copyFrom(const MVKVulkanCommonEncoderState& other) {
	if (this == &other) {
		return;
	}
	if (MVKDescriptorSetSamplerRecords* sr = _pushDescriptor.samplerRecords.exchange(nullptr, std::memory_order_acq_rel)) {
		sr->releaseIOSurfaceEntries();
	}
	_layout = other._layout;
	for (size_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
		_descriptorSets[s] = (other._descriptorSets[s] == &other._pushDescriptor)
			? &_pushDescriptor
			: other._descriptorSets[s];
	}
	_pushDescriptor.layout = other._pushDescriptor.layout;
	_pushDescriptor.gpuBuffer = nullptr;
	_pushDescriptor.auxIndices = other._pushDescriptor.auxIndices;
	_pushDescriptor.gpuBufferObject = nil;
	_pushDescriptor.gpuBufferOffset = 0;
	_pushDescriptor.gpuBufferSize = (_layout && _layout->pushUsesArgumentBuffer())
		? kMVKPushArgBufPendingUpload : 0u;
	_pushDescriptor.cpuBufferSize = other._pushDescriptor.cpuBufferSize;
	_pushDescriptor.variableDescriptorCount = other._pushDescriptor.variableDescriptorCount;
	_pushDescData.resize(other._pushDescData.size());
	if (other._pushDescData.size() > 0) {
		memcpy(_pushDescData.data(), other._pushDescData.data(), other._pushDescData.size());
		_pushDescriptor.cpuBuffer = reinterpret_cast<char*>(_pushDescData.data());
	} else {
		_pushDescriptor.cpuBuffer = nullptr;
	}
	if (const auto* oldSR = other._pushDescriptor.samplerRecords.load(std::memory_order_acquire)) {
		const uint8_t* oldBase = other._pushDescData.data();
		uint8_t* newBase = _pushDescData.data();
		auto* newSR = new (newBase + (reinterpret_cast<const uint8_t*>(oldSR) - oldBase)) MVKDescriptorSetSamplerRecords();
		newSR->reductionBindingMask.store(oldSR->reductionBindingMask.load(std::memory_order_relaxed), std::memory_order_relaxed);
		newSR->lodBiasBindingMask.store(oldSR->lodBiasBindingMask.load(std::memory_order_relaxed), std::memory_order_relaxed);
		newSR->overflowReductionBindings = oldSR->overflowReductionBindings;
		newSR->overflowLodBiasBindings = oldSR->overflowLodBiasBindings;
		newSR->dynamicBindingCount = oldSR->dynamicBindingCount;
		newSR->recordCount = oldSR->recordCount;
		newSR->maxNonZeroRecordEnd.store(oldSR->maxNonZeroRecordEnd.load(std::memory_order_relaxed), std::memory_order_relaxed);
		const VkShaderStageFlags forceBit = mvkDescTestForceIOSurfReaderLock() ? kMVKIOSurfForceReaderLockBit : 0u;
		newSR->ioSurfaceStageMask.store(forceBit, std::memory_order_relaxed);
		newSR->swapchainStageMask.store(0, std::memory_order_relaxed);
		newSR->ioSurfaceCountHint.store(0, std::memory_order_relaxed);
		newSR->nonZeroElementCounts = oldSR->nonZeroElementCounts
			? reinterpret_cast<uint32_t*>(newBase + (reinterpret_cast<const uint8_t*>(oldSR->nonZeroElementCounts) - oldBase))
			: nullptr;
		if (oldSR->records && oldSR->recordCount > 0) {
			newSR->records = new (newBase + (reinterpret_cast<const uint8_t*>(oldSR->records) - oldBase)) std::atomic<uint64_t>[oldSR->recordCount];
			for (uint32_t i = 0; i < oldSR->recordCount; i++) {
				newSR->records[i].store(oldSR->records[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
			}
		} else {
			newSR->records = nullptr;
		}
		if (oldSR->ioSurfaceCountHint.load(std::memory_order_acquire) > 0) {
			MVKSmallVector<MVKDescriptorSetIOSurfaceEntry, 8> snapshot;
			VkShaderStageFlags clonedStageMask = 0;
			VkShaderStageFlags clonedSwapMask = 0;
			{
				MVKUnfairLockGuard srcLock(oldSR->ioSurfaceLock);
				if (oldSR->ioSurfaceCount > 0 && oldSR->ioSurfaceEntries) {
					snapshot.assign(oldSR->ioSurfaceEntries, oldSR->ioSurfaceEntries + oldSR->ioSurfaceCount);
					for (auto& e : snapshot) {
						e.retainPayload();
					}
					clonedStageMask = oldSR->ioSurfaceStageMask.load(std::memory_order_relaxed);
					clonedSwapMask = oldSR->swapchainStageMask.load(std::memory_order_relaxed);
				}
			}
			if (!snapshot.empty()) {
				auto* cloned = static_cast<MVKDescriptorSetIOSurfaceEntry*>(
					std::malloc(snapshot.size() * sizeof(MVKDescriptorSetIOSurfaceEntry)));
				if (cloned) {
					memcpy(cloned, snapshot.data(), snapshot.size() * sizeof(MVKDescriptorSetIOSurfaceEntry));
					MVKUnfairLockGuard dstLock(newSR->ioSurfaceLock);
					newSR->ioSurfaceEntries = cloned;
					newSR->ioSurfaceCount = static_cast<uint32_t>(snapshot.size());
					newSR->ioSurfaceCapacity = static_cast<uint32_t>(snapshot.size());
					newSR->ioSurfaceCountHint.store(static_cast<uint32_t>(snapshot.size()), std::memory_order_release);
					newSR->ioSurfaceStageMask.store(clonedStageMask | forceBit, std::memory_order_release);
					newSR->swapchainStageMask.store(clonedSwapMask, std::memory_order_release);
				} else {
					for (auto& e : snapshot) {
						e.releasePayload();
					}
				}
			}
		}
		MVKDevice* revDev = other._pushDescriptor.layout ? other._pushDescriptor.layout->getDevice()
			: (other._layout ? other._layout->getDevice() : nullptr);
		uint64_t newRev = revDev ? revDev->nextSamplerRecordRevision() : (oldSR->recordRevision.load(std::memory_order_relaxed) + 1u);
		newSR->recordRevision.store(newRev, std::memory_order_release);
		_pushDescriptor.samplerRecords.store(newSR, std::memory_order_release);
	} else {
		_pushDescriptor.samplerRecords.store(nullptr, std::memory_order_release);
	}
	// MVKSmallVector has a copy constructor but no copy ASSIGNMENT (the implicit one is deleted),
	// so carry the staged bytes over by hand.
	_pushDescArgBufData.resize(other._pushDescArgBufData.size());
	if (other._pushDescArgBufData.size() > 0) {
		memcpy(_pushDescArgBufData.data(), other._pushDescArgBufData.data(), other._pushDescArgBufData.size());
	}
}

MVKVulkanCommonEncoderState::MVKVulkanCommonEncoderState(const MVKVulkanCommonEncoderState& other) : MVKVulkanCommonEncoderState() {
	copyFrom(other);
}

MVKVulkanCommonEncoderState& MVKVulkanCommonEncoderState::operator=(const MVKVulkanCommonEncoderState& other) {
	if (this != &other) {
		copyFrom(other);
	}
	return *this;
}

#pragma mark - MVKVulkanGraphicsCommandEncoderState

MVKArrayRef<const MTLSamplePosition> MVKVulkanGraphicsCommandEncoderState::getSamplePositions() const {
	MVKArrayRef<const MTLSamplePosition> res;
	if (_pipeline) {
		if (pickRenderState(MVKRenderStateFlag::SampleLocationsEnable).enable.has(MVKRenderStateEnableFlag::SampleLocations)) {
			bool dynamic = _pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::SampleLocations);
			uint32_t count = (dynamic ? &_renderState : &_pipeline->getStaticStateData())->numSampleLocations;
			const MTLSamplePosition* samples = dynamic ? _sampleLocations : _pipeline->getSampleLocations();
			res = MVKArrayRef(samples, count);
		}
	}
	return res;
}

bool MVKVulkanGraphicsCommandEncoderState::isBresenhamLines() const {
	if (!_pipeline)
		return false;
	if (pickRenderState(MVKRenderStateFlag::LineRasterizationMode).lineRasterizationMode != MVKLineRasterizationMode::Bresenham)
		return false;

	switch (_pipeline->getEffectiveOutputPrimitiveType(*this)) {
		case MTLPrimitiveTypeLine:
		case MTLPrimitiveTypeLineStrip:
			return true;

		case MTLPrimitiveTypeTriangle:
		case MTLPrimitiveTypeTriangleStrip: {
			MVKPolygonMode polyMode = pickRenderState(MVKRenderStateFlag::PolygonMode).polygonMode;
			return polyMode == MVKPolygonMode::Lines ||
				   (_pipeline->isAnyMeshRasterPipeline() && polyMode == MVKPolygonMode::Point);
		}

		default:
			return false;
	}
}

void MVKVulkanGraphicsCommandEncoderState::bindDescriptorSets(
	MVKPipelineLayout* layout,
	uint32_t firstSet,
	uint32_t setCount,
	MVKDescriptorSet*const* sets,
	uint32_t dynamicOffsetCount,
	const uint32_t* dynamicOffsets)
{
	if (dynamicOffsetCount > 0 || descriptorSetsHaveOffModeSet(layout, firstSet, setCount)) {
		for (uint32_t i = 0; i <= kMVKShaderStageFragment; i++) {
			MVKShaderStage stage = static_cast<MVKShaderStage>(i);
			::bindDescriptorSets(_implicitBufferData[stage], stage, layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
		}
	}
	for (uint32_t i = 0; i < setCount; i++) {
		_descriptorSets[firstSet + i] = sets[i];
	}
	if (_samplerRecordGatherState) {
		_samplerRecordGatherState->specMemo.allowFastHit = false;
	}
}

void MVKVulkanGraphicsCommandEncoderState::bindVertexBuffers(uint32_t firstBinding, MVKArrayRef<const MVKVertexMTLBufferBinding> buffers) {
	// the vertex-input bounds table reads exactly two members of a binding — its Vulkan RANGE
	// and its stride — so only a write that moves one of those moves the table's cache key. An app
	// that re-binds the same ranges before every draw must not turn the cache back into a per-draw
	// upload. (A changed offset moves the range too whenever the range is the buffer's remainder.)
	bool boundsInputsMoved = false;
	for (size_t i = 0; i < buffers.size(); i++) {
		const MVKVertexMTLBufferBinding& was = _vertexBuffers[firstBinding + i];
		if (was.size != buffers[i].size || was.stride != buffers[i].stride) { boundsInputsMoved = true; break; }
	}
	mvkCopy(&_vertexBuffers[firstBinding], buffers.data(), buffers.size());
	if (boundsInputsMoved) { _vertexBuffersGeneration++; }
}

void MVKVulkanGraphicsCommandEncoderState::copyGraphicsStateFrom(const MVKVulkanGraphicsCommandEncoderState& other) {
	copyFrom(other);
	_pipeline = other._pipeline;
	_renderState = other._renderState;
	mvkCopy(_vertexBuffers, other._vertexBuffers, kMVKMaxBufferCount);
	_vertexBuffersGeneration = other._vertexBuffersGeneration;
	_indexBuffer = other._indexBuffer;
	_implicitBufferData[kMVKShaderStageVertex].copyFrom(other._implicitBufferData[kMVKShaderStageVertex]);
	_dynamicVkPrimitiveTopology = other._dynamicVkPrimitiveTopology;
	_samplerRecordGatherState.reset();
}

#pragma mark - MVKVulkanComputeCommandEncoderState

void MVKVulkanComputeCommandEncoderState::bindDescriptorSets(
	MVKPipelineLayout* layout,
	uint32_t firstSet,
	uint32_t setCount,
	MVKDescriptorSet*const* sets,
	uint32_t dynamicOffsetCount,
	const uint32_t* dynamicOffsets)
{
	if (dynamicOffsetCount > 0 || descriptorSetsHaveOffModeSet(layout, firstSet, setCount)) {
		::bindDescriptorSets(_implicitBufferData, kMVKShaderStageCompute, layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
	}
	for (uint32_t i = 0; i < setCount; i++) {
		_descriptorSets[firstSet + i] = sets[i];
	}
	if (_samplerRecordGatherState) {
		_samplerRecordGatherState->specMemo.allowFastHit = false;
	}
}

#pragma mark - MVKVulkanRayTracingCommandEncoderState

void MVKVulkanRayTracingCommandEncoderState::bindDescriptorSets(
	MVKPipelineLayout* layout,
	uint32_t firstSet,
	uint32_t setCount,
	MVKDescriptorSet*const* sets,
	uint32_t dynamicOffsetCount,
	const uint32_t* dynamicOffsets)
{
	if (dynamicOffsetCount > 0) {
		::bindRTDynamicOffsets(_implicitBufferData, layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
	}
	for (uint32_t i = 0; i < setCount; i++) {
		_descriptorSets[firstSet + i] = sets[i];
	}
}

#pragma mark - MVKMetalGraphicsCommandEncoderState

static uint32_t getSampleCount(VkSampleCountFlags vk) {
	if (vk <= VK_SAMPLE_COUNT_1_BIT)
		return 1;
	if (vk <= VK_SAMPLE_COUNT_2_BIT)
		return 2;
	if (vk <= VK_SAMPLE_COUNT_4_BIT)
		return 4;
	static_assert(kMVKMaxSampleCount == 8, "Cases need update");
	return 8;
}

void MVKMetalGraphicsCommandEncoderState::reset(VkSampleCountFlags sampleCount) {
	memset(static_cast<MVKMetalGraphicsCommandEncoderStateQuickReset*>(this), 0, offsetof(MVKMetalGraphicsCommandEncoderStateQuickReset, MEMSET_RESET_LINE));
	_depthBounds = { 0.0f, 1.0f };
	_lineWidth = 1;
	_sampleCount = getSampleCount(sampleCount);
	_depthStencil.reset();

	// Enabled by default in Metal.
	_flags.set(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable, true);
	_primitiveRestartIndex = 0xFFFFFFFF;
}

void MVKMetalGraphicsCommandEncoderState::bindFragmentBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index) {
	bindBuffer(encoder, buffer, offset, index, _exists.fragment(), _bindings.fragment(), MVKFragmentBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindFragmentBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index) {
	bindBytes(encoder, data, size, index, _exists.fragment(), _bindings.fragment(), MVKFragmentBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindFragmentTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
	bindTexture(encoder, texture, index, _exists.fragment(), _bindings.fragment(), MVKFragmentBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindFragmentSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
	bindSampler(encoder, sampler, index, _exists.fragment(), _bindings.fragment(), MVKFragmentBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindVertexBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index) {
	bindBuffer(encoder, buffer, offset, index, _exists.vertex(), _bindings.vertex(), MVKVertexBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindVertexBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index) {
	bindBytes(encoder, data, size, index, _exists.vertex(), _bindings.vertex(), MVKVertexBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindVertexTexture(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
	bindTexture(encoder, texture, index, _exists.vertex(), _bindings.vertex(), MVKVertexBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindVertexSampler(id<MTLRenderCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
	bindSampler(encoder, sampler, index, _exists.vertex(), _bindings.vertex(), MVKVertexBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindObjectBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index) {
	mvkInvalidateOverwrittenDescSetSlot(_exists.object(), index);
	bindBuffer(encoder, buffer, offset, index, _exists.object(), _bindings.object(), MVKObjectBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindObjectBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index) {
	mvkInvalidateOverwrittenDescSetSlot(_exists.object(), index);
	bindBytes(encoder, data, size, index, _exists.object(), _bindings.object(), MVKObjectBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindMeshBuffer(id<MTLRenderCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index) {
	mvkInvalidateOverwrittenDescSetSlot(_exists.mesh(), index);
	bindBuffer(encoder, buffer, offset, index, _exists.mesh(), _bindings.mesh(), MVKMeshBinder());
}
void MVKMetalGraphicsCommandEncoderState::bindMeshBytes(id<MTLRenderCommandEncoder> encoder, const void* data, size_t size, NSUInteger index) {
	mvkInvalidateOverwrittenDescSetSlot(_exists.mesh(), index);
	bindBytes(encoder, data, size, index, _exists.mesh(), _bindings.mesh(), MVKMeshBinder());
}

void MVKMetalGraphicsCommandEncoderState::changePipeline(MVKGraphicsPipeline* from, MVKGraphicsPipeline* to) {
	_flags.remove(MVKMetalRenderEncoderStateFlag::PipelineReady);
	// Everything that was static is now dirty
	if (from) {
		markDirty(from->getStaticStateFlags());
	}
	if (to)
		markDirty(to->getStaticStateFlags());
	// Output topology or rasterization-disable transitions must re-enter
	// FlagsWithSpecialHandling even when both pipelines declare CullMode/PolygonMode dynamic,
	// so RasterizationDisabledByScissor and Cull/Fill state stay coherent across pipeline switches.
	// Guard on from != to so same-pipeline rebinds skip redundant GS topology checks.
	if (from != to) {
		if ((!from || !to ||
			 from->isAnyMeshRasterPipeline() != to->isAnyMeshRasterPipeline() ||
			 from->getOutputPrimitiveTopologyClass() != to->getOutputPrimitiveTopologyClass() ||
			 from->isRasterizationDisabled() != to->isRasterizationDisabled()) &&
			!mvkGSTestUseInputTopologyRaster()) {
			markDirty({MVKRenderStateFlag::CullMode,
					   MVKRenderStateFlag::FrontFace,
					   MVKRenderStateFlag::PolygonMode,
					   MVKRenderStateFlag::LineWidth,
					   MVKRenderStateFlag::LineRasterizationMode});
		}
		if (__builtin_expect((from && from->usesGSDirectBind()) || (to && to->usesGSDirectBind()), 0)) {
			_exists.mesh().descriptorSetData.reset();
			invalidateImplicitBuffer(_bindings.mesh(), MVKNonVolatileImplicitBuffer::BufferSize);
			invalidateImplicitBuffer(_bindings.mesh(), MVKNonVolatileImplicitBuffer::DynamicOffset);
			_lastGSArgBufFallback = false;
		}
	}
}

static constexpr MVKRenderStateFlags FlagsViewportScissor {
	MVKRenderStateFlag::Viewports,
	MVKRenderStateFlag::Scissors,
};

static constexpr MVKRenderStateFlags FlagsMetalState {
	MVKRenderStateFlag::BlendConstants,
	MVKRenderStateFlag::DepthClipEnable,
	MVKRenderStateFlag::FrontFace,
	MVKRenderStateFlag::StencilReference,
#if MVK_USE_METAL_PRIVATE_API
	MVKRenderStateFlag::LineWidth,
	MVKRenderStateFlag::ProvokingVertexMode,
#endif
};

static constexpr MVKRenderStateFlags FlagsHandledByBindStateData = FlagsViewportScissor | FlagsMetalState;

static bool shouldEmulateReversedDepthViewport(const MVKPhysicalDevice* physicalDevice) {
	return physicalDevice->shouldEmulateReversedDepthViewport();
}

void MVKMetalGraphicsCommandEncoderState::bindStateData(
  id<MTLRenderCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  const MVKRenderStateData& data,
  MVKRenderStateFlags flags,
  const VkViewport* viewports,
  const VkRect2D* scissors) {
	if (flags.hasAny(FlagsViewportScissor)) {
		if (flags.has(MVKRenderStateFlag::Viewports) &&
		  (_numViewports != data.numViewports || !mvkAreEqual(_viewports, viewports, data.numViewports))) {
			_numViewports = data.numViewports;
			mvkCopy(_viewports, viewports, data.numViewports);
			MTLViewport mtlViewports[kMVKMaxViewportScissorCount];
			uint32_t numViewports = data.numViewports;
			uint32_t emulatedReversedDepthViewportMask = 0;
			bool shouldEmulateReversedDepthViewports = shouldEmulateReversedDepthViewport(mvkEncoder.getDevice()->getPhysicalDevice());
			for (uint32_t i = 0; i < numViewports; i++) {
				mtlViewports[i].width = viewports[i].width;
				mtlViewports[i].height = viewports[i].height;
				mtlViewports[i].originX = viewports[i].x;
				mtlViewports[i].originY = viewports[i].y;
				bool isReversedDepthViewport = viewports[i].minDepth > viewports[i].maxDepth;
				// Only reversed Vulkan depth ranges are emulated. Normal depth ranges are passed to Metal unchanged.
				// The reversed range is swapped to preserve arbitrary Vulkan depth subranges after shader Z inversion.
				if (shouldEmulateReversedDepthViewports && isReversedDepthViewport) {
					emulatedReversedDepthViewportMask |= 1u << i;
					mtlViewports[i].znear = viewports[i].maxDepth;
					mtlViewports[i].zfar = viewports[i].minDepth;
				} else {
					mtlViewports[i].znear = viewports[i].minDepth;
					mtlViewports[i].zfar = viewports[i].maxDepth;
				}
			}
			mvkEncoder.getState().setGraphicsEmulatedReversedDepthViewportMask(emulatedReversedDepthViewportMask);
			if (numViewports == 1) {
				[encoder setViewport:mtlViewports[0]];
			} else {
				[encoder setViewports:mtlViewports count:numViewports];
			}
		}
		if (flags.has(MVKRenderStateFlag::Scissors) &&
		  (_numScissors != data.numScissors || !mvkAreEqual(_scissors, scissors, data.numScissors))) {
			if (!_flags.has(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor) || _numScissors != data.numScissors)
				_flags.add(MVKMetalRenderEncoderStateFlag::ScissorDirty);
			_numScissors = data.numScissors;
			mvkCopy(_scissors, scissors, data.numScissors);
		}
	}

	if (flags.hasAny(FlagsMetalState)) {
		if (flags.has(MVKRenderStateFlag::BlendConstants) && !mvkAreEqual(&_blendConstants, &data.blendConstants)) {
			_blendConstants = data.blendConstants;
			const float* c = data.blendConstants.float32;
			[encoder setBlendColorRed:c[0] green:c[1] blue:c[2] alpha:c[3]];
		}
		if (flags.has(MVKRenderStateFlag::DepthClipEnable)) {
			bool enable = data.enable.has(MVKRenderStateEnableFlag::DepthClamp);
			if (_flags.has(MVKMetalRenderEncoderStateFlag::DepthClampEnable) != enable) {
				_flags.flip(MVKMetalRenderEncoderStateFlag::DepthClampEnable);
				[encoder setDepthClipMode:enable ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
			}
		}
		if (flags.has(MVKRenderStateFlag::FrontFace) && _frontFace != data.frontFace) {
			_frontFace = data.frontFace;
			[encoder setFrontFacingWinding:static_cast<MTLWinding>(data.frontFace)];
		}
		if (flags.has(MVKRenderStateFlag::StencilReference) && !mvkAreEqual(&_stencilReference, &data.stencilReference)) {
			_stencilReference = data.stencilReference;
			if (_stencilReference.frontFaceValue == _stencilReference.backFaceValue)
				[encoder setStencilReferenceValue:_stencilReference.frontFaceValue];
			else
				[encoder setStencilFrontReferenceValue:_stencilReference.frontFaceValue backReferenceValue:_stencilReference.backFaceValue];
		}
#if MVK_USE_METAL_PRIVATE_API
		if (mvkEncoder.getMVKConfig().useMetalPrivateAPI) {
			auto mvkRendEnc = static_cast<id<MVKMTLRenderCommandEncoder>>(encoder);
			if (flags.has(MVKRenderStateFlag::LineWidth) && _lineWidth != data.lineWidth) {
				_lineWidth = data.lineWidth;
				if ([mvkRendEnc respondsToSelector:@selector(setLineWidth:)]) {
					[mvkRendEnc setLineWidth:_lineWidth];
				}
			}
			if (flags.has(MVKRenderStateFlag::ProvokingVertexMode) && _provokingVertexMode != data.provokingVertexMode) {
				_provokingVertexMode = data.provokingVertexMode;
				if ([mvkRendEnc respondsToSelector:@selector(setProvokingVertexMode:)]) {
					[mvkRendEnc setProvokingVertexMode:_provokingVertexMode];
				}
			}
		}
#endif
	}
}

void MVKMetalGraphicsCommandEncoderState::bindState(
	id<MTLRenderCommandEncoder> encoder,
	MVKCommandEncoder& mvkEncoder,
	const MVKVulkanGraphicsCommandEncoderState& vk)
{
	MVKGraphicsPipeline* pipeline = vk._pipeline;
	MVKRenderStateFlags staticStateFlags = pipeline->getStaticStateFlags();
	MVKRenderStateFlags dynamicStateFlags = pipeline->getDynamicStateFlags();
	MVKRenderStateFlags anyStateNeeded = (staticStateFlags | dynamicStateFlags).removingAll(_stateReady);
	const MVKRenderStateData& staticStateData = pipeline->getStaticStateData();
	const MVKRenderStateData& dynamicStateData = vk._renderState;
#define PICK_STATE(x) (dynamicStateFlags.has(MVKRenderStateFlag::x) ? &dynamicStateData : &staticStateData)
	// Handle anything that requires data from multiple (possibly different) sources out here

	// Polygon mode and primitive topology need to be handled specially, as we implement point mode by switching the primitive topology
	// Cull mode and discard both are specially handled only when using dynamic state
	// Whether cull mode discards is affected by whether we're rendering triangles, so do all of them at once
	static constexpr MVKRenderStateFlags FlagsWithSpecialHandling = {
		MVKRenderStateFlag::CullMode,
		MVKRenderStateFlag::PolygonMode,
		MVKRenderStateFlag::PrimitiveTopology,
		MVKRenderStateFlag::RasterizerDiscardEnable,
	};
	if (anyStateNeeded.hasAny(FlagsWithSpecialHandling)) {
		// Special handling, static can override dynamic due to Metal not supporting full dynamic topology
		_stateReady.addAll(FlagsWithSpecialHandling);
		uint8_t prim = static_cast<uint8_t>(pipeline->getEffectiveOutputPrimitiveType(vk));
		MVKPolygonMode fill = PICK_STATE(PolygonMode)->polygonMode;
		if (fill == MVKPolygonMode::Point) {
			MTLPrimitiveTopologyClass topologyClass = pipeline->getPrimitiveTopologyClass();
			if (topologyClass == MTLPrimitiveTopologyClassPoint || topologyClass == MTLPrimitiveTopologyClassUnspecified) {
				// Supported by pipeline, yay
				prim = MTLPrimitiveTypePoint;
			} else if (topologyClass == MTLPrimitiveTopologyClassTriangle) {
				// Not supported, lines are probably closer than fill
				fill = MVKPolygonMode::Lines;
				if (pipeline->isAnyMeshRasterPipeline() && !dynamicStateFlags.has(MVKRenderStateFlag::PolygonMode)) {
					mvkEncoder.reportWarning(VK_ERROR_FEATURE_NOT_PRESENT,
						"Metal does not support VK_POLYGON_MODE_POINT on mesh or emulated geometry pipelines; degrading fill mode to lines.");
				} else {
					mvkEncoder.reportWarning(VK_ERROR_FEATURE_NOT_PRESENT,
						"vkCmdSetPolygonModeEXT(): Metal does not support setting VK_POLYGON_MODE_POINT dynamically.");
				}
			}
		}
		_primitiveType = prim;
		bool isTriangle = prim == MTLPrimitiveTypeTriangle || prim == MTLPrimitiveTypeTriangleStrip;
		// Fill mode only affects triangles in Metal, might as well save a few API calls
		if (isTriangle && fill != _polygonMode) {
			_polygonMode = fill;
			[encoder setTriangleFillMode:static_cast<MTLTriangleFillMode>(fill)];
		}
		// Same for cull mode
		uint8_t cull = PICK_STATE(CullMode)->cullMode;
		if (isTriangle && cull != _cullMode) {
			_cullMode = cull;
			[encoder setCullMode:static_cast<MTLCullMode>(cull)];
		}

		MVKRenderStateEnableFlags dynEnable = dynamicStateData.enable;
		bool dynRasterizationDisable = isTriangle && PICK_STATE(CullMode)->enable.has(MVKRenderStateEnableFlag::CullBothFaces);
		dynRasterizationDisable |= dynamicStateFlags.has(MVKRenderStateFlag::RasterizerDiscardEnable) && dynEnable.has(MVKRenderStateEnableFlag::RasterizerDiscard);
		bool staticRasterizationDisable = pipeline->isRasterizationDisabled();

		if (dynRasterizationDisable != _flags.has(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor) && !staticRasterizationDisable) {
			_flags.flip(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor);
			_flags.add(MVKMetalRenderEncoderStateFlag::ScissorDirty);
		}
	}

	// Depth stencil has many sources that all go together into one Metal DepthStencilState
	static constexpr MVKRenderStateFlags FlagsDepthStencil {
		MVKRenderStateFlag::DepthCompareOp,
		MVKRenderStateFlag::DepthTestEnable,
		MVKRenderStateFlag::DepthWriteEnable,
		MVKRenderStateFlag::StencilCompareMask,
		MVKRenderStateFlag::StencilOp,
		MVKRenderStateFlag::StencilTestEnable,
		MVKRenderStateFlag::StencilWriteMask,
	};
	if (anyStateNeeded.hasAny(FlagsDepthStencil)) {
		_stateReady.addAll(FlagsDepthStencil);
		MVKRenderSubpass* subpass = mvkEncoder.getSubpass();
		MVKMTLDepthStencilDescriptorData desc;
		if (subpass->isStencilAttachmentUsed() && PICK_STATE(StencilTestEnable)->depthStencil.stencilTestEnabled) {
			const MVKMTLDepthStencilDescriptorData& op = PICK_STATE(StencilOp)->depthStencil;
			desc.backFaceStencilData.op = op.backFaceStencilData.op;
			desc.frontFaceStencilData.op = op.frontFaceStencilData.op;
			const MVKMTLDepthStencilDescriptorData& read = PICK_STATE(StencilCompareMask)->depthStencil;
			desc.backFaceStencilData.readMask = read.backFaceStencilData.readMask;
			desc.frontFaceStencilData.readMask = read.frontFaceStencilData.readMask;
			const MVKMTLDepthStencilDescriptorData& write = PICK_STATE(StencilWriteMask)->depthStencil;
			desc.backFaceStencilData.writeMask = write.backFaceStencilData.writeMask;
			desc.frontFaceStencilData.writeMask = write.frontFaceStencilData.writeMask;
		}
		if (subpass->isDepthAttachmentUsed() && PICK_STATE(DepthTestEnable)->enable.has(MVKRenderStateEnableFlag::DepthTest)) {
			desc.depthWriteEnabled = PICK_STATE(DepthWriteEnable)->depthStencil.depthWriteEnabled;
			desc.depthCompareFunction = PICK_STATE(DepthCompareOp)->depthStencil.depthCompareFunction;
		}
		desc.simplify(true);
		if (!mvkAreEqual(&desc, &_depthStencil)) {
			_depthStencil = desc;
			[encoder setDepthStencilState:mvkEncoder.getCommandEncodingPool()->getMTLDepthStencilState(desc)];
		}
	}

	// Flags with a separate enable flag can come from two places at once
	static constexpr MVKRenderStateFlags FlagsWithEnable {
		MVKRenderStateFlag::DepthBias,
		MVKRenderStateFlag::DepthBiasEnable,
#if MVK_XCODE_26
		MVKRenderStateFlag::DepthBounds,
		MVKRenderStateFlag::DepthBoundsTestEnable,
#endif
#if MVK_USE_METAL_PRIVATE_API
		MVKRenderStateFlag::PrimitiveRestartEnable,
#endif
	};
	if (anyStateNeeded.hasAny(FlagsWithEnable)) {
		_stateReady.addAll(anyStateNeeded & FlagsWithEnable);
		MVKRenderSubpass* subpass = mvkEncoder.getSubpass();
		const bool depthAttachmentUsed = subpass && subpass->isDepthAttachmentUsed();
		if (anyStateNeeded.hasAny({ MVKRenderStateFlag::DepthBias, MVKRenderStateFlag::DepthBiasEnable })) {
			bool wasEnabled = _flags.has(MVKMetalRenderEncoderStateFlag::DepthBiasEnable);
			if (depthAttachmentUsed && PICK_STATE(DepthBiasEnable)->enable.has(MVKRenderStateEnableFlag::DepthBias)) {
				const MVKDepthBias& src = PICK_STATE(DepthBias)->depthBias;
				if (!wasEnabled || !mvkAreEqual(&src, &_depthBias)) {
					_flags.add(MVKMetalRenderEncoderStateFlag::DepthBiasEnable);
					_depthBias = src;
					[encoder setDepthBias:src.depthBiasConstantFactor
					           slopeScale:src.depthBiasSlopeFactor
					                clamp:src.depthBiasClamp];
				}
			} else if (wasEnabled) {
				_flags.remove(MVKMetalRenderEncoderStateFlag::DepthBiasEnable);
				if (_depthBias.depthBiasConstantFactor != 0.0f ||
					_depthBias.depthBiasSlopeFactor != 0.0f ||
					_depthBias.depthBiasClamp != 0.0f) {
					_depthBias = { 0.0f, 0.0f, 0.0f };
					[encoder setDepthBias:0 slopeScale:0 clamp:0];
				}
			}
		}
#if MVK_XCODE_26
		if (anyStateNeeded.hasAny({ MVKRenderStateFlag::DepthBounds, MVKRenderStateFlag::DepthBoundsTestEnable })) {
			if (mvkEncoder.getMetalFeatures().depthBoundsTest) {
				if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
					bool wasEnabled = _flags.has(MVKMetalRenderEncoderStateFlag::DepthBoundsEnable);
					if (depthAttachmentUsed && PICK_STATE(DepthBoundsTestEnable)->enable.has(MVKRenderStateEnableFlag::DepthBoundsTest)) {
						const MVKDepthBounds& src = PICK_STATE(DepthBounds)->depthBounds;
						// Without VK_EXT_depth_range_unrestricted, Vulkan confines attachment depths
						// to [0.0, 1.0]; sanitize NaN/-0.0/out-of-range/inverted bounds before Metal
						// validation rejects them.
						float minBound = (src.minDepthBound > 0.0f) ? ((src.minDepthBound <= 1.0f) ? src.minDepthBound : 1.0f) : 0.0f;
						float maxBound = (src.maxDepthBound > 0.0f) ? ((src.maxDepthBound <= 1.0f) ? src.maxDepthBound : 1.0f) : 0.0f;
						if (maxBound < minBound) { maxBound = minBound; }
						if (!wasEnabled || (minBound != _depthBounds.minDepthBound) || (maxBound != _depthBounds.maxDepthBound)) {
							_flags.add(MVKMetalRenderEncoderStateFlag::DepthBoundsEnable);
							_depthBounds = { minBound, maxBound };
							[encoder setDepthTestMinBound:minBound maxBound:maxBound];
						}
					} else if (wasEnabled) {
						_flags.remove(MVKMetalRenderEncoderStateFlag::DepthBoundsEnable);
						_depthBounds = { 0.0f, 1.0f };
						[encoder setDepthTestMinBound:0.0f maxBound:1.0f];
					}
				}
			} else if (depthAttachmentUsed && mvkEncoder.getMVKConfig().forceDepthBounds &&
			           PICK_STATE(DepthBoundsTestEnable)->enable.has(MVKRenderStateEnableFlag::DepthBoundsTest)) {
				const MVKDepthBounds& src = PICK_STATE(DepthBounds)->depthBounds;
				if (src.minDepthBound > 0.0f || src.maxDepthBound < 1.0f) {
					mvkEncoder.getDevice()->warnForcedDepthBoundsSkipped(src.minDepthBound, src.maxDepthBound);
				}
			}
		}
#endif
#if MVK_USE_METAL_PRIVATE_API
		if (anyStateNeeded.has(MVKRenderStateFlag::PrimitiveRestartEnable) &&
		    mvkEncoder.getMVKConfig().useMetalPrivateAPI &&
		    [mvkEncoder._mtlRenderEncoder respondsToSelector:@selector(setPrimitiveRestartEnabled:index:)])
		{
			auto mvkRendEnc = static_cast<id<MVKMTLRenderCommandEncoder>>(mvkEncoder._mtlRenderEncoder);
			bool wasEnabled = _flags.has(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable);
			if (PICK_STATE(PrimitiveRestartEnable)->enable.has(MVKRenderStateEnableFlag::PrimitiveRestart)) {
				const uint32_t index = mvkPrimRestartIndexFromVkIndexType(vk._indexBuffer.vkIndexType);
				if (!wasEnabled || _primitiveRestartIndex != index) {
					_flags.add(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable);
					_primitiveRestartIndex = index;
					[mvkRendEnc setPrimitiveRestartEnabled:true index:index];
				}
			} else if (wasEnabled) {
				_flags.remove(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable);
				[mvkRendEnc setPrimitiveRestartEnabled:false index:0xFFFFFFFF];
			}
		}
#endif
	}
#undef PICK_STATE

	// For all the things that are sourced from one place, do them in two separate calls to bindStateData
	MVKRenderStateFlags handledByBindStateData = anyStateNeeded & FlagsHandledByBindStateData;
	_stateReady.addAll(handledByBindStateData);
	if (MVKRenderStateFlags neededStatic = handledByBindStateData & staticStateFlags; !neededStatic.empty()) {
		bindStateData(encoder, mvkEncoder, staticStateData, neededStatic, pipeline->getViewports(), pipeline->getScissors());
	}
	if (MVKRenderStateFlags neededDynamic = handledByBindStateData & dynamicStateFlags; !neededDynamic.empty()) {
		bindStateData(encoder, mvkEncoder, dynamicStateData, neededDynamic, vk._viewports, vk._scissors);
	}

	// Scissor can be affected by a number of things so do it at the end
	if (_flags.has(MVKMetalRenderEncoderStateFlag::ScissorDirty)) {
		_flags.remove(MVKMetalRenderEncoderStateFlag::ScissorDirty);
		MTLScissorRect mtlScissors[kMVKMaxViewportScissorCount];
		uint32_t numScissors = _numScissors;
		if (_flags.has(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor)) {
			mvkClear(mtlScissors, numScissors);
		} else {
			for (uint32_t i = 0; i < numScissors; i++)
				mtlScissors[i] = mvkMTLScissorRectFromVkRect2D(mvkEncoder.clipToRenderArea(_scissors[i]));
		}
		if (numScissors == 1) {
			[encoder setScissorRect:mtlScissors[0]];
		} else {
			[encoder setScissorRects:mtlScissors count:numScissors];
		}
	}
}

/**
 * Inline lock-free fast-hit check for MVKSamplerRecordSpecMemo (<= 2-3 ns steady state,
 * zero acquire loads and zero out-of-line calls on steady-state draw/dispatch hits).
 * Memory model: every pointer/epoch/revision stored in `memo` was previously acquired on
 * this encoder thread via resolveMemoized()/extractKey(); equality on relaxed loads implies
 * no newer publication occurred and preserves full happens-before, while any mismatch falls
 * back to the acquire path in MVKSamplerRecordSpecCache::resolveMemoized().
 */
static inline id mvkTryFastHitSamplerRecordSpecMemo(
	const MVKSamplerRecordSpecMemo& memo,
	const MVKSamplerRecordSpecCache* sc,
	id fallbackPSO,
	MVKArrayRef<MVKDescriptorSet* const> vkDescSets) {
	if (__builtin_expect(!memo.allowFastHit ||
	                     memo.specCache != sc ||
	                     memo.fallbackPSO != fallbackPSO ||
	                     !memo.publishedEpochPtr, 0)) {
		return nil;
	}
	if (__builtin_expect(memo.publishedEpochPtr->load(std::memory_order_relaxed) != memo.publishedEpoch, 0)) {
		return nil;
	}
	if (__builtin_expect(memo.skipSetCheckOnFastHit, 1)) {
		return memo.resolvedPSO;
	}
	uint8_t m = memo.watchedSetMask;
	while (m) {
		uint32_t s = static_cast<uint32_t>(__builtin_ctz(m));
		m &= static_cast<uint8_t>(m - 1u);
		const MVKDescriptorSet* ds = (s < vkDescSets.size()) ? vkDescSets[s] : nullptr;
		if (__builtin_expect(ds != memo.sets[s], 0)) {
			return nil;
		}
		if (ds) {
			const MVKDescriptorSetSamplerRecords* curSr = ds->getColdRecords(std::memory_order_relaxed);
			if (__builtin_expect(curSr != memo.srPtrs[s], 0)) {
				return nil;
			}
			if (curSr && __builtin_expect(curSr->recordRevision.load(std::memory_order_relaxed) != memo.revisions[s], 0)) {
				return nil;
			}
		}
	}
	return memo.resolvedPSO;
}

void MVKMetalGraphicsCommandEncoderState::prepareDraw(
  id<MTLRenderCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  MVKVulkanGraphicsCommandEncoderState& vk,
  const MVKVulkanSharedCommandEncoderState& vkShared) {
	MVKGraphicsPipeline* pipeline = vk._pipeline;
	MVKSamplerLoweringSlot slot = mvkEncoder.drawSamplerLoweringSlot();
	const bool useGSArgBufFallback =
		__builtin_expect(pipeline->usesGSDirectBind(), 0) &&
		mvkEncoder.getDevice()->hasAnyGSCopyTaintedSet() &&
		pipeline->shouldUseGSArgBufFallback(vk._descriptorSets);
	id<MTLRenderPipelineState> mainPipeline = pipeline->getMainPipelineState(slot, useGSArgBufFallback);
	if (!mainPipeline) { // Abort if pipeline could not be created.
		_flags.remove(MVKMetalRenderEncoderStateFlag::PipelineReady);
		return;
	}

	vk.uploadPushDescriptorArgBufIfNeeded(mvkEncoder, 0u);

	if (__builtin_expect(useGSArgBufFallback || _lastGSArgBufFallback, 0)) {
		if (useGSArgBufFallback != _lastGSArgBufFallback) {
			_lastGSArgBufFallback = useGSArgBufFallback;
			_flags.remove(MVKMetalRenderEncoderStateFlag::PipelineReady);
			_exists.mesh().descriptorSetData.reset();
			invalidateImplicitBuffer(_bindings.mesh(), MVKNonVolatileImplicitBuffer::BufferSize);
			invalidateImplicitBuffer(_bindings.mesh(), MVKNonVolatileImplicitBuffer::DynamicOffset);
		}
	}

	// Pipeline
	MVKSamplerRecordSpecCache* sc =
		(pipeline->usesSamplerLowering() && !useGSArgBufFallback && !pipeline->isTessellationPipeline())
		? pipeline->getSamplerRecordSpecCache(slot)
		: nullptr;
	bool needPipelineUpdate = !_flags.has(MVKMetalRenderEncoderStateFlag::PipelineReady);
	if (!needPipelineUpdate) {
		if (sc) {
			MVKSamplerRecordGatherState* gs = vk._samplerRecordGatherState.get();
			id<MTLRenderPipelineState> fastPSO = gs
				? (id<MTLRenderPipelineState>)mvkTryFastHitSamplerRecordSpecMemo(
					gs->specMemo, sc, mainPipeline,
					MVKArrayRef<MVKDescriptorSet* const>(vk._descriptorSets, kMVKMaxDescriptorSetCount))
				: nil;
			if (__builtin_expect(fastPSO != nil, 1)) {
				if (__builtin_expect(fastPSO != _pipeline, 0)) {
					_pipeline = fastPSO;
					[encoder setRenderPipelineState:fastPSO];
				}
			} else {
				needPipelineUpdate = true;
			}
		} else if (pipeline->hasLazySamplerLoweringTwin() &&
		           mvkEncoder.getDevice()->hasCreatedNonZeroSamplerRecord()) {
			needPipelineUpdate = (mainPipeline != _pipeline);
		}
	}
	if (__builtin_expect(needPipelineUpdate, 0)) {
		_flags.add(MVKMetalRenderEncoderStateFlag::PipelineReady);
		id<MTLRenderPipelineState> mtlPipeline;
		const MVKRenderSubpass* subpass = mvkEncoder.getSubpass();
		if (subpass->isMultiview() && !pipeline->isTessellationPipeline()) {
			mtlPipeline = pipeline->getMultiviewPipelineState(subpass->getViewCountInMetalPass(mvkEncoder.getMultiviewPassIndex()), slot, useGSArgBufFallback);
		} else {
			mtlPipeline = mainPipeline;
			if (sc) {
				if (!vk._samplerRecordGatherState) {
					vk._samplerRecordGatherState = std::make_unique<MVKSamplerRecordGatherState>();
				}
				mtlPipeline = sc->resolveRenderMemoized(
					vk._samplerRecordGatherState->specMemo,
					mtlPipeline,
					mvkEncoder,
					MVKArrayRef<MVKDescriptorSet* const>(vk._descriptorSets, kMVKMaxDescriptorSetCount));
			}
		}
		if (mtlPipeline != _pipeline) {
			_pipeline = mtlPipeline;
			[encoder setRenderPipelineState:mtlPipeline];
		}
	}
	if (pipeline->isAnyMeshRasterPipeline()) {
		mvkEncoder.noteRenderObjectMeshWork();
	} else {
		mvkEncoder.noteRenderVertexWork();
	}

	// State
	bindState(encoder, mvkEncoder, vk);

	// Resources
	if (pipeline->isTessellationPipeline()) {
		bindVulkanGraphicsToMetalGraphics(encoder, mvkEncoder, vk, vkShared, *this, pipeline, kMVKShaderStageTessEval, MVKMetalGraphicsStage::Vertex);
	} else if (pipeline->isAnyMeshRasterPipeline()) {
		// The emulated GS (feeder consumed its vertex attributes) OR an app VK_EXT_mesh_shader mesh
		// module (Mesh shader) runs as the Metal mesh stage — both ride the Geometry slot, and
		// neither binds vertex buffers.
		bindVulkanGraphicsToMetalGraphics(encoder, mvkEncoder, vk, vkShared, *this, pipeline, kMVKShaderStageGeometry, MVKMetalGraphicsStage::Mesh, useGSArgBufFallback);
		// Mesh shader: an app task (object) stage rides the Vertex slot and runs as the Metal
		// object stage. Route its Vulkan Vertex-slot descriptors to the Object binder; it binds no
		// vertex buffers (a mesh pipeline has no vertex input — the Vertex slot is the task's alias).
		if (pipeline->hasTaskStage()) {
			bindVulkanGraphicsToMetalGraphics(encoder, mvkEncoder, vk, vkShared, *this, pipeline, kMVKShaderStageVertex, MVKMetalGraphicsStage::Object);
		}
	} else {
		bindVulkanGraphicsToMetalGraphics(encoder, mvkEncoder, vk, vkShared, *this, pipeline, kMVKShaderStageVertex,   MVKMetalGraphicsStage::Vertex);
		bindVertexBuffers(encoder, vk, _exists.vertex(), _bindings.vertex(), MVKVertexBufferBinder::Vertex());
		// the bound the stage-in guard reads, in the units of the element
		// index the hardware fetched — so the Metal pass's view count goes in with it.
		{
			const MVKRenderSubpass* vibSubpass = mvkEncoder.getSubpass();
			uint32_t vibViews = (vibSubpass->isMultiview() && !pipeline->isTessellationPipeline())
			                    ? vibSubpass->getViewCountInMetalPass(mvkEncoder.getMultiviewPassIndex()) : 1;
			bindVertexInputBounds(encoder, vk, pipeline, vibViews, slot, _exists.vertex(), _bindings.vertex(),
			                      _vertexBoundsKey, MVKResourceBinder::Vertex());
		}
	}
	bindVulkanGraphicsToMetalGraphics(encoder, mvkEncoder, vk, vkShared, *this, pipeline, kMVKShaderStageFragment, MVKMetalGraphicsStage::Fragment);
	auto& useRes = mvkEncoder.getState().mtlShared()._useResource;
	if (__builtin_expect(useRes.hasPending(), 0)) {
		useRes.bindAndResetGraphics(encoder, mvkEncoder.getPhysicalDevice()->supportsMeshShaders());
	}
}

void MVKMetalGraphicsCommandEncoderState::prepareHelperDraw(
  id<MTLRenderCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  const MVKHelperDrawState& state) {
	_stateReady.removeAll({
		MVKRenderStateFlag::CullMode,
		MVKRenderStateFlag::DepthBiasEnable,
		MVKRenderStateFlag::DepthBoundsTestEnable,
		MVKRenderStateFlag::DepthCompareOp,
		MVKRenderStateFlag::DepthTestEnable,
		MVKRenderStateFlag::DepthWriteEnable,
		MVKRenderStateFlag::LineWidth,
		MVKRenderStateFlag::PolygonMode,
		MVKRenderStateFlag::PrimitiveRestartEnable,
		MVKRenderStateFlag::ProvokingVertexMode,
		MVKRenderStateFlag::RasterizerDiscardEnable,
		MVKRenderStateFlag::Scissors,
		MVKRenderStateFlag::StencilCompareMask,
		MVKRenderStateFlag::StencilOp,
		MVKRenderStateFlag::StencilReference,
		MVKRenderStateFlag::StencilTestEnable,
		MVKRenderStateFlag::StencilWriteMask,
		MVKRenderStateFlag::Viewports,
	});
	_flags.removeAll({
		MVKMetalRenderEncoderStateFlag::PipelineReady,
	});
	if (_pipeline != state.pipeline) {
		_pipeline = state.pipeline;
		[encoder setRenderPipelineState:state.pipeline];
	}
	mvkEncoder.noteRenderVertexWork();
	if (_cullMode != MTLCullModeNone) {
		_cullMode = MTLCullModeNone;
		[encoder setCullMode:MTLCullModeNone];
	}
	if (_flags.has(MVKMetalRenderEncoderStateFlag::DepthBiasEnable)) {
		_flags.remove(MVKMetalRenderEncoderStateFlag::DepthBiasEnable);
		[encoder setDepthBias:0 slopeScale:0 clamp:0];
	}
	if (_polygonMode != MVKPolygonMode::Fill) {
		_polygonMode = MVKPolygonMode::Fill;
		[encoder setTriangleFillMode:MTLTriangleFillModeFill];
	}
	MVKMTLDepthStencilDescriptorData ds = MVKMTLDepthStencilDescriptorData::Write(state.writeDepth, state.writeStencil);
	if (!mvkAreEqual(&_depthStencil, &ds)) {
		_depthStencil = ds;
		[encoder setDepthStencilState:mvkEncoder.getCommandEncodingPool()->getMTLDepthStencilState(state.writeDepth, state.writeStencil)];
	}
	if (state.writeStencil && (_stencilReference.backFaceValue  != state.stencilReference
	                        || _stencilReference.frontFaceValue != state.stencilReference))
	{
		_stencilReference.backFaceValue  = state.stencilReference;
		_stencilReference.frontFaceValue = state.stencilReference;
		[encoder setStencilReferenceValue:state.stencilReference];
	}
	if (_flags.has(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor)
	    || _numScissors != 1 || !mvkAreEqual(&_scissors[0], &state.viewportAndScissor))
	{
		_flags.remove(MVKMetalRenderEncoderStateFlag::RasterizationDisabledByScissor);
		_numScissors = 1;
		_scissors[0] = state.viewportAndScissor;
		[encoder setScissorRect:mvkMTLScissorRectFromVkRect2D(state.viewportAndScissor)];
	}
	VkViewport viewport = {
		static_cast<float>(state.viewportAndScissor.offset.x),
		static_cast<float>(state.viewportAndScissor.offset.y),
		static_cast<float>(state.viewportAndScissor.extent.width),
		static_cast<float>(state.viewportAndScissor.extent.height),
		0,
		1
	};
	if (_numViewports != 1 || !mvkAreEqual(&_viewports[0], &viewport)) {
		_numViewports = 1;
		_viewports[0] = viewport;
		[encoder setViewport:mvkMTLViewportFromVkViewport(viewport)];
	}
#if MVK_USE_METAL_PRIVATE_API
	if (mvkEncoder.getMVKConfig().useMetalPrivateAPI) {
		auto mvkRendEnc = static_cast<id<MVKMTLRenderCommandEncoder>>(encoder);
		if ((!_flags.has(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable) || _primitiveRestartIndex != 0xFFFFFFFF)) {
			_flags.add(MVKMetalRenderEncoderStateFlag::PrimitiveRestartEnable);
			_primitiveRestartIndex = 0xFFFFFFFF;
			if ([mvkEncoder._mtlRenderEncoder respondsToSelector:@selector(setPrimitiveRestartEnabled:index:)]) {
				[mvkRendEnc setPrimitiveRestartEnabled:true index:_primitiveRestartIndex];
			}
		}
		if (_provokingVertexMode != 0) {
			_provokingVertexMode = MTLProvokingVertexModeFirst;
			if ([mvkEncoder._mtlRenderEncoder respondsToSelector:@selector(setProvokingVertexMode:)]) {
				[mvkRendEnc setProvokingVertexMode:_provokingVertexMode];
			}
		}
	}
#endif
	mvkEncoder._occlusionQueryState.prepareHelperDraw(encoder, &mvkEncoder);
}

#pragma mark - MVKMetalComputeCommandEncoderState


void MVKMetalComputeCommandEncoderState::bindPipeline(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
	_vkPipeline = nullptr;
	if (_pipeline != pipeline) {
		_pipeline = pipeline;
		[encoder setComputePipelineState:pipeline];
	}
}
void MVKMetalComputeCommandEncoderState::bindBuffer(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buffer, VkDeviceSize offset, NSUInteger index) {
	::bindBuffer(encoder, buffer, offset, index, _exists, _bindings, MVKComputeBinder());
}
void MVKMetalComputeCommandEncoderState::bindBytes(id<MTLComputeCommandEncoder> encoder, const void* data, size_t size, NSUInteger index) {
	::bindBytes(encoder, data, size, index, _exists, _bindings, MVKComputeBinder());
}
void MVKMetalComputeCommandEncoderState::bindTexture(id<MTLComputeCommandEncoder> encoder, id<MTLTexture> texture, NSUInteger index) {
	::bindTexture(encoder, texture, index, _exists, _bindings, MVKComputeBinder());
}
void MVKMetalComputeCommandEncoderState::bindSampler(id<MTLComputeCommandEncoder> encoder, id<MTLSamplerState> sampler, NSUInteger index) {
	::bindSampler(encoder, sampler, index, _exists, _bindings, MVKComputeBinder());
}

void MVKMetalComputeCommandEncoderState::prepareComputeDispatch(
  id<MTLComputeCommandEncoder> encoder,
  MVKCommandEncoder& mvkEncoder,
  MVKVulkanComputeCommandEncoderState& vk,
  const MVKVulkanSharedCommandEncoderState& vkShared) {
	MVKComputePipeline* pipeline = vk._pipeline;
	id<MTLComputePipelineState> mtlPipeline = pipeline->getPipelineState();
	if (!mtlPipeline) // Abort if pipeline could not be created.
		return;

	vk.uploadPushDescriptorArgBufIfNeeded(mvkEncoder, 1u);

	MVKDynamicSamplerLoweringReq dynReq = mvkComputeDynamicSamplerLoweringMask(pipeline, vk._descriptorSets);
	const MVKPipelineStageResourceInfo* stageResources = nullptr;
	MVKSamplerLoweringSlot slot = pipeline->resolveSamplerLoweringSlot(dynReq, &mtlPipeline, &stageResources);

	if (MVKSamplerRecordSpecCache* sc = pipeline->getSamplerRecordSpecCache(slot)) {
		MVKSamplerRecordGatherState* gs = vk._samplerRecordGatherState.get();
		id<MTLComputePipelineState> fastPSO = gs
			? (id<MTLComputePipelineState>)mvkTryFastHitSamplerRecordSpecMemo(
				gs->specMemo, sc, mtlPipeline,
				MVKArrayRef<MVKDescriptorSet* const>(vk._descriptorSets, kMVKMaxDescriptorSetCount))
			: nil;
		if (__builtin_expect(fastPSO != nil, 1)) {
			mtlPipeline = fastPSO;
		} else {
			if (!gs) {
				vk._samplerRecordGatherState = std::make_unique<MVKSamplerRecordGatherState>();
				gs = vk._samplerRecordGatherState.get();
			}
			mtlPipeline = sc->resolveComputeMemoized(
				gs->specMemo,
				mtlPipeline,
				mvkEncoder,
				MVKArrayRef<MVKDescriptorSet* const>(vk._descriptorSets, kMVKMaxDescriptorSetCount));
		}
	}

	_vkPipeline = pipeline;

	if (_pipeline != mtlPipeline) {
		_pipeline = mtlPipeline;
		[encoder setComputePipelineState:mtlPipeline];
	}

	if (_vkStage != kMVKShaderStageCompute) {
		if (_vkStage != kMVKShaderStageCount) {
			// Switching between graphics and compute, need to invalidate implicit buffers too
			invalidateDescriptorSetImplicitBuffers(*this, !mvkEncoder.getMetalFeatures().nativeTextureSwizzle);
			invalidateImplicitBuffer(*this, MVKNonVolatileImplicitBuffer::SamplerRecords);
			_exists.descriptorSetData.reset();
		}
		_vkStage = kMVKShaderStageCompute;
	}

	MVKSamplerRecordGatherState* activeGatherState = nullptr;
	if (pipeline->activeLoweringMask(slot) != 0 &&
	    stageResources->implicitBuffers.needed.has(MVKImplicitBuffer::SamplerRecords)) {
		if (gatherSamplerRecords(vk._samplerRecordGatherState, mvkEncoder, pipeline, vk._descriptorSets)) {
			invalidateImplicitBuffer(*this, MVKNonVolatileImplicitBuffer::SamplerRecords);
		}
		activeGatherState = vk._samplerRecordGatherState.get();
	}

	bindVulkanComputeToMetalCompute(encoder, mvkEncoder, vk, vkShared, *this, *stageResources, activeGatherState);
	mvkEncoder.getState().mtlShared()._useResource.bindAndResetCompute(encoder);
}

void MVKMetalComputeCommandEncoderState::prepareRenderDispatch(
	id<MTLComputeCommandEncoder> encoder,
	MVKCommandEncoder& mvkEncoder,
	MVKVulkanGraphicsCommandEncoderState& vk,
	const MVKVulkanSharedCommandEncoderState& vkShared,
	MVKShaderStage stage)
{
	MVKGraphicsPipeline* pipeline = vk._pipeline;
	MVKSamplerLoweringSlot slot = mvkEncoder.drawSamplerLoweringSlot();
	// A nil render pipeline state stands in for "pipeline could not be created" — except on a
	// transform-feedback pipeline (Transform feedback), which legitimately has none: its capture pass IS
	// the whole draw, so no render pipeline is ever built. Aborting for it would leave the capture
	// dispatch below with no compute pipeline state bound.
	if (!pipeline->getMainPipelineState(slot) && !pipeline->isXfbPipeline())
		return;


	id<MTLComputePipelineState> mtlPipeline = nil;
	if (stage == kMVKShaderStageVertex) {
		if (!mvkEncoder._isIndexedDraw) {
			mtlPipeline = pipeline->getTessVertexStageState(slot);
		} else if (vk._indexBuffer.mtlIndexType == MTLIndexTypeUInt16) {
			mtlPipeline = pipeline->getTessVertexStageIndex16State(slot);
		} else {
			mtlPipeline = pipeline->getTessVertexStageIndex32State(slot);
		}
	} else if (stage == kMVKShaderStageTessCtl) {
		mtlPipeline = pipeline->getTessControlStageState(slot);
	} else {
		assert(0);
	}
	// Abort if this stage's own state could not be created — a pipeline whose creation was refused
	// still reaches here if the app ignored the VkResult and bound it anyway. Testing the state
	// actually about to be bound covers that directly, rather than inferring it from the render
	// pipeline state (which an xfb pipeline is exempt from above, and so cannot stand in for it).
	if (!mtlPipeline)
		return;

	vk.uploadPushDescriptorArgBufIfNeeded(mvkEncoder, 0u);

	if (_vkPipeline != pipeline) {
		_vkPipeline = pipeline;
	}

	if (_pipeline != mtlPipeline) {
		_pipeline = mtlPipeline;
		[encoder setComputePipelineState:mtlPipeline];
	}

	if (_vkStage != stage) {
		if (_vkStage == kMVKShaderStageCompute) {
			// Switching between graphics and compute, need to invalidate implicit buffers too
			invalidateDescriptorSetImplicitBuffers(*this, !mvkEncoder.getMetalFeatures().nativeTextureSwizzle);
			invalidateImplicitBuffer(*this, MVKNonVolatileImplicitBuffer::SamplerRecords);
			_exists.descriptorSetData.reset();
		}
		_vkStage = stage;
	}

	bindVulkanGraphicsToMetalCompute(encoder, mvkEncoder, vk, vkShared, *this, pipeline, stage);
	if (stage == kMVKShaderStageVertex) {
		bindVertexBuffers(encoder, vk, _exists, _bindings, MVKVertexBufferBinder::Compute());
		// the same bound on the vertex-as-compute path (tessellation, the
		// emulated geometry feeder, the transform-feedback capture pass). Multiview is not
		// supported with tessellation or geometry, so the view count is 1 here by construction.
		bindVertexInputBounds(encoder, vk, pipeline, 1, slot, _exists, _bindings, _vertexBoundsKey, MVKResourceBinder::Compute());
	}
	mvkEncoder.getState().mtlShared()._useResource.bindAndResetCompute(encoder);
}

void MVKMetalComputeCommandEncoderState::invalidateNonRobustGraphicsResources(uint8_t dirtyMask) {
	if (dirtyMask & kMVKGSHoistDirtyDescSets)  { _exists.descriptorSetData.reset(); }
	if (dirtyMask & kMVKGSHoistDirtyPushConst) { invalidateImplicitBuffer(_bindings, MVKNonVolatileImplicitBuffer::PushConstant); }
	if (dirtyMask & kMVKGSHoistDirtyDynOff)    { invalidateImplicitBuffer(_bindings, MVKNonVolatileImplicitBuffer::DynamicOffset); }
	if (dirtyMask & kMVKGSHoistDirtyBufSize)   { invalidateImplicitBuffer(_bindings, MVKNonVolatileImplicitBuffer::BufferSize); }
	if (dirtyMask & kMVKGSHoistDirtySwizzle)   { invalidateImplicitBuffer(_bindings, MVKNonVolatileImplicitBuffer::Swizzle); }
	if (dirtyMask & kMVKGSHoistDirtySampRec)   { invalidateImplicitBuffer(_bindings, MVKNonVolatileImplicitBuffer::SamplerRecords); }
}

void MVKMetalComputeCommandEncoderState::reset() {
	memset((void*)this, 0, offsetof(MVKMetalComputeCommandEncoderState, MEMSET_RESET_LINE));
	_vkStage = kMVKShaderStageCount;
}

#pragma mark - MVKCommandEncoderState

static constexpr MVKRenderStateFlags SampleLocationFlags {
	MVKRenderStateFlag::SampleLocations,
	MVKRenderStateFlag::SampleLocationsEnable,
};

static constexpr MTLSamplePosition kSampPosCenter = {0.5, 0.5};
static MTLSamplePosition kSamplePositionsAllCenter[] = { kSampPosCenter, kSampPosCenter, kSampPosCenter, kSampPosCenter, kSampPosCenter, kSampPosCenter, kSampPosCenter, kSampPosCenter };
static_assert(sizeof(kSamplePositionsAllCenter) / sizeof(MTLSamplePosition) == kMVKMaxSampleCount, "kSamplePositionsAllCenter is not competely populated.");

static MVKArrayRef<const MTLSamplePosition> getSamplePositions(const MVKVulkanGraphicsCommandEncoderState& vk, bool locOverride, uint32_t sampleCount) {
	if (locOverride)
		return MVKArrayRef(kSamplePositionsAllCenter, sampleCount);
	return vk.getSamplePositions();
}

MVKArrayRef<const MTLSamplePosition> MVKCommandEncoderState::updateSamplePositions() {
	// Multisample Bresenham lines require sampling from the pixel center.
	bool locOverride = _mtlGraphics._sampleCount > 1 && _vkGraphics.isBresenhamLines();
	if (locOverride == _mtlGraphics._flags.has(MVKMetalRenderEncoderStateFlag::SamplePositionsOverridden) && _mtlGraphics._stateReady.hasAll(SampleLocationFlags))
		return MVKArrayRef(_mtlGraphics._samplePositions, _mtlGraphics._numSamplePositions);
	MVKArrayRef<const MTLSamplePosition> res = getSamplePositions(_vkGraphics, locOverride, _mtlGraphics._sampleCount);
	_mtlGraphics._stateReady.addAll(SampleLocationFlags);
	_mtlGraphics._flags.set(MVKMetalRenderEncoderStateFlag::SamplePositionsOverridden, locOverride);
	_mtlGraphics._numSamplePositions = res.size();
	if (res.size() > 0)
		mvkCopy(_mtlGraphics._samplePositions, res.data(), res.size());
	return res;
}

bool MVKCommandEncoderState::needsMetalRenderPassRestart() {
	// Multisample Bresenham lines require sampling from the pixel center.
	bool locOverride = _mtlGraphics._sampleCount > 1 && _vkGraphics.isBresenhamLines();
	if (locOverride == _mtlGraphics._flags.has(MVKMetalRenderEncoderStateFlag::SamplePositionsOverridden) && _mtlGraphics._stateReady.hasAll(SampleLocationFlags))
		return false;
	MVKArrayRef<const MTLSamplePosition> positions = getSamplePositions(_vkGraphics, locOverride, _mtlGraphics._sampleCount);
	size_t count = positions.size();
	bool res = count != _mtlGraphics._numSamplePositions || !mvkAreEqual(positions.data(), _mtlGraphics._samplePositions, count);
	if (!res)
		_mtlGraphics._stateReady.addAll(SampleLocationFlags);
	return res;
}

/** Used by applyToActiveMTLState to indicate that you want to apply to whichever state is active. */
static constexpr VkPipelineBindPoint VK_PIPELINE_BIND_POINT_ALL = VK_PIPELINE_BIND_POINT_MAX_ENUM;

static void invalidateImplicitBuffer(MVKCommandEncoderState& state, VkPipelineBindPoint bindPoint, MVKNonVolatileImplicitBuffer buffer) {
	state.applyToActiveMTLState(bindPoint, [buffer](auto& mtl){ invalidateImplicitBuffer(mtl, buffer); });
}

template <typename MTLState>
static inline void clearDescriptorSetData(MTLState& mtl, MVKStaticBitSet<kMVKMaxDescriptorSetCount> affected) {
	for (MVKStageResourceBits& exists : mtl.exists()) {
		exists.descriptorSetData.clearAllIn(affected);
	}
}

void MVKCommandEncoderState::invalidateDescriptorSetData(VkPipelineBindPoint bindPoint, MVKStaticBitSet<kMVKMaxDescriptorSetCount> affected) {
	applyToActiveMTLState(bindPoint, [affected](auto& mtl){ clearDescriptorSetData(mtl, affected); });
}

void MVKCommandEncoderState::clearDescriptorSetsForDescriptorBuffer(VkPipelineBindPoint bindPoint, uint8_t changedMask) {
	if (changedMask == 0u) { return; }
	MVKStaticBitSet<kMVKMaxDescriptorSetCount> affected;
	if (MVKVulkanCommonEncoderState* vkState = getVkEncoderState(bindPoint)) {
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			if (changedMask & (1u << s)) {
				vkState->_descriptorSets[s] = nullptr;
				affected.set(s);
			}
		}
		invalidateSamplerRecordSpecMemo(bindPoint);
	} else {
		for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
			if (changedMask & (1u << s)) { affected.set(s); }
		}
	}
	invalidateDescriptorSetData(bindPoint, affected);
}

void MVKCommandEncoderState::invalidateAllDescriptorSetsForDescriptorBuffer() {
	auto allSets = MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(0, kMVKMaxDescriptorSetCount);
	invalidateDescriptorSetData(VK_PIPELINE_BIND_POINT_GRAPHICS, allSets);
	invalidateDescriptorSetData(VK_PIPELINE_BIND_POINT_COMPUTE, allSets);
	if (_vkGraphics._samplerRecordGatherState) {
		_vkGraphics._samplerRecordGatherState->specMemo.allowFastHit = false;
	}
	if (_vkCompute._samplerRecordGatherState) {
		_vkCompute._samplerRecordGatherState->specMemo.allowFastHit = false;
	}
}

static __attribute__((noinline)) void recordDescriptorBufferIOSurfaceSlow(id<MTLCommandEncoder> encoder,
                                                                          MVKCommandEncoder& mvkEncoder,
                                                                          MVKResourceUsageStages useResourceStage,
                                                                          const MVKResourceBinder& RESTRICT binder) {
	MVKDevice* dev = mvkEncoder.getDevice();
	auto* devState = dev->descriptorBufferState();
	if (!devState || !dev->hasResidencySet() || mvkDescTestNoIOSurfaceUseResource() ||
	    devState->activeIOSurfaceCount.load(std::memory_order_acquire) == 0u) {
		return;
	}
	auto* encDB = mvkEncoder.getMutableDescriptorBufferState();
	const size_t stageIdx = static_cast<size_t>(useResourceStage);
	const uint64_t curGen = devState->ioSurfaceGen.load(std::memory_order_acquire);
	if (encDB && stageIdx < MVKCommandEncoder::MVKDescriptorBufferEncoderState::kUsageStageCount &&
	    encDB->lastDBIOSurfEnc == encoder && encDB->lastDBIOSurfGen[stageIdx] == curGen) {
		return;
	}
	MVKSmallVector<MVKDBIOSurfaceSnapshot, 8> snapshot;
	const uint64_t snapGen = dev->snapshotDescriptorBufferIOSurfaces(snapshot);
	if (encDB && stageIdx < MVKCommandEncoder::MVKDescriptorBufferEncoderState::kUsageStageCount) {
		if (encDB->lastDBIOSurfEnc != encoder) {
			encDB->clearIOSurfaceDedup();
			encDB->lastDBIOSurfEnc = encoder;
		}
		encDB->lastDBIOSurfGen[stageIdx] = snapGen;
	}
	if (!snapshot.empty()) {
		MVKMetalSharedCommandEncoderState& shared = mvkEncoder.getState().mtlShared();
		const bool supportsMeshStages = mvkEncoder.getPhysicalDevice()->supportsMeshShaders();
		for (const auto& item : snapshot) {
			shared._useResource.addImmediate(item.tex, encoder, binder.useResource, useResourceStage, item.writable, supportsMeshStages);
			mvkEncoder.transferRetainedIOSurfaceTexture(item.tex);
		}
	}
}

void MVKCommandEncoderState::setGraphicsEmulatedReversedDepthViewportMask(uint32_t mask) {
	bool changed = false;
	for (auto& stageData : _vkGraphics._implicitBufferData) {
		if (stageData.emulatedReversedDepthViewportMask != mask) {
			stageData.emulatedReversedDepthViewportMask = mask;
			changed = true;
		}
	}
	if (changed) {
		invalidateImplicitBuffer(*this, VK_PIPELINE_BIND_POINT_GRAPHICS, MVKNonVolatileImplicitBuffer::EmulatedReversedDepthViewport);
	}
}

static void invalidateImplicitBuffersOnLayoutGrowth(MVKCommandEncoderState& state,
                                                    VkPipelineBindPoint bindPoint,
                                                    MVKPipelineLayout* oldLayout,
                                                    MVKPipelineLayout* newLayout,
                                                    uint32_t startStage,
                                                    uint32_t endStage) {
	if (mvkEncStateTestSkipLayoutGrowthInvalidate() || !oldLayout || oldLayout == newLayout) {
		return;
	}
	const MVKShaderResourceBinding& oldCounts = oldLayout->getResourceCounts();
	const MVKShaderResourceBinding& newCounts = newLayout->getResourceCounts();
	bool invBufSize = false;
	bool invDynOffset = false;
	bool invSwizzle = false;
	const bool checkSwizzle = !newLayout->getMetalFeatures().nativeTextureSwizzle;
	for (uint32_t s = startStage; s <= endStage; s++) {
		const MVKShaderStageResourceBinding& oldC = oldCounts.stages[s];
		const MVKShaderStageResourceBinding& newC = newCounts.stages[s];
		if (oldC.bufferIndex < newC.bufferIndex) { invBufSize = true; }
		if (oldC.dynamicOffsetBufferIndex < newC.dynamicOffsetBufferIndex) { invDynOffset = true; }
		if (checkSwizzle && oldC.textureIndex < newC.textureIndex) { invSwizzle = true; }
	}
	if (invBufSize) {
		invalidateImplicitBuffer(state, bindPoint, MVKNonVolatileImplicitBuffer::BufferSize);
	}
	if (invDynOffset) {
		invalidateImplicitBuffer(state, bindPoint, MVKNonVolatileImplicitBuffer::DynamicOffset);
	}
	if (invSwizzle) {
		invalidateImplicitBuffer(state, bindPoint, MVKNonVolatileImplicitBuffer::Swizzle);
	}
}

void MVKCommandEncoderState::bindGraphicsPipeline(MVKGraphicsPipeline* pipeline) {
	_mtlGraphics.changePipeline(_vkGraphics._pipeline, pipeline);
	_vkGraphics._pipeline = pipeline;
	MVKPipelineLayout* layout = pipeline->getLayout();
	if (_vkGraphics._layout != layout) {
		if (!_vkGraphics._layout || _vkGraphics._layout->getPushConstantsLength() < layout->getPushConstantsLength()) {
			mvkEnsureSize(_vkShared._pushConstants, layout->getPushConstantsLength());
			invalidateImplicitBuffer(*this, VK_PIPELINE_BIND_POINT_GRAPHICS, MVKNonVolatileImplicitBuffer::PushConstant);
		}
		invalidateImplicitBuffersOnLayoutGrowth(*this, VK_PIPELINE_BIND_POINT_GRAPHICS, _vkGraphics._layout, layout, 0, kMVKShaderStageFragment);
		_vkGraphics.setLayout(layout);
		if (layout && layout->hasPushDescriptor()) [[unlikely]] {
			invalidateSamplerRecordSpecMemo(VK_PIPELINE_BIND_POINT_GRAPHICS);
		}
		if (layout && layout->pushUsesArgumentBuffer()) [[unlikely]] {
			size_t pushSet = layout->pushDescriptor();
			invalidateDescriptorSetData(VK_PIPELINE_BIND_POINT_GRAPHICS, MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(pushSet, pushSet + 1));
		}
	}
}

void MVKCommandEncoderState::bindComputePipeline(MVKComputePipeline* pipeline) {
	_vkCompute._pipeline = pipeline;
	MVKPipelineLayout* layout = pipeline->getLayout();
	if (_vkCompute._layout != layout) {
		if (!_vkCompute._layout || _vkCompute._layout->getPushConstantsLength() < layout->getPushConstantsLength()) {
			mvkEnsureSize(_vkShared._pushConstants, layout->getPushConstantsLength());
			invalidateImplicitBuffer(*this, VK_PIPELINE_BIND_POINT_COMPUTE, MVKNonVolatileImplicitBuffer::PushConstant);
		}
		invalidateImplicitBuffersOnLayoutGrowth(*this, VK_PIPELINE_BIND_POINT_COMPUTE, _vkCompute._layout, layout, kMVKShaderStageCompute, kMVKShaderStageCompute);
		_vkCompute.setLayout(layout);
		if (layout && layout->hasPushDescriptor()) [[unlikely]] {
			invalidateSamplerRecordSpecMemo(VK_PIPELINE_BIND_POINT_COMPUTE);
		}
		if (layout && layout->pushUsesArgumentBuffer()) [[unlikely]] {
			size_t pushSet = layout->pushDescriptor();
			invalidateDescriptorSetData(VK_PIPELINE_BIND_POINT_COMPUTE, MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(pushSet, pushSet + 1));
		}
	}
}

void MVKCommandEncoderState::bindRayTracingPipeline(MVKRayTracingPipeline* pipeline) {
	_vkRayTracing._pipeline = pipeline;
	MVKPipelineLayout* layout = pipeline->getLayout();
	if (_vkRayTracing._layout != layout) {
		// Trace dispatches re-gather all state into the scheduler params on every
		// encode, so no Metal-side invalidation is needed here.
		mvkEnsureSize(_vkShared._pushConstants, layout->getPushConstantsLength());
		_vkRayTracing.setLayout(layout);
	}
}

void MVKCommandEncoderState::pushConstants(uint32_t offset, uint32_t size, const void* data) {
	mvkEnsureSize(_vkShared._pushConstants, offset + size);
	memcpy(_vkShared._pushConstants.data() + offset, data, size);
	invalidateImplicitBuffer(*this, VK_PIPELINE_BIND_POINT_ALL, MVKNonVolatileImplicitBuffer::PushConstant);
}

void MVKCommandEncoderState::bindDescriptorSets(
  VkPipelineBindPoint bindPoint,
  MVKPipelineLayout* layout,
  uint32_t firstSet,
  uint32_t setCount,
  MVKDescriptorSet*const* sets,
  uint32_t dynamicOffsetCount,
  const uint32_t* dynamicOffsets) {
	auto affected = MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(firstSet, firstSet + setCount);
	const bool invalidateDynamicOffset = dynamicOffsetCount > 0;
	if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
		const auto scan = scanDescriptorSetLayouts(layout, firstSet, setCount, true);
		const bool invalidateBufferSize = scan.hasOffModeSet;
		const bool invalidateSwizzle = scan.hasOffModeSet && !(layout && layout->getMetalFeatures().nativeTextureSwizzle);
		const bool hasGSDirectBindSet = scan.hasGSDirectBindSet;
		applyToActiveMTLState(bindPoint, [affected, invalidateBufferSize, invalidateDynamicOffset, invalidateSwizzle, hasGSDirectBindSet](auto& mtl){
			invalidateDescriptorSetImplicitBuffers(mtl, invalidateBufferSize, invalidateDynamicOffset, invalidateSwizzle);
			if constexpr (std::is_same_v<std::decay_t<decltype(mtl)>, MVKMetalGraphicsCommandEncoderState>) {
				if (__builtin_expect(hasGSDirectBindSet && !invalidateBufferSize, 0)) {
					invalidateImplicitBuffer(mtl._bindings.mesh(), MVKNonVolatileImplicitBuffer::BufferSize);
				}
			}
			clearDescriptorSetData(mtl, affected);
		});
		_vkGraphics.bindDescriptorSets(layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
	} else {
		const bool hasOffModeSet = descriptorSetsHaveOffModeSet(layout, firstSet, setCount);
		const bool invalidateBufferSize = hasOffModeSet;
		const bool invalidateSwizzle = hasOffModeSet && !(layout && layout->getMetalFeatures().nativeTextureSwizzle);
		applyToActiveMTLState(bindPoint, [affected, invalidateBufferSize, invalidateDynamicOffset, invalidateSwizzle](auto& mtl){
			invalidateDescriptorSetImplicitBuffers(mtl, invalidateBufferSize, invalidateDynamicOffset, invalidateSwizzle);
			clearDescriptorSetData(mtl, affected);
		});
		if (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
			_vkCompute.bindDescriptorSets(layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
		} else if (bindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
			_vkRayTracing.bindDescriptorSets(layout, firstSet, setCount, sets, dynamicOffsetCount, dynamicOffsets);
		}
	}
}

MVKVulkanCommonEncoderState* MVKCommandEncoderState::getVkEncoderState(VkPipelineBindPoint bindPoint) {
	switch (bindPoint) {
		case VK_PIPELINE_BIND_POINT_GRAPHICS:        return &_vkGraphics;
		case VK_PIPELINE_BIND_POINT_COMPUTE:         return &_vkCompute;
		case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: return &_vkRayTracing;
		default: return nullptr;
	}
}

void MVKCommandEncoderState::invalidateSamplerRecordSpecMemo(VkPipelineBindPoint bindPoint) {
	if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
		if (_vkGraphics._samplerRecordGatherState) { _vkGraphics._samplerRecordGatherState->specMemo.allowFastHit = false; }
	} else if (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
		if (_vkCompute._samplerRecordGatherState) { _vkCompute._samplerRecordGatherState->specMemo.allowFastHit = false; }
	} else if (bindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
		if (_vkRayTracing._samplerRecordGatherState) { _vkRayTracing._samplerRecordGatherState->specMemo.allowFastHit = false; }
	}
}

// Ray-tracing pushes and overflowing non-RT pushes (`pushUsesArgumentBuffer()`) maintain a
// staged argument buffer (see `_pushDescArgBufData`); returns the twin layout to encode it with,
// or null when the push set is discrete. Fitting non-RT pushes never touch `argBufTwin()`.
static MVKDescriptorSetLayout* pushArgBufLayout(VkPipelineBindPoint bindPoint, MVKDescriptorSetLayout* dsl,
                                                MVKVulkanCommonEncoderState* state) {
	if (bindPoint != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR && !dsl->pushUsesArgumentBuffer()) { return nullptr; }
	MVKDescriptorSetLayout* twin = dsl->argBufTwin();
	if (twin) { state->ensurePushDescriptorArgBufSize(twin->gpuSize()); }
	return twin;
}

// republish the pushed set's per-stage implicit metadata.
//
// ⚠ AN INHERITED GAP, MEASURED, not a new requirement of this item. `_implicitBufferData` was
// written ONLY by vkCmdBindDescriptorSets, and a push descriptor set never goes through that call —
// so the `BufferSize` implicit buffer held whatever the last ordinary bind left in it. A push
// descriptor set layout is forced argument-buffers-OFF even on a Metal 3 device
// (pickArgumentBufferMode: "Push descriptors are always binding-based"), so that buffer is exactly
// where a pushed buffer's OpArrayLength length and its robustBufferAccess bound both come from.
//
// ⚠ : there used to be a THIRD reader here — a pushed texel buffer's residual texel offset —
// and the regression push arm that MEASURED it (before that fix every read came back from the
// texel BELOW the view and textureSize was one too large, on a build whose bound-set arms were
// green). The residual and that arm are both gone. The two readers named above are live and are
// covered by robust-buffer-access validation.
//
// Re-running the ordinary fill for this one set is the whole fix: it is the same code, over the same
// CPU descriptor storage, with dynamicOffsetCount 0 — a push descriptor set layout may not declare a
// dynamic buffer (VUID-VkDescriptorSetLayoutCreateInfo-flags-00280), so there are none to consume.
void MVKCommandEncoderState::refreshPushDescriptorImplicitData(VkPipelineBindPoint bindPoint, MVKPipelineLayout* layout, uint32_t set) {
	MVKVulkanCommonEncoderState* state = getVkEncoderState(bindPoint);
	if (!state) { return; }
	MVKDescriptorSet* sets[1] = { &state->_pushDescriptor };
	if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
		_vkGraphics.bindDescriptorSets(layout, set, 1, sets, 0, nullptr);
	} else if (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
		_vkCompute.bindDescriptorSets(layout, set, 1, sets, 0, nullptr);
	} else if (bindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
		_vkRayTracing.bindDescriptorSets(layout, set, 1, sets, 0, nullptr);
	}
	// The implicit buffers this just refilled have to be re-bound, exactly as an ordinary bind does.
	const bool invalidateSwizzle = !(layout && layout->getMetalFeatures().nativeTextureSwizzle);
	applyToActiveMTLState(bindPoint, [invalidateSwizzle](auto& mtl){ invalidateDescriptorSetImplicitBuffers(mtl, invalidateSwizzle); });
}

void MVKCommandEncoderState::pushDescriptorSet(VkPipelineBindPoint bindPoint, MVKPipelineLayout* layout, uint32_t set, uint32_t writeCount, const VkWriteDescriptorSet* writes) {
	assert(layout->pushDescriptor() == set);
	if (MVKVulkanCommonEncoderState* state = getVkEncoderState(bindPoint)) [[likely]] {
		MVKDescriptorSetLayout* dsl = layout->getDescriptorSetLayout(set);
		state->preparePushDescriptorLayout(dsl);
		const bool sawSwapchainView = mvkPushDescriptorSet(state->_pushDescriptor.cpuBuffer, dsl, writeCount, writes);
		if (dsl->hasSamplerRecordBindings()) {
			mvkPushDescriptorSetSamplerRecords(&state->_pushDescriptor, dsl, writeCount, writes,
			                                   &MVKVulkanCommonEncoderState::allocatePushSamplerRecords, state);
		}
		MVKDescriptorSetLayout* twin = pushArgBufLayout(bindPoint, dsl, state);
		if (twin) {
			mvkPushDescriptorSetArgBuf(state->_pushDescArgBufData.data(), twin, writeCount, writes);
		}
		const bool trackIOSurf = (twin != nullptr) && dsl->getDevice()->hasResidencySet();
		if (dsl->hasIOSurfaceCandidateBindings()) {
			const auto* curSR = state->_pushDescriptor.getColdRecords();
			if (trackIOSurf ||
			    __builtin_expect(sawSwapchainView, 0) ||
			    (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_relaxed) != 0)) {
				mvkPushDescriptorSetIOSurfaceEntries(&state->_pushDescriptor, dsl, writeCount, writes,
				                                     &MVKVulkanCommonEncoderState::allocatePushSamplerRecords, state,
				                                     trackIOSurf);
			}
		}
		if (dsl->pushUsesArgumentBuffer()) {
			state->_descriptorSets[set] = &state->_pushDescriptor;
			state->_pushDescriptor.gpuBufferObject = nil;
			state->_pushDescriptor.gpuBufferOffset = 0;
			state->_pushDescriptor.gpuBufferSize = MVKVulkanCommonEncoderState::kMVKPushArgBufPendingUpload;
			invalidateSamplerRecordSpecMemo(bindPoint);
			invalidateDescriptorSetData(bindPoint, MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(set, set + 1));
			if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && dsl->getEnabledFeatures().geometryShader) {
				applyToActiveMTLState(bindPoint, [](auto& mtl) {
					if constexpr (std::is_same_v<std::decay_t<decltype(mtl)>, MVKMetalGraphicsCommandEncoderState>) {
						invalidateImplicitBuffer(mtl._bindings.mesh(), MVKNonVolatileImplicitBuffer::BufferSize);
					}
				});
			}
		} else {
			refreshPushDescriptorImplicitData(bindPoint, layout, set);
		}
		if (MVKDescriptorSetSamplerRecords* sr = state->_pushDescriptor.getColdRecords()) {
			if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
				sr->recordRevision.store(dsl->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
			}
		}
	}
}

void MVKCommandEncoderState::pushDescriptorSet(MVKDescriptorUpdateTemplate* updateTemplate, MVKPipelineLayout* layout, uint32_t set, const void* data) {
	assert(layout->pushDescriptor() == set);
	VkPipelineBindPoint bindPoint = updateTemplate->getBindPoint();
	if (MVKVulkanCommonEncoderState* state = getVkEncoderState(bindPoint)) [[likely]] {
		MVKDescriptorSetLayout* dsl = layout->getDescriptorSetLayout(set);
		state->preparePushDescriptorLayout(dsl);
		const bool sawSwapchainView = mvkPushDescriptorSetTemplate(state->_pushDescriptor.cpuBuffer, dsl, updateTemplate, data);
		if (dsl->hasSamplerRecordBindings()) {
			mvkPushDescriptorSetTemplateSamplerRecords(&state->_pushDescriptor, dsl, updateTemplate, data,
			                                           &MVKVulkanCommonEncoderState::allocatePushSamplerRecords, state);
		}
		MVKDescriptorSetLayout* twin = pushArgBufLayout(bindPoint, dsl, state);
		if (twin) {
			mvkPushDescriptorSetArgBufTemplate(state->_pushDescArgBufData.data(), twin, updateTemplate, data);
		}
		const bool trackIOSurf = (twin != nullptr) && dsl->getDevice()->hasResidencySet();
		if (dsl->hasIOSurfaceCandidateBindings()) {
			const auto* curSR = state->_pushDescriptor.getColdRecords();
			if (trackIOSurf ||
			    __builtin_expect(sawSwapchainView, 0) ||
			    (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_relaxed) != 0)) {
				mvkPushDescriptorSetTemplateIOSurfaceEntries(&state->_pushDescriptor, dsl, updateTemplate, data,
				                                             &MVKVulkanCommonEncoderState::allocatePushSamplerRecords, state,
				                                             trackIOSurf);
			}
		}
		if (dsl->pushUsesArgumentBuffer()) {
			state->_descriptorSets[set] = &state->_pushDescriptor;
			state->_pushDescriptor.gpuBufferObject = nil;
			state->_pushDescriptor.gpuBufferOffset = 0;
			state->_pushDescriptor.gpuBufferSize = MVKVulkanCommonEncoderState::kMVKPushArgBufPendingUpload;
			invalidateSamplerRecordSpecMemo(bindPoint);
			invalidateDescriptorSetData(bindPoint, MVKStaticBitSet<kMVKMaxDescriptorSetCount>::range(set, set + 1));
			if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && dsl->getEnabledFeatures().geometryShader) {
				applyToActiveMTLState(bindPoint, [](auto& mtl) {
					if constexpr (std::is_same_v<std::decay_t<decltype(mtl)>, MVKMetalGraphicsCommandEncoderState>) {
						invalidateImplicitBuffer(mtl._bindings.mesh(), MVKNonVolatileImplicitBuffer::BufferSize);
					}
				});
			}
		} else {
			refreshPushDescriptorImplicitData(bindPoint, layout, set);
		}
		if (MVKDescriptorSetSamplerRecords* sr = state->_pushDescriptor.getColdRecords()) {
			if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
				sr->recordRevision.store(dsl->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
			}
		}
	}
}

void MVKCommandEncoderState::bindVertexBuffers(uint32_t firstBinding, MVKArrayRef<const MVKVertexMTLBufferBinding> buffers) {
	_vkGraphics.bindVertexBuffers(firstBinding, buffers);
}

void MVKCommandEncoderState::bindIndexBuffer(const MVKIndexMTLBufferBinding& buffer) {
	_vkGraphics._indexBuffer = buffer;
#if MVK_USE_METAL_PRIVATE_API
	// Let state tracker know to update primitive restart config if the index type has changed.
	_mtlGraphics.markDirty(MVKRenderStateFlag::PrimitiveRestartEnable);
#endif
}

void MVKCommandEncoderState::offsetZeroDivisorVertexBuffersForCompute(id<MTLComputeCommandEncoder> enc,
																	  const MVKVulkanGraphicsCommandEncoderState& vkGraphics,
																	  MVKMetalComputeCommandEncoderState& mtlCompute,
																	  MVKGraphicsPipeline* pipeline,
																	  uint32_t firstInstance) {
	bool dynStride = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride);
	for (const auto& binding : pipeline->getZeroDivisorVertexBindings()) {
		if (binding.srcBinding >= kMVKMaxBufferCount) { continue; }
		uint32_t mtlBuffIdx = pipeline->getMetalBufferIndexForVertexAttributeBinding(binding.binding);
		const auto& buffer = vkGraphics._vertexBuffers[binding.srcBinding];
		if (!buffer.mtlBuffer) { continue; }
		const NSUInteger bufLen = buffer.mtlBuffer.length;
		const uint32_t effStride = dynStride ? buffer.stride : binding.stride;
		const uint64_t baseOffset = static_cast<uint64_t>(buffer.offset) + static_cast<uint64_t>(binding.translationOffset);
		const uint64_t instOffset = static_cast<uint64_t>(firstInstance) * static_cast<uint64_t>(effStride);
		if (baseOffset >= bufLen || instOffset >= bufLen || baseOffset >= bufLen - instOffset) {
			if (baseOffset < bufLen &&
				mtlCompute._bindings.buffers[mtlBuffIdx] == MVKStageResourceBindings::InvalidBuffer()) {
				if (dynStride) {
					[enc setBufferOffset: baseOffset attributeStride: buffer.stride atIndex: mtlBuffIdx];
				} else {
					[enc setBufferOffset: baseOffset atIndex: mtlBuffIdx];
				}
			}
			continue;
		}
		VkDeviceSize offset = baseOffset + instOffset;
		if (dynStride) {
			[enc setBufferOffset: offset attributeStride: buffer.stride atIndex: mtlBuffIdx];
		} else {
			[enc setBufferOffset: offset atIndex: mtlBuffIdx];
		}
		mtlCompute._bindings.buffers[mtlBuffIdx] = MVKStageResourceBindings::InvalidBuffer();
	}
}

void MVKCommandEncoderState::offsetZeroDivisorVertexBuffers(MVKCommandEncoder& mvkEncoder, MVKGraphicsStage stage, MVKGraphicsPipeline* pipeline, uint32_t firstInstance) {
	if (stage == kMVKGraphicsStageVertex) {
		if (pipeline->getZeroDivisorVertexBindings().size() == 0) { return; }
		id<MTLComputeCommandEncoder> enc = mvkEncoder.getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		offsetZeroDivisorVertexBuffersForCompute(enc, _vkGraphics, _mtlCompute, pipeline, firstInstance);
		return;
	}
	// These pokes go straight to the encoder, past the mirror's skip-if-equal compare, so each
	// one must invalidate the mirror record for its index (the bindBytes pattern): a later
	// mirror-tracked bind of the same buffer+offset would otherwise compare equal against the
	// UN-poked record, skip the re-issue, and leave the encoder on the poked offset. Invalidate
	// rather than store the poked offset — under dynamic vertex stride the mirror's offset field
	// is a stride-encoded lookup, not a raw offset, and this path has no reason to know that.
	// The stride-variant selector is likewise required whenever the buffer was bound with one
	// (Metal pairs the plain and attributeStride: setters into separate contracts).
	bool dynStride = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride);
	for (const auto& binding : pipeline->getZeroDivisorVertexBindings()) {
		if (binding.srcBinding >= kMVKMaxBufferCount) { continue; }
		uint32_t mtlBuffIdx = pipeline->getMetalBufferIndexForVertexAttributeBinding(binding.binding);
		auto& buffer = _vkGraphics._vertexBuffers[binding.srcBinding];
		if (!buffer.mtlBuffer) { continue; }
		const NSUInteger bufLen = buffer.mtlBuffer.length;
		const uint32_t effStride = dynStride ? buffer.stride : binding.stride;
		const uint64_t baseOffset = static_cast<uint64_t>(buffer.offset) + static_cast<uint64_t>(binding.translationOffset);
		const uint64_t instOffset = static_cast<uint64_t>(firstInstance) * static_cast<uint64_t>(effStride);
		if (baseOffset >= bufLen || instOffset >= bufLen || baseOffset >= bufLen - instOffset) {
			// Hoisted encodeLoop skips per-iteration finalizeDrawState -> bindVertexBuffers. If an
			// earlier iteration poked this slot (InvalidBuffer()), restore baseOffset on OOB
			// instead of leaving Metal holding the prior draw's poked offset.
			if (baseOffset < bufLen &&
				stage == kMVKGraphicsStageRasterization &&
				_mtlGraphics._bindings.vertex().buffers[mtlBuffIdx] == MVKStageResourceBindings::InvalidBuffer()) {
				if (dynStride) {
					[mvkEncoder._mtlRenderEncoder setVertexBufferOffset: baseOffset attributeStride: buffer.stride atIndex: mtlBuffIdx];
				} else {
					[mvkEncoder._mtlRenderEncoder setVertexBufferOffset: baseOffset atIndex: mtlBuffIdx];
				}
			}
			continue;
		}
		VkDeviceSize offset = baseOffset + instOffset;
		if (stage == kMVKGraphicsStageRasterization) {
			if (dynStride) {
				[mvkEncoder._mtlRenderEncoder setVertexBufferOffset: offset attributeStride: buffer.stride atIndex: mtlBuffIdx];
			} else {
				[mvkEncoder._mtlRenderEncoder setVertexBufferOffset: offset atIndex: mtlBuffIdx];
			}
			_mtlGraphics._bindings.vertex().buffers[mtlBuffIdx] = MVKStageResourceBindings::InvalidBuffer();
		} else {
			assert(false); // If we hit this, something went wrong.
		}
	}
}

void MVKCommandEncoderState::beginGraphicsEncoding(VkSampleCountFlags sampleCount) {
	_mtlGraphics.reset(sampleCount);
	if (_vkGraphics._samplerRecordGatherState) {
		_vkGraphics._samplerRecordGatherState->specMemo.reset();
	}
	_mtlShared.reset();
	_mtlActiveEncoder = CommandEncoderClass::Graphics;
}

void MVKCommandEncoderState::beginComputeEncoding() {
	_mtlCompute.reset();
	if (_vkCompute._samplerRecordGatherState) {
		_vkCompute._samplerRecordGatherState->specMemo.reset();
	}
	_mtlShared.reset();
	_mtlActiveEncoder = CommandEncoderClass::Compute;
}

void MVKCommandEncoderState::invalidatePushArgBufUploadsAfterSplit() {
	auto resetOne = [](MVKVulkanCommonEncoderState& st) {
		st._pushDescriptor.gpuBufferObject = nil;
		st._pushDescriptor.gpuBufferOffset = 0;
		st._pushDescriptor.gpuBufferSize = (st._layout && st._layout->pushUsesArgumentBuffer())
			? MVKVulkanCommonEncoderState::kMVKPushArgBufPendingUpload : 0u;
	};
	resetOne(_vkGraphics);
	resetOne(_vkCompute);
}

void MVKCommandEncoderState::clearSamplerRecordAllocCaches(bool resetRevisionKeys) {
	auto clearOne = [resetRevisionKeys](std::unique_ptr<MVKSamplerRecordGatherState>& gs) {
		if (!gs) { return; }
		gs->cachedAlloc = nullptr;
		if (resetRevisionKeys) {
			gs->layoutSamplerID = 0;
			gs->setCount = 0;
			gs->wordCount = 0;
			gs->dirtyWordHighWater = 0;
			gs->recordWords.clear();
			gs->specMemo.reset();
		}
	};
	auto clearPushAlloc = [](MVKVulkanCommonEncoderState& vk) {
		vk._pushDescriptor.gpuBufferObject = nil;
		vk._pushDescriptor.gpuBufferOffset = 0;
		vk._pushDescriptor.gpuBufferSize = (vk._layout && vk._layout->pushUsesArgumentBuffer())
			? MVKVulkanCommonEncoderState::kMVKPushArgBufPendingUpload : 0u;
	};
	clearOne(_vkGraphics._samplerRecordGatherState);
	clearOne(_vkCompute._samplerRecordGatherState);
	clearOne(_vkRayTracing._samplerRecordGatherState);
	clearPushAlloc(_vkGraphics);
	clearPushAlloc(_vkCompute);
	clearPushAlloc(_vkRayTracing);
}

const MVKMTLBufferAllocation* MVKCommandEncoderState::gatherRTSamplerRecords(
		MVKCommandEncoder& mvkEncoder,
		MVKRayTracingPipeline* pipeline,
		uint32_t wordCount) {
	gatherSamplerRecords(_vkRayTracing._samplerRecordGatherState, mvkEncoder, pipeline, _vkRayTracing._descriptorSets, wordCount);
	MVKSamplerRecordGatherState* gs = _vkRayTracing._samplerRecordGatherState.get();
	if (!gs) { return nullptr; }
	if (!gs->cachedAlloc) {
		const MVKMTLBufferAllocation* alloc = mvkEncoder.getTempMTLBuffer(wordCount * sizeof(uint32_t));
		if (!alloc) { return nullptr; }
		memcpy(alloc->getContents(), gs->recordWords.data(), wordCount * sizeof(uint32_t));
		gs->cachedAlloc = alloc;
		mvkEncoder.getSamplerRecordStats().uploads++;
	}
	return gs->cachedAlloc;
}

template <typename Fn>
void MVKCommandEncoderState::applyToActiveMTLState(VkPipelineBindPoint bindPoint, Fn&& fn) {
	switch (_mtlActiveEncoder) {
		case CommandEncoderClass::Graphics:
			if (bindPoint != VK_PIPELINE_BIND_POINT_COMPUTE)
				std::forward<Fn>(fn)(_mtlGraphics);
			break;
		case CommandEncoderClass::Compute:
			if (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE && _mtlCompute._vkStage != kMVKShaderStageCompute)
				break;
			if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && !isGraphicsStage(_mtlCompute._vkStage))
				break;
			std::forward<Fn>(fn)(_mtlCompute);
			break;
		default:
			break;
	}
}

#pragma mark -
#pragma mark MVKOcclusionQueryCommandEncoderState

/// Used to indicate that the current metal visibility result mode needs to be set regardless of what mode is wanted
/// (when visibility queries are currently active but on the wrong index).
static constexpr uint8_t VisibilityResultModeNeedsUpdate = 0xff;

static bool isMetalVisibilityActive(uint8_t mode) {
	// return false for both Disabled and NeedsUpdate
	static_assert(static_cast<int8_t>(MTLVisibilityResultModeDisabled) <= 0);
	static_assert(static_cast<int8_t>(VisibilityResultModeNeedsUpdate) <= 0);
	static_assert(static_cast<int8_t>(MTLVisibilityResultModeBoolean)  > 0);
	static_assert(static_cast<int8_t>(MTLVisibilityResultModeCounting) > 0);
	return static_cast<int8_t>(mode) > 0;
}

struct alignas(8) QueryResultOffsets {
	uint32_t dst;
	uint32_t src;
};

// Metal resets the query counter at a render pass boundary, so copy results to the query pool's accumulation buffer.
// Don't copy occlusion info until after rasterization, as Metal renderpasses can be ended prematurely during tessellation.
void MVKOcclusionQueryCommandEncoderState::endMetalRenderPass(MVKCommandEncoder* cmdEncoder) {
	nextMetalQuery(cmdEncoder);
	_metalVisibilityResultMode = MTLVisibilityResultModeDisabled;
	_lastFenceUpdate = nullptr;
	if (!_shouldAccumulate || _mtlRenderPassQueries.empty()) { return; }

	_shouldAccumulate = false;
	cmdEncoder->_pEncodingContext->firstVisibilityResultOffsetInRenderPass = cmdEncoder->_pEncodingContext->visibilityResultBuffer.offset();
	const MVKVisibilityBuffer& vizBuff = cmdEncoder->_pEncodingContext->visibilityResultBuffer;
	if (!vizBuff.buffer()) {
		assert(0 && "Has visibility results but no buffer to write them to");
		_mtlRenderPassQueries.clear();
		return;
	}

	id<MTLComputePipelineState> mtlAccumState = cmdEncoder->getCommandEncodingPool()->getAccumulateOcclusionQueryResultsMTLComputePipelineState();
	id<MTLComputeCommandEncoder> mtlAccumEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseAccumOcclusionQuery);
	for (uint32_t i = 0; i < _numCopyFences; i++) {
		[mtlAccumEncoder waitForFence:_copyFences[i].write];
		[mtlAccumEncoder updateFence:_copyFences[i].read];
	}
	_numCopyFences = 0;
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlAccumEncoder, mtlAccumState);
	state.bindBuffer(mtlAccumEncoder, vizBuff.buffer(), 0, 2);
	static constexpr size_t max_size = 4096 / sizeof(QueryResultOffsets);
	QueryResultOffsets offsets[std::min(max_size, _mtlRenderPassQueries.size())];
	uint32_t idx = 0;
	uint32_t executionWidth = static_cast<uint32_t>([mtlAccumState threadExecutionWidth]);
	const auto& mtlFeats = cmdEncoder->getMetalFeatures();
	for (auto cur = _mtlRenderPassQueries.begin(), end = _mtlRenderPassQueries.end(); cur < end; cur++) {
		offsets[idx].dst = cur->query;
		offsets[idx].src = cur->visibilityBufferOffset / kMVKQuerySlotSizeInBytes;
		idx++;
		auto next = cur + 1;
		if (next == end || idx >= max_size || next->queryPool != cur->queryPool) {
			// Send what we've collected
			uint32_t count = idx;
			idx = 0;
			state.bindBuffer(mtlAccumEncoder, cur->queryPool->getVisibilityResultMTLBuffer(), 0, 1);
			MTLSize tgsize = MTLSizeMake(executionWidth, 1, 1);
			if (mtlFeats.nonUniformThreadgroups) {
				state.bindBytes(mtlAccumEncoder, offsets, count * sizeof(QueryResultOffsets), 0);
				[mtlAccumEncoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:tgsize];
			} else {
				uint32_t rest = 0;
				if (count >= executionWidth) {
					uint32_t first = count / executionWidth;
					rest = first * executionWidth;
					count -= rest;
					state.bindBytes(mtlAccumEncoder, offsets, rest * sizeof(QueryResultOffsets), 0);
					[mtlAccumEncoder dispatchThreadgroups:MTLSizeMake(first, 1, 1) threadsPerThreadgroup:tgsize];
				}
				if (count) {
					state.bindBytes(mtlAccumEncoder, offsets + rest, count * sizeof(QueryResultOffsets), 0);
					[mtlAccumEncoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
				}
			}
		}
	}
	_mtlRenderPassQueries.clear();
}

// The Metal visibility buffer has a finite size, and on some Metal platforms (looking at you M1),
// query offsets cannnot be reused with the same MTLCommandBuffer. If enough occlusion queries are
// begun within a single MTLCommandBuffer, it may exhaust the visibility buffer. If that occurs,
// report an error and disable further visibility tracking for the remainder of the MTLCommandBuffer.
// In most cases, a MTLCommandBuffer corresponds to a Vulkan command submit (VkSubmitInfo),
// and so the error text is framed in terms of the Vulkan submit.
void MVKOcclusionQueryCommandEncoderState::beginOcclusionQuery(MVKCommandEncoder* cmdEncoder, MVKOcclusionQueryPool* pQueryPool, uint32_t query, VkQueryControlFlags flags) {
	assert(!_currentPool && "Shouldn't have active query when beginning a new one!");
	bool shouldCount = mvkAreAllFlagsEnabled(flags, VK_QUERY_CONTROL_PRECISE_BIT);
	_currentVisibilityResultMode = shouldCount ? MTLVisibilityResultModeCounting : MTLVisibilityResultModeBoolean;
	_currentPool = pQueryPool;
	_currentQueryIndex = query;
}

void MVKOcclusionQueryCommandEncoderState::endOcclusionQuery(MVKCommandEncoder* cmdEncoder, MVKOcclusionQueryPool* pQueryPool, uint32_t query) {
	assert(_currentPool == pQueryPool && _currentQueryIndex == query && "Ended query that wasn't active!");
	_shouldAccumulate = true;
	if (cmdEncoder->_mtlRenderEncoder) {
		nextMetalQuery(cmdEncoder);
		_metalVisibilityResultMode = VisibilityResultModeNeedsUpdate;
	} else {
		// Called outside of a render pass
		// Run accumulation immediately
		endMetalRenderPass(cmdEncoder);
	}
	_currentVisibilityResultMode = MTLVisibilityResultModeDisabled;
	_currentPool = nullptr;
}

void MVKOcclusionQueryCommandEncoderState::nextMetalQuery(MVKCommandEncoder* cmdEncoder) {
	if (!isMetalVisibilityActive(_metalVisibilityResultMode))
		return; // No draws were run
	MVKVisibilityBuffer& buffer = cmdEncoder->_pEncodingContext->visibilityResultBuffer;
	if (_mtlRenderPassQueries.empty() || buffer.isFirstWithCurrentFence()) {
		assert(_numCopyFences < std::size(_copyFences));
		if (_numCopyFences < std::size(_copyFences)) {
			auto current = buffer.currentFence();
			_copyFences[_numCopyFences++] = { current.read, current.write };
		}
	}
	_mtlRenderPassQueries.emplace_back(_currentPool, _currentQueryIndex, buffer.offset());
	uint32_t offset = buffer.advanceOffset();
	if (offset == cmdEncoder->_pEncodingContext->firstVisibilityResultOffsetInRenderPass) {
		// We went through a whole visibility buffer in one render pass!  Guess we need to accumulate now...
		cmdEncoder->encodeStoreActions(true);
		cmdEncoder->endMetalRenderEncoding();
		_shouldAccumulate = true;
		endMetalRenderPass(cmdEncoder);
	} else if (_numCopyFences >= 2) {
		// Getting pretty full, accumulate soon so we don't have to split a render pass if possible
		_shouldAccumulate = true;
	}
}

void MVKOcclusionQueryCommandEncoderState::prepareHelperDraw(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder* mvkEncoder) {
	if (_metalVisibilityResultMode != MTLVisibilityResultModeDisabled) {
		nextMetalQuery(mvkEncoder);
		_metalVisibilityResultMode = MTLVisibilityResultModeDisabled;
		[encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
		                          offset:mvkEncoder->_pEncodingContext->visibilityResultBuffer.offset()];
	}
}

void MVKOcclusionQueryCommandEncoderState::encode(id<MTLRenderCommandEncoder> encoder, MVKCommandEncoder* mvkEncoder) {
	auto current = static_cast<MTLVisibilityResultMode>(_currentVisibilityResultMode);
	if (_metalVisibilityResultMode == current)
		return;
	MVKVisibilityBuffer& buffer = mvkEncoder->_pEncodingContext->visibilityResultBuffer;
	_metalVisibilityResultMode = current;
	[encoder setVisibilityResultMode:current
	                          offset:buffer.offset()];
	if (current != MTLVisibilityResultModeDisabled) {
		auto fence = buffer.currentFence();
		if (_lastFenceUpdate != fence.write) {
			_lastFenceUpdate = fence.write;
			[encoder waitForFence:fence.prevRead beforeStages:MTLRenderStageFragment];
			[encoder  updateFence:fence.write     afterStages:MTLRenderStageFragment];
		}
	}
}
