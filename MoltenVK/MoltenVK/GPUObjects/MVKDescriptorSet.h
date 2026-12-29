/*
 * MVKDescriptorSet.h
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
#include "MVKSmallVector.h"
#include "MVKBitArray.h"
#include "MVKInlineArray.h"
#include <atomic>
#include <cstdlib>
#include <os/lock.h>
#include <type_traits>
#include <unordered_set>
#include <unordered_map>
#include <vector>

class MVKDescriptorPool;
class MVKPipelineLayout;
class MVKCommandEncoder;
class MVKResourcesCommandEncoderState;

#pragma mark MVKShaderStageResourceBinding

/** Indicates the Metal resource indexes used by a single shader stage in a descriptor. */
struct MVKShaderStageResourceBinding {
	uint32_t bufferIndex = 0;
	uint32_t textureIndex = 0;
	uint32_t samplerIndex = 0;
	uint32_t dynamicOffsetBufferIndex = 0;

	MVKShaderStageResourceBinding operator+(const MVKShaderStageResourceBinding& rhs) const { auto tmp = *this; tmp += rhs; return tmp; }
	MVKShaderStageResourceBinding& operator+=(const MVKShaderStageResourceBinding& rhs) {
		bufferIndex += rhs.bufferIndex;
		textureIndex += rhs.textureIndex;
		samplerIndex += rhs.samplerIndex;
		dynamicOffsetBufferIndex += rhs.dynamicOffsetBufferIndex;
		return *this;
	}
	void clearArgumentBufferResources() {
		bufferIndex = 0;
		textureIndex = 0;
		samplerIndex = 0;
	}
};

#pragma mark MVKShaderResourceBinding

/** Indicates the Metal resource indexes used by each shader stage in a descriptor. */
struct MVKShaderResourceBinding {
	MVKShaderStageResourceBinding stages[kMVKShaderStageCount];

	MVKShaderResourceBinding operator+(const MVKShaderResourceBinding& rhs) const { auto tmp = *this; tmp += rhs; return tmp; }
	MVKShaderResourceBinding& operator+=(const MVKShaderResourceBinding& rhs) {
		for (uint32_t i = kMVKShaderStageVertex; i < kMVKShaderStageCount; i++) {
			this->stages[i] += rhs.stages[i];
		}
		return *this;
	}

	void clearArgumentBufferResources() {
		for (uint32_t i = kMVKShaderStageVertex; i < kMVKShaderStageCount; i++) {
			stages[i].clearArgumentBufferResources();
		}
	}

	void addArgumentBuffers(uint32_t count) {
		for (uint32_t i = kMVKShaderStageVertex; i < kMVKShaderStageCount; i++) {
			stages[i].bufferIndex += count;
		}
	}
};

#pragma mark - Descriptor Layout

/** The way argument buffers are encoded */
enum class MVKArgumentBufferMode : uint8_t {
	Off,        /**< Direct binding only. */
	ArgEncoder, /**< Argument buffers are encoded by an argument encoder. */
	Metal3,     /**< Argument buffers are written directly, textures and samplers are 64-bit IDs, and buffers are 64-bit pointers (can add offset directly to pointer). */
};

/** Represents the layout of a descriptor in the CPU buffer */
enum class MVKDescriptorCPULayout : uint8_t {
	None,       /**< This descriptor is GPU only. */
	OneID,      /**< One Metal object (e.g. `id<MTLTexture>`, `id<MTLBuffer>`, etc). */
	OneIDMeta,  /**< One Metal object and 8 bytes of metadata, or two Metal objects (for multiplanar images). */
	TwoIDMeta,  /**< Two Metal objects and 8 bytes of metadata, or three Metal objects (for multiplanar images).  The first object is always a texture. */
	OneID2Meta, /**< One Metal object and 16 bytes of metadata (e.g. `id<MTLBuffer>`, offset, size). */
	TwoID2Meta, /**< Two Metal objects and 16 bytes of metadata (e.g. `id<MTLTexture>`, `id<MTLBuffer>`, offset, size).  The first object is always a texture. */
	InlineData, /**< Inline uniform buffer stored inline. */
};

/** Represents the layout of a descriptor in the GPU buffer */
enum class MVKDescriptorGPULayout : uint8_t {
	None,          /**< This descriptor is CPU only. It must be bound with the Metal binding API. */
	Texture,       /**< A single Metal texture descriptor. */
	Sampler,       /**< A single Metal sampler descriptor. */
	Buffer,        /**< A single Metal buffer pointer. */
	BufferAuxSize, /**< A single Metal buffer pointer, plus its size in an auxiliary buffer. */
	AccelStruct,   /**< A single acceleration-structure device address (a 64-bit ulong: the address of the structure's own range, internal architecture). */
	InlineData,    /**< An inline uniform buffer stored inline, with 4-byte alignment. */
	TexBufSoA,     /**< A texture pointer and a buffer pointer.  When arrayed, this is an array of textures followed by an array of pointers. */
	TexSampSoA,    /**< A texture pointer and a sampler pointer.  When arrayed, this is an array of textures followed by an array of samplers. */
	Tex2SampSoA,   /**< Two texture pointers and a sampler pointer.  When arrayed, this is 2 arrays of textures followed by an array of samplers. */
	Tex3SampSoA,   /**< Three texture pointers and a sampler pointer.  When arrayed, this is 3 arrays of textures followed by an array of samplers. */
	OutlinedData,  /**< An inline uniform buffer that is being represented as a pointer to a buffer instead, with 16-byte alignment. */
};

/** The number of each resource used by a descriptor. */
struct MVKDescriptorResourceCount {
	uint8_t texture : 2;
	uint8_t buffer : 1;
	uint8_t sampler : 1;
	uint8_t dynamicOffset : 1;

	MVKShaderStageResourceBinding operator*(uint32_t count) const {
		MVKShaderStageResourceBinding res;
		res.textureIndex = texture * count;
		res.bufferIndex = buffer * count;
		res.samplerIndex = sampler * count;
		res.dynamicOffsetBufferIndex = dynamicOffset * count;
		return res;
	}
};

/** Descriptor metadata for images. */
struct MVKDescriptorMetaImage {
	uint32_t size;
	uint32_t swizzle;
	MVKDescriptorMetaImage() = default;
	constexpr MVKDescriptorMetaImage(uint32_t size_, uint32_t swizzle_ = 0): size(size_), swizzle(swizzle_) {}
};
static_assert(sizeof(MVKDescriptorMetaImage) == sizeof(uint64_t));

/**
 * Descriptor metadata for texel buffers.
 *
 * ⚠ : the second word is PADDING again. made it the view's residual texel offset -- how
 * many texels the Metal texture started before the Vulkan view, because Metal truncates a
 * buffer-backed texture's offset down to `minimumLinearTextureAlignmentForPixelFormat:` -- and this
 * struct carried it on the host side before `bindImplicitBufferData` published it.  Single-texel
 * alignment is neither advertised nor implemented now, so nothing computes or reads it.
 */
struct MVKDescriptorMetaTexelBuffer {
	uint32_t size;
	uint32_t pad;
	MVKDescriptorMetaTexelBuffer() = default;
	constexpr MVKDescriptorMetaTexelBuffer(uint32_t size_): size(size_), pad(0) {}
};
static_assert(sizeof(MVKDescriptorMetaTexelBuffer) == sizeof(uint64_t));

/** Descriptor metadata for buffers. */
struct MVKDescriptorMetaBuffer {
	uint32_t size;
	uint32_t pad;
	MVKDescriptorMetaBuffer() = default;
	constexpr MVKDescriptorMetaBuffer(uint32_t size_): size(size_), pad(0) {}
};
static_assert(sizeof(MVKDescriptorMetaBuffer) == sizeof(uint64_t));

/** Descriptor metadata used on the host side. */
union MVKCPUDescriptorMeta {
	uint64_t raw;
	MVKDescriptorMetaImage img;
	MVKDescriptorMetaTexelBuffer texel;
	MVKDescriptorMetaBuffer buffer;
};
/** A CPU descriptor for MVKDescriptorCPULayout::OneIDMeta. */
struct MVKCPUDescriptorOneIDMeta { id a; union { MVKCPUDescriptorMeta meta; id b; }; };
/** A CPU descriptor for MVKDescriptorCPULayout::TwoIDMeta. */
struct MVKCPUDescriptorTwoIDMeta { id a, b; union { MVKCPUDescriptorMeta meta; id c; }; };
/** A CPU descriptor for MVKDescriptorCPULayout::OneID2Meta. */
struct MVKCPUDescriptorOneID2Meta { id a; uint64_t offset; MVKCPUDescriptorMeta meta; };
/** A CPU descriptor for MVKDescriptorCPULayout::TwoID2Meta. */
struct MVKCPUDescriptorTwoID2Meta { id a, b; uint64_t offset; MVKCPUDescriptorMeta meta; };

static constexpr uint32_t descriptorCPUSize(MVKDescriptorCPULayout layout) {
	switch (layout) {
		case MVKDescriptorCPULayout::None:       return 0;
		case MVKDescriptorCPULayout::OneID:      return sizeof(id);
		case MVKDescriptorCPULayout::OneIDMeta:  return sizeof(MVKCPUDescriptorOneIDMeta);
		case MVKDescriptorCPULayout::TwoIDMeta:  return sizeof(MVKCPUDescriptorTwoIDMeta);
		case MVKDescriptorCPULayout::OneID2Meta: return sizeof(MVKCPUDescriptorOneID2Meta);
		case MVKDescriptorCPULayout::TwoID2Meta: return sizeof(MVKCPUDescriptorTwoID2Meta);
		case MVKDescriptorCPULayout::InlineData: return 1;
	}
}

static constexpr uint32_t descriptorTextureCount(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::Texture:
		case MVKDescriptorGPULayout::TexBufSoA:
		case MVKDescriptorGPULayout::TexSampSoA:
			return 1;
		case MVKDescriptorGPULayout::Tex2SampSoA:
			return 2;
		case MVKDescriptorGPULayout::Tex3SampSoA:
			return 3;
		default:
			return 0;
	}
}

enum MVKDescriptorBindingFlagBits {
	MVK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT           = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
	MVK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT = VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
	MVK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT   = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
	MVK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT             = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
	MVK_DESCRIPTOR_BINDING_ALL_VULKAN_FLAG_BITS            = 0x0f,
	/** If set, this binding uses immutable samplers, stored on the descriptor set layout. */
	MVK_DESCRIPTOR_BINDING_USES_IMMUTABLE_SAMPLERS_BIT     = 0x80,
	/**
	 * ⚠ 0x10 IS FREE. It was MVK_DESCRIPTOR_BINDING_HAS_IMAGE_META_BIT , set by the layout
	 * pass when a binding had a `spvDescMeta` record in the set's aux array. Two features gave
	 * image-class bindings such a record — the single-texel residual and `nullDescriptor` — and
	 *  removed both, so nothing sets it and nothing reads it; the flag and its `hasImageMeta`
	 * accessor went rather than sit here looking live. The BUFFER classes and an inline uniform
	 * block still carry records; they are found through `needsAuxOffset()` / `needsIUBMeta()`.
	 *
	 * ⚠ It is the lowest bit free above MVK_DESCRIPTOR_BINDING_ALL_VULKAN_FLAG_BITS (0x0f) and
	 * below the immutable-sampler bit (0x80); `flags` is a uint8_t, so 0x100 would truncate to zero.
	 * Reuse it before inventing a wider field.
	 */
	/**
	 * MoltenVK : set by the layout pass exactly when `needsIUBMeta` gave this INLINE
	 * UNIFORM BLOCK a `spvDescMeta` record carrying its byte size.  Such a binding is the one shape
	 * that claims TWO aux-offset slots — `OutlinedData` already spends `auxIndex` on the offset of
	 * the block's DATA, so the record's offset lives at `auxIndex + 1`.  A separate bit for the same
	 * reason gave the image records one: the presence of the second slot must be readable
	 * without inferring it from an index whose meaning depends on the layout.
	 *
	 * ⚠ 0x20 — the next bit free above the image-metadata bit and below the immutable-sampler bit
	 * (0x80) in the `uint8_t` `flags`.
	 */
	MVK_DESCRIPTOR_BINDING_HAS_IUB_META_BIT                = 0x20,
};

/**
 * Per-descriptor metadata a shader can read: `spvDescMeta` in generated MSL, where it is spelled
 * `uint2` (`.x` is `sizeBytes`, `.y` is `texelOffsetAndFlags`).  The layout is frozen in
 * internal architectureand is the same 8 bytes in every argument-buffer
 * mode: one record per argument-buffer resource index in the set's aux array (Metal3 / ArgEncoder),
 * and one per Metal buffer index in the `BufferSize` implicit buffer (argument buffers off).
 *
 * ⚠ THE CONVERTER'S ELEMENT WIDTH IS THIS STRUCT'S WIDTH.  `spirv_msl.cpp` declares the array as
 * `constant uint2*` and indexes it by resource index, so growing this struct without growing that
 * declaration makes every shader read a neighbouring descriptor's record. The regression
 * diagnostic check reads the record back through a real dispatch to verify layout.
 */
struct MVKDescriptorGPUMeta {
	uint32_t sizeBytes;           /**< The descriptor's bound range in BYTES; 0 for a null descriptor. */
	uint32_t texelOffsetAndFlags; /**< RESERVED, always zero since . See the note below. */
};
static_assert(sizeof(MVKDescriptorGPUMeta) == 8, "spvDescMeta is a frozen 8-byte record");
static_assert(alignof(MVKDescriptorGPUMeta) == 4, "spvDescMeta is a pair of uint32s");

/*
 * Note: `texelOffsetAndFlags` is unused and kept deliberately to preserve record layout.
 *
 * The word carried two things and both features are gone: bits 0..15 were a texel buffer's residual
 * texel offset (single-texel alignment) and bit 31 was `nullDescriptor`'s null flag
 * . Nothing writes it and nothing reads it; it is zero on every path.
 *
 * Shrinking `spvDescMeta` to a single `uint` would save four bytes per buffer descriptor in the
 * metadata array.  MEASURED cost of taking it: the converter declares this array as
 * `constant uint2*` and every buffer clamp reads `.x` through `to_buffer_size_expression` at EIGHT
 * emitter sites, and 31 committed MSL goldens carry the declaration — so the change lands squarely
 * on the clamp emitter, which is the one part of the robustness rebuild this item deliberately
 * KEPT (it implements core Vulkan 1.0 `robustBufferAccess`), and it forces a golden regeneration,
 * which is exactly where a silent error hides.
 *
 * Four bytes per buffer descriptor is not worth putting the clamps through that.  The word stays a
 * documented reserved zero, which is what it was before gave it a meaning. If a third
 * consumer ever wants it, it is here; if the record is ever shrunk, it is one change to the struct,
 * eight to the emitter and a golden regeneration, and this note is the brief.
 */

/** Metadata on a single descriptor binding in a descriptor set layout. */
struct MVKDescriptorBinding {
	uint32_t binding;                 /**< The Vulkan binding number. */
	VkDescriptorType descriptorType;  /**< The Vulkan descriptor type. */
	uint32_t descriptorCount;         /**< The number of Vulkan descriptors bound. */
	VkShaderStageFlags stageFlags;    /**< Flags from Vulkan indicating the stages that use this descriptor. */
	uint8_t flags;                    /**< MVKDescriptorBindingFlagBits */
	MVKDescriptorCPULayout cpuLayout; /**< The layout in the descriptor set's host-side storage. */
	MVKDescriptorGPULayout gpuLayout; /**< The layout in the descriptor set's device-side storage. */
	MVKDescriptorResourceCount perDescriptorResourceCount; /**< The number of resources in each descriptor. */
	uint32_t cpuOffset;               /**< The byte offset of the first descriptor of this binding in the descriptor set's CPU storage. */
	union {
		uint32_t gpuOffset; /**< The byte offset of the first descriptor of this binding in the descriptor set's GPU storage, if using direct descriptor writes. */
		uint32_t argBufID;  /**< The argument buffer of the first descriptor of this binding in the descriptor set's GPU storage, if using argument encoders. */
	};
	/**
	 * ⚠ MoltenVK : these two were a UNION and must not be one again.
	 *
	 * The union was safe while `auxIndex` belonged only to `BufferAuxSize` and `OutlinedData`,
	 * which are buffer and inline-data layouts and can never carry immutable samplers.
	 * (the texel residual) and (the null bit) gave image classes an aux slot too, and a
	 * combined image sampler CAN have immutable samplers — so the two overlapped in both
	 * directions: the layout pass's `auxIndex = auxOffset++` clobbered `immSamplerIndex`, and the
	 * write paths' `auxIndex != ~0u` test read `immSamplerIndex` as if it were an aux index.
	 * Separate members cost four bytes per binding in host-side layout storage and nothing on the
	 * GPU; `MVK_DESCRIPTOR_BINDING_HAS_IMAGE_META_BIT` says which of the two is meaningful.
	 */
	uint32_t auxIndex;        /**< The index into the descriptor set's metadata for auxiliary buffers (BufferAuxSize, OutlinedData, and the / image-metadata records). */
	uint32_t immSamplerIndex; /**< The index into the descriptor set layout's immutable sampler list. */

	void populate(const VkDescriptorSetLayoutBinding& vk);

	/** Returns the number of descriptors in this binding. */
	uint32_t getDescriptorCount(uint32_t variableCount) const {
		if (descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
			return 1;
		if (mvkIsAnyFlagEnabled(flags, MVK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
			return variableCount;
		return descriptorCount;
	}

	/** Returns the total number of resource bindings used by this descriptor, assuming any variable descriptor counts are set to their maximum value. */
	MVKShaderStageResourceBinding totalResourceCount() const {
		return perDescriptorResourceCount * getDescriptorCount(descriptorCount);
	}

	/** Returns the total number of resource bindings used by this descriptor, with the given variable descriptor count if enabled. */
	MVKShaderStageResourceBinding totalResourceCount(uint32_t variableCount) const {
		return perDescriptorResourceCount * getDescriptorCount(variableCount);
	}

	bool hasImmutableSamplers() const { return mvkIsAnyFlagEnabled(flags, MVK_DESCRIPTOR_BINDING_USES_IMMUTABLE_SAMPLERS_BIT); }


	/**
	 * MoltenVK : true when this inline uniform block has a `spvDescMeta` record, whose
	 * offset the layout pass wrote at `auxIndex + 1` (`auxIndex` itself holds the offset of the
	 * block's DATA).
	 */
	bool hasIUBMeta() const { return mvkIsAnyFlagEnabled(flags, MVK_DESCRIPTOR_BINDING_HAS_IUB_META_BIT); }
	bool isVariable() const { return mvkIsAnyFlagEnabled(flags, MVK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT); }
	bool isDynamicBuffer() const {
		return descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
		       descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
	}
};

/**
 * Cold sparse entry for an IOSurface-backed MTLTexture written into a Metal 3 argument-buffer
 * descriptor set on a residency-set device . Retained (+1) while stored so partially-bound
 * sets whose unused imageView/image was destroyed never dereference a dangling id<MTLTexture>.
 */
struct MVKDescriptorSetIOSurfaceEntry {
	id<MTLTexture> mtlTexture;          /**< Non-nil, +1 ObjC retained while in [0..ioSurfaceCount). */
	uint32_t binding;                   /**< Vulkan binding number. */
	uint32_t elementIndex;              /**< Vulkan array element index (0 .. descriptorCount-1). */
	VkShaderStageFlags stageFlags;      /**< MVKDescriptorBinding::stageFlags. */
	uint8_t planeIndex;                 /**< 0..2 for multi-planar YCbCr IOSurfaces, 0 otherwise. */
	uint8_t isWritable;                 /**< 1 = MTLResourceUsageRead|Write (STORAGE_IMAGE), 0 = Read. */
	uint16_t _pad;
};
static_assert(sizeof(MVKDescriptorSetIOSurfaceEntry) == 24, "MVKDescriptorSetIOSurfaceEntry is 24 bytes.");
static_assert(alignof(MVKDescriptorSetIOSurfaceEntry) == 8, "MVKDescriptorSetIOSurfaceEntry is 8-byte aligned.");

/** ISO C++17 [class.protected] accessor for MVKDevice::_atomic64LockTableBuffer without modifying MVKDevice.h. */
struct MVKDeviceAtomic64BufferAccess : public MVKDevice {
	static inline id<MTLBuffer> getLockTableMTLBuffer(MVKDevice* dev) {
		return dev ? (dev->*&MVKDeviceAtomic64BufferAccess::_atomic64LockTableBuffer) : nil;
	}
};

void mvkRecordIOSurfReaderLockAcquired();
void mvkRecordIOSurfWriterLockAcquired();

/**
 * Bit 31 of MVKDescriptorSetSamplerRecords::ioSurfaceStageMask, kept disjoint from every
 * VkShaderStageFlagBits (VK_SHADER_STAGE_ALL == 0x7FFFFFFF). Armed only on cold record
 * paths inspect only the cached atomic mask without cross-TU knob calls.
 */
static constexpr VkShaderStageFlags kMVKIOSurfForceReaderLockBit = 0x80000000u;
static_assert((VK_SHADER_STAGE_ALL & kMVKIOSurfForceReaderLockBit) == 0u,
              "kMVKIOSurfForceReaderLockBit must remain disjoint from real VkShaderStageFlagBits.");

#pragma mark - MVKDescriptorSetLayout

/** Holds and manages the lifecycle of a MTLArgumentEncoder. */
struct MVKMTLArgumentEncoder {
	std::mutex _lock;

	id<MTLArgumentEncoder> getEncoder() { return _encoder.load(std::memory_order_relaxed); }
	NSUInteger getEncodedLength() const { return _encodedLength; }

	~MVKMTLArgumentEncoder() {
		[getEncoder() release];
	}

private:
	friend class MVKDescriptorSetLayout;
	void init(id<MTLArgumentEncoder> encoder, std::memory_order order) {
		_encodedLength = [encoder encodedLength];
		_encoder.store(encoder, order);
	}

	std::atomic<id<MTLArgumentEncoder>> _encoder = nil;
	NSUInteger _encodedLength = 0;
};

/** Tracks a separate argument encoder for each variable descriptor count */
class MVKMTLArgumentEncoderVariable {
	std::mutex _lock;
	std::unordered_map<uint32_t, MVKMTLArgumentEncoder> _encoders;
public:
	MVKMTLArgumentEncoder& operator[](uint32_t variableCount) {
		std::lock_guard<std::mutex> guard(_lock);
		return _encoders[variableCount];
	}
};

/** Represents a Vulkan descriptor set layout. */
class MVKDescriptorSetLayout : public MVKVulkanAPIDeviceObject, public MVKInlineConstructible {
public:
	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT_EXT; }

	/** Creates a new descriptor set layout. */
	static MVKDescriptorSetLayout* Create(MVKDevice* device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo);

	/** Returns whether this layout was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`. */
	bool isPushDescriptorSetLayout() const { return _flags.has(Flag::IsPushDescriptorSetLayout); }

	/**
	 * Returns whether any binding of this layout is an acceleration structure.
	 *
	 * MoltenVK (internal architecture): a GPU acceleration-structure slot must
	 * never hold 0 — shaders load the structure's header through it unconditionally — so every such
	 * slot is pre-filled with the device's null range when a set is allocated, and again when a
	 * ray-tracing push descriptor set is finalized. This flag is what lets every other layout
	 * skip that walk.
	 */
	bool hasAccelStructBindings() const { return _flags.has(Flag::HasAccelStruct); }

	/** Returns the argument encoder.  Returns null if you should be using direct writes. */
	MVKMTLArgumentEncoder* mtlArgumentEncoder() { return _mtlArgumentEncoder.get(); }

	/** Returns the list of bindings, ordered by binding number. */
	MVKArrayRef<const MVKDescriptorBinding> bindings() const { return _bindings; }
	/** Returns the list of immutable samplers. */
	MVKArrayRef<MVKSampler*const> immutableSamplers() const { return _immutableSamplers; }
	/** Returns the total resource counts for the entire set. */
	const MVKShaderResourceBinding& totalResourceCount() const { return _totalResourceCount; }

	/** Returns the buffer of precalculated aux offsets. */
	const uint32_t* auxOffsets() const { return _auxOffsets; }
	/** Returns the number of aux offsets.  Note that for variable descriptor sets, `auxOffsets` will be null even though this is nonzero. */
	uint32_t numAuxOffsets() const { return _numAuxOffsets; }
	/**
	 * Returns the number of `MVKDescriptorGPUMeta` records needed in the metadata aux buffer.
	 *
	 * ⚠ : the variable binding's elements are multiplied by its GPU BINDING COUNT, not
	 * counted one apiece.  `writeAuxOffsets` advances `sizeBufIdx` by
	 * `descriptorGPUBindingCount(layout) * descriptorCount` for every binding, so an SoA binding
	 * (a combined image sampler, a texel buffer with an atomic twin) owns more than one record per
	 * DESCRIPTOR — and the layout pass measures the fixed part that way too
	 * (`bindingCount += descriptorGPUBindingCount(gpu) * count`, the corresponding implementation). Adding
	 * only `numVariable` reserved a SHORT tail, so the last elements' records would land past the
	 * end of the region `initDescriptorSet` zeroes and sizes. found the arithmetic and
	 * recorded it as unreachable today (`needsAuxBuf` is false for every layout whose binding count
	 * is above one on this hardware); it is fixed here rather than left as a trap for the layout
	 * that makes it reachable.  `_sizeBufVariableStride` is 0 when the set has no variable binding
	 * or that binding needs no records, which is what `Flag::IsSizeBufVariable` also says.
	 */
	uint32_t sizeBufSize(uint32_t numVariable) const { return _sizeBufSize + _sizeBufVariableStride * numVariable; }
	/** Returns whether a size buffer is needed. */
	bool needsSizeBuf() const { return _sizeBufSize || _flags.has(Flag::IsSizeBufVariable); }

	/** Returns the required CPU buffer alignment. */
	uint32_t cpuAlignment() const { return _cpuAlignment; }
	/** Returns the required GPU buffer alignment. */
	uint32_t gpuAlignment() const { return _gpuAlignment; }
	/** Returns the required CPU buffer size. */
	uint32_t cpuSize(uint32_t numVariable = 0) const { return _cpuSize + numVariable * _cpuVariableElementSize; }
	/**
	 * The bytes a variable binding claims for `numVariable` descriptors.
	 *
	 * ⚠ : an SoA layout's sub-arrays are addressed at the binding's MAXIMUM descriptor count,
	 * not at the set's actual one, by BOTH the shader and this driver. SPIRV-Cross is told
	 * `descriptorCount` (`populateShaderConversionConfig`) and emits
	 * `array<texture2d<T>, MAX> tex; array<sampler, MAX> texSmplr;`, and the GPU writer places a
	 * sampler at `binding.gpuOffset + descriptorTextureCount(layout) * binding.descriptorCount`
	 * (`MVKDescriptorSet.mm`, the TexSampSoA case and `writeArgBufMetal3Fixups`). So sub-array `k`
	 * of a variable binding starts `k * MAX * stride` into it and holds `numVariable` entries, and
	 * the area is `(bindingCount - 1) * MAX * stride + numVariable * stride` — NOT
	 * `numVariable * bindingCount * stride`, which is what `descriptorGPUSizeMetal3` returns and
	 * what this used to reserve. MEASURED before the fix, one COMBINED_IMAGE_SAMPLER binding with
	 * MAX 8 allocated at 3: the sampler sub-array landed at +80..+104 and the metadata array at
	 * +88..+128, so two sampler handles overwrote two `spvDescMeta` records — including a DIFFERENT
	 * binding's — and every guarded store in the shader was skipped
	 * (ensuring variable-count descriptor allocations reserve per-binding stride).
	 * For a one-resource layout (`bindingCount == 1`) the extra term is 0 and this is unchanged.
	 */
	uint32_t gpuVariableBytes(uint32_t numVariable) const {
		return _gpuVariableFixedExtra + numVariable * _gpuVariableElementSize;
	}
	/** Returns the required GPU buffer size.  For variable descriptor sets with argument encoders, returns zero; you must get the actual value from the encoder in that case. */
	uint32_t gpuSize(uint32_t numVariable = 0) const { return _gpuSize + gpuVariableBytes(numVariable); }
	/** Returns the offset of the aux buffers in the GPU buffer.  For variable descriptor sets with argument encoders, returns zero; you must get the actual value from the encoder in that case. */
	uint32_t gpuAuxBase(uint32_t numVariable = 0) const { return _gpuAuxBase + (isMainGPUBufferVariable() ? gpuVariableBytes(numVariable) : 0); }
	uint32_t dynamicOffsetCount(uint32_t numVariable) const { return _dynamicOffsetCount + (_flags.has(Flag::IsDynamicOffsetCountVariable) ? numVariable : 0); }
	/** Returns the total number of dynamic-offset descriptor slots visible to any ray tracing stage in this layout. */
	uint32_t computeRTDynamicOffsetCount() const;
	/** Returns the argument buffer mode. */
	MVKArgumentBufferMode argBufMode() const { return _argBufMode; }
	/** Returns whether the size of the main GPU argument buffer (not including aux buffers) is affected by variable descriptor size. */
	bool isMainGPUBufferVariable() const { return _flags.has(Flag::IsVariable); }
	/** Returns whether the size of the CPU buffer is affected by variable descriptor size. */
	bool isCPUAllocationVariable() const { return _cpuVariableElementSize != 0; }
	/** Returns whether the size of the GPU buffer is affected by variable descriptor size. */
	bool isGPUAllocationVariable() const { return _gpuVariableElementSize != 0 || isMainGPUBufferVariable(); }
	/** Returns a pointer to the immutable sampler for the given descriptor.  Subsequent array indices may be accessed by adding to the pointer, including samplers from subsequent bindings. */
	MVKSampler*const* getImmutableSampler(const MVKDescriptorBinding& desc, uint32_t arrayIndex = 0) const {
		return desc.hasImmutableSamplers() ? &_immutableSamplers[desc.immSamplerIndex + arrayIndex] : nullptr;
	}

	/**
	 * Returns the index of the info for the given Vulkan binding.
	 *
	 * The info is part of an array ordered by binding number, so you can increment the index to go to the next binding in order.
	 */
	uint32_t getBindingIndex(uint32_t binding) const;

	/**
	 * Returns a pointer to the info for the given Vulkan binding.
	 *
	 * The info is part of an array ordered by binding number, so you can increment the pointer to go to the next binding in order.
	 */
	const MVKDescriptorBinding* getBinding(uint32_t binding) const { return &_bindings[getBindingIndex(binding)]; }

	/** Returns the argument encoder for the given variable descriptor count. */
	MVKMTLArgumentEncoder& getArgumentEncoder(uint32_t variableCount = 0) const {
		assert(_argBufMode == MVKArgumentBufferMode::ArgEncoder);
		if (isMainGPUBufferVariable())
			return getVariableArgumentEncoder(variableCount);
		else
			return getNonVariableArgumentEncoder();
	}

	/** Returns the argument encoder for the given variable descriptor count.  Only valid if `isMainGPUBufferVariable`. */
	MVKMTLArgumentEncoder& getVariableArgumentEncoder(uint32_t variableCount) const;
	/** Returns the argument encoder.  Only valid if `!isMainGPUBufferVariable`. */
	MVKMTLArgumentEncoder& getNonVariableArgumentEncoder() const {
		assert(_argBufMode == MVKArgumentBufferMode::ArgEncoder);
		assert(!isMainGPUBufferVariable());
		return *_mtlArgumentEncoder;
	}

	/** Returns whether this layout has any immutable sampler (count-1 or array) with a non-zero emulation record. */
	bool hasNonZeroImmutableSamplerRecord() const { return _flags.has(Flag::HasNonZeroImmutableSamplerRecord); }

	/** Returns whether this layout has image bindings that can hold IOSurface-backed textures . */
	bool hasIOSurfaceCandidateBindings() const { return _flags.has(Flag::HasIOSurfaceCandidateBindings); }

	/** Returns whether any binding in this layout carries VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT . */
	bool hasUpdateAfterBindBindings() const { return _flags.has(Flag::HasUpdateAfterBindBindings); }

	/** Returns whether this Metal 3 layout retains host-side CPU descriptors for stage-scoped GS direct binding . */
	bool hasGeometryDirectBindBindings() const { return _flags.has(Flag::HasGeometryDirectBindBindings); }

	/** MoltenVK (MetalFX): returns whether this layout matches the 3-binding NGX->MoltenVK interop signature. */
	bool isMetalFXInteropLayout() const { return _flags.has(Flag::IsMetalFXInteropLayout); }

	enum class Flag {
		IsPushDescriptorSetLayout,         /**< Whether this was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`. */
		IsVariable,                        /**< Whether the descriptor set is variable length. */
		IsSizeBufVariable,                 /**< Whether the size buf is variable length. */
		IsDynamicOffsetCountVariable,      /**< Whether the dynamic offset buffer is variable length. */
		HasAccelStruct,                    /**< Whether any binding is an acceleration structure: such slots are pre-filled with the device's null range at set allocation . */
		HasSamplerRecordBindings,          /**< Whether this layout has sampler bindings tracked for shader sampler emulation. */
		HasNonZeroImmutableSamplerRecord,  /**< Whether this layout contains an immutable sampler with a non-zero emulation record. */
		HasIOSurfaceCandidateBindings,     /**< Whether this layout has image bindings that can hold IOSurface-backed textures . */
		HasUpdateAfterBindBindings,        /**< Whether any binding carries VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT . */
		HasGeometryDirectBindBindings,     /**< Whether this Metal 3 layout retains host-side CPU descriptors for GS direct binding . */
		IsMetalFXInteropLayout,            /**< MoltenVK (MetalFX): 3-binding NGX->MoltenVK interop layout. */
		HasArgBufTwin,                     /**< Whether this push layout can lazily create a Metal-3 argument-buffer twin on first demand (`argBufTwin()`). */
		PushUsesArgumentBuffer,            /**< Whether non-RT consumers read this push layout through `argBufTwin()` because it overflows discrete binding tables. */
		IsDescriptorBuffer,                /**< Whether this was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`. */
		IsEmbeddedImmutableSamplers,       /**< Whether this was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT`. */
		Count
	};
	/** A list of bindings sorted by binding number. */
	MVKInlineArray<MVKDescriptorBinding> _bindings;
	/** A list of immutable samplers. */
	MVKInlineArray<MVKSampler*> _immutableSamplers;
	/** Argument encoder for encoding argument buffers. */
	MVKInlinePointer<MVKMTLArgumentEncoder> _mtlArgumentEncoder;
	/** Argument encoders for encoding variable argument buffers. */
	MVKInlinePointer<MVKMTLArgumentEncoderVariable> _mtlArgumentEncoderVariable;
	/** Offsets into aux buffers, available on non-variable descriptor sets only.  Variable descriptor sets need a different one per variable descriptor count. */
	uint32_t* _auxOffsets;
	/** The number of aux offsets needed. */
	uint32_t _numAuxOffsets = 0;
	/** The number of bindings where bindingID == offset in `_bindings` (optimization for avoiding binary search if possible). */
	uint32_t _numLinearBindings = 0;
	/** The maximum index of a buffer that needs a buffer size entry. */
	uint32_t _sizeBufSize = 0;
	/** : `MVKDescriptorGPUMeta` records per variable descriptor; 0 when there are none. */
	uint32_t _sizeBufVariableStride = 0;
	/** The required size of cpu buffer minus any variable descriptors. */
	uint32_t _cpuSize = 0;
	/** If using variable descriptors, the size of each variable element in the cpu buffer. */
	uint32_t _cpuVariableElementSize = 0;
	/** The required size of gpu buffer minus any variable descriptors. */
	uint32_t _gpuSize = 0;
	/** If using variable descriptors, the size of each variable element in the gpu buffer. */
	uint32_t _gpuVariableElementSize = 0;
	/**
	 * the bytes a variable binding claims REGARDLESS of the set's descriptor count —
	 * `(descriptorGPUBindingCount(layout) - 1) * descriptorCount * descriptorGPUStrideMetal3(layout)`,
	 * the gap the SoA sub-arrays after the first leave because both the shader and the GPU writer
	 * index them at the binding's MAXIMUM count. Zero for every one-resource layout. See
	 * `gpuVariableBytes`.
	 */
	uint32_t _gpuVariableFixedExtra = 0;
	/** The total number of buffers using dynamic offsets, minus any variable descriptors. */
	uint32_t _dynamicOffsetCount = 0;
	/** The length of the argument buffer portion of the GPU buffer only. */
	uint32_t _gpuAuxBase = 0;
	/** The required alignment of the CPU buffer. */
	uint32_t _cpuAlignment = 1;
	/** The required alignment of the GPU buffer. */
	uint32_t _gpuAlignment = 1;
	/** The total number of resources used by this descriptor set, including the max amount of variable descriptors. */
	MVKShaderResourceBinding _totalResourceCount = {};
	/** The argument buffer mode for this layout. */
	MVKArgumentBufferMode _argBufMode = MVKArgumentBufferMode::Off;
	/** Boolean flags. */
	MVKFlagList<Flag> _flags;
	friend class MVKInlineObjectConstructor<MVKDescriptorSetLayout>;
	MVKDescriptorSetLayout(MVKDevice* device);
	void propagateDebugName() override {}
};

#pragma mark - MVKDescriptorSet

/** Represents a Vulkan descriptor set. */
struct MVKDescriptorSet {
	/** The layout this descriptor set uses. */
	const MVKDescriptorSetLayout* layout;
	/** The argument encoder, if needed. */
	MVKMTLArgumentEncoder* argEnc;
	/** The host-side descriptor buffer. */
	char* cpuBuffer;
	/** Host pointer to the device-side argument buffer. */
	char* gpuBuffer;
	/** An array of offsets in the auxiliary buffer for buffers that need it. */
	const uint32_t* auxIndices;
	/** The Metal device-side argument buffer object. */
	id<MTLBuffer> gpuBufferObject;
	/** The offset into the GPU buffer object used by this descriptor set. */
	uint32_t gpuBufferOffset;
	/** The size of the GPU buffer. */
	uint32_t gpuBufferSize;
	/** The size of the CPU buffer. */
	uint32_t cpuBufferSize;
	/** The number of variable descriptors. */
	uint32_t variableDescriptorCount;

	void setGPUBuffer(id<MTLBuffer> buffer, void* contents, size_t offset, size_t size) {
		gpuBufferObject = buffer;
		gpuBufferOffset = static_cast<uint32_t>(offset);
		gpuBuffer = &static_cast<char*>(contents)[offset];
		gpuBufferSize = static_cast<uint32_t>(size);
	}

	void setCPUBuffer(void* buffer, size_t size) {
		cpuBuffer = static_cast<char*>(buffer);
		cpuBufferSize = static_cast<uint32_t>(size);
	}
};

#pragma mark - MVKDescriptorPool

union MVKDescriptorSetListItem;

struct MVKFreedDescriptorSet {
	/** The next descriptor set in the linked list of freed descriptor sets. */
	MVKDescriptorSetListItem* next;
};

union MVKDescriptorSetListItem {
	MVKDescriptorSet allocated;
	MVKFreedDescriptorSet freed;
	MVKDescriptorSetListItem() noexcept : allocated() {}
	~MVKDescriptorSetListItem() noexcept {}
};

/**
 * The free list used internally by MVKDescriptorPool.
 * Kind of terrible, never resizes allocations.  Once an allocation has been made of a specific size, it's forever that size.
 * Hope: Games will allocate the same set of descriptor sets (and therefore the same sizes) over and over again, so this will work out fine.
 */
class MVKDescriptorPoolFreeList {
	struct Entry {
		size_t size;
		std::vector<size_t> items;
		Entry(size_t size_): size(size_) {}
	};
	std::vector<Entry> entries;
	size_t _freeSize;

public:
	void add(size_t item, size_t size);
	std::optional<std::pair<size_t, size_t>> get(size_t minSize, size_t maxSize);
	void reset();
	size_t freeSize() const { return _freeSize; }

private:
	std::vector<Entry>::iterator findEntry(size_t size);
};

/** Represents a Vulkan descriptor pool. */
class MVKDescriptorPool final : public MVKVulkanAPIDeviceObject, public MVKInlineConstructible {
public:
	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DESCRIPTOR_POOL; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_POOL_EXT; }

	/** Creates a new descriptor pool instance. */
	static MVKDescriptorPool* Create(MVKDevice* device, const VkDescriptorPoolCreateInfo* pCreateInfo);

	/** Allocates descriptor sets. */
	VkResult allocateDescriptorSets(const VkDescriptorSetAllocateInfo* pAllocateInfo,
	                                VkDescriptorSet* pDescriptorSets);

	/** Frees up the specified descriptor sets. */
	VkResult freeDescriptorSets(uint32_t count, const VkDescriptorSet* pDescriptorSets);

	/** Destroys all currently allocated descriptor sets. */
	VkResult reset(VkDescriptorPoolResetFlags flags);

	/** Returns whether freeing descriptor sets is allowed. */
	bool freeAllowed() const { return _freeAllowed; }

	/** Returns whether sets of `dsl` allocate their CPU descriptor shadow from this pool's lazy 16 B-aligned GS arena. */
	bool usesGSCPUBufferArena(const MVKDescriptorSetLayout* dsl) const;

protected:
	MVKDescriptorSet* allocateDescriptorSet();
	VkResult initDescriptorSet(MVKDescriptorSetLayout* mvkDSL, uint32_t variableDescriptorCount, MVKDescriptorSet* set);

	~MVKDescriptorPool() override;

	void propagateDebugName() override {}

private:
	uint32_t _gpuBufferAlignment = 0;
	uint32_t _cpuBufferAlignment = 0;
	/** Does this pool contain an inline uniform block? Only used to decide whether the per-set
	 *  DP.s observability record is worth emitting — see mvkDescPoolObsLog in the .mm. */
	bool _hasInlineUniformBlock = false;
	uint32_t _numAllocatedDescriptorSets = 0;
	uint32_t _cpuBufferUsed = 0;
	uint32_t _gpuBufferUsed = 0;
	bool _freeAllowed;
	MVKInlineArray<MVKDescriptorSetListItem> _descriptorSets;
	MVKInlineArray<char> _cpuBuffer;
	MVKArrayRef<char> _gpuBuffer;
	id<MTLBuffer> _gpuBufferObject = nullptr;
	uint64_t _gpuBufferGPUAddress = 0;
	MVKDescriptorSetListItem* _firstFreeDescriptorSet = nullptr;
	MVKDescriptorPoolFreeList _cpuBufferFreeList;
	MVKDescriptorPoolFreeList _gpuBufferFreeList;

	friend class MVKInlineObjectConstructor<MVKDescriptorPool>;
	MVKDescriptorPool(MVKDevice* device);
};


#pragma mark -
#pragma mark MVKDescriptorUpdateTemplate

/** Represents a Vulkan descriptor update template. */
class MVKDescriptorUpdateTemplate : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_EXT; }

	/** Get the nth update template entry. */
	const VkDescriptorUpdateTemplateEntry* getEntry(uint32_t n) const;

	/** Get the total number of entries. */
	uint32_t getNumberOfEntries() const;

	/** Get the total number of bytes of data requried by this template. */
	size_t getSize() const { return _size; }

	/** Get the type of this template. */
	VkDescriptorUpdateTemplateType getType() const;

	/** Get the bind point of this template */
	VkPipelineBindPoint getBindPoint() const { return _pipelineBindPoint; }

	/** Constructs an instance for the specified device. */
	MVKDescriptorUpdateTemplate(MVKDevice* device, const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo);

	/** Destructor. */
	~MVKDescriptorUpdateTemplate() override = default;

protected:
	void propagateDebugName() override {}

	MVKSmallVector<VkDescriptorUpdateTemplateEntry, 1> _entries;
	size_t _size = 0;
	VkPipelineBindPoint _pipelineBindPoint;
	VkDescriptorUpdateTemplateType _type;
};

#pragma mark -
#pragma mark Support functions

/** Updates the resource bindings in the descriptor sets inditified in the specified content. */
void mvkUpdateDescriptorSets(uint32_t writeCount,
							const VkWriteDescriptorSet* pDescriptorWrites,
							uint32_t copyCount,
							const VkCopyDescriptorSet* pDescriptorCopies);

/** Updates the resource bindings in the given descriptor set from the specified template. */
void mvkUpdateDescriptorSetWithTemplate(VkDescriptorSet descriptorSet,
										VkDescriptorUpdateTemplate updateTemplate,
										const void* pData);

/** Updates the resource bindings in the given descriptor set with the given writes, ignoring their dstSet parameter and using the given dst cpu buffer instead. */
void mvkPushDescriptorSet(void* dst, MVKDescriptorSetLayout* layout,
                          uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites);

/** Updates the resource bindings in the given descriptor set with the given template. */
void mvkPushDescriptorSetTemplate(void* dst, MVKDescriptorSetLayout* layout,
                                  MVKDescriptorUpdateTemplate* updateTemplate, const void* pData);

/**
 * Encodes the given push descriptor writes into `dst` as a Metal 3 argument buffer laid out by
 * `twin` (a push layout's `argBufTwin()`), for ray tracing.  `dst` must hold `twin->gpuSize()`
 * bytes and persists across pushes, exactly like the push CPU buffer.
 */
void mvkPushDescriptorSetArgBuf(void* dst, MVKDescriptorSetLayout* twin,
                                uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites);

/** Template form of `mvkPushDescriptorSetArgBuf`. */
void mvkPushDescriptorSetArgBufTemplate(void* dst, MVKDescriptorSetLayout* twin,
                                        MVKDescriptorUpdateTemplate* updateTemplate, const void* pData);

/**
 * Copies `twin->gpuSize()` staged push descriptor bytes into the argument buffer at `dst` (GPU
 * address `dstGPUAddress`) and applies the fixups that could not be staged because they depend on
 * where the argument buffer ended up — the pointers to its own aux regions — plus the immutable
 * samplers.
 */
void mvkFinalizePushDescriptorArgBuf(const MVKDescriptorSetLayout* twin, void* dst,
                                     uint64_t dstGPUAddress, const void* staged, size_t stagedSize);
