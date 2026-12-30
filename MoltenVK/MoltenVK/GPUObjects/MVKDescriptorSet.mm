/*
 * MVKDescriptorSet.mm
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
#include "MVKDescriptorSet.h"
#include "MVKTestKnobs.h"
#include "MVKAccelerationStructure.h"
#include "MVKBuffer.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandEncoderState.h"
#include "MVKPipeline.h"
#include "MVKInlineObjectConstructor.h"
#include "MVKInstance.h"
#include "MVKImage.h"
#include "MVKMetalFXManager.h"
#include "MVKOSExtensions.h"
#include "MVKTestKnobs.h"
#include <cstdio>
#include <mutex>
#include <sstream>
#include <vector>

static constexpr uint32_t alignDescriptorOffset(uint32_t offset, uint32_t align) {
	return (offset + align - 1) & ~(align - 1);
}

static bool mvkDescMetaTestTruncate4GiB() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool trunc = [] {
		const char* s = getenv("MVK_DESCMETA_TEST_TRUNCATE_4GIB");
		return mvkTestKnobOn(s);
	}();
	return trunc;
#else
	return false;
#endif
}

static inline uint32_t mvkClampByteSizeToUInt32(uint64_t bytes) {
	if (mvkDescMetaTestTruncate4GiB()) {
		return static_cast<uint32_t>(bytes);
	}
	return (bytes > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(bytes);
}

static inline uint32_t mvkClampDescriptorBufferByteSize(VkDeviceSize bufByteCount, VkDeviceSize offset, VkDeviceSize range) {
	VkDeviceSize effectiveRange = (range == VK_WHOLE_SIZE) ? ((offset < bufByteCount) ? (bufByteCount - offset) : 0) : range;
	return mvkClampByteSizeToUInt32(effectiveRange);
}

static inline uint64_t mvkAddCheckedU64(uint64_t a, uint64_t b, bool& overflowed) {
	if (a > std::numeric_limits<uint64_t>::max() - b) {
		overflowed = true;
		return std::numeric_limits<uint64_t>::max();
	}
	return a + b;
}

static inline uint64_t mvkMulCheckedU64(uint64_t a, uint64_t b, bool& overflowed) {
	if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
		overflowed = true;
		return std::numeric_limits<uint64_t>::max();
	}
	return a * b;
}

static inline uint64_t mvkAlignCheckedU64(uint64_t offset, uint64_t align, bool& overflowed) {
	if (overflowed || align <= 1) { return offset; }
	const uint64_t rem = offset % align;
	return rem ? mvkAddCheckedU64(offset, align - rem, overflowed) : offset;
}

static constexpr uint32_t descriptorCPUAlign(MVKDescriptorCPULayout layout) {
	switch (layout) {
		case MVKDescriptorCPULayout::None:
		case MVKDescriptorCPULayout::InlineData:
			return 1;
		case MVKDescriptorCPULayout::OneID:
			return alignof(id);
		case MVKDescriptorCPULayout::OneIDMeta:
		case MVKDescriptorCPULayout::TwoIDMeta:
		case MVKDescriptorCPULayout::OneID2Meta:
		case MVKDescriptorCPULayout::TwoID2Meta:
			return alignof(uint64_t);
	}
}

/**
 * The number of bytes to advance when moving to the next descriptor, per descriptor element.
 * (Note that OutlinedData is one element in the descriptor regardless of descriptorCount.)
 */
static constexpr uint32_t descriptorGPUSizeMetal3(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::None:          return 0;
		case MVKDescriptorGPULayout::Texture:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Sampler:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Buffer:        return sizeof(uint64_t);
		case MVKDescriptorGPULayout::AccelStruct:   return sizeof(uint64_t);
		case MVKDescriptorGPULayout::InlineData:    return 1;
		case MVKDescriptorGPULayout::TexBufSoA:     return sizeof(uint64_t) * 2;
		case MVKDescriptorGPULayout::TexSampSoA:    return sizeof(uint64_t) * 2;
		case MVKDescriptorGPULayout::Tex2SampSoA:       return sizeof(uint64_t) * 3;
		case MVKDescriptorGPULayout::Tex3SampSoA:       return sizeof(uint64_t) * 4;
		case MVKDescriptorGPULayout::PlanarTex2SampSoA: return sizeof(uint64_t) * 4;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA: return sizeof(uint64_t) * 6;
		case MVKDescriptorGPULayout::BufferAuxSize:     return sizeof(uint64_t);
		case MVKDescriptorGPULayout::OutlinedData:  return sizeof(uint64_t);
		case MVKDescriptorGPULayout::BufferSized:   return sizeof(uint64_t) * 2;
	}
}

static inline uint64_t descriptorGPUSizeMetal3U64(MVKDescriptorGPULayout layout, uint32_t descriptorCount, bool& overflowed) {
	if (layout == MVKDescriptorGPULayout::InlineData) {
		return mvkAlignCheckedU64(static_cast<uint64_t>(descriptorCount), 16u, overflowed);
	}
	const uint64_t count = (layout == MVKDescriptorGPULayout::OutlinedData) ? 1ull : static_cast<uint64_t>(descriptorCount);
	return mvkMulCheckedU64(count, descriptorGPUSizeMetal3(layout), overflowed);
}

/** The number of bytes to advance when moving within a descriptor. */
static constexpr uint32_t descriptorGPUStrideMetal3(MVKDescriptorGPULayout layout) {
	// For SoA descriptors, the stride is one descriptor even though the size is multiple.
	// For OutlinedData, stride is for the contents of the descriptor, while size is for the pointer to those contents.
	switch (layout) {
		case MVKDescriptorGPULayout::None:          return 0;
		case MVKDescriptorGPULayout::Texture:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Sampler:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Buffer:        return sizeof(uint64_t);
		case MVKDescriptorGPULayout::AccelStruct:   return sizeof(uint64_t);
		case MVKDescriptorGPULayout::InlineData:    return 1;
		case MVKDescriptorGPULayout::TexBufSoA:     return sizeof(uint64_t);
		case MVKDescriptorGPULayout::TexSampSoA:    return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Tex2SampSoA:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::Tex3SampSoA:       return sizeof(uint64_t);
		case MVKDescriptorGPULayout::PlanarTex2SampSoA: return sizeof(uint64_t) * 2;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA: return sizeof(uint64_t) * 3;
		case MVKDescriptorGPULayout::BufferAuxSize:     return sizeof(uint64_t);
		case MVKDescriptorGPULayout::OutlinedData:  return 1;
		case MVKDescriptorGPULayout::BufferSized:   return sizeof(uint64_t) * 2;
	}
}

static constexpr uint32_t descriptorGPUBindingCount(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::None:          return 0;
		case MVKDescriptorGPULayout::Texture:       return 1;
		case MVKDescriptorGPULayout::Sampler:       return 1;
		case MVKDescriptorGPULayout::Buffer:        return 1;
		case MVKDescriptorGPULayout::AccelStruct:   return 1;
		case MVKDescriptorGPULayout::InlineData:    return 1;
		case MVKDescriptorGPULayout::TexBufSoA:     return 2;
		case MVKDescriptorGPULayout::TexSampSoA:    return 2;
		case MVKDescriptorGPULayout::Tex2SampSoA:       return 3;
		case MVKDescriptorGPULayout::Tex3SampSoA:       return 4;
		case MVKDescriptorGPULayout::PlanarTex2SampSoA: return 2;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA: return 2;
		case MVKDescriptorGPULayout::BufferAuxSize:     return 1;
		case MVKDescriptorGPULayout::OutlinedData:  return 1;
		case MVKDescriptorGPULayout::BufferSized:   return 1;
	}
}

static constexpr uint32_t descriptorGPUBindingStride(MVKDescriptorGPULayout layout) {
	// For SoA descriptors, the stride is one descriptor even though the size is multiple
	switch (layout) {
		case MVKDescriptorGPULayout::None:          return 0;
		case MVKDescriptorGPULayout::Texture:       return 1;
		case MVKDescriptorGPULayout::Sampler:       return 1;
		case MVKDescriptorGPULayout::Buffer:        return 1;
		case MVKDescriptorGPULayout::AccelStruct:   return 1;
		case MVKDescriptorGPULayout::InlineData:    return 1;
		case MVKDescriptorGPULayout::TexBufSoA:     return 1;
		case MVKDescriptorGPULayout::TexSampSoA:    return 1;
		case MVKDescriptorGPULayout::Tex2SampSoA:       return 1;
		case MVKDescriptorGPULayout::Tex3SampSoA:       return 1;
		case MVKDescriptorGPULayout::PlanarTex2SampSoA: return 2;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA: return 3;
		case MVKDescriptorGPULayout::BufferAuxSize:     return 1;
		case MVKDescriptorGPULayout::OutlinedData:  return 1;
		case MVKDescriptorGPULayout::BufferSized:   return 1;
	}
}

static uint32_t descriptorGPUAlignMetal3(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::None:
			return 1;
		case MVKDescriptorGPULayout::InlineData:
			return 16;
		default:
			return sizeof(uint64_t); // Not alignof, the GPU's alignment requirement may be higher than the CPU's
	}
}

static bool canUseImmutableSamplers(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_SAMPLER:
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			return true;
		default:
			return false;
	}
}

static bool needsDynamicOffset(VkDescriptorType type) {
	return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

static bool needsAuxOffset(MVKDescriptorGPULayout layout) {
	switch (layout) {
		case MVKDescriptorGPULayout::BufferAuxSize:
		case MVKDescriptorGPULayout::OutlinedData:
			return true;
		default:
			return false;
	}
}

static bool needsAuxBuf(MVKDescriptorGPULayout layout) {
	return layout == MVKDescriptorGPULayout::BufferAuxSize;
}

/**
 * The image-class descriptor types that COULD carry a `spvDescMeta` record.
 *
 * ⚠ NOTHING CLAIMS ONE ANY MORE . Two features gave image-class bindings a record — the
 * single-texel residual and `nullDescriptor`'s bit 31  — and both are gone, so a
 * record is carried only by the BUFFER classes and by an inline uniform block, for the clamps.
 *
 * This survives as the fault-injection knob's vocabulary (`MVK_DESCMETA_TEST_AUXINDEX_PROXY`), which
 * reconstructs the pre-fix predicate to prove it was a bad proxy, so it must keep describing the
 * same set of types that predicate described.  Input attachments are excluded: they are Metal
 * framebuffer fetch (`DimSubpassData`), never a descriptor slot with a record.
 */
#if MVK_ENABLE_TEST_KNOBS
static bool isNullBitImageType(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
			return true;
		default:
			return false;
	}
}
#endif

/**
 * an INLINE UNIFORM BLOCK needs a `spvDescMeta` record carrying its byte
 * size, because the converter bounds an access to it exactly like a uniform buffer's — MoltenVK
 * registers it with the converter as an ordinary buffer resource (`addResourceBindingToShaderConfig`)
 * and never as SPIRV-Cross's INLINED `inline_uniform_blocks`, so the emitter reads the record at the
 * binding's argument-buffer resource index.  `writeAuxOffsets` has always advanced `sizeBufIdx` past
 * that index and nothing ever wrote it, so with the clamps on the shader bounded the block against
 * a word nobody published.
 *
 * ⚠ This binding therefore needs TWO aux offsets, and it is the only layout that does: `OutlinedData`
 * already spends `auxIndex` on the offset of the block's DATA.  The record's offset is at
 * `auxIndex + 1`.  `iubMeta` is the device's `usesInlineUniformBlockMeta()`, so a device that runs no
 * clamps lays sets out byte-identically to before this item.
 */
static bool needsIUBMeta(MVKDescriptorGPULayout layout, VkDescriptorType type, bool iubMeta) {
	return iubMeta && type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
	       layout == MVKDescriptorGPULayout::OutlinedData;
}

static bool needsAuxBuf(MVKDescriptorGPULayout layout, VkDescriptorType type, bool iubMeta = false) {
	return needsAuxBuf(layout) || needsIUBMeta(layout, type, iubMeta);
}

/** : how many aux-offset slots a binding claims — 2 only for an inline uniform block with a record. */
static uint32_t numAuxOffsetsFor(MVKDescriptorGPULayout layout, VkDescriptorType type, bool iubMeta) {
	if (!needsAuxOffset(layout))
		return 0;
	return needsIUBMeta(layout, type, iubMeta) ? 2 : 1;
}

/** Selects an argument buffer mode for the given device.  Descriptor sets on the device may use this mode or Off, but not any others. */
static MVKArgumentBufferMode pickArgumentBufferMode(MVKDevice* dev) {
	if (dev->getPhysicalDevice()->isUsingMetalArgumentBuffers()) {
		if (dev->getPhysicalDevice()->getMetalFeatures()->needsArgumentBufferEncoders)
			return MVKArgumentBufferMode::ArgEncoder;
		else
			return MVKArgumentBufferMode::Metal3;
	}
	return MVKArgumentBufferMode::Off;
}

/** Returns true if the device may disable argument buffers for non-push descriptor sets. */
static bool mayDisableArgumentBuffers(MVKDevice* dev) {
#if MVK_IOS || MVK_TVOS
	// iOS Tier 1 argument buffers do not support writable images.
	return dev->getPhysicalDevice()->getMetalFeatures()->argumentBuffersTier < MTLArgumentBuffersTier2;
#else
	return false;
#endif
}

/** Selects an argument buffer mode for the given device descriptor layout. */
static MVKArgumentBufferMode pickArgumentBufferMode(MVKDevice* dev, const VkDescriptorSetLayoutCreateInfo* pCreateInfo) {
	MVKArgumentBufferMode mode = pickArgumentBufferMode(dev);
	if (mode == MVKArgumentBufferMode::Off) // The following checks only switch argument buffers off, so we can skip them if they're already off.
		return mode;
	// Push descriptors are always binding-based
	if (mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT))
		return MVKArgumentBufferMode::Off;
	auto* metalFeatures = dev->getPhysicalDevice()->getMetalFeatures();
	bool useMac1ArgumentEncoders = dev->getPhysicalDevice()->isMacGPUFamily1() && metalFeatures->needsArgumentBufferEncoders;
	bool isIntelGPU = useMac1ArgumentEncoders && dev->getPhysicalDevice()->isIntelGPU();
	bool isNVIDIAGPU = useMac1ArgumentEncoders && dev->getPhysicalDevice()->isNVIDIAGPU();
	if (!metalFeatures->nativeTextureSwizzle || useMac1ArgumentEncoders) {
		for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
			const VkDescriptorSetLayoutBinding& bind = pCreateInfo->pBindings[i];
			if (bind.descriptorCount == 0)
				continue;
			if ((!metalFeatures->nativeTextureSwizzle &&
				 (bind.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
				  bind.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
				  bind.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)) ||
				(isIntelGPU && bind.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ||
				(isNVIDIAGPU && bind.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))
				return MVKArgumentBufferMode::Off;
		}
	}
#if MVK_IOS || MVK_TVOS
	// iOS Tier 1 argument buffers do not support writable images.
	if (dev->getPhysicalDevice()->getMetalFeatures()->argumentBuffersTier < MTLArgumentBuffersTier2) {
		for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
			const VkDescriptorSetLayoutBinding& bind = pCreateInfo->pBindings[i];
			if (bind.descriptorCount == 0)
				continue;
			if (bind.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || bind.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
				return MVKArgumentBufferMode::Off;
		}
	}
#endif
	return mode;
}

/** Binding metadata about immutable samplers and their Y'CbCr plane counts. */
class ImmutableSamplerPlaneInfo {
	/**
	 * Bit 0: set if non-Y'CbCr-conversion immutable samplers are present.
	 * Bits 1-30: maximum Y'CbCr plane count.
	 * Bit 31: if set, this is just asking for the maximum size, and the rest of the bits don't matter.
	 */
	uint32_t data;
public:
	/**
	 * Returns whether the descriptor has immutable samplers.
	 * Note that this will return false on MaxSize, while hasYCBCR will return true.
	 * (Use in situations where having an immutable sampler requires less space than not having one.)
	 */
	bool hasImmutableSamplers() const { return static_cast<int32_t>(data) > 0; }
	/** Returns whether the descriptor has Y'CbCr immutable samplers. */
	bool hasYCBCR() const { return data >> 1; }
	/** Returns whether the descriptor has non-Y'CbCr immutable samplers. */
	bool hasNonYCBCR() const { return data & 1; }
	bool isMaxSize() const { return static_cast<int32_t>(data) < 0; }
	/** Returns the number of planes.  If requesting MaxSize, returns an indefinitely large number. */
	uint32_t planeCount() { return data >> 1; }
	ImmutableSamplerPlaneInfo(): data(0) {}
	ImmutableSamplerPlaneInfo(MVKSampler* sampler) {
		if (sampler->isYCBCR())
			data = sampler->getPlaneCount() << 1;
		else
			data = 1;
		assert(planeCount() <= 3 && "Max plane count of any supported type is 3");
	}
	void add(ImmutableSamplerPlaneInfo other) {
		data = std::max(data & ~1u, other.data & ~1u) | ((data | other.data) & 1u);
	}
	/** Returns the worst case size, when the full details are unknown. */
	static ImmutableSamplerPlaneInfo MaxSize() {
		ImmutableSamplerPlaneInfo info;
		info.data = ~0u;
		return info;
	}
};

static ImmutableSamplerPlaneInfo getPlaneCount(const MVKDescriptorBinding& binding, MVKSampler*const* immutableSamplers) {
	ImmutableSamplerPlaneInfo info;
	if (binding.hasImmutableSamplers()) {
		for (MVKSampler* samp : MVKArrayRef(immutableSamplers + binding.immSamplerIndex, binding.descriptorCount))
			info.add(samp);
	}
	return info;
}

static MVKDescriptorResourceCount perDescriptorResourceCount(VkDescriptorType type, MVKDescriptorGPULayout argBufLayout, MVKArgumentBufferMode argBuf, MVKDevice* dev, ImmutableSamplerPlaneInfo planes) {
	MVKDescriptorResourceCount count = {};
	count.dynamicOffset = needsDynamicOffset(type);
	if (argBuf != MVKArgumentBufferMode::Off) {
		switch (argBufLayout) {
			case MVKDescriptorGPULayout::None:
				break;
			case MVKDescriptorGPULayout::Texture:
				count.texture = 1;
				break;
			case MVKDescriptorGPULayout::Sampler:
				count.sampler = 1;
				break;
			case MVKDescriptorGPULayout::Buffer:
			case MVKDescriptorGPULayout::BufferAuxSize:
			case MVKDescriptorGPULayout::AccelStruct:
			case MVKDescriptorGPULayout::InlineData:
			case MVKDescriptorGPULayout::OutlinedData:
				count.buffer = 1;
				break;
			case MVKDescriptorGPULayout::BufferSized:
				count.buffer = 2;
				break;
			case MVKDescriptorGPULayout::TexBufSoA:
				count.buffer = 1;
				count.texture = 1;
				break;
			case MVKDescriptorGPULayout::TexSampSoA:
				count.sampler = 1;
				count.texture = 1;
				break;
			case MVKDescriptorGPULayout::Tex2SampSoA:
				count.sampler = 1;
				count.texture = 2;
				break;
			case MVKDescriptorGPULayout::Tex3SampSoA:
				count.sampler = 1;
				count.texture = 3;
				break;
			case MVKDescriptorGPULayout::PlanarTex2SampSoA:
				count.sampler = 2;
				count.texture = 2;
				break;
			case MVKDescriptorGPULayout::PlanarTex3SampSoA:
				count.sampler = 3;
				count.texture = 3;
				break;
		}
	} else {
		uint32_t atomicBuffers = dev->getPhysicalDevice()->getMetalFeatures()->nativeTextureAtomics ? 0 : 1;
		switch (type) {
			case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
				count.sampler = 1;
				count.texture = std::max(1u, planes.planeCount());
				break;
			case VK_DESCRIPTOR_TYPE_SAMPLER:
				count.sampler = 1;
				break;
			case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
				count.texture = 1;
				break;
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
				count.texture = 1;
				count.buffer = atomicBuffers;
				break;
			case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
			case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:	// Consumes a [[buffer(n)]] slot when bound directly
				count.buffer = 1;
				break;
			default:
				assert(0);
				break;
		}
	}
	return count;
}

// Test knob, default off, read once per process: forces the legacy host-side
// set->cpuBuffer mirror on Metal 3 + MTLResidencySet to compare resolve counts and buffer elision.
static bool mvkDescTestForceMetal3CPUBuffer() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_DESC_TEST_FORCE_METAL3_CPU_BUFFER");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static MVKDescriptorCPULayout pickCPULayout(
  VkDescriptorType type,
  uint32_t count,
  MVKArgumentBufferMode argBuf,
  MVKDevice* dev,
  ImmutableSamplerPlaneInfo planes = ImmutableSamplerPlaneInfo::MaxSize(),
  bool retainCPUForGSDirectBind = false) {
	if (count == 0)
		return MVKDescriptorCPULayout::None;
	if (!retainCPUForGSDirectBind &&
	    argBuf == MVKArgumentBufferMode::Metal3 && dev->hasResidencySet() &&
	    !mayDisableArgumentBuffers(dev) && dev->getPhysicalDevice()->getMetalFeatures()->nativeTextureSwizzle &&
	    !mvkDescTestForceMetal3CPUBuffer())
		return MVKDescriptorCPULayout::None;
	bool nativeTAtomic = dev->getPhysicalDevice()->getMetalFeatures()->nativeTextureAtomics;
	bool nativeTextureSwizzle = dev->getPhysicalDevice()->getMetalFeatures()->nativeTextureSwizzle;
	switch (type) {
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			// Multiplanar images are for ycbcr, which requires a swizzle of IDENTITY, so we don't need to store it.
			// Immutable samplers are accessible from the layout so they also don't need to be stored.
			if (!nativeTextureSwizzle && !planes.hasYCBCR())
				return planes.hasImmutableSamplers() ? MVKDescriptorCPULayout::OneIDMeta : MVKDescriptorCPULayout::TwoIDMeta;
			if (planes.planeCount() > 2)
				return MVKDescriptorCPULayout::TwoIDMeta;
			if (planes.planeCount() == 1 || planes.hasNonYCBCR())
				return MVKDescriptorCPULayout::OneID;
			return MVKDescriptorCPULayout::OneIDMeta;
		case VK_DESCRIPTOR_TYPE_SAMPLER:                return planes.hasImmutableSamplers() ? MVKDescriptorCPULayout::None : MVKDescriptorCPULayout::OneID;
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:          return nativeTextureSwizzle ? MVKDescriptorCPULayout::OneID : MVKDescriptorCPULayout::OneIDMeta;
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:          return nativeTAtomic ? MVKDescriptorCPULayout::OneID : MVKDescriptorCPULayout::TwoID2Meta;
		// ⚠ : back to the plain 8-byte descriptor. grew this to a meta word because a
		// texel buffer carried a residual texel offset and, with argument buffers OFF, the CPU
		// descriptor was the only place to put it.  The residual is gone.
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:   return MVKDescriptorCPULayout::OneID;
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:   return nativeTAtomic ? MVKDescriptorCPULayout::OneID : MVKDescriptorCPULayout::TwoID2Meta;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:         return MVKDescriptorCPULayout::OneID2Meta;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:         return MVKDescriptorCPULayout::OneID2Meta;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return MVKDescriptorCPULayout::OneID2Meta;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return MVKDescriptorCPULayout::OneID2Meta;
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:       return MVKDescriptorCPULayout::OneID;
		case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:   return (argBuf == MVKArgumentBufferMode::Off || retainCPUForGSDirectBind) ? MVKDescriptorCPULayout::InlineData : MVKDescriptorCPULayout::None;
		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: return MVKDescriptorCPULayout::OneID;
		default:                                        return MVKDescriptorCPULayout::None;
	}
}

static MVKDescriptorGPULayout pickGPULayout(
  VkDescriptorType type,
  uint32_t count,
  MVKArgumentBufferMode argBuf,
  MVKDevice* dev,
  bool selfContained = false,
  ImmutableSamplerPlaneInfo planes = ImmutableSamplerPlaneInfo::MaxSize()) {
	if (argBuf == MVKArgumentBufferMode::Off || count == 0)
		return MVKDescriptorGPULayout::None;
	bool nativeTAtomic = dev->getPhysicalDevice()->getMetalFeatures()->nativeTextureAtomics;
	MVKDescriptorGPULayout storageImg = nativeTAtomic ? MVKDescriptorGPULayout::Texture : MVKDescriptorGPULayout::TexBufSoA;
	switch (type) {
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			if (planes.planeCount() > 2) {
				if (selfContained)
					return MVKDescriptorGPULayout::PlanarTex3SampSoA;
				return MVKDescriptorGPULayout::Tex3SampSoA;
			}
			if (planes.planeCount() == 2) {
				if (selfContained)
					return MVKDescriptorGPULayout::PlanarTex2SampSoA;
				return MVKDescriptorGPULayout::Tex2SampSoA;
			}
			return MVKDescriptorGPULayout::TexSampSoA;
		case VK_DESCRIPTOR_TYPE_SAMPLER:                return MVKDescriptorGPULayout::Sampler;
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:          return MVKDescriptorGPULayout::Texture;
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:          return storageImg;
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:   return MVKDescriptorGPULayout::Texture;
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:   return storageImg;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			if (selfContained)
				return MVKDescriptorGPULayout::BufferSized;
			return MVKDescriptorGPULayout::BufferAuxSize;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
			if (selfContained)
				return MVKDescriptorGPULayout::BufferSized;
			return MVKDescriptorGPULayout::BufferAuxSize;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return MVKDescriptorGPULayout::BufferAuxSize;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return MVKDescriptorGPULayout::BufferAuxSize;
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:       return MVKDescriptorGPULayout::Texture;
		case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
			if (selfContained)
				return MVKDescriptorGPULayout::InlineData;
			return MVKDescriptorGPULayout::OutlinedData;
		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: return MVKDescriptorGPULayout::AccelStruct;
		default:                                        return MVKDescriptorGPULayout::None;
	}
}

static MTLArgumentAccess getBindingAccess(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
			return MTLArgumentAccessReadWrite;
		default:
			return MTLArgumentAccessReadOnly;
	}
}

static int bindingCompare(const void* a, const void* b) {
	const MVKDescriptorBinding* bindA = static_cast<const MVKDescriptorBinding*>(a);
	const MVKDescriptorBinding* bindB = static_cast<const MVKDescriptorBinding*>(b);
	if (bindA->binding < bindB->binding)
		return -1;
	if (bindA->binding > bindB->binding)
		return 1;
	if (bindA->stageFlags < bindB->stageFlags)
		return -1;
	if (bindA->stageFlags > bindB->stageFlags)
		return 1;
	return 0;
}

// Find and return an array of binding flags from the pNext chain of pCreateInfo,
// or return nullptr if the chain does not include binding flags.
static const VkDescriptorBindingFlags* getBindingFlags(const VkDescriptorSetLayoutCreateInfo* pCreateInfo) {
	auto* info = mvkFindStructInChain<VkDescriptorSetLayoutBindingFlagsCreateInfo>(pCreateInfo, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
	return info && info->bindingCount ? info->pBindingFlags : nullptr;
}

static MTLArgumentDescriptor* argumentDescriptor(NSUInteger index, MTLArgumentAccess access, MTLDataType type, NSUInteger arrayLength = 0) {
	MTLArgumentDescriptor* desc = [MTLArgumentDescriptor argumentDescriptor];
	[desc setIndex:index];
	[desc setAccess:access];
	[desc setDataType:type];
	[desc setArrayLength:arrayLength];
	if (type == MTLDataTypeTexture)
		[desc setTextureType:MTLTextureType2D];
	return desc;
}

static id<MTLArgumentEncoder> createArgumentEncoder(MVKArrayRef<const MVKDescriptorBinding> bindings, MVKDevice* device, bool needsAuxBuffer, uint32_t variableCount) {
	assert(bindings.size() > 0);
	@autoreleasepool {
		NSMutableArray<MTLArgumentDescriptor*>* list = [NSMutableArray array];
		if (needsAuxBuffer)
			[list addObject:argumentDescriptor(0, MTLArgumentAccessReadOnly, MTLDataTypePointer)];
		for (const auto& binding : bindings) {
			MVKDescriptorGPULayout layout = binding.gpuLayout;
			MTLArgumentAccess access = getBindingAccess(binding.descriptorType);
			uint32_t count = binding.descriptorCount;
			uint32_t index = binding.argBufID;
			if (binding.flags & MVK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
				count = variableCount;
			switch (layout) {
				case MVKDescriptorGPULayout::Sampler:
				case MVKDescriptorGPULayout::Buffer:
				case MVKDescriptorGPULayout::Texture:
				case MVKDescriptorGPULayout::BufferAuxSize: {
					MTLDataType type = layout == MVKDescriptorGPULayout::Sampler ? MTLDataTypeSampler :
					                   layout == MVKDescriptorGPULayout::Texture ? MTLDataTypeTexture :
					                                                               MTLDataTypePointer;
					[list addObject:argumentDescriptor(index, access, type, count)];
					break;
				}

				// inline-header layout: an AccelStruct slot holds the structure's
				// Vulkan device address, a ulong — the converter declares the member as `ulong`
				// and derives the Metal structure from the header word behind it.
				case MVKDescriptorGPULayout::AccelStruct:
					[list addObject:argumentDescriptor(index, access, MTLDataTypeULong, count)];
					break;

				case MVKDescriptorGPULayout::OutlinedData:
					[list addObject:argumentDescriptor(index, access, MTLDataTypePointer)];
					break;

				case MVKDescriptorGPULayout::InlineData:
					[list addObject:argumentDescriptor(index, access, MTLDataTypeUInt, count / 4)];
					break;

				case MVKDescriptorGPULayout::Tex3SampSoA:
					[list addObject:argumentDescriptor(index, access, MTLDataTypeTexture, count)];
					index += count;
					[[fallthrough]];
				case MVKDescriptorGPULayout::Tex2SampSoA:
					[list addObject:argumentDescriptor(index, access, MTLDataTypeTexture, count)];
					index += count;
					[[fallthrough]];
				case MVKDescriptorGPULayout::TexBufSoA:
				case MVKDescriptorGPULayout::TexSampSoA: {
					MTLDataType last = layout == MVKDescriptorGPULayout::TexBufSoA ? MTLDataTypePointer : MTLDataTypeSampler;
					[list addObject:argumentDescriptor(index,         access, MTLDataTypeTexture, count)];
					[list addObject:argumentDescriptor(index + count, access, last,               count)];
					break;
				}

				case MVKDescriptorGPULayout::BufferSized:
				case MVKDescriptorGPULayout::PlanarTex2SampSoA:
				case MVKDescriptorGPULayout::PlanarTex3SampSoA:
					assert(0);
					break;

				case MVKDescriptorGPULayout::None:
					break;
			}
		}
		return [device->getPhysicalDevice()->getMTLDevice() newArgumentEncoderWithArguments:list];
	}
}

// ⚠ `base` MUST be 8-aligned. The metadata array's element is the 8-byte
// `MVKDescriptorGPUMeta` record, which the shader reads as `uint2` — an 8-byte-aligned MSL vector
// load.  The callers align it; this asserts it, because a misaligned `uint2` load is undefined
// rather than slow and would be invisible in a review.
static uint64_t writeAuxOffsetsU64(uint32_t* write, uint32_t numAuxOffsets, MVKArrayRef<const MVKDescriptorBinding> bindings, uint64_t base, uint64_t auxSize, bool& overflowed) {
	assert((base % alignof(uint64_t)) == 0 && "the spvDescMeta array must be 8-byte aligned");
	const uint64_t maxU32 = std::numeric_limits<uint32_t>::max();
	// the array end of the aux-index bound. `write` has `numAuxOffsets` slots, the count the
	// layout pass summed with the same numAuxOffsetsFor() that assigned every auxIndex, so the two
	// disagree only through a defect — the legacy path did, and its wild store here left no diagnostic at
	// all.  The layout pass refuses such a layout (the other end); this keeps the store itself from
	// landing while that refusal is still on its way back to the caller.
	auto put = [&](uint32_t idx, uint64_t v) {
		if (v > maxU32) { overflowed = true; return; }
		if (idx < numAuxOffsets) { write[idx] = static_cast<uint32_t>(v); return; }
		assert(!"Descriptor layout aux index past aux array");
	};
	uint64_t end = mvkAddCheckedU64(base, auxSize, overflowed);
	uint64_t sizeBufIdx = 1; // First is taken by the pointer to the size buf itself
	for (auto& binding : bindings) {
		auto layout = binding.gpuLayout;
		// a texel-buffer binding's record sits at its TEXTURE resource index, which is
		// `sizeBufIdx` here (a TexBufSoA binding lays its textures out first, its atomic buffers
		// after, so the texture sub-array starts at the binding's base index either way).
		// Widens the same rule from texel buffers to every image class that carries a null
		// bit.  ⚠ : the test is the binding's HAS_IMAGE_META flag, which the layout pass sets
		// from the layout pass.  It used to be `auxIndex != ~0u`, which is not a test for
		// an aux slot at all — `auxIndex` shared storage with `immSamplerIndex`, so every
		// immutable-sampler binding took this branch and wrote past the aux array.
		if (needsAuxOffset(layout)) {
			const uint64_t recOff = mvkAddCheckedU64(base, mvkMulCheckedU64(sizeBufIdx, sizeof(MVKDescriptorGPUMeta), overflowed), overflowed);
			switch (layout) {
				case MVKDescriptorGPULayout::BufferAuxSize:
					put(binding.auxIndex, recOff);
					break;
				case MVKDescriptorGPULayout::OutlinedData:
					// an inline uniform block with a metadata record claims TWO slots —
					// [auxIndex] the offset of its DATA, [auxIndex + 1] the offset of its
					// `spvDescMeta` record, at the same argument-buffer resource index every other
					// class's record sits at.  The flag, not `numAuxOffsets`, says whether the
					// second slot exists, so the two halves can never disagree.
					if (binding.hasIUBMeta())
						put(binding.auxIndex + 1, recOff);
					end = mvkAlignCheckedU64(end, 16, overflowed);
					put(binding.auxIndex, end);
					end = mvkAddCheckedU64(end, binding.descriptorCount, overflowed);
					break;
				default:
					assert(0);
			}
		}
		const uint64_t count = mvkMulCheckedU64(descriptorGPUBindingCount(layout), binding.descriptorCount, overflowed);
		sizeBufIdx = mvkAddCheckedU64(sizeBufIdx, (binding.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) ? 1ull : count, overflowed);
	}
	if (end > maxU32) { overflowed = true; }
	return end;
}

void MVKDescriptorBinding::populate(const VkDescriptorSetLayoutBinding& vk) {
	binding = vk.binding;
	descriptorType = vk.descriptorType;
	descriptorCount = vk.descriptorCount;
	stageFlags = vk.stageFlags;
	flags = canUseImmutableSamplers(descriptorType) && vk.pImmutableSamplers ? MVK_DESCRIPTOR_BINDING_USES_IMMUTABLE_SAMPLERS_BIT : 0;
	// both indices start invalid. They used to be one union member, so writing either one
	// initialised the other; now that they are separate, a binding the layout pass short-circuits
	// (descriptorCount == 0) would otherwise leave the one it does not write uninitialised.
	auxIndex = ~0u;
	immSamplerIndex = ~0u;
}

#pragma mark - MVKDescriptorSetLayout

static std::atomic<uint32_t> sActiveMetalFXInteropLayoutCount{0};

MVKDescriptorSetLayout::MVKDescriptorSetLayout(MVKDevice* device): MVKVulkanAPIDeviceObject(device) {}

MVKDescriptorSetLayout::~MVKDescriptorSetLayout() {
	if (_embeddedSamplerIndex != ~0u) {
		_device->detachEmbeddedSamplerSlice(_embeddedSamplerIndex);
		_embeddedSamplerIndex = ~0u;
	}
	if (isMetalFXInteropLayout()) {
		sActiveMetalFXInteropLayoutCount.fetch_sub(1u, std::memory_order_acq_rel);
	}
	if (MVKDescriptorSetLayout* twin = _argBufTwin.load(std::memory_order_acquire)) {
		twin->destroy();
	}
}

MVKDescriptorSetLayout* MVKDescriptorSetLayout::Create(MVKDevice* device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo) {
	return CreateImpl(device, pCreateInfo, false);
}

static MVKDescriptorSetLayout* createRefusedDescriptorSetLayout(MVKDevice* device, VkResult err = VK_ERROR_UNKNOWN) {
	VkDescriptorSetLayoutCreateInfo emptyInfo = {
		VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		nullptr,
		0,
		0,
		nullptr
	};
	MVKDescriptorSetLayout* errRet = MVKDescriptorSetLayout::Create(device, &emptyInfo);
	if (errRet) {
		errRet->setConfigurationResult(err);
	}
	return errRet;
}

MVKDescriptorSetLayout* MVKDescriptorSetLayout::CreateImpl(MVKDevice* device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo, bool isPushArgBufTwin) {
	using Constructor = MVKInlineObjectConstructor<MVKDescriptorSetLayout>;
	const VkDescriptorBindingFlags* flagList = getBindingFlags(pCreateInfo);
	const bool isDescriptorBuffer = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);
	const bool isPush = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
	const bool isEmbeddedImmutableSamplers = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT);
	const uint64_t maxU32 = std::numeric_limits<uint32_t>::max();
	uint32_t numBindings = pCreateInfo->bindingCount;
	uint64_t numImmutableSamplersU64 = 0;
	uint64_t numAuxOffsetsU64 = 0;
	bool pass1Overflow = false;
	const VkDescriptorSetLayoutBinding* variableDesc = nullptr;
	bool needsSizeBuf = false;
	bool hasAnyBindings = false;

	if (isEmbeddedImmutableSamplers) {
		if (!isDescriptorBuffer) {
			device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT requires VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT (VUID-VkDescriptorSetLayoutCreateInfo-flags-08001).");
			return createRefusedDescriptorSetLayout(device);
		}
		if (isPush) {
			device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT cannot be combined with VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT.");
			return createRefusedDescriptorSetLayout(device);
		}
		if (!device->hasEnabledDescriptorBuffers()) {
			device->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT requires descriptorBuffer feature enabled on the device.");
			return createRefusedDescriptorSetLayout(device, VK_ERROR_FEATURE_NOT_PRESENT);
		}
		for (uint32_t i = 0; i < numBindings; i++) {
			const VkDescriptorSetLayoutBinding& bind = pCreateInfo->pBindings[i];
			if (bind.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) {
				device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT requires all bindings to have descriptorType VK_DESCRIPTOR_TYPE_SAMPLER (VUID-VkDescriptorSetLayoutBinding-flags-08005).");
				return createRefusedDescriptorSetLayout(device);
			}
			if (bind.descriptorCount > 1u) {
				device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT requires descriptorCount <= 1 on all bindings (VUID-VkDescriptorSetLayoutBinding-flags-08006).");
				return createRefusedDescriptorSetLayout(device);
			}
			if (bind.descriptorCount == 1u && (!bind.pImmutableSamplers || bind.pImmutableSamplers[0] == VK_NULL_HANDLE)) {
				device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT requires a valid immutable sampler for every binding with descriptorCount == 1 (VUID-VkDescriptorSetLayoutBinding-flags-08007).");
				return createRefusedDescriptorSetLayout(device);
			}
			if (flagList && mvkIsAnyFlagEnabled(flagList[i], VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
				device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT cannot use VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT.");
				return createRefusedDescriptorSetLayout(device);
			}
		}
	}

	if (isDescriptorBuffer) {
		// Defensive VUID-08002 / VUID-08003 rejection.
		if (mvkIsAnyFlagEnabled(pCreateInfo->flags,
		                        VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
		                        VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT)) {
			device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT cannot be combined with UPDATE_AFTER_BIND_POOL_BIT or HOST_ONLY_POOL_BIT_EXT.");
			return createRefusedDescriptorSetLayout(device);
		}
		for (uint32_t i = 0; i < numBindings; i++) {
			const VkDescriptorSetLayoutBinding& bind = pCreateInfo->pBindings[i];
			if (bind.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
			    bind.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
				device->reportError(VK_ERROR_UNKNOWN, "vkCreateDescriptorSetLayout(): dynamic buffer descriptors cannot be used with VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT (VUID-VkDescriptorSetLayoutCreateInfo-flags-08000).");
				return createRefusedDescriptorSetLayout(device);
			}
			if (bind.descriptorCount == 0) { continue; }
			switch (bind.descriptorType) {
				case VK_DESCRIPTOR_TYPE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
					if (bind.pImmutableSamplers) {
						for (uint32_t sIdx = 0; sIdx < bind.descriptorCount; sIdx++) {
							MVKSampler* immSamp = reinterpret_cast<MVKSampler*>(bind.pImmutableSamplers[sIdx]);
							if (device->usesSamplerReductionLowering() && immSamp &&
								immSamp->getSamplerRecord().loweringMask(false, true) != 0u) {
								device->reportError(VK_ERROR_UNKNOWN,
													"vkCreateDescriptorSetLayout(): %s layout embeds an immutable min/max reduction sampler, which requires shader emulation on %s and cannot be encoded into 8-byte descriptor buffer descriptors.",
													VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
													device->getPhysicalDevice()->getMTLDevice().name.UTF8String);
								return createRefusedDescriptorSetLayout(device);
							}
						}
					}
					break;
				default:
					break;
			}
		}
	}

	MVKArgumentBufferMode argBufMode = (isDescriptorBuffer && !isPush) ? MVKArgumentBufferMode::Metal3 : pickArgumentBufferMode(device, pCreateInfo);
	// whether texel-buffer descriptors carry a `spvDescMeta` record (their residual texel
	// offset). One device-level predicate, the same one that decides the advertised properties and
	// the MSL option the pipelines compile with.
	const bool iubMeta   = device->usesInlineUniformBlockMeta();	//

	for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
		const VkDescriptorSetLayoutBinding& bind = pCreateInfo->pBindings[i];
		if (canUseImmutableSamplers(bind.descriptorType) && bind.pImmutableSamplers)
			numImmutableSamplersU64 = mvkAddCheckedU64(numImmutableSamplersU64, bind.descriptorCount, pass1Overflow);
		auto layout = pickGPULayout(bind.descriptorType, bind.descriptorCount, argBufMode, device, isDescriptorBuffer);
		if (!isDescriptorBuffer) {
			// an inline uniform block with a record claims TWO slots; every other binding one.
			numAuxOffsetsU64 = mvkAddCheckedU64(numAuxOffsetsU64, numAuxOffsetsFor(layout, bind.descriptorType, iubMeta), pass1Overflow);
			needsSizeBuf |= needsAuxBuf(layout, bind.descriptorType, iubMeta);
		}
		if (bind.descriptorCount > 0) {
			if (flagList && mvkIsAnyFlagEnabled(flagList[i], VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
				variableDesc = &bind;
			hasAnyBindings = true;
		}
	}

	// guard immutable-sampler & aux-offset array allocations before Constructor::Create
	// so huge descriptorCounts cannot wrap uint32_t and under-allocate inline arrays.
	const uint64_t immSamplerBytes = mvkMulCheckedU64(numImmutableSamplersU64, sizeof(MVKSampler*), pass1Overflow);
	const uint64_t auxOffsetBytes  = mvkMulCheckedU64(numAuxOffsetsU64, sizeof(uint32_t), pass1Overflow);
	if (pass1Overflow || numImmutableSamplersU64 > maxU32 || numAuxOffsetsU64 > maxU32 ||
		immSamplerBytes > maxU32 || auxOffsetBytes > maxU32) {
		return createRefusedDescriptorSetLayout(device, VK_ERROR_OUT_OF_HOST_MEMORY);
	}
	const uint32_t numImmutableSamplers = static_cast<uint32_t>(numImmutableSamplersU64);
	const uint32_t numAuxOffsets = static_cast<uint32_t>(numAuxOffsetsU64);

	if (!hasAnyBindings && !isDescriptorBuffer)
		argBufMode = MVKArgumentBufferMode::Off; // Metal doesn't like argument encoders with no elements
	if (isDescriptorBuffer)
		assert(argBufMode == MVKArgumentBufferMode::Metal3 || isPush);

	bool isVariable = variableDesc && pickGPULayout(variableDesc->descriptorType, 1, argBufMode, device, isDescriptorBuffer) != MVKDescriptorGPULayout::OutlinedData;
	void* auxOffsets;

	MVKDescriptorSetLayout* ret = Constructor::Create(
		std::tuple {
			Constructor::Init(&MVKDescriptorSetLayout::_mtlArgumentEncoder, argBufMode == MVKArgumentBufferMode::ArgEncoder && !isVariable),
			Constructor::Init(&MVKDescriptorSetLayout::_mtlArgumentEncoderVariable, argBufMode == MVKArgumentBufferMode::ArgEncoder && isVariable),
			Constructor::Uninit(&MVKDescriptorSetLayout::_bindings, numBindings),
			Constructor::Uninit(&MVKDescriptorSetLayout::_immutableSamplers, numImmutableSamplers),
			Constructor::Allocate(&auxOffsets, isVariable ? 0 : numAuxOffsets * sizeof(uint32_t), alignof(uint32_t)),
		},
		device
	);

	ret->_auxOffsets = static_cast<uint32_t*>(auxOffsets);
	ret->_numAuxOffsets = numAuxOffsets;
	ret->_argBufMode = argBufMode;
	ret->_flags |= MVKFlagList<Flag>(Flag::IsPushDescriptorSetLayout, isPush);
	ret->_flags |= MVKFlagList<Flag>(Flag::IsVariable,                isVariable);
	ret->_flags |= MVKFlagList<Flag>(Flag::IsDescriptorBuffer,        isDescriptorBuffer);
	ret->_flags |= MVKFlagList<Flag>(Flag::IsEmbeddedImmutableSamplers, isEmbeddedImmutableSamplers);


	bool hasAccelStruct = false;
	bool hasIOSurfCandidates = false;
	bool hasUpdateAfterBind = false;
	bool hasAnyGeometryStageBinding = false;
	bool hasDynamicLifetimeFlags = device->getMVKConfig().liveCheckAllResources;
	bool hasVariableBinding = false;
	uint64_t gsBufSlots = 0, gsTexSlots = 0, gsSampSlots = 0, maxGSInlineBytes = 0;
	const bool nativeTexAtomics = device->getPhysicalDevice()->getMetalFeatures()->nativeTextureAtomics;
	for (uint32_t i = 0; i < numBindings; i++) {
		ret->_bindings[i].populate(pCreateInfo->pBindings[i]);
		if (flagList) {
			ret->_bindings[i].flags |= flagList[i] & MVK_DESCRIPTOR_BINDING_ALL_VULKAN_FLAG_BITS;
			if (mvkIsAnyFlagEnabled(flagList[i], VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)) {
				hasUpdateAfterBind = true;
			}
			if (mvkIsAnyFlagEnabled(flagList[i],
			                        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
			                        VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
			                        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT)) {
				hasDynamicLifetimeFlags = true;
			}
			if (mvkIsAnyFlagEnabled(flagList[i], VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
				hasVariableBinding = true;
			}
		}
		if (pCreateInfo->pBindings[i].descriptorCount) {
			const uint64_t cnt = pCreateInfo->pBindings[i].descriptorCount;
			if (mvkIsAnyFlagEnabled(pCreateInfo->pBindings[i].stageFlags, VK_SHADER_STAGE_GEOMETRY_BIT)) {
				hasAnyGeometryStageBinding = true;
				switch (pCreateInfo->pBindings[i].descriptorType) {
					case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
					case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
					case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
					case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
					case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
						gsBufSlots += cnt;
						break;
					case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
						gsBufSlots += 1u;
						maxGSInlineBytes = std::max<uint64_t>(maxGSInlineBytes, cnt);
						break;
					case VK_DESCRIPTOR_TYPE_SAMPLER:
						gsSampSlots += cnt;
						break;
					case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
					case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
					case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
						gsTexSlots += cnt;
						break;
					case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
					case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
						gsTexSlots += cnt;
						if (!nativeTexAtomics) { gsBufSlots += cnt; }
						break;
					case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
						uint64_t planes = 1u;
						if (pCreateInfo->pBindings[i].pImmutableSamplers) {
							for (uint32_t sIdx = 0; sIdx < pCreateInfo->pBindings[i].descriptorCount; sIdx++) {
								MVKSampler* immS = reinterpret_cast<MVKSampler*>(pCreateInfo->pBindings[i].pImmutableSamplers[sIdx]);
								if (immS) { planes = std::max<uint64_t>(planes, immS->getPlaneCount()); }
							}
						}
						gsTexSlots += cnt * planes;
						gsSampSlots += cnt;
						break;
					}
					default:
						gsBufSlots += cnt;
						gsTexSlots += cnt;
						gsSampSlots += cnt;
						break;
				}
			}
			switch (pCreateInfo->pBindings[i].descriptorType) {
				case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
					hasAccelStruct = true;
					break;
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
					hasIOSurfCandidates = true;
					break;
				default:
					break;
			}
		}
	}
	const auto* gsMtlFeats = device->getPhysicalDevice()->getMetalFeatures();
	const bool fitsGSDirectBindCaps =
		gsBufSlots <= kMVKMaxBufferCount &&
		gsTexSlots <= std::min<uint32_t>(gsMtlFeats->maxPerStageTextureCount, kMVKMaxTextureCount) &&
		gsSampSlots <= std::min<uint32_t>(gsMtlFeats->maxPerStageSamplerCount, kMVKMaxSamplerCount) &&
		maxGSInlineBytes <= 4096u;
	const bool hasGeometryDirectBind =
		!isPushArgBufTwin &&
		!isDescriptorBuffer &&
		!mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT) &&
		argBufMode == MVKArgumentBufferMode::Metal3 &&
		ret->getEnabledFeatures().geometryShader &&
		hasAnyGeometryStageBinding &&
		fitsGSDirectBindCaps &&
		!hasDynamicLifetimeFlags &&
		!hasVariableBinding &&
		!mvkIsAnyFlagEnabled(pCreateInfo->flags,
		                     VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
		                     VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT) &&
		!mvkGSTestDisableDirectBind();
	// sets of this layout pre-fill their acceleration-structure slots (initDescriptorSet).
	ret->_flags |= MVKFlagList<Flag>(Flag::HasAccelStruct, hasAccelStruct);
	ret->_flags |= MVKFlagList<Flag>(Flag::HasIOSurfaceCandidateBindings, hasIOSurfCandidates);
	ret->_flags |= MVKFlagList<Flag>(Flag::HasUpdateAfterBindBindings, hasUpdateAfterBind);
	ret->_flags |= MVKFlagList<Flag>(Flag::HasGeometryDirectBindBindings, hasGeometryDirectBind);

	qsort(ret->_bindings.data(), ret->_bindings.size(), sizeof(_bindings[0]), bindingCompare);

	if (device->getMVKConfig().metalFXUpscaleEnabled &&
	    !isPush && !isPushArgBufTwin &&
	    pCreateInfo->flags == 0 &&
	    numImmutableSamplers == 0u &&
	    !hasUpdateAfterBind && !hasVariableBinding &&
	    numBindings == 3u) {
		const auto& b0 = ret->_bindings[0];
		const auto& b1 = ret->_bindings[1];
		const auto& b2 = ret->_bindings[2];
		const bool noBindingFlags =
			((b0.flags | b1.flags | b2.flags) & MVK_DESCRIPTOR_BINDING_ALL_VULKAN_FLAG_BITS) == 0u;
		if (noBindingFlags &&
		    b0.binding == MVK_METALFX_BINDING_UNIFORM &&
		    b0.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
		    b0.descriptorCount == 1u &&
		    b0.stageFlags == VK_SHADER_STAGE_COMPUTE_BIT &&
		    b1.binding == MVK_METALFX_BINDING_SAMPLED &&
		    b1.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
		    b1.descriptorCount == MVK_METALFX_SLOT_COUNT &&
		    b1.stageFlags == VK_SHADER_STAGE_COMPUTE_BIT &&
		    b2.binding == MVK_METALFX_BINDING_STORAGE &&
		    b2.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
		    b2.descriptorCount == MVK_METALFX_SLOT_COUNT &&
		    b2.stageFlags == VK_SHADER_STAGE_COMPUTE_BIT) {
			ret->_flags.add(Flag::IsMetalFXInteropLayout);
			sActiveMetalFXInteropLayoutCount.fetch_add(1u, std::memory_order_release);
		}
	}

	// Gather immutable samplers
	if (numImmutableSamplers) {
		uint32_t write = 0;
		for (auto& binding : ret->_bindings) {
			if (!binding.hasImmutableSamplers())
				continue;
			const VkDescriptorSetLayoutBinding* src = pCreateInfo->pBindings;
			while (src->binding != binding.binding || src->stageFlags != binding.stageFlags)
				src++;
			binding.immSamplerIndex = write;
			mvkCopy(&ret->_immutableSamplers[write], reinterpret_cast<MVKSampler*const*>(src->pImmutableSamplers), src->descriptorCount);
			write += src->descriptorCount;
		}
		assert(write == numImmutableSamplers && "Copied all immutable samplers");
	}

	for (ret->_numLinearBindings = 0; ret->_numLinearBindings < numBindings; ret->_numLinearBindings++) {
		if (ret->_bindings[ret->_numLinearBindings].binding != ret->_numLinearBindings)
			break;
	}

	// Initialize binding layouts (checked 64-bit accumulators to prevent 32-bit wrap
	// in ABI-pinned MVKDescriptorBinding/MVKDescriptorSet offsets and getDescriptorBufferSize()).
	uint64_t gpuOffset = 0;
	uint64_t bindingCount = 0;
	uint64_t cpuOffset = 0;
	uint32_t auxOffset = 0;
	uint32_t cpuAlign = 1;
	uint32_t gpuAlign = 1;
	uint64_t sizeBufSize = 0;
	uint64_t dynamicOffsetCount64 = 0;
	uint64_t stageBufCnt[kMVKShaderStageCount] = {};
	uint64_t stageTexCnt[kMVKShaderStageCount] = {};
	uint64_t stageSampCnt[kMVKShaderStageCount] = {};
	uint64_t stageDynCnt[kMVKShaderStageCount] = {};
	bool layoutOverflow = false;
	bool hasOutlinedData = false;
	uint64_t fixedOutlinedBytes64 = 0;
	if (needsSizeBuf && argBufMode != MVKArgumentBufferMode::Off) {
		gpuOffset += descriptorGPUSizeMetal3(MVKDescriptorGPULayout::Buffer);
		bindingCount += 1;
	}
	bool auxOverflowPlanted = false;	// Diagnostic toggle; see the loop body
	for (auto& binding : ret->_bindings) {
		ImmutableSamplerPlaneInfo planes = getPlaneCount(binding, ret->_immutableSamplers.data());
		MVKDescriptorCPULayout cpu = pickCPULayout(binding.descriptorType, binding.descriptorCount, argBufMode, device, planes, hasGeometryDirectBind);
		MVKDescriptorGPULayout gpu = pickGPULayout(binding.descriptorType, binding.descriptorCount, argBufMode, device, isDescriptorBuffer, planes);
		binding.perDescriptorResourceCount = perDescriptorResourceCount(binding.descriptorType, gpu, argBufMode, device, planes);
		binding.cpuLayout = cpu;
		binding.gpuLayout = gpu;
		if (!binding.descriptorCount) {
			// Write some invalid offsets to make it more noticeable if we try to use this
			binding.cpuOffset = ~0u;
			binding.gpuOffset = ~0u;
			binding.auxIndex = ~0u;
			continue;
		}
		const uint64_t bindDescCnt = binding.getDescriptorCount(binding.descriptorCount);
		const uint64_t bindBufCnt  = mvkMulCheckedU64(binding.perDescriptorResourceCount.buffer, bindDescCnt, layoutOverflow);
		const uint64_t bindTexCnt  = mvkMulCheckedU64(binding.perDescriptorResourceCount.texture, bindDescCnt, layoutOverflow);
		const uint64_t bindSampCnt = mvkMulCheckedU64(binding.perDescriptorResourceCount.sampler, bindDescCnt, layoutOverflow);
		const uint64_t bindDynCnt  = mvkMulCheckedU64(binding.perDescriptorResourceCount.dynamicOffset, bindDescCnt, layoutOverflow);
		if (bindBufCnt > maxU32 || bindTexCnt > maxU32 || bindSampCnt > maxU32 || bindDynCnt > maxU32) {
			layoutOverflow = true;
		}
		MVKShaderStageResourceBinding resourceCount = layoutOverflow ? MVKShaderStageResourceBinding{} : binding.totalResourceCount();
		for (uint32_t i = 0; i < kMVKShaderStageCount; i++) {
			auto stage = static_cast<MVKShaderStage>(i);
			// Use the stage-mask form so a mesh-only or task-only binding is counted on the
			// slot that executes it (Geometry / Vertex). With the single-bit form its resources
			// and stride.dynamicOffsetBufferIndex remained 0, silently discarding dynamic offsets.
			if (mvkIsAnyFlagEnabled(binding.stageFlags, mvkVkShaderStageFlagsFromMVKShaderStage(stage))) {
				stageBufCnt[i]  = mvkAddCheckedU64(stageBufCnt[i], bindBufCnt, layoutOverflow);
				stageTexCnt[i]  = mvkAddCheckedU64(stageTexCnt[i], bindTexCnt, layoutOverflow);
				stageSampCnt[i] = mvkAddCheckedU64(stageSampCnt[i], bindSampCnt, layoutOverflow);
				stageDynCnt[i]  = mvkAddCheckedU64(stageDynCnt[i], bindDynCnt, layoutOverflow);
				if (stageBufCnt[i] > maxU32 || stageTexCnt[i] > maxU32 || stageSampCnt[i] > maxU32 || stageDynCnt[i] > maxU32) {
					layoutOverflow = true;
				}
				if (!layoutOverflow) {
					ret->_totalResourceCount.stages[stage] += resourceCount;
				}
			}
		}
		if (!binding.isVariable()) {
			dynamicOffsetCount64 = mvkAddCheckedU64(dynamicOffsetCount64, bindDynCnt, layoutOverflow);
			if (dynamicOffsetCount64 > maxU32) { layoutOverflow = true; }
		}
		hasOutlinedData |= gpu == MVKDescriptorGPULayout::OutlinedData;
		if (gpu == MVKDescriptorGPULayout::OutlinedData && !binding.isVariable()) {
			fixedOutlinedBytes64 = mvkAddCheckedU64(mvkAlignCheckedU64(fixedOutlinedBytes64, 16, layoutOverflow), binding.descriptorCount, layoutOverflow);
		}
		cpuOffset = mvkAlignCheckedU64(cpuOffset, descriptorCPUAlign(cpu), layoutOverflow);
		cpuAlign = std::max(cpuAlign, descriptorCPUAlign(cpu));
		if (argBufMode != MVKArgumentBufferMode::ArgEncoder) {
			gpuOffset = mvkAlignCheckedU64(gpuOffset, descriptorGPUAlignMetal3(gpu), layoutOverflow);
			gpuAlign = std::max(gpuAlign, descriptorGPUAlignMetal3(gpu));
		}
		if (cpuOffset > maxU32 || gpuOffset > maxU32 || bindingCount > maxU32) {
			layoutOverflow = true;
		}
		binding.cpuOffset = layoutOverflow ? 0u : static_cast<uint32_t>(cpuOffset);
		uint32_t count = binding.descriptorCount;
		if (binding.isVariable())
			count = 0; // Variable size will be added later
		cpuOffset = mvkAddCheckedU64(cpuOffset, mvkMulCheckedU64(descriptorCPUSize(cpu), count, layoutOverflow), layoutOverflow);
		if (argBufMode == MVKArgumentBufferMode::ArgEncoder) {
			binding.argBufID = layoutOverflow ? 0u : static_cast<uint32_t>(bindingCount);
		} else {
			binding.gpuOffset = layoutOverflow ? 0u : static_cast<uint32_t>(gpuOffset);
			gpuOffset = mvkAddCheckedU64(gpuOffset, descriptorGPUSizeMetal3U64(gpu, count, layoutOverflow), layoutOverflow);
		}
		const uint64_t bindDelta = (binding.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
			? 1ull
			: mvkMulCheckedU64(descriptorGPUBindingCount(gpu), count, layoutOverflow);
		bindingCount = mvkAddCheckedU64(bindingCount, bindDelta, layoutOverflow);
		if (cpuOffset > maxU32 || gpuOffset > maxU32 || bindingCount > maxU32) {
			layoutOverflow = true;
		}
		if (!isDescriptorBuffer && needsAuxBuf(binding.gpuLayout, binding.descriptorType, iubMeta))
			sizeBufSize = bindingCount;
		// ⚠ : NO image-class binding claims a `spvDescMeta` record any more, so the image-metadata
		// FLAG is never set and the write paths that read it are gone.  It existed because
		// `auxIndex != ~0u` is not a test for one — `auxIndex` used to share storage with
		// `immSamplerIndex`, so it read "assigned" for every immutable-sampler binding and crashed
		// the write paths.
		// the inline uniform block is the one binding that claims TWO aux slots — a BUFFER
		// layout that needs its DATA offset and its record offset at the same time.
		bool iubRecord = !isDescriptorBuffer && needsIUBMeta(binding.gpuLayout, binding.descriptorType, iubMeta);
		if (iubRecord)
			binding.flags |= MVK_DESCRIPTOR_BINDING_HAS_IUB_META_BIT;
		uint32_t auxSlots = isDescriptorBuffer ? 0u : numAuxOffsetsFor(binding.gpuLayout, binding.descriptorType, iubMeta);
		if (auxSlots) {
			binding.auxIndex = auxOffset;
			auxOffset += auxSlots;
			// Diagnostic toggle (MVK_DESCMETA_TEST_AUXINDEX_OVERFLOW): plant an index one past the array on
			// the first binding that owns a slot, so the bound below has a defect to catch.
			if (mvkDescMetaTestAuxIndexOverflow() && !auxOverflowPlanted) {
				binding.auxIndex = numAuxOffsets;
				auxOverflowPlanted = true;
			}
			// the layout-time end of the aux-index bound. `numAuxOffsets` was summed by the
			// first pass with this same numAuxOffsetsFor(), so a slot past it can only come from a
			// defect like the prior issue, whose wild store produced no diagnostic and took a six-dylib
			// bisect and an 86,412-case CTS run to attribute.  Refuse the layout instead; the array
			// end (writeAuxOffsets) declines the store while this refusal is on its way back.
			// Wrap-free: `auxIndex + auxSlots` is the shape the unsigned-range overflow invariant sweeps for.
			if (binding.auxIndex > numAuxOffsets || auxSlots > numAuxOffsets - binding.auxIndex) {
				ret->setConfigurationResult(device->reportError(VK_ERROR_INITIALIZATION_FAILED,
					"Descriptor layout binding %u (descriptor type %d) claims aux slots %u..%u of a %u-slot aux array; "
					"the layout is refused rather than written past its array.",
					binding.binding, (int)binding.descriptorType, binding.auxIndex,
					binding.auxIndex + auxSlots - 1, numAuxOffsets));
			}
		} else {
			binding.auxIndex = ~0u;
		}
#if MVK_ENABLE_TEST_KNOBS
		if (mvkDescMetaTestAuxIndexProxy() && !needsAuxOffset(binding.gpuLayout) &&
		    binding.hasImmutableSamplers() && binding.immSamplerIndex != ~0u &&
		    isNullBitImageType(binding.descriptorType) &&
		    binding.gpuLayout != MVKDescriptorGPULayout::None) {
			ret->setConfigurationResult(device->reportError(VK_ERROR_INITIALIZATION_FAILED,
				"MVK_DESCMETA_TEST_AUXINDEX_PROXY: binding %u (descriptor type %d) has NO spvDescMeta "
				"record, and the legacy `auxIndex != ~0u` proxy claims it has one because that "
				"field used to share storage with immSamplerIndex (= %u).",
				binding.binding, (int)binding.descriptorType, binding.immSamplerIndex));
		}
#endif
	}

	if (layoutOverflow) {
		ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
		return ret;
	}

	assert(needsSizeBuf == !!sizeBufSize);

	// Outlined data is 16-byte aligned, so the gpu buffer needs to be as well
	if (hasOutlinedData)
		gpuAlign = std::max(gpuAlign, 16u);

	const uint64_t dbSizeAlign = std::max<uint64_t>(16u, device->getPhysicalDevice()->getMetalFeatures()->mtlConstantBufferAlignment);

	ret->_dynamicOffsetCount = static_cast<uint32_t>(dynamicOffsetCount64);
	ret->_sizeBufSize = static_cast<uint32_t>(sizeBufSize);
	ret->_cpuSize = static_cast<uint32_t>(cpuOffset);
	ret->_cpuAlignment = cpuAlign;

	if (isVariable) {
		MVKDescriptorBinding& variable = ret->_bindings.back();
		assert(variable.isVariable());
		ret->_flags |= MVKFlagList<Flag>(Flag::IsSizeBufVariable,            !isDescriptorBuffer && needsAuxBuf(variable.gpuLayout, variable.descriptorType));
		// records per VARIABLE DESCRIPTOR, which is the binding's GPU binding count — the
		// same multiplier `writeAuxOffsets` and the fixed-part accumulator above both use.  See
		// MVKDescriptorSetLayout::sizeBufSize for why one-apiece was short.
		if (!isDescriptorBuffer && needsAuxBuf(variable.gpuLayout, variable.descriptorType)) {
			ret->_sizeBufVariableStride = variable.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
			                                  ? 1 : descriptorGPUBindingCount(variable.gpuLayout);
		}
		ret->_flags |= MVKFlagList<Flag>(Flag::IsDynamicOffsetCountVariable, needsDynamicOffset(variable.descriptorType));
		ret->_cpuVariableElementSize = descriptorCPUSize(variable.cpuLayout);
		ret->_gpuAlignment = gpuAlign;
		// validate max-variable CPU/dynamic/sizeBuf spans in checked 64-bit.
		const uint64_t maxVarCPU = mvkAddCheckedU64(cpuOffset, mvkMulCheckedU64(variable.descriptorCount, ret->_cpuVariableElementSize, layoutOverflow), layoutOverflow);
		const uint64_t maxVarCPUAligned = mvkAlignCheckedU64(mvkAddCheckedU64(maxVarCPU, auxOffsetBytes, layoutOverflow), std::max<uint64_t>(cpuAlign, alignof(id)), layoutOverflow);
		const uint64_t maxVarDyn = mvkAddCheckedU64(dynamicOffsetCount64, needsDynamicOffset(variable.descriptorType) ? static_cast<uint64_t>(variable.descriptorCount) : 0ull, layoutOverflow);
		const uint64_t maxVarSizeBuf = mvkAddCheckedU64(sizeBufSize, mvkMulCheckedU64(ret->_sizeBufVariableStride, variable.descriptorCount, layoutOverflow), layoutOverflow);
		const uint64_t maxVarSizeBufBytes = mvkMulCheckedU64(maxVarSizeBuf, sizeof(MVKDescriptorGPUMeta), layoutOverflow);
		if (maxVarCPUAligned > maxU32 || maxVarDyn > maxU32 || maxVarSizeBuf > maxU32 || maxVarSizeBufBytes > maxU32) {
			layoutOverflow = true;
		}
		if (argBufMode != MVKArgumentBufferMode::ArgEncoder) {
			gpuOffset = mvkAlignCheckedU64(gpuOffset, sizeof(uint64_t), layoutOverflow); // see the non-variable path
			gpuAlign = std::max(gpuAlign, static_cast<uint32_t>(sizeof(uint64_t)));
			// ⚠ : an SoA layout's sub-arrays after the first are addressed at the binding's
			// MAXIMUM descriptor count by both the shader (SPIRV-Cross is told `descriptorCount`)
			// and this driver's own writer (`enc.setSampler(…, binding.descriptorCount)`), so the
			// area a variable binding claims is
			//     (bindingCount - 1) * descriptorCount * stride   +   numVariable * stride
			// and NOT numVariable * descriptorGPUSizeMetal3(), which is what this used to reserve.
			// With one COMBINED_IMAGE_SAMPLER binding of MAX 8 allocated at 3, the old arithmetic
			// put the aux metadata array 24 bytes INSIDE the sampler sub-array, so two sampler
			// handles overwrote two spvDescMeta records — one of them another binding's. See
			// MVKDescriptorSetLayout::gpuVariableBytes.
			const uint32_t varStride = descriptorGPUStrideMetal3(variable.gpuLayout);
			const uint32_t varBindings = descriptorGPUBindingCount(variable.gpuLayout);
			const uint64_t fixedExtra64 = (varBindings > 1)
				? mvkMulCheckedU64(mvkMulCheckedU64(varBindings - 1, variable.descriptorCount, layoutOverflow), varStride, layoutOverflow)
				: 0ull;
			uint32_t varElemSize = varStride;
			if (!isDescriptorBuffer && needsAuxBuf(variable.gpuLayout, variable.descriptorType))
				varElemSize += sizeof(MVKDescriptorGPUMeta);
			const uint64_t maxVarMainGPU = mvkAddCheckedU64(fixedExtra64, mvkMulCheckedU64(variable.descriptorCount, varStride, layoutOverflow), layoutOverflow);
			const uint64_t maxVarAuxGPU = mvkAddCheckedU64(maxVarSizeBufBytes, fixedOutlinedBytes64, layoutOverflow);
			const uint64_t maxTotalGPU = mvkAddCheckedU64(mvkAddCheckedU64(gpuOffset, maxVarMainGPU, layoutOverflow), maxVarAuxGPU, layoutOverflow);
			const uint64_t maxTotalGPUAligned = mvkAlignCheckedU64(maxTotalGPU, std::max<uint64_t>(gpuAlign, dbSizeAlign), layoutOverflow);
			if (gpuOffset > maxU32 || fixedExtra64 > maxU32 || maxTotalGPUAligned > maxU32) {
				layoutOverflow = true;
			}
			if (layoutOverflow) {
				ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
				return ret;
			}
			ret->_gpuAlignment = gpuAlign;
			ret->_gpuAuxBase = static_cast<uint32_t>(gpuOffset);
			ret->_gpuSize = static_cast<uint32_t>(gpuOffset);
			ret->_gpuVariableFixedExtra = static_cast<uint32_t>(fixedExtra64);
			ret->_gpuVariableElementSize = varElemSize;
		} else if (layoutOverflow) {
			ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
			return ret;
		}
	} else {
		if (argBufMode == MVKArgumentBufferMode::ArgEncoder) {
			id<MTLArgumentEncoder> enc = createArgumentEncoder(ret->_bindings, device, sizeBufSize != 0, 0);
			ret->_mtlArgumentEncoder->init(enc, std::memory_order_relaxed);
			gpuOffset = ret->_mtlArgumentEncoder->getEncodedLength();
			gpuAlign = std::max(gpuAlign, static_cast<uint32_t>([enc alignment]));
		}
		// The metadata records are 8-byte `uint2`s to the shader, so the aux area starts 8-aligned
		// (an InlineData binding advances gpuOffset by single bytes, and an argument encoder's
		// encodedLength carries no promise either).
		gpuOffset = mvkAlignCheckedU64(gpuOffset, sizeof(uint64_t), layoutOverflow);
		gpuAlign = std::max(gpuAlign, static_cast<uint32_t>(sizeof(uint64_t)));
		const uint64_t cpuAligned = mvkAlignCheckedU64(cpuOffset, std::max<uint64_t>(cpuAlign, alignof(id)), layoutOverflow);
		if (gpuOffset > maxU32 || cpuAligned > maxU32) {
			layoutOverflow = true;
		}
		uint64_t finalGpuSize = gpuOffset;
		if (!layoutOverflow && numAuxOffsets) {
			const uint64_t auxBytes64 = mvkMulCheckedU64(sizeBufSize, sizeof(MVKDescriptorGPUMeta), layoutOverflow);
			finalGpuSize = writeAuxOffsetsU64(ret->_auxOffsets, numAuxOffsets, ret->_bindings, gpuOffset, auxBytes64, layoutOverflow);
		}
		const uint64_t finalGpuAligned = mvkAlignCheckedU64(finalGpuSize, std::max<uint64_t>(gpuAlign, dbSizeAlign), layoutOverflow);
		if (layoutOverflow || finalGpuAligned > maxU32) {
			ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
			return ret;
		}
		ret->_gpuAuxBase = static_cast<uint32_t>(gpuOffset);
		ret->_gpuSize = static_cast<uint32_t>(finalGpuSize);
		ret->_gpuAlignment = gpuAlign;

		if (numAuxOffsets) {
			MVKDescriptorBinding& last = ret->_bindings.back();
			if (last.descriptorCount > 0 && last.isVariable()) {
				assert(last.gpuLayout == MVKDescriptorGPULayout::OutlinedData); // Otherwise it would be handled as variable
				ret->_gpuSize -= last.descriptorCount;
				ret->_gpuVariableElementSize = 1;
				if (last.cpuLayout == MVKDescriptorCPULayout::InlineData)
					ret->_cpuVariableElementSize = 1;
			}
		}
	}

	if (device->usesSamplerRecords() && !isDescriptorBuffer) {
		if (argBufMode == MVKArgumentBufferMode::Metal3 || argBufMode == MVKArgumentBufferMode::Off) {
			auto sInfo = std::make_unique<MVKDescriptorSetLayoutSamplerInfo>();
			sInfo->bindingIndexToSamplerInfo.assign(ret->_bindings.size(), ~0u);
			uint64_t maxDynRec64 = 0;
			uint64_t fixedDynRec64 = 0;
			bool samplerInfoOverflow = false;
			for (size_t bIdx = 0, bEnd = ret->_bindings.size(); bIdx < bEnd; bIdx++) {
				const MVKDescriptorBinding& b = ret->_bindings[bIdx];
				if (!b.descriptorCount) { continue; }
				if (b.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER &&
				    b.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) { continue; }
				if (b.gpuLayout == MVKDescriptorGPULayout::Tex2SampSoA ||
				    b.gpuLayout == MVKDescriptorGPULayout::Tex3SampSoA ||
				    b.gpuLayout == MVKDescriptorGPULayout::PlanarTex2SampSoA ||
				    b.gpuLayout == MVKDescriptorGPULayout::PlanarTex3SampSoA ||
				    b.perDescriptorResourceCount.texture > 1) { continue; }

				MVKDescriptorSetLayoutSamplerBindingInfo sb;
				sb.binding = b.binding;
				sb.stageFlags = b.stageFlags;
				sb.descriptorCount = b.descriptorCount;
				sb.isVariable = b.isVariable();
				if (b.hasImmutableSamplers() && b.descriptorCount == 1 && !b.isVariable()) {
					MVKSampler* samp = ret->_immutableSamplers[b.immSamplerIndex];
					sb.isConstant = true;
					sb.constantRecord = samp ? samp->getSamplerRecord() : MVKSamplerRecord{};
					sb.immutableLoweringMask = sb.constantRecord.loweringMask(ret->getDevice()->usesSamplerLodBiasLowering(),
																			  ret->getDevice()->usesSamplerReductionLowering());
					if (sb.constantRecord.isNonZero()) {
						sInfo->nonZeroImmutableStageFlags |= b.stageFlags;
						ret->_flags.add(Flag::HasNonZeroImmutableSamplerRecord);
					}
				} else if (b.hasImmutableSamplers()) {
					sb.isImmutableArray = true;
					sb.dynamicOrdinal = sInfo->dynamicBindingCount++;
					sb.localRecordOffset = static_cast<uint32_t>(maxDynRec64);
					maxDynRec64 = mvkAddCheckedU64(maxDynRec64, b.descriptorCount, samplerInfoOverflow);
					if (b.isVariable()) {
						assert(!sInfo->hasVariableDynamicSampler);
						sInfo->hasVariableDynamicSampler = true;
					} else {
						fixedDynRec64 = mvkAddCheckedU64(fixedDynRec64, b.descriptorCount, samplerInfoOverflow);
					}
					if (samplerInfoOverflow || maxDynRec64 > maxU32 || fixedDynRec64 > maxU32) {
						ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
						return ret;
					}
					sInfo->maxDynamicRecordCount = static_cast<uint32_t>(maxDynRec64);
					sInfo->fixedDynamicRecordCount = static_cast<uint32_t>(fixedDynRec64);
					MVKSampler*const* imm = &ret->_immutableSamplers[b.immSamplerIndex];
					const bool usesLodBias = ret->getDevice()->usesSamplerLodBiasLowering();
					const bool usesRed = ret->getDevice()->usesSamplerReductionLowering();
					for (uint32_t elemIdx = 0; elemIdx < b.descriptorCount; elemIdx++) {
						if (imm[elemIdx]) {
							const MVKSamplerRecord& rec = imm[elemIdx]->getSamplerRecord();
							sb.immutableLoweringMask |= rec.loweringMask(usesLodBias, usesRed);
							if (rec.isNonZero()) {
								sInfo->hasNonZeroImmutableArray = true;
								sInfo->nonZeroImmutableStageFlags |= b.stageFlags;
								ret->_flags.add(Flag::HasNonZeroImmutableSamplerRecord);
							}
						}
					}
				} else {
					sb.dynamicOrdinal = sInfo->dynamicBindingCount++;
					sb.localRecordOffset = static_cast<uint32_t>(maxDynRec64);
					maxDynRec64 = mvkAddCheckedU64(maxDynRec64, b.descriptorCount, samplerInfoOverflow);
					if (b.isVariable()) {
						assert(!sInfo->hasVariableDynamicSampler);
						sInfo->hasVariableDynamicSampler = true;
					} else {
						fixedDynRec64 = mvkAddCheckedU64(fixedDynRec64, b.descriptorCount, samplerInfoOverflow);
					}
					if (samplerInfoOverflow || maxDynRec64 > maxU32 || fixedDynRec64 > maxU32) {
						ret->setConfigurationResult(VK_ERROR_OUT_OF_HOST_MEMORY);
						return ret;
					}
					sInfo->maxDynamicRecordCount = static_cast<uint32_t>(maxDynRec64);
					sInfo->fixedDynamicRecordCount = static_cast<uint32_t>(fixedDynRec64);
				}
				sInfo->bindingIndexToSamplerInfo[bIdx] = static_cast<uint32_t>(sInfo->bindings.size());
				sInfo->bindings.push_back(sb);
			}
			if (!sInfo->bindings.empty()) {
				auto fnvMix64 = [](uint64_t& h, uint64_t val) {
					for (uint32_t byteIdx = 0; byteIdx < 8; byteIdx++) {
						h ^= (val >> (byteIdx * 8u)) & 0xFFull;
						h *= 1099511628211ULL;
					}
				};
				uint64_t h = 14695981039346656037ULL;
				fnvMix64(h, sInfo->bindings.size());
				for (size_t bIdx = 0, bEnd = ret->_bindings.size(); bIdx < bEnd; bIdx++) {
					uint32_t sbIdx = sInfo->bindingIndexToSamplerInfo[bIdx];
					if (sbIdx == ~0u) { continue; }
					const MVKDescriptorBinding& b = ret->_bindings[bIdx];
					const MVKDescriptorSetLayoutSamplerBindingInfo& sb = sInfo->bindings[sbIdx];
					fnvMix64(h, sb.binding);
					fnvMix64(h, static_cast<uint64_t>(b.descriptorType));
					fnvMix64(h, sb.descriptorCount);
					fnvMix64(h, static_cast<uint64_t>(sb.stageFlags));
					fnvMix64(h, sb.dynamicOrdinal);
					fnvMix64(h, sb.localRecordOffset);
					fnvMix64(h, static_cast<uint64_t>((sb.isConstant ? 1u : 0u) |
					                                  (sb.isImmutableArray ? 2u : 0u) |
					                                  (sb.isVariable ? 4u : 0u)));
					fnvMix64(h, sb.constantRecord.x);
					fnvMix64(h, sb.constantRecord.y);
				}
				sInfo->samplerLayoutHash = (h != 0ull) ? h : 1ull;
				ret->_flags.add(Flag::HasSamplerRecordBindings);
				if (!isPushArgBufTwin) {
					ret->MVKLogDebug("Sampler emulation layout %p (%s): %zu sampler binding(s), %u dynamic (%u max records), nonZeroImm=%d.",
					                 ret, argBufMode == MVKArgumentBufferMode::Metal3 ? "Metal3" : (isPush ? "push-descriptor" : "discrete"),
					                 sInfo->bindings.size(), sInfo->dynamicBindingCount,
					                 sInfo->maxDynamicRecordCount, ret->hasNonZeroImmutableSamplerRecord() ? 1 : 0);
				}
				ret->_samplerInfo = std::move(sInfo);
			}
		} else {
			bool hasSamplerBinding = false;
			for (const auto& b : ret->_bindings) {
				if (b.descriptorCount &&
				    (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
				     b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
					hasSamplerBinding = true;
					break;
				}
			}
			if (hasSamplerBinding) {
				ret->MVKLogDebug("Sampler emulation layout %p (ArgEncoder): sampler bindings use NONE record source (not lowered).",
				                 ret);
			}
		}
	}

	// Push descriptor sets may need a Metal-3 argument-buffer view (`argBufTwin()`) for ray
	// tracing (or overflowing discrete push sets). Probe cheaply whether a twin without the push
	// bit would land in Metal3 mode, and defer creating it until first `argBufTwin()` demand so
	// non-RT discrete push layouts pay zero allocation cost.
	// Restricted to Metal3: the ArgEncoder path can only be written through a live
	// MTLArgumentEncoder bound to a real buffer, and a non-Metal3 twin cannot be staged in plain
	// host memory.
	if (!isPushArgBufTwin && isPush && hasAnyBindings) {
		// A push descriptor set layout may not declare a variable-count binding
		// (VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-flags-03003), so the twin is never
		// variable and its gpuSize()/auxOffsets() are exact constants.
		// ⚠ This cited -flags-02208 until . The claim was true; the citation was not —
		// 02208 forbids INLINE_UNIFORM_BLOCK in a push layout, not a variable-count binding.
		// Read out of External/Vulkan-Headers/registry/validusage.json, not from memory.
		assert(!isVariable);
		VkDescriptorSetLayoutCreateInfo twinCreateInfo = *pCreateInfo;
		twinCreateInfo.flags &= ~VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
		if (pickArgumentBufferMode(device, &twinCreateInfo) == MVKArgumentBufferMode::Metal3) {
			ret->_flags.add(Flag::HasArgBufTwin);
			constexpr uint32_t kMaxPushDiscreteBuffers = kMVKMaxBufferCount - kMVKMaxDescriptorSetCount - 1;
			for (uint32_t i = 0; i < kMVKShaderStageCount; i++) {
				const MVKShaderStageResourceBinding& s = ret->_totalResourceCount.stages[i];
				if (s.samplerIndex > kMVKMaxSamplerCount ||
				    s.textureIndex > kMVKMaxTextureCount ||
				    s.bufferIndex > kMaxPushDiscreteBuffers) {
					ret->_flags.add(Flag::PushUsesArgumentBuffer);
					break;
				}
			}
		}
	}

	if (isEmbeddedImmutableSamplers && hasAnyBindings && ret->getConfigurationResult() == VK_SUCCESS) {
		const uint32_t alignBytes = std::max<uint32_t>(
			ret->_gpuAlignment,
			static_cast<uint32_t>(std::max<VkDeviceSize>(16, device->getPhysicalDevice()->getMetalFeatures()->mtlConstantBufferAlignment)));
		uint32_t entryIdx = ~0u;
		if (!device->allocateEmbeddedSamplerSlice(ret, ret->_gpuSize, alignBytes, entryIdx)) {
			ret->setConfigurationResult(VK_ERROR_OUT_OF_DEVICE_MEMORY);
			return ret;
		}
		ret->_embeddedSamplerIndex = entryIdx;
	}

	return ret;
}

MVKDescriptorSetLayout* MVKDescriptorSetLayout::createArgBufTwin() const {
	static_assert(static_cast<uint32_t>(Flag::Count) == 15,
	              "Update createArgBufTwin() if new VkDescriptorSetLayoutCreateFlags map into Flag");
	if (!hasArgBufTwin()) { return nullptr; }

	const uint32_t n = static_cast<uint32_t>(_bindings.size());
	if (!n) { return nullptr; }

	MVKSmallVector<VkDescriptorSetLayoutBinding, 16> vkBindings;
	MVKSmallVector<VkDescriptorBindingFlags, 16> vkBindFlags;
	vkBindings.resize(n);
	vkBindFlags.resize(n);
	bool anyBindingFlags = false;
	for (uint32_t i = 0; i < n; i++) {
		const MVKDescriptorBinding& b = _bindings[i];
		VkDescriptorSetLayoutBinding& dst = vkBindings[i];
		dst.binding = b.binding;
		dst.descriptorType = b.descriptorType;
		dst.descriptorCount = b.descriptorCount;
		dst.stageFlags = b.stageFlags;
		// Guard descriptorCount == 0 with non-null pImmutableSamplers where CreateImpl leaves immSamplerIndex == ~0u.
		dst.pImmutableSamplers = (b.hasImmutableSamplers() && b.descriptorCount > 0 && b.immSamplerIndex != ~0u)
		    ? reinterpret_cast<const VkSampler*>(&_immutableSamplers[b.immSamplerIndex])
		    : nullptr;

		VkDescriptorBindingFlags bf = b.flags & MVK_DESCRIPTOR_BINDING_ALL_VULKAN_FLAG_BITS;
		vkBindFlags[i] = bf;
		if (bf) { anyBindingFlags = true; }
	}

	VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo = {};
	flagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
	VkDescriptorSetLayoutCreateInfo vkCreateInfo = {};
	vkCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	if (anyBindingFlags) {
		flagsInfo.bindingCount = n;
		flagsInfo.pBindingFlags = vkBindFlags.data();
		vkCreateInfo.pNext = &flagsInfo;
	}
	vkCreateInfo.flags = isDescriptorBuffer() ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT : 0;
	vkCreateInfo.bindingCount = n;
	vkCreateInfo.pBindings = vkBindings.data();

	MVKDescriptorSetLayout* twin = CreateImpl(_device, &vkCreateInfo, /*isPushArgBufTwin=*/true);
	if (twin && (twin->getConfigurationResult() != VK_SUCCESS || twin->argBufMode() != MVKArgumentBufferMode::Metal3)) {
		twin->destroy();
		return nullptr;
	}
	return twin;
}

MVKDescriptorSetLayout* MVKDescriptorSetLayout::argBufTwin() const {
	if (!hasArgBufTwin()) { return nullptr; }
	MVKDescriptorSetLayout* twin = _argBufTwin.load(std::memory_order_acquire);
	if (twin) { return twin; }
	MVKDescriptorSetLayout* created = createArgBufTwin();
	if (!created) { return nullptr; }
	MVKDescriptorSetLayout* expected = nullptr;
	if (!_argBufTwin.compare_exchange_strong(expected, created,
	                                         std::memory_order_release,
	                                         std::memory_order_acquire)) {
		created->destroy();
		return expected;
	}
	return created;
}

uint32_t MVKDescriptorSetLayout::getBindingIndex(uint32_t binding) const {
	if (binding < _numLinearBindings)
		return binding;
	uint32_t begin = _numLinearBindings;
	uint32_t end = static_cast<uint32_t>(_bindings.size());
	while (begin < end) {
		uint32_t mid = (begin + end) / 2;
		uint32_t entry = _bindings[mid].binding;
		if (entry == binding)
			return mid;
		else if (entry < binding)
			begin = mid + 1;
		else
			end = mid;
	}
	return static_cast<uint32_t>(_bindings.size());
}

VkDeviceSize MVKDescriptorSetLayout::getDescriptorBufferSize() const {
	uint32_t varMaxCount = (isMainGPUBufferVariable() && _bindings.size() > 0)
		? _bindings[_bindings.size() - 1].descriptorCount
		: 0u;
	VkDeviceSize rawSize = gpuSizeU64(varMaxCount);
	VkDeviceSize align = std::max<VkDeviceSize>(16, _device->getPhysicalDevice()->getMetalFeatures()->mtlConstantBufferAlignment);
	return mvkAlignByteCount(rawSize, align);
}

VkDeviceSize MVKDescriptorSetLayout::getDescriptorBufferBindingOffset(uint32_t binding) const {
	uint32_t idx = getBindingIndex(binding);
	if (idx >= _bindings.size() || !_bindings[idx].descriptorCount || _bindings[idx].gpuOffset == ~0u) {
		return 0;
	}
	return _bindings[idx].gpuOffset;
}

MVKMTLArgumentEncoder& MVKDescriptorSetLayout::getVariableArgumentEncoder(uint32_t variableCount) const {
	assert(_argBufMode == MVKArgumentBufferMode::ArgEncoder);
	assert(isGPUAllocationVariable());
	MVKMTLArgumentEncoder& enc = (*_mtlArgumentEncoderVariable)[variableCount];
	if (!enc._encoder.load(std::memory_order_acquire)) [[unlikely]] {
		std::lock_guard<std::mutex> guard(enc._lock);
		if (!enc._encoder.load(std::memory_order_relaxed)) [[likely]] {
			enc.init(createArgumentEncoder(_bindings, _device, _sizeBufSize != 0, variableCount), std::memory_order_release);
		}
	}
	return enc;
}

#pragma mark Descriptor Set Updates

/** The type of data being supplied from a Vulkan descriptor update */
enum class MVKDescriptorUpdateSourceType { Unsupported, Image, ImageSampler, Sampler, Buffer, TexelBuffer, InlineUniform, AccelStruct };

static MVKDescriptorUpdateSourceType getDescriptorUpdateSourceType(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			return MVKDescriptorUpdateSourceType::ImageSampler;

		case VK_DESCRIPTOR_TYPE_SAMPLER:
			return MVKDescriptorUpdateSourceType::Sampler;

		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			return MVKDescriptorUpdateSourceType::Image;

		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
			return MVKDescriptorUpdateSourceType::TexelBuffer;

		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
			return MVKDescriptorUpdateSourceType::Buffer;

		case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
			return MVKDescriptorUpdateSourceType::InlineUniform;

		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
			return MVKDescriptorUpdateSourceType::AccelStruct;

		case VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV:
		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV:
		case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
		case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM:
		case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
		case VK_DESCRIPTOR_TYPE_TENSOR_ARM:
		case VK_DESCRIPTOR_TYPE_MAX_ENUM:
			break;
	}
	assert(0);
	return MVKDescriptorUpdateSourceType::Unsupported;
}

static const void* getDescriptorWriteSource(const VkWriteDescriptorSet& write, MVKDescriptorUpdateSourceType type) {
	switch (type) {
		case MVKDescriptorUpdateSourceType::Sampler:
		case MVKDescriptorUpdateSourceType::ImageSampler:
		case MVKDescriptorUpdateSourceType::Image:
			return write.pImageInfo;
		case MVKDescriptorUpdateSourceType::Buffer:
			return write.pBufferInfo;
		case MVKDescriptorUpdateSourceType::TexelBuffer:
			return write.pTexelBufferView;
		case MVKDescriptorUpdateSourceType::InlineUniform: {
			// Null-tested like the acceleration-structure case below it. A write whose descriptorType
			// says inline-uniform but whose chain carries no such structure is invalid input, not an
			// impossible one, and this returned a dereference of nullptr for it. mvkPushDescriptorSet
			// and writeDescriptorSetCPUBuffer both already treat a null source as "skip this write".
			auto* pIUBWrite = mvkFindStructInChain<VkWriteDescriptorSetInlineUniformBlock>(&write, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
			return pIUBWrite ? pIUBWrite->pData : nullptr;
		}
		case MVKDescriptorUpdateSourceType::AccelStruct: {
			auto* pASWrite = mvkFindStructInChain<VkWriteDescriptorSetAccelerationStructureKHR>(&write, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
			return pASWrite ? pASWrite->pAccelerationStructures : nullptr;
		}
		case MVKDescriptorUpdateSourceType::Unsupported:
			return nullptr;
	}
}

static uint32_t getDescriptorUpdateStride(MVKDescriptorUpdateSourceType type) {
	switch (type) {
		case MVKDescriptorUpdateSourceType::Image:         return sizeof(VkDescriptorImageInfo);
		case MVKDescriptorUpdateSourceType::Sampler:       return sizeof(VkDescriptorImageInfo);
		case MVKDescriptorUpdateSourceType::ImageSampler:  return sizeof(VkDescriptorImageInfo);
		case MVKDescriptorUpdateSourceType::Buffer:        return sizeof(VkDescriptorBufferInfo);
		case MVKDescriptorUpdateSourceType::TexelBuffer:   return sizeof(VkBufferView);
		case MVKDescriptorUpdateSourceType::InlineUniform: return 1;
		case MVKDescriptorUpdateSourceType::AccelStruct:   return sizeof(VkAccelerationStructureKHR);
		case MVKDescriptorUpdateSourceType::Unsupported:   return 0;
	}
}

/** Fast path updates ignore binding boundaries and assume they can just advance a pointer. */
static bool canUseFastPathUpdate(MVKDescriptorGPULayout layout, MVKArgumentBufferMode argBufMode) {
	if (layout == MVKDescriptorGPULayout::InlineData)
		return argBufMode != MVKArgumentBufferMode::ArgEncoder;
	switch (layout) {
		case MVKDescriptorGPULayout::None:
		case MVKDescriptorGPULayout::Texture:
		case MVKDescriptorGPULayout::Sampler:
		case MVKDescriptorGPULayout::Buffer:
		case MVKDescriptorGPULayout::BufferAuxSize:
		case MVKDescriptorGPULayout::BufferSized:
		case MVKDescriptorGPULayout::AccelStruct:
		case MVKDescriptorGPULayout::InlineData:
			return true;
		case MVKDescriptorGPULayout::TexBufSoA:
		case MVKDescriptorGPULayout::TexSampSoA:
		case MVKDescriptorGPULayout::Tex2SampSoA:
		case MVKDescriptorGPULayout::Tex3SampSoA:
		case MVKDescriptorGPULayout::PlanarTex2SampSoA:
		case MVKDescriptorGPULayout::PlanarTex3SampSoA:
		case MVKDescriptorGPULayout::OutlinedData:
			return false;
	}
}

/** Get the MTLTexture stored at the given image-representing source Vulkan update pointer. */
[[maybe_unused]] static id<MTLTexture> getTexture(const void* src, MVKDescriptorUpdateSourceType type) {
	switch (type) {
		case MVKDescriptorUpdateSourceType::Image: {
			auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
			return img ? img->getMTLTexture() : nullptr;
		}
		case MVKDescriptorUpdateSourceType::TexelBuffer: {
			auto* img = *reinterpret_cast<MVKBufferView*const*>(src);
			return img ? img->getMTLTexture() : nullptr;
		}
		default:
			assert(0);
			return nullptr;
	}
}

/** Either a pointer, for MTLBuffers, or MTLResourceID, for samplers and textures. */
union MVKGPUResource {
	uint64_t gpuAddress;
	MTLResourceID resource;
};
static_assert(sizeof(MVKGPUResource) == sizeof(uint64_t));
static_assert(sizeof(MVKGPUResource) == sizeof(MTLResourceID));

template <MVKArgumentBufferMode Layout> struct MVKArgBufEncoder;

/**
 * Design note: THE value a GPU acceleration-structure
 * slot holds — the structure's Vulkan device address, or `nullAS` (the device's null range,
 * MVKDevice::getNullAccelerationStructureAddress()) when there is no structure or its address
 * still reads 0. One function so that every writer — both argument-buffer encoders, the
 * ArgEncoder copy path, the allocation pre-fill and the push-descriptor finalize — agrees on the
 * one rule the shaders depend on: the slot is never 0.
 */
static inline uint64_t mvkAccelStructSlotAddress(MVKAccelerationStructure* as, uint64_t nullAS) {
	uint64_t addr = as ? as->getDeviceAddress() : 0;
	return addr ? addr : nullAS;
}

/**
 * The null range's address for sets of `layout`. Read only on the acceleration-structure branch
 * of a descriptor write, so no other descriptor type pays for it; two plain loads, no lock (the
 * range is created eagerly at device creation and never moves).
 */
static inline uint64_t mvkNullAccelStructAddress(const MVKDescriptorSetLayout* layout) {
	return layout->getDevice()->getNullAccelerationStructureAddress();
}

/** Resolved IOSurface-candidate plane texture captured during Metal 3 GPU buffer writes so
 * syncDescriptorSetIOSurfaceEntries reuses the exact texture without a second resolveMTLTexture. */
struct MVKResolvedIOSurfTex {
	MVKImageView* view;
	uint8_t plane;
	id<MTLTexture> tex;
};
using MVKResolvedIOSurfTexList = MVKSmallVector<MVKResolvedIOSurfTex, 4>;

static inline MVKDescriptorGPUMeta mvkBufferDescriptorMeta(uint32_t byteSize) {
	return { mvkRobustBufferAccessTestUnboundedSizes() ? UINT32_MAX : byteSize, 0 };
}

static void writeArgBufMetal3Fixups(const MVKDescriptorSetLayout* layout, char* base, uint64_t gpuAddress,
                                    const uint32_t* auxIndices, uint32_t gpuAuxBase);

static inline bool mvkShouldDeferSwapchainImageView(const MVKDescriptorSetLayout* layout, const MVKImageView* imgView) {
	return imgView != nullptr &&
	       imgView->isSwapchainImageView() &&
	       layout != nullptr &&
	       layout->argBufMode() != MVKArgumentBufferMode::ArgEncoder &&
	       !mvkDescTestEagerSwapchainView();
}

/** Argument buffer encoder for Metal 3 encoding */
template <> struct MVKArgBufEncoder<MVKArgumentBufferMode::Metal3> {
	MVKGPUResource* dst;
	MVKResolvedIOSurfTexList* ioSurfCache;
	bool* sawSwapchainView;
	MVKArgBufEncoder(id<MTLArgumentEncoder> enc, char* base, MVKResolvedIOSurfTexList* ioSurfCache_ = nullptr, bool* sawSwapchainView_ = nullptr)
		: dst(reinterpret_cast<MVKGPUResource*>(base)), ioSurfCache(ioSurfCache_), sawSwapchainView(sawSwapchainView_) {}
	void advance(size_t stride) { dst = reinterpret_cast<MVKGPUResource*>(reinterpret_cast<char*>(dst) + stride); }
	void* constantData(size_t index) { return reinterpret_cast<char*>(dst) + index; }
	void setTexture(id<MTLTexture> tex,       size_t index = 0) { dst[index].resource = tex.gpuResourceID; }
	void setBuffer(id<MTLBuffer> buf, uint64_t offset, size_t index = 0) {
		dst[index].gpuAddress = buf.gpuAddress + offset;
	}
	void setRawGPUAddress(uint64_t gpuAddress, size_t index = 0) { dst[index].gpuAddress = gpuAddress; }
	void setNullTexture(size_t index = 0) { dst[index].resource = {}; }
	void setNullSampler(size_t index = 0) { dst[index].resource = {}; }
	void setNullBuffer (size_t index = 0) { dst[index].gpuAddress = 0; }
	id<MTLTexture> setTexture(MVKImageView* img, uint8_t planeIndex = 0, size_t index = 0) {
		if (!img) {
			dst[index].resource = MTLResourceID{0};
			return nil;
		}
		if (__builtin_expect(img->isSwapchainImageView() && !mvkDescTestEagerSwapchainView(), 0)) {
			if (sawSwapchainView) { *sawSwapchainView = true; }
			dst[index].resource = MTLResourceID{0};
			return nil;
		}
		if (__builtin_expect(ioSurfCache != nullptr && img->mayHaveIOSurface(), 0)) {
			id<MTLTexture> tex = img->getMTLTexture(planeIndex);
			dst[index].resource = tex ? tex.gpuResourceID : MTLResourceID{0};
			ioSurfCache->push_back({ img, planeIndex, tex });
			return tex;
		}
		dst[index].resource = img->getMTLResourceID(planeIndex);
		return nil;
	}
	void setTexture(MVKBufferView* bufView, size_t index = 0) {
		dst[index].resource = bufView ? bufView->getMTLResourceID() : MTLResourceID{0};
	}
	void setSampler(MVKSampler* samp, size_t index = 0) {
		dst[index].resource = samp ? samp->getMTLResourceID() : MTLResourceID{0};
	}
	void setBuffer(MVKBuffer* buf, uint64_t offset, size_t index = 0) {
		dst[index].gpuAddress = buf ? (buf->getMTLBufferGPUAddress() + offset) : 0;
	}
	void setBuffer(const VkDescriptorBufferInfo* info, size_t index = 0) {
		uint64_t addr = 0;
		if (MVKBuffer* buf = reinterpret_cast<MVKBuffer*>(info->buffer))
			addr = buf->getMTLBufferGPUAddress() + info->offset;
		dst[index].gpuAddress = addr;
	}
	// inline-header layout: the 8-byte slot holds the structure's Vulkan
	// device address. ⚠ NEVER 0: every trace and ray query loads the structure's
	// header through this slot UNCONDITIONALLY, so a null descriptor (nullDescriptor, VU 03580)
	// holds `nullAS`, the address of the device's resident zeroed null range, whose header word
	// is Metal's null structure — a miss. So does a structure whose own address still reads 0
	// (its buffer is not bound yet): wrong to use, but it must miss rather than fault.
	void setAccelStruct(MVKAccelerationStructure* as, uint64_t nullAS, size_t index = 0) {
		dst[index].gpuAddress = mvkAccelStructSlotAddress(as, nullAS);
	}
private:
	friend void writeArgBufMetal3Fixups(const MVKDescriptorSetLayout*, char*, uint64_t, const uint32_t*, uint32_t);
	// Single-writer invariant (I5): external callers must supply MVKSampler*, never raw id<MTLSamplerState>.
	void setSampler(id<MTLSamplerState> samp, size_t index = 0) { dst[index].resource = samp.gpuResourceID; }
};

/** Argument buffer encoder for argument encoder encoding */
template <> struct MVKArgBufEncoder<MVKArgumentBufferMode::ArgEncoder> {
	id<MTLArgumentEncoder> enc;
	size_t base;
	MVKArgBufEncoder(id<MTLArgumentEncoder> enc_, char* base, MVKResolvedIOSurfTexList* = nullptr, bool* = nullptr): enc(enc_), base(0) {}
	void advance(size_t stride) { base += stride; }
	void* constantData(uint32_t index) { return [enc constantDataAtIndex:base + index]; }
	void setTexture(id<MTLTexture> tex,       size_t index = 0) { [enc setTexture:tex atIndex:base + index]; }
	void setSampler(id<MTLSamplerState> samp, size_t index = 0) { [enc setSamplerState:samp atIndex:base + index]; }
	void setBuffer(id<MTLBuffer> buf, uint64_t offset, size_t index = 0) {
		[enc setBuffer:buf offset:static_cast<NSUInteger>(offset) atIndex:base + index];
	}
	void setRawGPUAddress(uint64_t, size_t = 0) {}
	void setNullTexture(size_t index = 0) { [enc setTexture:nil atIndex:base + index]; }
	void setNullSampler(size_t index = 0) { [enc setSamplerState:nil atIndex:base + index]; }
	void setNullBuffer (size_t index = 0) { [enc setBuffer:nil offset:0 atIndex:base + index]; }
	void setTexture(MVKImageView* img, uint8_t planeIndex = 0, size_t index = 0) {
		[enc setTexture:img ? img->getMTLTexture(planeIndex) : nil atIndex:base + index];
	}
	void setTexture(MVKBufferView* bufView, size_t index = 0) {
		[enc setTexture:bufView ? bufView->getMTLTexture() : nil atIndex:base + index];
	}
	void setBuffer(MVKBuffer* buf, uint64_t offset, size_t index = 0) {
		[enc setBuffer:(buf ? buf->getMTLBuffer() : nil) offset:(buf ? (buf->getMTLBufferOffset() + offset) : 0) atIndex:base + index];
	}
	void setBuffer(const VkDescriptorBufferInfo* info, size_t index = 0) {
		id<MTLBuffer> mtlbuf = nil;
		NSUInteger offset = 0;
		if (MVKBuffer* buf = reinterpret_cast<MVKBuffer*>(info->buffer)) {
			mtlbuf = buf->getMTLBuffer();
			offset = buf->getMTLBufferOffset() + info->offset;
		}
		[enc setBuffer:mtlbuf offset:offset atIndex:base + index];
	}
	void setSampler(MVKSampler* samp, size_t index = 0) {
		[enc setSamplerState:samp ? samp->getMTLSamplerState() : nil atIndex:base + index];
	}
	// inline-header layout: the argument is a `ulong` (MTLDataTypeULong), written through
	// constantDataAtIndex: — the address of the structure's range, and the device's null range
	// for a null descriptor, never 0 (see the Metal 3 writer above).
	// ⚠ VERIFIED BY READING ONLY: needsArgumentBufferEncoders is false from macOS 13 and no test
	// knob forces this mode, so nothing on the measured machine executes this writer.
	void setAccelStruct(MVKAccelerationStructure* as, uint64_t nullAS, size_t index = 0) {
		*reinterpret_cast<uint64_t*>([enc constantDataAtIndex:base + index]) = mvkAccelStructSlotAddress(as, nullAS);
	}
};

static constexpr size_t descriptorGPUStride(MVKArgumentBufferMode argBufMode, MVKDescriptorGPULayout layout) {
	switch (argBufMode) {
		case MVKArgumentBufferMode::Off:        assert(0); return 0;
		case MVKArgumentBufferMode::ArgEncoder: return descriptorGPUBindingStride(layout);
		case MVKArgumentBufferMode::Metal3:     return descriptorGPUStrideMetal3(layout);
	}
}

template <MVKArgumentBufferMode ArgBufMode, MVKDescriptorGPULayout Layout>
static void writeDescriptorSetGPUBuffer(
	const MVKDescriptorSetLayout* dsLayout,	// read ONLY on the AccelStruct branch, for the device's null range
	const MVKDescriptorBinding& binding,
	id<MTLArgumentEncoder> enc_, char* base, const uint32_t* auxOffsets,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	uint32_t start, uint32_t count,
	MVKResolvedIOSurfTexList* ioSurfCache = nullptr,
	bool* sawSwapchainView = nullptr)
{
	constexpr size_t dstStride = descriptorGPUStride(ArgBufMode, Layout);
	size_t startOffset = start * dstStride;
	MVKArgBufEncoder<ArgBufMode> enc(enc_, base, ioSurfCache, sawSwapchainView);
	uint32_t baseOffset = ArgBufMode == MVKArgumentBufferMode::ArgEncoder ? binding.argBufID : binding.gpuOffset;

	if (Layout == MVKDescriptorGPULayout::OutlinedData || Layout == MVKDescriptorGPULayout::InlineData) {
		assert(srcType == MVKDescriptorUpdateSourceType::InlineUniform);
		if (Layout == MVKDescriptorGPULayout::OutlinedData) {
			// the block's `spvDescMeta` record — its byte SIZE, which is the range the
			// robustBufferAccess2 clamps bound every access to it against.  `descriptorCount` IS the
			// byte count for this descriptor type, and it is a LAYOUT constant, so a partial update
			// (`dstArrayElement` is a byte offset here) republishes the same whole-block range:
			// correct and idempotent.  ⚠ Written BEFORE `base` is advanced to the data.
			// The discriminator applies here exactly as it does to a uniform buffer's record.
			if (binding.hasIUBMeta()) {
				auto* meta = reinterpret_cast<MVKDescriptorGPUMeta*>(base + auxOffsets[binding.auxIndex + 1]);
				*meta = mvkBufferDescriptorMeta(binding.descriptorCount);
			}
			base += auxOffsets[binding.auxIndex];
		} else {
			base = static_cast<char*>(enc.constantData(baseOffset));
		}
		memcpy(base + startOffset, src, count);
		return;
	} else if (Layout == MVKDescriptorGPULayout::None) {
		return;
	}

	enc.advance(baseOffset + startOffset);
	for (uint32_t i = 0; i < count; i++) {
		switch (Layout) {
			case MVKDescriptorGPULayout::Texture: {
				if (srcType == MVKDescriptorUpdateSourceType::TexelBuffer) {
					enc.setTexture(*reinterpret_cast<MVKBufferView*const*>(src));
				} else {
					enc.setTexture(reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView), 0);
				}
				// a texel buffer shares this layout with sampled images; only it has a
				// residual to publish, and only when the layout gave the binding an aux slot.
				// a sampled image gets a record too, carrying only its null bit.
				break;
			}

			case MVKDescriptorGPULayout::Sampler:
				assert(srcType == MVKDescriptorUpdateSourceType::Sampler);
				if (!binding.hasImmutableSamplers())
					enc.setSampler(reinterpret_cast<MVKSampler*>(static_cast<const VkDescriptorImageInfo*>(src)->sampler));
				break;

			case MVKDescriptorGPULayout::Buffer:
				assert(srcType == MVKDescriptorUpdateSourceType::Buffer);
				enc.setBuffer(static_cast<const VkDescriptorBufferInfo*>(src));
				break;

			case MVKDescriptorGPULayout::AccelStruct: {
				assert(srcType == MVKDescriptorUpdateSourceType::AccelStruct);
				auto* mvkAccStruct = reinterpret_cast<MVKAccelerationStructure*>(*static_cast<const VkAccelerationStructureKHR*>(src));
				enc.setAccelStruct(mvkAccStruct, mvkNullAccelStructAddress(dsLayout));
				break;
			}

			case MVKDescriptorGPULayout::TexBufSoA: {
				if constexpr (ArgBufMode == MVKArgumentBufferMode::Metal3) {
					if (srcType == MVKDescriptorUpdateSourceType::TexelBuffer) {
						auto* bufView = *reinterpret_cast<MVKBufferView*const*>(src);
						if (bufView) {
							enc.setTexture(bufView);
							uint64_t bufAddr = bufView->getMTLTexelBufferGPUAddress();
							if (bufAddr) { enc.setRawGPUAddress(bufAddr, binding.descriptorCount); }
							else { enc.setNullBuffer(binding.descriptorCount); }
						} else {
							enc.setNullTexture();
							enc.setNullBuffer(binding.descriptorCount);
						}
					} else {
						auto* imgView = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
						if (imgView) {
							if (__builtin_expect(imgView->isSwapchainImageView() && !mvkDescTestEagerSwapchainView(), 0)) {
								if (sawSwapchainView) { *sawSwapchainView = true; }
								enc.setNullTexture();
								enc.setNullBuffer(binding.descriptorCount);
							} else {
								id<MTLTexture> resolvedTex = enc.setTexture(imgView, 0);
								uint64_t bufAddr = resolvedTex
									? ([resolvedTex buffer] ? ([[resolvedTex buffer] gpuAddress] + [resolvedTex bufferOffset]) : 0)
									: imgView->getMTLTexelBufferGPUAddress(0);
								if (bufAddr) { enc.setRawGPUAddress(bufAddr, binding.descriptorCount); }
								else { enc.setNullBuffer(binding.descriptorCount); }
							}
						} else {
							enc.setNullTexture();
							enc.setNullBuffer(binding.descriptorCount);
						}
					}
				} else {
					id<MTLTexture> tex = getTexture(src, srcType);
					if (tex) {
						enc.setTexture(tex);
						enc.setBuffer([tex buffer], [tex bufferOffset], binding.descriptorCount);
					} else {
						enc.setNullTexture();
						enc.setNullBuffer(binding.descriptorCount);
					}
				}
				// the record sits at the TEXTURE resource index, which is this binding's
				// base index — the textures come first in the struct-of-arrays, the atomic buffers
				// after them.  (A storage image also uses this layout, hence the type test.)
				// the storage image gets a record here too, for its null bit.
				break;
			}

			case MVKDescriptorGPULayout::TexSampSoA: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				auto* info = static_cast<const VkDescriptorImageInfo*>(src);
				auto* imgView = reinterpret_cast<MVKImageView*>(info->imageView);
				enc.setTexture(imgView);
				if (!binding.hasImmutableSamplers())
					enc.setSampler(reinterpret_cast<MVKSampler*>(info->sampler), binding.descriptorCount);
				// the record rides the TEXTURE sub-array, which starts at the binding's base
				// index (the samplers follow it), so it is `start + i` exactly as above.
				break;
			}

			case MVKDescriptorGPULayout::Tex2SampSoA: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				assert(binding.hasImmutableSamplers());
				auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
				if (img) {
					enc.setTexture(img, 0, binding.descriptorCount * 0ull);
					enc.setTexture(img, 1, binding.descriptorCount * 1ull);
				} else {
					enc.setNullTexture(binding.descriptorCount * 0ull);
					enc.setNullTexture(binding.descriptorCount * 1ull);
				}
				// one record per PLANE, because each plane owns an argument-buffer resource
				// index and the shader reads the record at the index of the plane it samples.
				break;
			}

			case MVKDescriptorGPULayout::Tex3SampSoA: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				assert(binding.hasImmutableSamplers());
				auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
				if (img) {
					for (size_t j = 0; j < 3; j++)
						enc.setTexture(img, static_cast<uint8_t>(j), binding.descriptorCount * j);
				} else {
					for (size_t j = 0; j < 3; j++)
						enc.setNullTexture(binding.descriptorCount * j);
				}
				break;
			}

			case MVKDescriptorGPULayout::PlanarTex2SampSoA: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				assert(binding.hasImmutableSamplers());
				if constexpr (ArgBufMode == MVKArgumentBufferMode::Metal3) {
					auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
					if (img) {
						for (uint8_t p = 0; p < 2; p++)
							enc.setTexture(img, p, p);
					} else {
						for (size_t p = 0; p < 2; p++)
							enc.setNullTexture(p);
					}
				} else {
					assert(0);
				}
				break;
			}

			case MVKDescriptorGPULayout::PlanarTex3SampSoA: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				assert(binding.hasImmutableSamplers());
				if constexpr (ArgBufMode == MVKArgumentBufferMode::Metal3) {
					auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
					if (img) {
						for (uint8_t p = 0; p < 3; p++)
							enc.setTexture(img, p, p);
					} else {
						for (size_t p = 0; p < 3; p++)
							enc.setNullTexture(p);
					}
				} else {
					assert(0);
				}
				break;
			}

			case MVKDescriptorGPULayout::BufferAuxSize: {
				assert(srcType == MVKDescriptorUpdateSourceType::Buffer);
				auto* info = static_cast<const VkDescriptorBufferInfo*>(src);
				auto* buf = reinterpret_cast<MVKBuffer*>(info->buffer);
				// ⚠ `start + i`, not `i`.  `auxOffsets[auxIndex]` is the offset of the binding's
				// FIRST descriptor's record, and `startOffset` above only advanced the argument
				// buffer.  Writing `[i]` put a partial update (`dstArrayElement > 0`) into the
				// wrong element, which the descriptor COPY path has always got right
				// (`srcArrayElement * sizeof(...)`, below). Inherited defect, , gated by
				// regression arm `elem`.
				auto* meta = reinterpret_cast<MVKDescriptorGPUMeta*>(base + auxOffsets[binding.auxIndex]) +
				             (mvkDescMetaTestNoElementOffset() ? i : start + i);
				if (buf) {
					enc.setBuffer(buf, info->offset);
					uint32_t clampedSize = mvkClampDescriptorBufferByteSize(buf->getByteCount(), info->offset, info->range);
					// Diagnostic toggle: publish an unbounded range so every emitted clamp
					// predicate is TRUE at run time while the MSL stays byte-identical. See
					// mvkRobustBufferAccessTestUnboundedSizes() in MVKDevice.h.
					*meta = mvkBufferDescriptorMeta(clampedSize);
				} else {
					enc.setNullBuffer();
					*meta = { 0, 0 };
				}
				break;
			}

			case MVKDescriptorGPULayout::BufferSized: {
				assert(srcType == MVKDescriptorUpdateSourceType::Buffer);
				if constexpr (ArgBufMode == MVKArgumentBufferMode::Metal3) {
					auto* info = static_cast<const VkDescriptorBufferInfo*>(src);
					auto* buf = reinterpret_cast<MVKBuffer*>(info->buffer);
					if (buf) {
						enc.setBuffer(buf, info->offset);
						uint32_t clampedSize = mvkClampDescriptorBufferByteSize(buf->getByteCount(), info->offset, info->range);
						enc.setRawGPUAddress(static_cast<uint64_t>(mvkRobustBufferAccessTestUnboundedSizes() ? UINT32_MAX : clampedSize), 1);
					} else {
						enc.setNullBuffer(0);
						enc.setNullBuffer(1);
					}
				} else {
					assert(0);
				}
				break;
			}

			case MVKDescriptorGPULayout::None:
			case MVKDescriptorGPULayout::InlineData:
			case MVKDescriptorGPULayout::OutlinedData:
				assert(0); // Handled above
		}
		src = static_cast<const char*>(src) + srcStride;
		enc.advance(dstStride);
	}
}

static void advanceBinding(const MVKDescriptorBinding** binding) {
	const MVKDescriptorBinding* current = *binding;
	const MVKDescriptorBinding* next = current + 1;
	assert(current->cpuLayout == next->cpuLayout);
	assert(current->gpuLayout == next->gpuLayout);
	*binding = next;
}

template <MVKArgumentBufferMode ArgBufMode>
static void writeDescriptorSetGPUBuffer(
	const MVKDescriptorSetLayout* dsLayout,
	const MVKDescriptorBinding* binding, char* base, const uint32_t* auxOffsets,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	id<MTLArgumentEncoder> enc,
	uint32_t start, uint32_t count,
	MVKResolvedIOSurfTexList* ioSurfCache = nullptr,
	bool* sawSwapchainView = nullptr)
{
	if (canUseFastPathUpdate(binding->gpuLayout, ArgBufMode)) {
		switch (binding->gpuLayout) {
#define DISPATCH(x) writeDescriptorSetGPUBuffer<ArgBufMode, MVKDescriptorGPULayout::x>(dsLayout, *binding, enc, base, auxOffsets, src, srcStride, srcType, start, count, ioSurfCache, sawSwapchainView)
			case MVKDescriptorGPULayout::None:          break;
			case MVKDescriptorGPULayout::Texture:       DISPATCH(Texture);       break;
			case MVKDescriptorGPULayout::Sampler:       DISPATCH(Sampler);       break;
			case MVKDescriptorGPULayout::Buffer:        DISPATCH(Buffer);        break;
			case MVKDescriptorGPULayout::BufferAuxSize: DISPATCH(BufferAuxSize); break;
			case MVKDescriptorGPULayout::BufferSized:   DISPATCH(BufferSized);   break;
			case MVKDescriptorGPULayout::AccelStruct:   DISPATCH(AccelStruct);   break;

			case MVKDescriptorGPULayout::InlineData:
				if (ArgBufMode != MVKArgumentBufferMode::ArgEncoder)
					DISPATCH(InlineData);
				else
					assert(0); // Not fast path
				break;

			case MVKDescriptorGPULayout::TexBufSoA:
			case MVKDescriptorGPULayout::TexSampSoA:
			case MVKDescriptorGPULayout::Tex2SampSoA:
			case MVKDescriptorGPULayout::Tex3SampSoA:
			case MVKDescriptorGPULayout::PlanarTex2SampSoA:
			case MVKDescriptorGPULayout::PlanarTex3SampSoA:
			case MVKDescriptorGPULayout::OutlinedData:
				assert(0); // Not fast path
#undef DISPATCH
		}
	} else {
		while (start >= binding->descriptorCount) {
			start -= binding->descriptorCount;
			advanceBinding(&binding);
		}
		while (true) {
			uint32_t numWrite = std::min(count, binding->descriptorCount - start);
			switch (binding->gpuLayout) {
#define DISPATCH(x) writeDescriptorSetGPUBuffer<ArgBufMode, MVKDescriptorGPULayout::x>(dsLayout, *binding, enc, base, auxOffsets, src, srcStride, srcType, start, numWrite, ioSurfCache, sawSwapchainView)
				case MVKDescriptorGPULayout::TexBufSoA:     DISPATCH(TexBufSoA);    break;
				case MVKDescriptorGPULayout::TexSampSoA:    DISPATCH(TexSampSoA);   break;
				case MVKDescriptorGPULayout::Tex2SampSoA:       DISPATCH(Tex2SampSoA);       break;
				case MVKDescriptorGPULayout::Tex3SampSoA:       DISPATCH(Tex3SampSoA);       break;
				case MVKDescriptorGPULayout::PlanarTex2SampSoA: DISPATCH(PlanarTex2SampSoA); break;
				case MVKDescriptorGPULayout::PlanarTex3SampSoA: DISPATCH(PlanarTex3SampSoA); break;
				case MVKDescriptorGPULayout::OutlinedData:      DISPATCH(OutlinedData);      break;

				case MVKDescriptorGPULayout::InlineData:
					if (ArgBufMode == MVKArgumentBufferMode::ArgEncoder)
						DISPATCH(InlineData);
					else
						assert(0); // Fast path
					break;

				case MVKDescriptorGPULayout::None:
				case MVKDescriptorGPULayout::Texture:
				case MVKDescriptorGPULayout::Sampler:
				case MVKDescriptorGPULayout::Buffer:
				case MVKDescriptorGPULayout::BufferAuxSize:
				case MVKDescriptorGPULayout::BufferSized:
				case MVKDescriptorGPULayout::AccelStruct:
					assert(0); // Fast path
#undef DISPATCH
			}
			if (start + count <= binding->descriptorCount)
				break;
			src = static_cast<const char*>(src) + numWrite * srcStride;
			count -= numWrite;
			start = 0;
			for (advanceBinding(&binding); !binding->descriptorCount; advanceBinding(&binding))
				;
		}
	}
}

template <MVKArgumentBufferMode ArgBufMode>
static void writeDescriptorSetGPUBuffer(
	const MVKDescriptorSetLayout* dsLayout,
	const MVKDescriptorBinding* binding, const MVKDescriptorSet* set,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	id<MTLArgumentEncoder> enc,
	uint32_t start, uint32_t count,
	MVKResolvedIOSurfTexList* ioSurfCache = nullptr,
	bool* sawSwapchainView = nullptr)
{
	writeDescriptorSetGPUBuffer<ArgBufMode>(dsLayout, binding, set->gpuBuffer, set->auxIndices,
	                                        src, srcStride, srcType, enc, start, count, ioSurfCache, sawSwapchainView);
}

static inline id<MTLTexture> resolveImageViewTexWithCache(const MVKDescriptorSetLayout* layout,
                                                          MVKImageView* img,
                                                          uint8_t planeIndex,
                                                          const MVKResolvedIOSurfTexList* ioSurfCache,
                                                          size_t& cacheIdx,
                                                          bool& sawSwapchainView) {
	if (!img) { return nil; }
	if (__builtin_expect(mvkShouldDeferSwapchainImageView(layout, img), 0)) {
		sawSwapchainView = true;
		return nil;
	}
	if (__builtin_expect(ioSurfCache != nullptr && img->mayHaveIOSurface(), 0)) {
		for (size_t k = cacheIdx, n = ioSurfCache->size(); k < n; k++) {
			const auto& e = (*ioSurfCache)[k];
			if (e.view == img && e.plane == planeIndex) {
				cacheIdx = k + 1;
				return e.tex;
			}
		}
	}
	return img->getMTLTexture(planeIndex);
}

template <MVKDescriptorCPULayout Layout>
static bool writeDescriptorSetCPUBuffer(
	const MVKDescriptorSetLayout* layout,
	const MVKDescriptorBinding& binding,
	char* dst,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	uint32_t start, uint32_t count,
	const MVKResolvedIOSurfTexList* ioSurfCache = nullptr)
{
	MVKSampler*const* immutableSamplers = layout->getImmutableSampler(binding, start);
	constexpr size_t dstStride = descriptorCPUSize(Layout);
	dst += start * dstStride;
	if (Layout == MVKDescriptorCPULayout::InlineData) {
		assert(srcType == MVKDescriptorUpdateSourceType::InlineUniform);
		memcpy(dst, src, count);
		return false;
	} else if (Layout == MVKDescriptorCPULayout::None) {
		return false;
	}
	size_t ioSurfCacheIdx = 0;
	bool sawSwapchainView = false;
	for (uint32_t i = 0; i < count; i++) {
		switch (Layout) {
			case MVKDescriptorCPULayout::OneID: {
				id* desc = reinterpret_cast<id*>(dst);
				switch (srcType) {
					case MVKDescriptorUpdateSourceType::Image:
					case MVKDescriptorUpdateSourceType::ImageSampler: {
						// OneID ImageSampler is image + constexpr sampler
						auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
						*desc = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
						break;
					}
					case MVKDescriptorUpdateSourceType::Sampler: {
						auto* samp = reinterpret_cast<MVKSampler*>(static_cast<const VkDescriptorImageInfo*>(src)->sampler);
						*desc = samp ? samp->getMTLSamplerState() : nil;
						break;
					}
					case MVKDescriptorUpdateSourceType::TexelBuffer: {
						auto* buf = *static_cast<MVKBufferView*const*>(src);
						*desc = buf ? buf->getMTLTexture() : nil;
						break;
					}
					case MVKDescriptorUpdateSourceType::AccelStruct: {
						// inline-header layout: the CPU slot holds the
						// MVKAccelerationStructure* — the same unretained-pointer lifetime class
						// as the Metal object it replaces — because the Off-mode bind needs the
						// (MTLBuffer, offset) pair only the object can supply, and every GPU-side
						// write derives the address from it. The GPU never sees this slot: the
						// acceleration-structure header validation proves the pointer stays host-side while
						// the GPU slot carries the address.
						auto* mvkAccStruct = reinterpret_cast<MVKAccelerationStructure*>(*static_cast<const VkAccelerationStructureKHR*>(src));
						*reinterpret_cast<MVKAccelerationStructure**>(desc) = mvkAccStruct;
						break;
					}
					default:
						assert(0);
				}
				break;
			}

			case MVKDescriptorCPULayout::OneIDMeta: {
				auto* desc = reinterpret_cast<MVKCPUDescriptorOneIDMeta*>(dst);
				switch (srcType) {
					case MVKDescriptorUpdateSourceType::ImageSampler: {
						auto* info = static_cast<const VkDescriptorImageInfo*>(src);
						auto* img = reinterpret_cast<MVKImageView*>(info->imageView);
						if (immutableSamplers) {
							// Two planes
							if (img) {
								id<MTLTexture> tex = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
								desc->a = tex;
								if (immutableSamplers[i]->isYCBCR())
									desc->b = resolveImageViewTexWithCache(layout, img, 1, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
								else
									desc->meta.img = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])), img->getPackedSwizzle() };
							} else {
								*desc = {};
							}
						} else {
							// Texture, sampler
							auto* samp = reinterpret_cast<MVKSampler*>(info->sampler);
							desc->a = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
							desc->b = samp ? samp->getMTLSamplerState() : nil;
						}
						break;
					}
					case MVKDescriptorUpdateSourceType::Image:
						if (auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView)) {
							id<MTLTexture> tex = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
							desc->a = tex;
							desc->meta.img = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])), img->getPackedSwizzle() };
						} else {
							*desc = {};
						}
						break;
					// a texel buffer lands here when the device implements single-texel
					// alignment; the meta word is its view's residual texel offset.
					case MVKDescriptorUpdateSourceType::TexelBuffer:
						if (auto* view = *static_cast<MVKBufferView*const*>(src)) {
							id<MTLTexture> tex = view->getMTLTexture();
							desc->a = tex;
							desc->meta.texel = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])) };
						} else {
							*desc = {};
						}
						break;
					default:
						assert(0);
				}
				break;
			}

			case MVKDescriptorCPULayout::TwoIDMeta: {
				assert(srcType == MVKDescriptorUpdateSourceType::ImageSampler);
				auto* info = static_cast<const VkDescriptorImageInfo*>(src);
				auto* img = reinterpret_cast<MVKImageView*>(info->imageView);
				auto* desc = reinterpret_cast<MVKCPUDescriptorTwoIDMeta*>(dst);
				if (immutableSamplers) {
					// Three planes
					if (img) {
						id<MTLTexture> tex = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
						desc->a = tex;
						if (immutableSamplers[i]->isYCBCR()) {
							desc->b = resolveImageViewTexWithCache(layout, img, 1, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
							desc->c = resolveImageViewTexWithCache(layout, img, 2, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
						} else {
							desc->b = nullptr;
							desc->meta.img = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])), img->getPackedSwizzle() };
						}
					} else {
						*desc = {};
					}
				} else {
					// Texture, sampler
					auto* samp = reinterpret_cast<MVKSampler*>(info->sampler);
					if (img) {
						id<MTLTexture> tex = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
						desc->a = tex;
						desc->meta.img = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])), img->getPackedSwizzle() };
					} else {
						desc->a = nil;
						desc->meta = {};
					}
					desc->b = samp ? samp->getMTLSamplerState() : nil;
				}
				break;
			}

			case MVKDescriptorCPULayout::OneID2Meta: {
				assert(srcType == MVKDescriptorUpdateSourceType::Buffer);
				auto* info = static_cast<const VkDescriptorBufferInfo*>(src);
				auto* desc = reinterpret_cast<MVKCPUDescriptorOneID2Meta*>(dst);
				if (auto* buf = reinterpret_cast<MVKBuffer*>(info->buffer)) {
					desc->a = buf->getMTLBuffer();
					desc->offset = buf->getMTLBufferOffset() + info->offset;
					desc->meta.buffer = mvkClampDescriptorBufferByteSize(buf->getByteCount(), info->offset, info->range);
				} else {
					*desc = {};
				}
				break;
			}

			case MVKDescriptorCPULayout::TwoID2Meta: {
				auto* desc = reinterpret_cast<MVKCPUDescriptorTwoID2Meta*>(dst);
				switch (srcType) {
					case MVKDescriptorUpdateSourceType::Image: {
						auto* img = reinterpret_cast<MVKImageView*>(static_cast<const VkDescriptorImageInfo*>(src)->imageView);
						if (img) {
							id<MTLTexture> tex = resolveImageViewTexWithCache(layout, img, 0, ioSurfCache, ioSurfCacheIdx, sawSwapchainView);
							desc->a = tex;
							desc->b = [tex buffer];
							desc->offset = [tex bufferOffset];
							desc->meta.img = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])), img->getPackedSwizzle() };
						} else {
							*desc = {};
						}
						break;
					}
					case MVKDescriptorUpdateSourceType::TexelBuffer: {
						auto* img = *static_cast<MVKBufferView*const*>(src);
						if (img) {
							id<MTLTexture> tex = img->getMTLTexture();
							desc->a = tex;
							desc->b = [tex buffer];
							desc->offset = [tex bufferOffset];
							desc->meta.texel = { mvkClampByteSizeToUInt32(static_cast<uint64_t>([tex height]) * static_cast<uint64_t>([tex bufferBytesPerRow])) };
						} else {
							*desc = {};
						}
						break;
					}
					default:
						assert(0);
				}
				break;
			}

			case MVKDescriptorCPULayout::None:
			case MVKDescriptorCPULayout::InlineData:
				assert(0); // Already handled
				break;
		}
		src = static_cast<const char*>(src) + srcStride;
		dst += dstStride;
	}
	return sawSwapchainView;
}

static bool writeDescriptorSetCPUBufferDispatch(
	const MVKDescriptorSetLayout* layout,
	const MVKDescriptorBinding& binding,
	char* dst,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	uint32_t start, uint32_t count,
	const MVKResolvedIOSurfTexList* ioSurfCache = nullptr)
{
	switch (binding.cpuLayout) {
#define CASE(x) case MVKDescriptorCPULayout::x: \
			return writeDescriptorSetCPUBuffer<MVKDescriptorCPULayout::x>( \
				layout, binding, dst, src, srcStride, srcType, start, count, ioSurfCache);
		case MVKDescriptorCPULayout::None: return false;
		CASE(OneID)
		CASE(OneIDMeta)
		CASE(TwoIDMeta)
		CASE(OneID2Meta)
		CASE(TwoID2Meta)
		CASE(InlineData)
#undef CASE
	}
	return false;
}

static inline void mvkUpdateSamplerLoweringBit(
	uint32_t dynOrdinal,
	bool becomingNonZero,
	uint32_t& count,
	uint32_t& overflowCount,
	std::atomic<uint64_t>& mask)
{
	if (becomingNonZero) {
		if (count++ == 0) {
			uint64_t cur = mask.load(std::memory_order_relaxed);
			if (dynOrdinal < 63u) {
				mask.store(cur | (1ull << dynOrdinal), std::memory_order_release);
			} else if (overflowCount++ == 0) {
				mask.store(cur | (1ull << 63u), std::memory_order_release);
			}
		}
	} else {
		assert(count > 0);
		if (--count == 0) {
			uint64_t cur = mask.load(std::memory_order_relaxed);
			if (dynOrdinal < 63u) {
				mask.store(cur & ~(1ull << dynOrdinal), std::memory_order_release);
			} else {
				assert(overflowCount > 0);
				if (--overflowCount == 0) {
					mask.store(cur & ~(1ull << 63u), std::memory_order_release);
				}
			}
		}
	}
}

static inline void mvkApplySamplerRecordSlotUpdate(
	MVKDescriptorSetSamplerRecords* sr,
	uint32_t dynOrdinal,
	uint32_t recIdx,
	MVKSamplerRecord newRec,
	bool deviceUsesLodBias,
	bool deviceUsesReduction,
	uint64_t newRevision)
{
	MVKSamplerRecord oldRec = sr->loadRecord(recIdx, std::memory_order_relaxed);
	if (oldRec == newRec) {
		return;
	}
	sr->storeRecord(recIdx, newRec, std::memory_order_release);
	const uint8_t oldMask = oldRec.loweringMask(deviceUsesLodBias, deviceUsesReduction);
	const uint8_t newMask = newRec.loweringMask(deviceUsesLodBias, deviceUsesReduction);
	// Publish maxNonZeroRecordEnd and recordRevision before updating lowering mask bits
	// so concurrent readers never observe an enabled binding ahead of stale record metadata.
	if (newRec.isNonZero()) {
		uint32_t endIdx = recIdx + 1u;
		uint32_t curEnd = sr->maxNonZeroRecordEnd.load(std::memory_order_relaxed);
		if (endIdx > curEnd) {
			sr->maxNonZeroRecordEnd.store(endIdx, std::memory_order_release);
		}
	}
	sr->recordRevision.store(newRevision, std::memory_order_release);
	if (oldMask != newMask) {
		const uint32_t dynBindings = sr->dynamicBindingCount;
		const bool wasRed = (oldMask & kMVKSamplerLowerReduction) != 0;
		const bool isRed  = (newMask & kMVKSamplerLowerReduction) != 0;
		const bool wasBias = (oldMask & kMVKSamplerLowerLodBias) != 0, isBias = (newMask & kMVKSamplerLowerLodBias) != 0;
		auto updateRed = [&]() {
			if (wasRed != isRed) {
				mvkUpdateSamplerLoweringBit(dynOrdinal, isRed, sr->nonZeroElementCounts[dynOrdinal],
				                            sr->overflowReductionBindings, sr->reductionBindingMask);
			}
		};
		auto updateBias = [&]() {
			if (wasBias != isBias) {
				mvkUpdateSamplerLoweringBit(dynOrdinal, isBias, sr->nonZeroElementCounts[dynBindings + dynOrdinal],
				                            sr->overflowLodBiasBindings, sr->lodBiasBindingMask);
			}
		};
		if (isBias && !wasBias) { updateBias(); updateRed(); } else { updateRed(); updateBias(); }
	}
}

static std::atomic<uint64_t> sIOSurfReaderLocks{0};
static std::atomic<uint64_t> sIOSurfWriterLocks{0};

bool mvkDescTestIOSurfLockObs() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_DESC_TEST_IOSURF_LOCK_OBS");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

bool mvkDescTestForceIOSurfReaderLock() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_DESC_TEST_FORCE_IOSURF_READER_LOCK");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

void mvkRecordIOSurfReaderLockAcquired() {
	if (__builtin_expect(mvkDescTestIOSurfLockObs(), 0)) {
		sIOSurfReaderLocks.fetch_add(1, std::memory_order_relaxed);
	}
}

void mvkRecordIOSurfWriterLockAcquired() {
	if (__builtin_expect(mvkDescTestIOSurfLockObs(), 0)) {
		sIOSurfWriterLocks.fetch_add(1, std::memory_order_relaxed);
	}
}

/** Cold slab arena owned by MVKDescriptorPool for lazy per-set MVKDescriptorSetSamplerRecords allocations. */
class MVKDescriptorPoolSamplerArena {
public:
	~MVKDescriptorPoolSamplerArena() {
		reset();
	}

	MVKDescriptorSetSamplerRecords* getOrAllocateForSet(MVKDescriptorSet* set, MVKDevice* device) MVK_EXCLUDES(_lock) {
		MVKDescriptorSetSamplerRecords* sr = set->samplerRecords.load(std::memory_order_acquire);
		if (sr) { return sr; }
		std::lock_guard<std::mutex> guard(_lock);
		sr = set->samplerRecords.load(std::memory_order_relaxed);
		if (sr) { return sr; }
		const MVKDescriptorSetLayoutSamplerInfo* info = set->layout->samplerInfo();
		uint32_t dynBindings = info ? info->dynamicBindingCount : 0;
		uint32_t recCount = (dynBindings > 0) ? set->layout->dynamicSamplerRecordCount(set->variableDescriptorCount) : 0;
		sr = allocateLocked(dynBindings, recCount, device->nextSamplerRecordRevision());
		set->samplerRecords.store(sr, std::memory_order_release);
		return sr;
	}

	void updateSlot(MVKDescriptorSetSamplerRecords* sr,
	                uint32_t dynOrdinal,
	                uint32_t recIdx,
	                MVKSamplerRecord newRec,
	                bool deviceUsesLodBias,
	                bool deviceUsesReduction,
	                uint64_t newRevision) MVK_EXCLUDES(_lock) {
		std::lock_guard<std::mutex> guard(_lock);
		mvkApplySamplerRecordSlotUpdate(sr, dynOrdinal, recIdx, newRec, deviceUsesLodBias, deviceUsesReduction, newRevision);
	}

	void recycle(MVKDescriptorSetSamplerRecords* blk, uint64_t newRevision) MVK_EXCLUDES(_lock, blk->ioSurfaceLock) {
		if (!blk) { return; }
		blk->reset(newRevision);
		std::lock_guard<std::mutex> guard(_lock);
		_freeBlocks.push_back(blk);
	}

	void reset() MVK_EXCLUDES(_lock) {
		std::vector<MVKDescriptorSetSamplerRecords*> allBlocks;
		std::vector<std::unique_ptr<uint8_t[]>> slabs;
		{
			std::lock_guard<std::mutex> guard(_lock);
			allBlocks.swap(_allBlocks);
			slabs.swap(_slabs);
			_freeBlocks.clear();
			_cur = nullptr;
			_rem = 0;
		}
		for (auto* blk : allBlocks) {
			blk->releaseIOSurfaceEntries();
		}
	}

private:
	MVKDescriptorSetSamplerRecords* allocateLocked(uint32_t dynBindings, uint32_t recCount, uint64_t initialRevision) MVK_REQUIRES(_lock) {
		for (size_t i = 0, n = _freeBlocks.size(); i < n; i++) {
			MVKDescriptorSetSamplerRecords* blk = _freeBlocks[i];
			if (blk->dynamicBindingCount == dynBindings && blk->recordCount == recCount) {
				_freeBlocks[i] = _freeBlocks.back();
				_freeBlocks.pop_back();
				blk->ioSurfaceStageMask.store(mvkDescTestForceIOSurfReaderLock() ? kMVKIOSurfForceReaderLockBit : 0u, std::memory_order_release);
				blk->swapchainStageMask.store(0, std::memory_order_release);
				blk->gsCopyTainted.store(0, std::memory_order_release);
				blk->recordRevision.store(initialRevision, std::memory_order_release);
				return blk;
			}
		}

		const size_t hdrSize = (sizeof(MVKDescriptorSetSamplerRecords) + 7u) & ~size_t(7u);
		const size_t countsSize = (static_cast<size_t>(dynBindings) * 2u * sizeof(uint32_t) + 7u) & ~size_t(7u);
		const size_t recsSize = (static_cast<size_t>(recCount) * sizeof(std::atomic<uint64_t>) + 7u) & ~size_t(7u);
		const size_t blockBytes = hdrSize + countsSize + recsSize;

		if (_rem < blockBytes) {
			const size_t slabSize = std::max<size_t>(4096u, blockBytes);
			auto slab = std::make_unique<uint8_t[]>(slabSize);
			_cur = slab.get();
			_rem = slabSize;
			_slabs.push_back(std::move(slab));
		}

		uint8_t* raw = _cur;
		_cur += blockBytes;
		_rem -= blockBytes;

		auto* hdr = new (raw) MVKDescriptorSetSamplerRecords();
		hdr->dynamicBindingCount = dynBindings;
		hdr->recordCount = recCount;
		hdr->nonZeroElementCounts = dynBindings ? reinterpret_cast<uint32_t*>(raw + hdrSize) : nullptr;
		if (hdr->nonZeroElementCounts) {
			memset(hdr->nonZeroElementCounts, 0, static_cast<size_t>(dynBindings) * 2u * sizeof(uint32_t));
		}
		hdr->records = recCount ? new (raw + hdrSize + countsSize) std::atomic<uint64_t>[recCount]() : nullptr;
		if (hdr->records) {
			for (uint32_t i = 0; i < recCount; i++) {
				hdr->records[i].store(0, std::memory_order_relaxed);
			}
		}
		if (mvkDescTestForceIOSurfReaderLock()) {
			hdr->ioSurfaceStageMask.store(kMVKIOSurfForceReaderLockBit, std::memory_order_release);
		}
		hdr->recordRevision.store(initialRevision, std::memory_order_release);
		_allBlocks.push_back(hdr);
		return hdr;
	}

	std::mutex _lock;
	std::vector<std::unique_ptr<uint8_t[]>> _slabs MVK_GUARDED_BY(_lock);
	std::vector<MVKDescriptorSetSamplerRecords*> _allBlocks MVK_GUARDED_BY(_lock);
	std::vector<MVKDescriptorSetSamplerRecords*> _freeBlocks MVK_GUARDED_BY(_lock);
	uint8_t* _cur MVK_GUARDED_BY(_lock) = nullptr;
	size_t _rem MVK_GUARDED_BY(_lock) = 0;
};

/**
 * Lazy on-demand 16 B-aligned CPU descriptor shadow arena owned by MVKDescriptorPool for
 * stage-scoped GS direct-bind Metal 3 sets . Zero bytes allocated on non-GS pools.
 */
class MVKDescriptorPoolGSCPUArena {
public:
	~MVKDescriptorPoolGSCPUArena() {
		reset();
	}

	char* allocate(size_t size) MVK_EXCLUDES(_lock) {
		if (!size || size > SIZE_MAX - 15u) { return nullptr; }
		const size_t alignedSize = (size + 15u) & ~size_t(15u);
		std::lock_guard<std::mutex> guard(_lock);
		for (auto& bucket : _freeBuckets) {
			if (bucket.size == alignedSize && !bucket.ptrs.empty()) {
				char* ptr = bucket.ptrs.back();
				bucket.ptrs.pop_back();
				return ptr;
			}
		}
		if (_rem < alignedSize) {
			const size_t slabSize = std::max<size_t>(4096u, alignedSize);
			char* raw = static_cast<char*>(::operator new(slabSize, std::align_val_t(16), std::nothrow));
			if (!raw) { return nullptr; }
			_slabs.push_back(raw);
			_cur = raw;
			_rem = slabSize;
		}
		char* ptr = _cur;
		_cur += alignedSize;
		_rem -= alignedSize;
		return ptr;
	}

	void recycle(char* ptr, size_t size) MVK_EXCLUDES(_lock) {
		if (!ptr || !size) { return; }
		const size_t alignedSize = (size + 15u) & ~size_t(15u);
		std::lock_guard<std::mutex> guard(_lock);
		for (auto& bucket : _freeBuckets) {
			if (bucket.size == alignedSize) {
				bucket.ptrs.push_back(ptr);
				return;
			}
		}
		_freeBuckets.push_back({ alignedSize, { ptr } });
	}

	void reset() MVK_EXCLUDES(_lock) {
		std::vector<char*> slabsToFree;
		{
			std::lock_guard<std::mutex> guard(_lock);
			slabsToFree.swap(_slabs);
			_freeBuckets.clear();
			_cur = nullptr;
			_rem = 0;
		}
		for (char* raw : slabsToFree) {
			::operator delete(raw, std::align_val_t(16));
		}
	}

private:
	struct FreeBucket {
		size_t size = 0;
		std::vector<char*> ptrs;
	};
	std::mutex _lock;
	std::vector<char*> _slabs MVK_GUARDED_BY(_lock);
	std::vector<FreeBucket> _freeBuckets MVK_GUARDED_BY(_lock);
	char* _cur MVK_GUARDED_BY(_lock) = nullptr;
	size_t _rem MVK_GUARDED_BY(_lock) = 0;
};

static void setDynamicSamplerRecordElement(
	const MVKDescriptorSetLayout* layout,
	MVKDescriptorSet* set,
	const MVKDescriptorSetLayoutSamplerBindingInfo& sb,
	uint32_t elemIdx,
	MVKSamplerRecord newRec,
	MVKDescriptorPool*& knownPool,
	MVKPushSamplerRecordsAllocFn pushAllocFn = nullptr,
	void* pushAllocCtx = nullptr)
{
	uint32_t maxElem = sb.isVariable ? set->variableDescriptorCount : sb.descriptorCount;
	if (elemIdx >= maxElem) {
		return;
	}
	MVKDescriptorSetSamplerRecords* sr = set->getColdRecords();
	if (!sr) {
		if (!newRec.isNonZero()) {
			return;
		}
		if (pushAllocFn) {
			sr = pushAllocFn(pushAllocCtx, layout, set);
		} else {
			if (!knownPool) { knownPool = layout->getDevice()->findDescriptorPool(set); }
			if (knownPool) {
				sr = knownPool->allocateSamplerRecordsForSet(set);
			}
		}
		if (!sr) {
			return;
		}
	}

	uint32_t recIdx = sb.localRecordOffset + elemIdx;
	if (recIdx >= sr->recordCount || sb.dynamicOrdinal >= sr->dynamicBindingCount) {
		return;
	}

	if (sr->loadRecord(recIdx, std::memory_order_acquire) == newRec) {
		return;
	}

	MVKDevice* device = layout->getDevice();
	const bool usesLodBias = device->usesSamplerLodBiasLowering();
	const bool usesRed = device->usesSamplerReductionLowering();
	const bool hitBias = usesLodBias && ((newRec.loweringMask(true, false) & kMVKSamplerLowerLodBias) != 0);
	const bool hitRed = usesRed && ((newRec.loweringMask(false, true) & kMVKSamplerLowerReduction) != 0);
	if ((hitBias || hitRed) && !sb.isImmutableArray) {
		if (const auto* sInfo = layout->samplerInfo()) {
			const uint64_t bitMask = uint64_t(1) << std::min<uint32_t>(sb.dynamicOrdinal, 63u);
			if (hitBias) { device->noteObservedLodBiasBinding(sInfo->samplerLayoutHash, bitMask); }
			if (hitRed) { device->noteObservedReductionBinding(sInfo->samplerLayoutHash, bitMask); }
		}
	}
	if (pushAllocFn) {
		mvkApplySamplerRecordSlotUpdate(sr, sb.dynamicOrdinal, recIdx, newRec,
		                                usesLodBias, usesRed, device->nextSamplerRecordRevision());
		return;
	}
	if (!knownPool) { knownPool = device->findDescriptorPool(set); }
	if (knownPool) {
		knownPool->updateSamplerRecordSlot(sr, sb.dynamicOrdinal, recIdx, newRec, usesLodBias, usesRed);
	} else {
		mvkApplySamplerRecordSlotUpdate(sr, sb.dynamicOrdinal, recIdx, newRec,
		                                usesLodBias, usesRed, device->nextSamplerRecordRevision());
	}
}

static void writeDescriptorSetSamplerRecords(
	const MVKDescriptorSetLayout* layout,
	const MVKDescriptorBinding* binding,
	MVKDescriptorSet* set,
	const void* src, size_t srcStride, MVKDescriptorUpdateSourceType srcType,
	uint32_t start, uint32_t count,
	MVKPushSamplerRecordsAllocFn pushAllocFn = nullptr,
	void* pushAllocCtx = nullptr)
{
	if (srcType != MVKDescriptorUpdateSourceType::Sampler &&
	    srcType != MVKDescriptorUpdateSourceType::ImageSampler) {
		return;
	}
	if (!layout->getDevice()->hasCreatedNonZeroSamplerRecord()) {
		return;
	}
	const MVKDescriptorSetLayoutSamplerInfo* sInfo = layout->samplerInfo();
	if (!sInfo || sInfo->dynamicBindingCount == 0 || !count) {
		return;
	}

	MVKDescriptorPool* knownPool = nullptr;
	const MVKDescriptorBinding* bindingsBegin = layout->bindings().data();
	const size_t numBindings = layout->bindings().size();
	size_t bIdx = static_cast<size_t>(binding - bindingsBegin);
	while (bIdx < numBindings && start >= bindingsBegin[bIdx].descriptorCount) {
		start -= bindingsBegin[bIdx].descriptorCount;
		bIdx++;
	}
	while (bIdx < numBindings && count > 0) {
		const MVKDescriptorBinding& curBind = bindingsBegin[bIdx];
		if (!curBind.descriptorCount) {
			bIdx++;
			continue;
		}
		uint32_t avail = curBind.descriptorCount - start;
		uint32_t numWrite = std::min(count, avail);
		if (!curBind.hasImmutableSamplers()) {
			uint32_t sbIdx = sInfo->bindingIndexToSamplerInfo[bIdx];
			if (sbIdx != ~0u) {
				const auto& sb = sInfo->bindings[sbIdx];
				if (!sb.isConstant) {
					const char* curSrc = static_cast<const char*>(src);
					for (uint32_t i = 0; i < numWrite; i++, curSrc += srcStride) {
						auto* imgInfo = reinterpret_cast<const VkDescriptorImageInfo*>(curSrc);
						auto* samp = reinterpret_cast<MVKSampler*>(imgInfo->sampler);
						MVKSamplerRecord rec = samp ? samp->getSamplerRecord() : MVKSamplerRecord{};
						setDynamicSamplerRecordElement(layout, set, sb, start + i, rec, knownPool, pushAllocFn, pushAllocCtx);
					}
				}
			}
		}
		if (count <= numWrite) {
			break;
		}
		src = static_cast<const char*>(src) + numWrite * srcStride;
		count -= numWrite;
		start = 0;
		bIdx++;
	}
}

static inline id<MTLTexture> mvkGetRootIOSurfaceMTLTexture(id<MTLTexture> tex) {
	while (tex) {
		id<MTLTexture> parent = tex.parentTexture;
		if (!parent || parent == tex) { break; }
		tex = parent;
	}
	return tex;
}

static inline bool mvkIsIOSurfaceBackedTexture(id<MTLTexture> tex) {
	return tex != nil && mvkGetRootIOSurfaceMTLTexture(tex).iosurface != nil;
}

static inline bool mvkIsIOSurfaceCandidateDescriptorType(VkDescriptorType type) {
	switch (type) {
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
			return true;
		default:
			return false;
	}
}

static inline uint8_t mvkIsWritableDescriptorType(VkDescriptorType type) {
	return (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ? 1u : 0u;
}

static inline int mvkCompareIOSurfaceEntryKey(
	uint32_t aBinding, uint32_t aElem, uint8_t aPlane,
	uint32_t bBinding, uint32_t bElem, uint8_t bPlane)
{
	if (aBinding != bBinding) { return (aBinding < bBinding) ? -1 : 1; }
	if (aElem != bElem) { return (aElem < bElem) ? -1 : 1; }
	if (aPlane != bPlane) { return (aPlane < bPlane) ? -1 : 1; }
	return 0;
}

static inline MVKDescriptorSetIOSurfaceEntry copyIOSurfaceEntryRetained(
	const MVKDescriptorSet* ds,
	uint32_t binding,
	uint32_t elemIdx,
	uint32_t planeIdx)
{
	const MVKDescriptorSetSamplerRecords* sr = ds ? ds->getColdRecords() : nullptr;
	if (!sr || sr->ioSurfaceCountHint.load(std::memory_order_acquire) == 0) {
		return MVKDescriptorSetIOSurfaceEntry::Empty();
	}
	MVKUnfairLockGuard lock(sr->ioSurfaceLock);
	mvkRecordIOSurfWriterLockAcquired();
	if (sr->ioSurfaceCount == 0 || !sr->ioSurfaceEntries) {
		return MVKDescriptorSetIOSurfaceEntry::Empty();
	}
	uint32_t lo = 0, hi = sr->ioSurfaceCount;
	while (lo < hi) {
		uint32_t mid = lo + ((hi - lo) >> 1);
		const auto& e = sr->ioSurfaceEntries[mid];
		int cmp = mvkCompareIOSurfaceEntryKey(e.binding, e.elementIndex, e.planeIndex, binding, elemIdx, static_cast<uint8_t>(planeIdx));
		if (cmp < 0) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	if (lo < sr->ioSurfaceCount) {
		const auto& e = sr->ioSurfaceEntries[lo];
		if (e.binding == binding && e.elementIndex == elemIdx && e.planeIndex == static_cast<uint8_t>(planeIdx)) {
			MVKDescriptorSetIOSurfaceEntry hit = e;
			hit.retainPayload();
			return hit;
		}
	}
	return MVKDescriptorSetIOSurfaceEntry::Empty();
}

static void upsertOrEraseIOSurfaceEntry(
	const MVKDescriptorSetLayout* layout,
	MVKDescriptorSet* set,
	uint32_t binding,
	uint32_t elemIdx,
	uint8_t planeIdx,
	const MVKDescriptorSetIOSurfaceEntry& candidate,
	MVKPushSamplerRecordsAllocFn pushAllocFn,
	void* pushAllocCtx)
{
	MVKDescriptorSetSamplerRecords* sr = set->getColdRecords();
	const VkShaderStageFlags forceBit = mvkDescTestForceIOSurfReaderLock() ? kMVKIOSurfForceReaderLockBit : 0u;
	if (!candidate.hasPayload()) {
		if (!sr || sr->ioSurfaceCountHint.load(std::memory_order_acquire) == 0) {
			return;
		}
		MVKDescriptorSetIOSurfaceEntry oldEntry = MVKDescriptorSetIOSurfaceEntry::Empty();
		bool erased = false;
		{
			MVKUnfairLockGuard lock(sr->ioSurfaceLock);
			mvkRecordIOSurfWriterLockAcquired();
			if (sr->ioSurfaceCount == 0 || !sr->ioSurfaceEntries) {
				return;
			}
			uint32_t lo = 0, hi = sr->ioSurfaceCount;
			while (lo < hi) {
				uint32_t mid = lo + ((hi - lo) >> 1);
				const auto& e = sr->ioSurfaceEntries[mid];
				int cmp = mvkCompareIOSurfaceEntryKey(e.binding, e.elementIndex, e.planeIndex, binding, elemIdx, planeIdx);
				if (cmp < 0) {
					lo = mid + 1;
				} else {
					hi = mid;
				}
			}
			if (lo < sr->ioSurfaceCount) {
				auto& e = sr->ioSurfaceEntries[lo];
				if (e.binding == binding && e.elementIndex == elemIdx && e.planeIndex == planeIdx) {
					oldEntry = e;
					erased = true;
					uint32_t tail = sr->ioSurfaceCount - lo - 1;
					if (tail > 0) {
						memmove(&sr->ioSurfaceEntries[lo], &sr->ioSurfaceEntries[lo + 1],
						        tail * sizeof(MVKDescriptorSetIOSurfaceEntry));
					}
					sr->ioSurfaceCount--;
					VkShaderStageFlags ioMask = forceBit;
					VkShaderStageFlags swapMask = 0u;
					for (uint32_t i = 0; i < sr->ioSurfaceCount; i++) {
						const auto& cur = sr->ioSurfaceEntries[i];
						const VkShaderStageFlags sf = cur.stageFlags & ~kMVKIOSurfForceReaderLockBit;
						if (cur.isSwapchainView) { swapMask |= sf; } else { ioMask |= sf; }
					}
					sr->ioSurfaceCountHint.store(sr->ioSurfaceCount, std::memory_order_release);
					sr->ioSurfaceStageMask.store(ioMask, std::memory_order_release);
					sr->swapchainStageMask.store(swapMask, std::memory_order_release);
				}
			}
		}
		if (erased) {
			if (oldEntry.isSwapchainView) {
				sr->recordRevision.store(layout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
			}
			oldEntry.releasePayload();
		}
		return;
	}

	if (!sr) {
		if (pushAllocFn) {
			sr = pushAllocFn(pushAllocCtx, layout, set);
		} else if (MVKDescriptorPool* pool = layout->getDevice()->findDescriptorPool(set)) {
			sr = pool->allocateSamplerRecordsForSet(set);
		}
		if (!sr) {
			return;
		}
	}

	MVKDescriptorSetIOSurfaceEntry newEntry = candidate;
	newEntry.binding = binding;
	newEntry.elementIndex = elemIdx;
	newEntry.planeIndex = planeIdx;
	newEntry.stageFlags &= ~kMVKIOSurfForceReaderLockBit;
	newEntry._pad = 0;
	newEntry.retainPayload();

	MVKDescriptorSetIOSurfaceEntry entryToRelease = MVKDescriptorSetIOSurfaceEntry::Empty();
	bool mutatedSwapchain = false;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		mvkRecordIOSurfWriterLockAcquired();
		uint32_t lo = 0, hi = sr->ioSurfaceCount;
		while (lo < hi) {
			uint32_t mid = lo + ((hi - lo) >> 1);
			const auto& e = sr->ioSurfaceEntries[mid];
			int cmp = mvkCompareIOSurfaceEntryKey(e.binding, e.elementIndex, e.planeIndex, binding, elemIdx, planeIdx);
			if (cmp < 0) {
				lo = mid + 1;
			} else {
				hi = mid;
			}
		}
		if (lo < sr->ioSurfaceCount &&
		    sr->ioSurfaceEntries[lo].binding == binding &&
		    sr->ioSurfaceEntries[lo].elementIndex == elemIdx &&
		    sr->ioSurfaceEntries[lo].planeIndex == planeIdx) {
			auto& e = sr->ioSurfaceEntries[lo];
			entryToRelease = e;
			mutatedSwapchain = (e.isSwapchainView != 0) || (newEntry.isSwapchainView != 0);
			e = newEntry;
			VkShaderStageFlags ioMask = forceBit;
			VkShaderStageFlags swapMask = 0u;
			for (uint32_t i = 0; i < sr->ioSurfaceCount; i++) {
				const auto& cur = sr->ioSurfaceEntries[i];
				const VkShaderStageFlags sf = cur.stageFlags & ~kMVKIOSurfForceReaderLockBit;
				if (cur.isSwapchainView) { swapMask |= sf; } else { ioMask |= sf; }
			}
			sr->ioSurfaceCountHint.store(sr->ioSurfaceCount, std::memory_order_release);
			sr->ioSurfaceStageMask.store(ioMask, std::memory_order_release);
			sr->swapchainStageMask.store(swapMask, std::memory_order_release);
		} else {
			bool allocFailed = false;
			if (sr->ioSurfaceCount == sr->ioSurfaceCapacity) {
				uint32_t newCap = sr->ioSurfaceCapacity ? sr->ioSurfaceCapacity * 2u : 4u;
				auto* grown = static_cast<MVKDescriptorSetIOSurfaceEntry*>(
					std::realloc(sr->ioSurfaceEntries, static_cast<size_t>(newCap) * sizeof(MVKDescriptorSetIOSurfaceEntry)));
				if (!grown) {
					entryToRelease = newEntry;
					allocFailed = true;
				} else {
					sr->ioSurfaceEntries = grown;
					sr->ioSurfaceCapacity = newCap;
				}
			}
			if (!allocFailed) {
				uint32_t tail = sr->ioSurfaceCount - lo;
				if (tail > 0) {
					memmove(&sr->ioSurfaceEntries[lo + 1], &sr->ioSurfaceEntries[lo],
					        tail * sizeof(MVKDescriptorSetIOSurfaceEntry));
				}
				sr->ioSurfaceEntries[lo] = newEntry;
				sr->ioSurfaceCount++;
				sr->ioSurfaceCountHint.store(sr->ioSurfaceCount, std::memory_order_release);
				if (newEntry.isSwapchainView) {
					sr->swapchainStageMask.fetch_or(newEntry.stageFlags, std::memory_order_release);
					mutatedSwapchain = true;
				} else {
					sr->ioSurfaceStageMask.fetch_or(newEntry.stageFlags | forceBit, std::memory_order_release);
				}
			}
		}
	}
	if (mutatedSwapchain) {
		sr->recordRevision.store(layout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
	}
	if (entryToRelease.hasPayload()) {
		entryToRelease.releasePayload();
	}
}

static void syncDescriptorSetIOSurfaceEntries(
	const MVKDescriptorSetLayout* layout,
	const MVKDescriptorBinding* binding,
	MVKDescriptorSet* set,
	const void* src,
	size_t srcStride,
	MVKDescriptorUpdateSourceType srcType,
	uint32_t start,
	uint32_t count,
	MVKPushSamplerRecordsAllocFn pushAllocFn = nullptr,
	void* pushAllocCtx = nullptr,
	const MVKResolvedIOSurfTexList* ioSurfCache = nullptr,
	bool allowIOSurfTrack = true)
{
	if (!layout || !set || !count || !layout->hasIOSurfaceCandidateBindings()) {
		return;
	}
	MVKDevice* dev = layout->getDevice();
	if (!dev->hasResidencySet() && !dev->hasAnySwapchainImage()) {
		return;
	}
	assert(layout->argBufMode() != MVKArgumentBufferMode::ArgEncoder);
	const bool trackIOSurf = allowIOSurfTrack && dev->hasResidencySet();

	const MVKDescriptorBinding* bindingsBegin = layout->bindings().data();
	const size_t numBindings = layout->bindings().size();
	size_t bIdx = static_cast<size_t>(binding - bindingsBegin);
	while (bIdx < numBindings && start >= bindingsBegin[bIdx].descriptorCount) {
		start -= bindingsBegin[bIdx].descriptorCount;
		bIdx++;
	}
	const bool hasImageSrc = (src != nullptr) &&
	    (srcType == MVKDescriptorUpdateSourceType::Image ||
	     srcType == MVKDescriptorUpdateSourceType::ImageSampler);
	size_t ioSurfCacheIdx = 0;
	while (bIdx < numBindings && count > 0) {
		const MVKDescriptorBinding& curBind = bindingsBegin[bIdx];
		if (!curBind.descriptorCount) {
			bIdx++;
			continue;
		}
		uint32_t avail = curBind.descriptorCount - start;
		uint32_t numWrite = std::min(count, avail);
		const bool hasCPUBuf = (curBind.cpuLayout != MVKDescriptorCPULayout::None) && (set->cpuBuffer != nullptr);
		if (mvkIsIOSurfaceCandidateDescriptorType(curBind.descriptorType) && (hasImageSrc || hasCPUBuf)) {
			const uint32_t maxElem = (curBind.isVariable() && !layout->isPushDescriptorSetLayout())
				? set->variableDescriptorCount
				: curBind.descriptorCount;
			const size_t cpuStride = hasCPUBuf ? descriptorCPUSize(curBind.cpuLayout) : 0;
			const uint32_t maxSlots = hasCPUBuf
				? std::min<uint32_t>(3u, static_cast<uint32_t>(cpuStride / sizeof(id<MTLTexture>)))
				: 3u;
			const uint8_t writable = mvkIsWritableDescriptorType(curBind.descriptorType);
			const char* curSrc = hasImageSrc ? static_cast<const char*>(src) : nullptr;
			for (uint32_t i = 0; i < numWrite; i++) {
				uint32_t elemIdx = start + i;
				if (elemIdx >= maxElem) {
					break;
				}
				MVKImageView* imgView = nullptr;
				bool deferSwapchain = false;
				bool elemMayHaveIOSurf = false;
				if (hasImageSrc) {
					const auto* imgInfo = reinterpret_cast<const VkDescriptorImageInfo*>(curSrc + static_cast<size_t>(i) * srcStride);
					imgView = reinterpret_cast<MVKImageView*>(imgInfo->imageView);
					deferSwapchain = mvkShouldDeferSwapchainImageView(layout, imgView);
					elemMayHaveIOSurf = !deferSwapchain && trackIOSurf && (imgView ? imgView->mayHaveIOSurface() : false);
				} else if (trackIOSurf && hasCPUBuf) {
					elemMayHaveIOSurf = true;
				}
				if (!deferSwapchain && !elemMayHaveIOSurf) {
					MVKDescriptorSetSamplerRecords* curSR = set->getColdRecords();
					if (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_acquire) > 0) {
						for (uint32_t p = 0; p < 3u; p++) {
							upsertOrEraseIOSurfaceEntry(layout, set, curBind.binding, elemIdx, static_cast<uint8_t>(p),
							                            MVKDescriptorSetIOSurfaceEntry::Empty(), pushAllocFn, pushAllocCtx);
						}
					}
					continue;
				}
				// Recompute slots per plane: pushAllocFn on p==0 can resize _pushDescData.
				uint32_t elemPlaneCount = 1u;
				if (curBind.hasImmutableSamplers()) {
					MVKSampler* const* imm = layout->getImmutableSampler(curBind, elemIdx);
					if (imm && *imm && (*imm)->isYCBCR()) {
						elemPlaneCount = std::min<uint32_t>((*imm)->getPlaneCount(), maxSlots);
					}
				}
				elemPlaneCount = std::min<uint32_t>(elemPlaneCount, maxSlots);
				for (uint32_t p = 0; p < elemPlaneCount; p++) {
					const uint8_t planeIdx = static_cast<uint8_t>(p);
					if (deferSwapchain) {
						upsertOrEraseIOSurfaceEntry(
							layout, set, curBind.binding, elemIdx, planeIdx,
							MVKDescriptorSetIOSurfaceEntry::ForSwapchainView(imgView, curBind.binding, elemIdx, curBind.stageFlags, planeIdx, writable),
							pushAllocFn, pushAllocCtx);
						if (!pushAllocFn && planeIdx == 0 && imgView) {
							imgView->prewarmAcquiredSwapchainDrawable();
						}
						continue;
					}
					id<MTLTexture> tex = nil;
					if (hasCPUBuf) {
						const char* elemPtr = set->cpuBuffer + curBind.cpuOffset + elemIdx * cpuStride;
						tex = reinterpret_cast<id<MTLTexture> const*>(elemPtr)[p];
					} else if (imgView) {
						bool foundCached = false;
						if (ioSurfCache) {
							for (size_t k = ioSurfCacheIdx, n = ioSurfCache->size(); k < n; k++) {
								const auto& entry = (*ioSurfCache)[k];
								if (entry.view == imgView && entry.plane == planeIdx) {
									tex = entry.tex;
									ioSurfCacheIdx = k + 1;
									foundCached = true;
									break;
								}
							}
						}
						if (!foundCached) {
							tex = imgView->getMTLTexture(planeIdx);
						}
					}
					id<MTLTexture> ioTex = mvkIsIOSurfaceBackedTexture(tex) ? tex : nil;
					MVKDescriptorSetIOSurfaceEntry candidate = ioTex
						? MVKDescriptorSetIOSurfaceEntry::ForIOSurface(ioTex, curBind.binding, elemIdx, curBind.stageFlags, planeIdx, writable)
						: MVKDescriptorSetIOSurfaceEntry::Empty();
					upsertOrEraseIOSurfaceEntry(layout, set, curBind.binding, elemIdx, planeIdx,
					                            candidate, pushAllocFn, pushAllocCtx);
				}
				MVKDescriptorSetSamplerRecords* curSR = set->getColdRecords();
				if (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_acquire) > 0) {
					for (uint32_t p = elemPlaneCount; p < 3u; p++) {
						upsertOrEraseIOSurfaceEntry(layout, set, curBind.binding, elemIdx, static_cast<uint8_t>(p),
						                            MVKDescriptorSetIOSurfaceEntry::Empty(), pushAllocFn, pushAllocCtx);
					}
				}
			}
		}
		if (count <= numWrite) {
			break;
		}
		if (src) {
			src = static_cast<const char*>(src) + numWrite * srcStride;
		}
		count -= numWrite;
		start = 0;
		bIdx++;
	}
}

static void copyDescriptorSetIOSurfaceEntries(
	const MVKDescriptorSetLayout* srcLayout,
	const MVKDescriptorBinding* origSrcBinding,
	const MVKDescriptorSet* srcSet,
	uint32_t srcArrayElement,
	const MVKDescriptorSetLayout* dstLayout,
	const MVKDescriptorBinding* origDstBinding,
	MVKDescriptorSet* dstSet,
	uint32_t dstArrayElement,
	uint32_t origCount)
{
	if (!srcLayout || !dstLayout || !srcSet || !dstSet || !origCount ||
	    !dstLayout->hasIOSurfaceCandidateBindings()) {
		return;
	}
	MVKDevice* dev = dstLayout->getDevice();
	if (!dev->hasResidencySet() && !dev->hasAnySwapchainImage()) {
		return;
	}
	assert(dstLayout->argBufMode() != MVKArgumentBufferMode::ArgEncoder);

	const MVKDescriptorSetSamplerRecords* initSrcSR = srcSet->getColdRecords();
	const MVKDescriptorSetSamplerRecords* initDstSR = dstSet->getColdRecords();
	if ((!initSrcSR || initSrcSR->ioSurfaceCountHint.load(std::memory_order_acquire) == 0) &&
	    (!initDstSR || initDstSR->ioSurfaceCountHint.load(std::memory_order_acquire) == 0)) {
		return;
	}

	const MVKDescriptorBinding* srcBegin = srcLayout->bindings().data();
	const size_t srcNumBindings = srcLayout->bindings().size();
	const MVKDescriptorBinding* dstBegin = dstLayout->bindings().data();
	const size_t dstNumBindings = dstLayout->bindings().size();
	size_t sIdx = static_cast<size_t>(origSrcBinding - srcBegin);
	size_t dIdx = static_cast<size_t>(origDstBinding - dstBegin);
	uint32_t sStart = srcArrayElement;
	uint32_t dStart = dstArrayElement;
	uint32_t remCount = origCount;
	while (sIdx < srcNumBindings && sStart >= srcBegin[sIdx].descriptorCount) {
		sStart -= srcBegin[sIdx].descriptorCount;
		sIdx++;
	}
	while (dIdx < dstNumBindings && dStart >= dstBegin[dIdx].descriptorCount) {
		dStart -= dstBegin[dIdx].descriptorCount;
		dIdx++;
	}
	while (sIdx < srcNumBindings && dIdx < dstNumBindings && remCount > 0) {
		while (sIdx < srcNumBindings && !srcBegin[sIdx].descriptorCount) { sIdx++; }
		while (dIdx < dstNumBindings && !dstBegin[dIdx].descriptorCount) { dIdx++; }
		if (sIdx >= srcNumBindings || dIdx >= dstNumBindings) { break; }

		const MVKDescriptorBinding& sBind = srcBegin[sIdx];
		const MVKDescriptorBinding& dBind = dstBegin[dIdx];
		uint32_t sRem = sBind.descriptorCount - sStart;
		uint32_t dRem = dBind.descriptorCount - dStart;
		uint32_t step = std::min(remCount, std::min(sRem, dRem));

		const bool dstCand = mvkIsIOSurfaceCandidateDescriptorType(dBind.descriptorType);
		const MVKDescriptorSetSamplerRecords* curDstSR = dstSet->getColdRecords();
		if (dstCand || (curDstSR && curDstSR->ioSurfaceCountHint.load(std::memory_order_acquire) > 0)) {
			const bool srcCand = mvkIsIOSurfaceCandidateDescriptorType(sBind.descriptorType);
			const uint8_t dstWritable = mvkIsWritableDescriptorType(dBind.descriptorType);
			const uint32_t dstMaxElem = (dBind.isVariable() && !dstLayout->isPushDescriptorSetLayout())
				? dstSet->variableDescriptorCount
				: dBind.descriptorCount;
			for (uint32_t i = 0; i < step; i++) {
				uint32_t dstElem = dStart + i;
				if (dstElem >= dstMaxElem) {
					break;
				}
				for (uint8_t p = 0; p < 3u; p++) {
					MVKDescriptorSetIOSurfaceEntry srcHit = (dstCand && srcCand)
						? copyIOSurfaceEntryRetained(srcSet, sBind.binding, sStart + i, p)
						: MVKDescriptorSetIOSurfaceEntry::Empty();
					MVKDescriptorSetIOSurfaceEntry dstEntry = srcHit;
					if (dstEntry.hasPayload()) {
						dstEntry.binding = dBind.binding;
						dstEntry.elementIndex = dstElem;
						dstEntry.planeIndex = p;
						dstEntry.stageFlags = dBind.stageFlags & ~kMVKIOSurfForceReaderLockBit;
						dstEntry.isWritable = dstWritable;
						dstEntry._pad = 0;
					}
					upsertOrEraseIOSurfaceEntry(dstLayout, dstSet, dBind.binding, dstElem, p, dstEntry, nullptr, nullptr);
					if (dstEntry.hasPayload() && dstEntry.isSwapchainView && p == 0 && dstEntry.swapchainImageView) {
						dstEntry.swapchainImageView->prewarmAcquiredSwapchainDrawable();
					}
					srcHit.releasePayload();
				}
			}
		}

		remCount -= step;
		if (!remCount) { break; }
		sStart += step;
		if (step == sRem) { sStart = 0; sIdx++; }
		dStart += step;
		if (step == dRem) { dStart = 0; dIdx++; }
	}
}

static void writeDescriptorSetBinding(
	const MVKDescriptorSetLayout* layout,
	const MVKDescriptorBinding* binding, const MVKDescriptorSet* set, id<MTLArgumentEncoder> enc,
	const void* src, MVKDescriptorUpdateSourceType type, size_t stride,
	uint32_t start, uint32_t count)
{
	const bool hasCPU = (binding->cpuLayout != MVKDescriptorCPULayout::None) && (set->cpuBuffer != nullptr);
	const bool gsMetal3IOSurfDedup = hasCPU &&
	                                 layout->argBufMode() == MVKArgumentBufferMode::Metal3 &&
	                                 layout->hasGeometryDirectBindBindings() &&
	                                 !mvkDescTestForceMetal3CPUBuffer() &&
	                                 (type == MVKDescriptorUpdateSourceType::Image || type == MVKDescriptorUpdateSourceType::ImageSampler);
	bool sawSwapchainView = false;
	if (hasCPU && !gsMetal3IOSurfDedup) {
		char* cpuBuffer = set->cpuBuffer + binding->cpuOffset;
		sawSwapchainView |= writeDescriptorSetCPUBufferDispatch(layout, *binding, cpuBuffer, src, stride, type, start, count);
	}
	switch (layout->argBufMode()) {
		case MVKArgumentBufferMode::Off:
			if (layout->hasSamplerRecordBindings()) {
				writeDescriptorSetSamplerRecords(layout, binding, const_cast<MVKDescriptorSet*>(set), src, stride, type, start, count);
			}
			if (layout->hasIOSurfaceCandidateBindings()) {
				const MVKDescriptorSetSamplerRecords* curSR = set->getColdRecords();
				if (__builtin_expect(sawSwapchainView, 0) ||
				    (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_relaxed) != 0)) {
					syncDescriptorSetIOSurfaceEntries(layout, binding, const_cast<MVKDescriptorSet*>(set),
					                                  src, stride, type, start, count,
					                                  nullptr, nullptr, nullptr, /*allowIOSurfTrack=*/false);
				}
			}
			break; // No GPU buffer
		case MVKArgumentBufferMode::ArgEncoder:
			writeDescriptorSetGPUBuffer<MVKArgumentBufferMode::ArgEncoder>(layout, binding, set, src, stride, type, enc, start, count);
			break;
		case MVKArgumentBufferMode::Metal3: {
			const bool trackIOSurf = layout->hasIOSurfaceCandidateBindings() && layout->getDevice()->hasResidencySet();
			MVKResolvedIOSurfTexList ioSurfCache;
			MVKResolvedIOSurfTexList* pIOSurfCache =
				((gsMetal3IOSurfDedup || (trackIOSurf && !hasCPU)) &&
				 (type == MVKDescriptorUpdateSourceType::Image || type == MVKDescriptorUpdateSourceType::ImageSampler))
				? &ioSurfCache : nullptr;
			writeDescriptorSetGPUBuffer<MVKArgumentBufferMode::Metal3    >(layout, binding, set, src, stride, type, enc, start, count, pIOSurfCache, &sawSwapchainView);
			if (gsMetal3IOSurfDedup) {
				char* cpuBuffer = set->cpuBuffer + binding->cpuOffset;
				sawSwapchainView |= writeDescriptorSetCPUBufferDispatch(layout, *binding, cpuBuffer, src, stride, type, start, count, pIOSurfCache);
			}
			if (layout->hasSamplerRecordBindings()) {
				writeDescriptorSetSamplerRecords(layout, binding, const_cast<MVKDescriptorSet*>(set), src, stride, type, start, count);
			}
			if (layout->hasIOSurfaceCandidateBindings()) {
				const MVKDescriptorSetSamplerRecords* curSR = set->getColdRecords();
				if (trackIOSurf ||
				    __builtin_expect(sawSwapchainView, 0) ||
				    (curSR && curSR->ioSurfaceCountHint.load(std::memory_order_relaxed) != 0)) {
					syncDescriptorSetIOSurfaceEntries(layout, binding, const_cast<MVKDescriptorSet*>(set),
					                                  src, stride, type, start, count,
					                                  nullptr, nullptr, pIOSurfCache, trackIOSurf);
				}
			}
			break;
		}
	}
	if (layout->argBufMode() != MVKArgumentBufferMode::ArgEncoder) {
		if (MVKDescriptorSetSamplerRecords* sr = set->getColdRecords()) {
			if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
				sr->recordRevision.store(layout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
			}
		}
	}
}

/**
 * Encode the bindings from cpu binding table entry `src` to the given argument encoder.
 *
 * The resources are live checked before use, since Vulkan doesn't require resources to be valid during copy.
 */
template <MVKDescriptorGPULayout Layout>
static void copyArgBuf(MVKDevice* device, id<MTLArgumentEncoder> enc,
                       const char* src, size_t srcStride,
                       uint32_t start, uint32_t count,
                       size_t bufferOffsetOffset = 0)
{
	for (uint32_t i = 0; i < count; i++, src += srcStride) {
		if constexpr (Layout == MVKDescriptorGPULayout::Texture) {
			id<MTLTexture> tex = *reinterpret_cast<const id<MTLTexture>*>(src);
			[enc setTexture:tex && device->getLiveResources().isLive(tex) ? tex : nil atIndex:start + i];
		} else if constexpr (Layout == MVKDescriptorGPULayout::Sampler) {
			id<MTLSamplerState> samp = *reinterpret_cast<const id<MTLSamplerState>*>(src);
			[enc setSamplerState:samp && device->getLiveResources().isLive(samp) ? samp : nil atIndex:start + i];
		} else if constexpr (Layout == MVKDescriptorGPULayout::Buffer) {
			id<MTLBuffer> buf = *reinterpret_cast<const id<MTLBuffer>*>(src);
			uint64_t offset = *reinterpret_cast<const uint64_t*>(src + bufferOffsetOffset);
			if (buf) {
				auto live = device->getLiveResources().isLive(buf);
				[enc setBuffer:live ? buf : nil offset:live ? offset : 0 atIndex:start + i];
			} else {
				[enc setBuffer:nil offset:0 atIndex:start + i];
			}
		} else if constexpr (Layout == MVKDescriptorGPULayout::AccelStruct) {
			auto* as = *reinterpret_cast<MVKAccelerationStructure* const*>(src);
			*reinterpret_cast<uint64_t*>([enc constantDataAtIndex:start + i]) = mvkAccelStructSlotAddress(as, device->getNullAccelerationStructureAddress());
			//  : never 0 — a null CPU slot copies as the device's null range. ArgEncoder
			// mode only, so VERIFIED BY READING (no machine here runs MTLArgumentEncoder sets).
			// inline-header layout: the CPU slot holds the MVKAccelerationStructure*; the ArgEncoder
			// slot is a ulong written through constantDataAtIndex:. Vulkan lets a copied
			// descriptor name a destroyed structure as long as it is never used, so the
			// address is read without touching the object beyond the one virtual-free call
			// every other path makes (the same unretained-pointer class as before).
		} else {
			static_assert(Layout != Layout, "Other layouts are unsupported");
		}
	}
}

static void copyDescriptorSetBinding(
	const MVKDescriptorSetLayout* dstLayout,
	const MVKDescriptorBinding* srcBinding, const MVKDescriptorSet* srcSet, id<MTLArgumentEncoder> srcEnc,
	const MVKDescriptorBinding* dstBinding, const MVKDescriptorSet* dstSet, id<MTLArgumentEncoder> dstEnc,
	uint32_t srcArrayElement, uint32_t dstArrayElement, uint32_t count)
{
	const MVKDescriptorBinding* origSrcBinding = srcBinding, *origDstBinding = dstBinding; const uint32_t origCount = count;
	MVKArgumentBufferMode argBufMode = dstLayout->argBufMode();
	assert(argBufMode == MVKArgumentBufferMode::Metal3 ||
	       srcBinding->cpuLayout == dstBinding->cpuLayout ||
	       srcBinding->cpuLayout == MVKDescriptorCPULayout::None ||
	       dstBinding->cpuLayout == MVKDescriptorCPULayout::None);
	assert(srcBinding->gpuLayout == dstBinding->gpuLayout);
	MVKDescriptorCPULayout cpu = srcBinding->cpuLayout;
	const bool singleBindingCopy =
		srcArrayElement <= origSrcBinding->descriptorCount &&
		origCount <= origSrcBinding->descriptorCount - srcArrayElement &&
		dstArrayElement <= origDstBinding->descriptorCount &&
		origCount <= origDstBinding->descriptorCount - dstArrayElement;
	bool cpuCopied = false;
	if ((argBufMode != MVKArgumentBufferMode::Metal3 || singleBindingCopy) && cpu != MVKDescriptorCPULayout::None && cpu == origDstBinding->cpuLayout && srcSet->cpuBuffer && dstSet->cpuBuffer) {
		size_t stride = descriptorCPUSize(cpu);
		char* src = srcSet->cpuBuffer + srcBinding->cpuOffset + srcArrayElement * stride;
		char* dst = dstSet->cpuBuffer + dstBinding->cpuOffset + dstArrayElement * stride;
		memcpy(dst, src, count * stride);
		cpuCopied = true;
	}
	MVKDescriptorGPULayout gpu = srcBinding->gpuLayout;
	if (gpu != MVKDescriptorGPULayout::None) {
		if (canUseFastPathUpdate(gpu, argBufMode)) {
			if (argBufMode != MVKArgumentBufferMode::ArgEncoder) {
				// Nice and easy
				size_t stride = descriptorGPUSizeMetal3(gpu);
				char* src = srcSet->gpuBuffer + srcBinding->gpuOffset + srcArrayElement * stride;
				char* dst = dstSet->gpuBuffer + dstBinding->gpuOffset + dstArrayElement * stride;
				memcpy(dst, src, count * stride);
			} else {
				// Argument buffers aren't designed for copying, grab from the CPU buffer
				assert(cpu != MVKDescriptorCPULayout::None);
				size_t cpuStride = descriptorCPUSize(cpu);
				MVKDevice* dev = dstLayout->getDevice();
				char* src = srcSet->cpuBuffer + srcBinding->cpuOffset + srcArrayElement * cpuStride;
				uint32_t dst = dstBinding->argBufID + dstArrayElement * descriptorGPUBindingStride(gpu);
				switch (gpu) {
					case MVKDescriptorGPULayout::None:
						break;

					case MVKDescriptorGPULayout::Texture:
						// Texture always comes first, so layout doesn't matter
						copyArgBuf<MVKDescriptorGPULayout::Texture>(dev, dstEnc, src, cpuStride, dst, count);
						break;

					case MVKDescriptorGPULayout::Sampler:
						assert(cpu == MVKDescriptorCPULayout::OneID || cpu == MVKDescriptorCPULayout::OneIDMeta);
						if (!dstBinding->hasImmutableSamplers())
							copyArgBuf<MVKDescriptorGPULayout::Sampler>(dev, dstEnc, src, cpuStride, dst, count);
						break;

					case MVKDescriptorGPULayout::Buffer:
					case MVKDescriptorGPULayout::BufferAuxSize: {
						size_t offsetOffset;
						if (cpu == MVKDescriptorCPULayout::TwoID2Meta) {
							src += offsetof(MVKCPUDescriptorTwoID2Meta, b); // Buffer is always second ID
							offsetOffset = offsetof(MVKCPUDescriptorTwoID2Meta, offset) - offsetof(MVKCPUDescriptorTwoID2Meta, b);
						} else {
							assert(cpu == MVKDescriptorCPULayout::OneID2Meta);
							offsetOffset = offsetof(MVKCPUDescriptorOneID2Meta, offset);
						}
						copyArgBuf<MVKDescriptorGPULayout::Buffer>(dev, dstEnc, src, cpuStride, dst, count, offsetOffset);
						break;
					}

					case MVKDescriptorGPULayout::AccelStruct:
						assert(cpu == MVKDescriptorCPULayout::OneID);
						copyArgBuf<MVKDescriptorGPULayout::AccelStruct>(dev, dstEnc, src, cpuStride, dst, count);
						break;

					case MVKDescriptorGPULayout::BufferSized:
					case MVKDescriptorGPULayout::InlineData:
					case MVKDescriptorGPULayout::TexBufSoA:
					case MVKDescriptorGPULayout::TexSampSoA:
					case MVKDescriptorGPULayout::Tex2SampSoA:
					case MVKDescriptorGPULayout::Tex3SampSoA:
					case MVKDescriptorGPULayout::PlanarTex2SampSoA:
					case MVKDescriptorGPULayout::PlanarTex3SampSoA:
					case MVKDescriptorGPULayout::OutlinedData:
						assert(0); // Not fast path
				}
			}
			// a texel-buffer binding carries a `spvDescMeta` record too (the residual texel
			// ⚠ : the image-class half of this is gone. A texel buffer's residual and
			// every image's null bit each gave an image-class binding a record a COPY had to
			// bring across; neither feature exists now, so only BUFFER layouts carry one.
			if (needsAuxBuf(gpu)) {
				// Copy aux buffer data
				char* src = srcSet->gpuBuffer + srcSet->auxIndices[srcBinding->auxIndex] + srcArrayElement * sizeof(MVKDescriptorGPUMeta);
				char* dst = dstSet->gpuBuffer + dstSet->auxIndices[dstBinding->auxIndex] + dstArrayElement * sizeof(MVKDescriptorGPUMeta);
				memcpy(dst, src, count * sizeof(MVKDescriptorGPUMeta));
			}
		} else {
			uint32_t srcStart = srcArrayElement;
			uint32_t dstStart = dstArrayElement;
			while (srcStart > srcBinding->descriptorCount) {
				srcStart -= srcBinding->descriptorCount;
				advanceBinding(&srcBinding);
			}
			while (dstStart > dstBinding->descriptorCount) {
				dstStart -= dstBinding->descriptorCount;
				advanceBinding(&dstBinding);
			}
			while (true) {
				uint32_t srcRemaining = srcBinding->descriptorCount - srcStart;
				uint32_t dstRemaining = dstBinding->descriptorCount - dstStart;
				uint32_t copyCount = std::min(count, std::min(srcRemaining, dstRemaining));

				if (gpu == MVKDescriptorGPULayout::OutlinedData) {
					char* src = srcSet->gpuBuffer + srcSet->auxIndices[srcBinding->auxIndex] + srcStart;
					char* dst = dstSet->gpuBuffer + dstSet->auxIndices[dstBinding->auxIndex] + dstStart;
					memcpy(dst, src, copyCount);
					// and the destination's `spvDescMeta` record. It is WRITTEN from the
					// destination binding's own byte count rather than copied from the source,
					// because the two layouts are only required to agree on the descriptor TYPE.
					if (dstBinding->hasIUBMeta()) {
						auto* meta = reinterpret_cast<MVKDescriptorGPUMeta*>(
							dstSet->gpuBuffer + dstSet->auxIndices[dstBinding->auxIndex + 1]);
						*meta = mvkBufferDescriptorMeta(dstBinding->descriptorCount);
					}
				} else if (gpu == MVKDescriptorGPULayout::InlineData) {
					assert(argBufMode == MVKArgumentBufferMode::ArgEncoder); // Otherwise this would be fast path
					char* dst = static_cast<char*>([dstEnc constantDataAtIndex:dstBinding->argBufID]) + dstStart;
					void* src;
					if (srcSet == dstSet) {
						src = [dstEnc constantDataAtIndex:srcBinding->argBufID];
					} else if (srcEnc == dstEnc) {
						// Both encoders are the same, so we need to swap the argument buffer out
						[dstEnc setArgumentBuffer:srcSet->gpuBufferObject offset:srcSet->gpuBufferOffset];
						src = [dstEnc constantDataAtIndex:srcBinding->argBufID];
						[dstEnc setArgumentBuffer:dstSet->gpuBufferObject offset:dstSet->gpuBufferOffset];
					} else {
						src = [srcEnc constantDataAtIndex:srcBinding->argBufID];
					}
					memcpy(dst, static_cast<char*>(src) + srcStart, copyCount);
				} else if (argBufMode != MVKArgumentBufferMode::ArgEncoder) {
					// All these are SoA with textures as the first element
					size_t elemSize = sizeof(uint64_t);
					uint32_t elems = 0;
					switch (gpu) {
						case MVKDescriptorGPULayout::TexBufSoA:   elems = 2; break;
						case MVKDescriptorGPULayout::TexSampSoA:  elems = 2; break;
						case MVKDescriptorGPULayout::Tex2SampSoA:       elems = 3; break;
						case MVKDescriptorGPULayout::Tex3SampSoA:       elems = 4; break;
						case MVKDescriptorGPULayout::PlanarTex2SampSoA: elemSize = sizeof(uint64_t) * 2; elems = 2; break;
						case MVKDescriptorGPULayout::PlanarTex3SampSoA: elemSize = sizeof(uint64_t) * 3; elems = 2; break;

						case MVKDescriptorGPULayout::None:
						case MVKDescriptorGPULayout::Texture:
						case MVKDescriptorGPULayout::Sampler:
						case MVKDescriptorGPULayout::Buffer:
						case MVKDescriptorGPULayout::AccelStruct:
						case MVKDescriptorGPULayout::InlineData:
						case MVKDescriptorGPULayout::BufferAuxSize:
						case MVKDescriptorGPULayout::BufferSized:
						case MVKDescriptorGPULayout::OutlinedData:
							assert(0); // Handled elsewhere
					}
					if (srcBinding->hasImmutableSamplers())
						elems--; // Don't copy immutable samplers, they're pre-written and shouldn't be touched.
					char* src = srcSet->gpuBuffer + srcBinding->gpuOffset + srcStart * elemSize;
					char* dst = dstSet->gpuBuffer + dstBinding->gpuOffset + dstStart * elemSize;
					size_t srcAdvance = srcBinding->descriptorCount * elemSize;
					size_t dstAdvance = dstBinding->descriptorCount * elemSize;
					for (uint32_t i = 0; i < elems; i++, src += srcAdvance, dst += dstAdvance)
						memcpy(dst, src, copyCount * elemSize);
				} else {
					// All these are SoA with textures as the first element
					uint32_t ntex = 0;
					switch (gpu) {
						case MVKDescriptorGPULayout::TexBufSoA:   ntex = 1; break;
						case MVKDescriptorGPULayout::TexSampSoA:  ntex = 1; break;
						case MVKDescriptorGPULayout::Tex2SampSoA: ntex = 2; break;
						case MVKDescriptorGPULayout::Tex3SampSoA: ntex = 3; break;

						case MVKDescriptorGPULayout::None:
						case MVKDescriptorGPULayout::Texture:
						case MVKDescriptorGPULayout::Sampler:
						case MVKDescriptorGPULayout::Buffer:
						case MVKDescriptorGPULayout::AccelStruct:
						case MVKDescriptorGPULayout::InlineData:
						case MVKDescriptorGPULayout::BufferAuxSize:
						case MVKDescriptorGPULayout::BufferSized:
						case MVKDescriptorGPULayout::PlanarTex2SampSoA:
						case MVKDescriptorGPULayout::PlanarTex3SampSoA:
						case MVKDescriptorGPULayout::OutlinedData:
							assert(0); // Handled elsewhere
					}

					size_t cpuStride = descriptorCPUSize(cpu);
					MVKDevice* dev = dstLayout->getDevice();
					char* src = srcSet->cpuBuffer + srcBinding->cpuOffset + srcStart * cpuStride;
					uint32_t dst = dstBinding->argBufID + dstStart;
					for (uint32_t i = 0; i < ntex; i++, dst += dstBinding->descriptorCount)
						copyArgBuf<MVKDescriptorGPULayout::Texture>(dev, dstEnc, src + i * sizeof(id), cpuStride, dst, copyCount);
					if (!dstBinding->hasImmutableSamplers()) {
						assert(gpu == MVKDescriptorGPULayout::TexBufSoA || gpu == MVKDescriptorGPULayout::TexSampSoA); // All multiplane descriptors use immutable samplers
						if (gpu == MVKDescriptorGPULayout::TexBufSoA) {
							assert(cpu == MVKDescriptorCPULayout::TwoID2Meta);
							size_t offsetOffset = offsetof(MVKCPUDescriptorTwoID2Meta, offset) - sizeof(id);
							copyArgBuf<MVKDescriptorGPULayout::Buffer>(dev, dstEnc, src + sizeof(id), cpuStride, dst, copyCount, offsetOffset);
						} else {
							copyArgBuf<MVKDescriptorGPULayout::Sampler>(dev, dstEnc, src + sizeof(id), cpuStride, dst, copyCount);
						}
					}
				}

				count -= copyCount;
				if (!count)
					break;

				srcStart += copyCount;
				if (copyCount == srcRemaining) {
					srcStart = 0;
					for (advanceBinding(&srcBinding); !srcBinding->descriptorCount; advanceBinding(&srcBinding))
						;
				}
				dstStart += copyCount;
				if (copyCount == dstRemaining) {
					dstStart = 0;
					for (advanceBinding(&dstBinding); !dstBinding->descriptorCount; advanceBinding(&dstBinding))
						;
				}
			}
		}
	}

	if (argBufMode != MVKArgumentBufferMode::ArgEncoder && dstLayout->hasSamplerRecordBindings() && origCount > 0) {
		const MVKDescriptorSetLayout* srcLayout = srcSet->layout;
		const MVKDescriptorSetLayoutSamplerInfo* srcInfo = srcLayout->samplerInfo();
		const MVKDescriptorSetLayoutSamplerInfo* dstInfo = dstLayout->samplerInfo();
		if (dstInfo && dstInfo->dynamicBindingCount > 0) {
			MVKDescriptorSet* mutableDstSet = const_cast<MVKDescriptorSet*>(dstSet);
			MVKDescriptorPool* dstPool = nullptr;
			const MVKDescriptorSetSamplerRecords* srcSR = srcSet->getColdRecords();
			bool copiedDynamicSampler = false;
			const MVKDescriptorBinding* srcBegin = srcLayout->bindings().data();
			const size_t srcNumBindings = srcLayout->bindings().size();
			const MVKDescriptorBinding* dstBegin = dstLayout->bindings().data();
			const size_t dstNumBindings = dstLayout->bindings().size();
			size_t sIdx = static_cast<size_t>(origSrcBinding - srcBegin);
			size_t dIdx = static_cast<size_t>(origDstBinding - dstBegin);
			uint32_t sStart = srcArrayElement;
			uint32_t dStart = dstArrayElement;
			uint32_t remCount = origCount;
			while (sIdx < srcNumBindings && sStart >= srcBegin[sIdx].descriptorCount) {
				sStart -= srcBegin[sIdx].descriptorCount;
				sIdx++;
			}
			while (dIdx < dstNumBindings && dStart >= dstBegin[dIdx].descriptorCount) {
				dStart -= dstBegin[dIdx].descriptorCount;
				dIdx++;
			}
			while (sIdx < srcNumBindings && dIdx < dstNumBindings && remCount > 0) {
				while (sIdx < srcNumBindings && !srcBegin[sIdx].descriptorCount) { sIdx++; }
				while (dIdx < dstNumBindings && !dstBegin[dIdx].descriptorCount) { dIdx++; }
				if (sIdx >= srcNumBindings || dIdx >= dstNumBindings) { break; }

				const MVKDescriptorBinding& sBind = srcBegin[sIdx];
				const MVKDescriptorBinding& dBind = dstBegin[dIdx];
				uint32_t sRem = sBind.descriptorCount - sStart;
				uint32_t dRem = dBind.descriptorCount - dStart;
				uint32_t step = std::min(remCount, std::min(sRem, dRem));

				if (!dBind.hasImmutableSamplers()) {
					uint32_t dstSbIdx = dstInfo->bindingIndexToSamplerInfo[dIdx];
					if (dstSbIdx != ~0u) {
						const auto& dstSb = dstInfo->bindings[dstSbIdx];
						if (!dstSb.isConstant) {
							copiedDynamicSampler = true;
							uint32_t srcSbIdx = srcInfo ? srcInfo->bindingIndexToSamplerInfo[sIdx] : ~0u;
							for (uint32_t i = 0; i < step; i++) {
								MVKSamplerRecord srcRec{};
								if (srcSbIdx != ~0u) {
									const auto& srcSb = srcInfo->bindings[srcSbIdx];
									if (srcSb.isConstant) {
										srcRec = srcSb.constantRecord;
									} else if (srcSb.isImmutableArray) {
										uint32_t elem = sStart + i;
										if (elem < sBind.descriptorCount) {
											MVKSampler* immSamp = srcLayout->immutableSamplers()[sBind.immSamplerIndex + elem];
											if (immSamp) { srcRec = immSamp->getSamplerRecord(); }
										}
									} else if (srcSR && srcSR->records) {
										uint32_t srcRecIdx = srcSb.localRecordOffset + sStart + i;
										if (srcRecIdx < srcSR->recordCount) {
											srcRec = srcSR->loadRecord(srcRecIdx, std::memory_order_acquire);
										}
									}
								}
								setDynamicSamplerRecordElement(dstLayout, mutableDstSet, dstSb, dStart + i, srcRec, dstPool);
							}
						}
					}
				}

				remCount -= step;
				if (!remCount) { break; }
				sStart += step;
				if (step == sRem) { sStart = 0; sIdx++; }
				dStart += step;
				if (step == dRem) { dStart = 0; dIdx++; }
			}
			if (copiedDynamicSampler) {
				if (MVKDescriptorSetSamplerRecords* dstSR = mutableDstSet->getColdRecords()) {
					dstSR->recordRevision.store(dstLayout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
				}
			}
		}
	}
	if (argBufMode != MVKArgumentBufferMode::ArgEncoder && origCount > 0 &&
	    dstLayout->hasIOSurfaceCandidateBindings() &&
	    (dstLayout->getDevice()->hasResidencySet() || dstLayout->getDevice()->hasAnySwapchainImage())) {
		copyDescriptorSetIOSurfaceEntries(srcSet->layout, origSrcBinding, srcSet, srcArrayElement,
		                                  dstLayout, origDstBinding, const_cast<MVKDescriptorSet*>(dstSet),
		                                  dstArrayElement, origCount);
	}
	if (argBufMode == MVKArgumentBufferMode::Metal3 && origCount > 0 &&
	    dstLayout->hasGeometryDirectBindBindings()) {
		const MVKDescriptorSetSamplerRecords* srcSR = srcSet->getColdRecords();
		const bool srcTainted = (srcSR != nullptr) && (srcSR->gsCopyTainted.load(std::memory_order_acquire) != 0);
		if ((!cpuCopied || srcTainted) &&
		    !(singleBindingCopy && origDstBinding->cpuLayout == MVKDescriptorCPULayout::None)) {
			MVKDescriptorSet* mutableDstSet = const_cast<MVKDescriptorSet*>(dstSet);
			MVKDescriptorSetSamplerRecords* dstSR = mutableDstSet->getColdRecords();
			if (!dstSR) {
				if (MVKDescriptorPool* pool = dstLayout->getDevice()->findDescriptorPool(mutableDstSet)) {
					dstSR = pool->allocateSamplerRecordsForSet(mutableDstSet);
				}
			}
			if (dstSR) {
				dstSR->gsCopyTainted.store(1u, std::memory_order_release);
				dstLayout->getDevice()->noteGSCopyTaintedSet();
			}
		}
	}
	if (argBufMode != MVKArgumentBufferMode::ArgEncoder) {
		if (MVKDescriptorSetSamplerRecords* dstSR = const_cast<MVKDescriptorSet*>(dstSet)->getColdRecords()) {
			if (__builtin_expect(dstSR->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
				dstSR->recordRevision.store(dstLayout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
			}
		}
	}
}

static bool needsSourceArgumentEncoderToCopy(const MVKDescriptorBinding* binding) {
	return binding->gpuLayout == MVKDescriptorGPULayout::InlineData;
}

/** Tracks the needed locks for descriptor set updating with argument encoders */
class DescriptorSetUpdateLockTracker {
	MVKMTLArgumentEncoder* dstEnc = nullptr;
	MVKMTLArgumentEncoder* srcEnc = nullptr;

	static void unlock(MVKMTLArgumentEncoder** stored) MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (*stored)
			(*stored)->_lock.unlock();
	}

	static void unlockAndNull(MVKMTLArgumentEncoder** stored) MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (auto* enc = *stored) {
			*stored = nullptr;
			enc->_lock.unlock();
		}
	}

	static void unlockAndReplace(MVKMTLArgumentEncoder** stored, MVKMTLArgumentEncoder* enc) MVK_NO_THREAD_SAFETY_ANALYSIS {
		unlock(stored);
		*stored = enc;
		enc->_lock.lock();
	}

	static bool tryLock(MVKMTLArgumentEncoder** stored, MVKMTLArgumentEncoder* enc) MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (enc->_lock.try_lock()) {
			unlock(stored);
			*stored = enc;
			return true;
		}
		return false;
	}

public:
	/** Lock the dst encoder, assuming the src and live locks have not been taken */
	void lockDstForWrite(MVKMTLArgumentEncoder* enc) {
		assert(!srcEnc);
		if (dstEnc == enc)
			return;
		unlockAndReplace(&dstEnc, enc);
	}

	/** Lock the dst encoder */
	void lockDst(MVKMTLArgumentEncoder* enc) {
		if (dstEnc == enc)
			return;
		if (srcEnc && tryLock(&dstEnc, enc))
			return;
		unlockAndNull(&srcEnc);
		unlockAndReplace(&dstEnc, enc);
	}

	/** Lock the src and dst encoder */
	void lockSrcDst(MVKMTLArgumentEncoder* src, MVKMTLArgumentEncoder* dst) MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (srcEnc == src && dstEnc == dst)
			return; // Both encoders are already locked.

		assert(src != dst); // Can't lock the same lock twice

		// To avoid deadlock, always lock the encoder at the lower address first.
		MVKMTLArgumentEncoder** targetL = &dstEnc;
		MVKMTLArgumentEncoder** targetH = &srcEnc;
		MVKMTLArgumentEncoder* encoderL = dst;
		MVKMTLArgumentEncoder* encoderH = src;
		if (encoderL > encoderH) {
			std::swap(targetL, targetH);
			std::swap(encoderL, encoderH);
		}

		// If we can lock the other encoders without blocking, we won't deadlock even if we're not following ordering rules
		if (dstEnc == dst) {
			if (tryLock(&srcEnc, src))
				return;
		} else if (srcEnc == src) {
			if (tryLock(&dstEnc, dst))
				return;
		}

		if (*targetL != encoderL) {
			// Failed to lock the lower encoder, so everything needs to be unlocked and then relocked
			unlock(targetH); // Can't use unlockAndReplace because we need to unlock both old encoders before locking either new one
			unlock(targetL);
			*targetL = encoderL;
			*targetH = encoderH;
			encoderL->_lock.lock();
			encoderH->_lock.lock();
		} else {
			// Lower encoder can stay locked, just need to lock upper.
			unlockAndReplace(targetH, encoderH);
		}
	}

	~DescriptorSetUpdateLockTracker() MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (dstEnc) {
			dstEnc->_lock.unlock();
			if (srcEnc)
				srcEnc->_lock.unlock();
		} else {
			assert(!srcEnc);
		}
	}
};

static bool mvkDescriptorWriteHasSparseAliasedResource(MVKDevice* device,
													   MVKDescriptorUpdateSourceType type,
													   const void* src,
													   size_t stride,
													   uint32_t count) {
	if (!device || !device->hasSparseAliasedResources() || !src || count == 0u) { return false; }
	const char* p = static_cast<const char*>(src);
	switch (type) {
		case MVKDescriptorUpdateSourceType::Buffer:
			for (uint32_t i = 0; i < count; ++i) {
				const auto* info = reinterpret_cast<const VkDescriptorBufferInfo*>(p + i * stride);
				auto* buf = reinterpret_cast<MVKBuffer*>(info->buffer);
				if (buf && buf->isSparseAliased()) { return true; }
			}
			return false;
		case MVKDescriptorUpdateSourceType::TexelBuffer:
			for (uint32_t i = 0; i < count; ++i) {
				VkBufferView bvHandle = *reinterpret_cast<const VkBufferView*>(p + i * stride);
				auto* bv = reinterpret_cast<MVKBufferView*>(bvHandle);
				if (bv && bv->getBuffer() && bv->getBuffer()->isSparseAliased()) { return true; }
			}
			return false;
		case MVKDescriptorUpdateSourceType::Image:
		case MVKDescriptorUpdateSourceType::ImageSampler:
			for (uint32_t i = 0; i < count; ++i) {
				const auto* info = reinterpret_cast<const VkDescriptorImageInfo*>(p + i * stride);
				auto* iv = reinterpret_cast<MVKImageView*>(info->imageView);
				if (iv && iv->getImage() && iv->getImage()->isSparseAliased()) { return true; }
			}
			return false;
		case MVKDescriptorUpdateSourceType::AccelStruct:
			for (uint32_t i = 0; i < count; ++i) {
				VkAccelerationStructureKHR asHandle = *reinterpret_cast<const VkAccelerationStructureKHR*>(p + i * stride);
				auto* as = reinterpret_cast<MVKAccelerationStructure*>(asHandle);
				if (as && as->getBuffer() && as->getBuffer()->isSparseAliased()) { return true; }
			}
			return false;
		default:
			return false;
	}
}

[[clang::noinline]] static void mvkUpdateDescriptorSetsMetalFXSlow(
	uint32_t numWrites, const VkWriteDescriptorSet* pDescriptorWrites,
	uint32_t numCopies, const VkCopyDescriptorSet* pDescriptorCopies);

template<bool CheckMetalFX>
[[clang::noinline]] static void mvkUpdateDescriptorSetsCore(
	uint32_t numWrites, const VkWriteDescriptorSet* pDescriptorWrites,
	uint32_t numCopies, const VkCopyDescriptorSet* pDescriptorCopies)
{
	// Pre-mark sparse-aliased writes BEFORE acquiring argEnc->_lock / writing GPU descriptors
	// so concurrent UPDATE_AFTER_BIND / UPDATE_UNUSED_WHILE_PENDING submits observe the flag first.
	for (const auto& write : MVKArrayRef(pDescriptorWrites, numWrites)) {
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
		const void* src = getDescriptorWriteSource(write, type);
		if (!src)
			continue;
		MVKDescriptorSet* set = reinterpret_cast<MVKDescriptorSet*>(write.dstSet);
		const MVKDescriptorSetLayout* layout = set->layout;
		if constexpr (CheckMetalFX) {
			if (__builtin_expect(layout->isMetalFXInteropLayout(), 0)) {
				return mvkUpdateDescriptorSetsMetalFXSlow(numWrites, pDescriptorWrites, numCopies, pDescriptorCopies);
			}
		}
		MVKDevice* dvc = layout->getDevice();
		if (mvkDescriptorWriteHasSparseAliasedResource(dvc, type, src, getDescriptorUpdateStride(type), write.descriptorCount)) {
			dvc->noteDescriptorSetSparseAliased(set);
		}
	}
	struct SparseAliasCopyEdge {
		MVKDevice* srcDvc;
		const MVKDescriptorSet* srcSet;
		MVKDevice* dstDvc;
		const MVKDescriptorSet* dstSet;
	};
	MVKSmallVector<SparseAliasCopyEdge, 4> sparseAliasedCopyEdges;
	{
		DescriptorSetUpdateLockTracker locks;
		MVKDescriptorSet* lastDstSet = nullptr;
		MVKDescriptorSet* lastSrcSet = nullptr;
		for (const auto& write : MVKArrayRef(pDescriptorWrites, numWrites)) {
			MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
			uint32_t stride = getDescriptorUpdateStride(type);
			const void* src = getDescriptorWriteSource(write, type);
			if (!src)
				continue;
			MVKDescriptorSet* set = reinterpret_cast<MVKDescriptorSet*>(write.dstSet);
			const MVKDescriptorSetLayout* layout = set->layout;
			const MVKDescriptorBinding* binding = layout->getBinding(write.dstBinding);
			id<MTLArgumentEncoder> enc = nullptr;
			if (layout->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
				enc = set->argEnc->getEncoder();
				if (lastDstSet != set) {
					lastDstSet = set;
					locks.lockDstForWrite(set->argEnc);
					[enc setArgumentBuffer:set->gpuBufferObject offset:set->gpuBufferOffset];
				}
			}
			writeDescriptorSetBinding(layout, binding, set, enc, src, type, stride, write.dstArrayElement, write.descriptorCount);
		}
		for (const auto& copy : MVKArrayRef(pDescriptorCopies, numCopies)) {
			MVKDescriptorSet* srcSet = reinterpret_cast<MVKDescriptorSet*>(copy.srcSet);
			MVKDescriptorSet* dstSet = reinterpret_cast<MVKDescriptorSet*>(copy.dstSet);
			const MVKDescriptorSetLayout* srcLayout = srcSet->layout;
			const MVKDescriptorSetLayout* dstLayout = dstSet->layout;
			if constexpr (CheckMetalFX) {
				if (__builtin_expect((srcLayout->isMetalFXInteropLayout() && srcLayout->getDevice()->hasConfirmedMetalFXSentinel()) ||
				                     (dstLayout->isMetalFXInteropLayout() && dstLayout->getDevice()->hasConfirmedMetalFXSentinel()), 0)) {
					continue;
				}
			}
			assert(srcLayout->argBufMode() == dstLayout->argBufMode());
			const MVKDescriptorBinding* srcBinding = srcLayout->getBinding(copy.srcBinding);
			const MVKDescriptorBinding* dstBinding = dstLayout->getBinding(copy.dstBinding);
			id<MTLArgumentEncoder> srcEnc = nullptr;
			id<MTLArgumentEncoder> dstEnc = nullptr;
			if (dstLayout->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
				// Lock the required argument encoders...
				bool needsSrcEnc = needsSourceArgumentEncoderToCopy(dstBinding);
				dstEnc = dstSet->argEnc->getEncoder();
				if (needsSrcEnc && srcSet->argEnc != dstSet->argEnc) {
					// Needs src and dst encoders
					srcEnc = srcSet->argEnc->getEncoder();
					if (lastSrcSet != srcSet || lastDstSet != dstSet) {
						locks.lockSrcDst(srcSet->argEnc, dstSet->argEnc);
						[srcEnc setArgumentBuffer:srcSet->gpuBufferObject offset:srcSet->gpuBufferOffset];
						[dstEnc setArgumentBuffer:dstSet->gpuBufferObject offset:dstSet->gpuBufferOffset];
					}
				} else {
					// Only needs dst encoder, which needs to be locked.
					if (needsSrcEnc)
						srcEnc = dstEnc;
					if (lastDstSet != dstSet) {
						locks.lockDst(dstSet->argEnc);
						[dstEnc setArgumentBuffer:dstSet->gpuBufferObject offset:dstSet->gpuBufferOffset];
					}
				}
			}
			copyDescriptorSetBinding(dstLayout, srcBinding, srcSet, srcEnc, dstBinding, dstSet, dstEnc, copy.srcArrayElement, copy.dstArrayElement, copy.descriptorCount);
			MVKDevice* srcDvc = srcLayout->getDevice();
			if (srcDvc && srcDvc->hasSparseAliasedResources()) {
				sparseAliasedCopyEdges.push_back({ srcDvc, srcSet, dstLayout->getDevice(), dstSet });
			}
		}
	}
	// Resolve copy edges sequentially AFTER locks release and writes are committed so same-call
	// write -> copy and chained copy -> copy propagate without nesting locks under argEnc->_lock.
	for (const auto& edge : sparseAliasedCopyEdges) {
		if (edge.srcDvc && edge.dstDvc && edge.srcDvc->isDescriptorSetSparseAliased(edge.srcSet)) {
			edge.dstDvc->noteDescriptorSetSparseAliased(edge.dstSet);
		}
	}
}

static bool mvkDispatchMetalFXInteropBatch(MVKDevice* dvc,
                                           uint32_t numWrites,
                                           const VkWriteDescriptorSet* pWrites) {
	if (!dvc || !pWrites || numWrites == 0u) { return false; }
	const VkWriteDescriptorSet* lastUboWrite = nullptr;
	bool anyImageWrite = false;
	for (uint32_t i = 0u; i < numWrites; ++i) {
		const VkWriteDescriptorSet& w = pWrites[i];
		if (w.dstBinding == MVK_METALFX_BINDING_UNIFORM &&
		    w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
		    w.pBufferInfo && w.descriptorCount >= 1u) {
			lastUboWrite = &w;
		} else if (((w.dstBinding == MVK_METALFX_BINDING_SAMPLED &&
		             w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
		            (w.dstBinding == MVK_METALFX_BINDING_STORAGE &&
		             w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) &&
		           w.pImageInfo && w.descriptorCount >= 1u && w.dstArrayElement < MVK_METALFX_SLOT_COUNT) {
			anyImageWrite = true;
		}
	}
	if (lastUboWrite) {
		// Validate sentinel UBO strictly BEFORE instantiating MVKMetalFXManager so a coincidental
		// non-NGX layout with an ordinary UBO never allocates MVKMetalFXManager or drops writes.
		if (!MVKMetalFXManager::isValidInteropUboWrite(*lastUboWrite)) {
			if (auto* mfx = dvc->getMetalFXManagerIfExists()) {
				mfx->clearPendingInteropSet(lastUboWrite->dstSet);
			}
			return false;
		}
		return dvc->getMetalFXManager()->handleInteropDescriptorWrites(numWrites, pWrites);
	}
	if (!anyImageWrite) {
		return false;
	}
	return dvc->getMetalFXManager()->handleInteropDescriptorWrites(numWrites, pWrites);
}

[[clang::noinline]] static void mvkUpdateDescriptorSetsMetalFXSlow(
	uint32_t numWrites, const VkWriteDescriptorSet* pDescriptorWrites,
	uint32_t numCopies, const VkCopyDescriptorSet* pDescriptorCopies)
{
	MVKSmallVector<VkWriteDescriptorSet, 8> normalWrites;
	bool homogeneousHandled = false;

	// Homogeneous single-dstSet nvngx_mvk fast path.
	if (numWrites > 0u) {
		const VkDescriptorSet dst0 = pDescriptorWrites[0].dstSet;
		const MVKDescriptorSet* set0 = reinterpret_cast<const MVKDescriptorSet*>(dst0);
		if (set0 && set0->layout && set0->layout->isMetalFXInteropLayout()) {
			bool homogeneous = true;
			for (uint32_t i = 1u; i < numWrites; ++i) {
				if (pDescriptorWrites[i].dstSet != dst0) {
					homogeneous = false;
					break;
				}
			}
			if (homogeneous) {
				const bool consumed = mvkDispatchMetalFXInteropBatch(set0->layout->getDevice(), numWrites, pDescriptorWrites);
				if (consumed) {
					if (numCopies == 0u) { return; }
					homogeneousHandled = true;
				} else {
					if (numCopies == 0u) {
						return mvkUpdateDescriptorSetsCore<false>(numWrites, pDescriptorWrites, 0u, nullptr);
					}
					for (uint32_t i = 0u; i < numWrites; ++i) {
						normalWrites.push_back(pDescriptorWrites[i]);
					}
					homogeneousHandled = true;
				}
			}
		}
	}

	// Mixed-batch path: partition interop writes by (device, dstSet) and forward non-interop
	// writes (plus any unconsumed candidate writes) and non-confirmed-interop copies to Core<false>().
	if (!homogeneousHandled && numWrites > 0u) {
		struct InteropGroup {
			MVKDevice* device;
			VkDescriptorSet dstSet;
		};
		MVKSmallVector<InteropGroup, 4> groups;
		for (uint32_t i = 0u; i < numWrites; ++i) {
			const MVKDescriptorSet* set = reinterpret_cast<const MVKDescriptorSet*>(pDescriptorWrites[i].dstSet);
			if (set && set->layout && set->layout->isMetalFXInteropLayout()) {
				if (MVKDevice* dvc = set->layout->getDevice()) {
					bool seen = false;
					for (const auto& g : groups) {
						if (g.device == dvc && g.dstSet == pDescriptorWrites[i].dstSet) { seen = true; break; }
					}
					if (!seen) { groups.push_back({ dvc, pDescriptorWrites[i].dstSet }); }
				}
			} else {
				normalWrites.push_back(pDescriptorWrites[i]);
			}
		}
		MVKSmallVector<VkWriteDescriptorSet, 8> batch;
		for (const auto& g : groups) {
			batch.clear();
			for (uint32_t i = 0u; i < numWrites; ++i) {
				if (pDescriptorWrites[i].dstSet == g.dstSet) {
					batch.push_back(pDescriptorWrites[i]);
				}
			}
			if (!batch.empty() && !mvkDispatchMetalFXInteropBatch(g.device, static_cast<uint32_t>(batch.size()), batch.data())) {
				for (const auto& w : batch) {
					normalWrites.push_back(w);
				}
			}
		}
	}

	MVKSmallVector<VkCopyDescriptorSet, 4> normalCopies;
	for (uint32_t i = 0u; i < numCopies; ++i) {
		const MVKDescriptorSet* src = reinterpret_cast<const MVKDescriptorSet*>(pDescriptorCopies[i].srcSet);
		const MVKDescriptorSet* dst = reinterpret_cast<const MVKDescriptorSet*>(pDescriptorCopies[i].dstSet);
		const bool srcInterop = src && src->layout && src->layout->isMetalFXInteropLayout() &&
		                        src->layout->getDevice()->hasConfirmedMetalFXSentinel();
		const bool dstInterop = dst && dst->layout && dst->layout->isMetalFXInteropLayout() &&
		                        dst->layout->getDevice()->hasConfirmedMetalFXSentinel();
		if (!srcInterop && !dstInterop) {
			normalCopies.push_back(pDescriptorCopies[i]);
		}
	}

	if (normalWrites.empty() && normalCopies.empty()) { return; }
	mvkUpdateDescriptorSetsCore<false>(
		static_cast<uint32_t>(normalWrites.size()), normalWrites.empty() ? nullptr : normalWrites.data(),
		static_cast<uint32_t>(normalCopies.size()), normalCopies.empty() ? nullptr : normalCopies.data());
}

static void validateDescriptorBufferSampler(MVKDevice* device, MVKSampler* sampler) {
	if (!device || !sampler) { return; }
	const MVKSamplerRecord& rec = sampler->getSamplerRecord();
	if (device->usesSamplerReductionLowering() && rec.loweringMask(false, true) != 0u) {
		device->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
							"vkGetDescriptorEXT(): Sampler min/max reduction mode requires shader emulation on %s and cannot be encoded into an 8-byte %s descriptor.",
							device->getPhysicalDevice()->getMTLDevice().name.UTF8String,
							VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
	}
	if (device->usesSamplerLodBiasLowering() && rec.loweringMask(true, false) != 0u) {
		if (auto* dbState = device->descriptorBufferState()) {
			if (!dbState->warnedLodBiasIncompatible.exchange(true, std::memory_order_relaxed)) {
				MVKBaseObject::reportMessage(device, MVK_CONFIG_LOG_LEVEL_WARNING,
											 "vkGetDescriptorEXT(): Sampler mipLodBias requires shader emulation on %s and cannot be encoded into an 8-byte %s descriptor; hardware sampler ignores mipLodBias (subsequent warnings suppressed on this device).",
											 device->getPhysicalDevice()->getMTLDevice().name.UTF8String,
											 VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
			}
		}
	}
}

void mvkGetDescriptor(MVKDevice* device,
					  const VkDescriptorGetInfoEXT* pDescriptorInfo,
					  size_t dataSize,
					  void* pDescriptor) {
	if (!device || !pDescriptorInfo || !pDescriptor || !dataSize) {
		return;
	}
	const bool skipPreZero = (pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
	                          pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
	                          pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
	                          pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
	                          pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
	if (!skipPreZero) {
		memset(pDescriptor, 0, dataSize);
	}
	if (auto* dbState = device->descriptorBufferState()) {
		if (__builtin_expect(dbState->trackIdleCounters, 0)) {
			dbState->descriptorWrites.fetch_add(1, std::memory_order_relaxed);
		}
	}
	switch (pDescriptorInfo->type) {
		case VK_DESCRIPTOR_TYPE_SAMPLER: {
			if (dataSize < sizeof(uint64_t)) { return; }
			MVKGPUResource slots[1] = {};
			MVKArgBufEncoder<MVKArgumentBufferMode::Metal3> enc(nil, reinterpret_cast<char*>(slots));
			MVKSampler* sampler = (pDescriptorInfo->data.pSampler && *pDescriptorInfo->data.pSampler)
				? reinterpret_cast<MVKSampler*>(*pDescriptorInfo->data.pSampler)
				: nullptr;
			if (sampler) {
				enc.setSampler(sampler, 0);
				validateDescriptorBufferSampler(device, sampler);
			}
			memcpy(pDescriptor, &slots[0], sizeof(uint64_t));
			break;
		}
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
			if (dataSize < sizeof(uint64_t)) { return; }
			MVKGPUResource slots[1] = {};
			MVKArgBufEncoder<MVKArgumentBufferMode::Metal3> enc(nil, reinterpret_cast<char*>(slots));
			const VkDescriptorImageInfo* imgInfo =
				(pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ? pDescriptorInfo->data.pSampledImage :
				(pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ? pDescriptorInfo->data.pStorageImage :
				pDescriptorInfo->data.pInputAttachmentImage;
			MVKImageView* imgView = (imgInfo && imgInfo->imageView) ? reinterpret_cast<MVKImageView*>(imgInfo->imageView) : nullptr;
			id<MTLTexture> tex = imgView ? imgView->getMTLTexture(0) : nil;
			if (tex) {
				enc.setTexture(tex, 0);
				if (__builtin_expect(imgView->mayHaveIOSurface(), 0) && device->hasResidencySet() && mvkIsIOSurfaceBackedTexture(tex)) {
					device->registerDescriptorBufferIOSurface(imgView, 0, tex, pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
				}
			}
			memcpy(pDescriptor, &slots[0], sizeof(uint64_t));
			break;
		}
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
			MVKGPUResource slots[6] = {};
			MVKArgBufEncoder<MVKArgumentBufferMode::Metal3> enc(nil, reinterpret_cast<char*>(slots));
			const VkDescriptorImageInfo* imgInfo = pDescriptorInfo->data.pCombinedImageSampler;
			MVKImageView* imgView = (imgInfo && imgInfo->imageView) ? reinterpret_cast<MVKImageView*>(imgInfo->imageView) : nullptr;
			MVKSampler* sampler = (imgInfo && imgInfo->sampler) ? reinterpret_cast<MVKSampler*>(imgInfo->sampler) : nullptr;
			if (!imgInfo || !imgView) {
				// VUID-vkGetDescriptorEXT-pDescriptorInfo-09507: null combined image sampler or
				// null imageView zeroes dataSize (while preserving non-YCbCr sampler encoding).
				memset(pDescriptor, 0, dataSize);
				if (sampler && !sampler->isYCBCR() && dataSize >= sizeof(uint64_t) * 2) {
					enc.setSampler(sampler, 1);
					validateDescriptorBufferSampler(device, sampler);
					memcpy(pDescriptor, slots, sizeof(uint64_t) * 2);
				}
				break;
			}
			const uint32_t viewPlanes = imgView->getPlaneCount();
			const uint32_t planeCount = std::clamp<uint32_t>(viewPlanes, 1u, 3u);
			const size_t requiredBytes = sizeof(uint64_t) * 2u * planeCount;
			if (dataSize < requiredBytes) {
				memset(pDescriptor, 0, dataSize);
				if (planeCount > 1u || (sampler && sampler->isYCBCR())) {
					device->reportError(VK_ERROR_UNKNOWN,
										"vkGetDescriptorEXT: dataSize (%zu) < %zu for %u-plane YCbCr descriptor (VUID-vkGetDescriptorEXT-descriptorType-09469).",
										dataSize, requiredBytes, planeCount);
				}
				return;
			}
			const bool trackIOSurf = __builtin_expect(imgView->mayHaveIOSurface(), 0) && device->hasResidencySet();
			for (uint32_t p = 0; p < planeCount; p++) {
				id<MTLTexture> tex = (p < viewPlanes) ? imgView->getMTLTexture(static_cast<uint8_t>(p)) : nil;
				if (tex) {
					enc.setTexture(tex, p);
					if (trackIOSurf && mvkIsIOSurfaceBackedTexture(tex)) {
						device->registerDescriptorBufferIOSurface(imgView, static_cast<uint8_t>(p), tex, false);
					}
				}
			}
			if (sampler) {
				enc.setSampler(sampler, planeCount);
				validateDescriptorBufferSampler(device, sampler);
			}
			memcpy(pDescriptor, slots, requiredBytes);
			if (__builtin_expect(dataSize > requiredBytes, 0)) {
				memset(static_cast<uint8_t*>(pDescriptor) + requiredBytes, 0, dataSize - requiredBytes);
			}
			break;
		}
		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
			if (dataSize < sizeof(uint64_t)) { return; }
			VkDeviceAddress asAddr = pDescriptorInfo->data.accelerationStructure;
			uint64_t asVal = asAddr ? asAddr : device->getNullAccelerationStructureAddress();
			memcpy(pDescriptor, &asVal, sizeof(uint64_t));
			break;
		}
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
			if (dataSize < sizeof(uint64_t)) {
				memset(pDescriptor, 0, dataSize);
				return;
			}
			const bool isStorage = (pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
			const VkDescriptorAddressInfoEXT* pAddrInfo = isStorage
				? pDescriptorInfo->data.pStorageTexelBuffer
				: pDescriptorInfo->data.pUniformTexelBuffer;
			if (!pAddrInfo || pAddrInfo->address == 0 || pAddrInfo->format == VK_FORMAT_UNDEFINED) {
				memset(pDescriptor, 0, dataSize);
				return;
			}
			MTLResourceID resID = device->getOrCreateDescriptorBufferTexelView(pAddrInfo, isStorage);
			if (resID._impl) {
				memcpy(pDescriptor, &resID._impl, sizeof(uint64_t));
				if (__builtin_expect(dataSize > sizeof(uint64_t), 0)) {
					memset(static_cast<uint8_t*>(pDescriptor) + sizeof(uint64_t), 0, dataSize - sizeof(uint64_t));
				}
			} else {
				memset(pDescriptor, 0, dataSize);
			}
			break;
		}
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
			if (dataSize < sizeof(uint64_t) * 2) {
				memset(pDescriptor, 0, dataSize);
				return;
			}
			const VkDescriptorAddressInfoEXT* pAddrInfo =
				(pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
					? pDescriptorInfo->data.pUniformBuffer
					: pDescriptorInfo->data.pStorageBuffer;
			uint64_t bufDesc[2] = { 0u, 0u };
			if (pAddrInfo && pAddrInfo->address != 0) {
				uint64_t effRange = (pAddrInfo->range == VK_WHOLE_SIZE)
					? device->resolveDescriptorBufferRemainingSize(pAddrInfo->address)
					: pAddrInfo->range;
				uint32_t byteSize = mvkRobustBufferAccessTestUnboundedSizes()
					? UINT32_MAX
					: mvkClampByteSizeToUInt32(effRange);
				bufDesc[0] = pAddrInfo->address;
				bufDesc[1] = static_cast<uint64_t>(byteSize);
			}
			memcpy(pDescriptor, bufDesc, sizeof(bufDesc));
			if (__builtin_expect(dataSize > sizeof(bufDesc), 0)) {
				memset(static_cast<uint8_t*>(pDescriptor) + sizeof(bufDesc), 0, dataSize - sizeof(bufDesc));
			}
			break;
		}
		default:
			device->reportError(VK_ERROR_UNKNOWN, "vkGetDescriptorEXT(): unsupported descriptor type %d.", (int)pDescriptorInfo->type);
			break;
	}
}

void mvkUpdateDescriptorSets(uint32_t numWrites, const VkWriteDescriptorSet* pDescriptorWrites,
                             uint32_t numCopies, const VkCopyDescriptorSet* pDescriptorCopies)
{
	if (__builtin_expect(sActiveMetalFXInteropLayoutCount.load(std::memory_order_relaxed) != 0u, 0)) {
		return mvkUpdateDescriptorSetsCore<true>(numWrites, pDescriptorWrites, numCopies, pDescriptorCopies);
	}
	return mvkUpdateDescriptorSetsCore<false>(numWrites, pDescriptorWrites, numCopies, pDescriptorCopies);
}

class DescriptorSetWriteLockTracker {
	std::mutex* mtx = nullptr;
public:
	void lockDst(MVKMTLArgumentEncoder* enc) MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (mtx)
			mtx->unlock();
		mtx = &enc->_lock;
		mtx->lock();
	}
	~DescriptorSetWriteLockTracker() MVK_NO_THREAD_SAFETY_ANALYSIS {
		if (mtx)
			mtx->unlock();
	}
};

/** Updates the resource bindings in the given descriptor set from the specified template. */
void mvkUpdateDescriptorSetWithTemplate(VkDescriptorSet set, VkDescriptorUpdateTemplate updateTemplate, const void* pData) {

	auto* dstSet = reinterpret_cast<MVKDescriptorSet*>(set);
	auto* pTemplate = reinterpret_cast<MVKDescriptorUpdateTemplate*>(updateTemplate);
	auto* layout = dstSet->layout;
	MVKDevice* dvc = layout->getDevice();
	if (dvc && dvc->hasSparseAliasedResources()) {
		for (uint32_t i = 0; i < pTemplate->getNumberOfEntries(); i++) {
			const VkDescriptorUpdateTemplateEntry* pEntry = pTemplate->getEntry(i);
			const char* pCurData = static_cast<const char*>(pData) + pEntry->offset;
			MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
			if (mvkDescriptorWriteHasSparseAliasedResource(dvc, type, pCurData, pEntry->stride, pEntry->descriptorCount)) {
				dvc->noteDescriptorSetSparseAliased(dstSet);
				break;
			}
		}
	}
	{
		id<MTLArgumentEncoder> enc = nullptr;
		DescriptorSetWriteLockTracker locks;
		if (layout->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
			enc = dstSet->argEnc->getEncoder();
			locks.lockDst(dstSet->argEnc);
			[enc setArgumentBuffer:dstSet->gpuBufferObject offset:dstSet->gpuBufferOffset];
		}

		// Perform the updates
		for (uint32_t i = 0; i < pTemplate->getNumberOfEntries(); i++) {
			const VkDescriptorUpdateTemplateEntry* pEntry = pTemplate->getEntry(i);
			const char* pCurData = static_cast<const char*>(pData) + pEntry->offset;

			const MVKDescriptorBinding* binding = layout->getBinding(pEntry->dstBinding);
			MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
			writeDescriptorSetBinding(layout, binding, dstSet, enc, pCurData, type, pEntry->stride, pEntry->dstArrayElement, pEntry->descriptorCount);
		}
	}
}

bool mvkPushDescriptorSet(void* dst, MVKDescriptorSetLayout* layout, uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites) {
	assert(layout->argBufMode() == MVKArgumentBufferMode::Off);
	bool sawSwapchainView = false;
	for (uint32_t i = 0; i < writeCount; i++) {
		const VkWriteDescriptorSet& write = pDescriptorWrites[i];
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
		uint32_t stride = getDescriptorUpdateStride(type);
		const void* src = getDescriptorWriteSource(write, type);
		if (!src)
			continue;

		const MVKDescriptorBinding* binding = layout->getBinding(write.dstBinding);
		char* target = static_cast<char*>(dst) + binding->cpuOffset;
		sawSwapchainView |= writeDescriptorSetCPUBufferDispatch(layout, *binding, target, src, stride, type, write.dstArrayElement, write.descriptorCount);
	}
	return sawSwapchainView;
}

bool mvkPushDescriptorSetTemplate(void* dst, MVKDescriptorSetLayout* layout, MVKDescriptorUpdateTemplate* updateTemplate, const void* pData) {
	assert(layout->argBufMode() == MVKArgumentBufferMode::Off);
	bool sawSwapchainView = false;

	for (uint32_t i = 0; i < updateTemplate->getNumberOfEntries(); i++) {
		const VkDescriptorUpdateTemplateEntry* pEntry = updateTemplate->getEntry(i);
		const char* pCurData = static_cast<const char*>(pData) + pEntry->offset;

		const MVKDescriptorBinding* binding = layout->getBinding(pEntry->dstBinding);
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
		char* target = static_cast<char*>(dst) + binding->cpuOffset;
		sawSwapchainView |= writeDescriptorSetCPUBufferDispatch(layout, *binding, target, pCurData, pEntry->stride, type, pEntry->dstArrayElement, pEntry->descriptorCount);
	}
	return sawSwapchainView;
}

void mvkPushDescriptorSetSamplerRecords(MVKDescriptorSet* set, const MVKDescriptorSetLayout* layout,
                                        uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites,
                                        MVKPushSamplerRecordsAllocFn allocFn, void* allocCtx) {
	if (!layout || !layout->hasSamplerRecordBindings()) {
		return;
	}
	for (uint32_t i = 0; i < writeCount; i++) {
		const VkWriteDescriptorSet& write = pDescriptorWrites[i];
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
		if (type != MVKDescriptorUpdateSourceType::Sampler &&
		    type != MVKDescriptorUpdateSourceType::ImageSampler) {
			continue;
		}
		uint32_t stride = getDescriptorUpdateStride(type);
		const void* src = getDescriptorWriteSource(write, type);
		if (!src) {
			continue;
		}
		const MVKDescriptorBinding* binding = layout->getBinding(write.dstBinding);
		if (!binding) {
			continue;
		}
		writeDescriptorSetSamplerRecords(layout, binding, set, src, stride, type,
		                                 write.dstArrayElement, write.descriptorCount,
		                                 allocFn, allocCtx);
	}
	if (MVKDescriptorSetSamplerRecords* sr = set->getColdRecords()) {
		sr->recordRevision.store(layout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
	}
}

void mvkPushDescriptorSetTemplateSamplerRecords(MVKDescriptorSet* set, const MVKDescriptorSetLayout* layout,
                                                MVKDescriptorUpdateTemplate* updateTemplate, const void* pData,
                                                MVKPushSamplerRecordsAllocFn allocFn, void* allocCtx) {
	if (!layout || !layout->hasSamplerRecordBindings()) {
		return;
	}
	for (uint32_t i = 0; i < updateTemplate->getNumberOfEntries(); i++) {
		const VkDescriptorUpdateTemplateEntry* pEntry = updateTemplate->getEntry(i);
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
		if (type != MVKDescriptorUpdateSourceType::Sampler &&
		    type != MVKDescriptorUpdateSourceType::ImageSampler) {
			continue;
		}
		const char* pCurData = static_cast<const char*>(pData) + pEntry->offset;
		const MVKDescriptorBinding* binding = layout->getBinding(pEntry->dstBinding);
		if (!binding) {
			continue;
		}
		writeDescriptorSetSamplerRecords(layout, binding, set, pCurData, pEntry->stride, type,
		                                 pEntry->dstArrayElement, pEntry->descriptorCount,
		                                 allocFn, allocCtx);
	}
	if (MVKDescriptorSetSamplerRecords* sr = set->getColdRecords()) {
		sr->recordRevision.store(layout->getDevice()->nextSamplerRecordRevision(), std::memory_order_release);
	}
}

void mvkPushDescriptorSetIOSurfaceEntries(MVKDescriptorSet* set, const MVKDescriptorSetLayout* layout,
                                          uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites,
                                          MVKPushSamplerRecordsAllocFn allocFn, void* allocCtx,
                                          bool allowIOSurfTrack) {
	if (!layout || !set || !layout->hasIOSurfaceCandidateBindings()) {
		return;
	}
	MVKDevice* dev = layout->getDevice();
	if (!dev->hasResidencySet() && !dev->hasAnySwapchainImage()) {
		return;
	}
	for (uint32_t i = 0; i < writeCount; i++) {
		const VkWriteDescriptorSet& write = pDescriptorWrites[i];
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
		if (type != MVKDescriptorUpdateSourceType::Image &&
		    type != MVKDescriptorUpdateSourceType::ImageSampler) {
			continue;
		}
		uint32_t stride = getDescriptorUpdateStride(type);
		const void* src = getDescriptorWriteSource(write, type);
		if (!src) {
			continue;
		}
		const MVKDescriptorBinding* binding = layout->getBinding(write.dstBinding);
		if (!binding) {
			continue;
		}
		syncDescriptorSetIOSurfaceEntries(layout, binding, set,
		                                  src, stride, type,
		                                  write.dstArrayElement, write.descriptorCount,
		                                  allocFn, allocCtx, nullptr, allowIOSurfTrack);
	}
}

void mvkPushDescriptorSetTemplateIOSurfaceEntries(MVKDescriptorSet* set, const MVKDescriptorSetLayout* layout,
                                                  MVKDescriptorUpdateTemplate* updateTemplate, const void* pData,
                                                  MVKPushSamplerRecordsAllocFn allocFn, void* allocCtx,
                                                  bool allowIOSurfTrack) {
	if (!layout || !set || !updateTemplate || !layout->hasIOSurfaceCandidateBindings()) {
		return;
	}
	MVKDevice* dev = layout->getDevice();
	if (!dev->hasResidencySet() && !dev->hasAnySwapchainImage()) {
		return;
	}
	for (uint32_t i = 0; i < updateTemplate->getNumberOfEntries(); i++) {
		const VkDescriptorUpdateTemplateEntry* pEntry = updateTemplate->getEntry(i);
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
		if (type != MVKDescriptorUpdateSourceType::Image &&
		    type != MVKDescriptorUpdateSourceType::ImageSampler) {
			continue;
		}
		const char* pCurData = pData ? (static_cast<const char*>(pData) + pEntry->offset) : nullptr;
		const MVKDescriptorBinding* binding = layout->getBinding(pEntry->dstBinding);
		if (!binding) {
			continue;
		}
		syncDescriptorSetIOSurfaceEntries(layout, binding, set,
		                                  pCurData, pEntry->stride, type,
		                                  pEntry->dstArrayElement, pEntry->descriptorCount,
		                                  allocFn, allocCtx, nullptr, allowIOSurfTrack);
	}
}

void mvkPatchMetal3SwapchainEntry(const MVKDescriptorSetLayout* layout,
                                  uint32_t variableDescriptorCount,
                                  char* base,
                                  size_t baseByteSize,
                                  uint32_t bindingNum,
                                  uint32_t elemIdx,
                                  uint8_t planeIdx,
                                  MTLResourceID resID,
                                  uint64_t bufAddr) {
	if (!layout || !base) { return; }
	const uint32_t bIdx = layout->getBindingIndex(bindingNum);
	if (bIdx >= layout->bindings().size()) { return; }
	const MVKDescriptorBinding& b = layout->bindings()[bIdx];
	const uint32_t maxElem = (b.isVariable() && !layout->isPushDescriptorSetLayout())
		? variableDescriptorCount : b.descriptorCount;
	if (elemIdx >= maxElem) { return; }
	const size_t dstStride = descriptorGPUStrideMetal3(b.gpuLayout);
	const size_t elemByteOffset = static_cast<size_t>(b.gpuOffset) + static_cast<size_t>(elemIdx) * dstStride;
	auto writeRes = [&](size_t slotIndex, MTLResourceID rid) {
		const size_t byteOff = elemByteOffset + slotIndex * sizeof(MVKGPUResource);
		if (byteOff + sizeof(MVKGPUResource) <= baseByteSize) {
			reinterpret_cast<MVKGPUResource*>(base + byteOff)->resource = rid;
		}
	};
	auto writeAddr = [&](size_t slotIndex, uint64_t addr) {
		const size_t byteOff = elemByteOffset + slotIndex * sizeof(MVKGPUResource);
		if (byteOff + sizeof(MVKGPUResource) <= baseByteSize) {
			reinterpret_cast<MVKGPUResource*>(base + byteOff)->gpuAddress = addr;
		}
	};
	switch (b.gpuLayout) {
		case MVKDescriptorGPULayout::Texture:
		case MVKDescriptorGPULayout::TexSampSoA:
			if (planeIdx == 0u) { writeRes(0u, resID); }
			break;
		case MVKDescriptorGPULayout::TexBufSoA:
			if (planeIdx == 0u) {
				writeRes(0u, resID);
				writeAddr(b.descriptorCount, bufAddr);
			}
			break;
		case MVKDescriptorGPULayout::Tex2SampSoA:
			if (planeIdx < 2u) { writeRes(static_cast<size_t>(b.descriptorCount) * planeIdx, resID); }
			break;
		case MVKDescriptorGPULayout::Tex3SampSoA:
			if (planeIdx < 3u) { writeRes(static_cast<size_t>(b.descriptorCount) * planeIdx, resID); }
			break;
		case MVKDescriptorGPULayout::PlanarTex2SampSoA:
			if (planeIdx < 2u) { writeRes(planeIdx, resID); }
			break;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA:
			if (planeIdx < 3u) { writeRes(planeIdx, resID); }
			break;
		default:
			break;
	}
}

void mvkRebaseMetal3StagedArgBufPointers(const MVKDescriptorSetLayout* layout,
                                         uint32_t variableDescriptorCount,
                                         const uint32_t* auxIndices,
                                         char* stagedBase,
                                         uint64_t stagedGPUAddr) {
	if (!layout || !stagedBase) { return; }
	if (layout->needsSizeBuf()) {
		*reinterpret_cast<uint64_t*>(stagedBase) = stagedGPUAddr + layout->gpuAuxBaseU64(variableDescriptorCount);
	}
	if (auxIndices) {
		for (const auto& binding : layout->bindings()) {
			if (binding.gpuLayout == MVKDescriptorGPULayout::OutlinedData) {
				*reinterpret_cast<uint64_t*>(stagedBase + binding.gpuOffset) = stagedGPUAddr + auxIndices[binding.auxIndex];
			}
		}
	}
}

void mvkPatchPushArgBufSwapchainEntries(const MVKDescriptorSetLayout* twin,
                                        char* argBufBase,
                                        size_t argBufByteSize,
                                        const MVKDescriptorSetSamplerRecords* sr,
                                        MVKSmallVector<MVKResolvedSwapchainTex, 2>& outResolved) {
	if (!twin || !argBufBase || !sr) { return; }
	struct SwapSnap {
		MVKRetainedImageView view;
		uint32_t binding;
		uint32_t elementIndex;
		VkShaderStageFlags stageFlags;
		uint8_t planeIndex;
		uint8_t isWritable;
	};
	MVKSmallVector<SwapSnap, 4> snap;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		for (uint32_t i = 0, n = sr->ioSurfaceCount; i < n; i++) {
			const auto& e = sr->ioSurfaceEntries[i];
			if (e.isSwapchainView && e.swapchainImageView) {
				snap.push_back({ MVKRetainedImageView(e.swapchainImageView),
				                 e.binding, e.elementIndex, e.stageFlags, e.planeIndex, e.isWritable });
			}
		}
	}
	for (const auto& s : snap) {
		id<MTLTexture> tex = nil;
		MTLResourceID resID = {0};
		uint64_t bufAddr = 0;
		if (s.view.get()->tryResolveCurrentSwapchainTexture(s.planeIndex, &tex, &resID, &bufAddr, nullptr) && tex != nil) {
			mvkPatchMetal3SwapchainEntry(twin, 0u, argBufBase, argBufByteSize,
			                             s.binding, s.elementIndex, s.planeIndex, resID, bufAddr);
			outResolved.push_back({ tex, s.binding, s.elementIndex, s.stageFlags, s.planeIndex, s.isWritable });
		} else {
			if (tex) { [tex release]; }
			mvkPatchMetal3SwapchainEntry(twin, 0u, argBufBase, argBufByteSize,
			                             s.binding, s.elementIndex, s.planeIndex, MTLResourceID{0}, 0);
		}
	}
}

// Ray-tracing push descriptors: the same writes that fill the CPU buffer above also fill a
// host-side staging copy of the set's Metal 3 argument buffer, laid out by the push layout's
// `argBufTwin()`. A Metal 3 argument buffer is plain memory (resource IDs and GPU addresses), so
// it can be built with no MTLBuffer in hand; the encoder copies the staged bytes into a temp
// buffer at trace-rays time and passes its address in the scheduler params. Writes accumulate
// exactly like the CPU buffer's, so a push that touches one binding leaves the rest standing.
void mvkPushDescriptorSetArgBuf(void* dst, MVKDescriptorSetLayout* twin, uint32_t writeCount, const VkWriteDescriptorSet* pDescriptorWrites) {
	assert(twin->argBufMode() == MVKArgumentBufferMode::Metal3);
	for (uint32_t i = 0; i < writeCount; i++) {
		const VkWriteDescriptorSet& write = pDescriptorWrites[i];
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(write.descriptorType);
		uint32_t stride = getDescriptorUpdateStride(type);
		const void* src = getDescriptorWriteSource(write, type);
		if (!src)
			continue;

		const MVKDescriptorBinding* binding = twin->getBinding(write.dstBinding);
		writeDescriptorSetGPUBuffer<MVKArgumentBufferMode::Metal3>(
			twin, binding, static_cast<char*>(dst), twin->auxOffsets(),
			src, stride, type, nil, write.dstArrayElement, write.descriptorCount);
	}
}

void mvkPushDescriptorSetArgBufTemplate(void* dst, MVKDescriptorSetLayout* twin, MVKDescriptorUpdateTemplate* updateTemplate, const void* pData) {
	assert(twin->argBufMode() == MVKArgumentBufferMode::Metal3);
	for (uint32_t i = 0; i < updateTemplate->getNumberOfEntries(); i++) {
		const VkDescriptorUpdateTemplateEntry* pEntry = updateTemplate->getEntry(i);
		const char* pCurData = static_cast<const char*>(pData) + pEntry->offset;

		const MVKDescriptorBinding* binding = twin->getBinding(pEntry->dstBinding);
		MVKDescriptorUpdateSourceType type = getDescriptorUpdateSourceType(pEntry->descriptorType);
		writeDescriptorSetGPUBuffer<MVKArgumentBufferMode::Metal3>(
			twin, binding, static_cast<char*>(dst), twin->auxOffsets(),
			pCurData, pEntry->stride, type, nil, pEntry->dstArrayElement, pEntry->descriptorCount);
	}
}

#pragma mark - MVKDescriptorPoolFreeList

void MVKDescriptorPoolFreeList::add(size_t item, size_t size) {
	_freeSize += size;
	auto entry = findEntry(size);
	if (entry != entries.end() && entry->size == size) {
		entry->items.push_back(item);
	} else {
		entries.emplace(entry, size)->items.push_back(item);
	}
}

std::optional<std::pair<size_t, size_t>> MVKDescriptorPoolFreeList::get(size_t minSize, size_t maxSize) {
	for (auto entry = findEntry(minSize); entry != entries.end() && entry->size <= maxSize; ++entry) {
		if (!entry->items.empty()) {
			size_t item = entry->items.back();
			entry->items.pop_back();
			_freeSize -= entry->size;
			return std::make_pair(item, entry->size);
		}
	}
	return std::nullopt;
}

void MVKDescriptorPoolFreeList::reset() {
	for (auto& entry : entries) {
		entry.items.clear();
	}
	_freeSize = 0;
}

std::vector<MVKDescriptorPoolFreeList::Entry>::iterator MVKDescriptorPoolFreeList::findEntry(size_t size) {
	return std::lower_bound(entries.begin(), entries.end(), size, [](const Entry& lhs, const size_t& rhs){ return lhs.size < rhs; });
}

#pragma mark - MVKDescriptorPool

/**
 * Writes the parts of a Metal 3 argument buffer that do not come from descriptor writes: the
 * pointers to the buffer's own aux regions (which depend on where the argument buffer lives) and
 * the immutable samplers (SPIRV-Cross does not emit constexpr samplers with argument buffers).
 *
 * `base` is the host-visible start of the argument buffer and `gpuAddress` the GPU address of
 * that same byte. Shared by pool-allocated sets and by the ray-tracing push descriptor path,
 * which stages its argument buffer in host memory and only learns its GPU address at encode time.
 */
static void writeArgBufMetal3Fixups(const MVKDescriptorSetLayout* layout, char* base, uint64_t gpuAddress,
                                    const uint32_t* auxIndices, uint32_t gpuAuxBase) {
	if (layout->needsSizeBuf())
		*reinterpret_cast<uint64_t*>(base) = gpuAddress + gpuAuxBase;
	for (const auto& binding : layout->bindings()) {
		if (binding.gpuLayout == MVKDescriptorGPULayout::OutlinedData)
			*reinterpret_cast<uint64_t*>(base + binding.gpuOffset) = gpuAddress + auxIndices[binding.auxIndex];
		if (binding.hasImmutableSamplers() && binding.descriptorCount > 0) {
			uint32_t count = binding.descriptorCount;
			uint32_t sampBase = descriptorTextureCount(binding.gpuLayout) * count;
			uint32_t sampStride = descriptorGPUBindingStride(binding.gpuLayout);
			MVKArgBufEncoder<MVKArgumentBufferMode::Metal3> enc(nil, base + binding.gpuOffset);
			MVKSampler*const* samp = &layout->immutableSamplers()[binding.immSamplerIndex];
			for (uint32_t i = 0; i < count; i++)
				enc.setSampler(samp[i], sampBase + i * sampStride);
		}
	}
}

void mvkWriteArgBufMetal3EmbeddedSamplers(const MVKDescriptorSetLayout* layout, void* dst, size_t dstSize) {
	assert(layout && layout->isEmbeddedImmutableSamplers() && layout->argBufMode() == MVKArgumentBufferMode::Metal3);
	assert(dst && dstSize >= layout->gpuSize());
	memset(dst, 0, dstSize);
	writeArgBufMetal3Fixups(layout, static_cast<char*>(dst), 0, nullptr, 0);
}

/**
 * MVK_AS_TEST_SKIP_PREFILL=1 leaves acceleration-structure slots at the zero the allocation memset
 * gave them — the state, in which an unwritten slot now FAULTS where it used to miss. It
 * is the fault-injection check of prefill header validation, which reads the MVK_AS_TEST_PREFILL_OBS record
 * below and therefore needs no GPU work (a refusal proof must never arm a GPU fault in the net).
 */
static bool mvkASTestSkipPrefill() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_SKIP_PREFILL");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_AS_TEST_PREFILL_OBS=1 prints, for every set or push argument buffer whose layout has an
 * acceleration-structure binding, what each such binding's FIRST and LAST slot hold once the
 * pre-fill has run, beside the device's null range:
 *     ASPREFILL kind=<set|push> binding=<n> count=<c> first=0x<hex> last=0x<hex> null=0x<hex>
 * `count` is the set's own count for a variable-count binding, so `last` is the slot that proves
 * the fill ran to the end of THIS set's array and not to the layout's maximum or to one element.
 * On stderr, not the obs file: the gate that reads it runs natively, and the record must not
 * depend on a second variable being delivered.
 */
static bool mvkASTestPrefillObs() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_PREFILL_OBS");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static void mvkASPrefillObsLog(const char* kind, const MVKDescriptorSetLayout* layout, const char* base,
                               uint32_t variableCount, uint64_t nullAS) {
	for (const auto& binding : layout->bindings()) {
		if (binding.gpuLayout != MVKDescriptorGPULayout::AccelStruct || !binding.descriptorCount) { continue; }
		uint32_t count = binding.isVariable() ? variableCount : binding.descriptorCount;
		uint64_t first = 0, last = 0;
		if (count) {
			memcpy(&first, base + binding.gpuOffset, sizeof(first));
			memcpy(&last, base + binding.gpuOffset + (count - 1) * sizeof(uint64_t), sizeof(last));
		}
		fprintf(stderr, "ASPREFILL kind=%s binding=%u count=%u first=0x%llx last=0x%llx null=0x%llx\n", kind,
		        binding.binding, count, (unsigned long long)first, (unsigned long long)last, (unsigned long long)nullAS);
	}
}

/**
 * Design note: stores the device's null range in the
 * acceleration-structure slots of a Metal 3 argument buffer, so that a slot no descriptor write
 * ever reaches — an unwritten binding, the unbound tail of a partially-bound array — holds a range
 * that MISSES when traced instead of address 0, which the shaders would load through.
 *
 * `variableCount` is the set's own count for a variable-count binding. With `onlyZero` a slot that
 * already holds an address is left alone: that is the push-descriptor form, where the staged
 * bytes carry the pushes and only what was never pushed is still zero (a written slot is never
 * zero, see mvkAccelStructSlotAddress).
 */
static void writeArgBufMetal3NullAccelStructs(const MVKDescriptorSetLayout* layout, char* base,
                                              uint32_t variableCount, uint64_t nullAS, bool onlyZero) {
	for (const auto& binding : layout->bindings()) {
		if (binding.gpuLayout != MVKDescriptorGPULayout::AccelStruct || !binding.descriptorCount) { continue; }
		uint32_t count = binding.isVariable() ? variableCount : binding.descriptorCount;
		uint64_t* slot = reinterpret_cast<uint64_t*>(base + binding.gpuOffset);
		for (uint32_t i = 0; i < count; i++) {
			if (!onlyZero || !slot[i]) { slot[i] = nullAS; }
		}
	}
}

void mvkFinalizePushDescriptorArgBuf(const MVKDescriptorSetLayout* twin, void* dst, uint64_t dstGPUAddress,
                                     const void* staged, size_t stagedSize) {
	assert(twin->argBufMode() == MVKArgumentBufferMode::Metal3);
	assert(!twin->isGPUAllocationVariable()); // Push descriptor set layouts cannot be variable
	uint32_t gpuSize = twin->gpuSize();
	assert(stagedSize <= gpuSize);
	char* base = static_cast<char*>(dst);
	if (staged && stagedSize) { memcpy(base, staged, stagedSize); }
	memset(base + stagedSize, 0, gpuSize - stagedSize);
	writeArgBufMetal3Fixups(twin, base, dstGPUAddress, twin->auxOffsets(), twin->gpuAuxBase());
	// an acceleration-structure binding that was never pushed is still zero here — in the
	// staged bytes or in the tail just cleared — and must trace as a miss like any other
	// unwritten slot ("a well-formed argument buffer of null resources", MVKCmdDispatch.mm).
	if (twin->hasAccelStructBindings()) {
		uint64_t nullAS = mvkNullAccelStructAddress(twin);
		if ( !mvkASTestSkipPrefill() ) { writeArgBufMetal3NullAccelStructs(twin, base, 0, nullAS, true); }
		if (mvkASTestPrefillObs()) { mvkASPrefillObsLog("push", twin, base, 0, nullAS); }
	}
}

const MVKMTLBufferAllocation* mvkUploadPushDescriptorArgBuf(
	MVKCommandEncoder* cmdEncoder,
	const MVKDescriptorSetLayout* twin,
	const void* staged,
	size_t stagedBytes,
	const char* siteFile,
	int siteLine) {
	if (!cmdEncoder || !twin) { return nullptr; }
	uint32_t argBufSize = twin->gpuSize();
	if (!argBufSize) { return nullptr; }
	const MVKMTLBufferAllocation* pdBuf = cmdEncoder->getTempMTLBuffer(argBufSize, false, false, siteFile, siteLine);
	if (!pdBuf || !pdBuf->_mtlBuffer || pdBuf->_length < argBufSize) { return nullptr; }
	void* contents = pdBuf->getContents();
	if (!contents) { return nullptr; }
	size_t copyBytes = staged ? std::min<size_t>(stagedBytes, argBufSize) : 0;
	uint64_t pdAddress = pdBuf->_mtlBuffer.gpuAddress + pdBuf->_offset;
	mvkFinalizePushDescriptorArgBuf(twin, contents, pdAddress, staged, copyBytes);
	return pdBuf;
}

static uint32_t maxGPUSize(MVKDescriptorGPULayout layout, const MVKPhysicalDeviceArgumentBufferSizes& sizes) {
	switch (layout) {
		case MVKDescriptorGPULayout::None:          return 0;
		case MVKDescriptorGPULayout::Texture:       return sizes.texture.size;
		case MVKDescriptorGPULayout::Sampler:       return sizes.sampler.size;
		case MVKDescriptorGPULayout::Buffer:        return sizes.pointer.size;
		case MVKDescriptorGPULayout::AccelStruct:   return sizes.ulong.size;   // inline-header layout: the slot is a ulong address, measured per device
		case MVKDescriptorGPULayout::TexBufSoA:     return sizes.texture.size + sizes.pointer.size;
		case MVKDescriptorGPULayout::TexSampSoA:    return sizes.texture.size + sizes.sampler.size;
		case MVKDescriptorGPULayout::Tex2SampSoA:       return sizes.texture.size * 2 + sizes.sampler.size;
		case MVKDescriptorGPULayout::Tex3SampSoA:       return sizes.texture.size * 3 + sizes.sampler.size;
		case MVKDescriptorGPULayout::PlanarTex2SampSoA: return sizes.texture.size * 2 + sizes.sampler.size * 2;
		case MVKDescriptorGPULayout::PlanarTex3SampSoA: return sizes.texture.size * 3 + sizes.sampler.size * 3;
		case MVKDescriptorGPULayout::BufferAuxSize:     return sizes.pointer.size; // Aux is handled separately
		case MVKDescriptorGPULayout::BufferSized:   return sizes.pointer.size + sizeof(uint64_t);
		case MVKDescriptorGPULayout::InlineData:
		case MVKDescriptorGPULayout::OutlinedData:
			// Should be handled separately
			assert(0);
			return 0;
	}
}

/**
 * If you need to be able to allocate up to `groups` groups of `elemAlign`-aligned elements totalling `size` bytes from a buffer
 * where each group is aligned to `groupAlign`, calculates the amount of space required to do that
 */
static uint64_t calcGroupSizeWithPaddingU64(uint64_t size, uint64_t groups, uint64_t elemAlign, uint64_t groupAlign, bool& overflowed) {
	if (overflowed || elemAlign == 0 || groupAlign == 0) { return size; }
	groups = std::min(groups, size / elemAlign);	// Each group needs at least one element
	const uint64_t pad = std::max(elemAlign, groupAlign) - elemAlign;
	if (pad && groups > (std::numeric_limits<uint64_t>::max() - size) / pad) { overflowed = true; return std::numeric_limits<uint64_t>::max(); }
	return (size + groups * pad) & ~(groupAlign - 1);
}

MVKDescriptorPool::MVKDescriptorPool(MVKDevice* device): MVKVulkanAPIDeviceObject(device) {}

// MVK_DESCPOOL_TEST_NO_DATA_ALIGN=1 makes the per-set group alignment fall back to gpuAlign,
// discarding the 16-byte raise an inline-uniform-block pool applies.
//
// ⚠ THE ASSERT THAT WOULD HAVE CAUGHT THIS IS DELETED IN RELEASE. MVKDescriptorSet.mm asserts the
// pool's alignment covers the layout's, and NDEBUG=1 removes it — so on a shipping build an
// under-aligned pool is silent until a Metal constant buffer is bound at a bad offset. The DP
// records below are the Release-visible form of that assert.
static bool mvkDescPoolNoDataAlign() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noAlign = [] {
		const char* s = getenv("MVK_DESCPOOL_TEST_NO_DATA_ALIGN");
		return mvkTestKnobOn(s);
	}();
	return noAlign;
#else
	return false;
#endif
}

// Diagnostic toggle: MVK_DESCPOOL_TEST_NO_IUB_AUX=1 restores the legacy pool budget that
// omits inline uniform block aux offsets and aux-buffer record elements.
static bool mvkDescPoolTestNoIUBAux() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noIUBAux = [] {
		const char* s = getenv("MVK_DESCPOOL_TEST_NO_IUB_AUX");
		return mvkTestKnobOn(s);
	}();
	return noIUBAux;
#else
	return false;
#endif
}

// DP records: one per descriptor pool at creation, one per set at allocation. Off unless
// MVK_PRESENT_OBS_FILE is set; they append, like every other obs record here.
static void mvkDescPoolObsLog(const char* fmt, ...) __printflike(1, 2);
static void mvkDescPoolObsLog(const char* fmt, ...) {
	static const char* const obsPath = getenv("MVK_PRESENT_OBS_FILE");
	if (!obsPath || !*obsPath) { return; }
	va_list args;
	va_start(args, fmt);
	mvkAppendPresentObsVFmt(obsPath, fmt, args);
	va_end(args);
}

MVKDescriptorPool* MVKDescriptorPool::Create(MVKDevice* device, const VkDescriptorPoolCreateInfo* pCreateInfo) {
	using Constructor = MVKInlineObjectConstructor<MVKDescriptorPool>;
	MVKArrayRef pools(pCreateInfo->pPoolSizes, pCreateInfo->poolSizeCount);
	MVKArgumentBufferMode argBufMode = pickArgumentBufferMode(device);
	const MVKPhysicalDeviceArgumentBufferSizes& sizes = device->getPhysicalDevice()->getArgumentBufferSizes();
	uint32_t gpuAlign = std::max(std::max<uint32_t>(sizes.texture.align, sizes.sampler.align), std::max<uint32_t>(sizes.pointer.align, 1));
	uint32_t cpuAlign = alignof(id);
	uint64_t gpuSize = 0;
	uint64_t cpuSize = 0;
	uint64_t numElem = 0;
	uint64_t numAuxOffset = 0;
	uint64_t inlineUniformSize = 0;
	bool gpuOverflow = false;
	bool cpuOverflow = false;
	bool iubOverflow = false;
	bool usesAuxBuffer = false;

	for (const auto& pool : pools) {
		if (pool.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
			inlineUniformSize = mvkAddCheckedU64(inlineUniformSize, pool.descriptorCount, iubOverflow);
			continue;
		}
		MVKDescriptorGPULayout gpu = pickGPULayout(pool.type, 1, argBufMode, device);
		MVKDescriptorCPULayout cpu = pickCPULayout(pool.type, 1, argBufMode, device);
		const uint64_t descCnt = pool.descriptorCount;
		numElem = mvkAddCheckedU64(numElem, mvkMulCheckedU64(descriptorGPUBindingCount(gpu), descCnt, gpuOverflow), gpuOverflow);
		cpuSize = mvkAddCheckedU64(cpuSize, mvkMulCheckedU64(alignDescriptorOffset(descriptorCPUSize(cpu), cpuAlign), descCnt, cpuOverflow), cpuOverflow);
		gpuSize = mvkAddCheckedU64(gpuSize, mvkMulCheckedU64(alignDescriptorOffset(maxGPUSize(gpu, sizes), gpuAlign), descCnt, gpuOverflow), gpuOverflow);
		// a texel-buffer binding claims an aux offset and an aux-array slot too, so the
		// pool has to budget for both, or a set allocated from it lands short.
		if (needsAuxOffset(gpu)) {
			numAuxOffset = mvkAddCheckedU64(numAuxOffset, descCnt, cpuOverflow);
		}
		usesAuxBuffer |= needsAuxBuf(gpu, pool.type);
	}

	// the loop above `continue`s past INLINE_UNIFORM_BLOCK, but an OutlinedData inline block
	// claims an aux offset for its data, made that two (plus an aux-buffer record) under
	// the robustness clamps, and it takes one aux-buffer element index whenever the set has an aux
	// buffer at all (writeAuxOffsets). A set allocates its own aux offsets only when another binding
	// makes it variable, so the shortfall hid until then — MEASURED: an inline block beside a
	// variable storage buffer, with robustBufferAccess on, ran out of pool memory at set 205 of the
	// 256 the pool was sized for. The inline blocks are counted by maxInlineUniformBlockBindings,
	// since their pool size is a byte count.
	auto* iubPoolInfo = (inlineUniformSize || iubOverflow)
		? mvkFindStructInChain<VkDescriptorPoolInlineUniformBlockCreateInfo>(pCreateInfo, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO)
		: nullptr;
	if (iubPoolInfo && !mvkDescPoolTestNoIUBAux()) {
		const bool iubMeta = device->usesInlineUniformBlockMeta();
		const VkDescriptorType iubType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
		MVKDescriptorGPULayout iubGPU = pickGPULayout(iubType, 1, argBufMode, device);
		const uint64_t iubBindings = iubPoolInfo->maxInlineUniformBlockBindings;
		numAuxOffset = mvkAddCheckedU64(numAuxOffset, mvkMulCheckedU64(numAuxOffsetsFor(iubGPU, iubType, iubMeta), iubBindings, cpuOverflow), cpuOverflow);
		usesAuxBuffer |= needsAuxBuf(iubGPU, iubType, iubMeta);
		if (usesAuxBuffer) { numElem = mvkAddCheckedU64(numElem, iubBindings, gpuOverflow); }
	}

	if (numAuxOffset) {
		// Aux offsets are allocated on the CPU buffer
		const uint64_t auxOffsetBytes = mvkMulCheckedU64(numAuxOffset, sizeof(uint32_t), cpuOverflow);
		cpuSize = mvkAddCheckedU64(cpuSize, calcGroupSizeWithPaddingU64(auxOffsetBytes, pCreateInfo->maxSets, alignof(uint32_t), cpuAlign, cpuOverflow), cpuOverflow);
	}

	uint32_t dataAlign = gpuAlign;
	if (inlineUniformSize || iubOverflow) {
		auto* info = mvkFindStructInChain<VkDescriptorPoolInlineUniformBlockCreateInfo>(pCreateInfo, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO);
		if (info) {
			const uint64_t maxIubBindings = info->maxInlineUniformBlockBindings;
			if (argBufMode == MVKArgumentBufferMode::Off || mayDisableArgumentBuffers(device)) {
				if (iubOverflow) { cpuOverflow = true; }
				cpuSize = mvkAddCheckedU64(cpuSize, calcGroupSizeWithPaddingU64(inlineUniformSize, maxIubBindings, 4, cpuAlign, cpuOverflow), cpuOverflow);
			}
			MVKDescriptorGPULayout gpuLayout = pickGPULayout(VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 1, argBufMode, device);
			if (gpuLayout == MVKDescriptorGPULayout::OutlinedData) {
				// Add space for the pointers
				gpuSize = mvkAddCheckedU64(gpuSize, mvkMulCheckedU64(alignDescriptorOffset(sizes.pointer.size, gpuAlign), maxIubBindings, gpuOverflow), gpuOverflow);
				// Outlined data is 16-byte aligned
				dataAlign = std::max(dataAlign, 16u);
			}
			if (gpuLayout != MVKDescriptorGPULayout::None) {
				if (iubOverflow) { gpuOverflow = true; }
				gpuSize = mvkAddCheckedU64(gpuSize, calcGroupSizeWithPaddingU64(inlineUniformSize, maxIubBindings, 4, dataAlign, gpuOverflow), gpuOverflow);
			}
		}
	}

	if (usesAuxBuffer) {
		// One entry is also used at the beginning of each set for the pointer to the aux buffer
		numElem = mvkAddCheckedU64(numElem, pCreateInfo->maxSets, gpuOverflow);
		gpuSize = mvkAddCheckedU64(gpuSize, mvkMulCheckedU64(alignDescriptorOffset(maxGPUSize(MVKDescriptorGPULayout::Buffer, sizes), gpuAlign), pCreateInfo->maxSets, gpuOverflow), gpuOverflow);
		// The aux buffer is sized relative to the number of total elements in a descriptor, rather than the number of bindings with aux buffers.
		// ⚠ THE ELEMENT IS `MVKDescriptorGPUMeta`, 8 BYTES, and has been since widened it from
		// a bare `uint32_t`. Keeping the narrower width under-budgets the aux area by half
		// (previously masked when only buffer bindings claimed a record and group padding
		// absorbed the shortfall, surfacing as VK_ERROR_OUT_OF_POOL_MEMORY when additional
		// descriptor classes claim metadata). `alignof` matches the element width because
		// shaders load these entries as 8-byte-aligned `uint2` values.
		const uint64_t metaBytes = mvkMulCheckedU64(numElem, sizeof(MVKDescriptorGPUMeta), gpuOverflow);
		gpuSize = mvkAddCheckedU64(gpuSize, calcGroupSizeWithPaddingU64(metaBytes, pCreateInfo->maxSets, alignof(uint64_t), gpuAlign, gpuOverflow), gpuOverflow);
	}

	bool hostOnly = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT) && argBufMode != MVKArgumentBufferMode::ArgEncoder;

	// Apply Metal constant buffer offset alignment padding for descriptor sets
	const uint32_t mtlCbufAlign = (uint32_t)device->getPhysicalDevice()->getMetalFeatures()->mtlConstantBufferAlignment;
	const uint32_t layoutAlign = dataAlign;
	const uint32_t cbufAlign = std::max(mvkDescPoolNoDataAlign() ? gpuAlign : dataAlign,
										hostOnly || argBufMode == MVKArgumentBufferMode::Off ? 1u : mtlCbufAlign);
	gpuSize = calcGroupSizeWithPaddingU64(gpuSize, pCreateInfo->maxSets, gpuAlign, cbufAlign, gpuOverflow);
	gpuAlign = cbufAlign;
	// DP: the pool's group alignment against the alignment its LAYOUT demanded. poolAlign must
	// cover layoutAlign; the assert that used to say so is compiled out in Release.
	mvkDescPoolObsLog("DP pool poolAlign=%u layoutAlign=%u iub=%llu maxSets=%u\n",
					  cbufAlign, layoutAlign, (unsigned long long)inlineUniformSize, pCreateInfo->maxSets);

	// Pad ourselves to reduce the amount of space wasted in driver padding
	const uint64_t finalGpuAlign = hostOnly ? gpuAlign : (gpuSize < 16384 ? 256u : 16384u);
	gpuSize = mvkAlignCheckedU64(gpuSize, finalGpuAlign, gpuOverflow);

	// MVKDescriptorSet offsets/sizes and pool used counters are uint32_t, and Metal
	// buffers are capped by maxMTLBufferSize. Reject overflow or over-limit pool sizes before
	// allocating host or device memory rather than wrapping 32-bit counters to a tiny buffer.
	const uint64_t maxU32 = std::numeric_limits<uint32_t>::max();
	const uint64_t maxPoolGPUBufSize = std::min<uint64_t>(
		device->getPhysicalDevice()->getMetalFeatures()->maxMTLBufferSize, maxU32);
	const uint64_t setArrayBytes = mvkMulCheckedU64(pCreateInfo->maxSets, sizeof(MVKDescriptorSetListItem), cpuOverflow);
	uint64_t totalHostBytes = mvkAddCheckedU64(setArrayBytes, cpuSize, cpuOverflow);
	if (hostOnly) {
		if (gpuOverflow || gpuSize > maxU32) { cpuOverflow = true; }
		totalHostBytes = mvkAddCheckedU64(totalHostBytes, gpuSize, cpuOverflow);
	}
	const bool gpuTooLarge = !hostOnly && (gpuOverflow || gpuSize > maxPoolGPUBufSize);
	const bool hostTooLarge = cpuOverflow || cpuSize > maxU32 || totalHostBytes > maxU32;
	if (gpuTooLarge || hostTooLarge) {
		void* emptyCpu = nullptr;
		void* emptyGpu = nullptr;
		MVKDescriptorPool* failedPool = Constructor::Create(
			std::tuple {
				Constructor::Uninit(&MVKDescriptorPool::_descriptorSets, 0),
				Constructor::Allocate(&emptyCpu, 0, cpuAlign),
				Constructor::Allocate(&emptyGpu, 0, gpuAlign)
			},
			device
		);
		failedPool->_cpuBuffer.manualConstruct(static_cast<char*>(emptyCpu), 0);
		failedPool->_cpuBufferAlignment = cpuAlign;
		failedPool->_gpuBufferAlignment = gpuAlign;
		failedPool->_freeAllowed = false;
		if (gpuTooLarge) {
			failedPool->setConfigurationResult(device->reportError(
				VK_ERROR_OUT_OF_DEVICE_MEMORY,
				"vkCreateDescriptorPool: Requested descriptor pool GPU buffer size (%llu bytes%s) exceeds maximum supported pool buffer size (%llu bytes).",
				(unsigned long long)gpuSize, gpuOverflow ? " (overflow)" : "", (unsigned long long)maxPoolGPUBufSize));
		} else {
			failedPool->setConfigurationResult(device->reportError(
				VK_ERROR_OUT_OF_HOST_MEMORY,
				"vkCreateDescriptorPool: Requested descriptor pool host allocation (%llu bytes%s) exceeds maximum supported pool size (%llu bytes).",
				(unsigned long long)totalHostBytes, cpuOverflow ? " (overflow)" : "", (unsigned long long)maxU32));
		}
		return failedPool;
	}

	void* cpuBuffer;
	void* hostOnlyGPUBuffer;
	const size_t cpuSizeSz = static_cast<size_t>(cpuSize);
	const size_t gpuSizeSz = static_cast<size_t>(gpuSize);

	MVKDescriptorPool* ret = Constructor::Create(
		std::tuple {
			Constructor::Uninit(&MVKDescriptorPool::_descriptorSets, pCreateInfo->maxSets),
			Constructor::Allocate(&cpuBuffer, cpuSizeSz, cpuAlign),
			Constructor::Allocate(&hostOnlyGPUBuffer, hostOnly ? gpuSizeSz : 0, gpuAlign)
		},
		device
	);

	ret->_cpuBuffer.manualConstruct(static_cast<char*>(cpuBuffer), cpuSizeSz);
	ret->_cpuBufferAlignment = cpuAlign;
	ret->_gpuBufferAlignment = gpuAlign;
	ret->_hasInlineUniformBlock = (inlineUniformSize != 0);
	ret->_freeAllowed = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

	if (gpuSizeSz) {
		if (hostOnly) {
			ret->_gpuBuffer = { static_cast<char*>(hostOnlyGPUBuffer), gpuSizeSz };
		} else @autoreleasepool {
			ret->_gpuBufferObject = [device->getPhysicalDevice()->getMTLDevice() newBufferWithLength:gpuSizeSz options:MTLResourceStorageModeShared];
			if ( !ret->_gpuBufferObject ) {
				// A {NULL, gpuSize} span would be memcpy'd into by every descriptor write. The pool is
				// returned with a failed configuration result; vkCreateDescriptorPool destroys it.
				ret->_gpuBuffer = { nullptr, 0 };
				ret->setConfigurationResult(device->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateDescriptorPool: Could not allocate a %zu-byte descriptor-set buffer.", gpuSizeSz));
			} else {
			ret->_gpuBuffer = { static_cast<char*>([ret->_gpuBufferObject contents]), gpuSizeSz };
			if (argBufMode == MVKArgumentBufferMode::Metal3)
				ret->_gpuBufferGPUAddress = ret->_gpuBufferObject.gpuAddress;
			ret->setMetalObjectLabel(ret->_gpuBufferObject, @"Descriptor set buffer");
			}
		}
	}

	if (device->usesDescriptorSetColdRecords() && argBufMode != MVKArgumentBufferMode::ArgEncoder && ret->_descriptorSets.size() > 0) {
		ret->_samplerRecordArena = std::make_unique<MVKDescriptorPoolSamplerArena>();
		const auto* setBegin = ret->_descriptorSets.data();
		const auto* setEnd = setBegin + ret->_descriptorSets.size();
		device->registerDescriptorPool(setBegin, setEnd, ret);
	}

	return ret;
}

MVKDescriptorPool::~MVKDescriptorPool() {
	if (_device && _descriptorSets.size() > 0) {
		if (auto* mfx = _device->getMetalFXManagerIfExists()) {
			mfx->clearPendingInteropSetsInRange(&_descriptorSets[0].allocated, &_descriptorSets[_descriptorSets.size() - 1].allocated);
		}
	}
	if (_device && _device->hasSparseAliasedDescriptorSets() && _descriptorSets.size() > 0) {
		_device->clearDescriptorSetsSparseAliasedInRange(&_descriptorSets[0].allocated, &_descriptorSets[_descriptorSets.size() - 1].allocated);
	}
	if (_device && _samplerRecordArena) {
		_device->unregisterDescriptorPool(this);
	}
	[_gpuBufferObject release];
	_samplerRecordArena.reset();
	_gsCPUBufferArena.reset();
	if (mvkDescTestIOSurfLockObs()) {
		fprintf(stderr, "IOSURFLOCK reader_locks=%llu writer_locks=%llu\n",
		        (unsigned long long)sIOSurfReaderLocks.exchange(0, std::memory_order_relaxed),
		        (unsigned long long)sIOSurfWriterLocks.exchange(0, std::memory_order_relaxed));
	}
}

MVKDescriptorSetSamplerRecords* MVKDescriptorPool::allocateSamplerRecordsForSet(MVKDescriptorSet* set) {
	if (!_samplerRecordArena || !set || !set->layout) { return nullptr; }
	return _samplerRecordArena->getOrAllocateForSet(set, _device);
}

void MVKDescriptorPool::updateSamplerRecordSlot(MVKDescriptorSetSamplerRecords* sr,
                                                uint32_t dynOrdinal,
                                                uint32_t recIdx,
                                                MVKSamplerRecord newRec,
                                                bool deviceUsesLodBias,
                                                bool deviceUsesReduction) {
	if (!_samplerRecordArena || !sr) { return; }
	_samplerRecordArena->updateSlot(sr, dynOrdinal, recIdx, newRec,
	                                deviceUsesLodBias, deviceUsesReduction,
	                                _device->nextSamplerRecordRevision());
}

// Find and return an array of variable descriptor counts from the pNext chain of pCreateInfo,
// or return nullptr if the chain does not include variable descriptor counts.
static const uint32_t* getVariableDecriptorCounts(const VkDescriptorSetAllocateInfo* pAllocateInfo) {
	auto* counts = mvkFindStructInChain<VkDescriptorSetVariableDescriptorCountAllocateInfo>(pAllocateInfo, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
	return counts && counts->descriptorSetCount ? counts->pDescriptorCounts : nullptr;
}

VkResult MVKDescriptorPool::allocateDescriptorSets(const VkDescriptorSetAllocateInfo* pAllocateInfo,
                                                   VkDescriptorSet* pDescriptorSets)
{
	const uint32_t* pVarDescCounts = getVariableDecriptorCounts(pAllocateInfo);
	const VkDescriptorSetLayout* pSetLayouts = pAllocateInfo->pSetLayouts;
	for (uint32_t dsIdx = 0, end = pAllocateInfo->descriptorSetCount; dsIdx < end; dsIdx++) {
		MVKDescriptorSetLayout* mvkDSL = reinterpret_cast<MVKDescriptorSetLayout*>(pSetLayouts[dsIdx]);
		if (!mvkDSL->isPushDescriptorSetLayout()) {
			if (MVKDescriptorSet* set = allocateDescriptorSet()) {
				pDescriptorSets[dsIdx] = reinterpret_cast<VkDescriptorSet>(set);
				VkResult res = initDescriptorSet(mvkDSL, (pVarDescCounts ? pVarDescCounts[dsIdx] : 0), set);
				if (res != VK_SUCCESS) {
					// initDescriptorSet may partially fill the descriptor set if it fails, so free that too
					freeDescriptorSets(dsIdx + 1, pDescriptorSets);
					std::fill_n(pDescriptorSets, pAllocateInfo->descriptorSetCount, VK_NULL_HANDLE);
					return res;
				}
			} else {
				if (dsIdx)
					freeDescriptorSets(dsIdx, pDescriptorSets);
				std::fill_n(pDescriptorSets, pAllocateInfo->descriptorSetCount, VK_NULL_HANDLE);
				return VK_ERROR_OUT_OF_POOL_MEMORY;
			}

		}
	}
	return VK_SUCCESS;
}

static std::optional<std::pair<uint32_t, uint32_t>> allocate(bool freeAllowed, MVKDescriptorPoolFreeList& freeList, uint32_t size, uint32_t& bumpCur, size_t bumpEnd) {
	if (!size)
		return std::pair<uint32_t, uint32_t>(0, 0);
	if (freeAllowed && freeList.freeSize() >= size)
		if (auto alloc = freeList.get(size, size))
			return alloc;
	// wrap-free uint32_t bump check (prevents bumpCur + size mod 2^32 OOB wrap on <4 GiB pools).
	if (size <= bumpEnd && bumpCur <= bumpEnd - size) {
		auto res = std::pair<uint32_t, uint32_t>(bumpCur, size);
		bumpCur += size;
		return res;
	}
	return std::nullopt;
}

static VkResult pickOOMError(const MVKDescriptorPoolFreeList& free, MVKArrayRef<char> buffer, size_t bufferUsed, size_t needed) {
	size_t totalFree = free.freeSize() + buffer.size() - bufferUsed;
	return totalFree >= needed ? VK_ERROR_FRAGMENTED_POOL : VK_ERROR_OUT_OF_POOL_MEMORY;
}

MVKDescriptorSet* MVKDescriptorPool::allocateDescriptorSet() {
	if (_firstFreeDescriptorSet) {
		static_assert(offsetof(MVKDescriptorSetListItem, allocated) == 0);
		static_assert(offsetof(MVKDescriptorSetListItem, freed) == 0);
		MVKDescriptorSetListItem* set = _firstFreeDescriptorSet;
		_firstFreeDescriptorSet = set->freed.next;
		return &set->allocated;
	} else if (_numAllocatedDescriptorSets < _descriptorSets.size()) {
		return &_descriptorSets[_numAllocatedDescriptorSets++].allocated;
	} else {
		return nullptr;
	}
}

bool MVKDescriptorPool::usesGSCPUBufferArena(const MVKDescriptorSetLayout* dsl) const {
	return dsl != nullptr &&
	       dsl->hasGeometryDirectBindBindings() &&
	       dsl->argBufMode() == MVKArgumentBufferMode::Metal3;
}

VkResult MVKDescriptorPool::initDescriptorSet(MVKDescriptorSetLayout* mvkDSL, uint32_t variableDescriptorCount, MVKDescriptorSet* set) {
	const bool useGSArena = usesGSCPUBufferArena(mvkDSL);
	assert(mvkDSL->gpuAlignment() <= _gpuBufferAlignment);
	assert(useGSArena ? (mvkDSL->cpuAlignment() <= 16u) : (mvkDSL->cpuAlignment() <= _cpuBufferAlignment));
	const uint64_t maxU32 = std::numeric_limits<uint32_t>::max();
	bool sizeOverflow = false;
	uint64_t auxOffsetSize64 = 0;
	uint64_t gpuBase64 = mvkDSL->gpuAuxBaseU64(variableDescriptorCount);
	uint64_t cpuSize64 = mvkDSL->cpuSizeU64(variableDescriptorCount);
	uint64_t gpuSize64 = mvkDSL->gpuSizeU64(variableDescriptorCount);
	uint64_t sizeBufSize64 = mvkDSL->sizeBufSizeU64(variableDescriptorCount);
	MVKMTLArgumentEncoder* argenc = nullptr;
	if (mvkDSL->isMainGPUBufferVariable()) {
		auxOffsetSize64 = static_cast<uint64_t>(mvkDSL->numAuxOffsets()) * sizeof(uint32_t);
		if (mvkDSL->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
			argenc = &mvkDSL->getVariableArgumentEncoder(variableDescriptorCount);
			gpuBase64 = mvkAlignCheckedU64(argenc->getEncodedLength(), sizeof(uint64_t), sizeOverflow);
			gpuSize64 = gpuBase64;
		}
	} else if (mvkDSL->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
		argenc = &mvkDSL->getNonVariableArgumentEncoder();
	}

	new (set) MVKDescriptorSet();
	set->layout = mvkDSL;
	if (argenc) {
		set->argEnc = argenc;
	} else {
		new (&set->samplerRecords) std::atomic<MVKDescriptorSetSamplerRecords*>(nullptr);
	}
	set->variableDescriptorCount = variableDescriptorCount;

	// compute CPU/aux/GPU sizes in checked uint64_t so variable counts or alignments
	// cannot wrap uint32_t to 0 or bypass pool bounds checks.
	const uint32_t cpuAllocAlign = useGSArena ? 16u : _cpuBufferAlignment;
	const uint64_t cpuTotal64 = mvkAddCheckedU64(cpuSize64, auxOffsetSize64, sizeOverflow);
	const uint64_t cpuAllocSize64 = mvkAlignCheckedU64(cpuTotal64, cpuAllocAlign, sizeOverflow);
	const uint64_t sizeBufBytes64 = mvkMulCheckedU64(sizeBufSize64, sizeof(MVKDescriptorGPUMeta), sizeOverflow);
	if (sizeOverflow || cpuAllocSize64 > maxU32 || gpuBase64 > maxU32 || gpuSize64 > maxU32 || sizeBufBytes64 > maxU32) {
		return VK_ERROR_OUT_OF_POOL_MEMORY;
	}
	const uint32_t cpuSize = static_cast<uint32_t>(cpuSize64);
	const uint32_t auxOffsetSize = static_cast<uint32_t>(auxOffsetSize64);
	const uint32_t cpuAllocSize = static_cast<uint32_t>(cpuAllocSize64);
	const uint32_t gpuBase = static_cast<uint32_t>(gpuBase64);
	if (cpuAllocSize) {
		if (useGSArena) {
			if (!_gsCPUBufferArena) {
				_gsCPUBufferArena = std::make_unique<MVKDescriptorPoolGSCPUArena>();
			}
			char* gsCPU = _gsCPUBufferArena->allocate(cpuAllocSize);
			if (!gsCPU) {
				return VK_ERROR_OUT_OF_HOST_MEMORY;
			}
			set->setCPUBuffer(gsCPU, cpuAllocSize);
		} else if (auto cpu = allocate(_freeAllowed, _cpuBufferFreeList, cpuAllocSize, _cpuBufferUsed, _cpuBuffer.size())) {
			set->setCPUBuffer(&_cpuBuffer[cpu->first], cpu->second);
		} else {
			return pickOOMError(_cpuBufferFreeList, _cpuBuffer, _cpuBufferUsed, cpuAllocSize);
		}
	}

	if (mvkDSL->numAuxOffsets()) {
		if (auxOffsetSize) {
			uint32_t* auxIndices = reinterpret_cast<uint32_t*>(set->cpuBuffer + cpuSize);
			set->auxIndices = auxIndices;
			if (mvkDSL->isMainGPUBufferVariable()) {
				gpuSize64 = writeAuxOffsetsU64(auxIndices, mvkDSL->numAuxOffsets(), mvkDSL->bindings(), gpuBase64, sizeBufBytes64, sizeOverflow);	// the set-side copy has the same length
			}
		} else {
			set->auxIndices = mvkDSL->auxOffsets();
		}
	}
	const uint64_t gpuAllocSize64 = mvkAlignCheckedU64(gpuSize64, _gpuBufferAlignment, sizeOverflow);
	if (sizeOverflow || gpuSize64 > maxU32 || gpuAllocSize64 > maxU32) {
		return VK_ERROR_OUT_OF_POOL_MEMORY;
	}
	const uint32_t gpuSize = static_cast<uint32_t>(gpuSize64);
	const uint32_t gpuAllocSize = static_cast<uint32_t>(gpuAllocSize64);
	if (gpuAllocSize) {
		if (auto gpu = allocate(_freeAllowed, _gpuBufferFreeList, gpuAllocSize, _gpuBufferUsed, _gpuBuffer.size())) {
			set->setGPUBuffer(_gpuBufferObject, _gpuBuffer.data(), gpu->first, gpu->second);
			// DP.s: where this set's payload actually landed. The CONSEQUENCE of the pool
			// alignment above — a Metal constant buffer bound at a non-16-aligned offset is the
			// harm, and only the per-set offset can show it.
			//
			// ⚠ INLINE-UNIFORM POOLS ONLY, AND THAT GUARD IS A PERFORMANCE FIX, NOT TIDINESS.
			// This is the per-DESCRIPTOR-SET path — orders of magnitude hotter than every other
			// obs record here (PT/C/D are per present, R/RP are per view resolve). Measured
			// 21.79 us per fopen/fprintf/fclose, so an unguarded record costs ~2.2 ms per frame
			// at only 100 sets/frame, and MVK_PRESENT_OBS_FILE is armed for exactly the perf legs
			// that would be ruined by it — this project has withdrawn a published claim over a
			// 1.32 ms delta. The gate that reads these records only ever looks at inline-uniform
			// pools, so nothing is lost.
			if (_hasInlineUniformBlock) {
				mvkDescPoolObsLog("DP.s set off=%u size=%u poolAlign=%u\n",
								  (unsigned)gpu->first, (unsigned)gpuAllocSize,
								  (unsigned)_gpuBufferAlignment);
			}
		} else {
			return pickOOMError(_gpuBufferFreeList, _gpuBuffer, _gpuBufferUsed, gpuAllocSize);
		}
	}

	if (set->cpuBuffer && cpuSize)
		memset(set->cpuBuffer, 0, cpuSize);
	if (set->gpuBuffer)
		memset(set->gpuBuffer, 0, gpuSize);

	if (mvkDSL->numAuxOffsets() || mvkDSL->immutableSamplers().size() != 0) {
		// Need to write aux buffer pointers and immutable samplers to GPU buffer
		const uint32_t* indices = set->auxIndices;
		uint32_t baseOffset = set->gpuBufferOffset;
		switch (mvkDSL->argBufMode()) {
			case MVKArgumentBufferMode::ArgEncoder: {
				id<MTLBuffer> buffer = _gpuBufferObject;
				id<MTLArgumentEncoder> enc = argenc->getEncoder();
				std::lock_guard<std::mutex> guard(argenc->_lock);
				[enc setArgumentBuffer:buffer offset:baseOffset];
				if (mvkDSL->needsSizeBuf())
					[enc setBuffer:buffer offset:baseOffset + gpuBase atIndex:0];
				for (const auto& binding : mvkDSL->bindings()) {
					if (binding.gpuLayout == MVKDescriptorGPULayout::OutlinedData)
						[enc setBuffer:buffer offset:baseOffset + indices[binding.auxIndex] atIndex:binding.argBufID];
					if (binding.hasImmutableSamplers()) {
						// SPIRV-Cross doesn't use constexpr samplers with argument buffers, so we need to bind them.
						uint32_t count = binding.descriptorCount;
						uint32_t base = binding.argBufID + descriptorTextureCount(binding.gpuLayout) * count;
						MVKSampler*const* samp = &mvkDSL->immutableSamplers()[binding.immSamplerIndex];
						for (uint32_t i = 0; i < count; i++)
							[enc setSamplerState:samp[i]->getMTLSamplerState() atIndex:base + i];
					}
				}
				break;
			}
			case MVKArgumentBufferMode::Metal3: {
				writeArgBufMetal3Fixups(mvkDSL, set->gpuBuffer, _gpuBufferGPUAddress + baseOffset, indices, gpuBase);
				break;
			}
			case MVKArgumentBufferMode::Off: {
				assert(mvkDSL->numAuxOffsets() == 0); // Should not need aux offsets if there's no GPU buffers
				break;
			}
		}
	}

	// Design note: PRE-FILL every acceleration-structure slot
	// with the device's null range. The memset above left them 0, and since no shader tests
	// for that: a trace or ray query loads the structure's header through the slot
	// unconditionally, so an unwritten or partially-bound slot would FAULT where it used to miss.
	// Behind the layout flag, so a layout with no such binding skips the walk entirely; variable-
	// count arrays are filled to THIS set's count. Argument buffers off has no GPU slot — there
	// the bind op substitutes the null range's buffer for a null CPU slot (executeBindOp).
	if (mvkDSL->hasAccelStructBindings() && set->gpuBuffer) {
		uint64_t nullAS = mvkNullAccelStructAddress(mvkDSL);
		if ( !mvkASTestSkipPrefill() ) {
			if (mvkDSL->argBufMode() == MVKArgumentBufferMode::Metal3) {
				writeArgBufMetal3NullAccelStructs(mvkDSL, set->gpuBuffer, variableDescriptorCount, nullAS, false);
			} else if (mvkDSL->argBufMode() == MVKArgumentBufferMode::ArgEncoder) {
				// ⚠ VERIFIED BY READING ONLY — no machine here runs MTLArgumentEncoder sets (macOS
				// 13+ never needs them). Same shape as the fix-up block above: the encoder is
				// shared by every set of the layout, hence its lock.
				id<MTLArgumentEncoder> enc = argenc->getEncoder();
				std::lock_guard<std::mutex> guard(argenc->_lock);
				[enc setArgumentBuffer:_gpuBufferObject offset:set->gpuBufferOffset];
				for (const auto& binding : mvkDSL->bindings()) {
					if (binding.gpuLayout != MVKDescriptorGPULayout::AccelStruct || !binding.descriptorCount) { continue; }
					uint32_t count = binding.isVariable() ? variableDescriptorCount : binding.descriptorCount;
					for (uint32_t i = 0; i < count; i++)
						*reinterpret_cast<uint64_t*>([enc constantDataAtIndex:binding.argBufID + i]) = nullAS;
				}
			}
		}
		if (mvkASTestPrefillObs() && mvkDSL->argBufMode() == MVKArgumentBufferMode::Metal3) {
			mvkASPrefillObsLog("set", mvkDSL, set->gpuBuffer, variableDescriptorCount, nullAS);
		}
	}

	if (mvkDSL->argBufMode() != MVKArgumentBufferMode::ArgEncoder) {
		const MVKDescriptorSetLayoutSamplerInfo* sInfo = mvkDSL->samplerInfo();
		if (sInfo && sInfo->hasNonZeroImmutableArray) {
			const auto bindings = mvkDSL->bindings();
			for (size_t bIdx = 0, bEnd = bindings.size(); bIdx < bEnd; bIdx++) {
				uint32_t sbIdx = sInfo->bindingIndexToSamplerInfo[bIdx];
				if (sbIdx == ~0u) { continue; }
				const auto& sb = sInfo->bindings[sbIdx];
				if (!sb.isImmutableArray) { continue; }
				const MVKDescriptorBinding& b = bindings[bIdx];
				uint32_t count = b.isVariable() ? variableDescriptorCount : b.descriptorCount;
				MVKSampler*const* imm = &mvkDSL->immutableSamplers()[b.immSamplerIndex];
				MVKDescriptorPool* selfPool = this;
				for (uint32_t elemIdx = 0; elemIdx < count; elemIdx++) {
					MVKSamplerRecord rec = imm[elemIdx] ? imm[elemIdx]->getSamplerRecord() : MVKSamplerRecord{};
					if (rec.isNonZero()) {
						setDynamicSamplerRecordElement(mvkDSL, set, sb, elemIdx, rec, selfPool);
					}
				}
			}
			if (MVKDescriptorSetSamplerRecords* sr = set->getColdRecords()) {
				sr->recordRevision.store(_device->nextSamplerRecordRevision(), std::memory_order_release);
			}
		}
	}

	return VK_SUCCESS;
}

VkResult MVKDescriptorPool::freeDescriptorSets(uint32_t count, const VkDescriptorSet* pDescriptorSets) {
	if (_device && _device->hasSparseAliasedDescriptorSets()) {
		_device->clearDescriptorSetsSparseAliased(count, pDescriptorSets);
	}
	MVKMetalFXManager* mfx = _device ? _device->getMetalFXManagerIfExists() : nullptr;
	if (_freeAllowed) {
		for (uint32_t i = 0; i < count; i++) {
			if (pDescriptorSets[i] == VK_NULL_HANDLE)
				continue;
			MVKDescriptorSetListItem* setItem = reinterpret_cast<MVKDescriptorSetListItem*>(pDescriptorSets[i]);
			MVKDescriptorSet* set = &setItem->allocated;
			if (mfx) { mfx->clearPendingInteropSet(set); }
			if (_samplerRecordArena) {
				if (MVKDescriptorSetSamplerRecords* sr = set->samplerRecords.exchange(nullptr, std::memory_order_acq_rel)) {
					_samplerRecordArena->recycle(sr, _device->nextSamplerRecordRevision());
				}
			}
			if (set->cpuBufferSize) {
				const uintptr_t p = reinterpret_cast<uintptr_t>(set->cpuBuffer);
				const uintptr_t b = reinterpret_cast<uintptr_t>(_cpuBuffer.data());
				const bool fromMainCPUBuf = (_cpuBuffer.size() > 0) && (p >= b) && ((p - b) < _cpuBuffer.size());
				if (fromMainCPUBuf) {
					_cpuBufferFreeList.add(set->cpuBuffer - _cpuBuffer.data(), set->cpuBufferSize);
				} else if (_gsCPUBufferArena) {
					_gsCPUBufferArena->recycle(set->cpuBuffer, set->cpuBufferSize);
				}
			}
			if (set->gpuBufferSize)
				_gpuBufferFreeList.add(set->gpuBufferOffset, set->gpuBufferSize);
			setItem->freed.next = _firstFreeDescriptorSet;
			_firstFreeDescriptorSet = setItem;
		}
	} else {
		// This should only be called by our own allocate functions running out of memory, in which case this is the most recent allocation.
		// Just rewind all the bump allocators.
		for (uint32_t i = 0; i < count; i++) {
			MVKDescriptorSet* set = reinterpret_cast<MVKDescriptorSet*>(pDescriptorSets[i]);
			assert(set == &_descriptorSets[_numAllocatedDescriptorSets - count + i].allocated);
			if (mfx) { mfx->clearPendingInteropSet(set); }
			if (_samplerRecordArena) {
				if (MVKDescriptorSetSamplerRecords* sr = set->samplerRecords.exchange(nullptr, std::memory_order_acq_rel)) {
					_samplerRecordArena->recycle(sr, _device->nextSamplerRecordRevision());
				}
			}
			_gpuBufferUsed -= set->gpuBufferSize;
			if (set->cpuBufferSize) {
				const uintptr_t p = reinterpret_cast<uintptr_t>(set->cpuBuffer);
				const uintptr_t b = reinterpret_cast<uintptr_t>(_cpuBuffer.data());
				const bool fromMainCPUBuf = (_cpuBuffer.size() > 0) && (p >= b) && ((p - b) < _cpuBuffer.size());
				if (fromMainCPUBuf) {
					_cpuBufferUsed -= set->cpuBufferSize;
				} else if (_gsCPUBufferArena) {
					_gsCPUBufferArena->recycle(set->cpuBuffer, set->cpuBufferSize);
				}
			}
		}
		_numAllocatedDescriptorSets -= count;
	}
	return VK_SUCCESS;
}

VkResult MVKDescriptorPool::reset(VkDescriptorPoolResetFlags flags) {
	if (_device && _descriptorSets.size() > 0) {
		if (auto* mfx = _device->getMetalFXManagerIfExists()) {
			mfx->clearPendingInteropSetsInRange(&_descriptorSets[0].allocated, &_descriptorSets[_descriptorSets.size() - 1].allocated);
		}
	}
	if (_device && _device->hasSparseAliasedDescriptorSets() && _descriptorSets.size() > 0) {
		_device->clearDescriptorSetsSparseAliasedInRange(&_descriptorSets[0].allocated, &_descriptorSets[_descriptorSets.size() - 1].allocated);
	}
	if (_freeAllowed) {
		_firstFreeDescriptorSet = nullptr;
		_cpuBufferFreeList.reset();
		_gpuBufferFreeList.reset();
	}
	if (_samplerRecordArena) {
		_samplerRecordArena->reset();
	}
	if (_gsCPUBufferArena) {
		_gsCPUBufferArena->reset();
	}
	_cpuBufferUsed = 0;
	_gpuBufferUsed = 0;
	_numAllocatedDescriptorSets = 0;
	return VK_SUCCESS;
}


#pragma mark -
#pragma mark MVKDescriptorUpdateTemplate

const VkDescriptorUpdateTemplateEntry* MVKDescriptorUpdateTemplate::getEntry(uint32_t n) const {
	return &_entries[n];
}

uint32_t MVKDescriptorUpdateTemplate::getNumberOfEntries() const {
	return (uint32_t)_entries.size();
}

VkDescriptorUpdateTemplateType MVKDescriptorUpdateTemplate::getType() const {
	return _type;
}

MVKDescriptorUpdateTemplate::MVKDescriptorUpdateTemplate(MVKDevice* device,
														 const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo) :
MVKVulkanAPIDeviceObject(device), _pipelineBindPoint(pCreateInfo->pipelineBindPoint), _type(pCreateInfo->templateType) {

	for (uint32_t i = 0; i < pCreateInfo->descriptorUpdateEntryCount; i++) {
		const auto& entry = pCreateInfo->pDescriptorUpdateEntries[i];
		_entries.push_back(entry);

		// Accumulate the size of the template. If we were given a stride, use that;
		// otherwise, assume only one info struct of the appropriate type.
		size_t entryEnd = entry.offset;
		if (entry.stride) {
			entryEnd += entry.stride * entry.descriptorCount;
		} else {
			switch (entry.descriptorType) {
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
					entryEnd += sizeof(VkDescriptorBufferInfo);
					break;

				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
				case VK_DESCRIPTOR_TYPE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
					entryEnd += sizeof(VkDescriptorImageInfo);
					break;

				case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
					entryEnd += sizeof(VkBufferView);
					break;

				case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
					entryEnd += sizeof(VkAccelerationStructureKHR);
					break;

				// For inline uniform blocks, descriptorCount is the byte count and stride is ignored.
				case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
					entryEnd += entry.descriptorCount;
					break;

				default:
					break;
			}
		}
		_size = std::max(_size, entryEnd);
	}
}

uint32_t MVKDescriptorSetLayout::computeRTDynamicOffsetCount() const {
	uint32_t count = 0;
	for (const MVKDescriptorBinding& binding : _bindings) {
		if (binding.isDynamicBuffer() && mvkIsAnyFlagEnabled(binding.stageFlags, kMVKShaderStageRayTracingMask)) {
			count += binding.descriptorCount;
		}
	}
	return count;
}
