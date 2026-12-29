/*
 * MVKCommandResourceFactory.h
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
#include "MVKFoundation.h"
#include "MVKStateTracking.h"
#include "mvk_datatypes.hpp"
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#import <Metal/Metal.h>

class MVKQueryPool;


#pragma mark -
#pragma mark MVKRPSKeyBlitImg

/**
 * Key to use for looking up cached MTLRenderPipelineState instances based on BLIT info.
 *
 * This structure can be used as a key in a std::map and std::unordered_map.
 */
typedef struct MVKRPSKeyBlitImg {
	uint16_t srcMTLPixelFormat : 12;		/**< as MTLPixelFormat */
	uint16_t dstMTLPixelFormat : 12;		/**< as MTLPixelFormat */
	uint8_t srcMTLTextureType : 4;			/**< as MTLTextureType */
	uint8_t srcFilter : 4;					/**< as MTLSamplerMinMagFilter */
	uint8_t srcAspect = 0;					/**< as VkImageAspectFlags */
	uint8_t dstSampleCount = 0;
	uint32_t srcSwizzle = 0;

	MVKRPSKeyBlitImg() : srcMTLPixelFormat(0), dstMTLPixelFormat(0), srcMTLTextureType(0), srcFilter(0) {}

	bool operator==(const MVKRPSKeyBlitImg& rhs) const {
		if (srcMTLPixelFormat != rhs.srcMTLPixelFormat) { return false; }
		if (dstMTLPixelFormat != rhs.dstMTLPixelFormat) { return false; }
		if (srcMTLTextureType != rhs.srcMTLTextureType) { return false; }
		if (srcFilter != rhs.srcFilter) { return false; }
		if (srcAspect != rhs.srcAspect) { return false; }
		if (dstSampleCount != rhs.dstSampleCount) { return false; }
		if (srcSwizzle != rhs.srcSwizzle) { return false; }
		return true;
	}

	inline MTLPixelFormat getSrcMTLPixelFormat() { return (MTLPixelFormat)srcMTLPixelFormat; }

	inline MTLPixelFormat getDstMTLPixelFormat() { return (MTLPixelFormat)dstMTLPixelFormat; }

	inline MTLSamplerMinMagFilter getSrcMTLSamplerMinMagFilter() { return (MTLSamplerMinMagFilter)srcFilter; }

	inline MTLTextureType getSrcMTLTextureType() { return (MTLTextureType)srcMTLTextureType; }

	inline bool isSrcArrayType() {
		return (srcMTLTextureType == MTLTextureType2DArray ||
				srcMTLTextureType == MTLTextureType2DMultisampleArray ||
				srcMTLTextureType == MTLTextureType1DArray);
	}

	std::size_t hash() const {
		std::size_t hash = srcMTLPixelFormat;

		hash <<= 12;
		hash |= dstMTLPixelFormat;

		hash <<= 4;
		hash |= srcMTLTextureType;

		hash <<= 4;
		hash |= srcFilter;

		hash <<= 8;
		hash |= srcAspect;

		hash <<= 8;
		hash |= dstSampleCount;

		hash <<= 32;
		hash |= srcSwizzle;
		return hash;
	}

} MVKRPSKeyBlitImg;

/**
 * Hash structure implementation for MVKRPSKeyBlitImg in std namespace,
 * so MVKRPSKeyBlitImg can be used as a key in a std::map and std::unordered_map.
 */
namespace std {
	template <>
	struct hash<MVKRPSKeyBlitImg> {
		std::size_t operator()(const MVKRPSKeyBlitImg& k) const { return k.hash(); }
	};
}


#pragma mark -
#pragma mark MVKRPSKeyClearAtt

const static uint32_t kMVKClearColorAttachmentCount = kMVKMaxColorAttachmentCount;
const static uint32_t kMVKClearAttachmentDepthIndex = kMVKClearColorAttachmentCount;
const static uint32_t kMVKClearAttachmentStencilIndex = kMVKClearAttachmentDepthIndex + 1;
const static uint32_t kMVKClearAttachmentCount = kMVKClearAttachmentStencilIndex + 1;
const static uint32_t kMVKClearAttachmentLayeredRenderingBitIndex = kMVKClearAttachmentStencilIndex + 1;

/**
 * Key to use for looking up cached MTLRenderPipelineState instances.
 * Indicates which attachments are enabled and used, and holds the Metal pixel formats for
 * each color attachment plus one depth/stencil attachment. Also holds the Metal sample count.
 * An attachment is considered used if it is enabled and has a valid Metal pixel format.
 *
 * This structure can be used as a key in a std::map and std::unordered_map.
 */
typedef struct MVKRPSKeyClearAtt {
	uint16_t flags;				// bitcount > kMVKClearAttachmentLayeredRenderingBitIndex
	uint16_t mtlSampleCount;
	uint16_t attachmentMTLPixelFormats[kMVKClearAttachmentCount];

    const static uint32_t bitFlag = 1;

    void enableAttachment(uint32_t attIdx) { mvkEnableFlags(flags, bitFlag << attIdx); }

    void disableAttachment(uint32_t attIdx) { mvkDisableFlags(flags, bitFlag << attIdx); }

    bool isAttachmentEnabled(uint32_t attIdx) { return mvkIsAnyFlagEnabled(flags, bitFlag << attIdx); }

	bool isAttachmentUsed(uint32_t attIdx) { return isAttachmentEnabled(attIdx) && attachmentMTLPixelFormats[attIdx]; }

	bool isAnyAttachmentEnabled() { return mvkIsAnyFlagEnabled(flags, (bitFlag << kMVKClearAttachmentCount) - 1); }

	void enableLayeredRendering() { mvkEnableFlags(flags, bitFlag << kMVKClearAttachmentLayeredRenderingBitIndex); }

	bool isLayeredRenderingEnabled() { return mvkIsAnyFlagEnabled(flags, bitFlag << kMVKClearAttachmentLayeredRenderingBitIndex); }

    bool operator==(const MVKRPSKeyClearAtt& rhs) const { return mvkAreEqual(this, &rhs); }

	std::size_t hash() const {
		std::size_t hash = mvkHash(&flags);
		hash = mvkHash(&mtlSampleCount, 1, hash);
		return mvkHash(attachmentMTLPixelFormats, kMVKClearAttachmentCount, hash);
	}

	void reset() {
		mvkClear(this);
		mtlSampleCount = mvkSampleCountFromVkSampleCountFlagBits(VK_SAMPLE_COUNT_1_BIT);
	}

	MVKRPSKeyClearAtt() { reset(); }

} MVKRPSKeyClearAtt;

/**
 * Hash structure implementation for MVKRPSKeyClearAtt in std namespace,
 * so MVKRPSKeyClearAtt can be used as a key in a std::map and std::unordered_map.
 */
namespace std {
    template <>
    struct hash<MVKRPSKeyClearAtt> {
        std::size_t operator()(const MVKRPSKeyClearAtt& k) const { return k.hash(); }
    };
}


#pragma mark -
#pragma mark MVKRPSKeyResolveDSAtt

enum MVKResolveDSKeyFlagBits : uint8_t {
	kMVKResolveDSKeyFlagSrcDepthArray   = 1u << 0,
	kMVKResolveDSKeyFlagSrcStencilArray = 1u << 1,
	kMVKResolveDSKeyFlagLayered         = 1u << 2,
};

typedef struct MVKRPSKeyResolveDSAtt {
	uint16_t depthMTLPixelFormat = 0;
	uint16_t stencilMTLPixelFormat = 0;
	uint8_t  sampleCount = 1;
	uint8_t  depthResolveMode = 0;
	uint8_t  stencilResolveMode = 0;
	uint8_t  flags = 0;

	bool operator==(const MVKRPSKeyResolveDSAtt& rhs) const {
		return std::memcmp(this, &rhs, sizeof(*this)) == 0;
	}
	std::size_t hash() const {
		uint64_t raw = 0;
		std::memcpy(&raw, this, sizeof(raw));
		return (std::size_t)raw;
	}
} MVKRPSKeyResolveDSAtt;
static_assert(sizeof(MVKRPSKeyResolveDSAtt) == sizeof(uint64_t), "MVKRPSKeyResolveDSAtt must pack into 8 bytes without padding");

typedef struct MVKResolveDSParams {
	uint32_t rectOffsetX = 0;
	uint32_t rectOffsetY = 0;
	uint32_t rectWidth = 0;
	uint32_t rectHeight = 0;
	uint32_t attachmentWidth = 0;
	uint32_t attachmentHeight = 0;
	uint32_t srcDepthBaseLayer = 0;
	uint32_t srcStencilBaseLayer = 0;
} MVKResolveDSParams;
static_assert(sizeof(MVKResolveDSParams) == 32, "MVKResolveDSParams must be 32 bytes");

namespace std {
	template <>
	struct hash<MVKRPSKeyResolveDSAtt> {
		std::size_t operator()(const MVKRPSKeyResolveDSAtt& k) const { return k.hash(); }
	};
}


#pragma mark -
#pragma mark MVKImageDescriptorData

/**
 * Key to use for looking up cached MVKImage instances, and to create a new MVKImage when needed.
 * The contents of this structure is a subset of the contents of the VkImageCreateInfo structure.
 *
 * This structure can be used as a key in a std::map and std::unordered_map.
 */
typedef struct MVKImageDescriptorData {
    VkImageType              imageType;
    VkFormat                 format;
    VkExtent3D               extent;
    uint32_t                 mipLevels;
    uint32_t                 arrayLayers;
    VkSampleCountFlagBits    samples;
    VkImageUsageFlags        usage;

    bool operator==(const MVKImageDescriptorData& rhs) const { return mvkAreEqual(this, &rhs); }

	std::size_t hash() const {
		return mvkHash((uint64_t*)this, sizeof(*this) / sizeof(uint64_t));
	}

    MVKImageDescriptorData() { mvkClear(this); }

} __attribute__((aligned(sizeof(uint64_t)))) MVKImageDescriptorData;

/**
 * Hash structure implementation for MVKImageDescriptorData in std namespace, so
 * MVKImageDescriptorData can be used as a key in a std::map and std::unordered_map.
 */
namespace std {
    template <>
    struct hash<MVKImageDescriptorData> {
        std::size_t operator()(const MVKImageDescriptorData& k) const { return k.hash(); }
    };
}


#pragma mark -
#pragma mark MVKBufferDescriptorData

/**
 * Key to use for looking up cached MVKBuffer instances, and to create a new MVKBuffer when needed.
 * The contents of this structure is a subset of the contents of the VkBufferCreateInfo structure.
 *
 * This structure can be used as a key in a std::map and std::unordered_map.
 */
typedef struct MVKBufferDescriptorData {
    VkDeviceSize             size;
    VkBufferUsageFlags       usage;

    bool operator==(const MVKBufferDescriptorData& rhs) const { return mvkAreEqual(this, &rhs); }

	std::size_t hash() const {
		return mvkHash((uint64_t*)this, sizeof(*this) / sizeof(uint64_t));
	}

    MVKBufferDescriptorData() { mvkClear(this); }

} __attribute__((aligned(sizeof(uint64_t)))) MVKBufferDescriptorData;

/**
 * Hash structure implementation for MVKBufferDescriptorData in std namespace, so
 * MVKBufferDescriptorData can be used as a key in a std::map and std::unordered_map.
 */
namespace std {
    template <>
    struct hash<MVKBufferDescriptorData> {
        std::size_t operator()(const MVKBufferDescriptorData& k) const { return k.hash(); }
    };
}

/**
 * Spec for a query.
 *
 * This structure can be used as a key in a std::map and std::unordered_map.
 */
typedef struct MVKQuerySpec {
	MVKQueryPool* queryPool = nullptr;
	uint32_t query = 0;

	inline void set(MVKQueryPool* qryPool, uint32_t qry) { queryPool = qryPool; query = qry; }
	inline void reset() { set(nullptr, 0); }

	bool operator==(const MVKQuerySpec& rhs) const {
		return (queryPool == rhs.queryPool) && (query == rhs.query);
	}

	std::size_t hash() const { return (size_t)queryPool ^ query; }

} MVKQuerySpec;

namespace std {
	template <>
	struct hash<MVKQuerySpec> {
		std::size_t operator()(const MVKQuerySpec& k) const { return k.hash(); }
	};
}


#pragma mark -
#pragma mark MVKCommandResourceFactory

/** 
 * This factory class consolidates the manufacturing of various pipeline components 
 * for commands whose functionality is realized through render or compute pipelines.
 */
class MVKCommandResourceFactory : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device->getVulkanAPIObject(); };

#pragma mark Command resources

	/** Returns a new MTLRenderPipelineState to support certain Vulkan BLIT commands. */
	id<MTLRenderPipelineState> newCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey,
																	 MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLSamplerState dedicated to rendering to a texture using the
	 * specified min/mag filter value to support certain Vulkan BLIT commands.
	 */
	id<MTLSamplerState> newCmdBlitImageMTLSamplerState(MTLSamplerMinMagFilter mtlFilter);

	/**
	 * Returns a new MTLRenderPipelineState dedicated to rendering to several 
	 * attachments to support clearing regions of those attachments.
	 */
	id<MTLRenderPipelineState> newCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey,
																 MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLRenderPipelineState dedicated to resolving MSAA depth/stencil
	 * attachments via an explicit fenced fragment pass.
	 */
	id<MTLRenderPipelineState> newCmdResolveDSAttachmentMTLRenderPipelineState(const MVKRPSKeyResolveDSAtt& rpsKey,
																			 MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLDepthStencilState that always writes to the depth and/or stencil attachments. */
	id<MTLDepthStencilState> newMTLDepthStencilState(bool useDepth, bool useStencil);

    /**
     * Returns a new MTLDepthStencilState configured from the specified data.
     * Returns nil if the specified data indicates depth and stencil testing is disabled.
     */
    id<MTLDepthStencilState> newMTLDepthStencilState(MVKMTLDepthStencilDescriptorData& dsData);

    /** Returns an retained MTLStencilDescriptor constructed from the stencil data. */
    MTLStencilDescriptor* newMTLStencilDescriptor(MVKMTLStencilDescriptorData& sData);

    /**
     * Returns a new MVKImage configured with content held in Private storage.
	 * The image returned is bound to an empty device memory, and can be used
	 * as a temporary image during image transfers.
     */
    MVKImage* newMVKImage(MVKImageDescriptorData& imgData);
    
    /**
     * Returns a new MVKBuffer configured with content held in Private storage.
     * The buffer returned is bound to a new device memory, also returned, and
     * can be used as a temporary buffer during buffer-image transfers.
     */
    MVKBuffer* newMVKBuffer(MVKBufferDescriptorData& buffData, MVKDeviceMemory*& buffMem);
    
    /** Returns a new MTLComputePipelineState for copying between two buffers with byte-aligned copy regions. */
    id<MTLComputePipelineState> newCmdCopyBufferBytesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for copying 4-byte-aligned buffer regions inline in a compute encoder. */
	id<MTLComputePipelineState> newCmdCopyBufferWordsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for the parallel word-copy used by the observation instruments. */
	id<MTLComputePipelineState> newCmdObsCopyWordsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for filling a buffer. */
	id<MTLComputePipelineState> newCmdFillBufferMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for clearing an image. */
	id<MTLComputePipelineState> newCmdClearColorImageMTLComputePipelineState(MVKFormatType type,
																			 MVKVulkanAPIDeviceObject* owner,
																			 bool isTextureArray);

	/** Returns a new MTLComputePipelineState for resolving an image. */
	id<MTLComputePipelineState> newCmdResolveColorImageMTLComputePipelineState(MVKFormatType type,
																			   MVKVulkanAPIDeviceObject* owner,
																			   bool isTextureArray);

	/** Returns a new MTLComputePipelineState for populating an indirect index buffer from a non-indexed indirect buffer. */
	id<MTLComputePipelineState> newCmdDrawIndirectPopulateIndexesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for converting the contents of an indirect buffer. */
	id<MTLComputePipelineState> newCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed,
																						MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for clamping an indirect-draw buffer against a GPU count (Mesh shader ). */
	id<MTLComputePipelineState> newCmdClampIndirectDrawCountMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdEncodeMeshDrawsICBMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdFinalizeMeshICBDualRangesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);	// Dual-Range ICB
	id<MTLComputePipelineState> newCmdEncodeDrawsICBMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdEncodeDrawsIndexedICBMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for converting an indirect buffer for use in a tessellated draw. */
	id<MTLComputePipelineState> newCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed,
																							MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for copying an index buffer for use in a tessellated draw. */
	id<MTLComputePipelineState> newCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type,
																						MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for copying query results to a buffer. */
	id<MTLComputePipelineState> newCmdCopyQueryPoolResultsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for accumulating occlusion query results to a buffer. */
	id<MTLComputePipelineState> newAccumulateOcclusionQueryResultsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for converting a Uint8 index buffer to Uint16. */
	id<MTLComputePipelineState> newConvertUint8IndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for expanding the strip/fan-ordered vertex records
	 * captured by an emulated geometry shader's feeder into list order for the mesh stage.
	 */
	id<MTLComputePipelineState> newCmdDrawGSGatherStripToListMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for sanitizing a restart-enabled index buffer ahead
	 * of an emulated geometry-shader draw's feeder (sentinels -> 0, plus a validity map).
	 */
	id<MTLComputePipelineState> newCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for the restart-aware gather's segmented prefix
	 * scan over an emulated geometry-shader draw's cut windows (writes the primitive source
	 * table plus the GPU-side mesh/gather dispatch arguments).
	 */
	id<MTLComputePipelineState> newCmdDrawGSRestartScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	id<MTLComputePipelineState> newCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(bool indexed, MVKVulkanAPIDeviceObject* owner);

	/**  : GPU-side divisor-0 firstInstance gather for indirect GS draws. */
	id<MTLComputePipelineState> newCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for copying a per-draw index range into a fresh
	 *  buffer for a vkCmdDrawIndexedIndirect + GS draw's feeder (GPU-side firstIndex offset). */
	id<MTLComputePipelineState> newCmdDrawGSCopyIndexBufferMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for copying + sanitizing a per-draw index range for a
	 *  restart-enabled vkCmdDrawIndexedIndirect + GS draw. */
	id<MTLComputePipelineState> newCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for the restart variant of the indexed-indirect
	 *  convert kernel. */
	id<MTLComputePipelineState> newCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for expanding restart-cut strip/fan vertex records
	 * into list order from the scan's primitive source table (indirectly dispatched).
	 */
	id<MTLComputePipelineState> newCmdDrawGSGatherRestartToListMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** : multi-TG 3-pass core & 5-pass modulo SIMD restart scan compute pipelines. */
	id<MTLComputePipelineState> newCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartFusedDualSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartModWinBlockMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartModWinSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartModCountBlockMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartModSumSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdGSRestartScatterMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for building an xfb-capturing vertex shader's
	 * capture-parameter block from the GPU-side running capture byte counters (Transform feedback).
	 */
	id<MTLComputePipelineState> newCmdXfbBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for storing the running capture byte counters back to
	 * the counter buffers of vkCmdEndTransformFeedbackEXT (Transform feedback).
	 */
	id<MTLComputePipelineState> newCmdXfbStoreCountersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns new MTLComputePipelineStates for the dynamic-emit geometry-shader transform-feedback
	 * post-draw chain (Transform feedback multi-stream): single-TG & multi-TG SIMD count prefix
	 * scans (+ counter advance, query statistics, actual-count compact dispatch args) and actual-count
	 * binary-search record compaction (cmdXfbGSDynCompactActual).
	 */
	id<MTLComputePipelineState> newCmdXfbGSDynScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdXfbGSDynBlockScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdXfbGSDynSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdXfbGSDynCompactMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for building the synthesized index buffer that expands
	 * a strip/fan transform-feedback draw into primitive-assembly order (Transform feedback).
	 */
	id<MTLComputePipelineState> newCmdXfbExpandIndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for turning a captured transform-feedback byte count
	 * into draw-primitives indirect arguments for vkCmdDrawIndirectByteCountEXT (Transform feedback).
	 */
	id<MTLComputePipelineState> newCmdDrawIndirectByteCountConvertMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	id<MTLComputePipelineState> newCmdXfbByteCountBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	id<MTLComputePipelineState> newCmdXfbIndirectBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**  : GPU-driven GS-XFB parameter/counter/query builder for indirect & restart GS draws. */
	id<MTLComputePipelineState> newCmdXfbGSIndirectBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	id<MTLComputePipelineState> newCmdXfbRestartEmitIndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for converting Vulkan acceleration structure instances to MTL instances. */
	id<MTLComputePipelineState> newCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for conditioning Vulkan AABB arrays for a Metal
	 * bounding box build: stride compaction plus the 1-ULP conservative inflation that works
	 * around Metal's boundary-exclusive AABB candidate test.
	 */
	id<MTLComputePipelineState> newCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns a new MTLComputePipelineState for the parallel vertex-range conditioning
	 * copy (misaligned vertexBufferOffset; tests).
	 */
	id<MTLComputePipelineState> newCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Inline acceleration-structure header: the kernel that
	 * copies [8, 16 + 4N) of the source range into the destination range after a clone/compact
	 * (N read from the source header on the GPU), and the kernel that floors a GPU-written
	 * compacted-size query result at 16 + 4N.
	 */
	id<MTLComputePipelineState> newCmdCopyAccelerationStructureHeaderMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for serializing an acceleration structure. */
	id<MTLComputePipelineState> newCmdSerializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for deserializing an acceleration structure. */
	id<MTLComputePipelineState> newCmdDeserializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState writing a serialization-size query result. */
	id<MTLComputePipelineState> newCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns a new MTLComputePipelineState for converting trace-rays-indirect thread counts to Metal threadgroup counts. */
	id<MTLComputePipelineState> newCmdTraceRaysConvertDispatchMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/**
	 * Returns the retained named function from the build-time internal-shader metallib
	 * embedded in the dylib, or nil if this build carries no embedded metallib (the
	 * caller must then compile the shader from its runtime MSL source).
	 */
	id<MTLFunction> newEmbeddedFunctionNamed(const char* funcName);

	/**
	 * Returns a retained trivial fragment function that writes nothing.
	 * MTLMeshRenderPipelineDescriptor asserts if its fragmentFunction is nil when
	 * rasterization is enabled, so a rasterized fragmentless mesh/GS pipeline needs
	 * this stand-in.
	 */
	id<MTLFunction> newNoOpFragmentFunction() MVK_EXCLUDES(_noOpFragmentLock);

	/**
	 * Returns a retained no-op fragment function applying effectiveSampleMask via [[sample_mask]].
	 * Delegates to newNoOpFragmentFunction() when effectiveSampleMask == 0xFFFFFFFFu.
	 * When owner == nullptr (e.g. draw-time lazy twin compile), uses a disposable
	 * MVKSamplerReductionCompileSink so neither a live pipeline nor MVKDevice is mutated on error.
	 */
	id<MTLFunction> newNoOpFragmentFunctionWithSampleMask(uint32_t effectiveSampleMask,
														  MVKVulkanAPIDeviceObject* owner) MVK_EXCLUDES(_noOpFragmentLock);

	/**
	 * Mesh shader slab dispatch: returns the retained one-thread object stub of the mesh-only
	 * slab-companion PSO (mvkMeshSlabObjectStub in the static command shader source). It slices
	 * an over-cap mesh grid into per-spawn slabs under Metal's maxTotalThreadgroupsPerMeshGrid.
	 * Cached per device under leaf _meshStubLock. Returns nil on devices whose runtime-compiled
	 * static library predates MSL 3.0 — such devices have no mesh shaders, so no caller exists there.
	 */
	id<MTLFunction> newMeshSlabObjectStubFunction() MVK_EXCLUDES(_meshStubLock);

	/**
	 * Returns the retained buffer-free one-thread object stub of the mesh-only ICB
	 * companion PSO (mvkMeshICBObjectStub in the static command shader source). Cached per device
	 * under leaf _meshStubLock. Each object threadgroup spawns a (1,1,1) mesh grid and forwards
	 * (tgPos, fullGrid) via payload so pooled ICBs (`inheritBuffers = YES`) avoid AGX's >= 2^20
	 * mesh-grid silent-drop cliff.
	 */
	id<MTLFunction> newMeshICBObjectStubFunction() MVK_EXCLUDES(_meshStubLock);


#pragma mark Construction

	MVKCommandResourceFactory(MVKDevice* device);

	~MVKCommandResourceFactory() override;

protected:
	void initMTLLibrary();
	void initImageDeviceMemory();
	id<MTLFunction> newBlitFragFunction(MVKRPSKeyBlitImg& blitKey);
	id<MTLFunction> newClearVertFunction(MVKRPSKeyClearAtt& attKey);
	id<MTLFunction> newClearFragFunction(MVKRPSKeyClearAtt& attKey);
	id<MTLFunction> newResolveDSVertFunction(const MVKRPSKeyResolveDSAtt& rpsKey);
	id<MTLFunction> newResolveDSFragFunction(const MVKRPSKeyResolveDSAtt& rpsKey);
	NSString* getMTLFormatTypeString(MTLPixelFormat mtlPixFmt);
    id<MTLFunction> newFunctionNamed(const char* funcName);
	id<MTLFunction> newMTLFunction(NSString* mslSrcCode, NSString* funcName);
	id<MTLFunction> compileNoOpFragmentFromSource(NSString* src, NSString* funcName, MVKBaseObject* errorReporter);
	template<typename... Objs>
	void releaseMetalObjects(Objs... objs) {
		@synchronized (getMTLDevice()) {
			(([objs release]), ...);
		}
	}
	id<MTLRenderPipelineState> newMTLRenderPipelineState(MTLRenderPipelineDescriptor* plDesc,
														 MVKVulkanAPIDeviceObject* owner);
	id<MTLRenderPipelineState> compileAndReleaseMTLRenderPipelineState(MTLRenderPipelineDescriptor* plDesc,
																		   id<MTLFunction> vtxFunc,
																		   id<MTLFunction> fragFunc,
																		   MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> newMTLComputePipelineState(const char* funcName,
														   MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> compileAndReleaseMTLComputePipelineState(id<MTLFunction> mtlFunc,
																			 MVKVulkanAPIDeviceObject* owner);

	id<MTLLibrary> _mtlLibrary;
	std::mutex _noOpFragmentLock;
	id<MTLFunction> _noOpFragmentMTLFunction MVK_GUARDED_BY(_noOpFragmentLock) = nil;
	std::unordered_map<uint32_t, id<MTLFunction>> _noOpFragmentSampleMaskCache MVK_GUARDED_BY(_noOpFragmentLock);
	std::mutex _meshStubLock;
	id<MTLFunction> _meshSlabObjectStubMTLFunction MVK_GUARDED_BY(_meshStubLock) = nil;
	id<MTLFunction> _meshICBObjectStubMTLFunction MVK_GUARDED_BY(_meshStubLock) = nil;
	MVKDeviceMemory* _transferImageMemory;
	bool _mtlLibraryIsEmbedded = false;
};

