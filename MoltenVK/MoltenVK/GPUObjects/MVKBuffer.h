/*
 * MVKBuffer.h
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

#include "MVKResource.h"
#include "MVKCommandBuffer.h"
#include <atomic>
#include <unordered_map>
#include <vector>

class MVKCommandEncoder;

class MVKDeviceMemory;

struct MVKSparseBufferTileHost {
	id<MTLBuffer> hostBuffer = nil;
	VkDeviceSize byteOffset = 0;
	MVKDeviceMemory* mvkMem = nullptr;
	VkDeviceSize memOffset = 0;
	uint64_t bindGen = 0;
	bool isBound = false;
};

struct MVKSparseHeaderBackingKey {
	MVKDeviceMemory* mvkMem = nullptr;
	VkDeviceSize memOffset = 0;
	uint64_t bindGen = 0;
	bool isBound = false;

	bool operator==(const MVKSparseHeaderBackingKey& rhs) const {
		return isBound == rhs.isBound &&
			   mvkMem == rhs.mvkMem &&
			   memOffset == rhs.memOffset &&
			   bindGen == rhs.bindGen;
	}
};

/**
 * The sparse block size reported for buffers created with sparse binding/residency flags.
 * For a sparse resource, VkMemoryRequirements::alignment IS the sparse block size — engines
 * size their virtual-memory page pools from it, so reporting an ordinary buffer alignment
 * (256 B) makes those pools thousands of times too small (id Tech 8 livelocked on exactly
 * this). 64 KiB is the near-universal desktop value engines are tuned for.
 * See internal architecture.
 */
static constexpr VkDeviceSize kMVKSparseBufferBlockSize = 64 * KIBI;


#pragma mark MVKBuffer

/** Represents a Vulkan buffer. */
class MVKBuffer : public MVKResource {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_BUFFER; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_EXT; }

#pragma mark Resource memory

	/** Returns the memory requirements of this resource by populating the specified structure. */
	VkResult getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements);

	/** Returns the memory requirements of this resource by populating the specified structure. */
	VkResult getMemoryRequirements(VkMemoryRequirements2* pMemoryRequirements);

	/** Binds this resource to the specified offset within the specified memory allocation. */
	VkResult bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) override;

	/** Binds this resource to the specified offset within the specified memory allocation. */
	VkResult bindDeviceMemory2(const VkBindBufferMemoryInfo* pBindInfo);

	/** Applies the specified global memory barrier. */
	void applyMemoryBarrier(MVKPipelineBarrier& barrier,
							MVKCommandEncoder* cmdEncoder,
							MVKCommandUse cmdUse) override;

	/** Applies the specified buffer memory barrier. */
	void applyBufferMemoryBarrier(MVKPipelineBarrier& barrier,
								  MVKCommandEncoder* cmdEncoder,
								  MVKCommandUse cmdUse);

    /** Returns the intended usage of this buffer. */
    VkBufferUsageFlags2 getUsage() const { return _usage; }

	/** Returns whether this buffer's usage requires a shader device address. */
	bool usesDeviceAddress() const {
		return mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
		                                   VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
		                                   VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT);
	}

	/** Returns whether this buffer was created with any of the sparse binding/residency flags. */
	bool isSparse() const { return _isSparse; }

	/** Returns whether this buffer is a live placement-sparse aliased resource. */
	bool isSparseAliased() const { return _registeredSparseAliased; }

	/** Returns whether any virtual tile of this buffer currently shares a 64 KiB physical tile with >= 1 other virtual tile. */
	bool isActivelySparseAliased() const {
		return (_activeSparseAliasOverlapTiles.load(std::memory_order_acquire) > 0u) ||
			   (_registeredSparseAliased && mvkSparseTestLatchAliasCount() && _device && _device->hasActiveSparsePhysicalAliases());
	}

	/** Returns whether this buffer was created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (or descriptor-buffer address usage). */
	bool hasShaderDeviceAddressUsage() const {
		return usesDeviceAddress();
	}

	/** Returns whether this buffer uses native Metal 4 placement-sparse backing. */
	bool usePlacementSparse() const { return _isSparse && getMetalFeatures().placementSparse; }

	/** Updates host-accessible backing buffer records for placement-sparse tile mappings (e.g., AS inline header writes). */
	void updateSparseTileHostMappings(uint64_t firstTile, uint64_t tileCount, MVKDeviceMemory* mvkMem, VkDeviceSize memOffset);

	/**
	 * Resolves a host-accessible pointer within a bound placement-sparse buffer tile.
	 * Returns false if the tile covering offset is unbound; otherwise sets *outPtr (nullable if device-only)
	 * and retained backing *outHostBuf (caller must release) + *outHostOffset, returning true.
	 */
	bool resolveSparseHostPointer(VkDeviceSize offset, void** outPtr, id<MTLBuffer>* outHostBuf, VkDeviceSize* outHostOffset);

	/** Returns the monotonic sparse binding generation counter for this buffer. */
	uint32_t getSparseBindGeneration() const { return _sparseBindGeneration.load(std::memory_order_acquire); }

	bool resolveSparseHeaderBacking(VkDeviceSize offset, VkDeviceSize size,
									MVKSparseHeaderBackingKey& outStart,
									MVKSparseHeaderBackingKey& outEnd);


#pragma mark Metal

	/** Returns true when this buffer must retain MTLHazardTrackingModeTracked. */
	bool requiresTrackedMetalResource() const;

	/** Returns the Metal buffer underlying this memory allocation. */
    id<MTLBuffer> getMTLBuffer();

	/** Returns the offset at which the contents of this instance starts within the underlying Metal buffer. */
	inline NSUInteger getMTLBufferOffset() { return !_deviceMemory || _deviceMemory->getMTLHeap() ? 0 : _deviceMemoryOffset; }

	/** Returns whether this buffer is suballocated from a Metal placement heap. */
	inline bool hasMTLHeap() { return _deviceMemory && _deviceMemory->getMTLHeap() != nil; }

	/** Returns whether this buffer's backing memory may alias an image (heap, shared buffer, sparse, or external). */
	inline bool mayAliasImageMemory() const { return _isSparse || _isSparseAliased || (_deviceMemory && _deviceMemory->mayAliasBufferAndImage()); }


	/** Returns the GPU address for this MTLBuffer, respecting its offset. */
	uint64_t getMTLBufferGPUAddress();

	/** Returns the cached GPU address without invoking getMTLBuffer() or touching _deviceMemory. */
	uint64_t peekCachedGPUAddress() const { return _gpuAddress.load(std::memory_order_acquire); }

	/** MetalFX: lock-free sentinel buffer tag for zero-extension vkCmdUpdateBuffer dispatch. */
	bool isMetalFXSentinel() const { return _isMetalFXSentinel.load(std::memory_order_acquire); }
	void markMetalFXSentinel(MVKDevice* device = nullptr);

#pragma mark Construction
	
	MVKBuffer(MVKDevice* device, const VkBufferCreateInfo* pCreateInfo);

	~MVKBuffer() override;

	void destroy() override;

protected:
	friend class MVKDeviceMemory;
	friend class MVKDevice;

	void propagateDebugName() override;
	bool needsHostReadSync(MVKPipelineBarrier& barrier);
    bool overlaps(VkDeviceSize offset, VkDeviceSize size, VkDeviceSize &overlapOffset, VkDeviceSize &overlapSize);
	void initExternalMemory(VkExternalMemoryHandleTypeFlags handleTypes);
	void initSparseBackingMemory();
	void detachMemory();

	VkBufferUsageFlags2 _usage;
	id<MTLBuffer> _mtlBuffer = nil;
	std::atomic<uint64_t> _gpuAddress{0};
	std::atomic<bool> _isAddressTracked{false};
	std::atomic<bool> _isMetalFXSentinel{false};
	MVKDeviceMemory* _ownedBackingMemory = nullptr;
	std::vector<MVKSparseBufferTileHost> _sparseTileHosts;
	std::atomic<uint32_t> _sparseBindGeneration { 0 };
	bool _isSparse = false;
	bool _isSparseAliased = false;
	bool _exportsMetalObject = false;
	bool _registeredSparseAliased = false;
	std::atomic<uint32_t> _activeSparseAliasOverlapTiles{0};
	std::unordered_map<uint64_t, MVKSparsePhysTileKey> _sparseBoundPhysTiles MVK_GUARDED_BY(_device->getSparseAliasLock());
    std::mutex _lock;
};


#pragma mark MVKBufferView

/**
 * Shared 1D texture-buffer factory used by MVKBufferView::getMTLTexture() and
 * VK_EXT_descriptor_buffer texel-buffer views. Inherits backing
 * buffer hazardTrackingMode , applies MTLSparsePageSize64 when isPlacementSparse
 * and registers residency + live-resource tracking on device.
 * Returns a retained (+1) id<MTLTexture>, or nil on failure.
 */
id<MTLTexture> mvkNewTexelBufferMTLTexture(MVKDevice* device,
                                           MVKPixelFormats* pixFmts,
                                           id<MTLBuffer> mtlBuf,
                                           VkDeviceSize mtlBufOffset,
                                           uint32_t width,
                                           NSUInteger bytesPerRow,
                                           MTLPixelFormat mtlFmt,
                                           bool isStorage,
                                           bool isPlacementSparse);

/** Represents a Vulkan buffer view. */
class MVKBufferView : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_BUFFER_VIEW; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_VIEW_EXT; }

	/** Returns the underlying buffer for this view. */
	MVKBuffer* getBuffer() const { return _buffer; }

#pragma mark Metal

    /** Returns a Metal texture that overlays this buffer view. */
    id<MTLTexture> getMTLTexture();

    /** Returns the cached Metal GPU resource ID of the buffer-view texture. */
    MTLResourceID getMTLResourceID();

    /** Returns the cached Metal GPU texel buffer address (including offset) of the buffer-view texture. */
    uint64_t getMTLTexelBufferGPUAddress();


#pragma mark Construction

    MVKBufferView(MVKDevice* device, const VkBufferViewCreateInfo* pCreateInfo);

    ~MVKBufferView() override;

	void destroy() override;

protected:
	void propagateDebugName() override;
	void detachMemory();

	MVKBuffer* _buffer;
	NSUInteger _offset;
	VkBufferUsageFlags2 _usage;
	id<MTLTexture> _mtlTexture;
	std::atomic<uint64_t> _mtlResourceID{0};
	std::atomic<uint64_t> _mtlBufferGPUAddress{0};
	MTLPixelFormat _mtlPixelFormat;
	NSUInteger _mtlBytesPerRow;
	VkExtent2D _textureSize;
	std::mutex _lock;
};

