/*
 * MVKDeviceMemory.h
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
#include <atomic>
#include <mutex>

#import <Metal/Metal.h>

class MVKImageMemoryBinding;

#pragma mark MVKDeviceMemory

typedef struct MVKMappedMemoryRange {
	VkDeviceSize offset = 0;
	VkDeviceSize size = 0;
} MVKMappedMemoryRange;

struct HeapAllocation {
    id<MTLHeap> heap = nil; // Reference to the heap containing this allocation
    size_t offset = 0; // Offset into the heap
    size_t size = 0; // Total size of this allocation
    size_t align = 0; // Allocation alignment requirement

    bool isValid() const {
        return (heap != nil) && (size != 0);
    }
};

/** Represents a Vulkan device-space memory allocation. */
class MVKDeviceMemory : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DEVICE_MEMORY; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_MEMORY_EXT; }

	/** Returns whether the memory is accessible from the host. */
    inline bool isMemoryHostAccessible() {
        if (_mtlStorageMode == MTLStorageModeMemoryless)
            return false;
        return (_mtlStorageMode != MTLStorageModePrivate);
    }

	/** Returns whether the memory is automatically coherent between device and host. */
    inline bool isMemoryHostCoherent() { return (_mtlStorageMode.load(std::memory_order_acquire) == MTLStorageModeShared); }

    /** Returns whether this is a dedicated allocation. */
    inline bool isDedicatedAllocation() { return _isDedicated; }

    /** Returns the memory already committed by this instance. */
    inline VkDeviceSize getDeviceMemoryCommitment() { return _allocationSize; }

	/**
	 * Returns the host memory address of this memory, or NULL if the memory has not been
	 * mapped yet, or is marked as device-only and cannot be mapped to a host address.
	 */
	inline void* getHostMemoryAddress() { return _pMemory; }

	/**
	 * Maps the memory address at the specified offset from the start of this memory allocation,
	 * and returns the address in the specified data reference.
	 */
	VkResult map(const VkMemoryMapInfo* mapInfo, void** ppData);
	
	/** Unmaps a previously mapped memory range. */
	VkResult unmap(const VkMemoryUnmapInfo* unmapInfo);

	/**
	 * If this device memory is currently mapped to host memory, returns the range within
	 * this device memory that is currently mapped to host memory, or returns {0,0} if
	 * this device memory is not currently mapped to host memory.
	 */
	inline const MVKMappedMemoryRange& getMappedRange() { return _mappedRange; }

	/** Returns whether this device memory is currently mapped to host memory. */
	bool isMapped() { return _mappedRange.size > 0; }

	/** If this memory is host-visible, the specified memory range is flushed to the device. */
	VkResult flushToDevice(VkDeviceSize offset, VkDeviceSize size);

	/**
	 * If this memory is host-visible, pulls the specified memory range from the device.
	 *
	 * If pBlitEnc is not null, it points to a holder for a MTLBlitCommandEncoder and its
	 * associated MTLCommandBuffer. If this instance has a MTLBuffer using managed memory,
	 * this function may call synchronizeResource: on the MTLBlitCommandEncoder to
	 * synchronize the GPU contents to the CPU. If the contents of the pBlitEnc do not
	 * include a MTLBlitCommandEncoder and MTLCommandBuffer, this function will create
	 * them and populate the contents into the MVKMTLBlitEncoder struct.
	 */
	VkResult pullFromDevice(VkDeviceSize offset,
							VkDeviceSize size,
							MVKMTLBlitEncoder* pBlitEnc = nullptr);


#pragma mark Metal

	/** Returns the monotonic device-scoped ID of this memory allocation (ABA-immune for sparse aliasing). */
	uint64_t getSparseMemoryID() const { return _sparseMemoryID; }

	/** Returns the Metal buffer underlying this memory allocation. */
	id<MTLBuffer> getMTLBuffer() { return _mtlBuffer.load(std::memory_order_acquire); }

	/**
	 * Returns the Metal buffer underlying this memory allocation for explicit Metal export,
	 * materializing it lazily on demand if eager whole-slab creation was skipped on a Private MTLHeap.
	 */
	id<MTLBuffer> exportMTLBuffer() MVK_EXCLUDES(_rezLock);

	/** Returns the Metal heap underlying this memory allocation. */
	id<MTLHeap> getMTLHeap() { return _mtlHeap.load(std::memory_order_acquire); }

	/** Returns the imported external memory handle types enabled on this allocation. */
	inline VkExternalMemoryHandleTypeFlags getImportMemoryHandleTypes() const { return _importMemoryHandleTypes; }

	/** Returns the exported external memory handle types enabled on this allocation. */
	inline VkExternalMemoryHandleTypeFlags getExportMemoryHandleTypes() const { return _exportMemoryHandleTypes; }

	/** Returns all external memory handle types (import or export) enabled on this allocation. */
	inline VkExternalMemoryHandleTypeFlags getExternalMemoryHandleTypes() const { return _importMemoryHandleTypes | _exportMemoryHandleTypes; }

	/** Returns whether this dedicated allocation is owned by the specified image. */
	inline bool isDedicatedOwnerImage(const MVKImage* img) const {
		return !_dedicatedDonorDetached.load(std::memory_order_acquire) &&
		       _dedicatedImageTag != nullptr &&
		       _dedicatedImageTag == static_cast<const void*>(img);
	}

	/** Returns whether this dedicated allocation is owned by the specified buffer. */
	inline bool isDedicatedOwnerBuffer(const MVKBuffer* buf) const {
		return !_dedicatedBufferDetached.load(std::memory_order_acquire) &&
		       _dedicatedBufferTag != nullptr &&
		       _dedicatedBufferTag == static_cast<const void*>(buf);
	}

	/**
	 * Returns true when this allocation may alias both buffer and image bindings
	 * (on a placement heap or shared Metal buffer), or wraps an imported/exported Metal object.
	 */
	inline bool mayAliasBufferAndImage() const {
		return (_hasBufferBindings.load(std::memory_order_acquire) &&
				_hasImageBindings.load(std::memory_order_acquire)) ||
			   _isHostMemImported || _importsMetalHeap || _importsMetalBuffer || _importsMetalTexture ||
			   _exportsMetalObject || getExternalMemoryHandleTypes() != 0u;
	}

	/** Records that a sparse buffer or image has bound tiles against this memory allocation. */
	inline void noteSparseBufferBinding() { _hasBufferBindings.store(true, std::memory_order_release); }
	inline void noteSparseImageBinding() { _hasImageBindings.store(true, std::memory_order_release); }

	/** Returns whether this memory wraps an app-provided host pointer (no MTLHeap backing). */
	bool isHostMemImported() const { return _isHostMemImported; }

	/** Returns the Metal storage mode used by this memory allocation. */
	MTLStorageMode getMTLStorageMode() { return _mtlStorageMode.load(std::memory_order_acquire); }

	/** Returns the Metal CPU cache mode used by this memory allocation. */
	MTLCPUCacheMode getMTLCPUCacheMode() { return _mtlCPUCacheMode; }

	/** Returns true when this allocation must retain MTLHazardTrackingModeTracked. */
	bool isTrackedMetalResourceRequired(MTLStorageMode effectiveStorageMode) const;
	bool isTrackedMetalResourceRequired() const { return isTrackedMetalResourceRequired(_mtlStorageMode.load(std::memory_order_acquire)); }

	/** Returns the Metal hazard tracking mode for this memory and its MTLHeap/MTLBuffer. */
	MTLHazardTrackingMode getMTLHazardTrackingMode(MTLStorageMode effectiveStorageMode) const;
	MTLHazardTrackingMode getMTLHazardTrackingMode() const { return getMTLHazardTrackingMode(_mtlStorageMode.load(std::memory_order_acquire)); }

	/** Returns true when MVK_OCCUPANCY_TEST_BYPASS_TRACKED_GUARDS=1 is armed (regression fault-injection check). */
	static bool occupancyTestBypassTrackedGuards();

	/** Returns true when MVK_EXTMEM_TEST_NO_IMPORT_EXPORT_SPLIT=1 is armed (regression fault-injection check). */
	static bool extMemTestNoImportExportSplit();

	/** Returns the Metal resource options used by this memory allocation. */
	MTLResourceOptions getMTLResourceOptions() const {
		MTLStorageMode storageMode = _mtlStorageMode.load(std::memory_order_acquire);
		return mvkMTLResourceOptionsWithHazardTracking(mvkMTLResourceOptions(storageMode, _mtlCPUCacheMode), getMTLHazardTrackingMode(storageMode));
	}

	/** Returns the Metal texture underlying this memory allocation. */
	id<MTLTexture> getMTLTexture() { return _mtlTexture; }

#pragma mark Construction

	/** Constructs an instance for the specified device. */
	MVKDeviceMemory(MVKDevice* device,
					const VkMemoryAllocateInfo* pAllocateInfo,
					const VkAllocationCallbacks* pAllocator,
					bool forceTracked = false);

    ~MVKDeviceMemory() override;

protected:
	friend class MVKBuffer;
	friend class MVKImage;
    friend class MVKImageMemoryBinding;
    friend class MVKImagePlane;
    friend class MVKQueueBindSparseSubmission;

	void propagateDebugName() override;
	VkDeviceSize adjustMemorySize(VkDeviceSize size, VkDeviceSize offset);
	VkResult addBuffer(MVKBuffer* mvkBuff);
	static void removeBuffer(MVKDeviceMemory** pMem, MVKBuffer* mvkBuf);
	VkResult addImageMemoryBinding(MVKImageMemoryBinding* mvkImg);
	static void removeImageMemoryBinding(MVKDeviceMemory** pMem, MVKImageMemoryBinding* mvkImg);
	static void detachDedicatedDonor(MVKDeviceMemory* const* pMem, const MVKImage* img);
	/*  — `promoteMemoryless` is the caller saying "I need a REAL placement heap, not the
	 * silent success". ensureMTLHeap() answers true WITHOUT creating a heap for any storage mode
	 * that is not Private or Shared on Apple silicon, and memoryless is exactly that; the only
	 * caller that cannot live with that answer is MVKImagePlane::getMTLTexture()'s force-placement
	 * arm for 2D-view-on-3D and block-texel images, whose views ARE heap aliases. With the flag,
	 * a memoryless allocation is promoted to Private and a heap is built. LAZILY_ALLOCATED is a
	 * permission to defer the backing store, never an obligation to have none, so the promotion is
	 * spec-legal; it is confined to the images that cannot exist without a heap. */
	bool ensureMTLHeap(bool promoteMemoryless = false) MVK_EXCLUDES(_heapLock);
	void promoteMemorylessStorageMode() MVK_EXCLUDES(_heapLock);
	bool ensureMTLBuffer() MVK_EXCLUDES(_rezLock);
	bool ensureMTLBufferLocked() MVK_REQUIRES(_rezLock);
	bool ensureHostMemory();
	void freeHostMemory();
	const void* getDedicatedResource() const { return _dedicatedBufferTag ? _dedicatedBufferTag : _dedicatedImageTag; }
	id<MTLTexture> newDedicatedOwnerMTLTexture(uint8_t planeIndex, MTLPixelFormat mtlPixFmt, bool requirePrivateBacking, bool bypassEmptyBindingGuard, bool* pMayHaveIOSurface, bool* pDonorUnavailable) MVK_EXCLUDES(_rezLock);
	void initExternalMemory(MVKImage* dedicatedImage, bool wantsHeap);

	MVKSmallVector<MVKBuffer*, 4> _buffers;
	MVKSmallVector<MVKImageMemoryBinding*, 4> _imageMemoryBindings;
	MVKSmallVector<MVKImageMemoryBinding*, 2> _dedicatedAliasBindings;
	const void* _dedicatedImageTag = nullptr;
	const void* _dedicatedBufferTag = nullptr;
	bool _isDedicatedImageAliasable = false;
	std::atomic<bool> _dedicatedDonorDetached{false};
	std::atomic<bool> _dedicatedBufferDetached{false};
	std::mutex _rezLock;
	std::mutex _heapLock MVK_ACQUIRED_AFTER(_rezLock);
    VkDeviceSize _allocationSize = 0;
	MVKMappedMemoryRange _mappedRange;
	// Resource object that spans the whole VkDeviceMemory or supposedly does for the user.
	// Due to MVKImages allocating the memory they'll use differently based on some criteria,
	// we have no access to that memory unless we store a reference to that MTLTexture.
	// This allows us to be able to export said texture when the user requests so from a
	// VkDeviceMemory object.
	std::atomic<id<MTLBuffer>> _mtlBuffer{nil};
	id<MTLTexture> _mtlTexture = nil;
	std::atomic<id<MTLHeap>> _mtlHeap{nil};
	void* _pMemory = nullptr;
	void* _pHostMemory = nullptr;
	VkMemoryPropertyFlags _vkMemPropFlags;
	VkMemoryAllocateFlags _vkMemAllocFlags;
	std::atomic<MTLStorageMode> _mtlStorageMode;
	MTLCPUCacheMode _mtlCPUCacheMode;
	bool _isDedicated = false;
	bool _forceTracked = false;
	bool _importsMetalHeap = false;
	bool _importsMetalBuffer = false;
	bool _importsMetalTexture = false;
	bool _exportsMetalObject = false;
	bool _isHostMemImported = false;
	std::atomic<bool> _hasBufferBindings{false};
	std::atomic<bool> _hasImageBindings{false};
	std::atomic<bool> _hasDeviceAddressBindings{false};
	VkExternalMemoryHandleTypeFlags _importMemoryHandleTypes = 0u;
	VkExternalMemoryHandleTypeFlags _exportMemoryHandleTypes = 0u;
	const uint64_t _sparseMemoryID = 0;
};

