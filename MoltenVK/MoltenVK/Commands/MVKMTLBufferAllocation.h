/*
 * MVKMTLBufferAllocation.h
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


#include "MVKFoundation.h"
#include "MVKObjectPool.h"
#include "MVKDevice.h"
#include "MVKSmallVector.h"

class MVKMTLBufferAllocationPool;

/**
 * The floor on the emergency region (DEVICE-owned since ). The region is sized
 * max(this, mtlBufferAlignment) so an alignment-sized request always fits.
 *
 * 64 KiB is not arbitrary: it is the largest vkCmdUpdateBuffer this driver can be asked for
 * (VUID-vkCmdUpdateBuffer-dataSize-00037 caps dataSize at 65536), so MVKCmdUpdateBuffer — the
 * one direct consumer outside getTempMTLBuffer() — is ALWAYS servable. Requests above it are
 * refused exactly as before and are registered residue; they cannot be bounded statically,
 * because MVKCmdDraw.mm's vertex-output request alone is vertexCount x 4 x 124 bytes.
 */
static const NSUInteger kMVKEmergencyRegionLength = 64 * KIBI;


#pragma mark -
#pragma mark Emergency regions

/**
 * create the VkDevice's emergency temp-buffer regions, one per
 * MVKEmergencyRegionRole, and report the region length. Called once, from MVKDevice's constructor
 * -- i.e. at vkCreateDevice, EARLIER AND SAFER than the pool-creation moment it replaces, because
 * The load-bearing property is that the region is obtained while memory is still available and
 * not under the pressure that is refusing pool buffers.
 *
 * Entries are left nil when Metal refuses, when MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION is armed, or
 * when MVK_EMERGENCY_REGION_TEST_PER_POOL is armed (in which case NOTHING is created here and each
 * allocator allocates its own, restoring the shape on the same binary). `*pLength` is 0 in
 * the last case. It lives here rather than in MVKDevice.mm so that the getenv-once knob statics,
 * the two accounting atomics and the one newBufferWithLength site stay in one file.
 */
void mvkCreateDeviceEmergencyRegions(MVKDevice* device, id<MTLBuffer>* pBuffers, NSUInteger* pLength);

/** the ~MVKDevice half of the above. Nil entries are skipped; every entry is nulled. */
void mvkDestroyDeviceEmergencyRegions(MVKDevice* device, id<MTLBuffer>* pBuffers, NSUInteger length);

/**
 * MVK_EMERGENCY_REGION_TEST_PER_POOL, getenv-once. Restores per-pool ownership
 * of the emergency regions on the same binary for diagnostic comparison.
 * diagnostic toggle -- a previous build is no control for behavior that shipped with the fix.
 */
bool mvkEmergencyRegionTestPerPool();


#pragma mark -
#pragma mark MVKMTLBufferAllocation

/** Defines a contiguous region of bytes within a MTLBuffer. */
class MVKMTLBufferAllocation : public MVKBaseObject, public MVKLinkableMixin<MVKMTLBufferAllocation> {

public:
    id<MTLBuffer> _mtlBuffer;
    NSUInteger _offset;
    NSUInteger _length;

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

    /**
     * Returns a pointer to the begining of this allocation memory, taking into
     * consideration this allocation's offset into the underlying MTLBuffer.
     */
    void* getContents() const { return (void*)((uintptr_t)_mtlBuffer.contents + _offset); }

    /** Returns the pool whence this object was created. */
    MVKMTLBufferAllocationPool* getPool() const { return _pool; }

    /**
     * Returns whether this is an allocator's shared EMERGENCY region rather than a
     * pooled allocation. An emergency allocation is owned by the MVKMTLBufferAllocator, is
     * never returned to a pool, and is handed out only after a real allocation was refused —
     * so its contents are shared with whatever else was refused in the same submission, and
     * that submission is reported VK_ERROR_OUT_OF_DEVICE_MEMORY.
     */
    bool isEmergency() const { return _isEmergency; }

	/** Returns this object back to the pool that created it. */
    void returnToPool();

	/** Constructs this instance with the specified pool as its origin. */
    MVKMTLBufferAllocation(MVKMTLBufferAllocationPool* pool,
                           id<MTLBuffer> mtlBuffer,
                           NSUInteger offset,
                           NSUInteger length,
                           uint64_t poolIndex,
                           bool isEmergency = false) : _mtlBuffer(mtlBuffer), _offset(offset), _length(length), _pool(pool), _poolIndex(poolIndex), _isEmergency(isEmergency) {}

protected:
    friend class MVKMTLBufferAllocationPool;

    MVKMTLBufferAllocationPool* _pool;
    uint64_t _poolIndex;
    bool _isEmergency;
};


#pragma mark -
#pragma mark MVKMTLBufferAllocationPool

/** 
 * A pool of MVKMTLBufferAllocation instances of a single size. All MVKMTLBufferAllocation 
 * instances will have the same size, as defined when this pool is created.
 *
 * To return a MVKMTLBufferAllocation retrieved from this pool, back to this pool, 
 * call the returnToPool() function on the MVKMTLBufferAllocation instance.
 */
class MVKMTLBufferAllocationPool : public MVKObjectPool<MVKMTLBufferAllocation>, public MVKDeviceTrackingMixin {

public:
    /** Returns a new allocation. */
    MVKMTLBufferAllocation* acquireAllocation();

    /** Returns a new allocation (without mutual exclusion). */
    MVKMTLBufferAllocation* acquireAllocationUnlocked();

	/** Releases all backing MTLBuffers whose allocations are entirely idle (allocationCount == 0). */
	void trimUnused();

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device->getVulkanAPIObject(); };

    /** Configures this instance to dispense MVKMTLBufferAllocation instances of the specified size. */
    MVKMTLBufferAllocationPool(MVKDevice* device, NSUInteger allocationLength, bool makeThreadSafe,
							   bool isDedicated, MTLStorageMode mtlStorageMode);

    ~MVKMTLBufferAllocationPool() override;

protected:
	friend class MVKMTLBufferAllocation;
	
	MVKMTLBufferAllocation* newObject() override;
    void returnAllocationUnlocked(MVKMTLBufferAllocation* ba);
    void returnAllocation(MVKMTLBufferAllocation* ba);
	void trimUnusedUnlocked(MVKSmallVector<id<MTLBuffer>, 8>& outBuffers);
	uint32_t calcMTLBufferAllocationCount();
    bool addMTLBuffer();	// false = Metal refused the allocation; the pool is left untouched

    NSUInteger _nextOffset;
    NSUInteger _allocationLength;
    NSUInteger _mtlBufferLength;
    MTLStorageMode _mtlStorageMode;
    struct MTLBufferTracker { id<MTLBuffer> mtlBuffer; uint64_t allocationCount; };
    MVKSmallVector<MTLBufferTracker, 64> _mtlBuffers;
    bool _isThreadSafe;
};


#pragma mark -
#pragma mark MVKMTLBufferAllocator

/**
 * A pool of MVKMTLBufferAllocation instances of any size. When requesting a MVKMTLBufferAllocation
 * from this pool, the caller can request a specific size. The MVKMTLBufferAllocation instance
 * returned from such a call will have a size that is the next power-of-two value that is
 * at least as big as the requested size.
 *
 * To return a MVKMTLBufferAllocation retrieved from this pool, back to this pool,
 * call the returnToPool() function on the MVKMTLBufferAllocation instance.
 */
class MVKMTLBufferAllocator : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device->getVulkanAPIObject(); };

    /** 
     * Returns a MVKMTLBufferAllocation instance with a size that is the next 
     * power-of-two value that is at least as big as the requested size.
     *
     * To return the MVKMTLBufferAllocation back to the pool, call 
     * the returnToPool() function on the returned instance.
     */
    MVKMTLBufferAllocation* acquireMTLBufferRegion(NSUInteger length);

	/** Releases idle bucket MTLBuffers across all region pools while retaining emergency allocations. */
	void trimUnused();

    /**
     * Configures this instance to dispense MVKMTLBufferAllocation up to the specified
     * maximum size. Because MVKMTLBufferRegions are created with a power-of-two size,
     * the largest size of a MVKMTLBufferAllocation dispensed by this instance will be the
     * next power-of-two value that is at least as big as the specified maximum size.
	 * If makeThreadSafe is true, a lock will be applied when an allocation is acquired.
     */
    MVKMTLBufferAllocator(MVKDevice* device, NSUInteger maxRegionLength, bool makeThreadSafe = false,
						  bool isDedicated = false, MTLStorageMode mtlStorageMode = MTLStorageModeShared);

    ~MVKMTLBufferAllocator() override;

protected:
	MVKSmallVector<MVKMTLBufferAllocationPool*, 32> _regionPools;
    NSUInteger _maxAllocationLength;
	bool _isThreadSafe;

	// the emergency region, obtained by a DIRECT MTLDevice buffer allocation — while memory
	// is still available — and NOT through MVKMTLBufferAllocationPool::addMTLBuffer(),
	// which is the one function MVK_ALLOC_TEST_FAIL_POOL_MTLBUFFER intercepts. Both properties are
	// load-bearing: the region survives the pressure that is refusing pool buffers, and that one
	// knob therefore produces the pre-fix crash and the post-fix survive in the SAME gate arm.
	//
	// the MTLBuffer is now owned by the MVKDevice and BORROWED here, so N command pools cost
	// one region set instead of N. `_ownedEmergencyMTLBuffer` is non-nil ONLY in the two cases
	// where this allocator had to allocate its own — MVK_EMERGENCY_REGION_TEST_PER_POOL (the
	// diagnostic) and a storage mode the device's role table does not carry — and it is the
	// only one this destructor may release. `_emergencyAlloc` stays per-allocator either way: its
	// `_pool` must be one of THIS allocator's region pools, because
	// MVKMTLBufferAllocation::getVulkanAPIObject() dereferences it.
	id<MTLBuffer> _ownedEmergencyMTLBuffer = nil;
	uint32_t _emergencyOwnRole = 0;			// the MVKEmergencyRegionRole this allocator borrows or owns; accounting only
	MVKMTLBufferAllocation* _emergencyAlloc = nullptr;
	NSUInteger _emergencyRegionLength = 0;

};

