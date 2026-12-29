/*
 * MVKBuffer.mm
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
#include "MVKBuffer.h"
#include "MVKDeviceMemory.h"
#include "MVKCommandBuffer.h"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"

using namespace std;

/**
 * MVK_BUFFER_TEST_NO_UNTRACK=1 skips `trackBufferAddress(this, false)` in detachMemory() — the
 * diagnostic for testing ray-tracing validation. Every device-address buffer is entered into MVKDevice's
 * MVKAddressMap on bind; a bind that is never matched by an untrack leaves the registry holding a
 * range that points at a destroyed MVKBuffer, which resolveBufferDeviceAddress will hand back the
 * moment Metal hands the same address to something else.
 *
 * The observable is the registry size rather than address reuse: whether a leaked range is
 * hit again depends on Metal's allocator, whereas the entry-count invariant is exact.
 * `MVK_ADDRMAP_TEST_OBS_SIZE` (MVKDevice.mm) exposes the live entry count.
 */
static bool mvkBufferTestNoUntrack() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_BUFFER_TEST_NO_UNTRACK");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_AS_TEST_NO_HOSTVISIBLE_RESTRICT=1 restores the legacy memoryTypeBits — every memory
 * type, the private one included — for a buffer created with
 * VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, the diagnostic toggle for the host-visible requirement
 * and the fault-injection check for acceleration-structure header validation, which reads the bits back
 * through vkGetPhysicalDeviceMemoryProperties. The restriction is what guarantees the inline
 * header's host write has a mapping; VU 01035 turns the reported bits into the app's obligation.
 */
static bool mvkASTestNoHostVisibleRestrict() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_NO_HOSTVISIBLE_RESTRICT");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/*
 * Note: in detachMemory() below, untrack intentionally runs before clearing `_gpuAddress`.
 * Even though getMTLBufferGPUAddress() can fall back to `[getMTLBuffer() gpuAddress] +
 * getMTLBufferOffset()` while `_deviceMemory` is still bound, keeping untrack first avoids
 * relying on that fallback. Use MVK_BUFFER_TEST_NO_UNTRACK to simulate a missing untrack.
 */


#pragma mark -
#pragma mark MVKBuffer

void MVKBuffer::propagateDebugName() {
	NSString* dbName = copyDebugName();
	if (!dbName) { return; }
	if (_deviceMemory &&
		_deviceMemory->isDedicatedAllocation() &&
		!_deviceMemory->hasDebugName()) {

		_deviceMemory->setDebugName(dbName.UTF8String);
	}
	setMetalObjectLabel(_mtlBuffer, dbName);
	[dbName release];
}


#pragma mark Resource memory

VkResult MVKBuffer::getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements) {
	if (getMetalFeatures().placementHeaps) {
		MTLSizeAndAlign sizeAndAlign = [getMTLDevice() heapBufferSizeAndAlignWithLength: getByteCount() 
																				options: MTLResourceStorageModePrivate];
		pMemoryRequirements->size = sizeAndAlign.size;
		pMemoryRequirements->alignment = sizeAndAlign.align;
	} else {
		pMemoryRequirements->size = getByteCount();
		pMemoryRequirements->alignment = _byteAlignment;
	}
	// Keep SHADER_BINDING_TABLE buffers at >= 64B alignment (shaderGroupBaseAlignment)
	// even when placement heaps are disabled or suballocating small 32B records, so
	// SBT base addresses satisfy Apple10+ hardware intersection function table 64B base masking (& ~63).
	if (mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR)) {
		pMemoryRequirements->alignment = std::max<VkDeviceSize>(pMemoryRequirements->alignment, _byteAlignment);
	}
	// For a sparse resource, alignment is the sparse block size, and engines size their
	// page pools from it (kMVKSparseBufferBlockSize). Alignment may only grow here.
	if (_isSparse) {
		pMemoryRequirements->alignment = std::max<VkDeviceSize>(pMemoryRequirements->alignment, kMVKSparseBufferBlockSize);
		pMemoryRequirements->size = mvkAlignByteCount(pMemoryRequirements->size, pMemoryRequirements->alignment);
	}
	pMemoryRequirements->memoryTypeBits = getPhysicalDevice()->getAllMemoryTypes();
	// Memoryless storage is not allowed for buffers
	mvkDisableFlags(pMemoryRequirements->memoryTypeBits, getPhysicalDevice()->getLazilyAllocatedMemoryTypes());
	// Host-visible requirement: a buffer that can carry an acceleration
	// structure (VU 03614 makes ACCELERATION_STRUCTURE_STORAGE the only such usage) reports only
	// HOST-VISIBLE memory types, so the structure's inline header — the Metal resource ID and
	// the version word — is written by the host at creation, with no blit path and, on Apple
	// silicon (where the host-visible set is exactly the Shared type), no flush. VU 01035 binds
	// the app to these bits, so a private-only binding is impossible for a conforming app.
	// `_usage` is the merged usage (VkBufferUsageFlags2CreateInfo folded); nothing else about
	// the buffer changes. Fault-injection: MVK_AS_TEST_NO_HOSTVISIBLE_RESTRICT restores the old bits.
	if (mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) &&
		!mvkASTestNoHostVisibleRestrict()) {
		pMemoryRequirements->memoryTypeBits &= getPhysicalDevice()->getHostVisibleMemoryTypes();
	}
	return VK_SUCCESS;
}

VkResult MVKBuffer::getMemoryRequirements(VkMemoryRequirements2* pMemoryRequirements) {
	pMemoryRequirements->sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
	getMemoryRequirements(&pMemoryRequirements->memoryRequirements);
	for (auto* next = (VkBaseOutStructure*)pMemoryRequirements->pNext; next; next = next->pNext) {
		switch (next->sType) {
		case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
			auto* dedicatedReqs = (VkMemoryDedicatedRequirements*)next;
			dedicatedReqs->requiresDedicatedAllocation = _isSparse ? VK_FALSE : _requiresDedicatedMemoryAllocation;
			dedicatedReqs->prefersDedicatedAllocation = dedicatedReqs->requiresDedicatedAllocation;
			break;
		}
		default:
			break;
		}
	}
	return VK_SUCCESS;
}

VkResult MVKBuffer::bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
	if (mvkMem && mvkMem->isDedicatedAllocation() && memOffset != 0) {
		return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkBindBufferMemory(): Dedicated memory allocations require memoryOffset == 0 (got %llu).", (unsigned long long)memOffset);
	}
	if (_isAddressTracked.exchange(false, std::memory_order_acq_rel)) {
		if ( !mvkBufferTestNoUntrack() ) { getDevice()->trackBufferAddress(this, false); }
	}
	_gpuAddress.store(0, std::memory_order_release);
	// Unconditionally synchronize on s_device_memory_destruction_lock.
	MVKDeviceMemory::removeBuffer(&_deviceMemory, this);
	MVKResource::bindDeviceMemory(mvkMem, memOffset);

	VkResult result = _deviceMemory ? _deviceMemory->addBuffer(this) : VK_SUCCESS;
	if (result != VK_SUCCESS) {
		_deviceMemory = nullptr;
		_deviceMemoryOffset = 0;
		return result;
	}

	propagateDebugName();

	// Cache the GPU address and track it once the memory is bound. The cached address
	// keeps every later resolution to a pair of loads, and remains available for
	// untracking even after the device memory has been detached or freed.
	if (_deviceMemory) {
		if (usesDeviceAddress()) {
			if (id<MTLBuffer> mtlBuf = getMTLBuffer()) {
				_gpuAddress.store([mtlBuf gpuAddress] + getMTLBufferOffset(), std::memory_order_release);
			}
			getDevice()->trackBufferAddress(this, true);
			_isAddressTracked.store(true, std::memory_order_release);
		}
	}

	return VK_SUCCESS;
}

VkResult MVKBuffer::bindDeviceMemory2(const VkBindBufferMemoryInfo* pBindInfo) {
	VkResult res = bindDeviceMemory((MVKDeviceMemory*)pBindInfo->memory, pBindInfo->memoryOffset);
	for (const auto* next = (const VkBaseInStructure*)pBindInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS: {
				auto* pBindMemoryStatus = (const VkBindMemoryStatus*)next;
				*(pBindMemoryStatus->pResult) = res;
				break;
			}
			default:
				break;
		}
	}
	return res;
}

void MVKBuffer::applyMemoryBarrier(MVKPipelineBarrier& barrier,
                                   MVKCommandEncoder* cmdEncoder,
                                   MVKCommandUse cmdUse) {
#if MVK_MACOS
	if ( needsHostReadSync(barrier) ) {
		[cmdEncoder->getMTLBlitEncoder(cmdUse) synchronizeResource: getMTLBuffer()];
	}
#endif
}

void MVKBuffer::applyBufferMemoryBarrier(MVKPipelineBarrier& barrier,
                                         MVKCommandEncoder* cmdEncoder,
                                         MVKCommandUse cmdUse) {
#if MVK_MACOS
	if ( needsHostReadSync(barrier) ) {
		[cmdEncoder->getMTLBlitEncoder(cmdUse) synchronizeResource: getMTLBuffer()];
	}
#endif
}

// Returns whether the specified buffer memory barrier requires a sync between this
// buffer and host memory for the purpose of the host reading texture memory.
bool MVKBuffer::needsHostReadSync(MVKPipelineBarrier& barrier) {
#if MVK_MACOS
	return (!isUnifiedMemoryGPU() &&
			mvkIsAnyFlagEnabled(barrier.dstStageMask, (VK_PIPELINE_STAGE_HOST_BIT)) &&
			mvkIsAnyFlagEnabled(barrier.dstAccessMask, (VK_ACCESS_HOST_READ_BIT)) &&
			isMemoryHostAccessible() && !isMemoryHostCoherent());
#else
	return false;
#endif
}

bool MVKBuffer::overlaps(VkDeviceSize offset, VkDeviceSize size, VkDeviceSize &overlapOffset, VkDeviceSize &overlapSize) {
    VkDeviceSize end = offset + size;
    VkDeviceSize bufferEnd = _deviceMemoryOffset + _byteCount;
    if (offset < bufferEnd && end > _deviceMemoryOffset) {
        overlapOffset = max(_deviceMemoryOffset, offset);
        overlapSize = min(bufferEnd, end) - overlapOffset;
        return true;
    }

    return false;
}


#pragma mark Metal

bool MVKBuffer::requiresTrackedMetalResource() const {
	if (MVKDeviceMemory::occupancyTestBypassTrackedGuards()) { return false; }
	if (!_exportsMetalObject && _deviceMemory) {
		if (_deviceMemory->_importsMetalHeap && _deviceMemory->getMTLHeap()) {
			return _deviceMemory->getMTLHeap().hazardTrackingMode != MTLHazardTrackingModeUntracked;
		}
		if (_deviceMemory->_importsMetalBuffer && _deviceMemory->getMTLBuffer()) {
			return _deviceMemory->getMTLBuffer().hazardTrackingMode != MTLHazardTrackingModeUntracked;
		}
	}
	if (_externalMemoryHandleTypes != 0u || _exportsMetalObject) { return true; }
	if (_device && _device->usesSingleQueueSemaphores() && !_device->shouldUseUntrackedMetalResources()) { return true; }
	return false;
}

id<MTLBuffer> MVKBuffer::getMTLBuffer() {
	if (_mtlBuffer) { return _mtlBuffer; }
	if (_deviceMemory) {
		if (_deviceMemory->getMTLHeap()) {
			bool refused = false;
			bool warnFallback = false;
			id<MTLBuffer> retBuf = nil;
			{
				lock_guard<mutex> lock(_lock);
				if (_mtlBuffer) { return _mtlBuffer; }
				const bool forceTrackedBuf = requiresTrackedMetalResource() &&
				                             (_deviceMemory->getMTLHazardTrackingMode() == MTLHazardTrackingModeUntracked);
				id<MTLBuffer> buf = nil;
				if (forceTrackedBuf) {
					buf = [getMTLDevice() newBufferWithLength: getByteCount()
					                                  options: mvkMTLResourceOptionsWithHazardTracking(_deviceMemory->getMTLResourceOptions(), MTLHazardTrackingModeTracked)];
				} else {
					buf = [_deviceMemory->getMTLHeap() newBufferWithLength: getByteCount()
					                                               options: _deviceMemory->getMTLResourceOptions()
					                                                offset: _deviceMemoryOffset];	// retained
				}
				if (buf) {
					_device->makeResident(buf);
					_device->getLiveResources().add(buf);
					_gpuAddress.store([buf gpuAddress] + getMTLBufferOffset(), std::memory_order_release);
					_mtlBuffer = buf;
					propagateDebugName();
					retBuf = _mtlBuffer;
					warnFallback = forceTrackedBuf;
				} else {
					refused = true;
				}
			}
			// Reported after the unlock: reportError/reportWarning can invoke application debug
			// callbacks, which must not run while holding _lock.
			if (warnFallback) { _device->warnUntrackedBufferHeapFallback(); }
			if (retBuf) { return retBuf; }
			if (refused) { reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate a %llu-byte MTLBuffer from the device-memory heap.", (unsigned long long)getByteCount()); }
			return nil;
		} else {
			return _deviceMemory->getMTLBuffer();
		}
	}
	return nil;
}

uint64_t MVKBuffer::getMTLBufferGPUAddress() {
	uint64_t addr = _gpuAddress.load(std::memory_order_acquire);
	if (addr) { return addr; }
	id<MTLBuffer> buf = getMTLBuffer();
	if ( !buf ) { return 0; }
	addr = [buf gpuAddress] + getMTLBufferOffset();
	_gpuAddress.store(addr, std::memory_order_release);
	return addr;
}

#pragma mark Construction

MVKBuffer::MVKBuffer(MVKDevice* device, const VkBufferCreateInfo* pCreateInfo) : MVKResource(device), _usage(pCreateInfo->usage) {
    _byteAlignment = getMetalFeatures().mtlBufferAlignment;
    _byteCount = pCreateInfo->size;
	_isSparse = mvkIsAnyFlagEnabled(pCreateInfo->flags, (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
														 VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
														 VK_BUFFER_CREATE_SPARSE_ALIASED_BIT));
	_isSparseAliased = _isSparse && mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_BUFFER_CREATE_SPARSE_ALIASED_BIT);

	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO:
				_usage |= ((VkBufferUsageFlags2CreateInfo*)next)->usage;
				break;
			default:
				break;
		}
	}
	if (mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR)) {
		_device->recordSBTBufferSize(pCreateInfo->size);
	}

	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: {
				auto* pExtMemInfo = (const VkExternalMemoryBufferCreateInfo*)next;
				initExternalMemory(pExtMemInfo->handleTypes);
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT:
				_exportsMetalObject = true;
				break;
			default:
				break;
		}
	}

	// Last, after the usage-flags2 merge above: the backing needs the full usage set
	// (the device-address allocation flag keys off it).
	if (mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR)) {
		_byteAlignment = std::max<VkDeviceSize>(_byteAlignment, 64);
	}
	if (getConfigurationResult() == VK_SUCCESS && usePlacementSparse()) {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			VkDeviceSize alignedLen = mvkAlignByteCount(std::max<VkDeviceSize>(_byteCount, 1), kMVKSparseBufferBlockSize);
			const bool useUntracked = _device && _device->shouldUseUntrackedMetalResources() && !requiresTrackedMetalResource();
			MTLResourceOptions opts = MTLResourceStorageModePrivate |
				(useUntracked ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked);
			id<MTLBuffer> vbuf = [getMTLDevice() newBufferWithLength: alignedLen
															 options: opts
											 placementSparsePageSize: MTLSparsePageSize64];
			if (!vbuf) {
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateBuffer(): Could not allocate %llu-byte Metal 4 placement-sparse virtual buffer.", (unsigned long long)alignedLen));
			} else {
				_mtlBuffer = vbuf;
				_device->makeResident(_mtlBuffer);
				_device->getLiveResources().add(_mtlBuffer);
				propagateDebugName();
				_device->markHasSparseResource();
				if (_isSparseAliased && getConfigurationResult() == VK_SUCCESS) {
					_device->registerSparseAliasedResource();
					if (usesDeviceAddress()) {
						_device->registerSparseAliasedBDAResource();
					}
					_registeredSparseAliased = true;
				}
				_gpuAddress.store([_mtlBuffer gpuAddress], std::memory_order_release);
				if (usesDeviceAddress()) {
					_device->trackBufferAddress(this, true);
					_isAddressTracked.store(true, std::memory_order_release);
				}
			}
		}
#endif
	} else if (getConfigurationResult() == VK_SUCCESS && _isSparse && getMVKConfig().emulateSparseBinding) { initSparseBackingMemory(); }
}

// Under MVK_CONFIG_EMULATE_SPARSE_BINDING, a sparse buffer is fully resident from creation:
// allocate the whole (block-rounded) backing now and bind it through the normal path, which
// also caches the GPU address — engines read vkGetBufferDeviceAddress() before binding
// anything, and an unbacked buffer hands them 0. vkQueueBindSparse() then has nothing left
// to do but signal. The memory is host-visible (free on unified memory) to keep a future
// map-redirect fallback possible, and this object owns it.
void MVKBuffer::initSparseBackingMemory() {
	VkMemoryAllocateFlagsInfo flagsInfo = {};
	flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
	flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

	uint32_t memTypes = (getPhysicalDevice()->getAllMemoryTypes() &
						 getPhysicalDevice()->getHostVisibleMemoryTypes() &
						 ~getPhysicalDevice()->getLazilyAllocatedMemoryTypes());
	if ( !memTypes ) { memTypes = getPhysicalDevice()->getAllMemoryTypes(); }

	VkMemoryAllocateInfo allocInfo = {};
	allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocInfo.pNext = usesDeviceAddress() ? &flagsInfo : nullptr;
	allocInfo.allocationSize = mvkAlignByteCount(_byteCount, kMVKSparseBufferBlockSize);
	allocInfo.memoryTypeIndex = __builtin_ctz(memTypes);

	MVKDeviceMemory* mvkMem = getDevice()->allocateMemory(&allocInfo, nullptr);
	VkResult rslt = mvkMem->getConfigurationResult();
	if (rslt == VK_SUCCESS) { rslt = bindDeviceMemory(mvkMem, 0); }
	if (rslt != VK_SUCCESS) {
		// bindDeviceMemory() may have already pointed _deviceMemory at this memory;
		// detach before destroying it, or the buffer's own teardown reads freed memory.
		if (_deviceMemory == mvkMem) { MVKDeviceMemory::removeBuffer(&_deviceMemory, this); }
		mvkMem->destroy();
		setConfigurationResult(reportError(rslt, "vkCreateBuffer(): Could not allocate the %llu-byte resident backing for a sparse buffer (MVK_CONFIG_EMULATE_SPARSE_BINDING).", allocInfo.allocationSize));
		return;
	}
	_ownedBackingMemory = mvkMem;
	getDevice()->warnSparseBindingEmulationUse();
}

void MVKBuffer::initExternalMemory(VkExternalMemoryHandleTypeFlags handleTypes) {
	if ( !handleTypes ) { return; }

	bool requiresDedicated = false;
	const VkBufferCreateFlags sparseFlag = _isSparse ? VK_BUFFER_CREATE_SPARSE_BINDING_BIT : 0;
	for (uint32_t mask = handleTypes; mask; mask &= mask - 1u) {
		auto handleBit = (VkExternalMemoryHandleTypeFlagBits)(1u << __builtin_ctz(mask));
		const auto& xmProps = getPhysicalDevice()->getExternalBufferProperties(handleBit, sparseFlag);
		if (!(xmProps.compatibleHandleTypes & handleBit)) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT,
											   _isSparse
											   ? "vkCreateBuffer(): Sparse buffers do not support external memory handle types."
											   : "vkCreateBuffer(): Only Metal and host external memory handle types are supported."));
			return;
		}
		requiresDedicated = requiresDedicated || mvkIsAnyFlagEnabled(xmProps.externalMemoryFeatures, VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
	}

	_externalMemoryHandleTypes = handleTypes;
	_requiresDedicatedMemoryAllocation = _requiresDedicatedMemoryAllocation || requiresDedicated;
}

// Memory detached in destructor too, as a fail-safe.
MVKBuffer::~MVKBuffer() {
	detachMemory();
}

// Overridden to detach from the resource memory when the app destroys this object.
// This object can be retained in a descriptor after the app destroys it, even
// though the descriptor can't use it. But doing so retains usuable resource memory.
// In addition, a potential race condition exists if the app updates the descriptor
// on one thread at the same time it is destroying the buffer and freeing the device
// memory on another thread. The race condition occurs when the device memory calls
// back to this buffer to unbind from it. By detaching from the device memory here,
// (when the app destroys the buffer), even if this buffer is retained by a descriptor,
// when the device memory is freed by the app, it won't try to call back here to unbind.
void MVKBuffer::destroy() {
	detachMemory();
	MVKResource::destroy();
}

void MVKBuffer::markMetalFXSentinel(MVKDevice* device) {
	if (!_isMetalFXSentinel.exchange(true, std::memory_order_acq_rel)) {
		MVKDevice* dev = device ? device : _device;
		if (dev) { dev->noteConfirmedMetalFXSentinel(); }
	}
}

// Potentially called twice, from destroy() and destructor, so ensure everything is nulled out.
void MVKBuffer::detachMemory() {
	if (_isMetalFXSentinel.exchange(false, std::memory_order_acq_rel)) {
		if (_device) { _device->releaseConfirmedMetalFXSentinel(); }
	}
	if (_registeredSparseAliased) {
		_registeredSparseAliased = false;
		if (_device) {
			_device->clearSparseBufferAliases(this);
			if (usesDeviceAddress()) {
				_device->unregisterSparseAliasedBDAResource();
			}
			_device->unregisterSparseAliasedResource();
		}
	}
	if (_isAddressTracked.exchange(false, std::memory_order_acq_rel)) {
		if ( !mvkBufferTestNoUntrack() ) { getDevice()->trackBufferAddress(this, false); }
	}
	_gpuAddress.store(0, std::memory_order_release);
	// Unconditionally synchronize on s_device_memory_destruction_lock before ~MVKBuffer/destroy()
	// can free `this` while ~MVKDeviceMemory() is iterating `_buffers`.
	MVKDeviceMemory::removeBuffer(&_deviceMemory, this);
	// The self-allocated sparse backing (MVK_CONFIG_EMULATE_SPARSE_BINDING) is owned by
	// this buffer, not the app; free it once detached. Guarded for the double call
	// (destroy() and destructor).
	if (_ownedBackingMemory) {
		MVKDeviceMemory* mvkMem = _ownedBackingMemory;
		_ownedBackingMemory = nullptr;
		mvkMem->destroy();
	}
	MVKLiveResourceSet& live = _device->getLiveResources();
	{
		lock_guard<mutex> lock(_lock);
		for (auto& tile : _sparseTileHosts) {
			if (tile.hostBuffer) { [tile.hostBuffer release]; }
		}
		_sparseTileHosts.clear();
		_sparseBindGeneration.fetch_add(1, std::memory_order_release);
	}
	if (id<MTLBuffer> buf = _mtlBuffer) {
		_mtlBuffer = nil;
		// Purge any fallback/buffer-owned address-map entries and texel views strictly BEFORE
		// releasing residency/ownership so e.mtlBuffer is 100% live inside MVKAddressMap::_lock
		// Guard untrack with !mvkBufferTestNoUntrack() for address-map testing,
		// and gate both on usesDeviceAddress() so transient non-BDA buffer destroys never flush DB L1/L2.
		if (usesDeviceAddress()) {
			if (!mvkBufferTestNoUntrack()) {
				_device->untrackAddressMapBackingBuffer(buf);
			}
			_device->purgeDescriptorBufferTexelViews(buf);
		}
		live.remove(buf);
		_device->releaseResidencyAllocation(buf);
	}
}

void MVKBuffer::updateSparseTileHostMappings(uint64_t firstTile, uint64_t tileCount, MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
	if (tileCount == 0) { return; }
	id<MTLBuffer> hb = (mvkMem && mvkMem->isMemoryHostAccessible()) ? mvkMem->getMTLBuffer() : nil;
	lock_guard<mutex> lock(_lock);
	uint64_t totalTiles = mvkCeilingDivide<uint64_t>(std::max<VkDeviceSize>(_byteCount, 1), kMVKSparseBufferBlockSize);
	size_t need = static_cast<size_t>(std::max<uint64_t>(totalTiles, firstTile + tileCount));
	if (_sparseTileHosts.size() < need) {
		_sparseTileHosts.resize(need);
	}
	for (uint64_t t = 0; t < tileCount; ++t) {
		MVKSparseBufferTileHost& entry = _sparseTileHosts[static_cast<size_t>(firstTile + t)];
		if (entry.hostBuffer) {
			[entry.hostBuffer release];
			entry.hostBuffer = nil;
		}
		if (mvkMem) {
			entry.isBound = true;
			entry.hostBuffer = hb ? [hb retain] : nil;
			entry.byteOffset = memOffset + (t * kMVKSparseBufferBlockSize);
			entry.mvkMem = mvkMem;
			entry.memOffset = entry.byteOffset;
			entry.bindGen++;
		} else {
			entry.isBound = false;
			entry.byteOffset = 0;
			entry.mvkMem = nullptr;
			entry.memOffset = 0;
			entry.bindGen++;
		}
	}
	_sparseBindGeneration.fetch_add(1, std::memory_order_release);
}

bool MVKBuffer::resolveSparseHeaderBacking(VkDeviceSize offset, VkDeviceSize size,
											   MVKSparseHeaderBackingKey& outStart,
											   MVKSparseHeaderBackingKey& outEnd) {
	if (!_isSparse || size == 0) { return false; }
	uint64_t tStart = offset / kMVKSparseBufferBlockSize;
	uint64_t tEnd = (offset + size - 1) / kMVKSparseBufferBlockSize;
	lock_guard<mutex> lock(_lock);
	if (tEnd >= _sparseTileHosts.size()) { return false; }
	const MVKSparseBufferTileHost& s = _sparseTileHosts[static_cast<size_t>(tStart)];
	const MVKSparseBufferTileHost& e = _sparseTileHosts[static_cast<size_t>(tEnd)];
	if (!s.isBound || !e.isBound) { return false; }
	outStart = { s.mvkMem, s.memOffset, s.bindGen, true };
	outEnd   = { e.mvkMem, e.memOffset, e.bindGen, true };
	return true;
}

bool MVKBuffer::resolveSparseHostPointer(VkDeviceSize offset, void** outPtr, id<MTLBuffer>* outHostBuf, VkDeviceSize* outHostOffset) {
	if (outPtr) { *outPtr = nullptr; }
	if (outHostBuf) { *outHostBuf = nil; }
	if (outHostOffset) { *outHostOffset = 0; }
	lock_guard<mutex> lock(_lock);
	uint64_t tileIdx = offset / kMVKSparseBufferBlockSize;
	VkDeviceSize inTileOff = offset % kMVKSparseBufferBlockSize;
	if (tileIdx >= _sparseTileHosts.size()) { return false; }
	const MVKSparseBufferTileHost& entry = _sparseTileHosts[static_cast<size_t>(tileIdx)];
	if ( !entry.isBound ) { return false; }
	VkDeviceSize hostOff = entry.byteOffset + inTileOff;
	if (outHostOffset) { *outHostOffset = hostOff; }
	if (entry.hostBuffer) {
		if (entry.hostBuffer.contents && outPtr) {
			*outPtr = (void*)((uint8_t*)entry.hostBuffer.contents + hostOff);
		}
		if (outHostBuf) { *outHostBuf = [entry.hostBuffer retain]; }
	}
	return true;
}


#pragma mark -
#pragma mark MVKBufferView

id<MTLTexture> mvkNewTexelBufferMTLTexture(MVKDevice* device,
                                           MVKPixelFormats* pixFmts,
                                           id<MTLBuffer> mtlBuf,
                                           VkDeviceSize mtlBufOffset,
                                           uint32_t width,
                                           NSUInteger bytesPerRow,
                                           MTLPixelFormat mtlFmt,
                                           bool isStorage,
                                           bool isPlacementSparse) {
	if (!device || !pixFmts || !mtlBuf || !mtlFmt || width == 0) { return nil; }
	MTLTextureUsage usage = MTLTextureUsageShaderRead;
	if (isStorage && mvkIsAnyFlagEnabled(pixFmts->getCapabilities(mtlFmt), kMVKMTLFmtCapsWrite)) {
		usage |= MTLTextureUsageShaderWrite;
		if (device->getPhysicalDevice()->getMetalFeatures()->nativeTextureAtomics &&
		    (mtlFmt == MTLPixelFormatR32Sint || mtlFmt == MTLPixelFormatR32Uint)) {
			usage |= MTLTextureUsageShaderAtomic;
		}
	}
	id<MTLTexture> tex = nil;
	@autoreleasepool {
		MTLResourceOptions opts = mvkMTLResourceOptionsWithHazardTracking(
			(mtlBuf.cpuCacheMode << MTLResourceCPUCacheModeShift) | (mtlBuf.storageMode << MTLResourceStorageModeShift),
			mtlBuf.hazardTrackingMode);
		MTLTextureDescriptor* mtlTexDesc = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat: mtlFmt
		                                                                                          width: width
		                                                                                resourceOptions: opts
		                                                                                          usage: usage];
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
		if (isPlacementSparse) {
			if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
				mtlTexDesc.placementSparsePageSize = MTLSparsePageSize64;
			}
		}
#else
		(void)isPlacementSparse;
#endif
		tex = [mtlBuf newTextureWithDescriptor: mtlTexDesc
		                                offset: mtlBufOffset
		                           bytesPerRow: bytesPerRow];
		if (tex) {
			device->makeResident(tex);
			device->getLiveResources().add(tex);
		}
	}
	return tex;
}

void MVKBufferView::propagateDebugName() {
	setMetalObjectDebugLabel(_mtlTexture);
}

#pragma mark Metal

id<MTLTexture> MVKBufferView::getMTLTexture() {
	if (!_mtlTexture && _mtlPixelFormat) {

		// Lock and check again in case another thread has created the texture.
		lock_guard<mutex> lock(_lock);
		if (_mtlTexture) { return _mtlTexture; }

		id<MTLBuffer> mtlBuff = _buffer->getMTLBuffer();
		if (!mtlBuff) { return nil; }
		VkDeviceSize mtlBuffOffset = _buffer->getMTLBufferOffset() + _offset;
		id<MTLTexture> tex = mvkNewTexelBufferMTLTexture(
			_device,
			getPixelFormats(),
			mtlBuff,
			mtlBuffOffset,
			_textureSize.width,
			_mtlBytesPerRow,
			_mtlPixelFormat,
			mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT),
			_buffer->usePlacementSparse());
		if (tex) {
			uint64_t resID = tex.gpuResourceID._impl;
			id<MTLBuffer> texBuf = tex.buffer;
			uint64_t bufAddr = texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
			_mtlBufferGPUAddress.store(bufAddr, std::memory_order_release);
			_mtlResourceID.store(resID, std::memory_order_release);
		}
		_mtlTexture = tex;
		propagateDebugName();
	}
	return _mtlTexture;
}

MTLResourceID MVKBufferView::getMTLResourceID() {
	uint64_t raw = _mtlResourceID.load(std::memory_order_acquire);
	if (raw) { return MTLResourceID{ raw }; }
	id<MTLTexture> tex = getMTLTexture();
	return tex ? tex.gpuResourceID : MTLResourceID{0};
}

uint64_t MVKBufferView::getMTLTexelBufferGPUAddress() {
	if (_mtlResourceID.load(std::memory_order_acquire)) {
		return _mtlBufferGPUAddress.load(std::memory_order_acquire);
	}
	id<MTLTexture> tex = getMTLTexture();
	if ( !tex ) { return 0; }
	id<MTLBuffer> texBuf = tex.buffer;
	return texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
}


#pragma mark Construction

MVKBufferView::MVKBufferView(MVKDevice* device, const VkBufferViewCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
	MVKPixelFormats* pixFmts = getPixelFormats();
    _buffer = (MVKBuffer*)pCreateInfo->buffer;
    _offset = pCreateInfo->offset;
    _mtlPixelFormat = pixFmts->getMTLPixelFormat(pCreateInfo->format);
    VkExtent2D fmtBlockSize = pixFmts->getBlockTexelSize(pCreateInfo->format);  // Pixel size of format
    size_t bytesPerBlock = pixFmts->getBytesPerBlock(pCreateInfo->format);
	_mtlTexture = nil;

	_usage = _buffer->getUsage();
	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO:
				// Buffer view usage should be a subset of the buffer usage.
				_usage &= ((VkBufferUsageFlags2CreateInfo*)next)->usage;
				break;
			default:
				break;
		}
	}

    // Layout texture as a 1D array of texel blocks (which are texels for non-compressed textures) that covers the bytes
    VkDeviceSize byteCount = pCreateInfo->range;
    if (byteCount == VK_WHOLE_SIZE) { byteCount = _buffer->getByteCount() - pCreateInfo->offset; }    // Remaining bytes in buffer
    size_t blockCount = byteCount / bytesPerBlock;

	_textureSize.width = uint32_t(blockCount * fmtBlockSize.width);
    _textureSize.height = 1;
    _mtlBytesPerRow = mvkAlignByteCount(byteCount, _device->getVkFormatTexelBufferAlignment(pCreateInfo->format, this));

	// Metal requires a buffer-backed texture's offset to be a multiple of
	// minimumLinearTextureAlignmentForPixelFormat: (16 bytes for EVERY format on Apple GPUs, measured
	// in tests). A smaller offset is not rejected by the GPU -- the base
	// address is silently truncated and the view reads/writes the texels BELOW the requested offset,
	// so it is diagnosed here, once, at creation and outside getMTLTexture()'s lock.
	//
	// ⚠ REMOVED THE IMPLEMENTATION THAT MADE SUCH AN OFFSET LEGAL. created the texture at
	// alignDown(mtlOffset, mtlAlign) with its width grown by the leftover texels and published that
	// residual in the per-descriptor metadata, where the converter added it to every texel-buffer
	// coordinate and subtracted it from textureSize/imageSize -- which is what let the device
	// advertise storage/uniformTexelBufferOffsetSingleTexelAlignment = TRUE. That existed for ONE
	// reader, vkd3d-proton, which requires single-texel alignment at device creation, and it never
	// created a device here . Both properties are FALSE again, as upstream reports them, so a
	// sub-alignment offset is a violation again and the warning is the whole of the response.
	NSUInteger mtlAlign = _mtlPixelFormat ? [getMTLDevice() minimumTextureBufferAlignmentForPixelFormat: _mtlPixelFormat] : 0;
	VkDeviceSize mtlOffset = _buffer->getMTLBufferOffset() + _offset;
	VkDeviceSize residualBytes = (mtlAlign > 1) ? (mtlOffset % mtlAlign) : 0;
	if (residualBytes) {
		reportWarning(VK_ERROR_UNKNOWN, "vkCreateBufferView(): offset %llu (Metal buffer offset %llu) of format %s is not a multiple of Metal's %lu-byte texture buffer alignment; Metal truncates the base address, so this view reads and writes the wrong texels.",
					  (unsigned long long)_offset, (unsigned long long)mtlOffset, pixFmts->getName(pCreateInfo->format), (unsigned long)mtlAlign);
	}
}

// Memory detached in destructor too, as a fail-safe.
MVKBufferView::~MVKBufferView() {
	detachMemory();
}

// Overridden to detach from the resource memory when the app destroys this object.
// This object can be retained in a descriptor after the app destroys it, even
// though the descriptor can't use it. But doing so retains usuable resource memory.
void MVKBufferView::destroy() {
	detachMemory();
	MVKVulkanAPIDeviceObject::destroy();
}

// Potentially called twice, from destroy() and destructor, so ensure everything is nulled out.
void MVKBufferView::detachMemory() {
	_mtlResourceID.store(0, std::memory_order_release);
	_mtlBufferGPUAddress.store(0, std::memory_order_release);
	if (id<MTLTexture> tex = _mtlTexture) {
		_mtlTexture = nil;
		_device->getLiveResources().remove(tex);
		_device->releaseResidencyAllocation(tex);
	}
}
