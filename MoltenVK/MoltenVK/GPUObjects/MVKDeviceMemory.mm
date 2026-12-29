/*
 * MVKDeviceMemory.mm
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
#include "MVKDeviceMemory.h"
#include "MVKBuffer.h"
#include "MVKImage.h"
#include "MVKQueue.h"
#include "mvk_datatypes.hpp"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include <cstdlib>
#include <stdlib.h>
#include <os/lock.h>

using namespace std;

// MVK_DVCMEM_TEST_NO_UNALIASED_IMAGE_FLUSH=1 restores the MEMORY-level heap gate on
// flushToDevice()/pullFromDevice()'s image walk, so vkFlushMappedMemoryRanges and the coherent
// vkUnmapMemory/vkMapMemory syncs go back to being silent no-ops for every image on heap-backed
// memory. It is the INJECTOR for flush-channel gate: previous builds prove the pre-fix
// reading, so toggling on the same binary is required for a diagnostic check, and there is
// no other way to close that channel on a build that carries the fix.
static bool mvkDeviceMemoryNoUnaliasedImageFlush() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noFlush = [] {
		const char* s = getenv("MVK_DVCMEM_TEST_NO_UNALIASED_IMAGE_FLUSH");
		return mvkTestKnobOn(s);
	}();
	return noFlush;
#else
	return false;
#endif
}

// MVK_MEMTYPE_TEST_NO_HEAP_PROMOTE=1 suppresses the memoryless -> Private promotion below while
// leaving the WIDE advertisement in place, i.e. the driver offers LAZILY_ALLOCATED to an image whose
// views are heap aliases and then fails to back it. That combination is exactly the historical
// null-heap fault tests exists for, and since it is the
// only route to it: the advertisement no longer withholds the type, so the old
// MVK_IMGVIEW_TEST_NO_HEAP_MEMTYPE_MASK injector cannot reach it any more.
static bool mvkDeviceMemoryNoHeapPromote() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noPromote = [] {
		const char* s = getenv("MVK_MEMTYPE_TEST_NO_HEAP_PROMOTE");
		return mvkTestKnobOn(s);
	}();
	return noPromote;
#else
	return false;
#endif
}


#pragma mark MVKDeviceMemory

void MVKDeviceMemory::propagateDebugName() {
	setMetalObjectDebugLabel(_mtlHeap.load(std::memory_order_acquire));
	setMetalObjectDebugLabel(_mtlBuffer.load(std::memory_order_acquire));
}

VkResult MVKDeviceMemory::map(const VkMemoryMapInfo* pMemoryMapInfo, void** ppData) {
	if ( !isMemoryHostAccessible() ) {
		return reportError(VK_ERROR_MEMORY_MAP_FAILED, "Private GPU-only memory cannot be mapped to host memory.");
	}

	if (isMapped()) {
		return reportError(VK_ERROR_MEMORY_MAP_FAILED, "Memory is already mapped. Call vkUnmapMemory() first.");
	}

	if ( !ensureMTLBuffer() && !ensureHostMemory() ) {
		return reportError(VK_ERROR_OUT_OF_HOST_MEMORY, "Could not allocate %llu bytes of host-accessible device memory.", _allocationSize);
	}

	_mappedRange.offset = pMemoryMapInfo->offset;
	_mappedRange.size = adjustMemorySize(pMemoryMapInfo->size, pMemoryMapInfo->offset);

	*ppData = (void*)((uintptr_t)_pMemory + pMemoryMapInfo->offset);

	// Coherent memory does not require flushing by app, so we must flush now
	// to support Metal textures that actually reside in non-coherent memory.
	if (mvkIsAnyFlagEnabled(_vkMemPropFlags, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
		pullFromDevice(pMemoryMapInfo->offset, pMemoryMapInfo->size);
	}

	return VK_SUCCESS;
}

VkResult MVKDeviceMemory::unmap(const VkMemoryUnmapInfo* pUnmapMemoryInfo) {
	if ( !isMapped() ) {
		return reportError(VK_ERROR_MEMORY_MAP_FAILED, "Memory is not mapped. Call vkMapMemory() first.");
	}

	// Coherent memory does not require flushing by app, so we must flush now
	// to support Metal textures that actually reside in non-coherent memory.
	if (mvkIsAnyFlagEnabled(_vkMemPropFlags, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
		flushToDevice(_mappedRange.offset, _mappedRange.size);
	}

	_mappedRange.offset = 0;
	_mappedRange.size = 0;

	return VK_SUCCESS;
}

VkResult MVKDeviceMemory::flushToDevice(VkDeviceSize offset, VkDeviceSize size) {
	VkDeviceSize memSize = adjustMemorySize(size, offset);
	if (memSize == 0 || !isMemoryHostAccessible()) { return VK_SUCCESS; }

#if MVK_MACOS
	if ( !isUnifiedMemoryGPU() && _mtlStorageMode == MTLStorageModeManaged) {
		if (id<MTLBuffer> mtlBuf = _mtlBuffer.load(std::memory_order_acquire)) {
			[mtlBuf didModifyRange: NSMakeRange(offset, memSize)];
		}
	}
#endif

	//  — THE PREDICATE MOVED FROM THE MEMORY TO THE BINDING, and it is not a widening for
	// its own sake. The old gate read `if ( !_mtlHeap )`, with the comment "if we have an MTLHeap
	// object, there's no need to sync memory manually between resources and the buffer". That is
	// true exactly when the image's TEXTURE was PLACED on this memory's heap, because then the
	// texture's storage IS this mapping and there is nothing to move. It is FALSE for a texture
	// that is not placed there — and creates that class deliberately, steering an OPTIMAL
	// host-visible image off the heap so its twiddled storage stops being the mapping. The MEMORY
	// still has a heap in that case (`wantsHeap` and `ensureMTLHeap()` are properties of the
	// allocation, not of any image), so this gate closed the walk for exactly the images that had
	// just been given a reason to need it: vkFlushMappedMemoryRanges and the coherent
	// vkUnmapMemory flush were silent no-ops for EVERY image on heap-backed memory.
	// Measured with host-mapped flush ordering: 18 of 18
	// (format x usage x slice) cells FAIL with carries=0/256 — a host write followed by an
	// explicit flush reaches no byte of the texture.
	// The per-BINDING predicate that replaces it is MVKImagePlane::isTextureAliasedOverOwnMemory(),
	// which is already the first statement of both content-copy sites and is derived from the
	// LIVE texture rather than from bookkeeping — so an aliased plane is still skipped and
	// Self-copy handling stays closed. This walk therefore adds work only for planes that
	// are NOT aliased, which is the class the old gate was wrong about.
	if ( !(getMTLHeap() && mvkDeviceMemoryNoUnaliasedImageFlush()) ) {
		lock_guard<mutex> lock(_rezLock);
		for (auto& img : _imageMemoryBindings)    { img->flushToDevice(offset, memSize); }
		for (auto& img : _dedicatedAliasBindings) { img->flushToDevice(offset, memSize); }
	}

	return VK_SUCCESS;
}

VkResult MVKDeviceMemory::pullFromDevice(VkDeviceSize offset,
										 VkDeviceSize size,
										 MVKMTLBlitEncoder* pBlitEnc) {
    VkDeviceSize memSize = adjustMemorySize(size, offset);
	if (memSize == 0 || !isMemoryHostAccessible()) { return VK_SUCCESS; }

#if MVK_MACOS
	if ( !isUnifiedMemoryGPU() && pBlitEnc && _mtlStorageMode == MTLStorageModeManaged) {
		if (id<MTLBuffer> mtlBuf = _mtlBuffer.load(std::memory_order_acquire)) {
			if ( !pBlitEnc->mtlCmdBuffer) { pBlitEnc->mtlCmdBuffer = _device->getAnyQueue()->getMTLCommandBuffer(kMVKCommandUseInvalidateMappedMemoryRanges); }
			if ( !pBlitEnc->mtlBlitEncoder) { pBlitEnc->mtlBlitEncoder = [pBlitEnc->mtlCmdBuffer blitCommandEncoder]; }
			[pBlitEnc->mtlBlitEncoder synchronizeResource: mtlBuf];
		}
	}
#endif

	// THE PULL TWIN of flushToDevice's walk above — read its comment. The same memory-level
	// gate closed the device->host direction for the same images, so a host READ through the
	// mapping of an image whose texture is not aliased over it returned whatever the mapping
	// last held rather than the texture's content. MVKImagePlane::getMTLTextureContent() carries
	// the aliased-plane skip, so nothing that was previously skipped starts copying.
	if ( !(getMTLHeap() && mvkDeviceMemoryNoUnaliasedImageFlush()) ) {
		lock_guard<mutex> lock(_rezLock);
        for (auto& img : _imageMemoryBindings)    { img->pullFromDevice(offset, memSize); }
        for (auto& img : _dedicatedAliasBindings) { img->pullFromDevice(offset, memSize); }
	}

	return VK_SUCCESS;
}

// If the size parameter is the special constant VK_WHOLE_SIZE, returns the size of memory
// between offset and the end of the buffer, otherwise simply returns size.
VkDeviceSize MVKDeviceMemory::adjustMemorySize(VkDeviceSize size, VkDeviceSize offset) {
	return (size == VK_WHOLE_SIZE) ? (_allocationSize - offset) : size;
}

VkResult MVKDeviceMemory::addBuffer(MVKBuffer* mvkBuff) {
	lock_guard<mutex> lock(_rezLock);

	// If a dedicated alloc, ensure this buffer is the one and only buffer
	// I am dedicated to.
	if (_isDedicated && !isDedicatedOwnerBuffer(mvkBuff)) {
		return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not bind VkBuffer %p to a VkDeviceMemory dedicated to resource %p. A dedicated allocation may only be used with the resource it was dedicated to.", mvkBuff, getDedicatedResource() );
	}

	// On a Private placement MTLHeap, each MVKBuffer places its own MTLBuffer slice at _deviceMemoryOffset
	// (MVKBuffer::getMTLBuffer), linear images call ensureMTLBuffer() in MVKImageMemoryBinding::bindDeviceMemory,
	// and Metal buffer exports call ensureMTLBuffer() at vkAllocateMemory time — so skip allocating an unused
	// whole-heap MTLBuffer here.
	if (mvkBuff->getByteCount() > getMetalFeatures().maxMTLBufferSize ||
		((!getMTLHeap() || isMemoryHostAccessible()) && !ensureMTLBufferLocked())) {
		return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not bind a VkBuffer to a VkDeviceMemory of size %llu bytes. The maximum memory-aligned size of a VkDeviceMemory that supports a VkBuffer is %llu bytes.", _allocationSize, getMetalFeatures().maxMTLBufferSize);
	}

	if (!mvkContains(_buffers, mvkBuff)) { _buffers.push_back(mvkBuff); }
	_hasBufferBindings.store(true, std::memory_order_release);
	if (mvkBuff->usesDeviceAddress()) {
		_hasDeviceAddressBindings.store(true, std::memory_order_release);
	}

	return VK_SUCCESS;
}

// It's valid to destroy a device memory and a buffer/image at the same time without synchronization.
// The device memory destructor wants to reach into the buffer/image, while the buffer/image destructor wants to reach into the device memory.
// So use this global lock that won't be destructed with either of them to avoid problems.
static os_unfair_lock s_device_memory_destruction_lock = OS_UNFAIR_LOCK_INIT;

void MVKDeviceMemory::removeBuffer(MVKDeviceMemory** pMem, MVKBuffer* mvkBuff) {
	os_unfair_lock_lock(&s_device_memory_destruction_lock);
	if (MVKDeviceMemory* mem = *pMem) {
		*pMem = nullptr;
		std::lock_guard<std::mutex> lock(mem->_rezLock);
		mvkRemoveAllOccurances(mem->_buffers, mvkBuff);
		if (mem->_dedicatedBufferTag != nullptr && mem->_dedicatedBufferTag == static_cast<const void*>(mvkBuff)) {
			mem->_dedicatedBufferDetached.store(true, std::memory_order_release);
		}
	}
	os_unfair_lock_unlock(&s_device_memory_destruction_lock);
}

VkResult MVKDeviceMemory::addImageMemoryBinding(MVKImageMemoryBinding* mvkImg) {
	lock_guard<mutex> lock(_rezLock);

	// If a dedicated alloc, ensure this image is the one and only image
	// I am dedicated to. If my image is aliasable, though, allow other aliasable
	// images to bind to me.
	if (_isDedicated && !(isDedicatedOwnerImage(mvkImg->_image) || (_isDedicatedImageAliasable && mvkImg->_image->getIsAliasable()))) {
		return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not bind VkImage %p to a VkDeviceMemory dedicated to resource %p. A dedicated allocation may only be used with the resource it was dedicated to.", mvkImg, getDedicatedResource() );
	}

	if (_isDedicated && !isDedicatedOwnerImage(mvkImg->_image)) {
		if (!mvkContains(_dedicatedAliasBindings, mvkImg)) { _dedicatedAliasBindings.push_back(mvkImg); }
	} else {
		if (!mvkContains(_imageMemoryBindings, mvkImg)) { _imageMemoryBindings.push_back(mvkImg); }
	}
	_hasImageBindings.store(true, std::memory_order_release);

	return VK_SUCCESS;
}

void MVKDeviceMemory::removeImageMemoryBinding(MVKDeviceMemory** pMem, MVKImageMemoryBinding* mvkImg) {
	os_unfair_lock_lock(&s_device_memory_destruction_lock);
	if (MVKDeviceMemory* mem = *pMem) {
		*pMem = nullptr;
		std::lock_guard<std::mutex> lock(mem->_rezLock);
		mvkRemoveAllOccurances(mem->_imageMemoryBindings, mvkImg);
		mvkRemoveAllOccurances(mem->_dedicatedAliasBindings, mvkImg);
		if (mvkImg && mem->_dedicatedImageTag != nullptr && mem->_dedicatedImageTag == static_cast<const void*>(mvkImg->_image)) {
			mem->_dedicatedDonorDetached.store(true, std::memory_order_release);
		}
	}
	os_unfair_lock_unlock(&s_device_memory_destruction_lock);
}

void MVKDeviceMemory::detachDedicatedDonor(MVKDeviceMemory* const* pMem, const MVKImage* img) {
	os_unfair_lock_lock(&s_device_memory_destruction_lock);
	if (MVKDeviceMemory* mem = pMem ? *pMem : nullptr) {
		if (mem->_dedicatedImageTag != nullptr && mem->_dedicatedImageTag == static_cast<const void*>(img)) {
			std::lock_guard<std::mutex> lock(mem->_rezLock);
			mem->_dedicatedDonorDetached.store(true, std::memory_order_release);
		}
	}
	os_unfair_lock_unlock(&s_device_memory_destruction_lock);
}

void MVKDeviceMemory::promoteMemorylessStorageMode() {
	std::lock_guard<std::mutex> heapGuard(_heapLock);
	if (_mtlStorageMode == MTLStorageModeMemoryless && !mvkDeviceMemoryNoHeapPromote()) {
		_mtlStorageMode = MTLStorageModePrivate;
	}
}

// Ensures that this instance is backed by a MTLHeap object,
// creating the MTLHeap if needed, and returns whether it was successful.
bool MVKDeviceMemory::ensureMTLHeap(bool promoteMemoryless) {
	std::lock_guard<std::mutex> heapGuard(_heapLock);

	if (_mtlHeap.load(std::memory_order_relaxed)) { return true; }

	// Can't create a MTLHeap on imported memory
	if (_isHostMemImported || _importsMetalBuffer || _importsMetalTexture) { return true; }

	// Can't create a MTLHeap if we already have a _mtlBuffer
	if (_mtlBuffer.load(std::memory_order_acquire)) { return true; }

	// Don't bother if we don't have placement heaps.
	if (!getMetalFeatures().placementHeaps) { return true; }

	// Can't create MTLHeaps of zero size.
	if (_allocationSize == 0) { return true; }

	//  — REFUSE MEMORYLESS AT BACKING TIME, and only for a caller that cannot live without a
	// heap. MVKImage::getMemoryRequirements() now advertises memoryTypeBits UNIFORMLY for a whole
	// (tiling, sparse, protected, transient) class, because the spec fixes it per class and CTS
	// asserts exactly that (dEQP-VK.memory.requirements.*.image.transient_tiling_*, "memoryTypeBits
	// differ from the ones in the previous image configuration"). The narrowings that answer was
	// built from — the inherited INPUT_ATTACHMENT one and the driver's own view-compatibility one —
	// were both narrowings by a term that is NOT part of the class, so both were violations. The
	// refusal they encoded is real, so it moves here, where the image is actually being backed.
	//
	// Measured on both architectures before this existed: binding a
	// 2D_ARRAY_COMPATIBLE 3D TRANSIENT image to LAZILY_ALLOCATED memory — which is what the wider
	// advertisement legalises — produced a texture with storageMode 3 (Memoryless) and no heap, and
	// the driver's own assert "Creating a 2D view of a 3D texture currently requires a placement
	// heap, which is not available." fired. That is the state this promotion removes.
	if (promoteMemoryless && _mtlStorageMode == MTLStorageModeMemoryless &&
		!mvkDeviceMemoryNoHeapPromote()) {
		_mtlStorageMode = MTLStorageModePrivate;
	}

#if !MVK_OS_SIMULATOR
	if (getPhysicalDevice()->getMTLDeviceCapabilities().isAppleGPU) {
		// MTLHeaps on Apple silicon must use private or shared storage for now.
		if ( !(_mtlStorageMode == MTLStorageModePrivate ||
		       _mtlStorageMode == MTLStorageModeShared) ) { return true; }
	} else
#endif
	{
		// MTLHeaps with immediate-mode GPUs must use private storage for now.
		if (_mtlStorageMode != MTLStorageModePrivate) { return true; }
	}

	MTLHeapDescriptor* heapDesc = [MTLHeapDescriptor new];
	heapDesc.type = MTLHeapTypePlacement;
	heapDesc.storageMode = _mtlStorageMode;
	heapDesc.cpuCacheMode = _mtlCPUCacheMode;
	// For now, use tracked resources. Later, we should probably default
	// to untracked, since Vulkan uses explicit barriers anyway.
	heapDesc.hazardTrackingMode = getMTLHazardTrackingMode();
	// Size the placement heap so ensureMTLBuffer()'s mtlBufferAlignment-rounded span (and Metal's
	// heapBufferSizeAndAlignWithLength: requiredSize for it) always fits at offset 0, even for small
	// unaligned VkMemoryAllocateInfo::allocationSize values (e.g. 1 B, 4 B, 24 B).
	VkDeviceSize heapSize = _allocationSize;
	if (_allocationSize <= getMetalFeatures().maxMTLBufferSize) {
		VkDeviceSize alignedBufLen = mvkAlignByteCount(_allocationSize, getMetalFeatures().mtlBufferAlignment);
		if (alignedBufLen >= _allocationSize && alignedBufLen <= getMetalFeatures().maxMTLBufferSize) {
			MTLSizeAndAlign bufSizeAlign = [getMTLDevice() heapBufferSizeAndAlignWithLength: (NSUInteger)alignedBufLen
																					options: getMTLResourceOptions()];
			heapSize = std::max<VkDeviceSize>(heapSize, std::max<VkDeviceSize>(alignedBufLen, bufSizeAlign.size));
		}
	}
	heapDesc.size = heapSize;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (getMetalFeatures().placementSparse && _allocationSize >= kMVKSparseBufferBlockSize) {
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			heapDesc.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;
		}
	}
#endif
	id<MTLHeap> newHeap = nil;
	@synchronized (getMTLDevice()) {
		newHeap = [getMTLDevice() newHeapWithDescriptor: heapDesc];	// retained
		[heapDesc release];
	}
	if (!newHeap) { return false; }
	_mtlHeap.store(newHeap, std::memory_order_release);

	_device->makeResident(newHeap);
	propagateDebugName();

	return true;
}

id<MTLBuffer> MVKDeviceMemory::exportMTLBuffer() {
	std::lock_guard<std::mutex> lock(_rezLock);
	if (mvkIsAnyFlagEnabled(getExternalMemoryHandleTypes(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT)) { return nil; }
	// Only lazily materialize if whole-heap MTLBuffer creation was deferred for a buffer-bound heap.
	// Explicit VK_EXPORT_METAL_OBJECT_TYPE_METAL_BUFFER_BIT_EXT / VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT
	// allocations already materialized _mtlBuffer eagerly in the constructor.
	if (!getMTLBuffer() && getMTLHeap() && _hasBufferBindings.load(std::memory_order_acquire)) { ensureMTLBufferLocked(); }
	return getMTLBuffer();
}

// Ensures that this instance is backed by a MTLBuffer object,
// creating the MTLBuffer if needed, and returns whether it was successful.
bool MVKDeviceMemory::ensureMTLBuffer() {
	if (_mtlBuffer.load(std::memory_order_acquire)) { return true; }
	std::lock_guard<std::mutex> lock(_rezLock);
	return ensureMTLBufferLocked();
}

bool MVKDeviceMemory::ensureMTLBufferLocked() {

	if (_mtlBuffer.load(std::memory_order_acquire)) { return true; }

	if (_allocationSize == 0 || _allocationSize > getMetalFeatures().maxMTLBufferSize) { return false; }

	VkDeviceSize alignedLen = mvkAlignByteCount(_allocationSize, getMetalFeatures().mtlBufferAlignment);
	if (alignedLen < _allocationSize || alignedLen > getMetalFeatures().maxMTLBufferSize) { return false; }
	NSUInteger memLen = (NSUInteger)alignedLen;

	id<MTLBuffer> buf;
	// If host memory was already allocated, it is copied into the new MTLBuffer, and then released.
	if (id<MTLHeap> mtlHeap = getMTLHeap()) {
		NSUInteger heapBufLen = (_importsMetalHeap && mtlHeap.size >= _allocationSize && mtlHeap.size < memLen)
			? mtlHeap.size
			: memLen;
		buf = [mtlHeap newBufferWithLength: heapBufLen options: getMTLResourceOptions() offset: 0];	// retained
		if ( !buf ) { return false; }	// checked here, not 18 lines later, because the memcpy below dereferences it
		if (_pHostMemory) {
			memcpy(buf.contents, _pHostMemory, (size_t)_allocationSize);
			freeHostMemory();
		}
		[buf makeAliasable];
	} else if (_pHostMemory) {
		auto rezOpts = getMTLResourceOptions();
		if (_isHostMemImported) {
			buf = [getMTLDevice() newBufferWithBytesNoCopy: _pHostMemory length: memLen options: rezOpts deallocator: nil];	// retained
		} else {
			buf = [getMTLDevice() newBufferWithBytes: _pHostMemory length: memLen options: rezOpts];     // retained
		}
		if ( !buf ) { return false; }	// keep _pHostMemory/_pMemory valid if MTLDevice buffer creation fails
		freeHostMemory();
	} else {
		buf = [getMTLDevice() newBufferWithLength: memLen options: getMTLResourceOptions()];     // retained
	}
	if (!buf) { return false; }
	_device->makeResident(buf);
	_device->getLiveResources().add(buf);
	_pMemory = isMemoryHostAccessible() ? buf.contents : nullptr;
	_mtlBuffer.store(buf, std::memory_order_release);

	propagateDebugName();

	return true;
}

// Ensures that host-accessible memory is available, allocating it if necessary.
bool MVKDeviceMemory::ensureHostMemory() {

	if (_pMemory) { return true; }

	if (_allocationSize == 0) { return false; }

	if ( !_pHostMemory) {
		size_t memAlign = getMetalFeatures().mtlBufferAlignment;
		VkDeviceSize alignedLen = mvkAlignByteCount(_allocationSize, memAlign);
		if (alignedLen < _allocationSize || alignedLen > (VkDeviceSize)std::numeric_limits<size_t>::max()) { return false; }
		size_t memLen = (size_t)alignedLen;
		void* hostMem = nullptr;
		int err = posix_memalign(&hostMem, memAlign, memLen);
		if (err || !hostMem) { return false; }
		if (memLen > _allocationSize) {
			memset((uint8_t*)hostMem + _allocationSize, 0, memLen - (size_t)_allocationSize);
		}
		_pHostMemory = hostMem;
	}

	_pMemory = _pHostMemory;

	return true;
}

void MVKDeviceMemory::freeHostMemory() {
	if ( !_isHostMemImported ) { free(_pHostMemory); }
	_pHostMemory = nullptr;
}

id<MTLTexture> MVKDeviceMemory::newDedicatedOwnerMTLTexture(uint8_t planeIndex,
															MTLPixelFormat mtlPixFmt,
															bool requirePrivateBacking,
															bool bypassEmptyBindingGuard,
															bool* pMayHaveIOSurface,
															bool* pDonorUnavailable) {
	std::lock_guard<std::mutex> lock(_rezLock);
	if ((_imageMemoryBindings.empty() || _dedicatedDonorDetached.load(std::memory_order_acquire)) && !bypassEmptyBindingGuard) {
		if (pDonorUnavailable) { *pDonorUnavailable = true; }
		return nil;
	}
	MVKImage* donorImg = _imageMemoryBindings[0]->_image;
	if (requirePrivateBacking && donorImg && donorImg->hasMemorylessAttachmentBacking()) {
		donorImg->materializeMemorylessBacking();
	}
	id<MTLTexture> donorTex = donorImg->getMTLTexture(planeIndex, mtlPixFmt);
	if (pMayHaveIOSurface) {
		*pMayHaveIOSurface = (donorImg && donorImg->mayHaveIOSurface()) || (donorTex && donorTex.iosurface != nullptr);
	}
	@synchronized (getMTLDevice()) {
		return [donorTex retain];
	}
}

static bool mvkOccupancyTestBypassTrackedGuards() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_BYPASS_TRACKED_GUARDS")); }();
	return on;
#else
	return false;
#endif
}

bool MVKDeviceMemory::occupancyTestBypassTrackedGuards() {
	return mvkOccupancyTestBypassTrackedGuards();
}

static bool mvkExtMemTestNoImportExportSplit() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_EXTMEM_TEST_NO_IMPORT_EXPORT_SPLIT")); }();
	return on;
#else
	return false;
#endif
}

bool MVKDeviceMemory::extMemTestNoImportExportSplit() {
	return mvkExtMemTestNoImportExportSplit();
}

bool MVKDeviceMemory::isTrackedMetalResourceRequired(MTLStorageMode effectiveStorageMode) const {
	id<MTLHeap> mtlHeap = _mtlHeap.load(std::memory_order_acquire);
	if (_importsMetalHeap && mtlHeap) {
		return mtlHeap.hazardTrackingMode != MTLHazardTrackingModeUntracked;
	}
	id<MTLBuffer> mtlBuf = _mtlBuffer.load(std::memory_order_acquire);
	if (_importsMetalBuffer && mtlBuf) {
		return mtlBuf.hazardTrackingMode != MTLHazardTrackingModeUntracked;
	}
	if (_importsMetalTexture && _mtlTexture) {
		return _mtlTexture.hazardTrackingMode != MTLHazardTrackingModeUntracked;
	}
	if (!_device || !_device->shouldUseUntrackedMetalResources()) { return true; }
	if (mvkOccupancyTestBypassTrackedGuards()) { return false; }
	if (_forceTracked || _importsMetalBuffer || _importsMetalTexture || _exportsMetalObject || _isHostMemImported || getExternalMemoryHandleTypes() != 0u) { return true; }
	if (effectiveStorageMode != MTLStorageModePrivate) { return true; }
	if (!mvkIsAnyFlagEnabled(_vkMemPropFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { return true; }
	if (mvkIsAnyFlagEnabled(_vkMemPropFlags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { return true; }
	return false;
}

MTLHazardTrackingMode MVKDeviceMemory::getMTLHazardTrackingMode(MTLStorageMode effectiveStorageMode) const {
	id<MTLHeap> mtlHeap = _mtlHeap.load(std::memory_order_acquire);
	if (_importsMetalHeap && mtlHeap) { return mtlHeap.hazardTrackingMode; }
	id<MTLBuffer> mtlBuf = _mtlBuffer.load(std::memory_order_acquire);
	if (_importsMetalBuffer && mtlBuf) { return mtlBuf.hazardTrackingMode; }
	if (_importsMetalTexture && _mtlTexture) { return _mtlTexture.hazardTrackingMode; }
	return isTrackedMetalResourceRequired(effectiveStorageMode) ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
}

MVKDeviceMemory::MVKDeviceMemory(MVKDevice* device,
								 const VkMemoryAllocateInfo* pAllocateInfo,
								 const VkAllocationCallbacks* pAllocator,
								 bool forceTracked) : MVKVulkanAPIDeviceObject(device), _forceTracked(forceTracked), _sparseMemoryID(device ? device->nextSparseMemoryID() : 0ull) {
	// Set Metal memory parameters
	_vkMemAllocFlags = 0;
	_vkMemPropFlags = getDeviceMemoryProperties().memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
	_mtlStorageMode = getPhysicalDevice()->getMTLStorageModeFromVkMemoryPropertyFlags(_vkMemPropFlags);
	_mtlCPUCacheMode = mvkMTLCPUCacheModeFromVkMemoryPropertyFlags(_vkMemPropFlags);

	const VkDeviceSize requestedAllocSize = pAllocateInfo->allocationSize;
	_allocationSize = requestedAllocSize;

	const bool noSplit = mvkExtMemTestNoImportExportSplit();
	bool willExportMTLBuffer = false;
	bool wantsHeap = true;
	MVKImage* dedicatedImage = nullptr;
	VkBuffer dedicatedBuffer = VK_NULL_HANDLE;
	const VkImportMemoryHostPointerInfoEXT* pHostPtrInfo = nullptr;
	const VkImportMemoryMetalHandleInfoEXT* pMetalImportInfo = nullptr;
	uint32_t importStructCount = 0;

	for (const auto* next = (const VkBaseInStructure*)pAllocateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: {
				auto* pDedicatedInfo = (const VkMemoryDedicatedAllocateInfo*)next;
				dedicatedImage = reinterpret_cast<MVKImage*>(pDedicatedInfo->image);
				dedicatedBuffer = pDedicatedInfo->buffer;
				_isDedicated = (dedicatedImage != nullptr) || (dedicatedBuffer != VK_NULL_HANDLE);
				_dedicatedImageTag = static_cast<const void*>(dedicatedImage);
				_dedicatedBufferTag = static_cast<const void*>(reinterpret_cast<const MVKBuffer*>(dedicatedBuffer));
				_isDedicatedImageAliasable = dedicatedImage && dedicatedImage->getIsAliasable();
				break;
			}
			case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: {
				const auto* pCand = (const VkImportMemoryHostPointerInfoEXT*)next;
				if (pCand->handleType != 0) {
					pHostPtrInfo = pCand;
					importStructCount++;
				}
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: {
				auto* pExpMemInfo = (const VkExportMemoryAllocateInfo*)next;
				if (noSplit) {
					_exportMemoryHandleTypes = pExpMemInfo->handleTypes;
				} else {
					_exportMemoryHandleTypes |= pExpMemInfo->handleTypes;
				}
				break;
			}
			case VK_STRUCTURE_TYPE_IMPORT_METAL_BUFFER_INFO_EXT: {
				// Setting Metal objects directly will override Vulkan settings.
				// It is responsibility of app to ensure these are consistent. Not doing so results in undefined behavior.
				const auto* pMTLBuffInfo = (const VkImportMetalBufferInfoEXT*)next;
				if (!pMTLBuffInfo->mtlBuffer || ![((id)pMTLBuffInfo->mtlBuffer) conformsToProtocol: @protocol(MTLBuffer)]) {
					setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): VkImportMetalBufferInfoEXT::mtlBuffer must be a valid non-nil id<MTLBuffer>."));
					break;
				}
				if (id<MTLBuffer> oldBuf = _mtlBuffer.exchange(nil, std::memory_order_acq_rel)) {
					_device->removeResidency(oldBuf);
					_device->getLiveResources().remove(oldBuf);
					@synchronized (getMTLDevice()) { [oldBuf release]; }
				}
				id<MTLBuffer> impBuf = nil;
				@synchronized (getMTLDevice()) {
					impBuf = [pMTLBuffInfo->mtlBuffer retain];	// retained
				}
				_device->getLiveResources().add(impBuf);
				_mtlBuffer.store(impBuf, std::memory_order_release);
				_device->makeResident(impBuf);
				_mtlStorageMode = impBuf.storageMode;
				_mtlCPUCacheMode = impBuf.cpuCacheMode;
				_allocationSize = impBuf.length;
				_pMemory = isMemoryHostAccessible() ? impBuf.contents : nullptr;
				_importsMetalBuffer = true;
				wantsHeap = false;
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT: {
				const auto* pExportInfo = (const VkExportMetalObjectCreateInfoEXT*)next;
				willExportMTLBuffer |= (pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_BUFFER_BIT_EXT);
				_exportsMetalObject = true;
				break;
			}
			case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: {
				auto* pMemAllocFlagsInfo = (const VkMemoryAllocateFlagsInfo*)next;
				_vkMemAllocFlags = pMemAllocFlagsInfo->flags;
				break;
			}
			case VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT: {
				const auto* pCand = (const VkImportMemoryMetalHandleInfoEXT*)next;
				if (pCand->handleType != 0) {
					pMetalImportInfo = pCand;
					importStructCount++;
				}
				break;
			}
			default:
				break;
		}
	}

	if ( !wasConfigurationSuccessful() ) { return; }

	if (importStructCount > 1) {
		setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): At most one external memory import operation may be chained in pNext."));
		return;
	}

	if (pHostPtrInfo) {
		const bool validHostType = (pHostPtrInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT ||
									pHostPtrInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT);
		if (!validHostType || !pHostPtrInfo->pHostPointer) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Invalid host pointer or handleType in VkImportMemoryHostPointerInfoEXT."));
			return;
		}
		if (!mvkIsAnyFlagEnabled(_vkMemPropFlags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE_KHR, "vkAllocateMemory(): Imported memory must be host-visible."));
			return;
		}
		_pHostMemory = pHostPtrInfo->pHostPointer;
		_isHostMemImported = true;
		_importMemoryHandleTypes |= pHostPtrInfo->handleType;
		wantsHeap = false;
	}

	if (pMetalImportInfo) {
		const VkExternalMemoryHandleTypeFlagBits hType = pMetalImportInfo->handleType;
		const bool singleBit = ((hType & (hType - 1)) == 0);
		if (!singleBit || !pMetalImportInfo->handle) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): VkImportMemoryMetalHandleInfoEXT requires a single valid handleType and non-NULL handle."));
			return;
		}
		id rawObj = (id)pMetalImportInfo->handle;
		if (noSplit) {
			_exportMemoryHandleTypes = hType;
		}
		_importMemoryHandleTypes |= hType;

		if (hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT) {
			if (!getMetalFeatures().placementHeaps || ![rawObj conformsToProtocol: @protocol(MTLHeap)]) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Imported handle is not a valid id<MTLHeap> or placement heaps are disabled."));
				return;
			}
			id<MTLHeap> rawHeap = (id<MTLHeap>)rawObj;
			if (requestedAllocSize > rawHeap.size) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): allocationSize (%llu) exceeds imported MTLHeap size (%llu).", (unsigned long long)requestedAllocSize, (unsigned long long)rawHeap.size));
				return;
			}
			if (id<MTLHeap> oldHeap = _mtlHeap.exchange(nil, std::memory_order_acq_rel)) {
				_device->removeResidency(oldHeap);
				@synchronized (getMTLDevice()) { [oldHeap release]; }
			}
			id<MTLHeap> impHeap = nil;
			@synchronized (getMTLDevice()) {
				impHeap = [rawHeap retain];
			}
			_mtlHeap.store(impHeap, std::memory_order_release);
			if (impHeap) { _device->makeResident(impHeap); }
			_mtlStorageMode = impHeap.storageMode;
			_mtlCPUCacheMode = impHeap.cpuCacheMode;
			_allocationSize = (requestedAllocSize > 0) ? requestedAllocSize : (VkDeviceSize)impHeap.size;
			_importsMetalHeap = true;
		} else if (hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT) {
			if (![rawObj conformsToProtocol: @protocol(MTLBuffer)]) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Imported handle is not a valid id<MTLBuffer>."));
				return;
			}
			id<MTLBuffer> rawBuf = (id<MTLBuffer>)rawObj;
			if (requestedAllocSize > rawBuf.length) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): allocationSize (%llu) exceeds imported MTLBuffer length (%llu).", (unsigned long long)requestedAllocSize, (unsigned long long)rawBuf.length));
				return;
			}
			if (id<MTLBuffer> oldBuf = _mtlBuffer.exchange(nil, std::memory_order_acq_rel)) {
				_device->removeResidency(oldBuf);
				_device->getLiveResources().remove(oldBuf);
				@synchronized (getMTLDevice()) { [oldBuf release]; }
			}
			id<MTLBuffer> impBuf = nil;
			@synchronized (getMTLDevice()) {
				impBuf = [rawBuf retain];	// retained
			}
			_device->getLiveResources().add(impBuf);
			_mtlBuffer.store(impBuf, std::memory_order_release);
			_device->makeResident(impBuf);
			_mtlStorageMode = impBuf.storageMode;
			_mtlCPUCacheMode = impBuf.cpuCacheMode;
			_allocationSize = (requestedAllocSize > 0) ? requestedAllocSize : (VkDeviceSize)impBuf.length;
			_pMemory = isMemoryHostAccessible() ? impBuf.contents : nullptr;
			_importsMetalBuffer = true;
			wantsHeap = false;
		} else if (hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) {
			if (![rawObj conformsToProtocol: @protocol(MTLTexture)]) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Imported handle is not a valid id<MTLTexture>."));
				return;
			}
			if (!dedicatedImage) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Importing VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT requires VkMemoryDedicatedAllocateInfo::image (VUID-VkMemoryAllocateInfo-pNext-10395)."));
				return;
			}
			if (dedicatedImage->getPlaneCount() > 1 || dedicatedImage->getMemoryBindingCount() > 1) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Multi-planar or disjoint VkImage cannot import a single id<MTLTexture>."));
				return;
			}
			id<MTLTexture> rawTex = (id<MTLTexture>)rawObj;
			if ((dedicatedImage->_is2DViewOn3DImageCompatible || dedicatedImage->_isBlockTexelViewCompatible) && rawTex.heap == nil) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): 2D-view-on-3D or block-texel-view compatible VkImage requires a heap-placed id<MTLTexture>."));
				return;
			}
			const VkExtent3D imgExt = dedicatedImage->getExtent3D();
			const MTLTextureType rawType = rawTex.textureType;
			const uint32_t rawSlices = (rawType == MTLTextureTypeCube || rawType == MTLTextureTypeCubeArray)
				? static_cast<uint32_t>(rawTex.arrayLength * 6u)
				: static_cast<uint32_t>(rawTex.arrayLength);
			if (rawTex.width != imgExt.width ||
				rawTex.height != imgExt.height ||
				rawTex.depth != imgExt.depth ||
				rawTex.mipmapLevelCount != dedicatedImage->getMipLevelCount() ||
				rawSlices != dedicatedImage->getLayerCount()) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Imported MTLTexture dimensions (%lux%lux%lu, mips=%lu, slices=%u) do not match dedicated VkImage (%ux%ux%u, mips=%u, layers=%u) (VUID-VkMemoryAllocateInfo-pNext-10396).",
					(unsigned long)rawTex.width, (unsigned long)rawTex.height, (unsigned long)rawTex.depth, (unsigned long)rawTex.mipmapLevelCount, rawSlices,
					imgExt.width, imgExt.height, imgExt.depth, dedicatedImage->getMipLevelCount(), dedicatedImage->getLayerCount()));
				return;
			}
			VkMemoryRequirements imgReqs = {};
			dedicatedImage->getMemoryRequirements(&imgReqs, 0);
			const VkDeviceSize texCap = (VkDeviceSize)rawTex.allocatedSize;
			const VkDeviceSize maxAllowedSize = std::max<VkDeviceSize>(texCap, imgReqs.size);
			if (requestedAllocSize > 0 && maxAllowedSize > 0 && requestedAllocSize > maxAllowedSize) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): allocationSize (%llu) exceeds imported MTLTexture capacity (%llu / reqs %llu).", (unsigned long long)requestedAllocSize, (unsigned long long)texCap, (unsigned long long)imgReqs.size));
				return;
			}
			id<MTLTexture> oldTex = _mtlTexture;
			_mtlTexture = nil;
			@synchronized (getMTLDevice()) {
				[oldTex release];
				_mtlTexture = [rawTex retain];
			}
			_mtlStorageMode = _mtlTexture.storageMode;
			_mtlCPUCacheMode = _mtlTexture.cpuCacheMode;
			_allocationSize = (requestedAllocSize == 0)
				? ((texCap > 0) ? texCap : imgReqs.size)
				: requestedAllocSize;
			_importsMetalTexture = true;
			wantsHeap = false;
		} else {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Unsupported Metal external memory import handleType 0x%x.", hType));
			return;
		}
	}

	if (dedicatedImage && dedicatedImage->requiresTrackedMetalResource()) { _forceTracked = true; }
	if (dedicatedBuffer && ((MVKBuffer*)dedicatedBuffer)->requiresTrackedMetalResource()) { _forceTracked = true; }

	const bool isDedicatedSparse = (dedicatedBuffer && ((MVKBuffer*)dedicatedBuffer)->isSparse()) ||
								   (dedicatedImage && dedicatedImage->isSparse());
	if (isDedicatedSparse &&
		(getExternalMemoryHandleTypes() == 0 ||
		 _isHostMemImported ||
		 _importsMetalBuffer ||
		 _importsMetalTexture ||
		 _importsMetalHeap ||
		 !getPhysicalDevice()->sparseTestAllowsExternalMemory())) {
		VkResult sparseErr = (getExternalMemoryHandleTypes() != 0 || _isHostMemImported || _importsMetalBuffer || _importsMetalTexture || _importsMetalHeap)
			? VK_ERROR_INVALID_EXTERNAL_HANDLE
			: VK_ERROR_OUT_OF_DEVICE_MEMORY;
		setConfigurationResult(reportError(sparseErr, "vkAllocateMemory(): Sparse resources do not support dedicated or external memory allocations."));
		return;
	}

	initExternalMemory(dedicatedImage, wantsHeap);	// After setting _isDedicated
	if ( !wasConfigurationSuccessful() ) { return; }

	// "Dedicated" means this memory can only be used for this image or buffer.
	if (dedicatedImage) {
		if (!isAppleGPU() && isMemoryHostCoherent()) {
			if (!dedicatedImage->_isLinear) {
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Host-coherent VkDeviceMemory objects cannot be associated with optimal-tiling images."));
			} else if (!ensureMTLBuffer()) {
				// Nonetheless, we need a buffer to be able to map the memory at will.
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate a host-coherent VkDeviceMemory of size %llu bytes. The maximum memory-aligned size of a host-coherent VkDeviceMemory is %llu bytes.", _allocationSize, getMetalFeatures().maxMTLBufferSize));
			}
		}
		if ( !wasConfigurationSuccessful() ) { return; }
		_hasImageBindings.store(true, std::memory_order_release);
		if (mvkIsAnyFlagEnabled(_exportMemoryHandleTypes, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) && !_importsMetalTexture && !_mtlTexture) {
			if (dedicatedImage->getPlaneCount() > 1 || dedicatedImage->getMemoryBindingCount() > 1) {
				setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Multi-planar or disjoint VkImage cannot export a single id<MTLTexture>."));
				return;
			}
			_mtlTexture = dedicatedImage->newDedicatedExportMTLTexture(this, wantsHeap);
			if (!_mtlTexture) {
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not materialize dedicated MTLTexture for external export."));
				return;
			}
		}
		return;
	}

	if (dedicatedBuffer) {
		_hasBufferBindings.store(true, std::memory_order_release);
	}

	// If we can, create a MTLHeap. This should happen before creating the buffer, allowing us to map its contents.
	if (wantsHeap && !ensureMTLHeap()) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate VkDeviceMemory of size %llu bytes.", _allocationSize));
		return;
	}

	// If memory needs to be coherent it must reside in a MTLBuffer, since an open-ended map() must work.
	// If memory was imported, a MTLBuffer must be created on it.
	// Or if a MTLBuffer will be exported, ensure it exists.
	if ((isMemoryHostCoherent() || _isHostMemImported || willExportMTLBuffer) && !ensureMTLBuffer() ) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate a host-coherent or exportable VkDeviceMemory of size %llu bytes. The maximum memory-aligned size of a host-coherent VkDeviceMemory is %llu bytes.", _allocationSize, getMetalFeatures().maxMTLBufferSize));
	}
}

void MVKDeviceMemory::initExternalMemory(MVKImage* dedicatedImage, bool wantsHeap) {
	if (dedicatedImage) { _hasImageBindings.store(true, std::memory_order_release); }
	const VkExternalMemoryHandleTypeFlags allExtTypes = getExternalMemoryHandleTypes();
	if ( !allExtTypes ) { return; }

	const VkExternalMemoryHandleTypeFlags kSupportedMetalTypes =
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT |
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT |
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
	const VkExternalMemoryHandleTypeFlags kSupportedHostTypes =
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT |
		VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT;

	if (_importMemoryHandleTypes && !mvkIsOnlyAnyFlagEnabled(_importMemoryHandleTypes, kSupportedMetalTypes | kSupportedHostTypes)) {
		setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Unsupported external memory import handleType 0x%x.", _importMemoryHandleTypes));
		return;
	}
	if (_exportMemoryHandleTypes && !mvkIsOnlyAnyFlagEnabled(_exportMemoryHandleTypes, kSupportedMetalTypes)) {
		setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Only external memory handle types VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT or VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT are supported for export."));
		return;
	}
	if (mvkAreAllFlagsEnabled(allExtTypes, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT)) {
		setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): MTLBuffer and MTLTexture external memory handle types cannot be combined."));
		return;
	}

	const VkImageCreateFlags imgSparseFlags = (dedicatedImage && dedicatedImage->isSparse()) ? VK_IMAGE_CREATE_SPARSE_BINDING_BIT : 0;
	auto queryProps = [&](VkExternalMemoryHandleTypeFlagBits bit) -> const VkExternalMemoryProperties& {
		if (dedicatedImage) {
			return getPhysicalDevice()->getExternalImageProperties(dedicatedImage->getVkFormat(), bit, imgSparseFlags);
		}
		return getPhysicalDevice()->getExternalBufferProperties(bit);
	};

	bool requiresDedicated = false;

	for (uint32_t mask = _importMemoryHandleTypes; mask != 0; mask &= (mask - 1)) {
		auto bit = static_cast<VkExternalMemoryHandleTypeFlagBits>(1u << __builtin_ctz(mask));
		const auto& xmProps = queryProps(bit);
		if (!(xmProps.compatibleHandleTypes & bit) ||
			!(xmProps.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): External handleType 0x%x is not importable for this resource configuration.", bit));
			return;
		}
		requiresDedicated = requiresDedicated || mvkIsAnyFlagEnabled(xmProps.externalMemoryFeatures, VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
	}

	for (uint32_t mask = _exportMemoryHandleTypes; mask != 0; mask &= (mask - 1)) {
		auto bit = static_cast<VkExternalMemoryHandleTypeFlagBits>(1u << __builtin_ctz(mask));
		if (bit == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT && dedicatedImage == nullptr) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): External memory requires a dedicated VkImage when a MTLTexture export operation will be done."));
			return;
		}
		const auto& xmProps = queryProps(bit);
		if (!(xmProps.compatibleHandleTypes & bit) ||
			!(xmProps.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): External handleType 0x%x is not exportable for this resource configuration.", bit));
			return;
		}
		if (_importMemoryHandleTypes != 0 && !mvkExtMemTestNoImportExportSplit() &&
			((xmProps.exportFromImportedHandleTypes & _importMemoryHandleTypes) != _importMemoryHandleTypes)) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Cannot export handleType 0x%x from imported handleType 0x%x.", bit, _importMemoryHandleTypes));
			return;
		}
		requiresDedicated = requiresDedicated || mvkIsAnyFlagEnabled(xmProps.externalMemoryFeatures, VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
	}

	if (requiresDedicated && !_isDedicated) {
		setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): External memory requires a dedicated VkBuffer or VkImage."));
		return;
	}

	if (mvkIsAnyFlagEnabled(_exportMemoryHandleTypes, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT)) {
		if (!wantsHeap) {
			setConfigurationResult(reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkAllocateMemory(): Cannot export MTLHeap from non-heap-backed memory."));
			return;
		}
		if (!ensureMTLHeap(true) || !getMTLHeap()) {
			setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate MTLHeap of size %llu bytes for external export.", _allocationSize));
			return;
		}
	}
	if (mvkIsAnyFlagEnabled(_exportMemoryHandleTypes, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT)) {
		if (wantsHeap && !ensureMTLHeap()) {
			setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate MTLHeap of size %llu bytes for external buffer export.", _allocationSize));
			return;
		}
		if (!ensureMTLBuffer() || !getMTLBuffer()) {
			setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory(): Could not allocate exportable MTLBuffer of size %llu bytes.", _allocationSize));
			return;
		}
	}
	if (mvkIsAnyFlagEnabled(_exportMemoryHandleTypes, VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) && !_importsMetalTexture) {
		promoteMemorylessStorageMode();
	}
}

MVKDeviceMemory::~MVKDeviceMemory() {
	// Unbind any resources that are using me.
	// Manually null the binding parameter to prevent them from trying to remove themselves from the array.
	// Clear _isAddressTracked and _gpuAddress strictly BEFORE nulling _deviceMemory (never read
	// buf->_mtlBuffer, allocate, or retain under s_device_memory_destruction_lock).
	bool hadTrackedAddr = false;
	os_unfair_lock_lock(&s_device_memory_destruction_lock);
	for (auto& buf : _buffers) {
		if (buf->_deviceMemory == this) {
			if (buf->_isAddressTracked.exchange(false, std::memory_order_acq_rel) ||
			    buf->peekCachedGPUAddress() != 0u) {
				hadTrackedAddr = true;
			}
			buf->_gpuAddress.store(0, std::memory_order_release);
			buf->_deviceMemory = nullptr;
		}
	}
	for (auto& img : _imageMemoryBindings)    { if (img->_deviceMemory == this) { img->_deviceMemory = nullptr; } }
	for (auto& img : _dedicatedAliasBindings) { if (img->_deviceMemory == this) { img->_deviceMemory = nullptr; } }
	os_unfair_lock_unlock(&s_device_memory_destruction_lock);

	if (id<MTLTexture> tex = _mtlTexture) {
		_mtlTexture = nil;
		@synchronized (getMTLDevice()) { [tex release]; }
	}
	if (id<MTLBuffer> buf = _mtlBuffer.exchange(nil, std::memory_order_acq_rel)) {
		if (hadTrackedAddr) { _device->untrackAddressMapBackingBuffer(buf); }
		// Only purge DB texel views if this memory
		// ever backed a BDA buffer or an externally imported/exported Metal buffer (never flush
		// L1/L2 on transient non-BDA or VMA staging allocations).
		if (hadTrackedAddr || _hasDeviceAddressBindings.load(std::memory_order_acquire) ||
		    _importsMetalBuffer || _exportsMetalObject) {
			_device->purgeDescriptorBufferTexelViews(buf);
		}
		_device->getLiveResources().remove(buf);
		_device->releaseResidencyAllocation(buf);
	}

	if (id<MTLHeap> heap = _mtlHeap.exchange(nil, std::memory_order_acq_rel)) {
		if (hadTrackedAddr) { _device->untrackAndPurgeAddressMapBackingHeap(heap); }
		_device->releaseResidencyAllocation(heap);
	}

	freeHostMemory();
}
