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
#include "mvk_datatypes.hpp"

using namespace std;


#pragma mark -
#pragma mark MVKBuffer

void MVKBuffer::propagateDebugName() {
	if (!_debugName) { return; }
	if (_deviceMemory &&
		_deviceMemory->isDedicatedAllocation() &&
		_deviceMemory->_debugName.length == 0) {

		_deviceMemory->setDebugName(_debugName.UTF8String);
	}
	setMetalObjectLabel(_mtlBuffer, _debugName);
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
	pMemoryRequirements->memoryTypeBits = getPhysicalDevice()->getAllMemoryTypes();
	// Memoryless storage is not allowed for buffers
	mvkDisableFlags(pMemoryRequirements->memoryTypeBits, getPhysicalDevice()->getLazilyAllocatedMemoryTypes());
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
	if (_deviceMemory) { MVKDeviceMemory::removeBuffer(&_deviceMemory, this); }
	MVKResource::bindDeviceMemory(mvkMem, memOffset);

	propagateDebugName();

	return _deviceMemory ? _deviceMemory->addBuffer(this) : VK_SUCCESS;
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
	if (false) { return false; }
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


#pragma mark Metal

id<MTLBuffer> MVKBuffer::getMTLBuffer() {
	if (_mtlBuffer) { return _mtlBuffer; }
	if (_deviceMemory) {
		if (_deviceMemory->getMTLHeap()) {
            lock_guard<mutex> lock(_lock);
            if (_mtlBuffer) { return _mtlBuffer; }
			id<MTLBuffer> buf = [_deviceMemory->getMTLHeap() newBufferWithLength: getByteCount()
			                                                             options: _deviceMemory->getMTLResourceOptions()
			                                                              offset: _deviceMemoryOffset];	// retained
			_device->makeResident(buf);
			_device->getLiveResources().add(buf);
			_mtlBuffer = buf;
			propagateDebugName();
			return _mtlBuffer;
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

	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO:
				_usage |= ((VkBufferUsageFlags2CreateInfo*)next)->usage;
				break;
			default:
				break;
		}
	}

	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: {
				auto* pExtMemInfo = (const VkExternalMemoryBufferCreateInfo*)next;
				initExternalMemory(pExtMemInfo->handleTypes);
				break;
			}
			default:
				break;
		}
	}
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

// Potentially called twice, from destroy() and destructor, so ensure everything is nulled out.
void MVKBuffer::detachMemory() {
	if (_deviceMemory) { MVKDeviceMemory::removeBuffer(&_deviceMemory, this); }
	MVKLiveResourceSet& live = _device->getLiveResources();
	if (id<MTLBuffer> buf = _mtlBuffer) {
		_mtlBuffer = nil;
		_device->removeResidency(buf);
		live.remove(buf);
		[buf release];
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

void MVKBufferView::propagateDebugName() {
	setMetalObjectLabel(_mtlTexture, _debugName);
}

#pragma mark Metal

id<MTLTexture> MVKBufferView::getMTLTexture() {
	if (!_mtlTexture && _mtlPixelFormat) {

		// Lock and check again in case another thread has created the texture.
		lock_guard<mutex> lock(_lock);
		if (_mtlTexture) { return _mtlTexture; }

		MTLTextureUsage usage = MTLTextureUsageShaderRead;
		if ( mvkIsAnyFlagEnabled(_usage, VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT) ) {
			usage |= MTLTextureUsageShaderWrite;
			if (getMetalFeatures().nativeTextureAtomics && (_mtlPixelFormat == MTLPixelFormatR32Sint || _mtlPixelFormat == MTLPixelFormatR32Uint))
				usage |= MTLTextureUsageShaderAtomic;
		}
		id<MTLBuffer> mtlBuff = _buffer->getMTLBuffer();
		VkDeviceSize mtlBuffOffset = _buffer->getMTLBufferOffset() + _offset;
		@autoreleasepool {
			MTLResourceOptions opts = (mtlBuff.cpuCacheMode << MTLResourceCPUCacheModeShift) | (mtlBuff.storageMode << MTLResourceStorageModeShift);
			MTLTextureDescriptor* mtlTexDesc = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat: _mtlPixelFormat
				                                                                                      width: _textureSize.width
				                                                                            resourceOptions: opts
				                                                                                      usage: usage];
			id<MTLTexture> tex = [mtlBuff newTextureWithDescriptor: mtlTexDesc
			                                                offset: mtlBuffOffset
			                                           bytesPerRow: _mtlBytesPerRow];
			_device->makeResident(tex);
			_device->getLiveResources().add(tex);
			_mtlTexture = tex;
			propagateDebugName();
		}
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
