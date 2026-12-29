/*
 * MVKCommandEncodingPool.mm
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
#include "MVKCommandEncodingPool.h"
#include "MVKCommandPool.h"
#include "MVKImage.h"
#include <atomic>
#include <unistd.h>

using namespace std;


#pragma mark -
#pragma mark MVKCommandEncodingPool

MVKVulkanAPIObject* MVKCommandEncodingPool::getVulkanAPIObject() { return _commandPool->getVulkanAPIObject(); };


// In order to provide thread-safety with minimal performance impact, each of these access
// functions follows a 3-step pattern:
//
// 1) Retrieve resource without locking, and if it exists, return it.
// 2) If it doesn't exist, lock, then test again if it exists, and if it does, return it.
// 3) If it still does not exist, create and cache the resource, and return it.
//
// Step 1 handles the common case where the resource exists, without the expense of a lock.
// Step 2 guards against a potential race condition where two threads get past Step 1 at
// the same time, and then both barrel ahead onto Step 3.
#define MVK_ENC_REZ_ACCESS(rezAccess, rezFactoryFunc)								\
	auto rez = rezAccess;															\
	if (rez) { return rez; }														\
																					\
	lock_guard<mutex> lock(_lock);													\
	rez = rezAccess;																\
	if (rez) { return rez; }														\
																					\
	rez = _commandPool->getDevice()->getCommandResourceFactory()->rezFactoryFunc;	\
	rezAccess = rez;																\
	return rez
id<MTLDevice> MVKCommandEncodingPool::getMTLDevice() const { return _commandPool ? _commandPool->getMTLDevice() : nil; }

void MVKCommandEncodingPool::releaseMetalObject(id<NSObject> obj) const {
	if (!obj) { return; }
	@synchronized (getMTLDevice()) {
		[obj release];
	}
}


id<MTLRenderPipelineState> MVKCommandEncodingPool::getCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey) {
	MVK_ENC_REZ_ACCESS(_cmdClearMTLRenderPipelineStates[attKey], newCmdClearMTLRenderPipelineState(attKey, _commandPool));
}

id<MTLRenderPipelineState> MVKCommandEncodingPool::getCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey) {
	MVK_ENC_REZ_ACCESS(_cmdBlitImageMTLRenderPipelineStates[blitKey], newCmdBlitImageMTLRenderPipelineState(blitKey, _commandPool));
}

id<MTLDepthStencilState> MVKCommandEncodingPool::getMTLDepthStencilState(bool useDepth, bool useStencil) {

    if (useDepth && useStencil) {
		MVK_ENC_REZ_ACCESS(_cmdClearDepthAndStencilDepthStencilState, newMTLDepthStencilState(useDepth, useStencil));
    }

    if (useDepth) {
		MVK_ENC_REZ_ACCESS(_cmdClearDepthOnlyDepthStencilState, newMTLDepthStencilState(useDepth, useStencil));
    }

    if (useStencil) {
		MVK_ENC_REZ_ACCESS(_cmdClearStencilOnlyDepthStencilState, newMTLDepthStencilState(useDepth, useStencil));
    }

	MVK_ENC_REZ_ACCESS(_cmdClearDefaultDepthStencilState, newMTLDepthStencilState(useDepth, useStencil));
}

MVKMTLBufferAllocation* MVKCommandEncodingPool::acquireMTLBufferAllocation(NSUInteger length, bool isPrivate, bool isDedicated) {
    MVKAssert(isPrivate || !isDedicated, "Dedicated, host-shared temporary buffers are not supported."); 
    if (isDedicated) {
        return _dedicatedMtlBufferAllocator.acquireMTLBufferRegion(length);
    }
    if (isPrivate) {
        return _privateMtlBufferAllocator.acquireMTLBufferRegion(length);
    }
    return _mtlBufferAllocator.acquireMTLBufferRegion(length);
}


id<MTLDepthStencilState> MVKCommandEncodingPool::getMTLDepthStencilState(MVKMTLDepthStencilDescriptorData& dsData) {
	MVK_ENC_REZ_ACCESS(_mtlDepthStencilStates[dsData], newMTLDepthStencilState(dsData));
}

MVKImage* MVKCommandEncodingPool::getTransferMVKImage(MVKImageDescriptorData& imgData) {
	MVK_ENC_REZ_ACCESS(_transferImages[imgData], newMVKImage(imgData));
}

MVKBuffer* MVKCommandEncodingPool::getTransferMVKBuffer(MVKBufferDescriptorData& buffData) {
	MVK_ENC_REZ_ACCESS(_transferBuffers[buffData], newMVKBuffer(buffData, _transferBufferMemory[buffData]));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyBufferBytesMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlCopyBufferBytesComputePipelineState, newCmdCopyBufferBytesMTLComputePipelineState(_commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdFillBufferMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlFillBufferComputePipelineState, newCmdFillBufferMTLComputePipelineState(_commandPool));
}

static constexpr uint32_t getRenderpassLoadStoreStateIndex(MVKFormatType type, bool isTextureArray) {
	// Kernels for array textures are stored from slot 3 onwards
	uint32_t layeredOffset = isTextureArray ? 3u : 0u;
	switch (type) {
		case kMVKFormatColorHalf:
		case kMVKFormatColorFloat:
			return 0 + layeredOffset;
		case kMVKFormatColorInt8:
		case kMVKFormatColorInt16:
		case kMVKFormatColorInt32:
			return 1 + layeredOffset;
		case kMVKFormatColorUInt8:
		case kMVKFormatColorUInt16:
		case kMVKFormatColorUInt32:
			return 2 + layeredOffset;
		default:
			return 0 + layeredOffset;
	}
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdClearColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray) {
	MVK_ENC_REZ_ACCESS(_mtlClearColorImageComputePipelineState[getRenderpassLoadStoreStateIndex(type, isTextureArray)], newCmdClearColorImageMTLComputePipelineState(type, _commandPool, isTextureArray));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdResolveColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray) {
	MVK_ENC_REZ_ACCESS(_mtlResolveColorImageComputePipelineState[getRenderpassLoadStoreStateIndex(type, isTextureArray)], newCmdResolveColorImageMTLComputePipelineState(type, _commandPool, isTextureArray));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectPopulateIndexesMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlDrawIndirectPopulateIndexesComputePipelineState, newCmdDrawIndirectPopulateIndexesMTLComputePipelineState(_commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed) {
	MVK_ENC_REZ_ACCESS(_mtlDrawIndirectConvertBuffersComputePipelineState[indexed ? 1 : 0], newCmdDrawIndirectConvertBuffersMTLComputePipelineState(indexed, _commandPool));
}

// pow2-bucketed free-lists of draw ICBs — one pool per command-type set
// (mesh: DrawMeshThreadgroups; plain: Draw|DrawIndexed). The bucket is derivable on return
// from the ICB's own command capacity (MTLIndirectCommandBuffer.size), so the wrapper-free
// id<> travels through the encoder like a temp buffer (completion handler returns it to the
// pool it was acquired from). Bucket layout and the per-bucket cap: MVKPooledDrawICBs.
// ⚠ A recycled ICB is returned with its commands INTACT (nothing here resets it), so a fresh
// acquire can hand back slots still holding a previous frame's GPU-encoded draws — baked
// gpuAddresses included. The per-use FULL-CAPACITY reset inside the encode kernels
// (render_command::reset on every slot, dispatched over icb.size — mvkEncodeICBBuild in
// MVKCmdDraw.mm) is what makes reuse safe; see the MVKICBExecRange stale-slot contract
// before changing either half.

// MVK_DEBUG_ICB_POOL_STATS=<N>: emit one greppable ISTAT line to stderr every N acquires
// (N=1 -> 1024). Exists to DISCRIMINATE the TP-re-leg hotspot (3.33 core-s in this
// function, internal architecture) between its two hypotheses before any fix:
// hit-rate ~100% with high `cont` = the pool mutex convoy; low hit-rate = pool-miss
// newIndirectCommandBuffer allocations. Read via getenv, never getMVKConfig() (measured
// trap). Counters are process-global atomics across all pools — attribution per pool is
// not needed to pick between the hypotheses.
static bool mvkICBPoolStatsPeriod(uint64_t& period) {
	static const uint64_t p = [] {
		const char* s = getenv("MVK_DEBUG_ICB_POOL_STATS");
		long v = s ? strtol(s, nullptr, 0) : 0;
		return (uint64_t)(v <= 0 ? 0 : (v == 1 ? 1024 : v));
	}();
	period = p;
	return p != 0;
}

static std::atomic<uint64_t> _icbStatAcq{0}, _icbStatHit{0}, _icbStatCont{0},
							 _icbStatRet{0}, _icbStatDrop{0}, _icbStatDynStride{0},
							 _icbStatRayTracing{0};
static std::atomic<uint64_t> _icbStatBucketAcq[32] = {}, _icbStatBucketHit[32] = {};

static void mvkICBPoolStatNote(uint32_t bucket, bool hit, bool contended) {
	uint64_t period;
	if ( !mvkICBPoolStatsPeriod(period) ) { return; }
	uint64_t acq = _icbStatAcq.fetch_add(1, std::memory_order_relaxed) + 1;
	if (hit) { _icbStatHit.fetch_add(1, std::memory_order_relaxed); }
	if (contended) { _icbStatCont.fetch_add(1, std::memory_order_relaxed); }
	_icbStatBucketAcq[bucket].fetch_add(1, std::memory_order_relaxed);
	if (hit) { _icbStatBucketHit[bucket].fetch_add(1, std::memory_order_relaxed); }
	if (acq % period) { return; }

	char line[512];
	int n = snprintf(line, sizeof(line), "ISTAT pid=%d acq=%llu hit=%llu cont=%llu ret=%llu drop=%llu",
					 (int)getpid(), (unsigned long long)acq,
					 (unsigned long long)_icbStatHit.load(std::memory_order_relaxed),
					 (unsigned long long)_icbStatCont.load(std::memory_order_relaxed),
					 (unsigned long long)_icbStatRet.load(std::memory_order_relaxed),
					 (unsigned long long)_icbStatDrop.load(std::memory_order_relaxed));
	for (uint32_t b = 0; b < 32 && n > 0 && n < (int)sizeof(line); b++) {
		uint64_t a = _icbStatBucketAcq[b].load(std::memory_order_relaxed);
		if (a) {
			n += snprintf(line + n, sizeof(line) - (size_t)n, " b%u=%llu:%llu", b, (unsigned long long)a,
						  (unsigned long long)_icbStatBucketHit[b].load(std::memory_order_relaxed));
		}
	}
	if (n > 0 && n < (int)sizeof(line)) {
		snprintf(line + n, sizeof(line) - (size_t)n, " dynStride=%llu rayTracing=%llu",
				 (unsigned long long)_icbStatDynStride.load(std::memory_order_relaxed),
				 (unsigned long long)_icbStatRayTracing.load(std::memory_order_relaxed));
	}
	fprintf(stderr, "%s\n", line);
}

// ICB pool test knobs (mvkICBTestDisableDevicePool, mvkICBTestNoDynStrideFlag,

static_assert(MVKDeviceDrawICBPool::kBucketCount == MVKPooledDrawICBs::kBucketCount,
			  "L1 and L2 draw ICB pools must agree on bucket count");

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed) {
	MVK_ENC_REZ_ACCESS(_mtlDrawIndirectTessConvertBuffersComputePipelineState[indexed ? 1 : 0], newCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(indexed, _commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type) {
	MVK_ENC_REZ_ACCESS(_mtlDrawIndexedCopyIndexBufferComputePipelineState[type == MTLIndexTypeUInt16 ? 1 : 0], newCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(type, _commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyQueryPoolResultsMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlCopyQueryPoolResultsComputePipelineState, newCmdCopyQueryPoolResultsMTLComputePipelineState(_commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getAccumulateOcclusionQueryResultsMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlAccumOcclusionQueryResultsComputePipelineState, newAccumulateOcclusionQueryResultsMTLComputePipelineState(_commandPool));
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getConvertUint8IndicesMTLComputePipelineState() {
	MVK_ENC_REZ_ACCESS(_mtlConvertUint8IndicesComputePipelineState, newConvertUint8IndicesMTLComputePipelineState(_commandPool));
}

void MVKCommandEncodingPool::clear() {
	lock_guard<mutex> lock(_lock);
	destroyMetalResources();
}

#pragma mark Construction

MVKCommandEncodingPool::MVKCommandEncodingPool(MVKCommandPool* commandPool) : _commandPool(commandPool),
    _mtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxMTLBufferSize, true),
    _privateMtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxMTLBufferSize, true, false, MTLStorageModePrivate),
    _dedicatedMtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxQueryBufferSize, true, true, MTLStorageModePrivate) {
}

MVKCommandEncodingPool::~MVKCommandEncodingPool() {
	destroyMetalResources();
}

/**  Ensure all cached Metal components are released. */
void MVKCommandEncodingPool::destroyMetalResources() {
	MVKDevice* mvkDev = _commandPool->getDevice();

    for (auto& pair : _cmdBlitImageMTLRenderPipelineStates) { [pair.second release]; }
    _cmdBlitImageMTLRenderPipelineStates.clear();

    for (auto& pair : _cmdClearMTLRenderPipelineStates) { [pair.second release]; }
    _cmdClearMTLRenderPipelineStates.clear();

    for (auto& pair : _mtlDepthStencilStates) { [pair.second release]; }
    _mtlDepthStencilStates.clear();

    for (auto& pair : _transferImages) { mvkDev->destroyImage(pair.second, nullptr); }
    _transferImages.clear();

    for (auto& pair : _transferBuffers) { mvkDev->destroyBuffer(pair.second, nullptr); }
    _transferBuffers.clear();

    for (auto& pair : _transferBufferMemory) { mvkDev->freeMemory(pair.second, nullptr); }
    _transferBufferMemory.clear();

    [_cmdClearDepthAndStencilDepthStencilState release];
    _cmdClearDepthAndStencilDepthStencilState = nil;

    [_cmdClearDepthOnlyDepthStencilState release];
    _cmdClearDepthOnlyDepthStencilState = nil;

    [_cmdClearStencilOnlyDepthStencilState release];
    _cmdClearStencilOnlyDepthStencilState = nil;

    [_cmdClearDefaultDepthStencilState release];
    _cmdClearDefaultDepthStencilState = nil;

    [_mtlCopyBufferBytesComputePipelineState release];
    _mtlCopyBufferBytesComputePipelineState = nil;

    [_mtlFillBufferComputePipelineState release];
    _mtlFillBufferComputePipelineState = nil;

	[_mtlDrawIndirectPopulateIndexesComputePipelineState release];
	_mtlDrawIndirectPopulateIndexesComputePipelineState = nil;

	for (uint32_t i = 0; i < kColorImageCount; i++)
	{
		[_mtlClearColorImageComputePipelineState[i] release];
		_mtlClearColorImageComputePipelineState[i] = nil;
		[_mtlResolveColorImageComputePipelineState[i] release];
		_mtlResolveColorImageComputePipelineState[i] = nil;
	}

    [_mtlDrawIndirectConvertBuffersComputePipelineState[0] release];
    [_mtlDrawIndirectConvertBuffersComputePipelineState[1] release];
    _mtlDrawIndirectConvertBuffersComputePipelineState[0] = nil;
    _mtlDrawIndirectConvertBuffersComputePipelineState[1] = nil;

    [_mtlDrawIndirectTessConvertBuffersComputePipelineState[0] release];
    [_mtlDrawIndirectTessConvertBuffersComputePipelineState[1] release];
    _mtlDrawIndirectTessConvertBuffersComputePipelineState[0] = nil;
    _mtlDrawIndirectTessConvertBuffersComputePipelineState[1] = nil;

    [_mtlDrawIndexedCopyIndexBufferComputePipelineState[0] release];
    [_mtlDrawIndexedCopyIndexBufferComputePipelineState[1] release];
    _mtlDrawIndexedCopyIndexBufferComputePipelineState[0] = nil;
    _mtlDrawIndexedCopyIndexBufferComputePipelineState[1] = nil;

    [_mtlCopyQueryPoolResultsComputePipelineState release];
    _mtlCopyQueryPoolResultsComputePipelineState = nil;

    [_mtlAccumOcclusionQueryResultsComputePipelineState release];
    _mtlAccumOcclusionQueryResultsComputePipelineState = nil;

    [_mtlConvertUint8IndicesComputePipelineState release];
    _mtlConvertUint8IndicesComputePipelineState = nil;
}

