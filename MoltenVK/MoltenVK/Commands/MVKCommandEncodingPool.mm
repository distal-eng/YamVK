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

MVKDevice* MVKCommandEncodingPool::getDevice() const { return _commandPool ? _commandPool->getDevice() : nullptr; }
id<MTLDevice> MVKCommandEncodingPool::getMTLDevice() const { return _commandPool ? _commandPool->getMTLDevice() : nil; }

void MVKCommandEncodingPool::releaseMetalObject(id<NSObject> obj) const {
	if (!obj) { return; }
	@synchronized (getMTLDevice()) {
		[obj release];
	}
}

id<MTLRenderPipelineState> MVKCommandEncodingPool::getCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey) {
	return getOrCreateMetalMapEntry(&MVKCommandEncodingPool::_cmdClearMTLRenderPipelineStates, attKey, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdClearMTLRenderPipelineState(attKey, _commandPool);
	});
}

id<MTLRenderPipelineState> MVKCommandEncodingPool::getCmdResolveDSAttachmentMTLRenderPipelineState(const MVKRPSKeyResolveDSAtt& rpsKey) {
	return getOrCreateMetalMapEntry(&MVKCommandEncodingPool::_cmdResolveDSMTLRenderPipelineStates, rpsKey, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdResolveDSAttachmentMTLRenderPipelineState(rpsKey, _commandPool);
	});
}

id<MTLRenderPipelineState> MVKCommandEncodingPool::getCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey) {
	return getOrCreateMetalMapEntry(&MVKCommandEncodingPool::_cmdBlitImageMTLRenderPipelineStates, blitKey, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdBlitImageMTLRenderPipelineState(blitKey, _commandPool);
	});
}

id<MTLDepthStencilState> MVKCommandEncodingPool::getMTLDepthStencilState(bool useDepth, bool useStencil) {
	id<MTLDepthStencilState> MVKCommandEncodingPool::* slot = &MVKCommandEncodingPool::_cmdClearDefaultDepthStencilState;
	if (useDepth && useStencil) {
		slot = &MVKCommandEncodingPool::_cmdClearDepthAndStencilDepthStencilState;
	} else if (useDepth) {
		slot = &MVKCommandEncodingPool::_cmdClearDepthOnlyDepthStencilState;
	} else if (useStencil) {
		slot = &MVKCommandEncodingPool::_cmdClearStencilOnlyDepthStencilState;
	}
	return getOrCreateMetalSlot(slot, [&]() {
		return getDevice()->getCommandResourceFactory()->newMTLDepthStencilState(useDepth, useStencil);
	});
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
	return getOrCreateMetalMapEntry(&MVKCommandEncodingPool::_mtlDepthStencilStates, dsData, [&]() {
		return getDevice()->getCommandResourceFactory()->newMTLDepthStencilState(dsData);
	});
}

MVKImage* MVKCommandEncodingPool::getTransferMVKImage(MVKImageDescriptorData& imgData) {
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		auto it = _transferImages.find(imgData);
		if (it != _transferImages.end() && it->second) {
			return it->second;
		}
	}

	MVKDevice* mvkDev = getDevice();
	MVKImage* createdImg = mvkDev ? mvkDev->getCommandResourceFactory()->newMVKImage(imgData) : nullptr;
	if (!createdImg) { return nullptr; }

	MVKImage* duplicateImg = nullptr;
	MVKImage* retImg = nullptr;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		auto [it, inserted] = _transferImages.emplace(imgData, createdImg);
		if (inserted || !it->second) {
			it->second = createdImg;
			retImg = createdImg;
		} else {
			duplicateImg = createdImg;
			retImg = it->second;
		}
	}
	if (duplicateImg) { mvkDev->destroyImage(duplicateImg, nullptr); }
	return retImg;
}

MVKBuffer* MVKCommandEncodingPool::getTransferMVKBuffer(MVKBufferDescriptorData& buffData) {
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		auto it = _transferBuffers.find(buffData);
		if (it != _transferBuffers.end() && it->second) {
			return it->second;
		}
	}

	MVKDevice* mvkDev = getDevice();
	MVKDeviceMemory* createdMem = nullptr;
	MVKBuffer* createdBuff = mvkDev ? mvkDev->getCommandResourceFactory()->newMVKBuffer(buffData, createdMem) : nullptr;
	if (!createdBuff) {
		if (mvkDev && createdMem) { mvkDev->freeMemory(createdMem, nullptr); }
		return nullptr;
	}

	MVKBuffer* duplicateBuff = nullptr;
	MVKDeviceMemory* duplicateMem = nullptr;
	MVKBuffer* retBuff = nullptr;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		auto [it, inserted] = _transferBuffers.emplace(buffData, createdBuff);
		if (inserted || !it->second) {
			it->second = createdBuff;
			auto [memIt, memInserted] = _transferBufferMemory.emplace(buffData, createdMem);
			if (!memInserted && memIt->second && memIt->second != createdMem) {
				duplicateMem = memIt->second;
			}
			memIt->second = createdMem;
			retBuff = createdBuff;
		} else {
			duplicateBuff = createdBuff;
			duplicateMem = createdMem;
			retBuff = it->second;
		}
	}
	if (duplicateBuff) { mvkDev->destroyBuffer(duplicateBuff, nullptr); }
	if (duplicateMem) { mvkDev->freeMemory(duplicateMem, nullptr); }
	return retBuff;
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyBufferBytesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlCopyBufferBytesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdCopyBufferBytesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyBufferWordsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlCopyBufferWordsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdCopyBufferWordsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdObsCopyWordsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlObsCopyWordsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdObsCopyWordsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdFillBufferMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlFillBufferComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdFillBufferMTLComputePipelineState(_commandPool);
	});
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
	uint32_t idx = getRenderpassLoadStoreStateIndex(type, isTextureArray);
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlClearColorImageComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdClearColorImageMTLComputePipelineState(type, _commandPool, isTextureArray);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdResolveColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray) {
	uint32_t idx = getRenderpassLoadStoreStateIndex(type, isTextureArray);
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlResolveColorImageComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdResolveColorImageMTLComputePipelineState(type, _commandPool, isTextureArray);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectPopulateIndexesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawIndirectPopulateIndexesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectPopulateIndexesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed) {
	size_t idx = indexed ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawIndirectConvertBuffersComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectConvertBuffersMTLComputePipelineState(indexed, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdClampIndirectDrawCountMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlClampIndirectDrawCountComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdClampIndirectDrawCountMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdEncodeMeshDrawsICBMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlEncodeMeshDrawsICBComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdEncodeMeshDrawsICBMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdFinalizeMeshICBDualRangesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlFinalizeMeshICBDualRangesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdFinalizeMeshICBDualRangesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdEncodeDrawsICBMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlEncodeDrawsICBComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdEncodeDrawsICBMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdEncodeDrawsIndexedICBMTLComputePipelineState(MTLIndexType type) {
	size_t idx = (type == MTLIndexTypeUInt16) ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlEncodeDrawsIndexedICBComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdEncodeDrawsIndexedICBMTLComputePipelineState(type, _commandPool);
	});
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
// mvkICBTestNoRayTracingFlag) live centrally in MVKTestKnobs.h.

static_assert(MVKDeviceDrawICBPool::kBucketCount == MVKPooledDrawICBs::kBucketCount,
			  "L1 and L2 draw ICB pools must agree on bucket count");
static_assert(MVKDeviceDrawICBPool::kPlainICBBytesPerCommand == MVKPooledDrawICBs::kPlainICBBytesPerCommand,
			  "L1 and L2 plain draw ICB pools must agree on per-command byte size");
static_assert(MVKDeviceDrawICBPool::kMeshICBBytesPerCommand == MVKPooledDrawICBs::kMeshICBBytesPerCommand,
			  "L1 and L2 mesh draw ICB pools must agree on per-command byte size");

id<MTLIndirectCommandBuffer> MVKCommandEncodingPool::acquirePooledICB(MVKPooledDrawICBs MVKCommandEncodingPool::* poolMember,
																			  uint32_t cmdCount,
																			  MTLIndirectCommandType types,
																			  bool isMesh) {
	MVKCommandPool* commandPool = _commandPool;
	uint32_t cap = mvkEnsurePowerOfTwo(cmdCount);	// 0 → 1, so bucket ≤ 31 for any uint32 count
	uint32_t bucket = mvkPowerOfTwoExponent(cap);
	MVKDevice* mvkDev = commandPool->getDevice();
	const bool useDevPool = !mvkICBTestDisableDevicePool() && (MVKDeviceDrawICBPool::slotCapForBucket(bucket, isMesh) > 0);
	if (useDevPool) { _usedDeviceDrawICBPool.store(true, std::memory_order_release); }
	bool contended = false;
	{
		id<MTLIndirectCommandBuffer> hit = nil;
		if (useDevPool && MVKDeviceDrawICBPool::usesDirectDevicePool(bucket)) {
			hit = mvkDev->acquirePooledDrawICB(isMesh, bucket, contended);
		} else {
			{
				// try_lock-first is the contention probe: `cont` counts acquires that would have
				// blocked. The fallback lock() keeps behavior identical.
				if (!_lock.try_lock()) {
					contended = true;
					_lock.lock();
				}
				std::lock_guard<std::mutex> adoptLock(_lock, std::adopt_lock);
				assertLockHeld();
				MVKPooledDrawICBs& pool = this->*poolMember;
				uint8_t& n = pool.counts[bucket];
				if (n > 0) {
					hit = pool.icbs[bucket][--n];
					pool.icbs[bucket][n] = nil;
				}
			}
			if (!hit && useDevPool) {
				bool l2Contended = false;
				hit = mvkDev->acquirePooledDrawICB(isMesh, bucket, l2Contended);
				contended = contended || l2Contended;
			}
		}
		if (hit) {
			mvkICBPoolStatNote(bucket, true, contended);
			return hit;
		}
	}
	MTLIndirectCommandBufferDescriptor* icbDesc = [MTLIndirectCommandBufferDescriptor new];	// temp retain
	icbDesc.commandTypes = types;
	// ⚠ TOTAL INHERIT is load-bearing (state audit earlier, edge case): with
	// these two YES and every macOS-26 inherit* flag defaulting true, the ICB's commands
	// cannot touch ANY encoder state, so executeCommandsInBuffer needs no post-execute
	// state invalidation anywhere. If you flip an inherit flag (or set
	// maxVertex/FragmentBufferBindCount to bake per-draw binds), you own adding that
	// invalidation at the execute site (MVKCmdDraw.mm, mvkEncode*DrawsICB) — and it must
	// be a forced pass restart, NOT a mirror reset: bindStateData value-compares against
	// the mirror, so a mid-encoder mirror reset claims Metal defaults the live encoder
	// does not hold and skips exactly the states the ICB just clobbered (profiling lesson,
	// internal architecture).
	icbDesc.inheritPipelineState = YES;
	icbDesc.inheritBuffers = YES;
	// Permit inherited pipelines with MTLBufferLayoutStrideDynamic
	// (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE). Confirmed 0 B command-size overhead
	// (720,896 B at N=1024 both ways, preserving kICBBytesPerCommand = 692).
	// Mesh ICBs have no vertex descriptor so the flag stays NO when isMesh == true.
	bool setDynStride = false;
	if (!isMesh && commandPool->getMetalFeatures().dynamicVertexStride && !mvkICBTestNoDynStrideFlag()) {
		if (@available(macOS 14.0, iOS 17.0, tvOS 17.0, visionOS 1.0, *)) {
			icbDesc.supportDynamicAttributeStride = YES;
			setDynStride = true;
		}
	}
	// Permit inherited graphics/mesh pipelines reaching OpRayQueryInitializeKHR to execute
	// on pooled ICBs. Confirmed
	// 0 B command-size overhead for both plain (720,896 B) and mesh (1,310,720 B) ICBs at N=1024.
	bool setRayTracing = false;
#if !MVK_TVOS
	if (commandPool->getMetalFeatures().accelerationStructures && !mvkICBTestNoRayTracingFlag()) {
		if (@available(macOS 13.0, iOS 16.0, visionOS 1.0, *)) {
			icbDesc.supportRayTracing = YES;
			setRayTracing = true;
		}
	}
#endif
	id<MTLIndirectCommandBuffer> icb = nil;
	@synchronized (getMTLDevice()) {
		icb = [getMTLDevice() newIndirectCommandBufferWithDescriptor: icbDesc
													 maxCommandCount: cap
															 options: MTLResourceStorageModePrivate];	// retained
		[icbDesc release];
	}
	if (icb && setDynStride) {
		_icbStatDynStride.fetch_add(1, std::memory_order_relaxed);
	}
	if (icb && setRayTracing) {
		_icbStatRayTracing.fetch_add(1, std::memory_order_relaxed);
	}
	mvkICBPoolStatNote(bucket, false, contended);
	return icb;
}

void MVKCommandEncodingPool::returnPooledICB(MVKPooledDrawICBs MVKCommandEncodingPool::* poolMember,
											 id<MTLIndirectCommandBuffer> icb,
											 bool isMesh) {
	if ( !icb ) { return; }
	uint32_t cap = (uint32_t)icb.size;
	uint64_t statPeriod;
	bool stats = mvkICBPoolStatsPeriod(statPeriod);
	if (mvkIsPowerOfTwo(cap)) {		// always true for ICBs the acquire above created
		uint32_t bucket = mvkPowerOfTwoExponent(cap);
		MVKDevice* mvkDev = getDevice();
		const bool useDevPool = mvkDev && !mvkICBTestDisableDevicePool() && (MVKDeviceDrawICBPool::slotCapForBucket(bucket, isMesh) > 0);
		if (useDevPool) { _usedDeviceDrawICBPool.store(true, std::memory_order_release); }
		if (useDevPool && MVKDeviceDrawICBPool::usesDirectDevicePool(bucket)) {
			if (mvkDev->returnPooledDrawICB(isMesh, bucket, icb)) {
				if (stats) { _icbStatRet.fetch_add(1, std::memory_order_relaxed); }
				return;
			}
		} else {
			{
				lock_guard<mutex> lock(_lock);
				assertLockHeld();
				MVKPooledDrawICBs& pool = this->*poolMember;
				uint8_t& n = pool.counts[bucket];
				if (n < MVKPooledDrawICBs::slotCapForBucket(bucket, isMesh)) {
					pool.icbs[bucket][n++] = icb;
					if (stats) { _icbStatRet.fetch_add(1, std::memory_order_relaxed); }
					return;
				}
			}
			if (useDevPool && mvkDev->returnPooledDrawICB(isMesh, bucket, icb)) {
				if (stats) { _icbStatRet.fetch_add(1, std::memory_order_relaxed); }
				return;
			}
		}
	}
	if (stats) { _icbStatDrop.fetch_add(1, std::memory_order_relaxed); }
	releaseMetalObject(icb);	// over the bucket cap: free the memory rather than pin it
}

id<MTLIndirectCommandBuffer> MVKCommandEncodingPool::acquireMeshDrawsICB(uint32_t cmdCount) {
	return acquirePooledICB(&MVKCommandEncodingPool::_meshDrawsICBs, cmdCount, MTLIndirectCommandTypeDrawMeshThreadgroups, true);
}

void MVKCommandEncodingPool::returnMeshDrawsICB(id<MTLIndirectCommandBuffer> icb) {
	returnPooledICB(&MVKCommandEncodingPool::_meshDrawsICBs, icb, true);
}

id<MTLIndirectCommandBuffer> MVKCommandEncodingPool::acquirePlainDrawsICB(uint32_t cmdCount) {
	return acquirePooledICB(&MVKCommandEncodingPool::_plainDrawsICBs, cmdCount,
							MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed, false);
}

void MVKCommandEncodingPool::returnPlainDrawsICB(id<MTLIndirectCommandBuffer> icb) {
	returnPooledICB(&MVKCommandEncodingPool::_plainDrawsICBs, icb, false);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed) {
	size_t idx = indexed ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawIndirectTessConvertBuffersComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(indexed, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type) {
	size_t idx = (type == MTLIndexTypeUInt16) ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawIndexedCopyIndexBufferComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(type, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyQueryPoolResultsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlCopyQueryPoolResultsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdCopyQueryPoolResultsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getAccumulateOcclusionQueryResultsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlAccumOcclusionQueryResultsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newAccumulateOcclusionQueryResultsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getConvertUint8IndicesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlConvertUint8IndicesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newConvertUint8IndicesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSGatherStripToListMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawGSGatherStripToListComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSGatherStripToListMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState(MTLIndexType type) {
	size_t idx = (type == MTLIndexTypeUInt16) ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawGSRestartSanitizeIndicesComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState(type, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSRestartScanMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawGSRestartScanComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSRestartScanMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSGatherRestartToListMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawGSGatherRestartToListComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSGatherRestartToListMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbBuildParamsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbBuildParamsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbBuildParamsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbStoreCountersMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbStoreCountersComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbStoreCountersMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSDynScanMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSDynScanComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSDynScanMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartBlockCountAndLocalWinComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartFusedDualSpineMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartFusedDualSpineComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartFusedDualSpineMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartModWinBlockMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartModWinBlockComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartModWinBlockMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartModWinSpineMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartModWinSpineComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartModWinSpineMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartModCountBlockMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartModCountBlockComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartModCountBlockMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartModSumSpineMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartModSumSpineComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartModSumSpineMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdGSRestartScatterMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlGSRestartScatterComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdGSRestartScatterMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSDynBlockScanMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSDynBlockScanComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSDynBlockScanMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSDynSpineMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSDynSpineComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSDynSpineMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSDynAddBlockOffsetsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSDynCompactMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSDynCompactComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSDynCompactMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbExpandIndicesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbExpandIndicesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbExpandIndicesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectByteCountConvertMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawIndirectByteCountConvertComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectByteCountConvertMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbByteCountBuildParamsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbByteCountBuildParamsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbByteCountBuildParamsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbIndirectBuildParamsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbIndirectBuildParamsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbIndirectBuildParamsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbGSIndirectBuildParamsMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbGSIndirectBuildParamsComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbGSIndirectBuildParamsMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdXfbRestartEmitIndicesMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlXfbRestartEmitIndicesComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdXfbRestartEmitIndicesMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(bool indexed) {
	size_t idx = indexed ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawIndirectGSConvertBuffersComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(indexed, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawIndirectGSGatherZeroDivisorComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState(_commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSCopyIndexBufferMTLComputePipelineState(MTLIndexType type) {
	size_t idx = (type == MTLIndexTypeUInt16) ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawGSCopyIndexBufferComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSCopyIndexBufferMTLComputePipelineState(type, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState(MTLIndexType type) {
	size_t idx = (type == MTLIndexTypeUInt16) ? 1u : 0u;
	return getOrCreateMetalArraySlot(&MVKCommandEncodingPool::_mtlDrawGSCopySanitizeIndexBufferComputePipelineState, idx, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState(type, _commandPool);
	});
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState() {
	return getOrCreateMetalSlot(&MVKCommandEncodingPool::_mtlDrawIndexedIndirectGSConvertBuffersRestartComputePipelineState, [&]() {
		return getDevice()->getCommandResourceFactory()->newCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState(_commandPool);
	});
}

// The convert-kernel PSOs are stateless, so they are cached per device rather than
// per command pool: an app with N pools would otherwise compile them N times.
id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdCopyAccelerationStructureHeaderMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdCopyAccelerationStructureHeaderMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdSerializeAccelerationStructureMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdSerializeAccelerationStructureMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdDeserializeAccelerationStructureMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdDeserializeAccelerationStructureMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(_commandPool);
}

id<MTLComputePipelineState> MVKCommandEncodingPool::getCmdTraceRaysConvertDispatchMTLComputePipelineState() {
	return _commandPool->getDevice()->getCmdTraceRaysConvertDispatchMTLComputePipelineState(_commandPool);
}

void MVKCommandEncodingPool::clear() {
	MVKDetachedEncodingPoolResources detached;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		detachAllResourcesLocked(detached);
	}
	destroyDetachedResources(detached);
	if (!mvkICBTestDisableDevicePool() && _usedDeviceDrawICBPool.exchange(false, std::memory_order_acq_rel)) {
		if (MVKDevice* mvkDev = getDevice()) { mvkDev->releaseFreeDrawICBs(); }
	}
}

void MVKCommandEncodingPool::releaseMemoryBearingResources() {
	MVKDetachedEncodingPoolResources detached;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		detachMemoryBearingResourcesLocked(detached);
	}
	destroyDetachedResources(detached);
	if (!mvkICBTestDisableDevicePool() && _usedDeviceDrawICBPool.exchange(false, std::memory_order_acq_rel)) {
		if (MVKDevice* mvkDev = getDevice()) { mvkDev->releaseFreeDrawICBs(); }
	}
}

// the members that hold MEMORY rather than compiled code. detachAllResourcesLocked calls this
// too, so the two lists cannot drift apart: a member is released here or there, never in neither.
void MVKCommandEncodingPool::detachMemoryBearingResourcesLocked(MVKDetachedEncodingPoolResources& out) {
	assertLockHeld();

	for (auto& pair : _transferImages) {
		if (pair.second) { out.images.push_back(pair.second); }
	}
	_transferImages.clear();

	for (auto& pair : _transferBuffers) {
		if (pair.second) { out.buffers.push_back(pair.second); }
	}
	_transferBuffers.clear();

	for (auto& pair : _transferBufferMemory) {
		if (pair.second) { out.memories.push_back(pair.second); }
	}
	_transferBufferMemory.clear();

	detachFreeDrawICBsLocked(out);
	out.trimBuffers = true;
}

void MVKCommandEncodingPool::releaseFreeDrawICBs() {
	MVKDetachedEncodingPoolResources detached;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		detachFreeDrawICBsLocked(detached);
	}
	destroyDetachedResources(detached);
	if (!mvkICBTestDisableDevicePool() && _usedDeviceDrawICBPool.exchange(false, std::memory_order_acq_rel)) {
		if (MVKDevice* mvkDev = getDevice()) { mvkDev->releaseFreeDrawICBs(); }
	}
}

void MVKCommandEncodingPool::trimUnusedBuffers() {
	_mtlBufferAllocator.trimUnused();
	_privateMtlBufferAllocator.trimUnused();
	_dedicatedMtlBufferAllocator.trimUnused();
}

void MVKCommandEncodingPool::detachFreeDrawICBsLocked(MVKDetachedEncodingPoolResources& out) {
	assertLockHeld();
	for (MVKPooledDrawICBs* pool : { &_meshDrawsICBs, &_plainDrawsICBs }) {
		for (uint32_t b = 0; b < MVKPooledDrawICBs::kBucketCount; b++) {
			for (uint32_t i = 0; i < pool->counts[b]; i++) {
				if (pool->icbs[b][i]) {
					out.metalObjects.push_back(pool->icbs[b][i]);
					pool->icbs[b][i] = nil;
				}
			}
			pool->counts[b] = 0;
		}
	}
}

void MVKCommandEncodingPool::destroyDetachedResources(MVKDetachedEncodingPoolResources& detached) {
	MVKDevice* mvkDev = getDevice();
	releaseMetalObjects(detached.metalObjects);

	if (mvkDev) {
		for (MVKImage* img : detached.images) { mvkDev->destroyImage(img, nullptr); }
		for (MVKBuffer* buff : detached.buffers) { mvkDev->destroyBuffer(buff, nullptr); }
		for (MVKDeviceMemory* mem : detached.memories) { mvkDev->freeMemory(mem, nullptr); }
	}
	detached.images.clear();
	detached.buffers.clear();
	detached.memories.clear();

	if (detached.trimBuffers) {
		detached.trimBuffers = false;
		trimUnusedBuffers();
	}
}

#pragma mark Construction

MVKCommandEncodingPool::MVKCommandEncodingPool(MVKCommandPool* commandPool) : _commandPool(commandPool),
    _mtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxMTLBufferSize, true),
    _privateMtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxMTLBufferSize, true, false, MTLStorageModePrivate),
    _dedicatedMtlBufferAllocator(commandPool->getDevice(), commandPool->getMetalFeatures().maxQueryBufferSize, true, true, MTLStorageModePrivate) {
}

MVKCommandEncodingPool::~MVKCommandEncodingPool() {
	MVKDetachedEncodingPoolResources detached;
	{
		lock_guard<mutex> lock(_lock);
		assertLockHeld();
		detachAllResourcesLocked(detached);
	}
	destroyDetachedResources(detached);
}

/** Detach all cached Metal components under _lock so callers release them outside _lock. */
void MVKCommandEncodingPool::detachAllResourcesLocked(MVKDetachedEncodingPoolResources& out) {
	assertLockHeld();
	auto queueRelease = [&](auto& objRef) {
		if (objRef) {
			out.metalObjects.push_back(objRef);
			objRef = nil;
		}
	};

    for (auto& pair : _cmdBlitImageMTLRenderPipelineStates) { queueRelease(pair.second); }
    _cmdBlitImageMTLRenderPipelineStates.clear();

    for (auto& pair : _cmdClearMTLRenderPipelineStates) { queueRelease(pair.second); }
    _cmdClearMTLRenderPipelineStates.clear();

    for (auto& pair : _cmdResolveDSMTLRenderPipelineStates) { queueRelease(pair.second); }
    _cmdResolveDSMTLRenderPipelineStates.clear();

    for (auto& pair : _mtlDepthStencilStates) { queueRelease(pair.second); }
    _mtlDepthStencilStates.clear();

	detachMemoryBearingResourcesLocked(out);	// transfer images, buffers, memory, free draw ICBs

    queueRelease(_cmdClearDepthAndStencilDepthStencilState);
    queueRelease(_cmdClearDepthOnlyDepthStencilState);
    queueRelease(_cmdClearStencilOnlyDepthStencilState);
    queueRelease(_cmdClearDefaultDepthStencilState);

    queueRelease(_mtlCopyBufferBytesComputePipelineState);
    queueRelease(_mtlCopyBufferWordsComputePipelineState);
    queueRelease(_mtlObsCopyWordsComputePipelineState);
    queueRelease(_mtlFillBufferComputePipelineState);

	queueRelease(_mtlDrawIndirectPopulateIndexesComputePipelineState);
	queueRelease(_mtlClampIndirectDrawCountComputePipelineState);

	queueRelease(_mtlEncodeMeshDrawsICBComputePipelineState);
	queueRelease(_mtlFinalizeMeshICBDualRangesComputePipelineState);
	queueRelease(_mtlEncodeDrawsICBComputePipelineState);
	queueRelease(_mtlEncodeDrawsIndexedICBComputePipelineState[0]);
	queueRelease(_mtlEncodeDrawsIndexedICBComputePipelineState[1]);

	for (uint32_t i = 0; i < kColorImageCount; i++) {
		queueRelease(_mtlClearColorImageComputePipelineState[i]);
		queueRelease(_mtlResolveColorImageComputePipelineState[i]);
	}

    queueRelease(_mtlDrawIndirectConvertBuffersComputePipelineState[0]);
    queueRelease(_mtlDrawIndirectConvertBuffersComputePipelineState[1]);

    queueRelease(_mtlDrawIndirectTessConvertBuffersComputePipelineState[0]);
    queueRelease(_mtlDrawIndirectTessConvertBuffersComputePipelineState[1]);

    queueRelease(_mtlDrawIndexedCopyIndexBufferComputePipelineState[0]);
    queueRelease(_mtlDrawIndexedCopyIndexBufferComputePipelineState[1]);

    queueRelease(_mtlCopyQueryPoolResultsComputePipelineState);
    queueRelease(_mtlAccumOcclusionQueryResultsComputePipelineState);
    queueRelease(_mtlConvertUint8IndicesComputePipelineState);
    queueRelease(_mtlDrawGSGatherStripToListComputePipelineState);

    for (uint32_t i = 0; i < 2; i++) {
        queueRelease(_mtlDrawGSRestartSanitizeIndicesComputePipelineState[i]);
    }

    queueRelease(_mtlDrawGSRestartScanComputePipelineState);
    queueRelease(_mtlDrawGSGatherRestartToListComputePipelineState);
    queueRelease(_mtlGSRestartBlockCountAndLocalWinComputePipelineState);
    queueRelease(_mtlGSRestartFusedDualSpineComputePipelineState);
    queueRelease(_mtlGSRestartModWinBlockComputePipelineState);
    queueRelease(_mtlGSRestartModWinSpineComputePipelineState);
    queueRelease(_mtlGSRestartModCountBlockComputePipelineState);
    queueRelease(_mtlGSRestartModSumSpineComputePipelineState);
    queueRelease(_mtlGSRestartScatterComputePipelineState);

    queueRelease(_mtlXfbBuildParamsComputePipelineState);
    queueRelease(_mtlXfbStoreCountersComputePipelineState);
    queueRelease(_mtlXfbGSDynScanComputePipelineState);
    queueRelease(_mtlXfbGSDynBlockScanComputePipelineState);
    queueRelease(_mtlXfbGSDynSpineComputePipelineState);
    queueRelease(_mtlXfbGSDynAddBlockOffsetsComputePipelineState);
    queueRelease(_mtlXfbGSDynCompactComputePipelineState);

    queueRelease(_mtlXfbExpandIndicesComputePipelineState);

    queueRelease(_mtlDrawIndirectByteCountConvertComputePipelineState);
    queueRelease(_mtlXfbByteCountBuildParamsComputePipelineState);
    queueRelease(_mtlXfbIndirectBuildParamsComputePipelineState);
    queueRelease(_mtlXfbGSIndirectBuildParamsComputePipelineState);
    queueRelease(_mtlXfbRestartEmitIndicesComputePipelineState);

    for (uint32_t i = 0; i < 2; i++) {
        queueRelease(_mtlDrawIndirectGSConvertBuffersComputePipelineState[i]);
        queueRelease(_mtlDrawGSCopyIndexBufferComputePipelineState[i]);
        queueRelease(_mtlDrawGSCopySanitizeIndexBufferComputePipelineState[i]);
    }
    queueRelease(_mtlDrawIndirectGSGatherZeroDivisorComputePipelineState);
    queueRelease(_mtlDrawIndexedIndirectGSConvertBuffersRestartComputePipelineState);
}

