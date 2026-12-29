/*
 * MVKMTLBufferAllocation.mm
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
#include "MVKMTLBufferAllocation.h"
#include "MVKTestKnobs.h"
#include <atomic>		// Emergency-region accounting counters
#include <cstdio>


#pragma mark -
#pragma mark MVKMTLBufferAllocation

MVKVulkanAPIObject* MVKMTLBufferAllocation::getVulkanAPIObject() { return _pool->getVulkanAPIObject(); };

void MVKMTLBufferAllocation::returnToPool() { _pool->returnAllocation(this); }


#pragma mark -
#pragma mark MVKMTLBufferAllocationPool

MVKMTLBufferAllocation* MVKMTLBufferAllocationPool::newObject() {
    // If we're at the end of the current MTLBuffer, add a new one. A refused allocation returns a
    // null object; acquireAllocationUnlocked() turns that into a null region for the caller.
    if (_nextOffset >= _mtlBufferLength) { if ( !addMTLBuffer() ) { return nullptr; } }

    // Extract and return the next allocation from the current buffer,
    // which is always the last one in the array, and advance the offset
    // of future allocation to beyond this allocation.
    NSUInteger offset = _nextOffset;
    _nextOffset += _allocationLength;
    return new MVKMTLBufferAllocation(this, _mtlBuffers.back().mtlBuffer, offset, _allocationLength, _mtlBuffers.size() - 1);
}

// Adds a new MTLBuffer to the buffer pool and resets the next offset to the start of it
// Test knobs (getenv-once; registered in tests; the getenv
// literal stays at the call site so static checks can inspect it — MVKFoundation.h).
//   MVK_ALLOC_TEST_FAIL_POOL_MTLBUFFER=1  every pool MTLBuffer allocation is refused, as under
//                                         memory pressure — the only way the branch below is
//                                         reachable per build (a run without pressure is exactly
//                                         when a live guard is also silent).
//   MVK_ALLOC_TEST_NO_NIL_GUARD=1         restore legacy behavior (push {nil, 0}, reset the
//                                         offset) so the gate can show the crash it prevents.
static bool mvkAllocTestFailPoolMTLBuffer() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { const char* s = getenv("MVK_ALLOC_TEST_FAIL_POOL_MTLBUFFER"); return mvkTestKnobOn(s); }();
	return on;
#else
	return false;
#endif
}
static bool mvkAllocTestNoNilGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { const char* s = getenv("MVK_ALLOC_TEST_NO_NIL_GUARD"); return mvkTestKnobOn(s); }();
	return on;
#else
	return false;
#endif
}

// Returns false, leaving the pool exactly as it was, when Metal refuses the allocation.
// Note: this previously pushed {nil, 0}, called makeResident(nil), and set _nextOffset = 0 —
// after which every later acquire dispensed a region of the nil buffer at a fresh offset,
// getContents() returned (void*)_offset (pointer arithmetic on nil, not a message send), and the
// pool was poisoned for the life of the VkCommandPool because nothing ever retried. The
// MVK_ALLOC_TEST_FAIL_POOL_MTLBUFFER knob makes this branch reachable during diagnostic testing.
bool MVKMTLBufferAllocationPool::addMTLBuffer() {
    MTLResourceOptions mbOpts = (_mtlStorageMode << MTLResourceStorageModeShift) | MTLResourceCPUCacheModeDefaultCache;
    id<MTLBuffer> mtlBuff = mvkAllocTestFailPoolMTLBuffer() ? nil : [getMTLDevice() newBufferWithLength: _mtlBufferLength options: mbOpts];
    if ( !mtlBuff && !mvkAllocTestNoNilGuard() ) {
        // Silent here on purpose: this runs under the pool's _lock on the thread-safe path, and a
        // blocking reportError under a lock violates the lock-I/O policy — static
        // call-graph inference does not reach this frame, so the rule is applied by hand. The
        // UNLOCKED caller, MVKMTLBufferAllocator::acquireMTLBufferRegion, reports the refusal.
        return false;
    }
    _mtlBuffers.push_back({ mtlBuff, 0 });
	getDevice()->makeResident(mtlBuff);
    _nextOffset = 0;
    return true;
}

MVKMTLBufferAllocation* MVKMTLBufferAllocationPool::acquireAllocationUnlocked() {
    MVKMTLBufferAllocation* ba = acquireObject();
    if ( !ba ) { return nullptr; }		// addMTLBuffer() refused; nothing was created or counted
#if !MVK_MACOS
    if (!_mtlBuffers[ba->_poolIndex].allocationCount++) {
        [ba->_mtlBuffer setPurgeableState: MTLPurgeableStateNonVolatile];
    }
#else
    _mtlBuffers[ba->_poolIndex].allocationCount++;
#endif
    return ba;
}

MVKMTLBufferAllocation* MVKMTLBufferAllocationPool::acquireAllocation() {
    if (_isThreadSafe) {
        std::lock_guard<std::mutex> lock(_lock);
        return acquireAllocationUnlocked();
    } else {
        return acquireAllocationUnlocked();
    }
}

// ⚠ . The emergency region is owned by the MVKMTLBufferAllocator, not by any pool, and it is
// SHARED — one object handed to every refused request in the process. It must never reach
// _mtlBuffers[] (its _poolIndex is UINT64_MAX, and the uint64_t allocationCount would
// underflow) and never reach the free list: acquireObject() would later dispense the one
// shared region as an ordinary allocation, and ~MVKObjectPool()'s clear() would destroy() an
// object this pool does not own. getTempMTLBuffer() already declines to register a completion
// handler for it; this early-out is the second line of defence, for any caller that calls
// returnToPool() directly.
void MVKMTLBufferAllocationPool::returnAllocationUnlocked(MVKMTLBufferAllocation* ba) {
    if (ba->_isEmergency) { return; }
#if !MVK_MACOS
    if (!--_mtlBuffers[ba->_poolIndex].allocationCount) {
        [ba->_mtlBuffer setPurgeableState: MTLPurgeableStateVolatile];
    }
#else
    --_mtlBuffers[ba->_poolIndex].allocationCount;
#endif
    returnObject(ba);
}

void MVKMTLBufferAllocationPool::returnAllocation(MVKMTLBufferAllocation* ba) {
    if (ba->_isEmergency) { return; }		// never take the lock for a region no pool owns
    if (_isThreadSafe) {
        std::lock_guard<std::mutex> lock(_lock);
        returnAllocationUnlocked(ba);
    } else {
        returnAllocationUnlocked(ba);
    }
}

MVKMTLBufferAllocationPool::MVKMTLBufferAllocationPool(MVKDevice* device, NSUInteger allocationLength, bool makeThreadSafe,
													   bool isDedicated, MTLStorageMode mtlStorageMode) :
	MVKObjectPool<MVKMTLBufferAllocation>(true),
	MVKDeviceTrackingMixin(device) {

    _allocationLength = allocationLength;
	_isThreadSafe = makeThreadSafe;
    _mtlBufferLength = _allocationLength * (isDedicated ? 1 : calcMTLBufferAllocationCount());
    _mtlStorageMode = mtlStorageMode;
    _nextOffset = _mtlBufferLength;     // Force a MTLBuffer to be added on first access
}

// Returns the number of regions to allocate per MTLBuffer, as determined from the allocation size.
uint32_t MVKMTLBufferAllocationPool::calcMTLBufferAllocationCount() {
    if (_allocationLength <= 256 ) { return 256; }
    if (_allocationLength <= (1 * KIBI) ) { return 128; }
    if (_allocationLength <= (4 * KIBI) ) { return 64; }
    if (_allocationLength <= (256 * KIBI) ) { return (512 * KIBI) / _allocationLength; }

    return 1;
}

void MVKMTLBufferAllocationPool::trimUnusedUnlocked(MVKSmallVector<id<MTLBuffer>, 8>& outBuffers) {
    if (_mtlBuffers.empty()) { return; }
    for (const auto& tracker : _mtlBuffers) {
        if (tracker.allocationCount != 0) { return; }
    }
    while (MVKMTLBufferAllocation* obj = nextObject()) { destroyObject(obj); }
    outBuffers.reserve(outBuffers.size() + _mtlBuffers.size());
    for (const auto& tracker : _mtlBuffers) {
        if (tracker.mtlBuffer) { outBuffers.push_back(tracker.mtlBuffer); }
    }
    _mtlBuffers.clear();
    _nextOffset = _mtlBufferLength;
}

void MVKMTLBufferAllocationPool::trimUnused() {
    MVKSmallVector<id<MTLBuffer>, 8> buffersToRelease;
    {
        if (_isThreadSafe) {
            std::lock_guard<std::mutex> lock(_lock);
            trimUnusedUnlocked(buffersToRelease);
        } else {
            trimUnusedUnlocked(buffersToRelease);
        }
    }
    MVKDevice* mvkDev = getDevice();
    for (id<MTLBuffer> buf : buffersToRelease) {
        mvkDev->releaseResidencyAllocation(buf);
    }
}

MVKMTLBufferAllocationPool::~MVKMTLBufferAllocationPool() {
    for (uint32_t bufferIndex = 0; bufferIndex < _mtlBuffers.size(); ++bufferIndex) {
		getDevice()->releaseResidencyAllocation(_mtlBuffers[bufferIndex].mtlBuffer);
    }
    _mtlBuffers.clear();
}


#pragma mark -
#pragma mark MVKMTLBufferAllocator

void MVKMTLBufferAllocator::trimUnused() {
    for (MVKMTLBufferAllocationPool* pool : _regionPools) {
        if (pool) { pool->trimUnused(); }
    }
}

MVKMTLBufferAllocation* MVKMTLBufferAllocator::acquireMTLBufferRegion(NSUInteger length) {
	MVKAssert(length <= _maxAllocationLength, "This MVKMTLBufferAllocator has been configured to dispense MVKMTLBufferRegions no larger than %lu bytes.", (unsigned long)_maxAllocationLength);

	// Can't allocate a segment smaller than the minimum MTLBuffer alignment.
	length = std::max<NSUInteger>(length, getMetalFeatures().mtlBufferAlignment);

    // Convert max length to the next power-of-two exponent to use as a lookup.
    // Note: mvkEnsurePowerOfTwo saturates rather than hanging, so p2Exp can reach 63
    // while _regionPools holds maxP2Exp+1 entries (37 / 19 / 17 per allocator; see allocator
    // header). The MVKAssert above is a no-op in Release; this bound is the one that holds.
    NSUInteger p2Exp = mvkPowerOfTwoExponent(length);
    if (p2Exp >= _regionPools.size()) {
        reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "A %lu-byte temporary buffer exceeds this allocator's %lu-byte maximum region.", (unsigned long)length, (unsigned long)_maxAllocationLength);
        return nullptr;
    }
    MVKMTLBufferAllocation* region = _regionPools[p2Exp]->acquireAllocation();
    if ( !region ) {
        // The pool refused (Metal would not allocate its MTLBuffer) and left itself untouched.
        // Reported here, outside every lock (blocking emitters must not run under a lock).
        // The region below is immutable after construction, so
        // serving it needs no lock of its own.
        //
        // serve the emergency region rather than a null object when the request FITS IN IT.
        // Gating the serve on the request LENGTH is what makes every CPU writer provably in
        // bounds with no caller edit at all — copyToTempMTLBufferAllocation()'s memcpy, the
        // push-constant and query-copy paths and the rest each write at most `length` bytes, and
        // `length <= _emergencyRegionLength` is the precondition of the serve. The ~77 unguarded
        // consumers of getTempMTLBuffer() then write somewhere real, and the encoder reports the
        // failure through the command buffer instead of faulting inside one of them.
        // ⚠ The contents are SHARED and are garbage from the app's point of view. That is sound
        // only because the submission is latched VK_ERROR_OUT_OF_DEVICE_MEMORY and its in-pass
        // work is skipped (MVKCommandEncoder::noteEncodingOutOfMemory).
        if (_emergencyAlloc && length <= _emergencyRegionLength) {
            reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate a %lu-byte temporary-buffer region: Metal refused the pool's MTLBuffer. Serving the %lu-byte emergency region; this submission will fail with VK_ERROR_OUT_OF_DEVICE_MEMORY.", (unsigned long)length, (unsigned long)_emergencyRegionLength);
            return _emergencyAlloc;
        }
        reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate a %lu-byte temporary-buffer region: Metal refused the pool's MTLBuffer.", (unsigned long)length);
    }
    return region;
}

// Test knob (getenv-once; registered in tests; the getenv
// literal stays at the call site so the knob gates can harvest it — MVKFoundation.h).
//   MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION=1 the emergency region's own allocation is refused, so
// the driver must fall back to the nullptr +
//                                           report path and NOT to an untested third one. It is
//                                           also what keeps this new allocation site's
// nil guard load-bearing.
static bool mvkAllocTestFailEmergencyRegion() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { const char* s = getenv("MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION"); return mvkTestKnobOn(s); }();
	return on;
#else
	return false;
#endif
}

// Test knob (getenv-once; registered in tests).
//  MVK_EMERGENCY_REGION_TEST_PER_POOL=1  : restore PER-POOL ownership of the emergency regions
//                                         on the same binary — the device creates none and each
//                                         MVKMTLBufferAllocator allocates its own, exactly as
//                                         for diagnostic A/B comparison on the same binary.
bool mvkEmergencyRegionTestPerPool() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { const char* s = getenv("MVK_EMERGENCY_REGION_TEST_PER_POOL"); return mvkTestKnobOn(s); }();
	return on;
#else
	return false;
#endif
}

#pragma mark -
#pragma mark Emergency regions

// the COST accounting. Two relaxed atomics — nothing reads them across a synchronisation
// edge, and they exist to be summed, not to order anything.
//
// ⚠ THEY MOVE WHETHER OR NOT THE OBSERVATION KNOB IS ARMED. Only the LINE is gated. An accounting
// channel that exists only while it is being watched cannot describe the shipped configuration,
// and this repo has already paid for that shape once ("no effect AND no evidence = the
// instrument"). The cost of an unarmed run is two relaxed adds per VkDevice.
static std::atomic<uint64_t> _mvkEmergencyRegionLive{0};
static std::atomic<uint64_t> _mvkEmergencyRegionLiveBytes{0};

// MVK_DEBUG_EMERGENCY_REGION_STATS=1 logs one ERSTAT line per create/destroy on stderr.
// It is a read-only diagnostic counter and does not alter driver behavior, matching its
// MVK_DEBUG_*_STATS siblings.
static bool mvkEmergencyRegionStatsOn() {
	static const bool on = [] { const char* s = getenv("MVK_DEBUG_EMERGENCY_REGION_STATS"); return mvkTestKnobOn(s); }();
	return on;
}

// the two STATE fields, captured by the caller before the region can be torn down.
//
// ⚠ THE ASYMMETRY WITH THE COUNTERS ABOVE IS DELIBERATE, AND IT IS THE OPPOSITE ASYMMETRY. The two
// atomics move whether or not the observation knob is armed, because an accounting channel that
// exists only while it is watched cannot describe the shipped configuration. These two do NOT:
// containsAllocation: and setPurgeableState: are SYNCHRONOUS Metal round trips, a different cost
// class from a relaxed add, and nothing consumes them except the ERSTAT line, which only prints
// while the knob is armed. Do not "make them consistent" with the counters in either direction --
// it is the same rule (pay only for what the channel needs) landing on opposite answers because
// the two costs differ by orders of magnitude.
//
// The sentinels below can never appear in output: the note prints only under the same knob that
// makes this function do any work, so an unarmed run computes 3/0 and prints nothing.
static void mvkEmergencyRegionState(MVKDevice* device, id<MTLBuffer> mtlBuff,
									uint32_t* pRes, uint32_t* pPurge) {
	*pRes = 3; *pPurge = 0;			// "not observed" -- unreachable in any printed line
	if ( !mvkEmergencyRegionStatsOn() ) { return; }
	*pRes = device->residencyStateOf(mtlBuff);
	// MTLResource.h:302-307 -- setPurgeableState: "Synchronously set the purgeability state of a
	// resource and return what the prior (or current) state is", and MTLPurgeableStateKeepCurrent
	// "The purgeability state is not changed". So this is a pure query returning the live
	// state; on a correct build that is MTLPurgeableStateNonVolatile == 2.
	*pPurge = (uint32_t)[mtlBuff setPurgeableState: MTLPurgeableStateKeepCurrent];
}

static void mvkEmergencyRegionNote(bool isCreate, uint32_t role, bool ownedByPool, NSUInteger length,
								   uint32_t res, uint32_t purge) {
	uint64_t n, b;
	if (isCreate) {
		n = _mvkEmergencyRegionLive.fetch_add(1, std::memory_order_relaxed) + 1;
		b = _mvkEmergencyRegionLiveBytes.fetch_add(length, std::memory_order_relaxed) + length;
	} else {
		n = _mvkEmergencyRegionLive.fetch_sub(1, std::memory_order_relaxed) - 1;
		b = _mvkEmergencyRegionLiveBytes.fetch_sub(length, std::memory_order_relaxed) - length;
	}
	if (mvkEmergencyRegionStatsOn()) {
		fprintf(stderr, "ERSTAT %s role=%u owner=%s bytes=%llu live=%llu liveBytes=%llu res=%u purge=%u\n",
				isCreate ? "create" : "destroy", role, ownedByPool ? "pool" : "device",
				(unsigned long long)length, (unsigned long long)n, (unsigned long long)b, res, purge);
		fflush(stderr);
	}
}

// The storage mode a role's region must carry. The private and dedicated allocators both ask for
// MTLStorageModePrivate and both still get their OWN region — see the enum's comment in
// MVKDevice.h for why collapsing them would be a behaviour change rather than a tidy-up.
static MTLStorageMode mvkEmergencyRegionStorageMode(uint32_t role) {
	return (role == kMVKEmergencyRegionRoleShared) ? MTLStorageModeShared : MTLStorageModePrivate;
}

// The inverse: which role an allocator with these construction parameters borrows.
static uint32_t mvkEmergencyRegionRole(bool isDedicated, MTLStorageMode mtlStorageMode) {
	if (isDedicated) { return kMVKEmergencyRegionRoleDedicated; }
	return (mtlStorageMode == MTLStorageModePrivate) ? kMVKEmergencyRegionRolePrivate
													 : kMVKEmergencyRegionRoleShared;
}

// THE ONE ALLOCATION SITE, used by both owners. Keeping it single is not style: it is what makes
// MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION reach the hoisted allocation with no second call path to
// arm, and what keeps the Metal factory nil-guard invariant looking at one MTLDevice buffer allocation
// here instead of two. (⚠ That harness's site count is TEXTUAL over the driver trees, so the
// literal token must never appear in a comment — its own header says so, and this comment is
// worded around it.)
static id<MTLBuffer> mvkNewEmergencyRegion(MVKDevice* device, uint32_t role, MTLStorageMode mtlStorageMode,
										   bool ownedByPool, NSUInteger length) {
	if (mvkAllocTestFailEmergencyRegion()) { return nil; }
	MTLResourceOptions embOpts = (mtlStorageMode << MTLResourceStorageModeShift) | MTLResourceCPUCacheModeDefaultCache;
	id<MTLBuffer> mtlBuff = [device->getPhysicalDevice()->getMTLDevice() newBufferWithLength: length options: embOpts];	// retained
	if (mtlBuff) {
		device->makeResident(mtlBuff);
		// It never flows through acquireAllocationUnlocked()'s first-acquire branch, so it never
		// gets that branch's setPurgeableState: — do it once, here.
		[mtlBuff setPurgeableState: MTLPurgeableStateNonVolatile];
		// read the state AFTER both calls, so the line describes what the region ended up in.
		uint32_t res, purge;
		mvkEmergencyRegionState(device, mtlBuff, &res, &purge);
		mvkEmergencyRegionNote(true, role, ownedByPool, length, res, purge);
	}
	return mtlBuff;
}

static void mvkReleaseEmergencyRegion(MVKDevice* device, id<MTLBuffer> mtlBuff, uint32_t role, bool ownedByPool, NSUInteger length) {
	if ( !mtlBuff ) { return; }
	// read the state BEFORE the teardown, so a region that fell OUT of the residency set or
	// was made volatile during the device's life is visible on its own destroy line. Reading it
	// after removeResidency would report the teardown's own effect and assert nothing.
	uint32_t res, purge;
	mvkEmergencyRegionState(device, mtlBuff, &res, &purge);
	device->removeResidency(mtlBuff);
	[mtlBuff release];
	mvkEmergencyRegionNote(false, role, ownedByPool, length, res, purge);
}

void mvkCreateDeviceEmergencyRegions(MVKDevice* device, id<MTLBuffer>* pBuffers, NSUInteger* pLength) {
	*pLength = 0;
	for (uint32_t role = 0; role < kMVKEmergencyRegionRoleCount; role++) { pBuffers[role] = nil; }
	// The diagnostic: the device owns nothing and every allocator allocates its own, which is
	// the shape. Returning length 0 is what makes the allocators take that path.
	if (mvkEmergencyRegionTestPerPool()) { return; }
	NSUInteger length = std::max<NSUInteger>(kMVKEmergencyRegionLength,
											 device->getPhysicalDevice()->getMetalFeatures()->mtlBufferAlignment);
	for (uint32_t role = 0; role < kMVKEmergencyRegionRoleCount; role++) {
		pBuffers[role] = mvkNewEmergencyRegion(device, role, mvkEmergencyRegionStorageMode(role), false, length);
	}
	*pLength = length;
}

void mvkDestroyDeviceEmergencyRegions(MVKDevice* device, id<MTLBuffer>* pBuffers, NSUInteger length) {
	for (uint32_t role = 0; role < kMVKEmergencyRegionRoleCount; role++) {
		mvkReleaseEmergencyRegion(device, pBuffers[role], role, false, length);
		pBuffers[role] = nil;
	}
}

MVKMTLBufferAllocator::MVKMTLBufferAllocator(MVKDevice* device, NSUInteger maxRegionLength, bool makeThreadSafe, bool isDedicated, MTLStorageMode mtlStorageMode) : MVKBaseDeviceObject(device) {
	_maxAllocationLength = std::max<NSUInteger>(maxRegionLength, getMetalFeatures().mtlBufferAlignment);
	_isThreadSafe = makeThreadSafe;

    // Convert max length to the next power-of-two exponent
    NSUInteger maxP2Exp = mvkPowerOfTwoExponent(_maxAllocationLength);

    // Populate the array of region pools to cover the maximum region size
    _regionPools.reserve(maxP2Exp + 1);
    NSUInteger allocLen = 1;
    for (uint32_t p2Exp = 0; p2Exp <= maxP2Exp; p2Exp++) {
        _regionPools.push_back(new MVKMTLBufferAllocationPool(device, allocLen, makeThreadSafe, isDedicated, mtlStorageMode));
        allocLen <<= 1;
    }

    // the emergency region, in the allocator's OWN storage mode so the private/dedicated
    // allocators get private regions and the shared one gets a region whose getContents() works.
    // the MTLBuffer is BORROWED from the device, which created one per role at
    // vkCreateDevice, so N command pools cost one region set instead of N. Nothing else about the
    // region moves — same length, same storage mode, same residency, same non-volatile marking,
    // same serve predicate, same report.
    _emergencyRegionLength = std::max<NSUInteger>(kMVKEmergencyRegionLength, getMetalFeatures().mtlBufferAlignment);
    uint32_t role = mvkEmergencyRegionRole(isDedicated, mtlStorageMode);
    _emergencyOwnRole = role;
    // ⚠ TWO CASES STILL ALLOCATE HERE, and BOTH are deliberate.
    //   1. MVK_EMERGENCY_REGION_TEST_PER_POOL — the single-binary diagnostic, under which the
    //      device creates nothing and its getEmergencyRegionLength() is 0.
    //   2. A storage mode the role table does not carry. Today no such allocator is constructed
    //      (MVKCommandEncodingPool builds exactly Shared / Private / dedicated-Private), but the
    //      constructor is public and takes an arbitrary MTLStorageMode: silently handing such an
    //      allocator a Shared region when it asked for Managed would break "the region is in the
    //      allocator's OWN storage mode", which the getContents() half of the serve depends on.
    // Both routes go through the SAME mvkNewEmergencyRegion(), so MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION
    // reaches every one of them and there is still exactly one MTLDevice buffer allocation site.
    //
    // ⚠ A NIL DEVICE REGION IS NOT A REASON TO ALLOCATE ONE HERE. If the device asked for its
    // three and Metal refused one, the honest answer is the report-then-refuse path, not a
    // per-pool retry that would quietly restore the very cost removed — under memory pressure,
    // which is when this matters, that retry is also the least likely to succeed.
    bool roleMismatch = (mtlStorageMode != mvkEmergencyRegionStorageMode(role));
    id<MTLBuffer> embMTLBuff = nil;
    if (roleMismatch || getDevice()->getEmergencyRegionLength() == 0) {
        _ownedEmergencyMTLBuffer = mvkNewEmergencyRegion(getDevice(), role, mtlStorageMode, true, _emergencyRegionLength);
        embMTLBuff = _ownedEmergencyMTLBuffer;
    } else {
        embMTLBuff = getDevice()->getEmergencyMTLBuffer(role);	// may be nil: Metal or the test knob refused it
    }
    if (embMTLBuff) {
        // ⚠ _pool is a REAL pool, deliberately NOT nullptr. MVKMTLBufferAllocation::
        // getVulkanAPIObject() dereferences _pool, and MVKBaseObject::reportMessage() calls that
        // on any object handed to it — so a nullptr sentinel would arm a second null dereference
        // inside the very reporting path this fix exists to reach. It must be one of THIS
        // allocator's pools even when the MTLBuffer is the device's, which is why _emergencyAlloc
        // stays per-allocator while the buffer does not.
        _emergencyAlloc = new MVKMTLBufferAllocation(_regionPools[0], embMTLBuff, 0,
                                                    _emergencyRegionLength, UINT64_MAX, true);
    }
}

MVKMTLBufferAllocator::~MVKMTLBufferAllocator() {
    mvkDestroyContainerContents(_regionPools);
    // torn down AFTER the pools. (⚠ THIS ORDER DOES NOT MAKE A LATE COMPLETION HANDLER SAFE,
    // and an earlier revision of this comment claimed it did. A handler that still named the region
    // would call returnToPool() -> _pool->returnAllocation(this), and _emergencyAlloc->_pool IS
    // _regionPools[0] — the pool this order destroys FIRST. So neither order is safe, and the whole
    // safety argument rests on MVKCommandEncoder::getTempMTLBuffer never registering a handler for
    // an emergency allocation. Keep the order anyway: it is the one that is right if returnToPool()
    // ever stops going through the pool.)
    delete _emergencyAlloc;
    _emergencyAlloc = nullptr;
    // ONLY a region this allocator allocated itself. The device's regions outlive every
    // command pool by construction and are released in ~MVKDevice; releasing one here would leave
    // the surviving pools holding an MVKMTLBufferAllocation over freed memory — a use-after-free
    // that the shape made impossible only because no two allocators ever shared a buffer.
    // The role is recomputed rather than stored: _ownedEmergencyMTLBuffer is non-nil only on the
    // two paths above, and both know it, but the accounting must name the same role either way.
    mvkReleaseEmergencyRegion(getDevice(), _ownedEmergencyMTLBuffer, _emergencyOwnRole, true, _emergencyRegionLength);
    _ownedEmergencyMTLBuffer = nil;
}

