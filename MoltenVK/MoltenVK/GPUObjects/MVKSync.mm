/*
 * MVKSync.mm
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
#include "MVKSync.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "MVKTestKnobs.h"
#include <unistd.h>
#include <pthread.h>
#include <mach/mach_time.h>
#include <cstdio>
#include <cstring>

using namespace std;


#pragma mark -
#pragma mark Fence-sitter registration instruments

// The three knobs below exist because the fence-sitter bookkeeping has NO other observable.
// MVKDevice::removeSemaphore() is mvkRemoveFirstOccurance() — a silent no-op when the entry is
// absent — and every fence in one wait registers the SAME &fenceSitter->_blocker pointer, so a
// blanket teardown removes the real entries plus harmless no-ops and _awaitingSemaphores still
// returns to its pre-wait size. Wait RESULTS are therefore identical either way; only the
// registration COUNT and the post-wait registry SIZE can tell the shapes apart.
// All three are read once (getenv, not MVKConfig — MVKConfig is not populated on all paths
// in external loaders) and are off in every unarmed process.

// MVK_SYNC_TEST_OBS_SITTERS=1 makes mvkWaitForFences() emit one greppable record per SLOW-PATH
// wait, on stderr (the barrier stats/RSTAT idiom: it survives MVK_CONFIG_LOG_LEVEL=1 and lands in a
// runtime log):
//
//     SITTERS pid=<n> fences=<n> pre=<n> post=<n> added=<n>
//
// pre/post bracket the whole wait, so `added` (how many fences genuinely registered) and the
// registry balance (post == pre) are in the SAME record — the "how many pended" denominator is
// not visible if the record is emitted from addSitter() instead. The instrument for both gates.
static bool mvkSyncObsSitters() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool obs = [] {
		const char* s = getenv("MVK_SYNC_TEST_OBS_SITTERS");
		return mvkTestKnobOn(s);
	}();
	return obs;
#else
	return false;
#endif
}

static bool mvkSyncAddSitterAlwaysTrue() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool always = [] {
		const char* s = getenv("MVK_SYNC_TEST_ADDSITTER_ALWAYS_TRUE");
		return mvkTestKnobOn(s);
	}();
	return always;
#else
	return false;
#endif
}

static bool mvkSyncGatedUnhook() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool gated = [] {
		const char* s = getenv("MVK_SYNC_TEST_GATED_UNHOOK");
		return mvkTestKnobOn(s);
	}();
	return gated;
#else
	return false;
#endif
}


#pragma mark -
#pragma mark MVKSemaphoreImpl

bool MVKSemaphoreImpl::release() {
	lock_guard<mutex> lock(_lock);
    if (isClear()) { return true; }

    // Either decrement the reservation counter, or clear it altogether
    if (_shouldWaitAll) {
		if (_reservationCount > 0) { _reservationCount--; }
    } else {
        _reservationCount = 0;
    }
    // If all reservations have been released, unblock all waiting threads
    if ( isClear() ) { _blocker.notify_all(); }
    return isClear();
}

void MVKSemaphoreImpl::releaseAll() {
	lock_guard<mutex> lock(_lock);
	_isReleasedAll = true;
	_reservationCount = 0;
	_blocker.notify_all();
}

void MVKSemaphoreImpl::reserve() {
	lock_guard<mutex> lock(_lock);
	if (!_isReleasedAll) { _reservationCount++; }
}

bool MVKSemaphoreImpl::isReserved() {
	lock_guard<mutex> lock(_lock);
	return !isClear();
}

uint32_t MVKSemaphoreImpl::getReservationCount() {
	lock_guard<mutex> lock(_lock);
	return _reservationCount;
}

bool MVKSemaphoreImpl::wait(uint64_t timeout, bool reserveAgain) {
	unique_lock<mutex> lock(_lock);
	MVKUniqueLockCapability lockCap(lock, _lock);

	bool isDone = false;
	if (timeout == 0) {
		isDone = isClear();
	} else if (timeout == UINT64_MAX) {
		while (!isClear()) { _blocker.wait(lock); }
		isDone = true;
	} else {
		// Limit timeout to avoid overflow since wait_until() adds to steady_clock::now().
		uint64_t nanoTimeout = min(timeout, kMVKUndefinedLargeUInt64);
		auto deadline = chrono::steady_clock::now() + chrono::nanoseconds(nanoTimeout);
		while (!isClear()) {
			if (_blocker.wait_until(lock, deadline) == cv_status::timeout) { break; }
		}
		isDone = isClear();
	}

	if (reserveAgain && !_isReleasedAll) { _reservationCount++; }
	return isDone;
}

MVKSemaphoreImpl::~MVKSemaphoreImpl() {
    // Acquire the lock to ensure proper ordering.
    lock_guard<mutex> lock(_lock);
}


#pragma mark -
#pragma mark Long-CB attribution: the Metal event signal ring

// Armed by MVK_PRESENT_OBS_FILE, the same key as the present-obs records and the encoder journal.
// Read here with its own getenv rather than through mvkEncoderJournalArmed(), so this file keeps
// its two-header include set — pulling MVKCommandBuffer.h into MVKSync.mm for one bool would drag
// the whole command hierarchy in behind it. Both are process-lifetime constants of the same var.
static const char* mvkJournalObsPath() {
	static const char* path = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return path;
}
static bool mvkJournalSignalRingArmed() {
	static const bool cbThresholdPositive = [] {
		const char* s = getenv("MVK_LONG_CB_MS");
		if ( !s || !*s ) { return true; }
		char* end = nullptr;
		double v = strtod(s, &end);
		return (end != s && v >= 0.0) ? (v > 0.0) : true;
	}();
	return mvkJournalObsPath() != nullptr && cbThresholdPositive;
}

// Y records: how long each Metal compile blocked its caller (see MVKMetalCompiler::compile).
// Threshold in ms, MVK_COMPILE_OBS_MS, default 1.0 — 0 records every compile.
static double mvkCompileObsThresholdMs() {
	static const double ms = [] {
		const char* s = getenv("MVK_COMPILE_OBS_MS");
		if ( !s || !*s ) { return 1.0; }
		double v = strtod(s, nullptr);
		return v >= 0.0 ? v : 1.0;
	}();
	return ms;
}

// A fixed ring, overwritten oldest-first. The X record's lookup runs in the long command
// buffer's COMPLETED handler, so the ring has to reach back from there to the wait's encode —
// for a 2 s monster plus queueing that is seconds of the process's timeline-and-event signal
// traffic, whose rate in real workloads is not measured. 4096 entries (160 KB static) is sized to make
// eviction across that window unlikely; the reader is told the oldest surviving timestamp so
// that if it does happen it reads as "unknown", never as "nothing signalled it" (session review
// earlier: at 256 an evicted early signal inverted the verdict). Locked so that arming costs
// the signal paths one uncontended mutex; unarmed it costs the leading branch only.
static constexpr size_t kMVKJournalSignalRingSize = 4096;
struct MVKJournalSignal {
	const void* mtlEvent = nullptr;
	uint64_t value = 0;
	uint64_t ms = 0;
	const void* mtlCmdBuff = nullptr;
	char src = '?';
};
static MVKJournalSignal _mvkJournalSignalRing[kMVKJournalSignalRingSize];
static size_t _mvkJournalSignalNext = 0;
static uint64_t _mvkJournalSignalTotal = 0;		// ever recorded; min(total, size) entries are live
static std::mutex _mvkJournalSignalLock;

void mvkJournalRecordSignal(const void* mtlEvent, uint64_t value, char src, const void* mtlCmdBuff) {
	if ( !mvkJournalSignalRingArmed() || !mtlEvent ) { return; }
	uint64_t ms = mvkGetRuntimeNanoseconds() / 1000000ull;	// runtime clock — see the note in MVKQueue.mm's X record
	lock_guard<mutex> lock(_mvkJournalSignalLock);
	_mvkJournalSignalRing[_mvkJournalSignalNext] = { mtlEvent, value, ms, mtlCmdBuff, src };
	_mvkJournalSignalNext = (_mvkJournalSignalNext + 1) % kMVKJournalSignalRingSize;
	_mvkJournalSignalTotal++;
}

bool mvkJournalFindSignal(const void* mtlEvent, uint64_t value, uint64_t* outMs, char* outSrc, const void** outMTLCmdBuff, uint64_t* outRingOldestMs) {
	if (outRingOldestMs) { *outRingOldestMs = 0; }
	if ( !mvkJournalSignalRingArmed() || !mtlEvent ) { return false; }
	lock_guard<mutex> lock(_mvkJournalSignalLock);
	size_t live = (size_t)std::min<uint64_t>(_mvkJournalSignalTotal, kMVKJournalSignalRingSize);
	if (outRingOldestMs && live) {
		size_t oldest = (_mvkJournalSignalTotal >= kMVKJournalSignalRingSize) ? _mvkJournalSignalNext : 0;
		*outRingOldestMs = _mvkJournalSignalRing[oldest].ms;
	}
	// Walk newest-first and keep overwriting on every match, so the scan ends on the OLDEST
	// entry that satisfies the wait: values only rise, so that is the signal the GPU actually
	// unblocked on, and its timestamp is the "when was this wait satisfied" the record reports.
	bool found = false;
	for (size_t i = 0; i < live; i++) {
		const MVKJournalSignal& e = _mvkJournalSignalRing[(_mvkJournalSignalNext + kMVKJournalSignalRingSize - 1 - i) % kMVKJournalSignalRingSize];
		if (e.mtlEvent != mtlEvent || e.value < value) { continue; }
		if (outMs) { *outMs = e.ms; }
		if (outSrc) { *outSrc = e.src; }
		if (outMTLCmdBuff) { *outMTLCmdBuff = e.mtlCmdBuff; }
		found = true;
	}
	return found;
}


#pragma mark -
#pragma mark Presenting-thread accounting (T records)

// Record prefix is 'F' (frame accounting). 'T' was the obvious choice and is ALREADY TAKEN by the
// contents-set/transaction probe in MVKSwapchain.mm — the test suite caught the collision as two
// "malformed T line" failures. Used prefixes: C D H L M N P PT Q R S T V W X X.d X.e X.f X.fs X.r X.w Y db.
// Per-thread, so no lock and no contention: the presenting thread reads only its own buckets.
// `frameStartNs` is the previous present ON THIS THREAD, which is what makes frame_ms the gap the
// P records show rather than a global frame time — Some applications present from more than one thread.
//
// ⚠ And that is exactly why the per-thread fields cannot attribute a multi-threaded frame: the gameplay
// swapchain is presented by a 14-thread round-robin pool, so one thread's frame_ms spans ~14 real
// frames while its acct_ms counts one thread. The GLOBAL
// counters below fix that: every accounted call also adds to a process-wide cumulative bucket
// (one relaxed atomic add per blocking call — tens to hundreds per frame, nothing measurable),
// and every F record prints the cumulative values. Differencing g_* between two consecutive
// presents of the SAME swapchain (`sc=`, joined by the analyzer) yields all threads' blocking
// inside that one frame — "accumulate globally, reset on the gameplay swapchain's present",
// realised as a delta so no per-swapchain state, lock, or lifetime hook is needed.
// Diagnostic hook restoring contested shared-cache-line global ldadd
// in MVKApiScope instead of per-thread alignas(128) MVKApiThreadSlot records.
static bool mvkSyncTestApiScopeGlobalLdadd() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_SYNC_TEST_APISCOPE_GLOBAL_LDADD");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static const mach_timebase_info_data_t& mvkApiTimebase() {
	static const mach_timebase_info_data_t tb = [] {
		mach_timebase_info_data_t info = { 1, 1 };
		mach_timebase_info(&info);
		if (info.denom == 0) { info.numer = 1; info.denom = 1; }
		return info;
	}();
	return tb;
}

static inline double mvkApiTicksToMs(uint64_t ticks, const mach_timebase_info_data_t& tb) {
	return ((double)ticks * (double)tb.numer) / ((double)tb.denom * 1.0e6);
}

std::atomic<int8_t> _mvkApiAcctArmedState{-1};

namespace {
	// Per-thread 128B-aligned slot (one Apple Silicon cache line per writer) eliminating cross-core
	// ldadd contention on hot polling entry points (e.g. 14-thread vkWaitForFences timeout=0).
	// Slots are never freed while the dylib is loaded; retired threads flip `active` to false so
	// future short-lived threads reclaim inactive slots without losing monotonic cumTicks/cumCalls.
	struct alignas(128) MVKApiThreadSlot {
		uint64_t frameTicks[kMVKApiBucketCount];
		uint32_t frameCalls = 0;
		uint64_t frameStartNs = 0;

		std::atomic<uint64_t> cumTicks[kMVKApiBucketCount];
		std::atomic<uint64_t> cumCalls{0};

		std::atomic<bool> active{false};
		MVKApiThreadSlot* next = nullptr;

		MVKApiThreadSlot() {
			for (int i = 0; i < kMVKApiBucketCount; i++) {
				frameTicks[i] = 0;
				cumTicks[i].store(0, std::memory_order_relaxed);
			}
		}
	};

	static std::atomic<MVKApiThreadSlot*> _mvkApiSlotHead{nullptr};

	static MVKApiThreadSlot* mvkAcquireApiThreadSlot() {
		MVKApiThreadSlot* cur = _mvkApiSlotHead.load(std::memory_order_acquire);
		while (cur) {
			bool expected = false;
			if (!cur->active.load(std::memory_order_relaxed) &&
			    cur->active.compare_exchange_strong(expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
				// Reset only the per-thread presenting-frame window; cumTicks/cumCalls stay monotonic.
				for (int i = 0; i < kMVKApiBucketCount; i++) { cur->frameTicks[i] = 0; }
				cur->frameCalls = 0;
				cur->frameStartNs = 0;
				return cur;
			}
			cur = cur->next;
		}
		auto* slot = new MVKApiThreadSlot();
		slot->active.store(true, std::memory_order_relaxed);
		MVKApiThreadSlot* head = _mvkApiSlotHead.load(std::memory_order_relaxed);
		do {
			slot->next = head;
		} while (!_mvkApiSlotHead.compare_exchange_weak(head, slot, std::memory_order_release, std::memory_order_relaxed));
		return slot;
	}

	// Store slot pointer and retired flag in trivial POD thread_local scalars so any
	// blocking Vulkan call made from another thread_local / pthread_key destructor after
	// _mvkApiSlotGuard is destroyed never accesses a destroyed C++ object ([basic.life]).
	static thread_local MVKApiThreadSlot* _mvkApiSlot = nullptr;
	static thread_local bool _mvkApiSlotRetired = false;

	struct MVKApiThreadSlotTeardown {
		~MVKApiThreadSlotTeardown() {
			_mvkApiSlotRetired = true;
			if (_mvkApiSlot) {
				_mvkApiSlot->active.store(false, std::memory_order_release);
				_mvkApiSlot = nullptr;
			}
		}
	};
}
static thread_local MVKApiThreadSlotTeardown _mvkApiSlotGuard;

static inline MVKApiThreadSlot* mvkGetCurrentThreadApiSlot() {
	MVKApiThreadSlot* s = _mvkApiSlot;
	if (__builtin_expect(!s, 0)) {
		if (_mvkApiSlotRetired) { return nullptr; }
		(void)&_mvkApiSlotGuard; // ODR-use ensures TLS destructor is registered on this thread.
		s = mvkAcquireApiThreadSlot();
		_mvkApiSlot = s;
	}
	return s;
}
// Shared global counters — touched ONLY under MVK_SYNC_TEST_APISCOPE_GLOBAL_LDADD=1 or after
// _mvkApiSlotGuard has been destroyed during thread teardown.
static std::atomic<uint64_t> _mvkApiAcctGlobalTicks[kMVKApiBucketCount];
static std::atomic<uint64_t> _mvkApiAcctGlobalCalls{0};

bool mvkApiAccountArmed() {
	int8_t st = _mvkApiAcctArmedState.load(std::memory_order_relaxed);
	if (__builtin_expect(st < 0, 0)) {
		st = (mvkJournalObsPath() != nullptr) ? 1 : 0;
		_mvkApiAcctArmedState.store(st, std::memory_order_relaxed);
	}
	return st != 0;
}

static inline void mvkApiAccountTicks(MVKApiBucket bucket, uint64_t ticks) {
	if (bucket >= kMVKApiBucketCount) { return; }
	MVKApiThreadSlot* slot = mvkGetCurrentThreadApiSlot();
	if (__builtin_expect(!slot, 0)) {
		_mvkApiAcctGlobalTicks[bucket].fetch_add(ticks, std::memory_order_relaxed);
		_mvkApiAcctGlobalCalls.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	slot->frameTicks[bucket] += ticks;
	slot->frameCalls++;
	if (__builtin_expect(mvkSyncTestApiScopeGlobalLdadd(), 0)) {
		_mvkApiAcctGlobalTicks[bucket].fetch_add(ticks, std::memory_order_relaxed);
		_mvkApiAcctGlobalCalls.fetch_add(1, std::memory_order_relaxed);
	} else {
		uint64_t prevTicks = slot->cumTicks[bucket].load(std::memory_order_relaxed);
		slot->cumTicks[bucket].store(prevTicks + ticks, std::memory_order_relaxed);
		uint64_t prevCalls = slot->cumCalls.load(std::memory_order_relaxed);
		slot->cumCalls.store(prevCalls + 1ull, std::memory_order_relaxed);
	}
}

void mvkApiAccount(MVKApiBucket bucket, uint64_t ns) {
	if (bucket >= kMVKApiBucketCount) { return; }
	const auto& tb = mvkApiTimebase();
	uint64_t ticks = (tb.numer == tb.denom) ? ns : (uint64_t)(((__uint128_t)ns * tb.denom) / tb.numer);
	mvkApiAccountTicks(bucket, ticks);
}

uint64_t mvkApiScopeBeginSlow(MVKApiBucket bucket) {
	(void)bucket;
	if (!mvkApiAccountArmed()) { return 0; }
	uint64_t ticks = mach_absolute_time();
	return ticks ? ticks : 1ull;
}

void mvkApiScopeEndSlow(MVKApiBucket bucket, uint64_t startTicks) {
	uint64_t endTicks = mach_absolute_time();
	uint64_t dt = (endTicks >= startTicks) ? (endTicks - startTicks) : 0ull;
	mvkApiAccountTicks(bucket, dt);
}

void mvkApiAccountEmitPresent(const void* swapchain) {
	const char* obsPath = mvkJournalObsPath();
	if ( !obsPath ) { return; }
	_mvkApiAcctArmedState.store(1, std::memory_order_relaxed);
	MVKApiThreadSlot* a = mvkGetCurrentThreadApiSlot();
	const auto& tb = mvkApiTimebase();
	uint64_t nowNs = mvkGetRuntimeNanoseconds();
	// A record is emitted on EVERY present, including a thread's first: the global-delta chain of
	// a swapchain must not have a hole wherever a pool thread presents for the first time. On a
	// first present frame_ms is 0 (no previous present on this thread to measure from — a reader
	// skips it for per-thread purposes) while the buckets are real blocking since thread start.
	double frameMs = (a && a->frameStartNs) ? (double)(nowNs - a->frameStartNs) / 1.0e6 : 0.0;
	double acct[kMVKApiBucketCount];
	double acctMs = 0;
	uint64_t gTicks[kMVKApiBucketCount] = {};
	uint64_t gCalls = 0;
	size_t gSlots = 0;
	if (!mvkSyncTestApiScopeGlobalLdadd()) {
		for (MVKApiThreadSlot* s = _mvkApiSlotHead.load(std::memory_order_acquire); s != nullptr; s = s->next) {
			gSlots++;
			for (int i = 0; i < kMVKApiBucketCount; i++) {
				gTicks[i] += s->cumTicks[i].load(std::memory_order_relaxed);
			}
			gCalls += s->cumCalls.load(std::memory_order_relaxed);
		}
	}
	for (int i = 0; i < kMVKApiBucketCount; i++) {
		gTicks[i] += _mvkApiAcctGlobalTicks[i].load(std::memory_order_relaxed);
	}
	gCalls += _mvkApiAcctGlobalCalls.load(std::memory_order_relaxed);
	double glob[kMVKApiBucketCount];
	for (int i = 0; i < kMVKApiBucketCount; i++) {
		acct[i] = a ? mvkApiTicksToMs(a->frameTicks[i], tb) : 0.0;
		acctMs += acct[i];
		glob[i] = mvkApiTicksToMs(gTicks[i], tb);
	}
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
	// Field order matters to nobody but the gate's strstr() keys; the v1 fields keep their
	// names and meaning, the v2 fields (sc, tns, g_*) are appended so old readers ignore them.
	mvkAppendPresentObsFmt(obsPath,
						   "F t=%llu tid=%llu frame_ms=%.2f acct_ms=%.2f submit=%.2f present=%.2f "
						   "acquire=%.2f wait=%.2f query=%.2f alloc=%.2f pipe=%.2f calls=%u "
						   "sc=%p tns=%llu g_submit=%.2f g_present=%.2f g_acquire=%.2f g_wait=%.2f "
						   "g_query=%.2f g_alloc=%.2f g_pipe=%.2f g_calls=%llu g_slots=%zu\n",
						   (unsigned long long)(nowNs / 1000000ull), (unsigned long long)tid,
						   frameMs, acctMs, acct[kMVKApiSubmit], acct[kMVKApiPresent],
						   acct[kMVKApiAcquire], acct[kMVKApiWait], acct[kMVKApiQuery],
						   acct[kMVKApiAlloc], acct[kMVKApiPipeline], a ? a->frameCalls : 0u,
						   swapchain, (unsigned long long)nowNs,
						   glob[kMVKApiSubmit], glob[kMVKApiPresent], glob[kMVKApiAcquire], glob[kMVKApiWait],
						   glob[kMVKApiQuery], glob[kMVKApiAlloc], glob[kMVKApiPipeline],
						   (unsigned long long)gCalls, gSlots);
	if (a) {
		for (int i = 0; i < kMVKApiBucketCount; i++) { a->frameTicks[i] = 0; }
		a->frameCalls = 0;
		a->frameStartNs = nowNs;
	}
}


#pragma mark -
#pragma mark MVKSemaphoreSingleQueue

void MVKSemaphoreSingleQueue::encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	// Metal will handle all synchronization for us automatically
}

void MVKSemaphoreSingleQueue::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	// Metal will handle all synchronization for us automatically
}

uint64_t MVKSemaphoreSingleQueue::deferSignal() {
	return 0;
}

void MVKSemaphoreSingleQueue::encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	encodeSignal(mtlCmdBuff, 0);
}

MVKSemaphoreSingleQueue::MVKSemaphoreSingleQueue(MVKDevice* device,
                                                 const VkSemaphoreCreateInfo* pCreateInfo,
                                                 const VkExportMetalObjectCreateInfoEXT* pExportInfo,
                                                 const VkImportMetalSharedEventInfoEXT* pImportInfo) : MVKSemaphore(device, pCreateInfo) {
	MVKAssert(device && device->getTotalQueueCount() <= 1, "MVKSemaphoreSingleQueue requires <= 1 total device queue (got %u).", device ? device->getTotalQueueCount() : 0u);
	if ((pImportInfo && pImportInfo->mtlSharedEvent) || (pExportInfo && pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT)) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateEvent(): MTLSharedEvent is not available with VkSemaphores that use implicit synchronization."));
	}
}

MVKSemaphoreSingleQueue::~MVKSemaphoreSingleQueue() = default;


#pragma mark -
#pragma mark MVKSemaphoreMTLEvent

// diagnostic hook restoring encode-time binary MTLEvent value allocation.
static bool mvkSyncTestLazyBinaryEventValue() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SYNC_TEST_LAZY_BINARY_EVENT_VALUE")); }();
	return on;
#else
	return false;
#endif
}

uint64_t MVKSemaphoreMTLEvent::reserveSignalToken() {
	if (mvkSyncTestLazyBinaryEventValue()) { return 0; }
	uint64_t cur = _tokenState.load(std::memory_order_relaxed);
	for (;;) {
		uint64_t tok = cur >> 1;
		uint64_t nextTok = (cur & 1ull) ? (tok + 1) : tok;
		uint64_t next = (nextTok << 1) | 1ull;
		if (_tokenState.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
			return nextTok;
		}
	}
}

uint64_t MVKSemaphoreMTLEvent::reserveWaitToken() {
	if (mvkSyncTestLazyBinaryEventValue()) { return 0; }
	uint64_t cur = _tokenState.load(std::memory_order_relaxed);
	for (;;) {
		uint64_t tok = cur >> 1;
		uint64_t next = ((tok + 1) << 1) | 0ull;
		if (_tokenState.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
			return tok;
		}
	}
}

void MVKSemaphoreMTLEvent::encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) {
	if (mtlCmdBuff) {
		uint64_t tok = value ? value : (mvkSyncTestLazyBinaryEventValue() ? _mtlEventValue++ : reserveWaitToken());
		[mtlCmdBuff encodeWaitForEvent: _mtlEvent value: tok];
	}
}

void MVKSemaphoreMTLEvent::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) {
	if (mtlCmdBuff) {
		uint64_t tok = value ? value : (mvkSyncTestLazyBinaryEventValue() ? _mtlEventValue.load() : reserveSignalToken());
		[mtlCmdBuff encodeSignalEvent: _mtlEvent value: tok];
		mvkJournalRecordSignal((__bridge const void*)_mtlEvent, tok, 'G', (__bridge const void*)mtlCmdBuff);
	}
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
void MVKSemaphoreMTLEvent::encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		if (mtl4Queue) {
			uint64_t tok = value ? value : (mvkSyncTestLazyBinaryEventValue() ? _mtlEventValue++ : reserveWaitToken());
			[mtl4Queue waitForEvent: _mtlEvent value: tok];
		}
	}
}

void MVKSemaphoreMTLEvent::encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		if (mtl4Queue) {
			uint64_t tok = value ? value : (mvkSyncTestLazyBinaryEventValue() ? _mtlEventValue.load() : reserveSignalToken());
			[mtl4Queue signalEvent: _mtlEvent value: tok];
			mvkJournalRecordSignal((__bridge const void*)_mtlEvent, tok, 'G', (__bridge const void*)mtl4Queue);
		}
	}
}
#endif

uint64_t MVKSemaphoreMTLEvent::deferSignal() {
	return mvkSyncTestLazyBinaryEventValue() ? _mtlEventValue.load() : reserveSignalToken();
}

void MVKSemaphoreMTLEvent::encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t deferToken) {
	[mtlCmdBuff encodeSignalEvent: _mtlEvent value: deferToken];
	// The swapchain's acquire path arrives here (MVKPresentableSwapchainImage::acquireAndSignal-
	// WhenAvailable), so this is where "the acquire semaphore was signalled" enters the record.
	// A nil command buffer encodes nothing and is not a signal, so it is not recorded.
	if (mtlCmdBuff) { mvkJournalRecordSignal((__bridge const void*)_mtlEvent, deferToken, 'G', (__bridge const void*)mtlCmdBuff); }
}

MVKSemaphoreJournalInfo MVKSemaphoreMTLEvent::getJournalInfo(uint64_t value) {
	// encodeWait() waits on the PRE-increment value, so report _mtlEventValue / reserved token.
	MVKSemaphoreJournalInfo info;
	info.mtlEvent = (__bridge const void*)_mtlEvent;
	info.value = mvkSyncTestLazyBinaryEventValue()
		? _mtlEventValue.load()
		: (value ? value : (_tokenState.load(std::memory_order_acquire) >> 1));
	info.kind = 'B';
	info.encodesWait = true;
	if ([_mtlEvent conformsToProtocol: @protocol(MTLSharedEvent)]) {	// imported/exported only; newEvent is plain
		info.sharedEvent = true;
		info.signaledValue = ((id<MTLSharedEvent>)_mtlEvent).signaledValue;
	}
	return info;
}

MVKSemaphoreMTLEvent::MVKSemaphoreMTLEvent(MVKDevice* device,
										   const VkSemaphoreCreateInfo* pCreateInfo,
										   const VkExportMetalObjectCreateInfoEXT* pExportInfo,
										   const VkImportMetalSharedEventInfoEXT* pImportInfo) : MVKSemaphore(device, pCreateInfo) {
	uint64_t initVal = 1;
	// In order of preference, import a MTLSharedEvent,
	// create a MTLSharedEvent, or create a MTLEvent.
	if (pImportInfo && pImportInfo->mtlSharedEvent) {
		_mtlEvent = [pImportInfo->mtlSharedEvent retain];		// retained
		initVal = pImportInfo->mtlSharedEvent.signaledValue + 1;
	} else if (pExportInfo && pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT) {
		_mtlEvent = [getMTLDevice() newSharedEvent];	//retained
		initVal = ((id<MTLSharedEvent>)_mtlEvent).signaledValue + 1;
	} else {
		_mtlEvent = [getMTLDevice() newEvent];			//retained
		initVal = 1;
	}
	_mtlEventValue = initVal;
	_tokenState.store(initVal << 1, std::memory_order_release);
}

MVKSemaphoreMTLEvent::~MVKSemaphoreMTLEvent() {
    [_mtlEvent release];
}


#pragma mark -
#pragma mark MVKSemaphoreEmulated

void MVKSemaphoreEmulated::encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	if ( !mtlCmdBuff ) {
		_device->addSemaphore(&_blocker);
		_blocker.wait(UINT64_MAX, true);
		_device->removeSemaphore(&_blocker);
	}
}

void MVKSemaphoreEmulated::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	if ( !mtlCmdBuff ) {
		_blocker.release();
		// No Metal event exists here, so the semaphore itself keys the ring — the same key
		// getJournalInfo() reports, which is what lets an X.w 'M' line find its release.
		mvkJournalRecordSignal(this, 1, 'H', nullptr);
	}
}

MVKSemaphoreJournalInfo MVKSemaphoreEmulated::getJournalInfo(uint64_t) {
	MVKSemaphoreJournalInfo info;
	info.mtlEvent = this;
	info.value = 1;
	info.kind = 'M';
	info.encodesWait = true;
	return info;
}

uint64_t MVKSemaphoreEmulated::deferSignal() {
	return 0;
}

void MVKSemaphoreEmulated::encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) {
	encodeSignal(mtlCmdBuff, 0);
}

MVKSemaphoreEmulated::MVKSemaphoreEmulated(MVKDevice* device,
										   const VkSemaphoreCreateInfo* pCreateInfo,
										   const VkExportMetalObjectCreateInfoEXT* pExportInfo,
										   const VkImportMetalSharedEventInfoEXT* pImportInfo) :
	MVKSemaphore(device, pCreateInfo),
	_blocker(false, 1) {

	if ((pImportInfo && pImportInfo->mtlSharedEvent) || (pExportInfo && pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT)) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateEvent(): MTLSharedEvent is not available with VkSemaphores that use CPU emulation."));
	}
}


#pragma mark -
#pragma mark MVKTimelineSemaphoreMTLEvent

// Diagnostic hook skipping host-signal residency flushes.
bool mvkResidencyTestSkipHostSignalFlush() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RESIDENCY_TEST_SKIP_HOST_SIGNAL_FLUSH");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkSyncTestLegacyEventEncode() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_SYNC_TEST_LEGACY_EVENT_ENCODE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// Nil mtlCmdBuff will do nothing.
void MVKTimelineSemaphoreMTLEvent::encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) {
	[mtlCmdBuff encodeWaitForEvent: _mtlEvent value: value];
}

// Nil mtlCmdBuff will do nothing.
void MVKTimelineSemaphoreMTLEvent::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) {
	[mtlCmdBuff encodeSignalEvent: _mtlEvent value: value];
	if (mtlCmdBuff) { mvkJournalRecordSignal((__bridge const void*)_mtlEvent, value, 'G', (__bridge const void*)mtlCmdBuff); }
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
void MVKTimelineSemaphoreMTLEvent::encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		if (mtl4Queue) { [mtl4Queue waitForEvent: _mtlEvent value: value]; }
	}
}

void MVKTimelineSemaphoreMTLEvent::encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		if (mtl4Queue) {
			[mtl4Queue signalEvent: _mtlEvent value: value];
			mvkJournalRecordSignal((__bridge const void*)_mtlEvent, value, 'G', (__bridge const void*)mtl4Queue);
		}
	}
}
#endif

void MVKTimelineSemaphoreMTLEvent::signal(const VkSemaphoreSignalInfo* pSignalInfo) {
	if (!_device->shouldSkipHostSignalFlush()) { _device->flushResidencySet(); }
	_mtlEvent.signaledValue = pSignalInfo->value;
	// vkSignalSemaphore: the host-side producer an X.w line names when the GPU sat idle waiting
	// for it. This is the signal whose lateness the monster instrument exists to measure.
	mvkJournalRecordSignal((__bridge const void*)_mtlEvent, pSignalInfo->value, 'H', nullptr);
}

MVKSemaphoreJournalInfo MVKTimelineSemaphoreMTLEvent::getJournalInfo(uint64_t value) {
	MVKSemaphoreJournalInfo info;
	info.mtlEvent = (__bridge const void*)_mtlEvent;
	info.value = value;
	info.signaledValue = _mtlEvent.signaledValue;
	info.kind = 'T';
	info.sharedEvent = true;
	info.encodesWait = true;
	return info;
}

bool MVKTimelineSemaphoreMTLEvent::registerWait(MVKFenceSitter* sitter, const VkSemaphoreWaitInfo* pWaitInfo, uint32_t index) {
	const uint64_t waitVal = pWaitInfo->pValues[index];
	if (_mtlEvent.signaledValue >= waitVal) { return true; }
	lock_guard<mutex> lock(_lock);
	if (_mtlEvent.signaledValue >= waitVal) { return true; }
	bool firstForSitter = true;
	for (const auto& entry : _waitEntries) {
		if (entry.sitter == sitter) {
			if (entry.waitValue == waitVal) { return false; }
			firstForSitter = false;
		}
	}
	sitter->await();
	auto token = std::make_shared<WaitToken>(sitter);
	_waitEntries.push_back({ sitter, waitVal, token });
	if (firstForSitter) {
		_device->addSemaphore(&sitter->_blocker);
	}
	[_mtlEvent notifyListener: sitter->getMTLSharedEventListener()
					  atValue: waitVal
						block: ^(id<MTLSharedEvent>, uint64_t) {
		lock_guard<mutex> tokLock(token->lock);
		if (token->alive && token->sitter) {
			token->sitter->signaled();
			token->alive = false;
		}
	}];
	return false;
}

void MVKTimelineSemaphoreMTLEvent::unregisterWait(MVKFenceSitter* sitter) {
	MVKSmallVector<std::shared_ptr<WaitToken>, 4> cancelled;
	{
		lock_guard<mutex> lock(_lock);
		size_t writeIdx = 0;
		for (size_t i = 0; i < _waitEntries.size(); i++) {
			if (_waitEntries[i].sitter == sitter) {
				cancelled.push_back(std::move(_waitEntries[i].token));
			} else {
				if (writeIdx != i) { _waitEntries[writeIdx] = std::move(_waitEntries[i]); }
				writeIdx++;
			}
		}
		if (writeIdx != _waitEntries.size()) {
			_waitEntries.resize(writeIdx);
		}
		if (!cancelled.empty()) {
			_device->removeSemaphore(&sitter->_blocker);
		}
	}
	for (auto& token : cancelled) {
		lock_guard<mutex> tokLock(token->lock);
		token->alive = false;
		token->sitter = nullptr;
	}
}

MVKTimelineSemaphoreMTLEvent::MVKTimelineSemaphoreMTLEvent(MVKDevice* device,
														   const VkSemaphoreCreateInfo* pCreateInfo,
														   const VkSemaphoreTypeCreateInfo* pTypeCreateInfo,
														   const VkExportMetalObjectCreateInfoEXT* pExportInfo,
														   const VkImportMetalSharedEventInfoEXT* pImportInfo) : MVKTimelineSemaphore(device, pCreateInfo) {

	// Import or create a Metal event
	_mtlEvent = (pImportInfo && pImportInfo->mtlSharedEvent
				 ? [pImportInfo->mtlSharedEvent retain]
				 : [getMTLDevice() newSharedEvent]);	//retained

	if (pTypeCreateInfo) {
		_mtlEvent.signaledValue = pTypeCreateInfo->initialValue;
	}
}

MVKTimelineSemaphoreMTLEvent::~MVKTimelineSemaphoreMTLEvent() {
	MVKSmallVector<std::shared_ptr<WaitToken>, 4> leftover;
	{
		lock_guard<mutex> lock(_lock);
		for (auto& entry : _waitEntries) {
			leftover.push_back(std::move(entry.token));
		}
		_waitEntries.clear();
	}
	for (auto& token : leftover) {
		lock_guard<mutex> tokLock(token->lock);
		token->alive = false;
		token->sitter = nullptr;
	}
    [_mtlEvent release];
}


#pragma mark -
#pragma mark MVKFence

// diagnostic hook restoring legacy WAIT-ANY lost wakeup in mvkWaitForFences.
static bool mvkSyncTestLegacyWaitAnySitter() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_SYNC_TEST_LEGACY_WAIT_ANY_SITTER");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

bool MVKFence::addSitter(MVKFenceSitter* fenceSitter, bool* outAlreadySignaled) {
	lock_guard<mutex> lock(_lock);

	// We only care about unsignaled fences. If already signaled,
	// don't add myself to the sitter, report already-signaled to WAIT-ANY callers, and return.
	if (_isSignaled.load(std::memory_order_relaxed)) {
		if (outAlreadySignaled) { *outAlreadySignaled = true; }
		return mvkSyncAddSitterAlwaysTrue();
	}

	// Ensure each fence only added once to each fence sitter
	auto addRslt = _fenceSitters.insert(fenceSitter);	// pair with second element true if was added
	if (addRslt.second) {
		// await() MUST precede addSemaphore() so a concurrent markLost() calling releaseAll()
		// cannot race ahead of reserve() (though _isReleasedAll also makes releaseAll() sticky).
		fenceSitter->await();
		_device->addSemaphore(&fenceSitter->_blocker);
	}
	return addRslt.second || mvkSyncAddSitterAlwaysTrue();
}

// The device unhook here is deliberately unconditional, and must stay that way: signal()
// and reset() clear _fenceSitters, so for a sitter that WAS registered the erase below
// legitimately finds nothing, while the device still holds a pointer to that sitter's
// stack-allocated blocker. Gating the unhook on the erase succeeding leaks that pointer
// and a later device-loss broadcast then walks freed stack memory. Callers decide whether
// to call this at all, by tracking what addSitter() actually registered.
void MVKFence::removeSitter(MVKFenceSitter* fenceSitter) {
	lock_guard<mutex> lock(_lock);

	// Gate-only: tests the forbidden wait-registration shape.
	if (mvkSyncGatedUnhook()) {
		if (_fenceSitters.erase(fenceSitter)) { _device->removeSemaphore(&fenceSitter->_blocker); }
		return;
	}

	_device->removeSemaphore(&fenceSitter->_blocker);
	_fenceSitters.erase(fenceSitter);
}

void MVKFence::signal() {
	lock_guard<mutex> lock(_lock);

	if (_isSignaled.load(std::memory_order_relaxed)) { return; }	// Only signal once
	_isSignaled.store(true, std::memory_order_release);

	// Notify all the fence sitters, and clear them from this instance.
    for (auto& fs : _fenceSitters) {
        fs->signaled();
    }
	_fenceSitters.clear();
}

void MVKFence::reset() {
	lock_guard<mutex> lock(_lock);

	_isSignaled.store(false, std::memory_order_release);
	_fenceSitters.clear();
}

bool MVKFence::getIsSignaled() {
	return _isSignaled.load(std::memory_order_acquire);
}


#pragma mark -
#pragma mark MVKFenceSitter

MTLSharedEventListener* MVKFenceSitter::getMTLSharedEventListener() {
	// TODO: Use dispatch queue from device?
	if (!_listener) { _listener = [MTLSharedEventListener new]; }
	return _listener;
}


#pragma mark -
#pragma mark MVKEventNative

// Odd == set / Even == reset.
bool MVKEventNative::isSet() { return (_mtlEvent.signaledValue & 1ull) != 0; }

void MVKEventNative::signal(bool status) {
	if (status && !_skipHostSignalFlush) { _device->flushResidencySet(); }
	if (_legacyEventEncode) {
		if (isSet() != status) {
			_mtlEvent.signaledValue += 1;
			// vkSetEvent/vkResetEvent — the other host-side producer a mid-CB X.w wait can name.
			mvkJournalRecordSignal((__bridge const void*)_mtlEvent, _mtlEvent.signaledValue, 'H', nullptr);
		}
		return;
	}
	uint64_t signalVal = 0;
	{
		lock_guard<MVKUnfairLock> lock(_lock);
		const bool extShared = _isExternallyShared.load(std::memory_order_acquire);
		if (extShared) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _targetValue) { _targetValue = sv; }
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (((_targetValue & 1ull) != 0) != status) { _targetValue += 1; }
			if (sv < _targetValue) {
				signalVal = _targetValue;
				_mtlEvent.signaledValue = signalVal;
				_knownSignaledValue = signalVal;
			}
		} else if (((_targetValue & 1ull) != 0) != status) {
			_targetValue += 1;
			signalVal = _targetValue;
			_mtlEvent.signaledValue = signalVal;
			_knownSignaledValue = signalVal;
		} else if (_knownSignaledValue < _targetValue) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (sv > _targetValue) { _targetValue = sv; }
			if (sv < _targetValue) {
				signalVal = _targetValue;
				_mtlEvent.signaledValue = signalVal;
				_knownSignaledValue = signalVal;
			}
		}
	}
	if (signalVal) {
		// vkSetEvent/vkResetEvent — the other host-side producer a mid-CB X.w wait can name.
		mvkJournalRecordSignal((__bridge const void*)_mtlEvent, signalVal, 'H', nullptr);
	}
}

void MVKEventNative::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, bool status) {
	if (!mtlCmdBuff) { return; }
	if (_legacyEventEncode) {
		if (isSet() != status) {
			[mtlCmdBuff encodeSignalEvent: _mtlEvent value: _mtlEvent.signaledValue + 1];
			mvkJournalRecordSignal((__bridge const void*)_mtlEvent, _mtlEvent.signaledValue + 1, 'G', (__bridge const void*)mtlCmdBuff);
		}
		return;
	}
	uint64_t signalVal = 0;
	{
		lock_guard<MVKUnfairLock> lock(_lock);
		const bool extShared = _isExternallyShared.load(std::memory_order_acquire);
		if (extShared) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _targetValue) { _targetValue = sv; }
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (((_targetValue & 1ull) != 0) != status) {
				_targetValue += 1;
				signalVal = _targetValue;
			} else if (sv < _targetValue) {
				signalVal = _targetValue;
			}
		} else if (((_targetValue & 1ull) != 0) != status) {
			_targetValue += 1;
			signalVal = _targetValue;
		} else if (_knownSignaledValue < _targetValue) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (sv > _targetValue) { _targetValue = sv; }
			if (sv < _targetValue) {
				signalVal = _targetValue;
			}
		}
	}
	if (signalVal) {
		[mtlCmdBuff encodeSignalEvent: _mtlEvent value: signalVal];
		mvkJournalRecordSignal((__bridge const void*)_mtlEvent, signalVal, 'G', (__bridge const void*)mtlCmdBuff);
	}
}

void MVKEventNative::encodeWait(id<MTLCommandBuffer> mtlCmdBuff) {
	if (!mtlCmdBuff) { return; }
	if (_legacyEventEncode) {
		if ( !isSet() ) {
			[mtlCmdBuff encodeWaitForEvent: _mtlEvent value: _mtlEvent.signaledValue + 1];
		}
		return;
	}
	uint64_t waitVal = 0;
	{
		lock_guard<MVKUnfairLock> lock(_lock);
		const bool extShared = _isExternallyShared.load(std::memory_order_acquire);
		if (extShared) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _targetValue) { _targetValue = sv; }
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			uint64_t candidate = (_targetValue & 1ull) ? _targetValue : (_targetValue + 1ull);
			if (sv < candidate) {
				waitVal = candidate;
			}
		} else if ((_targetValue & 1ull) == 0) {
			waitVal = _targetValue + 1ull;
		} else if (_knownSignaledValue < _targetValue) {
			uint64_t sv = _mtlEvent.signaledValue;
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (sv > _targetValue) { _targetValue = sv; }
			uint64_t candidate = (_targetValue & 1ull) ? _targetValue : (_targetValue + 1ull);
			if (sv < candidate) {
				waitVal = candidate;
			}
		}
	}
	if (waitVal) {
		[mtlCmdBuff encodeWaitForEvent: _mtlEvent value: waitVal];
	}
}

MVKSemaphoreJournalInfo MVKEventNative::getJournalInfo() {
	if (_legacyEventEncode) {
		// An already-set event encodes no wait: report the value encodeWait() would use, but say so.
		// One read of signaledValue so value/signaledValue/encodesWait describe the same instant.
		uint64_t sv = _mtlEvent.signaledValue;
		MVKSemaphoreJournalInfo info;
		info.mtlEvent = (__bridge const void*)_mtlEvent;
		info.value = sv + 1;
		info.signaledValue = sv;
		info.kind = 'E';
		info.sharedEvent = true;
		info.encodesWait = !(sv & 1);	// odd == set (isSet())
		return info;
	}
	uint64_t sv = 0;
	uint64_t candidate = 0;
	{
		lock_guard<MVKUnfairLock> lock(_lock);
		const bool extShared = _isExternallyShared.load(std::memory_order_acquire);
		if (extShared || _knownSignaledValue < _targetValue) {
			sv = _mtlEvent.signaledValue;
			if (sv > _knownSignaledValue) { _knownSignaledValue = sv; }
			if (sv > _targetValue) { _targetValue = sv; }
		} else {
			sv = _knownSignaledValue;
		}
		candidate = (_targetValue & 1ull) ? _targetValue : (_targetValue + 1ull);
	}
	MVKSemaphoreJournalInfo info;
	info.mtlEvent = (__bridge const void*)_mtlEvent;
	info.value = candidate;
	info.signaledValue = sv;
	info.kind = 'E';
	info.sharedEvent = true;
	info.encodesWait = (sv < candidate);
	return info;
}

MVKEventNative::MVKEventNative(MVKDevice* device,
							   const VkEventCreateInfo* pCreateInfo,
							   const VkExportMetalObjectCreateInfoEXT* pExportInfo,
							   const VkImportMetalSharedEventInfoEXT* pImportInfo) :
	MVKEvent(device, pCreateInfo, pExportInfo, pImportInfo) {

	_legacyEventEncode = mvkSyncTestLegacyEventEncode();
	_skipHostSignalFlush = mvkResidencyTestSkipHostSignalFlush();
	const bool hasImport = (pImportInfo && pImportInfo->mtlSharedEvent);
	const bool hasExport = (pExportInfo && pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT);
	_isExternallyShared.store(hasImport || hasExport, std::memory_order_relaxed);

	// Import or create a Metal event
	_mtlEvent = (hasImport
				 ? [pImportInfo->mtlSharedEvent retain]
				 : [getMTLDevice() newSharedEvent]);	//retained
	const uint64_t initSv = (hasImport && _mtlEvent) ? _mtlEvent.signaledValue : 0;
	{
		lock_guard<MVKUnfairLock> lock(_lock);
		_targetValue = initSv;
		_knownSignaledValue = initSv;
	}
}

MVKEventNative::~MVKEventNative() {
	[_mtlEvent release];
}


#pragma mark -
#pragma mark Support functions

// Disappearing-objects triage causal lever (MVK_DELAY_SIGNAL_MS=<n>): delay the
// HOST-visible side of completion by n ms on the SUCCESS path of blocking waits.
// GPU-side ordering and the underlying signal state are untouched — only the moment
// the APP learns of completion moves. If an artifact family is a recycle race (the
// app overwrites memory the GPU still reads, licensed by a completion it saw "too
// early" relative to the real hazard window), delaying visibility shrinks the race
// window from the app side and the artifact rate must drop with n (dose-response).
// If the rate is UNCHANGED even at large n, CPU-visibility timing is exonerated.
// MVK_DELAY_SIGNAL_SCOPE bitmask picks the channels (default 7 = all):
//   1 = vkWaitForFences   2 = vkWaitSemaphores (timeline)   4 = vkWaitForPresentKHR
// MVK_DELAY_SIGNAL_AFTER_PRESENTS=<n> (default 0) arms the lever only after n frames
// have been PRESENTED: a game boot performs thousands of load-time fence waits, and
// delaying those starves the load far before the steady-state regime under test is
// ever reached — the lever targets steady state, so let boot run at full speed.
// Poll paths (vkGetFenceStatus / vkGetSemaphoreCounterValue) are deliberately NOT
// delayed: vkd3d-proton's fence worker consumes completion through blocking
// vkWaitSemaphores, and sleeping inside hot poll loops would multiply the delay.
static std::atomic<uint64_t> _mvkDelayLeverPresentCount{0};

void mvkNoteDelayLeverPresent() {
	_mvkDelayLeverPresentCount.fetch_add(1, std::memory_order_relaxed);
}

uint64_t mvkDelayLeverPresentCount() {
	return _mvkDelayLeverPresentCount.load(std::memory_order_relaxed);
}

void mvkDelaySignalVisibility(uint32_t scopeBit) {
	static const uint32_t delayMs = [] {
		const char* s = getenv("MVK_DELAY_SIGNAL_MS");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	if ( !delayMs ) { return; }
	static const uint32_t scope = [] {
		const char* s = getenv("MVK_DELAY_SIGNAL_SCOPE");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 7u;
	}();
	static const uint64_t afterPresents = [] {
		const char* s = getenv("MVK_DELAY_SIGNAL_AFTER_PRESENTS");
		return s ? (uint64_t)strtoull(s, nullptr, 0) : 0ull;
	}();
	if (_mvkDelayLeverPresentCount.load(std::memory_order_relaxed) < afterPresents) { return; }
	if (scope & scopeBit) { usleep(delayMs * 1000u); }
}

VkResult mvkResetFences(uint32_t fenceCount, const VkFence* pFences) {
	for (uint32_t i = 0; i < fenceCount; i++) {
		((MVKFence*)pFences[i])->reset();
	}
	return VK_SUCCESS;
}

// Resolve from current fence state alone where possible; otherwise create a blocking
// fence sitter, add it to each fence, wait, then remove it from the fences it registered on.
VkResult mvkWaitForFences(MVKDevice* device,
						  uint32_t fenceCount,
						  const VkFence* pFences,
						  VkBool32 waitAll,
						  uint64_t timeout) {

	if (device->getConfigurationResult() != VK_SUCCESS) {
		return device->getConfigurationResult();
	}

	// Fast path: answer from the fences themselves, creating nothing and touching only the
	// per-fence locks. This is the polling pattern job systems use (timeout-zero
	// and already-signaled polls), where the sitter's mutex+condvar and the device-global
	// semaphore registry lock dominate the call.
	uint32_t signaledCount = 0;
	for (uint32_t i = 0; i < fenceCount; i++) {
		if (((MVKFence*)pFences[i])->getIsSignaled()) {
			signaledCount++;
			if ( !waitAll ) { break; }		// Waiting on any one fence, and we have one
		}
	}
	bool satisfied = waitAll ? (signaledCount == fenceCount) : (signaledCount > 0);
	if (satisfied || timeout == 0) {
		// Mirror the ordering of the legacy post-wait configuration check
		if (device->getConfigurationResult() != VK_SUCCESS) {
			return device->getConfigurationResult();
		}
		if (satisfied) {
			mvkDelaySignalVisibility(1);
			return VK_SUCCESS;
		}
		return VK_TIMEOUT;
	}

	// Slow path. Track which fences actually registered the sitter, and unhook only those.
	// Doing this caller-side is what lets removeSitter() keep its unconditional device
	// unhook, which is the invariant that makes signal()/reset() teardown safe.
	const bool obsSitters = mvkSyncObsSitters();
	const size_t preSem4s = obsSitters ? device->getAwaitingSemaphoreCount() : 0;
	VkResult rslt = VK_SUCCESS;
	const bool legacyWaitAnySitter = mvkSyncTestLegacyWaitAnySitter();
	bool alreadySignaled = false;
	MVKFenceSitter fenceSitter(waitAll, legacyWaitAnySitter);
	MVKSmallVector<MVKFence*, 8> addedFences;

	for (uint32_t i = 0; i < fenceCount; i++) {
		MVKFence* mvkFence = (MVKFence*)pFences[i];
		bool fenceSignaled = false;
		if (mvkFence->addSitter(&fenceSitter, &fenceSignaled)) { addedFences.push_back(mvkFence); }
		if (!waitAll && !legacyWaitAnySitter && (fenceSignaled || fenceSitter.hasSignaled())) {
			alreadySignaled = true;
			break;
		}
		if (device->getConfigurationResult() != VK_SUCCESS) {
			break;
		}
	}

	bool finished = alreadySignaled || (device->getConfigurationResult() != VK_SUCCESS) || fenceSitter.wait(timeout);
	if (device->getConfigurationResult() != VK_SUCCESS) {
		rslt = device->getConfigurationResult();
	} else if ( !finished ) {
		rslt = VK_TIMEOUT;
	}

	for (auto* mvkFence : addedFences) { mvkFence->removeSitter(&fenceSitter); }

	// Emitted AFTER teardown and from HERE, not from addSitter(): `added` and the registry
	// balance have to be in one record, or the "how many pended" denominator is missing.
	if (obsSitters) {
		fprintf(stderr, "SITTERS pid=%d fences=%u pre=%zu post=%zu added=%zu\n",
				(int)getpid(), fenceCount, preSem4s,
				device->getAwaitingSemaphoreCount(), (size_t)addedFences.size());
		fflush(stderr);
	}

	if (rslt == VK_SUCCESS) { mvkDelaySignalVisibility(1); }
	return rslt;
}

// Create a blocking fence sitter, add it to each semaphore, wait, then remove it.
VkResult mvkWaitSemaphores(MVKDevice* device,
						   const VkSemaphoreWaitInfo* pWaitInfo,
						   uint64_t timeout) {

	if (device->getConfigurationResult() != VK_SUCCESS) {
		return device->getConfigurationResult();
	}

	VkResult rslt = VK_SUCCESS;
	bool waitAny = mvkIsAnyFlagEnabled(pWaitInfo->flags, VK_SEMAPHORE_WAIT_ANY_BIT);
	bool allSatisfied = true;
	for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; i++) {
		bool satisfied = (((MVKTimelineSemaphore*)pWaitInfo->pSemaphores[i])->getCounterValue() >= pWaitInfo->pValues[i]);
		if (waitAny && satisfied) {
			mvkDelaySignalVisibility(2);
			return VK_SUCCESS;
		}
		if (!waitAny && !satisfied) {
			allSatisfied = false;
			if (timeout == 0) { break; }
		}
	}
	if (!waitAny && allSatisfied) {
		mvkDelaySignalVisibility(2);
		return VK_SUCCESS;
	}
	if (timeout == 0) {
		return VK_TIMEOUT;
	}

	bool alreadySignaled = false;
	MVKFenceSitter fenceSitter(!waitAny);
	uint32_t registeredCount = 0;

	for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; i++) {
		registeredCount = i + 1;
		bool semSatisfied = ((MVKTimelineSemaphore*)pWaitInfo->pSemaphores[i])->registerWait(&fenceSitter, pWaitInfo, i);
		if (waitAny && (semSatisfied || fenceSitter.hasSignaled())) {
			// In this case, we don't need to wait.
			alreadySignaled = true;
			break;
		}
		if (device->getConfigurationResult() != VK_SUCCESS) {
			break;
		}
	}

	bool finished = alreadySignaled || (device->getConfigurationResult() != VK_SUCCESS) || fenceSitter.wait(timeout);
	if (device->getConfigurationResult() != VK_SUCCESS) {
		rslt = device->getConfigurationResult();
	} else if ( !finished ) {
		rslt = VK_TIMEOUT;
	}

	for (uint32_t i = 0; i < registeredCount; i++) {
		((MVKTimelineSemaphore*)pWaitInfo->pSemaphores[i])->unregisterWait(&fenceSitter);
	}

	if (rslt == VK_SUCCESS) { mvkDelaySignalVisibility(2); }
	return rslt;
}


#pragma mark -
#pragma mark MVKMetalCompiler

// Create a compiled object by dispatching the block to the default global dispatch queue, and waiting only as long
// as the MVKConfiguration::metalCompileTimeout value. If the timeout is triggered, a Vulkan error is created.
// This approach is used to limit the lengthy time (30+ seconds!) consumed by Metal when it's internal compiler fails.
// The thread dispatch is needed because even the sync portion of the async Metal compilation methods can take well
// over a second to return when a compiler failure occurs!
// ⚠ THE Y RECORD IS FORMATTED HERE AND WRITTEN BY THE CALLER . `lock` arrives already held
// and `_blocker.wait_for()` RE-ACQUIRES it on return, so every statement below runs under
// _completionLock — which MVKMetalCompiler::compileComplete()/markDestroyed() take from the
// Metal compile-completion thread. An fopen()/fprintf()/fclose() here parks that thread on a
// file. mvkEmitMetalCompileObs() does the write, from outside the caller's lock scope.
// Returns a standalone serial dispatch queue from a fixed immortal ring for initiating async Metal
// compilation calls. Standalone DISPATCH_QUEUE_SERIAL queues target libdispatch's overcommit root
// queue, preventing 50 ms xnu WQ_STALLED_WINDOW_USECS workqueue starvation when dispatch_apply()
// occupies all ncpu non-overcommit QOS_CLASS_USER_INITIATED threads inside _blocker.wait_for(),
// while 16 independent lanes prevent head-of-line blocking under metalCompileTimeout.
static dispatch_queue_t getMVKCompileInitQueue() {
	static constexpr uint32_t kQueueCount = 16;
	struct Pool {
		dispatch_queue_t queues[kQueueCount];
		Pool() {
			qos_class_t qos = MVK_APPLE_SILICON_ONLY ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT;
			dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, qos, 0);
			for (uint32_t i = 0; i < kQueueCount; i++) {
				queues[i] = dispatch_queue_create("com.moltenvk.compile-init", attr);
			}
		}
	};
	static Pool sPool;
	static std::atomic<uint32_t> sNext{0};
	return sPool.queues[sNext.fetch_add(1, std::memory_order_relaxed) % kQueueCount];
}

// Standalone 2-slot serial overcommit pool for background sampler-record specialization.
// Caps concurrent background Metal XPC jobs at <= 2 while avoiding non-overcommit global queues.
dispatch_queue_t mvkGetSamplerSpecAsyncQueue(uint64_t hashKey) {
	static constexpr uint32_t kQueueCount = 2;
	struct Pool {
		dispatch_queue_t queues[kQueueCount];
		Pool() {
			qos_class_t qos = MVK_APPLE_SILICON_ONLY ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT;
			dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, qos, 0);
			queues[0] = dispatch_queue_create("com.moltenvk.sampler-spec.0", attr);
			queues[1] = dispatch_queue_create("com.moltenvk.sampler-spec.1", attr);
		}
	};
	static Pool sPool;
	return sPool.queues[hashKey % kQueueCount];
}

static void mvkFormatMetalCompileObs(std::string& obsOut,
									 const std::string& compilerType,
									 uint64_t compObsStartNs,
									 bool hadError) {
	const char* compObsPath = mvkJournalObsPath();
	if (!compObsPath) { return; }
	uint64_t endNs = mvkGetRuntimeNanoseconds();
	double durMs = (double)(endNs - compObsStartNs) / 1.0e6;
	static std::atomic<uint64_t> compObsCount{0};
	uint64_t n = ++compObsCount;
	if (durMs >= mvkCompileObsThresholdMs()) {
		// tid: whether the compile blocked the thread that drives the frame is the whole
		// question — a compile on the app's render thread IS the hitch, one on a loader
		// thread is not. Join it against the P records' thread in the reader.
		uint64_t tid = 0;
		pthread_threadid_np(nullptr, &tid);
		// The obs format is whitespace-separated key=value, and _compilerType has spaces
		// ("Shader library"), which would split into an unparseable bare token.
		std::string obsType = compilerType;
		for (char& c : obsType) { if (c == ' ') { c = '_'; } }
		char line[256];
		int nc = snprintf(line, sizeof(line), "Y t=%llu ms=%.2f type=%s tid=%llu n=%llu err=%d\n",
						  (unsigned long long)(compObsStartNs / 1000000ull), durMs,
						  obsType.c_str(), (unsigned long long)tid,
						  (unsigned long long)n, hadError ? 1 : 0);
		// Reserve the newline; see the width-probe emitter in MVKPipeline.mm.
		if (nc > 0) { obsOut.append(line, (size_t)std::min(nc, (int)sizeof(line) - 1));
		              if (obsOut.empty() || obsOut[obsOut.size() - 1] != '\n') { obsOut += '\n'; } }
	}
}

void MVKMetalCompiler::compile(unique_lock<mutex>& lock, std::string& obsOut, dispatch_block_t block, MVKDeferredCompileDiagnostics* pDeferredDiag) {
	MVKAssert( _startTime == 0, "%s compile occurred already in this instance. Instances of %s should only be used for a single compile activity.", _compilerType.c_str(), getClassName().c_str());

	_startTime = getPerformanceTimestamp();

	// Y record: Metal pipeline/library compilation, timed where it actually costs — the WALL time
	// this call blocks its caller. It cannot be measured from outside the process: a probe
	// measured ~71 ms per newComputePipelineState with only ~0.6 ms
	// of CPU billed to the caller and NO change in MTLCompilerService's CPU at all, so a ps-based
	// poller reports silence whether or not compilation happened. Same clock as the P and X
	// records (mvkGetRuntimeNanoseconds), so a compile can be joined to the frame it stalled.
	const char* compObsPath = mvkJournalObsPath();
	uint64_t compObsStartNs = compObsPath ? mvkGetRuntimeNanoseconds() : 0;

	dispatch_async(getMVKCompileInitQueue(), ^{ @autoreleasepool { block(); } });

	// Limit timeout to avoid overflow since wait_for() uses wait_until()
	chrono::nanoseconds nanoTimeout(min(getMVKConfig().metalCompileTimeout, kMVKUndefinedLargeUInt64));
	_blocker.wait_for(lock, nanoTimeout, [this]{ return _isCompileDone; });

	if ( !_isCompileDone ) {
		@autoreleasepool {
			NSString* errDesc = [NSString stringWithFormat: @"Timeout after %.3f milliseconds. Likely internal Metal compiler error", (double)nanoTimeout.count() / 1e6];
			_compileError = [[NSError alloc] initWithDomain: @(MVK_DRIVER_NAME) code: 1 userInfo: @{NSLocalizedDescriptionKey : errDesc}];	// retained
		}
	}

	if (_compileError) {
		if (pDeferredDiag) {
			deferError(*pDeferredDiag);
		} else {
			handleError();
		}
	}

	addPerformanceInterval(*_pPerformanceTracker, _startTime);
	mvkFormatMetalCompileObs(obsOut, _compilerType, compObsStartNs, _compileError != nil);
}

void MVKMetalCompiler::beginAsyncCompile(dispatch_block_t block) {
	MVKAssert( _startTime == 0, "%s compile occurred already in this instance. Instances of %s should only be used for a single compile activity.", _compilerType.c_str(), getClassName().c_str());

	_startTime = getPerformanceTimestamp();
	_compObsStartNs = mvkJournalObsPath() ? mvkGetRuntimeNanoseconds() : 0;

	dispatch_async(getMVKCompileInitQueue(), ^{ @autoreleasepool { block(); } });
}

void MVKMetalCompiler::awaitCompile(unique_lock<mutex>& lock, std::string& obsOut, MVKDeferredCompileDiagnostics& deferredDiag) {
	chrono::nanoseconds nanoTimeout(min(getMVKConfig().metalCompileTimeout, kMVKUndefinedLargeUInt64));
	_blocker.wait_for(lock, nanoTimeout, [this]{ return _isCompileDone; });

	if ( !_isCompileDone ) {
		@autoreleasepool {
			NSString* errDesc = [NSString stringWithFormat: @"Timeout after %.3f milliseconds. Likely internal Metal compiler error", (double)nanoTimeout.count() / 1e6];
			_compileError = [[NSError alloc] initWithDomain: @(MVK_DRIVER_NAME) code: 1 userInfo: @{NSLocalizedDescriptionKey : errDesc}];	// retained
		}
	}

	if (_compileError) {
		deferError(deferredDiag);
	}

	addPerformanceInterval(*_pPerformanceTracker, _startTime);
	mvkFormatMetalCompileObs(obsOut, _compilerType, _compObsStartNs, _compileError != nil);
}

uint64_t MVKMetalCompiler::beginCallerHitTiming(uint64_t& outStartTime) {
	outStartTime = getPerformanceTimestamp();
	return mvkJournalObsPath() ? mvkGetRuntimeNanoseconds() : 0;
}

void MVKMetalCompiler::completeCallerHitLocked(uint64_t startTime, uint64_t compObsStartNs, std::string& obsOut) {
	_startTime = startTime;
	_compObsStartNs = compObsStartNs;
	_isCompileDone = true;
	addPerformanceInterval(*_pPerformanceTracker, _startTime);
	mvkFormatMetalCompileObs(obsOut, _compilerType, compObsStartNs, false);
}

void MVKMetalCompiler::completeAsyncCallerHitLocked(uint64_t startTime, uint64_t compObsStartNs) {
	_startTime = startTime;
	_compObsStartNs = compObsStartNs;
	_isCompileDone = true;
}

MVKDeferredCompileDiagnostics::~MVKDeferredCompileDiagnostics() {
	clearEntries();
}

void MVKDeferredCompileDiagnostics::clearEntries() {
	for (auto& e : entries) {
		if (e.owner) {
			e.owner->release();
			e.owner = nullptr;
		}
	}
	entries.clear();
}

void MVKDeferredCompileDiagnostics::recordDiagnostic(MVKVulkanAPIDeviceObject* owner, bool isWarningOnly, std::string message) {
	if (owner) { owner->retain(); }
	entries.push_back({owner, isWarningOnly, isWarningOnly ? MVK_CONFIG_LOG_LEVEL_INFO : MVK_CONFIG_LOG_LEVEL_ERROR, std::move(message)});
}

void MVKDeferredCompileDiagnostics::recordWarning(MVKVulkanAPIDeviceObject* owner, std::string message) {
	if (owner) { owner->retain(); }
	entries.push_back({owner, true, MVK_CONFIG_LOG_LEVEL_WARNING, std::move(message)});
}

void MVKDeferredCompileDiagnostics::appendFrom(MVKDeferredCompileDiagnostics& other) {
	for (auto& e : other.entries) {
		entries.push_back(std::move(e));
	}
	other.entries.clear();
	for (auto& obs : other.compileObs) {
		compileObs.push_back(std::move(obs));
	}
	other.compileObs.clear();
	for (auto& fo : other.fileObs) {
		fileObs.push_back(std::move(fo));
	}
	other.fileObs.clear();
}

void MVKDeferredCompileDiagnostics::emit() {
	for (auto& e : entries) {
		if (!e.message.empty()) {
			if (e.logLevel == MVK_CONFIG_LOG_LEVEL_WARNING) {
				MVKBaseObject::reportWarning(e.owner, VK_SUCCESS, "%s", e.message.c_str());
			} else if (e.isWarningOnly) {
				MVKBaseObject::reportMessage(e.owner, MVK_CONFIG_LOG_LEVEL_INFO, "%s", e.message.c_str());
			} else {
				MVKBaseObject::reportError(e.owner, VK_ERROR_INITIALIZATION_FAILED, "%s", e.message.c_str());
			}
		}
		if (e.owner) {
			e.owner->release();
			e.owner = nullptr;
		}
	}
	entries.clear();
	for (const auto& obs : compileObs) {
		mvkEmitMetalCompileObs(obs);
	}
	compileObs.clear();
	for (const auto& fo : fileObs) {
		if (fo.first && !fo.second.empty()) {
			mvkAppendPresentObsBytes(fo.first, fo.second.data(), fo.second.size());
		}
	}
	fileObs.clear();
}

// The other half of the split above: the actual write, which must not happen under any lock.
void mvkEmitMetalCompileObs(const std::string& record) {
	if (record.empty()) { return; }
	const char* obsPath = mvkJournalObsPath();
	if ( !obsPath ) { return; }
	mvkAppendPresentObsBytes(obsPath, record.data(), record.size());
}

#if MVK_ENABLE_TEST_KNOBS
// MVK_PIPECACHE_TEST_OBS_SERIALIZE record writer, kept out of MVKPipeline.mm so the stdio call sits
// in no translation unit that holds a pipeline-cache lock. The caller emits strictly after unlocking.
void mvkEmitPipeCacheSerializeObs(uint64_t serializeCount, uint64_t asyncEnqueues, uint64_t syncApplies) {
	fprintf(stderr, "PCSER pid=%d serialize_count=%llu async_enq=%llu sync_apply=%llu\n",
			(int)getpid(), (unsigned long long)serializeCount,
			(unsigned long long)asyncEnqueues, (unsigned long long)syncApplies);
}
#endif

void MVKMetalCompiler::handleError() {
	_owner->setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
											   "%s compile failed (Error code %li):\n%s.",
											   _compilerType.c_str(), (long)_compileError.code,
											   _compileError.localizedDescription.UTF8String));
}

void MVKMetalCompiler::deferError(MVKDeferredCompileDiagnostics& diag) {
	_owner->setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
	@autoreleasepool {
		NSString* desc = _compileError.localizedDescription;
		NSString* formatted = [NSString stringWithFormat: @"%s compile failed (Error code %li):\n%s.",
							   _compilerType.c_str(), (long)_compileError.code,
							   desc ? desc.UTF8String : "(null)"];
		diag.recordDiagnostic(_owner, false, formatted ? formatted.UTF8String : "");
	}
}

// Returns whether the compilation came in late, after the compiler was destroyed.
bool MVKMetalCompiler::endCompile(NSError* compileError) {
	[_compileError release];
	_compileError = [compileError retain];		// retained
	_isCompileDone = true;
	_blocker.notify_all();
	return _isDestroyed;
}

void MVKMetalCompiler::destroy() {
	if (markDestroyed()) { MVKBaseObject::destroy(); }
}

// Marks this object as destroyed, and returns whether the compilation is complete.
bool MVKMetalCompiler::markDestroyed() {
	lock_guard<mutex> lock(_completionLock);

	_isDestroyed = true;
	return _isCompileDone;
}


#pragma mark Construction

MVKMetalCompiler::~MVKMetalCompiler() {
	[_compileError release];
	[_mtlDevice release];
}

#pragma mark -
#pragma mark MVKDeferredOperation

// Call appropriate function from MVKDeferredOperationFunctionPointer with parameters.
// While executing, the function can call setOperationResult() and setMaxConcurrency()
// to update status of the operation, and should return a VkResult that is returned here.
VkResult MVKDeferredOperation::join() {
	switch(_functionType) {
		// .....
        default: return VK_SUCCESS;
    };
}

void MVKDeferredOperation::deferOperation(const MVKDeferredOperationFunctionPointer& pointer,
										  MVKDeferredOperationFunctionType type,
										  void** parameters,
										  uint32_t paramCount) {
    _functionPointer = pointer;
    _functionType = type;

	_functionParameters.reserve(paramCount);
	for(int i = 0; i < paramCount; i++) {
        _functionParameters.push_back(parameters[i]);
    }

	updateResults(VK_SUCCESS, mvkGetAvaliableCPUCores());
}

VkResult MVKDeferredOperation::getOperationResult() {
	lock_guard<mutex> lock(_lock);
	return _operationResult;
}

void MVKDeferredOperation::setOperationResult(VkResult opResult) {
	lock_guard<mutex> lock(_lock);
	_operationResult = opResult;
}

uint32_t MVKDeferredOperation::getMaxConcurrency() {
	lock_guard<mutex> lock(_lock);
	return _maxConcurrency;
}

void MVKDeferredOperation::setMaxConcurrency(uint32_t maxConCurr) {
	lock_guard<mutex> lock(_lock);
	_maxConcurrency = maxConCurr;
}

void MVKDeferredOperation::updateResults(VkResult opResult, uint32_t maxConCurr) {
	lock_guard<mutex> lock(_lock);
	_operationResult = opResult;
	_maxConcurrency = maxConCurr;
}

