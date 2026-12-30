/*
 * MVKSync.h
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
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <os/lock.h>
#include <unordered_set>

class MVKFenceSitter;


#pragma mark -
#pragma mark Long-CB attribution: Metal event waits and signals

/**
 * Describes the Metal-level wait a VkSemaphore or VkEvent encodes, for the long-CB attribution
 * record's X.w lines (long command-buffer stall tracking).
 *
 * Must be read BEFORE the wait is encoded: MVKSemaphoreMTLEvent's binary waits consume their
 * value in encodeWait(), so asking afterwards reports the NEXT wait's value, not this one's.
 */
struct MVKSemaphoreJournalInfo {
	const void* mtlEvent = nullptr;	/**< The MTLEvent/MTLSharedEvent waited on; nullptr when this wait encodes nothing. */
	uint64_t value = 0;				/**< The value handed to encodeWaitForEvent:. */
	uint64_t signaledValue = 0;		/**< The event's signaledValue at the moment of this read — valid only when sharedEvent. Already >= value means the wait is satisfied before it is even encoded, decided without the signal ring. */
	char kind = 'Q';				/**< 'Q' none (Metal-implicit single queue), 'B' binary MTLEvent, 'T' timeline MTLSharedEvent, 'M' host-blocking emulated, 'E' VkEvent. */
	bool sharedEvent = false;		/**< Whether mtlEvent is a MTLSharedEvent, i.e. its signaledValue is readable. */
	bool encodesWait = false;		/**< Whether a Metal wait is actually encoded (a set VkEvent encodes none). */
};

/**
 * Process-wide ring of the most recent Metal event signals, written only while
 * MVK_PRESENT_OBS_FILE is armed. The X record joins each journaled wait to the signal that
 * satisfies it, which is what separates "the GPU is idle waiting for a late host signal" from
 * "the GPU is idle waiting on something below Metal" — the open question the earlier profile
 * left. `src` is 'H' for a host-side signal (vkSignalSemaphore, vkSetEvent, an
 * emulated release) and 'G' for one encoded onto a command buffer, whose pointer is then kept.
 */
void mvkJournalRecordSignal(const void* mtlEvent, uint64_t value, char src, const void* mtlCmdBuff);

/**
 * The EARLIEST surviving ring entry signalling mtlEvent to at least `value` — the signal the
 * wait actually resolved on. Returns false when the ring holds none. `outRingOldestMs` receives
 * the timestamp of the oldest entry the ring still holds (0 when empty): a miss is only
 * evidence that nothing in this process signalled the wait if that timestamp is at or before
 * the wait's own encode time — otherwise the signal may simply have been evicted, and the
 * reader must say "unknown", not "unsignalled".
 */
bool mvkJournalFindSignal(const void* mtlEvent, uint64_t value, uint64_t* outMs, char* outSrc, const void** outMTLCmdBuff, uint64_t* outRingOldestMs);


#pragma mark -
#pragma mark Presenting-thread accounting (T records)

/**
 * Where a frame's WALL time went, from the driver's point of view.
 *
 * The open problem after earlier: a hitch class with no long GPU command buffer (no X record)
 * and no compilation (no significant Y record), present in every session at 1.7-3.0/min up to
 * ~1.3 s, under both semaphore styles. Those frames are late for a reason nothing in the driver
 * has yet accounted for. This closes that: each thread accumulates the time it spends inside the
 * Vulkan entry points that can BLOCK, and vkQueuePresentKHR emits one F record per frame for the
 * presenting thread.
 *
 * The decisive number is derived, not stored: `frame_ms - acct_ms`. Time the driver accounts for
 * names the call that blocked; time it does NOT account for is the game's or wine's, and that is
 * an answer too — it would move the hunt out of MoltenVK entirely.
 *
 * ⚠ The per-thread fields CANNOT answer that in multi-threaded workloads: the
 * gameplay swapchain is presented by a 14-thread round-robin pool, so a thread's `frame_ms` spans
 * ~14 real frames while its `acct_ms` counts one thread. previously the record therefore
 * ALSO carries global CUMULATIVE buckets summed across every thread (`g_*`, monotonic since
 * process start) plus the swapchain (`sc=`) and an ns timestamp (`tns=`): the difference of `g_*`
 * between two consecutive presents of the SAME swapchain is exactly "all threads' blocking inside
 * that one frame" — the global accumulation reset on the gameplay swapchain's present, done as a
 * delta so no per-swapchain state or reset is needed. Callers read the deltas; the
 * per-thread fields stay for the single-presenting-thread case (the gate) and for "which thread".
 *
 * Only blocking entry points are instrumented. vkCmd* are thousands per frame and are deliberately
 * left alone; two clock reads on each would cost more than the record is worth.
 */
enum MVKApiBucket : uint8_t {
	kMVKApiSubmit = 0,	/**< vkQueueSubmit/2 */
	kMVKApiPresent,		/**< vkQueuePresentKHR (the call itself, not the frame) */
	kMVKApiAcquire,		/**< vkAcquireNextImageKHR */
	kMVKApiWait,		/**< vkWaitForFences, vkWaitSemaphores, vkQueue/DeviceWaitIdle */
	kMVKApiQuery,		/**< vkGetQueryPoolResults — a known id Tech spin point */
	kMVKApiAlloc,		/**< vkAllocateMemory, vkMapMemory/2 */
	kMVKApiPipeline,	/**< vkCreate{Graphics,Compute,RayTracing}Pipelines */
	kMVKApiBucketCount
};

/** Whether T records are armed (MVK_PRESENT_OBS_FILE, same key as the X and Y records). */
bool mvkApiAccountArmed();
/** Adds elapsed nanoseconds to the calling thread's bucket AND to the process-wide cumulative one. */
void mvkApiAccount(MVKApiBucket bucket, uint64_t ns);
/**
 * Emits this thread's F record and resets its per-thread buckets. Called from vkQueuePresentKHR
 * with the (first) swapchain being presented, which the record carries as `sc=` so an analyzer can
 * chain the records of ONE swapchain and difference their global `g_*` fields.
 */
void mvkApiAccountEmitPresent(const void* swapchain);

/** Armed state cache for MVKApiScope fast path: -1 uninitialized, 0 unarmed, 1 armed. */
extern std::atomic<int8_t> _mvkApiAcctArmedState;

/** Slow-path helpers invoked by MVKApiScope only when accounting is uninitialized or armed. */
uint64_t mvkApiScopeBeginSlow(MVKApiBucket bucket);
void mvkApiScopeEndSlow(MVKApiBucket bucket, uint64_t startTicks);

/** RAII scope for one blocking entry point. Costs one relaxed byte load when unarmed. */
struct MVKApiScope {
	MVKApiScope(MVKApiBucket bucket) : _startTicks(0), _bucket(bucket) {
		int8_t st = _mvkApiAcctArmedState.load(std::memory_order_relaxed);
		if (__builtin_expect(st != 0, 0)) { _startTicks = mvkApiScopeBeginSlow(bucket); }
	}
	~MVKApiScope() {
		if (__builtin_expect(_startTicks != 0, 0)) { mvkApiScopeEndSlow(_bucket, _startTicks); }
	}
private:
	uint64_t _startTicks;
	MVKApiBucket _bucket;
};


#pragma mark -
#pragma mark MVKSemaphoreImpl

/** 
 * A general utility semaphore object. Reservations can be made with an instance, 
 * and it will block waiting threads until reservations have been released.
 *
 * An instance can be configured so that each call to the reserve() function must be
 * matched with a separate call to the release() function before waiting threads are
 * unblocked, or it can be configured so that a single call to the release() function
 * will release all outstanding reservations and unblock all threads immediately.
 */
class MVKSemaphoreImpl : public MVKBaseObject {

public:

	/** Returns nil as this object has no need to track the Vulkan object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return nullptr; };

	/**
	 * Adds a reservation to this semaphore, incrementing the reservation count.
	 * Subsequent calls to a wait() function will block until a corresponding call
     * is made to the release() function.
	 */
	void reserve() MVK_EXCLUDES(_lock);

	/**
	 * Depending on configuration, releases one or all reservations. When all reservations
	 * have been released, unblocks all waiting threads to continue processing.
	 * Returns true if the last reservation was released.
	 */
	bool release() MVK_EXCLUDES(_lock);

	/**
	 * Permanently releases all current and future reservations (used on device loss so
	 * concurrent reserveAgain=true waiters cannot re-arm _reservationCount and re-sleep).
	 */
	void releaseAll() MVK_EXCLUDES(_lock);

	/** Returns whether this instance is in a reserved state. */
	bool isReserved() MVK_EXCLUDES(_lock);

	/** Returns the number of outstanding reservations. */
	uint32_t getReservationCount() MVK_EXCLUDES(_lock);

	/**
	 * Blocks processing on the current thread until any or all (depending on configuration) outstanding
     * reservations have been released, or until the specified timeout interval in nanoseconds expires.
	 *
	 * If timeout is the special value UINT64_MAX the timeout is treated as infinite.
     *
     * If reserveAgain is set to true, a single reservation will be added once this wait is finished.
	 *
	 * Returns true if all reservations were cleared, or false if the timeout interval expired.
	 */
	bool wait(uint64_t timeout = UINT64_MAX, bool reserveAgain = false) MVK_EXCLUDES(_lock);


#pragma mark Construction

	/** 
	 * Constructs an instance with the specified number of initial reservations. 
	 * This value defaults to zero, starting the semaphore in an unblocking state.
	 *
	 * The waitAll parameter indicates whether a call to the release() function is required
	 * for each call to the reserve() function (waitAll = true), or whether a single call 
	 * to the release() function will release all outstanding reservations (waitAll = false). 
	 * This value defaults to true, indicating that each call to the reserve() function will
	 * require a separate call to the release() function to cause the semaphore to stop blocking.
	 */
    MVKSemaphoreImpl(bool waitAll = true, uint32_t reservationCount = 0)
        : _reservationCount(reservationCount), _shouldWaitAll(waitAll) {}

    ~MVKSemaphoreImpl();


private:
	bool operator()();
    bool isClear() const MVK_REQUIRES(_lock) { return _isReleasedAll || (_reservationCount == 0); }

	std::mutex _lock MVK_ACQUIRED_AFTER(MVKDevice::_sem4Lock);
	std::condition_variable _blocker;
	uint32_t _reservationCount MVK_GUARDED_BY(_lock);
	bool _shouldWaitAll;
	bool _isReleasedAll MVK_GUARDED_BY(_lock) = false;
};


#pragma mark -
#pragma mark MVKSemaphore

/** Abstract class that represents a Vulkan semaphore. */
class MVKSemaphore : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SEMAPHORE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SEMAPHORE_EXT; }

	/** Returns the type of this semaphore. */
	virtual VkSemaphoreType getSemaphoreType() { return VK_SEMAPHORE_TYPE_BINARY; }

	/**
	 * Wait for this semaphore to be signaled.
	 *
	 * If the subclass uses command encoding AND the mtlCmdBuff is not nil, a wait
	 * is encoded on the mtlCmdBuff, and this call returns immediately. Otherwise, if the
	 * subclass does NOT use command encoding, AND the mtlCmdBuff is nil, this call blocks
	 * indefinitely until this semaphore is signaled. Other combinations do nothing.
	 *
	 * This design allows this function to be blindly called twice, from different points in the
	 * code path, once with a mtlCmdBuff to support encoding a wait on the command buffer if the
	 * subclass supports command encoding, and once without a mtlCmdBuff, at the point in the
	 * code path where the code should block if the subclass does not support command encoding.
	 *
	 * 'value' only applies if this semaphore is a timeline semaphore. It is the value to wait for the
	 * semaphore to have.
	 */
	virtual void encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) = 0;

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	/** Encodes a wait for this semaphore onto a Metal 4 command queue. */
	virtual void encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {}

	/** Encodes a signal for this semaphore onto a Metal 4 command queue. */
	virtual void encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue, uint64_t value) {}
#endif

	/**
	 * Signals this semaphore.
	 *
	 * If the subclass uses command encoding AND the mtlCmdBuff is not nil, a signal is
	 * encoded on the mtlCmdBuff. Otherwise, if the subclass does NOT use command encoding,
	 * AND the mtlCmdBuff is nil, this call immediately signals any waiting calls.
	 * Either way, this call returns immediately. Other combinations do nothing.
	 *
	 * This design allows this function to be blindly called twice, from different points in the
	 * code path, once with a mtlCmdBuff to support encoding a wait on the command buffer if the
	 * subclass supports command encoding, and once without a mtlCmdBuff, at the point in the
	 * code path where the code should block if the subclass does not support command encoding.
	 *
	 * 'value' only applies if this semaphore is a timeline semaphore. It is the value to assign the semaphore
	 * upon completion.
	 */
	virtual void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) = 0;

	/**
	 * Begin a deferred signal operation.
	 *
	 * A deferred signal acts like a normal signal operation, except that the signal op itself
	 * is not actually executed. A token is returned, which must be passed to encodeDeferredSignal()
	 * to complete the signal operation.
	 *
	 * This is intended to be used by MVKSwapchain, in order to properly implement semaphores
	 * for image availability, particularly with MTLEvent-based semaphores, to ensure the correct
	 * value is used in signal/wait operations.
	 */
	virtual uint64_t deferSignal() = 0;

	/**
	 * Complete a deferred signal operation.
	 *
	 * This is the other half of the deferSignal() method. The token that was returned
	 * from deferSignal() must be passed here.
	 */
	virtual void encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t deferToken) = 0;

	/** Returns whether this semaphore uses command encoding. */
	virtual bool isUsingCommandEncoding() = 0;

	/** Reserves a synchronous host-order signal token for binary semaphores (0 if deferred to encode time). */
	virtual uint64_t reserveSignalToken() { return 0; }

	/** Reserves a synchronous host-order wait token for binary semaphores (0 if deferred to encode time). */
	virtual uint64_t reserveWaitToken() { return 0; }

	/**
	 * Returns the MTLSharedEvent underlying this Vulkan semaphore,
	 * or nil if this semaphore is not underpinned by a MTLSharedEvent.
	 */
	virtual id<MTLSharedEvent> getMTLSharedEvent() { return nil; };

	/**
	 * Long-CB attribution: the Metal-level wait encodeWait() would encode for `value`, read
	 * before encoding it (see MVKSemaphoreJournalInfo). Default: this semaphore encodes none.
	 */
	virtual MVKSemaphoreJournalInfo getJournalInfo(uint64_t value) { return {}; }

	void retainUnreadySignal() { _unreadySignalCount.fetch_add(1, std::memory_order_acq_rel); }
	void releaseUnreadySignal() {
		uint32_t prev = _unreadySignalCount.fetch_sub(1, std::memory_order_acq_rel);
		MVKAssert(prev > 0, "MVKSemaphore::_unreadySignalCount underflow.");
		(void)prev;
	}
	bool hasUnreadySignal() const { return _unreadySignalCount.load(std::memory_order_acquire) > 0; }


#pragma mark Construction

    MVKSemaphore(MVKDevice* device, const VkSemaphoreCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}

	std::atomic<uint32_t> _unreadySignalCount{0};

};


#pragma mark -
#pragma mark MVKSemaphoreSingleQueue

/**
 * An MVKSemaphore that uses Metal's built-in guarantees on single-queue submission to provide semaphore-like guarantees.
 *
 * Relies on Metal's enabled-by-default hazard tracking, and will need to start doing things with MTLFences
 * if we start using things with MTLHazardTrackingModeUntracked
 */
class MVKSemaphoreSingleQueue : public MVKSemaphore {

public:
	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	uint64_t deferSignal() override;
	void encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	bool isUsingCommandEncoding() override { return false; }

	MVKSemaphoreSingleQueue(MVKDevice* device,
	                        const VkSemaphoreCreateInfo* pCreateInfo,
	                        const VkExportMetalObjectCreateInfoEXT* pExportInfo,
	                        const VkImportMetalSharedEventInfoEXT* pImportInfo);

	~MVKSemaphoreSingleQueue() override;
};


#pragma mark -
#pragma mark MVKSemaphoreMTLEvent

/** An MVKSemaphore that uses MTLEvent to provide synchronization. */
class MVKSemaphoreMTLEvent : public MVKSemaphore {

public:
	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) override;
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) override;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	void encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue, uint64_t value) override;
	void encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue, uint64_t value) override;
#endif
	uint64_t deferSignal() override;
	void encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t deferToken) override;
	bool isUsingCommandEncoding() override { return true; }
	uint64_t reserveSignalToken() override;
	uint64_t reserveWaitToken() override;
	MVKSemaphoreJournalInfo getJournalInfo(uint64_t value) override;

	MVKSemaphoreMTLEvent(MVKDevice* device,
						 const VkSemaphoreCreateInfo* pCreateInfo,
						 const VkExportMetalObjectCreateInfoEXT* pExportInfo,
						 const VkImportMetalSharedEventInfoEXT* pImportInfo);

	~MVKSemaphoreMTLEvent() override;

protected:
	id<MTLEvent> _mtlEvent;
	std::atomic<uint64_t> _mtlEventValue;
	std::atomic<uint64_t> _tokenState{0};
};


#pragma mark -
#pragma mark MVKSemaphoreEmulated

/** An MVKSemaphore that uses CPU synchronization to provide synchronization functionality. */
class MVKSemaphoreEmulated : public MVKSemaphore {

public:
	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	uint64_t deferSignal() override;
	void encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t) override;
	bool isUsingCommandEncoding() override { return false; }
	MVKSemaphoreJournalInfo getJournalInfo(uint64_t value) override;

	MVKSemaphoreEmulated(MVKDevice* device,
						 const VkSemaphoreCreateInfo* pCreateInfo,
						 const VkExportMetalObjectCreateInfoEXT* pExportInfo,
						 const VkImportMetalSharedEventInfoEXT* pImportInfo);

protected:
	MVKSemaphoreImpl _blocker;
};


#pragma mark -
#pragma mark MVKTimelineSemaphore

/** Abstract class that represents a Vulkan timeline semaphore. */
class MVKTimelineSemaphore : public MVKSemaphore {

public:

	VkSemaphoreType getSemaphoreType() override { return VK_SEMAPHORE_TYPE_TIMELINE; }
	uint64_t deferSignal() override { return 0; }
	// Timeline semaphores cannot yet be used for signaling swapchain availability, because
	// no interaction is yet defined. When it is, though, it's likely that a value must
	// be supplied, just like when using them with command buffers.
	void encodeDeferredSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t deferToken) override {
		return encodeSignal(mtlCmdBuff, deferToken);
	}

	/** Returns the current value of the semaphore counter. */
	virtual uint64_t getCounterValue() = 0;

	/** Signals this semaphore on the host. */
	virtual void signal(const VkSemaphoreSignalInfo* pSignalInfo) = 0;

	/** Registers a wait for this semaphore on the host. Returns true if the semaphore is already signaled. */
	virtual bool registerWait(MVKFenceSitter* sitter, const VkSemaphoreWaitInfo* pWaitInfo, uint32_t index) = 0;

	/** Stops waiting for this semaphore. */
	virtual void unregisterWait(MVKFenceSitter* sitter) = 0;

#pragma mark Construction

	MVKTimelineSemaphore(MVKDevice* device, const VkSemaphoreCreateInfo* pCreateInfo) : MVKSemaphore(device, pCreateInfo) {}

};


#pragma mark -
#pragma mark MVKTimelineSemaphoreMTLEvent

/** An MVKTimelineSemaphore that uses MTLSharedEvent to provide synchronization. */
class MVKTimelineSemaphoreMTLEvent : public MVKTimelineSemaphore {

public:
	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) override;
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, uint64_t value) override;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	void encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue, uint64_t value) override;
	void encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue, uint64_t value) override;
#endif
	bool isUsingCommandEncoding() override { return true; }
	id<MTLSharedEvent> getMTLSharedEvent() override { return _mtlEvent; };
	MVKSemaphoreJournalInfo getJournalInfo(uint64_t value) override;

	uint64_t getCounterValue() override { return _mtlEvent.signaledValue; }
	void signal(const VkSemaphoreSignalInfo* pSignalInfo) override MVK_EXCLUDES(_lock);
	bool registerWait(MVKFenceSitter* sitter, const VkSemaphoreWaitInfo* pWaitInfo, uint32_t index) override MVK_EXCLUDES(_lock);
	void unregisterWait(MVKFenceSitter* sitter) override MVK_EXCLUDES(_lock);

	MVKTimelineSemaphoreMTLEvent(MVKDevice* device,
								 const VkSemaphoreCreateInfo* pCreateInfo,
								 const VkSemaphoreTypeCreateInfo* pTypeCreateInfo,
								 const VkExportMetalObjectCreateInfoEXT* pExportInfo,
								 const VkImportMetalSharedEventInfoEXT* pImportInfo);

	~MVKTimelineSemaphoreMTLEvent() override;

protected:
	struct WaitToken {
		std::mutex lock;
		MVKFenceSitter* sitter MVK_GUARDED_BY(lock) = nullptr;
		bool alive MVK_GUARDED_BY(lock) = true;
		explicit WaitToken(MVKFenceSitter* s) : sitter(s), alive(true) {}
	};
	struct WaitEntry {
		MVKFenceSitter* sitter = nullptr;
		uint64_t waitValue = 0;
		std::shared_ptr<WaitToken> token;
	};

	id<MTLSharedEvent> _mtlEvent = nil;
	std::mutex _lock MVK_ACQUIRED_BEFORE(MVKDevice::_sem4Lock);
	MVKSmallVector<WaitEntry, 4> _waitEntries MVK_GUARDED_BY(_lock);
};


#pragma mark -
#pragma mark MVKFence

/** Represents a Vulkan fence. */
class MVKFence : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_FENCE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_FENCE_EXT; }

	/**
	 * If this fence has not been signaled yet, adds the specified fence sitter to the
	 * internal list of fence sitters that will be notified when this fence is signaled,
	 * and then calls await() on the fence sitter so it is aware that it will be signaled.
	 *
	 * Does nothing if this fence has already been signaled, and does not call 
	 * await() on the fence sitter.
	 *
	 * Each fence sitter should only listen once for each fence. Adding the same fence sitter
	 * more than once in between each fence reset and signal results in undefined behaviour.
	 *
	 * Returns true if the sitter was actually registered on this fence (the fence was
	 * unsignaled and this is the sitter's first add), and false if it was not (the fence
	 * was already signaled, or the sitter was already present). A true return obliges the
	 * caller to make a matching removeSitter() call; see mvkWaitForFences().
	 * If outAlreadySignaled is non-null, it is set to true when the fence was already signaled.
	 */
	bool addSitter(MVKFenceSitter* fenceSitter, bool* outAlreadySignaled = nullptr) MVK_EXCLUDES(_lock);

	/** Removes the specified fence sitter. */
	void removeSitter(MVKFenceSitter* fenceSitter) MVK_EXCLUDES(_lock);

	/** Signals this fence. Notifies all waiting fence sitters. */
	void signal() MVK_EXCLUDES(_lock);

	/** Rremoves all fence sitters and resets this fence back to unsignaled state again. */
	void reset() MVK_EXCLUDES(_lock);

	/** Returns whether this fence has been signaled and not reset. */
	bool getIsSignaled() MVK_EXCLUDES(_lock);

	
#pragma mark Construction

    MVKFence(MVKDevice* device, const VkFenceCreateInfo* pCreateInfo) :
		MVKVulkanAPIDeviceObject(device), _isSignaled(mvkAreAllFlagsEnabled(pCreateInfo->flags, VK_FENCE_CREATE_SIGNALED_BIT)) {}

protected:
	void propagateDebugName() override {}
	void notifySitters();

	std::mutex _lock MVK_ACQUIRED_BEFORE(MVKDevice::_sem4Lock);
	std::unordered_set<MVKFenceSitter*> _fenceSitters MVK_GUARDED_BY(_lock);
	std::atomic<bool> _isSignaled{false};
};


#pragma mark -
#pragma mark MVKFenceSitter

/** An object that responds to signals from MVKFences and MVKTimelineSemaphores. */
class MVKFenceSitter : public MVKBaseObject {

public:

	/** This is a temporarily instantiated helper class. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return nullptr; }

	/**
	 * If this instance has been configured to wait for fences, blocks processing on the
	 * current thread until any or all of the fences that this instance is waiting for are
	 * signaled, or until the specified timeout in nanoseconds expires. If this instance
	 * has not been configured to wait for fences, this function immediately returns true.
	 *
	 * If timeout is the special value UINT64_MAX the timeout is treated as infinite.
	 *
	 * Returns true if the required fences were triggered, or false if the timeout interval expired.
	 */
	bool wait(uint64_t timeout = UINT64_MAX) { return hasSignaled() || _blocker.wait(timeout); }

	/** Returns whether an any-wait sitter has already been signaled before or during registration. */
	bool hasSignaled() const { return _anySignaled.load(std::memory_order_acquire); }


#pragma mark Construction

	MVKFenceSitter(bool waitAll, bool legacyWaitAny = false) :
		_blocker(waitAll, 0), _waitAll(waitAll), _legacyWaitAny(legacyWaitAny) {}

	~MVKFenceSitter() override { [_listener release]; }

private:
	friend class MVKFence;
	friend class MVKTimelineSemaphoreMTLEvent;

	MTLSharedEventListener* getMTLSharedEventListener();

	void await() { _blocker.reserve(); }
	void signaled() {
		if (!_waitAll && !_legacyWaitAny) { _anySignaled.store(true, std::memory_order_release); }
		_blocker.release();
	}

	MVKSemaphoreImpl _blocker;
	MTLSharedEventListener* _listener = nil;
	std::atomic<bool> _anySignaled{false};
	bool _waitAll = true;
	bool _legacyWaitAny = false;
};


#pragma mark -
#pragma mark MVKEvent

/** Abstract class that represents a Vulkan event. */
class MVKEvent : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_EVENT; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_EVENT_EXT; }

	/** Returns whether this event is set. */
	virtual bool isSet() = 0;

	/** Sets the signal status. */
	virtual void signal(bool status) = 0;

	/** Encodes an operation to signal the event with a status. */
	virtual void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, bool status) = 0;

	/** Encodes an operation to block command buffer operation until this event is signaled. */
	virtual void encodeWait(id<MTLCommandBuffer> mtlCmdBuff) = 0;

	/** Returns the MTLSharedEvent underlying this Vulkan event. */
	virtual id<MTLSharedEvent> getMTLSharedEvent() = 0;

	/**
	 * Long-CB attribution: the Metal-level wait encodeWait() would encode right now, read before
	 * encoding it. `encodesWait` is false when the event is already set, because encodeWait()
	 * then encodes nothing — the distinction the X.w reader needs to avoid a phantom wait.
	 */
	virtual MVKSemaphoreJournalInfo getJournalInfo() { return {}; }


#pragma mark Construction

	MVKEvent(MVKDevice* device,
			 const VkEventCreateInfo* pCreateInfo,
			 const VkExportMetalObjectCreateInfoEXT* pExportInfo,
			 const VkImportMetalSharedEventInfoEXT* pImportInfo) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}

};


#pragma mark -
#pragma mark MVKEventNative

bool mvkResidencyTestSkipHostSignalFlush();

/** An MVKEvent that uses native MTLSharedEvent to provide VkEvent functionality. */
class MVKEventNative : public MVKEvent {

public:
	bool isSet() override;
	void signal(bool status) override MVK_EXCLUDES(_lock);
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff, bool status) override MVK_EXCLUDES(_lock);
	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff) override MVK_EXCLUDES(_lock);
	id<MTLSharedEvent> getMTLSharedEvent() override {
		_isExternallyShared.store(true, std::memory_order_release);
		return _mtlEvent;
	};
	MVKSemaphoreJournalInfo getJournalInfo() override MVK_EXCLUDES(_lock);

	MVKEventNative(MVKDevice* device,
				   const VkEventCreateInfo* pCreateInfo,
				   const VkExportMetalObjectCreateInfoEXT* pExportInfo,
				   const VkImportMetalSharedEventInfoEXT* pImportInfo);

	~MVKEventNative() override;

protected:
	id<MTLSharedEvent> _mtlEvent = nil;
	MVKUnfairLock _lock;
	uint64_t _targetValue MVK_GUARDED_BY(_lock) = 0;
	uint64_t _knownSignaledValue MVK_GUARDED_BY(_lock) = 0;
	std::atomic<bool> _isExternallyShared{false};
	bool _legacyEventEncode = false;
	bool _skipHostSignalFlush = false;
};


#pragma mark -
#pragma mark Support functions

/** Resets the specified fences. */
VkResult mvkResetFences(uint32_t fenceCount, const VkFence* pFences);

/**
 * Triage causal lever (MVK_DELAY_SIGNAL_MS / MVK_DELAY_SIGNAL_SCOPE /
 * MVK_DELAY_SIGNAL_AFTER_PRESENTS): sleep on the success path of a host-visible
 * completion wait. Scope bits: 1 = fences, 2 = timeline semaphores, 4 = present-wait.
 * Armed only after AFTER_PRESENTS frames were presented. No-op unless MS is set.
 */
void mvkDelaySignalVisibility(uint32_t scopeBit);

/** Advances the presented-frame count that arms the delay lever. */
void mvkNoteDelayLeverPresent();

/**
 * Frames presented so far. Diagnostics normalise per FRAME rather than per second —
 * a lever that changes frame rate otherwise fakes a change in any per-second rate.
 */
uint64_t mvkDelayLeverPresentCount();

/** 
 * Blocks the current thread until any or all of the specified 
 * fences have been signaled, or the specified timeout occurs.
 */
VkResult mvkWaitForFences(MVKDevice* device,
						  uint32_t fenceCount,
						  const VkFence* pFences,
						  VkBool32 waitAll,
						  uint64_t timeout = UINT64_MAX);

/** 
 * Blocks the current thread until any or all of the specified 
 * semaphores have been signaled at the specified values, or the
 * specified timeout occurs.
 */
VkResult mvkWaitSemaphores(MVKDevice* device,
						   const VkSemaphoreWaitInfo* pWaitInfo,
						   uint64_t timeout = UINT64_MAX);


#pragma mark -
#pragma mark MVKMetalCompiler

/**
 * Appends one Y observation record produced by MVKMetalCompiler::compile() to the journal obs
 * file (MVK_PRESENT_OBS_FILE). No-op for an empty record or an unarmed journal.
 *
 * ⚠ CALL THIS ONLY AFTER THE _completionLock SCOPE HAS ENDED. It does file I/O; compile() runs
 * entirely under a lock the Metal compile-completion handler also takes, so the record is
 * captured there and written here.
 */
void mvkEmitMetalCompileObs(const std::string& record);

#if MVK_ENABLE_TEST_KNOBS
/**
 * Writes one PCSER record (cumulative pipeline-cache archive serializations, asynchronous
 * post-compile archive adds, and synchronous pre-compile archive applies) to stderr. Test
 * observability only; defined only when MVK_ENABLE_TEST_KNOBS is set.
 *
 * ⚠ CALL THIS ONLY AFTER EVERY PIPELINE-CACHE LOCK SCOPE HAS ENDED. It does stdio I/O.
 */
void mvkEmitPipeCacheSerializeObs(uint64_t serializeCount, uint64_t asyncEnqueues, uint64_t syncApplies);
#endif

/**
 * Returns a standalone serial overcommit dispatch queue from a fixed 2-slot immortal pool
 * for asynchronous scalar sampler-record function-constant PSO specialization.
 */
dispatch_queue_t mvkGetSamplerSpecAsyncQueue(uint64_t hashKey);

/**
 * Buffers compile errors, warnings, and observation records produced while a caller holds a
 * mutex (such as MVKShaderLibraryHydrationGate::lock, _meshSlabLock, or liveCache->lock) so
 * logging, VkDebugUtilsMessengerEXT callbacks, and file I/O execute strictly outside locks.
 */
struct MVKDeferredCompileDiagnostics {
	struct Entry {
		MVKVulkanAPIDeviceObject* owner = nullptr;
		bool isWarningOnly = false;
		MVKConfigLogLevel logLevel = MVK_CONFIG_LOG_LEVEL_ERROR;
		std::string message;
	};
	MVKSmallVector<Entry, 2> entries;
	MVKSmallVector<std::string, 2> compileObs;
	MVKSmallVector<std::pair<const char*, std::string>, 2> fileObs;

	MVKDeferredCompileDiagnostics() = default;
	MVKDeferredCompileDiagnostics(const MVKDeferredCompileDiagnostics&) = delete;
	MVKDeferredCompileDiagnostics& operator=(const MVKDeferredCompileDiagnostics&) = delete;
	~MVKDeferredCompileDiagnostics();

	void recordDiagnostic(MVKVulkanAPIDeviceObject* owner, bool isWarningOnly, std::string message);
	void recordWarning(MVKVulkanAPIDeviceObject* owner, std::string message);
	void clearEntries();
	void appendFrom(MVKDeferredCompileDiagnostics& other);
	void emit();
};

/**
 * Abstract class that creates Metal objects that require compilation, such as
 * MTLShaderLibrary, MTLFunction, MTLRenderPipelineState and MTLComputePipelineState.
 *
 * Instances of this class are one-shot, and can only be used for a single compilation.
 */
class MVKMetalCompiler : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _owner->getVulkanAPIObject(); };

	/** If this object is waiting for compilation to complete, deletion will be deferred until then. */
	void destroy() override;


#pragma mark Construction

	MVKMetalCompiler(MVKVulkanAPIDeviceObject* owner) :
		MVKBaseDeviceObject(owner->getDevice()),
		_owner(owner),
		_mtlDevice([owner->getMTLDevice() retain]) {}

	~MVKMetalCompiler() override;

protected:
	// ⚠ THE LOCK ARRIVES ALREADY HELD AND IS STILL HELD ON RETURN (_blocker.wait_for()
	// re-acquires it), so EVERY LINE OF compile() RUNS UNDER _completionLock — a lock the Metal
	// compile-completion handler also takes. The Y observation record is therefore FORMATTED
	// here into obsOut and WRITTEN by the caller after its lock scope has ended, via
	// mvkEmitMetalCompileObs . Do not add I/O to this call chain.
	void compile(std::unique_lock<std::mutex>& lock, std::string& obsOut, dispatch_block_t block,
				 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);
	void beginAsyncCompile(dispatch_block_t block);
	void awaitCompile(std::unique_lock<std::mutex>& lock, std::string& obsOut,
					  MVKDeferredCompileDiagnostics& deferredDiag);
	uint64_t beginCallerHitTiming(uint64_t& outStartTime);
	void completeCallerHitLocked(uint64_t startTime, uint64_t compObsStartNs, std::string& obsOut);
	void completeAsyncCallerHitLocked(uint64_t startTime, uint64_t compObsStartNs);
	virtual void handleError();
	virtual void deferError(MVKDeferredCompileDiagnostics& diag);
	bool endCompile(NSError* compileError);
	bool markDestroyed();

	MVKVulkanAPIDeviceObject* _owner;
	id<MTLDevice> _mtlDevice = nil;
	NSError* _compileError = nil;
	uint64_t _startTime = 0;
	uint64_t _compObsStartNs = 0;
	bool _isCompileDone = false;
	bool _isDestroyed = false;
	std::mutex _completionLock;
	std::condition_variable _blocker;
	std::string _compilerType = "Unknown";
	MVKPerformanceTracker* _pPerformanceTracker = nullptr;
};

#pragma mark -
#pragma mark MVKDeferredOperation

/** The maximum number of function parameters for all functions added to MVKDeferredOperationFunctionPointer. */
static const int kMVKMaxDeferredFunctionParameters = 3;

/** Defines the function pointer for each dependent function. */
union MVKDeferredOperationFunctionPointer {
    // Empty until deferred functions from other extensions have been defined.
	// Planning to use std::functions
	// Each function should take a pointer to a MVKDeferredOperation instance, to allow
	// the function to call setMaxConcurrency() and setOperationResult(), and should
	// return a VkResult representing the value returned by vkDeferredOperationJoinKHR().
};

/** Indicates what kind of function is being deferred. */
enum MVKDeferredOperationFunctionType {
    // Empty until deferred functions from other extensions have been defined
};

/**
 * Holds and invokes a deferred operation.
 *
 * Deferred operations are added by as required by future extensions that require them,
 * and are implemented by each of those extensions as a function pointer added to
 * MVKDeferredOperationFunctionPointer, plus a corresponding type identifier added
 * to MVKDeferredOperationFunctionType.
 */
class MVKDeferredOperation : public MVKVulkanAPIDeviceObject {
public:
    VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DEFERRED_OPERATION_KHR; }
    
    VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT; }
    
    /** Begins executing the deferred operation on the current thread. */
    VkResult join();

	/** Gets the result of the execution of the deferred operation */
	VkResult getOperationResult();

	/**
	 * Sets the result of the execution of the deferred operation.
	 * Called from the function that is implementing the deferred operation.
	 */
	void setOperationResult(VkResult opResult);

    /** Gets the max number of threads that can execute the deferred operation concurrently. */
	uint32_t getMaxConcurrency();

	/**
	 * Sets the max number of threads that can execute the deferred operation concurrently.
	 * Called from the function that is implementing the deferred operation.
	 */
	void setMaxConcurrency(uint32_t maxConCurr);

	/**
	 * Sets the result of the execution of the deferred operation, and updates the max concurrently.
	 * Equivalent to calling setOperationResult() and setMaxConcurrency(), but with a single concurrency mutex lock.
	 * Called from the function that is implementing the deferred operation.
	 */
	void updateResults(VkResult opResult, uint32_t maxConCurr);

    /**
	 * Sets all the variables needed for a deferred operation.
	 * Called from the code that implements a deferred operation.
	 */
    void deferOperation(const MVKDeferredOperationFunctionPointer& pointer,
						MVKDeferredOperationFunctionType type,
						void** parameters,
						uint32_t paramCount);

#pragma mark Construction
    MVKDeferredOperation(MVKDevice* device) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}

	std::mutex _lock;
	MVKSmallVector<void*, kMVKMaxDeferredFunctionParameters>  _functionParameters;
	MVKDeferredOperationFunctionPointer _functionPointer = {};
	// ⚠ THIS INITIALIZER IS LOAD-BEARING AND WAS MISSING. join() switches on _functionType, its
	// only writer is deferOperation(), and deferOperation() has ZERO callers in the whole repo —
	// so every vkDeferredOperationJoinKHR read an INDETERMINATE value. Benign in effect today
	// (MVKDeferredOperationFunctionType is an empty enum and the switch has only a default arm)
	// but it is UB on a path any application can reach, and it is one word to close.
	MVKDeferredOperationFunctionType _functionType = {};
	VkResult _operationResult = VK_SUCCESS;
    uint32_t _maxConcurrency = 0;

};
