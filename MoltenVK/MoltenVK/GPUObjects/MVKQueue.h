/*
 * MVKQueue.h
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
#include "MVKCommandBuffer.h"
#include "MVKImage.h"
#include "MVKSync.h"
#include "MVKSmallVector.h"
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <memory>

#import <Metal/Metal.h>

class MVKQueue;
class MVKQueueSubmission;
class MVKQueueBindSparseSubmission;
class MVKPhysicalDevice;
class MVKGPUCaptureScope;


#pragma mark -
#pragma mark MVKQueueFamily

/** Represents a Vulkan queue family. */
class MVKQueueFamily : public MVKBaseObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _physicalDevice->getVulkanAPIObject(); }

	/** Returns the index of this queue family. */
	uint32_t getIndex() { return _queueFamilyIndex; }

	/** Populates the specified properties structure. */
	void getProperties(VkQueueFamilyProperties* queueProperties) {
		if (queueProperties) { *queueProperties = _properties; }
	}

	/** Returns the MTLCommandQueue at the specified index. */
	id<MTLCommandQueue> getMTLCommandQueue(uint32_t queueIndex);

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	/** Returns the cached Metal 4 command queue at the specified index for placement-sparse updates. */
	id<MTL4CommandQueue> getMTL4CommandQueue(uint32_t queueIndex);
#endif

	/** Constructs an instance with the specified index. */
	MVKQueueFamily(MVKPhysicalDevice* physicalDevice, uint32_t queueFamilyIndex, const VkQueueFamilyProperties* pProperties);

	~MVKQueueFamily() override;

protected:
	MVKPhysicalDevice* _physicalDevice;
    uint32_t _queueFamilyIndex;
	VkQueueFamilyProperties _properties;
	MVKSmallVector<id<MTLCommandQueue>, kMVKQueueCountPerQueueFamily> _mtlQueues;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	MVKSmallVector<id<MTL4CommandQueue>, kMVKQueueCountPerQueueFamily> _mtl4Queues;
#endif
	std::mutex _qLock;
};


#pragma mark -
#pragma mark MVKQueue

/** Represents a Vulkan queue. */
class MVKQueue : public MVKDispatchableVulkanAPIObject, public MVKDeviceTrackingMixin {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_QUEUE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_QUEUE_EXT; }

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _device->getInstance(); }

	/** Return the name of this queue. */
	const std::string& getName() { return _name; }

	/** Returns the queue family owning this queue. */
	MVKQueueFamily* getQueueFamily() const { return _queueFamily; }

	/** Returns the queue family index of this queue. */
	uint32_t getQueueFamilyIndex() const { return _queueFamily ? _queueFamily->getIndex() : 0u; }

	/** Returns the queue index within its queue family. */
	uint32_t getIndex() const { return _index; }

#pragma mark Queue submissions

	/** Submits the specified command buffers to the queue. */
	template <typename S>
	VkResult submit(uint32_t submitCount, const S* pSubmits, VkFence fence, MVKCommandUse cmdUse);

	/** Submits the specified presentation command to the queue. */
	VkResult submit(const VkPresentInfoKHR* pPresentInfo);

	/**
	 * Handles a vkQueueBindSparse() call. Metal has no sparse-buffer API, so the binds
	 * themselves cannot be performed, but the call still owes its synchronization: the
	 * fence and signal semaphores are signalled (honouring the waits) via empty queue
	 * submissions, so callers fail cleanly instead of deadlocking on them.
	 * See internal architecture.
	 */
	VkResult bindSparse(uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence);

	/** Block the current thread until this queue is idle. */
	VkResult waitIdle(MVKCommandUse cmdUse);

	/** Returns true when called from within a Metal command-buffer / MTL4 commit completion callback. */
	static bool isInCompletionCallback();

#pragma mark Metal

	/** Returns the Metal queue underlying this queue. */
	id<MTLCommandQueue> getMTLCommandQueue() { return _mtlQueue; }

	/** Returns a Metal command buffer from the Metal queue. */
	id<MTLCommandBuffer> getMTLCommandBuffer(MVKCommandUse cmdUse, bool retainRefs = false, bool attachDefaultErrorHandler = true);

	/** Attaches the standalone fault-diagnostic completion handler to mtlCmdBuff. */
	void attachCommandBufferErrorHandler(id<MTLCommandBuffer> mtlCmdBuff, MVKCommandBufferFaultSummary faultSummary);

	/** Logs diagnostics and applies device-loss policy for a faulted MTLCommandBuffer. */
	void handleMTLCommandBufferError(id<MTLCommandBuffer> mtlCmdBuff, const MVKCommandBufferFaultSummary* pSummary = nullptr);

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	/** Logs diagnostics and applies device-loss policy for a faulted MTL4 sparse queue commit. */
	void handleMTL4CommitError(id<MTL4CommitFeedback> feedback)
		API_AVAILABLE(macos(26.0), ios(26.0), tvos(26.0), visionos(26.0));
#endif

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	bool hasMTL3WorkSinceSparseSync() const { return _mtl3HasWorkSinceSparseSync.load(std::memory_order_acquire); }
	bool exchangeMTL3HasWorkSinceSparseSync(bool val) { return _mtl3HasWorkSinceSparseSync.exchange(val, std::memory_order_acq_rel); }
	void clearMTL3WorkSinceSparseSync() { _mtl3HasWorkSinceSparseSync.store(false, std::memory_order_release); }
	void noteMTL3WorkSubmitted() { _mtl3HasWorkSinceSparseSync.store(true, std::memory_order_release); }
	static constexpr uint32_t kMaxSparseQueues = kMVKQueueFamilyCount * kMVKQueueCountPerQueueFamily;
	uint32_t getSparseQueueSlot() const {
		return (_queueFamily ? _queueFamily->getIndex() : 0u) * kMVKQueueCountPerQueueFamily + _index;
	}
	uint64_t getConsumedSparseSeq(uint32_t srcSlot) const {
		return (srcSlot < kMaxSparseQueues) ? _consumedSparseSeqs[srcSlot].load(std::memory_order_acquire) : 0;
	}
	void advanceConsumedSparseSeq(uint32_t srcSlot, uint64_t seq) {
		if (srcSlot >= kMaxSparseQueues) { return; }
		uint64_t cur = _consumedSparseSeqs[srcSlot].load(std::memory_order_acquire);
		while (seq > cur && !_consumedSparseSeqs[srcSlot].compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	bool hasPendingTimelineWait() const {
		return _pendingTimelineWaitCount && _pendingTimelineWaitCount->load(std::memory_order_acquire) > 0;
	}
	std::shared_ptr<std::atomic<uint64_t>> getPendingTimelineWaitCounter() const { return _pendingTimelineWaitCount; }
	id<MTLCommandBuffer> createPreDrainMTLCommandBuffer();
	id<MTLSharedEvent> getSparseAliasEvent() const { return _sparseAliasEvent; }
	uint64_t allocateSparseAliasSeq() { return _sparseAliasSeq.fetch_add(1, std::memory_order_acq_rel) + 1; }
	id<MTLSharedEvent> getSparsePreDrainEvent() const { return _sparsePreDrainEvent; }
	std::mutex& getMTL3DrainMutex() MVK_RETURN_CAPABILITY(_mtl3DrainMutex) { return _mtl3DrainMutex; }
	void commitMTL3CommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool hasWaitSemaphores, uint64_t committedMetalFXSeq = 0) MVK_EXCLUDES(_mtl3DrainMutex);
	uint64_t allocateSparsePreDrainSeq() { return _sparsePreDrainSeq.fetch_add(1, std::memory_order_acq_rel) + 1; }
	uint64_t getLastWaitFreePreDrainSeq() const { return _lastWaitFreePreDrainSeq.load(std::memory_order_acquire); }
	void advanceLastWaitFreePreDrainSeq(uint64_t seq) {
		uint64_t cur = _lastWaitFreePreDrainSeq.load(std::memory_order_acquire);
		while (seq > cur && !_lastWaitFreePreDrainSeq.compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	id<MTLSharedEvent> getSparseSyncEvent() const { return _sparseSyncEvent; }
	uint64_t allocateSparseSyncSeq() { return _sparseSyncSeq.fetch_add(1, std::memory_order_acq_rel) + 1; }
	std::mutex& getSparseSeqCommitLock() MVK_RETURN_CAPABILITY(_sparseSeqCommitLock) { return _sparseSeqCommitLock; }
	void publishPendingSparseSeq(uint64_t seq) {
		uint64_t cur = _pendingSparseSeq.load(std::memory_order_acquire);
		while (seq > cur && !_pendingSparseSeq.compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	uint64_t getPendingSparseSeq() const { return _pendingSparseSeq.load(std::memory_order_acquire); }
	void publishNonTimelineBlockedSparseSeq(uint64_t seq) {
		uint64_t cur = _lastNonTimelineBlockedSparseSeq.load(std::memory_order_acquire);
		while (seq > cur && !_lastNonTimelineBlockedSparseSeq.compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	uint64_t getLastNonTimelineBlockedSparseSeq() const { return _lastNonTimelineBlockedSparseSeq.load(std::memory_order_acquire); }
	void notifySparseSeqFinished(uint64_t doneSeq) {
		uint64_t cur = _lastFinishedSparseSeq.load(std::memory_order_acquire);
		while (doneSeq > cur && !_lastFinishedSparseSeq.compare_exchange_weak(cur, doneSeq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	uint64_t getLastFinishedSparseSeq() const { return _lastFinishedSparseSeq.load(std::memory_order_acquire); }
	void recordTimelineWaitSparseSeq(uint64_t seq) {
		uint64_t cur = _lastTimelineWaitSparseSeq.load(std::memory_order_acquire);
		while (seq > cur && !_lastTimelineWaitSparseSeq.compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
	}
	void incrementPendingSparseTimelineWaits() { _pendingSparseTimelineWaitCount.fetch_add(1, std::memory_order_acq_rel); }
	void decrementPendingSparseTimelineWaits() { _pendingSparseTimelineWaitCount.fetch_sub(1, std::memory_order_acq_rel); }
	uint64_t getPendingSparseTimelineWaitCount() const { return _pendingSparseTimelineWaitCount.load(std::memory_order_acquire); }
	bool isSparseTimelineBlocked(uint64_t targetSeq) const {
		return _pendingSparseTimelineWaitCount.load(std::memory_order_acquire) > 0 &&
			   targetSeq > _lastNonTimelineBlockedSparseSeq.load(std::memory_order_acquire) &&
			   targetSeq <= _lastTimelineWaitSparseSeq.load(std::memory_order_acquire);
	}
	void incrementInFlightSparseSubmissions() { _inFlightSparseSubmits.fetch_add(1, std::memory_order_acq_rel); }
	void decrementInFlightSparseSubmissions() { _inFlightSparseSubmits.fetch_sub(1, std::memory_order_acq_rel); }
	bool hasInFlightSparseSubmissions() const { return _inFlightSparseSubmits.load(std::memory_order_acquire) > 0; }
#else
	bool hasMTL3WorkSinceSparseSync() const { return false; }
	bool exchangeMTL3HasWorkSinceSparseSync(bool val) { (void)val; return false; }
	void clearMTL3WorkSinceSparseSync() {}
	void noteMTL3WorkSubmitted() {}
	void commitMTL3CommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool hasWaitSemaphores, uint64_t committedMetalFXSeq = 0) {
		if (!mtlCmdBuff) { return; }
		[mtlCmdBuff commit];
		if (committedMetalFXSeq != 0u) {
			noteCommittedMetalFXPostEventSeq(committedMetalFXSeq, !hasWaitSemaphores);
		}
	}
	bool hasPendingTimelineWait() const { return false; }
	std::shared_ptr<std::atomic<uint64_t>> getPendingTimelineWaitCounter() const { return nullptr; }
	void incrementInFlightSparseSubmissions() {}
	void decrementInFlightSparseSubmissions() {}
	bool hasInFlightSparseSubmissions() const { return false; }
#endif

	/** Claims the per-encoder-kind consumer barrier for a target sparse resource-state epoch. */
	bool consumeSparseResourceStateBarrier(uint32_t encoderKind, uint64_t targetEpoch) {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
		if (encoderKind >= 4 || targetEpoch == 0) { return false; }
		uint64_t prev = _consumedSparseRSEpoch[encoderKind].load(std::memory_order_relaxed);
		while (prev < targetEpoch) {
			if (_consumedSparseRSEpoch[encoderKind].compare_exchange_weak(prev, targetEpoch, std::memory_order_acq_rel, std::memory_order_relaxed)) {
				return true;
			}
		}
#else
		(void)encoderKind;
		(void)targetEpoch;
#endif
		return false;
	}

	/** Read-only check for whether any render/compute/blit encoder kind still needs a sparse RS barrier for targetEpoch. */
	bool needsSparseResourceStateBarrierForMetalFX(uint64_t targetEpoch) const {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
		if (targetEpoch == 0u) { return false; }
		return (_consumedSparseRSEpoch[0].load(std::memory_order_acquire) < targetEpoch) ||
		       (_consumedSparseRSEpoch[1].load(std::memory_order_acquire) < targetEpoch) ||
		       (_consumedSparseRSEpoch[2].load(std::memory_order_acquire) < targetEpoch);
#else
		(void)targetEpoch;
		return false;
#endif
	}

	/** MetalFX: per-queue MTLEvent synchronization across post-encode consumers and CB boundaries. */
	id<MTLEvent> getMetalFXSyncEvent() { return _metalFXPostEventSync.getEvent(getMTLDevice()); }
	uint64_t allocateMetalFXSyncSeq() { return _metalFXPostEventSync.allocateSeq(); }
	void noteCommittedMetalFXPostEventSeq(uint64_t seq, bool isWaitFree) { _metalFXPostEventSync.noteCommitted(seq, isWaitFree); }
	bool hasCommittedMetalFXPostEventSeq() const { return _metalFXPostEventSync.hasCommitted(); }
	uint64_t peekCommittedMetalFXPostEventSeq() const { return _metalFXPostEventSync.peekCommitted(); }
	uint64_t getLastWaitFreeCommittedMetalFXSeq() const { return _metalFXPostEventSync.getLastWaitFreeCommitted(); }
	void encodeMetalFXPostEventWaitValue(id<MTLCommandBuffer> mtlCmdBuff, uint64_t seq);
	void encodePendingMetalFXPostEventWait(id<MTLCommandBuffer> mtlCmdBuff);

#pragma mark Barriers

	/** Lazily initializes (once per stage) and returns this queue's MTLFence for (stage, index). */
	id<MTLFence> getFence(MVKBarrierStage stage, int index);

	/** Returns the queue's persistent barrier fence slot state across submissions. */
	BarrierFenceSlots& getBarrierFenceSlots() { return _barrierFenceSlots; }

	/** Returns cached bitmask of MVKBarrierStage values that commands on this queue family can produce. */
	uint8_t getSupportedBarrierStageMask() const { return _supportedBarrierStageMask; }

	/** Returns bitmask of MVKBarrierStage canonical slot-0 fences already committed on this queue. */
	uint8_t getSeededCanonicalFenceMask() const { return _seededCanonicalFenceMask.load(std::memory_order_acquire); }

	/** Publishes canonical slot-0 fence stages committed on this queue's MTLCommandQueue. */
	void noteSeededCanonicalFences(uint8_t stageMask) {
		if (stageMask != 0u && (_seededCanonicalFenceMask.load(std::memory_order_relaxed) & stageMask) != stageMask) {
			_seededCanonicalFenceMask.fetch_or(stageMask, std::memory_order_release);
		}
	}

	/** Commits an ephemeral BlitEncoder seeding missing canonical slot-0 fences before an aborted non-empty prefilled CB commit. */
	void seedCanonicalSlot0FencesBeforeAbortCommit(uint8_t stageMask);

#pragma mark Construction
	
	/** Drains pending async execution queue dispatch jobs on this queue. */
	void waitExecQueueIdle();

	uint64_t acquireRetainTicket();
	void retainTicketRef(uint64_t ticket);
	void releaseRetainTicket(uint64_t ticket);
	uint64_t getHeadRetainTicket() const { return _headRetainTicket.load(std::memory_order_seq_cst); }
	uint64_t getCompletedRetainTicket() const { return _completedRetainTicket.load(std::memory_order_seq_cst); }

	/** Constructs an instance for the device and queue family. */
	MVKQueue(MVKDevice* device, MVKQueueFamily* queueFamily, uint32_t index, float priority, VkQueueGlobalPriority globalPriority);

	~MVKQueue() override;

    /**
     * Returns a reference to this object suitable for use as a Vulkan API handle.
     * This is the compliment of the getMVKQueue() method.
     */
    VkQueue getVkQueue() { return (VkQueue)getVkHandle(); }

    /**
     * Retrieves the MVKQueue instance referenced by the VkQueue handle.
     * This is the compliment of the getVkQueue() method.
     */
    static MVKQueue* getMVKQueue(VkQueue vkQueue) {
        return (MVKQueue*)getDispatchableObject(vkQueue);
    }

protected:
	friend class MVKQueueSubmission;
	friend class MVKQueueCommandBufferSubmission;
	friend class MVKQueueBindSparseSubmission;
	friend class MVKQueuePresentSurfaceSubmission;

	void propagateDebugName() override;
	void initName();
	void initExecQueue();
	void initMTLCommandQueue();
	void destroyExecQueue();
	VkResult submit(MVKQueueSubmission* qSubmit);
	NSString* getMTLCommandBufferLabel(MVKCommandUse cmdUse);

	MVKQueueFamily* _queueFamily;
	std::string _name;
	dispatch_queue_t _execQueue;
	std::mutex _execQueueMutex;
	std::condition_variable _execQueueConditionVariable;
	uint32_t _execQueueJobCount = 0;
	os_unfair_lock _retainTicketLock = OS_UNFAIR_LOCK_INIT;
	uint64_t _nextRetainTicket = 0;
	MVKSmallVector<std::pair<uint64_t, uint32_t>, 16> _liveRetainTickets;
	std::atomic<uint64_t> _headRetainTicket{0};
	std::atomic<uint64_t> _completedRetainTicket{0};
	id<MTLCommandQueue> _mtlQueue = nil;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	id<MTL4CommandQueue> _mtl4SparseQueue = nil;
	id<MTLSharedEvent> _sparseAliasEvent = nil;
	id<MTLSharedEvent> _sparsePreDrainEvent = nil;
	id<MTLSharedEvent> _sparseSyncEvent = nil;
	std::atomic<uint64_t> _sparseAliasSeq{0};
	std::atomic<uint64_t> _sparsePreDrainSeq{0};
	std::atomic<uint64_t> _sparseSyncSeq{0};
	std::mutex _sparseSeqCommitLock;
	std::mutex _mtl3DrainMutex MVK_ACQUIRED_AFTER(_sparseSeqCommitLock);
	std::atomic<uint64_t> _lastWaitFreePreDrainSeq{0};
	std::atomic<uint64_t> _pendingSparseSeq{0};
	std::atomic<uint64_t> _lastNonTimelineBlockedSparseSeq{0};
	std::atomic<uint64_t> _lastFinishedSparseSeq{0};
	std::atomic<uint64_t> _lastTimelineWaitSparseSeq{0};
	std::atomic<uint64_t> _pendingSparseTimelineWaitCount{0};
	std::atomic<uint64_t> _consumedSparseSeqs[kMaxSparseQueues] = {};
	std::atomic<uint64_t> _inFlightSparseSubmits{0};
	std::atomic<uint64_t> _consumedSparseRSEpoch[4] = {};
	std::atomic<bool> _mtl3HasWorkSinceSparseSync{false};
	std::shared_ptr<std::atomic<uint64_t>> _pendingTimelineWaitCount = std::make_shared<std::atomic<uint64_t>>(0);
#endif
	NSString* _mtlCmdBuffLabelBeginCommandBuffer = nil;
	NSString* _mtlCmdBuffLabelQueueSubmit = nil;
	NSString* _mtlCmdBuffLabelQueuePresent = nil;
	NSString* _mtlCmdBuffLabelDeviceWaitIdle = nil;
	NSString* _mtlCmdBuffLabelQueueWaitIdle = nil;
	NSString* _mtlCmdBuffLabelAcquireNextImage = nil;
	NSString* _mtlCmdBuffLabelInvalidateMappedMemoryRanges = nil;
	NSString* _mtlCmdBuffLabelCopyImageToMemory = nil;
	MVKGPUCaptureScope* _submissionCaptureScope = nil;
	id<MTLFence> _barrierFences[kMVKBarrierStageCount][kMVKBarrierFenceCount] = {};
	std::once_flag _barrierStageFencesOnce[kMVKBarrierStageCount];
	BarrierFenceSlots _barrierFenceSlots = [] {
		BarrierFenceSlots slots;
		slots.resetUnsignaled();
		return slots;
	}();
	struct MVKMetalFXPostEventSync {
		id<MTLEvent> _event = nil;
		std::once_flag _eventOnce;
		std::atomic<uint64_t> _seq{0};
		std::atomic<uint64_t> _committedSeq{0};
		std::atomic<uint64_t> _lastWaitFreeCommittedSeq{0};

		~MVKMetalFXPostEventSync();
		id<MTLEvent> getEvent(id<MTLDevice> mtlDev);
		uint64_t allocateSeq() { return _seq.fetch_add(1u, std::memory_order_acq_rel) + 1u; }
		void noteCommitted(uint64_t seq, bool isWaitFree) {
			if (seq == 0u) { return; }
			uint64_t cur = _committedSeq.load(std::memory_order_acquire);
			while (seq > cur && !_committedSeq.compare_exchange_weak(cur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
			if (isWaitFree) {
				uint64_t wfCur = _lastWaitFreeCommittedSeq.load(std::memory_order_acquire);
				while (seq > wfCur && !_lastWaitFreeCommittedSeq.compare_exchange_weak(wfCur, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {}
			}
		}
		uint64_t consumeCommitted() {
			if (_committedSeq.load(std::memory_order_acquire) == 0u) { return 0u; }
			return _committedSeq.exchange(0u, std::memory_order_acq_rel);
		}
		uint64_t peekCommitted() const { return _committedSeq.load(std::memory_order_acquire); }
		uint64_t getLastWaitFreeCommitted() const { return _lastWaitFreeCommittedSeq.load(std::memory_order_acquire); }
		bool hasCommitted() const { return _committedSeq.load(std::memory_order_acquire) != 0u; }
	};
	MVKMetalFXPostEventSync _metalFXPostEventSync;
	float _priority;
	VkQueueGlobalPriority _globalPriority;
	uint32_t _index;
	std::atomic<uint8_t> _seededCanonicalFenceMask{0};
	uint8_t _supportedBarrierStageMask = 0x3Fu;
};


#pragma mark -
#pragma mark MVKQueueSubmission

typedef struct MVKSemaphoreSubmitInfo {
private:
	MVKSemaphore* _semaphore;
public:
	uint64_t value;
	VkPipelineStageFlags2 stageMask;
	uint32_t deviceIndex;

	void encodeWait(id<MTLCommandBuffer> mtlCmdBuff);
	void encodeSignal(id<MTLCommandBuffer> mtlCmdBuff);
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	void encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue);
	void encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue);
#endif
	MVKSemaphore* getSemaphore() const { return _semaphore; }
	bool isBinarySemaphore() const {
		return _semaphore && _semaphore->getSemaphoreType() == VK_SEMAPHORE_TYPE_BINARY;
	}
	bool isTimelineSemaphore() const {
		return _semaphore && _semaphore->getSemaphoreType() == VK_SEMAPHORE_TYPE_TIMELINE;
	}
	void retainUnreadyBinarySignal() const {
		if (isBinarySemaphore()) { _semaphore->retainUnreadySignal(); }
	}
	void releaseUnreadyBinarySignal() const {
		if (isBinarySemaphore()) { _semaphore->releaseUnreadySignal(); }
	}
	bool hasUnsatisfiedTimelineWait() const {
		if (!_semaphore) { return false; }
		if (_semaphore->getSemaphoreType() == VK_SEMAPHORE_TYPE_TIMELINE) {
			id<MTLSharedEvent> shEv = _semaphore->getMTLSharedEvent();
			return !shEv || shEv.signaledValue < value;
		}
		return _semaphore->hasUnreadySignal();
	}

	/**
	 * Long-CB attribution: appends this semaphore's wait to the command buffer's journal, at
	 * position `afterEncoder` in its encoder stream. Must be called BEFORE encodeWait(), which
	 * consumes the value a binary MTLEvent semaphore waits on.
	 */
	void journalWait(MVKEncoderJournal* journal, uint32_t afterEncoder);

	MVKSemaphoreSubmitInfo(const VkSemaphoreSubmitInfo& semaphoreSubmitInfo);
	MVKSemaphoreSubmitInfo(const VkSemaphore semaphore, VkPipelineStageFlags stageMask);
	MVKSemaphoreSubmitInfo(const MVKSemaphoreSubmitInfo& other);
	MVKSemaphoreSubmitInfo& operator=(const MVKSemaphoreSubmitInfo& other);
	~MVKSemaphoreSubmitInfo();

} MVKSemaphoreSubmitInfo;

/** This is an abstract class for an operation that can be submitted to an MVKQueue. */
class MVKQueueSubmission : public MVKBaseDeviceObject, public MVKConfigurableMixin {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _queue->getVulkanAPIObject(); }

	/**
	 * Executes this action on the queue and then disposes of this instance.
	 *
	 * Upon completion of this function, no further calls should be made to this instance.
	 */
	virtual VkResult execute() = 0;

	/** Synchronously reserves a queue residency retain ticket before _execQueue dispatch. */
	virtual void armRetainTicket() {}

	MVKQueueSubmission(MVKQueue* queue,
					   uint32_t waitSemaphoreInfoCount,
					   const VkSemaphoreSubmitInfo* pWaitSemaphoreSubmitInfos);

	MVKQueueSubmission(MVKQueue* queue,
					   uint32_t waitSemaphoreCount,
					   const VkSemaphore* pWaitSemaphores,
					   const VkPipelineStageFlags* pWaitDstStageMask);

	~MVKQueueSubmission() override;

protected:
	friend class MVKQueue;

	virtual void finish() = 0;
	MVKDevice* getDevice() { return _queue->getDevice(); }
	bool hasAnyUnsatisfiedWait() const {
		if (mvkSparseTestForceWaitBlocked() && !_waitSemaphores.empty()) { return true; }
		for (const auto& ws : _waitSemaphores) {
			if (ws.hasUnsatisfiedTimelineWait()) { return true; }
		}
		return false;
	}

	MVKQueue* _queue;
	MVKSmallVector<MVKSemaphoreSubmitInfo> _waitSemaphores;
	uint64_t _creationTime;
};


#pragma mark -
#pragma mark MVKQueueCommandBufferSubmission

typedef struct MVKCommandBufferSubmitInfo {
	MVKCommandBuffer* commandBuffer;
	uint32_t deviceMask;

	MVKCommandBufferSubmitInfo(const VkCommandBufferSubmitInfo& commandBufferInfo);
	MVKCommandBufferSubmitInfo(VkCommandBuffer commandBuffer);

} MVKCommandBufferSubmitInfo;

/**
 * Submits an empty set of command buffers to the queue.
 * Used for fence-only command submissions.
 */
class MVKQueueCommandBufferSubmission : public MVKQueueSubmission {

public:
	VkResult execute() override;

	MVKQueueCommandBufferSubmission(MVKQueue* queue, 
									const VkSubmitInfo2* pSubmit,
									VkFence fence, 
									MVKCommandUse cmdUse);

	MVKQueueCommandBufferSubmission(MVKQueue* queue, 
									const VkSubmitInfo* pSubmit,
									VkFence fence,
									MVKCommandUse cmdUse);

	~MVKQueueCommandBufferSubmission() override;

	void armRetainTicket() override;

protected:
	friend MVKCommandBuffer;
	friend MVKCommandEncoder;

	friend class MVKDevice;
	id<MTLCommandBuffer> getActiveMTLCommandBuffer();
	void setActiveMTLCommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool isPrefilled = false);
	void clearActiveCBIsPrefilled() { _activeCBIsPrefilled = false; }
	VkResult commitActiveMTLCommandBuffer(bool signalCompletion = false);
	id<MTLCommandBuffer> splitActiveMTLCommandBufferForSparseAlias();
	void releaseAsyncExecUnreadySignals();
	void releaseTimelineUnreadySignals();
	void finish() override;
	virtual void submitCommandBuffers() {}

	MVKCommandEncodingContext _encodingContext;
	MVKSmallVector<MVKSemaphoreSubmitInfo> _signalSemaphores;
	MVKFence* _fence = nullptr;
	id<MTLCommandBuffer> _activeMTLCommandBuffer = nil;
	MVKCommandUse _commandUse = kMVKCommandUseNone;
	bool _emulatedWaitDone = false;		//Used to track if we've already waited for emulated semaphores.
	bool _activeCBIsPrefilled = false;
	bool _hasUnreadyWait = false;
	bool _asyncExecHeldUnreadySignals = false;
	bool _timelineHeldUnreadySignals = false;
	uint64_t _retainTicket = 0;
};


/**
 * Submits the commands in a set of command buffers to the queue.
 * Template class to balance vector pre-allocations between very common low counts and fewer larger counts.
 */
template <size_t N>
class MVKQueueFullCommandBufferSubmission : public MVKQueueCommandBufferSubmission {

public:
	MVKQueueFullCommandBufferSubmission(MVKQueue* queue, 
										const VkSubmitInfo2* pSubmit,
										VkFence fence,
										MVKCommandUse cmdUse);

	MVKQueueFullCommandBufferSubmission(MVKQueue* queue, 
										const VkSubmitInfo* pSubmit,
										VkFence fence,
										MVKCommandUse cmdUse);

protected:
	void submitCommandBuffers() override;

	MVKSmallVector<MVKCommandBufferSubmitInfo, N> _cmdBuffers;
};


#pragma mark -
#pragma mark MVKQueueBindSparseSubmission

struct MVKSparseMemoryBindCopy {
	VkDeviceSize resourceOffset = 0;
	VkDeviceSize size = 0;
	MVKDeviceMemory* mvkMem = nullptr;
	VkDeviceSize memoryOffset = 0;
	VkSparseMemoryBindFlags flags = 0;
};

struct MVKSparseBufferBindCopy {
	MVKBuffer* mvkBuff = nullptr;
	MVKSmallVector<MVKSparseMemoryBindCopy, 4> binds;
};

struct MVKSparseImageOpaqueBindCopy {
	MVKImage* mvkImg = nullptr;
	MVKSmallVector<MVKSparseMemoryBindCopy, 4> binds;
};

struct MVKSparseImageMemoryBindCopy {
	VkImageSubresource subresource = {};
	VkOffset3D offset = {};
	VkExtent3D extent = {};
	MVKDeviceMemory* mvkMem = nullptr;
	VkDeviceSize memoryOffset = 0;
	VkSparseMemoryBindFlags flags = 0;
};

struct MVKSparseImageBindCopy {
	MVKImage* mvkImg = nullptr;
	MVKSmallVector<MVKSparseImageMemoryBindCopy, 4> binds;
};

/** Executes a single VkBindSparseInfo batch on a queue's Metal 4 placement-sparse queue. */
class MVKQueueBindSparseSubmission : public MVKQueueSubmission {

public:
	VkResult execute() override;

	MVKQueueBindSparseSubmission(MVKQueue* queue,
								 const VkBindSparseInfo* pBindInfos,
								 uint32_t bindInfoCount,
								 VkFence fence);

	~MVKQueueBindSparseSubmission() override;

protected:
	void armRetainTicket() override;
	void finish() override;
	void releaseAsyncExecUnreadySignals();
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	static void encodeOpaqueSparsePreFlush(void* raw, id<MTLCommandBuffer> preFlushCB);
#endif

	MVKSmallVector<MVKSemaphoreSubmitInfo> _signalSemaphores;
	MVKSmallVector<MVKSparseBufferBindCopy, 2> _bufferBinds;
	MVKSmallVector<MVKSparseImageOpaqueBindCopy, 2> _imageOpaqueBinds;
	MVKSmallVector<MVKSparseImageBindCopy, 2> _imageBinds;
	MVKFence* _fence = nullptr;
	uint64_t _retainTicket = 0;
	uint64_t _doneSeq = 0;
	bool _timelineBlocked = false;
	bool _registeredAsyncFinish = false;
	bool _asyncExecHeldUnreadySignals = false;
	bool _timelineHeldUnreadySignals = false;
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	id<MTL4CommandAllocator> _cmdAllocator4 = nil;
	id<MTL4CommandBuffer> _cmdBuffer4 = nil;
#endif
};


#pragma mark -
#pragma mark MVKQueuePresentSurfaceSubmission

/** Presents a swapchain surface image to the OS. */
class MVKQueuePresentSurfaceSubmission : public MVKQueueSubmission {

public:
	VkResult execute() override;

	MVKQueuePresentSurfaceSubmission(MVKQueue* queue,
									 const VkPresentInfoKHR* pPresentInfo);

	~MVKQueuePresentSurfaceSubmission() override;

protected:
	void finish() override;

	MVKSmallVector<MVKImagePresentInfo, 4> _presentInfo;
};

