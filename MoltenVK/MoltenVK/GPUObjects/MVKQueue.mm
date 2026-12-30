/*
 * MVKQueue.mm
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
#include "MVKInstance.h"
#include "MVKQueue.h"
#include "MVKSurface.h"
#include "MVKSwapchain.h"
#include "MVKBuffer.h"
#include "MVKDeviceMemory.h"
#include "MVKSync.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "MVKGPUCapture.h"
#include "MVKTestKnobs.h"
#include <chrono>
#include <cmath>
#include <pthread.h>

using namespace std;


#pragma mark -
#pragma mark MVKQueueFamily

// MTLCommandQueues are cached in MVKQueueFamily/MVKPhysicalDevice because they are very
// limited in number. An app that creates multiple VkDevices over time (such as a test suite)
// will soon find 15 second delays when creating subsequent MTLCommandQueues.
id<MTLCommandQueue> MVKQueueFamily::getMTLCommandQueue(uint32_t queueIndex) {
	lock_guard<mutex> lock(_qLock);
	id<MTLCommandQueue> mtlQ = _mtlQueues[queueIndex];
	if ( !mtlQ ) {
		@autoreleasepool {		// Catch any autoreleased objects created during MTLCommandQueue creation
			uint32_t maxCmdBuffs = getMVKConfig().maxActiveMetalCommandBuffersPerQueue;
			mtlQ = [_physicalDevice->getMTLDevice() newCommandQueueWithMaxCommandBufferCount: maxCmdBuffs];		// retained
			_mtlQueues[queueIndex] = mtlQ;
		}
	}
	return mtlQ;
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
id<MTL4CommandQueue> MVKQueueFamily::getMTL4CommandQueue(uint32_t queueIndex) {
	lock_guard<mutex> lock(_qLock);
	id<MTL4CommandQueue> mtl4Q = _mtl4Queues[queueIndex];
	if ( !mtl4Q ) {
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			@autoreleasepool {
				id<MTLDevice> mtlDev = _physicalDevice->getMTLDevice();
				if ([mtlDev respondsToSelector: @selector(newMTL4CommandQueue)]) {
					mtl4Q = [mtlDev newMTL4CommandQueue];		// retained
					_mtl4Queues[queueIndex] = mtl4Q;
				}
			}
		}
	}
	return mtl4Q;
}
#endif

MVKQueueFamily::MVKQueueFamily(MVKPhysicalDevice* physicalDevice, uint32_t queueFamilyIndex, const VkQueueFamilyProperties* pProperties) {
	_physicalDevice = physicalDevice;
	_queueFamilyIndex = queueFamilyIndex;
	_properties = *pProperties;
	_mtlQueues.assign(_properties.queueCount, nil);
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	_mtl4Queues.assign(_properties.queueCount, nil);
#endif
}

MVKQueueFamily::~MVKQueueFamily() {
	mvkReleaseContainerContents(_mtlQueues);
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	mvkReleaseContainerContents(_mtl4Queues);
#endif
}


#pragma mark -
#pragma mark MVKQueue

void MVKQueue::propagateDebugName() { setMetalObjectDebugLabel(_mtlQueue); }


#pragma mark Queue submissions

// Execute the queue submission under an autoreleasepool to ensure transient Metal objects are autoreleased.
// This is critical for apps that don't use standard OS autoreleasing runloop threading.
static inline VkResult execute(MVKQueueSubmission* qSubmit) { @autoreleasepool { return qSubmit->execute(); } }

// Executes the submmission, either immediately, or by dispatching to an execution queue.
// Submissions to the execution queue are wrapped in a dedicated autoreleasepool.
// Relying on the dispatch queue to find time to drain the autoreleasepool can
// result in significant memory creep under heavy workloads.
VkResult MVKQueue::submit(MVKQueueSubmission* qSubmit) {
	if ( !qSubmit ) { return VK_SUCCESS; }     // Ignore nils

	if (_device->getConfigurationResult() != VK_SUCCESS) {
		VkResult cfgRslt = _device->getConfigurationResult();
		qSubmit->destroy();
		return cfgRslt;
	}

	if (_device->needsHighWaterGPUIntervalFlush()) {
		_device->flushGPUQueueIntervals(false);
	}

	// Extract result before submission to avoid race condition with early destruction
	// Submit regardless of config result, to ensure submission semaphores and fences are signalled.
	// The submissions will ensure a misconfiguration will be safe to execute.
	VkResult rslt = qSubmit->getConfigurationResult();
	qSubmit->armRetainTicket();
	if (_execQueue) {
		std::unique_lock lock(_execQueueMutex);
		_execQueueJobCount++;

		dispatch_async(_execQueue, ^{
			execute(qSubmit);

			std::unique_lock execLock(_execQueueMutex);
			if (!--_execQueueJobCount)
				_execQueueConditionVariable.notify_all();
		} );
	} else {
		rslt = execute(qSubmit);
	}
	return rslt;
}

static inline uint32_t getCommandBufferCount(const VkSubmitInfo2* pSubmitInfo) { return pSubmitInfo->commandBufferInfoCount; }
static inline uint32_t getCommandBufferCount(const VkSubmitInfo* pSubmitInfo) { return pSubmitInfo->commandBufferCount; }

template <typename S>
VkResult MVKQueue::submit(uint32_t submitCount, const S* pSubmits, VkFence fence, MVKCommandUse cmdUse) {

    // Fence-only submission
    if (submitCount == 0 && fence) {
        return submit(new MVKQueueCommandBufferSubmission(this, (S*)nullptr, fence, cmdUse));
    }

    VkResult rslt = VK_SUCCESS;
    for (uint32_t sIdx = 0; sIdx < submitCount; sIdx++) {
        VkFence fenceOrNil = (sIdx == (submitCount - 1)) ? fence : VK_NULL_HANDLE; // last one gets the fence

		const S* pVkSub = &pSubmits[sIdx];
		MVKQueueCommandBufferSubmission* mvkSub;
		uint32_t cbCnt = getCommandBufferCount(pVkSub);
		if (cbCnt <= 1) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<1>(this, pVkSub, fenceOrNil, cmdUse);
		} else if (cbCnt <= 16) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<16>(this, pVkSub, fenceOrNil, cmdUse);
		} else if (cbCnt <= 32) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<32>(this, pVkSub, fenceOrNil, cmdUse);
		} else if (cbCnt <= 64) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<64>(this, pVkSub, fenceOrNil, cmdUse);
		} else if (cbCnt <= 128) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<128>(this, pVkSub, fenceOrNil, cmdUse);
		} else if (cbCnt <= 256) {
			mvkSub = new MVKQueueFullCommandBufferSubmission<256>(this, pVkSub, fenceOrNil, cmdUse);
		} else {
			mvkSub = new MVKQueueFullCommandBufferSubmission<512>(this, pVkSub, fenceOrNil, cmdUse);
		}

        VkResult subRslt = submit(mvkSub);
        if (rslt == VK_SUCCESS) { rslt = subRslt; }
    }
    return rslt;
}

// Concrete implementations of templated MVKQueue::submit().
template VkResult MVKQueue::submit(uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence, MVKCommandUse cmdUse);
template VkResult MVKQueue::submit(uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence, MVKCommandUse cmdUse);

VkResult MVKQueue::submit(const VkPresentInfoKHR* pPresentInfo) {
	return submit(new MVKQueuePresentSurfaceSubmission(this, pPresentInfo));
}

// Each batch becomes a zero-command-buffer submission carrying the same waits and signals;
// a VkTimelineSemaphoreSubmitInfo on the batch's pNext chain is forwarded (it is equally
// valid on VkSubmitInfo, and carries the wait/signal values). The binds themselves cannot
// be performed — Metal has no sparse-buffer API — so any batch that actually requests
// binds still fails with VK_ERROR_FEATURE_NOT_PRESENT, but only after the sync objects
// have been queued for signalling: a failed bind must not strand its waiters.
VkResult MVKQueue::bindSparse(uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (_device->getPhysicalDevice()->getMetalFeatures()->placementSparse) {
#if MVK_ENABLE_TEST_KNOBS
		if (mvkSparseTestNoSyncBridge() && bindInfoCount > 0) {
			VkResult sigRslt = VK_SUCCESS;
			for (uint32_t i = 0; i < bindInfoCount; i++) {
				const VkBindSparseInfo& bsi = pBindInfo[i];
				MVKSmallVector<VkPipelineStageFlags, 16> waitStages;
				waitStages.assign(bsi.waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
				VkSubmitInfo si = {};
				si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
				for (const auto* next = (const VkBaseInStructure*)bsi.pNext; next; next = next->pNext) {
					if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) { si.pNext = next; break; }
				}
				si.waitSemaphoreCount = bsi.waitSemaphoreCount;
				si.pWaitSemaphores = bsi.pWaitSemaphores;
				si.pWaitDstStageMask = waitStages.data();
				si.signalSemaphoreCount = bsi.signalSemaphoreCount;
				si.pSignalSemaphores = bsi.pSignalSemaphores;
				VkResult subRslt = submit(1, &si, (i == bindInfoCount - 1) ? fence : VK_NULL_HANDLE, kMVKCommandUseQueueSubmit);
				if (sigRslt == VK_SUCCESS) { sigRslt = subRslt; }
			}
			(void)sigRslt;
			return reportError(VK_ERROR_DEVICE_LOST,
							   "vkQueueBindSparse(): Cross-queue MTL4 sparse sync bridge disabled by MVK_SPARSE_TEST_NO_SYNC_BRIDGE.");
		}
#endif
		if (bindInfoCount == 0) {
			return fence ? submit(0, (const VkSubmitInfo*)nullptr, fence, kMVKCommandUseQueueSubmit) : VK_SUCCESS;
		}
		VkResult rslt = VK_SUCCESS;
		uint32_t i = 0;
		while (i < bindInfoCount) {
			uint32_t spanEnd = i + 1;
			if (!mvkSparseTestNoBatchCoalesce()) {
				while (spanEnd < bindInfoCount &&
					   pBindInfo[spanEnd - 1].signalSemaphoreCount == 0 &&
					   pBindInfo[spanEnd].waitSemaphoreCount == 0) {
					spanEnd++;
				}
			}
			VkFence batchFence = (spanEnd == bindInfoCount) ? fence : VK_NULL_HANDLE;
			VkResult subRslt = submit(new MVKQueueBindSparseSubmission(this, &pBindInfo[i], spanEnd - i, batchFence));
			if (rslt == VK_SUCCESS) { rslt = subRslt; }
			i = spanEnd;
		}
		return rslt;
	}
#endif

	VkResult sigRslt = VK_SUCCESS;
	bool hasBinds = false;

	if (bindInfoCount == 0) {
		if (fence) { sigRslt = submit(0, (const VkSubmitInfo*)nullptr, fence, kMVKCommandUseQueueSubmit); }
	} else {
		for (uint32_t i = 0; i < bindInfoCount; i++) {
			const VkBindSparseInfo& bsi = pBindInfo[i];
			hasBinds = hasBinds || bsi.bufferBindCount || bsi.imageOpaqueBindCount || bsi.imageBindCount;

			MVKSmallVector<VkPipelineStageFlags, 16> waitStages;
			waitStages.assign(bsi.waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

			VkSubmitInfo si = {};
			si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
			for (const auto* next = (const VkBaseInStructure*)bsi.pNext; next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) { si.pNext = next; break; }
			}
			si.waitSemaphoreCount = bsi.waitSemaphoreCount;
			si.pWaitSemaphores = bsi.pWaitSemaphores;
			si.pWaitDstStageMask = waitStages.data();
			si.signalSemaphoreCount = bsi.signalSemaphoreCount;
			si.pSignalSemaphores = bsi.pSignalSemaphores;

			VkResult subRslt = submit(1, &si, (i == bindInfoCount - 1) ? fence : VK_NULL_HANDLE, kMVKCommandUseQueueSubmit);
			if (sigRslt == VK_SUCCESS) { sigRslt = subRslt; }
		}
	}

	// Under MVK_CONFIG_EMULATE_SPARSE_BINDING sparse buffers are fully resident from
	// creation, so the binds have nothing left to do and the call succeeds as the
	// signalling no-op above. Without it, requested binds were refused: report so.
	if (hasBinds && !getMVKConfig().emulateSparseBinding) {
		return reportError(VK_ERROR_FEATURE_NOT_PRESENT,
						   "vkQueueBindSparse(): Sparse binding is not supported. The fence and"
						   " signal semaphores have been signaled, but no memory was bound.");
	}
	return sigRslt;
}

static const void* const kMVKQueueExecSpecificKey = &kMVKQueueExecSpecificKey;
static thread_local uint32_t tMVKInCompletionCallbackDepth = 0;

struct MVKCompletionCallbackScope {
	MVKCompletionCallbackScope()  { ++tMVKInCompletionCallbackDepth; }
	~MVKCompletionCallbackScope() { --tMVKInCompletionCallbackDepth; }
	MVKCompletionCallbackScope(const MVKCompletionCallbackScope&) = delete;
	MVKCompletionCallbackScope& operator=(const MVKCompletionCallbackScope&) = delete;
};

bool MVKQueue::isInCompletionCallback() {
	return tMVKInCompletionCallbackDepth > 0;
}

void MVKQueue::waitExecQueueIdle() {
	if (_execQueue) {
		if (dispatch_get_specific(kMVKQueueExecSpecificKey) == this ||
			tMVKInCompletionCallbackDepth > 0) {
			return;
		}
		std::unique_lock lock(_execQueueMutex);
		while (_execQueueJobCount)
			_execQueueConditionVariable.wait(lock);
	}
}

VkResult MVKQueue::waitIdle(MVKCommandUse cmdUse) {
	if (isInCompletionCallback()) {
		return _device ? _device->getConfigurationResult() : VK_SUCCESS;
	}
	waitExecQueueIdle();
	if (_device && _device->getConfigurationResult() != VK_SUCCESS) {
		return _device->getConfigurationResult();
	}
	@autoreleasepool {
		auto* mtlCmdBuff = getMTLCommandBuffer(cmdUse);
		if (mtlCmdBuff) {
			encodePendingMetalFXPostEventWait(mtlCmdBuff);
			[mtlCmdBuff commit];
			[mtlCmdBuff waitUntilCompleted];
		}
	}
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (_device && hasInFlightSparseSubmissions()) {
		_device->waitForQueueSparseHostFinish(this);
	}
#endif
	// Every prior Metal command buffer on this queue has completed; restore updateDirtyBits
	// while preserving monotonic update[] slots and promoted wait[][] rows across waitIdle.
	if (_device && !_device->isBarrierTestGlobalFences()) {
		_barrierFenceSlots.crossSubmitRotateMask |= ~_barrierFenceSlots.updateDirtyBits;
		_barrierFenceSlots.updateDirtyBits = ~0u;
	}
	return _device->getConfigurationResult();
}

id<MTLCommandBuffer> MVKQueue::getMTLCommandBuffer(MVKCommandUse cmdUse, bool retainRefs, bool attachDefaultErrorHandler) {
	id<MTLCommandBuffer> mtlCmdBuff = nil;
	uint64_t startTime = getPerformanceTimestamp();

	MTLCommandBufferDescriptor* mtlCmdBuffDesc = [MTLCommandBufferDescriptor new];	// temp retain
	mtlCmdBuffDesc.retainedReferences = retainRefs || getMVKConfig().retainCbReferences;
	// mvkEncoderJournalArmed(): the long-command-buffer journal writes Metal's per-encoder fault
	// state into the obs FILE (the X.f lines below), because the MVKLogInfo report this knob was
	// added for goes to stderr, which GUI launches discard — the earlier
	// path-tracing captures had a killed command buffer and no way to say which encoder of it
	// faulted. MEASURED: on a 330-encoder command buffer of alternating
	// kinds the option costs +0.09 ms of CPU encode and nothing on the GPU; on a run of identical
	// compute encoders it costs ~1.2 us of GPU each, because Metal stops coalescing them.
	if (getMVKConfig().debugMode || getMVKConfig().cbErrorAttribution || mvkEncoderJournalArmed()) {
		mtlCmdBuffDesc.errorOptions |= MTLCommandBufferErrorOptionEncoderExecutionStatus;
		// One-time proof the knob's env plumbing reached this process — its
		// absence in a run's log means the option was never applied, so missing
		// encoder infos on a fault would say nothing about the OS's behavior.
		static std::atomic<bool> attribLogged{false};
		if (!attribLogged.exchange(true, std::memory_order_relaxed)) {
			MVKLogInfo("CB error attribution active (encoder execution status requested on all MTLCommandBuffers).");
		}
	}
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	noteMTL3WorkSubmitted();
#endif
	mtlCmdBuff = [_mtlQueue commandBufferWithDescriptor: mtlCmdBuffDesc];
	[mtlCmdBuffDesc release];														// temp release

	// Commit any batched residency set changes now, so that everything referenced
	// indirectly (argument buffers, device addresses, acceleration structures) by
	// the time this command buffer is committed is resident.
	_device->flushResidencySet();

	addPerformanceInterval(getPerformanceStats().queue.retrieveMTLCommandBuffer, startTime);
	NSString* mtlCmdBuffLabel = getMTLCommandBufferLabel(cmdUse);
	if (mtlCmdBuff) {
		setMetalObjectLabel(mtlCmdBuff, mtlCmdBuffLabel);
		if (attachDefaultErrorHandler) {
			attachCommandBufferErrorHandler(mtlCmdBuff, {});
		}
	} else {
		reportError(VK_ERROR_OUT_OF_POOL_MEMORY, "%s could not be acquired.", mtlCmdBuffLabel.UTF8String ?: "");
	}
	return mtlCmdBuff;
}

void MVKQueue::attachCommandBufferErrorHandler(id<MTLCommandBuffer> mtlCmdBuff, MVKCommandBufferFaultSummary faultSummary) {
	if (!mtlCmdBuff) { return; }
	MVKDevice* mvkDev = _device;
	retain();
	mvkDev->beginAsyncCompletion();
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
		if (mtlCB.status == MTLCommandBufferStatusError) {
			this->handleMTLCommandBufferError(mtlCB, &faultSummary);
		}
		this->release();
		mvkDev->endAsyncCompletion();
	}];
}

NSString* MVKQueue::getMTLCommandBufferLabel(MVKCommandUse cmdUse) {
#define CASE_GET_LABEL(cu)  \
	case kMVKCommandUse ##cu:  \
		if ( !_mtlCmdBuffLabel ##cu ) { _mtlCmdBuffLabel ##cu = [[NSString stringWithFormat: @"%s MTLCommandBuffer on Queue %d-%d", mvkVkCommandName(kMVKCommandUse ##cu), _queueFamily->getIndex(), _index] retain]; }  \
		return _mtlCmdBuffLabel ##cu

	switch (cmdUse) {
		CASE_GET_LABEL(BeginCommandBuffer);
		CASE_GET_LABEL(QueueSubmit);
		CASE_GET_LABEL(QueuePresent);
		CASE_GET_LABEL(QueueWaitIdle);
		CASE_GET_LABEL(DeviceWaitIdle);
		CASE_GET_LABEL(AcquireNextImage);
		CASE_GET_LABEL(InvalidateMappedMemoryRanges);
		CASE_GET_LABEL(CopyImageToMemory);
		default:
			MVKAssert(false, "Uncached MTLCommandBuffer label for command use %s.", mvkVkCommandName(cmdUse));
			return [NSString stringWithFormat: @"%s MTLCommandBuffer on Queue %d-%d", mvkVkCommandName(cmdUse), _queueFamily->getIndex(), _index];
	}
#undef CASE_GET_LABEL
}

static const char* mvkStringFromMTLCommandBufferError(NSInteger code) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	switch (code) {
		case MTLCommandBufferErrorNone:            return "MTLCommandBufferErrorNone";
		case MTLCommandBufferErrorInternal:        return "MTLCommandBufferErrorInternal";
		case MTLCommandBufferErrorTimeout:         return "MTLCommandBufferErrorTimeout";
		case MTLCommandBufferErrorPageFault:       return "MTLCommandBufferErrorPageFault";
		case MTLCommandBufferErrorAccessRevoked:   return "MTLCommandBufferErrorAccessRevoked";
		case MTLCommandBufferErrorNotPermitted:    return "MTLCommandBufferErrorNotPermitted";
		case MTLCommandBufferErrorOutOfMemory:     return "MTLCommandBufferErrorOutOfMemory";
		case MTLCommandBufferErrorInvalidResource: return "MTLCommandBufferErrorInvalidResource";
		case MTLCommandBufferErrorMemoryless:      return "MTLCommandBufferErrorMemoryless";
#if MVK_MACOS && !MVK_MACCAT
		case MTLCommandBufferErrorDeviceRemoved:   return "MTLCommandBufferErrorDeviceRemoved";
#endif
		case MTLCommandBufferErrorStackOverflow:   return "MTLCommandBufferErrorStackOverflow";
		default:                                   return "MTLCommandBufferErrorUnknown";
	}
#pragma clang diagnostic pop
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
static const char* mvkStringFromMTL4CommandQueueError(NSInteger code)
	API_AVAILABLE(macos(26.0), ios(26.0), tvos(26.0), visionos(26.0)) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	switch (code) {
		case MTL4CommandQueueErrorNone:          return "MTL4CommandQueueErrorNone";
		case MTL4CommandQueueErrorTimeout:       return "MTL4CommandQueueErrorTimeout";
		case MTL4CommandQueueErrorNotPermitted:  return "MTL4CommandQueueErrorNotPermitted";
		case MTL4CommandQueueErrorOutOfMemory:   return "MTL4CommandQueueErrorOutOfMemory";
		case MTL4CommandQueueErrorDeviceRemoved: return "MTL4CommandQueueErrorDeviceRemoved";
		case MTL4CommandQueueErrorAccessRevoked: return "MTL4CommandQueueErrorAccessRevoked";
		case MTL4CommandQueueErrorInternal:      return "MTL4CommandQueueErrorInternal";
		default:                                 return "MTL4CommandQueueErrorUnknown";
	}
#pragma clang diagnostic pop
}
#endif

static void mvkFormatNSErrorChain(NSError* err, char* buf, size_t cap) {
	if (!buf || cap == 0) { return; }
	buf[0] = '\0';
	size_t used = 0;
	NSError* cur = err;
	for (uint32_t depth = 0; depth < 4 && cur; depth++) {
		id nextObj = cur.userInfo[NSUnderlyingErrorKey];
		if (![nextObj isKindOfClass:[NSError class]]) { break; }
		NSError* next = (NSError*)nextObj;
		if (next == cur) { break; }
		const char* dom = next.domain.UTF8String ?: "";
		const char* desc = next.localizedDescription.UTF8String ?: "";
		int n = snprintf(buf + used, cap - used, "%s%s(%li):%s",
						 (used > 0 ? " -> " : ""), dom, (long)next.code, desc);
		if (n <= 0) { break; }
		used = ((size_t)n < cap - used) ? (used + (size_t)n) : (cap - 1);
		if (used + 1 >= cap) { break; }
		cur = next;
	}
}

static void mvkFormatMTLTiming(const char* prefix, CFTimeInterval start, CFTimeInterval end, char* buf, size_t cap) {
	if (!buf || cap == 0) { return; }
	if (!std::isfinite(start) || start <= 0.0) {
		snprintf(buf, cap, "%s_never_started=1", prefix);
	} else if (!std::isfinite(end) || end <= start) {
		snprintf(buf, cap, "%s_started_no_end=1", prefix);
	} else {
		snprintf(buf, cap, "%s_ms=%.2f", prefix, (end - start) * 1000.0);
	}
}

static const char* mvkStringFromMTLCommandEncoderErrorState(MTLCommandEncoderErrorState errState) {
	switch (errState) {
		case MTLCommandEncoderErrorStateUnknown:   return "unknown";
		case MTLCommandEncoderErrorStateAffected:  return "affected";
		case MTLCommandEncoderErrorStateCompleted: return "completed";
		case MTLCommandEncoderErrorStateFaulted:   return "faulted";
		case MTLCommandEncoderErrorStatePending:   return "pending";
	}
	return "unknown";
}

void MVKQueue::handleMTLCommandBufferError(id<MTLCommandBuffer> mtlCmdBuff, const MVKCommandBufferFaultSummary* pSummary) {
	if (!mtlCmdBuff || mtlCmdBuff.status != MTLCommandBufferStatusError) { return; }
	MVKCompletionCallbackScope completionScope;
	@autoreleasepool {
		NSError* err = mtlCmdBuff.error;
		const NSInteger errCode = err ? err.code : 0;
		const char* errName = mvkStringFromMTLCommandBufferError(errCode);
		const char* errDom = (err && err.domain.UTF8String) ? err.domain.UTF8String : "";
		const char* errDesc = (err && err.localizedDescription.UTF8String) ? err.localizedDescription.UTF8String : "";
		const char* label = (mtlCmdBuff.label && mtlCmdBuff.label.UTF8String) ? mtlCmdBuff.label.UTF8String : "";

		// If a command buffer error has occurred, report the error. If the error affects
		// the physical device, always mark both the device and physical device as lost.
		// If the error is local to this command buffer, optionally mark the device (but not the
		// physical device) as lost, depending on the value of MVKConfiguration::resumeLostDevice.
		VkResult vkErr = VK_ERROR_UNKNOWN;
		bool markDeviceLoss = !getMVKConfig().resumeLostDevice;
		bool markPhysicalDeviceLoss = false;
		switch (errCode) {
			case MTLCommandBufferErrorAccessRevoked:
			case MTLCommandBufferErrorNotPermitted:	// May also be used for command buffers executed in the background without the right entitlement.
#if MVK_MACOS && !MVK_MACCAT
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			case MTLCommandBufferErrorDeviceRemoved:
#pragma clang diagnostic pop
#endif
				vkErr = VK_ERROR_DEVICE_LOST;
				markDeviceLoss = true;
				markPhysicalDeviceLoss = true;
				break;
			case MTLCommandBufferErrorTimeout:
				vkErr = VK_TIMEOUT;
				break;
			case MTLCommandBufferErrorStackOverflow:
			case MTLCommandBufferErrorPageFault:
			case MTLCommandBufferErrorOutOfMemory:
			default:
				vkErr = VK_ERROR_OUT_OF_DEVICE_MEMORY;
				break;
		}
		char underlyingBuf[512];
		mvkFormatNSErrorChain(err, underlyingBuf, sizeof(underlyingBuf));
		char gpuTiming[64];
		char kernelTiming[64];
		mvkFormatMTLTiming("gpu", mtlCmdBuff.GPUStartTime, mtlCmdBuff.GPUEndTime, gpuTiming, sizeof(gpuTiming));
		mvkFormatMTLTiming("kernel", mtlCmdBuff.kernelStartTime, mtlCmdBuff.kernelEndTime, kernelTiming, sizeof(kernelTiming));
		const MVKPhysicalDevice* physDev = _device ? _device->getPhysicalDevice() : nullptr;
		const double allocMB = physDev ? ((double)physDev->getCurrentAllocatedSize() / (1024.0 * 1024.0)) : 0.0;
		const double recMB = physDev ? ((double)physDev->getRecommendedMaxWorkingSetSize() / (1024.0 * 1024.0)) : 0.0;
		const uint32_t qfIdx = _queueFamily ? _queueFamily->getIndex() : 0u;
		char summaryBuf[512];
		summaryBuf[0] = '\0';
		if (pSummary && (pSummary->cbFlags & kMVKCBSummaryValid)) {
			const uint8_t rpf = pSummary->peakRPFlags;
			snprintf(summaryBuf, sizeof(summaryBuf),
					 " encoders=%u(R=%u,C=%u,B=%u,AS=%u,failR=%u)"
					 " peak_rp=%ux%u(rt_array_len=%u,fb_layers=%u,samples=%u,tiles32=%llu,attless=%u,mv=%u,elided=%u,empty=%u,tbdr_guard=%u,use=%s)"
					 " prefilled=%u had_oom=%u",
					 pSummary->totalEncoders, pSummary->renderEncoders, pSummary->computeEncoders,
					 pSummary->blitEncoders, pSummary->accelEncoders, (unsigned)pSummary->failedRenderEncoders,
					 pSummary->peakRPWidth, pSummary->peakRPHeight, pSummary->peakRPLayers,
					 pSummary->peakRPFBLayers, pSummary->peakRPSamples,
					 (unsigned long long)pSummary->peakRPTiles32,
					 (rpf & kMVKPeakRPAttachmentless) ? 1u : 0u,
					 (rpf & kMVKPeakRPMultiview) ? 1u : 0u,
					 (rpf & kMVKPeakRPElidedLayers) ? 1u : 0u,
					 (rpf & kMVKPeakRPEmptyCollapsed) ? 1u : 0u,
					 (rpf & kMVKPeakRPFailClosedTBDR) ? 1u : 0u,
					 mvkVkCommandName((MVKCommandUse)pSummary->peakRPCommandUse),
					 (pSummary->cbFlags & kMVKCBSummaryPrefilled) ? 1u : 0u,
					 (pSummary->cbFlags & kMVKCBSummaryHadOOM) ? 1u : 0u);
		}
		char underlyingField[544];
		if (underlyingBuf[0]) {
			snprintf(underlyingField, sizeof(underlyingField), " underlying=[%s]", underlyingBuf);
		} else {
			underlyingField[0] = '\0';
		}

		if (markDeviceLoss) {
			getDevice()->stopAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_DEVICE);
			getDevice()->markLost(markPhysicalDeviceLoss);
		}
		reportResult(vkErr, (markDeviceLoss ? MVK_CONFIG_LOG_LEVEL_ERROR : MVK_CONFIG_LOG_LEVEL_WARNING),
					 "%s VkDevice after MTLCommandBuffer \"%s\" execution failed (code %li): %s [%s domain=%s%s queue=qf%u:q%u %s %s mem_alloc_mb=%.1f mem_rec_mb=%.1f%s]",
					 (markDeviceLoss ? "Lost" : "Resumed"), label, (long)errCode, errDesc,
					 errName, errDom, underlyingField, qfIdx, _index,
					 gpuTiming, kernelTiming, allocMB, recMB, summaryBuf);

		id encInfoObj = err ? err.userInfo[MTLCommandBufferEncoderInfoErrorKey] : nil;
		if ([encInfoObj isKindOfClass:[NSArray class]] && ((NSArray*)encInfoObj).count > 0) {
			NSArray<id<MTLCommandBufferEncoderInfo>>* mtlEncInfo = (NSArray<id<MTLCommandBufferEncoderInfo>>*)encInfoObj;
			MVKLogInfo("Encoders for %p \"%s\":", mtlCmdBuff, label);
			for (id<MTLCommandBufferEncoderInfo> enc in mtlEncInfo) {
				MVKLogInfo(" - %s: %s", enc.label.UTF8String ?: "", mvkStringFromMTLCommandEncoderErrorState(enc.errorState));
				if (enc.debugSignposts.count > 0) {
					MVKLogInfo("   Debug signposts:");
					for (NSString* signpost in enc.debugSignposts) {
						MVKLogInfo("    - %s", signpost.UTF8String ?: "");
					}
				}
			}
		} else {
			MVKLogInfo("encoder_infos=0 (kernel/submission-level abort before encoder attribution; inspect peak_rp tiles32 & mem_alloc_mb, or enable MVK_CONFIG_CB_ERROR_ATTRIBUTION=1)");
		}

		uint32_t logCount = 0;
		for (id<MTLFunctionLog> log in mtlCmdBuff.logs) {
			if (logCount == 0) { MVKLogInfo("Shader log messages:"); }
			if (logCount >= 8) {
				MVKLogInfo("... (additional shader logs truncated)");
				break;
			}
			MVKLogInfo("%s", log.description.UTF8String ?: "");
			logCount++;
		}
	}
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
void MVKQueue::handleMTL4CommitError(id<MTL4CommitFeedback> feedback)
	API_AVAILABLE(macos(26.0), ios(26.0), tvos(26.0), visionos(26.0)) {
	if (!feedback || !feedback.error) { return; }
	MVKCompletionCallbackScope completionScope;
	@autoreleasepool {
		NSError* err = feedback.error;
		const NSInteger errCode = err.code;
		const char* errName = mvkStringFromMTL4CommandQueueError(errCode);
		const char* errDom = err.domain.UTF8String ?: "";
		const char* errDesc = err.localizedDescription.UTF8String ?: "(unknown)";
		char underlyingBuf[512];
		mvkFormatNSErrorChain(err, underlyingBuf, sizeof(underlyingBuf));
		char gpuTiming[64];
		mvkFormatMTLTiming("gpu", feedback.GPUStartTime, feedback.GPUEndTime, gpuTiming, sizeof(gpuTiming));
		const MVKPhysicalDevice* physDev = _device ? _device->getPhysicalDevice() : nullptr;
		const double allocMB = physDev ? ((double)physDev->getCurrentAllocatedSize() / (1024.0 * 1024.0)) : 0.0;
		const double recMB = physDev ? ((double)physDev->getRecommendedMaxWorkingSetSize() / (1024.0 * 1024.0)) : 0.0;
		const uint32_t qfIdx = _queueFamily ? _queueFamily->getIndex() : 0u;
		char underlyingField[544];
		if (underlyingBuf[0]) {
			snprintf(underlyingField, sizeof(underlyingField), " underlying=[%s]", underlyingBuf);
		} else {
			underlyingField[0] = '\0';
		}

		VkResult vkErr = VK_ERROR_UNKNOWN;
		bool markDeviceLoss = !getMVKConfig().resumeLostDevice;
		bool markPhysicalDeviceLoss = false;
		switch (errCode) {
			case MTL4CommandQueueErrorAccessRevoked:
			case MTL4CommandQueueErrorNotPermitted:
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			case MTL4CommandQueueErrorDeviceRemoved:
#pragma clang diagnostic pop
				vkErr = VK_ERROR_DEVICE_LOST;
				markDeviceLoss = true;
				markPhysicalDeviceLoss = true;
				break;
			case MTL4CommandQueueErrorTimeout:
				vkErr = VK_TIMEOUT;
				break;
			case MTL4CommandQueueErrorOutOfMemory:
			case MTL4CommandQueueErrorInternal:
			default:
				vkErr = VK_ERROR_OUT_OF_DEVICE_MEMORY;
				break;
		}
		if (markDeviceLoss) {
			getDevice()->stopAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_DEVICE);
			getDevice()->markLost(markPhysicalDeviceLoss);
		}
		getDevice()->notifySparseFinishWaiters();
		reportResult(vkErr, (markDeviceLoss ? MVK_CONFIG_LOG_LEVEL_ERROR : MVK_CONFIG_LOG_LEVEL_WARNING),
					 "%s VkDevice after MTL4 sparse queue commit failed (code %li): %s [%s domain=%s%s queue=qf%u:q%u %s mem_alloc_mb=%.1f mem_rec_mb=%.1f]",
					 (markDeviceLoss ? "Lost" : "Resumed"), (long)errCode, errDesc,
					 errName, errDom, underlyingField, qfIdx, _index,
					 gpuTiming, allocMB, recMB);
	}
}
#endif

#pragma mark Construction

MVKQueue::MVKQueue(MVKDevice* device, MVKQueueFamily* queueFamily, uint32_t index, float priority, VkQueueGlobalPriority globalPriority) : MVKDeviceTrackingMixin(device) {
	_queueFamily = queueFamily;
	_index = index;
	_priority = priority;
	_globalPriority = globalPriority;

	if (_queueFamily && _device) {
		VkQueueFamilyProperties qfProps = {};
		_queueFamily->getProperties(&qfProps);
		uint8_t mask = 0;
		if (mvkIsAnyFlagEnabled(qfProps.queueFlags, VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
			mask |= static_cast<uint8_t>(1u << kMVKBarrierStageCopy);
		}
		if (mvkAreAllFlagsEnabled(qfProps.queueFlags, VK_QUEUE_GRAPHICS_BIT)) {
			mask |= static_cast<uint8_t>(1u << kMVKBarrierStageVertex) |
					static_cast<uint8_t>(1u << kMVKBarrierStageFragment);
			if (_device->getPhysicalDevice()->supportsMeshShaders()) {
				mask |= static_cast<uint8_t>(1u << kMVKBarrierStageObjectMesh);
			}
		}
		if (mvkAreAllFlagsEnabled(qfProps.queueFlags, VK_QUEUE_COMPUTE_BIT)) {
			mask |= static_cast<uint8_t>(1u << kMVKBarrierStageCompute);
			if (getEnabledAccelerationStructureFeatures().accelerationStructure) {
				mask |= static_cast<uint8_t>(1u << kMVKBarrierStageAccelerationStructure);
			}
		}
		_supportedBarrierStageMask = mask;
	}

	initName();
	initExecQueue();
	initMTLCommandQueue();
}

void MVKQueue::initName() {
	const char* fmt = "MoltenVKQueue-%d-%d-%.1f";
	char name[256];
	snprintf(name, sizeof(name)/sizeof(char), fmt, _queueFamily->getIndex(), _index, _priority);
	_name = name;
}

void MVKQueue::initExecQueue() {
	_execQueue = nil;
	if ( !getMVKConfig().synchronousQueueSubmits ) {
		// Determine the dispatch queue priority
		dispatch_qos_class_t dqQOS;
		switch (_globalPriority) {
			case VK_QUEUE_GLOBAL_PRIORITY_LOW:
				dqQOS = QOS_CLASS_UTILITY;
				break;
			case VK_QUEUE_GLOBAL_PRIORITY_HIGH:
				dqQOS = QOS_CLASS_USER_INTERACTIVE;
				break;
			case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
			default: // Fall back to default (medium)
				dqQOS = QOS_CLASS_USER_INITIATED;
				break;
		}
		int dqPriority = (1.0 - _priority) * QOS_MIN_RELATIVE_PRIORITY;
		dispatch_queue_attr_t dqAttr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, dqQOS, dqPriority);

		// Create the dispatch queue
		_execQueue = dispatch_queue_create((getName() + "-Dispatch").c_str(), dqAttr);		// retained
		if (_execQueue) { dispatch_queue_set_specific(_execQueue, kMVKQueueExecSpecificKey, this, nullptr); }
	}
}

// Retrieves and initializes the Metal command queue and Xcode GPU capture scopes
void MVKQueue::initMTLCommandQueue() {
	_mtlQueue = _queueFamily->getMTLCommandQueue(_index);	// not retained (cached in queue family)
	_device->addResidencySet(_mtlQueue);
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (_device->getPhysicalDevice()->getMetalFeatures()->placementSparse) {
		id<MTLDevice> mtlDev = _device->getPhysicalDevice()->getMTLDevice();
		_sparseAliasEvent = [mtlDev newSharedEvent];
		_sparsePreDrainEvent = [mtlDev newSharedEvent];
		_sparseSyncEvent = [mtlDev newSharedEvent];
		_mtl4SparseQueue = _queueFamily->getMTL4CommandQueue(_index);
		if (_mtl4SparseQueue) {
			_device->addResidencySet(_mtl4SparseQueue);
		}
	}
#endif

	_submissionCaptureScope = new MVKGPUCaptureScope(this);
	if (_queueFamily->getIndex() == getMVKConfig().defaultGPUCaptureScopeQueueFamilyIndex &&
		_index == getMVKConfig().defaultGPUCaptureScopeQueueIndex) {
		getDevice()->startAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_FRAME, _mtlQueue);
		_submissionCaptureScope->makeDefault();
	}
	_submissionCaptureScope->beginScope();	// Allow Xcode to capture the first frame if desired.
}

MVKQueue::~MVKQueue() {
	destroyExecQueue();
	_submissionCaptureScope->destroy();
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (_mtl4SparseQueue) {
		_device->removeResidencySet(_mtl4SparseQueue);
		_mtl4SparseQueue = nil;
	}
	[_sparseAliasEvent release];
	_sparseAliasEvent = nil;
	[_sparsePreDrainEvent release];
	_sparsePreDrainEvent = nil;
	[_sparseSyncEvent release];
	_sparseSyncEvent = nil;
#endif
	_device->removeResidencySet(_mtlQueue);

	for (auto& stageFences : _barrierFences) {
		for (id<MTLFence> fence : stageFences) {
			[fence release];
		}
	}

	[_mtlCmdBuffLabelBeginCommandBuffer release];
	[_mtlCmdBuffLabelQueueSubmit release];
	[_mtlCmdBuffLabelQueuePresent release];
	[_mtlCmdBuffLabelDeviceWaitIdle release];
	[_mtlCmdBuffLabelQueueWaitIdle release];
	[_mtlCmdBuffLabelAcquireNextImage release];
	[_mtlCmdBuffLabelInvalidateMappedMemoryRanges release];
}

id<MTLFence> MVKQueue::getFence(MVKBarrierStage stage, int index) {
	if (_device->isBarrierTestGlobalFences()) {
		return _device->getTestGlobalFence(stage, index);
	}
	if (stage < 0 || stage >= kMVKBarrierStageCount ||
		index < 0 || index >= (int)kMVKBarrierFenceCount) {
		return nil;
	}
	std::call_once(_barrierStageFencesOnce[stage], [this, stage] {
		@autoreleasepool {
			id<MTLDevice> mtlDev = _device->getPhysicalDevice()->getMTLDevice();
			NSString* stageName = mvkBarrierStageName(stage);
			uint32_t qfIdx = _queueFamily->getIndex();
			for (int idx = 0; idx < (int)kMVKBarrierFenceCount; ++idx) {
				id<MTLFence> fence = [mtlDev newFence];
				[fence setLabel:[NSString stringWithFormat:@"%@ Queue(%u,%u) Fence %d", stageName, qfIdx, _index, idx]];
				_barrierFences[stage][idx] = fence;
			}
		}
	});
	return _barrierFences[stage][index];
}

void MVKQueue::seedCanonicalSlot0FencesBeforeAbortCommit(uint8_t stageMask) {
	if (!_mtlQueue || stageMask == 0u) { return; }
	@autoreleasepool {
		id<MTLCommandBuffer> seedCB = [_mtlQueue commandBufferWithUnretainedReferences];
		if (!seedCB) { return; }
		setMetalObjectLabel(seedCB, @"MoltenVK Canonical Fence Seed (Abort Prefill)");
		id<MTLBlitCommandEncoder> seedEnc = [seedCB blitCommandEncoder];
		if (seedEnc) {
			setMetalObjectLabel(seedEnc, @"Barrier fence seed BlitEncoder");
			for (int i = 0; i < kMVKBarrierStageCount; ++i) {
				if ((stageMask & (1u << i)) != 0u) {
					[seedEnc updateFence: getFence((MVKBarrierStage)i, 0)];
				}
			}
			[seedEnc endEncoding];
		}
		[seedCB commit];
		if (seedEnc) { noteSeededCanonicalFences(stageMask); }
	}
}

// Destroys the execution dispatch queue.
void MVKQueue::destroyExecQueue() {
	waitExecQueueIdle();
	if (_execQueue) {
		dispatch_release(_execQueue);
		_execQueue = nullptr;
	}
}

uint64_t MVKQueue::acquireRetainTicket() {
	os_unfair_lock_lock(&_retainTicketLock);
	uint64_t ticket = ++_nextRetainTicket;
	_liveRetainTickets.push_back({ ticket, 1u });
	_headRetainTicket.store(ticket, std::memory_order_seq_cst);
	os_unfair_lock_unlock(&_retainTicketLock);
	return ticket;
}

void MVKQueue::retainTicketRef(uint64_t ticket) {
	if (!ticket) { return; }
	os_unfair_lock_lock(&_retainTicketLock);
	for (auto& entry : _liveRetainTickets) {
		if (entry.first == ticket) {
			entry.second++;
			break;
		}
	}
	os_unfair_lock_unlock(&_retainTicketLock);
}

void MVKQueue::releaseRetainTicket(uint64_t ticket) {
	if (!ticket) { return; }
	uint64_t newCompleted = 0;
	bool completedUpdated = false;
	os_unfair_lock_lock(&_retainTicketLock);
	for (auto& entry : _liveRetainTickets) {
		if (entry.first == ticket) {
			if (entry.second > 0) { entry.second--; }
			break;
		}
	}
	size_t popCount = 0;
	while (popCount < _liveRetainTickets.size() && _liveRetainTickets[popCount].second == 0) {
		newCompleted = _liveRetainTickets[popCount].first;
		popCount++;
	}
	if (popCount > 0) {
		_liveRetainTickets.erase(_liveRetainTickets.begin(), _liveRetainTickets.begin() + popCount);
		_completedRetainTicket.store(newCompleted, std::memory_order_seq_cst);
		completedUpdated = true;
	}
	os_unfair_lock_unlock(&_retainTicketLock);
	if (completedUpdated && _device && _device->hasPendingRetainedResidency()) {
		_device->reapDeferredResidencyAllocations();
	}
}


#pragma mark -
#pragma mark MVKQueueSubmission

void MVKSemaphoreSubmitInfo::encodeWait(id<MTLCommandBuffer> mtlCmdBuff) {
	if (_semaphore) { _semaphore->encodeWait(mtlCmdBuff, value); }
}

void MVKSemaphoreSubmitInfo::encodeSignal(id<MTLCommandBuffer> mtlCmdBuff) {
	if (_semaphore) { _semaphore->encodeSignal(mtlCmdBuff, value); }
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
void MVKSemaphoreSubmitInfo::encodeMTL4Wait(id<MTL4CommandQueue> mtl4Queue) {
	if (_semaphore) { _semaphore->encodeMTL4Wait(mtl4Queue, value); }
}

void MVKSemaphoreSubmitInfo::encodeMTL4Signal(id<MTL4CommandQueue> mtl4Queue) {
	if (_semaphore) { _semaphore->encodeMTL4Signal(mtl4Queue, value); }
}
#endif

void MVKSemaphoreSubmitInfo::journalWait(MVKEncoderJournal* journal, uint32_t afterEncoder) {
	if ( !journal || !_semaphore ) { return; }
	MVKSemaphoreJournalInfo info = _semaphore->getJournalInfo(value);
	MVKEncoderJournalWait& w = journal->waits.emplace_back();
	w.mtlEvent = info.mtlEvent;
	w.value = info.value;
	w.sigAtEnc = info.signaledValue;
	w.encodeMs = mvkGetRuntimeNanoseconds() / 1000000ull;
	w.afterEncoder = afterEncoder;
	w.kind = info.kind;
	w.sharedEvent = info.sharedEvent;
	w.encodesWait = info.encodesWait;
}

MVKSemaphoreSubmitInfo::MVKSemaphoreSubmitInfo(const VkSemaphoreSubmitInfo& semaphoreSubmitInfo) :
	_semaphore((MVKSemaphore*)semaphoreSubmitInfo.semaphore),
	value(semaphoreSubmitInfo.value),
	stageMask(semaphoreSubmitInfo.stageMask),
	deviceIndex(semaphoreSubmitInfo.deviceIndex) {
		if (_semaphore) { _semaphore->retain(); }
}

MVKSemaphoreSubmitInfo::MVKSemaphoreSubmitInfo(const VkSemaphore semaphore,
											   VkPipelineStageFlags stageMask) :
	_semaphore((MVKSemaphore*)semaphore),
	value(0),
	stageMask(stageMask),
	deviceIndex(0) {
		if (_semaphore) { _semaphore->retain(); }
}

MVKSemaphoreSubmitInfo::MVKSemaphoreSubmitInfo(const MVKSemaphoreSubmitInfo& other) :
	_semaphore(other._semaphore),
	value(other.value),
	stageMask(other.stageMask),
	deviceIndex(other.deviceIndex) {
		if (_semaphore) { _semaphore->retain(); }
}

MVKSemaphoreSubmitInfo& MVKSemaphoreSubmitInfo::operator=(const MVKSemaphoreSubmitInfo& other) {
	// Retain new object first in case it's the same object
	if (other._semaphore) {other._semaphore->retain(); }
	if (_semaphore) { _semaphore->release(); }
	_semaphore = other._semaphore;

	value = other.value;
	stageMask = other.stageMask;
	deviceIndex = other.deviceIndex;
	return *this;
}

MVKSemaphoreSubmitInfo::~MVKSemaphoreSubmitInfo() {
	if (_semaphore) { _semaphore->release(); }
}

MVKCommandBufferSubmitInfo::MVKCommandBufferSubmitInfo(const VkCommandBufferSubmitInfo& commandBufferInfo) :
	commandBuffer(MVKCommandBuffer::getMVKCommandBuffer(commandBufferInfo.commandBuffer)),
	deviceMask(commandBufferInfo.deviceMask) {}

MVKCommandBufferSubmitInfo::MVKCommandBufferSubmitInfo(VkCommandBuffer commandBuffer) :
	commandBuffer(MVKCommandBuffer::getMVKCommandBuffer(commandBuffer)),
	deviceMask(0) {}

MVKQueueSubmission::MVKQueueSubmission(MVKQueue* queue,
									   uint32_t waitSemaphoreInfoCount,
									   const VkSemaphoreSubmitInfo* pWaitSemaphoreSubmitInfos) : 
	MVKBaseDeviceObject(queue->getDevice()),
	_queue(queue) {

	_queue->retain();	// Retain here and release in destructor. See note for MVKQueueCommandBufferSubmission::finish().
	_creationTime = getPerformanceTimestamp();

	_waitSemaphores.reserve(waitSemaphoreInfoCount);
	for (uint32_t i = 0; i < waitSemaphoreInfoCount; i++) {
		_waitSemaphores.emplace_back(pWaitSemaphoreSubmitInfos[i]);
		if (_waitSemaphores.back().isBinarySemaphore()) {
			_waitSemaphores.back().value = _waitSemaphores.back().getSemaphore()->reserveWaitToken();
		}
	}
}

MVKQueueSubmission::MVKQueueSubmission(MVKQueue* queue,
									   uint32_t waitSemaphoreCount,
									   const VkSemaphore* pWaitSemaphores,
									   const VkPipelineStageFlags* pWaitDstStageMask) :
	MVKBaseDeviceObject(queue->getDevice()),
	_queue(queue) {

	_queue->retain();	// Retain here and release in destructor. See note for MVKQueueCommandBufferSubmission::finish().
	_creationTime = getPerformanceTimestamp();

	_waitSemaphores.reserve(waitSemaphoreCount);
	for (uint32_t i = 0; i < waitSemaphoreCount; i++) {
		_waitSemaphores.emplace_back(pWaitSemaphores[i], pWaitDstStageMask ? pWaitDstStageMask[i] : 0);
		if (_waitSemaphores.back().isBinarySemaphore()) {
			_waitSemaphores.back().value = _waitSemaphores.back().getSemaphore()->reserveWaitToken();
		}
	}
}

MVKQueueSubmission::~MVKQueueSubmission() {
	_queue->release();
}


#pragma mark -
#pragma mark MVKQueueCommandBufferSubmission

VkResult MVKQueueCommandBufferSubmission::execute() {

	_queue->_submissionCaptureScope->beginScope();
	_activeCBIsPrefilled = false;
	if (_device->isBarrierTestGlobalFences()) {
		_device->loadTestGlobalBarrierSlots(_encodingContext.fenceSlots);
	} else {
		_encodingContext.fenceSlots = _queue->getBarrierFenceSlots();
	}

	const bool hasUnreadyWait = hasAnyUnsatisfiedWait();
	const bool subTimelineBlocked = hasUnreadyWait || (_queue && _queue->hasPendingTimelineWait());
	_hasUnreadyWait = hasUnreadyWait;
	_encodingContext.submissionHasPendingWait = subTimelineBlocked;
	if (subTimelineBlocked && !_timelineHeldUnreadySignals) {
		for (auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
		_timelineHeldUnreadySignals = true;
	}
	std::shared_ptr<std::atomic<uint64_t>> tlWaitCounter = nullptr;
	if (hasUnreadyWait && _queue) {
		tlWaitCounter = _queue->getPendingTimelineWaitCounter();
		if (tlWaitCounter) {
			tlWaitCounter->fetch_add(1, std::memory_order_acq_rel);
		}
	}

	if (_device) {
		_device->consumeSparseSyncForSubmission(_queue, this);
	}
	if (_queue) {
		_queue->noteMTL3WorkSubmitted();
	}

	// If using encoded semaphore waiting, do so now.
	// Long-CB attribution: these are the waits that sit at the HEAD of the submission's first
	// MTLCommandBuffer — the position where long command-buffer stalls occur. Journal each before
	// encoding it, into the journal the first commit will hand to the X-record handler.
	for (auto& ws : _waitSemaphores) {
		ws.journalWait(_encodingContext.journal(), 0);
		ws.encodeWait(getActiveMTLCommandBuffer());
	}

	// Transfer tlWaitCounter decrement to _activeMTLCommandBuffer completion BEFORE submitCommandBuffers()
	// (because prefilled CB handoff may commit _activeMTLCommandBuffer mid-submission); if no CB was
	// created (e.g. OOM), release the count immediately so it never leaks.
	if (tlWaitCounter) {
		id<MTLCommandBuffer> tlWaitCB = _activeMTLCommandBuffer;
		if (tlWaitCB) {
			[tlWaitCB addCompletedHandler: ^(id<MTLCommandBuffer>) {
				tlWaitCounter->fetch_sub(1, std::memory_order_acq_rel);
			}];
		} else {
			tlWaitCounter->fetch_sub(1, std::memory_order_acq_rel);
		}
	}

	// Wait time from an async vkQueueSubmit() call to starting submit and encoding of the command buffers
	addPerformanceInterval(_queue->getPerformanceStats().queue.waitSubmitCommandBuffers, _creationTime);

	// Submit each command buffer.
	submitCommandBuffers();

	// If using encoded semaphore signaling, do so now.
	for (auto& ss : _signalSemaphores) { ss.encodeSignal(getActiveMTLCommandBuffer()); }

	if (_queue) {
		_queue->noteMTL3WorkSubmitted();
	}

	// Commit the last MTLCommandBuffer.
	// Nothing after this because callback might destroy this instance before this function ends.
	return commitActiveMTLCommandBuffer(true);
}

// Returns the active MTLCommandBuffer, lazily retrieving it from the queue if needed.
id<MTLCommandBuffer> MVKQueueCommandBufferSubmission::getActiveMTLCommandBuffer() {
	if ( !_activeMTLCommandBuffer ) {
		bool needsRetain = false;
		// residencySetCoversDirectBinds(), not hasResidencySet(): with argument buffers OFF the set
		// may exist for ray tracing while every descriptor is still bound with a Metal bind
		// call, and those binds keep needing the retain below.
		if (!_device->residencySetCoversDirectBinds() && (getEnabledDescriptorIndexingFeatures().descriptorBindingPartiallyBound || getMVKConfig().liveCheckAllResources)) {
			// Partially bound descriptors will get bound by us even if they're not used at runtime by the shader.
			// The application is free to destroy them even if they're not used at runtime even if we bound them.
			// Metal will be very unhappy if we destroy something we bound, even if it isn't used at runtime.
			needsRetain = true;
		}
		setActiveMTLCommandBuffer(_queue->getMTLCommandBuffer(_commandUse, needsRetain, false));
		if (_activeMTLCommandBuffer && _queue) {
			_queue->encodePendingMetalFXPostEventWait(_activeMTLCommandBuffer);
		}
	}
	return _activeMTLCommandBuffer;
}

// Commits the current active MTLCommandBuffer, if it exists, and sets a new active MTLCommandBuffer.
#pragma mark Long command-buffer attribution (X records)

// The X block: one header line per command buffer whose GPU span exceeded the threshold, then one
// line per journaled encoder in encode order. Fields are meant to be joined against the P/C/D
// records in the same file (`t=` is the same CLOCK_MONOTONIC_RAW ms the count-obs lines use;
// `pres=` the present serial at completion) and against an xctrace capture (`gpu_start=`/`gpu_end=`
// are Metal's own GPUStartTime/GPUEndTime seconds). Encoder lines:
//   X.e <ordinal> <kind> <use> wait=<stage>:<slots...>[;<stage>:<slots...>] upd=<stage>:<slot-at-close>[;...]
//        [area=<w>x<h> att=<tex>:<fmt>:<w>x<h>[:sc] ...]
// The stalling pass is deterministic in position (e.g. encoder #12 of a 93-encoder setup
// CB, after 4 dispatches, before 13 clear passes), so one block names its attachments and the
// fence slots its fragment stage waited on.
//
// Then one X.w line per Metal event wait the command buffer carries, joined to the signal that
// satisfied it (mvkJournalRecordSignal's ring):
//   X.w <ordinal> <kind> <mtlEvent> value=<v> after_enc=<n> enc_t=<ms> encoded=<0|1> shared=<0|1>
//        [sig_at_enc=<v>] [blocked_ms=<n>]
//        [host_signal_t=<ms> | gpu_signal_cb=<ptr> gpu_signal_t=<ms> | signal=none] ring_oldest_t=<ms>
// This is the discriminator the earlier profile stopped at (profiling): the GPU sat idle
// 215-340 ms with this command buffer committed and pending, no other GPU client, no allocation
// churn. A wait whose signal lands at the END of that idle names a late producer; waits all
// satisfied before the command buffer started puts the stall below Metal. Two fields make that
// second reading falsifiable rather than an absence: `sig_at_enc` (a MTLSharedEvent's value read
// when the wait was journaled — >= value settles "already satisfied" with no ring involved) and
// `ring_oldest_t` (a `signal=none` only means "nothing in this process signalled it" when the
// ring still reaches back to `enc_t`; otherwise the signal may have been evicted and the reader
// must report unknown).
//
// Then, for a command buffer that ended in ERROR, Metal's per-encoder execution status
// (MTLCommandBufferEncoderInfoErrorKey), joined to the entries above:
//   X.fs err=<code> infos=<n> mtl_enc=<n> join=<ok|no-infos|count-mismatch|label-mismatch>
//        faulted=<ordinal|mtl<k>>[,...]|- desc=<the kernel's description, to end of line>
//   X.f <journal ordinal|-|?> <completed|faulted|affected|pending|unknown> mtl=<k> label=<Metal's label>
// in METAL encoder order. `faulted` is the encoder the GPU was executing when it gave up — the one
// fact a killed command buffer's record could not state. What that list holds was MEASURED, not
// assumed: one entry per Metal encoder in creation order,
// INCLUDING empty ones and unlabelled ones; a relabelled encoder reports its LAST label; and an
// encoder AFTER the faulted one can still read `completed`, so the states are per-encoder facts,
// not a prefix. ⚠ THE JOURNAL ORDINAL IS NOT THE METAL INDEX (MVKEncoderJournalEntry::mtlEncoder):
// several entries can share one Metal encoder, and a Metal encoder can have no entry at all (then
// its line says `-`). The join is therefore CHECKED on every record rather than trusted: the Metal
// count against ours, then each Metal label against the one the last entry in that encoder set.
// On a count mismatch every line carries `?` for the ordinal instead of a plausible wrong number;
// on a label mismatch the ordinals are printed and `join=` says not to take them on trust — the
// label is on the line, next to the X.e use it has to agree with.
static NSString* mvkExpectedMTLEncoderLabel(const MVKEncoderJournalEntry& e) {
	switch (e.kind) {
		case 'C': return mvkMTLComputeCommandEncoderLabel(e.use);
		case 'B': return mvkMTLBlitCommandEncoderLabel(e.use);
		case 'A': return mvkMTLAccelerationStructureCommandEncoderLabel(e.use);
		default:  return nil;	// A render pass may carry the app's debug name instead; not checked.
	}
}

/**
 * MVK_LONGCB_TEST_NO_FAULT_STATE=1 drops the X.fs / X.f lines. The fault-injection check for `longcb regression:
 * that arm asserts a faulted command buffer's record names the faulting encoder by its journal
 * ordinal, so it has to be able to fail when the record says nothing.
 */
static bool mvkLongCBTestNoFaultState() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_LONGCB_TEST_NO_FAULT_STATE")); }();
	return on;
#else
	return false;
#endif
}

static inline void mvkRecordMTLCommandBufferGPUInterval(
		const std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder>& gpuRecorder,
		uint32_t qfIdx, uint32_t qIdx, id<MTLCommandBuffer> mtlCB) {
	if (!gpuRecorder || !mtlCB) { return; }
	const double gpuStart = mtlCB.GPUStartTime;
	const double gpuEnd = mtlCB.GPUEndTime;
	if (std::isfinite(gpuStart) && std::isfinite(gpuEnd) &&
		gpuStart > 0.0 && gpuEnd > gpuStart && gpuEnd < 1.8e10) {
		const uint64_t startNs = (uint64_t)(gpuStart * 1e9);
		const uint64_t endNs = (uint64_t)(gpuEnd * 1e9);
		if (startNs > 0u && endNs > startNs) {
			gpuRecorder->record(qfIdx, qIdx, startNs, endNs);
		}
	}
}

static void mvkWriteEncoderFaultStates(std::string& outBuf, id<MTLCommandBuffer> mtlCB, const MVKEncoderJournal* journal) {
	if (mvkLongCBTestNoFaultState()) { return; }
	NSError* err = mtlCB.error;
	NSArray<id<MTLCommandBufferEncoderInfo>>* infos = err.userInfo[MTLCommandBufferEncoderInfoErrorKey];
	size_t infoCnt = infos.count;
	size_t entryCnt = journal->encoders.size();

	struct ResolvedMetalFXSpan {
		uint32_t journalOrdinal;
		uint32_t preSpanBeginMtlEncoder;
		size_t beginInfoIdx;
		size_t endInfoIdx;
		size_t extraEncoders;
	};
	MVKSmallVector<ResolvedMetalFXSpan, 4> resolvedSpans;
	size_t totalMetalFXExtra = 0;
	bool spansValid = true;
	auto matchesSpanMarker = [](NSString* lbl, NSString* base) -> bool {
		if (!lbl || !base) { return false; }
		if ([lbl isEqualToString: base]) { return true; }
		NSUInteger baseLen = base.length;
		return lbl.length > baseLen && [lbl hasPrefix: base] && [lbl characterAtIndex: baseLen] == ' ';
	};

	if (!journal->metalFXSpans.empty() && infoCnt > 0) {
		for (const auto& sp : journal->metalFXSpans) {
			NSString* wantBegin = [[NSString alloc] initWithFormat: @"MVKMetalFXSpanBegin:%u", sp.spanId];
			NSString* wantEnd = [[NSString alloc] initWithFormat: @"MVKMetalFXSpanEnd:%u", sp.spanId];
			size_t expectedB = (size_t)sp.preSpanBeginMtlEncoder + totalMetalFXExtra;
			size_t eIdx = ~(size_t)0;
			if (expectedB >= infoCnt || !matchesSpanMarker(infos[expectedB].label, wantBegin)) {
				[wantBegin release];
				[wantEnd release];
				spansValid = false;
				break;
			}
			for (size_t k = expectedB + 1; k < infoCnt; k++) {
				if (matchesSpanMarker(infos[k].label, wantEnd)) { eIdx = k; break; }
			}
			[wantBegin release];
			[wantEnd release];
			if (eIdx == ~(size_t)0 || eIdx <= expectedB) {
				spansValid = false;
				break;
			}
			size_t extra = eIdx - expectedB - 1;
			resolvedSpans.push_back({ sp.journalOrdinal, sp.preSpanBeginMtlEncoder, expectedB, eIdx, extra });
			totalMetalFXExtra += extra;
		}
	}

	auto mapJournalMtlIndex = [&](uint32_t rawMtlEnc) -> size_t {
		size_t mapped = rawMtlEnc;
		for (const auto& rs : resolvedSpans) {
			if (rs.preSpanBeginMtlEncoder < rawMtlEnc) {
				mapped += rs.extraEncoders;
			}
		}
		return mapped;
	};

	auto findMetalFXSpanOrdinalForInfo = [&](size_t infoIdx, size_t& outOrdinal) -> bool {
		for (const auto& rs : resolvedSpans) {
			if (infoIdx > rs.beginInfoIdx && infoIdx <= rs.endInfoIdx) {
				outOrdinal = rs.journalOrdinal;
				return true;
			}
		}
		return false;
	};

	// The join holds when Metal counted the encoders we counted (plus verified MetalFX span internals),
	// every entry points inside the list, and the entries run in Metal order.
	const char* join = "ok";
	if (infoCnt == 0) {
		join = "no-infos";
	} else if (!spansValid || infoCnt != (size_t)journal->mtlEncoderCount + totalMetalFXExtra) {
		join = "count-mismatch";
	} else {
		size_t prev = 0;
		for (size_t i = 0; i < entryCnt; i++) {
			size_t k = mapJournalMtlIndex(journal->encoders[i].mtlEncoder);
			if (k >= infoCnt || k < prev) { join = "count-mismatch"; break; }
			prev = k;
		}
	}
	bool counted = (strcmp(join, "ok") == 0);
	if (counted) {
		// Each Metal encoder's label against the label its LAST entry set (a relabel wins — measured).
		for (size_t i = 0; i < entryCnt; i++) {
			const MVKEncoderJournalEntry& e = journal->encoders[i];
			size_t mappedK = mapJournalMtlIndex(e.mtlEncoder);
			if (i + 1 < entryCnt && mapJournalMtlIndex(journal->encoders[i + 1].mtlEncoder) == mappedK) { continue; }
			NSString* want = mvkExpectedMTLEncoderLabel(e);
			NSString* got = infos[mappedK].label;
			if ( !want || !got.length ) { continue; }	// Labels are not set at all without a label to set.
			bool rtSplit = e.rtLaunchCount && [got hasPrefix: @"vkCmdTraceRays"];	// MVK_CONFIG_RT_DISPATCH_ENCODER_SPLIT
			if ( ![got hasPrefix: want] && !rtSplit ) { join = "label-mismatch"; break; }
		}
	}

	mvkAppendStringFmt(outBuf, "X.fs err=%ld infos=%zu mtl_enc=%u join=%s faulted=", (long)err.code, infoCnt, journal->mtlEncoderCount, join);
	bool anyFaulted = false;
	size_t lastFaultedOrd = ~(size_t)0;
	size_t ei = 0;
	for (size_t k = 0; k < infoCnt; k++) {
		bool faulted = (infos[k].errorState == MTLCommandEncoderErrorStateFaulted);
		bool anyEntry = false;
		while (counted && ei < entryCnt && mapJournalMtlIndex(journal->encoders[ei].mtlEncoder) == k) {
			if (faulted && ei != lastFaultedOrd) {
				mvkAppendStringFmt(outBuf, "%s%zu", anyFaulted ? "," : "", ei);
				anyFaulted = true;
				lastFaultedOrd = ei;
			}
			anyEntry = true; ei++;
		}
		size_t spanOrd = 0;
		if (counted && !anyEntry && findMetalFXSpanOrdinalForInfo(k, spanOrd)) {
			if (faulted && spanOrd != lastFaultedOrd) {
				mvkAppendStringFmt(outBuf, "%s%zu", anyFaulted ? "," : "", spanOrd);
				anyFaulted = true;
				lastFaultedOrd = spanOrd;
			}
			anyEntry = true;
		}
		if (faulted && !anyEntry) {
			mvkAppendStringFmt(outBuf, "%smtl%zu", anyFaulted ? "," : "", k);
			anyFaulted = true;
			lastFaultedOrd = ~(size_t)0;
		}
	}
	const char* desc = err.localizedDescription.UTF8String;
	if (!anyFaulted) { outBuf.push_back('-'); }
	if (!journal->metalFXSpans.empty() && counted) {
		mvkAppendStringFmt(outBuf, " metalfx_extra=%zu", totalMetalFXExtra);
	}
	mvkAppendStringFmt(outBuf, " desc=%s\n", desc ? desc : "");

	ei = 0;
	for (size_t k = 0; k < infoCnt; k++) {
		id<MTLCommandBufferEncoderInfo> info = infos[k];
		const char* state = mvkStringFromMTLCommandEncoderErrorState(info.errorState);
		const char* label = info.label.UTF8String;
		bool anyEntry = false;
		while (counted && ei < entryCnt && mapJournalMtlIndex(journal->encoders[ei].mtlEncoder) == k) {
			mvkAppendStringFmt(outBuf, "X.f %zu %s mtl=%zu label=%s\n", ei, state, k, label ? label : "");
			anyEntry = true; ei++;
		}
		size_t spanOrd = 0;
		if (counted && !anyEntry && findMetalFXSpanOrdinalForInfo(k, spanOrd)) {
			mvkAppendStringFmt(outBuf, "X.f %zu %s mtl=%zu label=%s\n", spanOrd, state, k, label ? label : "");
			anyEntry = true;
		}
		if ( !anyEntry ) { mvkAppendStringFmt(outBuf, "X.f %s %s mtl=%zu label=%s\n", counted ? "-" : "?", state, k, label ? label : ""); }
	}
}

static void mvkAddLongCommandBufferAttributionHandler(id<MTLCommandBuffer> mtlCmdBuff, MVKEncoderJournal* journal) {
	if ( !journal ) { return; }
	const char* obsPath = mvkEncoderJournalObsPath();
	if ( !obsPath || !mtlCmdBuff ) { delete journal; return; }
	double thresholdMs = mvkLongCommandBufferThresholdMs();
	// Runtime clock (mvkGetRuntimeNanoseconds, mach_absolute_time — EXCLUDES system sleep), not
	// CLOCK_MONOTONIC_RAW/mach_continuous_time, which includes it. The P/C/D present records in this
	// same obs file use the runtime clock, and so does Metal's GPUStartTime/GPUEndTime; a continuous
	// clock here put X records hours away from the presents they belong to after any sleep, silently
	// (previously: a constant +25,751,420 ms == exactly the machine's sleep time). The two
	// agree only on a machine that has not slept, which is why this survived until it did.
	uint64_t commitMs = mvkGetRuntimeNanoseconds() / 1000000ull;
	uint64_t presAtCommit = mvkPresentObsCurrentSerial();
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
		const double gs = mtlCB.GPUStartTime, ge = mtlCB.GPUEndTime; double gpuMs = (std::isfinite(gs) && std::isfinite(ge) && gs > 0.0 && ge > gs && ge < 1.8e10) ? (ge - gs) * 1000.0 : 0.0;
		// A command buffer that ended in ERROR always writes its block, whatever its span: a buffer
		// the GPU never started reads gpu_ms=0, and that is how the innocent VICTIM of the
		// earlier path-tracing hang left no record at all while its two culprits did.
		bool failed = (mtlCB.status == MTLCommandBufferStatusError);
		if (gpuMs >= thresholdMs || failed) {
			std::string outBuf;
			outBuf.reserve(2048u);
			uint64_t nowMs = mvkGetRuntimeNanoseconds() / 1000000ull;
			mvkAppendStringFmt(outBuf, "X t=%llu cb=%p gpu_ms=%.1f gpu_start=%.6f gpu_end=%.6f kernel_start=%.6f kernel_end=%.6f enc=%zu pres_commit=%llu pres_now=%llu commit_t=%llu status=%ld waits=%zu\n",
							   (unsigned long long)nowMs, (void*)mtlCB, gpuMs,
							   mtlCB.GPUStartTime, mtlCB.GPUEndTime, mtlCB.kernelStartTime, mtlCB.kernelEndTime,
							   journal->encoders.size(), (unsigned long long)presAtCommit,
							   (unsigned long long)mvkPresentObsCurrentSerial(), (unsigned long long)commitMs,
							   (long)mtlCB.status, journal->waits.size());
			size_t n = journal->encoders.size();
			for (size_t i = 0; i < n; i++) {
				const MVKEncoderJournalEntry& e = journal->encoders[i];
				mvkAppendStringFmt(outBuf, "X.e %zu %c %s wait=", i, e.kind, mvkVkCommandName(e.use));
				for (int r = 0; r < 3; r++) {
					if (e.stages[r] == kMVKBarrierStageNone) { continue; }
					mvkAppendStringFmt(outBuf, "%s%d:", r ? ";" : "", (int)e.stages[r]);
					for (int k = 0; k < kMVKBarrierStageCount; k++) { mvkAppendStringFmt(outBuf, "%s%d", k ? "," : "", e.waitSlots[r][k]); }
				}
				outBuf.append(" upd=");
				for (int r = 0; r < 3; r++) {
					if (e.stages[r] == kMVKBarrierStageNone) { continue; }
					mvkAppendStringFmt(outBuf, "%s%d:%d", r ? ";" : "", (int)e.stages[r], e.updateSlots[r]);
				}
				if (e.kind == 'R') {
					mvkAppendStringFmt(outBuf, " area=%ux%u", e.renderArea.width, e.renderArea.height);
					for (const auto& a : e.attachments) {
						mvkAppendStringFmt(outBuf, " att=%p:%u:%ux%u%s", a.mtlTexture, a.mtlPixelFormat, a.width, a.height, a.isSwapchain ? ":sc" : "");
					}
				}
				outBuf.push_back('\n');
				// X.d: the kernels that ran in this compute encoder, keyed exactly as
				// MVK_CONFIG_SHADER_DUMP_DIR names its files, so `X.d 1 shader-cs-<hash> ...`
				// is a filename. A NEW line type on purpose: every existing reader of this
				// file keys on the X.e shape, and an added field would have moved it.
				for (const auto& d : e.dispatches) {
					if (d.indirect) {
						mvkAppendStringFmt(outBuf, "X.d %zu shader-cs-%016llx g=indirect t=%ux%ux%u\n", i, (unsigned long long)d.shaderHash,
										   d.threads[0], d.threads[1], d.threads[2]);
					} else {
						mvkAppendStringFmt(outBuf, "X.d %zu shader-cs-%016llx g=%ux%ux%u t=%ux%ux%u\n", i, (unsigned long long)d.shaderHash,
										   d.groups[0], d.groups[1], d.groups[2], d.threads[0], d.threads[1], d.threads[2]);
					}
				}
				if (e.dispatchCount > e.dispatches.size()) {
					mvkAppendStringFmt(outBuf, "X.d %zu +%u more dispatch(es) in this encoder, not recorded\n", i,
									   (uint32_t)(e.dispatchCount - e.dispatches.size()));
				}
				// X.r: the ray-tracing PIPELINE launches in this compute encoder. The X.e line
				// above calls the encoder "vkCmdDispatch" (MVKCmdTraceRays::encodeLaunch), so
				// without this a launch is an entry with no X.d line and nothing else.
				// `raygen=` lists the pipeline's raygen stage modules by dump file stem; the
				// shader binding table picks among them on the GPU. `at=` is the number of this
				// entry's dispatches encoded before the launch (the X.d lines all print first).
				// `tg=` is the threadgroup shape the launch was dispatched with (a field
				// leg's delivery proof for MVK_RTPIPE_TEST_TG_SHAPE). It sits AFTER `stages=` so
				// the positional reader in internal tooling still finds `at=` as field 5.
				for (const auto& l : e.rtLaunches) {
					if (l.indirect) { mvkAppendStringFmt(outBuf, "X.r %zu rt-launch g=indirect at=%u stages=%u tg=%ux%ux%u raygen=", i, l.afterDispatches, l.stageCount, l.tg[0], l.tg[1], l.tg[2]); }
					else { mvkAppendStringFmt(outBuf, "X.r %zu rt-launch g=%ux%ux%u at=%u stages=%u tg=%ux%ux%u raygen=", i, l.size[0], l.size[1], l.size[2], l.afterDispatches, l.stageCount, l.tg[0], l.tg[1], l.tg[2]); }
					uint32_t shown = std::min(l.raygenCount, MVKEncoderJournalEntry::RTLaunch::kMaxRaygen);
					for (uint32_t r = 0; r < shown; r++) { mvkAppendStringFmt(outBuf, "%sshader-%016llx", r ? "," : "", (unsigned long long)l.raygenHashes[r]); }
					if (l.raygenCount > shown) { mvkAppendStringFmt(outBuf, ",+%u", l.raygenCount - shown); }
					if (l.raygenCount == 0) { outBuf.push_back('-'); }
					outBuf.push_back('\n');
				}
				if (e.rtLaunchCount > e.rtLaunches.size()) {
					mvkAppendStringFmt(outBuf, "X.r %zu +%u more rt-launch(es) in this encoder, not recorded\n", i,
									   (uint32_t)(e.rtLaunchCount - e.rtLaunches.size()));
				}
			}
			for (uint32_t sp = 0; sp < journal->stageTimestampDummyPasses; sp++) {
				mvkAppendStringFmt(outBuf, "X.s %u Record GPU Counter Sample RenderEncoder\n", sp);
			}
			// The waits, joined to the signal ring. The event is identified by pointer and
			// never dereferenced — the journal holds no reference to it, the same reason the
			// encoder entries keep textures as raw pointers. `shared=0` is decisive on its
			// own: a plain MTLEvent cannot be signalled from the host at all, so no late
			// host producer can explain a wait on one.
			size_t wn = journal->waits.size();
			for (size_t i = 0; i < wn; i++) {
				const MVKEncoderJournalWait& w = journal->waits[i];
				mvkAppendStringFmt(outBuf, "X.w %zu %c %p value=%llu after_enc=%u enc_t=%llu encoded=%d shared=%d",
								   i, w.kind, w.mtlEvent, (unsigned long long)w.value,
								   w.afterEncoder, (unsigned long long)w.encodeMs,
								   w.encodesWait ? 1 : 0, w.sharedEvent ? 1 : 0);
				if (w.sharedEvent) { mvkAppendStringFmt(outBuf, " sig_at_enc=%llu", (unsigned long long)w.sigAtEnc); }
				if (w.blockedMs) { mvkAppendStringFmt(outBuf, " blocked_ms=%u", w.blockedMs); }
				uint64_t sigMs = 0, ringOldestMs = 0; char sigSrc = '?'; const void* sigCB = nullptr;
				if (mvkJournalFindSignal(w.mtlEvent, w.value, &sigMs, &sigSrc, &sigCB, &ringOldestMs)) {
					if (sigSrc == 'H') { mvkAppendStringFmt(outBuf, " host_signal_t=%llu", (unsigned long long)sigMs); }
					else { mvkAppendStringFmt(outBuf, " gpu_signal_cb=%p gpu_signal_t=%llu", sigCB, (unsigned long long)sigMs); }
				} else {
					outBuf.append(" signal=none");	// Nothing SURVIVING in the ring satisfied it — see ring_oldest_t.
				}
				mvkAppendStringFmt(outBuf, " ring_oldest_t=%llu\n", (unsigned long long)ringOldestMs);
			}
			if (failed) { mvkWriteEncoderFaultStates(outBuf, mtlCB, journal); }
			mvkAppendPresentObsBlock(obsPath, outBuf.data(), outBuf.size());
		}
		delete journal;
	}];
}

void MVKQueueCommandBufferSubmission::setActiveMTLCommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool isPrefilled) {
	const bool handoff = isPrefilled && !MVKCommandEncoder::prefillTestNoHandoff();
	uint8_t missingSeedMask = 0u;
	if (isPrefilled) {
		if (_queue) {
			_encodingContext.fenceSlots.canonicalSignaledStageMask |= _queue->getSeededCanonicalFenceMask();
		}
		const uint8_t reqPrefillMask = (_queue && !mvkBarrierTestUnsignaledCanonicalSlot0())
			? _queue->getSupportedBarrierStageMask()
			: 0u;
		missingSeedMask = static_cast<uint8_t>(reqPrefillMask & ~_encodingContext.fenceSlots.canonicalSignaledStageMask);

		// Case B: a prefilled CB arrives first in this submission (`_activeMTLCommandBuffer == nil`),
		// while persistent live slots (1..63), unseeded canonical slot-0 fences for supported stages,
		// or a pending MetalFX post-encode MTLEvent remain outstanding on this queue. Materialize a
		// live handoff CB before enqueuing the prefilled CB.
		const bool needFenceHandoff = getDevice()->barriersUseFences() &&
		                              (_encodingContext.fenceSlots.hasAnyLiveSlot() || missingSeedMask != 0u);
		const bool needMetalFXHandoff = (_queue && _queue->hasCommittedMetalFXPostEventSeq());
		if (!_activeMTLCommandBuffer && handoff && (needFenceHandoff || needMetalFXHandoff)) {
			getActiveMTLCommandBuffer();
		}
	}

	if (_activeMTLCommandBuffer) {
		// Case A / Case C: commit the preceding CB before replacing `_activeMTLCommandBuffer`.
		// Only sync to canonical slot 0 if a live CB precedes a prefilled CB and wasn't already prefilled.
		if (handoff && !_activeCBIsPrefilled && getDevice()->barriersUseFences()) {
			_encodingContext.syncFences(getDevice(), _activeMTLCommandBuffer, missingSeedMask);
			_encodingContext.resetPrefillCanonical();
		}
		commitActiveMTLCommandBuffer(false);
		if (handoff && _queue && _queue->hasCommittedMetalFXPostEventSeq()) {
			getActiveMTLCommandBuffer();		// creates live handoff CB + emits encodePendingMetalFXPostEventWait
			commitActiveMTLCommandBuffer(false);
		}
	}

	if (handoff) {
		_encodingContext.resetPrefillCanonical();
	}

	_activeMTLCommandBuffer = [mtlCmdBuff retain];		// retained to handle prefilled
	_activeCBIsPrefilled = isPrefilled;
	[_activeMTLCommandBuffer enqueue];
}

// Commits and releases the currently active MTLCommandBuffer, optionally signalling
// when the MTLCommandBuffer is done. The first time this is called, it will wait on
// any semaphores. We have delayed signalling the semaphores as long as possible to
// allow as much filling of the MTLCommandBuffer as possible before forcing a wait.
VkResult MVKQueueCommandBufferSubmission::commitActiveMTLCommandBuffer(bool signalCompletion) {

	// If using inline semaphore waiting, do so now.
	// When prefilled command buffers are used, multiple commits will happen because native semaphore
	// waits need to be committed before the prefilled command buffer is committed. Since semaphores
	// will reset their internal signal flag on wait, we need to make sure that we only wait once, otherwise we will freeze.
	// Another option to wait on emulated semaphores once is to do it in the execute function, but doing it here
	// should be more performant when prefilled command buffers aren't used, because we spend time encoding commands
	// first, thus giving the command buffer signalling these semaphores more time to complete.
	if ( !_emulatedWaitDone ) {
		// Long-CB attribution: an emulated semaphore BLOCKS this thread here, so a submission held
		// at this point has not committed anything yet — a different stall shape from a GPU idling
		// on an already-committed command buffer, and the record has to tell them apart. Time the
		// loop and stamp it onto the 'M' waits execute() already journaled. journalIfAny(), not
		// journal(): the waits are already there if there are any, and creating one here would
		// hang an X-record handler off every otherwise-empty command buffer.
		MVKEncoderJournal* journal = _encodingContext.journalIfAny();
		uint64_t emuStartMs = journal ? mvkGetRuntimeNanoseconds() / 1000000ull : 0;
		for (auto& ws : _waitSemaphores) { ws.encodeWait(nil); }
		if (journal) {
			uint32_t blockedMs = (uint32_t)((mvkGetRuntimeNanoseconds() / 1000000ull) - emuStartMs);
			for (auto& w : journal->waits) { if (w.kind == 'M') { w.blockedMs = blockedMs; } }
		}
		_emulatedWaitDone = true;
	}

	// The visibility result buffer will be returned to its pool when the active MTLCommandBuffer
	// finishes executing, and therefore cannot be used beyond the active MTLCommandBuffer.
	// By now, it's been submitted to the MTLCommandBuffer, so remove it from the encoding context,
	// to ensure a fresh one will be used by commands executing on any subsequent MTLCommandBuffers.
	if (_encodingContext.visibilityResultBuffer.buffer())
		_device->returnVisibilityBuffer(std::move(_encodingContext.visibilityResultBuffer));

	// BarrierFenceSlots persist across submissions on this MVKQueue, so live submissions skip
	// syncFences() BlitEncoders unless MVK_BARRIER_TEST_SYNC_FENCES=1 restores legacy slot-0 handoff.
	// Do not re-encode into an already-sealed prefilled CB (`_activeCBIsPrefilled`).
	const bool syncFencesOnSubmit = _device->isBarrierTestSyncFences();
	if (getDevice()->barriersUseFences() && signalCompletion) {
		if (syncFencesOnSubmit && _activeMTLCommandBuffer && !_activeCBIsPrefilled) {
			_encodingContext.syncFences(getDevice(), _activeMTLCommandBuffer);
			_encodingContext.resetPrefillCanonical();
		} else if (_device->usesSingleQueueSemaphores() && !_activeCBIsPrefilled) {
			// SingleQueue semaphores encode no MTLEvent wait between VkQueueSubmits, so promote any
			// live producer slots touched in this submission into consumer wait rows on CPU (0 Metal encoders).
			_encodingContext.promoteUpdatedSlotsToWaits();
		} else if (_activeCBIsPrefilled && !MVKCommandEncoder::prefillTestNoHandoff()) {
			_encodingContext.resetPrefillCanonical();
		}
		if (!_activeCBIsPrefilled) {
			_encodingContext.onSubmissionCommitted();
		}
		if (_device->isBarrierTestGlobalFences()) {
			_device->storeTestGlobalBarrierSlots(_encodingContext.fenceSlots);
		} else {
			_queue->getBarrierFenceSlots() = _encodingContext.fenceSlots;
		}
	}

	// If we need to signal completion, use getActiveMTLCommandBuffer() to ensure at least
	// one MTLCommandBuffer is used, otherwise if this instance has no content, it will not
	// finish(), signal the fence and semaphores, and be destroyed.
	// Use temp var for MTLCommandBuffer commit and release because completion callback
	// may destroy this instance before this function ends.
	id<MTLCommandBuffer> mtlCmdBuff = signalCompletion ? getActiveMTLCommandBuffer() : _activeMTLCommandBuffer;
	_activeMTLCommandBuffer = nil;
	_activeCBIsPrefilled = false;
	_encodingContext.hasPriorMTLCommandBufferWork = false;
	_encodingContext.crossStageWaitedComputeSlots = 0;
	_encodingContext.activeCBMayHaveTouchedSparseAlias = false;
	_encodingContext.activeCBHasUnsplitSparseAliasWrite = false;
	const uint64_t pendingMfxSeq = _encodingContext.metalFXPendingPostEventSeq;
	_encodingContext.metalFXPendingPostEventSeq = 0;

	// Long-CB attribution (long command-buffer stalls): hand this MTLCommandBuffer's encoder journal to a
	// completed handler that writes the X block when the GPU span crosses the threshold. Registered
	// BEFORE the finish() handler so it can never run after this submission is destroyed, and it
	// captures only heap data it owns (never `this`).
	MVKEncoderJournal* journal = _encodingContext.takeJournal();
	MVKCommandBufferFaultSummary faultSummary = _encodingContext.takeFaultSummary();
	if (mtlCmdBuff) {
		if (journal) { mvkAddLongCommandBufferAttributionHandler(mtlCmdBuff, journal); }

		uint64_t startTime = getPerformanceTimestamp();
		MVKDevice* mvkDev = _device;
		auto liveDev = mvkDev->getLiveDeviceToken();
		std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder> gpuRecorder = mvkDev->getGPUIntervalRecorder();
		MVKQueue* queue = _queue;
		const uint32_t qfIdx = queue ? queue->getQueueFamilyIndex() : 0u;
		const uint32_t qIdx = queue ? queue->getIndex() : 0u;
		uint64_t ticket = _retainTicket;
		const bool retainTicketRefForSplit = (!signalCompletion && ticket != 0 && queue != nullptr);
		if (retainTicketRefForSplit) { queue->retainTicketRef(ticket); }
		if (queue) { queue->retain(); }
		mvkDev->beginAsyncCompletion();
		[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
			// Run BEFORE this->finish() so markLost() is visible before _fence->signal()
			// wakes vkWaitForFences callers. Qualified `queue->...` keeps lock-I/O checks clean.
			if (mtlCB.status == MTLCommandBufferStatusError && queue) {
				queue->handleMTLCommandBufferError(mtlCB, &faultSummary);
			}
			if (MVKDevice* dev = liveDev ? liveDev->load(std::memory_order_acquire) : nullptr) {
				dev->recordCommandBufferCompletionPerf(startTime, mtlCB);
			}
			mvkRecordMTLCommandBufferGPUInterval(gpuRecorder, qfIdx, qIdx, mtlCB);
			if (signalCompletion) { this->finish(); }	// Must be the last thing the submission callback does before ticket/async release.
			if (retainTicketRefForSplit) { queue->releaseRetainTicket(ticket); }
			if (queue) { queue->release(); }
			mvkDev->endAsyncCompletion();
		}];
	} else {
		delete journal;
	}

	MVKSmallVector<MVKSemaphore*, 4> asyncReleaseSems;
	if (signalCompletion && _asyncExecHeldUnreadySignals) {
		_asyncExecHeldUnreadySignals = false;
		asyncReleaseSems.reserve(_signalSemaphores.size());
		for (auto& ss : _signalSemaphores) {
			if (ss.isBinarySemaphore()) {
				MVKSemaphore* sem = ss.getSemaphore();
				sem->retain();
				asyncReleaseSems.push_back(sem);
			}
		}
	}

	// Retrieve the result before committing MTLCommandBuffer, because finish() will destroy this instance.
	VkResult rslt = mtlCmdBuff ? getConfigurationResult() : VK_ERROR_OUT_OF_POOL_MEMORY;
	if (mtlCmdBuff && !_device->shouldSkipPreCommitFlush()) {
		_device->flushResidencySet();
	}
	const uint8_t canonicalSeededMask = _encodingContext.fenceSlots.canonicalSignaledStageMask;
	const bool hasUnreadyWait = _hasUnreadyWait;
	MVKQueue* commitQueue = _queue;
	if (commitQueue) {
		if (mtlCmdBuff && canonicalSeededMask != 0u) {
			commitQueue->noteSeededCanonicalFences(canonicalSeededMask);
		}
		commitQueue->commitMTL3CommandBuffer(mtlCmdBuff, hasUnreadyWait, pendingMfxSeq);
	} else {
		[mtlCmdBuff commit];
	}
	[mtlCmdBuff release];		// retained

	for (MVKSemaphore* sem : asyncReleaseSems) {
		sem->releaseUnreadySignal();
		sem->release();
	}

	// If we need to signal completion, but an error occurred and the MTLCommandBuffer
	// was not created, call the finish() function directly.
	if (signalCompletion && !mtlCmdBuff) { finish(); }

	return rslt;
}

MVKQueue::MVKMetalFXPostEventSync::~MVKMetalFXPostEventSync() {
	[_event release];
	_event = nil;
}

id<MTLEvent> MVKQueue::MVKMetalFXPostEventSync::getEvent(id<MTLDevice> mtlDev) {
	if (!mtlDev) { return nil; }
	std::call_once(_eventOnce, [this, mtlDev] {
		@autoreleasepool {
			id<MTLEvent> ev = [mtlDev newEvent];
			if (ev) {
				[ev setLabel: @"MoltenVK MetalFX Post-Encode Sync"];
				_event = ev;
			}
		}
	});
	return _event;
}

void MVKQueue::encodeMetalFXPostEventWaitValue(id<MTLCommandBuffer> mtlCmdBuff, uint64_t seq) {
	if (!mtlCmdBuff || seq == 0u) { return; }
	if (id<MTLEvent> mfxEv = getMetalFXSyncEvent()) {
		[mtlCmdBuff encodeWaitForEvent: mfxEv value: seq];
	}
}

void MVKQueue::encodePendingMetalFXPostEventWait(id<MTLCommandBuffer> mtlCmdBuff) {
	if (!mtlCmdBuff) { return; }
	const uint64_t seq = _metalFXPostEventSync.consumeCommitted();
	if (seq != 0u) {
		encodeMetalFXPostEventWaitValue(mtlCmdBuff, seq);
	}
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
void MVKQueue::commitMTL3CommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool hasWaitSemaphores, uint64_t committedMetalFXSeq) {
	if (!mtlCmdBuff) { return; }
	if (committedMetalFXSeq == 0u && (!_sparsePreDrainEvent || !_device || !_device->hasAnySparseResource())) {
		noteMTL3WorkSubmitted();
		[mtlCmdBuff commit];
		return;
	}
	std::lock_guard<std::mutex> drainLock(_mtl3DrainMutex);
	noteMTL3WorkSubmitted();
	const bool isWaitFree = !hasWaitSemaphores && !hasPendingTimelineWait() && getPendingSparseTimelineWaitCount() == 0;
	if (_sparsePreDrainEvent && _device && _device->hasAnySparseResource() && isWaitFree) {
		uint64_t seq = allocateSparsePreDrainSeq();
		[mtlCmdBuff encodeSignalEvent: _sparsePreDrainEvent value: seq];
		advanceLastWaitFreePreDrainSeq(seq);
	}
	[mtlCmdBuff commit];
	if (committedMetalFXSeq != 0u) {
		noteCommittedMetalFXPostEventSeq(committedMetalFXSeq, isWaitFree);
	}
}

id<MTLCommandBuffer> MVKQueue::createPreDrainMTLCommandBuffer() {
	MTLCommandBufferDescriptor* desc = [MTLCommandBufferDescriptor new];
	desc.retainedReferences = getMVKConfig().retainCbReferences;
	id<MTLCommandBuffer> mtlCmdBuff = [_mtlQueue commandBufferWithDescriptor: desc];
	[desc release];
	if (mtlCmdBuff) {
		setMetalObjectLabel(mtlCmdBuff, @"MoltenVK Sparse PreDrain");
		MVKDevice* mvkDev = _device;
		std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder> gpuRecorder = mvkDev->getGPUIntervalRecorder();
		const uint32_t qfIdx = getQueueFamilyIndex();
		const uint32_t qIdx = getIndex();
		retain();
		mvkDev->beginAsyncCompletion();
		[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
			mvkRecordMTLCommandBufferGPUInterval(gpuRecorder, qfIdx, qIdx, mtlCB);
			if (mtlCB.status == MTLCommandBufferStatusError) { handleMTLCommandBufferError(mtlCB); }
			release();
			mvkDev->endAsyncCompletion();
		}];
	}
	return mtlCmdBuff;
}

struct MVKSparsePreFlushCtx {
	MVKSmallVector<MVKSemaphoreSubmitInfo>* waitSemaphores;
	MVKSmallVector<MVKImage*, 4>* flushImages;
};

void MVKQueueBindSparseSubmission::encodeOpaqueSparsePreFlush(void* raw, id<MTLCommandBuffer> preFlushCB) {
	auto* ctx = static_cast<MVKSparsePreFlushCtx*>(raw);
	for (auto& ws : *ctx->waitSemaphores) {
		ws.encodeWait(nil);
		ws.encodeWait(preFlushCB);
	}
	for (MVKImage* img : *ctx->flushImages) { img->encodeOpaqueSparseFlush(preFlushCB); }
}
#endif

id<MTLCommandBuffer> MVKQueueCommandBufferSubmission::splitActiveMTLCommandBufferForSparseAlias() {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	id<MTLSharedEvent> aliasEvent = _queue ? _queue->getSparseAliasEvent() : nil;
	if (_activeMTLCommandBuffer && aliasEvent) {
		if (_device->isBarrierTestSyncFences() && getDevice()->barriersUseFences() && !_activeCBIsPrefilled) {
			_encodingContext.syncFences(getDevice(), _activeMTLCommandBuffer);
		}
		uint64_t aliasSeq = _queue->allocateSparseAliasSeq();
		[_activeMTLCommandBuffer encodeSignalEvent: aliasEvent value: aliasSeq];
		if (!_activeCBIsPrefilled && getDevice()->barriersUseFences()) {
			_encodingContext.onSubmissionCommitted();
		}
		commitActiveMTLCommandBuffer(false);
		if (_device->isBarrierTestSyncFences()) {
			_encodingContext.resetPrefillCanonical();
		}
		id<MTLCommandBuffer> nextCB = getActiveMTLCommandBuffer();
		if (nextCB) {
			[nextCB encodeWaitForEvent: aliasEvent value: aliasSeq];
		}
		return nextCB;
	}
#endif
	return _activeMTLCommandBuffer;
}

// Be sure to retain() any API objects referenced in this function, and release() them in the
// destructor (or superclass destructor). It is possible for rare race conditions to result
// in the app destroying API objects before this function completes execution. For example,
// this may occur if a GPU semaphore here triggers another submission that triggers a fence,
// and the app immediately destroys objects. Rare, but it has been encountered.
void MVKQueueCommandBufferSubmission::releaseAsyncExecUnreadySignals() {
	if (!_asyncExecHeldUnreadySignals) { return; }
	_asyncExecHeldUnreadySignals = false;
	for (const auto& ss : _signalSemaphores) { ss.releaseUnreadyBinarySignal(); }
}

void MVKQueueCommandBufferSubmission::releaseTimelineUnreadySignals() {
	if (!_timelineHeldUnreadySignals) { return; }
	_timelineHeldUnreadySignals = false;
	for (const auto& ss : _signalSemaphores) { ss.releaseUnreadyBinarySignal(); }
}

void MVKQueueCommandBufferSubmission::finish() {

	// Performed here instead of as part of execute() for rare case where app destroys queue
	// immediately after a waitIdle() is cleared by fence below, taking the capture scope with it.
	_queue->_submissionCaptureScope->endScope();

	// If using inline semaphore signaling, do so now.
	for (auto& ss : _signalSemaphores) { ss.encodeSignal(nil); }

	releaseTimelineUnreadySignals();
	releaseAsyncExecUnreadySignals();

	// If a fence exists, signal it.
	if (_fence) { _fence->signal(); }

	this->destroy();
}

// On device loss, the fence and signal semaphores may be signalled early, and they might then
// be destroyed on the waiting thread before this submission is done with them. We therefore
// retain() each here to ensure they live long enough for this submission to finish using them.
MVKQueueCommandBufferSubmission::MVKQueueCommandBufferSubmission(MVKQueue* queue,
																 const VkSubmitInfo2* pSubmit,
																 VkFence fence,
																 MVKCommandUse cmdUse) :
	MVKQueueSubmission(queue,
					   pSubmit ? pSubmit->waitSemaphoreInfoCount : 0,
					   pSubmit ? pSubmit->pWaitSemaphoreInfos : nullptr),
	_fence((MVKFence*)fence),
	_commandUse(cmdUse) {
	
	if (_fence) { _fence->retain(); }
	_encodingContext.mvkQueue = queue;

	// pSubmit can be null if just tracking the fence alone
	if (pSubmit) {
		uint32_t ssCnt = pSubmit->signalSemaphoreInfoCount;
		_signalSemaphores.reserve(ssCnt);
		for (uint32_t i = 0; i < ssCnt; i++) {
			_signalSemaphores.emplace_back(pSubmit->pSignalSemaphoreInfos[i]);
			if (_signalSemaphores.back().isBinarySemaphore()) {
				_signalSemaphores.back().value = _signalSemaphores.back().getSemaphore()->reserveSignalToken();
			}
		}
	}
	if (_queue && _queue->_execQueue && !_signalSemaphores.empty()) {
		for (const auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
		_asyncExecHeldUnreadySignals = true;
	}
}

// Diagnostic override reproducing legacy _fence clobber when
// VkTimelineSemaphoreSubmitInfo carries signalSemaphoreValueCount > 0 with signalSemaphoreCount == 0.
static bool mvkSyncTestUnboundedTimelineSubmitValues() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SYNC_TEST_UNBOUNDED_TIMELINE_VALUES")); }();
	return on;
#else
	return false;
#endif
}

// On device loss, the fence and signal semaphores may be signalled early, and they might then
// be destroyed on the waiting thread before this submission is done with them. We therefore
// retain() each here to ensure they live long enough for this submission to finish using them.
MVKQueueCommandBufferSubmission::MVKQueueCommandBufferSubmission(MVKQueue* queue,
																 const VkSubmitInfo* pSubmit,
																 VkFence fence,
																 MVKCommandUse cmdUse)
	: MVKQueueSubmission(queue,
						 pSubmit ? pSubmit->waitSemaphoreCount : 0,
						 pSubmit ? pSubmit->pWaitSemaphores : nullptr,
						 pSubmit ? pSubmit->pWaitDstStageMask : nullptr),

	_fence((MVKFence*)fence),
	_commandUse(cmdUse) {
	
	if (_fence) { _fence->retain(); }
	_encodingContext.mvkQueue = queue;

    // pSubmit can be null if just tracking the fence alone
    if (pSubmit) {
		uint32_t ssCnt = pSubmit->signalSemaphoreCount;
		_signalSemaphores.reserve(ssCnt);
		for (uint32_t i = 0; i < ssCnt; i++) {
			_signalSemaphores.emplace_back(pSubmit->pSignalSemaphores[i], 0);
			if (_signalSemaphores.back().isBinarySemaphore()) {
				_signalSemaphores.back().value = _signalSemaphores.back().getSemaphore()->reserveSignalToken();
			}
		}

		VkTimelineSemaphoreSubmitInfo* pTimelineSubmit = nullptr;
        for (const auto* next = (const VkBaseInStructure*)pSubmit->pNext; next; next = next->pNext) {
            switch (next->sType) {
                case VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO:
                    pTimelineSubmit = (VkTimelineSemaphoreSubmitInfo*)next;
                    break;
                default:
                    break;
            }
        }
        if (pTimelineSubmit) {
            if (pTimelineSubmit->pWaitSemaphoreValues) {
                uint32_t wsvCnt = std::min<uint32_t>(pTimelineSubmit->waitSemaphoreValueCount, (uint32_t)_waitSemaphores.size());
                for (uint32_t i = 0; i < wsvCnt; i++) {
                    if (_waitSemaphores[i].isTimelineSemaphore()) {
                        _waitSemaphores[i].value = pTimelineSubmit->pWaitSemaphoreValues[i];
                    }
                }
            }
            if (_signalSemaphores.empty() &&
                mvkSyncTestUnboundedTimelineSubmitValues() &&
                pTimelineSubmit->signalSemaphoreValueCount > 0 &&
                pTimelineSubmit->pSignalSemaphoreValues &&
                pTimelineSubmit->pSignalSemaphoreValues[0] == 0 &&
                _fence) {
                _fence->release();
                _fence = nullptr;
            } else if (pTimelineSubmit->pSignalSemaphoreValues) {
                uint32_t ssvCnt = std::min<uint32_t>(pTimelineSubmit->signalSemaphoreValueCount, (uint32_t)_signalSemaphores.size());
                for (uint32_t i = 0; i < ssvCnt; i++) {
                    if (_signalSemaphores[i].isTimelineSemaphore()) {
                        _signalSemaphores[i].value = pTimelineSubmit->pSignalSemaphoreValues[i];
                    }
                }
            }
        }
    }
	if (_queue && _queue->_execQueue && !_signalSemaphores.empty()) {
		for (const auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
		_asyncExecHeldUnreadySignals = true;
	}
}

void MVKQueueCommandBufferSubmission::armRetainTicket() {
	if (_retainTicket == 0 && _queue && _device &&
		_device->hasResidencySet() && _device->getMVKConfig().retainCbReferences &&
		!_device->isResidencyTestNoDeferredRelease()) {
		_retainTicket = _queue->acquireRetainTicket();
	}
}

MVKQueueCommandBufferSubmission::~MVKQueueCommandBufferSubmission() {
	if (_retainTicket && _queue) {
		_queue->releaseRetainTicket(_retainTicket);
		_retainTicket = 0;
	}
	releaseTimelineUnreadySignals();
	releaseAsyncExecUnreadySignals();
	if (_fence) { _fence->release(); }
}


template <size_t N>
void MVKQueueFullCommandBufferSubmission<N>::submitCommandBuffers() {
	uint64_t startTime = getPerformanceTimestamp();

	for (auto& cbInfo : _cmdBuffers) { cbInfo.commandBuffer->submit(this, &_encodingContext); }

	addPerformanceInterval(getPerformanceStats().queue.submitCommandBuffers, startTime);
}

template <size_t N>
MVKQueueFullCommandBufferSubmission<N>::MVKQueueFullCommandBufferSubmission(MVKQueue* queue,
																			const VkSubmitInfo2* pSubmit,
																			VkFence fence,
																			MVKCommandUse cmdUse)
	: MVKQueueCommandBufferSubmission(queue, pSubmit, fence, cmdUse) {

	if (pSubmit) {
		uint32_t cbCnt = pSubmit->commandBufferInfoCount;
		_cmdBuffers.reserve(cbCnt);
		for (uint32_t i = 0; i < cbCnt; i++) {
			_cmdBuffers.emplace_back(pSubmit->pCommandBufferInfos[i]);
			// this ORDER is the fix. See MVKCommandBuffer:prepareForSubmissionCycle — the
			// line below is the earliest read of a command buffer's result in a submission cycle,
			// so a reusable buffer's recoverable OOM has to be cleared here or not at all.
			_cmdBuffers.back().commandBuffer->prepareForSubmissionCycle();
			setConfigurationResult(_cmdBuffers.back().commandBuffer->getConfigurationResult());
		}
	}
}

template <size_t N>
MVKQueueFullCommandBufferSubmission<N>::MVKQueueFullCommandBufferSubmission(MVKQueue* queue,
																			const VkSubmitInfo* pSubmit,
																			VkFence fence,
																			MVKCommandUse cmdUse)
	: MVKQueueCommandBufferSubmission(queue, pSubmit, fence, cmdUse) {

	if (pSubmit) {
		uint32_t cbCnt = pSubmit->commandBufferCount;
		_cmdBuffers.reserve(cbCnt);
		for (uint32_t i = 0; i < cbCnt; i++) {
			_cmdBuffers.emplace_back(pSubmit->pCommandBuffers[i]);
			// same ordering as the VkSubmitInfo2 constructor above, and for the same reason.
			_cmdBuffers.back().commandBuffer->prepareForSubmissionCycle();
			setConfigurationResult(_cmdBuffers.back().commandBuffer->getConfigurationResult());
		}
	}
}


#pragma mark -
#pragma mark MVKQueueBindSparseSubmission

MVKQueueBindSparseSubmission::MVKQueueBindSparseSubmission(MVKQueue* queue,
														   const VkBindSparseInfo* pBindInfos,
														   uint32_t bindInfoCount,
														   VkFence fence) :
	MVKQueueSubmission(queue,
					   (pBindInfos && bindInfoCount > 0) ? pBindInfos[0].waitSemaphoreCount : 0,
					   (pBindInfos && bindInfoCount > 0) ? pBindInfos[0].pWaitSemaphores : nullptr,
					   nullptr),
	_fence((MVKFence*)fence) {

	if (_fence) { _fence->retain(); }
	if (!pBindInfos || bindInfoCount == 0) { return; }

	// In a coalesced semaphore-compatible span, only pBindInfos[0] may carry wait semaphores
	// and only pBindInfos[bindInfoCount - 1] may carry signal semaphores.
	if (!_waitSemaphores.empty()) {
		for (const auto* next = (const VkBaseInStructure*)pBindInfos[0].pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
				const auto* pTimeline = (const VkTimelineSemaphoreSubmitInfo*)next;
				if (pTimeline->pWaitSemaphoreValues) {
					uint32_t wCnt = std::min<uint32_t>(pTimeline->waitSemaphoreValueCount, (uint32_t)_waitSemaphores.size());
					for (uint32_t i = 0; i < wCnt; i++) {
						if (_waitSemaphores[i].isTimelineSemaphore()) { _waitSemaphores[i].value = pTimeline->pWaitSemaphoreValues[i]; }
					}
				}
				break;
			}
		}
	}

	const VkBindSparseInfo& lastInfo = pBindInfos[bindInfoCount - 1];
	uint32_t ssCnt = lastInfo.signalSemaphoreCount;
	_signalSemaphores.reserve(ssCnt);
	for (uint32_t i = 0; i < ssCnt; i++) {
		_signalSemaphores.emplace_back(lastInfo.pSignalSemaphores[i], 0);
		if (_signalSemaphores.back().isBinarySemaphore()) {
			_signalSemaphores.back().value = _signalSemaphores.back().getSemaphore()->reserveSignalToken();
		}
	}
	if (!_signalSemaphores.empty()) {
		for (const auto* next = (const VkBaseInStructure*)lastInfo.pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
				const auto* pTimeline = (const VkTimelineSemaphoreSubmitInfo*)next;
				if (pTimeline->pSignalSemaphoreValues) {
					uint32_t sCnt = std::min<uint32_t>(pTimeline->signalSemaphoreValueCount, (uint32_t)_signalSemaphores.size());
					for (uint32_t i = 0; i < sCnt; i++) {
						if (_signalSemaphores[i].isTimelineSemaphore()) { _signalSemaphores[i].value = pTimeline->pSignalSemaphoreValues[i]; }
					}
				}
				break;
			}
		}
	}
	if (_queue && _queue->_execQueue && !_signalSemaphores.empty()) {
		for (const auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
		_asyncExecHeldUnreadySignals = true;
	}

	for (uint32_t bIdx = 0; bIdx < bindInfoCount; bIdx++) {
		const VkBindSparseInfo& bsi = pBindInfos[bIdx];

		for (uint32_t i = 0; i < bsi.bufferBindCount; i++) {
			const auto& src = bsi.pBufferBinds[i];
			MVKBuffer* mvkBuff = (MVKBuffer*)src.buffer;
			if (_bufferBinds.empty() || _bufferBinds.back().mvkBuff != mvkBuff) {
				auto& dst = _bufferBinds.emplace_back();
				dst.mvkBuff = mvkBuff;
				if (dst.mvkBuff) { dst.mvkBuff->retain(); }
			}
			auto& dst = _bufferBinds.back();
			dst.binds.reserve(dst.binds.size() + src.bindCount);
			for (uint32_t j = 0; j < src.bindCount; j++) {
				const auto& sb = src.pBinds[j];
				MVKSparseMemoryBindCopy b;
				b.resourceOffset = sb.resourceOffset;
				b.size = sb.size;
				b.mvkMem = (MVKDeviceMemory*)sb.memory;
				if (b.mvkMem) { b.mvkMem->retain(); }
				b.memoryOffset = sb.memoryOffset;
				b.flags = sb.flags;
				dst.binds.push_back(b);
			}
		}

		for (uint32_t i = 0; i < bsi.imageOpaqueBindCount; i++) {
			const auto& src = bsi.pImageOpaqueBinds[i];
			MVKImage* mvkImg = (MVKImage*)src.image;
			if (_imageOpaqueBinds.empty() || _imageOpaqueBinds.back().mvkImg != mvkImg) {
				auto& dst = _imageOpaqueBinds.emplace_back();
				dst.mvkImg = mvkImg;
				if (dst.mvkImg) { dst.mvkImg->retain(); }
			}
			auto& dst = _imageOpaqueBinds.back();
			dst.binds.reserve(dst.binds.size() + src.bindCount);
			for (uint32_t j = 0; j < src.bindCount; j++) {
				const auto& sb = src.pBinds[j];
				MVKSparseMemoryBindCopy b;
				b.resourceOffset = sb.resourceOffset;
				b.size = sb.size;
				b.mvkMem = (MVKDeviceMemory*)sb.memory;
				if (b.mvkMem) { b.mvkMem->retain(); }
				b.memoryOffset = sb.memoryOffset;
				b.flags = sb.flags;
				dst.binds.push_back(b);
			}
		}

		for (uint32_t i = 0; i < bsi.imageBindCount; i++) {
			const auto& src = bsi.pImageBinds[i];
			MVKImage* mvkImg = (MVKImage*)src.image;
			if (_imageBinds.empty() || _imageBinds.back().mvkImg != mvkImg) {
				auto& dst = _imageBinds.emplace_back();
				dst.mvkImg = mvkImg;
				if (dst.mvkImg) { dst.mvkImg->retain(); }
			}
			auto& dst = _imageBinds.back();
			dst.binds.reserve(dst.binds.size() + src.bindCount);
			for (uint32_t j = 0; j < src.bindCount; j++) {
				const auto& sb = src.pBinds[j];
				MVKSparseImageMemoryBindCopy b;
				b.subresource = sb.subresource;
				b.offset = sb.offset;
				b.extent = sb.extent;
				b.mvkMem = (MVKDeviceMemory*)sb.memory;
				if (b.mvkMem) { b.mvkMem->retain(); }
				b.memoryOffset = sb.memoryOffset;
				b.flags = sb.flags;
				dst.binds.push_back(b);
			}
		}
	}
}

void MVKQueueBindSparseSubmission::armRetainTicket() {
	if (_retainTicket == 0 && _queue && _device &&
		_device->hasResidencySet() && _device->getMVKConfig().retainCbReferences &&
		!_device->isResidencyTestNoDeferredRelease()) {
		_retainTicket = _queue->acquireRetainTicket();
	}
}

void MVKQueueBindSparseSubmission::releaseAsyncExecUnreadySignals() {
	if (!_asyncExecHeldUnreadySignals) { return; }
	_asyncExecHeldUnreadySignals = false;
	for (const auto& ss : _signalSemaphores) { ss.releaseUnreadyBinarySignal(); }
}

MVKQueueBindSparseSubmission::~MVKQueueBindSparseSubmission() {
	if (_retainTicket && _queue) {
		_queue->releaseRetainTicket(_retainTicket);
		_retainTicket = 0;
	}
	for (auto& bb : _bufferBinds) {
		for (auto& b : bb.binds) { if (b.mvkMem) { b.mvkMem->release(); } }
		if (bb.mvkBuff) { bb.mvkBuff->release(); }
	}
	for (auto& ib : _imageOpaqueBinds) {
		for (auto& b : ib.binds) { if (b.mvkMem) { b.mvkMem->release(); } }
		if (ib.mvkImg) { ib.mvkImg->release(); }
	}
	for (auto& ib : _imageBinds) {
		for (auto& b : ib.binds) { if (b.mvkMem) { b.mvkMem->release(); } }
		if (ib.mvkImg) { ib.mvkImg->release(); }
	}
	if (_timelineHeldUnreadySignals) {
		_timelineHeldUnreadySignals = false;
		for (const auto& ss : _signalSemaphores) { ss.releaseUnreadyBinarySignal(); }
	}
	releaseAsyncExecUnreadySignals();
	if (_fence) { _fence->release(); }
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	[_cmdBuffer4 release];
	_cmdBuffer4 = nil;
	[_cmdAllocator4 release];
	_cmdAllocator4 = nil;
#endif
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
static constexpr size_t kMVKSparseMaxBatchOps = 64;

struct API_AVAILABLE(macos(26.4), ios(26.4), tvos(26.4), visionos(26.4)) MVKSparseBufferBatch {
	id<MTL4CommandQueue> q4;
	id<MTLBuffer> mtlBuff;
	bool allowBatch;
	id<MTLHeap> curHeap = nil;
	MVKSmallVector<MTL4UpdateSparseBufferMappingOperation, 64> ops;

	MVKSparseBufferBatch(id<MTL4CommandQueue> q, id<MTLBuffer> b, bool batch)
		: q4(q), mtlBuff(b), allowBatch(batch) {}

	~MVKSparseBufferBatch() { flush(); }

	void flush() {
		if (ops.empty()) { return; }
		[q4 updateBufferMappings: mtlBuff heap: curHeap operations: ops.data() count: ops.size()];
		ops.clear();
	}

	bool overlaps(NSUInteger firstTile, NSUInteger tileCount) const {
		NSUInteger endTile = firstTile + tileCount;
		for (const auto& op : ops) {
			NSUInteger opStart = op.bufferRange.location;
			NSUInteger opEnd = opStart + op.bufferRange.length;
			if (firstTile < opEnd && opStart < endTile) { return true; }
		}
		return false;
	}

	void push(id<MTLHeap> heap, const MTL4UpdateSparseBufferMappingOperation& op) {
		const size_t limit = allowBatch ? kMVKSparseMaxBatchOps : 1;
		if (!ops.empty() && (heap != curHeap || ops.size() >= limit || overlaps(op.bufferRange.location, op.bufferRange.length))) {
			flush();
		}
		curHeap = heap;
		ops.push_back(op);
	}
};

struct API_AVAILABLE(macos(26.4), ios(26.4), tvos(26.4), visionos(26.4)) MVKSparseTextureBatch {
	id<MTL4CommandQueue> q4;
	id<MTLTexture> mtlTex;
	bool allowBatch;
	id<MTLHeap> curHeap = nil;
	MVKSmallVector<MTL4UpdateSparseTextureMappingOperation, 64> ops;

	MVKSparseTextureBatch(id<MTL4CommandQueue> q, id<MTLTexture> t, bool batch)
		: q4(q), mtlTex(t), allowBatch(batch) {}

	~MVKSparseTextureBatch() { flush(); }

	void flush() {
		if (ops.empty()) { return; }
		[q4 updateTextureMappings: mtlTex heap: curHeap operations: ops.data() count: ops.size()];
		ops.clear();
	}

	static bool intervalsOverlap(NSUInteger a0, NSUInteger aLen, NSUInteger b0, NSUInteger bLen) {
		return (a0 < b0 + bLen) && (b0 < a0 + aLen);
	}

	bool overlaps(const MTL4UpdateSparseTextureMappingOperation& cand) const {
		for (const auto& op : ops) {
			if (op.textureLevel == cand.textureLevel && op.textureSlice == cand.textureSlice &&
				intervalsOverlap(op.textureRegion.origin.x, op.textureRegion.size.width,
								 cand.textureRegion.origin.x, cand.textureRegion.size.width) &&
				intervalsOverlap(op.textureRegion.origin.y, op.textureRegion.size.height,
								 cand.textureRegion.origin.y, cand.textureRegion.size.height) &&
				intervalsOverlap(op.textureRegion.origin.z, op.textureRegion.size.depth,
								 cand.textureRegion.origin.z, cand.textureRegion.size.depth)) {
				return true;
			}
		}
		return false;
	}

	void push(id<MTLHeap> heap, const MTL4UpdateSparseTextureMappingOperation& op) {
		const size_t limit = allowBatch ? kMVKSparseMaxBatchOps : 1;
		if (!ops.empty() && (heap != curHeap || ops.size() >= limit || overlaps(op))) {
			flush();
		}
		curHeap = heap;
		ops.push_back(op);
	}
};

API_AVAILABLE(macos(26.4), ios(26.4), tvos(26.4), visionos(26.4))
static void mvkUpdateSparseBufferMappings(MVKSparseBufferBatch& batch,
										  const MVKSparseMemoryBindCopy& b,
										  uint64_t* outFirstTile = nullptr,
										  uint64_t* outTileCount = nullptr) {
	if (!batch.mtlBuff || !batch.mtlBuff.length || b.size == 0) { return; }
	const uint64_t bufBytes = batch.mtlBuff.length;
	if (b.resourceOffset >= bufBytes) { return; }
	const NSUInteger totalBufTiles = (NSUInteger)(bufBytes / kMVKSparseBufferBlockSize);
	uint64_t clampedSize = std::min<uint64_t>(b.size, bufBytes - b.resourceOffset);
	NSUInteger firstTile = (NSUInteger)(b.resourceOffset / kMVKSparseBufferBlockSize);
	NSUInteger tileCount = (NSUInteger)std::max<uint64_t>(1ULL, mvkCeilingDivide(clampedSize, kMVKSparseBufferBlockSize));
	if (firstTile >= totalBufTiles) { return; }
	tileCount = std::min<NSUInteger>(tileCount, totalBufTiles - firstTile);
	if (tileCount == 0) { return; }

	id<MTLHeap> heap = b.mvkMem ? b.mvkMem->getMTLHeap() : nil;
	if (b.mvkMem && !heap) { return; }
	MTL4UpdateSparseBufferMappingOperation op = {
		heap ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
		NSMakeRange(firstTile, tileCount),
		heap ? (NSUInteger)(b.memoryOffset / kMVKSparseBufferBlockSize) : 0
	};
	batch.push(heap, op);
	if (outFirstTile) { *outFirstTile = firstTile; }
	if (outTileCount) { *outTileCount = tileCount; }
}
#endif

VkResult MVKQueueBindSparseSubmission::execute() {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		auto failAndFinish = [&](VkResult err) -> VkResult {
			setConfigurationResult(err);
			finish();
			return err;
		};
		if (_device->getConfigurationResult() != VK_SUCCESS) {
			return failAndFinish(_device->getConfigurationResult());
		}
		id<MTL4CommandQueue> q4 = _queue->_mtl4SparseQueue;
		if (!q4) {
			return failAndFinish(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkQueueBindSparse(): Metal 4 sparse queue unavailable."));
		}
		id<MTLSharedEvent> syncEvent = _queue->getSparseSyncEvent();
		if (!syncEvent) {
			return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Failed to allocate Metal shared sparse sync event."));
		}
		MTLSharedEventListener* sparseListener = _device->getSparseSharedEventListener();
		if (!sparseListener) {
			return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Failed to allocate Metal shared sparse sync event listener."));
		}

		// 1. Validate & realize virtual resources and backing placement MTLHeaps BEFORE touching UAT mappings.
		MVKSmallVector<MVKImage*, 4> flushImages;
		for (auto& bb : _bufferBinds) {
			if (bb.mvkBuff && !bb.mvkBuff->getMTLBuffer()) {
				return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Failed to realize sparse MTLBuffer."));
			}
			for (auto& b : bb.binds) {
				if (b.mvkMem) {
					if (b.mvkMem->isHostMemImported() || !b.mvkMem->ensureMTLHeap() || !b.mvkMem->getMTLHeap()) {
						return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
														 "vkQueueBindSparse(): Buffer sparse bind failed (host-imported memory or MTLHeap OOM)."));
					}
					if (b.mvkMem->isMemoryHostAccessible() && !b.mvkMem->ensureMTLBuffer()) {
						return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
														 "vkQueueBindSparse(): Host-accessible sparse memory buffer OOM."));
					}
					b.mvkMem->noteSparseBufferBinding();
				}
			}
		}
		for (auto& ib : _imageOpaqueBinds) {
			if (ib.mvkImg) {
				if (!ib.mvkImg->getMTLTexture(0)) {
					return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Failed to realize sparse MTLTexture."));
				}
				if (ib.mvkImg->useOpaqueBufferSparse()) {
					if (!ib.mvkImg->getOpaqueSparseBackingBuffer()) {
						return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Opaque sparse backing MTLBuffer OOM."));
					}
					if (ib.mvkImg->hasOpaqueSparseDirtyTexture() && ib.mvkImg->isOpaqueSparseFullyBound() &&
						!mvkContains(flushImages, ib.mvkImg)) {
						flushImages.push_back(ib.mvkImg);
					}
				}
			}
			for (auto& b : ib.binds) {
				if (b.mvkMem) {
					if (b.mvkMem->isHostMemImported() || !b.mvkMem->ensureMTLHeap() || !b.mvkMem->getMTLHeap()) {
						return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
														 "vkQueueBindSparse(): Opaque image sparse bind failed (host-imported memory or MTLHeap OOM)."));
					}
					b.mvkMem->noteSparseImageBinding();
				}
			}
		}
		for (auto& ib : _imageBinds) {
			if (ib.mvkImg && !ib.mvkImg->getMTLTexture(0)) {
				return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkQueueBindSparse(): Failed to realize sparse MTLTexture."));
			}
			for (auto& b : ib.binds) {
				if (b.mvkMem) {
					if (b.mvkMem->isHostMemImported() || !b.mvkMem->ensureMTLHeap() || !b.mvkMem->getMTLHeap()) {
						return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
														 "vkQueueBindSparse(): Image residency sparse bind failed (host-imported memory or MTLHeap OOM)."));
					}
					b.mvkMem->noteSparseImageBinding();
				}
			}
		}
		bool needsOpaquePreFlush = !flushImages.empty();
		bool hasPendingTimelineWait = hasAnyUnsatisfiedWait();

		// Pre-allocate required MTL4 barrier allocator & command buffer BEFORE mutating UAT mappings on OOM.
		const bool needsRSBarrier = (!_bufferBinds.empty() || !_imageOpaqueBinds.empty() || !_imageBinds.empty()) &&
									!mvkSparseTestNoResourceStateBarrier();
		if (needsRSBarrier) {
			id<MTLDevice> mtlDev = _device->getPhysicalDevice()->getMTLDevice();
			_cmdAllocator4 = [mtlDev newCommandAllocator];
			_cmdBuffer4 = [mtlDev newCommandBuffer];
			if (!_cmdAllocator4 || !_cmdBuffer4) {
				return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
												 "vkQueueBindSparse(): Failed to allocate Metal 4 command allocator/buffer."));
			}
		}

		// 2. Unified pre-drain across ALL device MTL3 queues + opaque sparse flush via Direction A (_sparsePreDrainEvent).
		//    MVKQueue::getMTLCommandBuffer() and host-signal wakeups in MVKSync.mm are the flushResidencySet() call sites (residency policy invariant).
		bool anyPreCBTimelineWait = false;
		{
			MVKSparsePreFlushCtx preFlushCtx = { &_waitSemaphores, &flushImages };
			VkResult drainErr = VK_SUCCESS;
			if (!_device->drainDeviceMTL3WorkBeforeSparseBind(_queue, q4, needsOpaquePreFlush, hasPendingTimelineWait,
															 &MVKQueueBindSparseSubmission::encodeOpaqueSparsePreFlush, &preFlushCtx,
															 anyPreCBTimelineWait, drainErr)) {
				return failAndFinish(drainErr);
			}
		}

		// 3. Wait incoming semaphores on q4 when not already awaited by preCB above.
		if (!needsOpaquePreFlush) {
			for (auto& ws : _waitSemaphores) {
				ws.encodeWait(nil);
				ws.encodeMTL4Wait(q4);
			}
		}

		const bool allowBatch = !mvkSparseTestNoBatchCoalesce();

		// 4. Buffer sparse binds.
		for (auto& bb : _bufferBinds) {
			id<MTLBuffer> mtlBuff = bb.mvkBuff ? bb.mvkBuff->getMTLBuffer() : nil;
			MVKSparseBufferBatch bufBatch{q4, mtlBuff, allowBatch};
			for (auto& b : bb.binds) {
				uint64_t firstTile = 0, tileCount = 0;
				mvkUpdateSparseBufferMappings(bufBatch, b, &firstTile, &tileCount);
				if (bb.mvkBuff && tileCount > 0) {
					bb.mvkBuff->updateSparseTileHostMappings(firstTile, tileCount, b.mvkMem, b.memoryOffset);
					if (bb.mvkBuff->isSparseAliased()) {
						_device->updateSparseBufferAliasMappings(bb.mvkBuff, firstTile, tileCount, b.mvkMem, b.memoryOffset);
					}
				}
			}
		}

		// 5. Image opaque sparse binds.
		MVKSmallVector<MVKImage*, 4> reloadImages;
		for (auto& ib : _imageOpaqueBinds) {
			if (!ib.mvkImg) { continue; }
			if (ib.mvkImg->useOpaqueBufferSparse()) {
				id<MTLBuffer> mtlBuff = ib.mvkImg->getOpaqueSparseBackingBuffer();
				MVKSparseBufferBatch bufBatch{q4, mtlBuff, allowBatch};
				for (auto& b : ib.binds) {
					if (mvkIsAnyFlagEnabled(b.flags, VK_SPARSE_MEMORY_BIND_METADATA_BIT) || b.size == 0) { continue; }
					uint64_t firstTile = 0, tileCount = 0;
					mvkUpdateSparseBufferMappings(bufBatch, b, &firstTile, &tileCount);
					if (tileCount > 0) {
						ib.mvkImg->updateOpaqueSparseBoundPages(firstTile, tileCount, b.mvkMem != nullptr);
						if (ib.mvkImg->isSparseAliased()) {
							_device->updateSparseImageOpaqueAliasMappings(ib.mvkImg, firstTile, tileCount, b.mvkMem, b.memoryOffset);
						}
					}
				}
				if (ib.mvkImg->isOpaqueSparseFullyBound() && !mvkContains(reloadImages, ib.mvkImg)) {
					reloadImages.push_back(ib.mvkImg);
				}
				continue;
			}

			id<MTLTexture> mtlTex = ib.mvkImg->getMTLTexture(0);
			const MVKSparseTextureLayout& layout = ib.mvkImg->getSparseLayout(0);
			if (!mtlTex || layout.totalTiles == 0) { continue; }

			MVKSparseTextureBatch texBatch{q4, mtlTex, allowBatch};
			for (auto& b : ib.binds) {
				if (mvkIsAnyFlagEnabled(b.flags, VK_SPARSE_MEMORY_BIND_METADATA_BIT) || b.size == 0) { continue; }
				uint64_t startTile = b.resourceOffset / kMVKSparseBufferBlockSize;
				if (startTile >= layout.totalTiles) { continue; }
				uint64_t maxRemBytes = (layout.totalTiles - startTile) * kMVKSparseBufferBlockSize;
				uint64_t clampedSize = std::min<uint64_t>(b.size, maxRemBytes);
				uint64_t numTiles = mvkCeilingDivide(clampedSize, kMVKSparseBufferBlockSize);
				numTiles = std::min<uint64_t>(numTiles, layout.totalTiles - startTile);

				id<MTLHeap> heap = b.mvkMem ? b.mvkMem->getMTLHeap() : nil;
				if (b.mvkMem && !heap) { continue; }

				uint64_t done = 0;
				while (done < numTiles) {
					uint64_t curTile = startTile + done;
					uint32_t level = 0;
					uint32_t slice = 0;
					MTLRegion region = MTLRegionMake3D(0, 0, 0, 1, 1, 1);
					uint32_t run = 1;

					if (curTile < layout.totalNonTailTiles && layout.nonTailTilesPerSlice > 0) {
						slice = (uint32_t)(curTile / layout.nonTailTilesPerSlice);
						uint32_t rem = (uint32_t)(curTile % layout.nonTailTilesPerSlice);
						bool foundMip = false;
						for (uint32_t mip = 0; mip < layout.mips.size(); ++mip) {
							const auto& ml = layout.mips[mip];
							uint32_t mipTiles = ml.tilesX * ml.tilesY * ml.tilesZ;
							if (rem >= ml.sliceTileOffset && rem < ml.sliceTileOffset + mipTiles) {
								uint32_t local = rem - ml.sliceTileOffset;
								uint32_t tx = local % ml.tilesX;
								uint32_t ty = (local / ml.tilesX) % ml.tilesY;
								uint32_t tz = local / (ml.tilesX * ml.tilesY);
								run = (uint32_t)std::min<uint64_t>(numTiles - done, (uint64_t)(ml.tilesX - tx));
								level = mip;
								region = MTLRegionMake3D(tx, ty, tz, run, 1, 1);
								foundMip = true;
								break;
							}
						}
						if (!foundMip) { break; }
					} else if (layout.hasMipTail && layout.tailTilesPerSlice > 0) {
						uint64_t tailRel = curTile - layout.totalNonTailTiles;
						slice = (uint32_t)(tailRel / layout.tailTilesPerSlice);
						uint32_t tailTile = (uint32_t)(tailRel % layout.tailTilesPerSlice);
						run = (uint32_t)std::min<uint64_t>(numTiles - done, (uint64_t)(layout.tailTilesPerSlice - tailTile));
						level = layout.firstMipInTail;
						region = MTLRegionMake3D(tailTile, 0, 0, run, 1, 1);
					} else {
						break;
					}

					MTL4UpdateSparseTextureMappingOperation op = {
						heap ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
						region,
						level,
						slice,
						heap ? (NSUInteger)(b.memoryOffset / kMVKSparseBufferBlockSize + done) : 0
					};
					texBatch.push(heap, op);
					if (ib.mvkImg->isSparseAliased()) {
						const uint32_t mipTilesX = (curTile < layout.totalNonTailTiles && level < layout.mips.size())
							? layout.mips[level].tilesX
							: layout.tailTilesPerSlice;
						const uint32_t mipTilesY = (curTile < layout.totalNonTailTiles && level < layout.mips.size())
							? layout.mips[level].tilesY
							: 1u;
						_device->updateSparseImageBlockAliasMappings(
							ib.mvkImg, level, slice,
							(uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
							(uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth,
							mipTilesX, mipTilesY, b.mvkMem,
							b.memoryOffset + done * kMVKSparseBufferBlockSize);
					}
					done += run;
				}
			}
		}

		// 6. Image sparse residency region binds.
		for (auto& ib : _imageBinds) {
			if (!ib.mvkImg) { continue; }
			id<MTLTexture> mtlTex = ib.mvkImg->getMTLTexture(0);
			const MVKSparseTextureLayout& layout = ib.mvkImg->getSparseLayout(0);
			if (!mtlTex || layout.granularity.width == 0) { continue; }
			const bool is3D = (ib.mvkImg->getMTLTextureType() == MTLTextureType3D);

			MVKSparseTextureBatch texBatch{q4, mtlTex, allowBatch};
			for (auto& b : ib.binds) {
				if (b.extent.width == 0 || b.extent.height == 0 || b.extent.depth == 0) { continue; }
				uint32_t mip = b.subresource.mipLevel;
				uint32_t slice = is3D ? 0 : b.subresource.arrayLayer;
				if (mip >= ib.mvkImg->getMipLevelCount() || slice >= ib.mvkImg->getLayerCount()) { continue; }

				uint32_t tx = (uint32_t)b.offset.x / layout.granularity.width;
				uint32_t ty = (uint32_t)b.offset.y / layout.granularity.height;
				uint32_t tz = (uint32_t)b.offset.z / layout.granularity.depth;
				uint32_t tw = std::max(1u, mvkCeilingDivide(b.extent.width, layout.granularity.width));
				uint32_t th = std::max(1u, mvkCeilingDivide(b.extent.height, layout.granularity.height));
				uint32_t td = std::max(1u, mvkCeilingDivide(b.extent.depth, layout.granularity.depth));
				MTLRegion region = MTLRegionMake3D(tx, ty, tz, tw, th, td);

				id<MTLHeap> heap = b.mvkMem ? b.mvkMem->getMTLHeap() : nil;
				if (b.mvkMem && !heap) { continue; }
				MTL4UpdateSparseTextureMappingOperation op = {
					heap ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
					region,
					mip,
					slice,
					heap ? (NSUInteger)(b.memoryOffset / kMVKSparseBufferBlockSize) : 0
				};
				texBatch.push(heap, op);
				if (ib.mvkImg->isSparseAliased()) {
					const uint32_t mipTilesX = (mip < layout.mips.size()) ? layout.mips[mip].tilesX : (tx + tw);
					const uint32_t mipTilesY = (mip < layout.mips.size()) ? layout.mips[mip].tilesY : (ty + th);
					_device->updateSparseImageBlockAliasMappings(ib.mvkImg,
																 mip, slice, tx, ty, tz, tw, th, td,
																 mipTilesX, mipTilesY, b.mvkMem, b.memoryOffset);
				}
			}
		}

		const bool timelineBlocked = hasPendingTimelineWait || anyPreCBTimelineWait;
		const bool preAllocPostCB = !reloadImages.empty() && (timelineBlocked || _queue->getPendingSparseTimelineWaitCount() > 0);
		// Pre-allocate postCB before committing _cmdBuffer4 in step 7 ONLY when waitHostSafe is false,
		// so OOM never runs failAndFinish() while _cmdBuffer4 is still in-flight on q4. Otherwise wait
		// for q4Seq to retire on host before allocating postCB so flushResidencySet() skips pre-alloc stalls.
		id<MTLCommandBuffer> postCB = nil;
		if (preAllocPostCB) {
			postCB = _queue->getMTLCommandBuffer(kMVKCommandUseQueueSubmit);
			if (!postCB) {
				return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
												 "vkQueueBindSparse(): Failed to allocate Metal post-reload command buffer."));
			}
		}

		// 7. Required MTL4CommandQueue stage barrier after UAT PTE updates before downstream access/signals.
		if (needsRSBarrier) {
			[_cmdBuffer4 beginCommandBufferWithAllocator: _cmdAllocator4];
			id<MTL4ComputeCommandEncoder> enc4 = [_cmdBuffer4 computeCommandEncoder];
			if (!enc4) {
				[_cmdBuffer4 endCommandBuffer];
				// postCB was acquired with attachDefaultErrorHandler=true, so it already holds
				// beginAsyncCompletion() and a queue retain; commit it so its completed handler balances both.
				if (postCB) { [postCB commit]; postCB = nil; }
				return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
												 "vkQueueBindSparse(): Failed to create MTL4 compute encoder for resource-state barrier."));
			}
			[enc4 barrierAfterQueueStages: MTLStageResourceState
							 beforeStages: MTLStageAll
						visibilityOptions: MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
			[enc4 barrierAfterStages: MTLStageResourceState
				   beforeQueueStages: MTLStageAll
				   visibilityOptions: MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
			[enc4 endEncoding];
			[_cmdBuffer4 endCommandBuffer];
			MTL4CommitOptions* commitOpts = [MTL4CommitOptions new];
			if (commitOpts) {
				MVKDevice* mvkDev = _device;
				auto liveDev = mvkDev->getLiveDeviceToken();
				std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder> gpuRecorder = mvkDev->getGPUIntervalRecorder();
				MVKQueue* queue = _queue;
				const uint32_t qfIdx = queue ? queue->getQueueFamilyIndex() : 0u;
				const uint32_t qIdx = queue ? queue->getIndex() : 0u;
				if (queue) { queue->retain(); }
				mvkDev->beginAsyncCompletion();
				[commitOpts addFeedbackHandler: ^(id<MTL4CommitFeedback> feedback) {
					if (gpuRecorder && feedback) {
						if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
							const double gpuStart = feedback.GPUStartTime;
							const double gpuEnd = feedback.GPUEndTime;
							if (std::isfinite(gpuStart) && std::isfinite(gpuEnd) &&
								gpuStart > 0.0 && gpuEnd > gpuStart && gpuEnd < 1.8e10) {
								const uint64_t startNs = (uint64_t)(gpuStart * 1e9);
								const uint64_t endNs = (uint64_t)(gpuEnd * 1e9);
								if (startNs > 0u && endNs > startNs) {
									gpuRecorder->record(qfIdx, qIdx, startNs, endNs);
								}
							}
						}
					}
					if (feedback && feedback.error && queue) {
						if (liveDev && liveDev->load(std::memory_order_acquire)) {
							queue->handleMTL4CommitError(feedback);
						}
					}
					if (queue) { queue->release(); }
					mvkDev->endAsyncCompletion();
				}];
				[q4 commit: &_cmdBuffer4 count: 1 options: commitOpts];
				[commitOpts release];
			} else {
				[q4 commit: &_cmdBuffer4 count: 1];
			}
			_device->noteSparseResourceStateUpdated();
		}

		// 8. Reload any opaque-sparse images on postCB if needed, then signal semaphores + device sync event + VkFence.
		auto extractAsyncReleaseSems = [&](MVKSmallVector<MVKSemaphore*, 4>& outSems) {
			if (!_asyncExecHeldUnreadySignals) { return; }
			_asyncExecHeldUnreadySignals = false;
			outSems.reserve(_signalSemaphores.size());
			for (auto& ss : _signalSemaphores) {
				if (ss.isBinarySemaphore()) {
					MVKSemaphore* sem = ss.getSemaphore();
					sem->retain();
					outSems.push_back(sem);
				}
			}
		};
		VkResult rslt = getConfigurationResult();
		if (!reloadImages.empty()) {
			uint64_t q4Seq = 0;
			bool waitHostSafe = false;
			{
				std::lock_guard<std::mutex> seqLock(_queue->getSparseSeqCommitLock());
				q4Seq = _queue->allocateSparseSyncSeq();
				waitHostSafe = !timelineBlocked && (_queue->getPendingSparseTimelineWaitCount() == 0);
				[q4 signalEvent: syncEvent value: q4Seq];
			}
			if (waitHostSafe) {
				if (!_device->waitForQueueSparseSeqOnHost(_queue, q4Seq) && rslt == VK_SUCCESS) {
					rslt = _device->getConfigurationResult();
				}
			}
			if (!postCB) {
				postCB = _queue->getMTLCommandBuffer(kMVKCommandUseQueueSubmit);
				if (!postCB) {
					return failAndFinish(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
													 "vkQueueBindSparse(): Failed to allocate Metal post-reload command buffer."));
				}
			}
			[postCB encodeWaitForEvent: syncEvent value: q4Seq];
			for (MVKImage* img : reloadImages) { img->encodeOpaqueSparseReload(postCB); }
			for (auto& ss : _signalSemaphores) { ss.encodeSignal(postCB); }
			uint64_t doneSeq = 0;
			MVKSmallVector<MVKSemaphore*, 4> asyncReleaseSems;
			{
				std::lock_guard<std::mutex> seqLock(_queue->getSparseSeqCommitLock());
				const bool effTimelineBlocked = timelineBlocked || (_queue->getPendingSparseTimelineWaitCount() > 0);
				if (effTimelineBlocked && !_timelineHeldUnreadySignals) {
					for (const auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
					_timelineHeldUnreadySignals = true;
				}
				extractAsyncReleaseSems(asyncReleaseSems);
				doneSeq = _queue->allocateSparseSyncSeq();
				_doneSeq = doneSeq;
				_timelineBlocked = effTimelineBlocked;
				_registeredAsyncFinish = true;
				_queue->incrementInFlightSparseSubmissions();
				if (effTimelineBlocked) {
					_queue->incrementPendingSparseTimelineWaits();
					_queue->recordTimelineWaitSparseSeq(doneSeq);
				} else {
					_queue->publishNonTimelineBlockedSparseSeq(doneSeq);
				}
				_device->markHasSparseBind();
				_queue->publishPendingSparseSeq(doneSeq);
				std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder> postGpuRecorder = _device->getGPUIntervalRecorder();
				const uint32_t postQfIdx = _queue ? _queue->getQueueFamilyIndex() : 0u;
				const uint32_t postQIdx = _queue ? _queue->getIndex() : 0u;
				auto postTLCounter = effTimelineBlocked ? _queue->getPendingTimelineWaitCounter() : nullptr;
				if (postTLCounter) {
					postTLCounter->fetch_add(1, std::memory_order_acq_rel);
				}
				if (postTLCounter || postGpuRecorder) {
					[postCB addCompletedHandler: ^(id<MTLCommandBuffer> completedCB) {
						mvkRecordMTLCommandBufferGPUInterval(postGpuRecorder, postQfIdx, postQIdx, completedCB);
						if (postTLCounter) {
							postTLCounter->fetch_sub(1, std::memory_order_acq_rel);
						}
					}];
				}
				MVKDevice* mvkDev = _device;
				MVKQueue* queue = _queue;
				mvkDev->beginAsyncCompletion();
				[syncEvent notifyListener: sparseListener
								  atValue: doneSeq
									block: ^(id<MTLSharedEvent>, uint64_t) {
					this->finish();
					mvkDev->endAsyncCompletion();
				}];
				[postCB encodeSignalEvent: syncEvent value: doneSeq];
				queue->commitMTL3CommandBuffer(postCB, effTimelineBlocked);
			}
			for (MVKSemaphore* sem : asyncReleaseSems) {
				sem->releaseUnreadySignal();
				sem->release();
			}
			return rslt;
		}

		for (auto& ss : _signalSemaphores) { ss.encodeMTL4Signal(q4); }

		uint64_t doneSeq = 0;
		MVKSmallVector<MVKSemaphore*, 4> asyncReleaseSems;
		{
			std::lock_guard<std::mutex> seqLock(_queue->getSparseSeqCommitLock());
			const bool effTimelineBlocked = timelineBlocked || (_queue->getPendingSparseTimelineWaitCount() > 0);
			if (effTimelineBlocked && !_timelineHeldUnreadySignals) {
				for (const auto& ss : _signalSemaphores) { ss.retainUnreadyBinarySignal(); }
				_timelineHeldUnreadySignals = true;
			}
			extractAsyncReleaseSems(asyncReleaseSems);
			doneSeq = _queue->allocateSparseSyncSeq();
			_doneSeq = doneSeq;
			_timelineBlocked = effTimelineBlocked;
			_registeredAsyncFinish = true;
			_queue->incrementInFlightSparseSubmissions();
			if (effTimelineBlocked) {
				_queue->incrementPendingSparseTimelineWaits();
				_queue->recordTimelineWaitSparseSeq(doneSeq);
			} else {
				_queue->publishNonTimelineBlockedSparseSeq(doneSeq);
			}
			_device->markHasSparseBind();
			_queue->publishPendingSparseSeq(doneSeq);
			MVKDevice* mvkDev = _device;
			mvkDev->beginAsyncCompletion();
			[syncEvent notifyListener: sparseListener
							  atValue: doneSeq
								block: ^(id<MTLSharedEvent>, uint64_t) {
				this->finish();
				mvkDev->endAsyncCompletion();
			}];
			[q4 signalEvent: syncEvent value: doneSeq];
		}
		for (MVKSemaphore* sem : asyncReleaseSems) {
			sem->releaseUnreadySignal();
			sem->release();
		}
		return rslt;
	}
#endif
	finish();
	return VK_ERROR_FEATURE_NOT_PRESENT;
}

void MVKQueueBindSparseSubmission::finish() {
	MVKSmallVector<MVKSemaphoreSubmitInfo> localSignals = std::move(_signalSemaphores);
	bool relTL = _timelineHeldUnreadySignals;
	_timelineHeldUnreadySignals = false;
	bool relAsync = _asyncExecHeldUnreadySignals;
	_asyncExecHeldUnreadySignals = false;
	MVKFence* f = _fence;
	_fence = nullptr;
	MVKQueue* q = _queue;
	q->retain();
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	uint64_t doneSeq = _doneSeq;
	bool tlBlocked = _timelineBlocked;
	bool regAsync = _registeredAsyncFinish;
	auto liveDev = _device ? _device->getLiveDeviceToken() : nullptr;
#endif
	this->destroy();

	for (auto& ss : localSignals) { ss.encodeSignal(nil); }
	if (relTL) {
		for (const auto& ss : localSignals) { ss.releaseUnreadyBinarySignal(); }
	}
	if (relAsync) {
		for (const auto& ss : localSignals) { ss.releaseUnreadyBinarySignal(); }
	}
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (tlBlocked) { q->decrementPendingSparseTimelineWaits(); }
	if (doneSeq > 0) { q->notifySparseSeqFinished(doneSeq); }
#endif
	if (f) {
		f->signal();
		f->release();
	}
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (regAsync) { q->decrementInFlightSparseSubmissions(); }
	if (MVKDevice* dev = liveDev ? liveDev->load(std::memory_order_acquire) : nullptr) {
		if (doneSeq > 0 || regAsync) { dev->notifySparseFinishWaiters(); }
	}
#endif
	q->release();
}


#pragma mark -
#pragma mark MVKQueuePresentSurfaceSubmission

// If the semaphores are encodable, wait on them by encoding them on the MTLCommandBuffer before presenting.
// If the semaphores are not encodable, wait on them inline after presenting.
// The semaphores know what to do.
VkResult MVKQueuePresentSurfaceSubmission::execute() {
	const bool hasUnreadyWait = hasAnyUnsatisfiedWait();
	std::shared_ptr<std::atomic<uint64_t>> tlWaitCounter = nullptr;
	if (hasUnreadyWait && _queue) {
		tlWaitCounter = _queue->getPendingTimelineWaitCounter();
		if (tlWaitCounter) {
			tlWaitCounter->fetch_add(1, std::memory_order_acq_rel);
		}
	}

	// MTLCommandBuffer retain references to avoid rare case where objects are destroyed too early.
	// Although testing could not determine which objects were being lost, queue present MTLCommandBuffers
	// are used only once per frame, and retain so few objects, that blanket retention is still performant.
	id<MTLCommandBuffer> mtlCmdBuff = _queue->getMTLCommandBuffer(kMVKCommandUseQueuePresent, true);
	if (mtlCmdBuff && _queue) {
		_queue->encodePendingMetalFXPostEventWait(mtlCmdBuff);
	}

	for (auto& ws : _waitSemaphores) {
		ws.encodeWait(mtlCmdBuff);	// Encoded semaphore waits
		ws.encodeWait(nil);			// Inline semaphore waits
	}

	// Wait time from an async vkQueuePresentKHR() call to starting presentation of the swapchains
	addPerformanceInterval(getPerformanceStats().queue.waitPresentSwapchains, _creationTime);

	for (int i = 0; i < _presentInfo.size(); i++ ) {
		setConfigurationResult(_presentInfo[i].presentableImage->presentCAMetalDrawable(mtlCmdBuff, _presentInfo[i]));
	}

	if (_queue->_queueFamily->getIndex() == getMVKConfig().defaultGPUCaptureScopeQueueFamilyIndex &&
		_queue->_index == getMVKConfig().defaultGPUCaptureScopeQueueIndex) {
		getDevice()->stopAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND);
		getDevice()->startAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND, _queue->getMTLCommandQueue());
	}

	if ( !mtlCmdBuff ) { setConfigurationResult(VK_ERROR_OUT_OF_POOL_MEMORY); }	// Check after images may set error.

	// Add completion callback to the MTLCommandBuffer to call finish(), 
	// or if the MTLCommandBuffer could not be created, call finish() directly.
	// Retrieve the result first, because finish() will destroy this instance.
	VkResult rslt = getConfigurationResult();
	if (mtlCmdBuff) {
		const bool subTimelineBlocked = hasUnreadyWait || (_queue && _queue->hasPendingTimelineWait());
		MVKSmallVector<MVKSemaphore*, 4> asyncReleaseSems;
		if (!subTimelineBlocked) {
			for (auto& p : _presentInfo) {
				if (p.unreadySignalSemaphore) {
					asyncReleaseSems.push_back(p.unreadySignalSemaphore);
					p.unreadySignalSemaphore = nullptr;
				}
			}
		}
		MVKDevice* mvkDev = _device;
		std::shared_ptr<MVKDevice::MVKGPUIntervalRecorder> gpuRecorder = mvkDev->getGPUIntervalRecorder();
		const uint32_t qfIdx = _queue ? _queue->getQueueFamilyIndex() : 0u;
		const uint32_t qIdx = _queue ? _queue->getIndex() : 0u;
		mvkDev->beginAsyncCompletion();
		[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
			mvkRecordMTLCommandBufferGPUInterval(gpuRecorder, qfIdx, qIdx, mtlCB);
			if (tlWaitCounter) { tlWaitCounter->fetch_sub(1, std::memory_order_acq_rel); }
			this->finish();
			mvkDev->endAsyncCompletion();
		}];
		_queue->commitMTL3CommandBuffer(mtlCmdBuff, hasUnreadyWait);
		for (MVKSemaphore* sem : asyncReleaseSems) {
			sem->releaseUnreadySignal();
			sem->release();
		}
	} else {
		if (tlWaitCounter) { tlWaitCounter->fetch_sub(1, std::memory_order_acq_rel); }
		finish();
	}
	return rslt;
}

MVKQueuePresentSurfaceSubmission::~MVKQueuePresentSurfaceSubmission() {
	for (auto& p : _presentInfo) {
		if (p.unreadySignalSemaphore) {
			p.unreadySignalSemaphore->releaseUnreadySignal();
			p.unreadySignalSemaphore->release();
			p.unreadySignalSemaphore = nullptr;
		}
		if (p.fence) {
			p.fence->release();
			p.fence = nullptr;
		}
		if (p.presentableImage) {
			p.presentableImage->release();
			p.presentableImage = nullptr;
		}
	}
}

void MVKQueuePresentSurfaceSubmission::finish() {

	// Let Xcode know the current frame is done, then start a new frame,
	// and if auto GPU capture is active, and it's time to stop it, do so.
	auto cs = _queue->_submissionCaptureScope;
	cs->endScope();
	cs->beginScope();
	if (_queue->_queueFamily->getIndex() == getMVKConfig().defaultGPUCaptureScopeQueueFamilyIndex &&
		_queue->_index == getMVKConfig().defaultGPUCaptureScopeQueueIndex) {
		getDevice()->stopAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_FRAME);
	}

	this->destroy();
}

MVKQueuePresentSurfaceSubmission::MVKQueuePresentSurfaceSubmission(MVKQueue* queue,
																   const VkPresentInfoKHR* pPresentInfo)
	: MVKQueueSubmission(queue, pPresentInfo->waitSemaphoreCount, pPresentInfo->pWaitSemaphores, nullptr) {

	const VkPresentTimesInfoGOOGLE* pPresentTimesInfo = nullptr;
	const VkSwapchainPresentFenceInfoKHR* pPresentFenceInfo = nullptr;
	const VkSwapchainPresentModeInfoKHR* pPresentModeInfo = nullptr;
	const VkPresentRegionsKHR* pPresentRegions = nullptr;
	const VkPresentIdKHR* pPresentId = nullptr;
	const VkPresentId2KHR* pPresentId2 = nullptr;
	for (auto* next = (const VkBaseInStructure*)pPresentInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR:
				pPresentRegions = (const VkPresentRegionsKHR*) next;
				break;
			case VK_STRUCTURE_TYPE_PRESENT_ID_KHR:
				pPresentId = (const VkPresentIdKHR*) next;
				break;
			case VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR:
				pPresentId2 = (const VkPresentId2KHR*) next;
				break;
			case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR:
				pPresentFenceInfo = (const VkSwapchainPresentFenceInfoKHR*) next;
				break;
			case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR:
				pPresentModeInfo = (const VkSwapchainPresentModeInfoKHR*) next;
				break;
			case VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE:
				pPresentTimesInfo = (const VkPresentTimesInfoGOOGLE*) next;
				break;
			default:
				break;
		}
	}

	// Populate the array of swapchain images, testing each one for status
	uint32_t scCnt = pPresentInfo->swapchainCount;
	const VkPresentTimeGOOGLE* pPresentTimes = nullptr;
	if (pPresentTimesInfo) {
		pPresentTimes = pPresentTimesInfo->pTimes;
		MVKAssert(pPresentTimesInfo->swapchainCount == scCnt, "VkPresentTimesInfoGOOGLE swapchainCount must match VkPresentInfo swapchainCount.");
	}
	const VkPresentModeKHR* pPresentModes = nullptr;
	if (pPresentModeInfo) {
		pPresentModes = pPresentModeInfo->pPresentModes;
		MVKAssert(pPresentModeInfo->swapchainCount == scCnt, "VkSwapchainPresentModeInfoKHR swapchainCount must match VkPresentInfo swapchainCount.");
	}
	const VkFence* pFences = nullptr;
	if (pPresentFenceInfo) {
		pFences = pPresentFenceInfo->pFences;
		MVKAssert(pPresentFenceInfo->swapchainCount == scCnt, "VkSwapchainPresentFenceInfoKHR swapchainCount must match VkPresentInfo swapchainCount.");
	}
	const VkPresentRegionKHR* pRegions = nullptr;
	if (pPresentRegions) {
		pRegions = pPresentRegions->pRegions;
	}
	const uint64_t* pPresentIds = nullptr;
	if (pPresentId2) {
		pPresentIds = pPresentId2->pPresentIds;
	} else if (pPresentId) {
		pPresentIds = pPresentId->pPresentIds;
	}

	static const bool obsArmed = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return s && s[0] != '\0';
	}();
	uint64_t callingTid = 0;
	if (obsArmed) { pthread_threadid_np(nullptr, &callingTid); }

	VkResult* pSCRslts = pPresentInfo->pResults;
	_presentInfo.reserve(scCnt);
	for (uint32_t scIdx = 0; scIdx < scCnt; scIdx++) {
		MVKSwapchain* mvkSC = (MVKSwapchain*)pPresentInfo->pSwapchains[scIdx];
		MVKImagePresentInfo presentInfo = {};	// Start with everything zeroed
		presentInfo.queue = _queue;
		presentInfo.presentableImage = mvkSC->getPresentableImage(pPresentInfo->pImageIndices[scIdx]);
		if (presentInfo.presentableImage) { presentInfo.presentableImage->retain(); }
		presentInfo.presentMode = pPresentModes ? pPresentModes[scIdx] : VK_PRESENT_MODE_MAX_ENUM_KHR;
		presentInfo.fence = pFences ? (MVKFence*)pFences[scIdx] : nullptr;
		if (presentInfo.fence) { presentInfo.fence->retain(); }
		presentInfo.callingThreadID = callingTid;
		presentInfo.presentId = pPresentIds ? pPresentIds[scIdx] : 0;
		if (pPresentTimes) {
			presentInfo.presentIDGoogle = pPresentTimes[scIdx].presentID;
			presentInfo.desiredPresentTime = pPresentTimes[scIdx].desiredPresentTime;
		}
		mvkSC->setLayerNeedsDisplay(pRegions ? &pRegions[scIdx] : nullptr);
		_presentInfo.push_back(presentInfo);
		VkResult scRslt = mvkSC->getSurfaceStatus();
		if (pSCRslts) { pSCRslts[scIdx] = scRslt; }
		setConfigurationResult(scRslt);
	}
}

