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

MVKQueueFamily::MVKQueueFamily(MVKPhysicalDevice* physicalDevice, uint32_t queueFamilyIndex, const VkQueueFamilyProperties* pProperties) {
	_physicalDevice = physicalDevice;
	_queueFamilyIndex = queueFamilyIndex;
	_properties = *pProperties;
	_mtlQueues.assign(_properties.queueCount, nil);
}

MVKQueueFamily::~MVKQueueFamily() {
	mvkReleaseContainerContents(_mtlQueues);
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

VkResult MVKQueue::waitIdle(MVKCommandUse cmdUse) {
	if (_execQueue) {
		std::unique_lock lock(_execQueueMutex);
		while (_execQueueJobCount)
			_execQueueConditionVariable.wait(lock);
	}
	@autoreleasepool {
		auto* mtlCmdBuff = getMTLCommandBuffer(cmdUse);
		[mtlCmdBuff commit];
		[mtlCmdBuff waitUntilCompleted];
	}
	return _device->getConfigurationResult();
}

id<MTLCommandBuffer> MVKQueue::getMTLCommandBuffer(MVKCommandUse cmdUse, bool retainRefs) {
	id<MTLCommandBuffer> mtlCmdBuff = nil;
	uint64_t startTime = getPerformanceTimestamp();

	MTLCommandBufferDescriptor* mtlCmdBuffDesc = [MTLCommandBufferDescriptor new];	// temp retain
	mtlCmdBuffDesc.retainedReferences = retainRefs;
	if (getMVKConfig().debugMode) {
		mtlCmdBuffDesc.errorOptions |= MTLCommandBufferErrorOptionEncoderExecutionStatus;
	}
	mtlCmdBuff = [_mtlQueue commandBufferWithDescriptor: mtlCmdBuffDesc];
	[mtlCmdBuffDesc release];														// temp release

	addPerformanceInterval(getPerformanceStats().queue.retrieveMTLCommandBuffer, startTime);
	NSString* mtlCmdBuffLabel = getMTLCommandBufferLabel(cmdUse);
	setMetalObjectLabel(mtlCmdBuff, mtlCmdBuffLabel);
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) { handleMTLCommandBufferError(mtlCB); }];

	if ( !mtlCmdBuff ) { reportError(VK_ERROR_OUT_OF_POOL_MEMORY, "%s could not be acquired.", mtlCmdBuffLabel.UTF8String); }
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

#pragma mark Construction

MVKQueue::MVKQueue(MVKDevice* device, MVKQueueFamily* queueFamily, uint32_t index, float priority, VkQueueGlobalPriority globalPriority) : MVKDeviceTrackingMixin(device) {
	_queueFamily = queueFamily;
	_index = index;
	_priority = priority;
	_globalPriority = globalPriority;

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
	}
}

// Retrieves and initializes the Metal command queue and Xcode GPU capture scopes
void MVKQueue::initMTLCommandQueue() {
	_mtlQueue = _queueFamily->getMTLCommandQueue(_index);	// not retained (cached in queue family)
	_device->addResidencySet(_mtlQueue);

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
	_device->removeResidencySet(_mtlQueue);

	[_mtlCmdBuffLabelBeginCommandBuffer release];
	[_mtlCmdBuffLabelQueueSubmit release];
	[_mtlCmdBuffLabelQueuePresent release];
	[_mtlCmdBuffLabelDeviceWaitIdle release];
	[_mtlCmdBuffLabelQueueWaitIdle release];
	[_mtlCmdBuffLabelAcquireNextImage release];
	[_mtlCmdBuffLabelInvalidateMappedMemoryRanges release];
}

id<MTLFence> MVKQueue::getFence(MVKBarrierStage stage, int index) {
	if (false) {
		return nil;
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

// Destroys the execution dispatch queue.
void MVKQueue::destroyExecQueue() {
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

	// If using encoded semaphore waiting, do so now.
	for (auto& ws : _waitSemaphores) { ws.encodeWait(getActiveMTLCommandBuffer()); }

	// Wait time from an async vkQueueSubmit() call to starting submit and encoding of the command buffers
	addPerformanceInterval(_queue->getPerformanceStats().queue.waitSubmitCommandBuffers, _creationTime);

	// Submit each command buffer.
	submitCommandBuffers();

	// If using encoded semaphore signaling, do so now.
	for (auto& ss : _signalSemaphores) { ss.encodeSignal(getActiveMTLCommandBuffer()); }

	// Commit the last MTLCommandBuffer.
	// Nothing after this because callback might destroy this instance before this function ends.
	return commitActiveMTLCommandBuffer(true);
}

// Returns the active MTLCommandBuffer, lazily retrieving it from the queue if needed.
id<MTLCommandBuffer> MVKQueueCommandBufferSubmission::getActiveMTLCommandBuffer() {
	if ( !_activeMTLCommandBuffer ) {
		bool needsRetain = false;
		if (!_device->hasResidencySet() && (getEnabledDescriptorIndexingFeatures().descriptorBindingPartiallyBound || getMVKConfig().liveCheckAllResources)) {
			// Partially bound descriptors will get bound by us even if they're not used at runtime by the shader.
			// The application is free to destroy them even if they're not used at runtime even if we bound them.
			// Metal will be very unhappy if we destroy something we bound, even if it isn't used at runtime.
			needsRetain = true;
		}
		setActiveMTLCommandBuffer(_queue->getMTLCommandBuffer(_commandUse, needsRetain));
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

void MVKQueueCommandBufferSubmission::setActiveMTLCommandBuffer(id<MTLCommandBuffer> mtlCmdBuff, bool isPrefilled) {
	bool handoff = !false;

	// Case B: a prefilled CB arrives first in this submission (`_activeMTLCommandBuffer == nil`),
	// while persistent live slots (1..63) or a pending MetalFX post-encode MTLEvent remain outstanding
	// on this queue from an earlier submission. Materialize a live handoff CB before enqueuing the prefilled CB.
	const bool needFenceHandoff = getDevice()->barriersUseFences() && _encodingContext.fenceSlots.hasAnyLiveSlot();
	const bool needMetalFXHandoff = (_queue && false);
	if (isPrefilled && !_activeMTLCommandBuffer && handoff && (needFenceHandoff || needMetalFXHandoff)) {
		getActiveMTLCommandBuffer();
	}

	if (_activeMTLCommandBuffer) {
		// Case A / Case C: commit the preceding CB before replacing `_activeMTLCommandBuffer`.
		// Only sync to canonical slot 0 if a live CB precedes a prefilled CB and wasn't already prefilled.
		if (isPrefilled && !_activeCBIsPrefilled && handoff && getDevice()->barriersUseFences()) {
			_encodingContext.syncFences(getDevice(), _activeMTLCommandBuffer);
			_encodingContext.resetPrefillCanonical();
		}
		commitActiveMTLCommandBuffer(false);
		if (isPrefilled && handoff && _queue && false) {
			getActiveMTLCommandBuffer();		// creates live handoff CB + emits encodePendingMetalFXPostEventWait
			commitActiveMTLCommandBuffer(false);
		}
	}

	if (isPrefilled && handoff) {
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
		for (auto& ws : _waitSemaphores) { ws.encodeWait(nil); }
		_emulatedWaitDone = true;
	}

	// The visibility result buffer will be returned to its pool when the active MTLCommandBuffer
	// finishes executing, and therefore cannot be used beyond the active MTLCommandBuffer.
	// By now, it's been submitted to the MTLCommandBuffer, so remove it from the encoding context,
	// to ensure a fresh one will be used by commands executing on any subsequent MTLCommandBuffers.
	if (_encodingContext.visibilityResultBuffer.buffer())
		_device->returnVisibilityBuffer(std::move(_encodingContext.visibilityResultBuffer));

	// If this is the last command buffer in the submission, we're losing the context and need synchronize
	// current barrier fences to the ones at index 0, which will be what the next submision starts with.
	if (isUsingMetalArgumentBuffers() && signalCompletion) {
		_encodingContext.syncFences(getDevice(), _activeMTLCommandBuffer);
	}

	// If we need to signal completion, use getActiveMTLCommandBuffer() to ensure at least
	// one MTLCommandBuffer is used, otherwise if this instance has no content, it will not
	// finish(), signal the fence and semaphores, and be destroyed.
	// Use temp var for MTLCommandBuffer commit and release because completion callback
	// may destroy this instance before this function ends.
	id<MTLCommandBuffer> mtlCmdBuff = signalCompletion ? getActiveMTLCommandBuffer() : _activeMTLCommandBuffer;
	_activeMTLCommandBuffer = nil;

	uint64_t startTime = getPerformanceTimestamp();
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) {
		addPerformanceInterval(getPerformanceStats().queue.mtlCommandBufferExecution, startTime);
		if (signalCompletion) { this->finish(); }	// Must be the last thing the completetion callback does.
	}];

	// Retrieve the result before committing MTLCommandBuffer, because finish() will destroy this instance.
	VkResult rslt = mtlCmdBuff ? getConfigurationResult() : VK_ERROR_OUT_OF_POOL_MEMORY;
	[mtlCmdBuff commit];
	[mtlCmdBuff release];		// retained

	// If we need to signal completion, but an error occurred and the MTLCommandBuffer
	// was not created, call the finish() function directly.
	if (signalCompletion && !mtlCmdBuff) { finish(); }

	return rslt;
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

    // pSubmit can be null if just tracking the fence alone
    if (pSubmit) {
		uint32_t ssCnt = pSubmit->signalSemaphoreCount;
		_signalSemaphores.reserve(ssCnt);
		for (uint32_t i = 0; i < ssCnt; i++) {
			_signalSemaphores.emplace_back(pSubmit->pSignalSemaphores[i], 0);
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
            uint32_t wsvCnt = pTimelineSubmit->waitSemaphoreValueCount;
            for (uint32_t i = 0; i < wsvCnt; i++) {
                _waitSemaphores[i].value = pTimelineSubmit->pWaitSemaphoreValues[i];
            }

			uint32_t ssvCnt = pTimelineSubmit->signalSemaphoreValueCount;
			for (uint32_t i = 0; i < ssvCnt; i++) {
				_signalSemaphores[i].value = pTimelineSubmit->pSignalSemaphoreValues[i];
			}
        }
    }
}

void MVKQueueCommandBufferSubmission::armRetainTicket() {
	if (_retainTicket == 0 && _queue && _device &&
		_device->hasResidencySet() && false &&
		!false) {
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
#pragma mark MVKQueuePresentSurfaceSubmission

// If the semaphores are encodable, wait on them by encoding them on the MTLCommandBuffer before presenting.
// If the semaphores are not encodable, wait on them inline after presenting.
// The semaphores know what to do.
VkResult MVKQueuePresentSurfaceSubmission::execute() {
	// MTLCommandBuffer retain references to avoid rare case where objects are destroyed too early.
	// Although testing could not determine which objects were being lost, queue present MTLCommandBuffers
	// are used only once per frame, and retain so few objects, that blanket retention is still performant.
	id<MTLCommandBuffer> mtlCmdBuff = _queue->getMTLCommandBuffer(kMVKCommandUseQueuePresent, true);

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
		[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mtlCB) { this->finish(); }];
		[mtlCmdBuff commit];
	} else {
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

