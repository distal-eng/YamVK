/*
 * MVKSwapchain.h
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
#include "MVKImage.h"
#include "MVKSmallVector.h"
#include <condition_variable>
#include <mutex>

#import <Metal/Metal.h>

class MVKWatermark;

@class CALayer;

#pragma mark -
#pragma mark Present-obs layer-tree snapshots

/** True when MVK_PRESENT_OBS_LAYERTREE=1 (read once; corruption-hunt copier discriminator). */
bool mvkPresentObsLayerTreeEnabled();

/**
 * Schedule one L-record layer-tree snapshot onto the main queue. Never blocks the
 * caller and never queues behind a wedged main thread — a pending snapshot makes new
 * requests drop (counted, reported in the next header). No-op unless
 * MVK_PRESENT_OBS_LAYERTREE=1 and obsPath is armed.
 */
void mvkPresentObsLayerTreeSnapshot(CALayer* layer, const void* sc, const char* obsPath);

/** True when MVK_PRESENT_OBS_TRANSACTIONS=1 (read once; the profiling band-storm probe). */
bool mvkPresentObsTransactionsEnabled();

/**
 * Register a layer for T-record contents-set observation (installs the setContents:
 * swizzle on first use; registers this layer and, asynchronously on main, its
 * superlayer chain). No-op unless MVK_PRESENT_OBS_TRANSACTIONS=1 and obsPath armed.
 */
void mvkPresentObsTransactionsWatch(CALayer* layer, const char* obsPath);

/** Most recent P-record serial (0 before any present). Stamped into T records. */
uint64_t mvkPresentObsCurrentSerial();


#pragma mark -
#pragma mark Vend-hold

// Vend-hold (MVK_VEND_HOLD): the render thread does not ask
// CAMetalLayer for a drawable until this image's previous present has a DISPLAYED successor
// (a later present's presented callback with a nonzero presentedTime), or a bounded timeout
// expires. profiling proved an object retain cannot keep a surface out of the pool; choosing
// when to call nextDrawable is the vend-side lever that remains.
// Declared here rather than static in the .mm because MVKImage.mm drives the vend side.

/** True when MVK_VEND_HOLD=1 (exact "1"; read once). */
bool mvkVendHoldEnabled();

/** Max wait per vend: MVK_VEND_HOLD_TIMEOUT_MS, digits-only, default 250 ms (read once). */
uint64_t mvkVendHoldTimeoutNs();

/** Gate-only: deliver confirms this many ns late, off-thread, so the wait engages. */
uint64_t mvkTestVendHoldDelayConfirmNs();

/** Gate-only: let a presented=0 callback confirm — a synthetic layer displays nothing. */
bool mvkTestVendHoldConfirmUndisplayed();


#pragma mark -
#pragma mark Present-late / readback (profiling)

// present-late design. measurements proved the rewind is the CORRECT surface at the
// CORRECT time carrying its PREVIOUS tenancy's content, and killed the whole hold family
// (retain: ignored by the pool; ask-later: delivery-proven and null). What no leg had
// measured is (a) what the surface's memory actually holds at the moment we present it, and
// (b) what happens if CoreAnimation is told about the drawable only AFTER the render
// completes — both older present paths register it at CB SCHEDULE time, ~74 ms before the
// fence. (b) answered the storm and SHIPPED as MVK_CONFIG_PRESENT_LATE; (a) was the
// instrument that killed the rival mechanism (the render HAD landed at completion) and
// stays getenv-gated and default-off as a diagnostic.
// Declared here rather than static in the .mm because MVKImage.mm drives the present side.

// Present-late shipped: profiling confirmed present timing, so the knob is MVK_CONFIG_PRESENT_LATE
// (default ON, requires MVK_CONFIG_PRESENT_STRICT) and is read as getMVKConfig().presentLate
// at its use sites, exactly like presentStrict — there is no free-function reader to declare
// here. Mechanism, measurements and cost: MVK_CONFIG_PRESENT_LATE in MVKEnvironment.h.

/** True when MVK_PRESENT_OBS_READBACK=1 (exact "1"; read once): in the completed handler,
 *  CPU-read the vend-stamp marker cells and emit an R record. Needs MVK_VEND_STAMP=1 — with
 *  no stamp written there is nothing to read and the run is VOID for R. */
bool mvkPresentObsReadbackEnabled();


#pragma mark -
#pragma mark MVKSwapchain

/** Represents a Vulkan swapchain. */
class MVKSwapchain : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SWAPCHAIN_KHR; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT; }

	/** Returns the CAMetalLayer underlying the surface used by this swapchain. */
	CAMetalLayer* getCAMetalLayer();

	/** Returns whether the surface is headless. */
	bool isHeadless();

	/** Returns the number of images in this swapchain. */
	uint32_t getImageCount() { return (uint32_t)_presentableImages.size(); }

	/** Returns the size of the images in this swapchain. */
	VkExtent2D getImageExtent() { return _imageExtent; }

	/** Returns the image at the specified index. */
	MVKPresentableSwapchainImage* getPresentableImage(uint32_t index) { return _presentableImages[index]; }

	/** Atomically retains and returns the presentable image at index, or nullptr if destroying / out of range. */
	MVKPresentableSwapchainImage* tryRetainPresentableImage(uint32_t index) MVK_EXCLUDES(_presentableImagesLock);

	/** Atomically retains the surface CAMetalLayer and snapshots live presentable image count for cold vend (returns nil if headless or destroying). */
	CAMetalLayer* tryRetainCAMetalLayerForColdVend(uint32_t& outAttemptCnt) MVK_EXCLUDES(_presentableImagesLock);

	/**
	 * Returns the array of presentable images associated with this swapchain.
	 *
	 * If pSwapchainImages is null, the value of pCount is updated with the number of
	 * presentable images associated with this swapchain.
	 *
	 * If pSwapchainImages is not null, then pCount images are copied into the array.
	 * If the number of available images is less than pCount, the value of pCount is
	 * updated to indicate the number of images actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of supported
	 * images is larger than pCount. Returns other values if an error occurs.
	 */
	VkResult getImages(uint32_t* pCount, VkImage* pSwapchainImages);

	/** Returns the index of the next acquireable image. */
	VkResult acquireNextImage(uint64_t timeout,
							  VkSemaphore semaphore,
							  VkFence fence,
							  uint32_t deviceMask,
							  uint32_t* pImageIndex);

	/** Releases swapchain images. */
	VkResult releaseImages(const VkReleaseSwapchainImagesInfoKHR* pReleaseInfo);

	/** Returns the status of the surface. Surface loss takes precedence over sub-optimal errors. */
	VkResult getSurfaceStatus();

	/** Adds HDR metadata to this swapchain. */
	void setHDRMetadataEXT(const VkHdrMetadataEXT& metadata);

	/** Returns whether colorSpace is an extended-range or HDR color space. */
	static bool isExtendedOrHDRColorSpace(VkColorSpaceKHR colorSpace);
	
	/** VK_GOOGLE_display_timing - returns the duration of the refresh cycle */
	VkResult getRefreshCycleDuration(VkRefreshCycleDurationGOOGLE *pRefreshCycleDuration);
	
	/** VK_GOOGLE_display_timing - returns past presentation times */
	VkResult getPastPresentationTiming(uint32_t *pCount, VkPastPresentationTimingGOOGLE *pPresentationTimings);

	/** Waits for the swapchain present ID to meet or exceed the provided ID. */
	VkResult waitForPresent(const VkPresentWait2InfoKHR* pWaitInfo);

	/** Marks parts of the underlying CAMetalLayer as needing update. */
	void setLayerNeedsDisplay(const VkPresentRegionKHR* pRegion);

	void destroy() override;

#pragma mark Construction
	
	MVKSwapchain(MVKDevice* device, const VkSwapchainCreateInfoKHR* pCreateInfo);

	~MVKSwapchain() override;

protected:
	friend class MVKPresentableSwapchainImage;

	void propagateDebugName() override;
	void initCAMetalLayer(const VkSwapchainCreateInfoKHR* pCreateInfo,
						  VkSwapchainPresentScalingCreateInfoKHR* pScalingInfo,
						  uint32_t imgCnt);
	void initCAMetalLayerColorSpace(CAMetalLayer* mtlLayer, CFStringRef csName, bool wantsEDR);
#if MVK_MACOS
	float getHDROpticalOutputScale() const;
	bool shouldAttachCAEDRMetadata();
#endif
	void initSurfaceImages(const VkSwapchainCreateInfoKHR* pCreateInfo, uint32_t imgCnt);
	bool getIsSurfaceLost();
	bool hasOptimalSurface();
	uint64_t getNextAcquisitionID();
    void renderWatermark(id<MTLTexture> mtlTexture, id<MTLCommandBuffer> mtlCmdBuff);
    void markFrameInterval();
	void beginPresentation(const MVKImagePresentInfo& presentInfo);
	void endPresentation(const MVKImagePresentInfo& presentInfo, uint64_t beginPresentTime, uint64_t actualPresentTime = 0);
	void notifyPresentComplete(const MVKImagePresentInfo& presentInfo);
	void forceUnpresentedImageCompletion();

	// Vend-hold, the present-side half (see the free functions above). Protected rather
	// than public: every caller outside this class is MVKPresentableSwapchainImage, which
	// is already a friend.

	/** Vend-hold: seq for the present being encoded (0 = knob off). */
	uint64_t nextVendHoldSeq() { return ++_vendHoldSeqCtr; }

	/** Presented-callback confirm: a present with this seq was DISPLAYED. Wakes waiters. */
	void confirmVendHold(uint64_t seq);

	/** Render-thread wait until a present later than seq is displayed, the timeout
	    expires, or the swapchain is dying. Returns 0 = no wait was needed,
	    1 = confirmed, 2 = timeout, 3 = dying. waitedNs receives the time spent. */
	int waitVendHold(uint64_t seq, uint64_t* waitedNs);

	/** destroy(): wake every waiter and refuse further waits. */
	void retireVendHold();

	std::mutex _vendHoldLock;			// LEAF: guards the CV only; never call out under it
	std::condition_variable _vendHoldCV;
	std::atomic<uint64_t> _vendHoldSeqCtr = 0;
	std::atomic<uint64_t> _vendHoldDisplayedSeq = 0;
	bool _vendHoldDying = false;

	MVKSurface* _surface = nullptr;
    MVKWatermark* _licenseWatermark = nullptr;
	std::mutex _presentableImagesLock;
	MVKSmallVector<MVKPresentableSwapchainImage*, kMVKMaxSwapchainImageCount> _presentableImages;
	MVKSmallVector<VkPresentModeKHR, 2> _compatiblePresentModes;
	static const int kMaxPresentationHistory = 60;
	VkPastPresentationTimingGOOGLE _presentTimingHistory[kMaxPresentationHistory];
	std::atomic<uint64_t> _currentAcquisitionID = 0;
	std::mutex _presentHistoryLock;
	std::mutex _currentPresentIdMutex;
	std::condition_variable _currentPresentIdCondVar;
	uint64_t _currentPresentId = 0;
	uint64_t _lastFrameTime = 0;
	const VkFormat _imageFormat = VK_FORMAT_UNDEFINED;
	const VkColorSpaceKHR _imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	VkExtent2D _imageExtent = {0, 0};
	// Under high load, the layer's natural extent
	// (bounds x contentsScale) at swapchain creation. hasOptimalSurface() compares the
	// CURRENT natural extent against this snapshot instead of against _imageExtent, so a
	// from-birth scale mismatch (a wine virtual display mode: 1920x1200 swapchain on a
	// Retina-scaled fullscreen layer) is not reported as VK_SUBOPTIMAL_KHR forever - the
	// app's only remedy, recreating at its display size, can never converge on the layer's
	// pixel size, and id Tech 8 responds to the report with a futile resizeSwapChain every
	// time. A real mid-life layer resize still changes the natural extent and still trips
	// the report.
	VkExtent2D _createdNaturalExtent = {0, 0};
	std::atomic<uint32_t> _unpresentedImageCount = 0;
	uint32_t _currentPerfLogFrameCount = 0;
	uint32_t _presentHistoryCount = 0;
	uint32_t _presentHistoryIndex = 0;
	uint32_t _presentHistoryHeadIndex = 0;
	bool _isDeliberatelyScaled = false;
};
