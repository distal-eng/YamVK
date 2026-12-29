/*
 * MVKSwapchain.mm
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
#include "MVKSurface.h"
#include "MVKSwapchain.h"
#include "MVKImage.h"
#include "MVKQueue.h"
#include "MVKSync.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "MVKTestKnobs.h"
#include "MVKWatermark.h"
#include "MVKWatermarkTextureContent.h"
#include "MVKWatermarkShaderSource.h"
#include "mvk_datatypes.hpp"
#include <libkern/OSByteOrder.h>

#import "CAMetalLayer+MoltenVK.h"
#import "MVKBlockObserver.h"
#import <objc/runtime.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <libgen.h>
#include <os/lock.h>
#include <pthread.h>


#pragma mark -
#pragma mark Present-obs layer-tree snapshots

// L records (MVK_PRESENT_OBS_LAYERTREE=1, active only alongside MVK_PRESENT_OBS_FILE;
// swapchain diagnostic snapshot): one snapshot = a header line plus one line
// per layer visible walking UP from the swapchain's CAMetalLayer — the root, then each
// ancestor level's direct sublayers (order index = sibling z-tiebreak), chain members
// flagged ours=1. The copier hypothesis predicts a second contents-bearing,
// IOSurface-backed layer ordered over ours during gameplay and absent during logos;
// iosid= here and on P records is the join key to the recording. CALayer is not
// thread-safe and wine's window layers belong to the main thread, so the walk runs on
// the MAIN queue only; one snapshot may be in flight at a time — if main is wedged new
// samples are DROPPED and counted (dropped= in the next header), never queued behind
// the wedge, and the present path never blocks.
static std::atomic<uint32_t> _mvkLTSnapSerial{0};
static std::atomic<bool> _mvkLTSnapInFlight{false};
static std::atomic<uint32_t> _mvkLTSnapDropped{0};

bool mvkPresentObsLayerTreeEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_PRESENT_OBS_LAYERTREE");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return on;
}

static void mvkLTEmitLayer(std::string& outBuf, uint32_t snap, int lvl, int idx, int total,
						   CALayer* l, CALayer* const* chain, int chainLen) {
	id contents = l.contents;
	uint32_t iosid = 0;
	if (contents && CFGetTypeID((CFTypeRef)contents) == IOSurfaceGetTypeID()) {
		iosid = (uint32_t)IOSurfaceGetID((IOSurfaceRef)contents);
	}
	bool ours = false;
	for (int i = 0; i < chainLen; i++) { if (chain[i] == l) { ours = true; break; } }
	CGRect b = l.bounds;
	CGPoint p = l.position;
	mvkAppendStringFmt(outBuf, "L snap=%u lvl=%d idx=%d/%d ptr=%p cls=%s z=%.1f sz=%.0fx%.0f pos=%.0f,%.0f"
					   " contents=%d ccls=%s iosid=%u hid=%d op=%.2f ours=%d\n",
					   snap, lvl, idx, total, (void*)l, object_getClassName(l),
					   (double)l.zPosition, (double)b.size.width, (double)b.size.height,
					   (double)p.x, (double)p.y,
					   contents ? 1 : 0, contents ? object_getClassName(contents) : "-",
					   iosid, l.isHidden ? 1 : 0, (double)l.opacity, ours ? 1 : 0);
}

void mvkPresentObsLayerTreeSnapshot(CALayer* layer, const void* sc, const char* obsPath) {
	if ( !layer || !obsPath || !mvkPresentObsLayerTreeEnabled() ) { return; }
	bool expected = false;
	if ( !_mvkLTSnapInFlight.compare_exchange_strong(expected, true) ) {
		_mvkLTSnapDropped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	uint32_t snap = _mvkLTSnapSerial.fetch_add(1, std::memory_order_relaxed) + 1;
	uint64_t tNow = mvkGetRuntimeNanoseconds();	// same timebase as P.t (mach ns)
	uint32_t dropped = _mvkLTSnapDropped.exchange(0, std::memory_order_relaxed);
	[layer retain];		// keep valid across swapchain teardown while queued
	dispatch_async(dispatch_get_main_queue(), ^{
		enum { kMaxLvls = 16, kMaxSibs = 32 };
		CALayer* chain[kMaxLvls];
		int chainLen = 0;
		for (CALayer* n = layer; n && chainLen < kMaxLvls; n = n.superlayer) {
			chain[chainLen++] = n;
		}
		std::string outBuf;
		outBuf.reserve(1024u);
		mvkAppendStringFmt(outBuf, "L snap=%u t=%llu sc=%p levels=%d ours=%p dropped=%u\n",
						   snap, (unsigned long long)tNow, sc, chainLen, (void*)layer, dropped);
		// The root itself (no enumerating parent): lvl=chainLen.
		mvkLTEmitLayer(outBuf, snap, chainLen, 0, 1, chain[chainLen - 1], chain, chainLen);
		// Each ancestor's direct children, root-side first down to our siblings;
		// lvl = the parent's distance from our layer.
		for (int lvl = chainLen - 1; lvl >= 1; lvl--) {
			NSArray<CALayer*>* subs = chain[lvl].sublayers;
			int total = (int)subs.count;
			int emit = total < kMaxSibs ? total : kMaxSibs;
			for (int i = 0; i < emit; i++) {
				mvkLTEmitLayer(outBuf, snap, lvl, i, total, subs[i], chain, chainLen);
			}
		}
		mvkAppendPresentObsBlock(obsPath, outBuf.data(), outBuf.size());
		[layer release];
		_mvkLTSnapInFlight.store(false);
	});
}


#pragma mark Present-obs contents-set (transaction) probe

// T records (MVK_PRESENT_OBS_TRANSACTIONS=1, active only alongside MVK_PRESENT_OBS_FILE;
// the profiling band-storm probe, present pacing analysis): profiling proved the
// rewind storm is manufactured downstream of our present calls, and the surviving
// in-process mechanism is somebody re-committing our window layers' contents (wine's
// window machinery racing the drawable fast path). This probe swizzles setContents: on
// the layer classes and logs every call that targets a WATCHED layer — the swapchain's
// CAMetalLayer and its superlayer chain:
//   T armed t=<ns>                      swizzle installed (the gate's INCONCLUSIVE
//                                       discriminator: armed-line + no set-lines on an
//                                       explicit set = broken wiring, not an old dylib)
//   T reg layer=<p> cls=<s>             layer added to the watch set
//   T set t=<ns> layer=<p> cls=<s> c=<p> seen=<n> ago_ms=<f> ser=<n> thr=<s> caller=<s>
//     c=0x0 = contents CLEARED (a black-frame candidate). seen=0 = object never seen
//     on this layer; seen=k>0 = the SAME contents object was current k sets ago
//     (ago_ms since) — a stale re-commit, the smoking-gun shape. ser= = latest P
//     serial (join key to present records). caller= = dladdr of the return address
//     (which library re-set it). Only calls that actually route through setContents:
//     are visible — CA-internal drawable flips may bypass it; a NULL during a storm
//     is itself a verdict (explicit-set class dead ⇒ compositor latch lag leads).
// Unarmed, the swizzle is never installed and nothing in this block runs.
static MVKUnfairLock _mvkTLock;
enum { kMVKTMaxWatch = 16, kMVKTRingDepth = 8, kMVKTMaxCls = 4 };
struct MVKTRing { void* c[kMVKTRingDepth]; uint64_t idx[kMVKTRingDepth]; uint64_t tns[kMVKTRingDepth]; uint64_t n; };
static std::atomic<CALayer*> _mvkTWatch[kMVKTMaxWatch];
static MVKTRing _mvkTRings[kMVKTMaxWatch] MVK_GUARDED_BY(_mvkTLock);
static IMP _mvkTOrig[kMVKTMaxCls];
static Class _mvkTCls[kMVKTMaxCls] MVK_GUARDED_BY(_mvkTLock);
static int _mvkTClsCount MVK_GUARDED_BY(_mvkTLock) = 0;
static const char* _mvkTObsPath = nullptr;

bool mvkPresentObsTransactionsEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_PRESENT_OBS_TRANSACTIONS");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return on;
}

static int mvkTWatchIndex(id layer) {
	for (int i = 0; i < kMVKTMaxWatch; i++) {
		if (_mvkTWatch[i].load(std::memory_order_acquire) == (CALayer*)layer) { return i; }
	}
	return -1;
}

static void mvkTOnSetContents(id lyr, int slot, id contents, void* caller) {
	uint64_t tNow = mvkGetRuntimeNanoseconds();
	uint64_t seen = 0;
	double agoMs = 0.0;
	if (contents) {
		std::lock_guard<MVKUnfairLock> guard(_mvkTLock);
		MVKTRing& r = _mvkTRings[slot];
		int found = -1;
		for (int i = 0; i < kMVKTRingDepth; i++) {
			if (r.c[i] == (void*)contents) { found = i; break; }
		}
		if (found >= 0) {
			seen = r.n - r.idx[found];
			agoMs = (tNow - r.tns[found]) / 1e6;
			r.idx[found] = r.n;
			r.tns[found] = tNow;
		} else {
			int at = (int)(r.n % kMVKTRingDepth);
			r.c[at] = (void*)contents;
			r.idx[at] = r.n;
			r.tns[at] = tNow;
		}
		r.n++;
	}
	char callerBuf[256] = "?";
	Dl_info di;
	if (caller && dladdr(caller, &di) && di.dli_fname) {
		const char* base = strrchr(di.dli_fname, '/');
		base = base ? base + 1 : di.dli_fname;
		if (di.dli_sname) {
			snprintf(callerBuf, sizeof(callerBuf), "%s`%s+0x%lx", base, di.dli_sname,
					 (unsigned long)((uintptr_t)caller - (uintptr_t)di.dli_saddr));
		} else {
			snprintf(callerBuf, sizeof(callerBuf), "%s`%p", base, caller);
		}
	}
	char thrBuf[24];
	if (pthread_main_np()) {
		snprintf(thrBuf, sizeof(thrBuf), "main");
	} else {
		uint64_t tid = 0;
		pthread_threadid_np(NULL, &tid);
		snprintf(thrBuf, sizeof(thrBuf), "0x%llx", (unsigned long long)tid);
	}
	mvkAppendPresentObsFmt(_mvkTObsPath,
						   "T set t=%llu layer=%p cls=%s c=%p seen=%llu ago_ms=%.1f ser=%llu thr=%s caller=%s\n",
						   (unsigned long long)tNow, (void*)lyr, object_getClassName(lyr), (void*)contents,
						   (unsigned long long)seen, agoMs,
						   (unsigned long long)mvkPresentObsCurrentSerial(), thrBuf, callerBuf);
}

#define MVK_T_TRAMP(N)															\
	static void mvkTTramp##N(id self, SEL _cmd, id contents) {					\
		int slot = mvkTWatchIndex(self);										\
		if (slot >= 0) {														\
			mvkTOnSetContents(self, slot, contents, __builtin_return_address(0)); \
		}																		\
		((void (*)(id, SEL, id))_mvkTOrig[N])(self, _cmd, contents);			\
	}
MVK_T_TRAMP(0)
MVK_T_TRAMP(1)
MVK_T_TRAMP(2)
MVK_T_TRAMP(3)
static const IMP _mvkTTramps[kMVKTMaxCls] = { (IMP)mvkTTramp0, (IMP)mvkTTramp1,
											  (IMP)mvkTTramp2, (IMP)mvkTTramp3 };

// Swizzle cls's setContents: unless the IMP that would run is already one of ours
// (inherited-from-swizzled or previously done). Caller holds _mvkTLock.
static void mvkTSwizzleClassLocked(Class cls) MVK_REQUIRES(_mvkTLock) {
	if (!cls || _mvkTClsCount >= kMVKTMaxCls) { return; }
	Method m = class_getInstanceMethod(cls, @selector(setContents:));
	if (!m) { return; }
	IMP cur = method_getImplementation(m);
	for (int i = 0; i < _mvkTClsCount; i++) {
		if (cur == _mvkTTramps[i] || _mvkTCls[i] == cls) { return; }
	}
	_mvkTCls[_mvkTClsCount] = cls;
	_mvkTOrig[_mvkTClsCount] = cur;
	// class_getInstanceMethod may have resolved an inherited method; add an override
	// on THIS class so the original chain stays intact for other classes.
	if (!class_addMethod(cls, @selector(setContents:), _mvkTTramps[_mvkTClsCount],
						 method_getTypeEncoding(m))) {
		method_setImplementation(m, _mvkTTramps[_mvkTClsCount]);
	}
	_mvkTClsCount++;
}

static void mvkTRegisterLocked(CALayer* layer, std::string& pendingObs) MVK_REQUIRES(_mvkTLock) {
	if (mvkTWatchIndex(layer) >= 0) { return; }
	for (int i = 0; i < kMVKTMaxWatch; i++) {
		CALayer* expect = nil;
		if (_mvkTWatch[i].compare_exchange_strong(expect, layer)) {
			mvkTSwizzleClassLocked(object_getClass(layer));
			mvkAppendStringFmt(pendingObs, "T reg layer=%p cls=%s\n", (void*)layer, object_getClassName(layer));
			return;
		}
	}
}

void mvkPresentObsTransactionsWatch(CALayer* layer, const char* obsPath) {
	if ( !layer || !obsPath || !mvkPresentObsTransactionsEnabled() ) { return; }
	// Revision 1: both arming and registration records are DECIDED and formatted under
	// _mvkTLock (guarded via RAII std::lock_guard<MVKUnfairLock>) and WRITTEN via atomic O_APPEND
	// after the unlock. _mvkTLock is a non-reentrant os_unfair_lock taken by the setContents:
	// swizzle on the compositor's own path, so keeping all filesystem I/O outside the lock avoids
	// parking swizzled setContents: callers.
	std::string pendingObs;
	{
		std::lock_guard<MVKUnfairLock> guard(_mvkTLock);
		if (!_mvkTObsPath) {
			_mvkTObsPath = obsPath;		// getenv storage, stable for process lifetime
			mvkTSwizzleClassLocked([CALayer class]);
			mvkTSwizzleClassLocked(NSClassFromString(@"CAMetalLayer"));
			mvkAppendStringFmt(pendingObs, "T armed t=%llu\n", (unsigned long long)mvkGetRuntimeNanoseconds());
		}
		mvkTRegisterLocked(layer, pendingObs);
	}
	if (!pendingObs.empty()) {
		mvkAppendPresentObsBytes(obsPath, pendingObs.data(), pendingObs.size());
	}
	// The superlayer chain belongs to the main thread — register ancestors there.
	[layer retain];
	dispatch_async(dispatch_get_main_queue(), ^{
		std::string ancestorObs;
		{
			std::lock_guard<MVKUnfairLock> guard(_mvkTLock);
			int depth = 0;
			for (CALayer* n = layer.superlayer; n && depth < 12; n = n.superlayer, depth++) {
				mvkTRegisterLocked(n, ancestorObs);
			}
		}
		if (!ancestorObs.empty()) {
			mvkAppendPresentObsBytes(obsPath, ancestorObs.data(), ancestorObs.size());
		}
		[layer release];
	});
}


using namespace std;


#pragma mark -
#pragma mark MVKSwapchain

// RAII owner for a retained CAMetalLayer returned by MVKSurface::retainCAMetalLayer().
// Releases inside an autoreleasepool on scope exit so callers never drop the last
// reference without an active pool under manual retain-release.
class MVKRetainedCAMetalLayer {
public:
	explicit MVKRetainedCAMetalLayer(CAMetalLayer* layer) : _layer(layer) {}
	~MVKRetainedCAMetalLayer() {
		if (_layer) {
			@autoreleasepool { [_layer release]; }
		}
	}
	MVKRetainedCAMetalLayer(const MVKRetainedCAMetalLayer&) = delete;
	MVKRetainedCAMetalLayer& operator=(const MVKRetainedCAMetalLayer&) = delete;

	CAMetalLayer* get() const { return _layer; }

private:
	CAMetalLayer* _layer = nil;
};

bool MVKSwapchain::isExtendedOrHDRColorSpace(VkColorSpaceKHR colorSpace) {
	switch (colorSpace) {
		case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
		case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
		case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
		case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
		case VK_COLOR_SPACE_HDR10_ST2084_EXT:
		case VK_COLOR_SPACE_HDR10_HLG_EXT:
			return true;
		default:
			return false;
	}
}

static bool mvkGetColorSpaceConfig(VkColorSpaceKHR colorSpace, CFStringRef& outName, bool& outWantsEDR) {
	outName = nullptr;
	outWantsEDR = MVKSwapchain::isExtendedOrHDRColorSpace(colorSpace);
	switch (colorSpace) {
		case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
			outName = kCGColorSpaceSRGB;
			return true;
		case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:
			outName = kCGColorSpaceDisplayP3;
#if MVK_ENABLE_TEST_KNOBS
			if (mvkHDRTestP3WantsEDR()) { outWantsEDR = true; }
#endif
			return true;
		case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
			outName = kCGColorSpaceExtendedLinearSRGB;
			return true;
		case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
			outName = kCGColorSpaceExtendedSRGB;
			return true;
		case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
			outName = kCGColorSpaceExtendedLinearDisplayP3;
			return true;
		case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT:
			outName = kCGColorSpaceDCIP3;
#if MVK_ENABLE_TEST_KNOBS
			if (mvkHDRTestP3WantsEDR()) { outWantsEDR = true; }
#endif
			return true;
		case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:
			outName = kCGColorSpaceITUR_709;
			return true;
		case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
			outName = kCGColorSpaceExtendedLinearITUR_2020;
			return true;
		case VK_COLOR_SPACE_HDR10_ST2084_EXT:
			outName = kCGColorSpaceITUR_2100_PQ;
			return true;
		case VK_COLOR_SPACE_HDR10_HLG_EXT:
			outName = kCGColorSpaceITUR_2100_HLG;
			return true;
		case VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT:
			outName = kCGColorSpaceAdobeRGB1998;
			return true;
		case VK_COLOR_SPACE_PASS_THROUGH_EXT:
			outName = nullptr;
			return true;
		default:
			return false;
	}
}

void MVKSwapchain::propagateDebugName() {
	if (NSString* dbName = copyDebugName()) {
		size_t imgCnt = _presentableImages.size();
		for (size_t imgIdx = 0; imgIdx < imgCnt; imgIdx++) {
			_presentableImages[imgIdx]->setDebugName([NSString stringWithFormat: @"%@(%lu)", dbName, imgIdx].UTF8String);
		}
		[dbName release];
	}
}

CAMetalLayer* MVKSwapchain::getCAMetalLayer() { return _surface->getCAMetalLayer(); }

bool MVKSwapchain::isHeadless() { return _surface->isHeadless(); }

VkResult MVKSwapchain::getImages(uint32_t* pCount, VkImage* pSwapchainImages) {

	// Get the number of surface images
	uint32_t imgCnt = getImageCount();

	// If images aren't actually being requested yet, simply update the returned count
	if ( !pSwapchainImages ) {
		*pCount = imgCnt;
		return VK_SUCCESS;
	}

	// Determine how many images we'll return, and return that number
	VkResult result = (*pCount >= imgCnt) ? VK_SUCCESS : VK_INCOMPLETE;
	*pCount = min(*pCount, imgCnt);

	// Now populate the images
	for (uint32_t imgIdx = 0; imgIdx < *pCount; imgIdx++) {
		pSwapchainImages[imgIdx] = (VkImage)_presentableImages[imgIdx];
	}

	return result;
}

VkResult MVKSwapchain::acquireNextImage(uint64_t timeout,
										VkSemaphore semaphore,
										VkFence fence,
										uint32_t deviceMask,
										uint32_t* pImageIndex) {

	if ( _device->getConfigurationResult() != VK_SUCCESS ) { return _device->getConfigurationResult(); }
	if ( getIsSurfaceLost() ) { return VK_ERROR_SURFACE_LOST_KHR; }

	// Find the image that has the shortest wait by finding the smallest availability measure.
	MVKPresentableSwapchainImage* minWaitImage = nullptr;
	MVKSwapchainImageAvailability minAvailability = { kMVKUndefinedLargeUInt64, false };
	uint32_t imgCnt = getImageCount();
	for (uint32_t imgIdx = 0; imgIdx < imgCnt; imgIdx++) {
		auto* img = getPresentableImage(imgIdx);
		auto imgAvail = img->getAvailability();
		if (imgAvail < minAvailability) {
			minAvailability = imgAvail;
			minWaitImage = img;
		}
	}

	// Return the index of the image with the shortest wait,
	// and signal the semaphore and fence when it's available
	*pImageIndex = minWaitImage->_swapchainIndex;
	VkResult rslt = minWaitImage->acquireAndSignalWhenAvailable((MVKSemaphore*)semaphore, (MVKFence*)fence);
	return rslt ? rslt : getSurfaceStatus();
}

VkResult MVKSwapchain::releaseImages(const VkReleaseSwapchainImagesInfoKHR* pReleaseInfo) {
	for (uint32_t imgIdxIdx = 0; imgIdxIdx < pReleaseInfo->imageIndexCount; imgIdxIdx++) {
		getPresentableImage(pReleaseInfo->pImageIndices[imgIdxIdx])->makeAvailable();
	}

	return _surface->getConfigurationResult();
}

uint64_t MVKSwapchain::getNextAcquisitionID() { return ++_currentAcquisitionID; }

bool MVKSwapchain::getIsSurfaceLost() {
	VkResult surfRslt = _surface->getConfigurationResult();
	setConfigurationResult(surfRslt);
	return surfRslt != VK_SUCCESS;
}

VkResult MVKSwapchain::getSurfaceStatus() {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }
	if (getIsSurfaceLost()) { return VK_ERROR_SURFACE_LOST_KHR; }
	if ( !hasOptimalSurface() ) { return VK_SUBOPTIMAL_KHR; }
	return VK_SUCCESS;
}

// This swapchain is optimally sized for the surface if the app has specified deliberate
// swapchain scaling, or if the surface is headless, or if the surface extent has not changed
// since the swapchain was created, and the layer's natural size has not changed either.
// The natural size is compared against its value at swapchain creation, NOT against the
// swapchain extent: a from-birth scale-only mismatch (wine virtual display modes put a
// 1920x1200 swapchain on a Retina-scaled fullscreen layer) is a deliberate, stable
// configuration the app can never "fix" by recreating, so reporting VK_SUBOPTIMAL_KHR for
// it forever only provokes futile swapchain-recreation churn (observed: id Tech 8's
// resizeSwapChain loop). A layer resize during the swapchain's life still changes the
// natural extent away from the snapshot and still reports suboptimal.
bool MVKSwapchain::hasOptimalSurface() {
	if (_isDeliberatelyScaled || isHeadless()) { return true; }

	VkExtent2D surfExtent = _surface->getExtent();
	return (mvkVkExtent2DsAreEqual(surfExtent, _imageExtent) &&
			mvkVkExtent2DsAreEqual(_surface->getNaturalExtent(), _createdNaturalExtent));
}


#pragma mark Rendering

// Renders the watermark image to the surface.
void MVKSwapchain::renderWatermark(id<MTLTexture> mtlTexture, id<MTLCommandBuffer> mtlCmdBuff) {
    if (getMVKConfig().displayWatermark) {
        if ( !_licenseWatermark ) {
            _licenseWatermark = new MVKWatermarkRandom(getMTLDevice(),
                                                       __watermarkTextureContent,
                                                       __watermarkTextureWidth,
                                                       __watermarkTextureHeight,
                                                       __watermarkTextureFormat,
                                                       getPixelFormats()->getBytesPerRow(__watermarkTextureFormat, __watermarkTextureWidth),
                                                       __watermarkShaderSource);
        }
		_licenseWatermark->render(mtlTexture, mtlCmdBuff, 0.02f);
    } else {
        if (_licenseWatermark) {
            _licenseWatermark->destroy();
            _licenseWatermark = nullptr;
        }
    }
}

// Calculates and remembers the time interval between frames.
// Not threadsafe. Ensure this is called from a threadsafe environment.
void MVKSwapchain::markFrameInterval() {
	uint64_t prevFrameTime = _lastFrameTime;
	_lastFrameTime = mvkGetTimestamp();

	if (prevFrameTime == 0) { return; }		// First frame starts at first presentation

	addPerformanceInterval(getPerformanceStats().queue.frameInterval, prevFrameTime, _lastFrameTime, true);

	auto& mvkCfg = getMVKConfig();
	bool shouldLogOnFrames = mvkCfg.performanceTracking && mvkCfg.activityPerformanceLoggingStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_FRAME_COUNT;
	if (shouldLogOnFrames && (mvkCfg.performanceLoggingFrameCount > 0) && (++_currentPerfLogFrameCount >= mvkCfg.performanceLoggingFrameCount)) {
		_currentPerfLogFrameCount = 0;
		MVKPerformanceStatistics perfSnap = {};
		_device->getPerformanceStatistics(&perfSnap);
		double avgIntervalMs = perfSnap.queue.frameInterval.average;
		double avgFPS = (avgIntervalMs > 0.0) ? (1000.0 / avgIntervalMs) : 0.0;
		MVKLogInfo("Performance statistics reporting every: %d frames, avg FPS: %.2f, elapsed time: %.3f seconds:",
				   mvkCfg.performanceLoggingFrameCount,
				   avgFPS,
				   mvkGetElapsedMilliseconds() / 1000.0);
		if (getMVKConfig().activityPerformanceLoggingStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_FRAME_COUNT) {
			_device->logPerformanceSummary();
		}
	}
}

VkResult MVKSwapchain::getRefreshCycleDuration(VkRefreshCycleDurationGOOGLE *pRefreshCycleDuration) {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }

#if MVK_MACOS && !MVK_MACCAT
    auto* screen = getCAMetalLayer().screenMVK;        // Will be nil if headless
	double framesPerSecond = 60;
	if (screen) {
		CGDirectDisplayID displayId = [[[screen deviceDescription] objectForKey:@"NSScreenNumber"] unsignedIntValue];
		CGDisplayModeRef mode = CGDisplayCopyDisplayMode(displayId);
		framesPerSecond = CGDisplayModeGetRefreshRate(mode);
		CGDisplayModeRelease(mode);
		if (framesPerSecond == 0 && [screen respondsToSelector: @selector(maximumFramesPerSecond)])
			framesPerSecond = [screen maximumFramesPerSecond];
		// Builtin panels, e.g., on MacBook, report a zero refresh rate.
		if (framesPerSecond == 0)
			framesPerSecond = 60.0;
	}
#elif MVK_VISIONOS
	NSInteger framesPerSecond = 90;		// TODO: See if this can be obtained from OS instead
#else
    auto* screen = getCAMetalLayer().screenMVK;        // Will be nil if headless
	NSInteger framesPerSecond = 60;
	if ([screen respondsToSelector: @selector(maximumFramesPerSecond)]) {
		framesPerSecond = screen.maximumFramesPerSecond;
	}
#endif

	pRefreshCycleDuration->refreshDuration = (uint64_t)1e9 / framesPerSecond;
	return VK_SUCCESS;
}

VkResult MVKSwapchain::getPastPresentationTiming(uint32_t *pCount, VkPastPresentationTimingGOOGLE *pPresentationTimings) {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }

	VkResult res = VK_SUCCESS;

	std::lock_guard<std::mutex> lock(_presentHistoryLock);
	if (pPresentationTimings == nullptr) {
		*pCount = _presentHistoryCount;
	} else {
		uint32_t countRemaining = std::min(_presentHistoryCount, *pCount);
		uint32_t outIndex = 0;

		res = (*pCount >= _presentHistoryCount) ? VK_SUCCESS : VK_INCOMPLETE;
		*pCount = countRemaining;

		while (countRemaining > 0) {
			pPresentationTimings[outIndex] = _presentTimingHistory[_presentHistoryHeadIndex];
			countRemaining--;
			_presentHistoryCount--;
			_presentHistoryHeadIndex = (_presentHistoryHeadIndex + 1) % kMaxPresentationHistory;
			outIndex++;
		}
	}

	return res;
}

VkResult MVKSwapchain::waitForPresent(const VkPresentWait2InfoKHR* pWaitInfo) {
	bool success;
	{
		std::unique_lock lock(_currentPresentIdMutex);
		success = _currentPresentIdCondVar.wait_for(lock, std::chrono::nanoseconds(pWaitInfo->timeout), [this, pWaitInfo] {
			return _currentPresentId >= pWaitInfo->presentId || getConfigurationResult() == VK_ERROR_OUT_OF_DATE_KHR;
		});
	}
	if (getConfigurationResult() == VK_ERROR_OUT_OF_DATE_KHR) return VK_ERROR_OUT_OF_DATE_KHR;
	// Delay OUTSIDE the mutex: notifyPresentComplete takes it from the Metal
	// completed-handler thread, and sleeping while holding it would backpressure the
	// whole completion queue — the lever must move only the app's view of completion.
	if (success) { mvkDelaySignalVisibility(4); }
	return success ? VK_SUCCESS : VK_TIMEOUT;
}

void MVKSwapchain::beginPresentation(const MVKImagePresentInfo& presentInfo) {
	_unpresentedImageCount++;
}

void MVKSwapchain::endPresentation(const MVKImagePresentInfo& presentInfo, uint64_t beginPresentTime, uint64_t actualPresentTime) {
	_unpresentedImageCount--;

	std::lock_guard<std::mutex> lock(_presentHistoryLock);

	markFrameInterval();
	if (_presentHistoryCount < kMaxPresentationHistory) {
		_presentHistoryCount++;
	} else {
		_presentHistoryHeadIndex = (_presentHistoryHeadIndex + 1) % kMaxPresentationHistory;
	}

	_presentTimingHistory[_presentHistoryIndex].presentID = presentInfo.presentIDGoogle;
	_presentTimingHistory[_presentHistoryIndex].desiredPresentTime = presentInfo.desiredPresentTime;
	_presentTimingHistory[_presentHistoryIndex].actualPresentTime = actualPresentTime;
	// These details are not available in Metal, but can estimate earliestPresentTime by using actualPresentTime instead
	_presentTimingHistory[_presentHistoryIndex].earliestPresentTime = actualPresentTime;
	_presentTimingHistory[_presentHistoryIndex].presentMargin = actualPresentTime > beginPresentTime ? actualPresentTime - beginPresentTime : 0;
	_presentHistoryIndex = (_presentHistoryIndex + 1) % kMaxPresentationHistory;
}

void MVKSwapchain::notifyPresentComplete(const MVKImagePresentInfo& presentInfo) {
	if (presentInfo.presentId != 0) {
		std::unique_lock pidLock(_currentPresentIdMutex);
		_currentPresentId = std::max(_currentPresentId, presentInfo.presentId);
		_currentPresentIdCondVar.notify_all();
	}
}

// Because of a regression in Metal, the most recent one or two presentations may not complete
// and call back. To work around this, if there are any uncompleted presentations, change the
// drawableSize of the CAMetalLayer, which will trigger presentation completion and callbacks.
// The drawableSize will be set to a correct size by the next swapchain created on the same surface.
void MVKSwapchain::forceUnpresentedImageCompletion() {
	if (_unpresentedImageCount) {
		getCAMetalLayer().drawableSize = { 1,1 };
	}
}

void MVKSwapchain::setLayerNeedsDisplay(const VkPresentRegionKHR* pRegion) {
	auto* mtlLayer = getCAMetalLayer();
	if (!pRegion || pRegion->rectangleCount == 0) {
		[mtlLayer setNeedsDisplay];
		return;
	}

	for (uint32_t i = 0; i < pRegion->rectangleCount; ++i) {
		CGRect cgRect = mvkCGRectFromVkRectLayerKHR(pRegion->pRectangles[i]);
#if MVK_MACOS
		// VK_KHR_incremental_present specifies an upper-left origin, but macOS by default
		// uses a lower-left origin.
		cgRect.origin.y = mtlLayer.bounds.size.height - cgRect.origin.y;
#endif
		// We were given rectangles in pixels, but -[CALayer setNeedsDisplayInRect:] wants them
		// in points, which is pixels / contentsScale.
		CGFloat scaleFactor = mtlLayer.contentsScale;
		cgRect.origin.x /= scaleFactor;
		cgRect.origin.y /= scaleFactor;
		cgRect.size.width /= scaleFactor;
		cgRect.size.height /= scaleFactor;
		[mtlLayer setNeedsDisplayInRect:cgRect];
	}
}

#if MVK_MACOS
struct CIE1931XY {
	uint16_t x;
	uint16_t y;
} __attribute__((packed));

struct MVKHDR10ColorVolumeSEI {
	CIE1931XY display_primaries[3];  // Green, blue, red
	CIE1931XY white_point;
	uint32_t max_display_mastering_luminance;
	uint32_t min_display_mastering_luminance;
} __attribute__((packed));

struct MVKHDR10LightLevelSEI {
	uint16_t max_content_light_level;
	uint16_t max_pic_average_light_level;
} __attribute__((packed));

static_assert(sizeof(MVKHDR10ColorVolumeSEI) == 24, "MVKHDR10ColorVolumeSEI must match ITU-T H.265 D.2.28 (24 bytes)");
static_assert(sizeof(MVKHDR10LightLevelSEI) == 4, "MVKHDR10LightLevelSEI must match ITU-T H.265 D.2.35 (4 bytes)");

// According to ITU-T H.265 D.3.28 / D.3.35:
//   Chromaticity coordinates use increments of 0.00002 (scale 50000),
//   mastering display luminance uses increments of 0.0001 cd/m^2 (scale 10000),
//   content light levels use increments of 1 cd/m^2, and 0 denotes unspecified.
static inline uint16_t mvkFloatToCIE1931BE(float v) {
	if (!std::isfinite(v) || v <= 0.0f) { return 0; }
	long long scaled = std::llround(std::clamp(double(v) * 50000.0, 0.0, 50000.0));
	return OSSwapHostToBigInt16((uint16_t)scaled);
}

static inline uint32_t mvkFloatToMasterLumBE(float v) {
	if (!std::isfinite(v) || v <= 0.0f) { return 0; }
	long long scaled = std::llround(std::clamp(double(v) * 10000.0, 0.0, (double)UINT32_MAX));
	return OSSwapHostToBigInt32((uint32_t)scaled);
}

static inline uint16_t mvkFloatToLightLevelBE(float v) {
	if (!std::isfinite(v) || v <= 0.0f) { return 0; }
	long long scaled = std::llround(std::clamp(double(v), 0.0, (double)UINT16_MAX));
	return OSSwapHostToBigInt16((uint16_t)scaled);
}

static inline CIE1931XY mvkVkXYColorEXTToCIE1931XY(VkXYColorEXT xy) {
	return { mvkFloatToCIE1931BE(xy.x), mvkFloatToCIE1931BE(xy.y) };
}

static bool mvkIsIEEEFloatPixelFormat(MTLPixelFormat mtlPixFmt) {
	switch (mtlPixFmt) {
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRGBA32Float:
		case MTLPixelFormatRG11B10Float:
		case MTLPixelFormatRGB9E5Float:
			return true;
		default:
			return false;
	}
}

static void mvkPackHDR10SEIMetadata(const VkHdrMetadataEXT& metadata,
									MVKHDR10ColorVolumeSEI& colorVol,
									MVKHDR10LightLevelSEI& lightLevel) {
	// According to D.3.28:
	//   "For describing mastering displays that use red, green, and blue colour
	//    primaries, it is suggested that index value c equal to 0 should correspond
	//    to the green primary, c equal to 1 should correspond to the blue primary
	//    and c equal to 2 should correspond to the red colour primary."
	colorVol.display_primaries[0] = mvkVkXYColorEXTToCIE1931XY(metadata.displayPrimaryGreen);
	colorVol.display_primaries[1] = mvkVkXYColorEXTToCIE1931XY(metadata.displayPrimaryBlue);
	colorVol.display_primaries[2] = mvkVkXYColorEXTToCIE1931XY(metadata.displayPrimaryRed);
	colorVol.white_point = mvkVkXYColorEXTToCIE1931XY(metadata.whitePoint);
	colorVol.max_display_mastering_luminance = mvkFloatToMasterLumBE(metadata.maxLuminance);
	colorVol.min_display_mastering_luminance = mvkFloatToMasterLumBE(metadata.minLuminance);
	lightLevel.max_content_light_level = mvkFloatToLightLevelBE(metadata.maxContentLightLevel);
	lightLevel.max_pic_average_light_level = mvkFloatToLightLevelBE(metadata.maxFrameAverageLightLevel);
}

float MVKSwapchain::getHDROpticalOutputScale() const {
#if MVK_ENABLE_TEST_KNOBS
	if (mvkHDRTestOpticalScale1()) { return 1.0f; }
#endif
	MTLPixelFormat mtlPixFmt = getPixelFormats()->getMTLPixelFormat(_imageFormat);
	if (!mvkIsIEEEFloatPixelFormat(mtlPixFmt)) {
		// Normalized pixel formats (BGR10A2Unorm, RGB10A2Unorm, BGRA8Unorm):
		// CAEDRMetadata documents that normalized formats assume 10,000 cd/m^2.
		return 10000.0f;
	}
	switch (_imageColorSpace) {
		case VK_COLOR_SPACE_HDR10_ST2084_EXT:
			// SMPTE ST 2084 (PQ) maps [0.0, 1.0] to [0, 10,000] cd/m^2 even in float buffers.
			return 10000.0f;
		case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
		case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
			// IEC 61966-2-2 / Windows scRGB defines 1.0 = 80 cd/m^2 (12.5 -> 1,000 cd/m^2);
			// CoreAnimation linearizes kCGColorSpaceExtendedSRGB via its sRGB EOTF before scaling.
			return 80.0f;
		case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
		case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
		default:
			// Display-referred linear reference diffuse white = 100 cd/m^2 (per CAEDRMetadata).
			return 100.0f;
	}
}

bool MVKSwapchain::shouldAttachCAEDRMetadata() {
	auto mode = getMVKConfig().hdrMetadataToneMapping;
	if (mode == MVK_CONFIG_HDR_METADATA_TONEMAPPING_NEVER)  { return false; }
	if (mode == MVK_CONFIG_HDR_METADATA_TONEMAPPING_ALWAYS) { return true; }
#if MVK_MACOS && !MVK_MACCAT
#if MVK_ENABLE_TEST_KNOBS
	float potEDR = mvkHDRTestForceSDRDisplay() ? 1.0f : _surface->getPotentialEDRHeadroom();
#else
	float potEDR = _surface->getPotentialEDRHeadroom();
#endif
	return (potEDR <= 1.0f);
#else
	return true;
#endif
}
#endif

void MVKSwapchain::setHDRMetadataEXT(const VkHdrMetadataEXT& metadata) {
#if MVK_MACOS
	if (@available(macOS 10.15, macCatalyst 16.0, *)) {
		if (_surface->getActiveSwapchain() != this || getIsSurfaceLost()) { return; }

		MVKRetainedCAMetalLayer layerGuard(_surface->retainCAMetalLayer());
		CAMetalLayer* mtlLayer = layerGuard.get();
		if (!mtlLayer) { return; }

		// Non-extended [0, 1] SDR color spaces must never opt into EDR or HDR tone-mapping.
		if (!isExtendedOrHDRColorSpace(_imageColorSpace)) {
			[mtlLayer clearEDRMetadataMVK];
			return;
		}

		if (!shouldAttachCAEDRMetadata()) {
			[mtlLayer clearEDRMetadataMVK];
			if (!mtlLayer.wantsExtendedDynamicRangeContentMVK) {
				mtlLayer.wantsExtendedDynamicRangeContentMVK = YES;
			}
			return;
		}

		// Set wantsExtendedDynamicRangeContent before attaching EDRMetadata.
		if (!mtlLayer.wantsExtendedDynamicRangeContentMVK) {
			mtlLayer.wantsExtendedDynamicRangeContentMVK = YES;
		}

		if (_imageColorSpace == VK_COLOR_SPACE_HDR10_HLG_EXT) {
			@autoreleasepool {
				mtlLayer.EDRMetadata = CAEDRMetadata.HLGMetadata;
			}
			return;
		}

		// We were given metadata as floats, but CA wants it as specified in H.265.
		// More specifically, it wants "Mastering display colour volume" (D.2.28) and
		// "Content light level information" (D.2.35) SEI messages, with big-endian
		// integers. We have to convert.
		MVKHDR10ColorVolumeSEI colorVol;
		MVKHDR10LightLevelSEI lightLevel;
		mvkPackHDR10SEIMetadata(metadata, colorVol, lightLevel);

		NSData* colorVolData = [[NSData alloc] initWithBytes: &colorVol length: sizeof(colorVol)];
		NSData* lightLevelData = [[NSData alloc] initWithBytes: &lightLevel length: sizeof(lightLevel)];
		@autoreleasepool {
			CAEDRMetadata* caMetadata = [CAEDRMetadata HDR10MetadataWithDisplayInfo: colorVolData
																		contentInfo: lightLevelData
																 opticalOutputScale: getHDROpticalOutputScale()];
			mtlLayer.EDRMetadata = caMetadata;
		}
		[colorVolData release];
		[lightLevelData release];
	}
#else
	(void)metadata;
#endif
}


#pragma mark Construction

MVKSwapchain::MVKSwapchain(MVKDevice* device, const VkSwapchainCreateInfoKHR* pCreateInfo)
	: MVKVulkanAPIDeviceObject(device),
	_surface((MVKSurface*)pCreateInfo->surface),
	_imageFormat(pCreateInfo->imageFormat),
	_imageColorSpace(pCreateInfo->imageColorSpace),
	_imageExtent(pCreateInfo->imageExtent) {

	// Check if oldSwapchain is properly set
	auto* oldSwapchain = (MVKSwapchain*)pCreateInfo->oldSwapchain;
	if (!_surface->trySetActiveSwapchain(oldSwapchain, this)) {
		setConfigurationResult(reportError(VK_ERROR_NATIVE_WINDOW_IN_USE_KHR, "vkCreateSwapchainKHR(): pCreateInfo->oldSwapchain does not match the VkSwapchain that is in use by the surface"));
		return;
	}

	memset(_presentTimingHistory, 0, sizeof(_presentTimingHistory));

	// Retrieve the scaling and present mode structs if they are supplied.
	VkSwapchainPresentScalingCreateInfoKHR* pScalingInfo = nullptr;
	VkSwapchainPresentModesCreateInfoKHR* pPresentModesInfo = nullptr;
	for (auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR: {
				pScalingInfo = (VkSwapchainPresentScalingCreateInfoKHR*)next;
				break;
			}
			case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR: {
				pPresentModesInfo = (VkSwapchainPresentModesCreateInfoKHR*)next;
				break;
			}
			default:
				break;
		}
	}

	_isDeliberatelyScaled = pScalingInfo && pScalingInfo->scalingBehavior;

	// Set the list of present modes that can be specified in a queue
	// present submission without causing the swapchain to be rebuilt.
	if (pPresentModesInfo) {
		for (uint32_t pmIdx = 0; pmIdx < pPresentModesInfo->presentModeCount; pmIdx++) {
			_compatiblePresentModes.push_back(pPresentModesInfo->pPresentModes[pmIdx]);
		}
	}

	auto& mtlFeats = getMetalFeatures();
	uint32_t imgCnt = mvkClamp(pCreateInfo->minImageCount,
							   mtlFeats.minSwapchainImageCount,
							   mtlFeats.maxSwapchainImageCount);
	initCAMetalLayer(pCreateInfo, pScalingInfo, imgCnt);
    initSurfaceImages(pCreateInfo, imgCnt);		// After initCAMetalLayer()
}

// kCAGravityResize is the Metal default
static CALayerContentsGravity getCALayerContentsGravity(VkSwapchainPresentScalingCreateInfoKHR* pScalingInfo) {

	if( !pScalingInfo ) {                                         return kCAGravityResize; }

	switch (pScalingInfo->scalingBehavior) {
		case VK_PRESENT_SCALING_STRETCH_BIT_KHR:                  return kCAGravityResize;
		case VK_PRESENT_SCALING_ASPECT_RATIO_STRETCH_BIT_KHR:     return kCAGravityResizeAspect;
		case VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR:
			switch (pScalingInfo->presentGravityY) {
				case VK_PRESENT_GRAVITY_MIN_BIT_KHR:
					switch (pScalingInfo->presentGravityX) {
						case VK_PRESENT_GRAVITY_MIN_BIT_KHR:      return kCAGravityTopLeft;
						case VK_PRESENT_GRAVITY_CENTERED_BIT_KHR: return kCAGravityTop;
						case VK_PRESENT_GRAVITY_MAX_BIT_KHR:      return kCAGravityTopRight;
						default:                                  return kCAGravityTop;
					}
				case VK_PRESENT_GRAVITY_CENTERED_BIT_KHR:
					switch (pScalingInfo->presentGravityX) {
						case VK_PRESENT_GRAVITY_MIN_BIT_KHR:      return kCAGravityLeft;
						case VK_PRESENT_GRAVITY_CENTERED_BIT_KHR: return kCAGravityCenter;
						case VK_PRESENT_GRAVITY_MAX_BIT_KHR:      return kCAGravityRight;
						default:                                  return kCAGravityCenter;
					}
				case VK_PRESENT_GRAVITY_MAX_BIT_KHR:
					switch (pScalingInfo->presentGravityX) {
						case VK_PRESENT_GRAVITY_MIN_BIT_KHR:      return kCAGravityBottomLeft;
						case VK_PRESENT_GRAVITY_CENTERED_BIT_KHR: return kCAGravityBottom;
						case VK_PRESENT_GRAVITY_MAX_BIT_KHR:      return kCAGravityBottomRight;
						default:                                  return kCAGravityBottom;
					}
				default:                                          return kCAGravityCenter;
			}
		default:                                                  return kCAGravityResize;
	}
}

// Previous-tenancy drawable-present diagnostic knob (layer-present contract,
// discriminator): clamp the CAMetalLayer drawable pool to 2. The band-storm's measured
// depth is med 3.000 game frames against a 3-drawable pool; if the glass is showing a
// surface's PREVIOUS TENANCY, that depth must follow the pool down to ~2, and if it does
// not the tenancy model dies. CAMetalLayer accepts only 2 or 3, so the shift is 3->2.
//
// Armed by the exact string "2" — the MVK_ATOMIC64_LOCK_FREE_UNSAFE parse rule. A pool
// clamp is a real behavior change (it starves acquire; see the retry loop in
// MVKImage.mm getCAMetalDrawable), so it must not switch on for a typo, and in
// particular must not switch on for "1" or "3": presence-parsing is the exact bug the
// malformed FIFO clamp values must be handled cleanly. Parsed once per process.
static bool mvkClampMaxDrawables() {
	static const bool clamp = [] {
		const char* s = getenv("MVK_CLAMP_MAX_DRAWABLES");
		return s && s[0] == '2' && s[1] == '\0';
	}();
	return clamp;
}

#pragma mark -
#pragma mark Vend-hold

// Profiling isolated the eligibility window
// between "nextDrawable hands the surface back" and "the compositor stops displaying it":
// a CPU marker written AT VEND appeared on 495 of 497 flagged rewind frames, so the glass
// was showing memory the game had already been handed. profiling then proved the surface
// cannot be pinned from this side — an object retain and an IOSurface use count are both
// ignored by the CAMetalLayer pool — so the one vend-side lever left is choosing WHEN to
// ask: the render thread waits, before nextDrawable, until this image's previous present
// has a DISPLAYED successor. Same exact-"1" parse rule as MVK_CLAMP_MAX_DRAWABLES: a
// behavior change must not arm on a typo.
bool mvkVendHoldEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_VEND_HOLD");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return on;
}

uint64_t mvkVendHoldTimeoutNs() {
	static const uint64_t ns = [] {
		const char* s = getenv("MVK_VEND_HOLD_TIMEOUT_MS");
		if ( !s || !*s ) { return 250ull * 1000000ull; }
		char* end = nullptr;
		unsigned long long ms = strtoull(s, &end, 10);
		// Digits-only or the default: junk must not arm a 0 ms timeout, which would
		// silently degrade the hold to today's ask-immediately behavior.
		return (end && *end == '\0' && ms > 0) ? ms * 1000000ull : 250ull * 1000000ull;
	}();
	return ns;
}

// Gate-only. On a synthetic layer every present reports presentedTime 0, so under the
// "only a displayed present confirms" rule nothing ever confirms headless and the confirm
// path — the only path that ends a wait early — would ship ungated (the vend-stamp sync
// lesson). CONFIRM_UNDISPLAYED lets the synthetic callbacks count; DELAY_CONFIRM_MS makes
// them late enough that the wait actually engages.
uint64_t mvkTestVendHoldDelayConfirmNs() {
#if MVK_ENABLE_TEST_KNOBS
	static const uint64_t ns = [] {
		const char* s = getenv("MVK_TEST_VEND_HOLD_DELAY_CONFIRM_MS");
		if ( !s || !*s ) { return 0ull; }
		char* end = nullptr;
		unsigned long long ms = strtoull(s, &end, 10);
		return (end && *end == '\0') ? ms * 1000000ull : 0ull;
	}();
	return ns;
#else
	return 0ull;
#endif
}

bool mvkTestVendHoldConfirmUndisplayed() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_TEST_VEND_HOLD_CONFIRM_UNDISPLAYED");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return on;
#else
	return false;
#endif
}

#pragma mark Present-late / readback

// present-late is no longer read here. profiling confirmed present timing and the knob was
// promoted to MVK_CONFIG_PRESENT_LATE (default ON), so it is read as getMVKConfig().presentLate
// exactly like presentStrict — one live read per present, hoisted to a local. See the comment
// block on MVK_CONFIG_PRESENT_LATE in MVKEnvironment.h for the mechanism and the numbers.

// The other half of the leg: read the vend stamp's marker cells back from the CPU inside the
// present CB's completed handler. If the render has landed, the app's writes have overdrawn
// the marker (marker=0); if it has not, the stripes are still there (marker=1). That single
// bit separates "the memory was correct and the compositor showed something else" from
// "Metal called the CB complete with the frame's writes not in the surface".
bool mvkPresentObsReadbackEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_PRESENT_OBS_READBACK");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return on;
}

// Called from the presented handler, under the image's _detachmentLock. That is SAFE here —
// this bumps an atomic and notifies a leaf CV; it releases nothing and calls nothing that
// can re-enter. The profiling wedge was a drawable RELEASE under that lock, whose own dropped
// present handler fired synchronously and re-locked it; nothing here releases a drawable.
void MVKSwapchain::confirmVendHold(uint64_t seq) {
	auto bump = [this, seq] {
		uint64_t prev = _vendHoldDisplayedSeq.load(std::memory_order_relaxed);
		while (seq > prev &&
			   !_vendHoldDisplayedSeq.compare_exchange_weak(prev, seq,
															std::memory_order_relaxed)) {}
		{ std::lock_guard<std::mutex> lock(_vendHoldLock); }	// pair the notify with the CV's mutex
		_vendHoldCV.notify_all();
	};
	if (uint64_t d = mvkTestVendHoldDelayConfirmNs()) {
		// Gate-only: deliver the confirm late, OFF this thread — never sleep the CA callback.
		retain();
		dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)d),
					   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
					   ^{ bump(); release(); });
		return;
	}
	bump();
}

// Render-thread wait, before the first nextDrawable attempt, holding no MVK lock. Bounded
// by MVK_VEND_HOLD_TIMEOUT_MS and by the dying flag: a stalled compositor or a destroyed
// swapchain must never wedge the render thread.
int MVKSwapchain::waitVendHold(uint64_t seq, uint64_t* waitedNs) {
	*waitedNs = 0;
	if (_vendHoldDisplayedSeq.load(std::memory_order_relaxed) > seq) { return 0; }	// fast path
	uint64_t t0 = mvkGetRuntimeNanoseconds();
	std::unique_lock<std::mutex> lock(_vendHoldLock);
	bool ok = _vendHoldCV.wait_for(lock, std::chrono::nanoseconds(mvkVendHoldTimeoutNs()), [&] {
		return _vendHoldDying || _vendHoldDisplayedSeq.load(std::memory_order_relaxed) > seq;
	});
	*waitedNs = mvkGetRuntimeNanoseconds() - t0;
	if (_vendHoldDying) { return 3; }
	return ok ? 1 : 2;
}

void MVKSwapchain::retireVendHold() {
	{ std::lock_guard<std::mutex> lock(_vendHoldLock); _vendHoldDying = true; }
	_vendHoldCV.notify_all();
}

// Configures the colorspace, clears any stale EDR metadata, and sets the EDR flag on the CAMetalLayer.
void MVKSwapchain::initCAMetalLayerColorSpace(CAMetalLayer* mtlLayer, CFStringRef csName, bool wantsEDR) {
#if MVK_ENABLE_TEST_KNOBS
	if (!mvkHDRTestKeepStaleMetadata()) {
		[mtlLayer clearEDRMetadataMVK];
	}
#else
	[mtlLayer clearEDRMetadataMVK];
#endif
	if (csName) {
		mtlLayer.colorspaceNameMVK = csName;
	} else {
		mtlLayer.colorspace = nil;
	}
	mtlLayer.wantsExtendedDynamicRangeContentMVK = wantsEDR ? YES : NO;
}

// Initializes the CAMetalLayer underlying the surface of this swapchain.
void MVKSwapchain::initCAMetalLayer(const VkSwapchainCreateInfoKHR* pCreateInfo,
									VkSwapchainPresentScalingCreateInfoKHR* pScalingInfo,
									uint32_t imgCnt) {

	MVKRetainedCAMetalLayer layerGuard(_surface->retainCAMetalLayer());
	CAMetalLayer* mtlLayer = layerGuard.get();
	if ( !mtlLayer || getIsSurfaceLost() ) { return; }

	// Validate the requested color space before mutating any CAMetalLayer property
	// (including EDRMetadata), so a rejected swapchain leaves the live layer intact.
	CFStringRef csName = nullptr;
	bool wantsEDR = false;
	if (!mvkGetColorSpaceConfig(_imageColorSpace, csName, wantsEDR)) {
		setConfigurationResult(reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "vkCreateSwapchainKHR(): Metal does not support VkColorSpaceKHR value %d.", _imageColorSpace));
		return;
	}

	VkExtent2D prevSurfaceExtent = _surface->getExtent();
	auto* oldSwapchain = (MVKSwapchain*)pCreateInfo->oldSwapchain;

	// Because of a regression in Metal, the most recent one or two presentations may not
	// complete and call back. Changing the CAMetalLayer drawableSize will force any incomplete
	// presentations on the oldSwapchain to complete and call back, but if the drawableSize
	// is not changing from the previous, we need to force those completions before resetting
	// the layer to the same size on the replacement swapchain.
	if (oldSwapchain && mvkVkExtent2DsAreEqual(pCreateInfo->imageExtent, prevSurfaceExtent)) {
		oldSwapchain->forceUnpresentedImageCompletion();
	}

	auto minMagFilter = getMVKConfig().swapchainMinMagFilterUseNearest ? kCAFilterNearest : kCAFilterLinear;
	mtlLayer.drawableSize = mvkCGSizeFromVkExtent2D(_imageExtent);
	mtlLayer.device = getMTLDevice();
	mtlLayer.pixelFormat = getPixelFormats()->getMTLPixelFormat(pCreateInfo->imageFormat);
	// A 2-image swapchain that can present IMMEDIATE gets a third layer drawable —
	// with a 2-deep pool, strict present's latch-at-completion blocks nextDrawable
	// on the previous frame's replacement on glass and the frame loop serializes
	// (high-load VSYNC-off at 10-12 fps, profiling). VkImage count is unchanged; FIFO-only
	// swapchains keep pool == imageCount (acquire throttling there is app-visible
	// pacing). Rationale + measurements: MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK.
	bool immediateReachable = (pCreateInfo->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR);
	for (auto pm : _compatiblePresentModes) {
		if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) { immediateReachable = true; }
	}
	bool drawableSlack = (getMVKConfig().immediateDrawableSlack && imgCnt == 2 && immediateReachable);
	NSUInteger maxDrwCnt = drawableSlack ? 3 : imgCnt;
	// Applied AFTER the slack promotion, deliberately: an armed leg caps a slack-promoted
	// pool too, so the arm is "pool depth 2" and not "pool depth 2 unless something else
	// raised it". clamp= reports the KNOB's state, not whether this chain moved — a chain
	// that was already 2 deep reads clamp=1 maxdrw=2, which is what makes the record a
	// delivery proof rather than an inference from the depth.
	bool poolClampArmed = mvkClampMaxDrawables();
	if (poolClampArmed && maxDrwCnt > 2) { maxDrwCnt = 2; }
	mtlLayer.maximumDrawableCount = maxDrwCnt;
	mtlLayer.displaySyncEnabledMVK = (pCreateInfo->presentMode != VK_PRESENT_MODE_IMMEDIATE_KHR);

	// Q record: swapchain-creation provenance on the presentation diagnostic log.
	// Records pool configuration fields for display diagnostics
	// archaeology to recover the same facts.
	if (const char* obsPath = getenv("MVK_PRESENT_OBS_FILE"); obsPath && *obsPath) {
		// hold= is vend-hold's entire delivery proof: it reports the KNOB's armed
		// state, so a diagnostic run whose Q says hold=0 is invalid rather than null. Appended
		// after clamp= so existing parsers keep working (parsers read
		// Q fields by name; the strict-present test sscanfs a prefix then strstr's the rest).
		// The field keeps its name across profiling; the profiling dylib is superseded.
		// late= (profiling) follows the same rule and is appended last for the same
		// reason. ⚠ It proves only that the KNOB is armed — the registration actually
		// having MOVED is proven by PT's pt−P.t, not by this field. It reports the
		// RAW config value, not the effective one: late requires strict, so under
		// MVK_CONFIG_PRESENT_STRICT=0 this still reads 1 while the legacy path runs
		// and emits no PT at all.
		mvkAppendPresentObsFmt(obsPath,
							   "Q sc=%p mode=%d imgs=%u maxdrw=%lu slack=%d clamp=%d hold=%d late=%d\n",
							   (void*)this, (int)pCreateInfo->presentMode, imgCnt,
							   (unsigned long)maxDrwCnt, drawableSlack ? 1 : 0,
							   poolClampArmed ? 1 : 0, mvkVendHoldEnabled() ? 1 : 0,
							   getMVKConfig().presentLate ? 1 : 0);
		// L snapshot beside every Q: the layer tree as it stands at swapchain
		// creation (no-op unless MVK_PRESENT_OBS_LAYERTREE=1).
		mvkPresentObsLayerTreeSnapshot(mtlLayer, this, obsPath);
		// T watch on the layer + its chain (no-op unless MVK_PRESENT_OBS_TRANSACTIONS=1).
		mvkPresentObsTransactionsWatch(mtlLayer, obsPath);
	}
	mtlLayer.minificationFilter = minMagFilter;
	mtlLayer.magnificationFilter = minMagFilter;
	mtlLayer.contentsGravity = getCALayerContentsGravity(pScalingInfo);
	mtlLayer.framebufferOnly = !mvkIsAnyFlagEnabled(pCreateInfo->imageUsage, (VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
																			  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
																			  VK_IMAGE_USAGE_SAMPLED_BIT |
																			  VK_IMAGE_USAGE_STORAGE_BIT)) &&
								!mvkAreAllFlagsEnabled(pCreateInfo->flags, VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR);

	if (pCreateInfo->compositeAlpha != VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
		mtlLayer.opaque = pCreateInfo->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	}

	initCAMetalLayerColorSpace(mtlLayer, csName, wantsEDR);

#if MVK_MACOS && !MVK_MACCAT
	if (isExtendedOrHDRColorSpace(_imageColorSpace)) {
		if (NSThread.isMainThread) {
			_surface->refreshPotentialEDRHeadroomOnMainThread();
		} else {
			// Preserve any existing window-resolved headroom while scheduling an
			// unthrottled background refresh for the recreated swapchain.
			_surface->schedulePotentialEDRRefresh(true);
		}
	}
#endif

	// TODO: set additional CAMetalLayer properties before extracting drawables:
	//	- presentsWithTransaction
	//	- drawsAsynchronously

	// Snapshot the layer's natural size this swapchain was born with; hasOptimalSurface()
	// reports suboptimal only when the natural size MOVES off this snapshot (see the doc
	// there). Taken last so it reflects the fully configured layer.
	_createdNaturalExtent = _surface->getNaturalExtent();
}

// Initializes the array of images used for the surface of this swapchain.
// The CAMetalLayer should already be initialized when this is called.
void MVKSwapchain::initSurfaceImages(const VkSwapchainCreateInfoKHR* pCreateInfo, uint32_t imgCnt) {

    if ( _device->getConfigurationResult() != VK_SUCCESS ) { return; }
    if ( !wasConfigurationSuccessful() ) { return; }
    if ( getIsSurfaceLost() ) { return; }

	VkImageFormatListCreateInfo fmtListInfo;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: {
				fmtListInfo = *(VkImageFormatListCreateInfo*)next;
				fmtListInfo.pNext = VK_NULL_HANDLE;		// Terminate the new chain
				break;
			}
			default:
				break;
		}
	}

    VkExtent2D imgExtent = pCreateInfo->imageExtent;
    VkImageCreateInfo imgInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = VK_NULL_HANDLE,
		.flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = pCreateInfo->imageFormat,
        .extent = mvkVkExtent3DFromVkExtent2D(imgExtent),
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = pCreateInfo->imageUsage,
    };

	if (mvkAreAllFlagsEnabled(pCreateInfo->flags, VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)) {
		mvkEnableFlags(imgInfo.flags, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
		imgInfo.pNext = &fmtListInfo;
	}
	if (mvkAreAllFlagsEnabled(pCreateInfo->flags, VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR)) {
		// We don't really support this, but set the flag anyway.
		mvkEnableFlags(imgInfo.flags, VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT);
	}

	// The VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_KHR flag is ignored, because
	// swapchain image memory allocation is provided by a MTLDrawable, which is retrieved
	// lazily, and hence is already deferred (or as deferred as we can make it).

	for (uint32_t imgIdx = 0; imgIdx < imgCnt; imgIdx++) {
		_presentableImages.push_back(_device->createPresentableSwapchainImage(&imgInfo, this, imgIdx, nullptr));
	}

	MVKRetainedCAMetalLayer layerGuard(_surface->retainCAMetalLayer());
	CAMetalLayer* mtlLayer = layerGuard.get();
	if (mtlLayer) {
		NSString* screenName = @"Main Screen";
#if MVK_MACOS && !MVK_MACCAT
		// To prevent deadlocks, avoid dispatching screenMVK to the main thread at the cost of a less informative log.
		if (NSThread.isMainThread) {
			auto* screen = mtlLayer.screenMVK;
			screenName = screen.localizedName;
		}
#endif
		MVKLogInfo("Created %d swapchain images with size (%d, %d) and contents scale %.1f in layer %s (%p) on screen %s.",
				   imgCnt, imgExtent.width, imgExtent.height, mtlLayer.contentsScale, mtlLayer.name.UTF8String, mtlLayer, screenName.UTF8String);
	} else {
		MVKLogInfo("Created %d swapchain images with size (%d, %d) on headless surface.", imgCnt, imgExtent.width, imgExtent.height);
	}
}

MVKPresentableSwapchainImage* MVKSwapchain::tryRetainPresentableImage(uint32_t index) {
	std::lock_guard<std::mutex> lock(_presentableImagesLock);
	if (index >= _presentableImages.size()) { return nullptr; }
	MVKPresentableSwapchainImage* img = _presentableImages[index];
	if (!img) { return nullptr; }
	img->retain();
	return img;
}

CAMetalLayer* MVKSwapchain::tryRetainCAMetalLayerForColdVend(uint32_t& outAttemptCnt) {
	outAttemptCnt = 0u;
	std::lock_guard<std::mutex> lock(_presentableImagesLock);
	if (_presentableImages.empty() || !_surface) { return nil; }
	outAttemptCnt = (uint32_t)_presentableImages.size();
	return _surface->retainCAMetalLayer();
}

void MVKSwapchain::destroy() {
	// Vend-hold: wake every waiter and refuse further waits, before the images go. A
	// render thread parked on this swapchain's CV must not outlive it — the
	// ensuring safe vend-hold toggling without crashing.
	if (mvkVendHoldEnabled()) { retireVendHold(); }

	// Drain any queued asynchronous vkQueuePresentKHR work on MVKQueue::_execQueue before
	// tearing down swapchain images and swapchain state.
	_device->waitAllQueueExecQueuesIdle();

	// If this swapchain was not replaced by a new swapchain, remove this swapchain
	// from the surface, and force any outstanding presentations to complete.
	if (_surface->clearActiveSwapchainIf(this)) {
		forceUnpresentedImageCompletion();
	}
	MVKSmallVector<MVKPresentableSwapchainImage*, kMVKMaxSwapchainImageCount> imagesToDestroy;
	{
		std::lock_guard<std::mutex> lock(_presentableImagesLock);
		imagesToDestroy.swap(_presentableImages);
	}
	for (auto& img : imagesToDestroy) { _device->destroyPresentableSwapchainImage(img, NULL); }
	MVKVulkanAPIDeviceObject::destroy();
}

MVKSwapchain::~MVKSwapchain() {
    if (_licenseWatermark) { _licenseWatermark->destroy(); }
}

