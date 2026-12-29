/*
 * MVKSurface.mm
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
#include "MVKInstance.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "mvk_datatypes.hpp"

#import "CAMetalLayer+MoltenVK.h"
#import "MVKBlockObserver.h"

#ifdef VK_USE_PLATFORM_IOS_MVK
#	define PLATFORM_VIEW_CLASS	UIView
#	import <UIKit/UIView.h>
#endif

#ifdef VK_USE_PLATFORM_MACOS_MVK
#	define PLATFORM_VIEW_CLASS	NSView
#	import <AppKit/NSView.h>
#endif

#if MVK_MACOS && !MVK_MACCAT
#	import <AppKit/NSApplication.h>
#endif


// We need to double-dereference the name to first convert to the platform symbol, then to a string.
#define STR_PLATFORM(NAME) #NAME
#define STR(NAME) STR_PLATFORM(NAME)

// As defined in the Vulkan spec, represents an undefined extent.
// Spec is currently somewhat ambiguous about whether an undefined surface extent should be updated
// once a swapchain is attached, but consensus amoung the spec authors is that it should not.
static constexpr VkExtent2D kMVKUndefinedExtent = {0xFFFFFFFF, 0xFFFFFFFF};

#if MVK_MACOS && !MVK_MACCAT
static constexpr uint32_t kMVKMaxPendingSurfaceEDRRefreshes = 8;
static constexpr uint64_t kMVKSurfaceEDRRefreshThrottleNs = 500000000ULL;
static std::atomic<uint32_t> _mvkPendingSurfaceEDRRefreshes{0};

void MVKSurfaceEDRCache::attachLayer(CAMetalLayer* mtlLayer) {
	CAMetalLayer* retained = [mtlLayer retain];
	CAMetalLayer* oldLayer = nil;
	{
		std::lock_guard<std::mutex> lock(layerLock);
		oldLayer = layer;
		layer = retained;
	}
	if (oldLayer) {
		@autoreleasepool { [oldLayer release]; }
	}
}

void MVKSurfaceEDRCache::detachLayer() {
	CAMetalLayer* oldLayer = nil;
	{
		std::lock_guard<std::mutex> lock(layerLock);
		oldLayer = layer;
		layer = nil;
	}
	if (oldLayer) {
		@autoreleasepool { [oldLayer release]; }
	}
}

CAMetalLayer* MVKSurfaceEDRCache::retainLayer() {
	std::lock_guard<std::mutex> lock(layerLock);
	return [layer retain];
}

MVKSurfaceEDRCache::~MVKSurfaceEDRCache() {
	detachLayer();
}
#endif


#pragma mark MVKSurface

CAMetalLayer* MVKSurface::getCAMetalLayer() {
	std::lock_guard<std::mutex> lock(_layerLock);
	return _mtlCAMetalLayer;
}

CAMetalLayer* MVKSurface::retainCAMetalLayer() {
	std::lock_guard<std::mutex> lock(_layerLock);
	return [_mtlCAMetalLayer retain];
}

VkExtent2D MVKSurface::getExtent() {
	return _mtlCAMetalLayer ? mvkVkExtent2DFromCGSize(_mtlCAMetalLayer.drawableSize) : kMVKUndefinedExtent;
}

VkExtent2D MVKSurface::getNaturalExtent() {
	return _mtlCAMetalLayer ? mvkVkExtent2DFromCGSize(_mtlCAMetalLayer.naturalDrawableSizeMVK) : kMVKUndefinedExtent;
}

bool MVKSurface::trySetActiveSwapchain(MVKSwapchain* expected, MVKSwapchain* next) {
	return _activeSwapchain.compare_exchange_strong(expected, next, std::memory_order_acq_rel, std::memory_order_acquire);
}

bool MVKSurface::clearActiveSwapchainIf(MVKSwapchain* expected) {
	return _activeSwapchain.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel, std::memory_order_acquire);
}

MVKSwapchain* MVKSurface::getActiveSwapchain() const {
	return _activeSwapchain.load(std::memory_order_acquire);
}

#if MVK_MACOS && !MVK_MACCAT
float MVKSurface::getPotentialEDRHeadroom() {
	if (!_edrCache) { return 0.0f; }
	if (NSThread.isMainThread) {
		CAMetalLayer* mtlLayer = retainCAMetalLayer();
		if (!mtlLayer) { return 0.0f; }
		MVKLayerEDRInfo info = [mtlLayer potentialEDRHeadroomMVKOnMainThread];
		if (info.resolvedWindowScreen && info.potentialEDR > 0.0f) {
			_edrCache->potentialEDR.store(info.potentialEDR, std::memory_order_release);
		}
		@autoreleasepool { [mtlLayer release]; }
		return info.potentialEDR;
	}
	schedulePotentialEDRRefresh(false);
	float pot = _edrCache->potentialEDR.load(std::memory_order_acquire);
	return (pot > 0.0f) ? pot : mvkGetMinSystemPotentialEDRHeadroom();
}

void MVKSurface::refreshPotentialEDRHeadroomOnMainThread() {
	if (!NSThread.isMainThread || !_edrCache) { return; }
	CAMetalLayer* mtlLayer = retainCAMetalLayer();
	bool refreshedSystemMin = false;
	if (mtlLayer) {
		MVKLayerEDRInfo info = [mtlLayer potentialEDRHeadroomMVKOnMainThread];
		if (info.resolvedWindowScreen && info.potentialEDR > 0.0f) {
			_edrCache->potentialEDR.store(info.potentialEDR, std::memory_order_release);
		} else {
			refreshedSystemMin = true;
		}
		@autoreleasepool { [mtlLayer release]; }
	}
	if (!refreshedSystemMin) {
		mvkRefreshMinSystemPotentialEDROnMainThread();
	}
	_edrCache->lastRefreshNs.store(mvkGetRuntimeNanoseconds(), std::memory_order_release);
}

void MVKSurface::schedulePotentialEDRRefresh(bool force) {
	if (!_edrCache) { return; }
	uint64_t lastNs = _edrCache->lastRefreshNs.load(std::memory_order_acquire);
	if (!force && lastNs != 0) {
		uint64_t nowNs = mvkGetRuntimeNanoseconds();
		if (nowNs >= lastNs && (nowNs - lastNs) < kMVKSurfaceEDRRefreshThrottleNs) {
			return;
		}
	}
	bool expected = false;
	if (!_edrCache->refreshInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
		return;
	}
	uint32_t pending = _mvkPendingSurfaceEDRRefreshes.load(std::memory_order_acquire);
	while (true) {
		if (pending >= kMVKMaxPendingSurfaceEDRRefreshes) {
			_edrCache->refreshInFlight.store(false, std::memory_order_release);
			return;
		}
		if (_mvkPendingSurfaceEDRRefreshes.compare_exchange_weak(pending, pending + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
			break;
		}
	}
	std::shared_ptr<MVKSurfaceEDRCache> cache = _edrCache;
	dispatch_async(dispatch_get_main_queue(), ^{
		@autoreleasepool {
			bool refreshedSystemMin = false;
			CAMetalLayer* mtlLayer = cache->retainLayer();
			if (mtlLayer) {
				MVKLayerEDRInfo info = [mtlLayer potentialEDRHeadroomMVKOnMainThread];
				if (info.resolvedWindowScreen && info.potentialEDR > 0.0f) {
					cache->potentialEDR.store(info.potentialEDR, std::memory_order_release);
				} else {
					refreshedSystemMin = true;
				}
				[mtlLayer release];
			}
			if (!refreshedSystemMin) {
				mvkRefreshMinSystemPotentialEDROnMainThread();
			}
		}
		cache->lastRefreshNs.store(mvkGetRuntimeNanoseconds(), std::memory_order_release);
		cache->refreshInFlight.store(false, std::memory_order_release);
		_mvkPendingSurfaceEDRRefreshes.fetch_sub(1, std::memory_order_release);
	});
}
#endif

MVKSurface::MVKSurface(MVKInstance* mvkInstance,
					   const VkMetalSurfaceCreateInfoEXT* pCreateInfo,
					   const VkAllocationCallbacks* pAllocator)
	: _mvkInstance(mvkInstance)
#if MVK_MACOS && !MVK_MACCAT
	, _edrCache(std::make_shared<MVKSurfaceEDRCache>())
#endif
{
	initLayer((CAMetalLayer*)pCreateInfo->pLayer, "vkCreateMetalSurfaceEXT", false);
}

MVKSurface::MVKSurface(MVKInstance* mvkInstance,
					   const VkHeadlessSurfaceCreateInfoEXT* pCreateInfo,
					   const VkAllocationCallbacks* pAllocator)
	: _mvkInstance(mvkInstance)
#if MVK_MACOS && !MVK_MACCAT
	, _edrCache(std::make_shared<MVKSurfaceEDRCache>())
#endif
{
	initLayer(nil, "vkCreateHeadlessSurfaceEXT", true);
}

// pCreateInfo->pView can be either a CAMetalLayer or a view (NSView/UIView).
MVKSurface::MVKSurface(MVKInstance* mvkInstance,
					   const Vk_PLATFORM_SurfaceCreateInfoMVK* pCreateInfo,
					   const VkAllocationCallbacks* pAllocator)
	: _mvkInstance(mvkInstance)
#if MVK_MACOS && !MVK_MACCAT
	, _edrCache(std::make_shared<MVKSurfaceEDRCache>())
#endif
{
	MVKLogWarn("%s() is deprecated. Use vkCreateMetalSurfaceEXT() from the VK_EXT_metal_surface extension.", STR(vkCreate_PLATFORM_SurfaceMVK));

	// Get the platform object contained in pView
	// If it's a view (NSView/UIView), extract the layer, otherwise assume it's already a CAMetalLayer.
	id<NSObject> obj = (id<NSObject>)pCreateInfo->pView;
	if ([obj isKindOfClass: [PLATFORM_VIEW_CLASS class]]) {
		__block id<NSObject> layer;
		mvkDispatchToMainAndWait(^{ layer = ((PLATFORM_VIEW_CLASS*)obj).layer; });
		obj = layer;
	}

	// Confirm that we were provided with a CAMetalLayer
	initLayer([obj isKindOfClass: CAMetalLayer.class] ? (CAMetalLayer*)obj : nil, STR(vkCreate_PLATFORM_SurfaceMVK), false);
}

void MVKSurface::initLayer(CAMetalLayer* mtlLayer, const char* vkFuncName, bool isHeadless) {

	_mtlCAMetalLayer = [mtlLayer retain];	// retained
	if ( !_mtlCAMetalLayer && !isHeadless ) { setConfigurationResult(reportError(VK_ERROR_SURFACE_LOST_KHR, "%s(): On-screen rendering requires a layer of type CAMetalLayer.", vkFuncName)); }

#if MVK_MACOS && !MVK_MACCAT
	_edrCache->attachLayer(_mtlCAMetalLayer);
	if (_mtlCAMetalLayer) {
		if (NSThread.isMainThread) {
			if (NSApp != nil || [_mtlCAMetalLayer hasAttachedNSViewWindowMVKOnMainThread]) {
				MVKLayerEDRInfo info = [_mtlCAMetalLayer potentialEDRHeadroomMVKOnMainThread];
				if (info.resolvedWindowScreen && info.potentialEDR > 0.0f) {
					_edrCache->potentialEDR.store(info.potentialEDR, std::memory_order_release);
					_edrCache->lastRefreshNs.store(mvkGetRuntimeNanoseconds(), std::memory_order_release);
				}
			}
		} else {
			schedulePotentialEDRRefresh(false);
		}
	}
#endif

	// Sometimes, the owning view can replace its CAMetalLayer.
	// When that happens, the app needs to recreate the surface.
	if ([_mtlCAMetalLayer.delegate isKindOfClass: [PLATFORM_VIEW_CLASS class]]) {
		_layerObserver = [MVKBlockObserver observerWithBlock: ^(NSString* path, id, NSDictionary*, void*) {
			if ([path isEqualToString: @"layer"]) { this->releaseLayer(); }
		} forObject: _mtlCAMetalLayer.delegate atKeyPath: @"layer"];
	}
}

void MVKSurface::releaseLayer() {
	CAMetalLayer* oldLayer = nil;
	MVKBlockObserver* oldObserver = nil;
	{
		std::lock_guard<std::mutex> lock(_layerLock);
		setConfigurationResult(VK_ERROR_SURFACE_LOST_KHR);
		oldLayer = _mtlCAMetalLayer;
		_mtlCAMetalLayer = nil;
		oldObserver = _layerObserver;
		_layerObserver = nil;
	}
#if MVK_MACOS && !MVK_MACCAT
	_edrCache->detachLayer();
#endif
	@autoreleasepool {
		[oldObserver release];
		[oldLayer release];
	}
}

MVKSurface::~MVKSurface() {
	releaseLayer();
}

