/*
 * MVKSurface.h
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

#include "MVKVulkanAPIObject.h"
#include "MVKFoundation.h"
#include <atomic>
#include <memory>
#include <mutex>

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

class MVKInstance;
class MVKSwapchain;

@class MVKBlockObserver;

#if MVK_MACOS && !MVK_MACCAT
/**
 * Detachable per-surface cache of the display's maximum potential EDR headroom.
 * Held by shared ownership so main-queue refresh blocks never capture CAMetalLayer* directly;
 * detachLayer() drops the layer reference immediately when the surface loses or releases its layer.
 */
struct MVKSurfaceEDRCache {
	std::mutex layerLock;
	CAMetalLayer* layer MVK_GUARDED_BY(layerLock) = nil;
	std::atomic<float> potentialEDR{0.0f};
	std::atomic<uint64_t> lastRefreshNs{0};
	std::atomic<bool> refreshInFlight{false};

	void attachLayer(CAMetalLayer* mtlLayer) MVK_EXCLUDES(layerLock);
	void detachLayer() MVK_EXCLUDES(layerLock);
	CAMetalLayer* retainLayer() MVK_EXCLUDES(layerLock);
	~MVKSurfaceEDRCache() MVK_EXCLUDES(layerLock);
};
#endif


#pragma mark MVKSurface

/** Represents a Vulkan WSI surface. */
class MVKSurface : public MVKVulkanAPIObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SURFACE_KHR; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SURFACE_KHR_EXT; }

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _mvkInstance; }

    /** Returns the CAMetalLayer underlying this surface. */
	CAMetalLayer* getCAMetalLayer();

	/** Atomically retains and returns the CAMetalLayer underlying this surface, or nil if headless or lost. */
	CAMetalLayer* retainCAMetalLayer() MVK_EXCLUDES(_layerLock);

	/** Returns the extent of this surface. */
	VkExtent2D getExtent();

	/** Returns the extent for which the underlying CAMetalLayer will not need to be scaled when composited. */
	VkExtent2D getNaturalExtent();

	/** Returns whether this surface is headless. */
	bool isHeadless() { return !_mtlCAMetalLayer && wasConfigurationSuccessful(); }

#if MVK_MACOS && !MVK_MACCAT
	/**
	 * Returns the maximum potential EDR headroom for this surface's display, or 0.0f if not yet
	 * known. Queries directly when called on the main thread; otherwise returns the cached
	 * window-resolved value (or conservative system minimum) and schedules a throttled async refresh.
	 */
	float getPotentialEDRHeadroom() MVK_EXCLUDES(_layerLock);

	/** Refreshes the cached display EDR headroom synchronously on the main thread. */
	void refreshPotentialEDRHeadroomOnMainThread() MVK_EXCLUDES(_layerLock);

	/** Schedules a throttled, globally capped async main-queue EDR headroom refresh. */
	void schedulePotentialEDRRefresh(bool force);
#endif

#pragma mark Construction

	MVKSurface(MVKInstance* mvkInstance,
			   const VkMetalSurfaceCreateInfoEXT* pCreateInfo,
			   const VkAllocationCallbacks* pAllocator);

	MVKSurface(MVKInstance* mvkInstance,
			   const VkHeadlessSurfaceCreateInfoEXT* pCreateInfo,
			   const VkAllocationCallbacks* pAllocator);

	MVKSurface(MVKInstance* mvkInstance,
			   const Vk_PLATFORM_SurfaceCreateInfoMVK* pCreateInfo,
			   const VkAllocationCallbacks* pAllocator);

	~MVKSurface() override;

protected:
	friend class MVKSwapchain;

	void propagateDebugName() override {}
	bool trySetActiveSwapchain(MVKSwapchain* expected, MVKSwapchain* next);
	bool clearActiveSwapchainIf(MVKSwapchain* expected);
	MVKSwapchain* getActiveSwapchain() const;
	void initLayer(CAMetalLayer* mtlLayer, const char* vkFuncName, bool isHeadless);
	void releaseLayer();

	std::mutex _layerLock;
	MVKInstance* _mvkInstance = nullptr;
	CAMetalLayer* _mtlCAMetalLayer = nil;
	MVKBlockObserver* _layerObserver = nil;
	std::atomic<MVKSwapchain*> _activeSwapchain{nullptr};
#if MVK_MACOS && !MVK_MACCAT
	const std::shared_ptr<MVKSurfaceEDRCache> _edrCache;
#endif
};

