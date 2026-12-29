/*
 * CAMetalLayer+MoltenVK.h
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

#include "MVKCommonEnvironment.h"
#include <stdbool.h>

#import <QuartzCore/QuartzCore.h>

#if MVK_MACOS && !MVK_MACCAT
#	include <AppKit/NSScreen.h>

/** Potential EDR headroom reported for a CAMetalLayer and whether a window screen was resolved. */
typedef struct MVKLayerEDRInfo {
	float potentialEDR;
	bool resolvedWindowScreen;
} MVKLayerEDRInfo;
#elif !MVK_VISIONOS
#	include <UIKit/UIScreen.h>
#endif

/** Extensions to CAMetalLayer to support MoltenVK. */
@interface CAMetalLayer (MoltenVK)

/**
 * Returns the natural drawable size for this layer.
 *
 * The natural drawable size is the size of the bounds
 * property multiplied by the contentsScale property.
 */
@property(nonatomic, readonly) CGSize naturalDrawableSizeMVK;

/**
 * Replacement for the displaySyncEnabled property.
 *
 * This property allows support under all OS versions. Delegates to the displaySyncEnabled
 * property if it is available. otherwise, returns YES when read and does nothing when set.
 */
@property(nonatomic, readwrite) BOOL displaySyncEnabledMVK;

/**
 * Replacement for the wantsExtendedDynamicRangeContent property.
 *
 * This property allows support under all OS versions. Delegates to the wantsExtendedDynamicRangeContent
 * property if it is available. Otherwise, returns NO when read and does nothing when set.
 */
@property(nonatomic, readwrite) BOOL wantsExtendedDynamicRangeContentMVK;

/**
 * The name of the CGColorSpaceRef in the colorspace property of this layer.
 *
 * Reading this property returns the name of the CGColorSpaceRef in the colorspace property.
 * Setting this property sets the value in the colorspace property to a CGColorSpaceRef
 * with that name, creating and releasing the CGColorSpaceRef object itself as needed.
 */
@property(nonatomic, readwrite) CFStringRef colorspaceNameMVK;

/**
 * Clears any attached EDR metadata on this layer if supported by the OS and currently non-nil.
 */
-(void) clearEDRMetadataMVK;

#if MVK_MACOS && !MVK_MACCAT
/** Returns the screen on which this layer is rendering. */
@property(nonatomic, readonly) NSScreen* screenMVK;

@property(nonatomic, readonly) NSScreen* privateScreenMVKImpl;

/**
 * Returns whether this layer or any ancestor layer is delegated by an NSView attached to an NSWindow.
 * Must be called on the main thread.
 */
-(BOOL) hasAttachedNSViewWindowMVKOnMainThread;

/**
 * Returns the maximum potential EDR headroom for this layer's display and whether a window screen
 * was resolved. Detached layers fall back to the conservative minimum across all screens with
 * resolvedWindowScreen == false. Must be called on the main thread.
 */
-(MVKLayerEDRInfo) potentialEDRHeadroomMVKOnMainThread;
#elif !MVK_VISIONOS
/** Returns the screen on which this layer is rendering. */
@property(nonatomic, readonly) UIScreen* screenMVK;
#endif

@end

#ifdef __cplusplus
#if MVK_MACOS && !MVK_MACCAT
/** Refreshes and returns the conservative minimum potential EDR headroom across all screens. Must be called on the main thread. */
float mvkRefreshMinSystemPotentialEDROnMainThread();

/** Schedules a non-blocking one-shot main-queue refresh of the minimum system potential EDR headroom. */
void mvkScheduleMinSystemPotentialEDRSeedAsync();

/** Returns the last observed conservative minimum potential EDR headroom across all screens, or 0.0f if not yet queried. */
float mvkGetMinSystemPotentialEDRHeadroom();
#endif
#endif
