/*
 * CAMetalLayer+MoltenVK.m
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
#include "CAMetalLayer+MoltenVK.h"
#include "MVKOSExtensions.h"

#if MVK_MACOS && !MVK_MACCAT
#	include <atomic>
#	include <AppKit/NSApplication.h>
#	include <AppKit/NSWindow.h>
#	include <AppKit/NSView.h>

static std::atomic<float> _mvkMinSystemPotentialEDR{0.0f};
static std::atomic<bool> _mvkMinSystemEDRSeedInFlight{false};

float mvkRefreshMinSystemPotentialEDROnMainThread() {
	if (!NSThread.isMainThread) { return _mvkMinSystemPotentialEDR.load(std::memory_order_acquire); }
	float minPot = 0.0f;
	@autoreleasepool {
		if (@available(macOS 10.15, *)) {
			NSArray<NSScreen*>* screens = NSScreen.screens;
			for (NSScreen* s in screens) {
				float p = (float)s.maximumPotentialExtendedDynamicRangeColorComponentValue;
				if (p > 0.0f && (minPot == 0.0f || p < minPot)) {
					minPot = p;
				}
			}
		}
	}
	if (!(minPot > 0.0f)) { minPot = 1.0f; }
	_mvkMinSystemPotentialEDR.store(minPot, std::memory_order_release);
	return minPot;
}

void mvkScheduleMinSystemPotentialEDRSeedAsync() {
	if (_mvkMinSystemPotentialEDR.load(std::memory_order_acquire) > 0.0f) { return; }
	bool expected = false;
	if (!_mvkMinSystemEDRSeedInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
		return;
	}
	dispatch_async(dispatch_get_main_queue(), ^{
		mvkRefreshMinSystemPotentialEDROnMainThread();
		_mvkMinSystemEDRSeedInFlight.store(false, std::memory_order_release);
	});
}

float mvkGetMinSystemPotentialEDRHeadroom() {
	return _mvkMinSystemPotentialEDR.load(std::memory_order_acquire);
}
#endif


@implementation CAMetalLayer (MoltenVK)

-(CGSize) naturalDrawableSizeMVK {
    CGSize drawSize = self.bounds.size;
    CGFloat scaleFactor = self.contentsScale;
    drawSize.width *= scaleFactor;
    drawSize.height *= scaleFactor;
    return drawSize;
}

-(BOOL) displaySyncEnabledMVK {
#if MVK_MACOS
    return self.displaySyncEnabled;
#endif
    return YES;
}

-(void) setDisplaySyncEnabledMVK: (BOOL) enabled {
#if MVK_MACOS
    self.displaySyncEnabled = enabled;
#endif
}

-(BOOL) wantsExtendedDynamicRangeContentMVK {
#if MVK_MACOS
    if (@available(macOS 10.11, macCatalyst 16.0, *)) {
        return self.wantsExtendedDynamicRangeContent;
    }
#endif
    return NO;
}

-(void) setWantsExtendedDynamicRangeContentMVK: (BOOL) edr {
#if MVK_MACOS
    if (@available(macOS 10.11, macCatalyst 16.0, *)) {
        self.wantsExtendedDynamicRangeContent = edr;
    }
#endif
}

-(void) clearEDRMetadataMVK {
#if !MVK_TVOS
    if (@available(macOS 10.15, iOS 16.0, macCatalyst 16.0, visionOS 1.0, *)) {
        if (self.EDRMetadata != nil) {
            self.EDRMetadata = nil;
        }
    }
#endif
}

-(CFStringRef) colorspaceNameMVK { return CGColorSpaceGetName(self.colorspace); }

-(void) setColorspaceNameMVK: (CFStringRef) name {
	CGColorSpaceRef csRef = CGColorSpaceCreateWithName(name);
	self.colorspace = csRef;
	CGColorSpaceRelease(csRef);
}

#if MVK_MACOS && !MVK_MACCAT
-(NSScreen*) screenMVK {
	__block NSScreen* screen;
	mvkDispatchToMainAndWait(^{ screen = self.privateScreenMVKImpl; });
	return screen;
}

// Search for the screen currently displaying the layer, and default to the main screen if it can't be found.
-(NSScreen*) privateScreenMVKImpl {
	// If this layer has a delegate that is an NSView, and the view is in a window, retrieve the screen from the window.
	if ([self.delegate isKindOfClass: NSView.class]) {
		NSWindow* window = ((NSView*)self.delegate).window;
		if (window) { return window.screen; }
	} else {
		// Otherwise we need to iterate through all the windows used by this app, and
		// check if the content view is using this layer or one of its ancestor layers.
		// If a match is found, retrieve the screen from the window. It is not sufficient
		// to first search for the top structural layer, because Core Animation may add
		// a superlayer to the CAMetalLayer, independent of the content view.
		for (NSWindow* window in NSApplication.sharedApplication.windows) {
			CALayer* windowContentLayer = window.contentView.layer;
			for (CALayer* layer = self; layer; layer = layer.superlayer) {
				if (layer == windowContentLayer) { return window.screen; }
			}
		}
	}
	return NSScreen.mainScreen;		// Default to main screen if not found
}

-(BOOL) hasAttachedNSViewWindowMVKOnMainThread {
	if (!NSThread.isMainThread) { return NO; }
	BOOL attached = NO;
	@autoreleasepool {
		for (CALayer* l = self; l; l = l.superlayer) {
			id del = l.delegate;
			if (del && [del isKindOfClass: NSView.class]) {
				if (((NSView*)del).window != nil) {
					attached = YES;
					break;
				}
			}
		}
	}
	return attached;
}

-(MVKLayerEDRInfo) potentialEDRHeadroomMVKOnMainThread {
	if (!NSThread.isMainThread) { return { 0.0f, false }; }
	MVKLayerEDRInfo info = { 0.0f, false };
	@autoreleasepool {
		NSScreen* screen = nil;
		for (CALayer* l = self; l; l = l.superlayer) {
			id del = l.delegate;
			if (del && [del isKindOfClass: NSView.class]) {
				NSWindow* win = ((NSView*)del).window;
				if (win && win.screen) {
					screen = win.screen;
					break;
				}
			}
		}
		if (!screen && NSApp != nil) {
			for (NSWindow* window in NSApp.windows) {
				CALayer* windowContentLayer = window.contentView.layer;
				if (!windowContentLayer) { continue; }
				for (CALayer* layer = self; layer; layer = layer.superlayer) {
					if (layer == windowContentLayer) {
						screen = window.screen;
						break;
					}
				}
				if (screen) { break; }
			}
		}
		if (screen) {
			float pot = 1.0f;
			if (@available(macOS 10.15, *)) {
				pot = (float)screen.maximumPotentialExtendedDynamicRangeColorComponentValue;
			}
			if (!(pot > 0.0f)) { pot = 1.0f; }
			info = { pot, true };
		} else {
			info = { mvkRefreshMinSystemPotentialEDROnMainThread(), false };
		}
	}
	return info;
}
#elif !MVK_VISIONOS
-(UIScreen*) screenMVK {
	return UIScreen.mainScreen;
}
#endif

@end
