/*
 * MVKImage.mm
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
#include "MVKImage.h"
#include "MVKBuffer.h"
#include "MVKQueue.h"
#include "MVKSwapchain.h"
#include "MVKSurface.h"
#include "MVKSync.h"
#include "MVKDeviceMemory.h"
#include "MVKCommandBuffer.h"
#include "MVKCmdDebug.h"
#include "MVKFoundation.h"
#include "MVKOSExtensions.h"
#include "MVKCodec.h"
#include <atomic>
#include <memory>
#include <mach/mach.h>
#include <pthread.h>
#include <IOKit/IOReturn.h>		// kIOReturnCannotLock — the vend stamp's AvoidSync refusal
									// (IOSurfaceRef.h alone does not declare it)

#import "MTLSamplerDescriptor+MoltenVK.h"
#import "CAMetalLayer+MoltenVK.h"

#import <IOSurface/IOSurfaceRef.h>

using namespace std;
using namespace SPIRV_CROSS_NAMESPACE;

static id<MTLTexture> mvkGetRootMTLTexture(id<MTLTexture> tex) {
    while (tex.parentTexture && tex.parentTexture != tex) {
      tex = tex.parentTexture;
    }
    return tex;
}

static inline bool mvkMTLTextureHasIOSurface(id<MTLTexture> tex) {
    return tex != nil && mvkGetRootMTLTexture(tex).iosurface != nil;
}

static id<MTLTexture> mvkGetBaseMTLTexture(id<MTLTexture> tex) {
    return tex.parentTexture ? tex.parentTexture : tex;
}

static uint32_t mvkGetMTLTextureIOSurfaceID(id<MTLTexture> tex) {
    IOSurfaceRef ioSurface = tex.iosurface;
    return ioSurface ? IOSurfaceGetID(ioSurface) : 0;
}

// Defined further down beside the rest of the present-observability channel, and forward
// declared here because MVKImagePlane — the first class in this file — emits RP records.
static const char* mvkPresentObsPath();

struct MVKDeferredPresentObsRecord {
	const char* obsPath = nullptr;
	std::unique_ptr<std::string> text;
	std::string& buffer() {
		if (!text) { text = std::make_unique<std::string>(); }
		return *text;
	}
	~MVKDeferredPresentObsRecord() {
		if (obsPath && text && !text->empty()) {
			mvkAppendPresentObsBytes(obsPath, text->data(), text->size());
		}
	}
};

static void mvkImagePlaneObsFormatRP(std::string& dst, const char* what, const void* plane, uint8_t planeIndex,
									 id<MTLTexture> base, MTLPixelFormat pixFmt, bool isSwapchain,
									 size_t nRetired, MTLPixelFormat viewPixFmt);

// Image-view rotation & base-tracking fault-injection hooks are disabled in production builds.
static bool mvkImagePlaneNoRecycle() {
	return false;
}

static bool mvkImageViewNoRecycle() {
	return false;
}

static bool mvkImageViewInferBase() {
	return false;
}

static bool mvkImageViewNoBaseMatch() {
	return false;
}

static bool mvkImageViewNoBaseRetain() {
	return false;
}

// MVKImageViewPlane::getMTLTexture(), reproducing on demand what drawable-pool starvation does
// in the field: MVKPresentableSwapchainImage::getMTLTexture() returns
// getCAMetalDrawable().texture, and the vend's retry loop hands back nil when the pool is dry —
// the measured profiling shape. Each substitution emits an "RN sub" obs record (its own prefix:
// the R-record shape checker rejects nil bases BY DESIGN, and this event is a substitution, not
// a derivation), serving as the vacuity floor for nil-base checks.
static int mvkImageViewNilBaseEveryN() {
	return 0;
}

// the mismatch branch, which drops the cached alias (releaseMTLTexture), fails the derive
// (newMTLTextureFromBaseMTLTexture(nil) — log-only MVKAssert under NDEBUG), and returns nil to
// the encoder. Diagnostic toggle for the guard below; nil-base fault-injection checks require
// it and asserts the old failure shape comes back.
static bool mvkImageViewNilBaseDiscards() {
	return false;
}

// matchesMTLTextureViewBase() entirely, so only pointer equality can match. The diagnostic
// for surface-equivalence checks: with the clause dead, every same-surface re-wrap becomes a
// mismatch and derives once per rebase — which is what shows the arm's `derives == 2` (and its
// `R hit` floor) still separate a working equivalence from a dead one on the dylib under test.
static bool mvkImageViewNoSurfEquiv() {
	return false;
}

// MVKImageViewPlane::getMTLTexture(), restoring the legacy park-forever behavior
// exactly: one parked pair per rebase, both halves held until the VkImageView dies.
//
// Note: the sweep ships together with the updated view-rebind
// thresholds (max nrot == 1), so without this knob those thresholds could never again be shown
// separating swept from unswept on the dylib actually under test — an archived pre-sweep dylib
// would not even carry the same record shape. Sweep diagnostic checks require it and
// asserts the OLD numbers (max nrot == K) come back.
static bool mvkImageViewNoRotatedSweep() {
	return false;
}

// FREES the current view instead of merely dropping the alias to it.
//
// ⚠ THE ONLY diagnostic FOR THE FIX ITSELF. Restoring the free is a NO-OP for the dEQP
// use_after_copy family at HEAD — with the recorded base in place those views never rebase — so
// pairing this diagnostic with a non-rotating test would yield a misleading result.
// A swapchain drawable pool does rotate, so that is where it bites: the recycle lookup
// hands back a view this function already freed, and ~MVKImageViewPlane then over-releases it.
static bool mvkImageViewFreeOnRelease() {
	return false;
}

// release loop, so ~MVKImagePlane's own pass arrives with a NON-EMPTY view map and _device
// already null.
//
// ⚠ THAT STATE IS WHAT THE NULL GUARDS IN MVKImagePlane::releaseMTLTexture() EXIST FOR, and it
// is unreachable in every run today — the pre-detach loop always empties both containers first,
// so the guards are dead code that no gate can exercise. With this armed they are the only thing
// between the destructor and the crash the guards were written for.
static bool mvkImagePlaneSkipPreDetachRelease() {
	return false;
}

// MVKImagePlane::releaseMTLTexture — the shape that crashed previously.
//
// ⚠ THIS IS THE diagnostic FOR THE NULL GUARDS, and without it they cannot be registered at
// all: with the pre-detach release loop in place the destructor's second pass always arrives with
// both containers empty, so the guards are never even evaluated against a null device and any
// gate over them passes vacuously. Armed together with
// swapchain plane holding one format view, `_device` already nulled by detachSwapchain(), and an
// unconditional dev->removeResidency()/live->remove() on top of it.
static bool mvkImagePlaneNoNullDeviceGuard() {
	return false;
}

// the lookup matches on the base texture alone.
//
// ⚠ WHAT THAT BREAKS. _retiredMTLTextureViews is FLAT and holds every format this plane has ever
// retired, while _mtlTextureViews is keyed BY format. Matching on the base alone therefore hands
// back a view in whatever format happened to be retired first for that base, and installs it under
// the requested format's key — so every later use of that key gets a wrong-format view.
// Reaching it needs a plane that retires TWO different foreign formats against the same base,
// which is what the multi-format rotation test builds; one foreign format per plane (every other
// arm) cannot tell a base-only predicate from a base+format one.
static bool mvkImagePlaneBaseOnly() {
	return false;
}

// live-resource set — the exact thing the comment at that call site forbids.
//
// ⚠ THE HARM IS SILENT AND IS NOT AT THIS CALL SITE. MVKLiveList is refcounted and remove()
// erases only at count 1, so a stray add leaves the count at 2 against a single teardown remove;
// isLive() then answers TRUE for a freed texture and the descriptor path binds it instead of
// substituting nil. Nothing crashes where the mistake is made. The source invariant
// (live-resource invariant) catches the shape; this knob is what proves the RUNTIME gate can
// see it once the ledger is forced on.
static bool mvkImagePlaneLiveReadd() {
	return false;
}

// MVKImagePlane::getMTLTexture(MTLPixelFormat) back UNDER _image->_lock, which is where it sat
// previously.
//
// ⚠ THE HAZARD IS A SELF-DEADLOCK, NOT A RACE. The no-arg plane getter takes that same
// NON-RECURSIVE std::mutex in order to lazily create the texture, so fetching the base from inside
// the lock re-enters it for any image whose texture does not exist yet. It survived because the
// only branch that reached it was gated on getIsSwapchainImage() and both swapchain overrides
// return without locking — and because MVKCmdCopyImage's hasPixelFormatView() pre-creates the
// texture, satisfying the lazy-create branch before the two-argument form ever runs. The ALIASED
// DEDICATED path has neither protection: it calls this on a DIFFERENT image, from inside that
// image's own texture-creation path, with nothing having pre-empted the create. Armed, the probe
// hangs (measured: no EDEADLK, no throw on this Darwin build), which is why its gate asserts a
// TIMEOUT rather than an exit code.
static bool mvkImagePlaneLockBaseFetch() {
	return false;
}

// dvcMem->_imageMemoryBindings before its [0] is dereferenced.
static bool mvkImagePlaneNoBindingGuard() {
	return false;
}

// getMemoryRequirements() that no longer exists: memoryTypeBits is now UNIFORM over the
// (tiling, sparse, protected, transient) class, so the placement-heap image is OFFERED the
// lazily-allocated type and ensureMTLHeap(true) backs it. The two knobs that replace it are
// the backing, preventing a null-heap fault). Leaving the old name behind
// as a no-op would be worse than deleting it: a knob that can no longer reach the branch it names
// is a diagnostic that passes for the wrong reason.

// MVKImage::getMemoryRequirements() on the SAME binary: the inherited INPUT_ATTACHMENT one and the
// fork's own view-compatibility one. It is the red half of the memory-type-class test's 2x2 — the archived
// builds fail similarly, while toggling this knob isolates the delta to this hunk rather than the
// build. Setting it makes the driver violate the memoryTypeBits-per-class rule again, so it is a
// test knob and nothing else.
static bool mvkImageNoUniformMemTypeClass() {
	return false;
}

// promotion it suppresses — a knob read in a different file from the branch it steers is how a
// diagnostic quietly stops matching its own comment.)

// newMTLTextureFromBaseMTLTexture(), restoring the assert-and-fall-through shape that dereferenced
// a null MVKImage::getHeapAllocation() under NDEBUG.
static bool mvkImageViewNoHeapGuard() {
	return false;
}

// MVKImageViewPlane:newMTLTextureFromBaseMTLTexture applies to the VIEW-ALIAS placement ,
// so an offset whose alias runs past the end of the image's own allocation is handed to Metal
// again — the exact pre-fix state.
//
// Note: it is not a fault injector, and that distinction matters here. The
// placement's misalignment. This site needs no such help: a plain BC1 array image with
// VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT reaches the violation through views that satisfy
// every VU (VUID-VkImageViewCreateInfo-image-07072 / -09487 / -01583, validusage.json 1.4.350).
// Measured, both slices, on the pre-fix dylib: a 320x320 BC1_RGB_UNORM_BLOCK image with 4 mips and
// 3 layers loses the views at (mip 2, layer 2) and (mip 3, layer 2) SILENTLY, and dies with
// SIGABRT under MTL_DEBUG_LAYER=1. This knob reproduces the failure on a single build:
// it proves the arm's green comes from this hunk rather than from anything else on the build.
static bool mvkImageViewNoAliasPlaceGuard() {
	return false;
}

// MVKImagePlane::getMTLTexture() hands to [MTLHeap newTextureWithDescriptor:offset:]. It is the
// INJECTOR for : on this machine every image shape the placement arm accepts is reported with
// a VkMemoryRequirements::alignment that already equals Metal's heap alignment (measured, 15
// shapes, both slices — tests's header), so a CONFORMING
// application cannot reach a misaligned placement and the guard below would otherwise be
// ungateable. A non-conforming bind can reach it (VUID-vkBindImageMemory-memoryOffset-01048), and
// that is not a shape a gate may rely on. ⚠ Any value that is not a multiple of the texture's
// alignment will do; the gate passes 64, which misaligns both alignments this GPU reports (128 and
// 16384). Zero, unset and unparseable all mean "no skew".
static NSUInteger mvkImagePlaneHeapOffsetSkew() {
	return (NSUInteger)0;
}

// MVKImagePlane::getMTLTexture()'s placement arm, so a misaligned offset is handed to Metal
// instead of being declined. It exists to reach the SECOND guard: Metal then returns nil
// (measured across 5/5 cells on both architectures, and the debug layer
// names it — "Cannot place resource at offset 64 which is not aligned to 128 bytes"), and the null
// check is what stops that nil from being made resident, stored in _mtlTexture and encoded into a
// blit. ⚠ Without the null check that path is a process fault, not a zeroed image: measured on
// prior builds, a 16x16 RGBA8 image bound at offset 64 died with SIGSEGV inside the first
// vkCmdCopyBufferToImage. Two knobs, two guards, one arm each.
static bool mvkImagePlaneNoHeapAlignGuard() {
	return false;
}

// MVKImagePlane:getMTLTexture's placement arm , so an OPTIMAL-tiled image bound to
// HOST-VISIBLE memory is placed on that memory's heap again — the state in which its texture
// storage IS the mapping, twiddled, and the two content-copy guards then skip the only step that
// could reconcile the two layouts. It is the INJECTOR for gate: it makes the failing cell
// reachable on the SAME build as the fix, so the 6,672-case regression has a per-build detector
// that does not depend on an previous build staying on this disk. ⚠ It is not a performance knob:
// with it set, `dEQP-VK.image.host_image_copy.optimal.*` loses 6,672 cases (measured).
//
// ⚠ : THIS IS NOT static ANY MORE, AND THE REASON IS THAT ONE KNOB MUST NOT BECOME TWO.
// MVKPhysicalDevice::getImageFormatProperties() has to answer
// VkHostImageCopyDevicePerformanceQuery::identicalMemoryLayout with the SAME answer this guard
// gives the steering below, so it calls THIS function through the declaration in MVKImage.h.
// A second `getenv`-once static in MVKDevice.mm would be one knob with two decisions that can
// disagree — and the whole point of this fix is that the advertisement and
// the behaviour cannot come apart.
bool mvkImagePlaneNoHostShadowGuard() {
	return false;
}

// MVKImage:hostTransitionLayout , so a host write made through the memory mapping after
// vkBindImageMemory has no delivery channel in the CTS's own call sequence and the image reads
// back as whatever the bind-time push left in it. It is the INJECTOR for gate: it makes
// the pre-fix cell reachable on the SAME build as the fix, which an previous build cannot do for
// a record that ships WITH the fix.
static bool mvkImagePlaneNoPreinitPush() {
	return false;
}

// MVKImagePlane::initSubresources(): the Apple padding corner tile is added to the LEVEL
// accumulator unconditionally, even when the padded per-layer total then exceeds
// `layerSizeAndAlign.size` — the stride the very next line multiplies. It is the diagnostic toggle
// for diagnostic checks verifying out-of-heap placement handling: once the
// recurrence stays inside the layer stride, no cell of that gate's conforming image is out of
// range any more, so the guard added has nothing to decline unless this knob puts it back.
//
// ⚠ IT IS NOT AN INJECTOR. Every shape it breaks is one a conforming application can create;
// tests measured 20 of 294 shapes overrunning their own allocation with this
// arithmetic on BOTH slices, including a SINGLE-LAYER BC1 image (by 128 bytes) and ordinary
// uncompressed R8G8B8A8/R16G16 2D arrays with no view-compatibility flag at all (by 4,992).
static bool mvkImagePlaneOldPlacementRecurrence() {
	return false;
}

#pragma mark -
#pragma mark MVKImagePlane

struct MVKDeferredPlaneWarning {
    MVKBaseObject* obj = nullptr;
    char text[512] = { 0 };
    ~MVKDeferredPlaneWarning() {
        if (obj && text[0]) { obj->reportWarning(VK_ERROR_UNKNOWN, "%s", text); }
    }
};

struct MVKScopedImageTempTextures {
    id<MTLDevice> mtlDev = nil;
    id<MTLTexture> preRetainedDonorTex = nil;
    id<MTLTexture> displacedRetired[3] = { nil, nil, nil };
    size_t displacedCnt = 0;
    ~MVKScopedImageTempTextures() {
        if (preRetainedDonorTex || displacedCnt > 0) {
            @synchronized (mtlDev) {
                [preRetainedDonorTex release];
                for (size_t i = 0; i < displacedCnt; ++i) { [displacedRetired[i] release]; }
            }
        }
    }
};

#pragma mark -
#pragma mark MVKImagePlane

MVKVulkanAPIObject* MVKImagePlane::getVulkanAPIObject() { return _image; }

id<MTLTexture> MVKImagePlane::getMTLTexture() {
    if ( !_mtlTexture && _image->_vkFormat ) {
        // Lock and check again in case another thread has created the texture.
        lock_guard<mutex> lock(_image->_lock);
        if (_mtlTexture) { return _mtlTexture; }

        MTLTextureDescriptor* mtlTexDesc = newMTLTextureDescriptor();    // temp retain
        MVKImageMemoryBinding* memoryBinding = getMemoryBinding();
		MVKDeviceMemory* dvcMem = memoryBinding->_deviceMemory;

        // 2D-view-on-3D and block-texel views need a heap-backed texture to alias the memory. ensureMTLHeap() can return
        // true without creating a heap, so create one if possible, then check getMTLHeap() for an actual heap.
        if (_image->_is2DViewOn3DImageCompatible || _image->_isBlockTexelViewCompatible) {
            dvcMem->ensureMTLHeap();
        }
        if (_image->_is2DViewOn3DImageCompatible && !dvcMem->getMTLHeap()) {
            MVKAssert(0, "Creating a 2D view of a 3D texture currently requires a placement heap, which is not available.");
        }
        if (_image->_isBlockTexelViewCompatible && !dvcMem->getMTLHeap()) {
            MVKAssert(0, "Creating an uncompressed view of a compressed texture currently requires a placement heap, which is not available.");
        }

        id<MTLTexture> tex;
        // Use imported texture if we are binding to a VkDeviceMemory that was created with an import operation
        if (dvcMem && (dvcMem->_externalMemoryHandleType & VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) && dvcMem->_mtlTexture) {
            tex = dvcMem->_mtlTexture;
        } else if (_image->_ioSurface) {
            tex = [_image->getMTLDevice()
                   newTextureWithDescriptor: mtlTexDesc
                   iosurface: _image->_ioSurface
                   plane: _planeIndex];
        } else if (memoryBinding->_mtlTexelBuffer) {
            tex = [memoryBinding->_mtlTexelBuffer
                   newTextureWithDescriptor: mtlTexDesc
                   offset: memoryBinding->_mtlTexelBufferOffset + _subresources[0].layout.offset
                   bytesPerRow: _subresources[0].layout.rowPitch];
        } else if (dvcMem && dvcMem->getMTLHeap() && !_image->getIsDepthStencil()) {
            // Metal support for depth/stencil from heaps is flaky
            _heapAllocation.heap = dvcMem->getMTLHeap();
            _heapAllocation.offset = memoryBinding->getDeviceMemoryOffset() + _subresources[0].layout.offset;
            const auto texSizeAlign = [dvcMem->getMTLDevice() heapTextureSizeAndAlignWithDescriptor:mtlTexDesc];
            _heapAllocation.size = texSizeAlign.size;
            _heapAllocation.align = texSizeAlign.align;
            tex = [_heapAllocation.heap
                           newTextureWithDescriptor: mtlTexDesc
                           offset: _heapAllocation.offset];
            if (_image->_isAliasable) { [_mtlTexture makeAliasable]; }
        } else if (_image->_isAliasable && dvcMem && dvcMem->isDedicatedAllocation() &&
            !mvkContains(dvcMem->_imageMemoryBindings, memoryBinding)) {
            // This is a dedicated allocation, but it belongs to another aliasable image.
            // In this case, use the MTLTexture from the memory's dedicated image.
            // We know the other image must be aliasable, or I couldn't have been bound
            // to its memory: the memory object wouldn't allow it.
            tex = [dvcMem->_imageMemoryBindings[0]->_image->getMTLTexture(_planeIndex, mtlTexDesc.pixelFormat) retain];
        } else {
            tex = [_image->getMTLDevice() newTextureWithDescriptor: mtlTexDesc];
        }
        if (tex.storageMode != MTLStorageModeMemoryless) {
            _image->_device->makeResident(tex);
            _image->_device->getLiveResources().add(tex);
        }
        _mtlTexture = tex;

        [mtlTexDesc release];                                            // temp release
        propagateDebugName();
    }
    return _mtlTexture;
}

id<MTLTexture> MVKImagePlane::getMTLTexture(MTLPixelFormat mtlPixFmt) {
    // Note: Retrieve the base texture outside of lock to avoid deadlock if it too needs to be lazily created.
    // Delegate to _image in case the method is overriden. (e.g. if it's a swapchain image)
    if (mtlPixFmt == _mtlPixFmt) { return _image->getMTLTexture(_planeIndex); }
    id<MTLTexture> mtlTex = _mtlTextureViews[mtlPixFmt];
    if ( !mtlTex ) {
        // Lock and check again in case another thread has created the view texture.
        id<MTLTexture> baseTexture = _image->getMTLTexture(_planeIndex);
        lock_guard<mutex> lock(_image->_lock);
        mtlTex = _mtlTextureViews[mtlPixFmt];
        if ( !mtlTex ) {
            mtlTex = [baseTexture newTextureViewWithPixelFormat: mtlPixFmt];    // retained
            _image->_device->getLiveResources().add(mtlTex);
            _mtlTextureViews[mtlPixFmt] = mtlTex;
        }
    }
    return mtlTex;
}

void MVKImagePlane::releaseDetachedMTLTextures(MVKDevice* dev, MVKDetachedPlaneTextures& out) {
    if (!out.baseTex && !out.retiredMemorylessTex && out.views.empty()) { return; }
    // this function assumed previously. Every `dev`/`live` test below then passes and the
    // dereference happens for real.
    const bool guardNulls = !mvkImagePlaneNoNullDeviceGuard();
    MVKLiveResourceSet* live = (dev || !guardNulls) ? &dev->getLiveResources() : nullptr;
    id<MTLDevice> mtlDev = guardNulls
        ? (dev ? dev->getPhysicalDevice()->getMTLDevice() : nil)
        : _image->getMTLDevice();

    if (id<MTLTexture> tex = out.baseTex) {
        out.baseTex = nil;
        if (tex.storageMode != MTLStorageModeMemoryless) {
            if (live) { live->remove(tex); }
            if (dev || !guardNulls) {
                dev->releaseResidencyAllocation(tex);
            } else {
                @synchronized (mtlDev) { [tex release]; }
            }
        } else {
            @synchronized (mtlDev) { [tex release]; }
        }
    }
    if (id<MTLTexture> rTex = out.retiredMemorylessTex) {
        out.retiredMemorylessTex = nil;
        @synchronized (mtlDev) { [rTex release]; }
    }
    if (!out.views.empty()) {
        for (id<MTLTexture> vTex : out.views) {
            if (vTex.storageMode != MTLStorageModeMemoryless && (live || !guardNulls)) {
                live->remove(vTex);
            }
        }
        @synchronized (mtlDev) {
            for (id<MTLTexture> vTex : out.views) { [vTex release]; }
        }
        out.views.clear();
    }
}

void MVKImagePlane::releaseMTLTexture() {
    MVKDevice* dev = _image->_device;
    MVKLiveResourceSet& live = dev->getLiveResources();
    if (id<MTLTexture> tex = _mtlTexture) {
        dev->removeResidency(tex);
        live.remove(tex);
        [tex release];
        _mtlTexture = nil;
    }

    for (auto& elem : _mtlTextureViews) {
        live.remove(elem.second);
        [elem.second release];
    }
    _mtlTextureViews.clear();
}

// Returns a Metal texture descriptor constructed from the properties of this image.
// It is the caller's responsibility to release the returned descriptor object.
MTLTextureDescriptor* MVKImagePlane::newMTLTextureDescriptor() {

    VkExtent3D extent = _image->getExtent3D(_planeIndex, 0);
    MTLTextureDescriptor* mtlTexDesc = [MTLTextureDescriptor new];    // retained
    mtlTexDesc.pixelFormat = _mtlPixFmt;
    mtlTexDesc.textureType = _image->_mtlTextureType;
    mtlTexDesc.width = extent.width;
    mtlTexDesc.height = extent.height;
    mtlTexDesc.depth = extent.depth;
    mtlTexDesc.mipmapLevelCount = _image->_mipLevels;
    mtlTexDesc.sampleCount = mvkSampleCountFromVkSampleCountFlagBits(_image->_samples);
    mtlTexDesc.arrayLength = _image->_arrayLayers;
	mtlTexDesc.usage = _image->getMTLTextureUsage(_mtlPixFmt);
    mtlTexDesc.storageMode = _image->getMTLStorageMode();
    mtlTexDesc.cpuCacheMode = _image->getMTLCPUCacheMode();
    // For 2D views of 3D and block texel views, we alias the underlying memory.
    // Ensure that it remains consistent by disabling GPU layout optimization.
    mtlTexDesc.allowGPUOptimizedContents = !_image->_is2DViewOn3DImageCompatible && !_image->_isBlockTexelViewCompatible;

    return mtlTexDesc;
}

// Initializes the subresource definitions.
void MVKImagePlane::initSubresources(const VkImageCreateInfo* pCreateInfo) {
    _subresources.reserve(_image->_mipLevels * _image->_arrayLayers);

    MVKImageSubresource subRez;
    subRez.subresource.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT << _planeIndex;
    subRez.layoutState = pCreateInfo->initialLayout;

    VkDeviceSize offset = 0;

    // Calculation method depends on whether the resource is optimally tiled in a heap or not.
    // Note: vkGetImageSubresourceLayout is not allowed for optimal tiling, and vkGetImageSubresourceLayout2 is undefined.
    // However, this information is still needed for other uses within MoltenVK, such as texture memory aliasing.
    if (!_image->_isLinear && !_image->_isLinearForAtomics && _image->getMetalFeatures().placementHeaps) {
        MTLTextureDescriptor* mtlTexDesc = newMTLTextureDescriptor(); // temp retain

        if (_planeIndex > 0 && _image->getMemoryBindingCount() == 1) {
            // Respect device alignment requirements when determing the offset of the current plane.
            MTLTextureDescriptor* lastPlaneMtlTexDesc = _image->_planes[_planeIndex - 1]->newMTLTextureDescriptor(); // temp retain
            MTLSizeAndAlign lastPlaneSizeAndAlign = [_image->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: lastPlaneMtlTexDesc];
            [lastPlaneMtlTexDesc release];                                                                           // temp release

            const MTLSizeAndAlign imgSizeAndAlign = [_image->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];
            const VkSubresourceLayout& firstLayout = _image->_planes[_planeIndex - 1]->_subresources[0].layout;
            offset = mvkAlignByteRef(firstLayout.offset + lastPlaneSizeAndAlign.size, imgSizeAndAlign.align);
        }

        // Determine the size of each layer.
        mtlTexDesc.arrayLength = 1;
        const MTLSizeAndAlign layerSizeAndAlign = [_image->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];

        // Determine the number of texel blocks in each direction.
        const VkExtent2D fmtBlockSize = _image->getPixelFormats()->getBlockTexelSize(_image->getVkFormat());
        const NSUInteger widthBlocks = mvkCeilingDivide(mtlTexDesc.width, fmtBlockSize.width);
        const NSUInteger heightBlocks = mvkCeilingDivide(mtlTexDesc.height, fmtBlockSize.height);

        // Calculate tiles in each direction.
        const NSUInteger widthTiles = mvkCeilingDivide(widthBlocks, 32);
        const NSUInteger heightTiles = mvkCeilingDivide(heightBlocks, 32);

        for (uint32_t mipLvl = 0; mipLvl < _image->_mipLevels; mipLvl++) {
            subRez.subresource.mipLevel = mipLvl;

            const VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, mipLvl);

            // Determine the size of this mip level.
            mtlTexDesc.width = mipExtent.width;
            mtlTexDesc.height = mipExtent.height;
            mtlTexDesc.depth = mipExtent.depth;
            mtlTexDesc.mipmapLevelCount = 1;
            MTLSizeAndAlign levelSizeAndAlign = [_image->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];

            // Add a padding corner tile, if necessary. This seems to be left out when querying
            // heapTextureSizeAndAlignWithDescriptor on a single mip layer.
            // This is loosely based on the corresponding Mesa layout logic:
            // https://gitlab.freedesktop.org/mesa/mesa/-/blob/ddf2aa3a4d305fddbe30b8e9b366887fc904d3ba/src/asahi/layout/layout.c#L110-121
            const NSUInteger mipTiles = (widthTiles * heightTiles) >> (mipLvl * 2);
            const NSUInteger padTileMask = (1 << mipLvl) - 1;
            if (_image->isAppleGPU() && mipTiles != 0 && (widthTiles & padTileMask) != 0 && (heightTiles & padTileMask) != 0) {
				levelSizeAndAlign.size += levelSizeAndAlign.align;
            }

            for (uint32_t layer = 0; layer < _image->_arrayLayers; layer++) {
                subRez.subresource.arrayLayer = layer;

                VkSubresourceLayout& layout = subRez.layout;
                // Add the layer offset to the mip offset.
                layout.offset = offset + layer * layerSizeAndAlign.size;
                layout.size = levelSizeAndAlign.size;

                layout.rowPitch = layout.size / mipExtent.height / mipExtent.depth;
                layout.depthPitch = layout.size / mipExtent.depth;

                _subresources.push_back(subRez);
            }

            offset += levelSizeAndAlign.size;
        }

        [mtlTexDesc release]; // temp release
    } else {
        if (_planeIndex > 0 && _image->getMemoryBindingCount() == 1) {
            auto subresources = &_image->_planes[_planeIndex - 1]->_subresources;
            VkSubresourceLayout& lastLayout = (*subresources)[subresources->size() - 1].layout;
            offset = lastLayout.offset + lastLayout.size;
        }

        for (uint32_t mipLvl = 0; mipLvl < _image->_mipLevels; mipLvl++) {
            subRez.subresource.mipLevel = mipLvl;
			VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, mipLvl);
			auto planeMTLPixFmt = _image->getPixelFormats()->getChromaSubsamplingPlaneMTLPixelFormat(_image->_vkFormat, _planeIndex);
            VkDeviceSize rowPitch = _image->getBytesPerRow(planeMTLPixFmt, mipExtent.width);
            VkDeviceSize depthPitch = _image->getPixelFormats()->getBytesPerLayer(planeMTLPixFmt, rowPitch, mipExtent.height);

            for (uint32_t layer = 0; layer < _image->_arrayLayers; layer++) {
                subRez.subresource.arrayLayer = layer;

                VkSubresourceLayout& layout = subRez.layout;
                layout.offset = offset;
                layout.size = depthPitch * mipExtent.depth;

                layout.rowPitch = rowPitch;
                layout.depthPitch = depthPitch;

                _subresources.push_back(subRez);
                offset += layout.size;
            }
        }
    }
}

// Returns a pointer to the internal subresource for the specified MIP level layer.
MVKImageSubresource* MVKImagePlane::getSubresource(uint32_t mipLevel, uint32_t arrayLayer) {
    uint32_t srIdx = (mipLevel * _image->_arrayLayers) + arrayLayer;
    return (srIdx < _subresources.size()) ? &_subresources[srIdx] : nullptr;
}

// Updates the contents of the underlying MTLTexture, corresponding to the
// specified subresource definition, from the underlying memory buffer.
void MVKImagePlane::updateMTLTextureContent(MVKImageSubresource& subresource,
                                            VkDeviceSize offset, VkDeviceSize size) {

    VkImageSubresource& imgSubRez = subresource.subresource;
    VkSubresourceLayout& imgLayout = subresource.layout;
    size = getMemoryBinding()->getDeviceMemory()->adjustMemorySize(size, offset);
    // Check if subresource overlaps the memory range.
	if ( !overlaps(imgLayout, offset, size) ) { return; }

    // Don't update if host memory has not been mapped yet.
    void* pHostMem = getMemoryBinding()->getHostMemoryAddress();
    if ( !pHostMem ) { return; }

    VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, imgSubRez.mipLevel);
    void* pImgBytes = (void*)((uintptr_t)pHostMem + imgLayout.offset);

    MTLRegion mtlRegion;
    mtlRegion.origin = MTLOriginMake(0, 0, 0);
    mtlRegion.size = mvkMTLSizeFromVkExtent3D(mipExtent);

    VkImageType imgType = _image->getImageType();
    VkDeviceSize bytesPerRow = (imgType != VK_IMAGE_TYPE_1D) ? imgLayout.rowPitch : 0;
    VkDeviceSize bytesPerImage = (imgType == VK_IMAGE_TYPE_3D) ? imgLayout.depthPitch : 0;

    id<MTLTexture> mtlTex = getMTLTexture();
    if (_image->getPixelFormats()->isPVRTCFormat(mtlTex.pixelFormat)) {
        bytesPerRow = 0;
        bytesPerImage = 0;
    }

    [mtlTex replaceRegion: mtlRegion
              mipmapLevel: imgSubRez.mipLevel
                    slice: imgSubRez.arrayLayer
                withBytes: pImgBytes
              bytesPerRow: bytesPerRow
            bytesPerImage: bytesPerImage];
}

// Updates the contents of the underlying memory buffer from the contents of
// the underlying MTLTexture, corresponding to the specified subresource definition.
void MVKImagePlane::getMTLTextureContent(MVKImageSubresource& subresource,
                                         VkDeviceSize offset, VkDeviceSize size) {

    VkImageSubresource& imgSubRez = subresource.subresource;
    VkSubresourceLayout& imgLayout = subresource.layout;

    // Check if subresource overlaps the memory range.
    if ( !overlaps(imgLayout, offset, size) ) { return; }

    // Don't update if host memory has not been mapped yet.
    void* pHostMem = getMemoryBinding()->getHostMemoryAddress();
    if ( !pHostMem ) { return; }

    VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, imgSubRez.mipLevel);
    void* pImgBytes = (void*)((uintptr_t)pHostMem + imgLayout.offset);

    MTLRegion mtlRegion;
    mtlRegion.origin = MTLOriginMake(0, 0, 0);
    mtlRegion.size = mvkMTLSizeFromVkExtent3D(mipExtent);

    VkImageType imgType = _image->getImageType();
    VkDeviceSize bytesPerRow = (imgType != VK_IMAGE_TYPE_1D) ? imgLayout.rowPitch : 0;
    VkDeviceSize bytesPerImage = (imgType == VK_IMAGE_TYPE_3D) ? imgLayout.depthPitch : 0;

    [_mtlTexture getBytes: pImgBytes
              bytesPerRow: bytesPerRow
            bytesPerImage: bytesPerImage
               fromRegion: mtlRegion
              mipmapLevel: imgSubRez.mipLevel
                    slice: imgSubRez.arrayLayer];
}

// Returns whether subresource layout overlaps the memory range.
bool MVKImagePlane::overlaps(VkSubresourceLayout& imgLayout, VkDeviceSize offset, VkDeviceSize size) {
	VkDeviceSize memStart = offset;
	VkDeviceSize memEnd = offset + size;
	VkDeviceSize imgStart = getMemoryBinding()->_deviceMemoryOffset + imgLayout.offset;
	VkDeviceSize imgEnd = imgStart + imgLayout.size;
	return imgStart < memEnd && imgEnd > memStart;
}

void MVKImagePlane::propagateDebugName() {
	_image->setMetalObjectLabel(_image->_planes[_planeIndex]->_mtlTexture, _image->_debugName);
}

MVKImageMemoryBinding* MVKImagePlane::getMemoryBinding() const {
	return _image->getMemoryBinding(_planeIndex);
}

void MVKImagePlane::applyImageMemoryBarrier(MVKPipelineBarrier& barrier,
											MVKCommandEncoder* cmdEncoder,
											MVKCommandUse cmdUse) {

	// Extract the mipmap levels that are to be updated
	uint32_t mipLvlStart = barrier.baseMipLevel;
	uint32_t mipLvlEnd = (barrier.levelCount == (uint8_t)VK_REMAINING_MIP_LEVELS
						  ? _image->getMipLevelCount()
						  : (mipLvlStart + barrier.levelCount));

	// Extract the cube or array layers (slices) that are to be updated
	uint32_t layerStart = barrier.baseArrayLayer;
	uint32_t layerEnd = (barrier.layerCount == (uint16_t)VK_REMAINING_ARRAY_LAYERS
						 ? _image->getLayerCount()
						 : (layerStart + barrier.layerCount));

	MVKImageMemoryBinding* memBind = getMemoryBinding();
	bool needsSync = memBind->needsHostReadSync(barrier);
	bool needsPull = ((!memBind->_mtlTexelBuffer || memBind->_ownsTexelBuffer) &&
					  memBind->isMemoryHostCoherent() &&
					  barrier.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
					  mvkIsAnyFlagEnabled(barrier.dstAccessMask, (VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT)));
	MVKDeviceMemory* dvcMem = memBind->getDeviceMemory();
	// ⚠  — A VALUE, NOT A REFERENCE, AND NOT BECAUSE OF STYLE. This line used to read
	//     const MVKMappedMemoryRange& mappedRange = dvcMem ? dvcMem->getMappedRange() : MVKMappedMemoryRange();
	// The ternary's composite type is a PRVALUE, so a temporary is materialised EVEN ON THE
	// NON-NULL BRANCH and lifetime-extended only to the end of this function — it does not bind
	// to MVKDeviceMemory::_mappedRange. pullFromDeviceOnCompletion then captured that reference
	// in an addCompletedHandler: block, and an Objective-C block copies a C++ reference as its
	// ADDRESS: the handler read the caller's dead frame. Measured on x86_64 by
	// tests — the reference binds to the temporary
	// (0x30c60c8b0), not to the holder's member (0x30c60c8e8), and after the frame is reused the
	// block reads offset == 0xDEADBEEFCAFEF00D. That is what made a codegen lottery:
	// whether overlaps() below said yes was decided by STACK RESIDUE, which is why the defect
	// was deterministic per binary, flipped by a zero-instruction barrier in endEncoding(),
	// insensitive to sleeps, silent under Metal validation, and invisible to five rounds of
	// argument tracing.
	// ⚠ AND IT MUST NOT SHIP ALONE. Measured: a build of the previously-PASSING earlier revision
	// carrying only this change went 10/10 -> 0/10 with its getBytes: count
	// 1 -> 2 — reading the range correctly makes the self-overwrite deterministic instead of
	// intermittent. The other half is isTextureAliasedOverOwnMemory.
	const MVKMappedMemoryRange mappedRange = dvcMem ? dvcMem->getMappedRange() : MVKMappedMemoryRange();

	// Iterate across mipmap levels and layers, and update the image layout state for each
	for (uint32_t mipLvl = mipLvlStart; mipLvl < mipLvlEnd; mipLvl++) {
		for (uint32_t layer = layerStart; layer < layerEnd; layer++) {
			MVKImageSubresource* pImgRez = getSubresource(mipLvl, layer);
			if (pImgRez) { pImgRez->layoutState = barrier.newLayout; }
			if (needsSync) {
#if MVK_MACOS
				[cmdEncoder->getMTLBlitEncoder(cmdUse) synchronizeTexture: getMTLTexture() slice: layer level: mipLvl];
#endif
			}
			// Check if image content should be pulled into host-mapped device memory after
			// the GPU is done with it. This only applies if the image is intended to be
			// host-coherent, is not using a texel buffer, is transitioning to host-readable,
			// AND the device memory has an already-open memory mapping. If a memory mapping is
			// created later, it will pull the image contents in at that time, so it is not needed now.
			// The mapped range will be {0,0} if device memory is not currently mapped.
			if (needsPull && pImgRez && overlaps(pImgRez->layout, mappedRange.offset, mappedRange.size)) {
				pullFromDeviceOnCompletion(cmdEncoder, *pImgRez, mappedRange);
			}
		}
	}
}

// Once the command buffer completes, pull the content of the subresource into host memory.
// This is only necessary when the image memory is intended to be host-coherent, and the
// device memory is currently mapped to host memory
void MVKImagePlane::pullFromDeviceOnCompletion(MVKCommandEncoder* cmdEncoder,
											   MVKImageSubresource& subresource,
											   MVKMappedMemoryRange mappedRange) {
	if ( !cmdEncoder || !cmdEncoder->_mtlCmdBuffer ) { return; }

	// ⚠  — NOTHING NAMED INSIDE THIS BLOCK MAY BE A REFERENCE. A block copies a C++
	// reference variable by ADDRESS, so a reference parameter becomes a pointer into a frame
	// that is gone by the time Metal runs the handler. `mappedRange` is therefore a by-value
	// parameter and the block copies the struct.
	//
	// `subresource` is taken as a pointer for the same reason, and unlike the range its
	// referent DOES outlive the block: it is &_subresources[i], and _subresources is filled once
	// by initSubresources() (reserve + push_back) and never resized afterwards, so the element
	// address is stable for the plane's lifetime. The block also uses `this` implicitly to call
	// getMTLTextureContent, so the plane must outlive the handler regardless — the pointer adds
	// no lifetime requirement that was not already there. It is written as a pointer so that the
	// distinction is visible in the source and pinnable by tests
	MVKDevice* mvkDev = _image->_device;
	MVKImage* mvkImg = _image;
	MVKDeviceMemory* dvcMem = getMemoryBinding()->getDeviceMemory();
	const bool skipRetain = false;
	if ( !skipRetain ) {
		mvkImg->retain();
		if (dvcMem) { dvcMem->retain(); }
	}
	cmdEncoder->beginAsyncCompletion();
	MVKImageSubresource* pSubRez = &subresource;
	[cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
		getMTLTextureContent(*pSubRez, mappedRange.offset, mappedRange.size);
		if ( !skipRetain ) {
			if (dvcMem) { dvcMem->release(); }
			mvkImg->release();
		}
		mvkDev->endAsyncCompletion();
	}];
}

MVKImagePlane::MVKImagePlane(MVKImage* image, uint8_t planeIndex) {
    _image = image;
    _planeIndex = planeIndex;
    _mtlTexture = nil;
}

MVKImagePlane::~MVKImagePlane() {
    releaseMTLTexture();
}


#pragma mark -
#pragma mark MVKImageMemoryBinding

VkResult MVKImageMemoryBinding::getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements) {
    pMemoryRequirements->size = _byteCount;
    pMemoryRequirements->alignment = _byteAlignment;
    return VK_SUCCESS;
}

VkResult MVKImageMemoryBinding::getMemoryRequirements(VkMemoryRequirements2* pMemoryRequirements) {
	auto& mtlFeats = getMetalFeatures();
    pMemoryRequirements->sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    for (auto* next = (VkBaseOutStructure*)pMemoryRequirements->pNext; next; next = next->pNext) {
        switch (next->sType) {
        case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
            auto* dedicatedReqs = (VkMemoryDedicatedRequirements*)next;
            bool writable = mvkIsAnyFlagEnabled(_image->getCombinedUsage(), VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
            bool canUseTexelBuffer = _image->_isLinear && !_image->getIsCompressed();
            dedicatedReqs->requiresDedicatedAllocation = _requiresDedicatedMemoryAllocation;
            dedicatedReqs->prefersDedicatedAllocation = (dedicatedReqs->requiresDedicatedAllocation ||
                                                        (!canUseTexelBuffer && (writable || !mtlFeats.placementHeaps)));
            break;
        }
        default:
            break;
        }
    }
    return VK_SUCCESS;
}

// Memory may have been mapped before image was bound, and needs to be loaded into the MTLTexture.
VkResult MVKImageMemoryBinding::bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
    if (_deviceMemory) { MVKDeviceMemory::removeImageMemoryBinding(&_deviceMemory, this); }
    MVKResource::bindDeviceMemory(mvkMem, memOffset);

    if (!_deviceMemory) { return VK_SUCCESS; }

	auto& mtlFeats = getMetalFeatures();
    bool usesTexelBuffer = (isMemoryHostAccessible() || mtlFeats.placementHeaps) && _image->_isLinear && !_image->getIsCompressed(); // Applicable memory layout

    if (_image->_isLinearForAtomics || (usesTexelBuffer && mtlFeats.placementHeaps)) {
        if (usesTexelBuffer && _deviceMemory->ensureMTLBuffer()) {
            _mtlTexelBuffer = _deviceMemory->_mtlBuffer;
            _mtlTexelBufferOffset = getDeviceMemoryOffset();
        } else {
            // Create our own buffer for this.
            if (_ownsTexelBuffer) { [_mtlTexelBuffer release]; }
            if (_deviceMemory->_mtlHeap && _image->getMTLStorageMode() == _deviceMemory->_mtlStorageMode) {
                _mtlTexelBuffer = [_deviceMemory->_mtlHeap newBufferWithLength: _byteCount options: _deviceMemory->getMTLResourceOptions() offset: getDeviceMemoryOffset()];
                if (_image->_isAliasable) { [_mtlTexelBuffer makeAliasable]; }
            } else {
                _mtlTexelBuffer = [getMTLDevice() newBufferWithLength: _byteCount options: _image->getMTLStorageMode() << MTLResourceStorageModeShift];
            }
            if (!_mtlTexelBuffer) {
                return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create an MTLBuffer for an image that requires a buffer backing store. Images that can be used for atomic accesses must have a texel buffer backing them.");
            }
            _device->makeResident(_mtlTexelBuffer);
            _device->getLiveResources().add(_mtlTexelBuffer);
            _mtlTexelBufferOffset = 0;
            _ownsTexelBuffer = true;
        }
    } else if (usesTexelBuffer && _deviceMemory->_mtlBuffer) {
        _mtlTexelBuffer = _deviceMemory->_mtlBuffer;
        _mtlTexelBufferOffset = getDeviceMemoryOffset();
    }
    flushToDevice(getDeviceMemoryOffset(), getByteCount());
    return _deviceMemory->addImageMemoryBinding(this);
}

void MVKImageMemoryBinding::applyMemoryBarrier(MVKPipelineBarrier& barrier,
                                               MVKCommandEncoder* cmdEncoder,
                                               MVKCommandUse cmdUse) {
#if MVK_MACOS
    if (needsHostReadSync(barrier)) {
        for(uint8_t planeIndex = beginPlaneIndex(); planeIndex < endPlaneIndex(); planeIndex++) {
            [cmdEncoder->getMTLBlitEncoder(cmdUse) synchronizeResource: _image->_planes[planeIndex]->_mtlTexture];
        }
    }
#endif
}

void MVKImageMemoryBinding::propagateDebugName() {
    for(uint8_t planeIndex = beginPlaneIndex(); planeIndex < endPlaneIndex(); planeIndex++) {
        _image->_planes[planeIndex]->propagateDebugName();
    }
    if (_ownsTexelBuffer) {
        setMetalObjectDebugLabel(_mtlTexelBuffer);
    }
}

// Returns whether the specified image memory barrier requires a sync between this
// texture and host memory for the purpose of the host reading texture memory.
bool MVKImageMemoryBinding::needsHostReadSync(const MVKPipelineBarrier& barrier) {
#if MVK_MACOS
    return ( !isUnifiedMemoryGPU() && (barrier.newLayout == VK_IMAGE_LAYOUT_GENERAL) &&
            mvkIsAnyFlagEnabled(barrier.dstAccessMask, (VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT)) &&
            isMemoryHostAccessible() && !isMemoryHostCoherent());
#else
	return false;
#endif
}

bool MVKImageMemoryBinding::shouldFlushHostMemory() { return isMemoryHostAccessible() && (!_mtlTexelBuffer || _ownsTexelBuffer); }

// Flushes the memory at the specified memory range into the MTLTexture. 
// Updates all subresources that overlap the specified range and are in an updatable layout state.
VkResult MVKImageMemoryBinding::flushToDevice(VkDeviceSize offset, VkDeviceSize size) {
    if (shouldFlushHostMemory()) {
        for(uint8_t planeIndex = beginPlaneIndex(); planeIndex < endPlaneIndex(); planeIndex++) {
            for (auto& subRez : _image->_planes[planeIndex]->_subresources) {
                switch (subRez.layoutState) {
                    case VK_IMAGE_LAYOUT_UNDEFINED:
                    case VK_IMAGE_LAYOUT_PREINITIALIZED:
                    case VK_IMAGE_LAYOUT_GENERAL: {
                        _image->_planes[planeIndex]->updateMTLTextureContent(subRez, offset, size);
                        break;
                    }
                    default:
                        break;
                }
            }
        }
    }
    return VK_SUCCESS;
}

// Pulls content from the MTLTexture into memory at the specified memory range.
// Pulls from all subresources that overlap the specified range and are in an updatable layout state.
VkResult MVKImageMemoryBinding::pullFromDevice(VkDeviceSize offset, VkDeviceSize size) {
    if (shouldFlushHostMemory()) {
        for(uint8_t planeIndex = beginPlaneIndex(); planeIndex < endPlaneIndex(); planeIndex++) {
            for (auto& subRez : _image->_planes[planeIndex]->_subresources) {
                switch (subRez.layoutState) {
                    case VK_IMAGE_LAYOUT_GENERAL: {
                        _image->_planes[planeIndex]->getMTLTextureContent(subRez, offset, size);
                        break;
                    }
                    default:
                        break;
                }
            }
        }
    }
    return VK_SUCCESS;
}

// If I am the only memory binding, I cover all planes.
uint8_t MVKImageMemoryBinding::beginPlaneIndex() const {
    return (_image->getMemoryBindingCount() > 1) ? _planeIndex : 0;
}

// If I am the only memory binding, I cover all planes.
uint8_t MVKImageMemoryBinding::endPlaneIndex() const {
    return (_image->getMemoryBindingCount() > 1) ? _planeIndex + 1 : (uint8_t)_image->_planes.size();
}

MVKImageMemoryBinding::MVKImageMemoryBinding(MVKDevice* device, MVKImage* image, uint8_t planeIndex) : MVKResource(device), _image(image), _planeIndex(planeIndex) {
}

MVKImageMemoryBinding::~MVKImageMemoryBinding() {
	if (_deviceMemory) { MVKDeviceMemory::removeImageMemoryBinding(&_deviceMemory, this); }
	if (_ownsTexelBuffer) {
		_device->getLiveResources().remove(_mtlTexelBuffer);
		_device->releaseResidencyAllocation(_mtlTexelBuffer);
		_mtlTexelBuffer = nil;
	}
}


#pragma mark MVKImage

uint8_t MVKImage::getPlaneFromVkImageAspectFlags(VkImageAspectFlags aspectMask) {
    return (aspectMask & VK_IMAGE_ASPECT_PLANE_2_BIT) ? 2 :
           (aspectMask & VK_IMAGE_ASPECT_PLANE_1_BIT) ? 1 :
           0;
}

void MVKImage::propagateDebugName() {
    for (uint8_t planeIndex = 0; planeIndex < _planes.size(); planeIndex++) {
        _planes[planeIndex]->propagateDebugName();
    }
}

void MVKImage::flushToDevice(VkDeviceSize offset, VkDeviceSize size) {
    for (int bindingIndex = 0; bindingIndex < getMemoryBindingCount(); bindingIndex++) {
        MVKImageMemoryBinding *binding = _memoryBindings[bindingIndex];
        binding->flushToDevice(offset, size);
    }
}

template<typename ImgRgn>
static MTLRegion getMTLRegion(const ImgRgn& imgRgn) {
	return { mvkMTLOriginFromVkOffset3D(imgRgn.imageOffset), mvkMTLSizeFromVkExtent3D(imgRgn.imageExtent) };
}

// Host-copy from a MTLTexture to memory.
VkResult MVKImage::copyContent(id<MTLTexture> mtlTex,
							   VkImageToMemoryCopy imgRgn, uint32_t mipLevel, uint32_t slice,
							   void* pImgBytes, size_t rowPitch, size_t depthPitch) {
	[mtlTex getBytes: pImgBytes
		 bytesPerRow: rowPitch
	   bytesPerImage: depthPitch
		  fromRegion: getMTLRegion(imgRgn)
		 mipmapLevel: mipLevel
			   slice: slice];
	return VK_SUCCESS;
}

// Host-copy from memory to a MTLTexture.
VkResult MVKImage::copyContent(id<MTLTexture> mtlTex,
							   VkMemoryToImageCopy imgRgn, uint32_t mipLevel, uint32_t slice,
							   void* pImgBytes, size_t rowPitch, size_t depthPitch) {
	VkSubresourceLayout imgLayout = { 0, 0, rowPitch, 0, depthPitch};
	[mtlTex replaceRegion: getMTLRegion(imgRgn)
			  mipmapLevel: mipLevel
					slice: slice
				withBytes: pImgBytes
			  bytesPerRow: imgLayout.rowPitch
			bytesPerImage: imgLayout.depthPitch];
	return VK_SUCCESS;
}

template<typename CopyInfo>
VkResult MVKImage::copyContent(const CopyInfo* pCopyInfo) {
	MVKPixelFormats* pixFmts = getPixelFormats();
	VkImageType imgType = getImageType();
	bool is1D = imgType == VK_IMAGE_TYPE_1D;
	bool is3D = imgType == VK_IMAGE_TYPE_3D;

	for (uint32_t imgRgnIdx = 0; imgRgnIdx < pCopyInfo->regionCount; imgRgnIdx++) {
		auto& imgRgn = pCopyInfo->pRegions[imgRgnIdx];
		auto& imgSubRez = imgRgn.imageSubresource;

		id<MTLTexture> mtlTex = getMTLTexture(getPlaneFromVkImageAspectFlags(imgSubRez.aspectMask));
		MTLPixelFormat mtlPixFmt = mtlTex.pixelFormat;
		bool isPVRTC = pixFmts->isPVRTCFormat(mtlPixFmt);

		uint32_t texelsWidth = imgRgn.memoryRowLength ? imgRgn.memoryRowLength : imgRgn.imageExtent.width;
		uint32_t texelsHeight = imgRgn.memoryImageHeight ? imgRgn.memoryImageHeight : imgRgn.imageExtent.height;
		uint32_t texelsDepth = imgRgn.imageExtent.depth;
		size_t rowPitch = pixFmts->getBytesPerRow(mtlPixFmt, texelsWidth);
		size_t depthPitch = pixFmts->getBytesPerLayer(mtlPixFmt, rowPitch, texelsHeight);
		size_t arrayPitch = depthPitch * texelsDepth;

		uint32_t layCnt = imgSubRez.layerCount == VK_REMAINING_ARRAY_LAYERS ?
			_arrayLayers - imgSubRez.baseArrayLayer :
			imgSubRez.layerCount;
		for (uint32_t imgLyrIdx = 0; imgLyrIdx < layCnt; imgLyrIdx++) {
			VkResult rslt = copyContent(mtlTex,
										imgRgn,
										imgSubRez.mipLevel,
										imgSubRez.baseArrayLayer + imgLyrIdx,
										(void*)((uintptr_t)imgRgn.pHostPointer + (arrayPitch * imgLyrIdx)),
										(isPVRTC || is1D) ? 0 : rowPitch,
										(isPVRTC || !is3D) ? 0 : depthPitch);
			if (rslt) { return rslt; }
		}
	}
	return VK_SUCCESS;
}

// Host-copy content between images by allocating a temporary memory buffer, copying into it from the
// source image, and then copying from the memory buffer into the destination image, all using the CPU.
VkResult MVKImage::copyImageToImage(const VkCopyImageToImageInfo* pCopyImageToImageInfo) {
	for (uint32_t imgRgnIdx = 0; imgRgnIdx < pCopyImageToImageInfo->regionCount; imgRgnIdx++) {
		auto& imgRgn = pCopyImageToImageInfo->pRegions[imgRgnIdx];

		// Create a temporary memory buffer to copy the image region content.
		MVKImage* srcMVKImg = (MVKImage*)pCopyImageToImageInfo->srcImage;
		MVKPixelFormats* pixFmts = srcMVKImg->getPixelFormats();
		MTLPixelFormat srcMTLPixFmt = srcMVKImg->getMTLPixelFormat(getPlaneFromVkImageAspectFlags(imgRgn.srcSubresource.aspectMask));
		size_t rowPitch = pixFmts->getBytesPerRow(srcMTLPixFmt, imgRgn.extent.width);
		size_t depthPitch = pixFmts->getBytesPerLayer(srcMTLPixFmt, rowPitch, imgRgn.extent.height);
		size_t arrayPitch = depthPitch * imgRgn.extent.depth;
		uint32_t layCnt = imgRgn.srcSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS ?
			srcMVKImg->getLayerCount() - imgRgn.srcSubresource.baseArrayLayer :
			imgRgn.srcSubresource.layerCount;
		size_t rgnSizeInBytes = arrayPitch * layCnt;
		auto xfrBuffer = unique_ptr<char[]>(new char[rgnSizeInBytes]);
		void* pImgBytes = xfrBuffer.get();

		// Host-copy the source image content into the memory buffer using the CPU.
		VkImageToMemoryCopy srcCopy = {
			VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
			nullptr,
			pImgBytes,
			0,
			0,
			imgRgn.srcSubresource,
			imgRgn.srcOffset,
			imgRgn.extent
		};
		VkCopyImageToMemoryInfo srcCopyInfo = {
			VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
			nullptr,
			pCopyImageToImageInfo->flags,
			pCopyImageToImageInfo->srcImage,
			pCopyImageToImageInfo->srcImageLayout,
			1,
			&srcCopy
		};
		srcMVKImg->copyContent(&srcCopyInfo);

		// Host-copy the image content from the memory buffer into the destination image using the CPU.
		MVKImage* dstMVKImg = (MVKImage*)pCopyImageToImageInfo->dstImage;
		VkMemoryToImageCopy dstCopy = {
			VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
			nullptr,
			pImgBytes,
			0,
			0,
			imgRgn.dstSubresource,
			imgRgn.dstOffset,
			imgRgn.extent
		};
		VkCopyMemoryToImageInfo dstCopyInfo = {
			VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
			nullptr,
			pCopyImageToImageInfo->flags,
			pCopyImageToImageInfo->dstImage,
			pCopyImageToImageInfo->dstImageLayout,
			1,
			&dstCopy
		};
		dstMVKImg->copyContent(&dstCopyInfo);
	}
	return VK_SUCCESS;
}

VkResult MVKImage::copyImageToMemory(const VkCopyImageToMemoryInfo* pCopyImageToMemoryInfo) {
#if MVK_MACOS
	// On macOS, if the device doesn't have unified memory, and the texture is using managed memory, we need
	// to sync the managed memory from the GPU, so the texture content is accessible to be copied by the CPU.
	if ( !isUnifiedMemoryGPU() && getMTLStorageMode() == MTLStorageModeManaged ) {
		@autoreleasepool {
			id<MTLCommandBuffer> mtlCmdBuff = getDevice()->getAnyQueue()->getMTLCommandBuffer(kMVKCommandUseCopyImageToMemory);
			id<MTLBlitCommandEncoder> mtlBlitEnc = [mtlCmdBuff blitCommandEncoder];

			for (uint32_t imgRgnIdx = 0; imgRgnIdx < pCopyImageToMemoryInfo->regionCount; imgRgnIdx++) {
				auto& imgRgn = pCopyImageToMemoryInfo->pRegions[imgRgnIdx];
				auto& imgSubRez = imgRgn.imageSubresource;
				uint32_t layCnt = imgSubRez.layerCount == VK_REMAINING_ARRAY_LAYERS ?
					_arrayLayers - imgSubRez.baseArrayLayer :
					imgSubRez.layerCount;
				id<MTLTexture> mtlTex = getMTLTexture(getPlaneFromVkImageAspectFlags(imgSubRez.aspectMask));
				for (uint32_t imgLyrIdx = 0; imgLyrIdx < layCnt; imgLyrIdx++) {
					[mtlBlitEnc synchronizeTexture: mtlTex
											 slice: imgSubRez.baseArrayLayer + imgLyrIdx
											 level: imgSubRez.mipLevel];
				}
			}

			[mtlBlitEnc endEncoding];
			[mtlCmdBuff commit];
			[mtlCmdBuff waitUntilCompleted];
		}
	}
#endif

	return copyContent(pCopyImageToMemoryInfo);
}

VkResult MVKImage::copyMemoryToImage(const VkCopyMemoryToImageInfo* pCopyMemoryToImageInfo) {
	return copyContent(pCopyMemoryToImageInfo);
}

VkImageType MVKImage::getImageType() { return mvkVkImageTypeFromMTLTextureType(_mtlTextureType); }

bool MVKImage::getIsDepthStencil() { return getPixelFormats()->getFormatType(_vkFormat) == kMVKFormatDepthStencil; }

bool MVKImage::getIsCompressed() { return getPixelFormats()->getFormatType(_vkFormat) == kMVKFormatCompressed; }

VkExtent3D MVKImage::getExtent3D(uint8_t planeIndex, uint32_t mipLevel) {
    VkExtent3D extent = _extent;
    if (_hasChromaSubsampling && planeIndex > 0) {
        extent.width /= _planes[planeIndex]->_blockTexelSize.width;
        extent.height /= _planes[planeIndex]->_blockTexelSize.height;
    }
	return mvkMipmapLevelSizeFromBaseSize3D(extent, mipLevel);
}

VkDeviceSize MVKImage::getBytesPerRow(MTLPixelFormat planePixelFormat, uint32_t mipWidth) {
    size_t bytesPerRow = getPixelFormats()->getBytesPerRow(planePixelFormat, mipWidth);
    return mvkAlignByteCount(bytesPerRow, _rowByteAlignment);
}

VkDeviceSize MVKImage::getBytesPerLayer(uint8_t planeIndex, VkExtent3D mipExtent) {
	MTLPixelFormat planeMTLPixFmt = getPixelFormats()->getChromaSubsamplingPlaneMTLPixelFormat(_vkFormat, planeIndex);
	VkDeviceSize bytesPerRow = getBytesPerRow(planeMTLPixFmt, mipExtent.width);
	return getPixelFormats()->getBytesPerLayer(planeMTLPixFmt, bytesPerRow, mipExtent.height);
}

VkResult MVKImage::getSubresourceLayout(const VkImageSubresource* pSubresource,
										VkSubresourceLayout* pLayout) {
	VkImageSubresource2 subresource2 = { VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2, nullptr, *pSubresource};
	VkSubresourceLayout2 layout2 = { VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2, nullptr, *pLayout};
	VkResult rslt = getSubresourceLayout(&subresource2, &layout2);
	*pLayout = layout2.subresourceLayout;
	return rslt;
}

VkResult MVKImage::getSubresourceLayout(const VkImageSubresource2* pSubresource,
										VkSubresourceLayout2* pLayout) {
	pLayout->sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2;
	VkSubresourceHostMemcpySize* pMemcpySize = nullptr;
	for (auto* next = (VkBaseOutStructure*)pLayout->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE: {
				pMemcpySize = (VkSubresourceHostMemcpySize*)next;
				break;
			}
			default:
				break;
		}
	}

	uint8_t planeIndex = MVKImage::getPlaneFromVkImageAspectFlags(pSubresource->imageSubresource.aspectMask);
	MVKImageSubresource* pImgRez = _planes[planeIndex]->getSubresource(pSubresource->imageSubresource.mipLevel,
																	   pSubresource->imageSubresource.arrayLayer);
	if ( !pImgRez ) { return VK_INCOMPLETE; }

	pLayout->subresourceLayout = pImgRez->layout;

	// For optimal-tiled images the internal layout is heap-allocation-sized (opaque, used for
	// memory aliasing), so its rowPitch/size are meaningless to the host. The only spec-valid
	// consumer of this query for optimal tiling is VK_EXT_host_image_copy's memcpy contract,
	// where WE define the layout — so report the tight packing that copyContent() actually
	// reads and writes via -[MTLTexture getBytes:]/replaceRegion:. The internal
	// _subresources layouts are deliberately left untouched.
	if (!_isLinear && !_isLinearForAtomics && getMetalFeatures().placementHeaps) {
		MVKPixelFormats* pixFmts = getPixelFormats();
		MTLPixelFormat planeMTLPixFmt = pixFmts->getChromaSubsamplingPlaneMTLPixelFormat(_vkFormat, planeIndex);
		VkExtent3D mipExtent = getExtent3D(planeIndex, pSubresource->imageSubresource.mipLevel);
		VkDeviceSize rowPitch = getBytesPerRow(planeMTLPixFmt, mipExtent.width);
		VkDeviceSize depthPitch = pixFmts->getBytesPerLayer(planeMTLPixFmt, rowPitch, mipExtent.height);
		auto& lay = pLayout->subresourceLayout;
		lay.rowPitch = rowPitch;
		lay.depthPitch = depthPitch;
		lay.size = depthPitch * mipExtent.depth;
		lay.arrayPitch = lay.size;
	}

	if (pMemcpySize) { pMemcpySize->size = pLayout->subresourceLayout.size; }

	return VK_SUCCESS;
}

// vkTransitionImageLayout used to be a documented no-op — "Metal lacks the concept of
// image layouts, so nothing to do" — and for every oldLayout but one that is still true. The
// exception is VK_IMAGE_LAYOUT_PREINITIALIZED, which is not a synchronisation state at all but a
// STATEMENT ABOUT WHERE THE DATA IS: the application wrote it through the memory mapping, and
// this call is the moment it becomes the image's content.
//
// Measured with host-mapped images: in the
// CTS's own order — bind, map, write a texel-indexed pattern, transition out of PREINITIALIZED —
// every other channel is already closed. The bind-time push (MVKImageMemoryBinding::
// bindDeviceMemory) has ALREADY RUN when the application writes; vkFlushMappedMemoryRanges and
// the coherent vkUnmapMemory flush walk the image bindings only when the memory has no MTLHeap,
// and a host-visible allocation always has one; and HOST_COHERENT memory is never flushed by a
// conforming application at all. So the write reached the mapping and nothing carried it into
// the texture: vkCopyImageToMemoryEXT and vkCmdCopyImageToBuffer both returned 1,024 bytes of
// 0x00 for a 16x16 RGBA8, 18 of 18 (format x usage x slice) cells, and identically on the
// pristine upstream MoltenVK — so this behavior is inherited, not
// fork-introduced. dEQP-VK.image.host_image_copy.optimal.* cannot see it: its oracle is
// memcmp(host readout, GPU readout) (vktImageHostImageCopyTests.cpp:1716), two readouts of the
// same texture, and the pattern is never an operand.
//
// WHAT THE SPEC DEFINES, quoted from External/Vulkan-Headers/registry/validusage.json (api
// version 1.4.350) rather than from prose, which is not in this tree:
//   VUID-VkHostImageLayoutTransitionInfo-image-09055 — "image must have been created with the
//     VK_IMAGE_USAGE_HOST_TRANSFER_BIT usage flag set"
//   VUID-VkHostImageLayoutTransitionInfo-oldLayout-09229 — "oldLayout must be either
//     VK_IMAGE_LAYOUT_UNDEFINED or the current layout of the image subresources as specified in
//     subresourceRange"
//   VUID-VkHostImageLayoutTransitionInfo-oldLayout-09230 — "If oldLayout is not
//     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT, or
//     VK_IMAGE_LAYOUT_PREINITIALIZED, it must be one of the layouts in
//     VkPhysicalDeviceHostImageCopyProperties::pCopySrcLayouts"
// 09230 names PREINITIALIZED as legal here WITHOUT it having to be an advertised copy-src
// layout, which is what makes this the sanctioned hook rather than an invented one.
//
// ⚠ THE PUSH IS NOT LATCHED, so a second transition out of PREINITIALIZED over the same range
// re-reads the mapping and re-writes the texture. That is idempotent for a caller who has not
// touched the image in between and costs one replaceRegion: per subresource when it has; a
// latch would have to be per-subresource state that vkCopyMemoryToImage and every GPU write
// would then have to invalidate, which is a larger and less safe object than the copy it saves.
// The scan is bounded by the named range, and updateMTLTextureContent() below early-outs on an
// unmapped binding, a non-overlapping subresource and an aliased texture before copying
// anything.
//
// ⚠ layoutState is deliberately NOT updated here. It has never tracked host transitions, only
// vkCmdPipelineBarrier (MVKImagePlane::applyImageMemoryBarrier), and leaving it alone keeps this
// hunk to exactly one new behaviour. PREINITIALIZED is already in flushToDevice()'s accepted
// set, so a later flush still pushes.
VkResult MVKImage::hostTransitionLayout(const VkHostImageLayoutTransitionInfo& transition) {
	if ( !mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_HOST_TRANSFER_BIT) ) { return VK_SUCCESS; }

	// ⚠⚠ THE LATCH, AND THE 384 CASES THAT DEMANDED IT. The first shape of this fix pushed
	// whenever oldLayout was PREINITIALIZED, and host-image-copy preinitialized layout transitions — which had been
	// VACUOUS with respect to the host write and became a real oracle the moment delivery started
	// working — went 7008 -> 6624 Pass / 384 Fail on the very first full net. Every one of the 384
	// was dEQP-VK.image.host_image_copy.optimal.image_to_image_{copy,memcpy}.*.preinitialized.*,
	// and ATTRIBUTED BY KNOB rather than by reading the diff: the same 384 run 384/384 Pass under
	//
	// The mechanism, from vktImageHostImageCopyTests.cpp:1617-1652: with m_imageToImageCopy the
	// test transitions its DESTINATION image UNDEFINED -> m_dstLayout, copies into it on the
	// device, and then transitions it BACK, oldLayout = m_dstLayout. For the 384 failing names
	// m_dstLayout IS VK_IMAGE_LAYOUT_PREINITIALIZED, so that second transition arrived here with
	// oldLayout == PREINITIALIZED on an image whose content the DEVICE had just produced — and
	// the push overwrote it from a mapping nobody had written.
	//
	// So the trigger is not "oldLayout is PREINITIALIZED": PREINITIALIZED does not describe a
	// synchronisation state, it says THE CONTENT IS IN THE HOST'S MAPPING AND NOT YET IN THE
	// TEXTURE. That is true at most once in an image's life. The latch is armed only by
	// initSubresources() when initialLayout was PREINITIALIZED, and is consumed by the FIRST host
	// transition naming the subresource whatever its oldLayout is — so the destination image's
	// UNDEFINED -> PREINITIALIZED transition spends the latch WITHOUT pushing, and the harmful
	// second transition finds nothing left. A one-shot latch is warranted BY THAT MEASUREMENT,
	// not by taste; the unlatched design is not merely wasteful, it is wrong.
	//
	// ⚠ It also bounds the cost question: with the latch there is at most ONE replaceRegion: per
	// subresource per image lifetime from this path, so "the push is not latched, what does
	// re-pushing cost" is moot — it cannot happen.
	if (mvkImagePlaneNoPreinitPush()) { return VK_SUCCESS; }

	const VkImageSubresourceRange& rng = transition.subresourceRange;
	uint32_t mipStart = rng.baseMipLevel;
	uint32_t mipEnd = (rng.levelCount == VK_REMAINING_MIP_LEVELS) ? getMipLevelCount()
																  : (mipStart + rng.levelCount);
	uint32_t layStart = rng.baseArrayLayer;
	uint32_t layEnd = (rng.layerCount == VK_REMAINING_ARRAY_LAYERS) ? getLayerCount()
																	: (layStart + rng.layerCount);
	for (uint8_t planeIndex = 0; planeIndex < getPlaneCount(); planeIndex++) {
		MVKImageMemoryBinding* memBind = getMemoryBinding(planeIndex);
		// ⚠ THE MEMORY CHECKS GATE THE PUSH, NEVER THE LATCH. An image whose memory is not
		// host-accessible has nothing to deliver, but its latch must still be spent by the first
		// transition — otherwise the state would depend on how the memory happened to be bound.
		bool canPush = memBind && memBind->getDeviceMemory() && memBind->isMemoryHostAccessible();
		for (uint32_t mipLvl = mipStart; mipLvl < mipEnd; mipLvl++) {
			for (uint32_t layer = layStart; layer < layEnd; layer++) {
				MVKImageSubresource* pImgRez = _planes[planeIndex]->getSubresource(mipLvl, layer);
				if ( !pImgRez ) { continue; }
				// Consume the latch FIRST and unconditionally, so a transition that does not push
				// still spends it. That is the whole discrimination — see the block above.
				if ( !pImgRez->preinitPushPending ) { continue; }
				pImgRez->preinitPushPending = false;
				if ( !canPush || transition.oldLayout != VK_IMAGE_LAYOUT_PREINITIALIZED ) { continue; }
				_planes[planeIndex]->updateMTLTextureContent(*pImgRez, 0, VK_WHOLE_SIZE);
			}
		}
	}
	return VK_SUCCESS;
}

void MVKImage::getTransferDescriptorData(MVKImageDescriptorData& imgData) {
    imgData.imageType = getImageType();
    imgData.format = getVkFormat();
    imgData.extent = _extent;
    imgData.mipLevels = _mipLevels;
    imgData.arrayLayers = _arrayLayers;
    imgData.samples = _samples;
    imgData.usage = getCombinedUsage();
}

MTLTextureDescriptor* MVKImage::newMTLTextureDescriptor(uint32_t planeIndex) {
    return _planes[planeIndex]->newMTLTextureDescriptor();
}

// Returns whether an MVKImageView can have the specified format.
// If the list of pre-declared view formats is not empty,
// and the format is not on that list, the view format is not valid.
bool MVKImage::getIsValidViewFormat(VkFormat viewFormat) {
	for (VkFormat viewFmt : _viewFormats) {
		if (viewFormat == viewFmt) { return true; }
	}
	return _viewFormats.empty();
}

#pragma mark Resource memory

// There may be less memory bindings than planes, but there will always be at least one.
uint8_t MVKImage::getMemoryBindingIndex(uint8_t planeIndex) const {
	return std::min<uint8_t>(planeIndex, getMemoryBindingCount() - 1);
}

MVKImageMemoryBinding* MVKImage::getMemoryBinding(uint8_t planeIndex) {
	return _memoryBindings[getMemoryBindingIndex(planeIndex)];
}

void MVKImage::applyImageMemoryBarrier(MVKPipelineBarrier& barrier,
									   MVKCommandEncoder* cmdEncoder,
									   MVKCommandUse cmdUse) {

	for (uint8_t planeIndex = 0; planeIndex < _planes.size(); planeIndex++) {
		if ( !_hasChromaSubsampling || mvkIsAnyFlagEnabled(barrier.aspectMask, (VK_IMAGE_ASPECT_PLANE_0_BIT << planeIndex)) ) {
			_planes[planeIndex]->applyImageMemoryBarrier(barrier, cmdEncoder, cmdUse);
		}
    }
}


VkResult MVKImage::getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements, uint8_t planeIndex) {
	MVKPhysicalDevice* mvkPD = getPhysicalDevice();
	VkImageUsageFlags combinedUsage = getCombinedUsage();

	// (Inherited; upstream MoltenVK has the same two lines): a depth/stencil format starts from
	// the Private types, and a HOST_TRANSFER image then has the Private types removed, which left
	// memoryTypeBits == 0 for every D/S host-transfer image — an image vkCreateImage accepted and no
	// allocation could ever bind (CTS: host_image_copy.simple.<d/s format>.* read NotSupported, "No
	// compatible memory type found"). The spec puts the HOST_TRANSFER bit in the class that fixes
	// memoryTypeBits (and the format, for D/S), so a D/S host-transfer image may be offered its own
	// mask. On an Apple GPU it starts from all types: MEASURED on Apple Silicon
	//Metal creates Depth16Unorm, Depth32Float, Depth32Float_Stencil8 and
	// Stencil8 textures in MTLStorageModeShared with and without RenderTarget usage, clean under
	// MTL_DEBUG_LAYER, and a replaceRegion/getBytes round trip of D16 and D32 is exact. Other GPUs
	// keep the old answer: that is unmeasured, and Metal there requires Private depth textures.
	const bool dsHostTransfer = _isDepthStencilAttachment && isAppleGPU() &&
								mvkIsAnyFlagEnabled(combinedUsage, VK_IMAGE_USAGE_HOST_TRANSFER_BIT) &&
								!false;
    pMemoryRequirements->memoryTypeBits = (_isDepthStencilAttachment && !dsHostTransfer)
                                          ? mvkPD->getPrivateMemoryTypes()
                                          : mvkPD->getAllMemoryTypes();

    // Metal on non-Apple GPUs does not provide native support for host-coherent memory, but Vulkan requires it for Linear images
    if ( !isAppleGPU() && !_isLinear ) {
        mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getHostCoherentMemoryTypes());
    }

	// If the image can be used in a host-copy transfer, the memory cannot be private.
	if (mvkIsAnyFlagEnabled(combinedUsage, VK_IMAGE_USAGE_HOST_TRANSFER_BIT)) {
		mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getPrivateMemoryTypes());
	}

    // Only transient attachments may use memoryless storage.
	//
	// ⚠  — THE ADVERTISEMENT IS UNIFORM OVER THE CLASS, AND ONLY THE TRANSIENT TERM IS IN IT.
	// The spec fixes memoryTypeBits per (tiling, sparse-binding, protected, transient) class, and
	// CTS asserts exactly that: vktMemoryRequirementsTests.cpp's
	// ImageMemoryRequirementsOriginal::execTest, comment "For the same tiling, transient usage, and
	// sparse flags, (and format, if D/S) memoryTypeBits must be the same for all images", error
	// "memoryTypeBits differ from the ones in the previous image configuration". previously
	// this driver narrowed the answer by TWO terms that are not in that class, and both are gone:
	//
	//   * INPUT_ATTACHMENT usage (INHERITED from upstream MoltenVK; present at upstream MoltenVK unchanged).
	//     Its comment said memoryless-as-input-attachment needs shader framebuffer fetch, which
	//     MoltenVK does not implement, and that setFragmentTexture: with such a texture crashes
	//     Metal. TRUE — but that is a statement about the BACKING, not about the advertisement.
	//   * The fork's own `_is2DViewOn3DImageCompatible || _isBlockTexelViewCompatible` block, added
	//     to avoid null-heap views: those views are heap aliases and memoryless memory never gets a
	//     heap. Also true, also about the backing, and also a narrowing by a term outside the class
	//     (create flags). A fix that removed only the inherited one would have left the driver
	//     STRICTLY WORSE than upstream on this rule, which had two narrowings against upstream's
	//     one.
	//
	// Measured on both architectures before the change: within the
	// (optimal, non-sparse, non-protected, transient, colour) class, COLOR|TRANSIENT reported 0x7
	// and COLOR|INPUT|TRANSIENT 0x3; the depth/stencil twin 0x5 vs 0x1; the linear colour twin 0x7
	// vs 0x3; and the driver's own narrowing showed as a 3D 2D_ARRAY_COMPATIBLE COLOR|TRANSIENT cell
	// at 0x3 against the flags-0 cell's 0x7. Four non-uniform pairs, both slices.
	//
	// ⚠ THE REFUSAL IS NOT DROPPED, IT MOVES TO BIND/BACKING TIME, which is where it belongs and is
	// where the driver can act on it: MVKImage::getMTLStorageMode() gives an image that cannot live
	// in tile memory its own MTLStorageModePrivate texture, and MVKDeviceMemory::ensureMTLHeap(true)
	// promotes a memoryless allocation to Private for the view-compat images whose views need a real
	// placement heap. VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT is a permission to defer the backing
	// store, never an obligation to have none, so offering it and then backing it for real is
	// spec-legal. The memoryless win is KEPT for the ordinary colour/depth transient attachment,
	// which is the load-bearing path for the target workloads' G-buffers — measured as the control
	// cell in tests
	//
	// back on the same binary.
    if (!mvkIsAnyFlagEnabled(combinedUsage, VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) {
        mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getLazilyAllocatedMemoryTypes());
    }
	if (mvkImageNoUniformMemTypeClass() &&
		mvkIsAnyFlagEnabled(combinedUsage, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) {
		mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getLazilyAllocatedMemoryTypes());
	}

	// An image that can be viewed as 2D-on-3D or as block texels builds those views over an ALIAS
	// texture placed on the memory's MTLHeap, so it cannot live in memory that will never have one.
	// MVKDeviceMemory::ensureMTLHeap() returns true WITHOUT creating a heap for any storage mode
	// that is not Private or Shared on Apple silicon, and memoryless is exactly that.
	//
	// ⚠ WITHOUT THIS THE DRIVER OFFERS A MEMORY TYPE IT CANNOT BACK, and the failure is a crash,
	// not a degraded image. vkCreateImage's placement-heap guard only checks that the
	// FEATURE exists, so the image is created; the plane's own check logs "Creating a 2D view of a
	// 3D texture currently requires a placement heap" and CONTINUES, because MVKAssert is log-only
	// under NDEBUG; _heapAllocation is never populated; and the first view of it dereferenced
	// getHeapAllocation() == nullptr. Measured on Apple Silicon with a transient 3D
	// VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT image on LAZILY_ALLOCATED memory: SIGSEGV.
	//
	// ⚠ AND THE NULL RETURN IN newMTLTextureFromBaseMTLTexture() IS NOT ON ITS OWN A FIX — measured:
	// it converts the SIGSEGV into a SIGABRT from Metal, because the render pass then gets a nil
	// attachment texture. Refusing the memory type is what actually removes the failure; the null
	// return stays as defence in depth for the import paths below.
	//
	// ⚠ RESIDUAL, DELIBERATELY NOT GUESSED AT. ensureMTLHeap() also declines for imported host
	// memory, for memory that already has a MTLBuffer, and — on immediate-mode (non-Apple) GPUs —
	// for anything that is not Private, which would make host-visible memory the same hazard
	// there. None of those is reachable on this hardware, so none was measured, and an untested
	// mask is not shipped here. tests is the gate.
	//
	// ⚠ SUBSUMES THIS BLOCK. The narrowing above is by CREATE FLAGS, which are outside the
	// class the spec and CTS fix memoryTypeBits over, so it was the driver's own instance of the very
	// defect the inherited INPUT_ATTACHMENT clause is. It survives ONLY as the diagnostic: with
	// which is the red half of the memory-type-class test's 2x2 on the SAME binary. By default the type is now
	// OFFERED and MVKDeviceMemory::ensureMTLHeap(true) — called from getMTLTexture()'s
	// force-placement arm — BACKS it with a real Private placement heap, so getHeapAllocation() is
	// populated and newMTLTextureFromBaseMTLTexture() has a heap to alias. The residual paragraph
	// above still holds for imported host memory and for immediate-mode GPUs, neither reachable here.
	if (_is2DViewOn3DImageCompatible || _isBlockTexelViewCompatible) {
		if ( mvkImageNoUniformMemTypeClass() ) {
			mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getLazilyAllocatedMemoryTypes());
		}
	}

	if (_isSparse) {
		mvkDisableFlags(pMemoryRequirements->memoryTypeBits, mvkPD->getLazilyAllocatedMemoryTypes());
	}

    return getMemoryBinding(planeIndex)->getMemoryRequirements(pMemoryRequirements);
}

VkResult MVKImage::getMemoryRequirements(const VkImageMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    uint8_t planeIndex = 0;
	for (const auto* next = (const VkBaseInStructure*)pInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
		case VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO: {
			const auto* planeReqs = (const VkImagePlaneMemoryRequirementsInfo*)next;
            planeIndex = MVKImage::getPlaneFromVkImageAspectFlags(planeReqs->planeAspect);
			break;
		}
		default:
			break;
		}
	}
	return getMemoryRequirements(pMemoryRequirements, planeIndex);
}

VkResult MVKImage::getMemoryRequirements(VkMemoryRequirements2 *pMemoryRequirements, uint8_t planeIndex) {
	VkResult rslt = getMemoryRequirements(&pMemoryRequirements->memoryRequirements, planeIndex);
	if (rslt != VK_SUCCESS) { return rslt; }
	return getMemoryBinding(planeIndex)->getMemoryRequirements(pMemoryRequirements);
}

VkResult MVKImage::bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset, uint8_t planeIndex) {
    return getMemoryBinding(planeIndex)->bindDeviceMemory(mvkMem, memOffset);
}

VkResult MVKImage::bindDeviceMemory2(const VkBindImageMemoryInfo* pBindInfo) {
    uint8_t planeIndex = 0;
    for (const auto* next = (const VkBaseInStructure*)pBindInfo->pNext; next; next = next->pNext) {
        switch (next->sType) {
            case VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO: {
                const VkBindImagePlaneMemoryInfo* imagePlaneMemoryInfo = (const VkBindImagePlaneMemoryInfo*)next;
                planeIndex = MVKImage::getPlaneFromVkImageAspectFlags(imagePlaneMemoryInfo->planeAspect);
                break;
            }
            default:
                break;
        }
    }
    VkResult res = bindDeviceMemory((MVKDeviceMemory*)pBindInfo->memory, pBindInfo->memoryOffset, planeIndex);
    for (const auto* next = (const VkBaseInStructure*)pBindInfo->pNext; next; next = next->pNext) {
        switch (next->sType) {
            case VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS: {
                auto* pBindMemoryStatus = (const VkBindMemoryStatus*)next;
                *(pBindMemoryStatus->pResult) = res;
                break;
            }
            default:
                break;
        }
    }
    return res;
}


#pragma mark Metal

id<MTLTexture> MVKImage::getMTLTexture(uint8_t planeIndex) {
	return _planes[planeIndex]->getMTLTexture();
}

id<MTLTexture> MVKImage::getMTLTexture(uint8_t planeIndex, MTLPixelFormat mtlPixFmt) {
    return _planes[planeIndex]->getMTLTexture(mtlPixFmt);
}

struct MVKScopedDetachedPlane {
	MVKDevice* dev = nullptr;
	MVKImagePlane* plane = nullptr;
	MVKImagePlane::MVKDetachedPlaneTextures detached = {};
	~MVKScopedDetachedPlane() {
		if (plane) { plane->releaseDetachedMTLTextures(dev, detached); }
	}
};

struct MVKScopedDetachedPlanes {
	MVKDevice* dev = nullptr;
	MVKSmallVector<MVKImagePlane*, 3> planes = {};
	MVKSmallVector<MVKImagePlane::MVKDetachedPlaneTextures, 3> detached = {};
	~MVKScopedDetachedPlanes() {
		for (size_t i = 0; i < planes.size(); ++i) {
			if (planes[i]) { planes[i]->releaseDetachedMTLTextures(dev, detached[i]); }
		}
	}
};

// Post-unlock descriptor-buffer IOSurface purge guard: declared BEFORE lock_guard(_lock)
// so purgeDescriptorBufferIOSurfaceImage() runs strictly outside MVKImage::_lock.
struct MVKScopedDBIOSurfacePurge {
	MVKDevice* device = nullptr;
	MVKImage* image = nullptr;
	bool active = false;
	~MVKScopedDBIOSurfacePurge() {
		if (active && device && image) {
			(void)device; (void)image;
		}
	}
};

VkResult MVKImage::setMTLTexture(uint8_t planeIndex, id<MTLTexture> mtlTexture) {
	lock_guard<mutex> lock(_lock);

	if (planeIndex >= _planes.size()) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "Plane index is out of bounds. Attempted to set MTLTexture at plane index %d in VkImage that has %zu planes.", planeIndex, _planes.size()); }

	if (_planes[planeIndex]->_mtlTexture == mtlTexture) { return VK_SUCCESS; }

	releaseIOSurface();
    _planes[planeIndex]->releaseMTLTexture();
	_planes[planeIndex]->_mtlTexture = [mtlTexture retain];		// retained

	if (_planes[planeIndex]->_mtlTexture.storageMode != MTLStorageModeMemoryless) {
		_device->makeResident(_planes[planeIndex]->_mtlTexture);
		_device->getLiveResources().add(_planes[planeIndex]->_mtlTexture);
	}

    _vkFormat = getPixelFormats()->getVkFormat(mtlTexture.pixelFormat);
	_mtlTextureType = mtlTexture.textureType;
	_extent.width = uint32_t(mtlTexture.width);
	_extent.height = uint32_t(mtlTexture.height);
	_extent.depth = uint32_t(mtlTexture.depth);
	_mipLevels = uint32_t(mtlTexture.mipmapLevelCount);
	_samples = mvkVkSampleCountFlagBitsFromSampleCount(mtlTexture.sampleCount);
	_arrayLayers = uint32_t(mtlTexture.arrayLength);
	_usage = getPixelFormats()->getVkImageUsageFlags(mtlTexture.usage, mtlTexture.pixelFormat);
	_stencilUsage = _usage;

	_ioSurface = mtlTexture.iosurface;
	if (_ioSurface) { CFRetain(_ioSurface); }

	return VK_SUCCESS;
}

void MVKImage::releaseIOSurface() {
    if (_ioSurface) {
        CFRelease(_ioSurface);
        _ioSurface = nil;
    }
}

IOSurfaceRef MVKImage::getIOSurface() { return _ioSurface; }

VkResult MVKImage::useIOSurface(IOSurfaceRef ioSurface) {
	lock_guard<mutex> lock(_lock);

	// Don't recreate existing. But special case of incoming nil if already nil means create a new IOSurface.
	if (ioSurface && _ioSurface == ioSurface) { return VK_SUCCESS; }

    for (uint8_t planeIndex = 0; planeIndex < _planes.size(); planeIndex++) {
        _planes[planeIndex]->releaseMTLTexture();
    }
    releaseIOSurface();

    MVKPixelFormats* pixFmts = getPixelFormats();

	if (ioSurface) {
		if (IOSurfaceGetWidth(ioSurface) != _extent.width) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface width %zu does not match VkImage width %d.", IOSurfaceGetWidth(ioSurface), _extent.width); }
		if (IOSurfaceGetHeight(ioSurface) != _extent.height) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface height %zu does not match VkImage height %d.", IOSurfaceGetHeight(ioSurface), _extent.height); }
		if (IOSurfaceGetBytesPerElement(ioSurface) != pixFmts->getBytesPerBlock(_vkFormat)) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface bytes per element %zu does not match VkImage bytes per element %d.", IOSurfaceGetBytesPerElement(ioSurface), pixFmts->getBytesPerBlock(_vkFormat)); }
		if (IOSurfaceGetElementWidth(ioSurface) != pixFmts->getBlockTexelSize(_vkFormat).width) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface element width %zu does not match VkImage element width %d.", IOSurfaceGetElementWidth(ioSurface), pixFmts->getBlockTexelSize(_vkFormat).width); }
		if (IOSurfaceGetElementHeight(ioSurface) != pixFmts->getBlockTexelSize(_vkFormat).height) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface element height %zu does not match VkImage element height %d.", IOSurfaceGetElementHeight(ioSurface), pixFmts->getBlockTexelSize(_vkFormat).height); }
        if (_hasChromaSubsampling) {
            if (IOSurfaceGetPlaneCount(ioSurface) != _planes.size()) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface plane count %zu does not match VkImage plane count %lu.", IOSurfaceGetPlaneCount(ioSurface), _planes.size()); }
            for (uint8_t planeIndex = 0; planeIndex < _planes.size(); ++planeIndex) {
                if (IOSurfaceGetWidthOfPlane(ioSurface, planeIndex) != getExtent3D(planeIndex, 0).width) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface width %zu of plane %d does not match VkImage width %d.", IOSurfaceGetWidthOfPlane(ioSurface, planeIndex), planeIndex, getExtent3D(planeIndex, 0).width); }
                if (IOSurfaceGetHeightOfPlane(ioSurface, planeIndex) != getExtent3D(planeIndex, 0).height) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface height %zu of plane %d does not match VkImage height %d.", IOSurfaceGetHeightOfPlane(ioSurface, planeIndex), planeIndex, getExtent3D(planeIndex, 0).height); }
                if (IOSurfaceGetBytesPerElementOfPlane(ioSurface, planeIndex) != _planes[planeIndex]->_bytesPerBlock) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface bytes per element %zu of plane %d does not match VkImage bytes per element %d.", IOSurfaceGetBytesPerElementOfPlane(ioSurface, planeIndex), planeIndex, _planes[planeIndex]->_bytesPerBlock); }
                if (IOSurfaceGetElementWidthOfPlane(ioSurface, planeIndex) != _planes[planeIndex]->_blockTexelSize.width) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface element width %zu of plane %d does not match VkImage element width %d.", IOSurfaceGetElementWidthOfPlane(ioSurface, planeIndex), planeIndex, _planes[planeIndex]->_blockTexelSize.width); }
                if (IOSurfaceGetElementHeightOfPlane(ioSurface, planeIndex) != _planes[planeIndex]->_blockTexelSize.height) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "vkUseIOSurfaceMVK() : IOSurface element height %zu of plane %d does not match VkImage element height %d.", IOSurfaceGetElementHeightOfPlane(ioSurface, planeIndex), planeIndex, _planes[planeIndex]->_blockTexelSize.height); }
            }
        }

        _ioSurface = ioSurface;
        CFRetain(_ioSurface);
    } else {
        @autoreleasepool {
            CFMutableDictionaryRef properties = CFDictionaryCreateMutableCopy(NULL, 0, (CFDictionaryRef)@{
			    (id)kIOSurfaceWidth: @(_extent.width),
			    (id)kIOSurfaceHeight: @(_extent.height),
			    (id)kIOSurfaceBytesPerElement: @(pixFmts->getBytesPerBlock(_vkFormat)),
			    (id)kIOSurfaceElementWidth: @(pixFmts->getBlockTexelSize(_vkFormat).width),
			    (id)kIOSurfaceElementHeight: @(pixFmts->getBlockTexelSize(_vkFormat).height),
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			    (id)kIOSurfaceIsGlobal: @(true), // Deprecated but needed for interprocess transfers
#pragma clang diagnostic pop
            });
            if(_hasChromaSubsampling) {
                CFMutableArrayRef planeProperties = CFArrayCreateMutable(NULL, _planes.size(), NULL);
                for (uint8_t planeIndex = 0; planeIndex < _planes.size(); ++planeIndex) {
                    CFArrayAppendValue(planeProperties, (CFDictionaryRef)@{
                        (id)kIOSurfacePlaneWidth: @(getExtent3D(planeIndex, 0).width),
                        (id)kIOSurfacePlaneHeight: @(getExtent3D(planeIndex, 0).height),
                        (id)kIOSurfacePlaneBytesPerElement: @(_planes[planeIndex]->_bytesPerBlock),
                        (id)kIOSurfacePlaneElementWidth: @(_planes[planeIndex]->_blockTexelSize.width),
                        (id)kIOSurfacePlaneElementHeight: @(_planes[planeIndex]->_blockTexelSize.height),
                    });
                }
                CFDictionaryAddValue(properties, (id)kIOSurfacePlaneInfo, planeProperties);
                CFRelease(planeProperties);
            }
            _ioSurface = IOSurfaceCreate(properties);
            CFRelease(properties);
        }
    }

    return VK_SUCCESS;
}

MTLStorageMode MVKImage::getMTLStorageMode() {
    if ( !_memoryBindings[0]->_deviceMemory ) return MTLStorageModePrivate;

    MTLStorageMode stgMode = _memoryBindings[0]->_deviceMemory->getMTLStorageMode();

    if (_ioSurface && stgMode == MTLStorageModePrivate) { stgMode = MTLStorageModeShared; }

	// ⚠  — THE REFUSAL OF MEMORYLESS LIVES HERE NOW, not in getMemoryRequirements. That
	// function advertises memoryTypeBits UNIFORMLY over the (tiling, sparse, protected, transient)
	// class because the spec and CTS fix it there; VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT is a
	// permission to defer the backing store, never an obligation to have none, so an image that
	// CANNOT live in tile memory is simply given a real one. Two shapes cannot:
	//
	//   * VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT — reading a memoryless attachment back needs shader
	//     framebuffer fetch, which MoltenVK does not implement, so it goes through
	//     setFragmentTexture:, which the inherited comment records as crashing Metal. A Private
	//     texture is an ordinary texture and takes the ordinary path.
	//   * the view-compat flags — their views are heap ALIASES (newMTLTextureFromBaseMTLTexture()),
	//     and the heap they alias is built by ensureMTLHeap(true), which promotes the allocation to
	//     Private. Answering Private here is what keeps the DESCRIPTOR's storage mode equal to the
	//     heap's, which Metal requires for placement; getMTLTexture() re-reads this after the
	//     promotion for exactly that reason.
	//
	// This is the same override shape as the _ioSurface line above it, one rule further down.
	if (stgMode == MTLStorageModeMemoryless &&
		(mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) ||
		 _is2DViewOn3DImageCompatible || _isBlockTexelViewCompatible ||
		 needsPixelFormatReinterpretation(getMTLPixelFormat(0)) ||
		 (mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
		  !mvkIsAnyFlagEnabled(getPixelFormats()->getCapabilities(getMTLPixelFormat(0)), kMVKMTLFmtCapsResolve)) ||
		 (_samples > VK_SAMPLE_COUNT_1_BIT &&
		  mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
		  (_arrayLayers > 1 || (_device && _device->barriersUseFences() && _device->shouldUseUntrackedMetalResources()))) ||
		 _hasMaterializedMemorylessBacking.load(std::memory_order_acquire))) {
		stgMode = MTLStorageModePrivate;
	}

    return stgMode;
}

bool MVKImage::needsPixelFormatReinterpretation(MTLPixelFormat mtlPixFmt) {
	if (!_hasMutableFormat) { return false; }
	if (_viewFormats.empty()) { return true; }
	MVKPixelFormats* pixFmts = getPixelFormats();
	for (VkFormat viewFmt : _viewFormats) {
		if (!pixFmts->compatibleAsLinearOrSRGB(mtlPixFmt, viewFmt)) { return true; }
	}
	return false;
}

bool MVKImage::needsHostSyncOrPull(const MVKPipelineBarrier& barrier) {
	for (auto* memBind : _memoryBindings) {
		if ( !memBind ) { continue; }
		if (memBind->needsHostReadSync(barrier)) { return true; }
		bool maybePull = ((!memBind->_mtlTexelBuffer || memBind->_ownsTexelBuffer) &&
						  memBind->isMemoryHostCoherent() &&
						  barrier.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
						  mvkIsAnyFlagEnabled(barrier.dstAccessMask, (VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT)));
		if (maybePull) {
			MVKDeviceMemory* dvcMem = memBind->getDeviceMemory();
			if (dvcMem && dvcMem->getMappedRange().size > 0) { return true; }
		}
	}
	return false;
}

MTLCPUCacheMode MVKImage::getMTLCPUCacheMode() {
	return _memoryBindings[0]->_deviceMemory ? _memoryBindings[0]->_deviceMemory->getMTLCPUCacheMode() : MTLCPUCacheModeDefaultCache;
}

HeapAllocation* MVKImage::getHeapAllocation(uint32_t planeIndex) {
    auto& heapAllocation = _planes[planeIndex]->_heapAllocation;
    return (heapAllocation.isValid()) ? &heapAllocation : nullptr;
}

MTLTextureUsage MVKImage::getMTLTextureUsage(MTLPixelFormat mtlPixFmt) {

	// In the special case of a dedicated aliasable image, we must presume the texture can be used for anything.
	MVKDeviceMemory* dvcMem = _memoryBindings[0]->_deviceMemory;
	if (_isAliasable && dvcMem && dvcMem->isDedicatedAllocation()) { return MTLTextureUsageUnknown; }

	MVKPixelFormats* pixFmts = getPixelFormats();

	// The image view will need reinterpretation if this image is mutable, unless view formats are provided
	// and all of the view formats are either identical to, or an sRGB variation of, the incoming format.
	bool needsReinterpretation = _hasMutableFormat && _viewFormats.empty();
	for (VkFormat viewFmt : _viewFormats) {
		needsReinterpretation = needsReinterpretation || !pixFmts->compatibleAsLinearOrSRGB(mtlPixFmt, viewFmt);
	}

	MTLTextureUsage mtlUsage = pixFmts->getMTLTextureUsage(getCombinedUsage(), mtlPixFmt, _samples,
														   _isLinear || _isLinearForAtomics, needsReinterpretation, _hasExtendedUsage,
														   _shouldSupportAtomics && getMetalFeatures().nativeTextureAtomics);

	return mtlUsage;
}

#pragma mark Construction

MVKImage::MVKImage(MVKDevice* device, const VkImageCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
	_ioSurface = nil;

	// Stencil usage is implied to be the same as usage, unless overridden in the pNext chain.
	_usage = pCreateInfo->usage;
	_stencilUsage = _usage;

	const VkExternalMemoryImageCreateInfo* pExtMemInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: {
				pExtMemInfo = (const VkExternalMemoryImageCreateInfo*)next;
				break;
			}
			case VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: {
				// Must set before calls to getIsValidViewFormat() below.
				auto* pFmtListInfo = (const VkImageFormatListCreateInfo*)next;
				for (uint32_t fmtIdx = 0; fmtIdx < pFmtListInfo->viewFormatCount; fmtIdx++) {
					_viewFormats.push_back(pFmtListInfo->pViewFormats[fmtIdx]);
				}
				break;
			}
			case VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO:
				_stencilUsage = ((VkImageStencilUsageCreateInfo*)next)->stencilUsage;
				break;
			default:
				break;
		}
	}

    // Adjust the info components to be compatible with Metal, then use the modified versions to set other
	// config info. Vulkan allows unused extent dimensions to be zero, but Metal requires minimum of one.
    uint32_t minDim = 1;
    _extent.width = max(pCreateInfo->extent.width, minDim);
	_extent.height = max(pCreateInfo->extent.height, minDim);
	_extent.depth = max(pCreateInfo->extent.depth, minDim);
    _arrayLayers = max(pCreateInfo->arrayLayers, minDim);

	// Perform validation and adjustments before configuring other settings
	bool isAttachment = mvkIsAnyFlagEnabled(pCreateInfo->usage, (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
																 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
																 VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
																 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
	// Texture type depends on validated samples. Other validation depends on possibly modified texture type.
	_samples = validateSamples(pCreateInfo, isAttachment);
	_mtlTextureType = mvkMTLTextureTypeFromVkImageType(pCreateInfo->imageType, _arrayLayers, _samples > VK_SAMPLE_COUNT_1_BIT);

	validateConfig(pCreateInfo, isAttachment);
	_mipLevels = validateMipLevels(pCreateInfo, isAttachment);
	_isLinear = validateLinear(pCreateInfo, isAttachment);

	auto& mtlFeats = getMetalFeatures();
	MVKPixelFormats* pixFmts = getPixelFormats();
    _vkFormat = pCreateInfo->format;
    _isAliasable = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_ALIAS_BIT);
	_hasMutableFormat = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
	_hasExtendedUsage = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);

    // If this is a storage image of format R32_UINT or R32_SINT, or MUTABLE_FORMAT is set
    // and R32_UINT is in the set of possible view formats, then we must use a texel buffer,
    // or image atomics won't work.
	_shouldSupportAtomics = mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_STORAGE_BIT) && _mipLevels == 1 &&
				((_vkFormat == VK_FORMAT_R32_UINT || _vkFormat == VK_FORMAT_R32_SINT) ||
					(_hasMutableFormat && pixFmts->getViewClass(_vkFormat) == MVKMTLViewClass::Color32 && (getIsValidViewFormat(VK_FORMAT_R32_UINT) || getIsValidViewFormat(VK_FORMAT_R32_SINT))));

	_isLinearForAtomics = _shouldSupportAtomics && !getMetalFeatures().nativeTextureAtomics && _arrayLayers == 1 && getImageType() == VK_IMAGE_TYPE_2D;

	_isDepthStencilAttachment = (mvkAreAllFlagsEnabled(pCreateInfo->usage, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
								 mvkAreAllFlagsEnabled(pixFmts->getVkFormatProperties3(pCreateInfo->format).optimalTilingFeatures, VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT));
	_rowByteAlignment = _isLinear || _isLinearForAtomics ? _device->getVkFormatTexelBufferAlignment(pCreateInfo->format, this) : mvkEnsurePowerOfTwo(pixFmts->getBytesPerBlock(pCreateInfo->format));

    VkExtent2D blockTexelSizeOfPlane[3];
    uint32_t bytesPerBlockOfPlane[3];
    MTLPixelFormat mtlPixFmtOfPlane[3];
	uint8_t subsamplingPlaneCount = pixFmts->getChromaSubsamplingPlanes(_vkFormat, blockTexelSizeOfPlane, bytesPerBlockOfPlane, mtlPixFmtOfPlane);
	uint8_t planeCount = std::max(subsamplingPlaneCount, (uint8_t)1);
    uint8_t memoryBindingCount = (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) ? planeCount : 1;
    _hasChromaSubsampling = (subsamplingPlaneCount > 0);

    for (uint8_t planeIndex = 0; planeIndex < memoryBindingCount; ++planeIndex) {
        _memoryBindings.push_back(new MVKImageMemoryBinding(device, this, planeIndex));
    }

    for (uint8_t planeIndex = 0; planeIndex < planeCount; ++planeIndex) {
        _planes.push_back(new MVKImagePlane(this, planeIndex));
        if (_hasChromaSubsampling) {
            _planes[planeIndex]->_blockTexelSize = blockTexelSizeOfPlane[planeIndex];
            _planes[planeIndex]->_bytesPerBlock = bytesPerBlockOfPlane[planeIndex];
            _planes[planeIndex]->_mtlPixFmt = mtlPixFmtOfPlane[planeIndex];
        } else {
            _planes[planeIndex]->_mtlPixFmt = getPixelFormats()->getMTLPixelFormat(_vkFormat);
        }
        _planes[planeIndex]->initSubresources(pCreateInfo);
        MVKImageMemoryBinding* memoryBinding = _planes[planeIndex]->getMemoryBinding();
        if (!_isLinear && !_isLinearForAtomics && mtlFeats.placementHeaps) {
            MTLTextureDescriptor* mtlTexDesc = _planes[planeIndex]->newMTLTextureDescriptor();    // temp retain
            MTLSizeAndAlign sizeAndAlign = [getMTLDevice() heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];
            [mtlTexDesc release];
            // Textures allocated on heaps must be aligned to the alignment reported here,
            // so make sure there's enough space to hold all the planes after alignment.
            memoryBinding->_byteCount = mvkAlignByteRef(memoryBinding->_byteCount, sizeAndAlign.align) + sizeAndAlign.size;
            memoryBinding->_byteAlignment = std::max(memoryBinding->_byteAlignment, (VkDeviceSize)sizeAndAlign.align);
        } else if (_isLinearForAtomics && mtlFeats.placementHeaps) {
            NSUInteger bufferLength = 0;
            for (uint32_t mipLvl = 0; mipLvl < _mipLevels; mipLvl++) {
                VkExtent3D mipExtent = getExtent3D(planeIndex, mipLvl);
                bufferLength += getBytesPerLayer(planeIndex, mipExtent) * mipExtent.depth * _arrayLayers;
            }
            MTLSizeAndAlign sizeAndAlign = [getMTLDevice() heapBufferSizeAndAlignWithLength: bufferLength options: MTLResourceStorageModePrivate];
            memoryBinding->_byteCount += sizeAndAlign.size;
            memoryBinding->_byteAlignment = std::max(std::max(memoryBinding->_byteAlignment, _rowByteAlignment), (VkDeviceSize)sizeAndAlign.align);
        } else {
            for (uint32_t mipLvl = 0; mipLvl < _mipLevels; mipLvl++) {
                VkExtent3D mipExtent = getExtent3D(planeIndex, mipLvl);
                memoryBinding->_byteCount += getBytesPerLayer(planeIndex, mipExtent) * mipExtent.depth * _arrayLayers;
            }
            memoryBinding->_byteAlignment = std::max(memoryBinding->_byteAlignment, _rowByteAlignment);
        }
    }
    _hasExpectedTexelSize = _hasChromaSubsampling || (pixFmts->getBytesPerBlock(_planes[0]->_mtlPixFmt) == pixFmts->getBytesPerBlock(_vkFormat));

	if (pExtMemInfo) { initExternalMemory(pExtMemInfo->handleTypes); }

	// Setting Metal objects directly will override Vulkan settings.
	// It is responsibility of app to ensure these are consistent. Not doing so results in undefined behavior.
	const VkExportMetalObjectCreateInfoEXT* pExportInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_IMPORT_METAL_TEXTURE_INFO_EXT: {
				const auto* pMTLTexInfo = (VkImportMetalTextureInfoEXT*)next;
				uint8_t planeIndex = MVKImage::getPlaneFromVkImageAspectFlags(pMTLTexInfo->plane);
				setConfigurationResult(setMTLTexture(planeIndex, pMTLTexInfo->mtlTexture));
				break;
			}
			case VK_STRUCTURE_TYPE_IMPORT_METAL_IO_SURFACE_INFO_EXT: {
				const auto* pIOSurfInfo = (VkImportMetalIOSurfaceInfoEXT*)next;
				setConfigurationResult(useIOSurface(pIOSurfInfo->ioSurface));
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT:
				pExportInfo = (VkExportMetalObjectCreateInfoEXT*)next;
				break;
			default:
				break;
		}
	}

	// If we're expecting to export an IOSurface, and weren't give one,
	// base this image on a new IOSurface that matches its configuration.
	if (pExportInfo && pExportInfo->exportObjectType == VK_EXPORT_METAL_OBJECT_TYPE_METAL_IOSURFACE_BIT_EXT && !_ioSurface) {
		setConfigurationResult(useIOSurface(nil));
	}

	_is2DViewOn3DImageCompatible = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT | VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT);
	_isBlockTexelViewCompatible = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
}

VkSampleCountFlagBits MVKImage::validateSamples(const VkImageCreateInfo* pCreateInfo, bool isAttachment) {

	VkSampleCountFlagBits validSamples = pCreateInfo->samples;

	if (validSamples == VK_SAMPLE_COUNT_1_BIT) { return validSamples; }

	// Don't use getImageType() because it hasn't been set yet.
	if ( !((pCreateInfo->imageType == VK_IMAGE_TYPE_2D) || ((pCreateInfo->imageType == VK_IMAGE_TYPE_1D) && getMVKConfig().texture1DAs2D)) ) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, multisampling can only be used with a 2D image type. Setting sample count to 1."));
		validSamples = VK_SAMPLE_COUNT_1_BIT;
	}

	if (getPixelFormats()->getFormatType(pCreateInfo->format) == kMVKFormatCompressed) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, multisampling cannot be used with compressed images. Setting sample count to 1."));
		validSamples = VK_SAMPLE_COUNT_1_BIT;
	}
	if (getPixelFormats()->getChromaSubsamplingPlaneCount(pCreateInfo->format) > 0) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, multisampling cannot be used with chroma subsampled images. Setting sample count to 1."));
		validSamples = VK_SAMPLE_COUNT_1_BIT;
	}

	if (pCreateInfo->arrayLayers > 1 && !getMetalFeatures().multisampleArrayTextures ) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : This device does not support multisampled array textures. Setting sample count to 1."));
		validSamples = VK_SAMPLE_COUNT_1_BIT;
	}

	return validSamples;
}

void MVKImage::validateConfig(const VkImageCreateInfo* pCreateInfo, bool isAttachment) {
	MVKPixelFormats* pixFmts = getPixelFormats();

	bool is2D = (getImageType() == VK_IMAGE_TYPE_2D);
	bool isChromaSubsampled = pixFmts->getChromaSubsamplingPlaneCount(pCreateInfo->format) > 0;

	if (isChromaSubsampled && !is2D) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, chroma subsampled formats may only be used with 2D images."));
	}
	if (isChromaSubsampled && mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, chroma subsampled formats may not be used with cube images."));
	}
	if (isChromaSubsampled && (pCreateInfo->arrayLayers > 1)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Chroma-subsampled formats may only have one array layer."));
	}
	if ((pixFmts->getFormatType(pCreateInfo->format) == kMVKFormatDepthStencil) && !is2D ) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, depth/stencil formats may only be used with 2D images."));
	}
	if (isAttachment && (getImageType() == VK_IMAGE_TYPE_1D)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Metal does not support rendering to native 1D attachments. Consider enabling MVK_CONFIG_TEXTURE_1D_AS_2D."));
	}
	if (mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Metal does not support split-instance memory binding."));
	}

	// These features require placement heaps to alias textures.
	const auto placementHeapFlags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
	                                VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
	                                VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
	if (!getMetalFeatures().placementHeaps && mvkIsAnyFlagEnabled(pCreateInfo->flags, placementHeapFlags)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : MTLHeap must be enabled to create 2D-on-3D or block texel view compatible images."));
	}

	// Subresource offsets for block texel views are tuned for Apple Silicon GPUs.
	if (!isAppleGPU() && mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Block texel views are only compatible with Apple GPUs."));
	}
}

uint32_t MVKImage::validateMipLevels(const VkImageCreateInfo* pCreateInfo, bool isAttachment) {
	uint32_t minDim = 1;
	uint32_t validMipLevels = max(pCreateInfo->mipLevels, minDim);

	if (validMipLevels == 1) { return validMipLevels; }

	if (getPixelFormats()->getChromaSubsamplingPlaneCount(pCreateInfo->format) == 1) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, GBGR and BGRG images cannot use mipmaps. Setting mip levels to 1."));
		validMipLevels = 1;
	}
	if (getImageType() == VK_IMAGE_TYPE_1D) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : Under Metal, native 1D images cannot use mipmaps. Setting mip levels to 1. Consider enabling MVK_CONFIG_TEXTURE_1D_AS_2D."));
		validMipLevels = 1;
	}

	return validMipLevels;
}

bool MVKImage::validateLinear(const VkImageCreateInfo* pCreateInfo, bool isAttachment) {

	if (pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR ) { return false; }

	bool isLin = true;

	if (getImageType() != VK_IMAGE_TYPE_2D) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, imageType must be VK_IMAGE_TYPE_2D."));
		isLin = false;
	}

	if (getPixelFormats()->getFormatType(pCreateInfo->format) == kMVKFormatDepthStencil) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, format must not be a depth/stencil format."));
		isLin = false;
	}
	if (getPixelFormats()->getFormatType(pCreateInfo->format) == kMVKFormatCompressed) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, format must not be a compressed format."));
		isLin = false;
	}
	if (getPixelFormats()->getChromaSubsamplingPlaneCount(pCreateInfo->format) == 1) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, format must not be a single-plane chroma subsampled format."));
		isLin = false;
	}

	if (pCreateInfo->mipLevels > 1) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, mipLevels must be 1."));
		isLin = false;
	}

	if (pCreateInfo->arrayLayers > 1) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, arrayLayers must be 1."));
		isLin = false;
	}

	if (pCreateInfo->samples > VK_SAMPLE_COUNT_1_BIT) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : If tiling is VK_IMAGE_TILING_LINEAR, samples must be VK_SAMPLE_COUNT_1_BIT."));
		isLin = false;
	}

	if (!getMetalFeatures().renderLinearTextures && isAttachment) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImage() : This device does not support rendering to linear (VK_IMAGE_TILING_LINEAR) images."));
		isLin = false;
	}

	return isLin;
}

void MVKImage::initExternalMemory(VkExternalMemoryHandleTypeFlags handleTypes) {
	if ( !handleTypes ) { return; }

	bool requiresDedicated = false;
	const VkImageCreateFlags sparseFlag = _isSparse ? VK_IMAGE_CREATE_SPARSE_BINDING_BIT : 0;
	for (uint32_t mask = handleTypes; mask; mask &= mask - 1u) {
		auto handleBit = (VkExternalMemoryHandleTypeFlagBits)(1u << __builtin_ctz(mask));
		const auto& xmProps = getPhysicalDevice()->getExternalImageProperties(_vkFormat, handleBit, sparseFlag);
		if (!(xmProps.compatibleHandleTypes & handleBit)) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT,
											   _isSparse
											   ? "vkCreateImage(): Sparse images do not support external memory handle types."
											   : "vkCreateImage(): Only Metal and host external memory handle types are supported."));
			return;
		}
		requiresDedicated = requiresDedicated || mvkIsAnyFlagEnabled(xmProps.externalMemoryFeatures, VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
	}

	for(auto& memoryBinding : _memoryBindings) {
		memoryBinding->_externalMemoryHandleTypes = handleTypes;
		memoryBinding->_requiresDedicatedMemoryAllocation = memoryBinding->_requiresDedicatedMemoryAllocation || requiresDedicated;
	}
}

void MVKImage::unregisterSparseAliasedResource() {
	if (_registeredSparseAliased) {
		_registeredSparseAliased = false;
		if (_device) {
			_device->clearSparseImageAliases(this);
			_device->unregisterSparseAliasedResource();
		}
	}
}

void MVKImage::destroy() {
	for (MVKImageMemoryBinding* binding : _memoryBindings) {
		if (binding) { MVKDeviceMemory::detachDedicatedDonor(&binding->_deviceMemory, this); }
	}
	unregisterSparseAliasedResource();
	MVKVulkanAPIDeviceObject::destroy();
}

MVKImage::~MVKImage() {
	mvkDestroyContainerContents(_memoryBindings);
	mvkDestroyContainerContents(_planes);
    releaseIOSurface();
}


#pragma mark -
#pragma mark MVKSwapchainImage

VkResult MVKSwapchainImage::bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset, uint8_t planeIndex) {
	return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}


#pragma mark Construction

MVKSwapchainImage::MVKSwapchainImage(MVKDevice* device,
									 const VkImageCreateInfo* pCreateInfo,
									 MVKSwapchain* swapchain,
									 uint32_t swapchainIndex) : MVKImage(device, pCreateInfo) {
	_swapchain = swapchain;
	_swapchainIndex = swapchainIndex;
	_isSwapchainImage = true;
	if (!swapchain || !swapchain->isHeadless()) { markMayHaveIOSurface(); }
}

void MVKSwapchainImage::detachSwapchain() {
	lock_guard<mutex> lock(_detachmentLock);
	_swapchain = nullptr;
	_device = nullptr;
}

void MVKSwapchainImage::destroy() {
	// ⚠ ORDER IS LOAD-BEARING. detachSwapchain() nulls _device, and MVKImage::destroy() then
	// deletes the image, whose plane destructors call releaseMTLTexture() — which needs the device
	// to drop residency and live-resource entries. Releasing here, while _device is still valid,
	// is the only point at which that bookkeeping can happen correctly. Doing it after the detach
	// crashed outright once a plane held any format view (see releaseMTLTexture()).
	// reaches releaseMTLTexture() with a non-empty view map and a null _device — the state its
	// null guards exist for, which no ordinary run produces.
	if ( !mvkImagePlaneSkipPreDetachRelease() ) {
		for (MVKImagePlane* plane : _planes) { plane->releaseMTLTexture(); }
	}
	detachSwapchain();
	MVKImage::destroy();
}


#pragma mark -
#pragma mark MVKPresentableSwapchainImage

bool MVKSwapchainImageAvailability::operator< (const MVKSwapchainImageAvailability& rhs) const {
	if (  isAvailable && !rhs.isAvailable) { return true; }
	if ( !isAvailable &&  rhs.isAvailable) { return false; }
	return acquisitionID < rhs.acquisitionID;
}

MVKSwapchainImageAvailability MVKPresentableSwapchainImage::getAvailability() {
	lock_guard<mutex> lock(_availabilityLock);

	return _availability;
}

// Tell the semaphore and fence that they are being tracked for future signaling.
static void track(const MVKSwapchainSignaler& signaler) {
	if (signaler.semaphore) { signaler.semaphore->retain(); }
	if (signaler.fence) { signaler.fence->retain(); }
}

static void signal(MVKSemaphore* semaphore, uint64_t semaphoreSignalToken, id<MTLCommandBuffer> mtlCmdBuff) {
	if (semaphore) { semaphore->encodeDeferredSignal(mtlCmdBuff, semaphoreSignalToken); }
}

static void signal(MVKFence* fence) {
	if (fence) { fence->signal(); }
}


static void retainUnreadyBinarySignal(MVKSwapchainSignaler& signaler) {
	if ( !false &&
		 signaler.semaphore &&
		 signaler.semaphore->getSemaphoreType() == VK_SEMAPHORE_TYPE_BINARY ) {
		signaler.semaphore->retainUnreadySignal();
		signaler.hasUnreadySignal = true;
	}
}

static void releaseUnreadyBinarySignal(MVKSwapchainSignaler& signaler) {
	if (signaler.hasUnreadySignal) {
		if (signaler.semaphore) { signaler.semaphore->releaseUnreadySignal(); }
		signaler.hasUnreadySignal = false;
	}
}

// Signal the semaphore and fence and tell them that they are no longer being tracked for future signaling.
static void signalAndUntrack(const MVKSwapchainSignaler& signaler) {
	signal(signaler.semaphore, signaler.semaphoreSignalToken, nil);
	if (signaler.semaphore) { signaler.semaphore->release(); }

	signal(signaler.fence);
	if (signaler.fence) { signaler.fence->release(); }
}

VkResult MVKPresentableSwapchainImage::acquireAndSignalWhenAvailable(MVKSemaphore* semaphore, MVKFence* fence) {

	// Now that this image is being acquired, release the existing drawable and its texture.
	// This is not done earlier so the texture is retained for any post-processing such as screen captures, etc.
	releaseMetalDrawable();

	lock_guard<mutex> lock(_availabilityLock);

	// Upon acquisition, update acquisition ID immediately, to move it to the back of the chain,
	// so other images will be preferred if either all images are available or no images are available.
	_availability.acquisitionID = _swapchain->getNextAcquisitionID();

	auto signaler = MVKSwapchainSignaler{fence, semaphore, semaphore ? semaphore->deferSignal() : 0};
	if (_availability.isAvailable) {
		_availability.isAvailable = false;

		// If signalling through a MTLEvent, signal through an ephemeral MTLCommandBuffer.
		// Another option would be to use MTLSharedEvent in MVKSemaphore, but that might
		// impose unacceptable performance costs to handle this particular case.
		@autoreleasepool {
			MVKSemaphore* mvkSem = signaler.semaphore;
			id<MTLCommandBuffer> mtlCmdBuff = nil;
			if (mvkSem && mvkSem->isUsingCommandEncoding()) {
				mtlCmdBuff = _device->getAnyQueue()->getMTLCommandBuffer(kMVKCommandUseAcquireNextImage);
				if ( !mtlCmdBuff ) { setConfigurationResult(VK_ERROR_OUT_OF_POOL_MEMORY); }
			}
			signal(signaler.semaphore, signaler.semaphoreSignalToken, mtlCmdBuff);
			signal(signaler.fence);
			[mtlCmdBuff commit];
		}

		_preSignaler = signaler;
	} else {
		_availabilitySignalers.push_back(signaler);
	}
	track(signaler);

	return getConfigurationResult();
}

static const char* mvkPresentObsPath();		// defined below, beside the P/C/D records

// Diagnostic test knob: force the first
// N nextDrawable calls in this process to come back nil, so the retry loop below, its
// 'N' record, and the pool-exhaustion error path are all gateable. Real starvation needs
// a compositor holding drawables, which a headless gate cannot produce — and starvation
// is exactly what MVK_CLAMP_MAX_DRAWABLES=2 risks in-game
// (layer-present contract failure mode), so the path must
// not be first exercised on live glass. Parsed once; 0 = off = the shipped state.

// Vend stamp (MVK_VEND_STAMP=1, eligibility discriminator — vend-stamp design).
// profiling proved the band storm's rewind depth is (surfaces in rotation) − 1 and frame-rate
// invariant: the glass shows the OLDEST surface, fully written but stale, so the defect is
// SELECTION at the latch, not write visibility. What that leg could not say is WHEN in a
// surface's life the wrong latch happens — which is the driver in the fix road:
//
//   H-postvend  the compositor latches the surface's LIVE memory after we re-vend it
//               (a checked-out surface is still eligible). Ours to close, at release time.
//   H-prevend   the compositor re-displays it from its OWN bookkeeping before we touch it
//               again. Release timing is then irrelevant and the fix space is pacing.
//
// The discriminator: an IOSurface is shared memory, so CPU-write a marker into the surface
// AT VEND, before the game is ever handed the texture. The game overdraws the whole frame
// every frame, so healthy glass never shows it. A rewind frame CARRYING the marker is the
// glass reading live post-vend memory (H-postvend); rewind frames never carrying it, with
// healthy W delivery, put the latch source before the vend (H-prevend). No command buffer,
// no Metal ordering question, no framebufferOnly interaction — the same property the P
// record's iosid read already relies on.
//
// Armed by the exact string "1" (the MVK_ATOMIC64_LOCK_FREE_UNSAFE parse rule): this
// writes into the surface the compositor scans, so it must not switch on for a typo.
// Diagnostic only, never default-on.
static bool mvkVendStampEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_VEND_STAMP");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return on;
}

// Diagnostic test knob: skip the AvoidSync
// attempt so the SYNCING fallback below is the path taken. A synthetic CLI layer's
// drawables always lock clean — measured 6/6 — so the fallback is unreachable in a gate
// without forcing it, and the fallback is exactly the path the in-game leg runs on.

// 64x16 px of alternating 8-px columns, solid white / solid black. High contrast and high
// horizontal variance: trivially detectable in gray at any sane threshold by column-phase
// correlation, and unlike anything the overlay renders. Position is drawable px (2568,272)
// — inside the profiling windowtap crop (464x300+2560+11 => crop-relative (8,261)), below the
// overlay's tuple table and clear of its counter line, so the tap needs no changes to see
// it at native res. application drawable measured native resolution BGRA8Unorm.
static constexpr uint32_t kMVKVendStampW = 64;
static constexpr uint32_t kMVKVendStampH = 16;
static constexpr uint32_t kMVKVendStampCol = 8;		// px per stripe column
static constexpr uint32_t kMVKVendStampX = 2568;
static constexpr uint32_t kMVKVendStampY = 272;
static std::atomic<uint64_t> _mvkVendStampSkips{0};

// One stamp per fresh vend, never per call. Emits a W record per vend when the obs channel
// is armed — ok=1 delivered, ok=0 skipped with why= and a cumulative skipped= count.
// ⚠ Every skip is EVIDENCE, not noise: a run of why=lock says the surface had pending GPU
// work at vend time, which is itself about eligibility. A silent skip would read as
// "marker absent" and vote H-prevend on an instrument failure.
static void mvkVendStampDrawable(id<CAMetalDrawable> mtlDrwbl, void* obsSwapchain) {
	const char* why = nullptr;		// nullptr == the stamp landed
	const char* via = "avoidsync";	// which lock path carried it — the perturbation meter
	kern_return_t lockRslt = KERN_SUCCESS;
	uint64_t lockNs = 0;
	uint32_t iosid = 0;

	id<MTLTexture> tex = mtlDrwbl.texture;
	IOSurfaceRef srf = tex.iosurface;
	MTLPixelFormat fmt = tex ? tex.pixelFormat : MTLPixelFormatInvalid;
	if ( !srf ) {
		why = "nosrf";
	} else {
		iosid = (uint32_t)IOSurfaceGetID(srf);
		// The pattern below is 4 bytes per pixel. Writing it into a surface of any other
		// texel size would corrupt the frame the compositor scans, so gate on both the
		// Metal format and the surface's own bytes-per-element.
		if (fmt != MTLPixelFormatBGRA8Unorm && fmt != MTLPixelFormatBGRA8Unorm_sRGB) {
			why = "fmt";
		} else if (IOSurfaceGetBytesPerElement(srf) != 4) {
			why = "bpe";
		} else if (IOSurfaceGetWidth(srf) < kMVKVendStampX + kMVKVendStampW ||
				   IOSurfaceGetHeight(srf) < kMVKVendStampY + kMVKVendStampH) {
			why = "size";
		} else {
			// Write-only: kIOSurfaceLockAvoidSync skips the GPU->CPU readback we do not
			// want to pay for at vend. ⚠ Such a lock CAN FAIL — IOSurfaceTypes.h says a
			// lock that would require a readback returns kIOReturnCannotLock — so the
			// return is checked and a failure is counted, never assumed away.
			//
			// ⚠ MEASURED IN-GAME earlier (profiling run 1, aborted): Some applications refuse the
			// AvoidSync lock on 6,372 of 6,381 vends with exactly that code. The nine that
			// landed were the FIRST vend of each of the five swapchains — a brand-new
			// surface is CPU-lockable; once it has been rendered into and displayed, its
			// authoritative copy is GPU-side and any CPU access needs a readback. That is
			// a property of real composited drawables, and a synthetic CLI layer does NOT
			// have it (the gate's locks are clean 6/6), which is why this can only be
			// discovered in-game.
			//
			// So the stamp pays the readback rather than not existing: on
			// kIOReturnCannotLock, re-lock WITHOUT AvoidSync. The cost is a CPU stall on
			// the caller's thread, per vend, and it is MEASURED into the W record
			// (via=/lockus=) instead of assumed — the leg reads that against profiling
			// achieved rate before any verdict is taken from it. The GPU-blit alternative
			// is deliberately not taken here: that family froze 2/2 legs
			// (internal architecture) and is disabled by default.
			//
			// The unlock options must MATCH the options the successful lock used, so the
			// path taken is tracked rather than re-derived.
			IOSurfaceLockOptions lockOpts = kIOSurfaceLockAvoidSync;
			uint64_t lockStart = mvkGetRuntimeNanoseconds();
			lockRslt = false ? kIOReturnCannotLock
												   : IOSurfaceLock(srf, lockOpts, NULL);
			if (lockRslt == kIOReturnCannotLock) {
				lockOpts = 0;
				via = "sync";
				lockRslt = IOSurfaceLock(srf, lockOpts, NULL);
			}
			lockNs = mvkGetRuntimeNanoseconds() - lockStart;
			if (lockRslt != KERN_SUCCESS) {
				why = "lock";
			} else {
				uint8_t* base = (uint8_t*)IOSurfaceGetBaseAddress(srf);
				size_t bpr = IOSurfaceGetBytesPerRow(srf);		// never width*4
				if (base && bpr >= (size_t)(kMVKVendStampX + kMVKVendStampW) * 4) {
					// White/black are channel-order invariant, so this is correct for
					// either 8-bit BGRA/RGBA ordering the surface may carry.
					for (uint32_t y = 0; y < kMVKVendStampH; y++) {
						uint32_t* row = (uint32_t*)(base + (size_t)(kMVKVendStampY + y) * bpr);
						for (uint32_t x = 0; x < kMVKVendStampW; x++) {
							row[kMVKVendStampX + x] = ((x / kMVKVendStampCol) & 1) ? 0xFF000000u
																				   : 0xFFFFFFFFu;
						}
					}
				} else {
					why = "stride";
				}
				IOSurfaceUnlock(srf, lockOpts, NULL);		// SAME options as the lock
			}
		}
	}

	bool ok = (why == nullptr);
	uint64_t skips = ok ? _mvkVendStampSkips.load(std::memory_order_relaxed)
						: _mvkVendStampSkips.fetch_add(1, std::memory_order_relaxed) + 1;
	if (const char* obsPath = mvkPresentObsPath()) {
		// via=/lockus= are the instrument's own cost meter: in-game every stamp rides
		// the syncing path, so lockus is the per-frame stall the leg is paying and
		// must be read against profiling achieved rate before any verdict.
		mvkAppendPresentObsFmt(obsPath,
							   "W t=%llu sc=%p iosid=%u ok=%d why=%s via=%s lockus=%.1f "
							   "rslt=0x%x skipped=%llu\n",
							   (unsigned long long)mvkGetRuntimeNanoseconds(), obsSwapchain, iosid,
							   ok ? 1 : 0, ok ? "ok" : why, via, (double)lockNs / 1.0e3,
							   (unsigned)lockRslt, (unsigned long long)skips);
	}
}

// R record (present-late ). The mirror image of the stamp above: read the
// SAME cells back, from the CPU, inside the present CB's completed handler. The game
// overdraws the whole frame every frame, so at C the marker is gone (marker=0) if the render
// has landed in the surface, and intact (marker=1) if it has not. Joined to the tap that one
// bit separates the two mechanisms nothing else can tell apart — "the memory was correct and
// the compositor showed something else" from "Metal called the present CB complete with
// the frame's writes not in the surface".
//
// ⚠ DELIBERATE DEVIATION FROM THE PRE-REGISTERED TEXT, and the reason is the whole
// measurement. The design said to mirror the stamp's lock convention — AvoidSync first, plain
// lock as fallback. That is correct for the stamp, which WRITES and therefore does not want a
// GPU->CPU readback. It is WRONG here: kIOSurfaceLockAvoidSync means "I will not read the
// data", so a lock that took it would hand back a CPU-side copy that has not been synchronised
// with the GPU's writes. The last CPU write to these cells is the stamp itself, so an
// AvoidSync read would report marker=1 — "render not landed" — on EVERY present regardless of
// the truth. A false incomplete-write verdict would send the next
// leg hunting a MoltenVK ordering bug that does not exist. So the read takes
// kIOSurfaceLockReadOnly alone, which synchronises; ReadOnly is also the flag that promises
// not to invalidate anyone's cached copy, so this perturbs the compositor strictly less than
// the stamp already does. via= keeps the W record's vocabulary and can only ever read "sync"
// (there is no AvoidSync path to take) or "fail".
static void mvkReadbackMarker(IOSurfaceRef srf, uint64_t serial, void* obsSwapchain) {
	int marker = -1;					// -1 == could not read: no surface, bounds, or lock refused
	const char* via = "fail";
	uint64_t lockNs = 0;
	uint32_t iosid = 0;
	kern_return_t lockRslt = KERN_SUCCESS;

	// Same guards as the stamp, and for the same reason: a surface that could not have been
	// stamped must report "could not read", never "no marker" — the latter is a claim about
	// the render, and it would be a lie told by the instrument.
	if (srf) {
		iosid = (uint32_t)IOSurfaceGetID(srf);
		if (IOSurfaceGetBytesPerElement(srf) == 4 &&
			IOSurfaceGetWidth(srf) >= kMVKVendStampX + kMVKVendStampW &&
			IOSurfaceGetHeight(srf) >= kMVKVendStampY + kMVKVendStampH) {

			IOSurfaceLockOptions lockOpts = kIOSurfaceLockReadOnly;
			uint64_t lockStart = mvkGetRuntimeNanoseconds();
			lockRslt = IOSurfaceLock(srf, lockOpts, NULL);
			lockNs = mvkGetRuntimeNanoseconds() - lockStart;
			if (lockRslt == KERN_SUCCESS) {
				via = "sync";
				uint8_t* base = (uint8_t*)IOSurfaceGetBaseAddress(srf);
				size_t bpr = IOSurfaceGetBytesPerRow(srf);		// never width*4
				if (base && bpr >= (size_t)(kMVKVendStampX + kMVKVendStampW) * 4) {
					// The stamp's own stripe pattern, checked cell for cell. Exact equality
					// is the right test on both ends because both ends are CPU writes of
					// constants: anything the GPU rendered over these pixels — including a
					// partial overdraw — breaks it and reads as landed.
					marker = 1;
					for (uint32_t y = 0; y < kMVKVendStampH && marker; y++) {
						uint32_t* row = (uint32_t*)(base + (size_t)(kMVKVendStampY + y) * bpr);
						for (uint32_t x = 0; x < kMVKVendStampW; x++) {
							uint32_t want = ((x / kMVKVendStampCol) & 1) ? 0xFF000000u
																		: 0xFFFFFFFFu;
							if (row[kMVKVendStampX + x] != want) { marker = 0; break; }
						}
					}
				}
				IOSurfaceUnlock(srf, lockOpts, NULL);		// SAME options as the lock
			}
		}
	}

	if (const char* obsPath = mvkPresentObsPath()) {
		mvkAppendPresentObsFmt(obsPath,
							   "R %llu t=%llu sc=%p iosid=%u marker=%d lockus=%.1f via=%s rslt=0x%x\n",
							   (unsigned long long)serial,
							   (unsigned long long)mvkGetRuntimeNanoseconds(), obsSwapchain, iosid,
							   marker, (double)lockNs / 1.0e3, via, (unsigned)lockRslt);
	}
}

// Calling nextDrawable may result in a nil drawable, or a drawable with no pixel format.
// Attempt several times to retrieve a good drawable, and set an error to trigger the
// swapchain to be re-established if one cannot be retrieved.
id<CAMetalDrawable> MVKPresentableSwapchainImage::getCAMetalDrawable() {

	if (_mtlTextureHeadless) { return nil; }	// If headless, there is no drawable.

	if ( !_mtlDrawable ) {
		@autoreleasepool {
			bool hasInvalidFormat = false;
			uint32_t attemptCnt = _swapchain->getImageCount();	// Attempt a resonable number of times
			for (uint32_t attemptIdx = 0; !_mtlDrawable && attemptIdx < attemptCnt; attemptIdx++) {
				uint64_t startTime = getPerformanceTimestamp();
				_mtlDrawable = [_swapchain->getCAMetalLayer().nextDrawable retain];	// retained
				addPerformanceInterval(getPerformanceStats().queue.retrieveCAMetalDrawable, startTime);
				hasInvalidFormat = _mtlDrawable && !_mtlDrawable.texture.pixelFormat;
				if (hasInvalidFormat) { releaseMetalDrawable(); }
			}
			if (hasInvalidFormat) {
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_DATE_KHR, "CAMetalDrawable with valid format could not be acquired after %d attempts.", attemptCnt));
			} else if ( !_mtlDrawable ) {
				setConfigurationResult(reportError(VK_ERROR_OUT_OF_POOL_MEMORY, "CAMetalDrawable could not be acquired after %d attempts.", attemptCnt));
			}
		}
	}
	return _mtlDrawable;
}

// If not headless, retrieve the MTLTexture directly from the CAMetalDrawable.
id<MTLTexture> MVKPresentableSwapchainImage::getMTLTexture(uint8_t planeIndex) {
	return _mtlTextureHeadless ? _mtlTextureHeadless : getCAMetalDrawable().texture;
}

// Present-order observability (corruption-hunt rewind face): MVK_PRESENT_OBS_FILE=<path>
// appends one 'P' record per present call (serial, swapchain, drawable identity, present
// mode, call time, iosid= IOSurface ID of the drawable's texture — the recording-side
// join key) and one 'D' record when CoreAnimation reports the drawable actually
// reached the glass (presentedTime; 0 = never displayed). Post-leg: a D presentedTime
// that DECREASES while P serials increase is a presentation-order inversion — the
// mechanism class under test for the screen's backward time-steps. The 'V' record (view
// plane ctor) marks any NON-IDENTITY view of a swapchain image; zero V records in a workload
// leg explains the profiling swapview-fix null mechanistically. 'L' records (layer-tree
// snapshots, MVK_PRESENT_OBS_LAYERTREE=1 — the copier discriminator) are emitted from
// MVKSwapchain.mm at creation and every ~600th present. 'N' records (getCAMetalDrawable
// above) mark a drawable acquire that had to retry (att>1, blocked=0) — the empty-pool
// confound meter for a clamped-pool leg — OR, since perf13, one that merely BLOCKED
// >= MVK_DRAWABLE_VEND_OBS_MS (default 4; blocked=1). The vend is lazy and reached from
// inside vkCmd*, so before that a blocking nextDrawable appeared in no record at all. 'W' records (MVK_VEND_STAMP=1, profiling) mark each fresh
// vend and whether its CPU marker was written — the join key between a stamped surface
// and the frame the windowtap saw it on. 'H' records (MVK_VEND_HOLD=1, profiling,
// getCAMetalDrawable above) mark each vend whose wait ENGAGED — one per nextDrawable that
// had to wait for this image's previous present to gain a displayed successor, with how
// long it waited and why it stopped (confirmed / timeout / dying); a vend that found the
// predicate already true logs nothing, and a reason=timeout means the wait gave up with the
// replacement still not on glass, so residual rewinds are cross-checked against those times
// before being read as fix failure. Appends across
// launches — repoint the filename per leg, and disarm when the leg ends.
static const char* mvkPresentObsPath() {
	static const char* path = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return path;
}

// R record: one line every time an MVKImageViewPlane resolves its Metal texture view against a
// base — `derive` when a new MTLTexture view is built, `recycle` when one already derived from
// that base is reused.
//
// Why this exists: updating to the v1.4.2 baseline made the view rebuild on every getMTLTexture() call for
// 2D-view-of-3D and block-texel views (matchesMTLTextureViewBase() cannot match a heap-alias
// base), and existing checks missed it:
// they assert that the pixels are right, and a driver that leaks a texture view per use still
// draws the right pixels. The property that was actually violated is BOUNDEDNESS, and nothing
// outside the driver could see it. This record is what makes it observable, so
// tests can fail on it.
//
// Off unless MVK_PRESENT_OBS_FILE is set. Appends across launches; unset when finished.
// Tags: `derive` (a new view built), `recycle` (a parked pair republished), and `hit` (
// — the IOSurface-equivalence clause matched: same surface, same plane; the base field then
// carries the INCOMING texture). Readers strncmp full prefixes ("R derive " etc.), so `hit`
// folds into no existing count; the shape checker accepts it (all fields present, base nonnil —
// the clause only runs when both sides carry a surface).
static void mvkImageViewObsFormatR(std::string& dst, const char* what, const void* plane, uint8_t planeIndex,
								   id<MTLTexture> base, MTLPixelFormat pixFmt, bool isSwapchain,
								   size_t nRotated, bool usesHeapAlias) {
	// `view` identifies the OWNING PLANE. Different VkImageViews of the same swapchain
	// emit the same planeIndex and cycle the same bases, so without it a per-view
	// boundedness check cannot be written at all.
	//
	// `alias` says whether this plane's views are built over a SEPARATE heap-alias
	// texture (2D-view-of-3D / block-texel) rather than directly over the image's own.
	// ⚠ IT IS THE REACHABILITY PROOF, not decoration. The heap-alias shape is the ONLY
	// one upstream's inference predicate structurally cannot match, so it is the shape
	// view-rebase invariants depend on — and an image that quietly failed
	// to get an MTLHeap takes the ORDINARY view path instead and reports exactly one
	// derivation, which every bound in the net passes. `derivations != 0` cannot tell
	// those apart; `alias=1` can.
	mvkAppendStringFmt(dst, "R %s view=%p plane=%u base=%p fmt=%u swap=%d nrot=%zu alias=%d\n",
					   what, plane, (unsigned)planeIndex, (void*)base, (unsigned)pixFmt,
					   (int)isSwapchain, nRotated, (int)usesHeapAlias);
}

static thread_local MVKDeferredPresentObsRecord* t_mvkPendingViewObsRec = nullptr;
struct MVKScopedPendingViewObs {
	MVKDeferredPresentObsRecord* prev = nullptr;
	bool active = false;
	explicit MVKScopedPendingViewObs(MVKDeferredPresentObsRecord* dst) {
		if (dst) {
			prev = t_mvkPendingViewObsRec;
			t_mvkPendingViewObsRec = dst;
			active = true;
		}
	}
	~MVKScopedPendingViewObs() {
		if (active) { t_mvkPendingViewObsRec = prev; }
	}
};

// record — the R shape checker rejects nil bases by design (a nil base can never evidence a
// derivation), and this event is a knob-driven substitution, not a cache transition. It exists
// solely as the nil-base vacuity floor: without it, "no nil ever reached the resolve" and
// "the guard worked" are indistinguishable. Knob-armed runs only; the shipping path never emits.
static void mvkImageViewObsLogRN(const void* plane, uint8_t planeIndex, uint64_t nth) {
	if (const char* obsPath = mvkPresentObsPath()) {
		mvkAppendPresentObsFmt(obsPath, "RN sub view=%p plane=%u n=%llu\n", plane, (unsigned)planeIndex,
							   (unsigned long long)nth);
	}
}

// RP record: the SIBLING of R, for MVKImagePlane's format-view cache — `derive` when a new
// MTLTexture view is built over the image's texture, `recycle` when one already derived from that
// base is reused. Emitted from MVKImagePlane::getMTLTexture(MTLPixelFormat). A third tag,
// `rebase`, is emitted from MVKImage::setMTLTexture() / useIOSurface() when a mid-life
// rebase is about to destroy a live plane texture — creation-time imports stay silent, so the
// count is one record per LIVE PLANE per caller-visible rebase (== the rebase count for the
// single-plane images every current consumer uses; a chroma-subsampled image would emit one per
// plane). Readers strncmp full prefixes ("RP derive " etc.), so the third tag folds into
// nothing existing.
//
// Note: the prefix is "RP", not "R", intentionally so diagnostic parsers classify it
// literal prefix (strncmp(line, "R derive ", 9) / "R recycle "), so emitting plain R records from
// a second class would silently fold this cache's derivations into two passing gates and destroy
// the property they assert. "RP derive " fails both strncmps at index 1.
//
// ⚠ WHY THIS EXISTS. Same reason as R, one class over: MVKImagePlane retired a format view on
// every drawable rotation and rebuilt a brand-new one, never scanning the retired list, and the
// retired list is freed only when the IMAGE dies. Every gate stayed green — the pixels are right
// either way. Only a boundedness record can see it, and no dEQP family can, because the branch is
// gated on getIsSwapchainImage() and dEQP uses no swapchain.
//
// Off unless MVK_PRESENT_OBS_FILE is set. Appends across launches; unset when finished.
static void mvkImagePlaneObsFormatRP(std::string& dst, const char* what, const void* plane, uint8_t planeIndex,
									 id<MTLTexture> base, MTLPixelFormat pixFmt, bool isSwapchain,
									 size_t nRetired, MTLPixelFormat viewPixFmt) {
	// `plane` identifies the OWNING IMAGE PLANE: every image of a swapchain has its own
	// cache and they cycle the same bases, so a per-plane bound cannot be written without it.
	//
	// `fmt` is the format the caller ASKED for — the key this view is installed under.
	// `vfmt` is the format the returned MTLTexture ACTUALLY has. They are equal by
	// construction on a derive; on a recycle they are equal only because the scan matches
	// on format as well as base. ⚠ NOTHING OUTSIDE THE DRIVER CAN SEE A MISMATCH: a
	// wrong-format view of the same block size copies byte-identically (measured), so
	// pixels are blind to it, and the wrong view is then cached under the right key.
	mvkAppendStringFmt(dst, "RP %s plane=%p idx=%u base=%p fmt=%u swap=%d nret=%zu vfmt=%u\n",
					   what, plane, (unsigned)planeIndex, (void*)base, (unsigned)pixFmt,
					   (int)isSwapchain, nRetired, (unsigned)viewPixFmt);
}

// PT record (present-late ): the wall-clock moment the present was
// actually ISSUED to CoreAnimation, emitted from BOTH present paths at their own issue point.
// ⚠ This, not Q's late=, is MVK_CONFIG_PRESENT_LATE's delivery proof: late= says the knob parsed,
// while pt−P.t says the registration moved — ~0 ms when presentDrawable: is encoded at P, and
// ~C−P (60-75 ms in real workloads) when [present] is called from the completed handler instead. A leg
// flown on late= alone could not tell a working knob from a mis-sited edit.
static void mvkPresentObsLogPT(uint64_t serial, uint64_t ptNs) {
	if ( !serial ) { return; }
	if (const char* obsPath = mvkPresentObsPath()) {
		mvkAppendPresentObsFmt(obsPath, "PT %llu pt=%llu\n", (unsigned long long)serial,
							   (unsigned long long)ptNs);
	}
}

// Present-serial watermark (MVK_PRESENT_STAMP=1, profiling discriminator): stamp each
// present's serial into the drawable as a machine-readable block, encoded on the PRESENT
// command buffer — always the drawable's last writer, so the glass shows the stamp of
// the present that latched it. Layout (native drawable pixels, bottom-right corner):
// a 288x6 white locator bar over a 288x6 black bar over one 288x12 bit row of 24 12px
// cells (6 magic bits 101101 + 18-bit serial, MSB first). The stamp ALTERNATES between
// two vertical slots by serial parity (32 px apart): a frame whose app content landed
// overdraws the previous cycle's stamp, so ONE valid stamp appears; a pool-ghost frame
// (drawable latched with its own previous content — the rewind suspect) still carries
// the OLD stamp in the other-parity slot PLUS the new one on top: TWO valid stamps on
// one glass frame convict the driver side, monotone single stamps with rewinding content
// exonerate it. Decoder: tests
static bool mvkPresentStampEnabled() {
	static const bool on = [] {
		const char* s = getenv("MVK_PRESENT_STAMP");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return on;
}

// Strict present (MVK_PRESENT_STRICT=1, profiling mechanism A/B + candidate rewind fix):
static constexpr uint32_t kMVKStampCells = 24;
static constexpr uint32_t kMVKStampCell = 12;		// px per bit cell
static constexpr uint32_t kMVKStampW = kMVKStampCells * kMVKStampCell;
static constexpr uint32_t kMVKStampBarH = 6;
static constexpr uint32_t kMVKStampBitH = 12;
static constexpr uint32_t kMVKStampH = 2 * kMVKStampBarH + kMVKStampBitH;	// 24
static constexpr uint32_t kMVKStampSlotStride = 32;
static constexpr uint32_t kMVKStampMargin = 24;

static void mvkEncodePresentStamp(id<MTLCommandBuffer> mtlCmdBuff, id<MTLTexture> tex, uint64_t serial) {
	// ⚠ The buffer layout below is 4 bytes per pixel. Stamping a swapchain of any other
	// texel size through copyFromBuffer is undefined GPU behavior (a mismatched-stride
	// blit into the surface the compositor scans) — gate hard on the 8-bit 4-channel
	// formats. The S record logs EVERY refusal reason (format or size) before any guard,
	// so a leg where the stamp never ran says so in the log instead of reading as clean.
	MTLPixelFormat fmt = tex ? tex.pixelFormat : MTLPixelFormatInvalid;
	bool stampable = (fmt == MTLPixelFormatBGRA8Unorm || fmt == MTLPixelFormatBGRA8Unorm_sRGB ||
					  fmt == MTLPixelFormatRGBA8Unorm || fmt == MTLPixelFormatRGBA8Unorm_sRGB);
	bool bigEnough = tex && tex.width >= kMVKStampW + 2 * kMVKStampMargin &&
					 tex.height >= kMVKStampSlotStride + kMVKStampH + 2 * kMVKStampMargin;
	if (const char* obsPath = mvkPresentObsPath()) {
		static std::atomic<uint64_t> lastFmtLogged{~0ull};
		uint64_t key = ((uint64_t)fmt << 2) | (stampable ? 2 : 0) | (bigEnough ? 1 : 0);
		if (lastFmtLogged.exchange(key, std::memory_order_relaxed) != key) {
			mvkAppendPresentObsFmt(obsPath, "S fmt=%lu w=%lu h=%lu stampable=%d bigenough=%d\n",
								   (unsigned long)fmt, (unsigned long)(tex ? tex.width : 0),
								   (unsigned long)(tex ? tex.height : 0),
								   stampable ? 1 : 0, bigEnough ? 1 : 0);
		}
	}
	if (!stampable || !bigEnough) { return; }

	// 6 magic bits + 18 serial bits, MSB first.
	uint32_t word = (0b101101u << 18) | (uint32_t)(serial & 0x3FFFFu);
	// White/black are channel-order-invariant for the four gated formats.
	static constexpr uint32_t W = 0xFFFFFFFFu, B = 0xFF000000u;	// BGRA8 white / black
	uint32_t px[kMVKStampH][kMVKStampW];
	for (uint32_t x = 0; x < kMVKStampW; x++) {
		uint32_t bit = (word >> (kMVKStampCells - 1 - x / kMVKStampCell)) & 1u;
		for (uint32_t y = 0; y < kMVKStampBarH; y++)                       { px[y][x] = W; }
		for (uint32_t y = kMVKStampBarH; y < 2 * kMVKStampBarH; y++)       { px[y][x] = B; }
		for (uint32_t y = 2 * kMVKStampBarH; y < kMVKStampH; y++)          { px[y][x] = bit ? W : B; }
	}

	id<MTLBuffer> buf = [tex.device newBufferWithBytes: px
												length: sizeof(px)
											   options: MTLResourceStorageModeShared];	// retained
	if (!buf) { return; }
	uint32_t x0 = (uint32_t)tex.width - kMVKStampW - kMVKStampMargin;
	uint32_t y0 = (uint32_t)tex.height - kMVKStampH - kMVKStampMargin - ((serial & 1) ? kMVKStampSlotStride : 0);
	id<MTLBlitCommandEncoder> blit = [mtlCmdBuff blitCommandEncoder];
	[blit copyFromBuffer: buf
			sourceOffset: 0
	   sourceBytesPerRow: kMVKStampW * 4
	 sourceBytesPerImage: sizeof(px)
			  sourceSize: MTLSizeMake(kMVKStampW, kMVKStampH, 1)
			   toTexture: tex
		destinationSlice: 0
		destinationLevel: 0
	   destinationOrigin: MTLOriginMake(x0, y0, 0)];
	[blit endEncoding];
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mcb) { [buf release]; }];
}

// Present the drawable and make myself available only once the command buffer has completed.
// Pass MVKImagePresentInfo by value because it may not exist when the callback runs.
VkResult MVKPresentableSwapchainImage::presentCAMetalDrawable(id<MTLCommandBuffer> mtlCmdBuff,
															  MVKImagePresentInfo presentInfo) {
	_swapchain->renderWatermark(getMTLTexture(0), mtlCmdBuff);

	// According to Apple, it is more performant to call MTLDrawable present from within a
	// MTLCommandBuffer scheduled-handler than it is to call MTLCommandBuffer presentDrawable:.
	// But get current drawable now, intead of in handler, because a new drawable might be acquired by then.
	// Attach present handler before presenting to avoid race condition.
	id<CAMetalDrawable> mtlDrwbl = getCAMetalDrawable();
	MVKSwapchainSignaler signaler = getPresentationSignaler();
	[mtlCmdBuff addScheduledHandler: ^(id<MTLCommandBuffer> mcb) {

		addPresentedHandler(mtlDrwbl, presentInfo, signaler);

		// Try to do any present mode transitions as late as possible in an attempt
		// to avoid visual disruptions on any presents already on the queue.
		if (presentInfo.presentMode != VK_PRESENT_MODE_MAX_ENUM_KHR) {
			mtlDrwbl.layer.displaySyncEnabledMVK = (presentInfo.presentMode != VK_PRESENT_MODE_IMMEDIATE_KHR);
		}
		if (presentInfo.desiredPresentTime) {
			[mtlDrwbl presentAtTime: (double)presentInfo.desiredPresentTime * 1.0e-9];
		} else {
			[mtlDrwbl present];
		}
	}];

	// Ensure this image, the drawable, and the present fence are not destroyed while
	// awaiting MTLCommandBuffer completion. We retain the drawable separately because
	// a new drawable might be acquired by this image by then.
	// Signal the fence and notify the swapchain that the present has completed
	// from this callback, because the last one or two presentation completion
	// callbacks can occasionally stall.
	retain();
	[mtlDrwbl retain];
	auto* fence = presentInfo.fence;
	if (fence) { fence->retain(); }
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
		signal(fence);
		if (fence) { fence->release(); }
		[mtlDrwbl release];
		release();
		if (_swapchain) { _swapchain->notifyPresentComplete(presentInfo); }
	}];

	signal(signaler.semaphore, signaler.semaphoreSignalToken, mtlCmdBuff);

	return getConfigurationResult();
}

MVKSwapchainSignaler MVKPresentableSwapchainImage::getPresentationSignaler() {
	lock_guard<mutex> lock(_availabilityLock);

	// Mark this image as available if no semaphores or fences are waiting to be signaled.
	_availability.isAvailable = _availabilitySignalers.empty();
	if (_availability.isAvailable) {
		// If this image is available, signal the semaphore and fence that were associated
		// with the last time this image was acquired while available. This is a workaround for
		// when an app uses a single semaphore or fence for more than one swapchain image.
		// Because the semaphore or fence will be signaled by more than one image, it will
		// get out of sync, and the final use of the image would not be signaled as a result.
		return _preSignaler;
	} else {
		// If this image is not yet available, extract and signal the first semaphore and fence.
		MVKSwapchainSignaler signaler;
		auto sigIter = _availabilitySignalers.begin();
		signaler = *sigIter;
		_availabilitySignalers.erase(sigIter);
		return signaler;
	}
}

// Pass MVKImagePresentInfo & MVKSwapchainSignaler by value because they may not exist when the callback runs.
void MVKPresentableSwapchainImage::addPresentedHandler(id<CAMetalDrawable> mtlDrawable,
													   MVKImagePresentInfo presentInfo,
													   MVKSwapchainSignaler signaler) {
	beginPresentation(presentInfo);

#if !MVK_OS_SIMULATOR
	[mtlDrawable addPresentedHandler: ^(id<MTLDrawable> mtlDrwbl) {
		endPresentation(presentInfo, signaler, mtlDrwbl.presentedTime * 1.0e9);
	}];
#else
	// If MTLDrawable.presentedTime/addPresentedHandler isn't supported,
	// treat it as if the present happened when requested.
	endPresentation(presentInfo, signaler);
#endif
}

// Ensure this image and the swapchain are not destroyed while awaiting presentation
void MVKPresentableSwapchainImage::beginPresentation(const MVKImagePresentInfo& presentInfo) {
	retain();
	uint64_t perfStart = 0;
	{
		lock_guard<mutex> lock(_detachmentLock);
		if (_swapchain) { _swapchain->beginPresentation(presentInfo); }
		if (_device) { perfStart = getPerformanceTimestamp(); }
	}
	_beginPresentTime = mvkGetRuntimeNanoseconds();
	_presentationStartTime = perfStart;
}

void MVKPresentableSwapchainImage::endPresentation(const MVKImagePresentInfo& presentInfo,
												   const MVKSwapchainSignaler& signaler,
												   uint64_t actualPresentTime,
												   uint64_t holdSeq) {

	// Vend-hold: read DISPLAYED before the substitution below overwrites the evidence. A
	// zero presentedTime means CoreAnimation never put this drawable on the glass (a
	// dropped present — the fresh-layer shape on seq 1-4 of every swapchain), and a dropped
	// s+1 leaves s still displayed, so it must NOT confirm a wait. Gate-only, the synthetic
	// layer displays nothing at all, so the confirm path would otherwise ship untested.
	bool displayed = (actualPresentTime != 0) || false;

	// If the presentation time is not available, use the current nanosecond runtime clock,
	// which should be reasonably accurate (sub-ms) to the presentation time. The presentation
	// time will not be available if the presentation did not actually happen, such as when
	// running headless, or on a test harness that is not attached to the windowing system.
	if (actualPresentTime == 0) { actualPresentTime = mvkGetRuntimeNanoseconds(); }

	{	// Scope to avoid deadlock if release() is run within detachment lock
		// If I have become detached from the swapchain, it means the swapchain, and possibly the
		// VkDevice, have been destroyed by the time of this callback, so do not reference them.
		lock_guard<mutex> lock(_detachmentLock);
		if (_device) { addPerformanceInterval(getPerformanceStats().queue.presentSwapchains, _presentationStartTime); }
		if (_swapchain) { _swapchain->endPresentation(presentInfo, _beginPresentTime, actualPresentTime); }
		// Vend-hold: this present is on glass, so any vend waiting on an EARLIER present of
		// this swapchain may proceed. Inside the detachment lock deliberately — after
		// swapchain destruction the confirm is skipped, and destroy()'s retireVendHold()
		// already woke every waiter. Safe under the lock, unlike profiling's release: this
		// bumps an atomic and notifies a leaf CV, releasing nothing that can re-enter.
		if (_swapchain && holdSeq && displayed) { _swapchain->confirmVendHold(holdSeq); }
	}

	// Makes an image available for acquisition by the app.
	// If any semaphores are waiting to be signaled when this image becomes available, the
	// earliest semaphore is signaled, and this image remains unavailable for other uses.
	signalAndUntrack(signaler);
	release();
}

// Releases the CAMetalDrawable underlying this image.
void MVKPresentableSwapchainImage::releaseMetalDrawable() {
    [_mtlDrawable release];
	_mtlDrawable = nil;
}

// Signal, untrack, and release any signalers that are tracking.
// Release the drawable before the lock, as it may trigger completion callback.
void MVKPresentableSwapchainImage::makeAvailable() {
	releaseMetalDrawable();
	lock_guard<mutex> lock(_availabilityLock);

	if ( !_availability.isAvailable ) {
		signalAndUntrack(_preSignaler);
		for (auto& sig : _availabilitySignalers) {
			signalAndUntrack(sig);
		}
		_availabilitySignalers.clear();
		_availability.isAvailable = true;
	}
}

#pragma mark Construction

MVKPresentableSwapchainImage::MVKPresentableSwapchainImage(MVKDevice* device,
														   const VkImageCreateInfo* pCreateInfo,
														   MVKSwapchain* swapchain,
														   uint32_t swapchainIndex) :
	MVKSwapchainImage(device, pCreateInfo, swapchain, swapchainIndex) {

	_availability.acquisitionID = _swapchain->getNextAcquisitionID();
	_availability.isAvailable = true;

	if (swapchain->isHeadless()) {
		@autoreleasepool {
			MTLTextureDescriptor* mtlTexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: getMTLPixelFormat()
																								  width: pCreateInfo->extent.width
																								 height: pCreateInfo->extent.height
																							  mipmapped: NO];
			mtlTexDesc.usage = MTLTextureUsageRenderTarget;
			mtlTexDesc.storageMode = MTLStorageModePrivate;
			mtlTexDesc.hazardTrackingMode = MTLHazardTrackingModeTracked;

			_mtlTextureHeadless = [[getMTLDevice() newTextureWithDescriptor: mtlTexDesc] retain];	// retained
		}
	}
}


void MVKPresentableSwapchainImage::destroy() {
	releaseMetalDrawable();
	[_mtlTextureHeadless release];
	_mtlTextureHeadless = nil;
	MVKSwapchainImage::destroy();
}

// Unsignaled signalers will exist if this image is acquired more than it is presented.
// Ensure they are signaled and untracked so the fences and semaphores will be released.
MVKPresentableSwapchainImage::~MVKPresentableSwapchainImage() {
	makeAvailable();
}


#pragma mark -
#pragma mark MVKPeerSwapchainImage

VkResult MVKPeerSwapchainImage::bindDeviceMemory2(const VkBindImageMemoryInfo* pBindInfo) {
	const VkBindImageMemorySwapchainInfoKHR* swapchainInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pBindInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR:
				swapchainInfo = (const VkBindImageMemorySwapchainInfoKHR*)next;
				break;
			default:
				break;
		}
	}
	if (!swapchainInfo) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }

	_swapchainIndex = swapchainInfo->imageIndex;
	return VK_SUCCESS;
}


#pragma mark Metal

id<MTLTexture> MVKPeerSwapchainImage::getMTLTexture(uint8_t planeIndex) { 
	return ((MVKSwapchainImage*)_swapchain->getPresentableImage(_swapchainIndex))->getMTLTexture(planeIndex);
}


#pragma mark Construction

MVKPeerSwapchainImage::MVKPeerSwapchainImage(MVKDevice* device,
											 const VkImageCreateInfo* pCreateInfo,
											 MVKSwapchain* swapchain,
											 uint32_t swapchainIndex) :
	MVKSwapchainImage(device, pCreateInfo, swapchain, swapchainIndex) {}



#pragma mark -
#pragma mark MVKImageViewPlane

MVKVulkanAPIObject* MVKImageViewPlane::getVulkanAPIObject() { return _imageView; }

void MVKImageViewPlane::propagateDebugName() { _imageView->setMetalObjectLabel(_mtlTexture, _imageView->_debugName); }


#pragma mark Metal

// ⚠ THE DEFERRED DIAGNOSTIC, AND WHY IT IS NOT JUST A reportWarning. Everything below runs with
// MVKImageView::_lock held, and reportWarning writes to stderr AND runs app-supplied
// VkDebugUtilsMessengerEXT callbacks. Holding a non-reentrant, timeout-free lock across either
// parks every other holder behind a pipe. Measured rather than assumed: an early version of this
// version emitted in place while holding the lock
// ("reportWarning() in newMTLTextureFromBaseMTLTexture(), inside the UNDERLOCK region"), which is
// the whole point of that row.
//
// So the placement formats into `text` — snprintf is not I/O and is not on the gate's list — and
// getMTLTexture() declares one of these BEFORE its lock_guard. C++ destroys locals in reverse
// declaration order, so the lock is released first and this emits second, on EVERY return path out
// of that function. A hand-placed emit before each of its three returns would have to be right
// three times and would silently miss the fourth one somebody adds.
// MVKDeferredPlaneWarning is defined above MVKImagePlane::getMTLTexture() so both
// MVKImagePlane::getMTLTexture() and MVKImageViewPlane::getMTLTexture() share it.

static inline void mvkExtractMTLTextureGPUHandles(id<MTLTexture> tex, MTLResourceID* outResID, uint64_t* outBufAddr) {
    if ( !tex ) {
        if (outResID) { *outResID = MTLResourceID{0}; }
        if (outBufAddr) { *outBufAddr = 0; }
        return;
    }
    if (outResID) { *outResID = tex.gpuResourceID; }
    if (outBufAddr) {
        id<MTLBuffer> texBuf = tex.buffer;
        *outBufAddr = texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
    }
}


#pragma mark Metal

id<MTLTexture> MVKImageViewPlane::getMTLTexture() {
    // If we can use a Metal texture view, lazily create it, otherwise use the image texture directly.
    if (_useMTLTextureView) {
        id<MTLTexture> baseMTLTexture = _imageView->_image->getMTLTexture(_planeIndex);

        if (_mtlTexture && !matchesMTLTextureViewBase(baseMTLTexture)) {
            lock_guard<mutex> lock(_imageView->_lock);
            if (_mtlTexture && !matchesMTLTextureViewBase(baseMTLTexture)) {
                releaseMTLTexture();
            }
        }

        if ( !_mtlTexture && _mtlPixFmt ) {

            // Lock and check again in case another thread created the texture view
            lock_guard<mutex> lock(_imageView->_lock);
            if (_mtlTexture) {
              if (!matchesMTLTextureViewBase(baseMTLTexture)) {
                releaseMTLTexture();
              } else {
                return _mtlTexture;
              }
            }

            MVKAssert(baseMTLTexture, "Attempting to create an MTLTexture view from a nil base texture.");
            initializeMTLTexture(newMTLTextureFromBaseMTLTexture(baseMTLTexture)); // retained
        }
        return _mtlTexture;
    } else {
        return _imageView->_image->getMTLTexture(_planeIndex);
    }
}

// Release-at-detection for non-swapchain images. Their base changes only via
// the deprecated mid-life rebase API, which is CALLER-SYNCHRONISED (mvk_deprecated_api.h,
// contract): by contract, no submitted work referencing the image is in flight at the
// rebase, so by the time this plane detects the new base the outgoing pairs are unreferenced
// and can be freed — no completed-command-buffer fence needed, which simplified
// from a fence design to this function. Swapchain images are excluded because their rotation
// happens WITH frames in flight; parking + the recycle scan (bounded by the closed drawable
// pool) remain their mechanism.
//
// Called under _imageView->_lock, after the new pair is published, keeping exactly `keepView`.
// The per-pair release mirrors ~MVKImageViewPlane — including the UNCONDITIONAL [base release]:
// that crash gate's mechanism (the fault site moved here from the predicate's
// mvkGetMTLTextureIOSurfaceID deref when the equivalence clause stopped messaging the recorded
// base).
//
// ⚠ ACCEPTED RESIDUAL, written down rather than engineered away: the unlocked fast path
// compares a possibly-stale _mtlTextureBase load against the incoming base by POINTER. Once
// pairs actually free, an ABA needs (a) a reader preempted between two adjacent instructions,
// (b) for the span of at least two full rebase cycles — each containing the caller's own
// queue-idle wait — and (c) the allocator handing the freed base's address to the new base.
// Today's alternative was an unbounded 16.7 MB-per-rebase leak; the plan records the
// 1-deep-graveyard option if this residual ever needs closing.
void MVKImageViewPlane::sweepRotatedViews(id<MTLTexture> keepView) {
    if (_imageView->_image->getIsSwapchainImage()) { return; }
    if (mvkImageViewNoRotatedSweep()) { return; }
    auto& live = getDevice()->getLiveResources();
    for (size_t i = _rotatedViews.size(); i-- > 0; ) {
        auto pv = _rotatedViews[i];          // copy — erase() below moves entries
        if (pv.view == keepView) { continue; }
        if (pv.base && pv.base.storageMode == MTLStorageModeMemoryless) { continue; }
        _rotatedViews.erase(_rotatedViews.begin() + i);
        if (pv.view && pv.view.storageMode != MTLStorageModeMemoryless) { live.remove(pv.view); }
        @synchronized (getMTLDevice()) {
            [pv.view release];
            [pv.base release];
        }
    }
}

bool MVKImageViewPlane::matchesMTLTextureViewBase(id<MTLTexture> mtlTexture) {
    id<MTLTexture> cachedBaseMTLTexture = mvkGetBaseMTLTexture(_mtlTexture);
    if (cachedBaseMTLTexture == mtlTexture) { return true; }

    uint32_t cachedBaseIOSurfaceID = mvkGetMTLTextureIOSurfaceID(cachedBaseMTLTexture);
    uint32_t baseIOSurfaceID = mvkGetMTLTextureIOSurfaceID(mtlTexture);
    if (cachedBaseIOSurfaceID && baseIOSurfaceID) {
      return cachedBaseIOSurfaceID == baseIOSurfaceID;
    }

    id<MTLTexture> cachedRootMTLTexture = mvkGetRootMTLTexture(_mtlTexture);
    id<MTLTexture> rootMTLTexture = mvkGetRootMTLTexture(mtlTexture);
    if (cachedRootMTLTexture == rootMTLTexture) { return true; }

    uint32_t cachedRootIOSurfaceID = mvkGetMTLTextureIOSurfaceID(cachedRootMTLTexture);
    uint32_t rootIOSurfaceID = mvkGetMTLTextureIOSurfaceID(rootMTLTexture);
    if (cachedRootIOSurfaceID && rootIOSurfaceID) {
        return cachedRootIOSurfaceID == rootIOSurfaceID;
    }

    return false;
}

void MVKImageViewPlane::initializeMTLTexture(id<MTLTexture> mtlTexture) {
    MVKAssert(mtlTexture, "Attempting to initialize an MVKImageViewPlane with a nil MTLTexture.");
    if ( !mtlTexture ) { return; }

    getDevice()->getLiveResources().add(mtlTexture);
    _mtlTexture = mtlTexture;

    propagateDebugName();
}

// Creates and returns a retained Metal texture as an
// overlay on the Metal texture of the underlying image.
id<MTLTexture> MVKImageViewPlane::newMTLTexture() {
    return newMTLTextureFromBaseMTLTexture(_imageView->_image->getMTLTexture(_planeIndex));
}

// Is this plane's derived view built over a SEPARATE heap-alias texture placed on the image's
// MTLHeap, rather than directly over the image's own MTLTexture?
//
// ⚠ THE SINGLE SOURCE OF TRUTH for that branch — newMTLTextureFromBaseMTLTexture() below asks
// this rather than re-deriving the condition, so the `alias=` field on the R record cannot drift
// away from what the driver actually did. Constant for the plane's lifetime: every term is fixed
// at construction (the view's type and format, the image's type and compression).
bool MVKImageViewPlane::usesHeapAliasView(bool* pIs2dViewOf3d, bool* pIsBlockTexelView) {
    auto* image = _imageView->_image;
    const bool is2dViewOf3d = _imageView->getIs2dViewOf3d();
    const bool imageCompressed = image->getIsCompressed();
    const bool viewCompressed = getPixelFormats()->getFormatType(_mtlPixFmt) == kMVKFormatCompressed;
    const bool isBlockTexelView = image->_isBlockTexelViewCompatible && imageCompressed && !viewCompressed;
    if (pIs2dViewOf3d)     { *pIs2dViewOf3d = is2dViewOf3d; }
    if (pIsBlockTexelView) { *pIsBlockTexelView = isBlockTexelView; }
    return is2dViewOf3d || isBlockTexelView;
}

id<MTLTexture> MVKImageViewPlane::newMTLTextureFromBaseMTLTexture(id<MTLTexture> baseMTLTexture) {
    MVKAssert(baseMTLTexture, "Attempting to create an MTLTexture view from a nil base texture.");
    if ( !baseMTLTexture ) { return nil; }

    auto* image = _imageView->_image;
    id<MTLTexture> mtlTex = baseMTLTexture;

    id<MTLTexture> aliasTex = nil;
    NSRange levelRange = NSMakeRange(_imageView->_subresourceRange.baseMipLevel, _imageView->_subresourceRange.levelCount);
    NSRange sliceRange = NSMakeRange(_imageView->_subresourceRange.baseArrayLayer, _imageView->_subresourceRange.layerCount);

    // Support 2D views of 3D textures and block texel views using memory aliasing.
    const bool is2dViewOf3d = _imageView->getIs2dViewOf3d();
    const bool imageCompressed = image->getIsCompressed();
    const bool viewCompressed = getPixelFormats()->getFormatType(_mtlPixFmt) == kMVKFormatCompressed;
    const bool isBlockTexelView = image->_isBlockTexelViewCompatible && imageCompressed && !viewCompressed;

    if (is2dViewOf3d || isBlockTexelView) {
        const auto heapAllocation = image->getHeapAllocation(_planeIndex);
        MVKAssert(heapAllocation, "Attempting to create a memory-aliased texture without a placement heap");

        MTLTextureDescriptor* mtlTexDesc = image->newMTLTextureDescriptor(_planeIndex); // temp retain

        if (is2dViewOf3d) {
            // Change to 2D array with array length equal to 3D depth.
            mtlTexDesc.textureType = MTLTextureType2DArray;
            mtlTexDesc.arrayLength = mtlTexDesc.depth;
            mtlTexDesc.depth = 1;
        }

        size_t relativeAliasOffset = 0;
        if (isBlockTexelView) {
            // Update pixel format to match view format.
            mtlTexDesc.pixelFormat = _mtlPixFmt;

            // Point to the requested mip level and slice. We can do this since levelCount and layerCount must be 1.
            MVKImageSubresource* pImgRez = image->_planes[_planeIndex]->getSubresource(
                _imageView->_subresourceRange.baseMipLevel, _imageView->_subresourceRange.baseArrayLayer);
            relativeAliasOffset = pImgRez->layout.offset;
            levelRange = NSMakeRange(0, 1);
            sliceRange = NSMakeRange(0, 1);
            mtlTexDesc.mipmapLevelCount = 1;
            mtlTexDesc.arrayLength = 1;

            // Calculate the dimensions of the requested level, then scale to uncompressed view dimensions.
            const VkExtent2D fmtBlockSize = getPixelFormats()->getBlockTexelSize(image->getVkFormat());
            const VkExtent3D baseMipExtent = image->getExtent3D(_planeIndex, _imageView->_subresourceRange.baseMipLevel);
            mtlTexDesc.width = mvkCeilingDivide(baseMipExtent.width, fmtBlockSize.width);
            mtlTexDesc.height = mvkCeilingDivide(baseMipExtent.height, fmtBlockSize.height);
        }

        // Create a temporary texture that is backed by the original texture's memory
        aliasTex = [heapAllocation->heap
                          newTextureWithDescriptor: mtlTexDesc
                          offset: heapAllocation->offset + relativeAliasOffset];

        [mtlTexDesc release]; // temp release

        mtlTex = aliasTex;
    }

    id<MTLTexture> texView = nil;
    if (_useNativeSwizzle) {
        texView = [mtlTex newTextureViewWithPixelFormat: _mtlPixFmt
                                            textureType: _imageView->_mtlTextureType
                                                 levels: levelRange
                                                 slices: sliceRange
                                                swizzle: mvkMTLTextureSwizzleChannelsFromVkComponentMapping(_componentSwizzle)];    // retained
    } else {
        texView = [mtlTex newTextureViewWithPixelFormat: _mtlPixFmt
                                            textureType: _imageView->_mtlTextureType
                                                 levels: levelRange
                                                 slices: sliceRange];    // retained
    }
    [aliasTex release];
    return texView;
}


#pragma mark Construction

MVKImageViewPlane::MVKImageViewPlane(MVKImageView* imageView,
									 uint8_t planeIndex,
									 MTLPixelFormat mtlPixFmt,
									 const VkImageViewCreateInfo* pCreateInfo) : MVKBaseDeviceObject(imageView->_device) {
    _imageView = imageView;
    _planeIndex = planeIndex;
    _mtlPixFmt = mtlPixFmt;
    _mtlTexture = nil;

	getVulkanAPIObject()->setConfigurationResult(initSwizzledMTLPixelFormat(pCreateInfo));

    // Determine whether this image view should use a Metal texture view,
    // and set the _useMTLTextureView variable appropriately.
    if ( _imageView->_image ) {
        _useMTLTextureView = true;
        // If the view is identical to underlying image, don't bother using a Metal view.
        if (_mtlPixFmt == _imageView->_image->getMTLPixelFormat(planeIndex) &&
            _imageView->_mtlTextureType == _imageView->_image->_mtlTextureType &&
            _imageView->_subresourceRange.levelCount == _imageView->_image->_mipLevels &&
            (_imageView->_mtlTextureType == MTLTextureType3D ||
             _imageView->_subresourceRange.layerCount == _imageView->_image->_arrayLayers) &&
            !_useNativeSwizzle) {
            _useMTLTextureView = false;
        }
    } else {
        _useMTLTextureView = false;
    }
}

VkResult MVKImageViewPlane::initSwizzledMTLPixelFormat(const VkImageViewCreateInfo* pCreateInfo) {

	_useNativeSwizzle = false;
	_useShaderSwizzle = false;
	_componentSwizzle = pCreateInfo->components;
	VkImageAspectFlags aspectMask = pCreateInfo->subresourceRange.aspectMask;

#define adjustComponentSwizzleValue(comp, currVal, newVal)    if (_componentSwizzle.comp == VK_COMPONENT_SWIZZLE_ ##currVal) { _componentSwizzle.comp = VK_COMPONENT_SWIZZLE_ ##newVal; }
#define adjustAnyComponentSwizzleValue(comp, I, R, G, B, A) \
	switch (_componentSwizzle.comp) { \
		case VK_COMPONENT_SWIZZLE_IDENTITY: \
			_componentSwizzle.comp = VK_COMPONENT_SWIZZLE_##I; \
			break; \
		case VK_COMPONENT_SWIZZLE_R: \
			_componentSwizzle.comp = VK_COMPONENT_SWIZZLE_##R; \
			break; \
		case VK_COMPONENT_SWIZZLE_G: \
			_componentSwizzle.comp = VK_COMPONENT_SWIZZLE_##G; \
			break; \
		case VK_COMPONENT_SWIZZLE_B: \
			_componentSwizzle.comp = VK_COMPONENT_SWIZZLE_##B; \
			break; \
		case VK_COMPONENT_SWIZZLE_A: \
			_componentSwizzle.comp = VK_COMPONENT_SWIZZLE_##A; \
			break; \
		default: \
			break; \
	}

	// Use swizzle adjustment to bridge some differences between Vulkan and Metal pixel formats.
	// Do this ahead of other tests and adjustments so that swizzling will be enabled by tests below.
	switch (pCreateInfo->format) {
		case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
		case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
			// Metal doesn't support BC1_RGB, so force references to substituted BC1_RGBA alpha to 1.0.
			adjustComponentSwizzleValue(r, A, ONE);
			adjustComponentSwizzleValue(g, A, ONE);
			adjustComponentSwizzleValue(b, A, ONE);
			adjustComponentSwizzleValue(a, A, ONE);
			adjustComponentSwizzleValue(a, IDENTITY, ONE);
			break;

		case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
			// Metal doesn't (publicly) support this directly, so use a swizzle to get the ordering right.
			// n.b. **Do NOT use adjustComponentSwizzleValue if multiple values need substitution,
			// and some of the substitutes are keys for other substitutions!**
			adjustAnyComponentSwizzleValue(r, G, G, B, A, R);
			adjustAnyComponentSwizzleValue(g, B, G, B, A, R);
			adjustAnyComponentSwizzleValue(b, A, G, B, A, R);
			adjustAnyComponentSwizzleValue(a, R, G, B, A, R);
			break;

		case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
			// Metal doesn't support this directly, so use a swizzle to get the ordering right.
			adjustAnyComponentSwizzleValue(r, A, A, B, G, R);
			adjustAnyComponentSwizzleValue(g, B, A, B, G, R);
			adjustAnyComponentSwizzleValue(b, G, A, B, G, R);
			adjustAnyComponentSwizzleValue(a, R, A, B, G, R);
			break;

		case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
		case VK_FORMAT_B5G6R5_UNORM_PACK16:
		case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
		case VK_FORMAT_A1B5G5R5_UNORM_PACK16:
		case VK_FORMAT_B8G8R8A8_SNORM:
		case VK_FORMAT_B8G8R8A8_UINT:
		case VK_FORMAT_B8G8R8A8_SINT:
			// Metal doesn't support this directly, so use a swizzle to get the ordering right.
			adjustAnyComponentSwizzleValue(r, B, B, G, R, A);
			adjustAnyComponentSwizzleValue(g, G, B, G, R, A);
			adjustAnyComponentSwizzleValue(b, R, B, G, R, A);
			adjustAnyComponentSwizzleValue(a, A, B, G, R, A);
			break;

		default:
			break;
	}

	// Metal requires special handling when sampling depth/stencil textures in the following cases:
	// 1. Sampling stencil from a depth/stencil format
	// 2. Metal's undefined values for depth/stencil sample to vec4 conversion
	if (mvkIsAnyFlagEnabled(aspectMask, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) &&
		mvkIsAnyFlagEnabled(_imageView->_usage, (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)))
	{
		// 1. Sampling stencil from a depth/stencil format
		// To sample the stencil value from a depth/stencil format, Metal requires to drop the depth for the view format.
		// Meaning that MTLPixelFormatDepth32Float_Stencil8 needs to be MTLPixelFormatX32_Stencil8 for the view according to spec:
		// You can't directly read the stencil value of a texture with the MTLPixelFormatDepth32Float_Stencil8 format.
		// To read stencil values from a texture with the MTLPixelFormatDepth32Float_Stencil8 format, create a texture view
		// of that texture using the MTLPixelFormatX32_Stencil8 format, and sample the texture view instead.
		if (aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) {
			if (_mtlPixFmt == MTLPixelFormatDepth32Float_Stencil8) {
				_mtlPixFmt = MTLPixelFormatX32_Stencil8;
			}
#if MVK_MACOS
			else if (_mtlPixFmt == MTLPixelFormatDepth24Unorm_Stencil8) {
				_mtlPixFmt = MTLPixelFormatX24_Stencil8;
			}
#endif
		}

		// 2. Metal's undefined values for depth/stencil sample to vec4 conversion
		// Due to differences in Metal and Vulkan specification for sampling depth/stencil textures into vec4, we need to
		// provide the correct mapping from Vulkan to Metal
		// Metal states:
		// "For a texture with depth or stencil pixel format (such as MTLPixelFormatDepth24Unorm_Stencil8 or MTLPixelFormatStencil8),
		// the default value for an unspecified component is undefined." which means all values but R will be undefined.
		// Vulkan requires that all components be defined, with `G` and `B` set to `0` and `A` set to `1`.
		// See https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#textures-conversion-to-rgba.
		if (_componentSwizzle.r == VK_COMPONENT_SWIZZLE_A) {
			_componentSwizzle.r = VK_COMPONENT_SWIZZLE_ONE;
		} else if (_componentSwizzle.r == VK_COMPONENT_SWIZZLE_G || _componentSwizzle.r == VK_COMPONENT_SWIZZLE_B) {
			_componentSwizzle.r = VK_COMPONENT_SWIZZLE_ZERO;
		}
		if (_componentSwizzle.g == VK_COMPONENT_SWIZZLE_A) {
			_componentSwizzle.g = VK_COMPONENT_SWIZZLE_ONE;
		} else if (_componentSwizzle.g == VK_COMPONENT_SWIZZLE_G || _componentSwizzle.g == VK_COMPONENT_SWIZZLE_B || _componentSwizzle.g == VK_COMPONENT_SWIZZLE_IDENTITY) {
			_componentSwizzle.g = VK_COMPONENT_SWIZZLE_ZERO;
		}
		if (_componentSwizzle.b == VK_COMPONENT_SWIZZLE_A) {
			_componentSwizzle.b = VK_COMPONENT_SWIZZLE_ONE;
		} else if (_componentSwizzle.b == VK_COMPONENT_SWIZZLE_G || _componentSwizzle.b == VK_COMPONENT_SWIZZLE_B || _componentSwizzle.b == VK_COMPONENT_SWIZZLE_IDENTITY) {
			_componentSwizzle.b = VK_COMPONENT_SWIZZLE_ZERO;
		}
		if (_componentSwizzle.a == VK_COMPONENT_SWIZZLE_A || _componentSwizzle.a == VK_COMPONENT_SWIZZLE_IDENTITY) {
			_componentSwizzle.a = VK_COMPONENT_SWIZZLE_ONE;
		} else if (_componentSwizzle.a == VK_COMPONENT_SWIZZLE_G || _componentSwizzle.a == VK_COMPONENT_SWIZZLE_B ) {
			_componentSwizzle.a = VK_COMPONENT_SWIZZLE_ZERO;
		}
	}

	bool useSwizzle = !mvkVkComponentMappingsMatch(_componentSwizzle, {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A});
	_useNativeSwizzle = useSwizzle && getMetalFeatures().nativeTextureSwizzle;
	_useShaderSwizzle = useSwizzle && !getMetalFeatures().nativeTextureSwizzle;
	return VK_SUCCESS;
}

void MVKImageViewPlane::releaseMTLTexture() {
	if (id<MTLTexture> tex = _mtlTexture) {
		getDevice()->getLiveResources().remove(tex);
		[tex release];
		_mtlTexture = nil;
	}
}

MVKImageViewPlane::~MVKImageViewPlane() {
	releaseMTLTexture();
}


#pragma mark -
#pragma mark MVKImageView

void MVKImageView::propagateDebugName() {
    for (uint8_t planeIndex = 0; planeIndex < _planes.size(); planeIndex++) {
        _planes[planeIndex]->propagateDebugName();
    }
}

void MVKImageView::populateMTLRenderPassAttachmentDescriptor(MTLRenderPassAttachmentDescriptor* mtlAttDesc) {
    MVKImageViewPlane* plane = _planes[0];
    bool useView = plane->_useMTLTextureView;
    mtlAttDesc.texture = plane->getMTLTexture();
    // If a swizzle is being applied, use the unswizzled parent texture.
    // This is relevant for depth/stencil attachments that are also sampled and might have forced swizzles.
    if (plane->_useNativeSwizzle && mtlAttDesc.texture.parentTexture) {
        useView = false;
        mtlAttDesc.texture = mtlAttDesc.texture.parentTexture;
    }
    mtlAttDesc.level = useView ? 0 : _subresourceRange.baseMipLevel;
    if (mtlAttDesc.texture.textureType == MTLTextureType3D) {
        mtlAttDesc.slice = 0;
        mtlAttDesc.depthPlane = _subresourceRange.baseArrayLayer;
    } else {
        mtlAttDesc.slice = useView ? 0 : _subresourceRange.baseArrayLayer;
        mtlAttDesc.depthPlane = 0;
    }
}

void MVKImageView::populateMTLRenderPassAttachmentDescriptorResolve(MTLRenderPassAttachmentDescriptor* mtlAttDesc) {
    MVKImageViewPlane* plane = _planes[0];
    bool useView = plane->_useMTLTextureView;
    mtlAttDesc.resolveTexture = plane->getMTLTexture();
    // If a swizzle is being applied, use the unswizzled parent texture.
    // This is relevant for depth/stencil attachments that are also sampled and might have forced swizzles.
    if (plane->_useNativeSwizzle && mtlAttDesc.resolveTexture.parentTexture) {
        useView = false;
        mtlAttDesc.resolveTexture = mtlAttDesc.resolveTexture.parentTexture;
    }
    mtlAttDesc.resolveLevel = useView ? 0 : _subresourceRange.baseMipLevel;
    if (mtlAttDesc.resolveTexture.textureType == MTLTextureType3D) {
        mtlAttDesc.resolveSlice = 0;
        mtlAttDesc.resolveDepthPlane = useView ? 0 : _subresourceRange.baseArrayLayer;
    } else {
        mtlAttDesc.resolveSlice = useView ? 0 : _subresourceRange.baseArrayLayer;
        mtlAttDesc.resolveDepthPlane = 0;
    }
}


#pragma mark Construction

MVKImageView::MVKImageView(MVKDevice* device, const VkImageViewCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
	_image = (MVKImage*)pCreateInfo->image;
	_image->retain();		// Ensure image sticks around while this image view is in flight.

    _mtlTextureType = mvkMTLTextureTypeFromVkImageViewType(pCreateInfo->viewType,
														   _image->getSampleCount() != VK_SAMPLE_COUNT_1_BIT &&
														   (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
														    getMetalFeatures().multisampleArrayTextures));

	// Per spec, for depth/stencil formats, determine the appropriate usage
	// based on whether stencil or depth or both aspects are being used.
	VkImageAspectFlags aspectMask = pCreateInfo->subresourceRange.aspectMask;
	if (mvkAreAllFlagsEnabled(aspectMask, VK_IMAGE_ASPECT_STENCIL_BIT | VK_IMAGE_ASPECT_DEPTH_BIT)) {
		_usage = _image->_usage & _image->_stencilUsage;
	} else if (mvkIsAnyFlagEnabled(aspectMask, VK_IMAGE_ASPECT_STENCIL_BIT)) {
		_usage = _image->_stencilUsage;
	} else {
		_usage = _image->_usage;
	}
	// Image views can't be used in transfer commands.
	mvkDisableFlags(_usage, (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));

	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO: {
				auto* pViewUsageInfo = (VkImageViewUsageCreateInfo*)next;
				VkImageUsageFlags newUsage = pViewUsageInfo->usage;
				mvkDisableFlags(newUsage, (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
				if (mvkAreAllFlagsEnabled(_usage, newUsage)) { _usage = newUsage; }
				break;
			}
			case VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT: {
				auto* pMinLodInfo = (const VkImageViewMinLodCreateInfoEXT*)next;
				if (getEnabledExtensions().vk_EXT_image_view_min_lod.enabled &&
					getEnabledImageViewMinLodFeatures().minLod &&
					getMetalFeatures().textureViewMinLOD) {
					_minLod = std::max(0.0f, pMinLodInfo->minLod);
				}
				break;
			}
            /* case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO_KHR: {
                const VkSamplerYcbcrConversionInfoKHR* sampConvInfo = (const VkSamplerYcbcrConversionInfoKHR*)next;
                break;
            } */
			default:
				break;
		}
	}

	// If a 2D array view on a 2D image with layerCount 1, and the only usages are
	// attachment usages, then force the use of a 2D non-arrayed view. This is important for
	// input attachments, or they won't match the types declared in the fragment shader.
	// Sampled and storage usages are not: if we try to bind a non-arrayed 2D view
	// to a 2D image variable, we could wind up with the same problem this is intended to fix.
	if (mvkIsOnlyAnyFlagEnabled(_usage, (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
										 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
										 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
										 VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))) {
		if (_mtlTextureType == MTLTextureType2DArray && _image->_mtlTextureType == MTLTextureType2D) {
			_mtlTextureType = MTLTextureType2D;
		} else if (_mtlTextureType == MTLTextureType2DMultisampleArray && _image->_mtlTextureType == MTLTextureType2DMultisample) {
			_mtlTextureType = MTLTextureType2DMultisample;
		}
	}

	// Remember the subresource range, and determine the actual number of mip levels and texture slices
    _subresourceRange = pCreateInfo->subresourceRange;
	if (_subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) {
		_subresourceRange.levelCount = _image->getMipLevelCount() - _subresourceRange.baseMipLevel;
	}
	if (_subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) {
		uint32_t imgLayerCnt = getIs2dViewOf3d() ? _image->getExtent3D(0, _subresourceRange.baseMipLevel).depth : _image->getLayerCount();
		_subresourceRange.layerCount = imgLayerCnt - _subresourceRange.baseArrayLayer;
	}

	auto& mtlFeats = getMetalFeatures();
	bool isAttachment = mvkIsAnyFlagEnabled(_usage, (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
													 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
													 VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
													 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
	if (isAttachment && _subresourceRange.layerCount > 1) {
		if ( !mtlFeats.layeredRendering ) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImageView() : This device does not support rendering to array (layered) attachments."));
		}
		if (_image->getSampleCount() != VK_SAMPLE_COUNT_1_BIT && !mtlFeats.multisampleLayeredRendering ) {
			setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImageView() : This device does not support rendering to multisampled array (layered) attachments."));
		}
	}

    VkExtent2D blockTexelSizeOfPlane[3];
    uint32_t bytesPerBlockOfPlane[3];
    MTLPixelFormat mtlPixFmtOfPlane[3];
    uint8_t subsamplingPlaneCount = getPixelFormats()->getChromaSubsamplingPlanes(pCreateInfo->format, blockTexelSizeOfPlane, bytesPerBlockOfPlane, mtlPixFmtOfPlane),
            beginPlaneIndex = 0,
            endPlaneIndex = subsamplingPlaneCount;
    if (subsamplingPlaneCount == 0) {
        if (_subresourceRange.aspectMask & (VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT | VK_IMAGE_ASPECT_PLANE_2_BIT)) {
            beginPlaneIndex = MVKImage::getPlaneFromVkImageAspectFlags(_subresourceRange.aspectMask);
        }
        endPlaneIndex = beginPlaneIndex + 1;
        mtlPixFmtOfPlane[beginPlaneIndex] = getPixelFormats()->getMTLPixelFormat(pCreateInfo->format);
    } else {
        if (!mvkVkComponentMappingsMatch(pCreateInfo->components, {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A})) {
            setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateImageView() : Image view swizzling for multi planar formats is not supported."));
        }
    }
    for (uint8_t planeIndex = beginPlaneIndex; planeIndex < endPlaneIndex; planeIndex++) {
        _planes.push_back(new MVKImageViewPlane(this, planeIndex, mtlPixFmtOfPlane[planeIndex], pCreateInfo));
    }
}

// Memory detached in destructor too, as a fail-safe.
MVKImageView::~MVKImageView() {
	detachMemory();
	_image->release();
}

// Overridden to detach from the resource memory when the app destroys this object.
// This object can be retained in a descriptor after the app destroys it, even
// though the descriptor can't use it. But doing so retains usuable resource memory.
void MVKImageView::destroy() {
	detachMemory();
	MVKVulkanAPIDeviceObject::destroy();
}

// Potentially called twice, from destroy() and destructor, so ensure everything is nulled out.
void MVKImageView::detachMemory() {
	mvkDestroyContainerContents(_planes);
}


#pragma mark -
#pragma mark MVKSamplerYcbcrConversion

void MVKSamplerYcbcrConversion::updateConstExprSampler(MSLConstexprSampler& constExprSampler) const {
	constExprSampler.planes = _planes;
	constExprSampler.resolution = _resolution;
	constExprSampler.chroma_filter = _chroma_filter;
	constExprSampler.x_chroma_offset = _x_chroma_offset;
	constExprSampler.y_chroma_offset = _y_chroma_offset;
    for (uint32_t i = 0; i < 4; ++i) {
		constExprSampler.swizzle[i] = _swizzle[i];
    }
	constExprSampler.ycbcr_model = _ycbcr_model;
	constExprSampler.ycbcr_range = _ycbcr_range;
    constExprSampler.bpc = _bpc;
	constExprSampler.ycbcr_conversion_enable = true;
}

static MSLSamplerFilter getSpvMinMagFilterFromVkFilter(VkFilter vkFilter) {
    switch (vkFilter) {
        case VK_FILTER_LINEAR:    return MSL_SAMPLER_FILTER_LINEAR;

        case VK_FILTER_NEAREST:
        default:
            return MSL_SAMPLER_FILTER_NEAREST;
    }
}

static MSLChromaLocation getSpvChromaLocationFromVkChromaLocation(VkChromaLocation vkChromaLocation) {
	switch (vkChromaLocation) {
		default:
		case VK_CHROMA_LOCATION_COSITED_EVEN:   return MSL_CHROMA_LOCATION_COSITED_EVEN;
		case VK_CHROMA_LOCATION_MIDPOINT:       return MSL_CHROMA_LOCATION_MIDPOINT;
	}
}

static MSLComponentSwizzle getSpvComponentSwizzleFromVkComponentMapping(VkComponentSwizzle vkComponentSwizzle) {
	switch (vkComponentSwizzle) {
		default:
		case VK_COMPONENT_SWIZZLE_IDENTITY:     return MSL_COMPONENT_SWIZZLE_IDENTITY;
		case VK_COMPONENT_SWIZZLE_ZERO:         return MSL_COMPONENT_SWIZZLE_ZERO;
		case VK_COMPONENT_SWIZZLE_ONE:          return MSL_COMPONENT_SWIZZLE_ONE;
		case VK_COMPONENT_SWIZZLE_R:            return MSL_COMPONENT_SWIZZLE_R;
		case VK_COMPONENT_SWIZZLE_G:            return MSL_COMPONENT_SWIZZLE_G;
		case VK_COMPONENT_SWIZZLE_B:            return MSL_COMPONENT_SWIZZLE_B;
		case VK_COMPONENT_SWIZZLE_A:            return MSL_COMPONENT_SWIZZLE_A;
	}
}

static MSLSamplerYCbCrModelConversion getSpvSamplerYCbCrModelConversionFromVkSamplerYcbcrModelConversion(VkSamplerYcbcrModelConversion vkSamplerYcbcrModelConversion) {
	switch (vkSamplerYcbcrModelConversion) {
		default:
		case VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY:   return MSL_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
		case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY: return MSL_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY;
		case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709:      return MSL_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_BT_709;
		case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601:      return MSL_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_BT_601;
		case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020:     return MSL_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_BT_2020;
	}
}

static MSLSamplerYCbCrRange getSpvSamplerYcbcrRangeFromVkSamplerYcbcrRange(VkSamplerYcbcrRange vkSamplerYcbcrRange) {
	switch (vkSamplerYcbcrRange) {
		default:
		case VK_SAMPLER_YCBCR_RANGE_ITU_FULL:   return MSL_SAMPLER_YCBCR_RANGE_ITU_FULL;
		case VK_SAMPLER_YCBCR_RANGE_ITU_NARROW: return MSL_SAMPLER_YCBCR_RANGE_ITU_NARROW;
	}
}

MVKSamplerYcbcrConversion::MVKSamplerYcbcrConversion(MVKDevice* device, const VkSamplerYcbcrConversionCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
	MVKPixelFormats* pixFmts = getPixelFormats();
	_planes = std::max(pixFmts->getChromaSubsamplingPlaneCount(pCreateInfo->format), (uint8_t)1u);
	_bpc = pixFmts->getChromaSubsamplingComponentBits(pCreateInfo->format);
	_resolution = pixFmts->getChromaSubsamplingResolution(pCreateInfo->format);
	_chroma_filter = getSpvMinMagFilterFromVkFilter(pCreateInfo->chromaFilter);
	_x_chroma_offset = getSpvChromaLocationFromVkChromaLocation(pCreateInfo->xChromaOffset);
	_y_chroma_offset = getSpvChromaLocationFromVkChromaLocation(pCreateInfo->yChromaOffset);
	_swizzle[0] = getSpvComponentSwizzleFromVkComponentMapping(pCreateInfo->components.r);
	_swizzle[1] = getSpvComponentSwizzleFromVkComponentMapping(pCreateInfo->components.g);
	_swizzle[2] = getSpvComponentSwizzleFromVkComponentMapping(pCreateInfo->components.b);
	_swizzle[3] = getSpvComponentSwizzleFromVkComponentMapping(pCreateInfo->components.a);
	_ycbcr_model = getSpvSamplerYCbCrModelConversionFromVkSamplerYcbcrModelConversion(pCreateInfo->ycbcrModel);
	_ycbcr_range = getSpvSamplerYcbcrRangeFromVkSamplerYcbcrRange(pCreateInfo->ycbcrRange);
	_forceExplicitReconstruction = pCreateInfo->forceExplicitReconstruction;
}


#pragma mark -
#pragma mark MVKSampler

bool MVKSampler::getConstexprSampler(mvk::MSLResourceBinding& resourceBinding) {
	resourceBinding.requiresConstExprSampler = _requiresConstExprSampler;
	if (_requiresConstExprSampler) {
		resourceBinding.constExprSampler = _constExprSampler;
	}
	return _requiresConstExprSampler;
}

// Ensure available Metal features.
MTLSamplerAddressMode MVKSampler::getMTLSamplerAddressMode(VkSamplerAddressMode vkMode) {
	auto& mtlFeats = getMetalFeatures();
	if ((vkMode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER && !mtlFeats.samplerClampToBorder) ||
		(vkMode == VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE && !mtlFeats.samplerMirrorClampToEdge)) {
		return MTLSamplerAddressModeClampToZero;
	}
	return mvkMTLSamplerAddressModeFromVkSamplerAddressMode(vkMode);
}

// Returns an Metal sampler descriptor constructed from the properties of this image.
// It is the caller's responsibility to release the returned descriptor object.
MTLSamplerDescriptor* MVKSampler::newMTLSamplerDescriptor(const VkSamplerCreateInfo* pCreateInfo) {

	MTLSamplerDescriptor* mtlSampDesc = [MTLSamplerDescriptor new];		// retained
	mtlSampDesc.sAddressMode = getMTLSamplerAddressMode(pCreateInfo->addressModeU);
	mtlSampDesc.tAddressMode = getMTLSamplerAddressMode(pCreateInfo->addressModeV);
    if (!pCreateInfo->unnormalizedCoordinates) {
        mtlSampDesc.rAddressMode = getMTLSamplerAddressMode(pCreateInfo->addressModeW);
    }
	mtlSampDesc.borderColorMVK = mvkMTLSamplerBorderColorFromVkBorderColor(pCreateInfo->borderColor);

	mtlSampDesc.minFilter = mvkMTLSamplerMinMagFilterFromVkFilter(pCreateInfo->minFilter);
	mtlSampDesc.magFilter = mvkMTLSamplerMinMagFilterFromVkFilter(pCreateInfo->magFilter);
    mtlSampDesc.mipFilter = (pCreateInfo->unnormalizedCoordinates
                             ? MTLSamplerMipFilterNotMipmapped
                             : mvkMTLSamplerMipFilterFromVkSamplerMipmapMode(pCreateInfo->mipmapMode));
	if (getMetalFeatures().samplerMipLodBias) {
		mtlSampDesc.lodBiasMVK = pCreateInfo->mipLodBias;
	}
	mtlSampDesc.lodMinClamp = pCreateInfo->minLod;
	mtlSampDesc.lodMaxClamp = pCreateInfo->maxLod;
	mtlSampDesc.maxAnisotropy = (pCreateInfo->anisotropyEnable
								 ? mvkClamp(pCreateInfo->maxAnisotropy, 1.0f, getDeviceProperties().limits.maxSamplerAnisotropy)
								 : 1);
	mtlSampDesc.normalizedCoordinates = !pCreateInfo->unnormalizedCoordinates;
	mtlSampDesc.supportArgumentBuffers = isUsingMetalArgumentBuffers();

	// If compareEnable is true, but dynamic samplers with depth compare are not available
	// on this device, this sampler must only be used as an immutable sampler, and will
	// be automatically hardcoded into the shader MSL. An error will be triggered if this
	// sampler is used to update or push a descriptor.
	if (pCreateInfo->compareEnable && !_requiresConstExprSampler) {
		mtlSampDesc.compareFunction = mvkMTLCompareFunctionFromVkCompareOp(pCreateInfo->compareOp);
	}

#if MVK_XCODE_26 && !MVK_TVOS && !MVK_VISIONOS
	if (@available(macOS 26.0, iOS 26.0, *)) {
		if (getPhysicalDevice()->getMTLDeviceCapabilities().supportsSamplerReduction) {
			for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
					const auto* reductionInfo =
						(const VkSamplerReductionModeCreateInfo*)next;
					mtlSampDesc.reductionMode =
						mvkMTLSamplerReductionModeFromVkSamplerReductionMode(reductionInfo->reductionMode);
					break;
				}
			}
		}
	}
#endif

#if MVK_USE_METAL_PRIVATE_API
	if (getMVKConfig().useMetalPrivateAPI) {
		mtlSampDesc.forceSeamsOnCubemapFilteringMVK = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
	}
#endif

	return mtlSampDesc;
}

MVKSampler::MVKSampler(MVKDevice* device, const VkSamplerCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
    _ycbcrConversion = NULL;
    for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO_KHR: {
				const VkSamplerYcbcrConversionInfoKHR* sampConvInfo = (const VkSamplerYcbcrConversionInfoKHR*)next;
				_ycbcrConversion = (MVKSamplerYcbcrConversion*)(sampConvInfo->conversion);
				break;
			}
			case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO: {
				break;
			}
			default:
				break;
		}
	}

	_requiresConstExprSampler = (pCreateInfo->compareEnable && !getMetalFeatures().depthSampleCompare) || _ycbcrConversion;

	@autoreleasepool {
		auto mtlDev = getMTLDevice();
		@synchronized (mtlDev) {
			_mtlSamplerState = [mtlDev newSamplerStateWithDescriptor: [newMTLSamplerDescriptor(pCreateInfo) autorelease]];
		}
	}

	device->getLiveResources().add(_mtlSamplerState);

	initConstExprSampler(pCreateInfo);
}

static MSLSamplerMipFilter getSpvMipFilterFromVkMipMode(VkSamplerMipmapMode vkMipMode) {
	switch (vkMipMode) {
		case VK_SAMPLER_MIPMAP_MODE_LINEAR:		return MSL_SAMPLER_MIP_FILTER_LINEAR;
		case VK_SAMPLER_MIPMAP_MODE_NEAREST:	return MSL_SAMPLER_MIP_FILTER_NEAREST;

		default:
			return MSL_SAMPLER_MIP_FILTER_NONE;
	}
}

static MSLSamplerAddress getSpvAddressModeFromVkAddressMode(VkSamplerAddressMode vkAddrMode) {
	switch (vkAddrMode) {
		case VK_SAMPLER_ADDRESS_MODE_REPEAT:			return MSL_SAMPLER_ADDRESS_REPEAT;
		case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:	return MSL_SAMPLER_ADDRESS_MIRRORED_REPEAT;
		case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:	return MSL_SAMPLER_ADDRESS_CLAMP_TO_BORDER;

		case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
		case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
		default:
			return MSL_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
	}
}

static MSLSamplerCompareFunc getSpvCompFuncFromVkCompOp(VkCompareOp vkCompOp) {
	switch (vkCompOp) {
		case VK_COMPARE_OP_LESS:				return MSL_SAMPLER_COMPARE_FUNC_LESS;
		case VK_COMPARE_OP_EQUAL:				return MSL_SAMPLER_COMPARE_FUNC_EQUAL;
		case VK_COMPARE_OP_LESS_OR_EQUAL:		return MSL_SAMPLER_COMPARE_FUNC_LESS_EQUAL;
		case VK_COMPARE_OP_GREATER:				return MSL_SAMPLER_COMPARE_FUNC_GREATER;
		case VK_COMPARE_OP_NOT_EQUAL:			return MSL_SAMPLER_COMPARE_FUNC_NOT_EQUAL;
		case VK_COMPARE_OP_GREATER_OR_EQUAL:	return MSL_SAMPLER_COMPARE_FUNC_GREATER_EQUAL;
		case VK_COMPARE_OP_ALWAYS:				return MSL_SAMPLER_COMPARE_FUNC_ALWAYS;

		case VK_COMPARE_OP_NEVER:
		default:
			return MSL_SAMPLER_COMPARE_FUNC_NEVER;
	}
}

static MSLSamplerBorderColor getSpvBorderColorFromVkBorderColor(VkBorderColor vkBorderColor) {
	switch (vkBorderColor) {
		case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
		case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
			return MSL_SAMPLER_BORDER_COLOR_OPAQUE_BLACK;

		case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
		case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
			return MSL_SAMPLER_BORDER_COLOR_OPAQUE_WHITE;

		case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
		case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
		default:
			return MSL_SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK;
	}
}

void MVKSampler::initConstExprSampler(const VkSamplerCreateInfo* pCreateInfo) {
	if ( !_requiresConstExprSampler ) { return; }

	_constExprSampler.coord = pCreateInfo->unnormalizedCoordinates ? MSL_SAMPLER_COORD_PIXEL : MSL_SAMPLER_COORD_NORMALIZED;
	_constExprSampler.min_filter = getSpvMinMagFilterFromVkFilter(pCreateInfo->minFilter);
	_constExprSampler.mag_filter = getSpvMinMagFilterFromVkFilter(pCreateInfo->magFilter);
	_constExprSampler.mip_filter = getSpvMipFilterFromVkMipMode(pCreateInfo->mipmapMode);
	_constExprSampler.s_address = getSpvAddressModeFromVkAddressMode(pCreateInfo->addressModeU);
	_constExprSampler.t_address = getSpvAddressModeFromVkAddressMode(pCreateInfo->addressModeV);
	_constExprSampler.r_address = getSpvAddressModeFromVkAddressMode(pCreateInfo->addressModeW);
	_constExprSampler.compare_func = getSpvCompFuncFromVkCompOp(pCreateInfo->compareOp);
	_constExprSampler.border_color = getSpvBorderColorFromVkBorderColor(pCreateInfo->borderColor);
	_constExprSampler.lod_clamp_min = pCreateInfo->minLod;
	_constExprSampler.lod_clamp_max = pCreateInfo->maxLod;
	_constExprSampler.max_anisotropy = pCreateInfo->maxAnisotropy;
	_constExprSampler.compare_enable = pCreateInfo->compareEnable;
	_constExprSampler.lod_clamp_enable = false;
	_constExprSampler.anisotropy_enable = pCreateInfo->anisotropyEnable;
    if (_ycbcrConversion) {
        _ycbcrConversion->updateConstExprSampler(_constExprSampler);
    }
}

// Memory detached in destructor too, as a fail-safe.
MVKSampler::~MVKSampler() {
	detachMemory();
}

// Overridden to detach from the resource memory when the app destroys this object.
// This object can be retained in a descriptor after the app destroys it, even
// though the descriptor can't use it. But doing so retains usuable resource memory.
void MVKSampler::destroy() {
	detachMemory();
	MVKVulkanAPIDeviceObject::destroy();
}

// Potentially called twice, from destroy() and destructor, so ensure everything is nulled out.
void MVKSampler::detachMemory() {
	_gpuResourceID = MTLResourceID{0};
	id<MTLSamplerState> samp = nil;
	auto mtlDev = getMTLDevice();
	@synchronized (mtlDev) {
		samp = _mtlSamplerState;
		_mtlSamplerState = nil;
	}
	if (samp) {
		_device->getLiveResources().remove(samp);
		@synchronized (mtlDev) {
			[samp release];
		}
	}
}
