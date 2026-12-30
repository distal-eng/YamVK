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
#include "MVKMetalFXManager.h"
#include "MVKTestKnobs.h"
#include <atomic>
#include <cstdio>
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

// MVK_IMGPLANE_TEST_NO_RECYCLE=1 disables the format-view recycle lookup in
// MVKImagePlane::getMTLTexture(MTLPixelFormat), restoring the pre-fix "retire and rebuild"
// behaviour EXACTLY.
//
// ⚠ THIS EXISTS SO THE GATE CAN PROVE ITS OWN FAULT-INJECTION, every run, instead of once on a
// diagnostic build that nobody rebuilds later. The earlier revision shipped a first-cut
// boundedness gate that PASSED on the very bug it was written for, and only a hand-built
// diagnostic exposed that. A derivation count cannot distinguish "bounded" from "the probe
// never reached the code", so both behaviors are checked: bounded with the lookup, and
// unbounded WITHOUT it. Read once, like every other test knob here (getenv, not MVKConfig —
// MVKConfig is not populated on this path in external loaders).
static bool mvkImagePlaneNoRecycle() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noRecycle = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_RECYCLE");
		return mvkTestKnobOn(s);
	}();
	return noRecycle;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_RECYCLE=1 disables the _rotatedViews recycle scan in
// MVKImageViewPlane::getMTLTexture(), so every base change derives a brand-new view.
//
// ⚠ THE SIBLING CACHE HAS HAD SUCH A KNOB previously; the class that carries the ACTUAL
// v1.4.2 fix did not, and its two boundedness gates could therefore only prove that the record
// channel was alive (derivations != 0), never that their thresholds still separate fixed from
// broken. That distinction is not academic here: the diagnostic build those thresholds were
// cut against no longer exists in any usable form — the R record shipped WITH the fix, so the
// previous build emits no R records at all and reports "0 derive / 0 recycle" (measured
// earlier). A knob is the only diagnostic that survives a rebuild.
static bool mvkImageViewNoRecycle() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noRecycle = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_RECYCLE");
		return mvkTestKnobOn(s);
	}();
	return noRecycle;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_INFER_BASE=1 restores upstream v1.4.2's four-step base INFERENCE at the top of
// matchesMTLTextureViewBase(), in front of the recorded-base comparison that replaced it.
//
// ⚠ THIS IS THE MERGE-ERA DEFECT ITSELF, not an approximation of it. Upstream walks the cached
// view's parentTexture/rootTexture chain, which for a 2D-view-of-3D or block-texel view is the
// heap ALIAS texture and never the image's own — so all four steps miss on EVERY call, the
// mismatch branch fires per USE rather than per rebase, and the view is rebuilt each time.
// Armed alone it produces the churn shape (one derive, a recycle per use); armed together with
// MVK_IMGVIEW_TEST_NO_RECYCLE it reproduces the shipped regression exactly (a derive per use),
// which is the only arm covering the 512-derive leak that no threshold in the net had ever been
// shown failing on. It is also the ONLY caller mvkGetRootMTLTexture()/mvkGetBaseMTLTexture()
// have: without it they are dead code that warns on every build.
static bool mvkImageViewInferBase() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool inferBase = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_INFER_BASE");
		return mvkTestKnobOn(s);
	}();
	return inferBase;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_BASE_MATCH=1 forces matchesMTLTextureViewBase() to answer false without
// looking at anything, so every resolve takes the mismatch branch.
//
// ⚠ NOT A DUPLICATE OF INFER_BASE. Inference is upstream's WRONG answer for one shape; this is
// NO answer for any shape, which is what a gate over mid-life rebases needs: with the predicate
// dead, the recycle lookup — not the predicate — is what still bounds _rotatedViews, and the
// growth shows up as recycles rather than derivations (diagnostic checks assert
// recycle == K for exactly this reason, and hard-errors on recycle == 0).
static bool mvkImageViewNoBaseMatch() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noMatch = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_BASE_MATCH");
		return mvkTestKnobOn(s);
	}();
	return noMatch;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_BASE_RETAIN=1 pushes the base into _rotatedViews UNRETAINED, while the
// matching [pv.first release] stays in both free sites (sweepRotatedViews and
// ~MVKImageViewPlane), reproducing the merge-era ownership hole.
//
// ⚠ THIS IS AN ARMED FOOT-GUN AND THAT IS THE POINT: nothing else in the net can show that the
// [base retain] at the push site is load-bearing. This is the only ownership
// claim that a single vkDestroyImageView cannot distinguish
// runs with ONE entry and no guard malloc. Arm it and the first resolve after a rebase releases
// the freed base from sweepRotatedViews() — the fault site moved there from the
// predicate's mvkGetMTLTextureIOSurfaceID() deref, which no longer messages the recorded base.
static bool mvkImageViewNoBaseRetain() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noRetain = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_BASE_RETAIN");
		return mvkTestKnobOn(s);
	}();
	return noRetain;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NIL_BASE=<N> substitutes nil for the incoming base on every Nth call to
// MVKImageViewPlane::getMTLTexture(), reproducing on demand what drawable-pool starvation does
// in the field: MVKPresentableSwapchainImage::getMTLTexture() returns
// getCAMetalDrawable().texture, and the vend's retry loop hands back nil when the pool is dry —
// the measured profiling shape. Each substitution emits an "RN sub" obs record (its own prefix:
// the R-record shape checker rejects nil bases BY DESIGN, and this event is a substitution, not
// a derivation), serving as the vacuity floor for nil-base checks.
static int mvkImageViewNilBaseEveryN() {
#if MVK_ENABLE_TEST_KNOBS
	static const int everyN = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NIL_BASE");
		return (s && *s) ? atoi(s) : 0;
	}();
	return everyN;
#else
	return 0;
#endif
}

// MVK_IMGVIEW_TEST_NIL_DISCARDS=1 restores the legacy response to a nil base: fall into
// the mismatch branch, which drops the cached alias (releaseMTLTexture), fails the derive
// (newMTLTextureFromBaseMTLTexture(nil) — log-only MVKAssert under NDEBUG), and returns nil to
// the encoder. Diagnostic toggle for the guard below; nil-base fault-injection checks require
// it and asserts the old failure shape comes back.
static bool mvkImageViewNilBaseDiscards() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool discards = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NIL_DISCARDS");
		return mvkTestKnobOn(s);
	}();
	return discards;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_SURF_EQUIV=1 disables the IOSurface-equivalence clause of
// matchesMTLTextureViewBase() entirely, so only pointer equality can match. The diagnostic
// for surface-equivalence checks: with the clause dead, every same-surface re-wrap becomes a
// mismatch and derives once per rebase — which is what shows the arm's `derives == 2` (and its
// `R hit` floor) still separate a working equivalence from a dead one on the dylib under test.
static bool mvkImageViewNoSurfEquiv() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noEquiv = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_SURF_EQUIV");
		return mvkTestKnobOn(s);
	}();
	return noEquiv;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_ROTATED_SWEEP=1 disables the non-swapchain release-at-detection sweep in
// MVKImageViewPlane::getMTLTexture(), restoring the legacy park-forever behavior
// exactly: one parked pair per rebase, both halves held until the VkImageView dies.
//
// Note: the sweep ships together with the updated view-rebind
// thresholds (max nrot == 1), so without this knob those thresholds could never again be shown
// separating swept from unswept on the dylib actually under test — an archived pre-sweep dylib
// would not even carry the same record shape. Sweep diagnostic checks require it and
// asserts the OLD numbers (max nrot == K) come back.
static bool mvkImageViewNoRotatedSweep() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noSweep = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_ROTATED_SWEEP");
		return mvkTestKnobOn(s);
	}();
	return noSweep;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_FREE_ON_RELEASE=1 restores upstream v1.4.2's releaseMTLTexture() body, which
// FREES the current view instead of merely dropping the alias to it.
//
// ⚠ THE ONLY diagnostic FOR THE FIX ITSELF. Restoring the free is a NO-OP for the dEQP
// use_after_copy family at HEAD — with the recorded base in place those views never rebase — so
// pairing this diagnostic with a non-rotating test would yield a misleading result.
// A swapchain drawable pool does rotate, so that is where it bites: the recycle lookup
// hands back a view this function already freed, and ~MVKImageViewPlane then over-releases it.
static bool mvkImageViewFreeOnRelease() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool freeOnRelease = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_FREE_ON_RELEASE");
		return mvkTestKnobOn(s);
	}();
	return freeOnRelease;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_SKIP_PREDETACH_RELEASE=1 skips MVKSwapchainImage::destroy()'s pre-detach
// release loop, so ~MVKImagePlane's own pass arrives with a NON-EMPTY view map and _device
// already null.
//
// ⚠ THAT STATE IS WHAT THE NULL GUARDS IN MVKImagePlane::releaseMTLTexture() EXIST FOR, and it
// is unreachable in every run today — the pre-detach loop always empties both containers first,
// so the guards are dead code that no gate can exercise. With this armed they are the only thing
// between the destructor and the crash the guards were written for.
static bool mvkImagePlaneSkipPreDetachRelease() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool skipRelease = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_SKIP_PREDETACH_RELEASE");
		return mvkTestKnobOn(s);
	}();
	return skipRelease;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_NO_NULL_DEVICE_GUARD=1 restores the UNGUARDED body of
// MVKImagePlane::releaseMTLTexture — the shape that crashed previously.
//
// ⚠ THIS IS THE diagnostic FOR THE NULL GUARDS, and without it they cannot be registered at
// all: with the pre-detach release loop in place the destructor's second pass always arrives with
// both containers empty, so the guards are never even evaluated against a null device and any
// gate over them passes vacuously. Armed together with
// MVK_IMGPLANE_TEST_SKIP_PREDETACH_RELEASE=1 it reproduces the original fault exactly: a
// swapchain plane holding one format view, `_device` already nulled by detachSwapchain(), and an
// unconditional dev->removeResidency()/live->remove() on top of it.
static bool mvkImagePlaneNoNullDeviceGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_NULL_DEVICE_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_BASE_ONLY=1 drops the FORMAT conjunct from the retired-view recycle scan, so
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
#if MVK_ENABLE_TEST_KNOBS
	static const bool baseOnly = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_BASE_ONLY");
		return mvkTestKnobOn(s);
	}();
	return baseOnly;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_LIVE_READD=1 makes the recycle path re-add the recycled view to the
// live-resource set — the exact thing the comment at that call site forbids.
//
// ⚠ THE HARM IS SILENT AND IS NOT AT THIS CALL SITE. MVKLiveList is refcounted and remove()
// erases only at count 1, so a stray add leaves the count at 2 against a single teardown remove;
// isLive() then answers TRUE for a freed texture and the descriptor path binds it instead of
// substituting nil. Nothing crashes where the mistake is made. The source invariant
// (live-resource invariant) catches the shape; this knob is what proves the RUNTIME gate can
// see it once the ledger is forced on.
static bool mvkImagePlaneLiveReadd() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool readd = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_LIVE_READD");
		return mvkTestKnobOn(s);
	}();
	return readd;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_LOCK_BASE_FETCH=1 moves the base-texture fetch in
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
#if MVK_ENABLE_TEST_KNOBS
	static const bool lockFetch = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_LOCK_BASE_FETCH");
		return mvkTestKnobOn(s);
	}();
	return lockFetch;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_NO_BINDING_GUARD=1 removes the emptiness check on
// dvcMem->_imageMemoryBindings before its [0] is dereferenced.
static bool mvkImagePlaneNoBindingGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_BINDING_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_HEAP_MEMTYPE_MASK IS RETIRED. It restored a narrowing of
// getMemoryRequirements() that no longer exists: memoryTypeBits is now UNIFORM over the
// (tiling, sparse, protected, transient) class, so the placement-heap image is OFFERED the
// lazily-allocated type and ensureMTLHeap(true) backs it. The two knobs that replace it are
// MVK_MEMTYPE_TEST_NO_UNIFORM_CLASS (restores both narrowings, the advertisement
// diagnostic) and MVK_MEMTYPE_TEST_NO_HEAP_PROMOTE (keeps the wide advertisement and removes
// the backing, preventing a null-heap fault). Leaving the old name behind
// as a no-op would be worse than deleting it: a knob that can no longer reach the branch it names
// is a diagnostic that passes for the wrong reason.

// MVK_MEMTYPE_TEST_NO_UNIFORM_CLASS=1 restores BOTH narrowings of
// MVKImage::getMemoryRequirements() on the SAME binary: the inherited INPUT_ATTACHMENT one and the
// fork's own view-compatibility one. It is the red half of the memory-type-class test's 2x2 — the archived
// builds fail similarly, while toggling this knob isolates the delta to this hunk rather than the
// build. Setting it makes the driver violate the memoryTypeBits-per-class rule again, so it is a
// test knob and nothing else.
static bool mvkImageNoUniformMemTypeClass() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noUniform = [] {
		const char* s = getenv("MVK_MEMTYPE_TEST_NO_UNIFORM_CLASS");
		return mvkTestKnobOn(s);
	}();
	return noUniform;
#else
	return false;
#endif
}

// Companion test knob, MVK_MEMTYPE_TEST_NO_HEAP_PROMOTE, lives in MVKDeviceMemory.mm beside the
// promotion it suppresses — a knob read in a different file from the branch it steers is how a
// diagnostic quietly stops matching its own comment.)

// MVK_IMGVIEW_TEST_NO_HEAP_GUARD=1 removes the null-heap early return in
// newMTLTextureFromBaseMTLTexture(), restoring the assert-and-fall-through shape that dereferenced
// a null MVKImage::getHeapAllocation() under NDEBUG.
static bool mvkImageViewNoHeapGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_HEAP_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGVIEW_TEST_NO_ALIAS_PLACE_GUARD=1 removes the MTLHeap-contract REFUSAL that
// MVKImageViewPlane:newMTLTextureFromBaseMTLTexture applies to the VIEW-ALIAS placement ,
// so an offset whose alias runs past the end of the image's own allocation is handed to Metal
// again — the exact pre-fix state.
//
// Note: it is not a fault injector, and that distinction matters here. The
// MVK_IMGPLANE_TEST_HEAP_OFFSET_SKEW exists because no CONFORMING application can reach the base
// placement's misalignment. This site needs no such help: a plain BC1 array image with
// VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT reaches the violation through views that satisfy
// every VU (VUID-VkImageViewCreateInfo-image-07072 / -09487 / -01583, validusage.json 1.4.350).
// Measured, both slices, on the pre-fix dylib: a 320x320 BC1_RGB_UNORM_BLOCK image with 4 mips and
// 3 layers loses the views at (mip 2, layer 2) and (mip 3, layer 2) SILENTLY, and dies with
// SIGABRT under MTL_DEBUG_LAYER=1. This knob reproduces the failure on a single build:
// it proves the arm's green comes from this hunk rather than from anything else on the build.
static bool mvkImageViewNoAliasPlaceGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGVIEW_TEST_NO_ALIAS_PLACE_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_HEAP_OFFSET_SKEW=<bytes> adds <bytes> to the placement offset that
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
#if MVK_ENABLE_TEST_KNOBS
	static const NSUInteger skew = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_HEAP_OFFSET_SKEW");
		return s ? (NSUInteger)strtoull(s, nullptr, 0) : (NSUInteger)0;
	}();
	return skew;
#else
	return (NSUInteger)0;
#endif
}

// MVK_IMGPLANE_TEST_NO_HEAP_ALIGN_GUARD=1 removes the alignment REFUSAL in
// MVKImagePlane::getMTLTexture()'s placement arm, so a misaligned offset is handed to Metal
// instead of being declined. It exists to reach the SECOND guard: Metal then returns nil
// (measured across 5/5 cells on both architectures, and the debug layer
// names it — "Cannot place resource at offset 64 which is not aligned to 128 bytes"), and the null
// check is what stops that nil from being made resident, stored in _mtlTexture and encoded into a
// blit. ⚠ Without the null check that path is a process fault, not a zeroed image: measured on
// prior builds, a 16x16 RGBA8 image bound at offset 64 died with SIGSEGV inside the first
// vkCmdCopyBufferToImage. Two knobs, two guards, one arm each.
static bool mvkImagePlaneNoHeapAlignGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_HEAP_ALIGN_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_NO_HOSTSHADOW_GUARD=1 removes the linear-host-shadow REFUSAL in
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
#if MVK_ENABLE_TEST_KNOBS
	static const bool noGuard = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_HOSTSHADOW_GUARD");
		return mvkTestKnobOn(s);
	}();
	return noGuard;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_NO_PREINIT_PUSH=1 removes the PREINITIALIZED push from
// MVKImage:hostTransitionLayout , so a host write made through the memory mapping after
// vkBindImageMemory has no delivery channel in the CTS's own call sequence and the image reads
// back as whatever the bind-time push left in it. It is the INJECTOR for gate: it makes
// the pre-fix cell reachable on the SAME build as the fix, which an previous build cannot do for
// a record that ships WITH the fix.
static bool mvkImagePlaneNoPreinitPush() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noPush = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_NO_PREINIT_PUSH");
		return mvkTestKnobOn(s);
	}();
	return noPush;
#else
	return false;
#endif
}

// MVK_IMGPLANE_TEST_OLD_PLACEMENT_RECURRENCE=1 restores the pre-fix arithmetic in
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
#if MVK_ENABLE_TEST_KNOBS
	static const bool old = [] {
		const char* s = getenv("MVK_IMGPLANE_TEST_OLD_PLACEMENT_RECURRENCE");
		return mvkTestKnobOn(s);
	}();
	return old;
#else
	return false;
#endif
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

struct MVKScopedMetalFXBackingInvalidation {
	MVKImage* image = nullptr;
	bool active = false;
	~MVKScopedMetalFXBackingInvalidation() {
		if (active && image) {
			image->invalidateMetalFXBacking();
		}
	}
};

MVKVulkanAPIObject* MVKImagePlane::getVulkanAPIObject() { return _image; }

id<MTLTexture> MVKImagePlane::getMTLTexture() {
    if ( !_image->_vkFormat ) { return nil; }
    id<MTLTexture> fastTex = _mtlTexture.load(std::memory_order_acquire);
    if (fastTex) {
        if (fastTex.storageMode == MTLStorageModeMemoryless &&
            _image->getMTLStorageMode() != MTLStorageModeMemoryless) {
            _image->materializeMemorylessBacking();
        } else {
            return fastTex;
        }
    }
    MVKImageMemoryBinding* memoryBinding = getMemoryBinding();
    if (!memoryBinding || (!memoryBinding->_deviceMemory && !_image->_isSwapchainImage && !_image->_ioSurface && !_image->_isSparse)) { return nil; }
    MVKDeviceMemory* dvcMem = memoryBinding ? memoryBinding->_deviceMemory : nullptr;
    const bool isNonOwnerDedicatedAlias = !_image->_isSwapchainImage &&
                                          _image->_isAliasable &&
                                          dvcMem &&
                                          dvcMem->isDedicatedAllocation() &&
                                          !dvcMem->isDedicatedOwnerImage(_image);
    MVKScopedMetalFXBackingInvalidation mfxInvalidate{ _image, false };
    MVKScopedImageTempTextures tempRel{ _image->getMTLDevice() };
    bool donorMayHaveIOSurface = false;
    bool donorUnavailable = false;
    if (isNonOwnerDedicatedAlias) {
        const bool requirePrivate = (_image->getMTLStorageMode() != MTLStorageModeMemoryless);
        tempRel.preRetainedDonorTex = dvcMem->newDedicatedOwnerMTLTexture(_planeIndex, _mtlPixFmt,
                                                                          requirePrivate,
                                                                          mvkImagePlaneNoBindingGuard(),
                                                                          &donorMayHaveIOSurface,
                                                                          &donorUnavailable);
    }
    {
        MVKDeferredPlaneWarning deferredWarn;
        // Lock and check again in case another thread has created the texture.
        lock_guard<mutex> lock(_image->_lock);
        id<MTLTexture> curTex = _mtlTexture.load(std::memory_order_relaxed);
        if (curTex) {
            if (curTex.storageMode == MTLStorageModeMemoryless &&
                _image->getMTLStorageMode() != MTLStorageModeMemoryless) {
                for (MVKImagePlane* p : _image->_planes) {
                    p->_mtlResourceID.store(0, std::memory_order_release);
                    p->_mtlTexelBufferGPUAddress.store(0, std::memory_order_release);
                    if (id<MTLTexture> pOld = p->_mtlTexture.load(std::memory_order_relaxed)) {
                        if (pOld.storageMode == MTLStorageModeMemoryless) {
                            p->_mtlTexture.store(nil, std::memory_order_release);
                            if (p->_retiredMemorylessMTLTexture && p->_retiredMemorylessMTLTexture != pOld && tempRel.displacedCnt < 3) {
                                tempRel.displacedRetired[tempRel.displacedCnt++] = p->_retiredMemorylessMTLTexture;
                            }
                            p->_retiredMemorylessMTLTexture = pOld;
                        }
                    }
                    for (auto& elem : p->_mtlTextureViews) {
                        if (elem.second) { p->_retiredMTLTextureViews.push_back(elem.second); }
                    }
                    p->_mtlTextureViews.clear();
                }
                _image->_hasMaterializedMemorylessBacking.store(true, std::memory_order_release);
                _image->_metalFXBackingEpoch.fetch_add(1u, std::memory_order_acq_rel);
                mfxInvalidate.active = true;
            } else {
                return curTex;
            }
        }

        MTLTextureDescriptor* mtlTexDesc = newMTLTextureDescriptor();    // temp retain

        // 2D-view-on-3D and block-texel views need a heap-backed texture to alias the memory. ensureMTLHeap() can return
        // true without creating a heap, so create one if possible, then check getMTLHeap() for an actual heap.
        if (!_image->_isSparse && (_image->_is2DViewOn3DImageCompatible || _image->_isBlockTexelViewCompatible)) {
            //  — ask for a REAL heap: `true` promotes a memoryless allocation to Private first,
            // because ensureMTLHeap() otherwise answers true without building anything for any
            // storage mode that is not Private or Shared on Apple silicon. Since the
            // advertisement offers LAZILY_ALLOCATED to these images (memoryTypeBits is uniform over
            // the class), so this call is what makes that offer honest rather than a null-heap
            // crash. Then RE-READ the descriptor's storage mode: it was sampled above, before the
            // promotion, and Metal requires a placed texture's storage mode to equal its heap's.
            if (dvcMem) { dvcMem->ensureMTLHeap(true); }
            mtlTexDesc.storageMode = _image->getMTLStorageMode();
        }
        const bool hasImportedPlacedTexHeap = dvcMem && dvcMem->_importsMetalTexture && dvcMem->_mtlTexture && (dvcMem->_mtlTexture.heap != nil);
        if (!_image->_isSparse && _image->_is2DViewOn3DImageCompatible && !hasImportedPlacedTexHeap && (!dvcMem || !dvcMem->getMTLHeap())) {
            MVKAssert(0, "Creating a 2D view of a 3D texture currently requires a placement heap, which is not available.");
        }
        if (!_image->_isSparse && _image->_isBlockTexelViewCompatible && !hasImportedPlacedTexHeap && (!dvcMem || !dvcMem->getMTLHeap())) {
            MVKAssert(0, "Creating an uncompressed view of a compressed texture currently requires a placement heap, which is not available.");
        }
        if (MTLStorageMode liveStg = _image->getMTLStorageMode(); mtlTexDesc.storageMode != liveStg) {
            mtlTexDesc.storageMode = liveStg;
            mtlTexDesc.usage = _image->getMTLTextureUsage(_mtlPixFmt, _planeIndex);
            mtlTexDesc.hazardTrackingMode = _image->getMTLHazardTrackingMode(_planeIndex);
        }

        // ⚠ NO HOST-COPY STEERING HERE, AND ITS ABSENCE IS DELIBERATE AND MEASURED. From
        // the prior revision this arm was guarded by
        // Optimal-tiling images on host-visible memory with VK_IMAGE_USAGE_HOST_TRANSFER_BIT
        // are kept off placement heaps so linear host memory mappings and Metal's twiddled
        // optimal texture storage do not alias the same backing buffer. 2D-view-on-3D and
        // block-texel-view compatible images are excepted because their views require heap
        // placement aliasing.
        //      of an OPTIMAL image means, in PREINITIALIZED or any other layout.
        //   2. UPSTREAM DOES NOT DELIVER IT EITHER, and is strictly worse in one ordering: at
        //      upstream MoltenVK there is no aliasing guard, so write-then-bind runs replaceRegion:withBytes:
        //      over the span it is reading and REWRITES the application's own memory. This fork
        //      leaves that memory byte-exact and only the texels are wrong.
        //   3. NO CTS CASE CREATES THE SHAPE, closed two independent ways over the CTS source at
        //      upstream CTS (by host-visible image allocation, and by PREINITIALIZED).
        //   4. The driver does not assert the GPU's view for this layout:
        //      Host-visible aliased heap images without host-transfer usage do not assert GPU read-back on the
        //      non-heap path.
        // Note: host-copy delivery does not reach this class, which is inherent to
        // THE CLASS. Without the usage bit the image is not steered off the heap, so its texture
        // stays ALIASED over its own memory; both content-copy sites return early on
        // isTextureAliasedOverOwnMemory(), and vkTransitionImageLayout is barred to it by
        // VUID-VkHostImageLayoutTransitionInfo-image-09055. This class is a superset of the aliased-memory
        // mechanism, not a separate one. RE-OPEN TRIGGER: a shipping title showing texture
        // corruption of this shape. Incidence unmeasured — the counter was designed and
        // deliberately not built, because every answer it could give leads to the same action.
        //
        // ⚠ WHAT IT COSTS, measured on this build by tests
        // Note: host-copy steering trades heap aliasing for safe host memory delivery.
        // The trade-off is stated
        // rather than hidden. MVK_IMGPLANE_TEST_NO_HOSTSHADOW_GUARD=1 removes this refusal and is
        // how tests test reaches the failing cell on this same dylib.
        const bool needsLinearHostShadow =
            mvkIsAnyFlagEnabled(_image->getCombinedUsage(), VK_IMAGE_USAGE_HOST_TRANSFER_BIT) &&
            memoryBinding->isMemoryHostAccessible() &&
            !_image->_isLinear && !_image->_isLinearForAtomics &&
            !_image->_is2DViewOn3DImageCompatible && !_image->_isBlockTexelViewCompatible &&
            !mvkImagePlaneNoHostShadowGuard();
        id<MTLTexture> tex;
        // Use imported or pre-allocated dedicated exported texture from VkDeviceMemory
        if (dvcMem && dvcMem->_mtlTexture &&
            (dvcMem->_importsMetalTexture ||
             (mvkIsAnyFlagEnabled(dvcMem->getExportMemoryHandleTypes(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) &&
              dvcMem->isDedicatedOwnerImage(_image)))) {
            if (dvcMem->_importsMetalTexture && MVKDeviceMemory::extMemTestNoImportExportSplit()) {
                tex = dvcMem->_mtlTexture;
            } else {
                @synchronized (_image->getMTLDevice()) { tex = [dvcMem->_mtlTexture retain]; }
            }
            if (tex.heap) {
                _heapAllocation.heap = tex.heap;
                _heapAllocation.offset = tex.heapOffset;
                _heapAllocation.size = tex.allocatedSize;
                _heapAllocation.align = 1;
            }
            if (mvkMTLTextureHasIOSurface(tex)) { _image->markMayHaveIOSurface(); }
        } else if (_image->_ioSurface) {
            _image->markMayHaveIOSurface();
            tex = [_image->getMTLDevice()
                   newTextureWithDescriptor: mtlTexDesc
                   iosurface: _image->_ioSurface
                   plane: _planeIndex];
        } else if (memoryBinding->_mtlTexelBuffer) {
            tex = [memoryBinding->_mtlTexelBuffer
                   newTextureWithDescriptor: mtlTexDesc
                   offset: memoryBinding->_mtlTexelBufferOffset + _subresources[0].layout.offset
                   bytesPerRow: _subresources[0].layout.rowPitch];
        } else if (_image->useDirectPlacementSparseTexture()) {
            tex = [_image->getMTLDevice() newTextureWithDescriptor: mtlTexDesc];
        } else if (dvcMem && dvcMem->getMTLHeap() && !_image->getIsDepthStencil() &&
                   !needsLinearHostShadow) {
            // Metal support for depth/stencil from heaps is flaky
            //
            // Note: the alignment query moved above the offset, and the offset is now checked
            // AGAINST IT. MTLHeap.h:246 states the contract in the SDK's own words: "Behavior is
            // undefined if `offset + requiredSize > heap.size` and `offset % requiredAlignment !=
            // 0`". This code queried requiredAlignment two lines AFTER computing the offset,
            // recorded it into _heapAllocation.align, and never compared the two. HARDWARE TRUTH,
            // verified across 5 of 5 shape cells on both architectures,
            // deterministic: at offset 64 with align 128 Metal returns NIL, and under
            // MTL_DEBUG_LAYER=1 it names the reason itself — "Offset Validation / Cannot place
            // resource at offset 64 which is not aligned to 128 bytes".
            //
            // Note: refuse, do not round up. Rounding the offset up to
            // texSizeAlign.align. That is wrong here and would be a worse bug than the one it
            // fixes: this offset NAMES WHERE THE APPLICATION'S MEMORY IS. getMTLTextureContent()
            // and updateMTLTextureContent() index `pHostMem + imgLayout.offset` and are correct
            // only because the placement puts the texture's bytes exactly there (see the comment
            // above getMTLTextureContent); vkBindImageMemory promises the image occupies
            // [memoryOffset, memoryOffset + size); and rounding up can run past the end of the
            // heap, which is the OTHER half of the undefined behaviour quoted above. Declining to
            // place costs the aliasing — the same cost, named in the same words, that the
            // host-copy steering above already accepts — and keeps the bytes where the API says.
            //
            // ⚠ AND THE RESULT IS NULL-CHECKED. `tex` was used unconditionally three statements
            // later (tex.storageMode, makeResident(tex), _mtlTexture = tex). Messaging nil is a
            // no-op, so a nil placement produced an image that replaceRegion: writes nowhere,
            // sampling reads as zeros and getBytes: does not fill — the exact failure signature with no
            // Metal error — or, measured on prior builds with a 16x16 RGBA8 image bound at offset 64,
            // a SIGSEGV inside the first vkCmdCopyBufferToImage. Metal also returns nil for
            // reasons this driver does not model (a heap that cannot hold the texture at that
            // offset), so the check is not merely the alignment case restated.
            //
            // ⚠ 2D-VIEW-ON-3D AND BLOCK-TEXEL-VIEW IMAGES LOSE THEIR VIEWS ON THIS FALLBACK, and
            // that is deliberate rather than overlooked. _heapAllocation stays unpopulated, so
            // MVKImage::getHeapAllocation() answers nullptr and
            // MVKImageViewPlane::newMTLTextureFromBaseMTLTexture() returns nil — which is exactly
            // the state a device WITHOUT placement heaps is already in, is what the two MVKAssert
            // guards a few lines above already log-and-continue into under NDEBUG, and is gated by
            // tests A nil base texture is strictly worse: it
            // is the SIGSEGV that memory-type mask exists to prevent.
            if (MTLStorageMode heapStg = _image->getMTLStorageMode(); mtlTexDesc.storageMode != heapStg) {
                mtlTexDesc.storageMode = heapStg;
                mtlTexDesc.usage = _image->getMTLTextureUsage(_mtlPixFmt, _planeIndex);
                mtlTexDesc.hazardTrackingMode = _image->getMTLHazardTrackingMode(_planeIndex);
            }
            const auto texSizeAlign = [dvcMem->getMTLDevice() heapTextureSizeAndAlignWithDescriptor:mtlTexDesc];
            id<MTLHeap> mtlHeap = dvcMem->getMTLHeap();
            const NSUInteger placeOffset = (NSUInteger)(memoryBinding->getDeviceMemoryOffset() +
                                                        _subresources[0].layout.offset) +
                                           mvkImagePlaneHeapOffsetSkew();
            const bool isMisaligned = (texSizeAlign.align != 0) && ((placeOffset % texSizeAlign.align) != 0);
            const bool isHazardMismatch = (_image->requiresTrackedMetalResource(_planeIndex) &&
                                           (mtlHeap.hazardTrackingMode == MTLHazardTrackingModeUntracked));

            tex = nil;
            if (isHazardMismatch) {
                deferredWarn.obj = this;
                snprintf(deferredWarn.text, sizeof(deferredWarn.text),
                         "VkImage %p: declining untracked heap placement for a resource that requires MTLHazardTrackingModeTracked. Falling back to an unplaced tracked texture.", _image);
            } else if (isMisaligned && !mvkImagePlaneNoHeapAlignGuard()) {
                deferredWarn.obj = this;
                snprintf(deferredWarn.text, sizeof(deferredWarn.text),
                         "VkImage %p: declining a heap placement offset %llu that is not a multiple of the %llu-byte alignment Metal reports for this texture. Placing there returns nil and the image would read as zeros. Falling back to an unplaced texture, so writes through images aliasing this memory no longer alias.",
                         _image, (unsigned long long)placeOffset, (unsigned long long)texSizeAlign.align);
            } else {
                tex = [mtlHeap newTextureWithDescriptor: mtlTexDesc offset: placeOffset];
                if (tex) {
                    _heapAllocation.heap = mtlHeap;
                    _heapAllocation.offset = placeOffset;
                    _heapAllocation.size = texSizeAlign.size;
                    _heapAllocation.align = texSizeAlign.align;
                } else {
                    deferredWarn.obj = this;
                    snprintf(deferredWarn.text, sizeof(deferredWarn.text),
                             "VkImage %p: [MTLHeap newTextureWithDescriptor:offset:] returned nil at offset %llu (align %llu, size %llu). Falling back to an unplaced texture, so writes through images aliasing this memory no longer alias.",
                             _image, (unsigned long long)placeOffset, (unsigned long long)texSizeAlign.align, (unsigned long long)texSizeAlign.size);
                }
            }
            if ( !tex ) { tex = [_image->getMTLDevice() newTextureWithDescriptor: mtlTexDesc]; }
            // Note: no makeAliasable call here by design. This branch used to
            // end `if (_image->_isAliasable) { [_mtlTexture makeAliasable]; }` — the MEMBER, which
            // is still nil at this point (the enclosing block is entered only when !_mtlTexture and
            // the assignment is ~35 lines below), so the message has never once been delivered in
            // earlier revisions. Calling `[tex makeAliasable]` would be
            // the WRONG repair, on two SDK citations and one measurement:
            //   · MTLHeap.h:244 — for a placement heap, "Any resources that exist in this heap at
            //     overlapping half-open range [offset, offset + requiredSize) are implicitly
            //     aliased with the new resource." ensureMTLHeap() builds MTLHeapTypePlacement
            //     heaps, so VK_IMAGE_CREATE_ALIAS_BIT is satisfied by the placement itself.
            //   · MTLResource.h:331 — makeAliasable "Allow[s] future heap SUB-ALLOCATIONS to alias
            //     against this resource's memory", and "Once a resource is made aliasable, the
            //     decision cannot be reverted". Sub-allocation is MTLHeapTypeAutomatic's mechanism;
            //     nothing on this path ever calls the automatic newTextureWithDescriptor:.
            //   · Measured on prior builds where the call never ran: two VK_IMAGE_CREATE_ALIAS_BIT
            //     OPTIMAL images over one VkDeviceMemory, written through one and read through the
            //     other, come back byte-exact at bind offsets 0 and 128. The aliasing the call was
            //     meant to buy is already there.
            // Turning a never-delivered message into a live, irreversible state change on every
            // aliasable image would be an unmeasured behaviour change; deleting it is the smallest
            // comment matching the actual behavior.
        } else if (_image->_isAliasable && dvcMem && dvcMem->isDedicatedAllocation() &&
            isNonOwnerDedicatedAlias && !donorUnavailable) {
            tex = tempRel.preRetainedDonorTex;
            tempRel.preRetainedDonorTex = nil;
            if (donorMayHaveIOSurface || mvkMTLTextureHasIOSurface(tex)) {
                _image->markMayHaveIOSurface();
            }
        } else {
            if (isNonOwnerDedicatedAlias && donorUnavailable) {
                deferredWarn.obj = this;
                snprintf(deferredWarn.text, sizeof(deferredWarn.text),
                         "VkImage %p aliases a dedicated allocation whose dedicated image has been destroyed. Its texture can no longer be aliased from that image and is being created independently, so writes through the two images no longer alias.", _image);
            }
            tex = [_image->getMTLDevice() newTextureWithDescriptor: mtlTexDesc];
        }
        if (tex) {
            if (tex.storageMode != MTLStorageModeMemoryless) {
                _image->_device->makeResident(tex);
                _image->_device->getLiveResources().add(tex);
            }
            id<MTLBuffer> texBuf = tex.buffer;
            uint64_t bufAddr = texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
            _mtlTexelBufferGPUAddress.store(bufAddr, std::memory_order_release);
            _mtlResourceID.store(tex.gpuResourceID._impl, std::memory_order_release);
        }
        _mtlTexture.store(tex, std::memory_order_release);

        @synchronized (_image->getMTLDevice()) { [mtlTexDesc release]; }
        propagateDebugName();
        return tex;
    }
    return _mtlTexture.load(std::memory_order_acquire);
}

MTLResourceID MVKImagePlane::getMTLResourceID() {
    if (_image->getIsSwapchainImage()) {
        id<MTLTexture> tex = _image->getMTLTexture(_planeIndex);
        return tex ? tex.gpuResourceID : MTLResourceID{0};
    }
    uint64_t raw = _mtlResourceID.load(std::memory_order_acquire);
    if (raw) { return MTLResourceID{ raw }; }
    id<MTLTexture> tex = _image->getMTLTexture(_planeIndex);
    if ( !tex ) { return MTLResourceID{0}; }
    id<MTLBuffer> texBuf = tex.buffer;
    uint64_t bufAddr = texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
    _mtlTexelBufferGPUAddress.store(bufAddr, std::memory_order_release);
    uint64_t resID = tex.gpuResourceID._impl;
    _mtlResourceID.store(resID, std::memory_order_release);
    return MTLResourceID{ resID };
}

uint64_t MVKImagePlane::getMTLTexelBufferGPUAddress() {
    if (_image->getIsSwapchainImage()) {
        id<MTLTexture> tex = _image->getMTLTexture(_planeIndex);
        if ( !tex ) { return 0; }
        id<MTLBuffer> texBuf = tex.buffer;
        return texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
    }
    if (_mtlResourceID.load(std::memory_order_acquire)) {
        return _mtlTexelBufferGPUAddress.load(std::memory_order_acquire);
    }
    id<MTLTexture> tex = _image->getMTLTexture(_planeIndex);
    if ( !tex ) { return 0; }
    id<MTLBuffer> texBuf = tex.buffer;
    uint64_t bufAddr = texBuf ? ([texBuf gpuAddress] + tex.bufferOffset) : 0;
    _mtlTexelBufferGPUAddress.store(bufAddr, std::memory_order_release);
    return bufAddr;
}

id<MTLTexture> MVKImagePlane::getMTLTexture(MTLPixelFormat mtlPixFmt) {
    // Note: Retrieve the base texture outside of lock to avoid deadlock if it too needs to be lazily created.
    // Delegate to _image in case the method is overriden. (e.g. if it's a swapchain image)
    if (mtlPixFmt == _mtlPixFmt) { return _image->getMTLTexture(_planeIndex); }

    for (uint32_t attempt = 0; attempt < 2; ++attempt) {
        id<MTLTexture> baseTexture = nil;
        if ( !mvkImagePlaneLockBaseFetch() ) { baseTexture = _image->getMTLTexture(_planeIndex); }

        MVKDeferredPresentObsRecord obsRec{ mvkPresentObsPath(), nullptr };
        lock_guard<mutex> lock(_image->_lock);
        if (mvkImagePlaneLockBaseFetch()) { baseTexture = _image->getMTLTexture(_planeIndex); }
        if (!baseTexture) { return nil; }
        if (!mvkImagePlaneLockBaseFetch() && !_image->getIsSwapchainImage() && attempt == 0 &&
            (baseTexture != _mtlTexture.load(std::memory_order_relaxed) ||
             (baseTexture.storageMode == MTLStorageModeMemoryless &&
              _image->getMTLStorageMode() != MTLStorageModeMemoryless))) {
            continue;
        }

        auto& cachedView = _mtlTextureViews[mtlPixFmt];

        // A swapchain image's base texture rotates to a new CAMetalDrawable at every acquire,
        // so a cached format view can be a view of a PRIOR drawable — rendering through it
        // aims at a surface that is meanwhile on screen or owned by another swapchain image.
        // Re-derive when the parent no longer matches; retire (don't release) the old view,
        // since an in-flight command buffer may still reference it.
        if (cachedView && _image->getIsSwapchainImage() && cachedView.parentTexture != baseTexture) {
            _retiredMTLTextureViews.push_back(cachedView);      // ownership MOVES to the retired list
            cachedView = nil;
        }

        if ( !cachedView && !mvkImagePlaneNoRecycle() ) {
            for (auto iter = _retiredMTLTextureViews.begin(); iter != _retiredMTLTextureViews.end(); iter++) {
                id<MTLTexture> retiredView = *iter;
                if (retiredView.parentTexture == baseTexture &&
                    (retiredView.pixelFormat == mtlPixFmt || mvkImagePlaneBaseOnly())) {
                    _retiredMTLTextureViews.erase(iter);        // ownership MOVES back to the map
                    cachedView = retiredView;
                    // The diagnostic for "do NOT re-add on recycle". Retiring never removed the
                    // view from the ledger, so adding it here double-counts it.
                    if (mvkImagePlaneLiveReadd()) { _image->_device->getLiveResources().add(cachedView); }
                    if (obsRec.obsPath) {
                        mvkImagePlaneObsFormatRP(obsRec.buffer(), "recycle", this, _planeIndex, baseTexture, mtlPixFmt,
                                                 _image->getIsSwapchainImage(), _retiredMTLTextureViews.size(),
                                                 retiredView.pixelFormat);
                    }
                    break;
                }
            }
        }

        if ( !cachedView ) {
            cachedView = [baseTexture newTextureViewWithPixelFormat: mtlPixFmt];    // retained
            if (cachedView && cachedView.storageMode != MTLStorageModeMemoryless) {
                _image->_device->getLiveResources().add(cachedView);
            }
            if (obsRec.obsPath && cachedView) {
                mvkImagePlaneObsFormatRP(obsRec.buffer(), "derive", this, _planeIndex, baseTexture, mtlPixFmt,
                                         _image->getIsSwapchainImage(), _retiredMTLTextureViews.size(),
                                         cachedView.pixelFormat);
            }
        }
        return cachedView;
    }
    return nil;
}

// Releases the plane's texture and EVERY format view it ever derived — the live one per format
// plus every view retired by a drawable rotation. Both containers are released here, exactly
// once each, which is why getMTLTexture(MTLPixelFormat) MOVES a view between them rather than
// copying the pointer: a view present in both would be released twice against a single +1.
//
// ⚠ CONTRACT SETTLED — the mid-life reach is CORRECT, not a defect. This is
// also reached mid-life from MVKImage::setMTLTexture() (vkSetMTLTextureMVK) and
// MVKImage::useIOSurface() (vkUseIOSurfaceMVK), where it frees the base and every view
// immediately. That was registered here as a defect ("frees views an in-flight CB may name");
// mid-life rebase is caller-synchronized, so at the moment this
// runs there is, by contract, no in-flight reader: mvk_deprecated_api.h now states that all
// submitted commands referencing the image must have completed first — the same obligation
// vkDestroyImage carries. Decided that way, not driver-synchronised, because (1) the header has
// always promised the old texture "will be destroyed", and upstream has freed immediately since
// the API existed — no documented deferral has ever existed for an app to rely on; (2) the
// replacement API, VK_EXT_metal_objects, has no mid-life rebase at all — import is
// creation-time-only, and this file's three internal callers all run inside vkCreateImage;
// (3) driver-side deferral could not stop at parking the views — an EQUAL-format copy names the
// outgoing BASE directly (measured: 3/3 faults with only the views parked), so honouring it
// means the full fence-reclamation machinery on a path no loader, dEQP case, or Wine/translation-layer
// app can reach (both symbols are in no proc-address table).
//
// Without caller synchronization, through a direct (blit-encoder) reference the
// unsynchronised rebase completes CLEAN, 3/3 in both the mid-execution and the
// committed-not-yet-executing windows — the kernel pins directly-referenced allocations past
// commit, and the residency set retains a staged removal until it commits
// (tests arms H and D). The class that faults in the field — workload field
// code-9 device losses, mitigated by MVK_CONFIG_RETAIN_CB_REFERENCES=1 — is an INDIRECT
// descriptor/argument-buffer reference, invisible to the kernel and kept mapped only by the
// residency set. So misuse ranges from silent completion to device loss by reference shape;
// mvk_deprecated_api.h states this contract. Diagnostic checks validate the legal
// synchronised-rebase path; the two misuse instruments stay unregistered (a detector with no
// power is not a gate) with negative cases tested separately.
//
// ⚠ _device CAN BE NULL HERE, and dereferencing it was a hard crash on swapchain teardown.
// MVKSwapchainImage::destroy() calls detachSwapchain(), which nulls _device, and THEN deletes the
// image — so the destructor's pass through this function arrives with no device at all. It went
// unnoticed because a swapchain image plane normally has NOTHING to release: its _mtlTexture stays
// nil (the presentable override serves the drawable's texture instead) and its view map is empty,
// so `dev` was computed and never dereferenced. The moment the plane holds ONE format view — i.e.
// a format-reinterpreting vkCmdCopyImage against a swapchain image — vkDestroySwapchainKHR faults
// in live.remove(). Deterministic, pre-existing, and reachable by any app that resizes its window.
//
// The real cleanup therefore happens in MVKSwapchainImage::destroy(), BEFORE the detach, while the
// device is still known. The null checks below make the destructor's second pass a safe no-op and
// stop a future ordering change turning this back into a fault. Note we must not simply skip the
// release when dev is null — the MTLTextures still have to be freed — and must not skip
// live.remove() while the device IS alive, or isLive() answers true for freed memory.
void MVKImagePlane::detachMTLTextureLocked(MVKDetachedPlaneTextures& out) {
    _mtlResourceID.store(0, std::memory_order_release);
    _mtlTexelBufferGPUAddress.store(0, std::memory_order_release);
    out.baseTex = _mtlTexture.exchange(nil, std::memory_order_acq_rel);
    out.retiredMemorylessTex = _retiredMemorylessMTLTexture;
    _retiredMemorylessMTLTexture = nil;
    for (auto& elem : _mtlTextureViews) {
        if (elem.second) { out.views.push_back(elem.second); }
    }
    _mtlTextureViews.clear();
    for (id<MTLTexture> tex : _retiredMTLTextureViews) {
        if (tex) { out.views.push_back(tex); }
    }
    _retiredMTLTextureViews.clear();
}

void MVKImagePlane::releaseDetachedMTLTextures(MVKDevice* dev, MVKDetachedPlaneTextures& out) {
    if (!out.baseTex && !out.retiredMemorylessTex && out.views.empty()) { return; }
    // MVK_IMGPLANE_TEST_NO_NULL_DEVICE_GUARD=1 pretends the device is always there, which is what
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
    MVKDetachedPlaneTextures detached;
    {
        lock_guard<mutex> lock(_image->_lock);
        detachMTLTextureLocked(detached);
    }
    releaseDetachedMTLTextures(dev, detached);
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
	mtlTexDesc.usage = _image->getMTLTextureUsage(_mtlPixFmt, _planeIndex);
    mtlTexDesc.storageMode = _image->getMTLStorageMode();
    mtlTexDesc.cpuCacheMode = _image->getMTLCPUCacheMode();
    mtlTexDesc.hazardTrackingMode = _image->getMTLHazardTrackingMode(_planeIndex);
    // For 2D views of 3D, block texel views, and SPARSE_ALIASED_BIT images, we alias the underlying memory
    // with cross-view consistency expectations, so disable GPU layout optimization. Non-sparse
    // VK_IMAGE_CREATE_ALIAS_BIT TILING_OPTIMAL images intentionally KEEP allowGPUOptimizedContents = YES
    // (lossless compression): per Vulkan §12.8 aliased TILING_OPTIMAL occupants are non-consistent and begin
    // via UNDEFINED layout transitions, TILING_LINEAR already uses buffer-backed _mtlTexelBuffer, and
    // tests measured zero stale-contents hazard under Lossless placement aliasing.
    mtlTexDesc.allowGPUOptimizedContents = !_image->_is2DViewOn3DImageCompatible &&
                                           !_image->_isBlockTexelViewCompatible &&
                                           !(_image->_isSparseAliased && !mvkSparseTestNoAliasCoherency());
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
    if (_image->useDirectPlacementSparseTexture()) {
        if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
            mtlTexDesc.storageMode = MTLStorageModePrivate;
            mtlTexDesc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
            mtlTexDesc.hazardTrackingMode = _image->getMTLHazardTrackingMode(_planeIndex);
            mtlTexDesc.placementSparsePageSize = MTLSparsePageSize64;
        }
    }
#endif

    return mtlTexDesc;
}

// Initializes the subresource definitions.
void MVKImagePlane::initSubresources(const VkImageCreateInfo* pCreateInfo) {
    _subresources.reserve(_image->_mipLevels * _image->_arrayLayers);

    // Note: value-initialized deliberately. Neither branch below assigned
    // VkSubresourceLayout::arrayPitch, so an INDETERMINATE value reached applications through
    // vkGetImageSubresourceLayout and vkGetImageSubresourceLayout2 for every image the driver's
    // tight-layout override does not rewrite. Measured on upstream MoltenVK, same
    // 16x16 RGBA8 LINEAR image, three reps per slice: x86_64 answered arrayPitch=1, arm64
    // answered arrayPitch=0. It is deterministic per slice because LLVM scalarises this local
    // straight into the _subresources element, so the field was simply never written and the
    // caller read whatever that fresh allocation held — not a stack value.
    // Both branches now assign the field; this initialiser is the floor under anything added later.
    MVKImageSubresource subRez = {};
    subRez.subresource.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT << _planeIndex;
    subRez.layoutState = pCreateInfo->initialLayout;
    // Note: the one-shot latch is armed here and nowhere else — see MVKImageSubresource's comment
    // and MVKImage::hostTransitionLayout(). An image created UNDEFINED has no host content to
    // deliver, so it is never armed and no later transition can arm it.
    subRez.preinitPushPending = (pCreateInfo->initialLayout == VK_IMAGE_LAYOUT_PREINITIALIZED);

    VkDeviceSize offset = 0;

    // Calculation method depends on whether the resource is optimally tiled in a heap or not.
    // Note: vkGetImageSubresourceLayout is not allowed for optimal tiling, and vkGetImageSubresourceLayout2 is undefined.
    // However, this information is still needed for other uses within MoltenVK, such as texture memory aliasing.
    if (!_image->usePlacementSparse() && !_image->_isLinear && !_image->_isLinearForAtomics && _image->getMetalFeatures().placementHeaps) {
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

        // Note: the level walk is pre-computed, and the padding corner tile is conditional on
        // THE WALK STILL FITTING INSIDE THE LAYER STRIDE. It used to be added unconditionally,
        // level by level, inside the loop below — and the loop's other term,
        // `layer * layerSizeAndAlign.size`, is Metal's size for a ONE-LAYER descriptor, which
        // contains no such padding. The two disagreed, and `MVKImageMemoryBinding::_byteCount`
        // (hence VkMemoryRequirements::size, hence the whole allocation) is the FULL descriptor's
        // size, so the disagreement is not academic: it addresses memory the image does not own.
        //
        // MEASURED, tests, 294 shapes x 1,918 level cells, BOTH slices
        // byte-identical, plus a 1,070-cell GROUND TRUTH that aliases an MTLBuffer over the heap
        // and finds where Metal actually put each subresource:
        //
        //   * base.size == arrayLayers * layer.size in 294 of 294 shapes, and Metal's own
        //     per-layer stride (derived by differencing arrayLength=k descriptors) equals
        //     layer.size in 294 of 294. THE LAYER HALF OF THIS RECURRENCE IS EXACT IN THE SIZE
        //     ALGEBRA AND NOT IN THE MEASURED LAYOUT. ⚠ This sentence used to claim both, and
        //     Widened ground-truth checks corrected this (
        //     440 shapes, both slices): the SIZE identity `base.size == layers * layer.size` holds
        //     440 of 440, but Metal's REAL per-layer stride equals layer.size in only 2,288 of
        //     3,248 layer>0 cells, and all 960 misses are allowGPUOptimizedContents=YES
        //     UNCOMPRESSED images (r8g8b8a8_unorm 332, r16g16_uint 332, r16_unorm 296). Those
        //     images cannot reach the alias site, so the consequence is confined to
        //     SELF-CONSISTENCY — the walk computed here agrees with itself and stays inside the
        //     allocation — and reaches no byte a caller reads through an alias. The implementation accepts that
        //     residue. It follows from the SIZE identity, which is the half this bound needs,
        //     that `offset(L,k) + size(L) <= base.size` for every cell IF AND ONLY IF the level
        //     walk stays within one layer stride — which is the bound enforced here.
        //   * sum of the raw per-level sizes <= layer.size in 294 of 294 (strictly under in 210).
        //     The padding tile is the ONLY term that can break the bound, and it does, in 20
        //     shapes: a 320x320 BC1 array (by 10,240 bytes), a single-layer
        //     320x320 BC1 image with a full mip chain (by 128), and ordinary uncompressed
        //     200x136 R8G8B8A8/R16G16 2D arrays with no view-compatibility flag (by 4,992) — so
        //     this is neither a multi-layer nor a block-texel-view phenomenon, and both of those
        //     were how it was first written up.
        //   * ⚠ AND THE OFFSETS ARE STILL A MODEL AFTER THIS FIX, which is recorded rather than
        //     glossed: against the ground truth the padded walk is right in 722 of 1,070 cells and
        //     the unpadded walk in 720, and no query in this API can close the gap — differencing
        //     mipmapLevelCount=m descriptors saturates (0 / 98304 / 147456 / 147456 for the BC1 array
        //     shape), so Metal does not expose per-level offsets at all. What this hunk buys is
        //     the IN-BOUNDS property, plus BC1's ground-truth-exact offsets on the shapes where it
        // fires (BC1 unpadded is 214 of 214 cells exact).
        //
        // ⚠ WHY NOT JUST DROP THE PAD. Dropping it everywhere would change 98 shapes' offsets to
        // repair 20, and it measurably WORSENS BC3/BC7 against the ground truth (182 -> 170 of
        // 214). Keeping it where it fits is the smaller and better-evidenced change.
        // ⚠ WHY NOT ABSORB IT INTO THE STRIDE. base.size == layers * layer.size already, so the
        // stride IS base.size/layers; raising it to the padded total overruns the same 20 shapes
        // by more (measured: `absorbOver=20`).
        MVKSmallVector<NSUInteger, 16> levelSizes;
        MVKSmallVector<NSUInteger, 16> levelSizesPadded;
        levelSizes.reserve(_image->_mipLevels);
        levelSizesPadded.reserve(_image->_mipLevels);
        NSUInteger rawTotal = 0, paddedTotal = 0;
        for (uint32_t mipLvl = 0; mipLvl < _image->_mipLevels; mipLvl++) {
            const VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, mipLvl);

            // Determine the size of this mip level.
            mtlTexDesc.width = mipExtent.width;
            mtlTexDesc.height = mipExtent.height;
            mtlTexDesc.depth = mipExtent.depth;
            mtlTexDesc.mipmapLevelCount = 1;
            const MTLSizeAndAlign levelSizeAndAlign = [_image->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];

            // Add a padding corner tile, if necessary. This seems to be left out when querying
            // heapTextureSizeAndAlignWithDescriptor on a single mip layer.
            // This is loosely based on the corresponding Mesa layout logic:
            // https://gitlab.freedesktop.org/mesa/mesa/-/blob/ddf2aa3a4d305fddbe30b8e9b366887fc904d3ba/src/asahi/layout/layout.c#L110-121
            const NSUInteger mipTiles = (widthTiles * heightTiles) >> (mipLvl * 2);
            const NSUInteger padTileMask = (1 << mipLvl) - 1;
            const bool padThisLevel = (_image->isAppleGPU() && mipTiles != 0 &&
                                       (widthTiles & padTileMask) != 0 && (heightTiles & padTileMask) != 0);
            levelSizes.push_back(levelSizeAndAlign.size);
            levelSizesPadded.push_back(levelSizeAndAlign.size + (padThisLevel ? levelSizeAndAlign.align : 0));
            rawTotal += levelSizes.back();
            paddedTotal += levelSizesPadded.back();
        }

        const bool usePadding = (paddedTotal <= layerSizeAndAlign.size) || mvkImagePlaneOldPlacementRecurrence();
        // ⚠ NEVER MEASURED, AND REPORTED RATHER THAN ASSUMED AWAY. The unpadded walk fits inside
        // the layer stride across all 294 tested shapes on both architectures. If
        // Metal ever answers otherwise, the offsets below leave the allocation and no arithmetic
        // here can prevent it — so say so instead of computing quietly.
        const NSUInteger walkTotal = usePadding ? paddedTotal : rawTotal;
        if (walkTotal > layerSizeAndAlign.size && !mvkImagePlaneOldPlacementRecurrence()) {
            reportWarning(VK_ERROR_UNKNOWN, "VkImage %p: the per-level layout walk (%llu bytes) exceeds Metal's"
                          " own one-layer size (%llu) for this image, so subresource offsets past level 0 name"
                          " memory outside the %u-layer allocation. Aliasing and host-content copies for the"
                          " upper mips of the last layer are not trustworthy.",
                          _image, (unsigned long long)walkTotal,
                          (unsigned long long)layerSizeAndAlign.size, _image->_arrayLayers);
        }

        for (uint32_t mipLvl = 0; mipLvl < _image->_mipLevels; mipLvl++) {
            subRez.subresource.mipLevel = mipLvl;

            const VkExtent3D mipExtent = _image->getExtent3D(_planeIndex, mipLvl);
            const NSUInteger levelSize = usePadding ? levelSizesPadded[mipLvl] : levelSizes[mipLvl];

            for (uint32_t layer = 0; layer < _image->_arrayLayers; layer++) {
                subRez.subresource.arrayLayer = layer;

                VkSubresourceLayout& layout = subRez.layout;
                // Add the layer offset to the mip offset.
                layout.offset = offset + layer * layerSizeAndAlign.size;
                layout.size = levelSize;

                layout.rowPitch = layout.size / mipExtent.height / mipExtent.depth;
                layout.depthPitch = layout.size / mipExtent.depth;
                // Note: the layer stride on this branch is layerSizeAndAlign.size — the very
                // quantity layout.offset is built from two lines up — and NOT layout.size, which
                // is one mip level of one layer. ⚠ Not observable in a fork build: the query
                // paths that reach an application rewrite arrayPitch in
                // MVKImage::getSubresourceLayout() under this same predicate, so this line exists
                // to keep the internal layout self-consistent and to make the upstream fix whole.
                layout.arrayPitch = layerSizeAndAlign.size;

                _subresources.push_back(subRez);
            }

            offset += levelSize;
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
                // and this is the branch an application actually reads: LINEAR images,
                // _isLinearForAtomics images, and everything under MVK_CONFIG_USE_MTLHEAP=0 all
                // land here and are NOT rewritten by the tight-layout override. The layer stride
                // is layout.size, derived from this loop itself — `offset += layout.size` two
                // lines down is what separates consecutive layers of this mip level. That is what
                // VkSubresourceLayout::arrayPitch means (the byte stride between array layers)
                // and what conformance checks: VK-GL-CTS vktImageSubresourceLayoutTests.cpp
                // requires offset(layer N) - offset(layer 0) == N * arrayPitch, unguarded by
                // layer count, plus arrayPitch consistent across layers and >= the layer's texel
                // bytes when arrayLayers > 1.
                layout.arrayPitch = layout.size;

                _subresources.push_back(subRez);
                offset += layout.size;
            }
        }
    }
}

void MVKImagePlane::initSparseLayout() {
    _sparseLayout = {};
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
    if (!_image->useDirectPlacementSparseTexture()) { return; }
    id<MTLTexture> tex = getMTLTexture();
    if (!tex) {
        _image->setConfigurationResult(_image->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateImage(): Could not allocate Metal 4 placement-sparse virtual texture."));
        return;
    }
    if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
        NSUInteger sampleCount = mvkSampleCountFromVkSampleCountFlagBits(_image->_samples);
        MTLSize tileSz = [_image->getMTLDevice() sparseTileSizeWithTextureType: tex.textureType
                                                                  pixelFormat: _mtlPixFmt
                                                                  sampleCount: sampleCount
                                                               sparsePageSize: MTLSparsePageSize64];
        if (tileSz.width == 0 || tileSz.height == 0 || tileSz.depth == 0) {
            _image->setConfigurationResult(_image->reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "vkCreateImage(): Metal device returned zero sparse tile size."));
            return;
        }
        _sparseLayout.granularity = { (uint32_t)tileSz.width, (uint32_t)tileSz.height, (uint32_t)tileSz.depth };

        NSUInteger firstTailRaw = tex.firstMipmapInTail;
        uint32_t mipLevels = _image->_mipLevels;
        uint32_t arrayLayers = _image->_arrayLayers;
        _sparseLayout.firstMipInTail = (firstTailRaw < mipLevels) ? (uint32_t)firstTailRaw : mipLevels;
        _sparseLayout.hasMipTail = (_sparseLayout.firstMipInTail < mipLevels);
        const VkDeviceSize kTileBytes = (VkDeviceSize)(64 * KIBI);
        if (_sparseLayout.hasMipTail) {
            _sparseLayout.tailTilesPerSlice = std::max<uint32_t>(1u, (uint32_t)(mvkAlignByteCount((VkDeviceSize)tex.tailSizeInBytes, kTileBytes) / kTileBytes));
        } else {
            _sparseLayout.tailTilesPerSlice = 0;
        }

        _sparseLayout.mips.reserve(_sparseLayout.firstMipInTail);
        uint32_t sliceOffset = 0;
        for (uint32_t mip = 0; mip < _sparseLayout.firstMipInTail; ++mip) {
            VkExtent3D mipExt = _image->getExtent3D(_planeIndex, mip);
            MVKSparseMipLevelLayout ml;
            ml.tilesX = std::max(1u, mvkCeilingDivide(mipExt.width, _sparseLayout.granularity.width));
            ml.tilesY = std::max(1u, mvkCeilingDivide(mipExt.height, _sparseLayout.granularity.height));
            ml.tilesZ = std::max(1u, mvkCeilingDivide(mipExt.depth, _sparseLayout.granularity.depth));
            ml.sliceTileOffset = sliceOffset;
            sliceOffset += ml.tilesX * ml.tilesY * ml.tilesZ;
            _sparseLayout.mips.push_back(ml);
        }
        _sparseLayout.nonTailTilesPerSlice = sliceOffset;
        _sparseLayout.totalNonTailTiles = sliceOffset * arrayLayers;
        _sparseLayout.totalTiles = (uint64_t)_sparseLayout.totalNonTailTiles + (uint64_t)_sparseLayout.tailTilesPerSlice * arrayLayers;
    }
#endif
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

    // Note: use the tight pitch, not the stored one. `bytesPerRow`/`bytesPerImage` on
    // replaceRegion:/getBytes: describe the layout of the HOST BUFFER this memcpy reads, not the
    // texture's internal storage. For a LINEAR image the stored layout IS that host layout and
    // the two numbers coincide (initSubresources()'s else-arm computes exactly this call). For a
    // placement-heap OPTIMAL image the stored rowPitch is `heapTextureSizeAndAlign.size / h / d`
    // — Metal's storage footprint, a quantity with no relationship to how the host laid out its
    // bytes (72 against the tight 64 for a 16x16 RGBA8). It was harmless only while the texture
    // was aliased OVER that memory, because the guard below then skips the copy entirely; once
    // steers such an image off the heap the copy runs and the stored number is simply the
    // wrong kind of number. getSubresourceLayout() (the value the APPLICATION is told) and
    // MVKImage::copyContent() (VK_EXT_host_image_copy) already use these tight numbers, so this
    // makes all four channels agree. Measured: without it order=prebind delivers
    // in-place 16 of 256 texels on 17 of 18 cells (both slices), with it 256 of 256.
    // ⚠ layout.offset / size / arrayPitch are deliberately NOT touched — the placement
    // arithmetic and MVKImageMemoryBinding::_byteCount depend on them.
    MVKPixelFormats* pixFmts = _image->getPixelFormats();
    MTLPixelFormat planeMTLPixFmt = pixFmts->getChromaSubsamplingPlaneMTLPixelFormat(_image->_vkFormat, _planeIndex);
    VkDeviceSize tightRowPitch = _image->getBytesPerRow(planeMTLPixFmt, mipExtent.width);
    VkDeviceSize tightDepthPitch = pixFmts->getBytesPerLayer(planeMTLPixFmt, tightRowPitch, mipExtent.height);

    VkImageType imgType = _image->getImageType();
    VkDeviceSize bytesPerRow = (imgType != VK_IMAGE_TYPE_1D) ? tightRowPitch : 0;
    VkDeviceSize bytesPerImage = (imgType == VK_IMAGE_TYPE_3D) ? tightDepthPitch : 0;

    id<MTLTexture> mtlTex = getMTLTexture();

    // THE PUSH SITE. Skip the copy entirely when the texture is placed inside this very
    // VkDeviceMemory (isTextureAliasedOverOwnMemory() above carries the measurement). pImgBytes
    // then points into the texture's own storage, so replaceRegion: would read the twiddled
    // bytes at the tight pitch and write them back over themselves as texels — the push twin of
    // the pull path that could otherwise destroy its own source. Nothing is lost by skipping: the
    // host's writes are already IN the texture's storage, because that storage is the mapped
    // memory. getMTLTexture() is still called first, so this changes what is copied, never
    // whether the texture exists.
    if (isTextureAliasedOverOwnMemory()) { return; }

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

    // Pull site: when the texture is
    // placed inside this very VkDeviceMemory, `pHostMem + imgLayout.offset` below IS the
    // texture's own storage, and getBytes: copies it over itself at Metal's native pitch while
    // the driver reports the tight one. isTextureAliasedOverOwnMemory above carries the whole
    // measurement. This guard is FIRST so no later edit to the early-outs can lose it.
    if (isTextureAliasedOverOwnMemory()) { return; }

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

    // THE PULL TWIN of the push site above — read its comment; the same reasoning applies
    // symmetrically, and the pull is the second consumer of the stored pitch that the earlier
    // ledger recorded as "not investigated".
    MVKPixelFormats* pixFmts = _image->getPixelFormats();
    MTLPixelFormat planeMTLPixFmt = pixFmts->getChromaSubsamplingPlaneMTLPixelFormat(_image->_vkFormat, _planeIndex);
    VkDeviceSize tightRowPitch = _image->getBytesPerRow(planeMTLPixFmt, mipExtent.width);
    VkDeviceSize tightDepthPitch = pixFmts->getBytesPerLayer(planeMTLPixFmt, tightRowPitch, mipExtent.height);

    VkImageType imgType = _image->getImageType();
    VkDeviceSize bytesPerRow = (imgType != VK_IMAGE_TYPE_1D) ? tightRowPitch : 0;
    VkDeviceSize bytesPerImage = (imgType == VK_IMAGE_TYPE_3D) ? tightDepthPitch : 0;

    id<MTLTexture> mtlTex = _mtlTexture.load(std::memory_order_acquire);
    [mtlTex getBytes: pImgBytes
              bytesPerRow: bytesPerRow
            bytesPerImage: bytesPerImage
               fromRegion: mtlRegion
              mipmapLevel: imgSubRez.mipLevel
                    slice: imgSubRez.arrayLayer];
}

// Returns whether this plane's MTLTexture lives inside the VkDeviceMemory it is bound to —
// it was placed on that memory's MTLHeap — so the host-mapped pointer and the texture's own
// storage are THE SAME BYTES. MVKDeviceMemory::ensureMTLBuffer() places its full-span MTLBuffer
// on that same heap at offset 0 and hands out `buffer.contents` as _pMemory, and
// getMTLTexture()'s placement arm above places the texture in the same heap at
// _heapAllocation.offset, so `pHostMem + imgLayout.offset` and the texture's bytes coincide.
//
// When that holds, BOTH content copies below are a copy of a buffer over itself, at a different
// pitch and a different element order — the pull (getMTLTextureContent) reads the texture at its
// NATIVE row pitch and writes the de-twiddled result back over its own source, and the push
// (updateMTLTextureContent) does the same in the other direction. Measured on
// dEQP-VK.image.host_image_copy...memcpy.general_general.general.optimal.0_16_64.16x16 the
// failing build sends -[MTLTexture getBytes:] TWICE where the passing build sends it
// once — the ONLY differing key in a 13,803 / 13,804 Metal-message count multiset that has zero
// differing keys within either tree — the extra one at bytesPerRow 72 (Metal's native pitch)
// writing into the very pointer bindDeviceMemory had used as a replaceRegion: SOURCE, from
// pullFromDeviceOnCompletion's block inside -[_MTLCommandBuffer didCompleteWithStartTime:...].
// Without this guard: row 0 is byte-exact, row 1 is byte-exact, then a
// monotone decaying scatter of 8-byte granules containing only bytes the correct image contains
// — a copy destroying its own source. Suppressing that one call by a getenv gate on each of two
// instrumented binaries turned 0/10 into 10/10 on both architectures.
//
// ⚠ THE FORK'S TIGHT SUBRESOURCE LAYOUT MAKES THIS WRONG BY CONSTRUCTION, not merely aliased.
// initSubresources() overrides rowPitch/depthPitch/size to the TIGHT packing for a
// placement-heap image — 64 bytes per row for that 16x16 RGBA8 against Metal's native 72 — so
// the copy reads at one stride and writes at another WITHIN ONE BUFFER. There is no stride for
// which an in-place copy of a twiddled texture onto itself is defined. For a placed plane the
// texture's storage IS the memory: there is nothing to move, and the only correct amount of
// copying is none.
//
// Derived from the LIVE texture rather than from _heapAllocation alone, for two measured
// reasons: releaseMTLTexture() does not clear _heapAllocation, so the bookkeeping can outlive
// the texture it describes; and getMTLTexture()'s dedicated-aliasable-donor arm never populates
// _heapAllocation at all and yet returns a texture placed on exactly this memory's heap, which
// is the same hazard.
bool MVKImagePlane::isTextureAliasedOverOwnMemory() {
	id<MTLTexture> mtlTex = _mtlTexture.load(std::memory_order_acquire);
	if ( !mtlTex ) { return false; }
	MVKDeviceMemory* dvcMem = getMemoryBinding()->getDeviceMemory();
	id<MTLHeap> memHeap = dvcMem ? dvcMem->getMTLHeap() : nil;
	if (memHeap && mtlTex.heap == memHeap) { return true; }
	id<MTLBuffer> memBuf = dvcMem ? dvcMem->getMTLBuffer() : nil;
	return memBuf && mtlTex.buffer == memBuf;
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
	_image->setMetalObjectDebugLabel(_image->_planes[_planeIndex]->_mtlTexture.load(std::memory_order_acquire));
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
	const bool skipRetain = MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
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
            dedicatedReqs->requiresDedicatedAllocation = _image->_isSparse ? VK_FALSE : _requiresDedicatedMemoryAllocation;
            dedicatedReqs->prefersDedicatedAllocation = _image->_isSparse ? VK_FALSE :
                                                        (dedicatedReqs->requiresDedicatedAllocation ||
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
    if (mvkMem && mvkMem->isDedicatedAllocation() && memOffset != 0) {
        return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkBindImageMemory(): Dedicated memory allocations require memoryOffset == 0 (got %llu).", (unsigned long long)memOffset);
    }
    if (_deviceMemory) { MVKDeviceMemory::removeImageMemoryBinding(&_deviceMemory, this); }
    MVKResource::bindDeviceMemory(mvkMem, memOffset);

    if (!_deviceMemory) { return VK_SUCCESS; }

    VkResult addRslt = _deviceMemory->addImageMemoryBinding(this);
    if (addRslt != VK_SUCCESS) {
        _deviceMemory = nullptr;
        _deviceMemoryOffset = 0;
        return addRslt;
    }

    if ((_deviceMemory->getExternalMemoryHandleTypes() & VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) &&
        mvkMTLTextureHasIOSurface(_deviceMemory->_mtlTexture)) {
        std::lock_guard<std::mutex> lock(_deviceMemory->_rezLock);
        _image->markMayHaveIOSurface();
        for (auto* otherBind : _deviceMemory->_imageMemoryBindings) {
            if (otherBind && otherBind->_image) { otherBind->_image->markMayHaveIOSurface(); }
        }
        for (auto* otherBind : _deviceMemory->_dedicatedAliasBindings) {
            if (otherBind && otherBind->_image) { otherBind->_image->markMayHaveIOSurface(); }
        }
    } else if (_image->_isAliasable && _deviceMemory->isDedicatedAllocation()) {
        bool donorHasSurf = false;
        {
            std::lock_guard<std::mutex> lock(_deviceMemory->_rezLock);
            donorHasSurf = !_deviceMemory->_dedicatedDonorDetached.load(std::memory_order_acquire) &&
                           !_deviceMemory->_imageMemoryBindings.empty() &&
                           _deviceMemory->_imageMemoryBindings[0] &&
                           _deviceMemory->_imageMemoryBindings[0]->_image &&
                           _deviceMemory->_imageMemoryBindings[0]->_image->mayHaveIOSurface();
        }
        if (donorHasSurf) { _image->markMayHaveIOSurface(); }
    }

	auto& mtlFeats = getMetalFeatures();
    const bool usesDirectExtMTLTex = _deviceMemory->_mtlTexture != nil &&
        (_deviceMemory->_importsMetalTexture ||
         (mvkIsAnyFlagEnabled(_deviceMemory->getExportMemoryHandleTypes(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT) &&
          _deviceMemory->isDedicatedOwnerImage(_image)));
    if (usesDirectExtMTLTex &&
        _deviceMemory->_mtlTexture.buffer != nil &&
        _deviceMemory->_mtlTexture.buffer == _deviceMemory->getMTLBuffer()) {
        _mtlTexelBuffer = _deviceMemory->getMTLBuffer();
        _mtlTexelBufferOffset = getDeviceMemoryOffset();
    }
    bool usesTexelBuffer = !usesDirectExtMTLTex && (isMemoryHostAccessible() || mtlFeats.placementHeaps) && _image->_isLinear && !_image->getIsCompressed(); // Applicable memory layout

    if (!usesDirectExtMTLTex && (_image->_isLinearForAtomics || (usesTexelBuffer && mtlFeats.placementHeaps))) {
        if (usesTexelBuffer && (!_image->requiresTrackedMetalResource(_planeIndex) || _deviceMemory->getMTLHazardTrackingMode() != MTLHazardTrackingModeUntracked) && _deviceMemory->ensureMTLBuffer()) {
            _mtlTexelBuffer = _deviceMemory->getMTLBuffer();
            _mtlTexelBufferOffset = getDeviceMemoryOffset();
        } else {
            // Create our own buffer for this.
            if (_ownsTexelBuffer) { [_mtlTexelBuffer release]; }
            id<MTLHeap> memHeap = _deviceMemory->getMTLHeap();
            if (memHeap &&
                _image->getMTLStorageMode() == _deviceMemory->getMTLStorageMode() &&
                (!_image->requiresTrackedMetalResource(_planeIndex) ||
                 _deviceMemory->getMTLHazardTrackingMode() != MTLHazardTrackingModeUntracked)) {
                _mtlTexelBuffer = [memHeap newBufferWithLength: _byteCount options: _deviceMemory->getMTLResourceOptions() offset: getDeviceMemoryOffset()];
                if (_image->_isAliasable) { [_mtlTexelBuffer makeAliasable]; }
            } else {
                MTLResourceOptions texelBufOpts = mvkMTLResourceOptionsWithHazardTracking((MTLResourceOptions)(_image->getMTLStorageMode() << MTLResourceStorageModeShift), _image->getMTLHazardTrackingMode(_planeIndex));
                _mtlTexelBuffer = [getMTLDevice() newBufferWithLength: _byteCount options: texelBufOpts];
            }
            if (!_mtlTexelBuffer) {
                return reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create an MTLBuffer for an image that requires a buffer backing store. Images that can be used for atomic accesses must have a texel buffer backing them.");
            }
            _device->makeResident(_mtlTexelBuffer);
            _device->getLiveResources().add(_mtlTexelBuffer);
            _mtlTexelBufferOffset = 0;
            _ownsTexelBuffer = true;
        }
    } else if (usesTexelBuffer && (!_image->requiresTrackedMetalResource(_planeIndex) || _deviceMemory->getMTLHazardTrackingMode() != MTLHazardTrackingModeUntracked) && _deviceMemory->getMTLBuffer()) {
        _mtlTexelBuffer = _deviceMemory->getMTLBuffer();
        _mtlTexelBufferOffset = getDeviceMemoryOffset();
    }
    flushToDevice(getDeviceMemoryOffset(), getByteCount());
    return VK_SUCCESS;
}

void MVKImageMemoryBinding::applyMemoryBarrier(MVKPipelineBarrier& barrier,
                                               MVKCommandEncoder* cmdEncoder,
                                               MVKCommandUse cmdUse) {
#if MVK_MACOS
    if (needsHostReadSync(barrier)) {
        for(uint8_t planeIndex = beginPlaneIndex(); planeIndex < endPlaneIndex(); planeIndex++) {
            [cmdEncoder->getMTLBlitEncoder(cmdUse) synchronizeResource: _image->_planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire)];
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
	// MVK_IMGPLANE_TEST_NO_PREINIT_PUSH=1 and 0/384 under
	// MVK_DVCMEM_TEST_NO_UNALIASED_IMAGE_FLUSH=1, so it was this hunk alone.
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

// Diagnostic toggle: MVK_IMAGE_TEST_DS_HOST_TRANSFER_PRIVATE=1 keeps a depth/stencil format's
// memory types Private even when the image is a host-transfer image, so the host-transfer removal
// below empties the mask again exactly as it did before . Test knob only.
static bool mvkImageTestDSHostTransferPrivate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool dsPrivate = [] {
		const char* s = getenv("MVK_IMAGE_TEST_DS_HOST_TRANSFER_PRIVATE");
		return mvkTestKnobOn(s);
	}();
	return dsPrivate;
#else
	return false;
#endif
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
								!mvkImageTestDSHostTransferPrivate();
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
	// The diagnostic is MVK_MEMTYPE_TEST_NO_UNIFORM_CLASS=1, which puts BOTH old narrowings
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
	// MVK_MEMTYPE_TEST_NO_UNIFORM_CLASS=1 the driver advertises exactly as it did previously,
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

void MVKImage::getSparseMemoryRequirements(uint32_t* pSparseMemoryRequirementCount,
										   VkSparseImageMemoryRequirements* pSparseMemoryRequirements) {
	if (!pSparseMemoryRequirementCount) { return; }

	if (!useDirectPlacementSparseTexture() || !_isSparseResidency || _planes.empty()) {
		*pSparseMemoryRequirementCount = 0;
		return;
	}

	const MVKSparseTextureLayout& layout = _planes[0]->getSparseLayout();
	if (layout.granularity.width == 0 || layout.granularity.height == 0 || layout.granularity.depth == 0) {
		*pSparseMemoryRequirementCount = 0;
		return;
	}

	if (!pSparseMemoryRequirements) {
		*pSparseMemoryRequirementCount = 1;
		return;
	}
	if (*pSparseMemoryRequirementCount == 0) { return; }

	const VkDeviceSize kTileBytes = (VkDeviceSize)(64 * KIBI);
	VkSparseImageMemoryRequirements& req = pSparseMemoryRequirements[0];
	req.formatProperties.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	req.formatProperties.imageGranularity = layout.granularity;
	req.formatProperties.flags = layout.hasMipTail ? (VkSparseImageFormatFlags)0 : (VkSparseImageFormatFlags)VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT;
	req.imageMipTailFirstLod = layout.firstMipInTail;
	req.imageMipTailSize = layout.hasMipTail ? (VkDeviceSize)layout.tailTilesPerSlice * kTileBytes : 0;
	req.imageMipTailOffset = layout.hasMipTail ? (VkDeviceSize)layout.totalNonTailTiles * kTileBytes : 0;
	req.imageMipTailStride = (layout.hasMipTail && _arrayLayers > 1) ? req.imageMipTailSize : 0;
	*pSparseMemoryRequirementCount = 1;
}

void MVKImage::getSparseMemoryRequirements(uint32_t* pSparseMemoryRequirementCount,
										   VkSparseImageMemoryRequirements2* pSparseMemoryRequirements) {
	if (!pSparseMemoryRequirementCount) { return; }
	if (!pSparseMemoryRequirements) {
		getSparseMemoryRequirements(pSparseMemoryRequirementCount, (VkSparseImageMemoryRequirements*)nullptr);
		return;
	}

	VkSparseImageMemoryRequirements req = {};
	uint32_t cnt = (*pSparseMemoryRequirementCount > 0) ? 1 : 0;
	getSparseMemoryRequirements(&cnt, cnt ? &req : nullptr);
	*pSparseMemoryRequirementCount = cnt;
	if (cnt > 0) {
		pSparseMemoryRequirements[0].sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2;
		pSparseMemoryRequirements[0].memoryRequirements = req;
	}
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

id<MTLTexture> MVKImage::tryRetainPlaneMTLTexture(uint8_t planeIndex, uint64_t* outBackingEpoch) {
	if (outBackingEpoch) { *outBackingEpoch = 0u; }
	if (_isSwapchainImage) { return nil; }
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (planeIndex >= _planes.size() || !_planes[planeIndex]) { return nil; }
		id<MTLTexture> tex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire);
		if (tex != nil && !(tex.storageMode == MTLStorageModeMemoryless &&
		                    getMTLStorageMode() != MTLStorageModeMemoryless)) {
			if (outBackingEpoch) { *outBackingEpoch = _metalFXBackingEpoch.load(std::memory_order_relaxed); }
			return [tex retain];
		}
	}
	// Cold path: trigger lazy creation or memoryless materialization outside _lock, then retain under _lock.
	(void)getMTLTexture(planeIndex);
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (planeIndex >= _planes.size() || !_planes[planeIndex]) { return nil; }
		id<MTLTexture> tex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire);
		if (outBackingEpoch) { *outBackingEpoch = _metalFXBackingEpoch.load(std::memory_order_relaxed); }
		return tex ? [tex retain] : nil;
	}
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
			device->purgeDescriptorBufferIOSurfaceImage(image);
		}
	}
};

VkResult MVKImage::setMTLTexture(uint8_t planeIndex, id<MTLTexture> mtlTexture) {
	MVKDeferredPresentObsRecord obsRec{ mvkPresentObsPath(), nullptr };
	MVKScopedMetalFXBackingInvalidation mfxInvalidate{ this, false };
	MVKScopedDBIOSurfacePurge dbIOSurfPurge{ _device, this, false };
	MVKScopedDetachedPlane scopedDetach{ _device };
	lock_guard<mutex> lock(_lock);

	if (planeIndex >= _planes.size()) { return reportError(VK_ERROR_INITIALIZATION_FAILED, "Plane index is out of bounds. Attempted to set MTLTexture at plane index %d in VkImage that has %zu planes.", planeIndex, _planes.size()); }

	if (mvkMTLTextureHasIOSurface(mtlTexture)) { markMayHaveIOSurface(); }

	id<MTLTexture> curTex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_relaxed);
	if (curTex == mtlTexture) { return VK_SUCCESS; }
	_metalFXBackingEpoch.fetch_add(1u, std::memory_order_acq_rel);
	mfxInvalidate.active = true;
	if (_ioSurface || curTex) { dbIOSurfPurge.active = true; }

	// RP rebase: a MID-LIFE rebase — the plane holds a live MTLTexture and this call is about to
	// destroy it plus every format view derived from it (caller-synchronised; see the contract
	// note above MVKImagePlane::releaseMTLTexture()). Emitted only when there IS something to
	// destroy, so creation-time imports (VkImportMetalTextureInfoEXT) stay silent. The midlife
	// gate arms key their vacuity floors on this record. vfmt=0 (MTLPixelFormatInvalid): no view
	// is involved in the event itself.
	if (id<MTLTexture> oldTex = curTex) {
		if (obsRec.obsPath) {
			mvkImagePlaneObsFormatRP(obsRec.buffer(), "rebase", _planes[planeIndex], planeIndex, oldTex,
									 _planes[planeIndex]->_mtlPixFmt, getIsSwapchainImage(),
									 _planes[planeIndex]->_retiredMTLTextureViews.size(),
									 MTLPixelFormatInvalid);
		}
	}

	releaseIOSurface();
	scopedDetach.plane = _planes[planeIndex];
	_planes[planeIndex]->detachMTLTextureLocked(scopedDetach.detached);
	id<MTLTexture> retainedTex = nil;
	@synchronized (getMTLDevice()) {
		retainedTex = [mtlTexture retain];		// retained
	}
	_planes[planeIndex]->_mtlTexture.store(retainedTex, std::memory_order_release);
	if (retainedTex) {
		id<MTLBuffer> texBuf = retainedTex.buffer;
		uint64_t bufAddr = texBuf ? ([texBuf gpuAddress] + retainedTex.bufferOffset) : 0;
		_planes[planeIndex]->_mtlTexelBufferGPUAddress.store(bufAddr, std::memory_order_release);
		_planes[planeIndex]->_mtlResourceID.store(retainedTex.gpuResourceID._impl, std::memory_order_release);

		if (retainedTex.storageMode != MTLStorageModeMemoryless) {
			_device->makeResident(retainedTex);
			_device->getLiveResources().add(retainedTex);
		}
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
	MVKDeferredPresentObsRecord obsRec{ mvkPresentObsPath(), nullptr };
	MVKScopedMetalFXBackingInvalidation mfxInvalidate{ this, false };
	MVKScopedDBIOSurfacePurge dbIOSurfPurge{ _device, this, false };
	MVKScopedDetachedPlanes scopedDetach{ _device };
	lock_guard<mutex> lock(_lock);

	// Don't recreate existing. But special case of incoming nil if already nil means create a new IOSurface.
	if (ioSurface && _ioSurface == ioSurface) {
		markMayHaveIOSurface();
		return VK_SUCCESS;
	}
	_metalFXBackingEpoch.fetch_add(1u, std::memory_order_acq_rel);
	mfxInvalidate.active = true;
	if (_ioSurface) { dbIOSurfPurge.active = true; }

    for (uint8_t planeIndex = 0; planeIndex < _planes.size(); planeIndex++) {
        // RP rebase — same record and same reasons as in setMTLTexture() above: mid-life only
        // (a live texture is about to be destroyed under the caller-synchronisation contract),
        // silent for the creation-time import/export paths.
        if (id<MTLTexture> oldTex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_relaxed)) {
            dbIOSurfPurge.active = true;
            if (obsRec.obsPath) {
                mvkImagePlaneObsFormatRP(obsRec.buffer(), "rebase", _planes[planeIndex], planeIndex, oldTex,
                                         _planes[planeIndex]->_mtlPixFmt, getIsSwapchainImage(),
                                         _planes[planeIndex]->_retiredMTLTextureViews.size(),
                                         MTLPixelFormatInvalid);
            }
        }
        scopedDetach.planes.push_back(_planes[planeIndex]);
        scopedDetach.detached.emplace_back();
        _planes[planeIndex]->detachMTLTextureLocked(scopedDetach.detached.back());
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

    if (_ioSurface) { markMayHaveIOSurface(); }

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

bool MVKImage::requiresTrackedMetalResource(uint8_t planeIndex) const {
	if (MVKDeviceMemory::occupancyTestBypassTrackedGuards()) { return false; }
	if (!_isSwapchainImage && !_ioSurface && !_isOpaqueBufferSparse && !_exportsMetalObject) {
		if (_importsMetalTexture && planeIndex < _planes.size()) {
			if (id<MTLTexture> impPlaneTex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire)) {
				return impPlaneTex.hazardTrackingMode != MTLHazardTrackingModeUntracked;
			}
		}
		uint8_t bindIdx = getMemoryBindingIndex(planeIndex);
		const MVKImageMemoryBinding* memBind = (bindIdx < _memoryBindings.size()) ? _memoryBindings[bindIdx] : nullptr;
		if (memBind && memBind->_deviceMemory) {
			MVKDeviceMemory* dvcMem = memBind->_deviceMemory;
			if (dvcMem->_importsMetalTexture && dvcMem->_mtlTexture) {
				return dvcMem->_mtlTexture.hazardTrackingMode != MTLHazardTrackingModeUntracked;
			}
			if (dvcMem->_importsMetalHeap && dvcMem->getMTLHeap()) {
				return dvcMem->getMTLHeap().hazardTrackingMode != MTLHazardTrackingModeUntracked;
			}
			if (dvcMem->_importsMetalBuffer && dvcMem->getMTLBuffer()) {
				return dvcMem->getMTLBuffer().hazardTrackingMode != MTLHazardTrackingModeUntracked;
			}
		}
	}
	uint8_t bindIdx = getMemoryBindingIndex(planeIndex);
	const MVKImageMemoryBinding* memBind = (bindIdx < _memoryBindings.size()) ? _memoryBindings[bindIdx] : nullptr;
	const bool isExternal = memBind && (memBind->_externalMemoryHandleTypes != 0u);
	if (_isSwapchainImage || _ioSurface || _importsMetalTexture || _isOpaqueBufferSparse || _exportsMetalObject || isExternal) {
		return true;
	}
	if (_device && _device->usesSingleQueueSemaphores() && !_device->shouldUseUntrackedMetalResources()) { return true; }
	return false;
}

MTLHazardTrackingMode MVKImage::getMTLHazardTrackingMode(uint8_t planeIndex) {
	auto* memBind = getMemoryBinding(planeIndex);
	if (memBind && memBind->_mtlTexelBuffer) { return memBind->_mtlTexelBuffer.hazardTrackingMode; }
	if (_importsMetalTexture && planeIndex < _planes.size()) {
		if (id<MTLTexture> impPlaneTex = _planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire)) {
			return impPlaneTex.hazardTrackingMode;
		}
	}
	if (memBind && memBind->_deviceMemory) {
		MVKDeviceMemory* dvcMem = memBind->_deviceMemory;
		if (dvcMem->_importsMetalTexture && dvcMem->_mtlTexture) {
			return dvcMem->_mtlTexture.hazardTrackingMode;
		}
		if (!_isSwapchainImage && !_ioSurface && !_isOpaqueBufferSparse && !_exportsMetalObject) {
			if (dvcMem->_importsMetalHeap && dvcMem->getMTLHeap()) {
				return dvcMem->getMTLHeap().hazardTrackingMode;
			}
			if (dvcMem->_importsMetalBuffer && dvcMem->getMTLBuffer()) {
				return dvcMem->getMTLBuffer().hazardTrackingMode;
			}
		}
	}
	if (_isSwapchainImage || _ioSurface || _importsMetalTexture || _isOpaqueBufferSparse) {
		return MVKDeviceMemory::occupancyTestBypassTrackedGuards() ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
	}
	if (requiresTrackedMetalResource(planeIndex)) {
		return MTLHazardTrackingModeTracked;
	}
	if (memBind && memBind->_deviceMemory && memBind->_deviceMemory->getMTLHeap()) {
		return memBind->_deviceMemory->getMTLHazardTrackingMode();
	}
	if (!_device || !_device->shouldUseUntrackedMetalResources()) {
		return MTLHazardTrackingModeTracked;
	}
	if (memBind && memBind->_deviceMemory) { return memBind->_deviceMemory->getMTLHazardTrackingMode(getMTLStorageMode()); }
	if (useDirectPlacementSparseTexture()) { return MTLHazardTrackingModeUntracked; }
	return MTLHazardTrackingModeTracked;
}

bool MVKImage::hasMemorylessAttachmentBacking() const {
	if (_isSwapchainImage || _hasMaterializedMemorylessBacking.load(std::memory_order_acquire)) {
		return false;
	}
	if (const_cast<MVKImage*>(this)->getMTLStorageMode() == MTLStorageModeMemoryless) {
		return true;
	}
	for (size_t i = 0, n = _planes.size(); i < n; ++i) {
		id<MTLTexture> tex = _planes[i]->_mtlTexture.load(std::memory_order_acquire);
		if (tex && tex.storageMode == MTLStorageModeMemoryless) {
			return true;
		}
	}
	return false;
}

void MVKImage::materializeMemorylessBacking() {
	if (!hasMemorylessAttachmentBacking()) { return; }

	MVKScopedMetalFXBackingInvalidation mfxInvalidate{ this, false };
	MVKScopedImageTempTextures tempRel{ getMTLDevice() };
	lock_guard<mutex> lock(_lock);
	if (!hasMemorylessAttachmentBacking()) { return; }
	_hasMaterializedMemorylessBacking.store(true, std::memory_order_release);
	_metalFXBackingEpoch.fetch_add(1u, std::memory_order_acq_rel);
	mfxInvalidate.active = true;

	for (MVKImagePlane* plane : _planes) {
		plane->_mtlResourceID.store(0, std::memory_order_release);
		plane->_mtlTexelBufferGPUAddress.store(0, std::memory_order_release);
		MVKImageMemoryBinding* memBind = plane->getMemoryBinding();
		if (_isAliasable && !getIsDepthStencil() && memBind && memBind->getDeviceMemory()) {
			memBind->getDeviceMemory()->ensureMTLHeap(true);
		} else if (_isAliasable && getIsDepthStencil() && memBind && memBind->getDeviceMemory()) {
			memBind->getDeviceMemory()->promoteMemorylessStorageMode();
		}
		if (id<MTLTexture> oldTex = plane->_mtlTexture.load(std::memory_order_relaxed)) {
			if (oldTex.storageMode == MTLStorageModeMemoryless) {
				plane->_mtlTexture.store(nil, std::memory_order_release);
				if (plane->_retiredMemorylessMTLTexture &&
					plane->_retiredMemorylessMTLTexture != oldTex &&
					tempRel.displacedCnt < 3) {
					tempRel.displacedRetired[tempRel.displacedCnt++] = plane->_retiredMemorylessMTLTexture;
				}
				plane->_retiredMemorylessMTLTexture = oldTex;
			}
		}
		for (auto& elem : plane->_mtlTextureViews) {
			if (elem.second) {
				plane->_retiredMTLTextureViews.push_back(elem.second);
			}
		}
		plane->_mtlTextureViews.clear();
	}
}

MTLCPUCacheMode MVKImage::getMTLCPUCacheMode() {
	return _memoryBindings[0]->_deviceMemory ? _memoryBindings[0]->_deviceMemory->getMTLCPUCacheMode() : MTLCPUCacheModeDefaultCache;
}

HeapAllocation* MVKImage::getHeapAllocation(uint32_t planeIndex) {
    auto& heapAllocation = _planes[planeIndex]->_heapAllocation;
    return (heapAllocation.isValid()) ? &heapAllocation : nullptr;
}

bool MVKImage::shouldPromoteForMetalFXOutput(MTLPixelFormat mtlPixFmt) const {
#if !MVK_USE_METALFX
	(void)mtlPixFmt;
	return false;
#else
	if (_mtlTextureType != MTLTextureType2D ||
	    _mipLevels != 1u || _arrayLayers != 1u ||
	    _samples != VK_SAMPLE_COUNT_1_BIT ||
	    _extent.width < 256u || _extent.height < 144u || _extent.depth != 1u) {
		return false;
	}
	const VkImageUsageFlags combined = _usage | _stencilUsage;
	constexpr VkImageUsageFlags kDisallowedUsages =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
	if (!mvkIsAnyFlagEnabled(combined, VK_IMAGE_USAGE_STORAGE_BIT) ||
	    mvkIsAnyFlagEnabled(combined, kDisallowedUsages)) {
		return false;
	}
	if (_isLinear || _isLinearForAtomics || _isSparse || _isAliasable ||
	    _shouldSupportAtomics || _hasMutableFormat || _isSwapchainImage) {
		return false;
	}
	if (!_device || !_device->getMVKConfig().metalFXUpscaleEnabled ||
	    !_device->supportsApple7() ||
	    _device->isMetalFXTestDisableRTUsagePromote()) {
		return false;
	}
	if (!mvkIsAnyFlagEnabled(getPixelFormats()->getCapabilities(mtlPixFmt), kMVKMTLFmtCapsColorAtt)) {
		return false;
	}
	switch (mtlPixFmt) {
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRG11B10Float:
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatBGR10A2Unorm:
			return true;
		default:
			return false;
	}
#endif
}

MTLTextureUsage MVKImage::getMTLTextureUsage(MTLPixelFormat mtlPixFmt, uint8_t planeIndex) {

	// In the special case of a dedicated aliasable image, we must presume the texture can be used for anything.
	MVKDeviceMemory* dvcMem = _memoryBindings[0]->_deviceMemory;
	if (_isAliasable && dvcMem && dvcMem->isDedicatedAllocation()) { return MTLTextureUsageUnknown; }

	MVKPixelFormats* pixFmts = getPixelFormats();

	// The image view will need reinterpretation if this image is mutable, unless view formats are provided
	// and all of the view formats are either identical to, or an sRGB variation of, the incoming format.
	bool needsReinterpretation = needsPixelFormatReinterpretation(mtlPixFmt);
	const bool allowShaderDSResolve = (_arrayLayers > 1 ||
									   (_device && _device->barriersUseFences() &&
										(_device->shouldUseUntrackedMetalResources() ||
										 getMTLHazardTrackingMode(planeIndex) == MTLHazardTrackingModeUntracked)));

	MTLTextureUsage mtlUsage = pixFmts->getMTLTextureUsage(getCombinedUsage(), mtlPixFmt, _samples,
														   _isLinear || _isLinearForAtomics, needsReinterpretation, _hasExtendedUsage,
														   _shouldSupportAtomics && getMetalFeatures().nativeTextureAtomics,
														   getMTLStorageMode() == MTLStorageModeMemoryless,
														   allowShaderDSResolve);
	if (planeIndex == 0 && shouldPromoteForMetalFXOutput(mtlPixFmt)) {
		mvkEnableFlags(mtlUsage, MTLTextureUsageRenderTarget);
	}

	return mtlUsage;
}

id<MTLTexture> MVKImage::newDedicatedExportMTLTexture(MVKDeviceMemory* dvcMem, bool wantsHeap) {
	if (!dvcMem || _planes.empty()) { return nil; }
	MVKImagePlane* plane0 = _planes[0];
	const bool requiresHeapView = !_isSparse && (_is2DViewOn3DImageCompatible || _isBlockTexelViewCompatible);
	if (requiresHeapView) {
		if (!wantsHeap || !dvcMem->ensureMTLHeap(true) || !dvcMem->getMTLHeap()) { return nil; }
	}
	const bool needsLinearHostShadow =
		mvkIsAnyFlagEnabled(getCombinedUsage(), VK_IMAGE_USAGE_HOST_TRANSFER_BIT) &&
		dvcMem->isMemoryHostAccessible() &&
		!_isLinear && !_isLinearForAtomics &&
		!_is2DViewOn3DImageCompatible && !_isBlockTexelViewCompatible &&
		!mvkImagePlaneNoHostShadowGuard();
	const bool usesLinearTexelBuf = (dvcMem->isMemoryHostAccessible() || getMetalFeatures().placementHeaps) && _isLinear && !getIsCompressed();
	if (wantsHeap && !getIsDepthStencil() && !needsLinearHostShadow && !_isLinear && !_isLinearForAtomics) {
		dvcMem->ensureMTLHeap(true);
	}
	const MTLStorageMode stgMode = dvcMem->getMTLStorageMode();
	const MTLCPUCacheMode cpuMode = dvcMem->getMTLCPUCacheMode();
	const MTLHazardTrackingMode hazMode = dvcMem->_importsMetalTexture && dvcMem->_mtlTexture
		? dvcMem->_mtlTexture.hazardTrackingMode
		: (MVKDeviceMemory::occupancyTestBypassTrackedGuards() ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked);
	const bool allowShaderDSResolve = (_arrayLayers > 1 ||
									   (_device && _device->barriersUseFences() &&
										(_device->shouldUseUntrackedMetalResources() || hazMode == MTLHazardTrackingModeUntracked)));
	MTLTextureUsage mtlUsage = _isAliasable
		? MTLTextureUsageUnknown
		: getPixelFormats()->getMTLTextureUsage(getCombinedUsage(), plane0->_mtlPixFmt, _samples,
												_isLinear || _isLinearForAtomics,
												needsPixelFormatReinterpretation(plane0->_mtlPixFmt),
												_hasExtendedUsage,
												_shouldSupportAtomics && getMetalFeatures().nativeTextureAtomics,
												stgMode == MTLStorageModeMemoryless,
												allowShaderDSResolve);
	if (!_isAliasable && shouldPromoteForMetalFXOutput(plane0->_mtlPixFmt)) {
		mvkEnableFlags(mtlUsage, MTLTextureUsageRenderTarget);
	}
	VkExtent3D ext = getExtent3D(0, 0);
	MTLTextureDescriptor* desc = [MTLTextureDescriptor new];
	desc.pixelFormat = plane0->_mtlPixFmt;
	desc.textureType = _mtlTextureType;
	desc.width = ext.width;
	desc.height = ext.height;
	desc.depth = ext.depth;
	desc.mipmapLevelCount = _mipLevels;
	desc.sampleCount = mvkSampleCountFromVkSampleCountFlagBits(_samples);
	desc.arrayLength = _arrayLayers;
	desc.usage = mtlUsage;
	desc.storageMode = stgMode;
	desc.cpuCacheMode = cpuMode;
	desc.hazardTrackingMode = hazMode;
	desc.allowGPUOptimizedContents = !_is2DViewOn3DImageCompatible &&
									 !_isBlockTexelViewCompatible &&
									 !(_isSparseAliased && !mvkSparseTestNoAliasCoherency());
	id<MTLTexture> expTex = nil;
	if (_isLinearForAtomics || usesLinearTexelBuf) {
		if (dvcMem->ensureMTLBuffer() && dvcMem->getMTLBuffer()) {
			expTex = [dvcMem->getMTLBuffer() newTextureWithDescriptor: desc
															   offset: plane0->_subresources[0].layout.offset
														  bytesPerRow: plane0->_subresources[0].layout.rowPitch];
		}
	} else if (id<MTLHeap> mtlHeap = dvcMem->getMTLHeap(); mtlHeap && !getIsDepthStencil() && !needsLinearHostShadow) {
		const auto texSizeAlign = [dvcMem->getMTLDevice() heapTextureSizeAndAlignWithDescriptor: desc];
		const NSUInteger placeOffset = (NSUInteger)plane0->_subresources[0].layout.offset;
		const bool isMisaligned = (texSizeAlign.align != 0) && ((placeOffset % texSizeAlign.align) != 0);
		const bool isHazardMismatch = (hazMode == MTLHazardTrackingModeTracked && mtlHeap.hazardTrackingMode == MTLHazardTrackingModeUntracked);
		if (!isMisaligned && !isHazardMismatch) {
			expTex = [mtlHeap newTextureWithDescriptor: desc offset: placeOffset];
		}
		if (!expTex && !requiresHeapView) {
			expTex = [getMTLDevice() newTextureWithDescriptor: desc];
		}
	} else if (!requiresHeapView) {
		expTex = [getMTLDevice() newTextureWithDescriptor: desc];
	}
	@synchronized (getMTLDevice()) { [desc release]; }
	return expTex;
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
	_isSparse = mvkIsAnyFlagEnabled(pCreateInfo->flags, (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
														 VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
														 VK_IMAGE_CREATE_SPARSE_ALIASED_BIT));
	_isSparseResidency = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT);
	_isSparseAliased = _isSparse && mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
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

	_isLinearForAtomics = !_isSparse && _shouldSupportAtomics && !getMetalFeatures().nativeTextureAtomics && _arrayLayers == 1 && getImageType() == VK_IMAGE_TYPE_2D;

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

	if (pExtMemInfo) { initExternalMemory(pExtMemInfo->handleTypes); }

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
        if (planeIndex == 0 && getConfigurationResult() == VK_SUCCESS && usePlacementSparse()) {
            if (_mtlTextureType != MTLTextureType3D &&
                _mtlTextureType != MTLTextureType1D &&
                _mtlTextureType != MTLTextureType1DArray) {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
                if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
                    NSUInteger sampleCount = mvkSampleCountFromVkSampleCountFlagBits(_samples);
                    MTLSize tileSz = [getMTLDevice() sparseTileSizeWithTextureType: _mtlTextureType
                                                                       pixelFormat: _planes[0]->_mtlPixFmt
                                                                       sampleCount: sampleCount
                                                                    sparsePageSize: MTLSparsePageSize64];
                    _isDirectPlacementSparse = (tileSz.width > 0 && tileSz.height > 0 && tileSz.depth > 0);
                }
#endif
            }
            _isOpaqueBufferSparse = !_isSparseResidency && !_isDirectPlacementSparse;
            _device->markHasSparseResource();
        }
        MVKImageMemoryBinding* memoryBinding = _planes[planeIndex]->getMemoryBinding();
        if (getConfigurationResult() == VK_SUCCESS && useDirectPlacementSparseTexture()) {
            _planes[planeIndex]->initSparseLayout();
            memoryBinding->_byteAlignment = kMVKSparseBufferBlockSize;
            memoryBinding->_byteCount = std::max<VkDeviceSize>(kMVKSparseBufferBlockSize, (VkDeviceSize)_planes[planeIndex]->getSparseLayout().totalTiles * kMVKSparseBufferBlockSize);
        } else if (getConfigurationResult() == VK_SUCCESS && useOpaqueBufferSparse()) {
            if (planeIndex == 0) { initOpaqueSparseBacking(); }
            memoryBinding->_byteAlignment = kMVKSparseBufferBlockSize;
            memoryBinding->_byteCount = _sparseOpaqueBackingBuffer ? std::max<VkDeviceSize>(kMVKSparseBufferBlockSize, (VkDeviceSize)_sparseOpaqueBackingBuffer.length) : kMVKSparseBufferBlockSize;
        } else if (!_isLinear && !_isLinearForAtomics && mtlFeats.placementHeaps) {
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

	// Setting Metal objects directly will override Vulkan settings.
	// It is responsibility of app to ensure these are consistent. Not doing so results in undefined behavior.
	const VkExportMetalObjectCreateInfoEXT* pExportInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_IMPORT_METAL_TEXTURE_INFO_EXT: {
				const auto* pMTLTexInfo = (VkImportMetalTextureInfoEXT*)next;
				_importsMetalTexture = true;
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
				_exportsMetalObject = true;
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

	if (_isSparseAliased && getConfigurationResult() == VK_SUCCESS &&
		(_isDirectPlacementSparse || (_isOpaqueBufferSparse && _sparseOpaqueBackingBuffer != nil))) {
		_device->registerSparseAliasedResource();
		_registeredSparseAliased = true;
	}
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

	if (_isSparse || pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR ) { return false; }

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

void MVKImage::invalidateMetalFXBacking() {
	if (!_hasMetalFXViewRegistrations.load(std::memory_order_acquire) || !_device) { return; }
	if (auto* mfx = _device->getMetalFXManagerIfExists()) {
		mfx->invalidateImageBacking(this);
	}
}

void MVKImage::unregisterMetalFXImage() {
	if (_metalFXDestroyed.load(std::memory_order_relaxed)) { return; }
	_metalFXDestroyed.store(true, std::memory_order_seq_cst);
	if (!_hasMetalFXViewRegistrations.load(std::memory_order_seq_cst)) { return; }
	if (_device) {
		if (auto* mfx = _device->getMetalFXManagerIfExists()) {
			mfx->unregisterImage(this);
		}
	}
}

void MVKImage::destroy() {
	if (_device) { _device->purgeDescriptorBufferIOSurfaceImage(this); }
	unregisterMetalFXImage();
	for (MVKImageMemoryBinding* binding : _memoryBindings) {
		if (binding) { MVKDeviceMemory::detachDedicatedDonor(&binding->_deviceMemory, this); }
	}
	unregisterSparseAliasedResource();
	MVKVulkanAPIDeviceObject::destroy();
}

MVKImage::~MVKImage() {
	unregisterMetalFXImage();
	unregisterSparseAliasedResource();
	releaseOpaqueSparseBacking();
	mvkDestroyContainerContents(_memoryBindings);
	mvkDestroyContainerContents(_planes);
    releaseIOSurface();
}

void MVKImage::initOpaqueSparseBacking() {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (!_isOpaqueBufferSparse || _planes.empty()) { return; }
	MVKPixelFormats* pixFmts = getPixelFormats();
	MTLPixelFormat mtlPixFmt = _planes[0]->_mtlPixFmt;
	bool isCombinedDS = pixFmts->isDepthFormat(mtlPixFmt) && pixFmts->isStencilFormat(mtlPixFmt);
	bool is3D = (_mtlTextureType == MTLTextureType3D);

	_sparseOpaqueSlices.clear();
	uint64_t curOffset = 0;
	for (uint32_t mip = 0; mip < _mipLevels; ++mip) {
		VkExtent3D mipExt = getExtent3D(0, mip);
		MTLSize mtlSz = mvkMTLSizeFromVkExtent3D(mipExt);
		if (isCombinedDS) {
			NSUInteger depthBPR = (pixFmts->getBytesPerTexel(mtlPixFmt) == 4)
									? pixFmts->getBytesPerRow(mtlPixFmt, mipExt.width)
									: (pixFmts->getBytesPerRow(mtlPixFmt, mipExt.width) - mipExt.width);
			NSUInteger depthBPI = depthBPR * mipExt.height;
			NSUInteger stencilBPR = mipExt.width;
			NSUInteger stencilBPI = stencilBPR * mipExt.height;
			for (uint32_t lyr = 0; lyr < _arrayLayers; ++lyr) {
				MVKOpaqueSparseSlice dsDepth;
				dsDepth.bufOffset = curOffset;
				dsDepth.level = mip;
				dsDepth.slice = is3D ? 0 : lyr;
				dsDepth.size = mtlSz;
				dsDepth.bytesPerRow = depthBPR;
				dsDepth.bytesPerImg = is3D ? depthBPI : 0;
				dsDepth.blitOptions = MTLBlitOptionDepthFromDepthStencil;
				_sparseOpaqueSlices.push_back(dsDepth);
				curOffset = mvkAlignByteCount(curOffset + (uint64_t)depthBPI * mipExt.depth, (VkDeviceSize)256);

				MVKOpaqueSparseSlice dsStencil;
				dsStencil.bufOffset = curOffset;
				dsStencil.level = mip;
				dsStencil.slice = is3D ? 0 : lyr;
				dsStencil.size = mtlSz;
				dsStencil.bytesPerRow = stencilBPR;
				dsStencil.bytesPerImg = is3D ? stencilBPI : 0;
				dsStencil.blitOptions = MTLBlitOptionStencilFromDepthStencil;
				_sparseOpaqueSlices.push_back(dsStencil);
				curOffset = mvkAlignByteCount(curOffset + (uint64_t)stencilBPI * mipExt.depth, (VkDeviceSize)256);
			}
		} else {
			NSUInteger bpr = pixFmts->getBytesPerRow(mtlPixFmt, mipExt.width);
			NSUInteger bpi = pixFmts->getBytesPerLayer(mtlPixFmt, bpr, mipExt.height);
			for (uint32_t lyr = 0; lyr < _arrayLayers; ++lyr) {
				MVKOpaqueSparseSlice sl;
				sl.bufOffset = curOffset;
				sl.level = mip;
				sl.slice = is3D ? 0 : lyr;
				sl.size = mtlSz;
				sl.bytesPerRow = bpr;
				sl.bytesPerImg = is3D ? bpi : 0;
				sl.blitOptions = MTLBlitOptionNone;
				_sparseOpaqueSlices.push_back(sl);
				curOffset = mvkAlignByteCount(curOffset + (uint64_t)bpi * mipExt.depth, (VkDeviceSize)256);
			}
		}
	}

	VkDeviceSize vbufSize = mvkAlignByteCount(std::max<VkDeviceSize>(curOffset, 1), kMVKSparseBufferBlockSize);
	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		MTLResourceOptions opts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
		id<MTLBuffer> vbuf = [getMTLDevice() newBufferWithLength: vbufSize
														 options: opts
										 placementSparsePageSize: MTLSparsePageSize64];
		if (!vbuf) {
			setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateImage(): Could not allocate %llu-byte Metal 4 placement-sparse backing buffer.", (unsigned long long)vbufSize));
			return;
		}
		_sparseOpaqueBackingBuffer = vbuf;
		_device->makeResident(_sparseOpaqueBackingBuffer);
		_device->getLiveResources().add(_sparseOpaqueBackingBuffer);
		_sparseOpaqueBoundPages.assign((size_t)(vbufSize / kMVKSparseBufferBlockSize), 0);
	}
#endif
}

void MVKImage::releaseOpaqueSparseBacking() {
	if (id<MTLBuffer> buf = _sparseOpaqueBackingBuffer) {
		_sparseOpaqueBackingBuffer = nil;
		if (_device) {
			_device->getLiveResources().remove(buf);
			_device->releaseResidencyAllocation(buf);
		} else {
			[buf release];
		}
	}
	_sparseOpaqueSlices.clear();
	_sparseOpaqueBoundPages.clear();
	_opaqueSparseDirtyInTex = false;
}

void MVKImage::updateOpaqueSparseBoundPages(uint64_t startPage, uint64_t pageCount, bool mapped) {
	if (startPage >= _sparseOpaqueBoundPages.size()) { return; }
	uint64_t endPage = std::min<uint64_t>(startPage + pageCount, _sparseOpaqueBoundPages.size());
	for (uint64_t p = startPage; p < endPage; ++p) {
		_sparseOpaqueBoundPages[(size_t)p] = mapped ? 1 : 0;
	}
}

bool MVKImage::isOpaqueSparseFullyBound() const {
	if (_sparseOpaqueBoundPages.empty()) { return false; }
	for (uint8_t b : _sparseOpaqueBoundPages) {
		if (!b) { return false; }
	}
	return true;
}

void MVKImage::encodeOpaqueSparseFlush(id<MTLCommandBuffer> cb) {
	if (!cb || !_opaqueSparseDirtyInTex || !_sparseOpaqueBackingBuffer || !isOpaqueSparseFullyBound()) { return; }
	id<MTLTexture> tex = getMTLTexture(0);
	if (!tex) { return; }
	id<MTLBlitCommandEncoder> blitEnc = [cb blitCommandEncoder];
	setMetalObjectLabel(blitEnc, @"MVKOpaqueSparseFlush");
	for (const auto& sl : _sparseOpaqueSlices) {
		[blitEnc copyFromTexture: tex
					 sourceSlice: sl.slice
					 sourceLevel: sl.level
					sourceOrigin: MTLOriginMake(0, 0, 0)
					  sourceSize: sl.size
						toBuffer: _sparseOpaqueBackingBuffer
			   destinationOffset: sl.bufOffset
		  destinationBytesPerRow: sl.bytesPerRow
		destinationBytesPerImage: sl.bytesPerImg
						 options: sl.blitOptions];
	}
	[blitEnc endEncoding];
	_opaqueSparseDirtyInTex = false;
}

void MVKImage::encodeOpaqueSparseReload(id<MTLCommandBuffer> cb) {
	if (!cb || !_sparseOpaqueBackingBuffer || !isOpaqueSparseFullyBound()) { return; }
	id<MTLTexture> tex = getMTLTexture(0);
	if (!tex) { return; }
	id<MTLBlitCommandEncoder> blitEnc = [cb blitCommandEncoder];
	setMetalObjectLabel(blitEnc, @"MVKOpaqueSparseReload");
	for (const auto& sl : _sparseOpaqueSlices) {
		[blitEnc copyFromBuffer: _sparseOpaqueBackingBuffer
				   sourceOffset: sl.bufOffset
			  sourceBytesPerRow: sl.bytesPerRow
			sourceBytesPerImage: sl.bytesPerImg
					 sourceSize: sl.size
					  toTexture: tex
			   destinationSlice: sl.slice
			   destinationLevel: sl.level
			  destinationOrigin: MTLOriginMake(0, 0, 0)
						options: sl.blitOptions];
	}
	[blitEnc endEncoding];
	_opaqueSparseDirtyInTex = true;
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
	_hasDescriptorBufferDevice = (device && device->isDescriptorBufferEnabled());
	_isSwapchainImage = true;
	if (device) { device->markHasAnySwapchainImage(); }
	if (!swapchain || !swapchain->isHeadless()) { markMayHaveIOSurface(); }
}

bool MVKSwapchainImage::isSwapchainDetached() const {
	lock_guard<mutex> lock(_detachmentLock);
	return _swapchain == nullptr;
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
	// MVK_IMGPLANE_TEST_SKIP_PREDETACH_RELEASE=1 skips this loop so the destructor's own pass
	// reaches releaseMTLTexture() with a non-empty view map and a null _device — the state its
	// null guards exist for, which no ordinary run produces.
	unregisterMetalFXImage();
	if ( !mvkImagePlaneSkipPreDetachRelease() ) {
		for (MVKImagePlane* plane : _planes) { plane->releaseMTLTexture(); }
	}
	if (_device) { _device->purgeDescriptorBufferIOSurfaceImage(this); }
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

// Diagnostic override: when set, deferred swapchain acquires skip
// retainUnreadySignal(), reproducing the CPU-wait deadlock under concurrent sparse bind.
static bool mvkSwapchainTestNoUnreadyAcquire() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noUnreadyAcquire = [] {
		return mvkTestKnobOn(getenv("MVK_SWAPCHAIN_TEST_NO_UNREADY_ACQUIRE"));
	}();
	return noUnreadyAcquire;
#else
	return false;
#endif
}

static void retainUnreadyBinarySignal(MVKSwapchainSignaler& signaler) {
	if ( !mvkSwapchainTestNoUnreadyAcquire() &&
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

	id<CAMetalDrawable> oldDrwbl = nil;
	bool signalNow = false;
	MVKSwapchainSignaler signaler = {};

	{
		lock_guard<mutex> lock(_availabilityLock);

		// Upon acquisition, update acquisition ID immediately, to move it to the back of the chain,
		// so other images will be preferred if either all images are available or no images are available.
		_availability.acquisitionID = _swapchain->getNextAcquisitionID();

		signaler = MVKSwapchainSignaler{fence, semaphore, semaphore ? semaphore->deferSignal() : 0, false};
		if (_outstandingAcquires == 0) {
			// Now that this image is being newly acquired with no queued present in flight, extract any existing drawable.
			oldDrwbl = takeExistingCAMetalDrawable();
			_availability.isAvailable = false;
			_outstandingAcquires = 1;
			signalNow = true;
		} else {
			_outstandingAcquires++;
			retainUnreadyBinarySignal(signaler);
			_availabilitySignalers.push_back(signaler);
			track(signaler);
		}
	}

	if (oldDrwbl) {
		if (_hasDescriptorBufferDevice) {
			MVKDevice* dev = nullptr;
			bool hasActive = false;
			{
				lock_guard<mutex> dlock(_detachmentLock);
				dev = _device;
				hasActive = (dev && dev->hasActiveDescriptorBufferIOSurfaces());
			}
			if (hasActive) { dev->purgeDescriptorBufferIOSurfaceTexture(this, (const void*)oldDrwbl.texture); }
		}
		[oldDrwbl release];
	}

	if (signalNow) {
		// If signalling through a MTLEvent, signal through an ephemeral MTLCommandBuffer outside _availabilityLock.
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
	}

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
#if MVK_ENABLE_TEST_KNOBS
static uint32_t mvkTestForcedNextDrawableNils() {
	static const uint32_t n = [] {
		const char* s = getenv("MVK_TEST_FORCE_NEXTDRAWABLE_NIL");
		return s ? (uint32_t)strtoul(s, nullptr, 10) : 0u;
	}();
	return n;
}
static std::atomic<uint32_t> _mvkTestForcedNilsUsed{0};
#endif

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
static bool mvkTestVendStampForceSync() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_TEST_VEND_STAMP_FORCE_SYNC");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return on;
#else
	return false;
#endif
}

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
			lockRslt = mvkTestVendStampForceSync() ? kIOReturnCannotLock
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

id<CAMetalDrawable> MVKPresentableSwapchainImage::takeExistingCAMetalDrawable() {
	lock_guard<mutex> lock(_drawableLock);
	id<CAMetalDrawable> drwbl = _mtlDrawable;
	_mtlDrawable = nil;
	return drwbl;
}

id<CAMetalDrawable> MVKPresentableSwapchainImage::takeCAMetalDrawable() {
	if (_mtlTextureHeadless) { return nil; }
	id<CAMetalDrawable> drwbl = takeExistingCAMetalDrawable();
	if ( !drwbl ) {
		getCAMetalDrawable();
		drwbl = takeExistingCAMetalDrawable();
	}
	return drwbl;
}

MVKVendDrawableResult MVKPresentableSwapchainImage::vendCAMetalDrawableUnlocked(MVKSwapchain* sc,
																				CAMetalLayer* mtlLayer,
																				uint32_t attemptCnt) {
	MVKVendDrawableResult res = {};
	if ( !sc || attemptCnt == 0u ) {
		res.poolExhausted = true;
		return res;
	}

	@autoreleasepool {
		bool hasInvalidFormat = false;
		const char* obsPath = mvkPresentObsPath();
		uint64_t obsStart = obsPath ? mvkGetRuntimeNanoseconds() : 0;

		// Vend-hold: do not ASK the pool for a drawable until this image's previous
		// present has a displayed successor. Once per vend, before the first attempt —
		// a nil attempt is the pool's ~1 s starvation timeout and must not re-wait. The
		// render thread holds no MVK lock here (both callers: getMTLTexture at encode,
		// presentCAMetalDrawable at present).
		const uint64_t holdSeq = _vendHoldSeq.load(std::memory_order_acquire);
		if (mvkVendHoldEnabled() && holdSeq) {
			uint64_t waitedNs = 0;
			int why = sc->waitVendHold(holdSeq, &waitedNs);
			if (why != 0) {			// engaged: log it. 0 = predicate already true = silent.
				if (obsPath) {
					mvkAppendPresentObsFmt(obsPath,
										   "H t=%llu sc=%p seq=%llu wait_us=%.1f reason=%s\n",
										   (unsigned long long)mvkGetRuntimeNanoseconds(),
										   (void*)sc, (unsigned long long)holdSeq,
										   (double)waitedNs / 1.0e3,
										   why == 1 ? "confirmed" : why == 2 ? "timeout" : "dying");
				}
			}
		}

		res.perfStartTime = mvkGetTimestamp();
		for (uint32_t attemptIdx = 0; !res.drawable && attemptIdx < attemptCnt; attemptIdx++) {
			res.attempts++;
#if MVK_ENABLE_TEST_KNOBS
			if (_mvkTestForcedNilsUsed.load(std::memory_order_relaxed) < mvkTestForcedNextDrawableNils()) {
				_mvkTestForcedNilsUsed.fetch_add(1, std::memory_order_relaxed);		// pretend the pool was empty
			} else {
				res.drawable = [mtlLayer.nextDrawable retain];	// retained
			}
#else
			res.drawable = [mtlLayer.nextDrawable retain];	// retained
#endif
			hasInvalidFormat = res.drawable && !res.drawable.texture.pixelFormat;
			if (hasInvalidFormat) {
				[res.drawable release];
				res.drawable = nil;
			} else if (res.drawable) {
				markMayHaveIOSurface();
			}
		}
		static const double vendObsMs = [] {
			const char* s = getenv("MVK_DRAWABLE_VEND_OBS_MS");
			return s ? strtod(s, nullptr) : 4.0;
		}();
		double vendMs = obsPath ? (double)(mvkGetRuntimeNanoseconds() - obsStart) / 1.0e6 : 0.0;
		if (obsPath && (res.attempts > 1 || (vendObsMs > 0.0 && vendMs >= vendObsMs))) {
			uint64_t vendTid = 0; pthread_threadid_np(nullptr, &vendTid);
			mvkAppendPresentObsFmt(obsPath,
								   "N t=%llu sc=%p att=%u ok=%d ms=%.3f blocked=%d tid=%llu\n",
								   (unsigned long long)mvkGetRuntimeNanoseconds(), (void*)sc,
								   res.attempts, res.drawable ? 1 : 0, vendMs,
								   res.attempts > 1 ? 0 : 1, (unsigned long long)vendTid);
		}
		if (res.drawable && !hasInvalidFormat && mvkVendStampEnabled()) {
			mvkVendStampDrawable(res.drawable, (void*)sc);
		}
		res.invalidFormat = hasInvalidFormat;
		res.poolExhausted = (!hasInvalidFormat && !res.drawable);
	}
	return res;
}

// Calling nextDrawable may result in a nil drawable, or a drawable with no pixel format.
// Attempt several times to retrieve a good drawable, and set an error to trigger the
// swapchain to be re-established if one cannot be retrieved.
id<CAMetalDrawable> MVKPresentableSwapchainImage::getCAMetalDrawable() {

	if (_mtlTextureHeadless) { return nil; }	// If headless, there is no drawable.

	{
		lock_guard<mutex> lock(_drawableLock);
		if (_mtlDrawable) { return _mtlDrawable; }
	}

	uint32_t attemptCnt = _swapchain->getImageCount();	// Attempt a resonable number of times
	MVKVendDrawableResult res = vendCAMetalDrawableUnlocked(_swapchain, _swapchain->getCAMetalLayer(), attemptCnt);
	if (res.attempts > 0u) {
		addPerformanceInterval(getPerformanceStats().queue.retrieveCAMetalDrawable, res.perfStartTime);
	}
	if (res.invalidFormat) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DATE_KHR, "CAMetalDrawable with valid format could not be acquired after %d attempts.", attemptCnt));
	} else if (res.poolExhausted) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_POOL_MEMORY, "CAMetalDrawable could not be acquired after %d attempts.", attemptCnt));
	}
	id<CAMetalDrawable> vendedDrawable = res.drawable;

	if (vendedDrawable) {
		bool published = false;
		{
			lock_guard<mutex> lock(_drawableLock);
			if ( !_isDetaching && !_mtlDrawable ) {
				_mtlDrawable = vendedDrawable;
				published = true;
			}
		}
		if ( !published ) {
			[vendedDrawable release];
			lock_guard<mutex> lock(_drawableLock);
			return _isDetaching ? nil : _mtlDrawable;
		}
	}
	return vendedDrawable;
}

// If not headless, retrieve the MTLTexture directly from the CAMetalDrawable.
id<MTLTexture> MVKPresentableSwapchainImage::getMTLTexture(uint8_t planeIndex) {
	return _mtlTextureHeadless ? _mtlTextureHeadless : getCAMetalDrawable().texture;
}

id<MTLTexture> MVKPresentableSwapchainImage::tryRetainCurrentMTLTexture(VkResult* outErr, bool onlyIfAcquired, bool* outUnacquired) {
	if (outErr) { *outErr = VK_SUCCESS; }
	if (outUnacquired) { *outUnacquired = false; }
	MVKSwapchain* sc = nullptr;
	{
		std::lock_guard<std::mutex> detLock(_detachmentLock);
		if (!_swapchain || !_device) {
			if (onlyIfAcquired && outErr) { *outErr = VK_ERROR_OUT_OF_DATE_KHR; }
			return nil;
		}
		sc = _swapchain;
		sc->retain();
	}

	bool aborted = false;
	VkResult localErr = VK_SUCCESS;
	id<MTLTexture> tex = nil;
	{
		std::lock_guard<std::mutex> availLock(_availabilityLock);
		std::lock_guard<std::mutex> drwLock(_drawableLock);
		if (_isDetaching) {
			aborted = true;
			if (onlyIfAcquired) { localErr = VK_ERROR_OUT_OF_DATE_KHR; }
		} else if (_mtlTextureHeadless) {
			tex = [_mtlTextureHeadless retain];
		} else if (onlyIfAcquired && _outstandingAcquires == 0) {
			if (outUnacquired) { *outUnacquired = true; }
			aborted = true;
		} else if (_mtlDrawable) {
			tex = [_mtlDrawable.texture retain];
		}
	}
	if (aborted || tex != nil) {
		sc->release();
		if (outErr) { *outErr = localErr; }
		return tex;
	}

	// Cold-vend via retained local swapchain + retained CAMetalLayer outside MVK locks,
	// re-checking _isDetaching and onlyIfAcquired before publish. Uses vendCAMetalDrawableUnlocked
	// so this->_device / this->_swapchain are never touched if detachSwapchain() races concurrently.
	id<CAMetalDrawable> vendedDrawable = nil;
	uint32_t attemptCnt = 0u;
	CAMetalLayer* mtlLayer = sc->tryRetainCAMetalLayerForColdVend(attemptCnt);
	if (mtlLayer) {
		MVKVendDrawableResult res = this->vendCAMetalDrawableUnlocked(sc, mtlLayer, attemptCnt);
		[mtlLayer release];
		vendedDrawable = res.drawable;
		if (res.invalidFormat) {
			localErr = VK_ERROR_OUT_OF_DATE_KHR;
		} else if (res.poolExhausted) {
			localErr = VK_ERROR_OUT_OF_POOL_MEMORY;
		}
	}

	if (vendedDrawable) {
		id<CAMetalDrawable> staleDrawable = nil;
		{
			std::lock_guard<std::mutex> availLock(_availabilityLock);
			std::lock_guard<std::mutex> drwLock(_drawableLock);
			if (_isDetaching) {
				if (onlyIfAcquired) { localErr = VK_ERROR_OUT_OF_DATE_KHR; }
				staleDrawable = vendedDrawable;
			} else if (onlyIfAcquired && _outstandingAcquires == 0) {
				if (outUnacquired) { *outUnacquired = true; }
				staleDrawable = vendedDrawable;
			} else {
				if (!_mtlDrawable) {
					_mtlDrawable = vendedDrawable;
				} else {
					staleDrawable = vendedDrawable;
				}
				tex = [_mtlDrawable.texture retain];
			}
		}
		if (staleDrawable) {
			[staleDrawable release];
		}
	}

	sc->release();
	if (outErr) { *outErr = localErr; }
	return tex;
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
static std::atomic<uint64_t> _mvkPresentObsSerial{0};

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

// RN record: one line per MVK_IMGVIEW_TEST_NIL_BASE substitution. Deliberately not an R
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

// T records (MVKSwapchain.mm) stamp the most recent present serial into each
// contents-set event so transaction timing can be joined against P records.
uint64_t mvkPresentObsCurrentSerial() {
	return _mvkPresentObsSerial.load(std::memory_order_relaxed);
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
															  MVKImagePresentInfo& presentInfo) {
	mvkNoteDelayLeverPresent();		// arms MVK_DELAY_SIGNAL_MS after its boot-exclusion window

	// Extract the vended drawable before getPresentationSignaler() drops _outstandingAcquires,
	// closing the window where a concurrent vkAcquireNextImageKHR sees _outstandingAcquires == 0
	// and releases _mtlDrawable, and avoiding any app-thread pre-encode steal in vkQueuePresentKHR.
	id<CAMetalDrawable> mtlDrwbl = takeCAMetalDrawable();
	// Sample both opaque texture pointer and monotonic IOSurface registration sequence BEFORE
	// getPresentationSignaler() makes this image re-acquirable, eliminating pointer-reuse ABA
	// in the async addCompletedHandler: purge while keeping 0 retains / 0 locks on non-DB apps.
	MVKDevice* presentDev = presentInfo.queue ? presentInfo.queue->getDevice() : _device;
	const void* presentedTexPtr = nullptr;
	uint64_t presentRegSeq = 0;
	if (mtlDrwbl && _hasDescriptorBufferDevice && presentDev && presentDev->hasActiveDescriptorBufferIOSurfaces()) {
		presentedTexPtr = (const void*)mtlDrwbl.texture;
		presentRegSeq = presentDev->getDescriptorBufferIOSurfaceRegSeq();
	}
	MVKSwapchainSignaler signaler = getPresentationSignaler();

	if ( !mtlCmdBuff ) {
		if (presentedTexPtr) {
			presentDev->purgeDescriptorBufferIOSurfaceTexture(this, presentedTexPtr, presentRegSeq);
		}
		[mtlDrwbl release];
		releaseMetalDrawable();
		releaseUnreadyBinarySignal(signaler);
		signal(presentInfo.fence);
		signalAndUntrack(signaler);
		{
			lock_guard<mutex> lock(_detachmentLock);
			if (_swapchain) { _swapchain->notifyPresentComplete(presentInfo); }
		}
		VkResult cfgRslt = getConfigurationResult();
		return (cfgRslt != VK_SUCCESS) ? cfgRslt : VK_ERROR_OUT_OF_POOL_MEMORY;
	}

	if (signaler.hasUnreadySignal && signaler.semaphore) {
		signaler.semaphore->retain();
		presentInfo.unreadySignalSemaphore = signaler.semaphore;
		signaler.hasUnreadySignal = false;
	}

	const MVKImagePresentInfo localPresentInfo = presentInfo;
	MVKDevice* mvkDev = localPresentInfo.queue ? localPresentInfo.queue->getDevice() : _device;

	bool strictPresent = getMVKConfig().presentStrict && !localPresentInfo.desiredPresentTime && mtlDrwbl;
	bool latePresent = strictPresent && getMVKConfig().presentLate;
	uint64_t holdSeq = 0;
	void* obsSc = nullptr;
	{
		lock_guard<mutex> dlock(_detachmentLock);
		obsSc = (void*)_swapchain;
		if (_swapchain) {
			_swapchain->renderWatermark(mtlDrwbl ? mtlDrwbl.texture : _mtlTextureHeadless, mtlCmdBuff);
			if (mvkVendHoldEnabled() && mtlDrwbl) {
				holdSeq = _swapchain->nextVendHoldSeq();
				_vendHoldSeq.store(holdSeq, std::memory_order_release);
			}
		}
	}
	uint64_t obsSerial = 0;
	const char* obsPath = mvkPresentObsPath();
	bool stampOn = mvkPresentStampEnabled();
	if (obsPath || stampOn) {
		obsSerial = _mvkPresentObsSerial.fetch_add(1, std::memory_order_relaxed) + 1;
	}
	IOSurfaceRef obsSrf = mtlDrwbl ? mtlDrwbl.texture.iosurface : NULL;
	if (obsPath) {
		uint32_t obsIosid = obsSrf ? (uint32_t)IOSurfaceGetID(obsSrf) : 0;
		std::string pmBuf;
		pmBuf.reserve(256u);
		uint64_t obsTid = localPresentInfo.callingThreadID;
		if ( !obsTid ) { pthread_threadid_np(nullptr, &obsTid); }
		mvkAppendStringFmt(pmBuf, "P %llu t=%llu sc=%p dr=%p did=%llu mode=%d strict=%d iosid=%u tid=%llu\n",
						   (unsigned long long)obsSerial,
						   (unsigned long long)mvkGetRuntimeNanoseconds(),
						   obsSc, (void*)mtlDrwbl,
						   (unsigned long long)mtlDrwbl.drawableID, (int)localPresentInfo.presentMode,
						   strictPresent ? 1 : 0, obsIosid, (unsigned long long)obsTid);
		static const uint64_t obsMemStride = [] {
			const char* s = getenv("MVK_PRESENT_OBS_MEMSTRIDE");
			uint64_t v = s ? strtoull(s, nullptr, 0) : 0;
			return v ? v : 64ull;
		}();
		if (obsSerial == 1 || (obsSerial % obsMemStride) == 0) {
			uint64_t obsFoot = 0;
			task_vm_info_data_t obsVmi;
			mach_msg_type_number_t obsVmiCnt = TASK_VM_INFO_COUNT;
			if (task_info(mach_task_self(), TASK_VM_INFO,
						  (task_info_t)&obsVmi, &obsVmiCnt) == KERN_SUCCESS) {
				obsFoot = obsVmi.phys_footprint;
			}
			id<MTLDevice> obsDev = mvkDev ? mvkDev->getPhysicalDevice()->getMTLDevice() : nil;
			uint64_t obsMaxWS = 0;
#if MVK_MACOS
			if (obsDev) { obsMaxWS = obsDev.recommendedMaxWorkingSetSize; }
#endif
			mvkAppendStringFmt(pmBuf, "M %llu t=%llu alloc=%llu max=%llu foot=%llu\n",
							   (unsigned long long)obsSerial,
							   (unsigned long long)mvkGetRuntimeNanoseconds(),
							   (unsigned long long)(obsDev ? obsDev.currentAllocatedSize : 0),
							   (unsigned long long)obsMaxWS,
							   (unsigned long long)obsFoot);
		}
		mvkAppendPresentObsBytes(obsPath, pmBuf.data(), pmBuf.size());
		if (mtlDrwbl && (obsSerial % 600) == 0) {
			mvkPresentObsLayerTreeSnapshot(mtlDrwbl.layer, (const void*)obsSc, obsPath);
			mvkPresentObsTransactionsWatch(mtlDrwbl.layer, obsPath);
		}
		if (mvkDev) {
			mvkDev->flushGPUQueueIntervals(false);
		}
	}
	if (stampOn && !_mtlTextureHeadless) {
		mvkEncodePresentStamp(mtlCmdBuff, mtlDrwbl.texture, obsSerial);
	}

	id<CAMetalDrawable> cbHeldDrwbl = nil;
	if (strictPresent) {
		if (localPresentInfo.presentMode != VK_PRESENT_MODE_MAX_ENUM_KHR) {
			[mtlCmdBuff addScheduledHandler: ^(id<MTLCommandBuffer> mcb) {
				mtlDrwbl.layer.displaySyncEnabledMVK = (localPresentInfo.presentMode != VK_PRESENT_MODE_IMMEDIATE_KHR);
			}];
		}
		addPresentedHandler(mtlDrwbl, localPresentInfo, signaler, obsSerial, holdSeq);
		if ( !latePresent ) {
			[mtlCmdBuff presentDrawable: mtlDrwbl];
			mvkPresentObsLogPT(obsSerial, mvkGetRuntimeNanoseconds());
			if (mvkPresentObsReadbackEnabled()) {
				cbHeldDrwbl = mtlDrwbl;
			} else {
				[mtlDrwbl release];
			}
		} else {
			cbHeldDrwbl = mtlDrwbl;
		}
		mtlDrwbl = nil;
	} else {
		[mtlCmdBuff addScheduledHandler: ^(id<MTLCommandBuffer> mcb) {
			addPresentedHandler(mtlDrwbl, localPresentInfo, signaler, obsSerial, holdSeq);
			if (localPresentInfo.presentMode != VK_PRESENT_MODE_MAX_ENUM_KHR) {
				mtlDrwbl.layer.displaySyncEnabledMVK = (localPresentInfo.presentMode != VK_PRESENT_MODE_IMMEDIATE_KHR);
			}
			if (localPresentInfo.desiredPresentTime) {
				[mtlDrwbl presentAtTime: (double)localPresentInfo.desiredPresentTime * 1.0e-9];
			} else {
				[mtlDrwbl present];
			}
		}];
		[mtlDrwbl release];
		mtlDrwbl = nil;
	}

	const bool skipRetain = MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
	if ( !skipRetain ) { retain(); }
	auto* fence = localPresentInfo.fence;
	if (fence) { fence->retain(); }
	if (mvkDev) { mvkDev->beginAsyncCompletion(); }
	[mtlCmdBuff addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
		if (mvkPresentObsReadbackEnabled() && strictPresent) {
			mvkReadbackMarker(obsSrf, obsSerial, obsSc);
		}
		if (latePresent) {
			[cbHeldDrwbl present];
			mvkPresentObsLogPT(obsSerial, mvkGetRuntimeNanoseconds());
		}
		if (const char* cRecPath = mvkPresentObsPath()) {
			if (obsSerial) {
				mvkAppendPresentObsFmt(cRecPath, "C %llu done=%llu\n", (unsigned long long)obsSerial,
									   (unsigned long long)mvkGetRuntimeNanoseconds());
			}
		}
		signal(fence);
		if (fence) { fence->release(); }
		if (mvkDev && presentedTexPtr) { mvkDev->purgeDescriptorBufferIOSurfaceTexture(this, presentedTexPtr, presentRegSeq); }
		[cbHeldDrwbl release];
		{
			lock_guard<mutex> lock(_detachmentLock);
			if (_swapchain) { _swapchain->notifyPresentComplete(localPresentInfo); }
		}
		if ( !skipRetain ) { release(); }
		if (mvkDev) { mvkDev->endAsyncCompletion(); }
	}];

	signal(signaler.semaphore, signaler.semaphoreSignalToken, mtlCmdBuff);

	return getConfigurationResult();
}

MVKSwapchainSignaler MVKPresentableSwapchainImage::getPresentationSignaler() {
	lock_guard<mutex> lock(_availabilityLock);

	if (_outstandingAcquires > 0) { _outstandingAcquires--; }
	if (!_availabilitySignalers.empty()) {
		MVKSwapchainSignaler signaler = _availabilitySignalers.front();
		_availabilitySignalers.erase(_availabilitySignalers.begin());
		_availability.isAvailable = false;		// leased to the popped acquire (_outstandingAcquires >= 1)
		return signaler;
	}
	_availability.isAvailable = (_outstandingAcquires == 0);
	return {};
}

// Pass MVKImagePresentInfo & MVKSwapchainSignaler by value because they may not exist when the callback runs.
void MVKPresentableSwapchainImage::addPresentedHandler(id<CAMetalDrawable> mtlDrawable,
													   MVKImagePresentInfo presentInfo,
													   MVKSwapchainSignaler signaler,
													   uint64_t obsSerial,
													   uint64_t holdSeq) {
	beginPresentation(presentInfo);

#if !MVK_OS_SIMULATOR
	// holdSeq is captured BY VALUE here, deliberately — see the note at its assignment
	// in presentCAMetalDrawable. Reading the member at callback time would confirm a
	// present that has not reached the glass.
	[mtlDrawable addPresentedHandler: ^(id<MTLDrawable> mtlDrwbl) {
		if (const char* obsPath = mvkPresentObsPath()) {
			mvkAppendPresentObsFmt(obsPath, "D %llu presented=%.9f dr=%p\n",
								   (unsigned long long)obsSerial, mtlDrwbl.presentedTime, (void*)mtlDrwbl);
		}
		endPresentation(presentInfo, signaler, mtlDrwbl.presentedTime * 1.0e9, holdSeq);
	}];
#else
	// If MTLDrawable.presentedTime/addPresentedHandler isn't supported,
	// treat it as if the present happened when requested. holdSeq stays 0: the knob is
	// macOS-only, and without presentedTime nothing could ever confirm a wait.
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
	bool displayed = (actualPresentTime != 0) || mvkTestVendHoldConfirmUndisplayed();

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

// Releases the CAMetalDrawable underlying this image outside _drawableLock.
void MVKPresentableSwapchainImage::releaseMetalDrawable() {
	id<CAMetalDrawable> drwbl = takeExistingCAMetalDrawable();
	if (drwbl) {
		if (_hasDescriptorBufferDevice) {
			MVKDevice* dev = nullptr;
			bool hasActive = false;
			{
				lock_guard<mutex> dlock(_detachmentLock);
				dev = _device;
				hasActive = (dev && dev->hasActiveDescriptorBufferIOSurfaces());
			}
			if (hasActive) { dev->purgeDescriptorBufferIOSurfaceTexture(this, (const void*)drwbl.texture); }
		}
		[drwbl release];
	}
}

// Signal, untrack, and release any signalers that are tracking.
// Release the drawable and queued signalers outside _availabilityLock.
void MVKPresentableSwapchainImage::makeAvailable() {
	releaseMetalDrawable();
	MVKSmallVector<MVKSwapchainSignaler, 1> pendingSignalers;
	{
		lock_guard<mutex> lock(_availabilityLock);
		pendingSignalers.swap(_availabilitySignalers);
		_availabilitySignalers.clear();
		_outstandingAcquires = 0;
		_availability.isAvailable = true;
	}

	bool hasLiveSwapchain = false;
	if (!pendingSignalers.empty()) {
		lock_guard<mutex> dlock(_detachmentLock);
		hasLiveSwapchain = (_swapchain != nullptr);
	}
	for (auto& sig : pendingSignalers) {
		releaseUnreadyBinarySignal(sig);
		if (hasLiveSwapchain && sig.semaphore && sig.semaphore->isUsingCommandEncoding() && _device) {
			@autoreleasepool {
				if (id<MTLCommandBuffer> mtlCmdBuff = _device->getAnyQueue()->getMTLCommandBuffer(kMVKCommandUseAcquireNextImage)) {
					signal(sig.semaphore, sig.semaphoreSignalToken, mtlCmdBuff);
					[mtlCmdBuff commit];
				}
			}
		}
		signalAndUntrack(sig);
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
			mtlTexDesc.usage = getMTLTextureUsage(getMTLPixelFormat(), 0) | MTLTextureUsageRenderTarget;
			mtlTexDesc.storageMode = MTLStorageModePrivate;
			mtlTexDesc.hazardTrackingMode = MTLHazardTrackingModeTracked;

			_mtlTextureHeadless = [[getMTLDevice() newTextureWithDescriptor: mtlTexDesc] retain];	// retained
		}
	}
}


void MVKPresentableSwapchainImage::destroy() {
	unregisterMetalFXImage();
	id<CAMetalDrawable> detachedDrawable = nil;
	id<MTLTexture> detachedHeadless = nil;
	{
		std::lock_guard<std::mutex> lock(_drawableLock);
		_isDetaching = true;
		detachedDrawable = _mtlDrawable;
		_mtlDrawable = nil;
		detachedHeadless = _mtlTextureHeadless;
		_mtlTextureHeadless = nil;
	}
	if (_device) { _device->purgeDescriptorBufferIOSurfaceImage(this); }
	[detachedDrawable release];
	[detachedHeadless release];
	MVKSwapchainImage::destroy();
}

// Unsignaled signalers will exist if this image is acquired more than it is presented.
// Ensure they are signaled and untracked so the fences and semaphores will be released.
MVKPresentableSwapchainImage::~MVKPresentableSwapchainImage() {
	makeAvailable();
	id<CAMetalDrawable> detachedDrawable = nil;
	id<MTLTexture> detachedHeadless = nil;
	{
		std::lock_guard<std::mutex> lock(_drawableLock);
		_isDetaching = true;
		detachedDrawable = _mtlDrawable;
		_mtlDrawable = nil;
		detachedHeadless = _mtlTextureHeadless;
		_mtlTextureHeadless = nil;
	}
	[detachedDrawable release];
	[detachedHeadless release];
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

id<MTLTexture> MVKPeerSwapchainImage::tryRetainCurrentMTLTexture(VkResult* outErr, bool onlyIfAcquired, bool* outUnacquired) {
	if (outErr) { *outErr = VK_SUCCESS; }
	if (outUnacquired) { *outUnacquired = false; }
	MVKSwapchain* sc = nullptr;
	uint32_t idx = 0u;
	{
		std::lock_guard<std::mutex> detLock(_detachmentLock);
		if (!_swapchain || !_device) {
			if (onlyIfAcquired && outErr) { *outErr = VK_ERROR_OUT_OF_DATE_KHR; }
			return nil;
		}
		sc = _swapchain;
		idx = _swapchainIndex;
		sc->retain();
	}
	MVKPresentableSwapchainImage* peer = sc->tryRetainPresentableImage(idx);
	sc->release();
	if (!peer) { return nil; }
	id<MTLTexture> tex = peer->tryRetainCurrentMTLTexture(outErr, onlyIfAcquired, outUnacquired);
	peer->release();
	return tex;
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

void MVKImageViewPlane::propagateDebugName() { _imageView->setMetalObjectDebugLabel(_mtlTexture.load(std::memory_order_relaxed)); }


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

void MVKImageViewPlane::resolveMTLTextureForBaseLocked(id<MTLTexture> base, id<MTLTexture>* outTex, MTLResourceID* outResID, uint64_t* outBufAddr, MVKDeferredPlaneWarning& aliasWarn, MVKDeferredPresentObsRecord& obsRec) {
    if ( !_mtlPixFmt ) {
        if (outTex) { *outTex = _mtlTexture.load(std::memory_order_acquire); }
        if (outResID) { *outResID = MTLResourceID{ _mtlTextureResourceID.load(std::memory_order_acquire) }; }
        if (outBufAddr) { *outBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire); }
        return;
    }

    {
        MVKScopedPendingViewObs bindObs(obsRec.obsPath ? &obsRec : nullptr);
        if (matchesMTLTextureViewBase(base)) {
            if (id<MTLTexture> cached = _mtlTexture.load(std::memory_order_acquire)) {
                if (outTex) { *outTex = cached; }
                if (outResID) { *outResID = MTLResourceID{ _mtlTextureResourceID.load(std::memory_order_acquire) }; }
                if (outBufAddr) { *outBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire); }
                return;
            }
        }
    }

    releaseMTLTexture();

    if ( !mvkImageViewNoRecycle() ) {
        for (auto& pv : _rotatedViews) {
            if (pv.base == base) {
                // Copy out before the sweep: erase() moves entries, so `pv` does not survive it.
                id<MTLTexture> keep = pv.view;
                MTLResourceID keepResID = pv.resourceID;
                uint64_t keepBufAddr = pv.texelBufferGPUAddress;
                uint64_t seq = _cacheSeq.load(std::memory_order_relaxed);
                _cacheSeq.store(seq + 1, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                _mtlTexture.store(keep, std::memory_order_release);
                _mtlTextureResourceID.store(keepResID._impl, std::memory_order_release);
                _mtlTexelBufferGPUAddress.store(keepBufAddr, std::memory_order_release);
                _mtlTextureBaseSurfID = mvkGetMTLTextureIOSurfaceID(base);
                _mtlTextureBaseSurfPlane = base.iosurfacePlane;
                _mtlTextureBase.store(base, std::memory_order_release);
                _cacheSeq.store(seq + 2, std::memory_order_release);
                propagateDebugName();
                sweepRotatedViews(keep);
                if (obsRec.obsPath) {
                    mvkImageViewObsFormatR(obsRec.buffer(), "recycle", this, _planeIndex, base, _mtlPixFmt,
                                           _imageView->_image->getIsSwapchainImage(), _rotatedViews.size(),
                                           usesHeapAliasView());
                }
                if (outTex) { *outTex = keep; }
                if (outResID) { *outResID = keepResID; }
                if (outBufAddr) { *outBufAddr = keepBufAddr; }
                return;
            }
        }
    }

    id<MTLTexture> tex = newMTLTextureFromBaseMTLTexture(base, &aliasWarn);   // retained
    if (tex) {
        MTLResourceID resID = {0};
        uint64_t bufAddr = 0;
        mvkExtractMTLTextureGPUHandles(tex, &resID, &bufAddr);
        _rotatedViews.push_back(MVKRotatedTextureView{
            mvkImageViewNoBaseRetain() ? base : [base retain],
            tex,
            resID,
            bufAddr
        });
        uint64_t seq = _cacheSeq.load(std::memory_order_relaxed);
        _cacheSeq.store(seq + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        initializeMTLTexture(tex);
        _mtlTextureResourceID.store(resID._impl, std::memory_order_release);
        _mtlTexelBufferGPUAddress.store(bufAddr, std::memory_order_release);
        _mtlTextureBaseSurfID = mvkGetMTLTextureIOSurfaceID(base);
        _mtlTextureBaseSurfPlane = base.iosurfacePlane;
        _mtlTextureBase.store(base, std::memory_order_release);   // publish the base LAST
        _cacheSeq.store(seq + 2, std::memory_order_release);
        sweepRotatedViews(tex);
        if (obsRec.obsPath) {
            mvkImageViewObsFormatR(obsRec.buffer(), "derive", this, _planeIndex, base, _mtlPixFmt,
                                   _imageView->_image->getIsSwapchainImage(), _rotatedViews.size(),
                                   usesHeapAliasView());
        }
        if (outTex) { *outTex = tex; }
        if (outResID) { *outResID = resID; }
        if (outBufAddr) { *outBufAddr = bufAddr; }
        return;
    }
    if (outTex) { *outTex = _mtlTexture.load(std::memory_order_acquire); }
    if (outResID) { *outResID = MTLResourceID{ _mtlTextureResourceID.load(std::memory_order_acquire) }; }
    if (outBufAddr) { *outBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire); }
}

void MVKImageViewPlane::resolveMTLTexture(id<MTLTexture>* outTex, MTLResourceID* outResID, uint64_t* outBufAddr) {
    // If we can use a Metal texture view, lazily create it, otherwise use the image texture directly.
    if ( !_useMTLTextureView ) {
        MVKImage* image = _imageView->_image;
        if (image->getIsSwapchainImage() || (outTex && !outResID && !outBufAddr)) {
            id<MTLTexture> tex = image->getMTLTexture(_planeIndex);
            if (outTex) { *outTex = tex; }
            if (outResID || outBufAddr) { mvkExtractMTLTextureGPUHandles(tex, outResID, outBufAddr); }
            return;
        }
        MVKImagePlane* imgPlane = image->_planes[_planeIndex];
        if (outTex) { *outTex = image->getMTLTexture(_planeIndex); }
        if (outResID) { *outResID = imgPlane->getMTLResourceID(); }
        if (outBufAddr) { *outBufAddr = imgPlane->getMTLTexelBufferGPUAddress(); }
        return;
    }
    if ( !_mtlPixFmt ) {
        id<MTLTexture> tex = _mtlTexture.load(std::memory_order_acquire);
        if (outTex) { *outTex = tex; }
        if (outResID) { *outResID = MTLResourceID{ _mtlTextureResourceID.load(std::memory_order_acquire) }; }
        if (outBufAddr) { *outBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire); }
        return;
    }

    id<MTLTexture> base = _imageView->_image->getMTLTexture(_planeIndex);

    // MVK_IMGVIEW_TEST_NIL_BASE=<N>: reproduce drawable-pool starvation on demand.
    if (int everyN = mvkImageViewNilBaseEveryN()) {
        static std::atomic<uint64_t> sNilBaseCalls{0};
        uint64_t nth = sNilBaseCalls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (nth % (uint64_t)everyN == 0) {
            base = nil;
            mvkImageViewObsLogRN(this, _planeIndex, nth);
        }
    }

    if ( !base && !mvkImageViewNilBaseDiscards() ) {
        id<MTLTexture> tex = _mtlTexture.load(std::memory_order_acquire);
        if (outTex) { *outTex = tex; }
        if (outResID) { *outResID = MTLResourceID{ _mtlTextureResourceID.load(std::memory_order_acquire) }; }
        if (outBufAddr) { *outBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire); }
        return;
    }

    if ( !mvkImageViewInferBase() && !mvkImageViewNoBaseMatch() ) {
        uint64_t seq0 = _cacheSeq.load(std::memory_order_acquire);
        if ((seq0 & 1u) == 0u) {
            id<MTLTexture> cachedBase = _mtlTextureBase.load(std::memory_order_acquire);
            if (cachedBase && cachedBase == base) {
                id<MTLTexture> cached = _mtlTexture.load(std::memory_order_acquire);
                uint64_t cachedResID = _mtlTextureResourceID.load(std::memory_order_acquire);
                uint64_t cachedBufAddr = _mtlTexelBufferGPUAddress.load(std::memory_order_acquire);
                std::atomic_thread_fence(std::memory_order_acquire);
                uint64_t seq1 = _cacheSeq.load(std::memory_order_relaxed);
                if (seq0 == seq1 && cached && cachedResID) {
                    if (outTex) { *outTex = cached; }
                    if (outResID) { *outResID = MTLResourceID{ cachedResID }; }
                    if (outBufAddr) { *outBufAddr = cachedBufAddr; }
                    return;
                }
            }
        }
    }

    // ⚠ DECLARED BEFORE THE LOCK, AND THE ORDER IS THE MECHANISM (see MVKDeferredPlaneWarning):
    // reverse-order destruction means these emit AFTER `lock` is released, on every return below.
    MVKDeferredPlaneWarning aliasWarn;
    MVKDeferredPresentObsRecord obsRec{ mvkPresentObsPath(), nullptr };

    lock_guard<mutex> lock(_imageView->_lock);
    resolveMTLTextureForBaseLocked(base, outTex, outResID, outBufAddr, aliasWarn, obsRec);
}

id<MTLTexture> MVKImageViewPlane::getMTLTexture() {
    id<MTLTexture> tex = nil;
    resolveMTLTexture(&tex, nullptr, nullptr);
    return tex;
}

MTLResourceID MVKImageViewPlane::getMTLResourceID() {
    MTLResourceID resID = {0};
    resolveMTLTexture(nullptr, &resID, nullptr);
    return resID;
}

uint64_t MVKImageViewPlane::getMTLTexelBufferGPUAddress() {
    uint64_t bufAddr = 0;
    resolveMTLTexture(nullptr, nullptr, &bufAddr);
    return bufAddr;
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
// under MVK_IMGVIEW_TEST_NO_BASE_RETAIN the push was unretained and this over-releases, which is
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

// Does the CURRENT view still derive from `mtlTexture`?
//
// ⚠ Upstream v1.4.2 answered this by walking the cached view's parentTexture/rootTexture chain.
// That inference is structurally WRONG for the heap-alias shapes: newMTLTextureFromBaseMTLTexture()
// builds a 2D-view-of-3D (and a block-texel view) over a SEPARATE alias texture placed on the
// image's heap, so the view's parent is the alias and never the image's texture, and neither
// carries an IOSurface. All four of upstream's steps miss — measured, not reasoned:
// diagnostic checks report "fell through all four steps". The predicate was
// therefore false on EVERY call for those views, not just on a real rebase, which made the
// mismatch branch fire per USE (upstream: free + rebuild, the use-after-free that cost 23
// dEQP use_after_copy cases; this driver before the fix: park + rebuild, one retained MTLTexture
// per use — measured linear, 27.8 MB flat -> 79.0 MB over 16k uses).
//
// So record what the view was derived from instead of inferring it. Exact, and it costs a pointer.
bool MVKImageViewPlane::matchesMTLTextureViewBase(id<MTLTexture> mtlTexture) {
    if (mvkImageViewNoBaseMatch()) { return false; }

    // MVK_IMGVIEW_TEST_INFER_BASE=1 restores upstream's inference VERBATIM (the sole edit is the
    // atomic load of _mtlTexture, which upstream read as a plain field). Kept ahead of the
    // recorded-base comparison rather than instead of it, so the knob is a pure addition and the
    // shipped path below is byte-for-byte what it was.
    if (mvkImageViewInferBase()) {
        id<MTLTexture> cachedView = _mtlTexture.load(std::memory_order_relaxed);
        id<MTLTexture> cachedBaseMTLTexture = mvkGetBaseMTLTexture(cachedView);
        if (cachedBaseMTLTexture == mtlTexture) { return true; }

        uint32_t cachedBaseIOSurfaceID = mvkGetMTLTextureIOSurfaceID(cachedBaseMTLTexture);
        uint32_t baseIOSurfaceID = mvkGetMTLTextureIOSurfaceID(mtlTexture);
        if (cachedBaseIOSurfaceID && baseIOSurfaceID) {
            return cachedBaseIOSurfaceID == baseIOSurfaceID;
        }

        id<MTLTexture> cachedRootMTLTexture = mvkGetRootMTLTexture(cachedView);
        id<MTLTexture> rootMTLTexture = mvkGetRootMTLTexture(mtlTexture);
        if (cachedRootMTLTexture == rootMTLTexture) { return true; }

        uint32_t cachedRootIOSurfaceID = mvkGetMTLTextureIOSurfaceID(cachedRootMTLTexture);
        uint32_t rootIOSurfaceID = mvkGetMTLTextureIOSurfaceID(rootMTLTexture);
        if (cachedRootIOSurfaceID && rootIOSurfaceID) {
            return cachedRootIOSurfaceID == rootIOSurfaceID;
        }

        return false;
    }

    id<MTLTexture> cachedBase = _mtlTextureBase.load(std::memory_order_acquire);
    if ( !cachedBase ) { return false; }
    if (cachedBase == mtlTexture) { return true; }

    // Upstream's imported-texture equivalence, kept: one IOSurface is one piece of memory, so a
    // view derived from another texture over it still aims at the right pixels. ⚠ This is a
    // deliberate FALSE match on texture identity (tests test: two distinct
    // MTLTextures over one IOSurface report equal). It is safe for the swapchain — test
    // measured the drawable pool's surface IDs as DISTINCT, so a rotation is still caught.
    //
    // ⚠ WHAT THE RESIDUE ACTUALLY IS. This comment used to say the
    // surviving hazard was "a vkSetMTLTextureMVK() swap to a different-FORMAT texture over the
    // same surface would keep a view built for the old format". That is not a reachable harm:
    // _mtlPixFmt is fixed during construction (MVKImageViewPlane's constructor, :3179, plus the
    // initSwizzledMTLPixelFormat() it calls at :3183) and never written again, so the view's
    // format never came from the base; and one IOSurface pins width, height and
    // bytes-per-element, so the two textures address identical memory. The pixels are the same.
    //
    // What goes stale is the base OBJECT and its RESIDENCY. MVKImage::setMTLTexture() calls
    // MVKImagePlane::releaseMTLTexture() (which calls removeResidency) and then makes only
    // the new texture resident, while initializeMTLTexture() below only adds a derived
    // view to the live set and never calls makeResident at all — this file's only three
    // makeResident sites are :290, :784 and :1356, and none of the driver's 12 call sites
    // touches an MVKImageViewPlane texture. A derived view's residency has therefore always
    // ridden on its base's, so after such a rebase this predicate keeps a view over a texture
    // the device was told to stop keeping resident. Narrow, upstream-inherited, recorded not
    // fixed; internal architectureand tests test.
    //
    // Note: this shipped path runs only under _imageView->_lock — the
    // unlocked fast path in getMTLTexture() is pointer-equality only — and the cached side of
    // the equivalence compare is the surface ID RECORDED AT PUBLISH (_mtlTextureBaseSurfID),
    // never a message to cachedBase: with sweepRotatedViews() actually freeing outgoing pairs,
    // messaging a recorded base pointer is a use-after-free waiting for a stale reader. Only the
    // INCOMING texture — live in the caller's hand — is ever dereferenced here. The lock makes
    // the {base, surfID} pair coherent without atomics.
    //
    // The fallback also no longer carries boundedness on its own (it used to be
    // the only thing bounding _rotatedViews against repeated same-surface re-wraps; the sweep
    // now bounds every non-swapchain shape), so narrowing it is
    // straightforward once multi-planar plane-ID matching is verified.
    if (mvkImageViewNoSurfEquiv()) { return false; }   // fault-injection check: kill the clause, pointer-only
    uint32_t cachedID = _mtlTextureBaseSurfID;
    uint32_t incomingID = mvkGetMTLTextureIOSurfaceID(mtlTexture);
    if (cachedID && incomingID) {
        // Narrowed: same surface and same plane. Two textures over
        // different planes of one multi-planar surface report the SAME IOSurfaceGetID
        // (measured: both planes of a 420v surface report ID 255),
        // and a cross-plane match is different memory in a different format — not the benign
        // same-memory re-wrap this clause exists to recognise. iosurfacePlane is only
        // meaningful when the texture has a surface, which both sides do here (IDs nonzero).
        bool same = (cachedID == incomingID) && (_mtlTextureBaseSurfPlane == mtlTexture.iosurfacePlane);
        if (same && mvkPresentObsPath() && t_mvkPendingViewObsRec) {
            // The positive witness for the equiv gates: a bare "0 derives" cannot tell a
            // working equivalence from a probe that never reached this clause; this can.
            mvkImageViewObsFormatR(t_mvkPendingViewObsRec->buffer(), "hit", this, _planeIndex, mtlTexture, _mtlPixFmt,
                                   _imageView->_image->getIsSwapchainImage(), _rotatedViews.size(),
                                   usesHeapAliasView());
        }
        return same;
    }

    return false;
}

void MVKImageViewPlane::initializeMTLTexture(id<MTLTexture> mtlTexture) {
    MVKAssert(mtlTexture, "Attempting to initialize an MVKImageViewPlane with a nil MTLTexture.");
    if ( !mtlTexture ) { return; }

    if (mtlTexture.storageMode != MTLStorageModeMemoryless) {
        getDevice()->getLiveResources().add(mtlTexture);
    }
    _mtlTexture.store(mtlTexture, std::memory_order_relaxed);

    propagateDebugName();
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
    if (image->getIsSwapchainImage()) {
        if (pIs2dViewOf3d)     { *pIs2dViewOf3d = false; }
        if (pIsBlockTexelView) { *pIsBlockTexelView = false; }
        return false;
    }
    const bool is2dViewOf3d = _imageView->getIs2dViewOf3d();
    const bool imageCompressed = getPixelFormats()->getFormatType(image->getVkFormat()) == kMVKFormatCompressed;
    const bool viewCompressed = getPixelFormats()->getFormatType(_mtlPixFmt) == kMVKFormatCompressed;
    const bool isBlockTexelView = image->_isBlockTexelViewCompatible && imageCompressed && !viewCompressed;
    if (pIs2dViewOf3d)     { *pIs2dViewOf3d = is2dViewOf3d; }
    if (pIsBlockTexelView) { *pIsBlockTexelView = isBlockTexelView; }
    return is2dViewOf3d || isBlockTexelView;
}

id<MTLTexture> MVKImageViewPlane::newMTLTextureFromBaseMTLTexture(id<MTLTexture> baseMTLTexture,
                                                                  MVKDeferredPlaneWarning* pDeferredWarning) {
    MVKAssert(baseMTLTexture, "Attempting to create an MTLTexture view from a nil base texture.");
    if ( !baseMTLTexture ) { return nil; }

    auto* image = _imageView->_image;
    id<MTLTexture> mtlTex = baseMTLTexture;

    id<MTLTexture> aliasTex = nil;
    NSRange levelRange = NSMakeRange(_imageView->_subresourceRange.baseMipLevel, _imageView->_subresourceRange.levelCount);
    NSRange sliceRange = NSMakeRange(_imageView->_subresourceRange.baseArrayLayer, _imageView->_subresourceRange.layerCount);

    // Support 2D views of 3D textures and block texel views using memory aliasing.
    bool is2dViewOf3d = false, isBlockTexelView = false;
    if (usesHeapAliasView(&is2dViewOf3d, &isBlockTexelView)) {
        const auto heapAllocation = image->getHeapAllocation(_planeIndex);
        // ⚠ A REAL RETURN, NOT JUST AN ASSERT. MVKAssert is log-only under NDEBUG (Release
        // defines it — project.pbxproj), so previously this fell straight through to
        // `heapAllocation->heap` and dereferenced null. Measured reachable through plain core
        // Vulkan on Apple Silicon: a 3D VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT image with
        // TRANSIENT_ATTACHMENT usage bound to LAZILY_ALLOCATED memory. That memory is
        // MTLStorageModeMemoryless, and ensureMTLHeap() returns true WITHOUT creating a heap for
        // any storage mode that is not Private or Shared on Apple silicon
        // (MVKDeviceMemory.mm) — while vkCreateImage's placementHeaps guard checks only
        // that the FEATURE exists, so the image is created and the plane's own assert at :143
        // logs and continues. First render through a 2D view of it: SIGSEGV (exit 139).
        // Nil is the honest answer — there is no heap to alias — and the caller already treats a
        // nil derive as "no view this time".
        MVKAssert(heapAllocation, "Attempting to create a memory-aliased texture without a placement heap");
        if ( !heapAllocation && !mvkImageViewNoHeapGuard() ) { return nil; }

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
        //
        // ⚠ : THE MUTATED DESCRIPTOR IS QUERIED BEFORE IT IS PLACED. Everything above rewrote
        // `mtlTexDesc` — uncompressed pixelFormat, BLOCK-COUNT width/height, mipmapLevelCount 1,
        // arrayLength 1 — and this call used to hand that descriptor and a computed offset straight
        // to Metal without ever asking `heapTextureSizeAndAlignWithDescriptor:` about it. MTLHeap.h
        // states the contract for this exact selector (SDK MacOSX26.5, :246): "Behavior is undefined
        // if `offset + requiredSize > heap.size` and `offset % requiredAlignment != 0`". made
        // the BASE placement obey it; this site had neither half, nor a null check.
        //
        // ⚠ WHICH HALF ACTUALLY BITES, MEASURED — tests, bare Metal, no driver,
        // BOTH slices, 3,164 cells, identical answers: the ALIGNMENT half is never violated (every
        // accumulated offset is a multiple of the view descriptor's alignment), and the SIZE half is
        // violated in 20 cells, every one of which makes Metal return nil.
        //
        // The route is MVKImagePlane::initSubresources()'s placement-heap recurrence. Per layer it
        // accumulates Metal's per-LEVEL sizes plus, on Apple GPUs, a padding corner tile
        // (`levelSizeAndAlign.size += levelSizeAndAlign.align`); the LAYER STRIDE, though, is
        // `layerSizeAndAlign.size` — Metal's size for a one-layer descriptor, which contains no such
        // padding. For a 320x320 BC1 image with 4 mips and 3 layers on Apple9 the two disagree by
        // 10,240 bytes (Metal: base 442368 = 3 x layer 147456; driver: per-layer total 157696), so
        // `layout.offset(mip 2, layer 2)` is 442368 — exactly the end of the allocation — and
        // `(mip 3, layer 2)` is 450560, past it. Both are perfectly ALIGNED and both are outside.
        // ⚠ THAT UNDERLYING ARITHMETIC DISAGREEMENT IS A SEPARATE, REGISTERED ITEM . Repairing
        // the recurrence would move the aliasing of every block-texel and 2D-view-of-3D image and
        // needs its own measurement; this hunk is the contract check registered.
        //
        // ⚠ REACHABLE BY A CONFORMING APPLICATION, WITH NO KNOB — unlike . Measured on the
        // pre-fix dylib through plain Vulkan, both slices (tests
        // placement alias tests): the views at those two cells are silently lost — `mtlTex` becomes nil,
        // `newTextureViewWithPixelFormat:` returns nil, the caller treats it as "no view this time",
        // and no message, VkResult or Metal error says so. ⚠ AND UNDER METAL API VALIDATION THE
        // SAME CALL KILLS THE PROCESS: with MTL_DEBUG_LAYER=1 the run dies with exit 134 and
        // "-[MTLDebugHeap validateOffset:withRequirements:]:293: failed assertion `Offset Validation
        // / Cannot place resource at offset 442368 extending beyond the heap size 442368 (resource
        // size 8192)'". That abort is the behaviour this refusal removes.
        //
        // ⚠ REFUSE, DO NOT ROUND, for own recorded reason: this offset NAMES WHERE THE
        // IMAGE'S MEMORY IS. And there is no fallback that keeps the view: the alias exists BECAUSE
        // Metal's newTextureViewWithPixelFormat: cannot reinterpret a compressed texture as an
        // uncompressed one, so a non-aliased texture of the view's shape would not be the image's
        // memory — writes through it would not reach the base and reads would not see the base's
        // texels. Declining costs the view and leaves the plane in exactly the state a device
        // WITHOUT placement heaps is already in (the nil-heap early return above), which the caller
        // already handles; the difference this hunk makes is that the driver now SAYS so.
        //
        // ⚠ THE SIZE BOUND IS THE IMAGE'S OWN SPAN, NOT JUST heap.size, and that is deliberate.
        // MTLHeap.h's bound is the heap, but a VkDeviceMemory can back several images: an alias that
        // stays inside the heap while leaving [heapAllocation->offset, +size) would silently name
        // ANOTHER image's bytes, which Metal cannot object to. The image span is inside the heap by
        // construction (the base placement succeeded, so Metal already validated it), so checking the
        // span implies the header's bound; heap.size is checked too because it costs nothing and
        // makes the message able to name either.
        const NSUInteger aliasOffset = (NSUInteger)(heapAllocation->offset + relativeAliasOffset);
        const MTLSizeAndAlign aliasSizeAlign = [image->getMTLDevice()
                                                heapTextureSizeAndAlignWithDescriptor: mtlTexDesc];
        id<MTLHeap> aliasHeap = heapAllocation->heap;
        const NSUInteger aliasEnd   = aliasOffset + aliasSizeAlign.size;
        const NSUInteger imgSpanEnd = (NSUInteger)(heapAllocation->offset + heapAllocation->size);
        const bool aliasMisaligned  = (aliasSizeAlign.align != 0) &&
                                      ((aliasOffset % aliasSizeAlign.align) != 0);
        const bool aliasOverruns    = (aliasEnd > imgSpanEnd) || (aliasEnd > aliasHeap.size);

        if ((aliasMisaligned || aliasOverruns) && !mvkImageViewNoAliasPlaceGuard()) {
            if (pDeferredWarning) {
                pDeferredWarning->obj = this;
                snprintf(pDeferredWarning->text, sizeof(pDeferredWarning->text),
                         "VkImage %p: declining a view-alias placement at heap offset %llu for a"
                         " %llu-byte view texture (alignment %llu): it %s. The image's allocation"
                         " is [%llu, %llu) in a %llu-byte heap. Placing there is undefined per"
                         " MTLHeap.h and returns nil in practice, so this image view has no Metal"
                         " texture: reads through it come back as zeros and writes through it are"
                         " dropped.", image,
                         (unsigned long long)aliasOffset,
                         (unsigned long long)aliasSizeAlign.size,
                         (unsigned long long)aliasSizeAlign.align,
                         aliasMisaligned ? "is not a multiple of that alignment"
                                         : "would extend past the end of the image's own memory",
                         (unsigned long long)heapAllocation->offset,
                         (unsigned long long)imgSpanEnd,
                         (unsigned long long)aliasHeap.size);
            }
        } else {
            aliasTex = [aliasHeap newTextureWithDescriptor: mtlTexDesc offset: aliasOffset];
            // ⚠ AND THE RESULT IS NULL-CHECKED, for reason restated one level down: Metal
            // returns nil for reasons this driver does not model, and a nil here is otherwise
            // completely silent — `mtlTex = aliasTex` then messages nil for the view derive and the
            // caller reads "no view this time" with nothing to explain it.
            if ( !aliasTex && pDeferredWarning ) {
                pDeferredWarning->obj = this;
                snprintf(pDeferredWarning->text, sizeof(pDeferredWarning->text),
                         "VkImage %p: the view-alias placement returned nil at heap offset %llu"
                         " (alignment %llu, size %llu). This image view has no Metal texture.",
                         image,
                         (unsigned long long)aliasOffset,
                         (unsigned long long)aliasSizeAlign.align,
                         (unsigned long long)aliasSizeAlign.size);
            }
        }

        [mtlTexDesc release]; // temp release

        mtlTex = aliasTex;
    }

    id<MTLTexture> texView = nil;
#if MVK_XCODE_27 && !MVK_OS_SIMULATOR
    bool usedMinLodDesc = false;
    if (_imageView->_minLod > 0.0f && getMetalFeatures().textureViewMinLOD) {
        if (@available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, *)) {
            usedMinLodDesc = true;
            MTLTextureViewDescriptor* vd = [MTLTextureViewDescriptor new];
            vd.pixelFormat = _mtlPixFmt;
            vd.textureType = _imageView->_mtlTextureType;
            vd.levelRange = levelRange;
            vd.sliceRange = sliceRange;
            if (_useNativeSwizzle) {
                vd.swizzle = mvkMTLTextureSwizzleChannelsFromVkComponentMapping(_componentSwizzle);
            }
            if ([vd respondsToSelector: @selector(setMinLOD:)]) {
                float mtlMinLod = isBlockTexelView
                    ? std::max(0.0f, _imageView->_minLod - (float)_imageView->_subresourceRange.baseMipLevel)
                    : _imageView->_minLod;
                vd.minLOD = mtlMinLod;
            }
            texView = [mtlTex newTextureViewWithDescriptor: vd];    // retained
            [vd release];
        }
    }
    if ( !usedMinLodDesc ) {
#endif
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
#if MVK_XCODE_27 && !MVK_OS_SIMULATOR
    }
#endif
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
    _mtlTexture.store(nil, std::memory_order_relaxed);
    _mtlTextureBase.store(nil, std::memory_order_relaxed);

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
            !_useNativeSwizzle &&
            _imageView->_minLod == 0.0f) {
            _useMTLTextureView = false;
        }
    } else {
        _useMTLTextureView = false;
    }

    // Present-order observability rider: mark any non-identity view of a swapchain image.
    // Zero V records across a leg means the app never exercises the rotated-view class,
    // which mechanistically explains a null from the swapview rotation fix.
    if (_useMTLTextureView && _imageView->_image && _imageView->_image->getIsSwapchainImage()) {
        if (const char* obsPath = mvkPresentObsPath()) {
            mvkAppendPresentObsFmt(obsPath, "V non-identity swapchain view: fmt=%u type=%d swizzle=%d\n",
                                   (unsigned)_mtlPixFmt, (int)_imageView->_mtlTextureType, (int)_useNativeSwizzle);
        }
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

// ⚠ NOT A FREE, despite upstream's name for it. _rotatedViews owns every view this plane derives,
// so _mtlTexture is only ever an alias into it and dropping the alias is the whole operation.
// Upstream v1.4.2 frees here instead; that cost 23 dEQP use_after_copy cases, because an in-flight
// command buffer may still be reading the view being stepped off. Everything is freed together at
// destruction, which is the only moment no command buffer can still reference these views.
void MVKImageViewPlane::releaseMTLTexture() {
	if (mvkImageViewFreeOnRelease()) {
		// Upstream v1.4.2's body, verbatim but for the atomic accessors. _rotatedViews still owns
		// the same +1, so this frees a view the container will release again at destruction.
		if (id<MTLTexture> tex = _mtlTexture.load(std::memory_order_relaxed)) {
			if (tex.storageMode != MTLStorageModeMemoryless) { getDevice()->getLiveResources().remove(tex); }
			@synchronized (getMTLDevice()) { [tex release]; }
			uint64_t seq = _cacheSeq.load(std::memory_order_relaxed);
			_cacheSeq.store(seq + 1, std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_seq_cst);
			_mtlTextureBase.store(nil, std::memory_order_release);
			_mtlTexture.store(nil, std::memory_order_release);
			_mtlTextureResourceID.store(0, std::memory_order_release);
			_mtlTexelBufferGPUAddress.store(0, std::memory_order_release);
			_cacheSeq.store(seq + 2, std::memory_order_release);
		}
		return;
	}
	uint64_t seq = _cacheSeq.load(std::memory_order_relaxed);
	_cacheSeq.store(seq + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	_mtlTextureBase.store(nil, std::memory_order_release);	// readers stop matching first...
	_mtlTexture.store(nil, std::memory_order_release);		// ...then the alias goes
	_mtlTextureResourceID.store(0, std::memory_order_release);
	_mtlTexelBufferGPUAddress.store(0, std::memory_order_release);
	_mtlTextureBaseSurfID = 0;	// hygiene: the nil base above already short-circuits the
	_mtlTextureBaseSurfPlane = 0;	// predicate, so a stale ID/plane could never be read against it
	_cacheSeq.store(seq + 2, std::memory_order_release);
}

MVKImageViewPlane::~MVKImageViewPlane() {
	// Frees whatever sweepRotatedViews() has not already reclaimed: every parked pair for a
	// swapchain plane (which never sweeps), the single current pair for a swept one.
	// releaseMTLTexture() just drops the alias; the loop then releases both halves of every
	// remaining entry — the view and the base retained with it.
	releaseMTLTexture();
	for (auto& pv : _rotatedViews) {
		if (pv.view && pv.view.storageMode != MTLStorageModeMemoryless) {
			getDevice()->getLiveResources().remove(pv.view);
		}
		@synchronized (getMTLDevice()) {
			[pv.view release];
			[pv.base release];			// the base key, retained when the entry was made
		}
	}
	_rotatedViews.clear();
}


#pragma mark -
#pragma mark MVKImageView

id<MTLTexture> MVKImageView::tryRetainMetalFXMTLTexture(uint8_t planeIndex, uint64_t* outBackingEpoch) {
	if (outBackingEpoch) { *outBackingEpoch = 0u; }
	if (planeIndex >= _planes.size() || !_planes[planeIndex] || !_image) { return nil; }
	if (!_planes[planeIndex]->_useMTLTextureView) {
		if (_image->getIsSwapchainImage()) {
			id<MTLTexture> tex = static_cast<MVKSwapchainImage*>(_image)->tryRetainCurrentMTLTexture(nullptr);
			if (tex && outBackingEpoch) { *outBackingEpoch = _image->getMetalFXBackingEpoch(); }
			return tex;
		}
		return _image->tryRetainPlaneMTLTexture(_planes[planeIndex]->_planeIndex, outBackingEpoch);
	}
	for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
		const uint64_t epochBefore = _image->getMetalFXBackingEpoch();
		(void)getMTLTexture(planeIndex);	// unlocked: materializes memoryless / refreshes view
		id<MTLTexture> retained = nil;
		uint64_t epochAfter = 0u;
		{
			std::lock_guard<std::mutex> lock(_lock);
			id<MTLTexture> cur = _planes[planeIndex]->_mtlTexture.load(std::memory_order_acquire);
			epochAfter = _image->getMetalFXBackingEpoch();
			if (cur && epochAfter == epochBefore) {
				retained = [cur retain];
			}
		}
		if (retained) {
			if (outBackingEpoch) { *outBackingEpoch = epochAfter; }
			return retained;
		}
	}
	return nil;
}

void MVKImageView::prewarmAcquiredSwapchainDrawable() {
	if (_image && _image->getIsSwapchainImage()) {
		id<MTLTexture> tex = static_cast<MVKSwapchainImage*>(_image)->tryRetainCurrentMTLTexture(nullptr, /*onlyIfAcquired=*/true, nullptr);
		[tex release];
	}
}

bool MVKImageView::tryResolveCurrentSwapchainTexture(uint8_t planeIndex, id<MTLTexture>* outRetainedTex, MTLResourceID* outResID, uint64_t* outBufAddr, bool* outUnacquired) {
	if (outRetainedTex) { *outRetainedTex = nil; }
	if (outResID) { *outResID = MTLResourceID{0}; }
	if (outBufAddr) { *outBufAddr = 0; }
	if (outUnacquired) { *outUnacquired = false; }

	bool useView = false;
	MVKSwapchainImage* swapImg = nullptr;
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (planeIndex >= _planes.size() || !_planes[planeIndex] || !_image || !_image->getIsSwapchainImage()) {
			return false;
		}
		useView = _planes[planeIndex]->_useMTLTextureView;
		swapImg = static_cast<MVKSwapchainImage*>(_image);
	}

	// Phase 2: resolve acquired drawable or headless texture with zero MVK locks held.
	id<MTLTexture> baseTex = swapImg->tryRetainCurrentMTLTexture(nullptr, /*onlyIfAcquired=*/true, outUnacquired);
	if (!baseTex) {
		return false;
	}

	// Phase 3: identity fast path or derived view, re-checking detachment under _lock.
	if (!useView) {
		bool alive = false;
		{
			std::lock_guard<std::mutex> lock(_lock);
			alive = (planeIndex < _planes.size() && _planes[planeIndex] != nullptr) &&
			        !swapImg->isSwapchainDetached();
		}
		if (!alive) {
			[baseTex release];
			return false;
		}
		if (outResID || outBufAddr) {
			mvkExtractMTLTextureGPUHandles(baseTex, outResID, outBufAddr);
		}
		if (outRetainedTex) {
			*outRetainedTex = baseTex;
		} else {
			[baseTex release];
		}
		return true;
	}

	id<MTLTexture> viewTex = nil;
	{
		MVKDeferredPlaneWarning aliasWarn;
		MVKDeferredPresentObsRecord obsRec{ mvkPresentObsPath(), nullptr };
		std::lock_guard<std::mutex> lock(_lock);
		if (planeIndex < _planes.size() && _planes[planeIndex] != nullptr &&
		    !swapImg->isSwapchainDetached()) {
			_planes[planeIndex]->resolveMTLTextureForBaseLocked(baseTex, &viewTex, outResID, outBufAddr, aliasWarn, obsRec);
			if (viewTex) { [viewTex retain]; }
		}
	}
	[baseTex release];
	if (!viewTex) {
		if (outResID) { *outResID = MTLResourceID{0}; }
		if (outBufAddr) { *outBufAddr = 0; }
		return false;
	}
	if (outRetainedTex) {
		*outRetainedTex = viewTex;
	} else {
		[viewTex release];
	}
	return true;
}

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
	if (_device) { _device->purgeDescriptorBufferIOSurfaceView(this); }
	if (_metalFXRegistrySlot.load(std::memory_order_acquire) != ~0u && _device) {
		if (auto* mfx = _device->getMetalFXManagerIfExists()) {
			mfx->unregisterImageView(this);
		} else {
			_metalFXRegistrySlot.store(~0u, std::memory_order_release);
		}
	}
	MVKSmallVector<MVKImageViewPlane*, 3> planesToDestroy;
	{
		lock_guard<mutex> lock(_lock);
		planesToDestroy.swap(_planes);
	}
	mvkDestroyContainerContents(planesToDestroy);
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
static bool mvkSamplerReductionTestKeepAniso() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool keep = mvkTestKnobOn(getenv("MVK_SAMPLERREDUCTION_TEST_KEEP_ANISO"));
	return keep;
#else
	return false;
#endif
}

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
	if (!_record.isNonZero() && getMetalFeatures().samplerMipLodBias) {
		mtlSampDesc.lodBiasMVK = pCreateInfo->mipLodBias;
	}
	mtlSampDesc.lodMinClamp = pCreateInfo->minLod;
	mtlSampDesc.lodMaxClamp = pCreateInfo->maxLod;
	const bool neutralizeAniso = !mvkSamplerReductionTestKeepAniso() && ((_record.y & 3u) != 0u) && pCreateInfo->anisotropyEnable;
	mtlSampDesc.maxAnisotropy = (pCreateInfo->anisotropyEnable && !neutralizeAniso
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

#if MVK_XCODE_26
	if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
		if (!_record.isNonZero() && getPhysicalDevice()->getMTLDeviceCapabilities().supportsSamplerReduction) {
			for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
					const auto* reductionInfo =
						(const VkSamplerReductionModeCreateInfo*)next;
					mtlSampDesc.reductionModeMVK =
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

static constexpr uint32_t mvkPackSamplerLodField(float v) {
	if (!(v > 0.0f)) { return 0u; }
	if (v >= 256.0f) { return 4u * 16383u; }
	const uint32_t u = static_cast<uint32_t>(64.0f * v);
	const uint32_t steps = (u < 16383u) ? u : 16383u;
	return 4u * steps;
}

static constexpr MVKSamplerRecord mvkPackSamplerRecord(bool usesSamplerRecords,
													   bool emulatesLodBias,
													   VkSamplerReductionMode vkRedMode,
													   bool hasYcbcrConversion,
													   VkBool32 compareEnable,
													   VkFilter magFilter,
													   VkFilter minFilter,
													   VkSamplerMipmapMode mipmapMode,
													   VkBool32 unnormalizedCoordinates,
													   VkSamplerAddressMode addressModeU,
													   VkSamplerAddressMode addressModeV,
													   VkSamplerAddressMode addressModeW,
													   float minLod,
													   float maxLod,
													   float mipLodBias) {
	const bool hasLinearFilter = (magFilter == VK_FILTER_LINEAR) ||
								 (minFilter == VK_FILTER_LINEAR) ||
								 (mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR);
	uint32_t mode = 0u;
	if (usesSamplerRecords && !compareEnable && !hasYcbcrConversion && hasLinearFilter) {
		if (vkRedMode == VK_SAMPLER_REDUCTION_MODE_MIN) {
			mode = 1u;
		} else if (vkRedMode == VK_SAMPLER_REDUCTION_MODE_MAX) {
			mode = 2u;
		}
	}

	const float clampedBias = !(mipLodBias == mipLodBias)
		? 0.0f
		: (mipLodBias < -15.999f ? -15.999f : (mipLodBias > 15.999f ? 15.999f : mipLodBias));
	const int16_t rawBiasField = static_cast<int16_t>(4 * static_cast<int32_t>(64.0f * clampedBias));
	const int16_t biasField = ((mode != 0u || emulatesLodBias) && !compareEnable && !hasYcbcrConversion && rawBiasField != 0)
		? rawBiasField
		: 0;

	if (mode == 0u && biasField == 0) {
		return {0u, 0u};
	}

	const uint32_t minField = mvkPackSamplerLodField(minLod);
	const uint32_t maxField = (mvkPackSamplerLodField(maxLod) > minField) ? mvkPackSamplerLodField(maxLod) : minField;
	MVKSamplerRecord rec;
	rec.x = minField | (maxField << 16);
	rec.y = mode
		  | ((magFilter == VK_FILTER_LINEAR ? 1u : 0u) << 2)
		  | ((minFilter == VK_FILTER_LINEAR ? 1u : 0u) << 3)
		  | ((mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? 1u : 0u) << 4)
		  | ((unnormalizedCoordinates ? 1u : 0u) << 5)
		  | ((static_cast<uint32_t>(addressModeU) & 7u) << 6)
		  | ((static_cast<uint32_t>(addressModeV) & 7u) << 9)
		  | ((static_cast<uint32_t>(addressModeW) & 7u) << 12)
		  | (static_cast<uint32_t>(static_cast<uint16_t>(biasField)) << 16);
	return rec;
}

static_assert(mvkPackSamplerRecord(true, false, VK_SAMPLER_REDUCTION_MODE_MAX, false, VK_FALSE,
								   VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   0.0f, 13.0f, 0.0f) == MVKSamplerRecord{0x0D000000u, 0x0000248Eu},
			  "MVKSamplerRecord worked example mismatch");
static_assert((mvkPackSamplerRecord(true, false, VK_SAMPLER_REDUCTION_MODE_MIN, false, VK_FALSE,
									VK_FILTER_LINEAR, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									0.0f, VK_LOD_CLAMP_NONE, -1.5f).x & 0xFFFF0000u) == 0xFFFC0000u,
			  "MVKSamplerRecord VK_LOD_CLAMP_NONE packing mismatch");
static_assert((mvkPackSamplerRecord(true, false, VK_SAMPLER_REDUCTION_MODE_MIN, false, VK_FALSE,
									VK_FILTER_LINEAR, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									VK_SAMPLER_ADDRESS_MODE_REPEAT,
									0.0f, VK_LOD_CLAMP_NONE, -1.5f).y >> 16) == 0xFE80u,
			  "MVKSamplerRecord negative mipLodBias packing mismatch");
static_assert(!mvkPackSamplerRecord(true, false, VK_SAMPLER_REDUCTION_MODE_MAX, false, VK_FALSE,
									VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
									VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
									VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
									VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
									0.0f, 13.0f, 0.0f).isNonZero(),
			  "All-NEAREST MIN/MAX sampler must produce a zero record");
static_assert(mvkPackSamplerRecord(true, false, VK_SAMPLER_REDUCTION_MODE_MAX, false, VK_FALSE,
								   VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   0.0f, 13.0f, 0.0f).loweringMask(false, true) == kMVKSamplerLowerReduction,
			  "MIN/MAX loweringMask(false, true) must select reduction only");
static_assert(mvkPackSamplerRecord(true, true, VK_SAMPLER_REDUCTION_MODE_MAX, false, VK_FALSE,
								   VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_FALSE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
								   0.0f, 13.0f, 1.0f).loweringMask(true, true) == kMVKSamplerLowerBoth,
			  "Combined MIN/MAX + mipLodBias loweringMask(true, true) must select both");

MVKSampler::MVKSampler(MVKDevice* device, const VkSamplerCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
    _ycbcrConversion = NULL;
	VkSamplerReductionMode vkReductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO_KHR: {
				const VkSamplerYcbcrConversionInfoKHR* sampConvInfo = (const VkSamplerYcbcrConversionInfoKHR*)next;
				_ycbcrConversion = (MVKSamplerYcbcrConversion*)(sampConvInfo->conversion);
				break;
			}
			case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO: {
				// On Apple10+ with macOS/iOS 26+, native sampler reduction is applied via
				// MTLSamplerDescriptor.reductionMode unless shader emulation overrides it.
				// Below Apple10, MTLSamplerDescriptor.reductionMode is silently inert in Metal
				// (measured in tests), so MIN/MAX reduction is
				// fulfilled in shaders via MVKSamplerRecord when device->usesSamplerRecords() is
				// active, and left at weighted-average when the feature was not enabled.
				const auto* reductionInfo = (const VkSamplerReductionModeCreateInfo*)next;
				vkReductionMode = reductionInfo->reductionMode;
				break;
			}
			default:
				break;
		}
	}

	_record = mvkPackSamplerRecord(device->usesSamplerReductionLowering(),
								   device->usesSamplerLodBiasLowering(),
								   vkReductionMode,
								   _ycbcrConversion != nullptr,
								   pCreateInfo->compareEnable,
								   pCreateInfo->magFilter,
								   pCreateInfo->minFilter,
								   pCreateInfo->mipmapMode,
								   pCreateInfo->unnormalizedCoordinates,
								   pCreateInfo->addressModeU,
								   pCreateInfo->addressModeV,
								   pCreateInfo->addressModeW,
								   pCreateInfo->minLod,
								   pCreateInfo->maxLod,
								   pCreateInfo->mipLodBias);

	_requiresConstExprSampler = (pCreateInfo->compareEnable && !getMetalFeatures().depthSampleCompare) || _ycbcrConversion;

	@autoreleasepool {
		MTLSamplerDescriptor* mtlSampDesc = [newMTLSamplerDescriptor(pCreateInfo) autorelease];
		auto mtlDev = getMTLDevice();
		@synchronized (mtlDev) {
			_mtlSamplerState = [mtlDev newSamplerStateWithDescriptor: mtlSampDesc];
		}
	}

	if (_record.isNonZero()) {
		device->noteSamplerLoweringCreated(
			_record.loweringMask(device->usesSamplerLodBiasLowering(),
			                     device->usesSamplerReductionLowering()));
		const uint32_t redMode = _record.y & 3u;
		if (redMode != 0u) {
			device->warnSamplerReductionEmulationUse(redMode);
		}
		if ((_record.y >> 16) != 0u) {
			device->noteSamplerLodBiasEmulated(pCreateInfo->mipLodBias);
		}
		MVKLogDebug("Emulated VkSampler created: record=(0x%08x, 0x%08x) mode=%u minLod=%.3f maxLod=%.3f bias=%.3f.",
					_record.x, _record.y, redMode,
					pCreateInfo->minLod, pCreateInfo->maxLod, pCreateInfo->mipLodBias);
	} else if (!getMetalFeatures().samplerMipLodBias &&
			   pCreateInfo->mipLodBias != 0.0f &&
			   (pCreateInfo->mipLodBias == pCreateInfo->mipLodBias)) {
		device->warnSamplerLodBiasDropped(pCreateInfo->mipLodBias);
	}

	device->getLiveResources().add(_mtlSamplerState);
	_gpuResourceID = _mtlSamplerState ? _mtlSamplerState.gpuResourceID : MTLResourceID{0};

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
