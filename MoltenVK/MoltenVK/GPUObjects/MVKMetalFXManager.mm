/*
 * MVKMetalFXManager.mm
 *
 * Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
 * SPDX-License-Identifier: Apache-2.0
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

#include "MVKMetalFXManager.h"
#include "MVKBuffer.h"
#include "MVKCommandBuffer.h"
#include "MVKDevice.h"
#include "MVKImage.h"
#include "MVKPixelFormats.h"
#include "MVKQueue.h"
#include "MVKTestKnobs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>

#if MVK_USE_METALFX
#include <dlfcn.h>
#import <objc/message.h>
#import <MetalFX/MTLFXTemporalScaler.h>
#import <MetalFX/MTLFXSpatialScaler.h>
#endif

#pragma clang diagnostic error "-Wunguarded-availability-new"


#pragma mark -
#pragma mark Process-Global MetalFX Framework Loader

#if MVK_USE_METALFX
struct MVKMetalFXFrameworkClasses {
	Class temporalDescClass = Nil;
	Class spatialDescClass = Nil;
};
static MVKMetalFXFrameworkClasses sMetalFXClasses;
#endif

void mvkEnsureMetalFXFrameworkLoaded() {
#if MVK_USE_METALFX
	static std::once_flag sOnce;
	std::call_once(sOnce, [] {
		dlopen("/System/Library/Frameworks/MetalFX.framework/MetalFX", RTLD_LAZY | RTLD_LOCAL);
		sMetalFXClasses.temporalDescClass = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
		sMetalFXClasses.spatialDescClass = NSClassFromString(@"MTLFXSpatialScalerDescriptor");
	});
#endif
}


#pragma mark -
#pragma mark Constants & Helper MSL Kernels

#if MVK_USE_METALFX
static constexpr uint8_t kMVKMetalFXOptAutoExposure      = (1u << 0);
static constexpr uint8_t kMVKMetalFXOptInputContentProps = (1u << 1);
static constexpr uint8_t kMVKMetalFXOptHighResMV         = (1u << 2);
static constexpr uint8_t kMVKMetalFXOptJitteredMV        = (1u << 3);
static constexpr uint8_t kMVKMetalFXOptReactiveEnabled   = (1u << 4);
#endif

static NSString* const kMVKMetalFXHelperShaderSrc = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MVKMetalFXExposureParams {
	float exposureScale;
	float pad[3];
};

kernel void mvkMetalFXConvertExposure1x1(
	texture2d<float, access::read> srcExp [[texture(0)]],
	texture2d<half, access::write> dstExp [[texture(1)]],
	constant MVKMetalFXExposureParams& p  [[buffer(0)]],
	uint2 gid                             [[thread_position_in_grid]])
{
	if (gid.x > 0u || gid.y > 0u) { return; }
	float raw = srcExp.read(uint2(0u, 0u)).x * p.exposureScale;
	if (!isfinite(raw) || raw <= 0.0f) { raw = 1.0f; }
	raw = clamp(raw, 6.103515625e-5f, 65504.0f);
	dstExp.write(half4(half(raw), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));
}

struct MVKMetalFXReactiveParams {
	uint2 srcOffset;
	uint2 srcTranspOffset;
	uint2 dstOffset;
	uint2 dispatchExtent;
	uint2 dstExtent;
	uint  channelMode;
	uint  transpIsSingle;
};

kernel void mvkMetalFXExtractReactiveR8(
	texture2d<float, access::read> srcMask   [[texture(0)]],
	texture2d<half, access::write> dstMask   [[texture(1)]],
	texture2d<float, access::read> srcTransp [[texture(2)]],
	constant MVKMetalFXReactiveParams& p     [[buffer(0)]],
	uint2 gid                                [[thread_position_in_grid]])
{
	if (gid.x >= p.dispatchExtent.x || gid.y >= p.dispatchExtent.y) { return; }
	uint2 clampedGid = min(gid, uint2(max(p.dstExtent.x, 1u) - 1u, max(p.dstExtent.y, 1u) - 1u));
	float v = 0.0f;
	if (p.channelMode == 0u || p.channelMode == 2u) {
		float b = srcMask.read(p.srcOffset + clampedGid).x;
		v = isfinite(b) ? clamp(b, 0.0f, 1.0f) : 0.0f;
	}
	if (p.channelMode == 1u || p.channelMode == 2u) {
		float4 t = (p.channelMode == 1u)
		               ? srcMask.read(p.srcOffset + clampedGid)
		               : srcTransp.read(p.srcTranspOffset + clampedGid);
		float tv = 0.0f;
		if (p.transpIsSingle != 0u) {
			tv = isfinite(t.x) ? clamp(t.x, 0.0f, 1.0f) : 0.0f;
		} else {
			float tr = isfinite(t.x) ? t.x : 0.0f;
			float tg = isfinite(t.y) ? t.y : 0.0f;
			float tb = isfinite(t.z) ? t.z : 0.0f;
			tv = clamp(max(tr, max(tg, tb)), 0.0f, 1.0f);
		}
		v = (p.channelMode == 2u) ? max(v, tv) : tv;
	}
	dstMask.write(half4(half(v), 0.0h, 0.0h, 1.0h), p.dstOffset + gid);
}

struct MVKMetalFXPrepareMVParams {
	uint2  srcOffset;
	uint2  srcExtent;
	uint2  dispatchExtent;
	uint2  dstExtent;
	float2 sampleScale;
	float2 jitterSub;
	uint   clampFP16;
	uint   downsample2x2;
};

kernel void mvkMetalFXPrepareMV(
	texture2d<float, access::read>  srcMV [[texture(0)]],
	texture2d<float, access::write> dstMV [[texture(1)]],
	constant MVKMetalFXPrepareMVParams& p [[buffer(0)]],
	uint2 gid                             [[thread_position_in_grid]])
{
	if (gid.x >= p.dispatchExtent.x || gid.y >= p.dispatchExtent.y) { return; }
	uint2 clampedGid = min(gid, uint2(max(p.dstExtent.x, 1u) - 1u, max(p.dstExtent.y, 1u) - 1u));
	float2 xy = float2(0.0f);
	if (p.downsample2x2 != 0u) {
		int2 base = int2(floor((float2(clampedGid) + float2(0.5f)) * p.sampleScale - float2(0.5f)));
		int2 maxC = max(int2(p.srcExtent), int2(1)) - int2(1);
		float bestMag2 = -1.0f;
		for (int dy = 0; dy <= 1; ++dy) {
			for (int dx = 0; dx <= 1; ++dx) {
				int2 c = clamp(base + int2(dx, dy), int2(0), maxC);
				float2 v = srcMV.read(p.srcOffset + uint2(c)).xy;
				if (all(isfinite(v))) {
					float m2 = dot(v, v);
					if (m2 > bestMag2) {
						bestMag2 = m2;
						xy = v;
					}
				}
			}
		}
	} else {
		uint2 rel = uint2(floor((float2(clampedGid) + float2(0.5f)) * p.sampleScale));
		uint2 maxRel = max(p.srcExtent, uint2(1u)) - uint2(1u);
		float2 v = srcMV.read(p.srcOffset + min(rel, maxRel)).xy;
		xy = select(float2(0.0f), v, isfinite(v));
	}
	xy -= p.jitterSub;
	xy = select(float2(0.0f), xy, isfinite(xy));
	if (p.clampFP16 != 0u) {
		xy = clamp(xy, float2(-65504.0f), float2(65504.0f));
	}
	dstMV.write(float4(xy, 0.0f, 0.0f), gid);
}

struct MVKMetalFXRescaleParams {
	uint2 srcOffset;
	uint2 srcExtent;
	uint2 dstOffset;
	uint2 dstExtent;
};

static inline float4 mvkCatmullRomWeights(float f) {
	float f2 = f * f;
	float f3 = f2 * f;
	return float4(-0.5f * f3 + f2 - 0.5f * f,
	               1.5f * f3 - 2.5f * f2 + 1.0f,
	              -1.5f * f3 + 2.0f * f2 + 0.5f * f,
	               0.5f * f3 - 0.5f * f2);
}

kernel void mvkMetalFXCatmullRomUpscale(
	texture2d<float, access::read>  srcColor [[texture(0)]],
	texture2d<float, access::write> dstColor [[texture(1)]],
	constant MVKMetalFXRescaleParams& p      [[buffer(0)]],
	uint2 gid                                [[thread_position_in_grid]])
{
	if (gid.x >= p.dstExtent.x || gid.y >= p.dstExtent.y) { return; }
	float2 scale = float2(p.srcExtent) / float2(max(p.dstExtent, uint2(1u)));
	float2 srcPos = (float2(gid) + float2(0.5f)) * scale - float2(0.5f);
	float2 basePos = floor(srcPos);
	float2 frac = srcPos - basePos;
	float4 wx = mvkCatmullRomWeights(frac.x);
	float4 wy = mvkCatmullRomWeights(frac.y);

	int2 minC = int2(p.srcOffset);
	int2 maxC = int2(p.srcOffset + p.srcExtent) - int2(1);
	float4 acc = float4(0.0f);
	float4 minNeighbor = float4(1e30f);
	float4 maxNeighbor = float4(-1e30f);

	for (int dy = -1; dy <= 2; ++dy) {
		float wRow = (dy == -1) ? wy.x : ((dy == 0) ? wy.y : ((dy == 1) ? wy.z : wy.w));
		for (int dx = -1; dx <= 2; ++dx) {
			float wCol = (dx == -1) ? wx.x : ((dx == 0) ? wx.y : ((dx == 1) ? wx.z : wx.w));
			int2 c = clamp(int2(p.srcOffset) + int2(basePos) + int2(dx, dy), minC, maxC);
			float4 raw = srcColor.read(uint2(c));
			float4 s = select(float4(0.0f), raw, isfinite(raw));
			acc += s * (wRow * wCol);
			if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
				minNeighbor = min(minNeighbor, s);
				maxNeighbor = max(maxNeighbor, s);
			}
		}
	}
	acc = clamp(acc, minNeighbor, maxNeighbor);
	dstColor.write(acc, p.dstOffset + gid);
}
)MSL";

static inline float mvkSanitizeFloat(float v, float fallback) {
	return std::isfinite(v) ? v : fallback;
}

static inline bool mvkIsFloatOrHalfColorType(MVKFormatType ft) {
	return ft == kMVKFormatColorFloat || ft == kMVKFormatColorHalf;
}

static inline bool mvkIsSingleChannelColorFormat(MTLPixelFormat fmt) {
	switch (fmt) {
		case MTLPixelFormatR8Unorm:
#if !MVK_MACOS
		case MTLPixelFormatR8Unorm_sRGB:
#endif
		case MTLPixelFormatR8Snorm:
		case MTLPixelFormatR16Unorm:
		case MTLPixelFormatR16Snorm:
		case MTLPixelFormatR16Float:
		case MTLPixelFormatR32Float:
			return true;
		default:
			return false;
	}
}

static inline bool mvkMTLSwizzleIsIdentity(MTLTextureSwizzleChannels s) {
	return s.red == MTLTextureSwizzleRed &&
	       s.green == MTLTextureSwizzleGreen &&
	       s.blue == MTLTextureSwizzleBlue &&
	       s.alpha == MTLTextureSwizzleAlpha;
}

static inline bool mvkMTLSwizzlesEqual(MTLTextureSwizzleChannels a, MTLTextureSwizzleChannels b) {
	return a.red == b.red &&
	       a.green == b.green &&
	       a.blue == b.blue &&
	       a.alpha == b.alpha;
}

#if MVK_USE_METALFX
static inline uint8_t mvkSpatialColorModeBits(bool isHDR, MTLPixelFormat fmt) {
	if (isHDR) { return 2u; }
	switch (fmt) {
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRG11B10Float:
		case MTLPixelFormatRGB9E5Float:
		case MTLPixelFormatRGBA32Float:
		case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatBGR10A2Unorm:
		case MTLPixelFormatBGR10_XR:
		case MTLPixelFormatBGRA10_XR:
			return 1u;
		default:
			return 0u;
	}
}
#endif

static bool mvkComposeEffectiveSubresource(uint32_t pktBase,
                                           uint32_t viewBase,
                                           uint32_t viewCount,
                                           uint32_t& outEff) {
	if (viewCount == 0u) { return false; }
	if (viewCount == 1u) {
		outEff = viewBase;
		return true;
	}
	if (pktBase >= viewBase && (pktBase - viewBase) < viewCount) {
		outEff = pktBase;
		return true;
	}
	if (pktBase < viewCount) {
		outEff = viewBase + pktBase;
		return true;
	}
	return false;
}

static id<MTLTexture> mvkDerive2DView(id<MTLTexture> curBaseTex,
                                      MTLPixelFormat viewPixFmt,
                                      uint32_t relMip,
                                      uint32_t relLayer,
                                      bool applySwizzle = false,
                                      MTLTextureSwizzleChannels swizzle = MTLTextureSwizzleChannelsDefault) {
	if (!curBaseTex) { return nil; }
	const MTLTextureType t = curBaseTex.textureType;
	if (t != MTLTextureType2D &&
	    t != MTLTextureType2DArray &&
	    t != MTLTextureTypeCube &&
	    t != MTLTextureTypeCubeArray) {
		return nil;
	}
	const uint32_t maxSlices = (t == MTLTextureTypeCube || t == MTLTextureTypeCubeArray)
	                               ? ((uint32_t)curBaseTex.arrayLength * 6u)
	                               : (uint32_t)curBaseTex.arrayLength;
	if (relMip >= (uint32_t)curBaseTex.mipmapLevelCount ||
	    relLayer >= maxSlices) {
		return nil;
	}
	const MTLPixelFormat fmt = (viewPixFmt != MTLPixelFormatInvalid) ? viewPixFmt : curBaseTex.pixelFormat;
	const MTLTextureSwizzleChannels baseSwiz = curBaseTex.swizzle;
	const bool baseHasSwizzle = !mvkMTLSwizzleIsIdentity(baseSwiz);
	const MTLTextureSwizzleChannels targetSwiz = applySwizzle ? swizzle : baseSwiz;
	const bool swizzleMatchesBase = mvkMTLSwizzlesEqual(baseSwiz, targetSwiz);
	if (swizzleMatchesBase &&
	    t == MTLTextureType2D &&
	    curBaseTex.mipmapLevelCount == 1u &&
	    curBaseTex.arrayLength == 1u &&
	    relMip == 0u &&
	    relLayer == 0u &&
	    fmt == curBaseTex.pixelFormat) {
		return [curBaseTex retain];
	}
	if (fmt != curBaseTex.pixelFormat && !(curBaseTex.usage & MTLTextureUsagePixelFormatView)) {
		return nil;
	}
	if (applySwizzle && !mvkMTLSwizzleIsIdentity(swizzle)) {
		return [curBaseTex newTextureViewWithPixelFormat: fmt
		                                     textureType: MTLTextureType2D
		                                          levels: NSMakeRange(relMip, 1u)
		                                          slices: NSMakeRange(relLayer, 1u)
		                                         swizzle: swizzle];
	}
	if (!applySwizzle && baseHasSwizzle) {
		// Per Apple Metal spec, 5-arg newTextureViewWithPixelFormat:...:swizzle: composes the
		// child swizzle with curBaseTex.swizzle (passing Default preserves baseSwiz without
		// double-swizzling baseSwiz o baseSwiz). If a runtime ever resets swizzle to Default,
		// fall back to passing baseSwiz explicitly.
		id<MTLTexture> dv = [curBaseTex newTextureViewWithPixelFormat: fmt
		                                                  textureType: MTLTextureType2D
		                                                       levels: NSMakeRange(relMip, 1u)
		                                                       slices: NSMakeRange(relLayer, 1u)
		                                                      swizzle: MTLTextureSwizzleChannelsDefault];
		if (dv && mvkMTLSwizzleIsIdentity(dv.swizzle)) {
			[dv release];
			dv = [curBaseTex newTextureViewWithPixelFormat: fmt
			                                   textureType: MTLTextureType2D
			                                        levels: NSMakeRange(relMip, 1u)
			                                        slices: NSMakeRange(relLayer, 1u)
			                                       swizzle: baseSwiz];
		}
		return dv;
	}
	return [curBaseTex newTextureViewWithPixelFormat: fmt
	                                     textureType: MTLTextureType2D
	                                          levels: NSMakeRange(relMip, 1u)
	                                          slices: NSMakeRange(relLayer, 1u)];
}

static id<MTLTexture> mvkWrapCroppedSwizzle(MVKCommandEncoder* cmdEncoder,
                                            id<MTLBlitCommandEncoder> cropBlit,
                                            id<MTLTexture> cropTex,
                                            id<MTLTexture> srcTex) {
	if (!cmdEncoder || !cropBlit || !cropTex || !srcTex) { return cropTex; }
	const MTLTextureSwizzleChannels srcSwiz = srcTex.swizzle;
	if (mvkMTLSwizzleIsIdentity(srcSwiz)) { return cropTex; }
	id<MTLTexture> swizView = [cropTex newTextureViewWithPixelFormat: cropTex.pixelFormat
	                                                     textureType: MTLTextureType2D
	                                                          levels: NSMakeRange(0u, 1u)
	                                                          slices: NSMakeRange(0u, 1u)
	                                                         swizzle: srcSwiz];
	if (!swizView) { return cropTex; }
	cmdEncoder->transferRetainedMetalFXTexture(swizView);
	return swizView;
}

static void mvkReleaseObjCList(id<MTLDevice> mtlDev, MVKSmallVector<id, 16>& objs) {
	if (objs.empty()) { return; }
	if (mtlDev) {
		@synchronized (mtlDev) {
			for (size_t i = 0u; i < objs.size(); ++i) { [objs[i] release]; }
		}
	} else {
		for (size_t i = 0u; i < objs.size(); ++i) { [objs[i] release]; }
	}
	objs.clear();
}


#pragma mark -
#pragma mark Collaborator 1: MVKMetalFXTelemetry

#if MVK_ENABLE_TEST_KNOBS
void MVKMetalFXTelemetry::emitIfArmed() {
	if (!obsArmed) { return; }
	if (_emitted.exchange(true, std::memory_order_acq_rel)) { return; }

	char line[512];
	int n = snprintf(
		line, sizeof(line),
		"MFXSTAT eval=%llu temporal=%llu spatial=%llu compute_fb=%llu zero_copy=%llu "
		"proxy_fb=%llu scaler_creations=%llu cache_hits=%llu stale_rejects=%llu "
		"fence_errors=%llu depth_swizzle_errors=%llu consume_misses=%llu\n",
		(unsigned long long)evaluations.load(std::memory_order_relaxed),
		(unsigned long long)temporalFrames.load(std::memory_order_relaxed),
		(unsigned long long)spatialFrames.load(std::memory_order_relaxed),
		(unsigned long long)computeFallbackFrames.load(std::memory_order_relaxed),
		(unsigned long long)zeroCopyHits.load(std::memory_order_relaxed),
		(unsigned long long)proxyFallbacks.load(std::memory_order_relaxed),
		(unsigned long long)scalerCreations.load(std::memory_order_relaxed),
		(unsigned long long)scalerCacheHits.load(std::memory_order_relaxed),
		(unsigned long long)staleViewRejects.load(std::memory_order_relaxed),
		(unsigned long long)unsignaledFenceErrors.load(std::memory_order_relaxed),
		(unsigned long long)depthSwizzleErrors.load(std::memory_order_relaxed),
		(unsigned long long)consumeBankMisses.load(std::memory_order_relaxed));
	if (n <= 0) { return; }
	size_t len = ((size_t)n < sizeof(line)) ? (size_t)n : (sizeof(line) - 1u);
	fwrite(line, 1u, len, stderr);
	fflush(stderr);
}

void MVKMetalFXTelemetry::emitPeriodicIfArmed(uint64_t ev, const MVKMetalFXPacket& pkt) const {
	if (!obsArmed || ev < 256ULL || (ev % 256ULL) != 0ULL) { return; }

	char line[512];
	int n = snprintf(
		line, sizeof(line),
		"MFXSTAT eval=%llu temporal=%llu spatial=%llu compute_fb=%llu zero_copy=%llu "
		"proxy_fb=%llu scaler_creations=%llu cache_hits=%llu stale_rejects=%llu "
		"fence_errors=%llu depth_swizzle_errors=%llu consume_misses=%llu "
		"in=%ux%u out=%ux%u jit=(%.3f,%.3f) mv=(%.2f,%.2f) flags=0x%x reset=%u\n",
		(unsigned long long)ev,
		(unsigned long long)temporalFrames.load(std::memory_order_relaxed),
		(unsigned long long)spatialFrames.load(std::memory_order_relaxed),
		(unsigned long long)computeFallbackFrames.load(std::memory_order_relaxed),
		(unsigned long long)zeroCopyHits.load(std::memory_order_relaxed),
		(unsigned long long)proxyFallbacks.load(std::memory_order_relaxed),
		(unsigned long long)scalerCreations.load(std::memory_order_relaxed),
		(unsigned long long)scalerCacheHits.load(std::memory_order_relaxed),
		(unsigned long long)staleViewRejects.load(std::memory_order_relaxed),
		(unsigned long long)unsignaledFenceErrors.load(std::memory_order_relaxed),
		(unsigned long long)depthSwizzleErrors.load(std::memory_order_relaxed),
		(unsigned long long)consumeBankMisses.load(std::memory_order_relaxed),
		(unsigned)pkt.renderWidth,
		(unsigned)pkt.renderHeight,
		(unsigned)pkt.outputWidth,
		(unsigned)pkt.outputHeight,
		(double)pkt.jitterOffsetX,
		(double)pkt.jitterOffsetY,
		(double)pkt.mvScaleX,
		(double)pkt.mvScaleY,
		(unsigned)pkt.featureCreateFlags,
		((pkt.packetFlags & MVK_METALFX_PKT_FLAG_RESET) != 0u) ? 1u : 0u);
	if (n <= 0) { return; }
	const size_t len = ((size_t)n < sizeof(line)) ? (size_t)n : (sizeof(line) - 1u);
	(void)write(STDERR_FILENO, line, len);
}
#endif


#pragma mark -
#pragma mark Collaborator 2: MVKMetalFXBankStaging

MVKMetalFXBankStaging::MVKMetalFXBankStaging() {
	for (uint32_t b = 0u; b < MVK_METALFX_BANK_COUNT; ++b) {
		BankSlot& bank = _banks[b];
		std::lock_guard<std::mutex> guard(bank.lock);
		bank.seq = 0u;
		bank.pendingDstSetKey = nullptr;
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			bank.tokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
		}
	}
}

void MVKMetalFXBankStaging::stageBank(uint32_t bankIdx,
                                      uint64_t seq,
                                      const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
                                      const void* pendingDstSetKey) {
	if (bankIdx >= MVK_METALFX_BANK_COUNT) { return; }
	BankSlot& bank = _banks[bankIdx];
	std::lock_guard<std::mutex> guard(bank.lock);
	bank.seq = seq;
	bank.pendingDstSetKey = pendingDstSetKey;
	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		bank.tokens[s] = tokens[s];
	}
}

void MVKMetalFXBankStaging::patchBankTokens(uint32_t bankIdx,
                                            uint64_t expectedSeq,
                                            const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
                                            uint8_t slotMask) {
	if (bankIdx >= MVK_METALFX_BANK_COUNT || expectedSeq == 0u || slotMask == 0u) { return; }
	BankSlot& bank = _banks[bankIdx];
	std::lock_guard<std::mutex> guard(bank.lock);
	if (bank.seq != expectedSeq) { return; }
	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		if ((slotMask & (1u << s)) != 0u) {
			bank.tokens[s] = tokens[s];
		}
	}
}

bool MVKMetalFXBankStaging::consumeBank(uint32_t bankIdx,
                                        uint64_t expectedSeq,
                                        MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]) {
	if (bankIdx >= MVK_METALFX_BANK_COUNT || expectedSeq == 0u) { return false; }
	const void* clearKey = nullptr;
	{
		BankSlot& bank = _banks[bankIdx];
		std::lock_guard<std::mutex> guard(bank.lock);
		if (bank.seq != expectedSeq) {
			return false;
		}
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			outTokens[s] = bank.tokens[s];
			bank.tokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
		}
		clearKey = bank.pendingDstSetKey;
		bank.pendingDstSetKey = nullptr;
		bank.seq = 0u;
	}
	if (clearKey != nullptr) {
		clearPendingPostLinkIfMatch(clearKey, bankIdx, expectedSeq);
	}
	return true;
}

bool MVKMetalFXBankStaging::recordPendingImageWrite(const void* dstSetKey,
                                                    const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
                                                    uint8_t slotMask) {
	if (!dstSetKey || slotMask == 0u) { return false; }
	uint32_t patchBank = MVK_METALFX_BANK_COUNT;
	uint64_t patchSeq = 0u;
	{
		std::lock_guard<std::mutex> lock(_pendingLock);
		PendingSetEntry* entry = nullptr;
		for (auto& e : _pendingSets) {
			if (e.dstSetKey == dstSetKey) {
				entry = &e;
				break;
			}
		}
		if (entry && entry->postSeq != 0u) {
			// UBO-first split: patch the active staged bank post-unlock; never pollute preTokens/preMask.
			patchBank = entry->postBank;
			patchSeq = entry->postSeq;
		} else {
			if (!entry) {
				if (_pendingSets.size() >= kMaxPendingSets) {
					_pendingSets.erase(_pendingSets.begin());
				}
				_pendingSets.emplace_back();
				entry = &_pendingSets.back();
				entry->dstSetKey = dstSetKey;
				for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
					entry->preTokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
				}
			}
			for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
				if ((slotMask & (1u << s)) != 0u) {
					entry->preTokens[s] = tokens[s];
					entry->preMask |= (uint8_t)(1u << s);
				}
			}
			_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
		}
	}
	if (patchSeq != 0u) {
		patchBankTokens(patchBank, patchSeq, tokens, slotMask);
		return true;
	}
	return false;
}

void MVKMetalFXBankStaging::takePendingPreTokensForCommit(const void* dstSetKey,
                                                          MVKMetalFXViewToken ioTokens[MVK_METALFX_SLOT_COUNT],
                                                          uint8_t& ioMask) {
	if (!dstSetKey || _pendingSetCount.load(std::memory_order_acquire) == 0u) { return; }
	std::lock_guard<std::mutex> lock(_pendingLock);
	for (auto it = _pendingSets.begin(); it != _pendingSets.end(); ++it) {
		if (it->dstSetKey == dstSetKey) {
			if (it->preMask != 0u) {
				for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
					if ((it->preMask & (1u << s)) != 0u && (ioMask & (1u << s)) == 0u) {
						ioTokens[s] = it->preTokens[s];
					}
				}
				ioMask |= it->preMask;
			}
			_pendingSets.erase(it);
			_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
			return;
		}
	}
}

void MVKMetalFXBankStaging::linkPendingPostUbo(const void* dstSetKey, uint32_t bankIdx, uint64_t seq) {
	if (!dstSetKey || bankIdx >= MVK_METALFX_BANK_COUNT || seq == 0u) { return; }
	std::lock_guard<std::mutex> lock(_pendingLock);
	PendingSetEntry* entry = nullptr;
	for (auto& e : _pendingSets) {
		if (e.dstSetKey == dstSetKey) {
			entry = &e;
			break;
		}
	}
	if (!entry) {
		if (_pendingSets.size() >= kMaxPendingSets) {
			_pendingSets.erase(_pendingSets.begin());
		}
		_pendingSets.emplace_back();
		entry = &_pendingSets.back();
		entry->dstSetKey = dstSetKey;
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			entry->preTokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
		}
	}
	entry->preMask = 0u;
	entry->postBank = bankIdx;
	entry->postSeq = seq;
	_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
}

void MVKMetalFXBankStaging::clearPendingPostLinkIfMatch(const void* dstSetKey, uint32_t bankIdx, uint64_t seq) {
	if (!dstSetKey || _pendingSetCount.load(std::memory_order_acquire) == 0u) { return; }
	std::lock_guard<std::mutex> lock(_pendingLock);
	for (auto it = _pendingSets.begin(); it != _pendingSets.end(); ++it) {
		if (it->dstSetKey == dstSetKey) {
			if (it->postBank == bankIdx && it->postSeq == seq) {
				if (it->preMask == 0u) {
					_pendingSets.erase(it);
					_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
				} else {
					it->postBank = MVK_METALFX_BANK_COUNT;
					it->postSeq = 0u;
				}
			}
			return;
		}
	}
}

void MVKMetalFXBankStaging::clearPendingSet(const void* dstSetKey) {
	if (!dstSetKey || _pendingSetCount.load(std::memory_order_acquire) == 0u) { return; }
	std::lock_guard<std::mutex> lock(_pendingLock);
	for (auto it = _pendingSets.begin(); it != _pendingSets.end(); ++it) {
		if (it->dstSetKey == dstSetKey) {
			_pendingSets.erase(it);
			_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
			return;
		}
	}
}

void MVKMetalFXBankStaging::clearPendingSetsInRange(const void* rangeBegin, const void* rangeEnd) {
	if (!rangeBegin || !rangeEnd || _pendingSetCount.load(std::memory_order_acquire) == 0u) { return; }
	const uintptr_t lo = reinterpret_cast<uintptr_t>(rangeBegin);
	const uintptr_t hi = reinterpret_cast<uintptr_t>(rangeEnd);
	std::lock_guard<std::mutex> lock(_pendingLock);
	for (size_t i = 0u; i < _pendingSets.size(); ) {
		const uintptr_t p = reinterpret_cast<uintptr_t>(_pendingSets[i].dstSetKey);
		if (p >= lo && p <= hi) {
			_pendingSets.erase(_pendingSets.begin() + (ptrdiff_t)i);
		} else {
			++i;
		}
	}
	_pendingSetCount.store((uint32_t)_pendingSets.size(), std::memory_order_release);
}

void MVKMetalFXBankStaging::clearAllPendingSets() {
	if (_pendingSetCount.load(std::memory_order_acquire) == 0u) { return; }
	std::lock_guard<std::mutex> lock(_pendingLock);
	_pendingSets.clear();
	_pendingSetCount.store(0u, std::memory_order_release);
}


#pragma mark -
#pragma mark Collaborator 3: MVKMetalFXViewRegistry

MVKMetalFXViewRegistry::MVKMetalFXViewRegistry(id<MTLDevice> mtlDevice,
                                               bool keepDepthSwizzle,
                                               bool bypassGenCheck)
	: _mtlDevice([mtlDevice retain])
	, _keepDepthSwizzle(keepDepthSwizzle)
	, _bypassGenCheck(bypassGenCheck) {}

MVKMetalFXViewRegistry::~MVKMetalFXViewRegistry() {
	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (auto& s : _viewSlots) {
			if (s.retainedBaseTex != nil) {
				toRelease.push_back(s.retainedBaseTex);
				s.retainedBaseTex = nil;
			}
			if (s.cached2DView != nil) {
				toRelease.push_back(s.cached2DView);
				s.cached2DView = nil;
			}
			s.view = nullptr;
			s.image = nullptr;
			s.destroyed = true;
			s.backingDirty = false;
			s.gen = ++_nextViewGen;
		}
		_viewSlots.clear();
		_freeViewSlots.clear();
	}
	mvkReleaseObjCList(_mtlDevice, toRelease);
	[_mtlDevice release];
}

void MVKMetalFXViewRegistry::registerOrLookupViews(MVKImageView* const stagedViews[MVK_METALFX_SLOT_COUNT],
                                                   MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]) {
	struct PreparedView {
		MVKImageView* view = nullptr;
		MVKImage* img = nullptr;
		id retainedBaseTex = nil;
		uint64_t imgEpoch = 0u;
		MTLPixelFormat viewPixFmt = MTLPixelFormatInvalid;
		MTLTextureSwizzleChannels viewSwizzle = MTLTextureSwizzleChannelsDefault;
		bool useNativeSwizzle = false;
		uint32_t baseMip = 0u;
		uint32_t levelCount = 0u;
		uint32_t baseLayer = 0u;
		uint32_t layerCount = 0u;
		bool isSwapchain = false;
		bool isSparse = false;
		bool isSparseAliased = false;
		bool fromViewTex = false;
		bool valid = false;
	};

	const bool keepDepthSwizzle = _keepDepthSwizzle;
	MVKImage* imgs[MVK_METALFX_SLOT_COUNT] = {};
	bool isSwapchainArr[MVK_METALFX_SLOT_COUNT] = {};
	bool wantFromViewTex[MVK_METALFX_SLOT_COUNT] = {};
	bool wantUseSwizzle[MVK_METALFX_SLOT_COUNT] = {};
	MTLTextureSwizzleChannels wantSwizzleCh[MVK_METALFX_SLOT_COUNT] = {};
	bool needSlow[MVK_METALFX_SLOT_COUNT] = {};
	bool anySlow = false;

	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		outTokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
		wantSwizzleCh[s] = MTLTextureSwizzleChannelsDefault;
		MVKImageView* view = stagedViews[s];
		if (!view) { continue; }
		MVKImage* img = view->getImage();
		if (!img) { continue; }
		imgs[s] = img;
		isSwapchainArr[s] = img->getIsSwapchainImage();
		const bool wantDepthViewTex = (s == MVK_METALFX_SLOT_DEPTH) && keepDepthSwizzle;
		wantFromViewTex[s] = !isSwapchainArr[s] &&
		                     (wantDepthViewTex || view->getIs2dViewOf3d() || view->usesHeapAliasView(0));
		if (s != MVK_METALFX_SLOT_DEPTH && s != MVK_METALFX_SLOT_OUTPUT && !wantFromViewTex[s] && view->usesNativeSwizzle(0)) {
			const MTLTextureSwizzleChannels sw = mvkMTLTextureSwizzleChannelsFromVkComponentMapping(view->getComponentSwizzle(0));
			if (!mvkMTLSwizzleIsIdentity(sw)) {
				wantUseSwizzle[s] = true;
				wantSwizzleCh[s] = sw;
			}
		}
	}

	// Steady-state fast pass: single leaf _lock, zero getMTLTexture(), zero retain/release,
	// and zero device synchronization when bound views are already registered at their current epoch.
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			MVKImageView* view = stagedViews[s];
			MVKImage* img = imgs[s];
			if (!view || !img) { continue; }

			const uint32_t hint = view->getMetalFXRegistrySlot();
			if (hint < _viewSlots.size()) {
				ViewSlot& slot = _viewSlots[hint];
				if (!slot.destroyed &&
				    slot.view == view &&
				    slot.image == img &&
				    slot.isSwapchain == isSwapchainArr[s] &&
				    slot.fromViewTex == wantFromViewTex[s] &&
				    slot.useNativeSwizzle == wantUseSwizzle[s] &&
				    (!wantUseSwizzle[s] || mvkMTLSwizzlesEqual(slot.viewSwizzle, wantSwizzleCh[s])) &&
				    !slot.backingDirty &&
				    (slot.isSwapchain || slot.retainedBaseTex != nil) &&
				    img->getMetalFXBackingEpoch() == slot.imageBackingEpoch) {
					// Dekker seq_cst handshake with MVKImage::unregisterMetalFXImage().
					img->markHasMetalFXViewRegistrations();
					if (img->isMetalFXDestroyed()) { continue; }
					slot.isSparse = img->isSparse();
					slot.isSparseAliased = img->isSparseAliased();
					outTokens[s] = { slot.gen, hint, 0u };
					continue;
				}
			}
			needSlow[s] = true;
			anySlow = true;
		}
	}

	if (!anySlow) { return; }

	PreparedView prep[MVK_METALFX_SLOT_COUNT] = {};

	// Slow pass (cold registration or backing rebase): resolve plane-0 base textures strictly
	// OUTSIDE _lock so _lock remains a pure leaf lock.
	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		if (!needSlow[s]) { continue; }
		MVKImageView* view = stagedViews[s];
		MVKImage* img = imgs[s];
		if (!view || !img) { continue; }

		const bool isSwapchain = isSwapchainArr[s];
		const bool fromViewTex = wantFromViewTex[s];
		const VkImageSubresourceRange& range = view->getSubresourceRange();
		const MTLPixelFormat viewPixFmt = view->getMTLPixelFormat(0);

		uint64_t imgEpoch = img->getMetalFXBackingEpoch();
		id retainedTex = nil;
		if (!isSwapchain) {
			if (fromViewTex) {
				id<MTLTexture> tex = view->tryRetainMetalFXMTLTexture(0, &imgEpoch);
				if (!tex) { continue; }
				retainedTex = (id)tex;
			} else {
				id<MTLTexture> tex = img->tryRetainPlaneMTLTexture(0, &imgEpoch);
				if (!tex) { continue; }
				retainedTex = (id)tex;
			}
		}

		prep[s].view = view;
		prep[s].img = img;
		prep[s].retainedBaseTex = retainedTex;
		prep[s].imgEpoch = imgEpoch;
		prep[s].viewPixFmt = viewPixFmt;
		prep[s].useNativeSwizzle = wantUseSwizzle[s];
		prep[s].viewSwizzle = wantSwizzleCh[s];
		prep[s].baseMip = range.baseMipLevel;
		prep[s].levelCount = range.levelCount;
		prep[s].baseLayer = range.baseArrayLayer;
		prep[s].layerCount = range.layerCount;
		prep[s].isSwapchain = isSwapchain;
		prep[s].isSparse = img->isSparse();
		prep[s].isSparseAliased = img->isSparseAliased();
		prep[s].fromViewTex = fromViewTex;
		prep[s].valid = true;
	}

	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			if (!prep[s].valid) { continue; }

			// Dekker seq_cst handshake with MVKImage::unregisterMetalFXImage().
			prep[s].img->markHasMetalFXViewRegistrations();
			if (prep[s].img->isMetalFXDestroyed()) {
				if (prep[s].retainedBaseTex != nil) {
					toRelease.push_back(prep[s].retainedBaseTex);
					prep[s].retainedBaseTex = nil;
				}
				continue;
			}

			// ABA guard: discard any base texture whose backing epoch mutated while unlocked.
			const bool epochDrifted = !prep[s].isSwapchain &&
			                          (prep[s].img->getMetalFXBackingEpoch() != prep[s].imgEpoch);
			if (epochDrifted) {
				if (prep[s].retainedBaseTex != nil) {
					toRelease.push_back(prep[s].retainedBaseTex);
					prep[s].retainedBaseTex = nil;
				}
				uint32_t hint = prep[s].view->getMetalFXRegistrySlot();
				if (hint < _viewSlots.size() && !_viewSlots[hint].destroyed && _viewSlots[hint].view == prep[s].view) {
					ViewSlot& slot = _viewSlots[hint];
					if (slot.retainedBaseTex != nil) {
						toRelease.push_back(slot.retainedBaseTex);
						slot.retainedBaseTex = nil;
					}
					if (slot.cached2DView != nil) {
						toRelease.push_back(slot.cached2DView);
						slot.cached2DView = nil;
					}
					slot.cachedEffMip = ~0u;
					slot.cachedEffLayer = ~0u;
					slot.cachedFmt = MTLPixelFormatInvalid;
					slot.cachedUseSwizzle = false;
					slot.cachedSwizzle = MTLTextureSwizzleChannelsDefault;
					slot.backingEpoch++;
					if (slot.fromViewTex || prep[s].fromViewTex) {
						slot.view = nullptr;
						slot.image = nullptr;
						slot.destroyed = true;
						slot.backingDirty = false;
						slot.gen = ++_nextViewGen;
						_freeViewSlots.push_back(hint);
						prep[s].view->setMetalFXRegistrySlot(MVK_METALFX_INVALID_VIEW_SLOT);
					} else {
						slot.backingDirty = true;
					}
				}
				continue;
			}

			uint32_t hint = prep[s].view->getMetalFXRegistrySlot();
			if (hint < _viewSlots.size() && !_viewSlots[hint].destroyed && _viewSlots[hint].view == prep[s].view) {
				ViewSlot& slot = _viewSlots[hint];
				const bool swizzleChanged =
					(slot.useNativeSwizzle != prep[s].useNativeSwizzle) ||
					(prep[s].useNativeSwizzle && !mvkMTLSwizzlesEqual(slot.viewSwizzle, prep[s].viewSwizzle));
				slot.viewPixelFormat = prep[s].viewPixFmt;
				slot.useNativeSwizzle = prep[s].useNativeSwizzle;
				slot.viewSwizzle = prep[s].viewSwizzle;
				slot.viewBaseMip = prep[s].baseMip;
				slot.viewLevelCount = prep[s].levelCount;
				slot.viewBaseLayer = prep[s].baseLayer;
				slot.viewLayerCount = prep[s].layerCount;
				slot.isSparse = prep[s].isSparse;
				slot.isSparseAliased = prep[s].isSparseAliased;

				const bool baseChanged =
					(slot.fromViewTex != prep[s].fromViewTex) ||
					swizzleChanged ||
					slot.backingDirty ||
					(slot.imageBackingEpoch != prep[s].imgEpoch) ||
					(!prep[s].isSwapchain && slot.retainedBaseTex != prep[s].retainedBaseTex);
				if (baseChanged) {
					if (slot.retainedBaseTex != nil) { toRelease.push_back(slot.retainedBaseTex); }
					if (slot.cached2DView != nil) { toRelease.push_back(slot.cached2DView); }
					slot.retainedBaseTex = prep[s].retainedBaseTex;
					prep[s].retainedBaseTex = nil;
					slot.cached2DView = nil;
					slot.cachedEffMip = ~0u;
					slot.cachedEffLayer = ~0u;
					slot.cachedFmt = MTLPixelFormatInvalid;
					slot.cachedUseSwizzle = false;
					slot.cachedSwizzle = MTLTextureSwizzleChannelsDefault;
					slot.fromViewTex = prep[s].fromViewTex;
					slot.imageBackingEpoch = prep[s].imgEpoch;
					slot.backingEpoch++;
					slot.backingDirty = false;
				} else if (prep[s].retainedBaseTex != nil) {
					toRelease.push_back(prep[s].retainedBaseTex);
					prep[s].retainedBaseTex = nil;
				}
				outTokens[s] = { slot.gen, hint, 0u };
			} else {
				uint32_t idx = MVK_METALFX_INVALID_VIEW_SLOT;
				if (!_freeViewSlots.empty()) {
					idx = _freeViewSlots.back();
					_freeViewSlots.pop_back();
				} else {
					idx = (uint32_t)_viewSlots.size();
					_viewSlots.emplace_back();
				}
				ViewSlot& slot = _viewSlots[idx];
				slot.view = prep[s].view;
				slot.image = prep[s].img;
				slot.retainedBaseTex = prep[s].retainedBaseTex;
				prep[s].retainedBaseTex = nil;
				slot.cached2DView = nil;
				slot.cachedEffMip = ~0u;
				slot.cachedEffLayer = ~0u;
				slot.cachedFmt = MTLPixelFormatInvalid;
				slot.cachedUseSwizzle = false;
				slot.cachedSwizzle = MTLTextureSwizzleChannelsDefault;
				slot.viewPixelFormat = prep[s].viewPixFmt;
				slot.useNativeSwizzle = prep[s].useNativeSwizzle;
				slot.viewSwizzle = prep[s].viewSwizzle;
				slot.viewBaseMip = prep[s].baseMip;
				slot.viewLevelCount = prep[s].levelCount;
				slot.viewBaseLayer = prep[s].baseLayer;
				slot.viewLayerCount = prep[s].layerCount;
				slot.gen = ++_nextViewGen;
				slot.backingEpoch++;
				slot.imageBackingEpoch = prep[s].imgEpoch;
				slot.isSwapchain = prep[s].isSwapchain;
				slot.isSparse = prep[s].isSparse;
				slot.isSparseAliased = prep[s].isSparseAliased;
				slot.fromViewTex = prep[s].fromViewTex;
				slot.backingDirty = false;
				slot.destroyed = false;

				prep[s].view->setMetalFXRegistrySlot(idx);
				outTokens[s] = { slot.gen, idx, 0u };
			}
		}
	}

	mvkReleaseObjCList(_mtlDevice, toRelease);
}

bool MVKMetalFXViewRegistry::resolveLiveViews(const MVKMetalFXPacket& pkt,
                                              const MVKMetalFXViewToken viewTokens[MVK_METALFX_SLOT_COUNT],
                                              ResolvedView outViews[MVK_METALFX_SLOT_COUNT],
                                              MVKMetalFXTelemetry& telemetry,
                                              VkResult* outSwapchainErr) {
	if (outSwapchainErr) { *outSwapchainErr = VK_SUCCESS; }
	enum class PendingKind : uint8_t { None, Swapchain, DirectBase, FromViewTexBase, ReacquireImage };
	struct PendingSlot {
		PendingKind kind = PendingKind::None;
		MVKImage* retainedImage = nullptr;
		id<MTLTexture> retainedBase = nil;
		id<MTLTexture> derivedView = nil;
		id<MTLTexture> reacquiredBase = nil;
		uint64_t expectedGen = 0u;
		uint64_t expectedBackingEpoch = 0u;
		uint64_t expectedImageBackingEpoch = 0u;
		uint64_t reacquiredImgEpoch = 0u;
		uint32_t slotIdx = MVK_METALFX_INVALID_VIEW_SLOT;
		uint32_t effMip = 0u;
		uint32_t effLayer = 0u;
		uint32_t viewBaseMip = 0u;
		uint32_t viewBaseLayer = 0u;
		MTLPixelFormat viewPixFmt = MTLPixelFormatInvalid;
		MTLTextureSwizzleChannels viewSwizzle = MTLTextureSwizzleChannelsDefault;
		bool useNativeSwizzle = false;
	};

	PendingSlot pending[MVK_METALFX_SLOT_COUNT] = {};
	const bool bypassGenCheck = _bypassGenCheck;
	bool anySlowPath = false;

	// Step 1: Single leaf lock for all 8 slots. NEVER retains or dereferences slot.view (MVKImageView*).
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			outViews[s] = {};
			if (!(pkt.slots[s].present & MVK_METALFX_SLOT_PRESENT_IMAGE)) {
				continue;
			}
			const MVKMetalFXViewToken& tok = viewTokens[s];
			if (tok.slotIndex >= _viewSlots.size()) {
				outViews[s].staleRejected = true;
				telemetry.bumpStaleViewRejects();
				continue;
			}
			const ViewSlot& slot = _viewSlots[tok.slotIndex];
			const bool genOk = bypassGenCheck ? (!slot.destroyed) : (!slot.destroyed && slot.gen == tok.gen);
			if (!genOk) {
				outViews[s].staleRejected = true;
				telemetry.bumpStaleViewRejects();
				continue;
			}

			uint32_t effMip = 0u;
			uint32_t effLayer = 0u;
			if (!mvkComposeEffectiveSubresource(pkt.slots[s].baseMip, slot.viewBaseMip, slot.viewLevelCount, effMip) ||
			    !mvkComposeEffectiveSubresource(pkt.slots[s].baseLayer, slot.viewBaseLayer, slot.viewLayerCount, effLayer)) {
				outViews[s].staleRejected = true;
				telemetry.bumpStaleViewRejects();
				continue;
			}

			outViews[s].viewPixelFormat = slot.viewPixelFormat;
			outViews[s].isSparse = slot.isSparse;
			outViews[s].isSparseAliased = slot.isSparseAliased;
			outViews[s].hasNonIdentitySwizzle = slot.useNativeSwizzle && !mvkMTLSwizzleIsIdentity(slot.viewSwizzle);

			const bool imgEpochFresh = slot.isSwapchain ||
			                           (slot.image != nullptr &&
			                            slot.image->getMetalFXBackingEpoch() == slot.imageBackingEpoch);
			const bool cachedSwizzleMatches =
				(slot.cachedUseSwizzle == slot.useNativeSwizzle) &&
				(!slot.useNativeSwizzle || mvkMTLSwizzlesEqual(slot.cachedSwizzle, slot.viewSwizzle));

			if (slot.isSwapchain) {
				if (slot.image != nullptr) {
					slot.image->retain();
					pending[s].kind = PendingKind::Swapchain;
					pending[s].retainedImage = slot.image;
					pending[s].effMip = effMip;
					pending[s].effLayer = effLayer;
					pending[s].viewPixFmt = slot.viewPixelFormat;
					pending[s].useNativeSwizzle = slot.useNativeSwizzle;
					pending[s].viewSwizzle = slot.viewSwizzle;
					anySlowPath = true;
				}
			} else if (imgEpochFresh &&
			           !slot.backingDirty &&
			           slot.retainedBaseTex != nil &&
			           slot.cached2DView != nil &&
			           slot.cachedEffMip == effMip &&
			           slot.cachedEffLayer == effLayer &&
			           slot.cachedFmt == slot.viewPixelFormat &&
			           cachedSwizzleMatches) {
				// Steady-state zero-allocation cache hit.
				outViews[s].viewTex = [(id<MTLTexture>)slot.cached2DView retain];
				outViews[s].present = true;
				if (slot.fromViewTex) {
					outViews[s].hasNonIdentitySwizzle = !mvkMTLSwizzleIsIdentity(outViews[s].viewTex.swizzle);
				}
			} else if (slot.fromViewTex) {
				// Derive strictly from pinned retainedBaseTex; NEVER touch slot.view!
				if (!imgEpochFresh || slot.backingDirty || slot.retainedBaseTex == nil) {
					outViews[s].staleRejected = true;
					telemetry.bumpStaleViewRejects();
				} else {
					pending[s].kind = PendingKind::FromViewTexBase;
					pending[s].retainedBase = [(id<MTLTexture>)slot.retainedBaseTex retain];
					pending[s].expectedGen = slot.gen;
					pending[s].expectedBackingEpoch = slot.backingEpoch;
					pending[s].expectedImageBackingEpoch = slot.imageBackingEpoch;
					pending[s].slotIdx = tok.slotIndex;
					pending[s].effMip = effMip;
					pending[s].effLayer = effLayer;
					pending[s].viewBaseMip = slot.viewBaseMip;
					pending[s].viewBaseLayer = slot.viewBaseLayer;
					pending[s].viewPixFmt = slot.viewPixelFormat;
					pending[s].useNativeSwizzle = false;
					pending[s].viewSwizzle = MTLTextureSwizzleChannelsDefault;
					anySlowPath = true;
				}
			} else if (imgEpochFresh && !slot.backingDirty && slot.retainedBaseTex != nil) {
				pending[s].kind = PendingKind::DirectBase;
				pending[s].retainedBase = [(id<MTLTexture>)slot.retainedBaseTex retain];
				pending[s].expectedGen = slot.gen;
				pending[s].expectedBackingEpoch = slot.backingEpoch;
				pending[s].expectedImageBackingEpoch = slot.imageBackingEpoch;
				pending[s].slotIdx = tok.slotIndex;
				pending[s].effMip = effMip;
				pending[s].effLayer = effLayer;
				pending[s].viewPixFmt = slot.viewPixelFormat;
				pending[s].useNativeSwizzle = slot.useNativeSwizzle;
				pending[s].viewSwizzle = slot.viewSwizzle;
				anySlowPath = true;
			} else if (slot.image != nullptr) {
				// Lazy backing re-acquire strictly for fromViewTex == false via retained MVKImage*.
				slot.image->retain();
				pending[s].kind = PendingKind::ReacquireImage;
				pending[s].retainedImage = slot.image;
				pending[s].expectedGen = slot.gen;
				pending[s].expectedBackingEpoch = slot.backingEpoch;
				pending[s].expectedImageBackingEpoch = slot.imageBackingEpoch;
				pending[s].slotIdx = tok.slotIndex;
				pending[s].effMip = effMip;
				pending[s].effLayer = effLayer;
				pending[s].viewPixFmt = slot.viewPixelFormat;
				pending[s].useNativeSwizzle = slot.useNativeSwizzle;
				pending[s].viewSwizzle = slot.viewSwizzle;
				anySlowPath = true;
			}
		}
	}

	// Step 2: Resolve slow paths & derive 2D views strictly OUTSIDE _lock.
	if (anySlowPath) {
		MVKSmallVector<id, 16> toRelease;
		bool anyToPublish = false;

		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			PendingSlot& ps = pending[s];
			if (ps.kind == PendingKind::Swapchain) {
				auto* scImg = static_cast<MVKSwapchainImage*>(ps.retainedImage);
				VkResult scErr = VK_SUCCESS;
				id<MTLTexture> scTex = scImg->tryRetainCurrentMTLTexture(&scErr);
				ps.retainedImage->release();
				ps.retainedImage = nullptr;
				if (scErr != VK_SUCCESS && outSwapchainErr && *outSwapchainErr == VK_SUCCESS) {
					*outSwapchainErr = scErr;
				}
				if (scTex) {
					id<MTLTexture> dv = mvkDerive2DView(scTex, ps.viewPixFmt, ps.effMip, ps.effLayer,
					                                    ps.useNativeSwizzle, ps.viewSwizzle);
					toRelease.push_back(scTex);
					if (dv) {
						outViews[s].viewTex = dv;
						outViews[s].present = true;
					} else {
						outViews[s].staleRejected = true;
						telemetry.bumpStaleViewRejects();
					}
				} else {
					outViews[s].staleRejected = true;
					telemetry.bumpStaleViewRejects();
				}
			} else if (ps.kind == PendingKind::FromViewTexBase) {
				if (ps.effMip >= ps.viewBaseMip && ps.effLayer >= ps.viewBaseLayer) {
					uint32_t relMip = ps.effMip - ps.viewBaseMip;
					uint32_t relLayer = ps.effLayer - ps.viewBaseLayer;
					ps.derivedView = mvkDerive2DView(ps.retainedBase, ps.viewPixFmt, relMip, relLayer,
					                                 false, MTLTextureSwizzleChannelsDefault);
				}
				toRelease.push_back(ps.retainedBase);
				ps.retainedBase = nil;
				if (ps.derivedView) {
					anyToPublish = true;
				}
			} else if (ps.kind == PendingKind::DirectBase) {
				ps.derivedView = mvkDerive2DView(ps.retainedBase, ps.viewPixFmt, ps.effMip, ps.effLayer,
				                                 ps.useNativeSwizzle, ps.viewSwizzle);
				toRelease.push_back(ps.retainedBase);
				ps.retainedBase = nil;
				if (ps.derivedView) {
					anyToPublish = true;
				}
			} else if (ps.kind == PendingKind::ReacquireImage) {
				uint64_t reacqEpoch = 0u;
				ps.reacquiredBase = ps.retainedImage->tryRetainPlaneMTLTexture(0, &reacqEpoch);
				ps.reacquiredImgEpoch = reacqEpoch;
				ps.retainedImage->release();
				ps.retainedImage = nullptr;
				if (ps.reacquiredBase) {
					ps.derivedView = mvkDerive2DView(ps.reacquiredBase, ps.viewPixFmt, ps.effMip, ps.effLayer,
					                                 ps.useNativeSwizzle, ps.viewSwizzle);
					if (ps.derivedView) {
						anyToPublish = true;
					} else {
						toRelease.push_back(ps.reacquiredBase);
						ps.reacquiredBase = nil;
					}
				}
			}
		}

		// Step 3: Publish newly derived cached2DView / reacquiredBase back under _lock,
		// strictly verifying backingEpoch & imageBackingEpoch did not drift while unlocked (ABA guard).
		if (anyToPublish) {
			std::lock_guard<std::mutex> lock(_lock);
			for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
				PendingSlot& ps = pending[s];
				if (!ps.derivedView) { continue; }
				if (ps.slotIdx < _viewSlots.size()) {
					ViewSlot& slot = _viewSlots[ps.slotIdx];
					const bool stillLive = bypassGenCheck ? (!slot.destroyed)
					                                      : (!slot.destroyed && slot.gen == ps.expectedGen);
					const bool swizzleStillMatches =
						(ps.kind == PendingKind::FromViewTexBase) ||
						((slot.useNativeSwizzle == ps.useNativeSwizzle) &&
						 (!ps.useNativeSwizzle || mvkMTLSwizzlesEqual(slot.viewSwizzle, ps.viewSwizzle)));
					bool accept = false;
					bool publishReacqBase = false;
					if (stillLive && swizzleStillMatches && slot.image != nullptr) {
						if (ps.kind == PendingKind::ReacquireImage) {
							const uint64_t liveImgEpoch = slot.image->getMetalFXBackingEpoch();
							if (slot.backingEpoch == ps.expectedBackingEpoch && liveImgEpoch == ps.reacquiredImgEpoch) {
								accept = true;
								publishReacqBase = true;
							} else if (!slot.backingDirty &&
							           slot.imageBackingEpoch == ps.reacquiredImgEpoch &&
							           liveImgEpoch == ps.reacquiredImgEpoch) {
								// Concurrent twin already published the same reacquired backing epoch:
								// release redundant ps.reacquiredBase and publish derivedView cleanly.
								accept = true;
								publishReacqBase = false;
							}
						} else {
							accept = (slot.backingEpoch == ps.expectedBackingEpoch) &&
							         !slot.backingDirty &&
							         (slot.image->getMetalFXBackingEpoch() == ps.expectedImageBackingEpoch);
						}
					}
					if (accept) {
						if (ps.reacquiredBase != nil) {
							if (publishReacqBase) {
								if (slot.retainedBaseTex != nil) { toRelease.push_back(slot.retainedBaseTex); }
								slot.retainedBaseTex = ps.reacquiredBase;
								slot.imageBackingEpoch = ps.reacquiredImgEpoch;
								slot.backingEpoch++;
								slot.backingDirty = false;
							} else {
								toRelease.push_back(ps.reacquiredBase);
							}
							ps.reacquiredBase = nil;
						}
						if (slot.cached2DView != nil) { toRelease.push_back(slot.cached2DView); }
						slot.cached2DView = [ps.derivedView retain];
						slot.cachedEffMip = ps.effMip;
						slot.cachedEffLayer = ps.effLayer;
						slot.cachedFmt = ps.viewPixFmt;
						slot.cachedUseSwizzle = ps.useNativeSwizzle;
						slot.cachedSwizzle = ps.viewSwizzle;
						outViews[s].viewTex = ps.derivedView;
						outViews[s].present = true;
						if (ps.kind == PendingKind::FromViewTexBase) {
							outViews[s].hasNonIdentitySwizzle = !mvkMTLSwizzleIsIdentity(outViews[s].viewTex.swizzle);
						}
						ps.derivedView = nil;
						continue;
					}
				}
				// Slot was destroyed, recycled, or rebased while unlocked: discard and reject.
				toRelease.push_back(ps.derivedView);
				ps.derivedView = nil;
				if (ps.reacquiredBase != nil) {
					toRelease.push_back(ps.reacquiredBase);
					ps.reacquiredBase = nil;
				}
				outViews[s].staleRejected = true;
				telemetry.bumpStaleViewRejects();
			}
		}

		mvkReleaseObjCList(_mtlDevice, toRelease);
	}

	// Upfront requirement: ONLY COLOR and OUTPUT (DEPTH/MOTION checked only when Temporal is chosen).
	if (!outViews[MVK_METALFX_SLOT_COLOR].present || outViews[MVK_METALFX_SLOT_COLOR].viewTex == nil ||
	    !outViews[MVK_METALFX_SLOT_OUTPUT].present || outViews[MVK_METALFX_SLOT_OUTPUT].viewTex == nil) {
		MVKSmallVector<id, 16> toDrop;
		for (uint32_t k = 0u; k < MVK_METALFX_SLOT_COUNT; ++k) {
			if (outViews[k].viewTex != nil) {
				toDrop.push_back(outViews[k].viewTex);
				outViews[k].viewTex = nil;
				outViews[k].present = false;
			}
		}
		mvkReleaseObjCList(_mtlDevice, toDrop);
		return false;
	}
	return true;
}

void MVKMetalFXViewRegistry::invalidateImageBacking(MVKImage* image) {
	if (!image) { return; }
	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		const uint32_t cnt = (uint32_t)_viewSlots.size();
		for (uint32_t idx = 0u; idx < cnt; ++idx) {
			ViewSlot& slot = _viewSlots[idx];
			if (!slot.destroyed && slot.image == image) {
				if (slot.retainedBaseTex != nil) {
					toRelease.push_back(slot.retainedBaseTex);
					slot.retainedBaseTex = nil;
				}
				if (slot.cached2DView != nil) {
					toRelease.push_back(slot.cached2DView);
					slot.cached2DView = nil;
				}
				slot.cachedEffMip = ~0u;
				slot.cachedEffLayer = ~0u;
				slot.cachedFmt = MTLPixelFormatInvalid;
				slot.cachedUseSwizzle = false;
				slot.cachedSwizzle = MTLTextureSwizzleChannelsDefault;
				slot.backingEpoch++;
				if (slot.fromViewTex) {
					// Tombstone fromViewTex slots so resolveLiveViews() never re-derives via MVKImageView*.
					slot.view = nullptr;
					slot.image = nullptr;
					slot.destroyed = true;
					slot.backingDirty = false;
					slot.gen = ++_nextViewGen;
					_freeViewSlots.push_back(idx);
				} else {
					slot.backingDirty = true;
				}
			}
		}
	}
	mvkReleaseObjCList(_mtlDevice, toRelease);
}

void MVKMetalFXViewRegistry::unregisterImageView(MVKImageView* view) {
	if (!view) { return; }
	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		uint32_t idx = view->getMetalFXRegistrySlot();
		if (idx < _viewSlots.size() && !_viewSlots[idx].destroyed && _viewSlots[idx].view == view) {
			ViewSlot& slot = _viewSlots[idx];
			if (slot.retainedBaseTex != nil) {
				toRelease.push_back(slot.retainedBaseTex);
				slot.retainedBaseTex = nil;
			}
			if (slot.cached2DView != nil) {
				toRelease.push_back(slot.cached2DView);
				slot.cached2DView = nil;
			}
			slot.view = nullptr;
			slot.image = nullptr;
			slot.destroyed = true;
			slot.backingDirty = false;
			slot.gen = ++_nextViewGen;
			_freeViewSlots.push_back(idx);
		}
		view->setMetalFXRegistrySlot(MVK_METALFX_INVALID_VIEW_SLOT);
	}
	mvkReleaseObjCList(_mtlDevice, toRelease);
}

void MVKMetalFXViewRegistry::unregisterImage(MVKImage* image) {
	if (!image) { return; }
	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		const uint32_t cnt = (uint32_t)_viewSlots.size();
		for (uint32_t idx = 0u; idx < cnt; ++idx) {
			ViewSlot& slot = _viewSlots[idx];
			if (!slot.destroyed && slot.image == image) {
				if (slot.retainedBaseTex != nil) {
					toRelease.push_back(slot.retainedBaseTex);
					slot.retainedBaseTex = nil;
				}
				if (slot.cached2DView != nil) {
					toRelease.push_back(slot.cached2DView);
					slot.cached2DView = nil;
				}
				slot.view = nullptr;
				slot.image = nullptr;
				slot.destroyed = true;
				slot.backingDirty = false;
				slot.gen = ++_nextViewGen;
				_freeViewSlots.push_back(idx);
			}
		}
	}
	mvkReleaseObjCList(_mtlDevice, toRelease);
}


#pragma mark -
#pragma mark Collaborator 4: MVKMetalFXHelperPipelines

MVKMetalFXHelperPipelines::MVKMetalFXHelperPipelines(id<MTLDevice> mtlDevice)
	: _mtlDevice([mtlDevice retain]) {}

MVKMetalFXHelperPipelines::~MVKMetalFXHelperPipelines() {
	MVKSmallVector<id, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (_psos.exposure1x1) { toRelease.push_back(_psos.exposure1x1); _psos.exposure1x1 = nil; }
		if (_psos.reactiveR8)  { toRelease.push_back(_psos.reactiveR8);  _psos.reactiveR8 = nil; }
		if (_psos.prepareMV)   { toRelease.push_back(_psos.prepareMV);   _psos.prepareMV = nil; }
		if (_psos.catmullRom)  { toRelease.push_back(_psos.catmullRom);  _psos.catmullRom = nil; }
	}
	mvkReleaseObjCList(_mtlDevice, toRelease);
	[_mtlDevice release];
}

bool MVKMetalFXHelperPipelines::acquire(HelperPSOs& outPSOs, std::string& outErr) {
	outPSOs = {};
	outErr.clear();
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (_state == State::Ready) {
			outPSOs = _psos;
			return true;
		}
		if (_state == State::Failed) {
			return false;
		}
	}

	// Lock-free MSL compile outside _lock; duplicate races are cleanly discarded outside _lock.
	NSError* err = nil;
	MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
	id<MTLLibrary> lib = [_mtlDevice newLibraryWithSource: kMVKMetalFXHelperShaderSrc options: opts error: &err];
	[opts release];
	if (!lib) {
		outErr = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown";
		std::lock_guard<std::mutex> lock(_lock);
		if (_state == State::Ready) {
			outPSOs = _psos;
			outErr.clear();
			return true;
		}
		_state = State::Failed;
		return false;
	}

	auto makePSO = [&](NSString* fnName) -> id<MTLComputePipelineState> {
		id<MTLFunction> fn = [lib newFunctionWithName: fnName];
		if (!fn) { return nil; }
		NSError* psoErr = nil;
		id<MTLComputePipelineState> pso = [_mtlDevice newComputePipelineStateWithFunction: fn error: &psoErr];
		if (!pso && outErr.empty() && psoErr && psoErr.localizedDescription) {
			outErr = psoErr.localizedDescription.UTF8String;
		}
		[fn release];
		return pso;
	};

	HelperPSOs built = {};
	built.exposure1x1 = makePSO(@"mvkMetalFXConvertExposure1x1");
	built.reactiveR8  = makePSO(@"mvkMetalFXExtractReactiveR8");
	built.prepareMV   = makePSO(@"mvkMetalFXPrepareMV");
	built.catmullRom  = makePSO(@"mvkMetalFXCatmullRomUpscale");
	[lib release];

	const bool allBuilt = (built.exposure1x1 != nil && built.reactiveR8 != nil &&
	                       built.prepareMV != nil && built.catmullRom != nil);

	MVKSmallVector<id, 16> toRelease;
	bool success = false;
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (_state == State::Ready) {
			outPSOs = _psos;
			success = true;
			if (built.exposure1x1) { toRelease.push_back(built.exposure1x1); }
			if (built.reactiveR8)  { toRelease.push_back(built.reactiveR8); }
			if (built.prepareMV)   { toRelease.push_back(built.prepareMV); }
			if (built.catmullRom)  { toRelease.push_back(built.catmullRom); }
		} else if (allBuilt) {
			_psos = built;
			_state = State::Ready;
			outPSOs = _psos;
			success = true;
		} else {
			_state = State::Failed;
			if (built.exposure1x1) { toRelease.push_back(built.exposure1x1); }
			if (built.reactiveR8)  { toRelease.push_back(built.reactiveR8); }
			if (built.prepareMV)   { toRelease.push_back(built.prepareMV); }
			if (built.catmullRom)  { toRelease.push_back(built.catmullRom); }
		}
	}

	mvkReleaseObjCList(_mtlDevice, toRelease);
	return success;
}


#pragma mark -
#pragma mark Collaborator 5: MVKMetalFXScratchPool

MVKMetalFXScratchEntry::MVKMetalFXScratchEntry(const MVKMetalFXScratchKey& k,
                                               id<MTLTexture> t,
                                               id<MTLDevice> dev,
                                               std::shared_ptr<std::atomic<MVKDevice*>> liveDev,
                                               size_t bytes)
	: key(k)
	, tex(t)
	, mtlDevice([dev retain])
	, liveDeviceToken(std::move(liveDev))
	, byteSize(bytes) {}

MVKMetalFXScratchEntry::~MVKMetalFXScratchEntry() {
	if (tex != nil && liveDeviceToken) {
		if (MVKDevice* dev = liveDeviceToken->load(std::memory_order_acquire)) {
			dev->getLiveResources().remove(tex);
		}
	}
	if (mtlDevice != nil) {
		@synchronized (mtlDevice) {
			[tex release];
		}
		[mtlDevice release];
	} else {
		[tex release];
	}
}

void MVKMetalFXScratchPool::releaseEntryRef(MVKMetalFXScratchEntry* entry) {
	if (!entry) { return; }
	if (entry->activeRefCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
		delete entry;
	}
}

MVKMetalFXScratchPool::MVKMetalFXScratchPool(id<MTLDevice> mtlDevice,
                                             std::shared_ptr<std::atomic<MVKDevice*>> liveDeviceToken)
	: _mtlDevice([mtlDevice retain])
	, _liveDeviceToken(std::move(liveDeviceToken)) {}

MVKMetalFXScratchPool::~MVKMetalFXScratchPool() {
	purgeIdle();
	[_mtlDevice release];
}

uint64_t MVKMetalFXScratchPool::nextFrameStamp() {
	std::lock_guard<std::mutex> lock(_lock);
	return ++_clock;
}

MVKMetalFXScratchEntry* MVKMetalFXScratchPool::lease(const MVKMetalFXScratchKey& key, uint64_t activeFrameStamp) {
	if (!_mtlDevice || key.width == 0u || key.height == 0u || key.fmt == MTLPixelFormatInvalid) {
		return nullptr;
	}
	(void)activeFrameStamp;

	{
		std::lock_guard<std::mutex> lock(_lock);
		for (MVKMetalFXScratchEntry* e : _entries) {
			if (e->key.queueKey == key.queueKey &&
			    e->key.kind == key.kind &&
			    e->key.fmt == key.fmt &&
			    e->key.width == key.width &&
			    e->key.height == key.height &&
			    (e->key.usage & key.usage) == key.usage &&
			    e->activeRefCount.load(std::memory_order_acquire) == 1u) {
				e->lastUsedSerial = ++_clock;
				e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
				return e;
			}
		}
	}

	// Allocate Private + Tracked scratch texture strictly OUTSIDE _lock under device synchronization.
	// Direct-bound scratch textures do not require makeResident even on unretained CBs under
	// MTL_DEBUG_LAYER=1; live resources are tracked until activeRefCount hits 0.
	MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
	td.textureType = MTLTextureType2D;
	td.pixelFormat = key.fmt;
	td.width = key.width;
	td.height = key.height;
	td.mipmapLevelCount = 1u;
	td.arrayLength = 1u;
	td.storageMode = MTLStorageModePrivate;
	td.hazardTrackingMode = MTLHazardTrackingModeTracked;
	td.usage = key.usage;

	id<MTLTexture> tex = nil;
	@synchronized (_mtlDevice) {
		tex = [_mtlDevice newTextureWithDescriptor: td];
	}
	[td release];
	if (!tex) { return nullptr; }

	if (_liveDeviceToken) {
		if (MVKDevice* dev = _liveDeviceToken->load(std::memory_order_acquire)) {
			dev->getLiveResources().add(tex);
		}
	}

	size_t bytes = (size_t)tex.allocatedSize;
	if (bytes == 0u) {
		bytes = (size_t)key.width * (size_t)key.height * 8u;
	}
	auto* created = new MVKMetalFXScratchEntry(key, tex, _mtlDevice, _liveDeviceToken, bytes);

	MVKMetalFXScratchEntry* winner = nullptr;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (MVKMetalFXScratchEntry* e : _entries) {
			if (e->key.queueKey == key.queueKey &&
			    e->key.kind == key.kind &&
			    e->key.fmt == key.fmt &&
			    e->key.width == key.width &&
			    e->key.height == key.height &&
			    (e->key.usage & key.usage) == key.usage &&
			    e->activeRefCount.load(std::memory_order_acquire) == 1u) {
				e->lastUsedSerial = ++_clock;
				e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
				winner = e;
				break;
			}
		}
		if (!winner) {
			created->lastUsedSerial = ++_clock;
			created->activeRefCount.fetch_add(1u, std::memory_order_acq_rel); // +1 caller ref
			_entries.push_back(created);
			_totalBytes += created->byteSize;
			winner = created;
			created = nullptr;
		}
	}

	if (created) { releaseEntryRef(created); }
	return winner;
}

void MVKMetalFXScratchPool::trimToBudget(uint64_t activeFrameStamp) {
	MVKSmallVector<MVKMetalFXScratchEntry*, 16> evicted;
	{
		std::lock_guard<std::mutex> lock(_lock);
		if (_entries.size() > kMaxEntries || _totalBytes > kMaxBytes) {
			trimToBudgetLocked(activeFrameStamp, evicted);
		}
	}
	for (MVKMetalFXScratchEntry* e : evicted) {
		releaseEntryRef(e);
	}
}

static void mvkScratchDetachVictim(MVKSmallVector<MVKMetalFXScratchEntry*, 16>& entries,
                                   size_t& totalBytes,
                                   size_t idx,
                                   MVKSmallVector<MVKMetalFXScratchEntry*, 16>& outEvicted) {
	MVKMetalFXScratchEntry* victim = entries[idx];
	totalBytes = (totalBytes >= victim->byteSize) ? (totalBytes - victim->byteSize) : 0u;
	entries.erase(entries.begin() + (ptrdiff_t)idx);
	outEvicted.push_back(victim);
}

static bool mvkScratchHasActiveFrameKey(const MVKSmallVector<MVKMetalFXScratchEntry*, 16>& entries,
                                        uint64_t activeFrameStamp,
                                        const MVKMetalFXScratchKey& k) {
	for (size_t i = 0u; i < entries.size(); ++i) {
		const MVKMetalFXScratchEntry* e = entries[i];
		if (e->lastUsedSerial >= activeFrameStamp && e->key == k) {
			return true;
		}
	}
	return false;
}

static size_t mvkScratchCountTotalForKey(const MVKSmallVector<MVKMetalFXScratchEntry*, 16>& entries,
                                         const MVKMetalFXScratchKey& k) {
	size_t n = 0u;
	for (size_t i = 0u; i < entries.size(); ++i) {
		if (entries[i]->key == k) {
			++n;
		}
	}
	return n;
}

void MVKMetalFXScratchPool::trimToBudgetLocked(uint64_t activeFrameStamp,
                                               MVKSmallVector<MVKMetalFXScratchEntry*, 16>& outEvicted) {
	// Pass 1a (Idle Mismatched-Key Cleanup): evict oldest idle entries (activeRefCount == 1u)
	// predating activeFrameStamp whose key is not active in this frame (instant DRS/resize reclamation).
	while (_entries.size() > kMaxEntries || _totalBytes > kMaxBytes) {
		size_t victimIdx = _entries.size();
		uint64_t oldestSerial = ~0ull;
		for (size_t i = 0u; i < _entries.size(); ++i) {
			MVKMetalFXScratchEntry* cand = _entries[i];
			if (cand->lastUsedSerial >= activeFrameStamp) { continue; }
			if (cand->activeRefCount.load(std::memory_order_acquire) != 1u) { continue; }
			if (mvkScratchHasActiveFrameKey(_entries, activeFrameStamp, cand->key)) { continue; }
			if (cand->lastUsedSerial < oldestSerial) {
				oldestSerial = cand->lastUsedSerial;
				victimIdx = i;
			}
		}
		if (victimIdx >= _entries.size()) { break; }
		mvkScratchDetachVictim(_entries, _totalBytes, victimIdx, outEvicted);
	}

	// Pass 1b (Idle Active-Key Cleanup With Ring Exemption): preserve up to kMaxInFlightRing = 3
	// warm ring siblings per active key across 2-in-flight / 3-in-flight VSync pipelining so a
	// large active scratch slot (e.g. 4K OutputProxy > kMaxBytes / 2) never suffers per-frame churn.
	while (_entries.size() > kMaxEntries || _totalBytes > kMaxBytes) {
		size_t victimIdx = _entries.size();
		uint64_t oldestSerial = ~0ull;
		for (size_t i = 0u; i < _entries.size(); ++i) {
			MVKMetalFXScratchEntry* cand = _entries[i];
			if (cand->lastUsedSerial >= activeFrameStamp) { continue; }
			if (cand->activeRefCount.load(std::memory_order_acquire) != 1u) { continue; }
			if (mvkScratchCountTotalForKey(_entries, cand->key) <= kMaxInFlightRing) { continue; }
			if (cand->lastUsedSerial < oldestSerial) {
				oldestSerial = cand->lastUsedSerial;
				victimIdx = i;
			}
		}
		if (victimIdx >= _entries.size()) { break; }
		mvkScratchDetachVictim(_entries, _totalBytes, victimIdx, outEvicted);
	}

	if (_entries.size() <= kMaxEntries && _totalBytes <= kMaxBytes) { return; }

	// Pass 2a (In-Flight Mismatched-Key Cleanup): evict oldest stale DRS/resize in-flight entries first.
	while (_entries.size() > kMaxEntries || _totalBytes > kMaxBytes) {
		size_t victimIdx = _entries.size();
		uint64_t oldestSerial = ~0ull;
		for (size_t i = 0u; i < _entries.size(); ++i) {
			MVKMetalFXScratchEntry* cand = _entries[i];
			if (cand->lastUsedSerial >= activeFrameStamp) { continue; }
			if (mvkScratchHasActiveFrameKey(_entries, activeFrameStamp, cand->key)) { continue; }
			if (cand->lastUsedSerial < oldestSerial) {
				oldestSerial = cand->lastUsedSerial;
				victimIdx = i;
			}
		}
		if (victimIdx >= _entries.size()) { break; }
		mvkScratchDetachVictim(_entries, _totalBytes, victimIdx, outEvicted);
	}

	if (_entries.size() <= kMaxEntries && _totalBytes <= kMaxBytes) { return; }

	// Pass 2b (Pipelined Ring Protection & Runaway Cap): protect active-key siblings up to
	// kMaxInFlightRing = 3, only detaching active-key entries beyond ring depth 3 or runaway
	// cap 2 * kMaxEntries (preferring idle over in-flight when runawayCap triggers).
	while (_entries.size() > kMaxEntries || _totalBytes > kMaxBytes) {
		const bool runawayCap = (_entries.size() > (2u * kMaxEntries));
		size_t victimIdx = _entries.size();
		bool victimIsIdle = false;
		uint64_t oldestSerial = ~0ull;
		for (size_t i = 0u; i < _entries.size(); ++i) {
			MVKMetalFXScratchEntry* cand = _entries[i];
			if (cand->lastUsedSerial >= activeFrameStamp) { continue; }
			if (!runawayCap && mvkScratchCountTotalForKey(_entries, cand->key) <= kMaxInFlightRing) { continue; }
			const bool candIsIdle = (cand->activeRefCount.load(std::memory_order_acquire) == 1u);
			if (victimIdx >= _entries.size() ||
			    (candIsIdle && !victimIsIdle) ||
			    (candIsIdle == victimIsIdle && cand->lastUsedSerial < oldestSerial)) {
				victimIdx = i;
				victimIsIdle = candIsIdle;
				oldestSerial = cand->lastUsedSerial;
			}
		}
		if (victimIdx >= _entries.size()) { break; }
		mvkScratchDetachVictim(_entries, _totalBytes, victimIdx, outEvicted);
	}
}

void MVKMetalFXScratchPool::purgeIdle() {
	MVKSmallVector<MVKMetalFXScratchEntry*, 16> detached;
	{
		std::lock_guard<std::mutex> lock(_lock);
		detached.swap(_entries);
		_totalBytes = 0u;
	}
	for (MVKMetalFXScratchEntry* e : detached) {
		releaseEntryRef(e);
	}
}


#pragma mark -
#pragma mark Collaborator 6: MVKMetalFXScalerCache

MVKMetalFXScalerEntry::MVKMetalFXScalerEntry(const MVKMetalFXScalerKey& k,
                                             id s,
                                             id<MTLDevice> dev,
                                             uint64_t idVal,
                                             MTLTextureUsage cU,
                                             MTLTextureUsage dU,
                                             MTLTextureUsage mU,
                                             MTLTextureUsage oU,
                                             MTLTextureUsage rU)
	: key(k)
	, scaler(s)
	, mtlDevice([dev retain])
	, entryId(idVal)
	, colorUsage(cU)
	, depthUsage(dU)
	, motionUsage(mU)
	, outputUsage(oU)
	, reactiveUsage(rU) {}

MVKMetalFXScalerEntry::~MVKMetalFXScalerEntry() {
	if (mtlDevice != nil) {
		@synchronized (mtlDevice) {
			[scaler release];
		}
		[mtlDevice release];
	} else {
		[scaler release];
	}
}

void MVKMetalFXScalerCache::releaseEntryRef(MVKMetalFXScalerEntry* entry) {
	if (!entry) { return; }
	if (entry->activeRefCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
		delete entry;
	}
}

#if MVK_USE_METALFX
static id<MTLFXTemporalScaler> mvkCreateTemporalScaler(id<MTLDevice> mtlDev,
                                                       const MVKMetalFXScalerKey& key,
                                                       const MVKMetalFXDeviceCaps& caps,
                                                       MTLTextureUsage& outColorUsage,
                                                       MTLTextureUsage& outDepthUsage,
                                                       MTLTextureUsage& outMotionUsage,
                                                       MTLTextureUsage& outOutputUsage,
                                                       MTLTextureUsage& outReactiveUsage)
	API_AVAILABLE(macos(13.0), ios(16.0))
{
	outColorUsage = MTLTextureUsageShaderRead;
	outDepthUsage = MTLTextureUsageShaderRead;
	outMotionUsage = MTLTextureUsageShaderRead;
	outOutputUsage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite;
	outReactiveUsage = MTLTextureUsageShaderRead;

	Class cls = sMetalFXClasses.temporalDescClass;
	if (!cls || !caps.supportsTemporal) { return nil; }

	id rawDesc = [[cls alloc] init];
	if (!rawDesc) { return nil; }
	MTLFXTemporalScalerDescriptor* desc = (MTLFXTemporalScalerDescriptor*)rawDesc;
	desc.colorTextureFormat  = (MTLPixelFormat)key.colorFormat;
	desc.depthTextureFormat  = (MTLPixelFormat)key.depthFormat;
	desc.motionTextureFormat = (MTLPixelFormat)key.motionFormat;
	desc.outputTextureFormat = (MTLPixelFormat)key.outputFormat;
	desc.inputWidth   = key.inputWidth;
	desc.inputHeight  = key.inputHeight;
	desc.outputWidth  = key.outputWidth;
	desc.outputHeight = key.outputHeight;
	desc.autoExposureEnabled = (key.optionBits & kMVKMetalFXOptAutoExposure) ? YES : NO;
	desc.requiresSynchronousInitialization = NO;

	if (key.optionBits & kMVKMetalFXOptInputContentProps) {
		desc.inputContentPropertiesEnabled = YES;
		desc.inputContentMinScale = caps.devMinScale;
		desc.inputContentMaxScale = caps.devMaxScale;
	}

	if (key.optionBits & kMVKMetalFXOptReactiveEnabled) {
		if (@available(macOS 14.4, iOS 17.4, *)) {
			desc.reactiveMaskTextureEnabled = YES;
			desc.reactiveMaskTextureFormat = (MTLPixelFormat)key.reactiveFormat;
		}
	}

#if MVK_XCODE_27
	if (@available(macOS 27.0, iOS 27.0, *)) {
		desc.outputResolutionMotionVectorsEnabled = (key.optionBits & kMVKMetalFXOptHighResMV) ? YES : NO;
		desc.jitteredMotionVectorsEnabled = (key.optionBits & kMVKMetalFXOptJitteredMV) ? YES : NO;
	}
#endif

	id<MTLFXTemporalScaler> scaler = nil;
	@synchronized (mtlDev) {
		scaler = [desc newTemporalScalerWithDevice: mtlDev];
	}
	[desc release];

	if (scaler) {
		outColorUsage  = scaler.colorTextureUsage;
		outDepthUsage  = scaler.depthTextureUsage;
		outMotionUsage = scaler.motionTextureUsage;
		outOutputUsage = scaler.outputTextureUsage;
#if MVK_XCODE_27
		if (@available(macOS 27.0, iOS 27.0, *)) {
			outReactiveUsage = scaler.reactiveMaskTextureUsage;
		} else
#endif
		if (@available(macOS 14.4, iOS 17.4, *)) {
			if ([scaler respondsToSelector: @selector(reactiveTextureUsage)]) {
				outReactiveUsage = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(scaler, @selector(reactiveTextureUsage));
			}
		}
	}
	return scaler;
}

static id<MTLFXSpatialScaler> mvkCreateSpatialScaler(id<MTLDevice> mtlDev,
                                                     const MVKMetalFXScalerKey& key,
                                                     const MVKMetalFXDeviceCaps& caps,
                                                     MTLTextureUsage& outColorUsage,
                                                     MTLTextureUsage& outOutputUsage)
	API_AVAILABLE(macos(13.0), ios(16.0))
{
	outColorUsage = MTLTextureUsageShaderRead;
	outOutputUsage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite;

	Class cls = sMetalFXClasses.spatialDescClass;
	if (!cls || !caps.supportsSpatial) { return nil; }

	id rawDesc = [[cls alloc] init];
	if (!rawDesc) { return nil; }
	MTLFXSpatialScalerDescriptor* desc = (MTLFXSpatialScalerDescriptor*)rawDesc;
	desc.colorTextureFormat  = (MTLPixelFormat)key.colorFormat;
	desc.outputTextureFormat = (MTLPixelFormat)key.outputFormat;
	desc.inputWidth   = key.inputWidth;
	desc.inputHeight  = key.inputHeight;
	desc.outputWidth  = key.outputWidth;
	desc.outputHeight = key.outputHeight;

	const uint8_t cmBits = key.optionBits & 0x3u;
	if (cmBits == 2u) {
		desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
	} else if (cmBits == 1u) {
		desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
	} else {
		desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
	}

	id<MTLFXSpatialScaler> scaler = nil;
	@synchronized (mtlDev) {
		scaler = [desc newSpatialScalerWithDevice: mtlDev];
	}
	[desc release];

	if (scaler) {
		outColorUsage  = scaler.colorTextureUsage;
		outOutputUsage = scaler.outputTextureUsage;
	}
	return scaler;
}
#endif

MVKMetalFXScalerCache::MVKMetalFXScalerCache(id<MTLDevice> mtlDevice, const MVKMetalFXDeviceCaps& caps)
	: _mtlDevice([mtlDevice retain])
	, _caps(caps) {}

MVKMetalFXScalerCache::~MVKMetalFXScalerCache() {
	MVKSmallVector<MVKMetalFXScalerEntry*, 16> evicted;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (auto& kv : _features) {
			for (MVKMetalFXScalerEntry* e : kv.second.temporalLRU) { evicted.push_back(e); }
			for (MVKMetalFXScalerEntry* e : kv.second.spatialLRU)  { evicted.push_back(e); }
		}
		_features.clear();
	}
	for (MVKMetalFXScalerEntry* e : evicted) {
		releaseEntryRef(e);
	}
	[_mtlDevice release];
}

MVKMetalFXScalerEntry* MVKMetalFXScalerCache::acquireOrCreateTemporal(uint32_t featureID,
                                                                      const void* queueKey,
                                                                      const MVKMetalFXScalerKey& key,
                                                                      uint64_t& outResetEpoch,
                                                                      MVKMetalFXTelemetry& telemetry) {
	outResetEpoch = 0u;
	if (!_caps.supportsTemporal) { return nullptr; }
	const FeatureQueueKey fqKey{ featureID, queueKey };

	{
		std::lock_guard<std::mutex> lock(_lock);
		auto it = _features.find(fqKey);
		if (it != _features.end()) {
			FeatureState& fs = it->second;
			for (MVKMetalFXScalerEntry* e : fs.temporalLRU) {
				if (e->key == key) {
					e->lastUsedSerial = ++_lruClock;
					if (fs.activeTemporalEntryId != e->entryId) {
						fs.activeTemporalEntryId = e->entryId;
						fs.resetEpoch++;
					}
					outResetEpoch = fs.resetEpoch;
					e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
					telemetry.bumpScalerCacheHits();
					return e;
				}
			}
		}
	}

	id newScaler = nil;
	MTLTextureUsage cU = MTLTextureUsageShaderRead;
	MTLTextureUsage dU = MTLTextureUsageShaderRead;
	MTLTextureUsage mU = MTLTextureUsageShaderRead;
	MTLTextureUsage oU = MTLTextureUsageRenderTarget;
	MTLTextureUsage rU = MTLTextureUsageShaderRead;
#if MVK_USE_METALFX
	if (@available(macOS 13.0, iOS 16.0, *)) {
		newScaler = mvkCreateTemporalScaler(_mtlDevice, key, _caps, cU, dU, mU, oU, rU);
	}
#else
	(void)cU; (void)dU; (void)mU; (void)oU; (void)rU;
#endif
	if (newScaler == nil) { return nullptr; }

	MVKMetalFXScalerEntry* created = nullptr;
	MVKMetalFXScalerEntry* winner = nullptr;
	MVKSmallVector<MVKMetalFXScalerEntry*, 4> evicted;
	{
		std::lock_guard<std::mutex> lock(_lock);
		FeatureState& fs = _features[fqKey];
		for (MVKMetalFXScalerEntry* e : fs.temporalLRU) {
			if (e->key == key) {
				e->lastUsedSerial = ++_lruClock;
				if (fs.activeTemporalEntryId != e->entryId) {
					fs.activeTemporalEntryId = e->entryId;
					fs.resetEpoch++;
				}
				outResetEpoch = fs.resetEpoch;
				e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
				winner = e;
				break;
			}
		}
		if (!winner) {
			uint64_t newId = ++_nextEntryId;
			created = new MVKMetalFXScalerEntry(key, newScaler, _mtlDevice, newId, cU, dU, mU, oU, rU);
			newScaler = nil;
			if (fs.temporalLRU.size() >= kMaxTemporalLRU) {
				size_t oldestIdx = 0u;
				for (size_t i = 1u; i < fs.temporalLRU.size(); ++i) {
					if (fs.temporalLRU[i]->lastUsedSerial < fs.temporalLRU[oldestIdx]->lastUsedSerial) {
						oldestIdx = i;
					}
				}
				evicted.push_back(fs.temporalLRU[oldestIdx]);
				fs.temporalLRU[oldestIdx] = created;
			} else {
				fs.temporalLRU.push_back(created);
			}
			created->lastUsedSerial = ++_lruClock;
			created->activeRefCount.fetch_add(1u, std::memory_order_acq_rel); // +1 caller ref
			fs.activeTemporalEntryId = created->entryId;
			fs.resetEpoch++;
			outResetEpoch = fs.resetEpoch;
			telemetry.bumpScalerCreations();
			winner = created;
			created = nullptr;

			// Enforce global Temporal scaler cap across all feature buckets (never evicting winner
			// and never erasing the active fqKey bucket so its drsCeiling/resetEpoch survive).
			size_t totalTemporal = 0u;
			for (const auto& kv : _features) { totalTemporal += kv.second.temporalLRU.size(); }
			while (totalTemporal > kGlobalMaxTemporal) {
				auto victimBucket = _features.end();
				size_t victimIdx = 0u;
				uint64_t oldestSerial = ~0ull;
				for (auto it = _features.begin(); it != _features.end(); ++it) {
					auto& vec = it->second.temporalLRU;
					for (size_t i = 0u; i < vec.size(); ++i) {
						MVKMetalFXScalerEntry* cand = vec[i];
						if (cand == winner) { continue; }
						if (cand->lastUsedSerial < oldestSerial) {
							oldestSerial = cand->lastUsedSerial;
							victimBucket = it;
							victimIdx = i;
						}
					}
				}
				if (victimBucket == _features.end()) { break; }
				auto& vec = victimBucket->second.temporalLRU;
				evicted.push_back(vec[victimIdx]);
				vec.erase(vec.begin() + (ptrdiff_t)victimIdx);
				--totalTemporal;
				if (victimBucket->first != fqKey &&
				    victimBucket->second.temporalLRU.empty() &&
				    victimBucket->second.spatialLRU.empty()) {
					_features.erase(victimBucket);
				}
			}
		}
	}

	if (newScaler != nil) {
		@synchronized (_mtlDevice) {
			[newScaler release];
		}
	}
	if (created) { releaseEntryRef(created); }
	for (MVKMetalFXScalerEntry* e : evicted) { releaseEntryRef(e); }
	return winner;
}

MVKMetalFXScalerEntry* MVKMetalFXScalerCache::acquireOrCreateSpatial(uint32_t featureID,
                                                                     const void* queueKey,
                                                                     const MVKMetalFXScalerKey& key,
                                                                     MVKMetalFXTelemetry& telemetry) {
	if (!_caps.supportsSpatial) { return nullptr; }
	const FeatureQueueKey fqKey{ featureID, queueKey };

	{
		std::lock_guard<std::mutex> lock(_lock);
		auto it = _features.find(fqKey);
		if (it != _features.end()) {
			FeatureState& fs = it->second;
			for (MVKMetalFXScalerEntry* e : fs.spatialLRU) {
				if (e->key == key) {
					e->lastUsedSerial = ++_lruClock;
					fs.activeTemporalEntryId = 0u;
					fs.resetEpoch++;
					e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
					telemetry.bumpScalerCacheHits();
					return e;
				}
			}
		}
	}

	id newScaler = nil;
	MTLTextureUsage cU = MTLTextureUsageShaderRead;
	MTLTextureUsage oU = MTLTextureUsageRenderTarget;
#if MVK_USE_METALFX
	if (@available(macOS 13.0, iOS 16.0, *)) {
		newScaler = mvkCreateSpatialScaler(_mtlDevice, key, _caps, cU, oU);
	}
#else
	(void)cU; (void)oU;
#endif
	if (newScaler == nil) { return nullptr; }

	MVKMetalFXScalerEntry* created = nullptr;
	MVKMetalFXScalerEntry* winner = nullptr;
	MVKSmallVector<MVKMetalFXScalerEntry*, 4> evicted;
	{
		std::lock_guard<std::mutex> lock(_lock);
		FeatureState& fs = _features[fqKey];
		for (MVKMetalFXScalerEntry* e : fs.spatialLRU) {
			if (e->key == key) {
				e->lastUsedSerial = ++_lruClock;
				fs.activeTemporalEntryId = 0u;
				fs.resetEpoch++;
				e->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
				winner = e;
				break;
			}
		}
		if (!winner) {
			uint64_t newId = ++_nextEntryId;
			created = new MVKMetalFXScalerEntry(key, newScaler, _mtlDevice, newId,
			                                    cU, MTLTextureUsageUnknown, MTLTextureUsageUnknown,
			                                    oU, MTLTextureUsageUnknown);
			newScaler = nil;
			if (fs.spatialLRU.size() >= kMaxSpatialLRU) {
				size_t oldestIdx = 0u;
				for (size_t i = 1u; i < fs.spatialLRU.size(); ++i) {
					if (fs.spatialLRU[i]->lastUsedSerial < fs.spatialLRU[oldestIdx]->lastUsedSerial) {
						oldestIdx = i;
					}
				}
				evicted.push_back(fs.spatialLRU[oldestIdx]);
				fs.spatialLRU[oldestIdx] = created;
			} else {
				fs.spatialLRU.push_back(created);
			}
			created->lastUsedSerial = ++_lruClock;
			created->activeRefCount.fetch_add(1u, std::memory_order_acq_rel); // +1 caller ref
			fs.activeTemporalEntryId = 0u;
			fs.resetEpoch++;
			telemetry.bumpScalerCreations();
			winner = created;
			created = nullptr;

			// Enforce global Spatial scaler cap across all feature buckets.
			size_t totalSpatial = 0u;
			for (const auto& kv : _features) { totalSpatial += kv.second.spatialLRU.size(); }
			while (totalSpatial > kGlobalMaxSpatial) {
				auto victimBucket = _features.end();
				size_t victimIdx = 0u;
				uint64_t oldestSerial = ~0ull;
				for (auto it = _features.begin(); it != _features.end(); ++it) {
					auto& vec = it->second.spatialLRU;
					for (size_t i = 0u; i < vec.size(); ++i) {
						MVKMetalFXScalerEntry* cand = vec[i];
						if (cand == winner) { continue; }
						if (cand->lastUsedSerial < oldestSerial) {
							oldestSerial = cand->lastUsedSerial;
							victimBucket = it;
							victimIdx = i;
						}
					}
				}
				if (victimBucket == _features.end()) { break; }
				auto& vec = victimBucket->second.spatialLRU;
				evicted.push_back(vec[victimIdx]);
				vec.erase(vec.begin() + (ptrdiff_t)victimIdx);
				--totalSpatial;
				if (victimBucket->first != fqKey &&
				    victimBucket->second.temporalLRU.empty() &&
				    victimBucket->second.spatialLRU.empty()) {
					_features.erase(victimBucket);
				}
			}
		}
	}

	if (newScaler != nil) {
		@synchronized (_mtlDevice) {
			[newScaler release];
		}
	}
	if (created) { releaseEntryRef(created); }
	for (MVKMetalFXScalerEntry* e : evicted) { releaseEntryRef(e); }
	return winner;
}

void MVKMetalFXScalerCache::bumpResetEpochIfPresent(uint32_t featureID, const void* queueKey) {
	std::lock_guard<std::mutex> lock(_lock);
	auto it = _features.find(FeatureQueueKey{ featureID, queueKey });
	if (it == _features.end()) { return; }
	it->second.activeTemporalEntryId = 0u;
	it->second.resetEpoch++;
}

void MVKMetalFXScalerCache::resolveDRSCeiling(uint32_t featureID,
                                              const void* queueKey,
                                              uint32_t cw, uint32_t ch,
                                              uint32_t renderW, uint32_t renderH,
                                              uint32_t outW, uint32_t outH,
                                              uint32_t& outDescInW, uint32_t& outDescInH) {
	std::lock_guard<std::mutex> lock(_lock);
	FeatureState& fs = _features[FeatureQueueKey{ featureID, queueKey }];
	if (fs.drsBackingW != cw || fs.drsBackingH != ch || fs.drsOutW != outW || fs.drsOutH != outH) {
		fs.drsBackingW = cw;
		fs.drsBackingH = ch;
		fs.drsOutW = outW;
		fs.drsOutH = outH;
		fs.drsCeilingW = 0u;
		fs.drsCeilingH = 0u;
	}
	if (fs.drsCeilingW == 0u || renderW > fs.drsCeilingW || renderH > fs.drsCeilingH) {
		if ((uint64_t)cw * (uint64_t)ch <= 2ull * (uint64_t)renderW * (uint64_t)renderH) {
			fs.drsCeilingW = cw;
			fs.drsCeilingH = ch;
		} else {
			const double maxScaleX = (double)outW / ((double)_caps.devMinScale * (double)renderW);
			const double maxScaleY = (double)outH / ((double)_caps.devMinScale * (double)renderH);
			const double grow = std::max(1.0, std::min({
				4.0 / 3.0,
				(double)cw / (double)renderW,
				(double)ch / (double)renderH,
				maxScaleX,
				maxScaleY
			}));
			auto evenCeilClamp = [](double v, uint32_t lo, uint32_t hi) -> uint32_t {
				uint32_t r = ((uint32_t)std::ceil(v) + 1u) & ~1u;
				if (r < lo) { r = lo; }
				if (r > hi) { r = hi; }
				return r;
			};
			const uint32_t maxAllowedW = std::max(renderW, std::min({ cw, outW, (uint32_t)std::floor((double)outW / (double)_caps.devMinScale) }));
			const uint32_t maxAllowedH = std::max(renderH, std::min({ ch, outH, (uint32_t)std::floor((double)outH / (double)_caps.devMinScale) }));
			const uint32_t newW = evenCeilClamp((double)renderW * grow, renderW, maxAllowedW);
			const uint32_t newH = evenCeilClamp((double)renderH * grow, renderH, maxAllowedH);
			fs.drsCeilingW = std::max(fs.drsCeilingW, newW);
			fs.drsCeilingH = std::max(fs.drsCeilingH, newH);
			const float cScaleX = (float)outW / (float)fs.drsCeilingW;
			const float cScaleY = (float)outH / (float)fs.drsCeilingH;
			const float cMax = std::max(cScaleX, cScaleY);
			const float cDrift = (cMax > 0.0f) ? (std::fabs(cScaleX - cScaleY) / cMax) : 1.0f;
			if (cDrift > 0.02f) {
				fs.drsCeilingW = cw;
				fs.drsCeilingH = ch;
			}
		}
	}
	if (fs.drsCeilingW > 0u) {
		_anyDRSCeilingActive.store(true, std::memory_order_release);
	}
	outDescInW = fs.drsCeilingW;
	outDescInH = fs.drsCeilingH;
}

bool MVKMetalFXScalerCache::isDRSLatched(uint32_t featureID, const void* queueKey) {
	std::lock_guard<std::mutex> lock(_lock);
	auto it = _features.find(FeatureQueueKey{ featureID, queueKey });
	return (it != _features.end()) && it->second.drsLatched;
}

void MVKMetalFXScalerCache::latchDRS(uint32_t featureID, const void* queueKey) {
	std::lock_guard<std::mutex> lock(_lock);
	_features[FeatureQueueKey{ featureID, queueKey }].drsLatched = true;
}

void MVKMetalFXScalerCache::retireFeature(uint32_t featureID, MVKMetalFXScratchPool& scratchPool) {
	MVKSmallVector<MVKMetalFXScalerEntry*, 8> evicted;
	bool becameEmpty = false;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (auto it = _features.begin(); it != _features.end(); ) {
			if (it->first.featureID == featureID) {
				for (MVKMetalFXScalerEntry* e : it->second.temporalLRU) { evicted.push_back(e); }
				for (MVKMetalFXScalerEntry* e : it->second.spatialLRU)  { evicted.push_back(e); }
				it = _features.erase(it);
			} else {
				++it;
			}
		}
		becameEmpty = _features.empty();
		if (becameEmpty) {
			_anyDRSCeilingActive.store(false, std::memory_order_release);
		}
	}
	for (MVKMetalFXScalerEntry* e : evicted) {
		releaseEntryRef(e);
	}
	if (becameEmpty) {
		scratchPool.purgeIdle();
	}
}

void MVKMetalFXScalerCache::retireAllFeatures(MVKMetalFXScratchPool& scratchPool) {
	MVKSmallVector<MVKMetalFXScalerEntry*, 16> evicted;
	{
		std::lock_guard<std::mutex> lock(_lock);
		for (auto& kv : _features) {
			for (MVKMetalFXScalerEntry* e : kv.second.temporalLRU) { evicted.push_back(e); }
			for (MVKMetalFXScalerEntry* e : kv.second.spatialLRU)  { evicted.push_back(e); }
		}
		_features.clear();
		_anyDRSCeilingActive.store(false, std::memory_order_release);
	}
	for (MVKMetalFXScalerEntry* e : evicted) {
		releaseEntryRef(e);
	}
	scratchPool.purgeIdle();
}


#pragma mark -
#pragma mark MVKMetalFXManager Facade

bool MVKMetalFXManager::isSupportedMTLDevice(id<MTLDevice> mtlDevice) {
#if MVK_USE_METALFX
	if (!mtlDevice) { return false; }
	mvkEnsureMetalFXFrameworkLoaded();
	if (@available(macOS 13.0, iOS 16.0, *)) {
		Class tCls = sMetalFXClasses.temporalDescClass;
		if (tCls && [tCls respondsToSelector: @selector(supportsDevice:)]) {
			return (((BOOL (*)(id, SEL, id<MTLDevice>))objc_msgSend)(tCls, @selector(supportsDevice:), mtlDevice) == YES);
		}
	}
#else
	(void)mtlDevice;
#endif
	return false;
}

MVKMetalFXDeviceCaps MVKMetalFXManager::probeDeviceCaps(id<MTLDevice> mtlDevice) {
	MVKMetalFXDeviceCaps caps = {};
	if (!mtlDevice) { return caps; }

#if MVK_USE_METALFX
	if (@available(macOS 14.0, iOS 17.0, *)) { caps.supportsMacOS14Props = true; }
	if (@available(macOS 14.4, iOS 17.4, *)) { caps.supportsMacOS144Reactive = true; }
#if MVK_XCODE_27
	if (@available(macOS 27.0, iOS 27.0, *)) { caps.supportsMacOS27Props = true; }
#endif

	if (@available(macOS 13.0, iOS 16.0, *)) {
		Class tCls = sMetalFXClasses.temporalDescClass;
		if (tCls && [tCls respondsToSelector: @selector(supportsDevice:)]) {
			caps.supportsTemporal = (((BOOL (*)(id, SEL, id<MTLDevice>))objc_msgSend)(tCls, @selector(supportsDevice:), mtlDevice) == YES);
		}
		if (caps.supportsTemporal) {
			if (@available(macOS 14.0, iOS 17.0, *)) {
				if ([tCls respondsToSelector: @selector(supportedInputContentMinScaleForDevice:)]) {
					float minS = ((float (*)(id, SEL, id<MTLDevice>))objc_msgSend)(
						tCls, @selector(supportedInputContentMinScaleForDevice:), mtlDevice);
					if (std::isfinite(minS) && minS >= 1.0f) { caps.devMinScale = minS; }
				}
				if ([tCls respondsToSelector: @selector(supportedInputContentMaxScaleForDevice:)]) {
					float maxS = ((float (*)(id, SEL, id<MTLDevice>))objc_msgSend)(
						tCls, @selector(supportedInputContentMaxScaleForDevice:), mtlDevice);
					if (std::isfinite(maxS) && maxS >= caps.devMinScale) { caps.devMaxScale = maxS; }
				}
			}
		}
		Class sCls = sMetalFXClasses.spatialDescClass;
		if (sCls && [sCls respondsToSelector: @selector(supportsDevice:)]) {
			caps.supportsSpatial = (((BOOL (*)(id, SEL, id<MTLDevice>))objc_msgSend)(sCls, @selector(supportsDevice:), mtlDevice) == YES);
		}
	}
#endif
	return caps;
}

MVKMetalFXManager::MVKMetalFXManager(MVKDevice* device)
	: MVKBaseDeviceObject(device)
	, _caps(probeDeviceCaps(getMTLDevice()))
	, _telemetry(mvkMetalFXTestObs())
	, _viewRegistry(getMTLDevice(),
	                device ? device->isMetalFXTestKeepDepthSwizzle() : false,
	                device ? device->isMetalFXTestStaleViewToken() : false)
	, _helperPipelines(getMTLDevice())
	, _scratchPool(getMTLDevice(), device ? device->getLiveDeviceToken() : nullptr)
	, _scalerCache(getMTLDevice(), _caps) {}

MVKMetalFXManager::~MVKMetalFXManager() {
	_telemetry.emitIfArmed();
	_bankStaging.clearAllPendingSets();
	_scalerCache.retireAllFeatures(_scratchPool);
}

void MVKMetalFXManager::invalidateImageBacking(MVKImage* image) {
	_viewRegistry.invalidateImageBacking(image);
}

void MVKMetalFXManager::unregisterImageView(MVKImageView* view) {
	_viewRegistry.unregisterImageView(view);
}

void MVKMetalFXManager::unregisterImage(MVKImage* image) {
	_viewRegistry.unregisterImage(image);
}

void MVKMetalFXManager::retireFeature(uint32_t featureID) {
	_scalerCache.retireFeature(featureID, _scratchPool);
}

void MVKMetalFXManager::retireAllFeatures() {
	_bankStaging.clearAllPendingSets();
	_scalerCache.retireAllFeatures(_scratchPool);
}

void MVKMetalFXManager::clearPendingInteropSet(const void* dstSetKey) {
	_bankStaging.clearPendingSet(dstSetKey);
}

void MVKMetalFXManager::clearPendingInteropSetsInRange(const void* rangeBegin, const void* rangeEnd) {
	_bankStaging.clearPendingSetsInRange(rangeBegin, rangeEnd);
}

bool MVKMetalFXManager::isValidInteropUboWrite(const VkWriteDescriptorSet& uboWrite,
                                               uint32_t* outBankIdx,
                                               bool* outIsRegionB,
                                               bool* outIsBootstrap) {
	if (outBankIdx)     { *outBankIdx = 0u; }
	if (outIsRegionB)   { *outIsRegionB = false; }
	if (outIsBootstrap) { *outIsBootstrap = false; }

	if (uboWrite.dstBinding != MVK_METALFX_BINDING_UNIFORM ||
	    uboWrite.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
	    uboWrite.descriptorCount < 1u ||
	    !uboWrite.pBufferInfo) {
		return false;
	}
	MVKBuffer* sentinelBuf = (MVKBuffer*)uboWrite.pBufferInfo[0].buffer;
	if (!sentinelBuf || sentinelBuf->getByteCount() != MVK_METALFX_SENTINEL_BYTES) {
		return false;
	}
	const uint8_t* hostBase = (const uint8_t*)sentinelBuf->getHostMemoryAddress();
	if (!hostBase) { return false; }

	const VkDeviceSize bufSize = sentinelBuf->getByteCount();
	const VkDeviceSize uboOffset = uboWrite.pBufferInfo[0].offset;
	const VkDeviceSize uboRange = uboWrite.pBufferInfo[0].range;

	// Region B [8192..16384): host-only synchronous lifecycle control packet.
	if (uboOffset >= MVK_METALFX_CTRL_REGION_OFFSET && uboOffset < MVK_METALFX_CMD_REGION_OFFSET) {
		if (uboOffset > bufSize || sizeof(MVKMetalFXControlPacket) > bufSize - uboOffset) { return false; }
		if (uboRange != VK_WHOLE_SIZE && uboRange < sizeof(MVKMetalFXControlPacket)) { return false; }
		MVKMetalFXControlPacket ctrl = {};
		memcpy(&ctrl, hostBase + uboOffset, sizeof(ctrl));
		if (ctrl.magicLo != MVK_METALFX_MAGIC_LO ||
		    ctrl.magicHi != MVK_METALFX_CTRL_MAGIC_HI ||
		    ctrl.version != MVK_METALFX_WIRE_VERSION) {
			return false;
		}
		const uint32_t wantCRC = mvkMetalFXCRC32C(&ctrl, offsetof(MVKMetalFXControlPacket, crc32c));
		if (ctrl.crc32c != wantCRC) { return false; }
		if (outIsRegionB) { *outIsRegionB = true; }
		return true;
	}

	// Region A [0..8192): command-stream eval staging bank or magic-stamped seq==0 bootstrap.
	if (uboOffset >= MVK_METALFX_CTRL_REGION_OFFSET) { return false; }
	if ((uboOffset % MVK_METALFX_BANK_STRIDE) != 0u) { return false; }
	const uint32_t bankIdx = (uint32_t)(uboOffset / MVK_METALFX_BANK_STRIDE);
	if (bankIdx >= MVK_METALFX_BANK_COUNT) { return false; }
	if (uboOffset > bufSize || sizeof(MVKMetalFXPacket) > bufSize - uboOffset) { return false; }
	if (uboRange != VK_WHOLE_SIZE && uboRange < sizeof(MVKMetalFXPacket)) { return false; }

	MVKMetalFXPacket hdr = {};
	memcpy(&hdr, hostBase + uboOffset, sizeof(hdr));
	if (hdr.magicLo != MVK_METALFX_MAGIC_LO ||
	    hdr.magicHi != MVK_METALFX_EVAL_MAGIC_HI ||
	    hdr.version != MVK_METALFX_WIRE_VERSION) {
		return false;
	}
	if (hdr.seq == 0u) {
		// Magic-stamped bootstrap write during NVSDK_NGX_VULKAN_Init* (zero acceptance of magicLo == 0).
		if (uboOffset == 0u && (uboRange == MVK_METALFX_BANK_STRIDE || uboRange == VK_WHOLE_SIZE)) {
			if (outBankIdx)     { *outBankIdx = 0u; }
			if (outIsBootstrap) { *outIsBootstrap = true; }
			return true;
		}
		return false;
	}
	if (hdr.bankIndex != bankIdx) { return false; }
	const uint32_t wantCRC = mvkMetalFXCRC32C(&hdr, offsetof(MVKMetalFXPacket, crc32c));
	if (hdr.crc32c != wantCRC) { return false; }
	if (outBankIdx) { *outBankIdx = bankIdx; }
	return true;
}

bool MVKMetalFXManager::consumeBank(uint32_t bankIndex,
                                    uint64_t expectedSeq,
                                    MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]) {
	return _bankStaging.consumeBank(bankIndex, expectedSeq, outTokens);
}

void MVKMetalFXManager::noteConsumeBankMiss(uint32_t bankIndex, uint64_t seq) {
	_telemetry.bumpConsumeBankMisses();
	if (!_loggedConsumeBankMiss.exchange(true, std::memory_order_relaxed)) {
		MVKLogWarn("MetalFX: consumeBank miss for bank=%u seq=%llu (packet skipped).",
		           bankIndex, (unsigned long long)seq);
	}
}

bool MVKMetalFXManager::handleInteropDescriptorWrites(uint32_t numWrites,
                                                      const VkWriteDescriptorSet* pDescriptorWrites) {
	if (!pDescriptorWrites || numWrites == 0u) { return false; }

	const VkWriteDescriptorSet* lastUboWrite = nullptr;
	const void* dstSetKey = (const void*)pDescriptorWrites[0].dstSet;
	MVKImageView* stagedViews[MVK_METALFX_SLOT_COUNT] = {};
	uint8_t stagedMask = 0u;

	for (uint32_t i = 0u; i < numWrites; ++i) {
		const VkWriteDescriptorSet& w = pDescriptorWrites[i];
		if (w.dstBinding == MVK_METALFX_BINDING_UNIFORM &&
		    w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
		    w.pBufferInfo && w.descriptorCount >= 1u) {
			lastUboWrite = &w;
		} else if (((w.dstBinding == MVK_METALFX_BINDING_SAMPLED &&
		             w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
		            (w.dstBinding == MVK_METALFX_BINDING_STORAGE &&
		             w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) &&
		           w.pImageInfo && w.dstArrayElement < MVK_METALFX_SLOT_COUNT) {
			const uint32_t maxSlots = MVK_METALFX_SLOT_COUNT - w.dstArrayElement;
			const uint32_t cnt = std::min(w.descriptorCount, maxSlots);
			for (uint32_t c = 0u; c < cnt; ++c) {
				if (w.pImageInfo[c].imageView) {
					const uint32_t slot = w.dstArrayElement + c;
					stagedViews[slot] = (MVKImageView*)w.pImageInfo[c].imageView;
					stagedMask |= (uint8_t)(1u << slot);
				}
			}
		}
	}

	if (lastUboWrite) {
		uint32_t bankIdx = 0u;
		bool isRegionB = false;
		bool isBootstrap = false;
		if (!isValidInteropUboWrite(*lastUboWrite, &bankIdx, &isRegionB, &isBootstrap)) {
			return false;
		}
		MVKBuffer* sentinelBuf = (MVKBuffer*)lastUboWrite->pBufferInfo[0].buffer;
		sentinelBuf->markMetalFXSentinel(_device);

		// Pre-Case short-circuits: bootstrap confirms sentinel only; Region B dispatches control.
		if (isBootstrap) {
			return true;
		}
		const uint8_t* hostBase = (const uint8_t*)sentinelBuf->getHostMemoryAddress();
		const VkDeviceSize uboOffset = lastUboWrite->pBufferInfo[0].offset;
		if (isRegionB) {
			MVKMetalFXControlPacket ctrl = {};
			memcpy(&ctrl, hostBase + uboOffset, sizeof(ctrl));
			if (ctrl.opcode == MVK_METALFX_OPCODE_RELEASE_FEAT) {
				retireFeature(ctrl.featureID);
			} else if (ctrl.opcode == MVK_METALFX_OPCODE_SHUTDOWN_DEV) {
				retireAllFeatures();
			}
			return true;
		}

		// Region A eval commit (Case 0 unsplit or Case 2 split UBO commit).
		MVKMetalFXPacket hdr = {};
		memcpy(&hdr, hostBase + uboOffset, sizeof(hdr));

		MVKMetalFXViewToken resolvedTokens[MVK_METALFX_SLOT_COUNT] = {};
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			resolvedTokens[s] = { 0u, MVK_METALFX_INVALID_VIEW_SLOT, 0u };
		}
		if (stagedMask != 0u) {
			_viewRegistry.registerOrLookupViews(stagedViews, resolvedTokens);
		}
		uint8_t mergedMask = stagedMask;
		_bankStaging.takePendingPreTokensForCommit(dstSetKey, resolvedTokens, mergedMask);

		// Publish bank BEFORE linking post-UBO pending state so concurrent Case-1 image writes see seq.
		_bankStaging.stageBank(bankIdx, hdr.seq, resolvedTokens, (mergedMask == 0u) ? dstSetKey : nullptr);
		if (mergedMask == 0u) {
			_bankStaging.linkPendingPostUbo(dstSetKey, bankIdx, hdr.seq);
		}
		return true;
	}

	if (stagedMask != 0u) {
		// Case 1 — Image-only write (Images-first or UBO-first split).
		// Return true strictly when patching a confirmed UBO-first staged bank;
		// speculative preTokens return false so Core<false>() writes real GPU descriptors
		// for any ordinary non-sentinel set sharing the 3-binding interop layout.
		MVKMetalFXViewToken resolvedTokens[MVK_METALFX_SLOT_COUNT] = {};
		_viewRegistry.registerOrLookupViews(stagedViews, resolvedTokens);
		return _bankStaging.recordPendingImageWrite(dstSetKey, resolvedTokens, stagedMask);
	}

	return false;
}


#pragma mark -
#pragma mark 7-Step Upscale Execution Pipeline

namespace {

struct ScopedScalerEntryRef {
	MVKMetalFXScalerEntry* ptr = nullptr;
	~ScopedScalerEntryRef() {
		if (ptr) { MVKMetalFXScalerCache::releaseEntryRef(ptr); }
	}
	void reset(MVKMetalFXScalerEntry* p = nullptr) {
		if (ptr) { MVKMetalFXScalerCache::releaseEntryRef(ptr); }
		ptr = p;
	}
};

struct ScopedScratchRef {
	MVKMetalFXScratchEntry* ptr = nullptr;
	~ScopedScratchRef() {
		if (ptr) { MVKMetalFXScratchPool::releaseEntryRef(ptr); }
	}
	void reset(MVKMetalFXScratchEntry* p = nullptr) {
		if (ptr) { MVKMetalFXScratchPool::releaseEntryRef(ptr); }
		ptr = p;
	}
};

struct ScopedScratchTrim {
	MVKMetalFXScratchPool* pool = nullptr;
	uint64_t* frameStamp = nullptr;
	~ScopedScratchTrim() {
		if (pool && frameStamp && *frameStamp != 0u) {
			pool->trimToBudget(*frameStamp);
		}
	}
};

struct ScopedResolvedViews {
	id<MTLDevice> mtlDevice = nil;
	MVKMetalFXViewRegistry::ResolvedView views[MVK_METALFX_SLOT_COUNT] = {};

	explicit ScopedResolvedViews(id<MTLDevice> dev) : mtlDevice(dev) {}

	void transferToCommandBuffer(MVKCommandEncoder* cmdEncoder) {
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			if (views[s].viewTex != nil) {
				cmdEncoder->transferRetainedMetalFXTexture(views[s].viewTex);
				views[s].viewTex = nil;
			}
		}
	}

	~ScopedResolvedViews() {
		MVKSmallVector<id, 16> toDrop;
		for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
			if (views[s].viewTex != nil) {
				toDrop.push_back(views[s].viewTex);
				views[s].viewTex = nil;
			}
		}
		mvkReleaseObjCList(mtlDevice, toDrop);
	}
};

} // anonymous namespace

bool MVKMetalFXManager::encodeCatmullRomFallback(MVKCommandEncoder* cmdEncoder,
                                                 const MVKMetalFXPacket& pkt,
                                                 const void* queueKey,
                                                 id<MTLTexture> colorTex,
                                                 id<MTLTexture> outTex,
                                                 bool skipHistoryBump) {
	if (!skipHistoryBump) {
		_scalerCache.bumpResetEpochIfPresent(pkt.featureID, queueKey);
	}

	MVKPixelFormats* pixFmts = getPixelFormats();
	const MVKFormatType inFmtType = pixFmts->getFormatType(colorTex.pixelFormat);
	const MVKFormatType outFmtType = pixFmts->getFormatType(outTex.pixelFormat);
	const bool outHasWriteCap = mvkIsAnyFlagEnabled(pixFmts->getCapabilities(outTex.pixelFormat), kMVKMTLFmtCapsWrite);
	if (!outHasWriteCap || !mvkIsFloatOrHalfColorType(inFmtType) || !mvkIsFloatOrHalfColorType(outFmtType)) {
		cmdEncoder->reportMetalFXEncodeError(
			VK_ERROR_FORMAT_NOT_SUPPORTED,
			"MetalFX Catmull-Rom fallback requires float/normalized shader-writable output and non-integer color.");
		return false;
	}

	MVKMetalFXHelperPipelines::HelperPSOs psos = {};
	std::string compileErr;
	if (!_helperPipelines.acquire(psos, compileErr)) {
		if (!compileErr.empty()) {
			cmdEncoder->reportMetalFXEncodeError(VK_ERROR_INITIALIZATION_FAILED, compileErr.c_str());
		}
		return false;
	}

	const uint32_t renderW = pkt.renderWidth;
	const uint32_t renderH = pkt.renderHeight;
	const uint32_t outW    = pkt.outputWidth;
	const uint32_t outH    = pkt.outputHeight;

	uint64_t frameStamp = 0u;
	ScopedScratchTrim scratchTrim{ &_scratchPool, &frameStamp };
	auto leaseScratch = [&](const MVKMetalFXScratchKey& k, ScopedScratchRef& dst) -> bool {
		if (frameStamp == 0u) { frameStamp = _scratchPool.nextFrameStamp(); }
		dst.reset(_scratchPool.lease(k, frameStamp));
		if (!dst.ptr) { return false; }
		cmdEncoder->retainMetalFXScratchForCB(dst.ptr);
		return true;
	};

	ScopedScratchRef colorCropRef;
	id<MTLTexture> srcColor = colorTex;
	uint32_t srcOffX = pkt.colorOffsetX;
	uint32_t srcOffY = pkt.colorOffsetY;
	if (!(colorTex.usage & MTLTextureUsageShaderRead)) {
		MVKMetalFXScratchKey ck = { queueKey, MVKMetalFXScratchKind::ColorCrop, colorTex.pixelFormat,
		                            renderW, renderH, MTLTextureUsageShaderRead };
		if (!leaseScratch(ck, colorCropRef)) { return false; }
		srcColor = colorCropRef.ptr->tex;
		srcOffX = 0u;
		srcOffY = 0u;
	}

	const bool canDirectWrite = ((outTex.usage & MTLTextureUsageShaderWrite) != 0u) &&
	                            mvkMTLSwizzleIsIdentity(outTex.swizzle);
	ScopedScratchRef outProxyRef;
	id<MTLTexture> dstTarget = outTex;
	uint32_t dstOffX = pkt.outputOffsetX;
	uint32_t dstOffY = pkt.outputOffsetY;
	if (!canDirectWrite) {
		MVKMetalFXScratchKey ok = { queueKey, MVKMetalFXScratchKind::OutputProxy, outTex.pixelFormat,
		                            outW, outH, MTLTextureUsageShaderWrite };
		if (!leaseScratch(ok, outProxyRef)) { return false; }
		dstTarget = outProxyRef.ptr->tex;
		dstOffX = 0u;
		dstOffY = 0u;
		_telemetry.bumpProxyFallbacks();
	} else {
		_telemetry.bumpZeroCopyHits();
	}

	cmdEncoder->endCurrentMetalEncoding();

	if (colorCropRef.ptr) {
		id<MTLBlitCommandEncoder> bl = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseDispatch);
		[bl copyFromTexture: colorTex
		        sourceSlice: 0
		        sourceLevel: 0
		       sourceOrigin: MTLOriginMake(pkt.colorOffsetX, pkt.colorOffsetY, 0)
		         sourceSize: MTLSizeMake(renderW, renderH, 1)
		          toTexture: colorCropRef.ptr->tex
		   destinationSlice: 0
		   destinationLevel: 0
		  destinationOrigin: MTLOriginMake(0, 0, 0)];
		srcColor = mvkWrapCroppedSwizzle(cmdEncoder, bl, colorCropRef.ptr->tex, colorTex);
		cmdEncoder->endCurrentMetalEncoding();
		cmdEncoder->setBarrier(1ull << kMVKBarrierStageCompute, 1ull << kMVKBarrierStageCompute);
	}

	struct { uint32_t srcOff[2]; uint32_t srcExt[2]; uint32_t dstOff[2]; uint32_t dstExt[2]; } rp = {
		{ srcOffX, srcOffY }, { renderW, renderH }, { dstOffX, dstOffY }, { outW, outH }
	};
	id<MTLComputeCommandEncoder> ce = cmdEncoder->beginMetalFXInternalComputeEncoding();
	[ce setComputePipelineState: psos.catmullRom];
	[ce setTexture: srcColor atIndex: 0];
	[ce setTexture: dstTarget atIndex: 1];
	[ce setBytes: &rp length: sizeof(rp) atIndex: 0];
	[ce dispatchThreadgroups: MTLSizeMake((outW + 15u) / 16u, (outH + 15u) / 16u, 1u)
	   threadsPerThreadgroup: MTLSizeMake(16u, 16u, 1u)];
	cmdEncoder->endMetalFXInternalComputeEncoding();

	if (outProxyRef.ptr) {
		cmdEncoder->encodeMetalFXProxyBlit(outProxyRef.ptr->tex, outTex, outW, outH, pkt.outputOffsetX, pkt.outputOffsetY);
	}

	_telemetry.bumpComputeFallbackFrames();
	return true;
}

#if MVK_USE_METALFX
bool MVKMetalFXManager::encodePreNormalizePasses(MVKCommandEncoder* cmdEncoder,
                                                 const MVKMetalFXHelperPipelines::HelperPSOs& helperPSOs,
                                                 PreNormalizePlan& plan) {
	bool encodedAnyGPUWork = false;

	// Step 2a (Unlocked): Batched Crop Blits (0 encoders on zero-copy steady state).
	const bool needAnyBlit = (plan.colorCrop != nullptr) ||
	                         (plan.depthCrop != nullptr) ||
	                         (plan.mvCrop != nullptr) ||
	                         (plan.reactCrop != nullptr) ||
	                         (plan.reactTranspCrop != nullptr) ||
	                         (plan.expCrop != nullptr);
	if (needAnyBlit) {
		id<MTLBlitCommandEncoder> cropBlit = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseDispatch);
		if (plan.colorCrop) {
			id<MTLTexture> origColor = plan.bindColor;
			[cropBlit copyFromTexture: origColor sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(plan.colOffX, plan.colOffY, 0)
			               sourceSize: MTLSizeMake(plan.renderW, plan.renderH, 1)
			                toTexture: plan.colorCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.bindColor = mvkWrapCroppedSwizzle(cmdEncoder, cropBlit, plan.colorCrop->tex, origColor);
			plan.colOffX = 0u; plan.colOffY = 0u;
		}
		if (plan.depthCrop) {
			[cropBlit copyFromTexture: plan.bindDepth sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(plan.depOffX, plan.depOffY, 0)
			               sourceSize: MTLSizeMake(plan.renderW, plan.renderH, 1)
			                toTexture: plan.depthCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.bindDepth = plan.depthCrop->tex;
			plan.depOffX = 0u; plan.depOffY = 0u;
		}
		if (plan.mvCrop) {
			id<MTLTexture> origMV = plan.bindMV;
			const uint32_t copyW = plan.needMVCropForCompute ? plan.mvSrcExtW : (plan.highResMVOn27 ? plan.outW : plan.renderW);
			const uint32_t copyH = plan.needMVCropForCompute ? plan.mvSrcExtH : (plan.highResMVOn27 ? plan.outH : plan.renderH);
			[cropBlit copyFromTexture: origMV sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(plan.mvOffX, plan.mvOffY, 0)
			               sourceSize: MTLSizeMake(copyW, copyH, 1)
			                toTexture: plan.mvCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.bindMV = mvkWrapCroppedSwizzle(cmdEncoder, cropBlit, plan.mvCrop->tex, origMV);
			plan.mvOffX = 0u; plan.mvOffY = 0u;
		}
		if (plan.reactCrop) {
			id<MTLTexture> origReact = plan.bindReact;
			[cropBlit copyFromTexture: origReact sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(plan.rcOffX, plan.rcOffY, 0)
			               sourceSize: MTLSizeMake(plan.renderW, plan.renderH, 1)
			                toTexture: plan.reactCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.bindReact = mvkWrapCroppedSwizzle(cmdEncoder, cropBlit, plan.reactCrop->tex, origReact);
			plan.rcOffX = 0u; plan.rcOffY = 0u;
		}
		if (plan.reactTranspCrop) {
			id<MTLTexture> origTransp = plan.bindTransp;
			[cropBlit copyFromTexture: origTransp sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(plan.rcTranspOffX, plan.rcTranspOffY, 0)
			               sourceSize: MTLSizeMake(plan.renderW, plan.renderH, 1)
			                toTexture: plan.reactTranspCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.bindTransp = mvkWrapCroppedSwizzle(cmdEncoder, cropBlit, plan.reactTranspCrop->tex, origTransp);
			plan.rcTranspOffX = 0u; plan.rcTranspOffY = 0u;
		}
		if (plan.expCrop) {
			id<MTLTexture> origExp = plan.expSrcTex;
			[cropBlit copyFromTexture: origExp sourceSlice: 0 sourceLevel: 0
			             sourceOrigin: MTLOriginMake(0, 0, 0)
			               sourceSize: MTLSizeMake(1, 1, 1)
			                toTexture: plan.expCrop->tex destinationSlice: 0 destinationLevel: 0
			        destinationOrigin: MTLOriginMake(0, 0, 0)];
			plan.expSrcTex = mvkWrapCroppedSwizzle(cmdEncoder, cropBlit, plan.expCrop->tex, origExp);
		}
		cmdEncoder->endCurrentMetalEncoding();
		cmdEncoder->setBarrier(1ull << kMVKBarrierStageCompute, 1ull << kMVKBarrierStageCompute);
		encodedAnyGPUWork = true;
	}

	// Step 2b (Unlocked): Batched Helper Compute Conversions (disjoint outputs -> 0 RAW race).
	const bool needAnyCompute = plan.needPrepareMV || plan.needReactiveR8 || plan.needExposure1x1;
	if (needAnyCompute) {
		id<MTLComputeCommandEncoder> ce = cmdEncoder->beginMetalFXInternalComputeEncoding();

		if (plan.needPrepareMV) {
			const float dsX = plan.needMVDownsample ? ((float)plan.outW / (float)plan.renderW) : 1.0f;
			const float dsY = plan.needMVDownsample ? ((float)plan.outH / (float)plan.renderH) : 1.0f;
			plan.effMVScaleX = plan.needMVDownsample ? (plan.rawMVScaleX / dsX) : plan.rawMVScaleX;
			plan.effMVScaleY = plan.needMVDownsample ? (plan.rawMVScaleY / dsY) : plan.rawMVScaleY;

			// Standard subpixel projection-shift convention (lowSample = gid + 0.5 - jitter):
			// rescale prevJitter from Frame t-1 render dims into current render dims before unjittering.
			const float scalePrevX = (plan.prevRenderW > 0u) ? ((float)plan.renderW / (float)plan.prevRenderW) : 1.0f;
			const float scalePrevY = (plan.prevRenderH > 0u) ? ((float)plan.renderH / (float)plan.prevRenderH) : 1.0f;
			const float jitterDeltaX = (plan.prevJitterX * scalePrevX) - plan.rawJitterX;
			const float jitterDeltaY = (plan.prevJitterY * scalePrevY) - plan.rawJitterY;
			const float jitterSubX = (plan.needMVUnjitter && !plan.preIsReset && std::fabs(plan.effMVScaleX) > 1e-6f)
			                             ? (jitterDeltaX / plan.effMVScaleX) : 0.0f;
			const float jitterSubY = (plan.needMVUnjitter && !plan.preIsReset && std::fabs(plan.effMVScaleY) > 1e-6f)
			                             ? (jitterDeltaY / plan.effMVScaleY) : 0.0f;

			const uint32_t dstTexW = (uint32_t)plan.mvComputeOut->tex.width;
			const uint32_t dstTexH = (uint32_t)plan.mvComputeOut->tex.height;
			const uint32_t dispW = std::min(plan.mvActiveW + 1u, dstTexW);
			const uint32_t dispH = std::min(plan.mvActiveH + 1u, dstTexH);

			struct {
				uint32_t srcOff[2];
				uint32_t srcExt[2];
				uint32_t dispatchExt[2];
				uint32_t dstExt[2];
				float    sampleScale[2];
				float    jitterSub[2];
				uint32_t clampFP16;
				uint32_t downsample2x2;
			} mp = {
				{ plan.mvOffX, plan.mvOffY },
				{ plan.mvSrcExtW, plan.mvSrcExtH },
				{ dispW, dispH },
				{ plan.mvActiveW, plan.mvActiveH },
				{ dsX, dsY },
				{ jitterSubX, jitterSubY },
				plan.mvClampFP16 ? 1u : 0u,
				plan.needMVDownsample ? 1u : 0u
			};
			[ce setComputePipelineState: helperPSOs.prepareMV];
			[ce setTexture: plan.bindMV atIndex: 0];
			[ce setTexture: plan.mvComputeOut->tex atIndex: 1];
			[ce setBytes: &mp length: sizeof(mp) atIndex: 0];
			[ce dispatchThreadgroups: MTLSizeMake((dispW + 15u) / 16u, (dispH + 15u) / 16u, 1u)
			   threadsPerThreadgroup: MTLSizeMake(16u, 16u, 1u)];
			plan.bindMV = plan.mvComputeOut->tex;
			plan.mvOffX = 0u; plan.mvOffY = 0u;
		}

		if (plan.needReactiveR8) {
			const uint32_t dstTexW = (uint32_t)plan.reactR8->tex.width;
			const uint32_t dstTexH = (uint32_t)plan.reactR8->tex.height;
			const uint32_t dispW = std::min(plan.renderW + 1u, dstTexW);
			const uint32_t dispH = std::min(plan.renderH + 1u, dstTexH);

			struct {
				uint32_t srcOff[2];
				uint32_t srcTranspOff[2];
				uint32_t dstOff[2];
				uint32_t dispatchExt[2];
				uint32_t dstExt[2];
				uint32_t channelMode;
				uint32_t transpIsSingle;
			} rp = {
				{ plan.rcOffX, plan.rcOffY },
				{ plan.rcTranspOffX, plan.rcTranspOffY },
				{ 0u, 0u },
				{ dispW, dispH },
				{ plan.renderW, plan.renderH },
				plan.reactiveChannelMode,
				plan.reactiveTranspIsSingle ? 1u : 0u
			};
			[ce setComputePipelineState: helperPSOs.reactiveR8];
			[ce setTexture: plan.bindReact atIndex: 0];
			[ce setTexture: plan.reactR8->tex atIndex: 1];
			[ce setTexture: (plan.bindTransp ? plan.bindTransp : plan.bindReact) atIndex: 2];
			[ce setBytes: &rp length: sizeof(rp) atIndex: 0];
			[ce dispatchThreadgroups: MTLSizeMake((dispW + 15u) / 16u, (dispH + 15u) / 16u, 1u)
			   threadsPerThreadgroup: MTLSizeMake(16u, 16u, 1u)];
			plan.bindReact = plan.reactR8->tex;
			plan.rcOffX = 0u; plan.rcOffY = 0u;
		}

		if (plan.needExposure1x1) {
			float expParams[4] = { plan.exposureScale, 0.0f, 0.0f, 0.0f };
			[ce setComputePipelineState: helperPSOs.exposure1x1];
			[ce setTexture: plan.expSrcTex atIndex: 0];
			[ce setTexture: plan.exp1x1->tex atIndex: 1];
			[ce setBytes: expParams length: sizeof(expParams) atIndex: 0];
			[ce dispatchThreadgroups: MTLSizeMake(1u, 1u, 1u)
			   threadsPerThreadgroup: MTLSizeMake(1u, 1u, 1u)];
			plan.bindExp = plan.exp1x1->tex;
		}

		cmdEncoder->endMetalFXInternalComputeEncoding();
		cmdEncoder->setBarrier(1ull << kMVKBarrierStageCompute, 1ull << kMVKBarrierStageCompute);
		encodedAnyGPUWork = true;
	}

	return encodedAnyGPUWork;
}

void MVKMetalFXManager::encodeScalerLocked(MVKMetalFXScalerEntry* entry,
                                           const MVKMetalFXSpanContext& spanCtx,
                                           const ScalerEncodeArgs& args) {
	// Step 4 (STRICTLY NARROWED LEAF LOCK): Pure MetalFX ObjC encode + deferred history commit ONLY.
	// Zero cmdEncoder calls, zero device synchronization blocks, zero I/O or callbacks.
	if (@available(macOS 13.0, iOS 16.0, *)) {
		std::lock_guard<std::mutex> lock(entry->encodeMutex);
		if (args.isTemporal) {
			const bool localIsReset = args.pktResetFlag ||
			                          entry->isFirstFrame ||
			                          (entry->lastResetEpoch != args.observedResetEpoch);
			id<MTLFXTemporalScaler> scaler = (id<MTLFXTemporalScaler>)entry->scaler;
			scaler.colorTexture = args.bindColor;
			scaler.depthTexture = args.bindDepth;
			scaler.motionTexture = args.bindMV;
			scaler.outputTexture = args.bindOutput;
			scaler.exposureTexture = args.bindExp;
			if (args.reactiveEnabled) {
				if (@available(macOS 14.4, iOS 17.4, *)) {
					scaler.reactiveMaskTexture = args.bindReact;
				}
			}
			scaler.inputContentWidth = args.renderW;
			scaler.inputContentHeight = args.renderH;
#if MVK_XCODE_27
			if (@available(macOS 27.0, iOS 27.0, *)) {
				scaler.colorContentOffsetX = args.colOffX;
				scaler.colorContentOffsetY = args.colOffY;
				scaler.depthContentOffsetX = args.depOffX;
				scaler.depthContentOffsetY = args.depOffY;
				scaler.motionContentOffsetX = args.mvOffX;
				scaler.motionContentOffsetY = args.mvOffY;
				scaler.reactiveMaskContentOffsetX = args.rcOffX;
				scaler.reactiveMaskContentOffsetY = args.rcOffY;
				scaler.outputOffsetX = args.outOffX;
				scaler.outputOffsetY = args.outOffY;
			}
#endif
			// Standard (+1,+1)/(+1,+1) sign convention matching projection-shift subpixel jitter
			// (lowSample = gid + 0.5 - jitter).
			scaler.jitterOffsetX = args.rawJitterX;
			scaler.jitterOffsetY = args.rawJitterY;
			scaler.motionVectorScaleX = args.effMVScaleX;
			scaler.motionVectorScaleY = args.effMVScaleY;
			scaler.preExposure = args.preExposure;
			scaler.depthReversed = args.depthInverted ? YES : NO;
			scaler.reset = localIsReset ? YES : NO;
			scaler.fence = spanCtx.fxFence;

			[scaler encodeToCommandBuffer: spanCtx.mtlCmdBuffer];

			scaler.colorTexture = nil;
			scaler.depthTexture = nil;
			scaler.motionTexture = nil;
			scaler.outputTexture = nil;
			scaler.exposureTexture = nil;
			if (@available(macOS 14.4, iOS 17.4, *)) {
				scaler.reactiveMaskTexture = nil;
			}
			scaler.fence = nil;

			// Deferred history commit: strictly atomic with the MetalFX encode itself.
			entry->isFirstFrame = false;
			entry->lastResetEpoch = args.observedResetEpoch;
			entry->prevJitterX = args.rawJitterX;
			entry->prevJitterY = args.rawJitterY;
			entry->prevRenderW = args.renderW;
			entry->prevRenderH = args.renderH;
		} else {
			id<MTLFXSpatialScaler> spScaler = (id<MTLFXSpatialScaler>)entry->scaler;
			spScaler.colorTexture = args.bindColor;
			spScaler.outputTexture = args.bindOutput;
			spScaler.inputContentWidth = args.renderW;
			spScaler.inputContentHeight = args.renderH;
			spScaler.fence = spanCtx.fxFence;

			[spScaler encodeToCommandBuffer: spanCtx.mtlCmdBuffer];

			spScaler.colorTexture = nil;
			spScaler.outputTexture = nil;
			spScaler.fence = nil;
		}
	}
}
#endif

void MVKMetalFXManager::encodeUpscale(MVKCommandEncoder* cmdEncoder,
                                      const MVKMetalFXPacket& pkt,
                                      const MVKMetalFXViewToken viewTokens[MVK_METALFX_SLOT_COUNT]) {
	if (!cmdEncoder || !_device || !getMVKConfig().metalFXUpscaleEnabled) { return; }

	const bool isImmediatePrefill = !cmdEncoder->hasMetalFXCommandSubmission();
	const void* queueKey = cmdEncoder->getMetalFXQueueKey();

	if (pkt.renderWidth == 0u || pkt.renderHeight == 0u || pkt.outputWidth == 0u || pkt.outputHeight == 0u) {
		if (!isImmediatePrefill) {
			_scalerCache.bumpResetEpochIfPresent(pkt.featureID, queueKey);
		}
		return;
	}

	const uint64_t ev = _telemetry.bumpEvaluations();

	// Lift TemporalFailResetGuard above resolveLiveViews() and dimension checks so any early drop
	// (e.g. RESET=1 with OOB offset or stale view) bumps resetEpoch non-allocatingly via find().
	// Skip history reset bump during immediate-prefill record time (PREFILL=1/3).
	bool disarmResetGuard = false;
	struct TemporalFailResetGuard {
		MVKMetalFXScalerCache* cache = nullptr;
		uint32_t featureID = 0u;
		const void* queueKey = nullptr;
		bool* disarmFlag = nullptr;
		~TemporalFailResetGuard() {
			if (cache && disarmFlag && !(*disarmFlag)) {
				cache->bumpResetEpochIfPresent(featureID, queueKey);
			}
		}
	} temporalFailGuard{ isImmediatePrefill ? nullptr : &_scalerCache, pkt.featureID, queueKey, &disarmResetGuard };

	static constexpr uint32_t kMVKMetalFXMaxDim = 16384u;
	if (pkt.renderWidth > kMVKMetalFXMaxDim || pkt.renderHeight > kMVKMetalFXMaxDim ||
	    pkt.outputWidth > kMVKMetalFXMaxDim || pkt.outputHeight > kMVKMetalFXMaxDim ||
	    pkt.colorOffsetX > kMVKMetalFXMaxDim || pkt.colorOffsetY > kMVKMetalFXMaxDim ||
	    pkt.depthOffsetX > kMVKMetalFXMaxDim || pkt.depthOffsetY > kMVKMetalFXMaxDim ||
	    pkt.mvOffsetX > kMVKMetalFXMaxDim || pkt.mvOffsetY > kMVKMetalFXMaxDim ||
	    pkt.reactiveOffsetX > kMVKMetalFXMaxDim || pkt.reactiveOffsetY > kMVKMetalFXMaxDim ||
	    pkt.outputOffsetX > kMVKMetalFXMaxDim || pkt.outputOffsetY > kMVKMetalFXMaxDim) {
		return;
	}

	// -------------------------------------------------------------------------
	// Step 0 (Unlocked): View resolution, bounds/format planning, scaler & scratch leasing.
	// -------------------------------------------------------------------------
	id<MTLDevice> mtlDev = getMTLDevice();
	ScopedResolvedViews scopedViews(mtlDev);
	VkResult swapchainErr = VK_SUCCESS;
	if (!_viewRegistry.resolveLiveViews(pkt, viewTokens, scopedViews.views, _telemetry, &swapchainErr)) {
		if (swapchainErr != VK_SUCCESS) {
			cmdEncoder->reportMetalFXEncodeError(
				swapchainErr,
				"MetalFX swapchain drawable could not be acquired.");
		}
		return;
	}
	if (swapchainErr != VK_SUCCESS) {
		cmdEncoder->reportMetalFXEncodeError(
			swapchainErr,
			"MetalFX swapchain drawable could not be acquired.");
	}

	bool anySparseBound = false;
	bool anySparseAliased = false;
	for (uint32_t s = 0u; s < MVK_METALFX_SLOT_COUNT; ++s) {
		if (scopedViews.views[s].present) {
			anySparseBound |= scopedViews.views[s].isSparse;
			anySparseAliased |= scopedViews.views[s].isSparseAliased;
		}
	}
	if (anySparseAliased) {
		cmdEncoder->noteSparseAliasResourceTouched();
	}

	id<MTLTexture> colorTex  = scopedViews.views[MVK_METALFX_SLOT_COLOR].viewTex;
	id<MTLTexture> outTex    = scopedViews.views[MVK_METALFX_SLOT_OUTPUT].viewTex;
	id<MTLTexture> depthTex  = scopedViews.views[MVK_METALFX_SLOT_DEPTH].viewTex;
	id<MTLTexture> mvTex     = scopedViews.views[MVK_METALFX_SLOT_MOTION].viewTex;
	id<MTLTexture> expTex    = scopedViews.views[MVK_METALFX_SLOT_EXPOSURE].viewTex;
	id<MTLTexture> rawBias   = scopedViews.views[MVK_METALFX_SLOT_REACTIVE].viewTex;
	id<MTLTexture> rawTransp = scopedViews.views[MVK_METALFX_SLOT_TRANSPARENCY].viewTex;

	const uint32_t renderW = pkt.renderWidth;
	const uint32_t renderH = pkt.renderHeight;
	const uint32_t outW    = pkt.outputWidth;
	const uint32_t outH    = pkt.outputHeight;

	if (pkt.colorOffsetX > (uint32_t)colorTex.width || renderW > (uint32_t)colorTex.width - pkt.colorOffsetX ||
	    pkt.colorOffsetY > (uint32_t)colorTex.height || renderH > (uint32_t)colorTex.height - pkt.colorOffsetY ||
	    pkt.outputOffsetX > (uint32_t)outTex.width || outW > (uint32_t)outTex.width - pkt.outputOffsetX ||
	    pkt.outputOffsetY > (uint32_t)outTex.height || outH > (uint32_t)outTex.height - pkt.outputOffsetY) {
		return;
	}

	const float reqScaleX = (float)outW / (float)renderW;
	const float reqScaleY = (float)outH / (float)renderH;
	const float maxAxisScale = std::max(reqScaleX, reqScaleY);
	const float minAxisScale = std::min(reqScaleX, reqScaleY);
	const float aspectDrift = (maxAxisScale > 0.0f) ? (std::fabs(reqScaleX - reqScaleY) / maxAxisScale) : 0.0f;

	const bool forceSpatial = _device->isMetalFXTestForceSpatialFallback();
	const bool isHDR = (pkt.featureCreateFlags & MVK_NGX_DLSS_FLAG_IS_HDR) != 0u;
	const bool mvLowRes = (pkt.featureCreateFlags & MVK_NGX_DLSS_FLAG_MV_LOW_RES) != 0u;
	const bool mvJittered = (pkt.featureCreateFlags & MVK_NGX_DLSS_FLAG_MV_JITTERED) != 0u;
	const bool depthInverted = (pkt.featureCreateFlags & MVK_NGX_DLSS_FLAG_DEPTH_INVERTED) != 0u;

	const float rawJitterX    = mvkSanitizeFloat(pkt.jitterOffsetX, 0.0f);
	const float rawJitterY    = mvkSanitizeFloat(pkt.jitterOffsetY, 0.0f);
	const float rawMVScaleX   = (std::isfinite(pkt.mvScaleX) && pkt.mvScaleX != 0.0f) ? pkt.mvScaleX : 1.0f;
	const float rawMVScaleY   = (std::isfinite(pkt.mvScaleY) && pkt.mvScaleY != 0.0f) ? pkt.mvScaleY : 1.0f;
	const float preExposure   = (std::isfinite(pkt.preExposure) && pkt.preExposure > 0.0f) ? pkt.preExposure : 1.0f;
	const float exposureScale = (std::isfinite(pkt.exposureScale) && pkt.exposureScale > 0.0f) ? pkt.exposureScale : 1.0f;

	MVKPixelFormats* pixFmts = getPixelFormats();

	enum class DispatchMode : uint8_t { Temporal, Spatial, CatmullRom };
	DispatchMode mode = DispatchMode::CatmullRom;
	if (!isImmediatePrefill &&
	    outW >= renderW && outH >= renderH &&
	    aspectDrift <= 0.02f) {
		if (!forceSpatial &&
		    _caps.supportsTemporal &&
		    depthTex != nil &&
		    mvTex != nil &&
		    minAxisScale >= _caps.devMinScale &&
		    maxAxisScale <= _caps.devMaxScale) {
			mode = DispatchMode::Temporal;
		} else if (_caps.supportsSpatial) {
			mode = DispatchMode::Spatial;
		}
	}

	// Pre-encode identity depth swizzle + depth/MV bounds & float/half format validation.
	if (mode == DispatchMode::Temporal && depthTex != nil) {
		MTLTextureSwizzleChannels dSwiz = depthTex.swizzle;
		if (!mvkMTLSwizzleIsIdentity(dSwiz)) {
			_telemetry.bumpDepthSwizzleErrors();
			cmdEncoder->reportMetalFXEncodeError(
				VK_ERROR_FORMAT_NOT_SUPPORTED,
				"MetalFX depth texture carries non-identity swizzle.");
			return;
		}

		const uint32_t mvNeedW = mvLowRes ? renderW : outW;
		const uint32_t mvNeedH = mvLowRes ? renderH : outH;
		const bool depthBoundsOk =
			(pkt.depthOffsetX <= (uint32_t)depthTex.width && renderW <= (uint32_t)depthTex.width - pkt.depthOffsetX &&
			 pkt.depthOffsetY <= (uint32_t)depthTex.height && renderH <= (uint32_t)depthTex.height - pkt.depthOffsetY);
		const bool mvBoundsOk =
			(pkt.mvOffsetX <= (uint32_t)mvTex.width && mvNeedW <= (uint32_t)mvTex.width - pkt.mvOffsetX &&
			 pkt.mvOffsetY <= (uint32_t)mvTex.height && mvNeedH <= (uint32_t)mvTex.height - pkt.mvOffsetY);
		const bool mvFmtOk = mvkIsFloatOrHalfColorType(pixFmts->getFormatType(mvTex.pixelFormat));
		if (!depthBoundsOk || !mvBoundsOk || !mvFmtOk) {
			mode = _caps.supportsSpatial ? DispatchMode::Spatial : DispatchMode::CatmullRom;
		}
	}

	// Independent SLOT_REACTIVE & SLOT_TRANSPARENCY validation (1x1 dummy reactive never shadows transparency).
	if (!_caps.supportsMacOS144Reactive) {
		rawBias = nil;
		rawTransp = nil;
	}
	if (rawBias != nil) {
		const MVKFormatType bFmtType = pixFmts->getFormatType(rawBias.pixelFormat);
		const bool bBoundsOk =
			(pkt.reactiveOffsetX <= (uint32_t)rawBias.width && renderW <= (uint32_t)rawBias.width - pkt.reactiveOffsetX &&
			 pkt.reactiveOffsetY <= (uint32_t)rawBias.height && renderH <= (uint32_t)rawBias.height - pkt.reactiveOffsetY);
		if ((rawBias.width <= 1u && rawBias.height <= 1u) ||
		    !bBoundsOk ||
		    !mvkIsFloatOrHalfColorType(bFmtType)) {
			rawBias = nil;
		}
	}
	uint32_t transpOffX = 0u;
	uint32_t transpOffY = 0u;
	if (rawTransp != nil) {
		// In combined mode (rawBias != nil) or when a 1x1 dummy/invalid rawBias was discarded on the host,
		// force transpOff = (0, 0) so a Bias subrect offset never shifts rawTransp.
		if (rawBias == nil && !scopedViews.views[MVK_METALFX_SLOT_REACTIVE].present) {
			transpOffX = pkt.reactiveOffsetX;
			transpOffY = pkt.reactiveOffsetY;
		}
		const MVKFormatType tFmtType = pixFmts->getFormatType(rawTransp.pixelFormat);
		const bool tBoundsOk =
			(transpOffX <= (uint32_t)rawTransp.width && renderW <= (uint32_t)rawTransp.width - transpOffX &&
			 transpOffY <= (uint32_t)rawTransp.height && renderH <= (uint32_t)rawTransp.height - transpOffY);
		if ((rawTransp.width <= 1u && rawTransp.height <= 1u) ||
		    !tBoundsOk ||
		    !mvkIsFloatOrHalfColorType(tFmtType)) {
			rawTransp = nil;
		}
	}

	uint32_t reactiveChannelMode = 0u;
	id<MTLTexture> reactTex = nil;
	uint32_t effReactOffX = 0u;
	uint32_t effReactOffY = 0u;
	if (rawBias != nil && rawTransp != nil) {
		reactiveChannelMode = 2u;
		reactTex = rawBias;
		effReactOffX = pkt.reactiveOffsetX;
		effReactOffY = pkt.reactiveOffsetY;
	} else if (rawBias != nil) {
		reactiveChannelMode = 0u;
		reactTex = rawBias;
		effReactOffX = pkt.reactiveOffsetX;
		effReactOffY = pkt.reactiveOffsetY;
	} else if (rawTransp != nil) {
		reactiveChannelMode = 1u;
		reactTex = rawTransp;
		effReactOffX = transpOffX;
		effReactOffY = transpOffY;
	}
	const bool reactiveTranspIsSingle = (rawTransp != nil) && mvkIsSingleChannelColorFormat(rawTransp.pixelFormat);
	const bool biasHasSwizzle = (rawBias != nil) && scopedViews.views[MVK_METALFX_SLOT_REACTIVE].hasNonIdentitySwizzle;
	const bool transpHasSwizzle = (rawTransp != nil) && scopedViews.views[MVK_METALFX_SLOT_TRANSPARENCY].hasNonIdentitySwizzle;

	// Soft-disable exposure texture when non-float/normalized or zero-sized -> fall back to auto-exposure.
	if (expTex != nil) {
		const MVKFormatType eFmtType = pixFmts->getFormatType(expTex.pixelFormat);
		if (!mvkIsFloatOrHalfColorType(eFmtType) || expTex.width == 0u || expTex.height == 0u) {
			expTex = nil;
		}
	}

	// Deterministic exposure buffer handling: VK_BUFFER exposure resources always fall back to auto-exposure.
	bool useAutoExposure = ((pkt.featureCreateFlags & MVK_NGX_DLSS_FLAG_AUTO_EXPOSURE) != 0u) || (expTex == nil);
	if ((pkt.packetFlags & MVK_METALFX_PKT_FLAG_EXPOSURE_BUFFER) && expTex == nil) {
		if (!_loggedExposureBufferFallback.exchange(true, std::memory_order_relaxed)) {
			MVKLogWarn("MetalFX: VK_BUFFER exposure resource bound; enabling auto-exposure fallback.");
		}
		useAutoExposure = true;
	}

	const bool reactiveEnabled = (mode == DispatchMode::Temporal) && (reactTex != nil);
	// Unconditional R8Unorm descriptor format: eliminates R8Unorm vs R16Float scaler-key churn and
	// format-mismatch validation crashes under MTL_DEBUG_LAYER=1.
	const MTLPixelFormat reactiveDescFmt = reactiveEnabled ? MTLPixelFormatR8Unorm : MTLPixelFormatInvalid;
	const bool directReactiveOk =
		reactiveEnabled &&
		((reactiveChannelMode == 0u && rawBias.pixelFormat == MTLPixelFormatR8Unorm && !biasHasSwizzle) ||
		 (reactiveChannelMode == 1u && rawTransp.pixelFormat == MTLPixelFormatR8Unorm && !transpHasSwizzle));
	const bool needReactiveR8 = reactiveEnabled && !directReactiveOk;

	const bool mvHasSwizzle     = (mvTex != nil) && scopedViews.views[MVK_METALFX_SLOT_MOTION].hasNonIdentitySwizzle;
	const bool highResMVOn27    = (!mvLowRes) && _caps.supportsMacOS27Props;
	const bool needMVDownsample = (mode == DispatchMode::Temporal) && (!mvLowRes && !_caps.supportsMacOS27Props);
	const bool needMVUnjitter   = (mode == DispatchMode::Temporal) && (mvJittered && !_caps.supportsMacOS27Props);
	const bool needPrepareMV    = needMVDownsample || needMVUnjitter || ((mode == DispatchMode::Temporal) && mvHasSwizzle);
	const MTLPixelFormat mvOutFmt = (mvTex != nil && mvTex.pixelFormat == MTLPixelFormatRG32Float)
	                                    ? MTLPixelFormatRG32Float : MTLPixelFormatRG16Float;

	// Generalized oversized backing / monotonic uniform-scalar DRS ceiling sizing (macOS 14+ / iOS 17+).
	const bool allInputOffsetsZero =
		((pkt.colorOffsetX | pkt.colorOffsetY |
		  pkt.depthOffsetX | pkt.depthOffsetY |
		  pkt.mvOffsetX    | pkt.mvOffsetY    |
		  effReactOffX     | effReactOffY) == 0u);
	bool useDirectOversized = false;
	uint32_t descInW = renderW;
	uint32_t descInH = renderH;
	if (mode == DispatchMode::Temporal &&
	    (_caps.supportsMacOS27Props || (_caps.supportsMacOS14Props && allInputOffsetsZero))) {
		const uint32_t cw = (uint32_t)colorTex.width;
		const uint32_t ch = (uint32_t)colorTex.height;
		if (cw >= renderW && ch >= renderH && cw <= outW && ch <= outH) {
			const bool depthMatches =
				(depthTex != nil && (uint32_t)depthTex.width == cw && (uint32_t)depthTex.height == ch);
			const bool mvMatches =
				highResMVOn27 ||
				needPrepareMV ||
				(mvTex != nil && (uint32_t)mvTex.width == cw && (uint32_t)mvTex.height == ch);
			const bool reactMatches =
				!reactiveEnabled ||
				needReactiveR8 ||
				((uint32_t)reactTex.width == cw && (uint32_t)reactTex.height == ch);
			if (depthMatches && mvMatches && reactMatches) {
				uint32_t candW = cw;
				uint32_t candH = ch;
				if (_caps.supportsMacOS27Props && allInputOffsetsZero &&
				    (cw > renderW || ch > renderH || _scalerCache.hasAnyDRSCeiling())) {
					_scalerCache.resolveDRSCeiling(pkt.featureID, queueKey, cw, ch, renderW, renderH, outW, outH, candW, candH);
				}
				const float bScaleX = (float)outW / (float)candW;
				const float bScaleY = (float)outH / (float)candH;
				const float bMax = std::max(bScaleX, bScaleY);
				const float bMin = std::min(bScaleX, bScaleY);
				const float bDrift = (bMax > 0.0f) ? (std::fabs(bScaleX - bScaleY) / bMax) : 1.0f;
				if (candW >= renderW && candH >= renderH && candW <= outW && candH <= outH &&
				    bDrift <= 0.02f &&
				    bMin >= _caps.devMinScale &&
				    bMax <= _caps.devMaxScale) {
					useDirectOversized = true;
					descInW = candW;
					descInH = candH;
				}
			}
		}
	}

	const bool isDynamicOrOversized =
		((pkt.packetFlags & MVK_METALFX_PKT_FLAG_DYNAMIC_RESOLUTION) != 0u) ||
		((uint32_t)colorTex.width != renderW) ||
		((uint32_t)colorTex.height != renderH);
	if (!_caps.supportsMacOS14Props && isDynamicOrOversized) {
		_scalerCache.latchDRS(pkt.featureID, queueKey);
	}

	// Acquire per-(featureID, queueKey) scaler entry (Temporal -> Spatial -> CatmullRom cascade).
	ScopedScalerEntryRef entryRef;
	uint64_t observedResetEpoch = 0u;

#if MVK_USE_METALFX
	if (mode == DispatchMode::Temporal) {
		// Enabling inputContentPropertiesEnabled = YES avoids per-frame scaler churn on macOS 14+/iOS 17+.
		const bool enableInputProps =
			_caps.supportsMacOS14Props ? true : (isDynamicOrOversized || _scalerCache.isDRSLatched(pkt.featureID, queueKey));

		uint8_t optBits = 0u;
		if (useAutoExposure)                          { optBits |= kMVKMetalFXOptAutoExposure; }
		if (enableInputProps)                         { optBits |= kMVKMetalFXOptInputContentProps; }
		if (highResMVOn27)                            { optBits |= kMVKMetalFXOptHighResMV; }
		if (mvJittered && _caps.supportsMacOS27Props) { optBits |= kMVKMetalFXOptJitteredMV; }
		if (reactiveEnabled)                          { optBits |= kMVKMetalFXOptReactiveEnabled; }

		MVKMetalFXScalerKey tKey = {};
		tKey.queueKey       = queueKey;
		tKey.isSpatial      = false;
		tKey.inputWidth     = descInW;
		tKey.inputHeight    = descInH;
		tKey.outputWidth    = outW;
		tKey.outputHeight   = outH;
		tKey.colorFormat    = (uint32_t)colorTex.pixelFormat;
		tKey.depthFormat    = (uint32_t)depthTex.pixelFormat;
		tKey.motionFormat   = (uint32_t)(needPrepareMV ? mvOutFmt : mvTex.pixelFormat);
		tKey.outputFormat   = (uint32_t)outTex.pixelFormat;
		tKey.reactiveFormat = (uint32_t)reactiveDescFmt;
		tKey.optionBits     = optBits;

		entryRef.reset(_scalerCache.acquireOrCreateTemporal(pkt.featureID, queueKey, tKey, observedResetEpoch, _telemetry));
		if (!entryRef.ptr) {
			mode = _caps.supportsSpatial ? DispatchMode::Spatial : DispatchMode::CatmullRom;
		}
	}

	if (mode == DispatchMode::Spatial) {
		MVKMetalFXScalerKey sKey = {};
		sKey.queueKey     = queueKey;
		sKey.isSpatial    = true;
		sKey.inputWidth   = renderW;
		sKey.inputHeight  = renderH;
		sKey.outputWidth  = outW;
		sKey.outputHeight = outH;
		sKey.colorFormat  = (uint32_t)colorTex.pixelFormat;
		sKey.outputFormat = (uint32_t)outTex.pixelFormat;
		sKey.optionBits   = mvkSpatialColorModeBits(isHDR, colorTex.pixelFormat);

		entryRef.reset(_scalerCache.acquireOrCreateSpatial(pkt.featureID, queueKey, sKey, _telemetry));
		if (!entryRef.ptr) {
			mode = DispatchMode::CatmullRom;
		}
	}
#else
	(void)anySparseBound;
	(void)isHDR;
	(void)mvLowRes;
	(void)mvJittered;
	(void)depthInverted;
	(void)useAutoExposure;
	(void)rawJitterX;
	(void)rawJitterY;
	(void)rawMVScaleX;
	(void)rawMVScaleY;
	(void)preExposure;
	(void)exposureScale;
	(void)highResMVOn27;
	(void)needMVDownsample;
	(void)needMVUnjitter;
	(void)needPrepareMV;
	(void)mvOutFmt;
	(void)needReactiveR8;
	(void)reactiveChannelMode;
	(void)reactiveTranspIsSingle;
	(void)allInputOffsetsZero;
	(void)useDirectOversized;
	(void)descInW;
	(void)descInH;
	(void)isDynamicOrOversized;
	(void)observedResetEpoch;
	(void)reactiveEnabled;
	(void)reactiveDescFmt;
	mode = DispatchMode::CatmullRom;
#endif

	// -------------------------------------------------------------------------
	// Step 1 (Unlocked): Handle stateless Catmull-Rom fallback via dedicated helper.
	// -------------------------------------------------------------------------
	if (mode == DispatchMode::CatmullRom) {
		if (encodeCatmullRomFallback(cmdEncoder, pkt, queueKey, colorTex, outTex, isImmediatePrefill)) {
			disarmResetGuard = true;
			scopedViews.transferToCommandBuffer(cmdEncoder);
			_telemetry.emitPeriodicIfArmed(ev, pkt);
		}
		return;
	}

#if MVK_USE_METALFX
	// -------------------------------------------------------------------------
	// Temporal / Spatial Pre-Encode Planning & Lazy Scratch Leasing (Unlocked)
	// -------------------------------------------------------------------------
	MVKMetalFXScalerEntry* entry = entryRef.ptr;
	cmdEncoder->retainMetalFXScalerForCB(entry);

	const bool isTemporal = (mode == DispatchMode::Temporal);
	const bool effReactiveEnabled = isTemporal && reactiveEnabled;
	const bool effNeedPrepareMV = isTemporal && needPrepareMV;
	const bool effNeedReactiveR8 = isTemporal && needReactiveR8;

	uint64_t frameStamp = 0u;
	ScopedScratchTrim scratchTrim{ &_scratchPool, &frameStamp };
	auto leaseScratch = [&](const MVKMetalFXScratchKey& k, ScopedScratchRef& dst) -> bool {
		if (frameStamp == 0u) { frameStamp = _scratchPool.nextFrameStamp(); }
		dst.reset(_scratchPool.lease(k, frameStamp));
		if (!dst.ptr) { return false; }
		cmdEncoder->retainMetalFXScratchForCB(dst.ptr);
		return true;
	};

	id<MTLTexture> bindExp = nil;
	bool needExposure1x1 = false;
	bool needExposureCropForCompute = false;
	if (isTemporal && !useAutoExposure && expTex != nil) {
		if (expTex.pixelFormat == MTLPixelFormatR16Float &&
		    expTex.width == 1u && expTex.height == 1u &&
		    std::fabs(exposureScale - 1.0f) < 1e-5f &&
		    (expTex.usage & MTLTextureUsageShaderRead) != 0u &&
		    !scopedViews.views[MVK_METALFX_SLOT_EXPOSURE].hasNonIdentitySwizzle) {
			bindExp = expTex;
		} else {
			needExposure1x1 = true;
			needExposureCropForCompute = !(expTex.usage & MTLTextureUsageShaderRead);
		}
	}

	const uint32_t targetInW = isTemporal ? descInW : renderW;
	const uint32_t targetInH = isTemporal ? descInH : renderH;
	const bool allowOffsets = isTemporal && useDirectOversized && _caps.supportsMacOS27Props;
	const bool allowOversizedBacking = allowOffsets && allInputOffsetsZero;
	auto dimNeedsCrop = [allowOversizedBacking](uint32_t texW, uint32_t texH, uint32_t reqW, uint32_t reqH) -> bool {
		return allowOversizedBacking ? (texW < reqW || texH < reqH) : (texW != reqW || texH != reqH);
	};

	const bool needColorCrop =
		dimNeedsCrop((uint32_t)colorTex.width, (uint32_t)colorTex.height, targetInW, targetInH) ||
		(!allowOffsets && (pkt.colorOffsetX != 0u || pkt.colorOffsetY != 0u)) ||
		((colorTex.usage & entry->colorUsage) != entry->colorUsage);

	const bool needDepthCrop = isTemporal && (
		dimNeedsCrop((uint32_t)depthTex.width, (uint32_t)depthTex.height, descInW, descInH) ||
		(!allowOffsets && (pkt.depthOffsetX != 0u || pkt.depthOffsetY != 0u)) ||
		((depthTex.usage & entry->depthUsage) != entry->depthUsage));

	const uint32_t wantMVW   = highResMVOn27 ? outW : descInW;
	const uint32_t wantMVH   = highResMVOn27 ? outH : descInH;
	const uint32_t mvSrcExtW = mvLowRes ? renderW : outW;
	const uint32_t mvSrcExtH = mvLowRes ? renderH : outH;
	const uint32_t mvActiveW = highResMVOn27 ? outW : renderW;
	const uint32_t mvActiveH = highResMVOn27 ? outH : renderH;

	const bool needMVCropForCompute = effNeedPrepareMV && !(mvTex.usage & MTLTextureUsageShaderRead);
	const bool needMVCropDirect = isTemporal && !effNeedPrepareMV && (
		dimNeedsCrop((uint32_t)mvTex.width, (uint32_t)mvTex.height, wantMVW, wantMVH) ||
		(!allowOffsets && (pkt.mvOffsetX != 0u || pkt.mvOffsetY != 0u)) ||
		((mvTex.usage & entry->motionUsage) != entry->motionUsage));

	const bool needReactiveCropForCompute = effNeedReactiveR8 && !(reactTex.usage & MTLTextureUsageShaderRead);
	const bool needTranspCropForCompute = effNeedReactiveR8 && (reactiveChannelMode == 2u) &&
	                                      (rawTransp != nil) && !(rawTransp.usage & MTLTextureUsageShaderRead);
	const bool needReactiveCropDirect = effReactiveEnabled && !effNeedReactiveR8 && (
		dimNeedsCrop((uint32_t)reactTex.width, (uint32_t)reactTex.height, descInW, descInH) ||
		(!allowOffsets && (effReactOffX != 0u || effReactOffY != 0u)) ||
		((reactTex.usage & entry->reactiveUsage) != entry->reactiveUsage));

	const bool needAnyCompute = effNeedPrepareMV || effNeedReactiveR8 || needExposure1x1;
	MVKMetalFXHelperPipelines::HelperPSOs helperPSOs = {};
	if (needAnyCompute) {
		std::string compileErr;
		if (!_helperPipelines.acquire(helperPSOs, compileErr)) {
			if (!compileErr.empty()) {
				cmdEncoder->reportMetalFXEncodeError(VK_ERROR_INITIALIZATION_FAILED, compileErr.c_str());
			}
			return;
		}
	}

	ScopedScratchRef colorCropRef;
	ScopedScratchRef depthCropRef;
	ScopedScratchRef mvCropRef;
	ScopedScratchRef mvComputeOutRef;
	ScopedScratchRef reactCropRef;
	ScopedScratchRef reactTranspCropRef;
	ScopedScratchRef reactR8Ref;
	ScopedScratchRef expCropRef;
	ScopedScratchRef exp1x1Ref;
	ScopedScratchRef outProxyRef;

	if (needColorCrop) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ColorCrop, colorTex.pixelFormat,
		                           targetInW, targetInH, entry->colorUsage };
		if (!leaseScratch(k, colorCropRef)) { return; }
	}
	if (needDepthCrop) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::DepthCrop, depthTex.pixelFormat,
		                           descInW, descInH, entry->depthUsage };
		if (!leaseScratch(k, depthCropRef)) { return; }
	}
	if (needMVCropForCompute) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::MVCrop, mvTex.pixelFormat,
		                           mvSrcExtW, mvSrcExtH, MTLTextureUsageShaderRead };
		if (!leaseScratch(k, mvCropRef)) { return; }
	} else if (needMVCropDirect) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::MVCrop, mvTex.pixelFormat,
		                           wantMVW, wantMVH, entry->motionUsage };
		if (!leaseScratch(k, mvCropRef)) { return; }
	}
	if (effNeedPrepareMV) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::MVComputeOut, mvOutFmt,
		                           wantMVW, wantMVH, entry->motionUsage | MTLTextureUsageShaderWrite };
		if (!leaseScratch(k, mvComputeOutRef)) { return; }
	}
	if (needReactiveCropForCompute) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ReactiveCrop, reactTex.pixelFormat,
		                           renderW, renderH, MTLTextureUsageShaderRead };
		if (!leaseScratch(k, reactCropRef)) { return; }
	} else if (needReactiveCropDirect) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ReactiveCrop, reactTex.pixelFormat,
		                           descInW, descInH, entry->reactiveUsage };
		if (!leaseScratch(k, reactCropRef)) { return; }
	}
	if (needTranspCropForCompute) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ReactiveTranspCrop, rawTransp.pixelFormat,
		                           renderW, renderH, MTLTextureUsageShaderRead };
		if (!leaseScratch(k, reactTranspCropRef)) { return; }
	}
	if (effNeedReactiveR8) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ReactiveR8, MTLPixelFormatR8Unorm,
		                           descInW, descInH, entry->reactiveUsage | MTLTextureUsageShaderWrite };
		if (!leaseScratch(k, reactR8Ref)) { return; }
	}
	if (needExposureCropForCompute) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::ExposureCrop, expTex.pixelFormat,
		                           1u, 1u, MTLTextureUsageShaderRead };
		if (!leaseScratch(k, expCropRef)) { return; }
	}
	if (needExposure1x1) {
		MVKMetalFXScratchKey k = { queueKey, MVKMetalFXScratchKind::Exposure1x1, MTLPixelFormatR16Float,
		                           1u, 1u, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite };
		if (!leaseScratch(k, exp1x1Ref)) { return; }
	}

	// Zero-copy output check: Private storage + required outputUsage + valid output subrect.
	// Oversized output with outputOffset=(0,0) works zero-copy on OS 27+.
	const bool outSubrectOk = (isTemporal && _caps.supportsMacOS27Props)
	                              ? true
	                              : (pkt.outputOffsetX == 0u && pkt.outputOffsetY == 0u &&
	                                 (uint32_t)outTex.width == outW && (uint32_t)outTex.height == outH);
	const bool canZeroCopyOutput =
		(outTex.storageMode == MTLStorageModePrivate) &&
		((outTex.usage & entry->outputUsage) == entry->outputUsage) &&
		outSubrectOk &&
		mvkMTLSwizzleIsIdentity(outTex.swizzle);

	id<MTLTexture> bindOutput = outTex;
	uint32_t outOffX = pkt.outputOffsetX;
	uint32_t outOffY = pkt.outputOffsetY;
	if (!canZeroCopyOutput) {
		MVKMetalFXScratchKey ok = { queueKey, MVKMetalFXScratchKind::OutputProxy, outTex.pixelFormat,
		                            outW, outH, entry->outputUsage };
		if (!leaseScratch(ok, outProxyRef)) { return; }
		bindOutput = outProxyRef.ptr->tex;
		outOffX = 0u;
		outOffY = 0u;
	}

	// Read-only pre-snapshot of jitter/reset/render-dim state strictly AFTER all fallible planning/leasing
	// succeeds (ONLY needed when pre-OS-27 MV unjitter runs); ZERO mutation until Step 4 encodes.
	bool preIsReset = false;
	float prevJitterX = 0.0f;
	float prevJitterY = 0.0f;
	uint32_t prevRenderW = 0u;
	uint32_t prevRenderH = 0u;
	if (effNeedPrepareMV && needMVUnjitter) {
		std::lock_guard<std::mutex> lock(entry->encodeMutex);
		preIsReset = ((pkt.packetFlags & MVK_METALFX_PKT_FLAG_RESET) != 0u) ||
		             entry->isFirstFrame ||
		             (entry->lastResetEpoch != observedResetEpoch);
		prevJitterX = entry->prevJitterX;
		prevJitterY = entry->prevJitterY;
		prevRenderW = entry->prevRenderW;
		prevRenderH = entry->prevRenderH;
	}

	// End any open app encoder before Step 2/3.
	cmdEncoder->endCurrentMetalEncoding();

	// -------------------------------------------------------------------------
	// Step 2 (Unlocked): Pre-normalize crop blits & helper compute passes.
	// -------------------------------------------------------------------------
	PreNormalizePlan plan = {};
	plan.bindColor              = colorTex;
	plan.bindDepth              = depthTex;
	plan.bindMV                 = mvTex;
	plan.bindReact              = effReactiveEnabled ? reactTex : nil;
	plan.bindTransp             = (effReactiveEnabled && reactiveChannelMode == 2u) ? rawTransp : nil;
	plan.bindExp                = bindExp;
	plan.expSrcTex              = expTex;
	plan.colorCrop              = colorCropRef.ptr;
	plan.depthCrop              = depthCropRef.ptr;
	plan.mvCrop                 = mvCropRef.ptr;
	plan.mvComputeOut           = mvComputeOutRef.ptr;
	plan.reactCrop              = reactCropRef.ptr;
	plan.reactTranspCrop        = reactTranspCropRef.ptr;
	plan.reactR8                = reactR8Ref.ptr;
	plan.expCrop                = expCropRef.ptr;
	plan.exp1x1                 = exp1x1Ref.ptr;
	plan.colOffX                = pkt.colorOffsetX;
	plan.colOffY                = pkt.colorOffsetY;
	plan.depOffX                = pkt.depthOffsetX;
	plan.depOffY                = pkt.depthOffsetY;
	plan.mvOffX                 = pkt.mvOffsetX;
	plan.mvOffY                 = pkt.mvOffsetY;
	plan.rcOffX                 = effReactOffX;
	plan.rcOffY                 = effReactOffY;
	plan.rcTranspOffX           = transpOffX;
	plan.rcTranspOffY           = transpOffY;
	plan.renderW                = renderW;
	plan.renderH                = renderH;
	plan.outW                   = outW;
	plan.outH                   = outH;
	plan.mvSrcExtW              = mvSrcExtW;
	plan.mvSrcExtH              = mvSrcExtH;
	plan.mvActiveW              = mvActiveW;
	plan.mvActiveH              = mvActiveH;
	plan.prevRenderW            = prevRenderW;
	plan.prevRenderH            = prevRenderH;
	plan.reactiveChannelMode    = reactiveChannelMode;
	plan.reactiveTranspIsSingle = reactiveTranspIsSingle;
	plan.mvClampFP16            = (mvOutFmt == MTLPixelFormatRG16Float);
	plan.rawJitterX             = rawJitterX;
	plan.rawJitterY             = rawJitterY;
	plan.prevJitterX            = prevJitterX;
	plan.prevJitterY            = prevJitterY;
	plan.rawMVScaleX            = rawMVScaleX;
	plan.rawMVScaleY            = rawMVScaleY;
	// With outputResolutionMotionVectorsEnabled=YES, MetalFX expects output-pixel scale (+pkt.mvScaleX/Y).
	plan.effMVScaleX            = rawMVScaleX;
	plan.effMVScaleY            = rawMVScaleY;
	plan.exposureScale          = exposureScale;
	plan.highResMVOn27          = highResMVOn27;
	plan.needMVCropForCompute   = needMVCropForCompute;
	plan.needPrepareMV          = effNeedPrepareMV;
	plan.needMVDownsample       = isTemporal && needMVDownsample;
	plan.needMVUnjitter         = isTemporal && needMVUnjitter;
	plan.needReactiveR8         = effNeedReactiveR8;
	plan.needExposure1x1        = needExposure1x1;
	plan.preIsReset             = preIsReset;

	const bool encodedAnyGPUWork = encodePreNormalizePasses(cmdEncoder, helperPSOs, plan);

	// -------------------------------------------------------------------------
	// Step 3 (Unlocked): BarrierFenceSlots <-> scaler.fence bridge & Journal SpanBegin.
	// -------------------------------------------------------------------------
	MVKMetalFXSpanContext spanCtx = {};
	bool unsignaledFenceErr = false;
	if (!cmdEncoder->encodeMetalFXSpanBegin(anySparseBound, spanCtx, unsignaledFenceErr)) {
		if (unsignaledFenceErr) {
			_telemetry.bumpUnsignaledFenceErrors();
			cmdEncoder->reportMetalFXEncodeError(
				VK_ERROR_DEVICE_LOST,
				isTemporal ? "MetalFX temporal scaler fence unsignaled in command buffer."
				           : "MetalFX spatial scaler fence unsignaled in command buffer.");
		}
		if (encodedAnyGPUWork) {
			scopedViews.transferToCommandBuffer(cmdEncoder);
		}
		return;
	}

	// -------------------------------------------------------------------------
	// Step 4 (Leaf Lock): Pure MetalFX ObjC encode + deferred history commit.
	// -------------------------------------------------------------------------
	ScalerEncodeArgs encArgs = {};
	encArgs.bindColor          = plan.bindColor;
	encArgs.bindDepth          = plan.bindDepth;
	encArgs.bindMV             = plan.bindMV;
	encArgs.bindOutput         = bindOutput;
	encArgs.bindExp            = plan.bindExp;
	encArgs.bindReact          = plan.bindReact;
	encArgs.renderW            = renderW;
	encArgs.renderH            = renderH;
	encArgs.colOffX            = plan.colOffX;
	encArgs.colOffY            = plan.colOffY;
	encArgs.depOffX            = plan.depOffX;
	encArgs.depOffY            = plan.depOffY;
	encArgs.mvOffX             = plan.mvOffX;
	encArgs.mvOffY             = plan.mvOffY;
	encArgs.rcOffX             = plan.rcOffX;
	encArgs.rcOffY             = plan.rcOffY;
	encArgs.outOffX            = outOffX;
	encArgs.outOffY            = outOffY;
	encArgs.rawJitterX         = rawJitterX;
	encArgs.rawJitterY         = rawJitterY;
	encArgs.effMVScaleX        = plan.effMVScaleX;
	encArgs.effMVScaleY        = plan.effMVScaleY;
	encArgs.preExposure        = preExposure;
	encArgs.observedResetEpoch = observedResetEpoch;
	encArgs.isTemporal         = isTemporal;
	encArgs.reactiveEnabled    = effReactiveEnabled;
	encArgs.depthInverted      = depthInverted;
	encArgs.pktResetFlag       = (pkt.packetFlags & MVK_METALFX_PKT_FLAG_RESET) != 0u;

	encodeScalerLocked(entry, spanCtx, encArgs);
	disarmResetGuard = true;

	// -------------------------------------------------------------------------
	// Step 5 (Unlocked): Journal SpanEnd, serialFence & stagePassFallback.
	// -------------------------------------------------------------------------
	cmdEncoder->encodeMetalFXSpanEnd(spanCtx);

	// -------------------------------------------------------------------------
	// Step 6 (Unlocked): Proxy Output Blit (ONLY when !canZeroCopyOutput).
	// -------------------------------------------------------------------------
	if (!canZeroCopyOutput) {
		cmdEncoder->encodeMetalFXProxyBlit(bindOutput, outTex, outW, outH, pkt.outputOffsetX, pkt.outputOffsetY);
		_telemetry.bumpProxyFallbacks();
	} else {
		_telemetry.bumpZeroCopyHits();
	}

	if (isTemporal) {
		_telemetry.bumpTemporalFrames();
	} else {
		_telemetry.bumpSpatialFrames();
	}

	scopedViews.transferToCommandBuffer(cmdEncoder);
	_telemetry.emitPeriodicIfArmed(ev, pkt);
#endif
}
