/*
 * MVKMetalFXManager.h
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

#pragma once

#include "MVKDevice.h"
#include "MVKMetalFXWire.h"
#include "MVKSmallVector.h"
#include "MVKTestKnobs.h"

#import <Metal/Metal.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

class MVKCommandEncoder;
class MVKImage;
class MVKImageView;
struct MVKMetalFXSpanContext;

/**
 * Loads MetalFX.framework once per process via dlopen + NSClassFromString.
 * Must be invoked strictly outside MVKDevice::_metalFXInitLock so no driver mutex
 * ever nests across dyld's loader lock.
 */
void mvkEnsureMetalFXFrameworkLoaded();


#pragma mark -
#pragma mark Device Capability Snapshot & Telemetry

struct MVKMetalFXDeviceCaps {
	bool  supportsTemporal = false;
	bool  supportsSpatial = false;
	float devMinScale = 1.0f;
	float devMaxScale = 3.0f;
	bool  supportsMacOS14Props = false;
	bool  supportsMacOS144Reactive = false;
	bool  supportsMacOS27Props = false;
};

/**
 * Collaborator 1: Lock-free atomic telemetry counters for MetalFX upscaling.
 * Emits a single MFXSTAT record strictly to stderr at teardown when observability is armed.
 */
class MVKMetalFXTelemetry {
public:
#if MVK_ENABLE_TEST_KNOBS
	explicit MVKMetalFXTelemetry(bool armed = false) : obsArmed(armed) {}

	const bool obsArmed;
	std::atomic<uint64_t> evaluations{0};
	std::atomic<uint64_t> temporalFrames{0};
	std::atomic<uint64_t> spatialFrames{0};
	std::atomic<uint64_t> computeFallbackFrames{0};
	std::atomic<uint64_t> zeroCopyHits{0};
	std::atomic<uint64_t> proxyFallbacks{0};
	std::atomic<uint64_t> scalerCreations{0};
	std::atomic<uint64_t> scalerCacheHits{0};
	std::atomic<uint64_t> staleViewRejects{0};
	std::atomic<uint64_t> unsignaledFenceErrors{0};
	std::atomic<uint64_t> depthSwizzleErrors{0};
	std::atomic<uint64_t> consumeBankMisses{0};

	inline uint64_t bumpEvaluations() {
		return __builtin_expect(obsArmed, 0) ? (evaluations.fetch_add(1u, std::memory_order_relaxed) + 1u) : 0u;
	}
	inline void bumpTemporalFrames()        { if (__builtin_expect(obsArmed, 0)) { temporalFrames.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpSpatialFrames()         { if (__builtin_expect(obsArmed, 0)) { spatialFrames.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpComputeFallbackFrames() { if (__builtin_expect(obsArmed, 0)) { computeFallbackFrames.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpZeroCopyHits()          { if (__builtin_expect(obsArmed, 0)) { zeroCopyHits.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpProxyFallbacks()        { if (__builtin_expect(obsArmed, 0)) { proxyFallbacks.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpScalerCreations()       { if (__builtin_expect(obsArmed, 0)) { scalerCreations.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpScalerCacheHits()       { if (__builtin_expect(obsArmed, 0)) { scalerCacheHits.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpStaleViewRejects()      { if (__builtin_expect(obsArmed, 0)) { staleViewRejects.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpUnsignaledFenceErrors() { if (__builtin_expect(obsArmed, 0)) { unsignaledFenceErrors.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpDepthSwizzleErrors()    { if (__builtin_expect(obsArmed, 0)) { depthSwizzleErrors.fetch_add(1u, std::memory_order_relaxed); } }
	inline void bumpConsumeBankMisses()     { if (__builtin_expect(obsArmed, 0)) { consumeBankMisses.fetch_add(1u, std::memory_order_relaxed); } }

	void emitIfArmed();
	void emitPeriodicIfArmed(uint64_t ev, const MVKMetalFXPacket& pkt) const;

private:
	std::atomic<bool> _emitted{false};
#else
	explicit constexpr MVKMetalFXTelemetry(bool = false) noexcept {}

	constexpr uint64_t bumpEvaluations() const noexcept { return 0u; }
	constexpr void bumpTemporalFrames() const noexcept {}
	constexpr void bumpSpatialFrames() const noexcept {}
	constexpr void bumpComputeFallbackFrames() const noexcept {}
	constexpr void bumpZeroCopyHits() const noexcept {}
	constexpr void bumpProxyFallbacks() const noexcept {}
	constexpr void bumpScalerCreations() const noexcept {}
	constexpr void bumpScalerCacheHits() const noexcept {}
	constexpr void bumpStaleViewRejects() const noexcept {}
	constexpr void bumpUnsignaledFenceErrors() const noexcept {}
	constexpr void bumpDepthSwizzleErrors() const noexcept {}
	constexpr void bumpConsumeBankMisses() const noexcept {}

	constexpr void emitIfArmed() const noexcept {}
	constexpr void emitPeriodicIfArmed(uint64_t, const MVKMetalFXPacket&) const noexcept {}
#endif
};


#pragma mark -
#pragma mark Region-A Bank Staging

/**
 * Collaborator 2: Per-bank 128-byte-aligned staging for Region A view-token handoff
 * between mvkUpdateDescriptorSets and MVKCmdMetalFXUpscale::setContent.
 */
class MVKMetalFXBankStaging {
public:
	MVKMetalFXBankStaging();

	void stageBank(uint32_t bankIdx,
	               uint64_t seq,
	               const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
	               const void* pendingDstSetKey = nullptr);
	void patchBankTokens(uint32_t bankIdx,
	                     uint64_t expectedSeq,
	                     const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
	                     uint8_t slotMask);
	bool consumeBank(uint32_t bankIdx, uint64_t expectedSeq, MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]);

	bool recordPendingImageWrite(const void* dstSetKey,
	                             const MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT],
	                             uint8_t slotMask);
	void takePendingPreTokensForCommit(const void* dstSetKey,
	                                   MVKMetalFXViewToken ioTokens[MVK_METALFX_SLOT_COUNT],
	                                   uint8_t& ioMask);
	void linkPendingPostUbo(const void* dstSetKey, uint32_t bankIdx, uint64_t seq);
	void clearPendingSet(const void* dstSetKey);
	void clearPendingSetsInRange(const void* rangeBegin, const void* rangeEnd);
	void clearAllPendingSets();

private:
	static constexpr size_t kMaxPendingSets = 64u;

	struct alignas(128) BankSlot {
		std::mutex lock;
		uint64_t seq MVK_GUARDED_BY(lock) = 0u;
		const void* pendingDstSetKey MVK_GUARDED_BY(lock) = nullptr;
		MVKMetalFXViewToken tokens[MVK_METALFX_SLOT_COUNT] MVK_GUARDED_BY(lock) = {};
	};

	struct PendingSetEntry {
		const void* dstSetKey = nullptr;
		MVKMetalFXViewToken preTokens[MVK_METALFX_SLOT_COUNT] = {};
		uint8_t preMask = 0u;
		uint32_t postBank = MVK_METALFX_BANK_COUNT;
		uint64_t postSeq = 0u;
	};

	void clearPendingPostLinkIfMatch(const void* dstSetKey, uint32_t bankIdx, uint64_t seq);

	BankSlot _banks[MVK_METALFX_BANK_COUNT];
	std::mutex _pendingLock;
	std::atomic<uint32_t> _pendingSetCount{0u};
	MVKSmallVector<PendingSetEntry, 32> _pendingSets MVK_GUARDED_BY(_pendingLock);
};


#pragma mark -
#pragma mark Generational View Registry

/**
 * Collaborator 3: Generational view registry mapping VkImageView slots to cached
 * 1-mip/1-slice 2D unswizzled Metal textures with zero MVKImageView* dereference at encode time.
 */
class MVKMetalFXViewRegistry {
public:
	struct ResolvedView {
		id<MTLTexture> viewTex = nil;
		MTLPixelFormat viewPixelFormat = MTLPixelFormatInvalid;
		bool present = false;
		bool staleRejected = false;
		bool isSparse = false;
		bool isSparseAliased = false;
		bool hasNonIdentitySwizzle = false;
	};

	MVKMetalFXViewRegistry(id<MTLDevice> mtlDevice, bool keepDepthSwizzle, bool bypassGenCheck);
	~MVKMetalFXViewRegistry();

	void registerOrLookupViews(MVKImageView* const stagedViews[MVK_METALFX_SLOT_COUNT],
	                           MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]);

	bool resolveLiveViews(const MVKMetalFXPacket& pkt,
	                      const MVKMetalFXViewToken viewTokens[MVK_METALFX_SLOT_COUNT],
	                      ResolvedView outViews[MVK_METALFX_SLOT_COUNT],
	                      MVKMetalFXTelemetry& telemetry,
	                      VkResult* outSwapchainErr = nullptr);

	void invalidateImageBacking(MVKImage* image);
	void unregisterImageView(MVKImageView* view);
	void unregisterImage(MVKImage* image);

private:
	struct ViewSlot {
		MVKImageView* view = nullptr;
		MVKImage* image = nullptr;
		id retainedBaseTex = nil;
		id cached2DView = nil;
		uint32_t cachedEffMip = ~0u;
		uint32_t cachedEffLayer = ~0u;
		MTLPixelFormat cachedFmt = MTLPixelFormatInvalid;
		MTLTextureSwizzleChannels cachedSwizzle = MTLTextureSwizzleChannelsDefault;
		bool cachedUseSwizzle = false;
		MTLPixelFormat viewPixelFormat = MTLPixelFormatInvalid;
		MTLTextureSwizzleChannels viewSwizzle = MTLTextureSwizzleChannelsDefault;
		bool useNativeSwizzle = false;
		uint32_t viewBaseMip = 0u;
		uint32_t viewLevelCount = 1u;
		uint32_t viewBaseLayer = 0u;
		uint32_t viewLayerCount = 1u;
		uint64_t gen = 1u;
		uint64_t backingEpoch = 0u;
		uint64_t imageBackingEpoch = 0u;
		bool isSwapchain = false;
		bool isSparse = false;
		bool isSparseAliased = false;
		bool fromViewTex = false;
		bool backingDirty = false;
		bool destroyed = true;
	};

	const id<MTLDevice> _mtlDevice;
	const bool _keepDepthSwizzle;
	const bool _bypassGenCheck;
	std::mutex _lock;
	MVKSmallVector<ViewSlot, 64> _viewSlots MVK_GUARDED_BY(_lock);
	MVKSmallVector<uint32_t, 64> _freeViewSlots MVK_GUARDED_BY(_lock);
	uint64_t _nextViewGen MVK_GUARDED_BY(_lock) = 1u;
};


#pragma mark -
#pragma mark Helper Compute Pipelines

/**
 * Collaborator 4: Lock-free MSL compilation & caching for the 4 MetalFX helper kernels
 * (exposure1x1, reactiveR8, fused prepareMV, and NaN/Inf-sanitized Catmull-Rom fallback).
 */
class MVKMetalFXHelperPipelines {
public:
	struct HelperPSOs {
		id<MTLComputePipelineState> exposure1x1 = nil;
		id<MTLComputePipelineState> reactiveR8 = nil;
		id<MTLComputePipelineState> prepareMV = nil;
		id<MTLComputePipelineState> catmullRom = nil;
	};

	explicit MVKMetalFXHelperPipelines(id<MTLDevice> mtlDevice);
	~MVKMetalFXHelperPipelines();

	bool acquire(HelperPSOs& outPSOs, std::string& outErr);

private:
	enum class State : uint8_t { Uninitialized, Ready, Failed };

	const id<MTLDevice> _mtlDevice;
	std::mutex _lock;
	State _state MVK_GUARDED_BY(_lock) = State::Uninitialized;
	HelperPSOs _psos MVK_GUARDED_BY(_lock) = {};
};


#pragma mark -
#pragma mark Refcounted Bounded Scratch Pool

enum class MVKMetalFXScratchKind : uint8_t {
	OutputProxy = 0,
	Exposure1x1,
	ExposureCrop,
	ReactiveR8,
	ColorCrop,
	DepthCrop,
	MVCrop,
	MVComputeOut,
	ReactiveCrop,
	ReactiveTranspCrop,
};

struct MVKMetalFXScratchKey {
	const void* queueKey = nullptr;
	MVKMetalFXScratchKind kind = MVKMetalFXScratchKind::OutputProxy;
	MTLPixelFormat fmt = MTLPixelFormatInvalid;
	uint32_t width = 0u;
	uint32_t height = 0u;
	MTLTextureUsage usage = MTLTextureUsageUnknown;

	bool operator==(const MVKMetalFXScratchKey& rhs) const {
		return queueKey == rhs.queueKey &&
		       kind == rhs.kind &&
		       fmt == rhs.fmt &&
		       width == rhs.width &&
		       height == rhs.height &&
		       usage == rhs.usage;
	}
};

/**
 * Refcounted MTLStorageModePrivate + MTLHazardTrackingModeTracked scratch texture entry.
 * Retains its own id<MTLDevice> and holds the device's weak live-device token so async CB
 * completion release updates getLiveResources() safely without dereferencing a destroyed MVKDevice*.
 */
struct MVKMetalFXScratchEntry {
	const MVKMetalFXScratchKey key;
	const id<MTLTexture> tex;
	const id<MTLDevice> mtlDevice;
	const std::shared_ptr<std::atomic<MVKDevice*>> liveDeviceToken;
	const size_t byteSize;
	std::atomic<uint32_t> activeRefCount{1u};
	uint64_t lastUsedSerial = 0u;

	MVKMetalFXScratchEntry(const MVKMetalFXScratchKey& k,
	                       id<MTLTexture> t,
	                       id<MTLDevice> dev,
	                       std::shared_ptr<std::atomic<MVKDevice*>> liveDev,
	                       size_t bytes);
	~MVKMetalFXScratchEntry();
};

/**
 * Collaborator 5: Bounded LRU scratch texture pool (<= 128 MiB / <= 16 entries on macOS;
 * <= 32 MiB / <= 8 entries on iOS). All Metal allocations and releases execute strictly outside _lock.
 */
class MVKMetalFXScratchPool {
public:
	MVKMetalFXScratchPool(id<MTLDevice> mtlDevice, std::shared_ptr<std::atomic<MVKDevice*>> liveDeviceToken);
	~MVKMetalFXScratchPool();

	uint64_t nextFrameStamp();
	MVKMetalFXScratchEntry* lease(const MVKMetalFXScratchKey& key, uint64_t activeFrameStamp);
	void trimToBudget(uint64_t activeFrameStamp);
	void purgeIdle();

	static void releaseEntryRef(MVKMetalFXScratchEntry* entry);

private:
#if MVK_IOS
	static constexpr size_t kMaxEntries = 8u;
	static constexpr size_t kMaxBytes = 32u * 1024u * 1024u;
#else
	static constexpr size_t kMaxEntries = 16u;
	static constexpr size_t kMaxBytes = 128u * 1024u * 1024u;
#endif
	static constexpr size_t kMaxInFlightRing = 3u;

	void trimToBudgetLocked(uint64_t activeFrameStamp,
	                        MVKSmallVector<MVKMetalFXScratchEntry*, 16>& outEvicted) MVK_REQUIRES(_lock);

	const id<MTLDevice> _mtlDevice;
	const std::shared_ptr<std::atomic<MVKDevice*>> _liveDeviceToken;
	std::mutex _lock;
	MVKSmallVector<MVKMetalFXScratchEntry*, 16> _entries MVK_GUARDED_BY(_lock);
	size_t _totalBytes MVK_GUARDED_BY(_lock) = 0u;
	uint64_t _clock MVK_GUARDED_BY(_lock) = 0u;
};


#pragma mark -
#pragma mark Scaler Cache & Entries

struct MVKMetalFXScalerKey {
	const void* queueKey = nullptr;
	bool     isSpatial = false;
	uint32_t inputWidth = 0u;
	uint32_t inputHeight = 0u;
	uint32_t outputWidth = 0u;
	uint32_t outputHeight = 0u;
	uint32_t colorFormat = 0u;
	uint32_t depthFormat = 0u;
	uint32_t motionFormat = 0u;
	uint32_t outputFormat = 0u;
	uint32_t reactiveFormat = 0u;
	uint8_t  optionBits = 0u;

	bool operator==(const MVKMetalFXScalerKey& rhs) const {
		return queueKey == rhs.queueKey &&
		       isSpatial == rhs.isSpatial &&
		       inputWidth == rhs.inputWidth &&
		       inputHeight == rhs.inputHeight &&
		       outputWidth == rhs.outputWidth &&
		       outputHeight == rhs.outputHeight &&
		       colorFormat == rhs.colorFormat &&
		       depthFormat == rhs.depthFormat &&
		       motionFormat == rhs.motionFormat &&
		       outputFormat == rhs.outputFormat &&
		       reactiveFormat == rhs.reactiveFormat &&
		       optionBits == rhs.optionBits;
	}
};

/**
 * Immutable refcounted MetalFX scaler handle plus strictly leaf-locked per-frame jitter/reset state.
 * Owns zero scratch textures or residency entries and retains its own id<MTLDevice> for safe teardown.
 */
struct MVKMetalFXScalerEntry {
	const MVKMetalFXScalerKey key;
	const id scaler;
	const id<MTLDevice> mtlDevice;
	const uint64_t entryId;
	const MTLTextureUsage colorUsage;
	const MTLTextureUsage depthUsage;
	const MTLTextureUsage motionUsage;
	const MTLTextureUsage outputUsage;
	const MTLTextureUsage reactiveUsage;

	std::atomic<uint32_t> activeRefCount{1u};
	uint64_t lastUsedSerial = 0u;

	std::mutex encodeMutex;
	bool isFirstFrame MVK_GUARDED_BY(encodeMutex) = true;
	uint64_t lastResetEpoch MVK_GUARDED_BY(encodeMutex) = 0u;
	float prevJitterX MVK_GUARDED_BY(encodeMutex) = 0.0f;
	float prevJitterY MVK_GUARDED_BY(encodeMutex) = 0.0f;
	uint32_t prevRenderW MVK_GUARDED_BY(encodeMutex) = 0u;
	uint32_t prevRenderH MVK_GUARDED_BY(encodeMutex) = 0u;

	MVKMetalFXScalerEntry(const MVKMetalFXScalerKey& k,
	                      id s,
	                      id<MTLDevice> dev,
	                      uint64_t idVal,
	                      MTLTextureUsage cU,
	                      MTLTextureUsage dU,
	                      MTLTextureUsage mU,
	                      MTLTextureUsage oU,
	                      MTLTextureUsage rU);
	~MVKMetalFXScalerEntry();
};

/**
 * Collaborator 6: Per-feature Temporal & Spatial LRU scaler caches with lock-free scaler creation,
 * monotonic resetEpoch tracking, DRS latching, and coordinated scratch-pool idle purging.
 */
class MVKMetalFXScalerCache {
public:
	MVKMetalFXScalerCache(id<MTLDevice> mtlDevice, const MVKMetalFXDeviceCaps& caps);
	~MVKMetalFXScalerCache();

	MVKMetalFXScalerEntry* acquireOrCreateTemporal(uint32_t featureID,
	                                               const void* queueKey,
	                                               const MVKMetalFXScalerKey& key,
	                                               uint64_t& outResetEpoch,
	                                               MVKMetalFXTelemetry& telemetry);

	MVKMetalFXScalerEntry* acquireOrCreateSpatial(uint32_t featureID,
	                                              const void* queueKey,
	                                              const MVKMetalFXScalerKey& key,
	                                              MVKMetalFXTelemetry& telemetry);

	void bumpResetEpochIfPresent(uint32_t featureID, const void* queueKey);
	bool hasAnyDRSCeiling() const { return _anyDRSCeilingActive.load(std::memory_order_acquire); }
	void resolveDRSCeiling(uint32_t featureID,
	                       const void* queueKey,
	                       uint32_t cw, uint32_t ch,
	                       uint32_t renderW, uint32_t renderH,
	                       uint32_t outW, uint32_t outH,
	                       uint32_t& outDescInW, uint32_t& outDescInH);
	bool isDRSLatched(uint32_t featureID, const void* queueKey);
	void latchDRS(uint32_t featureID, const void* queueKey);

	void retireFeature(uint32_t featureID, MVKMetalFXScratchPool& scratchPool);
	void retireAllFeatures(MVKMetalFXScratchPool& scratchPool);

	static void releaseEntryRef(MVKMetalFXScalerEntry* entry);

private:
#if MVK_IOS
	static constexpr size_t kMaxTemporalLRU = 2u;
	static constexpr size_t kGlobalMaxTemporal = 3u;
	static constexpr size_t kGlobalMaxSpatial = 2u;
#else
	static constexpr size_t kMaxTemporalLRU = 4u;
	static constexpr size_t kGlobalMaxTemporal = 8u;
	static constexpr size_t kGlobalMaxSpatial = 4u;
#endif
	static constexpr size_t kMaxSpatialLRU = 2u;

	struct FeatureQueueKey {
		uint32_t featureID = 0u;
		const void* queueKey = nullptr;
		bool operator==(const FeatureQueueKey& rhs) const {
			return featureID == rhs.featureID && queueKey == rhs.queueKey;
		}
		bool operator!=(const FeatureQueueKey& rhs) const {
			return !(*this == rhs);
		}
	};

	struct FeatureQueueKeyHash {
		size_t operator()(const FeatureQueueKey& k) const {
			size_t h1 = std::hash<uint32_t>{}(k.featureID);
			size_t h2 = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.queueKey));
			return h1 ^ (h2 + (size_t)0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
		}
	};

	struct FeatureState {
		MVKSmallVector<MVKMetalFXScalerEntry*, 4> temporalLRU;
		MVKSmallVector<MVKMetalFXScalerEntry*, 2> spatialLRU;
		uint64_t activeTemporalEntryId = 0u;
		uint64_t resetEpoch = 0u;
		uint32_t drsBackingW = 0u;
		uint32_t drsBackingH = 0u;
		uint32_t drsOutW = 0u;
		uint32_t drsOutH = 0u;
		uint32_t drsCeilingW = 0u;
		uint32_t drsCeilingH = 0u;
		bool drsLatched = false;
	};

	const id<MTLDevice> _mtlDevice;
	const MVKMetalFXDeviceCaps _caps;
	std::mutex _lock;
	std::atomic<bool> _anyDRSCeilingActive{false};
	std::unordered_map<FeatureQueueKey, FeatureState, FeatureQueueKeyHash> _features MVK_GUARDED_BY(_lock);
	uint64_t _lruClock MVK_GUARDED_BY(_lock) = 0u;
	uint64_t _nextEntryId MVK_GUARDED_BY(_lock) = 1u;
};


#pragma mark -
#pragma mark MVKMetalFXManager

/**
 * Top-level per-device facade orchestrating the 6 compiler-enforced MetalFX collaborators:
 * view registry, Region-A bank staging, helper compute pipelines, Temporal/Spatial LRU scaler
 * caches, refcounted bounded scratch pool, and stderr-only MFXSTAT telemetry.
 */
class MVKMetalFXManager : public MVKBaseDeviceObject {

public:

	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device ? _device->getVulkanAPIObject() : nullptr; }

	static bool isValidInteropUboWrite(const VkWriteDescriptorSet& uboWrite,
	                                   uint32_t* outBankIdx = nullptr,
	                                   bool* outIsRegionB = nullptr,
	                                   bool* outIsBootstrap = nullptr);

	bool handleInteropDescriptorWrites(uint32_t numWrites, const VkWriteDescriptorSet* pDescriptorWrites);
	void clearPendingInteropSet(const void* dstSetKey);
	void clearPendingInteropSetsInRange(const void* rangeBegin, const void* rangeEnd);

	bool consumeBank(uint32_t bankIndex, uint64_t expectedSeq, MVKMetalFXViewToken outTokens[MVK_METALFX_SLOT_COUNT]);
	void noteConsumeBankMiss(uint32_t bankIndex, uint64_t seq);

	void encodeUpscale(MVKCommandEncoder* cmdEncoder,
	                   const MVKMetalFXPacket& pkt,
	                   const MVKMetalFXViewToken viewTokens[MVK_METALFX_SLOT_COUNT]);

	void invalidateImageBacking(MVKImage* image);
	void unregisterImageView(MVKImageView* view);
	void unregisterImage(MVKImage* image);

	void retireFeature(uint32_t featureID);
	void retireAllFeatures();

	static bool isSupportedMTLDevice(id<MTLDevice> mtlDevice);

	static void releaseScalerEntryRef(MVKMetalFXScalerEntry* entry) { MVKMetalFXScalerCache::releaseEntryRef(entry); }
	static void releaseScratchEntryRef(MVKMetalFXScratchEntry* entry) { MVKMetalFXScratchPool::releaseEntryRef(entry); }

	void emitObsStatsIfArmed() { _telemetry.emitIfArmed(); }

	explicit MVKMetalFXManager(MVKDevice* device);
	~MVKMetalFXManager() override;

private:
	static MVKMetalFXDeviceCaps probeDeviceCaps(id<MTLDevice> mtlDevice);

	bool encodeCatmullRomFallback(MVKCommandEncoder* cmdEncoder,
	                              const MVKMetalFXPacket& pkt,
	                              const void* queueKey,
	                              id<MTLTexture> colorTex,
	                              id<MTLTexture> outTex,
	                              bool skipHistoryBump = false);

#if MVK_USE_METALFX
	struct PreNormalizePlan {
		id<MTLTexture> bindColor = nil;
		id<MTLTexture> bindDepth = nil;
		id<MTLTexture> bindMV = nil;
		id<MTLTexture> bindReact = nil;
		id<MTLTexture> bindTransp = nil;
		id<MTLTexture> bindExp = nil;
		id<MTLTexture> expSrcTex = nil;
		MVKMetalFXScratchEntry* colorCrop = nullptr;
		MVKMetalFXScratchEntry* depthCrop = nullptr;
		MVKMetalFXScratchEntry* mvCrop = nullptr;
		MVKMetalFXScratchEntry* mvComputeOut = nullptr;
		MVKMetalFXScratchEntry* reactCrop = nullptr;
		MVKMetalFXScratchEntry* reactTranspCrop = nullptr;
		MVKMetalFXScratchEntry* reactR8 = nullptr;
		MVKMetalFXScratchEntry* expCrop = nullptr;
		MVKMetalFXScratchEntry* exp1x1 = nullptr;
		uint32_t colOffX = 0u, colOffY = 0u;
		uint32_t depOffX = 0u, depOffY = 0u;
		uint32_t mvOffX = 0u,  mvOffY = 0u;
		uint32_t rcOffX = 0u,  rcOffY = 0u;
		uint32_t rcTranspOffX = 0u, rcTranspOffY = 0u;
		uint32_t renderW = 0u, renderH = 0u;
		uint32_t outW = 0u,    outH = 0u;
		uint32_t mvSrcExtW = 0u, mvSrcExtH = 0u;
		uint32_t mvActiveW = 0u, mvActiveH = 0u;
		uint32_t prevRenderW = 0u, prevRenderH = 0u;
		uint32_t reactiveChannelMode = 0u;
		bool reactiveTranspIsSingle = false;
		bool mvClampFP16 = true;
		float rawJitterX = 0.0f, rawJitterY = 0.0f;
		float prevJitterX = 0.0f, prevJitterY = 0.0f;
		float rawMVScaleX = 1.0f, rawMVScaleY = 1.0f;
		float effMVScaleX = 1.0f, effMVScaleY = 1.0f;
		float exposureScale = 1.0f;
		bool highResMVOn27 = false;
		bool needMVCropForCompute = false;
		bool needPrepareMV = false;
		bool needMVDownsample = false;
		bool needMVUnjitter = false;
		bool needReactiveR8 = false;
		bool needExposure1x1 = false;
		bool preIsReset = false;
	};

	struct ScalerEncodeArgs {
		id<MTLTexture> bindColor = nil;
		id<MTLTexture> bindDepth = nil;
		id<MTLTexture> bindMV = nil;
		id<MTLTexture> bindOutput = nil;
		id<MTLTexture> bindExp = nil;
		id<MTLTexture> bindReact = nil;
		uint32_t renderW = 0u, renderH = 0u;
		uint32_t colOffX = 0u, colOffY = 0u;
		uint32_t depOffX = 0u, depOffY = 0u;
		uint32_t mvOffX = 0u,  mvOffY = 0u;
		uint32_t rcOffX = 0u,  rcOffY = 0u;
		uint32_t outOffX = 0u, outOffY = 0u;
		float rawJitterX = 0.0f, rawJitterY = 0.0f;
		float effMVScaleX = 1.0f, effMVScaleY = 1.0f;
		float preExposure = 1.0f;
		uint64_t observedResetEpoch = 0u;
		bool isTemporal = false;
		bool reactiveEnabled = false;
		bool depthInverted = false;
		bool pktResetFlag = false;
	};

	bool encodePreNormalizePasses(MVKCommandEncoder* cmdEncoder,
	                              const MVKMetalFXHelperPipelines::HelperPSOs& helperPSOs,
	                              PreNormalizePlan& plan);

	void encodeScalerLocked(MVKMetalFXScalerEntry* entry,
	                        const MVKMetalFXSpanContext& spanCtx,
	                        const ScalerEncodeArgs& args);
#endif

	MVKMetalFXDeviceCaps      _caps;
	MVKMetalFXTelemetry       _telemetry;
	MVKMetalFXBankStaging     _bankStaging;
	MVKMetalFXViewRegistry    _viewRegistry;
	MVKMetalFXHelperPipelines _helperPipelines;
	MVKMetalFXScratchPool     _scratchPool;
	MVKMetalFXScalerCache     _scalerCache;

	std::atomic<bool> _loggedExposureBufferFallback{false};
	std::atomic<bool> _loggedConsumeBankMiss{false};
};
