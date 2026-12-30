/*
 * MVKDevice.h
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

#include "MVKFoundation.h"
#include "MVKVulkanAPIObject.h"
#include "MVKMTLResourceBindings.h"
#include "MVKLayers.h"
#include "MVKObjectPool.h"
#include "MVKSmallVector.h"
#include "MVKPixelFormats.h"
#include "MVKOSExtensions.h"
#include "MVKAddressMap.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"
#include <array>
#include <string>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <memory>
#include <atomic>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <os/lock.h>

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

class MVKInstance;
class MVKDevice;
class MVKQueue;
class MVKQueueFamily;
class MVKSurface;
struct BarrierFenceSlots;

NSString* mvkBarrierStageName(MVKBarrierStage stage);
void mvkLogOccupancyObs(const char* fmt, ...);
class MVKSemaphoreImpl;
class MVKResource;
class MVKBuffer;
class MVKBufferView;
class MVKImage;
class MVKPresentableSwapchainImage;
class MVKImageView;
class MVKSwapchain;
class MVKDeviceMemory;
class MVKFence;
class MVKSemaphore;
class MVKTimelineSemaphore;
class MVKDeferredOperation;
class MVKEvent;
class MVKQueryPool;
class MVKShaderModule;
class MVKPipelineCache;
class MVKPipelineLayout;
class MVKPipeline;
class MVKSampler;
class MVKSamplerYcbcrConversion;
class MVKMetalFXManager;
class MVKPersistentBinaryArchiveCache;

/**
 * Packed 8-byte per-sampler emulation record matching generated MSL's `uint2` element in
 * `spvSamplerRecords`:
 *   .x[15:0]  = minLod (u8.8 fixed-point, multiple of 1/64)
 *   .x[31:16] = maxLod (u8.8 fixed-point, >= minLod)
 *   .y[1:0]   = reduction mode (0 = none, 1 = MIN, 2 = MAX)
 *   .y[2]     = magFilter == VK_FILTER_LINEAR
 *   .y[3]     = minFilter == VK_FILTER_LINEAR
 *   .y[4]     = mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR
 *   .y[5]     = unnormalizedCoordinates != VK_FALSE
 *   .y[8:6]   = addressModeU & 7
 *   .y[11:9]  = addressModeV & 7
 *   .y[14:12] = addressModeW & 7
 *   .y[15]    = reserved (0)
 *   .y[31:16] = mipLodBias (s8.8 two's complement, truncated to 1/64)
 */
/** Orthogonal 2-bit shader lowering kinds tracked per sampler record, shader stage, and device. */
enum MVKSamplerLoweringBits : uint8_t {
	kMVKSamplerLowerNone      = 0x0,
	kMVKSamplerLowerLodBias   = 0x1,
	kMVKSamplerLowerReduction = 0x2,
	kMVKSamplerLowerBoth      = 0x3,
};

struct MVKSamplerRecord {
	uint32_t x = 0;
	uint32_t y = 0;

	constexpr bool isNonZero() const { return (x | y) != 0; }
	constexpr uint8_t loweringMask(bool deviceUsesLodBias, bool deviceUsesReduction) const {
		uint8_t mask = kMVKSamplerLowerNone;
		if (deviceUsesLodBias && ((y >> 16) != 0u)) {
			mask |= kMVKSamplerLowerLodBias;
		}
		if (deviceUsesReduction && ((y & 3u) != 0u)) {
			mask |= kMVKSamplerLowerReduction;
		}
		return mask;
	}
	constexpr bool operator==(const MVKSamplerRecord& rhs) const { return x == rhs.x && y == rhs.y; }
	constexpr bool operator!=(const MVKSamplerRecord& rhs) const { return !(*this == rhs); }
};
static_assert(sizeof(MVKSamplerRecord) == 8 && alignof(MVKSamplerRecord) == 4, "spvSamplerRecords element is uint2");
class MVKDescriptorSetLayout;
class MVKDescriptorPool;
struct MVKDescriptorSet;
class MVKDescriptorUpdateTemplate;
class MVKResourcesCommandEncoderState;
class MVKFramebuffer;
class MVKRenderPass;
class MVKCommandPool;
class MVKCommandEncoder;
class MVKQueueCommandBufferSubmission;
class MVKCommandResourceFactory;
class MVKPrivateDataSlot;
class MVKVulkanAPIDeviceObject;
struct MVKUseResourceHelper;
enum class MVKResourceUsageStages : uint8_t;
class MVKAccelerationStructure;

/** Hash key for active IOSurface-backed textures referenced by descriptor-buffer handles . */
struct MVKDBIOSurfaceKey {
	MVKImageView* view = nullptr;
	uint8_t planeIndex = 0;
	bool operator==(const MVKDBIOSurfaceKey& o) const { return view == o.view && planeIndex == o.planeIndex; }
};
struct MVKDBIOSurfaceKeyHash {
	size_t operator()(const MVKDBIOSurfaceKey& k) const {
		return std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.view)) ^
		       (static_cast<size_t>(k.planeIndex) * 0x9e3779b97f4a7c15ull);
	}
};

/** Value stored in MVKDescriptorBufferDeviceState:ioSurfaceMap . */
struct MVKDBIOSurfaceVal {
	MVKImage* image = nullptr;
	id<MTLTexture> mtlTexture = nil;
	uint64_t regSeq = 0;
	uint8_t isWritable = 0;
};

/** Retained snapshot item returned outside ioSurfaceLock for per-encoder useResource: emission . */
struct MVKDBIOSurfaceSnapshot {
	id<MTLTexture> tex = nil;
	bool writable = false;
};

/** Cache key for descriptor-buffer texel-buffer Metal texture overlays. */
struct MVKDBTexelViewKey {
	const void* mtlBuffer = nullptr;
	VkDeviceSize mtlBufOffset = 0;
	uint32_t width = 0;
	NSUInteger bytesPerRow = 0;
	MTLPixelFormat mtlPixelFormat = MTLPixelFormatInvalid;
	uint8_t isStorage = 0;
	uint8_t isPlacementSparse = 0;

	bool operator==(const MVKDBTexelViewKey& rhs) const {
		return mtlBuffer == rhs.mtlBuffer &&
		       mtlBufOffset == rhs.mtlBufOffset &&
		       width == rhs.width &&
		       bytesPerRow == rhs.bytesPerRow &&
		       mtlPixelFormat == rhs.mtlPixelFormat &&
		       isStorage == rhs.isStorage &&
		       isPlacementSparse == rhs.isPlacementSparse;
	}
};

struct MVKDBTexelViewKeyHash {
	size_t operator()(const MVKDBTexelViewKey& k) const {
		uint64_t h = reinterpret_cast<uintptr_t>(k.mtlBuffer);
		h ^= (static_cast<uint64_t>(k.mtlBufOffset) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
		h ^= (static_cast<uint64_t>(k.width) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
		h ^= (static_cast<uint64_t>(k.bytesPerRow) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
		h ^= (((static_cast<uint64_t>(k.mtlPixelFormat) << 2) | (static_cast<uint64_t>(k.isStorage) << 1) | k.isPlacementSparse)
		      + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
		return static_cast<size_t>(h);
	}
};

struct MVKDBTexelViewVal {
	id<MTLTexture> tex = nil;
	MTLResourceID resID{0};
};

struct MVKDBTexelAddrKey {
	uint64_t address = 0;
	uint64_t range = 0;       // Raw pAddrInfo->range (VK_WHOLE_SIZE supported defensively beyond VUID-VkDescriptorAddressInfoEXT-nullDescriptor-08939)
	VkFormat vkFormat = VK_FORMAT_UNDEFINED;
	uint8_t  isStorage = 0;   // 0 = UNIFORM_TEXEL_BUFFER, 1 = STORAGE_TEXEL_BUFFER

	bool operator==(const MVKDBTexelAddrKey& rhs) const {
		return address == rhs.address &&
		       range == rhs.range &&
		       vkFormat == rhs.vkFormat &&
		       isStorage == rhs.isStorage;
	}
};

static inline uint64_t mvkDBTexelAddrHash64(const MVKDBTexelAddrKey& k) {
	uint64_t h = k.address;
	h ^= k.range * 0x9e3779b97f4a7c15ull;
	h ^= (static_cast<uint64_t>(k.vkFormat) << 1) | k.isStorage;
	h ^= h >> 30;
	h *= 0xbf58476d1ce4e5b9ull;
	h ^= h >> 27;
	h *= 0x94d049bb133111ebull;
	h ^= h >> 31;
	return h;
}

struct MVKDBTexelAddrL2Slot {
	uint64_t epoch = 0;      // Matches texelViewsByAddrEpoch when live; 0 = empty
	uint64_t address = 0;
	uint64_t range = 0;
	uint64_t resID = 0;      // MTLResourceID._impl
	uint32_t vkFormat = 0;   // static_cast<uint32_t>(VkFormat)
	uint8_t  isStorage = 0;  // 0 or 1
	uint8_t  _pad[3] = {};
};
static_assert(sizeof(MVKDBTexelAddrL2Slot) == 40, "Compact 40B flat L2 slot");

/** Refcounted device-slab slice holding embedded immutable sampler descriptors. */
struct MVKEmbeddedSamplerSlice {
	std::atomic<uint32_t> refCount{1};
	std::shared_ptr<std::atomic<MVKDevice*>> liveDevice;
	id<MTLDevice> mtlDevice = nil;	// retained for post-teardown device-serialized sampler release
	id<MTLBuffer> slabBuffer = nil;
	uint32_t slabIndex = 0;
	uint32_t offset = 0;
	uint32_t size = 0;
	MVKSmallVector<id<MTLSamplerState>, 4> samplers;

	void retain() {
		refCount.fetch_add(1u, std::memory_order_relaxed);
	}
	void release();
	void releaseDetachedAfterDeviceTeardown();
};

struct MVKEmbeddedSamplerFreeRange {
	uint32_t offset = 0;
	uint32_t size = 0;
};

struct MVKEmbeddedSamplerSlab {
	id<MTLBuffer> buffer = nil;
	char* contents = nullptr;
	uint32_t capacity = 0;
	uint32_t bumpCursor = 0;
	uint32_t liveBytes = 0;
	std::vector<MVKEmbeddedSamplerFreeRange> freeRanges;
};

/** Cold device-level state allocated only when VkPhysicalDeviceDescriptorBufferFeaturesEXT::descriptorBuffer is enabled. */
struct MVKDescriptorBufferDeviceState {
	friend class MVKDevice;

	explicit MVKDescriptorBufferDeviceState(bool trackIdle, bool noTexelFastPath = false)
		: stateId(nextDescBufStateId()),
		  trackIdleCounters(trackIdle),
		  disableTexelFastPath(noTexelFastPath),
		  texelBackingGen(nextTexelBackingGen()) {}

	static uint64_t nextDescBufStateId() {
		static std::atomic<uint64_t> sDescBufStateIdPool{1};
		return sDescBufStateIdPool.fetch_add(1, std::memory_order_relaxed);
	}

	static uint64_t nextTexelBackingGen() {
		static std::atomic<uint64_t> sTexelBackingGenPool{1};
		return sTexelBackingGenPool.fetch_add(1, std::memory_order_relaxed);
	}

	// Read-mostly flags & lock-free fast-path atomics packed on CL0.
	const uint64_t stateId;
	const bool trackIdleCounters = false;
	const bool disableTexelFastPath = false;
	std::atomic<bool> warnedLodBiasIncompatible{false};
	std::atomic<uint32_t> activeIOSurfaceCount{0};
	std::atomic<uint64_t> ioSurfaceGen{1};
	std::atomic<uint64_t> ioSurfaceRegSeq{0};
	std::atomic<uint32_t> activeTexelViewCount{0};
	std::atomic<uint64_t> texelBackingGen{1};
	std::atomic<uint32_t> texelViewsHighWater{0};

	// Gated DBIDLE / DBTEXEL counters isolated on a dedicated 128-byte cache line.
	alignas(128) std::atomic<uint64_t> boundBuffers{0};
	std::atomic<uint64_t> setOffsets{0};
	std::atomic<uint64_t> descriptorWrites{0};
#if MVK_ENABLE_TEST_KNOBS
	std::atomic<uint64_t> texelL1Hits{0};
	std::atomic<uint64_t> texelL2Hits{0};
	std::atomic<uint64_t> texelL3Hits{0};
#endif

private:
	// Leaf mutex & hash-indexed IOSurface maps isolated on a dedicated 128-byte cache line.
	alignas(128) std::mutex ioSurfaceLock;
	std::unordered_map<MVKDBIOSurfaceKey, MVKDBIOSurfaceVal, MVKDBIOSurfaceKeyHash> ioSurfaceMap MVK_GUARDED_BY(ioSurfaceLock);
	std::unordered_map<MVKImage*, MVKSmallVector<MVKDBIOSurfaceKey, 2>> ioSurfaceByImage MVK_GUARDED_BY(ioSurfaceLock);

	// Leaf shared/exclusive mutex & texel-view overlay cache isolated on a dedicated 128-byte cache line.
	// No LRU eviction on canonical texelViews: descriptor-buffer GPU resource IDs may live indefinitely in app memory until
	// the backing buffer or device memory is destroyed or detached.
	static constexpr size_t   kInitialTexelAddrL2Slots = 1024u;     // 40 KiB on first L2 insert
	static constexpr size_t   kMaxTexelAddrL2Slots = 262144u;       // 10 MiB max (50% load @ 131,072 entries)
	static constexpr size_t   kMaxTexelAddrCacheEntries = 131072u;  // Covers > 65,536 bindless views with 2x headroom
	static constexpr uint32_t kTexelAddrL2ProbeWindow = 8u;         // 8 x 40B = 320B bounded linear probe

	alignas(128) mutable MVKSharedMutex texelViewLock;
	std::unordered_map<MVKDBTexelViewKey, MVKDBTexelViewVal, MVKDBTexelViewKeyHash> texelViews MVK_GUARDED_BY(texelViewLock);
	std::unordered_map<const void*, MVKSmallVector<MVKDBTexelViewKey, 2>> texelViewsByBuffer MVK_GUARDED_BY(texelViewLock);
	uint64_t texelViewsByAddrGen MVK_GUARDED_BY(texelViewLock) = 0;    // MVKAddressMap::_generation represented by live slots (0 = invalidated)
	uint64_t texelViewsByAddrEpoch MVK_GUARDED_BY(texelViewLock) = 0;  // Strictly monotonic L2 table epoch (blocks resurrection under NO_UNTRACK=1)
	size_t   texelViewsByAddrCount MVK_GUARDED_BY(texelViewLock) = 0;  // Live slot count in current epoch
	std::vector<MVKDBTexelAddrL2Slot> texelViewsByAddrSlots MVK_GUARDED_BY(texelViewLock);

	void bumpTexelBackingGenLocked() MVK_REQUIRES(texelViewLock) {
		texelBackingGen.store(nextTexelBackingGen(), std::memory_order_release);
	}

	MTLResourceID lookupTexelViewByAddrLocked(const MVKDBTexelAddrKey& key,
	                                          uint64_t curAddrMapGen,
	                                          uint64_t& outBackingGen) const MVK_REQUIRES_SHARED(texelViewLock) {
		if (curAddrMapGen == 0 || texelViewsByAddrGen != curAddrMapGen || texelViewsByAddrSlots.empty()) {
			return MTLResourceID{0};
		}
		const size_t mask = texelViewsByAddrSlots.size() - 1u;
		const size_t base = static_cast<size_t>(mvkDBTexelAddrHash64(key)) & mask;
		const uint64_t ep = texelViewsByAddrEpoch;
		const uint32_t fmtU32 = static_cast<uint32_t>(key.vkFormat);
		for (uint32_t i = 0; i < kTexelAddrL2ProbeWindow; ++i) {
			const MVKDBTexelAddrL2Slot& s = texelViewsByAddrSlots[(base + i) & mask];
			if (s.epoch == ep &&
			    s.address == key.address &&
			    s.range == key.range &&
			    s.vkFormat == fmtU32 &&
			    s.isStorage == key.isStorage) {
				outBackingGen = texelBackingGen.load(std::memory_order_relaxed);
				return MTLResourceID{ s.resID };
			}
		}
		return MTLResourceID{0};
	}

	bool shouldPromoteTexelViewByAddrLocked(const MVKDBTexelAddrKey& key,
	                                        uint64_t snapAddrMapGen) const MVK_REQUIRES_SHARED(texelViewLock) {
		if (snapAddrMapGen == 0 || snapAddrMapGen < texelViewsByAddrGen) { return false; }
		if (snapAddrMapGen > texelViewsByAddrGen || texelViewsByAddrSlots.empty()) { return true; }
		if (texelViewsByAddrCount >= kMaxTexelAddrCacheEntries) { return false; }
		const size_t mask = texelViewsByAddrSlots.size() - 1u;
		const size_t base = static_cast<size_t>(mvkDBTexelAddrHash64(key)) & mask;
		const uint64_t ep = texelViewsByAddrEpoch;
		const uint32_t fmtU32 = static_cast<uint32_t>(key.vkFormat);
		for (uint32_t i = 0; i < kTexelAddrL2ProbeWindow; ++i) {
			const MVKDBTexelAddrL2Slot& s = texelViewsByAddrSlots[(base + i) & mask];
			if (s.epoch == ep &&
			    s.address == key.address &&
			    s.range == key.range &&
			    s.vkFormat == fmtU32 &&
			    s.isStorage == key.isStorage) {
				return false;
			}
		}
		return true;
	}

	void growTexelViewByAddrLocked(MVKSmallVector<std::vector<MVKDBTexelAddrL2Slot>, 2>& outOldSlots) MVK_REQUIRES(texelViewLock) {
		const size_t curCap = texelViewsByAddrSlots.size();
		const size_t newCap = (curCap == 0u)
			? kInitialTexelAddrL2Slots
			: std::min<size_t>(curCap * 4u, kMaxTexelAddrL2Slots);
		if (newCap <= curCap) { return; }
		std::vector<MVKDBTexelAddrL2Slot> next(newCap);
		const size_t newMask = newCap - 1u;
		const uint64_t ep = texelViewsByAddrEpoch;
		size_t newCount = 0u;
		for (const MVKDBTexelAddrL2Slot& oldSlot : texelViewsByAddrSlots) {
			if (oldSlot.epoch != ep) { continue; }
			const MVKDBTexelAddrKey sk{
				oldSlot.address,
				oldSlot.range,
				static_cast<VkFormat>(oldSlot.vkFormat),
				oldSlot.isStorage
			};
			const uint64_t h = mvkDBTexelAddrHash64(sk);
			const size_t base = static_cast<size_t>(h) & newMask;
			bool placed = false;
			for (uint32_t i = 0; i < kTexelAddrL2ProbeWindow; ++i) {
				MVKDBTexelAddrL2Slot& dst = next[(base + i) & newMask];
				if (dst.epoch != ep) {
					dst = oldSlot;
					++newCount;
					placed = true;
					break;
				}
			}
			if (!placed) {
				next[(base + static_cast<size_t>((h >> 32) & 7u)) & newMask] = oldSlot;
			}
		}
		if (!texelViewsByAddrSlots.empty()) {
			outOldSlots.push_back(std::move(texelViewsByAddrSlots));
		}
		texelViewsByAddrSlots = std::move(next);
		texelViewsByAddrCount = newCount;
	}

	void insertTexelViewByAddrLocked(const MVKDBTexelAddrKey& key,
	                                 MTLResourceID resID,
	                                 uint64_t snapAddrMapGen,
	                                 MVKSmallVector<std::vector<MVKDBTexelAddrL2Slot>, 2>& outOldSlots) MVK_REQUIRES(texelViewLock) {
		if (snapAddrMapGen == 0 || resID._impl == 0 || snapAddrMapGen < texelViewsByAddrGen) { return; }
		if (snapAddrMapGen > texelViewsByAddrGen) {
			texelViewsByAddrGen = snapAddrMapGen;
			++texelViewsByAddrEpoch;
			texelViewsByAddrCount = 0;
		}
		if (texelViewsByAddrSlots.empty() ||
		    (texelViewsByAddrCount * 2u >= texelViewsByAddrSlots.size() && texelViewsByAddrSlots.size() < kMaxTexelAddrL2Slots)) {
			growTexelViewByAddrLocked(outOldSlots);
		}
		const uint64_t h = mvkDBTexelAddrHash64(key);
		const uint64_t ep = texelViewsByAddrEpoch;
		const uint32_t fmtU32 = static_cast<uint32_t>(key.vkFormat);
		for (int attempt = 0; attempt < 2; ++attempt) {
			const size_t mask = texelViewsByAddrSlots.size() - 1u;
			const size_t base = static_cast<size_t>(h) & mask;
			size_t emptyIdx = SIZE_MAX;
			for (uint32_t i = 0; i < kTexelAddrL2ProbeWindow; ++i) {
				const size_t idx = (base + i) & mask;
				MVKDBTexelAddrL2Slot& s = texelViewsByAddrSlots[idx];
				if (s.epoch == ep) {
					if (s.address == key.address &&
					    s.range == key.range &&
					    s.vkFormat == fmtU32 &&
					    s.isStorage == key.isStorage) {
						s.resID = resID._impl;
						return;
					}
				} else if (emptyIdx == SIZE_MAX) {
					emptyIdx = idx;
				}
			}
			if (emptyIdx != SIZE_MAX) {
				MVKDBTexelAddrL2Slot& s = texelViewsByAddrSlots[emptyIdx];
				s.epoch = ep;
				s.address = key.address;
				s.range = key.range;
				s.resID = resID._impl;
				s.vkFormat = fmtU32;
				s.isStorage = key.isStorage;
				++texelViewsByAddrCount;
				return;
			}
			if (attempt == 0 && texelViewsByAddrSlots.size() < kMaxTexelAddrL2Slots) {
				growTexelViewByAddrLocked(outOldSlots);
				continue;
			}
			const size_t victimIdx = (base + static_cast<size_t>((h >> 32) & 7u)) & mask;
			MVKDBTexelAddrL2Slot& s = texelViewsByAddrSlots[victimIdx];
			s.epoch = ep;
			s.address = key.address;
			s.range = key.range;
			s.resID = resID._impl;
			s.vkFormat = fmtU32;
			s.isStorage = key.isStorage;
			return;
		}
	}

	void invalidateTexelViewsByAddrLocked() MVK_REQUIRES(texelViewLock) {
		texelViewsByAddrGen = 0;
		++texelViewsByAddrEpoch;
		texelViewsByAddrCount = 0;
	}

	void releaseTexelViewsByAddrLocked(std::vector<MVKDBTexelAddrL2Slot>& outDeadSlots) MVK_REQUIRES(texelViewLock) {
		invalidateTexelViewsByAddrLocked();
		outDeadSlots.swap(texelViewsByAddrSlots);
	}

	MTLResourceID lookupTexelViewLocked(const MVKDBTexelViewKey& key) const MVK_REQUIRES_SHARED(texelViewLock) {
		auto it = texelViews.find(key);
		return (it != texelViews.end()) ? it->second.resID : MTLResourceID{0};
	}

	MTLResourceID insertTexelViewLocked(const MVKDBTexelViewKey& key,
	                                    id<MTLTexture> tex,
	                                    MTLResourceID resID,
	                                    id<MTLTexture>& outDuplicateTex) MVK_REQUIRES(texelViewLock) {
		auto [it, inserted] = texelViews.emplace(key, MVKDBTexelViewVal{ tex, resID });
		if (!inserted) {
			outDuplicateTex = tex;
			return it->second.resID;
		}
		texelViewsByBuffer[key.mtlBuffer].push_back(key);
		const uint32_t cur = static_cast<uint32_t>(texelViews.size());
		activeTexelViewCount.store(cur, std::memory_order_release);
		uint32_t hw = texelViewsHighWater.load(std::memory_order_relaxed);
		while (cur > hw && !texelViewsHighWater.compare_exchange_weak(hw, cur, std::memory_order_relaxed)) {}
		outDuplicateTex = nil;
		return resID;
	}

	void stealTexelViewsForBufferLocked(const void* mtlBufPtr, MVKSmallVector<id<MTLTexture>, 4>& outRemoved) MVK_REQUIRES(texelViewLock) {
		auto byIt = texelViewsByBuffer.find(mtlBufPtr);
		if (byIt == texelViewsByBuffer.end()) { return; }
		for (const MVKDBTexelViewKey& key : byIt->second) {
			auto it = texelViews.find(key);
			if (it != texelViews.end()) {
				if (it->second.tex) { outRemoved.push_back(it->second.tex); }
				texelViews.erase(it);
			}
		}
		texelViewsByBuffer.erase(byIt);
		activeTexelViewCount.store(static_cast<uint32_t>(texelViews.size()), std::memory_order_release);
	}

	void stealAllTexelViewsLocked(MVKSmallVector<id<MTLTexture>, 8>& outRemoved) MVK_REQUIRES(texelViewLock) {
		outRemoved.reserve(texelViews.size());
		for (const auto& kv : texelViews) {
			if (kv.second.tex) { outRemoved.push_back(kv.second.tex); }
		}
		texelViews.clear();
		texelViewsByBuffer.clear();
		activeTexelViewCount.store(0, std::memory_order_release);
	}

	// Leaf mutex & embedded immutable sampler slab pool isolated on a dedicated 128-byte cache line.
	alignas(128) std::mutex embeddedSamplerLock;
	std::vector<MVKEmbeddedSamplerSlab> embeddedSlabs MVK_GUARDED_BY(embeddedSamplerLock);
	std::vector<MVKEmbeddedSamplerSlice*> embeddedEntries MVK_GUARDED_BY(embeddedSamplerLock);
	std::vector<uint32_t> embeddedFreeIndices MVK_GUARDED_BY(embeddedSamplerLock);

	bool tryAllocEmbeddedSlabLocked(uint32_t alignedSize,
	                                uint32_t alignBytes,
	                                uint32_t& outSlabIdx,
	                                uint32_t& outOffset,
	                                id<MTLBuffer>& outBuf,
	                                char*& outContents) MVK_REQUIRES(embeddedSamplerLock) {
		for (size_t sIdx = 0; sIdx < embeddedSlabs.size(); sIdx++) {
			MVKEmbeddedSamplerSlab& slab = embeddedSlabs[sIdx];
			for (size_t rIdx = 0; rIdx < slab.freeRanges.size(); rIdx++) {
				MVKEmbeddedSamplerFreeRange& r = slab.freeRanges[rIdx];
				const uint64_t aOff64 = mvkAlignByteCount(static_cast<uint64_t>(r.offset), static_cast<uint64_t>(alignBytes));
				const uint64_t rEnd64 = static_cast<uint64_t>(r.offset) + static_cast<uint64_t>(r.size);
				if (aOff64 < static_cast<uint64_t>(r.offset) || aOff64 > rEnd64 || alignedSize > (rEnd64 - aOff64)) {
					continue;
				}
				const uint32_t aOff = static_cast<uint32_t>(aOff64);
				const uint32_t prefixBytes = aOff - r.offset;
				const uint32_t suffixOff = aOff + alignedSize;
				const uint32_t suffixBytes = static_cast<uint32_t>(rEnd64) - suffixOff;
				if (prefixBytes == 0 && suffixBytes == 0) {
					slab.freeRanges.erase(slab.freeRanges.begin() + static_cast<ptrdiff_t>(rIdx));
				} else if (prefixBytes == 0) {
					r.offset = suffixOff;
					r.size = suffixBytes;
				} else if (suffixBytes == 0) {
					r.size = prefixBytes;
				} else {
					r.size = prefixBytes;
					slab.freeRanges.insert(slab.freeRanges.begin() + static_cast<ptrdiff_t>(rIdx + 1),
					                       MVKEmbeddedSamplerFreeRange{ suffixOff, suffixBytes });
				}
				slab.liveBytes += alignedSize;
				outSlabIdx = static_cast<uint32_t>(sIdx);
				outOffset = aOff;
				outBuf = slab.buffer;
				outContents = slab.contents;
				return true;
			}
			const uint64_t aOff64 = mvkAlignByteCount(static_cast<uint64_t>(slab.bumpCursor), static_cast<uint64_t>(alignBytes));
			if (aOff64 <= static_cast<uint64_t>(slab.capacity) &&
			    alignedSize <= (static_cast<uint64_t>(slab.capacity) - aOff64)) {
				const uint32_t aOff = static_cast<uint32_t>(aOff64);
				if (aOff > slab.bumpCursor) {
					insertFreeRangeCoalescedLocked(slab, slab.bumpCursor, aOff - slab.bumpCursor);
				}
				slab.bumpCursor = aOff + alignedSize;
				slab.liveBytes += alignedSize;
				outSlabIdx = static_cast<uint32_t>(sIdx);
				outOffset = aOff;
				outBuf = slab.buffer;
				outContents = slab.contents;
				return true;
			}
		}
		return false;
	}

	void insertFreeRangeCoalescedLocked(MVKEmbeddedSamplerSlab& slab, uint32_t offset, uint32_t size) MVK_REQUIRES(embeddedSamplerLock) {
		if (size == 0) { return; }
		auto it = std::lower_bound(slab.freeRanges.begin(), slab.freeRanges.end(), offset,
		                           [](const MVKEmbeddedSamplerFreeRange& r, uint32_t off) { return r.offset < off; });
		it = slab.freeRanges.insert(it, MVKEmbeddedSamplerFreeRange{ offset, size });
		if (it != slab.freeRanges.begin()) {
			auto prev = it - 1;
			if (static_cast<uint64_t>(prev->offset) + prev->size == it->offset) {
				prev->size += it->size;
				it = slab.freeRanges.erase(it) - 1;
			}
		}
		auto next = it + 1;
		if (next != slab.freeRanges.end() && static_cast<uint64_t>(it->offset) + it->size == next->offset) {
			it->size += next->size;
			slab.freeRanges.erase(next);
		}
		while (!slab.freeRanges.empty() &&
		       static_cast<uint64_t>(slab.freeRanges.back().offset) + slab.freeRanges.back().size == slab.bumpCursor) {
			slab.bumpCursor = slab.freeRanges.back().offset;
			slab.freeRanges.pop_back();
		}
	}

	void freeEmbeddedSlabRangeLocked(uint32_t slabIdx, uint32_t offset, uint32_t size) MVK_REQUIRES(embeddedSamplerLock) {
		if (slabIdx >= embeddedSlabs.size() || size == 0) { return; }
		MVKEmbeddedSamplerSlab& slab = embeddedSlabs[slabIdx];
		assert(slab.liveBytes >= size);
		slab.liveBytes = (slab.liveBytes >= size) ? (slab.liveBytes - size) : 0u;
		if (slab.liveBytes == 0u) {
			slab.freeRanges.clear();
			slab.bumpCursor = 0u;
			return;
		}
		insertFreeRangeCoalescedLocked(slab, offset, size);
	}

	// Lock-free per-MTLPixelFormat alignment cache isolated at struct tail.
	// 0 = uncached; UINT32_MAX = driver returned 0; 1..(UINT32_MAX - 1) = exact alignment in bytes.
	static constexpr size_t kTexelAlignCacheSize = 600u;
	alignas(128) std::array<std::atomic<uint32_t>, kTexelAlignCacheSize> texelFmtAlignCache{};

	NSUInteger getCachedTexelBufferAlignment(id<MTLDevice> mtlDev, MTLPixelFormat mtlFmt) {
		const size_t idx = static_cast<size_t>(mtlFmt);
		if (__builtin_expect(idx < kTexelAlignCacheSize, 1)) {
			const uint32_t cached = texelFmtAlignCache[idx].load(std::memory_order_relaxed);
			if (__builtin_expect(cached != 0u, 1)) {
				return (cached == UINT32_MAX) ? 0u : static_cast<NSUInteger>(cached);
			}
			const NSUInteger align = [mtlDev minimumTextureBufferAlignmentForPixelFormat: mtlFmt];
			if (align == 0u) {
				texelFmtAlignCache[idx].store(UINT32_MAX, std::memory_order_relaxed);
			} else if (align < static_cast<NSUInteger>(UINT32_MAX)) {
				texelFmtAlignCache[idx].store(static_cast<uint32_t>(align), std::memory_order_relaxed);
			}
			return align;
		}
		return [mtlDev minimumTextureBufferAlignmentForPixelFormat: mtlFmt];
	}
};


/** The buffer index to use for vertex content. */
static constexpr uint32_t kMVKVertexContentBufferIndex = 0;

// Parameters to define the sizing of inline collections
static constexpr uint32_t   kMVKQueueFamilyCount = 4;
static constexpr uint32_t   kMVKQueueCountPerQueueFamily = 1;		// Must be 1. See comments in MVKPhysicalDevice::getQueueFamilies()
static constexpr uint32_t   kMVKMinSwapchainImageCount = 2;
static constexpr uint32_t   kMVKMaxSwapchainImageCount = 3;
static constexpr uint32_t   kMVKMaxColorAttachmentCount = 8;
static constexpr uint32_t   kMVKMaxViewportScissorCount = 16;
static constexpr uint32_t   kMVKMaxDescriptorSetCount = SPIRV_CROSS_NAMESPACE::kMaxArgumentBuffers;
static constexpr uint32_t   kMVKMaxTextureCount = 128; // Maximum value across all GPUs in Metal feature set tables
static constexpr uint32_t   kMVKMaxBufferCount = 31;
static constexpr uint32_t   kMVKMaxVertexInputAttributes = 31;	// the device limit AND bindVertexInputBounds' table size
/**
 * MoltenVK : where the TEXTURE-indexed half of the `spvDescMeta` array starts when
 * argument buffers are OFF.  The `BufferSize` implicit buffer is indexed by the Metal BUFFER index,
 * and a texel buffer consumes a TEXTURE index instead (`perDescriptorResourceCount` gives it
 * `count.buffer = 0` with native texture atomics), so it has no slot in that space at all.  Rather
 * than spend one of Metal's 31 buffer slots on a second implicit buffer, the
 * one array carries both: buffer records at `[0, kMVKMaxBufferCount)` — unmoved, so `OpArrayLength`
 * and the robustBufferAccess2 clamps are untouched — and texture records at `[base + textureIndex]`.
 *
 * ⚠ It is a CONSTANT on purpose, not the pipeline layout's buffer count.  Vulkan lets a draw use a
 * pipeline whose layout has MORE sets than the layout the descriptor sets were bound with (they need
 * only be compatible for the sets in use), so a layout-derived base could differ between the fill
 * and the read and put every texel record at the wrong index.  A descriptor buffer index is always
 * below `kMVKMaxBufferCount`, so this base can never collide with one.  The converter is told the
 * same number through `msl_options.texel_meta_index_base`.
 */
static constexpr uint32_t   kMVKTexelMetaIndexBase = kMVKMaxBufferCount;
static constexpr uint32_t   kMVKMaxSamplerCount = 16;
static constexpr uint32_t   kMVKMaxSampleCount = 8;
static constexpr uint32_t   kMVKSampleLocationCoordinateGridSize = 16;
static constexpr float      kMVKMinSampleLocationCoordinate = 0.0;
static constexpr float      kMVKMaxSampleLocationCoordinate = (float)(kMVKSampleLocationCoordinateGridSize - 1) / (float)kMVKSampleLocationCoordinateGridSize;
static constexpr VkExtent2D kMVKSampleLocationPixelGridSize = { 1, 1 };
static constexpr VkExtent2D kMVKSampleLocationPixelGridSizeNotSupported = { 0, 0 };



#pragma mark -
#pragma mark MVKMTLDeviceCapabilities

typedef struct MVKMTLDeviceCapabilities {
	bool supportsApple1;
	bool supportsApple2;
	bool supportsApple3;
	bool supportsApple4;
	bool supportsApple5;
	bool supportsApple6;
	bool supportsApple7;
	bool supportsApple8;
	bool supportsApple9;
	bool supportsApple10;
	bool supportsApple11;
	bool supportsMac1;
	bool supportsMac2;
	bool supportsMetal3;
	bool supportsMetal4;

	bool isAppleGPU;
	bool supportsBCTextureCompression;
	bool supportsDepth24Stencil8;
	bool supports32BitFloatFiltering;
	bool supports32BitMSAA;
	bool supportsRenderLinearTextures;
	bool supportsSamplerReduction;
	bool supportsPlacementSparse;
	bool supportsTextureViewMinLOD;
	bool supportsRGBTextureBuffers;
	bool supportsVertexValue;

	uint8_t getHighestAppleGPU() const;
	uint8_t getHighestMacGPU() const;

	MVKMTLDeviceCapabilities(id<MTLDevice> mtlDev);
} MVKMTLDeviceCapabilities;


#pragma mark -
#pragma mark MVKPhysicalDevice

typedef enum {
	MVKSemaphoreStyleUseMTLEvent,
	MVKSemaphoreStyleUseEmulation,
	MVKSemaphoreStyleSingleQueue,
} MVKSemaphoreStyle;

/** VkPhysicalDeviceVulkan12Features entries that did not originate in a prior extension. */
typedef struct MVKPhysicalDeviceVulkan12NoExtFeatures {
	VkBool32 samplerMirrorClampToEdge;
	VkBool32 drawIndirectCount;
	VkBool32 descriptorIndexing;
	VkBool32 samplerFilterMinmax;
	VkBool32 shaderOutputViewportIndex;
	VkBool32 shaderOutputLayer;
	VkBool32 subgroupBroadcastDynamicId;
} MVKPhysicalDeviceVulkan12NoExtFeatures;

/** VkPhysicalDeviceVulkan14Features entries that did not originate in a prior extension. */
typedef struct MVKPhysicalDeviceVulkan14NoExtFeatures {
	VkBool32 pushDescriptor;
} MVKPhysicalDeviceVulkan14NoExtFeatures;

/**
 * The size of each type of struct in an argument buffer.
 *
 * Note: On devices with tier 1 argument buffers, the size of an array of `n` of the given item may be smaller than the size of `n * size`.
 * (Some tier 1 devices include metadata that's shared among multiple elements).
 */
struct MVKPhysicalDeviceArgumentBufferSizes {
	struct Entry {
		uint16_t size;
		uint16_t align;
	};
	Entry texture;
	Entry sampler;
	Entry pointer;
	Entry ulong;	/**< MTLDataTypeULong: an acceleration-structure descriptor's address slot. */
};

/** Per-stage and per-set descriptor capacity families for a physical device. */
struct MVKDescriptorCapacity {
	struct Counts {
		uint32_t samplers;
		uint32_t uniformBuffers;
		uint32_t storageBuffers;
		uint32_t sampledImages;
		uint32_t storageImages;
		uint32_t resources;
	};
	Counts bindingTable;
	Counts bindingTablePerSet;
	Counts argumentBuffer;
	uint32_t perSetDescriptors;
};

/** Represents a Vulkan physical GPU device. */
class MVKPhysicalDevice : public MVKDispatchableVulkanAPIObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PHYSICAL_DEVICE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_PHYSICAL_DEVICE_EXT; }

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _mvkInstance; }

	/** Populates the specified array with the supported extensions of this device. */
	VkResult getExtensionProperties(const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProperties);

	/** Populates the specified structure with the features of this device. */
	void getFeatures(VkPhysicalDeviceFeatures* features);

	/** Populates the specified structure with the features of this device. */
	void getFeatures(VkPhysicalDeviceFeatures2* features);

	/** Populates the specified structure with the properties of this device. */
	void getProperties(VkPhysicalDeviceProperties* properties);

	/** Populates the specified structure with the properties of this device. */
	void getProperties(VkPhysicalDeviceProperties2* properties);

	/** Returns the name of this device. */
	const char* getName() { return _properties.deviceName; }

	/** Returns whether the GPU is an NVIDIA GPU. */
	bool isNVIDIAGPU() const;

	/** Returns whether the GPU is an Intel GPU. */
	bool isIntelGPU() const;

	/** Returns whether the GPU supports exactly Metal Mac GPU Family 1. */
	bool isMacGPUFamily1() const;

	/** Returns whether reversed-depth viewports should be emulated instead of passed through to Metal. */
	bool shouldEmulateReversedDepthViewport() const;

	/** Populates the specified structure with the format properties of this device. */
	void getFormatProperties(VkFormat format, VkFormatProperties* pFormatProperties);

	/** Populates the specified structure with the format properties of this device. */
	void getFormatProperties(VkFormat format, VkFormatProperties2* pFormatProperties);

	/** Populates the specified structure with the multisample properties of this device. */
	void getMultisampleProperties(VkSampleCountFlagBits samples,
								  VkMultisamplePropertiesEXT* pMultisampleProperties);

	/** Populates the image format properties supported on this device. */
    VkResult getImageFormatProperties(VkFormat format,
                                      VkImageType type,
                                      VkImageTiling tiling,
                                      VkImageUsageFlags usage,
                                      VkImageCreateFlags flags,
                                      VkImageFormatProperties* pImageFormatProperties);

    /** Populates the image format properties supported on this device. */
    VkResult getImageFormatProperties(const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
                                      VkImageFormatProperties2* pImageFormatProperties);

	/** Returns whether the specified image parameters are eligible for Metal 4 placement sparse, optionally outputting its tile granularity. */
	bool supportsPlacementSparseImage(VkFormat format,
									  VkImageType type,
									  VkImageTiling tiling,
									  VkSampleCountFlagBits samples,
									  VkImageUsageFlags usage,
									  VkImageCreateFlags flags,
									  bool residencyRequired,
									  VkExtent3D* pOutGranularity);

	/** Populates the sparse image format properties supported on this device. */
	void getSparseImageFormatProperties(VkFormat format,
										VkImageType type,
										VkSampleCountFlagBits samples,
										VkImageUsageFlags usage,
										VkImageTiling tiling,
										uint32_t* pPropertyCount,
										VkSparseImageFormatProperties* pProperties);

	/** Populates the sparse image format properties supported on this device. */
	void getSparseImageFormatProperties(const VkPhysicalDeviceSparseImageFormatInfo2* pFormatInfo,
										uint32_t* pPropertyCount,
										VkSparseImageFormatProperties2* pProperties);

	/** Populates the external buffer properties supported on this device. */
	void getExternalBufferProperties(const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
									 VkExternalBufferProperties* pExternalBufferProperties);

	/** Populates the external fence properties supported on this device. */
	void getExternalFenceProperties(const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
									VkExternalFenceProperties* pExternalFenceProperties);

	/** Populates the external semaphore properties supported on this device. */
	void getExternalSemaphoreProperties(const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
										VkExternalSemaphoreProperties* pExternalSemaphoreProperties);

	/** Returns the supported time domains for calibration on this device. */
	VkResult getCalibrateableTimeDomains(uint32_t* pTimeDomainCount, VkTimeDomainEXT* pTimeDomains);

	/** Populates the specified structure with the tool properties of this device. */
	VkResult getToolProperties(uint32_t* pToolCount, VkPhysicalDeviceToolProperties* pToolProperties);

#pragma mark Surfaces

	/**
	 * Queries whether this device supports presentation to the specified surface,
	 * using a queue of the specified queue family.
	 */
	VkResult getSurfaceSupport(uint32_t queueFamilyIndex, MVKSurface* surface, VkBool32* pSupported);

	/** Returns the capabilities of the surface. */
	VkResult getSurfaceCapabilities(VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* pSurfaceCapabilities);

	/** Returns the capabilities of the surface. */
	VkResult getSurfaceCapabilities(const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
									VkSurfaceCapabilities2KHR* pSurfaceCapabilities);

	/**
	 * Returns the pixel formats supported by the surface.
	 *
	 * If pSurfaceFormats is null, the value of pCount is updated with the number of
	 * pixel formats supported by the surface.
	 *
	 * If pSurfaceFormats is not null, then pCount formats are copied into the array.
	 * If the number of available formats is less than pCount, the value of pCount is
	 * updated to indicate the number of formats actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of supported
	 * formats is larger than pCount. Returns other values if an error occurs.
	 */
	VkResult getSurfaceFormats(MVKSurface* surface, uint32_t* pCount, VkSurfaceFormatKHR* pSurfaceFormats);

	/**
	 * Returns the pixel formats supported by the surface.
	 *
	 * If pSurfaceFormats is null, the value of pCount is updated with the number of
	 * pixel formats supported by the surface.
	 *
	 * If pSurfaceFormats is not null, then pCount formats are copied into the array.
	 * If the number of available formats is less than pCount, the value of pCount is
	 * updated to indicate the number of formats actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of supported
	 * formats is larger than pCount. Returns other values if an error occurs.
	 */
	VkResult getSurfaceFormats(MVKSurface* surface, uint32_t* pCount, VkSurfaceFormat2KHR* pSurfaceFormats);

	/**
	 * Returns the presentation modes supported by the surface.
	 *
	 * If pPresentModes is null, the value of pCount is updated with the number of
	 * presentation modes supported by the surface.
	 *
	 * If pPresentModes is not null, then pCount presentation modes are copied into the array.
	 * If the number of available modes is less than pCount, the value of pCount is updated
	 * to indicate the number of presentation modes actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of supported
	 * presentation modes is larger than pCount. Returns other values if an error occurs.
	 */
	VkResult getSurfacePresentModes(MVKSurface* surface, uint32_t* pCount, VkPresentModeKHR* pPresentModes);

	/**
	 * Returns the rectangles that will be used on the surface by this physical device
	 * when the surface is presented.
	 *
	 * If pRects is null, the value of pRectCount is updated with the number of
	 * rectangles used the surface by this physical device.
	 *
	 * If pRects is not null, then pCount rectangles are copied into the array.
	 * If the number of rectangles is less than pCount, the value of pCount is updated
	 * to indicate the number of rectangles actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of rectangles
	 * is larger than pCount. Returns other values if an error occurs.
	 */
	VkResult getPresentRectangles(MVKSurface* surface, uint32_t* pRectCount, VkRect2D* pRects);


#pragma mark Queues

	/**
	 * If pQueueFamilyProperties is null, the value of pCount is updated with the number of
	 * queue families supported by this instance.
	 *
	 * If pQueueFamilyProperties is not null, then pCount queue family properties are copied into
	 * the array. If the number of available queue families is less than pCount, the value of
	 * pCount is updated to indicate the number of queue families actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of queue families
	 * available in this instance is larger than the specified pCount. Returns other values if
	 * an error occurs.
	 */
	VkResult getQueueFamilyProperties(uint32_t* pCount, VkQueueFamilyProperties* pQueueFamilyProperties);

	/**
	 * If pQueueFamilyProperties is null, the value of pCount is updated with the number of
	 * queue families supported by this instance.
	 *
	 * If pQueueFamilyProperties is not null, then pCount queue family properties are copied into
	 * the array. If the number of available queue families is less than pCount, the value of 
	 * pCount is updated to indicate the number of queue families actually returned in the array.
	 *
	 * Returns VK_SUCCESS if successful. Returns VK_INCOMPLETE if the number of queue families
	 * available in this instance is larger than the specified pCount. Returns other values if
	 * an error occurs.
	 */
	VkResult getQueueFamilyProperties(uint32_t* pCount, VkQueueFamilyProperties2KHR* pQueueFamilyProperties);


#pragma mark Memory models

	/** Returns a pointer to the memory characteristics of this device. */
    const VkPhysicalDeviceMemoryProperties* getMemoryProperties() { return &_memoryProperties; }

	/** Populates the specified memory properties with the memory characteristics of this device. */
	VkResult getMemoryProperties(VkPhysicalDeviceMemoryProperties* pMemoryProperties);

	/** Populates the specified memory properties with the memory characteristics of this device. */
	VkResult getMemoryProperties(VkPhysicalDeviceMemoryProperties2* pMemoryProperties);

	/**
	 * Returns a bit mask of all memory type indices. 
	 * Each bit [0..31] in the returned bit mask indicates a distinct memory type.
	 */
	uint32_t getAllMemoryTypes() const { return _allMemoryTypes; }

	/**
	 * Returns a bit mask of all memory type indices that allow host visibility to the memory. 
	 * Each bit [0..31] in the returned bit mask indicates a distinct memory type.
	 */
	uint32_t getHostVisibleMemoryTypes() const { return _hostVisibleMemoryTypes; }

	/**
	 * Returns a bit mask of all memory type indices that are coherent between host and device.
	 * Each bit [0..31] in the returned bit mask indicates a distinct memory type.
	 */
	uint32_t getHostCoherentMemoryTypes() const { return _hostCoherentMemoryTypes; }

	/**
	 * Returns a bit mask of all memory type indices that do NOT allow host visibility to the memory.
	 * Each bit [0..31] in the returned bit mask indicates a distinct memory type.
	 */
	uint32_t getPrivateMemoryTypes() const { return _privateMemoryTypes; }

	/**
	 * Returns a bit mask of all memory type indices that are lazily allocated.
	 * Each bit [0..31] in the returned bit mask indicates a distinct memory type.
	 */
	uint32_t getLazilyAllocatedMemoryTypes() const { return _lazilyAllocatedMemoryTypes; }

	/** Returns the external memory properties supported for buffers for the handle type and creation flags. */
	const VkExternalMemoryProperties& getExternalBufferProperties(VkExternalMemoryHandleTypeFlagBits handleType,
																  VkBufferCreateFlags flags = 0) const;

	/** Returns the external memory properties supported for images for the handle type and creation flags. */
	const VkExternalMemoryProperties& getExternalImageProperties(VkFormat format,
																 VkExternalMemoryHandleTypeFlagBits handleType,
																 VkImageCreateFlags flags = 0) const;

	/** Returns whether MVK_SPARSE_TEST_ALLOW_EXTERNAL_MEMORY=1 is armed (regression fault-injection check). */
	bool sparseTestAllowsExternalMemory() const;

	uint32_t getExternalResourceMemoryTypeBits(VkExternalMemoryHandleTypeFlagBits handleType, const void* handle) const;

	/** Returns the amount of memory currently consumed by the GPU. */
	size_t getCurrentAllocatedSize() const;

	/** Returns the recommended maximum working set size for the GPU. */
	uint64_t getRecommendedMaxWorkingSetSize() const;


#pragma mark Metal

	/** Populates the specified structure with the Metal-specific features of this device. */
	const MVKPhysicalDeviceMetalFeatures* getMetalFeatures() const { return &_metalFeatures; }

	/** Returns whether argument buffers are in use. */
	bool isUsingMetalArgumentBuffers() const { return _isUsingMetalArgumentBuffers; }

	/** Returns whether shader-emulated sampler reduction is active on this physical device. */
	bool emulatesSamplerReduction() const { return _emulatesSamplerReduction; }

	/** Returns whether shader-emulated sampler LOD bias is active on this physical device. */
	bool emulatesSamplerLodBias() const { return _emulatesSamplerLodBias; }

	/** Returns whether any sampler state is shader-emulated on this physical device. */
	bool emulatesSamplerState() const { return _emulatesSamplerReduction || _emulatesSamplerLodBias; }

	/** Returns whether VK_EXT_sampler_filter_minmax / samplerFilterMinmax is advertised. */
	bool advertisesSamplerReduction() const { return _gpuCapabilities.supportsSamplerReduction || _emulatesSamplerReduction; }

	/** Returns whether shader-emulated 64-bit buffer atomics are available on this physical device. */
	bool emulatesInt64Atomics() const { return _emulatesInt64Atomics; }

	/** Returns whether VK_{KHR,NV}_fragment_shader_barycentric (including PerVertexKHR via Metal 4 vertex_value<T>) is supported. */
	bool supportsFragmentShaderBarycentric() const { return _metalFeatures.shaderBarycentricCoordinates && _gpuCapabilities.supportsVertexValue && (_metalFeatures.mslVersion >= 40000); }

	/** Returns whether VK_EXT_descriptor_buffer is advertised by this physical device. */
	bool supportsDescriptorBuffer() const { return _supportedExtensions.vk_EXT_descriptor_buffer.enabled; }

	/** Returns whether this device supports Apple Silicon TBDR framebuffer-fetch subpasses (MSL >= 2.3). */
	bool supportsFramebufferFetchSubpasses() const { return _metalFeatures.tileBasedDeferredRendering && (_metalFeatures.mslVersion >= 20300); }

	/** MoltenVK : returns the detected Apple Silicon GPU core count (0 for non-Apple GPUs). */
	uint32_t getGPUCoreCount() const { return _gpuCoreCount; }

	/** Returns whether Metal mesh/object shaders (VK_EXT_mesh_shader & GS->Mesh) are supported on this physical device. */
	bool supportsMeshShaders() const { return _supportsMeshShaders; }

	/** Returns the texel-buffer offset alignment properties this device advertises. */
	const VkPhysicalDeviceTexelBufferAlignmentProperties& getTexelBufferAlignmentProperties() const { return _texelBuffAlignProperties; }

	/** Returns whether or not vertex instancing can be used to implement multiview. */
	bool canUseInstancingForMultiview() { return _metalFeatures.layeredRendering; }

	/** Returns the underlying Metal device. */
	id<MTLDevice> getMTLDevice() const { return _mtlDevice; }

	/** Returns the MTLStorageMode that matches the Vulkan memory property flags. */
	MTLStorageMode getMTLStorageModeFromVkMemoryPropertyFlags(VkMemoryPropertyFlags vkFlags);

	/** Returns the MTLDevice capabilities. */
	const MVKMTLDeviceCapabilities getMTLDeviceCapabilities() { return _gpuCapabilities; }

	/** Returns info on the sizes of argument buffers. */
	const MVKPhysicalDeviceArgumentBufferSizes& getArgumentBufferSizes() const { return _argumentBufferSizes; }

	/** Returns the per-stage and per-set descriptor capacity families of this device. */
	MVKDescriptorCapacity getDescriptorCapacity() const;


#pragma mark Construction

	/** Constructs an instance wrapping the specified Vulkan instance and Metal device. */
	MVKPhysicalDevice(MVKInstance* mvkInstance, id<MTLDevice> mtlDevice);

	/** Default destructor. */
	~MVKPhysicalDevice() override;

    /**
     * Returns a reference to this object suitable for use as a Vulkan API handle.
     * This is the compliment of the getMVKPhysicalDevice() method.
     */
    VkPhysicalDevice getVkPhysicalDevice() { return (VkPhysicalDevice)getVkHandle(); }

    /**
     * Retrieves the MVKPhysicalDevice instance referenced by the VkPhysicalDevice handle.
     * This is the compliment of the getVkPhysicalDevice() method.
     */
    static inline MVKPhysicalDevice* getMVKPhysicalDevice(VkPhysicalDevice vkPhysicalDevice) {
        return (MVKPhysicalDevice*)getDispatchableObject(vkPhysicalDevice);
    }

protected:
	friend class MVKDevice;
	friend class MVKDeviceTrackingMixin;

	void propagateDebugName() override {}
    void initMetalFeatures();
	void initSamplerEmulation();
	void initFeatures();
	void initMTLDevice();
	void initProperties();
	void initLimits();
	void initGPUInfoProperties();
	void initAppleGPUCoreCount();
	bool isAMDRDNAGPU();
	void initMemoryProperties();
	void initVkSemaphoreStyle();
	void setMemoryHeap(uint32_t heapIndex, VkDeviceSize heapSize, VkMemoryHeapFlags heapFlags);
	void setMemoryType(uint32_t typeIndex, uint32_t heapIndex, VkMemoryPropertyFlags propertyFlags);
	uint64_t getVRAMSize();
	uint32_t getMaxSamplerCount() const;
	void initExternalMemoryProperties();
	void initExtensions();
	void initCounterSets();
	bool needsCounterSetRetained();
	void updateTimestampPeriod();
	MVKArrayRef<MVKQueueFamily*> getQueueFamilies();
	void initPipelineCacheUUID();
	uint32_t getHighestGPUCapability();
	uint32_t getMoltenVKGitRevision();
	void populateDeviceIDProperties(VkPhysicalDeviceVulkan11Properties* pVk11Props);
	void populateSubgroupProperties(VkPhysicalDeviceVulkan11Properties* pVk11Props);
	template<typename HostImageCopyProps> void populateHostImageCopyProperties(HostImageCopyProps* pHostImageCopyProps);
	bool isTier2MetalArgumentBuffers();
	void logGPUInfo();

	MVKInstance* _mvkInstance;
	id<MTLDevice> _mtlDevice;
	const MVKMTLDeviceCapabilities _gpuCapabilities;
	const MVKExtensionList _supportedExtensions;
	bool _emulatesSamplerReduction = false;
	bool _emulatesSamplerLodBias = false;
	bool _emulatesInt64Atomics = false;
	MVKPixelFormats _pixelFormats;
	VkPhysicalDeviceFeatures _features;
	MVKPhysicalDeviceVulkan12NoExtFeatures _vulkan12NoExtFeatures;
	MVKPhysicalDeviceVulkan14NoExtFeatures _vulkan14NoExtFeatures;
	MVKPhysicalDeviceMetalFeatures _metalFeatures;
	VkPhysicalDeviceProperties _properties;
	VkPhysicalDeviceTexelBufferAlignmentProperties _texelBuffAlignProperties;
	VkPhysicalDeviceMemoryProperties _memoryProperties;
	MVKSmallVector<MVKQueueFamily*, kMVKQueueFamilyCount> _queueFamilies;
	VkExternalMemoryProperties _hostPointerExternalMemoryProperties;
	VkExternalMemoryProperties _mtlBufferExternalMemoryProperties;
	VkExternalMemoryProperties _mtlBufferHeapExternalMemoryProperties;
	VkExternalMemoryProperties _mtlTextureExternalMemoryProperties;
	VkExternalMemoryProperties _mtlTextureHeapExternalMemoryProperties;
	id<MTLCounterSet> _timestampMTLCounterSet;
	MVKSemaphoreStyle _vkSemaphoreStyle;
	MTLTimestamp _prevCPUTimestamp = 0;
	MTLTimestamp _prevGPUTimestamp = 0;
	uint32_t _allMemoryTypes;
	uint32_t _hostVisibleMemoryTypes;
	uint32_t _hostCoherentMemoryTypes;
	uint32_t _privateMemoryTypes;
	uint32_t _lazilyAllocatedMemoryTypes;
	MVKPhysicalDeviceArgumentBufferSizes _argumentBufferSizes;
	bool _hasUnifiedMemory = true;
	bool _isUsingMetalArgumentBuffers = true;
	bool _supportsMeshShaders = false;
	uint32_t _gpuCoreCount = 0;
};


#pragma mark -
#pragma mark MVKDevice

typedef enum {
	MVKActivityPerformanceValueTypeDuration,
	MVKActivityPerformanceValueTypeByteCount,
} MVKActivityPerformanceValueType;

/** Reason an MVKRayTracingPipeline switched from hardware IFB traversal to intersection_query + VFT. */
enum class MVKRTSWTraversalReason : uint8_t {
	None = 0,
	RayQueryInTraversalStage = 1,
	ForcedByTestKnob = 2,
};

typedef struct MVKMTLBlitEncoder {
	id<MTLBlitCommandEncoder> mtlBlitEncoder = nil;
	id<MTLCommandBuffer> mtlCmdBuffer = nil;
} MVKMTLBlitEncoder;

/** A buffer device address resolved to its containing Metal buffer and offset. */
typedef struct MVKResolvedBufferRegion {
	MVKBuffer* buffer = nullptr;
	id<MTLBuffer> mtlBuffer = nil;
	NSUInteger offset = 0;
	/**
	 * the bytes from the resolved address to the END of the VkBuffer it resolved into — what a
	 * consumer may read or write through this address without leaving the app's own buffer. Metal
	 * bounds nothing here (tests: a TLAS build against a 1-byte instance buffer
	 * completes with no error), so a consumer that walks N records from the address must clamp N
	 * against this itself. 0 when the address did not resolve.
	 */
	VkDeviceSize length = 0;
	explicit operator bool() const { return buffer != nullptr; }
} MVKResolvedBufferRegion;

// Arbitrary, after that many barriers with a given source pipeline stage we will wrap around
// and potentially introduce extra synchronization on previous invocations of the same stage.
static const uint32_t kMVKBarrierFenceCount = 64;

class MVKLiveList {
	// std::mutex is kind of massive and we're making a lot of these...
	class Lock {
		os_unfair_lock _mtx = OS_UNFAIR_LOCK_INIT;
	public:
		Lock() = default;
		Lock(Lock&&) = delete;
		void lock()   { os_unfair_lock_lock(&_mtx); }
		void unlock() { os_unfair_lock_unlock(&_mtx); }
	};

	struct alignas(64) Group {
		Lock lock;
		std::unordered_map<id, uint32_t> entries;
	};

	static constexpr size_t GROUP_BITS = 4;
	Group groups[1 << GROUP_BITS];
	Group* getGroup(id object);

public:
	class IsLiveResult {
		friend class MVKLiveList;
		Lock* lock;
		bool value;
		IsLiveResult(std::pair<Lock*, bool> res): lock(res.first), value(res.second) {}
		IsLiveResult(IsLiveResult&&) = delete;
	public:
		~IsLiveResult() { lock->unlock(); }
		operator bool() const { return value; }
	};

	void add(id object);
	void remove(id object);
	IsLiveResult isLive(id object) { return isLive_(object); }

	/**
	 * Instrumentation for the resource-lifetime diagnostics: how many objects are still tracked, the SUM of
	 * their reference counts, and how many add() calls this list has ever seen.
	 *
	 * ⚠ BOTH SURVIVOR METRICS ARE REPORTED BECAUSE ONE OF THEM CANNOT TELL TWO BUGS APART.
	 * remove() erases only when the count reaches 1, so a STRAY ADD (count 2, one remove, one
	 * entry left at count 1) and a SKIPPED REMOVE (count 1, no remove, one entry left at count 1)
	 * both leave exactly one entry. The refcount sum separates them. `adds` is what proves the
	 * ledger was actually ENABLED for the run — a disabled ledger reports 0/0/0, which is
	 * indistinguishable from a perfectly clean one under the survivor metrics alone.
	 */
	void stats(size_t& outEntries, uint64_t& outRefSum, uint64_t& outAdds);

private:
	std::pair<Lock*, bool> isLive_(id object);
	std::atomic<uint64_t> _adds{0};
};

struct MVKLiveResourceSet {
	bool enabled;
	MVKLiveList textures;
	MVKLiveList buffers;
	MVKLiveList samplers;

	/** Survivor counts for the whole set, for the LR obs record. See MVKLiveList::stats(). */
	void stats(size_t& texEntries, uint64_t& texRefSum, uint64_t& texAdds) {
		textures.stats(texEntries, texRefSum, texAdds);
	}

	void add(id<MTLTexture> tex)       { if (enabled) textures.add(tex); }
	void add(id<MTLBuffer> buf)        { if (enabled) buffers .add(buf); }
	void add(id<MTLSamplerState> samp) { if (enabled) samplers.add(samp); }
	void remove(id<MTLTexture> tex)       { if (enabled) textures.remove(tex); }
	void remove(id<MTLBuffer> buf)        { if (enabled) buffers .remove(buf); }
	void remove(id<MTLSamplerState> samp) { if (enabled) samplers.remove(samp); }
	MVKLiveList::IsLiveResult isLive(id<MTLTexture> tex)       { assert(enabled); return textures.isLive(tex); }
	MVKLiveList::IsLiveResult isLive(id<MTLBuffer> buf)        { assert(enabled); return buffers .isLive(buf); }
	MVKLiveList::IsLiveResult isLive(id<MTLSamplerState> samp) { assert(enabled); return samplers.isLive(samp); }
};

class MVKVisibilityBuffer {
public:
	struct FenceSet {
		id<MTLFence> read;     ///< Updated by reads
		id<MTLFence> write;    ///< Updated by writes, and waited on by reads
		id<MTLFence> prevRead; ///< The read fence from the previous use of the buffer, waited on by writes to prevent WAR hazards
	};
private:
	id<MTLBuffer> _buffer = nullptr;
	uint32_t _currentOffset = 0;
	uint32_t _halfSize = 0;		///< 0, not indeterminate: currentFence()'s >= test reads it on default-constructed instances
	id<MTLFence> _fences[3][2] = {};
public:
	id<MTLBuffer> buffer() const { return _buffer; }
	uint32_t offset() const { return _currentOffset; }
	uint32_t size() const { return _halfSize * 2; }
	bool isFirstWithCurrentFence() const { return _currentOffset == _halfSize || _currentOffset == 0; }
	/**
	 * The half boundary is INCLUSIVE: `_currentOffset == _halfSize` is the FIRST slot of the
	 * HIGH half — isFirstWithCurrentFence() says so itself. A `>` test therefore handed that
	 * one slot the LOW half's fences, and since MVKOcclusionQueryCommandEncoderState records
	 * a _copyFences entry exactly when isFirstWithCurrentFence() is true, a query batch that
	 * crosses the boundary recorded the low half's write fence twice and the high half's
	 * never — so the accumulate pass could read the high half's slots before the fragment
	 * writes landed, and the boundary write skipped the high half's WAR wait.
	 */
	FenceSet currentFence() const {
		uint32_t idx = fenceHalfForOffset(_currentOffset);
		return { _fences[0][idx], _fences[1][idx], _fences[2][idx] };
	}
	/**
	 * Which half's fences a slot offset selects. Split out of currentFence() so the
	 * self-test below can walk the EXACT predicate the driver uses — including the fault
	 * flag — rather than a restatement of it that could drift.
	 */
	uint32_t fenceHalfForOffset(uint32_t offset) const {
		uint32_t idx = offset >= _halfSize ? 1 : 0;
#if MVK_ENABLE_TEST_KNOBS
		if (_faultLoHiBoundary && offset == _halfSize) { idx = 0; }	// gate self-test only
#endif
		return idx;
	}
	/**
	 * Writes one line per visibility buffer created when the boundary self-test is armed —
	 * `vizfence_selftest=<violations>:<slots>:<halfSlots>`.
	 */
#if MVK_ENABLE_TEST_KNOBS
	void runFenceBoundarySelfTest() const;
	/** Restores the pre-fix boundary, so the gate can prove it has fault-injection check. */
	static bool _faultLoHiBoundary;
#else
	inline void runFenceBoundarySelfTest() const {}
#endif
	MVKVisibilityBuffer() = default;
	MVKVisibilityBuffer(id<MTLDevice> device, NSUInteger size, uint32_t nameIdx);
	MVKVisibilityBuffer(const MVKVisibilityBuffer&) = delete;
	MVKVisibilityBuffer(MVKVisibilityBuffer&& other) {
		_buffer = std::exchange(other._buffer, nil);
		_currentOffset = other._currentOffset;
		_halfSize = other._halfSize;
		for (uint32_t i = 0; i < std::size(_fences); i++)
			for (uint32_t j = 0; j < std::size(_fences[0]); j++)
				_fences[i][j] = std::exchange(other._fences[i][j], nil);
	}
	~MVKVisibilityBuffer();
	/// Advances `_currentOffset`, swaps fences if needed, and returns the new offset.
	uint32_t advanceOffset();
	MVKVisibilityBuffer& operator=(MVKVisibilityBuffer&& other) {
		if (this != &other) {
			this->~MVKVisibilityBuffer();
			new (this) MVKVisibilityBuffer(std::move(other));
		}
		return *this;
	}
};

/**
 * MoltenVK : the ROLES of the device-owned emergency temp-buffer regions.
 *
 *  gave each MVKMTLBufferAllocator its own 64 KiB emergency region. Three allocators live in
 * every MVKCommandEncodingPool and one MVKCommandEncodingPool lives in every VkCommandPool, so the
 * cost was 3 x 64 KiB of permanently allocated, permanently MTLPurgeableStateNonVolatile device
 * memory PER VkCommandPool -- paid even by a pool that never encodes . moved the regions
 * here: three per VkDevice, created at vkCreateDevice, with every other property held
 * byte-identical (length, storage mode, residency, purgeability, the `length <= region` serve
 * predicate, the report text and the OOM latch).
 *
 * ⚠ THE ROLES ARE NOT STORAGE MODES, and collapsing them to two would be a behaviour change, not
 * a tidy-up. The private and dedicated allocators both ask for MTLStorageModePrivate, so a
 * storage-mode-keyed store would hand them ONE shared region where today they hold two distinct
 * ones. That may well be sound -- the region's contents are garbage by construction and the
 * submission is latched VK_ERROR_OUT_OF_DEVICE_MEMORY -- but it is a separate proposition with no
 * measurement behind it, and the core claim is that everything except the owner is unchanged.
 * Keep one region per allocator role.
 */
enum MVKEmergencyRegionRole {
	kMVKEmergencyRegionRoleShared    = 0,	/**< MVKCommandEncodingPool::_mtlBufferAllocator (MTLStorageModeShared). */
	kMVKEmergencyRegionRolePrivate   = 1,	/**< MVKCommandEncodingPool::_privateMtlBufferAllocator. */
	kMVKEmergencyRegionRoleDedicated = 2,	/**< MVKCommandEncodingPool::_dedicatedMtlBufferAllocator. */
	kMVKEmergencyRegionRoleCount     = 3,
};

/** MoltenVK : test knob (`MVK_SPARSE_TEST_LATCH_ALIAS_COUNT`) latching _sparseAliasedResourceCount >= 1 across resource destruction. */
bool mvkSparseTestLatchAliasCount();

/** MoltenVK : test knob (`MVK_SPARSE_TEST_UNSCOPED_ALIAS_BARRIER`) forcing unconditional CB splits whenever any sparse-aliased resource is live. */
bool mvkSparseTestUnscopedAliasBarrier();

class MVK_SCOPED_CAPABILITY MVKUniqueLock {
public:
	explicit MVKUniqueLock(std::mutex& m) MVK_ACQUIRE(m) : _lk(m) {}
	~MVKUniqueLock() MVK_RELEASE() = default;
	MVKUniqueLock(const MVKUniqueLock&) = delete;
	MVKUniqueLock& operator=(const MVKUniqueLock&) = delete;
	std::unique_lock<std::mutex>& raw() { return _lk; }
private:
	std::unique_lock<std::mutex> _lk;
};

struct MVK_SCOPED_CAPABILITY MVKUniqueLockCapability {
	explicit MVKUniqueLockCapability(std::unique_lock<std::mutex>& lk, std::mutex& m) MVK_ACQUIRE(m) {
		(void)lk; (void)m;
		assert(lk.owns_lock() && lk.mutex() == &m);
	}
	~MVKUniqueLockCapability() MVK_RELEASE() {}
	MVKUniqueLockCapability(const MVKUniqueLockCapability&) = delete;
	MVKUniqueLockCapability& operator=(const MVKUniqueLockCapability&) = delete;
};

/**
 * MoltenVK : Device-level shared free-pool for large and multi-worker draw ICBs (L2).
 * L1 (MVKPooledDrawICBs) remains per-VkCommandPool and handles small buckets b0..b9 (0 L2 cost)
 * plus first-level caching for b10..b12. Buckets b13..b16 (5.4..43.3 MiB, including Wave E
 * 65536-slot chunks) bypass L1 directly to this device-level pool so multi-worker engines avoid
 * N_pools * 90 MiB per-pool pinning and share ICBs across worker VkCommandPools within a bounded
 * 1280 MiB ceiling. Buckets b10..b12 spill L1 misses and overflow returns here.
 */
struct MVKDeviceDrawICBPool {
	static constexpr uint32_t kBucketCount = 32;
	static constexpr uint32_t kPlainICBBytesPerCommand = 692;
	static constexpr uint32_t kMeshICBBytesPerCommand = 1280;	// Measured 1,310,720 B @ N=1024
	static constexpr uint32_t kICBBytesPerCommand = kPlainICBBytesPerCommand;
	static constexpr uint32_t kMinSharedBucket = 10;
	static constexpr uint32_t kDirectMinBucket = 13;
	static constexpr uint32_t kMaxSharedBucket = 16;
#if MVK_MACOS
	static constexpr uint32_t kMaxSlotsPerBucket = 24;
	static constexpr uint64_t kMaxRetainedBytes = 1280ull * 1024 * 1024;
#else
	static constexpr uint32_t kMaxSlotsPerBucket = 6;
	static constexpr uint64_t kMaxRetainedBytes = 256ull * 1024 * 1024;
#endif

	static constexpr uint64_t bytesForBucket(uint32_t bucket, bool isMesh = false) {
		return (uint64_t)(isMesh ? kMeshICBBytesPerCommand : kPlainICBBytesPerCommand) << bucket;
	}
	static constexpr uint32_t slotCapForBucket(uint32_t bucket, bool isMesh = false) {
		if (bucket < kMinSharedBucket || bucket > kMaxSharedBucket) { return 0; }
		uint64_t byBudget = kMaxRetainedBytes / bytesForBucket(bucket, isMesh);
		return byBudget > kMaxSlotsPerBucket ? kMaxSlotsPerBucket : (uint32_t)byBudget;
	}
	static constexpr bool usesDirectDevicePool(uint32_t bucket) {
		return bucket >= kDirectMinBucket && bucket <= kMaxSharedBucket;
	}

	struct BucketArray {
		id<MTLIndirectCommandBuffer> icbs[kBucketCount][kMaxSlotsPerBucket] = {};
		uint8_t counts[kBucketCount] = {};
	};
};

static_assert(MVKDeviceDrawICBPool::slotCapForBucket(9, false) == 0, "b0..b9 plain stay strictly L1-only");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(9, true) == 0, "b0..b9 mesh stay strictly L1-only");
#if MVK_MACOS
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(10, false) == 24, "b10 plain L2 cap");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(16, false) == 24, "b16 plain L2 cap fits 1280 MiB ceiling");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(16, true) == 16, "b16 mesh L2 cap fits 1280 MiB ceiling (16 * 80 MiB)");
#else
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(10, false) == 6, "b10 plain mobile L2 cap");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(16, false) == 5, "b16 plain mobile L2 cap fits 256 MiB ceiling");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(16, true) == 3, "b16 mesh mobile L2 cap fits 256 MiB ceiling (3 * 80 MiB)");
#endif
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(17, false) == 0, "b17+ plain stay strictly L1-only");
static_assert(MVKDeviceDrawICBPool::slotCapForBucket(17, true) == 0, "b17+ mesh stay strictly L1-only");
static_assert(MVKDeviceDrawICBPool::kMaxSlotsPerBucket <= UINT8_MAX, "counts[] is uint8");

/** Represents a Vulkan logical GPU device, associated with a physical device. */
class MVKDevice : public MVKDispatchableVulkanAPIObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DEVICE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_EXT; }

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _physicalDevice->_mvkInstance; }

	const MVKPhysicalDevice* getPhysicalDevice() const { return _physicalDevice; }

	/**
	 * MoltenVK (re-scoped to the LOGICAL device by ): does an INLINE UNIFORM
	 * BLOCK descriptor get a `spvDescMeta` record carrying its byte size?
	 *
	 * MoltenVK gives an inline uniform block the `OutlinedData` GPU layout — a POINTER in the
	 * argument buffer to bytes held elsewhere in the set's allocation — and registers it with the
	 * converter as an ordinary buffer resource (`addResourceBindingToShaderConfig`,
	 * MVKPipeline.mm), never as SPIRV-Cross's inlined `inline_uniform_blocks`.  So the emitter
	 * bounds an access to it exactly like a uniform buffer's, out of the metadata record at the
	 * binding's argument-buffer resource index — a slot `writeAuxOffsets` has always RESERVED for
	 * it and nothing ever wrote.  With the clamps on, that read a range nobody published.
	 *
	 * ⚠ ONE predicate, for the reason the clamps have one: the aux-array sizing, the writer and the
	 * compiled clamps must agree.  It follows whether the clamps can be on at all on THIS logical
	 * device — the enabled `robustBufferAccess` (the Vulkan 1.0 feature has these clamps and no other
	 * implementation) or the robustness force diagnostic knob — so a device that runs no clamps lays its
	 * descriptor sets out byte-identically to before this item. removed the third and fourth
	 * sources, the ENABLED `robustBufferAccess2` and `nullDescriptor`.
	 */
	bool usesInlineUniformBlockMeta() const { return _useInlineUniformBlockMeta; }

	/**
	 * MoltenVK : the DEVICE's default for the converter's buffer clamps and the vertex
	 * guard — what a pipeline gets when no VkPipelineRobustnessCreateInfo says otherwise:
	 * `robustBufferAccess` gated on MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS (permanent default-off
	 * opt-in), or the robustness force diagnostic knob. It lives here so that the
	 * device-creation record and the pipelines read ONE value, and so that
	 * MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS controls the v1 bit in one place.
	 */
	bool robustBufferAccessByDefault() const { return _robustBufferAccessByDefault; }

	/** Returns the name of this device. */
	const char* getName() { return _physicalDevice->_properties.deviceName; }

	/** Returns the list of live resources. */
	MVKLiveResourceSet& getLiveResources() { return _liveResources; }

    /** Returns the common resource factory for creating command resources. */
    MVKCommandResourceFactory* getCommandResourceFactory() { return _commandResourceFactory; }

	/** Returns the function pointer corresponding to the specified named entry point. */
	PFN_vkVoidFunction getProcAddr(const char* pName);

	/** Returns the queue at the specified index within the specified family. */
	MVKQueue* getQueue(uint32_t queueFamilyIndex, uint32_t queueIndex);

	/** Returns the queue at the specified index if created by the device, or nullptr. */
	MVKQueue* getQueueIfPresent(uint32_t queueFamilyIndex, uint32_t queueIndex);

	/** Returns the total number of Vulkan queues created across all queue families. */
	uint32_t getTotalQueueCount() const;

	/** Returns the queue described by the specified structure. */
	MVKQueue* getQueue(const VkDeviceQueueInfo2* queueInfo);

	/** Retrieves the queue at the lowest queue and queue family indices used by the app. */
	MVKQueue* getAnyQueue();

	/** Block the current thread until all queues in this device are idle. */
	VkResult waitIdle();
	
	/** Mark this device (and optionally the physical device) as lost. Releases all waits for this device. */
	VkResult markLost(bool alsoMarkPhysicalDevice = false) MVK_EXCLUDES(_sem4Lock, _sparseFinishMutex);

	/** Returns whether or not the given descriptor set layout is supported. */
	void getDescriptorSetLayoutSupport(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
									   VkDescriptorSetLayoutSupport* pSupport);

	/** Populates the device group presentation capabilities. */
	VkResult getDeviceGroupPresentCapabilities(VkDeviceGroupPresentCapabilitiesKHR* pDeviceGroupPresentCapabilities);

	/** Populates the device group surface presentation modes. */
	VkResult getDeviceGroupSurfacePresentModes(MVKSurface* surface, VkDeviceGroupPresentModeFlagsKHR* pModes);

	/** Populates the device group peer memory features. */
	void getPeerMemoryFeatures(uint32_t heapIndex, uint32_t localDevice, uint32_t remoteDevice, VkPeerMemoryFeatureFlags* pPeerMemoryFeatures);

	/** Returns the properties of the host memory pointer. */
	VkResult getMemoryHostPointerProperties(VkExternalMemoryHandleTypeFlagBits handleType,
											const void* pHostPointer,
											VkMemoryHostPointerPropertiesEXT* pMemHostPtrProps);

	/** Samples timestamps from the specified domains and returns the sampled values. */
	void getCalibratedTimestamps(uint32_t timestampCount,
								 const VkCalibratedTimestampInfoEXT* pTimestampInfos,
								 uint64_t* pTimestamps,
								 uint64_t* pMaxDeviation);

    /** Returns whether or not the device supports acceleration structures*/
    VkAccelerationStructureCompatibilityKHR getAccelerationStructureCompatibility(const VkAccelerationStructureVersionInfoKHR* pVersionInfo);

    /** Returns the granularity of the dynamic rendering optimal render area.  */
    VkExtent2D getDynamicRenderAreaGranularity();

#pragma mark Object lifecycle

	MVKBuffer* createBuffer(const VkBufferCreateInfo* pCreateInfo,
							const VkAllocationCallbacks* pAllocator);
	void destroyBuffer(MVKBuffer* mvkBuff,
					   const VkAllocationCallbacks* pAllocator);

    MVKBufferView* createBufferView(const VkBufferViewCreateInfo* pCreateInfo,
                                    const VkAllocationCallbacks* pAllocator);
    void destroyBufferView(MVKBufferView* mvkBuffView,
                       const VkAllocationCallbacks* pAllocator);

	MVKImage* createImage(const VkImageCreateInfo* pCreateInfo,
						  const VkAllocationCallbacks* pAllocator);
	void destroyImage(MVKImage* mvkImg,
					  const VkAllocationCallbacks* pAllocator);

	MVKImageView* createImageView(const VkImageViewCreateInfo* pCreateInfo,
								  const VkAllocationCallbacks* pAllocator);
	void destroyImageView(MVKImageView* mvkImgView, const VkAllocationCallbacks* pAllocator);

	MVKSwapchain* createSwapchain(const VkSwapchainCreateInfoKHR* pCreateInfo,
								  const VkAllocationCallbacks* pAllocator);
	void destroySwapchain(MVKSwapchain* mvkSwpChn,
						  const VkAllocationCallbacks* pAllocator);

	MVKPresentableSwapchainImage* createPresentableSwapchainImage(const VkImageCreateInfo* pCreateInfo,
																  MVKSwapchain* swapchain,
																  uint32_t swapchainIndex,
																  const VkAllocationCallbacks* pAllocator);
	void destroyPresentableSwapchainImage(MVKPresentableSwapchainImage* mvkImg,
										  const VkAllocationCallbacks* pAllocator);

	MVKFence* createFence(const VkFenceCreateInfo* pCreateInfo,
						  const VkAllocationCallbacks* pAllocator);
	void destroyFence(MVKFence* mvkFence,
					  const VkAllocationCallbacks* pAllocator);

	MVKSemaphore* createSemaphore(const VkSemaphoreCreateInfo* pCreateInfo,
								  const VkAllocationCallbacks* pAllocator);
	void destroySemaphore(MVKSemaphore* mvkSem4,
						  const VkAllocationCallbacks* pAllocator);
    
    MVKDeferredOperation* createDeferredOperation(const VkAllocationCallbacks* pAllocator);
    void destroyDeferredOperation(MVKDeferredOperation* mvkDeferredOperation,
                                  const VkAllocationCallbacks* pAllocator);

	MVKEvent* createEvent(const VkEventCreateInfo* pCreateInfo,
						  const VkAllocationCallbacks* pAllocator);
	void destroyEvent(MVKEvent* mvkEvent,
					  const VkAllocationCallbacks* pAllocator);

	MVKQueryPool* createQueryPool(const VkQueryPoolCreateInfo* pCreateInfo,
								  const VkAllocationCallbacks* pAllocator);
	void destroyQueryPool(MVKQueryPool* mvkQP,
						  const VkAllocationCallbacks* pAllocator);

	MVKShaderModule* createShaderModule(const VkShaderModuleCreateInfo* pCreateInfo,
										const VkAllocationCallbacks* pAllocator);
	void destroyShaderModule(MVKShaderModule* mvkShdrMod,
							 const VkAllocationCallbacks* pAllocator);

	MVKPipelineCache* createPipelineCache(const VkPipelineCacheCreateInfo* pCreateInfo,
										  const VkAllocationCallbacks* pAllocator);
	void destroyPipelineCache(MVKPipelineCache* mvkPLC,
							  const VkAllocationCallbacks* pAllocator);

	MVKPipelineLayout* createPipelineLayout(const VkPipelineLayoutCreateInfo* pCreateInfo,
	                                           const VkAllocationCallbacks* pAllocator);
	void destroyPipelineLayout(MVKPipelineLayout* mvkPLL,
							   const VkAllocationCallbacks* pAllocator);
    
    MVKAccelerationStructure* createAccelerationStructure(const VkAccelerationStructureCreateInfoKHR* pCreateInfo,
                                                          const VkAllocationCallbacks*                pAllocator);
    void destroyAccelerationStructure(MVKAccelerationStructure*     mvkAccStruct,
                                      const VkAllocationCallbacks*  pAllocator);

    /**
     * Template function that creates count number of pipelines of type PipelineType,
     * using a collection of configuration information of type PipelineInfoType,
     * and adds the new pipelines to the specified pipeline cache.
     */
    template<typename PipelineType, typename PipelineInfoType>
    VkResult createPipelines(VkPipelineCache pipelineCache,
                             uint32_t count,
                             const PipelineInfoType* pCreateInfos,
                             const VkAllocationCallbacks* pAllocator,
                             VkPipeline* pPipelines);
    void destroyPipeline(MVKPipeline* mvkPPL,
                         const VkAllocationCallbacks* pAllocator);

	MVKSampler* createSampler(const VkSamplerCreateInfo* pCreateInfo,
							  const VkAllocationCallbacks* pAllocator);
	void destroySampler(MVKSampler* mvkSamp,
						const VkAllocationCallbacks* pAllocator);

	MVKSamplerYcbcrConversion* createSamplerYcbcrConversion(const VkSamplerYcbcrConversionCreateInfo* pCreateInfo,
										                    const VkAllocationCallbacks* pAllocator);
	void destroySamplerYcbcrConversion(MVKSamplerYcbcrConversion* mvkSampConv,
								       const VkAllocationCallbacks* pAllocator);

	MVKDescriptorSetLayout* createDescriptorSetLayout(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
	                                                     const VkAllocationCallbacks* pAllocator);
	void destroyDescriptorSetLayout(MVKDescriptorSetLayout* mvkDSL,
									const VkAllocationCallbacks* pAllocator);

	void getDescriptor(const VkDescriptorGetInfoEXT* pDescriptorInfo,
					   size_t dataSize,
					   void* pDescriptor);

	MVKDescriptorPool* createDescriptorPool(const VkDescriptorPoolCreateInfo* pCreateInfo,
	                                           const VkAllocationCallbacks* pAllocator);
	void destroyDescriptorPool(MVKDescriptorPool* mvkDP,
							   const VkAllocationCallbacks* pAllocator);

	MVKDescriptorUpdateTemplate* createDescriptorUpdateTemplate(const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
																const VkAllocationCallbacks* pAllocator);
	void destroyDescriptorUpdateTemplate(MVKDescriptorUpdateTemplate* mvkDUT,
										 const VkAllocationCallbacks* pAllocator);

	MVKFramebuffer* createFramebuffer(const VkFramebufferCreateInfo* pCreateInfo,
									  const VkAllocationCallbacks* pAllocator);
	MVKFramebuffer* createFramebuffer(const VkRenderingInfo* pRenderingInfo,
									  const VkAllocationCallbacks* pAllocator);
	void destroyFramebuffer(MVKFramebuffer* mvkFB,
							const VkAllocationCallbacks* pAllocator);

	MVKRenderPass* createRenderPass(const VkRenderPassCreateInfo* pCreateInfo,
									const VkAllocationCallbacks* pAllocator);
	MVKRenderPass* createRenderPass(const VkRenderPassCreateInfo2* pCreateInfo,
									const VkAllocationCallbacks* pAllocator);
	MVKRenderPass* createRenderPass(const VkRenderingInfo* pRenderingInfo,
									const VkAllocationCallbacks* pAllocator);
	void destroyRenderPass(MVKRenderPass* mvkRP,
						   const VkAllocationCallbacks* pAllocator);

	MVKCommandPool* createCommandPool(const VkCommandPoolCreateInfo* pCreateInfo,
									  const VkAllocationCallbacks* pAllocator);
	void destroyCommandPool(MVKCommandPool* mvkCmdPool,
							const VkAllocationCallbacks* pAllocator);

	MVKDeviceMemory* allocateMemory(const VkMemoryAllocateInfo* pAllocateInfo,
									const VkAllocationCallbacks* pAllocator,
									bool forceTracked = false);
	void freeMemory(MVKDeviceMemory* mvkDevMem,
					const VkAllocationCallbacks* pAllocator);

	VkResult createPrivateDataSlot(const VkPrivateDataSlotCreateInfoEXT* pCreateInfo,
								   const VkAllocationCallbacks* pAllocator,
								   VkPrivateDataSlot* pPrivateDataSlot);

	void destroyPrivateDataSlot(VkPrivateDataSlot privateDataSlot,
								const VkAllocationCallbacks* pAllocator);


#pragma mark Operations

	/** Tell the GPU to be ready to use any of the GPU-addressable buffers. */
	void encodeGPUAddressableBuffers(MVKUseResourceHelper& resources, MVKResourceUsageStages stage);

#if MVK_ENABLE_TEST_KNOBS
	bool isResidencyTestForceBDAUseResource() const { return _residencyTestForceBDAUseResource; }
	bool isResidencyTestNoDeferredRelease() const { return _residencyTestNoDeferredRelease; }
#else
	constexpr bool isResidencyTestForceBDAUseResource() const { return false; }
	constexpr bool isResidencyTestNoDeferredRelease() const { return false; }
#endif
	static bool mvkSyncTestSkipDeviceAsyncDrain();
	static bool mvkSyncTestLatchAsyncDrain();
	void noteASConditionAllocation(bool pooled);
	void noteASCopyVerticesMode(uint32_t mode);

	void beginAsyncCompletion(uint64_t count = 1) {
		if (count > 0) {
			_asyncCompletionState.fetch_add(count, std::memory_order_acq_rel);
		}
	}
	void endAsyncCompletion() MVK_EXCLUDES(_asyncCompletionMutex) {
		uint64_t expected = _asyncCompletionState.load(std::memory_order_acquire);
		for (;;) {
			if ((expected & kAsyncDrainCountMask) == 0ull) { return; }
			if ((expected & (kAsyncDrainWaitingBit | kAsyncDrainCountMask)) != (kAsyncDrainWaitingBit | 1ull)) {
				if (_asyncCompletionState.compare_exchange_weak(
						expected, expected - 1ull,
						std::memory_order_acq_rel, std::memory_order_acquire)) {
					return;
				}
			} else {
				const uint64_t desired = (expected - 1ull) + kAsyncDrainNotifierOne;
				if (_asyncCompletionState.compare_exchange_weak(
						expected, desired,
						std::memory_order_acq_rel, std::memory_order_acquire)) {
					const uint32_t obsGen = static_cast<uint32_t>((expected >> kAsyncDrainGenShift) & kAsyncDrainGenMask);
					std::lock_guard<std::mutex> lock(_asyncCompletionMutex);
					_asyncCompletionsDrained = true;
					const uint32_t backDelta = (static_cast<uint32_t>(_asyncDrainTargetEpoch) - obsGen) & kAsyncDrainGenMask;
					if (backDelta <= (_asyncDrainTargetEpoch - _asyncDrainedEpoch)) {
						const uint64_t obsEpoch = _asyncDrainTargetEpoch - uint64_t(backDelta);
						if (obsEpoch > _asyncDrainedEpoch) {
							_asyncDrainedEpoch = obsEpoch;
						}
					}
					_asyncCompletionState.fetch_sub(kAsyncDrainNotifierOne, std::memory_order_acq_rel);
					_asyncCompletionCV.notify_all();
					return;
				}
			}
		}
	}
	void waitAllQueueExecQueuesIdle();
	void waitAsyncCompletionsIdle() MVK_EXCLUDES(_asyncCompletionMutex);
	void recordCommandBufferCompletionPerf(uint64_t startTime, id<MTLCommandBuffer> mtlCB);

	/** Adds the specified host semaphore to be woken upon device loss. */
	void addSemaphore(MVKSemaphoreImpl* sem4) MVK_EXCLUDES(_sem4Lock);

	/** Removes the specified host semaphore. */
	void removeSemaphore(MVKSemaphoreImpl* sem4) MVK_EXCLUDES(_sem4Lock);

	/**
	 * Returns how many host semaphores are currently registered for device-loss wakeup.
	 *
	 * Read-only, and the ONLY observable that separates a balanced fence-sitter teardown from a
	 * leaked stack-blocker pointer: removeSemaphore() is mvkRemoveFirstOccurance(), a silent
	 * no-op on an absent entry, so an unbalanced teardown changes this COUNT and nothing else.
	 * Fence-wait diagnostics; emitted as the SITTERS record by mvkWaitForFences() under
	 * MVK_SYNC_TEST_OBS_SITTERS.
	 */
	size_t getAwaitingSemaphoreCount() MVK_EXCLUDES(_sem4Lock);

	/** Adds the specified timeline semaphore to be woken at the specified value upon device loss. */
	void addTimelineSemaphore(MVKTimelineSemaphore* sem4, uint64_t value) MVK_EXCLUDES(_sem4Lock);

	/** Removes the specified timeline semaphore. */
	void removeTimelineSemaphore(MVKTimelineSemaphore* sem4, uint64_t value) MVK_EXCLUDES(_sem4Lock);

	/** Applies the specified global memory barrier to all resource issued by this device. */
	void applyMemoryBarrier(MVKPipelineBarrier& barrier,
							MVKCommandEncoder* cmdEncoder,
							MVKCommandUse cmdUse);

	/** Invalidates the memory regions. */
	VkResult invalidateMappedMemoryRanges(uint32_t memRangeCount, const VkMappedMemoryRange* pMemRanges);

	/** Returns the number of Metal render passes needed to render all views. */
	uint32_t getMultiviewMetalPassCount(uint32_t viewMask) const;

	/** Returns the first view to be rendered in the given multiview pass. */
	uint32_t getFirstViewIndexInMetalPass(uint32_t viewMask, uint32_t passIdx) const;

	/** Returns the number of views to be rendered in the given multiview pass. */
	uint32_t getViewCountInMetalPass(uint32_t viewMask, uint32_t passIdx) const;

	/** Populates the specified statistics structure from the current activity performance statistics. */
	void getPerformanceStatistics(MVKPerformanceStatistics* pPerf);

	/** Log all performance statistics. */
	void logPerformanceSummary();

	/** Tracks or untracks a buffer address in the registry to be visible to getBufferAtAddress. */
	void trackBufferAddress(MVKBuffer* mvkBuff, bool track);

	/** Removes all address-map entries backed by `mtlBuff`. */
	void untrackAddressMapBackingBuffer(id<MTLBuffer> mtlBuff);

	/** Removes all address-map entries backed by `mtlHeap` and purges any fallback texel views. */
	void untrackAndPurgeAddressMapBackingHeap(id<MTLHeap> mtlHeap)
		MVK_EXCLUDES(_descriptorBufferState->texelViewLock);

	/** Returns the maximum remaining byte count across all tracked buffers covering `address` (for VK_WHOLE_SIZE). */
	uint64_t resolveDescriptorBufferRemainingSize(uint64_t address) const;

	/** Returns the buffer containing the provided device address, or nullptr if there is none. */
	MVKBuffer* getBufferAtAddress(uint64_t address);

	/**
	 * Resolves a buffer device address to its containing Metal buffer and the
	 * corresponding offset within it. The result is falsey if unresolvable.
	 */
	MVKResolvedBufferRegion resolveBufferDeviceAddress(uint64_t address);

	/**
	 * Writes the two UUIDs a serialized acceleration structure carries — driver UUID then
	 * acceleration-structure compatibility UUID — into pUUIDs, which is 2 * VK_UUID_SIZE bytes.
	 * The same one source each as getAccelerationStructureCompatibility(), so what the serializer
	 * writes is what that query compares.
	 */
	void getSerializedAccelerationStructureUUIDs(uint8_t* pUUIDs);


#pragma mark Metal

	/**
	 * Returns an autoreleased compile options object to be used when compiling MSL shaders.
	 * The fpFastMathFlags parameter indicates flags from spv::FPFastMathModeMask that specify the fast
	 * math optimizations that are permitted. The preserveInvariance parameter indicates that the shader
	 * requires the position output invariance across invocations (typically for the position output).
	 */
	MTLCompileOptions* getMTLCompileOptions(uint32_t fpFastMathFlags = ~0, bool preserveInvariance = false);

	/**
	 * Returns the ray tracing scheduler kernel function shared by all ray tracing pipelines
	 * on this device, compiling and caching it on first use. Returns nil and sets *pError
	 * (autoreleased) if compilation fails. Defined in MVKPipeline.mm beside the kernel source.
	 */
	/** MoltenVK: the per-pipeline scheduler kernel. `software` selects the software-traversal
	 *  VARIANT, whose spvDispatchContext carries two extra fields. The two layouts are
	 *  cached separately and the hardware one is byte-identical to what shipped before  —
	 *  measured, because emitting those fields unconditionally cost the plain visible-function
	 *  path +74%%. */
	id<MTLFunction> getRTSchedulerMTLFunction(NSError** pError, bool software = false, bool raygenTelemetry = false);

	/**
	 * Returns the stateless indirect-dispatch convert kernel PSO for vkCmdTraceRaysIndirectKHR,
	 * creating and caching it on first use. Device-shared: unlike the keyed blit/clear pipelines,
	 * nothing about it varies per command pool. The owner receives any creation error.
	 */
	id<MTLComputePipelineState> getCmdTraceRaysConvertDispatchMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getRTPatchHitSBTHandlesMTLComputePipelineState(bool indirect2);
	id<MTLComputePipelineState> getRTCompactHitSBTIFBMTLComputePipelineState(bool indirect2);

	/** As above, for the acceleration-structure instance-buffer convert kernel PSO. */
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** As above, for the acceleration-structure AABB conditioning (compact + inflate) kernel PSO. */
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	/** As above, for the inline-AS-header copy and compacted-size floor kernels. */
	id<MTLComputePipelineState> getCmdCopyAccelerationStructureHeaderMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdSerializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdDeserializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);
	id<MTLComputePipelineState> getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner);

	/** Returns the Metal vertex buffer index to use for the specified vertex attribute binding number.  */
	uint32_t getMetalBufferIndexForVertexAttributeBinding(uint32_t binding);

	/** Returns the memory alignment required for the format when used in a texel buffer. */
	VkDeviceSize getVkFormatTexelBufferAlignment(VkFormat format, MVKBaseObject* mvkObj);

	/** Fetches a visibility buffer from the shared pool. */
	MVKVisibilityBuffer getVisibilityBuffer();

	/** Returns a visibility buffer to the shared pool. */
	void returnVisibilityBuffer(MVKVisibilityBuffer&& buffer);

	/** Returns the GPU sample counter used for timestamps. */
	id<MTLCounterSet> getTimestampMTLCounterSet() { return _physicalDevice->_timestampMTLCounterSet; }

    /** Returns the memory type index corresponding to the specified Metal memory storage mode. */
    uint32_t getVulkanMemoryTypeIndex(MTLStorageMode mtlStorageMode);

	/** Returns a default MTLSamplerState to populate empty array element descriptors. */
	id<MTLSamplerState> getDefaultMTLSamplerState();

	/**
	 * Returns a MTLBuffer of length one that can be used as a dummy to
	 * create a no-op BLIT encoder based on filling this single-byte buffer.
	 */
	id<MTLBuffer> getDummyBlitMTLBuffer();

	/**
	 * MoltenVK : a zero-filled MTLBuffer to stand in for a NULL vertex-buffer binding.
	 *
	 * Vulkan: "If a vertex input attribute is bound to a vertex input binding that is
	 * VK_NULL_HANDLE, the values taken from memory are considered to be zero"
	 * (chapters/fxvertex.adoc:811).  Nothing in the emitted MSL can reach that fetch — Metal's
	 * MTLVertexDescriptor performs it before the shader runs — so the only mechanism available is
	 * what is BOUND, and it is exact here for a MEASURED reason:
	 *
	 *   * an index whose fetch lands inside this buffer reads its zeros, and
	 *   * an index whose fetch lands past it reads ZERO as well — tests,
	 *     arm V: a vertex fetch past the end of a heap-placed vertex buffer with a LIVE neighbour
	 *     returned 0x00000000 in all four components for every past-the-end vertex, on both the
	 *     arm64 and the x86_64 slice.  An Apple GPU bounds-checks vertex fetch.
	 *
	 * So every index reads zero regardless of stride, offset or draw size, and the buffer's own
	 * length is not load-bearing.  It is small on purpose.
	 */
	id<MTLBuffer> getNullVertexMTLBuffer();

	/**
	 * Returns whether MTLCommandBuffers can be prefilled.
	 *
	 * This depends both on whether the app config has requested prefilling, and whether doing so will
	 * interfere with other requested features, such as updating resource descriptors after bindings.
	 */
	bool shouldPrefillMTLCommandBuffers();

	/**
	 * Checks if automatic GPU capture is supported, and is enabled for the specified auto
	 * capture scope, and if so, starts capturing from the specified Metal capture object.
	 * The capture will be made either to Xcode, or to a file if one has been configured.
	 *
	 * The mtlCaptureObject must be one of:
	 *   - MTLDevice for scope MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_DEVICE
	 *   - MTLCommandQueue for scopes MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_FRAME
	 *       and MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND.
	 */
	void startAutoGPUCapture(MVKConfigAutoGPUCaptureScope autoGPUCaptureScope, id mtlCaptureObject);

	/**
	 * Checks if automatic GPU capture is enabled for the specified
	 * auto capture scope, and if so, stops capturing.
	 */
	void stopAutoGPUCapture(MVKConfigAutoGPUCaptureScope autoGPUCaptureScope);

	/** Returns whether this instance is currently automatically capturing a GPU trace. */
	bool isCurrentlyAutoGPUCapturing() { return _isCurrentlyAutoGPUCapturing; }

	/** Returns the Metal objects underpinning the Vulkan objects indicated in the pNext chain of pMetalObjectsInfo. */
	void getMetalObjects(VkExportMetalObjectsInfoEXT* pMetalObjectsInfo);

	void* getResourceIdFromHandle(const VkMemoryGetMetalHandleInfoEXT* pGetMetalHandleInfo) const;
	VkResult getMemoryMetalHandle(const VkMemoryGetMetalHandleInfoEXT* pGetMetalHandleInfo, void** pHandle);
	VkResult getMemoryMetalHandleProperties(VkExternalMemoryHandleTypeFlagBits handleType,
											const void* handle,
											VkMemoryMetalHandlePropertiesEXT* pMemoryMetalHandleProperties);

	/**
	 * MoltenVK: device address of the 64-bit-atomics emulation lock table
	 * (MVK_CONFIG_EMULATE_INT64_ATOMICS; internal architecture).
	 * 0 when emulation is off. The buffer is created at device creation, zero-filled,
	 * and lives in the device residency set, so shaders reach it by raw GPU address
	 * with no per-encoder useResource.
	 */
	uint64_t getAtomic64LockTableAddress() { return _atomic64LockTableBuffer ? _atomic64LockTableBuffer.gpuAddress : 0; }

	/**
	 * MoltenVK : device-resident 128B shared zero buffer bound at the
	 * RobustZero implicit buffer slot for branchless device SSBO robustBufferAccess loads <= 128B.
	 */
	id<MTLBuffer> getRobustZeroMTLBuffer() const { return _robustZeroMTLBuffer; }

	/**
	 * MoltenVK (internal architecture): the device's NULL ACCELERATION-STRUCTURE
	 * RANGE — the GPU address every null acceleration-structure descriptor holds, and the buffer
	 * the argument-buffers-off bind op binds in its place.
	 *
	 * A descriptor slot holds the structure's Vulkan device address, and every trace and ray
	 * query derives the Metal structure with ONE UNCONDITIONAL load of the header word behind it:
	 * no shader handles null, because any null handling in front of a hardware trace measured
	 * ~1.75x slower. So a VK_NULL_HANDLE descriptor — and
	 * an unwritten slot, which is pre-filled at set allocation — holds THIS address instead of
	 * 0: a zero-filled, header-shaped range whose resource-ID word is 0, i.e. Metal's null
	 * structure, which every intersector and ray query reports as a miss.
	 *
	 * Created EAGERLY at device creation when VK_KHR_acceleration_structure is enabled, resident
	 * for the device's life, and never moved — so the descriptor-write path reads two plain
	 * members, with no lock and no lazy allocation behind them. Both are 0 / nil on a device that
	 * did not enable the extension (it has no acceleration-structure descriptors to write).
	 */
	uint64_t getNullAccelerationStructureAddress() const { return _nullASRangeAddress; }
	id<MTLBuffer> getNullAccelerationStructureMTLBuffer() const { return _nullASRangeMTLBuffer; }

	/**
	 * TEST ONLY — MVK_AS_TEST_NULL_RANGE_ALIAS_FIRST=1 (see MVKCmdAccelerationStructure.mm): points
	 * the null range's resource-ID word at the first top-level structure built, so a "null"
	 * descriptor HITS and the null-descriptor gates fail BY VALUE. First caller wins; a no-op
	 * without the null range. The fault-injection check never fault the GPU, which a knob writing address 0 into
	 * the slot would.
	 */
#if MVK_ENABLE_TEST_KNOBS
	void aliasNullAccelerationStructureRangeForTest(uint64_t mtlResourceID);
#else
	inline void aliasNullAccelerationStructureRangeForTest(uint64_t) {}
#endif

	/**
	 * MoltenVK : the device-owned emergency temp-buffer region for one allocator role,
	 * or nil. Nil is a NORMAL answer, not an error: MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION refuses
	 * the allocation on purpose, and MVK_EMERGENCY_REGION_TEST_PER_POOL suppresses the
	 * device-owned set entirely so each allocator allocates its own (single-binary
	 * diagnostic toggle). Every caller must therefore nil-test the result
	 * and fall back to the report-then-refuse path, which is exactly what
	 * MVKMTLBufferAllocator's constructor does.
	 */
	id<MTLBuffer> getEmergencyMTLBuffer(uint32_t role) {
		return role < kMVKEmergencyRegionRoleCount ? _emergencyMTLBuffers[role] : nil;
	}

	/** MoltenVK : max(kMVKEmergencyRegionLength, mtlBufferAlignment), or 0 if none was created. */
	NSUInteger getEmergencyRegionLength() { return _emergencyRegionLength; }

	/**
	 * MoltenVK: cardinality-limited (once per device per flavor) warnings when a
	 * pipeline stage actually lowers 64-bit atomics through the emulated lock table.
	 * Visible at MVK_CONFIG_LOG_LEVEL >= warning; censuses run at level 1 (errors)
	 * and stay silent.
	 */
	void warnAtomic64EmulationUse(bool minMaxOnly) {
		if (!_atomic64EmulationWarned.exchange(true, std::memory_order_relaxed)) {
			reportWarning(VK_SUCCESS,
						  "This workload uses EMULATED 64-bit buffer atomics (MVK_CONFIG_EMULATE_INT64_ATOMICS "
						  "lock-table path) — orders of magnitude slower than native atomics under same-address "
						  "contention. Reported once per device.");
		}
		if (minMaxOnly && _physicalDevice->_gpuCapabilities.supportsApple9 &&
			!_atomic64MinMaxOnlyWarned.exchange(true, std::memory_order_relaxed)) {
			reportWarning(VK_SUCCESS,
						  "A shader routed through the emulated 64-bit-atomics path uses ONLY unused-result "
						  "unsigned min/max — disabling shaderBufferInt64Atomics or setting "
						  "MVK_CONFIG_EMULATE_INT64_ATOMICS=0 restores native Apple9 void uint64_t "
						  "atomicMin/atomicMax without the lock table. Reported once per device.");
		}
	}

	/** Once-per-device developer logs for active software emulations, fallbacks, and dropped states. */
	void warnSamplerReductionEmulationUse(uint32_t mode);
	void noteSamplerLodBiasEmulated(float bias);
	void warnSamplerLodBiasDropped(float bias);
	void warnSparseBindingEmulationUse();
	void warnUntrackedBufferHeapFallback();
	void warnForcedDepthBoundsSkipped(float minBound, float maxBound);
	void noteRayTracingPipelineCreated(MVKRTSWTraversalReason swReason, bool dualPassHW);

	/**
	 * MVK_RESIDENCY_TEST_OBS=1 emits one `RSTAT` line per flushResidencySet() call that gets past
	 * the no-residency-set early return. The barrier stats idiom
	 * (the corresponding implementation): stderr rather than the MVK log, so it survives
	 * MVK_CONFIG_LOG_LEVEL=1 and lands in a runtime log.
	 *
	 * ⚠ THE RECORD IS THE (dirty, commit) PAIR, NOT A COMMIT COUNT, and the diagnostic contract's own
	 * numeric oracle ("K updates across J submissions asserts commits == J") is wrong because of
	 * it: the flush commits only when the dirty flag is set, so a submission with no intervening
	 * mutation legitimately commits nothing. A gate written on the submission count would fail
	 * green builds. The pair is what the batching actually promises.
	 *
	 * ⚠ Do not name the dirty flag's identifier in these comments. the residency policy invariant
	 * reconciles every LINE of this file that mentions it against the tokens it found inside
	 * makeResident / removeResidency / flushResidencySet, and an unaccounted-for prose mention
	 * reads to it as a fourth writer.
	 */
	static bool mvkResidencyTestObsEnabled() {
#if MVK_ENABLE_TEST_KNOBS
		static const bool on = [] {
			const char* s = getenv("MVK_RESIDENCY_TEST_OBS");
			return mvkTestKnobOn(s);
		}();
		return on;
#else
		return false;
#endif
	}

	/**
	 * Forces flushResidencySet() to commit on EVERY command-buffer retrieval, ignoring the dirty
	 * flag — the diagnostic for the half of the batching that is observable at runtime.
	 */
	static bool mvkResidencyTestNoDirtyCheck() {
#if MVK_ENABLE_TEST_KNOBS
		static const bool on = [] {
			const char* s = getenv("MVK_RESIDENCY_TEST_NO_DIRTY_CHECK");
			return mvkTestKnobOn(s);
		}();
		return on;
#else
		return false;
#endif
	}

	/**
	 * Makes MVKDevice::initQueues() skip creating `_residencySet` while leaving Metal argument
	 * buffers ON, so `hasResidencySet()` answers false and MVKPipelineLayout::populateBindOperations
	 * emits its `useResource` ops instead.
	 */
	static bool mvkResidencyTestNoSet() {
#if MVK_ENABLE_TEST_KNOBS
		static const bool on = [] {
			const char* s = getenv("MVK_RESIDENCY_TEST_NO_SET");
			return mvkTestKnobOn(s);
		}();
		return on;
#else
		return false;
#endif
	}

	/**
	 * Reserves the next RSTAT sequence number, or 0 when the record is not wanted. Called with
	 * the residency lock HELD, so the numbering follows commit order even though the record is
	 * printed after the unlock.
	 */
	static uint64_t mvkResidencyTestObsSeq() {
#if MVK_ENABLE_TEST_KNOBS
		if ( !mvkResidencyTestObsEnabled() ) { return 0; }
		static std::atomic<uint64_t> seq{0};
		return seq.fetch_add(1, std::memory_order_relaxed) + 1;
#else
		return 0;
#endif
	}

	/**
	 * Emits one RSTAT record, numbered by mvkResidencyTestObsSeq().
	 *
	 * ⚠ CALL THIS WITH THE RESIDENCY LOCK RELEASED. It writes to stderr, which blocks for as long
	 * as the reader takes; os_unfair_lock is NOT reentrant and has no timeout, so holding it
	 * across the write parks every makeResident/removeResidency caller behind a pipe — and risks
	 * priority inversion even when the pipe drains. The two sibling emitters added alongside this
	 * one (SITTERS in MVKSync.mm, PCSTAT in MVKPipeline.mm) already emit outside any lock.
	 * Keep this separation intact.
	 */
	static void mvkResidencyTestObs(uint64_t seqNum, bool wasDirty, bool didCommit) {
		fprintf(stderr, "RSTAT flush=%llu dirty=%d commit=%d\n",
				(unsigned long long)seqNum, wasDirty ? 1 : 0, didCommit ? 1 : 0);
	}

#if !MVK_XCODE_16
	void makeResident(id allocation) MVK_EXCLUDES(_residencyCap) {}
#else
	void makeResident(id<MTLAllocation> allocation) MVK_EXCLUDES(_residencyCap) {
		os_unfair_lock_lock(&_residencyLock);
		_residencyCap.acquire();
		[_residencySet addAllocation: allocation];
		_residencyDirty.store(true, std::memory_order_release);
		_residencyCap.release();
		os_unfair_lock_unlock(&_residencyLock);
	}
#endif

#if !MVK_XCODE_16
	void removeResidency(id allocation) MVK_EXCLUDES(_residencyCap) {}
	void releaseResidencyAllocation(id allocation) { [allocation release]; }
#else
	void removeResidency(id<MTLAllocation> allocation) MVK_EXCLUDES(_residencyCap) {
		os_unfair_lock_lock(&_residencyLock);
		_residencyCap.acquire();
		[_residencySet removeAllocation: allocation];
		_residencyDirty.store(true, std::memory_order_release);
		_residencyCap.release();
		os_unfair_lock_unlock(&_residencyLock);
	}
	void releaseResidencyAllocation(id<MTLAllocation> allocation) MVK_EXCLUDES(_retainedResidencyLock);
#endif
	void reapDeferredResidencyAllocations() MVK_EXCLUDES(_retainedResidencyLock);
	void drainAllDeferredResidencyAllocations() MVK_EXCLUDES(_retainedResidencyLock);
	inline bool hasPendingRetainedResidency() const { return _pendingRetainedResidencyCount.load(std::memory_order_seq_cst) != 0; }

	/**
	 * Commits pending residency set mutations, if any. Additions and removals are
	 * batched, and committed once per Metal command buffer retrieval (and on host
	 * signal wakeups in MVKSync.mm), because each commit is expensive, and resources
	 * only need to be resident by the time a command buffer that references them
	 * indirectly executes on the GPU.
	 */
	void flushResidencySet() MVK_EXCLUDES(_residencyCap) {
#if MVK_XCODE_16
		if ( !_residencySet ) { return; }
		if ( __builtin_expect(!_residencyDirty.load(std::memory_order_acquire) && !isResidencyForceSlowFlush(), 1) ) {
			return;
		}
		os_unfair_lock_lock(&_residencyLock);
		_residencyCap.acquire();
		bool wasDirty = _residencyDirty.load(std::memory_order_relaxed);
		bool willCommit = wasDirty || mvkResidencyTestNoDirtyCheck();
		if (willCommit) {
			[_residencySet commit];
			_residencyDirty.store(false, std::memory_order_release);
		}
		uint64_t obsSeq = mvkResidencyTestObsSeq();
		_residencyCap.release();
		os_unfair_lock_unlock(&_residencyLock);

		// ⚠ OUTSIDE THE LOCK, ON PURPOSE. The record's stderr write can block on its
		// reader; the sequence number above was taken under the lock so the ordering survives.
		if (obsSeq) { mvkResidencyTestObs(obsSeq, wasDirty, willCommit); }
#endif
	}

	void addResidencySet(id<MTLCommandQueue> queue) {
#if MVK_XCODE_16
		if (_residencySet) [queue addResidencySet:_residencySet];
#endif
	}

	void removeResidencySet(id<MTLCommandQueue> queue) {
#if MVK_XCODE_16
		if (_residencySet) [queue removeResidencySet:_residencySet];
#endif
	}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	void addResidencySet(id<MTL4CommandQueue> queue) {
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			if (_residencySet && queue) [queue addResidencySet:_residencySet];
		}
	}

	void removeResidencySet(id<MTL4CommandQueue> queue) {
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			if (_residencySet && queue) [queue removeResidencySet:_residencySet];
		}
	}
#endif

	/** MoltenVK (MetalFX): lazily constructs and returns the per-device MetalFX upscale manager. */
	MVKMetalFXManager* getMetalFXManager() MVK_EXCLUDES(_metalFXInitLock);
	MVKMetalFXManager* getMetalFXManagerIfExists() const { return _metalFXManager.load(std::memory_order_acquire); }
	void noteConfirmedMetalFXSentinel() { _confirmedMetalFXSentinels.fetch_add(1u, std::memory_order_release); }
	void releaseConfirmedMetalFXSentinel() { _confirmedMetalFXSentinels.fetch_sub(1u, std::memory_order_acq_rel); }
	bool hasConfirmedMetalFXSentinel() const { return _confirmedMetalFXSentinels.load(std::memory_order_acquire) != 0u; }

	bool hasResidencySet() const {
#if MVK_XCODE_16
		return _residencySet != nil;
#else
		return false;
#endif
	}

#if MVK_ENABLE_TEST_KNOBS
	bool isResidencyForceSlowFlush() const {
#if MVK_XCODE_16
		return _residencyForceSlowFlush;
#else
		return false;
#endif
	}
	bool shouldSkipHostSignalFlush() const { return _residencySkipHostSignalFlush; }
	bool shouldSkipPreCommitFlush() const { return _residencySkipPreCommitFlush; }
#else
	constexpr bool isResidencyForceSlowFlush() const { return false; }
	constexpr bool shouldSkipHostSignalFlush() const { return false; }
	constexpr bool shouldSkipPreCommitFlush() const { return false; }
#endif

	/**
	 * True when the residency set exists AND Metal argument buffers are in use — the one
	 * combination in which a descriptor's resource reaches the GPU through no Metal bind call,
	 * so a bound-but-unused (partially bound) resource needs neither a Metal retain on the
	 * command buffer nor live tracking. Since the set can also exist with argument buffers
	 * OFF (created for ray tracing, MVKDevice::initQueues); there it makes the raw-address
	 * consumers resident but says nothing about `setBuffer:` / `setTexture:` binds, which keep
	 * their retain and live-tracking rules. The two consumers that used to spell this
	 * `!hasResidencySet()` (MVKQueue.mm needsRetain, initConfiguration's live tracking) read this.
	 */
	bool residencySetCoversDirectBinds() {
		return hasResidencySet() && _physicalDevice->_isUsingMetalArgumentBuffers;
	}

	/**
	 * True when the encoder orders work with the per-stage MTLFence matrix (barrierWait /
	 * barrierUpdate / syncFences) rather than relying on Metal's automatic hazard tracking.
	 * That tracking sees only resources named by a Metal bind call, so the fence matrix exists
	 * for the two consumers that reach resources some other way — and it is keyed on the
	 * residency set because the set is created for exactly those two:
	 *   - argument buffers: a resource reached through an argument buffer by GPU address;
	 *  ray tracing : a bottom-level structure a TLAS build references by RESOURCE ID
	 *     from an instance descriptor buffer, in EVERY argument-buffer mode. Measured: 64 BLAS builds, the TLAS build and a ray query recorded in one command
	 *     buffer with the app's AS_BUILD -> ALL_COMMANDS barriers between them, no fences —
	 *     the last-built instance misses (63/64) with argument buffers off, and with them on
	 *     under MVK_RESIDENCY_TEST_NO_SET=1; ten iterations miss 9-10 of 10. With the fences
	 *  the same run reads 64/64, 0 of 10 (acceleration-structure residency ordering).
	 * Before every site spelled this `isUsingMetalArgumentBuffers && hasResidencySet`,
	 * which was the same predicate while the set existed only under argument buffers; now the
	 * set — and with it the fences — also exists for a device that enabled
	 * VK_KHR_acceleration_structure (initQueues), so the conjunct is gone and the set alone
	 * decides. MVK_RESIDENCY_TEST_NO_SET=1 removes both together, which is the gate's fault-injection check.
	 */
	bool barriersUseFences() {
		return hasResidencySet();
	}

	/** Returns true when internal DEVICE_LOCAL Metal resources use MTLHazardTrackingModeUntracked. */
	bool shouldUseUntrackedMetalResources() const { return _useUntrackedMetalResources; }
	bool computeShouldUseUntrackedMetalResources();

	/**
	 * MoltenVK : whether the compute encoders that carry APP dispatches (kMVKCommandUseDispatch:
	 * vkCmdDispatch*, vkCmdTraceRays*) open as MTLDispatchTypeConcurrent. Three conjuncts:
	 *   - MVKConfiguration::concurrentComputeDispatch (MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH, default ON; its doc in
	 *     MVKEnvironment.h carries the why and the risk), read once, at device creation;
	 *   - the Metal device supports MTLGPUFamilyApple1 — read from Metal, never from the reported Vulkan identity,
	 *     which an environment may override (upstream's concurrent compute, PR #2431, broke compute on AMD RX 6000 and was
	 *     reverted, so AMD and Intel never get it);
	 *   - barriersUseFences(): only with the fence matrix does vkCmdPipelineBarrier order compute at all (an encoder
	 *     split plus fences, or the consolidated in-encoder memoryBarrierWithScope:).
	 * Every MoltenVK-internal compute use stays serial whatever this answers.
	 */
	bool concurrentAppCompute() { return _concurrentAppComputeArmed && barriersUseFences(); }

	/**
	 * MoltenVK : whether independent internal helper compute encoders
	 * (AS-convert and multi-draw IndirectCountPrep)
	 * open MTLDispatchTypeConcurrent. Same Apple-GPU + fence-matrix safety predicate as
	 * concurrentAppCompute(), without gating on the app-compute knob.
	 */
	bool concurrentInternalCompute() { return _isAppleGPU && barriersUseFences(); }

	/** MoltenVK : ONE MVKLogInfo line per device, at the first concurrent app compute encoder it OPENS. */
	void noteConcurrentComputeEncoderOpened();

	/**
	 * OBSERVATION ONLY -- it mutates nothing and is never on a submission path. Answers
	 * whether `allocation` is currently in this device's residency set:
	 *   2  this device has NO residency set at all -- the honest "not applicable". Four things
	 *      must hold for one to exist (MVK_XCODE_16, Apple6, macOS 15, and EITHER Metal argument
	 *  buffers OR an enabled VK_KHR_acceleration_structure -- dropped the argument-buffer
	 *      conjunct, see barriersUseFences() above; this list said "Metal argument buffers" flatly
	 *  previously and was stale from the moment that landed),
	 *      and when _residencySet is nil every addAllocation: above is a silent no-op.
	 *   1  the set exists and contains it.
	 *   0  the set exists and does NOT contain it.
	 * THREE values, because two would conflate "not applicable" with "lost" -- and "lost" is the
	 * one an assertion must be able to say. MTLResidencySet.h:111-129 documents
	 * containsAllocation: as including NON-COMMITTED allocations, which is what makes it usable
	 * here at all: this driver BATCHES commits (flushResidencySet above), so nothing is committed
	 * yet when the emergency regions are created inside vkCreateDevice.
	 *
	 * ⚠ It takes _residencyLock, so never call it from a path that already holds it. It is not
	 * called from one today; the two callers are mvkNewEmergencyRegion()/mvkReleaseEmergencyRegion()
	 * in MVKMTLBufferAllocation.mm, and both call it only while MVK_DEBUG_EMERGENCY_REGION_STATS
	 * is armed -- see the asymmetry note there, which is deliberate and explained.
	 */
	uint32_t residencyStateOf(id allocation) MVK_EXCLUDES(_residencyCap) {
#if MVK_XCODE_16
		if ( !_residencySet ) { return 2; }
		os_unfair_lock_lock(&_residencyLock);
		_residencyCap.acquire();
		bool has = [_residencySet containsAllocation: (id<MTLAllocation>)allocation];
		_residencyCap.release();
		os_unfair_lock_unlock(&_residencyLock);
		return has ? 1 : 0;
#else
		return 2;
#endif
	}

	/** Returns the 64-bit-atomics emulation lock-table MTLBuffer (nil when unemulated). */
	id<MTLBuffer> getAtomic64LockTableMTLBuffer() const { return _atomic64LockTableBuffer; }

#pragma mark Construction

	/** Constructs an instance on the specified physical device. */
	MVKDevice(MVKPhysicalDevice* physicalDevice, const VkDeviceCreateInfo* pCreateInfo);

	~MVKDevice() override;

    /**
     * Returns a reference to this object suitable for use as a Vulkan API handle.
     * This is the compliment of the getMVKDevice() method.
     */
    VkDevice getVkDevice() { return (VkDevice)getVkHandle(); }

    /**
     * Retrieves the MVKDevice instance referenced by the VkDevice handle.
     * This is the compliment of the getVkDevice() method.
     */
    static inline MVKDevice* getMVKDevice(VkDevice vkDevice) {
        return (MVKDevice*)getDispatchableObject(vkDevice);
    }

#pragma mark Barriers

	/** Returns true when this device uses implicit single-queue semaphore synchronization. */
	bool usesSingleQueueSemaphores() const {
		return _physicalDevice->_vkSemaphoreStyle == MVKSemaphoreStyleSingleQueue;
	}

	/** Diagnostic test hooks for queue-scoped fences and per-device barrier tests. */
#if MVK_ENABLE_TEST_KNOBS
	bool isBarrierTestGlobalFences() const { return _barrierTestGlobalFences; }
	bool isBarrierTestSyncFences() const { return _barrierTestSyncFences; }
	bool isBarrierTestFoldMeshToFragment() const { return _barrierTestFoldMeshToFragment; }
	bool isTimestampTestForceStagePassFallback() const { return _timestampTestForceStagePassFallback; }
#else
	constexpr bool isBarrierTestGlobalFences() const { return false; }
	constexpr bool isBarrierTestSyncFences() const { return false; }
	constexpr bool isBarrierTestFoldMeshToFragment() const { return false; }
	constexpr bool isTimestampTestForceStagePassFallback() const { return false; }
#endif
	bool isAtomic64LockFreeUnsafe() const { return _atomic64LockFreeUnsafe; }
	bool disableIndirectCountICB() const { return _disableIndirectCountICB; }

	/** Returns a shared global fence when global test fences are armed. */
#if MVK_ENABLE_TEST_KNOBS
	id<MTLFence> getTestGlobalFence(MVKBarrierStage stage, int index);

	/** Synchronizes persistent barrier slots via device-global test state when global test fences are armed. */
	void loadTestGlobalBarrierSlots(BarrierFenceSlots& dst);
	void storeTestGlobalBarrierSlots(const BarrierFenceSlots& src);
#else
	inline id<MTLFence> getTestGlobalFence(MVKBarrierStage, int) { return nil; }
	inline void loadTestGlobalBarrierSlots(BarrierFenceSlots&) {}
	inline void storeTestGlobalBarrierSlots(const BarrierFenceSlots&) {}
#endif

	/**
	 * The single fence chaining all encoders under MVK_CONFIG_FORCE_ENCODER_SERIALIZATION:
	 * every encoder waits it at begin and updates it at end (diagnostic; see MVKEnvironment.h).
	 */
	id<MTLFence> getEncoderSerialFence() { return _encoderSerialFence; }

#pragma mark Sampler Emulation

	/** Maximum per-device byte budget for LZFSE-compressed SPIR-V retained by lazy sampler-lowering pipelines. */
	static constexpr size_t kMVKMaxRetainedSPIRVBytes = 64ull * 1024ull * 1024ull;
	static_assert(kMVKMaxRetainedSPIRVBytes <= UINT32_MAX,
				  "Packed _retainedCompressedSPIRVBytes requires max <= 4 GiB");

	/** Minimum plausible LZFSE-compressed SPIR-V size (20B header + LZFSE frame) for strict pre-compression cap bailout. */
	static constexpr size_t kMVKMinPossibleCompressedSPIRVBytes = 32u;

	/**
	 * Maximum failed reservation size eligible to latch the near-cap hint in _retainedCompressedSPIRVBytes.
	 * Bounding latches to <= 64 KiB ensures >99.9% of the 64 MiB cap cannot be poisoned by a single
	 * large-shader failure while still latching saturated small-shader workloads for 1-pass eager lookup.
	 */
	static constexpr size_t kMVKNearCapLatchMaxBytes = 64u * 1024u;

	/** Returns the per-device retained compressed SPIR-V byte cap. */
	static constexpr size_t getMaxRetainedSPIRVBytes() { return kMVKMaxRetainedSPIRVBytes; }

	/** Returns whether this device tracks per-sampler emulation records. */
	bool usesSamplerRecords() const { return _usesSamplerRecords; }

	/** Returns whether this logical device lowers sampler min/max reduction in shaders. */
	bool usesSamplerReductionLowering() const { return _usesSamplerReduction; }

	/** Returns whether this logical device lowers sampler mipLodBias in shaders. */
	bool usesSamplerLodBiasLowering() const { return _usesSamplerLodBias; }

	/** Returns the bitmask of MVKSamplerLoweringBits for samplers created on this device. */
	uint8_t getCreatedSamplerLoweringMask() const { return _createdSamplerLoweringMask.load(std::memory_order_acquire); }

	/** Returns whether any MVKSampler requiring lod-bias lowering has been created on this device. */
	bool hasCreatedLodBiasSampler() const { return (getCreatedSamplerLoweringMask() & kMVKSamplerLowerLodBias) != 0; }

	/** Returns whether any MVKSampler requiring reduction lowering has been created on this device. */
	bool hasCreatedReductionSampler() const { return (getCreatedSamplerLoweringMask() & kMVKSamplerLowerReduction) != 0; }

	/** Returns whether any MVKSampler with a non-zero emulation record has been created on this device. */
	bool hasCreatedNonZeroSamplerRecord() const { return getCreatedSamplerLoweringMask() != 0; }

	/** Latches the supplied MVKSamplerLoweringBits mask onto this device. */
	void noteSamplerLoweringCreated(uint8_t mask) {
		if (mask != 0 && (_createdSamplerLoweringMask.load(std::memory_order_relaxed) & mask) != mask) {
			_createdSamplerLoweringMask.fetch_or(mask, std::memory_order_release);
		}
	}

	/** Allocates a monotonically increasing revision stamp for descriptor set sampler records. */
	uint64_t nextSamplerRecordRevision() { return _nextSamplerRecordRevision.fetch_add(1, std::memory_order_relaxed); }

	/** Allocates a monotonically increasing ID for pipeline layouts with sampler-record bindings. */
	uint64_t nextPipelineLayoutSamplerID() { return _nextPipelineLayoutSamplerID.fetch_add(1, std::memory_order_relaxed); }

	/** Records that a mutable dynamic sampler binding `dynamicOrdinal` on DSL `dslSamplerHash` was written with non-zero mipLodBias. */
	void noteObservedLodBiasBinding(uint64_t dslSamplerHash, uint64_t bitMask);

	/** Returns the bitmask of mutable dynamic sampler ordinals on DSL `dslSamplerHash` observed with non-zero mipLodBias on this device. */
	uint64_t getObservedLodBiasMask(uint64_t dslSamplerHash) const;

	/** Records that a mutable dynamic sampler binding `dynamicOrdinal` on DSL `dslSamplerHash` was written with MIN/MAX reduction mode. */
	void noteObservedReductionBinding(uint64_t dslSamplerHash, uint64_t bitMask);

	/** Returns the bitmask of mutable dynamic sampler ordinals on DSL `dslSamplerHash` observed with MIN/MAX reduction on this device. */
	uint64_t getObservedReductionMask(uint64_t dslSamplerHash) const;

	/** Returns whether descriptor pools and sets may allocate cold side records (sampler emulation, Metal 3 residency-set IOSurface tracking, deferred swapchain views, or GS copy-taint fallback). */
	constexpr bool usesDescriptorSetColdRecords() const { return true; }

	/** Returns whether any swapchain image has ever been created on this device. */
	bool hasAnySwapchainImage() const { return _hasAnySwapchainImage.load(std::memory_order_acquire); }

	/** Marks that at least one swapchain image has been created on this device. */
	void markHasAnySwapchainImage() {
		if (!_hasAnySwapchainImage.load(std::memory_order_relaxed)) {
			_hasAnySwapchainImage.store(true, std::memory_order_release);
		}
	}

	/** Returns whether any GS-direct-bind descriptor set on this device has been tainted by a cross-stage copy from a !GS set. */
	bool hasAnyGSCopyTaintedSet() const { return _hasAnyGSCopyTaintedSet.load(std::memory_order_acquire); }

	/** Marks that at least one GS-direct-bind descriptor set on this device is copy-tainted and requires argbuf fallback. */
	void noteGSCopyTaintedSet() { _hasAnyGSCopyTaintedSet.store(true, std::memory_order_release); }

	/** Atomically reserves bytes against the per-device retained SPIR-V cap, returning false if the cap would be exceeded. */
	bool tryReserveRetainedSPIRVBytes(size_t bytes);

	/** Refunds bytes previously reserved via tryReserveRetainedSPIRVBytes(). */
	void releaseRetainedSPIRVBytes(size_t bytes);

	/** Acquires a recycled draw ICB from the bounded device-level shared pool (L2), or nil on miss. */
	id<MTLIndirectCommandBuffer> acquirePooledDrawICB(bool isMesh, uint32_t bucket, bool& outContended) MVK_EXCLUDES(_drawICBPoolLock);

	/** Returns a draw ICB to the device-level shared pool (L2). Caller must release on false return. */
	bool returnPooledDrawICB(bool isMesh, uint32_t bucket, id<MTLIndirectCommandBuffer> icb) MVK_EXCLUDES(_drawICBPoolLock);

	/** Releases all unused draw ICBs held in the device-level shared pool (L2). */
	void releaseFreeDrawICBs() MVK_EXCLUDES(_drawICBPoolLock);

	/** Returns the current retained compressed SPIR-V byte count on this device. */
	size_t getRetainedSPIRVBytes() const {
		return static_cast<size_t>(_retainedCompressedSPIRVBytes.load(std::memory_order_relaxed) & 0xFFFFFFFFull);
	}

	/**
	 * Strict pre-compression cap bailout check (0% false positives on compressible shaders):
	 * returns true only when remaining headroom is below kMVKMinPossibleCompressedSPIRVBytes (32 B).
	 */
	bool isRetainedSPIRVCapExhausted() const {
		const size_t cur = getRetainedSPIRVBytes();
		return cur >= getMaxRetainedSPIRVBytes() ||
		       (getMaxRetainedSPIRVBytes() - cur) < kMVKMinPossibleCompressedSPIRVBytes;
	}

	/**
	 * Heuristic 0-compression cap check used ONLY by FAIL_ON_PIPELINE_COMPILE_REQUIRED warm lookup
	 * to pick the eager lowered key in 1 pass when the device is saturated near the 64 MiB cap
	 * (after a <= 64 KiB reservation failed at the current fill level) and the module's uncompressed
	 * SPIR-V exceeds remaining headroom.
	 */
	bool isRetainedSPIRVCapLikelyExhaustedForFailOnCompile(size_t uncompressedBytes) const {
		const uint64_t raw = _retainedCompressedSPIRVBytes.load(std::memory_order_relaxed);
		const size_t cur = static_cast<size_t>(raw & 0xFFFFFFFFull);
		if (cur >= getMaxRetainedSPIRVBytes()) { return true; }
		const size_t rem = getMaxRetainedSPIRVBytes() - cur;
		if (rem < kMVKMinPossibleCompressedSPIRVBytes) { return true; }
		const size_t failBytes = static_cast<size_t>(raw >> 32);
		return failBytes > 0 && rem < failBytes && uncompressedBytes > rem;
	}

	/** Registers a descriptor pool's set array address range for cold sampler-record arena lookup. */
	void registerDescriptorPool(const void* setBegin, const void* setEnd, MVKDescriptorPool* pool);

	/** Unregisters a descriptor pool upon destruction. */
	void unregisterDescriptorPool(MVKDescriptorPool* pool);

	/** Resolves the owning MVKDescriptorPool for a descriptor set on the cold first non-zero sampler write. */
	MVKDescriptorPool* findDescriptorPool(const MVKDescriptorSet* set);

	/** Returns the lazy shared-event listener used to bridge MTL4CommandQueue sparse bind completions to Vulkan fences/semaphores. */
	MTLSharedEventListener* getSparseSharedEventListener() MVK_EXCLUDES(_sparseLock);

	/** Registers a live Metal 4 placement-sparse aliased resource on this device. */
	void registerSparseAliasedResource() {
		_sparseAliasedResourceCount.fetch_add(1, std::memory_order_release);
	}

	/** Unregisters a Metal 4 placement-sparse aliased resource on this device. */
	void unregisterSparseAliasedResource() {
		if (!mvkSparseTestLatchAliasCount()) {
			uint32_t prev = _sparseAliasedResourceCount.fetch_sub(1, std::memory_order_acq_rel);
			assert(prev > 0 && "MVKDevice::_sparseAliasedResourceCount underflow");
			(void)prev;
		}
	}

	/** Returns the number of currently live placement-sparse aliased resources on this device. */
	uint32_t getSparseAliasedResourceCount() const { return _sparseAliasedResourceCount.load(std::memory_order_acquire); }

	/** Returns whether any placement-sparse aliased resource is currently live on this device. */
	bool hasSparseAliasedResources() const { return getSparseAliasedResourceCount() > 0; }

	/** Records an update to Metal 4 sparse resource-state mappings so downstream consumer encoders issue an explicit barrier. */
	void noteSparseResourceStateUpdated() { _sparseResourceStateEpoch.fetch_add(1, std::memory_order_release); }

	/** Returns the monotonically increasing sparse resource-state mapping epoch for this device. */
	uint64_t getSparseResourceStateEpoch() const { return _sparseResourceStateEpoch.load(std::memory_order_acquire); }

	/** Record largest SHADER_BINDING_TABLE VkBuffer size seen by this device (for dynamic Indirect2 IFB sizing). */
	void recordSBTBufferSize(VkDeviceSize size) {
		uint64_t cur = _maxSBTBufferBytes.load(std::memory_order_relaxed);
		uint64_t target = (uint64_t)size;
		while (target > cur && !_maxSBTBufferBytes.compare_exchange_weak(cur, target, std::memory_order_release, std::memory_order_relaxed)) {}
	}

	uint64_t getMaxSBTBufferBytes() const { return _maxSBTBufferBytes.load(std::memory_order_acquire); }

	/** Per-queue MTL3 <-> MTL4 sparse synchronization interface across all queues/families. */
	void markHasSparseResource() {
		if (!_hasAnySparseResource.load(std::memory_order_relaxed)) {
			_hasAnySparseResource.store(true, std::memory_order_release);
		}
	}
	bool hasAnySparseResource() const { return _hasAnySparseResource.load(std::memory_order_acquire); }
	void markHasSparseBind() {
		markHasSparseResource();
		if (!_hasAnySparseBind.load(std::memory_order_relaxed)) {
			_hasAnySparseBind.store(true, std::memory_order_release);
		}
	}
	bool hasAnySparseBind() const { return _hasAnySparseBind.load(std::memory_order_acquire); }
	void notifySparseFinishWaiters() MVK_EXCLUDES(_sparseFinishMutex);
	bool waitForQueueSparseSeqOnHost(MVKQueue* queue, uint64_t targetSeq) MVK_EXCLUDES(_sparseFinishMutex);
	bool waitForQueueSparseHostFinish(MVKQueue* queue) MVK_EXCLUDES(_sparseFinishMutex);
	std::shared_ptr<std::atomic<MVKDevice*>> getLiveDeviceToken() const { return _liveDeviceToken; }

	struct MVKGPUCBInterval {
		uint64_t gpuStartNs = 0;
		uint64_t gpuEndNs = 0;
		uint32_t qfIdx = 0;
		uint32_t qIdx = 0;
	};

	struct alignas(128) MVKGPUQueueIntervalRing {
		static constexpr uint32_t kCapacity = 4096u;
		static constexpr uint32_t kHighWater = 3072u;
		std::mutex _lock;
		MVKGPUCBInterval _entries[kCapacity] MVK_GUARDED_BY(_lock) = {};
		uint32_t _head MVK_GUARDED_BY(_lock) = 0;
		uint32_t _count MVK_GUARDED_BY(_lock) = 0;
		uint64_t _droppedCount MVK_GUARDED_BY(_lock) = 0;

		void push(const MVKGPUCBInterval& item,
				  std::atomic<uint32_t>& globalPending,
				  std::atomic<bool>& highWater) MVK_EXCLUDES(_lock) {
			std::lock_guard<std::mutex> guard(_lock);
			if (_count < kCapacity) {
				_entries[(_head + _count) % kCapacity] = item;
				_count++;
				globalPending.fetch_add(1u, std::memory_order_release);
			} else {
				_entries[_head] = item;
				_head = (_head + 1u) % kCapacity;
				_droppedCount++;
			}
			if (_count >= kHighWater) {
				highWater.store(true, std::memory_order_release);
			}
		}

		void drainTo(std::vector<MVKGPUCBInterval>& outEntries,
					 uint64_t& outDrops,
					 std::atomic<uint32_t>& globalPending) MVK_EXCLUDES(_lock) {
			std::lock_guard<std::mutex> guard(_lock);
			const uint32_t n = _count;
			outEntries.reserve(outEntries.size() + n);
			for (uint32_t i = 0; i < n; i++) {
				outEntries.push_back(_entries[(_head + i) % kCapacity]);
			}
			_head = 0;
			_count = 0;
			outDrops = _droppedCount;
			_droppedCount = 0;
			if (n > 0u) {
				globalPending.fetch_sub(n, std::memory_order_release);
			}
		}
	};

	struct MVKGPUIntervalRecorder {
		MVKGPUQueueIntervalRing rings[kMVKQueueFamilyCount];
		std::atomic<uint32_t> pendingCount{0};
		std::atomic<bool> _highWater{false};
		std::mutex _flushStateLock;
		std::condition_variable _flushCV;
		bool _flushInProgress MVK_GUARDED_BY(_flushStateLock) = false;
		std::string obsPath;
		std::vector<MVKGPUCBInterval> _scratch MVK_GUARDED_BY(_flushStateLock);
		std::string _outBuf MVK_GUARDED_BY(_flushStateLock);

		explicit MVKGPUIntervalRecorder(std::string path) : obsPath(std::move(path)) {
			std::lock_guard<std::mutex> guard(_flushStateLock);
			_scratch.reserve(256u);
			_outBuf.reserve(16384u);
		}
		~MVKGPUIntervalRecorder() { flush(true); }

		uint32_t getPendingCount() const { return pendingCount.load(std::memory_order_acquire); }
		bool needsHighWaterFlush() const { return _highWater.load(std::memory_order_acquire); }

		void record(uint32_t qfIdx, uint32_t qIdx, uint64_t startNs, uint64_t endNs) {
			if (obsPath.empty() || startNs == 0u || endNs <= startNs) { return; }
			const uint32_t ringIdx = (qfIdx < kMVKQueueFamilyCount) ? qfIdx : (kMVKQueueFamilyCount - 1u);
			rings[ringIdx].push(MVKGPUCBInterval{ startNs, endNs, qfIdx, qIdx }, pendingCount, _highWater);
		}

		void flush(bool blocking) MVK_EXCLUDES(_flushStateLock);
	};

	const std::shared_ptr<MVKGPUIntervalRecorder>& getGPUIntervalRecorder() const { return _gpuIntervalRecorder; }
	bool isGPUIntervalObsArmed() const { return _gpuIntervalObsArmed; }
	uint32_t getPendingGPUIntervalCount() const {
		return _gpuIntervalRecorder ? _gpuIntervalRecorder->getPendingCount() : 0u;
	}
	bool needsHighWaterGPUIntervalFlush() const {
		return _gpuIntervalRecorder && _gpuIntervalRecorder->needsHighWaterFlush();
	}
	void recordGPUQueueInterval(uint32_t qfIdx, uint32_t qIdx, uint64_t startNs, uint64_t endNs) {
		if (_gpuIntervalRecorder) { _gpuIntervalRecorder->record(qfIdx, qIdx, startNs, endNs); }
	}
	void flushGPUQueueIntervals(bool blocking = false) {
		if (_gpuIntervalRecorder) { _gpuIntervalRecorder->flush(blocking); }
	}
	/** MoltenVK : persistent Darwin-cache active 2D RayGen telemetry fallback (alongside VkPipelineCache entry type 6). */
	bool getPersistentActive2DRaygenMask(uint64_t pipelineKey, uint64_t& outMask) MVK_EXCLUDES(_rtPersistentTelemetryLock);
	void recordPersistentActive2DRaygenMask(uint64_t pipelineKey, uint64_t mask, bool waitForDisk = false) MVK_EXCLUDES(_rtPersistentTelemetryLock);
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	typedef void (*MVKSparsePreFlushFn)(void* ctx, id<MTLCommandBuffer> preFlushCB);
	bool drainDeviceMTL3WorkBeforeSparseBind(MVKQueue* sparseQueue,
											 id<MTL4CommandQueue> q4,
											 bool needsOpaquePreFlush,
											 bool hasPendingTimelineWait,
											 MVKSparsePreFlushFn preFlushFn,
											 void* preFlushCtx,
											 bool& outAnyPreCBTimelineWait,
											 VkResult& outErr) API_AVAILABLE(macos(26.4), ios(26.4), tvos(26.4), visionos(26.4)) MVK_EXCLUDES(_sparseSubmitMutex);
#endif
	void consumeSparseSyncForSubmission(MVKQueue* queue, MVKQueueCommandBufferSubmission* sub);

	/** MoltenVK : exact 64 KiB physical sparse-alias tracker types & queries. */
	struct MVKSparsePhysTileKey {
		uint64_t memoryID = 0;
		uint64_t physTile = 0;
		bool operator==(const MVKSparsePhysTileKey& rhs) const {
			return memoryID == rhs.memoryID && physTile == rhs.physTile;
		}
	};
	struct MVKSparsePhysTileKeyHash {
		size_t operator()(const MVKSparsePhysTileKey& k) const {
			uint64_t h = k.memoryID * 0x9E3779B97F4A7C15ull;
			h ^= k.physTile + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
			return (size_t)h;
		}
	};
	enum class MVKSparseAliasResourceKind : uint8_t {
		Buffer = 0,
		Image = 1,
	};
	struct MVKSparseVirtTileRef {
		void* resource = nullptr;
		uint64_t virtKey = 0;
		MVKSparseAliasResourceKind kind = MVKSparseAliasResourceKind::Buffer;
		bool operator==(const MVKSparseVirtTileRef& rhs) const {
			return resource == rhs.resource && virtKey == rhs.virtKey && kind == rhs.kind;
		}
	};

	uint64_t nextSparseMemoryID() { return _nextSparseMemoryID.fetch_add(1, std::memory_order_relaxed); }
	bool hasActiveSparsePhysicalAliases() const {
		return (_activeSparsePhysicalAliasTileCount.load(std::memory_order_acquire) > 0u) ||
			   (mvkSparseTestLatchAliasCount() && _latchedSparsePhysicalAlias.load(std::memory_order_acquire));
	}
	uint32_t getActiveSparsePhysicalAliasTileCount() const {
		return _activeSparsePhysicalAliasTileCount.load(std::memory_order_acquire);
	}
	bool hasActiveSparseAliasedBDABuffers() const {
		return _activeSparseAliasedBDABufferCount.load(std::memory_order_acquire) > 0u;
	}
	bool hasSparseAliasedBDAResources() const {
		return _sparseAliasedBDAResourceCount.load(std::memory_order_acquire) > 0u;
	}
	void registerSparseAliasedBDAResource() {
		_sparseAliasedBDAResourceCount.fetch_add(1u, std::memory_order_release);
	}
	void unregisterSparseAliasedBDAResource() {
		uint32_t prev = _sparseAliasedBDAResourceCount.fetch_sub(1u, std::memory_order_acq_rel);
		assert(prev > 0u && "MVKDevice::_sparseAliasedBDAResourceCount underflow");
		(void)prev;
	}
	bool hasSparseAliasedDescriptorSets() const {
		return _sparseAliasedDescriptorSetCount.load(std::memory_order_acquire) > 0u;
	}
	bool hasEnabledDescriptorBuffers() const { return _enabledDescriptorBufferFeatures.descriptorBuffer; }
	/** Alias for hasEnabledDescriptorBuffers(). */
	bool isDescriptorBufferEnabled() const { return _enabledDescriptorBufferFeatures.descriptorBuffer; }
	/** Returns the cold descriptor-buffer device state block (nullptr when descriptorBuffer is not enabled). */
	MVKDescriptorBufferDeviceState* descriptorBufferState() const { return _descriptorBufferState; }

	/** Lock-free check whether any IOSurface textures are actively tracked for descriptor-buffer residency . */
	bool hasActiveDescriptorBufferIOSurfaces() const {
		return _descriptorBufferState &&
		       _descriptorBufferState->activeIOSurfaceCount.load(std::memory_order_acquire) != 0u;
	}

	/** Lock-free monotonic registration sequence for ABA-safe async swapchain IOSurface purges. */
	uint64_t getDescriptorBufferIOSurfaceRegSeq() const {
		return _descriptorBufferState
		       ? _descriptorBufferState->ioSurfaceRegSeq.load(std::memory_order_acquire)
		       : 0u;
	}

	/** Registers or updates a live IOSurface-backed texture referenced by a descriptor-buffer handle . */
	void registerDescriptorBufferIOSurface(MVKImageView* view, uint8_t planeIndex, id<MTLTexture> tex, bool isWritable)
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock);

	/** Removes all active descriptor-buffer IOSurface entries associated with `view`. */
	void purgeDescriptorBufferIOSurfaceView(MVKImageView* view)
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock);

	/** Removes all active descriptor-buffer IOSurface entries associated with `image`. */
	void purgeDescriptorBufferIOSurfaceImage(MVKImage* image)
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock);

	/** Removes active descriptor-buffer IOSurface entries matching `(image, targetTex)` registered at or before `maxRegSeq` . */
	void purgeDescriptorBufferIOSurfaceTexture(MVKImage* image, const void* targetTex, uint64_t maxRegSeq = UINT64_MAX)
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock);

	/** Retains a snapshot of active descriptor-buffer IOSurface textures outside ioSurfaceLock; returns ioSurfaceGen. */
	__attribute__((noinline)) uint64_t snapshotDescriptorBufferIOSurfaces(MVKSmallVector<MVKDBIOSurfaceSnapshot, 8>& outSnapshot)
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock);

	/** Looks up or creates a cached Metal texture buffer view for a descriptor-buffer texel buffer. */
	MTLResourceID getOrCreateDescriptorBufferTexelView(const VkDescriptorAddressInfoEXT* pAddrInfo, bool isStorage)
		MVK_EXCLUDES(_descriptorBufferState->texelViewLock);

	/** Purges all cached descriptor-buffer texel-buffer texture overlays backed by `mtlBuf`. */
	void purgeDescriptorBufferTexelViews(id<MTLBuffer> mtlBuf)
		MVK_EXCLUDES(_descriptorBufferState->texelViewLock);

	/** Allocates and populates a device-slab slice for an embedded immutable sampler layout. */
	bool allocateEmbeddedSamplerSlice(const MVKDescriptorSetLayout* layout,
	                                  uint32_t sliceBytes,
	                                  uint32_t alignBytes,
	                                  uint32_t& outEntryIndex)
		MVK_EXCLUDES(_descriptorBufferState->embeddedSamplerLock);

	/** Retains and returns the embedded immutable sampler slice at `entryIndex`, or nullptr if detached/invalid. */
	MVKEmbeddedSamplerSlice* retainEmbeddedSamplerSlice(uint32_t entryIndex)
		MVK_EXCLUDES(_descriptorBufferState->embeddedSamplerLock);

	/** Detaches the layout's ownership of `entryIndex` and drops the table's reference outside lock. */
	void detachEmbeddedSamplerSlice(uint32_t entryIndex)
		MVK_EXCLUDES(_descriptorBufferState->embeddedSamplerLock);

	/** Reclaims a slice whose refCount reached 0: releases retained MTLSamplerStates unlocked, coalesces slab range, deletes slice. */
	void reclaimEmbeddedSamplerSlice(MVKEmbeddedSamplerSlice* slice)
		MVK_EXCLUDES(_descriptorBufferState->embeddedSamplerLock);

	/** Releases descriptor-buffer tracked resources prior to queue/residency teardown in ~MVKDevice(). */
	void tearDownDescriptorBufferResources()
		MVK_EXCLUDES(_descriptorBufferState->ioSurfaceLock, _descriptorBufferState->texelViewLock, _descriptorBufferState->embeddedSamplerLock);
	std::mutex& getSparseAliasLock() const MVK_RETURN_CAPABILITY(_sparseAliasLock) { return _sparseAliasLock; }

	void updateSparseBufferAliasMappings(MVKBuffer* mvkBuff, uint64_t firstTile, uint64_t tileCount,
										 MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) MVK_EXCLUDES(_sparseAliasLock);
	void updateSparseImageOpaqueAliasMappings(MVKImage* mvkImg, uint64_t firstTile, uint64_t tileCount,
											  MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) MVK_EXCLUDES(_sparseAliasLock);
	void updateSparseImageBlockAliasMappings(MVKImage* mvkImg,
											 uint32_t mip, uint32_t layer,
											 uint32_t tx, uint32_t ty, uint32_t tz,
											 uint32_t tw, uint32_t th, uint32_t td,
											 uint32_t tilesX, uint32_t tilesY,
											 MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) MVK_EXCLUDES(_sparseAliasLock);
	void clearSparseBufferAliases(MVKBuffer* mvkBuff) MVK_EXCLUDES(_sparseAliasLock);
	void clearSparseImageAliases(MVKImage* mvkImg) MVK_EXCLUDES(_sparseAliasLock);
	void noteDescriptorSetSparseAliased(const MVKDescriptorSet* set) MVK_EXCLUDES(_sparseAliasedDescSetsLock);
	bool isDescriptorSetSparseAliased(const MVKDescriptorSet* set) const MVK_EXCLUDES(_sparseAliasedDescSetsLock);
	void clearDescriptorSetsSparseAliased(uint32_t count, const VkDescriptorSet* sets) MVK_EXCLUDES(_sparseAliasedDescSetsLock);
	void clearDescriptorSetsSparseAliasedInRange(const void* firstSet, const void* lastSet) MVK_EXCLUDES(_sparseAliasedDescSetsLock);

	/** Active Object/Mesh/GS pipeline refcount & fence-pruning test knobs. */
	void registerObjectMeshPipeline() { _objectMeshPipelineCount.fetch_add(1u, std::memory_order_release); }
	void unregisterObjectMeshPipeline() { _objectMeshPipelineCount.fetch_sub(1u, std::memory_order_release); }
	bool hasObjectMeshPipelines() const { return _objectMeshPipelineCount.load(std::memory_order_acquire) > 0u; }
#if MVK_ENABLE_TEST_KNOBS
	bool isOccupancyTestNoTransitiveFencePrune() const { return _occupancyTestNoTransitiveFencePrune; }
	bool isOccupancyTestEagerObjectMeshWait() const { return _occupancyTestEagerObjectMeshWait; }
	bool isTBDRTestNoStoreOpNoneElision() const { return (_tbdrTestKnobBits & (1u << 0)) != 0u; }
	bool isTBDRTestNoRODSLayoutElision() const { return (_tbdrTestKnobBits & (1u << 1)) != 0u; }
	bool isTBDRTestNoRPCoalesce() const { return (_tbdrTestKnobBits & (1u << 2)) != 0u; }
	bool isTBDRTestAllowUnsafeGapBarrier() const { return (_tbdrTestKnobBits & (1u << 3)) != 0u; }
	bool isFBFetchTestDisabled() const { return (_tbdrTestKnobBits & (1u << 4)) != 0u; }
	bool isFBFetchTestNoByRegionElide() const { return (_tbdrTestKnobBits & (1u << 5)) != 0u; }
	bool isFBFetchTestNoSlotRemap() const { return (_tbdrTestKnobBits & (1u << 6)) != 0u; }
	bool isTBDRTestNoLowBWCoalesceCap() const { return (_tbdrTestKnobBits & (1u << 7)) != 0u; }
	bool isBarConsTestNoSubsumedXStage() const { return (_barConsTestKnobBits & (1u << 0)) != 0u; }
	bool isBarConsTestNoBlitDefer() const { return (_barConsTestKnobBits & (1u << 1)) != 0u; }
	bool isBarConsTestLegacyZeroSrc() const { return (_barConsTestKnobBits & (1u << 2)) != 0u; }
	bool isCopyTestForceInlineBarrier() const { return (_barConsTestKnobBits & (1u << 3)) != 0u; }
	bool isSamplerTestPoisonCacheOnCap() const { return (_barConsTestKnobBits & (1u << 4)) != 0u; }
	bool isUBOTestNoDeviceDemote() const { return (_barConsTestKnobBits & (1u << 5)) != 0u; }
	bool isSamplerTestNoFCSpecialize() const { return (_barConsTestKnobBits & (1u << 6)) != 0u; }
	bool isSamplerTestNoReduceGather() const { return (_barConsTestKnobBits & (1u << 7)) != 0u; }
#else
	constexpr bool isOccupancyTestNoTransitiveFencePrune() const { return false; }
	constexpr bool isOccupancyTestEagerObjectMeshWait() const { return false; }
	constexpr bool isTBDRTestNoStoreOpNoneElision() const { return false; }
	constexpr bool isTBDRTestNoRODSLayoutElision() const { return false; }
	constexpr bool isTBDRTestNoRPCoalesce() const { return false; }
	constexpr bool isTBDRTestAllowUnsafeGapBarrier() const { return false; }
	constexpr bool isFBFetchTestDisabled() const { return false; }
	constexpr bool isFBFetchTestNoByRegionElide() const { return false; }
	constexpr bool isFBFetchTestNoSlotRemap() const { return false; }
	constexpr bool isTBDRTestNoLowBWCoalesceCap() const { return false; }
	constexpr bool isBarConsTestNoSubsumedXStage() const { return false; }
	constexpr bool isBarConsTestNoBlitDefer() const { return false; }
	constexpr bool isBarConsTestLegacyZeroSrc() const { return false; }
	constexpr bool isCopyTestForceInlineBarrier() const { return false; }
	constexpr bool isSamplerTestPoisonCacheOnCap() const { return false; }
	constexpr bool isUBOTestNoDeviceDemote() const { return false; }
	constexpr bool isSamplerTestNoFCSpecialize() const { return false; }
	constexpr bool isSamplerTestNoReduceGather() const { return false; }
#endif
	uint32_t getMaxCoalescedLowBWVertices() const { return _maxCoalescedLowBWVertices; }
	bool exchangeWarnedLargeTBDRRenderPass() { return _warnedLargeTBDRRenderPass.exchange(true, std::memory_order_relaxed); }

protected:
	friend class MVKDeviceTrackingMixin;
	friend class MVKSemaphoreImpl;
	friend class MVKFence;
	friend class MVKTimelineSemaphoreMTLEvent;

	void propagateDebugName() override  {}
	MVKBuffer* addBuffer(MVKBuffer* mvkBuff);
	MVKBuffer* removeBuffer(MVKBuffer* mvkBuff);
	MVKImage* addImage(MVKImage* mvkImg);
	MVKImage* removeImage(MVKImage* mvkImg);
    void initPerformanceTracking();
	void initPhysicalDevice(MVKPhysicalDevice* physicalDevice, const VkDeviceCreateInfo* pCreateInfo);
	void initQueues(const VkDeviceCreateInfo* pCreateInfo);
	void initConfiguration();
	void reservePrivateData(const VkDeviceCreateInfo* pCreateInfo);
	void enableFeatures(const VkDeviceCreateInfo* pCreateInfo);
	void initRobustnessMachinery();	// MoltenVK ; must run after enableFeatures
	template<typename S> void enableFeatures(S* pEnabled, const S* pRequested, const S* pAvailable, uint32_t count);
	template<typename S> void enableFeatures(S* pRequested, VkBool32* pEnabledBools, const VkBool32* pRequestedBools, const VkBool32* pAvailableBools, uint32_t count);
	void enableExtensions(const VkDeviceCreateInfo* pCreateInfo);
	void updateActivityPerformance(MVKPerformanceTracker& activity, double currentValue);
    const char* getActivityPerformanceDescription(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats);
	MVKActivityPerformanceValueType getActivityPerformanceValueType(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats);
	void logActivityInline(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats);
	void logActivityDuration(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats, bool isInline = false);
	void logActivityByteCount(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats, bool isInline = false);
	void getDescriptorVariableDescriptorCountLayoutSupport(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
														   VkDescriptorSetLayoutSupport* pSupport,
														   VkDescriptorSetVariableDescriptorCountLayoutSupport* pVarDescSetCountSupport);
	bool readGPUCapturePipe() { char dummy; return _capturePipeFileDesc >= 0 && read(_capturePipeFileDesc, &dummy, 1) > 0; };
	id<MTLComputePipelineState> getRTUtilityMTLComputePipelineState(id<MTLComputePipelineState>& slot,
																	NSString* fnName,
																	const char* errLabel);
	void adjustSparseAliasOverlapLocked(const MVKSparseVirtTileRef& ref, int32_t delta) MVK_REQUIRES(_sparseAliasLock);
	void unbindSparseVirtTileLocked(std::unordered_map<uint64_t, MVKSparsePhysTileKey>& boundTiles,
									void* resource, MVKSparseAliasResourceKind kind,
									uint64_t virtKey) MVK_REQUIRES(_sparseAliasLock);
	void bindSparseVirtTileLocked(std::unordered_map<uint64_t, MVKSparsePhysTileKey>& boundTiles,
								  void* resource, MVKSparseAliasResourceKind kind,
								  uint64_t virtKey, MVKSparsePhysTileKey physKey) MVK_REQUIRES(_sparseAliasLock);
	void assertSameDeviceSparseAliasLock(const MVKDevice* objDev) const
		MVK_REQUIRES(_sparseAliasLock) MVK_ASSERT_CAPABILITY(objDev->_sparseAliasLock) {
		assert(objDev == this);
	}

	MVKPhysicalDevice* _physicalDevice = nullptr;
	MVKExtensionList _enabledExtensions;
	VkPhysicalDeviceFeatures _enabledFeatures;
	MVKPhysicalDeviceVulkan12NoExtFeatures _enabledVulkan12NoExtFeatures;
	MVKPhysicalDeviceVulkan14NoExtFeatures _enabledVulkan14NoExtFeatures;

	// List of extended device feature enabling structures, as member variables.
#define MVK_DEVICE_FEATURE(structName, enumName, flagCount) \
	VkPhysicalDevice##structName##Features _enabled##structName##Features;
#define MVK_DEVICE_FEATURE_EXTN(structName, enumName, extnSfx, flagCount) \
	VkPhysicalDevice##structName##Features##extnSfx _enabled##structName##Features;
#define MVK_DEVICE_FEATURE_EXTN_TAIL(structName, enumName, extnSfx, flagCount)
#include "MVKDeviceFeatureStructs.def"

	// MoltenVK : the robustness predicates, derived from the ENABLED features in the
	// constructor, immediately after enableFeatures() and before anything that can lay out a
	// descriptor set or compile a shader.  See usesInlineUniformBlockMeta() above for why they are
	// here and not on the physical device. (removed a third, `_useNullDescriptor`.)
	bool _useInlineUniformBlockMeta = false;
	bool _robustBufferAccessByDefault = false;	// see robustBufferAccessByDefault

#if MVK_ENABLE_TEST_KNOBS
	struct MVKTestGlobalBarrierState;
	MVKTestGlobalBarrierState* _testGlobalBarrierState = nullptr;
#endif
	id<MTLFence> _encoderSerialFence = nil;
#if MVK_ENABLE_TEST_KNOBS
	bool _barrierTestGlobalFences = false;
	bool _barrierTestSyncFences = false;
	bool _barrierTestFoldMeshToFragment = false;
	bool _timestampTestForceStagePassFallback = false;
#endif
	bool _atomic64LockFreeUnsafe = false;
	bool _disableIndirectCountICB = false;

	MVKPerformanceStatistics _performanceStats;
    MVKCommandResourceFactory* _commandResourceFactory = nullptr;
	MVKSmallVector<MVKSmallVector<MVKQueue*, kMVKQueueCountPerQueueFamily>, kMVKQueueFamilyCount> _queuesByQueueFamilyIndex;
	MVKSmallVector<MVKResource*> _resources;
	MVKSmallVector<MVKBuffer*> _gpuAddressableBuffers;
	MVKAddressMap* _gpuBufferAddressMap;
	MVKSmallVector<MVKPrivateDataSlot*> _privateDataSlots;
	MVKSmallVector<bool> _privateDataSlotsAvailability;
	MVKSmallVector<MVKSemaphoreImpl*> _awaitingSemaphores MVK_GUARDED_BY(_sem4Lock);
	MVKSmallVector<std::pair<MVKTimelineSemaphore*, uint64_t>> _awaitingTimelineSem4s MVK_GUARDED_BY(_sem4Lock);
	MVKSmallVector<MVKVisibilityBuffer> _visibilityBuffers;
	MVKLiveResourceSet _liveResources;
	std::mutex _rezLock;
	std::mutex _sem4Lock;
    std::mutex _perfLock;
	std::mutex _vizLock;
	std::string _capturePipeFileName;
	std::string _effectiveCaptureOutputPath;	/**< MoltenVK: auto-GPU-capture output path, getenv-first (mvkAutoGPUCaptureConfig, MVKDevice.mm). */
	id<MTLSamplerState> _defaultMTLSamplerState = nil;
	id<MTLBuffer> _dummyBlitMTLBuffer = nil;
	id<MTLBuffer> _nullVertexMTLBuffer = nil;
	id<MTLFunction> _rtSchedulerMTLFunction = nil;
	id<MTLFunction> _rtSchedulerMTLFunctionSW = nil;	// software-traversal layout
	id<MTLFunction> _rtSchedulerMTLFunctionTelemetry = nil;	// Tier-3 1-thread heavy-RayGen telemetry variant
	os_unfair_lock _rtSchedulerLock = OS_UNFAIR_LOCK_INIT;
	id<MTLComputePipelineState> _traceRaysConvertMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructConvertMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructConditionAABBsMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructTransposeTransformMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructCopyVerticesMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructCopyHeaderMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructFloorCompactedSizeMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructSerializeMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructDeserializeMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _accStructSerializedSizeMTLComputePipelineState = nil;
	os_unfair_lock _convertPSOLock = OS_UNFAIR_LOCK_INIT;
	id<MTLComputePipelineState> _rtPatchHitSBTHandlesMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _rtPatchHitSBTHandlesIndirect2MTLComputePipelineState = nil;
	id<MTLComputePipelineState> _rtCompactHitSBTIFBMTLComputePipelineState = nil;
	id<MTLComputePipelineState> _rtCompactHitSBTIFBIndirect2MTLComputePipelineState = nil;
	std::mutex _rtPatchHitSBTLock;
	id<MTLBuffer> _atomic64LockTableBuffer = nil;	/**< MoltenVK: 64-bit-atomics emulation lock table (MVK_CONFIG_EMULATE_INT64_ATOMICS). Created only under MVK_XCODE_16 — its raw-GPU-address delivery requires the residency set. */
	id<MTLBuffer> _robustZeroMTLBuffer = nil;		/**< MoltenVK : 128B read-only zero buffer for branchless device SSBO robustBufferAccess loads. */
	std::atomic<bool> _atomic64EmulationWarned = false;
	std::atomic<bool> _atomic64MinMaxOnlyWarned = false;
	bool _isAppleGPU = false;								/**< MoltenVK : MTLGPUFamilyApple1 capability on the underlying Metal device. */
	bool _concurrentAppComputeArmed = false;				/**< MoltenVK : concurrentComputeDispatch AND an MTLGPUFamilyApple1 Metal device (set in the constructor). */
	bool _useUntrackedMetalResources = false;
	std::atomic<bool> _concurrentComputeAnnounced = false;	/**< MoltenVK : the once-per-device log line was written. */
	std::atomic<uint32_t> _emulationLogMask{0};				/**< MoltenVK : lock-free once-per-device diagnostic bitmask (4B padding slot). */
	/**
	 * MoltenVK: the null acceleration-structure range. Written
	 * ONCE, in the constructor, before the VkDevice handle exists — buffer first, address last —
	 * and read lock-free on every descriptor write afterwards. See getNullAccelerationStructureAddress().
	 */
	id<MTLBuffer> _nullASRangeMTLBuffer = nil;
	uint64_t _nullASRangeAddress = 0;
#if MVK_ENABLE_TEST_KNOBS
	std::atomic<bool> _nullASRangeAliased = false;	/**< Test-only: first caller wins. */
#endif
	/** MoltenVK : one emergency temp-buffer region per allocator role, device-lifetime. Any entry may be nil. */
	id<MTLBuffer> _emergencyMTLBuffers[kMVKEmergencyRegionRoleCount] = { nil, nil, nil };
	NSUInteger _emergencyRegionLength = 0;
	struct MVK_CAPABILITY("mutex") MVKResidencyLockCap {
		inline void acquire() const MVK_ACQUIRE() {}
		inline void release() const MVK_RELEASE() {}
	};
	mutable MVKResidencyLockCap _residencyCap;
#if MVK_XCODE_16
	id<MTLResidencySet> _residencySet = nil;
	os_unfair_lock _residencyLock = OS_UNFAIR_LOCK_INIT;
	std::atomic<bool> _residencyDirty{false};
#if MVK_ENABLE_TEST_KNOBS
	bool _residencyForceSlowFlush = false;
#endif
#endif
#if MVK_ENABLE_TEST_KNOBS
	bool _residencySkipHostSignalFlush = false;
	bool _residencySkipPreCommitFlush = false;
#endif
	std::mutex _sparseLock;
	dispatch_queue_t _sparseEventQueue MVK_GUARDED_BY(_sparseLock) = nullptr;
	MTLSharedEventListener* _sparseEventListener MVK_GUARDED_BY(_sparseLock) = nil;
	std::mutex _sparseSubmitMutex;
	std::atomic<bool> _hasAnySparseBind{false};
	std::mutex _sparseFinishMutex;
	std::condition_variable _sparseFinishCV;
	std::shared_ptr<std::atomic<MVKDevice*>> _liveDeviceToken;
	std::atomic<uint64_t> _maxSBTBufferBytes{0};
	uint32_t _visibilityBufferCount = 0;
	int _capturePipeFileDesc = -1;
	/** MoltenVK: the auto-GPU-capture scope every site in this class gates on, resolved once
	 *  in the constructor (getenv first, getMVKConfig() second — see mvkAutoGPUCaptureConfig()
	 *  in MVKDevice.mm). There are FOUR reads of it and they must agree: fixing only the
	 *  constructor's pipe block would create the pipe and leave the trigger inert. */
	MVKConfigAutoGPUCaptureScope _effectiveAutoGPUCaptureScope = MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_NONE;
	bool _isPerformanceTracking = false;
	bool _isCurrentlyAutoGPUCapturing = false;
	bool _usesSamplerRecords = false;
	bool _usesSamplerReduction = false;
	bool _usesSamplerLodBias = false;
	std::atomic<uint8_t> _createdSamplerLoweringMask{0};
	std::atomic<bool> _hasAnySwapchainImage{false};
	std::atomic<uint64_t> _nextSamplerRecordRevision{1};
	std::atomic<uint64_t> _nextPipelineLayoutSamplerID{1};
	mutable std::mutex _observedSamplerMasksLock;
	std::unordered_map<uint64_t, uint64_t> _observedLodBiasMasks MVK_GUARDED_BY(_observedSamplerMasksLock);
	std::unordered_map<uint64_t, uint64_t> _observedReductionMasks MVK_GUARDED_BY(_observedSamplerMasksLock);
	std::atomic<uint32_t> _sparseAliasedResourceCount{0};
	std::atomic<bool> _hasAnySparseResource{false};
	std::atomic<uint64_t> _sparseResourceStateEpoch{0};
	std::atomic<bool> _warnedLargeTBDRRenderPass{false};
	// Packed lock-free U2 retained-SPIR-V cap state: low 32 bits = reserved bytes (<= 64 MiB),
	// high 32 bits = smallest failed near-cap reservation size (<= 64 KiB; 0 when headroom recovered).
	std::atomic<uint64_t> _retainedCompressedSPIRVBytes{0};
	std::mutex _drawICBPoolLock;
	MVKDeviceDrawICBPool::BucketArray _meshDrawsICBs MVK_GUARDED_BY(_drawICBPoolLock);
	MVKDeviceDrawICBPool::BucketArray _plainDrawsICBs MVK_GUARDED_BY(_drawICBPoolLock);
	uint64_t _retainedDrawICBBytes MVK_GUARDED_BY(_drawICBPoolLock) = 0;
	struct MVKDeferredResidencyBatch {
		struct QueueWait {
			MVKQueue* queue;
			uint64_t targetTicket;
		};
		MVKSmallVector<QueueWait, 4> waits;
		MVKSmallVector<id<MTLAllocation>, 16> allocations;
	};
	std::mutex _retainedResidencyLock;
	std::atomic<uint32_t> _pendingRetainedResidencyCount{0};
	MVKSmallVector<MVKDeferredResidencyBatch, 4> _deferredResidencyBatches MVK_GUARDED_BY(_retainedResidencyLock);
	static constexpr uint64_t kAsyncDrainWaitingBit  = 1ull << 63;
	static constexpr uint32_t kAsyncDrainGenShift    = 48u;
	static constexpr uint32_t kAsyncDrainGenMask     = 0x7FFFu;
	static constexpr uint32_t kAsyncDrainNotifierShift = 32u;
	static constexpr uint64_t kAsyncDrainNotifierOne   = 1ull << kAsyncDrainNotifierShift;
	static constexpr uint64_t kAsyncDrainNotifiersMask = 0xFFFFull << kAsyncDrainNotifierShift;
	static constexpr uint64_t kAsyncDrainCountMask     = 0xFFFFFFFFull;
	std::atomic<uint64_t> _asyncCompletionState{0};
	std::mutex _asyncCompletionMutex;
	std::condition_variable _asyncCompletionCV;
	bool _asyncCompletionsDrained MVK_GUARDED_BY(_asyncCompletionMutex) = false;
	uint32_t _asyncDrainWaiters MVK_GUARDED_BY(_asyncCompletionMutex) = 0;
	uint64_t _asyncDrainTargetEpoch MVK_GUARDED_BY(_asyncCompletionMutex) = 0;
	uint64_t _asyncDrainedEpoch MVK_GUARDED_BY(_asyncCompletionMutex) = 0;
	std::atomic<uint64_t> _asyncDrainCalls{0};
#if MVK_ENABLE_TEST_KNOBS
	bool _residencyTestForceBDAUseResource = false;
	bool _residencyTestNoDeferredRelease = false;
#endif
	std::atomic<uint64_t> _bdaUseResourceCalls{0};
	std::atomic<uint64_t> _bdaUseResourceBuffers{0};
	std::atomic<uint64_t> _asConditionPooledCount{0};
	std::atomic<uint64_t> _asConditionUnpooledCount{0};
	std::atomic<uint64_t> _asCopyVerticesModeCount[4]{};
	struct MVKDescriptorPoolDirectory;
	std::unique_ptr<MVKDescriptorPoolDirectory> _descriptorPoolDirectory;

	std::shared_ptr<MVKGPUIntervalRecorder> _gpuIntervalRecorder;
	bool _gpuIntervalObsArmed = false;
#if MVK_ENABLE_TEST_KNOBS
	bool _obsTestDropGPUIntervals = false;
#endif

	// MoltenVK : exact 64 KiB physical sparse-alias tracker state.
	mutable std::mutex _sparseAliasLock MVK_ACQUIRED_AFTER(_sparseSubmitMutex);
	std::unordered_map<MVKSparsePhysTileKey, MVKSmallVector<MVKSparseVirtTileRef, 2>, MVKSparsePhysTileKeyHash> _sparsePhysTileMap MVK_GUARDED_BY(_sparseAliasLock);
	mutable std::mutex _sparseAliasedDescSetsLock;
	std::unordered_set<const MVKDescriptorSet*> _sparseAliasedDescriptorSets MVK_GUARDED_BY(_sparseAliasedDescSetsLock);
	std::atomic<uint64_t> _nextSparseMemoryID{1};
	std::atomic<uint32_t> _activeSparsePhysicalAliasTileCount{0};
	std::atomic<uint32_t> _activeSparseAliasedBDABufferCount{0};
	std::atomic<uint32_t> _sparseAliasedBDAResourceCount{0};
	std::atomic<uint32_t> _sparseAliasedDescriptorSetCount{0};
	std::atomic<bool> _latchedSparsePhysicalAlias{false};

	// Active Object/Mesh/GS pipeline refcount & test knobs.
	std::atomic<uint32_t> _objectMeshPipelineCount{0};
	// Set once when any cross-stage !GS->GS copy taints a GS direct-bind set.
	std::atomic<bool> _hasAnyGSCopyTaintedSet{false};
#if MVK_ENABLE_TEST_KNOBS
	bool _occupancyTestNoTransitiveFencePrune = false;
	bool _occupancyTestEagerObjectMeshWait = false;
	// TBDR / framebuffer-fetch test knob bits snapshotted ONCE in MVKDevice::MVKDevice().
	uint8_t _tbdrTestKnobBits = 0;
#endif
	// SoC-scaled low-BW coalescing vertex budget.
	uint32_t _maxCoalescedLowBWVertices = 8192u;
#if MVK_ENABLE_TEST_KNOBS
	// Barrier-consolidation/copy/sampler/UBO test-knob bits snapshotted ONCE in MVKDevice::MVKDevice().
	uint8_t _barConsTestKnobBits = 0;
	// MetalFX boolean test knobs snapshotted ONCE in MVKDevice::MVKDevice().
	uint8_t _metalFXTestKnobBits = 0;
#endif
	// Cached MTLGPUFamilyApple7 capability (uses trailing alignment padding before std::string; +0 B ABI).
	bool _supportsApple7 = false;

	// MoltenVK : persistent Darwin-cache active 2D RayGen telemetry store.
	struct MVKRTPersistentTelemetryFlushState {
		std::atomic<uint64_t> flushedGen{0};
	};
	void initPersistentRaygenTelemetry();
	static void drainPersistentRaygenTelemetryQueue();
	std::string _rtPersistentTelemetryPath;
	bool _rtPersistentTelemetryDisabled = true;
	std::shared_ptr<MVKRTPersistentTelemetryFlushState> _rtPersistentTelemetryFlushState;
	std::mutex _rtPersistentTelemetryLock;
	bool _rtPersistentTelemetryLoaded MVK_GUARDED_BY(_rtPersistentTelemetryLock) = false;
	uint64_t _rtPersistentTelemetryDirtyGen MVK_GUARDED_BY(_rtPersistentTelemetryLock) = 0;
	std::unordered_map<uint64_t, uint64_t> _rtPersistentActive2DRaygenMasks MVK_GUARDED_BY(_rtPersistentTelemetryLock);

	std::atomic<MVKMetalFXManager*> _metalFXManager{nullptr};
	std::mutex _metalFXInitLock;
	std::atomic<uint32_t> _confirmedMetalFXSentinels{0};

public:
#if MVK_ENABLE_TEST_KNOBS
	bool isMetalFXTestNoFenceBridge() const { return (_metalFXTestKnobBits & (1u << 0)) != 0u; }
	bool isMetalFXTestUnsignaledFenceGuard() const { return (_metalFXTestKnobBits & (1u << 1)) != 0u; }
	bool isMetalFXTestKeepDepthSwizzle() const { return (_metalFXTestKnobBits & (1u << 2)) != 0u; }
	bool isMetalFXTestStaleViewToken() const { return (_metalFXTestKnobBits & (1u << 3)) != 0u; }
	bool isMetalFXTestDisableRTUsagePromote() const { return (_metalFXTestKnobBits & (1u << 4)) != 0u; }
	bool isMetalFXTestForceSpatialFallback() const { return (_metalFXTestKnobBits & (1u << 5)) != 0u; }
	bool isMetalFXTestNoPostEventBarrier() const { return (_metalFXTestKnobBits & (1u << 6)) != 0u; }
#else
	constexpr bool isMetalFXTestNoFenceBridge() const { return false; }
	constexpr bool isMetalFXTestUnsignaledFenceGuard() const { return false; }
	constexpr bool isMetalFXTestKeepDepthSwizzle() const { return false; }
	constexpr bool isMetalFXTestStaleViewToken() const { return false; }
	constexpr bool isMetalFXTestDisableRTUsagePromote() const { return false; }
	constexpr bool isMetalFXTestForceSpatialFallback() const { return false; }
	constexpr bool isMetalFXTestNoPostEventBarrier() const { return false; }
#endif
	bool supportsApple7() const { return _supportsApple7; }

	/** Returns the auxiliary per-device persistent Metal binary archive cache, or nullptr if disabled. */
	MVKPersistentBinaryArchiveCache* getPersistentBinaryArchiveCache() const { return _persistentBinaryArchiveCache; }

protected:
	MVKDescriptorBufferDeviceState* _descriptorBufferState = nullptr;
#define MVK_DEVICE_FEATURE(structName, enumName, flagCount)
#define MVK_DEVICE_FEATURE_EXTN(structName, enumName, extnSfx, flagCount)
#define MVK_DEVICE_FEATURE_EXTN_TAIL(structName, enumName, extnSfx, flagCount) \
	VkPhysicalDevice##structName##Features##extnSfx _enabled##structName##Features;
#include "MVKDeviceFeatureStructs.def"
	MVKPersistentBinaryArchiveCache* _persistentBinaryArchiveCache = nullptr;

};
using MVKSparsePhysTileKey = MVKDevice::MVKSparsePhysTileKey;
static_assert(sizeof(MVKConfiguration) == 352, "MVKConfiguration ABI size");
static_assert(offsetof(MVKConfiguration, emulateSamplerLodBias) == 296, "MVKConfiguration emulateSamplerLodBias offset");
static_assert(offsetof(MVKConfiguration, forceCompactIFB) == 300, "MVKConfiguration forceCompactIFB offset");
static_assert(offsetof(MVKConfiguration, untrackedVulkanResources) == 304, "MVKConfiguration untrackedVulkanResources offset");
static_assert(offsetof(MVKConfiguration, enableRobustBufferAccess) == 308, "MVKConfiguration enableRobustBufferAccess offset");
static_assert(offsetof(MVKConfiguration, coalesceIndirectPrepCompute) == 312, "MVKConfiguration coalesceIndirectPrepCompute offset");
static_assert(offsetof(MVKConfiguration, inlineComputeQueryReset) == 316, "MVKConfiguration inlineComputeQueryReset offset");
static_assert(offsetof(MVKConfiguration, inlineComputeCopyBuffer) == 320, "MVKConfiguration inlineComputeCopyBuffer offset");
static_assert(offsetof(MVKConfiguration, coalesceASConvertCompute) == 324, "MVKConfiguration coalesceASConvertCompute offset");
static_assert(offsetof(MVKConfiguration, forcePositionInvariant) == 328, "MVKConfiguration forcePositionInvariant offset");
static_assert(offsetof(MVKConfiguration, metalFXUpscaleEnabled) == 332, "MVKConfiguration metalFXUpscaleEnabled offset");
static_assert(offsetof(MVKConfiguration, enableDescriptorBuffer) == 336, "MVKConfiguration enableDescriptorBuffer offset");
static_assert(offsetof(MVKConfiguration, hdrMetadataToneMapping) == 340, "MVKConfiguration hdrMetadataToneMapping offset");
static_assert(offsetof(MVKConfiguration, persistentPipelineCache) == 344, "MVKConfiguration persistentPipelineCache offset");

/**
 * MoltenVK: log2 of the emulated-atomic64 lock table's cell count — the SINGLE source of
 * truth. MVKDevice allocates 2^n cells and MVKPipeline passes the same n to the converter as
 * CompilerMSL::Options::atomic64_lock_table_cells_log2, so the emitted hash's shift/mask and
 * the real allocation cannot drift. The dangerous direction is a shader emitted for MORE cells
 * than were allocated: it indexes off the end of a 16 KB buffer and corrupts whatever follows.
 * Sharing this one function is what makes that unconstructible.
 *
 * Tunable with MVK_ATOMIC64_LOCK_CELLS_LOG2 to sweep table sizes without a rebuild, clamped to
 * [8, 22] (256 cells .. 4 M cells / 16 MB). Default 12 = 4096 cells = the shipped size this
 * generalizes, so the knob is behavior-identical when unset.
 *
 * A bigger table only relieves FALSE sharing — distinct addresses colliding in the hash. True
 * same-address contention is unaffected by it, so a null result from a sweep is itself a
 * measurement, not a failed experiment.
 *
 * ⚠ getenv, NOT getMVKConfig: the driver's convention for instruments. The four in-game runs
 * lost were NOT config-system delivery failures — that was a
 * misdiagnosis of a shared-string-holder bug in our own env init, previously.
 * Numeric members like this one were never affected by it in any case.
 */
uint32_t mvkAtomic64LockCellsLog2();

/**
 * MoltenVK: MEASUREMENT MODE — emit the 64-bit-atomics emulation with the lock and its two
 * device seq_cst fences removed (MVK_ATOMIC64_LOCK_FREE_UNSAFE=1; off unless set to exactly "1").
 * The elected-lane protocol, the ballots, the broadcasts and the read-modify-write all stay, so
 * distinct addresses and intra-SIMD-group same-address work remain exact; two SIMD-groups hitting
 * one address concurrently can lose an update. **RACY BY CONSTRUCTION — never a shipping config.**
 *
 * Profiling showed lock contention dominated lookup cost; this lock-free design removes it
 * mode as the decisive A/B. Its target is application multi-second monster frames, which profiling's trace
 * localized to the one encoder carrying the game's single emulated-atomics call site
 *. Readout is the
 * MONSTER RATE on the present-obs channel, not a per-encoder time.
 *
 * The driver side is deliberately unchanged: the lock table is still allocated, still resident,
 * still delivered by raw GPU address. Only the emitted shader differs, so the arms differ by one
 * variable. It is serialized into the pipeline-cache key, so a cache written in one arm cannot
 * rehydrate into the other.
 *
 * ⚠ getenv, NOT getMVKConfig: the driver's instrument convention, as with the sibling knob above.
 * ⚠ Delivery is self-reporting — the driver logs when this is armed, and the emitted MSL carries
 *   `SPV_A64_LOCK_FREE_UNSAFE` while losing `spvA64Acquire`. Check one of those before believing
 *   any result: "no effect" and "never delivered" are indistinguishable in the measurement itself.
 */
bool mvkAtomic64LockFreeUnsafe();

/**
 * MoltenVK : force the converter's robustBufferAccess2 clamps ON even though the
 * `robustBufferAccess2` FEATURE is still advertised false (the Phase-2 CTS families cannot
 * adjudicate it on a portability-subset implementation). The
 * robust-buffer-access tests verify these clamps, so the toggle
 * needs a way to reach them.
 *
 * ⚠ getenv, NOT getMVKConfig: the driver's instrument convention.
 * ⚠ It is serialized into the pipeline-cache key, so a cache written with the clamps cannot
 *   rehydrate into a run without them.
 */
bool mvkRobustBufferAccessForced();

/**
 * Diagnostic fault-injection knob — drop the clamps even when they were
 * asked for.  A build with this armed must FAIL the gate's contract arms, because on this
 * hardware an unclamped out-of-bounds read returns the neighbouring memory and an unclamped
 * out-of-bounds write lands (measured, 24 of 24 probes, `tests`).
 * That is what proves the gate has fault-injection check on this build rather than on some earlier one.
 */
bool mvkRobustBufferAccessTestNoClamp();

/**
 * MoltenVK : the pipeline-robustness arms' fault-injection knob — ignore every
 * VkPipelineRobustnessCreateInfo, pipeline-level and stage-level, and decide the buffer clamps and
 * the vertex guard from the device's enabled features alone, exactly as every build before
 * did. A build with this armed must FAIL regression / regression (a
 * pipeline that asked for ROBUST_BUFFER_ACCESS_2 on a device that enabled nothing reads unbounded
 * again) and must make regression / regression read bounded again
 * (a DISABLED request on a robustBufferAccess device is ignored).
 */
bool mvkRobustBufferAccessTestIgnorePipelineInfo();

/**
 * MoltenVK : the descriptor-set layout's aux-index bound, fault-injection knob — plant an aux
 * index one past the layout's aux array on the first binding that owns a slot.  The layout pass
 * must REFUSE the layout (VK_ERROR_INITIALIZATION_FAILED) and writeAuxOffsets() must not store
 * through the planted index; regression auxoverflow` requires the refusal.
 */
bool mvkDescMetaTestAuxIndexOverflow();

/**
 * MoltenVK: fault-injection knob — write a partially-updated buffer
 * binding's metadata record at element 0 instead of at `dstArrayElement + i`, which is what the
 * argument-buffer writer did before . A build with this armed must FAIL the arrayelem arm:
 * a `vkUpdateDescriptorSets` that starts past element 0 then publishes its range as some other
 * element's, so the shader bounds the wrong descriptor.
 */
bool mvkDescMetaTestNoElementOffset();

/**
 * Diagnostic toggle: publishes `0xFFFFFFFF` as every descriptor's
 * `sizeBytes`, so every clamp predicate the converter emitted evaluates TRUE at run time while the
 * emitted MSL stays byte-identical to the clamped build — same ternaries, same forced temporaries,
 * same scheduling.
 *
 * Background: in ray-tracing benchmarks the clamped path ran 3.5-4.0% faster than
 * the unclamped one, interleaved so it was neither ordering nor thermal drift.  A pure-overhead
 * change cannot be faster, so exactly one of two things was true and the measurement could not tell
 * them apart: either the guarded loads stopped being forwarded and became explicit temporaries,
 * changing scheduling (benign), or a clamp was FIRING on an access that is actually in range, which
 * zeroes real data — a correctness defect that looks identical from outside and, in a path tracer,
 * makes rays miss and the frame cheaper.  With this armed the code shape is held fixed and only the
 * firing is removed: a leg that returns to the unclamped rate indicts a clamp, a leg that stays fast
 * indicts codegen.
 *
 * ⚠ It also makes `OpArrayLength` report a nonsense length, so it is a MEASUREMENT mode and never a
 *   correctness one; diagnostic verification refuses to run with it armed.
 */
bool mvkRobustBufferAccessTestUnboundedSizes();

/**
 * MoltenVK: fault-injection knob — restore the
 * predicate for "this binding carries a `spvDescMeta` record" and REFUSE the descriptor set layout
 * wherever it disagrees with `needsImageMeta()`, instead of acting on it.
 *
 * WHAT IT PINS. and tested `binding.auxIndex != ~0u`. `auxIndex` was a UNION member
 * with `immSamplerIndex` and the layout pass wrote `~0u` only for bindings WITHOUT immutable
 * samplers, so the test was TRUE for every immutable-sampler image binding whatever the device
 * advertised, and the write paths then indexed an aux array that does not exist.  MEASURED on the
 *  dylib `febca49e`: 8,556 of the 12,780
 * `dEQP-VK.binding_model.shader_access.*combined_image_sampler_immutable*` cases died with SIGSEGV.
 * With this armed the gate proves, per build, that the two predicates still disagree on exactly
 * that shape — i.e. that `MVK_DESCRIPTOR_BINDING_HAS_IMAGE_META_BIT` and the un-unioned fields are
 * both still doing the work.  If someone re-unions them or reverts the flag the disagreement
 * vanishes, the refusal stops happening and the `fail_gate` arm goes red.
 *
 * ⚠ IT REFUSES RATHER THAN REPRODUCING.  Acting on the old predicate is a wild store into an array
 * that may have zero elements, which is heap corruption, and plan rule 9 forbids arming that in the
 * net after the earlier hard hang. The refusal is on the layout-creation path, so the probe
 * sees a `VkResult` and prints the needle itself.
 *
 * ⚠ getenv, NOT getMVKConfig: the driver's instrument convention.
 */
bool mvkDescMetaTestAuxIndexProxy();

/**
 * MoltenVK: diagnostic kill-switch (`MVK_SPARSE_TEST_DISABLE_PLACEMENT`).
 * Forces `supportsPlacementSparse = false` at capability init so native placement-sparse features,
 * properties, queue bits, and paths stay off on hardware that supports them.
 */
bool mvkSparseTestDisablePlacement();

/**
 * MoltenVK: the regression UAT PTE flush fault-injection knob (`MVK_SPARSE_TEST_NO_RS_BARRIER`).
 * Skips the fresh `MTL4CommandBuffer` `MTLStageResourceState -> MTLStageAll` barrier after sparse updates,
 * reproducing OS 27.2.1 PTE retention where GPU reads/writes to an unmapped tile hit prior backing memory.
 */
bool mvkSparseTestNoResourceStateBarrier();

/**
 * MoltenVK: the regression queue-sync fault-injection knob (`MVK_SPARSE_TEST_NO_SYNC_BRIDGE`).
 * Refuses `vkQueueBindSparse` when native placement sparse would rely on the cross-queue
 * `MTLCommandQueue <-> MTL4CommandQueue` `_sparseSyncEvent` bridge.
 */
bool mvkSparseTestNoSyncBridge();

/**
 * MoltenVK: the regression VA-alias coherency fault-injection knob (`MVK_SPARSE_TEST_NO_ALIAS_COHERENCY`).
 * Disables the `MTLSharedEvent`-chained command-buffer split and `allowGPUOptimizedContents = NO`
 * override for `SPARSE_ALIASED_BIT` resources, reproducing the Apple Silicon virtual-address cache
 * aliasing hazard inside a single `VkCommandBuffer`.
 */
bool mvkSparseTestNoAliasCoherency();

/**
 * MoltenVK: the regression multi-batch coalescing fault-injection knob (`MVK_SPARSE_TEST_NO_BATCH_COALESCE`).
 * Disables coalescing of consecutive semaphore-free `VkBindSparseInfo` batches and batched
 * `updateBufferMappings:/updateTextureMappings:` dispatch in `MVKQueue::bindSparse()`.
 */
bool mvkSparseTestNoBatchCoalesce();

/**
 * MoltenVK: diagnostic override (`MVK_SPARSE_TEST_FORCE_WAIT_BLOCKED`) restoring the
 * pre-fix `!_waitSemaphores.empty()` wait-blocked classification on semaphore-waiting submissions.
 */
bool mvkSparseTestForceWaitBlocked();

/** MoltenVK : test knob (`MVK_OS27_TEST_FORCE_MIN_LOD`) forcing textureViewMinLOD on `< Apple11` OS 27+. */
bool mvkOs27TestForceMinLod();

/** MoltenVK : test knob (`MVK_OS27_TEST_NO_MSL41`) suppressing the OS 27.0+ MSL 4.1 upgrade back to MSL 4.0. */
bool mvkOs27TestNoMSL41();

/** MoltenVK : test knob (`MVK_OS27_TEST_NO_LOCAL_READ_FIX`) restoring pre-fix local-read attachment mask/location indexing. */
bool mvkOs27TestNoLocalReadFix();

/** MoltenVK: test knob (`MVK_BARYCENTRIC_TEST_FORCE_ADVERTISE`) forcing vertex_value<T> capability advertisement on `< Apple10` for diagnostic testing. */
bool mvkBarycentricTestForceAdvertise();

/** MoltenVK : test knob (`MVK_BARYCENTRIC_TEST_FORCE_UNSUPPORTED`) forcing VK_{KHR,NV}_fragment_shader_barycentric unsupported. */
bool mvkBarycentricTestForceUnsupported();

/** MoltenVK: test knob (`MVK_SAMPLER_TEST_COUPLE_REDUCTION_AND_BIAS`) forcing C14 coupled reduction+bias emission whenever any stage lowering mask is non-zero. */
bool mvkSamplerTestCoupleReductionAndBias();

/** MoltenVK: test knob (`MVK_SAMPLER_TEST_NO_REVISION_CACHE`) bypassing the descriptor-set revision fast-hit check in sampler-record gather. */
bool mvkSamplerTestNoRevisionCache();

/** MoltenVK: observation knob (`MVK_SAMPLER_TEST_OBS_GATHER`) emitting SRSTAT scans/hits/uploads telemetry to stderr on command encoder end. */
bool mvkSamplerTestObsGather();


#pragma mark -
#pragma mark MVKDeviceTrackingMixin

/**
 * This mixin class adds the ability for an object to track the device that created it.
 *
 * As a mixin, this class should only be used as a component of multiple inheritance.
 * Any class that inherits from this class should also inherit from MVKBaseObject.
 * This requirement is to avoid the diamond problem of multiple inheritance.
 */
class MVKDeviceTrackingMixin {

public:

	/** Returns the device for which this object was created. */
	MVKDevice* getDevice() const { return _device; }

	/** Returns the physical device underlying this logical device. */
	MVKPhysicalDevice* getPhysicalDevice() const { return _device->_physicalDevice; }

	/** Returns the underlying Metal device. */
	id<MTLDevice> getMTLDevice() const { return _device->_physicalDevice->_mtlDevice; }

	/** Returns whether the GPU is a unified memory device. */
	bool isUnifiedMemoryGPU() const { return MVK_APPLE_SILICON_ONLY || _device->_physicalDevice->_hasUnifiedMemory; }

	/** Returns whether the GPU is Apple Silicon. */
	bool isAppleGPU() const { return MVK_APPLE_SILICON_ONLY || _device->_physicalDevice->_gpuCapabilities.isAppleGPU; }

	/** Returns whether this device is using one Metal argument buffer for each descriptor set, on multiple pipeline and pipeline stages. */
	virtual bool isUsingMetalArgumentBuffers() const { return _device->_physicalDevice->_isUsingMetalArgumentBuffers; };

	/** Returns whether this device needs Metal argument buffer encoders to populate argument buffer content. */
	bool needsMetalArgumentBufferEncoders() const { return !MVK_APPLE_SILICON_ONLY && _device->_physicalDevice->_metalFeatures.needsArgumentBufferEncoders; };

	/** Returns info about the pixel format supported by the physical device. */
	MVKPixelFormats* getPixelFormats() const { return &_device->_physicalDevice->_pixelFormats; }

	/** The list of Vulkan extensions, indicating whether each has been enabled by the app for this device. */
	const MVKExtensionList& getEnabledExtensions() const { return _device->_enabledExtensions; }

	/** Device features available and enabled. */
	const VkPhysicalDeviceFeatures& getEnabledFeatures() const { return _device->_enabledFeatures; }

	// List of extended device feature enabling structures, as getEnabledXXXFeatures() functions.
#define MVK_DEVICE_FEATURE(structName, enumName, flagCount) \
	VkPhysicalDevice##structName##Features& getEnabled##structName##Features() { return _device->_enabled##structName##Features; }
#define MVK_DEVICE_FEATURE_EXTN(structName, enumName, extnSfx, flagCount) \
	VkPhysicalDevice##structName##Features##extnSfx& getEnabled##structName##Features() { return _device->_enabled##structName##Features; }
#include "MVKDeviceFeatureStructs.def"

	/** Pointer to the Metal-specific features of the underlying physical device. */
	const MVKPhysicalDeviceMetalFeatures& getMetalFeatures() const { return _device->_physicalDevice->_metalFeatures; }

	/** Pointer to the properties of the underlying physical device. */
	const VkPhysicalDeviceProperties& getDeviceProperties() const { return _device->_physicalDevice->_properties; }

	/** Pointer to the memory properties of the underlying physical device. */
	const VkPhysicalDeviceMemoryProperties& getDeviceMemoryProperties() const { return _device->_physicalDevice->_memoryProperties; }

	/** Performance statistics. */
	MVKPerformanceStatistics& getPerformanceStats() { return _device->_performanceStats; }

	/**
	 * If performance is being tracked, returns a monotonic timestamp value for use performance timestamping.
	 * The returned value corresponds to the number of CPU "ticks" since the app was initialized.
	 *
	 * Call this function twice, then use the functions mvkGetElapsedNanoseconds() or mvkGetElapsedMilliseconds()
	 * to determine the number of nanoseconds or milliseconds between the two calls.
	 */
	uint64_t getPerformanceTimestamp() { return _device->_isPerformanceTracking ? mvkGetTimestamp() : 0; }

	/** Returns whether device performance tracking is enabled. */
	bool isPerformanceTracking() const { return _device->_isPerformanceTracking; }

	/**
	 * If performance is being tracked, adds the performance for an activity with a duration interval
	 * between the start and end times, measured in milliseconds, to the given performance statistics.
	 *
	 * If endTime is zero or not supplied, the current time is used.
	 * If addAlways is true, the duration is tracked even if performance tracking is disabled.
	 */
	void addPerformanceInterval(MVKPerformanceTracker& perfTracker, uint64_t startTime, uint64_t endTime = 0, bool addAlways = false) {
		if (_device->_isPerformanceTracking || addAlways) {
			_device->updateActivityPerformance(perfTracker, mvkGetElapsedMilliseconds(startTime, endTime));
		}
	};

	/**
	 * If performance is being tracked, adds a pre-measured performance value (in milliseconds
	 * or tracker units) to the given performance statistics.
	 */
	void addPerformanceValue(MVKPerformanceTracker& perfTracker, double value, bool addAlways = false) {
		if (_device->_isPerformanceTracking || addAlways) {
			_device->updateActivityPerformance(perfTracker, value);
		}
	};

	/** Constructs an instance for the specified device. */
	MVKDeviceTrackingMixin(MVKDevice* device) : _device(device) { assert(_device); }

	virtual ~MVKDeviceTrackingMixin() {}

protected:
	MVKDevice* _device;
};


#pragma mark -
#pragma mark MVKBaseDeviceObject

/** Represents an object that is spawned from a Vulkan device, and tracks that device. */
class MVKBaseDeviceObject : public MVKBaseObject, public MVKDeviceTrackingMixin {

public:

	/** Constructs an instance for the specified device. */
	MVKBaseDeviceObject(MVKDevice* device) : MVKDeviceTrackingMixin(device) {}
};


#pragma mark -
#pragma mark MVKVulkanAPIDeviceObject

/** Abstract class that represents an opaque Vulkan API handle object spawned from a Vulkan device. */
class MVKVulkanAPIDeviceObject : public MVKVulkanAPIObject, public MVKDeviceTrackingMixin {

public:

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _device ? _device->getInstance() : nullptr; }

	/** Constructs an instance for the specified device. */
	MVKVulkanAPIDeviceObject(MVKDevice* device) : MVKDeviceTrackingMixin(device) {}
};


#pragma mark -
#pragma mark MVKPrivateDataSlot

/** Private data slot. */
class MVKPrivateDataSlot : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PRIVATE_DATA_SLOT; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT; }

	void setData(VkObjectType objectType, uint64_t objectHandle, uint64_t data) { _privateData[objectHandle] = data; }

	uint64_t getData(VkObjectType objectType, uint64_t objectHandle) { return _privateData[objectHandle]; }

	void clearData() { _privateData.clear(); }

	MVKPrivateDataSlot(MVKDevice* device) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}

	std::unordered_map<uint64_t, uint64_t> _privateData;
};


#pragma mark -
#pragma mark MVKDeviceObjectPool

/** Manages a pool of instances of a particular object type that requires an MVKDevice during construction. */
template <class T>
class MVKDeviceObjectPool : public MVKObjectPool<T>, public MVKDeviceTrackingMixin {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device; };

	/**
	 * Configures this instance for the device, and either use pooling, or not, depending
	 * on the value of isPooling, which defaults to true if not indicated explicitly.
	 */
	MVKDeviceObjectPool(MVKDevice* device, bool isPooling = true) : MVKObjectPool<T>(isPooling), MVKDeviceTrackingMixin(device) {}

protected:
	T* newObject() override { return new T(_device); }

};


#pragma mark -
#pragma mark Support functions

/**
 * Returns an autoreleased array containing the MTLDevices available on this system,
 * sorted according to power, with higher power GPU's at the front of the array.
 * This ensures that a lazy app that simply grabs the first GPU will get a high-power
 * one by default. If MVKConfiguration::forceLowPowerGPU is enabled, the returned
 * array will only include low-power devices. The instance may be a nullptr.
 */
NSArray<id<MTLDevice>>* mvkGetAvailableMTLDevicesArray(MVKInstance* instance);

/**
 * Returns a value identifying the physical location of the specified device.
 * The returned value is a hash of the location, locationNumber, peerGroupID,
 * and peerIndex properties of the device. On devices with only one built-in GPU,
 * the returned value will be zero.
 */
uint64_t mvkGetLocationID(id<MTLDevice> mtlDevice);
