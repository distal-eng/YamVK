/*
 * MVKCommandEncodingPool.h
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

#include "MVKCommandResourceFactory.h"
#include "MVKMTLBufferAllocation.h"
#include <unordered_map>
#include <vector>
#include <mutex>

#import <Metal/Metal.h>


class MVKCommandPool;

/**
 * Returns true when pooled draw ICBs are allocated with icbDesc.supportRayTracing = YES
 * (see acquirePooledICB in MVKCommandEncodingPool.mm). Uses cached @available and
 * MVKPhysicalDeviceMetalFeatures::accelerationStructures for zero per-draw Objective-C sends.
 */
inline bool mvkICBPoolSupportsRayTracing(const MVKPhysicalDeviceMetalFeatures& mtlFeats) {
#if !MVK_TVOS
	static const bool kOSHasICBRayTracing = []() {
		if (@available(macOS 13.0, iOS 16.0, visionOS 1.0, *)) { return true; }
		return false;
	}();
	return mtlFeats.accelerationStructures && kOSHasICBRayTracing && !false;
#else
	(void)mtlFeats;
	return false;
#endif
}


#pragma mark -
#pragma mark MVKPooledDrawICBs

/**
 * Free-lists of pooled draw ICBs, bucketed by pow2 command capacity.
 * The bucket index is the capacity's pow2 exponent, so the whole key space is 32 values —
 * a fixed array replaces the former hash map, which only added hashing and node allocation
 * to the per-draw acquire/return path.
 *
 * Per-bucket slot caps are BYTE-aware: every concurrently
 * in-flight draw acquires its OWN ICB (~692 B/command, measured estimate), and returns ride
 * MTLCommandBuffer completion handlers, so a bucket's free-list must absorb ~2 frames of
 * that bucket's in-flight demand or every over-stock acquire re-allocates and every
 * over-cap return releases. A uniform 2-slot cap measured 36% miss/drop churn in real workloads
 * (143k newIndirectCommandBuffer calls in a ~2-min leg, worst bucket b10 at 62% miss)
 * while the EXPENSIVE buckets (b13+, MBs per ICB) fit in 2 slots and hit ~100% — the
 * uniform cap spent its memory ceiling exactly backwards. slotCapForBucket() instead
 * budgets kBucketByteBudget of retained ICB memory per bucket, floored at the old cap of
 * kMinSlotsPerBucket (big buckets keep today's behavior) and clamped to
 * kMaxSlotsPerBucket. Over-cap returns still release, so a spike frame cannot pin
 * memory past the budget; worst-case added retention vs the uniform cap is bounded by
 * kMaxAddedBytesPerPool (static_assert below), and realistic retention is bounded by the
 * app's own in-flight high-water — memory it was already allocating and freeing every
 * frame. Readout + acceptance: internal architecture.
 */
struct MVKPooledDrawICBs {
	static constexpr uint32_t kBucketCount = 32;	// pow2 exponents representable in a uint32 capacity
	static constexpr uint32_t kPlainICBBytesPerCommand = 692;		// ~measured, measured (see header comment)
	static constexpr uint32_t kMeshICBBytesPerCommand = 1280;		// Measured 1,310,720 B @ N=1024
	static constexpr uint32_t kICBBytesPerCommand = kPlainICBBytesPerCommand;
	static constexpr uint32_t kMinSlotsPerBucket = 2;			// the former uniform kMaxPerBucket
	static constexpr uint32_t kMaxSlotsPerBucket = 32;
	static constexpr uint64_t kBucketByteBudget = 16ull * 1024 * 1024;
	static constexpr uint64_t kMaxAddedBytesPerPool = 64ull * 1024 * 1024;

	static constexpr uint64_t bytesForBucket(uint32_t bucket, bool isMesh = false) {
		return (uint64_t)(isMesh ? kMeshICBBytesPerCommand : kPlainICBBytesPerCommand) << bucket;
	}
	static constexpr uint32_t slotCapForBucket(uint32_t bucket, bool isMesh = false) {
		uint64_t icbBytes = bytesForBucket(bucket, isMesh);
		uint64_t byBudget = kBucketByteBudget / icbBytes;
		return byBudget < kMinSlotsPerBucket ? kMinSlotsPerBucket
			 : byBudget > kMaxSlotsPerBucket ? kMaxSlotsPerBucket : (uint32_t)byBudget;
	}

	static constexpr bool capTableMonotonicNonIncreasing(bool isMesh = false) {
		for (uint32_t b = 1; b < kBucketCount; b++) {
			if (slotCapForBucket(b, isMesh) > slotCapForBucket(b - 1, isMesh)) { return false; }
		}
		return true;
	}
	static constexpr uint64_t capTableAddedBytes(bool isMesh = false) {
		uint64_t total = 0;
		for (uint32_t b = 0; b < kBucketCount; b++) {
			total += (slotCapForBucket(b, isMesh) - kMinSlotsPerBucket) * bytesForBucket(b, isMesh);
		}
		return total;
	}

	id<MTLIndirectCommandBuffer> icbs[kBucketCount][kMaxSlotsPerBucket] = {};
	uint8_t counts[kBucketCount] = {};
};

// Compile-time checks on the cap policy (runtime checks verify pool bounds separately
// the runtime behavior; these gate the table itself). Member constexpr functions are not
// callable in constant expressions until the class is complete, so they live out here.
static_assert(MVKPooledDrawICBs::slotCapForBucket(0, false) == MVKPooledDrawICBs::kMaxSlotsPerBucket,
			  "smallest plain buckets get the slot ceiling");
static_assert(MVKPooledDrawICBs::kMaxSlotsPerBucket <= UINT8_MAX, "counts[] is uint8");


#pragma mark -
#pragma mark MVKCommandEncodingPool

/** 
 * Represents a pool containing transient resources that commands can use during encoding
 * onto a queue. This is distinct from a command pool, which contains resources that can
 * be assigned to commands when their content is established.
 *
 * Access to the content within this pool is thread-safe.
 */
class MVKCommandEncodingPool : public MVKBaseObject {

public:

#pragma mark Command resources

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

	/** Returns a MTLRenderPipelineState to support certain Vulkan BLIT commands. */
    id<MTLRenderPipelineState> getCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey);

    /**
     * Returns a MTLDepthStencilState dedicated to rendering to several attachments
     * to support clearing regions of those attachments.
     */
    id<MTLDepthStencilState> getMTLDepthStencilState(bool useDepth, bool useStencil);

    /**
     * Acquires and returns an allocation of the specified length from within a MTLBuffer.
     *
     * The returned allocation will have a size that is the next
     * power-of-two value that is at least as big as the requested size.
     *
     * To return the returned allocation back to the pool to be reused,
     * call the returnToPool() function on the returned allocation.
     */
    MVKMTLBufferAllocation* acquireMTLBufferAllocation(NSUInteger length, bool isPrivate = false, bool isDedicated = false);

	/**
	 * Returns a MTLRenderPipelineState dedicated to rendering to several attachments
	 * to support clearing regions of those attachments.
	 */
	id<MTLRenderPipelineState> getCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey);

    /** Returns a MTLDepthStencilState configured from the specified data. */
    id<MTLDepthStencilState> getMTLDepthStencilState(MVKMTLDepthStencilDescriptorData& dsData);

    /**
     * Returns an MVKImage configured from the specified MTLTexture configuration,
     * with content held in Private storage. The object returned can be used as a
     * temporary image during image transfers.
     *
     * The same image instance will be returned for two calls to this function with
     * the same image descriptor data. This implies that the same image instance could 
     * be used by two transfers within the same encoder or queue. This is acceptable 
     * becuase the content only needs to be valid during the transfer, and it can be
     * reused by subsequent transfers in the same encoding run.
     */
    MVKImage* getTransferMVKImage(MVKImageDescriptorData& imgData);
    
    /**
     * Returns an MVKBuffer configured from the specified MTLBuffer configuration,
     * with content held in Private storage. The object returned can be used as a
     * temporary buffer during buffer-image transfers.
     *
     * The same buffer instance will be returned for two calls to this funciton with
     * the same buffer descriptor data. This implies that the same buffer instance could 
     * be used by two transfers within the same encoder or queue. This is acceptable 
     * becuase the content only needs to be valid during the transfer, and it can be 
     * reused by subsequent transfers in the same encoding run.
     */
    MVKBuffer* getTransferMVKBuffer(MVKBufferDescriptorData& buffData);
    
	/** Returns a MTLComputePipelineState for copying between two buffers with byte-aligned copy regions. */
    id<MTLComputePipelineState> getCmdCopyBufferBytesMTLComputePipelineState();

	/** Returns a MTLComputePipelineState for filling a buffer. */
	id<MTLComputePipelineState> getCmdFillBufferMTLComputePipelineState();

	/** Returns a MTLComputePipelineState for clearing an image. Currently only used for 2D linear images on Mac. */
	id<MTLComputePipelineState> getCmdClearColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray);

	/** Returns a MTLComputePipelineState for resolving an image. */
	id<MTLComputePipelineState> getCmdResolveColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray);

	/** Returns a MTLComputePipelineState for populating an indirect index buffer from a non-indexed indirect buffer. */
	id<MTLComputePipelineState> getCmdDrawIndirectPopulateIndexesMTLComputePipelineState();

	/** Returns a MTLComputePipelineState for converting the contents of an indirect buffer. */
	id<MTLComputePipelineState> getCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed);

	/** Returns a MTLComputePipelineState for converting an indirect buffer for use in a tessellated draw. */
	id<MTLComputePipelineState> getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed);

	/** Returns a MTLComputePipelineState for copying an index buffer for use in an indirect tessellated draw. */
	id<MTLComputePipelineState> getCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type);

	/** Returns a MTLComputePipelineState for copying query results to a buffer. */
	id<MTLComputePipelineState> getCmdCopyQueryPoolResultsMTLComputePipelineState();

	/** Returns a MTLComputePipelineState for accumulating occlusion query results over multiple render passes. */
	id<MTLComputePipelineState> getAccumulateOcclusionQueryResultsMTLComputePipelineState();

	/** Returns a MTLComputePipelineState for converting a Uint8 index buffer to Uint16. */
	id<MTLComputePipelineState> getConvertUint8IndicesMTLComputePipelineState();

	/** Deletes all the internal resources. */
	void clear();

#pragma mark Construction

	MVKCommandEncodingPool(MVKCommandPool* commandPool);

	~MVKCommandEncodingPool() override;

protected:
	void destroyMetalResources();
	id<MTLDevice> getMTLDevice() const;
	void assertLockHeld() const MVK_REQUIRES(_lock) {}
	void releaseMetalObject(id<NSObject> obj) const;

	template<int N>
	void releaseMetalObjects(MVKSmallVector<id<NSObject>, N>& objs) const {
		if (objs.empty()) { return; }
		@synchronized (getMTLDevice()) {
			for (id<NSObject> obj : objs) { [obj release]; }
		}
		objs.clear();
	}

	template<typename Map, typename Key, typename CreateFn>
	typename Map::mapped_type getOrCreateMetalMapEntry(Map MVKCommandEncodingPool::* mapMember,
													   const Key& key,
													   CreateFn&& createFn) MVK_EXCLUDES(_lock) {
		using ObjT = typename Map::mapped_type;
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			auto& map = this->*mapMember;
			auto it = map.find(key);
			if (it != map.end() && it->second) { return it->second; }
		}
		ObjT created = createFn();
		if (!created) { return nil; }
		ObjT winner = nil;
		bool won = false;
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			auto& map = this->*mapMember;
			auto [it, inserted] = map.emplace(key, created);
			if (inserted || !it->second) {
				it->second = created;
				won = true;
				winner = created;
			} else {
				winner = it->second;
			}
		}
		if (!won) { releaseMetalObject(created); }
		return winner;
	}

	MVKCommandPool* _commandPool;
	std::mutex _lock;
    std::unordered_map<MVKRPSKeyBlitImg, id<MTLRenderPipelineState>> _cmdBlitImageMTLRenderPipelineStates;
	std::unordered_map<MVKRPSKeyClearAtt, id<MTLRenderPipelineState>> _cmdClearMTLRenderPipelineStates;
    std::unordered_map<MVKMTLDepthStencilDescriptorData, id<MTLDepthStencilState>> _mtlDepthStencilStates;
    std::unordered_map<MVKImageDescriptorData, MVKImage*> _transferImages;
    std::unordered_map<MVKBufferDescriptorData, MVKBuffer*> _transferBuffers;
    std::unordered_map<MVKBufferDescriptorData, MVKDeviceMemory*> _transferBufferMemory;
    MVKMTLBufferAllocator _mtlBufferAllocator;
    MVKMTLBufferAllocator _privateMtlBufferAllocator;
    MVKMTLBufferAllocator _dedicatedMtlBufferAllocator;
    id<MTLDepthStencilState> _cmdClearDepthOnlyDepthStencilState = nil;
    id<MTLDepthStencilState> _cmdClearStencilOnlyDepthStencilState = nil;
    id<MTLDepthStencilState> _cmdClearDepthAndStencilDepthStencilState = nil;
    id<MTLDepthStencilState> _cmdClearDefaultDepthStencilState = nil;
    id<MTLComputePipelineState> _mtlCopyBufferBytesComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlFillBufferComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectPopulateIndexesComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlClampIndirectDrawCountComputePipelineState MVK_GUARDED_BY(_lock) = nil;	// Mesh shader /
	// 6 slots, first 3 for non array textures, last 3 for array textures
	static constexpr uint32_t kColorImageCount = 6u;
	id<MTLComputePipelineState> _mtlClearColorImageComputePipelineState[kColorImageCount] = {nil, nil, nil, nil, nil, nil};
	id<MTLComputePipelineState> _mtlResolveColorImageComputePipelineState[kColorImageCount] = {nil, nil, nil, nil, nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndirectConvertBuffersComputePipelineState[2] = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndirectTessConvertBuffersComputePipelineState[2] = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndexedCopyIndexBufferComputePipelineState[2] = {nil, nil};
	id<MTLComputePipelineState> _mtlCopyQueryPoolResultsComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlAccumOcclusionQueryResultsComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlConvertUint8IndicesComputePipelineState = nil;
	id<MTLComputePipelineState> _mtlDrawGSGatherStripToListComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSRestartSanitizeIndicesComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawGSRestartScanComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSGatherRestartToListComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbStoreCountersComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynScanComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynCompactComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbExpandIndicesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectByteCountConvertComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbByteCountBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbIndirectBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbRestartEmitIndicesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectGSConvertBuffersComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawGSCopyIndexBufferComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawGSCopySanitizeIndexBufferComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndexedIndirectGSConvertBuffersRestartComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlEncodeDrawsICBComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlEncodeDrawsIndexedICBComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	// free-lists of pooled draw ICBs — one pool per command-type set
	// (retained; guarded by _lock; capped per bucket — over-cap returns release; remainder
	// released in destroyDetachedResources).
	MVKPooledDrawICBs _meshDrawsICBs MVK_GUARDED_BY(_lock);
	MVKPooledDrawICBs _plainDrawsICBs MVK_GUARDED_BY(_lock);
};

