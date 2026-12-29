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
#include "MVKTestKnobs.h"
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
	return mtlFeats.accelerationStructures && kOSHasICBRayTracing && !mvkICBTestNoRayTracingFlag();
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
static_assert(MVKPooledDrawICBs::slotCapForBucket(0, true) == MVKPooledDrawICBs::kMaxSlotsPerBucket,
			  "smallest mesh buckets get the slot ceiling");
static_assert(MVKPooledDrawICBs::slotCapForBucket(MVKPooledDrawICBs::kBucketCount - 1, false) == MVKPooledDrawICBs::kMinSlotsPerBucket,
			  "hugest plain buckets keep the old cap");
static_assert(MVKPooledDrawICBs::slotCapForBucket(MVKPooledDrawICBs::kBucketCount - 1, true) == MVKPooledDrawICBs::kMinSlotsPerBucket,
			  "hugest mesh buckets keep the old cap");
static_assert(MVKPooledDrawICBs::capTableMonotonicNonIncreasing(false),
			  "plain caps must not grow with ICB size");
static_assert(MVKPooledDrawICBs::capTableMonotonicNonIncreasing(true),
			  "mesh caps must not grow with ICB size");
static_assert(MVKPooledDrawICBs::slotCapForBucket(10, false) >= 16,
			  "bucket 10 must retain at least 16 slots to avoid indirect command buffer pool acquire churn");
static_assert(MVKPooledDrawICBs::slotCapForBucket(10, true) == 12,
			  "b10 mesh L1 cap stays within 16 MiB bucket budget (12 * 1.25 MiB = 15 MiB)");
static_assert(MVKPooledDrawICBs::slotCapForBucket(12, true) == 3,
			  "b12 mesh L1 cap fits triple-buffered steady state within 16 MiB budget (3 * 5 MiB = 15 MiB)");
static_assert(MVKPooledDrawICBs::capTableAddedBytes(false) <= MVKPooledDrawICBs::kMaxAddedBytesPerPool,
			  "worst-case plain added retention per pool must stay bounded");
static_assert(MVKPooledDrawICBs::capTableAddedBytes(true) <= MVKPooledDrawICBs::kMaxAddedBytesPerPool,
			  "worst-case mesh added retention per pool must stay bounded");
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
    id<MTLRenderPipelineState> getCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey) MVK_EXCLUDES(_lock);

    /**
     * Returns a MTLDepthStencilState dedicated to rendering to several attachments
     * to support clearing regions of those attachments.
     */
    id<MTLDepthStencilState> getMTLDepthStencilState(bool useDepth, bool useStencil) MVK_EXCLUDES(_lock);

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
	id<MTLRenderPipelineState> getCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey) MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLRenderPipelineState for resolving untracked MSAA depth/stencil
	 * attachments via an explicit fenced fragment pass.
	 */
	id<MTLRenderPipelineState> getCmdResolveDSAttachmentMTLRenderPipelineState(const MVKRPSKeyResolveDSAtt& rpsKey) MVK_EXCLUDES(_lock);

    /** Returns a MTLDepthStencilState configured from the specified data. */
    id<MTLDepthStencilState> getMTLDepthStencilState(MVKMTLDepthStencilDescriptorData& dsData) MVK_EXCLUDES(_lock);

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
    MVKImage* getTransferMVKImage(MVKImageDescriptorData& imgData) MVK_EXCLUDES(_lock);
    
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
    MVKBuffer* getTransferMVKBuffer(MVKBufferDescriptorData& buffData) MVK_EXCLUDES(_lock);
    
	/** Returns a MTLComputePipelineState for copying between two buffers with byte-aligned copy regions. */
    id<MTLComputePipelineState> getCmdCopyBufferBytesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for copying 4-byte-aligned buffer regions inline in a compute encoder. */
	id<MTLComputePipelineState> getCmdCopyBufferWordsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a pipeline state for the observation instruments' parallel word copy. */
	id<MTLComputePipelineState> getCmdObsCopyWordsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for filling a buffer. */
	id<MTLComputePipelineState> getCmdFillBufferMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for clearing an image. Currently only used for 2D linear images on Mac. */
	id<MTLComputePipelineState> getCmdClearColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for resolving an image. */
	id<MTLComputePipelineState> getCmdResolveColorImageMTLComputePipelineState(MVKFormatType type, bool isTextureArray) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for populating an indirect index buffer from a non-indexed indirect buffer. */
	id<MTLComputePipelineState> getCmdDrawIndirectPopulateIndexesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for converting the contents of an indirect buffer. */
	id<MTLComputePipelineState> getCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for clamping an indirect-draw buffer against a GPU count (Mesh shader ). */
	id<MTLComputePipelineState> getCmdClampIndirectDrawCountMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for GPU-encoding a mesh indirect-count draw's ICB. */
	id<MTLComputePipelineState> getCmdEncodeMeshDrawsICBMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for reducing Multi-TG mesh ICB per-TG over-cap flags into dual execution ranges. */
	id<MTLComputePipelineState> getCmdFinalizeMeshICBDualRangesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for GPU-encoding a plain indirect-count draw's ICB. */
	id<MTLComputePipelineState> getCmdEncodeDrawsICBMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for GPU-encoding an indexed indirect-count draw's ICB. */
	id<MTLComputePipelineState> getCmdEncodeDrawsIndexedICBMTLComputePipelineState(MTLIndexType type) MVK_EXCLUDES(_lock);

	/**
	 * acquires a pooled MTLIndirectCommandBuffer with at least the given
	 * command capacity (pow2-bucketed; inheritPipelineState + inheritBuffers; mesh =
	 * DrawMeshThreadgroups, plain = Draw|DrawIndexed). The ICB comes back with a previous use's
	 * commands intact: the encode kernels reset EVERY slot in-kernel before encoding (perf step
	 * 3a; MVKICBSlotParams), and the caller returns the ICB via the matching return function
	 * when the consuming command buffer completes.
	 */
	id<MTLIndirectCommandBuffer> acquireMeshDrawsICB(uint32_t cmdCount) MVK_EXCLUDES(_lock);
	void returnMeshDrawsICB(id<MTLIndirectCommandBuffer> icb) MVK_EXCLUDES(_lock);
	id<MTLIndirectCommandBuffer> acquirePlainDrawsICB(uint32_t cmdCount) MVK_EXCLUDES(_lock);
	void returnPlainDrawsICB(id<MTLIndirectCommandBuffer> icb) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for converting an indirect buffer for use in a tessellated draw. */
	id<MTLComputePipelineState> getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for copying an index buffer for use in an indirect tessellated draw. */
	id<MTLComputePipelineState> getCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for copying query results to a buffer. */
	id<MTLComputePipelineState> getCmdCopyQueryPoolResultsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for accumulating occlusion query results over multiple render passes. */
	id<MTLComputePipelineState> getAccumulateOcclusionQueryResultsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for converting a Uint8 index buffer to Uint16. */
	id<MTLComputePipelineState> getConvertUint8IndicesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for expanding the strip/fan-ordered vertex records
	 * captured by an emulated geometry shader's feeder into list order for the mesh stage.
	 */
	id<MTLComputePipelineState> getCmdDrawGSGatherStripToListMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for sanitizing a restart-enabled index buffer ahead
	 * of an emulated geometry-shader draw's feeder (sentinels -> 0, plus a validity map).
	 */
	id<MTLComputePipelineState> getCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState(MTLIndexType type) MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for the restart-aware gather's segmented prefix scan
	 * over an emulated geometry-shader draw's cut windows.
	 */
	id<MTLComputePipelineState> getCmdDrawGSRestartScanMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for expanding restart-cut strip/fan vertex records
	 * into list order from the scan's primitive source table.
	 */
	id<MTLComputePipelineState> getCmdDrawGSGatherRestartToListMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** : multi-TG 3-pass core & 5-pass modulo SIMD restart scan compute pipelines. */
	id<MTLComputePipelineState> getCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartFusedDualSpineMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartModWinBlockMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartModWinSpineMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartModCountBlockMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartModSumSpineMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdGSRestartScatterMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for building an xfb-capturing vertex shader's
	 * capture-parameter block from the GPU-side running capture byte counters (Transform feedback).
	 */
	id<MTLComputePipelineState> getCmdXfbBuildParamsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for storing the running capture byte counters back to the
	 * counter buffers of vkCmdEndTransformFeedbackEXT (Transform feedback).
	 */
	id<MTLComputePipelineState> getCmdXfbStoreCountersMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns the MTLComputePipelineStates of the dynamic-emit geometry-shader transform-feedback
	 * post-draw chain (Transform feedback multi-stream): single-TG & multi-TG SIMD prefix scans
	 * and actual-count binary-search record compaction.
	 */
	id<MTLComputePipelineState> getCmdXfbGSDynScanMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdXfbGSDynBlockScanMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdXfbGSDynSpineMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState() MVK_EXCLUDES(_lock);
	id<MTLComputePipelineState> getCmdXfbGSDynCompactMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for building the synthesized index buffer that expands a
	 * strip/fan transform-feedback draw into primitive-assembly order (Transform feedback).
	 */
	id<MTLComputePipelineState> getCmdXfbExpandIndicesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for turning a captured transform-feedback byte count into
	 * draw-primitives indirect arguments for vkCmdDrawIndirectByteCountEXT (Transform feedback).
	 */
	id<MTLComputePipelineState> getCmdDrawIndirectByteCountConvertMTLComputePipelineState() MVK_EXCLUDES(_lock);

	id<MTLComputePipelineState> getCmdXfbByteCountBuildParamsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	id<MTLComputePipelineState> getCmdXfbIndirectBuildParamsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	id<MTLComputePipelineState> getCmdXfbGSIndirectBuildParamsMTLComputePipelineState() MVK_EXCLUDES(_lock);

	id<MTLComputePipelineState> getCmdXfbRestartEmitIndicesMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for converting indirect-draw arguments into the
	 *  emulated geometry-shader pipeline chain's dispatch args + params (Emulated geometry shader). The
	 *  indexed variant reads MTLDrawIndexedPrimitivesIndirectArguments and drives the feeder
	 *  stage-in origin from baseVertex (vkCmdDrawIndexedIndirect). */
	id<MTLComputePipelineState> getCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(bool indexed) MVK_EXCLUDES(_lock);

	id<MTLComputePipelineState> getCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for copying a per-draw index range into a fresh buffer
	 *  for a vkCmdDrawIndexedIndirect + GS draw's feeder (GPU-side firstIndex offset). */
	id<MTLComputePipelineState> getCmdDrawGSCopyIndexBufferMTLComputePipelineState(MTLIndexType type) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for copying + sanitizing a per-draw index range for a
	 *  restart-enabled vkCmdDrawIndexedIndirect + GS draw (GPU firstIndex + sentinel->0 + validity). */
	id<MTLComputePipelineState> getCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState(MTLIndexType type) MVK_EXCLUDES(_lock);

	/** Returns a MTLComputePipelineState for the restart variant of the indexed-indirect convert
	 *  kernel (feeder args + GPU-side scan/gather params; the scan writes the mesh/gather args). */
	id<MTLComputePipelineState> getCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState() MVK_EXCLUDES(_lock);

	/**
	 * Returns a MTLComputePipelineState for converting Vulkan acceleration structure instances
	 * to MTL instances. The PSO is stateless and cached on the device, not in this pool.
	 */
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState();

	/**
	 * Returns a MTLComputePipelineState for conditioning Vulkan AABB arrays (stride compaction
	 * + conservative inflation) ahead of a Metal bounding box acceleration structure build.
	 * The PSO is stateless and cached on the device, not in this pool.
	 */
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState();
	/** The inline-AS-header copy and compacted-size floor kernels; cached on the device. */
	id<MTLComputePipelineState> getCmdCopyAccelerationStructureHeaderMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdSerializeAccelerationStructureMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdDeserializeAccelerationStructureMTLComputePipelineState();
	id<MTLComputePipelineState> getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState();

	/**
	 * Returns a MTLComputePipelineState for converting trace-rays-indirect thread counts
	 * to Metal threadgroup counts. The PSO is stateless and cached on the device, not in this pool.
	 */
	id<MTLComputePipelineState> getCmdTraceRaysConvertDispatchMTLComputePipelineState();

	/**
	 * Deletes all the internal resources. Only for a moment when no command buffer allocated from
	 * this pool can be pending or executable: destruction, and the diagnostic knob.
	 */
	void clear() MVK_EXCLUDES(_lock);

	/**
	 * what vkResetCommandPool(RELEASE_RESOURCES) releases — the things that HOLD MEMORY (the
	 * transfer images, the transfer buffers and their device memory, the pooled draw ICBs on the free
	 * lists) and NOT the cached MTLRenderPipelineStates, MTLComputePipelineStates and
	 * MTLDepthStencilStates, which hold compiled code, cost a compile each to get back, and are what
	 * every later clear, blit, resolve, indirect-draw conversion and query copy on this pool would
	 * otherwise pay for again. Same precondition as clear(): no command buffer from this pool is
	 * pending (VUID-vkResetCommandPool-commandPool-00040).
	 */
	void releaseMemoryBearingResources() MVK_EXCLUDES(_lock);

	/**
	 * Releases the pooled draw ICBs that sit UNUSED on the free lists. Safe while command buffers
	 * are pending, because an ICB a command buffer holds is not on a free list until its completion
	 * handler returns it; this is what vkTrimCommandPool may release, which has no pending-state VU..
	 */
	void releaseFreeDrawICBs() MVK_EXCLUDES(_lock);

	/** Releases idle pooled MTLBuffers across the shared/private/dedicated temp allocators. */
	void trimUnusedBuffers();

#pragma mark Construction

	MVKCommandEncodingPool(MVKCommandPool* commandPool);

	~MVKCommandEncodingPool() override;

protected:
	struct MVKDetachedEncodingPoolResources {
		MVKSmallVector<id<NSObject>, 64> metalObjects;
		MVKSmallVector<MVKImage*, 8> images;
		MVKSmallVector<MVKBuffer*, 8> buffers;
		MVKSmallVector<MVKDeviceMemory*, 8> memories;
		bool trimBuffers = false;
	};

	MVKDevice* getDevice() const;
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

	template<typename T, typename CreateFn>
	T getOrCreateMetalSlot(T MVKCommandEncodingPool::* slotMember, CreateFn&& createFn) MVK_EXCLUDES(_lock) {
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			if (T existing = this->*slotMember) { return existing; }
		}
		T created = createFn();
		if (!created) { return nil; }
		T winner = nil;
		bool won = false;
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			if (!(this->*slotMember)) {
				this->*slotMember = created;
				won = true;
			}
			winner = this->*slotMember;
		}
		if (!won) { releaseMetalObject(created); }
		return winner;
	}

	template<typename T, size_t N, typename CreateFn>
	T getOrCreateMetalArraySlot(T (MVKCommandEncodingPool::* arrMember)[N],
								size_t idx,
								CreateFn&& createFn) MVK_EXCLUDES(_lock) {
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			if (T existing = (this->*arrMember)[idx]) { return existing; }
		}
		T created = createFn();
		if (!created) { return nil; }
		T winner = nil;
		bool won = false;
		{
			std::lock_guard<std::mutex> lock(_lock);
			assertLockHeld();
			if (!((this->*arrMember)[idx])) {
				(this->*arrMember)[idx] = created;
				won = true;
			}
			winner = (this->*arrMember)[idx];
		}
		if (!won) { releaseMetalObject(created); }
		return winner;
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

	void detachAllResourcesLocked(MVKDetachedEncodingPoolResources& out) MVK_REQUIRES(_lock);
	void detachMemoryBearingResourcesLocked(MVKDetachedEncodingPoolResources& out) MVK_REQUIRES(_lock);
	void detachFreeDrawICBsLocked(MVKDetachedEncodingPoolResources& out) MVK_REQUIRES(_lock);
	void destroyDetachedResources(MVKDetachedEncodingPoolResources& detached) MVK_EXCLUDES(_lock);

	id<MTLIndirectCommandBuffer> acquirePooledICB(MVKPooledDrawICBs MVKCommandEncodingPool::* poolMember,
												  uint32_t cmdCount,
												  MTLIndirectCommandType types,
												  bool isMesh) MVK_EXCLUDES(_lock);
	void returnPooledICB(MVKPooledDrawICBs MVKCommandEncodingPool::* poolMember,
						 id<MTLIndirectCommandBuffer> icb,
						 bool isMesh) MVK_EXCLUDES(_lock);

	MVKCommandPool* _commandPool;
	std::mutex _lock;
	std::atomic<bool> _usedDeviceDrawICBPool{false};
    std::unordered_map<MVKRPSKeyBlitImg, id<MTLRenderPipelineState>> _cmdBlitImageMTLRenderPipelineStates MVK_GUARDED_BY(_lock);
	std::unordered_map<MVKRPSKeyClearAtt, id<MTLRenderPipelineState>> _cmdClearMTLRenderPipelineStates MVK_GUARDED_BY(_lock);
	std::unordered_map<MVKRPSKeyResolveDSAtt, id<MTLRenderPipelineState>> _cmdResolveDSMTLRenderPipelineStates MVK_GUARDED_BY(_lock);
    std::unordered_map<MVKMTLDepthStencilDescriptorData, id<MTLDepthStencilState>> _mtlDepthStencilStates MVK_GUARDED_BY(_lock);
    std::unordered_map<MVKImageDescriptorData, MVKImage*> _transferImages MVK_GUARDED_BY(_lock);
    std::unordered_map<MVKBufferDescriptorData, MVKBuffer*> _transferBuffers MVK_GUARDED_BY(_lock);
    std::unordered_map<MVKBufferDescriptorData, MVKDeviceMemory*> _transferBufferMemory MVK_GUARDED_BY(_lock);
    MVKMTLBufferAllocator _mtlBufferAllocator;
    MVKMTLBufferAllocator _privateMtlBufferAllocator;
    MVKMTLBufferAllocator _dedicatedMtlBufferAllocator;
    id<MTLDepthStencilState> _cmdClearDepthOnlyDepthStencilState MVK_GUARDED_BY(_lock) = nil;
    id<MTLDepthStencilState> _cmdClearStencilOnlyDepthStencilState MVK_GUARDED_BY(_lock) = nil;
    id<MTLDepthStencilState> _cmdClearDepthAndStencilDepthStencilState MVK_GUARDED_BY(_lock) = nil;
    id<MTLDepthStencilState> _cmdClearDefaultDepthStencilState MVK_GUARDED_BY(_lock) = nil;
    id<MTLComputePipelineState> _mtlCopyBufferBytesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
    id<MTLComputePipelineState> _mtlCopyBufferWordsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
    id<MTLComputePipelineState> _mtlObsCopyWordsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlFillBufferComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectPopulateIndexesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlClampIndirectDrawCountComputePipelineState MVK_GUARDED_BY(_lock) = nil;	// Mesh shader /
	// 6 slots, first 3 for non array textures, last 3 for array textures
	static constexpr uint32_t kColorImageCount = 6u;
	id<MTLComputePipelineState> _mtlClearColorImageComputePipelineState[kColorImageCount] MVK_GUARDED_BY(_lock) = {nil, nil, nil, nil, nil, nil};
	id<MTLComputePipelineState> _mtlResolveColorImageComputePipelineState[kColorImageCount] MVK_GUARDED_BY(_lock) = {nil, nil, nil, nil, nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndirectConvertBuffersComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndirectTessConvertBuffersComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndexedCopyIndexBufferComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlCopyQueryPoolResultsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlAccumOcclusionQueryResultsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlConvertUint8IndicesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSGatherStripToListComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSRestartSanitizeIndicesComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawGSRestartScanComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSGatherRestartToListComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartBlockCountAndLocalWinComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartFusedDualSpineComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartModWinBlockComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartModWinSpineComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartModCountBlockComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartModSumSpineComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlGSRestartScatterComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbStoreCountersComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynScanComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynBlockScanComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynSpineComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynAddBlockOffsetsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSDynCompactComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbExpandIndicesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectByteCountConvertComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbByteCountBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbIndirectBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbGSIndirectBuildParamsComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlXfbRestartEmitIndicesComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawIndirectGSConvertBuffersComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndirectGSGatherZeroDivisorComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlDrawGSCopyIndexBufferComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawGSCopySanitizeIndexBufferComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	id<MTLComputePipelineState> _mtlDrawIndexedIndirectGSConvertBuffersRestartComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlEncodeMeshDrawsICBComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlFinalizeMeshICBDualRangesComputePipelineState MVK_GUARDED_BY(_lock) = nil;	// Dual-Range ICB
	id<MTLComputePipelineState> _mtlEncodeDrawsICBComputePipelineState MVK_GUARDED_BY(_lock) = nil;
	id<MTLComputePipelineState> _mtlEncodeDrawsIndexedICBComputePipelineState[2] MVK_GUARDED_BY(_lock) = {nil, nil};
	// free-lists of pooled draw ICBs — one pool per command-type set
	// (retained; guarded by _lock; capped per bucket — over-cap returns release; remainder
	// released in destroyDetachedResources).
	MVKPooledDrawICBs _meshDrawsICBs MVK_GUARDED_BY(_lock);
	MVKPooledDrawICBs _plainDrawsICBs MVK_GUARDED_BY(_lock);
};

