/*
 * MVKQueryPool.h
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

#include "MVKDevice.h"
#include "MVKSmallVector.h"
#include <mutex>
#include <condition_variable>

class MVKBuffer;
class MVKCommandBuffer;
class MVKCommandEncoder;

// The size of one query slot in bytes
#define kMVKQuerySlotSizeInBytes		sizeof(uint64_t)
#define kMVKDefaultQueryCount			64


#pragma mark -
#pragma mark MVKQueryPool

/** Identifies an activated query and its per-query reset generation at activation time. */
struct MVKActivatedQuery {
	uint32_t query = 0;
	uint32_t generation = 0;
};

/** 
 * Abstract class representing a Vulkan query pool.
 * Subclasses are specialized for specific query types.
 */
class MVKQueryPool : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_QUERY_POOL; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_QUERY_POOL_EXT; }

    /** Begins the specified query. */
    virtual void beginQuery(uint32_t query, VkQueryControlFlags flags, MVKCommandEncoder* cmdEncoder) {}

    /** Ends the specified query. */
    virtual void endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder);

    /** Appends activated queries paired with their current per-query reset generations. */
    void appendActivatedQueries(uint32_t firstQuery, uint32_t queryCount,
                                MVKSmallVector<MVKActivatedQuery, kMVKDefaultQueryCount>& out);

    /** Finishes the specified queries and marks them as available. */
    virtual void finishQueries(MVKArrayRef<const MVKActivatedQuery> queries);

    /** Returns whether a MTLCounterSampleBuffer is being used by this query pool. */
    virtual bool hasMTLCounterBuffer() const { return false; }

	/** Resets the results and availability status of the specified queries. */
	virtual void resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder);

	/** Copies the results of the specified queries into host memory. */
	VkResult getResults(uint32_t firstQuery,
						uint32_t queryCount,
						size_t dataSize,
						void* pData,
						VkDeviceSize stride,
						VkQueryResultFlags flags);

	/**
	 * Called by getResults(), under the availability lock, after the results were produced —
	 * an observation hook (the TS record, MVKTimestampQueryPool). Default does nothing.
	 *
	 * ⚠ FORMATS ONLY; IT MUST NOT DO I/O . It reads _availability, so it has to run under
	 * _availabilityLock — and that lock is also taken from a Metal completion-handler thread
	 * (writeHostResults()), so an fopen() here parks that thread on a file. The record is
	 * appended to obsOut and getResults() writes it AFTER its lock scope has ended.
	 */
	virtual void noteResultsRead(uint32_t firstQuery, uint32_t queryCount, NSData* srcData, std::string& obsOut) {}

	/** Encodes commands to copy the results of the specified queries into device memory. */
	virtual void encodeCopyResults(MVKCommandEncoder* cmdEncoder,
						   uint32_t firstQuery,
						   uint32_t queryCount,
						   MVKBuffer* destBuffer,
						   VkDeviceSize destOffset,
						   VkDeviceSize stride,
						   VkQueryResultFlags flags);

	/**
	 * If any of the specified queries is not yet device-available, defers a request to copy their
	 * results into device memory, to be encoded by the endQuery() that makes them ready, and returns
	 * true. Returns false, deferring nothing, when they are all available already.
	 *
	 * ⚠ : THE CHECK AND THE DEFERRAL ARE ONE STEP UNDER _availabilityLock. endQuery marks
	 * queries available and collects the deferred copies they make ready under that same lock. A
	 * check made outside it could read "unavailable", lose the race to an endQuery() on another
	 * encoding thread, and then defer the copy AFTER the only scan that would ever run it. The range
	 * is clamped first, so the check can neither wrap nor read past the pool.
	 */
	bool deferCopyResultsIfUnavailable(uint32_t firstQuery,
									   uint32_t queryCount,
									   MVKBuffer* destBuffer,
									   VkDeviceSize destOffset,
									   VkDeviceSize stride,
									   VkQueryResultFlags flags);

	/**
	 * Writes the results of the specified queries directly into host-visible destination
	 * memory, applying the same formatting as getResults(). Called from a Metal command
	 * buffer completion handler for copies that could not be produced by GPU work inside
	 * that command buffer -- see MVKCommandEncoder::PendingQueryHostCopy.
	 */
	void writeHostResults(uint32_t firstQuery,
						  uint32_t queryCount,
						  id<MTLBuffer> destMTLBuffer,
						  NSUInteger destOffset,
						  VkDeviceSize stride,
						  VkQueryResultFlags flags);

    /** Called from the MVKCmdBeginQuery command when it is added to the command buffer */
    virtual void beginQueryAddedTo(uint32_t query, MVKCommandBuffer* cmdBuffer) {};

    /** Returns whether all the queries in [firstQuery, endQuery) are available on the device. */
    bool areQueriesDeviceAvailable(uint32_t firstQuery, uint32_t endQuery);

#pragma mark Construction

	MVKQueryPool(MVKDevice* device,
				 const VkQueryPoolCreateInfo* pCreateInfo,
				 const uint32_t queryElementCount) : MVKVulkanAPIDeviceObject(device),
                    _availability(pCreateInfo->queryCount, Initial),
                    _queryGenerations(pCreateInfo->queryCount, 0),
                    _queryElementCount(queryElementCount) {}

protected:
	/**
	 * Clamps [firstQuery, firstQuery + queryCount) to the pool's own query extent, in place.
	 *
	 * ⚠ THE SUBTRACTING FORM IS LOAD-BEARING, NOT STYLE. `firstQuery + queryCount > size` is a
	 * uint32_t sum that WRAPS modulo 2^32 before the comparison, so firstQuery = 0xFFFFFFFF with
	 * queryCount = 1 passes any summed guard. Clamping firstQuery FIRST makes the subtraction on
	 * the second line total over every uint32_t input. This is the idiom getResults() and
	 * writeHostResults() already use (MVKQueryPool.mm:87-88 and :126-127); the query-pool reset
	 * and copy paths did not, and grew wild-memset and out-of-bounds-read defects as a result.
	 *
	 * Queries beyond the pool are invalid usage. Clamping keeps an application bug an application
	 * bug rather than promoting it to a driver crash or an out-of-bounds read handed to the GPU.
	 *
	 * _availability is sized once by the constructor and never resized, so its size() is a
	 * constant and needs no lock; callers that touch the elements still take _availabilityLock.
	 */
	void clampQueryRange(uint32_t& firstQuery, uint32_t& queryCount) {
		uint32_t poolCount = (uint32_t)_availability.size();
		if (firstQuery > poolCount) { firstQuery = poolCount; }
		if (queryCount > poolCount - firstQuery) { queryCount = poolCount - firstQuery; }
	}

	bool areQueriesHostAvailable(uint32_t firstQuery, uint32_t endQuery);
	virtual NSData* getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) { return nil; }
    VkResult getResult(uint32_t query, NSData* srcData, uint32_t srcDataQueryOffset, void* pDstData, VkQueryResultFlags flags);
	virtual id<MTLBuffer> getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) { return nil; }
	virtual id<MTLComputeCommandEncoder> encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) { return nil; }
	virtual void encodeDirectCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount,
										 MVKBuffer* destBuffer, VkDeviceSize destOffset, VkDeviceSize stride);
	void encodeResetBufferRange(MVKCommandEncoder* cmdEncoder, id<MTLBuffer> dstMTLBuff, NSUInteger loOffset, size_t byteCount);

	struct DeferredCopy {
		uint32_t firstQuery;
		uint32_t queryCount;
		MVKBuffer* destBuffer;
		VkDeviceSize destOffset;
		VkDeviceSize stride;
		VkQueryResultFlags flags;
	};

	/** The possible states of a query. */
	enum Status {
		Initial,            /**< Initial state when created or reset. */
		DeviceAvailable,    /**< Query was ended and is available on the device. */
		Available           /**< Query is available to the host. */
	};

	MVKSmallVector<Status, kMVKDefaultQueryCount> _availability;
	MVKSmallVector<uint32_t, kMVKDefaultQueryCount> _queryGenerations;
	MVKSmallVector<DeferredCopy, 4> _deferredCopies;
	uint32_t _queryElementCount;
	std::mutex _availabilityLock;
	std::condition_variable _availabilityBlocker;
	std::mutex _deferredCopiesLock;
};


#pragma mark -
#pragma mark MVKOcclusionQueryPool

/** A Vulkan query pool for occlusion queries. */
class MVKOcclusionQueryPool : public MVKQueryPool {

public:

	/** Returns the MTLBuffer used to hold occlusion query results. */
	id<MTLBuffer> getVisibilityResultMTLBuffer() const { return _visibilityResultMTLBuffer; }

	/** Returns the offset of the specified query in the visibility MTLBuffer. */
	static NSUInteger getVisibilityResultOffset(uint32_t query) { return query * kMVKQuerySlotSizeInBytes; }

    void beginQuery(uint32_t query, VkQueryControlFlags flags, MVKCommandEncoder* cmdEncoder) override;
    void endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) override;
    void resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) override;
    void beginQueryAddedTo(uint32_t query, MVKCommandBuffer* cmdBuffer) override;


#pragma mark Construction

    MVKOcclusionQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

    ~MVKOcclusionQueryPool() override;

protected:
	void propagateDebugName() override;
	NSData* getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) override;
	id<MTLBuffer> getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) override;
	id<MTLComputeCommandEncoder> encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) override;

	id<MTLBuffer> _visibilityResultMTLBuffer;
};


#pragma mark -
#pragma mark MVKAccelerationStructureQueryPool

/**
 * A Vulkan query pool for acceleration structure property queries
 * (compacted size, and size for VK_KHR_ray_tracing_maintenance1).
 *
 * Results are 64-bit values written GPU-side into a shared MTLBuffer, either by the
 * Metal acceleration structure encoder (compacted size) or by a blit from a temp
 * upload (creation size), so reading results never forces a CPU round-trip.
 */
class MVKAccelerationStructureQueryPool : public MVKQueryPool {

public:

	/** Returns the MTLBuffer that receives acceleration structure property values. */
	id<MTLBuffer> getResultsMTLBuffer() const { return _resultsMTLBuffer; }

	/** Returns the offset of the specified query in the results MTLBuffer. */
	static NSUInteger getResultOffset(uint32_t query) { return query * kMVKQuerySlotSizeInBytes; }

	void resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) override;


#pragma mark Construction

	MVKAccelerationStructureQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

	~MVKAccelerationStructureQueryPool() override;

protected:
	void propagateDebugName() override;
	NSData* getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) override;
	id<MTLBuffer> getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) override;
	id<MTLComputeCommandEncoder> encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) override;

	id<MTLBuffer> _resultsMTLBuffer;
};


#pragma mark -
#pragma mark MVKTransformFeedbackQueryPool

/**
 * A Vulkan query pool for VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT queries (Transform feedback
 * tier B). Each query slot holds two 64-bit values, {primitivesWritten, primitivesNeeded},
 * accumulated GPU-side by the cmdXfbBuildParams dispatch that precedes every capture draw
 * while the query is active.
 */
class MVKTransformFeedbackQueryPool : public MVKQueryPool {

public:

	/** The number of 64-bit values per query: {primitivesWritten, primitivesNeeded}. */
	static constexpr uint32_t kQueryElementCount = 2;

	/** Returns the MTLBuffer that accumulates the stream statistics. */
	id<MTLBuffer> getResultsMTLBuffer() const { return _resultsMTLBuffer; }

	/**
	 * Returns the offset of the specified query in the results MTLBuffer.
	 *
	 * ⚠ THE (NSUInteger) CAST IS LOAD-BEARING. Multiplication is left-associative, so without it
	 * `query * kQueryElementCount` is a uint32_t * uint32_t product that WRAPS for query >= 2^31,
	 * and only the SECOND multiply (by a size_t sizeof) would have been done at 64 bits — the
	 * promotion arrives one operator too late. The two sibling helpers in this file are safe as
	 * written because their first multiply already has a size_t operand. Same cast idiom as
	 * MVKCmdAccelerationStructure.mm:280 and :366.
	 */
	static NSUInteger getResultOffset(uint32_t query) { return (NSUInteger)query * kQueryElementCount * kMVKQuerySlotSizeInBytes; }

	void beginQuery(uint32_t query, VkQueryControlFlags flags, MVKCommandEncoder* cmdEncoder) override;
	void endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) override;
	void resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) override;


#pragma mark Construction

	MVKTransformFeedbackQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

	~MVKTransformFeedbackQueryPool() override;

protected:
	void propagateDebugName() override;
	NSData* getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) override;
	id<MTLBuffer> getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) override;
	id<MTLComputeCommandEncoder> encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) override;

	id<MTLBuffer> _resultsMTLBuffer;
};


#pragma mark -
#pragma mark MVKGPUCounterQueryPool

/** An abstract parent class for query pools that use Metal GPU counters if they are supported on the platform. */
class MVKGPUCounterQueryPool : public MVKQueryPool {

public:

	/** Returns whether a MTLCounterBuffer is being used by this query pool. */
	bool hasMTLCounterBuffer() const override { return _mtlCounterBuffer != nil; }

	/**
	 * Returns the MTLCounterBuffer being used by this query pool,
	 * or returns nil if GPU counters are not supported.
	 * */
	id<MTLCounterSampleBuffer> getMTLCounterBuffer() { return _mtlCounterBuffer; }

	MVKGPUCounterQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

	~MVKGPUCounterQueryPool() override;

protected:
	void initMTLCounterSampleBuffer(const VkQueryPoolCreateInfo* pCreateInfo,
									id<MTLCounterSet> mtlCounterSet,
									const char* queryTypeName);

	id<MTLCounterSampleBuffer> _mtlCounterBuffer;
};


#pragma mark -
#pragma mark MVKTimestampQueryPool

/** A Vulkan query pool for timestamp queries. */
class MVKTimestampQueryPool : public MVKGPUCounterQueryPool {

public:
	void endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) override;
	void endQuery(uint32_t query, VkPipelineStageFlags2 stage, MVKCommandEncoder* cmdEncoder);
	void finishQueries(MVKArrayRef<const MVKActivatedQuery> queries) override;
	void encodeCopyResults(MVKCommandEncoder* cmdEncoder,
						   uint32_t firstQuery,
						   uint32_t queryCount,
						   MVKBuffer* destBuffer,
						   VkDeviceSize destOffset,
						   VkDeviceSize stride,
						   VkQueryResultFlags flags) override;
	/** TS record: the span of the available timestamps an app read (MVK_PRESENT_OBS_FILE armed). */
	void noteResultsRead(uint32_t firstQuery, uint32_t queryCount, NSData* srcData, std::string& obsOut) override;

#pragma mark Construction

	MVKTimestampQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

protected:
	void propagateDebugName() override {}
	NSData* getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) override;
	id<MTLBuffer> getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) override;
	id<MTLComputeCommandEncoder> encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) override;
	void encodeDirectCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount,
								 MVKBuffer* destBuffer, VkDeviceSize destOffset, VkDeviceSize stride) override;

	MVKSmallVector<uint64_t> _timestamps;
};


#pragma mark -
#pragma mark MVKPipelineStatisticsQueryPool

/** A Vulkan query pool for a query pool type that tracks pipeline statistics. */
class MVKPipelineStatisticsQueryPool : public MVKGPUCounterQueryPool {

public:
    MVKPipelineStatisticsQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

protected:
	void propagateDebugName() override {}
};


#pragma mark -
#pragma mark MVKUnsupportedQueryPool

/** A Vulkan query pool for a query pool type that is unsupported in Metal. */
class MVKUnsupportedQueryPool : public MVKQueryPool {

public:
	MVKUnsupportedQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo);

protected:
	void propagateDebugName() override {}
};

