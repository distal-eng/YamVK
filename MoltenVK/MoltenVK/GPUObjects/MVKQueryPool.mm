/*
 * MVKQueryPool.mm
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
#include "MVKQueryPool.h"
#include "MVKBuffer.h"
#include "MVKRenderPass.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandEncodingPool.h"
#include "MVKOSExtensions.h"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include <sys/mman.h>
#include <atomic>
#include <pthread.h>
#include <string>
#include <chrono>
#include <thread>

using namespace std;

// TS record plumbing (see MVKTimestampQueryPool::noteResultsRead). The PATH lookup and the
// FORMATTING may run under _availabilityLock; the WRITE may not . Splitting them is what
// keeps a Metal completion-handler thread — which takes the same lock in writeHostResults() —
// off a blocking file write.
static const char* mvkQueryPoolObsPath() {
	static const char* obsPath = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return obsPath;
}

// Appends one already-formatted record. ⚠ CALL THIS OUTSIDE EVERY LOCK SCOPE.
static void mvkQueryPoolObsEmit(const std::string& record) {
	if (record.empty()) { return; }
	const char* obsPath = mvkQueryPoolObsPath();
	if ( !obsPath ) { return; }
	mvkAppendPresentObsBytes(obsPath, record.data(), record.size());
}

/**
 * MVK_QUERY_TEST_ENCODE_UNDER_LOCK=1 restores the shape of endQuery: the deferred
 * copies its queries make ready are ENCODED while _availabilityLock is still held. The copy's
 * compute path takes that same non-recursive mutex again (encodeCopyResults), so the recording
 * thread deadlocks against itself. Fault-injection hook for query-deferral deadlock detection.
 */
static bool mvkQueryTestEncodeUnderLock() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_QUERY_TEST_ENCODE_UNDER_LOCK");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkQueryTestInlineKeepDescSetBits() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_QUERY_TEST_INLINE_KEEP_DESCSET_BITS")); }();
	return on;
#else
	return false;
#endif
}

static bool mvkQueryTestUnlockedDefer() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_QUERY_TEST_UNLOCKED_DEFER");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static void mvkQueryTestDeferWindow() {
#if MVK_ENABLE_TEST_KNOBS
	static const unsigned long ms = [] {
		const char* s = getenv("MVK_QUERY_TEST_DEFER_WINDOW_MS");
		return s ? strtoul(s, nullptr, 10) : 0ul;
	}();
	if (ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
#endif
}


#pragma mark MVKQueryPool

void MVKQueryPool::endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) {
    uint32_t queryCount = cmdEncoder->isInRenderPass() ? cmdEncoder->getSubpass()->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()) : 1;
    queryCount = max(queryCount, 1u);

    // the deferred copies these queries make ready are COLLECTED under both locks and
    // ENCODED after the scopes close. encodeCopyResults() takes _availabilityLock itself (its
    // compute path binds the availability array under it) and std::mutex is not recursive, so
    // encoding here, inside the lock_guard, deadlocked the recording thread. VALID usage reaches
    // it: a copy is deferred whenever it is encoded before the query it waits on ends, and the
    // prefill styles encode at RECORD time, so an app that records the copy's command buffer
    // first and submits it second (legal: the query ends first in submission order) hands the
    // deferred copy to this call. Readiness is still decided under _availabilityLock, and
    // encodeCopyResults() re-reads availability under its own lock when it binds it.
    MVKSmallVector<DeferredCopy, 4> readyCopies;
    {
        lock_guard<mutex> lock(_availabilityLock);
        for (uint32_t i = query; i < query + queryCount; ++i) {
            _availability[i] = DeviceAvailable;
        }
        lock_guard<mutex> copyLock(_deferredCopiesLock);
        if (!_deferredCopies.empty()) {
            // Partition by readiness, and take the ready ones out.
            auto ready = std::partition(_deferredCopies.begin(), _deferredCopies.end(), [this](const DeferredCopy& copy) {
                return !areQueriesDeviceAvailable(copy.firstQuery, copy.firstQuery + copy.queryCount);
            });
            for (auto i = ready; i != _deferredCopies.end(); ++i) { readyCopies.push_back(*i); }
            _deferredCopies.erase(ready, _deferredCopies.end());
        }
        if (mvkQueryTestEncodeUnderLock()) {		// the shape: wedges (see the knob)
            for (auto& c : readyCopies) {
                encodeCopyResults(cmdEncoder, c.firstQuery, c.queryCount, c.destBuffer, c.destOffset, c.stride, c.flags);
            }
            return;
        }
    }
    for (auto& c : readyCopies) {
        encodeCopyResults(cmdEncoder, c.firstQuery, c.queryCount, c.destBuffer, c.destOffset, c.stride, c.flags);
    }
}

void MVKQueryPool::appendActivatedQueries(uint32_t firstQuery, uint32_t queryCount,
                                          MVKSmallVector<MVKActivatedQuery, kMVKDefaultQueryCount>& out) {
    lock_guard<mutex> lock(_availabilityLock);
    clampQueryRange(firstQuery, queryCount);
    uint32_t endQuery = firstQuery + queryCount;
    out.reserve(out.size() + queryCount);
    for (uint32_t query = firstQuery; query < endQuery; query++) {
        out.push_back({ query, _queryGenerations[query] });
    }
}

// Mark queries as available
void MVKQueryPool::finishQueries(MVKArrayRef<const MVKActivatedQuery> queries) {
    lock_guard<mutex> lock(_availabilityLock);
    for (const auto& aq : queries) {
        if (aq.query < _availability.size() &&
            aq.generation == _queryGenerations[aq.query] &&
            _availability[aq.query] == DeviceAvailable) {
            _availability[aq.query] = Available;
        }
    }
    _availabilityBlocker.notify_all();      // Predicate of each wait() call will check whether all required queries are available
}

void MVKQueryPool::resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) {
    lock_guard<mutex> lock(_availabilityLock);
    // Unclamped, this loop is an out-of-bounds WRITE into _availability for any range past the
    // pool (MVKSmallVector::operator[] forwards to a bare ptr[i]), and `firstQuery + queryCount`
    // is itself a wrapping uint32_t sum. clampQueryRange() makes both total — see its header.
    clampQueryRange(firstQuery, queryCount);
    uint32_t endQuery = firstQuery + queryCount;
    for (uint32_t query = firstQuery; query < endQuery; query++) {
        _availability[query] = Initial;
        _queryGenerations[query]++;
    }
}

VkResult MVKQueryPool::getResults(uint32_t firstQuery,
								  uint32_t queryCount,
								  size_t dataSize,
								  void* pData,
								  VkDeviceSize stride,
								  VkQueryResultFlags flags) {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }

	VkResult rqstRslt = VK_SUCCESS;
	// the TS observation record is FORMATTED under the lock (it reads _availability) and
	// WRITTEN after the scope below closes. _availabilityLock is also taken from a Metal
	// completion-handler thread (writeHostResults(), below), so an fopen()/fprintf()/fclose()
	// held across it parks that thread on a file for an unbounded time. Capture under the lock,
	// emit after it — the shape MVKDevice.mm's ADRMAP emitter established.
	std::string obsRecord;
	{
		unique_lock<mutex> lock(_availabilityLock);

		// Queries beyond the pool are invalid usage, but indexing _availability (and the source
		// data) past the end would turn an app bug into a driver crash. Clamp instead.
		firstQuery = min(firstQuery, (uint32_t)_availability.size());
		queryCount = min(queryCount, (uint32_t)_availability.size() - firstQuery);
		uint32_t endQuery = firstQuery + queryCount;

		if (mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_WAIT_BIT)) {
			_availabilityBlocker.wait(lock, [this, firstQuery, endQuery]{
				return areQueriesHostAvailable(firstQuery, endQuery);
			});
		}

		@autoreleasepool {
			NSData* srcData = getQuerySourceData(firstQuery, queryCount);
			uintptr_t pDstData = (uintptr_t)pData;
			for (uint32_t query = firstQuery; query < endQuery; query++, pDstData += stride) {
				VkResult qryRslt = getResult(query, srcData, firstQuery, (void*)pDstData, flags);
				if (rqstRslt == VK_SUCCESS) { rqstRslt = qryRslt; }
			}
			noteResultsRead(firstQuery, queryCount, srcData, obsRecord);
		}
	}
	mvkQueryPoolObsEmit(obsRecord);		// outside the lock scope; see above
	return rqstRslt;
}

// Applies the same per-query formatting as getResults(), straight into mapped destination
// memory. Runs on a Metal completion-handler thread, so it takes _availabilityLock exactly
// as getResults() does. The caller guarantees the queries are already finished.
void MVKQueryPool::writeHostResults(uint32_t firstQuery,
									uint32_t queryCount,
									id<MTLBuffer> destMTLBuffer,
									NSUInteger destOffset,
									VkDeviceSize stride,
									VkQueryResultFlags flags) {
	if (_device->getConfigurationResult() != VK_SUCCESS) { return; }

	void* pBase = destMTLBuffer.contents;
	if ( !pBase ) { return; }		// MTLStorageModePrivate: not host-writable

	lock_guard<mutex> lock(_availabilityLock);

	firstQuery = min(firstQuery, (uint32_t)_availability.size());
	queryCount = min(queryCount, (uint32_t)_availability.size() - firstQuery);

	// Clamp to the destination allocation. The GPU path this replaces wrote through Metal,
	// which bounds the write to the buffer; a host memcpy does not, so an app that passes a
	// destOffset/stride pair overrunning its own buffer would corrupt heap PAST it rather
	// than committing ordinary invalid usage. Writes are dropped, never truncated mid-result.
	size_t elemSize = mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_64_BIT) ? sizeof(uint64_t) : sizeof(uint32_t);
	size_t rsltSize = (_queryElementCount + (mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? 1 : 0)) * elemSize;
	NSUInteger destLen = destMTLBuffer.length;
	if (destOffset > destLen || destLen - destOffset < rsltSize) { return; }
	// Room for the last result is destOffset + (n-1)*stride + rsltSize <= destLen.
	VkDeviceSize slack = (destLen - destOffset) - rsltSize;
	uint32_t maxQueries = stride ? (uint32_t)min<VkDeviceSize>(slack / stride + 1, UINT32_MAX) : 1;
	queryCount = min(queryCount, maxQueries);
	if (queryCount == 0) { return; }

	uint32_t endQuery = firstQuery + queryCount;

	@autoreleasepool {
		NSData* srcData = getQuerySourceData(firstQuery, queryCount);
		uintptr_t pDstData = (uintptr_t)pBase + destOffset;
		for (uint32_t query = firstQuery; query < endQuery; query++, pDstData += stride) {
			getResult(query, srcData, firstQuery, (void*)pDstData, flags);
		}
	}
}

bool MVKQueryPool::areQueriesDeviceAvailable(uint32_t firstQuery, uint32_t endQuery) {
    for (uint32_t query = firstQuery; query < endQuery; query++) {
        if ( _availability[query] < DeviceAvailable ) { return false; }
    }
    return true;
}

// Returns whether any queries between the start (inclusive) and end (exclusive) queries,
// that were encoded to be written to by an earlier EndQuery or Timestamp command, are now available.
// Queries that were not encoded to be written, will be in Initial state.
// Queries that were encoded to be written, and are available, will be in Available state.
// Queries that were encoded to be written, but are not available, will be in DeviceAvailable state.
bool MVKQueryPool::areQueriesHostAvailable(uint32_t firstQuery, uint32_t endQuery) {
    // If we lost the device, stop waiting immediately.
    if (_device->getConfigurationResult() != VK_SUCCESS) { return true; }
    for (uint32_t query = firstQuery; query < endQuery; query++) {
        if (_availability[query] == DeviceAvailable) { return false; }
    }
    return true;
}

VkResult MVKQueryPool::getResult(uint32_t query, NSData* srcData, uint32_t srcDataQueryOffset, void* pDstData, VkQueryResultFlags flags) {

	if (_device->getConfigurationResult() != VK_SUCCESS) { return _device->getConfigurationResult(); }

	// The source data may be nil, or cover fewer queries than requested — e.g.
	// -[MTLCounterSampleBuffer resolveCounterRange:] when part of the range is still
	// unresolved. A query whose slot lies beyond the returned data is reported unavailable
	// rather than read through a nil or short buffer, which crashed apps that poll
	// timestamp pairs without waiting. See internal architecture.
	bool hasSrcData = ((size_t)(query - srcDataQueryOffset + 1) * _queryElementCount * sizeof(uint64_t)) <= srcData.length;
	bool isAvailable = hasSrcData && _availability[query] == Available;
	bool shouldOutput = hasSrcData && (_availability[query] == Available ||
									   mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_PARTIAL_BIT));
	bool shouldOutput64Bit = mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_64_BIT);

	// Output the results of this query. Source data holds _queryElementCount 64-bit values per query.
	if (shouldOutput) {
		const uint64_t* pSrcVals = &((const uint64_t*)srcData.bytes)[(query - srcDataQueryOffset) * _queryElementCount];
		for (uint32_t elem = 0; elem < _queryElementCount; elem++) {
			if (shouldOutput64Bit) {
				((uint64_t*)pDstData)[elem] = pSrcVals[elem];
			} else {
				((uint32_t*)pDstData)[elem] = (uint32_t)pSrcVals[elem];
			}
		}
	}

	// If requested, output the availability bit
	if (mvkAreAllFlagsEnabled(flags, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)) {
		if (shouldOutput64Bit) {
			uintptr_t pAvailability = (uintptr_t)pDstData + (_queryElementCount * sizeof(uint64_t));
			*(uint64_t*)pAvailability = isAvailable;
		} else {
			uintptr_t pAvailability = (uintptr_t)pDstData + (_queryElementCount * sizeof(uint32_t));
			*(uint32_t*)pAvailability = isAvailable;
		}
	}

	return shouldOutput ? VK_SUCCESS : VK_NOT_READY;
}

void MVKQueryPool::encodeCopyResults(MVKCommandEncoder* cmdEncoder,
									 uint32_t firstQuery,
									 uint32_t queryCount,
									 MVKBuffer* destBuffer,
									 VkDeviceSize destOffset,
									 VkDeviceSize stride,
									 VkQueryResultFlags flags) {

	// Clamp before anything indexes or offsets by these — the availability bind below reads
	// _availability.data() + firstQuery for availCount entries, and an unclamped firstQuery makes
	// `_availability.size() - firstQuery` underflow to ~2^64, so std::min() picks queryCount and
	// the out-of-bounds read is copied straight into a GPU-visible Metal buffer.
	clampQueryRange(firstQuery, queryCount);
	if (queryCount == 0) { return; }

	// If this asked for 64-bit results with no availability and packed stride, then we can do
	// a straight copy. Otherwise, we need a shader.
	if (mvkIsAnyFlagEnabled(flags, VK_QUERY_RESULT_64_BIT) &&
		!mvkIsAnyFlagEnabled(flags, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) &&
		stride == _queryElementCount * sizeof(uint64_t) &&
		areQueriesDeviceAvailable(firstQuery, firstQuery + queryCount)) {

		encodeDirectCopyResults(cmdEncoder, firstQuery, queryCount, destBuffer, destOffset, stride);
		// TODO: In the case where none of the queries is ready, we can fill with 0.
	} else {
		id<MTLComputePipelineState> mtlCopyResultsState = cmdEncoder->getCommandEncodingPool()->getCmdCopyQueryPoolResultsMTLComputePipelineState();
		MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
		id<MTLComputeCommandEncoder> mtlComputeCmdEnc = encodeComputeCopyResults(cmdEncoder, firstQuery, queryCount, 0);
		state.bindPipeline(mtlComputeCmdEnc, mtlCopyResultsState);
		state.bindBuffer(mtlComputeCmdEnc, destBuffer->getMTLBuffer(), destBuffer->getMTLBufferOffset() + destOffset, 1);
		state.bindStructBytes(mtlComputeCmdEnc, &stride,     2);
		state.bindStructBytes(mtlComputeCmdEnc, &queryCount, 3);
		state.bindStructBytes(mtlComputeCmdEnc, &flags,      4);
		state.bindStructBytes(mtlComputeCmdEnc, &_queryElementCount, 6);
		_availabilityLock.lock();
		// The kernel's thread index is relative to firstQuery (its src buffer is bound at
		// firstQuery's offset), so the availability array must start there too; it reads only
		// queryCount entries, so bind only those rather than the pool's whole tail.
		size_t availCount = std::min<size_t>(queryCount, _availability.size() - firstQuery);
		cmdEncoder->setComputeBytes(mtlComputeCmdEnc, _availability.data() + firstQuery, availCount * sizeof(Status), 5);
		_availabilityLock.unlock();

		// Run one thread per query. Try to fill up a subgroup.
		NSUInteger threadCount = NSUInteger(queryCount);
		NSUInteger threadExecutionWidth = mtlCopyResultsState.threadExecutionWidth;
		NSUInteger tgWidth = min(threadCount, threadExecutionWidth);
		NSUInteger tgCount = threadCount / threadExecutionWidth;
		if(threadCount > (tgCount * threadExecutionWidth)) tgCount++;	// Round up

		[mtlComputeCmdEnc dispatchThreadgroups: MTLSizeMake(tgCount, 1, 1)
						 threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
	}
}

// If this asked for 64-bit results with no availability and packed stride, then we can do a straight copy.
void MVKQueryPool::encodeDirectCopyResults(MVKCommandEncoder* cmdEncoder,
									 uint32_t firstQuery,
									 uint32_t queryCount,
									 MVKBuffer* destBuffer,
									 VkDeviceSize destOffset,
									 VkDeviceSize stride) {

	id<MTLBlitCommandEncoder> mtlBlitCmdEnc = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseCopyQueryPoolResults);
	NSUInteger srcOffset;
	id<MTLBuffer> srcBuff = getResultBuffer(cmdEncoder, firstQuery, queryCount, srcOffset);
	[mtlBlitCmdEnc copyFromBuffer: srcBuff
					 sourceOffset: srcOffset
						 toBuffer: destBuffer->getMTLBuffer()
				destinationOffset: destBuffer->getMTLBufferOffset() + destOffset
							 size: stride * queryCount];
}

void MVKQueryPool::encodeResetBufferRange(MVKCommandEncoder* cmdEncoder,
										  id<MTLBuffer> dstMTLBuff,
										  NSUInteger loOffset,
										  size_t byteCount) {
	if (!dstMTLBuff || byteCount == 0) { return; }

	if ((loOffset & 3u) == 0 && cmdEncoder->canInlineComputeQueryReset(byteCount)) {
		id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getCmdFillBufferMTLComputePipelineState();
		if (cps) {
			id<MTLComputeCommandEncoder> mtlComputeEnc = cmdEncoder->prepareInlineComputeQueryReset();
			MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
			state.bindPipeline(mtlComputeEnc, cps);
			state.bindBuffer(mtlComputeEnc, dstMTLBuff, loOffset, 0);
			uint32_t fillValue = 0u;
			state.bindStructBytes(mtlComputeEnc, &fillValue, 1);

			NSUInteger wordCount = byteCount >> 2;
			NSUInteger tgWidth = std::min<NSUInteger>(cps.maxTotalThreadsPerThreadgroup,
													  cmdEncoder->getMTLDevice().maxThreadsPerThreadgroup.width);
			if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
				NSUInteger grpWidth = std::min<NSUInteger>(wordCount, tgWidth);
				[mtlComputeEnc dispatchThreads: MTLSizeMake(wordCount, 1, 1)
						 threadsPerThreadgroup: MTLSizeMake(grpWidth, 1, 1)];
			} else {
				NSUInteger tgCount = wordCount / tgWidth;
				if (tgCount > 0) {
					[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(tgCount, 1, 1)
								  threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
				}
				NSUInteger remainderWordCount = wordCount % tgWidth;
				if (remainderWordCount > 0) {
					if (tgCount > 0) {
						state.bindBuffer(mtlComputeEnc, dstMTLBuff, loOffset + tgCount * tgWidth * sizeof(fillValue), 0);
					}
					[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
								  threadsPerThreadgroup: MTLSizeMake(remainderWordCount, 1, 1)];
				}
			}
			if ( !mvkQueryTestInlineKeepDescSetBits() ) {
				state._exists.descriptorSetData.clear(0);
				state._exists.descriptorSetData.clear(1);
			}
			return;
		}
	}

	id<MTLBlitCommandEncoder> blitEncoder = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseResetQueryPool);
	[blitEncoder fillBuffer: dstMTLBuff
					  range: NSMakeRange(loOffset, byteCount)
					  value: 0];
}

bool MVKQueryPool::deferCopyResultsIfUnavailable(uint32_t firstQuery,
												 uint32_t queryCount,
												 MVKBuffer* destBuffer,
												 VkDeviceSize destOffset,
												 VkDeviceSize stride,
												 VkQueryResultFlags flags) {
	// the caller used to pass an unclamped `first + count`, a uint32_t sum that wraps, into a
	// loop that indexes _availability with no bound. Clamped, the sum is at most the pool size.
	clampQueryRange(firstQuery, queryCount);

	if (mvkQueryTestUnlockedDefer()) {		// the shape (see the knob): check, THEN defer
		if (areQueriesDeviceAvailable(firstQuery, firstQuery + queryCount)) { return false; }
		mvkQueryTestDeferWindow();
		lock_guard<mutex> copyLock(_deferredCopiesLock);
		_deferredCopies.push_back({firstQuery, queryCount, destBuffer, destOffset, stride, flags});
		return true;
	}

	// The same lock order as endQuery(): _availabilityLock, then _deferredCopiesLock.
	lock_guard<mutex> lock(_availabilityLock);
	if (areQueriesDeviceAvailable(firstQuery, firstQuery + queryCount)) { return false; }
	mvkQueryTestDeferWindow();				// a no-op unless the test knob is armed
	lock_guard<mutex> copyLock(_deferredCopiesLock);
	_deferredCopies.push_back({firstQuery, queryCount, destBuffer, destOffset, stride, flags});
	return true;
}


#pragma mark -
#pragma mark MVKOcclusionQueryPool

void MVKOcclusionQueryPool::propagateDebugName() { setMetalObjectDebugLabel(_visibilityResultMTLBuffer); }

void MVKOcclusionQueryPool::beginQuery(uint32_t query, VkQueryControlFlags flags, MVKCommandEncoder* cmdEncoder) {
    MVKQueryPool::beginQuery(query, flags, cmdEncoder);
    cmdEncoder->beginOcclusionQuery(this, query, flags);
}

void MVKOcclusionQueryPool::endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) {
    cmdEncoder->endOcclusionQuery(this, query);
    MVKQueryPool::endQuery(query, cmdEncoder);
}

void MVKOcclusionQueryPool::resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) {
    // Clamp BEFORE the base call and before any offset arithmetic: the parameters are by value,
    // so the base's own clamp cannot reach the offsets computed here.
    clampQueryRange(firstQuery, queryCount);
    MVKQueryPool::resetResults(firstQuery, queryCount, cmdEncoder);
    id<MTLBuffer> vizBuff = getVisibilityResultMTLBuffer();
    if ( !vizBuff ) { return; }

    NSUInteger firstOffset = getVisibilityResultOffset(firstQuery);
    NSUInteger lastOffset = getVisibilityResultOffset(firstQuery + queryCount);
    // ⚠ BOTH ends are clamped to the buffer, not just the high one. Clamping only lastOffset
    // and then subtracting an unclamped firstOffset underflows NSUInteger to ~2^64 whenever
    // firstOffset exceeds the buffer (a nil buffer's length is 0, and an allocation may be
    // shorter than the pool's nominal extent), which is an unbounded memset from a valid
    // pointer. The subtraction below cannot underflow for any input.
    NSUInteger buffLen = vizBuff.length;
    NSUInteger loOffset = std::min(firstOffset, buffLen);
    size_t byteCount = std::min(lastOffset, buffLen) - loOffset;
    if (byteCount == 0) { return; }
    if (cmdEncoder) {
        encodeResetBufferRange(cmdEncoder, vizBuff, loOffset, byteCount);
    } else {  // Host-side reset
        mvkClear((char *)[vizBuff contents] + loOffset, byteCount);
    }
}

NSData* MVKOcclusionQueryPool::getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) {
	id<MTLBuffer> vizBuff = getVisibilityResultMTLBuffer();
	// A nil buffer (allocation failure) must not become a garbage non-nil pointer below;
	// getResult() treats nil source data as "results unavailable".
	if ( !vizBuff ) { return nil; }
	return [NSData dataWithBytesNoCopy: (void*)((uintptr_t)vizBuff.contents + getVisibilityResultOffset(firstQuery))
	                            length: queryCount * kMVKQuerySlotSizeInBytes
	                      freeWhenDone: false];
}

id<MTLBuffer> MVKOcclusionQueryPool::getResultBuffer(MVKCommandEncoder*, uint32_t firstQuery, uint32_t, NSUInteger& offset) {
	offset = getVisibilityResultOffset(firstQuery);
	return getVisibilityResultMTLBuffer();
}

id<MTLComputeCommandEncoder> MVKOcclusionQueryPool::encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t, uint32_t index) {
	id<MTLComputeCommandEncoder> mtlCmdEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyQueryPoolResults);
	cmdEncoder->getMtlCompute().bindBuffer(mtlCmdEnc, getVisibilityResultMTLBuffer(), getVisibilityResultOffset(firstQuery), index);
	return mtlCmdEnc;
}

void MVKOcclusionQueryPool::beginQueryAddedTo(uint32_t query, MVKCommandBuffer* cmdBuffer) {
	cmdBuffer->_needsVisibilityResultMTLBuffer = true;
}


#pragma mark Construction

MVKOcclusionQueryPool::MVKOcclusionQueryPool(MVKDevice* device,
                                             const VkQueryPoolCreateInfo* pCreateInfo) : MVKQueryPool(device, pCreateInfo, 1) {
	// This buffer isn't directly used for queries, so it doesn't matter how big it is
	VkDeviceSize reqBuffLen = (VkDeviceSize)pCreateInfo->queryCount * kMVKQuerySlotSizeInBytes;

	MTLResourceOptions mtlBuffOpts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache;
	_visibilityResultMTLBuffer = [getMTLDevice() newBufferWithLength: reqBuffLen options: mtlBuffOpts];     // retained
	if ( !_visibilityResultMTLBuffer ) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateQueryPool: Could not allocate %llu bytes for occlusion query results.", reqBuffLen));
		return;
	}
	[_visibilityResultMTLBuffer setLabel:@"Occlusion Query Result Buffer"];
}

MVKOcclusionQueryPool::~MVKOcclusionQueryPool() {
    [_visibilityResultMTLBuffer release];
};


#pragma mark -
#pragma mark MVKAccelerationStructureQueryPool

void MVKAccelerationStructureQueryPool::propagateDebugName() { setMetalObjectDebugLabel(_resultsMTLBuffer); }

void MVKAccelerationStructureQueryPool::resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) {
	// Clamp BEFORE the base call and before any offset arithmetic — see the occlusion pool's
	// override for why clamping only the high end underflows the host-reset byte count.
	clampQueryRange(firstQuery, queryCount);
	MVKQueryPool::resetResults(firstQuery, queryCount, cmdEncoder);
	if ( !_resultsMTLBuffer ) { return; }

	NSUInteger firstOffset = getResultOffset(firstQuery);
	NSUInteger lastOffset = getResultOffset(firstQuery + queryCount);
	NSUInteger buffLen = _resultsMTLBuffer.length;
	NSUInteger loOffset = std::min(firstOffset, buffLen);
	size_t byteCount = std::min(lastOffset, buffLen) - loOffset;
	if (byteCount == 0) { return; }
	if (cmdEncoder) {
		encodeResetBufferRange(cmdEncoder, _resultsMTLBuffer, loOffset, byteCount);
	} else {  // Host-side reset
		mvkClear((char*)[_resultsMTLBuffer contents] + loOffset, byteCount);
	}
}

NSData* MVKAccelerationStructureQueryPool::getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) {
	if ( !_resultsMTLBuffer ) { return nil; }	// nil-safe: getResult() reports unavailable
	return [NSData dataWithBytesNoCopy: (void*)((uintptr_t)_resultsMTLBuffer.contents + getResultOffset(firstQuery))
								length: queryCount * kMVKQuerySlotSizeInBytes
						  freeWhenDone: false];
}

id<MTLBuffer> MVKAccelerationStructureQueryPool::getResultBuffer(MVKCommandEncoder*, uint32_t firstQuery, uint32_t, NSUInteger& offset) {
	offset = getResultOffset(firstQuery);
	return _resultsMTLBuffer;
}

id<MTLComputeCommandEncoder> MVKAccelerationStructureQueryPool::encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t, uint32_t index) {
	id<MTLComputeCommandEncoder> mtlCmdEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyQueryPoolResults);
	cmdEncoder->getMtlCompute().bindBuffer(mtlCmdEnc, _resultsMTLBuffer, getResultOffset(firstQuery), index);
	return mtlCmdEnc;
}


#pragma mark Construction

MVKAccelerationStructureQueryPool::MVKAccelerationStructureQueryPool(MVKDevice* device,
																	 const VkQueryPoolCreateInfo* pCreateInfo) : MVKQueryPool(device, pCreateInfo, 1) {
	VkDeviceSize reqBuffLen = (VkDeviceSize)pCreateInfo->queryCount * kMVKQuerySlotSizeInBytes;

	MTLResourceOptions mtlBuffOpts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache;
	_resultsMTLBuffer = [getMTLDevice() newBufferWithLength: reqBuffLen options: mtlBuffOpts];     // retained
	if ( !_resultsMTLBuffer ) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateQueryPool: Could not allocate %llu bytes for acceleration-structure query results.", reqBuffLen));
		return;
	}
	[_resultsMTLBuffer setLabel: @"Acceleration Structure Query Result Buffer"];
}

MVKAccelerationStructureQueryPool::~MVKAccelerationStructureQueryPool() {
	[_resultsMTLBuffer release];
}


#pragma mark -
#pragma mark MVKTransformFeedbackQueryPool

void MVKTransformFeedbackQueryPool::propagateDebugName() { setMetalObjectDebugLabel(_resultsMTLBuffer); }

void MVKTransformFeedbackQueryPool::beginQuery(uint32_t query, VkQueryControlFlags flags, MVKCommandEncoder* cmdEncoder) {
	MVKQueryPool::beginQuery(query, flags, cmdEncoder);
	cmdEncoder->beginXfbStreamQuery(this, query);
}

void MVKTransformFeedbackQueryPool::endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->endXfbStreamQuery();
	MVKQueryPool::endQuery(query, cmdEncoder);
}

void MVKTransformFeedbackQueryPool::resetResults(uint32_t firstQuery, uint32_t queryCount, MVKCommandEncoder* cmdEncoder) {
	// Clamp BEFORE the base call and before any offset arithmetic — see the occlusion pool's
	// override. ⚠ The nil-buffer guard below was written FOR the underflow this clamp closes, and
	// clamped the wrong operand: it stopped a length-0 buffer but not a firstOffset past a
	// non-nil one. Both are needed; neither replaces the other.
	clampQueryRange(firstQuery, queryCount);
	MVKQueryPool::resetResults(firstQuery, queryCount, cmdEncoder);
	// A pool whose creation failed (feature not enabled, or allocation failure) has no results
	// buffer; a nil buffer's length of 0 would otherwise underflow the host-reset byte count.
	if ( !_resultsMTLBuffer ) { return; }

	NSUInteger firstOffset = getResultOffset(firstQuery);
	NSUInteger lastOffset = getResultOffset(firstQuery + queryCount);
	NSUInteger buffLen = _resultsMTLBuffer.length;
	NSUInteger loOffset = std::min(firstOffset, buffLen);
	size_t byteCount = std::min(lastOffset, buffLen) - loOffset;
	if (byteCount == 0) { return; }
	if (cmdEncoder) {
		encodeResetBufferRange(cmdEncoder, _resultsMTLBuffer, loOffset, byteCount);
	} else {  // Host-side reset
		mvkClear((char*)[_resultsMTLBuffer contents] + loOffset, byteCount);
	}
}

NSData* MVKTransformFeedbackQueryPool::getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) {
	// A pool whose creation failed (feature not enabled, or allocation failure) has no
	// results buffer; nil-safe like resetResults() above.
	if ( !_resultsMTLBuffer ) { return nil; }
	return [NSData dataWithBytesNoCopy: (void*)((uintptr_t)_resultsMTLBuffer.contents + getResultOffset(firstQuery))
								length: queryCount * kQueryElementCount * kMVKQuerySlotSizeInBytes
						  freeWhenDone: false];
}

id<MTLBuffer> MVKTransformFeedbackQueryPool::getResultBuffer(MVKCommandEncoder*, uint32_t firstQuery, uint32_t, NSUInteger& offset) {
	offset = getResultOffset(firstQuery);
	return _resultsMTLBuffer;
}

id<MTLComputeCommandEncoder> MVKTransformFeedbackQueryPool::encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t, uint32_t index) {
	id<MTLComputeCommandEncoder> mtlCmdEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyQueryPoolResults);
	cmdEncoder->getMtlCompute().bindBuffer(mtlCmdEnc, _resultsMTLBuffer, getResultOffset(firstQuery), index);
	return mtlCmdEnc;
}


#pragma mark Construction

MVKTransformFeedbackQueryPool::MVKTransformFeedbackQueryPool(MVKDevice* device,
															 const VkQueryPoolCreateInfo* pCreateInfo) : MVKQueryPool(device, pCreateInfo, kQueryElementCount) {
	if ( !getEnabledTransformFeedbackFeatures().transformFeedback ) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateQueryPool: VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT requires the transformFeedback feature to be enabled."));
		_resultsMTLBuffer = nil;
		return;
	}

	VkDeviceSize reqBuffLen = (VkDeviceSize)pCreateInfo->queryCount * kQueryElementCount * kMVKQuerySlotSizeInBytes;

	MTLResourceOptions mtlBuffOpts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache;
	_resultsMTLBuffer = [getMTLDevice() newBufferWithLength: reqBuffLen options: mtlBuffOpts];     // retained
	if ( !_resultsMTLBuffer ) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateQueryPool: Could not allocate %llu bytes for transform-feedback query results.", reqBuffLen));
		return;
	}
	[_resultsMTLBuffer setLabel: @"Transform Feedback Query Result Buffer"];
}

MVKTransformFeedbackQueryPool::~MVKTransformFeedbackQueryPool() {
	[_resultsMTLBuffer release];
}


#pragma mark -
#pragma mark MVKGPUCounterQueryPool

MVKGPUCounterQueryPool::MVKGPUCounterQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo) :
	MVKQueryPool(device, pCreateInfo, 1), _mtlCounterBuffer(nil) {}

// To establish the Metal counter sample buffer, this must be called from the construtors
// of subclasses, because the type of MTLCounterSet is determined by the subclass.
void MVKGPUCounterQueryPool::initMTLCounterSampleBuffer(const VkQueryPoolCreateInfo* pCreateInfo,
														id<MTLCounterSet> mtlCounterSet,
														const char* queryTypeName) {
	if ( !mtlCounterSet ) { return; }

	@autoreleasepool {
		MTLCounterSampleBufferDescriptor* tsDesc = [[[MTLCounterSampleBufferDescriptor alloc] init] autorelease];
		tsDesc.counterSet = mtlCounterSet;
		tsDesc.storageMode = MTLStorageModeShared;
		tsDesc.sampleCount = pCreateInfo->queryCount;

		NSError* err = nil;
		_mtlCounterBuffer = [getMTLDevice() newCounterSampleBufferWithDescriptor: tsDesc error: &err];
		if (err) {
			reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
						"Could not create MTLCounterSampleBuffer of size %llu, for %d queries, in query pool of type %s. Reverting to emulated behavior. (Error code %li): %s",
						(VkDeviceSize)pCreateInfo->queryCount * kMVKQuerySlotSizeInBytes, pCreateInfo->queryCount, queryTypeName, (long)err.code, err.localizedDescription.UTF8String);
		} else if (getMVKConfig().performanceTracking) {
			// Round-8 device-loss attribution: an in-flight sample blit references
			// this buffer from an unretained-references CB, so a pool destroyed
			// mid-flight is a use-after-free candidate. Correlate these lines
			// against the loss timestamp.
			MVKLogInfo("[r8-qpool] created counter pool %p (buffer %p, %u queries, %s)",
					   this, _mtlCounterBuffer, pCreateInfo->queryCount, queryTypeName);
		}
	}
};

MVKGPUCounterQueryPool::~MVKGPUCounterQueryPool() {
	if (_mtlCounterBuffer && getMVKConfig().performanceTracking) {
		MVKLogInfo("[r8-qpool] destroying counter pool %p (buffer %p)", this, _mtlCounterBuffer);
	}
	[_mtlCounterBuffer release];
}


#pragma mark -
#pragma mark MVKTimestampQueryPool

void MVKTimestampQueryPool::endQuery(uint32_t query, MVKCommandEncoder* cmdEncoder) {
	endQuery(query, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cmdEncoder);
}

void MVKTimestampQueryPool::endQuery(uint32_t query, VkPipelineStageFlags2 stage, MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->markTimestamp(this, query, stage);
	MVKQueryPool::endQuery(query, cmdEncoder);
}

// TS record: what the APP sees as GPU time. The id Tech overlay's "GPU %" is
// computed from vkCmdWriteTimestamp results, and on Apple GPUs this driver can only sample
// timestamps at Metal ENCODER boundaries — every stamp is deferred to the end of the encoder
// batch that was open (MVKCommandEncoder::encodeTimestampStageCounterSamples), so a frame
// bracket can systematically under-cover the GPU work (its start stamp lands after the first
// batch; work in command buffers outside the bracket never counts). To compare the app's number
// against the GPU-timeline truth (MST busy per frame) on the same window, every read of a
// timestamp pool with >= 2 available stamps logs the span it returned. Same key as P/F/X:
// MVK_PRESENT_OBS_FILE; rate-limited to 32 lines per 100 ms so a per-pass poller cannot flood
// the log.
//   TS t=<runtime ns> tid= pool=%p first= n= avail= min=<ns> max=<ns> span_ms=
void MVKTimestampQueryPool::noteResultsRead(uint32_t firstQuery, uint32_t queryCount, NSData* srcData, std::string& obsOut) {
	const char* obsPath = mvkQueryPoolObsPath();
	if ( !obsPath || queryCount < 2 || !srcData ) { return; }
	uint64_t nowNs = mvkGetRuntimeNanoseconds();
	static std::atomic<uint64_t> bucketMs{0};
	static std::atomic<uint32_t> bucketCount{0};
	uint64_t nowBucket = nowNs / 100000000ull;			// 100 ms buckets
	if (bucketMs.load(std::memory_order_relaxed) != nowBucket) {
		bucketMs.store(nowBucket, std::memory_order_relaxed);
		bucketCount.store(0, std::memory_order_relaxed);
	}
	if (bucketCount.fetch_add(1, std::memory_order_relaxed) >= 32) { return; }

	const uint64_t* vals = (const uint64_t*)srcData.bytes;
	size_t have = srcData.length / (_queryElementCount * sizeof(uint64_t));
	uint64_t mn = UINT64_MAX, mx = 0;
	uint32_t avail = 0;
	for (uint32_t q = 0; q < queryCount && q < have; q++) {
		if (_availability[firstQuery + q] != Available) { continue; }
		uint64_t v = vals[q * _queryElementCount];
		if ( !v ) { continue; }
		mn = std::min(mn, v);
		mx = std::max(mx, v);
		avail++;
	}
	if (avail < 2) { return; }
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
	char line[256];
	int n = snprintf(line, sizeof(line),
					 "TS t=%llu tid=%llu pool=%p first=%u n=%u avail=%u min=%llu max=%llu span_ms=%.3f\n",
					 (unsigned long long)nowNs, (unsigned long long)tid, (void*)this, firstQuery, queryCount, avail,
					 (unsigned long long)mn, (unsigned long long)mx, (double)(mx - mn) / 1.0e6);
	// Reserve the newline; see the width-probe emitter in MVKPipeline.mm.
	if (n > 0) { obsOut.append(line, (size_t)std::min(n, (int)sizeof(line) - 1));
	            if (obsOut.empty() || obsOut[obsOut.size() - 1] != '\n') { obsOut += '\n'; } }
}

// If not using MTLCounterSampleBuffer, update timestamp values, then mark queries as available
void MVKTimestampQueryPool::finishQueries(MVKArrayRef<const MVKActivatedQuery> queries) {
	if ( !_mtlCounterBuffer ) {
		uint64_t ts = mvkGetElapsedNanoseconds();
		lock_guard<mutex> lock(_availabilityLock);
		for (const auto& aq : queries) {
			if (aq.query < _availability.size() &&
				aq.generation == _queryGenerations[aq.query] &&
				_availability[aq.query] == DeviceAvailable) {
				_timestamps[aq.query] = ts;
				_availability[aq.query] = Available;
			}
		}
		_availabilityBlocker.notify_all();
		return;
	}
	MVKQueryPool::finishQueries(queries);
}

NSData* MVKTimestampQueryPool::getQuerySourceData(uint32_t firstQuery, uint32_t queryCount) {
	if (_mtlCounterBuffer) {
		return [_mtlCounterBuffer resolveCounterRange: NSMakeRange(firstQuery, queryCount)];
	} else {
		return [NSData dataWithBytesNoCopy: (void*)&_timestamps[firstQuery]
									length: queryCount * kMVKQuerySlotSizeInBytes
							  freeWhenDone: false];
	}
}

// Same fallback-only role as encodeComputeCopyResults() above. ⚠ This override must exist:
// MVKQueryPool::encodeDirectCopyResults() sources its bytes from getResultBuffer(), which for
// this pool memcpy's from _timestamps -- EMPTY whenever a counter buffer is in use, so letting
// the base run for a counter pool reads off the end of an empty vector.
void MVKTimestampQueryPool::encodeDirectCopyResults(MVKCommandEncoder* cmdEncoder,
													uint32_t firstQuery,
													uint32_t queryCount,
													MVKBuffer* destBuffer,
													VkDeviceSize destOffset,
													VkDeviceSize stride) {
	if (_mtlCounterBuffer) {
		id<MTLBlitCommandEncoder> mtlBlitCmdEnc = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseCopyQueryPoolResults);
		[mtlBlitCmdEnc resolveCounters: _mtlCounterBuffer
							   inRange: NSMakeRange(firstQuery,  queryCount)
					 destinationBuffer: destBuffer->getMTLBuffer()
					 destinationOffset: destBuffer->getMTLBufferOffset() + destOffset];
	} else {
		MVKQueryPool::encodeDirectCopyResults(cmdEncoder, firstQuery, queryCount, destBuffer, destOffset, stride);
	}
}

// Apple Silicon samples Vulkan timestamps at Metal STAGE boundaries into an
// MTLCounterSampleBuffer (MVKCommandEncoder::encodeTimestampStageCounterSamples). Such a
// sample is NOT observable by a GPU-side -[MTLBlitCommandEncoder resolveCounters:] until the
// command buffer that took it has COMPLETED -- measured on Apple Silicon (200 iterations/arm
// x 5 runs):
//
//     same command buffer, MTLFence between        76-197/200 wrong, all stale-by-one
//     same command buffer, plus a real draw       113-185/200 wrong
//     next command buffer, committed back-to-back  54-189/200 wrong
//     next command buffer, AFTER completion             0/200, all five runs
//
// ⚠ The failure RATES above swing run to run and their ordering does not reproduce; what
// does reproduce is that no non-waiting arrangement is ever reliable and that waiting for
// completion is always clean. Do not read a mechanism out of one run's ordering.
//
// So an in-command-buffer resolve returns the PREVIOUS submission's timestamps, or zeros on
// a pool's first use. No encoder-level ordering can repair that: the samples are published at
// command buffer completion, and a fence orders execution, not publication. (e1d833a7 added
// waitForFence: guards around the resolve for exactly this symptom; they only moved the
// failure rate, and have been removed as ineffective.)
//
// The destination write is therefore deferred to a completion handler, where the data does
// exist and the host resolve path -- the same one vkGetQueryPoolResults() uses, which was
// correct on every one of those iterations -- can produce it.
//
// Residual, deliberately not papered over: a destination in MTLStorageModePrivate memory is
// not host-writable, so writeHostResults() cannot land it; and an app that reads the
// destination from the GPU LATER IN THE SAME command buffer sees the write arrive too late.
// Both cases produce stale data today as well, so this is strictly an improvement, not a
// regression. Registered in internal architecture.
void MVKTimestampQueryPool::encodeCopyResults(MVKCommandEncoder* cmdEncoder,
											  uint32_t firstQuery,
											  uint32_t queryCount,
											  MVKBuffer* destBuffer,
											  VkDeviceSize destOffset,
											  VkDeviceSize stride,
											  VkQueryResultFlags flags) {
	if ( !_mtlCounterBuffer || queryCount == 0) {
		MVKQueryPool::encodeCopyResults(cmdEncoder, firstQuery, queryCount, destBuffer, destOffset, stride, flags);
		return;
	}

	// A Private or Memoryless destination has no host-writable mapping, so the deferred write
	// cannot land there. Fall back to the (stale) GPU resolve rather than writing nothing --
	// silence would hang an app that polls the destination for a non-zero availability bit.
	id<MTLBuffer> dstMTLBuff = destBuffer->getMTLBuffer();
	MTLStorageMode dstMode = dstMTLBuff.storageMode;
	if (dstMode == MTLStorageModePrivate || dstMode == MTLStorageModeMemoryless) {
		cmdEncoder->endCurrentMetalEncoding();
		cmdEncoder->flushPendingStageTimestamps();
		MVKQueryPool::encodeCopyResults(cmdEncoder, firstQuery, queryCount, destBuffer, destOffset, stride, flags);
		return;
	}

	cmdEncoder->addPendingQueryHostCopy(this, firstQuery, queryCount, dstMTLBuff,
										destBuffer->getMTLBufferOffset() + destOffset,
										stride, flags);
}

id<MTLBuffer> MVKTimestampQueryPool::getResultBuffer(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, NSUInteger& offset) {
	const MVKMTLBufferAllocation* tempBuff = cmdEncoder->getTempMTLBuffer(queryCount * _queryElementCount * sizeof(uint64_t));
	void* pBuffData = tempBuff->getContents();
	size_t size = queryCount * _queryElementCount * sizeof(uint64_t);
	memcpy(pBuffData, &_timestamps[firstQuery], size);
	offset = tempBuff->_offset;
	return tempBuff->_mtlBuffer;
}

id<MTLComputeCommandEncoder> MVKTimestampQueryPool::encodeComputeCopyResults(MVKCommandEncoder* cmdEncoder, uint32_t firstQuery, uint32_t queryCount, uint32_t index) {
	if (_mtlCounterBuffer) {
		// Reached ONLY for a destination the host cannot write (see encodeCopyResults()).
		// This resolve returns a stale generation, and no in-command-buffer ordering repairs
		// that -- deliberately no fence here, because a fence provably does not help
		//. It is kept because writing nothing is worse: an
		// app polling the destination for a non-zero availability bit would never see one.
		const MVKMTLBufferAllocation* tempBuff = cmdEncoder->getTempMTLBuffer(queryCount * _queryElementCount * sizeof(uint64_t));
		id<MTLBlitCommandEncoder> mtlBlitCmdEnc = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseCopyQueryPoolResults);
		[mtlBlitCmdEnc resolveCounters: _mtlCounterBuffer
							   inRange: NSMakeRange(firstQuery,  queryCount)
					 destinationBuffer: tempBuff->_mtlBuffer
					 destinationOffset: tempBuff->_offset];

		id<MTLComputeCommandEncoder> mtlCmdEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyQueryPoolResults);
		cmdEncoder->getMtlCompute().bindBuffer(mtlCmdEnc, tempBuff->_mtlBuffer, tempBuff->_offset, index);
		return mtlCmdEnc;
	}
	// Emulated path: host-held _timestamps, whose bytes already exist at encode time.
	// ⚠ _timestamps is sized ONLY when there is no counter buffer, so the branch above is
	// what keeps this from indexing an empty vector.
	id<MTLComputeCommandEncoder> mtlCmdEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyQueryPoolResults);
	cmdEncoder->setComputeBytes(mtlCmdEnc, &_timestamps[firstQuery], queryCount * _queryElementCount * sizeof(uint64_t), index);
	return mtlCmdEnc;
}


#pragma mark Construction

MVKTimestampQueryPool::MVKTimestampQueryPool(MVKDevice* device, const VkQueryPoolCreateInfo* pCreateInfo) :
	MVKGPUCounterQueryPool(device, pCreateInfo) {

		initMTLCounterSampleBuffer(pCreateInfo, _device->getTimestampMTLCounterSet(), "VK_QUERY_TYPE_TIMESTAMP");

		// If we don't use a MTLCounterSampleBuffer, allocate memory to hold the timestamps.
		if ( !_mtlCounterBuffer ) { _timestamps.resize(pCreateInfo->queryCount, 0); }
}


#pragma mark -
#pragma mark MVKPipelineStatisticsQueryPool

MVKPipelineStatisticsQueryPool::MVKPipelineStatisticsQueryPool(MVKDevice* device,
															   const VkQueryPoolCreateInfo* pCreateInfo) : MVKGPUCounterQueryPool(device, pCreateInfo) {
	if ( !getEnabledFeatures().pipelineStatisticsQuery ) {
		setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateQueryPool: VK_QUERY_TYPE_PIPELINE_STATISTICS is not supported."));
	}
}


#pragma mark -
#pragma mark MVKUnsupportedQueryPool

MVKUnsupportedQueryPool::MVKUnsupportedQueryPool(MVKDevice* device,
												 const VkQueryPoolCreateInfo* pCreateInfo) : MVKQueryPool(device, pCreateInfo, 1) {
	setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateQueryPool: Unsupported query pool type: %d.", pCreateInfo->queryType));
}
