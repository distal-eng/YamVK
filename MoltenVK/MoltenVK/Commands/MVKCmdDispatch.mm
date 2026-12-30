/*
 * MVKCmdDispatch.mm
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
#include "MVKCmdDispatch.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKAccelerationStructure.h"
#include "MVKBuffer.h"
#include "MVKDescriptorSet.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "mvk_datatypes.hpp"
#include <atomic>
#include <mutex>
#include <set>


#pragma mark -
#pragma mark MVKCmdDispatch

VkResult MVKCmdDispatch::setContent(MVKCommandBuffer* cmdBuff,
									uint32_t baseGroupX, uint32_t baseGroupY, uint32_t baseGroupZ,
									uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
	_baseGroupX = baseGroupX;
	_baseGroupY = baseGroupY;
	_baseGroupZ = baseGroupZ;

	_groupCountX = groupCountX;
	_groupCountY = groupCountY;
	_groupCountZ = groupCountZ;

	return VK_SUCCESS;
}

void MVKCmdDispatch::encode(MVKCommandEncoder* cmdEncoder) {
	MTLRegion mtlThreadgroupCount = MTLRegionMake3D(_baseGroupX, _baseGroupY, _baseGroupZ, _groupCountX, _groupCountY, _groupCountZ);
	cmdEncoder->finalizeDispatchState();	// Ensure all updated state has been submitted to Metal
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
	auto* pipeline = cmdEncoder->getComputePipeline();
	if (pipeline->allowsDispatchBase()) {
		// We'll use the stage-input region to pass the base along to the shader.
		// Hopefully Metal won't complain that we didn't set up a stage-input descriptor.
		[mtlEncoder setStageInRegion: mtlThreadgroupCount];
	}
	[mtlEncoder dispatchThreadgroups: mtlThreadgroupCount.size
			   threadsPerThreadgroup: pipeline->getThreadgroupSize()];
	// Long-command-buffer attribution: name the kernel and its launch size (X.d). No-op unless armed.
	cmdEncoder->journalDispatch(pipeline->getShaderHash(), mtlThreadgroupCount.size, pipeline->getThreadgroupSize(), false);
	// Producer attribution: sample every watched indirect-draw count word right after this
	// dispatch, tagged with the shader that just ran. See MVKCommandEncoder::observeProducerDispatch.
	cmdEncoder->observeProducerDispatch(mtlEncoder, pipeline->getShaderHash());
}


#pragma mark -
#pragma mark MVKCmdDispatchIndirect

VkResult MVKCmdDispatchIndirect::setContent(MVKCommandBuffer* cmdBuff, VkBuffer buffer, VkDeviceSize offset) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased());
	_mtlIndirectBuffer = mvkBuffer->getMTLBuffer();
	_mtlIndirectBufferOffset = mvkBuffer->getMTLBufferOffset() + offset;

	return VK_SUCCESS;
}

void MVKCmdDispatchIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }
    cmdEncoder->finalizeDispatchState();	// Ensure all updated state has been submitted to Metal
    id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
    [mtlEncoder dispatchThreadgroupsWithIndirectBuffer: _mtlIndirectBuffer
								 indirectBufferOffset: _mtlIndirectBufferOffset
								threadsPerThreadgroup: cmdEncoder->getComputePipeline()->getThreadgroupSize()];
	// The launch size of an indirect dispatch lives in GPU memory: say so rather than print a guess.
	cmdEncoder->journalDispatch(cmdEncoder->getComputePipeline()->getShaderHash(), MTLSizeMake(0, 0, 0),
								cmdEncoder->getComputePipeline()->getThreadgroupSize(), true);
	cmdEncoder->observeProducerDispatch(mtlEncoder, cmdEncoder->getComputePipeline()->getShaderHash());
}


#pragma mark -
#pragma mark MVKCmdTraceRays

VkResult MVKCmdTraceRays::setContent(MVKCommandBuffer* cmdBuff,
									 const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
									 const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
									 const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
									 const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
									 uint32_t width, uint32_t height, uint32_t depth) {
	_raygenSBT   = pRaygenShaderBindingTable   ? *pRaygenShaderBindingTable   : VkStridedDeviceAddressRegionKHR{};
	_missSBT     = pMissShaderBindingTable     ? *pMissShaderBindingTable     : VkStridedDeviceAddressRegionKHR{};
	_hitSBT      = pHitShaderBindingTable      ? *pHitShaderBindingTable      : VkStridedDeviceAddressRegionKHR{};
	_callableSBT = pCallableShaderBindingTable ? *pCallableShaderBindingTable : VkStridedDeviceAddressRegionKHR{};
	_width = width;
	_height = height;
	_depth = depth;

	return VK_SUCCESS;
}

void MVKCmdTraceRays::encode(MVKCommandEncoder* cmdEncoder) {
	if (_width == 0 || _height == 0 || _depth == 0) { return; }
	encodeLaunch(cmdEncoder, 0);
}

// MVK_RT_LAUNCH_OBS=1 — record every DISTINCT trace-rays launch shape, once
// each, plus a running total.
//
// Why host-side and why at ENCODE time: the question this answers is whether a settings
// change grew the RT launch, and the run that needs answering ends in a GPU watchdog kill.
// Anything written GPU-side, or read back after submission, dies with the command buffer.
// This prints before the work is ever submitted, so the record survives the hang.
//
// Cardinality-limited because a raygen launch is per-frame: shapes are few and repeat, so
// the first sighting of each is the whole signal and everything after it is noise. The
// running total is emitted on a coarse stride so a rate change is still visible.
//
// ⚠ getenv, NOT getMVKConfig — the driver's convention for instruments. NOTE: earlier
// comments justified this by claiming the config system does not survive external loaders; that was
// a misdiagnosis of a shared-string-holder bug in our own env init, previously (see
// MVKEnvironment.cpp). getenv stays because it is the convention and is immune to that class
// by construction, not because the config system is unreliable.
// Encoding runs on ~16 worker threads in this title, hence the lock; it is off by default
// and costs one relaxed atomic load per launch when off.
static bool mvkRTLaunchObs() {
	static const bool on = [] {
		const char* s = getenv("MVK_RT_LAUNCH_OBS");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return on;
}

/**
 * The two halves of the post-trace compute-tracker invalidation, gated separately — separate gating for
 * `rt-pipeline` ray-tracing validation, the ABI layout.
 *
 * MVK_RTPIPE_TEST_NO_STATE_INVALIDATE=1 skips the `InvalidBuffer()` writes that force the
 * tracker to rebind Metal buffer slots 1 and (when telemetry is active) 2 — the slots
 * the trace just filled with the visible-function table and optional 16-byte RayGen telemetry
 * buffer. A following ordinary vkCmdDispatch in the SAME encoder then keeps whatever it had
 * bound there and reads a function table or telemetry buffer.
 *
 * MVK_RTPIPE_TEST_NO_DESCSET_INVALIDATE=1 skips `_exists.descriptorSetData.reset()`, so the
 * tracker still believes the descriptor-set argument buffers it bound at slots 0-7 are current
 * after the trace overwrote slot 0 with the scheduler params.
 *
 * ⚠ TWO KNOBS, NOT ONE, BECAUSE ONE CANNOT ATTRIBUTE A FAILURE. The halves fail through different
 * slots, and the descriptor half is reached from a SECOND site as well
 * (MVKCmdAccelerationStructure.mm, after the convert-fence updateFence), so a single knob covering
 * both would leave a red arm unable to say which invalidation had regressed.
 *
 * ⚠ NOTHING IN THE ESTATE CREATED THIS SHAPE before tests: no
 * vkCmdDispatch follows a trace in typical workloads, and an encoder restart between the
 * two commands re-binds everything and makes the arm vacuous. The probe asserts the
 * no-restart precondition before it asserts anything else.
 */
static bool mvkRTPipeTestNoStateInvalidate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_STATE_INVALIDATE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkRTPipeTestNoDescSetInvalidate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_DESCSET_INVALIDATE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_RTPIPE_TEST_NULL_PUSHDESC=1 restores the pre-fix treatment of a PUSH-DESCRIPTOR set in a
 * trace-rays launch. A push-descriptor set has no
 * VkDescriptorSet buffer of its own, so the loop below used to `continue` past it exactly as it
 * does for an unbound set, leaving params.descriptorSets[dsIdx] at 0. The visible functions then
 * dereference a NULL device pointer for every binding in that set. The fix stages the encoder
 * state into a temp argument buffer; this knob takes the old `continue` instead.
 *
 * ⚠ THE CLAMP HALF OF ray-tracing validation IS NOT KNOBBED HERE, DELIBERATELY. `std::min(_pushDescArgBufData.size(),
 * argBufSize)` only changes anything when the STAGING is longer than the layout, and
 * MVKVulkanCommonEncoderState::ensurePushDescriptorArgBufSize grows and never shrinks, so the
 * clamp fires only after a LARGER push-descriptor layout earlier in the same encoder. An
 * under-push fixture makes the staging SHORTER and the knob would be a no-op on both sides —
 * (not used on this path).
 */
static bool mvkRTPipeTestNullPushDesc() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NULL_PUSHDESC");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * diagnostic and differential-test knobs for planar 8B-stride compact IFB handle
 * compaction (single-bank on single-kind, cache-dealiased dual-bank on dual-kind). `MVK_RTPIPE_TEST_NO_COMPACT_IFB`
 * bypasses compaction (reproducing Apple9's 12-bit byte-stride wrap and Apple10's dual-kind +8 mask); NO beats FORCE.
 * `MVK_CONFIG_FORCE_COMPACT_IFB` forces compaction when `hasCompactCandidate`
 * and `usesIntersectionFunctionBuffer` hold, so hot paths pay 0 ns when unused while on-device
 * parity suites and `VK_EXT_layer_settings` can toggle it cleanly per device.
 */
static bool mvkRTPipeTestNoCompactIFB() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_NO_COMPACT_IFB");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * the launch threadgroup below one SIMD group.
 *
 * MVK_RTPIPE_TEST_TG_CAP_BELOW_SIMD=1 lowers the DRIVER'S VIEW of the scheduler PSO's
 * maxTotalThreadsPerThreadgroup to half its threadExecutionWidth, a shape not observed here
 * (previously via MVK_WIDTH_PROBE_FILE: the pipelinebench A/A2 schedulers report tew 32,
 * cap 1024), so the clamp has a runtime arm at all. MVK_RTPIPE_TEST_OLD_TG_SHAPE=1 restores the legacy threadgroup shape formula under it: the
 * 1D direct shape becomes tew * (cap / tew) = 0 wide. ⚠ Only that half has fault-injection check: the old 2D shape
 * (tew x 1) exceeds the SIMULATED cap, but the real PSO's cap is 1024, so Metal accepts it.
 * (the 2D formula above one SIMD group uses kMVKRTLaunchTgRows below, while under
 * a below-SIMD cap its row count is min(4, max(cap / tew, 1)) = 1, so this 2D shape is still tew x 1.)
 */
static bool mvkRTPipeTestTgCapBelowSimd() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_TG_CAP_BELOW_SIMD");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkRTPipeTestOldTgShape() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_OLD_TG_SHAPE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 *  the ROW COUNT of the default 2D/3D and indirect ray-tracing launch threadgroup,
 * which is threadExecutionWidth x min(kMVKRTLaunchTgRows, max(maxTotalThreadsPerThreadgroup / tew,
 * 1)) x 1 — 32x4x1 on this machine (tew 32, cap 1024), where it was tew x cap/tew = 32x32x1.
 *
 * MEASURED IN THE TITLE, NOT NATIVELY (earlier; notes "the
 * threadgroup shapes in production path-tracing workloads: high-resolution 2D raygen launches, ten
 * launches on one dylib with MVK_RTPIPE_TEST_TG_SHAPE as the arm, 0 faults, each leg's shape proven
 * by its own journal. 32x4 read ~4-5 % and 32x1 ~3-4 % faster than a clean 32x32 default, 64x2 was
 * flat; the size of the win rests on one clean in-series default leg and is a candidate until a
 * same-series confirmation. No native bench can stand in: 16x1 read -12 % natively and +15 % in the
 * title. `MVK_RTPIPE_TEST_TG_SHAPE=32x32` restores the pre-T3 default for an A/B leg (the knob's
 * semantics are unchanged). The 1D direct shape (tew * cap/tew wide) is NOT affected.
 */
static constexpr NSUInteger kMVKRTLaunchTgRows = 4;

/**
 *  parse "<digits>x<digits>" and NOTHING else — each side one or more ASCII digits,
 * exactly one lowercase `x`, the end of the string, both sides non-zero, and neither wider than
 * five digits. The characters are validated BEFORE anything is converted, because every numeric
 * scanner in libc is more permissive than that: MEASURED on the T1 parser (`sscanf "%ux%u%c"`),
 * ' 32x 4' and '+32x4' were ACCEPTED as 32x4, '-32x4' became w=4294967264 and was refused as
 * "larger than the PSO can run" rather than as malformed, and '32x-1' became h=4294967295. Five
 * digits bound each side far above any threadgroup (the product is then held to the PSO's cap at
 * the use site) and keep the product inside NSUInteger. Returns false for anything else.
 */
#if MVK_ENABLE_TEST_KNOBS
static bool mvkParseWxH(const char* s, unsigned* pW, unsigned* pH) {
	unsigned v[2] = { 0, 0 };
	int side = 0, digits = 0;
	for (const char* p = s; ; p++) {
		if (*p >= '0' && *p <= '9') {
			if (++digits > 5) { return false; }
			v[side] = v[side] * 10u + (unsigned)(*p - '0');
		} else if (*p == 'x' && side == 0 && digits) {
			side = 1; digits = 0;
		} else if (*p == 0 && side == 1 && digits) {
			break;
		} else {
			return false;
		}
	}
	if ( !v[0] || !v[1] ) { return false; }
	*pW = v[0]; *pH = v[1];
	return true;
}
#endif

/**
 * the threadgroup-shape lever: MVK_RTPIPE_TEST_TG_SHAPE=<W>x<H> launches every ray-tracing
 * pipeline trace with a W x H x 1 threadgroup instead of the default below. A MEASUREMENT arm for
 * field A/B legs, default off. The title's launch ran 32x32 under the pre-T3 default
 *the only other shape flown before T2, 16x1 through
 * TG_CAP_BELOW_SIMD, read -12 % natively and +15 % in the title, so only the title can judge a
 * shape. `MVK_RTPIPE_TEST_TG_SHAPE=32x32` restores the pre-T3 2D default (kMVKRTLaunchTgRows).
 *
 * A VALUE knob, not a flag (knob registry invariant): "<W>x<H>" and nothing else
 * (mvkParseWxH). A malformed value, or a shape above the scheduler PSO's
 * maxTotalThreadsPerThreadgroup, is REFUSED with one warning and the launch keeps its default
 * shape — never clamped, so a leg cannot fly a shape it did not ask for. The shape actually
 * launched is the X.r record's `tg=` either way (MVKQueue.mm), and that is a leg's delivery proof:
 * stderr does not survive external loaders.
 *
 * Parsed once and silently: the warning is emitted at the use site, outside this static's
 * initialisation guard, because reportMessage reaches app callbacks that may record a trace.
 */
struct MVKRTTgShapeKnob { MTLSize shape; bool malformed; char raw[32]; };
static const MVKRTTgShapeKnob& mvkRTPipeTestTgShape() {
#if MVK_ENABLE_TEST_KNOBS
	static const MVKRTTgShapeKnob knob = [] {
		MVKRTTgShapeKnob k = { MTLSizeMake(0, 0, 0), false, {} };
		const char* s = getenv("MVK_RTPIPE_TEST_TG_SHAPE");
		unsigned w = 0, h = 0;
		bool ok = (s && *s) ? mvkParseWxH(s, &w, &h) : false;
		if (ok) { k.shape = MTLSizeMake(w, h, 1); }
		else if (s && *s) { k.malformed = true; }
		// The value as given, for the refusal message: ONE getenv site per knob.
		if (s) { strlcpy(k.raw, s, sizeof(k.raw)); }
		return k;
	}();
	return knob;
#else
	static const MVKRTTgShapeKnob kOff = { MTLSizeMake(0, 0, 0), false, {} };
	return kOff;
#endif
}

bool mvkRTPipeTestTgShapeArmed() {
#if MVK_ENABLE_TEST_KNOBS
	const auto& knob = mvkRTPipeTestTgShape();
	return knob.shape.width != 0 || knob.malformed;
#else
	return false;
#endif
}

static void mvkRTPipeTestTgShapeRefuse(const char* why, NSUInteger cap) {
#if MVK_ENABLE_TEST_KNOBS
	static std::atomic<bool> said(false);
	if (said.exchange(true, std::memory_order_relaxed)) { return; }
	MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_WARNING, "MVK_RTPIPE_TEST_TG_SHAPE='%s' %s "
								 "(maxTotalThreadsPerThreadgroup %lu); ray-tracing launches keep their "
								 "default threadgroup shape. Reported once.",
								 mvkRTPipeTestTgShape().raw, why, (unsigned long)cap);
#else
	(void)why;
	(void)cap;
#endif
}

static void mvkNoteRTLaunch(uint32_t w, uint32_t h, uint32_t d, bool isIndirect) {
	if ( !mvkRTLaunchObs() ) { return; }

	static std::mutex obsLock;
	static std::set<uint64_t> seenShapes;
	static uint64_t launchCount = 0;
	static uint64_t indirectCount = 0;

	// Note: reportMessage ends in fprintf(stderr) (MVKBaseObject.mm:87) AND broadcasts to
	// app-supplied VkDebugReportCallbackEXT / VkDebugUtilsMessengerEXT callbacks — arbitrary app
	// code that may block or re-enter the driver. Running either under obsLock would serialise
	// every trace-rays encode in the process behind it, and re-entry through a callback that
	// records a trace would DEADLOCK on this non-recursive std::mutex. Decide under the lock,
	// snapshot the counters, emit after it is dropped.
	bool sayIndirect = false, sayShape = false, sayTotals = false;
	uint64_t snapLaunch = 0, snapIndirect = 0;
	size_t snapShapes = 0;
	{
		std::lock_guard<std::mutex> lock(obsLock);
		launchCount++;
		if (isIndirect) {
			// Dimensions live in GPU memory and are genuinely unknown here. Say so rather than
			// printing the stale _width/_height/_depth, which would read as a measurement.
			indirectCount++;
			sayIndirect = (indirectCount == 1);
		} else {
			uint64_t key = ((uint64_t)w << 42) | ((uint64_t)h << 21) | (uint64_t)d;
			sayShape = (seenShapes.size() < 64 && seenShapes.insert(key).second);
		}
		sayTotals = ((launchCount % 512) == 0);
		snapLaunch = launchCount; snapIndirect = indirectCount; snapShapes = seenShapes.size();
	}
	if (sayIndirect) {
		MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_INFO, "RT launch obs: INDIRECT trace-rays (dimensions are GPU-side, not "
				   "observable at encode time). Reported once.");
	}
	if (sayShape) {
		MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_INFO, "RT launch obs: NEW trace-rays launch shape %u x %u x %u = %llu "
				   "invocations (distinct shapes so far: %zu, launches so far: %llu).",
				   w, h, d, (unsigned long long)w * h * d,
				   snapShapes, (unsigned long long)snapLaunch);
	}
	if (sayTotals) {
		MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_INFO, "RT launch obs: %llu trace-rays launches so far (%llu indirect), "
				   "%zu distinct shapes.",
				   (unsigned long long)snapLaunch, (unsigned long long)snapIndirect,
				   snapShapes);
	}
}

static constexpr VkShaderStageFlags kMVKAllRTShaderStages =
	VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
	VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
	VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;

__attribute__((noinline))
static void bindRTDescriptorSetIOSurfaceResources(MVKCommandEncoder* cmdEncoder,
                                                  MVKCommandEncoderState& state,
                                                  id<MTLComputeCommandEncoder> mtlEncoder,
                                                  const MVKDescriptorSetSamplerRecords* sr) {
	if (!cmdEncoder->getDevice()->hasResidencySet() || mvkDescTestNoIOSurfaceUseResource()) { return; }

	struct IOSurfSnapshot {
		id<MTLTexture> tex;
		bool writable;
	};
	MVKSmallVector<IOSurfSnapshot, 8> localSnap;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		mvkRecordIOSurfReaderLockAcquired();
		for (uint32_t eIdx = 0, eCnt = sr->ioSurfaceCount; eIdx < eCnt; eIdx++) {
			const auto& e = sr->ioSurfaceEntries[eIdx];
			if (e.isSwapchainView) { continue; }
			if (e.stageFlags & kMVKAllRTShaderStages) {
				localSnap.push_back({ [e.mtlTexture retain], e.isWritable != 0 });
			}
		}
	}
	if (!localSnap.empty()) {
		MVKMetalSharedCommandEncoderState& shared = state.mtlShared();
		for (const auto& item : localSnap) {
			shared._useResource.add(item.tex, MVKResourceUsageStages::Compute, item.writable);
		}
		shared._useResource.bindAndResetCompute(mtlEncoder);
		for (const auto& item : localSnap) {
			cmdEncoder->transferRetainedIOSurfaceTexture(item.tex);
		}
	}
}

static inline void checkRTDescriptorSetIOSurfaceResources(MVKCommandEncoder* cmdEncoder,
                                                         MVKCommandEncoderState& state,
                                                         id<MTLComputeCommandEncoder> mtlEncoder,
                                                         MVKDescriptorSet* mvkDS) {
	if (!mvkDS) { return; }
	if (const auto* sr = mvkDS->getColdRecords()) {
		const VkShaderStageFlags srMask = sr->ioSurfaceStageMask.load(std::memory_order_acquire);
		if (__builtin_expect((srMask & (kMVKAllRTShaderStages | kMVKIOSurfForceReaderLockBit)) != 0, 0)) {
			bindRTDescriptorSetIOSurfaceResources(cmdEncoder, state, mtlEncoder, sr);
		}
	}
}

void MVKCmdTraceRays::encodeLaunch(MVKCommandEncoder* cmdEncoder, uint64_t launchSizeAddress, uint64_t indirectCommand2Address) {
	auto& state = cmdEncoder->getState();
	const auto& vkRT = state.vkRayTracing();
	MVKRayTracingPipeline* pipeline = vkRT._pipeline;
	if ( !pipeline ) { return; }
	id<MTLComputePipelineState> mtlPipelineState = pipeline->getMTLPipelineState();
	if ( !mtlPipelineState ) { return; }		// Abort if pipeline could not be created.

	id<MTLVisibleFunctionTable> vft = nil;
	bool needsSRBuf = false;
	MVKArrayRef<const MVKRTFnHandlePair> handlePairs;
	MVKDynamicSamplerLoweringReq dynReq = mvkComputeDynamicSamplerLoweringMask(pipeline, vkRT._descriptorSets);
	MVKSamplerLoweringSlot slot = pipeline->resolveSamplerLoweringSlot(
		dynReq, &mtlPipelineState, &vft, &needsSRBuf, &handlePairs);

	// Attribution measurement mode — give this trace its own encoder and label
	// it, because xctrace buckets GPU time by ENCODER label and records no compute debug
	// groups (measured: the group below appears nowhere in GPU/Metal-Application/MST
	// traces). Default-off; costs an encoder restart per trace when on.
	// Before any early return below and before submission, so a hung launch is still recorded.
	mvkNoteRTLaunch(_width, _height, _depth, launchSizeAddress != 0);

	// Acquire sampler-lowering and shadow-SBT temporary buffers before opening/splitting the
	// Metal compute encoder or pushing the debug group so any OOM refusal returns cleanly
	// without dispatching a lowered PSO against unpatched hitSBT handles or null samplerRecords.
	MVKPipelineLayout* layout = pipeline->getLayout();
	const MVKMTLBufferAllocation* srBuf = nullptr;
	if ((pipeline->getPrimaryLoweringMask() != 0 || slot != MVKSamplerLoweringSlot::Primary) && needsSRBuf) {
		const MVKPipelineLayoutSamplerInfo* layoutInfo = layout ? layout->samplerInfo() : nullptr;
		uint32_t totalRecords = layoutInfo ? layoutInfo->totalMaxDynamicRecords : 0;
		if (totalRecords > 0) {
			uint32_t wordCount = totalRecords * 2u;
			srBuf = state.gatherRTSamplerRecords(*cmdEncoder, pipeline, wordCount);
			if ( !srBuf ) { return; }
		}
	}

	uint64_t maxDeviceSBTBytes = cmdEncoder->getDevice()->getMaxSBTBufferBytes();
	uint64_t shadowAllocBytes = std::max<uint64_t>(mvkAlignByteCount(std::max<uint64_t>(maxDeviceSBTBytes, 4096ull), 64ull), 64ull);
	bool patchInd2 = (slot != MVKSamplerLoweringSlot::Primary) && handlePairs.size() > 0 && indirectCommand2Address != 0;
	bool patchDirect = (slot != MVKSamplerLoweringSlot::Primary) && handlePairs.size() > 0 && indirectCommand2Address == 0 &&
	                   _hitSBT.deviceAddress != 0 && _hitSBT.size >= 32 && (_hitSBT.stride == 0 || _hitSBT.stride >= 32);
	id<MTLComputePipelineState> patchPSO = nil;
	const MVKMTLBufferAllocation* pairsBuf = nullptr;
	const MVKMTLBufferAllocation* shadowCmd2 = nullptr;
	const MVKMTLBufferAllocation* shadowHitSBTInd2 = nullptr;
	const MVKMTLBufferAllocation* shadowHitSBT = nullptr;
	size_t pairsBytes = handlePairs.size() * sizeof(MVKRTFnHandlePair);
	if (patchInd2 || patchDirect) {
		patchPSO = cmdEncoder->getDevice()->getRTPatchHitSBTHandlesMTLComputePipelineState(patchInd2);
		if ( !patchPSO ) { return; }
		if (pairsBytes > 4096) {
			pairsBuf = cmdEncoder->getTempMTLBuffer(pairsBytes);
			if ( !pairsBuf ) { return; }
			memcpy(pairsBuf->getContents(), handlePairs.data(), pairsBytes);
		}
		if (patchInd2) {
			shadowCmd2 = cmdEncoder->getTempMTLBuffer(sizeof(VkTraceRaysIndirectCommand2KHR), true);
			if ( !shadowCmd2 ) { return; }
		} else {
			shadowHitSBT = cmdEncoder->getTempMTLBuffer(std::max<NSUInteger>(_hitSBT.size, 64), true);
			if ( !shadowHitSBT ) { return; }
		}
	}

	bool supportsApple10 = cmdEncoder->getPhysicalDevice()->getMTLDeviceCapabilities().supportsApple10;
	bool apple10MaskActive = supportsApple10 || pipeline->usesApple10IFBMask64() || mvkRTPipeTestApple10IFBMask64();
	bool unalignedDirectHitSBT = (indirectCommand2Address == 0) && !patchDirect && apple10MaskActive &&
	                             (_hitSBT.deviceAddress != 0 && _hitSBT.size >= 32) &&
	                             ((_hitSBT.deviceAddress & 63ull) != 0ull);
	bool compactAllStrides = (pipeline->usesDualKindHardwareIFB() && apple10MaskActive) || unalignedDirectHitSBT;
	uint64_t compactMinStride = compactAllStrides ? 32ull : 4096ull;
	bool hasCompactCandidate = (indirectCommand2Address != 0) ||
	                           (_hitSBT.deviceAddress != 0 && _hitSBT.size >= 32 &&
	                            (_hitSBT.stride >= compactMinStride || (compactAllStrides && _hitSBT.stride == 0)));
	bool compactIFBNeeded = pipeline->usesIntersectionFunctionBuffer() &&
	                        hasCompactCandidate &&
	                        !mvkRTPipeTestNoCompactIFB() &&
	                        (compactAllStrides || !supportsApple10 || cmdEncoder->getMVKConfig().forceCompactIFB);
	bool compactInd2 = compactIFBNeeded && indirectCommand2Address != 0;
	bool compactDirect = compactIFBNeeded && indirectCommand2Address == 0;
	id<MTLComputePipelineState> compactPSO = nil;
	MVKCommandEncoder::MVKRTScratchSlice compactIFB;
	uint32_t compactMaxRecs = 0;
	uint32_t compactBankStrideQwords = 0;
	uint64_t compactLogicalBytes = 0;
	NSUInteger compactAllocBytes = 0;
	if (compactInd2 || compactDirect) {
		compactPSO = cmdEncoder->getDevice()->getRTCompactHitSBTIFBMTLComputePipelineState(compactInd2);
		if ( !compactPSO ) { return; }
		const bool dualBank = pipeline->usesDualKindHardwareIFB();
		const uint64_t maxBufSz = cmdEncoder->getMetalFeatures().maxMTLBufferSize;
		const uint64_t maxPo2BufSz = (maxBufSz >= 128ull) ? (1ull << (63 - __builtin_clzll(maxBufSz))) : 128ull;
		uint64_t maxBufferRecs = ((maxPo2BufSz - 128ull) / 128ull) * 8ull;
		uint64_t effectiveSBTBytes = std::max<uint64_t>(maxDeviceSBTBytes, compactAllStrides ? 64ull : 4096ull);
		uint64_t maxRecs = compactInd2
			? (((effectiveSBTBytes - 32ull) / compactMinStride) + 1ull)
			: ((_hitSBT.stride == 0) ? 1ull : (((_hitSBT.size - 32ull) / _hitSBT.stride) + 1ull));
		compactMaxRecs = static_cast<uint32_t>(std::min<uint64_t>(maxRecs, std::min<uint64_t>(0x0FFFFFFFull, maxBufferRecs)));
		uint64_t bankBytes = mvkAlignByteCount(std::max<uint64_t>(static_cast<uint64_t>(compactMaxRecs) * 8ull, 64ull), 64ull);
		if (dualBank && bankBytes >= 4096ull && (bankBytes & 4095ull) == 0ull) {
			bankBytes += 64ull;
		}
		compactBankStrideQwords = dualBank ? static_cast<uint32_t>(bankBytes >> 3) : 0u;
		compactLogicalBytes = 2ull * bankBytes;
		compactAllocBytes = std::max<NSUInteger>(static_cast<NSUInteger>(dualBank ? (2ull * bankBytes) : bankBytes), 1024u);
	}

	bool splitEncoder = cmdEncoder->getMVKConfig().rtDispatchEncoderSplit;
	if (splitEncoder) { cmdEncoder->endCurrentMetalEncoding(); }

	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
	if (patchInd2) {
		shadowHitSBTInd2 = cmdEncoder->acquireRTShadowHitSBTInd2Buffer(shadowAllocBytes, mtlEncoder);
		if ( !shadowHitSBTInd2 ) { return; }
	}
	if (compactInd2 || compactDirect) {
		compactIFB = cmdEncoder->acquireRTCompactIFBBuffer(compactAllocBytes, mtlEncoder);
		if ( !compactIFB.alloc ) { return; }
	}
	auto& mtlState = state.mtlCompute();
	if (splitEncoder) { mtlEncoder.label = @"vkCmdTraceRays"; }

	// One thread per launch invocation; the scheduler guards the grid edge. Chosen before
	// any indirect conversion dispatch, which derives threadgroup counts from this shape.
	NSUInteger tew = mtlPipelineState.threadExecutionWidth;
	NSUInteger maxThreads = mtlPipelineState.maxTotalThreadsPerThreadgroup;
	if (mvkRTPipeTestTgCapBelowSimd()) { maxThreads = std::min<NSUInteger>(maxThreads, std::max<NSUInteger>(tew / 2, 1)); }
	// Below one SIMD group the old shapes were 0 wide (1D) or over the cap (2D); the whole cap
	// is then one row. At or above one SIMD group the 1D shape is exactly what it always was, and
	// the 2D/3D/indirect shape is one SIMD group wide and at most kMVKRTLaunchTgRows rows tall
	// (it was tew x maxThreads/tew, 32x32 here). Below one SIMD group the row count
	// is max(maxThreads/tew, 1) = 1 under either formula, so both threadgroup shape arms read consistently.
	MTLSize tgSize = (maxThreads < tew && !mvkRTPipeTestOldTgShape())
		? MTLSizeMake(std::max<NSUInteger>(maxThreads, 1), 1, 1)
		: (!launchSizeAddress && _height == 1 && _depth == 1)
			? MTLSizeMake(std::min<NSUInteger>(maxThreads, tew * (maxThreads / tew)), 1, 1)
			: MTLSizeMake(tew, std::min<NSUInteger>(kMVKRTLaunchTgRows, std::max<NSUInteger>(maxThreads / tew, 1)), 1);
	// the threadgroup-shape lever (default off; see mvkRTPipeTestTgShape). Refused, never
	// clamped, when the PSO cannot run it — against maxThreads, so it also honours the legacy threadgroup shape knob's
	// simulated cap when both are armed.
	const MVKRTTgShapeKnob& tgKnob = mvkRTPipeTestTgShape();
	if (tgKnob.shape.width) {
		if (tgKnob.shape.width * tgKnob.shape.height <= maxThreads) { tgSize = tgKnob.shape; }
		else { mvkRTPipeTestTgShapeRefuse("is larger than the scheduler PSO can run", maxThreads); }
	} else if (tgKnob.malformed) {
		mvkRTPipeTestTgShapeRefuse("is not <W>x<H>", maxThreads);
	}

	// Long-command-buffer attribution: this encoder journals as "vkCmdDispatch" (see the note on the
	// command use below), so say here that it holds an RT launch, how large, with which threadgroup
	// shape, and which raygen stage modules it can run (X.r). At ENCODE time, like mvkNoteRTLaunch
	// above and for the same reason. Nothing above opened an encoder, so the attachment rule holds.
	cmdEncoder->journalRTLaunch(pipeline, _width, _height, _depth, tgSize, launchSizeAddress != 0);

	// Scope the whole launch — indirect conversion included — in a debug
	// group; visible in Xcode frame captures (xctrace ignores it, hence the split above).
	// Deliberately NOT a new MVKCommandUse: that would shift shouldStartNewEncoder/barrier
	// behavior on the default path. Balanced: no returns between here and the pop.
	[mtlEncoder pushDebugGroup: @"vkCmdTraceRays"];

	// When a hardware-IFB pipeline promotes to its lazy sampler-reduction twin, the app's
	// GPU hitSBT buffer holds the plain PSO's MTLFunctionHandle.gpuResourceIDs at +0/+8.
	// Copy hitSBT (and Indirect2's command record when applicable) into a temp shadow buffer
	// translating live handles via handlePairs without mutating the app's SBT buffer.
	uint64_t effectiveHitSBTAddress = _hitSBT.deviceAddress;
	bool emittedInternalBarrierBeforeCompact = false;
	if (patchInd2 || patchDirect) {
		auto bindHandlePairs = [&](uint32_t slot) {
			if (pairsBuf) {
				mtlState.bindBuffer(mtlEncoder, pairsBuf->_mtlBuffer, pairsBuf->_offset, slot);
			} else {
				mtlState.bindBytes(mtlEncoder, handlePairs.data(), pairsBytes, slot);
			}
		};
		if (patchInd2) {
			uint64_t cmd2LaunchSizeOffset = launchSizeAddress - indirectCommand2Address;
			uint64_t shadowCmd2Addr = shadowCmd2->_mtlBuffer.gpuAddress + shadowCmd2->_offset;
			uint64_t shadowHitSBTAddr = shadowHitSBTInd2->_mtlBuffer.gpuAddress + shadowHitSBTInd2->_offset;
			MVKAssert((shadowHitSBTAddr & 63ull) == 0ull, "RT shadow hit SBT (Indirect2) must be 64-byte aligned for Apple10+ hardware IFB.");
			mtlState.bindPipeline(mtlEncoder, patchPSO);
			mtlState.bindBuffer(mtlEncoder, shadowCmd2->_mtlBuffer, shadowCmd2->_offset, 0);
			mtlState.bindBuffer(mtlEncoder, shadowHitSBTInd2->_mtlBuffer, shadowHitSBTInd2->_offset, 1);
			struct {
				uint64_t srcCmd2Address;
				uint64_t shadowSBTAddress;
				uint64_t shadowSBTMaxBytes;
				uint32_t pairCount;
				uint32_t pad;
			} patchParams = {
				indirectCommand2Address, shadowHitSBTAddr, shadowAllocBytes,
				static_cast<uint32_t>(handlePairs.size()), 0,
			};
			mtlState.bindBytes(mtlEncoder, &patchParams, sizeof(patchParams), 2);
			bindHandlePairs(3);
			NSUInteger gridW = 1024;
			NSUInteger tgW = std::min<NSUInteger>(gridW, std::max<NSUInteger>(patchPSO.maxTotalThreadsPerThreadgroup, 1));
			[mtlEncoder dispatchThreads: MTLSizeMake(gridW, 1, 1)
				  threadsPerThreadgroup: MTLSizeMake(tgW, 1, 1)];
			if (cmdEncoder->needsInternalComputeBarrier()) {
				[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
				emittedInternalBarrierBeforeCompact = true;
			}
			indirectCommand2Address = shadowCmd2Addr;
			launchSizeAddress = shadowCmd2Addr + cmd2LaunchSizeOffset;
		} else {
			uint64_t shadowHitSBTAddr = shadowHitSBT->_mtlBuffer.gpuAddress + shadowHitSBT->_offset;
			MVKAssert((shadowHitSBTAddr & 63ull) == 0ull, "RT shadow hit SBT must be 64-byte aligned for Apple10+ hardware IFB.");
			mtlState.bindPipeline(mtlEncoder, patchPSO);
			mtlState.bindBuffer(mtlEncoder, shadowHitSBT->_mtlBuffer, shadowHitSBT->_offset, 0);
			struct {
				uint64_t srcSBTAddress;
				uint64_t sbtSize;
				uint64_t sbtStride;
				uint32_t pairCount;
				uint32_t pad;
			} patchParams = {
				_hitSBT.deviceAddress, _hitSBT.size, _hitSBT.stride,
				static_cast<uint32_t>(handlePairs.size()), 0,
			};
			mtlState.bindBytes(mtlEncoder, &patchParams, sizeof(patchParams), 1);
			bindHandlePairs(2);
			uint64_t words = (_hitSBT.size + 7ull) / 8ull;
			NSUInteger gridW = static_cast<NSUInteger>(std::clamp<uint64_t>(words, 1ull, 1024ull));
			NSUInteger tgW = std::min<NSUInteger>(gridW, std::max<NSUInteger>(patchPSO.maxTotalThreadsPerThreadgroup, 1));
			[mtlEncoder dispatchThreads: MTLSizeMake(gridW, 1, 1)
				  threadsPerThreadgroup: MTLSizeMake(tgW, 1, 1)];
			if (cmdEncoder->needsInternalComputeBarrier()) {
				[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
				emittedInternalBarrierBeforeCompact = true;
			}
			effectiveHitSBTAddress = shadowHitSBTAddr;
		}
	}

	if (compactPSO && compactIFB.alloc) {
		if (compactIFB.needsBarrier && !emittedInternalBarrierBeforeCompact && cmdEncoder->needsInternalComputeBarrier()) {
			[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		mtlState.bindPipeline(mtlEncoder, compactPSO);
		mtlState.bindBuffer(mtlEncoder, compactIFB.alloc->_mtlBuffer, compactIFB.offset, 0);
		if (compactInd2) {
			struct {
				uint64_t srcCmd2Address;
				uint64_t minStride;
				uint32_t maxRecords;
				uint32_t bankStrideQwords;
			} compactParams = { indirectCommand2Address, compactMinStride, compactMaxRecs, compactBankStrideQwords };
			mtlState.bindBytes(mtlEncoder, &compactParams, sizeof(compactParams), 1);
		} else {
			struct {
				uint64_t srcSBTAddress;
				uint64_t sbtSize;
				uint64_t sbtStride;
				uint64_t minStride;
				uint32_t maxRecords;
				uint32_t bankStrideQwords;
			} compactParams = { effectiveHitSBTAddress, _hitSBT.size, _hitSBT.stride, compactMinStride, compactMaxRecs, compactBankStrideQwords };
			mtlState.bindBytes(mtlEncoder, &compactParams, sizeof(compactParams), 1);
		}
		NSUInteger gridW = std::clamp<NSUInteger>(compactMaxRecs, 1, 1024);
		NSUInteger tgW = std::min<NSUInteger>(gridW, std::max<NSUInteger>(compactPSO.maxTotalThreadsPerThreadgroup, 1));
		[mtlEncoder dispatchThreads: MTLSizeMake(gridW, 1, 1)
			  threadsPerThreadgroup: MTLSizeMake(tgW, 1, 1)];
	}

	// Indirect: convert the app's VkTraceRaysIndirectCommandKHR thread counts to Metal
	// threadgroup counts with a single-thread dispatch; the scheduler's
	// dispatchThreadgroupsWithIndirectBuffer: below consumes them as its indirect args, and
	// the scheduler reads the exact launch size itself via device address. In a serial
	// encoder dispatch order alone puts the conversion first; when the kMVKCommandUseDispatch
	// encoder is concurrent (MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH) nothing does, so the
	// explicit barrier after the conversion orders it before the scheduler's indirect read.
	const MVKMTLBufferAllocation* indirectArgsBuff = nullptr;
	if (launchSizeAddress) {
		indirectArgsBuff = cmdEncoder->getTempMTLBuffer(3 * sizeof(uint32_t), true);
		id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdTraceRaysConvertDispatchMTLComputePipelineState();
		mtlState.bindPipeline(mtlEncoder, mtlConvertState);
		mtlState.bindBuffer(mtlEncoder, indirectArgsBuff->_mtlBuffer, indirectArgsBuff->_offset, 0);
		struct { uint64_t srcAddress; uint32_t tgWidth, tgHeight, tgDepth, pad; } convertParams = {
			launchSizeAddress, (uint32_t)tgSize.width, (uint32_t)tgSize.height, (uint32_t)tgSize.depth, 0,
		};
		mtlState.bindBytes(mtlEncoder, &convertParams, sizeof(convertParams), 1);
		[mtlEncoder dispatchThreads: MTLSizeMake(1, 1, 1)
			  threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	}

	// compactPSO and convertDispatch write disjoint temp buffers read only
	// by the scheduler below, so coalesce their producer->scheduler barriers into one barrier per launch.
	bool needPreSchedulerBarrier = (compactPSO && compactIFB.alloc) || (launchSizeAddress != 0);
	if (needPreSchedulerBarrier && cmdEncoder->needsInternalComputeBarrier()) {
		[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
	}

	mtlState.bindPipeline(mtlEncoder, mtlPipelineState);

	// Gather everything the scheduler kernel needs into its params.
	// SBT device addresses are used as-is: all buffer-device-address buffers are in the
	// device residency set on this driver.
	MVKRayTracingSchedulerParams params = {};
	params.launchSize[0] = _width;
	params.launchSize[1] = _height;
	params.launchSize[2] = _depth;
	params.launchSizeAddress = launchSizeAddress;
	params.indirectCommand2Address = indirectCommand2Address;
	params.raygenSBTAddress   = _raygenSBT.deviceAddress;
	params.raygenSBTStride    = _raygenSBT.stride;
	params.raygenSBTSize      = _raygenSBT.size;
	params.missSBTAddress     = _missSBT.deviceAddress;
	params.missSBTStride      = _missSBT.stride;
	params.missSBTSize        = _missSBT.size;
	params.hitSBTAddress      = effectiveHitSBTAddress;
	params.hitSBTStride       = _hitSBT.stride;
	params.hitSBTSize         = _hitSBT.size;
	params.callableSBTAddress = _callableSBT.deviceAddress;
	params.callableSBTStride  = _callableSBT.stride;
	params.callableSBTSize    = _callableSBT.size;
	if (shadowCmd2) { [mtlEncoder useResource: shadowCmd2->_mtlBuffer usage: MTLResourceUsageRead]; }
	if (shadowHitSBTInd2) { [mtlEncoder useResource: shadowHitSBTInd2->_mtlBuffer usage: MTLResourceUsageRead]; }
	if (shadowHitSBT) { [mtlEncoder useResource: shadowHitSBT->_mtlBuffer usage: MTLResourceUsageRead]; }
	if (compactIFB.alloc) {
		uint64_t compactIFBAddr = compactIFB.alloc->_mtlBuffer.gpuAddress + compactIFB.offset;
		MVKAssert((compactIFBAddr & 63ull) == 0ull, "RT compact IFB must be 64-byte aligned for Apple10+ hardware IFB.");
		params.compactIFBAddress = compactIFBAddr;
		params.compactIFBMaxBytes = compactLogicalBytes | (compactAllStrides ? 1ull : 0ull);
		[mtlEncoder useResource: compactIFB.alloc->_mtlBuffer usage: MTLResourceUsageRead];
	}

	// Descriptor set Metal3 argument buffer addresses. The argument buffers may not be
	// tracked by the residency set (descriptor pool storage), so use them explicitly.
	uint32_t dsCnt = std::min(pipeline->getDescriptorSetCount(), (uint32_t)kMVKMaxDescriptorSetCount);
	// A push descriptor set has no GPU buffer of its own — its contents live in the encoder
	// state, staged as an argument buffer by the RT pushes (MVKCommandEncoderState). Copy that
	// staging into a temp buffer so the visible functions can reach it like any other set; the
	// resources it names are resident through the device residency set, which RT already requires.
	int32_t pushDSIdx = layout->hasPushDescriptor() ? (int32_t)layout->pushDescriptor() : -1;
	constexpr uint32_t rtBP = MVKCommandEncoder::descriptorBufferBindPointIndex(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
	const auto* dbStateRT = cmdEncoder->getDescriptorBufferStateForBindPointInline(rtBP);
	bool boundDBIOSurfaceRT = false;
	for (uint32_t dsIdx = 0; dsIdx < dsCnt; dsIdx++) {
		MVKDescriptorSet* mvkDS = vkRT._descriptorSets[dsIdx];
		if ((int32_t)dsIdx == pushDSIdx && (!mvkDS || !mvkDS->gpuBufferObject)) {
			if (mvkRTPipeTestNullPushDesc()) { continue; }
			MVKDescriptorSetLayout* twin = layout->getDescriptorSetLayout(dsIdx)->argBufTwin();
			if (!mvkDS && (!twin || twin->immutableSamplers().size() == 0)) { continue; }
			// Staging shorter than the layout (or zero when only immutable samplers exist and no
			// push occurred) means bindings this dispatch may read were never pushed; hand the
			// shader a well-formed argument buffer with immutable samplers and null resources
			// rather than a null set pointer.
			const MVKMTLBufferAllocation* pdBuf = mvkUploadPushDescriptorArgBuf(
				cmdEncoder, twin,
				mvkDS ? vkRT._pushDescArgBufData.data() : nullptr,
				mvkDS ? vkRT._pushDescArgBufData.size() : 0);
			if ( !pdBuf ) { continue; }
			if (mvkDS) {
				if (const auto* sr = mvkDS->getColdRecords()) {
					const VkShaderStageFlags swapMask = sr->swapchainStageMask.load(std::memory_order_acquire);
					if (__builtin_expect(swapMask != 0u, 0)) {
						MVKSmallVector<MVKResolvedSwapchainTex, 2> resolved;
						mvkPatchPushArgBufSwapchainEntries(twin, static_cast<char*>(pdBuf->getContents()), pdBuf->_length, sr, resolved);
						if (!resolved.empty()) {
							const bool emitUseRes = !mvkDescTestNoIOSurfaceUseResource() && ((swapMask & kMVKAllRTShaderStages) != 0u);
							MVKMetalSharedCommandEncoderState& shared = state.mtlShared();
							bool anyAdded = false;
							for (const auto& item : resolved) {
								if (emitUseRes && item.tex && (item.stageFlags & kMVKAllRTShaderStages)) {
									shared._useResource.add(item.tex, MVKResourceUsageStages::Compute, item.isWritable != 0);
									anyAdded = true;
								}
							}
							if (anyAdded) { shared._useResource.bindAndResetCompute(mtlEncoder); }
							for (const auto& item : resolved) {
								if (!item.tex) { continue; }
								if (emitUseRes && (item.stageFlags & kMVKAllRTShaderStages)) {
									cmdEncoder->transferRetainedIOSurfaceTexture(item.tex);
								} else {
									[item.tex release];
								}
							}
						}
					}
				}
			}
			params.descriptorSets[dsIdx] = pdBuf->_mtlBuffer.gpuAddress + pdBuf->_offset;
			[mtlEncoder useResource: pdBuf->_mtlBuffer usage: MTLResourceUsageRead];
			checkRTDescriptorSetIOSurfaceResources(cmdEncoder, state, mtlEncoder, mvkDS);
			continue;
		}
		if ( !mvkDS ) {
			if (__builtin_expect(dbStateRT != nullptr && (dbStateRT->setMasks[rtBP] & (1u << dsIdx)) != 0u, 0)) {
				const auto& entry = dbStateRT->sets[rtBP][dsIdx];
				if (entry.mtlBuffer) {
					params.descriptorSets[dsIdx] = entry.mtlBuffer.gpuAddress + entry.offset;
					[mtlEncoder useResource: entry.mtlBuffer usage: MTLResourceUsageRead];
					if ((dbStateRT->embeddedSetMasks[rtBP] & (1u << dsIdx)) == 0u) {
						boundDBIOSurfaceRT = true;
					}
				}
			}
			continue;
		}
		if ( !mvkDS->gpuBufferObject ) { continue; }
		if (const auto* sr = mvkDS->getColdRecords()) {
			const VkShaderStageFlags swapMask = sr->swapchainStageMask.load(std::memory_order_acquire);
			if (__builtin_expect(swapMask != 0u, 0)) {
				const MVKStagedSwapchainDescriptorSet* staged = cmdEncoder->getOrStageSwapchainMetal3Set(mvkDS, sr);
				if (!staged || !staged->stagedAlloc || !staged->stagedAlloc->_mtlBuffer) { continue; }
				params.descriptorSets[dsIdx] = staged->stagedAlloc->_mtlBuffer.gpuAddress + staged->stagedAlloc->_offset;
				[mtlEncoder useResource: staged->stagedAlloc->_mtlBuffer usage: MTLResourceUsageRead];
				if (!mvkDescTestNoIOSurfaceUseResource() && ((swapMask & kMVKAllRTShaderStages) != 0u)) {
					MVKMetalSharedCommandEncoderState& shared = state.mtlShared();
					bool anyAdded = false;
					for (const auto& item : staged->resolvedTextures) {
						if (item.tex && (item.stageFlags & kMVKAllRTShaderStages)) {
							shared._useResource.add(item.tex, MVKResourceUsageStages::Compute, item.isWritable != 0);
							anyAdded = true;
						}
					}
					if (anyAdded) { shared._useResource.bindAndResetCompute(mtlEncoder); }
					for (const auto& item : staged->resolvedTextures) {
						if (item.tex && (item.stageFlags & kMVKAllRTShaderStages)) {
							cmdEncoder->transferRetainedIOSurfaceTexture([item.tex retain]);
						}
					}
				}
				checkRTDescriptorSetIOSurfaceResources(cmdEncoder, state, mtlEncoder, mvkDS);
				continue;
			}
		}
		params.descriptorSets[dsIdx] = mvkDS->gpuBufferObject.gpuAddress + mvkDS->gpuBufferOffset;
		[mtlEncoder useResource: mvkDS->gpuBufferObject usage: MTLResourceUsageRead];
		checkRTDescriptorSetIOSurfaceResources(cmdEncoder, state, mtlEncoder, mvkDS);
	}
	if (boundDBIOSurfaceRT && cmdEncoder->getDevice()->hasResidencySet() && !mvkDescTestNoIOSurfaceUseResource()) [[unlikely]] {
		MVKDevice* dev = cmdEncoder->getDevice();
		auto* devState = dev->descriptorBufferState();
		if (devState && devState->activeIOSurfaceCount.load(std::memory_order_acquire) != 0u) {
			auto* encDB = cmdEncoder->getMutableDescriptorBufferState();
			constexpr size_t compStageIdx = static_cast<size_t>(MVKResourceUsageStages::Compute);
			const uint64_t curGen = devState->ioSurfaceGen.load(std::memory_order_acquire);
			if (!encDB || encDB->lastDBIOSurfEnc != mtlEncoder || encDB->lastDBIOSurfGen[compStageIdx] != curGen) {
				MVKSmallVector<MVKDBIOSurfaceSnapshot, 8> snapshot;
				const uint64_t snapGen = dev->snapshotDescriptorBufferIOSurfaces(snapshot);
				if (encDB) {
					if (encDB->lastDBIOSurfEnc != mtlEncoder) {
						encDB->clearIOSurfaceDedup();
						encDB->lastDBIOSurfEnc = mtlEncoder;
					}
					encDB->lastDBIOSurfGen[compStageIdx] = snapGen;
				}
				for (const auto& item : snapshot) {
					MTLResourceUsage usage = item.writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
					[mtlEncoder useResource: item.tex usage: usage];
					cmdEncoder->transferRetainedIOSurfaceTexture(item.tex);
				}
			}
		}
	}

	// Push constants travel in a temporary buffer addressed from the params.
	uint32_t pushConstantsLength = layout->getPushConstantsLength();
	if (pushConstantsLength > 0) {
		auto& pushConstants = state.vkShared()._pushConstants;
		const MVKMTLBufferAllocation* pcBuf = cmdEncoder->getTempMTLBuffer(pushConstantsLength);
		memcpy(pcBuf->getContents(), pushConstants.data(), std::min((size_t)pushConstantsLength, pushConstants.size()));
		params.pushConstants = pcBuf->_mtlBuffer.gpuAddress + pcBuf->_offset;
		[mtlEncoder useResource: pcBuf->_mtlBuffer usage: MTLResourceUsageRead];
	}

	if (pipeline->needsDynamicOffsetBuffer() && !mvkRTPipeTestNoDynamicOffsets()) {
		uint32_t dynCount = layout->getRTDynamicOffsetTotalCount();
		if (dynCount > 0) {
			const MVKMTLBufferAllocation* dynBuf = cmdEncoder->getTempMTLBuffer(dynCount * sizeof(uint32_t));
			uint32_t* dst = static_cast<uint32_t*>(dynBuf->getContents());
			const auto& dynOffsets = vkRT._implicitBufferData.dynamicOffsets;
			size_t copyCnt = std::min<size_t>(dynCount, dynOffsets.size());
			if (copyCnt > 0) {
				memcpy(dst, dynOffsets.data(), copyCnt * sizeof(uint32_t));
			}
			if (copyCnt < dynCount) {
				memset(dst + copyCnt, 0, (dynCount - copyCnt) * sizeof(uint32_t));
			}
			params.dynamicOffsets = dynBuf->_mtlBuffer.gpuAddress + dynBuf->_offset;
			[mtlEncoder useResource: dynBuf->_mtlBuffer usage: MTLResourceUsageRead];
		}
	}

	// ⚠ NOTHING IS WRITTEN HERE FOR PER-INSTANCE SBT OFFSETS, AND NOTHING MAY BE ADDED BACK.
	// Until inline-header layout the params carried `instanceSbtOffsets` / `rayQueryInstanceSbtOffsets`: the
	// per-instance SBT-offset table of "the" TLAS of a dispatch, found by a CPU scan of the first
	// acceleration-structure descriptor in the bound sets — wrong for a runtime-indexed array,
	// for two TLASes in one dispatch, and for an address stored in an SSBO — plus one reflected
	// (set, binding) for ray queries. The table now lives inside each TLAS's own range at +16
	// behind the inline header, and every consumer indexes the table of the TLAS it
	// actually traversed, through the address it already has. inline-header layout left the two words as
	// declared-but-never-read zeros only so the RT ABI layout invariant stayed green while the ABI layout was
	// bisectable by phase; those two reserved fields were removed from all ABI structs and shader headers.
	// Automated checks enforce that neither identifier
	// reappears in any emission — like `_lastActiveTLAS`, this state must never return.

	// 64-bit-atomics emulation lock table (a per-device constant; 0 when
	// emulation is off — RT-stage modules then contain no lowering that reads it).
	MVKDevice* rtDev = cmdEncoder->getDevice();
	params.atomic64LockTable = rtDev->getAtomic64LockTableAddress();
	if (!rtDev->hasResidencySet()) {
		if (id<MTLBuffer> atomic64LockBuf = MVKDeviceAtomic64BufferAccess::getLockTableMTLBuffer(rtDev)) {
			if (!mvkAtomic64TestNoLockBufUseResource()) {
				[mtlEncoder useResource: atomic64LockBuf usage: MTLResourceUsageRead | MTLResourceUsageWrite];
			}
		}
	}

	if (srBuf) {
		params.samplerRecords = srBuf->_mtlBuffer.gpuAddress + srBuf->_offset;
		[mtlEncoder useResource: srBuf->_mtlBuffer usage: MTLResourceUsageRead];
	}
	id<MTLBuffer> zeroBuf = cmdEncoder->getDevice()->getRobustZeroMTLBuffer();
	if (zeroBuf) {
		params.robustZeroAddress = zeroBuf.gpuAddress;
		if (!cmdEncoder->getDevice()->hasResidencySet()) {
			[mtlEncoder useResource: zeroBuf usage: MTLResourceUsageRead];
		}
	}

	// The params live in a GPU-addressable temp buffer (not setBytes) because
	// traversal-time stages reach all per-dispatch state through the params'
	// own device address — that keeps the ray_data traversal payload small,
	// which is a direct traversal-throughput win on Apple GPUs.
	const MVKMTLBufferAllocation* paramsBuf = cmdEncoder->getTempMTLBuffer(sizeof(params));
	params.paramsAddress = paramsBuf->_mtlBuffer.gpuAddress + paramsBuf->_offset;
	memcpy(paramsBuf->getContents(), &params, sizeof(params));
	// Binding at slot 0 already establishes residency for the whole MTLBuffer,
	// which covers the traversal-time reads through paramsAddress (same allocation).
	mtlState.bindBuffer(mtlEncoder, paramsBuf->_mtlBuffer, paramsBuf->_offset, kMVKRTSchedulerBufferIndexParams);
	if (vft) {
		[mtlEncoder setVisibleFunctionTable: vft
							  atBufferIndex: kMVKRTSchedulerBufferIndexVisibleFunctionTable];
	}
	id<MTLBuffer> telBuf = pipeline->getRaygenTelemetryMTLBuffer();
	if (telBuf) {
		pipeline->pollAndPersistRaygenTelemetry();
		[mtlEncoder setBuffer: telBuf
					   offset: 0
					  atIndex: kMVKRTSchedulerBufferIndexRaygenTelemetry];
	}

	// The visible-function table and optional telemetry buffer occupy Metal buffer slots (1 and 2)
	// that the compute state tracker doesn't manage, and the set argument buffers bound by compute
	// dispatches at slots 0-7 were possibly clobbered; make the tracker rebind on the next compute
	// dispatch.
	// ⚠ THE TWO HALVES ARE SEPARATELY GATED — see the knobs above.
	if ( !mvkRTPipeTestNoStateInvalidate() ) {
		if (vft) {
			mtlState._exists.buffers.set(kMVKRTSchedulerBufferIndexVisibleFunctionTable);
			mtlState._bindings.buffers[kMVKRTSchedulerBufferIndexVisibleFunctionTable] = MVKStageResourceBindings::InvalidBuffer();
		}
		if (telBuf) {
			mtlState._exists.buffers.set(kMVKRTSchedulerBufferIndexRaygenTelemetry);
			mtlState._bindings.buffers[kMVKRTSchedulerBufferIndexRaygenTelemetry] = MVKStageResourceBindings::InvalidBuffer();
		}
	}
	if ( !mvkRTPipeTestNoDescSetInvalidate() ) {
		mtlState._exists.descriptorSetData.reset();
	}

	if (launchSizeAddress) {
		[mtlEncoder dispatchThreadgroupsWithIndirectBuffer: indirectArgsBuff->_mtlBuffer
									  indirectBufferOffset: indirectArgsBuff->_offset
									 threadsPerThreadgroup: tgSize];
	} else {
		[mtlEncoder dispatchThreads: MTLSizeMake(_width, _height, _depth)
			  threadsPerThreadgroup: tgSize];
	}

	[mtlEncoder popDebugGroup];	// closes the vkCmdTraceRays group

	// Attribution mode: end the labeled encoder so following plain dispatches
	// get a fresh, correctly-labeled one.
	if (splitEncoder) { cmdEncoder->endCurrentMetalEncoding(); }
}


#pragma mark -
#pragma mark MVKCmdTraceRaysIndirect

VkResult MVKCmdTraceRaysIndirect::setContent(MVKCommandBuffer* cmdBuff,
											 const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
											 const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
											 const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
											 const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
											 VkDeviceAddress indirectDeviceAddress) {
	MVKCmdTraceRays::setContent(cmdBuff,
								pRaygenShaderBindingTable, pMissShaderBindingTable,
								pHitShaderBindingTable, pCallableShaderBindingTable,
								0, 0, 0);
	_indirectDeviceAddress = indirectDeviceAddress;

	return VK_SUCCESS;
}

void MVKCmdTraceRaysIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if ( !_indirectDeviceAddress ) { return; }
	encodeLaunch(cmdEncoder, _indirectDeviceAddress);
}


#pragma mark -
#pragma mark MVKCmdTraceRaysIndirect2

VkResult MVKCmdTraceRaysIndirect2::setContent(MVKCommandBuffer* cmdBuff, VkDeviceAddress indirectDeviceAddress) {
	// The SBT regions live in the VkTraceRaysIndirectCommand2KHR on-GPU; the scheduler
	// reads them from the params' indirectCommand2Address (zeros here are placeholders).
	MVKCmdTraceRays::setContent(cmdBuff, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
	_indirectDeviceAddress = indirectDeviceAddress;

	return VK_SUCCESS;
}

void MVKCmdTraceRaysIndirect2::encode(MVKCommandEncoder* cmdEncoder) {
	if ( !_indirectDeviceAddress ) { return; }
	// width/height/depth sit after the four SBT regions (11 × 8 bytes) in
	// VkTraceRaysIndirectCommand2KHR, so the regular launch-size-address path
	// (conversion dispatch + on-GPU launch clamp) applies at that offset.
	encodeLaunch(cmdEncoder, _indirectDeviceAddress + offsetof(VkTraceRaysIndirectCommand2KHR, width), _indirectDeviceAddress);
}

