/*
 * MVKCmdDraw.mm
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
#include "MVKCmdDraw.h"
#include "MVKCmdRendering.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKBuffer.h"
#include "MVKDevice.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "mvk_datatypes.hpp"
#include <atomic>

// Counts indirect-COUNT draws (the GPU-decided-draw-count path) so a title can be
// checked for whether it uses that path at all, and how much of it
// MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT is overriding. Writes a running total to
// the file named by MVK_INDIRECT_PROBE_FILE, every kIndirectProbeInterval draws so the
// logging cannot dominate the frame. See internal architecture.
static const uint64_t kIndirectProbeInterval = 2000;
static void mvkNoteIndirectCountDraw(uint32_t maxDrawCount, bool forced) {
	static const char* probePath = getenv("MVK_INDIRECT_PROBE_FILE");
	if ( !probePath || !*probePath ) { return; }
	static std::atomic<uint64_t> seen{0}, forcedCnt{0}, maxSeen{0};
	uint64_t n = ++seen;
	if (forced) { ++forcedCnt; }
	uint64_t prevMax = maxSeen.load(std::memory_order_relaxed);
	while (maxDrawCount > prevMax &&
		   !maxSeen.compare_exchange_weak(prevMax, maxDrawCount, std::memory_order_relaxed)) {}
	if (n % kIndirectProbeInterval) { return; }
	if (FILE* f = fopen(probePath, "a")) {
		fprintf(f, "indirectCountDraws=%llu forced=%llu maxDrawCountSeen=%llu\n",
				(unsigned long long)n, (unsigned long long)forcedCnt.load(),
				(unsigned long long)maxSeen.load());
		fclose(f);
	}
}

// Selective variant of MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT (disappearing-objects
// triage): MVK_FORCE_MAX_INDIRECT_DRAW_COUNT_EQ=<N> forces ONLY the indirect-count draws
// whose maxDrawCount is exactly N to ignore their count buffer, so one suspect pass can
// be pinned wide open while the rest of the scene stays legible.
static bool mvkShouldForceMaxIndirectDrawCount(const MVKConfiguration& cfg, uint32_t maxDrawCount) {
	if (cfg.forceMaxIndirectDrawCount) { return true; }
	static const uint32_t forceEq = [] {
		const char* s = getenv("MVK_FORCE_MAX_INDIRECT_DRAW_COUNT_EQ");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	return forceEq && maxDrawCount == forceEq;
}

// ICB test-only knobs (mvkICBTestSkipTailReset, mvkICBTestExecFullCapacity,
// mvkICBTestNoIndexBoundClamp, mvkICBTestNoMeshOnlySlab, mvkICBTestForceEligibleIndex/Eligible)
// live centrally in MVKTestKnobs.h (included via MVKPipeline.h).

// Test-only knob for indirect-draw range-check testing. Restores
// the PRE-FIX bound in mvkIndirectCmdFirstInstance: with it armed BOTH reads (the fallback one and
// a plain draw's own) are bounded only by [buff length], not by the app VkBuffer's own range, so a
// suballocated VkBuffer's neighbour bytes become readable exactly as they were before either fix.
// Default off; never set it outside the gate.
static bool mvkCmdDrawTestNoIndirectRangeLimit() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_CMDDRAW_TEST_NO_INDIRECT_RANGE_LIMIT");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

//  — the two diagnostic driver-truth knobs. wired the two fixtures that WATCH these sites
// (gs_strip's `strip-indexed-indirect-restart-multi`, and the 0x336699 clear that makes a
// discarded store observable), and both were left with a fixture-side diagnostic only: the
// mode proves the harness reaches the site, the `--clear-black` selftest proves the probe reads
// the clear. Neither can show that the DRIVER clause is what keeps them green. These do.

// MVK_GSRESTART_TEST_PARAM_STRIDE_16=1 lowers the restart per-draw param-stride floor in
// MVKCmdDrawIndexedIndirect::encodeGeometryRestart from 32 back to the non-restart path's 16 —
// stride check.
//
// ⚠ THE MUTATION IS LIVE ON THIS HARDWARE, AND MUST BE PRESERVED.
// minUniformBufferOffsetAlignment is 16 on Apple Silicon, so std::max(16, 32) is 32 and
// std::max(16, 16) is 16. The literal is load-bearing and the diagnostic is not inert here.
// GSRestartScanParams is 5 uints (20 B), so at a 16-byte stride sp[i].gatherTGWidth aliases
// sp[i+1].indexCount and sp[N-1] writes 4 bytes past the (16 * drawCount)-byte allocation.
//
// ⚠ THE ALIASING RESOLVES BY SIMD LOCKSTEP WRITE ORDER, NOT BY CONTRACT. A green armed run does
// NOT falsify the floor — it means the window needs iterating (this repo's "1/10 -> 15/15"
// race-gate lesson) or a higher _drawCount. The arm that survives an upstream rebase moving this
// code is checked statically; this knob is the runtime
// half, and the two are deliberately both shipped.
static bool mvkGSRestartTestParamStride16() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_GSRESTART_TEST_PARAM_STRIDE_16");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// MVK_CMDDRAW_TEST_NO_PREPASS_STORE_FLUSH=1 skips the encodeStoreActions(true) that
// MVKCmdDrawIndexed::encode performs before switching to the compute encoder that sanitizes a
// restart-enabled geometry draw's index stream — indirect draw check. The site's own comment
// states the consequence ("the pending clear/content is discarded and the post-feeder render pass
// restart loads garbage"), and `stripsmoke strip-restart` is the fixture that reaches it.
//
// ⚠ THE OBSERVABLE IS THE CLEAR, AND IT ONLY EXISTS BECAUSE OF . Before the clear became
// 0x336699 every "nothing here" probe expected black, so a discarded clear and a landed one were
// byte-identical and this knob would have been armed and inert.
//
// ⚠ UNMEASURED DIRECTION, stated rather than assumed: Vulkan's "undefined" attachment content is
// not contractually non-zero, so a discarded clear could still read back as 0x336699 on this GPU.
// The lane arm records what the probes actually do; if the discard does not reach the probe the
// honest outcome is to change the ARM, not the claim. (standing rule: a check drafted on
// a prediction can exit 0.)
static bool mvkCmdDrawTestNoPrepassStoreFlush() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_CMDDRAW_TEST_NO_PREPASS_STORE_FLUSH");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// mvkICBTestForceEligibleIndex() / mvkICBTestForceEligible() live centrally in MVKTestKnobs.h.

// Test-only knob for the prep-hoist polygon-mode check. Makes the prep hoist's
// look-ahead walk STOP TRACKING dynamic polygon mode, which is the drift this whole design is
// built to avoid: mvkCanUseICBForPlainCountDraw reads st.polygonMode(), so a walk that does not
// follow vkCmdSetPolygonModeEXT predicts Fill for a draw whose live state is Point, plans it as
// ICB, and is caught only by the draw-time re-verification (mispred). Default off; never set it
// outside the gate.
//
// ⚠ THIS REPLACES THE DESIGNED `MVK_HOIST_TEST_NO_STOP_EXEC`, WHICH WAS DELETED RATHER THAN
// SHIPPED. previously: MVKCommandEncoder::beginRendering / beginRenderpass pass
// VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS whenever secondaries are legal in the pass, and
// mvkPlanIndirectCountPrep returns immediately for any contents but INLINE — so the walk can
// never meet a kMVKCommandKindExecuteCommands in a valid program, and its stop case at :4263 is
// defensive only. A knob re-entering it would have needed the probe to record a VUID violation.
static bool mvkHoistTestNoTrackPolygonMode() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_HOIST_TEST_NO_TRACK_POLYGON_MODE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// Test-only knob for the loop-hoist diagnostic test: restores per-iteration
// finalizeDrawState(kMVKGraphicsStageRasterization) inside MVKCmdDraw[Indexed]Indirect::encodeLoop
// so the gate can observe the prepareDraw() count drop (1 vs N) and verify parity. Default off.
static bool mvkIndirectTestFinalizePerIter() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_INDIRECT_TEST_FINALIZE_PER_ITER");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// Note: `st.ibUnknown` is always equivalent to `!st.ib.mtlBuffer` during the hoist walk
// because both are assigned from the same binding in BindIndexBuffer. Use
// MVK_ICB_TEST_FORCE_ELIGIBLE=8 to bypass the null-index-buffer exclusion.
// Count FLOOR (disappearing-objects triage, the cleaner coupling intervention): the
// force-max knobs rasterize EVERY stale block and bury the scene; the floor instead
// raises the GPU-decided count to at least MVK_FORCE_MIN_INDIRECT_DRAW_COUNT, so normal
// frames render untouched and only count DIPS get back-filled with the app buffer's
// stale tail (≈ the previous frame's clusters in a quasi-static scene). Scoped to one
// draw signature by MVK_FORCE_MIN_INDIRECT_DRAW_COUNT_EQ (0 = every count draw). The
// floor rides the normal clamp/ICB paths, so the count/arg instruments keep reporting
// the RAW count word — dips stay visible in the logs while the screen shows the fill.
static uint32_t mvkIndirectCountFloor(uint32_t maxDrawCount) {
	static const uint32_t floorVal = [] {
		const char* s = getenv("MVK_FORCE_MIN_INDIRECT_DRAW_COUNT");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	static const uint32_t floorEq = [] {
		const char* s = getenv("MVK_FORCE_MIN_INDIRECT_DRAW_COUNT_EQ");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	if ( !floorVal || (floorEq && maxDrawCount != floorEq) ) { return 0; }
	return floorVal;
}

// Count-correction profile (MVK_INDIRECT_COUNT_PROFILE, disappearing-objects triage).
// Must match MVKCountAdjust in MVKCommandPipelineStateFactoryShaderSource.h.
struct MVKCountAdjustCPU { uint32_t floor, cap, flags, tailGuard, prefixGuard, trimGuard; };
static const uint32_t kMVKCountAdjustEvenMinusOne = 1u;

// Rule syntax: "<maxDrawCount>[c|i]:<rule>[,<rule>][;...]", rules cap=<N>, evenminus1,
// tailguard[=<bits>] (default 8). Path char optional (absent = both). Example:
//   MVK_INDIRECT_COUNT_PROFILE="129i:cap=8;46c:tailguard"
//
// ⚠ Read the header comment on MVKCountAdjust before adding a `cap`/`evenminus1` rule:
// maxDrawCount is NOT a unique batch identity, and applying one to an honest batch that
// merely shares the number silently drops a real draw every frame.
struct MVKCountProfileRule { uint32_t maxDrawCount; char path; MVKCountAdjustCPU adj; };

static const MVKSmallVector<MVKCountProfileRule>& mvkCountProfileRules() {
	static const MVKSmallVector<MVKCountProfileRule> rules = [] {
		MVKSmallVector<MVKCountProfileRule> out;
		const char* spec = getenv("MVK_INDIRECT_COUNT_PROFILE");
		if ( !spec || !*spec ) { return out; }
		std::string s(spec);
		size_t pos = 0;
		while (pos < s.size()) {
			size_t semi = s.find(';', pos);
			std::string entry = s.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
			pos = (semi == std::string::npos) ? s.size() : semi + 1;
			size_t colon = entry.find(':');
			if (colon == std::string::npos) { continue; }
			std::string key = entry.substr(0, colon);
			std::string body = entry.substr(colon + 1);
			if (key.empty()) { continue; }
			char path = 0;
			if (key.back() == 'c' || key.back() == 'i') { path = key.back(); key.pop_back(); }
			uint32_t mdc = (uint32_t)strtoul(key.c_str(), nullptr, 0);
			if ( !mdc ) { continue; }
			MVKCountAdjustCPU adj = {};
			size_t bp = 0;
			while (bp < body.size()) {
				size_t comma = body.find(',', bp);
				std::string rule = body.substr(bp, comma == std::string::npos ? std::string::npos : comma - bp);
				bp = (comma == std::string::npos) ? body.size() : comma + 1;
				if (rule.rfind("cap=", 0) == 0) {
					adj.cap = (uint32_t)strtoul(rule.c_str() + 4, nullptr, 0);
				} else if (rule == "evenminus1") {
					adj.flags |= kMVKCountAdjustEvenMinusOne;
				} else if (rule == "tailguard") {
					adj.tailGuard = 1;
				} else if (rule == "prefixguard") {
					adj.prefixGuard = 1;
				} else if (rule == "trimguard") {
					adj.trimGuard = 1;
				}
			}
			if (adj.cap || adj.flags || adj.tailGuard || adj.prefixGuard || adj.trimGuard) { out.push_back({mdc, path, adj}); }
		}
		return out;
	}();
	return rules;
}

// pathChar: 'c' = the clamp+loop path, 'i' = the GPU-encoded ICB path. The floor knob rides
// along in the same struct so the two intervention families stay one parameter to the kernels.
static MVKCountAdjustCPU mvkIndirectCountAdjust(uint32_t maxDrawCount, char pathChar) {
	MVKCountAdjustCPU adj = {};
	adj.floor = mvkIndirectCountFloor(maxDrawCount);
	for (auto& r : mvkCountProfileRules()) {
		if (r.maxDrawCount != maxDrawCount) { continue; }
		if (r.path && r.path != pathChar) { continue; }
		adj.cap = r.adj.cap;
		adj.flags = r.adj.flags;
		adj.tailGuard = r.adj.tailGuard;
		adj.prefixGuard = r.adj.prefixGuard;
		adj.trimGuard = r.adj.trimGuard;
		break;
	}
	return adj;
}


#pragma mark -
#pragma mark MVKCmdBindVertexBuffers

template <size_t N>
VkResult MVKCmdBindVertexBuffers<N>::setContent(MVKCommandBuffer* cmdBuff,
												uint32_t firstBinding,
												uint32_t bindingCount,
												const VkBuffer* pBuffers,
												const VkDeviceSize* pOffsets,
												const VkDeviceSize* pSizes,
												const VkDeviceSize* pStrides) {
	_firstBinding = firstBinding;
	_sparseAliasedMask = 0;
	_bindings.clear();	// Clear for reuse
    _bindings.reserve(bindingCount);
    MVKVertexMTLBufferBinding b;
    for (uint32_t bindIdx = 0; bindIdx < bindingCount; bindIdx++) {
        MVKBuffer* mvkBuffer = (MVKBuffer*)pBuffers[bindIdx];
		if ( !mvkBuffer ) {
			// a NULL vertex-buffer binding, which `nullDescriptor` permits
			// (VUID-vkCmdBindVertexBuffers2-pBuffers-04111 forbids it only when the feature is off).
			// Vulkan requires every value fetched through it to be zero
			// (chapters/fxvertex.adoc:811), and no emitted MSL can reach the fetch — Metal's
			// MTLVertexDescriptor performs it before the shader runs.  Binding the device's zero
			// buffer is exact anyway, for a MEASURED reason: an index whose fetch lands inside it
			// reads zeros, and an index whose fetch lands PAST it reads zero too, because an Apple
			// GPU bounds-checks vertex fetch (tests arm V, both slices).
			// ⚠ Before this, `pBuffers[i] == VK_NULL_HANDLE` dereferenced null right here.
			b.mtlBuffer = cmdBuff->getDevice()->getNullVertexMTLBuffer();
			b.offset = 0;
			b.size = 0;
			b.stride = pStrides ? (uint32_t)pStrides[bindIdx] : 0;
			_bindings.push_back(b);
			continue;
		}
        b.mtlBuffer = mvkBuffer->getMTLBuffer();
        b.offset = mvkBuffer->getMTLBufferOffset() + pOffsets[bindIdx];
        if (bindIdx < 32u && mvkBuffer->isSparseAliased()) { _sparseAliasedMask |= (1u << bindIdx); }
		// `size` is the binding's VULKAN RANGE measured from the bound
		// offset, and it is now filled on EVERY path, not only when the app passed `pSizes`.
		// robustBufferAccess2's vertex bound is stated against that range
		// (`VUID-vkCmdDraw-None-02721`), and Metal's own fixed-function bound is the MTLBuffer's
		// length, which is a DIFFERENT and weaker number whenever the VkBuffer is a sub-range of
		// its MTLBuffer (tests test). Nothing read this field before
		// this item, so widening when it is written changes no other behaviour.
		VkDeviceSize vtxRemaining = mvkBuffer->getByteCount() > pOffsets[bindIdx]
		                            ? mvkBuffer->getByteCount() - pOffsets[bindIdx] : 0;
		VkDeviceSize vtxRange = (pSizes && pSizes[bindIdx] != VK_WHOLE_SIZE) ? pSizes[bindIdx] : vtxRemaining;
		// ⚠ NO NARROWING CAST HERE, AND THE FIELD IS 64-BIT ON PURPOSE (end-of-session review
		// R10). This used to be `uint32_t(std::min(...))`. A VkBuffer bound as a vertex buffer
		// may be tens of GiB — `maxBufferLength` can exceed 4 GiB on Apple Silicon and nothing clamps
		// a vertex binding to 4 GiB — so the cast WRAPPED: a 5 GiB range stored 1 GiB, and an
		// exact 4 GiB range stored ZERO. Since this field IS the bound
		// `bindVertexInputBounds` enforces, so a wrapped value silently REPLACES every attribute
		// past the wrapped limit with the format-expanded zero — at 4 GiB exactly, even vertex 0
		// — with no error anywhere. The two readers already compute in uint64 and already
		// saturate the LIMIT they publish at ~0u, so a 64-bit field needs nothing else to be
		// exact.
		b.size = std::min(vtxRange, vtxRemaining);
		b.stride = pStrides ? (uint32_t)pStrides[bindIdx] : 0;
        _bindings.push_back(b);
    }

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdBindVertexBuffers<N>::encode(MVKCommandEncoder* cmdEncoder) {
	for (size_t i = 0; i < _bindings.size(); ++i) {
		const bool isSA = (i < 32u) && (((_sparseAliasedMask >> i) & 1u) != 0u);
		cmdEncoder->noteBoundVertexBufferSparseAlias(_firstBinding + (uint32_t)i, isSA);
	}
	cmdEncoder->getState().bindVertexBuffers(_firstBinding, _bindings.contents());
}

template <size_t N>
uint8_t MVKCmdBindVertexBuffers<N>::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
														 MVKVulkanSharedCommandEncoderState& shared,
														 bool& outIbUnknown,
														 bool& outPushDescMutated,
														 bool& outXfbActive) const {
	(void)shared; (void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
	vk.bindVertexBuffers(_firstBinding, _bindings.contents());
	return kMVKGSHoistDirtyNone;
}

template class MVKCmdBindVertexBuffers<1>;
template class MVKCmdBindVertexBuffers<2>;
template class MVKCmdBindVertexBuffers<8>;


#pragma mark -
#pragma mark MVKCmdBindIndexBuffer

VkResult MVKCmdBindIndexBuffer::setContent(MVKCommandBuffer* cmdBuff,
										   VkBuffer buffer,
										   VkDeviceSize offset,
										   VkIndexType indexType) {
	return setContent(cmdBuff, buffer, offset, VK_WHOLE_SIZE, indexType);
}

VkResult MVKCmdBindIndexBuffer::setContent(MVKCommandBuffer* cmdBuff,
										   VkBuffer buffer,
										   VkDeviceSize offset,
										   VkDeviceSize size,
										   VkIndexType indexType) {
	_binding.vkIndexType = indexType;
	_binding.mtlIndexType = mvkMTLIndexTypeFromVkIndexType(indexType);

	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	_isSparseAliased = (mvkBuffer && mvkBuffer->isSparseAliased());
	if (mvkBuffer) {
		_binding.mtlBuffer = mvkBuffer->getMTLBuffer();
		_binding.offset = mvkBuffer->getMTLBufferOffset() + offset;
		const VkDeviceSize bufBytes = mvkBuffer->getByteCount();
		const VkDeviceSize idxRemaining = (bufBytes > offset) ? (bufBytes - offset) : 0;
		const VkDeviceSize idxRange = (size != VK_WHOLE_SIZE) ? size : idxRemaining;
		_binding.size = std::min(idxRange, idxRemaining);
	} else {
		_binding.mtlBuffer = nullptr;
		// Must be 0 for null buffer.
		_binding.offset = 0;
		_binding.size = size == VK_WHOLE_SIZE ? mvkMTLIndexTypeSizeInBytes((MTLIndexType)_binding.mtlIndexType) : size;
	}

	return VK_SUCCESS;
}

void MVKCmdBindIndexBuffer::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->noteBoundIndexBufferSparseAlias(_isSparseAliased);
    if (_binding.mtlBuffer == nullptr) {
        // In the null buffer case, offset must be 0, and since we don't support nullDescriptor, the indices are undefined.
        // Thus, we can use a simple temporary buffer to stand in for the index buffer here.
        const auto* placeholderBuffer = cmdEncoder->getTempMTLBuffer(_binding.size);
        _binding.mtlBuffer = placeholderBuffer->_mtlBuffer;
        _binding.offset = placeholderBuffer->_offset;
    }

    cmdEncoder->getState().bindIndexBuffer(_binding);
}

uint8_t MVKCmdBindIndexBuffer::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
													MVKVulkanSharedCommandEncoderState& shared,
													bool& outIbUnknown,
													bool& outPushDescMutated,
													bool& outXfbActive) const {
	(void)shared; (void)outPushDescMutated; (void)outXfbActive;
	vk._indexBuffer = _binding;
	outIbUnknown = (_binding.mtlBuffer == nil);
	return kMVKGSHoistDirtyNone;
}


#pragma mark -
#pragma mark Geometry-shader draw support

// This is totally arbitrary, but we're forced to do this because we don't know how many vertices
// there are at encoding time. And this will probably be inadequate for large instanced draws.
// TODO: Consider breaking up such draws using different base instance values. But this will
// require yet more munging of the indirect buffers...
static const uint32_t kMVKMaxDrawIndirectVertexCount = 128 * KIBI;

// Authoritative GS topology gather modes; numeric values MUST match
// cmdDrawGSGatherStripToList, cmdDrawGSRestartScan, cmdDrawGSGatherRestartToList, and
// mvkGSConvertOne in MVKCommandPipelineStateFactoryShaderSource.h.
enum MVKGSGatherMode : uint32_t {
	kMVKGSGatherLineStrip                  = 0,
	kMVKGSGatherTriangleStrip              = 1,
	kMVKGSGatherTriangleFan                = 2,
	kMVKGSGatherLineListWithAdjacency      = 3,
	kMVKGSGatherLineStripWithAdjacency     = 4,
	kMVKGSGatherTriangleListWithAdjacency  = 5,
	kMVKGSGatherTriangleStripWithAdjacency = 6,
	kMVKGSGatherPointListRestart           = 7,
	kMVKGSGatherLineListRestart            = 8,
	kMVKGSGatherTriangleListRestart        = 9,
	kMVKGSGatherNone                       = ~0u,
};

// Transform feedback tier A: validates that a transform-feedback draw is within the emulation's supported
// class; reports VK_ERROR_FEATURE_NOT_PRESENT and returns false otherwise (never a silent
// mis-capture). Like mvkValidateGSDraw this must run BEFORE the stage loop: once the loop opens a
// compute encoder the render pass has ended, and bailing out from inside it would leave the render
// pass un-restarted.
//
// Vulkan captures vertices as primitive assembly generates them, so a strip or fan repeats shared
// vertices in the capture. This pass writes one record per capture-dispatch vertex, which matches
// only for list topologies; strips and fans run through the cmdXfbExpandIndices pre-pass instead
// (tier B), which synthesizes a primitive-order index stream the INDEXED capture path consumes —
// `xfbGatherMode` reports which expansion the draw needs (kMVKGSGatherNone for lists).
static bool mvkValidateXfbDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
							   bool indexed, const char* cmdName, MVKGSGatherMode& xfbGatherMode,
							   bool* pXfbRestart = nullptr) {
	xfbGatherMode = kMVKGSGatherNone;
	if (pXfbRestart) { *pXfbRestart = false; }
	if ( !cmdEncoder->getXfbState().isActive ) {
		// The shader stores through the capture buffers unconditionally, so with no active capture
		// there is no bound state to write into and nothing sensible to bind.
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): a transform-feedback pipeline requires an active vkCmdBeginTransformFeedbackEXT.", cmdName);
		return false;
	}

	// Classify on the ENCODE-TIME topology. A dynamic-topology pipeline used to be a blanket
	// reject because the MTL render state collapses fans/adjacency to plain MTLPrimitiveTypes —
	// the encoder's Vulkan-value shadow (set by MVKCmdSetPrimitiveTopology) now classifies it as
	// precisely as a static one. Drawing before any set is invalid usage; structured reject.
	VkPrimitiveTopology xfbTopology = cmdEncoder->getVkGraphics().getVkPrimitiveTopology();
	if (xfbTopology == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): a transform-feedback draw on a dynamic-topology pipeline requires a prior vkCmdSetPrimitiveTopology.", cmdName);
		return false;
	}
	switch (xfbTopology) {
		case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
			break;
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
			xfbGatherMode = kMVKGSGatherLineStrip;
			break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
			xfbGatherMode = kMVKGSGatherTriangleStrip;
			break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
			// The capture side expands fans fine, but the rasterization stage of a tier B
			// capture-while-rasterizing pipeline draws the ORIGINAL topology, and Metal has no
			// fans (the non-xfb fan rewrite runs through the indirect path this emulation
			// refuses). D3D has no fans at all, so DXVK never produces this shape.
			if ( !pipeline->isRasterizationDisabled() ) {
				cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): a triangle-fan topology is not supported with transform feedback while rasterizing.", cmdName);
				return false;
			}
			xfbGatherMode = kMVKGSGatherTriangleFan;
			break;
		default:
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): adjacency and patch primitive topologies are not supported with transform feedback.", cmdName);
			return false;
	}

	// Restart cuts change the primitive stream data-dependently. A STRIP capture follows the cuts
	// through the restart-aware expansion (cmdDrawGSRestartScan + cmdXfbRestartEmitIndices; the
	// primitive count is then GPU-computed via the indirect-capture machinery). The
	// fan expansion does not compose with cuts, and a list topology never legally restarts
	// (no primitive_topology_list_restart); those refuse rather than mis-capture.
	if (indexed && cmdEncoder->getVkGraphics().isPrimitiveRestartEnabled()) {
		bool stripRestart = (xfbGatherMode == kMVKGSGatherLineStrip || xfbGatherMode == kMVKGSGatherTriangleStrip);
		if (stripRestart && pXfbRestart) {
			*pXfbRestart = true;
		} else {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): primitive restart is not supported with transform feedback.", cmdName);
			return false;
		}
	}

	// Every buffer the shader captures to must be bound, or its store would land nowhere.
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		if (pipeline->getXfbStride(xfbBuff) && !cmdEncoder->getXfbState().buffers[xfbBuff].mtlBuffer) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the vertex shader captures to transform-feedback buffer %u, but no buffer is bound there.", cmdName, xfbBuff);
			return false;
		}
	}
	return true;
}

// Primitives a strip/fan/adjacency/list-restart draw assembles from the given vertex count
// (shared by the GS gather and the transform-feedback expansion — one formula, so the raster and capture
// paths can never disagree), and the vertex count of the xfb capture's primitive-order expansion.
static uint32_t mvkGSGatherIVP(MVKGSGatherMode mode) {
	switch (mode) {
		case kMVKGSGatherPointListRestart:           return 1;
		case kMVKGSGatherLineStrip:
		case kMVKGSGatherLineListRestart:            return 2;
		case kMVKGSGatherTriangleStrip:
		case kMVKGSGatherTriangleFan:
		case kMVKGSGatherTriangleListRestart:        return 3;
		case kMVKGSGatherLineListWithAdjacency:
		case kMVKGSGatherLineStripWithAdjacency:     return 4;
		case kMVKGSGatherTriangleListWithAdjacency:
		case kMVKGSGatherTriangleStripWithAdjacency: return 6;
		default:                                     return 0;
	}
}
static uint32_t mvkStripFanPrimCount(MVKGSGatherMode mode, uint32_t vtxCount) {
	switch (mode) {
		case kMVKGSGatherLineStrip:                  return vtxCount >= 2 ? (vtxCount - 1) : 0;
		case kMVKGSGatherTriangleStrip:
		case kMVKGSGatherTriangleFan:                return vtxCount >= 3 ? (vtxCount - 2) : 0;
		case kMVKGSGatherLineListWithAdjacency:      return vtxCount / 4;
		case kMVKGSGatherLineStripWithAdjacency:     return vtxCount >= 4 ? (vtxCount - 3) : 0;
		case kMVKGSGatherTriangleListWithAdjacency:  return vtxCount / 6;
		case kMVKGSGatherTriangleStripWithAdjacency: return vtxCount >= 6 ? ((vtxCount - 4) / 2) : 0;
		case kMVKGSGatherPointListRestart:           return vtxCount;
		case kMVKGSGatherLineListRestart:            return vtxCount / 2;
		case kMVKGSGatherTriangleListRestart:        return vtxCount / 3;
		default:                                     return 0;
	}
}
static uint64_t mvkXfbExpandedVertexCount(MVKGSGatherMode mode, uint32_t vtxCount) {
	if (mode == kMVKGSGatherNone) { return vtxCount; }
	return uint64_t(mvkStripFanPrimCount(mode, vtxCount)) * mvkGSGatherIVP(mode);
}

// Transform feedback tier A: the per-buffer capture capacity, measured from the bound offset — which is
// where the capture shader's pointer starts, so a buffer's Vulkan size IS its capacity. Flooring to
// 4 (or 2 for 16-bit odd-2B XfbStride) keeps capacity aligned to the capture ABI.
static VkDeviceSize mvkXfbCapacity(const MVKXfbMTLBufferBinding& binding, uint32_t stride = 0) {
	uint32_t align = (stride && (stride & 3u) != 0u) ? 2u : 4u;
	return mvkAlignByteCount(binding.size, align, true);
}

// Transform feedback tier A: bytes this draw captures to each xfb buffer, saturated at the capacity —
// beyond it the shader's whole-vertex guard captures nothing, so the running counters must not run
// away (or overflow) either.
static void mvkXfbDrawBytes(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
							uint32_t vertexCount, uint32_t instanceCount, VkDeviceSize* drawBytes) {
	auto& xfbState = cmdEncoder->getXfbState();
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		uint32_t stride = pipeline->getXfbStride(xfbBuff);
		VkDeviceSize bytes = VkDeviceSize(vertexCount) * instanceCount * stride;
		drawBytes[xfbBuff] = std::min(bytes, mvkXfbCapacity(xfbState.buffers[xfbBuff], stride));
	}
}

// Transform feedback: the GS sibling of mvkXfbDrawBytes — each buffer accounts by ITS stream's
// records (a multi-stream GS partitions the buffers by stream; a single-stream pipeline reports
// the same records for every captured-to buffer).
static void mvkGSXfbDrawBytes(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
							  uint32_t gsPrimCount, uint32_t instanceCount, VkDeviceSize* drawBytes) {
	auto& xfbState = cmdEncoder->getXfbState();
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		uint32_t stride = pipeline->getXfbStride(xfbBuff);
		VkDeviceSize bytes = VkDeviceSize(gsPrimCount) * pipeline->getGSXfbRecordsForBuffer(xfbBuff)
						   * instanceCount * stride;
		drawBytes[xfbBuff] = std::min(bytes, mvkXfbCapacity(xfbState.buffers[xfbBuff], stride));
	}
}

// Transform feedback tier B: vertices per assembled primitive for the topologies the capture supports
// (mvkValidateXfbDraw already rejected everything else). Strips and fans report their expanded
// list equivalent — the capture dispatch consumes the primitive-order expansion, whose record
// stream is whole primitives of exactly this many vertices.
static uint32_t mvkXfbVertsPerPrimitive(VkPrimitiveTopology topology) {
	switch (topology) {
		case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return 1;
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return 2;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:   return 3;
		default:                                   return 0;
	}
}

// Transform feedback slice 3b: encodes the capture-parameter build for a transform-feedback draw whose
// running byte counters live GPU-side (a resumed capture, or a draw a stream query must count —
// the statistics accumulate in the same dispatch, so a query forces the GPU-counter path). MUST
// run BEFORE finalizeDrawState(), which rebinds the compute encoder with the capture shader's own
// pipeline and buffers. Returns false (having reported) if the draw must be skipped.
static bool mvkEncodeXfbPreDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
								uint32_t vertexCount, uint32_t gsPrimCount, uint32_t instanceCount) {
	auto& xfbState = cmdEncoder->getXfbState();
	bool queryActive = (xfbState.queryResultsBuffer != nil);
	bool isGS = pipeline->isGSXfbPipeline();
	// Transform feedback: a dynamic-emit GS capture's byte totals are GPU-computed after the
	// draw, so the running counters must live GPU-side for the post-draw scan to advance them —
	// this dispatch then only publishes the window (drawBytes = 0), and the query statistics
	// accumulate in the scan instead (data-dependent counts).
	bool dynGSCapture = isGS && pipeline->isGSXfbDynamic();
	if ((queryActive || dynGSCapture) && !cmdEncoder->promoteXfbCountersToGPU()) { return false; }
	if ( !xfbState.gpuCounters ) { return true; }	// CPU counters need no dispatch.

	VkDeviceSize drawBytes[kMVKMaxTransformFeedbackBuffers];
	if (isGS) { mvkGSXfbDrawBytes(cmdEncoder, pipeline, gsPrimCount, instanceCount, drawBytes); }
	else      { mvkXfbDrawBytes(cmdEncoder, pipeline, vertexCount, instanceCount, drawBytes); }
	if (dynGSCapture) { for (auto& db : drawBytes) { db = 0; } }
	// The buffers this shader actually captures to (stride != 0) are the ones whose running total
	// the window clamps and this draw advances; encodeXfbBuildParams derives that set from these.
	// The per-buffer streams restrict the query's written-min to the query stream's buffers.
	uint32_t strides[kMVKMaxTransformFeedbackBuffers];
	uint32_t bufferStreams[kMVKMaxTransformFeedbackBuffers];
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		strides[xfbBuff] = pipeline->getXfbStride(xfbBuff);
		bufferStreams[xfbBuff] = isGS ? pipeline->getGSXfbBufferStream(xfbBuff) : 0;
	}
	// A capturing GS's records are whole assembled OUTPUT primitives ON THE QUERY'S STREAM (a
	// non-rasterized stream is points-only, records == primitives; a stream this module never
	// emits to reports 0 records -> statistics {0, 0}); a VS capture divides by the draw's
	// (list-equivalent) input topology and only stream 0 ever has primitives.
	uint32_t queryStream = xfbState.queryStream;
	uint32_t queryVertsPerPrim = 0, queryDrawVerts = 0;
	if (queryActive && !dynGSCapture) {
		if (isGS) {
			queryVertsPerPrim = (queryStream == pipeline->getGSRasterizationStream()) ? pipeline->getGSXfbVertsPerOutPrim() : 1;
			// Saturating: a stream that is emitted to but not captured escapes the per-buffer
			// overflow guards, and a wrapped product would mis-report the statistics (review-caught).
			queryDrawVerts = uint32_t(std::min<uint64_t>(uint64_t(gsPrimCount) * pipeline->getGSXfbRecordsForStream(queryStream), UINT32_MAX));
		} else {
			// The ENCODE-TIME topology: a dynamic-topology pipeline's static value can even be an
			// adjacency (never assemblable here) while the set value is a plain strip/list.
			queryVertsPerPrim = mvkXfbVertsPerPrimitive(cmdEncoder->getVkGraphics().getVkPrimitiveTopology());
			queryDrawVerts = (queryStream == 0) ? vertexCount : 0;
		}
	}

	// The pending render-pass store actions must be flushed before switching to compute.
	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
	return cmdEncoder->encodeXfbBuildParams(mtlEncoder, drawBytes, strides, queryVertsPerPrim, queryDrawVerts, instanceCount,
											queryStream, bufferStreams);
}

// Transform feedback tier B: encodes the strip/fan -> primitive-order index expansion for a
// transform-feedback draw, returning the synthesized uint32 index buffer the INDEXED capture
// dispatch consumes in place of one record per input vertex. The primitive and expanded counts
// are derived HERE from the draw's input vertex count — the same derivation the caller sized the
// capture with — so the index buffer and the dispatch can never disagree. MUST run BEFORE
// finalizeDrawState() for the same reason as mvkEncodeXfbPreDraw. For an indexed draw, `pIbb` is
// the (uint8-converted) app index binding and `idxBuffOffset` the byte offset of the draw's first
// index: the buffer is bound 4-byte aligned — a uint16 stream's odd-element offset cannot ride a
// Metal buffer offset — with the remainder folded into the kernel's element base. Returns nullptr
// (having reported) if the draw must be skipped.
static const MVKMTLBufferAllocation* mvkEncodeXfbExpandIndices(MVKCommandEncoder* cmdEncoder,
															   MVKGSGatherMode mode, uint32_t inputVtxCount,
															   const MVKIndexMTLBufferBinding* pIbb,
															   VkDeviceSize idxBuffOffset) {
	id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getCmdXfbExpandIndicesMTLComputePipelineState();
	if ( !cps ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that expands a strip or fan transform-feedback draw to primitive order.");
		return nullptr;
	}
	uint32_t primCount = mvkStripFanPrimCount(mode, inputVtxCount);
	uint64_t expandedCount = mvkXfbExpandedVertexCount(mode, inputVtxCount);
	auto* idxBuff = cmdEncoder->getTempMTLBuffer(size_t(expandedCount) * sizeof(uint32_t), true);
	if ( !idxBuff ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the primitive-order index stream for a strip or fan transform-feedback draw.");
		return nullptr;
	}

	// Must match the XfbExpandIndicesParams struct the cmdXfbExpandIndices kernel consumes.
	struct { uint32_t primCount, mode, srcIndexed, srcIndex32, srcIndexBase; } params
		= { primCount, uint32_t(mode), 0, 0, 0 };

	// The pending render-pass store actions must be flushed before switching to compute.
	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlEncoder, cps);
	state.bindBuffer(mtlEncoder, idxBuff->_mtlBuffer, idxBuff->_offset, 0);
	if (pIbb) {
		VkDeviceSize alignedOffset = idxBuffOffset & ~VkDeviceSize(3);
		size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)pIbb->mtlIndexType);
		params.srcIndexed = 1;
		params.srcIndex32 = (pIbb->mtlIndexType == MTLIndexTypeUInt32) ? 1 : 0;
		params.srcIndexBase = uint32_t((idxBuffOffset - alignedOffset) / idxSize);
		state.bindBuffer(mtlEncoder, pIbb->mtlBuffer, alignedOffset, 1);
	} else {
		// Non-indexed draw: the source stream is unread (srcIndexed guards), but Metal still
		// requires every argument bound, so ALIAS the destination.
		state.bindBuffer(mtlEncoder, idxBuff->_mtlBuffer, idxBuff->_offset, 1);
	}
	state.bindStructBytes(mtlEncoder, &params, 2);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlEncoder dispatchThreads: MTLSizeMake(expandedCount, 1, 1)
			  threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	} else {
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(expandedCount, cps.threadExecutionWidth), 1, 1)
					threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	}
	return idxBuff;
}

// Transform feedback tier A: binds the transform-feedback capture buffers and the ulong[8] parameter
// array for a VS-as-compute capture dispatch, then advances the encoder's capture byte counters
// past the vertices this draw captures (Vulkan accumulates the capture across every draw between
// Begin and End). The draw must already have passed mvkValidateXfbDraw(), and — on the GPU-counter
// path — mvkEncodeXfbPreDraw() must already have built the parameters.
//
// The parameter ABI is the one documented on CompilerMSL::Options::capture_xfb_outputs: [0..3] are
// per-buffer start bytes, [4..7] per-buffer capacities measured from the SAME base as the start and
// the bound pointer. The shader's own whole-vertex guard drops any capture that would exceed it.
//
// Every bind here goes through the compute encoder state TRACKER rather than a raw setBuffer:
// implicit buffer indices descend as a pipeline's vertex bindings grow (down to 0 at the ~19
// bindings), so they can collide with the low indices cmdXfbBuildParams
// binds. The tracker caches buffer binds by index, so a raw bind behind its back would let a later
// tracked bind of the same index be skipped — leaving the shader reading the build kernel's
// operands as capture state.
static void mvkEncodeXfbCaptureBindings(MVKCommandEncoder* cmdEncoder,
										id<MTLComputeCommandEncoder> mtlEncoder,
										MVKGraphicsPipeline* pipeline,
										uint32_t vertexCount, uint32_t instanceCount) {
	auto& xfbState = cmdEncoder->getXfbState();
	const auto& implicit = pipeline->getImplicitBuffers(kMVKShaderStageVertex, cmdEncoder->drawSamplerLoweringSlot()).ids;
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();

	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		if ( !pipeline->getXfbStride(xfbBuff) ) { continue; }	// Not captured to; not bound in the MSL.
		auto& binding = xfbState.buffers[xfbBuff];
		state.bindBuffer(mtlEncoder, binding.mtlBuffer, binding.offset, implicit[getXfbCaptureImplicitBuffer(xfbBuff)]);
	}

	if (xfbState.gpuCounters) {
		// cmdXfbBuildParams wrote this draw's parameters, and already advanced the counters.
		state.bindBuffer(mtlEncoder, xfbState.paramsBuffer->_mtlBuffer, xfbState.paramsBuffer->_offset,
						 implicit[MVKImplicitBuffer::XfbParams]);
		return;
	}

	VkDeviceSize drawBytes[kMVKMaxTransformFeedbackBuffers];
	mvkXfbDrawBytes(cmdEncoder, pipeline, vertexCount, instanceCount, drawBytes);
	uint64_t xfbParams[2 * kMVKMaxTransformFeedbackBuffers] = {};
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		uint32_t stride = pipeline->getXfbStride(xfbBuff);
		if ( !stride ) { continue; }
		VkDeviceSize capacity = mvkXfbCapacity(xfbState.buffers[xfbBuff], stride);
		xfbParams[xfbBuff] = xfbState.capturedBytes[xfbBuff];
		xfbParams[kMVKMaxTransformFeedbackBuffers + xfbBuff] = capacity;
		xfbState.capturedBytes[xfbBuff] = std::min(xfbState.capturedBytes[xfbBuff] + drawBytes[xfbBuff], capacity);
	}
	cmdEncoder->setComputeBytes(mtlEncoder, xfbParams, sizeof(xfbParams), implicit[MVKImplicitBuffer::XfbParams]);
}

// Transform feedback: validates a transform-feedback draw through a capturing geometry
// pipeline, and derives its capture accounting. Same contract as mvkValidateXfbDraw (run BEFORE
// the stage loop; never garbage). The INPUT topology needs no restriction — capture happens on
// the GS's OUTPUT stream and the strip/fan input expansion is the gather's business — but a
// restart-gather draw's primitive count is GPU-computed, which the capture byte accounting
// cannot follow yet. A draw OUTSIDE an active Begin/End window is LEGAL and must rasterize with
// capture simply inactive (review-caught: the draw used to be dropped whole): `captureActive`
// comes back false and the raster stage binds inert zero-capacity capture state instead.
static bool mvkValidateGSXfbDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
								 bool gsRestart, uint32_t gsPrimCount, uint32_t instanceCount,
								 const char* cmdName, bool& captureActive, uint32_t& accountRecs) {
	captureActive = false;
	accountRecs = 0;
	auto& xfbState = cmdEncoder->getXfbState();
	// A dynamic-emit module's per-thread count store is UNGUARDED and runs on EVERY draw —
	// including capture-inactive ones — so its thread-ordinal bound must hold regardless of the
	// window state (review-caught: the isActive early-return used to skip this, letting a
	// wrapped gsPrimCount*gsInvocations*instanceCount undersize the counts buffer under unguarded stores).
	const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	const uint64_t primInv = uint64_t(gsPrimCount) * gsInvocations;
	if (pipeline->isGSXfbDynamic() &&
		(primInv > UINT32_MAX || primInv * instanceCount > UINT32_MAX / sizeof(uint32_t))) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the geometry shader's emitted-primitive count records overflow the transform-feedback accounting.", cmdName);
		return false;
	}
	if ( !xfbState.isActive ) { return true; }	// Legal: rasterize without capturing.
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		if (pipeline->getXfbStride(xfbBuff) && !xfbState.buffers[xfbBuff].mtlBuffer) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the geometry shader captures to transform-feedback buffer %u, but no buffer is bound there.", cmdName, xfbBuff);
			return false;
		}
	}
	// The mesh shader computes the record byte address in uint32 INCLUDING the instance term
	// ((wgY*primCount + gid) * recordsPerInputPrim[stream] * stride), so the guard must bound the
	// whole draw's record bytes PER BUFFER (each buffer addresses by its own stream's records —
	// across all streams), not just one instance's records — a wrapped address could land back inside the window
	// and corrupt earlier records (review-caught).
	uint64_t recs = uint64_t(gsPrimCount) * pipeline->getGSXfbRecordsPerInputPrim();
	if (recs > UINT32_MAX) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the geometry shader's capture record bytes overflow the transform-feedback accounting.", cmdName);
		return false;
	}
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
		uint32_t stride = pipeline->getXfbStride(b);
		if ( !stride ) { continue; }
		uint64_t bufBytes = uint64_t(gsPrimCount) * pipeline->getGSXfbRecordsForBuffer(b) * instanceCount * stride;
		if (bufBytes > UINT32_MAX) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the geometry shader's capture record bytes overflow the transform-feedback accounting.", cmdName);
			return false;
		}
	}
	captureActive = true;
	accountRecs = uint32_t(recs);
	return true;
}

// Transform feedback: per-draw state of a dynamic-emit GS capture, produced by
// mvkPrepareGSXfbDynDrawState / mvkEncodeGSXfbCaptureBindings and consumed by the post-draw
// scan/compact chain.
typedef struct MVKGSXfbDynDrawState {
	const MVKMTLBufferAllocation* scratch[kMVKMaxTransformFeedbackBuffers] = {};	// worst-case capture scratch, per used buffer
	const MVKMTLBufferAllocation* counts = nullptr;				// per-thread emitted-primitive counts
	const MVKMTLBufferAllocation* dynScanParamsBuff = nullptr;	// GPU-patched XfbGSDynScanParams (indirect / restart)
	const MVKMTLBufferAllocation* dynCompactParamsBuff = nullptr;	// GPU-patched XfbGSDynCompactParams (indirect / restart)
	size_t scratchBytes[kMVKMaxTransformFeedbackBuffers] = {};	// byte capacity of each scratch[b]
	uint32_t threadCount = 0;									// max live mesh threads (counts[] / prefix[] length)
	bool needsCompact = false;									// capture active: run the post-draw chain
	bool preAllocated = false;									// counts/scratch already allocated up front
} MVKGSXfbDynDrawState;

// Reject both nullptr (> 64 KiB OOM) and shared 64 KiB emergency buffers
// (isEmergency()) before encoding any GPU compute/mesh write against GS temp buffers.
// getTempMTLBuffer() has already latched noteEncodingOutOfMemory() on either refusal.
static inline bool mvkValidWritableTempAlloc(const MVKMTLBufferAllocation* alloc) {
	if (!alloc || !alloc->_mtlBuffer) { return false; }
	return !alloc->isEmergency() || mvkGSTestNoOOMGuard();
}

// Validates an indirect GS-XFB draw and promotes counters to GPU when capture is active.
static bool mvkValidateGSXfbIndirectDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
										 const char* cmdName, bool& captureActive) {
	captureActive = false;
	auto& xfbState = cmdEncoder->getXfbState();
	if ( !xfbState.isActive ) { return true; }	// Legal: rasterize without capturing.
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		if (pipeline->getXfbStride(xfbBuff) && !xfbState.buffers[xfbBuff].mtlBuffer) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the geometry shader captures to transform-feedback buffer %u, but no buffer is bound there.", cmdName, xfbBuff);
			return false;
		}
	}
	if ( !cmdEncoder->promoteXfbCountersToGPU() ) { return false; }
	if ( !mvkValidWritableTempAlloc(xfbState.runningCounters) || !mvkValidWritableTempAlloc(xfbState.paramsBuffer) ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "%s(): transform-feedback GPU counter buffers unavailable.", cmdName);
		return false;
	}
	captureActive = true;
	return true;
}

// Up-front OOM-safe allocator for dynamic-emit GS-XFB buffers (and GPU-patched
// scan/compact params when gpuThreadCount is true on indirect or restart GS-XFB draws).
static bool mvkPrepareGSXfbDynDrawState(MVKCommandEncoder* cmdEncoder,
										MVKGraphicsPipeline* pipeline,
										uint32_t maxDynThreads,
										bool captureActive,
										bool gpuThreadCount,
										MVKGSXfbDynDrawState& dynState) {
	dynState = {};
	if (maxDynThreads == 0) { captureActive = false; }
	const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	const uint32_t wcRecs = pipeline->getGSXfbRecordsPerInputPrim() / gsInvocations;
	dynState.threadCount = maxDynThreads;
	dynState.counts = cmdEncoder->getTempMTLBuffer(std::max<size_t>(size_t(maxDynThreads) * sizeof(uint32_t), 16), true);
	if ( !mvkValidWritableTempAlloc(dynState.counts) ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the emitted-primitive count buffer for a dynamic-emit geometry-shader transform-feedback draw.");
		return false;
	}
	if (captureActive) {
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			uint32_t stride = pipeline->getXfbStride(xfbBuff);
			if ( !stride ) { continue; }
			size_t sb = std::max<size_t>(size_t(maxDynThreads) * wcRecs * stride, 16);
			dynState.scratch[xfbBuff] = cmdEncoder->getTempMTLBuffer(sb, true);
			if ( !mvkValidWritableTempAlloc(dynState.scratch[xfbBuff]) ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the capture scratch buffer for a dynamic-emit geometry-shader transform-feedback draw.");
				return false;
			}
			dynState.scratchBytes[xfbBuff] = sb;
		}
		if (gpuThreadCount) {
			id<MTLComputePipelineState> compactCPS = cmdEncoder->getCommandEncodingPool()->getCmdXfbGSDynCompactMTLComputePipelineState();
			if ( !compactCPS ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the dynamic-emit transform-feedback compact compute pipeline.");
				return false;
			}
			auto& xfbState = cmdEncoder->getXfbState();
			const uint32_t xfbK = pipeline->getGSXfbVertsPerOutPrim();
			bool queryCounts = (xfbState.queryResultsBuffer != nil) &&
							   (pipeline->getGSXfbRecordsForStream(xfbState.queryStream) != 0);
			struct {
				uint32_t threadCount, vertsPerPrim;
				uint32_t stride[kMVKMaxTransformFeedbackBuffers];
				uint32_t queryActive, compactTGWidth, wcRecsPerThread;
			} scanParams = { 0u, xfbK, {}, queryCounts ? 1u : 0u,
							 (uint32_t)compactCPS.threadExecutionWidth, wcRecs };
			struct {
				uint32_t threadCount, vertsPerPrim, wcRecsPerThread, recsPerThreadRegion;
				uint32_t stride[kMVKMaxTransformFeedbackBuffers];
			} compactParams = { 0u, xfbK, wcRecs, wcRecs, {} };
			for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
				scanParams.stride[b] = pipeline->getXfbStride(b);
				compactParams.stride[b] = pipeline->getXfbStride(b);
			}
			dynState.dynScanParamsBuff = cmdEncoder->getTempMTLBuffer(sizeof(scanParams));
			dynState.dynCompactParamsBuff = cmdEncoder->getTempMTLBuffer(sizeof(compactParams));
			if ( !mvkValidWritableTempAlloc(dynState.dynScanParamsBuff) ||
				 !mvkValidWritableTempAlloc(dynState.dynCompactParamsBuff) ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate GPU-patched dynamic GS-XFB parameter buffers.");
				return false;
			}
			memcpy((char*)[dynState.dynScanParamsBuff->_mtlBuffer contents] + dynState.dynScanParamsBuff->_offset,
				   &scanParams, sizeof(scanParams));
			memcpy((char*)[dynState.dynCompactParamsBuff->_mtlBuffer contents] + dynState.dynCompactParamsBuff->_offset,
				   &compactParams, sizeof(compactParams));
		}
	}
	dynState.needsCompact = captureActive;
	dynState.preAllocated = true;
	return true;
}

static bool mvkEncodeGSXfbCaptureBindings(MVKCommandEncoder* cmdEncoder,
										  MVKGraphicsPipeline* pipeline,
										  uint32_t gsPrimCount,
										  uint32_t recordsPerInstance, uint32_t instanceCount,
										  bool captureActive,
										  MVKGSXfbDynDrawState& dynState) {
	auto& xfbState = cmdEncoder->getXfbState();
	auto* mvkDev = cmdEncoder->getDevice();
	id<MTLRenderCommandEncoder> mtlRendEnc = cmdEncoder->_mtlRenderEncoder;
	MVKMetalGraphicsCommandEncoderState& gfxState = cmdEncoder->getMtlGraphics();
	// The converter maps capture buffer b ASCENDING from the Metal index of the HIGHEST reserved
	// xfb binding (reserved Metal indices DESCEND as bindings rise), so bind with the same base.
	NSUInteger xfbBufBase = mvkDev->getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbBufferBindingBase + 3);
	NSUInteger paramsIdx = mvkDev->getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbParamsBufferBinding);
	bool dynamic = pipeline->isGSXfbDynamic();

	if (dynamic) {
		// The counts store is unguarded in the module, so bind the real-sized counts buffer for
		// EVERY dynamic draw; the capture stores are window-guarded, so an inactive draw's scratch
		// can be an inert placeholder behind a zero-capacity window. An instanceCount of 0
		// dispatches no mesh threads at all, so it degrades to the inactive shape (nothing is
		// written or captured) rather than allocating zero-sized temp buffers.
		if (!dynState.preAllocated) {
			if (instanceCount == 0) { captureActive = false; }
			const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
			dynState.threadCount = gsPrimCount * gsInvocations * instanceCount;	// bounded by the dyn guard in mvkValidateGSXfbDraw
			dynState.counts = cmdEncoder->getTempMTLBuffer(std::max<size_t>(size_t(dynState.threadCount) * sizeof(uint32_t), 16), true);
			if ( !mvkValidWritableTempAlloc(dynState.counts) ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the emitted-primitive count buffer for a dynamic-emit geometry-shader transform-feedback draw.");
				return false;
			}
		} else {
			captureActive = dynState.needsCompact;
		}
		gfxState.bindMeshBuffer(mtlRendEnc, dynState.counts->_mtlBuffer, dynState.counts->_offset,
								mvkDev->getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshXfbCountsBufferBinding));
		uint64_t scratchParams[2 * kMVKMaxTransformFeedbackBuffers] = {};
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			uint32_t stride = pipeline->getXfbStride(xfbBuff);
			if ( !stride ) { continue; }
			if (captureActive) {
				size_t scratchBytes = 0;
				if (!dynState.preAllocated) {
					// Worst-case scratch: every live thread's full record region (validated <= UINT32_MAX bytes).
					scratchBytes = size_t(recordsPerInstance) * instanceCount * stride;
					dynState.scratch[xfbBuff] = cmdEncoder->getTempMTLBuffer(scratchBytes, true);
					if ( !mvkValidWritableTempAlloc(dynState.scratch[xfbBuff]) ) {
						cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the capture scratch buffer for a dynamic-emit geometry-shader transform-feedback draw.");
						return false;
					}
					dynState.scratchBytes[xfbBuff] = scratchBytes;
				} else {
					scratchBytes = dynState.scratchBytes[xfbBuff];
				}
				scratchParams[kMVKMaxTransformFeedbackBuffers + xfbBuff] = scratchBytes;	// start = 0, cap = whole scratch
				gfxState.bindMeshBuffer(mtlRendEnc, dynState.scratch[xfbBuff]->_mtlBuffer, dynState.scratch[xfbBuff]->_offset, xfbBufBase + xfbBuff);
			} else {
				// Inactive window: zero-capacity params drop every capture store, so the already-
				// bound counts buffer serves as the inert scratch placeholder (no extra allocation).
				gfxState.bindMeshBuffer(mtlRendEnc, dynState.counts->_mtlBuffer, dynState.counts->_offset, xfbBufBase + xfbBuff);
			}
		}
		gfxState.bindMeshBytes(mtlRendEnc, scratchParams, sizeof(scratchParams), paramsIdx);
		dynState.needsCompact = captureActive;
		return true;
	}

	if ( !captureActive ) {
		// Legal draw outside a Begin/End window (or the End-fold case): the mesh shader still
		// dereferences its capture arguments, so bind an inert placeholder everywhere and a
		// zero-capacity params block — the whole-primitive guard then drops every store.
		const MVKMTLBufferAllocation* placeholder = cmdEncoder->getTempMTLBuffer(16);
		if ( !mvkValidWritableTempAlloc(placeholder) ) {
			cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the inactive-capture placeholder for a geometry-shader transform-feedback draw.");
			return false;
		}
		uint64_t zeroParams[2 * kMVKMaxTransformFeedbackBuffers] = {};
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			if ( !pipeline->getXfbStride(xfbBuff) ) { continue; }
			gfxState.bindMeshBuffer(mtlRendEnc, placeholder->_mtlBuffer, placeholder->_offset, xfbBufBase + xfbBuff);
		}
		gfxState.bindMeshBytes(mtlRendEnc, zeroParams, sizeof(zeroParams), paramsIdx);
		return true;
	}

	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		if ( !pipeline->getXfbStride(xfbBuff) ) { continue; }
		auto& binding = xfbState.buffers[xfbBuff];
		gfxState.bindMeshBuffer(mtlRendEnc, binding.mtlBuffer, binding.offset, xfbBufBase + xfbBuff);
	}
	if (xfbState.gpuCounters) {
		// mvkEncodeXfbPreDraw's build dispatch wrote this draw's parameters and advanced the counters.
		gfxState.bindMeshBuffer(mtlRendEnc, xfbState.paramsBuffer->_mtlBuffer, xfbState.paramsBuffer->_offset, paramsIdx);
		return true;
	}
	VkDeviceSize drawBytes[kMVKMaxTransformFeedbackBuffers];
	mvkGSXfbDrawBytes(cmdEncoder, pipeline, gsPrimCount, instanceCount, drawBytes);
	uint64_t xfbParams[2 * kMVKMaxTransformFeedbackBuffers] = {};
	const uint32_t xfbK = pipeline->getGSXfbVertsPerOutPrim();
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		uint32_t stride = pipeline->getXfbStride(xfbBuff);
		if ( !stride ) { continue; }
		// A capture offset/capacity travels as a uint32 (the mesh module reads the params block's
		// LOW words), so clamp — matching encodeXfbBuildParams' convention (review-caught).
		VkDeviceSize capacity = std::min(mvkXfbCapacity(xfbState.buffers[xfbBuff], stride), VkDeviceSize(UINT32_MAX));
		VkDeviceSize start = std::min(xfbState.capturedBytes[xfbBuff], capacity);
		// The shader drops whole PRIMITIVES that don't fit; floor the advance the same way so the
		// counter never claims partially-captured primitive bytes (review-caught). A buffer on a
		// non-rasterized stream is points-only: its primitive is one record.
		uint32_t bufK = (pipeline->getGSXfbBufferStream(xfbBuff) == pipeline->getGSRasterizationStream()) ? xfbK : 1;
		VkDeviceSize primBytes = VkDeviceSize(bufK) * stride;
		VkDeviceSize fitBytes = primBytes ? ((capacity - start) / primBytes) * primBytes : 0;
		xfbParams[xfbBuff] = start;
		xfbParams[kMVKMaxTransformFeedbackBuffers + xfbBuff] = capacity;
		xfbState.capturedBytes[xfbBuff] = start + std::min(drawBytes[xfbBuff], fitBytes);
	}
	gfxState.bindMeshBytes(mtlRendEnc, xfbParams, sizeof(xfbParams), paramsIdx);
	return true;
}

// The threadgroup width of the cmdXfbGSDynScan kernel. MUST match MVK_XFB_GS_DYN_SCAN_TG_WIDTH
// in MVKCommandPipelineStateFactoryShaderSource.h (the scan is dispatched as one threadgroup).
static const uint32_t kMVKXfbGSDynScanTGWidth = 256;

// Transform feedback: encodes the post-draw chain of a dynamic-emit GS capture — the per-thread
// count prefix scan (which also advances the running byte counters, accumulates the stream-query
// statistics, and writes the compaction's indirect dispatch args) and the scratch->real record
// compaction. Runs AFTER the mesh draw: it ends the render pass for its compute encoder and
// restarts it, exactly the feeder's dance in reverse. The running counters were promoted to the
// GPU in mvkEncodeXfbPreDraw and this draw's params were built with drawBytes = 0, so the scan's
// advance is the ONLY counter movement for this draw (a failed chain leaves counters and query
// stats unadvanced and captures nothing — consistent, never garbage).
static void mvkEncodeGSXfbDynScanCompact(MVKCommandEncoder* cmdEncoder,
										 MVKGraphicsPipeline* pipeline,
										 const MVKGSXfbDynDrawState& dynState) {
	auto& xfbState = cmdEncoder->getXfbState();
	auto* pool = cmdEncoder->getCommandEncodingPool();
	const bool useMultiTG = (dynState.threadCount > 1024u);
	id<MTLComputePipelineState> scanCPS = nil;
	id<MTLComputePipelineState> blockScanCPS = nil;
	id<MTLComputePipelineState> spineCPS = nil;
	id<MTLComputePipelineState> addOffCPS = nil;
	if (useMultiTG) {
		blockScanCPS = pool->getCmdXfbGSDynBlockScanMTLComputePipelineState();
		spineCPS = pool->getCmdXfbGSDynSpineMTLComputePipelineState();
		addOffCPS = pool->getCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState();
	} else {
		scanCPS = pool->getCmdXfbGSDynScanMTLComputePipelineState();
	}
	id<MTLComputePipelineState> compactCPS = pool->getCmdXfbGSDynCompactMTLComputePipelineState();
	if ( (!useMultiTG && !scanCPS) || (useMultiTG && (!blockScanCPS || !spineCPS || !addOffCPS)) || !compactCPS ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the dynamic-emit transform-feedback scan/compact compute pipelines for an emulated geometry-shader draw.");
		return;
	}
	const uint32_t xfbK = pipeline->getGSXfbVertsPerOutPrim();
	const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	const uint32_t recsPerRegion = pipeline->getGSXfbRecordsPerInputPrim() / gsInvocations;
	const uint32_t wcRecs = recsPerRegion;	// scratchless dynamic emit (zero +1 scratch prim slot)
	// : excl[0..threadCount] stores totalPrims at excl[threadCount] for actual-count binary-search compact.
	auto* prefixBuff = cmdEncoder->getTempMTLBuffer(std::max<size_t>((size_t(dynState.threadCount) + 1u) * sizeof(uint32_t), 16), true);
	auto* argsBuff = cmdEncoder->getTempMTLBuffer(sizeof(MTLDispatchThreadgroupsIndirectArguments), true);
	const uint32_t numBlocks = useMultiTG ? ((dynState.threadCount + kMVKXfbGSDynScanTGWidth - 1u) / kMVKXfbGSDynScanTGWidth) : 0u;
	const MVKMTLBufferAllocation* blockSumsBuff = useMultiTG
		? cmdEncoder->getTempMTLBuffer(std::max<size_t>(size_t(numBlocks) * sizeof(uint32_t), 16), true)
		: nullptr;
	if ( !mvkValidWritableTempAlloc(prefixBuff) || !mvkValidWritableTempAlloc(argsBuff) ||
		 (useMultiTG && !mvkValidWritableTempAlloc(blockSumsBuff)) ) {
		// Nothing is compacted and the counters stay unadvanced — consistent (nothing captured).
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the scan buffers for a dynamic-emit transform-feedback capture.");
		return;
	}

	// The pending render-pass store actions must be flushed before switching to compute.
	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();

	// Must match the XfbGSDynScanParams struct the cmdXfbGSDyn* scan kernels consume.
	// A dynamic-emit module is single-stream (multi-stream + dynamic emit rejects), so a stream
	// query only counts when it targets the module's one (rasterized) stream — a query on a
	// stream this module never emits to must stay {0, 0}.
	bool queryCounts = (xfbState.queryResultsBuffer != nil) &&
					   (pipeline->getGSXfbRecordsForStream(xfbState.queryStream) != 0);
	struct {
		uint32_t threadCount, vertsPerPrim;
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
		uint32_t queryActive, compactTGWidth, wcRecsPerThread;
	} scanParams = { dynState.threadCount, xfbK, {}, queryCounts ? 1u : 0u,
					 (uint32_t)compactCPS.threadExecutionWidth, wcRecs };
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) { scanParams.stride[b] = pipeline->getXfbStride(b); }
	const bool needBar = cmdEncoder->needsInternalComputeBarrier();
	if (!useMultiTG) {
		state.bindPipeline(mtlEncoder, scanCPS);
		state.bindBuffer(mtlEncoder, dynState.counts->_mtlBuffer, dynState.counts->_offset, 0);
		state.bindBuffer(mtlEncoder, prefixBuff->_mtlBuffer, prefixBuff->_offset, 1);
		state.bindBuffer(mtlEncoder, xfbState.paramsBuffer->_mtlBuffer, xfbState.paramsBuffer->_offset, 2);
		state.bindBuffer(mtlEncoder, xfbState.runningCounters->_mtlBuffer, xfbState.runningCounters->_offset, 3);
		if (xfbState.queryResultsBuffer) {
			state.bindBuffer(mtlEncoder, xfbState.queryResultsBuffer, xfbState.queryResultsOffset, 4);
		} else {
			state.bindBuffer(mtlEncoder, xfbState.runningCounters->_mtlBuffer, xfbState.runningCounters->_offset, 4);
		}
		state.bindBuffer(mtlEncoder, argsBuff->_mtlBuffer, argsBuff->_offset, 5);
		if (dynState.dynScanParamsBuff) {
			state.bindBuffer(mtlEncoder, dynState.dynScanParamsBuff->_mtlBuffer, dynState.dynScanParamsBuff->_offset, 6);
		} else {
			state.bindStructBytes(mtlEncoder, &scanParams, 6);
		}
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
				   threadsPerThreadgroup: MTLSizeMake(kMVKXfbGSDynScanTGWidth, 1, 1)];
	} else {
		// 3-pass multi-TG SIMD exclusive scan over > 1024 dynamic XFB threads (P-10(b,d)).
		state.bindPipeline(mtlEncoder, blockScanCPS);
		state.bindBuffer(mtlEncoder, dynState.counts->_mtlBuffer, dynState.counts->_offset, 0);
		state.bindBuffer(mtlEncoder, prefixBuff->_mtlBuffer, prefixBuff->_offset, 1);
		state.bindBuffer(mtlEncoder, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 2);
		if (dynState.dynScanParamsBuff) {
			state.bindBuffer(mtlEncoder, dynState.dynScanParamsBuff->_mtlBuffer, dynState.dynScanParamsBuff->_offset, 3);
		} else {
			state.bindStructBytes(mtlEncoder, &scanParams, 3);
		}
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
				   threadsPerThreadgroup: MTLSizeMake(kMVKXfbGSDynScanTGWidth, 1, 1)];
		if (needBar) { [mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlEncoder, spineCPS);
		state.bindBuffer(mtlEncoder, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 0);
		state.bindBuffer(mtlEncoder, prefixBuff->_mtlBuffer, prefixBuff->_offset, 1);
		state.bindBuffer(mtlEncoder, xfbState.paramsBuffer->_mtlBuffer, xfbState.paramsBuffer->_offset, 2);
		state.bindBuffer(mtlEncoder, xfbState.runningCounters->_mtlBuffer, xfbState.runningCounters->_offset, 3);
		if (xfbState.queryResultsBuffer) {
			state.bindBuffer(mtlEncoder, xfbState.queryResultsBuffer, xfbState.queryResultsOffset, 4);
		} else {
			state.bindBuffer(mtlEncoder, xfbState.runningCounters->_mtlBuffer, xfbState.runningCounters->_offset, 4);
		}
		state.bindBuffer(mtlEncoder, argsBuff->_mtlBuffer, argsBuff->_offset, 5);
		if (dynState.dynScanParamsBuff) {
			state.bindBuffer(mtlEncoder, dynState.dynScanParamsBuff->_mtlBuffer, dynState.dynScanParamsBuff->_offset, 6);
		} else {
			state.bindStructBytes(mtlEncoder, &scanParams, 6);
		}
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
				   threadsPerThreadgroup: MTLSizeMake(kMVKXfbGSDynScanTGWidth, 1, 1)];
		if (needBar) { [mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlEncoder, addOffCPS);
		state.bindBuffer(mtlEncoder, prefixBuff->_mtlBuffer, prefixBuff->_offset, 0);
		state.bindBuffer(mtlEncoder, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 1);
		if (dynState.dynScanParamsBuff) {
			state.bindBuffer(mtlEncoder, dynState.dynScanParamsBuff->_mtlBuffer, dynState.dynScanParamsBuff->_offset, 2);
		} else {
			state.bindStructBytes(mtlEncoder, &scanParams, 2);
		}
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
				   threadsPerThreadgroup: MTLSizeMake(kMVKXfbGSDynScanTGWidth, 1, 1)];
	}
	if (needBar) { [mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

	// Must match the XfbGSDynCompactParams struct cmdXfbGSDynCompactActual consumes.
	struct {
		uint32_t threadCount, vertsPerPrim, wcRecsPerThread, recsPerThreadRegion;
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
	} compactParams = { dynState.threadCount, xfbK, wcRecs, recsPerRegion, {} };
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) { compactParams.stride[b] = pipeline->getXfbStride(b); }
	state.bindPipeline(mtlEncoder, compactCPS);
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
		// Metal requires every argument bound; a buffer this pipeline never captures to ALIASES
		// the counts buffer, guarded by stride[b] == 0 in the kernel.
		if (dynState.scratch[b]) {
			state.bindBuffer(mtlEncoder, dynState.scratch[b]->_mtlBuffer, dynState.scratch[b]->_offset, b);
			auto& binding = xfbState.buffers[b];
			state.bindBuffer(mtlEncoder, binding.mtlBuffer, binding.offset, 4 + b);
		} else {
			state.bindBuffer(mtlEncoder, dynState.counts->_mtlBuffer, dynState.counts->_offset, b);
			state.bindBuffer(mtlEncoder, dynState.counts->_mtlBuffer, dynState.counts->_offset, 4 + b);
		}
	}
	state.bindBuffer(mtlEncoder, prefixBuff->_mtlBuffer, prefixBuff->_offset, 8);
	state.bindBuffer(mtlEncoder, dynState.counts->_mtlBuffer, dynState.counts->_offset, 9);
	state.bindBuffer(mtlEncoder, xfbState.paramsBuffer->_mtlBuffer, xfbState.paramsBuffer->_offset, 10);
	if (dynState.dynCompactParamsBuff) {
		state.bindBuffer(mtlEncoder, dynState.dynCompactParamsBuff->_mtlBuffer, dynState.dynCompactParamsBuff->_offset, 11);
	} else {
		state.bindStructBytes(mtlEncoder, &compactParams, 11);
	}
	[mtlEncoder dispatchThreadgroupsWithIndirectBuffer: argsBuff->_mtlBuffer
								  indirectBufferOffset: argsBuff->_offset
								 threadsPerThreadgroup: MTLSizeMake(compactCPS.threadExecutionWidth, 1, 1)];

	// The compute chain ended the render pass; restart it so the enclosing pass stays live.
	cmdEncoder->restartInternalMetalRenderPass();
}

// Transform feedback tier A: refuses an indirect draw on a transform-feedback pipeline. The capture start
// is the running byte counter this emulation keeps on the CPU as it encodes each draw, so it cannot
// advance past a draw whose vertex count only exists in GPU memory: the next draw of the capture
// would silently overwrite this one. Returns false (having reported) if the draw must be skipped.
static bool mvkValidateXfbIndirectDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline, const char* cmdName) {
	if ( !pipeline->isXfbPipeline() ) { return true; }
	cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): indirect draws are not supported with transform feedback; the capture byte counter cannot advance past a GPU-side vertex count.", cmdName);
	return false;
}

// Transform feedback: refuses a capture-active draw whose pipeline captures from the
// tessellation-evaluation stage — a documented gap (Metal's fixed-function tessellator does not
// expose its primitive enumeration, so a conformant capture record order would need software
// re-tessellation). Draws outside a capture window rasterize
// normally. Returns false (having reported) if the draw must be skipped — this replaces a
// SILENT no-capture whose counters read plausibly (never garbage).
static bool mvkValidateTeseXfbDraw(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline, const char* cmdName) {
	if ( !pipeline->teseCarriesXfb() || !cmdEncoder->getXfbState().isActive ) { return true; }
	cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): transform feedback from the tessellation-evaluation stage is not supported (the Metal tessellator does not expose its primitive order).", cmdName);
	return false;
}

// Validates that a geometry-pipeline draw is within the emulation's supported class, and derives
// the input-primitive count the mesh dispatch consumes plus the strip/fan gather mode; reports
// VK_ERROR_FEATURE_NOT_PRESENT and returns false otherwise (never garbage). The effective
// primitive topology is read through the dynamic-state-aware picker: the captured VS stream is
// already primitive-ordered for list topologies; strip/fan topologies are expanded to list order
// by a gather pass between the feeder and the mesh dispatch. Restart-enabled indexed strip/fan
// draws take the restart-aware gather instead (needsRestartGather; primCount is then the
// no-restart UPPER BOUND — cuts only remove primitives — and the true count is GPU-computed).
static bool mvkValidateGSDraw(MVKCommandEncoder* cmdEncoder, uint32_t instanceCount, uint32_t vtxCount,
							  bool indexed, const char* cmdName,
							  MVKGSGatherMode& gatherMode, uint32_t& primCount, bool& needsRestartGather) {
	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	bool topologyIsDynamic = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology);
	uint32_t topoIVP = 0;
	bool topoIsAdjacency = false;
	VkPrimitiveTopology liveTopo = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
	if (!mvkGSTestStaticValidateTopology()) {
		// Classify on the live Vulkan primitive topology across all 10 non-patch
		// topologies (list, strip, fan, adjacency list/strip) so dynamic switches and adjacency
		// inputs never collapse or misclassify.
		liveTopo = topologyIsDynamic
			? cmdEncoder->getVkGraphics().getVkPrimitiveTopology()
			: pipeline->getVkPrimitiveTopology();
		if (liveTopo == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): a geometry-shader draw on a dynamic-topology pipeline requires a prior vkCmdSetPrimitiveTopology.", cmdName);
			return false;
		}
		switch (liveTopo) {
			case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
				gatherMode = kMVKGSGatherNone;
				topoIVP = 1;
				break;
			case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
				gatherMode = kMVKGSGatherNone;
				topoIVP = 2;
				break;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
				gatherMode = kMVKGSGatherNone;
				topoIVP = 3;
				break;
			case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
				gatherMode = kMVKGSGatherLineStrip;
				topoIVP = 2;
				break;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
				gatherMode = kMVKGSGatherTriangleStrip;
				topoIVP = 3;
				break;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
				gatherMode = kMVKGSGatherTriangleFan;
				topoIVP = 3;
				break;
			case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
				gatherMode = kMVKGSGatherNone;
				topoIVP = 4;
				topoIsAdjacency = true;
				break;
			case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
				gatherMode = kMVKGSGatherLineStripWithAdjacency;
				topoIVP = 4;
				topoIsAdjacency = true;
				break;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
				gatherMode = kMVKGSGatherNone;
				topoIVP = 6;
				topoIsAdjacency = true;
				break;
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
				gatherMode = kMVKGSGatherTriangleStripWithAdjacency;
				topoIVP = 6;
				topoIsAdjacency = true;
				break;
			default:
				cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): unsupported primitive topology with emulated geometry shaders.", cmdName);
				return false;
		}
	} else {
		// Diagnostic toggle: reproduce legacy static pipeline->getVkPrimitiveTopology()
		// validation (rejects dynamic fan pipelines and collapses dynamic TRIANGLE_FAN to Triangle).
		switch (pipeline->getVkPrimitiveTopology()) {
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
				if (topologyIsDynamic) {
					cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): dynamic primitive topology on a triangle-fan pipeline is not supported with emulated geometry shaders.", cmdName);
					return false;
				}
				gatherMode = kMVKGSGatherTriangleFan;
				break;
			case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
			case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
			case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
				cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): adjacency primitive topologies are not supported with emulated geometry shaders.", cmdName);
				return false;
			default:
				switch (cmdEncoder->getVkGraphics().pickRenderState(MVKRenderStateFlag::PrimitiveTopology).primitiveType) {
					case MTLPrimitiveTypePoint:
					case MTLPrimitiveTypeLine:
					case MTLPrimitiveTypeTriangle:
						gatherMode = kMVKGSGatherNone;
						break;
					case MTLPrimitiveTypeLineStrip:
						gatherMode = kMVKGSGatherLineStrip;
						break;
					case MTLPrimitiveTypeTriangleStrip:
						gatherMode = kMVKGSGatherTriangleStrip;
						break;
					default:
						cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): unsupported primitive topology with emulated geometry shaders.", cmdName);
						return false;
				}
				break;
		}
	}
	uint32_t ivp = pipeline->getGSInputVertsPerPrim();
	if (topoIVP != 0 && (ivp != topoIVP || topoIsAdjacency != pipeline->isGSInputAdjacency())) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the bound primitive topology does not match the geometry shader's input primitive class.", cmdName);
		return false;
	}
	if (gatherMode == kMVKGSGatherNone) {
		primCount = vtxCount / ivp;		// incomplete final prim discarded
	} else {
		uint32_t gatherIVP = mvkGSGatherIVP(gatherMode);
		primCount = mvkStripFanPrimCount(gatherMode, vtxCount);
		if (ivp != gatherIVP) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): the bound primitive topology does not match the geometry shader's input primitive class.", cmdName);
			return false;
		}
	}
	if (indexed && cmdEncoder->getVkGraphics().isPrimitiveRestartEnabled()) {
		if (gatherMode == kMVKGSGatherNone) {
			//  : list-topology primitive restart requires VK_EXT_primitive_topology_list_restart
			// (VUID-VkPipelineInputAssemblyStateCreateInfo-topology-06252).
			if (liveTopo == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM ||
				!cmdEncoder->getEnabledPrimitiveTopologyListRestartFeatures().primitiveTopologyListRestart) {
				cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): primitive restart with list topologies is not supported with emulated geometry shaders without VK_EXT_primitive_topology_list_restart.", cmdName);
				return false;
			}
			switch (liveTopo) {
				case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:                   gatherMode = kMVKGSGatherPointListRestart; break;
				case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:                    gatherMode = kMVKGSGatherLineListRestart; break;
				case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:                gatherMode = kMVKGSGatherTriangleListRestart; break;
				case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:     gatherMode = kMVKGSGatherLineListWithAdjacency; break;
				case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: gatherMode = kMVKGSGatherTriangleListWithAdjacency; break;
				default:
					cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): unsupported list topology for primitive restart with emulated geometry shaders.", cmdName);
					return false;
			}
		}
		needsRestartGather = true;
	}
	uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	if (uint64_t(primCount) * gsInvocations > UINT32_MAX) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "%s(): geometry shader primitive count x invocations overflows the mesh dispatch.", cmdName);
		return false;
	}
	return true;
}

// The feeder writes its capture records at spvOut[gid.y * spvStageInputSize.x + gid.x], and
// spvStageInputSize is the STAGE-IN REGION's size ([[grid_size]] under setStageInRegion) — the
// EXACT vertex count, regardless of whether the dispatch itself is exact (dispatchThreads) or
// threadgroup-rounded (dispatchThreadgroups / indirect). The record row stride is therefore
// always the draw's vertex count. (An earlier version returned the TG-rounded dispatch width
// for the dispatchThreadgroups case — wrong per the SPIRV-Cross capture codegen, but
// unreachable on hardware with nonUniformThreadgroups; caught by the indirect-draw slice,
// whose TG-based dispatch made the difference visible.)
static uint32_t mvkGSFeederRowVerts(uint32_t vtxCount) { return vtxCount; }

// Encodes the strip/fan -> list gather dispatch on the feeder's compute encoder: expands the
// captured vertex records into a fresh temp buffer holding one record per input-primitive vertex
// in list order (the ABI the mesh stage consumes), one row per draw instance. Returns the
// expanded buffer, which replaces the feeder capture as the mesh stage's input, or nullptr if
// the gather pipeline state is unavailable (already reported; the caller must abort the draw
// rather than mis-render).
static const MVKMTLBufferAllocation* mvkEncodeGSGatherStripToList(MVKCommandEncoder* cmdEncoder,
																  id<MTLComputeCommandEncoder> mtlComputeEnc,
																  MVKGraphicsPipeline* pipeline,
																  const MVKMTLBufferAllocation* vtxOutBuff,
																  uint32_t gsPrimCount,
																  MVKGSGatherMode gatherMode,
																  uint32_t srcRowVerts,
																  uint32_t instanceCount,
																  const MVKMTLBufferAllocation* preallocListBuff = nullptr) {
	id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getCmdDrawGSGatherStripToListMTLComputePipelineState();
	if ( !cps ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the strip/fan gather compute pipeline for an emulated geometry-shader draw.");
		return nullptr;
	}
	uint32_t ivp = pipeline->getGSInputVertsPerPrim();
	uint32_t stride = pipeline->getGSInputRecordStride();
	size_t outVtxCount = size_t(gsPrimCount) * ivp;
	const MVKMTLBufferAllocation* listBuff = preallocListBuff
		? preallocListBuff
		: cmdEncoder->getTempMTLBuffer(outVtxCount * instanceCount * stride, true);
	if ( !mvkValidWritableTempAlloc(listBuff) ) { return nullptr; }
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlComputeEnc, cps);
	state.bindBuffer(mtlComputeEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset, 0);
	state.bindBuffer(mtlComputeEnc, listBuff->_mtlBuffer, listBuff->_offset, 1);
	struct { uint32_t primCount, mode, stride16, srcRowVerts; } params = { gsPrimCount, gatherMode, stride / 16, srcRowVerts };
	state.bindStructBytes(mtlComputeEnc, &params, 2);
	//  : 100% SIMD-coalesced uint4 (16 B) word dispatch (1 thread per output uint4 word).
	size_t outWords = outVtxCount * (stride / 16);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlComputeEnc dispatchThreads: MTLSizeMake(outWords, instanceCount, 1)
				 threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	} else {
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(outWords, cps.threadExecutionWidth), instanceCount, 1)
					  threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	}
	return listBuff;
}

// The threadgroup width of the cmdDrawGSRestartScan kernel. MUST match
// MVK_GS_RESTART_SCAN_TG_WIDTH in MVKCommandPipelineStateFactoryShaderSource.h (the scan is
// dispatched as exactly one threadgroup of this width).
static const uint32_t kMVKGSRestartScanTGWidth = 256;

// Encodes the first phase of a restart-enabled indexed geometry-shader draw, BEFORE the feeder
// runs: replaces restart sentinels with index 0 in a temp copy (so the feeder's stage-in fetch
// never reads vertex attributes out of bounds) and records each index position's validity for
// the restart scan. The sanitized copy must be bound as the feeder's index buffer in place of
// the app's. Returns false if the pipeline state is unavailable (already reported).
static bool mvkEncodeGSRestartSanitize(MVKCommandEncoder* cmdEncoder,
									   id<MTLComputeCommandEncoder> mtlComputeEnc,
									   const MVKIndexMTLBufferBinding& ibb,
									   VkDeviceSize idxBuffOffset,
									   uint32_t indexCount,
									   const MVKMTLBufferAllocation*& sanIdxBuff,
									   const MVKMTLBufferAllocation*& validBuff) {
	id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState((MTLIndexType)ibb.mtlIndexType);
	if ( !cps ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the restart index-sanitize compute pipeline for an emulated geometry-shader draw.");
		return false;
	}
	size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType);
	if ( !sanIdxBuff ) { sanIdxBuff = cmdEncoder->getTempMTLBuffer(size_t(indexCount) * idxSize, true); }
	if ( !validBuff )  { validBuff  = cmdEncoder->getTempMTLBuffer(indexCount, true); }
	if ( !mvkValidWritableTempAlloc(sanIdxBuff) || !mvkValidWritableTempAlloc(validBuff) ) { return false; }
	// The restart sentinel VALUE in this stream. Usually the index type's max, but the
	// uint8->uint16 conversion under the Metal private API keeps the raw 0xFF sentinel
	// (convertUint8IndicesRaw — the hardware restart index is programmable there), while the
	// standard conversion promotes it to 0xFFFF.
	uint32_t sentinel = (ibb.mtlIndexType == MTLIndexTypeUInt16) ? 0xFFFFu : 0xFFFFFFFFu;
#if MVK_USE_METAL_PRIVATE_API
	if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8 && cmdEncoder->getMVKConfig().useMetalPrivateAPI) { sentinel = 0xFFu; }
#endif
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlComputeEnc, cps);
	state.bindBuffer(mtlComputeEnc, ibb.mtlBuffer, idxBuffOffset, 0);
	state.bindBuffer(mtlComputeEnc, sanIdxBuff->_mtlBuffer, sanIdxBuff->_offset, 1);
	state.bindBuffer(mtlComputeEnc, validBuff->_mtlBuffer, validBuff->_offset, 2);
	struct { uint32_t indexCount, sentinel; } sanitizeParams = { indexCount, sentinel };
	state.bindStructBytes(mtlComputeEnc, &sanitizeParams, 3);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlComputeEnc dispatchThreads: MTLSizeMake(indexCount, 1, 1)
				 threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	} else {
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(indexCount, cps.threadExecutionWidth), 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	}
	return true;
}

// Encodes the restart-aware strip/fan -> list expansion on the feeder's compute encoder, AFTER
// the feeder ran: a single-threadgroup segmented prefix scan over the cut windows (writing the
// primitive source table, the GPU-side mesh params {primCount, vertsPerInstance}, and the
// indirect dispatch arguments), then an indirectly-dispatched gather into list order. On
// success, vtxOutBuff is replaced with the expanded records and the GPU-written params/args
// buffers are returned for the mesh dispatch (whose primitive count is data-dependent).
// maxPrimCount is the no-restart upper bound, which sizes the CPU-side allocations.
// Returns true iff gatherMode is one of the 5 stride==1 core restart topologies {0, 1, 2, 4, 7}
// eligible for the 3-pass fused multi-TG restart scan (no prior-block modulo carry dependency).
static inline bool mvkGSRestartModeIs3Pass(uint32_t mode) {
	return mode == kMVKGSGatherLineStrip ||
		   mode == kMVKGSGatherTriangleStrip ||
		   mode == kMVKGSGatherTriangleFan ||
		   mode == kMVKGSGatherLineStripWithAdjacency ||
		   mode == kMVKGSGatherPointListRestart;
}

static bool mvkEncodeGSRestartScanGather(MVKCommandEncoder* cmdEncoder,
										 id<MTLComputeCommandEncoder> mtlComputeEnc,
										 MVKGraphicsPipeline* pipeline,
										 uint32_t maxPrimCount,
										 MVKGSGatherMode gatherMode,
										 uint32_t indexCount,
										 uint32_t srcRowVerts,
										 uint32_t instanceCount,
										 const MVKMTLBufferAllocation* validBuff,
										 const MVKMTLBufferAllocation*& vtxOutBuff,
										 const MVKMTLBufferAllocation*& gsMeshParamsBuff,
										 const MVKMTLBufferAllocation*& gsDispatchArgsBuff,
										 const MVKMTLBufferAllocation* preallocListBuff = nullptr,
										 const MVKMTLBufferAllocation* preallocPrimSrcBuff = nullptr) {
	auto* pool = cmdEncoder->getCommandEncodingPool();
	const bool useMultiTG = (indexCount > 1024u);
	const bool use3Pass = mvkGSRestartModeIs3Pass((uint32_t)gatherMode);
	id<MTLComputePipelineState> scanCPS = nil;
	id<MTLComputePipelineState> coreBlockCPS = nil, dualSpineCPS = nil;
	id<MTLComputePipelineState> modWinBlockCPS = nil, modWinSpineCPS = nil, modCountBlockCPS = nil, modSumSpineCPS = nil;
	id<MTLComputePipelineState> scatterCPS = nil;
	if (!useMultiTG) {
		scanCPS = pool->getCmdDrawGSRestartScanMTLComputePipelineState();
	} else if (use3Pass) {
		coreBlockCPS = pool->getCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState();
		dualSpineCPS = pool->getCmdGSRestartFusedDualSpineMTLComputePipelineState();
		scatterCPS = pool->getCmdGSRestartScatterMTLComputePipelineState();
	} else {
		modWinBlockCPS = pool->getCmdGSRestartModWinBlockMTLComputePipelineState();
		modWinSpineCPS = pool->getCmdGSRestartModWinSpineMTLComputePipelineState();
		modCountBlockCPS = pool->getCmdGSRestartModCountBlockMTLComputePipelineState();
		modSumSpineCPS = pool->getCmdGSRestartModSumSpineMTLComputePipelineState();
		scatterCPS = pool->getCmdGSRestartScatterMTLComputePipelineState();
	}
	id<MTLComputePipelineState> gatherCPS = pool->getCmdDrawGSGatherRestartToListMTLComputePipelineState();
	if ( (!useMultiTG && !scanCPS) ||
		 (useMultiTG && use3Pass && (!coreBlockCPS || !dualSpineCPS || !scatterCPS)) ||
		 (useMultiTG && !use3Pass && (!modWinBlockCPS || !modWinSpineCPS || !modCountBlockCPS || !modSumSpineCPS || !scatterCPS)) ||
		 !gatherCPS ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the restart-aware gather compute pipelines for an emulated geometry-shader draw.");
		return false;
	}
	uint32_t ivp = pipeline->getGSInputVertsPerPrim();
	uint32_t stride = pipeline->getGSInputRecordStride();
	uint32_t stride16 = std::max<uint32_t>(stride / 16u, 1u);
	uint32_t batchSize = pipeline->getGSMeshThreadsPerThreadgroup();
	uint32_t gatherTGWidth = (uint32_t)gatherCPS.threadExecutionWidth;
	const MVKMTLBufferAllocation* listBuff = preallocListBuff
		? preallocListBuff
		: cmdEncoder->getTempMTLBuffer(size_t(maxPrimCount) * ivp * instanceCount * stride, true);
	const MVKMTLBufferAllocation* primSrcBuff = preallocPrimSrcBuff
		? preallocPrimSrcBuff
		: cmdEncoder->getTempMTLBuffer(size_t(maxPrimCount) * 2 * sizeof(uint32_t), true);
	if ( !gsMeshParamsBuff )   { gsMeshParamsBuff   = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t), true); }
	// [0] = the mesh-stage draw args, [1] = the coalesced 2D uint4 gather dispatch args.
	if ( !gsDispatchArgsBuff ) { gsDispatchArgsBuff = cmdEncoder->getTempMTLBuffer(2 * sizeof(MTLDispatchThreadgroupsIndirectArguments), true); }
	if ( !mvkValidWritableTempAlloc(listBuff) || !mvkValidWritableTempAlloc(primSrcBuff) ||
		 !mvkValidWritableTempAlloc(gsMeshParamsBuff) || !mvkValidWritableTempAlloc(gsDispatchArgsBuff) ) {
		return false;
	}

	const uint32_t numBlocks = useMultiTG ? ((indexCount + kMVKGSRestartScanTGWidth - 1u) / kMVKGSRestartScanTGWidth) : 0u;
	const MVKMTLBufferAllocation* exclMetaBuff = nullptr;
	const MVKMTLBufferAllocation* localWinBuff = nullptr;
	const MVKMTLBufferAllocation* blockSumsBuff = nullptr;
	const MVKMTLBufferAllocation* blockWinsBuff = nullptr;
	if (useMultiTG) {
		exclMetaBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchExclMeta, size_t(indexCount) * sizeof(uint32_t), 0, mtlComputeEnc);
		localWinBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchLocalWin, size_t(indexCount) * sizeof(uint32_t), 0, mtlComputeEnc);
		blockSumsBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchBlockSums, size_t(numBlocks) * sizeof(uint32_t), 0, mtlComputeEnc);
		blockWinsBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchBlockWins, size_t(numBlocks) * sizeof(uint32_t), 0, mtlComputeEnc);
		if ( !mvkValidWritableTempAlloc(exclMetaBuff) || !mvkValidWritableTempAlloc(localWinBuff) ||
			 !mvkValidWritableTempAlloc(blockSumsBuff) || !mvkValidWritableTempAlloc(blockWinsBuff) ) {
			return false;
		}
	}

	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	const bool needBar = cmdEncoder->needsInternalComputeBarrier();
	uint32_t gsInvocations = std::clamp<uint32_t>(pipeline->getGSInvocations(), 1u, 255u);
	uint32_t provLastBit = cmdEncoder->getVkGraphics().getProvokingVertexMode() ? 1u : 0u;
	uint32_t packedGatherTG = (gatherTGWidth & 0xFFFFu) | ((stride16 & 0xFFFFu) << 16u);
	struct { uint32_t indexCount, mode, batchSize, instanceCount, gatherTGWidth; } scanParams =
		{ indexCount, (uint32_t(gatherMode) & 0xFFu) | (gsInvocations << 8u) | (provLastBit << 16u), batchSize, instanceCount, packedGatherTG };

	if (!useMultiTG) {
		state.bindPipeline(mtlComputeEnc, scanCPS);
		state.bindBuffer(mtlComputeEnc, validBuff->_mtlBuffer, validBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, gsDispatchArgsBuff->_mtlBuffer, gsDispatchArgsBuff->_offset, 3);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 4);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
	} else if (use3Pass) {
		// 3-pass fused core multi-TG SIMD scan (modes {0, 1, 2, 4, 7}).
		state.bindPipeline(mtlComputeEnc, coreBlockCPS);
		state.bindBuffer(mtlComputeEnc, validBuff->_mtlBuffer, validBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, exclMetaBuff->_mtlBuffer, exclMetaBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, localWinBuff->_mtlBuffer, localWinBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 3);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 4);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 5);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, dualSpineCPS);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, gsDispatchArgsBuff->_mtlBuffer, gsDispatchArgsBuff->_offset, 3);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 4);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, scatterCPS);
		state.bindBuffer(mtlComputeEnc, exclMetaBuff->_mtlBuffer, exclMetaBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, localWinBuff->_mtlBuffer, localWinBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 3);
		state.bindBuffer(mtlComputeEnc, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 4);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 5);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
	} else {
		// 5-pass modulo-phase multi-TG SIMD scan (modes {3, 5, 6, 8, 9}).
		state.bindPipeline(mtlComputeEnc, modWinBlockCPS);
		state.bindBuffer(mtlComputeEnc, validBuff->_mtlBuffer, validBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, localWinBuff->_mtlBuffer, localWinBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 2);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 3);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, modWinSpineCPS);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 0);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 1);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, modCountBlockCPS);
		state.bindBuffer(mtlComputeEnc, validBuff->_mtlBuffer, validBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, localWinBuff->_mtlBuffer, localWinBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, exclMetaBuff->_mtlBuffer, exclMetaBuff->_offset, 3);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 4);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 5);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, modSumSpineCPS);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, gsDispatchArgsBuff->_mtlBuffer, gsDispatchArgsBuff->_offset, 2);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 3);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
		if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

		state.bindPipeline(mtlComputeEnc, scatterCPS);
		state.bindBuffer(mtlComputeEnc, exclMetaBuff->_mtlBuffer, exclMetaBuff->_offset, 0);
		state.bindBuffer(mtlComputeEnc, localWinBuff->_mtlBuffer, localWinBuff->_offset, 1);
		state.bindBuffer(mtlComputeEnc, blockSumsBuff->_mtlBuffer, blockSumsBuff->_offset, 2);
		state.bindBuffer(mtlComputeEnc, blockWinsBuff->_mtlBuffer, blockWinsBuff->_offset, 3);
		state.bindBuffer(mtlComputeEnc, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 4);
		state.bindStructBytes(mtlComputeEnc, &scanParams, 5);
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(numBlocks, 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
	}
	if (needBar) { [mtlComputeEnc memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

	state.bindPipeline(mtlComputeEnc, gatherCPS);
	state.bindBuffer(mtlComputeEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset, 0);
	state.bindBuffer(mtlComputeEnc, listBuff->_mtlBuffer, listBuff->_offset, 1);
	state.bindBuffer(mtlComputeEnc, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 2);
	state.bindBuffer(mtlComputeEnc, gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset, 3);
	struct { uint32_t mode, stride16, srcRowVerts, instanceCount; } gatherParams =
		{ gatherMode, stride16, srcRowVerts, instanceCount };
	state.bindStructBytes(mtlComputeEnc, &gatherParams, 4);
	[mtlComputeEnc dispatchThreadgroupsWithIndirectBuffer: gsDispatchArgsBuff->_mtlBuffer
									 indirectBufferOffset: gsDispatchArgsBuff->_offset + sizeof(MTLDispatchThreadgroupsIndirectArguments)
									threadsPerThreadgroup: MTLSizeMake(gatherTGWidth, 1, 1)];
	vtxOutBuff = listBuff;
	return true;
}

// Transform feedback: encodes the restart-aware strip expansion for a transform-feedback capture
// draw: sanitize (the validity map) -> cmdDrawGSRestartScan (the cut-aware primitive table + the
// GPU-side primitive count, shared with the GS restart gather) -> cmdXfbRestartEmitIndices (the
// synthesized primitive-order uint32 index stream, plus the expanded vertex count published into
// a synthesized VkDrawIndirectCommand block) -> encodeXfbIndirectBuildParams (this draw's
// params/counter/query bookkeeping and the capture dispatch's indirect args, all GPU-derived —
// the P1 indirect-capture machinery). MUST run BEFORE finalizeDrawState(), same contract as
// mvkEncodeXfbPreDraw. On success returns the synthesized index stream and sets capArgsBuff (the
// capture dispatch then reads its stage-in region and threadgroup counts from it); returns
// nullptr (having reported) if the draw must be skipped.
static const MVKMTLBufferAllocation* mvkEncodeXfbRestartExpandIndices(
		MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
		MVKGSGatherMode mode, uint32_t indexCount,
		const MVKIndexMTLBufferBinding& ibb, VkDeviceSize idxBuffOffset,
		uint32_t instanceCount, uint32_t firstInstance, uint32_t vertexOffset,
		uint32_t queryVertsPerPrim,
		const MVKMTLBufferAllocation*& capArgsBuff) {
	auto* pool = cmdEncoder->getCommandEncodingPool();
	id<MTLComputePipelineState> scanCPS = pool->getCmdDrawGSRestartScanMTLComputePipelineState();
	id<MTLComputePipelineState> emitCPS = pool->getCmdXfbRestartEmitIndicesMTLComputePipelineState();
	if ( !scanCPS || !emitCPS ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the restart-aware expansion compute pipelines for a transform-feedback draw.");
		return nullptr;
	}
	if ( !cmdEncoder->promoteXfbCountersToGPU() ) { return nullptr; }

	uint32_t ivp = (mode == kMVKGSGatherLineStrip) ? 2 : 3;
	uint32_t maxPrims = mvkStripFanPrimCount(mode, indexCount);
	auto* idxOutBuff = cmdEncoder->getTempMTLBuffer(size_t(maxPrims) * ivp * sizeof(uint32_t), true);
	auto* primSrcBuff = cmdEncoder->getTempMTLBuffer(size_t(maxPrims) * 2 * sizeof(uint32_t), true);
	auto* scanCountsBuff = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t), true);		// GSMeshDrawParams (16 B)
	auto* scanArgsBuff = cmdEncoder->getTempMTLBuffer(2 * sizeof(MTLDispatchThreadgroupsIndirectArguments), true);
	// SHARED storage (not private): the CPU pre-fills this block below, then the GPU overwrites
	// field 0 and the build kernel reads it — a private allocation here is a CPU-write into
	// GPU-only memory (caught by the Metal debug layer; garbage args without it).
	auto* drawArgsBuff = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t));
	capArgsBuff = cmdEncoder->getTempMTLBuffer(9 * sizeof(uint32_t), true);
	if ( !idxOutBuff || !primSrcBuff || !scanCountsBuff || !scanArgsBuff || !drawArgsBuff || !capArgsBuff ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the restart-aware expansion buffers for a transform-feedback draw.");
		return nullptr;
	}
	// The synthesized VkDrawIndirectCommand: the CPU knows everything but the surviving vertex
	// count, which emit's thread 0 overwrites — unless NO primitive survives, in which case the
	// zero-threadgroup emit dispatch never runs and this pre-filled zero makes the whole capture
	// a GPU no-op (nothing stored, counters and query statistics unchanged).
	uint32_t* drawArgs = (uint32_t*)drawArgsBuff->getContents();
	drawArgs[0] = 0; drawArgs[1] = instanceCount; drawArgs[2] = vertexOffset; drawArgs[3] = firstInstance;

	// The pending render-pass store actions must be flushed before switching to compute.
	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();

	const MVKMTLBufferAllocation* sanIdxBuff = nullptr;
	const MVKMTLBufferAllocation* validBuff = nullptr;
	if ( !mvkEncodeGSRestartSanitize(cmdEncoder, mtlEncoder, ibb, idxBuffOffset, indexCount, sanIdxBuff, validBuff) ) { return nullptr; }

	// Pass 1: the shared restart scan. batchSize only shapes the (unused) mesh dispatch args;
	// instanceCount = 1 makes dispatchArgs[1] exactly the emit pass's thread count.
	state.bindPipeline(mtlEncoder, scanCPS);
	state.bindBuffer(mtlEncoder, validBuff->_mtlBuffer, validBuff->_offset, 0);
	state.bindBuffer(mtlEncoder, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 1);
	state.bindBuffer(mtlEncoder, scanCountsBuff->_mtlBuffer, scanCountsBuff->_offset, 2);
	state.bindBuffer(mtlEncoder, scanArgsBuff->_mtlBuffer, scanArgsBuff->_offset, 3);
	struct { uint32_t indexCount, mode, batchSize, instanceCount, gatherTGWidth; } scanParams =
		{ indexCount, mode, 1, 1, (uint32_t)emitCPS.threadExecutionWidth };
	state.bindStructBytes(mtlEncoder, &scanParams, 4);
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
			   threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];

	// Pass 2: emit the primitive-order stream from the ORIGINAL app indices (every surviving
	// primitive's positions are provably non-sentinel). The bind is 4-byte aligned — a uint16
	// stream's odd-element offset cannot ride a Metal buffer offset — with the remainder folded
	// into the kernel's element base (the mvkEncodeXfbExpandIndices convention).
	VkDeviceSize alignedOffset = idxBuffOffset & ~VkDeviceSize(3);
	size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType);
	// Must match the XfbRestartEmitParams struct the cmdXfbRestartEmitIndices kernel consumes.
	struct { uint32_t mode, srcIndex32, srcIndexBase; } emitParams = {
		mode,
		(ibb.mtlIndexType == MTLIndexTypeUInt32) ? 1u : 0u,
		uint32_t((idxBuffOffset - alignedOffset) / idxSize),
	};
	state.bindPipeline(mtlEncoder, emitCPS);
	state.bindBuffer(mtlEncoder, primSrcBuff->_mtlBuffer, primSrcBuff->_offset, 0);
	state.bindBuffer(mtlEncoder, scanCountsBuff->_mtlBuffer, scanCountsBuff->_offset, 1);
	state.bindBuffer(mtlEncoder, ibb.mtlBuffer, alignedOffset, 2);
	state.bindBuffer(mtlEncoder, idxOutBuff->_mtlBuffer, idxOutBuff->_offset, 3);
	state.bindBuffer(mtlEncoder, drawArgsBuff->_mtlBuffer, drawArgsBuff->_offset, 4);
	state.bindStructBytes(mtlEncoder, &emitParams, 5);
	[mtlEncoder dispatchThreadgroupsWithIndirectBuffer: scanArgsBuff->_mtlBuffer
									 indirectBufferOffset: scanArgsBuff->_offset + sizeof(MTLDispatchThreadgroupsIndirectArguments)
									threadsPerThreadgroup: MTLSizeMake(emitCPS.threadExecutionWidth, 1, 1)];

	// The capture budget (the P1 policy: records that could ever land in the bound windows,
	// capped by the worst-case temp-buffer policy) + this draw's build dispatch. The capture
	// dispatch consumes the synthesized stream, so its PSO is always the Index32 variant.
	auto& xfbState = cmdEncoder->getXfbState();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;
	uint32_t vtxOutRecordBytes = 4 * dvcLimits.maxVertexOutputComponents;
	uint32_t budgetRecs = std::min(kMVKMaxDrawIndirectVertexCount, (uint32_t)((64u * MEBI) / std::max(vtxOutRecordBytes, 1u)));
	uint32_t strides[kMVKMaxTransformFeedbackBuffers];
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		strides[xfbBuff] = pipeline->getXfbStride(xfbBuff);
		if ( !strides[xfbBuff] ) { continue; }
		budgetRecs = uint32_t(std::min<VkDeviceSize>(budgetRecs, mvkXfbCapacity(xfbState.buffers[xfbBuff], strides[xfbBuff]) / strides[xfbBuff]));
	}
	id<MTLComputePipelineState> xfbVtxState = pipeline->getTessVertexStageIndex32State(cmdEncoder->drawSamplerLoweringSlot());
	if (!xfbVtxState || xfbVtxState.threadExecutionWidth == 0) {
		cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the vertex capture compute pipeline for a restart transform-feedback draw.");
		return nullptr;
	}
	uint32_t tew = (uint32_t)xfbVtxState.threadExecutionWidth;
	if ( !cmdEncoder->encodeXfbIndirectBuildParams(mtlEncoder, strides, queryVertsPerPrim,
												   drawArgsBuff->_mtlBuffer, drawArgsBuff->_offset, 0,
												   budgetRecs, tew, capArgsBuff) ) { return nullptr; }
	return idxOutBuff;
}

// Encodes the mesh-stage dispatch of an emulated geometry-shader draw: the captured vertex
// records + draw params at the reserved mesh buffer indices, then one mesh threadgroup per B
// input primitives (grid x) per draw instance (grid y) — the ABI the GS->mesh transform
// pins. When the draw's primitive count is GPU-computed (restart gather, indirect draws), the
// params UBO and threadgroup counts come from GPU-written buffers instead; the extra offsets
// select a multi-draw's per-draw block within those buffers.
static void mvkEncodeGSMeshDispatch(MVKCommandEncoder* cmdEncoder,
									MVKGraphicsPipeline* pipeline,
									const MVKMTLBufferAllocation* vtxOutBuff,
									uint32_t gsPrimCount,
									uint32_t instanceCount,
									uint32_t vertsPerInstance,
									const MVKMTLBufferAllocation* gsMeshParamsBuff,
									const MVKMTLBufferAllocation* gsDispatchArgsBuff,
									NSUInteger paramsExtraOfst = 0,
									NSUInteger argsExtraOfst = 0,
									uint32_t drawIdx = 0) {
	auto* mvkDev = cmdEncoder->getDevice();
	id<MTLRenderCommandEncoder> mtlRendEnc = cmdEncoder->_mtlRenderEncoder;
	MVKMetalGraphicsCommandEncoderState& gfxState = cmdEncoder->getMtlGraphics();
	MVKSamplerLoweringSlot useLowered = cmdEncoder->drawSamplerLoweringSlot();
	if (pipeline->needsMeshDrawIdBuffer(useLowered)) {
		auto& meshIB = pipeline->getImplicitBuffers(kMVKShaderStageGeometry, useLowered);
		gfxState.bindMeshBytes(mtlRendEnc, &drawIdx, sizeof(drawIdx), meshIB.ids[MVKImplicitBuffer::DrawId]);
	}
	gfxState.bindMeshBuffer(mtlRendEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset,
							mvkDev->getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshInputBufferBinding));
	uint32_t batchSize = pipeline->getGSMeshThreadsPerThreadgroup();
	NSUInteger paramsIdx = mvkDev->getMetalBufferIndexForVertexAttributeBinding(kMVKGeometryMeshPrimCountBufferBinding);
	if (gsMeshParamsBuff) {
		gfxState.bindMeshBuffer(mtlRendEnc, gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset + paramsExtraOfst, paramsIdx);
		[mtlRendEnc drawMeshThreadgroupsWithIndirectBuffer: gsDispatchArgsBuff->_mtlBuffer
									  indirectBufferOffset: gsDispatchArgsBuff->_offset + argsExtraOfst
							   threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
								 threadsPerMeshThreadgroup: MTLSizeMake(batchSize, 1, 1)];
	} else {
		uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
		uint64_t totalWork = uint64_t(gsPrimCount) * gsInvocations;
		uint32_t groupsX = uint32_t((totalWork + batchSize - 1u) / batchSize);
		uint32_t provLastBit = cmdEncoder->getVkGraphics().getProvokingVertexMode() ? 1u : 0u;
		struct { uint32_t primCount, vertsPerInstance, flags, _pad; } meshParams = { gsPrimCount, vertsPerInstance, provLastBit, 0u };
		gfxState.bindMeshBytes(mtlRendEnc, &meshParams, sizeof(meshParams), paramsIdx);
		[mtlRendEnc drawMeshThreadgroups: MTLSizeMake(groupsX, instanceCount, 1)
			 threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
			   threadsPerMeshThreadgroup: MTLSizeMake(batchSize, 1, 1)];
	}
}

// Shared direct/indexed/indirect GS raster phase: binds optional XFB capture resources, dispatches
// the lowered mesh shader, and runs dynamic-emit XFB compaction if active.
static void mvkEncodeGSMeshRasterWithXfb(MVKCommandEncoder* cmdEncoder,
										 MVKGraphicsPipeline* pipeline,
										 const MVKMTLBufferAllocation* vtxOutBuff,
										 uint32_t gsPrimCount,
										 uint32_t xfbAccountRecs,
										 uint32_t instanceCount,
										 uint32_t vertsPerInstance,
										 bool xfbGSCaptureActive,
										 const MVKMTLBufferAllocation* gsMeshParamsBuff,
										 const MVKMTLBufferAllocation* gsDispatchArgsBuff,
										 NSUInteger paramsExtraOfst = 0,
										 NSUInteger argsExtraOfst = 0,
										 uint32_t drawIdx = 0,
										 MVKGSXfbDynDrawState* pPreDynState = nullptr) {
	MVKGSXfbDynDrawState localDynState;
	MVKGSXfbDynDrawState& gsXfbDynState = pPreDynState ? *pPreDynState : localDynState;
	if (!cmdEncoder->getMtlGraphics()._pipeline ||
	    !cmdEncoder->getMtlGraphics()._flags.has(MVKMetalRenderEncoderStateFlag::PipelineReady)) {
		return;
	}
	if (pipeline->isGSXfbPipeline()) {
		// Mesh binds are sticky: the capture binds must precede the dispatch's draw.
		if ( !mvkEncodeGSXfbCaptureBindings(cmdEncoder, pipeline, gsPrimCount, xfbAccountRecs, instanceCount, xfbGSCaptureActive, gsXfbDynState) ) { return; }
	}
	mvkEncodeGSMeshDispatch(cmdEncoder, pipeline, vtxOutBuff, gsPrimCount, instanceCount, vertsPerInstance,
							gsMeshParamsBuff, gsDispatchArgsBuff, paramsExtraOfst, argsExtraOfst, drawIdx);
	if (gsXfbDynState.needsCompact) {
		// Dynamic-emit capture: pack the scratch records gapless + advance the counters.
		mvkEncodeGSXfbDynScanCompact(cmdEncoder, pipeline, gsXfbDynState);
	}
}

// CPU-side mirrors of the GSIndirectArgs / GSConvertParams structs the
// cmdDrawIndirectGSConvertBuffers kernel writes/consumes (MVKCommandPipelineStateFactoryShaderSource.h)
// — sizes and member order MUST match. The kernel's per-draw params land in TWO separate
// buffers (GSMeshDrawParams / GSGatherStripToListParams), each stride-aligned per draw.
struct MVKGSIndirectArgs {
	MTLStageInRegionIndirectArguments feederSI;
	MTLDispatchThreadgroupsIndirectArguments copyIdx;
	MTLDispatchThreadgroupsIndirectArguments feeder;
	MTLDispatchThreadgroupsIndirectArguments mesh;
	MTLDispatchThreadgroupsIndirectArguments gather;
};
struct MVKGSRestartIndirectArgsV2 {
	MTLStageInRegionIndirectArguments        feederSI;
	MTLDispatchThreadgroupsIndirectArguments copyIdx;
	MTLDispatchThreadgroupsIndirectArguments feeder;
	MTLDispatchThreadgroupsIndirectArguments scanBlocksArgs;
	MTLDispatchThreadgroupsIndirectArguments meshAndGather[2];
};
static_assert(offsetof(MVKGSRestartIndirectArgsV2, feederSI) == offsetof(MVKGSIndirectArgs, feederSI), "feederSI offset mismatch");
static_assert(offsetof(MVKGSRestartIndirectArgsV2, copyIdx)  == offsetof(MVKGSIndirectArgs, copyIdx),  "copyIdx offset mismatch");
static_assert(offsetof(MVKGSRestartIndirectArgsV2, feeder)   == offsetof(MVKGSIndirectArgs, feeder),   "feeder offset mismatch");
static_assert(sizeof(MVKGSRestartIndirectArgsV2) == 84, "MVKGSRestartIndirectArgsV2 must match Metal GSRestartIndirectArgsV2");
struct MVKGSConvertParams {
	uint32_t srcStride;
	uint32_t drawCount;
	uint32_t gatherMode;
	uint32_t ivp;
	uint32_t feederTEW;
	uint32_t batchSize;
	uint32_t gatherTGWidth;
	uint32_t stride16;
	uint32_t capRecords;
	uint32_t capIndices;
	uint32_t gsInvocations;
	uint32_t flags;			// bit 0 = (provokingVertexMode == MTLProvokingVertexModeLast)
};

// Platform-tiered indirect GS scratch arena caps (Jetsam-safe on mobile).
#if MVK_MACOS
static constexpr uint64_t kMVKGSIndirectDefaultArenaBytes = 64ull * MEBI;
static constexpr uint64_t kMVKGSIndirectMaxArenaBytesCap  = 256ull * MEBI;
#else
static constexpr uint64_t kMVKGSIndirectDefaultArenaBytes = 16ull * MEBI;
static constexpr uint64_t kMVKGSIndirectMaxArenaBytesCap  = 64ull * MEBI;
#endif

struct MVKGSIndirectArena {
	const MVKMTLBufferAllocation* vtxOutBuff    = nullptr;
	const MVKMTLBufferAllocation* gsListBuff    = nullptr;
	const MVKMTLBufferAllocation* gsIdxCopyBuff = nullptr;
	const MVKMTLBufferAllocation* validBuff     = nullptr;
	const MVKMTLBufferAllocation* primSrcBuff   = nullptr;
	const MVKMTLBufferAllocation* exclMetaBuff  = nullptr;
	const MVKMTLBufferAllocation* localWinBuff  = nullptr;
	const MVKMTLBufferAllocation* blockSumsBuff = nullptr;
	const MVKMTLBufferAllocation* blockWinsBuff = nullptr;
	uint32_t capRecords    = 0;
	uint32_t capIndices    = 0;
	uint32_t srcIndexCount = 0;
};

// Acquires right-sized, encoder-cached reusable indirect GS scratch
// buffers with graceful OOM step-down to defaultArenaBytes and MVK_GS_TEST_CLAMP_128K_INDIRECT diagnostic override.
static bool mvkAcquireGSIndirectArena(MVKCommandEncoder* cmdEncoder,
									  MVKGraphicsPipeline* pipeline,
									  bool hasGather,
									  bool isRestart,
									  const MVKIndexMTLBufferBinding* pIbb,
									  bool xfbGSCaptureActive,
									  MVKGSIndirectArena& out) {
	out = {};
	const uint32_t stride = std::max<uint32_t>(pipeline->getGSInputRecordStride(), 16u);
	const uint32_t ivp = std::max<uint32_t>(pipeline->getGSInputVertsPerPrim(), 1u);
	const uint32_t ivpForBudget = hasGather ? (1u + ivp) : 1u;
	const uint64_t maxArenaBytes = std::min<uint64_t>(kMVKGSIndirectMaxArenaBytesCap,
													  cmdEncoder->getMetalFeatures().maxMTLBufferSize / 2);
	const uint64_t defaultArenaBytes = std::min<uint64_t>(kMVKGSIndirectDefaultArenaBytes, maxArenaBytes);

	const size_t idxSize = pIbb ? mvkMTLIndexTypeSizeInBytes((MTLIndexType)pIbb->mtlIndexType) : 0;
	uint64_t totalRecBytes = uint64_t(stride) * ivpForBudget;
	if (pIbb) {
		totalRecBytes += uint64_t(idxSize);
		if (isRestart) {
			// valid (1 B) + primSrc (8 B) + exclMeta (4 B) + localWin (4 B) + blockSums/Wins (~0.03 B)
			totalRecBytes += 1ull + 4ull * sizeof(uint32_t);
		}
	}
	const bool isDynGSXfb = pipeline->isGSXfbPipeline() && pipeline->isGSXfbDynamic();
	const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	if (isDynGSXfb) {
		// Budget both per-thread counts[] and prefixBuff[] (2 * gsInvocations * 4 B per input record).
		totalRecBytes += 2ull * uint64_t(gsInvocations) * sizeof(uint32_t);
		if (xfbGSCaptureActive) {
			for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
				uint32_t xfbStride = pipeline->getXfbStride(b);
				if (xfbStride) { totalRecBytes += uint64_t(pipeline->getGSXfbRecordsForBuffer(b)) * xfbStride; }
			}
		}
	}
	totalRecBytes = std::max<uint64_t>(totalRecBytes, 16u);

	uint32_t maxArenaRecords = uint32_t(std::min<uint64_t>(maxArenaBytes / totalRecBytes, UINT32_MAX));
	if (isDynGSXfb) {
		maxArenaRecords = std::min<uint32_t>(maxArenaRecords, uint32_t((UINT32_MAX / sizeof(uint32_t)) / gsInvocations));
		uint32_t recsPerPrim = std::max<uint32_t>(pipeline->getGSXfbRecordsPerInputPrim(), 1u);
		maxArenaRecords = std::min<uint32_t>(maxArenaRecords, UINT32_MAX / recsPerPrim);
		if (xfbGSCaptureActive) {
			for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
				uint64_t bytesPerPrim = uint64_t(pipeline->getGSXfbRecordsForBuffer(b)) * pipeline->getXfbStride(b);
				if (bytesPerPrim > 0) {
					maxArenaRecords = std::min<uint32_t>(maxArenaRecords, uint32_t(std::min<uint64_t>(UINT32_MAX / bytesPerPrim, UINT32_MAX)));
				}
			}
		}
	}
	if (mvkGSTestClamp128KIndirect()) {
		maxArenaRecords = std::min<uint32_t>(maxArenaRecords, kMVKMaxDrawIndirectVertexCount);
	}
	maxArenaRecords = std::max<uint32_t>(maxArenaRecords, 1u);

	uint32_t defaultCapRecs = uint32_t(std::min<uint64_t>(defaultArenaBytes / totalRecBytes, maxArenaRecords));
	defaultCapRecs = std::max<uint32_t>(defaultCapRecs, 1u);

	uint32_t desiredRecs = defaultCapRecs;
	uint32_t desiredIndices = defaultCapRecs;
	if (pIbb) {
		uint64_t remBytes = (pIbb->mtlBuffer && pIbb->offset < pIbb->mtlBuffer.length)
			? (pIbb->mtlBuffer.length - pIbb->offset) : 0ull;
		uint64_t rangeBytes = (pIbb->size > 0) ? std::min<uint64_t>(pIbb->size, remBytes) : remBytes;
		uint32_t maxBoundIndices = uint32_t(std::min<uint64_t>(idxSize ? (rangeBytes / idxSize) : 0ull, UINT32_MAX));
		out.srcIndexCount = maxBoundIndices;
		desiredIndices = std::clamp<uint32_t>(maxBoundIndices, 1u, maxArenaRecords);
		desiredRecs = std::clamp<uint32_t>(std::max<uint32_t>(defaultCapRecs, desiredIndices), 1u, maxArenaRecords);
	} else {
		uint64_t maxVbRecs = 0;
		const bool dynStride = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride);
		const auto& vkVBs = pipeline->getVkVertexBuffers();
		const auto& boundVBs = cmdEncoder->getVkGraphics()._vertexBuffers;
		for (uint32_t b = 0; b < kMVKMaxBufferCount; b++) {
			if (!vkVBs.get(b)) { continue; }
			const auto& vb = boundVBs[b];
			if (!vb.mtlBuffer) { continue; }
			uint64_t remBytes = (vb.offset < vb.mtlBuffer.length) ? (vb.mtlBuffer.length - vb.offset) : 0ull;
			uint64_t rangeBytes = (vb.size > 0) ? std::min<uint64_t>(vb.size, remBytes) : remBytes;
			uint32_t rawStride = dynStride ? vb.stride : pipeline->getVkVertexBufferStride(b);
			uint32_t effStride = (rawStride > 0u) ? rawStride : 4u;
			maxVbRecs = std::max<uint64_t>(maxVbRecs, rangeBytes / effStride);
		}
		desiredRecs = std::clamp<uint32_t>(std::max<uint32_t>(defaultCapRecs, uint32_t(std::min<uint64_t>(maxVbRecs, maxArenaRecords))),
										   1u, maxArenaRecords);
		desiredIndices = desiredRecs;
	}

	out.vtxOutBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
		MVKCommandEncoder::kMVKGSIndirectScratchVtxOut,
		NSUInteger(uint64_t(desiredRecs) * stride),
		NSUInteger(uint64_t(defaultCapRecs) * stride));
	if ( !mvkValidWritableTempAlloc(out.vtxOutBuff) ) { return false; }

	if (hasGather) {
		out.gsListBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchList,
			NSUInteger(uint64_t(desiredRecs) * ivp * stride),
			NSUInteger(uint64_t(defaultCapRecs) * ivp * stride));
		if ( !mvkValidWritableTempAlloc(out.gsListBuff) ) { return false; }
	}
	if (pIbb) {
		uint32_t fallbackIdx = std::min<uint32_t>(desiredIndices, defaultCapRecs);
		out.gsIdxCopyBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
			MVKCommandEncoder::kMVKGSIndirectScratchIdxCopy,
			NSUInteger(uint64_t(desiredIndices) * idxSize),
			NSUInteger(uint64_t(fallbackIdx) * idxSize));
		if ( !mvkValidWritableTempAlloc(out.gsIdxCopyBuff) ) { return false; }
		if (isRestart) {
			uint32_t desiredBlocks = std::max<uint32_t>((desiredIndices + kMVKGSRestartScanTGWidth - 1u) / kMVKGSRestartScanTGWidth, 1u);
			uint32_t fallbackBlocks = std::max<uint32_t>((fallbackIdx + kMVKGSRestartScanTGWidth - 1u) / kMVKGSRestartScanTGWidth, 1u);
			out.validBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchValid,
				NSUInteger(desiredIndices),
				NSUInteger(fallbackIdx));
			out.primSrcBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchPrimSrc,
				NSUInteger(uint64_t(desiredIndices) * 2 * sizeof(uint32_t)),
				NSUInteger(uint64_t(fallbackIdx) * 2 * sizeof(uint32_t)));
			out.exclMetaBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchExclMeta,
				NSUInteger(uint64_t(desiredIndices) * sizeof(uint32_t)),
				NSUInteger(uint64_t(fallbackIdx) * sizeof(uint32_t)));
			out.localWinBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchLocalWin,
				NSUInteger(uint64_t(desiredIndices) * sizeof(uint32_t)),
				NSUInteger(uint64_t(fallbackIdx) * sizeof(uint32_t)));
			out.blockSumsBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchBlockSums,
				NSUInteger(uint64_t(desiredBlocks) * sizeof(uint32_t)),
				NSUInteger(uint64_t(fallbackBlocks) * sizeof(uint32_t)));
			out.blockWinsBuff = cmdEncoder->acquireGSIndirectScratchBuffer(
				MVKCommandEncoder::kMVKGSIndirectScratchBlockWins,
				NSUInteger(uint64_t(desiredBlocks) * sizeof(uint32_t)),
				NSUInteger(uint64_t(fallbackBlocks) * sizeof(uint32_t)));
			if ( !mvkValidWritableTempAlloc(out.validBuff) || !mvkValidWritableTempAlloc(out.primSrcBuff) ||
				 !mvkValidWritableTempAlloc(out.exclMetaBuff) || !mvkValidWritableTempAlloc(out.localWinBuff) ||
				 !mvkValidWritableTempAlloc(out.blockSumsBuff) || !mvkValidWritableTempAlloc(out.blockWinsBuff) ) {
				return false;
			}
		}
	}

	// Re-derive exact GPU clamp counts from actual allocated lengths (safe under OOM step-down & reuse).
	uint64_t capFromVtx = out.vtxOutBuff->_length / stride;
	uint64_t capFromList = out.gsListBuff ? (out.gsListBuff->_length / (uint64_t(stride) * ivp)) : UINT64_MAX;
	out.capRecords = uint32_t(std::min<uint64_t>({ uint64_t(desiredRecs), capFromVtx, capFromList }));
	if (pIbb) {
		uint64_t capFromIdx = idxSize ? (out.gsIdxCopyBuff->_length / idxSize) : 0ull;
		uint64_t capFromValid = out.validBuff ? out.validBuff->_length : UINT64_MAX;
		uint64_t capFromPrim = out.primSrcBuff ? (out.primSrcBuff->_length / (2 * sizeof(uint32_t))) : UINT64_MAX;
		uint64_t capFromExcl = out.exclMetaBuff ? (out.exclMetaBuff->_length / sizeof(uint32_t)) : UINT64_MAX;
		uint64_t capFromLWin = out.localWinBuff ? (out.localWinBuff->_length / sizeof(uint32_t)) : UINT64_MAX;
		uint64_t capFromBSum = out.blockSumsBuff ? ((out.blockSumsBuff->_length / sizeof(uint32_t)) * uint64_t(kMVKGSRestartScanTGWidth)) : UINT64_MAX;
		uint64_t capFromBWin = out.blockWinsBuff ? ((out.blockWinsBuff->_length / sizeof(uint32_t)) * uint64_t(kMVKGSRestartScanTGWidth)) : UINT64_MAX;
		out.capIndices = uint32_t(std::min<uint64_t>({ uint64_t(desiredIndices), uint64_t(out.capRecords),
													   capFromIdx, capFromValid, capFromPrim,
													   capFromExcl, capFromLWin, capFromBSum, capFromBWin }));
	} else {
		out.capIndices = out.capRecords;
	}
	return true;
}

// GPU-safe divisor-0 (MTLStepFunctionConstant) firstInstance gather state.
struct MVKGSZeroDivisorGatherBinding {
	uint32_t mtlBuffIdx = 0;
	id<MTLBuffer> srcMTLBuffer = nil;
	VkDeviceSize srcOffset = 0;
	uint64_t vbRemLength = 0;
	uint32_t elemStride = 0;
	uint32_t copyBytes = 0;
	uint32_t slotStride = 0;
	uint32_t dynAttrStride = 0;
	const MVKMTLBufferAllocation* scratch = nullptr;
};
struct MVKGSZeroDivisorGatherState {
	MVKSmallVector<MVKGSZeroDivisorGatherBinding, 4> bindings;
	bool dynStride = false;
	id<MTLComputePipelineState> gatherCPS = nil;
};

static bool mvkPreflightXfbGSIndirectBuildCPS(MVKCommandEncoder* cmdEncoder) {
	if (!cmdEncoder->getCommandEncodingPool()->getCmdXfbGSIndirectBuildParamsMTLComputePipelineState()) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that builds transform-feedback parameters for an indirect/restart geometry-shader draw.");
		return false;
	}
	return true;
}

static bool mvkPrepareGSZeroDivisorGather(MVKCommandEncoder* cmdEncoder,
										  MVKGraphicsPipeline* pipeline,
										  uint32_t drawCount,
										  MVKGSZeroDivisorGatherState& out) {
	out.bindings.clear();
	out.dynStride = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::VertexStride);
	out.gatherCPS = nil;
	auto zeroDivs = pipeline->getZeroDivisorVertexBindings();
	if (zeroDivs.size() == 0 || drawCount == 0) { return true; }
	const auto& boundVBs = cmdEncoder->getVkGraphics()._vertexBuffers;
	for (const auto& zd : zeroDivs) {
		if (zd.srcBinding >= kMVKMaxBufferCount) { continue; }
		const auto& vb = boundVBs[zd.srcBinding];
		if (!vb.mtlBuffer) { continue; }
		uint32_t elemStride = out.dynStride ? vb.stride : zd.stride;
		if (elemStride == 0) { continue; }
		uint64_t copyBytes64 = std::max<uint64_t>(elemStride, zd.maxAttrEnd);
		uint64_t slotStride64 = mvkAlignByteCount(std::max<uint64_t>(copyBytes64, 4ull), 16ull);
		if (copyBytes64 > UINT32_MAX || slotStride64 > UINT32_MAX) {
			cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Divisor-0 vertex gather stride exceeds 32-bit range for an indirect geometry-shader draw.");
			return false;
		}
		uint32_t copyBytes = uint32_t(copyBytes64);
		uint32_t slotStride = uint32_t(slotStride64);
		const MVKMTLBufferAllocation* scratch = cmdEncoder->getTempMTLBuffer(size_t(drawCount) * slotStride, true);
		if ( !mvkValidWritableTempAlloc(scratch) ) { return false; }
		NSUInteger bufLen = vb.mtlBuffer.length;
		uint64_t baseOffset = uint64_t(vb.offset) + uint64_t(zd.translationOffset);
		uint64_t vbRangeEnd = (vb.offset < bufLen)
			? (uint64_t(vb.offset) + std::min<uint64_t>(vb.size ? vb.size : (bufLen - vb.offset), bufLen - vb.offset))
			: 0ull;
		VkDeviceSize bindOfst = (baseOffset < bufLen) ? VkDeviceSize(baseOffset) : 0;
		uint64_t remLen = (baseOffset < vbRangeEnd) ? (vbRangeEnd - baseOffset) : 0ull;
		out.bindings.push_back({
			pipeline->getMetalBufferIndexForVertexAttributeBinding(zd.binding),
			vb.mtlBuffer,
			bindOfst,
			remLen,
			elemStride,
			copyBytes,
			slotStride,
			vb.stride,
			scratch,
		});
	}
	if (!out.bindings.empty()) {
		out.gatherCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState();
		if ( !out.gatherCPS ) {
			cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the divisor-0 vertex gather compute pipeline for an indirect geometry-shader draw.");
			return false;
		}
	}
	return true;
}

static void mvkEncodeGSZeroDivisorGather(MVKCommandEncoder* cmdEncoder,
										 id<MTLComputeCommandEncoder> mtlComputeEnc,
										 const MVKGSZeroDivisorGatherState& zState,
										 id<MTLBuffer> indBuff,
										 VkDeviceSize indOffset,
										 uint32_t indStride,
										 uint32_t firstInstByteOffset,
										 uint32_t drawCount) {
	if (zState.bindings.empty()) { return; }
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlComputeEnc, zState.gatherCPS);
	state.bindBuffer(mtlComputeEnc, indBuff, indOffset, 0);
	bool nonUniform = cmdEncoder->getMetalFeatures().nonUniformThreadgroups;
	NSUInteger tew = zState.gatherCPS.threadExecutionWidth;
	for (const auto& b : zState.bindings) {
		struct {
			uint32_t drawCount, indirectStride, firstInstByteOffset, elemStride, copyBytes, slotStride, srcAlignMask, _pad;
			uint64_t vbRemLength;
		} params = { drawCount, indStride, firstInstByteOffset, b.elemStride, b.copyBytes, b.slotStride, uint32_t(b.srcOffset & 3u), 0u, b.vbRemLength };
		state.bindBuffer(mtlComputeEnc, b.srcMTLBuffer, b.srcOffset, 1);
		state.bindBuffer(mtlComputeEnc, b.scratch->_mtlBuffer, b.scratch->_offset, 2);
		state.bindStructBytes(mtlComputeEnc, &params, 3);
		if (nonUniform) {
			[mtlComputeEnc dispatchThreads: MTLSizeMake(drawCount, 1, 1)
					 threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		} else {
			[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(drawCount, tew), 1, 1)
						  threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		}
	}
}

static void mvkBindGSZeroDivisorGatherSlice(MVKCommandEncoder* cmdEncoder,
											id<MTLComputeCommandEncoder> mtlComputeEnc,
											const MVKGSZeroDivisorGatherState& zState,
											uint32_t drawIdx) {
	if (zState.bindings.empty()) { return; }
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	for (const auto& b : zState.bindings) {
		VkDeviceSize ofst = b.scratch->_offset + VkDeviceSize(drawIdx) * b.slotStride;
		if (zState.dynStride) {
			[mtlComputeEnc setBuffer: b.scratch->_mtlBuffer offset: ofst attributeStride: b.dynAttrStride atIndex: b.mtlBuffIdx];
		} else {
			[mtlComputeEnc setBuffer: b.scratch->_mtlBuffer offset: ofst atIndex: b.mtlBuffIdx];
		}
		state._bindings.buffers[b.mtlBuffIdx] = MVKStageResourceBindings::InvalidBuffer();
	}
}

// Shared indirect GS convert dispatch (non-indexed, indexed, and indexed-restart).
static void mvkEncodeGSIndirectConvert(MVKCommandEncoder* cmdEncoder,
									   id<MTLComputeCommandEncoder> mtlComputeEnc,
									   id<MTLComputePipelineState> convertCPS,
									   id<MTLBuffer> srcIndirectBuff,
									   VkDeviceSize srcIndirectOfst,
									   const MVKMTLBufferAllocation* tempIndirectBuff,
									   const MVKMTLBufferAllocation* paramsBuff,
									   const MVKMTLBufferAllocation* gatherParamsBuff,
									   const MVKGSConvertParams& gsConvertParams,
									   uint32_t gsParamsStride,
									   uint32_t drawCount) {
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlComputeEnc, convertCPS);
	state.bindBuffer(mtlComputeEnc, srcIndirectBuff,              srcIndirectOfst,          0);
	state.bindBuffer(mtlComputeEnc, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
	state.bindBuffer(mtlComputeEnc, paramsBuff->_mtlBuffer,       paramsBuff->_offset,       2);
	if (gatherParamsBuff) {
		state.bindBuffer(mtlComputeEnc, gatherParamsBuff->_mtlBuffer, gatherParamsBuff->_offset, 5);
	} else {
		// List mode: binding 5 is a never-written placeholder (Metal still requires a
		// buffer bound). It ALIASES the mesh params, so the kernel MUST keep its
		// list-mode guard around the gather-params store — an unconditional write
		// would clobber vertsPerInstance with the gather mode (~0u).
		state.bindBuffer(mtlComputeEnc, paramsBuff->_mtlBuffer, paramsBuff->_offset, 5);
	}
	state.bindStructBytes(mtlComputeEnc, &gsConvertParams, 3);
	state.bindStructBytes(mtlComputeEnc, &gsParamsStride, 4);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlComputeEnc dispatchThreads: MTLSizeMake(drawCount, 1, 1)
				 threadsPerThreadgroup: MTLSizeMake(convertCPS.threadExecutionWidth, 1, 1)];
	} else {
		[mtlComputeEnc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(drawCount, convertCPS.threadExecutionWidth), 1, 1)
					  threadsPerThreadgroup: MTLSizeMake(convertCPS.threadExecutionWidth, 1, 1)];
	}
}

// Shared indirect GS feeder compute dispatch (non-indexed, indexed, and indexed-restart).
// Callers pass non-null vtxOutBuff/idxBuff to bind Output/Index here, or nullptr if already bound.
static void mvkEncodeGSIndirectFeederDispatch(MVKCommandEncoder* cmdEncoder,
											  id<MTLComputeCommandEncoder> mtlComputeEnc,
											  MVKGraphicsPipeline* pipeline,
											  MVKSamplerLoweringSlot useLowered,
											  const MVKMTLBufferAllocation* vtxOutBuff,
											  const MVKMTLBufferAllocation* idxBuff,
											  const MVKMTLBufferAllocation* tempIndirectBuff,
											  NSUInteger gsArgsBase,
											  uint32_t gsCapRecords,
											  NSUInteger feederTEW) {
	if (vtxOutBuff && pipeline->needsVertexOutputBuffer()) {
		cmdEncoder->getMtlCompute().bindBuffer(mtlComputeEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset,
											   pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]);
	}
	if (idxBuff) {
		cmdEncoder->getMtlCompute().bindBuffer(mtlComputeEnc, idxBuff->_mtlBuffer, idxBuff->_offset,
											   pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Index]);
	}
	[mtlComputeEnc setStageInRegion: MTLRegionMake2D(0, 0, gsCapRecords, gsCapRecords)];
	[mtlComputeEnc setStageInRegionWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
								 indirectBufferOffset: gsArgsBase + offsetof(MVKGSIndirectArgs, feederSI)];
	[mtlComputeEnc dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
									 indirectBufferOffset: gsArgsBase + offsetof(MVKGSIndirectArgs, feeder)
									threadsPerThreadgroup: MTLSizeMake(feederTEW, 1, 1)];
}

// Shared indirect GS non-restart strip/fan gather compute dispatch.
static void mvkEncodeGSIndirectGatherDispatch(MVKCommandEncoder* cmdEncoder,
											  id<MTLComputeCommandEncoder> mtlComputeEnc,
											  id<MTLComputePipelineState> gsGatherCPS,
											  const MVKMTLBufferAllocation* vtxOutBuff,
											  const MVKMTLBufferAllocation* gsListBuff,
											  const MVKMTLBufferAllocation* gsGatherParamsBuff,
											  VkDeviceSize gatherParamsOfst,
											  const MVKMTLBufferAllocation* tempIndirectBuff,
											  NSUInteger gsArgsBase) {
	MVKMetalComputeCommandEncoderState& gsState = cmdEncoder->getMtlCompute();
	gsState.bindPipeline(mtlComputeEnc, gsGatherCPS);
	gsState.bindBuffer(mtlComputeEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset, 0);
	gsState.bindBuffer(mtlComputeEnc, gsListBuff->_mtlBuffer, gsListBuff->_offset, 1);
	// The gather's params struct is GPU-written: bind the per-draw block
	// (same kernel ABI as the direct path's setBytes).
	gsState.bindBuffer(mtlComputeEnc, gsGatherParamsBuff->_mtlBuffer, gatherParamsOfst, 2);
	[mtlComputeEnc dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
									 indirectBufferOffset: gsArgsBase + offsetof(MVKGSIndirectArgs, gather)
									threadsPerThreadgroup: MTLSizeMake(gsGatherCPS.threadExecutionWidth, 1, 1)];
}


// Returns the MVKVtxAdj adjacency mode for a topology, and zero for everything else. This is
// the ONE place a topology is classified as adjacency — the draw-encode re-route gate and the
// cmdDrawIndexedIndirectConvertBuffers index rewrite both read it, so a new topology can never
// reach one without the other (the gate/loop drift mvkICBCountInRange documents for the ICB paths).
static inline uint8_t mvkGetAdjacencyMode(VkPrimitiveTopology topology) {
	switch (topology) {
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:     return 1;
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:    return 2;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: return 3;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:return 4;
		default:                                                  return 0;
	}
}


#pragma mark -
#pragma mark MVKCmdDraw

VkResult MVKCmdDraw::setContent(MVKCommandBuffer* cmdBuff,
								uint32_t vertexCount,
								uint32_t instanceCount,
								uint32_t firstVertex,
								uint32_t firstInstance) {
	_vertexCount = vertexCount;
	_instanceCount = instanceCount;
	_firstVertex = firstVertex;
	_firstInstance = firstInstance;

    // Validate
    if ((_firstInstance != 0) && !(cmdBuff->getMetalFeatures().baseVertexInstanceDrawing)) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDraw(): The current device does not support drawing with a non-zero base instance.");
    }

	if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteDrawVertices(vertexCount, instanceCount); }
	return VK_SUCCESS;
}

// Populates and encodes a MVKCmdDrawIndexedIndirect command, after populating indexed indirect buffers.
void MVKCmdDraw::encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder) {

	// Create an indexed indirect buffer and populate it from the draw arguments.
	uint32_t indirectIdxBuffStride = sizeof(MTLDrawIndexedPrimitivesIndirectArguments);
	auto* indirectIdxBuff = cmdEncoder->getTempMTLBuffer(indirectIdxBuffStride);
	auto* pIndArg = (MTLDrawIndexedPrimitivesIndirectArguments*)indirectIdxBuff->getContents();
	pIndArg->indexCount = _vertexCount;
	// let the indirect index point to the beginning of vertex index buffer below
	pIndArg->indexStart = 0;
	pIndArg->baseVertex = 0;
	pIndArg->instanceCount = _instanceCount;
	pIndArg->baseInstance = _firstInstance;

	// Create an index buffer populated with synthetic indexes.
	// Start populating indexes directly from the beginning and align with corresponding vertexes by adding _firstVertex
	MTLIndexType mtlIdxType = MTLIndexTypeUInt32;
	auto* vtxIdxBuff = cmdEncoder->getTempMTLBuffer(mvkMTLIndexTypeSizeInBytes(mtlIdxType) * _vertexCount);
	auto* pIdxBuff = (uint32_t*)vtxIdxBuff->getContents();

	for (uint32_t idx = 0; idx < _vertexCount; idx++) {
		pIdxBuff[idx] = _firstVertex + idx;
	}

	MVKIndexMTLBufferBinding ibb;
	ibb.mtlIndexType = mtlIdxType;
	ibb.mtlBuffer = vtxIdxBuff->_mtlBuffer;
	ibb.offset = vtxIdxBuff->_offset;
	ibb.size = vtxIdxBuff->_length;

	MVKCmdDrawIndexedIndirect diiCmd;
	diiCmd.setContent(cmdEncoder->_cmdBuffer,
					  indirectIdxBuff->_mtlBuffer,
					  indirectIdxBuff->_offset,
					  1,
					  indirectIdxBuffStride,
					  _firstInstance);
	diiCmd.encode(cmdEncoder, ibb);
}

void MVKCmdDraw::encode(MVKCommandEncoder* cmdEncoder) {

	if (_vertexCount == 0 || _instanceCount == 0) { return; }	// Nothing to do.

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();

	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Emulated geometry shader: an emulated geometry-shader draw — validate the supported class up front
	// (never garbage), and derive the input-primitive count the mesh dispatch consumes plus the
	// strip/fan gather mode. (Primitive restart applies only to indexed draws.)
	uint32_t gsPrimCount = 0;
	uint32_t gsMeshRowVerts = 0;
	MVKGSGatherMode gsGatherMode = kMVKGSGatherNone;
	bool gsRestart = false;
	// Transform feedback: xfbCaptureVerts is the capture dispatch width (a strip/fan VS
	// capture expands it); xfbAccountRecs is what the byte/query accounting sees per instance —
	// for a capturing GEOMETRY pipeline that is output RECORDS (primCount × recordsPerInputPrim),
	// while the feeder still dispatches the plain vertex count.
	MVKGSGatherMode xfbGatherMode = kMVKGSGatherNone;
	uint32_t xfbCaptureVerts = _vertexCount;
	uint32_t xfbAccountRecs = _vertexCount;
	bool xfbGSCaptureActive = false;
	const MVKMTLBufferAllocation* xfbIdxBuff = nullptr;
	if (pipeline->isGeometryPipeline()) {
		if (!mvkValidateGSDraw(cmdEncoder, _instanceCount, _vertexCount, false, "vkCmdDraw", gsGatherMode, gsPrimCount, gsRestart)) { return; }
		if (gsPrimCount == 0) { return; }
		if (pipeline->isGSXfbPipeline() &&
			!mvkValidateGSXfbDraw(cmdEncoder, pipeline, gsRestart, gsPrimCount, _instanceCount, "vkCmdDraw", xfbGSCaptureActive, xfbAccountRecs)) { return; }
	}
	if (!mvkValidateTeseXfbDraw(cmdEncoder, pipeline, "vkCmdDraw")) { return; }
	if (pipeline->isXfbPipeline()) {
		if (!mvkValidateXfbDraw(cmdEncoder, pipeline, false, "vkCmdDraw", xfbGatherMode)) { return; }
		uint64_t xfbExpanded = mvkXfbExpandedVertexCount(xfbGatherMode, _vertexCount);
		if (xfbExpanded > UINT32_MAX) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDraw(): the primitive-order expansion of this strip or fan overflows the transform-feedback capture dispatch.");
			return;
		}
		xfbCaptureVerts = uint32_t(xfbExpanded);
		xfbAccountRecs = xfbCaptureVerts;	// a VS capture accounts one record per dispatch vertex
		// A strip/fan too short to assemble a primitive captures nothing AND rasterizes nothing.
		if (xfbCaptureVerts == 0) { return; }
	}

	// Metal doesn't support triangle fans or adjacency topologies natively on raster pipelines,
	// so encode them via an indexed indirect command instead — except on the geometry path, whose
	// gather pass consumes them directly, and on the transform-feedback path.
	VkPrimitiveTopology vkTopology = cmdEncoder->getVkGraphics().getVkPrimitiveTopology();
	if (__builtin_expect(vkTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || mvkGetAdjacencyMode(vkTopology) != 0, 0) &&
		!pipeline->isGeometryPipeline() && !pipeline->isXfbPipeline()) {
		encodeIndexedIndirect(cmdEncoder);
		return;
	}

	// : if this GS draw's Feeder VS (+ optional Gather) was hoisted into
	// the subpass's pre-pass compute encoder and live state matches every predicted field, skip
	// kMVKGraphicsStageVertex and encode the GS->Mesh raster draw directly in the live render pass.
	if (__builtin_expect(pipeline->isGeometryPipeline(), 0)) {
		if (auto* hoisted = cmdEncoder->takeHoistedGSDraw(this)) {
			const auto& vkGfx = cmdEncoder->getVkGraphics();
			const bool match = !hoisted->indexed &&
							   !gsRestart &&
							   !xfbGSCaptureActive &&
							   hoisted->pipeline == pipeline &&
							   hoisted->loweringSlot == useLowered &&
							   hoisted->vkTopology == vkTopology &&
							   hoisted->provokingVertexMode == vkGfx.getProvokingVertexMode() &&
							   hoisted->primitiveRestart == false &&
							   hoisted->vertexBuffersGeneration == vkGfx._vertexBuffersGeneration &&
							   hoisted->gsPrimCount == gsPrimCount &&
							   hoisted->meshInputBuff != nullptr;
			if (match) {
				cmdEncoder->_isIndexedDraw = false;
				cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);
				if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
				if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
				mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline, hoisted->meshInputBuff,
											 hoisted->gsPrimCount, xfbAccountRecs, _instanceCount,
											 hoisted->gsMeshRowVerts, false, nullptr, nullptr);
				return;
			}
		}
	}

    cmdEncoder->_isIndexedDraw = false;

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
    const MVKMTLBufferAllocation* gsListBuff = nullptr;
    const MVKMTLBufferAllocation* tcOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcPatchOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcLevelBuff = nullptr;
    const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
	struct {
		uint32_t inControlPointCount = 0;
		uint32_t patchCount = 0;
	} tessParams;
    uint32_t outControlPointCount = 0;
    if (pipeline->isTessellationPipeline()) {
        tessParams.inControlPointCount = cmdEncoder->getVkGraphics().getPatchControlPoints();
        outControlPointCount = pipeline->getOutputControlPointCount();
        tessParams.patchCount = mvkCeilingDivide(_vertexCount, tessParams.inControlPointCount) * _instanceCount;
    }
    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(sizeof(uint32_t));
        if (!tempDrawIDBuff || !tempDrawIDBuff->_mtlBuffer ||
            (pipeline->isGeometryPipeline() && !mvkValidWritableTempAlloc(tempDrawIDBuff))) { return; }

        // We don't currently support non-indirect multi-draw commands, so just 0.
        memset((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset, 0, sizeof(uint32_t));
    }
    // Acquire and validate all GS temp allocations up front BEFORE encodeStoreActions(true) /
    // getMTLComputeEncoder so OOM / emergency-region refusal never dispatches GPU compute writes.
    if (__builtin_expect(pipeline->isGeometryPipeline(), 0)) {
        gsMeshRowVerts = mvkGSFeederRowVerts(_vertexCount);
        if (pipeline->needsVertexOutputBuffer()) {
            size_t vtxOutSize = size_t(gsMeshRowVerts) * _instanceCount * pipeline->getGSInputRecordStride();
            vtxOutBuff = cmdEncoder->getTempMTLBuffer(vtxOutSize, true);
            if (!mvkValidWritableTempAlloc(vtxOutBuff)) { return; }
        }
        if (gsGatherMode != kMVKGSGatherNone) {
            size_t outVtxCount = size_t(gsPrimCount) * pipeline->getGSInputVertsPerPrim();
            gsListBuff = cmdEncoder->getTempMTLBuffer(outVtxCount * _instanceCount * pipeline->getGSInputRecordStride(), true);
            if (!mvkValidWritableTempAlloc(gsListBuff)) { return; }
        }
    }
    for (uint32_t s : stages) {
        auto stage = MVKGraphicsStage(s);
        if (stage == kMVKGraphicsStageVertex &&
            (pipeline->isXfbPipeline() || (pipeline->isGSXfbPipeline() && xfbGSCaptureActive && !gsRestart))) {
            if (xfbGatherMode != kMVKGSGatherNone) {
                xfbIdxBuff = mvkEncodeXfbExpandIndices(cmdEncoder, xfbGatherMode, _vertexCount, nullptr, 0);
                if ( !xfbIdxBuff ) { return; }
            }
            if ( !mvkEncodeXfbPreDraw(cmdEncoder, pipeline, xfbAccountRecs, gsPrimCount, _instanceCount) ) { return; }
        }
        cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

		if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }	// Abort if this pipeline stage could not be compiled.

		id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;

		switch (stage) {
            case kMVKGraphicsStageVertex: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsVertexOutputBuffer()) {
                    if (!pipeline->isGeometryPipeline()) {
                        // An xfb/tess capture pass writes one record per DISPATCH vertex — the
                        // strip/fan expansion widens that past the draw's own vertex count.
                        size_t vtxOutSize = size_t(xfbCaptureVerts) * _instanceCount * 4 * dvcLimits.maxVertexOutputComponents;
                        vtxOutBuff = cmdEncoder->getTempMTLBuffer(vtxOutSize, true);
                    }
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsDrawIdBuffer()) {
                    [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                          offset: tempDrawIDBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                }
                if (pipeline->isXfbPipeline()) {
                    mvkEncodeXfbCaptureBindings(cmdEncoder, mtlTessCtlEncoder, pipeline, xfbCaptureVerts, _instanceCount);
                }
				id<MTLComputePipelineState> vtxState = xfbIdxBuff ? pipeline->getTessVertexStageIndex32State(useLowered)
																  : pipeline->getTessVertexStageState(useLowered);
				if (!vtxState || vtxState.threadExecutionWidth == 0) {
					cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the vertex compute pipeline for a draw.");
					if (pipeline->isGeometryPipeline() || pipeline->isXfbPipeline()) { cmdEncoder->restartInternalMetalRenderPass(); }
					return;
				}
                if (xfbIdxBuff) {
                    // The synthesized primitive-order stream makes this an INDEXED capture
                    // dispatch: bind the uint32 stream and override the non-indexed compute state
                    // finalizeDrawState picked. BOTH go through the tracker — the implicit Index
                    // id descends into the range the xfb pre-pass kernels bind (see the tracker
                    // invariant on mvkEncodeXfbCaptureBindings), so a raw bind here would let a
                    // later draw's tracked bind of the same index be skipped.
                    cmdEncoder->getMtlCompute().bindPipeline(mtlTessCtlEncoder, vtxState);
                    cmdEncoder->getMtlCompute().bindBuffer(mtlTessCtlEncoder, xfbIdxBuff->_mtlBuffer, xfbIdxBuff->_offset,
                                                           pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Index]);
                }
				[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(_firstVertex, _firstInstance, xfbCaptureVerts, _instanceCount)];
				// If there are vertex bindings with a zero vertex divisor, I need to offset them by
				// _firstInstance * stride, since that is the expected behaviour for a divisor of 0.
                cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(xfbCaptureVerts, _instanceCount, 1)
					             threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(xfbCaptureVerts, vtxState.threadExecutionWidth), _instanceCount, 1)
                                      threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				}
                if (pipeline->isGeometryPipeline()) {
                    if (gsGatherMode != kMVKGSGatherNone) {
                        // Strip/fan input: expand the captured records to list order before
                        // the mesh stage consumes them.
                        vtxOutBuff = mvkEncodeGSGatherStripToList(cmdEncoder, mtlTessCtlEncoder, pipeline, vtxOutBuff, gsPrimCount, gsGatherMode, gsMeshRowVerts, _instanceCount, gsListBuff);
                        if ( !vtxOutBuff ) { return; }	// Abort: gather pipeline or buffer unavailable.
                        gsMeshRowVerts = gsPrimCount * pipeline->getGSInputVertsPerPrim();
                    }
                    // The feeder ran on a compute encoder, which ended the render pass; unlike
                    // tessellation there is no further compute stage, so restart it here for
                    // the mesh-stage draw.
                    cmdEncoder->restartInternalMetalRenderPass();
                }
                if (pipeline->isXfbPipeline()) {
                    // The capture pass ran on a compute encoder, which ended the render pass. Restart
                    // it: under rasterizerDiscardEnable (tier A) so the enclosing render pass stays
                    // live for whatever the app encodes next, and when the pipeline also rasterizes
                    // (tier B) so the rasterization stage that follows draws into it.
                    cmdEncoder->restartInternalMetalRenderPass();
                }
                break;
			}
            case kMVKGraphicsStageTessControl: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsTessCtlOutputBuffer()) {
                    tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                          offset: tcOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsTessCtlPatchOutputBuffer()) {
                    tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                          offset: tcPatchOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::PatchOutput]];
                }
                tcLevelBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);
                [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                      offset: tcLevelBuff->_offset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::TessLevel]];
                cmdEncoder->setComputeBytes(mtlTessCtlEncoder,
                                            &tessParams,
                                            sizeof(tessParams),
                                            pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::IndirectParams]);
                if (pipeline->needsVertexOutputBuffer()) {
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                }

				NSUInteger sgSize = pipeline->getTessControlStageState(useLowered).threadExecutionWidth;
				NSUInteger wgSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
				while (wgSize > dvcLimits.maxComputeWorkGroupSize[0]) {
					sgSize >>= 1;
					wgSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
				}
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(tessParams.patchCount * outControlPointCount, 1, 1)
								 threadsPerThreadgroup: MTLSizeMake(wgSize, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(tessParams.patchCount * outControlPointCount, wgSize), 1, 1)
									  threadsPerThreadgroup: MTLSizeMake(wgSize, 1, 1)];
				}
                // Running this stage prematurely ended the render pass, so we have to start it up again.
                // TODO: On iOS, maybe we could use a tile shader to avoid this.
                cmdEncoder->restartInternalMetalRenderPass();
                break;
			}
            case kMVKGraphicsStageRasterization:
                if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
                if (pipeline->isGeometryPipeline()) {
                    mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline, vtxOutBuff, gsPrimCount, xfbAccountRecs, _instanceCount, gsMeshRowVerts, xfbGSCaptureActive, nullptr, nullptr);
                } else if (pipeline->isTessellationPipeline()) {
                    if (pipeline->needsTessCtlOutputBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcOutBuff->_mtlBuffer
                                                                offset: tcOutBuff->_offset
                                                               atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalInputBufferBinding)];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcPatchOutBuff->_mtlBuffer
                                                                offset: tcPatchOutBuff->_offset
                                                               atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalPatchInputBufferBinding)];
                    }
                    [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcLevelBuff->_mtlBuffer
                                                            offset: tcLevelBuff->_offset
                                                           atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalLevelBufferBinding)];
                    [cmdEncoder->_mtlRenderEncoder setTessellationFactorBuffer: tcLevelBuff->_mtlBuffer
                                                                        offset: tcLevelBuff->_offset
                                                                instanceStride: 0];
                    [cmdEncoder->_mtlRenderEncoder drawPatches: outControlPointCount
                                                    patchStart: 0
                                                    patchCount: tessParams.patchCount
                                              patchIndexBuffer: nil
                                        patchIndexBufferOffset: 0
                                                 instanceCount: 1
                                                  baseInstance: 0];
                } else {
                    MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
                    uint32_t viewCount = subpass->isMultiview() ? subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()) : 1;
                    uint32_t instanceCount = _instanceCount * viewCount;
                    cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
                    if (pipeline->needsDrawIdBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                offset: tempDrawIDBuff->_offset
                                                               atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                    }
                    if (mtlFeats.baseVertexInstanceDrawing) {
                        [cmdEncoder->_mtlRenderEncoder drawPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                          vertexStart: _firstVertex
                                                          vertexCount: _vertexCount
                                                        instanceCount: instanceCount
                                                         baseInstance: _firstInstance];
                    } else {
                        [cmdEncoder->_mtlRenderEncoder drawPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                          vertexStart: _firstVertex
                                                          vertexCount: _vertexCount
                                                        instanceCount: instanceCount];
                    }
                }
                break;
        }
    }
}


#pragma mark -
#pragma mark MVKCmdDrawIndexed

VkResult MVKCmdDrawIndexed::setContent(MVKCommandBuffer* cmdBuff,
									   uint32_t indexCount,
									   uint32_t instanceCount,
									   uint32_t firstIndex,
									   int32_t vertexOffset,
									   uint32_t firstInstance) {
	_indexCount = indexCount;
	_instanceCount = instanceCount;
	_firstIndex = firstIndex;
	_vertexOffset = vertexOffset;
	_firstInstance = firstInstance;

    // Validate
	auto& mtlFeats = cmdBuff->getMetalFeatures();
    if ((_firstInstance != 0) && !(mtlFeats.baseVertexInstanceDrawing)) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndexed(): The current device does not support drawing with a non-zero base instance.");
    }
    if ((_vertexOffset != 0) && !(mtlFeats.baseVertexInstanceDrawing)) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndexed(): The current device does not support drawing with a non-zero base vertex.");
    }

	if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteDrawVertices(indexCount, instanceCount); }
	return VK_SUCCESS;
}

// Populates and encodes a MVKCmdDrawIndexedIndirect command, after populating an indexed indirect buffer.
void MVKCmdDrawIndexed::encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder) {

	// Create an indexed indirect buffer and populate it from the draw arguments.
	uint32_t indirectIdxBuffStride = sizeof(MTLDrawIndexedPrimitivesIndirectArguments);
	auto* indirectIdxBuff = cmdEncoder->getTempMTLBuffer(indirectIdxBuffStride);
	auto* pIndArg = (MTLDrawIndexedPrimitivesIndirectArguments*)indirectIdxBuff->getContents();
	pIndArg->indexCount = _indexCount;
	pIndArg->indexStart = _firstIndex;
	pIndArg->baseVertex = _vertexOffset;
	pIndArg->instanceCount = _instanceCount;
	pIndArg->baseInstance = _firstInstance;

	MVKCmdDrawIndexedIndirect diiCmd;
	diiCmd.setContent(cmdEncoder->_cmdBuffer,
					  indirectIdxBuff->_mtlBuffer,
					  indirectIdxBuff->_offset,
					  1,
					  indirectIdxBuffStride,
					  _firstInstance);
	diiCmd.encode(cmdEncoder);
}

static const MVKMTLBufferAllocation* convertUint8IndexBuffer(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibb) {
    // Copy 8-bit indices into 16-bit index buffer compatible with Metal.
    const auto numIndices = ibb.size;
    auto* uint16Buf = cmdEncoder->getTempMTLBuffer(numIndices * 2);

    cmdEncoder->encodeStoreActions(true);

    // Determine the number of full threadgroups we can dispatch to cover the buffer content efficiently.
    // Some GPU's report different values for max threadgroup width between the pipeline state and device,
    // so conservatively use the minimum of these two reported values.
    id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getConvertUint8IndicesMTLComputePipelineState();
    NSUInteger tgWidth = std::min(cps.maxTotalThreadsPerThreadgroup, cmdEncoder->getMTLDevice().maxThreadsPerThreadgroup.width);
    NSUInteger tgCount = numIndices / tgWidth;

    MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
    id<MTLComputeCommandEncoder> mtlComputeEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandConvertUint8Indices);
    state.bindPipeline(mtlComputeEnc, cps);
    state.bindBuffer(mtlComputeEnc, ibb.mtlBuffer, ibb.offset, 0);
    state.bindBuffer(mtlComputeEnc, uint16Buf->_mtlBuffer, uint16Buf->_offset, 1);

    // Run as many full threadgroups as will fit into the buffer content.
    if (tgCount > 0) {
        [mtlComputeEnc dispatchThreadgroups: MTLSizeMake(tgCount, 1, 1)
                       threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
    }

    // If there is left-over buffer content after running full threadgroups, or if the buffer content
    // fits within a single threadgroup, run a single partial threadgroup of the appropriate size.
    auto remainderIndexCount = numIndices % tgWidth;
    if (remainderIndexCount > 0) {
        if (tgCount > 0) {
            const auto indicesConverted = tgCount * tgWidth;
            state.bindBuffer(mtlComputeEnc, ibb.mtlBuffer, ibb.offset + indicesConverted, 0);
            state.bindBuffer(mtlComputeEnc, uint16Buf->_mtlBuffer, uint16Buf->_offset + indicesConverted * 2, 1);
        }
        [mtlComputeEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup: MTLSizeMake(remainderIndexCount, 1, 1)];
    }

    // Note (Bug 1): close the ConvertUint8Indices Compute encoder and emit
    // helper Vertex->(Vertex|ObjectMesh|Fragment) + Fragment->Fragment barriers so the restarted
    // render pass waits for the converted uint16 indices under Untracked buffers without
    // serializing Vertex/ObjectMesh behind the prior pass's Fragment stage.
    const bool uint8StageCopy = MVKCommandEncoder::occupancyTestUint8StageCopy();
    mvkLogOccupancyObs("uint8_stage=%s\n", uint8StageCopy ? "copy" : "vertex");
    cmdEncoder->endCurrentMetalEncoding();
    if (!uint8StageCopy) {
        cmdEncoder->setInternalRestartBarriers(1ull << kMVKBarrierStageVertex);
    }

    // Running this stage prematurely ended the render pass, so we have to start it up again.
    cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass, false);

    return uint16Buf;
}

void MVKCmdDrawIndexed::encode(MVKCommandEncoder* cmdEncoder) {

	if (_indexCount == 0 || _instanceCount == 0) { return; }	// Nothing to do.

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();

	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Emulated geometry shader: an emulated geometry-shader draw — validate the supported class up front
	// (never garbage), and derive the input-primitive count the mesh dispatch consumes plus the
	// strip/fan gather mode. The feeder writes records in index-buffer position order, so the
	// captured stream of a list draw is already primitive-ordered. Restart-enabled strip/fan
	// draws take the restart-aware gather (gsPrimCount is then the no-restart upper bound; the
	// true data-dependent count is GPU-computed by the scan).
	uint32_t gsPrimCount = 0;
	uint32_t gsMeshRowVerts = 0;
	MVKGSGatherMode gsGatherMode = kMVKGSGatherNone;
	bool gsRestart = false;
	const MVKMTLBufferAllocation* gsValidBuff = nullptr;
	const MVKMTLBufferAllocation* gsMeshParamsBuff = nullptr;
	const MVKMTLBufferAllocation* gsDispatchArgsBuff = nullptr;
	// Transform feedback: a strip/fan xfb draw captures through a primitive-order expansion
	// of the app's index stream (see mvkEncodeXfbExpandIndices); a capturing GEOMETRY pipeline
	// accounts output RECORDS while the feeder still dispatches the plain index count.
	MVKGSGatherMode xfbGatherMode = kMVKGSGatherNone;
	uint32_t xfbCaptureVerts = _indexCount;
	uint32_t xfbAccountRecs = _indexCount;
	bool xfbGSCaptureActive = false;
	bool xfbRestart = false;
	const MVKMTLBufferAllocation* xfbIdxBuff = nullptr;
	const MVKMTLBufferAllocation* xfbCapArgsBuff = nullptr;
	if (!mvkValidateTeseXfbDraw(cmdEncoder, pipeline, "vkCmdDrawIndexed")) { return; }
	if (pipeline->isXfbPipeline()) {
		if (!mvkValidateXfbDraw(cmdEncoder, pipeline, true, "vkCmdDrawIndexed", xfbGatherMode, &xfbRestart)) { return; }
		uint64_t xfbExpanded = mvkXfbExpandedVertexCount(xfbGatherMode, _indexCount);
		if (xfbExpanded > UINT32_MAX) {
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndexed(): the primitive-order expansion of this strip or fan overflows the transform-feedback capture dispatch.");
			return;
		}
		xfbCaptureVerts = uint32_t(xfbExpanded);
		xfbAccountRecs = xfbCaptureVerts;	// a VS capture accounts one record per dispatch vertex
		// A strip/fan too short to assemble a primitive captures nothing AND rasterizes nothing.
		if (xfbCaptureVerts == 0) { return; }
	}
	if (pipeline->isGeometryPipeline()) {
		if (!mvkValidateGSDraw(cmdEncoder, _instanceCount, _indexCount, true, "vkCmdDrawIndexed", gsGatherMode, gsPrimCount, gsRestart)) { return; }
		if (gsPrimCount == 0) { return; }
		if (pipeline->isGSXfbPipeline() &&
			!mvkValidateGSXfbDraw(cmdEncoder, pipeline, gsRestart, gsPrimCount, _instanceCount, "vkCmdDrawIndexed", xfbGSCaptureActive, xfbAccountRecs)) { return; }
	}

	// Metal doesn't support triangle fans or adjacency topologies natively on raster pipelines,
	// so encode them via an indexed indirect command instead — except on the geometry path, whose
	// gather pass consumes them directly, and on the transform-feedback path.
	VkPrimitiveTopology vkTopology = cmdEncoder->getVkGraphics().getVkPrimitiveTopology();
	if ((vkTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || mvkGetAdjacencyMode(vkTopology) != 0) &&
		!pipeline->isGeometryPipeline() && !pipeline->isXfbPipeline()) {
		encodeIndexedIndirect(cmdEncoder);
		return;
	}

	// : check hoisted GS draw BEFORE convertUint8IndexBuffer so hoisted
	// UINT8 indexed GS draws avoid an unnecessary mid-pass compute conversion + render-pass split.
	if (pipeline->isGeometryPipeline()) {
		if (auto* hoisted = cmdEncoder->takeHoistedGSDraw(this)) {
			const auto& vkGfx = cmdEncoder->getVkGraphics();
			const auto& liveIB = vkGfx._indexBuffer;
			const bool match = hoisted->indexed &&
							   !gsRestart &&
							   !xfbGSCaptureActive &&
							   hoisted->pipeline == pipeline &&
							   hoisted->loweringSlot == useLowered &&
							   hoisted->vkTopology == vkTopology &&
							   hoisted->provokingVertexMode == vkGfx.getProvokingVertexMode() &&
							   hoisted->primitiveRestart == vkGfx.isPrimitiveRestartEnabled() &&
							   hoisted->vertexBuffersGeneration == vkGfx._vertexBuffersGeneration &&
							   hoisted->gsPrimCount == gsPrimCount &&
							   hoisted->meshInputBuff != nullptr &&
							   liveIB.mtlBuffer == hoisted->indexBuffer.mtlBuffer &&
							   liveIB.offset == hoisted->indexBuffer.offset &&
							   liveIB.size == hoisted->indexBuffer.size &&
							   liveIB.vkIndexType == hoisted->indexBuffer.vkIndexType;
			if (match) {
				cmdEncoder->_isIndexedDraw = true;
				cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);
				if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
				if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
				mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline, hoisted->meshInputBuff,
											 hoisted->gsPrimCount, xfbAccountRecs, _instanceCount,
											 hoisted->gsMeshRowVerts, false, nullptr, nullptr);
				return;
			}
		}
	}

    cmdEncoder->_isIndexedDraw = true;

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    MVKIndexMTLBufferBinding ibb = cmdEncoder->getVkGraphics()._indexBuffer;
    if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8) {
        auto* converted = convertUint8IndexBuffer(cmdEncoder, ibb);
        if (!converted || cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
        ibb.mtlBuffer = converted->_mtlBuffer;
        ibb.offset = converted->_offset;
    }

    size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType);
    VkDeviceSize idxBuffOffset = ibb.offset + (_firstIndex * idxSize);

    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
    const MVKMTLBufferAllocation* gsListBuff = nullptr;
    const MVKMTLBufferAllocation* gsPrimSrcBuff = nullptr;
    const MVKMTLBufferAllocation* tcOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcPatchOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcLevelBuff = nullptr;
    const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
	const MVKMTLBufferAllocation* gsSanIdxBuff = nullptr;
	struct {
		uint32_t inControlPointCount = 0;
		uint32_t patchCount = 0;
	} tessParams;
    uint32_t outControlPointCount = 0;
    if (pipeline->isTessellationPipeline()) {
        tessParams.inControlPointCount = cmdEncoder->getVkGraphics().getPatchControlPoints();
        outControlPointCount = pipeline->getOutputControlPointCount();
        tessParams.patchCount = mvkCeilingDivide(_indexCount, tessParams.inControlPointCount) * _instanceCount;
    }
    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(sizeof(uint32_t));
        if (!tempDrawIDBuff || !tempDrawIDBuff->_mtlBuffer ||
            (pipeline->isGeometryPipeline() && !mvkValidWritableTempAlloc(tempDrawIDBuff))) { return; }

        // We don't currently support non-indirect multi-draw commands, so just 0.
        memset((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset, 0, sizeof(uint32_t));
    }
    MVKGSXfbDynDrawState gsRestartXfbDynState;
    // Acquire and validate all GS temp allocations up front BEFORE gsRestart's
    // encodeStoreActions(true) / getMTLComputeEncoder so OOM / emergency refusal never dispatches
    // compute writes or flushes/ends the render pass unnecessarily.
    if (pipeline->isGeometryPipeline()) {
        gsMeshRowVerts = mvkGSFeederRowVerts(_indexCount);
        uint32_t gsStride = pipeline->getGSInputRecordStride();
        uint32_t gsIVP = pipeline->getGSInputVertsPerPrim();
        if (pipeline->needsVertexOutputBuffer()) {
            vtxOutBuff = cmdEncoder->getTempMTLBuffer(size_t(gsMeshRowVerts) * _instanceCount * gsStride, true);
            if (!mvkValidWritableTempAlloc(vtxOutBuff)) { return; }
        }
        if (gsRestart) {
            gsSanIdxBuff = cmdEncoder->getTempMTLBuffer(size_t(_indexCount) * idxSize, true);
            gsValidBuff = cmdEncoder->getTempMTLBuffer(_indexCount, true);
            gsListBuff = cmdEncoder->getTempMTLBuffer(size_t(gsPrimCount) * gsIVP * _instanceCount * gsStride, true);
            gsPrimSrcBuff = cmdEncoder->getTempMTLBuffer(size_t(gsPrimCount) * 2 * sizeof(uint32_t), true);
            gsMeshParamsBuff = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t), true);
            gsDispatchArgsBuff = cmdEncoder->getTempMTLBuffer(2 * sizeof(MTLDispatchThreadgroupsIndirectArguments), true);
            if (!mvkValidWritableTempAlloc(gsSanIdxBuff) || !mvkValidWritableTempAlloc(gsValidBuff) ||
                !mvkValidWritableTempAlloc(gsListBuff) || !mvkValidWritableTempAlloc(gsPrimSrcBuff) ||
                !mvkValidWritableTempAlloc(gsMeshParamsBuff) || !mvkValidWritableTempAlloc(gsDispatchArgsBuff)) {
                return;
            }
            if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
                if (!mvkPreflightXfbGSIndirectBuildCPS(cmdEncoder)) { return; }
                if (!cmdEncoder->promoteXfbCountersToGPU()) { return; }
                auto& xfbState = cmdEncoder->getXfbState();
                if (!mvkValidWritableTempAlloc(xfbState.runningCounters) || !mvkValidWritableTempAlloc(xfbState.paramsBuffer)) { return; }
                if (pipeline->isGSXfbDynamic()) {
                    const uint32_t gsInv = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
                    uint32_t maxDynThreads = gsPrimCount * gsInv * _instanceCount;
                    if (!mvkPrepareGSXfbDynDrawState(cmdEncoder, pipeline, maxDynThreads, true, /*gpuThreadCount=*/true, gsRestartXfbDynState)) { return; }
                }
            }
        } else if (gsGatherMode != kMVKGSGatherNone) {
            gsListBuff = cmdEncoder->getTempMTLBuffer(size_t(gsPrimCount) * gsIVP * _instanceCount * gsStride, true);
            if (!mvkValidWritableTempAlloc(gsListBuff)) { return; }
        }
    }

	// A restart-enabled geometry draw sanitizes the index stream (sentinels -> 0, plus the
	// validity map the scan consumes) BEFORE the feeder runs, on the same compute encoder the
	// feeder will use: a stage-in fetch through a sentinel index would read vertex attributes
	// out of bounds. The feeder then consumes the sanitized copy in place of the app's indices;
	// the later finalizeDrawState re-binds the feeder's own pipeline and resources over these.
	if (gsRestart) {
		// Same contract as finalizeDrawState's vertex stage: the render pass attachments must
		// be STORED before switching to a compute encoder, or the pending clear/content is
		// discarded and the post-feeder render pass restart loads garbage.
		if ( !mvkCmdDrawTestNoPrepassStoreFlush() ) {			// gate-only skip; indirect draw check
			cmdEncoder->encodeStoreActions(true);
		}
		id<MTLComputeCommandEncoder> mtlSanitizeEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		if (!mvkEncodeGSRestartSanitize(cmdEncoder, mtlSanitizeEnc, ibb, idxBuffOffset, _indexCount, gsSanIdxBuff, gsValidBuff)) { return; }
	}
    for (uint32_t s : stages) {
        auto stage = MVKGraphicsStage(s);
        id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
        if (stage == kMVKGraphicsStageVertex &&
            (pipeline->isXfbPipeline() || (pipeline->isGSXfbPipeline() && xfbGSCaptureActive && !gsRestart))) {
            if (xfbRestart) {
                // Restart-cut strip capture: the surviving primitive count is data-dependent,
                // so the whole prelude — expansion, params, capture dispatch args — is GPU-derived;
                // mvkEncodeXfbPreDraw's CPU accounting must NOT also run for this draw.
                uint32_t xfbQueryVpp = (cmdEncoder->getXfbState().queryResultsBuffer != nil)
                    ? mvkXfbVertsPerPrimitive(cmdEncoder->getVkGraphics().getVkPrimitiveTopology()) : 0;
                xfbIdxBuff = mvkEncodeXfbRestartExpandIndices(cmdEncoder, pipeline, xfbGatherMode, _indexCount,
                                                              ibb, idxBuffOffset, _instanceCount, _firstInstance,
                                                              (uint32_t)_vertexOffset, xfbQueryVpp, xfbCapArgsBuff);
                if ( !xfbIdxBuff ) { return; }
            } else {
                if (xfbGatherMode != kMVKGSGatherNone) {
                    xfbIdxBuff = mvkEncodeXfbExpandIndices(cmdEncoder, xfbGatherMode, _indexCount, &ibb, idxBuffOffset);
                    if ( !xfbIdxBuff ) { return; }
                }
                if ( !mvkEncodeXfbPreDraw(cmdEncoder, pipeline, xfbAccountRecs, gsPrimCount, _instanceCount) ) { return; }
            }
        }
        cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

		if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }	// Abort if this pipeline stage could not be compiled.

        switch (stage) {
            case kMVKGraphicsStageVertex: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsVertexOutputBuffer()) {
                    if (!pipeline->isGeometryPipeline()) {
                        // An xfb/tess capture pass writes one record per DISPATCH vertex — the
                        // strip/fan expansion widens that past the draw's own index count.
                        size_t vtxOutSize = size_t(xfbCaptureVerts) * _instanceCount * 4 * dvcLimits.maxVertexOutputComponents;
                        vtxOutBuff = cmdEncoder->getTempMTLBuffer(vtxOutSize, true);
                    }
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsDrawIdBuffer()) {
                    [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                          offset: tempDrawIDBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                }
				// Restart-enabled geometry draws feed on the sanitized index copy (offset 0); a
				// strip/fan xfb draw feeds on the synthesized primitive-order uint32 stream. The
				// bind goes through the TRACKER: the implicit Index id descends into the range the
				// xfb pre-pass kernels tracked-bind (see the invariant on
				// mvkEncodeXfbCaptureBindings), and a raw bind behind the tracker's back would let
				// a later draw's tracked bind of the same index be skipped.
				cmdEncoder->getMtlCompute().bindBuffer(mtlTessCtlEncoder,
													   xfbIdxBuff ? xfbIdxBuff->_mtlBuffer : (gsSanIdxBuff ? gsSanIdxBuff->_mtlBuffer : ibb.mtlBuffer),
													   xfbIdxBuff ? xfbIdxBuff->_offset : (gsSanIdxBuff ? gsSanIdxBuff->_offset : idxBuffOffset),
													   pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Index]);
                if (pipeline->isXfbPipeline()) {
                    mvkEncodeXfbCaptureBindings(cmdEncoder, mtlTessCtlEncoder, pipeline, xfbCaptureVerts, _instanceCount);
                }
				id<MTLComputePipelineState> vtxState = xfbIdxBuff ? pipeline->getTessVertexStageIndex32State(useLowered)
					: (ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State(useLowered) : pipeline->getTessVertexStageIndex32State(useLowered));
				if (!vtxState || vtxState.threadExecutionWidth == 0) {
					cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the indexed vertex compute pipeline for a draw.");
					if (pipeline->isGeometryPipeline() || pipeline->isXfbPipeline()) { cmdEncoder->restartInternalMetalRenderPass(); }
					return;
				}
                if (xfbIdxBuff) {
                    // The synthesized stream is uint32 regardless of the app's index type, so
                    // override the compute state finalizeDrawState picked from the app binding
                    // (through the tracker, so a later draw rebinds).
                    cmdEncoder->getMtlCompute().bindPipeline(mtlTessCtlEncoder, vtxState);
                }
				[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(_vertexOffset, _firstInstance, xfbCaptureVerts, _instanceCount)];
				// If there are vertex bindings with a zero vertex divisor, I need to offset them by
				// _firstInstance * stride, since that is the expected behaviour for a divisor of 0.
                cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
				if (xfbCapArgsBuff) {
					// Restart capture: the surviving vertex count is GPU-computed, so the
					// region set above is the belt-and-braces CPU upper bound and the real region
					// + threadgroup counts come from the args the build dispatch wrote.
					[mtlTessCtlEncoder setStageInRegionWithIndirectBuffer: xfbCapArgsBuff->_mtlBuffer
													 indirectBufferOffset: xfbCapArgsBuff->_offset];
					[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: xfbCapArgsBuff->_mtlBuffer
														 indirectBufferOffset: xfbCapArgsBuff->_offset + 6 * sizeof(uint32_t)
														threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				} else if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(xfbCaptureVerts, _instanceCount, 1)
					             threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(xfbCaptureVerts, vtxState.threadExecutionWidth), _instanceCount, 1)
                                      threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				}
                if (pipeline->isGeometryPipeline()) {
                    if (gsRestart) {
                        // Restart-cut strip/fan input: segmented scan over the cut windows +
                        // indirect gather to list order; the mesh dispatch then consumes the
                        // GPU-written params/args (the primitive count is data-dependent).
                        if (!mvkEncodeGSRestartScanGather(cmdEncoder, mtlTessCtlEncoder, pipeline, gsPrimCount, gsGatherMode,
                                                          _indexCount, gsMeshRowVerts, _instanceCount, gsValidBuff,
                                                          vtxOutBuff, gsMeshParamsBuff, gsDispatchArgsBuff,
                                                          gsListBuff, gsPrimSrcBuff)) { return; }
                        if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
                            if (!cmdEncoder->encodeXfbGSIndirectBuildParams(mtlTessCtlEncoder, pipeline,
                                                                            gsMeshParamsBuff->_mtlBuffer, gsMeshParamsBuff->_offset,
                                                                            gsDispatchArgsBuff->_mtlBuffer, gsDispatchArgsBuff->_offset,
                                                                            gsRestartXfbDynState.dynScanParamsBuff,
                                                                            gsRestartXfbDynState.dynCompactParamsBuff,
                                                                            gsRestartXfbDynState.threadCount)) {
                                cmdEncoder->restartInternalMetalRenderPass();
                                return;
                            }
                        }
                    } else if (gsGatherMode != kMVKGSGatherNone) {
                        // Strip/fan input: expand the captured records to list order before
                        // the mesh stage consumes them.
                        vtxOutBuff = mvkEncodeGSGatherStripToList(cmdEncoder, mtlTessCtlEncoder, pipeline, vtxOutBuff, gsPrimCount, gsGatherMode, gsMeshRowVerts, _instanceCount, gsListBuff);
                        if ( !vtxOutBuff ) { return; }	// Abort: gather pipeline or buffer unavailable.
                        gsMeshRowVerts = gsPrimCount * pipeline->getGSInputVertsPerPrim();
                    }
                    // The feeder ran on a compute encoder, which ended the render pass; unlike
                    // tessellation there is no further compute stage, so restart it here for
                    // the mesh-stage draw.
                    cmdEncoder->restartInternalMetalRenderPass();
                }
                if (pipeline->isXfbPipeline()) {
                    // The capture pass ran on a compute encoder, which ended the render pass. Restart
                    // it: under rasterizerDiscardEnable (tier A) so the enclosing render pass stays
                    // live for whatever the app encodes next, and when the pipeline also rasterizes
                    // (tier B) so the rasterization stage that follows draws into it.
                    cmdEncoder->restartInternalMetalRenderPass();
                }
                break;
			}
            case kMVKGraphicsStageTessControl: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsTessCtlOutputBuffer()) {
                    tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                          offset: tcOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsTessCtlPatchOutputBuffer()) {
                    tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                          offset: tcPatchOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::PatchOutput]];
                }
                tcLevelBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);
                [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                      offset: tcLevelBuff->_offset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::TessLevel]];
                cmdEncoder->setComputeBytes(mtlTessCtlEncoder,
                                            &tessParams,
                                            sizeof(tessParams),
                                            pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::IndirectParams]);
                if (pipeline->needsVertexOutputBuffer()) {
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                }
				// The vertex shader produced output in the correct order, so there's no need to use
				// an index buffer here.
				NSUInteger sgSize = pipeline->getTessControlStageState(useLowered).threadExecutionWidth;
				NSUInteger wgSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
				while (wgSize > dvcLimits.maxComputeWorkGroupSize[0]) {
					sgSize >>= 1;
					wgSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
				}
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(tessParams.patchCount * outControlPointCount, 1, 1)
								 threadsPerThreadgroup: MTLSizeMake(wgSize, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(tessParams.patchCount * outControlPointCount, wgSize), 1, 1)
									  threadsPerThreadgroup: MTLSizeMake(wgSize, 1, 1)];
				}
                // Running this stage prematurely ended the render pass, so we have to start it up again.
                // TODO: On iOS, maybe we could use a tile shader to avoid this.
                cmdEncoder->restartInternalMetalRenderPass();
                break;
			}
            case kMVKGraphicsStageRasterization:
                if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
                if (pipeline->isGeometryPipeline()) {
                    // The feeder wrote records in index-buffer position order (list-expanded by
                    // the gather pass for strips/fans), so the mesh stage consumes them directly;
                    // no index buffer is needed here.
                    mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline, vtxOutBuff, gsPrimCount, xfbAccountRecs, _instanceCount, gsMeshRowVerts, xfbGSCaptureActive, gsMeshParamsBuff, gsDispatchArgsBuff,
                                                 0, 0, 0, gsRestartXfbDynState.preAllocated ? &gsRestartXfbDynState : nullptr);
                } else if (pipeline->isTessellationPipeline()) {
                    if (pipeline->needsTessCtlOutputBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcOutBuff->_mtlBuffer
                                                                offset: tcOutBuff->_offset
                                                               atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalInputBufferBinding)];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcPatchOutBuff->_mtlBuffer
                                                                offset: tcPatchOutBuff->_offset
                                                               atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalPatchInputBufferBinding)];
                    }
                    [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcLevelBuff->_mtlBuffer
                                                            offset: tcLevelBuff->_offset
                                                           atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalLevelBufferBinding)];
                    [cmdEncoder->_mtlRenderEncoder setTessellationFactorBuffer: tcLevelBuff->_mtlBuffer
                                                                        offset: tcLevelBuff->_offset
                                                                instanceStride: 0];
                    // The tessellation control shader produced output in the correct order, so there's no need to use
                    // an index buffer here.
                    [cmdEncoder->_mtlRenderEncoder drawPatches: outControlPointCount
                                                    patchStart: 0
                                                    patchCount: tessParams.patchCount
                                              patchIndexBuffer: nil
                                        patchIndexBufferOffset: 0
                                                 instanceCount: 1
                                                  baseInstance: 0];
                } else {
                    MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
                    uint32_t viewCount = subpass->isMultiview() ? subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()) : 1;
                    uint32_t instanceCount = _instanceCount * viewCount;
                    cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
                    if (pipeline->needsDrawIdBuffer()) {
                        [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                offset: tempDrawIDBuff->_offset
                                                               atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                    }
                    if (mtlFeats.baseVertexInstanceDrawing) {
                        [cmdEncoder->_mtlRenderEncoder drawIndexedPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                                  indexCount: _indexCount
                                                                   indexType: (MTLIndexType)ibb.mtlIndexType
                                                                 indexBuffer: ibb.mtlBuffer
                                                           indexBufferOffset: idxBuffOffset
                                                               instanceCount: instanceCount
                                                                  baseVertex: _vertexOffset
                                                                baseInstance: _firstInstance];
                    } else {
                        [cmdEncoder->_mtlRenderEncoder drawIndexedPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                                  indexCount: _indexCount
                                                                   indexType: (MTLIndexType)ibb.mtlIndexType
                                                                 indexBuffer: ibb.mtlBuffer
                                                           indexBufferOffset: idxBuffOffset
                                                               instanceCount: instanceCount];
                    }
                }
                break;
        }
    }
}


// A zero-divisor vertex binding is emulated by offsetting the bound vertex buffer by firstInstance,
// but for an indirect draw firstInstance lives in the indirect COMMAND, not in the encoder state.
// Read it back CPU-side from whichever buffer we hold that is host-visible: normally the app's own
// indirect buffer, and on the *IndirectCount paths the app buffer behind the GPU-compacted temp
// (that temp is MTLStorageModePrivate, so `contents` is nil and the fallback is the correct choice
// — the compaction is identity-mapped, so block i still describes draw i). Returns
// fallbackFirstInstance when nothing readable covers this draw.
//
// ⚠ BOUNDS-CHECKED, and that is DEFENSIVE rather than load-bearing — this comment asserted the
// opposite previously and rested it on a VUID that does not exist . A CONFORMING app
// must size the indirect VkBuffer for the FULL maxDrawCount footprint:
// VUID-vkCmdDrawIndirectCount-maxDrawCount-03111 requires
//     stride x (maxDrawCount - 1) + offset + sizeof(VkDrawIndirectCommand) <= the size of buffer
// (indexed twin VUID-vkCmdDrawIndexedIndirectCount-maxDrawCount-03143), so the tail indices do NOT
// legitimately address past the allocation and a conforming app can never trip this guard.
// ⚠ VUID-vkCmdDrawIndirectCount-countBuffer-03121, cited here for the opposite claim, IS NOT IN
// validusage.json 1.4.350: 0 hits as an id and 0 for the bare string 03121. The real countBuffer
// family is 02714 / 02715 / 02717 / -parameter, and 02717 is a maxDrawIndirectCount LIMIT rule,
// not an extent rule. What the check actually buys is hardening against a NON-conforming app:
// with maxDrawCount at the 2^20 budget cap an out-of-VkBuffer read would be a multi-MB overread of
// the host address space. Those tail draws are no-ops anyway (the compacted temp zeroes their
// instanceCount), so the fallback is never observable.
//
// The bound is the caller-supplied END OF THE APP'S VkBuffer RANGE, not [buff length]: a VkBuffer is
// routinely suballocated out of a much larger heap MTLBuffer, so [buff length] would admit reads of
// unrelated buffers sharing the heap — which is the whole reason to narrow it, and it needs no VU.
// ⚠ Both VUIDs cited here for that previously were wrong :
// VUID-vkCmdDrawIndirect-firstInstance-00501 does not exist at all — the real 00501 is
// VUID-VkDrawIndirectCommand-firstInstance-00501, a rule about the drawIndirectFirstInstance
// FEATURE and not about buffer extents — and -03153 is absent from the file entirely. The extent
// rules are 03111 / 03143 above. [buff length] is still applied as a hard backstop.
//
// ⚠ Encode-time read: a GPU-filled indirect buffer is not yet written when this runs. MoltenVK
// encodes at submit, so host writes are visible and that is the case the divisor tests exercise;
// a buffer filled by an earlier GPU command in the same submission falls back, as it must.
//
// ⚠⚠ "FALLS BACK" IS mvkIndirectCmdHostReadable's JOB, AND [buff contents] CANNOT DO IT.
// On Apple Silicon GPUs, an MTLStorageModePrivate buffer returns a NON-NULL pointer from -contents, so
// the `![buff contents]` test this function used to make never fired for the one buffer class
// it was written for. Every temp reaching mtlIndBuff — encodeClampIndirectDrawCount's compacted
// buffer, the multiview/tess/GS convert temps — is private AND written by a kernel encoded into
// the same command buffer, so trusting contents made the encode-time read return the POOLED
// REGION'S STALE BYTES (a recycled temp's previous tenancy; zeros on a cold pool) instead of the
// app buffer's real command. Consequence before the fix: a divisor-0 binding on an
// *IndirectCount draw offset its vertex buffer by a firstInstance that came from whatever the
// pool last held. The storage mode is the property that actually answers "may the CPU read
// this", so that is what is tested.
static inline bool mvkIndirectCmdHostReadable(id<MTLBuffer> buff) {
	return buff && [buff storageMode] != MTLStorageModePrivate && [buff contents];
}

static uint32_t mvkIndirectCmdFirstInstance(id<MTLBuffer> mtlIndBuff, VkDeviceSize mtlOfst, uint32_t mtlStride,
										   id<MTLBuffer> appIndBuff, VkDeviceSize appOfst, uint32_t appStride,
										   VkDeviceSize appBuffEnd,
										   uint32_t drawIdx, size_t cmdSize, size_t firstInstanceOfst,
										   uint32_t fallbackFirstInstance) {
	id<MTLBuffer> buff = mtlIndBuff;
	VkDeviceSize ofst = mtlOfst;
	uint32_t stride = mtlStride;
	VkDeviceSize limit = 0;		// 0 == no range known beyond [buff length]
	// When the Metal indirect buffer IS the app's own (a plain vkCmdDrawIndirect), the VkBuffer
	// range is the contract here too; it used to be applied on the fallback branch only, so this read
	// was bounded by [buff length] and a suballocated neighbour's bytes were readable. this diagnostic knob
	// restores the [buff length]-only bound on both branches.
	if (mtlIndBuff == appIndBuff && !mvkCmdDrawTestNoIndirectRangeLimit()) { limit = appBuffEnd; }
	if ( !mvkIndirectCmdHostReadable(buff) ) {
		buff = appIndBuff; ofst = appOfst; stride = appStride;
		limit = mvkCmdDrawTestNoIndirectRangeLimit() ? 0 : appBuffEnd;	// indirect-range check: 0 restores the [buff length]-only bound
	}
	if ( !mvkIndirectCmdHostReadable(buff) ) { return fallbackFirstInstance; }

	// [buff length] is the hard backstop; the VkBuffer range (when known) is the real contract.
	VkDeviceSize end = [buff length];
	if (limit && limit < end) { end = limit; }

	VkDeviceSize cmdOfst = ofst + (VkDeviceSize)drawIdx * stride;
	// Subtracting form, as at MVKPipelineLayout::boundsCheckBindOp and getShaderGroupHandles: this
	// guard is the only thing between an application-supplied offset/stride pair and the raw
	// `[buff contents] + cmdOfst` read below, so it must be total. 64-bit operands make the wrap
	// far harder to reach than the uint32_t cases, which is why this is hardening rather than a
	// live-bug fix — but a guard that protects a raw pointer read is not the place for "hard".
	if (cmdOfst > end || cmdSize > end - cmdOfst) { return fallbackFirstInstance; }
	return *(const uint32_t*)((const char*)[buff contents] + cmdOfst + firstInstanceOfst);
}

#pragma mark -
#pragma mark MVKCmdDrawIndirect

VkResult MVKCmdDrawIndirect::setContent(MVKCommandBuffer* cmdBuff,
										VkBuffer buffer,
										VkDeviceSize offset,
										uint32_t drawCount,
										uint32_t stride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased());
	_mtlIndirectBuffer = mvkBuffer->getMTLBuffer();
	_mtlIndirectBufferOffset = mvkBuffer->getMTLBufferOffset() + offset;
	_mtlIndirectBufferStride = stride;
	_appIndirectBuffer = _mtlIndirectBuffer;
	_appIndirectBufferOffset = _mtlIndirectBufferOffset;
	_appIndirectBufferEnd = mvkBuffer->getMTLBufferOffset() + mvkBuffer->getByteCount();
	_appIndirectStride = _mtlIndirectBufferStride;
	_drawCount = drawCount;

    // Validate
	auto& mtlFeats = cmdBuff->getMetalFeatures();
    if ( !mtlFeats.indirectDrawing ) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndirect(): The current device does not support indirect drawing.");
    }
	if (cmdBuff->_lastTessellationPipeline && !mtlFeats.indirectTessellationDrawing) {
		return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndirect(): The current device does not support indirect tessellated drawing.");
	}

	if (drawCount > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

// Populates and encodes a MVKCmdDrawIndexedIndirect command, after populating indexed indirect buffers.
void MVKCmdDrawIndirect::encodeIndexedIndirect(MVKCommandEncoder* cmdEncoder) {

	// Create an indexed indirect buffer to be populated from the non-indexed indirect buffer.
	uint32_t indirectIdxBuffStride = sizeof(MTLDrawIndexedPrimitivesIndirectArguments);
	auto* indirectIdxBuff = cmdEncoder->getTempMTLBuffer(indirectIdxBuffStride * _drawCount, true);

	// Create an index buffer to be populated with synthetic indexes.
	MTLIndexType mtlIdxType = MTLIndexTypeUInt32;
	auto* vtxIdxBuff = cmdEncoder->getTempMTLBuffer(mvkMTLIndexTypeSizeInBytes(mtlIdxType) * kMVKMaxDrawIndirectVertexCount, true);
	MVKIndexMTLBufferBinding ibb;
	ibb.mtlIndexType = mtlIdxType;
	ibb.mtlBuffer = vtxIdxBuff->_mtlBuffer;
	ibb.offset = vtxIdxBuff->_offset;
	ibb.size = vtxIdxBuff->_length;

	// Schedule a compute action to populate indexed buffers from non-indexed buffers.
	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectPopulateIndexesMTLComputePipelineState();
	state.bindPipeline(mtlConvertEncoder, mtlConvertState);
	state.bindBuffer(mtlConvertEncoder, _mtlIndirectBuffer,          _mtlIndirectBufferOffset, 0);
	state.bindBuffer(mtlConvertEncoder, indirectIdxBuff->_mtlBuffer, indirectIdxBuff->_offset, 1);
	state.bindStructBytes(mtlConvertEncoder, &_mtlIndirectBufferStride, 2);
	state.bindStructBytes(mtlConvertEncoder, &_drawCount,               3);
	state.bindBuffer(mtlConvertEncoder, ibb.mtlBuffer, ibb.offset, 4);
	uint32_t maxOutIdxs = kMVKMaxDrawIndirectVertexCount;
	state.bindStructBytes(mtlConvertEncoder, &maxOutIdxs,               5);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
					 threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
	} else {
		[mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
						  threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
	}
	// Switch back to rendering now.
	cmdEncoder->restartInternalMetalRenderPass();

	MVKCmdDrawIndexedIndirect diiCmd;
	diiCmd.setContent(cmdEncoder->_cmdBuffer,
					  indirectIdxBuff->_mtlBuffer,
					  indirectIdxBuff->_offset,
					  _drawCount,
					  indirectIdxBuffStride,
					  0);
	diiCmd.encode(cmdEncoder, ibb);
}

void MVKCmdDrawIndirect::encodeLoop(MVKCommandEncoder* cmdEncoder) {

	MVKSamplerLoweringSlot useLowered = cmdEncoder->drawSamplerLoweringSlot();

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	if ( !pipeline ) { return; }
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Emulated geometry shader: an indirect emulated geometry-shader draw. The vertex/instance counts are
	// GPU-side, so a convert kernel (cmdDrawIndirectGSConvertBuffers) computes everything the
	// direct path derives on the CPU — feeder dispatch + stage-in region, strip/fan gather
	// dispatch + params, mesh dispatch args, and the mesh params UBO — into per-draw GPU
	// buffers, with counts clamped to the worst-case temp-buffer budget (never garbage).
	MVKGSGatherMode gsGatherMode = kMVKGSGatherNone;
	bool gsRestartUnused = false;
	uint32_t gsPrimCountUnused = 0;
	bool xfbGSCaptureActive = false;
	if (pipeline->isGeometryPipeline()) {
		// Class validation only — the counts (and the derived primCount) are GPU-side.
		if (!mvkValidateGSDraw(cmdEncoder, 1, 0, false, "vkCmdDrawIndirect", gsGatherMode, gsPrimCountUnused, gsRestartUnused)) { return; }
		if (pipeline->isGSXfbPipeline() &&
			!mvkValidateGSXfbIndirectDraw(cmdEncoder, pipeline, "vkCmdDrawIndirect", xfbGSCaptureActive)) { return; }
	}
	// Transform feedback: a capturing indirect draw on a plain (non-GS/non-tess) xfb pipeline — the dEQP
	// backward_dependency_indirect shape (a DrawIndirectCount FIRST draw inside the window). The
	// per-draw counts exist only GPU-side, so a per-draw build kernel (cmdXfbIndirectBuildParams)
	// derives each draw's capture dispatch args and byte accounting from its argument block; the
	// vertex (capture) stage below dispatches from them. Everything else keeps the structured
	// reject: GS xfb was rejected above, a tess pipeline has no capture stage wired at all (the
	// tess+xfb gap), and a capture-INACTIVE draw has no bound window to write into (the direct
	// path's semantics). Validate BEFORE any encoding so a reject never leaves partial work.
	if ( !_xfbCaptureEncoded && !mvkValidateTeseXfbDraw(cmdEncoder, pipeline, "vkCmdDrawIndirect") ) { return; }
	bool xfbCapture = false;
	if ( !_xfbCaptureEncoded && pipeline->isXfbPipeline() &&
		 !pipeline->isGeometryPipeline() && !pipeline->isTessellationPipeline() &&
		 cmdEncoder->getXfbState().isActive) {
		MVKGSGatherMode xfbGatherMode = kMVKGSGatherNone;
		if ( !mvkValidateXfbDraw(cmdEncoder, pipeline, false, "vkCmdDrawIndirect", xfbGatherMode) ) { return; }
		if (xfbGatherMode != kMVKGSGatherNone) {
			// The strip/fan primitive-order expansion sizes its index stream from a CPU-known
			// vertex count; this draw's counts are GPU-side. Structured reject, never garbage.
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndirect(): strip and fan topologies are not supported with transform feedback (the primitive-order expansion needs a CPU-known vertex count).");
			return;
		}
		if ( !cmdEncoder->promoteXfbCountersToGPU() ) { return; }
		xfbCapture = true;
	}
	if ( !xfbCapture && !_xfbCaptureEncoded && !mvkValidateXfbIndirectDraw(cmdEncoder, pipeline, "vkCmdDrawIndirect") ) { return; }

	if (_drawCount == 0) { return; }

	// Metal doesn't support triangle fans or adjacency topologies natively on raster pipelines,
	// so encode them as indexed indirect primitives instead — except on the geometry path.
	VkPrimitiveTopology vkTopology = cmdEncoder->getVkGraphics().getVkPrimitiveTopology();
	if ((vkTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || mvkGetAdjacencyMode(vkTopology) != 0) &&
		!pipeline->isGeometryPipeline()) {
		encodeIndexedIndirect(cmdEncoder);
		return;
	}

    cmdEncoder->_isIndexedDraw = false;

    bool needsInstanceAdjustment = cmdEncoder->getSubpass()->isMultiview() &&
                                   cmdEncoder->getPhysicalDevice()->canUseInstancingForMultiview();
    // The indirect calls for dispatchThreadgroups:... and drawPatches:... have different formats.
    // We have to convert from the drawPrimitives:... format to them.
    // While we're at it, we can create the temporary output buffers once and reuse them
    // for each draw.
    const MVKMTLBufferAllocation* tempIndirectBuff = nullptr;
	const MVKMTLBufferAllocation* tcParamsBuff = nullptr;
    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcPatchOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcLevelBuff = nullptr;
    const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
    uint32_t patchCount = 0, vertexCount = 0;
    uint32_t inControlPointCount = 0, outControlPointCount = 0;
	VkDeviceSize paramsIncr = 0;

    id<MTLBuffer> mtlIndBuff = _mtlIndirectBuffer;
    VkDeviceSize mtlIndBuffOfst = _mtlIndirectBufferOffset;
    VkDeviceSize mtlParmBuffOfst = 0;
    NSUInteger vtxThreadExecWidth = 0;
    NSUInteger tcWorkgroupSize = 0;

    if (pipeline->isTessellationPipeline()) {
        // We can't read the indirect buffer CPU-side, since it may change between
        // encoding and execution. So we don't know how big to make the buffers.
        // We must assume an arbitrarily large number of vertices may be submitted.
        // But not too many, or we'll exhaust available VRAM.
        inControlPointCount = cmdEncoder->getVkGraphics().getPatchControlPoints();
        outControlPointCount = pipeline->getOutputControlPointCount();
        vertexCount = kMVKMaxDrawIndirectVertexCount;
        patchCount = mvkCeilingDivide(vertexCount, inControlPointCount);
        VkDeviceSize indirectSize = (2 * sizeof(MTLDispatchThreadgroupsIndirectArguments) + sizeof(MTLDrawPatchIndirectArguments) + sizeof(MTLStageInRegionIndirectArguments)) * _drawCount;
		paramsIncr = std::max((size_t)dvcLimits.minUniformBufferOffsetAlignment, sizeof(uint32_t) * 2);
		VkDeviceSize paramsSize = paramsIncr * _drawCount;
        tempIndirectBuff = cmdEncoder->getTempMTLBuffer(indirectSize, true);
        mtlIndBuff = tempIndirectBuff->_mtlBuffer;
        mtlIndBuffOfst = tempIndirectBuff->_offset;
		tcParamsBuff = cmdEncoder->getTempMTLBuffer(paramsSize, true);
        mtlParmBuffOfst = tcParamsBuff->_offset;
        if (pipeline->needsVertexOutputBuffer()) {
            vtxOutBuff = cmdEncoder->getTempMTLBuffer(vertexCount * 4 * dvcLimits.maxVertexOutputComponents, true);
        }
        if (pipeline->needsTessCtlOutputBuffer()) {
            tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
        }
        if (pipeline->needsTessCtlPatchOutputBuffer()) {
            tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
        }
        tcLevelBuff = cmdEncoder->getTempMTLBuffer(patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);

        id<MTLComputePipelineState> tessVtxState = pipeline->getTessVertexStageState(useLowered);
        if (!tessVtxState || tessVtxState.threadExecutionWidth == 0) {
            cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the tessellation vertex compute pipeline for an indirect draw.");
            return;
        }
        vtxThreadExecWidth = tessVtxState.threadExecutionWidth;
        NSUInteger sgSize = pipeline->getTessControlStageState(useLowered).threadExecutionWidth;
        tcWorkgroupSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
        while (tcWorkgroupSize > dvcLimits.maxComputeWorkGroupSize[0]) {
            sgSize >>= 1;
            tcWorkgroupSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
        }
    } else if (needsInstanceAdjustment) {
        // In this case, we need to adjust the instance count for the views being drawn.
        VkDeviceSize indirectSize = sizeof(MTLDrawPrimitivesIndirectArguments) * _drawCount;
        tempIndirectBuff = cmdEncoder->getTempMTLBuffer(indirectSize, true);
        mtlIndBuff = tempIndirectBuff->_mtlBuffer;
        mtlIndBuffOfst = tempIndirectBuff->_offset;
    }

	// Right-sized reusable temp buffers for an indirect geometry-shader draw :
	// platform-tiered arena (64/256 MiB macOS, 16/64 MiB mobile) cached on MVKCommandEncoder,
	// with graceful OOM step-down and MVK_GS_TEST_CLAMP_128K_INDIRECT diagnostic override.
	const MVKMTLBufferAllocation* gsParamsBuff = nullptr;
	const MVKMTLBufferAllocation* gsGatherParamsBuff = nullptr;
	const MVKMTLBufferAllocation* gsListBuff = nullptr;
	VkDeviceSize gsParamsIncr = 0;
	MVKGSIndirectArena gsArena;
	MVKGSZeroDivisorGatherState gsZeroDivState;
	MVKGSXfbDynDrawState gsXfbDynState;
	id<MTLComputePipelineState> gsGatherCPS = nil;
	if (pipeline->isGeometryPipeline()) {
		if (gsGatherMode != kMVKGSGatherNone) {
			gsGatherCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawGSGatherStripToListMTLComputePipelineState();
			if ( !gsGatherCPS ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the strip/fan gather compute pipeline for an emulated geometry-shader draw.");
				return;
			}
		}
		tempIndirectBuff = cmdEncoder->getTempMTLBuffer(sizeof(MVKGSIndirectArgs) * _drawCount, true);
		// Mesh + gather params in SEPARATE per-draw-strided buffers: every setBuffer bind stays
		// on the constant-buffer offset alignment (a combined struct would bind the gather block
		// at +8 — tolerated by Apple-family GPUs, a contract violation everywhere else).
		gsParamsIncr = std::max<VkDeviceSize>(dvcLimits.minUniformBufferOffsetAlignment, 16);
		gsParamsBuff = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);
		if (gsGatherMode != kMVKGSGatherNone) {
			gsGatherParamsBuff = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);
		}
		if (!mvkAcquireGSIndirectArena(cmdEncoder, pipeline, gsGatherMode != kMVKGSGatherNone, false,
									   nullptr, xfbGSCaptureActive, gsArena)) { return; }
		vtxOutBuff = gsArena.vtxOutBuff;
		gsListBuff = gsArena.gsListBuff;
		if (!mvkPrepareGSZeroDivisorGather(cmdEncoder, pipeline, _drawCount, gsZeroDivState)) { return; }
		if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
			if (!mvkPreflightXfbGSIndirectBuildCPS(cmdEncoder)) { return; }
		}
		if (pipeline->isGSXfbPipeline() && pipeline->isGSXfbDynamic()) {
			uint32_t maxDynThreads = gsArena.capRecords * std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
			if (!mvkPrepareGSXfbDynDrawState(cmdEncoder, pipeline, maxDynThreads, xfbGSCaptureActive,
											 /*gpuThreadCount=*/true, gsXfbDynState)) { return; }
		}
		// Validate all GS temp buffers up front before dereferencing _mtlBuffer or entering compute.
		if (!mvkValidWritableTempAlloc(tempIndirectBuff) || !mvkValidWritableTempAlloc(gsParamsBuff) ||
			(gsGatherMode != kMVKGSGatherNone && !mvkValidWritableTempAlloc(gsGatherParamsBuff))) {
			return;
		}
		mtlIndBuff = tempIndirectBuff->_mtlBuffer;
		mtlIndBuffOfst = tempIndirectBuff->_offset;
	}

	// Transform feedback: capture budget + shared capture-output buffer for a capturing plain-path
	// indirect draw (the ByteCount budget policy: records that could ever land in the bound
	// windows — a window bounds what the whole-vertex guard stores, so clamping the DISPATCH to
	// it is unobservable — capped by the worst-case temp-buffer policy the other indirect paths
	// use). The build kernel clamps each draw's vertex x instance product to this budget.
	uint32_t xfbBudgetRecs = 0;
	uint32_t xfbStrides[kMVKMaxTransformFeedbackBuffers] = {};
	uint32_t xfbQueryVertsPerPrim = 0;
	if (xfbCapture) {
		auto& xfbState = cmdEncoder->getXfbState();
		uint32_t vtxOutRecordBytes = 4 * dvcLimits.maxVertexOutputComponents;
		xfbBudgetRecs = std::min(kMVKMaxDrawIndirectVertexCount, (uint32_t)((64u * MEBI) / std::max(vtxOutRecordBytes, 1u)));
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			xfbStrides[xfbBuff] = pipeline->getXfbStride(xfbBuff);
			if ( !xfbStrides[xfbBuff] ) { continue; }
			xfbBudgetRecs = uint32_t(std::min<VkDeviceSize>(xfbBudgetRecs, mvkXfbCapacity(xfbState.buffers[xfbBuff], xfbStrides[xfbBuff]) / xfbStrides[xfbBuff]));
		}
		if (xfbState.queryResultsBuffer != nil) {
			xfbQueryVertsPerPrim = mvkXfbVertsPerPrimitive(cmdEncoder->getVkGraphics().getVkPrimitiveTopology());
		}
		if (pipeline->needsVertexOutputBuffer()) {
			// One buffer for every draw's capture dispatch: draw i+1's build kernel is ordered
			// after draw i's capture dispatch (successive compute encoders), so reuse is safe.
			vtxOutBuff = cmdEncoder->getTempMTLBuffer(size_t(xfbBudgetRecs) * vtxOutRecordBytes, true);
			if ( !vtxOutBuff ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the vertex output buffer for a transform-feedback indirect draw.");
				return;
			}
		}
	}

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));
        if (!tempDrawIDBuff || !tempDrawIDBuff->_mtlBuffer ||
            (pipeline->isGeometryPipeline() && !mvkValidWritableTempAlloc(tempDrawIDBuff))) { return; }

        auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
        for (uint32_t i = 0; i < _drawCount; i++) {
            drawIDs[i] = i;
        }
    }

    if ( !pipeline->isTessellationPipeline() && !pipeline->isGeometryPipeline() && !xfbCapture && needsInstanceAdjustment ) {
        // For multiview on plain raster, adjust the instance count once BEFORE finalizing draw
        // state, then switch back to rendering for the entire loop.
        cmdEncoder->encodeStoreActions(true);
        id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
        id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectConvertBuffersMTLComputePipelineState(false);
        uint32_t viewCount = cmdEncoder->getSubpass()->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex());
        MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
        state.bindPipeline(mtlConvertEncoder, mtlConvertState);
        state.bindBuffer(mtlConvertEncoder, _mtlIndirectBuffer,           _mtlIndirectBufferOffset,  0);
        state.bindBuffer(mtlConvertEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
        state.bindStructBytes(mtlConvertEncoder, &_mtlIndirectBufferStride, 2);
        state.bindStructBytes(mtlConvertEncoder, &_drawCount,               3);
        state.bindStructBytes(mtlConvertEncoder, &viewCount,                4);
        if (mtlFeats.nonUniformThreadgroups) {
            [mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
                         threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
        } else {
            [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
                              threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
        }
        cmdEncoder->restartInternalMetalRenderPass();
        if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
    }

    const bool isPlainSingleStageRaster = !pipeline->isTessellationPipeline() &&
                                          !pipeline->isGeometryPipeline() &&
                                          !xfbCapture &&
                                          stages.size() == 1 &&
                                          stages[0] == kMVKGraphicsStageRasterization;
    const bool hoistFinalizeState = isPlainSingleStageRaster && !mvkIndirectTestFinalizePerIter();
    if (hoistFinalizeState) {
        cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);
        if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
        if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return; }
    }

    for (uint32_t drawIdx = 0; drawIdx < _drawCount; drawIdx++) {
        for (uint32_t s : stages) {
            auto stage = MVKGraphicsStage(s);
            // The ByteCount subclass already encoded the xfb capture (vertex) stage; the plain
            // vertex-stage code below would misread the raster draw args as tess-layout structs.
            if (stage == kMVKGraphicsStageVertex && _xfbCaptureEncoded) { continue; }
            if (stage == kMVKGraphicsStageVertex && xfbCapture) {
                // Per-draw capture: the build kernel reads THIS draw's argument block, performs the
                // draw's params/counter bookkeeping, and writes the capture dispatch's indirect
                // args; the capture dispatch then runs from them (the ByteCount pattern, once per
                // draw so the counters advance in draw order). The raster stage below draws the
                // same argument block.
                cmdEncoder->encodeStoreActions(true);
                auto* capArgsBuff = cmdEncoder->getTempMTLBuffer(9 * sizeof(uint32_t), true);
                if ( !capArgsBuff ) {
                    cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the capture dispatch arguments for a transform-feedback indirect draw.");
                    return;
                }
                id<MTLComputePipelineState> vtxState = pipeline->getTessVertexStageState(useLowered);
                if (!vtxState || vtxState.threadExecutionWidth == 0) {
                    cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the vertex capture compute pipeline for a transform-feedback indirect draw.");
                    return;
                }
                id<MTLComputeCommandEncoder> mtlBuildEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if ( !cmdEncoder->encodeXfbIndirectBuildParams(mtlBuildEncoder, xfbStrides, xfbQueryVertsPerPrim,
                                                               _mtlIndirectBuffer, _mtlIndirectBufferOffset,
                                                               drawIdx * (_mtlIndirectBufferStride / (uint32_t)sizeof(uint32_t)),
                                                               xfbBudgetRecs, (uint32_t)vtxState.threadExecutionWidth,
                                                               capArgsBuff) ) { return; }

                cmdEncoder->finalizeDrawState(stage);
                if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
                id<MTLComputeCommandEncoder> mtlCapEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsVertexOutputBuffer()) {
                    [mtlCapEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                      offset: vtxOutBuff->_offset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsDrawIdBuffer()) {
                    [mtlCapEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                      offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                }
                mvkEncodeXfbCaptureBindings(cmdEncoder, mtlCapEncoder, pipeline, 0, 0);
                // The belt-and-braces max region, then the GPU-side one (the tess indirect pattern).
                [mtlCapEncoder setStageInRegion: MTLRegionMake2D(0, 0, xfbBudgetRecs, xfbBudgetRecs)];
                [mtlCapEncoder setStageInRegionWithIndirectBuffer: capArgsBuff->_mtlBuffer
                                             indirectBufferOffset: capArgsBuff->_offset];
                if (pipeline->getZeroDivisorVertexBindings().size() > 0) {
                    // The divisor-0 offset needs a CPU-known baseInstance: the same host peek the
                    // raster stage below uses (its documented staleness caveat included).
                    uint32_t xfbFirstInstance = mvkIndirectCmdFirstInstance(_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
                                                                            _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
                                                                            _appIndirectBufferEnd,
                                                                            drawIdx, sizeof(VkDrawIndirectCommand),
                                                                            offsetof(VkDrawIndirectCommand, firstInstance),
                                                                            _directCmdFirstInstance);
                    cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, xfbFirstInstance);
                }
                [mtlCapEncoder dispatchThreadgroupsWithIndirectBuffer: capArgsBuff->_mtlBuffer
                                                 indirectBufferOffset: capArgsBuff->_offset + 6 * sizeof(uint32_t)
                                                threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
                // The capture ran on a compute encoder, which ended the render pass; restart it for
                // the raster stage that follows.
                cmdEncoder->restartInternalMetalRenderPass();
                continue;
            }
            id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
            if (drawIdx == 0 && stage == kMVKGraphicsStageVertex && pipeline->isGeometryPipeline()) {
                // Convert the app's indirect arguments into the GS chain's per-draw dispatch
                // args + params. A compute encoder acquired before finalizeDrawState must flush
                // the render pass's store actions first, or a pending clear is DISCARDED.
                // NOTE for the multiview+GS future extension: this branch preempts the
                // needsInstanceAdjustment convert below, and cmdDrawIndirectGSConvertBuffers
                // does NOT apply the viewCount instance multiplier — unreachable today
                // (multiviewGeometryShader is not exposed), but multiview emulation must fold viewCount into
                // the GS convert kernel. Divisor-0 vertex bindings with a GPU-side
                // baseInstance are likewise unhandled — shared with the tess/plain indirect
                // paths (the direct GS path handles them CPU-side).
				cmdEncoder->encodeStoreActions(true);
				mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
				id<MTLComputePipelineState> gsConvertCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(false);
				if ( !gsConvertCPS ) {
					cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the indirect-draw convert compute pipeline for an emulated geometry-shader draw.");
					return;
				}
				id<MTLComputePipelineState> gsVtxState = pipeline->getTessVertexStageState(useLowered);
				if ( !gsVtxState || gsVtxState.threadExecutionWidth == 0 ) {
					cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the feeder compute pipeline for an emulated geometry-shader draw.");
					cmdEncoder->restartInternalMetalRenderPass();
					return;
				}
				uint32_t provLastBit = cmdEncoder->getVkGraphics().getProvokingVertexMode() ? 1u : 0u;
				MVKGSConvertParams gsConvertParams = {
					_mtlIndirectBufferStride,
					_drawCount,
					gsGatherMode,
					pipeline->getGSInputVertsPerPrim(),
					(uint32_t)gsVtxState.threadExecutionWidth,
					pipeline->getGSMeshThreadsPerThreadgroup(),
					gsGatherCPS ? (uint32_t)gsGatherCPS.threadExecutionWidth : 1u,
					pipeline->getGSInputRecordStride() / 16,
					gsArena.capRecords,
					gsArena.capIndices,
					std::clamp<uint32_t>(pipeline->getGSInvocations(), 1u, 255u),
					provLastBit,
				};
				mvkEncodeGSIndirectConvert(cmdEncoder, mtlTessCtlEncoder, gsConvertCPS,
										   _mtlIndirectBuffer, _mtlIndirectBufferOffset,
										   tempIndirectBuff, gsParamsBuff, gsGatherParamsBuff,
										   gsConvertParams, (uint32_t)gsParamsIncr, _drawCount);
				mvkEncodeGSZeroDivisorGather(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState,
											 _mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
											 (uint32_t)offsetof(VkDrawIndirectCommand, firstInstance), _drawCount);
            } else if (drawIdx == 0 && stage == kMVKGraphicsStageVertex && pipeline->isTessellationPipeline()) {
                // We need the indirect buffers now. This must be done before finalizing
                // draw state, or the pipeline will get overridden. This is a good time
                // to do it, since it will require switching to compute anyway. Do it all
                // at once to get it over with.
				cmdEncoder->encodeStoreActions(true);
				mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
				id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(false);
				MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
				state.bindPipeline(mtlTessCtlEncoder, mtlConvertState);
				state.bindBuffer(mtlTessCtlEncoder, _mtlIndirectBuffer,           _mtlIndirectBufferOffset,  0);
				state.bindBuffer(mtlTessCtlEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
				state.bindBuffer(mtlTessCtlEncoder, tcParamsBuff->_mtlBuffer,     tcParamsBuff->_offset,     2);
				state.bindStructBytes(mtlTessCtlEncoder, &_mtlIndirectBufferStride, 3);
				state.bindStructBytes(mtlTessCtlEncoder, &inControlPointCount,      4);
				state.bindStructBytes(mtlTessCtlEncoder, &outControlPointCount,     5);
				state.bindStructBytes(mtlTessCtlEncoder, &_drawCount,               6);
				state.bindStructBytes(mtlTessCtlEncoder, &vtxThreadExecWidth,       7);
				state.bindStructBytes(mtlTessCtlEncoder, &tcWorkgroupSize,          8);
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
								 threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
									  threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
				}
            } else if (drawIdx == 0 && needsInstanceAdjustment && (pipeline->isTessellationPipeline() || pipeline->isGeometryPipeline() || xfbCapture)) {
                // Similarly, for multiview, we need to adjust the instance count now.
                // Unfortunately, this requires switching to compute.
                // TODO: Consider using tile shaders to avoid this cost.
				cmdEncoder->encodeStoreActions(true);
				id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
				id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectConvertBuffersMTLComputePipelineState(false);
				uint32_t viewCount = cmdEncoder->getSubpass()->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex());
				MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
				state.bindPipeline(mtlConvertEncoder, mtlConvertState);
				state.bindBuffer(mtlConvertEncoder, _mtlIndirectBuffer,           _mtlIndirectBufferOffset,  0);
				state.bindBuffer(mtlConvertEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
				state.bindStructBytes(mtlConvertEncoder, &_mtlIndirectBufferStride, 2);
				state.bindStructBytes(mtlConvertEncoder, &_drawCount,               3);
				state.bindStructBytes(mtlConvertEncoder, &viewCount,                4);
                if (mtlFeats.nonUniformThreadgroups) {
					[mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
					             threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
                } else {
                    [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
                                      threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
                }
                // Switch back to rendering now, since we don't have compute stages to run anyway.
                cmdEncoder->restartInternalMetalRenderPass();
            }

            if ( !hoistFinalizeState ) {
                cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

                if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }	// Abort if this pipeline stage could not be compiled.
            }

            switch (stage) {
                case kMVKGraphicsStageVertex:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                              offset: vtxOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsDrawIdBuffer()) {
                        cmdEncoder->getMtlCompute().bindBuffer(mtlTessCtlEncoder,
                                                               tempDrawIDBuff->_mtlBuffer,
                                                               tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t),
                                                               pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]);
                    }
                    if (pipeline->isGeometryPipeline()) {
						// The GS feeder's dispatch args + stage-in region come from the per-draw
						// GSIndirectArgs block the convert kernel wrote; the strip/fan gather
						// (dispatched from the same block) expands the capture to list order.
						NSUInteger gsArgsBase = tempIndirectBuff->_offset + drawIdx * sizeof(MVKGSIndirectArgs);
						id<MTLComputePipelineState> gsVtxState = pipeline->getTessVertexStageState(useLowered);
						if ( !gsVtxState || gsVtxState.threadExecutionWidth == 0 ) {
							cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the feeder compute pipeline for an emulated geometry-shader draw.");
							cmdEncoder->restartInternalMetalRenderPass();
							return;
						}
						mvkBindGSZeroDivisorGatherSlice(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState, drawIdx);
						// Output buffer already bound above; dispatch feeder using indirect args.
						mvkEncodeGSIndirectFeederDispatch(cmdEncoder, mtlTessCtlEncoder, pipeline, useLowered,
														  nullptr, nullptr, tempIndirectBuff,
														  gsArgsBase, gsArena.capRecords, gsVtxState.threadExecutionWidth);
						if (gsGatherMode != kMVKGSGatherNone) {
							mvkEncodeGSIndirectGatherDispatch(cmdEncoder, mtlTessCtlEncoder, gsGatherCPS,
															  vtxOutBuff, gsListBuff,
															  gsGatherParamsBuff, gsGatherParamsBuff->_offset + drawIdx * gsParamsIncr,
															  tempIndirectBuff, gsArgsBase);
						}
						if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
							if (!cmdEncoder->encodeXfbGSIndirectBuildParams(mtlTessCtlEncoder, pipeline,
																			gsParamsBuff->_mtlBuffer, gsParamsBuff->_offset + drawIdx * gsParamsIncr,
																			tempIndirectBuff->_mtlBuffer, gsArgsBase + offsetof(MVKGSIndirectArgs, mesh),
																			gsXfbDynState.dynScanParamsBuff, gsXfbDynState.dynCompactParamsBuff,
																			gsXfbDynState.threadCount)) {
								cmdEncoder->restartInternalMetalRenderPass();
								return;
							}
						}
						// No further compute stage: restart the render pass for the mesh draw.
						cmdEncoder->restartInternalMetalRenderPass();
						break;
                    }
					// We must assume we can read up to the maximum number of vertices.
					[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(0, 0, vertexCount, vertexCount)];
					[mtlTessCtlEncoder setStageInRegionWithIndirectBuffer: mtlIndBuff
						                             indirectBufferOffset: mtlIndBuffOfst];
					mtlIndBuffOfst += sizeof(MTLStageInRegionIndirectArguments);
					[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: mtlIndBuff
														 indirectBufferOffset: mtlIndBuffOfst
														threadsPerThreadgroup: MTLSizeMake(vtxThreadExecWidth, 1, 1)];
					mtlIndBuffOfst += sizeof(MTLDispatchThreadgroupsIndirectArguments);
                    break;
                case kMVKGraphicsStageTessControl:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsTessCtlOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                              offset: tcOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                              offset: tcPatchOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::PatchOutput]];
                    }
                    [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                          offset: tcLevelBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::TessLevel]];
					[mtlTessCtlEncoder setBuffer: tcParamsBuff->_mtlBuffer
										  offset: mtlParmBuffOfst
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::IndirectParams]];
					mtlParmBuffOfst += paramsIncr;
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                              offset: vtxOutBuff->_offset
                                             atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                    }
                    [mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: mtlIndBuff
                                                         indirectBufferOffset: mtlIndBuffOfst
                                                        threadsPerThreadgroup: MTLSizeMake(tcWorkgroupSize, 1, 1)];
                    mtlIndBuffOfst += sizeof(MTLDispatchThreadgroupsIndirectArguments);
                    // Running this stage prematurely ended the render pass, so we have to start it up again.
                    // TODO: On iOS, maybe we could use a tile shader to avoid this.
                    cmdEncoder->restartInternalMetalRenderPass();
                    break;
                case kMVKGraphicsStageRasterization:
                    if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
                    if (pipeline->isTessellationPipeline()) {
						if (mtlFeats.indirectTessellationDrawing) {
							if (pipeline->needsTessCtlOutputBuffer()) {
								[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcOutBuff->_mtlBuffer
																		offset: tcOutBuff->_offset
																	   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalInputBufferBinding)];
							}
							if (pipeline->needsTessCtlPatchOutputBuffer()) {
								[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcPatchOutBuff->_mtlBuffer
																		offset: tcPatchOutBuff->_offset
																	   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalPatchInputBufferBinding)];
							}
							[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcLevelBuff->_mtlBuffer
																	offset: tcLevelBuff->_offset
																   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalLevelBufferBinding)];
							[cmdEncoder->_mtlRenderEncoder setTessellationFactorBuffer: tcLevelBuff->_mtlBuffer
																				offset: tcLevelBuff->_offset
																		instanceStride: 0];
							[cmdEncoder->_mtlRenderEncoder drawPatches: outControlPointCount
													  patchIndexBuffer: nil
												patchIndexBufferOffset: 0
														indirectBuffer: mtlIndBuff
												  indirectBufferOffset: mtlIndBuffOfst];
						}

						mtlIndBuffOfst += sizeof(MTLDrawPatchIndirectArguments);
                    } else if (pipeline->isGeometryPipeline()) {
						// The mesh params UBO and draw threadgroups are the convert kernel's
						// per-draw GPU-written blocks (the same GPU-driven dispatch shape the
						// restart-aware gather uses).
						mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline,
													 (gsGatherMode != kMVKGSGatherNone) ? gsListBuff : vtxOutBuff,
													 0, 0, 0, 0, xfbGSCaptureActive,
													 gsParamsBuff, tempIndirectBuff,
													 drawIdx * gsParamsIncr,
													 drawIdx * sizeof(MVKGSIndirectArgs) + offsetof(MVKGSIndirectArgs, mesh),
													 drawIdx,
													 gsXfbDynState.preAllocated ? &gsXfbDynState : nullptr);
                    } else {
						uint32_t firstInstance = _directCmdFirstInstance;
						if (pipeline->getZeroDivisorVertexBindings().size() > 0) {
							firstInstance = mvkIndirectCmdFirstInstance(_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
																	   _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
																	   _appIndirectBufferEnd,
																	   drawIdx, sizeof(VkDrawIndirectCommand),
																	   offsetof(VkDrawIndirectCommand, firstInstance),
																	   _directCmdFirstInstance);
						}
						cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, firstInstance);
                        if (pipeline->needsDrawIdBuffer()) {
                            [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                    offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                                                   atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                        }
                        [cmdEncoder->_mtlRenderEncoder drawPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                       indirectBuffer: mtlIndBuff
                                                 indirectBufferOffset: mtlIndBuffOfst];
                        mtlIndBuffOfst += needsInstanceAdjustment ? sizeof(MTLDrawPrimitivesIndirectArguments) : _mtlIndirectBufferStride;
                    }
                    break;
            }
        }
    }
}


#pragma mark -
#pragma mark MVKCmdDrawIndexedIndirect

typedef struct MVKVertexAdjustments {
	uint8_t mtlIndexType = MTLIndexTypeUInt16;	// Enum must match enum in shader
	bool isMultiView = false;
	bool isTriangleFan = false;
	bool isPrimRestart = true;
	bool isUint8Index = false;
	bool isProvokingVertexLast = false;
	uint8_t adjacencyMode = 0;

	bool needsAdjustment() { return isMultiView || isTriangleFan || adjacencyMode != 0; }
} MVKVertexAdjustments;

VkResult MVKCmdDrawIndexedIndirect::setContent(MVKCommandBuffer* cmdBuff,
											   VkBuffer buffer,
											   VkDeviceSize offset,
											   uint32_t drawCount,
											   uint32_t stride) {
	auto* mvkBuff = (MVKBuffer*)buffer;
	VkResult rslt = setContent(cmdBuff,
							   mvkBuff->getMTLBuffer(),
							   mvkBuff->getMTLBufferOffset() + offset,
							   drawCount,
							   stride,
							   0);
	// Narrow the generic bound the delegate installed to the app VkBuffer's actual range.
	_appIndirectBufferEnd = mvkBuff->getMTLBufferOffset() + mvkBuff->getByteCount();
	_hasSparseAliasedBuffer = (mvkBuff && mvkBuff->isSparseAliased());
	if (rslt == VK_SUCCESS && drawCount > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return rslt;
}

VkResult MVKCmdDrawIndexedIndirect::setContent(MVKCommandBuffer* cmdBuff,
											   id<MTLBuffer> indirectMTLBuff,
											   VkDeviceSize indirectMTLBuffOffset,
											   uint32_t drawCount,
											   uint32_t stride,
											   uint32_t directCmdFirstInstance) {
	_hasSparseAliasedBuffer = false;
	_mtlIndirectBuffer = indirectMTLBuff;
	_mtlIndirectBufferOffset = indirectMTLBuffOffset;
	_mtlIndirectBufferStride = stride;
	_appIndirectBuffer = _mtlIndirectBuffer;
	_appIndirectBufferOffset = _mtlIndirectBufferOffset;
	// This overload also serves MoltenVK's own synthesized indirect buffers, which carry no VkBuffer;
	// the command's own drawCount x stride footprint is the tightest range that is always valid. The
	// VkBuffer overload narrows this to the real buffer range afterwards.
	_appIndirectBufferEnd = _mtlIndirectBufferOffset + (VkDeviceSize)stride * drawCount;
	_appIndirectStride = _mtlIndirectBufferStride;
	_drawCount = drawCount;
	_directCmdFirstInstance = directCmdFirstInstance;

	// Validate
	auto& mtlFeats = cmdBuff->getMetalFeatures();
	if ( !mtlFeats.indirectDrawing ) {
		return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndexedIndirect(): The current device does not support indirect drawing.");
	}
	if (cmdBuff->_lastTessellationPipeline && !mtlFeats.indirectTessellationDrawing) {
		return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndexedIndirect(): The current device does not support indirect tessellated drawing.");
	}

	return VK_SUCCESS;
}

// Emulated geometry shader: vkCmdDrawIndexedIndirect through the emulated geometry-shader chain. Mirror of the
// non-indexed indirect GS path (MVKCmdDrawIndirect::encode) with two differences: an index-copy
// pass applies the GPU-side firstIndex (Metal cannot offset a bound index buffer by a GPU value),
// and the indexed convert kernel drives the feeder stage-in origin from baseVertex. All dispatch
// quantities are GPU-computed from the app's indirect buffer and clamped to the worst-case temp
// budget (never garbage). Restart is a separate GPU sanitize/scan chain — a structured reject here.
void MVKCmdDrawIndexedIndirect::encodeGeometry(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibb) {
	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;
	MVKSamplerLoweringSlot useLowered = cmdEncoder->drawSamplerLoweringSlot();

	// Class validation only — the counts (and the derived primCount) are GPU-side. gsRestart is
	// CPU-known (per-pipeline) and selects the GPU sanitize/scan chain below.
	MVKGSGatherMode gsGatherMode = kMVKGSGatherNone;
	uint32_t gsPrimCountUnused = 0;
	bool gsRestart = false;
	if (!mvkValidateGSDraw(cmdEncoder, 1, 0, true, "vkCmdDrawIndexedIndirect", gsGatherMode, gsPrimCountUnused, gsRestart)) { return; }
	bool xfbGSCaptureActive = false;
	if (pipeline->isGSXfbPipeline() &&
		!mvkValidateGSXfbIndirectDraw(cmdEncoder, pipeline, "vkCmdDrawIndexedIndirect", xfbGSCaptureActive)) { return; }
	if (_drawCount == 0) { return; }	// No draws — nothing to encode (temp buffers below size on _drawCount).

	cmdEncoder->_isIndexedDraw = true;

	uint32_t stride = pipeline->getGSInputRecordStride();
	id<MTLComputePipelineState> vtxState = ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State(useLowered)
																				  : pipeline->getTessVertexStageIndex32State(useLowered);
	if ( !vtxState || vtxState.threadExecutionWidth == 0 ) {
		cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the feeder compute pipeline for an emulated geometry-shader indexed indirect draw.");
		return;
	}
	NSUInteger feederTEW = vtxState.threadExecutionWidth;

	if (gsRestart) { encodeGeometryRestart(cmdEncoder, ibb, (uint32_t)gsGatherMode); return; }

	// Right-sized reusable temp buffers : per-draw GSIndirectArgs blocks, mesh +
	// gather params in SEPARATE per-draw-strided buffers (constant-buffer offset alignment),
	// encoder-cached reusable feeder/gather/index-copy scratch, optional DrawId & zero-divisor
	// gather scratch, and optional dynamic GS-XFB scratch.
	id<MTLComputePipelineState> gsGatherCPS = nil;
	if (gsGatherMode != kMVKGSGatherNone) {
		gsGatherCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawGSGatherStripToListMTLComputePipelineState();
		if ( !gsGatherCPS ) {
			cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the strip/fan gather compute pipeline for an emulated geometry-shader draw.");
			return;
		}
	}
	auto* tempIndirectBuff = cmdEncoder->getTempMTLBuffer(sizeof(MVKGSIndirectArgs) * _drawCount, true);
	VkDeviceSize gsParamsIncr = std::max<VkDeviceSize>(dvcLimits.minUniformBufferOffsetAlignment, 16);
	auto* gsParamsBuff = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);
	const MVKMTLBufferAllocation* gsGatherParamsBuff = nullptr;
	if (gsGatherMode != kMVKGSGatherNone) {
		gsGatherParamsBuff = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);
	}
	MVKGSIndirectArena gsArena;
	if (!mvkAcquireGSIndirectArena(cmdEncoder, pipeline, gsGatherMode != kMVKGSGatherNone, false,
								   &ibb, xfbGSCaptureActive, gsArena)) { return; }
	const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
	if (pipeline->needsDrawIdBuffer()) {
		tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));
		if (!mvkValidWritableTempAlloc(tempDrawIDBuff)) { return; }
		auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
		for (uint32_t i = 0; i < _drawCount; i++) { drawIDs[i] = i; }
	}
	MVKGSZeroDivisorGatherState gsZeroDivState;
	if (!mvkPrepareGSZeroDivisorGather(cmdEncoder, pipeline, _drawCount, gsZeroDivState)) { return; }
	if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
		if (!mvkPreflightXfbGSIndirectBuildCPS(cmdEncoder)) { return; }
	}
	MVKGSXfbDynDrawState gsXfbDynState;
	if (pipeline->isGSXfbPipeline() && pipeline->isGSXfbDynamic()) {
		uint32_t maxDynThreads = gsArena.capRecords * std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
		if (!mvkPrepareGSXfbDynDrawState(cmdEncoder, pipeline, maxDynThreads, xfbGSCaptureActive,
										 /*gpuThreadCount=*/true, gsXfbDynState)) { return; }
	}
	// Validate all GS temp allocations up front before encodeStoreActions(true) / compute.
	if (!mvkValidWritableTempAlloc(tempIndirectBuff) || !mvkValidWritableTempAlloc(gsParamsBuff) ||
		(gsGatherMode != kMVKGSGatherNone && !mvkValidWritableTempAlloc(gsGatherParamsBuff))) {
		return;
	}

	MVKPiplineStages stages;
	pipeline->getStages(stages);

	for (uint32_t drawIdx = 0; drawIdx < _drawCount; drawIdx++) {
		for (uint32_t s : stages) {
			auto stage = MVKGraphicsStage(s);
			id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
			NSUInteger gsArgsBase = tempIndirectBuff->_offset + drawIdx * sizeof(MVKGSIndirectArgs);

			if (stage == kMVKGraphicsStageVertex) {
				// Convert (once, all draws) + per-draw 1D index copy, BEFORE finalizeDrawState — both
				// bind their own compute pipeline, which finalizeDrawState then replaces with the
				// feeder's. A compute encoder acquired before finalizeDrawState must flush the
				// render pass's store actions first, or a pending clear is DISCARDED.
				cmdEncoder->encodeStoreActions(true);
				mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
				MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
				if (drawIdx == 0) {
					id<MTLComputePipelineState> gsConvertCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(true);
					if ( !gsConvertCPS ) {
						cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the indexed-indirect convert compute pipeline for an emulated geometry-shader draw.");
						return;
					}
					uint32_t provLastBit = cmdEncoder->getVkGraphics().getProvokingVertexMode() ? 1u : 0u;
					MVKGSConvertParams gsConvertParams = {
						_mtlIndirectBufferStride,
						_drawCount,
						gsGatherMode,
						pipeline->getGSInputVertsPerPrim(),
						(uint32_t)feederTEW,
						pipeline->getGSMeshThreadsPerThreadgroup(),
						gsGatherCPS ? (uint32_t)gsGatherCPS.threadExecutionWidth : 1u,
						stride / 16,
						gsArena.capRecords,
						gsArena.capIndices,
						std::clamp<uint32_t>(pipeline->getGSInvocations(), 1u, 255u),
						provLastBit,
					};
					mvkEncodeGSIndirectConvert(cmdEncoder, mtlTessCtlEncoder, gsConvertCPS,
											   _mtlIndirectBuffer, _mtlIndirectBufferOffset,
											   tempIndirectBuff, gsParamsBuff, gsGatherParamsBuff,
											   gsConvertParams, (uint32_t)gsParamsIncr, _drawCount);
					mvkEncodeGSZeroDivisorGather(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState,
												 _mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
												 (uint32_t)offsetof(VkDrawIndexedIndirectCommand, firstInstance), _drawCount);
				}
				// Copy this draw's [indexStart, indexStart+indexCount) range to gsIdxCopyBuff[0..]:
				// Metal can't offset a bound index buffer by the GPU-side firstIndex. Dispatched
				// via 1D (y=1) copyIdx args, bounds-guarded on capIndices & srcIndexCount.
				id<MTLComputePipelineState> gsCopyCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawGSCopyIndexBufferMTLComputePipelineState((MTLIndexType)ibb.mtlIndexType);
				if ( !gsCopyCPS ) {
					cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the index-copy compute pipeline for an emulated geometry-shader draw.");
					return;
				}
				state.bindPipeline(mtlTessCtlEncoder, gsCopyCPS);
				state.bindBuffer(mtlTessCtlEncoder, ibb.mtlBuffer, ibb.offset, 0);
				state.bindBuffer(mtlTessCtlEncoder, gsArena.gsIdxCopyBuff->_mtlBuffer, gsArena.gsIdxCopyBuff->_offset, 1);
				state.bindBuffer(mtlTessCtlEncoder, _mtlIndirectBuffer, _mtlIndirectBufferOffset + drawIdx * _mtlIndirectBufferStride, 2);
				struct { uint32_t capIndices, srcIndexCount; } copyIdxParams = { gsArena.capIndices, gsArena.srcIndexCount };
				state.bindStructBytes(mtlTessCtlEncoder, &copyIdxParams, 3);
				[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
													 indirectBufferOffset: gsArgsBase + offsetof(MVKGSIndirectArgs, copyIdx)
													threadsPerThreadgroup: MTLSizeMake(feederTEW, 1, 1)];
			}

			cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

			if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }	// Abort if this pipeline stage could not be compiled.

			switch (stage) {
				case kMVKGraphicsStageVertex: {
					mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
					if (pipeline->needsDrawIdBuffer()) {
						cmdEncoder->getMtlCompute().bindBuffer(mtlTessCtlEncoder,
															   tempDrawIDBuff->_mtlBuffer,
															   tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t),
															   pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]);
					}
					mvkBindGSZeroDivisorGatherSlice(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState, drawIdx);
					// The feeder reads the index-copied buffer from position 0; its stage-in ORIGIN
					// (baseVertex) + dispatch args come from the per-draw GSIndirectArgs block.
					mvkEncodeGSIndirectFeederDispatch(cmdEncoder, mtlTessCtlEncoder, pipeline, useLowered,
													  gsArena.vtxOutBuff, gsArena.gsIdxCopyBuff, tempIndirectBuff,
													  gsArgsBase, gsArena.capRecords, feederTEW);
					if (gsGatherMode != kMVKGSGatherNone) {
						mvkEncodeGSIndirectGatherDispatch(cmdEncoder, mtlTessCtlEncoder, gsGatherCPS,
														  gsArena.vtxOutBuff, gsArena.gsListBuff,
														  gsGatherParamsBuff, gsGatherParamsBuff->_offset + drawIdx * gsParamsIncr,
														  tempIndirectBuff, gsArgsBase);
					}
					if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
						if (!cmdEncoder->encodeXfbGSIndirectBuildParams(mtlTessCtlEncoder, pipeline,
																		gsParamsBuff->_mtlBuffer, gsParamsBuff->_offset + drawIdx * gsParamsIncr,
																		tempIndirectBuff->_mtlBuffer, gsArgsBase + offsetof(MVKGSIndirectArgs, mesh),
																		gsXfbDynState.dynScanParamsBuff, gsXfbDynState.dynCompactParamsBuff,
																		gsXfbDynState.threadCount)) {
							cmdEncoder->restartInternalMetalRenderPass();
							return;
						}
					}
					// No further compute stage: restart the render pass for the mesh draw.
					cmdEncoder->restartInternalMetalRenderPass();
					break;
				}
				case kMVKGraphicsStageRasterization:
					if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
					// The mesh params UBO and draw threadgroups are the convert kernel's per-draw
					// GPU-written blocks (the same GPU-driven dispatch shape the restart-aware
					// gather and the non-indexed indirect path use).
					mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline,
												 (gsGatherMode != kMVKGSGatherNone) ? gsArena.gsListBuff : gsArena.vtxOutBuff,
												 0, 0, 0, 0, xfbGSCaptureActive,
												 gsParamsBuff, tempIndirectBuff,
												 drawIdx * gsParamsIncr,
												 drawIdx * sizeof(MVKGSIndirectArgs) + offsetof(MVKGSIndirectArgs, mesh),
												 drawIdx,
												 gsXfbDynState.preAllocated ? &gsXfbDynState : nullptr);
					break;
				default:
					break;
			}
		}
	}
}

// Emulated geometry shader: the restart-enabled variant of encodeGeometry (vkCmdDrawIndexedIndirect + GS with
// primitive restart). Folds the GPU index copy and the sentinel sanitize into ONE pass, then feeds
// the existing restart scan + restart gather the GPU-side indexCount/instanceCount through
// GPU-written params (the restart convert kernel writes them, the setBuffer-for-setBytes trick).
// The mesh + gather dispatch args and the mesh params are GPU-written by the SCAN (the primitive
// count is data-dependent after cuts). gatherMode is an MVKGSGatherMode (passed as uint32_t — the
// enum is file-local).
void MVKCmdDrawIndexedIndirect::encodeGeometryRestart(MVKCommandEncoder* cmdEncoder,
													  const MVKIndexMTLBufferBinding& ibb,
													  uint32_t gatherMode) {
	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;
	auto* pool = cmdEncoder->getCommandEncodingPool();
	MVKSamplerLoweringSlot useLowered = cmdEncoder->drawSamplerLoweringSlot();
	// encodeGeometry already validated mvkValidateGSXfbIndirectDraw and promoted counters to GPU.
	const bool xfbGSCaptureActive = pipeline->isGSXfbPipeline() && cmdEncoder->getXfbState().isActive;

	uint32_t stride = pipeline->getGSInputRecordStride();
	uint32_t ivp = pipeline->getGSInputVertsPerPrim();
	id<MTLComputePipelineState> vtxState = ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State(useLowered)
																				  : pipeline->getTessVertexStageIndex32State(useLowered);
	if ( !vtxState || vtxState.threadExecutionWidth == 0 ) {
		cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the feeder compute pipeline for an emulated geometry-shader indexed indirect restart draw.");
		return;
	}
	NSUInteger feederTEW = vtxState.threadExecutionWidth;

	const bool use3Pass = mvkGSRestartModeIs3Pass(gatherMode);
	id<MTLComputePipelineState> convertCPS = pool->getCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState();
	id<MTLComputePipelineState> copySanCPS = pool->getCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState((MTLIndexType)ibb.mtlIndexType);
	id<MTLComputePipelineState> coreBlockCPS = use3Pass ? pool->getCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> dualSpineCPS = use3Pass ? pool->getCmdGSRestartFusedDualSpineMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> modWinBlockCPS = !use3Pass ? pool->getCmdGSRestartModWinBlockMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> modWinSpineCPS = !use3Pass ? pool->getCmdGSRestartModWinSpineMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> modCountBlockCPS = !use3Pass ? pool->getCmdGSRestartModCountBlockMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> modSumSpineCPS = !use3Pass ? pool->getCmdGSRestartModSumSpineMTLComputePipelineState() : nil;
	id<MTLComputePipelineState> scatterCPS = pool->getCmdGSRestartScatterMTLComputePipelineState();
	id<MTLComputePipelineState> gatherCPS  = pool->getCmdDrawGSGatherRestartToListMTLComputePipelineState();
	if ( !convertCPS || !copySanCPS || !scatterCPS || !gatherCPS ||
		 (use3Pass && (!coreBlockCPS || !dualSpineCPS)) ||
		 (!use3Pass && (!modWinBlockCPS || !modWinSpineCPS || !modCountBlockCPS || !modSumSpineCPS)) ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the restart-aware compute pipelines for an emulated geometry-shader indexed indirect draw.");
		return;
	}

	// Restart always gathers into list order; acquire right-sized reusable indirect scratch.
	MVKGSIndirectArena gsArena;
	if (!mvkAcquireGSIndirectArena(cmdEncoder, pipeline, /*hasGather=*/true, /*isRestart=*/true,
								   &ibb, xfbGSCaptureActive, gsArena)) { return; }

	auto* tempIndirectBuff = cmdEncoder->getTempMTLBuffer(sizeof(MVKGSRestartIndirectArgsV2) * _drawCount, true);
	// GSRestartScanParams is 5 uints (20 B) — floor the per-draw stride at 32 so consecutive draws'
	// param blocks never overlap (the non-restart path's 16 B floor would).
	// The 32-byte stride is pinned both statically and at runtime
	// here and 16 at the two non-restart sites, and MVK_GSRESTART_TEST_PARAM_STRIDE_16 restores
	// the 16 at run time so a gate can watch the overlap happen (stride check).
	VkDeviceSize gsParamsIncr = std::max<VkDeviceSize>(dvcLimits.minUniformBufferOffsetAlignment,
													   mvkGSRestartTestParamStride16() ? 16 : 32);
	auto* scanParamsBuff   = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);	// convert-written GSRestartScanParams (@2)
	auto* gatherParamsBuff = cmdEncoder->getTempMTLBuffer(gsParamsIncr * _drawCount, true);	// convert-written GSGatherRestartParams (@5)
	auto* meshParamsBuff   = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t), true);		// spine-written GSMeshDrawParams (16 B, reused across draws)
	const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
	if (pipeline->needsDrawIdBuffer()) {
		tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));
		if (!mvkValidWritableTempAlloc(tempDrawIDBuff)) { return; }
		auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
		for (uint32_t i = 0; i < _drawCount; i++) { drawIDs[i] = i; }
	}
	MVKGSZeroDivisorGatherState gsZeroDivState;
	if (!mvkPrepareGSZeroDivisorGather(cmdEncoder, pipeline, _drawCount, gsZeroDivState)) { return; }
	if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
		if (!mvkPreflightXfbGSIndirectBuildCPS(cmdEncoder)) { return; }
	}
	MVKGSXfbDynDrawState gsXfbDynState;
	if (pipeline->isGSXfbPipeline() && pipeline->isGSXfbDynamic()) {
		uint32_t maxDynThreads = gsArena.capRecords * std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
		if (!mvkPrepareGSXfbDynDrawState(cmdEncoder, pipeline, maxDynThreads, xfbGSCaptureActive,
										 /*gpuThreadCount=*/true, gsXfbDynState)) { return; }
	}
	// Validate all restart GS temp allocations up front before encodeStoreActions(true) / compute.
	if (!mvkValidWritableTempAlloc(tempIndirectBuff) || !mvkValidWritableTempAlloc(scanParamsBuff) ||
		!mvkValidWritableTempAlloc(gatherParamsBuff) || !mvkValidWritableTempAlloc(meshParamsBuff)) {
		return;
	}

	// The restart sentinel VALUE in this stream (see mvkEncodeGSRestartSanitize).
	uint32_t sentinel = (ibb.mtlIndexType == MTLIndexTypeUInt16) ? 0xFFFFu : 0xFFFFFFFFu;
#if MVK_USE_METAL_PRIVATE_API
	if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8 && cmdEncoder->getMVKConfig().useMetalPrivateAPI) { sentinel = 0xFFu; }
#endif

	MVKPiplineStages stages;
	pipeline->getStages(stages);

	for (uint32_t drawIdx = 0; drawIdx < _drawCount; drawIdx++) {
		for (uint32_t s : stages) {
			auto stage = MVKGraphicsStage(s);
			id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
			const NSUInteger drawArgsRelOff = drawIdx * sizeof(MVKGSRestartIndirectArgsV2);
			const NSUInteger gsArgsBase = tempIndirectBuff->_offset + drawArgsRelOff;
			const NSUInteger scanBlocksArgsOff = gsArgsBase + offsetof(MVKGSRestartIndirectArgsV2, scanBlocksArgs);
			const NSUInteger meshArgsOff = gsArgsBase + offsetof(MVKGSRestartIndirectArgsV2, meshAndGather);
			const NSUInteger gatherArgsOff = meshArgsOff + sizeof(MTLDispatchThreadgroupsIndirectArguments);

			if (stage == kMVKGraphicsStageVertex) {
				// Convert (once) + per-draw 1D copy+sanitize, BEFORE finalizeDrawState (both bind
				// their own compute pipeline, which finalizeDrawState replaces with the feeder's;
				// the pending render-pass store actions must be flushed before switching to compute).
				cmdEncoder->encodeStoreActions(true);
				mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
				MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
				const bool needBar = cmdEncoder->needsInternalComputeBarrier();
				if (drawIdx == 0) {
					uint32_t provLastBit = cmdEncoder->getVkGraphics().getProvokingVertexMode() ? 1u : 0u;
					MVKGSConvertParams gsConvertParams = {
						_mtlIndirectBufferStride, _drawCount, gatherMode, ivp,
						(uint32_t)feederTEW, pipeline->getGSMeshThreadsPerThreadgroup(),
						(uint32_t)gatherCPS.threadExecutionWidth, std::max<uint32_t>(stride / 16u, 1u),
						gsArena.capRecords, gsArena.capIndices,
						std::clamp<uint32_t>(pipeline->getGSInvocations(), 1u, 255u),
						provLastBit,
					};
					mvkEncodeGSIndirectConvert(cmdEncoder, mtlTessCtlEncoder, convertCPS,
											   _mtlIndirectBuffer, _mtlIndirectBufferOffset,
											   tempIndirectBuff, scanParamsBuff, gatherParamsBuff,
											   gsConvertParams, (uint32_t)gsParamsIncr, _drawCount);
					mvkEncodeGSZeroDivisorGather(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState,
												 _mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
												 (uint32_t)offsetof(VkDrawIndexedIndirectCommand, firstInstance), _drawCount);
					if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }
				}
				// Copy + sanitize this draw's [indexStart, indexStart+indexCount) range into
				// sanIdxBuff[0..] + validBuff. Dispatched via 1D (y=1) copyIdx args,
				// bounds-guarded on min(indexCount, capIndices) and srcIndexCount.
				state.bindPipeline(mtlTessCtlEncoder, copySanCPS);
				state.bindBuffer(mtlTessCtlEncoder, ibb.mtlBuffer, ibb.offset, 0);
				state.bindBuffer(mtlTessCtlEncoder, gsArena.gsIdxCopyBuff->_mtlBuffer, gsArena.gsIdxCopyBuff->_offset, 1);
				state.bindBuffer(mtlTessCtlEncoder, gsArena.validBuff->_mtlBuffer, gsArena.validBuff->_offset, 2);
				state.bindBuffer(mtlTessCtlEncoder, _mtlIndirectBuffer, _mtlIndirectBufferOffset + drawIdx * _mtlIndirectBufferStride, 3);
				struct { uint32_t capIndices, sentinel, srcIndexCount; } copySanParams = { gsArena.capIndices, sentinel, gsArena.srcIndexCount };
				state.bindStructBytes(mtlTessCtlEncoder, &copySanParams, 4);
				[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
													 indirectBufferOffset: gsArgsBase + offsetof(MVKGSRestartIndirectArgsV2, copyIdx)
													threadsPerThreadgroup: MTLSizeMake(feederTEW, 1, 1)];
				if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }
			}

			cmdEncoder->finalizeDrawState(stage);
			if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }

			switch (stage) {
				case kMVKGraphicsStageVertex: {
					mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
					const bool needBar = cmdEncoder->needsInternalComputeBarrier();
					if (pipeline->needsDrawIdBuffer()) {
						cmdEncoder->getMtlCompute().bindBuffer(mtlTessCtlEncoder,
															   tempDrawIDBuff->_mtlBuffer,
															   tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t),
															   pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]);
					}
					mvkBindGSZeroDivisorGatherSlice(cmdEncoder, mtlTessCtlEncoder, gsZeroDivState, drawIdx);
					// Feeder consumes the sanitized index copy from position 0; stage-in origin
					// (baseVertex) + dispatch args come from the per-draw GSRestartIndirectArgsV2 block.
					mvkEncodeGSIndirectFeederDispatch(cmdEncoder, mtlTessCtlEncoder, pipeline, useLowered,
													  gsArena.vtxOutBuff, gsArena.gsIdxCopyBuff, tempIndirectBuff,
													  gsArgsBase, gsArena.capRecords, feederTEW);
					// Multi-TG SIMD restart scan (3-pass fused core or 5-pass modulo) dispatched
					// indirectly via scanBlocksArgs, writing primSrc + meshParamsBuff + meshAndGather[0..1].
					MVKMetalComputeCommandEncoderState& gsState = cmdEncoder->getMtlCompute();
					const NSUInteger drawScanParamsOff = scanParamsBuff->_offset + drawIdx * gsParamsIncr;
					if (use3Pass) {
						gsState.bindPipeline(mtlTessCtlEncoder, coreBlockCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.validBuff->_mtlBuffer, gsArena.validBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.exclMetaBuff->_mtlBuffer, gsArena.exclMetaBuff->_offset, 1);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.localWinBuff->_mtlBuffer, gsArena.localWinBuff->_offset, 2);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockSumsBuff->_mtlBuffer, gsArena.blockSumsBuff->_offset, 3);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 4);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 5);
						[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
															 indirectBufferOffset: scanBlocksArgsOff
															threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

						gsState.bindPipeline(mtlTessCtlEncoder, dualSpineCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockSumsBuff->_mtlBuffer, gsArena.blockSumsBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 1);
						gsState.bindBuffer(mtlTessCtlEncoder, meshParamsBuff->_mtlBuffer, meshParamsBuff->_offset, 2);
						gsState.bindBuffer(mtlTessCtlEncoder, tempIndirectBuff->_mtlBuffer, meshArgsOff, 3);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 4);
						[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
										  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }
					} else {
						gsState.bindPipeline(mtlTessCtlEncoder, modWinBlockCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.validBuff->_mtlBuffer, gsArena.validBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.localWinBuff->_mtlBuffer, gsArena.localWinBuff->_offset, 1);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 2);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 3);
						[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
															 indirectBufferOffset: scanBlocksArgsOff
															threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

						gsState.bindPipeline(mtlTessCtlEncoder, modWinSpineCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 1);
						[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
										  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

						gsState.bindPipeline(mtlTessCtlEncoder, modCountBlockCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.validBuff->_mtlBuffer, gsArena.validBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.localWinBuff->_mtlBuffer, gsArena.localWinBuff->_offset, 1);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 2);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.exclMetaBuff->_mtlBuffer, gsArena.exclMetaBuff->_offset, 3);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockSumsBuff->_mtlBuffer, gsArena.blockSumsBuff->_offset, 4);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 5);
						[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
															 indirectBufferOffset: scanBlocksArgsOff
															threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

						gsState.bindPipeline(mtlTessCtlEncoder, modSumSpineCPS);
						gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockSumsBuff->_mtlBuffer, gsArena.blockSumsBuff->_offset, 0);
						gsState.bindBuffer(mtlTessCtlEncoder, meshParamsBuff->_mtlBuffer, meshParamsBuff->_offset, 1);
						gsState.bindBuffer(mtlTessCtlEncoder, tempIndirectBuff->_mtlBuffer, meshArgsOff, 2);
						gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 3);
						[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
										  threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
						if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }
					}

					gsState.bindPipeline(mtlTessCtlEncoder, scatterCPS);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.exclMetaBuff->_mtlBuffer, gsArena.exclMetaBuff->_offset, 0);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.localWinBuff->_mtlBuffer, gsArena.localWinBuff->_offset, 1);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockSumsBuff->_mtlBuffer, gsArena.blockSumsBuff->_offset, 2);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.blockWinsBuff->_mtlBuffer, gsArena.blockWinsBuff->_offset, 3);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.primSrcBuff->_mtlBuffer, gsArena.primSrcBuff->_offset, 4);
					gsState.bindBuffer(mtlTessCtlEncoder, scanParamsBuff->_mtlBuffer, drawScanParamsOff, 5);
					[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
														 indirectBufferOffset: scanBlocksArgsOff
														threadsPerThreadgroup: MTLSizeMake(kMVKGSRestartScanTGWidth, 1, 1)];
					if (needBar) { [mtlTessCtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

					gsState.bindPipeline(mtlTessCtlEncoder, gatherCPS);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.vtxOutBuff->_mtlBuffer, gsArena.vtxOutBuff->_offset, 0);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.gsListBuff->_mtlBuffer, gsArena.gsListBuff->_offset, 1);
					gsState.bindBuffer(mtlTessCtlEncoder, gsArena.primSrcBuff->_mtlBuffer, gsArena.primSrcBuff->_offset, 2);
					gsState.bindBuffer(mtlTessCtlEncoder, meshParamsBuff->_mtlBuffer, meshParamsBuff->_offset, 3);
					gsState.bindBuffer(mtlTessCtlEncoder, gatherParamsBuff->_mtlBuffer, gatherParamsBuff->_offset + drawIdx * gsParamsIncr, 4);
					[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: tempIndirectBuff->_mtlBuffer
														 indirectBufferOffset: gatherArgsOff
														threadsPerThreadgroup: MTLSizeMake(gatherCPS.threadExecutionWidth, 1, 1)];
					if (pipeline->isGSXfbPipeline() && xfbGSCaptureActive) {
						if (!cmdEncoder->encodeXfbGSIndirectBuildParams(mtlTessCtlEncoder, pipeline,
																		meshParamsBuff->_mtlBuffer, meshParamsBuff->_offset,
																		tempIndirectBuff->_mtlBuffer, meshArgsOff,
																		gsXfbDynState.dynScanParamsBuff, gsXfbDynState.dynCompactParamsBuff,
																		gsXfbDynState.threadCount)) {
							cmdEncoder->restartInternalMetalRenderPass();
							return;
						}
					}
					cmdEncoder->restartInternalMetalRenderPass();
					break;
				}
				case kMVKGraphicsStageRasterization:
					if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
					// Mesh params + draw threadgroups are the spine's GPU-written blocks
					// (meshAndGather[0] = mesh; the primitive count is data-dependent after cuts).
					mvkEncodeGSMeshRasterWithXfb(cmdEncoder, pipeline, gsArena.gsListBuff,
												 0, 0, 0, 0, xfbGSCaptureActive,
												 meshParamsBuff, tempIndirectBuff,
												 0, drawArgsRelOff + offsetof(MVKGSRestartIndirectArgsV2, meshAndGather),
												 drawIdx,
												 gsXfbDynState.preAllocated ? &gsXfbDynState : nullptr);
					break;
				default:
					break;
			}
		}
	}
}

void MVKCmdDrawIndexedIndirect::encode(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibbOrig) {
	cmdEncoder->prepareSamplerLoweringPipeline();
	encodeLoop(cmdEncoder, ibbOrig);
}

void MVKCmdDrawIndexedIndirect::encodeLoop(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibbOrig) {

	MVKSamplerLoweringSlot useLowered = cmdEncoder->drawSamplerLoweringSlot();

    cmdEncoder->_isIndexedDraw = true;

    auto* pipeline = cmdEncoder->getGraphicsPipeline();
	if ( !pipeline ) { return; }
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	if ( !mvkValidateTeseXfbDraw(cmdEncoder, pipeline, "vkCmdDrawIndexedIndirect") ) { return; }
	if ( !mvkValidateXfbIndirectDraw(cmdEncoder, pipeline, "vkCmdDrawIndexedIndirect") ) { return; }

    MVKIndexMTLBufferBinding ibb = ibbOrig;
    if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8 && _drawCount > 0) {
        auto* converted = convertUint8IndexBuffer(cmdEncoder, ibb);
        if (!converted || cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
        ibb.mtlBuffer = converted->_mtlBuffer;
        ibb.offset = converted->_offset;
    }

	MVKIndexMTLBufferBinding ibbTriFan = ibb;

	// Emulated geometry shader: INDEXED indirect draws through the emulated geometry pipeline. The direct path
	// honors firstIndex as a CPU-side index-buffer offset; the indirect version applies it GPU-side
	// via an index-copy pass (the tess vtxIdxBuff pattern) before the feeder. Self-contained encode
	// (mirror of the non-indexed indirect GS path in MVKCmdDrawIndirect::encode), then done.
	if (pipeline->isGeometryPipeline()) {
		encodeGeometry(cmdEncoder, ibb);
		return;
	}

	if (_drawCount == 0) { return; }

	MVKVertexAdjustments vtxAdjmts{};
	vtxAdjmts.mtlIndexType = ibb.mtlIndexType;
	vtxAdjmts.isMultiView = (cmdEncoder->getSubpass()->isMultiview() &&
							 cmdEncoder->getPhysicalDevice()->canUseInstancingForMultiview());
	VkPrimitiveTopology vkTopology = cmdEncoder->getVkGraphics().getVkPrimitiveTopology();
	vtxAdjmts.isTriangleFan = vkTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
	vtxAdjmts.adjacencyMode = mvkGetAdjacencyMode(vkTopology);
	// Primitive-restart state is plain render state (MVKRenderStateFlag::PrimitiveRestartEnable) and is
	// readable on EVERY build — it must NOT ride the private-API guard below. The remap treats the
	// sentinel as a restart whenever this is true, so leaving it defaulted to true on a build without
	// MVK_USE_METAL_PRIVATE_API silently DROPS any list-adjacency primitive whose indices legitimately
	// contain 0xFFFF/0xFFFFFFFF. Metal does not restart on a list primitive type in the first place, so
	// that is pure data loss with nothing on the Metal side to justify it.
	vtxAdjmts.isPrimRestart = cmdEncoder->getState().vkGraphics().isPrimitiveRestartEnabled();
#if MVK_USE_METAL_PRIVATE_API
	// These two genuinely depend on the private APIs: without them Metal cannot be told to use a raw
	// Uint8 index type (indices are widened to Uint16 first) or a last provoking vertex.
	vtxAdjmts.isUint8Index = ibb.vkIndexType == VK_INDEX_TYPE_UINT8;
	vtxAdjmts.isProvokingVertexLast = cmdEncoder->getState().vkGraphics().getProvokingVertexMode() == MTLProvokingVertexModeLast;
#endif

	// The indirect calls for dispatchThreadgroups:... and drawPatches:... have different formats.
    // We have to convert from the drawIndexedPrimitives:... format to them.
    // While we're at it, we can create the temporary output buffers once and reuse them
    // for each draw.
    const MVKMTLBufferAllocation* tempIndirectBuff = nullptr;
    const MVKMTLBufferAllocation* tcParamsBuff = nullptr;
    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcPatchOutBuff = nullptr;
    const MVKMTLBufferAllocation* tcLevelBuff = nullptr;
    const MVKMTLBufferAllocation* vtxIndexBuff = nullptr;
    const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
    uint32_t patchCount = 0, vertexCount = 0;
    uint32_t inControlPointCount = 0, outControlPointCount = 0;
	VkDeviceSize paramsIncr = 0;

	id<MTLBuffer> mtlIndBuff = _mtlIndirectBuffer;
    VkDeviceSize mtlIndBuffOfst = _mtlIndirectBufferOffset;
    VkDeviceSize mtlTempIndBuffOfst = _mtlIndirectBufferOffset;
    VkDeviceSize mtlParmBuffOfst = 0;
    NSUInteger vtxThreadExecWidth = 0;
    NSUInteger tcWorkgroupSize = 0;

    if (pipeline->isTessellationPipeline()) {
        // We can't read the indirect buffer CPU-side, since it may change between
        // encoding and execution. So we don't know how big to make the buffers.
        // We must assume an arbitrarily large number of vertices may be submitted.
        // But not too many, or we'll exhaust available VRAM.
        inControlPointCount = cmdEncoder->getVkGraphics().getPatchControlPoints();
        outControlPointCount = pipeline->getOutputControlPointCount();
        vertexCount = kMVKMaxDrawIndirectVertexCount;
        patchCount = mvkCeilingDivide(vertexCount, inControlPointCount);
        VkDeviceSize indirectSize = (sizeof(MTLDispatchThreadgroupsIndirectArguments) + sizeof(MTLDrawPatchIndirectArguments) + sizeof(MTLStageInRegionIndirectArguments)) * _drawCount;
		paramsIncr = std::max((size_t)dvcLimits.minUniformBufferOffsetAlignment, sizeof(uint32_t) * 2);
		VkDeviceSize paramsSize = paramsIncr * _drawCount;
        tempIndirectBuff = cmdEncoder->getTempMTLBuffer(indirectSize, true);
        mtlIndBuff = tempIndirectBuff->_mtlBuffer;
        mtlTempIndBuffOfst = tempIndirectBuff->_offset;
        tcParamsBuff = cmdEncoder->getTempMTLBuffer(paramsSize, true);
        mtlParmBuffOfst = tcParamsBuff->_offset;
        if (pipeline->needsVertexOutputBuffer()) {
            vtxOutBuff = cmdEncoder->getTempMTLBuffer(vertexCount * 4 * dvcLimits.maxVertexOutputComponents, true);
        }
        if (pipeline->needsTessCtlOutputBuffer()) {
            tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
        }
        if (pipeline->needsTessCtlPatchOutputBuffer()) {
            tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
        }
        tcLevelBuff = cmdEncoder->getTempMTLBuffer(patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);
        vtxIndexBuff = cmdEncoder->getTempMTLBuffer(ibb.size, true);

        id<MTLComputePipelineState> vtxState;
        vtxState = ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State(useLowered) : pipeline->getTessVertexStageIndex32State(useLowered);
        if (!vtxState || vtxState.threadExecutionWidth == 0) {
            cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the tessellation indexed vertex compute pipeline for an indirect draw.");
            return;
        }
        vtxThreadExecWidth = vtxState.threadExecutionWidth;

        NSUInteger sgSize = pipeline->getTessControlStageState(useLowered).threadExecutionWidth;
        tcWorkgroupSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
        while (tcWorkgroupSize > dvcLimits.maxComputeWorkGroupSize[0]) {
            sgSize >>= 1;
            tcWorkgroupSize = mvkLeastCommonMultiple(outControlPointCount, sgSize);
        }
    } else if (vtxAdjmts.needsAdjustment()) {
        // In this case, we need to adjust the instance count for the views being drawn.
        VkDeviceSize indirectSize = sizeof(MTLDrawIndexedPrimitivesIndirectArguments) * _drawCount;
        tempIndirectBuff = cmdEncoder->getTempMTLBuffer(indirectSize, true);
        mtlIndBuff = tempIndirectBuff->_mtlBuffer;
        mtlTempIndBuffOfst = tempIndirectBuff->_offset;
		if (vtxAdjmts.isTriangleFan || vtxAdjmts.adjacencyMode != 0) {
			auto* triVtxBuff = cmdEncoder->getTempMTLBuffer(mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType) * kMVKMaxDrawIndirectVertexCount, true);
			ibb.mtlBuffer = triVtxBuff->_mtlBuffer;
			ibb.offset = triVtxBuff->_offset;
		}
    }

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));
        if (!tempDrawIDBuff || !tempDrawIDBuff->_mtlBuffer) { return; }

        auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
        for (uint32_t i = 0; i < _drawCount; i++) {
            drawIDs[i] = i;
        }
    }

    if ( !pipeline->isTessellationPipeline() && vtxAdjmts.needsAdjustment() ) {
        // For multiview / triangle-fan / adjacency on plain raster, run the GPU conversion
        // prepass once BEFORE finalizing draw state, then switch back to rendering.
        cmdEncoder->encodeStoreActions(true);
        MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
        id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
        id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectConvertBuffersMTLComputePipelineState(true);
        uint32_t viewCount = cmdEncoder->getSubpass()->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex());
        state.bindPipeline(mtlConvertEncoder, mtlConvertState);
        state.bindBuffer(mtlConvertEncoder, _mtlIndirectBuffer,           _mtlIndirectBufferOffset,  0);
        state.bindBuffer(mtlConvertEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
        state.bindStructBytes(mtlConvertEncoder, &_mtlIndirectBufferStride, 2);
        state.bindStructBytes(mtlConvertEncoder, &_drawCount,               3);
        state.bindStructBytes(mtlConvertEncoder, &viewCount,                4);
        state.bindStructBytes(mtlConvertEncoder, &vtxAdjmts,                5);
        state.bindBuffer(mtlConvertEncoder, ibb.mtlBuffer,       ibb.offset,       6);
        state.bindBuffer(mtlConvertEncoder, ibbTriFan.mtlBuffer, ibbTriFan.offset, 7);
        // Capacity of the ibb temp, in index ENTRIES — see the kernel's rebase comment.
        uint32_t maxOutIdxs = kMVKMaxDrawIndirectVertexCount;
        state.bindStructBytes(mtlConvertEncoder, &maxOutIdxs,             8);
        if (mtlFeats.nonUniformThreadgroups) {
            [mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
                         threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
        } else {
            [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
                              threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
        }
        cmdEncoder->restartInternalMetalRenderPass();
        if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
    }

    const bool isPlainSingleStageRaster = !pipeline->isTessellationPipeline() &&
                                          !pipeline->isGeometryPipeline() &&
                                          stages.size() == 1 &&
                                          stages[0] == kMVKGraphicsStageRasterization;
    const bool hoistFinalizeState = isPlainSingleStageRaster && !mvkIndirectTestFinalizePerIter();
    if (hoistFinalizeState) {
        cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);
        if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
        if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return; }
    }

    for (uint32_t drawIdx = 0; drawIdx < _drawCount; drawIdx++) {
        for (uint32_t s : stages) {
            auto stage = MVKGraphicsStage(s);
            id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
            if (stage == kMVKGraphicsStageVertex && pipeline->isTessellationPipeline()) {
				cmdEncoder->encodeStoreActions(true);
				MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                // We need the indirect buffers now. This must be done before finalizing
                // draw state, or the pipeline will get overridden. This is a good time
                // to do it, since it will require switching to compute anyway. Do it all
                // at once to get it over with.
                if (drawIdx == 0) {
                    id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(true);
                    state.bindPipeline(mtlTessCtlEncoder, mtlConvertState);
                    state.bindBuffer(mtlTessCtlEncoder, _mtlIndirectBuffer,           _mtlIndirectBufferOffset,  0);
                    state.bindBuffer(mtlTessCtlEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
                    state.bindBuffer(mtlTessCtlEncoder, tcParamsBuff->_mtlBuffer,     tcParamsBuff->_offset,     2);
                    state.bindStructBytes(mtlTessCtlEncoder, &_mtlIndirectBufferStride, 3);
                    state.bindStructBytes(mtlTessCtlEncoder, &inControlPointCount,      4);
                    state.bindStructBytes(mtlTessCtlEncoder, &outControlPointCount,     5);
                    state.bindStructBytes(mtlTessCtlEncoder, &_drawCount,               6);
                    state.bindStructBytes(mtlTessCtlEncoder, &vtxThreadExecWidth,       7);
                    state.bindStructBytes(mtlTessCtlEncoder, &tcWorkgroupSize,          8);
                    [mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
                                      threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
                }
                // We actually need to make a copy of the index buffer, because there's no way to tell Metal to
                // offset an index buffer from a value in an indirect buffer. This also
                // means that, to make a copy, we have to use a compute shader.
                state.bindPipeline(mtlTessCtlEncoder, cmdEncoder->getCommandEncodingPool()->getCmdDrawIndexedCopyIndexBufferMTLComputePipelineState((MTLIndexType)ibb.mtlIndexType));
                state.bindBuffer(mtlTessCtlEncoder, ibb.mtlBuffer,            ibb.offset,            0);
                state.bindBuffer(mtlTessCtlEncoder, vtxIndexBuff->_mtlBuffer, vtxIndexBuff->_offset, 1);
                state.bindBuffer(mtlTessCtlEncoder, _mtlIndirectBuffer,       mtlIndBuffOfst,        2);
                [mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: mtlIndBuff
													 indirectBufferOffset: mtlTempIndBuffOfst
                                                    threadsPerThreadgroup: MTLSizeMake(vtxThreadExecWidth, 1, 1)];
				mtlIndBuffOfst += sizeof(MTLDrawIndexedPrimitivesIndirectArguments);
            }

            if ( !hoistFinalizeState ) {
                cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

                if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }	// Abort if this pipeline stage could not be compiled.
            }

            switch (stage) {
                case kMVKGraphicsStageVertex:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                             offset: vtxOutBuff->_offset
                                            atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsDrawIdBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                              offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                    }
					[mtlTessCtlEncoder setBuffer: vtxIndexBuff->_mtlBuffer
										  offset: vtxIndexBuff->_offset
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Index]];
					[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(0, 0, vertexCount, vertexCount)];
					[mtlTessCtlEncoder setStageInRegionWithIndirectBuffer: mtlIndBuff
						                             indirectBufferOffset: mtlTempIndBuffOfst];
					mtlTempIndBuffOfst += sizeof(MTLStageInRegionIndirectArguments);
					// If this is a synthetic command that originated in a direct call, and there are vertex bindings with a zero vertex
					// divisor, I need to offset them by _firstInstance * stride, since that is the expected behaviour for a divisor of 0.
					cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _directCmdFirstInstance);
					[mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: mtlIndBuff
														 indirectBufferOffset: mtlTempIndBuffOfst
														threadsPerThreadgroup: MTLSizeMake(vtxThreadExecWidth, 1, 1)];
					mtlTempIndBuffOfst += sizeof(MTLDispatchThreadgroupsIndirectArguments);
                    break;
                case kMVKGraphicsStageTessControl:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsTessCtlOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                              offset: tcOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                              offset: tcPatchOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::PatchOutput]];
                    }
                    [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                          offset: tcLevelBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::TessLevel]];
					[mtlTessCtlEncoder setBuffer: tcParamsBuff->_mtlBuffer
										  offset: mtlParmBuffOfst
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl, useLowered).ids[MVKImplicitBuffer::IndirectParams]];
					mtlParmBuffOfst += paramsIncr;
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                              offset: vtxOutBuff->_offset
                                             atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                    }
                    [mtlTessCtlEncoder dispatchThreadgroupsWithIndirectBuffer: mtlIndBuff
                                                         indirectBufferOffset: mtlTempIndBuffOfst
                                                        threadsPerThreadgroup: MTLSizeMake(tcWorkgroupSize, 1, 1)];
                    mtlTempIndBuffOfst += sizeof(MTLDispatchThreadgroupsIndirectArguments);
                    // Running this stage prematurely ended the render pass, so we have to start it up again.
                    // TODO: On iOS, maybe we could use a tile shader to avoid this.
                    cmdEncoder->restartInternalMetalRenderPass();
                    break;
                case kMVKGraphicsStageRasterization:
                    if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
                    if (pipeline->isTessellationPipeline()) {
						if (mtlFeats.indirectTessellationDrawing) {
							if (pipeline->needsTessCtlOutputBuffer()) {
								[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcOutBuff->_mtlBuffer
																		offset: tcOutBuff->_offset
																	   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalInputBufferBinding)];
							}
							if (pipeline->needsTessCtlPatchOutputBuffer()) {
								[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcPatchOutBuff->_mtlBuffer
																		offset: tcPatchOutBuff->_offset
																	   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalPatchInputBufferBinding)];
							}
							[cmdEncoder->_mtlRenderEncoder setVertexBuffer: tcLevelBuff->_mtlBuffer
																	offset: tcLevelBuff->_offset
																   atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessEvalLevelBufferBinding)];
							[cmdEncoder->_mtlRenderEncoder setTessellationFactorBuffer: tcLevelBuff->_mtlBuffer
																				offset: tcLevelBuff->_offset
																		instanceStride: 0];
							[cmdEncoder->_mtlRenderEncoder drawPatches: outControlPointCount
							                          patchIndexBuffer: nil
							                    patchIndexBufferOffset: 0
							                            indirectBuffer: mtlIndBuff
							                      indirectBufferOffset: mtlTempIndBuffOfst];
						}

						mtlTempIndBuffOfst += sizeof(MTLDrawPatchIndirectArguments);
                    } else {
						uint32_t firstInstance = _directCmdFirstInstance;
						if (pipeline->getZeroDivisorVertexBindings().size() > 0) {
							firstInstance = mvkIndirectCmdFirstInstance(_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
																	   _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
																	   _appIndirectBufferEnd,
																	   drawIdx, sizeof(VkDrawIndexedIndirectCommand),
																	   offsetof(VkDrawIndexedIndirectCommand, firstInstance),
																	   _directCmdFirstInstance);
						}
						cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, firstInstance);
                        if (pipeline->needsDrawIdBuffer()) {
                            [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                    offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                                                   atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
                        }
                        [cmdEncoder->_mtlRenderEncoder drawIndexedPrimitives: cmdEncoder->getMtlGraphics().getPrimitiveType()
                                                                   indexType: (MTLIndexType)ibb.mtlIndexType
                                                                 indexBuffer: ibb.mtlBuffer
                                                           indexBufferOffset: ibb.offset
                                                              indirectBuffer: mtlIndBuff
                                                        indirectBufferOffset: mtlTempIndBuffOfst];
                        mtlTempIndBuffOfst += vtxAdjmts.needsAdjustment() ? sizeof(MTLDrawIndexedPrimitivesIndirectArguments) : _mtlIndirectBufferStride;
                    }
                    break;
            }
        }
    }
}



// Mesh shader: run the shared cmdClampIndirectDrawCount kernel. Compacts `srcBuf` against
// min(*countBuf, maxDrawCount) into a temp buffer of maxDrawCount tightly-packed (argWords*4 B) blocks
// — the tail (i >= count) is zeroed so those draws are no-ops. Returns the temp allocation (its
// _offset is block 0). The caller must already be inside a render pass; this switches to a compute
// encoder and leaves it active — the caller restarts the render pass (directly, or via a base draw's
// restartMetalRenderPassIfNeeded). Shared by mesh (argWords=3), plain (4) and indexed (5) counts.
// Upper bound on an indirect draw count ( budget cap): the temp buffer is maxDrawCount ×
// kMVKMaxIndirectDrawCount (2^20) is defined in MVKCommandBuffer.h; over it is a structured reject.

// Mode flags packed into buffer(5) argWordsAndFlags of cmdClampIndirectDrawCount (preserving
// buffer(0..6) ABI; bits 0..27 carry raw argWords 3/4/5).
enum MVKClampIndirectFlags : uint32_t {
	kMVKClampIndirectArgWordsMask           = 0x0FFFFFFFu,
	kMVKClampIndirectFlagForceCompanionStub = 0x10000000u,
	kMVKClampIndirectFlagNoCountBuf         = 0x20000000u,
	kMVKClampIndirectFlagEmitDualMeshGrids  = 0x40000000u,
	kMVKClampIndirectFlagMesh65535          = 0x80000000u,
};

// Mode flags packed into EncodeMeshDrawsICBParams::flags (36 B ABI unchanged).
enum MVKMeshICBFlags : uint32_t {
	kMVKMeshICBFlagHasCountBuffer    = 1u << 0,
	kMVKMeshICBFlagAdaptiveDualRange = 1u << 1,
	kMVKMeshICBFlagForceStubUnder1M  = 1u << 2,
	kMVKMeshICBFlagUnclampedMesh     = 1u << 3,
};

// CPU mirror of MVKMeshICBDualRanges (MVKCommandPipelineStateFactoryShaderSource.h):
// 24 B <= 256 B uniform mvkICBChunkSlotStride stored in MTLStorageModeShared rangeBuff.
struct MVKMeshICBDualRangesCPU {
	struct { uint32_t location, length; } fastNativeRange;
	struct { uint32_t location, length; } companionRange;
	uint32_t chunkDrawCount;
	uint32_t anyOverCap;
};
static_assert(sizeof(MVKMeshICBDualRangesCPU) == 24 && alignof(MVKMeshICBDualRangesCPU) == 4 &&
              offsetof(MVKMeshICBDualRangesCPU, anyOverCap) == 20 &&
              sizeof(MVKMeshICBDualRangesCPU) <= 256,
              "MVKMeshICBDualRangesCPU ABI mismatch with MVKMeshICBDualRanges");

// The clamp DISPATCH alone, on a compute encoder the caller owns, into a temp the caller allocated
// (maxDrawCount x outWords x 4 B, private). Split out so the count-draw prep hoist can batch every
// clamp of a render pass onto one compute encoder at pass start (mvkPlanIndirectCountPrep); the
// per-draw wrapper below composes it mid-pass exactly as before.
static void mvkEncodeClampDispatch(MVKCommandEncoder* cmdEncoder, id<MTLComputeCommandEncoder> enc,
								   const MVKMTLBufferAllocation* tempBuff,
								   id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride,
								   id<MTLBuffer> countBuf, VkDeviceSize countOfst,
								   uint32_t maxDrawCount, uint32_t argWordsAndFlags) {
	const uint32_t argWords = argWordsAndFlags & kMVKClampIndirectArgWordsMask;
	const bool noCountBuf = (argWordsAndFlags & kMVKClampIndirectFlagNoCountBuf) != 0u;
	id<MTLComputePipelineState> cps = cmdEncoder->getCommandEncodingPool()->getCmdClampIndirectDrawCountMTLComputePipelineState();
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(enc, cps);
	state.bindBuffer(enc, srcBuf, srcOfst, 0);
	state.bindBuffer(enc, tempBuff->_mtlBuffer, tempBuff->_offset, 1);
	state.bindBuffer(enc, countBuf ? countBuf : srcBuf, countBuf ? countOfst : srcOfst, 2);
	state.bindStructBytes(enc, &srcStride, 3);
	state.bindStructBytes(enc, &maxDrawCount, 4);
	state.bindStructBytes(enc, &argWordsAndFlags, 5);
	MVKCountAdjustCPU countAdj = noCountBuf ? MVKCountAdjustCPU{} : mvkIndirectCountAdjust(maxDrawCount, 'c');
	state.bindStructBytes(enc, &countAdj, 6);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[enc dispatchThreads: MTLSizeMake(maxDrawCount, 1, 1)
			threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	} else {
		[enc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(maxDrawCount, cps.threadExecutionWidth), 1, 1)
				 threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	}
	if (countBuf && !noCountBuf) {
		cmdEncoder->observeIndirectCount(enc, countBuf, countOfst, maxDrawCount, false);
		cmdEncoder->observeIndirectArgs(enc, srcBuf, srcOfst, srcStride, argWords,
										countBuf, countOfst, maxDrawCount, false);
	}
}

static const MVKMTLBufferAllocation* encodeClampIndirectDrawCount(MVKCommandEncoder* cmdEncoder,
																  id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride,
																  id<MTLBuffer> countBuf, VkDeviceSize countOfst,
																  uint32_t maxDrawCount, uint32_t argWordsAndFlags,
																  uint32_t outWords = 0) {
	const uint32_t argWords = argWordsAndFlags & kMVKClampIndirectArgWordsMask;
	const bool noCountBuf = (argWordsAndFlags & kMVKClampIndirectFlagNoCountBuf) != 0u;
	if ( !srcBuf || (!noCountBuf && !countBuf) ) { return nullptr; }
	if (maxDrawCount > kMVKMaxIndirectDrawCount) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
								"An indirect draw-count command's maxDrawCount (%u) exceeds the supported maximum (%u).",
								maxDrawCount, kMVKMaxIndirectDrawCount);
		return nullptr;
	}
	id<MTLComputePipelineState> cps =
		cmdEncoder->getCommandEncodingPool()->getCmdClampIndirectDrawCountMTLComputePipelineState();
	if ( !cps ) { return nullptr; }
	const uint32_t effOutWords = outWords ? outWords : argWords;
	uint32_t tempStride = effOutWords * (uint32_t)sizeof(uint32_t);
	// Private: the temp is written by this compute kernel and read by the render draw, both GPU-side
	// (hazard-tracked across the compute->render transition, like MVKCmdDrawIndirectByteCount's temp).
	const MVKMTLBufferAllocation* tempBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)maxDrawCount * tempStride, true);
	if ( (!tempBuff || tempBuff->isEmergency()) && !MVKCommandEncoder::mvkAllocTestNoOOMSkip() ) {
		// getTempMTLBuffer() already latched VK_ERROR_OUT_OF_DEVICE_MEMORY and _oomSkipRestOfPass.
		return nullptr;
	}

	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> enc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
	mvkEncodeClampDispatch(cmdEncoder, enc, tempBuff, srcBuf, srcOfst, srcStride, countBuf, countOfst, maxDrawCount, argWordsAndFlags);
	// Leave _mtlComputeEncoder open with kMVKCommandUseDrawIndirectConvertBuffers (stage Vertex):
	// the caller's restartMetalRenderPassIfNeeded() -> restartInternalMetalRenderPass() harvests
	// _mtlComputeEncoderStageMask, closes encoding once, and records setInternalRestartBarriers once.
	return tempBuff;
}


#pragma mark -
#pragma mark MVKCmdDrawIndirectByteCount

VkResult MVKCmdDrawIndirectByteCount::setContent(MVKCommandBuffer* cmdBuff,
												 uint32_t instanceCount,
												 uint32_t firstInstance,
												 VkBuffer counterBuffer,
												 VkDeviceSize counterBufferOffset,
												 uint32_t counterOffset,
												 uint32_t vertexStride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)counterBuffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased());
	_counterMTLBuffer = mvkBuffer->getMTLBuffer();
	_counterMTLBufferOffset = mvkBuffer->getMTLBufferOffset() + counterBufferOffset;
	_counterOffset = counterOffset;
	_vertexStride = vertexStride;
	_instanceCount = instanceCount;
	_firstInstance = firstInstance;
	if (instanceCount > 0u && vertexStride > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

void MVKCmdDrawIndirectByteCount::encode(MVKCommandEncoder* cmdEncoder) {
	if (cmdEncoder->shouldSkipOOMOrFailedRenderPass()) { return; }
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }
	// A zero vertex stride would divide by zero (the kernel guards it, but the draw would be
	// meaningless): the spec requires vertexStride > 0, so refuse rather than emit a garbage draw.
	if (_vertexStride == 0) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndirectByteCountEXT(): vertexStride must be non-zero.");
		return;
	}

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();

	// Transform feedback: a ByteCount draw inside an active capture window (the dEQP backward_dependency
	// shape — D3D DrawAuto while streaming out) must CAPTURE as well as draw. The plain-path
	// capture machinery can follow it because the byte accounting moves GPU-side
	// (cmdXfbByteCountBuildParams); GS/tess pipelines keep their existing behavior. Validate
	// BEFORE any encoding so a reject never leaves partial work.
	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	bool xfbCapture = pipeline->isXfbPipeline() && !pipeline->isGeometryPipeline() &&
					  !pipeline->isTessellationPipeline() && cmdEncoder->getXfbState().isActive;
	if (xfbCapture) {
		MVKGSGatherMode xfbGatherMode = kMVKGSGatherNone;
		if ( !mvkValidateXfbDraw(cmdEncoder, pipeline, false, "vkCmdDrawIndirectByteCountEXT", xfbGatherMode) ) { return; }
		if (xfbGatherMode != kMVKGSGatherNone) {
			// The strip/fan primitive-order expansion sizes its index stream from a CPU-known
			// vertex count; this draw's count is GPU-side. Structured reject, never garbage.
			cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawIndirectByteCountEXT(): strip and fan topologies are not supported with transform feedback (the primitive-order expansion needs a CPU-known vertex count).");
			return;
		}
		if ( !cmdEncoder->promoteXfbCountersToGPU() ) { return; }
	}

	id<MTLComputePipelineState> convertCPS = cmdEncoder->getCommandEncodingPool()->getCmdDrawIndirectByteCountConvertMTLComputePipelineState();
	if ( !convertCPS ) {
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that converts a transform-feedback byte count to draw arguments.");
		return;
	}

	// The byte count only exists GPU-side, so a compute prepass turns it into the indirect
	// draw-primitives args the base MVKCmdDrawIndirect then draws (a single indirect draw).
	uint32_t indirectStride = sizeof(MTLDrawPrimitivesIndirectArguments);
	auto* tempIndirectBuff = cmdEncoder->getTempMTLBuffer(indirectStride, true);

	cmdEncoder->encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(mtlConvertEncoder, convertCPS);
	state.bindBuffer(mtlConvertEncoder, _counterMTLBuffer, _counterMTLBufferOffset, 0);
	state.bindBuffer(mtlConvertEncoder, tempIndirectBuff->_mtlBuffer, tempIndirectBuff->_offset, 1);
	struct { uint32_t counterOffset, vertexStride, instanceCount, firstInstance; } convertParams = {
		_counterOffset, _vertexStride, _instanceCount, _firstInstance,
	};
	state.bindStructBytes(mtlConvertEncoder, &convertParams, 2);
	[mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

	if (xfbCapture) {
		auto& xfbState = cmdEncoder->getXfbState();
		auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

		// Capture budget: records that could ever land in the bound windows (a window bounds what
		// the whole-vertex guard stores, so clamping the DISPATCH to it is unobservable), capped by
		// the worst-case temp-buffer policy the other indirect paths use. Ceil the per-instance
		// vertex bound so a budget that doesn't divide evenly never starves a fitting record row.
		uint32_t vtxOutRecordBytes = 4 * dvcLimits.maxVertexOutputComponents;
		uint32_t budgetRecs = std::min(kMVKMaxDrawIndirectVertexCount, (uint32_t)((64u * MEBI) / std::max(vtxOutRecordBytes, 1u)));
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			uint32_t stride = pipeline->getXfbStride(xfbBuff);
			if ( !stride ) { continue; }
			budgetRecs = uint32_t(std::min<VkDeviceSize>(budgetRecs, mvkXfbCapacity(xfbState.buffers[xfbBuff], stride) / stride));
		}
		uint32_t budgetVerts = _instanceCount ? mvkCeilingDivide(budgetRecs, _instanceCount) : 0;

		// Build-params + capture-args dispatch (mvkEncodeXfbPreDraw's ByteCount sibling; same
		// MUST-run-before-finalizeDrawState contract). The stream-query fields mirror the direct
		// VS-capture case; the per-instance vertex count is GPU-derived in the kernel.
		auto* capArgsBuff = cmdEncoder->getTempMTLBuffer(9 * sizeof(uint32_t), true);
		if ( !capArgsBuff ) {
			cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the capture dispatch arguments for a transform-feedback byte-count draw.");
			return;
		}
		uint32_t strides[kMVKMaxTransformFeedbackBuffers];
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			strides[xfbBuff] = pipeline->getXfbStride(xfbBuff);
		}
		bool queryActive = (xfbState.queryResultsBuffer != nil);
		uint32_t queryVertsPerPrim = queryActive ? mvkXfbVertsPerPrimitive(cmdEncoder->getVkGraphics().getVkPrimitiveTopology()) : 0;
		id<MTLComputePipelineState> vtxState = pipeline->getTessVertexStageState(useLowered);
		if (!vtxState || vtxState.threadExecutionWidth == 0) {
			cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "Could not resolve the vertex capture compute pipeline for a transform-feedback byte-count draw.");
			return;
		}
		id<MTLComputeCommandEncoder> mtlBuildEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		if ( !cmdEncoder->encodeXfbByteCountBuildParams(mtlBuildEncoder, strides,
														queryVertsPerPrim, _instanceCount,
														_counterMTLBuffer, _counterMTLBufferOffset,
														_counterOffset, _vertexStride,
														_instanceCount, _firstInstance,
														budgetVerts, (uint32_t)vtxState.threadExecutionWidth,
														capArgsBuff) ) { return; }

		// The capture dispatch: the direct path's vertex-stage encode with the stage-in region and
		// threadgroup counts read from the args the build dispatch just wrote.
		cmdEncoder->_isIndexedDraw = false;
		cmdEncoder->finalizeDrawState(kMVKGraphicsStageVertex);
		if ( !pipeline->hasValidMTLPipelineStates(useLowered) ) { return; }
		id<MTLComputeCommandEncoder> mtlCapEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		if (pipeline->needsVertexOutputBuffer()) {
			auto* vtxOutBuff = cmdEncoder->getTempMTLBuffer(size_t(budgetVerts) * std::max(_instanceCount, 1u) * vtxOutRecordBytes, true);
			if ( !vtxOutBuff ) {
				cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the vertex output buffer for a transform-feedback byte-count draw.");
				return;
			}
			[mtlCapEncoder setBuffer: vtxOutBuff->_mtlBuffer
							  offset: vtxOutBuff->_offset
							 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::Output]];
		}
		if (pipeline->needsDrawIdBuffer()) {
			auto* tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(sizeof(uint32_t));
			memset([tempDrawIDBuff->_mtlBuffer contents], 0, sizeof(uint32_t));
			[mtlCapEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
							  offset: tempDrawIDBuff->_offset
							 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex, useLowered).ids[MVKImplicitBuffer::DrawId]];
		}
		mvkEncodeXfbCaptureBindings(cmdEncoder, mtlCapEncoder, pipeline, 0, _instanceCount);
		// The belt-and-braces max region, then the GPU-side one (the tess indirect pattern).
		[mtlCapEncoder setStageInRegion: MTLRegionMake2D(0, _firstInstance, budgetVerts, _instanceCount)];
		[mtlCapEncoder setStageInRegionWithIndirectBuffer: capArgsBuff->_mtlBuffer
									 indirectBufferOffset: capArgsBuff->_offset];
		cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, kMVKGraphicsStageVertex, pipeline, _firstInstance);
		[mtlCapEncoder dispatchThreadgroupsWithIndirectBuffer: capArgsBuff->_mtlBuffer
										 indirectBufferOffset: capArgsBuff->_offset + 6 * sizeof(uint32_t)
										threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
		// The capture ran on a compute encoder, which ended the render pass; restart it for the
		// raster part the base encode draws next.
		cmdEncoder->restartInternalMetalRenderPass();
	}

	// Hand the generated args to the base indirect draw as one draw. The convert-written temp buffer
	// is hazard-tracked, so the render draw that reads it is ordered after this compute prepass.
	// _xfbCaptureEncoded is set UNCONDITIONALLY: command objects are pooled, so a stale true from a
	// prior encode must not leak into a non-capturing reuse (it would skip a tess vertex stage).
	_mtlIndirectBuffer = tempIndirectBuff->_mtlBuffer;
	_mtlIndirectBufferOffset = tempIndirectBuff->_offset;
	_mtlIndirectBufferStride = indirectStride;
	_drawCount = 1;
	_directCmdFirstInstance = _firstInstance;
	_xfbCaptureEncoded = xfbCapture;
	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
	MVKCmdDrawIndirect::encodeLoop(cmdEncoder);
}


#pragma mark -
#pragma mark MVKCmdDrawIndirectCount

VkResult MVKCmdDrawIndirectCount::setContent(MVKCommandBuffer* cmdBuff,
											 VkBuffer buffer,
											 VkDeviceSize offset,
											 VkBuffer countBuffer,
											 VkDeviceSize countBufferOffset,
											 uint32_t maxDrawCount,
											 uint32_t stride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	MVKBuffer* mvkCountBuffer = (MVKBuffer*)countBuffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased()) ||
							  (mvkCountBuffer && mvkCountBuffer->isSparseAliased());
	_appIndirectBuffer = mvkBuffer->getMTLBuffer();
	_appIndirectBufferOffset = mvkBuffer->getMTLBufferOffset() + offset;
	_appIndirectBufferEnd = mvkBuffer->getMTLBufferOffset() + mvkBuffer->getByteCount();
	_appIndirectStride = stride;
	_countMTLBuffer = mvkCountBuffer->getMTLBuffer();
	_countMTLBufferOffset = mvkCountBuffer->getMTLBufferOffset() + countBufferOffset;
	_maxDrawCount = maxDrawCount;
	if (maxDrawCount > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

// bounds for the ICB fast paths: below the min the
// CPU loop is cheaper than the ICB reset+encode round trip; above the max the pooled ICB
// memory (~692 B/command) is not worth holding — the loop (budget-capped at 2^20) covers the
// rest. mvkICBCountInRange is the ONE bounds predicate shared by the mesh AND plain paths
// (review fix: the mesh branch used to re-inline it — a bounds tuning applied to one path
// ICB count bounds live in MVKCommandBuffer.h (kMVKICBMinDrawCount=64 .. kMVKICBMaxDrawCount=2^20
// across K=1..16 chunks of <= 65,536). Both plain/indexed and mesh gates call mvkICBCountInRange.
static bool mvkICBCountInRange(uint32_t maxDrawCount) {
	return maxDrawCount > kMVKICBMinDrawCount && maxDrawCount <= kMVKICBMaxDrawCount;
}

#pragma mark Indirect-count draw state, ICB gate, prep halves

// The encoder state a plain/indexed indirect-count draw's ICB eligibility AND its GPU-encoded ICB
// commands depend on. ONE struct read two ways: captured LIVE from the encoder at draw time
// (mvkCaptureCountDrawState) and PREDICTED by the prep hoist's look-ahead over the render pass
// (mvkPlanIndirectCountPrep tracks the same fields command by command). Every predicate below
// takes this struct, never the encoder, so the two readings cannot drift apart: what the plan
// bakes is exactly what the draw verifies.
struct MVKCountDrawState {
	MVKGraphicsPipeline* pipeline = nullptr;
	MVKIndexMTLBufferBinding ib = {};	// mtlBuffer nil = nothing bound
	MVKRenderStateData dyn = {};		// the DYNAMIC render-state values (the encoder's _renderState)
	bool ibUnknown = false;				// look-ahead saw a null-VkBuffer bind: encode substitutes an unpredictable placeholder
	MVKSamplerLoweringSlot loweringSlot = MVKSamplerLoweringSlot::Primary;
	VkPrimitiveTopology dynamicVkPrimitiveTopology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;

	// pickRenderState() equivalents: the dynamic value when the pipeline marks the state dynamic, else the pipeline's static value.
	uint8_t primType() const {
		return pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology) ? dyn.primitiveType : pipeline->getStaticStateData().primitiveType;
	}
	MVKPolygonMode polygonMode() const {
		return pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PolygonMode) ? dyn.polygonMode : pipeline->getStaticStateData().polygonMode;
	}
	uint8_t provokingVertexMode() const {
		return pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::ProvokingVertexMode) ? dyn.provokingVertexMode : pipeline->getStaticStateData().provokingVertexMode;
	}
};

static MVKCountDrawState mvkCaptureCountDrawState(MVKCommandEncoder* cmdEncoder) {
	const MVKVulkanGraphicsCommandEncoderState& vk = cmdEncoder->getVkGraphics();
	MVKCountDrawState st;
	st.pipeline = vk._pipeline;
	st.ib = vk._indexBuffer;
	st.dyn = vk._renderState;
	st.loweringSlot = cmdEncoder->drawSamplerLoweringSlot();
	st.dynamicVkPrimitiveTopology = vk._dynamicVkPrimitiveTopology;
	return st;
}

// whether a plain/indexed indirect-count draw may take the ICB fast path. Only the
// no-adjustment class is eligible; the pipeline-shape half of that classification lives in
// MVKGraphicsPipeline::takesPlainIndirectDrawPath (update THAT predicate when a new emulated
// stage or per-draw adjustment lands — review fix for gate/loop drift). Encoder-level
// conditions stay here: multiview folds views into instance counts, the fan/adjacency rewrite
// re-indexes (tracked both statically and via dynamic topology), and polygon-mode POINT is
// excluded because finalizeDrawState remaps the loop path's primitive type to Point for it
// (MVKCommandEncoderState.mm special handling) — a GPU-baked ICB command cannot follow that
// remap (review fix; the picked topology type is loop-identical for every other polygon mode).
// The indexed variant additionally needs a bound, non-uint8, KNOWN index buffer (uint8 keeps
// the loop path, which converts it; an unknown binding is the look-ahead's null-buffer case).
// True when pooled draw ICBs are allocated with icbDesc.supportRayTracing = YES
// (see mvkAcquirePooledICB in MVKCommandEncodingPool.mm). MVKDevice::initMetalFeatures() already
// sets accelerationStructures = _mtlDevice.supportsRaytracing && residencySets, so this hot-path
// predicate needs zero Objective-C message sends or repeated @available checks.
static bool mvkICBPoolSupportsRayTracing(MVKGraphicsPipeline* pipeline) {
	return pipeline && mvkICBPoolSupportsRayTracing(pipeline->getMetalFeatures());
}

static bool mvkCanUseICBForPlainCountDraw(const MVKCountDrawState& st, bool isMultiview,
										  bool disableIndirectCountICB,
										  const MVKConfiguration& cfg, uint32_t maxDrawCount,
										  uint32_t srcStride, bool indexed) {
	// ⚠ Each exclusion below carries its mvkICBTestForceEligible(<n>) index; the numbering is
	// part of the eligibility gate's contract (see the knob's comment above). Inserting a new exclusion
	// takes the NEXT free index rather than renumbering, or every gate silently re-aims.
	if (disableIndirectCountICB && !mvkICBTestForceEligible(1)) { return false; }
	if ( !mvkICBCountInRange(maxDrawCount) && !mvkICBTestForceEligible(2) ) { return false; }
	auto* pipeline = st.pipeline;
	if ( !pipeline || (!pipeline->plainPSOSupportsICB(st.loweringSlot) && !mvkICBTestForceEligible(3)) ) { return false; }
	if ( !pipeline->takesPlainIndirectDrawPath() && !mvkICBTestForceEligible(4) ) { return false; }
	VkPrimitiveTopology effVkTopo = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology)
		? st.dynamicVkPrimitiveTopology : pipeline->getVkPrimitiveTopology();
	if ((effVkTopo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || mvkGetAdjacencyMode(effVkTopo) != 0) && !mvkICBTestForceEligible(5)) { return false; }
	if (isMultiview && !mvkICBTestForceEligible(6)) { return false; }
	if (st.polygonMode() == MVKPolygonMode::Point && !mvkICBTestForceEligible(7)) { return false; }
	if (indexed && (st.ibUnknown || !st.ib.mtlBuffer || st.ib.vkIndexType == VK_INDEX_TYPE_UINT8) && !mvkICBTestForceEligible(8)) { return false; }
#if MVK_USE_METAL_PRIVATE_API
	// The private-API rewrites are unverified against ICB draw commands. Keyed on the RUNTIME
	// config (the sanitize path's convention — review fix): indexed draws (restart-disable
	// sanitize, raw uint8) and provoking-vertex-LAST (encoder-level private state that applies
	// to non-indexed draws too) keep the loop until vertex-input harmonization covers the
	// ICB compositions.
	if (cfg.useMetalPrivateAPI) {
		if (indexed) { return false; }
		if (st.provokingVertexMode() == MTLProvokingVertexModeLast) { return false; }
	}
#else
	(void)cfg;
#endif
	if (maxDrawCount > 1 && (srcStride & 3u) != 0 && !mvkICBTestForceEligible(9)) { return false; }
	if (pipeline->usesRayQuery() && !mvkICBPoolSupportsRayTracing(pipeline) && !mvkICBTestForceEligible(11)) { return false; }
	return true;
}

// The live-encoder reading of the gate (the per-draw path and the hoisted draw's verification).
static bool mvkCanUseICBForPlainCountDraw(MVKCommandEncoder* cmdEncoder, uint32_t maxDrawCount,
										  uint32_t srcStride, bool indexed) {
	return mvkCanUseICBForPlainCountDraw(mvkCaptureCountDrawState(cmdEncoder), cmdEncoder->getSubpass()->isMultiview(),
										 cmdEncoder->getDevice()->disableIndirectCountICB(),
										 cmdEncoder->getMVKConfig(), maxDrawCount, srcStride, indexed);
}

// The GPU half of an ICB draw's prep — ONE compute dispatch that resets every slot of the pooled
// ICB and encodes min(*count, maxDrawCount) commands + the execution range — shared by the
// per-draw path and the prep hoist (which batches every pass's builds on one compute encoder).
// It does not touch the render pass; the caller owns encoder switching.
//
// ⚠ STALE-SLOT CONTRACT:
// this ICB is POOLED at pow2 capacity (mvkAcquirePooledICB) and comes back from the pool still
// holding the previous use's GPU-encoded commands — for the indexed plain path that includes
// baked index-buffer gpuAddresses of buffers that may since have been freed. Every slot of the
// FULL capacity (icb.size) must be reset on every use, not just [0, maxDrawCount): slots past
// maxDrawCount are otherwise kept unexecuted only by the encode kernels' execRange clamp
// (MVKCommandPipelineStateFactoryShaderSource.h, MVKICBExecRange contract), and a safety
// property held by one GPU-side clamp alone is one refactor away from freed-memory draws.
//
// previously that reset was a separate blit resetCommandsInBuffer per draw. The perf
// profile ( step 3a) measured those ~18 commands/frame at 2.0-2.2 ms
// of GPU idle — per-COMMAND overhead (median 43 us gap between two resets), not per-byte
// (tests: the whole full-capacity reset is ~3.5 us at the worst
// constructible shape). So the reset now happens INSIDE the encode kernels: the dispatch below
// covers the ICB's full capacity, and every thread calls render_command::reset() on its slot
// before the count / zero-draw early-outs (kernel-side comment at MVKICBSlotParams). Zero blit
// resets, one fewer encoder and blit->compute transition per pass, stale-slot clearing preserved by
// construction. MVK_ICB_TEST_SKIP_TAIL_RESET makes
// tail threads (>= count) return WITHOUT resetting so fault-injection tests can verify the hazard is
// real and detectable.
static NSUInteger mvkICBChunkSlotStride(MVKCommandEncoder* cmdEncoder) {
	return std::max<NSUInteger>(cmdEncoder->getMetalFeatures().mtlBufferAlignment, 256);
}

// Must match EncodeMeshDrawsICBParams in MVKCommandPipelineStateFactoryShaderSource.h.
struct MVKMeshICBBuildParamsCPU {
	uint32_t srcStride, maxDrawCount, objThreads[3], meshThreads[3], flags;
};
static_assert(sizeof(MVKMeshICBBuildParamsCPU) == 36 && alignof(MVKMeshICBBuildParamsCPU) == 4,
              "MVKMeshICBBuildParamsCPU ABI mismatch with EncodeMeshDrawsICBParams");

static bool mvkEncodeICBBuildChunk(MVKCommandEncoder* cmdEncoder, id<MTLComputeCommandEncoder> enc,
								   id<MTLComputePipelineState> cps, id<MTLIndirectCommandBuffer> icb,
								   bool isMesh,
								   const MVKMTLBufferAllocation* rangeBuff, const MVKMTLBufferAllocation* icbRefBuff,
								   uint32_t chunkIdx, uint32_t slotIdx, NSUInteger slotStride,
								   const void* pParams, size_t paramsSize,
								   id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride,
								   id<MTLBuffer> countBuf, VkDeviceSize countOfst, uint32_t maxDrawCount,
								   const MVKIndexMTLBufferBinding* pIBB) {
	NSUInteger slotByteOffset = (NSUInteger)slotIdx * slotStride;
	*(uint64_t*)((char*)icbRefBuff->getContents() + slotByteOffset) = icb.gpuResourceID._impl;
	uint32_t drawOffset = chunkIdx * kMVKICBChunkCapacity;
	uint32_t rem = maxDrawCount - drawOffset;
	uint32_t chunkMaxDraws = std::min(kMVKICBChunkCapacity, rem);
	// Must match MVKICBSlotParams in MVKCommandPipelineStateFactoryShaderSource.h.
	struct { uint32_t capacity, testSkipTailReset, drawOffset, chunkMaxDraws; } slots = {
		(uint32_t)icb.size, mvkICBTestSkipTailReset() ? 1u : 0u, drawOffset, chunkMaxDraws
	};
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(enc, cps);
	state.bindBuffer(enc, srcBuf, srcOfst, 0);
	state.bindBuffer(enc, countBuf ? countBuf : srcBuf, countBuf ? countOfst : srcOfst, 1);
	state.bindBuffer(enc, rangeBuff->_mtlBuffer, rangeBuff->_offset + slotByteOffset, 2);
	state.bindBuffer(enc, icbRefBuff->_mtlBuffer, icbRefBuff->_offset + slotByteOffset, 3);
	if (isMesh) {
		// Mesh ICB rangeBuff is MTLStorageModeShared (matching icbRefBuff): CPU zeroes anyOverCap
		// (~2 ns) before dispatch so the <1M fast path executes 0 atomic stores on GPU.
		auto* dualCPU = (MVKMeshICBDualRangesCPU*)((char*)rangeBuff->getContents() + slotByteOffset);
		dualCPU->anyOverCap = 0u;
		const MVKMeshICBBuildParamsCPU& meshParams = *(const MVKMeshICBBuildParamsCPU*)pParams;
		const bool adaptiveDual = (meshParams.flags & kMVKMeshICBFlagAdaptiveDualRange) != 0u;
		state.bindBytes(enc, &meshParams, sizeof(meshParams), 4);
		state.bindBytes(enc, &slots, sizeof(slots), 6);
		[enc useResource: icb usage: MTLResourceUsageWrite];
		// 1-slot/thread dispatch across full pooled capacity (0 loops, 0 TG mem, 0 barriers).
		if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
			[enc dispatchThreads: MTLSizeMake(slots.capacity, 1, 1)
		   threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
		} else {
			[enc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(slots.capacity, cps.threadExecutionWidth), 1, 1)
				threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
		}
		return adaptiveDual;
	}
	state.bindBytes(enc, pParams, paramsSize, 4);
	if (pIBB) { state.bindBuffer(enc, pIBB->mtlBuffer, pIBB->offset, 5); }
	state.bindBytes(enc, &slots, sizeof(slots), 6);
	[enc useResource: icb usage: MTLResourceUsageWrite];
	// The dispatch covers the pooled CAPACITY, not chunkMaxDraws: the tail threads are the reset.
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[enc dispatchThreads: MTLSizeMake(slots.capacity, 1, 1)
			threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	} else {
		[enc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(slots.capacity, cps.threadExecutionWidth), 1, 1)
				 threadsPerThreadgroup: MTLSizeMake(cps.threadExecutionWidth, 1, 1)];
	}
	return false;
}

static void mvkEncodeFinalizeMeshICBDualRanges(MVKCommandEncoder* cmdEncoder, id<MTLComputeCommandEncoder> enc,
											   id<MTLComputePipelineState> finalizeCPS,
											   const MVKMTLBufferAllocation* rangeBuff,
											   uint32_t slotBase, uint32_t chunkCount, NSUInteger slotStride) {
	if (!finalizeCPS || !rangeBuff || chunkCount == 0) { return; }
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	uint32_t stride32 = (uint32_t)slotStride;
	state.bindPipeline(enc, finalizeCPS);
	state.bindBuffer(enc, rangeBuff->_mtlBuffer, rangeBuff->_offset + (NSUInteger)slotBase * slotStride, 0);
	state.bindStructBytes(enc, &stride32, 1);
	state.bindStructBytes(enc, &chunkCount, 2);
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[enc dispatchThreads: MTLSizeMake(chunkCount, 1, 1)
	   threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	} else {
		[enc dispatchThreadgroups: MTLSizeMake(chunkCount, 1, 1)
			threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	}
}

// Fault-injection test hook: stomp the kernel-written execution
// range with {0, capacity, 0, 0} from a blit AFTER the build dispatch, simulating the clamp
// regression the stale-slot contract guards against while zeroing companionRange (+8) so
// dual-range mesh ICBs execute once on mainPSO.
static void mvkEncodeICBTestForcedRange(MVKCommandEncoder* cmdEncoder, id<MTLBlitCommandEncoder> testBlit,
										id<MTLIndirectCommandBuffer> icb, const MVKMTLBufferAllocation* rangeBuff,
										uint32_t slotIdx, NSUInteger slotStride) {
	const MVKMTLBufferAllocation* forcedRange = cmdEncoder->getTempMTLBuffer(4 * sizeof(uint32_t));
	if ( !forcedRange || forcedRange->isEmergency() ) { return; }
	uint32_t* pForced = (uint32_t*)forcedRange->getContents();
	pForced[0] = 0;
	pForced[1] = (uint32_t)icb.size;
	pForced[2] = 0;
	pForced[3] = 0;
	[testBlit copyFromBuffer: forcedRange->_mtlBuffer
				sourceOffset: forcedRange->_offset
					toBuffer: rangeBuff->_mtlBuffer
		   destinationOffset: rangeBuff->_offset + (NSUInteger)slotIdx * slotStride
						size: 4 * sizeof(uint32_t)];
}

// VUID-vkCmdDrawMeshTasksIndirectEXT-drawCount-07089 physical MTLBuffer extent validation:
// checks (drawCount - 1) * stride + 12 B fits inside mtlBuf at ofst (used for !hasCount and forceMax ONLY;
// never applied to hasCount maxDrawCount per VUID-07096, which bounds only *countBuffer draws).
static inline bool mvkMeshIndirectBufferExtentValid(id<MTLBuffer> mtlBuf,
													VkDeviceSize ofst,
													uint32_t stride,
													uint32_t drawCount) {
	if (drawCount == 0u) { return true; }
	const uint64_t minCmdBytes = sizeof(VkDrawMeshTasksIndirectCommandEXT); // 12 B
	const uint64_t totalSpan = (drawCount > 1u)
		? (uint64_t)(drawCount - 1u) * stride + minCmdBytes
		: minCmdBytes;
	return mtlBuf && ofst <= mtlBuf.length && totalSpan <= (mtlBuf.length - ofst);
}

static uint64_t mvkHoistStatsPeriod();

// Dual-range route observer (MVK_DEBUG_HOIST_STATS=1 only): copies the 4 finalized uint32_t
// range words ({fastNativeRange, companionRange}) per chunk out of private rangeBuff on the
// already-open compute encoder into a dedicated non-pooled MTLResourceStorageModeShared buffer,
// tracked with beginAsyncCompletion()/endAsyncCompletion() so vkDestroyDevice drains every line
// deterministically with zero pooled-slice reuse hazards and zero change to rangeBuff storageMode.
static void mvkObserveP04DualRanges(MVKCommandEncoder* cmdEncoder, id<MTLComputeCommandEncoder> enc,
									const MVKMTLBufferAllocation* rangeBuff, uint32_t rangeSlotBase,
									uint32_t chunkCount, NSUInteger slotStride, bool needsBarrier) {
	if (mvkHoistStatsPeriod() == 0 || !enc || !cmdEncoder->_mtlCmdBuffer || !rangeBuff || chunkCount == 0u) { return; }
	id<MTLComputePipelineState> copyCPS = cmdEncoder->getCommandEncodingPool()->getCmdCopyBufferBytesMTLComputePipelineState();
	if ( !copyCPS ) { return; }
	id<MTLBuffer> obsRB = [cmdEncoder->getMTLDevice() newBufferWithLength: (NSUInteger)chunkCount * 4u * sizeof(uint32_t)
																  options: MTLResourceStorageModeShared];
	if ( !obsRB ) { return; }
	if (needsBarrier && enc.dispatchType == MTLDispatchTypeConcurrent) {
		[enc memoryBarrierWithScope: MTLBarrierScopeBuffers];
	}
	typedef struct { uint32_t srcOffset, dstOffset, size; } MVKP04ObsCopyInfo;
	const MVKP04ObsCopyInfo copyInfo = { 0u, 0u, (uint32_t)(4u * sizeof(uint32_t)) };
	MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
	state.bindPipeline(enc, copyCPS);
	state.bindStructBytes(enc, &copyInfo, 2);
	for (uint32_t c = 0u; c < chunkCount; c++) {
		state.bindBuffer(enc, rangeBuff->_mtlBuffer, rangeBuff->_offset + (NSUInteger)(rangeSlotBase + c) * slotStride, 0);
		state.bindBuffer(enc, obsRB, (NSUInteger)c * (4u * sizeof(uint32_t)), 1);
		[enc dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	}
	MVKDevice* mvkDev = cmdEncoder->getDevice();
	cmdEncoder->beginAsyncCompletion();
	[cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) {
		const uint32_t* words = (const uint32_t*)obsRB.contents;
		if (words) {
			for (uint32_t c = 0u; c < chunkCount; c++) {
				fprintf(stderr, "P04RANGE chunk=%u fast=%u comp=%u\n",
						c, words[c * 4u + 1u], words[c * 4u + 3u]);
			}
			fflush(stderr);
		}
		mvkDev->endAsyncCompletion();
	}];
	// Under -fno-objc-arc, addCompletedHandler: Block_copy retains obsRB (+1 -> +2) and
	// Block_release releases it when the block frees (committed or uncommitted), so release
	// our local reference here for balanced MRR ownership with zero leaks on aborted CBs.
	[obsRB release];
}

// The execute half: on the LIVE render encoder (the caller has (re)started the pass as its path
// requires). Returns true when the draw is handled — including the "no pass to draw into" and
// invalid-pipeline early outs, which are handled-and-skipped exactly as the loop path skips them.
static bool mvkExecuteDrawsICBChunks(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
									 const id<MTLIndirectCommandBuffer>* icbs, uint32_t chunkCount,
									 const MVKMTLBufferAllocation* rangeBuff, uint32_t rangeSlotBase, NSUInteger slotStride,
									 const MVKIndexMTLBufferBinding* pIBB, MTLRenderStages icbStages,
									 id<MTLRenderPipelineState> overridePSO = nil,
									 bool isDualRange = false) {
	cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);
	if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return true; }	// handled: no pass to draw into
	// Loop-path parity (review fix): an invalid pipeline must abort the draw cleanly, not
	// execute the ICB against whatever PSO is stale on the restarted encoder.
	MVKSamplerLoweringSlot liveSlot = cmdEncoder->drawSamplerLoweringSlot();
	if ( !pipeline->hasValidMTLPipelineStates(liveSlot) ) { return true; }
	if (pIBB) {
		// ICB commands read the index buffer through a baked GPU address, not an encoder bind.
		[cmdEncoder->_mtlRenderEncoder useResource: pIBB->mtlBuffer
											 usage: MTLResourceUsageRead
											stages: MTLRenderStageVertex];
	}
	if (isDualRange && overridePSO != nil) {
		MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
		id<MTLRenderPipelineState> slotMainPSO = (subpass && subpass->isMultiview())
			? pipeline->getMultiviewPipelineState(subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()), liveSlot)
			: pipeline->getMainPipelineState(liveSlot);
		for (uint32_t c = 0; c < chunkCount; c++) {
			NSUInteger baseOfst = rangeBuff->_offset + (NSUInteger)(rangeSlotBase + c) * slotStride;
			[cmdEncoder->_mtlRenderEncoder useResource: icbs[c] usage: MTLResourceUsageRead stages: icbStages];
			// 1. Native mesh-only fast path (0 object TGs when all grids <= 1,048,575).
			if (slotMainPSO) {
				cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, slotMainPSO);
				[cmdEncoder->_mtlRenderEncoder executeCommandsInBuffer: icbs[c]
														indirectBuffer: rangeBuff->_mtlBuffer
												  indirectBufferOffset: baseOfst];
			}
			// 2. Object-stub companion fallback ({0, 0} hardware no-op when all grids <= 1,048,575).
			cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, overridePSO);
			[cmdEncoder->_mtlRenderEncoder executeCommandsInBuffer: icbs[c]
													indirectBuffer: rangeBuff->_mtlBuffer
											  indirectBufferOffset: baseOfst + 2u * sizeof(uint32_t)];
		}
		return true;
	}
	if (overridePSO) {
		cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, overridePSO);
	}
	for (uint32_t c = 0; c < chunkCount; c++) {
		[cmdEncoder->_mtlRenderEncoder useResource: icbs[c] usage: MTLResourceUsageRead stages: icbStages];
		[cmdEncoder->_mtlRenderEncoder executeCommandsInBuffer: icbs[c]
												indirectBuffer: rangeBuff->_mtlBuffer
										  indirectBufferOffset: rangeBuff->_offset + (NSUInteger)(rangeSlotBase + c) * slotStride];
	}
	return true;
}

// shared ICB encode body. Acquires K = 1..16 pooled ICB chunks of <= 65,536 draws,
// dispatches one build compute kernel per chunk, records indirect count/args observation ONCE per
// Vulkan draw, then restarts the render pass and executes chunks 0..K-1 in order. Returns false on
// any pooled-resource failure (returning all already-acquired ICBs synchronously with zero leaks).
static bool mvkEncodeDrawsICBCommon(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
									id<MTLComputePipelineState> cps, bool isMesh,
									const void* pParams, size_t paramsSize,
									id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride, uint32_t argWords,
									id<MTLBuffer> countBuf, VkDeviceSize countOfst, uint32_t maxDrawCount,
									const MVKIndexMTLBufferBinding* pIBB, MTLRenderStages icbStages,
									id<MTLRenderPipelineState> overridePSO = nil,
									bool isDualRange = false) {
	if ( !cps || !srcBuf ) { return false; }
	uint32_t chunkCount = mvkCeilingDivide(maxDrawCount, kMVKICBChunkCapacity);
	if (chunkCount == 0 || chunkCount > kMVKICBMaxChunks) { return false; }
	id<MTLComputePipelineState> finalizeCPS = nil;
	if (isMesh && isDualRange) {
		finalizeCPS = cmdEncoder->getCommandEncodingPool()->getCmdFinalizeMeshICBDualRangesMTLComputePipelineState();
		if ( !finalizeCPS ) { return false; }
	}
	NSUInteger slotStride = mvkICBChunkSlotStride(cmdEncoder);
	const MVKMTLBufferAllocation* rangeBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)chunkCount * slotStride, !isMesh);
	const MVKMTLBufferAllocation* icbRefBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)chunkCount * slotStride);
	if ( !rangeBuff || rangeBuff->isEmergency() || !icbRefBuff || icbRefBuff->isEmergency() ) { return false; }
	id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks] = {};
	uint32_t gotChunks = 0;
	if ( !cmdEncoder->getTempDrawsICBs(maxDrawCount, isMesh, icbs, gotChunks) || gotChunks != chunkCount ) { return false; }

	cmdEncoder->encodeStoreActions(true);
	const bool allowConcurrentChunks = isMesh && (chunkCount > 1u);
	id<MTLComputeCommandEncoder> enc = cmdEncoder->getMTLComputeEncoder(
		allowConcurrentChunks ? kMVKCommandUseIndirectCountPrep : kMVKCommandUseDrawIndirectConvertBuffers,
		allowConcurrentChunks);
	bool anyNeedsFinalize = false;
	for (uint32_t c = 0; c < chunkCount; c++) {
		if (mvkEncodeICBBuildChunk(cmdEncoder, enc, cps, icbs[c], isMesh, rangeBuff, icbRefBuff, c, c, slotStride,
								   pParams, paramsSize, srcBuf, srcOfst, srcStride,
								   countBuf, countOfst, maxDrawCount, pIBB)) {
			anyNeedsFinalize = true;
		}
	}
	if (anyNeedsFinalize) {
		if (!finalizeCPS) {
			finalizeCPS = cmdEncoder->getCommandEncodingPool()->getCmdFinalizeMeshICBDualRangesMTLComputePipelineState();
		}
		if (enc.dispatchType == MTLDispatchTypeConcurrent) {
			[enc memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		mvkEncodeFinalizeMeshICBDualRanges(cmdEncoder, enc, finalizeCPS, rangeBuff, 0u, chunkCount, slotStride);
	}
	if (isMesh && isDualRange && overridePSO != nil) {
		mvkObserveP04DualRanges(cmdEncoder, enc, rangeBuff, 0u, chunkCount, slotStride, /*needsBarrier=*/true);
	}
	if (countBuf) {
		cmdEncoder->observeIndirectCount(enc, countBuf, countOfst, maxDrawCount, true);
		cmdEncoder->observeIndirectArgs(enc, srcBuf, srcOfst, srcStride, argWords,
										countBuf, countOfst, maxDrawCount, true);
	}
	if (mvkICBTestExecFullCapacity()) {
		id<MTLBlitCommandEncoder> testBlit = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
		for (uint32_t c = 0; c < chunkCount; c++) {
			mvkEncodeICBTestForcedRange(cmdEncoder, testBlit, icbs[c], rangeBuff, c, slotStride);
		}
	}
	cmdEncoder->restartInternalMetalRenderPass();
	return mvkExecuteDrawsICBChunks(cmdEncoder, pipeline, icbs, chunkCount, rangeBuff, 0u, slotStride, pIBB, icbStages, overridePSO, isDualRange);
}

// the plain/indexed ICB build's kernel + parameter block. Everything the plain
// encode kernel needs beyond the app buffers, derived from an explicit primitive type and index
// binding so the prep hoist can build it from PREDICTED state and the per-draw path from live
// state through one function.
struct MVKPlainICBBuild {
	id<MTLComputePipelineState> cps = nil;
	// Must match EncodeDrawsICBParams in MVKCommandPipelineStateFactoryShaderSource.h.
	struct Params { uint32_t srcStride, maxDrawCount, primType; MVKCountAdjustCPU countAdj; uint32_t hasCountBuffer; uint64_t maxIndexCount; } params = {};
	uint32_t argWords = 0;
};
static_assert(sizeof(MVKPlainICBBuild::Params) == 48 && alignof(MVKPlainICBBuild::Params) == 8,
              "MVKPlainICBBuild::Params ABI mismatch with EncodeDrawsICBParams");
static_assert(offsetof(MVKPlainICBBuild::Params, maxIndexCount) == 40,
              "MVKPlainICBBuild::Params::maxIndexCount offset mismatch");
static bool mvkPreparePlainICBBuild(MVKCommandEncoder* cmdEncoder, MVKPlainICBBuild& build,
									uint32_t srcStride, uint32_t maxDrawCount, uint8_t primType,
									const MVKIndexMTLBufferBinding* pIBB, uint32_t hasCountBuffer = 1u) {
	auto* pool = cmdEncoder->getCommandEncodingPool();
	build.cps = pIBB
		? pool->getCmdEncodeDrawsIndexedICBMTLComputePipelineState((MTLIndexType)pIBB->mtlIndexType)
		: pool->getCmdEncodeDrawsICBMTLComputePipelineState();
	if ( !build.cps ) { return false; }
	uint64_t maxIndexCount = 0;
	if (pIBB) {
		if (mvkICBTestNoIndexBoundClamp()) {
			maxIndexCount = ~0ull;
		} else if (pIBB->mtlBuffer) {
			const uint64_t mtlLen = (uint64_t)[pIBB->mtlBuffer length];
			const uint64_t mtlRem = (mtlLen > pIBB->offset) ? (mtlLen - pIBB->offset) : 0ull;
			const uint64_t boundBytes = std::min<uint64_t>(pIBB->size, mtlRem);
			const uint32_t elemShift = (pIBB->mtlIndexType == MTLIndexTypeUInt16) ? 1u : 2u;
			maxIndexCount = boundBytes >> elemShift;
		}
	}
	MVKCountAdjustCPU countAdj = hasCountBuffer ? mvkIndirectCountAdjust(maxDrawCount, 'i') : MVKCountAdjustCPU{};
	build.params = { srcStride, maxDrawCount, (uint32_t)primType, countAdj, hasCountBuffer, maxIndexCount };
	build.argWords = pIBB ? 5 : 4;
	return true;
}
static const MTLRenderStages kMVKPlainICBStages = MTLRenderStageVertex | MTLRenderStageFragment;

// plain/indexed wrapper — picks the kernel, the plain ICB pool, and the params.
// The primitive type is the dynamic-state-aware picker's, loop-identical for every case the
// gate admits (polygon-mode POINT, whose finalize-time remap it cannot follow, is gated out).
static bool mvkEncodePlainDrawsICB(MVKCommandEncoder* cmdEncoder,
								   id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride,
								   id<MTLBuffer> countBuf, VkDeviceSize countOfst, uint32_t maxDrawCount,
								   const MVKIndexMTLBufferBinding* pIBB) {
	MVKPlainICBBuild build;
	if ( !mvkPreparePlainICBBuild(cmdEncoder, build, srcStride, maxDrawCount,
								  cmdEncoder->getVkGraphics().pickRenderState(MVKRenderStateFlag::PrimitiveTopology).primitiveType,
								  pIBB, countBuf ? 1u : 0u) ) { return false; }
	return mvkEncodeDrawsICBCommon(cmdEncoder, cmdEncoder->getGraphicsPipeline(), build.cps, false,
								   &build.params, sizeof(build.params), srcBuf, srcOfst, srcStride, build.argWords,
								   countBuf, countOfst,
								   maxDrawCount, pIBB, kMVKPlainICBStages);
}

// Forward-placed mesh ICB helpers shared by mvkPlanIndirectCountPrep and MVKCmdDrawMeshTasksIndirectCount::encode.
struct MVKMeshICBBuild {
	id<MTLComputePipelineState> cps = nil;
	MVKMeshICBBuildParamsCPU params = {};
	MTLRenderStages icbStages = 0;
	bool adaptiveDualRange = false;
};
// True when any mesh-pipeline stage needs the per-draw gl_DrawID: those draws cannot ride an
// ICB (inherited encoder state is one value for EVERY command in the ICB, not per-draw).
static bool mvkMeshNeedsPerDrawId(MVKGraphicsPipeline* pipeline, MVKSamplerLoweringSlot loweringSlot) {
	return pipeline->getImplicitBuffers(kMVKShaderStageGeometry, loweringSlot).needed.has(MVKImplicitBuffer::DrawId) ||
		   (pipeline->hasTaskStage() &&
			pipeline->getImplicitBuffers(kMVKShaderStageVertex, loweringSlot).needed.has(MVKImplicitBuffer::DrawId));
}

static bool mvkCanUseICBForMeshCountDraw(MVKGraphicsPipeline* pipeline,
										 MVKSamplerLoweringSlot loweringSlot,
										 bool disableIndirectCountICB,
										 uint32_t maxDrawCount,
										 uint32_t srcStride) {
	if (disableIndirectCountICB && !mvkICBTestForceEligible(1)) { return false; }
	if ( !mvkICBCountInRange(maxDrawCount) && !mvkICBTestForceEligible(2) ) { return false; }
	if ( !pipeline || !pipeline->isMeshShaderPipeline() ) { return false; }
	if ( !pipeline->meshPSOSupportsICB(loweringSlot) && !mvkICBTestForceEligible(3) ) { return false; }
	if (mvkMeshNeedsPerDrawId(pipeline, loweringSlot)) { return false; }
	if (maxDrawCount > 1 && (srcStride & 3u) != 0 && !mvkICBTestForceEligible(9)) { return false; }
	if (pipeline->usesRayQuery() && !mvkICBPoolSupportsRayTracing(pipeline) && !mvkICBTestForceEligible(10)) { return false; }
	if ( !pipeline->hasTaskStage() && !mvkICBTestNoMeshOnlySlab() ) {
		// pure side-effect-free eligibility check — never eagerly compiles Primary
		// or unhydrated twin companion PSOs during mvkPlanIndirectCountPrep().
		if ( !pipeline->isMeshICBEligible(loweringSlot) ) { return false; }
	}
	return true;
}
static bool mvkPrepareMeshICBBuild(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
								   MVKMeshICBBuild& build, uint32_t srcStride, uint32_t maxDrawCount,
								   uint32_t hasCountBuffer = 1u,
								   bool adaptiveDualRange = false,
								   id<MTLRenderPipelineState> overridePSO = nil) {
	build.cps = cmdEncoder->getCommandEncodingPool()->getCmdEncodeMeshDrawsICBMTLComputePipelineState();
	if ( !build.cps ) { return false; }
	MTLSize objT = pipeline->hasTaskStage() ? pipeline->getObjectThreadsPerThreadgroup() : MTLSizeMake(1, 1, 1);
	MTLSize meshT = pipeline->getMeshThreadsPerThreadgroup();
	uint32_t flags = (hasCountBuffer ? kMVKMeshICBFlagHasCountBuffer : 0u) |
					 (adaptiveDualRange ? kMVKMeshICBFlagAdaptiveDualRange : 0u) |
					 ((adaptiveDualRange && mvkICBTestForceObjectStubUnder1M()) ? kMVKMeshICBFlagForceStubUnder1M : 0u) |
					 (mvkICBTestUnclampedMeshIndirect() ? kMVKMeshICBFlagUnclampedMesh : 0u);
	build.params = {
		srcStride, maxDrawCount,
		{ (uint32_t)objT.width, (uint32_t)objT.height, (uint32_t)objT.depth },
		{ (uint32_t)meshT.width, (uint32_t)meshT.height, (uint32_t)meshT.depth },
		flags,
	};
	build.adaptiveDualRange = adaptiveDualRange;
	build.icbStages = MTLRenderStageMesh | MTLRenderStageFragment;
	if (pipeline->hasTaskStage() || overridePSO != nil || adaptiveDualRange) { build.icbStages |= MTLRenderStageObject; }
	return true;
}

static bool mvkEncodeMeshDrawsICB(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
								  id<MTLBuffer> srcBuf, VkDeviceSize srcOfst, uint32_t srcStride,
								  id<MTLBuffer> countBuf, VkDeviceSize countOfst, uint32_t maxDrawCount) {
	const bool noMeshOnlySlab = mvkICBTestNoMeshOnlySlab();
	id<MTLRenderPipelineState> overridePSO = nil;
	if ( !pipeline->hasTaskStage() && !noMeshOnlySlab ) {
		bool companionFailed = false;
		overridePSO = pipeline->getMeshICBCompanionPSO(cmdEncoder->drawSamplerLoweringSlot(), &companionFailed);
		if (companionFailed) { return false; }
	}
	const bool adaptiveDual = !pipeline->hasTaskStage() && !noMeshOnlySlab && (overridePSO != nil);
	MVKMeshICBBuild build;
	if ( !mvkPrepareMeshICBBuild(cmdEncoder, pipeline, build, srcStride, maxDrawCount,
								 countBuf ? 1u : 0u, adaptiveDual, overridePSO) ) { return false; }
	return mvkEncodeDrawsICBCommon(cmdEncoder, pipeline, build.cps, true,
								   &build.params, sizeof(build.params), srcBuf, srcOfst, srcStride, 3,
								   countBuf, countOfst,
								   maxDrawCount, nullptr, build.icbStages, overridePSO, adaptiveDual);
}


#pragma mark -
#pragma mark Indirect-count draw prep hoist

// Kill switch (the A/B control arm, and the in-game escape hatch): MVK_DISABLE_INDIRECT_COUNT_HOIST=1
// leaves every count draw on the per-draw path (store -> blit -> compute -> restart -> execute
// mid-pass). getenv like the rest of this knob family (see mvkDisableIndirectCountICB).
static bool mvkDisableIndirectCountHoist() {
	static const bool disabled = [] {
		const char* s = getenv("MVK_DISABLE_INDIRECT_COUNT_HOIST");
		return s && strtoul(s, nullptr, 0) != 0;
	}();
	return disabled;
}

// MVK_ARG_OBS_FILE's late re-read arm samples "at the first encoder boundary after the draw";
// hoisting moves the draw-time read to pass start and would silently redefine that instant, so
// the instrument's presence disables hoisting outright (it is a diagnostic; perf is not its job).
static bool mvkArgObsArmed() {
	static const bool armed = [] {
		const char* s = getenv("MVK_ARG_OBS_FILE");
		return s && *s;
	}();
	return armed;
}

// MVK_DEBUG_HOIST_STATS=<period>: process-global counters, one HSTAT line on stderr every
// <period> count-draw encodes (cumulative, so the last line is the whole run — the regression
// hoist gates parse it). Same discipline as pool/barrier stats: read via getenv, no cost when unset.
struct MVKHoistStats {
	std::atomic<uint64_t> scans{0};			// subpasses scanned (plan attempted)
	std::atomic<uint64_t> seen{0};			// count draws met by scans
	std::atomic<uint64_t> planIcb{0};		// ... planned as hoisted ICB build
	std::atomic<uint64_t> planClamp{0};		// ... planned as hoisted clamp
	std::atomic<uint64_t> skipForceMax{0};	// ... not planned: force-max knob draws the app buffer directly
	std::atomic<uint64_t> skipNoRes{0};		// ... not planned: pooled resource / kernel unavailable
	std::atomic<uint64_t> skipNoPipe{0};	// ... not planned: no graphics pipeline predictable at the draw
	std::atomic<uint64_t> stopSync{0};		// scans cut short by an in-pass barrier/event
	std::atomic<uint64_t> stopExec{0};		// scans cut short by vkCmdExecuteCommands
	std::atomic<uint64_t> draws{0};			// count-draw encodes (all paths)
	std::atomic<uint64_t> execIcb{0};		// ... executed a hoisted ICB
	std::atomic<uint64_t> execClamp{0};		// ... drew a hoisted clamp
	std::atomic<uint64_t> mispred{0};		// ... had a hoisted prep but live state disagreed -> per-draw path
	std::atomic<uint64_t> legacy{0};		// ... took the per-draw path (mispredictions included)
};
static MVKHoistStats& mvkHoistStats() { static MVKHoistStats st; return st; }
static uint64_t mvkHoistStatsPeriod() {
	static const uint64_t period = [] {
		const char* s = getenv("MVK_DEBUG_HOIST_STATS");
		return s ? (uint64_t)strtoull(s, nullptr, 0) : 0ull;
	}();
	return period;
}
// One per count-draw encode: counts the draw on construction and prints on destruction (i.e.
// after the draw's outcome counter has been bumped, whichever return the encode took).
struct MVKHoistDrawStatScope {
	uint64_t n = 0;
	explicit MVKHoistDrawStatScope(bool active = true) {
		if (active && mvkHoistStatsPeriod()) { n = mvkHoistStats().draws.fetch_add(1, std::memory_order_relaxed) + 1; }
	}
	~MVKHoistDrawStatScope() {
		uint64_t period = mvkHoistStatsPeriod();
		if ( !n || !period || (n % period) ) { return; }
		mvkHoistStatPrint(n);
	}
	static void mvkHoistStatPrint(uint64_t n);
};
void MVKHoistDrawStatScope::mvkHoistStatPrint(uint64_t n) {
	MVKHoistStats& st = mvkHoistStats();
	fprintf(stderr, "HSTAT pid=%d scans=%llu seen=%llu planIcb=%llu planClamp=%llu skipForceMax=%llu skipNoRes=%llu skipNoPipe=%llu stopSync=%llu stopExec=%llu draws=%llu execIcb=%llu execClamp=%llu mispred=%llu legacy=%llu\n",
			(int)getpid(),
			(unsigned long long)st.scans.load(std::memory_order_relaxed), (unsigned long long)st.seen.load(std::memory_order_relaxed),
			(unsigned long long)st.planIcb.load(std::memory_order_relaxed), (unsigned long long)st.planClamp.load(std::memory_order_relaxed),
			(unsigned long long)st.skipForceMax.load(std::memory_order_relaxed), (unsigned long long)st.skipNoRes.load(std::memory_order_relaxed),
			(unsigned long long)st.skipNoPipe.load(std::memory_order_relaxed),
			(unsigned long long)st.stopSync.load(std::memory_order_relaxed), (unsigned long long)st.stopExec.load(std::memory_order_relaxed),
			(unsigned long long)n,
			(unsigned long long)st.execIcb.load(std::memory_order_relaxed), (unsigned long long)st.execClamp.load(std::memory_order_relaxed),
			(unsigned long long)st.mispred.load(std::memory_order_relaxed), (unsigned long long)st.legacy.load(std::memory_order_relaxed));
}
#define MVK_HOIST_STAT(field) do { if (mvkHoistStatsPeriod()) { mvkHoistStats().field.fetch_add(1, std::memory_order_relaxed); } } while (0)

// The look-ahead. See the declaration in MVKCmdDraw.h for the contract; the design and the
// measurements behind it are internal architectureand internal architecture.
//
// WHY THIS IS SOUND — IT IS THE STOP SET, NOT A VALID-USAGE RULE. The walk stops at
// kMVKCommandKindSyncInsidePass (vkCmdPipelineBarrier / vkCmdSetEvent / vkCmdResetEvent /
// vkCmdWaitEvents), at ExecuteCommands, and at every pass boundary including NextSubpass. An
// in-pass barrier or event is the ONLY primitive by which a valid program can order a shader write
// before a later draw's indirect/count read, so for every draw this scan actually hoists, the
// app's indirect and count buffers hold at pass start exactly what they hold at that draw, and
// reading them at pass start is the same read.
// ⚠ THIS ARGUMENT USED TO REST ON A VUID THAT DOES NOT EXIST, AND ON A UNIVERSAL THAT IS FALSE
//. VUID-VkSubpassDependency-srcSubpass-00867 has 0 hits in validusage.json
// 1.4.350 as an id and 0 for the bare string 00867; the real srcSubpass family is 00864 / 00865 /
// 00872 / 02243 / 06809, with VkSubpassDependency2 twins 03084 / 03085 / 02245 / 06810, and there
// is no dstSubpass-numbered VU in either struct. Its parenthetical gloss — "the latest source
// stage must be logically no later than the earliest destination stage" — is a rule the spec
// REMOVED: of the 27,102 VUIDs in 1.4.350 the only text containing "logically" is
// VUID-vkCreateShadersEXT-pCreateInfos-08409, and none contains "self-dependency". And a valid
// program CAN do what it declared impossible: a self-dependency with srcSubpass == dstSubpass,
// srcStageMask = VERTEX_SHADER and dstStageMask = DRAW_INDIRECT satisfies all five (VERTEX_SHADER
// is not a framebuffer-space stage, so neither 02243 nor 06809 fires), and an in-pass global
// VkMemoryBarrier carrying those scopes satisfies -None-07889 / -07890 / -07892 / -07893 and
// -bufferMemoryBarrierCount-01178, needing only vertexPipelineStoresAndAtomics. Such a program is
// handled correctly here for the reason above — that barrier is a kMVKCommandKindSyncInsidePass
// and STOPS the walk — not because it cannot be written.
// Anything that could still change the OUTCOME of a draw's prep is encoder state
// (which pipeline / index buffer / dynamic topology is bound AT the draw), and that is what the
// scan predicts and the draw verifies. Everything the scan cannot resolve falls back per draw:
// draws behind an in-pass barrier/event or vkCmdExecuteCommands, secondary contents, multiview.
static MVKCountDrawState mvkFreshSecondaryCountDrawState(MVKCommandEncoder* cmdEncoder) {
	MVKCountDrawState st = mvkCaptureCountDrawState(cmdEncoder);
	st.pipeline = nullptr;
	st.loweringSlot = MVKSamplerLoweringSlot::Primary;
	st.ib = {};
	st.ibUnknown = true;
	return st;
}

bool mvkIsIndirectCountHoistAvailable() {
	return !mvkDisableIndirectCountHoist() && !mvkArgObsArmed();
}

uint32_t mvkTrimCoalescedChainForIndirectCountPrep(MVKCommandEncoder* cmdEncoder,
												   const MVKCmdBeginRenderingBase* const* passes,
												   uint32_t passCount,
												   uint32_t maxHoistedDraws) {
	if (!cmdEncoder || !passes || passCount <= 1u) { return passCount; }
	if (!mvkIsIndirectCountHoistAvailable()) { return 1u; }

	const MVKConfiguration& cfg = cmdEncoder->getMVKConfig();
	const bool disableICB = cmdEncoder->getDevice()->disableIndirectCountICB();
	MVKCountDrawState st = mvkCaptureCountDrawState(cmdEncoder);
	uint32_t totalPlanned = 0u;

	auto updateStateCmd = [&](const MVKCommand* cmd) {
		switch (cmd->getKind()) {
			case kMVKCommandKindBindGraphicsPipeline:
				st.pipeline = static_cast<MVKGraphicsPipeline*>(static_cast<const MVKCmdBindGraphicsPipeline*>(cmd)->getPipeline());
				st.loweringSlot = MVKSamplerLoweringSlot::Primary;
				break;
			case kMVKCommandKindBindIndexBuffer: {
				const MVKIndexMTLBufferBinding& b = static_cast<const MVKCmdBindIndexBuffer*>(cmd)->getBinding();
				st.ib = b;
				st.ibUnknown = (b.mtlBuffer == nil);
				break;
			}
			case kMVKCommandKindSetPrimitiveTopology: {
				VkPrimitiveTopology vkTopo = static_cast<const MVKCmdSetPrimitiveTopology*>(cmd)->getValue();
				st.dyn.primitiveType = mvkMTLPrimitiveTypeFromVkPrimitiveTopologyInObj(vkTopo, cmdEncoder);
				st.dynamicVkPrimitiveTopology = vkTopo;
				break;
			}
			case kMVKCommandKindSetPolygonMode:
				if ( !mvkHoistTestNoTrackPolygonMode() ) {
					st.dyn.setPolygonMode(static_cast<const MVKCmdSetPolygonMode*>(cmd)->getValue());
				}
				break;
			case kMVKCommandKindSetProvokingVertexMode:
#if MVK_USE_METAL_PRIVATE_API
				st.dyn.provokingVertexMode = mvkMTLProvokingVertexModeFromVkProvokingVertexMode(
					static_cast<const MVKCmdSetProvokingVertexMode*>(cmd)->getValue());
#endif
				break;
			default:
				break;
		}
	};

	for (uint32_t m = 0; m < passCount; ++m) {
		const MVKCmdBeginRenderingBase* pass = passes[m];
		MVKCommand* endCmd = pass ? pass->getEndRenderingCmd() : nullptr;
		if (!pass || !endCmd) { return (m >= 1u) ? m : 1u; }

		for (MVKCommand* cmd = pass->_next; cmd && cmd != endCmd; cmd = cmd->_next) {
			const MVKCommandKind k = cmd->getKind();
			switch (k) {
				case kMVKCommandKindBindGraphicsPipeline:
				case kMVKCommandKindBindIndexBuffer:
				case kMVKCommandKindSetPrimitiveTopology:
				case kMVKCommandKindSetPolygonMode:
				case kMVKCommandKindSetProvokingVertexMode:
					updateStateCmd(cmd);
					break;
				case kMVKCommandKindDrawIndirect:
				case kMVKCommandKindDrawIndexedIndirect: {
					const bool indexed = (k == kMVKCommandKindDrawIndexedIndirect);
					MVKIndirectCountDrawParams p = indexed
						? static_cast<const MVKCmdDrawIndexedIndirect*>(cmd)->getIndirectParams()
						: static_cast<const MVKCmdDrawIndirect*>(cmd)->getIndirectParams();
					if ( !mvkICBCountInRange(p.maxDrawCount) ) { break; }
					if ( !p.appIndirectBuffer || !st.pipeline ) { return (m >= 1u) ? m : 1u; }
					// Coalesced chains enforce viewMask == 0 (non-multiview) by construction.
					const bool viaICB = mvkCanUseICBForPlainCountDraw(st, false, disableICB, cfg,
																	  p.maxDrawCount, p.appIndirectStride, indexed);
					// Non-count DrawIndirect with !viaICB executes in-pass via encodeLoop() without restarting.
					if ( !viaICB ) { break; }
					const uint32_t wantChunks = mvkCeilingDivide(p.maxDrawCount, kMVKICBChunkCapacity);
					if (wantChunks == 0u || wantChunks > kMVKICBMaxChunks) { return (m >= 1u) ? m : 1u; }
					totalPlanned++;
					if (totalPlanned > maxHoistedDraws) { return (m >= 1u) ? m : 1u; }
					break;
				}
				case kMVKCommandKindDrawIndirectCount:
				case kMVKCommandKindDrawIndexedIndirectCount: {
					const bool indexed = (k == kMVKCommandKindDrawIndexedIndirectCount);
					MVKIndirectCountDrawParams p = indexed
						? static_cast<const MVKCmdDrawIndexedIndirectCount*>(cmd)->getIndirectCountParams()
						: static_cast<const MVKCmdDrawIndirectCount*>(cmd)->getIndirectCountParams();
					if (p.maxDrawCount == 0u || p.maxDrawCount > kMVKMaxIndirectDrawCount) { break; }
					if (mvkShouldForceMaxIndirectDrawCount(cfg, p.maxDrawCount)) { break; }
					if ( !st.pipeline || !p.appIndirectBuffer || !p.countBuffer ) { return (m >= 1u) ? m : 1u; }
					const bool viaICB = mvkCanUseICBForPlainCountDraw(st, false, disableICB, cfg,
																	  p.maxDrawCount, p.appIndirectStride, indexed);
					if (viaICB) {
						const uint32_t wantChunks = mvkCeilingDivide(p.maxDrawCount, kMVKICBChunkCapacity);
						if (wantChunks == 0u || wantChunks > kMVKICBMaxChunks) { return (m >= 1u) ? m : 1u; }
					}
					totalPlanned++;
					if (totalPlanned > maxHoistedDraws) { return (m >= 1u) ? m : 1u; }
					break;
				}
				case kMVKCommandKindDrawMeshTasksIndirectCount: {
					auto* meshCmd = static_cast<const MVKCmdDrawMeshTasksIndirect*>(cmd);
					MVKIndirectCountDrawParams p = meshCmd->getIndirectCountParams();
					const bool hasCount = meshCmd->hasIndirectCountBuffer();
					if (hasCount) {
						if (p.maxDrawCount == 0u || p.maxDrawCount > kMVKMaxIndirectDrawCount) { break; }
						if (mvkShouldForceMaxIndirectDrawCount(cfg, p.maxDrawCount)) { break; }
						if ( !st.pipeline || !st.pipeline->isMeshShaderPipeline() ||
							 !p.appIndirectBuffer || !p.countBuffer ) {
							return (m >= 1u) ? m : 1u;
						}
					} else {
						if (p.maxDrawCount == 0u || p.maxDrawCount > kMVKMaxIndirectDrawCount) { break; }
						if ( !p.appIndirectBuffer ||
							 !mvkMeshIndirectBufferExtentValid(p.appIndirectBuffer, p.appIndirectBufferOffset,
															   p.appIndirectStride, p.maxDrawCount) ) {
							break;
						}
						if ( !st.pipeline || !st.pipeline->isMeshShaderPipeline() ) {
							return (m >= 1u) ? m : 1u;
						}
					}
					const bool viaICB = mvkCanUseICBForMeshCountDraw(st.pipeline, st.loweringSlot, disableICB,
																	 p.maxDrawCount, p.appIndirectStride);
					bool needsNonCountMeshClamp = false;
					if ( !hasCount && !viaICB ) {
						if ( !mvkICBTestUnclampedMeshIndirect() ) {
							if (st.pipeline->hasTaskStage()) {
								needsNonCountMeshClamp = true;
							} else if ( !mvkMeshTestNoSlabCompanion() &&
										st.pipeline->emitsMeshSlabDispatch(st.loweringSlot) &&
										p.maxDrawCount <= 4096u ) {
								needsNonCountMeshClamp = true;
							}
						}
						if ( !needsNonCountMeshClamp ) { break; }
					}
					if (viaICB) {
						const uint32_t wantChunks = mvkCeilingDivide(p.maxDrawCount, kMVKICBChunkCapacity);
						if (wantChunks == 0u || wantChunks > kMVKICBMaxChunks) { return (m >= 1u) ? m : 1u; }
					}
					totalPlanned++;
					if (totalPlanned > maxHoistedDraws) { return (m >= 1u) ? m : 1u; }
					break;
				}
				case kMVKCommandKindSyncInsidePass:
				case kMVKCommandKindExecuteCommands:
				case kMVKCommandKindBeginRendering:
				case kMVKCommandKindBeginRenderPass:
				case kMVKCommandKindNextSubpass:
				case kMVKCommandKindEndRenderPass:
					return (m >= 1u) ? m : 1u;
				default:
					break;
			}
		}

		// Step across verified gap commands between passes[m].EndRendering and passes[m+1].
		if (m + 1u < passCount) {
			const MVKCommand* nextPass = passes[m + 1u];
			for (MVKCommand* gapCmd = endCmd->_next; gapCmd && gapCmd != nextPass; gapCmd = gapCmd->_next) {
				if (gapCmd->isPipelineBarrier()) { continue; }
				updateStateCmd(gapCmd);
			}
		}
	}
	return passCount;
}

void mvkPlanIndirectCountPrep(MVKCommandEncoder* cmdEncoder, MVKCommand* passCmd,
							  VkSubpassContents contents, MVKPrePassComputeSession& prePass) {
	cmdEncoder->resetHoistedCountDraws();
	if ( !passCmd ) { return; }
	if ( contents != VK_SUBPASS_CONTENTS_INLINE && mvkHoistTestNoSecondaryWalk() ) { return; }
	if ( !passCmd->hasHoistCandidate() && !cmdEncoder->hasCoalescedHoistCandidate() ) { return; }
	if (mvkDisableIndirectCountHoist() || mvkArgObsArmed()) { return; }
	MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
	if ( !subpass || subpass->isMultiview() ) { return; }	// the multiview re-encode loop runs the pass body once per view group

	MVK_HOIST_STAT(scans);
	const MVKConfiguration& cfg = cmdEncoder->getMVKConfig();

	// Predicted state starts as the live state at pass begin and follows the chain.
	MVKCountDrawState st = mvkCaptureCountDrawState(cmdEncoder);

	// Pass 1 — scan and plan. Nothing is encoded here; the two encoders are opened only once
	// the plan is known (an empty plan must not cost an encoder).
	struct Planned {
		MVKCommand* cmd;
		MVKIndirectCountDrawParams p;
		bool indexed;
		bool isMesh;
		bool viaICB;
		bool needsNonCountMeshClamp;
		bool trackHoist;
		MVKCountDrawState st;	// the predicted state AT this draw (ICB class only needs it)
	};
	static constexpr size_t kMaxHoistedDrawsPerSubpass = 8192u;
	static constexpr size_t kMaxHoistedDrawsPerSecondarySubpass = 256u;
	MVKSmallVector<Planned, 8> plan;
	size_t secondaryPlanCount = 0u;
	MVKCommand* coalescedEndCmd = cmdEncoder->getCoalescedEndCmd();
	const MVKFusedSubpassGroup& hoistGrp = subpass->getFusedSubpassGroup();
	uint32_t remInGroupNextSp = (!cmdEncoder->isInUnfusedSubpassEncoder() &&
								 hoistGrp.usesFramebufferFetch &&
								 hoistGrp.lastSubpass > subpass->getSubpassIndex())
		? (hoistGrp.lastSubpass - subpass->getSubpassIndex())
		: 0u;
	bool inCoalescedGap = false;
	for (MVKCommand* cmd = passCmd->_next; cmd; cmd = cmd->_next) {
		MVKCommand* primaryCmd = cmd;
		MVKArrayRef<const MVKCommandBuffer*const> secCBs;
		size_t secIdx = 0;
		bool inSecondary = false;
		bool stop = false;
		while (cmd && !stop) {
			bool enteredSecHead = false;
			switch (cmd->getKind()) {
			case kMVKCommandKindBindGraphicsPipeline:
				st.pipeline = static_cast<MVKGraphicsPipeline*>(static_cast<MVKCmdBindGraphicsPipeline*>(cmd)->getPipeline());
				st.loweringSlot = MVKSamplerLoweringSlot::Primary;
				break;
			case kMVKCommandKindBindIndexBuffer: {
				const MVKIndexMTLBufferBinding& b = static_cast<MVKCmdBindIndexBuffer*>(cmd)->getBinding();
				st.ib = b;
				// ⚠ REDUNDANT WITH THE `!st.ib.mtlBuffer` HALF OF EXCLUSION 8, MEASURED (see
				// hoist, the deleted knob's note near the top of this file): both are computed from
				// this same `b`, and nothing else in the walk writes st.ib. Kept as the statement
				// of intent — the encoder's own binding is NOT a reliable witness, because
				// MVKCmdBindIndexBuffer::encode() overwrites _binding.mtlBuffer with a per-encode
				// placeholder, so on a re-submitted command buffer the walk sees a STALE placeholder
				// pointer here rather than nil. That case is caught only by mvkExecuteHoistedDrawsICB's
				// pointer comparison, not by this line.
				st.ibUnknown = (b.mtlBuffer == nil);	// encode substitutes a per-encode placeholder
				break;
			}
			case kMVKCommandKindSetPrimitiveTopology: {
				VkPrimitiveTopology vkTopo = static_cast<MVKCmdSetPrimitiveTopology*>(cmd)->getValue();
				st.dyn.primitiveType = mvkMTLPrimitiveTypeFromVkPrimitiveTopologyInObj(vkTopo, cmdEncoder);	// the same conversion MVKCmdSetPrimitiveTopology::encode applies
				st.dynamicVkPrimitiveTopology = vkTopo;
				break;
			}
			case kMVKCommandKindSetPolygonMode:
				if ( !mvkHoistTestNoTrackPolygonMode() ) {	// hoist gate: an untracked state the predicate reads
					st.dyn.setPolygonMode(static_cast<MVKCmdSetPolygonMode*>(cmd)->getValue());
				}
				break;
			case kMVKCommandKindSetProvokingVertexMode:
#if MVK_USE_METAL_PRIVATE_API
				st.dyn.provokingVertexMode = mvkMTLProvokingVertexModeFromVkProvokingVertexMode(static_cast<MVKCmdSetProvokingVertexMode*>(cmd)->getValue());
#endif
				break;
			case kMVKCommandKindDrawIndirect:
			case kMVKCommandKindDrawIndexedIndirect: {
				bool indexed = (cmd->getKind() == kMVKCommandKindDrawIndexedIndirect);
				MVKIndirectCountDrawParams p = indexed
					? static_cast<MVKCmdDrawIndexedIndirect*>(cmd)->getIndirectParams()
					: static_cast<MVKCmdDrawIndirect*>(cmd)->getIndirectParams();
				if ( !mvkICBCountInRange(p.maxDrawCount) ) { break; }
				MVK_HOIST_STAT(seen);
				if ( !p.appIndirectBuffer ) { break; }
				if ( !st.pipeline ) { MVK_HOIST_STAT(skipNoPipe); break; }
				bool viaICB = mvkCanUseICBForPlainCountDraw(st, false, cmdEncoder->getDevice()->disableIndirectCountICB(),
															cfg, p.maxDrawCount, p.appIndirectStride, indexed);
				if ( !viaICB ) { break; }	// excluded non-count draw needs no GPU clamp prepass (zero-compute rule)
				plan.push_back({ cmd, p, indexed, false, true, false, true, st });
				if (inSecondary) {
					++secondaryPlanCount;
					if (secondaryPlanCount >= kMaxHoistedDrawsPerSecondarySubpass) { stop = true; }
				}
				if (plan.size() >= kMaxHoistedDrawsPerSubpass) { stop = true; }
				break;
			}
			case kMVKCommandKindDrawIndirectCount:
			case kMVKCommandKindDrawIndexedIndirectCount: {
				bool indexed = (cmd->getKind() == kMVKCommandKindDrawIndexedIndirectCount);
				MVKIndirectCountDrawParams p = indexed
					? static_cast<MVKCmdDrawIndexedIndirectCount*>(cmd)->getIndirectCountParams()
					: static_cast<MVKCmdDrawIndirectCount*>(cmd)->getIndirectCountParams();
				MVK_HOIST_STAT(seen);
				if (p.maxDrawCount == 0) { break; }								// the draw returns before looking itself up
				if (p.maxDrawCount > kMVKMaxIndirectDrawCount) { break; }			// structured reject at the draw
				if (mvkShouldForceMaxIndirectDrawCount(cfg, p.maxDrawCount)) { MVK_HOIST_STAT(skipForceMax); break; }	// draws the app buffer directly, no prep
				if ( !st.pipeline ) { MVK_HOIST_STAT(skipNoPipe); break; }		// nothing to predict against; the draw is invalid usage anyway
				bool viaICB = mvkCanUseICBForPlainCountDraw(st, false, cmdEncoder->getDevice()->disableIndirectCountICB(),
															cfg, p.maxDrawCount, p.appIndirectStride, indexed);
				plan.push_back({ cmd, p, indexed, false, viaICB, false, true, st });
				if (inSecondary) {
					++secondaryPlanCount;
					if (secondaryPlanCount >= kMaxHoistedDrawsPerSecondarySubpass) { stop = true; }
				}
				if (plan.size() >= kMaxHoistedDrawsPerSubpass) { stop = true; }
				break;
			}
			case kMVKCommandKindDrawMeshTasksIndirectCount: {
				auto* meshCmd = static_cast<MVKCmdDrawMeshTasksIndirect*>(cmd);
				MVKIndirectCountDrawParams p = meshCmd->getIndirectCountParams();
				bool hasCount = meshCmd->hasIndirectCountBuffer();
				const bool trackHoist = hasCount || mvkICBCountInRange(p.maxDrawCount);
				if (hasCount) {
					MVK_HOIST_STAT(seen);
					if (p.maxDrawCount == 0) { break; }
					if (p.maxDrawCount > kMVKMaxIndirectDrawCount) { break; }
					if (mvkShouldForceMaxIndirectDrawCount(cfg, p.maxDrawCount)) { MVK_HOIST_STAT(skipForceMax); break; }
					if ( !st.pipeline || !st.pipeline->isMeshShaderPipeline() ) { MVK_HOIST_STAT(skipNoPipe); break; }
					if ( !p.appIndirectBuffer || !p.countBuffer ) { break; }
				} else {
					if (p.maxDrawCount == 0) { break; }
					if (trackHoist) { MVK_HOIST_STAT(seen); }
					if ( !p.appIndirectBuffer || p.maxDrawCount > kMVKMaxIndirectDrawCount ) { break; }
					if ( !mvkMeshIndirectBufferExtentValid(p.appIndirectBuffer, p.appIndirectBufferOffset, p.appIndirectStride, p.maxDrawCount) ) { break; }
					if ( !st.pipeline || !st.pipeline->isMeshShaderPipeline() ) {
						if (trackHoist) { MVK_HOIST_STAT(skipNoPipe); }
						break;
					}
				}
				bool viaICB = mvkCanUseICBForMeshCountDraw(st.pipeline, st.loweringSlot,
														   cmdEncoder->getDevice()->disableIndirectCountICB(),
														   p.maxDrawCount, p.appIndirectStride);
				bool needsNonCountMeshClamp = false;
				if ( !hasCount && !viaICB ) {
					// Hoist 48 B dual-grid prep for 1..64 mesh-only indirect draws
					// (0 object TGs < 2^20!) and 12 B 65535-clamp prep for Task+Mesh non-ICB indirect
					// draws (0 mid-pass TBDR split!), with trackHoist=false preserving 0 HSTAT shifts.
					if ( !mvkICBTestUnclampedMeshIndirect() ) {
						if (st.pipeline->hasTaskStage()) {
							needsNonCountMeshClamp = true;
						} else if ( !mvkMeshTestNoSlabCompanion() &&
									st.pipeline->emitsMeshSlabDispatch(st.loweringSlot) &&
									p.maxDrawCount <= 4096u ) {
							needsNonCountMeshClamp = true;
						}
					}
					if ( !needsNonCountMeshClamp ) { break; }
				}
				plan.push_back({ cmd, p, false, true, viaICB, needsNonCountMeshClamp, trackHoist, st });
				if (inSecondary) {
					++secondaryPlanCount;
					if (secondaryPlanCount >= kMaxHoistedDrawsPerSecondarySubpass) { stop = true; }
				}
				if (plan.size() >= kMaxHoistedDrawsPerSubpass) { stop = true; }
				break;
			}
			case kMVKCommandKindSyncInsidePass:
				if (!inSecondary && coalescedEndCmd && inCoalescedGap && cmd->isPipelineBarrier()) {
					break;	// Verified zero-source gap barrier inside coalesced chain.
				}
				MVK_HOIST_STAT(stopSync);
				stop = true;
				break;
			case kMVKCommandKindExecuteCommands:
				if (inSecondary || mvkHoistTestNoSecondaryWalk()) {
					MVK_HOIST_STAT(stopExec);
					stop = true;
				} else {
					// Vulkan §6.7: every secondary CB starts with fresh unbound graphics state,
					// and state after vkCmdExecuteCommands is undefined until re-bound.
					secCBs = cmd->getSecondaryCommandBuffers();
					secIdx = 0;
					inSecondary = true;
					cmd = nullptr;
					while (secIdx < secCBs.size()) {
						const MVKCommandBuffer* sb = secCBs[secIdx++];
						if (sb && sb->getHeadCommand() && (sb->hasHoistCandidate() || sb->hasHoistStopper())) {
							st = mvkFreshSecondaryCountDrawState(cmdEncoder);
							cmd = sb->getHeadCommand();
							enteredSecHead = true;
							break;
						}
					}
					if (!cmd) {
						st = mvkFreshSecondaryCountDrawState(cmdEncoder);
						inSecondary = false;
					}
				}
				break;
			case kMVKCommandKindEndRendering:
				if (!inSecondary && coalescedEndCmd && cmd != coalescedEndCmd) {
					inCoalescedGap = true;
					break;
				}
				stop = true;
				break;
			case kMVKCommandKindBeginRendering:
				if (!inSecondary && coalescedEndCmd && inCoalescedGap) {
					inCoalescedGap = false;
					break;
				}
				stop = true;
				break;
			case kMVKCommandKindNextSubpass:
				if (remInGroupNextSp > 0u) {
					remInGroupNextSp--;
					break;
				}
				stop = true;
				break;
			case kMVKCommandKindBeginRenderPass:
			case kMVKCommandKindEndRenderPass:
				stop = true;
				break;
			default:
				break;
			}
			if (stop || !inSecondary) { break; }
			if (!enteredSecHead) {
				cmd = cmd ? cmd->_next : nullptr;
				while (!cmd && secIdx < secCBs.size()) {
					const MVKCommandBuffer* sb = secCBs[secIdx++];
					if (sb && sb->getHeadCommand() && (sb->hasHoistCandidate() || sb->hasHoistStopper())) {
						st = mvkFreshSecondaryCountDrawState(cmdEncoder);
						cmd = sb->getHeadCommand();
						break;
					}
				}
				if (!cmd) {
					st = mvkFreshSecondaryCountDrawState(cmdEncoder);
					inSecondary = false;
				}
			}
		}
		cmd = primaryCmd;
		if (stop) { break; }
	}
	if (plan.empty()) { return; }

	// Pass 2 — resources + the per-entry build description. An entry that cannot get its
	// resources is dropped from the plan (its draw takes the per-draw path, which retries the
	// pool and falls back to the loop exactly as today).
	struct Prepared {
		const Planned* pl;
		MVKPlainICBBuild build;
		MVKMeshICBBuild meshBuild;
		id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks];
		uint32_t chunkCount;
		uint16_t slotBase;
		const MVKMTLBufferAllocation* rangeBuff;
		const MVKMTLBufferAllocation* icbRefBuff;
		const MVKMTLBufferAllocation* tempBuff;		// clamp class
		uint32_t argWords;							// clamp class input words
		uint32_t outWords;							// clamp class output words (12 for dual-grid mesh, else argWords)
		uint32_t clampArgWordsAndFlags;				// clamp class buffer(5) argWordsAndFlags
		bool isDualMeshGrid;						// clamp class: 48 B {fastNativeGrid, slabObjectGrid, clampedFullGrid}
		bool needsFinalizeDualRanges;				// ICB class: >= 1 chunk > 1024 slots with adaptiveDualRange
	};
	MVKSmallVector<Prepared, 8> prepared;
	const NSUInteger slotStride = mvkICBChunkSlotStride(cmdEncoder);
	for (const Planned& pl : plan) {
		if (cmdEncoder->shouldSkipOOMPass()) { return; }
		Prepared pr = { &pl, {}, {}, {}, 0, 0, nullptr, nullptr, nullptr, 0, 0, 0, false, false };
		if (pl.viaICB) {
			uint32_t wantChunks = mvkCeilingDivide(pl.p.maxDrawCount, kMVKICBChunkCapacity);
			if (wantChunks == 0 || wantChunks > kMVKICBMaxChunks || !pl.p.appIndirectBuffer) {
				if (pl.trackHoist) { MVK_HOIST_STAT(skipNoRes); }
				continue;
			}
			const uint32_t hasCountBuf = pl.p.countBuffer ? 1u : 0u;
			const MVKIndexMTLBufferBinding* pIBB = (!pl.isMesh && pl.indexed) ? &pl.st.ib : nullptr;
			const bool adaptiveDual = pl.isMesh && !pl.st.pipeline->hasTaskStage() &&
									  !mvkICBTestNoMeshOnlySlab() &&
									  pl.st.pipeline->emitsMeshSlabDispatch(pl.st.loweringSlot);
			bool buildOK = pl.isMesh
				? mvkPrepareMeshICBBuild(cmdEncoder, pl.st.pipeline, pr.meshBuild, pl.p.appIndirectStride,
										 pl.p.maxDrawCount, hasCountBuf, adaptiveDual)
				: mvkPreparePlainICBBuild(cmdEncoder, pr.build, pl.p.appIndirectStride, pl.p.maxDrawCount,
										  pl.st.primType(), pIBB, hasCountBuf);
			if (buildOK && adaptiveDual) {
				if (!cmdEncoder->getCommandEncodingPool()->getCmdFinalizeMeshICBDualRangesMTLComputePipelineState()) {
					buildOK = false;
				}
			}
			if ( !buildOK ||
				 !cmdEncoder->getTempDrawsICBs(pl.p.maxDrawCount, pl.isMesh, pr.icbs, pr.chunkCount) ||
				 pr.chunkCount != wantChunks ) {
				if (pl.trackHoist) { MVK_HOIST_STAT(skipNoRes); }
				continue;
			}
		} else {
			const bool needsClamp = (pl.p.countBuffer != nil) || pl.needsNonCountMeshClamp;
			if ( !needsClamp ) { continue; }
			if (pl.isMesh) {
				const bool unclamped = mvkICBTestUnclampedMeshIndirect();
				const bool useDualGrid = !pl.st.pipeline->hasTaskStage() && !unclamped &&
										 !mvkMeshTestNoSlabCompanion() &&
										 pl.st.pipeline->emitsMeshSlabDispatch(pl.st.loweringSlot) &&
										 pl.p.maxDrawCount <= 4096u;
				pr.argWords = 3u;
				pr.outWords = useDualGrid ? 12u : 3u;
				pr.isDualMeshGrid = useDualGrid;
				pr.clampArgWordsAndFlags = 3u |
					(pl.p.countBuffer ? 0u : kMVKClampIndirectFlagNoCountBuf) |
					(unclamped ? 0u : kMVKClampIndirectFlagMesh65535) |
					(useDualGrid ? kMVKClampIndirectFlagEmitDualMeshGrids : 0u) |
					((useDualGrid && mvkICBTestForceObjectStubUnder1M()) ? kMVKClampIndirectFlagForceCompanionStub : 0u);
			} else {
				pr.argWords = pl.indexed ? 5u : 4u;	// VkDraw*IndirectCommand words
				pr.outWords = pr.argWords;
				pr.clampArgWordsAndFlags = pr.argWords;
			}
			pr.tempBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)pl.p.maxDrawCount * pr.outWords * sizeof(uint32_t), true);
			if ( !pr.tempBuff || pr.tempBuff->isEmergency() ||
				 !cmdEncoder->getCommandEncodingPool()->getCmdClampIndirectDrawCountMTLComputePipelineState() ) {
				if (pl.trackHoist) { MVK_HOIST_STAT(skipNoRes); }
				continue;
			}
		}
		prepared.push_back(pr);
	}

	// Batch per-pass rangeBuff & icbRefBuff allocations across ICB draws in windows of up to 4096 slots
	// so N indirect-count draws cost 2 temp allocations instead of 2*N (falling back per-entry on failure).
	static constexpr uint32_t kMaxSharedRangeSlots = 4096u;
	bool anyICB = false;
	for (size_t i = 0; i < prepared.size(); ) {
		if (cmdEncoder->shouldSkipOOMPass()) { return; }
		if ( !prepared[i].pl->viaICB ) { i++; continue; }
		uint32_t winSlots = 0u;
		uint32_t winDraws = 0u;
		bool winHasMesh = false;
		size_t j = i;
		while (j < prepared.size()) {
			if (prepared[j].pl->viaICB) {
				if (winSlots > 0u && winSlots + prepared[j].chunkCount > kMaxSharedRangeSlots) { break; }
				winSlots += prepared[j].chunkCount;
				winDraws++;
				if (prepared[j].pl->isMesh) { winHasMesh = true; }
			}
			j++;
		}
		const MVKMTLBufferAllocation* sharedRange = (winSlots > 0u)
			? cmdEncoder->getTempMTLBuffer((NSUInteger)winSlots * slotStride, !winHasMesh) : nullptr;
		if (cmdEncoder->shouldSkipOOMPass()) { return; }
		const MVKMTLBufferAllocation* sharedRef = (winSlots > 0u)
			? cmdEncoder->getTempMTLBuffer((NSUInteger)winSlots * slotStride) : nullptr;
		if (cmdEncoder->shouldSkipOOMPass()) { return; }
		const bool sharedOK = sharedRange && !sharedRange->isEmergency() && sharedRef && !sharedRef->isEmergency();
		uint32_t cursor = 0u;
		for (size_t k = i; k < j; k++) {
			if ( !prepared[k].pl->viaICB ) { continue; }
			if (sharedOK) {
				prepared[k].rangeBuff = sharedRange;
				prepared[k].icbRefBuff = sharedRef;
				prepared[k].slotBase = (uint16_t)cursor;
				cursor += prepared[k].chunkCount;
				anyICB = true;
			} else if (winDraws > 1u) {
				if (cmdEncoder->shouldSkipOOMPass()) { return; }
				const MVKMTLBufferAllocation* rb = cmdEncoder->getTempMTLBuffer((NSUInteger)prepared[k].chunkCount * slotStride, !prepared[k].pl->isMesh);
				if (cmdEncoder->shouldSkipOOMPass()) { return; }
				const MVKMTLBufferAllocation* ib = cmdEncoder->getTempMTLBuffer((NSUInteger)prepared[k].chunkCount * slotStride);
				if (cmdEncoder->shouldSkipOOMPass()) { return; }
				if (rb && !rb->isEmergency() && ib && !ib->isEmergency()) {
					prepared[k].rangeBuff = rb;
					prepared[k].icbRefBuff = ib;
					prepared[k].slotBase = 0;
					anyICB = true;
				} else {
					MVK_HOIST_STAT(skipNoRes);
				}
			} else {
				MVK_HOIST_STAT(skipNoRes);
			}
		}
		i = j;
	}
	uint32_t validCount = 0u;
	bool anyMultiChunk = false;
	for (const Prepared& pr : prepared) {
		if ( !pr.pl->viaICB || (pr.rangeBuff && pr.icbRefBuff) ) {
			validCount++;
			if (pr.pl->viaICB && pr.pl->isMesh && pr.chunkCount > 1u) { anyMultiChunk = true; }
		}
	}
	if (validCount == 0u || cmdEncoder->shouldSkipOOMPass()) { return; }

	// Pass 3 — encode lazily on the first real GPU dispatch so a pass with zero eligible GPU
	// ICB builds or clamps opens zero compute encoders and triggers zero render-pass restarts.
	// Open concurrent across 2+ hoisted draws, multi-chunk mesh ICB encodes (isMesh && chunkCount > 1),
	// OR when the subpass also carries GS hoist candidates sharing this MVKPrePassComputeSession.
	const bool allowConcurrentPrep = (validCount > 1u) || anyMultiChunk ||
									 (passCmd->hasGSHoistCandidate() && !mvkGSTestDisableSubpassHoist());
	id<MTLComputeCommandEncoder> enc = nil;
	auto ensureComputeEnc = [&]() -> id<MTLComputeCommandEncoder> {
		if ( !enc ) {
			enc = cmdEncoder->prepareCoalescedIndirectCountPrep();
			if ( !enc ) {
				cmdEncoder->endCurrentMetalEncoding();
				enc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseIndirectCountPrep, allowConcurrentPrep);
			}
		}
		return enc;
	};
	bool anyMultiTGMeshEntry = false;
	for (Prepared& pr : prepared) {
		const Planned& pl = *pr.pl;
		if (pl.viaICB) {
			if ( !pr.rangeBuff || !pr.icbRefBuff ) { continue; }
			id<MTLComputeCommandEncoder> ce = ensureComputeEnc();
			const MVKIndexMTLBufferBinding* pIBB = (!pl.isMesh && pl.indexed) ? &pl.st.ib : nullptr;
			id<MTLComputePipelineState> cps = pl.isMesh ? pr.meshBuild.cps : pr.build.cps;
			const void* pParams = pl.isMesh ? (const void*)&pr.meshBuild.params : (const void*)&pr.build.params;
			size_t paramsSize = pl.isMesh ? sizeof(pr.meshBuild.params) : sizeof(pr.build.params);
			uint32_t argWords = pl.isMesh ? 3u : pr.build.argWords;
			bool entryNeedsFinalize = false;
			for (uint32_t c = 0; c < pr.chunkCount; c++) {
				if (mvkEncodeICBBuildChunk(cmdEncoder, ce, cps, pr.icbs[c], pl.isMesh, pr.rangeBuff, pr.icbRefBuff,
										   c, (uint32_t)pr.slotBase + c, slotStride,
										   pParams, paramsSize,
										   pl.p.appIndirectBuffer, pl.p.appIndirectBufferOffset, pl.p.appIndirectStride,
										   pl.p.countBuffer, pl.p.countBufferOffset, pl.p.maxDrawCount, pIBB)) {
					entryNeedsFinalize = true;
				}
			}
			pr.needsFinalizeDualRanges = entryNeedsFinalize;
			if (entryNeedsFinalize) { anyMultiTGMeshEntry = true; }
			if (pl.p.countBuffer) {
				cmdEncoder->observeIndirectCount(ce, pl.p.countBuffer, pl.p.countBufferOffset, pl.p.maxDrawCount, true);
				cmdEncoder->observeIndirectArgs(ce, pl.p.appIndirectBuffer, pl.p.appIndirectBufferOffset, pl.p.appIndirectStride, argWords,
												pl.p.countBuffer, pl.p.countBufferOffset, pl.p.maxDrawCount, true);
			}
		} else if (pl.p.countBuffer || pl.needsNonCountMeshClamp) {
			id<MTLComputeCommandEncoder> ce = ensureComputeEnc();
			mvkEncodeClampDispatch(cmdEncoder, ce, pr.tempBuff,
								   pl.p.appIndirectBuffer, pl.p.appIndirectBufferOffset, pl.p.appIndirectStride,
								   pl.p.countBuffer, pl.p.countBufferOffset, pl.p.maxDrawCount, pr.clampArgWordsAndFlags);
		}
	}
	if (enc && anyMultiTGMeshEntry) {
		if (enc.dispatchType == MTLDispatchTypeConcurrent) {
			[enc memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		id<MTLComputePipelineState> finalizeCPS =
			cmdEncoder->getCommandEncodingPool()->getCmdFinalizeMeshICBDualRangesMTLComputePipelineState();
		for (const Prepared& pr : prepared) {
			if (pr.needsFinalizeDualRanges && pr.rangeBuff && pr.icbRefBuff) {
				mvkEncodeFinalizeMeshICBDualRanges(cmdEncoder, enc, finalizeCPS,
												   pr.rangeBuff, pr.slotBase, pr.chunkCount, slotStride);
			}
		}
	}
	if (enc && mvkHoistStatsPeriod() != 0) {
		bool emittedObsBarrier = false;
		for (const Prepared& pr : prepared) {
			const Planned& pl = *pr.pl;
			if (pl.viaICB && pl.isMesh && pr.meshBuild.adaptiveDualRange && pr.rangeBuff && pr.icbRefBuff) {
				if (!emittedObsBarrier && enc.dispatchType == MTLDispatchTypeConcurrent) {
					[enc memoryBarrierWithScope: MTLBarrierScopeBuffers];
					emittedObsBarrier = true;
				}
				mvkObserveP04DualRanges(cmdEncoder, enc, pr.rangeBuff, pr.slotBase, pr.chunkCount, slotStride, /*needsBarrier=*/false);
			}
		}
	}
	const bool openedTestBlit = enc && anyICB && mvkICBTestExecFullCapacity();
	if (openedTestBlit) {
		cmdEncoder->getMtlCompute()._exists.descriptorSetData.reset();
		if (cmdEncoder->getDevice()->barriersUseFences()) {
			cmdEncoder->endCurrentMetalEncoding();
			cmdEncoder->setBarrier((1ull << kMVKBarrierStageVertex),
								   (1ull << kMVKBarrierStageVertex) |
								   (1ull << kMVKBarrierStageCopy));
		}
		id<MTLBlitCommandEncoder> testBlit = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseIndirectCountPrep);
		for (const Prepared& pr : prepared) {
			if (pr.pl->viaICB && pr.rangeBuff && pr.icbRefBuff) {
				for (uint32_t c = 0; c < pr.chunkCount; c++) {
					mvkEncodeICBTestForcedRange(cmdEncoder, testBlit, pr.icbs[c], pr.rangeBuff,
												(uint32_t)pr.slotBase + c, slotStride);
				}
			}
		}
		if (cmdEncoder->getDevice()->barriersUseFences()) {
			cmdEncoder->endCurrentMetalEncoding();
			cmdEncoder->setBarrier((1ull << kMVKBarrierStageVertex) | (1ull << kMVKBarrierStageCopy),
			                       (1ull << kMVKBarrierStageVertex) |
			                       (1ull << kMVKBarrierStageObjectMesh));
		}
		prePass.enc = nil;
		prePass.isConcurrent = false;
	} else if (enc) {
		// Return the open compute encoder via prePass so setSubpass() can share it with
		// downstream pre-pass planners and execute the single unconditional finalize block.
		prePass.enc = enc;
		prePass.isConcurrent = (enc.dispatchType == MTLDispatchTypeConcurrent);
	}

	// Publish the plan in chain order (prepared preserves it).
	for (const Prepared& pr : prepared) {
		const Planned& pl = *pr.pl;
		if (pl.viaICB && (!pr.rangeBuff || !pr.icbRefBuff)) { continue; }
		MVKCommandEncoder::MVKHoistedCountDraw& h = cmdEncoder->addHoistedCountDraw();
		h.cmd = pl.cmd;
		h.viaICB = pl.viaICB;
		h.isMesh = pl.isMesh;
		h.hasCountBuffer = (pl.p.countBuffer != nil);
		h.maxDrawCount = pl.p.maxDrawCount;
		h.trackHoist = pl.trackHoist;
		if (pl.viaICB) {
			h.pipeline = pl.st.pipeline;
			h.indexBuffer = (!pl.isMesh && pl.indexed) ? pl.st.ib : MVKIndexMTLBufferBinding{};
			h.primType = pl.isMesh ? 0 : pl.st.primType();
			h.chunkCount = (uint8_t)pr.chunkCount;
			h.icb = pr.icbs[0];
			h.icb1 = (pr.chunkCount > 1) ? pr.icbs[1] : nil;
			cmdEncoder->setHoistedOverflowICBs(h, pr.icbs, pr.chunkCount);
			h.rangeBuff = pr.rangeBuff;
			h.rangeSlotBase = pr.slotBase;
			h.isDualMeshGrid = pl.isMesh && pr.meshBuild.adaptiveDualRange;
			if (pl.trackHoist) { MVK_HOIST_STAT(planIcb); }
		} else {
			h.tempBuff = pr.tempBuff;
			h.argWords = (uint8_t)pr.argWords;
			h.outWords = (uint8_t)pr.outWords;
			h.isDualMeshGrid = pr.isDualMeshGrid;
			if (pl.trackHoist) { MVK_HOIST_STAT(planClamp); }
		}
	}
}

// Platform-tiered subpass GS hoist scratch cap (Jetsam-safe on mobile).
#if MVK_MACOS
static constexpr uint64_t kMVKSubpassGSHoistScratchCap = 64ull * MEBI;
#else
static constexpr uint64_t kMVKSubpassGSHoistScratchCap = 16ull * MEBI;
#endif
// -style per-draw geometry-volume conservation guard: single draws with >= 16,384 GS input
// primitives (e.g. 1.5 MiB vtxOutBuff full-screen draws) benefit from split-pass TA||3D overlap
// and L2-hot vtxOutBuff streaming; hoisting them into one TBDR pass spills Apple9 16 MiB L2/PB.
// Keeps kMVKSubpassGSHoistScratchCap unchanged so small/medium multi-draw subpasses stay hoisted.
static constexpr uint64_t kMVKGSHoistHeavyDrawPrims = 16384u;

// Quiet lookahead mirror of mvkValidateGSDraw() for non-restart hoisted GS draws.
// Never emits reportError() — unhoistable or invalid draws simply fall through to the in-pass path.
static bool mvkTryClassifyGSDrawForHoist(const MVKVulkanGraphicsCommandEncoderState& shadowVk,
										 MVKGraphicsPipeline* pipeline,
										 uint32_t vtxCount,
										 bool indexed,
										 VkPrimitiveTopology& outLiveTopo,
										 MVKGSGatherMode& outGatherMode,
										 uint32_t& outPrimCount) {
	if (!pipeline || !pipeline->isGeometryPipeline() || !pipeline->needsVertexOutputBuffer()) { return false; }
	if (mvkGSTestStaticValidateTopology()) { return false; }
	const bool topologyIsDynamic = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology);
	outLiveTopo = topologyIsDynamic ? shadowVk.getVkPrimitiveTopology() : pipeline->getVkPrimitiveTopology();
	if (outLiveTopo == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM) { return false; }
	if (indexed && shadowVk.isPrimitiveRestartEnabled()) { return false; }

	uint32_t topoIVP = 0;
	bool topoIsAdjacency = false;
	switch (outLiveTopo) {
		case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
			outGatherMode = kMVKGSGatherNone; topoIVP = 1; break;
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
			outGatherMode = kMVKGSGatherNone; topoIVP = 2; break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
			outGatherMode = kMVKGSGatherNone; topoIVP = 3; break;
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
			outGatherMode = kMVKGSGatherLineStrip; topoIVP = 2; break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
			outGatherMode = kMVKGSGatherTriangleStrip; topoIVP = 3; break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
			outGatherMode = kMVKGSGatherTriangleFan; topoIVP = 3; break;
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
			outGatherMode = kMVKGSGatherNone; topoIVP = 4; topoIsAdjacency = true; break;
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
			outGatherMode = kMVKGSGatherLineStripWithAdjacency; topoIVP = 4; topoIsAdjacency = true; break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
			outGatherMode = kMVKGSGatherNone; topoIVP = 6; topoIsAdjacency = true; break;
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
			outGatherMode = kMVKGSGatherTriangleStripWithAdjacency; topoIVP = 6; topoIsAdjacency = true; break;
		default:
			return false;
	}
	const uint32_t ivp = pipeline->getGSInputVertsPerPrim();
	if (ivp != topoIVP || topoIsAdjacency != pipeline->isGSInputAdjacency()) { return false; }
	outPrimCount = (outGatherMode == kMVKGSGatherNone)
		? (vtxCount / ivp)
		: mvkStripFanPrimCount(outGatherMode, vtxCount);
	if (outPrimCount == 0) { return false; }
	const uint32_t gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	if (uint64_t(outPrimCount) * gsInvocations > UINT32_MAX) { return false; }
	return true;
}

static bool mvkPipelineLayoutHasConcurrentUpdateBindings(const MVKGraphicsPipeline* pipeline) {
	const MVKPipelineLayout* pipeLayout = pipeline ? pipeline->getLayout() : nullptr;
	if (!pipeLayout) { return false; }
	const uint32_t setCnt = std::min<uint32_t>(static_cast<uint32_t>(pipeLayout->getDescriptorSetCount()), kMVKMaxDescriptorSetCount);
	for (uint32_t s = 0; s < setCnt; s++) {
		const MVKDescriptorSetLayout* dsl = pipeLayout->getDescriptorSetLayout(s);
		if (!dsl) { continue; }
		if (dsl->hasUpdateAfterBindBindings()) { return true; }
		for (const auto& b : dsl->bindings()) {
			if (b.flags & (MVK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
						   MVK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)) {
				return true;
			}
		}
	}
	return false;
}

void mvkPlanSubpassGSPrep(MVKCommandEncoder* cmdEncoder, MVKCommand* subpassCmd,
						  VkSubpassContents contents, MVKPrePassComputeSession& prePass) {
	cmdEncoder->resetHoistedGSDraws();
	if (!subpassCmd || !subpassCmd->hasGSHoistCandidate()) { return; }
	if (mvkGSTestDisableSubpassHoist() || mvkGSTestNoOOMGuard() || mvkGSTestStaticValidateTopology()) { return; }
	if (cmdEncoder->_cmdBuffer->isImmediateEncoding()) { return; }
	if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->isForceFullStateReissueArmed()) { return; }
	if (contents != VK_SUBPASS_CONTENTS_INLINE) { return; }
	if (cmdEncoder->getCoalescedEndCmd() != nullptr) { return; }
	MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
	if (!subpass || subpass->isMultiview()) { return; }

	MVKVulkanGraphicsCommandEncoderState shadowVk;
	shadowVk.copyGraphicsStateFrom(cmdEncoder->getVkGraphics());
	MVKVulkanSharedCommandEncoderState shadowShared;
	shadowShared.copyFrom(cmdEncoder->getState().vkShared());
	bool ibUnknown = (shadowVk._indexBuffer.mtlBuffer == nil);
	bool pushDescMutated = false;
	bool dbMutated = false;
	bool xfbActive = cmdEncoder->getXfbState().isActive;

	struct PlannedGSDraw {
		const MVKCommand* cmd = nullptr;
		MVKGraphicsPipeline* pipeline = nullptr;
		MVKIndexMTLBufferBinding origIndexBuffer = {};
		id<MTLComputePipelineState> vtxState = nil;
		const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
		const MVKMTLBufferAllocation* gsListBuff = nullptr;
		const MVKMTLBufferAllocation* u8IdxBuff = nullptr;
		uint64_t vtxOutBytes = 0;
		uint64_t listBytes = 0;
		uint64_t u8Bytes = 0;
		uint32_t count = 0;
		uint32_t instanceCount = 0;
		uint32_t firstIndex = 0;
		uint32_t firstVertex = 0;
		int32_t vertexOffset = 0;
		uint32_t firstInstance = 0;
		uint32_t gsPrimCount = 0;
		uint32_t gsMeshRowVerts = 0;
		uint32_t vertexBuffersGeneration = 0;
		VkPrimitiveTopology vkTopology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
		MVKGSGatherMode gsGatherMode = kMVKGSGatherNone;
		MVKSamplerLoweringSlot predictedSlot = MVKSamplerLoweringSlot::Primary;
		bool indexed = false;
		bool needsUint8Convert = false;
		bool provokingVertexMode = false;
		bool valid = false;
	};

	static constexpr size_t kMaxHoistedGSDrawsPerSubpass = 256u;
	MVKSmallVector<PlannedGSDraw, 8> plan;
	uint64_t scratchBytes = 0;
	bool anyDrawNeedsDrawId = false;
	bool anyGather = false;
	bool anyUint8 = false;
	auto* encPool = cmdEncoder->getCommandEncodingPool();
	id<MTLComputePipelineState> gatherCPS = nil;
	id<MTLComputePipelineState> u8CPS = nil;

	// Pass 1: Scan subpass commands and plan eligible non-XFB direct GS draws.
	// Deliberately uses gsCmd/subpassCmd (not cmd/passCmd) to stay disjoint from the hoist lookahead invariant.
	for (MVKCommand* gsCmd = subpassCmd->_next; gsCmd; gsCmd = gsCmd->_next) {
		const MVKGSHoistCmdOp gsOp = gsCmd->getGSHoistCmdOp();
		if (gsOp == kMVKGSHoistCmdStateUpdate) {
			gsCmd->applyToGSHoistShadow(shadowVk, shadowShared, ibUnknown, pushDescMutated, xfbActive);
			continue;
		}
		if (gsOp == kMVKGSHoistCmdDescriptorBufferUpdate) {
			dbMutated = true;
			continue;
		}
		const MVKCommandKind k = gsCmd->getKind();
		if (k == kMVKCommandKindSyncInsidePass ||
			k == kMVKCommandKindExecuteCommands ||
			k == kMVKCommandKindWriteTimestamp ||
			k == kMVKCommandKindBeginRenderPass ||
			k == kMVKCommandKindNextSubpass ||
			k == kMVKCommandKindEndRenderPass ||
			k == kMVKCommandKindBeginRendering ||
			k == kMVKCommandKindEndRendering ||
			k == kMVKCommandKindComputeWork ||
			k == kMVKCommandKindBlitWork ||
			k == kMVKCommandKindASWork ||
			k == kMVKCommandKindRenderPassDisqualifying) {
			break;
		}
		if (gsOp != kMVKGSHoistCmdDraw && gsOp != kMVKGSHoistCmdDrawIndexed) { continue; }

		MVKGraphicsPipeline* pipeline = shadowVk._pipeline;
		if (!pipeline || !pipeline->isGeometryPipeline() || !pipeline->needsVertexOutputBuffer()) { continue; }
		// XFB counter & stream-query soundness: never hoist an XFB-capturing draw.
		if (xfbActive && (pipeline->isGSXfbPipeline() || pipeline->isXfbPipeline())) { continue; }
		// Push-descriptor soundness: if push descriptors were mutated inside this subpass,
		// skip hoisting any draw whose pipeline layout exposes a push-descriptor set.
		if (pushDescMutated && pipeline->getLayout() && pipeline->getLayout()->hasPushDescriptor()) { continue; }
		// Descriptor-buffer soundness: if DB bindings/offsets changed mid-subpass,
		// skip hoisting any DB draw so Feeder VS never reads stale pre-subpass DB bindings.
		if (dbMutated && (mvkIsAnyFlagEnabled(pipeline->getFlags(), VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) ||
		                  (pipeline->getLayout() && pipeline->getLayout()->hasDescriptorBuffer()))) { continue; }
		// Concurrent UPDATE_AFTER_BIND / UPDATE_UNUSED_WHILE_PENDING soundness: if a host thread
		// can flip sampler-lowering masks between setSubpass() and encode(), skip hoisting so a
		// draw-time loweringSlot mismatch cannot execute Feeder VS (and its SSBO/atomic stores) twice.
		if (pipeline->hasLazySamplerLoweringTwin() &&
			mvkPipelineLayoutHasConcurrentUpdateBindings(pipeline)) {
			continue;
		}

		const bool indexed = (gsOp == kMVKGSHoistCmdDrawIndexed);
		uint32_t count = 0, instanceCount = 0, firstVertex = 0, firstIndex = 0, firstInstance = 0;
		int32_t vertexOffset = 0;
		if (indexed) {
			static_cast<const MVKCmdDrawIndexed*>(gsCmd)->getDrawIndexedParams(count, instanceCount, firstIndex, vertexOffset, firstInstance);
		} else {
			static_cast<const MVKCmdDraw*>(gsCmd)->getDrawParams(count, instanceCount, firstVertex, firstInstance);
		}
		if (count == 0 || instanceCount == 0) { continue; }

		VkPrimitiveTopology liveTopo = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
		MVKGSGatherMode gatherMode = kMVKGSGatherNone;
		uint32_t gsPrimCount = 0;
		if (!mvkTryClassifyGSDrawForHoist(shadowVk, pipeline, count, indexed, liveTopo, gatherMode, gsPrimCount)) { continue; }
		if (uint64_t(gsPrimCount) * instanceCount >= kMVKGSHoistHeavyDrawPrims) { continue; }

		bool needsUint8 = false;
		uint64_t u8Bytes = 0;
		if (indexed) {
			const auto& ibb = shadowVk._indexBuffer;
			if (ibUnknown || !ibb.mtlBuffer) { continue; }
			if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8) {
				if (MVKCommandEncoder::occupancyTestUint8StageCopy()) { continue; }
				if (ibb.size == 0 || ibb.offset >= ibb.mtlBuffer.length || ibb.size > ibb.mtlBuffer.length - ibb.offset) { continue; }
				if (firstIndex >= ibb.size || count > ibb.size - firstIndex) { continue; }
				if (!u8CPS) { u8CPS = encPool->getConvertUint8IndicesMTLComputePipelineState(); }
				if (!u8CPS) { continue; }
				needsUint8 = true;
				u8Bytes = uint64_t(count) * 2ull;
			} else {
				const size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType);
				const uint64_t idxByteOff = uint64_t(firstIndex) * idxSize;
				const uint64_t drawIdxBytes = uint64_t(count) * idxSize;
				if (ibb.size == 0 || ibb.offset >= ibb.mtlBuffer.length || ibb.size > ibb.mtlBuffer.length - ibb.offset ||
					idxByteOff >= ibb.size || drawIdxBytes > ibb.size - idxByteOff) {
					continue;
				}
			}
		}

		if (gatherMode != kMVKGSGatherNone) {
			if (!gatherCPS) { gatherCPS = encPool->getCmdDrawGSGatherStripToListMTLComputePipelineState(); }
			if (!gatherCPS) { continue; }
		}

		MVKDynamicSamplerLoweringReq dynReq = mvkComputeDynamicSamplerLoweringMask(pipeline, shadowVk._descriptorSets);
		MVKSamplerLoweringSlot predictedSlot = pipeline->resolveSamplerLoweringSlot(dynReq);
		if (!pipeline->hasValidMTLPipelineStates(predictedSlot) || !pipeline->getMainPipelineState(predictedSlot)) { continue; }
		id<MTLComputePipelineState> vtxState = nil;
		if (!indexed) {
			vtxState = pipeline->getTessVertexStageState(predictedSlot);
		} else if (shadowVk._indexBuffer.mtlIndexType == MTLIndexTypeUInt16 || needsUint8) {
			vtxState = pipeline->getTessVertexStageIndex16State(predictedSlot);
		} else {
			vtxState = pipeline->getTessVertexStageIndex32State(predictedSlot);
		}
		if (!vtxState || vtxState.threadExecutionWidth == 0) { continue; }

		const uint32_t gsStride = pipeline->getGSInputRecordStride();
		const uint32_t gsIVP = pipeline->getGSInputVertsPerPrim();
		const uint32_t gsMeshRowVerts = mvkGSFeederRowVerts(count);
		if (gsStride == 0 || gsIVP == 0) { continue; }
		if (uint64_t(gsMeshRowVerts) > UINT64_MAX / instanceCount) { continue; }
		const uint64_t vtxRecs = uint64_t(gsMeshRowVerts) * instanceCount;
		if (vtxRecs > UINT64_MAX / gsStride) { continue; }
		const uint64_t vtxOutBytes = vtxRecs * gsStride;
		uint64_t listBytes = 0;
		if (gatherMode != kMVKGSGatherNone) {
			if (uint64_t(gsPrimCount) > UINT64_MAX / gsIVP) { continue; }
			const uint64_t outVtx = uint64_t(gsPrimCount) * gsIVP;
			if (outVtx > UINT64_MAX / instanceCount) { continue; }
			const uint64_t listRecs = outVtx * instanceCount;
			if (listRecs > UINT64_MAX / gsStride) { continue; }
			listBytes = listRecs * gsStride;
		}
		if (vtxOutBytes > kMVKSubpassGSHoistScratchCap ||
			listBytes > kMVKSubpassGSHoistScratchCap - vtxOutBytes ||
			u8Bytes > kMVKSubpassGSHoistScratchCap - vtxOutBytes - listBytes) {
			break;
		}
		const uint64_t drawBytes = vtxOutBytes + listBytes + u8Bytes;
		if (drawBytes == 0 || scratchBytes > kMVKSubpassGSHoistScratchCap - drawBytes) { break; }
		scratchBytes += drawBytes;

		PlannedGSDraw pd;
		pd.cmd = gsCmd;
		pd.pipeline = pipeline;
		pd.origIndexBuffer = shadowVk._indexBuffer;
		pd.vtxState = vtxState;
		pd.vtxOutBytes = vtxOutBytes;
		pd.listBytes = listBytes;
		pd.u8Bytes = u8Bytes;
		pd.count = count;
		pd.instanceCount = instanceCount;
		pd.firstIndex = firstIndex;
		pd.firstVertex = firstVertex;
		pd.vertexOffset = vertexOffset;
		pd.firstInstance = firstInstance;
		pd.gsPrimCount = gsPrimCount;
		pd.gsMeshRowVerts = gsMeshRowVerts;
		pd.vertexBuffersGeneration = shadowVk._vertexBuffersGeneration;
		pd.vkTopology = liveTopo;
		pd.gsGatherMode = gatherMode;
		pd.predictedSlot = predictedSlot;
		pd.indexed = indexed;
		pd.needsUint8Convert = needsUint8;
		pd.provokingVertexMode = shadowVk.getProvokingVertexMode();
		if (pipeline->needsDrawIdBuffer()) { anyDrawNeedsDrawId = true; }
		if (gatherMode != kMVKGSGatherNone) { anyGather = true; }
		if (needsUint8) { anyUint8 = true; }
		plan.push_back(pd);
		if (plan.size() >= kMaxHoistedGSDrawsPerSubpass) { break; }
	}

	if (plan.empty()) { return; }

	// Pass 2: Pre-allocate all disjoint temp buffers up front (OOM-safe).
	const MVKMTLBufferAllocation* tempDrawIDBuff = nullptr;
	if (anyDrawNeedsDrawId) {
		tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(sizeof(uint32_t));
		if (!tempDrawIDBuff || !tempDrawIDBuff->_mtlBuffer || !mvkValidWritableTempAlloc(tempDrawIDBuff) || cmdEncoder->shouldSkipOOMPass()) {
			return;
		}
		memset((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset, 0, sizeof(uint32_t));
	}

	uint32_t validDraws = 0;
	anyGather = false;
	anyUint8 = false;
	for (auto& pd : plan) {
		if (cmdEncoder->shouldSkipOOMPass()) { break; }
		pd.vtxOutBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)pd.vtxOutBytes, true);
		if (!mvkValidWritableTempAlloc(pd.vtxOutBuff) || cmdEncoder->shouldSkipOOMPass()) { break; }
		if (pd.gsGatherMode != kMVKGSGatherNone) {
			pd.gsListBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)pd.listBytes, true);
			if (!mvkValidWritableTempAlloc(pd.gsListBuff) || cmdEncoder->shouldSkipOOMPass()) { break; }
		}
		if (pd.needsUint8Convert) {
			pd.u8IdxBuff = cmdEncoder->getTempMTLBuffer((NSUInteger)pd.u8Bytes, true);
			if (!mvkValidWritableTempAlloc(pd.u8IdxBuff) || cmdEncoder->shouldSkipOOMPass()) { break; }
		}
		pd.valid = true;
		validDraws++;
		if (pd.gsGatherMode != kMVKGSGatherNone) { anyGather = true; }
		if (pd.needsUint8Convert) { anyUint8 = true; }
	}
	if (validDraws == 0 || cmdEncoder->shouldSkipOOMPass()) { return; }

	// Pass 3: Encode Phase 0 (optional uint8 index converts) -> Phase 1 (parallel feeders) ->
	// Phase 2 (parallel coalesced uint4 gathers) onto the shared MVKPrePassComputeSession.
	bool resetTracker = (prePass.enc != nil);
	id<MTLComputeCommandEncoder> ce = prePass.enc;
	if (!ce) {
		if (validDraws == 1u || cmdEncoder->liveComputeEncoderIsConcurrent()) {
			ce = cmdEncoder->prepareCoalescedIndirectCountPrep();
			if (ce) { resetTracker = true; }
		}
		if (!ce) {
			cmdEncoder->endCurrentMetalEncoding();
			ce = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseIndirectCountPrep, validDraws > 1u);
		}
		prePass.enc = ce;
		prePass.isConcurrent = (ce.dispatchType == MTLDispatchTypeConcurrent);
	}
	if (!ce) { return; }
	prePass.hasHoistedGS = true;

	MVKMetalComputeCommandEncoderState& mtlCompute = cmdEncoder->getMtlCompute();
	if (resetTracker) {
		// Prior planner or coalesced app compute encoder may have bound raw compute state;
		// reset our tracker so Phase 0/1 never assumes stale pipeline or buffer slots.
		mtlCompute.reset();
	}
	const auto& mtlFeats = cmdEncoder->getMetalFeatures();

	// Phase 0: Concurrent uint8 -> uint16 index slice conversions (disjoint temp buffers).
	if (anyUint8 && u8CPS) {
		const NSUInteger tgWidth = std::min(u8CPS.maxTotalThreadsPerThreadgroup, cmdEncoder->getMTLDevice().maxThreadsPerThreadgroup.width);
		if (tgWidth == 0) {
			for (auto& pd : plan) {
				if (pd.needsUint8Convert) { pd.valid = false; }
			}
		} else {
			for (auto& pd : plan) {
				if (!pd.valid || !pd.needsUint8Convert || !pd.u8IdxBuff) { continue; }
				const NSUInteger numIndices = pd.count;
				const NSUInteger srcBaseOffset = pd.origIndexBuffer.offset + pd.firstIndex;
				const NSUInteger tgCount = numIndices / tgWidth;
				const NSUInteger remainder = numIndices % tgWidth;
				mtlCompute.bindPipeline(ce, u8CPS);
				mtlCompute.bindBuffer(ce, pd.origIndexBuffer.mtlBuffer, srcBaseOffset, 0);
				mtlCompute.bindBuffer(ce, pd.u8IdxBuff->_mtlBuffer, pd.u8IdxBuff->_offset, 1);
				if (tgCount > 0) {
					[ce dispatchThreadgroups: MTLSizeMake(tgCount, 1, 1)
					   threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
				}
				if (remainder > 0) {
					if (tgCount > 0) {
						const NSUInteger converted = tgCount * tgWidth;
						mtlCompute.bindBuffer(ce, pd.origIndexBuffer.mtlBuffer, srcBaseOffset + converted, 0);
						mtlCompute.bindBuffer(ce, pd.u8IdxBuff->_mtlBuffer, pd.u8IdxBuff->_offset + converted * 2, 1);
					}
					[ce dispatchThreadgroups: MTLSizeMake(1, 1, 1)
					   threadsPerThreadgroup: MTLSizeMake(remainder, 1, 1)];
				}
			}
			if (prePass.isConcurrent) {
				[ce memoryBarrierWithScope: MTLBarrierScopeBuffers];
			}
		}
	}

	// Phase 1: Concurrent independent Feeder VS dispatches (0 inter-feeder barriers) using
	// single-shadow lockstep replay and fine-grained dirty-mask invalidation (0 per-draw heap
	// allocs, warm _samplerRecordGatherState, and preserved _vertexBoundsKey/VertexRobustness).
	shadowVk.copyGraphicsStateFrom(cmdEncoder->getVkGraphics());
	shadowShared.copyFrom(cmdEncoder->getState().vkShared());
	ibUnknown = (shadowVk._indexBuffer.mtlBuffer == nil);
	pushDescMutated = false;
	xfbActive = cmdEncoder->getXfbState().isActive;
	mtlCompute.invalidateNonRobustGraphicsResources(kMVKGSHoistDirtyAll);

	const bool savedIsIndexed = cmdEncoder->_isIndexedDraw;
	const MVKSamplerLoweringSlot savedSlot = cmdEncoder->_drawSamplerLoweringSlot;
	MVKCommand* replayCmd = subpassCmd->_next;
	uint8_t dirtyMask = kMVKGSHoistDirtyNone;
	MVKGraphicsPipeline* prevPipeline = nullptr;
	MVKSamplerLoweringSlot prevSlot = MVKSamplerLoweringSlot::Primary;
	uint32_t dispatched = 0;

	for (auto& pd : plan) {
		while (replayCmd && replayCmd != pd.cmd) {
			if (replayCmd->getGSHoistCmdOp() == kMVKGSHoistCmdStateUpdate) {
				dirtyMask |= replayCmd->applyToGSHoistShadow(shadowVk, shadowShared, ibUnknown, pushDescMutated, xfbActive);
			}
			replayCmd = replayCmd->_next;
		}
		if (replayCmd == pd.cmd) {
			replayCmd = replayCmd->_next;
		}
		if (!pd.valid) { continue; }

		if (dispatched > 0) {
			if (pd.predictedSlot != prevSlot || pd.pipeline != prevPipeline) {
				dirtyMask |= (kMVKGSHoistDirtySwizzle | kMVKGSHoistDirtySampRec);
			}
			if (dirtyMask != kMVKGSHoistDirtyNone) {
				mtlCompute.invalidateNonRobustGraphicsResources(dirtyMask);
			}
		}
		dirtyMask = kMVKGSHoistDirtyNone;
		prevPipeline = pd.pipeline;
		prevSlot = pd.predictedSlot;
		dispatched++;

		cmdEncoder->_isIndexedDraw = pd.indexed;
		cmdEncoder->_drawSamplerLoweringSlot = pd.predictedSlot;
		const MVKIndexMTLBufferBinding savedShadowIB = shadowVk._indexBuffer;
		if (pd.u8IdxBuff) {
			shadowVk._indexBuffer.mtlBuffer = pd.u8IdxBuff->_mtlBuffer;
			shadowVk._indexBuffer.offset = pd.u8IdxBuff->_offset;
			shadowVk._indexBuffer.mtlIndexType = MTLIndexTypeUInt16;
		}
		mtlCompute.prepareRenderDispatch(ce, *cmdEncoder, shadowVk, shadowShared, kMVKShaderStageVertex);
		if (cmdEncoder->shouldSkipOOMPass()) {
			if (pd.u8IdxBuff) { shadowVk._indexBuffer = savedShadowIB; }
			pd.valid = false;
			break;
		}

		const auto& vtxIB = pd.pipeline->getImplicitBuffers(kMVKShaderStageVertex, pd.predictedSlot);
		const uint32_t outIdx = vtxIB.ids[MVKImplicitBuffer::Output];
		if (outIdx < kMVKMaxBufferCount) {
			mtlCompute.bindBuffer(ce, pd.vtxOutBuff->_mtlBuffer, pd.vtxOutBuff->_offset, outIdx);
			if (outIdx < kMVKMaxDescriptorSetCount) { mtlCompute._exists.descriptorSetData.clear(outIdx); }
		}
		if (pd.pipeline->needsDrawIdBuffer() && tempDrawIDBuff) {
			const uint32_t drawIdIdx = vtxIB.ids[MVKImplicitBuffer::DrawId];
			if (drawIdIdx < kMVKMaxBufferCount) {
				mtlCompute.bindBuffer(ce, tempDrawIDBuff->_mtlBuffer, tempDrawIDBuff->_offset, drawIdIdx);
				if (drawIdIdx < kMVKMaxDescriptorSetCount) { mtlCompute._exists.descriptorSetData.clear(drawIdIdx); }
			}
		}
		if (pd.indexed) {
			const auto& ib = shadowVk._indexBuffer;
			const size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ib.mtlIndexType);
			const uint32_t indexIdx = vtxIB.ids[MVKImplicitBuffer::Index];
			const NSUInteger idxByteOff = pd.u8IdxBuff ? 0 : (pd.firstIndex * idxSize);
			if (indexIdx < kMVKMaxBufferCount) {
				mtlCompute.bindBuffer(ce, ib.mtlBuffer, ib.offset + idxByteOff, indexIdx);
				if (indexIdx < kMVKMaxDescriptorSetCount) { mtlCompute._exists.descriptorSetData.clear(indexIdx); }
			}
		}

		const NSUInteger originX = pd.indexed ? (NSUInteger)pd.vertexOffset : (NSUInteger)pd.firstVertex;
		[ce setStageInRegion: MTLRegionMake2D(originX, pd.firstInstance, pd.count, pd.instanceCount)];
		MVKCommandEncoderState::offsetZeroDivisorVertexBuffersForCompute(ce, shadowVk, mtlCompute, pd.pipeline, pd.firstInstance);

		if (pd.u8IdxBuff) {
			shadowVk._indexBuffer = savedShadowIB;
		}

		const NSUInteger tew = pd.vtxState.threadExecutionWidth;
		if (mtlFeats.nonUniformThreadgroups) {
			[ce dispatchThreads: MTLSizeMake(pd.count, pd.instanceCount, 1)
		  threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		} else {
			[ce dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(pd.count, tew), pd.instanceCount, 1)
			   threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		}
	}
	cmdEncoder->_isIndexedDraw = savedIsIndexed;
	cmdEncoder->_drawSamplerLoweringSlot = savedSlot;
	if (cmdEncoder->shouldSkipOOMPass()) { return; }

	// Phase 2: Concurrent independent topology gathers (at most 1 buffer barrier).
	if (anyGather) {
		if (prePass.isConcurrent) {
			[ce memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		for (auto& pd : plan) {
			if (!pd.valid || pd.gsGatherMode == kMVKGSGatherNone) { continue; }
			const MVKMTLBufferAllocation* gathered = mvkEncodeGSGatherStripToList(
				cmdEncoder, ce, pd.pipeline, pd.vtxOutBuff, pd.gsPrimCount, pd.gsGatherMode,
				pd.gsMeshRowVerts, pd.instanceCount, pd.gsListBuff);
			if (!gathered) { pd.valid = false; }
		}
	}
	if (cmdEncoder->shouldSkipOOMPass()) { return; }

	// Publish verified MVKHoistedGSDraw entries in chain order.
	for (const auto& pd : plan) {
		if (!pd.valid) { continue; }
		MVKCommandEncoder::MVKHoistedGSDraw& h = cmdEncoder->addHoistedGSDraw();
		h.cmd = pd.cmd;
		h.pipeline = pd.pipeline;
		h.meshInputBuff = (pd.gsGatherMode != kMVKGSGatherNone) ? pd.gsListBuff : pd.vtxOutBuff;
		h.indexBuffer = pd.origIndexBuffer;
		h.gsPrimCount = pd.gsPrimCount;
		h.gsMeshRowVerts = (pd.gsGatherMode != kMVKGSGatherNone)
			? (pd.gsPrimCount * pd.pipeline->getGSInputVertsPerPrim())
			: pd.gsMeshRowVerts;
		h.vertexBuffersGeneration = pd.vertexBuffersGeneration;
		h.vkTopology = pd.vkTopology;
		h.loweringSlot = pd.predictedSlot;
		h.indexed = pd.indexed;
		h.provokingVertexMode = pd.provokingVertexMode;
		h.primitiveRestart = false;
	}
}

// Draw-time half of the hoist for the ICB class: verify the prediction the prep was baked
// against, then execute in-pass. Returns false when live state disagrees (the caller then takes
// the per-draw path — one restart, exactly today's cost). What is compared is precisely what the
// GPU-encoded commands depend on: the pipeline (eligibility + PSO the ICB inherits), the picked
// primitive type (baked into every command), and — indexed — the index buffer whose GPU address
// and index type are baked in. Everything else the ICB inherits from the encoder at execute time.
// Do NOT compare live.loweringSlot against the pass-start prediction: inheritPipelineState and
// inheritBuffers ICBs bake zero sampler-lowering state, and mvkCanUseICBForPlainCountDraw(live, ...) +
// mvkExecuteDrawsICBChunks() already verify and bind the live drawSamplerLoweringSlot() twin PSO.
static bool mvkExecuteHoistedDrawsICB(MVKCommandEncoder* cmdEncoder, MVKCommandEncoder::MVKHoistedCountDraw* h, uint32_t srcStride, bool indexed) {
	MVKCountDrawState live = mvkCaptureCountDrawState(cmdEncoder);
	if ( !mvkCanUseICBForPlainCountDraw(live, cmdEncoder->getSubpass()->isMultiview(),
										 cmdEncoder->getDevice()->disableIndirectCountICB(),
										 cmdEncoder->getMVKConfig(), h->maxDrawCount, srcStride, indexed) ) { return false; }
	if (live.pipeline != h->pipeline) { return false; }
	if (live.primType() != h->primType) { return false; }
	if (indexed && (live.ib.mtlBuffer != h->indexBuffer.mtlBuffer ||
					live.ib.offset != h->indexBuffer.offset ||
					live.ib.size != h->indexBuffer.size ||
					live.ib.mtlIndexType != h->indexBuffer.mtlIndexType)) { return false; }
	if (h->chunkCount == 0 || h->chunkCount > kMVKICBMaxChunks) { return false; }
	id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks] = {};
	for (uint32_t c = 0; c < h->chunkCount; c++) {
		icbs[c] = cmdEncoder->getHoistedCountDrawICB(*h, c);
		if ( !icbs[c] ) { return false; }
	}
	cmdEncoder->restartMetalRenderPassIfNeeded();	// only if something else already ended the pass
	mvkExecuteDrawsICBChunks(cmdEncoder, live.pipeline, icbs, h->chunkCount, h->rangeBuff, h->rangeSlotBase,
							 mvkICBChunkSlotStride(cmdEncoder), indexed ? &h->indexBuffer : nullptr, kMVKPlainICBStages);
	MVK_HOIST_STAT(execIcb);
	return true;
}

// Draw-time half for the clamp class: the clamped temp is state-independent, but the DECISION
// was predicted (clamp = "not ICB-eligible"); a live state that would now take the ICB path is a
// misprediction and goes per-draw (ICB with restart, today's path) rather than looping a
// possibly ICB-range count on the CPU. Returns whether the hoisted temp was taken.
static bool mvkTakeHoistedClamp(MVKCommandEncoder* cmdEncoder, MVKCommandEncoder::MVKHoistedCountDraw* h, uint32_t srcStride, bool indexed) {
	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, h->maxDrawCount, srcStride, indexed)) { return false; }
	MVK_HOIST_STAT(execClamp);
	return true;
}

// See mvkExecuteHoistedDrawsICB: inheritPipelineState mesh ICBs bake zero sampler-lowering state,
// and mvkCanUseICBForMeshCountDraw + mvkExecuteDrawsICBChunks verify and bind liveSlot.
static bool mvkExecuteHoistedMeshDrawsICB(MVKCommandEncoder* cmdEncoder, MVKCommandEncoder::MVKHoistedCountDraw* h, uint32_t srcStride) {
	MVKGraphicsPipeline* livePipe = cmdEncoder->getGraphicsPipeline();
	MVKSamplerLoweringSlot liveSlot = cmdEncoder->drawSamplerLoweringSlot();
	if ( !mvkCanUseICBForMeshCountDraw(livePipe, liveSlot, cmdEncoder->getDevice()->disableIndirectCountICB(),
										h->maxDrawCount, srcStride) ) { return false; }
	if (livePipe != h->pipeline) { return false; }
	if (h->chunkCount == 0 || h->chunkCount > kMVKICBMaxChunks) { return false; }
	id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks] = {};
	for (uint32_t c = 0; c < h->chunkCount; c++) {
		icbs[c] = cmdEncoder->getHoistedCountDrawICB(*h, c);
		if ( !icbs[c] ) { return false; }
	}
	const bool noMeshOnlySlab = mvkICBTestNoMeshOnlySlab();
	id<MTLRenderPipelineState> overridePSO = nil;
	if ( !livePipe->hasTaskStage() && !noMeshOnlySlab ) {
		bool companionFailed = false;
		overridePSO = livePipe->getMeshICBCompanionPSO(liveSlot, &companionFailed);
		if (companionFailed) { return false; }
	}
	// If Pass 3 built dual ranges (fastNativeRange + companionRange), we MUST have a non-nil
	// companionPSO to execute companionRange; otherwise fall back cleanly to per-draw.
	if (h->isDualMeshGrid && (overridePSO == nil || noMeshOnlySlab)) { return false; }
	MTLRenderStages icbStages = MTLRenderStageMesh | MTLRenderStageFragment;
	if (livePipe->hasTaskStage() || overridePSO != nil) { icbStages |= MTLRenderStageObject; }
	cmdEncoder->restartMetalRenderPassIfNeeded();
	mvkExecuteDrawsICBChunks(cmdEncoder, livePipe, icbs, h->chunkCount, h->rangeBuff, h->rangeSlotBase,
							 mvkICBChunkSlotStride(cmdEncoder), nullptr, icbStages, overridePSO, h->isDualMeshGrid);
	if (h->trackHoist) { MVK_HOIST_STAT(execIcb); }
	return true;
}

static bool mvkTakeHoistedMeshClamp(MVKCommandEncoder* cmdEncoder, MVKCommandEncoder::MVKHoistedCountDraw* h, uint32_t srcStride) {
	MVKGraphicsPipeline* livePipe = cmdEncoder->getGraphicsPipeline();
	MVKSamplerLoweringSlot liveSlot = cmdEncoder->drawSamplerLoweringSlot();
	if (h->isDualMeshGrid) {
		if (!livePipe || !livePipe->isMeshShaderPipeline() || livePipe->hasTaskStage() ||
			mvkMeshTestNoSlabCompanion() || livePipe->getMeshSlabCompanionPSO(liveSlot) == nil) {
			return false;
		}
	}
	if (mvkCanUseICBForMeshCountDraw(livePipe, liveSlot,
									 cmdEncoder->getDevice()->disableIndirectCountICB(),
									 h->maxDrawCount, srcStride)) { return false; }
	if (h->trackHoist) { MVK_HOIST_STAT(execClamp); }
	return true;
}

void MVKCmdDrawIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if (_drawCount == 0) { return; }
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	cmdEncoder->prepareSamplerLoweringPipeline();

	MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this);
	const bool trackHoist = h || mvkICBCountInRange(_drawCount);
	MVKHoistDrawStatScope hoistStatScope(trackHoist);
	if (h) {
		if (h->viaICB && mvkExecuteHoistedDrawsICB(cmdEncoder, h, _appIndirectStride, false)) { return; }
		MVK_HOIST_STAT(mispred);
	}
	if (trackHoist) { MVK_HOIST_STAT(legacy); }

	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, _drawCount, _appIndirectStride, false)) {
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodePlainDrawsICB(cmdEncoder, _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
								   nil, 0, _drawCount, nullptr)) { return; }
	}

	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
	encodeLoop(cmdEncoder);
}

void MVKCmdDrawIndexedIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if (_drawCount == 0) { return; }
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	cmdEncoder->prepareSamplerLoweringPipeline();

	MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this);
	const bool trackHoist = h || mvkICBCountInRange(_drawCount);
	MVKHoistDrawStatScope hoistStatScope(trackHoist);
	if (h) {
		if (h->viaICB && mvkExecuteHoistedDrawsICB(cmdEncoder, h, _appIndirectStride, true)) { return; }
		MVK_HOIST_STAT(mispred);
	}
	if (trackHoist) { MVK_HOIST_STAT(legacy); }

	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, _drawCount, _appIndirectStride, true)) {
		const MVKIndexMTLBufferBinding& ibb = cmdEncoder->getVkGraphics()._indexBuffer;
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodePlainDrawsICB(cmdEncoder, _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
								   nil, 0, _drawCount, &ibb)) { return; }
	}

	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
	encodeLoop(cmdEncoder, cmdEncoder->getVkGraphics()._indexBuffer);
}

void MVKCmdDrawIndirectCount::encode(MVKCommandEncoder* cmdEncoder) {
	if (_maxDrawCount == 0) {
		mvkNoteIndirectCountDraw(0, false);
		MVKHoistDrawStatScope hoistStatScope;
		if (cmdEncoder->isCountObsArmed()) {
			cmdEncoder->observeZeroMaxIndirectCount(_countMTLBuffer, _countMTLBufferOffset);
		}
		return;
	}
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	cmdEncoder->prepareSamplerLoweringPipeline();

	bool forceMax = mvkShouldForceMaxIndirectDrawCount(getMVKConfig(), _maxDrawCount);
	mvkNoteIndirectCountDraw(_maxDrawCount, forceMax);
	if (forceMax) {
		// Skip the count buffer entirely: draw the app's argument buffer as a plain
		// maxDrawCount-wide multi-draw (MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT).
		_mtlIndirectBuffer = _appIndirectBuffer;
		_mtlIndirectBufferOffset = _appIndirectBufferOffset;
		_mtlIndirectBufferStride = _appIndirectStride;
		_drawCount = _maxDrawCount;
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		MVKCmdDrawIndirect::encodeLoop(cmdEncoder);
		return;
	}
	MVKHoistDrawStatScope hoistStatScope;

	// Prep hoist: this draw's clamp / ICB build was encoded at pass start (mvkPlanIndirectCountPrep).
	// Verify the prediction and execute in-pass; on any disagreement fall through to the per-draw path.
	if (MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this)) {
		if (h->viaICB) {
			if (mvkExecuteHoistedDrawsICB(cmdEncoder, h, _appIndirectStride, false)) { return; }
		} else if (mvkTakeHoistedClamp(cmdEncoder, h, _appIndirectStride, false)) {
			_mtlIndirectBuffer = h->tempBuff->_mtlBuffer;
			_mtlIndirectBufferOffset = h->tempBuff->_offset;
			_mtlIndirectBufferStride = h->argWords * (uint32_t)sizeof(uint32_t);	// 16 B, tightly packed
			_drawCount = _maxDrawCount;
			cmdEncoder->restartMetalRenderPassIfNeeded();
			if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
			MVKCmdDrawIndirect::encodeLoop(cmdEncoder);
			return;
		}
		MVK_HOIST_STAT(mispred);
	}
	MVK_HOIST_STAT(legacy);

	// the no-adjustment plain class at ICB-worthy counts takes the GPU-encoded
	// fast path; everything else (and any pooled-resource failure) keeps the clamp+loop below.
	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, _maxDrawCount, _appIndirectStride, false)) {
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodePlainDrawsICB(cmdEncoder, _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
								   _countMTLBuffer, _countMTLBufferOffset, _maxDrawCount, nullptr)) { return; }
	}

	if (cmdEncoder->shouldSkipOOMOrFailedRenderPass()) { return; }
	// Mesh shader: compact the app buffer against min(*countBuffer, maxDrawCount) into a temp
	// buffer of maxDrawCount tightly-packed 16 B blocks (VkDrawIndirectCommand; tail zeroed = no-op
	// draws), then hand it to the base MVKCmdDrawIndirect as a maxDrawCount-wide multi-draw. The base
	// restarts the render pass itself (restartMetalRenderPassIfNeeded) and composes the app buffer
	// through the GS/tess/xfb/multiview convert chains exactly as a normal indirect buffer.
	const uint32_t kArgWords = 4;	// VkDrawIndirectCommand = 4x uint32
	const MVKMTLBufferAllocation* tempBuff = encodeClampIndirectDrawCount(cmdEncoder,
		_appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
		_countMTLBuffer, _countMTLBufferOffset, _maxDrawCount, kArgWords);
	if ( !tempBuff ) { return; }		// maxDrawCount over the budget cap — structured reject.

	_mtlIndirectBuffer = tempBuff->_mtlBuffer;
	_mtlIndirectBufferOffset = tempBuff->_offset;
	_mtlIndirectBufferStride = kArgWords * (uint32_t)sizeof(uint32_t);	// 16 B, tightly packed
	_drawCount = _maxDrawCount;
	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
	MVKCmdDrawIndirect::encodeLoop(cmdEncoder);
}


#pragma mark -
#pragma mark MVKCmdDrawIndexedIndirectCount

VkResult MVKCmdDrawIndexedIndirectCount::setContent(MVKCommandBuffer* cmdBuff,
													VkBuffer buffer,
													VkDeviceSize offset,
													VkBuffer countBuffer,
													VkDeviceSize countBufferOffset,
													uint32_t maxDrawCount,
													uint32_t stride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	MVKBuffer* mvkCountBuffer = (MVKBuffer*)countBuffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased()) ||
							  (mvkCountBuffer && mvkCountBuffer->isSparseAliased());
	_appIndirectBuffer = mvkBuffer->getMTLBuffer();
	_appIndirectBufferOffset = mvkBuffer->getMTLBufferOffset() + offset;
	_appIndirectBufferEnd = mvkBuffer->getMTLBufferOffset() + mvkBuffer->getByteCount();
	_appIndirectStride = stride;
	_countMTLBuffer = mvkCountBuffer->getMTLBuffer();
	_countMTLBufferOffset = mvkCountBuffer->getMTLBufferOffset() + countBufferOffset;
	_maxDrawCount = maxDrawCount;
	if (maxDrawCount > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

void MVKCmdDrawIndexedIndirectCount::encode(MVKCommandEncoder* cmdEncoder) {
	if (_maxDrawCount == 0) {
		mvkNoteIndirectCountDraw(0, false);
		MVKHoistDrawStatScope hoistStatScope;
		if (cmdEncoder->isCountObsArmed()) {
			cmdEncoder->observeZeroMaxIndirectCount(_countMTLBuffer, _countMTLBufferOffset);
		}
		return;
	}
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	cmdEncoder->prepareSamplerLoweringPipeline();

	bool forceMax = mvkShouldForceMaxIndirectDrawCount(getMVKConfig(), _maxDrawCount);
	mvkNoteIndirectCountDraw(_maxDrawCount, forceMax);
	if (forceMax) {
		// As MVKCmdDrawIndirectCount, against the bound index buffer.
		_mtlIndirectBuffer = _appIndirectBuffer;
		_mtlIndirectBufferOffset = _appIndirectBufferOffset;
		_mtlIndirectBufferStride = _appIndirectStride;
		_drawCount = _maxDrawCount;
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		MVKCmdDrawIndexedIndirect::encodeLoop(cmdEncoder, cmdEncoder->getVkGraphics()._indexBuffer);
		return;
	}
	MVKHoistDrawStatScope hoistStatScope;

	// Prep hoist (see MVKCmdDrawIndirectCount::encode).
	if (MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this)) {
		if (h->viaICB) {
			if (mvkExecuteHoistedDrawsICB(cmdEncoder, h, _appIndirectStride, true)) { return; }
		} else if (mvkTakeHoistedClamp(cmdEncoder, h, _appIndirectStride, true)) {
			_mtlIndirectBuffer = h->tempBuff->_mtlBuffer;
			_mtlIndirectBufferOffset = h->tempBuff->_offset;
			_mtlIndirectBufferStride = h->argWords * (uint32_t)sizeof(uint32_t);	// 20 B, tightly packed
			_drawCount = _maxDrawCount;
			cmdEncoder->restartMetalRenderPassIfNeeded();
			if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
			MVKCmdDrawIndexedIndirect::encodeLoop(cmdEncoder, cmdEncoder->getVkGraphics()._indexBuffer);
			return;
		}
		MVK_HOIST_STAT(mispred);
	}
	MVK_HOIST_STAT(legacy);

	// the indexed ICB fast path additionally requires a bound non-uint8 index
	// buffer (uint8 keeps the loop path, which converts it; rare in modern content) — folded
	// into the gate's indexed arm.
	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, _maxDrawCount, _appIndirectStride, true)) {
		const MVKIndexMTLBufferBinding& ibb = cmdEncoder->getVkGraphics()._indexBuffer;
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodePlainDrawsICB(cmdEncoder, _appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
								   _countMTLBuffer, _countMTLBufferOffset, _maxDrawCount, &ibb)) { return; }
	}

	if (cmdEncoder->shouldSkipOOMOrFailedRenderPass()) { return; }
	// As MVKCmdDrawIndirectCount but with 20 B VkDrawIndexedIndirectCommand blocks; the base
	// MVKCmdDrawIndexedIndirect draws them against the currently-bound index buffer.
	const uint32_t kArgWords = 5;	// VkDrawIndexedIndirectCommand = 5x uint32
	const MVKMTLBufferAllocation* tempBuff = encodeClampIndirectDrawCount(cmdEncoder,
		_appIndirectBuffer, _appIndirectBufferOffset, _appIndirectStride,
		_countMTLBuffer, _countMTLBufferOffset, _maxDrawCount, kArgWords);
	if ( !tempBuff ) { return; }		// maxDrawCount over the budget cap — structured reject.

	_mtlIndirectBuffer = tempBuff->_mtlBuffer;
	_mtlIndirectBufferOffset = tempBuff->_offset;
	_mtlIndirectBufferStride = kArgWords * (uint32_t)sizeof(uint32_t);	// 20 B, tightly packed
	_drawCount = _maxDrawCount;
	cmdEncoder->restartMetalRenderPassIfNeeded();
	if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
	MVKCmdDrawIndexedIndirect::encodeLoop(cmdEncoder, cmdEncoder->getVkGraphics()._indexBuffer);
}

#pragma mark -
#pragma mark MVKCmdDrawMeshTasks

// Mesh shader: bind the per-draw gl_DrawID (the stock spvDrawIndex emulation reads a
// constant uint*) for whichever mesh-pipeline stages reflected DrawIndex. Gated PER STAGE
// (not the pipeline-wide flag): an implicit DrawId index is only reserved out of the user
// binding space when that stage's reflection marked it needed — binding into an unreserved
// slot could clobber a user resource binding.
static void mvkBindMeshDrawId(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline, uint32_t drawIdx, MVKSamplerLoweringSlot loweringSlot) {
	auto& meshIB = pipeline->getImplicitBuffers(kMVKShaderStageGeometry, loweringSlot);	// app mesh rides the Geometry slot
	if (meshIB.needed.has(MVKImplicitBuffer::DrawId)) {
		cmdEncoder->getMtlGraphics().bindMeshBytes(cmdEncoder->_mtlRenderEncoder, &drawIdx, sizeof(drawIdx),
												   meshIB.ids[MVKImplicitBuffer::DrawId]);
	}
	if (pipeline->hasTaskStage()) {
		auto& taskIB = pipeline->getImplicitBuffers(kMVKShaderStageVertex, loweringSlot);	// task rides the Vertex slot
		if (taskIB.needed.has(MVKImplicitBuffer::DrawId)) {
			cmdEncoder->getMtlGraphics().bindObjectBytes(cmdEncoder->_mtlRenderEncoder, &drawIdx, sizeof(drawIdx),
														 taskIB.ids[MVKImplicitBuffer::DrawId]);
		}
	}
}

// Mesh shader slab dispatch: kMVKMeshSlabSpawnBudget (2^20 - 1 = 1048575) is defined in MVKPipeline.h.
// The fixed object grid of the companion's INDIRECT route: the grid is GPU-resident, so the CPU
// dispatches 8 one-thread object TGs unconditionally; TGs past the needed slab count spawn
// (0,0,0). Legal grids (total <= 2^22 advertised maxMeshWorkGroupTotalCount) need at most 5.
static constexpr uint32_t kMVKMeshSlabMaxObjectTGs = 8;

// The exact number of live slabs for a CPU-known grid — MUST mirror mvkMeshSlabObjectStub's math
// (MVKCommandPipelineStateFactoryShaderSource.h): extent = floor(budget * D / total), slabs along
// the largest dimension D. Only called for total > budget.
static uint32_t mvkMeshSlabCount(uint32_t x, uint32_t y, uint32_t z) {
	uint64_t total = (uint64_t)x * y * z;
	uint32_t D = std::max(std::max(x, y), z);
	uint32_t extent = (uint32_t)((kMVKMeshSlabSpawnBudget * D) / total);
	if (extent == 0) { extent = 1; }	// beyond-legal grid: degrade identically to the stub
	return (D + extent - 1) / extent;
}

VkResult MVKCmdDrawMeshTasks::setContent(MVKCommandBuffer* cmdBuff,
										 uint32_t groupCountX,
										 uint32_t groupCountY,
										 uint32_t groupCountZ) {
	_groupCountX = groupCountX;
	_groupCountY = groupCountY;
	_groupCountZ = groupCountZ;
	if (groupCountX > 0u && groupCountY > 0u && groupCountZ > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

void MVKCmdDrawMeshTasks::encode(MVKCommandEncoder* cmdEncoder) {
	if (_groupCountX == 0 || _groupCountY == 0 || _groupCountZ == 0) { return; }	// Nothing to do (Metal tolerates, but skip).

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	if ( !cmdEncoder->getEnabledMeshShaderFeatures().meshShader || !pipeline || !pipeline->isMeshShaderPipeline() ) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawMeshTasksEXT() requires the meshShader feature and a bound mesh-shader pipeline.");
		return;
	}

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();

	cmdEncoder->restartMetalRenderPassIfNeeded();
	cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);	// submit all state to Metal
	if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return; }

	// Mesh shader grid handling: the Metal mesh grid drops the WHOLE grid if any dimension
	// exceeds 65535 (== our advertised maxMeshWorkGroupCount[i]); clamp each dim to keep the dispatch
	// inside the guaranteed-safe envelope rather than lose everything. Exceeding the advertised
	// per-dim limit is app error; the balanced-grid total-drop above ~2^20 is a documented deviation.
	MTLSize objectGrid = MTLSizeMake(std::min(_groupCountX, 65535u),
									 std::min(_groupCountY, 65535u),
									 std::min(_groupCountZ, 65535u));
	// ⚠: the note above used to also claim Metal DROPS THE WHOLE GRID above ~2^20 threadgroups.
	// That is FALSE on Apple silicon and nothing should be built on it. Bare-Metal testing on Apple Silicon
	// (object+mesh pipeline, one atomic stamp per threadgroup) dispatched 1, 65535x1x1, 65535x8x1 (2^19),
	// 65535x16x1 (2^20), 65535x32x1 (2^21), 65535x8x8 (2^22 — exactly what the dEQP tests ask for) and a
	// balanced 1024x1024x4 (2^22): EVERY threadgroup ran, stamp counts matched exactly in all seven.
	// The dEQP evidence agrees — `mesh_shader.ext.misc.many_task_work_groups_{x,y,z}` and
	// `many_task_mesh_work_groups_{x,y,z}` PASS at that same 2^22, and only the MESH-ONLY
	// `many_mesh_work_groups_{x,y,z}` fail, alongside `local_size_id_{mesh,task}`,
	// `first_invocation_task`, `max_lines` and `single_point_default_size` — i.e. a mesh-only-path
	// defect, not a grid-size limit. Chunked dispatch would not have fixed it. Re-triage per
	// Mesh shader: with a task (Metal object) stage, objectGrid is the OBJECT grid (the count the
	// app passed), each object threadgroup runs the task shader with its LocalSize and amplifies via
	// EmitMeshTasksEXT to the mesh grid. Without a task stage, the object threadgroup is trivial
	// (1,1,1) and objectGrid IS the mesh grid directly.
	MTLSize objectThreads = pipeline->hasTaskStage() ? pipeline->getObjectThreadsPerThreadgroup()
													 : MTLSizeMake(1, 1, 1);
	mvkBindMeshDrawId(cmdEncoder, pipeline, 0, useLowered);		// direct draws have gl_DrawID == 0

	// Mesh shader slab dispatch: a mesh-ONLY grid at or over the per-spawn budget would be dropped
	// whole by Metal. Route it through the slab-companion PSO: an exact count of one-thread
	// object TGs each spawns an under-budget slab; the mesh-side remap (spvMeshSlabOn) restores
	// gl_WorkGroupID/gl_GlobalInvocationID/gl_NumWorkGroups. Sub-budget draws keep this plain
	// dispatch and the main PSO (whose remap is specialized away) — that path is unchanged.
	// Companion unavailable (compile failure) => fall through: the pre-existing whole-grid-drop
	// deviation, never garbage.
	if ( !pipeline->hasTaskStage() ) {
		uint64_t totalTGs = (uint64_t)objectGrid.width * objectGrid.height * objectGrid.depth;
		if (totalTGs > kMVKMeshSlabSpawnBudget) {
			id<MTLRenderPipelineState> companion = pipeline->getMeshSlabCompanionPSO(useLowered);
			if (companion) {
				cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, companion);
				uint32_t grid[3] = { (uint32_t)objectGrid.width, (uint32_t)objectGrid.height, (uint32_t)objectGrid.depth };
				cmdEncoder->getMtlGraphics().bindObjectBytes(cmdEncoder->_mtlRenderEncoder, grid, sizeof(grid), 0);
				uint32_t slabs = mvkMeshSlabCount(grid[0], grid[1], grid[2]);
				[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroups: MTLSizeMake(slabs, 1, 1)
										  threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
											threadsPerMeshThreadgroup: pipeline->getMeshThreadsPerThreadgroup()];
				return;
			}
		}
	}

	[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroups: objectGrid
							  threadsPerObjectThreadgroup: objectThreads
								threadsPerMeshThreadgroup: pipeline->getMeshThreadsPerThreadgroup()];
}


#pragma mark -
#pragma mark MVKCmdDrawMeshTasksIndirect

VkResult MVKCmdDrawMeshTasksIndirect::setContent(MVKCommandBuffer* cmdBuff,
												 VkBuffer buffer,
												 VkDeviceSize offset,
												 uint32_t drawCount,
												 uint32_t stride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
	_hasSparseAliasedBuffer = (mvkBuffer && mvkBuffer->isSparseAliased());
	_mtlIndirectBuffer = mvkBuffer ? mvkBuffer->getMTLBuffer() : nil;
	_mtlIndirectBufferOffset = mvkBuffer ? (mvkBuffer->getMTLBufferOffset() + offset) : 0;
	_mtlIndirectBufferStride = stride;
	_drawCount = drawCount;
	if (drawCount > 0u) {
		if (auto* dynRP = cmdBuff->getActiveDynamicRenderingCmd()) { dynRP->noteIndirectOrMeshDraw(); }
	}
	return VK_SUCCESS;
}

static void mvkEncodeMeshIndirectCountDrawFromTemp(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
												   MVKSamplerLoweringSlot useLowered, const MVKMTLBufferAllocation* tempBuff,
												   uint32_t tempStride, uint32_t maxDrawCount,
												   bool isDualMeshGrid = false);

// Stateless mesh-indirect draw encoder shared by MVKCmdDrawMeshTasksIndirect::encode and
// MVKCmdDrawMeshTasksIndirectCount::encode's MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT path
// (zero MVKCmd member mutation on SIMULTANEOUS_USE_BIT command buffers, zero double HSTAT).
static void mvkEncodeMeshTasksIndirectDraws(MVKCommandEncoder* cmdEncoder,
											MVKGraphicsPipeline* pipeline,
											MVKSamplerLoweringSlot useLowered,
											id<MTLBuffer> mtlIndirectBuffer,
											VkDeviceSize mtlIndirectBufferOffset,
											uint32_t mtlIndirectBufferStride,
											uint32_t drawCount) {
	if (drawCount > kMVKMaxIndirectDrawCount) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
								"vkCmdDrawMeshTasksIndirectEXT(): drawCount (%u) exceeds maxDrawIndirectCount (%u).",
								drawCount, kMVKMaxIndirectDrawCount);
		return;
	}
	// Physical MTLBuffer extent guard before ICB, Task+Mesh clamp, and CPU fallback loop
	// (prevents OOB GPU reads and Metal validation aborts on short indirect buffers).
	if ( !mvkMeshIndirectBufferExtentValid(mtlIndirectBuffer, mtlIndirectBufferOffset, mtlIndirectBufferStride, drawCount) ) {
		const uint64_t totalSpan = (drawCount > 1u)
			? (uint64_t)(drawCount - 1u) * mtlIndirectBufferStride + sizeof(VkDrawMeshTasksIndirectCommandEXT)
			: sizeof(VkDrawMeshTasksIndirectCommandEXT);
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
								"vkCmdDrawMeshTasksIndirectEXT(): indirect buffer range [%llu, +%llu) exceeds MTLBuffer length (%llu).",
								(unsigned long long)mtlIndirectBufferOffset,
								(unsigned long long)totalSpan,
								(unsigned long long)(mtlIndirectBuffer ? mtlIndirectBuffer.length : 0));
		return;
	}
	if (mvkCanUseICBForMeshCountDraw(pipeline, useLowered,
									 cmdEncoder->getDevice()->disableIndirectCountICB(),
									 drawCount, mtlIndirectBufferStride)) {
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodeMeshDrawsICB(cmdEncoder, pipeline, mtlIndirectBuffer, mtlIndirectBufferOffset,
								  mtlIndirectBufferStride, nil, 0, drawCount)) { return; }
	}

	// Mid-pass non-ICB Task+Mesh indirect draws clamp GPU grids to 65535 per axis.
	if (pipeline->hasTaskStage() && !mvkICBTestUnclampedMeshIndirect()) {
		if (cmdEncoder->shouldSkipOOMOrFailedRenderPass()) { return; }
		const uint32_t kArgWords = 3u | kMVKClampIndirectFlagNoCountBuf | kMVKClampIndirectFlagMesh65535;
		const MVKMTLBufferAllocation* tempBuff = encodeClampIndirectDrawCount(cmdEncoder,
			mtlIndirectBuffer, mtlIndirectBufferOffset, mtlIndirectBufferStride,
			nil, 0, drawCount, kArgWords, 3u);
		if ( !tempBuff ) { return; }
		mvkEncodeMeshIndirectCountDrawFromTemp(cmdEncoder, pipeline, useLowered,
											   tempBuff, 3u * (uint32_t)sizeof(uint32_t), drawCount, false);
		return;
	}

	cmdEncoder->restartMetalRenderPassIfNeeded();
	cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);	// submit all state to Metal
	if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return; }

	// Mesh shader: each VkDrawMeshTasksIndirectCommandEXT (12 B: groupCountX/Y/Z) is bit-identical
	// to MTLDispatchThreadgroupsIndirectArguments, so the app buffer is a pass-through per-draw arg
	// source. Metal reads the (object-or-mesh) grid from the GPU; the object/mesh threadgroup SIZES
	// are the pipeline's LocalSizes (as in the direct draw).
	MTLSize objectThreads = pipeline->hasTaskStage() ? pipeline->getObjectThreadsPerThreadgroup()
													 : MTLSizeMake(1, 1, 1);
	MTLSize meshThreads = pipeline->getMeshThreadsPerThreadgroup();
	VkDeviceSize ofst = mtlIndirectBufferOffset;

	// Mesh shader: unhoisted mid-pass mesh-only indirect draws route through the
	// slab companion, whose object stub clamps to 65535 per axis in-register and slices > 2^20-1
	// grids into slabs with 0 compute encoders. Under MVK_ICB_TEST_UNCLAMPED_MESH_INDIRECT=1 (fault-injection
	// diagnostic), bypass the companion so >65535 grids hit Metal's raw drop cliff.
	if ( !pipeline->hasTaskStage() && !mvkICBTestUnclampedMeshIndirect() ) {
		id<MTLRenderPipelineState> companion = pipeline->getMeshSlabCompanionPSO(useLowered);
		if (companion) {
			cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, companion);
			for (uint32_t i = 0; i < drawCount; i++) {
				mvkBindMeshDrawId(cmdEncoder, pipeline, i, useLowered);
				cmdEncoder->getMtlGraphics().bindObjectBuffer(cmdEncoder->_mtlRenderEncoder, mtlIndirectBuffer, ofst, 0);
				[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroups: MTLSizeMake(kMVKMeshSlabMaxObjectTGs, 1, 1)
										  threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
											threadsPerMeshThreadgroup: meshThreads];
				ofst += mtlIndirectBufferStride;
			}
			return;
		}
	}

	for (uint32_t i = 0; i < drawCount; i++) {
		mvkBindMeshDrawId(cmdEncoder, pipeline, i, useLowered);
		[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroupsWithIndirectBuffer: mtlIndirectBuffer
														 indirectBufferOffset: ofst
												  threadsPerObjectThreadgroup: objectThreads
													threadsPerMeshThreadgroup: meshThreads];
		ofst += mtlIndirectBufferStride;
	}
}

void MVKCmdDrawMeshTasksIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	if (_drawCount == 0) { return; }	// Nothing to draw.
	if ( !_mtlIndirectBuffer ) {
		cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCmdDrawMeshTasksIndirectEXT(): Indirect buffer has no backing Metal buffer.");
		return;
	}
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	if ( !cmdEncoder->getEnabledMeshShaderFeatures().meshShader || !pipeline || !pipeline->isMeshShaderPipeline() ) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawMeshTasksIndirectEXT() requires the meshShader feature and a bound mesh-shader pipeline.");
		return;
	}
	if (_drawCount > kMVKMaxIndirectDrawCount) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
								"vkCmdDrawMeshTasksIndirectEXT(): drawCount (%u) exceeds maxDrawIndirectCount (%u).",
								_drawCount, kMVKMaxIndirectDrawCount);
		return;
	}
	if ( !mvkMeshIndirectBufferExtentValid(_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride, _drawCount) ) {
		const uint64_t totalSpan = (_drawCount > 1u)
			? (uint64_t)(_drawCount - 1u) * _mtlIndirectBufferStride + sizeof(VkDrawMeshTasksIndirectCommandEXT)
			: sizeof(VkDrawMeshTasksIndirectCommandEXT);
		cmdEncoder->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
								"vkCmdDrawMeshTasksIndirectEXT(): indirect buffer range [%llu, +%llu) exceeds MTLBuffer length (%llu).",
								(unsigned long long)_mtlIndirectBufferOffset,
								(unsigned long long)totalSpan,
								(unsigned long long)(_mtlIndirectBuffer ? _mtlIndirectBuffer.length : 0));
		return;
	}

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();
	MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this);
	const bool trackHoist = (h ? h->trackHoist : false) || mvkICBCountInRange(_drawCount);
	MVKHoistDrawStatScope hoistStatScope(trackHoist);
	if (h) {
		if (h->viaICB) {
			if (mvkExecuteHoistedMeshDrawsICB(cmdEncoder, h, _mtlIndirectBufferStride)) { return; }
		} else if (mvkTakeHoistedMeshClamp(cmdEncoder, h, _mtlIndirectBufferStride)) {
			const uint32_t tempStride = (uint32_t)h->outWords * (uint32_t)sizeof(uint32_t);
			mvkEncodeMeshIndirectCountDrawFromTemp(cmdEncoder, pipeline, useLowered,
												   h->tempBuff, tempStride, _drawCount, h->isDualMeshGrid);
			return;
		}
		if (trackHoist) { MVK_HOIST_STAT(mispred); }
	}
	if (trackHoist) { MVK_HOIST_STAT(legacy); }

	mvkEncodeMeshTasksIndirectDraws(cmdEncoder, pipeline, useLowered,
									_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
									_drawCount);
}


#pragma mark -
#pragma mark MVKCmdDrawMeshTasksIndirectCount

VkResult MVKCmdDrawMeshTasksIndirectCount::setContent(MVKCommandBuffer* cmdBuff,
													  VkBuffer buffer,
													  VkDeviceSize offset,
													  VkBuffer countBuffer,
													  VkDeviceSize countBufferOffset,
													  uint32_t maxDrawCount,
													  uint32_t stride) {
	MVKBuffer* mvkCountBuffer = (MVKBuffer*)countBuffer;
	MVKCmdDrawMeshTasksIndirect::setContent(cmdBuff, buffer, offset, maxDrawCount, stride);
	_hasSparseAliasedBuffer = _hasSparseAliasedBuffer || (mvkCountBuffer && mvkCountBuffer->isSparseAliased());
	_mtlCountBuffer = mvkCountBuffer ? mvkCountBuffer->getMTLBuffer() : nil;
	_mtlCountBufferOffset = mvkCountBuffer ? (mvkCountBuffer->getMTLBufferOffset() + countBufferOffset) : 0;
	_maxDrawCount = maxDrawCount;
	return VK_SUCCESS;
}

static void mvkEncodeMeshIndirectCountDrawFromTemp(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
												   MVKSamplerLoweringSlot useLowered, const MVKMTLBufferAllocation* tempBuff,
												   uint32_t tempStride, uint32_t maxDrawCount,
												   bool isDualMeshGrid) {
	cmdEncoder->restartMetalRenderPassIfNeeded();
	cmdEncoder->finalizeDrawState(kMVKGraphicsStageRasterization);	// submit all state to Metal
	if (cmdEncoder->shouldSkipOOMPass() || cmdEncoder->_mtlRenderEncoder == nil) { return; }

	MTLSize objectThreads = pipeline->hasTaskStage() ? pipeline->getObjectThreadsPerThreadgroup()
													 : MTLSizeMake(1, 1, 1);
	MTLSize meshThreads = pipeline->getMeshThreadsPerThreadgroup();
	VkDeviceSize ofst = tempBuff->_offset;

	// 48 B/draw dual-grid {+0: fastNativeGrid, +12: slabObjectGrid, +24: clampedFullGrid}.
	// Executes < 2^20 mesh-only draws on the active slot's mainPSO with 0 object TGs and 0 B payload,
	// and >= 2^20 draws on slabCompanionPSO with exact 2..8 slabs.
	if (isDualMeshGrid && !pipeline->hasTaskStage()) {
		MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
		id<MTLRenderPipelineState> slotMainPSO = (subpass && subpass->isMultiview())
			? pipeline->getMultiviewPipelineState(subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()), useLowered)
			: pipeline->getMainPipelineState(useLowered);
		id<MTLRenderPipelineState> companion = pipeline->getMeshSlabCompanionPSO(useLowered);
		for (uint32_t i = 0; i < maxDrawCount; i++) {
			mvkBindMeshDrawId(cmdEncoder, pipeline, i, useLowered);
			if (slotMainPSO) {
				cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, slotMainPSO);
				[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroupsWithIndirectBuffer: tempBuff->_mtlBuffer
																 indirectBufferOffset: companion ? ofst : (ofst + 24u)
														  threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
															threadsPerMeshThreadgroup: meshThreads];
			}
			if (companion) {
				cmdEncoder->getMtlGraphics().bindObjectBuffer(cmdEncoder->_mtlRenderEncoder, tempBuff->_mtlBuffer, ofst + 24u, 0);
				cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, companion);
				[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroupsWithIndirectBuffer: tempBuff->_mtlBuffer
																 indirectBufferOffset: ofst + 12u
														  threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
															threadsPerMeshThreadgroup: meshThreads];
			}
			ofst += tempStride;
		}
		return;
	}

	// Mesh shader slab dispatch: mesh-only draws without dual-grid route through the slab companion.
	if ( !pipeline->hasTaskStage() && !mvkICBTestUnclampedMeshIndirect() ) {
		id<MTLRenderPipelineState> companion = pipeline->getMeshSlabCompanionPSO(useLowered);
		if (companion) {
			cmdEncoder->getMtlGraphics().bindOverridePipeline(cmdEncoder->_mtlRenderEncoder, companion);
			for (uint32_t i = 0; i < maxDrawCount; i++) {
				mvkBindMeshDrawId(cmdEncoder, pipeline, i, useLowered);
				cmdEncoder->getMtlGraphics().bindObjectBuffer(cmdEncoder->_mtlRenderEncoder, tempBuff->_mtlBuffer, ofst, 0);
				[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroups: MTLSizeMake(kMVKMeshSlabMaxObjectTGs, 1, 1)
										  threadsPerObjectThreadgroup: MTLSizeMake(1, 1, 1)
											threadsPerMeshThreadgroup: meshThreads];
				ofst += tempStride;
			}
			return;
		}
	}

	for (uint32_t i = 0; i < maxDrawCount; i++) {
		mvkBindMeshDrawId(cmdEncoder, pipeline, i, useLowered);
		[cmdEncoder->_mtlRenderEncoder drawMeshThreadgroupsWithIndirectBuffer: tempBuff->_mtlBuffer
														 indirectBufferOffset: ofst
												  threadsPerObjectThreadgroup: objectThreads
													threadsPerMeshThreadgroup: meshThreads];
		ofst += tempStride;
	}
}

void MVKCmdDrawMeshTasksIndirectCount::encode(MVKCommandEncoder* cmdEncoder) {
	if (_maxDrawCount == 0) {
		mvkNoteIndirectCountDraw(0, false);
		MVKHoistDrawStatScope hoistStatScope;
		if (cmdEncoder->isCountObsArmed()) {
			cmdEncoder->observeZeroMaxIndirectCount(_mtlCountBuffer, _mtlCountBufferOffset);
		}
		return;
	}
	bool forceMax = mvkShouldForceMaxIndirectDrawCount(getMVKConfig(), _maxDrawCount);
	if ( !_mtlIndirectBuffer || (!forceMax && !_mtlCountBuffer) ) {
		cmdEncoder->reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCmdDrawMeshTasksIndirectCountEXT(): Indirect or count buffer has no backing Metal buffer.");
		return;
	}
	if (_hasSparseAliasedBuffer) { cmdEncoder->noteSparseAliasResourceTouched(); }

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	if ( !cmdEncoder->getEnabledMeshShaderFeatures().meshShader || !pipeline || !pipeline->isMeshShaderPipeline() ) {
		cmdEncoder->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdDrawMeshTasksIndirectCountEXT() requires the meshShader feature and a bound mesh-shader pipeline.");
		return;
	}

	MVKSamplerLoweringSlot useLowered = cmdEncoder->prepareSamplerLoweringPipeline();
	mvkNoteIndirectCountDraw(_maxDrawCount, forceMax);
	MVKHoistDrawStatScope hoistStatScope;
	if (forceMax) {
		// Parity with plain/indexed IndirectCount: skip countBuffer and encode _maxDrawCount
		// mesh draws directly via stateless helper (zero MVKCmd mutation on SIMULTANEOUS_USE CBs).
		MVK_HOIST_STAT(legacy);
		mvkEncodeMeshTasksIndirectDraws(cmdEncoder, pipeline, useLowered,
										_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
										_maxDrawCount);
		return;
	}

	if (MVKCommandEncoder::MVKHoistedCountDraw* h = cmdEncoder->takeHoistedCountDraw(this)) {
		if (h->viaICB) {
			if (mvkExecuteHoistedMeshDrawsICB(cmdEncoder, h, _mtlIndirectBufferStride)) { return; }
		} else if (mvkTakeHoistedMeshClamp(cmdEncoder, h, _mtlIndirectBufferStride)) {
			const uint32_t tempStride = (uint32_t)h->outWords * (uint32_t)sizeof(uint32_t);
			mvkEncodeMeshIndirectCountDrawFromTemp(cmdEncoder, pipeline, useLowered,
												   h->tempBuff, tempStride, _maxDrawCount, h->isDualMeshGrid);
			return;
		}
		MVK_HOIST_STAT(mispred);
	}
	MVK_HOIST_STAT(legacy);

	if (mvkCanUseICBForMeshCountDraw(pipeline, useLowered,
									 cmdEncoder->getDevice()->disableIndirectCountICB(),
									 _maxDrawCount, _mtlIndirectBufferStride)) {
		cmdEncoder->restartMetalRenderPassIfNeeded();
		if (cmdEncoder->shouldSkipOOMPass() || !cmdEncoder->_mtlRenderEncoder) { return; }
		if (mvkEncodeMeshDrawsICB(cmdEncoder, pipeline, _mtlIndirectBuffer, _mtlIndirectBufferOffset,
								  _mtlIndirectBufferStride, _mtlCountBuffer, _mtlCountBufferOffset, _maxDrawCount)) {
			return;
		}
	}

	if (cmdEncoder->shouldSkipOOMOrFailedRenderPass()) { return; }
	const bool unclamped = mvkICBTestUnclampedMeshIndirect();
	const bool useDualGrid = !pipeline->hasTaskStage() && !unclamped &&
							 !mvkMeshTestNoSlabCompanion() &&
							 pipeline->emitsMeshSlabDispatch(useLowered) &&
							 pipeline->getMeshSlabCompanionPSO(useLowered) != nil &&
							 _maxDrawCount <= 4096u;
	const uint32_t outWords = useDualGrid ? 12u : 3u;
	const uint32_t argWordsAndFlags = 3u |
		(unclamped ? 0u : kMVKClampIndirectFlagMesh65535) |
		(useDualGrid ? kMVKClampIndirectFlagEmitDualMeshGrids : 0u) |
		((useDualGrid && mvkICBTestForceObjectStubUnder1M()) ? kMVKClampIndirectFlagForceCompanionStub : 0u);
	const uint32_t tempStride = outWords * (uint32_t)sizeof(uint32_t);
	const MVKMTLBufferAllocation* tempBuff = encodeClampIndirectDrawCount(cmdEncoder,
		_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
		_mtlCountBuffer, _mtlCountBufferOffset, _maxDrawCount, argWordsAndFlags, outWords);
	if ( !tempBuff ) { return; }		// maxDrawCount over the budget cap — structured reject.
	mvkEncodeMeshIndirectCountDrawFromTemp(cmdEncoder, pipeline, useLowered,
										   tempBuff, tempStride, _maxDrawCount, useDualGrid);
}


#pragma mark -
#pragma mark MVKCmdBindTransformFeedbackBuffers

VkResult MVKCmdBindTransformFeedbackBuffers::setContent(MVKCommandBuffer* cmdBuff,
														uint32_t firstBinding,
														uint32_t bindingCount,
														const VkBuffer* pBuffers,
														const VkDeviceSize* pOffsets,
														const VkDeviceSize* pSizes) {
	// Guard each operand separately: a single summed uint32 check can wrap and pass.
	if (firstBinding > kMVKMaxTransformFeedbackBuffers || bindingCount > kMVKMaxTransformFeedbackBuffers - firstBinding) {
		return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
									"vkCmdBindTransformFeedbackBuffersEXT(): binding range [%u, +%u) exceeds maxTransformFeedbackBuffers (%u).",
									firstBinding, bindingCount, kMVKMaxTransformFeedbackBuffers);
	}
	_firstBinding = firstBinding;
	_bindingCount = bindingCount;
	_sparseAliasedMask = 0;
	for (uint32_t bindIdx = 0; bindIdx < bindingCount; bindIdx++) {
		MVKBuffer* mvkBuff = (MVKBuffer*)pBuffers[bindIdx];
		if (pOffsets[bindIdx] > mvkBuff->getByteCount()) {
			return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
										"vkCmdBindTransformFeedbackBuffersEXT(): pOffsets[%u] (%llu) exceeds the size of pBuffers[%u] (%llu).",
										bindIdx, (unsigned long long)pOffsets[bindIdx], bindIdx, (unsigned long long)mvkBuff->getByteCount());
		}
		if (bindIdx < 4u && mvkBuff->isSparseAliased()) { _sparseAliasedMask |= (uint8_t)(1u << bindIdx); }
		auto& b = _bindings[bindIdx];
		b.mtlBuffer = mvkBuff->getMTLBuffer();
		b.offset = mvkBuff->getMTLBufferOffset() + pOffsets[bindIdx];
		// Clamp the capture window to the real buffer extent (never-garbage: overflow checks key off size).
		VkDeviceSize maxSize = mvkBuff->getByteCount() - pOffsets[bindIdx];
		b.size = (pSizes && pSizes[bindIdx] != VK_WHOLE_SIZE) ? std::min(pSizes[bindIdx], maxSize) : maxSize;
	}
	return VK_SUCCESS;
}

void MVKCmdBindTransformFeedbackBuffers::encode(MVKCommandEncoder* cmdEncoder) {
	for (uint32_t i = 0; i < _bindingCount; ++i) {
		const bool isSA = (i < 4u) && (((_sparseAliasedMask >> i) & 1u) != 0u);
		cmdEncoder->noteBoundXfbBufferSparseAlias(_firstBinding + i, isSA);
	}
	cmdEncoder->bindXfbBuffers(_firstBinding, _bindingCount, _bindings);
}


#pragma mark -
#pragma mark MVKCmdBeginTransformFeedback

VkResult MVKCmdTransformFeedbackCounters::setCounterContent(MVKCommandBuffer* cmdBuff,
															const char* cmdName,
															uint32_t firstCounterBuffer,
															uint32_t counterBufferCount,
															const VkBuffer* pCounterBuffers,
															const VkDeviceSize* pCounterBufferOffsets) {
	// Guard each operand separately: a single summed uint32 check can wrap and pass.
	if (firstCounterBuffer > kMVKMaxTransformFeedbackBuffers ||
		counterBufferCount > kMVKMaxTransformFeedbackBuffers - firstCounterBuffer) {
		return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
									"%s(): counter buffer range [%u, +%u) exceeds maxTransformFeedbackBuffers (%u).",
									cmdName, firstCounterBuffer, counterBufferCount, kMVKMaxTransformFeedbackBuffers);
	}
	_firstCounterBuffer = firstCounterBuffer;
	_counterBufferCount = counterBufferCount;
	_hasSparseAliasedCounter = false;
	for (uint32_t cbIdx = 0; cbIdx < counterBufferCount; cbIdx++) {
		auto& c = _counters[cbIdx];
		MVKBuffer* mvkBuff = pCounterBuffers ? (MVKBuffer*)pCounterBuffers[cbIdx] : nullptr;
		if (mvkBuff) {
			if (mvkBuff->isSparseAliased()) { _hasSparseAliasedCounter = true; }
			c.mtlBuffer = mvkBuff->getMTLBuffer();
			c.offset = mvkBuff->getMTLBufferOffset() + (pCounterBufferOffsets ? pCounterBufferOffsets[cbIdx] : 0);
		} else {
			c.mtlBuffer = nil;		// commands are pooled and reused: always overwrite
			c.offset = 0;
		}
	}
	return VK_SUCCESS;
}

VkResult MVKCmdBeginTransformFeedback::setContent(MVKCommandBuffer* cmdBuff,
												  uint32_t firstCounterBuffer,
												  uint32_t counterBufferCount,
												  const VkBuffer* pCounterBuffers,
												  const VkDeviceSize* pCounterBufferOffsets) {
	return setCounterContent(cmdBuff, "vkCmdBeginTransformFeedbackEXT",
							 firstCounterBuffer, counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
}

void MVKCmdBeginTransformFeedback::encode(MVKCommandEncoder* cmdEncoder) {
	if (_hasSparseAliasedCounter) { cmdEncoder->noteSparseAliasResourceTouched(); }
	cmdEncoder->beginTransformFeedback(_firstCounterBuffer, _counterBufferCount, _counters);
}

uint8_t MVKCmdBeginTransformFeedback::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
														   MVKVulkanSharedCommandEncoderState& shared,
														   bool& outIbUnknown,
														   bool& outPushDescMutated,
														   bool& outXfbActive) const {
	(void)vk; (void)shared; (void)outIbUnknown; (void)outPushDescMutated;
	outXfbActive = true;
	return kMVKGSHoistDirtyNone;
}


#pragma mark -
#pragma mark MVKCmdEndTransformFeedback

VkResult MVKCmdEndTransformFeedback::setContent(MVKCommandBuffer* cmdBuff,
												uint32_t firstCounterBuffer,
												uint32_t counterBufferCount,
												const VkBuffer* pCounterBuffers,
												const VkDeviceSize* pCounterBufferOffsets) {
	return setCounterContent(cmdBuff, "vkCmdEndTransformFeedbackEXT",
							 firstCounterBuffer, counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
}

void MVKCmdEndTransformFeedback::encode(MVKCommandEncoder* cmdEncoder) {
	if (_hasSparseAliasedCounter) { cmdEncoder->noteSparseAliasResourceTouched(); }
	cmdEncoder->endTransformFeedback(_firstCounterBuffer, _counterBufferCount, _counters);
}

uint8_t MVKCmdEndTransformFeedback::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
														 MVKVulkanSharedCommandEncoderState& shared,
														 bool& outIbUnknown,
														 bool& outPushDescMutated,
														 bool& outXfbActive) const {
	(void)vk; (void)shared; (void)outIbUnknown; (void)outPushDescMutated;
	outXfbActive = false;
	return kMVKGSHoistDirtyNone;
}
