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

// Test-only knob for indirect-draw range-check testing. Restores
// the PRE-FIX bound in mvkIndirectCmdFirstInstance: with it armed BOTH reads (the fallback one and
// a plain draw's own) are bounded only by [buff length], not by the app VkBuffer's own range, so a
// suballocated VkBuffer's neighbour bytes become readable exactly as they were before either fix.
// Default off; never set it outside the gate.

//  — the two diagnostic driver-truth knobs. wired the two fixtures that WATCH these sites
// (gs_strip's `strip-indexed-indirect-restart-multi`, and the 0x336699 clear that makes a
// discarded store observable), and both were left with a fixture-side diagnostic only: the
// mode proves the harness reaches the site, the `--clear-black` selftest proves the probe reads
// the clear. Neither can show that the DRIVER clause is what keeps them green. These do.






//. It skipped the `st.ibUnknown = (b.mtlBuffer == nil)` assignment
// in the walk's BindIndexBuffer case, and with it armed the regression mode read
// planIcb=1 planClamp=1 mispred=1 legacy=1 — byte-identical to the clean side, 5/5 both ways.
// The reason is structural, not a fixture limit: `st.ib = b` and `st.ibUnknown` are assigned from
// the SAME `b` in the SAME case and nothing else in the walk writes st.ib, so for every state the
// walk can produce `st.ibUnknown == !st.ib.mtlBuffer` — and exclusion 8 ORs those two together.
// The field is therefore redundant with the clause immediately beside it and a knob over it
// read in the same function of the same dylib, DID move the tuple in the same run
// (planIcb=1 planClamp=1 -> planIcb=2 planClamp=0), so the null result is the code's, not the
// instrument's. The behaviour is still gated: fault-injection tests drive the
// exclusion. Do not re-propose the knob.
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
	_bindings.clear();	// Clear for reuse
    _bindings.reserve(bindingCount);
    MVKVertexMTLBufferBinding b;
    for (uint32_t bindIdx = 0; bindIdx < bindingCount; bindIdx++) {
        MVKBuffer* mvkBuffer = (MVKBuffer*)pBuffers[bindIdx];
        b.mtlBuffer = mvkBuffer->getMTLBuffer();
        b.offset = mvkBuffer->getMTLBufferOffset() + pOffsets[bindIdx];
		b.size = pSizes ? uint32_t(pSizes[bindIdx] == VK_WHOLE_SIZE ? mvkBuffer->getByteCount() - pOffsets[bindIdx] : pSizes[bindIdx]) : 0;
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

// Reject both nullptr (> 64 KiB OOM) and shared 64 KiB emergency buffers
// (isEmergency()) before encoding any GPU compute/mesh write against GS temp buffers.
// getTempMTLBuffer() has already latched noteEncodingOutOfMemory() on either refusal.
static inline bool mvkValidWritableTempAlloc(const MVKMTLBufferAllocation* alloc) {
	if (!alloc || !alloc->_mtlBuffer) { return false; }
	return !alloc->isEmergency() || false;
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
	if (!false) {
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
	int useLowered = 0;
	if (pipeline->needsMeshDrawIdBuffer()) {
		auto& meshIB = pipeline->getImplicitBuffers(kMVKShaderStageGeometry);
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
											  int useLowered,
											  const MVKMTLBufferAllocation* vtxOutBuff,
											  const MVKMTLBufferAllocation* idxBuff,
											  const MVKMTLBufferAllocation* tempIndirectBuff,
											  NSUInteger gsArgsBase,
											  uint32_t gsCapRecords,
											  NSUInteger feederTEW) {
	if (vtxOutBuff && pipeline->needsVertexOutputBuffer()) {
		cmdEncoder->getMtlCompute().bindBuffer(mtlComputeEnc, vtxOutBuff->_mtlBuffer, vtxOutBuff->_offset,
											   pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Output]);
	}
	if (idxBuff) {
		cmdEncoder->getMtlCompute().bindBuffer(mtlComputeEnc, idxBuff->_mtlBuffer, idxBuff->_offset,
											   pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Index]);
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

	cmdEncoder->restartMetalRenderPassIfNeeded();

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Metal doesn't support triangle fans, so encode it as triangles via an indexed indirect triangles command instead.
	if (pipeline->getVkPrimitiveTopology() == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) {
		encodeIndexedIndirect(cmdEncoder);
		return;
	}

    cmdEncoder->_isIndexedDraw = false;

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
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

        // We don't currently support non-indirect multi-draw commands, so just 0.
        memset([tempDrawIDBuff->_mtlBuffer contents], 0, sizeof(uint32_t));
    }
    for (uint32_t s : stages) {
        auto stage = MVKGraphicsStage(s);
        cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

		if ( !pipeline->hasValidMTLPipelineStates() ) { return; }	// Abort if this pipeline stage could not be compiled.

		id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;

		switch (stage) {
            case kMVKGraphicsStageVertex: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsVertexOutputBuffer()) {
                    vtxOutBuff = cmdEncoder->getTempMTLBuffer(_vertexCount * _instanceCount * 4 * dvcLimits.maxVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsDrawIdBuffer()) {
                    [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                          offset: tempDrawIDBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
                }
				[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(_firstVertex, _firstInstance, _vertexCount, _instanceCount)];
				// If there are vertex bindings with a zero vertex divisor, I need to offset them by
				// _firstInstance * stride, since that is the expected behaviour for a divisor of 0.
                cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
				id<MTLComputePipelineState> vtxState = pipeline->getTessVertexStageState();
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(_vertexCount, _instanceCount, 1)
					             threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(_vertexCount, vtxState.threadExecutionWidth), _instanceCount, 1)
                                      threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				}
                break;
			}
            case kMVKGraphicsStageTessControl: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsTessCtlOutputBuffer()) {
                    tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                          offset: tcOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsTessCtlPatchOutputBuffer()) {
                    tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                          offset: tcPatchOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::PatchOutput]];
                }
                tcLevelBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);
                [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                      offset: tcLevelBuff->_offset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::TessLevel]];
                cmdEncoder->setComputeBytes(mtlTessCtlEncoder,
                                            &tessParams,
                                            sizeof(tessParams),
                                            pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::IndirectParams]);
                if (pipeline->needsVertexOutputBuffer()) {
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                }
				
				NSUInteger sgSize = pipeline->getTessControlStageState().threadExecutionWidth;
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
                cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
                break;
			}
            case kMVKGraphicsStageRasterization:
                if (pipeline->isTessellationPipeline()) {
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
                                                               atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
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
    const bool uint8StageCopy = false;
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

	cmdEncoder->restartMetalRenderPassIfNeeded();

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Metal doesn't support triangle fans, so encode it as triangles via an indexed indirect triangles command instead.
	if (pipeline->getVkPrimitiveTopology() == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) {
		encodeIndexedIndirect(cmdEncoder);
		return;
	}

    cmdEncoder->_isIndexedDraw = true;

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    MVKIndexMTLBufferBinding ibb = cmdEncoder->getVkGraphics()._indexBuffer;
    if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8) {
        auto* converted = convertUint8IndexBuffer(cmdEncoder, ibb);
        ibb.mtlBuffer = converted->_mtlBuffer;
        ibb.offset = converted->_offset;
    }

    size_t idxSize = mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType);
    VkDeviceSize idxBuffOffset = ibb.offset + (_firstIndex * idxSize);

    const MVKMTLBufferAllocation* vtxOutBuff = nullptr;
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
        tessParams.patchCount = mvkCeilingDivide(_indexCount, tessParams.inControlPointCount) * _instanceCount;
    }
    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(sizeof(uint32_t));

        // We don't currently support non-indirect multi-draw commands, so just 0.
        memset([tempDrawIDBuff->_mtlBuffer contents], 0, sizeof(uint32_t));
    }
    for (uint32_t s : stages) {
        auto stage = MVKGraphicsStage(s);
        id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
        cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

		if ( !pipeline->hasValidMTLPipelineStates() ) { return; }	// Abort if this pipeline stage could not be compiled.

        switch (stage) {
            case kMVKGraphicsStageVertex: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsVertexOutputBuffer()) {
                    vtxOutBuff = cmdEncoder->getTempMTLBuffer(_indexCount * _instanceCount * 4 * dvcLimits.maxVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsDrawIdBuffer()) {
                    [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                          offset: tempDrawIDBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
                }
				[mtlTessCtlEncoder setBuffer: ibb.mtlBuffer
                                      offset: idxBuffOffset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Index]];
				[mtlTessCtlEncoder setStageInRegion: MTLRegionMake2D(_vertexOffset, _firstInstance, _indexCount, _instanceCount)];
				// If there are vertex bindings with a zero vertex divisor, I need to offset them by
				// _firstInstance * stride, since that is the expected behaviour for a divisor of 0.
                cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _firstInstance);
				id<MTLComputePipelineState> vtxState = ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State() : pipeline->getTessVertexStageIndex32State();
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlTessCtlEncoder dispatchThreads: MTLSizeMake(_indexCount, _instanceCount, 1)
					             threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlTessCtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide(_indexCount, vtxState.threadExecutionWidth), _instanceCount, 1)
                                      threadsPerThreadgroup: MTLSizeMake(vtxState.threadExecutionWidth, 1, 1)];
				}
                break;
			}
            case kMVKGraphicsStageTessControl: {
                mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                if (pipeline->needsTessCtlOutputBuffer()) {
                    tcOutBuff = cmdEncoder->getTempMTLBuffer(outControlPointCount * tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerVertexOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcOutBuff->_mtlBuffer
                                          offset: tcOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::Output]];
                }
                if (pipeline->needsTessCtlPatchOutputBuffer()) {
                    tcPatchOutBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * 4 * dvcLimits.maxTessellationControlPerPatchOutputComponents, true);
                    [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                          offset: tcPatchOutBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::PatchOutput]];
                }
                tcLevelBuff = cmdEncoder->getTempMTLBuffer(tessParams.patchCount * sizeof(MTLQuadTessellationFactorsHalf), true);
                [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                      offset: tcLevelBuff->_offset
                                     atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::TessLevel]];
                cmdEncoder->setComputeBytes(mtlTessCtlEncoder,
                                            &tessParams,
                                            sizeof(tessParams),
                                            pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::IndirectParams]);
                if (pipeline->needsVertexOutputBuffer()) {
                    [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                          offset: vtxOutBuff->_offset
                                         atIndex: cmdEncoder->getDevice()->getMetalBufferIndexForVertexAttributeBinding(kMVKTessCtlInputBufferBinding)];
                }
				// The vertex shader produced output in the correct order, so there's no need to use
				// an index buffer here.
				NSUInteger sgSize = pipeline->getTessControlStageState().threadExecutionWidth;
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
                cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
                break;
			}
            case kMVKGraphicsStageRasterization:
                if (pipeline->isTessellationPipeline()) {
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
                                                               atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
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


// This is totally arbitrary, but we're forced to do this because we don't know how many vertices
// there are at encoding time. And this will probably be inadequate for large instanced draws.
// TODO: Consider breaking up such draws using different base instance values. But this will
// require yet more munging of the indirect buffers...
static const uint32_t kMVKMaxDrawIndirectVertexCount = 128 * KIBI;

#pragma mark -
#pragma mark MVKCmdDrawIndirect

VkResult MVKCmdDrawIndirect::setContent(MVKCommandBuffer* cmdBuff,
										VkBuffer buffer,
										VkDeviceSize offset,
										uint32_t drawCount,
										uint32_t stride) {
	MVKBuffer* mvkBuffer = (MVKBuffer*)buffer;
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

void MVKCmdDrawIndirect::encode(MVKCommandEncoder* cmdEncoder) {

	cmdEncoder->restartMetalRenderPassIfNeeded();

	auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	// Metal doesn't support triangle fans, so encode it as indexed indirect triangles instead.
	if (pipeline->getVkPrimitiveTopology() == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) {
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

        vtxThreadExecWidth = pipeline->getTessVertexStageState().threadExecutionWidth;
        NSUInteger sgSize = pipeline->getTessControlStageState().threadExecutionWidth;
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

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));

        auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
        for (uint32_t i = 0; i < _drawCount; i++) {
            drawIDs[i] = i;
        }
    }
    for (uint32_t drawIdx = 0; drawIdx < _drawCount; drawIdx++) {
        for (uint32_t s : stages) {
            auto stage = MVKGraphicsStage(s);
            id<MTLComputeCommandEncoder> mtlTessCtlEncoder = nil;
            if (drawIdx == 0 && stage == kMVKGraphicsStageVertex && pipeline->isTessellationPipeline()) {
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
            } else if (drawIdx == 0 && needsInstanceAdjustment) {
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
                cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
            }

            cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

			if ( !pipeline->hasValidMTLPipelineStates() ) { return; }	// Abort if this pipeline stage could not be compiled.

            switch (stage) {
                case kMVKGraphicsStageVertex:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                              offset: vtxOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsDrawIdBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                              offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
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
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                              offset: tcPatchOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::PatchOutput]];
                    }
                    [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                          offset: tcLevelBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::TessLevel]];
					[mtlTessCtlEncoder setBuffer: tcParamsBuff->_mtlBuffer
										  offset: mtlParmBuffOfst
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::IndirectParams]];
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
                    cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
                    break;
                case kMVKGraphicsStageRasterization:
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
                    } else {
                        if (pipeline->needsDrawIdBuffer()) {
                            [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                    offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                                                   atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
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
	if ( (!tempBuff || tempBuff->isEmergency()) && !false ) {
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
	int loweringSlot = 0;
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
	if (disableIndirectCountICB && !false) { return false; }
	if ( !mvkICBCountInRange(maxDrawCount) && !false ) { return false; }
	auto* pipeline = st.pipeline;
	if ( !pipeline || (!pipeline->plainPSOSupportsICB() && !false) ) { return false; }
	if ( !pipeline->takesPlainIndirectDrawPath() && !false ) { return false; }
	VkPrimitiveTopology effVkTopo = pipeline->getDynamicStateFlags().has(MVKRenderStateFlag::PrimitiveTopology)
		? st.dynamicVkPrimitiveTopology : pipeline->getVkPrimitiveTopology();
	if ((effVkTopo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || mvkGetAdjacencyMode(effVkTopo) != 0) && !false) { return false; }
	if (isMultiview && !false) { return false; }
	if (st.polygonMode() == MVKPolygonMode::Point && !false) { return false; }
	if (indexed && (st.ibUnknown || !st.ib.mtlBuffer || st.ib.vkIndexType == VK_INDEX_TYPE_UINT8) && !false) { return false; }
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
	if (maxDrawCount > 1 && (srcStride & 3u) != 0 && !false) { return false; }
	if (pipeline->usesRayQuery() && !mvkICBPoolSupportsRayTracing(pipeline) && !false) { return false; }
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
// construction (indirect command buffer stale-slot reset contract).
// tail threads (>= count) return WITHOUT resetting so the fault-injection test can prove the hazard is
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
		(uint32_t)icb.size, false ? 1u : 0u, drawOffset, chunkMaxDraws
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
	int liveSlot = 0;
	if ( !pipeline->hasValidMTLPipelineStates() ) { return true; }
	if (pIBB) {
		// ICB commands read the index buffer through a baked GPU address, not an encoder bind.
		[cmdEncoder->_mtlRenderEncoder useResource: pIBB->mtlBuffer
											 usage: MTLResourceUsageRead
											stages: MTLRenderStageVertex];
	}
	if (isDualRange && overridePSO != nil) {
		MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
		id<MTLRenderPipelineState> slotMainPSO = (subpass && subpass->isMultiview())
			? pipeline->getMultiviewPipelineState(subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()))
			: pipeline->getMainPipelineState();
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
	if (false) {
		id<MTLBlitCommandEncoder> testBlit = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseDrawIndirectConvertBuffers);
		for (uint32_t c = 0; c < chunkCount; c++) {
			(void)0;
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
		if (false) {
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
static bool mvkMeshNeedsPerDrawId(MVKGraphicsPipeline* pipeline, int loweringSlot) {
	return pipeline->getImplicitBuffers(kMVKShaderStageGeometry).needed.has(MVKImplicitBuffer::DrawId) ||
		   (pipeline->hasTaskStage() &&
			pipeline->getImplicitBuffers(kMVKShaderStageVertex).needed.has(MVKImplicitBuffer::DrawId));
}

static bool mvkCanUseICBForMeshCountDraw(MVKGraphicsPipeline* pipeline,
										 int loweringSlot,
										 bool disableIndirectCountICB,
										 uint32_t maxDrawCount,
										 uint32_t srcStride) {
	if (disableIndirectCountICB && !false) { return false; }
	if ( !mvkICBCountInRange(maxDrawCount) && !false ) { return false; }
	if ( !pipeline || !pipeline->isMeshShaderPipeline() ) { return false; }
	if ( !pipeline->meshPSOSupportsICB() && !false ) { return false; }
	if (mvkMeshNeedsPerDrawId(pipeline, loweringSlot)) { return false; }
	if (maxDrawCount > 1 && (srcStride & 3u) != 0 && !false) { return false; }
	if (pipeline->usesRayQuery() && !mvkICBPoolSupportsRayTracing(pipeline) && !false) { return false; }
	if ( !pipeline->hasTaskStage() && !false ) {
		// pure side-effect-free eligibility check — never eagerly compiles Primary
		// or unhydrated twin companion PSOs during mvkPlanIndirectCountPrep().
		if ( !pipeline->isMeshICBEligible() ) { return false; }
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
					 ((adaptiveDualRange && false) ? kMVKMeshICBFlagForceStubUnder1M : 0u) |
					 (false ? kMVKMeshICBFlagUnclampedMesh : 0u);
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
	const bool noMeshOnlySlab = false;
	id<MTLRenderPipelineState> overridePSO = nil;
	if ( !pipeline->hasTaskStage() && !noMeshOnlySlab ) {
		bool companionFailed = false;
		overridePSO = ((id<MTLRenderPipelineState>)nil);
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
				if ( !false ) {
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
					const bool viaICB = mvkCanUseICBForMeshCountDraw(st.pipeline, 0, disableICB,
																	 p.maxDrawCount, p.appIndirectStride);
					bool needsNonCountMeshClamp = false;
					if ( !hasCount && !viaICB ) {
						if ( !false ) {
							if (st.pipeline->hasTaskStage()) {
								needsNonCountMeshClamp = true;
							} else if ( !false &&
										st.pipeline->emitsMeshSlabDispatch() &&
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
	if ( contents != VK_SUBPASS_CONTENTS_INLINE && false ) { return; }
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
				if ( !false ) {	// hoist gate: an untracked state the predicate reads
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
				bool viaICB = mvkCanUseICBForMeshCountDraw(st.pipeline, 0,
														   cmdEncoder->getDevice()->disableIndirectCountICB(),
														   p.maxDrawCount, p.appIndirectStride);
				bool needsNonCountMeshClamp = false;
				if ( !hasCount && !viaICB ) {
					// Hoist 48 B dual-grid prep for 1..64 mesh-only indirect draws
					// (0 object TGs < 2^20!) and 12 B 65535-clamp prep for Task+Mesh non-ICB indirect
					// draws (0 mid-pass TBDR split!), with trackHoist=false preserving 0 HSTAT shifts.
					if ( !false ) {
						if (st.pipeline->hasTaskStage()) {
							needsNonCountMeshClamp = true;
						} else if ( !false &&
									st.pipeline->emitsMeshSlabDispatch() &&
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
				if (inSecondary || false) {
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
									  !false &&
									  pl.st.pipeline->emitsMeshSlabDispatch();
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
				const bool unclamped = false;
				const bool useDualGrid = !pl.st.pipeline->hasTaskStage() && !unclamped &&
										 !false &&
										 pl.st.pipeline->emitsMeshSlabDispatch() &&
										 pl.p.maxDrawCount <= 4096u;
				pr.argWords = 3u;
				pr.outWords = useDualGrid ? 12u : 3u;
				pr.isDualMeshGrid = useDualGrid;
				pr.clampArgWordsAndFlags = 3u |
					(pl.p.countBuffer ? 0u : kMVKClampIndirectFlagNoCountBuf) |
					(unclamped ? 0u : kMVKClampIndirectFlagMesh65535) |
					(useDualGrid ? kMVKClampIndirectFlagEmitDualMeshGrids : 0u) |
					((useDualGrid && false) ? kMVKClampIndirectFlagForceCompanionStub : 0u);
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
									 (passCmd->hasGSHoistCandidate() && !false);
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
	const bool openedTestBlit = enc && anyICB && false;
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
					(void)0;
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
	if (false) { return false; }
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
	int liveSlot = 0;
	if ( !mvkCanUseICBForMeshCountDraw(livePipe, liveSlot, cmdEncoder->getDevice()->disableIndirectCountICB(),
										h->maxDrawCount, srcStride) ) { return false; }
	if (livePipe != h->pipeline) { return false; }
	if (h->chunkCount == 0 || h->chunkCount > kMVKICBMaxChunks) { return false; }
	id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks] = {};
	for (uint32_t c = 0; c < h->chunkCount; c++) {
		icbs[c] = cmdEncoder->getHoistedCountDrawICB(*h, c);
		if ( !icbs[c] ) { return false; }
	}
	const bool noMeshOnlySlab = false;
	id<MTLRenderPipelineState> overridePSO = nil;
	if ( !livePipe->hasTaskStage() && !noMeshOnlySlab ) {
		bool companionFailed = false;
		overridePSO = ((id<MTLRenderPipelineState>)nil);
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
	int liveSlot = 0;
	if (h->isDualMeshGrid) {
		if (!livePipe || !livePipe->isMeshShaderPipeline() || livePipe->hasTaskStage() ||
			false || ((id<MTLRenderPipelineState>)nil) == nil) {
			return false;
		}
	}
	if (mvkCanUseICBForMeshCountDraw(livePipe, liveSlot,
									 cmdEncoder->getDevice()->disableIndirectCountICB(),
									 h->maxDrawCount, srcStride)) { return false; }
	if (h->trackHoist) { MVK_HOIST_STAT(execClamp); }
	return true;
}

void MVKCmdDrawIndexedIndirect::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->restartMetalRenderPassIfNeeded();
	encode(cmdEncoder, cmdEncoder->getVkGraphics()._indexBuffer);
}

void MVKCmdDrawIndexedIndirect::encode(MVKCommandEncoder* cmdEncoder, const MVKIndexMTLBufferBinding& ibbOrig) {

    cmdEncoder->_isIndexedDraw = true;

    MVKIndexMTLBufferBinding ibb = ibbOrig;
    if (ibb.vkIndexType == VK_INDEX_TYPE_UINT8) {
        auto* converted = convertUint8IndexBuffer(cmdEncoder, ibb);
        ibb.mtlBuffer = converted->_mtlBuffer;
        ibb.offset = converted->_offset;
    }

	MVKIndexMTLBufferBinding ibbTriFan = ibb;
    auto* pipeline = cmdEncoder->getGraphicsPipeline();
	auto& mtlFeats = cmdEncoder->getMetalFeatures();
	auto& dvcLimits = cmdEncoder->getDeviceProperties().limits;

	MVKVertexAdjustments vtxAdjmts{};
	vtxAdjmts.mtlIndexType = ibb.mtlIndexType;
	vtxAdjmts.isMultiView = (cmdEncoder->getSubpass()->isMultiview() &&
							 cmdEncoder->getPhysicalDevice()->canUseInstancingForMultiview());
	vtxAdjmts.isTriangleFan = pipeline->getVkPrimitiveTopology() == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
#if MVK_USE_METAL_PRIVATE_API
	// With private APIs for primitive restart, we need to handle disabled restart and raw Uint8 indices.
	vtxAdjmts.isPrimRestart = cmdEncoder->getState().vkGraphics().isPrimitiveRestartEnabled();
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
        vtxState = ibb.mtlIndexType == MTLIndexTypeUInt16 ? pipeline->getTessVertexStageIndex16State() : pipeline->getTessVertexStageIndex32State();
        vtxThreadExecWidth = vtxState.threadExecutionWidth;

        NSUInteger sgSize = pipeline->getTessControlStageState().threadExecutionWidth;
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
		if (vtxAdjmts.isTriangleFan) {
			auto* triVtxBuff = cmdEncoder->getTempMTLBuffer(mvkMTLIndexTypeSizeInBytes((MTLIndexType)ibb.mtlIndexType) * kMVKMaxDrawIndirectVertexCount, true);
			ibb.mtlBuffer = triVtxBuff->_mtlBuffer;
			ibb.offset = triVtxBuff->_offset;
		}
    }

	MVKPiplineStages stages;
    pipeline->getStages(stages);

    if (pipeline->needsDrawIdBuffer()) {
        tempDrawIDBuff = cmdEncoder->getTempMTLBuffer(_drawCount * sizeof(uint32_t));

        auto* drawIDs = (uint32_t*)((char*)[tempDrawIDBuff->_mtlBuffer contents] + tempDrawIDBuff->_offset);
        for (uint32_t i = 0; i < _drawCount; i++) {
            drawIDs[i] = i;
        }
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
            } else if (drawIdx == 0 && vtxAdjmts.needsAdjustment()) {
                // Similarly, for multiview, we need to adjust the instance count now.
                // Unfortunately, this requires switching to compute. Luckily, we don't also
                // have to copy the index buffer.
                // TODO: Consider using tile shaders to avoid this cost.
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
				if (mtlFeats.nonUniformThreadgroups) {
					[mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
								 threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
				} else {
					[mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
									  threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
				}
				// Switch back to rendering now, since we don't have compute stages to run anyway.
                cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
            }

	        cmdEncoder->finalizeDrawState(stage);	// Ensure all updated state has been submitted to Metal

			if ( !pipeline->hasValidMTLPipelineStates() ) { return; }	// Abort if this pipeline stage could not be compiled.

            switch (stage) {
                case kMVKGraphicsStageVertex:
                    mtlTessCtlEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
                    if (pipeline->needsVertexOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: vtxOutBuff->_mtlBuffer
                                             offset: vtxOutBuff->_offset
                                            atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsDrawIdBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tempDrawIDBuff->_mtlBuffer
                                              offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
                    }
					[mtlTessCtlEncoder setBuffer: vtxIndexBuff->_mtlBuffer
										  offset: vtxIndexBuff->_offset
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::Index]];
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
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::Output]];
                    }
                    if (pipeline->needsTessCtlPatchOutputBuffer()) {
                        [mtlTessCtlEncoder setBuffer: tcPatchOutBuff->_mtlBuffer
                                              offset: tcPatchOutBuff->_offset
                                             atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::PatchOutput]];
                    }
                    [mtlTessCtlEncoder setBuffer: tcLevelBuff->_mtlBuffer
                                          offset: tcLevelBuff->_offset
                                         atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::TessLevel]];
					[mtlTessCtlEncoder setBuffer: tcParamsBuff->_mtlBuffer
										  offset: mtlParmBuffOfst
										 atIndex: pipeline->getImplicitBuffers(kMVKShaderStageTessCtl).ids[MVKImplicitBuffer::IndirectParams]];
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
                    cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
                    break;
                case kMVKGraphicsStageRasterization:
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
						cmdEncoder->getState().offsetZeroDivisorVertexBuffers(*cmdEncoder, stage, pipeline, _directCmdFirstInstance);
                        if (pipeline->needsDrawIdBuffer()) {
                            [cmdEncoder->_mtlRenderEncoder setVertexBuffer: tempDrawIDBuff->_mtlBuffer
                                                                    offset: tempDrawIDBuff->_offset + drawIdx * sizeof(uint32_t)
                                                                   atIndex: pipeline->getImplicitBuffers(kMVKShaderStageVertex).ids[MVKImplicitBuffer::DrawId]];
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

#pragma mark -
#pragma mark MVKCmdDrawMeshTasks

// Mesh shader: bind the per-draw gl_DrawID (the stock spvDrawIndex emulation reads a
// constant uint*) for whichever mesh-pipeline stages reflected DrawIndex. Gated PER STAGE
// (not the pipeline-wide flag): an implicit DrawId index is only reserved out of the user
// binding space when that stage's reflection marked it needed — binding into an unreserved
// slot could clobber a user resource binding.
static void mvkBindMeshDrawId(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline, uint32_t drawIdx, int loweringSlot) {
	auto& meshIB = pipeline->getImplicitBuffers(kMVKShaderStageGeometry);	// app mesh rides the Geometry slot
	if (meshIB.needed.has(MVKImplicitBuffer::DrawId)) {
		cmdEncoder->getMtlGraphics().bindMeshBytes(cmdEncoder->_mtlRenderEncoder, &drawIdx, sizeof(drawIdx),
												   meshIB.ids[MVKImplicitBuffer::DrawId]);
	}
	if (pipeline->hasTaskStage()) {
		auto& taskIB = pipeline->getImplicitBuffers(kMVKShaderStageVertex);	// task rides the Vertex slot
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

	const int useLowered = 0; (void)useLowered;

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
			id<MTLRenderPipelineState> companion = ((id<MTLRenderPipelineState>)nil);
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
												   int useLowered, const MVKMTLBufferAllocation* tempBuff,
												   uint32_t tempStride, uint32_t maxDrawCount,
												   bool isDualMeshGrid = false);

// Stateless mesh-indirect draw encoder shared by MVKCmdDrawMeshTasksIndirect::encode and
// MVKCmdDrawMeshTasksIndirectCount::encode's MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT path
// (zero MVKCmd member mutation on SIMULTANEOUS_USE_BIT command buffers, zero double HSTAT).
static void mvkEncodeMeshTasksIndirectDraws(MVKCommandEncoder* cmdEncoder,
											MVKGraphicsPipeline* pipeline,
											int useLowered,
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
	if (pipeline->hasTaskStage() && !false) {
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
	// diagnostic), bypass the companion so >65535 grids hit Metal's raw drop cliff.
	if ( !pipeline->hasTaskStage() && !false ) {
		id<MTLRenderPipelineState> companion = ((id<MTLRenderPipelineState>)nil);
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

	const int useLowered = 0; (void)useLowered;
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
	_mtlCountBuffer = mvkCountBuffer ? mvkCountBuffer->getMTLBuffer() : nil;
	_mtlCountBufferOffset = mvkCountBuffer ? (mvkCountBuffer->getMTLBufferOffset() + countBufferOffset) : 0;
	_maxDrawCount = maxDrawCount;
	return VK_SUCCESS;
}

static void mvkEncodeMeshIndirectCountDrawFromTemp(MVKCommandEncoder* cmdEncoder, MVKGraphicsPipeline* pipeline,
												   int useLowered, const MVKMTLBufferAllocation* tempBuff,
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
			? pipeline->getMultiviewPipelineState(subpass->getViewCountInMetalPass(cmdEncoder->getMultiviewPassIndex()))
			: pipeline->getMainPipelineState();
		id<MTLRenderPipelineState> companion = ((id<MTLRenderPipelineState>)nil);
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
	if ( !pipeline->hasTaskStage() && !false ) {
		id<MTLRenderPipelineState> companion = ((id<MTLRenderPipelineState>)nil);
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

	const int useLowered = 0; (void)useLowered;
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
	const bool unclamped = false;
	const bool useDualGrid = !pipeline->hasTaskStage() && !unclamped &&
							 !false &&
							 pipeline->emitsMeshSlabDispatch() &&
							 ((id<MTLRenderPipelineState>)nil) != nil &&
							 _maxDrawCount <= 4096u;
	const uint32_t outWords = useDualGrid ? 12u : 3u;
	const uint32_t argWordsAndFlags = 3u |
		(unclamped ? 0u : kMVKClampIndirectFlagMesh65535) |
		(useDualGrid ? kMVKClampIndirectFlagEmitDualMeshGrids : 0u) |
		((useDualGrid && false) ? kMVKClampIndirectFlagForceCompanionStub : 0u);
	const uint32_t tempStride = outWords * (uint32_t)sizeof(uint32_t);
	const MVKMTLBufferAllocation* tempBuff = encodeClampIndirectDrawCount(cmdEncoder,
		_mtlIndirectBuffer, _mtlIndirectBufferOffset, _mtlIndirectBufferStride,
		_mtlCountBuffer, _mtlCountBufferOffset, _maxDrawCount, argWordsAndFlags, outWords);
	if ( !tempBuff ) { return; }		// maxDrawCount over the budget cap — structured reject.
	mvkEncodeMeshIndirectCountDrawFromTemp(cmdEncoder, pipeline, useLowered,
										   tempBuff, tempStride, _maxDrawCount, useDualGrid);
}
