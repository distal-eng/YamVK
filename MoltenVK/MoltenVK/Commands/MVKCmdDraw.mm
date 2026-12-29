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

    // Running this stage prematurely ended the render pass, so we have to start it up again.
    cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);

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
	if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
		[mtlConvertEncoder dispatchThreads: MTLSizeMake(_drawCount, 1, 1)
					 threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
	} else {
		[mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(_drawCount, mtlConvertState.threadExecutionWidth), 1, 1)
						  threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
	}
	// Switch back to rendering now.
	cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);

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
	if ( !pipeline || (!false && !false) ) { return false; }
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

static uint64_t mvkHoistStatsPeriod();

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
static const MTLRenderStages kMVKPlainICBStages = MTLRenderStageVertex | MTLRenderStageFragment;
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
	if ( !false && !false ) { return false; }
	if (mvkMeshNeedsPerDrawId(pipeline, loweringSlot)) { return false; }
	if (maxDrawCount > 1 && (srcStride & 3u) != 0 && !false) { return false; }
	if (pipeline->usesRayQuery() && !mvkICBPoolSupportsRayTracing(pipeline) && !false) { return false; }
	if ( !pipeline->hasTaskStage() && !false ) {
		// pure side-effect-free eligibility check — never eagerly compiles Primary
		// or unhydrated twin companion PSOs during mvkPlanIndirectCountPrep().
		if ( !false ) { return false; }
	}
	return true;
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

// Draw-time half for the clamp class: the clamped temp is state-independent, but the DECISION
// was predicted (clamp = "not ICB-eligible"); a live state that would now take the ICB path is a
// misprediction and goes per-draw (ICB with restart, today's path) rather than looping a
// possibly ICB-range count on the CPU. Returns whether the hoisted temp was taken.
static bool mvkTakeHoistedClamp(MVKCommandEncoder* cmdEncoder, MVKCommandEncoder::MVKHoistedCountDraw* h, uint32_t srcStride, bool indexed) {
	if (mvkCanUseICBForPlainCountDraw(cmdEncoder, h->maxDrawCount, srcStride, indexed)) { return false; }
	MVK_HOIST_STAT(execClamp);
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
	return VK_SUCCESS;
}
