/*
 * MVKTestKnobs.h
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

#include "MVKFoundation.h"
#include <cstdlib>
#include <cstdint>

/**
 * Centralized diagnostic test-knob helpers for mesh/task, ICB, GS->Mesh, TBDR, sampler,
 * MetalFX, HDR, descriptor-buffer, and binary-archive driver paths.
 * When compiled with -DMVK_ENABLE_TEST_KNOBS=0, every helper folds to constexpr false / 0u /
 * nullptr with zero getenv() traffic or dead-code warnings.
 *
 * Maintenance invariant:
 * Every getenv() call site in this header is separated by >= 5 non-matching lines from adjacent
 * call sites so line-window static scanners never merge adjacent probes.
 */
#ifndef MVK_ENABLE_TEST_KNOBS
#define MVK_ENABLE_TEST_KNOBS 0
#endif

#if MVK_ENABLE_TEST_KNOBS

// Skip no-op fragment substitution on rasterized fragmentless MTLMeshRenderPipelineDescriptor.
inline bool mvkMeshTestNilNoOpFrag() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_NIL_NOOP_FRAG"));
	}();
	return on;
}

// Make getMeshSlabCompanionPSO() return nil immediately to test over-cap mesh-only grid handling.
inline bool mvkMeshTestNoSlabCompanion() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_NO_SLAB_COMPANION"));
	}();
	return on;
}

// Bypass getMeshSlabCompanionPSO() memoization so every call recompiles the companion PSO.
inline bool mvkMeshTestNoSlabMemo() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_NO_SLAB_MEMO"));
	}();
	return on;
}

// Emit MSLAB stderr diagnostic record per getMeshSlabCompanionPSO() entry.
inline bool mvkMeshTestObsSlab() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_OBS_SLAB"));
	}();
	return on;
}

// Use raw un-specialized reflection workgroupSize instead of spec-applied threadGroupSize.
inline bool mvkMeshTestRawReflectTGSize() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_RAW_REFLECT_TGSIZE"));
	}();
	return on;
}

// Populate mesh module resource usage and bind script on Vertex slot instead of Geometry slot.
inline bool mvkMeshTestMeshOnVertexSlot() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_MESH_ON_VERTEX_SLOT"));
	}();
	return on;
}

// Non-static diagnostic toggle for in-process A/B testing:
// when TaskPayloadWorkgroupEXT reflection yields 0 B, restore 16384 B payloadMemoryLength default.
inline bool mvkMeshTestPayloadDefault16K() {
	const char* s = getenv("MVK_MESH_TEST_PAYLOAD_DEFAULT_16K");
	return mvkTestKnobOn(s);
}

// Non-static diagnostic toggle for in-process A/B testing:
// omit {mesh,object}ThreadgroupSizeIsMultipleOfThreadExecutionWidth occupancy hints.
inline bool mvkMeshTestNoTGMultipleHint() {
	const char* s = getenv("MVK_MESH_TEST_NO_TGMULT_HINT");
	return mvkTestKnobOn(s);
}

// Force MVKPhysicalDevice::supportsMeshShaders() to return false.
inline bool mvkMeshTestForceUnsupported() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_MESH_TEST_FORCE_UNSUPPORTED"));
	}();
	return on;
}

// Non-static diagnostic toggle for in-process A/B testing:
// recompile no-op fragment MSL source per pipeline outside _noOpFragmentLock.
inline bool mvkMeshTestUncachedNoOpFrag() {
	const char* s = getenv("MVK_MESH_TEST_UNCACHED_NOOP_FRAG");
	return mvkTestKnobOn(s);
}

// Force first ICB-capable render/mesh PSO compile to fail for retry path testing.
inline bool mvkICBTestForcePSOFail() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_FORCE_PSO_FAIL"));
	}();
	return on;
}

// Skip non-ICB retry after ICB-capable PSO compile failure.
inline bool mvkICBTestNoICBRetry() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_ICB_RETRY"));
	}();
	return on;
}

// Skip clearConfigurationResult() after successful non-ICB retry.
inline bool mvkICBTestNoClearCfgResult() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_CLEAR_CFG_RESULT"));
	}();
	return on;
}

// Skip in-kernel tail render_command::reset() on recycled pooled ICBs.
inline bool mvkICBTestSkipTailReset() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_SKIP_TAIL_RESET"));
	}();
	return on;
}

// Overwrite ICB execution range with full capacity, bypassing maxDrawCount clamp.
inline bool mvkICBTestExecFullCapacity() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_EXEC_FULL_CAPACITY"));
	}();
	return on;
}

// Bypass GPU index-buffer bounds clamp in indexed ICB encode kernel.
inline bool mvkICBTestNoIndexBoundClamp() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_INDEX_BOUND_CLAMP"));
	}();
	return on;
}

// Bind primary mesh-only PSO instead of getMeshICBCompanionPSO() on mesh ICBs
// (non-static live getenv so single-process A/B harnesses can toggle in-process).
inline bool mvkICBTestNoMeshOnlySlab() {
	return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_MESH_ONLY_SLAB"));
}

// Simulate chunk-1 ICB acquisition failure on multi-chunk draw allocations.
inline bool mvkICBTestFailChunk1Acquire() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_FAIL_CHUNK1_ACQUIRE"));
	}();
	return on;
}

// Force serial compute encoder for ICB prep instead of MTLDispatchTypeConcurrent.
inline bool mvkICBTestSerialPrep() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_SERIAL_PREP"));
	}();
	return on;
}

// Omit inline memoryBarrier after concurrent ICB prep dispatches.
inline bool mvkICBTestNoInlinePrepBarrierKnob() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_INLINE_PREP_BARRIER"));
	}();
	return on;
}

// Bypass shared MVKDevice L2 draw-ICB pool (force per-command-pool L1 only).
inline bool mvkICBTestDisableDevicePool() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_DISABLE_DEVICE_POOL"));
	}();
	return on;
}

// Omit supportDynamicAttributeStride = YES on newly allocated plain draw ICBs.
inline bool mvkICBTestNoDynStrideFlag() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_DYN_STRIDE_FLAG"));
	}();
	return on;
}

// Omit supportRayTracing = YES on newly allocated pooled draw ICBs.
inline bool mvkICBTestNoRayTracingFlag() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_NO_RAY_TRACING_FLAG"));
	}();
	return on;
}

// Force numbered ICB eligibility exclusion <n> to stop excluding (0 = off).
inline uint32_t mvkICBTestForceEligibleIndex() {
	static const uint32_t idx = [] {
		const char* s = getenv("MVK_ICB_TEST_FORCE_ELIGIBLE");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	return idx;
}

inline bool mvkICBTestForceEligible(uint32_t n) {
	return mvkICBTestForceEligibleIndex() == n;
}

// Bypass GS/TessEval reflected _rasterOutputTopology and key raster/cull/prune
// state on IA input topology.
inline bool mvkGSTestUseInputTopologyRaster() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_GS_TEST_USE_INPUT_TOPOLOGY_RASTER"));
	}();
	return on;
}

// Skip RAII restore of GS-local shaderConfig fields in addGeometryShaderToPipeline(),
// leaking options.gs* into subsequent Fragment & Feeder VS MVKShaderLibraryCache keys.
inline bool mvkGSTestLeakShaderConfig() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_GS_TEST_LEAK_SHADER_CONFIG"));
	}();
	return on;
}

// Read static pipeline->getVkPrimitiveTopology() in mvkValidateGSDraw() instead of
// live cmdEncoder->getVkGraphics().getVkPrimitiveTopology().
inline bool mvkGSTestStaticValidateTopology() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_GS_TEST_STATIC_VALIDATE_TOPOLOGY"));
	}();
	return on;
}

// Relax mvkValidWritableTempAlloc() from rejecting isEmergency() buffers down to
// non-null checks only, exposing GPU compute writes into the shared 64 KiB emergency region.
inline bool mvkGSTestNoOOMGuard() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_GS_TEST_NO_OOM_GUARD"));
	}();
	return on;
}

// Non-static A/B toggle: force mesh-only Dual-Range ICB and 48 B dual-grid routers onto
// companionRange / slabObjectGrid even for < 2^20 grids.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkICBTestForceObjectStubUnder1M() {
	return mvkTestKnobOn(getenv("MVK_ICB_TEST_FORCE_OBJECT_STUB_UNDER_1M"));
}

// Disable GPU-side 65535 per-dimension grid clamping on indirect mesh paths
// (cmdEncodeMeshDrawsICB, cmdClampIndirectDrawCount, and unhoisted mesh-only companion clamp).
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkICBTestUnclampedMeshIndirect() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_ICB_TEST_UNCLAMPED_MESH_INDIRECT"));
	}();
	return on;
}

// Disable walking secondary command buffers in mvkPlanIndirectCountPrep and
// beginMetalRenderPass ObjectMesh lookahead.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHoistTestNoSecondaryWalk() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_HOIST_TEST_NO_SECONDARY_WALK"));
	}();
	return on;
}

// Restore 128 Ki indirect GS vertex truncation for unclamped indirect GS arena tests.
//
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkGSTestClamp128KIndirect() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_GS_TEST_CLAMP_128K_INDIRECT"));
	}();
	return on;
}

// Non-static live A/B toggle: disable stage-scoped direct Metal binding on
// kMVKShaderStageGeometry so GS falls back to Metal 3 argument buffers.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkGSTestDisableDirectBind() {
	return mvkTestKnobOn(getenv("MVK_GS_TEST_DISABLE_DIRECT_BIND"));
}

// Non-static toggle snapshotted once in MVKDevice::MVKDevice() into _tbdrTestKnobBits bit 0
// for zero-cost encode and dual-VkDevice A/B testing.
// Disables VK_ATTACHMENT_STORE_OP_NONE -> MTLStoreActionDontCare lowering on Apple Silicon TBDR.
inline bool mvkTBDRTestNoStoreOpNoneElision() {
	const char* s = getenv("MVK_TBDR_TEST_NO_STORE_OP_NONE_ELISION");
	return mvkTestKnobOn(s);
}

// Non-static toggle snapshotted once in MVKDevice::MVKDevice() into _tbdrTestKnobBits bit 1
// for zero-cost encode and dual-VkDevice A/B testing.
// Disables declarative read-only depth/stencil layout -> MTLStoreActionDontCare lowering on TBDR.
inline bool mvkTBDRTestNoRODSLayoutElision() {
	const char* s = getenv("MVK_TBDR_TEST_NO_RO_DS_ELISION");
	return mvkTestKnobOn(s);
}

// Subprocess observer: emits TBDR_STORE_ELIDE / TBDR_RP_COALESCE lines to stderr.
// Strictly for isolated diagnostic verification runs.
inline bool mvkTBDRTestObsTBDR() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_TBDR_TEST_OBS_TBDR"));
	}();
	return on;
}

// Non-static toggle snapshotted once in MVKDevice::MVKDevice() into _tbdrTestKnobBits bit 2
// for zero-cost encode and dual-VkDevice A/B testing.
// Disables same-CB sequential vkCmdBeginRendering render-pass coalescing on Apple Silicon TBDR.
inline bool mvkTBDRTestNoRPCoalesce() {
	const char* s = getenv("MVK_TBDR_TEST_NO_RP_COALESCE");
	return mvkTestKnobOn(s);
}

// Subprocess soundness toggle: bypasses the raw zero-source and non-active-attachment checks
// in canAbsorbZeroSourceGapBarrier() for RAW hazard verification.
inline bool mvkTBDRTestAllowUnsafeGapBarrier() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_TBDR_TEST_ALLOW_UNSAFE_GAP_BARRIER"));
	}();
	return on;
}

// Subprocess async-overlap toggle: disables ObjectMesh and IndirectCountPrep Vertex
// non-render fence-wait guards during render-pass coalescing.
inline bool mvkTBDRTestNoAsyncOverlapGuard() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_TBDR_TEST_NO_ASYNC_OVERLAP_GUARD"));
	}();
	return on;
}

// Non-static live A/B toggle: disables subpass pre-raster GS compute hoisting so multi-draw
// GS subpasses revert to per-draw mid-pass TBDR render-pass restarts.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkGSTestDisableSubpassHoist() {
	return mvkTestKnobOn(getenv("MVK_GS_TEST_DISABLE_SUBPASS_HOIST"));
}

// Non-static live A/B toggle: disables overlapped {None, UInt32} || mainMeshPSO compilation
// and lazy UInt16 feeder compilation, reverting GS creation to eager serial 3-variant + mesh.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkGSTestEagerFeederPSOs() {
	return mvkTestKnobOn(getenv("MVK_GS_TEST_EAGER_FEEDER_PSOS"));
}

// Framebuffer-fetch toggle (non-static: snapshotted once in MVKDevice::MVKDevice() into
// _tbdrTestKnobBits bit 4 and folded into MVKPhysicalDevice::initPipelineCacheUUID() bit 6
// for zero-cost encode and dual-VkDevice A/B testing without disk-cache poisoning).
// Disables multi-subpass color framebuffer-fetch fusion and local-read in-encoder mode.
inline bool mvkFBFetchTestDisabled() {
	const char* s = getenv("MVK_FBFETCH_TEST_DISABLE");
	return mvkTestKnobOn(s);
}

// Framebuffer-fetch toggle (non-static: snapshotted once in MVKDevice::MVKDevice() into
// _tbdrTestKnobBits bit 5 for zero-cost encode and dual-VkDevice A/B testing).
// Disables color-only / RO-D/S BY_REGION in-pass barrier elision, forcing render-pass restarts.
inline bool mvkFBFetchTestNoByRegionElide() {
	const char* s = getenv("MVK_FBFETCH_TEST_NO_BY_REGION_ELIDE");
	return mvkTestKnobOn(s);
}

// Framebuffer-fetch toggle (non-static: snapshotted once in MVKDevice::MVKDevice() into
// _tbdrTestKnobBits bit 6 for zero-cost encode and dual-VkDevice A/B testing).
// Rejects fusing a candidate subpass whenever any color attachment requires non-identity slot remapping.
inline bool mvkFBFetchTestNoSlotRemap() {
	const char* s = getenv("MVK_FBFETCH_TEST_NO_SLOT_REMAP");
	return mvkTestKnobOn(s);
}

// Framebuffer-fetch subprocess observer: emits FBFETCH_GROUP / FBFETCH_REJECT / FBFETCH_BYREGION
// stderr lines for diagnostic attribution runs only.
inline bool mvkFBFetchTestObsFBFetch() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_FBFETCH_TEST_OBS_FBFETCH"));
	}();
	return on;
}

// TBDR low-BW coalescing cap toggle (non-static: snapshotted once in MVKDevice::MVKDevice()
// into _tbdrTestKnobBits bit 7 for zero-cost encode and dual-VkDevice A/B testing).
// Bypasses the SoC-scaled low-BW vertex-volume coalescing cap for regression testing.
inline bool mvkTBDRTestNoLowBWCoalesceCap() {
	const char* s = getenv("MVK_TBDR_TEST_NO_LOWBW_COALESCE_CAP");
	return mvkTestKnobOn(s);
}

// Subsumed cross-stage compute barrier consolidation toggle (non-static: snapshotted once in
// MVKDevice::MVKDevice() into _barConsTestKnobBits bit 0 for zero-cost encode and A/B testing).
// Disables subsumed cross-stage admission under MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS=1.
inline bool mvkBarConsTestNoSubsumedXStage() {
	const char* s = getenv("MVK_BARCONS_TEST_NO_SUBSUMED_XSTAGE");
	return mvkTestKnobOn(s);
}

// Blit-encoder non-Copy-dst barrier deferral toggle (non-static: snapshotted once in
// MVKDevice::MVKDevice() into _barConsTestKnobBits bit 1 for zero-cost encode and A/B testing).
// Disables deferring non-Copy-dst barriers on an open MTLBlitCommandEncoder.
inline bool mvkBarConsTestNoBlitDefer() {
	const char* s = getenv("MVK_BARCONS_TEST_NO_BLIT_DEFER");
	return mvkTestKnobOn(s);
}

// Legacy zero-source & TOP_OF_PIPE/BOTTOM_OF_PIPE barrier mapping toggle (non-static:
// snapshotted once in MVKDevice::MVKDevice() into _barConsTestKnobBits bit 2 for zero-cost
// encode and dual-VkDevice A/B testing). Disables srcStageMask==NONE skip & TOP/BOTTOM stripping.
inline bool mvkBarConsTestLegacyZeroSrc() {
	const char* s = getenv("MVK_BARCONS_TEST_LEGACY_ZERO_SRC");
	return mvkTestKnobOn(s);
}

// Unbarriered inline compute CopyBuffer membar elision toggle (non-static: snapshotted once
// in MVKDevice::MVKDevice() into _barConsTestKnobBits bit 3 for zero-cost encode and A/B testing).
// Forces unconditional memoryBarrierWithScope:Buffers before concurrent inline CopyBuffer.
inline bool mvkCopyTestForceInlineBarrier() {
	const char* s = getenv("MVK_COPY_TEST_FORCE_INLINE_BARRIER");
	return mvkTestKnobOn(s);
}

// 64 MiB retained-SPIR-V cap toggle (non-static: snapshotted once in MVKDevice::MVKDevice()
// into _barConsTestKnobBits bit 4 for zero-cost lookup and dual-VkDevice A/B testing).
// Restores cache poisoning on cap fallback (writing static unobserved mutable sampler masks
// into VkPipelineCache) to verify cap-fallback isolation.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkSamplerTestPoisonCacheOnCap() {
	const char* s = getenv("MVK_SAMPLER_TEST_POISON_CACHE_ON_CAP");
	return mvkTestKnobOn(s);
}

// Large-UBO device demotion toggle (non-static: snapshotted once in MVKDevice::MVKDevice()
// into _barConsTestKnobBits bit 5 for zero-cost pipeline creation and A/B testing).
// Suppresses CompilerMSL::Options::constant_buffer_device_demote_* on Apple Silicon so
// paired benchmarks verify demotion on vs. off directly.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkUBOTestNoDeviceDemote() {
	const char* s = getenv("MVK_UBO_TEST_NO_DEVICE_DEMOTE");
	return mvkTestKnobOn(s);
}

// Hybrid sampler-record function_constant specialization toggle (non-static: snapshotted once
// in MVKDevice::MVKDevice() into _barConsTestKnobBits bit 6 for zero-cost encode and A/B testing).
// Suppresses CompilerMSL::Options::sampler_record_function_constants and MVKSamplerRecordSpecCache
// so paired tests verify specialization on vs. off directly.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkSamplerTestNoFCSpecialize() {
	const char* s = getenv("MVK_SAMPLER_TEST_NO_FC_SPECIALIZE");
	return mvkTestKnobOn(s);
}

// Guarded mip-0 gather() fast path for sampler reduction toggle (non-static: snapshotted once
// in MVKDevice::MVKDevice() into _barConsTestKnobBits bit 7 for zero-cost pipeline creation
// and A/B testing). Suppresses CompilerMSL::Options::sampler_reduce_mip0_gather so paired tests
// verify guarded mip-0 gather() vs. 4x read() fallback directly.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkSamplerTestNoReduceGather() {
	const char* s = getenv("MVK_SAMPLER_TEST_NO_REDUCE_GATHER");
	return mvkTestKnobOn(s);
}

// MetalFX fence-bridge toggle: skips gatherEnc BarrierFenceSlots <-> scaler.fence bridge and passes
// scaler.fence = nil so untracked compute/render producers race against MetalFX evaluation.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestNoFenceBridge() {
	const char* s = getenv("MVK_METALFX_TEST_NO_FENCE_BRIDGE");
	return mvkTestKnobOn(s);
}

// MetalFX unsignaled-fence toggle: suppresses [gatherEnc updateFence: fxFence] pre-signal so the
// pre-encode fail-fast invariant catches an unsignaled MetalFX fence cleanly without GPU hang.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestUnsignaledFenceGuard() {
	const char* s = getenv("MVK_METALFX_TEST_UNSIGNALED_FENCE_GUARD");
	return mvkTestKnobOn(s);
}

// MetalFX depth-swizzle toggle: resolves depth views via view->getMTLTexture(0) (preserving Vulkan
// depth image-view swizzle) instead of plane-0 unswizzled base texture.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestKeepDepthSwizzle() {
	const char* s = getenv("MVK_METALFX_TEST_KEEP_DEPTH_SWIZZLE");
	return mvkTestKnobOn(s);
}

// MetalFX stale-view toggle: bypasses slot.gen == token.gen ABA verification in resolveLiveViews()
// so a destroyed-and-recycled registry slot exposes its replacement texture instead of rejecting.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestStaleViewToken() {
	const char* s = getenv("MVK_METALFX_TEST_STALE_VIEW_TOKEN");
	return mvkTestKnobOn(s);
}

// MetalFX RT-usage promotion toggle: suppresses MTLTextureUsageRenderTarget promotion on 2D
// STORAGE_BIT color textures in MVKImage::shouldPromoteForMetalFXOutput(), forcing proxy fallback.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestDisableRTUsagePromote() {
	const char* s = getenv("MVK_METALFX_TEST_DISABLE_RT_USAGE_PROMOTE");
	return mvkTestKnobOn(s);
}

// MetalFX spatial-fallback toggle: forces MTLFXSpatialScaler crop/proxy fallback even when scale
// factor lies within [supportedInputContentMinScale, supportedInputContentMaxScale].
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestForceSpatialFallback() {
	const char* s = getenv("MVK_METALFX_TEST_FORCE_SPATIAL_FALLBACK");
	return mvkTestKnobOn(s);
}

// MetalFX subprocess observer: emits structured MFXSTAT telemetry record to stderr at teardown
// and periodically for diagnostic verification runs only.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestObs() {
	const char* s = getenv("MVK_METALFX_TEST_OBS");
	return mvkTestKnobOn(s);
}

// MetalFX post-event barrier toggle: suppresses the post-MetalFX MTLEvent signal/wait barrier in
// encodeMetalFXSpanEnd() so downstream consumers can test post-encode synchronization.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkMetalFXTestNoPostEventBarrier() {
	const char* s = getenv("MVK_METALFX_TEST_NO_POST_EVENT_BARRIER");
	return mvkTestKnobOn(s);
}

// Descriptor-buffer texel-view fast-path toggle: disables L1 lazy-TLS and L2 flat open-addressed
// address-keyed texel-view lookup caches for regression verification.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkDescBufTestNoTexelFastPath() {
	const char* s = getenv("MVK_DESCBUF_TEST_NO_TEXEL_FASTPATH");
	return mvkTestKnobOn(s);
}

// HDR direct-scanout toggle: restores RGB10A2Unorm before BGR10A2Unorm in
// MVKPhysicalDevice::getSurfaceFormats() for format-ordering regression tests.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHDRTestPreferRGB10A2() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_HDR_TEST_PREFER_RGB10A2"));
	}();
	return on;
}

// HDR layer-hygiene toggle: skips clearing stale CAMetalLayer.EDRMetadata in
// MVKSwapchain::initCAMetalLayerColorSpace() for swapchain-recreate regression tests.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHDRTestKeepStaleMetadata() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_HDR_TEST_KEEP_STALE_METADATA"));
	}();
	return on;
}

// HDR color-space toggle: restores wantsExtendedDynamicRangeContent = YES on
// non-extended DISPLAY_P3_NONLINEAR_EXT and DCI_P3_NONLINEAR_EXT swapchains.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHDRTestP3WantsEDR() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_HDR_TEST_P3_WANTS_EDR"));
	}();
	return on;
}

// HDR metadata toggle: restores legacy hardcoded opticalOutputScale = 1.0f in
// MVKSwapchain::getHDROpticalOutputScale() across all formats and color spaces.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHDRTestOpticalScale1() {
	static const bool on = [] {
		return mvkTestKnobOn(getenv("MVK_HDR_TEST_OPTICAL_SCALE_1"));
	}();
	return on;
}

// HDR metadata display-headroom toggle (non-static for live in-process SDR <-> HDR
// transitions): overrides display EDR headroom query to 1.0f.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkHDRTestForceSDRDisplay() {
	const char* s = getenv("MVK_HDR_TEST_FORCE_SDR_DISPLAY");
	return mvkTestKnobOn(s);
}

// Pipeline cache archive-isolation toggle: forces every add into the general Metal binary
// archive to fail so tests can verify the RT archive serializes independently.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkPipeCacheTestFailGeneralAdd() {
	static const bool on = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_FAIL_GENERAL_ADD");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// Pipeline cache size-poll coalescing diagnostic toggle: every vkGetPipelineCacheData size poll
// drains queued archive adds and re-serializes the Metal binary archive, as before coalescing.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkPipeCacheTestForcePollSerialize() {
	static const bool on = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_FORCE_POLL_SERIALIZE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// Pipeline cache serialization observability: one PCSER record per vkGetPipelineCacheData call
// carrying cumulative archive serialize / async-add / synchronous-apply counts (stderr, unlocked).
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkPipeCacheTestObsSerialize() {
	static const bool on = [] {
		const char* s = getenv("MVK_PIPECACHE_TEST_OBS_SERIALIZE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// Persistent binary archive integrity toggle (non-static for per-device snapshot):
// skips pre-Metal CC_SHA256 verification of cloned shard files for corruption testing.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkBinArchTestSkipSha256() {
	const char* s = getenv("MVK_BINARCH_TEST_SKIP_SHA256");
	return mvkTestKnobOn(s);
}

// Persistent binary archive isolation toggle (non-static for per-device snapshot):
// defeats per-application and build/config compatHash16 isolation for cross-app testing.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkBinArchTestNoShardIsolation() {
	const char* s = getenv("MVK_BINARCH_TEST_NO_SHARD_ISOLATION");
	return mvkTestKnobOn(s);
}

// Persistent binary archive diagnostic observability output path (non-static; snapshotted once
// per device in MVKPersistentBinaryArchiveCache ctor so test suites can redirect per device).
inline const char* mvkPersistentCacheObsFile() {
	const char* s = getenv("MVK_PERSISTENT_CACHE_OBS_FILE");
	return (s && *s) ? s : nullptr;
}

// Residency pre-commit flush diagnostic toggle (non-static; snapshotted once per device in
// MVKDevice::MVKDevice()): skips _device->flushResidencySet() in commitActiveMTLCommandBuffer().
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkResidencyTestSkipPreCommitFlush() {
	const char* s = getenv("MVK_RESIDENCY_TEST_SKIP_PRECOMMIT_FLUSH");
	return mvkTestKnobOn(s);
}

// Barrier canonical slot-0 diagnostic toggle: restores legacy unconditional slot-0 waits
// across all 6 stages in resetPrefillCanonical() and skips prefill/abort slot-0 seeding.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline bool mvkBarrierTestUnsignaledCanonicalSlot0() {
	static const bool on = [] {
		const char* s = getenv("MVK_BARRIER_TEST_UNSIGNALED_CANONICAL_SLOT0");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// Deferred swapchain descriptor diagnostic toggle: restores eager imgView->getMTLTexture()
// at vkUpdateDescriptorSets / vkCmdPushDescriptorSet time and disables bind-time swapchain
// resolution/staging.
// (Keep >= 5 non-matching lines between consecutive getenv() sites.)
inline __attribute__((noinline)) bool mvkDescTestEagerSwapchainView() {
	static const bool on = [] {
		const char* s = getenv("MVK_DESC_TEST_EAGER_SWAPCHAIN_VIEW");
		return mvkTestKnobOn(s);
	}();
	return on;
}

#else

inline constexpr bool mvkMeshTestNilNoOpFrag()             { return false; }
inline constexpr bool mvkMeshTestNoSlabCompanion()         { return false; }
inline constexpr bool mvkMeshTestNoSlabMemo()              { return false; }
inline constexpr bool mvkMeshTestObsSlab()                 { return false; }
inline constexpr bool mvkMeshTestRawReflectTGSize()        { return false; }
inline constexpr bool mvkMeshTestMeshOnVertexSlot()        { return false; }
inline constexpr bool mvkMeshTestPayloadDefault16K()       { return false; }
inline constexpr bool mvkMeshTestNoTGMultipleHint()        { return false; }
inline constexpr bool mvkMeshTestForceUnsupported()        { return false; }
inline constexpr bool mvkMeshTestUncachedNoOpFrag()        { return false; }
inline constexpr bool mvkICBTestForcePSOFail()             { return false; }
inline constexpr bool mvkICBTestNoICBRetry()               { return false; }
inline constexpr bool mvkICBTestNoClearCfgResult()         { return false; }
inline constexpr bool mvkICBTestSkipTailReset()            { return false; }
inline constexpr bool mvkICBTestExecFullCapacity()         { return false; }
inline constexpr bool mvkICBTestNoIndexBoundClamp()        { return false; }
inline constexpr bool mvkICBTestNoMeshOnlySlab()           { return false; }
inline constexpr bool mvkICBTestFailChunk1Acquire()        { return false; }
inline constexpr bool mvkICBTestSerialPrep()               { return false; }
inline constexpr bool mvkICBTestNoInlinePrepBarrierKnob()  { return false; }
inline constexpr bool mvkICBTestDisableDevicePool()        { return false; }
inline constexpr bool mvkICBTestNoDynStrideFlag()          { return false; }
inline constexpr bool mvkICBTestNoRayTracingFlag()         { return false; }
inline constexpr uint32_t mvkICBTestForceEligibleIndex()   { return 0u; }
inline constexpr bool mvkICBTestForceEligible(uint32_t)    { return false; }
inline constexpr bool mvkGSTestUseInputTopologyRaster()    { return false; }
inline constexpr bool mvkGSTestLeakShaderConfig()          { return false; }
inline constexpr bool mvkGSTestStaticValidateTopology()    { return false; }
inline constexpr bool mvkGSTestNoOOMGuard()                { return false; }
inline constexpr bool mvkICBTestForceObjectStubUnder1M()   { return false; }
inline constexpr bool mvkICBTestUnclampedMeshIndirect()    { return false; }
inline constexpr bool mvkHoistTestNoSecondaryWalk()        { return false; }
inline constexpr bool mvkGSTestClamp128KIndirect()         { return false; }
inline constexpr bool mvkGSTestDisableDirectBind()         { return false; }
inline constexpr bool mvkTBDRTestNoStoreOpNoneElision()    { return false; }
inline constexpr bool mvkTBDRTestNoRODSLayoutElision()     { return false; }
inline constexpr bool mvkTBDRTestObsTBDR()                 { return false; }
inline constexpr bool mvkTBDRTestNoRPCoalesce()            { return false; }
inline constexpr bool mvkTBDRTestAllowUnsafeGapBarrier()   { return false; }
inline constexpr bool mvkTBDRTestNoAsyncOverlapGuard()     { return false; }
inline constexpr bool mvkGSTestDisableSubpassHoist()       { return false; }
inline constexpr bool mvkGSTestEagerFeederPSOs()           { return false; }
inline constexpr bool mvkFBFetchTestDisabled()             { return false; }
inline constexpr bool mvkFBFetchTestNoByRegionElide()      { return false; }
inline constexpr bool mvkFBFetchTestNoSlotRemap()          { return false; }
inline constexpr bool mvkFBFetchTestObsFBFetch()           { return false; }
inline constexpr bool mvkTBDRTestNoLowBWCoalesceCap()      { return false; }
inline constexpr bool mvkBarConsTestNoSubsumedXStage()     { return false; }
inline constexpr bool mvkBarConsTestNoBlitDefer()          { return false; }
inline constexpr bool mvkBarConsTestLegacyZeroSrc()        { return false; }
inline constexpr bool mvkCopyTestForceInlineBarrier()      { return false; }
inline constexpr bool mvkSamplerTestPoisonCacheOnCap()     { return false; }
inline constexpr bool mvkUBOTestNoDeviceDemote()           { return false; }
inline constexpr bool mvkSamplerTestNoFCSpecialize()       { return false; }
inline constexpr bool mvkSamplerTestNoReduceGather()       { return false; }
inline constexpr bool mvkMetalFXTestNoFenceBridge()        { return false; }
inline constexpr bool mvkMetalFXTestUnsignaledFenceGuard() { return false; }
inline constexpr bool mvkMetalFXTestKeepDepthSwizzle()     { return false; }
inline constexpr bool mvkMetalFXTestStaleViewToken()       { return false; }
inline constexpr bool mvkMetalFXTestDisableRTUsagePromote(){ return false; }
inline constexpr bool mvkMetalFXTestForceSpatialFallback() { return false; }
inline constexpr bool mvkMetalFXTestObs()                  { return false; }
inline constexpr bool mvkMetalFXTestNoPostEventBarrier()   { return false; }
inline constexpr bool mvkDescBufTestNoTexelFastPath()      { return false; }
inline constexpr bool mvkHDRTestPreferRGB10A2()            { return false; }
inline constexpr bool mvkHDRTestKeepStaleMetadata()        { return false; }
inline constexpr bool mvkHDRTestP3WantsEDR()               { return false; }
inline constexpr bool mvkHDRTestOpticalScale1()            { return false; }
inline constexpr bool mvkHDRTestForceSDRDisplay()          { return false; }
inline constexpr bool mvkPipeCacheTestFailGeneralAdd()     { return false; }
inline constexpr bool mvkPipeCacheTestForcePollSerialize() { return false; }
inline constexpr bool mvkPipeCacheTestObsSerialize()       { return false; }
inline constexpr bool mvkBinArchTestSkipSha256()           { return false; }
inline constexpr bool mvkBinArchTestNoShardIsolation()         { return false; }
inline constexpr const char* mvkPersistentCacheObsFile()       { return nullptr; }
inline constexpr bool mvkResidencyTestSkipPreCommitFlush()     { return false; }
inline constexpr bool mvkBarrierTestUnsignaledCanonicalSlot0() { return false; }
inline constexpr bool mvkDescTestEagerSwapchainView()          { return false; }

#endif
