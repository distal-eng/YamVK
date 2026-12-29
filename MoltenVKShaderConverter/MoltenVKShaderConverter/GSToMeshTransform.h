/*
 * GSToMeshTransform.h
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

/*
 * GSToMeshTransform.h
 *
 * Geometry-shader emulation (GS-to-mesh lowering).
 *
 * Lowers a Vulkan geometry-shader SPIR-V module to an equivalent VK_EXT_mesh_shader
 * module *in place*, binary -> binary, so the STOCK SPIRV-Cross MeshEXT backend can
 * emit the MSL (no geometry knowledge needed in spirv_msl.cpp; its 2a/2b guard stays
 * frozen as defense-in-depth).
 *
 * The transform is first-party MoltenVKShaderConverter code built on SPIRV-Tools
 * opt::BuildModule -> mutate IRContext -> Module::ToBinary(). The runtime converter
 * already links SPIRVTools.xcframework (incl. the full opt lib), so this is a
 * zero-build-system-change dependency.
 *
 * Every unsupported GS class is REJECTED with a structured error (never garbage):
 * the reject flows converter -> MVKShaderLibrary conversion error -> pipeline error.
 */

#pragma once

#include "SPIRVFeederRecordLayout.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mvk {

/** Output primitive topology of the source geometry shader. */
enum class GSOutputTopology {
	Points,
	Lines,
	Triangles,
};

/**
 * Configuration and reported facts for one GS->MeshEXT lowering.
 *
 * The transform fills the reported fields from the source module; MoltenVK (Increment 3)
 * consumes batchSize (B) + inputVertsPerPrim to size the mesh dispatch and the PSO's
 * maxTotalThreadsPerMeshThreadgroup. On failure, errorMsg carries the class-specific reason.
 */
/// Bit flags for GSToMeshConfig:inputBuiltins live in SPIRVFeederRecordLayout.h (R3 SSOT).
static_assert(kGSInputBuiltinPointSize == (1u << 0) &&
              kGSInputBuiltinClipDistance == (1u << 1) &&
              kGSInputBuiltinCullDistance == (1u << 2),
              "kGSInputBuiltin* SSOT parity check");

struct GSToMeshConfig {
	// --- Provided by the caller (survive the reset at transform entry) ---
	/// Rewrite gl_Position.z to (z + w) / 2 at every mesh-vertex store (GL-style [-w,w]
	/// clip space -> Metal [0,w]; VK_EXT_depth_clip_control negativeOneToOne): the stock
	/// MSL backend's fixup_clipspace is a no-op for MeshEXT modules (verified by diff).
	/// NOTE the asymmetry: flip_vert_y IS applied by the stock backend (in the set_vertex
	/// epilogue, "Invert Y-axis for Metal"), so the transform must NOT fold the Y-flip —
	/// doing so double-flips and renders the geometry upside-down (found via the Willems
	/// geometryshader example).
	bool             fixupClipSpace = false;
	/// Optional target Geometry entry-point name (multi-EP SPIR-V modules; empty picks the sole Geometry EP).
	std::string      entryPointName;
	/// Optional sorted (SpecId, rawWord) specialization-constant overrides from VkSpecializationInfo.
	std::vector<std::pair<uint32_t, uint32_t>> fixedSpecConstants;
	/// Demote scalar double stage I/O to float via OpFConvert at boundary (matching CompilerMSL).
	bool             demoteFp64ToFp32 = false;
	/// Provoking vertex mode for OutputTriangleStrip & per-primitive builtins.
	GSProvokingVertexMode provokingVertexMode = GSProvokingVertexMode::First;

	// --- Reported by the transform ---
	uint32_t         maxVertices       = 0;                        ///< GS OutputVertices (per invocation).
	uint32_t         maxPrimitives     = 0;                        ///< Max output primitives per invocation (from topology + maxVertices).
	uint32_t         invocations       = 1;                        ///< GS Invocations (instancing): body runs N times per input prim,
	                                                               ///< each with a distinct gl_InvocationID and disjoint output region.
	uint32_t         inputVertsPerPrim = 0;                        ///< IVP: points=1, lines=2, triangles=3, lines_adj=4, triangles_adj=6.
	bool             inputIsAdjacency  = false;                    ///< True for InputLinesAdjacency / InputTrianglesAdjacency.
	uint32_t         batchSize         = 0;                        ///< B: input primitives per mesh threadgroup.
	bool             dynamicEmit       = false;                    ///< Data-dependent emit counts (control flow survived the
	                                                               ///< constant-loop unroll): the body runs with runtime emit
	                                                               ///< counters into worst-case slots; unwritten primitive slots
	                                                               ///< are CullPrimitiveEXT'd. Purely informational to MoltenVK
	                                                               ///< (dispatch math is unchanged — B already reflects it).
	bool             rasterSilent      = false;                    ///< SO-only GS: every emit is on a non-rasterized stream —
	                                                               ///< the raster stream emits nothing statically. The module keeps
	                                                               ///< STATIC mode with maxVertices/maxPrimitives floored to 1 for
	                                                               ///< array sizing only, and the prologue emits
	                                                               ///< SetMeshOutputsEXT(0,0): nothing rasterizes, the body still
	                                                               ///< runs (direct non-raster-stream capture stores + queries).
	uint32_t         inputRecordStride = 0;                        ///< Byte stride of one input-vertex record in the synthetic SSBO
	                                                               ///< (user inputs by location, gl_Position last; MSL natural layout —
	                                                               ///< matches the VS-as-compute feeder's capture struct).
	/// The record's user-input members, ascending by location, one packed word each:
	/// (location | vectorWidth << 16); vectorWidth = 1 for scalars, 0 if not a scalar/vector.
	/// MoltenVK derives the feeder's output mask + next-stage-input padding from this (the GS
	/// module's own reflection flattens per-vertex arrays, so it cannot provide true locations).
	std::vector<uint32_t> userInputs;
	/// Authoritative recursive Metal C++ feeder record node arena.
	std::vector<MVKGSRecordNode> recordNodes;
	/// gl_in builtin members (beyond gl_Position) the GS reads (kGSInputBuiltin* bitmask). Each
	/// is a record member appended after gl_Position; MoltenVK must keep the matching VS output
	/// unmasked in the feeder and declare it a next-stage input so the capture carries the value.
	uint32_t         inputBuiltins = 0;
	/// Declared float-array lengths of the GS's gl_in ClipDistance/CullDistance members (valid iff
	/// the matching inputBuiltins flag is set). The record carries that many scalar float members
	/// per builtin (gl_PerVertex member order: PointSize, then Clip, then Cull), and MoltenVK must
	/// verify the VS declares the same lengths — the capture struct and the record meet byte-for-byte.
	uint32_t         inputClipDistances = 0;
	uint32_t         inputCullDistances = 0;
	GSOutputTopology outputTopology    = GSOutputTopology::Triangles;

	/// Descriptor set the transform placed its synthetic resources in (chosen above every user set to
	/// avoid collision): binding 0 = input SSBO, binding 1 = primCount UBO. MoltenVK (Increment 3)
	/// remaps (syntheticDescriptorSet, 0/1) to reserved Metal buffer indices via add_msl_resource_binding.
	/// Transform feedback: binding 2 = the xfb capture-parameter block (the legacy
	/// ulong[8] ABI, read as uint[16] low words), binding 3+b = capture buffer b (uint runtime array),
	/// and (dynamicEmit only) binding 7 = the per-thread emitted-primitive count SSBO.
	uint32_t         syntheticDescriptorSet = 0;

	// --- Transform feedback multi-stream INPUT (set by the caller, survives the reset) ---
	/// The vertex stream that rasterizes (VkPipelineRasterizationStateStreamCreateInfoEXT::
	/// rasterizationStream, default 0): this stream's Emit/End markers drive the mesh outputs;
	/// other streams' markers are capture-only (multi-stream SO, OutputPoints modules only).
	uint32_t         rasterizationStream = 0;

	// --- Transform feedback: transform-feedback capture from the GS ---
	/// Whether the module captures to transform-feedback buffers; the fields below are valid iff set.
	bool             hasXfb = false;
	/// Capture stride in bytes for each xfb buffer (0 = the module does not capture to it).
	uint32_t         xfbStrides[4] = {};
	/// Transform feedback: the vertex stream captured to each xfb buffer (valid where
	/// xfbStrides != 0; Vulkan requires all outputs on one buffer to share a stream), and the
	/// capture records one input primitive produces per draw instance PER STREAM (the
	/// rasterization stream's slot equals xfbRecordsPerInputPrim; non-rasterized streams are
	/// points-only, so records == emits × invocations). The runtime's per-buffer byte accounting
	/// is records[stream[b]] × stride[b].
	uint32_t         xfbBufferStream[4] = {};
	uint32_t         xfbStreamRecordsPerInputPrim[4] = {};
	/// Vertices per assembled OUTPUT primitive (points=1, lines=2, triangles=3): capture happens per
	/// assembled primitive, so a strip-output GS repeats shared vertices in the record stream.
	uint32_t         xfbVertsPerOutPrim = 0;
	/// Capture records one input primitive produces per draw instance. Static emit:
	/// invocations * maxPrimitives * xfbVertsPerOutPrim — EXACT (every live thread emits exactly
	/// maxPrimitives primitives). Dynamic emit: (maxPrimitives + 1) * xfbVertsPerOutPrim —
	/// the WORST-CASE per-thread region stride in the runtime's scratch capture buffer, whose last
	/// primitive slot is the thread's scratch region (clamped emits land there; never compacted).
	/// The true per-thread record count is counts[thread] * xfbVertsPerOutPrim (binding 7).
	uint32_t         xfbRecordsPerInputPrim = 0;

	// --- Failure detail (set iff transformGeometryToMesh() returns false) ---
	std::string      errorMsg;
};

/**
 * Lower the geometry-shader module in `spirv` to a VK_EXT_mesh_shader module in place.
 *
 * On success returns true, replaces `spirv` with the MeshEXT SPIR-V, and populates `cfg`.
 * On any unsupported GS class returns false, leaves `spirv` untouched, and sets `cfg.errorMsg`.
 * The module is assumed to be a geometry-stage module (OpEntryPoint Geometry); a non-geometry
 * module is rejected with a structured error rather than mutated.
 */
bool transformGeometryToMesh(std::vector<uint32_t>& spirv, GSToMeshConfig& cfg);

}  // namespace mvk

// Thin forwarding includes for the split converter transform headers.
// Callers may include the focused headers directly or keep including GSToMeshTransform.h.
#include "CullDistanceToClipTransform.h"
#include "StageControlInlineTransform.h"
#include "FragmentInterfaceHarmonizeTransform.h"
