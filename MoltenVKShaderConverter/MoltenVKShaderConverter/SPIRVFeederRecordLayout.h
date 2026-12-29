/*
 * SPIRVFeederRecordLayout.h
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
 * SPIRVFeederRecordLayout.h
 *
 * Single authoritative Feeder VS (`main0_out`) <-> GS Input Record (`sVSOut`) recursive
 * Metal C++ layout calculator, shared between MoltenVKShaderConverter (GSToMeshTransform)
 * and MoltenVK (MVKGraphicsPipeline::newMTLGSFeederStageDescriptor).
 *
 * Public converter header — exposes zero SPIRV-Tools or SPIRV-Cross headers.
 */

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mvk {

/**
 * Bit flags for gl_in builtins (beyond gl_Position) a lowered GS reads, plumbed through the
 * feeder capture record after gl_Position. Single source of truth shared by
 * SPIRVToMSLConverter.h, GSToMeshTransform.h, and MVKPipeline.mm.
 */
enum GSInputBuiltinBits : uint32_t {
	kGSInputBuiltinNone         = 0u,
	kGSInputBuiltinPointSize    = 1u << 0,
	kGSInputBuiltinClipDistance = 1u << 1,
	kGSInputBuiltinCullDistance = 1u << 2,
};

/** Provoking vertex mode for lowered GS->Mesh triangle strips / per-primitive builtins. */
enum class GSProvokingVertexMode : uint8_t {
	First   = 0,  ///< Static VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
	Last    = 1,  ///< Static VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
	Dynamic = 2,  ///< VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT (runtime GSMeshDrawParams::flags bit 0)
};

enum class GSRecordNodeKind : uint8_t {
	ScalarOrVector = 0, // 8/16/32/64-bit scalar or vec2..4
	Matrix         = 1, // columns (2..4) of vecWidth (2..4)
	Array          = 2, // arrayCount elements of child node at nodes[firstChild]
	Struct         = 3, // arrayCount (=memberCount) contiguous children at nodes[firstChild .. firstChild+arrayCount)
	EmptyStruct1B  = 4, // Metal C++ empty struct: byteSize == 1, byteAlign == 1
	ComponentVec   = 5, // Location-merged m_location_L vector; children list aliased sub-variables
};

enum class GSRecordScalarKind : uint8_t {
	Float32 = 0,
	Int32   = 1,
	UInt32  = 2,
	Float16 = 3,
	Int16   = 4,
	UInt16  = 5,
	Int8    = 6,
	UInt8   = 7,
	Int64   = 8,
	UInt64  = 9,
	Float64 = 10,
};

/**
 * 28-byte zero-padding POD node (verified sizeof == 28, archive == 28 on arm64 & x86_64).
 * Root nodes (one per occupied top-level Location in ascending Location order) have isRoot == 1
 * and byteOffset == exact offset in main0_out / sVSOut; inner Struct members carry relative byteOffset.
 *
 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
 */
struct MVKGSRecordNode {
	uint32_t           location      = 0;  // SPIR-V Location
	uint32_t           byteOffset    = 0;  // Root: absolute offset in record; Member: offset in parent struct
	uint32_t           byteSize      = 0;  // Metal C++ sizeof(node) (includes inner struct tail padding)
	uint32_t           arrayCount    = 1;  // Array: element count (>=1); Struct/ComponentVec: child count
	uint32_t           firstChild    = 0;  // Struct/Array/ComponentVec: start index in arena
	uint8_t            byteAlign     = 4;  // Metal C++ alignof(node) in {1, 2, 4, 8, 16, 32}
	uint8_t            component     = 0;  // Starting SPIR-V Component (0..3)
	uint8_t            vecWidth      = 1;  // Scalar/vector/column width (1..4; for ComponentVec: K = max(comp+w))
	uint8_t            columns       = 1;  // Matrix columns (1..4)
	GSRecordNodeKind   kind          = GSRecordNodeKind::ScalarOrVector;
	GSRecordScalarKind scalar        = GSRecordScalarKind::Float32;
	uint8_t            componentMask = 0;  // Bitmask (bits 0..3) of components read/written at this Location
	uint8_t            isRoot        = 0;  // 1 = top-level main0_out / sVSOut member, 0 = inner child node

	bool operator==(const MVKGSRecordNode& o) const {
		return location == o.location && byteOffset == o.byteOffset && byteSize == o.byteSize &&
		       arrayCount == o.arrayCount && firstChild == o.firstChild && byteAlign == o.byteAlign &&
		       component == o.component && vecWidth == o.vecWidth && columns == o.columns &&
		       kind == o.kind && scalar == o.scalar && componentMask == o.componentMask && isRoot == o.isRoot;
	}
	bool operator!=(const MVKGSRecordNode& o) const { return !(*this == o); }
};
static_assert(sizeof(MVKGSRecordNode) == 28, "Zero padding in MVKGSRecordNode for Cereal validator");

struct MVKGSRecordLayout {
	std::vector<MVKGSRecordNode> nodes; // topological arena; roots have isRoot == 1
	uint32_t posOffset          = 0;
	uint32_t pointSizeOffset    = UINT32_MAX;
	uint32_t clipDistanceOffset = UINT32_MAX;
	uint32_t cullDistanceOffset = UINT32_MAX;
	uint32_t inputBuiltins      = 0;
	uint32_t clipDistanceCount  = 0;
	uint32_t cullDistanceCount  = 0;
	uint32_t recordStride       = 0; // ALWAYS a multiple of 16 (16 or 32), matching sizeof(main0_out)
};

/** Exact Metal C++ sizeof and alignof for a scalar or vector (vecWidth in 1..4). */
void gsRecordScalarSizeAlign(GSRecordScalarKind scalar, uint8_t vecWidth, uint32_t& outSize, uint8_t& outAlign);

/** Number of Vulkan interface locations consumed by the subtree rooted at `nodes[nodeIdx]`. */
uint32_t gsRecordNodeLocationSpan(const std::vector<MVKGSRecordNode>& nodes, uint32_t nodeIdx);

/**
 * Compute authoritative Metal C++ sizes, alignments, internal struct offsets, top-level root
 * offsets (sorted ascending by Location, then builtins ascending by spv::BuiltIn: Position,
 * PointSize, ClipDistance, CullDistance), and 16/32-byte-aligned recordStride.
 * Returns false if any size/offset exceeds interface bounds.
 */
bool finalizeGSFeederRecordLayout(MVKGSRecordLayout& layout);

/**
 * Reflect all non-builtin user StorageClass::Output variables of `(stageExecutionModel, entryPointName)`
 * into the exact same topological MVKGSRecordNode arena as GSToMeshTransform userIn (used by
 * MVKGraphicsPipeline::newMTLGSFeederStageDescriptor for nested-struct/composite VS<->GS parity).
 * `stageExecutionModel` is the numeric spv::ExecutionModel word (e.g., spv::ExecutionModelVertex).
 */
bool getShaderOutputRecordNodes(
	const std::vector<uint32_t>& spirv,
	uint32_t stageExecutionModel,
	const std::string& entryPointName,
	std::vector<MVKGSRecordNode>& outNodes,
	std::string& outErrorLog,
	const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecConstants = {},
	bool demoteFp64ToFp32 = false);

}  // namespace mvk
