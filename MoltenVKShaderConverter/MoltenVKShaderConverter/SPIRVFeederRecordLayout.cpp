/*
 * SPIRVFeederRecordLayout.cpp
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
 * SPIRVFeederRecordLayout.cpp
 *
 * Authoritative recursive Metal C++ struct layout calculator and SPIR-V output node reflector
 * matching CompilerMSL::add_interface_block under capture_output_to_buffer = true.
 */

#include "SPIRVFeederRecordLayout.h"
#include "SPIRVTransformIR.h"

#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace mvk {

using namespace spvir;

namespace {

// Upper bound for a single per-vertex feeder interface record (16 MiB) preventing 32-bit
// arithmetic wrap on pathological SPIR-V array sizes (e.g. OpTypeArray %v4f 0x40000000).
constexpr uint64_t kMaxFeederRecordBytes = 16ull * 1024ull * 1024ull;

inline uint64_t alignUpU64(uint64_t v, uint64_t a) {
	if (a <= 1u) { return v; }
	uint64_t rem = v % a;
	return rem ? (v + (a - rem)) : v;
}

bool scalarIs64Bit(GSRecordScalarKind s) {
	return s == GSRecordScalarKind::Int64 ||
	       s == GSRecordScalarKind::UInt64 ||
	       s == GSRecordScalarKind::Float64;
}

bool computeNodeSizeAlignRec(std::vector<MVKGSRecordNode>& nodes, uint32_t idx,
                             std::vector<uint8_t>& state, bool& overflow) {
	if (idx >= nodes.size()) { return true; }
	if (state[idx] != 0u) { return !overflow; }
	state[idx] = 1u;  // in-progress guard against malformed cycles

	switch (nodes[idx].kind) {
		case GSRecordNodeKind::ScalarOrVector: {
			uint32_t sz = 0;
			uint8_t al = 4;
			gsRecordScalarSizeAlign(nodes[idx].scalar, nodes[idx].vecWidth, sz, al);
			nodes[idx].byteSize = sz;
			nodes[idx].byteAlign = al;
			break;
		}
		case GSRecordNodeKind::ComponentVec: {
			uint32_t first = nodes[idx].firstChild;
			uint32_t cnt = nodes[idx].arrayCount;
			uint8_t maxEnd = nodes[idx].vecWidth;
			uint8_t mask = nodes[idx].componentMask;
			if (first < nodes.size()) {
				uint32_t limit = std::min<uint32_t>(cnt, uint32_t(nodes.size() - first));
				for (uint32_t i = 0; i < limit; ++i) {
					computeNodeSizeAlignRec(nodes, first + i, state, overflow);
					const MVKGSRecordNode& ch = nodes[first + i];
					uint8_t end = uint8_t(ch.component + std::max<uint8_t>(ch.vecWidth, 1u));
					if (end > maxEnd) { maxEnd = end; }
					mask |= ch.componentMask;
				}
			}
			if (maxEnd < 1u) { maxEnd = 1u; }
			if (maxEnd > 4u) { maxEnd = 4u; }
			nodes[idx].vecWidth = maxEnd;
			nodes[idx].componentMask = mask;
			uint32_t sz = 0;
			uint8_t al = 4;
			gsRecordScalarSizeAlign(nodes[idx].scalar, maxEnd, sz, al);
			nodes[idx].byteSize = sz;
			nodes[idx].byteAlign = al;
			break;
		}
		case GSRecordNodeKind::Matrix: {
			uint32_t colSz = 0;
			uint8_t colAl = 4;
			gsRecordScalarSizeAlign(nodes[idx].scalar, nodes[idx].vecWidth, colSz, colAl);
			uint64_t colStride = alignUpU64(colSz, colAl);
			uint64_t cols = std::max<uint32_t>(nodes[idx].columns, 1u);
			uint64_t total = colStride * cols;
			if (total > kMaxFeederRecordBytes) {
				overflow = true;
				total = kMaxFeederRecordBytes;
			}
			nodes[idx].byteAlign = colAl;
			nodes[idx].byteSize = static_cast<uint32_t>(total);
			break;
		}
		case GSRecordNodeKind::Array: {
			uint32_t child = nodes[idx].firstChild;
			if (child < nodes.size()) {
				computeNodeSizeAlignRec(nodes, child, state, overflow);
				uint64_t es = nodes[child].byteSize;
				uint8_t ea = std::max<uint8_t>(nodes[child].byteAlign, 1u);
				uint64_t stride = alignUpU64(es, ea);
				uint64_t cnt = std::max<uint32_t>(nodes[idx].arrayCount, 1u);
				uint64_t total = 0;
				if (stride > 0 && cnt > (kMaxFeederRecordBytes / stride)) {
					overflow = true;
					total = kMaxFeederRecordBytes;
				} else {
					total = stride * cnt;
					if (total > kMaxFeederRecordBytes) {
						overflow = true;
						total = kMaxFeederRecordBytes;
					}
				}
				nodes[idx].byteAlign = ea;
				nodes[idx].byteSize = static_cast<uint32_t>(total);
			} else {
				nodes[idx].byteAlign = 1u;
				nodes[idx].byteSize = 1u;
			}
			break;
		}
		case GSRecordNodeKind::EmptyStruct1B: {
			nodes[idx].byteSize = 1u;  // Metal C++ empty struct == 1 B
			nodes[idx].byteAlign = 1u;
			break;
		}
		case GSRecordNodeKind::Struct: {
			uint32_t first = nodes[idx].firstChild;
			uint32_t cnt = nodes[idx].arrayCount;
			if (cnt == 0u || first >= nodes.size()) {
				nodes[idx].kind = GSRecordNodeKind::EmptyStruct1B;
				nodes[idx].byteSize = 1u;
				nodes[idx].byteAlign = 1u;
				break;
			}
			uint64_t off = 0;
			uint8_t maxAl = 1u;
			uint32_t limit = std::min<uint32_t>(cnt, uint32_t(nodes.size() - first));
			for (uint32_t m = 0; m < limit; ++m) {
				computeNodeSizeAlignRec(nodes, first + m, state, overflow);
				uint8_t ma = std::max<uint8_t>(nodes[first + m].byteAlign, 1u);
				off = alignUpU64(off, ma);
				if (off > kMaxFeederRecordBytes) {
					overflow = true;
					off = kMaxFeederRecordBytes;
				}
				nodes[first + m].byteOffset = static_cast<uint32_t>(off);
				off += nodes[first + m].byteSize;
				if (off > kMaxFeederRecordBytes) {
					overflow = true;
					off = kMaxFeederRecordBytes;
				}
				if (ma > maxAl) { maxAl = ma; }
			}
			uint64_t total = alignUpU64(off, maxAl);
			if (total > kMaxFeederRecordBytes) {
				overflow = true;
				total = kMaxFeederRecordBytes;
			}
			nodes[idx].byteAlign = maxAl;
			nodes[idx].byteSize = static_cast<uint32_t>(total);
			break;
		}
	}

	state[idx] = 2u;
	return !overflow;
}

uint32_t nodeLocationSpanRec(const std::vector<MVKGSRecordNode>& nodes, uint32_t idx, uint32_t depth) {
	if (idx >= nodes.size() || depth > 32u) { return 0u; }
	const MVKGSRecordNode& n = nodes[idx];
	switch (n.kind) {
		case GSRecordNodeKind::ScalarOrVector:
		case GSRecordNodeKind::ComponentVec:
			return (scalarIs64Bit(n.scalar) && n.vecWidth >= 3u) ? 2u : 1u;
		case GSRecordNodeKind::Matrix: {
			uint32_t perCol = (scalarIs64Bit(n.scalar) && n.vecWidth >= 3u) ? 2u : 1u;
			return std::max<uint32_t>(n.columns, 1u) * perCol;
		}
		case GSRecordNodeKind::Array: {
			uint64_t span = uint64_t(std::max<uint32_t>(n.arrayCount, 1u)) *
			                uint64_t(nodeLocationSpanRec(nodes, n.firstChild, depth + 1u));
			return (span > kMaxFeederRecordBytes) ? static_cast<uint32_t>(kMaxFeederRecordBytes)
			                                      : static_cast<uint32_t>(span);
		}
		case GSRecordNodeKind::EmptyStruct1B:
			return 0u;
		case GSRecordNodeKind::Struct: {
			uint64_t total = 0u;
			if (n.firstChild < nodes.size()) {
				uint32_t limit = std::min<uint32_t>(n.arrayCount, uint32_t(nodes.size() - n.firstChild));
				for (uint32_t m = 0; m < limit; ++m) {
					total += nodeLocationSpanRec(nodes, n.firstChild + m, depth + 1u);
				}
			}
			return (total > kMaxFeederRecordBytes) ? static_cast<uint32_t>(kMaxFeederRecordBytes)
			                                       : static_cast<uint32_t>(total);
		}
	}
	return 1u;
}

// Zero-allocation SPIR-V type location span calculator matching nodeLocationSpanRec.
uint32_t spirvTypeLocationSpan(IRContext* ctx, uint32_t typeId, bool demoteFp64ToFp32, uint32_t depth) {
	if (depth > 32u) { return 0u; }
	auto* dum = ctx->get_def_use_mgr();
	Instruction* t = dum->GetDef(typeId);
	if (!t) { return 0u; }
	switch (t->opcode()) {
		case spv::Op::OpTypeInt:
		case spv::Op::OpTypeFloat:
			return 1u;
		case spv::Op::OpTypeVector: {
			Instruction* comp = dum->GetDef(t->GetSingleWordInOperand(0));
			uint32_t n = t->GetSingleWordInOperand(1);
			bool is64 = comp &&
			            ((comp->opcode() == spv::Op::OpTypeInt && comp->GetSingleWordInOperand(0) == 64u) ||
			             (comp->opcode() == spv::Op::OpTypeFloat && comp->GetSingleWordInOperand(0) == 64u && !demoteFp64ToFp32));
			return (is64 && n >= 3u) ? 2u : 1u;
		}
		case spv::Op::OpTypeMatrix: {
			uint32_t cols = std::max<uint32_t>(t->GetSingleWordInOperand(1), 1u);
			return cols * spirvTypeLocationSpan(ctx, t->GetSingleWordInOperand(0), demoteFp64ToFp32, depth + 1u);
		}
		case spv::Op::OpTypeArray: {
			Instruction* lenInst = dum->GetDef(t->GetSingleWordInOperand(1));
			if (!lenInst || lenInst->opcode() != spv::Op::OpConstant || lenInst->NumInOperands() != 1u) {
				return 1u;
			}
			const auto& words = lenInst->GetInOperand(0).words;
			uint64_t len = (words.size() == 1u) ? words[0]
			             : (words.size() == 2u ? (uint64_t(words[0]) | (uint64_t(words[1]) << 32)) : 0ull);
			if (len == 0u || len > kMaxFeederRecordBytes) { return 1u; }
			uint64_t span = len * uint64_t(spirvTypeLocationSpan(ctx, t->GetSingleWordInOperand(0), demoteFp64ToFp32, depth + 1u));
			return (span > kMaxFeederRecordBytes) ? static_cast<uint32_t>(kMaxFeederRecordBytes)
			                                      : static_cast<uint32_t>(span);
		}
		case spv::Op::OpTypeStruct: {
			uint64_t total = 0u;
			for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
				total += spirvTypeLocationSpan(ctx, t->GetSingleWordInOperand(m), demoteFp64ToFp32, depth + 1u);
			}
			return (total > kMaxFeederRecordBytes) ? static_cast<uint32_t>(kMaxFeederRecordBytes)
			                                       : static_cast<uint32_t>(total);
		}
		default:
			return 1u;
	}
}

bool mapSPIRVScalarKind(Instruction* t, bool demoteFp64ToFp32, bool allowDemoteScalarF64,
                        GSRecordScalarKind& outKind, std::string& err) {
	if (!t) {
		err = "GS->mesh: undefined scalar type in stage interface";
		return false;
	}
	if (t->opcode() == spv::Op::OpTypeBool) {
		err = "VUID-StandaloneSpirv-Input-07290: boolean user stage interface variables are not allowed";
		return false;
	}
	if (t->opcode() == spv::Op::OpTypeInt) {
		uint32_t w = t->GetSingleWordInOperand(0);
		bool isSigned = t->GetSingleWordInOperand(1) != 0u;
		switch (w) {
			case 8u:  outKind = isSigned ? GSRecordScalarKind::Int8  : GSRecordScalarKind::UInt8;  return true;
			case 16u: outKind = isSigned ? GSRecordScalarKind::Int16 : GSRecordScalarKind::UInt16; return true;
			case 32u: outKind = isSigned ? GSRecordScalarKind::Int32 : GSRecordScalarKind::UInt32; return true;
			case 64u: outKind = isSigned ? GSRecordScalarKind::Int64 : GSRecordScalarKind::UInt64; return true;
			default:
				err = "GS->mesh: unsupported integer scalar bit width in stage interface";
				return false;
		}
	}
	if (t->opcode() == spv::Op::OpTypeFloat) {
		uint32_t w = t->GetSingleWordInOperand(0);
		switch (w) {
			case 16u: outKind = GSRecordScalarKind::Float16; return true;
			case 32u: outKind = GSRecordScalarKind::Float32; return true;
			case 64u:
				if (demoteFp64ToFp32) {
					if (!allowDemoteScalarF64) {
						err = "GS->mesh: non-scalar double varying is not supported under fp64->fp32 demotion";
						return false;
					}
					outKind = GSRecordScalarKind::Float32;
				} else {
					outKind = GSRecordScalarKind::Float64;
				}
				return true;
			default:
				err = "GS->mesh: unsupported float scalar bit width in stage interface";
				return false;
		}
	}
	err = "GS->mesh: unsupported non-numeric scalar type in stage interface";
	return false;
}

bool decodeArrayLength(Instruction* lenInst, uint32_t& outLen, std::string& err) {
	if (!lenInst || lenInst->opcode() != spv::Op::OpConstant || lenInst->NumInOperands() != 1u) {
		err = "GS->mesh: user interface array has a non-literal length";
		return false;
	}
	const auto& words = lenInst->GetInOperand(0).words;
	uint64_t len64 = 0u;
	if (words.size() == 1u) {
		len64 = words[0];
	} else if (words.size() == 2u) {
		len64 = uint64_t(words[0]) | (uint64_t(words[1]) << 32);
	} else {
		err = "GS->mesh: user interface array has unsupported length constant width";
		return false;
	}
	if (len64 == 0u) {
		err = "GS->mesh: user interface array has zero length";
		return false;
	}
	if (len64 > kMaxFeederRecordBytes) {
		err = "GS->mesh: user interface array length exceeds interface size limit";
		return false;
	}
	outLen = static_cast<uint32_t>(len64);
	return true;
}

bool buildNodeAtSlot(IRContext* ctx, uint32_t typeId, bool demoteFp64ToFp32,
                     uint32_t location, uint8_t component, uint32_t depth,
                     uint32_t slotIdx, std::vector<MVKGSRecordNode>& nodes, std::string& err) {
	if (depth > 32u) {
		err = "GS->mesh: stage interface aggregate nesting depth exceeds limit";
		return false;
	}
	auto* dum = ctx->get_def_use_mgr();
	Instruction* t = dum->GetDef(typeId);
	if (!t) {
		err = "GS->mesh: user interface variable has an undefined type";
		return false;
	}
	nodes[slotIdx] = MVKGSRecordNode{};
	nodes[slotIdx].location = location;
	nodes[slotIdx].component = component;

	switch (t->opcode()) {
		case spv::Op::OpTypeBool:
		case spv::Op::OpTypeInt:
		case spv::Op::OpTypeFloat: {
			GSRecordScalarKind sk = GSRecordScalarKind::Float32;
			if (!mapSPIRVScalarKind(t, demoteFp64ToFp32, depth == 0u, sk, err)) { return false; }
			nodes[slotIdx].kind = GSRecordNodeKind::ScalarOrVector;
			nodes[slotIdx].scalar = sk;
			nodes[slotIdx].vecWidth = 1u;
			nodes[slotIdx].columns = 1u;
			uint32_t compWidth = scalarIs64Bit(sk) ? 2u : 1u;
			nodes[slotIdx].componentMask = (component < 4u)
				? uint8_t((((1u << compWidth) - 1u) << component) & 0x0Fu)
				: 0u;
			return true;
		}
		case spv::Op::OpTypeVector: {
			Instruction* comp = dum->GetDef(t->GetSingleWordInOperand(0));
			uint32_t n = t->GetSingleWordInOperand(1);
			if (n < 2u || n > 4u) {
				err = "GS->mesh: unsupported vector width in stage interface";
				return false;
			}
			GSRecordScalarKind sk = GSRecordScalarKind::Float32;
			if (!mapSPIRVScalarKind(comp, demoteFp64ToFp32, false, sk, err)) { return false; }
			nodes[slotIdx].kind = GSRecordNodeKind::ScalarOrVector;
			nodes[slotIdx].scalar = sk;
			nodes[slotIdx].vecWidth = uint8_t(n);
			nodes[slotIdx].columns = 1u;
			uint32_t compWidth = scalarIs64Bit(sk) ? std::min<uint32_t>(n * 2u, 4u) : n;
			nodes[slotIdx].componentMask = (component < 4u)
				? uint8_t((((1u << compWidth) - 1u) << component) & 0x0Fu)
				: 0u;
			return true;
		}
		case spv::Op::OpTypeMatrix: {
			Instruction* colT = dum->GetDef(t->GetSingleWordInOperand(0));
			uint32_t cols = t->GetSingleWordInOperand(1);
			if (!colT || colT->opcode() != spv::Op::OpTypeVector || cols < 2u || cols > 4u) {
				err = "GS->mesh: invalid matrix type in stage interface";
				return false;
			}
			Instruction* comp = dum->GetDef(colT->GetSingleWordInOperand(0));
			uint32_t rows = colT->GetSingleWordInOperand(1);
			if (rows < 2u || rows > 4u) {
				err = "GS->mesh: invalid matrix row count in stage interface";
				return false;
			}
			GSRecordScalarKind sk = GSRecordScalarKind::Float32;
			if (!mapSPIRVScalarKind(comp, demoteFp64ToFp32, false, sk, err)) { return false; }
			nodes[slotIdx].kind = GSRecordNodeKind::Matrix;
			nodes[slotIdx].scalar = sk;
			nodes[slotIdx].vecWidth = uint8_t(rows);
			nodes[slotIdx].columns = uint8_t(cols);
			nodes[slotIdx].componentMask = 0x0Fu;
			return true;
		}
		case spv::Op::OpTypeArray: {
			uint32_t elemId = t->GetSingleWordInOperand(0);
			Instruction* lenInst = dum->GetDef(t->GetSingleWordInOperand(1));
			uint32_t len = 0u;
			if (!decodeArrayLength(lenInst, len, err)) { return false; }
			uint32_t childSlot = uint32_t(nodes.size());
			nodes.emplace_back();
			if (!buildNodeAtSlot(ctx, elemId, demoteFp64ToFp32, location, 0u, depth + 1u, childSlot, nodes, err)) {
				return false;
			}
			nodes[slotIdx].kind = GSRecordNodeKind::Array;
			nodes[slotIdx].arrayCount = len;
			nodes[slotIdx].firstChild = childSlot;
			nodes[slotIdx].componentMask = 0x0Fu;
			return true;
		}
		case spv::Op::OpTypeStruct: {
			uint32_t mCount = t->NumInOperands();
			if (mCount == 0u) {
				nodes[slotIdx].kind = GSRecordNodeKind::EmptyStruct1B;
				nodes[slotIdx].arrayCount = 0u;
				nodes[slotIdx].firstChild = 0u;
				nodes[slotIdx].byteSize = 1u;
				nodes[slotIdx].byteAlign = 1u;
				nodes[slotIdx].componentMask = 0x0Fu;
				return true;
			}
			uint32_t firstChild = uint32_t(nodes.size());
			nodes.resize(firstChild + mCount);
			uint32_t curLoc = location;
			for (uint32_t m = 0; m < mCount; ++m) {
				uint32_t mTypeId = t->GetSingleWordInOperand(m);
				if (!buildNodeAtSlot(ctx, mTypeId, demoteFp64ToFp32, curLoc, 0u, depth + 1u, firstChild + m, nodes, err)) {
					return false;
				}
				curLoc += nodeLocationSpanRec(nodes, firstChild + m, 0u);
			}
			nodes[slotIdx].kind = GSRecordNodeKind::Struct;
			nodes[slotIdx].arrayCount = mCount;
			nodes[slotIdx].firstChild = firstChild;
			nodes[slotIdx].componentMask = 0x0Fu;
			return true;
		}
		default:
			err = "GS->mesh: unsupported user interface element type (opaque/runtime array)";
			return false;
	}
}

bool isScalarOrVecOp(Instruction* t) {
	return t && (t->opcode() == spv::Op::OpTypeInt ||
	             t->opcode() == spv::Op::OpTypeFloat ||
	             t->opcode() == spv::Op::OpTypeVector);
}

}  // namespace

void gsRecordScalarSizeAlign(GSRecordScalarKind scalar, uint8_t vecWidth, uint32_t& outSize, uint8_t& outAlign) {
	uint32_t base = 4u;
	switch (scalar) {
		case GSRecordScalarKind::Int8:
		case GSRecordScalarKind::UInt8:
			base = 1u; break;
		case GSRecordScalarKind::Float16:
		case GSRecordScalarKind::Int16:
		case GSRecordScalarKind::UInt16:
			base = 2u; break;
		case GSRecordScalarKind::Float32:
		case GSRecordScalarKind::Int32:
		case GSRecordScalarKind::UInt32:
			base = 4u; break;
		case GSRecordScalarKind::Int64:
		case GSRecordScalarKind::UInt64:
		case GSRecordScalarKind::Float64:
			base = 8u; break;
	}
	uint32_t w = std::max<uint32_t>(vecWidth, 1u);
	uint32_t al = (w <= 1u) ? base : ((w == 2u) ? (base * 2u) : (base * 4u));
	uint32_t sz = (w == 3u) ? (base * 4u) : (base * w);
	outSize = sz;
	outAlign = static_cast<uint8_t>(al);
}

uint32_t gsRecordNodeLocationSpan(const std::vector<MVKGSRecordNode>& nodes, uint32_t nodeIdx) {
	return nodeLocationSpanRec(nodes, nodeIdx, 0u);
}

bool finalizeGSFeederRecordLayout(MVKGSRecordLayout& layout) {
	bool overflow = false;
	std::vector<uint8_t> state(layout.nodes.size(), 0u);
	for (uint32_t i = 0; i < layout.nodes.size(); ++i) {
		computeNodeSizeAlignRec(layout.nodes, i, state, overflow);
	}

	std::vector<uint32_t> rootIndices;
	for (uint32_t i = 0; i < layout.nodes.size(); ++i) {
		if (layout.nodes[i].isRoot) { rootIndices.push_back(i); }
	}
	std::stable_sort(rootIndices.begin(), rootIndices.end(), [&](uint32_t a, uint32_t b) {
		if (layout.nodes[a].location != layout.nodes[b].location) {
			return layout.nodes[a].location < layout.nodes[b].location;
		}
		return layout.nodes[a].component < layout.nodes[b].component;
	});

	uint64_t cursor = 0u;
	uint64_t maxAlign = 16u;  // gl_Position (float4, align 16) is always present
	for (uint32_t r : rootIndices) {
		uint64_t al = std::max<uint32_t>(layout.nodes[r].byteAlign, 1u);
		cursor = alignUpU64(cursor, al);
		if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
		layout.nodes[r].byteOffset = static_cast<uint32_t>(cursor);
		cursor += layout.nodes[r].byteSize;
		if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
		if (al > maxAlign) { maxAlign = al; }
	}

	// Builtins follow user outputs in ascending spv::BuiltIn numeric order:
	// Position (0), PointSize (1), ClipDistance (3), CullDistance (4).
	cursor = alignUpU64(cursor, 16u);
	if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
	layout.posOffset = static_cast<uint32_t>(cursor);
	cursor += 16u;

	if (layout.inputBuiltins & kGSInputBuiltinPointSize) {
		cursor = alignUpU64(cursor, 4u);
		if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
		layout.pointSizeOffset = static_cast<uint32_t>(cursor);
		cursor += 4u;
	} else {
		layout.pointSizeOffset = UINT32_MAX;
	}

	if ((layout.inputBuiltins & kGSInputBuiltinClipDistance) && layout.clipDistanceCount > 0u) {
		cursor = alignUpU64(cursor, 4u);
		if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
		layout.clipDistanceOffset = static_cast<uint32_t>(cursor);
		cursor += 4ull * layout.clipDistanceCount;
	} else {
		layout.clipDistanceOffset = UINT32_MAX;
	}

	if ((layout.inputBuiltins & kGSInputBuiltinCullDistance) && layout.cullDistanceCount > 0u) {
		cursor = alignUpU64(cursor, 4u);
		if (cursor > kMaxFeederRecordBytes) { overflow = true; cursor = kMaxFeederRecordBytes; }
		layout.cullDistanceOffset = static_cast<uint32_t>(cursor);
		cursor += 4ull * layout.cullDistanceCount;
	} else {
		layout.cullDistanceOffset = UINT32_MAX;
	}

	cursor = alignUpU64(cursor, maxAlign);
	if (cursor > kMaxFeederRecordBytes) {
		overflow = true;
		cursor = alignUpU64(kMaxFeederRecordBytes, maxAlign);
	}
	layout.recordStride = static_cast<uint32_t>(cursor);
	return !overflow;
}

namespace spvir {

bool buildGSRecordNodeFromSPIRVType(IRContext* ctx, uint32_t typeId, bool demoteFp64ToFp32,
                                    uint32_t location, uint8_t component,
                                    std::vector<MVKGSRecordNode>& nodes, uint32_t& outNodeIdx,
                                    std::string& err) {
	uint32_t slot = uint32_t(nodes.size());
	nodes.emplace_back();
	if (!buildNodeAtSlot(ctx, typeId, demoteFp64ToFp32, location, component, 0u, slot, nodes, err)) {
		return false;
	}
	bool overflow = false;
	std::vector<uint8_t> state(nodes.size(), 0u);
	computeNodeSizeAlignRec(nodes, slot, state, overflow);
	if (overflow) {
		err = "GS->mesh: stage interface aggregate size exceeds limit";
		return false;
	}
	outNodeIdx = slot;
	return true;
}

}  // namespace spvir

bool getShaderOutputRecordNodes(
	const std::vector<uint32_t>& spirv,
	uint32_t stageExecutionModel,
	const std::string& entryPointName,
	std::vector<MVKGSRecordNode>& outNodes,
	std::string& outErrorLog,
	const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecConstants,
	bool demoteFp64ToFp32) {

	outNodes.clear();
	outErrorLog.clear();

	ParsedModule parsed = buildVulkan13Module(spirv);
	if (!parsed.ctx) {
		outErrorLog = "getShaderOutputRecordNodes: failed to parse SPIR-V" +
		              (parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")"));
		return false;
	}
	IRContext* ctx = parsed.ctx.get();
	expandDecorationGroups(ctx);
	if (hasSpecConstantOps(spirv)) {
		if (!freezeSpecConstantsInContext(ctx, fixedSpecConstants, /*freezeAllDefaults=*/false, outErrorLog)) {
			return false;
		}
	}
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();

	// Locate matching entry point and collect its declared interface variable set.
	Instruction* targetEP = nullptr;
	const auto targetModel = static_cast<spv::ExecutionModel>(stageExecutionModel);
	for (Instruction& ep : module->entry_points()) {
		if (static_cast<spv::ExecutionModel>(ep.GetSingleWordInOperand(0)) != targetModel) { continue; }
		if (entryPointName.empty() || decodeLiteralString(ep.GetInOperand(2)) == entryPointName) {
			targetEP = &ep;
			break;
		}
	}
	if (!targetEP) {
		outErrorLog = "getShaderOutputRecordNodes: matching entry point not found";
		return false;
	}
	std::unordered_set<uint32_t> epInterfaceVars;
	for (uint32_t i = 3; i < targetEP->NumInOperands(); ++i) {
		epInterfaceVars.insert(targetEP->GetSingleWordInOperand(i));
	}

	// Single O(A) annotation indexing pass for variables/types and struct members.
	struct DecoInfo {
		bool hasLocation = false;
		bool hasComponent = false;
		bool isBuiltIn = false;
		bool isBlock = false;
		uint32_t location = 0;
		uint32_t component = 0;
	};
	std::unordered_map<uint32_t, DecoInfo> idDecos;
	std::unordered_map<uint64_t, DecoInfo> memberDecos;
	auto memberKey = [](uint32_t sid, uint32_t mbr) -> uint64_t {
		return (uint64_t(sid) << 32) | uint64_t(mbr);
	};
	for (Instruction& a : module->annotations()) {
		if (a.opcode() == spv::Op::OpDecorate && a.NumInOperands() >= 2) {
			uint32_t id = a.GetSingleWordInOperand(0);
			auto dec = static_cast<spv::Decoration>(a.GetSingleWordInOperand(1));
			if (dec == spv::Decoration::Location && a.NumInOperands() >= 3) {
				auto& d = idDecos[id]; d.hasLocation = true; d.location = a.GetSingleWordInOperand(2);
			} else if (dec == spv::Decoration::Component && a.NumInOperands() >= 3) {
				auto& d = idDecos[id]; d.hasComponent = true; d.component = a.GetSingleWordInOperand(2);
			} else if (dec == spv::Decoration::BuiltIn) {
				idDecos[id].isBuiltIn = true;
			} else if (dec == spv::Decoration::Block) {
				idDecos[id].isBlock = true;
			}
		} else if (a.opcode() == spv::Op::OpMemberDecorate && a.NumInOperands() >= 3) {
			uint64_t k = memberKey(a.GetSingleWordInOperand(0), a.GetSingleWordInOperand(1));
			auto dec = static_cast<spv::Decoration>(a.GetSingleWordInOperand(2));
			if (dec == spv::Decoration::Location && a.NumInOperands() >= 4) {
				auto& d = memberDecos[k]; d.hasLocation = true; d.location = a.GetSingleWordInOperand(3);
			} else if (dec == spv::Decoration::Component && a.NumInOperands() >= 4) {
				auto& d = memberDecos[k]; d.hasComponent = true; d.component = a.GetSingleWordInOperand(3);
			} else if (dec == spv::Decoration::BuiltIn) {
				memberDecos[k].isBuiltIn = true;
			}
		}
	}
	static const DecoInfo kEmptyDeco{};
	auto getIdDeco = [&](uint32_t id) -> const DecoInfo& {
		auto it = idDecos.find(id);
		return (it != idDecos.end()) ? it->second : kEmptyDeco;
	};
	auto getMemberDeco = [&](uint32_t sid, uint32_t mbr) -> const DecoInfo& {
		auto it = memberDecos.find(memberKey(sid, mbr));
		return (it != memberDecos.end()) ? it->second : kEmptyDeco;
	};

	struct PendingRoot {
		uint32_t typeId = 0;
		uint32_t location = 0;
		uint8_t component = 0;
		bool isScalarOrVec = false;
		// For 1D arrays of scalar/vector so Component-aliased arrays unpack per-location matching CompilerMSL.
		bool isScalarOrVecArray = false;
		uint32_t arrayElemTypeId = 0;
		uint32_t arrayLen = 0;
		uint32_t elemLocSpan = 1;
	};
	std::vector<PendingRoot> rawRoots;

	auto addRawRoot = [&](uint32_t typeId, uint32_t loc, uint32_t comp) -> bool {
		Instruction* pt = dum->GetDef(typeId);
		if (!pt) { return true; }
		PendingRoot pr;
		pr.typeId = typeId;
		pr.location = loc;
		pr.component = static_cast<uint8_t>(comp);
		pr.isScalarOrVec = isScalarOrVecOp(pt);
		if (pt->opcode() == spv::Op::OpTypeArray) {
			uint32_t elemId = pt->GetSingleWordInOperand(0);
			Instruction* elemT = dum->GetDef(elemId);
			if (isScalarOrVecOp(elemT)) {
				uint32_t len = 0u;
				if (!decodeArrayLength(dum->GetDef(pt->GetSingleWordInOperand(1)), len, outErrorLog)) {
					return false;
				}
				pr.isScalarOrVecArray = true;
				pr.arrayElemTypeId = elemId;
				pr.arrayLen = len;
				pr.elemLocSpan = std::max<uint32_t>(spirvTypeLocationSpan(ctx, elemId, demoteFp64ToFp32, 0u), 1u);
			}
		}
		rawRoots.push_back(pr);
		return true;
	};

	for (Instruction& v : module->types_values()) {
		if (v.opcode() != spv::Op::OpVariable) { continue; }
		if (static_cast<spv::StorageClass>(v.GetSingleWordInOperand(0)) != spv::StorageClass::Output) { continue; }
		// SPIR-V §3.32.5 requires all statically used Input/Output variables on OpEntryPoint.
		if (epInterfaceVars.count(v.result_id()) == 0) { continue; }
		const DecoInfo& vd = getIdDeco(v.result_id());
		if (vd.isBuiltIn) { continue; }

		uint32_t pointee = pointeeTypeId(ctx, v.type_id());
		Instruction* pt = pointee ? dum->GetDef(pointee) : nullptr;
		if (!pt) { continue; }

		// Mirror CompilerMSL::add_variable_to_interface_block under capture_output_to_buffer = true:
		// a DecorationBlock struct (non-arrayed) flattens its top-level members into main0_out
		// (skipping any BuiltIn members like gl_PerVertex). Non-Block structs and arrays stay nested.
		if (pt->opcode() == spv::Op::OpTypeStruct && getIdDeco(pointee).isBlock) {
			uint32_t nextLoc = vd.location;
			bool anyMemberLoc = false;
			for (uint32_t m = 0; m < pt->NumInOperands(); ++m) {
				const DecoInfo& md = getMemberDeco(pointee, m);
				if (md.isBuiltIn) { continue; }
				if (md.hasLocation) {
					nextLoc = md.location;
					anyMemberLoc = true;
				} else if (!vd.hasLocation && !anyMemberLoc) {
					continue;
				}
				uint32_t mTypeId = pt->GetSingleWordInOperand(m);
				if (!addRawRoot(mTypeId, nextLoc, md.component)) { return false; }
				nextLoc += spirvTypeLocationSpan(ctx, mTypeId, demoteFp64ToFp32, 0u);
			}
			continue;
		}

		if (!vd.hasLocation) { continue; }
		if (!addRawRoot(pointee, vd.location, vd.component)) { return false; }
	}

	// Track non-zero Component usage per location slot so Component-decorated or start-location-
	// aliased scalar/vector arrays expand per-location matching CompilerMSL's m_location_L
	// (spirv_msl.cpp:5054, 7777-7798 looks up meta.location_meta strictly at the variable's start
	// location, so a comp=0 array with a comp!=0 variable only at an interior slot e > 0 stays
	// spvUnsafeArray<T, N>).
	std::unordered_set<uint32_t> locHasNonZeroComp;
	constexpr uint32_t kMaxExpandArrayLen = 1024u;
	for (const auto& pr : rawRoots) {
		if (pr.component == 0u) { continue; }
		if (pr.isScalarOrVecArray && pr.arrayLen <= kMaxExpandArrayLen) {
			for (uint32_t e = 0; e < pr.arrayLen; ++e) {
				locHasNonZeroComp.insert(pr.location + e * pr.elemLocSpan);
			}
		} else {
			uint32_t span = std::max<uint32_t>(spirvTypeLocationSpan(ctx, pr.typeId, demoteFp64ToFp32, 0u), 1u);
			uint32_t markSpan = std::min<uint32_t>(span, kMaxExpandArrayLen);
			for (uint32_t e = 0; e < markSpan; ++e) {
				locHasNonZeroComp.insert(pr.location + e);
			}
		}
	}

	// Group pending roots by Location, expanding Component-aliased scalar/vector arrays.
	std::map<uint32_t, std::vector<PendingRoot>> byLoc;
	for (const auto& pr : rawRoots) {
		bool shouldExpandArray = false;
		if (pr.isScalarOrVecArray) {
			if (pr.component != 0u) {
				shouldExpandArray = true;
			} else {
				shouldExpandArray = (locHasNonZeroComp.count(pr.location) != 0u);
			}
		}
		if (shouldExpandArray) {
			if (pr.arrayLen > kMaxExpandArrayLen) {
				outErrorLog = "getShaderOutputRecordNodes: Component-aliased array length exceeds limit";
				return false;
			}
			for (uint32_t e = 0; e < pr.arrayLen; ++e) {
				PendingRoot elem;
				elem.typeId = pr.arrayElemTypeId;
				elem.location = pr.location + e * pr.elemLocSpan;
				elem.component = pr.component;
				elem.isScalarOrVec = true;
				byLoc[elem.location].push_back(elem);
			}
		} else {
			byLoc[pr.location].push_back(pr);
		}
	}

	MVKGSRecordLayout layout;
	for (auto& kv : byLoc) {
		auto& group = kv.second;
		if (group.size() == 1u && group[0].component == 0u) {
			uint32_t idx = 0;
			if (!spvir::buildGSRecordNodeFromSPIRVType(ctx, group[0].typeId, demoteFp64ToFp32,
			                                           group[0].location, group[0].component,
			                                           layout.nodes, idx, outErrorLog)) {
				return false;
			}
			layout.nodes[idx].isRoot = 1u;
		} else {
			for (const auto& g : group) {
				if (!g.isScalarOrVec) {
					outErrorLog = "getShaderOutputRecordNodes: Component-aliased non-scalar/vector aggregate is not supported";
					return false;
				}
			}
			std::sort(group.begin(), group.end(), [](const PendingRoot& a, const PendingRoot& b) {
				return a.component < b.component;
			});
			uint32_t rootIdx = uint32_t(layout.nodes.size());
			layout.nodes.emplace_back();
			uint32_t firstChild = uint32_t(layout.nodes.size());
			layout.nodes.resize(firstChild + group.size());
			uint8_t maxEnd = 1u;
			uint8_t mask = 0u;
			GSRecordScalarKind baseScalar = GSRecordScalarKind::Float32;
			for (size_t i = 0; i < group.size(); ++i) {
				if (!buildNodeAtSlot(ctx, group[i].typeId, demoteFp64ToFp32,
				                     group[i].location, group[i].component, 0u,
				                     uint32_t(firstChild + i), layout.nodes, outErrorLog)) {
					return false;
				}
				const MVKGSRecordNode& ch = layout.nodes[firstChild + i];
				if (i == 0) { baseScalar = ch.scalar; }
				uint8_t end = uint8_t(ch.component + std::max<uint8_t>(ch.vecWidth, 1u));
				if (end > maxEnd) { maxEnd = end; }
				mask |= ch.componentMask;
			}
			layout.nodes[rootIdx] = MVKGSRecordNode{};
			layout.nodes[rootIdx].location = kv.first;
			layout.nodes[rootIdx].kind = GSRecordNodeKind::ComponentVec;
			layout.nodes[rootIdx].scalar = baseScalar;
			layout.nodes[rootIdx].component = 0u;
			layout.nodes[rootIdx].vecWidth = std::min<uint8_t>(maxEnd, 4u);
			layout.nodes[rootIdx].columns = 1u;
			layout.nodes[rootIdx].arrayCount = uint32_t(group.size());
			layout.nodes[rootIdx].firstChild = firstChild;
			layout.nodes[rootIdx].componentMask = mask;
			layout.nodes[rootIdx].isRoot = 1u;
		}
	}

	if (!finalizeGSFeederRecordLayout(layout)) {
		outErrorLog = "getShaderOutputRecordNodes: stage output record size exceeds limit";
		return false;
	}
	outNodes = std::move(layout.nodes);
	return true;
}

}  // namespace mvk
