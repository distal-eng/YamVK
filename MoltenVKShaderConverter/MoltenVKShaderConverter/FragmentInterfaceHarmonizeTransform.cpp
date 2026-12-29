/*
 * FragmentInterfaceHarmonizeTransform.cpp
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
 * FragmentInterfaceHarmonizeTransform.cpp
 *
 * Cross-stage fragment-input interface harmonization (base-type bitcast, unwritten varying
 * zero-fill, 64-bit narrowing, and cross-split component re-partitioning).
 */

#include "FragmentInterfaceHarmonizeTransform.h"
#include "SPIRVTransformIR.h"

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace mvk {

using namespace spvir;

#pragma mark - Fragment-input interface harmonization

// Raw-scan classification of one fragment Input variable (see the header comment): what the
// module declares at each user location, gathered without an IR parse so the common
// (already-consistent) path costs one linear pass over the words.
namespace {
	struct RawFragInput {
		uint32_t varId = 0;
		uint32_t location = 0;
		bool hasLocation = false;
		uint32_t component = 0;
		bool isBuiltin = false;
		bool isPerVertex = false;
		bool isPerPrimitive = false;
		uint32_t baseType = 0;     // 0 = other/aggregate, 1 = f32, 2 = i32, 3 = u32, 4 = i64, 5 = u64
		uint32_t vecWidth = 0;     // 1..4 for scalar/vector; 0 for aggregate
		uint32_t arrayLocSpan = 1; // >= 1 location span for constant-length arrays/matrices/structs
		bool locSpanKnown = false; // true iff arrayLocSpan covers the entire aggregate exactly
	};
}

HarmonizeFragInResult harmonizeFragmentInputInterface(const std::vector<uint32_t>& spirv,
													  std::vector<uint32_t>& outSpirv,
													  const std::vector<FragInputPrevOutput>& prevOuts,
													  bool prevOutsComplete,
													  std::string& errorMsg,
													  const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants) {
	errorMsg.clear();
	if (spirv.size() < 6) { return HarmonizeFragInResult::Unchanged; }
	auto fail = [&](const std::string& m) {
		errorMsg = "frag-in harmonize: " + m;
		return HarmonizeFragInResult::Error;
	};

	// --- raw pre-scan: OpEntryPoint and annotations precede types/variables in binary section
	// order, so one pass suffices. Word-level opcode/enum literals, same style as
	// hasNonEntryRTStageControlOp. ---
	constexpr uint32_t kOpEntryPoint = 15, kOpDecorate = 71, kOpMemberDecorate = 72,
					   kOpDecorationGroup = 73, kOpGroupDecorate = 74, kOpGroupMemberDecorate = 75,
					   kOpTypeInt = 21, kOpTypeFloat = 22, kOpTypeVector = 23, kOpTypeMatrix = 24,
					   kOpTypeArray = 28, kOpTypeStruct = 30, kOpTypePointer = 32,
					   kOpConstant = 43, kOpVariable = 59, kOpFunction = 54;
	constexpr uint32_t kExecModelFragment = 4;
	constexpr uint32_t kDecLocation = 30, kDecComponent = 31, kDecBuiltIn = 11,
					   kDecPerPrimitiveEXT = 5271, kDecPerVertexKHR = 5285;
	constexpr uint32_t kSCInput = 1;
	uint32_t fragEPCount = 0;
	std::unordered_set<uint32_t> fragEPInterfaceIds;        // interface IDs listed on Fragment OpEntryPoint(s)
	std::unordered_map<uint32_t, uint32_t> locOf, compOf;   // id -> Location / Component
	std::unordered_set<uint32_t> builtinIds, perVertexIds, perPrimitiveIds;
	std::unordered_set<uint32_t> structHasMemberLocOrBuiltin;
	std::unordered_map<uint32_t, uint32_t> scalarBase;      // type id -> 1/2/3/4/5 (f32/i32/u32/i64/u64)
	std::unordered_set<uint32_t> scalarTypeIds;             // any scalar int/float type id
	std::unordered_set<uint32_t> wide64ScalarIds;           // 64-bit int or float scalar type ids
	std::unordered_set<uint32_t> int32TypeIds;              // 32-bit int scalar type ids (for OpConstant array lengths)
	std::unordered_set<uint32_t> specConstIds;              // OpSpecConstant* result ids
	std::unordered_map<uint32_t, uint32_t> constU32;        // constant id -> uint32 value
	std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> vecOf;   // vec type id -> (comp type, count)
	std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> matOf;   // mat type id -> (col vec type, col count)
	std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> arrOf;   // arr type id -> (elem type, len id)
	std::unordered_map<uint32_t, std::vector<uint32_t>> structOf;        // struct type id -> member type ids
	std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptrOf;   // ptr type id -> (storage, pointee)
	bool hasSpecSizedInputArray = false;
	std::function<bool(uint32_t, uint32_t, uint32_t&)> computeLocSpan =
		[&](uint32_t tid, uint32_t depth, uint32_t& outSpan) -> bool {
		if (depth > 16) { return false; }
		if (scalarTypeIds.count(tid)) { outSpan = 1; return true; }
		auto vi = vecOf.find(tid);
		if (vi != vecOf.end()) {
			outSpan = (wide64ScalarIds.count(vi->second.first) && vi->second.second >= 3) ? 2u : 1u;
			return true;
		}
		auto mi = matOf.find(tid);
		if (mi != matOf.end()) {
			uint32_t colSpan = 0;
			if (mi->second.second == 0 || mi->second.second > 4 ||
				!computeLocSpan(mi->second.first, depth + 1, colSpan)) {
				return false;
			}
			outSpan = colSpan * mi->second.second;
			return true;
		}
		auto ai = arrOf.find(tid);
		if (ai != arrOf.end()) {
			if (specConstIds.count(ai->second.second)) {
				hasSpecSizedInputArray = true;
				return false;
			}
			auto li = constU32.find(ai->second.second);
			uint32_t elemSpan = 0;
			if (li == constU32.end() || li->second == 0 || li->second > 64 ||
				!computeLocSpan(ai->second.first, depth + 1, elemSpan)) {
				return false;
			}
			uint64_t total = uint64_t(li->second) * uint64_t(elemSpan);
			if (total == 0 || total > 256) { return false; }
			outSpan = uint32_t(total);
			return true;
		}
		auto sti = structOf.find(tid);
		if (sti != structOf.end()) {
			if (sti->second.empty() || structHasMemberLocOrBuiltin.count(tid)) { return false; }
			uint64_t total = 0;
			for (uint32_t mtid : sti->second) {
				uint32_t mSpan = 0;
				if (!computeLocSpan(mtid, depth + 1, mSpan)) { return false; }
				total += mSpan;
				if (total > 256) { return false; }
			}
			if (total == 0) { return false; }
			outSpan = uint32_t(total);
			return true;
		}
		return false;
	};
	std::vector<RawFragInput> inputs;
	{
		size_t w = 5;
		while (w < spirv.size()) {
			uint32_t wc = spirv[w] >> 16, op = spirv[w] & 0xFFFFu;
			if (wc == 0 || w + wc > spirv.size()) { break; }   // malformed; let the real parser complain
			if (op == kOpEntryPoint && wc >= 4) {
				if (spirv[w+1] == kExecModelFragment) {
					fragEPCount++;
					size_t nameW = w + 3;
					while (nameW < w + wc) {
						uint32_t word = spirv[nameW++];
						if ((word & 0x000000FFu) == 0 || (word & 0x0000FF00u) == 0 ||
							(word & 0x00FF0000u) == 0 || (word & 0xFF000000u) == 0) {
							break;
						}
					}
					for (size_t iw = nameW; iw < w + wc; ++iw) {
						fragEPInterfaceIds.insert(spirv[iw]);
					}
				}
			} else if (op == kOpDecorate && wc >= 3) {
				uint32_t tgt = spirv[w+1], dec = spirv[w+2];
				if (dec == kDecLocation && wc >= 4)  { locOf[tgt] = spirv[w+3]; }
				if (dec == kDecComponent && wc >= 4) { compOf[tgt] = spirv[w+3]; }
				if (dec == kDecBuiltIn)              { builtinIds.insert(tgt); }
				if (dec == kDecPerPrimitiveEXT)      { perPrimitiveIds.insert(tgt); }
				if (dec == kDecPerVertexKHR)         { perVertexIds.insert(tgt); }
			} else if (op == kOpMemberDecorate && wc >= 4) {
				uint32_t dec = spirv[w+3];
				if (dec == kDecLocation || dec == kDecBuiltIn) {
					structHasMemberLocOrBuiltin.insert(spirv[w+1]);
				}
			} else if (op == kOpGroupDecorate && wc >= 2) {
				uint32_t grp = spirv[w+1];
				auto gl = locOf.find(grp);
				auto gc = compOf.find(grp);
				bool gb = builtinIds.count(grp) != 0;
				bool gpp = perPrimitiveIds.count(grp) != 0;
				bool gpv = perVertexIds.count(grp) != 0;
				for (uint32_t oi = 2; oi < wc; ++oi) {
					uint32_t tgt = spirv[w + oi];
					if (gl != locOf.end())  { locOf[tgt] = gl->second; }
					if (gc != compOf.end()) { compOf[tgt] = gc->second; }
					if (gb)  { builtinIds.insert(tgt); }
					if (gpp) { perPrimitiveIds.insert(tgt); }
					if (gpv) { perVertexIds.insert(tgt); }
				}
			} else if (op == kOpGroupMemberDecorate && wc >= 2) {
				uint32_t grp = spirv[w+1];
				if (locOf.count(grp) || builtinIds.count(grp)) {
					for (uint32_t oi = 2; oi + 1 < wc; oi += 2) {
						structHasMemberLocOrBuiltin.insert(spirv[w + oi]);
					}
				}
			} else if (op == kOpDecorationGroup) {
				// Group IDs are tracked via locOf/compOf/builtinIds when OpDecorate targets them.
			} else if (op == kOpTypeFloat && wc >= 3) {
				scalarTypeIds.insert(spirv[w+1]);
				if (spirv[w+2] == 32) {
					scalarBase[spirv[w+1]] = 1;
				} else if (spirv[w+2] == 64) {
					wide64ScalarIds.insert(spirv[w+1]);
				}
			} else if (op == kOpTypeInt && wc >= 4) {
				scalarTypeIds.insert(spirv[w+1]);
				if (spirv[w+2] == 32) {
					scalarBase[spirv[w+1]] = spirv[w+3] ? 2 : 3;
					int32TypeIds.insert(spirv[w+1]);
				} else if (spirv[w+2] == 64) {
					scalarBase[spirv[w+1]] = spirv[w+3] ? 4 : 5;
					wide64ScalarIds.insert(spirv[w+1]);
				}
			} else if (op == kOpTypeVector && wc >= 4) {
				vecOf[spirv[w+1]] = { spirv[w+2], spirv[w+3] };
			} else if (op == kOpTypeMatrix && wc >= 4) {
				matOf[spirv[w+1]] = { spirv[w+2], spirv[w+3] };
			} else if (op == kOpTypeArray && wc >= 4) {
				arrOf[spirv[w+1]] = { spirv[w+2], spirv[w+3] };
			} else if (op == kOpTypeStruct && wc >= 2) {
				std::vector<uint32_t> mbrs;
				mbrs.reserve(wc - 2);
				for (uint32_t k = 2; k < wc; ++k) { mbrs.push_back(spirv[w+k]); }
				structOf[spirv[w+1]] = std::move(mbrs);
			} else if (op == kOpTypePointer && wc >= 4) {
				ptrOf[spirv[w+1]] = { spirv[w+2], spirv[w+3] };
			} else if (op == kOpConstant && wc >= 4 && int32TypeIds.count(spirv[w+1])) {
				constU32[spirv[w+2]] = spirv[w+3];
			} else if (op >= 48u && op <= 52u && wc >= 3) {
				// OpSpecConstantTrue(48) .. OpSpecConstantOp(52): Result <id> is word 2.
				specConstIds.insert(spirv[w+2]);
			} else if (op == kOpVariable && wc >= 4 && spirv[w+3] == kSCInput) {
				uint32_t varId = spirv[w+2];
				// Scope strictly to Fragment OpEntryPoint interface variables so multi-EP
				// SPIR-V 1.4+ modules (e.g. Vertex + Fragment) never rewrite another EP's inputs.
				if (fragEPCount > 0 && !fragEPInterfaceIds.count(varId)) {
					w += wc;
					continue;
				}
				RawFragInput in;
				in.varId = varId;
				in.isPerVertex = perVertexIds.count(in.varId) != 0;
				in.isPerPrimitive = perPrimitiveIds.count(in.varId) != 0;
				auto pi = ptrOf.find(spirv[w+1]);
				uint32_t pointee = (pi != ptrOf.end()) ? pi->second.second : 0;
				if (in.isPerVertex) {
					auto ai = arrOf.find(pointee);
					if (ai != arrOf.end()) { pointee = ai->second.first; }
				}
				auto si = scalarBase.find(pointee);
				if (si != scalarBase.end()) {
					in.baseType = si->second;
					in.vecWidth = 1;
				} else {
					auto vi = vecOf.find(pointee);
					if (vi != vecOf.end()) {
						in.vecWidth = vi->second.second;
						auto ci = scalarBase.find(vi->second.first);
						if (ci != scalarBase.end()) { in.baseType = ci->second; }
					} else {
						uint32_t span = 0;
						if (pointee && computeLocSpan(pointee, 0, span)) {
							in.arrayLocSpan = span;
							in.locSpanKnown = true;
						}
					}
				}
				auto li = locOf.find(in.varId);
				if (li != locOf.end()) { in.hasLocation = true; in.location = li->second; }
				auto ki = compOf.find(in.varId);
				if (ki != compOf.end()) { in.component = ki->second; }
				in.isBuiltin = builtinIds.count(in.varId) != 0;
				inputs.push_back(in);
			} else if (op == kOpFunction) {
				break;   // all annotations/types/module-scope variables precede function bodies
			}
			w += wc;
		}
	}

	// If prevOutsComplete is true and an Input OpTypeArray length directly
	// referenced a spec constant (never triggered by unrelated function constants or Block inputs),
	// freeze IO-size spec constants on a local copy and re-scan once.
	if (prevOutsComplete && fixedSpecConstants != nullptr && hasSpecSizedInputArray) {
		std::vector<uint32_t> frozen = spirv;
		std::string scErr;
		bool modified = false;
		if (!freezeSpecConstantsForTransform(frozen, *fixedSpecConstants, /*freezeAllDefaults=*/false, scErr, &modified)) {
			return fail("spec-const freeze failed: " + scErr);
		}
		if (modified) {
			return harmonizeFragmentInputInterface(frozen, outSpirv, prevOuts, prevOutsComplete, errorMsg, nullptr);
		}
	}

	// Per-location 32-bit component-range overlap helper ( item 3 & ).
	auto findOverlapping = [&](uint32_t loc, uint32_t compStart, uint32_t compWidth) {
		std::vector<const FragInputPrevOutput*> res;
		const uint32_t compEnd = compStart + std::max(compWidth, 1u);
		for (const auto& po : prevOuts) {
			if (po.location != loc) { continue; }
			const uint32_t poEnd = po.component + std::max(po.vecWidth, 1u);
			if (compStart < poEnd && po.component < compEnd) {
				res.push_back(&po);
			}
		}
		return res;
	};
	auto checkRateMatch = [&](const RawFragInput& in, const std::vector<const FragInputPrevOutput*>& ov) -> bool {
		for (const auto* po : ov) {
			if (in.isPerPrimitive != po->perPrimitive || (in.isPerVertex && po->perPrimitive)) {
				return false;
			}
		}
		return true;
	};

	enum class ActionKind : uint8_t { ZeroFill, Retype32, Narrow64To2 };
	struct Action { uint32_t varId; ActionKind kind; uint32_t targetBase; uint32_t location; bool isPerPrimitive; };
	struct CrossSplitLoc {
		uint32_t location = 0;
		bool isPerPrimitive = false;
		std::vector<RawFragInput> fragInputs;
		std::vector<FragInputPrevOutput> prodOutputs;
	};
	std::vector<Action> actions;
	std::unordered_set<uint32_t> crossSplitLocations;

	// First pass: enforce VUID-RuntimeSpirv-OpEntryPoint-08743 rate matching across all inputs
	// and identify any locations needing cross-split component partitioning.
	for (const auto& in : inputs) {
		if (in.isBuiltin || !in.hasLocation) { continue; }
		const bool is64 = (in.baseType == 4 || in.baseType == 5);
		if (is64) {
			const uint32_t w0 = (in.vecWidth == 1) ? 2u : 4u;
			auto ov0 = findOverlapping(in.location, in.component, w0);
			if (!checkRateMatch(in, ov0)) {
				return fail("per-primitive/per-vertex rate mismatch at location " + std::to_string(in.location));
			}
			if (in.vecWidth >= 3) {
				auto ov1 = findOverlapping(in.location + 1, 0u, (in.vecWidth - 2u) * 2u);
				if (!checkRateMatch(in, ov1)) {
					return fail("per-primitive/per-vertex rate mismatch at location " + std::to_string(in.location + 1));
				}
			}
		} else if (in.vecWidth >= 1) {
			auto ov = findOverlapping(in.location, in.component, in.vecWidth);
			if (!checkRateMatch(in, ov)) {
				return fail("per-primitive/per-vertex rate mismatch at location " + std::to_string(in.location));
			}
			if (in.baseType >= 1 && in.baseType <= 3 && !ov.empty()) {
				const bool exactStart = (ov.size() == 1 && ov[0]->component == in.component &&
										 ov[0]->baseType >= 1 && ov[0]->baseType <= 3);
				if (!exactStart) {
					crossSplitLocations.insert(in.location);
				}
			}
		} else {
			for (uint32_t off = 0; off < in.arrayLocSpan; ++off) {
				auto ov = findOverlapping(in.location + off, 0u, 4u);
				if (!checkRateMatch(in, ov)) {
					return fail("per-primitive/per-vertex rate mismatch at location " + std::to_string(in.location + off));
				}
			}
		}
	}

	// Build validated CrossSplitLoc plans; any location that fails safety preconditions stays untouched.
	std::vector<CrossSplitLoc> crossSplits;
	std::unordered_set<uint32_t> handledCrossSplitLocs;
	for (uint32_t loc : crossSplitLocations) {
		CrossSplitLoc plan;
		plan.location = loc;
		bool ok = true;
		bool sawPerPrim = false, sawPerVert = false;
		for (const auto& in : inputs) {
			if (in.isBuiltin || !in.hasLocation || in.location != loc) { continue; }
			if (in.isPerVertex || in.baseType < 1 || in.baseType > 3 || in.vecWidth < 1 || in.vecWidth > 4) {
				ok = false; break;
			}
			if (in.isPerPrimitive) { sawPerPrim = true; } else { sawPerVert = true; }
			plan.fragInputs.push_back(in);
		}
		if (!ok || plan.fragInputs.empty() || (sawPerPrim && sawPerVert)) { continue; }
		plan.isPerPrimitive = sawPerPrim;
		uint32_t usedProdMask = 0;
		for (const auto& po : prevOuts) {
			if (po.location != loc) { continue; }
			if (po.perPrimitive != plan.isPerPrimitive ||
				po.baseType < 1 || po.baseType > 3 || po.vecWidth < 1 || po.component + po.vecWidth > 4) {
				ok = false; break;
			}
			uint32_t mask = ((1u << po.vecWidth) - 1u) << po.component;
			if (usedProdMask & mask) { ok = false; break; }
			usedProdMask |= mask;
			plan.prodOutputs.push_back(po);
		}
		if (!ok || plan.prodOutputs.empty()) { continue; }
		handledCrossSplitLocs.insert(loc);
		crossSplits.push_back(std::move(plan));
	}

	// Collect per-variable actions for all non-cross-split locations.
	for (const auto& in : inputs) {
		if (in.isBuiltin || !in.hasLocation) { continue; }
		if (crossSplitLocations.count(in.location)) { continue; }
		const bool is64 = (in.baseType == 4 || in.baseType == 5);
		if (is64) {
			const uint32_t w0 = (in.vecWidth == 1) ? 2u : 4u;
			auto ov0 = findOverlapping(in.location, in.component, w0);
			std::vector<const FragInputPrevOutput*> ov1;
			if (in.vecWidth >= 3) {
				ov1 = findOverlapping(in.location + 1, 0u, (in.vecWidth - 2u) * 2u);
			}
			if (ov0.empty() && ov1.empty()) {
				if (prevOutsComplete) {
					actions.push_back({ in.varId, ActionKind::ZeroFill, 0, in.location, in.isPerPrimitive });
				}
			} else if (in.vecWidth >= 3 && !ov0.empty() && ov1.empty() && prevOutsComplete && !in.isPerVertex) {
				if (ov0.size() == 1 && ov0[0]->component == 0 && (ov0[0]->baseType == 4 || ov0[0]->baseType == 5)) {
					actions.push_back({ in.varId, ActionKind::Narrow64To2, in.baseType, in.location, in.isPerPrimitive });
				}
			}
			// Matching 64-bit slots (including i64 <-> u64 and widened uint4 -> uint2) are handled
			// natively by CompilerMSL's with_i64 uint2/uint4 unpacker.
		} else if (in.vecWidth >= 1) {
			auto ov = findOverlapping(in.location, in.component, in.vecWidth);
			if (ov.empty()) {
				if (prevOutsComplete) {
					actions.push_back({ in.varId, ActionKind::ZeroFill, 0, in.location, in.isPerPrimitive });
				}
			} else if (ov.size() == 1 && ov[0]->component == in.component &&
					   in.baseType >= 1 && in.baseType <= 3 &&
					   ov[0]->baseType >= 1 && ov[0]->baseType <= 3 &&
					   in.baseType != ov[0]->baseType) {
				actions.push_back({ in.varId, ActionKind::Retype32, ov[0]->baseType, in.location, in.isPerPrimitive });
			}
		} else if (prevOutsComplete && in.locSpanKnown && in.arrayLocSpan > 0) {
			bool anyOverlap = false;
			for (uint32_t off = 0; off < in.arrayLocSpan; ++off) {
				if (!findOverlapping(in.location + off, 0u, 4u).empty()) {
					anyOverlap = true; break;
				}
			}
			if (!anyOverlap) {
				actions.push_back({ in.varId, ActionKind::ZeroFill, 0, in.location, in.isPerPrimitive });
			}
		}
	}
	if (actions.empty() && crossSplits.empty()) { return HarmonizeFragInResult::Unchanged; }

	// --- parse and rewrite (unified SPV_ENV_VULKAN_1_3) ---
	ParsedModule parsed = buildVulkan13Module(spirv);
	if ( !parsed.ctx ) {
		return fail("failed to parse SPIR-V module" +
					(parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")")));
	}
	IRContext* ctx = parsed.ctx.get();
	expandDecorationGroups(ctx);
	auto* dum = ctx->get_def_use_mgr();
	auto* dm = ctx->get_decoration_mgr();

	// Find-or-create a type instruction placed BEFORE `before` in the global section, so an
	// existing variable never references a later-defined type. Operands are the instruction's
	// literal in-operand words; equal opcode+operands = the same (non-aggregate) type.
	auto findOrCreateTypeBefore = [&](spv::Op op, const std::vector<spvtools::opt::Operand>& ops,
									  Instruction* before) -> uint32_t {
		for (Instruction& t : ctx->module()->types_values()) {
			if (t.opcode() != op || t.NumInOperands() != ops.size()) { continue; }
			bool same = true;
			for (uint32_t i = 0; same && i < t.NumInOperands(); ++i) {
				const auto& a = t.GetInOperand(i).words;
				const auto& b = ops[i].words;
				if (a.size() != b.size()) { same = false; break; }
				for (size_t k = 0; k < a.size(); ++k) { if (a[k] != b[k]) { same = false; break; } }
			}
			if (same) { return t.result_id(); }
		}
		uint32_t id = ctx->TakeNextId();
		Instruction::OperandList opl;
		for (const auto& o : ops) { opl.push_back(o); }
		auto inst = std::make_unique<Instruction>(ctx, op, 0, id, std::move(opl));
		Instruction* raw = inst.get();
		before->InsertBefore(std::move(inst));
		dum->AnalyzeInstDefUse(raw);
		return id;
	};
	auto litOp = [](uint32_t v) { return spvtools::opt::Operand(SPV_OPERAND_TYPE_LITERAL_INTEGER, {v}); };
	auto idOp2 = [](uint32_t v) { return spvtools::opt::Operand(SPV_OPERAND_TYPE_ID, {v}); };
	auto scalarTypeFor = [&](uint32_t base, Instruction* before) -> uint32_t {
		if (base == 1) { return findOrCreateTypeBefore(spv::Op::OpTypeFloat, {litOp(32)}, before); }
		if (base == 4 || base == 5) {
			return findOrCreateTypeBefore(spv::Op::OpTypeInt, {litOp(64), litOp(base == 4 ? 1u : 0u)}, before);
		}
		return findOrCreateTypeBefore(spv::Op::OpTypeInt, {litOp(32), litOp(base == 2 ? 1u : 0u)}, before);
	};
	auto vecOrScalarTypeFor = [&](uint32_t base, uint32_t width, Instruction* before) -> uint32_t {
		uint32_t sc = scalarTypeFor(base, before);
		if (width <= 1) { return sc; }
		return findOrCreateTypeBefore(spv::Op::OpTypeVector, {idOp2(sc), litOp(width)}, before);
	};
	// Same shape as `oldTypeId` (scalar, vector, or array of them) with the scalar base swapped to `base`.
	std::function<uint32_t(uint32_t, uint32_t, Instruction*)> retypedShapeFor =
		[&](uint32_t oldTypeId, uint32_t base, Instruction* before) -> uint32_t {
		Instruction* oldT = dum->GetDef(oldTypeId);
		if (!oldT) { return 0; }
		if (oldT->opcode() == spv::Op::OpTypeArray) {
			uint32_t inner = retypedShapeFor(oldT->GetSingleWordInOperand(0), base, before);
			if (!inner) { return 0; }
			return findOrCreateTypeBefore(spv::Op::OpTypeArray,
										  {idOp2(inner), idOp2(oldT->GetSingleWordInOperand(1))}, before);
		}
		if (oldT->opcode() == spv::Op::OpTypeVector) {
			uint32_t sc = scalarTypeFor(base, before);
			return findOrCreateTypeBefore(spv::Op::OpTypeVector,
										  {idOp2(sc), litOp(oldT->GetSingleWordInOperand(1))}, before);
		}
		return scalarTypeFor(base, before);
	};

	// Locate unique Fragment entry point + first non-OpVariable instruction for prologue stores
	// (used by Narrow64To2 and CrossSplitLoc).
	Instruction* fragEPInst = nullptr;
	Instruction* fragEntryInsertBefore = nullptr;
	{
		uint32_t fragEPCount = 0;
		uint32_t fragFnId = 0;
		for (Instruction& ep : ctx->module()->entry_points()) {
			if (ep.GetSingleWordInOperand(0) == (uint32_t)spv::ExecutionModel::Fragment) {
				fragEPCount++;
				fragEPInst = &ep;
				fragFnId = ep.GetSingleWordInOperand(1);
			}
		}
		if (fragEPCount == 1 && fragFnId) {
			for (auto& fn : *ctx->module()) {
				if (fn.result_id() != fragFnId) { continue; }
				if (fn.begin() != fn.end()) {
					auto& entryBlk = *fn.begin();
					auto it = entryBlk.begin();
					while (it != entryBlk.end() && it->opcode() == spv::Op::OpVariable) { ++it; }
					if (it != entryBlk.end()) { fragEntryInsertBefore = &(*it); }
				}
				break;
			}
		} else {
			fragEPInst = nullptr;
		}
	}

	auto demoteInputVarToPrivate = [&](Instruction* var, uint32_t pointeeId,
									   const std::vector<Instruction*>& chains,
									   bool addNullInit) -> bool {
		uint32_t privPtr = findOrCreateTypeBefore(
			spv::Op::OpTypePointer,
			{litOp((uint32_t)spv::StorageClass::Private), idOp2(pointeeId)}, var);
		var->SetResultType(privPtr);
		var->SetInOperand(0, {(uint32_t)spv::StorageClass::Private});
		if (addNullInit) {
			uint32_t nullId = ctx->TakeNextId();
			auto nullInst = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, pointeeId,
															  nullId, Instruction::OperandList{});
			Instruction* rawNull = nullInst.get();
			var->InsertBefore(std::move(nullInst));
			dum->AnalyzeInstDefUse(rawNull);
			var->AddOperand(idOp2(nullId));
		}
		dm->RemoveDecorationsFrom(var->result_id());
		for (Instruction* ch : chains) {
			Instruction* chPtr = dum->GetDef(ch->type_id());
			if (!chPtr) { return false; }
			uint32_t chPointee = chPtr->GetSingleWordInOperand(1);
			uint32_t chPriv = findOrCreateTypeBefore(
				spv::Op::OpTypePointer,
				{litOp((uint32_t)spv::StorageClass::Private), idOp2(chPointee)}, var);
			ch->SetResultType(chPriv);
		}
		// SPIR-V < 1.4 lists only Input/Output variables on OpEntryPoint; a Private variable
		// must leave the interface there (>= 1.4 lists every module-scope global and keeps it).
		if (ctx->module()->version() < 0x00010400) {
			for (Instruction& ep : ctx->module()->entry_points()) {
				for (uint32_t i = ep.NumInOperands(); i-- > 3; ) {
					if (ep.GetInOperand(i).words.size() == 1 &&
						ep.GetSingleWordInOperand(i) == var->result_id()) { ep.RemoveInOperand(i); }
				}
			}
		}
		return true;
	};

	uint32_t rewrites = 0;
	for (const Action& act : actions) {
		Instruction* var = dum->GetDef(act.varId);
		if (!var || var->opcode() != spv::Op::OpVariable) { continue; }
		uint32_t oldPtrId = var->type_id();
		Instruction* oldPtr = dum->GetDef(oldPtrId);
		if (!oldPtr) { return fail("missing type def in DefUseManager"); }
		uint32_t pointeeId = oldPtr->GetSingleWordInOperand(1);

		// Move the variable to the END of the global section first: findOrCreateTypeBefore may
		// REUSE a type defined anywhere in the section (e.g. a v2float that originally appeared
		// after this variable), and a variable may legally sit after every type — the reverse
		// reference is what is invalid. Module-scope variables are never referenced by types or
		// constants, so the move is always safe.
		var->RemoveFromList();
		ctx->module()->AddGlobalValue(std::unique_ptr<Instruction>(var));

		// Collect body users up front (mutation invalidates use lists). Bail on any use shape the
		// rewrite does not model — the pipeline then fails at the Metal compile exactly as today.
		std::vector<Instruction*> loads, chains;
		bool unsupportedUse = false;
		dum->ForEachUser(var, [&](Instruction* u) {
			switch (u->opcode()) {
				case spv::Op::OpLoad: loads.push_back(u); break;
				case spv::Op::OpAccessChain:
				case spv::Op::OpInBoundsAccessChain: chains.push_back(u); break;
				case spv::Op::OpEntryPoint: case spv::Op::OpName: case spv::Op::OpDecorate: break;
				default: unsupportedUse = true; break;
			}
		});
		std::vector<std::pair<Instruction*, Instruction*>> chainLoads;   // (chain, load)
		for (size_t ci = 0; ci < chains.size(); ++ci) {
			Instruction* ch = chains[ci];
			dum->ForEachUser(ch, [&](Instruction* u) {
				if (u->opcode() == spv::Op::OpLoad) { chainLoads.emplace_back(ch, u); }
				else if (u->opcode() == spv::Op::OpAccessChain ||
						 u->opcode() == spv::Op::OpInBoundsAccessChain) { chains.push_back(u); }
				else if (u->opcode() != spv::Op::OpName &&
						 u->opcode() != spv::Op::OpDecorate) { unsupportedUse = true; }
			});
		}
		if (unsupportedUse) { continue; }
		Instruction* pointeeDef = dum->GetDef(pointeeId);
		if (!pointeeDef) { return fail("missing type def in DefUseManager"); }
		if (act.kind == ActionKind::Retype32 && !loads.empty() &&
			pointeeDef->opcode() == spv::Op::OpTypeArray) {
			continue;
		}

		if (act.kind == ActionKind::ZeroFill) {
			if (!demoteInputVarToPrivate(var, pointeeId, chains, /*addNullInit=*/true)) {
				return fail("missing type def in DefUseManager");
			}
		} else if (act.kind == ActionKind::Narrow64To2) {
			if (!fragEPInst || !fragEntryInsertBefore ||
				pointeeDef->opcode() != spv::Op::OpTypeVector) { continue; }
			const uint32_t origWidth = pointeeDef->GetSingleWordInOperand(1);
			if (origWidth < 3 || origWidth > 4) { continue; }
			const uint32_t sc64Type = pointeeDef->GetSingleWordInOperand(0);
			const uint32_t v2Type = findOrCreateTypeBefore(
				spv::Op::OpTypeVector, {idOp2(sc64Type), litOp(2u)}, var);
			const uint32_t inPtrType = findOrCreateTypeBefore(
				spv::Op::OpTypePointer, {litOp((uint32_t)spv::StorageClass::Input), idOp2(v2Type)}, var);
			uint32_t zero64Id = ctx->TakeNextId();
			{
				auto zInst = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, sc64Type,
														   zero64Id, Instruction::OperandList{});
				Instruction* rawZ = zInst.get();
				var->InsertBefore(std::move(zInst));
				dum->AnalyzeInstDefUse(rawZ);
			}
			uint32_t newInId = ctx->TakeNextId();
			{
				auto newIn = std::make_unique<Instruction>(ctx, spv::Op::OpVariable, inPtrType, newInId,
														   Instruction::OperandList{litOp((uint32_t)spv::StorageClass::Input)});
				Instruction* rawIn = newIn.get();
				ctx->module()->AddGlobalValue(std::move(newIn));
				dum->AnalyzeInstDefUse(rawIn);
			}
			dm->AddDecorationVal(newInId, (uint32_t)spv::Decoration::Location, act.location);
			dm->AddDecoration(newInId, (uint32_t)spv::Decoration::Flat);
			if (act.isPerPrimitive) { dm->AddDecoration(newInId, kDecPerPrimitiveEXT); }
			fragEPInst->AddOperand(idOp2(newInId));

			if (!demoteInputVarToPrivate(var, pointeeId, chains, /*addNullInit=*/false)) {
				return fail("missing type def in DefUseManager");
			}

			// Prologue: load newIn (v2), extract .x/.y, construct v3/v4 with zero .z/.zw, store into Private var.
			uint32_t ldId = ctx->TakeNextId();
			fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
				ctx, spv::Op::OpLoad, v2Type, ldId, Instruction::OperandList{idOp2(newInId)}));
			uint32_t c0Id = ctx->TakeNextId();
			fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
				ctx, spv::Op::OpCompositeExtract, sc64Type, c0Id, Instruction::OperandList{idOp2(ldId), litOp(0u)}));
			uint32_t c1Id = ctx->TakeNextId();
			fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
				ctx, spv::Op::OpCompositeExtract, sc64Type, c1Id, Instruction::OperandList{idOp2(ldId), litOp(1u)}));
			Instruction::OperandList ccOps{idOp2(c0Id), idOp2(c1Id), idOp2(zero64Id)};
			if (origWidth == 4) { ccOps.push_back(idOp2(zero64Id)); }
			uint32_t ccId = ctx->TakeNextId();
			fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
				ctx, spv::Op::OpCompositeConstruct, pointeeId, ccId, std::move(ccOps)));
			fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
				ctx, spv::Op::OpStore, 0, 0, Instruction::OperandList{idOp2(act.varId), idOp2(ccId)}));
		} else {
			// Redeclare with the previous stage's scalar base type; bitcast every load back to
			// the type the shader body expects. The fresh-id trick keeps every existing consumer
			// untouched: the load takes a new id and the bitcast reuses the load's original id.
			uint32_t newPointee = retypedShapeFor(pointeeId, act.targetBase, var);
			if (!newPointee) { return fail("missing type def in DefUseManager"); }
			uint32_t newPtr = findOrCreateTypeBefore(
				spv::Op::OpTypePointer,
				{litOp((uint32_t)spv::StorageClass::Input), idOp2(newPointee)}, var);
			var->SetResultType(newPtr);
			for (Instruction* ld : loads) {
				uint32_t freshId = ctx->TakeNextId();
				uint32_t origId = ld->result_id();
				uint32_t origType = ld->type_id();
				ld->SetResultId(freshId);
				ld->SetResultType(newPointee);
				auto* bc = new Instruction(ctx, spv::Op::OpBitcast, origType, origId,
										   Instruction::OperandList{idOp2(freshId)});
				bc->InsertAfter(ld);   // node API: inserts *bc* after *ld*; the list takes ownership
			}
			for (Instruction* ch : chains) {
				Instruction* chPtr = dum->GetDef(ch->type_id());
				if (!chPtr) { return fail("missing type def in DefUseManager"); }
				uint32_t chPointee = chPtr->GetSingleWordInOperand(1);
				uint32_t chNewPointee = retypedShapeFor(chPointee, act.targetBase, var);
				if (!chNewPointee) { return fail("missing type def in DefUseManager"); }
				uint32_t chNewPtr = findOrCreateTypeBefore(
					spv::Op::OpTypePointer,
					{litOp((uint32_t)spv::StorageClass::Input), idOp2(chNewPointee)}, var);
				ch->SetResultType(chNewPtr);
			}
			for (auto& cl : chainLoads) {
				Instruction* ld = cl.second;
				Instruction* chPtr = dum->GetDef(cl.first->type_id());
				if (!chPtr) { return fail("missing type def in DefUseManager"); }
				uint32_t chPointee = chPtr->GetSingleWordInOperand(1);
				uint32_t freshId = ctx->TakeNextId();
				uint32_t origId = ld->result_id();
				uint32_t origType = ld->type_id();
				ld->SetResultId(freshId);
				ld->SetResultType(chPointee);
				auto* bc = new Instruction(ctx, spv::Op::OpBitcast, origType, origId,
										   Instruction::OperandList{idOp2(freshId)});
				bc->InsertAfter(ld);   // node API: inserts *bc* after *ld*
			}
			// Metal requires integer interpolants to be flat; the retype preserves raw bits, so
			// flat is also the only interpolation that keeps the value meaningful. PerVertexKHR
			// inputs already bypass interpolation via vertex_value<T>.
			if (act.targetBase != 1 &&
				!dm->HasDecoration(act.varId, (uint32_t)spv::Decoration::Flat) &&
				!dm->HasDecoration(act.varId, kDecPerVertexKHR)) {
				dm->AddDecoration(act.varId, (uint32_t)spv::Decoration::Flat);
			}
		}
		rewrites++;
	}

	// Cross-split component re-partitioning ( item 3 & ):
	// Replaces mismatched (Location, Component) partitions at Location L with one fresh
	// StorageClassInput per producer output and initializes the demoted Private Fragment vars
	// in the Fragment entry block prologue.
	if (fragEPInst && fragEntryInsertBefore) {
		for (const CrossSplitLoc& plan : crossSplits) {
			// Verify every consumer variable at Location L has supported uses.
			std::vector<Instruction*> vars;
			std::vector<uint32_t> pointeeIds;
			std::vector<std::vector<Instruction*>> allChains;
			bool planOk = true;
			bool anyFlat = false, anyNoPersp = false, anyCentroid = false, anySample = false;
			for (const auto& fin : plan.fragInputs) {
				Instruction* var = dum->GetDef(fin.varId);
				if (!var || var->opcode() != spv::Op::OpVariable) { planOk = false; break; }
				Instruction* oldPtr = dum->GetDef(var->type_id());
				if (!oldPtr) { planOk = false; break; }
				uint32_t ptId = oldPtr->GetSingleWordInOperand(1);
				std::vector<Instruction*> chains;
				bool unsup = false;
				dum->ForEachUser(var, [&](Instruction* u) {
					switch (u->opcode()) {
						case spv::Op::OpLoad: break;
						case spv::Op::OpAccessChain:
						case spv::Op::OpInBoundsAccessChain: chains.push_back(u); break;
						case spv::Op::OpEntryPoint: case spv::Op::OpName: case spv::Op::OpDecorate: break;
						default: unsup = true; break;
					}
				});
				for (size_t ci = 0; ci < chains.size(); ++ci) {
					Instruction* ch = chains[ci];
					dum->ForEachUser(ch, [&](Instruction* u) {
						if (u->opcode() == spv::Op::OpLoad) {}
						else if (u->opcode() == spv::Op::OpAccessChain ||
								 u->opcode() == spv::Op::OpInBoundsAccessChain) { chains.push_back(u); }
						else if (u->opcode() != spv::Op::OpName &&
								 u->opcode() != spv::Op::OpDecorate) { unsup = true; }
					});
				}
				if (unsup) { planOk = false; break; }
				if (dm->HasDecoration(fin.varId, (uint32_t)spv::Decoration::Flat)) { anyFlat = true; }
				if (dm->HasDecoration(fin.varId, (uint32_t)spv::Decoration::NoPerspective)) { anyNoPersp = true; }
				if (dm->HasDecoration(fin.varId, (uint32_t)spv::Decoration::Centroid)) { anyCentroid = true; }
				if (dm->HasDecoration(fin.varId, (uint32_t)spv::Decoration::Sample)) { anySample = true; }
				vars.push_back(var);
				pointeeIds.push_back(ptId);
				allChains.push_back(std::move(chains));
			}
			if (!planOk || vars.empty()) { continue; }

			// Anchor for inserting any new types/constants before global variables.
			Instruction* anchorVar = vars[0];
			for (Instruction* var : vars) {
				var->RemoveFromList();
				ctx->module()->AddGlobalValue(std::unique_ptr<Instruction>(var));
			}
			anchorVar = vars[0];

			// Create one StorageClassInput per producer output at Location L and load it in prologue.
			struct LoadedProd {
				FragInputPrevOutput po;
				uint32_t loadedValId = 0;
				uint32_t scalarTypeId = 0;
			};
			std::vector<LoadedProd> loadedProds;
			loadedProds.reserve(plan.prodOutputs.size());
			for (const auto& po : plan.prodOutputs) {
				uint32_t prodTypeId = vecOrScalarTypeFor(po.baseType, po.vecWidth, anchorVar);
				uint32_t prodScalarId = scalarTypeFor(po.baseType, anchorVar);
				uint32_t prodPtrType = findOrCreateTypeBefore(
					spv::Op::OpTypePointer, {litOp((uint32_t)spv::StorageClass::Input), idOp2(prodTypeId)}, anchorVar);
				uint32_t newInId = ctx->TakeNextId();
				{
					auto newIn = std::make_unique<Instruction>(ctx, spv::Op::OpVariable, prodPtrType, newInId,
															   Instruction::OperandList{litOp((uint32_t)spv::StorageClass::Input)});
					Instruction* rawIn = newIn.get();
					ctx->module()->AddGlobalValue(std::move(newIn));
					dum->AnalyzeInstDefUse(rawIn);
				}
				dm->AddDecorationVal(newInId, (uint32_t)spv::Decoration::Location, plan.location);
				if (po.component != 0) {
					dm->AddDecorationVal(newInId, (uint32_t)spv::Decoration::Component, po.component);
				}
				if (plan.isPerPrimitive) {
					dm->AddDecoration(newInId, kDecPerPrimitiveEXT);
					dm->AddDecoration(newInId, (uint32_t)spv::Decoration::Flat);
				} else if (po.baseType != 1 || anyFlat) {
					dm->AddDecoration(newInId, (uint32_t)spv::Decoration::Flat);
				} else {
					if (anyNoPersp) { dm->AddDecoration(newInId, (uint32_t)spv::Decoration::NoPerspective); }
					if (anyCentroid) { dm->AddDecoration(newInId, (uint32_t)spv::Decoration::Centroid); }
					if (anySample) { dm->AddDecoration(newInId, (uint32_t)spv::Decoration::Sample); }
				}
				fragEPInst->AddOperand(idOp2(newInId));

				uint32_t ldId = ctx->TakeNextId();
				fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
					ctx, spv::Op::OpLoad, prodTypeId, ldId, Instruction::OperandList{idOp2(newInId)}));
				loadedProds.push_back({ po, ldId, prodScalarId });
			}

			// Demote each original Fragment Input variable to Private and store its assembled slice.
			for (size_t vi = 0; vi < vars.size(); ++vi) {
				const auto& fin = plan.fragInputs[vi];
				if (!demoteInputVarToPrivate(vars[vi], pointeeIds[vi], allChains[vi], /*addNullInit=*/false)) {
					return fail("missing type def in DefUseManager");
				}
				uint32_t dstScalarId = scalarTypeFor(fin.baseType, anchorVar);
				uint32_t zeroScalarId = 0;
				auto getZeroScalar = [&]() -> uint32_t {
					if (!zeroScalarId) {
						zeroScalarId = ctx->TakeNextId();
						auto zInst = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, dstScalarId,
																   zeroScalarId, Instruction::OperandList{});
						Instruction* rawZ = zInst.get();
						anchorVar->InsertBefore(std::move(zInst));
						dum->AnalyzeInstDefUse(rawZ);
					}
					return zeroScalarId;
				};

				std::vector<uint32_t> compIds;
				compIds.reserve(fin.vecWidth);
				for (uint32_t c = 0; c < fin.vecWidth; ++c) {
					const uint32_t gComp = fin.component + c;
					uint32_t elemId = 0;
					for (const auto& lp : loadedProds) {
						if (gComp >= lp.po.component && gComp < lp.po.component + lp.po.vecWidth) {
							uint32_t srcElem = lp.loadedValId;
							if (lp.po.vecWidth > 1) {
								srcElem = ctx->TakeNextId();
								fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
									ctx, spv::Op::OpCompositeExtract, lp.scalarTypeId, srcElem,
									Instruction::OperandList{idOp2(lp.loadedValId), litOp(gComp - lp.po.component)}));
							}
							if (lp.po.baseType != fin.baseType) {
								uint32_t bcId = ctx->TakeNextId();
								fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
									ctx, spv::Op::OpBitcast, dstScalarId, bcId, Instruction::OperandList{idOp2(srcElem)}));
								elemId = bcId;
							} else {
								elemId = srcElem;
							}
							break;
						}
					}
					if (!elemId) { elemId = getZeroScalar(); }
					compIds.push_back(elemId);
				}

				uint32_t storeValId = compIds[0];
				if (fin.vecWidth > 1) {
					Instruction::OperandList ccOps;
					for (uint32_t cid : compIds) { ccOps.push_back(idOp2(cid)); }
					storeValId = ctx->TakeNextId();
					fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
						ctx, spv::Op::OpCompositeConstruct, pointeeIds[vi], storeValId, std::move(ccOps)));
				}
				fragEntryInsertBefore->InsertBefore(std::make_unique<Instruction>(
					ctx, spv::Op::OpStore, 0, 0, Instruction::OperandList{idOp2(fin.varId), idOp2(storeValId)}));
			}
			rewrites++;
		}
	}
	if (rewrites == 0) { return HarmonizeFragInResult::Unchanged; }

	std::vector<uint32_t> out;
	ctx->module()->ToBinary(&out, /*skip_nop*/ true);
	outSpirv = std::move(out);
	return HarmonizeFragInResult::Rewritten;
}

HarmonizeFragInResult harmonizeFragmentInputInterface(std::vector<uint32_t>& spirv,
													  const std::vector<FragInputPrevOutput>& prevOuts,
													  bool prevOutsComplete,
													  std::string& errorMsg) {
	return harmonizeFragmentInputInterface(spirv, spirv, prevOuts, prevOutsComplete, errorMsg);
}

}  // namespace mvk
