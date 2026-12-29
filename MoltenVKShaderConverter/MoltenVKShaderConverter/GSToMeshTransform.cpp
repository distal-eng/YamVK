/*
 * GSToMeshTransform.cpp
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
 * GSToMeshTransform.cpp
 *
 * Geometry-shader emulation: GS -> VK_EXT_mesh_shader lowering, binary -> binary, on
 * SPIRV-Tools opt::IRContext. See GSToMeshTransform.h for the transform contract.
 *
 * Slice status:
 *   1. Skeleton, class validation, and identity round-trip.
 *   2. Module-level flip (entry/caps/ext/execution modes) and batch factor B.
 *   3. Interface and body rewrite (SSBO input, mesh output arrays, strip->list).
 *
 * The rewrite is additive: the GS body's per-vertex computation is preserved; its inputs are
 * demoted to Private proxies filled from a synthesized input SSBO, its scalar outputs become
 * Private proxies snapshotted into per-vertex mesh output arrays at each OpEmitVertex, and each
 * OpEndPrimitive becomes static strip->list index stores. The result is consumed by the STOCK
 * SPIRV-Cross MeshEXT backend.
 */

#include "GSToMeshTransform.h"
#include "SPIRVTransformIR.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mvk {

using namespace spvir;

namespace {

// Metal mesh threadgroup output caps (verified in the spike: mesh<...,256,256> compiles, 257 errors).
constexpr uint32_t kMaxTGVertices   = 256;
constexpr uint32_t kMaxTGPrimitives = 256;
// Apple threadgroup memory limit is 32 KB; fallback threadgroup-staged MeshEXT paths keep staged
// bytes under kTGByteBudget (24 KB), while direct-mesh shaders (0 B threadgroup staging) use
// Metal's per-threadgroup mesh payload budget kMaxMetalMeshOutputBytes (29 KB).
constexpr uint32_t kTGByteBudget            = 24576;
constexpr uint32_t kMaxMetalMeshOutputBytes = 29696;

/**
 * One scalar/vector LEAF of a per-vertex user varying, and the location SPIRV-Cross assigns it.
 *
 * A varying whose type is an aggregate (a struct, an array, an interface block) is NOT carried
 * as one interface slot: SPIRV-Cross flattens it depth-first into its scalar/vector leaves and
 * gives each leaf its OWN consecutive `[[user(locnN)]]` slot in the capture struct. Dumped from
 * the VS side (`struct { vec2 dummy; vec4 v; }` at location 0):
 *     float2 m_24_m0 [[user(locn0)]];
 *     float4 m_24_m1 [[user(locn1)]];
 * The GS input record must mirror that member for member, so the lowering flattens the same way
 * and the record carries one member per leaf rather than one member per variable.
 */
struct IOLeaf {
	std::vector<int32_t> path;  ///< access-chain indices from the per-vertex array element to the leaf
	uint32_t type = 0;          ///< the leaf's scalar/vector type <id>
	uint32_t location = 0;      ///< the interface location this leaf consumes
	uint32_t component = 0;     ///< Vulkan Component decoration (0..3)
	uint32_t interpMask = 0;    ///< bit 0=Flat, 1=NoPerspective, 2=Centroid, 3=Sample
	uint32_t offset = 0;        ///< byte offset within the element, in the feeder's NESTED MSL layout
};

struct UserIO {
	uint32_t var = 0;       ///< the OpVariable <id>
	uint32_t location = 0;  ///< Location decoration
	uint32_t elemType = 0;  ///< value type (input: array element; output: pointee)
	std::vector<IOLeaf> leaves;  ///< inputs only: elemType flattened to interface leaves (see IOLeaf)
	uint32_t component = 0; ///< Component decoration (outputs; single-leaf scalars/vectors only)
	uint32_t outerLen = 0;  ///< inputs only: declared outer OpTypeArray length (may be < inputVertsPerPrim)
};

/**
 * rewrite the (already module-flipped) GS into a MeshEXT interface + body.
 * Returns false + err on an unexpected shape (defensive; the class was validated earlier).
 *
 * Transform feedback: `varStream` maps output-variable ids to their assigned
 * vertex stream (collected before the Stream decorations were erased; absent = stream 0);
 * `streamEmits[s]` counts the residual non-raster capture markers per stream PER INVOCATION
 * (points-only class, so records == emits).
 */
bool rewriteInterfaceAndBody(IRContext* ctx, Module* module, Instruction* entry,
							 GSToMeshConfig& cfg, std::string& err,
							 const std::unordered_map<uint32_t, uint32_t>& varStream,
							 const std::unordered_map<uint64_t, uint32_t>& memberStream,
							 const uint32_t (&streamEmits)[4]) {
	auto* dum = ctx->get_def_use_mgr();
	auto* tm  = ctx->get_type_mgr();
	auto* cm  = ctx->get_constant_mgr();
	uint32_t entryFn = entry->GetSingleWordInOperand(1);

	const uint32_t maxV = cfg.maxVertices;
	const uint32_t maxP = cfg.maxPrimitives;
	const uint32_t B    = cfg.batchSize;
	// 1 mesh thread executes 1 (inputPrim, invocation) pair, and dynamic-emit uses
	// guarded stores + epilogue tail-cull (scratchless), so per-thread output counts are exact
	// (maxV, maxP) with neither an N* multiplier nor a +1 scratch slot.
	const bool     dyn        = cfg.dynamicEmit;
	const uint32_t N          = cfg.invocations ? cfg.invocations : 1;
	const uint32_t perThreadV = maxV;
	const uint32_t perThreadP = maxP;

	// --- scalar/vector types + constants (get-or-create; dedups against the module) ---
	uint32_t tUint  = tm->GetUIntTypeId();
	uint32_t tInt   = tm->GetSIntTypeId();
	uint32_t tFloat = tm->GetFloatTypeId();
	uint32_t tBool  = tm->GetBoolTypeId();
	auto vecT = [&](uint32_t comp, uint32_t n) {
		spvtools::opt::analysis::Vector v(tm->GetType(comp), n);
		return tm->GetTypeInstruction(&v);
	};
	uint32_t tV3uint  = vecT(tUint, 3);
	uint32_t tV4float = vecT(tFloat, 4);

	auto uintC = [&](uint32_t v) { return cm->GetUIntConstId(v); };
	auto intC  = [&](int32_t v)  { return cm->GetSIntConstId(v); };
	const uint32_t halfF = cfg.fixupClipSpace ? cm->GetFloatConstId(0.5f) : 0;  // only materialized if used

	auto newId = [&]() { return ctx->TakeNextId(); };
	auto addType = [&](spv::Op op, Instruction::OperandList ops) -> uint32_t {
		uint32_t id = newId();
		auto inst = std::make_unique<Instruction>(ctx, op, 0, id, std::move(ops));
		Instruction* raw = inst.get();
		module->AddType(std::move(inst));
		dum->AnalyzeInstDefUse(raw);
		return id;
	};
	// Pointer types: dedup manually (duplicate non-aggregate types are illegal).
	auto ptrT = [&](uint32_t pointee, spv::StorageClass sc) -> uint32_t {
		for (Instruction& t : module->types_values()) {
			if (t.opcode() == spv::Op::OpTypePointer &&
				static_cast<spv::StorageClass>(t.GetSingleWordInOperand(0)) == sc &&
				t.GetSingleWordInOperand(1) == pointee) {
				return t.result_id();
			}
		}
		return addType(spv::Op::OpTypePointer,
					   {Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)}), idOp(pointee)});
	};
	auto addVar = [&](uint32_t ptrType, spv::StorageClass sc, uint32_t init = 0) -> uint32_t {
		uint32_t id = newId();
		Instruction::OperandList ops{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)})};
		if (init) { ops.push_back(idOp(init)); }
		auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpVariable, ptrType, id, std::move(ops));
		Instruction* raw = inst.get();
		module->AddGlobalValue(std::move(inst));
		dum->AnalyzeInstDefUse(raw);
		return id;
	};
	auto decorate = [&](uint32_t target, spv::Decoration dec, std::vector<uint32_t> vals) {
		Instruction::OperandList ops{idOp(target), Operand(SPV_OPERAND_TYPE_DECORATION, {static_cast<uint32_t>(dec)})};
		for (uint32_t v : vals) { ops.push_back(litOp(v)); }
		module->AddAnnotationInst(std::make_unique<Instruction>(ctx, spv::Op::OpDecorate, 0, 0, std::move(ops)));
	};
	auto decorateMember = [&](uint32_t target, uint32_t member, spv::Decoration dec, std::vector<uint32_t> vals) {
		Instruction::OperandList ops{idOp(target), litOp(member),
									 Operand(SPV_OPERAND_TYPE_DECORATION, {static_cast<uint32_t>(dec)})};
		for (uint32_t v : vals) { ops.push_back(litOp(v)); }
		module->AddAnnotationInst(std::make_unique<Instruction>(ctx, spv::Op::OpMemberDecorate, 0, 0, std::move(ops)));
	};
	auto ensureCapability = [&](spv::Capability cap) {
		for (Instruction& c : module->capabilities()) {
			if (c.opcode() == spv::Op::OpCapability &&
				static_cast<spv::Capability>(c.GetSingleWordInOperand(0)) == cap) {
				return;
			}
		}
		module->AddCapability(std::make_unique<Instruction>(
			ctx, spv::Op::OpCapability, 0, 0,
			Instruction::OperandList{Operand(SPV_OPERAND_TYPE_CAPABILITY,
											 {static_cast<uint32_t>(cap)})}));
	};
	auto isScalarDouble = [&](uint32_t tid) -> bool {
		Instruction* t = dum->GetDef(tid);
		return t && t->opcode() == spv::Op::OpTypeFloat && t->GetSingleWordInOperand(0) == 64u;
	};
	auto typeHasBlockDeco = [&](uint32_t tid) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == tid &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Block) {
				return true;
			}
		}
		return false;
	};
	auto memberComponent = [&](uint32_t structId, uint32_t member, uint32_t& comp) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == structId &&
				a.GetSingleWordInOperand(1) == member &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::Component) {
				comp = a.GetSingleWordInOperand(3); return true;
			}
		}
		return false;
	};

	// --- annotation queries (decorations are still intact at this point; groups already expanded) ---
	auto structMemberBuiltinIndex = [&](uint32_t structId, spv::BuiltIn targetBi) -> int32_t {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == structId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::BuiltIn &&
				static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(3)) == targetBi) {
				return static_cast<int32_t>(a.GetSingleWordInOperand(1));
			}
		}
		return -1;
	};
	auto structHasPerVertexBuiltin = [&](uint32_t structId) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == structId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::BuiltIn) {
				auto bi = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(3));
				if (bi == spv::BuiltIn::Position || bi == spv::BuiltIn::PointSize ||
					bi == spv::BuiltIn::ClipDistance || bi == spv::BuiltIn::CullDistance) {
					return true;
				}
			}
		}
		return false;
	};
	auto memberBuiltin = [&](uint32_t structId, uint32_t member, spv::BuiltIn& bi) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == structId &&
				a.GetSingleWordInOperand(1) == member &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::BuiltIn) {
				bi = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(3)); return true;
			}
		}
		return false;
	};
	auto varLocation = [&](uint32_t varId, uint32_t& loc) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == varId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Location) {
				loc = a.GetSingleWordInOperand(2); return true;
			}
		}
		return false;
	};
	auto varComponent = [&](uint32_t varId, uint32_t& comp) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == varId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Component) {
				comp = a.GetSingleWordInOperand(2); return true;
			}
		}
		return false;
	};
	auto varBuiltin = [&](uint32_t varId, spv::BuiltIn& bi) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == varId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::BuiltIn) {
				bi = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(2)); return true;
			}
		}
		return false;
	};
	auto memberLocation = [&](uint32_t structId, uint32_t member, uint32_t& loc) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == structId &&
				a.GetSingleWordInOperand(1) == member &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::Location) {
				loc = a.GetSingleWordInOperand(3); return true;
			}
		}
		return false;
	};
	auto structHasMemberLocation = [&](uint32_t structId) -> bool {
		uint32_t ignored = 0;
		Instruction* st = dum->GetDef(structId);
		if ( !st || st->opcode() != spv::Op::OpTypeStruct ) { return false; }
		for (uint32_t m = 0; m < st->NumInOperands(); ++m) {
			if (memberLocation(structId, m, ignored)) { return true; }
		}
		return false;
	};
	constexpr uint32_t kInterpFlat = 1u << 0, kInterpNoPersp = 1u << 1,
					   kInterpCentroid = 1u << 2, kInterpSample = 1u << 3;
	auto varInterpMask = [&](uint32_t varId) -> uint32_t {
		uint32_t mask = 0;
		for (Instruction& a : module->annotations()) {
			if (a.opcode() != spv::Op::OpDecorate || a.GetSingleWordInOperand(0) != varId) { continue; }
			switch (static_cast<spv::Decoration>(a.GetSingleWordInOperand(1))) {
				case spv::Decoration::Flat:          mask |= kInterpFlat; break;
				case spv::Decoration::NoPerspective: mask |= kInterpNoPersp; break;
				case spv::Decoration::Centroid:      mask |= kInterpCentroid; break;
				case spv::Decoration::Sample:        mask |= kInterpSample; break;
				default: break;
			}
		}
		return mask;
	};
	auto memberInterpMask = [&](uint32_t structId, uint32_t member) -> uint32_t {
		uint32_t mask = 0;
		for (Instruction& a : module->annotations()) {
			if (a.opcode() != spv::Op::OpMemberDecorate || a.GetSingleWordInOperand(0) != structId ||
				a.GetSingleWordInOperand(1) != member) { continue; }
			switch (static_cast<spv::Decoration>(a.GetSingleWordInOperand(2))) {
				case spv::Decoration::Flat:          mask |= kInterpFlat; break;
				case spv::Decoration::NoPerspective: mask |= kInterpNoPersp; break;
				case spv::Decoration::Centroid:      mask |= kInterpCentroid; break;
				case spv::Decoration::Sample:        mask |= kInterpSample; break;
				default: break;
			}
		}
		return mask;
	};
	// Literal length of an OpTypeArray (its length operand is an <id> of an integer OpConstant).
	auto arrayLength = [&](Instruction* arrT, uint32_t& len) -> bool {
		Instruction* c = dum->GetDef(arrT->GetSingleWordInOperand(1));
		if ( !c || c->opcode() != spv::Op::OpConstant || c->NumInOperands() != 1 ) { return false; }
		len = c->GetSingleWordInOperand(0);
		return len > 0;
	};
	/**
	 * Flatten a per-vertex varying element type into the interface leaves SPIRV-Cross assigns
	 * consecutive locations to (see IOLeaf): depth-first through structs, arrays, and matrices.
	 * `nextLoc` carries the running location (1 slot for <=32-bit or 64-bit scalar/vec2, 2 slots
	 * for 64-bit int vec3/vec4 per Vulkan §15.1.4); explicit member Location/Component re-base.
	 */
	constexpr uint32_t kMaxFlatDepth = 64u;
	constexpr size_t   kMaxFlatLeaves = 4096u;
	std::function<bool(uint32_t, std::vector<int32_t>&, uint32_t, uint32_t&, uint32_t, uint32_t, std::vector<IOLeaf>&, std::string&, uint32_t)> flattenLeaves =
		[&](uint32_t typeId, std::vector<int32_t>& path, uint32_t base, uint32_t& nextLoc,
			uint32_t curComp, uint32_t curInterp, std::vector<IOLeaf>& out, std::string& ferr, uint32_t depth) -> bool {
		if (depth > kMaxFlatDepth) {
			ferr = "GS->mesh: user interface type nesting exceeds 64 levels"; return false;
		}
		Instruction* t = dum->GetDef(typeId);
		if ( !t ) { ferr = "GS->mesh: user input has an undefined type"; return false; }
		switch (t->opcode()) {
			case spv::Op::OpTypeStruct: {
				uint64_t off = 0u;
				for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
					uint32_t mLoc = 0, mComp = 0;
					bool hasMLoc = memberLocation(typeId, m, mLoc);
					bool hasMComp = memberComponent(typeId, m, mComp);
					if (hasMLoc) { nextLoc = mLoc; }
					uint32_t childComp = hasMComp ? mComp : (hasMLoc ? 0u : curComp);
					uint32_t childInterp = curInterp | memberInterpMask(typeId, m);
					uint32_t ms, ma; mslDeviceSizeAlign(ctx, t->GetSingleWordInOperand(m), ms, ma);
					uint64_t a = ma ? ma : 1u;
					off = (off + a - 1u) & ~(a - 1u);
					if ((uint64_t)base + off > UINT32_MAX) {
						ferr = "GS->mesh: user interface byte offset overflow"; return false;
					}
					path.push_back((int32_t)m);
					if ( !flattenLeaves(t->GetSingleWordInOperand(m), path, uint32_t(base + off), nextLoc, childComp, childInterp, out, ferr, depth + 1u) ) { return false; }
					path.pop_back();
					off += ms;
				}
				return true;
			}
			case spv::Op::OpTypeArray: {
				uint32_t len = 0;
				if ( !arrayLength(t, len) ) {
					ferr = "GS->mesh: user input array has a non-literal or zero length"; return false;
				}
				if (len > kMaxFlatLeaves || out.size() >= kMaxFlatLeaves) {
					ferr = "GS->mesh: user interface leaf count exceeds 4096"; return false;
				}
				uint32_t es, ea; mslDeviceSizeAlign(ctx, t->GetSingleWordInOperand(0), es, ea);
				uint64_t a = ea ? ea : 1u;
				uint64_t stride = ((uint64_t)es + a - 1u) & ~(a - 1u);
				for (uint32_t e = 0; e < len; ++e) {
					uint64_t elemOff = (uint64_t)base + (uint64_t)e * stride;
					if (elemOff > UINT32_MAX) {
						ferr = "GS->mesh: user interface byte offset overflow"; return false;
					}
					path.push_back((int32_t)e);
					if ( !flattenLeaves(t->GetSingleWordInOperand(0), path, uint32_t(elemOff), nextLoc, curComp, curInterp, out, ferr, depth + 1u) ) { return false; }
					path.pop_back();
				}
				return true;
			}
			case spv::Op::OpTypeMatrix: {
				uint32_t colType = t->GetSingleWordInOperand(0);
				uint32_t cs, ca; mslDeviceSizeAlign(ctx, colType, cs, ca);
				uint64_t a = ca ? ca : 1u;
				uint64_t stride = ((uint64_t)cs + a - 1u) & ~(a - 1u);
				for (uint32_t c = 0; c < t->GetSingleWordInOperand(1); ++c) {
					uint64_t colOff = (uint64_t)base + (uint64_t)c * stride;
					if (colOff > UINT32_MAX) {
						ferr = "GS->mesh: user interface byte offset overflow"; return false;
					}
					path.push_back((int32_t)c);
					if ( !flattenLeaves(colType, path, uint32_t(colOff), nextLoc, curComp, curInterp, out, ferr, depth + 1u) ) { return false; }
					path.pop_back();
				}
				return true;
			}
			case spv::Op::OpTypeBool:
				ferr = "VUID-StandaloneSpirv-Input-07290: boolean user stage interface variables are not allowed";
				return false;
			case spv::Op::OpTypeInt:
			case spv::Op::OpTypeFloat:
			case spv::Op::OpTypeVector: {
				if (out.size() >= kMaxFlatLeaves) {
					ferr = "GS->mesh: user interface leaf count exceeds 4096"; return false;
				}
				uint32_t bits = 0;
				bool isFloat = false;
				bool isVec = (t->opcode() == spv::Op::OpTypeVector);
				uint32_t vecW = isVec ? t->GetSingleWordInOperand(1) : 1u;
				if (isVec) {
					Instruction* comp = dum->GetDef(t->GetSingleWordInOperand(0));
					if (comp && comp->opcode() == spv::Op::OpTypeBool) {
						ferr = "VUID-StandaloneSpirv-Input-07290: boolean user stage interface variables are not allowed";
						return false;
					}
					if ( !comp || (comp->opcode() != spv::Op::OpTypeInt && comp->opcode() != spv::Op::OpTypeFloat) ) {
						ferr = "GS->mesh: user input leaf is not a vector of numeric scalars"; return false;
					}
					bits = comp->GetSingleWordInOperand(0);
					isFloat = (comp->opcode() == spv::Op::OpTypeFloat);
				} else {
					bits = t->GetSingleWordInOperand(0);
					isFloat = (t->opcode() == spv::Op::OpTypeFloat);
				}
				if (isFloat && bits == 64u) {
					if (cfg.demoteFp64ToFp32) {
						if (isVec || !path.empty()) {
							ferr = "GS->mesh: non-scalar double varying is not supported under fp64->fp32 demotion";
							return false;
						}
					} else if (!path.empty()) {
						ferr = "GS->mesh: 64-bit user input inside an aggregate is not supported";
						return false;
					}
				}
				// 64-bit integer outputs (int64/uint64 scalar, vec2..4, arrays, structs)
				// consume 1 location for scalar/vec2 and 2 consecutive locations for vec3/vec4
				// (Vulkan §15.1.4), coordinated with the with_i64 Mesh->Fragment splitter.
				uint32_t locSpan = (bits == 64u && vecW >= 3u) ? 2u : 1u;
				uint32_t leafLoc = nextLoc;
				nextLoc += locSpan;
				out.push_back({path, typeId, leafLoc, curComp, curInterp, base});
				return true;
			}
			default:
				ferr = "GS->mesh: unsupported user input element type (opaque/runtime array)";
				return false;
		}
	};
	auto varDescriptorSet = [&](uint32_t varId, uint32_t& set) -> bool {
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == varId &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::DescriptorSet) {
				set = a.GetSingleWordInOperand(2); return true;
			}
		}
		return false;
	};

	// --- classify the GS interface variables ---
	uint32_t glInVar = 0, glInStruct = 0;           // input gl_PerVertex block (arrayed) + its struct type
	uint32_t glInOuterLen = 0;                      // declared outer OpTypeArray length of glInVar
	uint32_t glOutBlockVar = 0, glOutStruct = 0;    // output gl_PerVertex block (%_) + its struct type
	uint32_t standalonePosVar = 0;                  // standalone gl_Position output (CTS hand-written SPIR-V shape:
	                                                // `%p = OpVariable Output` decorated BuiltIn Position, stored
	                                                // directly — no gl_PerVertex output struct block)
	uint32_t standalonePosInVar = 0;                // standalone gl_Position INPUT array (vkd3d/D3D12)
	uint32_t standalonePosOuterLen = 0;
	uint32_t standalonePsInVar = 0;                 // standalone gl_PointSize INPUT array (float[IVP])
	uint32_t standalonePsOuterLen = 0;
	uint32_t standaloneClipInVar = 0;               // standalone gl_ClipDistance INPUT array (float[IVP][N])
	uint32_t standaloneClipOuterLen = 0;
	uint32_t standaloneInClipN = 0;
	uint32_t standaloneCullInVar = 0;               // standalone gl_CullDistance INPUT array (float[IVP][N])
	uint32_t standaloneCullOuterLen = 0;
	uint32_t standaloneInCullN = 0;
	uint32_t pcVar = 0;                             // push constant (kept untouched)
	uint32_t primIdInVar = 0;                       // gl_PrimitiveIDIn (scalar int, per-primitive)
	uint32_t invIdInVar = 0;                        // gl_InvocationID (scalar int; the per-invocation index, GS instancing)
	uint32_t layerOutVar = 0;                       // standalone gl_Layer output (32-bit int scalar, either signedness)
	uint32_t vpOutVar = 0;                          // standalone gl_ViewportIndex output (same shape)
	uint32_t standalonePsVar = 0;                   // standalone gl_PointSize output (scalar 32-bit float)
	uint32_t standaloneClipOutVar = 0;              // standalone gl_ClipDistance output (float[N])
	uint32_t standaloneOutClipN = 0;
	uint32_t standaloneCullOutVar = 0;              // standalone gl_CullDistance output (float[N])
	uint32_t standaloneOutCullN = 0;
	uint32_t primIdOutVar = 0;                      // standalone gl_PrimitiveID OUTPUT (ESSL GS shape; per-primitive
	                                                // mesh-block rider like Layer/ViewportIndex — Metal mesh per-prim
	                                                // [[primitive_id]] is assignable, probe-verified metal4.0)
	std::vector<UserIO> userIn, userOut;
	std::vector<uint32_t> userDescriptors;          // UBO/SSBO/texture/sampler the GS reads (passed through)
	std::vector<uint32_t> privateGlobals;           // module-scope Private temps (the DXVK shape)
	int32_t  maxUserSet = -1;                        // highest descriptor set any user resource uses
	std::string classErr;
	for (Instruction& v : module->types_values()) {
		if (v.opcode() != spv::Op::OpVariable) { continue; }
		auto sc = static_cast<spv::StorageClass>(v.GetSingleWordInOperand(0));
		uint32_t pointee = pointeeTypeId(ctx, v.type_id());
		Instruction* pt = pointee ? dum->GetDef(pointee) : nullptr;
		if (sc == spv::StorageClass::Input) {
			spv::BuiltIn bi{};
			bool isBuiltin = varBuiltin(v.result_id(), bi);
			uint32_t loc = 0;
			bool hasLoc = varLocation(v.result_id(), loc);
			auto checkInputArrayLen = [&](uint32_t& outLen) -> bool {
				if (!arrayLength(pt, outLen) || outLen == 0u) {
					classErr = "GS->mesh: geometry input array has non-constant or zero outer length";
					return false;
				}
				return true;
			};
			if (pt && pt->opcode() == spv::Op::OpTypeArray &&
				structHasPerVertexBuiltin(pt->GetSingleWordInOperand(0))) {
				if (checkInputArrayLen(glInOuterLen)) {
					glInVar = v.result_id(); glInStruct = pt->GetSingleWordInOperand(0);
				}
			} else if (isBuiltin && bi == spv::BuiltIn::PrimitiveId) {
				primIdInVar = v.result_id();   // gl_PrimitiveIDIn -> filled from gid in the prologue
			} else if (isBuiltin && bi == spv::BuiltIn::InvocationId) {
				invIdInVar = v.result_id();    // gl_InvocationID -> filled with the copy index per unrolled invocation
			} else if (isBuiltin && bi == spv::BuiltIn::Position) {
				// Standalone arrayed gl_Position INPUT (vkd3d emits per-builtin input arrays instead
				// of a gl_in block). Must be array[N] of vec4 of 32-bit float — the record's Position
				// member shape; anything else keeps the reject below.
				Instruction* elem = (pt && pt->opcode() == spv::Op::OpTypeArray)
					? dum->GetDef(pt->GetSingleWordInOperand(0)) : nullptr;
				Instruction* comp = (elem && elem->opcode() == spv::Op::OpTypeVector && elem->GetSingleWordInOperand(1) == 4)
					? dum->GetDef(elem->GetSingleWordInOperand(0)) : nullptr;
				bool isArrV4Float = comp && comp->opcode() == spv::Op::OpTypeFloat && comp->GetSingleWordInOperand(0) == 32;
				if ( !isArrV4Float ) {
					classErr = "GS->mesh: standalone gl_Position input is not an array of vec4 of 32-bit float";
				} else if (checkInputArrayLen(standalonePosOuterLen)) {
					standalonePosInVar = v.result_id();
				}
			} else if (isBuiltin && bi == spv::BuiltIn::PointSize &&
					   pt && pt->opcode() == spv::Op::OpTypeArray &&
					   dum->GetDef(pt->GetSingleWordInOperand(0)) &&
					   dum->GetDef(pt->GetSingleWordInOperand(0))->opcode() == spv::Op::OpTypeFloat &&
					   dum->GetDef(pt->GetSingleWordInOperand(0))->GetSingleWordInOperand(0) == 32) {
				if (checkInputArrayLen(standalonePsOuterLen)) {
					standalonePsInVar = v.result_id();
				}
			} else if (isBuiltin && (bi == spv::BuiltIn::ClipDistance || bi == spv::BuiltIn::CullDistance) &&
					   pt && pt->opcode() == spv::Op::OpTypeArray &&
					   floatArrayLen(ctx, pt->GetSingleWordInOperand(0)) > 0) {
				uint32_t innerLen = floatArrayLen(ctx, pt->GetSingleWordInOperand(0));
				uint32_t outerLen = 0;
				if (innerLen > 8u) {
					classErr = "GS->mesh: gl_ClipDistance/gl_CullDistance array length exceeds 8";
				} else if (checkInputArrayLen(outerLen)) {
					if (bi == spv::BuiltIn::ClipDistance) {
						standaloneClipInVar = v.result_id();
						standaloneClipOuterLen = outerLen;
						standaloneInClipN = innerLen;
					} else {
						standaloneCullInVar = v.result_id();
						standaloneCullOuterLen = outerLen;
						standaloneInCullN = innerLen;
					}
				}
			} else if (pt && pt->opcode() == spv::Op::OpTypeArray &&
					   (hasLoc || structHasMemberLocation(pt->GetSingleWordInOperand(0)))) {
				// Per-vertex user input. An interface BLOCK carries its locations on the block
				// members instead of the variable (glslang emits no variable Location then), so
				// accept either; authoritative recursive layout via SPIRVFeederRecordLayout runs
				// below (accepting 8/16/64-bit, Component packing, EmptyStruct1B, nested structs,
				// matrices, and OpFConvert-bounded scalar double under demoteFp64ToFp32).
				uint32_t outerLen = 0;
				if (checkInputArrayLen(outerLen)) {
					uint32_t elemType = pt->GetSingleWordInOperand(0);
					UserIO in{v.result_id(), loc, elemType, {}, 0u, outerLen};
					varComponent(v.result_id(), in.component);
					userIn.push_back(std::move(in));
				}
			} else {
				// Any other geometry input (unrecognized builtin, non-arrayed user input, etc.) is not
				// yet handled — reject rather than silently mis-lower.
				classErr = "GS->mesh: unsupported geometry input variable (builtin/shape not handled)";
			}
		} else if (sc == spv::StorageClass::Output) {
			if (pt && pt->opcode() == spv::Op::OpTypeStruct && structHasPerVertexBuiltin(pointee)) {
				glOutBlockVar = v.result_id(); glOutStruct = pointee;
			} else {
				spv::BuiltIn bi{};
				uint32_t loc = 0;
				if (varBuiltin(v.result_id(), bi)) {
					// Standalone builtin outputs (the DXVK shape — glslang also emits gl_Layer/
					// gl_ViewportIndex standalone). Layer (SV_RenderTargetArrayIndex) and
					// ViewportIndex (SV_ViewportArrayIndex) lower onto the per-primitive mesh
					// block below; both are pinned to a scalar 32-bit int (glslang emits int,
					// DXVK uint — either signedness). Everything else keeps the class-specific
					// reject rather than falling through as a location-0 user varying (garbage).
					if (isPerPrimStandaloneBuiltin(bi)) {
						bool isIntScalar = pt && pt->opcode() == spv::Op::OpTypeInt && pt->GetSingleWordInOperand(0) == 32;
						if ( !isIntScalar ) {
							classErr = "GS->mesh: gl_Layer/gl_ViewportIndex output is not a scalar 32-bit integer";
						} else if (bi == spv::BuiltIn::Layer) {
							layerOutVar = v.result_id();
						} else {
							vpOutVar = v.result_id();
						}
					} else if (bi == spv::BuiltIn::PrimitiveId) {
						// Standalone gl_PrimitiveID OUTPUT (ESSL 310 GS shape): a per-primitive
						// value — rides the per-primitive mesh block exactly like Layer/ViewportIndex
						// (Metal's mesh per-prim [[primitive_id]] is assignable; the FS reads it back).
						bool isIntScalar = pt && pt->opcode() == spv::Op::OpTypeInt && pt->GetSingleWordInOperand(0) == 32;
						if ( !isIntScalar ) {
							classErr = "GS->mesh: gl_PrimitiveID output is not a scalar 32-bit integer";
						} else {
							primIdOutVar = v.result_id();
						}
					} else if (bi == spv::BuiltIn::PointSize) {
						// Standalone gl_PointSize output (ESSL 310 GS shape — no gl_PerVertex block):
						// snapshotted at EmitVertex into the mesh per-vertex PointSize member, the
						// standalone sibling of the block psMember path.
						bool isF32 = pt && pt->opcode() == spv::Op::OpTypeFloat && pt->GetSingleWordInOperand(0) == 32;
						if ( !isF32 ) {
							classErr = "GS->mesh: standalone gl_PointSize output is not a scalar 32-bit float";
						} else {
							standalonePsVar = v.result_id();
						}
					} else if (bi == spv::BuiltIn::Position) {
						Instruction* comp = (pt && pt->opcode() == spv::Op::OpTypeVector && pt->GetSingleWordInOperand(1) == 4)
							? dum->GetDef(pt->GetSingleWordInOperand(0)) : nullptr;
						bool isV4Float = comp && comp->opcode() == spv::Op::OpTypeFloat && comp->GetSingleWordInOperand(0) == 32;
						if ( !isV4Float ) {
							classErr = "GS->mesh: standalone gl_Position output is not a vec4 of 32-bit float";
						} else {
							standalonePosVar = v.result_id();
						}
					} else if (bi == spv::BuiltIn::ClipDistance || bi == spv::BuiltIn::CullDistance) {
						uint32_t dlen = floatArrayLen(ctx, pointee);
						if ( !dlen ) {
							classErr = "GS->mesh: standalone gl_ClipDistance/gl_CullDistance output is not a literal-length float array";
						} else if (dlen > 8u) {
							classErr = "GS->mesh: gl_ClipDistance/gl_CullDistance array length exceeds 8";
						} else if (bi == spv::BuiltIn::ClipDistance) {
							standaloneClipOutVar = v.result_id();
							standaloneOutClipN = dlen;
						} else {
							standaloneCullOutVar = v.result_id();
							standaloneOutCullN = dlen;
						}
					} else {
						classErr = "GS->mesh: standalone builtin geometry outputs other than gl_Layer/gl_ViewportIndex/gl_Position are not yet supported";
					}
				} else if (varLocation(v.result_id(), loc) ||
						   structHasMemberLocation(pointee)) {
					UserIO o{v.result_id(), loc, pointee, {}};
					varComponent(v.result_id(), o.component);
					uint32_t nextLoc = loc;
					std::vector<int32_t> path;
					std::string ferr;
					uint32_t rootInterp = varInterpMask(v.result_id());
					if ( !flattenLeaves(pointee, path, 0, nextLoc, o.component, rootInterp, o.leaves, ferr, 0u) ) {
						classErr = ferr;
					} else if (o.leaves.empty()) {
						classErr = "GS->mesh: geometry output flattens to no interface leaves";
					} else {
						o.location = o.leaves.front().location;
						userOut.push_back(std::move(o));
					}
				} else {
					classErr = "GS->mesh: geometry output variable without a Location decoration";
				}
			}
		} else if (sc == spv::StorageClass::PushConstant) {
			pcVar = v.result_id();
		} else if (sc == spv::StorageClass::Uniform ||
				   sc == spv::StorageClass::StorageBuffer ||
				   sc == spv::StorageClass::UniformConstant) {
			// A resource descriptor the GS samples/reads (UBO/SSBO/texture/sampler/image). It is not
			// per-vertex data, so it passes through untouched — but SPIR-V >= 1.4 (the MeshEXT module)
			// requires every statically-used global in the entry-point interface, and the synthetic
			// input SSBO/UBO must sit in a set above it to avoid a (set,binding) collision.
			userDescriptors.push_back(v.result_id());
			uint32_t set = 0;
			if (varDescriptorSet(v.result_id(), set)) { maxUserSet = std::max(maxUserSet, (int32_t)set); }
		} else if (sc == spv::StorageClass::Private) {
			// Module-scope Private temps (DXVK stages its gl_in copies and locals here; glslang
			// uses Function storage instead). They need no rewriting, but the flipped module is
			// SPIR-V >= 1.4, whose entry-point interface must list EVERY statically-used global.
			privateGlobals.push_back(v.result_id());
		}
	}
	// validate Vulkan §15.1.5 Component bounds & per-stream non-overlap across
	// all userOut leaves (supports Component != 0 on scalars, vectors, 1D arrays, & struct members).
	if (classErr.empty()) {
		std::unordered_map<uint64_t, uint32_t> outStreamLocMask;
		for (const UserIO& o : userOut) {
			auto vsIt = varStream.find(o.var);
			uint32_t varStr = (vsIt != varStream.end()) ? vsIt->second : 0u;
			Instruction* rootPt = dum->GetDef(o.elemType);
			bool rootIsStruct = rootPt && rootPt->opcode() == spv::Op::OpTypeStruct;
			for (const IOLeaf& lf : o.leaves) {
				uint32_t leafStream = varStr;
				if (rootIsStruct && !lf.path.empty()) {
					auto msIt = memberStream.find(((uint64_t)o.elemType << 32) | (uint32_t)lf.path[0]);
					if (msIt != memberStream.end()) { leafStream = msIt->second; }
				}
				Instruction* lt = dum->GetDef(lf.type);
				bool isVec = lt && lt->opcode() == spv::Op::OpTypeVector;
				uint32_t vecW = isVec ? lt->GetSingleWordInOperand(1) : 1u;
				Instruction* st = isVec ? dum->GetDef(lt->GetSingleWordInOperand(0)) : lt;
				uint32_t bits = (st && (st->opcode() == spv::Op::OpTypeInt || st->opcode() == spv::Op::OpTypeFloat))
					? st->GetSingleWordInOperand(0) : 32u;
				uint32_t comp = lf.component;
				bool validComp = false;
				uint32_t mask0 = 0, mask1 = 0;
				if (bits == 64u) {
					if (vecW >= 3u) {
						validComp = (comp == 0u);
						mask0 = 0xFu;
						mask1 = (vecW == 3u) ? 0x3u : 0xFu;
					} else {
						uint32_t w32 = vecW * 2u;
						validComp = ((comp & 1u) == 0u) && (comp + w32 <= 4u);
						if (validComp) { mask0 = ((1u << w32) - 1u) << comp; }
					}
				} else {
					validComp = (comp + vecW <= 4u);
					if (validComp) { mask0 = ((1u << vecW) - 1u) << comp; }
				}
				uint64_t key0 = (uint64_t(leafStream) << 32) | lf.location;
				uint64_t key1 = (uint64_t(leafStream) << 32) | (lf.location + 1u);
				const bool compConflict = !validComp ||
					((outStreamLocMask[key0] & mask0) != 0u) ||
					(mask1 != 0u && (outStreamLocMask[key1] & mask1) != 0u);
				if (compConflict) {
					classErr = "GS->mesh: overlapping or out-of-range Location/Component assignment";
					break;
				}
				outStreamLocMask[key0] |= mask0;
				if (mask1) { outStreamLocMask[key1] |= mask1; }
			}
			if (!classErr.empty()) { break; }
		}
	}
	if ( !classErr.empty() ) { err = classErr; return false; }
	const uint32_t syntheticSet = (uint32_t)(maxUserSet + 1);   // 0 when the GS has no descriptors
	cfg.syntheticDescriptorSet = syntheticSet;
	std::sort(userIn.begin(),  userIn.end(),  [](const UserIO& a, const UserIO& b){ return a.location < b.location; });
	std::sort(userOut.begin(), userOut.end(), [](const UserIO& a, const UserIO& b){ return a.location < b.location; });

	// --- Transform feedback: collect the transform-feedback captures ---------
	// Supports: variable-level scalar/vector/aggregate userOut, member-level user output blocks
	// (plain + 1D/2D instanced), gl_PerVertex block builtins (Position/PointSize/ClipDistance/
	// CullDistance), standalone builtins (Position/PointSize/ClipDistance/CullDistance),
	// non-tight ArrayStride/MatrixStride, RowMajor & ColMajor matrices, nested structs (with or
	// without explicit inner Offsets), and 16-bit / 32-bit / 64-bit leaves.
	struct XfbCaptureOut {
		uint32_t buffer = 0, offset = 0, elemType = 0, srcVar = 0;
		int32_t member = -1;
		uint32_t stream = 0;
		std::vector<int32_t> sub;
		std::vector<int32_t> instPath;  // empty = non-instanced; {i} = 1D block[N]; {i,j} = 2D block[M][N]
		bool isPos = false;             // true for gl_Position (raw pre-fixup value)
		uint32_t rowMajorCols = 0;      // >0 for RowMajor matCxR: C columns assembled into vecC
		uint32_t rowMajorRow = 0;       // row index 0..R-1 for RowMajor matCxR
	};
	std::vector<XfbCaptureOut> xfbCaps;
	uint32_t xfbStrideLocal[4] = {};
	uint32_t xfbBufStream[4] = {};      // stream captured to each buffer (Vulkan: one stream per buffer)
	bool     xfbBufStreamSet[4] = {};
	bool     xfbBufUses16Bit[4] = {};   // buffer has 16-bit leaf or 2-byte-aligned offset -> RuntimeArray<ushort>
	if (cfg.hasXfb) {
		std::string xfbErr;
		auto varDeco = [&](uint32_t id, spv::Decoration d, uint32_t& val) -> bool {
			for (Instruction& a : module->annotations()) {
				if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == id &&
					static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == d) {
					val = a.GetSingleWordInOperand(2); return true;
				}
			}
			return false;
		};
		auto memberDeco = [&](uint32_t sId, uint32_t m, spv::Decoration d, uint32_t& val) -> bool {
			for (Instruction& a : module->annotations()) {
				if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == sId &&
					a.GetSingleWordInOperand(1) == m &&
					static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == d) {
					val = a.GetSingleWordInOperand(3); return true;
				}
			}
			return false;
		};
		auto memberHasDeco = [&](uint32_t sId, uint32_t m, spv::Decoration d) -> bool {
			for (Instruction& a : module->annotations()) {
				if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == sId &&
					a.GetSingleWordInOperand(1) == m &&
					static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == d) { return true; }
			}
			return false;
		};
		auto xfbLeafScalarBits = [&](uint32_t tid, uint32_t& outVecW) -> uint32_t {
			outVecW = 1u;
			Instruction* t = dum->GetDef(tid);
			if (!t) { return 0u; }
			if (t->opcode() == spv::Op::OpTypeVector) {
				outVecW = t->GetSingleWordInOperand(1);
				t = dum->GetDef(t->GetSingleWordInOperand(0));
			}
			if (!t || (t->opcode() != spv::Op::OpTypeFloat && t->opcode() != spv::Op::OpTypeInt)) { return 0u; }
			uint32_t bits = t->GetSingleWordInOperand(0);
			return (bits == 16u || bits == 32u || bits == 64u) ? bits : 0u;
		};
		auto addCapture = [&](uint32_t buf, uint32_t strideVal, uint32_t off, uint32_t elemType,
							  uint32_t var, int32_t member, uint32_t stream,
							  std::vector<int32_t> sub = {}, std::vector<int32_t> instPath = {},
							  bool isPos = false, uint32_t rowMajorCols = 0, uint32_t rowMajorRow = 0) {
			if (!xfbErr.empty()) { return; }
			if (buf >= 4) { xfbErr = "GS->mesh: XfbBuffer index out of range"; return; }
			uint32_t vecW = 1u;
			uint32_t bits = xfbLeafScalarBits(elemType, vecW);
			if (!bits) { xfbErr = "GS->mesh: only 16/32/64-bit scalar/vector outputs can be captured to transform feedback"; return; }
			if (cfg.demoteFp64ToFp32 && isScalarDouble(elemType)) {
				xfbErr = "GS->mesh: double varying with transform feedback is not supported under fp64->fp32 demotion"; return;
			}
			const uint32_t elemBytes = bits / 8u;
			const uint32_t leafBytes = elemBytes * vecW;
			const uint32_t reqAlign = (bits == 16u) ? 2u : 4u;
			if (!strideVal || (strideVal & (reqAlign - 1u)) || (off & (reqAlign - 1u))) {
				xfbErr = "GS->mesh: transform-feedback stride/offset not aligned for capture type"; return;
			}
			if ((uint64_t)off + (uint64_t)leafBytes > (uint64_t)strideVal) {
				xfbErr = "GS->mesh: transform-feedback capture exceeds buffer stride"; return;
			}
			if (xfbStrideLocal[buf] && xfbStrideLocal[buf] != strideVal) {
				xfbErr = "GS->mesh: conflicting XfbStride declarations for one transform-feedback buffer"; return;
			}
			if (xfbBufStreamSet[buf] && xfbBufStream[buf] != stream) {
				xfbErr = "GS->mesh: one transform-feedback buffer is captured from two vertex streams"; return;
			}
			xfbBufStream[buf] = stream;
			xfbBufStreamSet[buf] = true;
			xfbStrideLocal[buf] = strideVal;
			if (bits == 16u || (off & 3u) != 0u || (strideVal & 3u) != 0u) {
				xfbBufUses16Bit[buf] = true;
			}
			XfbCaptureOut cap;
			cap.buffer = buf;
			cap.offset = off;
			cap.elemType = elemType;
			cap.srcVar = var;
			cap.member = member;
			cap.stream = stream;
			cap.sub = std::move(sub);
			cap.instPath = std::move(instPath);
			cap.isPos = isPos;
			cap.rowMajorCols = rowMajorCols;
			cap.rowMajorRow = rowMajorRow;
			xfbCaps.push_back(std::move(cap));
		};

		std::unordered_set<uint32_t> xfbUserStructs;
		constexpr uint32_t kMaxXfbDepth = 64u;
		constexpr size_t   kMaxXfbCaptures = 4096u;
		auto checkedMul64 = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
			return !__builtin_mul_overflow(a, b, &out);
		};
		auto checkedAdd64 = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
			return !__builtin_add_overflow(a, b, &out);
		};
		// Recursive byte-span evaluator respecting explicit ArrayStride / MatrixStride / RowMajor /
		// inner struct member Offsets (falling back to Vulkan XFB tight packing when omitted).
		std::function<uint64_t(uint32_t, bool, uint32_t, uint32_t)> xfbTypeSpan =
			[&](uint32_t tid, bool isRowMajor, uint32_t matStride, uint32_t depth) -> uint64_t {
			if (depth > kMaxXfbDepth) { return 0; }
			Instruction* t = dum->GetDef(tid);
			if (!t) { return 0; }
			switch (t->opcode()) {
				case spv::Op::OpTypeFloat:
				case spv::Op::OpTypeInt: {
					uint32_t b = t->GetSingleWordInOperand(0);
					return (b == 16u || b == 32u || b == 64u) ? (b / 8u) : 0u;
				}
				case spv::Op::OpTypeVector: {
					uint64_t cs = xfbTypeSpan(t->GetSingleWordInOperand(0), false, 0, depth + 1u);
					uint64_t prod = 0;
					if (!cs || !checkedMul64((uint64_t)t->GetSingleWordInOperand(1), cs, prod)) { return 0; }
					return prod;
				}
				case spv::Op::OpTypeMatrix: {
					uint32_t colTyId = t->GetSingleWordInOperand(0);
					uint32_t nCols = t->GetSingleWordInOperand(1);
					Instruction* colT = dum->GetDef(colTyId);
					if (!colT || colT->opcode() != spv::Op::OpTypeVector) { return 0; }
					uint32_t nRows = colT->GetSingleWordInOperand(1);
					uint64_t sBytes = xfbTypeSpan(colT->GetSingleWordInOperand(0), false, 0, depth + 1u);
					if (!sBytes) { return 0; }
					uint64_t minorBytes = 0;
					if (!checkedMul64(isRowMajor ? nCols : nRows, sBytes, minorBytes) || !minorBytes) { return 0; }
					uint32_t majorCount = isRowMajor ? nRows : nCols;
					if (majorCount == 0u) { return 0; }
					uint64_t ms = matStride ? (uint64_t)matStride : minorBytes;
					if (ms < minorBytes) { return 0; }
					uint64_t majorOff = 0, total = 0;
					if (!checkedMul64((uint64_t)(majorCount - 1u), ms, majorOff) ||
						!checkedAdd64(majorOff, minorBytes, total)) { return 0; }
					return total;
				}
				case spv::Op::OpTypeArray: {
					uint32_t len = 0;
					if (!arrayLength(t, len)) { return 0; }
					uint64_t es = xfbTypeSpan(t->GetSingleWordInOperand(0), isRowMajor, matStride, depth + 1u);
					if (!es) { return 0; }
					uint32_t as = 0;
					uint64_t step = varDeco(tid, spv::Decoration::ArrayStride, as) ? (uint64_t)as : es;
					if (step < es) { return 0; }
					uint64_t arrOff = 0, total = 0;
					if (!checkedMul64((uint64_t)(len - 1u), step, arrOff) ||
						!checkedAdd64(arrOff, es, total)) { return 0; }
					return total;
				}
				case spv::Op::OpTypeStruct: {
					uint32_t sid = t->result_id();
					uint64_t run = 0, maxEnd = 0;
					for (uint32_t mm = 0; mm < t->NumInOperands(); ++mm) {
						uint32_t mmT = t->GetSingleWordInOperand(mm);
						bool mmRowMajor = memberHasDeco(sid, mm, spv::Decoration::RowMajor);
						uint32_t mmMatStride = 0;
						memberDeco(sid, mm, spv::Decoration::MatrixStride, mmMatStride);
						uint64_t s = xfbTypeSpan(mmT, mmRowMajor, mmMatStride, depth + 1u);
						if (!s) { return 0; }
						uint32_t mOff = 0;
						uint64_t start = memberDeco(sid, mm, spv::Decoration::Offset, mOff) ? (uint64_t)mOff : run;
						uint64_t end = 0;
						if (!checkedAdd64(start, s, end)) { return 0; }
						if (end > maxEnd) { maxEnd = end; }
						run = end;
					}
					return maxEnd;
				}
				default: return 0;
			}
		};

		// Recursive XFB leaf emitter for scalars, vectors, ColMajor/RowMajor matrices,
		// multi-dimensional arrays (with explicit or tight ArrayStride), and nested structs.
		auto flattenXfbType = [&](uint32_t rootTypeId, uint32_t buf, uint32_t strideVal, uint32_t baseOff,
								  uint32_t srcVar, int32_t member, uint32_t stream,
								  const std::vector<int32_t>& instPath,
								  bool rootRowMajor, uint32_t rootMatStride, bool isPos = false) {
			if (!xfbErr.empty()) { return; }
			uint64_t span = xfbTypeSpan(rootTypeId, rootRowMajor, rootMatStride, 0u);
			if (!span) {
				xfbErr = "GS->mesh: unsupported element type or layout in transform-feedback capture"; return;
			}
			uint64_t rootEnd = 0;
			if (!checkedAdd64((uint64_t)baseOff, span, rootEnd) || rootEnd > (uint64_t)strideVal) {
				xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return;
			}
			std::vector<int32_t> path;
			std::function<bool(uint32_t, uint64_t, bool, uint32_t, uint32_t)> expand =
				[&](uint32_t tid, uint64_t byteOff, bool isRowMajor, uint32_t matStride, uint32_t depth) -> bool {
				if (!xfbErr.empty()) { return false; }
				if (depth > kMaxXfbDepth || xfbCaps.size() >= kMaxXfbCaptures) {
					xfbErr = "GS->mesh: transform-feedback capture exceeds nesting or leaf count limit"; return false;
				}
				Instruction* t = dum->GetDef(tid);
				if (!t) { return false; }
				if (t->opcode() == spv::Op::OpTypeArray) {
					uint32_t len = 0;
					if (!arrayLength(t, len)) { return false; }
					if (len > kMaxXfbCaptures) {
						xfbErr = "GS->mesh: transform-feedback capture exceeds nesting or leaf count limit"; return false;
					}
					uint32_t elemT = t->GetSingleWordInOperand(0);
					uint64_t es = xfbTypeSpan(elemT, isRowMajor, matStride, depth + 1u);
					if (!es) { return false; }
					uint32_t as = 0;
					uint64_t step = varDeco(tid, spv::Decoration::ArrayStride, as) ? (uint64_t)as : es;
					if (step < es) {
						xfbErr = "GS->mesh: invalid ArrayStride in transform-feedback capture"; return false;
					}
					for (uint32_t e2 = 0; e2 < len; ++e2) {
						uint64_t prod = 0, elemOff = 0;
						if (!checkedMul64((uint64_t)e2, step, prod) || !checkedAdd64(byteOff, prod, elemOff) ||
							elemOff > (uint64_t)strideVal) {
							xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return false;
						}
						path.push_back((int32_t)e2);
						if (!expand(elemT, elemOff, isRowMajor, matStride, depth + 1u)) { return false; }
						path.pop_back();
					}
					return true;
				}
				if (t->opcode() == spv::Op::OpTypeMatrix) {
					uint32_t colT = t->GetSingleWordInOperand(0);
					uint32_t nCols = t->GetSingleWordInOperand(1);
					Instruction* colDef = dum->GetDef(colT);
					if (!colDef || colDef->opcode() != spv::Op::OpTypeVector) { return false; }
					uint32_t scalarT = colDef->GetSingleWordInOperand(0);
					uint32_t nRows = colDef->GetSingleWordInOperand(1);
					uint64_t sBytes = xfbTypeSpan(scalarT, false, 0, depth + 1u);
					if (!sBytes) { return false; }
					if (isRowMajor) {
						uint64_t rowBytes = (uint64_t)nCols * sBytes;
						uint64_t step = matStride ? (uint64_t)matStride : rowBytes;
						if (step < rowBytes || (step & (sBytes - 1u)) != 0u) {
							xfbErr = "GS->mesh: invalid MatrixStride for row-major transform-feedback capture"; return false;
						}
						uint32_t rowVecT = vecT(scalarT, nCols);
						for (uint32_t r = 0; r < nRows; ++r) {
							if (xfbCaps.size() >= kMaxXfbCaptures) {
								xfbErr = "GS->mesh: transform-feedback capture exceeds nesting or leaf count limit"; return false;
							}
							uint64_t prod = 0, rowOff = 0;
							if (!checkedMul64((uint64_t)r, step, prod) || !checkedAdd64(byteOff, prod, rowOff) ||
								rowOff > (uint64_t)strideVal) {
								xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return false;
							}
							addCapture(buf, strideVal, (uint32_t)rowOff,
									   rowVecT, srcVar, member, stream, path, instPath, false, nCols, r);
							if (!xfbErr.empty()) { return false; }
						}
					} else {
						uint64_t colBytes = (uint64_t)nRows * sBytes;
						uint64_t step = matStride ? (uint64_t)matStride : colBytes;
						if (step < colBytes || (step & (sBytes - 1u)) != 0u) {
							xfbErr = "GS->mesh: invalid MatrixStride/Offset for a matrix transform-feedback capture"; return false;
						}
						for (uint32_t c2 = 0; c2 < nCols; ++c2) {
							uint64_t prod = 0, colOff = 0;
							if (!checkedMul64((uint64_t)c2, step, prod) || !checkedAdd64(byteOff, prod, colOff) ||
								colOff > (uint64_t)strideVal) {
								xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return false;
							}
							path.push_back((int32_t)c2);
							if (!expand(colT, colOff, false, 0, depth + 1u)) { return false; }
							path.pop_back();
						}
					}
					return true;
				}
				if (t->opcode() == spv::Op::OpTypeStruct) {
					uint32_t sid = t->result_id();
					xfbUserStructs.insert(sid);
					uint64_t run = byteOff;
					for (uint32_t mm = 0; mm < t->NumInOperands(); ++mm) {
						uint32_t dv = 0;
						if (memberDeco(sid, mm, spv::Decoration::XfbBuffer, dv) ||
							memberDeco(sid, mm, spv::Decoration::XfbStride, dv) ||
							memberDeco(sid, mm, spv::Decoration::Stream, dv)) {
							xfbErr = "GS->mesh: conflicting nested XfbBuffer/XfbStride/Stream decorations inside struct capture"; return false;
						}
						uint32_t mmT = t->GetSingleWordInOperand(mm);
						bool mmRowMajor = memberHasDeco(sid, mm, spv::Decoration::RowMajor);
						uint32_t mmMatStride = 0;
						memberDeco(sid, mm, spv::Decoration::MatrixStride, mmMatStride);
						uint32_t mOff = 0;
						uint64_t start = run;
						if (memberDeco(sid, mm, spv::Decoration::Offset, mOff)) {
							if (!checkedAdd64(byteOff, (uint64_t)mOff, start) || start > (uint64_t)strideVal) {
								xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return false;
							}
						}
						uint64_t mmSpan = xfbTypeSpan(mmT, mmRowMajor, mmMatStride, depth + 1u);
						if (!mmSpan) { return false; }
						uint64_t nextRun = 0;
						if (!checkedAdd64(start, mmSpan, nextRun) || nextRun > (uint64_t)strideVal) {
							xfbErr = "GS->mesh: aggregate transform-feedback capture exceeds the buffer stride"; return false;
						}
						path.push_back((int32_t)mm);
						if (!expand(mmT, start, mmRowMajor, mmMatStride, depth + 1u)) { return false; }
						path.pop_back();
						run = nextRun;
					}
					return true;
				}
				if (xfbCaps.size() >= kMaxXfbCaptures) {
					xfbErr = "GS->mesh: transform-feedback capture exceeds nesting or leaf count limit"; return false;
				}
				addCapture(buf, strideVal, (uint32_t)byteOff, tid, srcVar, member, stream, path, instPath, isPos);
				return xfbErr.empty();
			};
			if (!expand(rootTypeId, baseOff, rootRowMajor, rootMatStride, 0u) && xfbErr.empty()) {
				xfbErr = "GS->mesh: unsupported shape in an aggregate transform-feedback capture";
			}
		};

		// 1. Variable-level user outputs (scalar, vector, matrix, array, struct).
		for (const UserIO& o : userOut) {
			uint32_t b = 0, s = 0, off = 0;
			bool hasB = varDeco(o.var, spv::Decoration::XfbBuffer, b);
			bool hasS = varDeco(o.var, spv::Decoration::XfbStride, s);
			bool hasO = varDeco(o.var, spv::Decoration::Offset, off);
			if (!hasO) { continue; }
			if (!(hasB && hasS)) { xfbErr = "GS->mesh: incomplete Xfb decorations on a geometry output"; continue; }
			auto vsIt = varStream.find(o.var);
			uint32_t stream = (vsIt != varStream.end()) ? vsIt->second : 0u;
			uint32_t matStride = 0;
			varDeco(o.var, spv::Decoration::MatrixStride, matStride);
			bool rowMajor = false;
			for (Instruction& a : module->annotations()) {
				if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == o.var &&
					static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::RowMajor) {
					rowMajor = true; break;
				}
			}
			flattenXfbType(o.elemType, b, s, off, o.var, -1, stream, {}, rowMajor, matStride);
		}
		// 2. Plain user output blocks (member-level Offset, block- or member-level XfbBuffer/XfbStride).
		auto captureUserBlockMember = [&](uint32_t srcVar, uint32_t structId, uint32_t m,
										  uint32_t buf, uint32_t strideVal, uint32_t off,
										  uint32_t stream, const std::vector<int32_t>& instPath) {
			Instruction* sT = dum->GetDef(structId);
			uint32_t mTypeId = sT->GetSingleWordInOperand(m);
			bool rowMajor = memberHasDeco(structId, m, spv::Decoration::RowMajor);
			uint32_t matStride = 0;
			memberDeco(structId, m, spv::Decoration::MatrixStride, matStride);
			flattenXfbType(mTypeId, buf, strideVal, off, srcVar, (int32_t)m, stream, instPath, rowMajor, matStride);
		};
		for (const UserIO& o : userOut) {
			Instruction* opt = dum->GetDef(o.elemType);
			if (!opt || opt->opcode() != spv::Op::OpTypeStruct) { continue; }
			uint32_t uvb = 0, uvs = 0;
			bool uHasB = varDeco(o.var, spv::Decoration::XfbBuffer, uvb);
			bool uHasS = varDeco(o.var, spv::Decoration::XfbStride, uvs);
			auto ovs = varStream.find(o.var);
			for (uint32_t m = 0; m < opt->NumInOperands(); ++m) {
				uint32_t off = 0, mb = uvb, ms = uvs;
				if (!memberDeco(o.elemType, m, spv::Decoration::Offset, off)) { continue; }
				bool hasB = memberDeco(o.elemType, m, spv::Decoration::XfbBuffer, mb) || uHasB;
				bool hasS = memberDeco(o.elemType, m, spv::Decoration::XfbStride, ms) || uHasS;
				if (!(hasB && hasS)) { xfbErr = "GS->mesh: incomplete Xfb decorations on a geometry output block member"; continue; }
				auto msIt = memberStream.find(((uint64_t)o.elemType << 32) | m);
				uint32_t stream = msIt != memberStream.end() ? msIt->second
								: ovs != varStream.end() ? ovs->second : 0u;
				xfbUserStructs.insert(o.elemType);
				captureUserBlockMember(o.var, o.elemType, m, mb, ms, off, stream, {});
			}
		}
		// 3. Instanced user output blocks: 1D (Block b[N]) and 2D (Block b[M][N]) arrays of blocks.
		for (const UserIO& o : userOut) {
			Instruction* opt = dum->GetDef(o.elemType);
			if (!opt || opt->opcode() != spv::Op::OpTypeArray) { continue; }
			uint32_t vb = 0, vs = 0;
			if (!varDeco(o.var, spv::Decoration::XfbBuffer, vb)) { continue; }
			std::vector<uint32_t> dims;
			Instruction* curT = opt;
			while (curT && curT->opcode() == spv::Op::OpTypeArray) {
				uint32_t dLen = 0;
				if (!arrayLength(curT, dLen) || !dLen) { dims.clear(); break; }
				dims.push_back(dLen);
				curT = dum->GetDef(curT->GetSingleWordInOperand(0));
			}
			if (!curT || curT->opcode() != spv::Op::OpTypeStruct) { continue; }
			if (dims.empty() || dims.size() > 2u) {
				xfbErr = "GS->mesh: unsupported instanced transform-feedback block array shape"; continue;
			}
			if (!varDeco(o.var, spv::Decoration::XfbStride, vs)) {
				xfbErr = "GS->mesh: incomplete Xfb decorations on an instanced geometry output block"; continue;
			}
			uint32_t structId = curT->result_id();
			auto ovs = varStream.find(o.var);
			xfbUserStructs.insert(structId);
			uint64_t totalInst = 1u;
			for (uint32_t d : dims) {
				if (d == 0u || d > 4u || totalInst > 4u / d) {
					xfbErr = "GS->mesh: instanced transform-feedback block array exceeds 4 XfbBuffers";
					totalInst = 0u;
					break;
				}
				totalInst *= d;
			}
			if (!xfbErr.empty()) { continue; }
			for (uint32_t flat = 0; flat < (uint32_t)totalInst; ++flat) {
				std::vector<int32_t> ip;
				if (dims.size() == 1u) {
					ip = {(int32_t)flat};
				} else {
					ip = {(int32_t)(flat / dims[1]), (int32_t)(flat % dims[1])};
				}
				for (uint32_t m = 0; m < curT->NumInOperands(); ++m) {
					uint32_t off = 0;
					if (!memberDeco(structId, m, spv::Decoration::Offset, off)) { continue; }
					auto msIt = memberStream.find(((uint64_t)structId << 32) | m);
					uint32_t stream = msIt != memberStream.end() ? msIt->second
									: ovs != varStream.end() ? ovs->second : 0u;
					captureUserBlockMember(o.var, structId, m, vb + flat, vs, off, stream, ip);
				}
			}
		}
		// 4. gl_PerVertex output block members (Position, PointSize, ClipDistance, CullDistance).
		if (glOutBlockVar && glOutStruct) {
			uint32_t vb = 0, vs = 0;
			bool vHasB = varDeco(glOutBlockVar, spv::Decoration::XfbBuffer, vb);
			bool vHasS = varDeco(glOutBlockVar, spv::Decoration::XfbStride, vs);
			Instruction* st = dum->GetDef(glOutStruct);
			uint32_t nMembers = st ? st->NumInOperands() : 0;
			for (uint32_t m = 0; m < nMembers; ++m) {
				uint32_t off = 0, mb = vb, ms = vs;
				if (!memberDeco(glOutStruct, m, spv::Decoration::Offset, off)) { continue; }
				bool hasB = memberDeco(glOutStruct, m, spv::Decoration::XfbBuffer, mb) || vHasB;
				bool hasS = memberDeco(glOutStruct, m, spv::Decoration::XfbStride, ms) || vHasS;
				if (!(hasB && hasS)) { xfbErr = "GS->mesh: incomplete Xfb decorations on the output block"; continue; }
				spv::BuiltIn bi{};
				if (!memberBuiltin(glOutStruct, m, bi) ||
					(bi != spv::BuiltIn::Position && bi != spv::BuiltIn::PointSize &&
					 bi != spv::BuiltIn::ClipDistance && bi != spv::BuiltIn::CullDistance)) {
					xfbErr = "GS->mesh: transform-feedback capture of unsupported output-block builtin member";
					continue;
				}
				auto blkStream = varStream.find(glOutBlockVar);
				auto msIt = memberStream.find(((uint64_t)glOutStruct << 32) | m);
				uint32_t stream = (msIt != memberStream.end()) ? msIt->second
								: (blkStream != varStream.end()) ? blkStream->second : cfg.rasterizationStream;
				uint32_t mTy = st->GetSingleWordInOperand(m);
				flattenXfbType(mTy, mb, ms, off, glOutBlockVar, (int32_t)m, stream, {}, false, 0,
							   bi == spv::BuiltIn::Position);
			}
		}
		// 5. Standalone builtin outputs (Position, PointSize, ClipDistance, CullDistance).
		auto collectStandaloneBuiltinXfb = [&](uint32_t varId, bool isPos) {
			if (!varId) { return; }
			uint32_t b = 0, s = 0, off = 0;
			bool hasB = varDeco(varId, spv::Decoration::XfbBuffer, b);
			bool hasS = varDeco(varId, spv::Decoration::XfbStride, s);
			bool hasO = varDeco(varId, spv::Decoration::Offset, off);
			if (!hasO) { return; }
			if (!(hasB && hasS)) { xfbErr = "GS->mesh: incomplete Xfb decorations on standalone builtin output"; return; }
			auto vsIt = varStream.find(varId);
			uint32_t stream = (vsIt != varStream.end()) ? vsIt->second : cfg.rasterizationStream;
			uint32_t pt = pointeeTypeId(ctx, dum->GetDef(varId)->type_id());
			flattenXfbType(pt, b, s, off, varId, -1, stream, {}, false, 0, isPos);
		};
		collectStandaloneBuiltinXfb(standalonePosVar, true);
		collectStandaloneBuiltinXfb(standalonePsVar, false);
		collectStandaloneBuiltinXfb(standaloneClipOutVar, false);
		collectStandaloneBuiltinXfb(standaloneCullOutVar, false);

		// Catch-all for any uncollected XfbBuffer decoration.
		for (Instruction& a : module->annotations()) {
			uint32_t id = 0;
			bool isMember = false;
			if (a.opcode() == spv::Op::OpDecorate &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::XfbBuffer) {
				id = a.GetSingleWordInOperand(0);
			} else if (a.opcode() == spv::Op::OpMemberDecorate &&
					   static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::XfbBuffer) {
				id = a.GetSingleWordInOperand(0);
				isMember = true;
			} else { continue; }
			bool known = isMember ? (id == glOutStruct || xfbUserStructs.count(id) != 0)
								  : (id == glOutBlockVar || id == standalonePosVar || id == standalonePsVar ||
									 id == standaloneClipOutVar || id == standaloneCullOutVar);
			if (!isMember && !known) {
				for (const UserIO& o : userOut) { if (o.var == id) { known = true; break; } }
			}
			if (!known) { xfbErr = "GS->mesh: Xfb decorations on an unsupported or incompletely-decorated output shape"; }
		}
		if (!xfbErr.empty()) { err = xfbErr; return false; }
		// Collect structs reachable from non-Input/non-Output variables (UBO/SSBO/PushConstant/BDA)
		// so we NEVER strip required Offset/MatrixStride/RowMajor/ColMajor layout decorations from
		// structs shared with an XFB output (cloneForPrivate creates undecorated private clones later).
		std::unordered_set<uint32_t> xfbNonInterfaceStructs;
		std::function<void(uint32_t, uint32_t)> collectXfbNonIface = [&](uint32_t tid, uint32_t depth) {
			if (depth > kMaxXfbDepth) { return; }
			Instruction* t = dum->GetDef(tid);
			if (!t) { return; }
			if (t->opcode() == spv::Op::OpTypeArray || t->opcode() == spv::Op::OpTypeRuntimeArray) {
				collectXfbNonIface(t->GetSingleWordInOperand(0), depth + 1u);
			} else if (t->opcode() == spv::Op::OpTypeStruct) {
				if (!xfbNonInterfaceStructs.insert(t->result_id()).second) { return; }
				for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
					collectXfbNonIface(t->GetSingleWordInOperand(m), depth + 1u);
				}
			}
		};
		for (Instruction& gv : module->types_values()) {
			if (gv.opcode() != spv::Op::OpVariable) { continue; }
			auto gsc = static_cast<spv::StorageClass>(gv.GetSingleWordInOperand(0));
			if (gsc == spv::StorageClass::Input || gsc == spv::StorageClass::Output) { continue; }
			uint32_t pt = pointeeTypeId(ctx, gv.type_id());
			if (pt) { collectXfbNonIface(pt, 0u); }
		}
		// Strip collected XFB/layout decorations from demoted output variables and non-shared structs.
		for (Instruction& a : module->annotations()) {
			uint32_t id = 0; spv::Decoration d;
			bool isMemDeco = false;
			if (a.opcode() == spv::Op::OpDecorate) {
				id = a.GetSingleWordInOperand(0);
				d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(1));
			} else if (a.opcode() == spv::Op::OpMemberDecorate) {
				isMemDeco = true;
				id = a.GetSingleWordInOperand(0);
				d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(2));
				if (id != glOutStruct && !xfbUserStructs.count(id)) { continue; }
			} else { continue; }
			if (d != spv::Decoration::XfbBuffer && d != spv::Decoration::XfbStride &&
				d != spv::Decoration::Offset && d != spv::Decoration::MatrixStride &&
				d != spv::Decoration::RowMajor && d != spv::Decoration::ColMajor) { continue; }
			// Preserve explicit layout decorations on structs shared with UBO/SSBO/PushConstant;
			// only strip XfbBuffer/XfbStride so cloneForPrivate still sees explicitLayoutTypes.
			if (isMemDeco && xfbNonInterfaceStructs.count(id) != 0 &&
				d != spv::Decoration::XfbBuffer && d != spv::Decoration::XfbStride) {
				continue;
			}
			bool target = (id == glOutBlockVar || id == glOutStruct || id == standalonePosVar ||
						   id == standalonePsVar || id == standaloneClipOutVar || id == standaloneCullOutVar ||
						   xfbUserStructs.count(id) != 0);
			for (const UserIO& o : userOut) { if (o.var == id) { target = true; break; } }
			if (target) { a.ToNop(); }
		}
		uint32_t totalNonRasterStreamEmits = 0u;
		for (uint32_t s = 0; s < 4; ++s) {
			if (s != cfg.rasterizationStream) { totalNonRasterStreamEmits += streamEmits[s]; }
		}
		if (xfbCaps.empty() || (cfg.rasterSilent && totalNonRasterStreamEmits == 0u)) {
			cfg.hasXfb = false;   // TransformFeedback capability with no captured/emitted outputs: nothing to store.
		} else {
			// Dynamic multi-stream interaction: the runtime's dynamic scan/compact
			// chain assumes every captured buffer holds RASTER-stream records (scratch sizing,
			// prefix ordinals, counter advance all key on the raster stream's counts). A buffer
			// assigned to another stream — reachable via Stream decorations alone, with no stream
			// ops to trip the dyn+multi-stream reject — would get its UNWRITTEN scratch compacted
			// into the app's buffer and its byte counter advanced for records never emitted.
			if (cfg.dynamicEmit) {
				for (uint32_t b = 0; b < 4; ++b) {
					if (xfbStrideLocal[b] && xfbBufStream[b] != cfg.rasterizationStream) {
						err = "GS->mesh: transform-feedback capture from a non-rasterized stream with data-dependent emit counts is not supported";
						return false;
					}
				}
			}
			uint32_t xfbK = (cfg.outputTopology == GSOutputTopology::Points) ? 1
						  : (cfg.outputTopology == GSOutputTopology::Lines)  ? 2 : 3;
			cfg.xfbVertsPerOutPrim = xfbK;
			// 1-thread-per-(prim, inv) + scratchless dynamic emit (no +1 scratch slot).
			// Exported xfbRecordsPerInputPrim remains the N-invocation total per input primitive for
			// driver byte accounting; each mesh thread addresses using per-invocation maxP * xfbK.
			cfg.xfbRecordsPerInputPrim = cfg.invocations * cfg.maxPrimitives * xfbK;
			for (uint32_t b = 0; b < 4; ++b) { cfg.xfbStrides[b] = xfbStrideLocal[b]; }
			// Transform feedback: per-stream record counts + per-buffer streams. The raster
			// stream's slot is the staged path's records; a non-rasterized stream is points-only
			// (multi-stream class), so its records are its emit count × invocations. The runtime
			// accounts each buffer by ITS stream's records.
			for (uint32_t b = 0; b < 4; ++b) { cfg.xfbBufferStream[b] = xfbBufStream[b]; }
			for (uint32_t s = 0; s < 4; ++s) {
				cfg.xfbStreamRecordsPerInputPrim[s] = (s == cfg.rasterizationStream)
					? cfg.xfbRecordsPerInputPrim
					: cfg.invocations * streamEmits[s];
			}
		}
	}

	// --- gl_PerVertex member-access validation (+ CullPrimitiveEXT / ClipDistance) ---
	// gl_in: gl_Position, gl_PointSize, gl_ClipDistance and gl_CullDistance reads are fed from the
	// input SSBO record (the feeder keeps the matching VS outputs unmasked); any other member read
	// would silently read a never-written Private proxy, so reject.
	// gl_out: gl_Position stores are snapshotted at EmitVertex; gl_ClipDistance stores are
	// snapshotted into the mesh per-vertex ClipDistance output (member 2 -> hardware clip planes);
	// gl_PointSize stores are snapshotted into the mesh per-vertex PointSize output (member 1 ->
	// [[point_size]], drives point-primitive raster size); gl_CullDistance stores feed the
	// per-primitive CullPrimitiveEXT emission below (correct Vulkan cull semantics).
	int32_t  inPosMember = glInStruct ? structMemberBuiltinIndex(glInStruct, spv::BuiltIn::Position) : -1;
	int32_t  outPosMember = glOutStruct ? structMemberBuiltinIndex(glOutStruct, spv::BuiltIn::Position) : -1;
	auto isVec4FloatMember = [&](uint32_t structId, int32_t member) -> bool {
		Instruction* st = dum->GetDef(structId);
		if (!st || member < 0 || static_cast<uint32_t>(member) >= st->NumInOperands()) { return false; }
		Instruction* mt = dum->GetDef(st->GetSingleWordInOperand(static_cast<uint32_t>(member)));
		if (!mt || mt->opcode() != spv::Op::OpTypeVector || mt->GetSingleWordInOperand(1) != 4) { return false; }
		Instruction* ct = dum->GetDef(mt->GetSingleWordInOperand(0));
		return ct && ct->opcode() == spv::Op::OpTypeFloat && ct->GetSingleWordInOperand(0) == 32;
	};
	if (inPosMember >= 0 && !isVec4FloatMember(glInStruct, inPosMember)) {
		err = "GS->mesh: gl_in gl_Position member is not a vec4 of 32-bit float"; return false;
	}
	if (outPosMember >= 0 && !isVec4FloatMember(glOutStruct, outPosMember)) {
		err = "GS->mesh: gl_out gl_Position member is not a vec4 of 32-bit float"; return false;
	}
	int32_t  cullMember = -1;    // gl_out CullDistance member index, if (and only if) accessed
	uint32_t cullN = 0;          // its float-array length
	int32_t  clipMember = -1;    // gl_out ClipDistance member index, if (and only if) accessed
	uint32_t clipN = 0;          // its float-array length
	int32_t  psMember = -1;      // gl_out PointSize member index, if (and only if) accessed
	int32_t  inPsMember = -1;    // gl_in PointSize member index, if (and only if) read (plumbed
	                             // through the input record — the feeder captures the VS value)
	int32_t  inClipMember = -1;  // gl_in ClipDistance member index, if (and only if) read (same
	                             // record plumb-through, one scalar record member per element)
	uint32_t inClipN = 0;        // its float-array length
	int32_t  inCullMember = -1;  // gl_in CullDistance member index, if (and only if) read
	uint32_t inCullN = 0;        // its float-array length
	{
		std::string memberErr;
		// Recursive multi-hop SSA chain walker over OpAccessChain / OpInBoundsAccessChain /
		// OpPtrAccessChain / OpInBoundsPtrAccessChain / OpCopyObject / OpPhi / OpSelect.
		auto collectAccessedBlockMembers = [&](uint32_t rootVarId, uint32_t structId, uint32_t initialSkip, bool isOut) {
			std::unordered_set<uint64_t> seen;
			std::function<void(uint32_t, uint32_t)> walk = [&](uint32_t curId, uint32_t remSkip) {
				if (!memberErr.empty()) { return; }
				uint64_t key = (static_cast<uint64_t>(curId) << 4) | (remSkip & 0xFu);
				if (!seen.insert(key).second) { return; }
				std::vector<Instruction*> users;
				dum->ForEachUser(curId, [&](Instruction* u) { users.push_back(u); });
				for (Instruction* u : users) {
					if (!memberErr.empty()) { return; }
					spv::Op op = u->opcode();
					if (op == spv::Op::OpAccessChain || op == spv::Op::OpInBoundsAccessChain ||
						op == spv::Op::OpPtrAccessChain || op == spv::Op::OpInBoundsPtrAccessChain) {
						if (u->NumInOperands() < 1 || u->GetSingleWordInOperand(0) != curId) { continue; }
						uint32_t firstIdx = (op == spv::Op::OpPtrAccessChain || op == spv::Op::OpInBoundsPtrAccessChain) ? 2u : 1u;
						uint32_t numIdx = (u->NumInOperands() > firstIdx) ? (u->NumInOperands() - firstIdx) : 0u;
						if (numIdx <= remSkip) {
							if (u->result_id()) { walk(u->result_id(), remSkip - numIdx); }
							continue;
						}
						Instruction* sel = dum->GetDef(u->GetSingleWordInOperand(firstIdx + remSkip));
						uint32_t mbrIdx = 0;
						if (sel && sel->opcode() == spv::Op::OpConstant) {
							mbrIdx = sel->GetSingleWordInOperand(0);
						} else if (sel && sel->opcode() == spv::Op::OpConstantNull) {
							mbrIdx = 0;
						} else {
							memberErr = "GS->mesh: non-constant gl_PerVertex member selector"; return;
						}
						spv::BuiltIn bi{};
						if (!memberBuiltin(structId, mbrIdx, bi)) {
							memberErr = "GS->mesh: unrecognized gl_PerVertex member access"; return;
						}
						if (bi == spv::BuiltIn::Position) { continue; }
						if (!isOut && bi == spv::BuiltIn::PointSize)    { inPsMember   = (int32_t)mbrIdx; continue; }
						if (!isOut && bi == spv::BuiltIn::ClipDistance) { inClipMember = (int32_t)mbrIdx; continue; }
						if (!isOut && bi == spv::BuiltIn::CullDistance) { inCullMember = (int32_t)mbrIdx; continue; }
						if (isOut  && bi == spv::BuiltIn::CullDistance) { cullMember   = (int32_t)mbrIdx; continue; }
						if (isOut  && bi == spv::BuiltIn::ClipDistance) { clipMember   = (int32_t)mbrIdx; continue; }
						if (isOut  && bi == spv::BuiltIn::PointSize)    { psMember     = (int32_t)mbrIdx; continue; }
						memberErr = isOut
							? "GS->mesh: unsupported gl_out gl_PerVertex member access"
							: "GS->mesh: unsupported gl_in gl_PerVertex member access";
						return;
					} else if (op == spv::Op::OpCopyObject) {
						if (u->NumInOperands() >= 1 && u->GetSingleWordInOperand(0) == curId && u->result_id()) {
							walk(u->result_id(), remSkip);
						}
					} else if (op == spv::Op::OpSelect) {
						if (u->NumInOperands() >= 3 &&
							(u->GetSingleWordInOperand(1) == curId || u->GetSingleWordInOperand(2) == curId) &&
							u->result_id()) {
							walk(u->result_id(), remSkip);
						}
					} else if (op == spv::Op::OpPhi) {
						bool match = false;
						for (uint32_t oi = 0; oi + 1 < u->NumInOperands(); oi += 2) {
							if (u->GetSingleWordInOperand(oi) == curId) { match = true; break; }
						}
						if (match && u->result_id()) { walk(u->result_id(), remSkip); }
					} else if (op == spv::Op::OpLoad || op == spv::Op::OpStore ||
							   op == spv::Op::OpCopyMemory || op == spv::Op::OpCopyMemorySized) {
						memberErr = "GS->mesh: whole-block gl_PerVertex access is not supported";
						return;
					}
				}
			};
			walk(rootVarId, initialSkip);
		};
		if (glInVar) { collectAccessedBlockMembers(glInVar, glInStruct, 1, false); }   // gl_in[i].member -> skip 1 array idx
		// Standalone gl_Position has no output block/members to validate (it is stored whole).
		if (glOutBlockVar) { collectAccessedBlockMembers(glOutBlockVar, glOutStruct, 0, true); }   // gl_out.member -> skip 0
		if ( !memberErr.empty() ) { err = memberErr; return false; }
	}
	if (cullMember >= 0) {
		Instruction* outStruct = dum->GetDef(glOutStruct);
		cullN = outStruct ? floatArrayLen(ctx, outStruct->GetSingleWordInOperand((uint32_t)cullMember)) : 0;
		if ( !cullN ) { err = "GS->mesh: gl_CullDistance member is not a literal-length float array"; return false; }
	}
	if (clipMember >= 0) {
		Instruction* outStruct = dum->GetDef(glOutStruct);
		clipN = outStruct ? floatArrayLen(ctx, outStruct->GetSingleWordInOperand((uint32_t)clipMember)) : 0;
		if ( !clipN ) { err = "GS->mesh: gl_ClipDistance member is not a literal-length float array"; return false; }
	}
	if (psMember >= 0) {
		Instruction* outStruct = dum->GetDef(glOutStruct);
		Instruction* mt = outStruct ? dum->GetDef(outStruct->GetSingleWordInOperand((uint32_t)psMember)) : nullptr;
		if ( !mt || mt->opcode() != spv::Op::OpTypeFloat || mt->GetSingleWordInOperand(0) != 32 ) {
			err = "GS->mesh: gl_PointSize member is not a scalar 32-bit float"; return false;
		}
	}
	if (inPsMember >= 0) {
		Instruction* inStruct = dum->GetDef(glInStruct);
		Instruction* mt = inStruct ? dum->GetDef(inStruct->GetSingleWordInOperand((uint32_t)inPsMember)) : nullptr;
		if ( !mt || mt->opcode() != spv::Op::OpTypeFloat || mt->GetSingleWordInOperand(0) != 32 ) {
			err = "GS->mesh: gl_in gl_PointSize member is not a scalar 32-bit float"; return false;
		}
	}
	if (inClipMember >= 0) {
		Instruction* inStruct = dum->GetDef(glInStruct);
		inClipN = inStruct ? floatArrayLen(ctx, inStruct->GetSingleWordInOperand((uint32_t)inClipMember)) : 0;
		if ( !inClipN ) { err = "GS->mesh: gl_in gl_ClipDistance member is not a literal-length float array"; return false; }
	}
	if (inCullMember >= 0) {
		Instruction* inStruct = dum->GetDef(glInStruct);
		inCullN = inStruct ? floatArrayLen(ctx, inStruct->GetSingleWordInOperand((uint32_t)inCullMember)) : 0;
		if ( !inCullN ) { err = "GS->mesh: gl_in gl_CullDistance member is not a literal-length float array"; return false; }
	}
	// unify block and standalone builtin input/output lengths.
	if (standaloneClipInVar)  { inClipN = std::max(inClipN, standaloneInClipN); }
	if (standaloneCullInVar)  { inCullN = std::max(inCullN, standaloneInCullN); }
	if (standaloneClipOutVar) { clipN   = std::max(clipN,   standaloneOutClipN); }
	if (standaloneCullOutVar) { cullN   = std::max(cullN,   standaloneOutCullN); }
	const bool hasInPs    = (inPsMember >= 0   || standalonePsInVar != 0);
	const bool hasInClip  = (inClipMember >= 0 || standaloneClipInVar != 0);
	const bool hasInCull  = (inCullMember >= 0 || standaloneCullInVar != 0);
	const bool hasOutClip = (clipMember >= 0   || standaloneClipOutVar != 0);
	const bool hasOutCull = (cullMember >= 0   || standaloneCullOutVar != 0);

	// --- synthesize builtins: gl_LocalInvocationIndex (Input uint), gl_WorkGroupID (Input v3uint) ---
	uint32_t glLocalIdx = addVar(ptrT(tUint, spv::StorageClass::Input), spv::StorageClass::Input);
	decorate(glLocalIdx, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::LocalInvocationIndex)});
	uint32_t glWGID = addVar(ptrT(tV3uint, spv::StorageClass::Input), spv::StorageClass::Input);
	decorate(glWGID, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::WorkgroupId)});

	// --- synthesize the input SSBO record via authoritative SPIRVFeederRecordLayout ------------
	// Record = { user inputs sorted by ascending Location..., gl_Position, PointSize, ClipDistance,
	// CullDistance }, exact Metal C++ natural layout matching CompilerMSL::add_interface_block
	// under capture_output_to_buffer = true.
	// Dedicated StorageBuffer-decorated SPIR-V types are synthesized for sVSOut so Private input
	// proxy types are never polluted with Offset / ArrayStride / MatrixStride / ColMajor.
	struct PendingInputRoot {
		uint32_t varId = 0;
		int32_t  blockMember = -1;     // >= 0 for top-level member of a Decoration::Block struct
		int32_t  arrayElemIdx = -1;    // >= 0 for unpacked Component-aliased 1D scalar/vector array element
		uint32_t typeId = 0;
		uint32_t location = 0;
		uint8_t  component = 0;
		bool     isScalarOrVec = false;
		bool     isScalarOrVecArray = false;
		uint32_t arrayElemTypeId = 0;
		uint32_t arrayLen = 0;
		uint32_t elemLocSpan = 1;
		uint32_t outerLen = 0;
		bool     inBlock = false;
	};
	struct RecordRootBinding {
		uint32_t nodeIdx = 0;          // root index in recLayout.nodes
		uint32_t ssboMemberIdx = 0;    // member index in sVSOut
		uint32_t ssboTypeId = 0;       // synthesized StorageBuffer SPIR-V type ID for this member
		std::vector<PendingInputRoot> sources; // 1 for normal root; N children for ComponentVec
	};

	auto isScalarOrVecType = [&](Instruction* t) -> bool {
		return t && (t->opcode() == spv::Op::OpTypeInt ||
		             t->opcode() == spv::Op::OpTypeFloat ||
		             t->opcode() == spv::Op::OpTypeVector);
	};
	auto typeLocSpan = [&](auto&& self, uint32_t tid, uint32_t depth) -> uint32_t {
		if (depth > 32u) { return 0u; }
		Instruction* t = dum->GetDef(tid);
		if (!t) { return 0u; }
		switch (t->opcode()) {
			case spv::Op::OpTypeInt:
			case spv::Op::OpTypeFloat:
				return 1u;
			case spv::Op::OpTypeVector: {
				Instruction* c = dum->GetDef(t->GetSingleWordInOperand(0));
				uint32_t n = t->GetSingleWordInOperand(1);
				bool is64 = c && ((c->opcode() == spv::Op::OpTypeInt && c->GetSingleWordInOperand(0) == 64u) ||
				                  (c->opcode() == spv::Op::OpTypeFloat && c->GetSingleWordInOperand(0) == 64u && !cfg.demoteFp64ToFp32));
				return (is64 && n >= 3u) ? 2u : 1u;
			}
			case spv::Op::OpTypeMatrix:
				return std::max<uint32_t>(t->GetSingleWordInOperand(1), 1u) *
				       self(self, t->GetSingleWordInOperand(0), depth + 1u);
			case spv::Op::OpTypeArray: {
				uint32_t len = 0;
				if (!arrayLength(t, len)) { return 1u; }
				return len * self(self, t->GetSingleWordInOperand(0), depth + 1u);
			}
			case spv::Op::OpTypeStruct: {
				uint32_t total = 0;
				for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
					total += self(self, t->GetSingleWordInOperand(m), depth + 1u);
				}
				return total;
			}
			default:
				return 1u;
		}
	};

	std::vector<PendingInputRoot> rawInRoots;
	auto pushRawInputRoot = [&](uint32_t varId, int32_t blkMbr, uint32_t typeId,
	                            uint32_t loc, uint32_t comp, uint32_t outerLen, bool inBlock) -> bool {
		Instruction* pt = dum->GetDef(typeId);
		if (!pt) { err = "GS->mesh: user input has an undefined type"; return false; }
		PendingInputRoot pr;
		pr.varId = varId;
		pr.blockMember = blkMbr;
		pr.typeId = typeId;
		pr.location = loc;
		pr.component = static_cast<uint8_t>(comp);
		pr.isScalarOrVec = isScalarOrVecType(pt);
		pr.outerLen = outerLen;
		pr.inBlock = inBlock;
		if (pt->opcode() == spv::Op::OpTypeArray) {
			uint32_t elemId = pt->GetSingleWordInOperand(0);
			Instruction* elemT = dum->GetDef(elemId);
			if (isScalarOrVecType(elemT)) {
				uint32_t len = 0;
				if (!arrayLength(pt, len)) {
					err = "GS->mesh: user input array has a non-literal or zero length";
					return false;
				}
				pr.isScalarOrVecArray = true;
				pr.arrayElemTypeId = elemId;
				pr.arrayLen = len;
				pr.elemLocSpan = std::max<uint32_t>(typeLocSpan(typeLocSpan, elemId, 0u), 1u);
			}
		}
		rawInRoots.push_back(pr);
		return true;
	};

	for (const UserIO& in : userIn) {
		Instruction* et = dum->GetDef(in.elemType);
		if (!et) { err = "GS->mesh: user input has an undefined type"; return false; }
		uint32_t varLoc = 0;
		bool varHasLoc = varLocation(in.var, varLoc);
		// Mirror CompilerMSL::add_variable_to_interface_block: a non-arrayed Decoration::Block
		// struct (the GS input block `in Blk { ... } blk[];` after peeling the outer [IVP] array)
		// flattens its top-level members as independent Location roots in main0_out.
		if (et->opcode() == spv::Op::OpTypeStruct && typeHasBlockDeco(in.elemType) && et->NumInOperands() > 0) {
			uint32_t nextLoc = varLoc;
			bool anyMemberLoc = false;
			for (uint32_t m = 0; m < et->NumInOperands(); ++m) {
				spv::BuiltIn mBi{};
				if (memberBuiltin(in.elemType, m, mBi)) { continue; }
				uint32_t mLoc = 0;
				if (memberLocation(in.elemType, m, mLoc)) {
					nextLoc = mLoc;
					anyMemberLoc = true;
				} else if (!varHasLoc && !anyMemberLoc) {
					continue;
				}
				uint32_t mComp = 0;
				memberComponent(in.elemType, m, mComp);
				uint32_t mTypeId = et->GetSingleWordInOperand(m);
				if (!pushRawInputRoot(in.var, static_cast<int32_t>(m), mTypeId, nextLoc, mComp, in.outerLen, true)) {
					return false;
				}
				nextLoc += typeLocSpan(typeLocSpan, mTypeId, 0u);
			}
		} else {
			if (!pushRawInputRoot(in.var, -1, in.elemType, varLoc, in.component, in.outerLen, false)) {
				return false;
			}
		}
	}

	// Match CompilerMSL::add_component_variable_to_interface_block (spirv_msl.cpp:5054):
	// expand 1D scalar/vector arrays when Component != 0 or start-location aliased with a
	// non-zero Component variable.
	std::unordered_set<uint32_t> locHasNonZeroComp;
	constexpr uint32_t kMaxExpandInputArr = 1024u;
	for (const auto& pr : rawInRoots) {
		if (pr.component == 0u) { continue; }
		if (pr.isScalarOrVecArray && pr.arrayLen <= kMaxExpandInputArr) {
			for (uint32_t e = 0; e < pr.arrayLen; ++e) {
				locHasNonZeroComp.insert(pr.location + e * pr.elemLocSpan);
			}
		} else {
			uint32_t span = std::max<uint32_t>(typeLocSpan(typeLocSpan, pr.typeId, 0u), 1u);
			uint32_t markSpan = std::min<uint32_t>(span, kMaxExpandInputArr);
			for (uint32_t e = 0; e < markSpan; ++e) {
				locHasNonZeroComp.insert(pr.location + e);
			}
		}
	}

	std::map<uint32_t, std::vector<PendingInputRoot>> rootsByLoc;
	for (const auto& pr : rawInRoots) {
		bool shouldExpand = false;
		if (pr.isScalarOrVecArray) {
			shouldExpand = (pr.component != 0u) || (locHasNonZeroComp.count(pr.location) != 0u);
		}
		if (shouldExpand) {
			if (pr.arrayLen > kMaxExpandInputArr) {
				err = "GS->mesh: Component-aliased input array length exceeds limit";
				return false;
			}
			for (uint32_t e = 0; e < pr.arrayLen; ++e) {
				PendingInputRoot elem = pr;
				elem.arrayElemIdx = static_cast<int32_t>(e);
				elem.typeId = pr.arrayElemTypeId;
				elem.location = pr.location + e * pr.elemLocSpan;
				elem.isScalarOrVec = true;
				elem.isScalarOrVecArray = false;
				rootsByLoc[elem.location].push_back(elem);
			}
		} else {
			rootsByLoc[pr.location].push_back(pr);
		}
	}

	MVKGSRecordLayout recLayout;
	std::vector<RecordRootBinding> rootBindings;
	auto scalarBitWidth = [](GSRecordScalarKind s) -> uint32_t {
		switch (s) {
			case GSRecordScalarKind::Int8:
			case GSRecordScalarKind::UInt8:   return 8u;
			case GSRecordScalarKind::Float16:
			case GSRecordScalarKind::Int16:
			case GSRecordScalarKind::UInt16:  return 16u;
			case GSRecordScalarKind::Int64:
			case GSRecordScalarKind::UInt64:
			case GSRecordScalarKind::Float64: return 64u;
			default:                          return 32u;
		}
	};
	for (auto& kv : rootsByLoc) {
		auto& grp = kv.second;
		if (grp.size() == 1u && grp[0].component == 0u) {
			uint32_t idx = 0;
			std::string nerr;
			if (!buildGSRecordNodeFromSPIRVType(ctx, grp[0].typeId, cfg.demoteFp64ToFp32,
			                                    grp[0].location, grp[0].component,
			                                    recLayout.nodes, idx, nerr)) {
				err = nerr;
				return false;
			}
			// Metal has no native fp64; refuse Float64 inputs when fp64->fp32 demotion is off.
			if (!cfg.demoteFp64ToFp32) {
				for (size_t ni = idx; ni < recLayout.nodes.size(); ++ni) {
					if (recLayout.nodes[ni].scalar == GSRecordScalarKind::Float64 &&
					    (recLayout.nodes[ni].kind == GSRecordNodeKind::ScalarOrVector ||
					     recLayout.nodes[ni].kind == GSRecordNodeKind::Matrix)) {
						err = (grp[0].inBlock || recLayout.nodes[idx].kind != GSRecordNodeKind::ScalarOrVector)
							? "GS->mesh: 64-bit user input inside an aggregate is not supported"
							: "GS->mesh: 64-bit floating-point (double) user input is not supported without fp64->fp32 demotion";
						return false;
					}
				}
			}
			recLayout.nodes[idx].isRoot = 1u;
			RecordRootBinding rb;
			rb.nodeIdx = idx;
			rb.sources.push_back(grp[0]);
			rootBindings.push_back(std::move(rb));
		} else {
			for (const auto& g : grp) {
				if (!g.isScalarOrVec) {
					err = "GS->mesh: Component-aliased non-scalar/vector geometry input is not supported";
					return false;
				}
			}
			std::sort(grp.begin(), grp.end(), [](const PendingInputRoot& a, const PendingInputRoot& b) {
				return a.component < b.component;
			});
			uint32_t rootIdx = static_cast<uint32_t>(recLayout.nodes.size());
			recLayout.nodes.emplace_back();
			uint32_t firstChild = static_cast<uint32_t>(recLayout.nodes.size());
			recLayout.nodes.resize(firstChild + grp.size());
			uint8_t maxEnd = 1u;
			uint8_t combinedMask = 0u;
			uint32_t baseBits = 0u;
			GSRecordScalarKind baseScalar = GSRecordScalarKind::Float32;
			for (size_t i = 0; i < grp.size(); ++i) {
				uint32_t chIdx = 0;
				std::string nerr;
				std::vector<MVKGSRecordNode> tmpNodes;
				if (!buildGSRecordNodeFromSPIRVType(ctx, grp[i].typeId, cfg.demoteFp64ToFp32,
				                                    grp[i].location, grp[i].component,
				                                    tmpNodes, chIdx, nerr)) {
					err = nerr;
					return false;
				}
				const MVKGSRecordNode& ch = tmpNodes[chIdx];
				uint32_t chBits = scalarBitWidth(ch.scalar);
				if (ch.scalar == GSRecordScalarKind::Float64 && !cfg.demoteFp64ToFp32) {
					err = "GS->mesh: 64-bit floating-point (double) user input is not supported without fp64->fp32 demotion";
					return false;
				}
				if (chBits > 32u || uint32_t(ch.component) + uint32_t(ch.vecWidth) > 4u) {
					err = "GS->mesh: overlapping or out-of-range Location/Component assignment";
					return false;
				}
				if (i == 0) {
					baseScalar = ch.scalar;
					baseBits = chBits;
				} else if (chBits != baseBits) {
					err = "GS->mesh: overlapping or out-of-range Location/Component assignment";
					return false;
				}
				if ((combinedMask & ch.componentMask) != 0u) {
					err = "GS->mesh: overlapping or out-of-range Location/Component assignment";
					return false;
				}
				combinedMask |= ch.componentMask;
				uint8_t end = static_cast<uint8_t>(ch.component + std::max<uint8_t>(ch.vecWidth, 1u));
				if (end > maxEnd) { maxEnd = end; }
				recLayout.nodes[firstChild + i] = ch;
			}
			recLayout.nodes[rootIdx] = MVKGSRecordNode{};
			recLayout.nodes[rootIdx].location = kv.first;
			recLayout.nodes[rootIdx].kind = GSRecordNodeKind::ComponentVec;
			recLayout.nodes[rootIdx].scalar = baseScalar;
			recLayout.nodes[rootIdx].component = 0u;
			recLayout.nodes[rootIdx].vecWidth = std::min<uint8_t>(maxEnd, 4u);
			recLayout.nodes[rootIdx].columns = 1u;
			recLayout.nodes[rootIdx].arrayCount = static_cast<uint32_t>(grp.size());
			recLayout.nodes[rootIdx].firstChild = firstChild;
			recLayout.nodes[rootIdx].componentMask = combinedMask;
			recLayout.nodes[rootIdx].isRoot = 1u;
			RecordRootBinding rb;
			rb.nodeIdx = rootIdx;
			rb.sources = grp;
			rootBindings.push_back(std::move(rb));
		}
	}

	if (hasInPs)   { recLayout.inputBuiltins |= kGSInputBuiltinPointSize; }
	if (hasInClip) { recLayout.inputBuiltins |= kGSInputBuiltinClipDistance; recLayout.clipDistanceCount = inClipN; }
	if (hasInCull) { recLayout.inputBuiltins |= kGSInputBuiltinCullDistance; recLayout.cullDistanceCount = inCullN; }
	if (!finalizeGSFeederRecordLayout(recLayout)) {
		err = "GS->mesh: geometry input record size exceeds interface limit";
		return false;
	}
	cfg.recordNodes = recLayout.nodes;
	cfg.inputBuiltins = recLayout.inputBuiltins;
	cfg.inputClipDistances = recLayout.clipDistanceCount;
	cfg.inputCullDistances = recLayout.cullDistanceCount;
	cfg.inputRecordStride = recLayout.recordStride;

	// Preserve cfg.userInputs (packed location | vecWidth<<16) for gs2mesh CLI `locs=` compatibility.
	std::function<void(uint32_t, uint32_t&)> appendLegacyUserInputs = [&](uint32_t ni, uint32_t& nextLoc) {
		if (ni >= recLayout.nodes.size()) { return; }
		const MVKGSRecordNode& n = recLayout.nodes[ni];
		switch (n.kind) {
			case GSRecordNodeKind::ScalarOrVector: {
				cfg.userInputs.push_back(nextLoc | (uint32_t(n.vecWidth) << 16));
				nextLoc += gsRecordNodeLocationSpan(recLayout.nodes, ni);
				break;
			}
			case GSRecordNodeKind::ComponentVec:
				cfg.userInputs.push_back(n.location | (uint32_t(n.vecWidth) << 16));
				nextLoc = n.location + 1u;
				break;
			case GSRecordNodeKind::Matrix: {
				uint32_t perCol = (scalarBitWidth(n.scalar) == 64u && n.vecWidth >= 3u) ? 2u : 1u;
				for (uint32_t c = 0; c < n.columns; ++c) {
					cfg.userInputs.push_back(nextLoc | (uint32_t(n.vecWidth) << 16));
					nextLoc += perCol;
				}
				break;
			}
			case GSRecordNodeKind::Array:
				for (uint32_t e = 0; e < n.arrayCount; ++e) {
					appendLegacyUserInputs(n.firstChild, nextLoc);
				}
				break;
			case GSRecordNodeKind::Struct:
				for (uint32_t m = 0; m < n.arrayCount; ++m) {
					appendLegacyUserInputs(n.firstChild + m, nextLoc);
				}
				break;
			case GSRecordNodeKind::EmptyStruct1B:
				break;
		}
	};

	auto scalarTypeForRecordKind = [&](GSRecordScalarKind s) -> uint32_t {
		switch (s) {
			case GSRecordScalarKind::Float32: return tFloat;
			case GSRecordScalarKind::Int32:   return tInt;
			case GSRecordScalarKind::UInt32:  return tUint;
			case GSRecordScalarKind::Float16: {
				ensureCapability(spv::Capability::Float16);
				ensureCapability(spv::Capability::StorageBuffer16BitAccess);
				spvtools::opt::analysis::Float ty(16);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::Int16: {
				ensureCapability(spv::Capability::Int16);
				ensureCapability(spv::Capability::StorageBuffer16BitAccess);
				spvtools::opt::analysis::Integer ty(16, true);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::UInt16: {
				ensureCapability(spv::Capability::Int16);
				ensureCapability(spv::Capability::StorageBuffer16BitAccess);
				spvtools::opt::analysis::Integer ty(16, false);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::Int8: {
				ensureCapability(spv::Capability::Int8);
				ensureCapability(spv::Capability::StorageBuffer8BitAccess);
				spvtools::opt::analysis::Integer ty(8, true);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::UInt8: {
				ensureCapability(spv::Capability::Int8);
				ensureCapability(spv::Capability::StorageBuffer8BitAccess);
				spvtools::opt::analysis::Integer ty(8, false);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::Int64: {
				ensureCapability(spv::Capability::Int64);
				spvtools::opt::analysis::Integer ty(64, true);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::UInt64: {
				ensureCapability(spv::Capability::Int64);
				spvtools::opt::analysis::Integer ty(64, false);
				return tm->GetTypeInstruction(&ty);
			}
			case GSRecordScalarKind::Float64: {
				ensureCapability(spv::Capability::Float64);
				spvtools::opt::analysis::Float ty(64);
				return tm->GetTypeInstruction(&ty);
			}
		}
		return tFloat;
	};
	auto unwrapMatrixNode = [&](uint32_t ni) -> const MVKGSRecordNode* {
		uint32_t cur = ni;
		for (uint32_t d = 0; d < 32u && cur < recLayout.nodes.size(); ++d) {
			const MVKGSRecordNode& n = recLayout.nodes[cur];
			if (n.kind == GSRecordNodeKind::Matrix) { return &n; }
			if (n.kind == GSRecordNodeKind::Array)  { cur = n.firstChild; continue; }
			return nullptr;
		}
		return nullptr;
	};
	std::function<uint32_t(uint32_t)> buildSSBOTypeForNode = [&](uint32_t ni) -> uint32_t {
		const MVKGSRecordNode& n = recLayout.nodes[ni];
		switch (n.kind) {
			case GSRecordNodeKind::ScalarOrVector:
			case GSRecordNodeKind::ComponentVec: {
				uint32_t st = scalarTypeForRecordKind(n.scalar);
				return (n.vecWidth > 1u) ? vecT(st, n.vecWidth) : st;
			}
			case GSRecordNodeKind::Matrix: {
				uint32_t st = scalarTypeForRecordKind(n.scalar);
				uint32_t colT = vecT(st, n.vecWidth);
				spvtools::opt::analysis::Matrix matTy(tm->GetType(colT), n.columns);
				return tm->GetTypeInstruction(&matTy);
			}
			case GSRecordNodeKind::Array: {
				uint32_t elemT = buildSSBOTypeForNode(n.firstChild);
				uint32_t arrT = addType(spv::Op::OpTypeArray, {idOp(elemT), idOp(uintC(n.arrayCount))});
				uint32_t es = recLayout.nodes[n.firstChild].byteSize;
				uint32_t ea = std::max<uint32_t>(recLayout.nodes[n.firstChild].byteAlign, 1u);
				uint32_t arrStride = (es + ea - 1u) & ~(ea - 1u);
				decorate(arrT, spv::Decoration::ArrayStride, {arrStride});
				return arrT;
			}
			case GSRecordNodeKind::EmptyStruct1B:
				// Metal C++ empty struct occupies 1 B (align 1); emit a 1-byte uchar slot in sVSOut.
				ensureCapability(spv::Capability::StorageBuffer8BitAccess);
				return scalarTypeForRecordKind(GSRecordScalarKind::UInt8);
			case GSRecordNodeKind::Struct: {
				Instruction::OperandList mOps;
				mOps.reserve(n.arrayCount);
				for (uint32_t m = 0; m < n.arrayCount; ++m) {
					mOps.push_back(idOp(buildSSBOTypeForNode(n.firstChild + m)));
				}
				uint32_t stId = addType(spv::Op::OpTypeStruct, std::move(mOps));
				for (uint32_t m = 0; m < n.arrayCount; ++m) {
					uint32_t chIdx = n.firstChild + m;
					decorateMember(stId, m, spv::Decoration::Offset, {recLayout.nodes[chIdx].byteOffset});
					if (const MVKGSRecordNode* mat = unwrapMatrixNode(chIdx)) {
						uint32_t colSz = 0; uint8_t colAl = 4;
						gsRecordScalarSizeAlign(mat->scalar, mat->vecWidth, colSz, colAl);
						uint32_t colStride = (colSz + colAl - 1u) & ~(colAl - 1u);
						decorateMember(stId, m, spv::Decoration::ColMajor, {});
						decorateMember(stId, m, spv::Decoration::MatrixStride, {colStride});
					}
				}
				return stId;
			}
		}
		return tFloat;
	};

	std::vector<uint32_t> recordMembers;
	std::vector<uint32_t> recordOffsets;
	std::vector<const MVKGSRecordNode*> recordMatrixDecos;
	// rootsByLoc iterated in ascending Location order, matching finalizeGSFeederRecordLayout.
	for (auto& rb : rootBindings) {
		const MVKGSRecordNode& rn = recLayout.nodes[rb.nodeIdx];
		rb.ssboMemberIdx = static_cast<uint32_t>(recordMembers.size());
		rb.ssboTypeId = buildSSBOTypeForNode(rb.nodeIdx);
		recordMembers.push_back(rb.ssboTypeId);
		recordOffsets.push_back(rn.byteOffset);
		recordMatrixDecos.push_back(unwrapMatrixNode(rb.nodeIdx));
		uint32_t legacyLoc = rn.location;
		appendLegacyUserInputs(rb.nodeIdx, legacyLoc);
	}
	const uint32_t posMember = static_cast<uint32_t>(recordMembers.size());
	recordMembers.push_back(tV4float);
	recordOffsets.push_back(recLayout.posOffset);
	recordMatrixDecos.push_back(nullptr);
	int32_t psRecMember = -1;
	int32_t clipRecMember = -1, cullRecMember = -1;
	if (hasInPs) {
		psRecMember = static_cast<int32_t>(recordMembers.size());
		recordMembers.push_back(tFloat);
		recordOffsets.push_back(recLayout.pointSizeOffset);
		recordMatrixDecos.push_back(nullptr);
	}
	if (hasInClip) {
		clipRecMember = static_cast<int32_t>(recordMembers.size());
		for (uint32_t i = 0; i < inClipN; ++i) {
			recordMembers.push_back(tFloat);
			recordOffsets.push_back(recLayout.clipDistanceOffset + i * 4u);
			recordMatrixDecos.push_back(nullptr);
		}
	}
	if (hasInCull) {
		cullRecMember = static_cast<int32_t>(recordMembers.size());
		for (uint32_t i = 0; i < inCullN; ++i) {
			recordMembers.push_back(tFloat);
			recordOffsets.push_back(recLayout.cullDistanceOffset + i * 4u);
			recordMatrixDecos.push_back(nullptr);
		}
	}
	Instruction::OperandList recOps;
	for (uint32_t m : recordMembers) { recOps.push_back(idOp(m)); }
	uint32_t sVSOut = addType(spv::Op::OpTypeStruct, std::move(recOps));
	{  // Member offsets + matrix decorations + array stride from authoritative MVKGSRecordLayout.
		for (uint32_t i = 0; i < recordMembers.size(); ++i) {
			decorateMember(sVSOut, i, spv::Decoration::Offset, {recordOffsets[i]});
			if (const MVKGSRecordNode* mat = recordMatrixDecos[i]) {
				uint32_t colSz = 0; uint8_t colAl = 4;
				gsRecordScalarSizeAlign(mat->scalar, mat->vecWidth, colSz, colAl);
				uint32_t colStride = (colSz + colAl - 1u) & ~(colAl - 1u);
				decorateMember(sVSOut, i, spv::Decoration::ColMajor, {});
				decorateMember(sVSOut, i, spv::Decoration::MatrixStride, {colStride});
			}
		}
		uint32_t stride = recLayout.recordStride;
		uint32_t rtArr = addType(spv::Op::OpTypeRuntimeArray, {idOp(sVSOut)});
		decorate(rtArr, spv::Decoration::ArrayStride, {stride});
		uint32_t sSSBO = addType(spv::Op::OpTypeStruct, {idOp(rtArr)});
		decorate(sSSBO, spv::Decoration::Block, {});
		decorateMember(sSSBO, 0, spv::Decoration::Offset, {0});
		decorateMember(sSSBO, 0, spv::Decoration::NonWritable, {});
		uint32_t ssboVar = addVar(ptrT(sSSBO, spv::StorageClass::StorageBuffer), spv::StorageClass::StorageBuffer);
		decorate(ssboVar, spv::Decoration::NonWritable, {});
		decorate(ssboVar, spv::Decoration::Restrict, {});
		decorate(ssboVar, spv::Decoration::DescriptorSet, {syntheticSet});
		decorate(ssboVar, spv::Decoration::Binding, {0});

		// --- synthesize params UBO { uint primCount; uint vertsPerInstance; uint flags; uint _pad; } ---
		// 16-byte GSMeshDrawParamsV2 (syntheticSet, binding 1):
		//   word 0 (primCount):        input primitives per draw instance (unmultiplied by N)
		//   word 1 (vertsPerInstance): feeder capture row stride in records
		//   word 2 (flags):            bit 0 = (provokingVertexMode == LAST_VERTEX_EXT)
		//   word 3 (_pad):             0
		uint32_t sParams = addType(spv::Op::OpTypeStruct, {idOp(tUint), idOp(tUint), idOp(tUint), idOp(tUint)});
		decorate(sParams, spv::Decoration::Block, {});
		decorateMember(sParams, 0, spv::Decoration::Offset, {0});
		decorateMember(sParams, 1, spv::Decoration::Offset, {4});
		decorateMember(sParams, 2, spv::Decoration::Offset, {8});
		decorateMember(sParams, 3, spv::Decoration::Offset, {12});
		uint32_t paramsVar = addVar(ptrT(sParams, spv::StorageClass::Uniform), spv::StorageClass::Uniform);
		decorate(paramsVar, spv::Decoration::DescriptorSet, {syntheticSet});
		decorate(paramsVar, spv::Decoration::Binding, {1});

		// --- Transform feedback: synthesize the transform-feedback capture interface -----------
		// params (binding 2) = the tier-A ulong[8] capture-parameter block (params[b] = 64-bit
		// start byte offset, params[4+b] = 64-bit capacity in bytes). Bounds checks and word
		// offsets run in 64-bit unsigned arithmetic with explicit wrap guards (Sec-5) so large
		// offsets or pOrd*stride products can never wrap modulo 2^32 and write out of bounds.
		uint32_t xfbParamsVar = 0, xfbFn = 0, xfbFnVoidTy = 0, xfbCountsVar = 0;
		uint32_t xfbBufVar[4] = {};
		uint32_t xfbStreamFn[4] = {};   // direct store helpers for non-rasterized streams
		std::vector<uint32_t> xfbStageVar(xfbCaps.size(), 0);
		if (cfg.hasXfb) {
			ensureCapability(spv::Capability::Int64);
			spvtools::opt::analysis::Integer ulongTy(64, false);
			uint32_t tUlong = tm->GetTypeInstruction(&ulongTy);
			auto ulongC = [&](uint64_t v) -> uint32_t {
				const auto* c = cm->GetConstant(tm->GetType(tUlong),
												{static_cast<uint32_t>(v & 0xFFFFFFFFull),
												 static_cast<uint32_t>(v >> 32)});
				return cm->GetDefiningInstruction(c)->result_id();
			};
			uint32_t arrU8 = addType(spv::Op::OpTypeArray, {idOp(tUlong), idOp(uintC(8))});
			decorate(arrU8, spv::Decoration::ArrayStride, {8});
			uint32_t sXfbParams = addType(spv::Op::OpTypeStruct, {idOp(arrU8)});
			decorate(sXfbParams, spv::Decoration::Block, {});
			decorateMember(sXfbParams, 0, spv::Decoration::Offset, {0});
			decorateMember(sXfbParams, 0, spv::Decoration::NonWritable, {});
			xfbParamsVar = addVar(ptrT(sXfbParams, spv::StorageClass::StorageBuffer), spv::StorageClass::StorageBuffer);
			decorate(xfbParamsVar, spv::Decoration::NonWritable, {});
			decorate(xfbParamsVar, spv::Decoration::DescriptorSet, {syntheticSet});
			decorate(xfbParamsVar, spv::Decoration::Binding, {2});
			uint32_t rtU = addType(spv::Op::OpTypeRuntimeArray, {idOp(tUint)});
			decorate(rtU, spv::Decoration::ArrayStride, {4});
			uint32_t sXfbBuf = addType(spv::Op::OpTypeStruct, {idOp(rtU)});
			decorate(sXfbBuf, spv::Decoration::Block, {});
			decorateMember(sXfbBuf, 0, spv::Decoration::Offset, {0});
			bool any16BitXfb = false;
			for (uint32_t b = 0; b < 4; ++b) { if (xfbStrideLocal[b] && xfbBufUses16Bit[b]) { any16BitXfb = true; } }
			uint32_t tUshort = 0, sXfbBuf16 = 0;
			if (any16BitXfb) {
				ensureCapability(spv::Capability::Int16);
				ensureCapability(spv::Capability::StorageBuffer16BitAccess);
				spvtools::opt::analysis::Integer ushortTy(16, false);
				tUshort = tm->GetTypeInstruction(&ushortTy);
				uint32_t rtU16 = addType(spv::Op::OpTypeRuntimeArray, {idOp(tUshort)});
				decorate(rtU16, spv::Decoration::ArrayStride, {2});
				sXfbBuf16 = addType(spv::Op::OpTypeStruct, {idOp(rtU16)});
				decorate(sXfbBuf16, spv::Decoration::Block, {});
				decorateMember(sXfbBuf16, 0, spv::Decoration::Offset, {0});
			}
			for (uint32_t b = 0; b < 4; ++b) {
				if ( !xfbStrideLocal[b] ) { continue; }
				uint32_t bufStructTy = xfbBufUses16Bit[b] ? sXfbBuf16 : sXfbBuf;
				xfbBufVar[b] = addVar(ptrT(bufStructTy, spv::StorageClass::StorageBuffer), spv::StorageClass::StorageBuffer);
				decorate(xfbBufVar[b], spv::Decoration::Restrict, {});
				decorate(xfbBufVar[b], spv::Decoration::DescriptorSet, {syntheticSet});
				decorate(xfbBufVar[b], spv::Decoration::Binding, {3 + b});
			}
			// Transform feedback: the per-thread emitted-primitive count SSBO
			// (binding 7) — each live thread stores its final pe at counts[wgY*totalWork + gid] on
			// function return; the runtime's post-draw prefix scan turns these into gapless record
			// bases for the compaction pass. Same writable runtime-array-of-uint block shape as a
			// capture buffer, so the type is shared.
			if (dyn) {
				xfbCountsVar = addVar(ptrT(sXfbBuf, spv::StorageClass::StorageBuffer), spv::StorageClass::StorageBuffer);
				decorate(xfbCountsVar, spv::Decoration::Restrict, {});
				decorate(xfbCountsVar, spv::Decoration::DescriptorSet, {syntheticSet});
				decorate(xfbCountsVar, spv::Decoration::Binding, {7});
			}
			// Per-capture staging: thread-relative Private arrays written at EmitVertex and read at
			// index-emission time — capture is per assembled OUTPUT primitive (a strip repeats
			// shared vertices), the same staging pattern as per-primitive CullPrimitiveEXT. Only the
			// RASTERIZATION stream's captures stage: a non-rasterized stream is points-only,
			// so its records store DIRECTLY at the emit site (no primitive assembly to wait for)
			// and its xfbStageVar slot stays 0.
			for (size_t j = 0; j < xfbCaps.size(); ++j) {
				if (xfbCaps[j].stream != cfg.rasterizationStream) { continue; }
				uint32_t arr = addType(spv::Op::OpTypeArray, {idOp(xfbCaps[j].elemType), idOp(uintC(perThreadV))});
				xfbStageVar[j] = addVar(ptrT(arr, spv::StorageClass::Private), spv::StorageClass::Private);
			}
			// Store-helper generator, shared by the raster stream's staged helper and the non-rasterized
			// non-raster streams' direct helpers. Each helper covers exactly ITS stream's buffers:
			//   staged — void xfbStoreRecord(uint ordinal, uint slot, uint tailRecs): reads the
			//            staged Private arrays at `slot`; tailRecs = records remaining in this
			//            record's PRIMITIVE (K - k), so the per-buffer guard makes a primitive
			//            all-or-nothing (Vulkan forbids capturing partial primitives).
			//   direct — void xfbStoreStreamRecord(uint ordinal): points-only (one record IS one
			//            whole primitive, tail == 1); values load straight from the demoted
			//            Private output variables at the call site.
			auto buildStoreFn = [&](uint32_t stream, bool staged) -> uint32_t {
				spvtools::opt::analysis::Void voidTy;
				xfbFnVoidTy = tm->GetTypeInstruction(&voidTy);
				std::vector<const spvtools::opt::analysis::Type*> paramTys(staged ? 3u : 1u, tm->GetType(tUint));
				spvtools::opt::analysis::Function fnTy(tm->GetType(xfbFnVoidTy), paramTys);
				uint32_t tFn = tm->GetTypeInstruction(&fnTy);
				uint32_t fnId = newId();
				uint32_t pOrd = newId(), pSlot = staged ? newId() : 0, pTail = staged ? newId() : 0;
				auto fnInst = std::make_unique<Instruction>(ctx, spv::Op::OpFunction, xfbFnVoidTy, fnId,
					Instruction::OperandList{Operand(SPV_OPERAND_TYPE_FUNCTION_CONTROL, {0}), idOp(tFn)});
				dum->AnalyzeInstDefUse(fnInst.get());
				auto fnObj = std::make_unique<Function>(std::move(fnInst));
				auto addParam = [&](uint32_t id) {
					auto p = std::make_unique<Instruction>(ctx, spv::Op::OpFunctionParameter, tUint, id,
														   Instruction::OperandList{});
					dum->AnalyzeInstDefUse(p.get());
					fnObj->AddParameter(std::move(p));
				};
				addParam(pOrd);
				if (staged) { addParam(pSlot); addParam(pTail); }
				std::vector<std::unique_ptr<BasicBlock>> blocks;
				auto newBlock = [&]() -> BasicBlock* {
					uint32_t label = newId();
					auto lbl = std::make_unique<Instruction>(ctx, spv::Op::OpLabel, 0, label,
															 std::initializer_list<Operand>{});
					dum->AnalyzeInstDefUse(lbl.get());
					blocks.push_back(std::make_unique<BasicBlock>(std::move(lbl)));
					return blocks.back().get();
				};
				auto appendIn = [&](BasicBlock* bb, spv::Op op, uint32_t tyId, Instruction::OperandList ops) -> uint32_t {
					uint32_t id = tyId ? newId() : 0;
					auto inst = std::make_unique<Instruction>(ctx, op, tyId, id, std::move(ops));
					Instruction* raw = inst.get();
					bb->AddInstruction(std::move(inst));
					dum->AnalyzeInstDefUse(raw);
					return id;
				};
				BasicBlock* cur = newBlock();
				uint32_t ptrParamUL = ptrT(tUlong, spv::StorageClass::StorageBuffer);
				uint32_t pOrd64 = appendIn(cur, spv::Op::OpUConvert, tUlong, {idOp(pOrd)});
				uint32_t pTail64 = staged ? appendIn(cur, spv::Op::OpUConvert, tUlong, {idOp(pTail)}) : 0;
				for (uint32_t b = 0; b < 4; ++b) {
					if ( !xfbStrideLocal[b] || xfbBufStream[b] != stream ) { continue; }
					uint32_t sp      = appendIn(cur, spv::Op::OpAccessChain, ptrParamUL,
												{idOp(xfbParamsVar), idOp(intC(0)), idOp(uintC(b))});
					uint32_t start64 = appendIn(cur, spv::Op::OpLoad, tUlong, {idOp(sp)});
					uint32_t cpp     = appendIn(cur, spv::Op::OpAccessChain, ptrParamUL,
												{idOp(xfbParamsVar), idOp(intC(0)), idOp(uintC(4 + b))});
					uint32_t cap64   = appendIn(cur, spv::Op::OpLoad, tUlong, {idOp(cpp)});
					uint32_t stride64 = ulongC(xfbStrideLocal[b]);
					uint32_t rel64   = appendIn(cur, spv::Op::OpIMul, tUlong, {idOp(pOrd64), idOp(stride64)});
					uint32_t baseB64 = appendIn(cur, spv::Op::OpIAdd, tUlong, {idOp(start64), idOp(rel64)});
					uint32_t noWrap1 = appendIn(cur, spv::Op::OpUGreaterThanEqual, tBool, {idOp(baseB64), idOp(start64)});
					// End of this record's whole PRIMITIVE in this buffer: baseB64 + tailRecs*stride
					// (direct helpers are points-only, so the tail is one record).
					uint32_t tailB64 = staged
						? appendIn(cur, spv::Op::OpIMul, tUlong, {idOp(pTail64), idOp(stride64)})
						: stride64;
					uint32_t endB64  = appendIn(cur, spv::Op::OpIAdd, tUlong, {idOp(baseB64), idOp(tailB64)});
					uint32_t noWrap2 = appendIn(cur, spv::Op::OpUGreaterThanEqual, tBool, {idOp(endB64), idOp(baseB64)});
					uint32_t leCap   = appendIn(cur, spv::Op::OpULessThanEqual, tBool, {idOp(endB64), idOp(cap64)});
					uint32_t ok1     = appendIn(cur, spv::Op::OpLogicalAnd, tBool, {idOp(noWrap1), idOp(noWrap2)});
					uint32_t ok      = appendIn(cur, spv::Op::OpLogicalAnd, tBool, {idOp(ok1), idOp(leCap)});
					uint32_t storeLbl = ctx->TakeNextId(), mergeLbl = ctx->TakeNextId();
					appendIn(cur, spv::Op::OpSelectionMerge, 0,
							 {idOp(mergeLbl), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})});
					appendIn(cur, spv::Op::OpBranchConditional, 0, {idOp(ok), idOp(storeLbl), idOp(mergeLbl)});
					// store block
					{
						auto lbl = std::make_unique<Instruction>(ctx, spv::Op::OpLabel, 0, storeLbl,
																 std::initializer_list<Operand>{});
						dum->AnalyzeInstDefUse(lbl.get());
						blocks.push_back(std::make_unique<BasicBlock>(std::move(lbl)));
						cur = blocks.back().get();
					}
					const bool use16 = xfbBufUses16Bit[b];
					uint32_t unitBase64 = appendIn(cur, spv::Op::OpShiftRightLogical, tUlong,
												   {idOp(baseB64), idOp(ulongC(use16 ? 1 : 2))});
					uint32_t tV2uint = 0, tV2ushort = 0, tV4ushort = 0;
					for (size_t j = 0; j < xfbCaps.size(); ++j) {
						if (xfbCaps[j].buffer != b) { continue; }
						const XfbCaptureOut& cap = xfbCaps[j];
						uint32_t sval;
						if (staged) {
							uint32_t svp = appendIn(cur, spv::Op::OpAccessChain,
													ptrT(cap.elemType, spv::StorageClass::Private),
													{idOp(xfbStageVar[j]), idOp(pSlot)});
							sval = appendIn(cur, spv::Op::OpLoad, cap.elemType, {idOp(svp)});
						} else {
							// Direct non-raster stream: load from demoted Private output variable
							// (supports instanced 1D/2D blocks, members, sub-paths, and RowMajor matrices).
							Instruction::OperandList baseChain{idOp(cap.srcVar)};
							for (int32_t ii : cap.instPath) { baseChain.push_back(idOp(intC(ii))); }
							if (cap.member >= 0) { baseChain.push_back(idOp(intC(cap.member))); }
							for (int32_t si : cap.sub) { baseChain.push_back(idOp(intC(si))); }
							if (cap.rowMajorCols > 0) {
								Instruction* rvT = dum->GetDef(cap.elemType);
								uint32_t scT = rvT->GetSingleWordInOperand(0);
								Instruction::OperandList rowOps;
								for (uint32_t c = 0; c < cap.rowMajorCols; ++c) {
									Instruction::OperandList cc = baseChain;
									cc.push_back(idOp(intC((int32_t)c)));
									cc.push_back(idOp(intC((int32_t)cap.rowMajorRow)));
									uint32_t ep = appendIn(cur, spv::Op::OpAccessChain,
														   ptrT(scT, spv::StorageClass::Private), std::move(cc));
									uint32_t ev = appendIn(cur, spv::Op::OpLoad, scT, {idOp(ep)});
									rowOps.push_back(idOp(ev));
								}
								sval = appendIn(cur, spv::Op::OpCompositeConstruct, cap.elemType, std::move(rowOps));
							} else if (baseChain.size() == 1u) {
								sval = appendIn(cur, spv::Op::OpLoad, cap.elemType, {idOp(cap.srcVar)});
							} else {
								uint32_t sp = appendIn(cur, spv::Op::OpAccessChain,
													   ptrT(cap.elemType, spv::StorageClass::Private), std::move(baseChain));
								sval = appendIn(cur, spv::Op::OpLoad, cap.elemType, {idOp(sp)});
							}
						}
						Instruction* et = dum->GetDef(cap.elemType);
						bool isVec = et && et->opcode() == spv::Op::OpTypeVector;
						uint32_t comps  = isVec ? et->GetSingleWordInOperand(1) : 1;
						uint32_t compTy = isVec ? et->GetSingleWordInOperand(0) : cap.elemType;
						Instruction* ctDef = dum->GetDef(compTy);
						uint32_t compBits = ctDef ? ctDef->GetSingleWordInOperand(0) : 32u;
						auto storeUnit = [&](uint64_t unitOff, uint32_t unitVal, uint32_t unitTy) {
							uint32_t idx64 = appendIn(cur, spv::Op::OpIAdd, tUlong,
													  {idOp(unitBase64), idOp(ulongC(unitOff))});
							uint32_t dp = appendIn(cur, spv::Op::OpAccessChain,
												   ptrT(unitTy, spv::StorageClass::StorageBuffer),
												   {idOp(xfbBufVar[b]), idOp(intC(0)), idOp(idx64)});
							appendIn(cur, spv::Op::OpStore, 0, {idOp(dp), idOp(unitVal)});
						};
						for (uint32_t c = 0; c < comps; ++c) {
							uint32_t comp = isVec
								? appendIn(cur, spv::Op::OpCompositeExtract, compTy, {idOp(sval), litOp(c)})
								: sval;
							if (use16) {
								uint64_t baseHalf = uint64_t(cap.offset / 2u) + uint64_t(c) * (compBits / 16u);
								if (compBits == 16u) {
									uint32_t hw = (compTy == tUshort) ? comp
										: appendIn(cur, spv::Op::OpBitcast, tUshort, {idOp(comp)});
									storeUnit(baseHalf, hw, tUshort);
								} else if (compBits == 32u) {
									if (!tV2ushort) { tV2ushort = vecT(tUshort, 2); }
									uint32_t v2h = appendIn(cur, spv::Op::OpBitcast, tV2ushort, {idOp(comp)});
									uint32_t h0 = appendIn(cur, spv::Op::OpCompositeExtract, tUshort, {idOp(v2h), litOp(0)});
									uint32_t h1 = appendIn(cur, spv::Op::OpCompositeExtract, tUshort, {idOp(v2h), litOp(1)});
									storeUnit(baseHalf + 0u, h0, tUshort);
									storeUnit(baseHalf + 1u, h1, tUshort);
								} else {
									if (!tV4ushort) { tV4ushort = vecT(tUshort, 4); }
									uint32_t v4h = appendIn(cur, spv::Op::OpBitcast, tV4ushort, {idOp(comp)});
									for (uint32_t h = 0; h < 4u; ++h) {
										uint32_t hv = appendIn(cur, spv::Op::OpCompositeExtract, tUshort, {idOp(v4h), litOp(h)});
										storeUnit(baseHalf + h, hv, tUshort);
									}
								}
							} else {
								if (compBits == 64u) {
									if (!tV2uint) { tV2uint = vecT(tUint, 2); }
									uint32_t v2w = appendIn(cur, spv::Op::OpBitcast, tV2uint, {idOp(comp)});
									uint32_t w0 = appendIn(cur, spv::Op::OpCompositeExtract, tUint, {idOp(v2w), litOp(0)});
									uint32_t w1 = appendIn(cur, spv::Op::OpCompositeExtract, tUint, {idOp(v2w), litOp(1)});
									uint64_t baseWord = uint64_t(cap.offset / 4u) + uint64_t(c) * 2u;
									storeUnit(baseWord + 0u, w0, tUint);
									storeUnit(baseWord + 1u, w1, tUint);
								} else {
									uint32_t word = (compTy == tUint) ? comp
										: appendIn(cur, spv::Op::OpBitcast, tUint, {idOp(comp)});
									storeUnit(uint64_t(cap.offset / 4u) + c, word, tUint);
								}
							}
						}
					}
					appendIn(cur, spv::Op::OpBranch, 0, {idOp(mergeLbl)});
					// merge block
					{
						auto lbl = std::make_unique<Instruction>(ctx, spv::Op::OpLabel, 0, mergeLbl,
																 std::initializer_list<Operand>{});
						dum->AnalyzeInstDefUse(lbl.get());
						blocks.push_back(std::make_unique<BasicBlock>(std::move(lbl)));
						cur = blocks.back().get();
					}
				}
				appendIn(cur, spv::Op::OpReturn, 0, {});
				for (auto& bb : blocks) { fnObj->AddBasicBlock(std::move(bb)); }
				fnObj->SetFunctionEnd(std::make_unique<Instruction>(ctx, spv::Op::OpFunctionEnd, 0, 0,
																	Instruction::OperandList{}));
				module->AddFunction(std::move(fnObj));
				return fnId;
			};
			xfbFn = buildStoreFn(cfg.rasterizationStream, true);
			for (uint32_t s = 0; s < 4; ++s) {
				if (s == cfg.rasterizationStream) { continue; }
				for (uint32_t b = 0; b < 4; ++b) {
					if (xfbStrideLocal[b] && xfbBufStream[b] == s) { xfbStreamFn[s] = buildStoreFn(s, false); break; }
				}
			}
		}

		// --- synthesize per-vertex mesh outputs -------------------------------------------------
		// gl_MeshPerVertexEXT { vec4 Position; float PointSize; float[clipN|1] Clip; float[cullN|1] Cull; }
		// The ClipDistance member is sized to the GS's gl_ClipDistance array length (clipN) when the
		// GS writes it, so the stock backend emits `[[clip_distance]] [clipN]` (one hardware clip
		// plane per element); it stays float[1] (declared, unwritten -> no clipping) otherwise.
		// The CullDistance member is likewise sized cullN when the GS writes gl_CullDistance and
		// receives RAW per-vertex copies at EmitVertex — the stock backend emits `[[user(cullN)]]`
		// varyings for it (no hardware cull attribute exists; culling itself stays the per-primitive
		// CullPrimitiveEXT rider), which is what a fragment shader reading gl_CullDistance consumes.
		uint32_t arrFloat1 = addType(spv::Op::OpTypeArray, {idOp(tFloat), idOp(uintC(1))});
		uint32_t clipArrTy = (hasOutClip && clipN > 1)
			? addType(spv::Op::OpTypeArray, {idOp(tFloat), idOp(uintC(clipN))})
			: arrFloat1;
		uint32_t cullArrTy = (hasOutCull && cullN > 1)
			? addType(spv::Op::OpTypeArray, {idOp(tFloat), idOp(uintC(cullN))})
			: arrFloat1;
		// Preserve explicit DecorationInvariant on the GS's BuiltIn::Position output (block member
		// or standalone; decoration groups were already expanded at transform entry).
		bool posInvariant = false;
		for (Instruction& a : module->annotations()) {
			if (a.opcode() == spv::Op::OpDecorate &&
				static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Invariant) {
				uint32_t target = a.GetSingleWordInOperand(0);
				if ((standalonePosVar && target == standalonePosVar) ||
					(glOutBlockVar && target == glOutBlockVar)) {
					posInvariant = true;
					break;
				}
			} else if (a.opcode() == spv::Op::OpMemberDecorate &&
					   glOutStruct && outPosMember >= 0 &&
					   a.GetSingleWordInOperand(0) == glOutStruct &&
					   a.GetSingleWordInOperand(1) == static_cast<uint32_t>(outPosMember) &&
					   static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::Invariant) {
				posInvariant = true;
				break;
			}
		}
		uint32_t sMeshVert = addType(spv::Op::OpTypeStruct, {idOp(tV4float), idOp(tFloat), idOp(clipArrTy), idOp(cullArrTy)});
		decorate(sMeshVert, spv::Decoration::Block, {});
		decorateMember(sMeshVert, 0, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::Position)});
		if (posInvariant) {
			decorateMember(sMeshVert, 0, spv::Decoration::Invariant, {});
		}
		decorateMember(sMeshVert, 1, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::PointSize)});
		decorateMember(sMeshVert, 2, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::ClipDistance)});
		decorateMember(sMeshVert, 3, spv::Decoration::BuiltIn, {static_cast<uint32_t>(spv::BuiltIn::CullDistance)});
		uint32_t arrMeshVert = addType(spv::Op::OpTypeArray, {idOp(sMeshVert), idOp(uintC(B * perThreadV))});
		uint32_t meshVertVar = addVar(ptrT(arrMeshVert, spv::StorageClass::Output), spv::StorageClass::Output);

		// One per-vertex output array PER LEAF (a scalar/vector varying is a single leaf spanning
		// the whole value, so it declares exactly the array it always did). Under demoteFp64ToFp32,
		// scalar double leaves lower to float at the MeshEXT Output boundary (with OpFConvert in
		// emitVertexStores), keeping Private proxies valid double SPIR-V.
		std::vector<std::vector<uint32_t>> outArrVar(userOut.size());
		std::vector<std::vector<uint32_t>> outArrElemTy(userOut.size());
		for (uint32_t j = 0; j < userOut.size(); ++j) {
			outArrVar[j].resize(userOut[j].leaves.size());
			outArrElemTy[j].resize(userOut[j].leaves.size());
			for (uint32_t l = 0; l < userOut[j].leaves.size(); ++l) {
				uint32_t elemT = (cfg.demoteFp64ToFp32 && isScalarDouble(userOut[j].leaves[l].type))
					? tFloat : userOut[j].leaves[l].type;
				outArrElemTy[j][l] = elemT;
				uint32_t arr = addType(spv::Op::OpTypeArray, {idOp(elemT), idOp(uintC(B * perThreadV))});
				outArrVar[j][l] = addVar(ptrT(arr, spv::StorageClass::Output), spv::StorageClass::Output);
				decorate(outArrVar[j][l], spv::Decoration::Location, {userOut[j].leaves[l].location});
				if (userOut[j].leaves[l].component != 0) {
					decorate(outArrVar[j][l], spv::Decoration::Component, {userOut[j].leaves[l].component});
				}
				// propagate interpolation qualifiers and enforce Flat on all integer
				// stage outputs (VUID-StandaloneSpirv-Flat-04744, required for int64/uint64 I/O).
				Instruction* outLeafDef = dum->GetDef(elemT);
				if (outLeafDef && outLeafDef->opcode() == spv::Op::OpTypeVector) {
					outLeafDef = dum->GetDef(outLeafDef->GetSingleWordInOperand(0));
				}
				const bool isIntLeaf = outLeafDef && outLeafDef->opcode() == spv::Op::OpTypeInt;
				const uint32_t im = userOut[j].leaves[l].interpMask;
				if (isIntLeaf || (im & kInterpFlat)) {
					decorate(outArrVar[j][l], spv::Decoration::Flat, {});
				} else {
					if (im & kInterpNoPersp)  { decorate(outArrVar[j][l], spv::Decoration::NoPerspective, {}); }
					if (im & kInterpCentroid) { decorate(outArrVar[j][l], spv::Decoration::Centroid, {}); }
					if (im & kInterpSample)   { decorate(outArrVar[j][l], spv::Decoration::Sample, {}); }
				}
			}
		}

		// primitive index builtin: triangles -> uvec3, lines -> uvec2, points -> uint
		uint32_t idxElem = tUint; spv::BuiltIn idxBuiltin = spv::BuiltIn::PrimitivePointIndicesEXT;
		switch (cfg.outputTopology) {
			case GSOutputTopology::Triangles: idxElem = tV3uint;      idxBuiltin = spv::BuiltIn::PrimitiveTriangleIndicesEXT; break;
			case GSOutputTopology::Lines:     idxElem = vecT(tUint, 2); idxBuiltin = spv::BuiltIn::PrimitiveLineIndicesEXT;     break;
			case GSOutputTopology::Points:    idxElem = tUint;         idxBuiltin = spv::BuiltIn::PrimitivePointIndicesEXT;    break;
		}
		uint32_t arrIdx = addType(spv::Op::OpTypeArray, {idOp(idxElem), idOp(uintC(B * perThreadP))});
		uint32_t primIdxVar = addVar(ptrT(arrIdx, spv::StorageClass::Output), spv::StorageClass::Output);
		decorate(primIdxVar, spv::Decoration::BuiltIn, {static_cast<uint32_t>(idxBuiltin)});

		// --- per-primitive builtin block: CullPrimitiveEXT / Layer / ViewportIndex ----
		// Only synthesized when the GS actually uses one of them, so the existing GS class lowers
		// unchanged. Answer-key shape (verified via glslang + stock spirv-cross at metal4.0): ONE
		// array-of-Block per-primitive output whose members each carry BuiltIn + PerPrimitiveEXT
		// (multiple per-primitive builtin blocks would violate the one-builtin-block-per-interface
		// rule) -> MSL [[primitive_culled]] / [[render_target_array_index]] /
		// [[viewport_array_index]] + set_primitive copy-out.
		//   - CullPrimitiveEXT (bool): computed at index-emission from per-vertex cull staging
		//     (Vulkan cull semantics need ALL of a primitive's vertices — see emitCopy).
		//   - Layer / ViewportIndex (int): the GS writes them per-VERTEX (Vulkan requires every
		//     vertex of a primitive to agree, else undefined), MeshEXT carries them per-PRIMITIVE:
		//     stage the demoted Private value per emitted vertex, commit the PROVOKING (first)
		//     vertex's value at index-emission — a conforming pick under that undefined-ness.
		// All staging is per-thread Private, indexed by the thread-absolute vertex slot
		// (c*maxV + v): with GS instancing the N invocation copies are laid out interleaved, so a
		// per-copy-reused buffer would alias — a thread-global buffer keeps each copy's values
		// disjoint. A thread's primitives reference only its own vertices (no TG sharing).
		uint32_t cullStageVar = 0, layerStageVar = 0, vpStageVar = 0, pidStageVar = 0;
		const uint32_t outIVPTop = (cfg.outputTopology == GSOutputTopology::Triangles) ? 3u
								 : (cfg.outputTopology == GSOutputTopology::Lines)     ? 2u : 1u;
		// on dynamic-emit, per-primitive staging uses a zero-alloca outIVP-slot
		// scalar shift register (1..3 Private scalars per attribute) instead of [maxV] arrays,
		// eliminating multi-KB stack allocas at max_vertices=256 while enabling LAST_VERTEX_EXT.
		std::vector<uint32_t> dynCullWin;   // [slot * cullN + i], slot 0 = oldest (first), outIVP-1 = newest (last)
		std::vector<uint32_t> dynLayerWin;  // [slot]
		std::vector<uint32_t> dynVpWin;     // [slot]
		std::vector<uint32_t> dynPidWin;    // [slot]
		uint32_t meshPrimVar = 0, floatZero = 0;
		int32_t cullPrimMember = -1, layerPrimMember = -1, vpPrimMember = -1, pidPrimMember = -1;
		// Dynamic-emit mode REQUIRES the CullPrimitiveEXT member even when the GS never writes
		// gl_CullDistance: unwritten worst-case primitive slots hold zero index tuples, and a
		// zero-tuple POINT primitive would rasterize whatever vertex slot 0 holds (degenerate
		// triangles/lines rasterize nothing, but relying on that leaves points garbage) — the
		// culled flag is the uniform never-garbage story for all three topologies.
		if (hasOutCull || layerOutVar || vpOutVar || primIdOutVar || dyn) {
			// Staging arrays carry OpConstantNull initializers: a GS may legally EmitVertex before
			// ever writing gl_Layer/gl_ViewportIndex/gl_CullDistance (Vulkan: the value is then
			// undefined for that vertex). Zero-init makes that case deterministic — layer/viewport
			// 0 and cull distance 0.0 (not culled), matching what native drivers surface — instead
			// of committing uninitialized thread-private memory into the per-primitive outputs.
			auto nullConst = [&](uint32_t typeId) -> uint32_t {
				uint32_t id = newId();
				auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, typeId, id,
														  Instruction::OperandList{});
				Instruction* raw = inst.get();
				module->AddGlobalValue(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
				return id;
			};
			auto stagingArray = [&](uint32_t elemType, uint32_t len) -> uint32_t {
				uint32_t arr = addType(spv::Op::OpTypeArray, {idOp(elemType), idOp(uintC(len))});
				return addVar(ptrT(arr, spv::StorageClass::Private), spv::StorageClass::Private, nullConst(arr));
			};
			auto allocScalarWin = [&](std::vector<uint32_t>& win, uint32_t elemType, uint32_t initConst, uint32_t count) {
				win.reserve(count);
				uint32_t pTy = ptrT(elemType, spv::StorageClass::Private);
				for (uint32_t s = 0; s < count; ++s) {
					win.push_back(addVar(pTy, spv::StorageClass::Private, initConst));
				}
			};
			Instruction::OperandList primMemberOps;
			std::vector<spv::BuiltIn> primMemberBuiltins;
			if (hasOutCull || dyn) {
				cullPrimMember = (int32_t)primMemberBuiltins.size();
				primMemberBuiltins.push_back(spv::BuiltIn::CullPrimitiveEXT);
				primMemberOps.push_back(idOp(tBool));
				// The distance staging exists only when the GS actually writes gl_CullDistance;
				// a dynamic-emit GS without it culls purely by the written/unwritten flag.
				if (hasOutCull) {
					floatZero = cm->GetFloatConstId(0.0f);
					if (dyn) {
						allocScalarWin(dynCullWin, tFloat, floatZero, outIVPTop * cullN);
					} else {
						cullStageVar = stagingArray(tFloat, perThreadV * cullN);
					}
				}
			}
			if (layerOutVar) {
				layerPrimMember = (int32_t)primMemberBuiltins.size();
				primMemberBuiltins.push_back(spv::BuiltIn::Layer);
				primMemberOps.push_back(idOp(tInt));
				if (dyn) { allocScalarWin(dynLayerWin, tInt, intC(0), outIVPTop); }
				else     { layerStageVar = stagingArray(tInt, perThreadV); }
			}
			if (vpOutVar) {
				vpPrimMember = (int32_t)primMemberBuiltins.size();
				primMemberBuiltins.push_back(spv::BuiltIn::ViewportIndex);
				primMemberOps.push_back(idOp(tInt));
				if (dyn) { allocScalarWin(dynVpWin, tInt, intC(0), outIVPTop); }
				else     { vpStageVar = stagingArray(tInt, perThreadV); }
			}
			if (primIdOutVar) {
				pidPrimMember = (int32_t)primMemberBuiltins.size();
				primMemberBuiltins.push_back(spv::BuiltIn::PrimitiveId);
				primMemberOps.push_back(idOp(tInt));
				if (dyn) { allocScalarWin(dynPidWin, tInt, intC(0), outIVPTop); }
				else     { pidStageVar = stagingArray(tInt, perThreadV); }
			}
			uint32_t sMeshPrim = addType(spv::Op::OpTypeStruct, std::move(primMemberOps));
			decorate(sMeshPrim, spv::Decoration::Block, {});
			for (uint32_t m = 0; m < primMemberBuiltins.size(); ++m) {
				decorateMember(sMeshPrim, m, spv::Decoration::BuiltIn, {static_cast<uint32_t>(primMemberBuiltins[m])});
				decorateMember(sMeshPrim, m, spv::Decoration::PerPrimitiveEXT, {});
			}
			uint32_t arrMeshPrim = addType(spv::Op::OpTypeArray, {idOp(sMeshPrim), idOp(uintC(B * perThreadP))});
			meshPrimVar = addVar(ptrT(arrMeshPrim, spv::StorageClass::Output), spv::StorageClass::Output);
		}
		// Value types of the layer/viewport source vars (loop-invariant across every emit site;
		// demotion below only flips the pointer's storage class, never the pointee).
		const uint32_t layerSrcType = layerOutVar  ? pointeeTypeId(ctx, dum->GetDef(layerOutVar)->type_id())  : 0;
		const uint32_t vpSrcType    = vpOutVar     ? pointeeTypeId(ctx, dum->GetDef(vpOutVar)->type_id())     : 0;
		const uint32_t pidSrcType   = primIdOutVar ? pointeeTypeId(ctx, dum->GetDef(primIdOutVar)->type_id()) : 0;

		// --- demote GS input/output variables to Private -----------------------------------------
		std::vector<uint32_t> demoted;
		if (glInVar)          { demoted.push_back(glInVar); }            // absent for compute-in-GS shapes
		if (glOutBlockVar)    { demoted.push_back(glOutBlockVar); }
		if (standalonePosVar)     { demoted.push_back(standalonePosVar); }
		if (standalonePosInVar)   { demoted.push_back(standalonePosInVar); }
		if (standalonePsInVar)    { demoted.push_back(standalonePsInVar); }
		if (standaloneClipInVar)  { demoted.push_back(standaloneClipInVar); }
		if (standaloneCullInVar)  { demoted.push_back(standaloneCullInVar); }
		for (const UserIO& in : userIn)  { demoted.push_back(in.var); }
		for (const UserIO& o  : userOut) { demoted.push_back(o.var); }
		if (primIdInVar) { demoted.push_back(primIdInVar); }   // gl_PrimitiveIDIn -> Private, filled from gid
		if (invIdInVar)  { demoted.push_back(invIdInVar); }    // gl_InvocationID -> Private, filled with the copy index
		if (layerOutVar) { demoted.push_back(layerOutVar); }   // gl_Layer -> Private, staged at EmitVertex
		if (vpOutVar)    { demoted.push_back(vpOutVar); }      // gl_ViewportIndex -> Private, staged at EmitVertex
		if (standalonePsVar)      { demoted.push_back(standalonePsVar); }
		if (standaloneClipOutVar) { demoted.push_back(standaloneClipOutVar); }
		if (standaloneCullOutVar) { demoted.push_back(standaloneCullOutVar); }
		if (primIdOutVar)         { demoted.push_back(primIdOutVar); }
		std::vector<uint32_t> stripTargets = demoted;   // strip var decorations
		if (glInStruct) { stripTargets.push_back(glInStruct); }   // + the gl_PerVertex block decorations
		if (glOutStruct) { stripTargets.push_back(glOutStruct); }   // (standalone Position has no output block)
		// strip interface decorations (Block / Location / Component / interpolation / Xfb)
		// on demoted user interface block OpTypeStruct types not shared with any non-demoted variable
		// (including structs nested inside StorageBuffer / Uniform / PushConstant blocks). If a
		// demoted variable shares an explicit-layout struct/array with a non-demoted variable, clone
		// an undecorated Private twin (bridged via OpCopyLogical) so VUID-StandaloneSpirv-None-10684
		// passes without stripping Offset decorations needed by StorageBuffer/Uniform blocks.
		std::unordered_map<uint32_t, uint32_t> sharedLayoutClones;
		{
			std::unordered_set<uint32_t> nonDemotedStructs;
			std::unordered_set<uint32_t> visitedTypes;
			std::function<void(uint32_t)> collectNonDemotedStructs = [&](uint32_t tid) {
				if (!tid || !visitedTypes.insert(tid).second) { return; }
				Instruction* t = dum->GetDef(tid);
				if (!t) { return; }
				if (t->opcode() == spv::Op::OpTypeArray || t->opcode() == spv::Op::OpTypeRuntimeArray) {
					collectNonDemotedStructs(t->GetSingleWordInOperand(0));
				} else if (t->opcode() == spv::Op::OpTypeStruct) {
					nonDemotedStructs.insert(t->result_id());
					for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
						collectNonDemotedStructs(t->GetSingleWordInOperand(m));
					}
				}
			};
			auto unwrapToStruct = [&](uint32_t tid) -> uint32_t {
				Instruction* t = dum->GetDef(tid);
				while (t && (t->opcode() == spv::Op::OpTypeArray || t->opcode() == spv::Op::OpTypeRuntimeArray)) {
					t = dum->GetDef(t->GetSingleWordInOperand(0));
				}
				return (t && t->opcode() == spv::Op::OpTypeStruct) ? t->result_id() : 0u;
			};
			for (Instruction& gv : module->types_values()) {
				if (gv.opcode() != spv::Op::OpVariable) { continue; }
				auto gsc = static_cast<spv::StorageClass>(gv.GetSingleWordInOperand(0));
				if (gsc == spv::StorageClass::Input || gsc == spv::StorageClass::Output) { continue; }
				uint32_t pt = pointeeTypeId(ctx, gv.type_id());
				if (pt) { collectNonDemotedStructs(pt); }
			}
			std::unordered_set<uint32_t> explicitLayoutTypes;
			for (Instruction& a : module->annotations()) {
				if (a.opcode() == spv::Op::OpDecorate && a.NumInOperands() >= 2) {
					auto d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(1));
					if (d == spv::Decoration::Block || d == spv::Decoration::ArrayStride) {
						explicitLayoutTypes.insert(a.GetSingleWordInOperand(0));
					}
				} else if (a.opcode() == spv::Op::OpMemberDecorate && a.NumInOperands() >= 3) {
					auto d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(2));
					if (d == spv::Decoration::Offset || d == spv::Decoration::MatrixStride ||
						d == spv::Decoration::RowMajor || d == spv::Decoration::ColMajor) {
						explicitLayoutTypes.insert(a.GetSingleWordInOperand(0));
					}
				}
			}
			std::function<bool(uint32_t)> needsPrivateClone = [&](uint32_t tid) -> bool {
				Instruction* t = dum->GetDef(tid);
				if (!t) { return false; }
				if (t->opcode() == spv::Op::OpTypeArray) {
					return explicitLayoutTypes.count(tid) != 0 || needsPrivateClone(t->GetSingleWordInOperand(0));
				}
				if (t->opcode() == spv::Op::OpTypeStruct) {
					if (nonDemotedStructs.count(tid) && explicitLayoutTypes.count(tid)) { return true; }
					for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
						if (needsPrivateClone(t->GetSingleWordInOperand(m))) { return true; }
					}
				}
				return false;
			};
			std::function<uint32_t(uint32_t)> cloneForPrivate = [&](uint32_t tid) -> uint32_t {
				auto it = sharedLayoutClones.find(tid);
				if (it != sharedLayoutClones.end()) { return it->second; }
				if (!needsPrivateClone(tid)) { return tid; }
				Instruction* t = dum->GetDef(tid);
				if (!t) { return tid; }
				auto insertAfterOrig = [&](std::unique_ptr<Instruction> inst) -> Instruction* {
					Instruction* raw = inst.get();
					if (Instruction* nx = t->NextNode()) {
						nx->InsertBefore(std::move(inst));
					} else {
						module->AddType(std::move(inst));
					}
					dum->AnalyzeInstDefUse(raw);
					return raw;
				};
				if (t->opcode() == spv::Op::OpTypeArray) {
					uint32_t elemClone = cloneForPrivate(t->GetSingleWordInOperand(0));
					uint32_t lenId = t->GetSingleWordInOperand(1);
					uint32_t nid = ctx->TakeNextId();
					insertAfterOrig(std::make_unique<Instruction>(
						ctx, spv::Op::OpTypeArray, 0, nid,
						Instruction::OperandList{idOp(elemClone), idOp(lenId)}));
					sharedLayoutClones[tid] = nid;
					return nid;
				}
				if (t->opcode() == spv::Op::OpTypeStruct) {
					Instruction::OperandList ops;
					for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
						ops.push_back(idOp(cloneForPrivate(t->GetSingleWordInOperand(m))));
					}
					uint32_t nid = ctx->TakeNextId();
					insertAfterOrig(std::make_unique<Instruction>(
						ctx, spv::Op::OpTypeStruct, 0, nid, std::move(ops)));
					sharedLayoutClones[tid] = nid;
					return nid;
				}
				return tid;
			};
			for (uint32_t vid : demoted) {
				Instruction* var = dum->GetDef(vid);
				if (!var || var->opcode() != spv::Op::OpVariable) { continue; }
				uint32_t pt = pointeeTypeId(ctx, var->type_id());
				if (pt && needsPrivateClone(pt)) { cloneForPrivate(pt); }
			}
			for (UserIO& in : userIn) {
				auto it = sharedLayoutClones.find(in.elemType);
				if (it != sharedLayoutClones.end()) { in.elemType = it->second; }
			}
			for (UserIO& o : userOut) {
				auto it = sharedLayoutClones.find(o.elemType);
				if (it != sharedLayoutClones.end()) { o.elemType = it->second; }
			}
			auto maybeStripUserBlock = [&](uint32_t elemTypeId) {
				uint32_t sid = unwrapToStruct(elemTypeId);
				if (!sid || nonDemotedStructs.count(sid)) { return; }
				if (std::find(stripTargets.begin(), stripTargets.end(), sid) != stripTargets.end()) { return; }
				bool hasBlockOrInterfaceDeco = false;
				for (Instruction& a : module->annotations()) {
					if (a.opcode() == spv::Op::OpDecorate && a.GetSingleWordInOperand(0) == sid &&
						static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Block) {
						hasBlockOrInterfaceDeco = true; break;
					}
					if (a.opcode() == spv::Op::OpMemberDecorate && a.GetSingleWordInOperand(0) == sid) {
						auto d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(2));
						if (d == spv::Decoration::Location || d == spv::Decoration::Component ||
							d == spv::Decoration::Flat || d == spv::Decoration::NoPerspective ||
							d == spv::Decoration::Centroid || d == spv::Decoration::Sample ||
							d == spv::Decoration::Stream || d == spv::Decoration::XfbBuffer ||
							d == spv::Decoration::XfbStride || d == spv::Decoration::Offset) {
							hasBlockOrInterfaceDeco = true; break;
						}
					}
				}
				if (hasBlockOrInterfaceDeco) { stripTargets.push_back(sid); }
			};
			for (const UserIO& in : userIn)  { maybeStripUserBlock(in.elemType); }
			for (const UserIO& o  : userOut) { maybeStripUserBlock(o.elemType); }
		}

		// Demote variables without in-place OpTypePointer mutation and propagate
		// StorageClass::Private across multi-hop pointer chains / CopyObject / Phi / Select.
		{
			std::string demoteErr;
			if (!demoteVariablesToPrivateWorklist(ctx, demoted, demoteErr,
			                                      sharedLayoutClones.empty() ? nullptr : &sharedLayoutClones)) {
				err = demoteErr;
				return false;
			}
		}
		// strip interface decorations (Location/BuiltIn/Block/Binding/...) from demoted vars + blocks
		auto isStripTarget = [&](uint32_t id) -> bool {
			return std::find(stripTargets.begin(), stripTargets.end(), id) != stripTargets.end();
		};
		for (Instruction& a : module->annotations()) {
			spv::Op op = a.opcode();
			if (op == spv::Op::OpDecorate || op == spv::Op::OpMemberDecorate) {
				if (a.NumInOperands() >= 1 && isStripTarget(a.GetSingleWordInOperand(0))) { a.ToNop(); }
			} else if (op == spv::Op::OpGroupDecorate) {
				if (a.NumInOperands() < 1) { continue; }
				bool removed = false;
				Instruction::OperandList kept;
				kept.push_back(a.GetInOperand(0));
				for (uint32_t oi = 1; oi < a.NumInOperands(); ++oi) {
					if (isStripTarget(a.GetSingleWordInOperand(oi))) {
						removed = true;
					} else {
						kept.push_back(a.GetInOperand(oi));
					}
				}
				if (removed) {
					if (kept.size() > 1) { a.SetInOperands(std::move(kept)); }
					else { a.ToNop(); }
				}
			} else if (op == spv::Op::OpGroupMemberDecorate) {
				if (a.NumInOperands() < 1) { continue; }
				bool removed = false;
				Instruction::OperandList kept;
				kept.push_back(a.GetInOperand(0));
				for (uint32_t oi = 1; oi + 1 < a.NumInOperands(); oi += 2) {
					if (isStripTarget(a.GetSingleWordInOperand(oi))) {
						removed = true;
					} else {
						kept.push_back(a.GetInOperand(oi));
						kept.push_back(a.GetInOperand(oi + 1));
					}
				}
				if (removed) {
					if (kept.size() > 1) { a.SetInOperands(std::move(kept)); }
					else { a.ToNop(); }
				}
			}
		}

		// --- body rewrite -----------------------------------------------------------------------
		Function* fn = findFunction(module, entryFn);
		BasicBlock* entryBlk = fn->entry().get();
		// first non-OpVariable instruction in the entry block (prologue/guard split point)
		Instruction* firstReal = nullptr;
		for (Instruction& i : *entryBlk) {
			if (i.opcode() != spv::Op::OpVariable) { firstReal = &i; break; }
		}
		if ( !firstReal ) { err = "GS->mesh: empty geometry-shader body"; return false; }

		auto insBefore = [&](Instruction* pos, spv::Op op, uint32_t tyId, Instruction::OperandList ops) -> uint32_t {
			uint32_t id = newId();
			auto inst = std::make_unique<Instruction>(ctx, op, tyId, id, std::move(ops));
			Instruction* raw = inst.get();
			pos->InsertBefore(std::move(inst));
			dum->AnalyzeInstDefUse(raw);
			return id;
		};
		auto insVoidBefore = [&](Instruction* pos, spv::Op op, Instruction::OperandList ops) {
			auto inst = std::make_unique<Instruction>(ctx, op, 0, 0, std::move(ops));
			Instruction* raw = inst.get();
			pos->InsertBefore(std::move(inst));
			dum->AnalyzeInstDefUse(raw);
		};

		// prologue-A (unguarded): tid, gid, totalWork (= primCount * N), live, SetMeshOutputsEXT,
		// vb, pb, guard condition (gid >= totalWork).
		uint32_t tidVal   = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(glLocalIdx)});
		uint32_t wgxPtr   = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tUint, spv::StorageClass::Input),
									  {idOp(glWGID), idOp(uintC(0))});
		uint32_t wgxVal   = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(wgxPtr)});
		uint32_t baseVal  = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(wgxVal), idOp(uintC(B))});
		uint32_t gidVal   = insBefore(firstReal, spv::Op::OpIAdd, tUint, {idOp(baseVal), idOp(tidVal)});
		uint32_t cntPtr   = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tUint, spv::StorageClass::Uniform),
									  {idOp(paramsVar), idOp(intC(0))});
		uint32_t cntVal   = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(cntPtr)});
		uint32_t totalWork = cntVal;
		if (N > 1u) {
			uint32_t ovf    = insBefore(firstReal, spv::Op::OpUGreaterThan, tBool,
										{idOp(cntVal), idOp(uintC(UINT32_MAX / N))});
			uint32_t rawTot = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(cntVal), idOp(uintC(N))});
			totalWork       = insBefore(firstReal, spv::Op::OpSelect, tUint,
										{idOp(ovf), idOp(uintC(UINT32_MAX)), idOp(rawTot)});
		}
		uint32_t hasRem   = insBefore(firstReal, spv::Op::OpULessThan, tBool, {idOp(baseVal), idOp(totalWork)});
		uint32_t diffVal  = insBefore(firstReal, spv::Op::OpISub, tUint, {idOp(totalWork), idOp(baseVal)});
		uint32_t remVal   = insBefore(firstReal, spv::Op::OpSelect, tUint, {idOp(hasRem), idOp(diffVal), idOp(uintC(0))});
		uint32_t ltVal    = insBefore(firstReal, spv::Op::OpULessThan, tBool, {idOp(remVal), idOp(uintC(B))});
		uint32_t liveVal  = insBefore(firstReal, spv::Op::OpSelect, tUint, {idOp(ltVal), idOp(remVal), idOp(uintC(B))});
		if (cfg.rasterSilent) {
			// SO-only GS: nothing rasterizes. Sizes stay (0,0) — the floored maxV/maxP exist
			// only so the mesh output arrays are declarable; no slot is ever written or read.
			insVoidBefore(firstReal, spv::Op::OpSetMeshOutputsEXT, {idOp(uintC(0)), idOp(uintC(0))});
		} else {
			uint32_t vCount = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(liveVal), idOp(uintC(perThreadV))});
			uint32_t pCount = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(liveVal), idOp(uintC(perThreadP))});
			insVoidBefore(firstReal, spv::Op::OpSetMeshOutputsEXT, {idOp(vCount), idOp(pCount)});
		}
		uint32_t vbVal    = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(tidVal), idOp(uintC(perThreadV))});
		uint32_t pbVal    = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(tidVal), idOp(uintC(perThreadP))});
		uint32_t condVal  = insBefore(firstReal, spv::Op::OpUGreaterThanEqual, tBool, {idOp(gidVal), idOp(totalWork)});

		// guard: split the block at firstReal; entry -> { return | continue }.
		ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
		uint32_t contId = newId(), retId = newId();
		BasicBlock* contBlk = entryBlk->SplitBasicBlock(ctx, contId, BasicBlock::iterator(firstReal));
		auto retBlk = std::make_unique<BasicBlock>(
			std::make_unique<Instruction>(ctx, spv::Op::OpLabel, 0, retId, std::initializer_list<Operand>{}));
		retBlk->AddInstruction(std::make_unique<Instruction>(ctx, spv::Op::OpReturn, 0, 0, std::initializer_list<Operand>{}));
		fn->InsertBasicBlockAfter(std::move(retBlk), entryBlk);          // order: entry, ret, cont
		entryBlk->AddInstruction(std::make_unique<Instruction>(
			ctx, spv::Op::OpSelectionMerge, 0, 0,
			Instruction::OperandList{idOp(contId), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})}));
		entryBlk->AddInstruction(std::make_unique<Instruction>(
			ctx, spv::Op::OpBranchConditional, 0, 0,
			Instruction::OperandList{idOp(condVal), idOp(retId), idOp(contId)}));

		// prologue-B (guarded): 1 mesh thread executes 1 (primIdx, invIdx) pair where
		// gidVal = primIdx * N + invIdx. Input vertex k of primitive primIdx in instance wgY is
		// verts[wgY*vertsPerInstance + primIdx*IVP + k].
		const uint32_t ivp = cfg.inputVertsPerPrim;
		uint32_t primIdx = gidVal;
		uint32_t invIdx  = uintC(0);
		if (N > 1u) {
			if ((N & (N - 1u)) == 0u) {
				uint32_t shift = 0u;
				while ((1u << shift) < N) { ++shift; }
				primIdx = insBefore(firstReal, spv::Op::OpShiftRightLogical, tUint, {idOp(gidVal), idOp(uintC(shift))});
				if (invIdInVar) {
					invIdx = insBefore(firstReal, spv::Op::OpBitwiseAnd, tUint, {idOp(gidVal), idOp(uintC(N - 1u))});
				}
			} else {
				primIdx = insBefore(firstReal, spv::Op::OpUDiv, tUint, {idOp(gidVal), idOp(uintC(N))});
				if (invIdInVar) {
					invIdx = insBefore(firstReal, spv::Op::OpUMod, tUint, {idOp(gidVal), idOp(uintC(N))});
				}
			}
		}
		uint32_t wgyPtr  = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tUint, spv::StorageClass::Input),
									 {idOp(glWGID), idOp(uintC(1))});
		uint32_t wgyVal  = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(wgyPtr)});
		uint32_t vpiPtr  = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tUint, spv::StorageClass::Uniform),
									 {idOp(paramsVar), idOp(intC(1))});
		uint32_t vpiVal  = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(vpiPtr)});
		uint32_t provLastVal = 0;
		if (cfg.provokingVertexMode == GSProvokingVertexMode::Dynamic) {
			uint32_t flgPtr = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tUint, spv::StorageClass::Uniform),
										{idOp(paramsVar), idOp(intC(2))});
			uint32_t flgVal = insBefore(firstReal, spv::Op::OpLoad, tUint, {idOp(flgPtr)});
			uint32_t flgBit = insBefore(firstReal, spv::Op::OpBitwiseAnd, tUint, {idOp(flgVal), idOp(uintC(1))});
			provLastVal     = insBefore(firstReal, spv::Op::OpINotEqual, tBool, {idOp(flgBit), idOp(uintC(0))});
		}
		uint32_t instBase = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(wgyVal), idOp(vpiVal)});
		uint32_t primBase = (ivp == 1) ? primIdx
			: insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(primIdx), idOp(uintC(ivp))});
		uint32_t gidBase = insBefore(firstReal, spv::Op::OpIAdd, tUint, {idOp(primBase), idOp(instBase)});
		// Transform feedback: each thread's dense instance-major ordinal is
		// xfbThreadOrdVal = wgY * totalWork + gidVal == (wgY*primCount + primIdx)*N + invIdx.
		// Per-invocation record stride is maxP * xfbK (never N-scaled, and zero +1 scratch slot).
		uint32_t xfbRecBaseVal = 0, xfbThreadOrdVal = 0;
		const uint32_t xfbRecsPerInv = cfg.xfbVertsPerOutPrim ? (maxP * cfg.xfbVertsPerOutPrim) : 0u;
		if (xfbFn) {
			uint32_t gp = insBefore(firstReal, spv::Op::OpIMul, tUint, {idOp(wgyVal), idOp(totalWork)});
			xfbThreadOrdVal = insBefore(firstReal, spv::Op::OpIAdd, tUint, {idOp(gp), idOp(gidVal)});
			xfbRecBaseVal = insBefore(firstReal, spv::Op::OpIMul, tUint,
									  {idOp(xfbThreadOrdVal), idOp(uintC(xfbRecsPerInv))});
		}
		// Precompute which userIn variables are actually referenced in the GS body (excluding
		// OpEntryPoint / OpName / OpDecorate) so prologue-B skips dead SSBO loads while keeping
		// sVSOut ABI layout intact.
		std::unordered_set<uint32_t> liveInputVars;
		for (const UserIO& in : userIn) {
			bool used = false;
			dum->ForEachUser(in.var, [&](Instruction* u) {
				if (used) { return; }
				spv::Op op = u->opcode();
				if (op != spv::Op::OpEntryPoint &&
					op != spv::Op::OpName &&
					op != spv::Op::OpMemberName &&
					op != spv::Op::OpDecorate &&
					op != spv::Op::OpMemberDecorate &&
					op != spv::Op::OpDecorateId &&
					op != spv::Op::OpDecorateString &&
					op != spv::Op::OpMemberDecorateString) {
					used = true;
				}
			});
			if (used) { liveInputVars.insert(in.var); }
		}
		for (uint32_t k = 0; k < ivp; ++k) {
			uint32_t idxK = (k == 0) ? gidBase
				: insBefore(firstReal, spv::Op::OpIAdd, tUint, {idOp(gidBase), idOp(uintC(k))});
			if (glInVar && inPosMember >= 0 && k < glInOuterLen) {   // dynamic BuiltIn::Position member index
				uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::StorageBuffer),
										{idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC((int32_t)posMember))});
				uint32_t sv = insBefore(firstReal, spv::Op::OpLoad, tV4float, {idOp(sp)});
				uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Private),
										{idOp(glInVar), idOp(intC((int32_t)k)), idOp(intC(inPosMember))});
				insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
			}
			if (standalonePosInVar && k < standalonePosOuterLen) {
				// Standalone gl_Position input (vkd3d): same record source as gl_in[k].gl_Position,
				// but the destination chain has no member selector — the proxy is array-of-vec4.
				uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::StorageBuffer),
										{idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC((int32_t)posMember))});
				uint32_t sv = insBefore(firstReal, spv::Op::OpLoad, tV4float, {idOp(sp)});
				uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Private),
										{idOp(standalonePosInVar), idOp(intC((int32_t)k))});
				insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
			}
			if (psRecMember >= 0) {
				const bool writeGlPs = (inPsMember >= 0 && k < glInOuterLen);
				const bool writeStandalonePs = (standalonePsInVar != 0 && k < standalonePsOuterLen);
				if (writeGlPs || writeStandalonePs) {
					uint32_t pp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::StorageBuffer),
											{idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC(psRecMember))});
					uint32_t pv = insBefore(firstReal, spv::Op::OpLoad, tFloat, {idOp(pp)});
					if (writeGlPs) {
						uint32_t pd = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
												{idOp(glInVar), idOp(intC((int32_t)k)), idOp(intC(inPsMember))});
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(pd), idOp(pv)});
					}
					if (writeStandalonePs) {
						uint32_t pd = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
												{idOp(standalonePsInVar), idOp(intC((int32_t)k))});
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(pd), idOp(pv)});
					}
				}
			}
			// gl_in[k].gl_ClipDistance[i] / gl_CullDistance[i] (and standalone input arrays)
			auto fillDistArray = [&](int32_t recBase, int32_t proxyMember, uint32_t standaloneArrVar, uint32_t standaloneOuterLen, uint32_t n) {
				const bool writeProxy = (proxyMember >= 0 && k < glInOuterLen);
				const bool writeStandalone = (standaloneArrVar != 0 && k < standaloneOuterLen);
				if (!writeProxy && !writeStandalone) { return; }
				for (uint32_t i = 0; i < n; ++i) {
					uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::StorageBuffer),
											{idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC(recBase + (int32_t)i))});
					uint32_t sv = insBefore(firstReal, spv::Op::OpLoad, tFloat, {idOp(sp)});
					if (writeProxy) {
						uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
												{idOp(glInVar), idOp(intC((int32_t)k)), idOp(intC(proxyMember)), idOp(intC((int32_t)i))});
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
					}
					if (writeStandalone) {
						uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
												{idOp(standaloneArrVar), idOp(intC((int32_t)k)), idOp(intC((int32_t)i))});
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
					}
				}
			};
			if (clipRecMember >= 0) { fillDistArray(clipRecMember, inClipMember, standaloneClipInVar, standaloneClipOuterLen, inClipN); }
			if (cullRecMember >= 0) { fillDistArray(cullRecMember, inCullMember, standaloneCullInVar, standaloneCullOuterLen, inCullN); }
			// Recursive sVSOut -> Private userIn proxy copy via MVKGSRecordLayout:
			// skips declared-but-unread userIn variables with zero body uses (keeping sVSOut ABI
			// intact), unpacks ComponentVec via OpCompositeExtract / OpVectorShuffle, inserts
			// OpFConvert on scalar double under demoteFp64ToFp32, and emits 0 loads for EmptyStruct1B.
			auto varHasBodyUse = [&](uint32_t vid) -> bool {
				return liveInputVars.count(vid) != 0u;
			};
			auto resolvePrivSourceType = [&](const PendingInputRoot& src) -> uint32_t {
				Instruction* vInst = dum->GetDef(src.varId);
				if (!vInst) { return src.typeId; }
				uint32_t arrId = pointeeTypeId(ctx, vInst->type_id());
				Instruction* arrT = arrId ? dum->GetDef(arrId) : nullptr;
				if (!arrT || arrT->opcode() != spv::Op::OpTypeArray) { return src.typeId; }
				uint32_t curT = arrT->GetSingleWordInOperand(0);
				if (src.blockMember >= 0) {
					Instruction* st = dum->GetDef(curT);
					if (st && st->opcode() == spv::Op::OpTypeStruct &&
						static_cast<uint32_t>(src.blockMember) < st->NumInOperands()) {
						curT = st->GetSingleWordInOperand(static_cast<uint32_t>(src.blockMember));
					}
				}
				if (src.arrayElemIdx >= 0) {
					Instruction* at = dum->GetDef(curT);
					if (at && at->opcode() == spv::Op::OpTypeArray) {
						curT = at->GetSingleWordInOperand(0);
					}
				}
				return curT;
			};
			auto convertLoadedVal = [&](uint32_t valId, uint32_t srcTyId, uint32_t dstTyId) -> uint32_t {
				if (srcTyId == dstTyId) { return valId; }
				if (isScalarDouble(dstTyId) && srcTyId == tFloat) {
					return insBefore(firstReal, spv::Op::OpFConvert, dstTyId, {idOp(valId)});
				}
				return insBefore(firstReal, spv::Op::OpBitcast, dstTyId, {idOp(valId)});
			};
			std::function<void(uint32_t, uint32_t, Instruction::OperandList&, uint32_t, Instruction::OperandList&)>
				copyRecordSubtreeToProxy = [&](uint32_t ni, uint32_t ssboTy, Instruction::OperandList& ssboChain,
											   uint32_t privTy, Instruction::OperandList& privChain) {
				const MVKGSRecordNode& n = recLayout.nodes[ni];
				switch (n.kind) {
					case GSRecordNodeKind::EmptyStruct1B:
						return;
					case GSRecordNodeKind::ScalarOrVector: {
						Instruction::OperandList sc = ssboChain;
						uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain,
												ptrT(ssboTy, spv::StorageClass::StorageBuffer), std::move(sc));
						uint32_t sv = insBefore(firstReal, spv::Op::OpLoad, ssboTy, {idOp(sp)});
						sv = convertLoadedVal(sv, ssboTy, privTy);
						Instruction::OperandList dc = privChain;
						uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain,
												ptrT(privTy, spv::StorageClass::Private), std::move(dc));
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
						return;
					}
					case GSRecordNodeKind::Matrix: {
						Instruction* sm = dum->GetDef(ssboTy);
						Instruction* pm = dum->GetDef(privTy);
						if (!sm || !pm) { return; }
						uint32_t sColT = sm->GetSingleWordInOperand(0);
						uint32_t pColT = pm->GetSingleWordInOperand(0);
						for (uint32_t c = 0; c < n.columns; ++c) {
							ssboChain.push_back(idOp(intC(static_cast<int32_t>(c))));
							privChain.push_back(idOp(intC(static_cast<int32_t>(c))));
							Instruction::OperandList sc = ssboChain;
							uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain,
													ptrT(sColT, spv::StorageClass::StorageBuffer), std::move(sc));
							uint32_t sv = insBefore(firstReal, spv::Op::OpLoad, sColT, {idOp(sp)});
							sv = convertLoadedVal(sv, sColT, pColT);
							Instruction::OperandList dc = privChain;
							uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain,
													ptrT(pColT, spv::StorageClass::Private), std::move(dc));
							insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(sv)});
							ssboChain.pop_back();
							privChain.pop_back();
						}
						return;
					}
					case GSRecordNodeKind::Array: {
						Instruction* sa = dum->GetDef(ssboTy);
						Instruction* pa = dum->GetDef(privTy);
						if (!sa || !pa) { return; }
						uint32_t sElT = sa->GetSingleWordInOperand(0);
						uint32_t pElT = pa->GetSingleWordInOperand(0);
						for (uint32_t e = 0; e < n.arrayCount; ++e) {
							ssboChain.push_back(idOp(intC(static_cast<int32_t>(e))));
							privChain.push_back(idOp(intC(static_cast<int32_t>(e))));
							copyRecordSubtreeToProxy(n.firstChild, sElT, ssboChain, pElT, privChain);
							ssboChain.pop_back();
							privChain.pop_back();
						}
						return;
					}
					case GSRecordNodeKind::Struct: {
						Instruction* ss = dum->GetDef(ssboTy);
						Instruction* ps = dum->GetDef(privTy);
						if (!ss || !ps) { return; }
						for (uint32_t m = 0; m < n.arrayCount; ++m) {
							ssboChain.push_back(idOp(intC(static_cast<int32_t>(m))));
							privChain.push_back(idOp(intC(static_cast<int32_t>(m))));
							copyRecordSubtreeToProxy(n.firstChild + m,
													 ss->GetSingleWordInOperand(m), ssboChain,
													 ps->GetSingleWordInOperand(m), privChain);
							ssboChain.pop_back();
							privChain.pop_back();
						}
						return;
					}
					case GSRecordNodeKind::ComponentVec:
						return;
				}
			};
			for (const RecordRootBinding& rb : rootBindings) {
				const MVKGSRecordNode& rn = recLayout.nodes[rb.nodeIdx];
				if (rn.kind == GSRecordNodeKind::EmptyStruct1B) { continue; }
				if (rn.kind == GSRecordNodeKind::ComponentVec) {
					bool anyUsed = false;
					for (const PendingInputRoot& src : rb.sources) {
						if (varHasBodyUse(src.varId) && k < src.outerLen) { anyUsed = true; break; }
					}
					if (!anyUsed) { continue; }
					uint32_t sp = insBefore(firstReal, spv::Op::OpAccessChain,
											ptrT(rb.ssboTypeId, spv::StorageClass::StorageBuffer),
											{idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC(static_cast<int32_t>(rb.ssboMemberIdx)))});
					uint32_t mergedVal = insBefore(firstReal, spv::Op::OpLoad, rb.ssboTypeId, {idOp(sp)});
					uint32_t mergedScalarT = scalarTypeForRecordKind(rn.scalar);
					for (size_t ci = 0; ci < rb.sources.size(); ++ci) {
						const PendingInputRoot& src = rb.sources[ci];
						if (!varHasBodyUse(src.varId) || k >= src.outerLen) { continue; }
						const MVKGSRecordNode& ch = recLayout.nodes[rn.firstChild + ci];
						uint32_t dstTy = resolvePrivSourceType(src);
						uint32_t extracted = mergedVal;
						uint32_t extTy = rb.ssboTypeId;
						if (rn.vecWidth > 1u) {
							if (ch.vecWidth == 1u) {
								extracted = insBefore(firstReal, spv::Op::OpCompositeExtract, mergedScalarT,
													  {idOp(mergedVal), litOp(ch.component)});
								extTy = mergedScalarT;
							} else if (ch.component != 0u || ch.vecWidth != rn.vecWidth) {
								uint32_t subVecT = vecT(mergedScalarT, ch.vecWidth);
								Instruction::OperandList shufOps{idOp(mergedVal), idOp(mergedVal)};
								for (uint32_t c = 0; c < ch.vecWidth; ++c) { shufOps.push_back(litOp(ch.component + c)); }
								extracted = insBefore(firstReal, spv::Op::OpVectorShuffle, subVecT, std::move(shufOps));
								extTy = subVecT;
							}
						}
						uint32_t dstVal = convertLoadedVal(extracted, extTy, dstTy);
						Instruction::OperandList dc{idOp(src.varId), idOp(intC(static_cast<int32_t>(k)))};
						if (src.blockMember >= 0)  { dc.push_back(idOp(intC(src.blockMember))); }
						if (src.arrayElemIdx >= 0) { dc.push_back(idOp(intC(src.arrayElemIdx))); }
						uint32_t dp = insBefore(firstReal, spv::Op::OpAccessChain,
												ptrT(dstTy, spv::StorageClass::Private), std::move(dc));
						insVoidBefore(firstReal, spv::Op::OpStore, {idOp(dp), idOp(dstVal)});
					}
				} else {
					const PendingInputRoot& src = rb.sources[0];
					if (!varHasBodyUse(src.varId) || k >= src.outerLen) { continue; }
					uint32_t privTy = resolvePrivSourceType(src);
					Instruction::OperandList ssboChain{
						idOp(ssboVar), idOp(intC(0)), idOp(idxK), idOp(intC(static_cast<int32_t>(rb.ssboMemberIdx)))};
					Instruction::OperandList privChain{idOp(src.varId), idOp(intC(static_cast<int32_t>(k)))};
					if (src.blockMember >= 0)  { privChain.push_back(idOp(intC(src.blockMember))); }
					if (src.arrayElemIdx >= 0) { privChain.push_back(idOp(intC(src.arrayElemIdx))); }
					copyRecordSubtreeToProxy(rb.nodeIdx, rb.ssboTypeId, ssboChain, privTy, privChain);
				}
			}
		}
		if (primIdInVar) {
			// gl_PrimitiveIDIn = the input primitive index within the draw instance (= primIdx =
			// gidVal / N). Cast to the proxy's integer type.
			uint32_t idType = pointeeTypeId(ctx, dum->GetDef(primIdInVar)->type_id());
			uint32_t idVal = (idType == tUint) ? primIdx
				: insBefore(firstReal, spv::Op::OpBitcast, idType, {idOp(primIdx)});
			insVoidBefore(firstReal, spv::Op::OpStore, {idOp(primIdInVar), idOp(idVal)});
		}
		if (invIdInVar) {
			// gl_InvocationID = this thread's invocation index (= invIdx = gidVal % N, or 0 for N==1).
			// Filled once in prologue-B for both static and dynamic emit (1-thread-per-(prim, inv)).
			uint32_t idType = pointeeTypeId(ctx, dum->GetDef(invIdInVar)->type_id());
			uint32_t cVal = invIdx;
			if (N == 1u) {
				cVal = (idType == tUint) ? uintC(0) : (idType == tInt) ? intC(0)
					: insBefore(firstReal, spv::Op::OpBitcast, idType, {idOp(intC(0))});
			} else if (idType != tUint) {
				cVal = insBefore(firstReal, spv::Op::OpBitcast, idType, {idOp(invIdx)});
			}
			insVoidBefore(firstReal, spv::Op::OpStore, {idOp(invIdInVar), idOp(cVal)});
		}

		// Zero-position constant for modules with no position source (class 2: SO-only /
		// side-effect GS) — created only for that shape, keeping every other module's
		// transformed bytes identical.
		uint32_t nullPosC = 0;
		if (!standalonePosVar && (!glOutBlockVar || outPosMember < 0)) {
			nullPosC = newId();
			auto np = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, tV4float, nullPosC,
													Instruction::OperandList{});
			Instruction* rawNp = np.get();
			module->AddGlobalValue(std::move(np));
			dum->AnalyzeInstDefUse(rawNp);
		}

		// The per-vertex stores every EmitVertex site performs — gl_Position (+ clip-space fixup),
		// user outputs, PointSize/ClipDistance members, and the cull/layer/viewport staging —
		// parameterized on the destination slot ids so the static path (constant-folded slots) and
		// the dynamic-emit path (runtime, select-clamped slots) share one source of truth for the
		// store shapes. `vbv` = absolute mesh-output vertex slot; `stageSlot` = thread-relative
		// staging slot (static: uintC(vBase+v); dynamic: the clamped runtime counter).
		auto emitVertexStores = [&](Instruction* pos, uint32_t vbv, uint32_t stageSlot) {
			// gl_Position (+ the clip-space fixup when enabled: the stock MSL backend's
			// fixup_clipspace is a no-op for MeshEXT modules. The Y-flip is NOT folded here —
			// the stock backend applies flip_vert_y itself in the set_vertex epilogue.)
			// Standalone gl_Position: the (now-demoted, Private) variable holds the whole vec4 — load it
			// directly. Block shape: chase member 0 (Position) of the demoted gl_PerVertex output block.
			// No position source at all (SO-only / side-effect GS, class 2): store zero — the vertex
			// never rasterizes meaningfully, and the store keeps the mesh vertex struct's Position
			// member referenced so the stock backend emits its [[position]] attribute (Metal requires it).
			uint32_t sv;
			if (standalonePosVar) {
				sv = insBefore(pos, spv::Op::OpLoad, tV4float, {idOp(standalonePosVar)});
			} else if (glOutBlockVar && outPosMember >= 0) {
				uint32_t sp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Private),
										{idOp(glOutBlockVar), idOp(intC(outPosMember))});
				sv = insBefore(pos, spv::Op::OpLoad, tV4float, {idOp(sp)});
			} else {
				sv = nullPosC;
			}
			// unified raster-stream XFB staging across all captured shapes
			// (standalone/block builtins, scalars, vectors, ColMajor/RowMajor matrices, multi-dim
			// arrays, nested structs, and 1D/2D instanced blocks). Position takes raw pre-fixup `sv`.
			if (xfbFn) {
				for (size_t j = 0; j < xfbCaps.size(); ++j) {
					if (!xfbStageVar[j]) { continue; }
					const XfbCaptureOut& cap = xfbCaps[j];
					uint32_t cval = 0;
					if (cap.isPos) {
						cval = sv;
					} else {
						Instruction::OperandList baseChain{idOp(cap.srcVar)};
						for (int32_t ii : cap.instPath) { baseChain.push_back(idOp(intC(ii))); }
						if (cap.member >= 0) { baseChain.push_back(idOp(intC(cap.member))); }
						for (int32_t si : cap.sub) { baseChain.push_back(idOp(intC(si))); }
						if (cap.rowMajorCols > 0) {
							Instruction* rvT = dum->GetDef(cap.elemType);
							uint32_t scT = rvT->GetSingleWordInOperand(0);
							Instruction::OperandList rowOps;
							for (uint32_t c = 0; c < cap.rowMajorCols; ++c) {
								Instruction::OperandList cc = baseChain;
								cc.push_back(idOp(intC((int32_t)c)));
								cc.push_back(idOp(intC((int32_t)cap.rowMajorRow)));
								uint32_t ep = insBefore(pos, spv::Op::OpAccessChain,
														ptrT(scT, spv::StorageClass::Private), std::move(cc));
								uint32_t ev = insBefore(pos, spv::Op::OpLoad, scT, {idOp(ep)});
								rowOps.push_back(idOp(ev));
							}
							cval = insBefore(pos, spv::Op::OpCompositeConstruct, cap.elemType, std::move(rowOps));
						} else if (baseChain.size() == 1u) {
							cval = insBefore(pos, spv::Op::OpLoad, cap.elemType, {idOp(cap.srcVar)});
						} else {
							uint32_t sp = insBefore(pos, spv::Op::OpAccessChain,
													ptrT(cap.elemType, spv::StorageClass::Private), std::move(baseChain));
							cval = insBefore(pos, spv::Op::OpLoad, cap.elemType, {idOp(sp)});
						}
					}
					uint32_t d = insBefore(pos, spv::Op::OpAccessChain,
										   ptrT(cap.elemType, spv::StorageClass::Private),
										   {idOp(xfbStageVar[j]), idOp(stageSlot)});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(d), idOp(cval)});
				}
			}
			if (cfg.fixupClipSpace) {
				uint32_t z  = insBefore(pos, spv::Op::OpCompositeExtract, tFloat, {idOp(sv), litOp(2)});
				uint32_t w  = insBefore(pos, spv::Op::OpCompositeExtract, tFloat, {idOp(sv), litOp(3)});
				uint32_t zw = insBefore(pos, spv::Op::OpFAdd, tFloat, {idOp(z), idOp(w)});
				uint32_t hz = insBefore(pos, spv::Op::OpFMul, tFloat, {idOp(zw), idOp(halfF)});
				sv = insBefore(pos, spv::Op::OpCompositeInsert, tV4float, {idOp(hz), idOp(sv), litOp(2)});
			}
			uint32_t dp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Output),
									{idOp(meshVertVar), idOp(vbv), idOp(intC(0))});
			insVoidBefore(pos, spv::Op::OpStore, {idOp(dp), idOp(sv)});
			// user outputs
			for (uint32_t j = 0; j < userOut.size(); ++j) {
				for (uint32_t l = 0; l < userOut[j].leaves.size(); ++l) {
					const IOLeaf& lf = userOut[j].leaves[l];
					uint32_t src = userOut[j].var;
					if ( !lf.path.empty() ) {
						Instruction::OperandList sc{idOp(userOut[j].var)};
						for (int32_t p : lf.path) { sc.push_back(idOp(intC(p))); }
						src = insBefore(pos, spv::Op::OpAccessChain, ptrT(lf.type, spv::StorageClass::Private), std::move(sc));
					}
					uint32_t val = insBefore(pos, spv::Op::OpLoad, lf.type, {idOp(src)});
					uint32_t outElemTy = outArrElemTy[j][l];
					uint32_t storeVal = (outElemTy != lf.type)
						? insBefore(pos, spv::Op::OpFConvert, outElemTy, {idOp(val)})
						: val;
					uint32_t d   = insBefore(pos, spv::Op::OpAccessChain, ptrT(outElemTy, spv::StorageClass::Output),
											 {idOp(outArrVar[j][l]), idOp(vbv)});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(d), idOp(storeVal)});
				}
			}
			// PointSize output: block member or standalone.
			if (psMember >= 0) {
				uint32_t psp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
										 {idOp(glOutBlockVar), idOp(intC(psMember))});
				uint32_t psv = insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(psp)});
				uint32_t pdp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Output),
										 {idOp(meshVertVar), idOp(vbv), idOp(intC(1))});
				insVoidBefore(pos, spv::Op::OpStore, {idOp(pdp), idOp(psv)});
			}
			// ClipDistance output: block member or standalone float[clipN].
			if (hasOutClip) {
				for (uint32_t i = 0; i < clipN; ++i) {
					uint32_t csp = (clipMember >= 0)
						? insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
									{idOp(glOutBlockVar), idOp(intC(clipMember)), idOp(intC((int32_t)i))})
						: insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
									{idOp(standaloneClipOutVar), idOp(intC((int32_t)i))});
					uint32_t csv = insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(csp)});
					uint32_t cdp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Output),
											 {idOp(meshVertVar), idOp(vbv), idOp(intC(2)), idOp(intC((int32_t)i))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(cdp), idOp(csv)});
				}
			}
			// CullDistance output (block member or standalone float[cullN]): raw per-vertex copy.
			auto loadCullDist = [&](uint32_t i) -> uint32_t {
				uint32_t csp = (cullMember >= 0)
					? insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
								{idOp(glOutBlockVar), idOp(intC(cullMember)), idOp(intC((int32_t)i))})
					: insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
								{idOp(standaloneCullOutVar), idOp(intC((int32_t)i))});
				return insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(csp)});
			};
			if (hasOutCull) {
				for (uint32_t i = 0; i < cullN; ++i) {
					uint32_t csv = loadCullDist(i);
					uint32_t cdp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Output),
											 {idOp(meshVertVar), idOp(vbv), idOp(intC(3)), idOp(intC((int32_t)i))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(cdp), idOp(csv)});
				}
			}
			auto stageElem = [&](uint32_t n, uint32_t i) -> uint32_t {
				uint32_t e = (n > 1) ? insBefore(pos, spv::Op::OpIMul, tUint, {idOp(stageSlot), idOp(uintC(n))})
									 : stageSlot;
				if (i > 0) { e = insBefore(pos, spv::Op::OpIAdd, tUint, {idOp(e), idOp(uintC(i))}); }
				return e;
			};
			if (!dynCullWin.empty()) {
				for (uint32_t i = 0; i < cullN; ++i) {
					for (uint32_t s = 0; s + 1u < outIVPTop; ++s) {
						uint32_t shifted = insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(dynCullWin[(s + 1u) * cullN + i])});
						insVoidBefore(pos, spv::Op::OpStore, {idOp(dynCullWin[s * cullN + i]), idOp(shifted)});
					}
					uint32_t usv = loadCullDist(i);
					insVoidBefore(pos, spv::Op::OpStore, {idOp(dynCullWin[(outIVPTop - 1u) * cullN + i]), idOp(usv)});
				}
			} else if (cullStageVar) {
				for (uint32_t i = 0; i < cullN; ++i) {
					uint32_t usv = loadCullDist(i);
					uint32_t udp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
											 {idOp(cullStageVar), idOp(stageElem(cullN, i))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(udp), idOp(usv)});
				}
			}
			// Layer / ViewportIndex / PrimitiveID: snapshot the demoted Private value into
			// per-vertex staging (static: [maxV] array; dynamic: zero-alloca outIVP-slot shift register).
			auto stagePerPrim = [&](uint32_t stageVar, const std::vector<uint32_t>& dynWin,
									uint32_t srcVar, uint32_t srcType) {
				if (!stageVar && dynWin.empty()) { return; }
				uint32_t lsv = insBefore(pos, spv::Op::OpLoad, srcType, {idOp(srcVar)});
				if (srcType != tInt) { lsv = insBefore(pos, spv::Op::OpBitcast, tInt, {idOp(lsv)}); }
				if (!dynWin.empty()) {
					for (uint32_t s = 0; s + 1u < outIVPTop; ++s) {
						uint32_t shifted = insBefore(pos, spv::Op::OpLoad, tInt, {idOp(dynWin[s + 1u])});
						insVoidBefore(pos, spv::Op::OpStore, {idOp(dynWin[s]), idOp(shifted)});
					}
					insVoidBefore(pos, spv::Op::OpStore, {idOp(dynWin[outIVPTop - 1u]), idOp(lsv)});
				} else {
					uint32_t ldp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Private),
											 {idOp(stageVar), idOp(stageElem(1, 0))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(ldp), idOp(lsv)});
				}
			};
			stagePerPrim(layerStageVar, dynLayerWin, layerOutVar, layerSrcType);
			stagePerPrim(vpStageVar,    dynVpWin,    vpOutVar,    vpSrcType);
			stagePerPrim(pidStageVar,   dynPidWin,   primIdOutVar, pidSrcType);
			// Standalone gl_PointSize: snapshot the demoted Private value into the mesh
			// per-vertex PointSize member (member 1) — the standalone sibling of the block
			// psMember path above (mutually exclusive shapes: block vs ESSL standalone).
			if (standalonePsVar) {
				uint32_t psv = insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(standalonePsVar)});
				uint32_t pdp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Output),
										 {idOp(meshVertVar), idOp(vbv), idOp(intC(1))});
				insVoidBefore(pos, spv::Op::OpStore, {idOp(pdp), idOp(psv)});
			}
		};

		// Convert the static-emit path's emit/cut markers in deterministic RPO order (1-thread-per-
		// (prim, inv), so vBase = pBase = 0 and no body cloning is ever performed). Transform feedback
		// residual OpEmitStreamVertex markers (non-rasterized streams, capture-only)
		// become direct per-stream record stores at ordinal xfbThreadOrdVal*streamEmits[s] + site.
		auto emitCopy = [&](const std::vector<Instruction*>& markers, Instruction* exitTerm) {
			uint32_t v = 0, p = 0, stripStart = 0;
			uint32_t streamSite[4] = {};   // per-stream site counter within this invocation
			auto storeIndexTriple = [&](Instruction* pos, std::vector<uint32_t> verts, bool isOddTriStrip) {
				// VK_EXT_provoking_vertex support on static GS outputs.
				// Under First: odd tri strip = {a, c, b} (verts as passed), provoking = verts[0] (first).
				// Under Last:  odd tri strip = {b, a, c} (cyclic shift keeping flipped winding & last=c),
				//              per-prim provoking vertex = last emitted vertex of the primitive.
				// Under Dynamic: OpSelect between First and Last tuples/provoking slots via params.flags & 1.
				const uint32_t firstV = verts.front();
				const uint32_t lastV  = (verts.size() == 3 && isOddTriStrip) ? verts[1] : verts.back();
				std::vector<uint32_t> firstOrder = verts;
				std::vector<uint32_t> lastOrder  = verts;
				if (verts.size() == 3 && isOddTriStrip) {
					// verts came in as {a, c, b} -> lastOrder is {b, a, c}.
					lastOrder = {verts[2], verts[0], verts[1]};
				}
				const bool useDynamicTuple = (cfg.provokingVertexMode == GSProvokingVertexMode::Dynamic) &&
											 (verts.size() == 3 && isOddTriStrip);
				const std::vector<uint32_t>& staticOrder =
					(cfg.provokingVertexMode == GSProvokingVertexMode::Last) ? lastOrder : firstOrder;

				Instruction::OperandList comps;
				std::vector<uint32_t> relSlots;
				relSlots.reserve(verts.size());
				uint32_t lastId = 0;
				for (size_t k = 0; k < verts.size(); ++k) {
					uint32_t relSlot = useDynamicTuple
						? insBefore(pos, spv::Op::OpSelect, tUint,
									{idOp(provLastVal), idOp(uintC(lastOrder[k])), idOp(uintC(firstOrder[k]))})
						: uintC(staticOrder[k]);
					relSlots.push_back(relSlot);
					lastId = insBefore(pos, spv::Op::OpIAdd, tUint, {idOp(vbVal), idOp(relSlot)});
					comps.push_back(idOp(lastId));
				}
				// Points output: the index element is a scalar uint, and OpCompositeConstruct is
				// invalid on scalar result types — store the single computed index directly.
				uint32_t triple = (verts.size() == 1)
					? lastId
					: insBefore(pos, spv::Op::OpCompositeConstruct, idxElem, std::move(comps));
				uint32_t dstIdx = insBefore(pos, spv::Op::OpIAdd, tUint, {idOp(pbVal), idOp(uintC(p))});
				uint32_t dst    = insBefore(pos, spv::Op::OpAccessChain, ptrT(idxElem, spv::StorageClass::Output),
											{idOp(primIdxVar), idOp(dstIdx)});
				insVoidBefore(pos, spv::Op::OpStore, {idOp(dst), idOp(triple)});
				if (cullStageVar) {
					uint32_t orVal = 0;
					for (uint32_t i = 0; i < cullN; ++i) {
						uint32_t andVal = 0;
						for (uint32_t vi : verts) {
							uint32_t sp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tFloat, spv::StorageClass::Private),
													{idOp(cullStageVar), idOp(uintC(vi * cullN + i))});
							uint32_t sv = insBefore(pos, spv::Op::OpLoad, tFloat, {idOp(sp)});
							uint32_t lt = insBefore(pos, spv::Op::OpFOrdLessThan, tBool, {idOp(sv), idOp(floatZero)});
							andVal = andVal ? insBefore(pos, spv::Op::OpLogicalAnd, tBool, {idOp(andVal), idOp(lt)}) : lt;
						}
						orVal = orVal ? insBefore(pos, spv::Op::OpLogicalOr, tBool, {idOp(orVal), idOp(andVal)}) : andVal;
					}
					uint32_t cp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tBool, spv::StorageClass::Output),
											{idOp(meshPrimVar), idOp(dstIdx), idOp(intC(cullPrimMember))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(cp), idOp(orVal)});
				}
				auto commitPerPrim = [&](uint32_t stageVar, int32_t member) {
					if ( !stageVar ) { return; }
					uint32_t sv = 0;
					if (cfg.provokingVertexMode == GSProvokingVertexMode::Dynamic && firstV != lastV) {
						uint32_t spF = insBefore(pos, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Private),
												 {idOp(stageVar), idOp(uintC(firstV))});
						uint32_t svF = insBefore(pos, spv::Op::OpLoad, tInt, {idOp(spF)});
						uint32_t spL = insBefore(pos, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Private),
												 {idOp(stageVar), idOp(uintC(lastV))});
						uint32_t svL = insBefore(pos, spv::Op::OpLoad, tInt, {idOp(spL)});
						sv = insBefore(pos, spv::Op::OpSelect, tInt, {idOp(provLastVal), idOp(svL), idOp(svF)});
					} else {
						uint32_t provSlot = (cfg.provokingVertexMode == GSProvokingVertexMode::Last) ? lastV : firstV;
						uint32_t sp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Private),
												{idOp(stageVar), idOp(uintC(provSlot))});
						sv = insBefore(pos, spv::Op::OpLoad, tInt, {idOp(sp)});
					}
					uint32_t dp = insBefore(pos, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Output),
											{idOp(meshPrimVar), idOp(dstIdx), idOp(intC(member))});
					insVoidBefore(pos, spv::Op::OpStore, {idOp(dp), idOp(sv)});
				};
				commitPerPrim(layerStageVar, layerPrimMember);
				commitPerPrim(vpStageVar, vpPrimMember);
				commitPerPrim(pidStageVar, pidPrimMember);
				if (xfbFn) {
					const uint32_t xfbK = cfg.xfbVertsPerOutPrim;
					for (uint32_t k = 0; k < (uint32_t)relSlots.size(); ++k) {
						uint32_t ord = insBefore(pos, spv::Op::OpIAdd, tUint,
												 {idOp(xfbRecBaseVal), idOp(uintC(p * xfbK + k))});
						insBefore(pos, spv::Op::OpFunctionCall, xfbFnVoidTy,
								  {idOp(xfbFn), idOp(ord), idOp(relSlots[k]), idOp(uintC(xfbK - k))});
					}
				}
				++p;
			};
			auto closeStrip = [&](Instruction* pos, uint32_t startV, uint32_t endV) {
				uint32_t k = endV - startV;  // vertices in the strip
				switch (cfg.outputTopology) {
					case GSOutputTopology::Triangles:
						for (uint32_t t = 0; t + 2 < k; ++t) {
							uint32_t a = startV + t, b = startV + t + 1, c = startV + t + 2;
							bool isOdd = (t & 1u) != 0u;
							storeIndexTriple(pos, isOdd ? std::vector<uint32_t>{a, c, b}
														: std::vector<uint32_t>{a, b, c}, isOdd);
						}
						break;
					case GSOutputTopology::Lines:
						for (uint32_t t = 0; t + 1 < k; ++t) { storeIndexTriple(pos, {startV + t, startV + t + 1}, false); }
						break;
					case GSOutputTopology::Points:
						for (uint32_t t = 0; t < k; ++t) { storeIndexTriple(pos, {startV + t}, false); }
						break;
				}
			};

			for (Instruction* inst : markers) {
				if (inst->opcode() == spv::Op::OpEmitVertex) {
					uint32_t vbv = insBefore(inst, spv::Op::OpIAdd, tUint, {idOp(vbVal), idOp(uintC(v))});
					emitVertexStores(inst, vbv, uintC(v));
					inst->ToNop();
					++v;
				} else if (inst->opcode() == spv::Op::OpEndPrimitive) {
					closeStrip(inst, stripStart, v);
					stripStart = v;
					inst->ToNop();
				} else if (inst->opcode() == spv::Op::OpEmitStreamVertex) {
					// Residual non-raster capture marker (plain constant stream, validated).
					// One record per emit (points-only class); no staging — the helper loads the
					// stream's output variables directly at this site.
					int64_t s64 = plainConstStream(ctx, inst->GetSingleWordInOperand(0));
					uint32_t s = (s64 >= 0 && s64 < 4) ? uint32_t(s64) : 4;   // 4 = invalid: NOP without a store
					if (s < 4) {
						if (xfbStreamFn[s]) {
							uint32_t ord = insBefore(inst, spv::Op::OpIMul, tUint,
													 {idOp(xfbThreadOrdVal), idOp(uintC(streamEmits[s]))});
							ord = insBefore(inst, spv::Op::OpIAdd, tUint,
											{idOp(ord), idOp(uintC(streamSite[s]))});
							insBefore(inst, spv::Op::OpFunctionCall, xfbFnVoidTy, {idOp(xfbStreamFn[s]), idOp(ord)});
						}
						++streamSite[s];
					}
					inst->ToNop();
				} else if (inst->opcode() == spv::Op::OpEndStreamPrimitive) {
					inst->ToNop();   // points-only class: End is a no-op
				}
			}
			if (stripStart < v && exitTerm) {  // implicit end-of-invocation primitive close, before exitBlk terminator
				closeStrip(exitTerm, stripStart, v);
			}
		};

		// --- scratchless single-write dynamic-emit converter ----------------------------
		// Each live thread executes 1 (primIdx, invIdx) pair and owns exact [vbVal .. vbVal+maxV)
		// and [pbVal .. pbVal+maxP) slots with ZERO +1 scratch slots and ZERO prologue double-writes.
		// Each OpEmitVertex splits into a guarded structured selection (`if (v < maxV) { ...
		// if (sl1 >= outIVP && p < maxP) { ... } }`), and the exitBlk epilogue tail-culls ONLY the
		// unemitted primitive tail [dynPeVar .. maxP) writing all active sMeshPrim members together
		// with primIdxVar[pslot] = zeroTuple for complete direct-mesh packet output.
		if (cfg.rasterSilent) {
			uint32_t zeroPos = nullPosC;
			if ( !zeroPos ) {
				zeroPos = newId();
				auto np = std::make_unique<Instruction>(ctx, spv::Op::OpConstantNull, tV4float, zeroPos,
														Instruction::OperandList{});
				Instruction* rawNp = np.get();
				module->AddGlobalValue(std::move(np));
				dum->AnalyzeInstDefUse(rawNp);
			}
			for (uint32_t s = 0; s < perThreadV; ++s) {
				uint32_t vIdx = insBefore(firstReal, spv::Op::OpIAdd, tUint, {idOp(vbVal), idOp(uintC(s))});
				uint32_t vp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Output),
										{idOp(meshVertVar), idOp(vIdx), idOp(intC(0))});
				insVoidBefore(firstReal, spv::Op::OpStore, {idOp(vp), idOp(zeroPos)});
			}
		}
		uint32_t dynVeVar = 0, dynPeVar = 0, dynSlVar = 0;
		if (dyn) {
			const uint32_t outIVP = (cfg.outputTopology == GSOutputTopology::Triangles) ? 3
								  : (cfg.outputTopology == GSOutputTopology::Lines)     ? 2 : 1;
			dynVeVar = addVar(ptrT(tUint, spv::StorageClass::Private), spv::StorageClass::Private, uintC(0));
			dynPeVar = addVar(ptrT(tUint, spv::StorageClass::Private), spv::StorageClass::Private, uintC(0));
			dynSlVar = addVar(ptrT(tUint, spv::StorageClass::Private), spv::StorageClass::Private, uintC(0));
			auto globalConst = [&](spv::Op op, uint32_t typeId, Instruction::OperandList ops) -> uint32_t {
				uint32_t id = newId();
				auto inst = std::make_unique<Instruction>(ctx, op, typeId, id, std::move(ops));
				Instruction* raw = inst.get();
				module->AddGlobalValue(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
				return id;
			};
			uint32_t trueC  = globalConst(spv::Op::OpConstantTrue,  tBool, {});
			uint32_t falseC = globalConst(spv::Op::OpConstantFalse, tBool, {});
			uint32_t zeroTuple = uintC(0);
			if (outIVP > 1) {
				Instruction::OperandList zc;
				for (uint32_t k = 0; k < outIVP; ++k) { zc.push_back(idOp(uintC(0))); }
				zeroTuple = globalConst(spv::Op::OpConstantComposite, idxElem, std::move(zc));
			}

			auto addBlockAfter = [&](BasicBlock* afterBlk, uint32_t lblId) -> BasicBlock* {
				auto lbl = std::make_unique<Instruction>(ctx, spv::Op::OpLabel, 0, lblId,
														 std::initializer_list<Operand>{});
				dum->AnalyzeInstDefUse(lbl.get());
				auto blk = std::make_unique<BasicBlock>(std::move(lbl));
				BasicBlock* raw = blk.get();
				fn->InsertBasicBlockAfter(std::move(blk), afterBlk);
				return raw;
			};
			auto appendInBlk = [&](BasicBlock* bb, spv::Op op, uint32_t tyId, Instruction::OperandList ops) -> uint32_t {
				uint32_t id = tyId ? newId() : 0;
				auto inst = std::make_unique<Instruction>(ctx, op, tyId, id, std::move(ops));
				Instruction* raw = inst.get();
				bb->AddInstruction(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
				return id;
			};

			// Collect marker sites up front (conversion splits blocks and NOPs markers in place).
			std::vector<Instruction*> emitSites, endSites;
			for (BasicBlock& bb : *fn) {
				if (bb.id() == retId) { continue; }
				for (Instruction& i : bb) {
					if (i.opcode() == spv::Op::OpEmitVertex)        { emitSites.push_back(&i); }
					else if (i.opcode() == spv::Op::OpEndPrimitive) { endSites.push_back(&i); }
				}
			}
			// Zero-emit module: keep meshVertVar.Position referenced so Metal emits [[position]].
			if (emitSites.empty()) {
				uint32_t zeroV4 = globalConst(spv::Op::OpConstantNull, tV4float, {});
				uint32_t vp = insBefore(firstReal, spv::Op::OpAccessChain, ptrT(tV4float, spv::StorageClass::Output),
										{idOp(meshVertVar), idOp(vbVal), idOp(intC(0))});
				insVoidBefore(firstReal, spv::Op::OpStore, {idOp(vp), idOp(zeroV4)});
			}

			for (Instruction* pos : emitSites) {
				ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
				BasicBlock* curBB = ctx->get_instr_block(pos);
				if (!curBB) { pos->ToNop(); continue; }

				// If an OpEmitVertex lives inside a loop header block (e.g. do-while or 1-block loop),
				// peel the non-Phi body out of the header first so OpLoopMerge stays on the header block
				// while the guarded OpSelectionMerge nests legally inside the loop construct.
				if (Instruction* lm = curBB->GetLoopMergeInst()) {
					Instruction* firstNonPhi = nullptr;
					for (Instruction& inst : *curBB) {
						if (inst.opcode() != spv::Op::OpPhi && inst.opcode() != spv::Op::OpVariable) {
							firstNonPhi = &inst;
							break;
						}
					}
					if (firstNonPhi) {
						uint32_t lMergeId = lm->GetSingleWordInOperand(0);
						uint32_t lContId  = lm->GetSingleWordInOperand(1);
						Instruction::OperandList lmTailOps;
						for (uint32_t oi = 2; oi < lm->NumInOperands(); ++oi) {
							lmTailOps.push_back(lm->GetInOperand(oi));
						}
						uint32_t hdrBodyId = newId();
						ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
						BasicBlock* hdrBodyBlk = curBB->SplitBasicBlock(ctx, hdrBodyId, BasicBlock::iterator(firstNonPhi));
						uint32_t newContId = (lContId == curBB->id()) ? hdrBodyId : lContId;
						lm->ToNop();
						Instruction::OperandList newLmOps;
						newLmOps.push_back(idOp(lMergeId));
						newLmOps.push_back(idOp(newContId));
						for (auto& op : lmTailOps) { newLmOps.push_back(std::move(op)); }
						appendInBlk(curBB, spv::Op::OpLoopMerge, 0, std::move(newLmOps));
						appendInBlk(curBB, spv::Op::OpBranch, 0, {idOp(hdrBodyId)});
						Instruction* hbTerm = hdrBodyBlk->terminator();
						if (hbTerm && hbTerm->opcode() == spv::Op::OpBranchConditional &&
							!hdrBodyBlk->GetMergeInst() && newContId != hdrBodyId) {
							uint32_t tId = hbTerm->GetSingleWordInOperand(1);
							uint32_t fId = hbTerm->GetSingleWordInOperand(2);
							if (tId != curBB->id() && fId != curBB->id()) {
								uint32_t selTarget = 0u;
								uint32_t branchOpIdx = 0u;
								if (tId == lMergeId && fId != lMergeId) {
									selTarget = fId;
									branchOpIdx = 2u;
								} else if (fId == lMergeId && tId != lMergeId) {
									selTarget = tId;
									branchOpIdx = 1u;
								}
								if (selTarget != 0u) {
									if (selTarget == newContId) {
										// A selection merge inside a loop construct cannot target the loop's
										// Continue Target directly; synthesize an intermediate merge block
										// inside the loop construct and redirect newContId Phis through it.
										uint32_t selMergeId = newId();
										BasicBlock* selMergeBlk = addBlockAfter(hdrBodyBlk, selMergeId);
										appendInBlk(selMergeBlk, spv::Op::OpBranch, 0, {idOp(newContId)});
										hbTerm->SetInOperand(branchOpIdx, {selMergeId});
										for (BasicBlock& bb : *fn) {
											if (bb.id() != newContId) { continue; }
											for (Instruction& inst : bb) {
												if (inst.opcode() != spv::Op::OpPhi) { break; }
												for (uint32_t pi = 1; pi < inst.NumInOperands(); pi += 2) {
													if (inst.GetSingleWordInOperand(pi) == hdrBodyId) {
														inst.SetInOperand(pi, {selMergeId});
													}
												}
											}
											break;
										}
										selTarget = selMergeId;
									}
									insVoidBefore(hbTerm, spv::Op::OpSelectionMerge,
												  {idOp(selTarget), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})});
								}
							}
						}
						curBB = hdrBodyBlk;
					}
				}

				uint32_t emitDoneId = newId();
				uint32_t emitVertId = newId();
				uint32_t emitPrimId = newId();
				uint32_t primDoneId = newId();

				ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
				curBB->SplitBasicBlock(ctx, emitDoneId, BasicBlock::iterator(pos));

				// curBB: if (v < maxV) goto emitVertBlk else goto emitDoneBlk
				uint32_t v   = appendInBlk(curBB, spv::Op::OpLoad, tUint, {idOp(dynVeVar)});
				uint32_t vOk = appendInBlk(curBB, spv::Op::OpULessThan, tBool, {idOp(v), idOp(uintC(maxV))});
				appendInBlk(curBB, spv::Op::OpSelectionMerge, 0,
							{idOp(emitDoneId), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})});
				appendInBlk(curBB, spv::Op::OpBranchConditional, 0,
							{idOp(vOk), idOp(emitVertId), idOp(emitDoneId)});

				// emitVertBlk: write vertex at vbVal + v, advance v & sl, check if primitive window filled.
				BasicBlock* emitVertBlk = addBlockAfter(curBB, emitVertId);
				uint32_t vbv = appendInBlk(emitVertBlk, spv::Op::OpIAdd, tUint, {idOp(vbVal), idOp(v)});
				uint32_t vNext = appendInBlk(emitVertBlk, spv::Op::OpIAdd, tUint, {idOp(v), idOp(uintC(1))});
				// Insert emitVertexStores immediately before vNext so it lives inside emitVertBlk.
				Instruction* vertStorePos = dum->GetDef(vNext);
				emitVertexStores(vertStorePos, vbv, v);
				appendInBlk(emitVertBlk, spv::Op::OpStore, 0, {idOp(dynVeVar), idOp(vNext)});
				uint32_t sl0 = appendInBlk(emitVertBlk, spv::Op::OpLoad, tUint, {idOp(dynSlVar)});
				uint32_t sl1 = appendInBlk(emitVertBlk, spv::Op::OpIAdd, tUint, {idOp(sl0), idOp(uintC(1))});
				appendInBlk(emitVertBlk, spv::Op::OpStore, 0, {idOp(dynSlVar), idOp(sl1)});
				uint32_t p      = appendInBlk(emitVertBlk, spv::Op::OpLoad, tUint, {idOp(dynPeVar)});
				uint32_t hasWin = appendInBlk(emitVertBlk, spv::Op::OpUGreaterThanEqual, tBool, {idOp(sl1), idOp(uintC(outIVP))});
				uint32_t pOk    = appendInBlk(emitVertBlk, spv::Op::OpULessThan, tBool, {idOp(p), idOp(uintC(maxP))});
				uint32_t doPrim = appendInBlk(emitVertBlk, spv::Op::OpLogicalAnd, tBool, {idOp(hasWin), idOp(pOk)});
				appendInBlk(emitVertBlk, spv::Op::OpSelectionMerge, 0,
							{idOp(primDoneId), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})});
				appendInBlk(emitVertBlk, spv::Op::OpBranchConditional, 0,
							{idOp(doPrim), idOp(emitPrimId), idOp(primDoneId)});

				// emitPrimBlk: emit one real primitive at pbVal + p (0 scratch writes).
				BasicBlock* emitPrimBlk = addBlockAfter(emitVertBlk, emitPrimId);
				uint32_t pdst = appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(pbVal), idOp(p)});
				uint32_t f = (outIVP > 1)
					? appendInBlk(emitPrimBlk, spv::Op::OpISub, tUint, {idOp(v), idOp(uintC(outIVP - 1))})
					: v;
				std::vector<uint32_t> rel{f};
				if (outIVP >= 2) { rel.push_back(appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(f), idOp(uintC(1))})); }
				if (outIVP == 3) {
					uint32_t f1   = rel[1];
					uint32_t f2   = appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(f), idOp(uintC(2))});
					uint32_t t    = appendInBlk(emitPrimBlk, spv::Op::OpISub, tUint, {idOp(sl1), idOp(uintC(3))});
					uint32_t band = appendInBlk(emitPrimBlk, spv::Op::OpBitwiseAnd, tUint, {idOp(t), idOp(uintC(1))});
					uint32_t odd  = appendInBlk(emitPrimBlk, spv::Op::OpIEqual, tBool, {idOp(band), idOp(uintC(1))});
					if (cfg.provokingVertexMode == GSProvokingVertexMode::Last) {
						// Last provoking vertex: even = {f, f1, f2}, odd = {f1, f, f2} ({b, a, c}).
						uint32_t r0 = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(odd), idOp(f1), idOp(f)});
						uint32_t r1 = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(odd), idOp(f), idOp(f1)});
						rel[0] = r0;
						rel[1] = r1;
						rel.push_back(f2);
					} else if (cfg.provokingVertexMode == GSProvokingVertexMode::Dynamic) {
						// Dynamic provoking vertex: even = {f, f1, f2}; odd+first = {f, f2, f1}; odd+last = {f1, f, f2}.
						uint32_t notLast  = appendInBlk(emitPrimBlk, spv::Op::OpLogicalNot, tBool, {idOp(provLastVal)});
						uint32_t oddLast  = appendInBlk(emitPrimBlk, spv::Op::OpLogicalAnd, tBool, {idOp(odd), idOp(provLastVal)});
						uint32_t oddFirst = appendInBlk(emitPrimBlk, spv::Op::OpLogicalAnd, tBool, {idOp(odd), idOp(notLast)});
						uint32_t r0       = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(oddLast), idOp(f1), idOp(f)});
						uint32_t r1First  = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(oddFirst), idOp(f2), idOp(f1)});
						uint32_t r1       = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(oddLast), idOp(f), idOp(r1First)});
						uint32_t r2       = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(oddFirst), idOp(f1), idOp(f2)});
						rel[0] = r0;
						rel[1] = r1;
						rel.push_back(r2);
					} else {
						// First provoking vertex: even = {f, f1, f2}, odd = {f, f2, f1} ({a, c, b}).
						uint32_t b  = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(odd), idOp(f2), idOp(f1)});
						uint32_t c2 = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tUint, {idOp(odd), idOp(f1), idOp(f2)});
						rel[1] = b;
						rel.push_back(c2);
					}
				}
				Instruction::OperandList comps;
				uint32_t lastAbs = 0;
				for (uint32_t r : rel) {
					lastAbs = appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(vbVal), idOp(r)});
					comps.push_back(idOp(lastAbs));
				}
				uint32_t tuple = (rel.size() == 1)
					? lastAbs
					: appendInBlk(emitPrimBlk, spv::Op::OpCompositeConstruct, idxElem, std::move(comps));
				uint32_t tp = appendInBlk(emitPrimBlk, spv::Op::OpAccessChain, ptrT(idxElem, spv::StorageClass::Output),
										  {idOp(primIdxVar), idOp(pdst)});
				appendInBlk(emitPrimBlk, spv::Op::OpStore, 0, {idOp(tp), idOp(tuple)});
				uint32_t culled = falseC;
				if (!dynCullWin.empty()) {
					uint32_t orVal = 0;
					for (uint32_t i = 0; i < cullN; ++i) {
						uint32_t andVal = 0;
						for (uint32_t s = 0; s < outIVP; ++s) {
							uint32_t sv2 = appendInBlk(emitPrimBlk, spv::Op::OpLoad, tFloat, {idOp(dynCullWin[s * cullN + i])});
							uint32_t lt  = appendInBlk(emitPrimBlk, spv::Op::OpFOrdLessThan, tBool, {idOp(sv2), idOp(floatZero)});
							andVal = andVal ? appendInBlk(emitPrimBlk, spv::Op::OpLogicalAnd, tBool, {idOp(andVal), idOp(lt)}) : lt;
						}
						orVal = orVal ? appendInBlk(emitPrimBlk, spv::Op::OpLogicalOr, tBool, {idOp(orVal), idOp(andVal)}) : andVal;
					}
					culled = orVal;
				}
				uint32_t cp = appendInBlk(emitPrimBlk, spv::Op::OpAccessChain, ptrT(tBool, spv::StorageClass::Output),
										  {idOp(meshPrimVar), idOp(pdst), idOp(intC(cullPrimMember))});
				appendInBlk(emitPrimBlk, spv::Op::OpStore, 0, {idOp(cp), idOp(culled)});
				auto commitPerPrim = [&](const std::vector<uint32_t>& dynWin, int32_t member) {
					if (dynWin.empty()) { return; }
					uint32_t sv2 = 0;
					if (cfg.provokingVertexMode == GSProvokingVertexMode::Dynamic && dynWin.size() > 1u) {
						uint32_t svF = appendInBlk(emitPrimBlk, spv::Op::OpLoad, tInt, {idOp(dynWin.front())});
						uint32_t svL = appendInBlk(emitPrimBlk, spv::Op::OpLoad, tInt, {idOp(dynWin.back())});
						sv2 = appendInBlk(emitPrimBlk, spv::Op::OpSelect, tInt, {idOp(provLastVal), idOp(svL), idOp(svF)});
					} else {
						uint32_t winVar = (cfg.provokingVertexMode == GSProvokingVertexMode::Last)
							? dynWin.back() : dynWin.front();
						sv2 = appendInBlk(emitPrimBlk, spv::Op::OpLoad, tInt, {idOp(winVar)});
					}
					uint32_t dp2 = appendInBlk(emitPrimBlk, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Output),
											   {idOp(meshPrimVar), idOp(pdst), idOp(intC(member))});
					appendInBlk(emitPrimBlk, spv::Op::OpStore, 0, {idOp(dp2), idOp(sv2)});
				};
				commitPerPrim(dynLayerWin, layerPrimMember);
				commitPerPrim(dynVpWin,    vpPrimMember);
				commitPerPrim(dynPidWin,   pidPrimMember);
				if (xfbFn) {
					const uint32_t xfbK = cfg.xfbVertsPerOutPrim;
					uint32_t ordBase = appendInBlk(emitPrimBlk, spv::Op::OpIMul, tUint, {idOp(p), idOp(uintC(xfbK))});
					ordBase = appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(xfbRecBaseVal), idOp(ordBase)});
					for (uint32_t k = 0; k < (uint32_t)rel.size(); ++k) {
						uint32_t ord = (k == 0) ? ordBase
							: appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(ordBase), idOp(uintC(k))});
						appendInBlk(emitPrimBlk, spv::Op::OpFunctionCall, xfbFnVoidTy,
									{idOp(xfbFn), idOp(ord), idOp(rel[k]), idOp(uintC(xfbK - k))});
					}
				}
				uint32_t pNext = appendInBlk(emitPrimBlk, spv::Op::OpIAdd, tUint, {idOp(p), idOp(uintC(1))});
				appendInBlk(emitPrimBlk, spv::Op::OpStore, 0, {idOp(dynPeVar), idOp(pNext)});
				appendInBlk(emitPrimBlk, spv::Op::OpBranch, 0, {idOp(primDoneId)});

				BasicBlock* primDoneBlk = addBlockAfter(emitPrimBlk, primDoneId);
				appendInBlk(primDoneBlk, spv::Op::OpBranch, 0, {idOp(emitDoneId)});
				pos->ToNop();
			}
			for (Instruction* pos : endSites) {
				insVoidBefore(pos, spv::Op::OpStore, {idOp(dynSlVar), idOp(uintC(0))});
				pos->ToNop();
			}

			// Live-thread epilogue tail-cull at every body OpReturn (single exitBlk after MergeReturnPass,
			// excluding retId): writes dynamic XFB count (if active) and culls ONLY the unemitted
			// primitive tail [peFinal .. maxP) with complete sMeshPrim + primIdxVar packets.
			std::vector<BasicBlock*> bodyRetBlocks;
			for (BasicBlock& bb : *fn) {
				if (bb.id() == retId) { continue; }
				Instruction* bt = bb.terminator();
				if (bt && bt->opcode() == spv::Op::OpReturn) {
					bodyRetBlocks.push_back(&bb);
				}
			}
			auto emitCullSlotInBlk = [&](BasicBlock* bb, uint32_t slotRel) {
				uint32_t pslot = appendInBlk(bb, spv::Op::OpIAdd, tUint, {idOp(pbVal), idOp(slotRel)});
				uint32_t tp = appendInBlk(bb, spv::Op::OpAccessChain, ptrT(idxElem, spv::StorageClass::Output),
										  {idOp(primIdxVar), idOp(pslot)});
				appendInBlk(bb, spv::Op::OpStore, 0, {idOp(tp), idOp(zeroTuple)});
				uint32_t cp = appendInBlk(bb, spv::Op::OpAccessChain, ptrT(tBool, spv::StorageClass::Output),
										  {idOp(meshPrimVar), idOp(pslot), idOp(intC(cullPrimMember))});
				appendInBlk(bb, spv::Op::OpStore, 0, {idOp(cp), idOp(trueC)});
				for (int32_t member : {layerPrimMember, vpPrimMember, pidPrimMember}) {
					if (member < 0) { continue; }
					uint32_t mp = appendInBlk(bb, spv::Op::OpAccessChain, ptrT(tInt, spv::StorageClass::Output),
											  {idOp(meshPrimVar), idOp(pslot), idOp(intC(member))});
					appendInBlk(bb, spv::Op::OpStore, 0, {idOp(mp), idOp(intC(0))});
				}
			};
			for (BasicBlock* retBB : bodyRetBlocks) {
				Instruction* bodyTerm = retBB->terminator();
				uint32_t peFinal = insBefore(bodyTerm, spv::Op::OpLoad, tUint, {idOp(dynPeVar)});
				if (xfbCountsVar) {
					uint32_t cntPtr2 = insBefore(bodyTerm, spv::Op::OpAccessChain,
												 ptrT(tUint, spv::StorageClass::StorageBuffer),
												 {idOp(xfbCountsVar), idOp(intC(0)), idOp(xfbThreadOrdVal)});
					insVoidBefore(bodyTerm, spv::Op::OpStore, {idOp(cntPtr2), idOp(peFinal)});
				}
				BasicBlock* curTailBB = retBB;
				if (maxP <= 4u) {
					for (uint32_t k = 0; k < maxP; ++k) {
						uint32_t cullKId  = newId();
						uint32_t afterKId = newId();
						ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
						BasicBlock* afterKBlk = curTailBB->SplitBasicBlock(ctx, afterKId, BasicBlock::iterator(bodyTerm));
						uint32_t doCull = appendInBlk(curTailBB, spv::Op::OpULessThanEqual, tBool,
													  {idOp(peFinal), idOp(uintC(k))});
						appendInBlk(curTailBB, spv::Op::OpSelectionMerge, 0,
									{idOp(afterKId), Operand(SPV_OPERAND_TYPE_SELECTION_CONTROL, {0})});
						appendInBlk(curTailBB, spv::Op::OpBranchConditional, 0,
									{idOp(doCull), idOp(cullKId), idOp(afterKId)});
						BasicBlock* cullKBlk = addBlockAfter(curTailBB, cullKId);
						emitCullSlotInBlk(cullKBlk, uintC(k));
						appendInBlk(cullKBlk, spv::Op::OpBranch, 0, {idOp(afterKId)});
						curTailBB = afterKBlk;
					}
				} else {
					uint32_t hdrId   = newId();
					uint32_t bodyId  = newId();
					uint32_t lContId = newId();
					uint32_t mergeId = newId();
					uint32_t prePred = curTailBB->id();
					ctx->InvalidateAnalyses(IRContext::kAnalysisInstrToBlockMapping);
					curTailBB->SplitBasicBlock(ctx, mergeId, BasicBlock::iterator(bodyTerm));
					appendInBlk(curTailBB, spv::Op::OpBranch, 0, {idOp(hdrId)});

					BasicBlock* hdrBlk = addBlockAfter(curTailBB, hdrId);
					uint32_t ivNextId  = newId();
					uint32_t ivId      = appendInBlk(hdrBlk, spv::Op::OpPhi, tUint,
													 {idOp(peFinal), idOp(prePred), idOp(ivNextId), idOp(lContId)});
					uint32_t ivLt      = appendInBlk(hdrBlk, spv::Op::OpULessThan, tBool,
													 {idOp(ivId), idOp(uintC(maxP))});
					appendInBlk(hdrBlk, spv::Op::OpLoopMerge, 0,
								{idOp(mergeId), idOp(lContId), Operand(SPV_OPERAND_TYPE_LOOP_CONTROL, {0})});
					appendInBlk(hdrBlk, spv::Op::OpBranchConditional, 0,
								{idOp(ivLt), idOp(bodyId), idOp(mergeId)});

					BasicBlock* bodyBlk = addBlockAfter(hdrBlk, bodyId);
					emitCullSlotInBlk(bodyBlk, ivId);
					appendInBlk(bodyBlk, spv::Op::OpBranch, 0, {idOp(lContId)});

					BasicBlock* lContBlk = addBlockAfter(bodyBlk, lContId);
					auto ivNextInst = std::make_unique<Instruction>(
						ctx, spv::Op::OpIAdd, tUint, ivNextId,
						Instruction::OperandList{idOp(ivId), idOp(uintC(1))});
					dum->AnalyzeInstDefUse(ivNextInst.get());
					lContBlk->AddInstruction(std::move(ivNextInst));
					appendInBlk(lContBlk, spv::Op::OpBranch, 0, {idOp(hdrId)});
				}
			}
		} else {
			// Multi-block RPO static-emit codegen: collect all emit/cut markers in
			// deterministic RPO order from contBlk, rewrite in place (0 body cloning), and emit
			// any trailing implicit closeStrip before exitBlk's terminator.
			ctx->InvalidateAnalyses(IRContext::kAnalysisCFG);
			std::vector<Instruction*> staticMarkers;
			std::unordered_set<BasicBlock*> reachableRPO;
			BasicBlock* exitBlk = nullptr;
			ctx->cfg()->ForEachBlockInReversePostOrder(contBlk, [&](BasicBlock* bb) {
				reachableRPO.insert(bb);
				if (bb->terminator() && bb->terminator()->opcode() == spv::Op::OpReturn) {
					exitBlk = bb;
				}
				for (Instruction& i : *bb) {
					switch (i.opcode()) {
						case spv::Op::OpEmitVertex:
						case spv::Op::OpEndPrimitive:
						case spv::Op::OpEmitStreamVertex:
						case spv::Op::OpEndStreamPrimitive:
							staticMarkers.push_back(&i);
							break;
						default:
							break;
					}
				}
			});
			emitCopy(staticMarkers, exitBlk ? exitBlk->terminator() : contBlk->terminator());
			// Defensively NOP any emit/cut markers in unreachable blocks.
			for (BasicBlock& bb : *fn) {
				if (bb.id() == entryBlk->id() || bb.id() == retId || reachableRPO.count(&bb)) { continue; }
				for (Instruction& i : bb) {
					switch (i.opcode()) {
						case spv::Op::OpEmitVertex:
						case spv::Op::OpEndPrimitive:
						case spv::Op::OpEmitStreamVertex:
						case spv::Op::OpEndStreamPrimitive:
							i.ToNop();
							break;
						default:
							break;
					}
				}
			}
		}

		// --- rebuild the entry-point interface (SPIR-V 1.4: all statically-used globals) ---
		Instruction::OperandList ep{
			Operand(SPV_OPERAND_TYPE_EXECUTION_MODEL, {static_cast<uint32_t>(spv::ExecutionModel::MeshEXT)}),
			idOp(entryFn), entry->GetInOperand(2)};  // model, function, name
		std::vector<uint32_t> iface;
		if (glInVar)          { iface.push_back(glInVar); }
		if (glOutBlockVar)    { iface.push_back(glOutBlockVar); }
		if (standalonePosVar)     { iface.push_back(standalonePosVar); }
		if (standalonePosInVar)   { iface.push_back(standalonePosInVar); }
		if (standalonePsInVar)    { iface.push_back(standalonePsInVar); }
		if (standaloneClipInVar)  { iface.push_back(standaloneClipInVar); }
		if (standaloneCullInVar)  { iface.push_back(standaloneCullInVar); }
		for (const UserIO& in : userIn)  { iface.push_back(in.var); }
		for (const UserIO& o  : userOut) { iface.push_back(o.var); }
		for (uint32_t d : userDescriptors) { iface.push_back(d); }   // UBO/SSBO/texture (SPIR-V >=1.4 interface)
		for (uint32_t pg : privateGlobals) { iface.push_back(pg); }  // module-scope Private temps (>=1.4 interface)
		if (pcVar) { iface.push_back(pcVar); }
		if (primIdInVar) { iface.push_back(primIdInVar); }
		if (invIdInVar) { iface.push_back(invIdInVar); }
		if (layerOutVar) { iface.push_back(layerOutVar); }
		if (vpOutVar) { iface.push_back(vpOutVar); }
		if (standalonePsVar)      { iface.push_back(standalonePsVar); }
		if (standaloneClipOutVar) { iface.push_back(standaloneClipOutVar); }
		if (standaloneCullOutVar) { iface.push_back(standaloneCullOutVar); }
		if (primIdOutVar)         { iface.push_back(primIdOutVar); }
		iface.insert(iface.end(), {glLocalIdx, glWGID, ssboVar, paramsVar, meshVertVar});
		for (const auto& ovLeaves : outArrVar) { for (uint32_t ov : ovLeaves) { iface.push_back(ov); } }
		iface.push_back(primIdxVar);
		if (cullStageVar)  { iface.push_back(cullStageVar); }
		if (layerStageVar) { iface.push_back(layerStageVar); }
		if (vpStageVar)    { iface.push_back(vpStageVar); }
		if (pidStageVar)   { iface.push_back(pidStageVar); }
		for (uint32_t wv : dynCullWin)  { iface.push_back(wv); }
		for (uint32_t wv : dynLayerWin) { iface.push_back(wv); }
		for (uint32_t wv : dynVpWin)    { iface.push_back(wv); }
		for (uint32_t wv : dynPidWin)   { iface.push_back(wv); }
		if (meshPrimVar)   { iface.push_back(meshPrimVar); }
		if (dynVeVar) { iface.insert(iface.end(), {dynVeVar, dynPeVar, dynSlVar}); }  // dynamic-emit counters
		if (xfbFn) {   // Transform feedback: the capture interface + staging (all statically used)
			iface.push_back(xfbParamsVar);
			for (uint32_t b = 0; b < 4; ++b) { if (xfbBufVar[b]) { iface.push_back(xfbBufVar[b]); } }
			if (xfbCountsVar) { iface.push_back(xfbCountsVar); }   // C2 dynamic-emit counts (binding 7)
			for (uint32_t sv : xfbStageVar)  { if (sv) { iface.push_back(sv); } }   // raster-stream staging only
		}
		for (uint32_t id : iface) { ep.push_back(idOp(id)); }
		entry->SetInOperands(std::move(ep));
	}
	return true;
}

}  // namespace

bool transformGeometryToMesh(std::vector<uint32_t>& spirv, GSToMeshConfig& cfg) {
	const bool fixupClipSpace = cfg.fixupClipSpace;              // caller-provided; survive the reset
	const uint32_t rasterizationStream = cfg.rasterizationStream;
	const bool demoteFp64ToFp32 = cfg.demoteFp64ToFp32;
	const GSProvokingVertexMode provokingVertexMode = cfg.provokingVertexMode;
	const std::string entryPointName = cfg.entryPointName;
	const std::vector<std::pair<uint32_t, uint32_t>> fixedSpecConstants = cfg.fixedSpecConstants;
	cfg = GSToMeshConfig{};
	cfg.fixupClipSpace = fixupClipSpace;
	cfg.rasterizationStream = rasterizationStream;
	cfg.demoteFp64ToFp32 = demoteFp64ToFp32;
	cfg.provokingVertexMode = provokingVertexMode;
	cfg.entryPointName = entryPointName;
	cfg.fixedSpecConstants = fixedSpecConstants;
	auto fail = [&](const std::string& m) -> bool { cfg.errorMsg = m; return false; };
	if (rasterizationStream >= 4) {
		return fail("GS->mesh: rasterizationStream out of range (maxTransformFeedbackStreams is 4)");
	}

	// --- parse (with O(#inst) sparse ID compaction before BuildModule) ---
	// Guard raw binary word count first (4,000,000 words = 16 MiB DoS cap), then compact sparse
	// ID bounds (> 1,000,000, e.g. CTS spirv_ids_abuse ~4.2M bound for ~140 instructions) into
	// dense 1..K IDs via spvBinaryParse with zero idBound-sized allocations before BuildModule runs.
	std::vector<uint32_t> compactedSpirv;
	const std::vector<uint32_t>* parseSpirv = &spirv;
	if (spirv.size() > 4000000u || (spirv.size() >= 5u && spirv[3] > 1000000u)) {
		compactedSpirv = spirv;
		std::string compactErr;
		if (!compactSparseSPIRVBinaryIds(compactedSpirv, compactErr)) {
			return fail(compactErr);
		}
		parseSpirv = &compactedSpirv;
	}
	ParsedModule parsed = buildVulkan13Module(*parseSpirv);
	if ( !parsed.ctx ) {
		return fail("GS->mesh: failed to parse SPIR-V module" +
					(parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")")));
	}
	IRContext* ctx = parsed.ctx.get();
	expandDecorationGroups(ctx);
	uint32_t targetEntryFn = 0;
	{
		Instruction* targetEntry = nullptr;
		std::string pruneErr;
		if ( !pruneNonTargetEntryPoints(ctx, spv::ExecutionModel::Geometry, cfg.entryPointName, targetEntry, pruneErr) ) {
			return fail(pruneErr);
		}
		targetEntryFn = targetEntry->GetSingleWordInOperand(1);
	}
	if (hasSpecConstantOps(*parseSpirv)) {
		std::string scErr;
		if ( !freezeSpecConstantsInContext(ctx, cfg.fixedSpecConstants, /*freezeAllDefaults=*/true, scErr) ) {
			return fail("GS->mesh: spec-constant freeze failed: " + scErr);
		}
	}

	// --- inline every function call (before the flatten pre-pass and class validation) ---
	// DXVK does not inline: main() fills the input proxies then calls gs_main(), with every
	// OpEmitVertex in the callee — the entry-only emit walk below would see zero emits and
	// mis-classify. Runs UNCONDITIONALLY whenever the
	// module has more than one function, NOT gated on the control-flow check: the common DXVK
	// GS is straight-line, so the structured-control-flow gate below never fires for it. The inliner splits each
	// call site into an unconditional-branch chain (no merge instructions), so BlockMerge must
	// run here too — the structured-control-flow pass only runs when structured control flow is present. Any call
	// the inliner cannot remove leaves >1 function behind after dead-function elimination ->
	// structured reject (a surviving callee's emits would silently be skipped — never garbage).
	{
		auto functionCount = [&]() {
			size_t n = 0;
			for (Function& f : *ctx->module()) { (void)f; ++n; }
			return n;
		};
		if (functionCount() > 1) {
			inlineAndMergeEntryHelpers(ctx);
			if (functionCount() > 1) {
				return fail("GS->mesh: could not inline all geometry-shader function calls");
			}
		}
	}

	// --- canonicalize stream-0 emits to plain emits (before class validation) ---------------------
	// DXVK compiles SM5 emit_stream/cut_stream to OpEmitStreamVertex/OpEndStreamPrimitive even for
	// a single-stream GS, and GLSL EmitStreamVertex(0) is
	// the same shape — so a constant stream-0 marker must lower exactly like EmitVertex/EndPrimitive
	// rather than hit the multi-stream reject. ALL of the module's stream-ness is erased HERE, in
	// one self-contained step (after inlining, so callee-side markers are visible; before the
	// flatten/classifier walks, which then need no stream awareness): the markers are rewritten in
	// place, every remaining Stream decoration is NOPed (the demotion strip only covers demoted
	// vars + the gl_PerVertex structs — a Stream 0 on a user output block MEMBER or any other
	// target would otherwise outlive its capability and fail spirv-val), and the GeometryStreams
	// capability is removed via IRContext::RemoveCapability (keeps the feature manager coherent
	// and leaves no OpNop in the capabilities section — the module-flip loop below reads operand 0
	// of every entry there). A module may legally declare ONLY GeometryStreams (a capability
	// implies its dependencies), so when no explicit Geometry capability exists the instruction is
	// rewritten to Geometry in place instead (the flip below then makes it MeshShadingEXT).
	// The stream operand is a plain 32-bit integer constant of EITHER signedness (DXVK uses uint,
	// glslang int — matching gl_Layer signedness handling) or OpConstantNull (zero by
	// definition); a spec-constant stream rejects (it could be specialized non-zero at pipeline
	// time). Genuine multi-stream use — a non-zero or non-plain-constant stream operand, or a
	// Stream>0 decoration — is inseparable from transform feedback and stays a structured reject
	// until xfb multi-stream (geometryStreams), as does single-stream xfb capture itself: the Xfb
	// execution mode + XfbBuffer/XfbStride decorations of a TransformFeedback-capability module
	// would be silently dropped by the flip and demotion strips (SO buffers never written, no
	// error — the exact garbage the blanket stream reject used to catch by accident). The
	// classifier's stream check below stays as defense-in-depth.
	// Transform feedback: multi-stream state threaded from the canonicalization into the
	// classifier walk and the body rewrite below.
	bool residualStreamOps = false;         // non-rasterized-stream capture markers survive in the body
	bool hasTransformFeedback = false;
	std::unordered_map<uint32_t, uint32_t> varStream;   // output variable id -> assigned stream
	std::unordered_map<uint64_t, uint32_t> memberStream; // (structTypeId<<32|member) -> assigned stream
	{
		bool hasGeometryCap = false, hasGeometryStreams = false;
		for (Instruction& capInst : ctx->module()->capabilities()) {
			switch (static_cast<spv::Capability>(capInst.GetSingleWordInOperand(0))) {
				case spv::Capability::Geometry:          hasGeometryCap = true;       break;
				case spv::Capability::GeometryStreams:   hasGeometryStreams = true;   break;
				case spv::Capability::TransformFeedback: hasTransformFeedback = true; break;
				default: break;
			}
		}
		bool hasXfbExecutionMode = false;
		if ( hasTransformFeedback ) {
			for (Instruction& em : ctx->module()->execution_modes()) {
				if (em.opcode() == spv::Op::OpExecutionMode &&
					em.GetSingleWordInOperand(0) == targetEntryFn &&
					static_cast<spv::ExecutionMode>(em.GetSingleWordInOperand(1)) == spv::ExecutionMode::Xfb) {
					hasXfbExecutionMode = true;
					break;
				}
			}
			// Vulkan §28.1 / VUID-RuntimeSpirv-Xfb-06311: TransformFeedback capture is active
			// ONLY when the active Geometry entry point carries OpExecutionMode Xfb.
			cfg.hasXfb = hasXfbExecutionMode;
			if (!hasXfbExecutionMode) {
				// Strip residual XfbBuffer/XfbStride decorations (illegal once OpCapability
				// TransformFeedback is removed at module flip) while keeping Offset on structs
				// shared with UBO/SSBO/PushConstant intact.
				for (Instruction& a : ctx->module()->annotations()) {
					if (a.opcode() == spv::Op::OpDecorate && a.NumInOperands() >= 2) {
						auto d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(1));
						if (d == spv::Decoration::XfbBuffer || d == spv::Decoration::XfbStride) {
							a.ToNop();
						}
					} else if (a.opcode() == spv::Op::OpMemberDecorate && a.NumInOperands() >= 3) {
						auto d = static_cast<spv::Decoration>(a.GetSingleWordInOperand(2));
						if (d == spv::Decoration::XfbBuffer || d == spv::Decoration::XfbStride) {
							a.ToNop();
						}
					}
				}
			}
		}
		if ( hasGeometryStreams ) {
			// Transform feedback: every stream op with a plain constant stream
			// is classified against the RASTERIZATION stream (cfg.rasterizationStream, API-side —
			// SPIR-V has no rasterization-stream execution mode). Rasterization-stream markers
			// rewrite to Emit/End exactly as the old constant-stream-0 canonicalization did (with
			// rasterizationStream = 0 and single-stream input this block is byte-for-byte the same
			// rewrite). Non-rasterized streams' markers are CAPTURE-ONLY: with transform feedback
			// they survive as residual capture markers the body rewrite converts into direct
			// per-stream record stores; without it they are unobservable and are erased. A
			// non-plain-constant stream (spec constant — could specialize non-zero at pipeline
			// time) or stream >= 4 stays a structured reject.
			bool badStream = false;
			for (Function& f : *ctx->module()) {
				f.ForEachInst([&](Instruction* inst) {
					// A PLAIN Emit/End (GLSL EmitVertex()) is a stream-0 emission. With a non-zero
					// rasterization stream it must become a stream-0 CAPTURE marker, not rasterize —
					// rewrite it to the stream form so the classification below is uniform.
					if (cfg.rasterizationStream != 0 &&
						(inst->opcode() == spv::Op::OpEmitVertex || inst->opcode() == spv::Op::OpEndPrimitive)) {
						uint32_t zeroC = ctx->get_constant_mgr()->GetUIntConstId(0);
						ctx->ForgetUses(inst);
						inst->SetOpcode(inst->opcode() == spv::Op::OpEmitVertex ? spv::Op::OpEmitStreamVertex
																				: spv::Op::OpEndStreamPrimitive);
						inst->SetInOperands({Operand(SPV_OPERAND_TYPE_ID, {zeroC})});
						ctx->AnalyzeUses(inst);
					}
					if (inst->opcode() != spv::Op::OpEmitStreamVertex &&
						inst->opcode() != spv::Op::OpEndStreamPrimitive) { return; }
					int64_t s = plainConstStream(ctx, inst->GetSingleWordInOperand(0));
					if (s < 0 || s >= 4) { badStream = true; return; }
					if (uint32_t(s) == cfg.rasterizationStream) {
						ctx->ForgetUses(inst);
						inst->SetOpcode(inst->opcode() == spv::Op::OpEmitStreamVertex ? spv::Op::OpEmitVertex
																					  : spv::Op::OpEndPrimitive);
						inst->SetInOperands({});
						ctx->AnalyzeUses(inst);
					} else if ( !cfg.hasXfb ) {
						// A non-rasterized stream's emissions are unobservable without capture.
						ctx->ForgetUses(inst);
						inst->ToNop();
					} else {
						residualStreamOps = true;   // capture marker; converted in the body rewrite
					}
				});
			}
			if ( badStream ) {
				return fail("GS->mesh: a stream operand must be a plain 32-bit integer constant below "
							"maxTransformFeedbackStreams (4); spec-constant streams are not supported");
			}
			// Record output-variable stream assignments BEFORE erasing the decorations — the
			// xfb collection partitions the capture buffers by stream. Member-level Stream (the
			// gl_PerVertex block) must stay on the rasterization stream: member capture rides the
			// staged raster path (flagged here, rejected in only if member capture is used).
			for (Instruction& a : ctx->module()->annotations()) {
				if (a.opcode() == spv::Op::OpDecorate &&
					static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::Stream) {
					varStream[a.GetSingleWordInOperand(0)] = a.GetSingleWordInOperand(2);
					a.ToNop();
				} else if (a.opcode() == spv::Op::OpMemberDecorate &&
						   static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::Stream) {
					memberStream[((uint64_t)a.GetSingleWordInOperand(0) << 32) | a.GetSingleWordInOperand(1)] =
						a.GetSingleWordInOperand(3);
					a.ToNop();
				}
			}
			if ( hasGeometryCap ) {
				ctx->RemoveCapability(spv::Capability::GeometryStreams);
			} else {
				for (Instruction& capInst : ctx->module()->capabilities()) {
					if (static_cast<spv::Capability>(capInst.GetSingleWordInOperand(0)) == spv::Capability::GeometryStreams) {
						capInst.SetInOperand(0, {static_cast<uint32_t>(spv::Capability::Geometry)});
					}
				}
			}
		} else if (cfg.rasterizationStream != 0) {
			// Without GeometryStreams every emission is stream 0; selecting a non-zero
			// rasterization stream would rasterize nothing — out of the supported class.
			return fail("GS->mesh: a non-zero rasterizationStream requires a GeometryStreams module");
		}
	}

	// --- flatten emit-bearing loops only ---
	// Always unroll ONLY loops that transitively contain emit/cut/call markers (and inner loops
	// nested inside them, subject to budget). Pure data loops (e.g. LCG/lighting/ray-march loops
	// outside emit sites) stay compact rolled loops, eliminating the trip=128 vs trip=129 cliff.
	if ( moduleHasStructuredControlFlow(ctx) ) {
		flattenStructuredControlFlow(ctx, /*emitLoopsOnly=*/true);
	}
	Module* module = ctx->module();   // re-fetch: the pre-pass mutates the module in place

	Instruction* entry = findGeometryEntryPoint(module);
	if ( !entry ) { return fail("GS->mesh: module has no Geometry entry point"); }
	uint32_t entryFn = entry->GetSingleWordInOperand(1);

	// --- class validation from the entry point's execution modes ---
	uint32_t inputVerts = 0;   // input vertices per primitive: points=1, lines=2, triangles=3
	bool inputAdjacency = false;
	bool haveOutputTopology = false, haveOutputVertices = false;
	uint32_t invocations = 1;
	for (Instruction& em : module->execution_modes()) {
		if (em.GetSingleWordInOperand(0) != entryFn) { continue; }
		auto mode = static_cast<spv::ExecutionMode>(em.GetSingleWordInOperand(1));
		switch (mode) {
			case spv::ExecutionMode::InputPoints:             inputVerts = 1; break;
			case spv::ExecutionMode::InputLines:              inputVerts = 2; break;
			case spv::ExecutionMode::Triangles:               inputVerts = 3; break;
			case spv::ExecutionMode::InputLinesAdjacency:     inputVerts = 4; inputAdjacency = true; break;
			case spv::ExecutionMode::InputTrianglesAdjacency: inputVerts = 6; inputAdjacency = true; break;
			case spv::ExecutionMode::OutputPoints:
				cfg.outputTopology = GSOutputTopology::Points; haveOutputTopology = true; break;
			case spv::ExecutionMode::OutputLineStrip:
				cfg.outputTopology = GSOutputTopology::Lines; haveOutputTopology = true; break;
			case spv::ExecutionMode::OutputTriangleStrip:
				cfg.outputTopology = GSOutputTopology::Triangles; haveOutputTopology = true; break;
			case spv::ExecutionMode::OutputVertices:
				cfg.maxVertices = em.GetSingleWordInOperand(2); haveOutputVertices = true; break;
			case spv::ExecutionMode::Invocations:
				invocations = em.GetSingleWordInOperand(2); break;
			default: break;
		}
	}

	if ( inputVerts == 0 ) {
		return fail("GS->mesh: missing input topology execution mode");
	}
	if ( invocations == 0 ) { invocations = 1; }   // Invocations omitted defaults to 1
	if ( invocations > 255u ) {
		return fail("GS->mesh: Invocations exceeds maximum supported limit (255)");
	}
	cfg.invocations = invocations;                 // 1 mesh thread per (prim, inv)
	if ( !haveOutputVertices || cfg.maxVertices == 0 ) {
		return fail("GS->mesh: missing or zero OutputVertices");
	}
	if ( !haveOutputTopology ) {
		return fail("GS->mesh: missing output topology execution mode");
	}
	cfg.inputVertsPerPrim = inputVerts;  // points=1, lines=2, tris=3, lines_adj=4, tris_adj=6
	cfg.inputIsAdjacency = inputAdjacency;

	// --- static-emit + stream-0 validation over the entry function body, computing maxPrimitives ---
	Function* fn = findFunction(module, entryFn);
	if ( !fn ) { return fail("GS->mesh: entry function body not found"); }

	// Coalesce multiple OpReturn sites in main() into a single exitBlk before classification and
	// dynamic-emit epilogue tail-cull generation.
	{
		size_t retCount = 0;
		for (BasicBlock& bb : *fn) {
			if (bb.terminator() && bb.terminator()->opcode() == spv::Op::OpReturn) { ++retCount; }
		}
		if (retCount > 1u) {
			mergeFunctionReturns(ctx);
			module = ctx->module();
			entry = findGeometryEntryPoint(module);
			fn = findFunction(module, entryFn);
			if ( !entry || !fn ) { return fail("GS->mesh: entry function body not found"); }
		}
	}

	std::vector<BasicBlock*> rpoBlocks;
	BasicBlock* exitBlk = nullptr;
	bool isStaticEmit = classifyStaticEmitOrder(ctx, fn, rpoBlocks, exitBlk);

	uint32_t emitCount = 0, stripVerts = 0, maxPrimitives = 0;
	uint32_t streamEmits[4] = {};   // Transform feedback: residual (non-raster) capture emits per stream
	bool multiStream = false;
	auto closeStrip = [&](uint32_t k) {
		switch (cfg.outputTopology) {
			case GSOutputTopology::Triangles: maxPrimitives += (k >= 3) ? (k - 2) : 0; break;
			case GSOutputTopology::Lines:     maxPrimitives += (k >= 2) ? (k - 1) : 0; break;
			case GSOutputTopology::Points:    maxPrimitives += k; break;
		}
	};
	for (BasicBlock* bb : rpoBlocks) {
		for (Instruction& inst : *bb) {
			switch (inst.opcode()) {
				case spv::Op::OpEmitVertex:         ++emitCount; ++stripVerts; break;
				case spv::Op::OpEndPrimitive:       closeStrip(stripVerts); stripVerts = 0; break;
				case spv::Op::OpEmitStreamVertex:
					if (residualStreamOps) {
						int64_t s = plainConstStream(ctx, inst.GetSingleWordInOperand(0));
						if (s >= 0 && s < 4) { ++streamEmits[s]; }
					} else { multiStream = true; }
					break;
				case spv::Op::OpEndStreamPrimitive:
					if ( !residualStreamOps ) { multiStream = true; }   // points: End is a no-op
					break;
				default: break;
			}
		}
	}
	closeStrip(stripVerts);  // implicit EndPrimitive at body end

	if ( multiStream ) {
		return fail("GS->mesh: stream emit ops outside the canonicalized constant-stream class "
					"are not supported");
	}
	if ( residualStreamOps ) {
		if (cfg.outputTopology != GSOutputTopology::Points) {
			return fail("GS->mesh: multi-stream geometry shaders must use points output "
						"(transformFeedbackStreamsLinesTriangles is not supported)");
		}
		if (!isStaticEmit) {
			return fail("GS->mesh: multi-stream geometry shaders with data-dependent emit counts "
						"are not supported");
		}
	}
	// Multi-block pure-data-loop GSes whose emit markers lie strictly on the dominator/post-dominator
	// spine at loop depth 0 classify as static-emit; conditional/loop emits classify dynamic.
	cfg.dynamicEmit = !isStaticEmit;
	if (emitCount == 0 && !residualStreamOps) {
		// Zero-emit GS (side-effect-only SSBO/image store GS with zero OpEmitVertex): route to
		// rasterSilent so OpSetMeshOutputsEXT(0, 0) + OutputVertices/PrimitivesEXT=1 compiles with
		// 0 B TG, 0 barriers, and 0 tail-cull instead of dynamicEmit TG staging fallback.
		cfg.rasterSilent = true;
		cfg.dynamicEmit = false;
		maxPrimitives = 1;
	}
	if ( cfg.dynamicEmit ) {
		switch (cfg.outputTopology) {
			case GSOutputTopology::Triangles: maxPrimitives = (cfg.maxVertices >= 3) ? cfg.maxVertices - 2 : 0; break;
			case GSOutputTopology::Lines:     maxPrimitives = (cfg.maxVertices >= 2) ? cfg.maxVertices - 1 : 0; break;
			case GSOutputTopology::Points:    maxPrimitives = cfg.maxVertices; break;
		}
	}
	if (maxPrimitives == 0 && !residualStreamOps) {
		cfg.dynamicEmit = true;
		maxPrimitives = 1;
	}
	if (maxPrimitives == 0 && residualStreamOps && emitCount == 0) {
		cfg.rasterSilent = true;
		maxPrimitives = 1;
	}
	if ( maxPrimitives == 0 ) {
		return fail("GS->mesh: geometry shader emits no primitives");
	}
	cfg.maxPrimitives = maxPrimitives;
	if ( !cfg.dynamicEmit ) { cfg.maxVertices = cfg.rasterSilent ? 1 : emitCount; }

	// --- batch factor B: (prim, inv) threads per mesh threadgroup ---
	auto* dumTop = ctx->get_def_use_mgr();
	// Pre-index BuiltIn decorations once so chooseBatchSize is O(A + V) rather than O(A * V).
	std::unordered_map<uint32_t, spv::BuiltIn> varBuiltinMap;
	std::unordered_map<uint64_t, spv::BuiltIn> memberBuiltinMap;
	std::unordered_set<uint32_t> structHasBuiltinSet;
	for (Instruction& a : module->annotations()) {
		if (a.opcode() == spv::Op::OpDecorate && a.NumInOperands() >= 3 &&
			static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::BuiltIn) {
			varBuiltinMap[a.GetSingleWordInOperand(0)] = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(2));
		} else if (a.opcode() == spv::Op::OpMemberDecorate && a.NumInOperands() >= 4 &&
				   static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::BuiltIn) {
			uint32_t sid = a.GetSingleWordInOperand(0);
			uint32_t mid = a.GetSingleWordInOperand(1);
			memberBuiltinMap[(uint64_t(sid) << 32) | mid] = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(3));
			structHasBuiltinSet.insert(sid);
		}
	}
	bool outAccessesPointSize = false, outAccessesClip = false, outAccessesCull = false;
	uint32_t outClipLen = 0, outCullLen = 0;
	auto scanAccessedOutPerVertex = [&](uint32_t rootVarId, uint32_t structId, Instruction* st) {
		std::unordered_set<uint32_t> seen;
		std::function<void(uint32_t)> walk = [&](uint32_t curId) {
			if (!seen.insert(curId).second) { return; }
			std::vector<Instruction*> users;
			dumTop->ForEachUser(curId, [&](Instruction* u) { users.push_back(u); });
			for (Instruction* u : users) {
				spv::Op op = u->opcode();
				if (op == spv::Op::OpAccessChain || op == spv::Op::OpInBoundsAccessChain ||
					op == spv::Op::OpPtrAccessChain || op == spv::Op::OpInBoundsPtrAccessChain) {
					if (u->NumInOperands() < 1 || u->GetSingleWordInOperand(0) != curId) { continue; }
					uint32_t firstIdx = (op == spv::Op::OpPtrAccessChain || op == spv::Op::OpInBoundsPtrAccessChain) ? 2u : 1u;
					if (u->NumInOperands() <= firstIdx) {
						if (u->result_id()) { walk(u->result_id()); }
						continue;
					}
					Instruction* sel = dumTop->GetDef(u->GetSingleWordInOperand(firstIdx));
					uint32_t mIdx = 0;
					if (sel && sel->opcode() == spv::Op::OpConstant) { mIdx = sel->GetSingleWordInOperand(0); }
					else if (!sel || sel->opcode() != spv::Op::OpConstantNull) { continue; }
					auto mbIt = memberBuiltinMap.find((uint64_t(structId) << 32) | mIdx);
					if (mbIt == memberBuiltinMap.end()) { continue; }
					switch (mbIt->second) {
						case spv::BuiltIn::PointSize:
							outAccessesPointSize = true; break;
						case spv::BuiltIn::ClipDistance:
							outAccessesClip = true;
							if (mIdx < st->NumInOperands()) {
								outClipLen = std::max(outClipLen, std::max(1u, floatArrayLen(ctx, st->GetSingleWordInOperand(mIdx))));
							}
							break;
						case spv::BuiltIn::CullDistance:
							outAccessesCull = true;
							if (mIdx < st->NumInOperands()) {
								outCullLen = std::max(outCullLen, std::max(1u, floatArrayLen(ctx, st->GetSingleWordInOperand(mIdx))));
							}
							break;
						default: break;
					}
				} else if (op == spv::Op::OpCopyObject && u->NumInOperands() >= 1 &&
						   u->GetSingleWordInOperand(0) == curId && u->result_id()) {
					walk(u->result_id());
				} else if (op == spv::Op::OpSelect && u->NumInOperands() >= 3 &&
						   (u->GetSingleWordInOperand(1) == curId || u->GetSingleWordInOperand(2) == curId) &&
						   u->result_id()) {
					walk(u->result_id());
				} else if (op == spv::Op::OpPhi && u->result_id()) {
					for (uint32_t oi = 0; oi + 1 < u->NumInOperands(); oi += 2) {
						if (u->GetSingleWordInOperand(oi) == curId) { walk(u->result_id()); break; }
					}
				}
			}
		};
		walk(rootVarId);
	};

	uint64_t perVertexBytes = 16u;     // gl_Position (vec4)
	uint64_t perPrimitiveBytes = 16u;  // synthesized index tuple
	for (Instruction& var : module->types_values()) {
		if (var.opcode() != spv::Op::OpVariable) { continue; }
		if (static_cast<spv::StorageClass>(var.GetSingleWordInOperand(0)) != spv::StorageClass::Output) { continue; }
		uint32_t pointee = pointeeTypeId(ctx, var.type_id());
		Instruction* pt = pointee ? dumTop->GetDef(pointee) : nullptr;
		if ( !pt ) { continue; }
		auto vbIt = varBuiltinMap.find(var.result_id());
		if (vbIt != varBuiltinMap.end()) {
			spv::BuiltIn varBi = vbIt->second;
			if (varBi == spv::BuiltIn::Position) { continue; }  // pre-counted 16B
			if (varBi == spv::BuiltIn::PointSize) { perVertexBytes += 4u; continue; }
			if (varBi == spv::BuiltIn::ClipDistance) {
				outAccessesClip = true;
				outClipLen = std::max(outClipLen, std::max(1u, floatArrayLen(ctx, pointee)));
				continue;
			}
			if (varBi == spv::BuiltIn::CullDistance) {
				outAccessesCull = true;
				outCullLen = std::max(outCullLen, std::max(1u, floatArrayLen(ctx, pointee)));
				continue;
			}
			if (isPerPrimStandaloneBuiltin(varBi) || varBi == spv::BuiltIn::PrimitiveId) {
				perPrimitiveBytes += 4u;
				continue;
			}
		}
		if (pt->opcode() == spv::Op::OpTypeStruct) {
			if (structHasBuiltinSet.count(pointee) != 0) {
				scanAccessedOutPerVertex(var.result_id(), pointee, pt);
			} else {
				perVertexBytes += stagedByteSize(ctx, pointee);
			}
			continue;
		}
		perVertexBytes += stagedByteSize(ctx, pointee);
	}
	if (outClipLen > 8u || outCullLen > 8u) {
		return fail("GS->mesh: gl_ClipDistance/gl_CullDistance array length exceeds 8");
	}
	if (outAccessesPointSize) { perVertexBytes += 4u; }
	if (outAccessesClip)      { perVertexBytes += 4ull * std::max(1u, outClipLen); }
	if (outAccessesCull)      { perVertexBytes += 4ull * std::max(1u, outCullLen); }
	// Count CullPrimitiveEXT once even when both dynamicEmit and gl_CullDistance apply.
	const bool emitsCullPrimitive = cfg.dynamicEmit || outAccessesCull;
	if (emitsCullPrimitive) { perPrimitiveBytes += 4u; }

	// Subgroup isolation: force B = 1 when the GS uses GroupNonUniform* ops so distinct input
	// primitives never share a SIMD group.
	bool hasGroupNonUniform = false;
	for (Instruction& cap : module->capabilities()) {
		if (cap.opcode() != spv::Op::OpCapability) { continue; }
		switch (static_cast<spv::Capability>(cap.GetSingleWordInOperand(0))) {
			case spv::Capability::GroupNonUniform:
			case spv::Capability::GroupNonUniformVote:
			case spv::Capability::GroupNonUniformArithmetic:
			case spv::Capability::GroupNonUniformBallot:
			case spv::Capability::GroupNonUniformShuffle:
			case spv::Capability::GroupNonUniformShuffleRelative:
			case spv::Capability::GroupNonUniformClustered:
			case spv::Capability::GroupNonUniformQuad:
			case spv::Capability::GroupNonUniformPartitionedNV:
			case spv::Capability::GroupNonUniformRotateKHR:
				hasGroupNonUniform = true;
				break;
			default: break;
		}
	}

	// 1-thread-per-(prim, inv) + scratchless dynamic emit (threadV = maxV,
	// threadP = maxP) + guarded direct-mesh payload ceiling (29,696 B when direct-mesh eligible).
	const bool qualifiesForDirectMesh = !cfg.rasterSilent && (emitCount > 0u);
	const uint64_t byteCap = qualifiesForDirectMesh ? kMaxMetalMeshOutputBytes : kTGByteBudget;
	uint32_t threadV = cfg.maxVertices;
	uint32_t threadP = cfg.maxPrimitives;
	uint64_t vTerm = 0u, pTerm = 0u, stagedPerThread = 0u;
	bool stagedOverflow = __builtin_mul_overflow((uint64_t)threadV, perVertexBytes, &vTerm) ||
	                      __builtin_mul_overflow((uint64_t)threadP, perPrimitiveBytes, &pTerm) ||
	                      __builtin_add_overflow(vTerm, pTerm, &stagedPerThread);

	uint32_t B = kMaxTGVertices / threadV;
	B = std::min(B, kMaxTGPrimitives / threadP);
	if (stagedOverflow || stagedPerThread > byteCap) {
		B = 0u;
	} else if (stagedPerThread) {
		B = std::min(B, static_cast<uint32_t>(byteCap / stagedPerThread));
	}
	if (hasGroupNonUniform) { B = std::min(B, 1u); }
	constexpr uint32_t kSIMDGroupWidth = 32;
	if (B >= kSIMDGroupWidth) { B -= B % kSIMDGroupWidth; }
	if (B < 1) {
		return fail("GS->mesh: geometry-shader output too large for one Metal mesh threadgroup "
					"(max_vertices/primitives or staged bytes exceed the 256/256/29KB caps)");
	}
	cfg.batchSize = B;

	// --- module-level flip: Geometry -> MeshEXT ---------------------------------------------------
	// SPIR-V 1.5 promotes StorageBuffer8BitAccess / StorageBuffer16BitAccess to core (zero
	// extension strings needed under Vulkan 1.2/1.3).
	if (module->version() < 0x00010500u) { module->set_version(0x00010500u); }
	for (Instruction& cap : module->capabilities()) {
		// A ToNop'ed entry has NO operands — reading operand 0 on it is an out-of-bounds access
		// that a release build only survives by accident (an assert-enabled SPIRV-Tools aborts).
		if (cap.opcode() != spv::Op::OpCapability) { continue; }
		if (static_cast<spv::Capability>(cap.GetSingleWordInOperand(0)) == spv::Capability::Geometry) {
			cap.SetInOperand(0, {static_cast<uint32_t>(spv::Capability::MeshShadingEXT)});
		}
	}
	module->AddExtension(std::make_unique<Instruction>(
		ctx, spv::Op::OpExtension, 0, 0,
		Instruction::OperandList{
			Operand(SPV_OPERAND_TYPE_LITERAL_STRING, encodeLiteralString("SPV_EXT_mesh_shader"))}));
	// The MeshEXT module must not carry the TransformFeedback capability (the Xfb execution mode is
	// ToNop'ed with the rest below; or inactive-XFB strip clears the Xfb decorations).
	if (hasTransformFeedback) { ctx->RemoveCapability(spv::Capability::TransformFeedback); }
	entry->SetInOperand(0, {static_cast<uint32_t>(spv::ExecutionModel::MeshEXT)});
	for (Instruction& em : module->execution_modes()) {
		if (em.GetSingleWordInOperand(0) == entryFn) { em.ToNop(); }
	}
	spv::ExecutionMode topoMode = spv::ExecutionMode::OutputTrianglesEXT;
	switch (cfg.outputTopology) {
		case GSOutputTopology::Triangles: topoMode = spv::ExecutionMode::OutputTrianglesEXT; break;
		case GSOutputTopology::Lines:     topoMode = spv::ExecutionMode::OutputLinesEXT;     break;
		case GSOutputTopology::Points:    topoMode = spv::ExecutionMode::OutputPoints;       break;
	}
	auto addMode = [&](Instruction::OperandList ops) {
		module->AddExecutionMode(
			std::make_unique<Instruction>(ctx, spv::Op::OpExecutionMode, 0, 0, std::move(ops)));
	};
	addMode({idOp(entryFn), Operand(SPV_OPERAND_TYPE_EXECUTION_MODE, {static_cast<uint32_t>(spv::ExecutionMode::LocalSize)}),
			 litOp(B), litOp(1), litOp(1)});
	addMode({idOp(entryFn), Operand(SPV_OPERAND_TYPE_EXECUTION_MODE, {static_cast<uint32_t>(spv::ExecutionMode::OutputVertices)}),
			 litOp(B * threadV)});
	addMode({idOp(entryFn), Operand(SPV_OPERAND_TYPE_EXECUTION_MODE, {static_cast<uint32_t>(spv::ExecutionMode::OutputPrimitivesEXT)}),
			 litOp(B * threadP)});
	addMode({idOp(entryFn), Operand(SPV_OPERAND_TYPE_EXECUTION_MODE, {static_cast<uint32_t>(topoMode)})});

	// --- interface + body rewrite ---
	std::string rwErr;
	if ( !rewriteInterfaceAndBody(ctx, module, entry, cfg, rwErr, varStream, memberStream, streamEmits) ) { return fail(rwErr); }

	// --- serialize ---
	std::vector<uint32_t> out;
	module->ToBinary(&out, /*skip_nop*/ true);
	spirv = std::move(out);
	return true;
}

}  // namespace mvk
