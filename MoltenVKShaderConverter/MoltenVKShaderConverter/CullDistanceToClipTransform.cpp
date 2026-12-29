/*
 * CullDistanceToClipTransform.cpp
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
 * CullDistanceToClipTransform.cpp
 *
 * Cull-to-clip lowering (shaderCullDistance), tier A: BuiltIn CullDistance -> BuiltIn ClipDistance.
 */

#include "CullDistanceToClipTransform.h"
#include "SPIRVTransformIR.h"

#include <algorithm>
#include <utility>

namespace mvk {

using namespace spvir;

// ============================================================================================
// BuiltIn CullDistance -> BuiltIn ClipDistance transform.
// See CullDistanceToClipTransform.h for the transform contract.
//
// Structure: ALL module queries run first, all mutations run last, so nothing here depends on
// def-use freshness across its own edits. On Error the caller's `spirv` is never touched.
// ============================================================================================

CullToClipResult transformCullDistanceToClip(
	const std::vector<uint32_t>& inSpirv,
	std::vector<uint32_t>& outSpirv,
	std::string& errorMsg,
	uint32_t* cullSatFirst,
	uint32_t* cullSatEnd,
	const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants) {
	errorMsg.clear();
	if (cullSatFirst) { *cullSatFirst = 0xFFFFFFFFu; }
	if (cullSatEnd)   { *cullSatEnd = 0; }
	auto fail = [&](const std::string& m) {
		errorMsg = "cull->clip: " + m;
		return CullToClipResult::Error;
	};

	// --- raw pre-scan: bail before any parse work unless a CullDistance decoration exists ---
	// (this runs on every shader conversion, so the common path must stay near-free).
	{
		constexpr uint32_t kOpDecorate = 71, kOpMemberDecorate = 72;
		constexpr uint32_t kDecoBuiltIn = 11, kBuiltInCullDistance = 4;
		bool found = false;
		size_t w = 5;  // header words
		while (w < inSpirv.size() && !found) {
			uint32_t wc = inSpirv[w] >> 16, op = inSpirv[w] & 0xFFFFu;
			if (wc == 0 || w + wc > inSpirv.size()) { break; }  // malformed; let the real parser complain
			if (op == kOpDecorate && wc == 4 && inSpirv[w+2] == kDecoBuiltIn && inSpirv[w+3] == kBuiltInCullDistance) { found = true; }
			if (op == kOpMemberDecorate && wc == 5 && inSpirv[w+3] == kDecoBuiltIn && inSpirv[w+4] == kBuiltInCullDistance) { found = true; }
			w += wc;
		}
		if ( !found ) { return CullToClipResult::NotApplicable; }
	}

	// --- parse (unified SPV_ENV_VULKAN_1_3) ---
	ParsedModule parsed = buildVulkan13Module(inSpirv);
	if ( !parsed.ctx ) {
		return fail("failed to parse SPIR-V module" +
					(parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")")));
	}
	IRContext* ctx = parsed.ctx.get();
	expandDecorationGroups(ctx);
	if (hasSpecConstantOps(inSpirv)) {
		static const std::vector<std::pair<uint32_t, uint32_t>> kEmptySpecs;
		std::string scErr;
		if (!freezeSpecConstantsInContext(ctx, fixedSpecConstants ? *fixedSpecConstants : kEmptySpecs,
		                                  /*freezeAllDefaults=*/false, scErr)) {
			return fail("spec-const freeze failed: " + scErr);
		}
	}
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();
	auto* cm  = ctx->get_constant_mgr();

	// =========================== query phase (no mutations) ===========================

	// Decorations of interest.
	struct MemberDeco { Instruction* deco; uint32_t structId; uint32_t member; };
	std::vector<Instruction*> cullVarDecos;     // OpDecorate %var BuiltIn CullDistance
	std::vector<MemberDeco>   cullMemberDecos;  // OpMemberDecorate %struct N BuiltIn CullDistance
	std::vector<uint32_t>     clipVarIds;       // standalone ClipDistance variables
	// structId -> clip member index (at most one per struct)
	std::vector<std::pair<uint32_t, uint32_t>> clipMembers;
	bool hasClipCapability = false;
	for (Instruction& cap : module->capabilities()) {
		if (static_cast<spv::Capability>(cap.GetSingleWordInOperand(0)) == spv::Capability::ClipDistance) {
			hasClipCapability = true;
		}
	}
	for (Instruction& a : module->annotations()) {
		if (a.opcode() == spv::Op::OpDecorate &&
			static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::BuiltIn) {
			auto bi = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(2));
			if (bi == spv::BuiltIn::CullDistance)      { cullVarDecos.push_back(&a); }
			else if (bi == spv::BuiltIn::ClipDistance) { clipVarIds.push_back(a.GetSingleWordInOperand(0)); }
		} else if (a.opcode() == spv::Op::OpMemberDecorate &&
				   static_cast<spv::Decoration>(a.GetSingleWordInOperand(2)) == spv::Decoration::BuiltIn) {
			auto bi = static_cast<spv::BuiltIn>(a.GetSingleWordInOperand(3));
			if (bi == spv::BuiltIn::CullDistance) {
				cullMemberDecos.push_back({&a, a.GetSingleWordInOperand(0), a.GetSingleWordInOperand(1)});
			} else if (bi == spv::BuiltIn::ClipDistance) {
				clipMembers.emplace_back(a.GetSingleWordInOperand(0), a.GetSingleWordInOperand(1));
			}
		}
	}

	// Classify the uses of an interface variable: element access chains (>= minIndices index
	// operands) vs administrative refs (entry interface / decorations / debug names); anything
	// else (whole-array OpLoad/OpStore/OpCopyMemory, function-call args, ...) is unsupported.
	auto collectChains = [&](uint32_t varId, uint32_t minIndices,
							 std::vector<Instruction*>& chains) -> bool {
		bool ok = true;
		dum->ForEachUser(varId, [&](Instruction* u) {
			switch (u->opcode()) {
				case spv::Op::OpAccessChain:
				case spv::Op::OpInBoundsAccessChain:
					if (u->GetSingleWordInOperand(0) == varId) {
						if (u->NumInOperands() >= 1 + minIndices) { chains.push_back(u); }
						else { ok = false; }
					} else { ok = false; }  // the var as an *index* of another chain: impossible, be safe
					break;
				case spv::Op::OpEntryPoint:
				case spv::Op::OpDecorate:
				case spv::Op::OpName:
					break;
				default:
					ok = false;
					break;
			}
		});
		return ok;
	};

	// ---- standalone variables (the DXVK shape) ----
	struct StandalonePlan {
		Instruction* deco;                       // the BuiltIn CullDistance OpDecorate
		Instruction* cullVar;                    // the cull variable
		Instruction* clipVar;                    // matching clip variable (same storage class), or null
		std::vector<Instruction*> cullChains;    // element chains into the cull variable
		uint32_t offset = 0;                     // index shift into the merged clip array
		uint32_t newLen = 0;                     // merged clip array length (0 = no resize)
		uint32_t satFirst = 0, satEnd = 0;       // cull-born clip element range (for saturation)
		bool isOutput = false;                   // rewrite targets the Output storage class
	};
	std::vector<StandalonePlan> standalone;
	for (Instruction* deco : cullVarDecos) {
		StandalonePlan plan{};
		plan.deco = deco;
		uint32_t cullId = deco->GetSingleWordInOperand(0);
		plan.cullVar = dum->GetDef(cullId);
		if ( !plan.cullVar || plan.cullVar->opcode() != spv::Op::OpVariable ) {
			return fail("BuiltIn CullDistance on a non-variable");
		}
		auto sc = static_cast<spv::StorageClass>(plan.cullVar->GetSingleWordInOperand(0));
		if (sc != spv::StorageClass::Input && sc != spv::StorageClass::Output) {
			return fail("standalone gl_CullDistance in an unexpected storage class");
		}
		uint32_t n = floatArrayLen(ctx, pointeeTypeId(ctx, plan.cullVar->type_id()));
		if ( !n ) { return fail("gl_CullDistance is not a literal-length float array"); }
		if ( !collectChains(cullId, 1, plan.cullChains) ) {
			return fail("unsupported whole-array access to gl_CullDistance");
		}
		plan.isOutput = (sc == spv::StorageClass::Output);
		plan.satFirst = 0;
		plan.satEnd = n;   // no clip var: the whole (re-typed) array is cull-born
		// Matching standalone clip variable in the same storage class.
		for (uint32_t clipId : clipVarIds) {
			Instruction* cv = dum->GetDef(clipId);
			if (cv && cv->opcode() == spv::Op::OpVariable &&
				static_cast<spv::StorageClass>(cv->GetSingleWordInOperand(0)) == sc) {
				plan.clipVar = cv;
				break;
			}
		}
		if (plan.clipVar) {
			uint32_t m = floatArrayLen(ctx, pointeeTypeId(ctx, plan.clipVar->type_id()));
			if ( !m ) { return fail("gl_ClipDistance is not a literal-length float array"); }
			std::vector<Instruction*> clipChains;
			if ( !collectChains(plan.clipVar->result_id(), 1, clipChains) ) {
				return fail("unsupported whole-array access to gl_ClipDistance during merge");
			}
			// The offset is the clip array's DECLARED size, not its accessed extent: Vulkan
			// requires the interface declarations to match across stages, so every stage
			// derives the same packing from its own module. (DXVK writes everything it
			// declares, so the [0, m) slots are always defined.)
			plan.offset = m;
			plan.newLen = m + n;
			plan.satFirst = m;
			plan.satEnd = m + n;
			if (plan.clipVar->NumInOperands() > 1) {  // initializer would need retyping too
				return fail("cannot resize an initialized gl_ClipDistance");
			}
		}
		standalone.push_back(std::move(plan));
	}

	// ---- block members (the glslang shapes) ----
	struct BlockPlan {
		MemberDeco deco;
		int32_t clipMember = -1;                   // clip member in the same struct, or -1
		std::vector<Instruction*> memberChains;    // chains selecting the cull member (selector operand precomputed)
		std::vector<uint32_t> selectorPos;         // in-operand index of the member selector, per chain
		uint32_t mergeOffset = 0;                  // both-in-use merge: cull element e -> clip element e+offset
		uint32_t mergedLen = 0;                    // both-in-use merge: resize the clip member to this length
		uint32_t satFirst = 0, satEnd = 0;         // cull-born clip element range (for saturation)
		bool hasOutputVar = false;                 // a matched variable lives in the Output storage class
	};
	std::vector<BlockPlan> blocks;
	for (const MemberDeco& md : cullMemberDecos) {
		BlockPlan plan{md, -1, {}, {}, 0, 0};
		for (auto& [sId, mIdx] : clipMembers) {
			if (sId == md.structId) { plan.clipMember = (int32_t)mIdx; break; }
		}
		// Every variable whose pointee is this struct or an array of it.
		uint32_t cullLen = 0, clipLen = 0;
		{
			Instruction* structInst = dum->GetDef(md.structId);
			if ( !structInst ) { return fail("dangling CullDistance member decoration"); }
			cullLen = floatArrayLen(ctx, structInst->GetSingleWordInOperand(md.member));
			if ( !cullLen ) { return fail("block gl_CullDistance member is not a literal-length float array"); }
			if (plan.clipMember >= 0) {
				clipLen = floatArrayLen(ctx, structInst->GetSingleWordInOperand((uint32_t)plan.clipMember));
				if ( !clipLen ) { return fail("block gl_ClipDistance member is not a literal-length float array"); }
			}
		}
		bool clipAccessed = false;
		bool clipWholeMember = false, cullWholeMember = false;
		for (Instruction& v : module->types_values()) {
			if (v.opcode() != spv::Op::OpVariable) { continue; }
			uint32_t pointee = pointeeTypeId(ctx, v.type_id());
			Instruction* pt = pointee ? dum->GetDef(pointee) : nullptr;
			uint32_t selPos = 0;  // in-operand index of the member selector in chains on this var
			if (pt && pt->opcode() == spv::Op::OpTypeStruct && pointee == md.structId) {
				selPos = 1;
			} else if (pt && pt->opcode() == spv::Op::OpTypeArray &&
					   pt->GetSingleWordInOperand(0) == md.structId) {
				selPos = 2;
			} else {
				continue;
			}
			if (static_cast<spv::StorageClass>(v.GetSingleWordInOperand(0)) == spv::StorageClass::Output) {
				plan.hasOutputVar = true;
			}
			std::vector<Instruction*> chains;
			if ( !collectChains(v.result_id(), selPos, chains) ) {
				return fail("unsupported whole-block access to a gl_PerVertex block with gl_CullDistance");
			}
			for (Instruction* ch : chains) {
				Instruction* sel = dum->GetDef(ch->GetSingleWordInOperand(selPos));
				if ( !sel || sel->opcode() != spv::Op::OpConstant ) {
					return fail("non-constant gl_PerVertex member selector");
				}
				uint32_t member = sel->GetSingleWordInOperand(0);
				if (member == md.member) {
					if (ch->NumInOperands() == 1 + selPos) { cullWholeMember = true; }
					plan.memberChains.push_back(ch);
					plan.selectorPos.push_back(selPos);
				} else if (plan.clipMember >= 0 && member == (uint32_t)plan.clipMember) {
					clipAccessed = true;
					if (ch->NumInOperands() == 1 + selPos) { clipWholeMember = true; }
				}
			}
		}
		if (plan.clipMember >= 0) {
			if (clipAccessed) {
				// Both members in use (the CTS clipping.user_defined.clip_cull_distance N_M
				// shape): MERGE — resize the clip member to clipLen+cullLen and redirect every
				// cull element access to clip element e+clipLen. Element chains into the clip
				// member need no change; whole-member chains on EITHER side cannot survive a
				// resize/offset (their loaded array type changes), so those keep a reject.
				// The combined length is bounded by the advertised limits
				// (maxCombinedClipAndCullDistances = 8 = Metal's [[clip_distance]] cap).
				if (clipWholeMember || cullWholeMember) {
					return fail("whole-member gl_ClipDistance/gl_CullDistance access with a merged clip array");
				}
				if (clipLen + cullLen > 8) {
					return fail("combined gl_ClipDistance + gl_CullDistance exceeds 8 components");
				}
				plan.mergeOffset = clipLen;
				plan.mergedLen = clipLen + cullLen;
				plan.satFirst = clipLen;
				plan.satEnd = clipLen + cullLen;
			} else {
				// Clip member declared but unused: redirect into its slots at offset 0 — only
				// sound while the cull values fit inside it (the implicit-gl_PerVertex common
				// case; whole-member cull chains redirect cleanly only size-for-size).
				if (cullWholeMember && cullLen != clipLen) {
					return fail("whole-member gl_CullDistance access with mismatched clip size");
				}
				if (cullLen > clipLen) {
					return fail("block gl_CullDistance is larger than the declared gl_ClipDistance member");
				}
				plan.satFirst = 0;
				plan.satEnd = cullLen;   // redirect at offset 0: elements [0, cullLen) are cull-born
			}
		}
		else {
			plan.satFirst = 0;
			plan.satEnd = cullLen;   // decoration flip: the whole (former cull) member is cull-born
		}
		blocks.push_back(std::move(plan));
	}

	// Nothing to do? glslang's IMPLICIT gl_PerVertex block decorates a CullDistance member on
	// every shader, accessed or not — an unaccessed member has zero codegen impact (the MSL
	// backend skips inactive members; every shader ever compiled ships one), so bail before
	// mutating and keep the common no-cull module byte-identical into SPIRV-Cross.
	{
		bool anyWork = !standalone.empty();
		for (const BlockPlan& plan : blocks) { anyWork = anyWork || !plan.memberChains.empty(); }
		if ( !anyWork ) { return CullToClipResult::NotApplicable; }
	}

	// =========================== mutation phase (no more queries) ===========================

	bool needClipCapability = false;

	for (StandalonePlan& plan : standalone) {
		if ( !plan.clipVar ) {
			// No clip array in this storage class: the rewrite is just the decoration flip.
			plan.deco->SetInOperand(2, {static_cast<uint32_t>(spv::BuiltIn::ClipDistance)});
			needClipCapability = true;
			continue;
		}
		// Merge into the clip array. Resize first if needed: the fresh types/constant are
		// appended at the END of the types-values section, so the (re-typed) variable must be
		// re-created there too — a forward type reference from its original position would be
		// invalid SPIR-V. Decorations, entry-point interface lists and function bodies may all
		// forward-reference the variable id, so those need no change.
		if (plan.newLen) {
			uint32_t lenC = cm->GetUIntConstId(plan.newLen);
			uint32_t tFloat = ctx->get_type_mgr()->GetFloatTypeId();
			uint32_t newArr = 0, newPtr = 0;
			auto sc = static_cast<spv::StorageClass>(plan.clipVar->GetSingleWordInOperand(0));
			{
				uint32_t id = ctx->TakeNextId();
				auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpTypeArray, 0, id,
					Instruction::OperandList{idOp(tFloat), idOp(lenC)});
				Instruction* raw = inst.get();
				module->AddType(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
				newArr = id;
			}
			{
				uint32_t id = ctx->TakeNextId();
				auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpTypePointer, 0, id,
					Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)}),
											 idOp(newArr)});
				Instruction* raw = inst.get();
				module->AddType(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
				newPtr = id;
			}
			uint32_t clipId = plan.clipVar->result_id();
			plan.clipVar->ToNop();
			auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpVariable, newPtr, clipId,
				Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)})});
			Instruction* raw = inst.get();
			module->AddGlobalValue(std::move(inst));
			dum->AnalyzeInstDefUse(raw);
			plan.clipVar = raw;
		}
		uint32_t clipId = plan.clipVar->result_id();
		for (Instruction* ch : plan.cullChains) {
			ch->SetInOperand(0, {clipId});
			if (plan.offset) {
				uint32_t idxId = ch->GetSingleWordInOperand(1);
				Instruction* idx = dum->GetDef(idxId);
				if (idx && idx->opcode() == spv::Op::OpConstant) {
					ch->SetInOperand(1, {cm->GetUIntConstId(idx->GetSingleWordInOperand(0) + plan.offset)});
				} else {
					// Dynamic index: idx + offset, in the index's own integer type.
					uint32_t idxType = idx ? idx->type_id() : 0;
					if ( !idxType ) { return fail("could not type a dynamic gl_CullDistance index"); }
					uint32_t offC = cm->GetUIntConstId(plan.offset);
					uint32_t addId = ctx->TakeNextId();
					auto add = std::make_unique<Instruction>(ctx, spv::Op::OpIAdd, idxType, addId,
						Instruction::OperandList{idOp(idxId), idOp(offC)});
					Instruction* rawAdd = add.get();
					ch->InsertBefore(std::move(add));
					dum->AnalyzeInstDefUse(rawAdd);
					ch->SetInOperand(1, {addId});
				}
			}
		}
		// Retire the cull variable: entry-point interface entries, decorations, names, the var.
		uint32_t cullId = plan.cullVar->result_id();
		for (Instruction& ep : module->entry_points()) {
			for (uint32_t i = ep.NumInOperands(); i-- > 3; ) {   // 0=model 1=fn 2=name 3+=interface
				if (ep.GetSingleWordInOperand(i) == cullId) { ep.RemoveInOperand(i); }
			}
		}
		for (Instruction& a : module->annotations()) {
			if ((a.opcode() == spv::Op::OpDecorate || a.opcode() == spv::Op::OpMemberDecorate) &&
				a.GetSingleWordInOperand(0) == cullId) { a.ToNop(); }
		}
		module->ForEachInst([&](Instruction* i) {
			if ((i->opcode() == spv::Op::OpName || i->opcode() == spv::Op::OpMemberName) &&
				i->GetSingleWordInOperand(0) == cullId) { i->ToNop(); }
		});
		plan.cullVar->ToNop();
	}

	for (BlockPlan& plan : blocks) {
		// An unaccessed cull member is a semantic no-op WITHIN this module — but when the block
		// also declares an ACCESSED clip member (mergedLen set), the resize must still happen:
		// the adjacent stage derives the same block from ITS module, where the cull member may
		// be accessed and merged, and Vulkan interface matching makes the record layouts meet
		// across the boundary (found as TESC gl_in staying clip[1] against a VS record merged
		// to clip[8] — the whole clip slice mis-read, garbage clipping). Residual hole: a stage
		// accessing NEITHER member still skips (anyWork gating) — no CTS shape does that.
		if (plan.memberChains.empty() && !plan.mergedLen) { continue; }
		if (plan.clipMember < 0) {
			// No clip member in the block: flip the member decoration.
			plan.deco.deco->SetInOperand(3, {static_cast<uint32_t>(spv::BuiltIn::ClipDistance)});
			needClipCapability = true;
			continue;
		}
		// Both-in-use merge: resize the clip member to clipLen+cullLen IN PLACE on the struct
		// type. The fresh length constant + array type must be defined BEFORE the struct, so
		// they are found-or-created and inserted right before it (constant manager / type
		// manager append at the section END, which would forward-reference from the struct).
		if (plan.mergedLen) {
			Instruction* structInst = dum->GetDef(plan.deco.structId);
			uint32_t tFloat = ctx->get_type_mgr()->GetFloatTypeId();
			uint32_t tUint32 = ctx->get_type_mgr()->GetUIntTypeId();
			// The length constant: reuse only if it already precedes the struct; otherwise a
			// fresh (duplicate-value) constant before the struct is valid SPIR-V and avoids an
			// ordering audit of the whole section.
			uint32_t lenC = 0;
			for (Instruction& t : module->types_values()) {
				if (&t == structInst) { break; }
				if (t.opcode() == spv::Op::OpConstant && t.type_id() == tUint32 &&
					t.NumInOperands() == 1 && t.GetInOperand(0).words.size() == 1 &&
					t.GetSingleWordInOperand(0) == plan.mergedLen) { lenC = t.result_id(); break; }
			}
			if ( !lenC ) {
				lenC = ctx->TakeNextId();
				auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpConstant, tUint32, lenC,
					Instruction::OperandList{Operand(SPV_OPERAND_TYPE_LITERAL_INTEGER, {plan.mergedLen})});
				Instruction* raw = inst.get();
				structInst->InsertBefore(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
			}
			// The array type: OpTypeArray must be UNIQUE per (elem, length-id) — reuse only a
			// definition that precedes the struct; array types referencing lenC can only have
			// been created here, immediately before the struct, so a linear pre-struct scan is
			// exact.
			uint32_t newArr = 0;
			for (Instruction& t : module->types_values()) {
				if (&t == structInst) { break; }
				if (t.opcode() == spv::Op::OpTypeArray && t.NumInOperands() == 2 &&
					t.GetSingleWordInOperand(0) == tFloat && t.GetSingleWordInOperand(1) == lenC) {
					newArr = t.result_id(); break;
				}
			}
			if ( !newArr ) {
				newArr = ctx->TakeNextId();
				auto inst = std::make_unique<Instruction>(ctx, spv::Op::OpTypeArray, 0, newArr,
					Instruction::OperandList{idOp(tFloat), idOp(lenC)});
				Instruction* raw = inst.get();
				structInst->InsertBefore(std::move(inst));
				dum->AnalyzeInstDefUse(raw);
			}
			structInst->SetInOperand((uint32_t)plan.clipMember, {newArr});
		}
		// Redirect cull-member selectors onto the clip member (element offset = mergeOffset for
		// the both-in-use merge; 0 when redirecting into an unaccessed clip member). The cull
		// member stays declared but ends up unreferenced, which the MSL backend already skips
		// (every implicit gl_PerVertex block ships an unused CullDistance member today).
		for (size_t i = 0; i < plan.memberChains.size(); ++i) {
			Instruction* ch = plan.memberChains[i];
			uint32_t selPos = plan.selectorPos[i];
			Instruction* sel = dum->GetDef(ch->GetSingleWordInOperand(selPos));
			Instruction* selType = dum->GetDef(sel->type_id());
			bool isSigned = selType && selType->opcode() == spv::Op::OpTypeInt && selType->GetSingleWordInOperand(1) == 1;
			uint32_t newSel = isSigned ? cm->GetSIntConstId((int32_t)plan.clipMember)
									   : cm->GetUIntConstId((uint32_t)plan.clipMember);
			ch->SetInOperand(selPos, {newSel});
			if (plan.mergeOffset && ch->NumInOperands() > 1 + selPos) {
				uint32_t idxPos = selPos + 1;
				uint32_t idxId = ch->GetSingleWordInOperand(idxPos);
				Instruction* idx = dum->GetDef(idxId);
				if (idx && idx->opcode() == spv::Op::OpConstant) {
					Instruction* idxType = dum->GetDef(idx->type_id());
					bool idxSigned = idxType && idxType->opcode() == spv::Op::OpTypeInt && idxType->GetSingleWordInOperand(1) == 1;
					uint32_t shifted = idxSigned
						? cm->GetSIntConstId((int32_t)idx->GetSingleWordInOperand(0) + (int32_t)plan.mergeOffset)
						: cm->GetUIntConstId(idx->GetSingleWordInOperand(0) + plan.mergeOffset);
					ch->SetInOperand(idxPos, {shifted});
				} else {
					// Dynamic index (clip_cull_distance_dynamic_index): idx + offset in the
					// index's own integer type, same as the standalone merge above.
					uint32_t idxType = idx ? idx->type_id() : 0;
					if ( !idxType ) { return fail("could not type a dynamic block gl_CullDistance index"); }
					Instruction* idxTypeInst = dum->GetDef(idxType);
					bool idxSigned = idxTypeInst && idxTypeInst->opcode() == spv::Op::OpTypeInt && idxTypeInst->GetSingleWordInOperand(1) == 1;
					uint32_t offC = idxSigned ? cm->GetSIntConstId((int32_t)plan.mergeOffset)
											  : cm->GetUIntConstId(plan.mergeOffset);
					uint32_t addId = ctx->TakeNextId();
					auto add = std::make_unique<Instruction>(ctx, spv::Op::OpIAdd, idxType, addId,
						Instruction::OperandList{idOp(idxId), idOp(offC)});
					Instruction* rawAdd = add.get();
					ch->InsertBefore(std::move(add));
					dum->AnalyzeInstDefUse(rawAdd);
					ch->SetInOperand(idxPos, {addId});
				}
			}
		}
	}

	if (needClipCapability && !hasClipCapability) {
		module->AddCapability(std::make_unique<Instruction>(
			ctx, spv::Op::OpCapability, 0, 0,
			Instruction::OperandList{Operand(SPV_OPERAND_TYPE_CAPABILITY,
											 {static_cast<uint32_t>(spv::Capability::ClipDistance)})}));
	}

	// --- report the OUTPUT-side cull-born clip element range for the MSL saturation hook ---
	// (one unambiguous range only; distinct competing ranges leave it unset — behavior then
	// stays today's raw merge, never a wrong saturation).
	if (cullSatFirst && cullSatEnd) {
		uint32_t f = 0xFFFFFFFFu, e = 0;
		bool conflict = false;
		auto consider = [&](bool applies, uint32_t pf, uint32_t pe) {
			if ( !applies || pe == 0 ) { return; }
			if (f == 0xFFFFFFFFu) { f = pf; e = pe; }
			else if (f != pf || e != pe) { conflict = true; }
		};
		for (const StandalonePlan& p : standalone) { consider(p.isOutput, p.satFirst, p.satEnd); }
		for (const BlockPlan& p : blocks) { consider(p.hasOutputVar && !p.memberChains.empty(), p.satFirst, p.satEnd); }
		if ( !conflict && f != 0xFFFFFFFFu ) {
			*cullSatFirst = f;
			*cullSatEnd = e;
		}
	}

	// --- serialize ---
	std::vector<uint32_t> out;
	module->ToBinary(&out, /*skip_nop*/ true);
	outSpirv = std::move(out);
	return CullToClipResult::Transformed;
}

CullToClipResult transformCullDistanceToClip(
	std::vector<uint32_t>& spirv,
	std::string& errorMsg,
	uint32_t* cullSatFirst,
	uint32_t* cullSatEnd,
	const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants) {
	return transformCullDistanceToClip(spirv, spirv, errorMsg, cullSatFirst, cullSatEnd, fixedSpecConstants);
}

bool hasCullDistanceDecoration(const std::vector<uint32_t>& spirv) {
	if (spirv.size() < 6) { return false; }
	constexpr uint32_t kOpDecorate = 71, kOpMemberDecorate = 72, kOpFunction = 54;
	constexpr uint32_t kDecBuiltIn = 11, kBuiltInCullDistance = 4;
	size_t w = 5;
	while (w < spirv.size()) {
		uint32_t wc = spirv[w] >> 16, op = spirv[w] & 0xFFFFu;
		if (wc == 0 || w + wc > spirv.size()) { break; }
		if (op == kOpDecorate && wc >= 4 && spirv[w+2] == kDecBuiltIn && spirv[w+3] == kBuiltInCullDistance) {
			return true;
		}
		if (op == kOpMemberDecorate && wc >= 5 && spirv[w+3] == kDecBuiltIn && spirv[w+4] == kBuiltInCullDistance) {
			return true;
		}
		if (op == kOpFunction) { break; }
		w += wc;
	}
	return false;
}

}  // namespace mvk
