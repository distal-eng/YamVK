/*
 * SPIRVTransformIR.cpp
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
 * SPIRVTransformIR.cpp
 *
 * Shared SPIRV-Tools IR parsing, pass execution, and layout/type helpers for MoltenVKShaderConverter's
 * binary-to-binary SPIR-V transform passes. All SPIRV-Tools optimizer pass headers are confined to
 * this translation unit.
 */

#include "SPIRVTransformIR.h"
#include "spirv-tools/libspirv.h"

// Pre-pass chain that flattens constant-bound loops to straight-line code (see
// flattenStructuredControlFlow) and inlines entry helpers (see inlineAndMergeEntryHelpers):
// these are stock SPIRV-Tools opt passes the runtime converter already links (opt::BuildModule
// pulls the same archive). Running each Pass directly via Pass::Run() avoids constructing a
// PassManager around individual passes.
#include "source/opt/dominator_analysis.h"
#include "source/opt/ssa_rewrite_pass.h"
#include "source/opt/loop_unroller.h"
#include "source/opt/loop_descriptor.h"
#include "source/opt/dead_branch_elim_pass.h"
#include "source/opt/block_merge_pass.h"
#include "source/opt/inline_exhaustive_pass.h"
#include "source/opt/merge_return_pass.h"
#include "source/opt/eliminate_dead_functions_pass.h"
#include "source/opt/fold_spec_constant_op_and_composite_pass.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace mvk {
namespace spvir {

namespace {

/**
 * Run a SPIRV-Tools pass directly (no PassManager), with a message consumer attached.
 *
 * A Pass carries its OWN `Pass::consumer_`, SEPARATE from the IRContext's, and `Pass::Pass()`
 * default-constructs it EMPTY. Normally the PassManager injects one per pass
 * (`pass_manager.h`: `passes_.back()->SetMessageConsumer(consumer_)`), but we run passes
 * directly — so a pass that emits any diagnostic invokes an empty std::function and throws
 * `std::bad_function_call`, which ABORTS instead of failing cleanly. `ctx->SetMessageConsumer`
 * does NOT help: it sets a different object.
 *
 * That is not hypothetical: `InlinePass::IsInlinableFunctionCall` emits a warning for a callee
 * whose return is not its last instruction (an early return), so ANY geometry shader with an
 * early-returning helper aborted here.
 */
template <typename PassT>
void runPass(PassT& pass, IRContext* ctx) {
	if (ctx->consumer()) {
		pass.SetMessageConsumer(ctx->consumer());
	} else {
		pass.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char*) {});
	}
	pass.Run(ctx);
}

}  // namespace

ParsedModule buildVulkan13Module(const std::vector<uint32_t>& spirv) {
	ParsedModule res;
	res.errorLog = std::make_shared<std::string>();
	auto errBuf = res.errorLog;
	auto consumer = [errBuf](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
		if (!errBuf->empty()) { *errBuf += "; "; }
		if (msg) { *errBuf += msg; }
	};
	res.ctx = spvtools::BuildModule(SPV_ENV_VULKAN_1_3, consumer, spirv.data(), spirv.size());
	if (res.ctx) {
		// BuildModule uses the consumer only during parsing; the resulting context otherwise carries a
		// default-constructed (empty) MessageConsumer. Some opt passes (reached e.g. by float16
		// OpCompositeInsert modules) emit a diagnostic mid-run — invoking that empty std::function
		// aborts with std::bad_function_call. Bind the consumer so pass diagnostics are captured, not fatal.
		res.ctx->SetMessageConsumer(consumer);
	}
	return res;
}

bool compactSparseSPIRVBinaryIds(std::vector<uint32_t>& spirv, std::string& err) {
	constexpr size_t kMaxSPIRVBinaryWords = 4000000u;
	constexpr uint32_t kSparseIdBoundThreshold = 1000000u;
	if (spirv.size() > kMaxSPIRVBinaryWords) {
		err = "GS->mesh: SPIR-V binary (" + std::to_string(spirv.size()) +
			  " words) exceeds maximum SPIR-V binary word limit (4000000)";
		return false;
	}
	if (spirv.size() < 5u || spirv[3] <= kSparseIdBoundThreshold) {
		return true;
	}
	struct CompactCtx {
		const uint32_t* bufBase = nullptr;
		size_t bufSize = 0;
		std::unordered_map<uint32_t, uint32_t> remap;
		std::vector<size_t> idPositions;
		uint32_t nextId = 1u;
		bool invalid = false;
	};
	CompactCtx cctx;
	cctx.bufBase = spirv.data();
	cctx.bufSize = spirv.size();
	cctx.idPositions.reserve(spirv.size() / 2u);
	auto parsedInstCb = [](void* userData, const spv_parsed_instruction_t* inst) -> spv_result_t {
		auto* st = static_cast<CompactCtx*>(userData);
		if (!inst || !inst->words || inst->words < st->bufBase ||
			static_cast<size_t>(inst->words - st->bufBase) + inst->num_words > st->bufSize) {
			st->invalid = true;
			return SPV_ERROR_INVALID_BINARY;
		}
		const size_t base = static_cast<size_t>(inst->words - st->bufBase);
		for (uint16_t oi = 0; oi < inst->num_operands; ++oi) {
			const spv_parsed_operand_t& op = inst->operands[oi];
			switch (op.type) {
				case SPV_OPERAND_TYPE_ID:
				case SPV_OPERAND_TYPE_TYPE_ID:
				case SPV_OPERAND_TYPE_RESULT_ID:
				case SPV_OPERAND_TYPE_MEMORY_SEMANTICS_ID:
				case SPV_OPERAND_TYPE_SCOPE_ID: {
					const size_t pos = base + op.offset;
					if (pos >= st->bufSize) { st->invalid = true; return SPV_ERROR_INVALID_BINARY; }
					const uint32_t rawId = inst->words[op.offset];
					if (rawId == 0u) { st->invalid = true; return SPV_ERROR_INVALID_ID; }
					auto it = st->remap.find(rawId);
					if (it == st->remap.end()) {
						if (st->nextId == UINT32_MAX) { st->invalid = true; return SPV_ERROR_INVALID_ID; }
						st->remap.emplace(rawId, st->nextId++);
					}
					st->idPositions.push_back(pos);
					break;
				}
				default:
					break;
			}
		}
		return SPV_SUCCESS;
	};
	spv_context spvCtx = spvContextCreate(SPV_ENV_VULKAN_1_3);
	if (!spvCtx) {
		err = "GS->mesh: failed to create SPIR-V parser context for ID compaction";
		return false;
	}
	spv_diagnostic diag = nullptr;
	spv_result_t rc = spvBinaryParse(spvCtx, &cctx, spirv.data(), spirv.size(),
									 nullptr, parsedInstCb, &diag);
	std::string diagMsg;
	if (diag && diag->error) { diagMsg = diag->error; }
	spvDiagnosticDestroy(diag);
	spvContextDestroy(spvCtx);
	if (rc != SPV_SUCCESS || cctx.invalid) {
		err = "GS->mesh: sparse ID compaction failed" + (diagMsg.empty() ? std::string() : (" (" + diagMsg + ")"));
		return false;
	}
	for (size_t pos : cctx.idPositions) {
		spirv[pos] = cctx.remap[spirv[pos]];
	}
	spirv[3] = cctx.nextId;
	return true;
}

Instruction* findGeometryEntryPoint(Module* module) {
	for (Instruction& ep : module->entry_points()) {
		if (static_cast<spv::ExecutionModel>(ep.GetSingleWordInOperand(0)) == spv::ExecutionModel::Geometry) {
			return &ep;
		}
	}
	return nullptr;
}

Function* findFunction(Module* module, uint32_t fnId) {
	for (Function& f : *module) {
		if (f.result_id() == fnId) { return &f; }
	}
	return nullptr;
}

bool moduleHasStructuredControlFlow(IRContext* ctx) {
	for (Function& f : *ctx->module()) {
		for (BasicBlock& bb : f) {
			if (bb.GetLoopMergeInst() || bb.GetMergeInst()) { return true; }
		}
	}
	return false;
}

size_t moduleInstructionCount(IRContext* ctx) {
	size_t n = 0;
	for (Function& f : *ctx->module()) {
		f.ForEachInst([&](Instruction*) { ++n; });
	}
	return n;
}

void mergeFunctionReturns(IRContext* ctx) {
	// InlinePass REFUSES to inline a callee whose return is not its last instruction and
	// says so itself: "We rely on the merge-return pass to handle the early return case
	// in advance." A helper or entry function with an early return (`if (x) return; ...`)
	// is ordinary shader code, so run MergeReturn to give every function a single exit block.
	spvtools::opt::MergeReturnPass mrp;
	runPass(mrp, ctx);
}

void inlineAndMergeEntryHelpers(IRContext* ctx) {
	mergeFunctionReturns(ctx);
	spvtools::opt::InlineExhaustivePass inliner;
	runPass(inliner, ctx);
	spvtools::opt::EliminateDeadFunctionsPass edf;
	runPass(edf, ctx);
	spvtools::opt::BlockMergePass bmp;
	runPass(bmp, ctx);
}

bool classifyStaticEmitOrder(IRContext* ctx, Function* fn,
                             std::vector<BasicBlock*>& outRPOBlocks,
                             BasicBlock*& outExitBlk) {
	outRPOBlocks.clear();
	outExitBlk = nullptr;
	if (!fn || fn->begin() == fn->end()) { return false; }

	ctx->cfg()->ForEachBlockInReversePostOrder(fn->entry().get(), [&](BasicBlock* bb) {
		outRPOBlocks.push_back(bb);
	});
	if (outRPOBlocks.empty()) { return false; }

	std::vector<BasicBlock*> returnBlocks;
	std::vector<BasicBlock*> emitBlocks;
	bool hasEarlyTerminate = false;
	for (BasicBlock* bb : outRPOBlocks) {
		const Instruction* term = bb->terminator();
		if (term) {
			spv::Op top = term->opcode();
			if (top == spv::Op::OpReturn) {
				returnBlocks.push_back(bb);
			} else if (top == spv::Op::OpKill || top == spv::Op::OpTerminateInvocation) {
				hasEarlyTerminate = true;
			}
		}
		bool hasMarker = false;
		for (const Instruction& inst : *bb) {
			switch (inst.opcode()) {
				case spv::Op::OpEmitVertex:
				case spv::Op::OpEndPrimitive:
				case spv::Op::OpEmitStreamVertex:
				case spv::Op::OpEndStreamPrimitive:
					hasMarker = true;
					break;
				default:
					break;
			}
			if (hasMarker) { break; }
		}
		if (hasMarker) { emitBlocks.push_back(bb); }
	}
	if (returnBlocks.size() != 1u) { return false; }
	outExitBlk = returnBlocks[0];
	if (hasEarlyTerminate) { return false; }
	if (emitBlocks.empty()) { return true; }

	auto* ld = ctx->GetLoopDescriptor(fn);
	auto* dom = ctx->GetDominatorAnalysis(fn);
	auto* pdom = ctx->GetPostDominatorAnalysis(fn);
	BasicBlock* entryBlk = fn->entry().get();
	if (!ld || !dom || !pdom || !entryBlk) { return false; }

	for (BasicBlock* bb : emitBlocks) {
		if ((*ld)[bb->id()] != nullptr) { return false; }
		if (!pdom->Dominates(bb->id(), entryBlk->id())) { return false; }
		if (!dom->Dominates(bb->id(), outExitBlk->id())) { return false; }
	}
	for (size_t i = 0; i + 1u < emitBlocks.size(); ++i) {
		uint32_t a = emitBlocks[i]->id();
		uint32_t b = emitBlocks[i + 1u]->id();
		if (!dom->Dominates(a, b) || !pdom->Dominates(b, a)) { return false; }
	}
	return true;
}

void flattenStructuredControlFlow(IRContext* ctx, bool emitLoopsOnly) {
	spvtools::opt::SSARewritePass ssa;
	runPass(ssa, ctx);

	auto loopWithinBudget = [&](const spvtools::opt::Loop& loop, size_t maxTrip) -> bool {
		const BasicBlock* condBlk = loop.FindConditionBlock();
		if (!condBlk) { return true; }
		const Instruction* induction = loop.FindConditionVariable(condBlk);
		if (!induction || induction->opcode() != spv::Op::OpPhi) { return true; }
		size_t numIterations = 0;
		if (!loop.FindNumberOfIterations(induction, &*condBlk->ctail(), &numIterations)) { return true; }
		size_t loopInstCount = 0;
		for (uint32_t bbId : loop.GetBlocks()) {
			if (BasicBlock* b = ctx->cfg()->block(bbId)) {
				for (auto& inst : *b) {
					(void)inst;
					++loopInstCount;
				}
			}
		}
		return (numIterations <= maxTrip) && ((numIterations * loopInstCount) <= kFlattenedInstructionBudget);
	};

	if (emitLoopsOnly) {
		for (Function& f : *ctx->module()) {
			if (f.IsDeclaration()) { continue; }
			spvtools::opt::LoopDescriptor* ld = ctx->GetLoopDescriptor(&f);
			// First identify loops whose body (including nested blocks) contains emit/cut/call markers.
			std::unordered_set<const spvtools::opt::Loop*> emitBearingLoops;
			for (const spvtools::opt::Loop& loop : *ld) {
				bool hasEmit = false;
				for (uint32_t bbId : loop.GetBlocks()) {
					BasicBlock* bb = ctx->cfg()->block(bbId);
					if (!bb) { continue; }
					for (Instruction& i : *bb) {
						switch (i.opcode()) {
							case spv::Op::OpEmitVertex:
							case spv::Op::OpEndPrimitive:
							case spv::Op::OpEmitStreamVertex:
							case spv::Op::OpEndStreamPrimitive:
							case spv::Op::OpFunctionCall:
								hasEmit = true;
								break;
							default:
								break;
						}
						if (hasEmit) { break; }
					}
					if (hasEmit) { break; }
				}
				if (hasEmit) { emitBearingLoops.insert(&loop); }
			}
			// Mark emit-bearing loops AND inner loops strictly nested inside an emit-bearing
			// ancestor (SPIRV-Tools LoopUnroller requires children marked for removal before
			// unrolling an enclosing loop), while keeping all top-level pure data loops rolled
			// (eliminates the trip=128 vs trip=129 unroll cliff).
			for (spvtools::opt::Loop& loop : *ld) {
				bool wantsUnroll = emitBearingLoops.count(&loop) != 0;
				if (!wantsUnroll) {
					for (const spvtools::opt::Loop* p = loop.GetParent(); p != nullptr; p = p->GetParent()) {
						if (emitBearingLoops.count(p) != 0) {
							wantsUnroll = true;
							break;
						}
					}
				}
				if (wantsUnroll && loopWithinBudget(loop, 256u)) {
					if (Instruction* lm = loop.GetHeaderBlock()->GetLoopMergeInst()) {
						lm->SetInOperands({lm->GetInOperand(0), lm->GetInOperand(1),
						                   Operand(SPV_OPERAND_TYPE_LOOP_CONTROL,
						                           {static_cast<uint32_t>(spv::LoopControlMask::Unroll)})});
					}
				}
			}
		}
	} else {
		for (Function& f : *ctx->module()) {
			if (f.IsDeclaration()) { continue; }
			spvtools::opt::LoopDescriptor* ld = ctx->GetLoopDescriptor(&f);
			for (spvtools::opt::Loop& loop : *ld) {
				if (loopWithinBudget(loop, 128u)) {
					if (Instruction* lm = loop.GetHeaderBlock()->GetLoopMergeInst()) {
						lm->SetInOperands({lm->GetInOperand(0), lm->GetInOperand(1),
						                   Operand(SPV_OPERAND_TYPE_LOOP_CONTROL,
						                           {static_cast<uint32_t>(spv::LoopControlMask::Unroll)})});
					}
				}
			}
		}
	}
	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);

	spvtools::opt::LoopUnroller unroller(/*fully_unroll*/ true, /*factor*/ 0);
	runPass(unroller, ctx);

	spvtools::opt::DeadBranchElimPass dbe;
	runPass(dbe, ctx);
	spvtools::opt::BlockMergePass bmp;
	runPass(bmp, ctx);
}

uint32_t pointeeTypeId(IRContext* ctx, uint32_t ptrTypeId) {
	Instruction* t = ctx->get_def_use_mgr()->GetDef(ptrTypeId);
	if (t && t->opcode() == spv::Op::OpTypePointer) { return t->GetSingleWordInOperand(1); }
	return 0;
}

namespace {

constexpr uint32_t kMaxTypeRecursionDepth = 64u;
constexpr uint64_t kU32SatMax = UINT32_MAX;

inline uint64_t satAddU32(uint64_t a, uint64_t b) {
	if (a >= kU32SatMax || b >= kU32SatMax - a) { return kU32SatMax; }
	return a + b;
}

inline uint64_t satMulU32(uint64_t a, uint64_t b) {
	if (a == 0u || b == 0u) { return 0u; }
	if (a >= kU32SatMax || b > kU32SatMax / a) { return kU32SatMax; }
	return a * b;
}

uint64_t stagedByteSizeImpl(IRContext* ctx, uint32_t typeId, uint32_t depth) {
	if (depth > kMaxTypeRecursionDepth) { return kU32SatMax; }
	Instruction* t = ctx->get_def_use_mgr()->GetDef(typeId);
	if ( !t ) { return 16u; }
	switch (t->opcode()) {
		case spv::Op::OpTypeBool: return 4u;
		case spv::Op::OpTypeInt:
		case spv::Op::OpTypeFloat:
			return t->GetSingleWordInOperand(0) <= 32 ? 4u : 8u;
		case spv::Op::OpTypeVector: {
			uint64_t comp = stagedByteSizeImpl(ctx, t->GetSingleWordInOperand(0), depth + 1u);
			uint64_t n    = t->GetSingleWordInOperand(1);
			if (comp == 4u) { return (n <= 1u) ? 4u : (n == 2u ? 8u : 16u); }
			return satMulU32(n, comp);
		}
		case spv::Op::OpTypeMatrix:
			return satMulU32(t->GetSingleWordInOperand(1),
			                 stagedByteSizeImpl(ctx, t->GetSingleWordInOperand(0), depth + 1u));
		case spv::Op::OpTypeArray: {
			uint64_t elem = stagedByteSizeImpl(ctx, t->GetSingleWordInOperand(0), depth + 1u);
			Instruction* len = ctx->get_def_use_mgr()->GetDef(t->GetSingleWordInOperand(1));
			uint64_t n = (len && len->opcode() == spv::Op::OpConstant) ? len->GetSingleWordInOperand(0) : 1u;
			return satMulU32(n, elem);
		}
		case spv::Op::OpTypeStruct: {
			uint64_t s = 0u;
			for (uint32_t i = 0; i < t->NumInOperands(); ++i) {
				s = satAddU32(s, stagedByteSizeImpl(ctx, t->GetSingleWordInOperand(i), depth + 1u));
			}
			return s;
		}
		default: return 16u;
	}
}

void mslDeviceSizeAlignImpl(IRContext* ctx, uint32_t typeId, uint32_t& size, uint32_t& align, uint32_t depth) {
	if (depth > kMaxTypeRecursionDepth) { size = UINT32_MAX; align = 16u; return; }
	Instruction* t = ctx->get_def_use_mgr()->GetDef(typeId);
	if ( !t ) { size = 16u; align = 16u; return; }
	auto alignUpSat = [](uint64_t off, uint64_t a) -> uint64_t {
		if (a <= 1u) { return std::min<uint64_t>(off, kU32SatMax); }
		uint64_t rem = off % a;
		return rem ? satAddU32(off, a - rem) : std::min<uint64_t>(off, kU32SatMax);
	};
	switch (t->opcode()) {
		case spv::Op::OpTypeInt:
		case spv::Op::OpTypeFloat:
			size = align = (t->GetSingleWordInOperand(0) <= 32 ? 4u : 8u); return;
		case spv::Op::OpTypeVector: {
			uint32_t cs, ca; mslDeviceSizeAlignImpl(ctx, t->GetSingleWordInOperand(0), cs, ca, depth + 1u);
			uint32_t n = t->GetSingleWordInOperand(1);
			align = (n == 2) ? cs * 2u : (n >= 3 ? cs * 4u : cs);  // vec2 -> 2x, vec3/vec4 -> 4x
			size = (n == 3) ? cs * 4u : cs * n;                   // vec3 occupies a full 4-component slot
			return;
		}
		case spv::Op::OpTypeStruct: {
			uint64_t off = 0u; align = 1u;
			for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
				uint32_t ms, ma; mslDeviceSizeAlignImpl(ctx, t->GetSingleWordInOperand(m), ms, ma, depth + 1u);
				off = alignUpSat(off, ma);
				off = satAddU32(off, ms);
				align = std::max(align, ma);
			}
			size = static_cast<uint32_t>(alignUpSat(off, align));
			return;
		}
		case spv::Op::OpTypeArray: {
			uint32_t es, ea; mslDeviceSizeAlignImpl(ctx, t->GetSingleWordInOperand(0), es, ea, depth + 1u);
			Instruction* c = ctx->get_def_use_mgr()->GetDef(t->GetSingleWordInOperand(1));
			uint64_t n = (c && c->opcode() == spv::Op::OpConstant && c->NumInOperands() == 1)
				? c->GetSingleWordInOperand(0) : 0u;
			align = ea;
			size = static_cast<uint32_t>(satMulU32(alignUpSat(es, ea), n));
			return;
		}
		case spv::Op::OpTypeMatrix: {   // column-major: N columns of the column vector type
			uint32_t cs, ca; mslDeviceSizeAlignImpl(ctx, t->GetSingleWordInOperand(0), cs, ca, depth + 1u);
			align = ca;
			size = static_cast<uint32_t>(satMulU32(alignUpSat(cs, ca), t->GetSingleWordInOperand(1)));
			return;
		}
		default: size = 16u; align = 16u; return;
	}
}

}  // namespace

uint32_t stagedByteSize(IRContext* ctx, uint32_t typeId) {
	return static_cast<uint32_t>(stagedByteSizeImpl(ctx, typeId, 0u));
}

void mslDeviceSizeAlign(IRContext* ctx, uint32_t typeId, uint32_t& size, uint32_t& align) {
	mslDeviceSizeAlignImpl(ctx, typeId, size, align, 0u);
}

std::vector<uint32_t> encodeLiteralString(const char* str) {
	const size_t len = str ? std::strlen(str) : 0u;
	std::vector<uint32_t> words((len / 4u) + 1u, 0u);
	for (size_t i = 0; i < len; ++i) {
		words[i / 4u] |= static_cast<uint32_t>(static_cast<unsigned char>(str[i])) << ((i % 4u) * 8u);
	}
	return words;
}

std::string decodeLiteralString(const Operand& op) {
	std::string s;
	for (uint32_t w : op.words) {
		for (int b = 0; b < 4; ++b) {
			char c = static_cast<char>((w >> (b * 8)) & 0xFFu);
			if (c == '\0') { return s; }
			s.push_back(c);
		}
	}
	return s;
}

void expandDecorationGroups(IRContext* ctx) {
	Module* module = ctx->module();
	bool anyGroup = false;
	std::unordered_set<uint32_t> groupIds;
	for (Instruction& a : module->annotations()) {
		spv::Op op = a.opcode();
		if (op == spv::Op::OpDecorationGroup) {
			groupIds.insert(a.result_id());
			anyGroup = true;
		} else if (op == spv::Op::OpGroupDecorate || op == spv::Op::OpGroupMemberDecorate) {
			anyGroup = true;
		}
	}
	if (!anyGroup) { return; }

	struct GroupDeco {
		spv::Op op;  // OpDecorate, OpDecorateId, or OpDecorateString
		Instruction::OperandList trailingOps;  // all operands after target id
	};
	std::unordered_map<uint32_t, std::vector<GroupDeco>> groupDecos;
	std::vector<Instruction*> toNop;
	for (Instruction& a : module->annotations()) {
		spv::Op op = a.opcode();
		if (op == spv::Op::OpDecorationGroup) {
			toNop.push_back(&a);
		} else if ((op == spv::Op::OpDecorate || op == spv::Op::OpDecorateId || op == spv::Op::OpDecorateString) &&
		           a.NumInOperands() >= 2 && groupIds.count(a.GetSingleWordInOperand(0))) {
			GroupDeco gd;
			gd.op = op;
			for (uint32_t oi = 1; oi < a.NumInOperands(); ++oi) {
				gd.trailingOps.push_back(a.GetInOperand(oi));
			}
			groupDecos[a.GetSingleWordInOperand(0)].push_back(std::move(gd));
			toNop.push_back(&a);
		}
	}

	std::vector<std::unique_ptr<Instruction>> added;
	for (Instruction& a : module->annotations()) {
		if (a.opcode() == spv::Op::OpGroupDecorate && a.NumInOperands() >= 1) {
			uint32_t grp = a.GetSingleWordInOperand(0);
			auto it = groupDecos.find(grp);
			if (it != groupDecos.end()) {
				for (uint32_t oi = 1; oi < a.NumInOperands(); ++oi) {
					uint32_t tgt = a.GetSingleWordInOperand(oi);
					for (const GroupDeco& gd : it->second) {
						Instruction::OperandList ops;
						ops.push_back(idOp(tgt));
						for (const Operand& opnd : gd.trailingOps) { ops.push_back(opnd); }
						added.push_back(std::make_unique<Instruction>(ctx, gd.op, 0, 0, std::move(ops)));
					}
				}
			}
			toNop.push_back(&a);
		} else if (a.opcode() == spv::Op::OpGroupMemberDecorate && a.NumInOperands() >= 1) {
			uint32_t grp = a.GetSingleWordInOperand(0);
			auto it = groupDecos.find(grp);
			if (it != groupDecos.end()) {
				for (uint32_t oi = 1; oi + 1 < a.NumInOperands(); oi += 2) {
					uint32_t sid = a.GetSingleWordInOperand(oi);
					uint32_t mbr = a.GetSingleWordInOperand(oi + 1);
					for (const GroupDeco& gd : it->second) {
						spv::Op mOp = (gd.op == spv::Op::OpDecorateString)
							? spv::Op::OpMemberDecorateString
							: spv::Op::OpMemberDecorate;
						Instruction::OperandList ops;
						ops.push_back(idOp(sid));
						ops.push_back(litOp(mbr));
						for (const Operand& opnd : gd.trailingOps) { ops.push_back(opnd); }
						added.push_back(std::make_unique<Instruction>(ctx, mOp, 0, 0, std::move(ops)));
					}
				}
			}
			toNop.push_back(&a);
		}
	}

	for (Instruction& d : module->debugs2()) {
		spv::Op op = d.opcode();
		if ((op == spv::Op::OpName || op == spv::Op::OpMemberName) &&
		    d.NumInOperands() >= 1 && groupIds.count(d.GetSingleWordInOperand(0))) {
			d.ToNop();
		}
	}
	for (Instruction* inst : toNop) { inst->ToNop(); }
	for (auto& inst : added) { module->AddAnnotationInst(std::move(inst)); }
	ctx->InvalidateAnalyses(IRContext::kAnalysisDecorations | IRContext::kAnalysisDefUse);
}

bool pruneNonTargetEntryPoints(IRContext* ctx, spv::ExecutionModel targetModel,
                               const std::string& targetName, Instruction*& outEntry,
                               std::string& err) {
	outEntry = nullptr;
	Module* module = ctx->module();
	std::vector<Instruction*> allEps;
	std::vector<Instruction*> matchingEps;
	for (Instruction& ep : module->entry_points()) {
		if (ep.opcode() != spv::Op::OpEntryPoint) { continue; }
		allEps.push_back(&ep);
		if (static_cast<spv::ExecutionModel>(ep.GetSingleWordInOperand(0)) != targetModel) { continue; }
		if (targetName.empty() || decodeLiteralString(ep.GetInOperand(2)) == targetName) {
			matchingEps.push_back(&ep);
		}
	}
	if (matchingEps.empty()) {
		err = targetName.empty()
			? "GS->mesh: module has no Geometry entry point"
			: ("GS->mesh: module has no Geometry entry point named '" + targetName + "'");
		return false;
	}
	if (matchingEps.size() > 1u) {
		err = "GS->mesh: module has multiple Geometry entry points; specify entryPointName";
		return false;
	}
	outEntry = matchingEps[0];
	if (allEps.size() == 1u) { return true; }

	const uint32_t targetFnId = outEntry->GetSingleWordInOperand(1);
	std::unordered_set<uint32_t> targetIface;
	for (uint32_t oi = 3; oi < outEntry->NumInOperands(); ++oi) {
		targetIface.insert(outEntry->GetSingleWordInOperand(oi));
	}

	// Remove all sibling OpEntryPoint instructions and their execution modes.
	for (Instruction* ep : allEps) {
		if (ep != outEntry) { ctx->KillInst(ep); }
	}
	std::vector<Instruction*> deadModes;
	for (Instruction& em : module->execution_modes()) {
		if ((em.opcode() == spv::Op::OpExecutionMode || em.opcode() == spv::Op::OpExecutionModeId) &&
		    em.NumInOperands() >= 1 && em.GetSingleWordInOperand(0) != targetFnId) {
			deadModes.push_back(&em);
		}
	}
	for (Instruction* em : deadModes) { ctx->KillInst(em); }

	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);
	spvtools::opt::EliminateDeadFunctionsPass edf;
	runPass(edf, ctx);
	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);

	// Remove dead Input/Output global variables belonging strictly to pruned sibling entry points
	// so downstream classifiers never inspect foreign stage builtins/varyings (e.g. FragCoord).
	auto* dum = ctx->get_def_use_mgr();
	std::vector<Instruction*> deadStageVars;
	for (Instruction& v : module->types_values()) {
		if (v.opcode() != spv::Op::OpVariable) { continue; }
		auto sc = static_cast<spv::StorageClass>(v.GetSingleWordInOperand(0));
		if (sc != spv::StorageClass::Input && sc != spv::StorageClass::Output) { continue; }
		if (targetIface.count(v.result_id())) { continue; }
		bool hasLiveUse = false;
		dum->ForEachUser(v.result_id(), [&](Instruction* u) {
			spv::Op op = u->opcode();
			if (op == spv::Op::OpDecorate || op == spv::Op::OpMemberDecorate ||
			    op == spv::Op::OpDecorateId || op == spv::Op::OpDecorateString ||
			    op == spv::Op::OpMemberDecorateString || op == spv::Op::OpGroupDecorate ||
			    op == spv::Op::OpGroupMemberDecorate || op == spv::Op::OpName ||
			    op == spv::Op::OpMemberName || op == spv::Op::OpNop) {
				return;
			}
			hasLiveUse = true;
		});
		if (!hasLiveUse) { deadStageVars.push_back(&v); }
	}
	for (Instruction* v : deadStageVars) { ctx->KillInst(v); }
	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);

	// Refresh outEntry pointer after module cleanup.
	outEntry = nullptr;
	for (Instruction& ep : module->entry_points()) {
		if (ep.opcode() == spv::Op::OpEntryPoint) { outEntry = &ep; break; }
	}
	return outEntry != nullptr;
}

uint32_t findOrCreatePointerTypeBefore(IRContext* ctx, uint32_t pointeeId,
                                       spv::StorageClass sc, Instruction* insertBefore) {
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();
	bool seenTarget = false;
	Instruction* foundLater = nullptr;
	for (Instruction& t : module->types_values()) {
		if (&t == insertBefore) { seenTarget = true; }
		if (t.opcode() == spv::Op::OpTypePointer &&
		    static_cast<spv::StorageClass>(t.GetSingleWordInOperand(0)) == sc &&
		    t.GetSingleWordInOperand(1) == pointeeId) {
			if (!seenTarget) { return t.result_id(); }
			foundLater = &t;
			break;
		}
	}
	if (foundLater) {
		// Move existing definition immediately before `insertBefore` so there are zero
		// duplicate OpTypePointer instructions and zero forward references (pointeeId already
		// precedes `insertBefore` because `insertBefore`'s old pointer type referenced it).
		foundLater->InsertBefore(insertBefore);
		return foundLater->result_id();
	}
	uint32_t id = ctx->TakeNextId();
	auto inst = std::make_unique<Instruction>(
		ctx, spv::Op::OpTypePointer, 0, id,
		Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)}),
		                         idOp(pointeeId)});
	Instruction* raw = inst.get();
	insertBefore->InsertBefore(std::move(inst));
	dum->AnalyzeInstDefUse(raw);
	return id;
}

uint32_t findOrCreatePointerTypePool(IRContext* ctx, uint32_t pointeeId, spv::StorageClass sc) {
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();
	for (Instruction& t : module->types_values()) {
		if (t.opcode() == spv::Op::OpTypePointer &&
		    static_cast<spv::StorageClass>(t.GetSingleWordInOperand(0)) == sc &&
		    t.GetSingleWordInOperand(1) == pointeeId) {
			return t.result_id();
		}
	}
	uint32_t id = ctx->TakeNextId();
	auto inst = std::make_unique<Instruction>(
		ctx, spv::Op::OpTypePointer, 0, id,
		Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(sc)}),
		                         idOp(pointeeId)});
	Instruction* raw = inst.get();
	module->AddType(std::move(inst));
	dum->AnalyzeInstDefUse(raw);
	return id;
}

bool demoteVariablesToPrivateWorklist(
	IRContext* ctx,
	const std::vector<uint32_t>& demoteVars,
	std::string& err,
	const std::unordered_map<uint32_t, uint32_t>* pointeeTypeRemap) {
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();
	std::queue<uint32_t> q;
	std::unordered_set<uint32_t> visited;
	std::unordered_set<uint32_t> replacedPtrTypeIds;
	std::vector<Instruction*> retypedPhisAndSelects;
	std::unordered_set<Instruction*> seenCopyMem;
	std::vector<Instruction*> copyMemInsts;
	auto remapPointee = [&](uint32_t pId) -> uint32_t {
		if (!pointeeTypeRemap) { return pId; }
		auto it = pointeeTypeRemap->find(pId);
		return (it != pointeeTypeRemap->end()) ? it->second : pId;
	};

	// Single O(T) pass indexing existing OpTypePointer(Private, pointee) and OpVariable order
	// so Step 1 and Step 2 lookups/moves/creations run in O(1) (total O(T + V + U)).
	std::unordered_map<uint32_t, std::pair<Instruction*, size_t>> privPtrCache;
	std::unordered_map<Instruction*, size_t> varOrder;
	size_t tvIdx = 0;
	for (Instruction& t : module->types_values()) {
		if (t.opcode() == spv::Op::OpTypePointer &&
		    static_cast<spv::StorageClass>(t.GetSingleWordInOperand(0)) == spv::StorageClass::Private) {
			uint32_t pId = t.GetSingleWordInOperand(1);
			privPtrCache.emplace(pId, std::make_pair(&t, tvIdx));
		} else if (t.opcode() == spv::Op::OpVariable) {
			varOrder[&t] = tvIdx;
		}
		++tvIdx;
	}

	auto getOrCreatePrivPtrBefore = [&](uint32_t pointeeId, Instruction* var, size_t varPos) -> uint32_t {
		auto it = privPtrCache.find(pointeeId);
		if (it != privPtrCache.end()) {
			if (it->second.second > varPos) {
				// Move existing definition immediately before `var` (pointeeId already precedes `var`).
				it->second.first->InsertBefore(var);
				it->second.second = varPos;
			}
			return it->second.first->result_id();
		}
		uint32_t id = ctx->TakeNextId();
		auto inst = std::make_unique<Instruction>(
			ctx, spv::Op::OpTypePointer, 0, id,
			Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS,
			                                 {static_cast<uint32_t>(spv::StorageClass::Private)}),
			                         idOp(pointeeId)});
		Instruction* raw = inst.get();
		var->InsertBefore(std::move(inst));
		dum->AnalyzeInstDefUse(raw);
		privPtrCache.emplace(pointeeId, std::make_pair(raw, varPos));
		return id;
	};

	auto getOrCreatePrivPtrPool = [&](uint32_t pointeeId) -> uint32_t {
		auto it = privPtrCache.find(pointeeId);
		if (it != privPtrCache.end()) { return it->second.first->result_id(); }
		uint32_t id = ctx->TakeNextId();
		auto inst = std::make_unique<Instruction>(
			ctx, spv::Op::OpTypePointer, 0, id,
			Instruction::OperandList{Operand(SPV_OPERAND_TYPE_STORAGE_CLASS,
			                                 {static_cast<uint32_t>(spv::StorageClass::Private)}),
			                         idOp(pointeeId)});
		Instruction* raw = inst.get();
		module->AddType(std::move(inst));
		dum->AnalyzeInstDefUse(raw);
		privPtrCache.emplace(pointeeId, std::make_pair(raw, SIZE_MAX));
		return id;
	};

	// Step 1: Retype each demoted OpVariable without mutating any shared OpTypePointer in place.
	for (uint32_t vid : demoteVars) {
		Instruction* var = dum->GetDef(vid);
		if (!var || var->opcode() != spv::Op::OpVariable) { continue; }
		uint32_t oldPtrId = var->type_id();
		Instruction* oldPtrT = dum->GetDef(oldPtrId);
		if (!oldPtrT || oldPtrT->opcode() != spv::Op::OpTypePointer) {
			err = "GS->mesh: demoted variable does not have an OpTypePointer type";
			return false;
		}
		uint32_t pointeeId = remapPointee(oldPtrT->GetSingleWordInOperand(1));
		auto voIt = varOrder.find(var);
		size_t varPos = (voIt != varOrder.end()) ? voIt->second : SIZE_MAX;
		uint32_t privPtrId = getOrCreatePrivPtrBefore(pointeeId, var, varPos);
		if (oldPtrId != privPtrId) { replacedPtrTypeIds.insert(oldPtrId); }
		ctx->ForgetUses(var);
		var->SetResultType(privPtrId);
		var->SetInOperand(0, {static_cast<uint32_t>(spv::StorageClass::Private)});
		ctx->AnalyzeUses(var);
		if (visited.insert(vid).second) { q.push(vid); }
	}

	auto ptrStorageClass = [&](uint32_t valId, spv::StorageClass& outSC) -> bool {
		Instruction* def = dum->GetDef(valId);
		if (!def || !def->type_id()) { return false; }
		Instruction* pt = dum->GetDef(def->type_id());
		if (!pt || pt->opcode() != spv::Op::OpTypePointer) { return false; }
		outSC = static_cast<spv::StorageClass>(pt->GetSingleWordInOperand(0));
		return true;
	};

	// Step 2: BFS worklist over all multi-hop pointer-producing SSA users.
	while (!q.empty()) {
		uint32_t cur = q.front();
		q.pop();
		std::vector<Instruction*> users;
		dum->ForEachUser(cur, [&](Instruction* u) { users.push_back(u); });

		for (Instruction* u : users) {
			switch (u->opcode()) {
				case spv::Op::OpAccessChain:
				case spv::Op::OpInBoundsAccessChain:
				case spv::Op::OpPtrAccessChain:
				case spv::Op::OpInBoundsPtrAccessChain:
				case spv::Op::OpCopyObject: {
					if (u->NumInOperands() < 1 || u->GetSingleWordInOperand(0) != cur) { break; }
					uint32_t uOldPtrId = u->type_id();
					Instruction* uOldPtr = dum->GetDef(uOldPtrId);
					if (uOldPtr && uOldPtr->opcode() == spv::Op::OpTypePointer) {
						uint32_t origPointee = uOldPtr->GetSingleWordInOperand(1);
						uint32_t uPointee = remapPointee(origPointee);
						if (static_cast<spv::StorageClass>(uOldPtr->GetSingleWordInOperand(0)) != spv::StorageClass::Private ||
						    uPointee != origPointee) {
							uint32_t uPrivPtr = getOrCreatePrivPtrPool(uPointee);
							if (uOldPtrId != uPrivPtr) { replacedPtrTypeIds.insert(uOldPtrId); }
							ctx->ForgetUses(u);
							u->SetResultType(uPrivPtr);
							ctx->AnalyzeUses(u);
						}
					}
					if (u->result_id() && visited.insert(u->result_id()).second) {
						q.push(u->result_id());
					}
					break;
				}
				case spv::Op::OpPhi:
				case spv::Op::OpSelect: {
					// Check incoming pointer operands: immediately reject any non-{Input, Output, Private}
					// storage class (e.g. StorageBuffer/Workgroup/Function). Post-BFS check below verifies
					// no non-demoted Input/Output pointer remained mixed in.
					auto checkOperand = [&](uint32_t opId) -> bool {
						spv::StorageClass sc{};
						if (!ptrStorageClass(opId, sc)) { return false; }
						if (sc != spv::StorageClass::Private &&
						    sc != spv::StorageClass::Input &&
						    sc != spv::StorageClass::Output) {
							return false;
						}
						return true;
					};
					bool touchesPointerOperand = false;
					if (u->opcode() == spv::Op::OpSelect) {
						if (u->NumInOperands() >= 3 &&
						    (u->GetSingleWordInOperand(1) == cur || u->GetSingleWordInOperand(2) == cur)) {
							touchesPointerOperand = true;
							if (!checkOperand(u->GetSingleWordInOperand(1)) ||
							    !checkOperand(u->GetSingleWordInOperand(2))) {
								err = "GS->mesh: pointer OpPhi/OpSelect mixes stage I/O with non-Private storage class";
								return false;
							}
						}
					} else {
						for (uint32_t oi = 0; oi + 1 < u->NumInOperands(); oi += 2) {
							if (u->GetSingleWordInOperand(oi) == cur) { touchesPointerOperand = true; }
						}
						if (touchesPointerOperand) {
							for (uint32_t oi = 0; oi + 1 < u->NumInOperands(); oi += 2) {
								if (!checkOperand(u->GetSingleWordInOperand(oi))) {
									err = "GS->mesh: pointer OpPhi/OpSelect mixes stage I/O with non-Private storage class";
									return false;
								}
							}
						}
					}
					if (!touchesPointerOperand) { break; }
					uint32_t uOldPtrId = u->type_id();
					Instruction* uOldPtr = dum->GetDef(uOldPtrId);
					if (uOldPtr && uOldPtr->opcode() == spv::Op::OpTypePointer) {
						uint32_t origPointee = uOldPtr->GetSingleWordInOperand(1);
						uint32_t uPointee = remapPointee(origPointee);
						if (static_cast<spv::StorageClass>(uOldPtr->GetSingleWordInOperand(0)) != spv::StorageClass::Private ||
						    uPointee != origPointee) {
							uint32_t uPrivPtr = getOrCreatePrivPtrPool(uPointee);
							if (uOldPtrId != uPrivPtr) { replacedPtrTypeIds.insert(uOldPtrId); }
							ctx->ForgetUses(u);
							u->SetResultType(uPrivPtr);
							ctx->AnalyzeUses(u);
						}
					}
					if (u->result_id() && visited.insert(u->result_id()).second) {
						retypedPhisAndSelects.push_back(u);
						q.push(u->result_id());
					}
					break;
				}
				case spv::Op::OpStore: {
					if (pointeeTypeRemap && u->NumInOperands() >= 2 && u->GetSingleWordInOperand(0) == cur) {
						Instruction* curDef = dum->GetDef(cur);
						uint32_t curPt = curDef ? pointeeTypeId(ctx, curDef->type_id()) : 0u;
						uint32_t objId = u->GetSingleWordInOperand(1);
						Instruction* objDef = dum->GetDef(objId);
						uint32_t objTy = objDef ? objDef->type_id() : 0u;
						if (curPt && objTy && objTy != curPt && remapPointee(objTy) == curPt) {
							uint32_t convId = ctx->TakeNextId();
							auto conv = std::make_unique<Instruction>(
								ctx, spv::Op::OpCopyLogical, curPt, convId,
								Instruction::OperandList{idOp(objId)});
							Instruction* rawConv = conv.get();
							u->InsertBefore(std::move(conv));
							dum->AnalyzeInstDefUse(rawConv);
							ctx->ForgetUses(u);
							u->SetInOperand(1, {convId});
							ctx->AnalyzeUses(u);
						}
					}
					break;
				}
				case spv::Op::OpLoad: {
					if (pointeeTypeRemap && u->NumInOperands() >= 1 && u->GetSingleWordInOperand(0) == cur) {
						Instruction* curDef = dum->GetDef(cur);
						uint32_t curPt = curDef ? pointeeTypeId(ctx, curDef->type_id()) : 0u;
						uint32_t origTy = u->type_id();
						if (curPt && origTy && origTy != curPt && remapPointee(origTy) == curPt) {
							uint32_t rawId = ctx->TakeNextId();
							Instruction::OperandList loadOps;
							for (uint32_t oi = 0; oi < u->NumInOperands(); ++oi) {
								loadOps.push_back(u->GetInOperand(oi));
							}
							auto rawLoad = std::make_unique<Instruction>(
								ctx, spv::Op::OpLoad, curPt, rawId, std::move(loadOps));
							Instruction* rawPtr = rawLoad.get();
							u->InsertBefore(std::move(rawLoad));
							dum->AnalyzeInstDefUse(rawPtr);
							ctx->ForgetUses(u);
							u->SetOpcode(spv::Op::OpCopyLogical);
							u->SetInOperands({idOp(rawId)});
							ctx->AnalyzeUses(u);
						}
					}
					break;
				}
				case spv::Op::OpCopyMemory:
				case spv::Op::OpCopyMemorySized: {
					if (pointeeTypeRemap && u->NumInOperands() >= 2 &&
					    (u->GetSingleWordInOperand(0) == cur || u->GetSingleWordInOperand(1) == cur)) {
						if (seenCopyMem.insert(u).second) { copyMemInsts.push_back(u); }
					}
					break;
				}
				case spv::Op::OpFunctionCall: {
					err = "GS->mesh: demoted stage interface pointer passed to uninlined OpFunctionCall";
					return false;
				}
				default:
					break;
			}
		}
	}

	// Step 3: Post-convergence check on every visited OpPhi / OpSelect — all incoming pointer
	// operands MUST now be StorageClass::Private (catches mixing a demoted Input/Output var
	// with a non-demoted Input/Output variable).
	for (Instruction* u : retypedPhisAndSelects) {
		auto isPrivatePtr = [&](uint32_t opId) -> bool {
			spv::StorageClass sc{};
			return ptrStorageClass(opId, sc) && sc == spv::StorageClass::Private;
		};
		if (u->opcode() == spv::Op::OpSelect) {
			if (!isPrivatePtr(u->GetSingleWordInOperand(1)) || !isPrivatePtr(u->GetSingleWordInOperand(2))) {
				err = "GS->mesh: pointer OpPhi/OpSelect mixes stage I/O with non-Private storage class";
				return false;
			}
		} else {
			for (uint32_t oi = 0; oi + 1 < u->NumInOperands(); oi += 2) {
				if (!isPrivatePtr(u->GetSingleWordInOperand(oi))) {
					err = "GS->mesh: pointer OpPhi/OpSelect mixes stage I/O with non-Private storage class";
					return false;
				}
			}
		}
	}

	// Step 3b: Bridge OpCopyMemory / OpCopyMemorySized when pointeeTypeRemap cloned one side
	// to an undecorated Private twin (e.g. StorageBuffer <-> demoted userIn/userOut).
	for (Instruction* cm : copyMemInsts) {
		uint32_t dstId = cm->GetSingleWordInOperand(0);
		uint32_t srcId = cm->GetSingleWordInOperand(1);
		Instruction* dstDef = dum->GetDef(dstId);
		Instruction* srcDef = dum->GetDef(srcId);
		uint32_t dstPt = dstDef ? pointeeTypeId(ctx, dstDef->type_id()) : 0u;
		uint32_t srcPt = srcDef ? pointeeTypeId(ctx, srcDef->type_id()) : 0u;
		if (!dstPt || !srcPt || dstPt == srcPt) { continue; }
		if (cm->opcode() == spv::Op::OpCopyMemorySized) {
			err = "GS->mesh: OpCopyMemorySized between mismatched layout types is not supported";
			return false;
		}
		if (remapPointee(srcPt) != dstPt && remapPointee(dstPt) != srcPt) {
			err = "GS->mesh: OpCopyMemory between incompatible pointee types";
			return false;
		}
		// Split optional SPIR-V §3.42.6 Memory Operands: if only one group is present, it applies
		// to both Target (OpStore) and Source (OpLoad); if two groups are present, group 0 is
		// Target (OpStore) and group 1 is Source (OpLoad).
		Instruction::OperandList dstMemOps;
		Instruction::OperandList srcMemOps;
		bool inSecondGroup = false;
		uint32_t memGroupCount = 0u;
		for (uint32_t oi = 2; oi < cm->NumInOperands(); ++oi) {
			const Operand& opnd = cm->GetInOperand(oi);
			if (opnd.type == SPV_OPERAND_TYPE_MEMORY_ACCESS) {
				++memGroupCount;
				if (memGroupCount >= 2u) { inSecondGroup = true; }
			}
			if (inSecondGroup) { srcMemOps.push_back(opnd); }
			else               { dstMemOps.push_back(opnd); }
		}
		if (memGroupCount == 1u) { srcMemOps = dstMemOps; }

		uint32_t loadId = ctx->TakeNextId();
		Instruction::OperandList loadOps;
		loadOps.push_back(idOp(srcId));
		for (const Operand& opnd : srcMemOps) { loadOps.push_back(opnd); }
		auto loadInst = std::make_unique<Instruction>(ctx, spv::Op::OpLoad, srcPt, loadId, std::move(loadOps));
		Instruction* rawLoad = loadInst.get();
		cm->InsertBefore(std::move(loadInst));
		dum->AnalyzeInstDefUse(rawLoad);

		uint32_t convId = ctx->TakeNextId();
		auto convInst = std::make_unique<Instruction>(
			ctx, spv::Op::OpCopyLogical, dstPt, convId, Instruction::OperandList{idOp(loadId)});
		Instruction* rawConv = convInst.get();
		cm->InsertBefore(std::move(convInst));
		dum->AnalyzeInstDefUse(rawConv);

		Instruction::OperandList storeOps;
		storeOps.push_back(idOp(dstId));
		storeOps.push_back(idOp(convId));
		for (const Operand& opnd : dstMemOps) { storeOps.push_back(opnd); }
		auto storeInst = std::make_unique<Instruction>(ctx, spv::Op::OpStore, 0, 0, std::move(storeOps));
		Instruction* rawStore = storeInst.get();
		cm->InsertBefore(std::move(storeInst));
		dum->AnalyzeInstDefUse(rawStore);

		ctx->KillInst(cm);
	}

	// Step 4: Prune dead zero-use Input/Output OpTypePointer definitions left behind after
	// demotion (shared types still used by any surviving non-demoted variable stay intact).
	for (uint32_t oldPtrId : replacedPtrTypeIds) {
		Instruction* pt = dum->GetDef(oldPtrId);
		if (!pt || pt->opcode() != spv::Op::OpTypePointer) { continue; }
		if (dum->NumUsers(oldPtrId) == 0u) {
			ctx->KillInst(pt);
		}
	}
	return true;
}

bool isPerPrimStandaloneBuiltin(spv::BuiltIn bi) {
	return bi == spv::BuiltIn::Layer || bi == spv::BuiltIn::ViewportIndex;
}

int64_t plainConstStream(IRContext* ctx, uint32_t id) {
	auto* dum = ctx->get_def_use_mgr();
	Instruction* c = dum->GetDef(id);
	if ( !c || !c->type_id() ) { return -1; }
	Instruction* t = dum->GetDef(c->type_id());
	if ( !t || t->opcode() != spv::Op::OpTypeInt || t->GetSingleWordInOperand(0) != 32 ) { return -1; }
	if (c->opcode() == spv::Op::OpConstantNull) { return 0; }
	return (c->opcode() == spv::Op::OpConstant) ? int64_t(c->GetSingleWordInOperand(0)) : -1;
}

uint32_t floatArrayLen(IRContext* ctx, uint32_t typeId) {
	auto* dum = ctx->get_def_use_mgr();
	Instruction* arr = dum->GetDef(typeId);
	if ( !arr || arr->opcode() != spv::Op::OpTypeArray ) { return 0; }
	Instruction* elem = dum->GetDef(arr->GetSingleWordInOperand(0));
	if ( !elem || elem->opcode() != spv::Op::OpTypeFloat || elem->GetSingleWordInOperand(0) != 32 ) { return 0; }
	Instruction* len = dum->GetDef(arr->GetSingleWordInOperand(1));
	if ( !len || len->opcode() != spv::Op::OpConstant ) { return 0; }
	return len->GetSingleWordInOperand(0);
}

bool freezeSpecConstantsInContext(IRContext* ctx,
                                  const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecs,
                                  bool freezeAllDefaults,
                                  std::string& err,
                                  bool* outModified) {
	err.clear();
	if (outModified) { *outModified = false; }
	Module* module = ctx->module();
	auto* dum = ctx->get_def_use_mgr();

	// Collect SpecId decorations and build override lookup map.
	std::unordered_map<uint32_t, uint32_t> specIdOf;
	std::unordered_map<uint32_t, Instruction*> specIdDecoInst;
	for (Instruction& a : module->annotations()) {
		if (a.opcode() == spv::Op::OpDecorate &&
		    a.NumInOperands() >= 3 &&
		    static_cast<spv::Decoration>(a.GetSingleWordInOperand(1)) == spv::Decoration::SpecId) {
			uint32_t target = a.GetSingleWordInOperand(0);
			specIdOf[target] = a.GetSingleWordInOperand(2);
			specIdDecoInst[target] = &a;
		}
	}
	std::unordered_map<uint32_t, uint32_t> overrideVal;
	for (const auto& kv : fixedSpecs) { overrideVal[kv.first] = kv.second; }

	// When !freezeAllDefaults, freeze ONLY <= 32-bit scalar spec constants transitively sizing
	// Input / Output OpTypeArray lengths (so unrelated runtime [[function_constant]]s stay live),
	// while still folding OpSpecConstantOp/Composite expressions over plain OpConstants.
	std::unordered_set<uint32_t> ioSizeSpecIds;
	bool hasFoldableSpecOp = false;
	if (!freezeAllDefaults) {
		std::unordered_set<uint32_t> visitedTypes;
		std::unordered_set<uint32_t> visitedConsts;
		std::function<void(uint32_t)> collectSpecConst = [&](uint32_t cid) {
			if (!cid || !visitedConsts.insert(cid).second) { return; }
			Instruction* c = dum->GetDef(cid);
			if (!c) { return; }
			switch (c->opcode()) {
				case spv::Op::OpSpecConstantTrue:
				case spv::Op::OpSpecConstantFalse:
					ioSizeSpecIds.insert(cid);
					break;
				case spv::Op::OpSpecConstant: {
					Instruction* ty = dum->GetDef(c->type_id());
					if (ty && (ty->opcode() == spv::Op::OpTypeInt || ty->opcode() == spv::Op::OpTypeFloat) &&
					    ty->GetSingleWordInOperand(0) <= 32u) {
						ioSizeSpecIds.insert(cid);
					}
					break;
				}
				case spv::Op::OpSpecConstantOp:
					hasFoldableSpecOp = true;
					// Operand 0 is the literal opcode; operands 1..N-1 are ID arguments.
					for (uint32_t oi = 1; oi < c->NumInOperands(); ++oi) {
						if (spvIsIdType(c->GetInOperand(oi).type)) {
							collectSpecConst(c->GetSingleWordInOperand(oi));
						}
					}
					break;
				case spv::Op::OpSpecConstantComposite:
					hasFoldableSpecOp = true;
					for (uint32_t oi = 0; oi < c->NumInOperands(); ++oi) {
						collectSpecConst(c->GetSingleWordInOperand(oi));
					}
					break;
				default:
					break;
			}
		};
		std::function<void(uint32_t)> visitType = [&](uint32_t tid) {
			if (!tid || !visitedTypes.insert(tid).second) { return; }
			Instruction* t = dum->GetDef(tid);
			if (!t) { return; }
			switch (t->opcode()) {
				case spv::Op::OpTypeArray:
					collectSpecConst(t->GetSingleWordInOperand(1));
					visitType(t->GetSingleWordInOperand(0));
					break;
				case spv::Op::OpTypeStruct:
					for (uint32_t m = 0; m < t->NumInOperands(); ++m) {
						visitType(t->GetSingleWordInOperand(m));
					}
					break;
				default:
					break;
			}
		};
		for (Instruction& v : module->types_values()) {
			if (v.opcode() != spv::Op::OpVariable) { continue; }
			auto sc = static_cast<spv::StorageClass>(v.GetSingleWordInOperand(0));
			if (sc != spv::StorageClass::Input && sc != spv::StorageClass::Output) { continue; }
			uint32_t pt = pointeeTypeId(ctx, v.type_id());
			if (pt) { visitType(pt); }
		}
		if (ioSizeSpecIds.empty() && !hasFoldableSpecOp) { return true; }
	}

	bool anyFrozen = false;
	for (Instruction& inst : module->types_values()) {
		spv::Op op = inst.opcode();
		if (op == spv::Op::OpSpecConstantOp || op == spv::Op::OpSpecConstantComposite) {
			if (freezeAllDefaults) { hasFoldableSpecOp = true; }
			continue;
		}
		uint32_t id = inst.result_id();
		if (op != spv::Op::OpSpecConstantTrue &&
		    op != spv::Op::OpSpecConstantFalse &&
		    op != spv::Op::OpSpecConstant) {
			continue;
		}
		if (!freezeAllDefaults && !ioSizeSpecIds.count(id)) { continue; }

		if (op == spv::Op::OpSpecConstantTrue || op == spv::Op::OpSpecConstantFalse) {
			bool val = (op == spv::Op::OpSpecConstantTrue);
			auto sidIt = specIdOf.find(id);
			if (sidIt != specIdOf.end()) {
				auto ovIt = overrideVal.find(sidIt->second);
				if (ovIt != overrideVal.end()) { val = (ovIt->second != 0u); }
			}
			inst.SetOpcode(val ? spv::Op::OpConstantTrue : spv::Op::OpConstantFalse);
			auto dIt = specIdDecoInst.find(id);
			if (dIt != specIdDecoInst.end()) { dIt->second->ToNop(); }
			anyFrozen = true;
		} else if (op == spv::Op::OpSpecConstant) {
			Instruction* ty = dum->GetDef(inst.type_id());
			if (!ty || (ty->opcode() != spv::Op::OpTypeInt && ty->opcode() != spv::Op::OpTypeFloat)) {
				continue;
			}
			uint32_t width = ty->GetSingleWordInOperand(0);
			// Strictly preserve 64-bit spec constants (int64/uint64/double) so SpecId survives to SPIRV-Cross.
			if (width > 32u) { continue; }
			auto sidIt = specIdOf.find(id);
			if (sidIt != specIdOf.end()) {
				auto ovIt = overrideVal.find(sidIt->second);
				if (ovIt != overrideVal.end()) {
					uint32_t w = ovIt->second;
					// SPIR-V §2.2.1: narrow signed integers MUST be sign-extended to 32 bits;
					// unsigned integers and 16-bit floats remain zero-extended.
					bool isSignedInt = (ty->opcode() == spv::Op::OpTypeInt && ty->GetSingleWordInOperand(1) != 0u);
					if (width == 8u) {
						w = isSignedInt
							? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(w & 0xFFu)))
							: (w & 0xFFu);
					} else if (width == 16u) {
						w = isSignedInt
							? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(w & 0xFFFFu)))
							: (w & 0xFFFFu);
					}
					inst.SetInOperand(0, {w});
				}
			}
			inst.SetOpcode(spv::Op::OpConstant);
			auto dIt = specIdDecoInst.find(id);
			if (dIt != specIdDecoInst.end()) { dIt->second->ToNop(); }
			anyFrozen = true;
		}
	}

	if (!anyFrozen && !hasFoldableSpecOp) { return true; }

	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);
	spvtools::opt::FoldSpecConstantOpAndCompositePass foldPass;
	runPass(foldPass, ctx);
	ctx->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);
	if (outModified) { *outModified = true; }
	return true;
}

}  // namespace spvir

bool hasSpecConstantOps(const std::vector<uint32_t>& spirv) {
	constexpr uint32_t kOpSpecConstantTrue = 48;
	constexpr uint32_t kOpSpecConstantOp   = 52;
	constexpr uint32_t kOpFunction         = 54;
	size_t w = 5;
	while (w < spirv.size()) {
		uint32_t wc = spirv[w] >> 16;
		uint32_t op = spirv[w] & 0xFFFFu;
		if (wc == 0 || w + wc > spirv.size()) { break; }
		if (op >= kOpSpecConstantTrue && op <= kOpSpecConstantOp) { return true; }
		if (op == kOpFunction) { break; }
		w += wc;
	}
	return false;
}

bool freezeSpecConstantsForTransform(std::vector<uint32_t>& spirv,
                                     const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecs,
                                     bool freezeAllDefaults,
                                     std::string& err,
                                     bool* outModified) {
	err.clear();
	if (outModified) { *outModified = false; }
	if (!hasSpecConstantOps(spirv)) { return true; }

	spvir::ParsedModule parsed = spvir::buildVulkan13Module(spirv);
	if (!parsed.ctx) {
		err = "spec-const freeze: failed to parse SPIR-V module" +
		      (parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")"));
		return false;
	}
	spvir::IRContext* ctx = parsed.ctx.get();
	spvir::expandDecorationGroups(ctx);

	bool modified = false;
	if (!spvir::freezeSpecConstantsInContext(ctx, fixedSpecs, freezeAllDefaults, err, &modified)) {
		return false;
	}
	if (!modified) { return true; }

	std::vector<uint32_t> out;
	ctx->module()->ToBinary(&out, /*skip_nop=*/true);
	spirv = std::move(out);
	if (outModified) { *outModified = true; }
	return true;
}

}  // namespace mvk
