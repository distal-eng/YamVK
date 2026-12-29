/*
 * SPIRVTransformIR.h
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
 * SPIRVTransformIR.h
 *
 * Private SPIRV-Tools IR quarantine and shared helper surface for MoltenVKShaderConverter's
 * binary-to-binary SPIR-V transform passes (GS->MeshEXT, CullDistance->ClipDistance,
 * stage-control helper inlining, and fragment-input interface harmonization).
 *
 * NEVER included from any public converter header (GSToMeshTransform.h,
 * CullDistanceToClipTransform.h, StageControlInlineTransform.h,
 * FragmentInterfaceHarmonizeTransform.h, SPIRVToMSLConverter.h).
 * Optimizer pass headers (ssa_rewrite_pass.h .. eliminate_dead_functions_pass.h) are further
 * confined strictly to SPIRVTransformIR.cpp.
 */

#pragma once

#include "source/opt/build_module.h"
#include "source/opt/ir_context.h"
#include "source/opt/module.h"
#include "source/opt/function.h"
#include "source/opt/basic_block.h"
#include "source/opt/instruction.h"
#include "source/opt/type_manager.h"
#include "source/opt/constants.h"

#include "spirv/unified1/spirv.hpp11"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mvk {
struct MVKGSRecordNode;
namespace spvir {

using spvtools::opt::IRContext;
using spvtools::opt::Instruction;
using spvtools::opt::Module;
using spvtools::opt::Function;
using spvtools::opt::BasicBlock;
using spvtools::opt::Operand;

// Full-unroll budget for flattenStructuredControlFlow: above this post-flatten instruction count
// the module is rebuilt and only emit-bearing loops are unrolled (surviving loops classify as
// dynamic-emit). Calibration: Metal's PSO back-end is superlinearly slow on huge single-block
// bodies — CTS spirv_assembly.type data loops unroll to ~100k instructions = 122 s (u8) / ~200k
// = 29 s (u32) of MTLCompilerService per pipeline, while real GS shapes stay in the hundreds.
constexpr size_t kFlattenedInstructionBudget = 8192;

/**
 * Owning wrapper for a SPIRV-Tools IRContext parsed under SPV_ENV_VULKAN_1_3 with a lifetime-safe
 * diagnostic consumer attached to both BuildModule and IRContext::SetMessageConsumer().
 */
struct ParsedModule {
	std::unique_ptr<IRContext> ctx;
	std::shared_ptr<std::string> errorLog;

	const std::string& error() const {
		static const std::string kEmpty;
		return errorLog ? *errorLog : kEmpty;
	}
};

/** Parse `spirv` under unified SPV_ENV_VULKAN_1_3 and attach a lifetime-safe message consumer. */
ParsedModule buildVulkan13Module(const std::vector<uint32_t>& spirv);

/**
 * Guard raw SPIR-V binary word count (<= 4,000,000 words) and compact sparse ID bounds
 * (> 1,000,000) into dense 1..K IDs in O(spirv.size()) via spvBinaryParse with zero
 * idBound-sized allocations. Leaves dense binaries untouched.
 */
bool compactSparseSPIRVBinaryIds(std::vector<uint32_t>& spirv, std::string& err);

/** First OpEntryPoint whose execution model is Geometry, or nullptr. */
Instruction* findGeometryEntryPoint(Module* module);

/** The function body with result_id == fnId, or nullptr. */
Function* findFunction(Module* module, uint32_t fnId);

/** True iff any function block carries an OpLoopMerge or OpSelectionMerge (structured control flow). */
bool moduleHasStructuredControlFlow(IRContext* ctx);

/** Total instruction count across all function bodies. */
size_t moduleInstructionCount(IRContext* ctx);

/**
 * Run MergeReturnPass to coalesce multiple OpReturn sites in every function into a single exit block.
 */
void mergeFunctionReturns(IRContext* ctx);

/**
 * Run MergeReturnPass -> InlineExhaustivePass -> EliminateDeadFunctionsPass -> BlockMergePass
 * directly with the IRContext's diagnostic consumer attached to each pass.
 */
void inlineAndMergeEntryHelpers(IRContext* ctx);

/**
 * Classify whether `fn` executes every emit/cut marker (`OpEmitVertex`, `OpEndPrimitive`,
 * `OpEmitStreamVertex`, `OpEndStreamPrimitive`) unconditionally in deterministic Reverse Post-Order
 * (RPO): unique `OpReturn` `outExitBlk`, zero `OpKill`/`OpTerminateInvocation`, and every emit-bearing
 * block at loop depth 0 both post-dominating `fn->entry()` and dominating `outExitBlk`.
 * Always populates `outRPOBlocks` with reachable blocks in RPO order and `outExitBlk` when unique.
 */
bool classifyStaticEmitOrder(IRContext* ctx, Function* fn,
                             std::vector<BasicBlock*>& outRPOBlocks,
                             BasicBlock*& outExitBlk);

/**
 * Best-effort flatten of structured control flow into straight-line code via SSARewritePass,
 * LoopUnroller, DeadBranchElimPass, and BlockMergePass. When `emitLoopsOnly` is true, only
 * loops containing emit/cut markers or function calls (and inner loops nested inside them,
 * subject to the trip/instruction budget) receive LoopControl::Unroll; pure data loops stay rolled.
 */
void flattenStructuredControlFlow(IRContext* ctx, bool emitLoopsOnly = false);

/** Pointee type <id> of an OpTypePointer, or 0. */
uint32_t pointeeTypeId(IRContext* ctx, uint32_t ptrTypeId);

/** Conservative MeshEXT-threadgroup staged size of a value of `typeId`. */
uint32_t stagedByteSize(IRContext* ctx, uint32_t typeId);

/** MSL device-memory (natural C++) size and alignment for scalars, vectors, and aggregates. */
void mslDeviceSizeAlign(IRContext* ctx, uint32_t typeId, uint32_t& size, uint32_t& align);

inline Operand idOp(uint32_t id)  { return Operand(SPV_OPERAND_TYPE_ID, {id}); }
inline Operand litOp(uint32_t v)  { return Operand(SPV_OPERAND_TYPE_LITERAL_INTEGER, {v}); }

/** Pack a NUL-terminated UTF-8 string into SPIR-V little-endian literal-string words. */
std::vector<uint32_t> encodeLiteralString(const char* str);

/** Decode a SPIR-V literal-string operand to std::string. */
std::string decodeLiteralString(const Operand& op);

/**
 * Materialize all OpGroupDecorate and OpGroupMemberDecorate instructions into direct
 * OpDecorate / OpMemberDecorate annotations and remove the decoration groups.
 * Called immediately after buildVulkan13Module() across all SPIR-V transform passes.
 */
void expandDecorationGroups(IRContext* ctx);

/**
 * Isolate the single `(targetModel, targetName)` OpEntryPoint in a multi-EP SPIR-V module:
 * removes sibling OpEntryPoints, their OpExecutionMode(Id)s, unreachable functions, and
 * unreferenced foreign-stage Input/Output interface variables. Single-EP modules return immediately.
 */
bool pruneNonTargetEntryPoints(IRContext* ctx, spv::ExecutionModel targetModel,
                               const std::string& targetName, Instruction*& outEntry,
                               std::string& err);

/**
 * Find or insert a deduplicated OpTypePointer(sc, pointeeId) positioned strictly before
 * `insertBefore` in module->types_values() (moving an existing later definition earlier if needed).
 * Guarantees zero duplicate OpTypePointer instructions and zero forward references.
 */
uint32_t findOrCreatePointerTypeBefore(IRContext* ctx, uint32_t pointeeId,
                                       spv::StorageClass sc, Instruction* insertBefore);

/** Find or append a deduplicated OpTypePointer(sc, pointeeId) in module->types_values(). */
uint32_t findOrCreatePointerTypePool(IRContext* ctx, uint32_t pointeeId, spv::StorageClass sc);

/**
 * Demote `demoteVars` from Input/Output to StorageClass::Private without mutating any shared
 * OpTypePointer in place, then propagate StorageClass::Private across multi-hop pointer users
 * (OpAccessChain, OpInBoundsAccessChain, OpPtrAccessChain, OpInBoundsPtrAccessChain,
 * OpCopyObject, OpPhi, OpSelect). Fails fast if an OpPhi/OpSelect mixes stage I/O with a
 * non-Private storage class or if a demoted pointer reaches an uninlined OpFunctionCall.
 */
bool demoteVariablesToPrivateWorklist(
	IRContext* ctx,
	const std::vector<uint32_t>& demoteVars,
	std::string& err,
	const std::unordered_map<uint32_t, uint32_t>* pointeeTypeRemap = nullptr);

/** Single source of truth for standalone GS output builtins lowered onto the per-primitive block. */
bool isPerPrimStandaloneBuiltin(spv::BuiltIn bi);

/** Plain 32-bit integer constant (or OpConstantNull) stream operand, or -1 otherwise. */
int64_t plainConstStream(IRContext* ctx, uint32_t id);

/** If `typeId` is OpTypeArray of 32-bit float with a literal length, return the length; else 0. */
uint32_t floatArrayLen(IRContext* ctx, uint32_t typeId);

/**
 * In-context specialization-constant freezer and folder (assumes expandDecorationGroups(ctx)
 * has already run on `ctx`). Eliminates double BuildModule/ToBinary across GS, CullDistance,
 * and Feeder VS record reflection.
 */
bool freezeSpecConstantsInContext(IRContext* ctx,
                                  const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecs,
                                  bool freezeAllDefaults,
                                  std::string& err,
                                  bool* outModified = nullptr);

/**
 * Authoritative recursive SPIR-V type -> MVKGSRecordNode arena builder (defined in
 * SPIRVFeederRecordLayout.cpp). Shared by GSToMeshTransform (userIn) and
 * getShaderOutputRecordNodes (Feeder VS outputs).
 */
bool buildGSRecordNodeFromSPIRVType(IRContext* ctx, uint32_t typeId, bool demoteFp64ToFp32,
                                    uint32_t location, uint8_t component,
                                    std::vector<MVKGSRecordNode>& nodes, uint32_t& outNodeIdx,
                                    std::string& err);

}  // namespace spvir

/**
 * Fast O(words) header/global-section pre-scan: true iff `spirv` contains any OpSpecConstant*
 * instruction (True/False/Scalar/Composite/Op). Zero allocations and zero IR parse.
 */
bool hasSpecConstantOps(const std::vector<uint32_t>& spirv);

/**
 * Freeze <= 32-bit scalar specialization constants to plain constants and fold OpSpecConstantOp /
 * OpSpecConstantComposite prior to binary-to-binary SPIR-V transforms.
 * - `fixedSpecs`: sorted (SpecId, rawWord) overrides from VkSpecializationInfo.
 * - `freezeAllDefaults`: true for Geometry shaders (freezes all <= 32-bit scalar spec constants,
 *   preserving SPIR-V defaults when not overridden); false for non-GS passes (freezes ONLY scalar
 *   spec constants transitively sizing Input/Output OpTypeArray lengths).
 * 64-bit spec constants (int64/uint64/double) are never frozen so their SpecId survives intact.
 */
bool freezeSpecConstantsForTransform(std::vector<uint32_t>& spirv,
                                     const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecs,
                                     bool freezeAllDefaults,
                                     std::string& err,
                                     bool* outModified = nullptr);

}  // namespace mvk
