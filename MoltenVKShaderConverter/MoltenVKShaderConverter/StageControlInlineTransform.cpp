/*
 * StageControlInlineTransform.cpp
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
 * StageControlInlineTransform.cpp
 *
 * Exhaustive helper inlining for RT stage-control ops (OpTraceRayKHR, OpExecuteCallableKHR,
 * OpIgnoreIntersectionKHR, OpTerminateRayKHR, OpReportIntersectionKHR) and TaskEXT
 * OpEmitMeshTasksEXT when placed inside non-entry helper functions.
 */

#include "StageControlInlineTransform.h"
#include "SPIRVTransformIR.h"

#include <algorithm>
#include <unordered_set>

namespace mvk {

using namespace spvir;

bool hasNonEntryRTStageControlOp(const std::vector<uint32_t>& words) {
	constexpr uint32_t kOpEntryPoint = 15, kOpVariable = 59, kOpFunction = 54;
	auto isStageControlOp = [](uint32_t op) {
		constexpr uint32_t kOpTraceRayKHR = 4445, kOpExecuteCallableKHR = 4446,
						   kOpIgnoreIntersectionKHR = 4448, kOpTerminateRayKHR = 4449,
						   kOpReportIntersectionKHR = 5334;
		return op == kOpTraceRayKHR || op == kOpExecuteCallableKHR ||
			   op == kOpIgnoreIntersectionKHR || op == kOpTerminateRayKHR ||
			   op == kOpReportIntersectionKHR;
	};
	auto isRTStorageClass = [](uint32_t sc) {
		constexpr uint32_t kSCCallableDataKHR = 5328, kSCIncomingCallableDataKHR = 5329,
						   kSCRayPayloadKHR = 5338, kSCHitAttributeKHR = 5339,
						   kSCIncomingRayPayloadKHR = 5342, kSCShaderRecordBufferKHR = 5343;
		return sc == kSCCallableDataKHR || sc == kSCIncomingCallableDataKHR ||
			   sc == kSCRayPayloadKHR || sc == kSCHitAttributeKHR ||
			   sc == kSCIncomingRayPayloadKHR || sc == kSCShaderRecordBufferKHR;
	};
	std::vector<uint32_t> entryIds;
	std::unordered_set<uint32_t> rtVarIds;
	uint32_t curFn = 0;
	size_t w = 5;  // header words
	while (w < words.size()) {
		uint32_t wc = words[w] >> 16, op = words[w] & 0xFFFFu;
		if (wc == 0 || w + wc > words.size()) { break; }  // malformed; let the real parser complain
		if (op == kOpEntryPoint && wc >= 3) { entryIds.push_back(words[w+2]); }
		else if (op == kOpVariable && wc >= 4 && isRTStorageClass(words[w+3])) { rtVarIds.insert(words[w+2]); }
		else if (op == kOpFunction && wc == 5) { curFn = words[w+2]; }
		else if (curFn && std::find(entryIds.begin(), entryIds.end(), curFn) == entryIds.end()) {
			if (isStageControlOp(op)) { return true; }
			if ( !rtVarIds.empty() ) {
				for (size_t i = 1; i < wc; ++i) {
					if (rtVarIds.count(words[w+i])) { return true; }
				}
			}
		}
		w += wc;
	}
	return false;
}

bool hasNonEntryTaskStageControlOp(const std::vector<uint32_t>& words) {
	constexpr uint32_t kOpEntryPoint = 15, kOpFunction = 54, kOpEmitMeshTasksEXT = 5294;
	std::vector<uint32_t> entryIds;
	uint32_t curFn = 0;
	size_t w = 5;
	while (w < words.size()) {
		uint32_t wc = words[w] >> 16, op = words[w] & 0xFFFFu;
		if (wc == 0 || w + wc > words.size()) { break; }
		if (op == kOpEntryPoint && wc >= 3) { entryIds.push_back(words[w+2]); }
		else if (op == kOpFunction && wc == 5) { curFn = words[w+2]; }
		else if (curFn && std::find(entryIds.begin(), entryIds.end(), curFn) == entryIds.end()) {
			if (op == kOpEmitMeshTasksEXT) { return true; }
		}
		w += wc;
	}
	return false;
}

namespace {

InlineRTHelpersResult inlineStageControlHelpersImpl(std::vector<uint32_t>& spirv,
													const char* tag,
													bool (*helperHasOp)(const std::vector<uint32_t>&),
													const char* remainMsg,
													std::string& errorMsg) {
	errorMsg.clear();
	auto fail = [&](const std::string& m) {
		errorMsg = std::string(tag) + ": " + m;
		return InlineRTHelpersResult::Error;
	};

	// --- raw pre-scan: bail before any parse work unless a helper holds a stage-control op ---
	if ( !helperHasOp(spirv) ) { return InlineRTHelpersResult::NotApplicable; }

	// --- parse (unified SPV_ENV_VULKAN_1_3) ---
	ParsedModule parsed = buildVulkan13Module(spirv);
	if ( !parsed.ctx ) {
		return fail("failed to parse SPIR-V module" +
					(parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")")));
	}
	IRContext* ctx = parsed.ctx.get();
	expandDecorationGroups(ctx);

	// --- inline every call, drop the dead helpers, and tidy the branch chains ---
	// Clear FunctionControlMask::DontInline on non-entry callees and run MergeReturnPass first so
	// InlineExhaustivePass does not refuse -O0/DontInline or multi-exit/early-return helpers
	// calling OpEmitMeshTasksEXT / RT stage-control ops.
	{
		std::unordered_set<uint32_t> entryFnIds;
		for (const Instruction& ep : ctx->module()->entry_points()) {
			entryFnIds.insert(ep.GetSingleWordInOperand(1));
		}
		for (Function& fn : *ctx->module()) {
			if (entryFnIds.count(fn.result_id())) { continue; }
			Instruction& def = fn.DefInst();
			uint32_t fc = def.GetSingleWordInOperand(0);
			if (fc & uint32_t(spv::FunctionControlMask::DontInline)) {
				def.SetInOperand(0, { fc & ~uint32_t(spv::FunctionControlMask::DontInline) });
			}
		}
		inlineAndMergeEntryHelpers(ctx);
	}

	// --- serialize + verify the ops all reached entry functions ---
	std::vector<uint32_t> out;
	ctx->module()->ToBinary(&out, /*skip_nop*/ true);
	if (helperHasOp(out)) {
		return fail(std::string(remainMsg) +
					(parsed.error().empty() ? std::string() : (" (" + parsed.error() + ")")));
	}
	spirv = std::move(out);
	return InlineRTHelpersResult::Transformed;
}

}  // namespace

InlineRTHelpersResult inlineRTStageControlHelpers(std::vector<uint32_t>& spirv, std::string& errorMsg) {
	return inlineStageControlHelpersImpl(
		spirv,
		"rt-inline",
		&hasNonEntryRTStageControlOp,
		"a ray tracing stage-control op remains in a function the inliner could not remove",
		errorMsg);
}

InlineRTHelpersResult inlineTaskStageControlHelpers(std::vector<uint32_t>& spirv, std::string& errorMsg) {
	return inlineStageControlHelpersImpl(
		spirv,
		"task-inline",
		&hasNonEntryTaskStageControlOp,
		"an OpEmitMeshTasksEXT remains in a function the inliner could not remove",
		errorMsg);
}

}  // namespace mvk
