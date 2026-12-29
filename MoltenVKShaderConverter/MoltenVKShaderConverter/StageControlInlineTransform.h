/*
 * StageControlInlineTransform.h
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
 * StageControlInlineTransform.h
 *
 * Ray Tracing & Mesh Shading: exhaustive helper-function inlining for stage-control ops.
 *
 * OpTraceRayKHR / OpExecuteCallableKHR / OpReportIntersectionKHR / OpEmitMeshTasksEXT lower
 * against entry-scope state, and OpIgnoreIntersectionKHR / OpTerminateRayKHR must return from
 * the *stage*, not from a callee. These passes exhaustively inline helper functions when (and
 * only when) such an op sits outside an entry-point function.
 *
 * Public converter header — exposes zero SPIRV-Tools headers.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mvk {

enum class InlineRTHelpersResult {
	NotApplicable,   ///< No stage-control op outside an entry function; `spirv` untouched.
	Transformed,     ///< Module fully inlined; `spirv` replaced in place.
	Error,           ///< A call could not be inlined; `spirv` untouched, `errorMsg` set.
};

/** Fast read-only scan: true iff a non-entry function holds an RT stage-control op or RT storage-class reference. */
bool hasNonEntryRTStageControlOp(const std::vector<uint32_t>& spirv);

/** Fast read-only scan: true iff a non-entry function holds OpEmitMeshTasksEXT. */
bool hasNonEntryTaskStageControlOp(const std::vector<uint32_t>& spirv);

/** Inline all function calls in `spirv` if an RT stage-control op sits in a helper function. */
InlineRTHelpersResult inlineRTStageControlHelpers(std::vector<uint32_t>& spirv, std::string& errorMsg);

/** Inline all function calls in `spirv` if OpEmitMeshTasksEXT sits in a non-entry helper function. */
InlineRTHelpersResult inlineTaskStageControlHelpers(std::vector<uint32_t>& spirv, std::string& errorMsg);

}  // namespace mvk
