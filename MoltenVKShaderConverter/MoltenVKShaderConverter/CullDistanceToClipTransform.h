/*
 * CullDistanceToClipTransform.h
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
 * CullDistanceToClipTransform.h
 *
 * BuiltIn CullDistance -> BuiltIn ClipDistance lowering transform.
 *
 * Metal has no cull distance (MSL's [[cull_distance]] is ignored and then rejected), and the
 * stock SPIRV-Cross MSL backend emits NON-COMPILING code for a vertex-stage gl_CullDistance
 * output. For plain (non-geometry) pipelines we lower cull distance onto the proven hardware clip
 * path at the SPIR-V level: BuiltIn CullDistance -> BuiltIn ClipDistance, merged after any
 * existing clip array (cull index i -> clip index m+i, m = declared clip array size).
 *
 * Public converter header — exposes zero SPIRV-Tools headers.
 */

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mvk {

enum class CullToClipResult {
	NotApplicable,   ///< Module has no CullDistance decoration; `spirv` untouched.
	Transformed,     ///< CullDistance rewritten onto ClipDistance; `spirv` replaced in place.
	Error,           ///< Unsupported shape; `spirv` untouched, `errorMsg` set (never garbage).
};

/** Fast read-only header scan: true iff `spirv` carries any BuiltIn::CullDistance decoration. */
bool hasCullDistanceDecoration(const std::vector<uint32_t>& spirv);

/**
 * Rewrite every BuiltIn CullDistance in `inSpirv` onto BuiltIn ClipDistance, writing `outSpirv`
 * ONLY when returning CullToClipResult::Transformed (preserves zero-copy on NotApplicable/Error).
 * Optionally freezes IO-size spec constants in the same IRContext when `fixedSpecConstants` is set.
 */
CullToClipResult transformCullDistanceToClip(
	const std::vector<uint32_t>& inSpirv,
	std::vector<uint32_t>& outSpirv,
	std::string& errorMsg,
	uint32_t* cullSatFirst = nullptr,
	uint32_t* cullSatEnd = nullptr,
	const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants = nullptr);

/** In-place convenience overload (writes `spirv` only on Transformed). */
CullToClipResult transformCullDistanceToClip(
	std::vector<uint32_t>& spirv,
	std::string& errorMsg,
	uint32_t* cullSatFirst = nullptr,
	uint32_t* cullSatEnd = nullptr,
	const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants = nullptr);

}  // namespace mvk
