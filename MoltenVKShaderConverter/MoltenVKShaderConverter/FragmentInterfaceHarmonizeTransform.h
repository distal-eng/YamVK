/*
 * FragmentInterfaceHarmonizeTransform.h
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
 * FragmentInterfaceHarmonizeTransform.h
 *
 * Fragment-input interface harmonization (prevents pipeline link failures and black screens,
 * plus cross-split component partitioning and 64-bit input narrowing).
 *
 * Metal matches fragment [[user(locnN)]] stage_in members against previous-stage outputs
 * by NAME AND TYPE. This pre-pass harmonizes mismatched scalar base types (via OpBitcast),
 * unwritten varyings (demoted to Private with OpConstantNull when prevOutsComplete),
 * 64-bit narrowing, and cross-split component partitions while keeping matched interfaces
 * byte-identical.
 *
 * Public converter header — exposes zero SPIRV-Tools headers.
 */

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mvk {

/// One previous-stage output leaf, from MoltenVK's vertex/tess-eval/mesh reflection.
struct FragInputPrevOutput {
	uint32_t location = 0;
	uint32_t component = 0;
	uint32_t baseType = 0;    ///< 0 = unknown/other, 1 = f32, 2 = i32, 3 = u32, 4 = i64_slot (uint2/uint4), 5 = u64_slot (uint2/uint4)
	uint32_t vecWidth = 0;
	bool perPrimitive = false;
};

enum class HarmonizeFragInResult {
	Unchanged,     ///< Interface already Metal-consistent (or nothing actionable); `spirv` untouched.
	Rewritten,     ///< One or more inputs harmonized; `spirv` replaced in place.
	Error,         ///< Rewrite failed; `spirv` untouched, `errorMsg` set. Callers should proceed
	               ///< with the original module (the Metal compile fails the same way it does today).
};

HarmonizeFragInResult harmonizeFragmentInputInterface(const std::vector<uint32_t>& srcSpirv,
													  std::vector<uint32_t>& outSpirv,
													  const std::vector<FragInputPrevOutput>& prevOuts,
													  bool prevOutsComplete,
													  std::string& errorMsg,
													  const std::vector<std::pair<uint32_t, uint32_t>>* fixedSpecConstants = nullptr);

HarmonizeFragInResult harmonizeFragmentInputInterface(std::vector<uint32_t>& spirv,
													  const std::vector<FragInputPrevOutput>& prevOuts,
													  bool prevOutsComplete,
													  std::string& errorMsg);

}  // namespace mvk
