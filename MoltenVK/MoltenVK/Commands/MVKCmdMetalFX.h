/*
 * MVKCmdMetalFX.h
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

#pragma once

#include "MVKCommand.h"
#include "MVKMetalFXWire.h"


#pragma mark -
#pragma mark MVKCmdMetalFXUpscale

/** Recorded NGX->MetalFX temporal/spatial upscale command. */
class MVKCmdMetalFXUpscale : public MVKCommand {

public:
	VkResult setContent(MVKCommandBuffer* cmdBuff, VkDeviceSize dstOffset, const void* pData);

	void encode(MVKCommandEncoder* cmdEncoder) override;
	MVKCommandKind getKind() const override { return kMVKCommandKindComputeWork; }
	bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }

protected:
	MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

	MVKMetalFXPacket _packet = {};
	MVKMetalFXViewToken _viewTokens[MVK_METALFX_SLOT_COUNT] = {};
	bool _valid = false;
};
