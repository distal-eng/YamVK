/*
 * MVKCmdMetalFX.mm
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

#include "MVKCmdMetalFX.h"
#include "MVKCommandBuffer.h"
#include "MVKDevice.h"
#include "MVKMetalFXManager.h"

#include <cstring>


#pragma mark -
#pragma mark MVKCmdMetalFXUpscale

VkResult MVKCmdMetalFXUpscale::setContent(MVKCommandBuffer* cmdBuff, VkDeviceSize dstOffset, const void* pData) {
	_valid = false;
	memset(&_packet, 0, sizeof(_packet));
	for (uint32_t i = 0; i < MVK_METALFX_SLOT_COUNT; ++i) {
		_viewTokens[i].gen = 0u;
		_viewTokens[i].slotIndex = MVK_METALFX_INVALID_VIEW_SLOT;
		_viewTokens[i].pad = 0u;
	}
	if (!cmdBuff || !pData) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	MVKDevice* dev = cmdBuff->getDevice();
	if (!dev || !dev->getMVKConfig().metalFXUpscaleEnabled) {
		return VK_SUCCESS;
	}
	if (dstOffset < MVK_METALFX_CMD_REGION_OFFSET ||
	    dstOffset >= MVK_METALFX_SENTINEL_BYTES ||
	    ((dstOffset - MVK_METALFX_CMD_REGION_OFFSET) % MVK_METALFX_BANK_STRIDE) != 0u) {
		return VK_SUCCESS;
	}
	const uint32_t expectedBank = (uint32_t)((dstOffset - MVK_METALFX_CMD_REGION_OFFSET) / MVK_METALFX_BANK_STRIDE);

	memcpy(&_packet, pData, sizeof(MVKMetalFXPacket));
	const uint32_t crc = mvkMetalFXCRC32C(&_packet, offsetof(MVKMetalFXPacket, crc32c));
	if (_packet.magicLo != MVK_METALFX_MAGIC_LO ||
	    _packet.magicHi != MVK_METALFX_EVAL_MAGIC_HI ||
	    _packet.version != MVK_METALFX_WIRE_VERSION ||
	    _packet.opcode != MVK_METALFX_OPCODE_EVAL_TEMPORAL ||
	    _packet.bankIndex != expectedBank ||
	    _packet.crc32c != crc) {
		return VK_SUCCESS;
	}

	MVKMetalFXManager* mfx = dev->getMetalFXManager();
	if (!mfx) {
		return VK_SUCCESS;
	}
	if (!mfx->consumeBank(_packet.bankIndex, _packet.seq, _viewTokens)) {
		mfx->noteConsumeBankMiss(_packet.bankIndex, _packet.seq);
		return VK_SUCCESS;
	}

	cmdBuff->recordMetalFXUpscaleCommand();
	_valid = true;
	return VK_SUCCESS;
}

void MVKCmdMetalFXUpscale::encode(MVKCommandEncoder* cmdEncoder) {
	if (!_valid || !cmdEncoder) { return; }
	MVKDevice* dev = cmdEncoder->getDevice();
	if (!dev) { return; }
	if (MVKMetalFXManager* mfx = dev->getMetalFXManagerIfExists()) {
		mfx->encodeUpscale(cmdEncoder, _packet, _viewTokens);
	}
}
