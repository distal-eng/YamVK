/*
 * MVKCommandPool.mm
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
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

// Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
#include "MVKCommandPool.h"
#include "MVKCommandBuffer.h"
#include "MVKImage.h"
#include "MVKQueue.h"
#include "MVKDeviceMemory.h"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"

using namespace std;

// Diagnostic toggle: MVK_CMDPOOL_TEST_KEEP_ENCODING_POOL=1 restores the legacy behavior, in
// which neither vkResetCommandPool(RELEASE_RESOURCES) nor vkTrimCommandPool released anything the
// encoding pool holds. Test knob only.
static bool mvkCmdPoolTestKeepEncodingPool() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool keep = [] {
		const char* s = getenv("MVK_CMDPOOL_TEST_KEEP_ENCODING_POOL");
		return mvkTestKnobOn(s);
	}();
	return keep;
#else
	return false;
#endif
}

// Diagnostic toggle: MVK_CMDPOOL_TEST_FULL_CLEAR=1 restores the legacy behavior, in which a
// releasing reset also threw away every cached pipeline state and depth-stencil state the encoding
// pool holds, so the next clear, blit or indirect-draw conversion on the pool compiled it again.
// Test knob only.
static bool mvkCmdPoolTestFullClear() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool full = [] {
		const char* s = getenv("MVK_CMDPOOL_TEST_FULL_CLEAR");
		return mvkTestKnobOn(s);
	}();
	return full;
#else
	return false;
#endif
}

#pragma mark -
#pragma mark MVKCommandPool


// Reset all of the command buffers
VkResult MVKCommandPool::reset(VkCommandPoolResetFlags flags) {
	bool releaseRez = mvkAreAllFlagsEnabled(flags, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);

	VkCommandBufferResetFlags cmdBuffFlags = releaseRez ? VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT : 0;

	for (auto& cb : _allocatedCommandBuffers) { cb->reset(cmdBuffFlags); }

	if (releaseRez) {
		uint64_t startTime = getPerformanceTimestamp();
		trim();
		// the encoding pool (cached pipeline states, transfer images and buffers, pooled draw
		// ICBs) was cleared by trim() until upstream 6ce5b00a (2020) moved trim() onto the .def
		// file and dropped that call, so RELEASE_RESOURCES released none of it. It is cleared HERE
		// and not in trim(), because only vkResetCommandPool guarantees no command buffer from this
		// pool is pending (VUID-vkResetCommandPool-commandPool-00040) and every one was just reset.
		//
		// what it releases is the MEMORY the encoding pool holds. The cached pipeline states
		// and depth-stencil states stay: they hold compiled code, not memory worth the name, and
		// Throwing them away made every releasing reset cost the pool's next clear, blit,
		// resolve and indirect-draw conversion a fresh compile each. A title that resets this way
		// per frame shows up in the performance statistics as the count of this tracker.
		if ( !mvkCmdPoolTestKeepEncodingPool() ) {
			if (mvkCmdPoolTestFullClear()) { _commandEncodingPool.clear(); }
			else { _commandEncodingPool.releaseMemoryBearingResources(); }
		}
		addPerformanceInterval(getPerformanceStats().device.commandPoolReleasingResets, startTime);
	}

	return VK_SUCCESS;
}


#pragma mark Command Buffers

VkResult MVKCommandPool::allocateCommandBuffers(const VkCommandBufferAllocateInfo* pAllocateInfo,
												VkCommandBuffer* pCmdBuffer) {
	VkResult rslt = VK_SUCCESS;
	uint32_t cbCnt = pAllocateInfo->commandBufferCount;
	for (uint32_t cbIdx = 0; cbIdx < cbCnt; cbIdx++) {
		MVKCommandBuffer* mvkCmdBuff = _commandBufferPool.acquireObject();
		mvkCmdBuff->init(pAllocateInfo);
		_allocatedCommandBuffers.insert(mvkCmdBuff);
        pCmdBuffer[cbIdx] = mvkCmdBuff->getVkCommandBuffer();

		// Command buffers start out in a VK_NOT_READY config result
		VkResult cbRslt = mvkCmdBuff->getConfigurationResult();
		if (cbRslt != VK_NOT_READY) {
			if (rslt == VK_SUCCESS) { rslt = cbRslt; }
			freeCommandBuffers(1, &pCmdBuffer[cbIdx]);
		}
	}
	return rslt;
}

void MVKCommandPool::freeCommandBuffers(uint32_t commandBufferCount,
										const VkCommandBuffer* pCommandBuffers) {
	for (uint32_t cbIdx = 0; cbIdx < commandBufferCount; cbIdx++) {
		MVKCommandBuffer* mvkCmdBuff = MVKCommandBuffer::getMVKCommandBuffer(pCommandBuffers[cbIdx]);
		if (_allocatedCommandBuffers.erase(mvkCmdBuff)) {
			mvkCmdBuff->reset(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
			_commandBufferPool.returnObject(mvkCmdBuff);
		}
	}
}

id<MTLCommandBuffer> MVKCommandPool::getMTLCommandBuffer(MVKCommandUse cmdUse, uint32_t queueIndex, bool attachDefaultErrorHandler) {
	return _device->getQueue(_queueFamilyIndex, queueIndex)->getMTLCommandBuffer(cmdUse, true, attachDefaultErrorHandler);
}

// Clear the command type pool member variables.
void MVKCommandPool::trim() {
#	define MVK_CMD_TYPE_POOL(cmdType)       _cmd ##cmdType ##Pool.clear();
#	define MVK_CMD_TYPE_POOL_TAIL(cmdType)  MVK_CMD_TYPE_POOL(cmdType)
#	include "MVKCommandTypePools.def"
}

void MVKCommandPool::trimUnused() {
	trim();
	if ( !mvkCmdPoolTestKeepEncodingPool() ) {
		_commandEncodingPool.releaseFreeDrawICBs();
		_commandEncodingPool.trimUnusedBuffers();
	}
}


#pragma mark Construction

MVKCommandPool::MVKCommandPool(MVKDevice* device,
							   const VkCommandPoolCreateInfo* pCreateInfo,
							   bool usePooling) :
	MVKVulkanAPIDeviceObject(device),

// Initialize the command type pool member variables.
#	define MVK_CMD_TYPE_POOL_LAST(cmdType)  _cmd ##cmdType ##Pool(usePooling)
#	define MVK_CMD_TYPE_POOL(cmdType)  MVK_CMD_TYPE_POOL_LAST(cmdType),
#	include "MVKCommandTypePools.def"
	,
	_commandBufferPool(device, usePooling),
	_commandEncodingPool(this),
	_queueFamilyIndex(pCreateInfo->queueFamilyIndex)
#	define MVK_CMD_TYPE_POOL(cmdType)
#	define MVK_CMD_TYPE_POOL_LAST(cmdType)
#	define MVK_CMD_TYPE_POOL_TAIL(cmdType)  , _cmd ##cmdType ##Pool(usePooling)
#	include "MVKCommandTypePools.def"
{}

void MVKCommandPool::destroy() {
	MVKSmallVector<MVKCommandBuffer*, 16> cbs;
	cbs.assign(_allocatedCommandBuffers.begin(), _allocatedCommandBuffers.end());
	_allocatedCommandBuffers.clear();
	for (auto* cb : cbs) {
		cb->reset(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
		_commandBufferPool.returnObject(cb);
	}
	_commandBufferPool.clear();
	MVKVulkanAPIDeviceObject::destroy();
}

MVKCommandPool::~MVKCommandPool() {
	for (auto& mvkCB : _allocatedCommandBuffers) {
		_commandBufferPool.returnObject(mvkCB);
	}
}

#pragma mark -
#pragma mark MVKCommand subclass getTypePool() functions

// Implementations of the MVKCommand subclass getTypePool() functions.
#define MVK_TMPLT_DECL  template<>
#define MVK_CMD_TYPE_POOL(cmdType)					  										\
MVKCommandTypePool<MVKCommand>* MVKCmd ##cmdType ::getTypePool(MVKCommandPool* cmdPool) {	\
	return (MVKCommandTypePool<MVKCommand>*)&cmdPool->_cmd  ##cmdType ##Pool;				\
}
#define MVK_CMD_TYPE_POOL_TAIL(cmdType)  MVK_CMD_TYPE_POOL(cmdType)
#define MVK_CMD_TYPE_POOL_TAIL_CUSTOM_GET(cmdType)
#include "MVKCommandTypePools.def"

MVKCommandTypePool<MVKCommand>* MVKCmdBindDescriptorBufferEmbeddedSamplers::getTypePool(MVKCommandPool* cmdPool) {
	// MVKCommandBuffer::releaseCommands() returns commands to the pool without
	// invoking ~MVKCommand(). Release & clear _slice here so CB reset/free/prefill never pins slab slices.
	if (_slice) {
		_slice->release();
		_slice = nullptr;
	}
	return (MVKCommandTypePool<MVKCommand>*)&cmdPool->_cmdBindDescriptorBufferEmbeddedSamplersPool;
}


