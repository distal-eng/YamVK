/*
 * MVKCommandBuffer.mm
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
#include "MVKCommandBuffer.h"
#include "MVKFramebuffer.h"
#include "MVKCommandPool.h"
#include "MVKQueue.h"
#include "MVKPipeline.h"
#include "MVKDescriptorSet.h"
#include "MVKQueryPool.h"
#include "MVKFoundation.h"
#include "MVKCmdDraw.h"
#include "MVKCmdPipeline.h"
#include "MVKCmdQueries.h"
#include "MVKCmdRendering.h"
#include <sys/mman.h>
#include <fcntl.h>			// open(2)/O_APPEND for the census flush: see flushTempAllocObservations

using namespace std;


#pragma mark -
#pragma mark MVKCommandEncodingContext

// Sets the rendering objects, releasing the old objects, and retaining the new objects.
// Retaining the new is performed first, in case the old and new are the same object.
// With dynamic rendering, the objects are transient and only live as long as the
// duration of the active renderpass. To make it transient, it is released by the calling
// code after it has been retained here, so that when it is released again here at the
// end of the renderpass, it will automatically be destroyed. App-created objects are
// not released by the calling code, and will not be destroyed by the release here.
void MVKCommandEncodingContext::setRenderingContext(MVKRenderPass* renderPass, MVKFramebuffer* framebuffer) {

	if (renderPass) { renderPass->retain(); }
	if (_renderPass) { _renderPass->release(); }
	_renderPass = renderPass;

	if (framebuffer) { framebuffer->retain(); }
	if (_framebuffer) { _framebuffer->release(); }
	_framebuffer = framebuffer;
}

void MVKCommandEncodingContext::syncFences(MVKDevice *device, id<MTLCommandBuffer> mtlCommandBuffer) {
	if (!device->hasResidencySet()) return;

	// Synchronize all stages to their fences at index 0, which will be waited on in the next command buffer.
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		auto fenceIndex = fenceSlots.update[i];
		if (!fenceIndex) continue;

		auto encoder = [mtlCommandBuffer blitCommandEncoder];
		[encoder waitForFence:device->getFence((MVKBarrierStage)i, fenceIndex)];
		[encoder updateFence:device->getFence((MVKBarrierStage)i, 0)];
		[encoder endEncoding];
	}
}

// Release rendering objects in case this instance is destroyed before ending the current renderpass.
MVKCommandEncodingContext::~MVKCommandEncodingContext() {
	setRenderingContext(nullptr, nullptr);
}

static inline bool mvkTopologyNeedsComputeExpansion(VkPrimitiveTopology t) {
	switch (t) {
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
		case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
		case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
		case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
			return true;
		default:
			return false;
	}
}

static inline bool mvkIsLinePrimitiveTopology(VkPrimitiveTopology t) {
	return t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
		   t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
		   t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
		   t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
}

static constexpr uint32_t kMVKMaxCoalesceGapCommands = 64u;

static uint32_t mvkForceFullStateReissueEvery();


#pragma mark -
#pragma mark MVKCurrentSubpassInfo

void MVKCurrentSubpassInfo::beginRenderpass(MVKRenderPass* rp) {
	renderpass = rp;
	subpassIndex = 0;
	updateViewMask();
}
void MVKCurrentSubpassInfo::nextSubpass() {
	subpassIndex++;
	updateViewMask();
}
void MVKCurrentSubpassInfo::beginRendering(uint32_t viewMask) {
	renderpass = nullptr;
	subpassIndex = 0;
	subpassViewMask = viewMask;
}
void MVKCurrentSubpassInfo::updateViewMask() {
	subpassViewMask = renderpass ? renderpass->getSubpass(subpassIndex)->getViewMask() : 0;
}


#pragma mark -
#pragma mark MVKCommandBuffer

VkResult MVKCommandBuffer::begin(const VkCommandBufferBeginInfo* pBeginInfo) {

	reset(0);

	clearConfigurationResult();
	_canAcceptCommands = true;

	VkCommandBufferUsageFlags usage = pBeginInfo->flags;
	_isReusable = !mvkAreAllFlagsEnabled(usage, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
	_supportsConcurrentExecution = mvkAreAllFlagsEnabled(usage, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);

	// If this is a secondary command buffer, and contains inheritance info, set the inheritance info and determine
	// whether it contains render pass continuation info. Otherwise, clear the inheritance info, and ignore it.
	// Also check for and set any dynamic rendering inheritance info. The color format array must be copied locally.
	const VkCommandBufferInheritanceInfo* pInheritInfo = (_isSecondary ? pBeginInfo->pInheritanceInfo : nullptr);
	const VkCommandBufferInheritanceRenderingInfo* pInheritRendInfo = nullptr;
	const VkRenderingAttachmentLocationInfo* pInheritAttLocInfo = nullptr;
	const VkRenderingInputAttachmentIndexInfo* pInheritInpAttIdxInfo = nullptr;
	_hasSecondaryInheritanceInfo = mvkSetOrClear(&_secondaryInheritanceInfo, pInheritInfo);
	if (_hasSecondaryInheritanceInfo) {
		for (const auto* next = (VkBaseInStructure*)_secondaryInheritanceInfo.pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO:
					pInheritRendInfo = (VkCommandBufferInheritanceRenderingInfo*)next;
					break;
				case VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO:
					pInheritAttLocInfo = (VkRenderingAttachmentLocationInfo*)next;
					break;
				case VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO:
					pInheritInpAttIdxInfo = (VkRenderingInputAttachmentIndexInfo*)next;
					break;
				default:
					break;
			}
		}
	}

	_doesContinueRenderPass = mvkAreAllFlagsEnabled(usage, VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) && _hasSecondaryInheritanceInfo;

	_hasSecondaryInheritanceRenderingInfo = mvkSetOrClear(&_secondaryInheritanceRenderingInfo, pInheritRendInfo);
	if (_hasSecondaryInheritanceRenderingInfo) {
		_secondaryInheritanceColorAttachmentFormats.assign(_secondaryInheritanceRenderingInfo.pColorAttachmentFormats,
														   _secondaryInheritanceRenderingInfo.pColorAttachmentFormats + _secondaryInheritanceRenderingInfo.colorAttachmentCount);
		_secondaryInheritanceRenderingInfo.pColorAttachmentFormats = _secondaryInheritanceColorAttachmentFormats.data();
	}

	if (pInheritAttLocInfo) {
		_secondaryInheritanceColorAttachmentLocations.assign(pInheritAttLocInfo->pColorAttachmentLocations,
															 pInheritAttLocInfo->pColorAttachmentLocations + pInheritAttLocInfo->colorAttachmentCount);
		_hasSecondaryInheritanceColorAttachmentLocations = true;
	}

	if (pInheritInpAttIdxInfo) {
		if (pInheritInpAttIdxInfo->pColorAttachmentInputIndices) {
			_secondaryInheritanceColorAttachmentInputIndices.assign(pInheritInpAttIdxInfo->pColorAttachmentInputIndices,
																	pInheritInpAttIdxInfo->pColorAttachmentInputIndices + pInheritInpAttIdxInfo->colorAttachmentCount);
			_hasSecondaryInheritanceColorAttachmentInputIndices = true;
		}

		if (pInheritInpAttIdxInfo->pDepthInputAttachmentIndex) {
			_secondaryInheritanceDepthAttachmentInputIndex = *pInheritInpAttIdxInfo->pDepthInputAttachmentIndex;
			_hasSecondaryInheritanceDepthAttachmentInputIndex = true;
		}

		if (pInheritInpAttIdxInfo->pStencilInputAttachmentIndex) {
			_secondaryInheritanceStencilAttachmentInputIndex = *pInheritInpAttIdxInfo->pStencilInputAttachmentIndex;
			_hasSecondaryInheritanceStencilAttachmentInputIndex = true;
		}
	}

    if(_device->shouldPrefillMTLCommandBuffers() && !(_isSecondary || _supportsConcurrentExecution)) {
		@autoreleasepool {
			_prefilledMTLCmdBuffer = [_commandPool->getMTLCommandBuffer(kMVKCommandUseBeginCommandBuffer, 0) retain];    // retained
			auto prefillStyle = getMVKConfig().prefillMetalCommandBuffers;
			if (prefillStyle == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_IMMEDIATE_ENCODING ||
				prefillStyle == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_IMMEDIATE_ENCODING_NO_AUTORELEASE ) {
				_immediateCmdEncodingContext = new MVKCommandEncodingContext;
				_immediateCmdEncoder = new MVKCommandEncoder(this, prefillStyle);
				_immediateCmdEncoder->beginEncoding(_prefilledMTLCmdBuffer, _immediateCmdEncodingContext);
			}
		}
    }

    return getConfigurationResult();
}

void MVKCommandBuffer::beginSecondaryEncoding(MVKCommandEncoder* cmdEncoder) {
	if ( !_isSecondary ) { return; }

	if (_hasSecondaryInheritanceColorAttachmentLocations) {
		cmdEncoder->updateColorAttachmentLocations(_secondaryInheritanceColorAttachmentLocations.contents());
	}
}

void MVKCommandBuffer::releaseCommands(MVKCommand* command) {
    while(command) {
        MVKCommand* nextCommand = command->_next; // Establish next before returning current to pool.
        (command->getTypePool(getCommandPool()))->returnObject(command);
        command = nextCommand;
    }
}

void MVKCommandBuffer::releaseRecordedCommands() {
    releaseCommands(_head);
	_head = nullptr;
	_tail = nullptr;
	_activeSubpassCmd = nullptr;
	_activeDynamicRenderingCmd = nullptr;
	_activeDynamicRenderingStartCmdCount = 0;
	_lastEndedDynamicRenderingCmd = nullptr;
	_lastEndedDynamicRenderingEndCmdCount = 0;
}

void MVKCommandBuffer::flushImmediateCmdEncoder() {
    if(_immediateCmdEncoder) {
        _immediateCmdEncoder->endEncoding();
        delete _immediateCmdEncoder;
        _immediateCmdEncoder = nullptr;
        
        delete _immediateCmdEncodingContext;
        _immediateCmdEncodingContext = nullptr;
    }
}

VkResult MVKCommandBuffer::reset(VkCommandBufferResetFlags flags) {
    flushImmediateCmdEncoder();
	clearPrefilledMTLCommandBuffer();
	releaseRecordedCommands();
	_secondaryInheritanceInfo = {};
	_hasSecondaryInheritanceInfo = false;
	_secondaryInheritanceRenderingInfo = {};
	_hasSecondaryInheritanceRenderingInfo = false;
	_secondaryInheritanceColorAttachmentFormats.clear();
	_secondaryInheritanceColorAttachmentLocations.clear();
	_hasSecondaryInheritanceColorAttachmentLocations = false;
	_secondaryInheritanceColorAttachmentInputIndices.clear();
	_hasSecondaryInheritanceColorAttachmentInputIndices = false;
	_secondaryInheritanceDepthAttachmentInputIndex = 0;
	_hasSecondaryInheritanceDepthAttachmentInputIndex = false;
	_secondaryInheritanceStencilAttachmentInputIndex = 0;
	_hasSecondaryInheritanceStencilAttachmentInputIndex = false;
	_doesContinueRenderPass = false;
	_canAcceptCommands = false;
	_isReusable = false;
	_supportsConcurrentExecution = false;
	_wasExecuted = false;
	_isExecutingNonConcurrently.clear();
	_commandCount = 0;
	_currentSubpassInfo = {};
	_needsVisibilityResultMTLBuffer = false;
	_hasStageCounterTimestampCommand = false;
	_lastTessellationPipeline = nullptr;
	setConfigurationResult(VK_NOT_READY);

	if (mvkAreAllFlagsEnabled(flags, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT)) {
		// TODO: what are we releasing or returning here?
	}

	return VK_SUCCESS;
}

VkResult MVKCommandBuffer::end() {
	_canAcceptCommands = false;
	_activeDynamicRenderingCmd = nullptr;
	_activeDynamicRenderingStartCmdCount = 0;
	_lastEndedDynamicRenderingCmd = nullptr;
	_lastEndedDynamicRenderingEndCmdCount = 0;
    
    flushImmediateCmdEncoder();
	checkDeferredEncoding();

	return getConfigurationResult();
}

void MVKCommandBuffer::checkDeferredEncoding() {
	if (getMVKConfig().prefillMetalCommandBuffers == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_DEFERRED_ENCODING) {
		@autoreleasepool {
			MVKCommandEncodingContext encodingContext;
			MVKCommandEncoder encoder(this);
			encoder.encode(_prefilledMTLCmdBuffer, &encodingContext);
			if (isUsingMetalArgumentBuffers()) {
				encodingContext.syncFences(getDevice(), _prefilledMTLCmdBuffer);
			}

			// Once encoded onto Metal, if this command buffer is not reusable, we don't need the
			// MVKCommand instances anymore, so release them in order to reduce memory pressure.
			if ( !_isReusable ) { releaseRecordedCommands(); }
		}
	}
}

void MVKCommandBuffer::addCommand(MVKCommand* command) {
    if ( !_canAcceptCommands ) {
        setConfigurationResult(reportError(VK_NOT_READY, "Command buffer cannot accept commands before vkBeginCommandBuffer() is called."));
        return;
    }

	_commandCount++;

    if(_immediateCmdEncoder) {
        _immediateCmdEncoder->encodeCommands(command);
        if( !_isReusable ) {
            releaseCommands(command);
            return;
        }
    }

    if (_tail) { _tail->_next = command; }
    command->_next = nullptr;
    _tail = command;
    if ( !_head ) { _head = command; }
}

void MVKCommandBuffer::submit(MVKQueueCommandBufferSubmission* cmdBuffSubmit,
							  MVKCommandEncodingContext* pEncodingContext) {
	if ( !canExecute() ) { return; }

	if (_prefilledMTLCmdBuffer) {
		cmdBuffSubmit->setActiveMTLCommandBuffer(_prefilledMTLCmdBuffer);
		clearPrefilledMTLCommandBuffer();
	} else {
		MVKCommandEncoder encoder(this);
		encoder.encode(cmdBuffSubmit->getActiveMTLCommandBuffer(), pEncodingContext);
	}

	if ( !_supportsConcurrentExecution ) { _isExecutingNonConcurrently.clear(); }
}

//  (follow-up): a REUSABLE command buffer that hit ONE refused temporary-buffer
// allocation must be able to encode again. noteEncodingOutOfMemory() latches
// VK_ERROR_OUT_OF_DEVICE_MEMORY on the command buffer, canExecute() ends in
// `return wasConfigurationSuccessful()`, and begin() is the ONLY place that clears it — so without
// this, the SECOND submit() returns at its `if ( !canExecute() ) { return; }` with nothing encoded
// and the recorded work silently dropped, for the life of the buffer. made a transient refusal
// reachable (it used to kill the process), which is what turned a latent shape into a live defect.
//
// ⚠ WHY HERE AND NOT AT THE TOP OF submit(). The submission samples every command buffer's result
// in its own CONSTRUCTOR (MVKQueueFullCommandBufferSubmission, MVKQueue.mm), which runs before
// MVKQueue::submit() reads it, before execute(), before submitCommandBuffers(), and therefore
// before submit() here. A clear inside submit() would re-encode correctly and STILL report the
// stale -2: setConfigurationResult() is first-error-wins, so the submission is already -2, the
// re-harvest above cannot lower it, and commitActiveMTLCommandBuffer() returns the submission's
// result. Called from the constructor, strictly ahead of that sample, both halves come out right —
// submit #2 encodes, and vkQueueSubmit #2 reports whatever THAT encode actually did.
//
// THREE CONDITIONS, EACH LOAD-BEARING:
//   _isReusable               a one-time-submit buffer is already refused by canExecute()'s
//                             `!_isReusable && _wasExecuted` arm; clearing would say nothing true.
//   !_prefilledMTLCmdBuffer   under MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS there is NO re-encode
//                             — submit() hands over the already-encoded _prefilledMTLCmdBuffer — so
//                             clearing would submit the SAME damaged encode while reporting
//                             success. Prefill is armed for reusable buffers too (begin() excludes
//                             only secondary and SIMULTANEOUS_USE), so this is a live combination,
//                             ensuring prefill refusal is surfaced cleanly.
//   result is exactly VK_ERROR_OUT_OF_DEVICE_MEMORY
//                             the only value noteEncodingOutOfMemory sets, and the only
//                             setConfigurationResult(VK_ERROR_OUT_OF_DEVICE_MEMORY) anywhere in the
//                             driver. Every other result a command buffer latches is a structural
//                             VK_NOT_READY (reset, addCommand, and canExecute's three refusals) and
//                             stays sticky, because those describe the RECORDING and re-encoding
//                             cannot change them.
//
// The OOM is per-submission and recoverable — the same reason the latch is on the command buffer
// and never on the device (see noteEncodingOutOfMemory).
void MVKCommandBuffer::prepareForSubmissionCycle() {
	if (_isReusable && !_prefilledMTLCmdBuffer &&
		getConfigurationResult() == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
		clearConfigurationResult();
	}
}

bool MVKCommandBuffer::canExecute() {
	if (_isSecondary) {
		setConfigurationResult(reportError(VK_NOT_READY, "Secondary command buffers may not be submitted directly to a queue."));
		return false;
	}
	if ( !_isReusable && _wasExecuted ) {
		setConfigurationResult(reportError(VK_NOT_READY, "Command buffer does not support execution more that once."));
		return false;
	}

	// Do this test last so that _isExecutingNonConcurrently is only set if everything else passes
	if ( !_supportsConcurrentExecution && _isExecutingNonConcurrently.test_and_set()) {
		setConfigurationResult(reportError(VK_NOT_READY, "Command buffer does not support concurrent execution."));
		return false;
	}

	_wasExecuted = true;
	return wasConfigurationSuccessful();
}

// Return the number of bits set in the view mask, with a minimum value of 1.
uint32_t MVKCommandBuffer::getViewCount() const {
	uint32_t viewMask = 0;
	if (_doesContinueRenderPass) {
		MVKRenderPass* inheritedRenderPass = (MVKRenderPass*)_secondaryInheritanceInfo.renderPass;
		if (inheritedRenderPass) {
			viewMask = inheritedRenderPass->getSubpass(_secondaryInheritanceInfo.subpass)->getViewMask();
		} else {
			viewMask = _secondaryInheritanceRenderingInfo.viewMask;
		}
	} else {
		viewMask = _currentSubpassInfo.subpassViewMask;
	}
	return max(__builtin_popcount(viewMask), 1);
}

void MVKCommandBuffer::clearPrefilledMTLCommandBuffer() {

	// Metal command buffers do not return to their pool on release, nor do they support the
	// concept of a reset. In order to become available again in their pool, they must pass
	// through the commit step. This is unfortunate because if the app adds commands to this
	// command buffer and then chooses to reset it instead of submit it, we risk committing
	// a prefilled Metal command buffer that the app did not intend to submit, potentially
	// causing unexpected side effects. But unfortunately there is nothing else we can do.
	if (_prefilledMTLCmdBuffer && _prefilledMTLCmdBuffer.status == MTLCommandBufferStatusNotEnqueued) {
		[_prefilledMTLCmdBuffer commit];
	}

	[_prefilledMTLCmdBuffer release];
	_prefilledMTLCmdBuffer = nil;
}

#pragma mark Construction

// Initializes this instance after it has been created or retrieved from a pool.
void MVKCommandBuffer::init(const VkCommandBufferAllocateInfo* pAllocateInfo) {
	_commandPool = (MVKCommandPool*)pAllocateInfo->commandPool;
	_isSecondary = (pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);

	reset(0);
}

MVKCommandBuffer::~MVKCommandBuffer() {
	reset(0);
}

// Promote the initial visibility buffer and indication of timestamp use from the secondary buffers.
void MVKCommandBuffer::recordExecuteCommands(MVKArrayRef<MVKCommandBuffer*const> secondaryCommandBuffers) {
	for (MVKCommandBuffer* cmdBuff : secondaryCommandBuffers) {
		if (cmdBuff->_needsVisibilityResultMTLBuffer) { _needsVisibilityResultMTLBuffer = true; }
		if (cmdBuff->_hasStageCounterTimestampCommand) { _hasStageCounterTimestampCommand = true; }
	}
}

// Track whether a stage-based timestamp command has been added, so we know
// to update the timestamp command fence when ending a Metal command encoder.
void MVKCommandBuffer::recordTimestampCommand() {
	_hasStageCounterTimestampCommand = mvkIsAnyFlagEnabled(getMetalFeatures().counterSamplingPoints, MVK_COUNTER_SAMPLING_AT_PIPELINE_STAGE);
}


#pragma mark -
#pragma mark Tessellation constituent command management

void MVKCommandBuffer::recordBindPipeline(MVKCmdBindPipeline* mvkBindPipeline) {
	_lastTessellationPipeline = mvkBindPipeline->isTessellationPipeline() ? mvkBindPipeline : nullptr;
}


#pragma mark -
#pragma mark MVKCommandEncoder

// Activity performance tracking is put here to deliberately exclude when
// MVKConfiguration::prefillMetalCommandBuffers is set to immediate prefilling,
// because that would include app time between command submissions.
void MVKCommandEncoder::encode(id<MTLCommandBuffer> mtlCmdBuff,
							   MVKCommandEncodingContext* pEncodingContext) {
	uint64_t startTime = getPerformanceTimestamp();

    beginEncoding(mtlCmdBuff, pEncodingContext);
    encodeCommands(_cmdBuffer->_head);
    endEncoding();

	addPerformanceInterval(getPerformanceStats().queue.commandBufferEncoding, startTime);
}

void MVKCommandEncoder::beginEncoding(id<MTLCommandBuffer> mtlCmdBuff, MVKCommandEncodingContext* pEncodingContext) {
	_pEncodingContext = pEncodingContext;

    _subpassContents = VK_SUBPASS_CONTENTS_INLINE;
    _renderSubpassIndex = 0;
    _multiviewPassIndex = 0;
    _canUseLayeredRendering = false;

    _mtlCmdBuffer = mtlCmdBuff;        // not retained

	_cmdBuffer->setMetalObjectLabel(_mtlCmdBuffer, _cmdBuffer->_debugName);
}

// Multithread autorelease prefill style uses a dedicated autorelease pool when encoding each command.
void MVKCommandEncoder::encodeCommands(MVKCommand* command) {
	if (_prefillStyle == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_IMMEDIATE_ENCODING) {
		@autoreleasepool {
			encodeCommandsImpl(command);
		}
	} else {
		encodeCommandsImpl(command);
	}
}


void MVKCommandEncoder::encodeCommandsImpl(MVKCommand* command) {
    while(command) {
        // once an encode-time temporary-buffer allocation has been refused inside a render
        // pass, skip the rest of that pass. Everything the skipped commands would encode reads a
        // shared emergency region holding another command's bytes, and the submission is already
        // latched VK_ERROR_OUT_OF_DEVICE_MEMORY — so this is declining to execute work whose
        // inputs are known garbage, not hiding an error. The three structural kinds still encode:
        // skipping those would leave the pass instance open and the skip would never end.
        // ⚠ SCOPE, STATED RATHER THAN IMPLIED: this is the primary-CB loop only —
        // encodeSecondary() has its own — and the latch arms only inside a render pass, so
        // dispatches, transfers and ray-tracing launches outside one still encode. The
        // submission is reported failed either way. Registered residue.
        // ⚠ Vulkan does not settle this: validusage.json contains VK_ERROR_OUT_OF_DEVICE_MEMORY
        // zero times, so the registry says the code is PERMITTED (vk.xml errorcodes) and says
        // nothing about what work an implementation may decline after an internal failure.
        // Skipping is a judgement.
        if (shouldSkipOOMPass() && !mvkIsSubpassStructuralKind(command->getKind())) {
            command = command->_next;
            continue;
        }
        // Bulk >64 CBs preserve forward FIFO pool order for the hardware stream prefetcher;
        // omit software __builtin_prefetch so x86_64 Rosetta 2 avoids per-command PREFETCHT0
        // translation overhead on short steady-state command-encoding loops.
        // (Immediate single-command release & <=64 CBs still recycle L1-hot nodes via LIFO.)
        uint32_t prevMVPassIdx = _multiviewPassIndex;
        _currentEncodeCmd = command;
        command->encode(this);
        _currentEncodeCmd = nullptr;
        if ((_oomSkipRestOfPass || _renderPassFailed) && _multiviewPassIndex <= prevMVPassIdx &&
            (command->getKind() == kMVKCommandKindEndRenderPass ||
             command->getKind() == kMVKCommandKindEndRendering)) {
            _oomSkipRestOfPass = false;		// the pass ended; later commands encode normally
            _renderPassFailed = false;
        }

        if(_multiviewPassIndex > prevMVPassIdx) {
            // This means we're in a multiview render pass, and we moved on to the
            // next view group. Re-encode all commands in the subpass again for this group.
            
            command = _lastMultiviewPassCmd->_next;
        } else {
            command = command->_next;
        }
    }
}

void MVKCommandEncoder::endEncoding() {
	endCurrentMetalEncoding();
	finishQueries();
}

static inline uint32_t mvkSparseAliasBindPointIndex(VkPipelineBindPoint bindPoint) {
	switch (bindPoint) {
		case VK_PIPELINE_BIND_POINT_GRAPHICS:        return 0u;
		case VK_PIPELINE_BIND_POINT_COMPUTE:         return 1u;
		case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: return 2u;
		default:                                     return 0u;
	}
}

bool MVKCommandEncoder::hasSparseAliasedAttachment(bool conservative) {
	for (MVKImageView* attView : _attachments) {
		MVKImage* img = attView ? attView->getImage() : nullptr;
		if (img && (conservative ? img->isSparseAliased() : img->isActivelySparseAliased())) {
			return true;
		}
	}
	return false;
}

void MVKCommandEncoder::encodeSecondary(MVKCommandBuffer* secondaryCmdBuffer) {
	secondaryCmdBuffer->beginSecondaryEncoding(this);
	MVKCommand* cmd = secondaryCmdBuffer->_head;
	while (cmd) {
		cmd->encode(this);
		cmd = cmd->_next;
	}
}

static inline VkAttachmentStoreOp mvkMergeCoalescedStoreOp(VkAttachmentStoreOp prevStoreOp, VkAttachmentStoreOp nextStoreOp) {
	if (nextStoreOp == VK_ATTACHMENT_STORE_OP_STORE) { return VK_ATTACHMENT_STORE_OP_STORE; }
	if (nextStoreOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) { return VK_ATTACHMENT_STORE_OP_DONT_CARE; }
	return (prevStoreOp == VK_ATTACHMENT_STORE_OP_STORE) ? VK_ATTACHMENT_STORE_OP_STORE : prevStoreOp;
}

void MVKCommandEncoder::beginRendering(MVKCommand* rendCmd, const VkRenderingInfo* pRenderingInfo) {

	VkSubpassContents contents = (mvkIsAnyFlagEnabled(pRenderingInfo->flags, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)
								  ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS
								  : VK_SUBPASS_CONTENTS_INLINE);

	// Track both rendering and resolve attachments, alternating a rendering attachment, then its corresponding resolve attachment.
	uint32_t maxAttCnt = (pRenderingInfo->colorAttachmentCount + 2) * 2;
	MVKImageView* imageViews[maxAttCnt];
	VkClearValue clearValues[maxAttCnt];

	// Assemble the list of attachments and clear values. This must be done identically to how the dynamic renderpass assembles attachments.
	uint32_t attCnt = 0;
	MVKRenderingAttachmentIterator attIter(pRenderingInfo);
	attIter.iterate([&](const VkRenderingAttachmentInfo* pAttInfo, VkImageAspectFlagBits aspect, MVKImageView* imgView, bool isResolveAttachment)->void {
		imageViews[attCnt] = imgView;
		clearValues[attCnt] = pAttInfo->clearValue;
		attCnt++;
	});

	// If we're resuming a suspended renderpass, continue to use the existing renderpass
	// (with updated rendering flags) and framebuffer. Otherwise, create new transient
	// renderpass and framebuffer objects from the pRenderingInfo, and retain them until
	// the renderpass is completely finished, which may span multiple command encoders.
	MVKRenderPass* mvkRP;
	MVKFramebuffer* mvkFB;
	bool isResumingSuspended = (mvkIsAnyFlagEnabled(_pEncodingContext->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT) &&
								mvkIsAnyFlagEnabled(pRenderingInfo->flags, VK_RENDERING_RESUMING_BIT));
	if (isResumingSuspended) {
		mvkRP = _pEncodingContext->getRenderPass();
		mvkRP->setRenderingFlags(pRenderingInfo->flags);
		mvkFB = _pEncodingContext->getFramebuffer();
	} else {
		auto* mvkDev = getDevice();
		mvkRP = mvkDev->createRenderPass(pRenderingInfo, nullptr);
		mvkFB = mvkDev->createFramebuffer(pRenderingInfo, nullptr);
	}
	beginRenderpass(rendCmd, contents, mvkRP, mvkFB,
					pRenderingInfo->renderArea,
					MVKArrayRef(clearValues, attCnt),
					MVKArrayRef(imageViews, attCnt),
					kMVKCommandUseBeginRendering);

	// If we've just created new transient objects, once retained by this encoder,
	// mark the objects as transient by releasing them from their initial creation
	// retain, so they will be destroyed when released at the end of the renderpass,
	// which may span multiple command encoders.
	if ( !isResumingSuspended ) {
		mvkRP->release();
		mvkFB->release();
	}
}

bool MVKCommandEncoder::isDynamicRendering() {
	MVKRenderSubpass* mvkRSP = getSubpass();
	return mvkRSP && mvkRSP->isDynamicRendering();
}

void MVKCommandEncoder::beginRenderpass(MVKCommand* passCmd,
										VkSubpassContents subpassContents,
										MVKRenderPass* renderPass,
										MVKFramebuffer* framebuffer,
										const VkRect2D& renderArea,
										MVKArrayRef<VkClearValue> clearValues,
										MVKArrayRef<MVKImageView*> attachments,
										MVKCommandUse cmdUse) {
	_pEncodingContext->setRenderingContext(renderPass, framebuffer);
	_renderArea = renderArea;
	_isRenderingEntireAttachment = (mvkVkOffset2DsAreEqual(_renderArea.offset, {0,0}) &&
									mvkVkExtent2DsAreEqual(_renderArea.extent, getFramebufferExtent()));
	_clearValues.assign(clearValues.begin(), clearValues.end());
	_attachments.assign(attachments.begin(), attachments.end());

	setSubpass(passCmd, subpassContents, 0, cmdUse);
}

void MVKCommandEncoder::beginNextSubpass(MVKCommand* subpassCmd, VkSubpassContents contents) {
	if (hasMoreMultiviewPasses() && !shouldSkipOOMPass()) {
		beginNextMultiviewPass();
	} else {
		setSubpass(subpassCmd, contents, _renderSubpassIndex + 1, kMVKCommandUseNextSubpass);
	}
}

// Sets the current render subpass to the subpass with the specified index.
// End current Metal renderpass before updating subpass index.
void MVKCommandEncoder::setSubpass(MVKCommand* subpassCmd,
								   VkSubpassContents subpassContents,
								   uint32_t subpassIndex,
								   MVKCommandUse cmdUse) {
	encodeStoreActions();
	endMetalRenderEncoding();

	MVKRenderPass* renderPass = _pEncodingContext->getRenderPass();
	if (renderPass) { renderPass->encodeSubpassDependencyBarriers(this, subpassIndex); }

	_lastMultiviewPassCmd = subpassCmd;
	_subpassContents = subpassContents;
	_renderSubpassIndex = subpassIndex;
	_multiviewPassIndex = 0;

	auto& mtlFeats = getMetalFeatures();
	_canUseLayeredRendering = mtlFeats.layeredRendering && (mtlFeats.multisampleLayeredRendering || getSubpass()->getSampleCount() == VK_SAMPLE_COUNT_1_BIT);

	beginMetalRenderPass(cmdUse);
}

bool MVKCommandEncoder::hasMoreMultiviewPasses() { return _multiviewPassIndex + 1 < getSubpass()->getMultiviewMetalPassCount(); }

void MVKCommandEncoder::beginNextMultiviewPass() {
	encodeStoreActions();
	_multiviewPassIndex++;
	beginMetalRenderPass(kMVKCommandUseNextSubpass);
}

// Retain encoders when prefilling, because prefilling may span multiple autorelease pools.
template<typename T>
void MVKCommandEncoder::retainIfImmediatelyEncoding(T& mtlEnc) {
	if (_cmdBuffer->_immediateCmdEncoder) { [mtlEnc retain]; }
}

// End Metal encoder and release retained encoders when immediately encoding.
template<typename T>
void MVKCommandEncoder::endMetalEncoding(T& mtlEnc) {
	// Clear per-encoder DB IOSurface dedup unconditionally whenever dbState
	// exists (never gated on _dbBoundBindPointMask, which can drop to 0 on mid-pass DB->classic
	// switches), preventing Metal encoder pointer reuse (enc2 == enc1) from skipping useResource:.
	[mtlEnc endEncoding];
	if (_cmdBuffer->_immediateCmdEncoder) { [mtlEnc release]; }
	mtlEnc = nil;
}

static MVKBarrierStage commandUseToBarrierStage(MVKCommandUse use) {
	switch (use) {
	case kMVKCommandUseNone:                         return kMVKBarrierStageNone; /**< No use defined. */
	case kMVKCommandUseBeginCommandBuffer:           return kMVKBarrierStageNone; /**< vkBeginCommandBuffer (prefilled VkCommandBuffer). */
	case kMVKCommandUseQueueSubmit:                  return kMVKBarrierStageNone; /**< vkQueueSubmit. */
	case kMVKCommandUseAcquireNextImage:             return kMVKBarrierStageNone; /**< vkAcquireNextImageKHR. */
	case kMVKCommandUseQueuePresent:                 return kMVKBarrierStageNone; /**< vkQueuePresentKHR. */
	case kMVKCommandUseQueueWaitIdle:                return kMVKBarrierStageNone; /**< vkQueueWaitIdle. */
	case kMVKCommandUseDeviceWaitIdle:               return kMVKBarrierStageNone; /**< vkDeviceWaitIdle. */
	case kMVKCommandUseInvalidateMappedMemoryRanges: return kMVKBarrierStageNone; /**< vkInvalidateMappedMemoryRanges. */
	case kMVKCommandUseBeginRendering:               return kMVKBarrierStageNone; /**< vkCmdBeginRendering. */
	case kMVKCommandUseBeginRenderPass:              return kMVKBarrierStageNone; /**< vkCmdBeginRenderPass. */
	case kMVKCommandUseNextSubpass:                  return kMVKBarrierStageNone; /**< vkCmdNextSubpass. */
	case kMVKCommandUseRestartSubpass:               return kMVKBarrierStageNone; /**< Create a new Metal renderpass due to Metal requirements. */
	case kMVKCommandUsePipelineBarrier:              return kMVKBarrierStageNone; /**< vkCmdPipelineBarrier. */
	case kMVKCommandUseBlitImage:                    return kMVKBarrierStageCopy; /**< vkCmdBlitImage. */
	case kMVKCommandUseCopyImage:                    return kMVKBarrierStageCopy; /**< vkCmdCopyImage. */
	case kMVKCommandUseResolveImage:                 return kMVKBarrierStageCopy; /**< vkCmdResolveImage - resolve stage. */
    case kMVKCommandUseResolveSubpassAttachment:     return kMVKBarrierStageFragment; /**< Resolve subpass attachment. */
	case kMVKCommandUseResolveExpandImage:           return kMVKBarrierStageCopy; /**< vkCmdResolveImage - expand stage. */
	case kMVKCommandUseResolveCopyImage:             return kMVKBarrierStageCopy; /**< vkCmdResolveImage - copy stage. */
	case kMVKCommandUseCopyImageToMemory:            return kMVKBarrierStageCopy; /**< vkCopyImageToMemory host sync. */
	case kMVKCommandUseCopyBuffer:                   return kMVKBarrierStageCopy; /**< vkCmdCopyBuffer. */
	case kMVKCommandUseCopyBufferToImage:            return kMVKBarrierStageCopy; /**< vkCmdCopyBufferToImage. */
	case kMVKCommandUseCopyImageToBuffer:            return kMVKBarrierStageCopy; /**< vkCmdCopyImageToBuffer. */
	case kMVKCommandUseFillBuffer:                   return kMVKBarrierStageCopy; /**< vkCmdFillBuffer. */
	case kMVKCommandUseUpdateBuffer:                 return kMVKBarrierStageCopy; /**< vkCmdUpdateBuffer. */
	case kMVKCommandUseClearAttachments:             return kMVKBarrierStageNone; /**< vkCmdClearAttachments. */
	case kMVKCommandUseClearColorImage:              return kMVKBarrierStageCopy; /**< vkCmdClearColorImage. */
	case kMVKCommandUseClearDepthStencilImage:       return kMVKBarrierStageCopy; /**< vkCmdClearDepthStencilImage. */
	case kMVKCommandUseResetQueryPool:               return kMVKBarrierStageCopy; /**< vkCmdResetQueryPool. */
	case kMVKCommandUseDispatch:                     return kMVKBarrierStageCompute; /**< vkCmdDispatch. */
	case kMVKCommandUseTessellationVertexTessCtl:    return kMVKBarrierStageVertex; /**< vkCmdDraw* - vertex and tessellation control stages. */
	case kMVKCommandUseDrawIndirectConvertBuffers:   return kMVKBarrierStageVertex; /**< vkCmdDrawIndirect* convert indirect buffers. */
	case kMVKCommandUseCopyQueryPoolResults:         return kMVKBarrierStageCopy; /**< vkCmdCopyQueryPoolResults. */
	case kMVKCommandUseAccumOcclusionQuery:          return kMVKBarrierStageNone; /**< Any command terminating a Metal render pass with active visibility buffer. */
	case kMVKCommandConvertUint8Indices:             return kMVKBarrierStageCopy; /**< Converting a Uint8 index buffer to Uint16. */
	case kMVKCommandUseRecordGPUCounterSample:       return kMVKBarrierStageNone; /**< Any command triggering the recording of a GPU counter sample. */
	}
}

static bool mvkOccupancyObsArmed() {
	static const bool armed = [] {
		const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
		return path && *path;
	}();
	return armed;
}



void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages beforeStages) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		auto fence = _device->getFence((MVKBarrierStage)i, fenceIndex);
		[mtlEncoder waitForFence:fence beforeStages:beforeStages];
	}
}

void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		auto fence = _device->getFence((MVKBarrierStage)i, fenceIndex);
		[mtlEncoder waitForFence:fence];
	}
}

void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		auto fence = _device->getFence((MVKBarrierStage)i, fenceIndex);
		[mtlEncoder waitForFence:fence];
	}
}

void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages afterStages) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	auto fence = getBarrierStageFence(stage);
	[mtlEncoder updateFence:fence afterStages:afterStages];
}

void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	auto fence = getBarrierStageFence(stage);
	[mtlEncoder updateFence:fence];
}

void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder) {
	if (!isUsingMetalArgumentBuffers() || !getDevice()->hasResidencySet()) return;
	auto fence = getBarrierStageFence(stage);
	[mtlEncoder updateFence:fence];
}

id<MTLFence> MVKCommandEncoder::getBarrierStageFence(MVKBarrierStage stage) {
	auto &fenceSlots = _pEncodingContext->fenceSlots;
	if (mvkAreAllFlagsEnabled(fenceSlots.updateDirtyBits, 1 << stage)) {
		mvkDisableFlags(fenceSlots.updateDirtyBits, 1 << stage);

		fenceSlots.update[stage] = (fenceSlots.update[stage] + 1) % kMVKBarrierFenceCount;
		if (fenceSlots.update[stage] == 0) fenceSlots.update[stage] = 1;
	}

	return _device->getFence(stage, fenceSlots.update[stage]);
}

void MVKCommandEncoder::setBarrier(uint64_t sourceStageMask, uint64_t destStageMask) {
	auto &fenceSlots = _pEncodingContext->fenceSlots;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
	   if (!mvkIsAnyFlagEnabled(sourceStageMask, 1ull << i)) continue;

		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if (!mvkIsAnyFlagEnabled(destStageMask, 1ull << j)) continue;

			fenceSlots.wait[j][i] = fenceSlots.update[i];
		}

		fenceSlots.wait[i][i] = fenceSlots.update[i];
		mvkEnableFlags(fenceSlots.updateDirtyBits, 1 << i);
	}
}

// Lightweight non-TEST observation flag logging consolidated barrier stage masks and scope emission.
static bool mvkBarConsObsScope() {
	static const bool on = mvkTestKnobOn(getenv("MVK_BARCONS_OBS_SCOPE"));
	return on;
}

void MVKCommandEncoder::endRawRenderPassBarriers(id<MTLRenderCommandEncoder> mtlRendEnc, MTLRenderPassDescriptor* mtlRPDesc, MVKBarrierStage stage) {
	if (mtlRPDesc) {
		for (NSUInteger i = 0; i < 4; ++i) {
			auto* sb = mtlRPDesc.sampleBufferAttachments[i];
			sb.sampleBuffer = nil;
			sb.startOfVertexSampleIndex = MTLCounterDontSample;
			sb.endOfVertexSampleIndex = MTLCounterDontSample;
		}
	}
	if (!mtlRendEnc || false) { return; }
	if (_cmdBuffer->_hasStageCounterTimestampCommand && false) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[mtlRendEnc updateFence: f afterStages: MTLRenderStageFragment];
			_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
		} else {
			_stageCountersSignaler = kMVKStageCountersSignalerNone;
		}
	}
	if (id<MTLFence> serialFence = _device->getEncoderSerialFence()) {
		[mtlRendEnc updateFence:serialFence afterStages:MTLRenderStageFragment];
	}
	barrierUpdate(stage, mtlRendEnc, MTLRenderStageFragment);
}


void MVKCommandEncoder::encodeBarrierWaits(MVKCommandUse use) {
	if (_mtlRenderEncoder) {
		[_mtlRenderEncoder insertDebugSignpost:@"Encoding waits"];
		barrierWait(kMVKBarrierStageVertex, _mtlRenderEncoder, MTLRenderStageVertex);
		barrierWait(kMVKBarrierStageFragment, _mtlRenderEncoder, MTLRenderStageFragment);
	}
	if (_mtlComputeEncoder) {
		auto stage = commandUseToBarrierStage(use);
		if (stage != kMVKBarrierStageNone) {
			barrierWait(stage, _mtlComputeEncoder);
		}
	}
	if (_mtlBlitEncoder) {
		auto stage = commandUseToBarrierStage(use);
		if (stage != kMVKBarrierStageNone) {
			barrierWait(stage, _mtlBlitEncoder);
		}
	}
}

void MVKCommandEncoder::encodeBarrierUpdates() {
	if (_mtlRenderEncoder) {
		barrierUpdate(kMVKBarrierStageVertex, _mtlRenderEncoder, MTLRenderStageVertex);
		barrierUpdate(kMVKBarrierStageFragment, _mtlRenderEncoder, MTLRenderStageFragment);
	}

	if (_mtlComputeEncoder) {
		MVKBarrierStage stage = commandUseToBarrierStage(_mtlComputeEncoderUse);
		if (stage != kMVKBarrierStageNone) {
			barrierUpdate(stage, _mtlComputeEncoder);
		}
	}

	if (_mtlBlitEncoder) {
		MVKBarrierStage stage = commandUseToBarrierStage(_mtlBlitEncoderUse);
		if (stage != kMVKBarrierStageNone) {
			barrierUpdate(stage, _mtlBlitEncoder);
		}
	}
}


// Creates _mtlRenderEncoder and marks cached render state as dirty so it will be set into the _mtlRenderEncoder.
void MVKCommandEncoder::beginMetalRenderPass(MVKCommandUse cmdUse) {

    endCurrentMetalEncoding();

	bool isRestart = cmdUse == kMVKCommandUseRestartSubpass;
    MTLRenderPassDescriptor* mtlRPDesc = [MTLRenderPassDescriptor renderPassDescriptor];
	getSubpass()->populateMTLRenderPassDescriptor(mtlRPDesc,
												  _multiviewPassIndex,
												  _pEncodingContext->getFramebuffer(),
												  _attachments.contents(),
												  _clearValues.contents(),
												  _isRenderingEntireAttachment,
												  isRestart);
	if (_cmdBuffer->_needsVisibilityResultMTLBuffer) {
		if (!_pEncodingContext->visibilityResultBuffer.buffer()) {
			_pEncodingContext->visibilityResultBuffer = _device->getVisibilityBuffer();
		}
		// Track the starting visibility offset for this Metal render pass so wrap detection compares
		// against the correct baseline even when the buffer was already partially consumed.
		_pEncodingContext->firstVisibilityResultOffsetInRenderPass = _pEncodingContext->visibilityResultBuffer.offset();
		mtlRPDesc.visibilityResultBuffer = _pEncodingContext->visibilityResultBuffer.buffer();
	}

	// Metal uses MTLRenderPassDescriptor properties renderTargetWidth, renderTargetHeight,
	// and renderTargetArrayLength to preallocate tile memory storage on machines using tiled
	// rendering. This memory preallocation is not necessary if we are not rendering to
	// attachments, and some apps actively define extremely oversized framebuffers when they
	// know they are not rendering to actual attachments, making this internal tile memory
	// allocation even more wasteful, occasionally to the point of triggering OOM crashes.
	// On the other hand, if the framebuffer has no attachments and has zero extent,
	// we just set the render target extent to cover the render area.
	VkExtent2D fbExtent = getFramebufferExtent();
	VkExtent2D raFullExtent = { _renderArea.offset.x + _renderArea.extent.width, _renderArea.offset.y + _renderArea.extent.height };
    mtlRPDesc.renderTargetWidth = max(min(raFullExtent.width, (fbExtent.width ? fbExtent.width : raFullExtent.width)), 1u);
    mtlRPDesc.renderTargetHeight = max(min(raFullExtent.height, (fbExtent.height ? fbExtent.height : raFullExtent.height)), 1u);
    if (_canUseLayeredRendering) {
        uint32_t renderTargetArrayLength;
        bool found3D = false, found2D = false;
        for (uint32_t i = 0; i < 8; i++) {
            id<MTLTexture> mtlTex = mtlRPDesc.colorAttachments[i].texture;
            if (mtlTex == nil) { continue; }
            switch (mtlTex.textureType) {
                case MTLTextureType3D:
                    found3D = true;
                default:
                    found2D = true;
            }
        }

        if (getSubpass()->isMultiview()) {
            // In the case of a multiview pass, the framebuffer layer count will be one.
            // We need to use the view count for this multiview pass.
			renderTargetArrayLength = getSubpass()->getViewCountInMetalPass(_multiviewPassIndex);
        } else {
			renderTargetArrayLength = getFramebufferLayerCount();
        }
        // Metal does not allow layered render passes where some RTs are 3D and others are 2D.
        if (!(found3D && found2D) || renderTargetArrayLength > 1) {
            mtlRPDesc.renderTargetArrayLength = renderTargetArrayLength;
        }
    }

	// If programmable sample positions are supported, set them into the render pass descriptor.
	// If no custom sample positions are established, size will be zero,
	// and Metal will default to using default sample postions.
	if (getMetalFeatures().programmableSamplePositions) {
		auto sampPosns = _state.updateSamplePositions();
		[mtlRPDesc setSamplePositions: sampPosns.data() count: sampPosns.size()];
	}

    _mtlRenderEncoder = [_mtlCmdBuffer renderCommandEncoderWithDescriptor: mtlRPDesc];
	retainIfImmediatelyEncoding(_mtlRenderEncoder);
	_cmdBuffer->setMetalObjectLabel(_mtlRenderEncoder, getMTLRenderCommandEncoderName(cmdUse));
	getState().beginGraphicsEncoding(getSampleCount());

	encodeBarrierWaits(cmdUse);

	// We shouldn't clear the render area if we are restarting the Metal renderpass
	// separately from a Vulkan subpass, and we otherwise only need to clear render
	// area if we're not rendering to the entire attachment.
    if ( !isRestart && !_isRenderingEntireAttachment ) { clearRenderArea(cmdUse); }
}

void MVKCommandEncoder::restartMetalRenderPassIfNeeded() {
	if ( !_mtlRenderEncoder || _state.needsMetalRenderPassRestart() ) {
		encodeStoreActions(true);
		beginMetalRenderPass(kMVKCommandUseRestartSubpass);
	}
}

void MVKCommandEncoder::encodeStoreActions(bool storeOverride) {
	getSubpass()->encodeStoreActions(this,
									 _isRenderingEntireAttachment,
									 _attachments.contents(),
									 storeOverride);
}

MVKRenderSubpass* MVKCommandEncoder::getSubpass() {
	MVKRenderPass* mvkRP = _pEncodingContext->getRenderPass();
	return mvkRP ? mvkRP->getSubpass(_renderSubpassIndex) : nullptr;
}

// Returns a name for use as a MTLRenderCommandEncoder label
NSString* MVKCommandEncoder::getMTLRenderCommandEncoderName(MVKCommandUse cmdUse) {
	NSString* rpName;

	rpName = _pEncodingContext->getRenderPass()->getDebugName();
	if (rpName) { return rpName; }

	rpName = _cmdBuffer->getDebugName();
	if (rpName) { return rpName; }

	return mvkMTLRenderCommandEncoderLabel(cmdUse);
}

VkExtent2D MVKCommandEncoder::getFramebufferExtent() {
	auto* mvkFB = _pEncodingContext->getFramebuffer();
	return mvkFB ? mvkFB->getExtent2D() : VkExtent2D{0,0};
}

uint32_t MVKCommandEncoder::getFramebufferLayerCount() {
	auto* mvkFB = _pEncodingContext->getFramebuffer();
	return mvkFB ? mvkFB->getLayerCount() : 0;
}

void MVKCommandEncoder::bindPipeline(VkPipelineBindPoint pipelineBindPoint, MVKPipeline* pipeline) {
    switch (pipelineBindPoint) {
        case VK_PIPELINE_BIND_POINT_GRAPHICS:
            _state.bindGraphicsPipeline(static_cast<MVKGraphicsPipeline*>(pipeline));
            static_cast<MVKGraphicsPipeline*>(pipeline)->wasBound(this);
            break;

        case VK_PIPELINE_BIND_POINT_COMPUTE:
            _state.bindComputePipeline(static_cast<MVKComputePipeline*>(pipeline));
            break;

        default:
            break;
    }
}

void MVKCommandEncoder::signalEvent(MVKEvent* mvkEvent, bool status) {
	endCurrentMetalEncoding();
	mvkEvent->encodeSignal(_mtlCmdBuffer, status);
}

VkRect2D MVKCommandEncoder::clipToRenderArea(VkRect2D rect) {

	uint64_t raLeft   = (uint64_t)max(_renderArea.offset.x, 0);
	uint64_t raRight  = raLeft + (uint64_t)_renderArea.extent.width;
	uint64_t raBottom = (uint64_t)max(_renderArea.offset.y, 0);
	uint64_t raTop    = raBottom + (uint64_t)_renderArea.extent.height;
	if (raRight <= raLeft || raTop <= raBottom) {
		return { { 0, 0 }, { 0, 0 } };
	}

	uint64_t x = mvkClamp<uint64_t>((uint64_t)max(rect.offset.x, 0), raLeft, raRight - 1);
	uint64_t y = mvkClamp<uint64_t>((uint64_t)max(rect.offset.y, 0), raBottom, raTop - 1);
	rect.offset.x      = (int32_t)min<uint64_t>(x, INT32_MAX);
	rect.offset.y      = (int32_t)min<uint64_t>(y, INT32_MAX);
	rect.extent.width  = (uint32_t)min<uint64_t>((uint64_t)rect.extent.width, raRight - x);
	rect.extent.height = (uint32_t)min<uint64_t>((uint64_t)rect.extent.height, raTop - y);

	return rect;
}

MTLScissorRect MVKCommandEncoder::clipToRenderArea(MTLScissorRect scissor) {
	return mvkMTLScissorRectFromVkRect2D(clipToRenderArea(mvkVkRect2DFromMTLScissorRect(scissor)));
}

// Attachment locations are changing. Need to store attachments and begin another Metal renderpass.
void MVKCommandEncoder::updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs) {
	if (_mtlRenderEncoder && isDynamicRendering()) {
		auto atts = _pEncodingContext->getFramebuffer()->getAttachments();
		auto* mvkSP = getSubpass();
		if (mvkSP && mvkSP->isChangingColorAttachmentLocations(colorAttLocs, atts)) {
			encodeStoreActions(true);
			endMetalRenderEncoding();
			mvkSP->updateColorAttachmentLocations(colorAttLocs, atts);
		}
	}
}

// Input attachments are changing. Need to store attachments and begin another Metal renderpass.
void MVKCommandEncoder::updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
													 const uint32_t* pDepthInputAttachmentIndex,
													 const uint32_t* pStencilInputAttachmentIndex) {
	if (_mtlRenderEncoder && isDynamicRendering()) {
		auto* mvkSP = getSubpass();
		if (mvkSP && mvkSP->isChangingAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex)) {
			encodeStoreActions(true);
			endMetalRenderEncoding();
			mvkSP->updateAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex);
		}
	}
}

// Full-state-reissue chaos knob (corruption-family triage, closes the earlier
// state-restore audit from the runtime side): MVK_FORCE_FULL_STATE_REISSUE=<n> forces,
// at every n-th draw/dispatch finalize (n=1: every finalize), a full re-issue of encoder
// state instead of trusting the state mirror's dirty tracking:
//  - rasterization finalizes force a Metal render-pass restart through the same
//    kMVKCommandUseRestartSubpass path the driver already uses mid-pass (store +
//    load-restore + fresh encoder + mirror reset), after which prepareDraw() re-binds
//    pipeline, resources, and render state from scratch. A mid-encoder mirror reset
//    WITHOUT the restart would be wrong, not chaotic: bindStateData and friends
//    value-compare against the mirror, and a memset mirror claims Metal-default values
//    the live encoder does not hold, so any state whose desired value equals the default
//    would be skipped while the encoder holds something else — the knob would inject the
//    very wrong-state class it exists to hunt.
//  - compute finalizes (tess vertex/tess-ctl stages, plain dispatches) reset the compute
//    mirror + shared state in place, which IS safe on a live encoder: the nil pipeline
//    and cleared _exists bits force unconditional re-issue of everything the dispatch
//    uses, and MVKMetalSharedCommandEncoderState::reset() only clears the useResource
//    dedup — pending entries survive and drain onto the encoder as usual.
// Artifacts surviving n=1 exonerate the state-mirror/restore machinery at runtime.
static uint32_t mvkForceFullStateReissueEvery() {
	static const uint32_t every = [] {
		const char* s = getenv("MVK_FORCE_FULL_STATE_REISSUE");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	return every;
}

void MVKCommandEncoder::finalizeDrawState(MVKGraphicsStage stage) {
    if (stage == kMVKGraphicsStageVertex) {
        // Must happen before switching encoders.
        encodeStoreActions(true);
    }
	if (stage == kMVKGraphicsStageRasterization) {
		prepareDraw();
		_occlusionQueryState.encode(_mtlRenderEncoder, this);
	} else {
		getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		prepareRenderDispatch(stage);
	}
}

// Clears the render area of the framebuffer attachments.
void MVKCommandEncoder::clearRenderArea(MVKCommandUse cmdUse) {

	MVKClearAttachments clearAtts;
	getSubpass()->populateClearAttachments(clearAtts, _clearValues.contents());

	uint32_t clearAttCnt = (uint32_t)clearAtts.size();

	if (clearAttCnt == 0) { return; }

	if (!getSubpass()->isMultiview()) {
		VkClearRect clearRect;
		clearRect.rect = _renderArea;
		clearRect.baseArrayLayer = 0;
		clearRect.layerCount = getFramebufferLayerCount();

		// Create and execute a temporary clear attachments command.
		// To be threadsafe...do NOT acquire and return the command from the pool.
		MVKCmdClearMultiAttachments<1> cmd;
		cmd.setContent(_cmdBuffer, clearAttCnt, clearAtts.data(), 1, &clearRect, cmdUse);
		cmd.encode(this);
	} else {
		// For multiview, it is possible that some attachments need different layers cleared.
		// In that case, we'll have to clear them individually. :/
		for (auto& clearAtt : clearAtts) {
			MVKSmallVector<VkClearRect, 1> clearRects;
			getSubpass()->populateMultiviewClearRects(clearRects, this, clearAtt.colorAttachment, clearAtt.aspectMask);
			// Create and execute a temporary clear attachments command.
			// To be threadsafe...do NOT acquire and return the command from the pool.
			if (clearRects.size() == 1) {
				MVKCmdClearSingleAttachment<1> cmd;
				cmd.setContent(_cmdBuffer, 1, &clearAtt, (uint32_t)clearRects.size(), clearRects.data(), cmdUse);
				cmd.encode(this);
			} else {
				MVKCmdClearSingleAttachment<4> cmd;
				cmd.setContent(_cmdBuffer, 1, &clearAtt, (uint32_t)clearRects.size(), clearRects.data(), cmdUse);
				cmd.encode(this);
			}
		}
	}
}

void MVKCommandEncoder::beginMetalComputeEncoding(MVKCommandUse cmdUse) {
	getState().beginComputeEncoding();
}

void MVKCommandEncoder::finalizeDispatchState() {
	getMTLComputeEncoder(kMVKCommandUseDispatch);
	prepareComputeDispatch();
}

void MVKCommandEncoder::endRendering() {
	endRenderpass();
}

void MVKCommandEncoder::endRenderpass() {
	if (hasMoreMultiviewPasses()) {
		beginNextMultiviewPass();
		return;
	}

	encodeStoreActions();
	endMetalRenderEncoding();
	MVKRenderPass *renderPass = _pEncodingContext->getRenderPass();
	if (renderPass) { renderPass->encodeSubpassDependencyBarriers(this, VK_SUBPASS_EXTERNAL); }
	if ( !mvkIsAnyFlagEnabled(_pEncodingContext->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT) ) {
		_pEncodingContext->setRenderingContext(nullptr, nullptr);
	}
	_attachments.clear();
	_renderSubpassIndex = 0;
}

void MVKCommandEncoder::endMetalRenderEncoding() {
    if (_mtlRenderEncoder == nil) { return; }

	if (_cmdBuffer->_hasStageCounterTimestampCommand) { [_mtlRenderEncoder updateFence: getStageCountersMTLFence() afterStages: MTLRenderStageFragment]; }
	encodeBarrierUpdates();
	endMetalEncoding(_mtlRenderEncoder);

	getSubpass()->resolveUnresolvableAttachments(this, _attachments.contents());
	endCurrentMetalEncoding();

    _occlusionQueryState.endMetalRenderPass(this);
}

void MVKCommandEncoder::endCurrentMetalEncoding() {
	endMetalRenderEncoding();
	encodeBarrierUpdates();

	if (_mtlComputeEncoder && _cmdBuffer->_hasStageCounterTimestampCommand) { [_mtlComputeEncoder updateFence: getStageCountersMTLFence()]; }
	endMetalEncoding(_mtlComputeEncoder);
	_mtlComputeEncoderUse = kMVKCommandUseNone;

	if (_mtlBlitEncoder && _cmdBuffer->_hasStageCounterTimestampCommand) { [_mtlBlitEncoder updateFence: getStageCountersMTLFence()]; }
	endMetalEncoding(_mtlBlitEncoder);
    _mtlBlitEncoderUse = kMVKCommandUseNone;

	encodeTimestampStageCounterSamples();
}

static MTLDispatchType getDispatchType(MVKCommandUse use) {
	switch (use) {
		case kMVKCommandUseAccumOcclusionQuery:
			return MTLDispatchTypeConcurrent;
		default:
			return MTLDispatchTypeSerial;
	}
}

static bool wantsSeparateComputeEncoder(MVKCommandUse use) {
	switch (use) {
		case kMVKCommandUseAccumOcclusionQuery:
			return true;
		default:
			return false;
	}
}

static bool shouldStartNewEncoder(MVKCommandUse prev, MVKCommandUse next) {
	if (prev == next)
		return false;
	if (getDispatchType(prev) != getDispatchType(next))
		return true;
	return wantsSeparateComputeEncoder(prev) || wantsSeparateComputeEncoder(next);
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::getMTLComputeEncoder(MVKCommandUse cmdUse) {
	bool needWaits = false;
	if (!_mtlComputeEncoder || shouldStartNewEncoder(_mtlComputeEncoderUse, cmdUse)) {
		needWaits = true;
		endCurrentMetalEncoding();
		_mtlComputeEncoder = [_mtlCmdBuffer computeCommandEncoderWithDispatchType:getDispatchType(cmdUse)];
		retainIfImmediatelyEncoding(_mtlComputeEncoder);
		beginMetalComputeEncoding(cmdUse);
	}
	if (_mtlComputeEncoderUse != cmdUse) {
		needWaits = true;
		_mtlComputeEncoderUse = cmdUse;
		_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(cmdUse));
	}
	if (needWaits) {
		encodeBarrierWaits(cmdUse);
	}
	return _mtlComputeEncoder;
}

id<MTLBlitCommandEncoder> MVKCommandEncoder::getMTLBlitEncoder(MVKCommandUse cmdUse) {
	bool needWaits = false;
	if ( !_mtlBlitEncoder ) {
		needWaits = true;
		endCurrentMetalEncoding();
		_mtlBlitEncoder = [_mtlCmdBuffer blitCommandEncoder];
		retainIfImmediatelyEncoding(_mtlBlitEncoder);
	}
    if (_mtlBlitEncoderUse != cmdUse) {
		needWaits = true;
        _mtlBlitEncoderUse = cmdUse;
		_cmdBuffer->setMetalObjectLabel(_mtlBlitEncoder, mvkMTLBlitCommandEncoderLabel(cmdUse));
    }
	if (needWaits) {
		encodeBarrierWaits(cmdUse);
	}
	return _mtlBlitEncoder;
}

id<MTLCommandEncoder> MVKCommandEncoder::getMTLEncoder(){
	if (_mtlRenderEncoder) { return _mtlRenderEncoder; }
	if (_mtlComputeEncoder) { return _mtlComputeEncoder; }
	if (_mtlBlitEncoder) { return _mtlBlitEncoder; }
  if (_mtlAccelerationStructureEncoder) { return _mtlAccelerationStructureEncoder; }
	return nil;
}

void MVKCommandEncoder::setVertexBytes(id<MTLRenderCommandEncoder> mtlEncoder,
                                       const void* bytes,
                                       NSUInteger length,
                                       uint32_t mtlBuffIndex) {
	if (!mtlEncoder) { return; }
	auto& mtlFeats = getMetalFeatures();
	if (mtlFeats.dynamicMTLBufferSize && length <= mtlFeats.dynamicMTLBufferSize) {
		getMtlGraphics().bindVertexBytes(mtlEncoder, bytes, length, mtlBuffIndex);
	} else {
		const MVKMTLBufferAllocation* mtlBuffAlloc = copyToTempMTLBufferAllocation(bytes, length);
		getMtlGraphics().bindVertexBuffer(mtlEncoder, mtlBuffAlloc->_mtlBuffer, mtlBuffAlloc->_offset, mtlBuffIndex);
	}
}

void MVKCommandEncoder::setFragmentBytes(id<MTLRenderCommandEncoder> mtlEncoder,
                                         const void* bytes,
                                         NSUInteger length,
                                         uint32_t mtlBuffIndex) {
	if (!mtlEncoder) { return; }
	auto& mtlFeats = getMetalFeatures();
	if (mtlFeats.dynamicMTLBufferSize && length <= mtlFeats.dynamicMTLBufferSize) {
		getMtlGraphics().bindFragmentBytes(mtlEncoder, bytes, length, mtlBuffIndex);
	} else {
		const MVKMTLBufferAllocation* mtlBuffAlloc = copyToTempMTLBufferAllocation(bytes, length);
		getMtlGraphics().bindFragmentBuffer(mtlEncoder, mtlBuffAlloc->_mtlBuffer, mtlBuffAlloc->_offset, mtlBuffIndex);
	}
}

void MVKCommandEncoder::setComputeBytes(id<MTLComputeCommandEncoder> mtlEncoder,
                                        const void* bytes,
                                        NSUInteger length,
                                        uint32_t mtlBuffIndex) {
	if (!mtlEncoder) { return; }
	auto& mtlFeats = getMetalFeatures();
	if (mtlFeats.dynamicMTLBufferSize && length <= mtlFeats.dynamicMTLBufferSize) {
		getMtlCompute().bindBytes(mtlEncoder, bytes, length, mtlBuffIndex);
	} else {
		const MVKMTLBufferAllocation* mtlBuffAlloc = copyToTempMTLBufferAllocation(bytes, length);
		getMtlCompute().bindBuffer(mtlEncoder, mtlBuffAlloc->_mtlBuffer, mtlBuffAlloc->_offset, mtlBuffIndex);
	}
}

#pragma mark -
#pragma mark Temp-allocation size tracking (MVK_TEMPALLOC_OBS_FILE)

// Why this exists: the emergency region is served only when the request fits it —
// MVKMTLBufferAllocation.mm, `if (_emergencyAlloc && length <= _emergencyRegionLength)` — and
// `_emergencyRegionLength = std::max<NSUInteger>(kMVKEmergencyRegionLength, getMetalFeatures().mtlBufferAlignment)`.
// Requests ABOVE it still get nullptr and still fault at their unguarded consumer. That residue is
// registered as , and its size cannot be derived statically: MVKCmdDraw.mm's vertex-output
// request alone is `vertexCount * 4 * maxVertexOutputComponents` = 496 B per vertex (124
// components, MVKDevice.mm), i.e. past 64 KiB at 133 vertices. This instrument measures it.
//
// Note: this diagnostic knob intentionally omits "TEST" because it is a profiling
// knob to be /^MVK_[A-Z0-9_]*TEST[A-Z0-9_]*$/ AND harvests candidates by that same shape, so a
// non-TEST diagnostic knob is distinct from fault-injection knobs; production config
// rejects any *TEST* knob in production, so a TEST-shaped instrument could never be
// used in production workloads. Hence two
// knobs: this one (same family as MVK_COUNT_OBS_FILE / MVK_DEPTHBOUNDS_OBS_FILE / MVK_ARG_OBS_FILE,
// none of which is registry-eligible either) and the TEST-shaped blinding knob below, which IS
// registered and IS refused in production — correct for a fault-injection knob.
static const char* mvkTempAllocObsPath() {
	static const char* path = [] {
		const char* s = getenv("MVK_TEMPALLOC_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return path;
}

static bool mvkTempAllocObsIsOn() { return mvkTempAllocObsPath() != nullptr; }

// Diagnostic toggle. When armed, the recorder discards the caller's (file, line) and files every request
// under this file's own name, collapsing all ~108 requester sites onto ONE SOURCE FILE. That is
// exactly the defect the gate's positive arm excludes, so the gate must go red under it; without
// this knob the gate cannot tell per-site attribution from one global counter.
// Note: not a single line per allocation; each site is emitted once
// relied on. `alloc` is computed BELOW this rewrite from the real isPrivate/isDedicated flags and
// is part of the row key, so a blinded run still produces one row per ALLOCATOR CLASS — two in the
// regression fixture. The reader's arm counts distinct FILES for exactly this reason.
// Note: use the shared boolean environment-variable predicate for every
// *TEST* knob, because the old hand-written truthiness form armed knobs on the string "false"), and
// the getenv("MVK_...") literal must stay AT the call site — two gates harvest by that exact shape.
static bool mvkTempAllocObsNoSiteAttrib() {
	return false;
}

namespace {
	// One row per (file, line, allocator). 256 is comfortably above the 108 distinct requester
	// sites derived from source (101 getTempMTLBuffer + 7 copyToTempMTLBufferAllocation), and the
	// overflow counter makes a wrong bound VISIBLE in the header line rather than silent.
	//
	// ⚠ LOCK-FREE ON PURPOSE, and the one race it admits is stated rather than hidden. Command
	// buffers may be recorded on several threads, so `note` is concurrent. A row is CLAIMED with a
	// fetch_add on `_tempAllocSiteNext`, its key is written, and only then is `ready` released;
	// readers take `ready` with acquire, so a half-written key can never be read. What remains
	// possible is that two threads miss the same key at the same instant and claim two rows for it.
	// Nothing is lost when that happens — the counters are per row and the readout
	// MERGES rows by (file, line, alloc) for exactly this
	// reason. A mutex here would buy only cosmetic row uniqueness, at the price of a lock in the
	// draw path; a spin-to-publish would buy ordering at the price of a livelock if a claimer is
	// descheduled between claim and publish.
	struct MVKTempAllocSite {
		const char* file;					// __builtin_FILE() -> a string literal; never freed
		int line;
		uint8_t alloc;						// 0 shared, 1 private, 2 dedicated
		std::atomic<uint8_t> ready;			// release-published once file/line/alloc are written
		std::atomic<uint64_t> n, sum, maxLen, over, served, emerg, refused;
		std::atomic<uint64_t> bucket[41];	// ceil-log2 exponent 0..40 (1 B .. 1 TiB); above clamps
	};
	static const uint32_t kMVKTempAllocSiteMax = 256;
	static MVKTempAllocSite _tempAllocSites[kMVKTempAllocSiteMax];
	static std::atomic<uint32_t> _tempAllocSiteNext{0};
	static std::atomic<uint64_t> _tempAllocOverflow{0};
}

// outcome: 0 = a real pooled allocation, 1 = the emergency region, 2 = refused (nullptr).
static void mvkTempAllocObsNote(const char* file, int line, NSUInteger length,
								bool isPrivate, bool isDedicated, int outcome,
								NSUInteger regionLength) {
	if ( !mvkTempAllocObsPath() ) { return; }
	if (mvkTempAllocObsNoSiteAttrib()) { file = __FILE__; line = __LINE__; }
	uint8_t alloc = isDedicated ? 2 : (isPrivate ? 1 : 0);

	uint32_t claimed = _tempAllocSiteNext.load(std::memory_order_acquire);
	if (claimed > kMVKTempAllocSiteMax) { claimed = kMVKTempAllocSiteMax; }
	uint32_t idx = kMVKTempAllocSiteMax;
	for (uint32_t i = 0; i < claimed; i++) {
		if ( !_tempAllocSites[i].ready.load(std::memory_order_acquire) ) { continue; }
		if (_tempAllocSites[i].line == line && _tempAllocSites[i].alloc == alloc &&
			_tempAllocSites[i].file == file) { idx = i; break; }		// literals: pointer compare
	}
	if (idx == kMVKTempAllocSiteMax) {
		// Second pass by CONTENT before claiming a row. Identical string literals are merged
		// within a translation unit, so the pointer compare above hits on every real call; this
		// only runs on a genuine miss, and it stops a file that somehow yields two literals from
		// occupying two rows.
		for (uint32_t i = 0; i < claimed; i++) {
			if ( !_tempAllocSites[i].ready.load(std::memory_order_acquire) ) { continue; }
			if (_tempAllocSites[i].line == line && _tempAllocSites[i].alloc == alloc &&
				strcmp(_tempAllocSites[i].file, file) == 0) { idx = i; break; }
		}
	}
	if (idx == kMVKTempAllocSiteMax) {
		uint32_t claim = _tempAllocSiteNext.fetch_add(1, std::memory_order_acq_rel);
		if (claim >= kMVKTempAllocSiteMax) {
			_tempAllocOverflow.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		_tempAllocSites[claim].file = file;
		_tempAllocSites[claim].line = line;
		_tempAllocSites[claim].alloc = alloc;
		_tempAllocSites[claim].ready.store(1, std::memory_order_release);
		idx = claim;
	}

	MVKTempAllocSite& site = _tempAllocSites[idx];
	site.n.fetch_add(1, std::memory_order_relaxed);
	site.sum.fetch_add((uint64_t)length, std::memory_order_relaxed);
	uint64_t prevMax = site.maxLen.load(std::memory_order_relaxed);
	while (length > prevMax && !site.maxLen.compare_exchange_weak(prevMax, (uint64_t)length,
																 std::memory_order_relaxed)) {}

	// ⚠ regionLength, NOT kMVKEmergencyRegionLength. The two coincide only while mtlBufferAlignment
	// stays below 64 KiB (it is 256 on Mac1, MVKDevice.mm `_metalFeatures.mtlBufferAlignment = 256;`);
	// the allocator's ctor uses max(constant, alignment), and this instrument must record the
	// predicate the SERVE actually uses, not a constant that happens to match today.
	// ⚠ acquireMTLBufferRegion raises `length` to mtlBufferAlignment before its own comparison, but
	// that clamp only RAISES SMALL requests and 256 B is four orders below the region, so it cannot
	// change the verdict for any length in the interesting range.
	if ((uint64_t)length > (uint64_t)regionLength) { site.over.fetch_add(1, std::memory_order_relaxed); }
	switch (outcome) {
		case 0:  site.served.fetch_add(1, std::memory_order_relaxed);  break;
		case 1:  site.emerg.fetch_add(1, std::memory_order_relaxed);   break;
		default: site.refused.fetch_add(1, std::memory_order_relaxed); break;
	}

	// ceil-log2 bucket. b <= 16  <=>  length <= 65536  <=>  the 64 KiB region would serve it, which
	// is the entire decision expressed as one integer.
	uint64_t v = length ? (uint64_t)length : 1;
	uint32_t b = 0; while ((1ull << b) < v && b < 40) { b++; }
	site.bucket[b].fetch_add(1, std::memory_order_relaxed);
}

// Written from the SAME place flushDepthBoundsObservations() is called, for the reason that
// function's own comment gives: every line is already on disk, so a hard kill loses at most the
// final command buffer rather than the run.
// ⚠ APPENDS, and endEncoding() runs once per ENCODE SESSION, so a busy title writes thousands of
// blocks of ~108 lines. Repoint the filename per run — the same constraint as MVK_COUNT_OBS_FILE
// brief already records.
//
// THE ARMED-BUT-EMPTY CONTRACT : an ARMED process always leaves at least one TALLOC-HDR
// line. If nothing was ever claimed, exactly ONE `... sites=0` header is written, by the FIRST
// flush only (a process-wide latch — see the note at the `!claimed` test below), and no rows.
// So for a reader: no file / no header => the instrument never armed; `sites=0` => it armed and
// measured zero pooled temporaries. Those two states used to be the same silence.
//
// ⚠ THE WHOLE BLOCK GOES OUT IN ONE write(2) ON AN O_APPEND FD, AND THAT IS NOT STYLE.
// This used to be fopen(path,"a") + ~109 fprintf()s + fclose(). A block is 1 header + up to ~108
// rows ~= 19 KB, which is FIVE stdio flushes through a 4096 B buffer, and endEncoding() runs on
// the APP's recording thread — command buffers may be recorded on several threads at once, which
// is precisely the workload exists to size. MEASURED on a stand-in with the same
// fopen/fprintf/fclose shape and row width: corruption starts exactly when a block exceeds
// st_blksize (0 spliced headers at <=16 rows, 1 at 24, 6 at 32, 31 of 60 at 108 rows, plus 20
// orphan tails). A spliced header matches NEITHER reader's anchored pattern, so the
// "a later block supersedes" reset never fires and two blocks' CUMULATIVE counters get summed;
// mangled rows are simply skipped. Through this repo's own reader ONE missing byte moved
// requests 2900 -> 4400 and, worse, over% 0.99 -> 1.96 and p99 4 KiB -> 512 KiB — the exact
// POLICY READ input — at exit 0. The single write is atomic against other O_APPEND writers for a
// regular file; verified 108/256 rows x 2/4 threads, 0 splices, 0 short writes, reader == truth.
// ⚠ A SHORT WRITE IS AN ERROR AND IS NEVER RETRIED. A retry loop appends the remainder after
// whatever another thread wrote in between, which restores the exact hazard this removes.
// Gated per build by internal temporary-buffer allocation invariants.
void MVKCommandEncoder::flushTempAllocObservations() {
	const char* path = mvkTempAllocObsPath();
	if ( !path ) { return; }
	uint32_t claimed = _tempAllocSiteNext.load(std::memory_order_acquire);
	if (claimed > kMVKTempAllocSiteMax) { claimed = kMVKTempAllocSiteMax; }
	// ⚠ . AN ARMED RUN THAT ALLOCATES NOTHING MUST STILL PROVE IT WAS ARMED. This used to be
	// a bare `if ( !claimed ) { return; }`, which returned before the open() at the bottom and
	// left NO FILE AT ALL — indistinguishable from a mis-spelled environment variable, a dylib
	// without the instrument, or a process that never finished an encode. Hit in practice
	// the host-image-copy workload makes zero temp allocations, and the only way
	// to tell "the census found zero" from "the census never ran" was to read this source.
	// Same family as this repo's standing rule that a skip is not a pass: silence is not a
	// measurement. `sites=0` is.
	//
	// ⚠ LATCHED, AND THE LATCH IS THE DESIGN RATHER THAN TIDINESS. endEncoding() runs once per
	// ENCODE SESSION and this file APPENDS (see the block comment above), so simply DELETING the
	// early-out would append one `sites=0` header per
	// session: thousands of lines for a busy title, and a reader that resets on every header would
	// then be handed thousands of empty blocks. One header per PROCESS is the whole statement.
	//
	// ⚠ SAFE AGAINST THE READERS' "a later block supersedes" RESET — but the derivation is about
	// the WRITE, not about this LOAD, and the earlier version of this comment got that wrong (
	// review note). `_tempAllocSiteNext` only ever fetch_adds (see mvkTempAllocObsNote
	// above), so `claimed == 0` can occur ONLY before any allocation — that much is a fact about the
	// load at the top of this function. It is NOT yet a fact about the append: between that load and
	// the write(2) below this function calls getMetalFeatures(), builds a std::string and issues an
	// open(2), holding no lock, onto an O_APPEND fd, while `_tempAllocSiteNext` is a process-wide
	// static and endEncoding() runs on the application's recording threads — several at once, which
	// is the very workload exists to size. So a thread that wins the latch with claimed == 0 can
	// be preempted and append its `sites=0` header AFTER another thread has appended a populated
	// block for the same pid, and a reader that resets on a header would then discard a real census.
	// The re-check immediately before the open(2) below is what turns the load-time fact into a
	// write-time one; it narrows the window to the open()+write() pair, and the reader half is
	// closed independently (tests MERGES a sites=0 header into an
	// existing block for the same pid rather than replacing it). Verified by
	// Keep header emission single-shot.
	//
	// The `!path` early-out above STAYS: an unarmed process must still write nothing, which is what
	// the unarmed negative test asserts. Exercised by the temp-alloc probe mode
	// and its regression arm, which requires EXACTLY ONE header over THREE encode sessions — so
	// both halves (the header exists; it is written once) have fault-injection check.
	if ( !claimed ) {
		static std::atomic<bool> emptyHdrWritten{false};
		if (emptyHdrWritten.exchange(true, std::memory_order_relaxed)) { return; }
	}
	NSUInteger align = getMetalFeatures().mtlBufferAlignment;

	char ln[1024];
	std::string blk;
	blk.reserve((size_t)claimed * 224 + 128);
	// `sites=` stays the CLAIMED count, not the number of rows emitted: a row claimed but not yet
	// published is skipped below, so a CORRECT block has rows <= sites. A reader that demanded
	// equality could flake on the recorder's one admitted race.
	snprintf(ln, sizeof(ln), "TALLOC-HDR pid=%d region=%llu align=%llu overflow=%llu sites=%u\n",
			 (int)getpid(),
			 (unsigned long long)std::max<NSUInteger>(kMVKEmergencyRegionLength, align),
			 (unsigned long long)align,
			 (unsigned long long)_tempAllocOverflow.load(std::memory_order_relaxed),
			 (unsigned)claimed);
	blk += ln;
	for (uint32_t i = 0; i < claimed; i++) {
		MVKTempAllocSite& site = _tempAllocSites[i];
		if ( !site.ready.load(std::memory_order_acquire) ) { continue; }		// claimed, not yet published
		snprintf(ln, sizeof(ln), "TALLOC %s:%d a=%u n=%llu sum=%llu max=%llu over=%llu served=%llu emerg=%llu refused=%llu",
				 site.file, site.line, (unsigned)site.alloc,
				 (unsigned long long)site.n.load(std::memory_order_relaxed),
				 (unsigned long long)site.sum.load(std::memory_order_relaxed),
				 (unsigned long long)site.maxLen.load(std::memory_order_relaxed),
				 (unsigned long long)site.over.load(std::memory_order_relaxed),
				 (unsigned long long)site.served.load(std::memory_order_relaxed),
				 (unsigned long long)site.emerg.load(std::memory_order_relaxed),
				 (unsigned long long)site.refused.load(std::memory_order_relaxed));
		blk += ln;
		for (uint32_t b = 0; b <= 40; b++) {
			uint64_t c = site.bucket[b].load(std::memory_order_relaxed);
			if (c) {
				snprintf(ln, sizeof(ln), " b%u=%llu", b, (unsigned long long)c);
				blk += ln;
			}
		}
		blk += '\n';
	}

	// ⚠ . THE EMPTY-HEADER LATCH IS ORDERED AGAINST THE WRITE, NOT ONLY AGAINST THE LOAD. Re-read
	// the counter here, at the last point before the append, and drop the block if any allocation has
	// been recorded since the latch was won: a `sites=0` header appended AFTER a populated block for
	// the same pid is worse than the silence replaced, because it makes a false zero OVERWRITE a
	// real measurement in any reader that resets on a header. Dropping it loses nothing asserts —
	// `_tempAllocSiteNext != 0` means a real block is coming from some flush, so the run still proves
	// it was armed; invariant checks rely on this diagnostic emission line and its
	// position between the latch and the open(2); log readers merge records per process.
	if ( !claimed && _tempAllocSiteNext.load(std::memory_order_acquire) != 0 ) { return; }

	int obsFd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
	if (obsFd < 0) { return; }
	ssize_t wrote = write(obsFd, blk.data(), blk.size());
	close(obsFd);
	if (wrote != (ssize_t)blk.size()) {
		MVKLogError("MVK_TEMPALLOC_OBS_FILE: short write (%lld of %zu bytes) — this block is TRUNCATED "
					"and the log must not be read as a census. NOT retried: appending the remainder "
					"after another thread's block is the interleave this write exists to prevent.",
					(long long)wrote, blk.size());
	}
}

// Return the MTLBuffer allocation to the pool once the command buffer is done with it
const MVKMTLBufferAllocation* MVKCommandEncoder::getTempMTLBuffer(NSUInteger length, bool isPrivate, bool isDedicated) {
    MVKMTLBufferAllocation* mtlBuffAlloc = getCommandEncodingPool()->acquireMTLBufferAllocation(length, isPrivate, isDedicated);
    [_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) { mtlBuffAlloc->returnToPool(); }];
    return mtlBuffAlloc;
}

MVKCommandEncodingPool* MVKCommandEncoder::getCommandEncodingPool() {
	return _cmdBuffer->getCommandPool()->getCommandEncodingPool();
}

// Copies the specified bytes into a temporary allocation within a pooled MTLBuffer, and returns the MTLBuffer allocation.
const MVKMTLBufferAllocation* MVKCommandEncoder::copyToTempMTLBufferAllocation(const void* bytes, NSUInteger length, bool isDedicated) {
	const MVKMTLBufferAllocation* mtlBuffAlloc = getTempMTLBuffer(length, false, isDedicated);
    void* pBuffData = mtlBuffAlloc->getContents();
    memcpy(pBuffData, bytes, length);

    return mtlBuffAlloc;
}


#pragma mark Queries

// Only executes on immediate-mode GPUs. Encode a GPU counter sample command on whichever Metal
// encoder is currently in use, creating a temporary BLIT encoder if no encoder is currently active.
// We only encode the GPU sample if the platform allows encoding at the associated pipeline point.
void MVKCommandEncoder::encodeGPUCounterSample(MVKGPUCounterQueryPool* mvkQryPool, uint32_t sampleIndex, MVKCounterSamplingFlags samplingPoints){
	if (_mtlRenderEncoder) {
		if (mvkIsAnyFlagEnabled(samplingPoints, MVK_COUNTER_SAMPLING_AT_DRAW)) {
			[_mtlRenderEncoder sampleCountersInBuffer: mvkQryPool->getMTLCounterBuffer() atSampleIndex: sampleIndex withBarrier: YES];
		}
	} else if (_mtlComputeEncoder) {
		if (mvkIsAnyFlagEnabled(samplingPoints, MVK_COUNTER_SAMPLING_AT_DISPATCH)) {
			[_mtlComputeEncoder sampleCountersInBuffer: mvkQryPool->getMTLCounterBuffer() atSampleIndex: sampleIndex withBarrier: YES];
		}
	} else if (mvkIsAnyFlagEnabled(samplingPoints, MVK_COUNTER_SAMPLING_AT_BLIT)) {
		[getMTLBlitEncoder(kMVKCommandUseRecordGPUCounterSample) sampleCountersInBuffer: mvkQryPool->getMTLCounterBuffer() atSampleIndex: sampleIndex withBarrier: YES];
	}
}

void MVKCommandEncoder::beginOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query, VkQueryControlFlags flags) {
    _occlusionQueryState.beginOcclusionQuery(this, pQueryPool, query, flags);
    uint32_t queryCount = 1;
    if (isInRenderPass() && getSubpass()->isMultiview()) {
        queryCount = getSubpass()->getViewCountInMetalPass(_multiviewPassIndex);
    }
    addActivatedQueries(pQueryPool, query, queryCount);
}

void MVKCommandEncoder::endOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query) {
    _occlusionQueryState.endOcclusionQuery(this, pQueryPool, query);
}

static bool mvkTimestampIsStartBoundStage(VkPipelineStageFlags2 stage) {
	return (stage == VK_PIPELINE_STAGE_2_NONE) || (stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
}

static bool mvkTimestampIsPreFragRenderStage(VkPipelineStageFlags2 stage) {
	return mvkIsAnyFlagEnabled(stage,
		VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
		VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
		VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
		VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
		VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
		VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
		VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT) &&
		!mvkIsAnyFlagEnabled(stage,
			VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
			VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
			VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
			VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
			VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
			VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

static bool mvkCommandKindClosesNonRenderEncoder(MVKCommandKind kind,
                                                 char encKind,
                                                 MVKBarrierStage passStage,
                                                 MTLDispatchType dispatchType,
                                                 bool concurrentAppCompute) {
	switch (kind) {
		case kMVKCommandKindBeginRenderPass:
		case kMVKCommandKindBeginRendering:
		case kMVKCommandKindExecuteCommands:
			return true;
		case kMVKCommandKindComputeWork:
			if (encKind != 'C') { return true; }
			return (passStage != kMVKBarrierStageCompute) && concurrentAppCompute;
		case kMVKCommandKindBlitWork:
			if (encKind == 'A') { return true; }
			if (encKind == 'C') { return (dispatchType == MTLDispatchTypeConcurrent); }
			return false;
		case kMVKCommandKindASWork:
			return encKind != 'A';
		default:
			return false;
	}
}

bool MVKCommandEncoder::consumeLookAheadTimestamp(const MVKCommand* cmd, uint32_t query) {
	for (size_t i = 0; i < _consumedLookAheadTimestamps.size(); ++i) {
		if (_consumedLookAheadTimestamps[i].cmd == cmd && _consumedLookAheadTimestamps[i].query == query) {
			_consumedLookAheadTimestamps.erase(_consumedLookAheadTimestamps.begin() + i);
			return true;
		}
	}
	return false;
}

void MVKCommandEncoder::flushPendingStageTimestamps() {
	if (_pendingStartTimestamps.empty()) { return; }
	for (const auto& q : _pendingStartTimestamps) {
		_timestampStageCounterQueries.push_back(q);
	}
	_pendingStartTimestamps.clear();
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder) {
		encodeTimestampStageCounterSamples();
	}
}

void MVKCommandEncoder::markTimestamp(MVKTimestampQueryPool* pQueryPool, uint32_t query) {
    uint32_t queryCount = 1;
    if (isInRenderPass() && getSubpass()->isMultiview()) {
        queryCount = getSubpass()->getViewCountInMetalPass(_multiviewPassIndex);
    }
	addActivatedQueries(pQueryPool, query, queryCount);

	if (pQueryPool->hasMTLCounterBuffer()) {
		MVKCounterSamplingFlags sampPts = getMetalFeatures().counterSamplingPoints;
		for (uint32_t qOfst = 0; qOfst < queryCount; qOfst++) {
			if (mvkIsAnyFlagEnabled(sampPts, MVK_COUNTER_SAMPLING_AT_PIPELINE_STAGE)) {
				_timestampStageCounterQueries.push_back({ pQueryPool, query + qOfst });
			} else {
				encodeGPUCounterSample(pQueryPool, query + qOfst, sampPts);
			}
		}
	}
}

// Metal stage GPU counters need to be configured in a Metal render, compute, or BLIT encoder, meaning that the
// Metal encoder needs to know about any Vulkan timestamp commands that will be executed during the execution
// of a renderpass, or set of Vulkan dispatch or BLIT commands. In addition, there are a very small number of
// staged timestamps that can be tracked in any single render, compute, or BLIT pass, meaning a renderpass
// that timestamped after each of many draw calls, would not be trackable. Finally, stage counters are only
// available on tile-based GPU's, which means draw or dispatch calls cannot be individually timestamped.
// We avoid dealing with all this complexity and mismatch between how Vulkan and Metal stage counters operate
// by deferring all timestamps to the end of any batch of Metal encoding, and add a lightweight Metal encoder
// that does minimal work (it won't timestamp if completely empty), and timestamps that work into all of the
// Vulkan timestamp queries that have been executed during the execution of the previous Metal encoder.
void MVKCommandEncoder::encodeTimestampStageCounterSamples() {
	size_t qCnt = _timestampStageCounterQueries.size();
	uint32_t qIdx = 0;
	while (qIdx < qCnt) {

		// With each BLIT pass, consume as many outstanding timestamp queries as possible.
		// Attach an query result to each of the available sample buffer attachments in the BLIT pass descriptor.
		// MTLMaxBlitPassSampleBuffers was defined in the Metal API as 4, but according to Apple, will be removed
		// in Xcode 13 as inaccurate for all platforms. Leave this value at 1 until we can figure out how to
		// accurately determine the length of sampleBufferAttachments on each platform.
		uint32_t maxMTLBlitPassSampleBuffers = 1;		// Was MTLMaxBlitPassSampleBuffers API definition
		auto* bpDesc = [MTLBlitPassDescriptor new];		// temp retained
		for (uint32_t attIdx = 0; attIdx < maxMTLBlitPassSampleBuffers && qIdx < qCnt; attIdx++, qIdx++) {
			auto* sbAttDesc = bpDesc.sampleBufferAttachments[attIdx];
			auto& tsQry = _timestampStageCounterQueries[qIdx];

			// We actually only need to use startOfEncoderSampleIndex, but apparently,
			// and contradicting docs, Metal hits an unexpected validation error if
			// endOfEncoderSampleIndex is left at MTLCounterDontSample.
			sbAttDesc.startOfEncoderSampleIndex = tsQry.query;
			sbAttDesc.endOfEncoderSampleIndex = tsQry.query;
			sbAttDesc.sampleBuffer = tsQry.queryPool->getMTLCounterBuffer();
		}

		auto* mtlEnc = [_mtlCmdBuffer blitCommandEncoderWithDescriptor: bpDesc];
		_cmdBuffer->setMetalObjectLabel(mtlEnc, mvkMTLBlitCommandEncoderLabel(kMVKCommandUseRecordGPUCounterSample));
		[bpDesc release];		// Release temp object
		[mtlEnc waitForFence: getStageCountersMTLFence()];
		[mtlEnc fillBuffer: _device->getDummyBlitMTLBuffer() range: NSMakeRange(0, 1) value: 0];
		[mtlEnc endEncoding];
	}
	_timestampStageCounterQueries.clear();
}

id<MTLFence> MVKCommandEncoder::getStageCountersMTLFence() {
	if ( !_stageCountersMTLFence ) {
		// Create MTLFence as local ref and pass to completion handler
		// block to release once MTLCommandBuffer no longer needs it.
		id<MTLFence> mtlFence = [getMTLDevice() newFence];
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) { [mtlFence release]; }];

		_stageCountersMTLFence = mtlFence;		// retained
	}
	return _stageCountersMTLFence;
}

void MVKCommandEncoder::resetQueries(MVKQueryPool* pQueryPool, uint32_t firstQuery, uint32_t queryCount) {
	if (pQueryPool && queryCount > 0 && !_pendingStartTimestamps.empty()) {
		MVKSmallVector<GPUCounterQuery, 8> kept;
		for (const auto& entry : _pendingStartTimestamps) {
			if (!(entry.queryPool == pQueryPool && entry.query >= firstQuery && (entry.query - firstQuery) < queryCount)) {
				kept.push_back(entry);
			}
		}
		if (kept.size() != _pendingStartTimestamps.size()) {
			_pendingStartTimestamps.clear();
			for (const auto& entry : kept) { _pendingStartTimestamps.push_back(entry); }
		}
	}
    addActivatedQueries(pQueryPool, firstQuery, queryCount);
}

// Marks the specified queries as activated
void MVKCommandEncoder::addActivatedQueries(MVKQueryPool* pQueryPool, uint32_t query, uint32_t queryCount) {
    if ( !_pActivatedQueries ) { _pActivatedQueries = new MVKActivatedQueries(); }
    uint32_t endQuery = query + queryCount;
    while (query < endQuery) {
        (*_pActivatedQueries)[pQueryPool].push_back(query++);
    }
}

// Register a command buffer completion handler that finishes each activated query.
// Ownership of the collection of activated queries is passed to the handler.
void MVKCommandEncoder::finishQueries() {
    if ( !_pActivatedQueries ) { return; }

    MVKActivatedQueries* pAQs = _pActivatedQueries;
    [_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mtlCmdBuff) {
        for (auto& qryPair : *pAQs) {
            qryPair.first->finishQueries(qryPair.second.contents());
        }
        delete pAQs;
    }];
    _pActivatedQueries = nullptr;
}

void MVKCommandEncoder::addPendingQueryHostCopy(MVKQueryPool* queryPool,
												uint32_t firstQuery,
												uint32_t queryCount,
												id<MTLBuffer> destMTLBuffer,
												NSUInteger destOffset,
												VkDeviceSize stride,
												VkQueryResultFlags flags) {
	if ( !_pDeferredEncodeState ) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if ( !_pDeferredEncodeState->queryHostCopies ) { _pDeferredEncodeState->queryHostCopies = new MVKSmallVector<PendingQueryHostCopy, 4>(); }
	if (queryPool && !false) { queryPool->retain(); }
	_pDeferredEncodeState->queryHostCopies->push_back({ queryPool, firstQuery, queryCount,
										  [destMTLBuffer retain], destOffset, stride, flags });
}

void MVKCommandEncoder::transferRetainedIOSurfaceTexture(id<MTLTexture> retainedTex) {
	if (!retainedTex) { return; }
	if (!_mtlCmdBuffer || _mtlCmdBuffer.retainedReferences) {
		[retainedTex release];
		return;
	}
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->retainedIOSurfaceTextures) {
		_pDeferredEncodeState->retainedIOSurfaceTextures = [[NSMutableArray alloc] initWithCapacity: 8];
	}
	if ([_pDeferredEncodeState->retainedIOSurfaceTextures indexOfObjectIdenticalTo: retainedTex] == NSNotFound) {
		[_pDeferredEncodeState->retainedIOSurfaceTextures addObject: retainedTex];
	}
	[retainedTex release];
}


#pragma mark Construction

MVKCommandEncoder::MVKCommandEncoder(MVKCommandBuffer* cmdBuffer, MVKPrefillMetalCommandBuffersStyle prefillStyle)
	: MVKBaseDeviceObject(cmdBuffer->getDevice())
	, _cmdBuffer(cmdBuffer)
	, _prefillStyle(prefillStyle) {
	_pActivatedQueries = nullptr;
	_mtlCmdBuffer = nil;
	_mtlRenderEncoder = nil;
	_mtlComputeEncoder = nil;
	_mtlComputeEncoderUse = kMVKCommandUseNone;
	_mtlBlitEncoder = nil;
	_mtlBlitEncoderUse = kMVKCommandUseNone;
	_pEncodingContext = nullptr;
	_stageCountersMTLFence = nil;
	_flushCount = 0;
}

MVKCommandEncoder::~MVKCommandEncoder() {
	[_mtlRenderEncoder release];
	[_mtlComputeEncoder release];
	[_mtlBlitEncoder release];
	// _stageCountersMTLFence is released after Metal command buffer completion
}


#pragma mark -
#pragma mark Support functions

NSString* mvkMTLRenderCommandEncoderLabel(MVKCommandUse cmdUse) {
    switch (cmdUse) {
		case kMVKCommandUseBeginRendering:                  return @"vkCmdBeginRendering RenderEncoder";
        case kMVKCommandUseBeginRenderPass:                 return @"vkCmdBeginRenderPass RenderEncoder";
        case kMVKCommandUseNextSubpass:                     return @"vkCmdNextSubpass RenderEncoder";
		case kMVKCommandUseRestartSubpass:                  return @"Metal renderpass restart RenderEncoder";
        case kMVKCommandUseBlitImage:                       return @"vkCmdBlitImage RenderEncoder";
        case kMVKCommandUseResolveImage:                    return @"vkCmdResolveImage (resolve stage) RenderEncoder";
        case kMVKCommandUseResolveSubpassAttachment:        return @"Resolve Subpass Attachment RenderEncoder";
        case kMVKCommandUseResolveExpandImage:              return @"vkCmdResolveImage (expand stage) RenderEncoder";
        case kMVKCommandUseClearColorImage:                 return @"vkCmdClearColorImage RenderEncoder";
        case kMVKCommandUseClearDepthStencilImage:          return @"vkCmdClearDepthStencilImage RenderEncoder";
        default:                                            return @"Unknown Use RenderEncoder";
    }
}

NSString* mvkMTLBlitCommandEncoderLabel(MVKCommandUse cmdUse) {
    switch (cmdUse) {
        case kMVKCommandUsePipelineBarrier:                 return @"vkCmdPipelineBarrier BlitEncoder";
        case kMVKCommandUseCopyImage:                       return @"vkCmdCopyImage BlitEncoder";
        case kMVKCommandUseResolveCopyImage:                return @"vkCmdResolveImage (copy stage) RenderEncoder";
        case kMVKCommandUseCopyBuffer:                      return @"vkCmdCopyBuffer BlitEncoder";
        case kMVKCommandUseCopyBufferToImage:               return @"vkCmdCopyBufferToImage BlitEncoder";
        case kMVKCommandUseCopyImageToBuffer:               return @"vkCmdCopyImageToBuffer BlitEncoder";
        case kMVKCommandUseFillBuffer:                      return @"vkCmdFillBuffer BlitEncoder";
        case kMVKCommandUseUpdateBuffer:                    return @"vkCmdUpdateBuffer BlitEncoder";
        case kMVKCommandUseResetQueryPool:                  return @"vkCmdResetQueryPool BlitEncoder";
        case kMVKCommandUseCopyQueryPoolResults:            return @"vkCmdCopyQueryPoolResults BlitEncoder";
		case kMVKCommandUseRecordGPUCounterSample:          return @"Record GPU Counter Sample BlitEncoder";
        default:                                            return @"Unknown Use BlitEncoder";
    }
}

NSString* mvkMTLComputeCommandEncoderLabel(MVKCommandUse cmdUse) {
    switch (cmdUse) {
        case kMVKCommandUseDispatch:                        return @"vkCmdDispatch ComputeEncoder";
        case kMVKCommandUseCopyBuffer:                      return @"vkCmdCopyBuffer ComputeEncoder";
        case kMVKCommandUseCopyBufferToImage:               return @"vkCmdCopyBufferToImage ComputeEncoder";
        case kMVKCommandUseCopyImageToBuffer:               return @"vkCmdCopyImageToBuffer ComputeEncoder";
        case kMVKCommandUseFillBuffer:                      return @"vkCmdFillBuffer ComputeEncoder";
        case kMVKCommandUseClearColorImage:                 return @"vkCmdClearColorImage ComputeEncoder";
        case kMVKCommandUseResolveSubpassAttachment:        return @"Resolve Subpass Attachment ComputeEncoder";
        case kMVKCommandUseTessellationVertexTessCtl:       return @"vkCmdDraw (vertex and tess control stages) ComputeEncoder";
        case kMVKCommandUseDrawIndirectConvertBuffers:      return @"vkCmdDraw (convert indirect buffers) ComputeEncoder";
        case kMVKCommandUseCopyQueryPoolResults:            return @"vkCmdCopyQueryPoolResults ComputeEncoder";
        case kMVKCommandUseAccumOcclusionQuery:             return @"Post-render-pass occlusion query accumulation ComputeEncoder";
        case kMVKCommandConvertUint8Indices:                return @"Convert Uint8 indices to Uint16 ComputeEncoder";
        default:                                            return @"Unknown Use ComputeEncoder";
    }
}
