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
#include "MVKTestKnobs.h"
#include "MVKCmdDraw.h"
#include "MVKCmdPipeline.h"
#include "MVKCmdQueries.h"
#include "MVKCmdRendering.h"
#include "MVKMetalFXManager.h"
#include <sys/mman.h>
#include <unistd.h>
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

void MVKCommandEncodingContext::syncFences(MVKDevice *device, id<MTLCommandBuffer> mtlCommandBuffer, uint8_t seedCanonicalStageMask) {
	if (!device->hasResidencySet() || !mvkQueue) return;

	// Synchronize all live stage slots (1..63) to canonical slot 0 for prefilled CB handoff
	// (and when MVK_BARRIER_TEST_SYNC_FENCES=1 restores per-submission slot-0 handoff),
	// plus one-time canonical slot-0 seeding for stages requested in seedCanonicalStageMask.
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		uint64_t liveMask = fenceSlots.unionLiveSlotsForProducer(i) & ~1ull;
		const uint8_t stageBit = static_cast<uint8_t>(1u << i);
		const bool needSeed = ((seedCanonicalStageMask & stageBit) != 0u) && ((fenceSlots.canonicalSignaledStageMask & stageBit) == 0u);
		if (!liveMask && !needSeed) continue;

		auto encoder = [mtlCommandBuffer blitCommandEncoder];
		// journalIfAny(), not noteMTLEncoderOpened(): these close the command buffer, so with no
		// journal by now nothing was journaled into it and there is nothing to join — and creating
		// one here would hang an X-record handler off every otherwise-empty command buffer.
		if (encoder) {
			faultSummary.noteEncoder(kMVKEncoderCountBlit);
			if (_journal) { _journal->mtlEncoderCount++; }
			// Labelled so the X.f line (and an Instruments trace) says what this encoder is. Before
			// this it was the one unlabelled encoder in every command buffer, up to five times over.
			device->setMetalObjectLabel(encoder, @"Barrier fence sync BlitEncoder");
			while (liveMask) {
				int slot = __builtin_ctzll(liveMask);
				liveMask &= (liveMask - 1);
				[encoder waitForFence: mvkQueue->getFence((MVKBarrierStage)i, slot)];
			}
			[encoder updateFence: mvkQueue->getFence((MVKBarrierStage)i, 0)];
			[encoder endEncoding];
			fenceSlots.canonicalSignaledStageMask |= stageBit;
		}
	}
	onSyncFencesCompleted();
}

// Release rendering objects in case this instance is destroyed before ending the current renderpass.
MVKCommandEncodingContext::~MVKCommandEncodingContext() {
	rpCoalesce.clear(true);
	setRenderingContext(nullptr, nullptr);
	delete _journal;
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
static uint32_t mvkBarrierStageWillWaitMask(const BarrierFenceSlots& fs, MVKBarrierStage consumerStage);


#pragma mark -
#pragma mark Long command-buffer attribution (encoder journal)

// Armed by the same key as the present-obs records: a leg that reads P/C/D from the obs file gets
// the X blocks in the same stream, at the same clock, with no extra key to forget. Read via getenv
// like every other obs knob (see the note above barrierStatsEnabled).
const char* mvkEncoderJournalObsPath() {
	static const char* path = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return path;
}
double mvkLongCommandBufferThresholdMs() {
	static const double ms = [] {
		const char* s = getenv("MVK_LONG_CB_MS");
		if ( !s || !*s ) { return 200.0; }
		char* end = nullptr;
		double v = strtod(s, &end);
		return (end != s && v >= 0.0) ? v : 200.0;
	}();
	return ms;
}
bool mvkEncoderJournalArmed() { return mvkEncoderJournalObsPath() != nullptr && mvkLongCommandBufferThresholdMs() > 0.0; }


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
	if (_isSecondary && pBeginInfo->pInheritanceInfo) {
		const VkCommandBufferInheritanceInfo* pInheritInfo = pBeginInfo->pInheritanceInfo;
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
	}

    if(_device->shouldPrefillMTLCommandBuffers() && !(_isSecondary || _supportsConcurrentExecution)) {
		@autoreleasepool {
			_prefillFaultSummary = {};
			_prefilledMTLCmdBuffer = [_commandPool->getMTLCommandBuffer(kMVKCommandUseBeginCommandBuffer, 0, false) retain];    // retained
			auto prefillStyle = getMVKConfig().prefillMetalCommandBuffers;
			if (prefillStyle == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_IMMEDIATE_ENCODING ||
				prefillStyle == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_IMMEDIATE_ENCODING_NO_AUTORELEASE ) {
				_immediateCmdEncodingContext = new MVKCommandEncodingContext;
				MVKQueue* mvkQueue = _commandPool->getQueue();
				_immediateCmdEncodingContext->mvkQueue = mvkQueue;
				const uint8_t prefillMask = mvkQueue ? mvkQueue->getSupportedBarrierStageMask() : static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u);
				_immediateCmdEncodingContext->resetPrefillCanonical(prefillMask);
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
    MVKCommandPool* cmdPool = getCommandPool();
    // LIFO for immediate single-command release & L1-resident short CBs; FIFO for bulk >64 CBs.
    const bool useLIFO = !command || !command->_next || _commandCount <= 64;
    while (command) {
        MVKCommand* nextCommand = command->_next; // Establish next before returning current to pool.
        auto* pool = command->getTypePool(cmdPool);
        if (useLIFO) { pool->returnCommandLIFO(command); }
        else { pool->returnObject(command); }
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
		// hand the fence slots this prefilled command buffer updated off to index 0, as checkDeferredEncoding
		// does, before its encoding context is deleted; a later command buffer waits only index 0.
		if (_prefilledMTLCmdBuffer && getDevice()->barriersUseFences() && !MVKCommandEncoder::prefillTestNoHandoff()) {
			_immediateCmdEncodingContext->syncFences(getDevice(), _prefilledMTLCmdBuffer);
		}
		_prefillFaultSummary = _immediateCmdEncodingContext->takeFaultSummary();
		_prefillFaultSummary.cbFlags |= kMVKCBSummaryPrefilled;
        delete _immediateCmdEncoder;
        _immediateCmdEncoder = nullptr;
        
        delete _immediateCmdEncodingContext;
        _immediateCmdEncodingContext = nullptr;

        // Free any leading 1..K commands retained before the first Metal encoder opened (strictly
        // on the externally-synchronized VkCommandPool thread, never in submit() or mid-addCommand()).
        if ( !_isReusable ) { releaseRecordedCommands(); }
    }
}

VkResult MVKCommandBuffer::reset(VkCommandBufferResetFlags flags) {
    flushImmediateCmdEncoder();
	clearPrefilledMTLCommandBuffer();
	releaseRecordedCommands();
	if (_hasSecondaryInheritanceInfo) {
		_secondaryInheritanceInfo = {};
		_hasSecondaryInheritanceInfo = false;
	}
	if (_hasSecondaryInheritanceRenderingInfo) {
		_secondaryInheritanceRenderingInfo = {};
		_hasSecondaryInheritanceRenderingInfo = false;
		_secondaryInheritanceColorAttachmentFormats.clear();
	}
	if (_hasSecondaryInheritanceColorAttachmentLocations) {
		_secondaryInheritanceColorAttachmentLocations.clear();
		_hasSecondaryInheritanceColorAttachmentLocations = false;
	}
	if (_hasSecondaryInheritanceColorAttachmentInputIndices) {
		_secondaryInheritanceColorAttachmentInputIndices.clear();
		_hasSecondaryInheritanceColorAttachmentInputIndices = false;
	}
	if (_hasSecondaryInheritanceDepthAttachmentInputIndex) {
		_secondaryInheritanceDepthAttachmentInputIndex = 0;
		_hasSecondaryInheritanceDepthAttachmentInputIndex = false;
	}
	if (_hasSecondaryInheritanceStencilAttachmentInputIndex) {
		_secondaryInheritanceStencilAttachmentInputIndex = 0;
		_hasSecondaryInheritanceStencilAttachmentInputIndex = false;
	}
	_doesContinueRenderPass = false;
	_canAcceptCommands = false;
	_isReusable = false;
	_supportsConcurrentExecution = false;
	_wasExecuted.store(false, std::memory_order_relaxed);
	_isExecutingNonConcurrently.clear();
	_commandCount = 0;
	_currentSubpassInfo = {};
	_activeSubpassCmd = nullptr;
	_activeDynamicRenderingCmd = nullptr;
	_activeDynamicRenderingStartCmdCount = 0;
	_lastEndedDynamicRenderingCmd = nullptr;
	_lastEndedDynamicRenderingEndCmdCount = 0;
	_needsVisibilityResultMTLBuffer = false;
	_hasStageCounterTimestampCommand = false;
	_hasHoistCandidate = false;
	_hasObjectMeshPipelineBind = false;
	_hasHoistStopper = false;
	_hasGSPipelineBind = false;
	_hasMetalFXUpscaleCommand = false;
	_hasSwapchainDescriptorBind = false;
	_demoteImmediatePrefill = false;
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
	if (_prefilledMTLCmdBuffer && getMVKConfig().prefillMetalCommandBuffers == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_DEFERRED_ENCODING) {
		if (_hasMetalFXUpscaleCommand || _hasSwapchainDescriptorBind) {
			// Stateful MetalFX temporal history and deferred swapchain descriptors must encode live
			// at submission time (post-vkAcquireNextImageKHR); release the empty prefilled CB cleanly.
			clearPrefilledMTLCommandBuffer();
			return;
		}
		@autoreleasepool {
			MVKCommandEncodingContext encodingContext;
			MVKQueue* mvkQueue = _commandPool->getQueue();
			encodingContext.mvkQueue = mvkQueue;
			const uint8_t prefillMask = mvkQueue ? mvkQueue->getSupportedBarrierStageMask() : static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u);
			encodingContext.resetPrefillCanonical(prefillMask);
			MVKCommandEncoder encoder(this);
			encoder.encode(_prefilledMTLCmdBuffer, &encodingContext);
			// barriersUseFences, not isUsingMetalArgumentBuffers: since the fence
			// matrix also runs, argument buffers or not, on a device that enabled
			// VK_KHR_acceleration_structure, and its cross-command-buffer handoff must run with it.
			if (getDevice()->barriersUseFences() && !MVKCommandEncoder::prefillTestNoHandoff()) {
				encodingContext.syncFences(getDevice(), _prefilledMTLCmdBuffer);
			}
			_prefillFaultSummary = encodingContext.takeFaultSummary();
			_prefillFaultSummary.cbFlags |= kMVKCBSummaryPrefilled;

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
	command->_next = nullptr;

    const MVKCommandKind kind = command->getKind();
    if (__builtin_expect(kind == kMVKCommandKindBeginRenderPass ||
                         kind == kMVKCommandKindNextSubpass ||
                         kind == kMVKCommandKindBeginRendering, 0)) {
        command->setHasHoistCandidate(false);
        command->setHasGSHoistCandidate(false);
    }

    if(_immediateCmdEncoder) {
        const bool hadEncodersBefore =
            (_immediateCmdEncodingContext && _immediateCmdEncodingContext->faultSummary.totalEncoders > 0) ||
            (_immediateCmdEncoder->getMTLEncoder() != nil);
        if (_demoteImmediatePrefill && !hadEncodersBefore) {
            // Primary setContent() / recordExecuteCommands() latched demotion before encoder 0:
            // tear down immediate prefill cleanly under @autoreleasepool without encoding `command`
            // on the discarded prefill encoder, then link `command` into `_head.._tail` for live submit.
            _demoteImmediatePrefill = false;
            @autoreleasepool {
                delete _immediateCmdEncoder;
                _immediateCmdEncoder = nullptr;
                delete _immediateCmdEncodingContext;
                _immediateCmdEncodingContext = nullptr;
                clearPrefilledMTLCommandBuffer();
            }
        } else {
            _immediateCmdEncoder->encodeCommands(command);
            const bool canDemoteAfter =
                _demoteImmediatePrefill &&
                _immediateCmdEncodingContext && _immediateCmdEncodingContext->faultSummary.totalEncoders == 0 &&
                _immediateCmdEncoder->getMTLEncoder() == nil;
            _demoteImmediatePrefill = false;
            if (canDemoteAfter) {
                // Secondary CB inside vkCmdExecuteCommands latched demotion with 0 Metal encoders opened:
                // tear down immediate prefill under @autoreleasepool (safe for PREFILL=3 NO_AUTORELEASE)
                // and link `command` into `_head.._tail` for full live submit-time encoding.
                @autoreleasepool {
                    delete _immediateCmdEncoder;
                    _immediateCmdEncoder = nullptr;
                    delete _immediateCmdEncodingContext;
                    _immediateCmdEncodingContext = nullptr;
                    clearPrefilledMTLCommandBuffer();
                }
            } else if (!_isReusable && hadEncodersBefore) {
                releaseCommands(command);
                return;
            }
        }
    }

    if (_tail) { _tail->_next = command; }
    command->_next = nullptr;
    _tail = command;
    if ( !_head ) { _head = command; }

    if (__builtin_expect(kind != kMVKCommandKindOther, 0)) {
        switch (kind) {
            case kMVKCommandKindBeginRenderPass:
                _activeSubpassCmd = command;
                if (_hasGSPipelineBind) { command->setHasGSHoistCandidate(true); }
                _activeDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                _hasHoistStopper = true;
                break;
            case kMVKCommandKindNextSubpass:
                // Keep _activeSubpassCmd anchored at the fused group's entry command so indirect-count
                // draws in later subpasses of the group mark the group entry as a hoist candidate (O(1)).
                if (!_currentSubpassInfo.renderpass ||
                    _currentSubpassInfo.subpassIndex == 0u ||
                    !_currentSubpassInfo.renderpass->isSubpassInSameFusedGroup(_currentSubpassInfo.subpassIndex - 1u,
                                                                               _currentSubpassInfo.subpassIndex)) {
                    _activeSubpassCmd = command;
                }
                _activeDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                break;
            case kMVKCommandKindBeginRendering:
                if (!_immediateCmdEncoder && !_isSecondary && _lastEndedDynamicRenderingCmd) {
                    if ((_commandCount - _lastEndedDynamicRenderingEndCmdCount) <= (kMVKMaxCoalesceGapCommands + 1u)) {
                        _lastEndedDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecGapHasNextBeginRendering);
                    }
                }
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                _activeSubpassCmd = command;
                if (_hasGSPipelineBind) { command->setHasGSHoistCandidate(true); }
                _activeDynamicRenderingCmd = (!_immediateCmdEncoder && !_isSecondary)
                    ? static_cast<MVKCmdBeginRenderingBase*>(command) : nullptr;
                _activeDynamicRenderingStartCmdCount = _commandCount;
                _hasHoistStopper = true;
                break;
            case kMVKCommandKindEndRenderPass:
                _activeSubpassCmd = nullptr;
                _activeDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                _hasHoistStopper = true;
                break;
            case kMVKCommandKindEndRendering:
                _activeSubpassCmd = nullptr;
                _hasHoistStopper = true;
                if (_activeDynamicRenderingCmd) {
                    _activeDynamicRenderingCmd->setEndRenderingCmd(command);
                    _activeDynamicRenderingCmd->setPassCommandCount(_commandCount - _activeDynamicRenderingStartCmdCount);
                    if (!_immediateCmdEncoder && !_isSecondary) {
                        _lastEndedDynamicRenderingCmd = _activeDynamicRenderingCmd;
                        _lastEndedDynamicRenderingEndCmdCount = _commandCount;
                    }
                    _activeDynamicRenderingCmd = nullptr;
                }
                break;
            case kMVKCommandKindClearAttachments:
                if (_activeDynamicRenderingCmd) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasClearAttachments);
                    _activeDynamicRenderingCmd->noteDrawVertices(6u, 1u);
                }
                break;
            case kMVKCommandKindSyncInsidePass:
                _hasHoistStopper = true;
                if (_activeDynamicRenderingCmd) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                }
                if (!_immediateCmdEncoder && !_isSecondary && _lastEndedDynamicRenderingCmd) {
                    if (!command->isPipelineBarrier() ||
                        (!_device->isTBDRTestAllowUnsafeGapBarrier() &&
                         !static_cast<const MVKCmdPipelineBarrierBase*>(command)->hasOnlyZeroSourceBarriers())) {
                        _lastEndedDynamicRenderingCmd = nullptr;
                        _lastEndedDynamicRenderingEndCmdCount = 0;
                    }
                }
                break;
            case kMVKCommandKindExecuteCommands:
                _hasHoistStopper = true;
                if (_activeDynamicRenderingCmd) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                }
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                break;
            case kMVKCommandKindWriteTimestamp:
            case kMVKCommandKindRenderingAttachmentMap:
            case kMVKCommandKindTransformFeedbackRestart:
            case kMVKCommandKindComputeWork:
            case kMVKCommandKindBlitWork:
            case kMVKCommandKindASWork:
            case kMVKCommandKindRenderPassDisqualifying:
                if (_activeDynamicRenderingCmd) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                }
                _lastEndedDynamicRenderingCmd = nullptr;
                _lastEndedDynamicRenderingEndCmdCount = 0;
                break;
            case kMVKCommandKindDrawIndirect:
            case kMVKCommandKindDrawIndexedIndirect:
            case kMVKCommandKindDrawIndirectCount:
            case kMVKCommandKindDrawIndexedIndirectCount:
            case kMVKCommandKindDrawMeshTasksIndirectCount:
                _hasHoistCandidate = true;
                if (_activeSubpassCmd) { _activeSubpassCmd->setHasHoistCandidate(true); }
                break;
            case kMVKCommandKindBindGraphicsPipeline: {
                auto* bp = static_cast<const MVKCmdBindGraphicsPipeline*>(command);
                auto* gp = static_cast<const MVKGraphicsPipeline*>(bp->getPipeline());
                if (!gp || gp->isAnyMeshRasterPipeline()) { _hasObjectMeshPipelineBind = true; }
                const bool isGS = bp->isGeometryPipeline();
                _hasGSPipelineBind = isGS;
                if (isGS && _activeSubpassCmd) { _activeSubpassCmd->setHasGSHoistCandidate(true); }
                if (_activeDynamicRenderingCmd) {
                    if (bp->isTessellationPipeline() ||
                        bp->isGeometryPipeline() ||
                        bp->isXfbPipeline() ||
                        mvkTopologyNeedsComputeExpansion(bp->getVkPrimitiveTopology())) {
                        _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                    }
                    if (!gp || gp->isAnyMeshRasterPipeline()) {
                        _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasObjectMeshPipe);
                    }
                    if (gp) {
                        if (gp->hasRemappedAttachmentLocations()) {
                            _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                        }
                        const auto& sd = gp->getStaticStateData();
                        const auto& dyn = gp->getDynamicStateFlags();
                        if (!dyn.has(MVKRenderStateFlag::SampleLocationsEnable) &&
                            sd.enable.has(MVKRenderStateEnableFlag::SampleLocations)) {
                            _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                        }
                        if (!dyn.has(MVKRenderStateFlag::LineRasterizationMode) &&
                            sd.lineRasterizationMode == MVKLineRasterizationMode::Bresenham) {
                            _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasLineRaster);
                        }
                    }
                }
                break;
            }
            case kMVKCommandKindBindIndexBuffer:
                if (_activeDynamicRenderingCmd &&
                    static_cast<const MVKCmdBindIndexBuffer*>(command)->getVkIndexType() == VK_INDEX_TYPE_UINT8) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                }
                break;
            case kMVKCommandKindSetPrimitiveTopology:
                if (_activeDynamicRenderingCmd) {
                    VkPrimitiveTopology topo = static_cast<const MVKCmdSetPrimitiveTopology*>(command)->getValue();
                    if (mvkTopologyNeedsComputeExpansion(topo)) {
                        _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasDisqualifyingCmd);
                    } else if (mvkIsLinePrimitiveTopology(topo)) {
                        _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasLineRaster);
                    }
                }
                break;
            case kMVKCommandKindSetPolygonMode:
                if (_activeDynamicRenderingCmd &&
                    static_cast<const MVKCmdSetPolygonMode*>(command)->getValue() == VK_POLYGON_MODE_LINE) {
                    _activeDynamicRenderingCmd->addPassRecordFlags(kMVKDynamicPassRecHasLineRaster);
                }
                break;
            default:
                break;
        }
    }
}

void MVKCommandBuffer::submit(MVKQueueCommandBufferSubmission* cmdBuffSubmit,
							  MVKCommandEncodingContext* pEncodingContext) {
	if ( !canExecute() ) { return; }

	if (_prefilledMTLCmdBuffer) {
		flushPrefillAsyncCompletions();
		cmdBuffSubmit->setActiveMTLCommandBuffer(_prefilledMTLCmdBuffer, true);
		if (pEncodingContext) {
			pEncodingContext->faultSummary = _prefillFaultSummary;
		}
		clearPrefilledMTLCommandBuffer();
	} else {
		cmdBuffSubmit->clearActiveCBIsPrefilled();
		MVKCommandEncoder encoder(this);
		encoder.encode(cmdBuffSubmit->getActiveMTLCommandBuffer(), pEncodingContext, cmdBuffSubmit);
		// the submission sampled every command buffer's configuration result in its own
		// CONSTRUCTOR (MVKQueueCommandBufferSubmission / MVKQueueFullCommandBufferSubmission), i.e.
		// before this encode ran, while commitActiveMTLCommandBuffer() reads the SUBMISSION's result
		// afterwards. Without this re-harvest an encode-time VK_ERROR_OUT_OF_DEVICE_MEMORY has no
		// channel at all to vkQueueSubmit's return value, which vk.xml permits it to carry.
		// setConfigurationResult() is a first-error-wins CAS, so this never overwrites an earlier one.
		cmdBuffSubmit->setConfigurationResult(getConfigurationResult());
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
	if ( !_isReusable && _wasExecuted.load(std::memory_order_relaxed) ) {
		setConfigurationResult(reportError(VK_NOT_READY, "Command buffer does not support execution more that once."));
		return false;
	}

	// Do this test last so that _isExecutingNonConcurrently is only set if everything else passes
	if ( !_supportsConcurrentExecution && _isExecutingNonConcurrently.test_and_set()) {
		setConfigurationResult(reportError(VK_NOT_READY, "Command buffer does not support concurrent execution."));
		return false;
	}

	if ( !_isReusable ) { _wasExecuted.store(true, std::memory_order_relaxed); }
	if (wasConfigurationSuccessful()) { return true; }

	//  (follow-up): the concurrency test above CLAIMED _isExecutingNonConcurrently, and
	// submit()'s `if ( !canExecute() ) { return; }` skips the release at the end of submit(). Release
	// it here, on the ONE false path that claimed it — deliberately not on the other two: the
	// secondary and execute-once arms return before the flag is touched, and the concurrency arm
	// fails BECAUSE another submission holds it, so clearing there would break the mutual exclusion
	// the flag exists for.
	// Symptom without this: the second vkQueueSubmit of a
	// buffer whose first was refused reported VK_NOT_READY "Command buffer does not support
	// concurrent execution." — a threading diagnosis for a memory condition. setConfigurationResult
	// is first-error-wins, so the RETURNED code stayed VK_ERROR_OUT_OF_DEVICE_MEMORY; only the log
	// lied, which is the harder failure to notice.
	if ( !_supportsConcurrentExecution ) { _isExecutingNonConcurrently.clear(); }
	return false;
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
		if (MVKQueue* q = _commandPool ? _commandPool->getQueue(0) : nullptr) {
			if (_prefillFaultSummary.totalEncoders > 0 && getDevice()->barriersUseFences() && !mvkBarrierTestUnsignaledCanonicalSlot0()) {
				const uint8_t missing = static_cast<uint8_t>(q->getSupportedBarrierStageMask() & ~q->getSeededCanonicalFenceMask());
				if (missing != 0u) {
					q->seedCanonicalSlot0FencesBeforeAbortCommit(missing);
				}
			}
			q->attachCommandBufferErrorHandler(_prefilledMTLCmdBuffer, _prefillFaultSummary);
		}
		flushPrefillAsyncCompletions();
		[_prefilledMTLCmdBuffer commit];
	}

	_prefillFaultSummary = {};
	_prefillAsyncCompletions = 0;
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

// Promote visibility buffer, timestamp use, hoist candidates, and object/mesh pipeline binds from secondary CBs.
void MVKCommandBuffer::recordExecuteCommands(MVKArrayRef<MVKCommandBuffer*const> secondaryCommandBuffers) {
	for (MVKCommandBuffer* cmdBuff : secondaryCommandBuffers) {
		if (!cmdBuff) {
			_hasObjectMeshPipelineBind = true;
			continue;
		}
		if (cmdBuff->_needsVisibilityResultMTLBuffer) { _needsVisibilityResultMTLBuffer = true; }
		if (cmdBuff->_hasStageCounterTimestampCommand) { _hasStageCounterTimestampCommand = true; }
		if (cmdBuff->_hasHoistCandidate) {
			_hasHoistCandidate = true;
			if (_activeSubpassCmd) { _activeSubpassCmd->setHasHoistCandidate(true); }
		}
		if (cmdBuff->_hasObjectMeshPipelineBind) { _hasObjectMeshPipelineBind = true; }
		if (cmdBuff->_hasMetalFXUpscaleCommand) { _hasMetalFXUpscaleCommand = true; }
		if (cmdBuff->_hasSwapchainDescriptorBind) {
			_hasSwapchainDescriptorBind = true;
			if (canDemoteImmediatePrefillBeforeFirstEncoder()) {
				requestImmediatePrefillDemotion();
			}
		}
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
							   MVKCommandEncodingContext* pEncodingContext,
							   MVKQueueCommandBufferSubmission* cmdSubmission) {
	uint64_t startTime = getPerformanceTimestamp();

    beginEncoding(mtlCmdBuff, pEncodingContext, cmdSubmission);
    encodeCommands(_cmdBuffer->_head);
    endEncoding();

	addPerformanceInterval(getPerformanceStats().queue.commandBufferEncoding, startTime);
}

void MVKCommandEncoder::beginEncoding(id<MTLCommandBuffer> mtlCmdBuff,
									  MVKCommandEncodingContext* pEncodingContext,
									  MVKQueueCommandBufferSubmission* cmdSubmission) {
	_pEncodingContext = pEncodingContext;
	_cmdSubmission = cmdSubmission;
	_boundDescSetSparseAliasMask[0] = 0;
	_boundDescSetSparseAliasMask[1] = 0;
	_boundDescSetSparseAliasMask[2] = 0;
	_boundXfbAndIBSparseAliasMask = 0;
	_boundVBSparseAliasMask = 0;

    _subpassContents = VK_SUBPASS_CONTENTS_INLINE;
    _renderSubpassIndex = 0;
    _multiviewPassIndex = 0;
    _canUseLayeredRendering = false;
    _xfbState = {};

    _mtlCmdBuffer = mtlCmdBuff;        // not retained

	// Count-observation state is per encode session; ownership of any previous session's
	// buffer/vector already passed to that session's completed handler.
	_countObsBuf = nil;
	_countObsMax = nullptr;
	_argObs = nullptr;
	_samplerRecordStats = {};
#if MVK_ENABLE_TEST_KNOBS
	_samplerTestNoRevisionCache = mvkSamplerTestNoRevisionCache();
#endif
	_drawSamplerLoweringSlot = MVKSamplerLoweringSlot::Primary;
	_rtCompactIFBBuf = nullptr;
	_rtCompactIFBLastEncoder = nil;
	_rtCompactIFBRingCursor = 0;
	_rtCompactIFBRingCap = 0;
	_rtShadowHitSBTInd2Buf = nullptr;
	_rtShadowHitSBTInd2LastEncoder = nil;
	clearGSIndirectScratchBuffers();
	_accelSerializeMTLFence = nil;
	_accelConvertMTLFence = nil;
	_stageCountersMTLFence = nil;
	_state.clearSamplerRecordAllocCaches(true);
	resetHoistedCountDraws();
	resetHoistedGSDraws();
	resetCoalescedRenderPassState();
	_subpassModeFlags = 0;

	_cmdBuffer->setMetalObjectDebugLabel(_mtlCmdBuffer);
}

MVKCommandEncoder::MVKDescriptorBufferEncoderState& MVKCommandEncoder::ensureDescriptorBufferState() {
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->dbState) { _pDeferredEncodeState->dbState = new MVKDescriptorBufferEncoderState(); }
	return *_pDeferredEncodeState->dbState;
}

void MVKCommandEncoder::bindDescriptorBuffers(uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT* pBindingInfos) {
	auto& state = ensureDescriptorBufferState();
	MVKDevice* dev = getDevice();
	if (auto* dbDevState = dev->descriptorBufferState()) {
		if (__builtin_expect(dbDevState->trackIdleCounters, 0)) {
			dbDevState->boundBuffers.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (dev->hasSparseAliasedResources()) {
		noteSparseAliasResourceTouched();
	}
	uint32_t count = std::min(bufferCount, MVKDescriptorBufferEncoderState::kMaxBoundBuffers);
	for (uint32_t i = 0; i < count; i++) {
		VkDeviceAddress addr = pBindingInfos ? pBindingInfos[i].address : 0;
		if (!addr) {
			state.boundBuffers[i] = { nil, 0 };
		} else {
			MVKResolvedBufferRegion reg = dev->resolveBufferDeviceAddress(addr);
			state.boundBuffers[i] = {
				reg.mtlBuffer,
				static_cast<VkDeviceSize>(reg.offset)
			};
		}
	}
	state.boundBufferCount = count;
	for (uint32_t bp = 0; bp < MVKDescriptorBufferEncoderState::kBindPointCount; bp++) {
		uint8_t oldMask = state.setMasks[bp];
		uint8_t keepMask = oldMask & state.embeddedSetMasks[bp];
		uint8_t cleared = oldMask & static_cast<uint8_t>(~keepMask);
		state.setMasks[bp] = keepMask;
		if (keepMask == 0u) {
			_dbBoundBindPointMask &= static_cast<uint8_t>(~(1u << bp));
		}
		if (cleared) {
			const VkPipelineBindPoint vkBP = (bp == 0u) ? VK_PIPELINE_BIND_POINT_GRAPHICS
			                               : (bp == 1u) ? VK_PIPELINE_BIND_POINT_COMPUTE
			                               : VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
			MVKStaticBitSet<kMVKMaxDescriptorSetCount> affected;
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if (cleared & (1u << s)) { affected.set(s); }
			}
			_state.invalidateDescriptorSetData(vkBP, affected);
		}
	}
}

void MVKCommandEncoder::setDescriptorBufferOffsets(VkPipelineBindPoint bindPoint,
												   uint32_t firstSet,
												   uint32_t setCount,
												   const uint32_t* pBufferIndices,
												   const VkDeviceSize* pOffsets) {
	uint32_t bp = descriptorBufferBindPointIndex(bindPoint);
	if (bp >= MVKDescriptorBufferEncoderState::kBindPointCount ||
	    firstSet >= kMVKMaxDescriptorSetCount ||
	    !setCount) {
		return;
	}
	auto& state = ensureDescriptorBufferState();
	MVKDevice* dev = getDevice();
	if (auto* dbDevState = dev->descriptorBufferState()) {
		if (__builtin_expect(dbDevState->trackIdleCounters, 0)) {
			dbDevState->setOffsets.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (dev->hasSparseAliasedResources()) {
		noteSparseAliasResourceTouched();
	}
	const uint32_t endSet = std::min(firstSet + setCount, static_cast<uint32_t>(kMVKMaxDescriptorSetCount));
	const uint8_t oldSetMask = state.setMasks[bp];
	uint8_t changedMask = 0;
	for (uint32_t s = firstSet; s < endSet; s++) {
		const uint32_t i = s - firstSet;
		const uint8_t bit = static_cast<uint8_t>(1u << s);
		const bool embeddedBitChanged = (state.embeddedSetMasks[bp] & bit) != 0u;
		state.embeddedSetMasks[bp] &= static_cast<uint8_t>(~bit);
		if (MVKEmbeddedSamplerSlice* prevSlice = state.boundEmbeddedSlices[bp][s]) {
			state.boundEmbeddedSlices[bp][s] = nullptr;
			prevSlice->release();
		}
		uint32_t bufIdx = pBufferIndices ? pBufferIndices[i] : ~0u;
		VkDeviceSize off = pOffsets ? pOffsets[i] : 0;
		id<MTLBuffer> newBuf = nil;
		VkDeviceSize newOff = 0;
		if (bufIdx < state.boundBufferCount && state.boundBuffers[bufIdx].mtlBuffer) {
			newBuf = state.boundBuffers[bufIdx].mtlBuffer;
			newOff = state.boundBuffers[bufIdx].offset + off;
		}
		if (state.sets[bp][s].mtlBuffer != newBuf ||
		    state.sets[bp][s].offset != newOff ||
		    !(oldSetMask & bit) ||
		    embeddedBitChanged) {
			state.sets[bp][s] = { newBuf, newOff };
			changedMask |= bit;
		}
		state.setMasks[bp] |= bit;
	}
	_dbBoundBindPointMask |= static_cast<uint8_t>(1u << bp);
	if (changedMask != 0u) {
		_boundDescSetSparseAliasMask[bp] &= static_cast<uint8_t>(~changedMask);
		_state.clearDescriptorSetsForDescriptorBuffer(bindPoint, changedMask);
	}
}

void MVKCommandEncoder::bindDescriptorBufferEmbeddedSamplers(VkPipelineBindPoint bindPoint,
															 uint32_t set,
															 MVKEmbeddedSamplerSlice* slice) {
	const uint32_t bp = descriptorBufferBindPointIndex(bindPoint);
	if (bp >= MVKDescriptorBufferEncoderState::kBindPointCount || set >= kMVKMaxDescriptorSetCount) {
		return;
	}
	auto& state = ensureDescriptorBufferState();
	MVKDevice* dev = getDevice();
	if (auto* dbDevState = dev->descriptorBufferState()) {
		if (__builtin_expect(dbDevState->trackIdleCounters, 0)) {
			dbDevState->setOffsets.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (dev->hasSparseAliasedResources()) {
		noteSparseAliasResourceTouched();
	}
	const uint8_t bit = static_cast<uint8_t>(1u << set);
	MVKEmbeddedSamplerSlice* prevSlice = state.boundEmbeddedSlices[bp][set];
	id<MTLBuffer> newBuf = slice ? slice->slabBuffer : nil;
	VkDeviceSize newOff = slice ? slice->offset : 0;
	if (slice != prevSlice) {
		if (slice) {
			slice->retain();
			retainEmbeddedSamplerSliceForCB(slice);
		}
		state.boundEmbeddedSlices[bp][set] = slice;
		if (prevSlice) { prevSlice->release(); }
	}

	const bool wasSet = (state.setMasks[bp] & bit) != 0u;
	const bool wasEmbedded = (state.embeddedSetMasks[bp] & bit) != 0u;
	const bool changed = !wasSet || !wasEmbedded ||
	                     state.sets[bp][set].mtlBuffer != newBuf ||
	                     state.sets[bp][set].offset != newOff;
	state.sets[bp][set] = { newBuf, newOff };
	state.setMasks[bp] |= bit;
	state.embeddedSetMasks[bp] |= bit;
	_dbBoundBindPointMask |= static_cast<uint8_t>(1u << bp);
	if (changed) {
		_boundDescSetSparseAliasMask[bp] &= static_cast<uint8_t>(~bit);
		_state.clearDescriptorSetsForDescriptorBuffer(bindPoint, bit);
	}
}

void MVKCommandEncoder::retainEmbeddedSamplerSliceForCB(MVKEmbeddedSamplerSlice* slice) {
	if (!slice) { return; }
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->retainedEmbeddedSlices) {
		_pDeferredEncodeState->retainedEmbeddedSlices = new MVKSmallVector<MVKEmbeddedSamplerSlice*, 4>();
	}
	auto& vec = *_pDeferredEncodeState->retainedEmbeddedSlices;
	for (MVKEmbeddedSamplerSlice* existing : vec) {
		if (existing == slice) { return; }
	}
	slice->retain();
	vec.push_back(slice);
}

void MVKCommandEncoder::clearDescriptorBufferSets(VkPipelineBindPoint bindPoint, uint32_t firstSet, uint32_t setCount) {
	uint32_t bp = descriptorBufferBindPointIndex(bindPoint);
	if (bp >= MVKDescriptorBufferEncoderState::kBindPointCount ||
	    firstSet >= kMVKMaxDescriptorSetCount ||
	    !setCount) {
		return;
	}
	if (!(_dbBoundBindPointMask & (1u << bp)) || !_pDeferredEncodeState || !_pDeferredEncodeState->dbState) {
		return;
	}
	auto& state = *_pDeferredEncodeState->dbState;
	uint32_t endSet = std::min(firstSet + setCount, static_cast<uint32_t>(kMVKMaxDescriptorSetCount));
	uint8_t clrMask = 0;
	for (uint32_t s = firstSet; s < endSet; s++) {
		clrMask |= static_cast<uint8_t>(1u << s);
		if (MVKEmbeddedSamplerSlice* prevSlice = state.boundEmbeddedSlices[bp][s]) {
			state.boundEmbeddedSlices[bp][s] = nullptr;
			prevSlice->release();
		}
	}
	state.setMasks[bp] &= static_cast<uint8_t>(~clrMask);
	state.embeddedSetMasks[bp] &= static_cast<uint8_t>(~clrMask);
	if (state.setMasks[bp] == 0u) {
		_dbBoundBindPointMask &= static_cast<uint8_t>(~(1u << bp));
	}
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

// Test knob (getenv-once; registered in tests; the getenv
// literal stays at the call site so the knob gates can harvest it — MVKFoundation.h).
//  MVK_ALLOC_TEST_NO_OOM_SKIP=1 disables the pass-scoped encode skip, so the refused-allocation
//                                 run encodes its draws against the shared emergency region and
//                                 renders. This is the fault-injection check for the skip: without it, a gate
//                                 asserting "nothing was drawn" cannot tell the skip from an
//                                 accident of the fixture.
bool MVKCommandEncoder::mvkAllocTestNoOOMSkip() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { const char* s = getenv("MVK_ALLOC_TEST_NO_OOM_SKIP"); return mvkTestKnobOn(s); }();
	return on;
#else
	return false;
#endif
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
        if (__builtin_expect(_cmdBuffer && _cmdBuffer->hasPendingImmediatePrefillDemotion(), 0)) {
            break;
        }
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
	endCurrentMetalEncoding();			// itself takes the sound first-boundary sample
	flushDeferredCmdBufDebugOps();
	resetCoalescedRenderPassState();
	_subpassModeFlags = 0;
	// endCurrentMetalEncoding() flushes the deferred AS inline-header batch, so this is a no-op
	// today. It is here because the failure mode of a future reordering is SILENT: the headers
	// simply never reach the GPU, and the damage shows up much later as wrong RT results with
	// nothing pointing back here. Report, then emit them anyway.
	if (_pPendingASHeaderCopies && !_pPendingASHeaderCopies->empty()) {
		getDevice()->reportError(VK_ERROR_UNKNOWN,
			"vkEndCommandBuffer(): %zu deferred acceleration-structure header copies were still "
			"pending after every Metal encoder was closed. Emitting them now; this is a driver bug.",
			(size_t)_pPendingASHeaderCopies->size());
		flushPendingASHeaderCopies();
		endCurrentMetalEncoding();
	}
	flushPendingStageTimestamps();
	_consumedLookAheadTimestamps.clear();
	_stageCountersSignaler = kMVKStageCountersSignalerNone;
	_encoderWaitedStagesMask = 0;
	_encoderVertexWaitedStagesMask = 0;
	_encoderObjectMeshWaitedStagesMask = 0;
	flushLateArgObservations(true);		// end-of-session contamination probe; no-op unless armed
	flushDepthBoundsObservations();		// one census line per command buffer; no-op unless armed
	flushTempAllocObservations();		// temp-alloc size census; no-op unless armed
	finishQueries();
	flushPendingQueryHostCopies();		// MUST follow finishQueries() -- see below
	flushRetainedIOSurfaceTextures();
	clearStagedSwapchainSets();
	flushRetainedMetalFXState();
	flushRetainedEmbeddedSlices();
	if (_pDeferredEncodeState && _pDeferredEncodeState->dbState) {
		delete _pDeferredEncodeState->dbState;
		_pDeferredEncodeState->dbState = nullptr;
		maybeDeleteDeferredEncodeState();
	}
	_dbBoundBindPointMask = 0;
	_state.clearSamplerRecordAllocCaches(false);
	resetHoistedCountDraws();
	resetHoistedGSDraws();
	clearDeferredInPassBarrierPairs();
	delete _hoistedOverflowICBs; _hoistedOverflowICBs = nullptr;
	_rtCompactIFBBuf = nullptr;
	_rtCompactIFBLastEncoder = nil;
	_rtCompactIFBRingCursor = 0;
	_rtCompactIFBRingCap = 0;
	_rtShadowHitSBTInd2Buf = nullptr;
	_rtShadowHitSBTInd2LastEncoder = nil;
	clearGSIndirectScratchBuffers();
	_accelSerializeMTLFence = nil;
	_accelConvertMTLFence = nil;
	_stageCountersMTLFence = nil;
	if ((_samplerRecordStats.scans + _samplerRecordStats.hits) > 0 && mvkSamplerTestObsGather()) {
		fprintf(stderr, "SRSTAT scans=%llu hits=%llu uploads=%llu\n",
				(unsigned long long)_samplerRecordStats.scans,
				(unsigned long long)_samplerRecordStats.hits,
				(unsigned long long)_samplerRecordStats.uploads);
		fflush(stderr);
	}
}

static inline uint32_t mvkSparseAliasBindPointIndex(VkPipelineBindPoint bindPoint) {
	switch (bindPoint) {
		case VK_PIPELINE_BIND_POINT_GRAPHICS:        return 0u;
		case VK_PIPELINE_BIND_POINT_COMPUTE:         return 1u;
		case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: return 2u;
		default:                                     return 0u;
	}
}

void MVKCommandEncoder::noteBoundDescriptorSetsSparseAlias(VkPipelineBindPoint bindPoint,
														   uint32_t firstSet,
														   uint32_t setCount,
														   MVKDescriptorSet*const* sets) {
	const uint32_t bpIdx = mvkSparseAliasBindPointIndex(bindPoint);
	const bool conservativeUAB = _pEncodingContext && _pEncodingContext->submissionHasPendingWait && _device->hasSparseAliasedResources();
	if (!_device->hasSparseAliasedDescriptorSets() && !conservativeUAB) {
		for (uint32_t i = 0; i < setCount; ++i) {
			uint32_t slot = firstSet + i;
			if (slot < 8u) { _boundDescSetSparseAliasMask[bpIdx] &= (uint8_t)~(1u << slot); }
		}
		return;
	}
	bool anyTouched = false;
	for (uint32_t i = 0; i < setCount; ++i) {
		uint32_t slot = firstSet + i;
		bool isSA = (sets && sets[i] != nullptr &&
					 (_device->isDescriptorSetSparseAliased(sets[i]) ||
					  (conservativeUAB && sets[i]->layout && sets[i]->layout->hasUpdateAfterBindBindings())));
		if (slot < 8u) {
			if (isSA) { _boundDescSetSparseAliasMask[bpIdx] |= (uint8_t)(1u << slot); }
			else      { _boundDescSetSparseAliasMask[bpIdx] &= (uint8_t)~(1u << slot); }
		}
		if (isSA) { anyTouched = true; }
	}
	if (anyTouched) { noteSparseAliasResourceTouched(); }
}

void MVKCommandEncoder::noteBoundPushDescriptorSparseAlias(VkPipelineBindPoint bindPoint, uint32_t set, bool hasSparseAlias) {
	if (!hasSparseAlias) { return; }
	const uint32_t bpIdx = mvkSparseAliasBindPointIndex(bindPoint);
	if (set < 8u) { _boundDescSetSparseAliasMask[bpIdx] |= (uint8_t)(1u << set); }
	noteSparseAliasResourceTouched();
}

void MVKCommandEncoder::noteBoundVertexBufferSparseAlias(uint32_t binding, bool isSparseAliased) {
	if (binding < 32u) {
		if (isSparseAliased) { _boundVBSparseAliasMask |= (1u << binding); }
		else                 { _boundVBSparseAliasMask &= ~(1u << binding); }
	}
	if (isSparseAliased) { noteSparseAliasResourceTouched(); }
}

void MVKCommandEncoder::noteBoundIndexBufferSparseAlias(bool isSparseAliased) {
	if (isSparseAliased) { _boundXfbAndIBSparseAliasMask |= (1u << 4); noteSparseAliasResourceTouched(); }
	else                 { _boundXfbAndIBSparseAliasMask &= (uint8_t)~(1u << 4); }
}

void MVKCommandEncoder::noteBoundXfbBufferSparseAlias(uint32_t binding, bool isSparseAliased) {
	if (binding < 4u) {
		if (isSparseAliased) { _boundXfbAndIBSparseAliasMask |= (uint8_t)(1u << binding); }
		else                 { _boundXfbAndIBSparseAliasMask &= (uint8_t)~(1u << binding); }
	}
	if (isSparseAliased) { noteSparseAliasResourceTouched(); }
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

void MVKCommandEncoder::splitMTLCommandBufferForSparseAlias() {
	if (!_cmdSubmission || !_pEncodingContext || !_pEncodingContext->hasPriorMTLCommandBufferWork || _mtlRenderEncoder) { return; }
	endCurrentMetalEncoding();
	_occlusionQueryState.flushBeforeCommandBufferSplit(this);
	endCurrentMetalEncoding();
	if (_pPendingASHeaderCopies && !_pPendingASHeaderCopies->empty()) {
		flushPendingASHeaderCopies();
		endCurrentMetalEncoding();
	}
	flushPendingStageTimestamps();
	_consumedLookAheadTimestamps.clear();
	flushLateArgObservations(true);
	if (!isInRenderPass() && !_occlusionQueryState.hasPendingRenderPassQueries()) {
		finishQueries();
		flushPendingQueryHostCopies();
	}
	flushRetainedIOSurfaceTextures();
	clearStagedSwapchainSets();
	flushRetainedMetalFXState();
	flushRetainedEmbeddedSlices();
	_state.clearSamplerRecordAllocCaches(false);
	_state.invalidatePushArgBufUploadsAfterSplit();
	resetHoistedCountDraws();
	resetHoistedGSDraws();
	clearDeferredInPassBarrierPairs();
	delete _hoistedOverflowICBs; _hoistedOverflowICBs = nullptr;
	_rtCompactIFBBuf = nullptr;
	_rtCompactIFBLastEncoder = nil;
	_rtCompactIFBRingCursor = 0;
	_rtCompactIFBRingCap = 0;
	_rtShadowHitSBTInd2Buf = nullptr;
	_rtShadowHitSBTInd2LastEncoder = nil;
	clearGSIndirectScratchBuffers();
	_accelSerializeMTLFence = nil;
	_accelConvertMTLFence = nil;
	_stageCountersMTLFence = nil;
	_stageCountersSignaler = kMVKStageCountersSignalerNone;
	_countObsBuf = nil;
	_countObsMax = nullptr;
	_argObs = nullptr;
	_prodObsBuf = nil;
	_prodObsTag = nullptr;
	_mtlCmdBuffer = _cmdSubmission->splitActiveMTLCommandBufferForSparseAlias();
	if (_pDeferredEncodeState && _pDeferredEncodeState->dbState) {
		auto* db = _pDeferredEncodeState->dbState;
		db->clearIOSurfaceDedup();
		for (uint32_t bp = 0; bp < MVKDescriptorBufferEncoderState::kBindPointCount; bp++) {
			if (!db->embeddedSetMasks[bp]) { continue; }
			for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
				if (MVKEmbeddedSamplerSlice* slice = db->boundEmbeddedSlices[bp][s]) {
					retainEmbeddedSamplerSliceForCB(slice);
				}
			}
		}
	}
	if (_pEncodingContext) {
		_pEncodingContext->activeCBHasUnsplitSparseAliasWrite = false;
		const bool bdaActive = _pEncodingContext->submissionHasPendingWait
			? _device->hasSparseAliasedBDAResources()
			: _device->hasActiveSparseAliasedBDABuffers();
		_pEncodingContext->activeCBMayHaveTouchedSparseAlias =
			((_boundDescSetSparseAliasMask[0] | _boundDescSetSparseAliasMask[1] | _boundDescSetSparseAliasMask[2]) != 0u) ||
			(_boundXfbAndIBSparseAliasMask != 0u) ||
			(_boundVBSparseAliasMask != 0u) ||
			bdaActive ||
			hasBoundDescriptorBuffers();
	}
	if (_mtlCmdBuffer) {
		_cmdBuffer->setMetalObjectDebugLabel(_mtlCmdBuffer);
	}
}

void MVKCommandEncoder::encodeSecondary(MVKCommandBuffer* secondaryCmdBuffer) {
	// VK_EXT_descriptor_buffer: descriptor buffer bindings are not inherited by secondary CBs
	// and are disturbed on return to the primary CB.
	const bool primaryHadDB = hasBoundDescriptorBuffers();
	if (primaryHadDB) {
		_dbBoundBindPointMask = 0;
		if (_pDeferredEncodeState && _pDeferredEncodeState->dbState) {
			_pDeferredEncodeState->dbState->resetBindings();
			_pDeferredEncodeState->dbState->boundBufferCount = 0;
		}
		_state.invalidateAllDescriptorSetsForDescriptorBuffer();
	}
	secondaryCmdBuffer->beginSecondaryEncoding(this);
	MVKCommand* prevCmd = _currentEncodeCmd;
	bool prevSec = _isEncodingSecondary;
	_isEncodingSecondary = true;
	MVKCommand* cmd = secondaryCmdBuffer->_head;
	while (cmd) {
		if (shouldSkipOOMPass()) { break; }
		if (__builtin_expect(_cmdBuffer && _cmdBuffer->hasPendingImmediatePrefillDemotion(), 0)) { break; }
		_currentEncodeCmd = cmd;
		cmd->encode(this);
		cmd = cmd->_next;
	}
	_isEncodingSecondary = prevSec;
	_currentEncodeCmd = prevCmd;
	if (primaryHadDB || hasBoundDescriptorBuffers()) {
		_dbBoundBindPointMask = 0;
		if (_pDeferredEncodeState && _pDeferredEncodeState->dbState) {
			_pDeferredEncodeState->dbState->resetBindings();
			_pDeferredEncodeState->dbState->boundBufferCount = 0;
		}
		_state.invalidateAllDescriptorSetsForDescriptorBuffer();
	}
	markSubpassModeNeedsSync();
}

static inline VkAttachmentStoreOp mvkMergeCoalescedStoreOp(VkAttachmentStoreOp prevStoreOp, VkAttachmentStoreOp nextStoreOp) {
	if (nextStoreOp == VK_ATTACHMENT_STORE_OP_STORE) { return VK_ATTACHMENT_STORE_OP_STORE; }
	if (nextStoreOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) { return VK_ATTACHMENT_STORE_OP_DONT_CARE; }
	return (prevStoreOp == VK_ATTACHMENT_STORE_OP_STORE) ? VK_ATTACHMENT_STORE_OP_STORE : prevStoreOp;
}

void MVKCommandEncoder::deferCoalescedCmdBufDebugPush(NSString* name) {
	if (!_pEncodingContext || !name) { return; }
	_pEncodingContext->rpCoalesce.deferredDebugOps.push_back({ [name retain], true });
}

void MVKCommandEncoder::deferCoalescedCmdBufDebugPop() {
	if (!_pEncodingContext) { return; }
	auto& ops = _pEncodingContext->rpCoalesce.deferredDebugOps;
	if (!ops.empty() && ops.back().isPush) {
		[ops.back().name release];
		ops.pop_back();
	} else {
		ops.push_back({ nil, false });
	}
}

void MVKCommandEncoder::flushDeferredCmdBufDebugOps() {
	if (!__builtin_expect(_pEncodingContext && !_pEncodingContext->rpCoalesce.deferredDebugOps.empty(), 0)) { return; }
	// Metal strictly forbids [MTLCommandBuffer pushDebugGroup:/popDebugGroup:] while ANY encoder is active.
	if (getMTLEncoder() != nil) { endCurrentMetalEncoding(); }
	auto& ops = _pEncodingContext->rpCoalesce.deferredDebugOps;
	if (_mtlCmdBuffer) {
		for (auto& op : ops) {
			if (op.isPush) { [_mtlCmdBuffer pushDebugGroup: op.name]; }
			else           { [_mtlCmdBuffer popDebugGroup]; }
			[op.name release];
		}
	} else {
		for (auto& op : ops) { [op.name release]; }
	}
	ops.clear();
}

void MVKCommandEncoder::abortCoalescedRenderPassChain(bool rollbackTimestamps) {
	if (_coalescedPassRemaining == 0 && !_inCoalescedRenderGap &&
		(!_pEncodingContext || !_pEncodingContext->rpCoalesce.coalescedEndCmd)) {
		return;
	}
	if (_coalescedPassRemaining > 0) {
		_coalescedChainAbortedNeedsStore = true;
	}
	if (rollbackTimestamps && _pEncodingContext && _pEncodingContext->rpCoalesce.coalescedEndCmd) {
		rollbackConsumedLookAheadTimestamps(_pEncodingContext->rpCoalesce.prevConsumedTimestampCount);
	}
	_coalescedPassRemaining = 0;
	_inCoalescedRenderGap = false;
	markSubpassModeNeedsSync();
	if (_pEncodingContext) {
		_pEncodingContext->rpCoalesce.coalescedEndCmd = nullptr;
		_pEncodingContext->rpCoalesce.prevConsumedTimestampCount = 0;
		_pEncodingContext->rpCoalesce.anyHoistCandidate = false;
		_pEncodingContext->rpCoalesce.disableEndTimestampLookAhead = false;
	}
}

void MVKCommandEncoder::resetCoalescedRenderPassState() {
	_coalescedPassRemaining = 0;
	_inCoalescedRenderGap = false;
	markSubpassModeNeedsSync();
	_coalescedChainAbortedNeedsStore = false;
	if (_pEncodingContext) {
		_pEncodingContext->rpCoalesce.clear(true);
	}
}

uint32_t MVKCommandEncoder::planCoalescedDynamicRenderingChain(const MVKCmdBeginRenderingBase* p1,
															   VkRenderingInfo& mergedInfo,
															   VkRenderingAttachmentInfo mergedColorAtts[kMVKMaxColorAttachmentCount],
															   VkRenderingAttachmentInfo& mergedDepthAtt,
															   VkRenderingAttachmentInfo& mergedStencilAtt,
															   MVKCommand*& outCoalescedEndCmd,
															   bool& outAnyHoistCandidate,
															   bool& outDisableEndTimestampLookAhead) {
	static constexpr uint32_t kMVKMaxCoalescedRenderPasses             = 8u;
	static constexpr uint32_t kMVKMaxCoalescedPassCommands             = 4096u;
	static constexpr uint32_t kMVKMaxCoalescedHoistedDraws             = 24u;
	static constexpr uint64_t kMVKCoalesceHighBWTrafficBytes           = 24ull * 1024ull * 1024ull;
	static constexpr uint32_t kMVKMaxCoalescedPassCommandsLowBWIndirect = 256u;

	if (_device->isTBDRTestNoRPCoalesce() ||
		!getMetalFeatures().tileBasedDeferredRendering ||
		_cmdBuffer->_immediateCmdEncoder != nullptr ||
		_isEncodingSecondary ||
		_device->getEncoderSerialFence() != nullptr ||
		mvkForceFullStateReissueEvery() != 0 ||
		shouldSkipOOMPass() ||
		_renderPassFailed ||
		!p1 ||
		(p1->getPassRecordFlags() & kMVKDynamicPassRecGapHasNextBeginRendering) == 0u ||
		p1->getEndRenderingCmd() == nullptr ||
		p1->getEndRenderingCmd()->_next == nullptr ||
		p1->getEndRenderingCmd()->_next->getRenderPassCoalesceGapRole() == MVKCoalesceGapRole::Stop) {
		return 1u;
	}

	auto isDisallowedCoalesceLayout = [](VkImageLayout layout) -> bool {
		return layout == VK_IMAGE_LAYOUT_GENERAL ||
			   layout == VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ ||
			   layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
	};

	if ((p1->getPassRecordFlags() & kMVKDynamicPassRecHasDisqualifyingCmd) != 0u) { return 1u; }
	const VkRenderingInfo& r1 = p1->getRenderingInfo();
	if ((r1.flags & ~VK_RENDERING_ENABLE_LEGACY_DITHERING_BIT_EXT) != 0u) { return 1u; }
	if (r1.viewMask != 0u || r1.colorAttachmentCount > kMVKMaxColorAttachmentCount) { return 1u; }

	// Fast pre-scan for the first gap BEFORE validating P1 attachments, checking initial restart state,
	// or computing fence-slot masks: if the gap ends in Stop / unsafe Barrier / cap without reaching a
	// BeginRendering candidate, exit immediately with zero wasted P1 validation or CheckRestart work.
	bool firstGapHasCheckRestart = false;
	MVKCommand* firstCandCmd = nullptr;
	{
		MVKCommand* pre = p1->getEndRenderingCmd()->_next;
		uint32_t preSteps = 0u;
		while (pre && preSteps < kMVKMaxCoalesceGapCommands) {
			preSteps++;
			const MVKCoalesceGapRole role = pre->getRenderPassCoalesceGapRole();
			if (role == MVKCoalesceGapRole::Safe) {
				pre = pre->_next;
				continue;
			}
			if (role == MVKCoalesceGapRole::CheckRestart) {
				firstGapHasCheckRestart = true;
				pre = pre->_next;
				continue;
			}
			if (role == MVKCoalesceGapRole::Barrier) {
				if (!static_cast<const MVKCmdPipelineBarrierBase*>(pre)->canAbsorbZeroSourceGapBarrier(this, p1)) {
					return 1u;
				}
				pre = pre->_next;
				continue;
			}
			if (role == MVKCoalesceGapRole::BeginRendering) {
				firstCandCmd = pre;
			}
			break;
		}
		if (!firstCandCmd) { return 1u; }
	}

	// Reject attachmentless passes, resolves, and GENERAL/LOCAL_READ/FEEDBACK_LOOP, and extract rpSamples.
	VkSampleCountFlagBits rpSamples = VK_SAMPLE_COUNT_1_BIT;
	bool hasAnyAtt = false;
	auto validateP1Att = [&](const VkRenderingAttachmentInfo* att) -> bool {
		if (!att || att->imageView == VK_NULL_HANDLE) { return true; }
		if (att->resolveMode != VK_RESOLVE_MODE_NONE || att->resolveImageView != VK_NULL_HANDLE) { return false; }
		if (isDisallowedCoalesceLayout(att->imageLayout)) { return false; }
		auto* iv = (MVKImageView*)att->imageView;
		if (!iv || !iv->getImage()) { return false; }
		if (!hasAnyAtt) {
			rpSamples = iv->getSampleCount();
			hasAnyAtt = true;
		}
		return true;
	};
	for (uint32_t i = 0; i < r1.colorAttachmentCount; ++i) {
		if (!validateP1Att(&r1.pColorAttachments[i])) { return 1u; }
	}
	if (!validateP1Att(r1.pDepthAttachment) || !validateP1Att(r1.pStencilAttachment)) { return 1u; }
	if (!hasAnyAtt) { return 1u; }

	if (rpSamples > VK_SAMPLE_COUNT_1_BIT &&
		(p1->getPassRecordFlags() & kMVKDynamicPassRecHasLineRaster) != 0u) {
		return 1u;
	}
	if (initialRenderStateMayRestartMetalRenderPass(rpSamples, false)) { return 1u; }
	MVKGraphicsPipeline* curGP = getGraphicsPipeline();
	if (curGP && curGP->hasRemappedAttachmentLocations()) { return 1u; }

	// Test 7.1a combined D32S8 per-pass guard (including detached stencil):
	const bool p1HasDepth = (r1.pDepthAttachment && r1.pDepthAttachment->imageView != VK_NULL_HANDLE);
	const bool p1HasStencil = (r1.pStencilAttachment && r1.pStencilAttachment->imageView != VK_NULL_HANDLE);
	MVKImage* depthImg = p1HasDepth ? ((MVKImageView*)r1.pDepthAttachment->imageView)->getImage() : nullptr;
	const bool depthHasCombinedStencil = depthImg && getPixelFormats()->isStencilFormat(depthImg->getMTLPixelFormat());
	const bool p1DepthRO = p1HasDepth ? mvkIsReadOnlyAttachmentLayout(r1.pDepthAttachment->imageLayout, false) : false;
	if (depthHasCombinedStencil && !p1DepthRO &&
		(!p1HasStencil || mvkIsReadOnlyAttachmentLayout(r1.pStencilAttachment->imageLayout, true))) {
		return 1u;
	}

	const bool hoistAvail = mvkIsIndirectCountHoistAvailable();
	if (p1->hasHoistCandidate() && !hoistAvail) { return 1u; }

	// Precompute exact 64-bit closed-encoder fence-slot wait guards AND live open-compute
	// consolidated barrier guards (METAL-CR1-M1: covers rotated slots in wait/waitExtra!).
	bool hasExclusiveObjMeshNonRenderWait = false;
	bool hasExclusiveVertNonRenderWait = false;
	const bool checkAsyncGuards = getDevice()->barriersUseFences() && !mvkTBDRTestNoAsyncOverlapGuard();
	if (checkAsyncGuards && _pEncodingContext) {
		static constexpr MVKBarrierStage kNonRenderProds[3] = {
			kMVKBarrierStageCompute,
			kMVKBarrierStageCopy,
			kMVKBarrierStageAccelerationStructure,
		};
		const auto& fs = _pEncodingContext->fenceSlots;
		auto closedSlots = [&](MVKBarrierStage dst, MVKBarrierStage prod) -> uint64_t {
			return fs.waitExtra[dst][prod] | ((fs.wait[dst][prod] >= 0) ? (1ull << fs.wait[dst][prod]) : 0ull);
		};
		for (MVKBarrierStage prod : kNonRenderProds) {
			const uint64_t omSlots = closedSlots(kMVKBarrierStageObjectMesh, prod);
			const uint64_t vSlots  = closedSlots(kMVKBarrierStageVertex, prod);
			const uint64_t fSlots  = closedSlots(kMVKBarrierStageFragment, prod);
			if ((omSlots & ~(vSlots | fSlots)) != 0ull) { hasExclusiveObjMeshNonRenderWait = true; }
			if ((vSlots & ~fSlots) != 0ull)             { hasExclusiveVertNonRenderWait = true; }
		}
		if (hasPendingBarriers()) {
			const uint32_t omOpen = pendingBarrierNonRenderSrcMaskForDst(kMVKBarrierStageObjectMesh);
			const uint32_t vOpen  = pendingBarrierNonRenderSrcMaskForDst(kMVKBarrierStageVertex);
			const uint32_t fOpen  = pendingBarrierNonRenderSrcMaskForDst(kMVKBarrierStageFragment);
			if ((omOpen & ~(vOpen | fOpen)) != 0u) { hasExclusiveObjMeshNonRenderWait = true; }
			if ((vOpen & ~fOpen) != 0u)            { hasExclusiveVertNonRenderWait = true; }
		}
	}

	// Working merged attachment state initialized lazily on first scalar-passing candidate (PERF-CR1-M1).
	const MVKCmdBeginRenderingBase* passes[kMVKMaxCoalescedRenderPasses];
	passes[0] = p1;
	uint32_t passCount = 1u;
	uint32_t cumCmdCount = p1->getPassCommandCount();
	const uint8_t p1Flags = p1->getPassRecordFlags();
	bool chainHasDraw = (p1Flags & kMVKDynamicPassRecHasDraw) != 0u;
	bool chainHasIndirectGeo = (p1Flags & kMVKDynamicPassRecHasIndirectGeo) != 0u;
	bool chainHasClearAtts = (p1Flags & kMVKDynamicPassRecHasClearAttachments) != 0u;
	uint64_t cumVerts = p1->getPassVertexEstimate();
	const uint64_t maxLowBWVerts = _device->getMaxCoalescedLowBWVertices();
	const bool bypassLowBWCap = _device->isTBDRTestNoLowBWCoalesceCap();
	const uint64_t areaPixels =
		std::min<uint64_t>(r1.renderArea.extent.width, 65536u) *
		std::min<uint64_t>(r1.renderArea.extent.height, 65536u) *
		(uint64_t)rpSamples *
		std::clamp<uint64_t>(r1.layerCount, 1u, 4096u);
	bool chainHasObjectMesh = (curGP && curGP->isAnyMeshRasterPipeline()) ||
							  ((p1Flags & kMVKDynamicPassRecHasObjectMeshPipe) != 0u);
	bool mergedInitialized = false;

	auto initMergedFromP1 = [&]() {
		mergedInfo = r1;
		mergedInfo.pNext = nullptr;
		for (uint32_t i = 0; i < r1.colorAttachmentCount; ++i) {
			mergedColorAtts[i] = r1.pColorAttachments[i];
		}
		mergedInfo.pColorAttachments = (r1.colorAttachmentCount > 0u) ? mergedColorAtts : nullptr;
		if (p1HasDepth) {
			mergedDepthAtt = *r1.pDepthAttachment;
			mergedInfo.pDepthAttachment = &mergedDepthAtt;
		} else {
			mergedInfo.pDepthAttachment = nullptr;
		}
		if (p1HasStencil) {
			mergedStencilAtt = *r1.pStencilAttachment;
			mergedInfo.pStencilAttachment = &mergedStencilAtt;
		} else {
			mergedInfo.pStencilAttachment = nullptr;
		}
		mergedInitialized = true;
	};

	auto validateAndMergeAtt = [&](VkRenderingAttachmentInfo& dstAtt,
								   const VkRenderingAttachmentInfo* a2,
								   bool isDepthOrStencil,
								   bool isStencil) -> bool {
		const bool has1 = (dstAtt.imageView != VK_NULL_HANDLE);
		const bool has2 = (a2 && a2->imageView != VK_NULL_HANDLE);
		if (has1 != has2) { return false; }
		if (!has1) { return true; }
		auto* iv1 = (MVKImageView*)dstAtt.imageView;
		auto* iv2 = (const MVKImageView*)a2->imageView;
		if (!iv1->isAttachmentCompatibleWith(iv2)) { return false; }
		if (a2->resolveMode != VK_RESOLVE_MODE_NONE || a2->resolveImageView != VK_NULL_HANDLE) { return false; }
		if (isDisallowedCoalesceLayout(a2->imageLayout)) { return false; }
		if (a2->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
			a2->loadOp != VK_ATTACHMENT_LOAD_OP_NONE &&
			a2->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
			return false;
		}
		const VkAttachmentStoreOp nextStoreOp = mvkMergeCoalescedStoreOp(dstAtt.storeOp, a2->storeOp);
		MVKImage* img1 = iv1->getImage();
		if (img1 && img1->hasMemorylessAttachmentBacking() &&
			dstAtt.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
			dstAtt.loadOp != VK_ATTACHMENT_LOAD_OP_NONE &&
			(dstAtt.storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
			 a2->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
			 a2->loadOp == VK_ATTACHMENT_LOAD_OP_NONE) &&
			nextStoreOp != VK_ATTACHMENT_STORE_OP_STORE) {
			return false;
		}
		dstAtt.storeOp = nextStoreOp;
		if (isDepthOrStencil &&
			mvkIsReadOnlyAttachmentLayout(dstAtt.imageLayout, isStencil) &&
			!mvkIsReadOnlyAttachmentLayout(a2->imageLayout, isStencil)) {
			dstAtt.imageLayout = a2->imageLayout;
		}
		return true;
	};

	// plane-accurate Proposal A1/A2 store predicate matching MVKRenderPass.mm:1789-1826,
	// used to price conservation-law saved DRAM Store+Load traffic for a candidate merge step.
	auto attPerformsRealStore = [&](const VkRenderingAttachmentInfo& att,
									MVKImage* img,
									MVKImageView* iv,
									bool isDS,
									bool isStencil,
									bool encoderHasClearAtts) -> bool {
		if (att.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) { return false; }
		const bool canElide = (rpSamples == VK_SAMPLE_COUNT_1_BIT &&
							   !img->getIsSwapchainImage() &&
							   !iv->mayHaveIOSurface() &&
							   !img->importsMetalTexture() &&
							   img->getMTLStorageMode() == MTLStorageModePrivate &&
							   att.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR);
		if (att.storeOp == VK_ATTACHMENT_STORE_OP_NONE) {
			return !(canElide && !_device->isTBDRTestNoStoreOpNoneElision());
		}
		if (att.storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
			return !(isDS && canElide && !encoderHasClearAtts &&
					 !_device->isTBDRTestNoRODSLayoutElision() &&
					 mvkIsReadOnlyAttachmentLayout(att.imageLayout, isStencil));
		}
		return true;
	};

	auto calcPlaneSavedBytes = [&](const VkRenderingAttachmentInfo& prevAtt,
								   const VkRenderingAttachmentInfo& candAtt,
								   const VkRenderingAttachmentInfo& nextAtt,
								   bool isDS,
								   bool isStencil,
								   bool candHasClearAtts,
								   bool mergedHasClearAtts) -> uint64_t {
		if (prevAtt.imageView == VK_NULL_HANDLE || candAtt.imageView == VK_NULL_HANDLE) { return 0ull; }
		auto* iv = (MVKImageView*)prevAtt.imageView;
		MVKImage* img = iv ? iv->getImage() : nullptr;
		if (!img || img->hasMemorylessAttachmentBacking()) { return 0ull; }
		MVKPixelFormats* pixFmts = getPixelFormats();
		const MTLPixelFormat imgFmt = img->getMTLPixelFormat();
		uint32_t bpp = 0u;
		if (!isDS) {
			bpp = pixFmts->getBytesPerBlock(imgFmt);
		} else if (isStencil) {
			bpp = 1u;
		} else {
			bpp = pixFmts->getBytesPerBlock(imgFmt);
			if (pixFmts->isStencilFormat(imgFmt) && bpp > 1u) { bpp -= 1u; }
		}
		if (bpp == 0u) { return 0ull; }
		const int32_t sPrev   = attPerformsRealStore(prevAtt, img, iv, isDS, isStencil, chainHasClearAtts)  ? 1 : 0;
		const int32_t sCand   = attPerformsRealStore(candAtt, img, iv, isDS, isStencil, candHasClearAtts)   ? 1 : 0;
		const int32_t sMerged = attPerformsRealStore(nextAtt, img, iv, isDS, isStencil, mergedHasClearAtts) ? 1 : 0;
		const uint32_t storeSaved = (uint32_t)std::max<int32_t>(0, sPrev + sCand - sMerged);
		const uint32_t loadSaved  = (candAtt.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
									 candAtt.loadOp == VK_ATTACHMENT_LOAD_OP_NONE) ? 1u : 0u;
		return areaPixels * (uint64_t)bpp * (uint64_t)(storeSaved + loadSaved);
	};

	const MVKCmdBeginRenderingBase* curPass = p1;
	while (passCount < kMVKMaxCoalescedRenderPasses) {
		if ((curPass->getPassRecordFlags() & kMVKDynamicPassRecGapHasNextBeginRendering) == 0u) {
			break;
		}
		MVKCommand* scan = curPass->getEndRenderingCmd()->_next;
		uint32_t gapSteps = 0u;
		bool gapHasObjectMeshPipe = false;
		bool admittedNext = false;

		// For the first gap (passCount == 1), the pre-scan above already reached firstCandCmd and
		// verified every Barrier in [scan, firstCandCmd). Skip directly to firstCandCmd when no
		// CheckRestart commands intervened, or verify ONLY CheckRestart commands before firstCandCmd.
		if (passCount == 1u) {
			if (firstGapHasCheckRestart) {
				for (MVKCommand* g = scan; g && g != firstCandCmd; g = g->_next) {
					if (g->getRenderPassCoalesceGapRole() == MVKCoalesceGapRole::CheckRestart) {
						if (commandMayRestartMetalRenderPass(g, rpSamples, false, false)) {
							firstCandCmd = nullptr;
							break;
						}
						if (g->getKind() == kMVKCommandKindBindGraphicsPipeline) {
							auto* gp = static_cast<MVKGraphicsPipeline*>(static_cast<MVKCmdBindGraphicsPipeline*>(g)->getPipeline());
							if (!gp || gp->hasRemappedAttachmentLocations()) {
								firstCandCmd = nullptr;
								break;
							}
							if (gp->isAnyMeshRasterPipeline()) { gapHasObjectMeshPipe = true; }
						}
					}
				}
			}
			scan = firstCandCmd;
		}

		while (scan && gapSteps < kMVKMaxCoalesceGapCommands) {
			gapSteps++;
			switch (scan->getRenderPassCoalesceGapRole()) {
				case MVKCoalesceGapRole::Safe:
					scan = scan->_next;
					continue;
				case MVKCoalesceGapRole::CheckRestart:
					if (commandMayRestartMetalRenderPass(scan, rpSamples, false, false)) {
						scan = nullptr;
						break;
					}
					if (scan->getKind() == kMVKCommandKindBindGraphicsPipeline) {
						auto* gp = static_cast<MVKGraphicsPipeline*>(static_cast<MVKCmdBindGraphicsPipeline*>(scan)->getPipeline());
						if (!gp || gp->hasRemappedAttachmentLocations()) {
							scan = nullptr;
							break;
						}
						if (gp->isAnyMeshRasterPipeline()) { gapHasObjectMeshPipe = true; }
					}
					scan = scan->_next;
					continue;
				case MVKCoalesceGapRole::Barrier:
					if (!static_cast<const MVKCmdPipelineBarrierBase*>(scan)->canAbsorbZeroSourceGapBarrier(this, p1)) {
						scan = nullptr;
						break;
					}
					scan = scan->_next;
					continue;
				case MVKCoalesceGapRole::BeginRendering: {
					auto* cand = static_cast<const MVKCmdBeginRenderingBase*>(scan);
					const VkRenderingInfo& r2 = cand->getRenderingInfo();
					bool ok = (cand->getEndRenderingCmd() != nullptr) &&
							  ((cand->getPassRecordFlags() & kMVKDynamicPassRecHasDisqualifyingCmd) == 0u) &&
							  !(rpSamples > VK_SAMPLE_COUNT_1_BIT && (cand->getPassRecordFlags() & kMVKDynamicPassRecHasLineRaster) != 0u) &&
							  (cumCmdCount + cand->getPassCommandCount() <= kMVKMaxCoalescedPassCommands) &&
							  (r2.flags == r1.flags) &&
							  (r2.viewMask == 0u) &&
							  (r2.layerCount == r1.layerCount) &&
							  mvkVkOffset2DsAreEqual(r1.renderArea.offset, r2.renderArea.offset) &&
							  mvkVkExtent2DsAreEqual(r1.renderArea.extent, r2.renderArea.extent) &&
							  (r2.colorAttachmentCount <= kMVKMaxColorAttachmentCount) &&
							  !(cand->hasHoistCandidate() && !hoistAvail);

					if (ok && checkAsyncGuards) {
						const bool candIntroducesObjMesh =
							!chainHasObjectMesh &&
							(gapHasObjectMeshPipe || ((cand->getPassRecordFlags() & kMVKDynamicPassRecHasObjectMeshPipe) != 0u));
						if (candIntroducesObjMesh && hasExclusiveObjMeshNonRenderWait) {
							ok = false;
						}
						if (ok && !p1->hasHoistCandidate() && cand->hasHoistCandidate() &&
							hasExclusiveVertNonRenderWait) {
							ok = false;
						}
					}

					if (ok && depthHasCombinedStencil) {
						const bool p2HasDepth = (r2.pDepthAttachment && r2.pDepthAttachment->imageView != VK_NULL_HANDLE);
						const bool p2HasStencil = (r2.pStencilAttachment && r2.pStencilAttachment->imageView != VK_NULL_HANDLE);
						if (!p2HasDepth) {
							ok = false;
						} else {
							const bool p2DepthRO = mvkIsReadOnlyAttachmentLayout(r2.pDepthAttachment->imageLayout, false);
							if ((!p2DepthRO && (!p2HasStencil || mvkIsReadOnlyAttachmentLayout(r2.pStencilAttachment->imageLayout, true))) ||
								(p1DepthRO != p2DepthRO)) {
								ok = false;
							}
						}
					}

					if (ok) {
						if (!mergedInitialized) { initMergedFromP1(); }
						// Stage tentative merged copies so rejection leaves mergedInfo untouched.
						const uint32_t maxColorCnt = std::max(mergedInfo.colorAttachmentCount, r2.colorAttachmentCount);
						VkRenderingAttachmentInfo tmpColors[kMVKMaxColorAttachmentCount];
						for (uint32_t i = 0; i < maxColorCnt; ++i) {
							if (i < mergedInfo.colorAttachmentCount) {
								tmpColors[i] = mergedColorAtts[i];
							} else {
								tmpColors[i] = {};
								tmpColors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
								tmpColors[i].imageView = VK_NULL_HANDLE;
							}
							const VkRenderingAttachmentInfo* a2 = (i < r2.colorAttachmentCount) ? &r2.pColorAttachments[i] : nullptr;
							if (!validateAndMergeAtt(tmpColors[i], a2, false, false)) { ok = false; break; }
						}
						VkRenderingAttachmentInfo tmpDepth = p1HasDepth ? mergedDepthAtt : VkRenderingAttachmentInfo{};
						if (!p1HasDepth) { tmpDepth.imageView = VK_NULL_HANDLE; }
						if (ok && !validateAndMergeAtt(tmpDepth, r2.pDepthAttachment, true, false)) { ok = false; }

						VkRenderingAttachmentInfo tmpStencil = p1HasStencil ? mergedStencilAtt : VkRenderingAttachmentInfo{};
						if (!p1HasStencil) { tmpStencil.imageView = VK_NULL_HANDLE; }
						if (ok && !validateAndMergeAtt(tmpStencil, r2.pStencilAttachment, true, true)) { ok = false; }

						const uint8_t candFlags = cand->getPassRecordFlags();
						const bool candHasDraw = (candFlags & kMVKDynamicPassRecHasDraw) != 0u;
						const bool candHasIndirectGeo = (candFlags & kMVKDynamicPassRecHasIndirectGeo) != 0u;
						const bool candHasClearAtts = (candFlags & kMVKDynamicPassRecHasClearAttachments) != 0u;
						const bool mergedHasIndirectGeo = chainHasIndirectGeo || candHasIndirectGeo;
						const uint64_t nextCumVerts = cumVerts + (uint64_t)cand->getPassVertexEstimate();
						const bool exceedsLowBWBudget =
							(nextCumVerts > maxLowBWVerts) ||
							(mergedHasIndirectGeo && ((cumCmdCount + cand->getPassCommandCount()) > kMVKMaxCoalescedPassCommandsLowBWIndirect));

						if (ok && !bypassLowBWCap && chainHasDraw && candHasDraw && exceedsLowBWBudget) {
							const bool mergedHasClearAtts = chainHasClearAtts || candHasClearAtts;
							uint64_t stepSavedTrafficBytes = 0ull;
							const uint32_t minColorCnt = std::min(mergedInfo.colorAttachmentCount, r2.colorAttachmentCount);
							for (uint32_t i = 0; i < minColorCnt; ++i) {
								stepSavedTrafficBytes += calcPlaneSavedBytes(
									mergedColorAtts[i], r2.pColorAttachments[i], tmpColors[i],
									false, false, candHasClearAtts, mergedHasClearAtts);
							}
							if (p1HasDepth && r2.pDepthAttachment) {
								stepSavedTrafficBytes += calcPlaneSavedBytes(
									mergedDepthAtt, *r2.pDepthAttachment, tmpDepth,
									true, false, candHasClearAtts, mergedHasClearAtts);
							}
							if (p1HasStencil && r2.pStencilAttachment) {
								stepSavedTrafficBytes += calcPlaneSavedBytes(
									mergedStencilAtt, *r2.pStencilAttachment, tmpStencil,
									true, true, candHasClearAtts, mergedHasClearAtts);
							}
							if (stepSavedTrafficBytes < kMVKCoalesceHighBWTrafficBytes) {
								ok = false;
							}
						}

						if (ok) {
							for (uint32_t i = 0; i < maxColorCnt; ++i) { mergedColorAtts[i] = tmpColors[i]; }
							mergedInfo.colorAttachmentCount = maxColorCnt;
							mergedInfo.pColorAttachments = (maxColorCnt > 0u) ? mergedColorAtts : nullptr;
							if (p1HasDepth) { mergedDepthAtt = tmpDepth; }
							if (p1HasStencil) { mergedStencilAtt = tmpStencil; }
							passes[passCount++] = cand;
							cumCmdCount += cand->getPassCommandCount();
							cumVerts = nextCumVerts;
							if (candHasDraw)        { chainHasDraw = true; }
							if (candHasIndirectGeo) { chainHasIndirectGeo = true; }
							if (candHasClearAtts)   { chainHasClearAtts = true; }
							if (gapHasObjectMeshPipe || ((candFlags & kMVKDynamicPassRecHasObjectMeshPipe) != 0u)) {
								chainHasObjectMesh = true;
							}
							curPass = cand;
							admittedNext = true;
						}
					}
					scan = nullptr;
					break;
				}
				case MVKCoalesceGapRole::Stop:
				default:
					scan = nullptr;
					break;
			}
		}
		if (!admittedNext) { break; }
	}

	if (passCount <= 1u) { return 1u; }

	bool anyHoist = false;
	for (uint32_t i = 0; i < passCount; ++i) {
		if (passes[i]->hasHoistCandidate()) { anyHoist = true; break; }
	}
	if (anyHoist) {
		const uint32_t trimmedCount = mvkTrimCoalescedChainForIndirectCountPrep(this, passes, passCount, kMVKMaxCoalescedHoistedDraws);
		if (trimmedCount <= 1u) { return 1u; }
		if (trimmedCount < passCount) {
			passCount = trimmedCount;
			// Re-merge mergedInfo strictly over passes[0..passCount-1] before creating MVKRenderPass.
			initMergedFromP1();
			anyHoist = passes[0]->hasHoistCandidate();
			for (uint32_t m = 1u; m < passCount; ++m) {
				const VkRenderingInfo& rm = passes[m]->getRenderingInfo();
				const uint32_t maxColorCnt = std::max(mergedInfo.colorAttachmentCount, rm.colorAttachmentCount);
				for (uint32_t i = mergedInfo.colorAttachmentCount; i < maxColorCnt; ++i) {
					mergedColorAtts[i] = {};
					mergedColorAtts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
					mergedColorAtts[i].imageView = VK_NULL_HANDLE;
				}
				for (uint32_t i = 0; i < maxColorCnt; ++i) {
					const VkRenderingAttachmentInfo* a2 = (i < rm.colorAttachmentCount) ? &rm.pColorAttachments[i] : nullptr;
					validateAndMergeAtt(mergedColorAtts[i], a2, false, false);
				}
				mergedInfo.colorAttachmentCount = maxColorCnt;
				mergedInfo.pColorAttachments = (maxColorCnt > 0u) ? mergedColorAtts : nullptr;
				if (p1HasDepth) { validateAndMergeAtt(mergedDepthAtt, rm.pDepthAttachment, true, false); }
				if (p1HasStencil) { validateAndMergeAtt(mergedStencilAtt, rm.pStencilAttachment, true, true); }
				if (passes[m]->hasHoistCandidate()) { anyHoist = true; }
			}
		}
	}

	bool anyClearAtts = false;
	for (uint32_t i = 0; i < passCount; ++i) {
		if ((passes[i]->getPassRecordFlags() & kMVKDynamicPassRecHasClearAttachments) != 0u) {
			anyClearAtts = true;
			break;
		}
	}

	outCoalescedEndCmd = passes[passCount - 1u]->getEndRenderingCmd();
	outAnyHoistCandidate = anyHoist;
	outDisableEndTimestampLookAhead = (anyHoist || anyClearAtts);
	return passCount;
}

void MVKCommandEncoder::beginRendering(MVKCommand* rendCmd, const VkRenderingInfo* pRenderingInfo) {
	if (_inCoalescedRenderGap) {
		_inCoalescedRenderGap = false;
		if (_coalescedPassRemaining > 0u) { _coalescedPassRemaining--; }
		if (_device->hasSparseAliasedResources() &&
			(((_boundDescSetSparseAliasMask[0] | _boundVBSparseAliasMask | _boundXfbAndIBSparseAliasMask) != 0u) ||
			 hasBoundDescriptorBuffers())) {
			noteSparseAliasResourceTouched();
			if (_pEncodingContext) { _pEncodingContext->activeCBHasUnsplitSparseAliasWrite = true; }
		}
		return;
	}

	VkRenderingInfo mergedInfo;
	VkRenderingAttachmentInfo mergedColorAtts[kMVKMaxColorAttachmentCount];
	VkRenderingAttachmentInfo mergedDepthAtt;
	VkRenderingAttachmentInfo mergedStencilAtt;
	MVKCommand* coalescedEndCmd = nullptr;
	bool anyHoistCandidate = false;
	bool disableEndTS = false;
	const VkRenderingInfo* effectiveInfo = pRenderingInfo;

	if (rendCmd && rendCmd->getKind() == kMVKCommandKindBeginRendering) {
		const uint32_t coalescedCount = planCoalescedDynamicRenderingChain(
			static_cast<const MVKCmdBeginRenderingBase*>(rendCmd),
			mergedInfo, mergedColorAtts, mergedDepthAtt, mergedStencilAtt,
			coalescedEndCmd, anyHoistCandidate, disableEndTS);
		if (coalescedCount > 1u) {
			effectiveInfo = &mergedInfo;
			_coalescedPassRemaining = static_cast<uint8_t>(coalescedCount - 1u);
			_inCoalescedRenderGap = false;
			_coalescedChainAbortedNeedsStore = false;
			if (_pEncodingContext) {
				_pEncodingContext->rpCoalesce.coalescedEndCmd = coalescedEndCmd;
				_pEncodingContext->rpCoalesce.anyHoistCandidate = anyHoistCandidate;
				_pEncodingContext->rpCoalesce.disableEndTimestampLookAhead = disableEndTS;
			}
			if (__builtin_expect(mvkTBDRTestObsTBDR(), 0)) {
				fprintf(stderr, "TBDR_RP_COALESCE count=%u\n", coalescedCount);
				fflush(stderr);
			}
		}
	}

	VkSubpassContents contents = (mvkIsAnyFlagEnabled(effectiveInfo->flags, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)
								  ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS
								  : VK_SUBPASS_CONTENTS_INLINE);

	// Track both rendering and resolve attachments, alternating a rendering attachment, then its corresponding resolve attachment.
	uint32_t maxAttCnt = (effectiveInfo->colorAttachmentCount + 2) * 2;
	MVKImageView* imageViews[maxAttCnt];
	VkClearValue clearValues[maxAttCnt];

	// Assemble the list of attachments and clear values. This must be done identically to how the dynamic renderpass assembles attachments.
	uint32_t attCnt = 0;
	MVKRenderingAttachmentIterator attIter(effectiveInfo);
	attIter.iterate([&](const VkRenderingAttachmentInfo* pAttInfo, VkImageAspectFlagBits aspect, MVKImageView* imgView, bool isResolveAttachment)->void {
		imageViews[attCnt] = imgView;
		clearValues[attCnt] = pAttInfo->clearValue;
		attCnt++;
	});

	// Create fresh transient renderpass and framebuffer objects from each effectiveInfo
	// (including when resuming a suspended pass, whose storeOp/resolve attachments may differ)
	// and retain them until the renderpass finishes.
	auto* mvkDev = getDevice();
	MVKRenderPass* mvkRP = mvkDev->createRenderPass(effectiveInfo, nullptr);
	MVKFramebuffer* mvkFB = mvkDev->createFramebuffer(effectiveInfo, nullptr);
	beginRenderpass(rendCmd, contents, mvkRP, mvkFB,
					effectiveInfo->renderArea,
					MVKArrayRef(clearValues, attCnt),
					MVKArrayRef(imageViews, attCnt),
					kMVKCommandUseBeginRendering);

	// Once retained by this encoder, mark the objects as transient by releasing them
	// from their initial creation retain, so they will be destroyed when released at the
	// end of the renderpass, which may span multiple command encoders.
	mvkRP->release();
	mvkFB->release();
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
	_subpassModeFlags = 0;
	const bool isBatch1Coalesced = (_coalescedPassRemaining > 0u) || (getCoalescedEndCmd() != nullptr);
	MVKRenderSubpass* firstSubpass = renderPass ? renderPass->getSubpass(0) : nullptr;
	setInDynamicLocalReadAttIdxMode(!isBatch1Coalesced &&
									firstSubpass &&
									firstSubpass->canUseDynamicLocalReadAttIdxMode());
	markSubpassModeNeedsSync();

	setSubpass(passCmd, subpassContents, 0, cmdUse);
}

void MVKCommandEncoder::beginNextSubpass(MVKCommand* subpassCmd, VkSubpassContents contents) {
	if (hasMoreMultiviewPasses() && !shouldSkipOOMPass()) {
		beginNextMultiviewPass();
	} else {
		setSubpass(subpassCmd, contents, _renderSubpassIndex + 1, kMVKCommandUseNextSubpass);
	}
}

// Sets the current render subpass to the subpass with the specified index. Closes EVERY open encoder before the
// subpass-dependency barriers: setBarrier() runs only after every encoder whose stage it names has closed, because
// the updateFence and the fence-slot rotation are encoded at close (upstream 8a1c2d71 dropped this order).
// MVK_SPDEP_TEST_LATE_CLOSE restores the render-only close for diagnostic testing.
void MVKCommandEncoder::encodeFusedNextSubpass(MVKCommand* subpassCmd,
											   VkSubpassContents subpassContents,
											   uint32_t subpassIndex) {
	if (shouldSkipOOMOrFailedRenderPass()) {
		_lastMultiviewPassCmd = subpassCmd;
		_subpassContents = subpassContents;
		_renderSubpassIndex = subpassIndex;
		_multiviewPassIndex = 0;
		return;
	}
	MVKRenderPass* renderPass = _pEncodingContext->getRenderPass();
	MVKRenderSubpass* prevSubpass = getSubpass();
	MVKRenderSubpass* nextSubpass = renderPass->getSubpass(subpassIndex);
	const bool dsChanged = (prevSubpass->isDepthAttachmentUsed() != nextSubpass->isDepthAttachmentUsed()) ||
						   (prevSubpass->isStencilAttachmentUsed() != nextSubpass->isStencilAttachmentUsed());
	const bool needsSparseAliasSplit = renderPass->needsSparseAliasSplitForSubpass(this, subpassIndex);
	if (needsSparseAliasSplit) {
		if (_mtlRenderEncoder) { encodeStoreActions(true); }
		endCurrentMetalEncoding();
		setInUnfusedSubpassEncoder(false);
		markSubpassModeNeedsSync();
		renderPass->encodeSubpassDependencyBarriers(this, subpassIndex);
		_lastMultiviewPassCmd = subpassCmd;
		_subpassContents = subpassContents;
		_renderSubpassIndex = subpassIndex;
		_multiviewPassIndex = 0;
		_renderPassFailed = false;
		if (dsChanged) { getMtlGraphics().dirtyDepthStencilRenderState(); }
		beginMetalRenderPass(kMVKCommandUseRestartSubpass, false);
		return;
	}
	if (isInUnfusedSubpassEncoder()) {
		// Close prevSubpass unfused encoder with prevSubpass store actions BEFORE flipping mode & subpass.
		if (_mtlRenderEncoder) { encodeStoreActions(true); }
		setInUnfusedSubpassEncoder(false);
		markSubpassModeNeedsSync();
		_lastMultiviewPassCmd = subpassCmd;
		_subpassContents = subpassContents;
		_renderSubpassIndex = subpassIndex;
		_multiviewPassIndex = 0;
		if (dsChanged) { getMtlGraphics().dirtyDepthStencilRenderState(); }
		if (_mtlRenderEncoder) {
			restartInternalMetalRenderPass();
		}
		return;
	}
	_lastMultiviewPassCmd = subpassCmd;
	_subpassContents = subpassContents;
	_renderSubpassIndex = subpassIndex;
	_multiviewPassIndex = 0;
	if (hasElidedRODSBarrierInPass()) {
		latchPendingRODSChainGuard();
	} else {
		markSubpassModeNeedsSync();
	}
	if (dsChanged) {
		getMtlGraphics().dirtyDepthStencilRenderState();
	}
	if (_mtlRenderEncoder && getMVKConfig().debugMode) {
		[_mtlRenderEncoder insertDebugSignpost: @"vkCmdNextSubpass (fused)"];
	}
}

void MVKCommandEncoder::setSubpass(MVKCommand* subpassCmd,
								   VkSubpassContents subpassContents,
								   uint32_t subpassIndex,
								   MVKCommandUse cmdUse) {
	MVKRenderPass* renderPass = _pEncodingContext->getRenderPass();

	// Phase 1: Fused framebuffer-fetch subpass transition — keep MTLRenderCommandEncoder open!
	if (cmdUse == kMVKCommandUseNextSubpass &&
		renderPass &&
		renderPass->isSubpassInSameFusedGroup(_renderSubpassIndex, subpassIndex)) {
		encodeFusedNextSubpass(subpassCmd, subpassContents, subpassIndex);
		return;
	}

	encodeStoreActions();
	setInUnfusedSubpassEncoder(false);
	markSubpassModeNeedsSync();
	if (spdepTestLateClose()) {
		endMetalRenderEncoding(true);
	} else {
		endMetalRenderEncoding(true);
		// METAL-CR2-M2: when coalescing P1 (no hoist) -> P2 (has hoist) after a live open compute
		// encoder C0 that has NO pending Vertex dependency, close C0 first so P2's indirect-count prep
		// does not fuse into C0 and serialize P1 behind the entire unrelated C0 compute workload.
		const bool coalesceIndirectPrep = (subpassIndex == 0 &&
										   _multiviewPassIndex == 0 &&
										   canCoalesceIndirectPrepIntoLiveCompute() &&
										   (!renderPass || !renderPass->hasSubpassDependenciesFor(subpassIndex)) &&
										   (!hasCoalescedHoistCandidate() ||
											(subpassCmd && subpassCmd->hasHoistCandidate()) ||
											hasPendingBarrierDstStage(kMVKBarrierStageVertex)));
		if ( !coalesceIndirectPrep ) {
			endCurrentMetalEncoding();
		}
	}
	_hasDeferredSubpassResolve = false;
	_hasDeferredUntrackedDSResolve = false;
	clearBoundRenderPassAttachmentMasks();
	clearDeferredInPassBarrierPairs();
	if (shouldSkipOOMPass()) {
		_lastMultiviewPassCmd = subpassCmd;
		_subpassContents = subpassContents;
		_renderSubpassIndex = subpassIndex;
		_multiviewPassIndex = 0;
		return;
	}

	if (renderPass) { renderPass->encodeSubpassDependencyBarriers(this, subpassIndex); }

	_lastMultiviewPassCmd = subpassCmd;
	_subpassContents = subpassContents;
	_renderSubpassIndex = subpassIndex;
	_multiviewPassIndex = 0;
	_renderPassFailed = false;

	auto& mtlFeats = getMetalFeatures();
	_canUseLayeredRendering = mtlFeats.layeredRendering && (mtlFeats.multisampleLayeredRendering || getSubpass()->getSampleCount() == VK_SAMPLE_COUNT_1_BIT);

	// Indirect-count draw prep hoist (profiling earlier lever #1): look ahead over this
	// subpass's recorded commands and encode every vkCmdDraw*IndirectCount's clamp / ICB-build
	// dispatch HERE — one compute encoder (the ICB builds reset their pooled slots in-kernel),
	// before the Metal render pass opens — so those draws execute in-pass with no store/restart. Must run after the subpass
	// dependency barriers above (its fence waits are the per-draw path's) and before
	// beginMetalRenderPass (which closes the prep encoders and opens the render encoder).
	MVKPrePassComputeSession prePass;
	mvkPlanIndirectCountPrep(this, subpassCmd, subpassContents, prePass);
	mvkPlanSubpassGSPrep(this, subpassCmd, subpassContents, prePass);
	if (prePass.enc) {
		getMtlCompute()._exists.descriptorSetData.reset();
		endCurrentMetalEncoding();
		if (getDevice()->barriersUseFences()) {
			setBarrier((1ull << kMVKBarrierStageVertex),
					   (1ull << kMVKBarrierStageVertex) |
					   (1ull << kMVKBarrierStageObjectMesh) |
					   (prePass.hasHoistedGS ? (1ull << kMVKBarrierStageFragment) : 0ull));
		}
	}
	planSubpassMemorylessMaterialization(subpassCmd, subpassContents);

	beginMetalRenderPass(cmdUse);
}

bool MVKCommandEncoder::hasMoreMultiviewPasses() { return _multiviewPassIndex + 1 < getSubpass()->getMultiviewMetalPassCount(); }

void MVKCommandEncoder::beginNextMultiviewPass() {
	encodeStoreActions();
	endMetalRenderEncoding(true);
	_hasDeferredSubpassResolve = false;
	_hasDeferredUntrackedDSResolve = false;
	clearBoundRenderPassAttachmentMasks();
	clearDeferredInPassBarrierPairs();
	_multiviewPassIndex++;
	_renderPassFailed = false;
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
	if (_pDeferredEncodeState && _pDeferredEncodeState->dbState) {
		_pDeferredEncodeState->dbState->clearIOSurfaceDedup();
	}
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
	case kMVKCommandConvertUint8Indices:             return MVKCommandEncoder::occupancyTestUint8StageCopy() ? kMVKBarrierStageCopy : kMVKBarrierStageVertex; /**< Converting a Uint8 index buffer to Uint16. */
	case kMVKCommandUseRecordGPUCounterSample:       return kMVKBarrierStageNone; /**< Any command triggering the recording of a GPU counter sample. */
	case kMVKCommandUseBuildAccelerationStructureConvertBuffers: return kMVKBarrierStageAccelerationStructure; /**< Convert VkAccelerationStructureInstanceKHR arrays for a TLAS build. */
	case kMVKCommandUseBuildAccelerationStructure:               return kMVKBarrierStageAccelerationStructure; /**< vkCmdBuildAccelerationStructuresKHR. */
	case kMVKCommandUseCopyAccelerationStructure:                return kMVKBarrierStageAccelerationStructure; /**< vkCmdCopyAccelerationStructureKHR. */
	case kMVKCommandUseCopyAccelerationStructureToMemory:        return kMVKBarrierStageAccelerationStructure; /**< vkCmdCopyAccelerationStructureToMemoryKHR. */
	case kMVKCommandUseCopyMemoryToAccelerationStructure:        return kMVKBarrierStageAccelerationStructure; /**< vkCmdCopyMemoryToAccelerationStructureKHR. */
	case kMVKCommandUseWriteAccelerationStructuresProperties:    return kMVKBarrierStageAccelerationStructure; /**< vkCmdWriteAccelerationStructuresPropertiesKHR. */
	case kMVKCommandUseIndirectCountPrep:            return kMVKBarrierStageVertex; /**< Hoisted vkCmdDraw*IndirectCount prep — same bucket as DrawIndirectConvertBuffers, so its fence waits/updates are the per-draw path's exactly. */
	}
}

// 1 << the use's barrier stage, or 0 for a stageless use.
static uint32_t commandUseToBarrierStageBit(MVKCommandUse use) {
	MVKBarrierStage stage = commandUseToBarrierStage(use);
	return stage == kMVKBarrierStageNone ? 0u : (1u << stage);
}



void MVKCommandEncoder::waitPendingStageCountersFence(id<MTLRenderCommandEncoder> mtlRendEnc) {
	if (mtlRendEnc && getDevice()->barriersUseFences() && _stageCountersSignaler != kMVKStageCountersSignalerNone) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[mtlRendEnc waitForFence: f beforeStages: getPreFragmentMTLRenderStages()];
		}
		_stageCountersSignaler = kMVKStageCountersSignalerNone;
	}
}
void MVKCommandEncoder::waitPendingStageCountersFence(id<MTLComputeCommandEncoder> mtlCompEnc) {
	if (mtlCompEnc && getDevice()->barriersUseFences() && _stageCountersSignaler != kMVKStageCountersSignalerNone) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[mtlCompEnc waitForFence: f];
		}
		_stageCountersSignaler = kMVKStageCountersSignalerNone;
	}
}
void MVKCommandEncoder::waitPendingStageCountersFence(id<MTLBlitCommandEncoder> mtlBlitEnc) {
	if (mtlBlitEnc && getDevice()->barriersUseFences() && _stageCountersSignaler != kMVKStageCountersSignalerNone) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[mtlBlitEnc waitForFence: f];
		}
		_stageCountersSignaler = kMVKStageCountersSignalerNone;
	}
}
void MVKCommandEncoder::waitPendingStageCountersFence(id<MTLAccelerationStructureCommandEncoder> mtlASEnc) {
	if (mtlASEnc && getDevice()->barriersUseFences() && _stageCountersSignaler != kMVKStageCountersSignalerNone) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[mtlASEnc waitForFence: f];
		}
		_stageCountersSignaler = kMVKStageCountersSignalerNone;
	}
}

static bool mvkOccupancyObsArmed() {
	static const bool armed = [] {
		const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
		return path && *path;
	}();
	return armed;
}

bool mvkOccupancyTestNoUnwaitedSlotRotation() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_UNWAITED_SLOT_ROTATION")); }();
	return on;
#else
	return false;
#endif
}

void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages beforeStages) {
	if (!getDevice()->barriersUseFences()) return;
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	if ( !mvkQueue ) return;
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		_encoderWaitedStagesMask = 0; _encoderVertexWaitedStagesMask = 0; _encoderObjectMeshWaitedStagesMask = 0;
		waitPendingStageCountersFence(mtlEncoder);
	}
	auto& fs = _pEncodingContext->fenceSlots;
	const int origSelfWait = fs.wait[stage][stage];
	const uint64_t origSelfExtra = fs.waitExtra[stage][stage];
	const uint32_t coveredByMid = getDevice()->isOccupancyTestNoTransitiveFencePrune() ? 0u : fs.computeTransitiveCoveredMask(stage);
	uint32_t elidedMask = 0u, waitedMask = 0u;
	for (int i = 0; i < kMVKBarrierStageCount; i++) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		uint64_t extra = _pEncodingContext->fenceSlots.waitExtra[stage][i];
		const uint64_t slotMask = ((fenceIndex >= 0) ? (1ull << fenceIndex) : 0ull) | extra;
		const bool pruned = (fenceIndex >= 0) && (fenceIndex == fs.update[i]) && (extra == 0ull) &&
		                    (((coveredByMid >> i) & 1u) != 0u);
		if (pruned) {
			if (!(i == (int)stage && (stage == kMVKBarrierStageVertex || stage == kMVKBarrierStageObjectMesh))) {
				_pEncodingContext->fenceSlots.wait[stage][i] = -1;
			}
			elidedMask |= (1u << i);
		} else {
			if (fenceIndex >= 0) {
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, fenceIndex) beforeStages:beforeStages];
				waitedMask |= (1u << i);
			}
			uint64_t remExtra = extra;
			while (remExtra) {
				int slot = __builtin_ctzll(remExtra);
				remExtra &= (remExtra - 1);
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, slot) beforeStages:beforeStages];
				waitedMask |= (1u << i);
			}
			if (stage != kMVKBarrierStageCompute && i == kMVKBarrierStageCompute && slotMask != 0ull) {
				_pEncodingContext->crossStageWaitedComputeSlots |= slotMask;
			}
		}
		if (fenceIndex >= 0 || extra != 0) {
			fs.waitedInCurrentEncoder[stage] |= (1u << i);
		}
		const bool hasLive = (fs.update[i] > 0) || (fs.update[i] == 0 && (fs.unwaitedStages & (1u << i)));
		const bool coversLive = hasLive && (fenceIndex == fs.update[i] || ((extra >> fs.update[i]) & 1ull));
		if (slotMask != 0ull) {
			_pEncodingContext->noteEncoderWait(stage, i, slotMask, coversLive);
		}
		if (coversLive) {
			uint32_t wbit = (1u << i) | fs.transitiveWaitedBy[i];
			if (beforeStages & MTLRenderStageFragment) { _encoderWaitedStagesMask |= wbit; }
			if (beforeStages & MTLRenderStageVertex) { _encoderVertexWaitedStagesMask |= wbit; }
			if (beforeStages & (MTLRenderStageObject | MTLRenderStageMesh)) { _encoderObjectMeshWaitedStagesMask |= wbit; }
		}
	}
	if (mvkOccupancyObsArmed() && (elidedMask || waitedMask)) {
		mvkLogOccupancyObs("FENCEPRUNE stage=%d elided=0x%x waited=0x%x\n", (int)stage, elidedMask, waitedMask);
	}
	fs.noteSelfWait(stage, origSelfWait, origSelfExtra);
	if (fs.needsSlotRotation(stage, mvkOccupancyTestNoUnwaitedSlotRotation())) {
		bool needsPreWait = false;
		int nextReuse = fs.chooseNextUpdateSlot(stage, &needsPreWait);
		if (needsPreWait) {
			[mtlEncoder waitForFence:mvkQueue->getFence(stage, nextReuse) beforeStages:beforeStages];
			fs.noteSelfWait(stage, nextReuse);
		}
	}
}
void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	if ( !mvkQueue ) return;
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		_encoderWaitedStagesMask = 0; _encoderVertexWaitedStagesMask = 0; _encoderObjectMeshWaitedStagesMask = 0;
	}
	auto& fs = _pEncodingContext->fenceSlots;
	const int origSelfWait = fs.wait[stage][stage];
	const uint64_t origSelfExtra = fs.waitExtra[stage][stage];
	const uint32_t coveredByMid = getDevice()->isOccupancyTestNoTransitiveFencePrune() ? 0u : fs.computeTransitiveCoveredMask(stage);
	uint32_t elidedMask = 0u, waitedMask = 0u;
	for (int i = 0; i < kMVKBarrierStageCount; i++) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		uint64_t extra = _pEncodingContext->fenceSlots.waitExtra[stage][i];
		const uint64_t slotMask = ((fenceIndex >= 0) ? (1ull << fenceIndex) : 0ull) | extra;
		const bool pruned = (fenceIndex >= 0) && (fenceIndex == fs.update[i]) && (extra == 0ull) &&
		                    (((coveredByMid >> i) & 1u) != 0u);
		if (pruned) {
			_pEncodingContext->fenceSlots.wait[stage][i] = -1;
			elidedMask |= (1u << i);
		} else {
			if (fenceIndex >= 0) {
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, fenceIndex)];
				waitedMask |= (1u << i);
			}
			uint64_t remExtra = extra;
			while (remExtra) {
				int slot = __builtin_ctzll(remExtra);
				remExtra &= (remExtra - 1);
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, slot)];
				waitedMask |= (1u << i);
			}
			if (stage != kMVKBarrierStageCompute && i == kMVKBarrierStageCompute && slotMask != 0ull) {
				_pEncodingContext->crossStageWaitedComputeSlots |= slotMask;
			}
		}
		if (fenceIndex >= 0 || extra != 0) {
			fs.waitedInCurrentEncoder[stage] |= (1u << i);
		}
		const bool hasLive = (fs.update[i] > 0) || (fs.update[i] == 0 && (fs.unwaitedStages & (1u << i)));
		const bool coversLive = hasLive && (fenceIndex == fs.update[i] || ((extra >> fs.update[i]) & 1ull));
		if (slotMask != 0ull) {
			_pEncodingContext->noteEncoderWait(stage, i, slotMask, coversLive);
		}
		if (coversLive) {
			uint32_t wbit = (1u << i) | fs.transitiveWaitedBy[i];
			_encoderWaitedStagesMask |= wbit; _encoderVertexWaitedStagesMask |= wbit; _encoderObjectMeshWaitedStagesMask |= wbit;
		}
	}
	if (mvkOccupancyObsArmed() && (elidedMask || waitedMask)) {
		mvkLogOccupancyObs("FENCEPRUNE stage=%d elided=0x%x waited=0x%x\n", (int)stage, elidedMask, waitedMask);
	}
	fs.noteSelfWait(stage, origSelfWait, origSelfExtra);
	if (fs.needsSlotRotation(stage, mvkOccupancyTestNoUnwaitedSlotRotation())) {
		bool needsPreWait = false;
		int nextReuse = fs.chooseNextUpdateSlot(stage, &needsPreWait);
		if (needsPreWait) {
			[mtlEncoder waitForFence:mvkQueue->getFence(stage, nextReuse)];
			fs.noteSelfWait(stage, nextReuse);
		}
	}
}
void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	if ( !mvkQueue ) return;
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		_encoderWaitedStagesMask = 0; _encoderVertexWaitedStagesMask = 0; _encoderObjectMeshWaitedStagesMask = 0;
	}
	auto& fs = _pEncodingContext->fenceSlots;
	const int origSelfWait = fs.wait[stage][stage];
	const uint64_t origSelfExtra = fs.waitExtra[stage][stage];
	const uint32_t coveredByMid = getDevice()->isOccupancyTestNoTransitiveFencePrune() ? 0u : fs.computeTransitiveCoveredMask(stage);
	uint32_t elidedMask = 0u, waitedMask = 0u;
	for (int i = 0; i < kMVKBarrierStageCount; i++) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		uint64_t extra = _pEncodingContext->fenceSlots.waitExtra[stage][i];
		const uint64_t slotMask = ((fenceIndex >= 0) ? (1ull << fenceIndex) : 0ull) | extra;
		const bool pruned = (fenceIndex >= 0) && (fenceIndex == fs.update[i]) && (extra == 0ull) &&
		                    (((coveredByMid >> i) & 1u) != 0u);
		if (pruned) {
			_pEncodingContext->fenceSlots.wait[stage][i] = -1;
			elidedMask |= (1u << i);
		} else {
			if (fenceIndex >= 0) {
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, fenceIndex)];
				waitedMask |= (1u << i);
			}
			uint64_t remExtra = extra;
			while (remExtra) {
				int slot = __builtin_ctzll(remExtra);
				remExtra &= (remExtra - 1);
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, slot)];
				waitedMask |= (1u << i);
			}
			if (stage != kMVKBarrierStageCompute && i == kMVKBarrierStageCompute && slotMask != 0ull) {
				_pEncodingContext->crossStageWaitedComputeSlots |= slotMask;
			}
		}
		if (fenceIndex >= 0 || extra != 0) {
			fs.waitedInCurrentEncoder[stage] |= (1u << i);
		}
		const bool hasLive = (fs.update[i] > 0) || (fs.update[i] == 0 && (fs.unwaitedStages & (1u << i)));
		const bool coversLive = hasLive && (fenceIndex == fs.update[i] || ((extra >> fs.update[i]) & 1ull));
		if (slotMask != 0ull) {
			_pEncodingContext->noteEncoderWait(stage, i, slotMask, coversLive);
		}
		if (coversLive) {
			uint32_t wbit = (1u << i) | fs.transitiveWaitedBy[i];
			_encoderWaitedStagesMask |= wbit; _encoderVertexWaitedStagesMask |= wbit; _encoderObjectMeshWaitedStagesMask |= wbit;
		}
	}
	if (mvkOccupancyObsArmed() && (elidedMask || waitedMask)) {
		mvkLogOccupancyObs("FENCEPRUNE stage=%d elided=0x%x waited=0x%x\n", (int)stage, elidedMask, waitedMask);
	}
	fs.noteSelfWait(stage, origSelfWait, origSelfExtra);
	if (fs.needsSlotRotation(stage, mvkOccupancyTestNoUnwaitedSlotRotation())) {
		bool needsPreWait = false;
		int nextReuse = fs.chooseNextUpdateSlot(stage, &needsPreWait);
		if (needsPreWait) {
			[mtlEncoder waitForFence:mvkQueue->getFence(stage, nextReuse)];
			fs.noteSelfWait(stage, nextReuse);
		}
	}
}
void MVKCommandEncoder::barrierWait(MVKBarrierStage stage, id<MTLAccelerationStructureCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	if ( !mvkQueue ) return;
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		_encoderWaitedStagesMask = 0; _encoderVertexWaitedStagesMask = 0; _encoderObjectMeshWaitedStagesMask = 0;
	}
	auto& fs = _pEncodingContext->fenceSlots;
	const int origSelfWait = fs.wait[stage][stage];
	const uint64_t origSelfExtra = fs.waitExtra[stage][stage];
	const uint32_t coveredByMid = getDevice()->isOccupancyTestNoTransitiveFencePrune() ? 0u : fs.computeTransitiveCoveredMask(stage);
	uint32_t elidedMask = 0u, waitedMask = 0u;
	for (int i = 0; i < kMVKBarrierStageCount; i++) {
		auto fenceIndex = _pEncodingContext->fenceSlots.wait[stage][i];
		uint64_t extra = _pEncodingContext->fenceSlots.waitExtra[stage][i];
		const uint64_t slotMask = ((fenceIndex >= 0) ? (1ull << fenceIndex) : 0ull) | extra;
		const bool pruned = (fenceIndex >= 0) && (fenceIndex == fs.update[i]) && (extra == 0ull) &&
		                    (((coveredByMid >> i) & 1u) != 0u);
		if (pruned) {
			_pEncodingContext->fenceSlots.wait[stage][i] = -1;
			elidedMask |= (1u << i);
		} else {
			if (fenceIndex >= 0) {
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, fenceIndex)];
				waitedMask |= (1u << i);
			}
			uint64_t remExtra = extra;
			while (remExtra) {
				int slot = __builtin_ctzll(remExtra);
				remExtra &= (remExtra - 1);
				[mtlEncoder waitForFence:mvkQueue->getFence((MVKBarrierStage)i, slot)];
				waitedMask |= (1u << i);
			}
			if (stage != kMVKBarrierStageCompute && i == kMVKBarrierStageCompute && slotMask != 0ull) {
				_pEncodingContext->crossStageWaitedComputeSlots |= slotMask;
			}
		}
		if (fenceIndex >= 0 || extra != 0) {
			fs.waitedInCurrentEncoder[stage] |= (1u << i);
		}
		const bool hasLive = (fs.update[i] > 0) || (fs.update[i] == 0 && (fs.unwaitedStages & (1u << i)));
		const bool coversLive = hasLive && (fenceIndex == fs.update[i] || ((extra >> fs.update[i]) & 1ull));
		if (slotMask != 0ull) {
			_pEncodingContext->noteEncoderWait(stage, i, slotMask, coversLive);
		}
		if (coversLive) {
			uint32_t wbit = (1u << i) | fs.transitiveWaitedBy[i];
			_encoderWaitedStagesMask |= wbit; _encoderVertexWaitedStagesMask |= wbit; _encoderObjectMeshWaitedStagesMask |= wbit;
		}
	}
	if (mvkOccupancyObsArmed() && (elidedMask || waitedMask)) {
		mvkLogOccupancyObs("FENCEPRUNE stage=%d elided=0x%x waited=0x%x\n", (int)stage, elidedMask, waitedMask);
	}
	fs.noteSelfWait(stage, origSelfWait, origSelfExtra);
	if (fs.needsSlotRotation(stage, mvkOccupancyTestNoUnwaitedSlotRotation())) {
		bool needsPreWait = false;
		int nextReuse = fs.chooseNextUpdateSlot(stage, &needsPreWait);
		if (needsPreWait) {
			[mtlEncoder waitForFence:mvkQueue->getFence(stage, nextReuse)];
			fs.noteSelfWait(stage, nextReuse);
		}
	}
}
void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages afterStages) {
	if (!getDevice()->barriersUseFences()) return;
	auto fence = getBarrierStageFence(stage);
	if (fence) { [mtlEncoder updateFence:fence afterStages:afterStages]; }
	auto& fs = _pEncodingContext->fenceSlots;
	uint32_t srcMask = _encoderWaitedStagesMask;
	if (stage == kMVKBarrierStageVertex) { srcMask = _encoderVertexWaitedStagesMask; }
	else if (stage == kMVKBarrierStageObjectMesh) { srcMask = _encoderObjectMeshWaitedStagesMask; }
	uint32_t waited = srcMask & ~(1u << stage);
	fs.transitiveWaitedBy[stage] = waited;
	_pEncodingContext->commitEncoderUpdate(stage,
										   _mtlRenderEncoder && _mtlRenderEncoderHasVertexWork,
										   _mtlRenderEncoder && _mtlRenderEncoderHasObjectMeshWork);
	fs.unwaitedStages = (fs.unwaitedStages & ~waited) | (1u << stage);
	fs.subsumedByUpdate[stage] |= fs.waitedInCurrentEncoder[stage];
	fs.waitedInCurrentEncoder[stage] = 0;
	fs.selfWaitedInCurrentEncoder[stage] = 0;
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		_encoderWaitedStagesMask = 0; _encoderVertexWaitedStagesMask = 0; _encoderObjectMeshWaitedStagesMask = 0;
	}
}
void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	auto fence = getBarrierStageFence(stage);
	if (fence) { [mtlEncoder updateFence:fence]; }
	auto& fs = _pEncodingContext->fenceSlots;
	uint32_t waited = _encoderWaitedStagesMask & ~(1u << stage);
	fs.transitiveWaitedBy[stage] = waited;
	_pEncodingContext->commitEncoderUpdate(stage);
	fs.unwaitedStages = (fs.unwaitedStages & ~waited) | (1u << stage);
	fs.subsumedByUpdate[stage] |= fs.waitedInCurrentEncoder[stage];
	fs.waitedInCurrentEncoder[stage] = 0;
	fs.selfWaitedInCurrentEncoder[stage] = 0;
}
void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	auto fence = getBarrierStageFence(stage);
	if (fence) { [mtlEncoder updateFence:fence]; }
	auto& fs = _pEncodingContext->fenceSlots;
	uint32_t waited = _encoderWaitedStagesMask & ~(1u << stage);
	fs.transitiveWaitedBy[stage] = waited;
	_pEncodingContext->commitEncoderUpdate(stage);
	fs.unwaitedStages = (fs.unwaitedStages & ~waited) | (1u << stage);
	fs.subsumedByUpdate[stage] |= fs.waitedInCurrentEncoder[stage];
	fs.waitedInCurrentEncoder[stage] = 0;
	fs.selfWaitedInCurrentEncoder[stage] = 0;
}
void MVKCommandEncoder::barrierUpdate(MVKBarrierStage stage, id<MTLAccelerationStructureCommandEncoder> mtlEncoder) {
	if (!getDevice()->barriersUseFences()) return;
	auto fence = getBarrierStageFence(stage);
	if (fence) { [mtlEncoder updateFence:fence]; }
	auto& fs = _pEncodingContext->fenceSlots;
	uint32_t waited = _encoderWaitedStagesMask & ~(1u << stage);
	fs.transitiveWaitedBy[stage] = waited;
	_pEncodingContext->commitEncoderUpdate(stage);
	fs.unwaitedStages = (fs.unwaitedStages & ~waited) | (1u << stage);
	fs.subsumedByUpdate[stage] |= fs.waitedInCurrentEncoder[stage];
	fs.waitedInCurrentEncoder[stage] = 0;
	fs.selfWaitedInCurrentEncoder[stage] = 0;
}

id<MTLFence> MVKCommandEncoder::getBarrierStageFence(MVKBarrierStage stage) {
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	if ( !mvkQueue ) return nil;
	const int slot = _pEncodingContext->acquireBarrierUpdateSlot(stage, mvkOccupancyTestNoUnwaitedSlotRotation());
	return mvkQueue->getFence(stage, slot);
}

void MVKCommandEncoder::setBarrier(uint64_t sourceStageMask, uint64_t destStageMask) {
	auto &fenceSlots = _pEncodingContext->fenceSlots;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		if (!mvkIsAnyFlagEnabled(sourceStageMask, 1ull << i)) continue;

		const int srcUpd = fenceSlots.update[i];
		const uint64_t srcBit = (srcUpd >= 0) ? (1ull << srcUpd) : 0ull;
		const uint64_t dom = (srcUpd >= 0) ? fenceSlots.dominatedByUpdate[i] : 0ull;
		if (srcUpd >= 0 && (fenceSlots.subsumedByUpdate[i] & (1u << i)) != 0) {
			fenceSlots.wait[i][i] = -1;
			fenceSlots.waitExtra[i][i] = 0;
			fenceSlots.subsumedByUpdate[i] &= ~(1u << i);
		}

		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if (!mvkIsAnyFlagEnabled(destStageMask, 1ull << j)) continue;

			uint64_t prevMask = fenceSlots.waitExtra[j][i] | ((fenceSlots.wait[j][i] >= 0) ? (1ull << fenceSlots.wait[j][i]) : 0ull);
			uint64_t newMask = (srcUpd >= 0) ? (fenceSlots.pendingByPair[j][i] | srcBit) : 0ull;
			uint64_t merged = (prevMask | newMask) & ~dom;
			int chosen = (srcUpd >= 0) ? srcUpd : fenceSlots.wait[j][i];
			fenceSlots.wait[j][i] = chosen;
			fenceSlots.waitExtra[j][i] = (chosen >= 0) ? (merged & ~(1ull << chosen)) : 0ull;
			if (newMask != 0) {
				fenceSlots.subsumedByUpdate[j] &= ~(1u << i);
				fenceSlots.waitedInCurrentEncoder[j] &= ~(1u << i);
			}
			fenceSlots.pendingByPair[j][i] = 0;
		}

		uint64_t prevSelf = fenceSlots.waitExtra[i][i] | ((fenceSlots.wait[i][i] >= 0) ? (1ull << fenceSlots.wait[i][i]) : 0ull);
		uint64_t newSelf = (srcUpd >= 0) ? (fenceSlots.pendingByPair[i][i] | srcBit) : 0ull;
		uint64_t mergedSelf = (prevSelf | newSelf) & ~dom;
		int chosenSelf = (srcUpd >= 0) ? srcUpd : fenceSlots.wait[i][i];
		fenceSlots.wait[i][i] = chosenSelf;
		fenceSlots.waitExtra[i][i] = (chosenSelf >= 0) ? (mergedSelf & ~(1ull << chosenSelf)) : 0ull;
		fenceSlots.pendingByPair[i][i] = 0;
		if (chosenSelf >= 0 && chosenSelf == srcUpd) {
			fenceSlots.retireSubsumedWaitsForStage(i, (1ull << i) | (mvkIsAnyFlagEnabled(destStageMask, 1ull << i) ? sourceStageMask : 0ull));
		}
		mvkEnableFlags(fenceSlots.updateDirtyBits, 1 << i);
		mvkDisableFlags(fenceSlots.crossSubmitRotateMask, 1u << i);
	}
}

// Lightweight non-TEST observation flag logging consolidated barrier stage masks and scope emission.
static bool mvkBarConsObsScope() {
	static const bool on = mvkTestKnobOn(getenv("MVK_BARCONS_OBS_SCOPE"));
	return on;
}

void MVKCommandEncoder::consolidateComputeBarrier(MTLBarrierScope scope, uint64_t srcStages, uint64_t dstStages,
												  const uint8_t dstBySrc[kMVKBarrierStageCount]) {
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	const uint64_t inEncoderSrcMask = inEncoderComputeBarrierSrcMask();
	uint64_t xStageSrc = srcStages & ~inEncoderSrcMask;
	auto &fenceSlots = _pEncodingContext->fenceSlots;
	for (int i = 0; xStageSrc && i < kMVKBarrierStageCount; ++i) {
		if ( !mvkIsAnyFlagEnabled(xStageSrc, 1ull << i) || !mvkQueue ) { continue; }
		xStageSrc &= ~(1ull << i);
		const uint64_t uncovered = _pEncodingContext->collectUncoveredProducerSlots(
			kMVKBarrierStageCompute, i, static_cast<uint64_t>(dstBySrc[i] & kMVKPendingBarrierDstMask));
		if (uncovered != 0ull) {
			uint64_t rem = uncovered;
			while (rem) {
				int slot = __builtin_ctzll(rem);
				rem &= (rem - 1);
				[_mtlComputeEncoder waitForFence: mvkQueue->getFence((MVKBarrierStage)i, slot)];
			}
			const bool hasLive = (fenceSlots.update[i] > 0) ||
								 (fenceSlots.update[i] == 0 && ((fenceSlots.unwaitedStages & (1u << i)) != 0));
			const bool coversLive = hasLive && (((uncovered >> fenceSlots.update[i]) & 1ull) != 0);
			_pEncodingContext->noteEncoderWait(kMVKBarrierStageCompute, i, uncovered, coversLive);
			if (coversLive) {
				const uint32_t wbit = (1u << i) | fenceSlots.transitiveWaitedBy[i];
				_encoderWaitedStagesMask |= wbit;
				_encoderVertexWaitedStagesMask |= wbit;
				_encoderObjectMeshWaitedStagesMask |= wbit;
			}
		}
	}
	const bool emitScopeBarrier = (srcStages != 0) && mvkIsAnyFlagEnabled(dstStages, 1ull << kMVKBarrierStageCompute);
	if (emitScopeBarrier) {
		if (liveComputeEncoderIsConcurrent() && !concurrentTestNoScopeWidening()) {
			scope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
		}
		[_mtlComputeEncoder memoryBarrierWithScope: scope];
		_pendingInEncoderCopyBarrierScope &= ~static_cast<uint8_t>(scope);
	} else if (srcStages != 0 && mvkIsAnyFlagEnabled(dstStages, 1ull << kMVKBarrierStageCopy)) {
		const MTLBarrierScope copyScope = (_mtlComputeEncoderIsConcurrent && !concurrentTestNoScopeWidening())
			? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
			: scope;
		_pendingInEncoderCopyBarrierScope |= static_cast<uint8_t>(copyScope & (MTLBarrierScopeBuffers | MTLBarrierScopeTextures));
	}
	if (mvkBarConsObsScope()) {
		fprintf(stderr, "BARCONS_SCOPE src=0x%llx dst=0x%llx emitted=%d scope=%u\n",
				(unsigned long long)srcStages, (unsigned long long)dstStages, emitScopeBarrier ? 1 : 0, (unsigned)scope);
		fflush(stderr);
	}
	if (srcStages != 0) {
		for (int s = 0; s < kMVKBarrierStageCount; ++s) {
			if (dstBySrc[s] != 0u) {
				recordPendingBarrier(1ull << s, static_cast<uint64_t>(dstBySrc[s] & kMVKPendingBarrierDstMask));
			}
		}
	}
}


#pragma mark Compute-barrier consolidation (MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS)

// Read via getenv, deliberately NOT getMVKConfig(): a config snapshot is taken at a
// different time than encode, and a stats knob that reads the wrong snapshot silently
// measures nothing.
bool MVKCommandEncoder::barrierStatsEnabled() {
	static const bool enabled = [] {
		const char* s = getenv("MVK_DEBUG_BARRIER_STATS");
		return s && strtol(s, nullptr, 0) != 0;
	}();
	return enabled;
}

void MVKCommandEncoder::noteBarrierSrcMask(uint64_t srcStageMask) {
	if ( !barrierStatsEnabled() ) { return; }
	if (srcStageMask < std::size(_barrierStats.srcMaskHist)) {
		_barrierStats.srcMaskHist[srcStageMask]++;
	}
	_barrierStatsCmdSrcMasks.push_back(srcStageMask);	// consumed by the next eval call
}

bool MVKCommandEncoder::evalComputeBarrierConsolidation(bool typesEligible,
														bool hostFree,
														bool srcAllCompute,
														uint64_t totalSrcStages,
														uint64_t totalDstStages,
														const uint8_t dstBySrc[kMVKBarrierStageCount]) {
	// consolidation predicates. predicate (the knob) is applied separately below so the stats answer the initial
	// question "how many barriers WOULD consolidate" even on a knob-OFF leg.
	const bool e[9] = {
		/* fences     */ getDevice()->barriersUseFences(),
		/* noRender   */ !_mtlRenderEncoder,
		/* noSerialF  */ !_device->getEncoderSerialFence(),
		/* hasCompute */ _mtlComputeEncoder != nil,
		/* isCompute  */ commandUseToBarrierStage(_mtlComputeEncoderUse) == kMVKBarrierStageCompute,
		/* fencedPrev */ (barConsTestE7PerCB() ? !_unfencedPriorCompute : mvkAreAllFlagsEnabled(_pEncodingContext->fenceSlots.updateDirtyBits, 1 << kMVKBarrierStageCompute)),
		/* typesOK    */ typesEligible,
		/* srcCompute */ srcAllCompute,
		/* hostFree   */ hostFree,
	};
	bool eligible = true;
	for (uint32_t i = 0; i < std::size(e); i++) { eligible = eligible && e[i]; }

	if (barrierStatsEnabled()) {
		_barrierStats.barriers++;
		if (eligible) { _barrierStats.eligible++; }
		for (uint32_t i = 0; i < std::size(e); i++) { if ( !e[i] ) { _barrierStats.inelig[i]++; } }

		// v2: exact failure set, as a bitmask over predicate..predicate (e[3..8] -> bits 0..5). predicate
		// are constant inside this branch and excluded so the combo space stays 64 wide.
		if ( !eligible ) {
			uint32_t combo = 0;
			for (uint32_t i = 3; i < std::size(e); i++) { if ( !e[i] ) { combo |= 1u << (i - 3); } }
			_barrierStats.comboHist[combo]++;
			// predicate-only failures are exactly what the extension would convert; record
			// which source masks it must admit to do so.
			if (combo == (1u << 4)) {
				for (uint64_t m : _barrierStatsCmdSrcMasks) {
					if (m < std::size(_barrierStats.srcE9onlyHist)) { _barrierStats.srcE9onlyHist[m]++; }
				}
			}
		}
	}
	_barrierStatsCmdSrcMasks.clear();

	// Keep the compute-only source tally separate so cross-stage eligibility is a second
	// verdict over the same predicates without requiring all sources to be compute:
	// consolidateComputeBarrier() encodes the cross-stage fence waits the split would
	// otherwise provide. All other predicates (including barrier-type eligibility) still apply.
	if (eligible && getMVKConfig().consolidateComputeBarriers) { return true; }

	// The extension is strictly ADDITIVE: it only ever admits barriers the shipped rules
	// REJECTED, and only because of predicate. Without the !eligible guard, xstage=1 with
	// consolidateComputeBarriers=0 would also consolidate the pure-compute population —
	// i.e. the knob would silently subsume the base one, and anybody using that pair as an
	// A/B control would measure the base path's effect and attribute it here.
	if (eligible) { return false; }
	static constexpr uint32_t kE9Index = 7;		// e[] holds predicate..predicate, so predicate is index 7. Named
	static_assert(kE9Index == 9 - 2, "e[] is indexed E(n)-2; keep kE9Index in step");
	bool blockedOnlyByE9 = true;				// because the two neighbouring loops derive
	for (uint32_t i = 0; i < std::size(e); i++) {	// predicate names arithmetically (i+2, i-3),
		if (i == kE9Index) { continue; }			// so a bare index 7 cannot silently drift onto an adjacent predicate
		blockedOnlyByE9 = blockedOnlyByE9 && e[i];	// if a predicate is ever inserted.
	}
	if ( !blockedOnlyByE9 ) { return false; }
	if (totalSrcStages == 0ull) { return false; }

	// when all unfenced Copy work in the submission lives inside this open compute
	// encoder (inlined vkCmdCopyBuffer / vkCmdResetQueryPool) and no unfenced closed Copy
	// encoder exists (updateDirtyBits[Copy] == 1), a Copy-sourced barrier folds without split.
	if (getMVKConfig().consolidateComputeBarriers && canConsolidateInlinedCopyBarrier(totalSrcStages)) {
		return true;
	}

	// Subsumed-XStage compute barrier consolidation under consolidateComputeBarriers.
	// Admits cross-stage barriers whose non-in-encoder producer slots were already waited
	// (directly or transitively) by this live compute encoder, guarded so active in-encoder
	// producers releasing only to graphics/AS stages still split promptly.
	const uint64_t inEncSrc = inEncoderComputeBarrierSrcMask();
	if (getMVKConfig().consolidateComputeBarriers != VK_FALSE &&
	    !_device->isBarConsTestNoSubsumedXStage()) {
		const bool targetsComputeOrCopy =
			subsumedXStageTargetsComputeOrCopy(inEncSrc & totalSrcStages, totalDstStages, dstBySrc);
		if (targetsComputeOrCopy && areXStageSourcesSubsumedByLiveCompute(totalSrcStages, dstBySrc)) {
			return true;
		}
	}

	if (getMVKConfig().consolidateXStageBarriers == VK_FALSE) { return false; }
	// If the live compute encoder already carries a non-in-encoder source stage (e.g. inlined Copy
	// whose updateDirtyBits[Copy] == 0 from a prior unfenced Blit encoder), refuse xstage
	// consolidation so we never wait+update the same slot without noteSelfWait.
	const uint64_t xStageSrc = totalSrcStages & ~inEncSrc;
	if ((_mtlComputeEncoderStageMask & static_cast<uint32_t>(xStageSrc)) != 0u) {
		return false;
	}
	return true;
}

// One greppable line per command-buffer encode pass. Goes to stderr rather than the MVK
// log so it survives MVK_CONFIG_LOG_LEVEL=1 (bulk CTS runs) and lands in the external loader
// log for an in-game leg. Silent unless MVK_DEBUG_BARRIER_STATS is armed.
void MVKCommandEncoder::reportBarrierStats() {
	if ( !barrierStatsEnabled() ) { return; }
	auto& st = _barrierStats;
	if ( !st.computeEncoderOpens && !st.barriers ) { return; }

	char line[1536];
	int n = snprintf(line, sizeof(line),
					 "BSTAT pid=%d dev=%p pres=%llu cb=%p knob=%d enc=%u bar=%u elig=%u",
					 (int)getpid(), (void*)getDevice(),
					 (unsigned long long)mvkDelayLeverPresentCount(),
					 (void*)_cmdBuffer, (int)(getMVKConfig().consolidateComputeBarriers ? 1 : 0),
					 st.computeEncoderOpens, st.barriers, st.eligible);
	for (uint32_t i = 0; i < std::size(st.inelig) && n > 0 && n < (int)sizeof(line); i++) {
		if (st.inelig[i]) {
			n += snprintf(line + n, sizeof(line) - n, " inelig[E%u]=%u", i + 2, st.inelig[i]);
		}
	}
	for (uint32_t m = 0; m < std::size(st.srcMaskHist) && n > 0 && n < (int)sizeof(line); m++) {
		if (st.srcMaskHist[m]) {
			n += snprintf(line + n, sizeof(line) - n, " src[0x%02x]=%u", m, st.srcMaskHist[m]);
		}
	}
	// combo bit i = dynamic predicate i failed; combo[0x10] alone = "compute-only source was the only blocker".
	for (uint32_t c = 0; c < std::size(st.comboHist) && n > 0 && n < (int)sizeof(line); c++) {
		if (st.comboHist[c]) {
			n += snprintf(line + n, sizeof(line) - n, " combo[0x%02x]=%u", c, st.comboHist[c]);
		}
	}
	for (uint32_t m = 0; m < std::size(st.srcE9onlyHist) && n > 0 && n < (int)sizeof(line); m++) {
		if (st.srcE9onlyHist[m]) {
			n += snprintf(line + n, sizeof(line) - n, " srcE9[0x%02x]=%u", m, st.srcE9onlyHist[m]);
		}
	}
	fprintf(stderr, "%s\n", line);
}

static bool mvkOccupancyTestNoRawRenderBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_RAW_RENDER_BARRIER")); }();
	return on;
#else
	return false;
#endif
}

void MVKCommandEncoder::encodeSparseResourceStateBarrier(id<MTLCommandEncoder> activeEnc, uint32_t kindIdx) {
#if MVK_XCODE_26 && !MVK_OS_SIMULATOR
	if (activeEnc && _device->getPhysicalDevice()->getMetalFeatures()->placementSparse &&
		!mvkSparseTestNoResourceStateBarrier()) {
		uint64_t rsEpoch = _device->getSparseResourceStateEpoch();
		if (rsEpoch > 0 && _pEncodingContext && _pEncodingContext->mvkQueue &&
			_pEncodingContext->mvkQueue->consumeSparseResourceStateBarrier(kindIdx, rsEpoch)) {
			if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
				if ([activeEnc respondsToSelector: @selector(barrierAfterQueueStages:beforeStages:)]) {
					[activeEnc barrierAfterQueueStages: MTLStageResourceState beforeStages: MTLStageAll];
				}
			}
		}
	}
#else
	(void)activeEnc;
	(void)kindIdx;
#endif
}

void MVKCommandEncoder::beginRawRenderPassBarriers(id<MTLRenderCommandEncoder> mtlRendEnc, MVKBarrierStage stage) {
	if (!mtlRendEnc) { return; }
	const bool noRaw = mvkOccupancyTestNoRawRenderBarrier();
	mvkLogOccupancyObs("raw_render_barrier=%d\n", noRaw ? 0 : 1);
	if (noRaw) { return; }
	encodeSparseResourceStateBarrier(mtlRendEnc, 0);
	if (id<MTLFence> serialFence = _device->getEncoderSerialFence()) {
		[mtlRendEnc waitForFence:serialFence beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
	}
	barrierWait(stage, mtlRendEnc, MTLRenderStageFragment);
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
	if (!mtlRendEnc || mvkOccupancyTestNoRawRenderBarrier()) { return; }
	if (_cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback()) {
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
	{
		id<MTLCommandEncoder> activeEnc = nil;
		uint32_t kindIdx = 0;
		if (_mtlRenderEncoder) { activeEnc = _mtlRenderEncoder; kindIdx = 0; }
		else if (_mtlComputeEncoder) { activeEnc = _mtlComputeEncoder; kindIdx = 1; }
		else if (_mtlBlitEncoder) { activeEnc = _mtlBlitEncoder; kindIdx = 2; }
		else if (_mtlAccelerationStructureEncoder) { activeEnc = _mtlAccelerationStructureEncoder; kindIdx = 3; }
		encodeSparseResourceStateBarrier(activeEnc, kindIdx);
	}

	// MVK_CONFIG_FORCE_ENCODER_SERIALIZATION: chain every encoder through one fence
	// (wait here, update in encodeBarrierUpdates). The fence exists only when the knob
	// was on at device creation. Additive to the matrix waits below, never a replacement.
	_encoderWaitedStagesMask = 0;
	_encoderVertexWaitedStagesMask = 0;
	_encoderObjectMeshWaitedStagesMask = 0;
	if (id<MTLFence> serialFence = _device->getEncoderSerialFence()) {
		if (_mtlRenderEncoder)                 [_mtlRenderEncoder waitForFence:serialFence beforeStages:getPreFragmentMTLRenderStages()];
		if (_mtlComputeEncoder)                [_mtlComputeEncoder waitForFence:serialFence];
		if (_mtlBlitEncoder)                   [_mtlBlitEncoder waitForFence:serialFence];
		if (_mtlAccelerationStructureEncoder)  [_mtlAccelerationStructureEncoder waitForFence:serialFence];
		uint32_t unwaited = _pEncodingContext->fenceSlots.unwaitedStages;
		_encoderWaitedStagesMask |= unwaited;
		_encoderVertexWaitedStagesMask |= unwaited;
		_encoderObjectMeshWaitedStagesMask |= unwaited;
	}
	if (_mtlRenderEncoder) {
		[_mtlRenderEncoder insertDebugSignpost:@"Encoding waits"];
		barrierWait(kMVKBarrierStageVertex, _mtlRenderEncoder, MTLRenderStageVertex);
		if (_subpassMayHaveObjectMeshWork) {
			barrierWait(kMVKBarrierStageObjectMesh, _mtlRenderEncoder, MTLRenderStageObject | MTLRenderStageMesh);
		}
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
	if (_mtlAccelerationStructureEncoder) {
		auto stage = commandUseToBarrierStage(use);
		if (stage != kMVKBarrierStageNone) {
			barrierWait(stage, _mtlAccelerationStructureEncoder);
		}
	}
}

void MVKCommandEncoder::encodeBarrierUpdates() {
	// MVK_CONFIG_FORCE_ENCODER_SERIALIZATION: the update side of the serialization chain.
	// Fragment afterStages = "all rendering work completed", strictly after every render stage.
	if (id<MTLFence> serialFence = _device->getEncoderSerialFence()) {
		if (_mtlRenderEncoder)                 [_mtlRenderEncoder updateFence:serialFence afterStages:MTLRenderStageFragment];
		if (_mtlComputeEncoder)                [_mtlComputeEncoder updateFence:serialFence];
		if (_mtlBlitEncoder)                   [_mtlBlitEncoder updateFence:serialFence];
		if (_mtlAccelerationStructureEncoder)  [_mtlAccelerationStructureEncoder updateFence:serialFence];
	}
	// Keep `barrierUpdate(..., _mtlRenderEncoder, ...)` directly inside encodeBarrierUpdates for AS/render barrier coverage.
	if (_mtlRenderEncoder) {
		if (_mtlRenderEncoderHasVertexWork) {
			barrierUpdate(kMVKBarrierStageVertex, _mtlRenderEncoder, MTLRenderStageVertex);
		} else {
			_pEncodingContext->clearEncoderStageState(kMVKBarrierStageVertex);
		}
		if (_mtlRenderEncoderHasObjectMeshWork) {
			barrierUpdate(kMVKBarrierStageObjectMesh, _mtlRenderEncoder, MTLRenderStageObject | MTLRenderStageMesh);
		} else {
			_pEncodingContext->clearEncoderStageState(kMVKBarrierStageObjectMesh);
		}
		if (_mtlRenderEncoderHasVertexWork) {
			_encoderWaitedStagesMask |= (1u << kMVKBarrierStageVertex) | _pEncodingContext->fenceSlots.transitiveWaitedBy[kMVKBarrierStageVertex];
		}
		if (_mtlRenderEncoderHasObjectMeshWork) {
			_encoderWaitedStagesMask |= (1u << kMVKBarrierStageObjectMesh) | _pEncodingContext->fenceSlots.transitiveWaitedBy[kMVKBarrierStageObjectMesh];
		}
		barrierUpdate(kMVKBarrierStageFragment, _mtlRenderEncoder, MTLRenderStageFragment);
	}

	// a reused encoder updates the fence of EVERY stage it served, not only its last use's; a barrier
	// from an earlier use's stage otherwise waits a slot nothing updates. REUSE_LAST_STAGE restores.
	if (_mtlComputeEncoder) {
		uint32_t m = reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlComputeEncoderUse) : _mtlComputeEncoderStageMask;
		_encoderWaitedStagesMask &= ~m;
		for (int s = 0; s < kMVKBarrierStageCount; s++) {
			if ((m >> s) & 1u) {
				barrierUpdate((MVKBarrierStage)s, _mtlComputeEncoder);
			}
		}
	}

	if (_mtlBlitEncoder) {
		uint32_t m = reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlBlitEncoderUse) : _mtlBlitEncoderStageMask;
		_encoderWaitedStagesMask &= ~m;
		for (int s = 0; s < kMVKBarrierStageCount; s++) {
			if ((m >> s) & 1u) {
				barrierUpdate((MVKBarrierStage)s, _mtlBlitEncoder);
			}
		}
	}

	if (_mtlAccelerationStructureEncoder) {
		MVKBarrierStage stage = commandUseToBarrierStage(_mtlAccelerationStructureEncoderUse);
		if (stage != kMVKBarrierStageNone) {
			barrierUpdate(stage, _mtlAccelerationStructureEncoder);
		}
	}
	_encoderWaitedStagesMask = 0;
	_encoderVertexWaitedStagesMask = 0;
	_encoderObjectMeshWaitedStagesMask = 0;
	_pEncodingContext->clearAllEncoderSubsumedSlots();
	journalEncoderClose();	// after the rotation above, so the journal names the slot actually updated
}


// Test knob (getenv-once; registered in tests).
//  MVK_RP_TEST_NO_ATTACHMENTLESS_LAYER_ELISION=1 disable attachmentless layer/empty-pass elision.
static bool mvkRPTestNoAttachmentlessLayerElision() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_RP_TEST_NO_ATTACHMENTLESS_LAYER_ELISION")); }();
	return on;
#else
	return false;
#endif
}

MVKCommandEncoder::MVKAttachmentlessPassDrawInfo
MVKCommandEncoder::analyzeSubpassDrawsForAttachmentlessPass(MVKCommandUse cmdUse) {
	if (mvkRPTestNoAttachmentlessLayerElision()) { return { true, true }; }
	MVKRenderSubpass* subpass = getSubpass();
	if (_cmdBuffer->_immediateCmdEncoder != nullptr ||
		_isEncodingSecondary ||
		(subpass && subpass->isMultiview()) ||
		!_currentEncodeCmd) {
		return { true, true };
	}

	const bool isPassStart = (cmdUse == kMVKCommandUseBeginRenderPass ||
							  cmdUse == kMVKCommandUseBeginRendering ||
							  cmdUse == kMVKCommandUseNextSubpass);
	MVKCommand* scan = isPassStart ? _currentEncodeCmd->_next : _currentEncodeCmd;
	MVKGraphicsPipeline* curGP = getGraphicsPipeline();
	bool hasDraws = false;
	bool sawEnd = false;
	for (; scan; scan = scan->_next) {
		const MVKCommandKind k = scan->getKind();
		if (k == kMVKCommandKindNextSubpass ||
			k == kMVKCommandKindEndRenderPass ||
			k == kMVKCommandKindEndRendering) {
			sawEnd = true;
			break;
		}
		if (k == kMVKCommandKindExecuteCommands) {
			return { true, true };
		}
		if (k == kMVKCommandKindBindGraphicsPipeline) {
			curGP = static_cast<MVKGraphicsPipeline*>(static_cast<MVKCmdBindGraphicsPipeline*>(scan)->getPipeline());
			continue;
		}
		if (scan->encodesMetalRenderDraw()) {
			hasDraws = true;
			if (!curGP || curGP->writesLayer()) {
				return { true, true };
			}
		}
	}
	if (!sawEnd) { return { true, true }; }
	return { hasDraws, false };
}

void MVKCommandEncoder::handleFailedMetalRenderPass(MVKCommandUse cmdUse, const char* reason,
													uint32_t rtW, uint32_t rtH, uint32_t rtLayers,
													uint32_t fbLayers, uint32_t samples, uint64_t tiles32,
													uint8_t rpFlags, size_t rollbackConsumedTSCount) {
	rollbackConsumedLookAheadTimestamps(rollbackConsumedTSCount);
	if (_pEncodingContext) {
		auto& fs = _pEncodingContext->faultSummary;
		fs.failedRenderEncoders++;
		fs.cbFlags |= kMVKCBSummaryHadOOM;
		if (tiles32 >= fs.peakRPTiles32) {
			fs.peakRPTiles32 = tiles32;
			fs.peakRPWidth = rtW;
			fs.peakRPHeight = rtH;
			fs.peakRPLayers = rtLayers;
			fs.peakRPFBLayers = fbLayers;
			fs.peakRPSamples = samples;
			fs.peakRPFlags = rpFlags;
			fs.peakRPCommandUse = (uint8_t)cmdUse;
		}
	}
	reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
				"Failed to begin Metal render pass (%s): %ux%u (rt_array_len=%u, fb_layers=%u, samples=%u, tiles32=%llu, flags=0x%x, use=%s).",
				reason ? reason : "unknown", rtW, rtH, rtLayers, fbLayers, samples,
				(unsigned long long)tiles32, (unsigned)rpFlags, mvkVkCommandName(cmdUse));
	_renderPassFailed = true;
	noteEncodingOutOfMemory();
	abortCoalescedRenderPassChain(false);
}

// Test knob (getenv-once; registered in tests).
//   MVK_RP_TEST_FORCE_NIL_RENDER_ENCODER=1  one-shot simulated nil renderCommandEncoderWithDescriptor:.
static bool mvkRPTestForceNilRenderEncoder() {
#if MVK_ENABLE_TEST_KNOBS
	static std::atomic<bool> armed{ mvkTestKnobOn(getenv("MVK_RP_TEST_FORCE_NIL_RENDER_ENCODER")) };
	return armed.exchange(false, std::memory_order_acq_rel);
#else
	return false;
#endif
}

void MVKCommandEncoder::handleFailedAuxRenderPass(MVKCommandUse cmdUse, const char* reason) {
	if (_pEncodingContext) {
		_pEncodingContext->faultSummary.failedRenderEncoders++;
		_pEncodingContext->faultSummary.cbFlags |= kMVKCBSummaryHadOOM;
	}
	reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
				"Failed to begin auxiliary Metal render pass (%s, use=%s).",
				reason ? reason : "unknown", mvkVkCommandName(cmdUse));
	noteEncodingOutOfMemory();
}

// Test knob (getenv-once; registered in tests).
//  MVK_RP_TEST_NO_TILE_VOLUME_GUARD=1 disable TBDR 64M-tile fail-closed guard.
static bool mvkRPTestNoTileVolumeGuard() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_RP_TEST_NO_TILE_VOLUME_GUARD")); }();
	return on;
#else
	return false;
#endif
}

// Creates _mtlRenderEncoder and marks cached render state as dirty so it will be set into the _mtlRenderEncoder.
void MVKCommandEncoder::beginMetalRenderPass(MVKCommandUse cmdUse, bool allowEndTimestampLookAhead) {

    endCurrentMetalEncoding();
	clearRODSPassState();
	if (cmdUse == kMVKCommandUseRestartSubpass && shouldSkipOOMPass()) { return; }
	if (!_mtlCmdBuffer) {
		handleFailedMetalRenderPass(cmdUse, "nil MTLCommandBuffer", 0, 0, 0, 0, 0, 0, 0, _consumedLookAheadTimestamps.size());
		return;
	}

	bool isRestart = cmdUse == kMVKCommandUseRestartSubpass;
	if (!isRestart) { _hasDeferredUntrackedDSResolve = false; }
	_passClearedDSAspectMask = 0;
	MVKRenderSubpass* subpass = getSubpass();
	const bool useUnifiedRP = subpass->usesUnifiedGroupLayout(isInUnfusedSubpassEncoder());
    MTLRenderPassDescriptor* mtlRPDesc = [MTLRenderPassDescriptor renderPassDescriptor];
	subpass->populateMTLRenderPassDescriptor(mtlRPDesc,
											 _multiviewPassIndex,
											 _pEncodingContext->getFramebuffer(),
											 _attachments.contents(),
											 _clearValues.contents(),
											 _isRenderingEntireAttachment,
											 isRestart,
											 isInUnfusedSubpassEncoder());
	_boundRenderPassMemorylessAttachmentMask = 0;
	_boundRenderPassResolveAttachmentMask = 0;
	uint32_t snapCaCnt = std::min(useUnifiedRP ? subpass->getUnifiedColorSlotCount() : subpass->getColorAttachmentCount(), kMVKMaxColorAttachmentMaskBits);
	for (uint32_t caIdx = 0; caIdx < snapCaCnt; ++caIdx) {
		MTLRenderPassColorAttachmentDescriptor* caDesc = mtlRPDesc.colorAttachments[caIdx];
		if (caDesc.texture && caDesc.texture.storageMode == MTLStorageModeMemoryless) {
			_boundRenderPassMemorylessAttachmentMask |= uint16_t(1u << caIdx);
		}
		if (caDesc.resolveTexture) {
			_boundRenderPassResolveAttachmentMask |= uint16_t(1u << caIdx);
		}
	}
	if (mtlRPDesc.depthAttachment.texture &&
		mtlRPDesc.depthAttachment.texture.storageMode == MTLStorageModeMemoryless) {
		_boundRenderPassMemorylessAttachmentMask |= uint16_t(1u << kMVKDepthAttachmentMaskBit);
	}
	if (mtlRPDesc.depthAttachment.resolveTexture) {
		_boundRenderPassResolveAttachmentMask |= uint16_t(1u << kMVKDepthAttachmentMaskBit);
	}
	if (mtlRPDesc.stencilAttachment.texture &&
		mtlRPDesc.stencilAttachment.texture.storageMode == MTLStorageModeMemoryless) {
		_boundRenderPassMemorylessAttachmentMask |= uint16_t(1u << kMVKStencilAttachmentMaskBit);
	}
	if (mtlRPDesc.stencilAttachment.resolveTexture) {
		_boundRenderPassResolveAttachmentMask |= uint16_t(1u << kMVKStencilAttachmentMaskBit);
	}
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
	const uint64_t raFullW = uint64_t(std::max(_renderArea.offset.x, 0)) + uint64_t(_renderArea.extent.width);
	const uint64_t raFullH = uint64_t(std::max(_renderArea.offset.y, 0)) + uint64_t(_renderArea.extent.height);
	uint32_t rtW = (uint32_t)std::clamp<uint64_t>(fbExtent.width ? std::min<uint64_t>(raFullW, fbExtent.width) : raFullW, 1ull, UINT32_MAX);
	uint32_t rtH = (uint32_t)std::clamp<uint64_t>(fbExtent.height ? std::min<uint64_t>(raFullH, fbExtent.height) : raFullH, 1ull, UINT32_MAX);
	mtlRPDesc.renderTargetWidth = rtW;
	mtlRPDesc.renderTargetHeight = rtH;
	uint32_t fbLayers = subpass->isMultiview()
		? subpass->getViewCountInMetalPass(_multiviewPassIndex)
		: getFramebufferLayerCount();
	uint32_t rtLayers = 0;
	if (_canUseLayeredRendering) {
		uint32_t renderTargetArrayLength = fbLayers;
		bool has3DColorAttachment = false;
		if (renderTargetArrayLength <= 1) {
			uint32_t caCnt = std::min(useUnifiedRP ? subpass->getUnifiedColorSlotCount() : subpass->getColorAttachmentCount(), 8u);
			for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
				uint32_t clrRPAttIdx = useUnifiedRP ? subpass->getUnifiedColorAttachmentIndex(caIdx) : subpass->getColorAttachmentIndex(caIdx);
				if (clrRPAttIdx == VK_ATTACHMENT_UNUSED || clrRPAttIdx >= _attachments.size()) { continue; }
				MVKImageView* attView = _attachments[clrRPAttIdx];
				if (attView && (attView->getMTLTextureType() == MTLTextureType3D ||
								(attView->getImage() && attView->getImage()->getImageType() == VK_IMAGE_TYPE_3D))) {
					id<MTLTexture> mtlTex = mtlRPDesc.colorAttachments[caIdx].texture;
					if (mtlTex && mtlTex.textureType == MTLTextureType3D) {
						has3DColorAttachment = true;
						break;
					}
				}
			}
		}
		// Metal does not allow layered render passes where a 3D color RT is bound with renderTargetArrayLength <= 1.
		if (!has3DColorAttachment || renderTargetArrayLength > 1) {
			mtlRPDesc.renderTargetArrayLength = renderTargetArrayLength;
			rtLayers = renderTargetArrayLength;
		}
	}
	const bool hasAttachments = mvkMTLRenderPassHasAttachments(mtlRPDesc, useUnifiedRP ? subpass->getUnifiedColorSlotCount() : subpass->getColorAttachmentCount());
	const uint32_t samples = hasAttachments
		? (uint32_t)mvkSampleCountFromVkSampleCountFlagBits(subpass->getSampleCount())
		: (uint32_t)std::max<NSUInteger>(mtlRPDesc.defaultRasterSampleCount, 1u);
	uint8_t rpFlags = 0;
	if (!hasAttachments) {
		rpFlags |= kMVKPeakRPAttachmentless;
		const MVKAttachmentlessPassDrawInfo drawInfo = analyzeSubpassDrawsForAttachmentlessPass(cmdUse);
		if (!drawInfo.hasDraws) {
			rtW = 1u;
			rtH = 1u;
			mtlRPDesc.renderTargetWidth = 1u;
			mtlRPDesc.renderTargetHeight = 1u;
			if (rtLayers > 0u) {
				mtlRPDesc.renderTargetArrayLength = 0u;
				rtLayers = 0u;
				rpFlags |= kMVKPeakRPElidedLayers;
			}
			rpFlags |= kMVKPeakRPEmptyCollapsed;
		} else if (!drawInfo.mayWriteLayer && rtLayers > 0u) {
			mtlRPDesc.renderTargetArrayLength = 0u;
			rtLayers = 0u;
			rpFlags |= kMVKPeakRPElidedLayers;
		}
	}
	if (subpass->isMultiview()) { rpFlags |= kMVKPeakRPMultiview; }
	const uint64_t effectiveLayers = std::max<uint64_t>(rtLayers, 1ull);
	const uint64_t tiles32 = ((uint64_t(rtW) + 31ull) >> 5) * ((uint64_t(rtH) + 31ull) >> 5) * effectiveLayers;
	static constexpr uint64_t kMVKWarnTBDRRenderPassTiles = 16ull * 1024ull * 1024ull;
	static constexpr uint64_t kMVKMaxTBDRRenderPassTiles  = 64ull * 1024ull * 1024ull;
	if (getMetalFeatures().tileBasedDeferredRendering && effectiveLayers > 1ull && !mvkRPTestNoTileVolumeGuard()) {
		if (tiles32 > kMVKMaxTBDRRenderPassTiles) {
			rpFlags |= kMVKPeakRPFailClosedTBDR;
			handleFailedMetalRenderPass(cmdUse, "TBDR tile volume exceeds Apple Silicon limit",
										rtW, rtH, rtLayers, fbLayers, samples, tiles32, rpFlags,
										_consumedLookAheadTimestamps.size());
			return;
		}
		if (tiles32 > kMVKWarnTBDRRenderPassTiles && !_device->exchangeWarnedLargeTBDRRenderPass()) {
			reportWarning(VK_SUCCESS, "Large TBDR render pass %ux%u (rt_array_len=%u, fb_layers=%u, tiles32=%llu, attless=%u, use=%s) may exhaust GPU tile/parameter memory.",
						  rtW, rtH, rtLayers, fbLayers, (unsigned long long)tiles32,
						  hasAttachments ? 0u : 1u, mvkVkCommandName(cmdUse));
		}
	}
	if (_pEncodingContext) {
		auto& fs = _pEncodingContext->faultSummary;
		if (tiles32 >= fs.peakRPTiles32) {
			fs.peakRPTiles32 = tiles32;
			fs.peakRPWidth = rtW;
			fs.peakRPHeight = rtH;
			fs.peakRPLayers = rtLayers;
			fs.peakRPFBLayers = fbLayers;
			fs.peakRPSamples = samples;
			fs.peakRPFlags = rpFlags;
			fs.peakRPCommandUse = (uint8_t)cmdUse;
		}
	}

	// If programmable sample positions are supported, set them into the render pass descriptor.
	// If no custom sample positions are established, size will be zero,
	// and Metal will default to using default sample postions.
	if (getMetalFeatures().programmableSamplePositions) {
		auto sampPosns = _state.updateSamplePositions();
		[mtlRPDesc setSamplePositions: sampPosns.data() count: sampPosns.size()];
	}

	_mtlRenderEncoderHasVertexWork = false;
	_mtlRenderEncoderHasObjectMeshWork = false;
	// Note (Fence-2): elide ObjectMesh waitForFence when neither this
	// subpass nor the device can execute Object/Mesh or GS->Mesh draws.
	{
		bool mayHaveObjectMesh = false;
		if (getDevice()->isOccupancyTestEagerObjectMeshWait() || _cmdBuffer->_immediateCmdEncoder) {
			mayHaveObjectMesh = true;
		} else if (getDevice()->hasObjectMeshPipelines()) {
			auto scanChainForObjectMesh = [&](MVKCommand* start, MVKCommand* coalescedEndCmd, uint32_t remInGroupNextSp = 0u) -> bool {
				const bool noSecWalk = mvkHoistTestNoSecondaryWalk();
				for (MVKCommand* scan = start; scan; scan = scan->_next) {
					MVKCommandKind k = scan->getKind();
					if (k == kMVKCommandKindNextSubpass) {
						if (remInGroupNextSp > 0u) {
							remInGroupNextSp--;
							continue;
						}
						return false;
					}
					if (k == kMVKCommandKindEndRenderPass ||
						(k == kMVKCommandKindEndRendering && (!coalescedEndCmd || scan == coalescedEndCmd))) {
						return false;
					}
					if (k == kMVKCommandKindExecuteCommands) {
						if (noSecWalk) { return true; }
						for (const MVKCommandBuffer* sb : scan->getSecondaryCommandBuffers()) {
							if (!sb || sb->mayBindObjectMeshPipeline()) { return true; }
						}
						continue;
					}
					if (k == kMVKCommandKindBindGraphicsPipeline) {
						auto* bp = static_cast<MVKCmdBindGraphicsPipeline*>(scan);
						auto* gp = static_cast<MVKGraphicsPipeline*>(bp->getPipeline());
						if (!gp || gp->isAnyMeshRasterPipeline()) { return true; }
					}
				}
				return false;
			};
			const MVKFusedSubpassGroup& omGrp = subpass->getFusedSubpassGroup();
			const uint32_t remInGroupNextSp = (useUnifiedRP && omGrp.usesFramebufferFetch && omGrp.lastSubpass > _renderSubpassIndex)
				? (omGrp.lastSubpass - _renderSubpassIndex)
				: 0u;
			MVKGraphicsPipeline* curGP = getGraphicsPipeline();
			if (curGP && curGP->isAnyMeshRasterPipeline()) {
				mayHaveObjectMesh = true;
			} else if (_isEncodingSecondary) {
				if (mvkHoistTestNoSecondaryWalk() || _remainingSecondaryCBsMayHaveObjectMesh) {
					mayHaveObjectMesh = true;
				} else {
					MVKCommand* outer = getOuterPrimaryEncodeCmd();
					mayHaveObjectMesh = (!_currentEncodeCmd) || scanChainForObjectMesh(_currentEncodeCmd->_next, nullptr) ||
										(!outer) || scanChainForObjectMesh(outer->_next, nullptr, remInGroupNextSp);
				}
			} else {
				MVKCommand* anchor = (cmdUse == kMVKCommandUseNextSubpass && _multiviewPassIndex > 0)
					? _lastMultiviewPassCmd
					: _currentEncodeCmd;
				mayHaveObjectMesh = (!anchor) || scanChainForObjectMesh(anchor->_next, getCoalescedEndCmd(), remInGroupNextSp);
			}
		}
		_subpassMayHaveObjectMeshWork = mayHaveObjectMesh;
		if (_subpassMayHaveObjectMeshWork && _pEncodingContext->fenceSlots.objectMeshWaitsOmitted) {
			// Dynamic 0->1 / 1->0->1 / IMMEDIATE_ENCODING safety: barriers/subpasses/events recorded
			// while _objectMeshPipelineCount == 0 omitted kMVKBarrierStageObjectMesh from broad flags,
			// whereas kMVKBarrierStageVertex always carried those flags. Seed ObjectMesh waits from
			// Vertex before journaling/waiting and clear stale subsumedByUpdate bits on any merged slot.
			auto& fs = _pEncodingContext->fenceSlots;
			for (int p = 0; p < kMVKBarrierStageCount; ++p) {
				uint64_t vMask = fs.waitExtra[kMVKBarrierStageVertex][p] |
								 ((fs.wait[kMVKBarrierStageVertex][p] >= 0) ? (1ull << fs.wait[kMVKBarrierStageVertex][p]) : 0ull);
				if (!vMask) { continue; }
				uint64_t omMask = fs.waitExtra[kMVKBarrierStageObjectMesh][p] |
								  ((fs.wait[kMVKBarrierStageObjectMesh][p] >= 0) ? (1ull << fs.wait[kMVKBarrierStageObjectMesh][p]) : 0ull);
				uint64_t merged = omMask | vMask;
				int chosen = (fs.wait[kMVKBarrierStageObjectMesh][p] >= 0)
					? fs.wait[kMVKBarrierStageObjectMesh][p]
					: ((fs.wait[kMVKBarrierStageVertex][p] >= 0) ? fs.wait[kMVKBarrierStageVertex][p] : __builtin_ctzll(merged));
				fs.wait[kMVKBarrierStageObjectMesh][p] = chosen;
				fs.waitExtra[kMVKBarrierStageObjectMesh][p] = (chosen >= 0) ? (merged & ~(1ull << chosen)) : 0ull;
				if (merged != omMask) {
					fs.subsumedByUpdate[kMVKBarrierStageObjectMesh] &= ~(1u << p);
				}
			}
			fs.objectMeshWaitsOmitted = false;
		}
		if (mvkOccupancyObsArmed()) {
			mvkLogOccupancyObs("OMWAIT elided=%d\n", _subpassMayHaveObjectMeshWork ? 0 : 1);
		}
	}
	if (_device->hasSparseAliasedResources()) {
		bool rpTouchesSparseAlias =
			((_boundDescSetSparseAliasMask[0] | _boundXfbAndIBSparseAliasMask) != 0u) ||
			(_boundVBSparseAliasMask != 0u) ||
			hasBoundDescriptorBuffers() ||
			_device->hasActiveSparseAliasedBDABuffers() ||
			(_pEncodingContext && _pEncodingContext->submissionHasPendingWait && _device->hasSparseAliasedBDAResources());
		if (!rpTouchesSparseAlias) {
			for (MVKImageView* attView : _attachments) {
				if (attView && attView->getImage() && attView->getImage()->isSparseAliased()) {
					rpTouchesSparseAlias = true;
					break;
				}
			}
		}
		if (rpTouchesSparseAlias) {
			noteSparseAliasResourceTouched();
			if (_pEncodingContext) { _pEncodingContext->activeCBHasUnsplitSparseAliasWrite = true; }
		}
	}
	const size_t prevConsumedTS = _consumedLookAheadTimestamps.size();
	if (_pEncodingContext && _pEncodingContext->rpCoalesce.coalescedEndCmd) {
		_pEncodingContext->rpCoalesce.prevConsumedTimestampCount = prevConsumedTS;
	}
	const bool hadOOMBeforeTS = _oomSkipRestOfPass;
	const bool allowCoalescedEndTS = !(_pEncodingContext && _pEncodingContext->rpCoalesce.disableEndTimestampLookAhead);
	attachStageTimestampsToRenderPassDescriptor(mtlRPDesc, allowEndTimestampLookAhead && allowCoalescedEndTS && !getSubpass()->isMultiview());
	if (!hadOOMBeforeTS && shouldSkipOOMPass()) {
		rollbackConsumedLookAheadTimestamps(prevConsumedTS);
		abortCoalescedRenderPassChain(false);
		return;
	}

	if (mvkRPTestForceNilRenderEncoder()) {
		_mtlRenderEncoder = nil;
	} else {
		_mtlRenderEncoder = [_mtlCmdBuffer renderCommandEncoderWithDescriptor: mtlRPDesc];
	}
	if (!_mtlRenderEncoder) { handleFailedMetalRenderPass(cmdUse, "renderCommandEncoderWithDescriptor returned nil", rtW, rtH, rtLayers, fbLayers, samples, tiles32, rpFlags, prevConsumedTS); return; }
	noteMTLEncoderOpened(kMVKEncoderCountRender);
	waitPendingStageCountersFence(_mtlRenderEncoder);
	retainIfImmediatelyEncoding(_mtlRenderEncoder);
	_cmdBuffer->setMetalObjectLabel(_mtlRenderEncoder, getMTLRenderCommandEncoderName(cmdUse));
	getState().beginGraphicsEncoding(getSampleCount());

	journalEncoder('R', cmdUse);
	encodeBarrierWaits(cmdUse);

	// We shouldn't clear the render area if we are restarting the Metal renderpass
	// separately from a Vulkan subpass, and we otherwise only need to clear render
	// area if we're not rendering to the entire attachment.
    if ( !isRestart && !_isRenderingEntireAttachment ) { clearRenderArea(cmdUse); }
}

void MVKCommandEncoder::setInternalRestartBarriers(uint64_t helperSrcMask) {
	if (!getDevice()->barriersUseFences()) { return; }
	const uint64_t dstAllRender = (1ull << kMVKBarrierStageVertex) |
	                              (1ull << kMVKBarrierStageObjectMesh) |
	                              (1ull << kMVKBarrierStageFragment);
	if (occupancyTestSerializeRestartFragment()) {
		// diagnostic hook (MVK_OCCUPANCY_TEST_SERIALIZE_RESTART_FRAGMENT=1):
		// restore Cartesian (V|OM|F|helper)->(V|OM|F) barrier that serializes Fragment -> V/OM.
		setBarrier(dstAllRender | helperSrcMask, dstAllRender);
	} else {
		// Order any active helper stages before all restarted render stages, and keep
		// prior render-pass attachment Store ordered before restarted Fragment Load without
		// stalling Vertex/ObjectMesh behind the prior pass's Fragment stage.
		if (helperSrcMask) {
			setBarrier(helperSrcMask, dstAllRender);
		}
		setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
	}
}

void MVKCommandEncoder::restartInternalMetalRenderPass() {
	if (shouldSkipOOMPass()) {
		endCurrentMetalEncoding();
		if (_coalescedPassRemaining > 0 || getCoalescedEndCmd() != nullptr) { abortCoalescedRenderPassChain(true); }
		flushDeferredCmdBufDebugOps();
		return;
	}
	if (getDevice()->barriersUseFences()) {
		uint64_t helperSrcMask = 0;
		if (_mtlComputeEncoder) {
			helperSrcMask |= reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlComputeEncoderUse) : _mtlComputeEncoderStageMask;
		}
		if (_mtlBlitEncoder) {
			helperSrcMask |= (1ull << kMVKBarrierStageCopy) |
			                 (reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlBlitEncoderUse) : _mtlBlitEncoderStageMask);
		}
		endCurrentMetalEncoding();
		setInternalRestartBarriers(helperSrcMask);
	} else {
		clearDeferredInPassBarrierPairs();
	}
	// Placed unconditionally OUTSIDE barriersUseFences() so UNTRACKED=0 and UNTRACKED=1 behave
	// identically on mid-chain and P_N restarts (sticky store override, timestamp rollback, debug flush).
	if (_coalescedPassRemaining > 0 || getCoalescedEndCmd() != nullptr) { abortCoalescedRenderPassChain(true); }
	flushDeferredCmdBufDebugOps();
	beginMetalRenderPass(kMVKCommandUseRestartSubpass, false);
}

__attribute__((always_inline))
inline void MVKCommandEncoder::syncSubpassEncoderModeFast() {
	if (__builtin_expect((_subpassModeFlags & kMVKSubpassModeNeedsSync) == 0u, 1)) { return; }
	if (__builtin_expect(shouldSkipOOMOrFailedRenderPass(), 0)) { return; }
	MVKGraphicsPipeline* gp = getGraphicsPipeline();
	if (__builtin_expect(!gp, 0)) { return; }
	_subpassModeFlags &= uint8_t(~kMVKSubpassModeNeedsSync);
	if (__builtin_expect((_subpassModeFlags & kMVKSubpassModePendingRODSChain) == 0u ||
						 !gp->fragmentMayWriteNonAttachmentMemory(), 1)) {
		if (isInDynamicLocalReadAttIdxMode()) {
			if (__builtin_expect(gp->usesLocalReadAttIdxOrder(), 1)) { return; }
		} else if (isInUnfusedSubpassEncoder()) {
			if (__builtin_expect(gp->requiresUnfusedSubpassSplit(), 1)) { return; }
		} else {
			if (__builtin_expect(!gp->requiresUnfusedSubpassSplit() &&
								 (!gp->usesLocalReadAttIdxOrder() || _coalescedPassRemaining > 0u || getCoalescedEndCmd() != nullptr), 1)) {
				return;
			}
		}
	}
	syncSubpassEncoderModeForBoundPipelineSlow(gp);
}

void MVKCommandEncoder::syncSubpassEncoderModeForBoundPipeline() {
	syncSubpassEncoderModeFast();
}

__attribute__((noinline))
void MVKCommandEncoder::syncSubpassEncoderModeForBoundPipelineSlow(MVKGraphicsPipeline* gp) {
	MVKRenderSubpass* subpass = getSubpass();
	if (!subpass) { return; }
	const bool needsRODSChainRestart = hasPendingRODSChainGuard() && gp->fragmentMayWriteNonAttachmentMemory();
	bool didRestart = false;
	if (!subpass->isDynamicRendering()) {
		if (subpass->getFusedSubpassGroup().usesFramebufferFetch &&
			gp->requiresUnfusedSubpassSplit() != isInUnfusedSubpassEncoder()) {
			if (_mtlRenderEncoder) { encodeStoreActions(true); }
			setInUnfusedSubpassEncoder(gp->requiresUnfusedSubpassSplit());
			if (_mtlRenderEncoder) {
				restartInternalMetalRenderPass();
				didRestart = true;
			}
		}
	} else if (_coalescedPassRemaining == 0u && getCoalescedEndCmd() == nullptr) {
		// Keep coalesced dynamic rendering chains cleanly disjoint from local-read mode switching.
		const bool wantAttIdx = gp->usesLocalReadAttIdxOrder() && subpass->canUseDynamicLocalReadAttIdxMode();
		if (wantAttIdx != isInDynamicLocalReadAttIdxMode()) {
			// When transitioning false -> true with no remapped dynamic color attachment locations,
			// the live Metal render encoder already matches exact identity attIdx order (e.g. after a
			// mid-chain coalesced abort or legacy dualSrc draw on identity slots), so flip in place.
			if (wantAttIdx && !subpass->hasSavedDynamicColorAttachmentLocations()) {
				setInDynamicLocalReadAttIdxMode(true);
			} else {
				if (_mtlRenderEncoder) { encodeStoreActions(true); }
				setInDynamicLocalReadAttIdxMode(wantAttIdx);
				if (!wantAttIdx) {
					// Always sync saved dynamic locations from the drawn pipeline (VUID-vkCmdDraw-None-09548)
					// so a prior speculative bind of a remapped pipeline cannot leave stale locations.
					subpass->recordDynamicColorAttachmentLocations(gp->getColorAttachmentLocations());
				}
				auto atts = _pEncodingContext->getFramebuffer()->getAttachments();
				subpass->applyDynamicColorAttachmentSlotMode(wantAttIdx, atts);
				if (_mtlRenderEncoder) {
					restartInternalMetalRenderPass();
					didRestart = true;
				}
			}
		}
	}
	if (needsRODSChainRestart && !didRestart && _mtlRenderEncoder) {
		encodeStoreActions(true);
		restartInternalMetalRenderPass();
	}
}

void MVKCommandEncoder::restartMetalRenderPassIfNeeded(bool syncBoundPipelineMode) {
	if (shouldSkipOOMOrFailedRenderPass()) { return; }
	if (syncBoundPipelineMode) {
		syncSubpassEncoderModeFast();
		if (shouldSkipOOMOrFailedRenderPass()) { return; }
	}
	if ( !_mtlRenderEncoder || _state.needsMetalRenderPassRestart() ) {
		encodeStoreActions(true);
		restartInternalMetalRenderPass();
	}
}

void MVKCommandEncoder::encodeStoreActions(bool storeOverride) {
	getSubpass()->encodeStoreActions(this,
									 _isRenderingEntireAttachment,
									 _attachments.contents(),
									 storeOverride,
									 isInUnfusedSubpassEncoder());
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
        case VK_PIPELINE_BIND_POINT_GRAPHICS: {
            auto* gfxPipeline = static_cast<MVKGraphicsPipeline*>(pipeline);
            _state.bindGraphicsPipeline(gfxPipeline);
            if (hasAnyDescriptorBufferSet() && gfxPipeline->getLayout() && gfxPipeline->getLayout()->hasPushDescriptor()) [[unlikely]] {
                clearDescriptorBufferSets(VK_PIPELINE_BIND_POINT_GRAPHICS, static_cast<uint32_t>(gfxPipeline->getLayout()->pushDescriptor()), 1u);
            }
            _drawSamplerLoweringSlot = MVKSamplerLoweringSlot::Primary;
            markSubpassModeNeedsSync();
            gfxPipeline->wasBound(this);
            break;
        }

        case VK_PIPELINE_BIND_POINT_COMPUTE: {
            auto* compPipeline = static_cast<MVKComputePipeline*>(pipeline);
            _state.bindComputePipeline(compPipeline);
            if (hasAnyDescriptorBufferSet() && compPipeline->getLayout() && compPipeline->getLayout()->hasPushDescriptor()) [[unlikely]] {
                clearDescriptorBufferSets(VK_PIPELINE_BIND_POINT_COMPUTE, static_cast<uint32_t>(compPipeline->getLayout()->pushDescriptor()), 1u);
            }
            break;
        }

        case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: {
            auto* rtPipeline = static_cast<MVKRayTracingPipeline*>(pipeline);
            _state.bindRayTracingPipeline(rtPipeline);
            if (hasAnyDescriptorBufferSet() && rtPipeline->getLayout() && rtPipeline->getLayout()->hasPushDescriptor()) [[unlikely]] {
                clearDescriptorBufferSets(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, static_cast<uint32_t>(rtPipeline->getLayout()->pushDescriptor()), 1u);
            }
            break;
        }

        default:
            break;
    }
}

MVKSamplerLoweringSlot MVKCommandEncoder::prepareSamplerLoweringPipeline() {
	MVKGraphicsPipeline* pipeline = getGraphicsPipeline();
	if (!pipeline) {
		_drawSamplerLoweringSlot = MVKSamplerLoweringSlot::Primary;
		return _drawSamplerLoweringSlot;
	}
	MVKDynamicSamplerLoweringReq dynReq = mvkComputeDynamicSamplerLoweringMask(pipeline, getVkGraphics()._descriptorSets);
	_drawSamplerLoweringSlot = pipeline->resolveSamplerLoweringSlot(dynReq);
	return _drawSamplerLoweringSlot;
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

// Attachment locations are changing. In attIdx local-read mode, record locations with 0 splits;
// in legacy mode, store attachments and close so the next draw reopens with permuted Metal slots.
void MVKCommandEncoder::updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs) {
	if (isDynamicRendering()) {
		auto* mvkSP = getSubpass();
		if (!mvkSP) { return; }
		if (isInDynamicLocalReadAttIdxMode()) {
			mvkSP->recordDynamicColorAttachmentLocations(colorAttLocs);
			markSubpassModeNeedsSync();
			return;
		}
		auto atts = _pEncodingContext->getFramebuffer()->getAttachments();
		if (mvkSP->isChangingColorAttachmentLocations(colorAttLocs, atts)) {
			if (_mtlRenderEncoder) {
				encodeStoreActions(true);
				endMetalRenderEncoding();
			}
			mvkSP->updateColorAttachmentLocations(colorAttLocs, atts);
		} else {
			mvkSP->recordDynamicColorAttachmentLocations(colorAttLocs);
		}
		markSubpassModeNeedsSync();
	}
}

// Input attachments are changing. In attIdx local-read mode, color input index changes stay in-encoder
// (0 splits) and only D/S input index changes split; legacy mode splits on any input index change.
void MVKCommandEncoder::updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
													 const uint32_t* pDepthInputAttachmentIndex,
													 const uint32_t* pStencilInputAttachmentIndex) {
	if (isDynamicRendering()) {
		auto* mvkSP = getSubpass();
		if (!mvkSP) { return; }
		if (isInDynamicLocalReadAttIdxMode()) {
			if (mvkSP->isChangingDynamicDSInputIndices(pDepthInputAttachmentIndex, pStencilInputAttachmentIndex)) {
				if (_mtlRenderEncoder) {
					encodeStoreActions(true);
					endMetalRenderEncoding();
				}
			}
			mvkSP->updateAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex);
			return;
		}
		if (_mtlRenderEncoder && mvkSP->isChangingAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex)) {
			encodeStoreActions(true);
			endMetalRenderEncoding();
			mvkSP->updateAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex);
		} else if (!_mtlRenderEncoder) {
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

bool MVKCommandEncoder::shouldForceFullStateReissue() {
	uint32_t every = mvkForceFullStateReissueEvery();
	if ( !every || ++_forceReissueTick < every ) { return false; }
	_forceReissueTick = 0;
	return true;
}

bool MVKCommandEncoder::isForceFullStateReissueArmed() const {
	return mvkForceFullStateReissueEvery() != 0;
}

void MVKCommandEncoder::finalizeDrawState(MVKGraphicsStage stage) {
    if (stage == kMVKGraphicsStageVertex) {
        // Must happen before switching encoders.
        encodeStoreActions(true);
    }
	if (stage == kMVKGraphicsStageRasterization) {
		observeDepthBounds();	// no-op unless MVK_DEPTHBOUNDS_OBS_FILE is set. Must run
								// HERE, not in the encoder-state depth-bounds block: that
								// block is gated on _metalFeatures.depthBoundsTest, which
								// is false below Apple10, so a counter there reads zero by
								// construction and would fake a kill.
		syncSubpassEncoderModeFast();
		if (shouldForceFullStateReissue() && _mtlRenderEncoder) {
			encodeStoreActions(true);
			restartInternalMetalRenderPass();
		}
		if (!_mtlRenderEncoder) { return; }
		prepareDraw();
		_occlusionQueryState.encode(_mtlRenderEncoder, this);
	} else {
		getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);
		if (shouldForceFullStateReissue()) {
			_state.mtlCompute().reset();
			_state.mtlShared().reset();
		}
		prepareRenderDispatch(stage);
	}
}

// Clears the render area of the framebuffer attachments.
void MVKCommandEncoder::clearRenderArea(MVKCommandUse cmdUse) {

	MVKClearAttachments clearAtts;
	getSubpass()->populateClearAttachments(clearAtts, _clearValues.contents(), isInUnfusedSubpassEncoder());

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
	_pendingInEncoderCopyBarrierScope = 0;
	getState().beginComputeEncoding();
}

void MVKCommandEncoder::finalizeDispatchState() {
	getMTLComputeEncoder(kMVKCommandUseDispatch);
	if (shouldForceFullStateReissue()) {
		_state.mtlCompute().reset();
		_state.mtlShared().reset();
	}
	prepareComputeDispatch();
}

void MVKCommandEncoder::endRendering() {
	if (_coalescedPassRemaining > 0u) {
		if (!_mtlRenderEncoder || _renderPassFailed || shouldSkipOOMPass()) {
			abortCoalescedRenderPassChain(true);
			endRenderpass();
			return;
		}
		_inCoalescedRenderGap = true;
		return;
	}
	endRenderpass();
}

void MVKCommandEncoder::endRenderpass() {
	if (hasMoreMultiviewPasses() && !shouldSkipOOMPass()) {
		beginNextMultiviewPass();
		return;
	}

	encodeStoreActions(_coalescedChainAbortedNeedsStore);
	endMetalRenderEncoding(true);
	flushDeferredCmdBufDebugOps();
	resetCoalescedRenderPassState();
	_subpassModeFlags = 0;
	_hasDeferredSubpassResolve = false;
	_hasDeferredUntrackedDSResolve = false;
	clearBoundRenderPassAttachmentMasks();
	clearDeferredInPassBarrierPairs();
	_renderPassFailed = false;
	MVKRenderPass *renderPass = _pEncodingContext->getRenderPass();
	if (renderPass) { renderPass->encodeSubpassDependencyBarriers(this, VK_SUBPASS_EXTERNAL); }
	if ( !mvkIsAnyFlagEnabled(_pEncodingContext->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT) ) {
		_pEncodingContext->setRenderingContext(nullptr, nullptr);
	}
	_attachments.clear();
	_renderSubpassIndex = 0;
	_multiviewPassIndex = 0;
	resetHoistedCountDraws();	// any unconsumed prep just returns its temps at CB completion
	resetHoistedGSDraws();
}

void MVKCommandEncoder::endMetalRenderEncoding(bool isSubpassEnd) {
    if (_mtlRenderEncoder == nil) {
        if (isSubpassEnd && _hasDeferredSubpassResolve) {
            _hasDeferredSubpassResolve = false;
            getSubpass()->resolveUnresolvableAttachments(this, _attachments.contents());
            endCurrentMetalEncoding();
        }
        return;
    }

	clearRODSPassState();

	if (_cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback()) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[_mtlRenderEncoder updateFence: f afterStages: MTLRenderStageFragment];
			_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
		} else {
			_stageCountersSignaler = kMVKStageCountersSignalerNone;
		}
	}
	encodeBarrierUpdates();
	endMetalEncoding(_mtlRenderEncoder);

	if (isSubpassEnd) {
		_hasDeferredSubpassResolve = false;
		clearDeferredInPassBarrierPairs();
		getSubpass()->resolveUnresolvableAttachments(this, _attachments.contents());
		endCurrentMetalEncoding();
	} else {
		// Drain deferred unsplit in-pass barrier pairs right after encodeBarrierUpdates
		// closes the render encoder so mid-pass compute/blit helpers, vkCmdWaitEvents, barrier
		// restarts, and restartInternalMetalRenderPass() all see the exact wait matrix.
		if (getDevice()->barriersUseFences() && !selfDepTestNoRestartBarrier()) {
			drainDeferredInPassBarrierPairs();
		} else {
			clearDeferredInPassBarrierPairs();
		}
		if (getSubpass() && getSubpass()->hasUnresolvableAttachments(this, _attachments.contents())) {
			_hasDeferredSubpassResolve = true;
		}
	}

    _occlusionQueryState.endMetalRenderPass(this);
}

void MVKCommandEncoder::endCurrentMetalEncoding() {
	// Deferred acceleration-structure inline-header copies have to reach the command buffer
	// before every encoder is closed. flushPendingASHeaderCopies() opens a compute encoder,
	// which calls back into here; it carries its own re-entrancy guard, so that is a no-op.
	flushPendingASHeaderCopies();

	endMetalRenderEncoding();
	encodeBarrierUpdates();

	// Compute-barrier consolidation: synthesize the setBarrier that the
	// consolidated barriers stood in for. MUST run after encodeBarrierUpdates() — that
	// call's updateFence: targeted the PRE-rotation slot, and the synthesized setBarrier()
	// must record that same slot, exactly the ordering the legacy `endCurrentMetalEncoding();
	// setBarrier();` pair produces. Any consumer that is not a later dispatch in the folded
	// encoder necessarily reaches this close first (Metal: one active encoder per CB), so no
	// path to a consumer skips the synthesis. endCurrentMetalEncoding() and
	// endMetalRenderEncoding() are mutually re-entrant; clearing the pending masks as they
	// are applied makes the synthesis idempotent under that re-entry.
	if (flushPendingBarriers()) {
		if (barConsTestE7PerCB()) { _unfencedPriorCompute = false; }	// Per-CB unfenced flag, kept only under MVK_BARCONS_TEST_E7_PER_CB
	} else if (barConsTestE7PerCB() && _mtlComputeEncoder &&
			   commandUseToBarrierStage(_mtlComputeEncoderUse) == kMVKBarrierStageCompute) {
		_unfencedPriorCompute = true;		// Per-CB unfenced flag, read only under MVK_BARCONS_TEST_E7_PER_CB
	}

	if (_mtlComputeEncoder && _cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback()) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[_mtlComputeEncoder updateFence: f];
			_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
		} else {
			_stageCountersSignaler = kMVKStageCountersSignalerNone;
		}
	}
	if (_mtlComputeEncoder && _mtlComputeEncoder == _rtCompactIFBLastEncoder) {
		_rtCompactIFBLastEncoder = nil;
		_rtCompactIFBRingCursor = 0;
	}
	if (_mtlComputeEncoder && _mtlComputeEncoder == _rtShadowHitSBTInd2LastEncoder) {
		_rtShadowHitSBTInd2LastEncoder = nil;
	}
	endMetalEncoding(_mtlComputeEncoder);
	_mtlComputeEncoderUse = kMVKCommandUseNone;
	_mtlComputeEncoderStageMask = 0;
	_mtlComputeEncoderIsConcurrent = false;
	_computeEncoderHasInlinedQueryReset = false;
	_computeEncoderHasInlinedCopy = false;
	_computeEncoderRelabeledForInlineReset = false;
	_pendingInEncoderCopyBarrierScope = 0;

	if (_mtlBlitEncoder && _cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback()) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[_mtlBlitEncoder updateFence: f];
			_stageCountersSignaler = kMVKStageCountersSignalerBlit;
		} else {
			_stageCountersSignaler = kMVKStageCountersSignalerNone;
		}
	}
	endMetalEncoding(_mtlBlitEncoder);
    _mtlBlitEncoderUse = kMVKCommandUseNone;
	_mtlBlitEncoderStageMask = 0;
    
	if (_mtlAccelerationStructureEncoder && _cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback()) {
		if (id<MTLFence> f = getStageCountersMTLFence()) {
			[_mtlAccelerationStructureEncoder updateFence: f];
			_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
		} else {
			_stageCountersSignaler = kMVKStageCountersSignalerNone;
		}
	}
	endMetalEncoding(_mtlAccelerationStructureEncoder);
    _mtlAccelerationStructureEncoderUse = kMVKCommandUseNone;

	encodeTimestampStageCounterSamples();

	// Every encoder is closed here, and this runs before whoever called us opens the next
	// one — the earliest point at which an armed slot's arena can be re-read strictly after
	// its producer and strictly before anything the app encodes next. Re-entrant (this
	// function and endMetalRenderEncoding() call each other), which the per-slot done flags
	// absorb. No-op unless a slot is armed and still pending.
	flushLateArgObservations(false);
}

// test knob disabling concurrent compute encoders for AS-convert (ICB-prep knobs live in MVKTestKnobs.h).
static bool mvkASTestSerialConvert() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_AS_TEST_SERIAL_CONVERT")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::mvkICBTestNoInlinePrepBarrier() {
	return ::mvkICBTestNoInlinePrepBarrierKnob();
}

bool MVKCommandEncoder::mvkCopyTestNoInlineBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_COPY_TEST_NO_INLINE_BARRIER")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::mvkBarConsTestSplitInlineCopy() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_BARCONS_TEST_SPLIT_INLINE_COPY")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::mvkASTestNoInlineConvertBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_AS_TEST_NO_INLINE_CONVERT_BARRIER")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::mvkQueryTestNoInlineResetBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_QUERY_TEST_NO_INLINE_RESET_BARRIER")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::hasPendingStageTimestamps() const {
	return !_timestampStageCounterQueries.empty() ||
		   !_pendingStartTimestamps.empty() ||
		   !_consumedLookAheadTimestamps.empty() ||
		   (_cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback());
}

bool MVKCommandEncoder::canCoalesceIndirectPrepIntoLiveCompute() const {
	return _mtlComputeEncoder != nil &&
		   _device->getMVKConfig().coalesceIndirectPrepCompute &&
		   _device->barriersUseFences() &&
		   _mtlComputeEncoderUse == kMVKCommandUseDispatch &&
		   !hasPendingStageTimestamps() &&
		   _device->getEncoderSerialFence() == nil &&
		   !reuseTestLastStage();
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::prepareCoalescedIndirectCountPrep() {
	if ( !canCoalesceIndirectPrepIntoLiveCompute() ) { return nil; }
	barrierWait(kMVKBarrierStageVertex, _mtlComputeEncoder);
	_mtlComputeEncoderStageMask |= (1u << kMVKBarrierStageVertex);
	_mtlComputeEncoderUse = kMVKCommandUseIndirectCountPrep;
	_computeEncoderRelabeledForInlineReset = false;
	_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(kMVKCommandUseIndirectCountPrep));
	journalEncoder('C', kMVKCommandUseIndirectCountPrep);
	const bool hasPendingVertexTarget = hasPendingBarrierDstStage(kMVKBarrierStageVertex);
	const bool emitMemBar = (_mtlComputeEncoderIsConcurrent || hasPendingVertexTarget) && !mvkICBTestNoInlinePrepBarrier();
	if (emitMemBar) {
		const MTLBarrierScope scope = hasPendingVertexTarget
			? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
			: MTLBarrierScopeBuffers;
		[_mtlComputeEncoder memoryBarrierWithScope: scope];
		_pendingInEncoderCopyBarrierScope &= ~static_cast<uint8_t>(scope);
	}
	static const bool occObsArmed = [] {
		const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
		return path && *path;
	}();
	if (occObsArmed) {
		mvkLogOccupancyObs("PREPCOALESCE conc=%u membar=%u\n",
						   _mtlComputeEncoderIsConcurrent ? 1u : 0u,
						   emitMemBar ? 1u : 0u);
	}
	return _mtlComputeEncoder;
}

bool MVKCommandEncoder::canInlineComputeQueryReset(size_t byteCount) const {
	return byteCount > 0 &&
		   byteCount <= 65536 &&
		   (byteCount & 3u) == 0 &&
		   _mtlComputeEncoder != nil &&
		   _pEncodingContext && _pEncodingContext->mvkQueue != nullptr &&
		   _device->getMVKConfig().inlineComputeQueryReset &&
		   _device->barriersUseFences() &&
		   _mtlComputeEncoderUse == kMVKCommandUseDispatch &&
		   !hasPendingStageTimestamps() &&
		   _device->getEncoderSerialFence() == nil &&
		   !reuseTestLastStage();
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::prepareInlineComputeQueryReset() {
	if (!mvkIsAnyFlagEnabled(_mtlComputeEncoderStageMask, 1u << kMVKBarrierStageCopy)) {
		barrierWait(kMVKBarrierStageCopy, _mtlComputeEncoder);
		_mtlComputeEncoderStageMask |= (1u << kMVKBarrierStageCopy);
	}
	const bool hasPendingCopyTarget = hasPendingBarrierDstStage(kMVKBarrierStageCopy);
	const MTLBarrierScope scope = hasPendingCopyTarget
		? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
		: MTLBarrierScopeBuffers;
	const bool emitMemBar = (_computeEncoderHasInlinedQueryReset || _computeEncoderHasInlinedCopy ||
							 _mtlComputeEncoderIsConcurrent || hasPendingCopyTarget) &&
							!mvkQueryTestNoInlineResetBarrier();
	if (emitMemBar) {
		[_mtlComputeEncoder memoryBarrierWithScope: scope];
		_pendingInEncoderCopyBarrierScope &= ~static_cast<uint8_t>(scope);
	}
	// Keep _mtlComputeEncoderUse == kMVKCommandUseDispatch so later
	// dispatches/ray-launches keep consolidating in the live compute encoder.
	_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(kMVKCommandUseResetQueryPool));
	_computeEncoderRelabeledForInlineReset = true;
	journalEncoder('C', kMVKCommandUseResetQueryPool);
	_computeEncoderHasInlinedQueryReset = true;
	auto& mtlComputeState = getMtlCompute();
	mtlComputeState._exists.buffers.clear(0);
	mtlComputeState._exists.buffers.clear(1);
	static const bool occObsArmed = [] {
		const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
		return path && *path;
	}();
	if (occObsArmed) {
		mvkLogOccupancyObs("RESETINLINE conc=%u pending=%u membar=%u scope=%u\n",
						   _mtlComputeEncoderIsConcurrent ? 1u : 0u,
						   hasPendingCopyTarget ? 1u : 0u,
						   emitMemBar ? 1u : 0u,
						   (unsigned)scope);
	}
	return _mtlComputeEncoder;
}

bool MVKCommandEncoder::canInlineComputeCopyBuffer() const {
	return _mtlComputeEncoder != nil &&
		   _pEncodingContext && _pEncodingContext->mvkQueue != nullptr &&
		   _device->getMVKConfig().inlineComputeCopyBuffer &&
		   _device->barriersUseFences() &&
		   _mtlComputeEncoderUse == kMVKCommandUseDispatch &&
		   !hasPendingStageTimestamps() &&
		   _device->getEncoderSerialFence() == nil &&
		   !reuseTestLastStage();
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::prepareInlineComputeCopyBuffer() {
	if (!(_mtlComputeEncoderStageMask & (1u << kMVKBarrierStageCopy))) {
		barrierWait(kMVKBarrierStageCopy, _mtlComputeEncoder);
		_mtlComputeEncoderStageMask |= (1u << kMVKBarrierStageCopy);
	}
	const uint8_t pendingScopeBits = _pendingInEncoderCopyBarrierScope;
	const bool hasPendingCopyTarget = hasPendingBarrierDstStage(kMVKBarrierStageCopy);
	const bool forceBarrier = _device->isCopyTestForceInlineBarrier();
	const bool emitMemBar = (pendingScopeBits != 0u || (forceBarrier && _mtlComputeEncoderIsConcurrent)) && !mvkCopyTestNoInlineBarrier();
	const MTLBarrierScope scope = (pendingScopeBits != 0u)
		? static_cast<MTLBarrierScope>(pendingScopeBits)
		: (hasPendingCopyTarget ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures) : MTLBarrierScopeBuffers);
	if (emitMemBar) {
		[_mtlComputeEncoder memoryBarrierWithScope: scope];
		_pendingInEncoderCopyBarrierScope &= ~static_cast<uint8_t>(scope);
	}
	// Keep _mtlComputeEncoderUse == kMVKCommandUseDispatch so later
	// dispatches/ray-launches/barriers keep consolidating in the live compute encoder.
	_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(kMVKCommandUseCopyBuffer));
	_computeEncoderRelabeledForInlineReset = true;
	journalEncoder('C', kMVKCommandUseCopyBuffer);
	_computeEncoderHasInlinedCopy = true;
	static const bool occObsArmed = [] {
		const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
		return path && *path;
	}();
	if (occObsArmed) {
		mvkLogOccupancyObs("COPYINLINE conc=%u pending=%u membar=%u scope=%u\n",
						   _mtlComputeEncoderIsConcurrent ? 1u : 0u,
						   hasPendingCopyTarget ? 1u : 0u,
						   emitMemBar ? 1u : 0u,
						   (unsigned)scope);
	}
	return _mtlComputeEncoder;
}

uint64_t MVKCommandEncoder::inEncoderComputeBarrierSrcMask() const {
	const bool inlinedCopyEligible =
		(_computeEncoderHasInlinedCopy || _computeEncoderHasInlinedQueryReset) &&
		!mvkBarConsTestSplitInlineCopy() &&
		_pEncodingContext &&
		mvkAreAllFlagsEnabled(_pEncodingContext->fenceSlots.updateDirtyBits, 1u << kMVKBarrierStageCopy);
	return (1ull << kMVKBarrierStageCompute) | (inlinedCopyEligible ? (1ull << kMVKBarrierStageCopy) : 0ull);
}

bool MVKCommandEncoder::areXStageSourcesSubsumedByLiveCompute(uint64_t totalSrcStages,
															  const uint8_t dstBySrc[kMVKBarrierStageCount]) const {
	if (!_pEncodingContext) { return false; }
	const uint64_t inEncSrc = inEncoderComputeBarrierSrcMask();
	const uint64_t xStageSrc = totalSrcStages & ~inEncSrc;
	if ((_mtlComputeEncoderStageMask & static_cast<uint32_t>(xStageSrc)) != 0u) {
		return false;
	}
	return _pEncodingContext->areProducerStagesSubsumed(kMVKBarrierStageCompute, xStageSrc, dstBySrc);
}

bool MVKCommandEncoder::canDeferBlitEncoderBarrier(bool typesEligible, bool hostFree,
												   uint64_t totalSrcStages, uint64_t totalDstStages,
												   const uint8_t dstBySrc[kMVKBarrierStageCount]) const {
	if (!_mtlBlitEncoder || !_pEncodingContext) { return false; }
	if (!getDevice()->barriersUseFences() || _device->getEncoderSerialFence()) { return false; }
	if (_device->isBarConsTestNoBlitDefer()) { return false; }
	if (!hostFree || !typesEligible) { return false; }
	if (_mtlBlitEncoderStageMask != (1u << kMVKBarrierStageCopy) || reuseTestLastStage()) { return false; }
	if (hasPendingStageTimestamps()) { return false; }
	if (!mvkAreAllFlagsEnabled(_pEncodingContext->fenceSlots.updateDirtyBits, 1u << kMVKBarrierStageCopy)) { return false; }
	if (totalSrcStages == 0ull) { return false; }
	if ((totalDstStages & (1ull << kMVKBarrierStageCopy)) != 0ull) { return false; }
	const uint64_t xStageSrc = totalSrcStages & ~(1ull << kMVKBarrierStageCopy);
	return _pEncodingContext->areProducerStagesSubsumed(kMVKBarrierStageCopy, xStageSrc, dstBySrc);
}

void MVKCommandEncoder::flushBlitEncoderIfPendingBarriersAndLarge(uint64_t transferBytes) {
	if (_mtlBlitEncoder && hasPendingBarriers() && transferBytes >= kMVKLargeBlitDeferFlushThresholdBytes) {
		endCurrentMetalEncoding();
	}
}

bool MVKCommandEncoder::canConsolidateInlinedCopyBarrier(uint64_t totalSrcStages) const {
	if (!_pEncodingContext || !_pEncodingContext->mvkQueue) { return false; }
	const uint64_t inEncSrc = inEncoderComputeBarrierSrcMask();
	if ((inEncSrc & (1ull << kMVKBarrierStageCopy)) == 0ull) { return false; }
	return totalSrcStages != 0 && (totalSrcStages & ~inEncSrc) == 0;
}

// `concurrentAppCompute` (MVKDevice:concurrentAppCompute, MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH)
// moves app dispatches to MTLDispatchTypeConcurrent. `concurrentInternalCompute` moves only the two disjoint-output
// internal prep uses (AS instance/vertex/AABB conversion and multi-draw IndirectCount prep/ICB build) to MTLDispatchTypeConcurrent;
// single-draw IndirectCount prep and serial internal uses (indirect draw buffer convert, tessellation stages, AS header copy batching) stay serial.
static MTLDispatchType getDispatchType(MVKCommandUse use, bool concurrentAppCompute,
									   bool concurrentInternalCompute, bool allowConcurrentPrep = true) {
	switch (use) {
		case kMVKCommandUseAccumOcclusionQuery:
			return MTLDispatchTypeConcurrent;
		case kMVKCommandUseDispatch:
			return concurrentAppCompute ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
		case kMVKCommandUseBuildAccelerationStructureConvertBuffers:
			return (concurrentInternalCompute && !mvkASTestSerialConvert()) ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
		case kMVKCommandUseIndirectCountPrep:
			return (concurrentInternalCompute && allowConcurrentPrep && !mvkICBTestSerialPrep()) ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
		default:
			return MTLDispatchTypeSerial;
	}
}

bool MVKCommandEncoder::canCoalesceASConvertIntoLiveCompute() const {
	if (!_mtlComputeEncoder ||
		!_pEncodingContext || !_pEncodingContext->mvkQueue ||
		!_device->getMVKConfig().coalesceASConvertCompute ||
		!_device->barriersUseFences() ||
		_mtlComputeEncoderUse != kMVKCommandUseDispatch ||
		hasPendingStageTimestamps() ||
		_device->getEncoderSerialFence() != nil ||
		reuseTestLastStage()) {
		return false;
	}
	const MTLDispatchType wantType = getDispatchType(kMVKCommandUseBuildAccelerationStructureConvertBuffers,
													 _device->concurrentAppCompute(),
													 _device->concurrentInternalCompute());
	return _mtlComputeEncoderIsConcurrent == (wantType == MTLDispatchTypeConcurrent);
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::getCoalescedOrNewASConvertEncoder() {
	if (canCoalesceASConvertIntoLiveCompute()) {
		if (!(_mtlComputeEncoderStageMask & (1u << kMVKBarrierStageAccelerationStructure))) {
			barrierWait(kMVKBarrierStageAccelerationStructure, _mtlComputeEncoder);
			_mtlComputeEncoderStageMask |= (1u << kMVKBarrierStageAccelerationStructure);
		}
		_mtlComputeEncoderUse = kMVKCommandUseBuildAccelerationStructureConvertBuffers;
		_computeEncoderRelabeledForInlineReset = false;
		_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(kMVKCommandUseBuildAccelerationStructureConvertBuffers));
		journalEncoder('C', kMVKCommandUseBuildAccelerationStructureConvertBuffers);
		const bool hasPendingASTarget = hasPendingBarrierDstStage(kMVKBarrierStageAccelerationStructure);
		const bool emitMemBar = (_mtlComputeEncoderIsConcurrent || hasPendingASTarget) && !mvkASTestNoInlineConvertBarrier();
		if (emitMemBar) {
			const MTLBarrierScope scope = hasPendingASTarget
				? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
				: MTLBarrierScopeBuffers;
			[_mtlComputeEncoder memoryBarrierWithScope: scope];
			_pendingInEncoderCopyBarrierScope &= ~static_cast<uint8_t>(scope);
		}
		auto& mtlComputeState = getMtlCompute();
		mtlComputeState._exists.buffers.clear(0);
		mtlComputeState._exists.buffers.clear(1);
		mtlComputeState._exists.buffers.clear(2);
		mtlComputeState._exists.buffers.clear(3);
		static const bool occObsArmed = [] {
			const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
			return path && *path;
		}();
		if (occObsArmed) {
			mvkLogOccupancyObs("ASCONVCOALESCE conc=%u membar=%u\n",
							   _mtlComputeEncoderIsConcurrent ? 1u : 0u,
							   emitMemBar ? 1u : 0u);
		}
		return _mtlComputeEncoder;
	}
	return getMTLComputeEncoder(kMVKCommandUseBuildAccelerationStructureConvertBuffers);
}

// Batching the deferred acceleration-structure header kernels into ONE compute encoder is sound
// only because this command use dispatches SERIALLY: dispatches inside a single MTLComputeEncoder
// then run in order with an implicit barrier between them, so a CHAINED compaction (A->B recorded,
// then B->C) and a repeated destination both stay correct with no dependency tracking at all.
// An earlier draft carried an O(N) collision scan per defer for that job; it was pure cost, and
// its fault-injection knob could never fire, because getDispatchType() below already guaranteed the ordering.
// If this use is ever moved to MTLDispatchTypeConcurrent, batching becomes unsound — so the batch
// turns itself OFF rather than silently corrupting a chain.
bool MVKCommandEncoder::asHeaderBatchingIsSound() {
	MVKDevice* dvc = getDevice();
	return getDispatchType(kMVKCommandUseCopyAccelerationStructure, dvc->concurrentAppCompute(), dvc->concurrentInternalCompute()) == MTLDispatchTypeSerial;
}

// Diagnostic test knobs of MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH, default off, each read once per process.
// NO_INTERNAL_BARRIERS drops the explicit barriers the driver's own producer->consumer pairs take in a concurrent
// encoder (the indirect ray-tracing launch-size conversion, the MVK_PRODUCER_OBS_FILE sampler); NO_SCOPE_WIDENING
// keeps a consolidated app barrier's derived scope. Each exists only so a gate can show its barrier is load-bearing.
bool MVKCommandEncoder::concurrentTestNoInternalBarriers() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_TEST_CONCURRENT_NO_INTERNAL_BARRIERS")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::concurrentTestNoScopeWidening() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_TEST_CONCURRENT_NO_SCOPE_WIDENING")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::barConsTestE7PerCB() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_BARCONS_TEST_E7_PER_CB")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::spdepTestLateClose() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SPDEP_TEST_LATE_CLOSE")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::reuseTestLastStage() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_BARCONS_TEST_REUSE_LAST_STAGE")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::selfDepTestNoRestartBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SELFDEP_TEST_NO_RESTART_BARRIER")); }();
	return on;
#else
	return false;
#endif
}
bool MVKCommandEncoder::prefillTestNoHandoff() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_PREFILL_TEST_NO_HANDOFF")); }();
	return on;
#else
	return false;
#endif
}

bool mvkTimestampTestForceStagePassFallback() {
#if MVK_ENABLE_TEST_KNOBS
	const bool on = [] { return mvkTestKnobOn(getenv("MVK_TIMESTAMP_TEST_FORCE_STAGE_PASS_FALLBACK")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::occupancyTestUint8StageCopy() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_UINT8_STAGE_COPY")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::occupancyTestSerializeRestartFragment() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_SERIALIZE_RESTART_FRAGMENT")); }();
	return on;
#else
	return false;
#endif
}

static bool wantsSeparateComputeEncoder(MVKCommandUse use) {
	switch (use) {
		case kMVKCommandUseAccumOcclusionQuery:
		case kMVKCommandUseBuildAccelerationStructureConvertBuffers:
		case kMVKCommandUseIndirectCountPrep:
			return true;
		default:
			return false;
	}
}

static bool shouldStartNewEncoder(MVKCommandUse prev, bool prevIsConcurrent, MVKCommandUse next,
								  bool concurrentAppCompute, bool concurrentInternalCompute,
								  bool allowConcurrentPrep = true) {
	MTLDispatchType prevType = prevIsConcurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;	// what the live encoder WAS opened with
	if (prevType != getDispatchType(next, concurrentAppCompute, concurrentInternalCompute, allowConcurrentPrep))
		return true;
	if (prev == next)
		return false;
	return wantsSeparateComputeEncoder(prev) || wantsSeparateComputeEncoder(next);
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::getMTLComputeEncoder(MVKCommandUse cmdUse, bool allowConcurrentPrep) {
	if (__builtin_expect(_mtlComputeEncoder != nil &&
	                     cmdUse == kMVKCommandUseDispatch &&
	                     _mtlComputeEncoderUse == kMVKCommandUseDispatch &&
	                     !_computeEncoderRelabeledForInlineReset, 1)) {
		return _mtlComputeEncoder;
	}
	if (_mtlComputeEncoder && hasPendingBarriers()) {
		const MVKBarrierStage reqStage = commandUseToBarrierStage(cmdUse);
		// Exempt same-use re-entry into an already-coalesced stage (e.g., inline copy
		// ASConvert after Compute->AS pending barrier). evalComputeBarrierConsolidation
		// forbids adding new pending barriers after _mtlComputeEncoderUse leaves Compute,
		// and shouldStartNewEncoder() below still splits if allowConcurrentPrep/dispatchType changes.
		const bool alreadyCoalescedSameUse =
			(_mtlComputeEncoderUse == cmdUse) &&
			(reqStage != kMVKBarrierStageNone) &&
			((_mtlComputeEncoderStageMask & (1u << reqStage)) != 0u);
		if (reqStage != kMVKBarrierStageCompute && reqStage != kMVKBarrierStageCopy && !alreadyCoalescedSameUse) {
			endCurrentMetalEncoding();
		}
	}
	bool openedNew = false;
	bool concurrentAppCompute = getDevice()->concurrentAppCompute();
	bool concurrentInternalCompute = getDevice()->concurrentInternalCompute();
	if (!_mtlComputeEncoder || shouldStartNewEncoder(_mtlComputeEncoderUse, _mtlComputeEncoderIsConcurrent, cmdUse, concurrentAppCompute, concurrentInternalCompute, allowConcurrentPrep)) {
		openedNew = true;
		endCurrentMetalEncoding();
		MTLDispatchType dispatchType = getDispatchType(cmdUse, concurrentAppCompute, concurrentInternalCompute, allowConcurrentPrep);
		MVKBarrierStage passStage = commandUseToBarrierStage(cmdUse);
		if (passStage == kMVKBarrierStageNone) { passStage = kMVKBarrierStageCompute; }
		MTLComputePassDescriptor* mtlCPDesc = [MTLComputePassDescriptor computePassDescriptor];
		mtlCPDesc.dispatchType = dispatchType;
		attachStageTimestampsToPassDescriptor(mtlCPDesc, passStage, 'C', dispatchType, cmdUse);
		_mtlComputeEncoder = [_mtlCmdBuffer computeCommandEncoderWithDescriptor: mtlCPDesc];
		noteMTLEncoderOpened(kMVKEncoderCountCompute);
		waitPendingStageCountersFence(_mtlComputeEncoder);
		// Recorded at open, never inferred later: a reuse under another use keeps the type it was opened with.
		_mtlComputeEncoderIsConcurrent = (dispatchType == MTLDispatchTypeConcurrent);
		if (cmdUse == kMVKCommandUseDispatch && _mtlComputeEncoderIsConcurrent) {
			getDevice()->noteConcurrentComputeEncoderOpened();	// one info line per device
		}
		static const bool occObsArmed = [] {
			const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
			return path && *path;
		}();
		if (occObsArmed) {
			mvkLogOccupancyObs("ENCOPEN use=%u conc=%u name=%s\n",
							   (unsigned)cmdUse, _mtlComputeEncoderIsConcurrent ? 1u : 0u,
							   mvkVkCommandName(cmdUse));
		}
		retainIfImmediatelyEncoding(_mtlComputeEncoder);
		beginMetalComputeEncoding(cmdUse);
		if (barrierStatsEnabled()) { _barrierStats.computeEncoderOpens++; }
	}
	if (_mtlComputeEncoderUse != cmdUse) {
		const MVKBarrierStage newStage = commandUseToBarrierStage(cmdUse);
		const uint32_t newStageBit = commandUseToBarrierStageBit(cmdUse);
		const bool wasInStageMask = (_mtlComputeEncoderStageMask & newStageBit) != 0u;
		_mtlComputeEncoderUse = cmdUse;
		_computeEncoderRelabeledForInlineReset = false;
		_mtlComputeEncoderStageMask |= newStageBit;	// every stage this encoder serves
		_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(cmdUse));
		if (!openedNew) {
			journalEncoder('C', cmdUse);
			if (newStage != kMVKBarrierStageNone && !wasInStageMask) {
				barrierWait(newStage, _mtlComputeEncoder);
			}
		}
	}
	if (openedNew) {
		journalEncoder('C', cmdUse);	// one entry per (encoder, use) — snapshot wait slots before barrierWait clears them
		encodeBarrierWaits(cmdUse);
	} else if (_computeEncoderRelabeledForInlineReset) {
		_computeEncoderRelabeledForInlineReset = false;
		_cmdBuffer->setMetalObjectLabel(_mtlComputeEncoder, mvkMTLComputeCommandEncoderLabel(cmdUse));
		journalEncoder('C', cmdUse);
	}
	// Flush pending in-encoder Copy barrier scope on any Copy-stage
	// compute encoder reuse (including same-cmdUse re-entry). Strictly outside
	// `if (_mtlComputeEncoderUse != cmdUse)` so same-cmdUse re-entry cannot bypass it.
	if (!openedNew &&
		__builtin_expect(_pendingInEncoderCopyBarrierScope != 0u, 0) &&
		commandUseToBarrierStage(cmdUse) == kMVKBarrierStageCopy &&
		!mvkCopyTestNoInlineBarrier()) {
		[_mtlComputeEncoder memoryBarrierWithScope: static_cast<MTLBarrierScope>(_pendingInEncoderCopyBarrierScope)];
		_pendingInEncoderCopyBarrierScope = 0u;
	}
	return _mtlComputeEncoder;
}

id<MTLBlitCommandEncoder> MVKCommandEncoder::getMTLBlitEncoder(MVKCommandUse cmdUse) {
	if (_mtlBlitEncoder && hasPendingBarriers() && commandUseToBarrierStage(cmdUse) != kMVKBarrierStageCopy) {
		endCurrentMetalEncoding();
	}
	bool openedNew = false;
	if ( !_mtlBlitEncoder ) {
		openedNew = true;
		endCurrentMetalEncoding();
		MVKBarrierStage passStage = commandUseToBarrierStage(cmdUse);
		if (passStage == kMVKBarrierStageNone) { passStage = kMVKBarrierStageCopy; }
		MTLBlitPassDescriptor* mtlBPDesc = [MTLBlitPassDescriptor blitPassDescriptor];
		attachStageTimestampsToPassDescriptor(mtlBPDesc, passStage, 'B', MTLDispatchTypeSerial, cmdUse);
		_mtlBlitEncoder = [_mtlCmdBuffer blitCommandEncoderWithDescriptor: mtlBPDesc];
		noteMTLEncoderOpened(kMVKEncoderCountBlit);
		waitPendingStageCountersFence(_mtlBlitEncoder);
		retainIfImmediatelyEncoding(_mtlBlitEncoder);
	}
	if (_mtlBlitEncoderUse != cmdUse) {
		const MVKBarrierStage newStage = commandUseToBarrierStage(cmdUse);
		const uint32_t newStageBit = commandUseToBarrierStageBit(cmdUse);
		const bool wasInStageMask = (_mtlBlitEncoderStageMask & newStageBit) != 0u;
		_mtlBlitEncoderUse = cmdUse;
		_mtlBlitEncoderStageMask |= newStageBit;	// every stage this encoder serves
		_cmdBuffer->setMetalObjectLabel(_mtlBlitEncoder, mvkMTLBlitCommandEncoderLabel(cmdUse));
		if (!openedNew) {
			journalEncoder('B', cmdUse);
			if (newStage != kMVKBarrierStageNone && !wasInStageMask) {
				barrierWait(newStage, _mtlBlitEncoder);
			}
		}
	}
	if (openedNew) {
		journalEncoder('B', cmdUse);
		encodeBarrierWaits(cmdUse);
	}
	return _mtlBlitEncoder;
}

id<MTLAccelerationStructureCommandEncoder> MVKCommandEncoder::getMTLAccelerationStructureEncoder(MVKCommandUse cmdUse) {
	// An AS-encoder command that is NOT another copy may read a destination header range, and
	// REUSING an already-open AS encoder never passes through endCurrentMetalEncoding(), so the
	// deferred kernels would otherwise be emitted after their reader. Flush first. A run of
	// copies keeps batching, because that is the one use this does not flush on.
	if (cmdUse != kMVKCommandUseCopyAccelerationStructure) { flushPendingASHeaderCopies(); }

	bool needWaits = false;
  if ( !_mtlAccelerationStructureEncoder ) {
    needWaits = true;
    endCurrentMetalEncoding();
    MVKBarrierStage passStage = commandUseToBarrierStage(cmdUse);
    if (passStage == kMVKBarrierStageNone) { passStage = kMVKBarrierStageAccelerationStructure; }
    if (@available(macOS 13.0, iOS 16.0, tvOS 16.0, *)) {
      MTLAccelerationStructurePassDescriptor* mtlASDesc = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
      attachStageTimestampsToPassDescriptor(mtlASDesc, passStage, 'A', MTLDispatchTypeSerial, cmdUse);
      _mtlAccelerationStructureEncoder = [_mtlCmdBuffer accelerationStructureCommandEncoderWithDescriptor: mtlASDesc];
      noteMTLEncoderOpened(kMVKEncoderCountAccel);
    } else {
      flushPendingStageTimestamps();
      _mtlAccelerationStructureEncoder = [_mtlCmdBuffer accelerationStructureCommandEncoder];
      noteMTLEncoderOpened(kMVKEncoderCountAccel);
    }
    waitPendingStageCountersFence(_mtlAccelerationStructureEncoder);
    retainIfImmediatelyEncoding(_mtlAccelerationStructureEncoder);
  }
  if (_mtlAccelerationStructureEncoderUse != cmdUse) {
    needWaits = true;
    _mtlAccelerationStructureEncoderUse = cmdUse;
		_cmdBuffer->setMetalObjectLabel(_mtlAccelerationStructureEncoder, mvkMTLAccelerationStructureCommandEncoderLabel(cmdUse));
  }
	if (needWaits) {
		journalEncoder('A', cmdUse);
		encodeBarrierWaits(cmdUse);
	}
	if (_device->hasActiveSparsePhysicalAliases() ||
		(_pEncodingContext && _pEncodingContext->submissionHasPendingWait && _device->hasSparseAliasedResources())) {
		noteSparseAliasResourceTouched();
	}
  return _mtlAccelerationStructureEncoder;
}

// Long-CB attribution: one journal entry per encoder opened (or re-purposed) into the active
// MTLCommandBuffer, carrying the fence slots the encoder waits on (read at open, as encodeBarrierWaits
// does) and the slots it updates (rewritten at close by journalEncoderClose, after the rotation)
// — plus, for a render pass, the attachment identities. Free when unarmed (one branch).
/**
 * MVK_LONGCB_TEST_NO_DISPATCH_JOURNAL=1 drops the X.d records. The fault-injection check for `longcb dispatch`:
 * that arm asserts the long-command-buffer record names the kernel that ran in it, and joins that
 * name to a file MVK_CONFIG_SHADER_DUMP_DIR wrote — so it has to be able to fail when it does not.
 */
static bool mvkLongCBTestNoDispatchJournal() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_LONGCB_TEST_NO_DISPATCH_JOURNAL")); }();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_LONGCB_TEST_MISCOUNT_MTL_ENCODER=1 makes the timestamp sampler forget to count its Metal
 * encoder — the defect a future un-counted encoder site would be. The fault-injection check for `longcb
 * longcbfaultjoin`: the X.fs line must then REPORT the join as broken (join=count-mismatch) instead
 * of attributing the fault to the neighbouring entry, which is what a silent off-by-one would do.
 * Declared ahead of its one reader, MVKCommandEncoder::encodeTimestampStageCounterSamples.
 */
static bool mvkLongCBTestMiscountMTLEncoder() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_LONGCB_TEST_MISCOUNT_MTL_ENCODER")); }();
	return on;
#else
	return false;
#endif
}

// Attaches to the LAST journal entry, which is this dispatch's own encoder by construction: the
// caller took the encoder from getMTLComputeEncoder() immediately before dispatching, and that
// either appended a fresh 'C' entry (new encoder, or a relabelled reuse) or left the existing one
// on top — no other encoder can have been opened in between without ending this one and appending
// its own entry first. Unarmed, this is journal()'s one branch, the cost journalEncoder() already
// pays per encoder.
void MVKCommandEncoder::journalDispatch(uint64_t shaderHash, MTLSize groups, MTLSize threadsPerGroup, bool indirect) {
	MVKEncoderJournal* j = _pEncodingContext->journal();
	if ( !j || j->encoders.empty() || mvkLongCBTestNoDispatchJournal() ) { return; }
	MVKEncoderJournalEntry& e = j->encoders.back();
	if (e.kind != 'C') { return; }
	e.dispatchCount++;
	if (e.dispatches.size() >= MVKEncoderJournalEntry::kMaxDispatches) { return; }
	e.dispatches.push_back({ shaderHash,
							 { (uint32_t)groups.width, (uint32_t)groups.height, (uint32_t)groups.depth },
							 { (uint32_t)threadsPerGroup.width, (uint32_t)threadsPerGroup.height, (uint32_t)threadsPerGroup.depth },
							 indirect });
}

/**
 * MVK_LONGCB_TEST_NO_RT_LAUNCH_JOURNAL=1 drops the X.r records. The fault-injection check for the regression
 * gate: that arm asserts a ray-tracing launch is NAMED in the long-command-buffer record (it prints
 * as a plain "vkCmdDispatch" otherwise), so it has to be able to fail when it is not.
 */
static bool mvkLongCBTestNoRTLaunchJournal() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_LONGCB_TEST_NO_RT_LAUNCH_JOURNAL")); }();
	return on;
#else
	return false;
#endif
}

// The X.r line. Same attachment rule as journalDispatch(): the caller took the encoder from
// getMTLComputeEncoder() immediately before, so the last entry is this launch's own. Only what is
// COPIED here reaches the completed handler — the pipeline may be destroyed long before it runs.
void MVKCommandEncoder::journalRTLaunch(MVKRayTracingPipeline* pipeline, uint32_t width, uint32_t height, uint32_t depth, MTLSize threadsPerGroup, bool indirect) {
	MVKEncoderJournal* j = _pEncodingContext->journal();
	if ( !j || j->encoders.empty() || !pipeline || mvkLongCBTestNoRTLaunchJournal() ) { return; }
	MVKEncoderJournalEntry& e = j->encoders.back();
	if (e.kind != 'C') { return; }
	e.rtLaunchCount++;
	if (e.rtLaunches.size() >= MVKEncoderJournalEntry::kMaxRTLaunches) { return; }
	MVKEncoderJournalEntry::RTLaunch l = {};
	const auto& raygen = pipeline->getRaygenShaderHashes();
	l.raygenCount = (uint32_t)raygen.size();
	for (uint32_t i = 0; i < l.raygenCount && i < MVKEncoderJournalEntry::RTLaunch::kMaxRaygen; i++) { l.raygenHashes[i] = raygen[i]; }
	l.stageCount = pipeline->getStageCount();
	l.size[0] = width; l.size[1] = height; l.size[2] = depth;
	l.tg[0] = (uint32_t)threadsPerGroup.width; l.tg[1] = (uint32_t)threadsPerGroup.height; l.tg[2] = (uint32_t)threadsPerGroup.depth;
	l.indirect = indirect;
	l.afterDispatches = e.dispatchCount;
	e.rtLaunches.push_back(l);
}

void MVKCommandEncoder::journalEncoder(char kind, MVKCommandUse cmdUse) {
	MVKEncoderJournal* j = _pEncodingContext->journal();
	if ( !j ) { return; }
	MVKEncoderJournalEntry& e = j->encoders.emplace_back();
	e.kind = kind;
	e.use = cmdUse;
	// The encoder this entry describes is the one most recently opened: either the getter created
	// it a few lines up, or it is a still-open encoder being re-purposed — and Metal allows one
	// open encoder per command buffer, so nothing can have been opened since. A zero count means a
	// getter journaled without counting; leave the sentinel so the X.fs line reports a broken join.
	if (j->mtlEncoderCount) { e.mtlEncoder = j->mtlEncoderCount - 1; }
	auto& fs = _pEncodingContext->fenceSlots;
	if (kind == 'R') {
		e.stages[0] = kMVKBarrierStageVertex;
		e.stages[1] = kMVKBarrierStageFragment;
		e.stages[2] = kMVKBarrierStageObjectMesh;
		for (int i = 0; i < kMVKBarrierStageCount; i++) {
			e.waitSlots[0][i] = fs.wait[kMVKBarrierStageVertex][i];
			e.waitSlots[1][i] = fs.wait[kMVKBarrierStageFragment][i];
			e.waitSlots[2][i] = _subpassMayHaveObjectMeshWork ? fs.wait[kMVKBarrierStageObjectMesh][i] : -1;
		}
		e.updateSlots[0] = fs.update[kMVKBarrierStageVertex];
		e.updateSlots[1] = fs.update[kMVKBarrierStageFragment];
		e.updateSlots[2] = fs.update[kMVKBarrierStageObjectMesh];
		e.renderArea = _renderArea.extent;
		if (MVKRenderSubpass* sp = getSubpass()) {
			// Color attachments in subpass order, then depth, then stencil — the same order
			// populateMTLRenderPassDescriptor binds them.
			auto addAtt = [&](uint32_t rpAttIdx) {
				if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _attachments.size()) { return; }
				MVKImageView* iv = _attachments[rpAttIdx];
				if ( !iv ) { return; }
				id<MTLTexture> tex = iv->getMTLTexture();
				MVKImage* img = iv->getImage();
				e.attachments.push_back({ (__bridge const void*)tex, (uint32_t)(tex ? tex.pixelFormat : 0),
										  (uint32_t)(tex ? tex.width : 0), (uint32_t)(tex ? tex.height : 0),
										  img ? img->getIsSwapchainImage() : false });
			};
			const bool useUnifiedJournal = sp->usesUnifiedGroupLayout(isInUnfusedSubpassEncoder());
			uint32_t caCnt = useUnifiedJournal ? sp->getUnifiedColorSlotCount() : sp->getColorAttachmentCount();
			for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
				addAtt(useUnifiedJournal ? sp->getUnifiedColorAttachmentIndex(caIdx) : sp->getColorAttachmentIndex(caIdx));
			}
			addAtt(useUnifiedJournal ? sp->getGroupDepthAttachmentIndex() : sp->getDepthAttachmentIndex());
			addAtt(useUnifiedJournal ? sp->getGroupStencilAttachmentIndex() : sp->getStencilAttachmentIndex());
		}
	} else {
		MVKBarrierStage stage = commandUseToBarrierStage(cmdUse);
		e.stages[0] = stage;
		if (stage != kMVKBarrierStageNone) {
			for (int i = 0; i < kMVKBarrierStageCount; i++) { e.waitSlots[0][i] = fs.wait[stage][i]; }
			e.updateSlots[0] = fs.update[stage];
		}
	}
}

// the closing encoder's update slots, AFTER the rotation. getBarrierStageFence rotates
// fenceSlots.update[stage] only when encodeBarrierUpdates() runs at the encoder's close, so the slot
// journalEncoder() copied at open is the pre-rotation one after any barrier from that stage. Called as
// the LAST statement of encodeBarrierUpdates(). The closing encoder is the most recently opened Metal
// encoder (Metal allows one open encoder per command buffer), so its entries are the trailing run with
// mtlEncoder == mtlEncoderCount - 1. journalIfAny(), never journal(): a close must not arm a journal.
void MVKCommandEncoder::journalEncoderClose() {
	MVKEncoderJournal* j = _pEncodingContext->journalIfAny();
	if ( !j || !j->mtlEncoderCount ) { return; }
	const uint32_t enc = j->mtlEncoderCount - 1;
	auto& fs = _pEncodingContext->fenceSlots;
	uint32_t mask = 0;		// the stages encodeBarrierUpdates just updated, the same mask it used
	if ( !_mtlRenderEncoder ) {
		if (_mtlComputeEncoder) { mask = reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlComputeEncoderUse) : _mtlComputeEncoderStageMask; }
		else if (_mtlBlitEncoder) { mask = reuseTestLastStage() ? commandUseToBarrierStageBit(_mtlBlitEncoderUse) : _mtlBlitEncoderStageMask; }
		else if (_mtlAccelerationStructureEncoder) { mask = commandUseToBarrierStageBit(_mtlAccelerationStructureEncoderUse); }
		if ( !mask ) { return; }
	}
	for (size_t i = j->encoders.size(); i-- > 0 && j->encoders[i].mtlEncoder == enc; ) {
		MVKEncoderJournalEntry& e = j->encoders[i];
		if (_mtlRenderEncoder) {
			if (e.kind == 'R') {
				e.updateSlots[0] = _mtlRenderEncoderHasVertexWork ? fs.update[kMVKBarrierStageVertex] : 0;
				e.updateSlots[1] = fs.update[kMVKBarrierStageFragment];
				e.updateSlots[2] = _mtlRenderEncoderHasObjectMeshWork ? fs.update[kMVKBarrierStageObjectMesh] : 0;
			}
		} else if ((mask >> e.stages[0]) & 1u) {
			e.updateSlots[0] = fs.update[e.stages[0]];
		}
		// Since every use of a re-purposed encoder is rewritten: encodeBarrierUpdates updated the fence
		// of every stage the encoder served (under REUSE_LAST_STAGE only the last use's, and only that entry).
	}
}

// Long-CB attribution: a vkCmdWaitEvents wait, recorded at its position in the encoder stream so
// the X block distinguishes a wait at the command buffer's head from one part-way through it —
// the earlier profile saw the monster CB stall at both (profiling), and only the position
// says which. Free when unarmed (one branch).
void MVKCommandEncoder::journalEventWait(MVKEvent* mvkEvt) {
	MVKEncoderJournal* j = _pEncodingContext->journal();
	if ( !j || !mvkEvt ) { return; }
	MVKSemaphoreJournalInfo info = mvkEvt->getJournalInfo();
	MVKEncoderJournalWait& w = j->waits.emplace_back();
	w.mtlEvent = info.mtlEvent;
	w.value = info.value;
	w.sigAtEnc = info.signaledValue;
	w.encodeMs = mvkGetRuntimeNanoseconds() / 1000000ull;
	w.afterEncoder = (uint32_t)j->encoders.size();
	w.kind = info.kind;
	w.sharedEvent = info.sharedEvent;
	w.encodesWait = info.encodesWait;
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

// Return the MTLBuffer allocation to the pool once the command buffer is done with it
// Count-observation instrument (disappearing-objects triage): records the GPU-side count
// word of every indirect-count draw. The count is written by the app's culling kernels and
// read only on the GPU (clamp kernel / ICB encode kernel), so this is the sole per-frame
// window onto it. A one-thread cmdCopyBufferBytes dispatch in the CALLER'S compute encoder
// copies the raw 4-byte word into a per-command-buffer shared buffer; on completion, one
// log line reports min(raw, maxDrawCount) per slot as count:max:path triples. maxDrawCount
// is capped at 2^20 (kMVKMaxIndirectDrawCount), so bit 31 carries the path tag.
static const char* mvkCountObsPath() {
	static const char* obsPath = getenv("MVK_COUNT_OBS_FILE");
	return (obsPath && *obsPath) ? obsPath : nullptr;
}

bool MVKCommandEncoder::isCountObsArmed() const {
	return mvkCountObsPath() != nullptr;
}

static const uint32_t kMVKCountObsSlotCap = 4096;

bool MVKCommandEncoder::ensureCountObsBuffer(const char* obsPath) {
	if ( !_mtlCmdBuffer ) { return false; }
	if ( !_countObsBuf ) {
		_countObsBuf = [getMTLDevice() newBufferWithLength: kMVKCountObsSlotCap * sizeof(uint32_t)
												   options: MTLResourceStorageModeShared];	// retained; handler releases
		if ( !_countObsBuf ) { return false; }
		_countObsMax = new std::vector<uint32_t>();
		id<MTLBuffer> obsBuf = _countObsBuf;
		std::vector<uint32_t>* obsMax = _countObsMax;
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			if (FILE* f = fopen(obsPath, "a")) {
				uint64_t nowMs = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull;
				const uint32_t* raw = (const uint32_t*)obsBuf.contents;
				size_t n = obsMax->size();
				fprintf(f, "t=%llu n=%zu counts=", (unsigned long long)nowMs, n);
				for (size_t i = 0; i < n; i++) {
					uint32_t m = (*obsMax)[i] & 0x7FFFFFFFu;
					fprintf(f, "%s%u:%u:%c", i ? "," : "",
							std::min(raw[i], m), m, ((*obsMax)[i] & 0x80000000u) ? 'i' : 'c');
				}
				fputc('\n', f);
				fclose(f);
			}
			delete obsMax;
			[obsBuf release];
		}];
	}
	return _countObsMax && _countObsMax->size() < kMVKCountObsSlotCap;
}

void MVKCommandEncoder::observeIndirectCount(id<MTLComputeCommandEncoder> mtlEncoder,
											 id<MTLBuffer> countBuf, VkDeviceSize countOfst,
											 uint32_t maxDrawCount, bool viaICB) {
	const char* obsPath = mvkCountObsPath();
	if ( !obsPath || !ensureCountObsBuffer(obsPath) ) { return; }
	uint32_t slot = (uint32_t)_countObsMax->size();
	_countObsMax->push_back(maxDrawCount | (viaICB ? 0x80000000u : 0u));

	typedef struct { uint32_t srcOffset, dstOffset, size; } MVKObsCopyInfo;	// = shader-side CopyInfo
	MVKObsCopyInfo copyInfo = { 0, 0, (uint32_t)sizeof(uint32_t) };
	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, getCommandEncodingPool()->getCmdCopyBufferBytesMTLComputePipelineState());
	state.bindBuffer(mtlEncoder, countBuf, countOfst, 0);
	state.bindBuffer(mtlEncoder, _countObsBuf, slot * sizeof(uint32_t), 1);
	state.bindStructBytes(mtlEncoder, &copyInfo, 2);
	// cmdCopyBufferBytes is a single-thread serial loop.
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
}

void MVKCommandEncoder::observeZeroMaxIndirectCount(id<MTLBuffer> countBuf, VkDeviceSize countOfst) {
	const char* obsPath = mvkCountObsPath();
	if ( !obsPath ) { return; }
	// If a private count buffer is observed while a compute encoder is already open pre-pass,
	// reuse observeIndirectCount's 4-byte GPU copy without splitting any render pass.
	if (countBuf && countBuf.storageMode == MTLStorageModePrivate && _mtlComputeEncoder) {
		observeIndirectCount(_mtlComputeEncoder, countBuf, countOfst, 0u, false);
		return;
	}
	if ( !ensureCountObsBuffer(obsPath) ) { return; }
	uint32_t rawVal = 0u;
	// Strict MTLStorageModePrivate safety: never read .contents on a Private buffer.
	if (countBuf && countBuf.storageMode != MTLStorageModePrivate && countBuf.contents &&
		countOfst <= countBuf.length && (countBuf.length - countOfst) >= sizeof(uint32_t)) {
		memcpy(&rawVal, (const char*)countBuf.contents + countOfst, sizeof(uint32_t));
	}
	uint32_t slot = (uint32_t)_countObsMax->size();
	((uint32_t*)_countObsBuf.contents)[slot] = rawVal;
	_countObsMax->push_back(0u);
}

#pragma mark -
#pragma mark Depth-bounds usage tracking (MVK_DEPTHBOUNDS_OBS_FILE)

// See the header comment on MVKCommandEncoder::observeDepthBounds for what this decides.
// Pipeline-side counters are process-global and touched from pipeline worker threads, so
// they are atomics; the per-draw counters live on the encoder and are plain.
static std::atomic<uint64_t> _mvkDBPipeTotal{0};	// graphics pipelines created
static std::atomic<uint64_t> _mvkDBPipeStatic{0};	// ... with depthBoundsTestEnable set
static std::atomic<uint64_t> _mvkDBPipeDyn{0};		// ... declaring DEPTH_BOUNDS_TEST_ENABLE dynamic
static std::atomic<uint64_t> _mvkDBPipeDynRange{0};	// ... declaring DEPTH_BOUNDS dynamic

static const char* mvkDepthBoundsObsPath() {
	static const char* path = [] {
		const char* s = getenv("MVK_DEPTHBOUNDS_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	return path;
}

bool mvkDepthBoundsObsPathIsSet() { return mvkDepthBoundsObsPath() != nullptr; }

void mvkDepthBoundsObsNotePipeline(bool staticEnable, bool dynEnable, bool dynRange) {
	if ( !mvkDepthBoundsObsPath() ) { return; }
	_mvkDBPipeTotal.fetch_add(1, std::memory_order_relaxed);
	if (staticEnable) { _mvkDBPipeStatic.fetch_add(1, std::memory_order_relaxed); }
	if (dynEnable)    { _mvkDBPipeDyn.fetch_add(1, std::memory_order_relaxed); }
	if (dynRange)     { _mvkDBPipeDynRange.fetch_add(1, std::memory_order_relaxed); }
}

void MVKCommandEncoder::observeDepthBounds() {
	if ( !mvkDepthBoundsObsPath() ) { return; }

	const auto& vk = getVkGraphics();
	if ( !vk._pipeline ) { return; }			// no pipeline bound: nothing to classify
	_dbObs.draws++;

	// The Vulkan depth bounds test is INDEPENDENT of the depth test, so `on` must not be
	// gated on depthTestEnable. Depth WRITES, however, are disabled when the depth test is
	// off — mirroring the depth-stencil descriptor build in MVKCommandEncoderState.mm.
	bool on = vk.pickRenderState(MVKRenderStateFlag::DepthBoundsTestEnable)
	            .enable.has(MVKRenderStateEnableFlag::DepthBoundsTest);
	if ( !on ) { return; }
	_dbObs.dbOn++;

	MVKRenderSubpass* subpass = getSubpass();
	bool da = subpass && subpass->isDepthAttachmentUsed();
	if ( !da ) { return; }					// no depth attachment => hardware skips the test too

	const MVKDepthBounds& b = vk.pickRenderState(MVKRenderStateFlag::DepthBounds).depthBounds;
	// VK_EXT_depth_range_unrestricted is not exposed, so both operands are confined to
	// [0,1]; a full [0,1] range can therefore never reject, and reversed-Z only relocates
	// values WITHIN that interval. Anything narrower than the full range can reject.
	bool nt = (b.minDepthBound > 0.0f) || (b.maxDepthBound < 1.0f);
	if ( !nt ) { return; }
	if ( !_dbObs.boundsSet && b.minDepthBound == 0.0f && b.maxDepthBound == 0.0f ) {
		_dbObs.boundsUnset++;				// MVK's (0,0) default masquerading as non-trivial
		return;
	}
	_dbObs.dbNT++;

	bool dt = vk.pickRenderState(MVKRenderStateFlag::DepthTestEnable)
	            .enable.has(MVKRenderStateEnableFlag::DepthTest);
	if (dt && vk.pickRenderState(MVKRenderStateFlag::DepthWriteEnable).depthStencil.depthWriteEnabled) {
		_dbObs.dbNTdw++;					// THE VERDICT: extra fragments reach HiZ's input
	}
	if (subpass->isStencilAttachmentUsed() &&
	    vk.pickRenderState(MVKRenderStateFlag::StencilTestEnable).depthStencil.stencilTestEnabled) {
		const MVKMTLDepthStencilDescriptorData& wm =
			vk.pickRenderState(MVKRenderStateFlag::StencilWriteMask).depthStencil;
		if (wm.frontFaceStencilData.writeMask || wm.backFaceStencilData.writeMask) {
			// Not a kill: the bounds test runs BEFORE the stencil test, so a skipped test
			// corrupts the stencil mask, and a later depth-writing pass keyed on that
			// stencil reaches HiZ one hop away.
			_dbObs.dbNTsw++;
		}
	}
}

// One self-contained line per command buffer, written at end-of-encode. Nothing is held
// for a completion handler: every line is already on disk, so a hard kill (which this
// investigation has had) loses at most the final command buffer rather than the run.
void MVKCommandEncoder::flushDepthBoundsObservations() {
	const char* path = mvkDepthBoundsObsPath();
	if ( !path || !_dbObs.any() ) { return; }
	if (FILE* f = fopen(path, "a")) {
		fprintf(f, "db t=%llu pres=%llu dev=%p draws=%llu dbOn=%llu dbNT=%llu dbNTdw=%llu "
				   "dbNTsw=%llu boundsUnset=%llu cmdBounds=%llu cmdEnT=%llu cmdEnF=%llu "
				   "pipeTotal=%llu pipeStatic=%llu pipeDyn=%llu pipeDynRange=%llu\n",
				(unsigned long long)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull),
				(unsigned long long)mvkDelayLeverPresentCount(),
				(void*)getDevice(),			// DXVK/vkd3d ride in application process via NRI.dll and
											// can hold their own VkDevice — attribute per device
				(unsigned long long)_dbObs.draws, (unsigned long long)_dbObs.dbOn,
				(unsigned long long)_dbObs.dbNT, (unsigned long long)_dbObs.dbNTdw,
				(unsigned long long)_dbObs.dbNTsw, (unsigned long long)_dbObs.boundsUnset,
				(unsigned long long)_dbObs.cmdBounds, (unsigned long long)_dbObs.cmdEnT,
				(unsigned long long)_dbObs.cmdEnF,
				(unsigned long long)_mvkDBPipeTotal.load(std::memory_order_relaxed),
				(unsigned long long)_mvkDBPipeStatic.load(std::memory_order_relaxed),
				(unsigned long long)_mvkDBPipeDyn.load(std::memory_order_relaxed),
				(unsigned long long)_mvkDBPipeDynRange.load(std::memory_order_relaxed));
		fclose(f);
	}
	_dbObs = MVKDepthBoundsObs();
}

// Argument-content observation instrument (disappearing-objects triage): snapshots the
// count word AND the leading blocks of the app's argument buffer for big indirect-count
// draws, at the exact point the clamp/ICB-encode kernel consumes them (same compute
// encoder, serial dispatch order). The completed handler XOR-folds the first `count`
// blocks per field lane: the fold is invariant under block permutation, so GPU-compaction
// reorder does not read as churn, while any content difference in the drawn set does.
// Stale tail blocks (>= count) are excluded from the fold; inter-block stride padding is
// never folded. Analysis note: content may churn LEGITIMATELY frame-to-frame (menu
// slayer breathes/rotates slightly), so verdicts come from comparing churn RATE at equal
// counts across identities, never from churn existing at all.
// CPU-side lane fold over the first `blocks` records of a CPU-readable MTLBuffer.
// Returns false (acc untouched beyond zeroing) when the storage is not CPU-readable —
// which itself is a finding: private storage means the args are GPU-generated and no
// CPU-timeline peek can exist for them.
static bool mvkArgCmpFoldCPU(id<MTLBuffer> buf, VkDeviceSize ofst, uint32_t stride,
							 uint32_t argWords, uint32_t blocks, uint32_t* acc) {
	for (uint32_t w = 0; w < 8; w++) { acc[w] = 0; }
	if ( !buf || buf.storageMode == MTLStorageModePrivate ) { return false; }
	const void* contents = buf.contents;
	if ( !contents ) { return false; }
	const uint32_t* base = (const uint32_t*)((const char*)contents + ofst);
	uint32_t sw = stride / 4;
	for (uint32_t b = 0; b < blocks; b++)
		for (uint32_t w = 0; w < argWords; w++)
			acc[w] ^= base[b * sw + w];
	return true;
}

static uint32_t mvkArgCmpReadCount(id<MTLBuffer> buf, VkDeviceSize ofst) {
	if ( !buf || buf.storageMode == MTLStorageModePrivate ) { return 0; }
	const void* contents = buf.contents;
	if ( !contents ) { return 0; }
	return *(const uint32_t*)((const char*)contents + ofst);
}

// Producer-attribution watch list (MVK_PRODUCER_OBS_FILE). Populated by observeIndirectArgs
// when it sees an arena worth attributing, consumed by observeProducerDispatch on every app
// dispatch thereafter. File-static with a mutex because it must outlive the command buffer
// that discovered the arena — the arming draw is in a LATER command buffer than the
// dispatches it arms (see the header comment on observeProducerDispatch).
struct MVKProducerWatch {
	id<MTLBuffer> countBuf;		// retained for the process lifetime of the diagnostic
	VkDeviceSize countOfst;
	uint32_t maxDrawCount;
};
static std::mutex _mvkProducerWatchLock;
static std::vector<MVKProducerWatch>* _mvkProducerWatch = nullptr;

// Only arenas the user names are watched: the bank is sampled once per dispatch per arena, and
// Some workloads run ~27 dispatches/frame, so watching everything would multiply the log for nothing.
// MVK_PRODUCER_OBS_EQ=<maxDrawCount>[,<maxDrawCount>...]; empty = every observed arena.
static bool mvkProducerWatchWanted(uint32_t maxDrawCount) {
	static const std::vector<uint32_t> wanted = [] {
		std::vector<uint32_t> v;
		const char* s = getenv("MVK_PRODUCER_OBS_EQ");
		if ( !s || !*s ) { return v; }
		for (const char* p = s; *p; ) {
			char* end = nullptr;
			unsigned long n = strtoul(p, &end, 0);
			if (end == p) { break; }
			if (n) { v.push_back((uint32_t)n); }
			p = (*end == ',') ? end + 1 : end;
		}
		return v;
	}();
	if (wanted.empty()) { return true; }
	for (uint32_t w : wanted) { if (w == maxDrawCount) { return true; } }
	return false;
}

static void mvkProducerWatchAdd(id<MTLBuffer> countBuf, VkDeviceSize countOfst, uint32_t maxDrawCount) {
	// ⚠ Gated on the probe's own env var, not just on arg-obs being on. The watch list
	// RETAINS the app's count buffers for the process lifetime, which is a lifetime change —
	// and every raw2/safeB/late baseline was captured in a plain arg-obs configuration, so
	// arming there would silently make those runs non-comparable with their own baselines.
	static const bool enabled = [] {
		const char* s = getenv("MVK_PRODUCER_OBS_FILE");
		return s && *s;
	}();
	if ( !enabled || !countBuf || !mvkProducerWatchWanted(maxDrawCount) ) { return; }
	static const uint32_t kWatchCap = 8;
	std::lock_guard<std::mutex> lock(_mvkProducerWatchLock);
	if ( !_mvkProducerWatch ) { _mvkProducerWatch = new std::vector<MVKProducerWatch>(); }
	for (auto& w : *_mvkProducerWatch) {
		if (w.countBuf == countBuf && w.countOfst == countOfst) { return; }		// already watched
	}
	if (_mvkProducerWatch->size() >= kWatchCap) { return; }
	_mvkProducerWatch->push_back({ [countBuf retain], countOfst, maxDrawCount });
}

void MVKCommandEncoder::observeProducerDispatch(id<MTLComputeCommandEncoder> mtlEncoder, uint64_t shaderHash) {
	static const char* obsPath = getenv("MVK_PRODUCER_OBS_FILE");
	if ( !obsPath || !*obsPath || !mtlEncoder ) { return; }

	// Snapshot under the lock, then release it: the sampling dispatches below must not run
	// with a global lock held, and the watch list only ever grows.
	std::vector<MVKProducerWatch> watch;
	{
		std::lock_guard<std::mutex> lock(_mvkProducerWatchLock);
		if ( !_mvkProducerWatch || _mvkProducerWatch->empty() ) { return; }
		watch = *_mvkProducerWatch;
	}

	static const uint32_t kProdSlotCap = 8192;
	if ( !_prodObsBuf ) {
		_prodObsBuf = [getMTLDevice() newBufferWithLength: kProdSlotCap * sizeof(uint32_t)
												  options: MTLResourceStorageModeShared];	// retained; handler releases
		if ( !_prodObsBuf ) { return; }
		_prodObsTag = new std::vector<uint64_t>();
		id<MTLBuffer> obsBuf = _prodObsBuf;
		std::vector<uint64_t>* tags = _prodObsTag;
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			if (FILE* f = fopen(obsPath, "a")) {
				uint64_t nowMs = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull;
				const uint32_t* raw = (const uint32_t*)obsBuf.contents;
				// prod=<dispatchOrdinal>:<shaderHash>:<watchIdx>/<maxDrawCount>:<countWordValue>,...
				// The ordinal counts app dispatches within this command buffer, so a value
				// that first exceeds the arena's fill between ordinal N and N+1 attributes
				// the write to the kernel whose hash is logged at N+1.
				// ⚠ watchIdx is load-bearing, not decoration. SEVERAL arenas can share one
				// maxDrawCount — three separate buffers carry a 129-capacity arena in real workloads —
				// so without it a reader compares samples taken from DIFFERENT buffers and
				// manufactures transitions that never happened. The first analysis of this
				// log did exactly that and had to be discarded; it was only recoverable
				// because the emission order below is stable (append-only watch list), which
				// allowed de-interleaving by position after the fact.
				fprintf(f, "t=%llu n=%zu prod=", (unsigned long long)nowMs, tags->size() / 2);
				for (size_t i = 0; i + 1 < tags->size(); i += 2) {
					uint64_t packed = (*tags)[i];	// ordinal<<32 | watchIdx<<24 | maxDrawCount
					fprintf(f, "%s%u:%016llx:%u/%u:%u", i ? "," : "",
							(uint32_t)(packed >> 32), (unsigned long long)(*tags)[i + 1],
							(uint32_t)((packed >> 24) & 0xFFu), (uint32_t)(packed & 0xFFFFFFu),
							raw[i / 2]);
				}
				fputc('\n', f);
				fclose(f);
			}
			delete tags;
			[obsBuf release];
		}];
	}
	if ( !_prodObsTag ) { return; }
	// the sampling dispatches below READ count words the app dispatch just encoded may have
	// written; a concurrent encoder does not order them without a barrier.
	if (needsInternalComputeBarrier()) { [mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }

	typedef struct { uint32_t srcOffset, dstOffset, size; } MVKObsCopyInfo;	// = shader-side CopyInfo
	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	for (auto& w : watch) {
		if (_prodObsTag->size() / 2 >= kProdSlotCap) { break; }				// bank full
		uint32_t slot = (uint32_t)(_prodObsTag->size() / 2);
		// ordinal<<32 | watchIdx<<24 | maxDrawCount. maxDrawCount is bounded by
		// kMVKMaxIndirectDrawCount (2^20) so 24 bits hold it, and the watch list is capped at
		// 8 entries so the index fits in the byte above.
		uint32_t watchIdx = (uint32_t)(&w - watch.data());
		_prodObsTag->push_back(((uint64_t)_prodObsDispatchOrdinal << 32) |
							   ((uint64_t)(watchIdx & 0xFFu) << 24) |
							   (uint64_t)(w.maxDrawCount & 0xFFFFFFu));
		_prodObsTag->push_back(shaderHash);
		MVKObsCopyInfo copyInfo = { 0, 0, (uint32_t)sizeof(uint32_t) };
		state.bindPipeline(mtlEncoder, getCommandEncodingPool()->getCmdCopyBufferBytesMTLComputePipelineState());
		state.bindBuffer(mtlEncoder, w.countBuf, w.countOfst, 0);
		state.bindBuffer(mtlEncoder, _prodObsBuf, slot * sizeof(uint32_t), 1);
		state.bindStructBytes(mtlEncoder, &copyInfo, 2);
		// cmdCopyBufferBytes is a single-thread serial loop, like observeIndirectCount's.
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	}
	// ...and the samples complete before a LATER app dispatch can overwrite a sampled word.
	if (needsInternalComputeBarrier()) { [mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers]; }
	_prodObsDispatchOrdinal++;
}

void MVKCommandEncoder::observeIndirectArgs(id<MTLComputeCommandEncoder> mtlEncoder,
											id<MTLBuffer> srcBuf, VkDeviceSize srcOfst,
											uint32_t srcStride, uint32_t argWords,
											id<MTLBuffer> countBuf, VkDeviceSize countOfst,
											uint32_t maxDrawCount, bool viaICB) {
	static const char* obsPath = getenv("MVK_ARG_OBS_FILE");
	if ( !obsPath || !*obsPath ) { return; }
	static const bool cmpEnabled = [] {
		const char* s = getenv("MVK_ARG_CMP");
		return s && *s && strcmp(s, "0") != 0;
	}();
#if MVK_ENABLE_TEST_KNOBS
	static const bool cmpPoison = [] {
		const char* s = getenv("MVK_ARG_CMP_TEST_POISON");
		return mvkTestKnobOn(s);
	}();
#else
	static constexpr bool cmpPoison = false;
#endif
	// MVK_ARG_OBS_RAW=<N>: slots whose copiedBlocks <= N additionally log every copied
	// block's raw words (argraw= lines). Fold granularity cannot separate a rare
	// substituted record from legitimate per-frame churn; raw records name the victim
	// record, the wrong value, and (searched against other batches) the donor.
	static const uint32_t rawCap = [] {
		const char* s = getenv("MVK_ARG_OBS_RAW");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 0u;
	}();
	static const uint32_t obsThreshold = [] {
		const char* s = getenv("MVK_ARG_OBS_THRESHOLD");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : 1024u;
	}();
	static const uint32_t obsMaxBytes = [] {
		const char* s = getenv("MVK_ARG_OBS_MAXBYTES");
		return s ? (uint32_t)strtoul(s, nullptr, 0) : (256u * 1024u);
	}();
	// MVK_ARG_OBS_LATE=1: arm the late re-read bank (see MVKArgObsSlot::lateBuf). The
	// draw-time bank samples in the consumer's own serial encoder — the driver's
	// consumption instant — so it cannot distinguish "the record was never written" from
	// "the record had not landed YET". The late bank looks at a time no producer can
	// still be in flight, which makes that distinction binary.
	static const bool lateEnabled = [] {
		const char* s = getenv("MVK_ARG_OBS_LATE");
		return s && *s && strcmp(s, "0") != 0;
	}();
	if (maxDrawCount < obsThreshold) { return; }
	if (srcStride % 4 || argWords == 0 || argWords > 8 || srcStride < argWords * 4) { return; }

	static const uint32_t kArgObsSlotCap = 8;
	if (_argObs && _argObs->size() >= kArgObsSlotCap) { return; }

	// The copy region covers whole strided blocks but stops at the last block's real
	// argument words, so it never reads past the app buffer's final record.
	uint32_t strideWords = srcStride / 4;
	uint32_t maxBlocks = (obsMaxBytes / 4 < argWords) ? 0
						 : 1 + (obsMaxBytes / 4 - argWords) / strideWords;
	uint32_t blocks = std::min(maxDrawCount, maxBlocks);
	if (blocks == 0) { return; }
	uint32_t copyWords = (blocks - 1) * strideWords + argWords;

	// Fetched BEFORE anything is allocated or recorded: without the copy kernel no bank can
	// be filled, and a recorded-but-unfilled slot would publish uninitialised MTLBuffer
	// contents as the app's count word on the argrawcount= line, whose whole purpose is to
	// treat an out-of-range word as evidence.
	id<MTLComputePipelineState> cps = getCommandEncodingPool()->getCmdObsCopyWordsMTLComputePipelineState();
	if ( !cps ) { return; }

	id<MTLBuffer> obsBuf = [getMTLDevice() newBufferWithLength: (1 + copyWords) * sizeof(uint32_t)
													   options: MTLResourceStorageModeShared];	// retained; handler releases
	if ( !obsBuf ) { return; }
	// Same layout as obsBuf (word 0 = count, then the argument prefix). A failed allocation
	// leaves the slot late-unarmed rather than dropping it; the readout marks it.
	NSUInteger bankLen = (1 + copyWords) * sizeof(uint32_t);
	id<MTLBuffer> lateBuf = lateEnabled ? [getMTLDevice() newBufferWithLength: bankLen
																	 options: MTLResourceStorageModeShared] : nil;
	id<MTLBuffer> endBuf  = lateBuf ? [getMTLDevice() newBufferWithLength: bankLen
																 options: MTLResourceStorageModeShared] : nil;
	if (lateBuf && !endBuf) { [lateBuf release]; lateBuf = nil; }	// both banks or neither

	if ( !_argObs ) {
		_argObs = new std::vector<MVKArgObsSlot>();
		std::vector<MVKArgObsSlot>* slots = _argObs;
		if (cmpEnabled) {
			// S fold: runs on Metal's scheduled callback — the command buffer is
			// committed, dependencies resolved, execution imminent. The app can no
			// longer legally write the argument range, so this is the CPU-timeline
			// ground truth of "what was there when the GPU started".
			[_mtlCmdBuffer addScheduledHandler: ^(id<MTLCommandBuffer> mcb) {
				for (MVKArgObsSlot& slot : *slots) {
					slot.schedCount = mvkArgCmpReadCount(slot.countBuf, slot.countOfst);
					uint32_t foldBlocks = std::min(std::min(slot.schedCount, slot.maxDrawCount),
												   slot.copiedBlocks);
					if (mvkArgCmpFoldCPU(slot.srcBuf, slot.srcOfst, slot.stride,
										 slot.argWords, foldBlocks, slot.schedFold)) {
						slot.peek |= 2;
					}
					if (cmpPoison) { slot.schedFold[0] ^= 1; }
				}
			}];
		}
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			if (FILE* f = fopen(obsPath, "a")) {
				uint64_t nowMs = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull;
				uint32_t gAcc[8][8] = {};
				uint32_t gCount[8] = {};
				fprintf(f, "t=%llu an=%zu args=", (unsigned long long)nowMs, slots->size());
				for (size_t s = 0; s < slots->size(); s++) {
					const MVKArgObsSlot& slot = (*slots)[s];
					const uint32_t* words = (const uint32_t*)slot.buf.contents;
					uint32_t count = std::min(words[0], slot.maxDrawCount);
					uint32_t foldBlocks = std::min(count, slot.copiedBlocks);
					uint32_t sw = slot.stride / 4;
					uint32_t* acc = gAcc[s];
					for (uint32_t b = 0; b < foldBlocks; b++)
						for (uint32_t w = 0; w < slot.argWords; w++)
							acc[w] ^= words[1 + b * sw + w];
					gCount[s] = count;
					fprintf(f, "%s%u:%u:%c:%u:%u:", s ? "," : "", count, slot.maxDrawCount,
							slot.viaICB ? 'i' : 'c', slot.stride, slot.copiedBlocks);
					for (uint32_t w = 0; w < slot.argWords; w++)
						fprintf(f, "%s%08x", w ? "." : "", acc[w]);
				}
				fputc('\n', f);
				// De-censored count word. Every other line reports min(raw, maxDrawCount);
				// 3,648 raw2 slot-samples logged count == max, so the clamp was hiding
				// whatever the app's count word actually held — including every whole-arena
				// event the misroute reading rests on. A raw word far above max, or
				// non-monotone garbage, is count-word corruption or aliasing, which no
				// record-writer defect explains and which the driver exoneration (no DIRECT
				// driver writes to these buffers) does not cover.
				// argrawcount=<raw>:<max>:<c|i> per slot, one line per command buffer.
				fprintf(f, "t=%llu argrawcount=", (unsigned long long)nowMs);
				for (size_t s = 0; s < slots->size(); s++) {
					const MVKArgObsSlot& slot = (*slots)[s];
					const uint32_t* words = (const uint32_t*)slot.buf.contents;
					fprintf(f, "%s%u:%u:%c", s ? "," : "", words[0], slot.maxDrawCount,
							slot.viaICB ? 'i' : 'c');
				}
				fputc('\n', f);
				// argaddr=<max>:<c|i>:<countWordGPUAddr>:<argBaseGPUAddr> per slot. Producer
				// attribution: the count word is written by an engine compute kernel we cannot
				// name from the draw side, and every arena is MTLStorageModePrivate, so the
				// only durable identity these buffers have is their GPU address. Logging it
				// lets a dispatch-side probe (MVK_PRODUCER_OBS_FILE) be pointed at the exact
				// word, and lets arenas be matched across frames and across runs.
				fprintf(f, "t=%llu argaddr=", (unsigned long long)nowMs);
				for (size_t s = 0; s < slots->size(); s++) {
					const MVKArgObsSlot& slot = (*slots)[s];
					fprintf(f, "%s%u:%c:%llx:%llx", s ? "," : "", slot.maxDrawCount,
							slot.viaICB ? 'i' : 'c',
							(unsigned long long)slot.countAddr, (unsigned long long)slot.srcAddr);
				}
				fputc('\n', f);
				if (rawCap) {
					// argraw=<count>:<max>:<c|i>:<b0w0.b0w1...>;<b1w0...>;... per qualifying
					// slot — raw dumps cover ALL copiedBlocks (including the never-drawn
					// tail), unlike the fold, so stale tail records are visible too.
					bool first = true;
					for (size_t s = 0; s < slots->size(); s++) {
						const MVKArgObsSlot& slot = (*slots)[s];
						if (slot.copiedBlocks > rawCap) { continue; }
						if (first) { fprintf(f, "t=%llu argraw=", (unsigned long long)nowMs); }
						const uint32_t* words = (const uint32_t*)slot.buf.contents;
						uint32_t sw = slot.stride / 4;
						fprintf(f, "%s%u:%u:%c:", first ? "" : ",", gCount[s],
								slot.maxDrawCount, slot.viaICB ? 'i' : 'c');
						first = false;
						for (uint32_t b = 0; b < slot.copiedBlocks; b++) {
							if (b) { fputc(';', f); }
							for (uint32_t w = 0; w < slot.argWords; w++)
								fprintf(f, "%s%x", w ? "." : "", words[1 + b * sw + w]);
						}
					}
					if (!first) { fputc('\n', f); }
				}
				// MVK_ARG_OBS_LATE readout — two banks, emitted with the same shape:
				//   arglate= / argraw_late=  the SOUND sample, taken at the first encoder
				//        boundary after the draw. The verdict is read from this one.
				//   argend= / argraw_end=    the same read repeated at end of encode
				//        session. Its only job is to catch contamination: if it differs
				//        from the late sample, something later in this command buffer wrote
				//        the arena, and an end-of-buffer-only instrument would have
				//        reported that write as a record landing late.
				// Every field is prefixed by the SLOT INDEX, so the k-th field of these
				// lines is not silently a different slot from the k-th field of args= when
				// a bank allocation failed.
				// ⚠ A slot whose dispatch never ran prints `<slot>:x` and nothing else.
				// It must NOT be inferred from the payload: an unfilled bank is stamped
				// 0xFF, and XOR-folding an EVEN number of 0xffffffff words yields exactly
				// 00000000 — the "this position holds nothing" signature the whole
				// investigation keys on.
				for (int bank = 0; bank < 2; bank++) {
					bool anyBank = false;
					for (size_t s = 0; s < slots->size(); s++)
						if ((*slots)[s].lateBuf) { anyBank = true; break; }
					if ( !anyBank ) { break; }
					const char* foldTag = bank ? "argend=" : "arglate=";
					const char* rawTag  = bank ? "argraw_end=" : "argraw_late=";
					// <slot>:<rawCount>:<clampedCount>:<max>:<c|i>:<stride>:<blocks>:<lanes>
					fprintf(f, "t=%llu %s", (unsigned long long)nowMs, foldTag);
					bool first = true;
					for (size_t s = 0; s < slots->size(); s++) {
						const MVKArgObsSlot& slot = (*slots)[s];
						if ( !slot.lateBuf ) { continue; }
						if ( !first ) { fputc(',', f); }
						first = false;
						if ( !(bank ? slot.endDone : slot.lateDone) ) { fprintf(f, "%zu:x", s); continue; }
						const uint32_t* lw = (const uint32_t*)(bank ? slot.endBuf : slot.lateBuf).contents;
						uint32_t lateCount = std::min(lw[0], slot.maxDrawCount);
						uint32_t foldBlocks = std::min(lateCount, slot.copiedBlocks);
						uint32_t sw = slot.stride / 4;
						uint32_t acc[8] = {};
						for (uint32_t b = 0; b < foldBlocks; b++)
							for (uint32_t w = 0; w < slot.argWords; w++)
								acc[w] ^= lw[1 + b * sw + w];
						fprintf(f, "%zu:%u:%u:%u:%c:%u:%u:", s, lw[0], lateCount,
								slot.maxDrawCount, slot.viaICB ? 'i' : 'c',
								slot.stride, slot.copiedBlocks);
						for (uint32_t w = 0; w < slot.argWords; w++)
							fprintf(f, "%s%08x", w ? "." : "", acc[w]);
					}
					fputc('\n', f);
					if (rawCap) {
						// <slot>:<rawCount>:<clampedCount>:<max>:<c|i>:<records> — the raw
						// count is carried here too, so a record verdict never needs a
						// second line to know whether its bank was filled.
						bool firstRaw = true;
						for (size_t s = 0; s < slots->size(); s++) {
							const MVKArgObsSlot& slot = (*slots)[s];
							if ( !slot.lateBuf || slot.copiedBlocks > rawCap ) { continue; }
							if (firstRaw) { fprintf(f, "t=%llu %s", (unsigned long long)nowMs, rawTag); }
							else { fputc(',', f); }
							firstRaw = false;
							if ( !(bank ? slot.endDone : slot.lateDone) ) { fprintf(f, "%zu:x", s); continue; }
							const uint32_t* lw = (const uint32_t*)(bank ? slot.endBuf : slot.lateBuf).contents;
							uint32_t sw = slot.stride / 4;
							fprintf(f, "%zu:%u:%u:%u:%c:", s, lw[0],
									std::min(lw[0], slot.maxDrawCount), slot.maxDrawCount,
									slot.viaICB ? 'i' : 'c');
							for (uint32_t b = 0; b < slot.copiedBlocks; b++) {
								if (b) { fputc(';', f); }
								for (uint32_t w = 0; w < slot.argWords; w++)
									fprintf(f, "%s%x", w ? "." : "", lw[1 + b * sw + w]);
							}
						}
						if (!firstRaw) { fputc('\n', f); }
					}
				}
				if (cmpEnabled) {
					// Second line, same timestamp: per slot
					// <count>:<max>:<c|i>:<peek>:<encCount>:<E lanes>/<schedCount>:<S lanes>/<G lanes>
					// E folds over encode-time count, S and G over their own counts —
					// lanes compare directly whenever the counts agree.
					fprintf(f, "t=%llu argcmp=", (unsigned long long)nowMs);
					for (size_t s = 0; s < slots->size(); s++) {
						const MVKArgObsSlot& slot = (*slots)[s];
						fprintf(f, "%s%u:%u:%c:%u:%u:", s ? "," : "", gCount[s],
								slot.maxDrawCount, slot.viaICB ? 'i' : 'c',
								slot.peek, slot.encCount);
						for (uint32_t w = 0; w < slot.argWords; w++)
							fprintf(f, "%s%08x", w ? "." : "", slot.encFold[w]);
						fprintf(f, "/%u:", slot.schedCount);
						for (uint32_t w = 0; w < slot.argWords; w++)
							fprintf(f, "%s%08x", w ? "." : "", slot.schedFold[w]);
						fputc('/', f);
						for (uint32_t w = 0; w < slot.argWords; w++)
							fprintf(f, "%s%08x", w ? "." : "", gAcc[s][w]);
					}
					fputc('\n', f);
				}
				fclose(f);
			}
			for (const MVKArgObsSlot& slot : *slots) {
				[slot.buf release];
				[slot.lateBuf release];
				[slot.endBuf release];
				[slot.srcBuf release];
				[slot.countBuf release];
			}
			delete slots;
		}];
	}
	MVKArgObsSlot slot{};
	slot.buf = obsBuf;
	slot.maxDrawCount = maxDrawCount;
	slot.stride = srcStride;
	slot.argWords = argWords;
	slot.copiedBlocks = blocks;
	slot.viaICB = viaICB;
	slot.lateBuf = lateBuf;
	slot.endBuf = endBuf;
	slot.copyWords = copyWords;
	// Captured here, not in the completed handler: the buffers are only retained by the slot
	// in the compare/late configurations, and gpuAddress on a released buffer is undefined.
	slot.countAddr = countBuf ? ([countBuf gpuAddress] + countOfst) : 0;
	slot.srcAddr = srcBuf ? ([srcBuf gpuAddress] + srcOfst) : 0;
	// Arm producer attribution for this arena. Harmless when MVK_PRODUCER_OBS_FILE is unset
	// (observeProducerDispatch returns immediately), and the list is deduplicated, so the
	// steady state is a handful of entries no matter how many frames run.
	mvkProducerWatchAdd(countBuf, countOfst, maxDrawCount);
	if (cmpEnabled || lateBuf) {
		// The late re-dispatch happens after this command's encoding has returned, so the
		// app's buffers must be kept alive by the slot, exactly as the compare arm does.
		// ⚠ This is a lifetime change relative to a plain MVK_ARG_OBS_FILE run — though not
		// in configurations where the runtime requires
		// MVK_CONFIG_RETAIN_CB_REFERENCES=1 and Metal already retains every bound resource
		// for the command buffer's life.
		slot.srcBuf = [srcBuf retain];
		slot.srcOfst = srcOfst;
		slot.countBuf = [countBuf retain];
		slot.countOfst = countOfst;
	}
	if (cmpEnabled) {
		slot.encCount = mvkArgCmpReadCount(countBuf, countOfst);
		uint32_t encBlocks = std::min(std::min(slot.encCount, maxDrawCount), blocks);
		if (mvkArgCmpFoldCPU(srcBuf, srcOfst, srcStride, argWords, encBlocks, slot.encFold)) {
			slot.peek |= 1;
		}
	}
	_argObs->push_back(slot);

	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, cps);
	uint32_t oneWord = 1;
	state.bindBuffer(mtlEncoder, countBuf, countOfst, 0);
	state.bindBuffer(mtlEncoder, obsBuf, 0, 1);
	state.bindStructBytes(mtlEncoder, &oneWord, 2);
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	state.bindBuffer(mtlEncoder, srcBuf, srcOfst, 0);
	state.bindBuffer(mtlEncoder, obsBuf, sizeof(uint32_t), 1);
	state.bindStructBytes(mtlEncoder, &copyWords, 2);
	NSUInteger tew = cps.threadExecutionWidth;
	if (getMetalFeatures().nonUniformThreadgroups) {
		[mtlEncoder dispatchThreads: MTLSizeMake(copyWords, 1, 1)
			  threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
	} else {
		[mtlEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(copyWords, tew), 1, 1)
				   threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
	}
}

// MVK_ARG_OBS_LATE: the late re-read arm. Every record in the disappearing-objects
// evidence was sampled by observeIndirectArgs from inside the consumer's own serial
// compute encoder — the driver's consumption instant — so "the intended record is never
// in memory" was not independent of the hypothesis it was meant to exclude: a GPU-side
// race in which the engine's record stores land after its count becomes visible produces
// exactly that log on every frame, because the instrument never looks later.
//
// Verdict is read from the lateBuf sample:
//   intended record present late at a counted-but-unwritten position -> the draw-time read
//     was early: a memory-visibility defect, and it is OURS;
//   donor still there late -> the record truly was never written: engine-side.
//
// ⚠ Two properties this has to hold at once, and they pull in opposite directions.
// SOUND: the sample must not fold in anything the app legitimately writes to the same
// arena after the observed draw — a later culling pass refilling the ring produces
// byte-for-byte the same evidence as a record landing late, and would indict the driver
// on the engine's own writes. LATE: the sample must be strictly after the producer.
// Sampling at the first encoder boundary after the draw satisfies both; sampling at the
// end of the encode session satisfies only the second, so endBuf exists purely as a
// contamination probe (lateBuf != endBuf => something later wrote the arena).
void MVKCommandEncoder::flushLateArgObservations(bool atSessionEnd) {
	if ( !_argObs ) { return; }
	bool anyPending = false;
	for (const MVKArgObsSlot& slot : *_argObs) {
		if (slot.lateBuf && !(atSessionEnd ? slot.endDone : slot.lateDone)) { anyPending = true; break; }
	}
	if ( !anyPending ) { return; }

	id<MTLComputePipelineState> cps = getCommandEncodingPool()->getCmdObsCopyWordsMTLComputePipelineState();
	if ( !cps ) { return; }		// slots stay marked not-done; the readout prints them as unfilled

	// Called once every encoder is closed, so this encoder executes after all of them.
	// Ordering is not visibility on its own: the barrier fence matrix is what carries a
	// producer's stores across an encoder boundary for resources reached by raw GPU address
	// through argument buffers, which Metal's hazard tracking cannot see. Wait on the
	// current fence of EVERY stage — the same set syncFences() waits on to hand this
	// command buffer's state to the next one, and a strict superset of the stage-scoped
	// wait any real consumer performs. Skipping index 0 mirrors syncFences(): index 0 is
	// the cross-command-buffer handoff fence and a zero index means this context has
	// nothing outstanding for that stage.
	id<MTLComputeCommandEncoder> enc = [_mtlCmdBuffer computeCommandEncoderWithDispatchType: MTLDispatchTypeSerial];
	if ( !enc ) { return; }
	noteMTLEncoderOpened(kMVKEncoderCountCompute);
	_cmdBuffer->setMetalObjectLabel(enc, atSessionEnd ? @"ArgObs end re-read" : @"ArgObs late re-read");
	bool useFences = getDevice()->barriersUseFences();
	MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
	auto& fenceSlots = _pEncodingContext->fenceSlots;
	if (useFences && mvkQueue) {
		for (int i = 0; i < kMVKBarrierStageCount; i++) {
			uint64_t waitMask = fenceSlots.unionPendingForProducer(i);
			if (fenceSlots.update[i] >= 0) { waitMask |= (1ull << fenceSlots.update[i]); }
			while (waitMask) {
				int slot = __builtin_ctzll(waitMask);
				waitMask &= (waitMask - 1);
				[enc waitForFence: mvkQueue->getFence((MVKBarrierStage)i, slot)];
				if (i == kMVKBarrierStageCompute) {
					_pEncodingContext->crossStageWaitedComputeSlots |= (1ull << slot);
				}
			}
		}
	}
	id<MTLFence> serialFence = _device->getEncoderSerialFence();
	if (serialFence) { [enc waitForFence: serialFence]; }

	// Bound directly rather than through MVKMetalComputeCommandEncoderState: that cache is
	// keyed to the encoder the encode session owns, and this one is created and ended
	// entirely inside this function. The two dispatches are ordered by MTLDispatchTypeSerial.
	NSUInteger tew = cps.threadExecutionWidth;
	bool nonUniform = getMetalFeatures().nonUniformThreadgroups;
	[enc setComputePipelineState: cps];
	for (MVKArgObsSlot& slot : *_argObs) {
		if ( !slot.lateBuf ) { continue; }
		if (atSessionEnd ? slot.endDone : slot.lateDone) { continue; }
		id<MTLBuffer> dst = atSessionEnd ? slot.endBuf : slot.lateBuf;
		uint32_t oneWord = 1;
		[enc setBuffer: slot.countBuf offset: slot.countOfst atIndex: 0];
		[enc setBuffer: dst offset: 0 atIndex: 1];
		[enc setBytes: &oneWord length: sizeof(oneWord) atIndex: 2];
		[enc dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
		[enc setBuffer: slot.srcBuf offset: slot.srcOfst atIndex: 0];
		[enc setBuffer: dst offset: sizeof(uint32_t) atIndex: 1];
		[enc setBytes: &slot.copyWords length: sizeof(uint32_t) atIndex: 2];
		if (nonUniform) {
			[enc dispatchThreads: MTLSizeMake(slot.copyWords, 1, 1)
			   threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		} else {
			[enc dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(slot.copyWords, tew), 1, 1)
					threadsPerThreadgroup: MTLSizeMake(tew, 1, 1)];
		}
		(atSessionEnd ? slot.endDone : slot.lateDone) = true;
	}

	// ⚠ The edge that makes the read sound, and the one the first cut of this function
	// omitted. Waiting without updating leaves this encoder a sink with no outgoing
	// dependency: anything encoded after it — including the next VkCommandBuffer of the
	// same submit, since MVKQueueFullCommandBufferSubmission puts them all in ONE
	// MTLCommandBuffer — could write the arena concurrently with the read, and a
	// next-frame fill landing in the sampled slot would read back as "the intended record
	// IS present late", i.e. as a false indictment of the driver in exactly the direction
	// this experiment exists to decide. Re-signalling the same indices (without bumping
	// them, so the bookkeeping is untouched) puts the read ahead of any consumer that a
	// later setBarrier() points at those fences, and ahead of syncFences()'s handoff.
	if (useFences && mvkQueue) {
		for (int i = 0; i < kMVKBarrierStageCount; i++) {
			if (fenceSlots.update[i] < 0) { continue; }
			[enc updateFence: mvkQueue->getFence((MVKBarrierStage)i, fenceSlots.update[i])];
		}
	}
	if (serialFence) { [enc updateFence: serialFence]; }	// keep FORCE_ENCODER_SERIALIZATION honest
	[enc endEncoding];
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
#if MVK_ENABLE_TEST_KNOBS
	static bool blinded = mvkTestKnobOn(getenv("MVK_TEMPALLOC_TEST_NO_SITE_ATTRIB"));
	return blinded;
#else
	return false;
#endif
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


MVKCommandEncoder::MVKRTScratchSlice MVKCommandEncoder::acquireRTCompactIFBBuffer(NSUInteger minBytes,
																					id<MTLComputeCommandEncoder> mtlEncoder) {
	static constexpr uint16_t kMVKRTCompactIFBRingSlots = 32;
	NSUInteger slotAlign = std::max<NSUInteger>(getMetalFeatures().mtlBufferAlignment, 64);
	NSUInteger minSlotBytes = mvkAlignByteCount(std::max<NSUInteger>(minBytes, slotAlign), slotAlign);
	if (_rtCompactIFBBuf && _rtCompactIFBRingCap > 0) {
		NSUInteger rawSlotBytes = _rtCompactIFBBuf->_length / _rtCompactIFBRingCap;
		NSUInteger cachedSlotBytes = (rawSlotBytes / slotAlign) * slotAlign;
		if (cachedSlotBytes >= minSlotBytes) {
			uint16_t slotIdx = (mtlEncoder && _rtCompactIFBLastEncoder == mtlEncoder) ? _rtCompactIFBRingCursor : 0;
			bool needBarrier = (slotIdx == 0) && mtlEncoder && (_rtCompactIFBLastEncoder == mtlEncoder) && needsInternalComputeBarrier();
			_rtCompactIFBRingCursor = static_cast<uint16_t>((static_cast<uint32_t>(slotIdx) + 1u) % _rtCompactIFBRingCap);
			_rtCompactIFBLastEncoder = mtlEncoder;
			return { _rtCompactIFBBuf, _rtCompactIFBBuf->_offset + (static_cast<NSUInteger>(slotIdx) * cachedSlotBytes), needBarrier };
		}
	}
	static constexpr NSUInteger kMVKRTCompactIFBMaxRingBytes = 16ull * 1024ull * 1024ull;
	uint16_t ringCap = kMVKRTCompactIFBRingSlots;
	NSUInteger maxBufLen = std::min<NSUInteger>(getMetalFeatures().maxMTLBufferSize, kMVKRTCompactIFBMaxRingBytes);
	if (minSlotBytes > (maxBufLen / ringCap)) {
		ringCap = static_cast<uint16_t>(std::max<NSUInteger>(1u, maxBufLen / minSlotBytes));
	}
	NSUInteger totalRingBytes = minSlotBytes * ringCap;
	const MVKMTLBufferAllocation* alloc = getTempMTLBuffer(totalRingBytes, true);
	if ( !alloc ) { return {}; }
	if ( !alloc->isEmergency() ) {
		_rtCompactIFBBuf = alloc;
		_rtCompactIFBRingCap = ringCap;
		_rtCompactIFBRingCursor = (ringCap > 1) ? 1 : 0;
		_rtCompactIFBLastEncoder = mtlEncoder;
	}
	return { alloc, alloc->_offset, false };
}

const MVKMTLBufferAllocation* MVKCommandEncoder::acquireRTShadowHitSBTInd2Buffer(NSUInteger minBytes,
																				  id<MTLComputeCommandEncoder> mtlEncoder) {
	if (_rtShadowHitSBTInd2Buf && _rtShadowHitSBTInd2Buf->_length >= minBytes) {
		if (mtlEncoder && _rtShadowHitSBTInd2LastEncoder == mtlEncoder && needsInternalComputeBarrier()) {
			[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		_rtShadowHitSBTInd2LastEncoder = mtlEncoder;
		return _rtShadowHitSBTInd2Buf;
	}
	const MVKMTLBufferAllocation* alloc = getTempMTLBuffer(minBytes, true);
	if (alloc && !alloc->isEmergency()) {
		_rtShadowHitSBTInd2Buf = alloc;
		_rtShadowHitSBTInd2LastEncoder = mtlEncoder;
	}
	return alloc;
}

const MVKMTLBufferAllocation* MVKCommandEncoder::acquireGSIndirectScratchBuffer(
	uint32_t slot, NSUInteger minBytes, NSUInteger fallbackBytes, id<MTLComputeCommandEncoder> mtlEncoder) {
	if (!_mtlCmdBuffer || slot >= kMVKGSIndirectScratchSlotCount) { return nullptr; }
	minBytes = std::max<NSUInteger>(minBytes, 16u);
	if (_pDeferredEncodeState && _pDeferredEncodeState->gsIndirectScratchBufs[slot] &&
		_pDeferredEncodeState->gsIndirectScratchBufs[slot]->_length >= minBytes) {
		if (mtlEncoder && _pDeferredEncodeState->gsIndirectScratchLastEnc[slot] == mtlEncoder && needsInternalComputeBarrier()) {
			[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
		}
		_pDeferredEncodeState->gsIndirectScratchLastEnc[slot] = mtlEncoder;
		return _pDeferredEncodeState->gsIndirectScratchBufs[slot];
	}
	auto cacheSlot = [&](const MVKMTLBufferAllocation* a) {
		if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
		_pDeferredEncodeState->gsIndirectScratchBufs[slot] = a;
		_pDeferredEncodeState->gsIndirectScratchLastEnc[slot] = mtlEncoder;
		_pDeferredEncodeState->hasGSIndirectScratch = true;
	};
	// Graceful OOM step-down: if an expanded (> defaultArenaBytes) request is
	// refused under memory pressure, try fallbackBytes before letting getTempMTLBuffer() latch
	// noteEncodingOutOfMemory().
	if (fallbackBytes > 0 && minBytes > fallbackBytes) {
		if (const MVKMTLBufferAllocation* expAlloc = tryGetTempMTLBuffer(minBytes, true, false)) {
			cacheSlot(expAlloc);
			return expAlloc;
		}
		minBytes = std::max<NSUInteger>(fallbackBytes, 16u);
		if (_pDeferredEncodeState && _pDeferredEncodeState->gsIndirectScratchBufs[slot] &&
			_pDeferredEncodeState->gsIndirectScratchBufs[slot]->_length >= minBytes) {
			if (mtlEncoder && _pDeferredEncodeState->gsIndirectScratchLastEnc[slot] == mtlEncoder && needsInternalComputeBarrier()) {
				[mtlEncoder memoryBarrierWithScope: MTLBarrierScopeBuffers];
			}
			_pDeferredEncodeState->gsIndirectScratchLastEnc[slot] = mtlEncoder;
			return _pDeferredEncodeState->gsIndirectScratchBufs[slot];
		}
	}
	const MVKMTLBufferAllocation* alloc = getTempMTLBuffer(minBytes, true);
	if (alloc && !alloc->isEmergency()) {
		cacheSlot(alloc);
	}
	return alloc;
}

void MVKCommandEncoder::clearGSIndirectScratchBuffers() {
	if (_pDeferredEncodeState && _pDeferredEncodeState->hasGSIndirectScratch) {
		for (uint32_t i = 0; i < kMVKGSIndirectScratchSlotCount; i++) {
			_pDeferredEncodeState->gsIndirectScratchBufs[i] = nullptr;
			_pDeferredEncodeState->gsIndirectScratchLastEnc[i] = nil;
		}
		_pDeferredEncodeState->hasGSIndirectScratch = false;
		maybeDeleteDeferredEncodeState();
	}
}

const MVKMTLBufferAllocation* MVKCommandEncoder::getTempMTLBuffer(NSUInteger length, bool isPrivate, bool isDedicated,
                                                                  const char* siteFile, int siteLine, bool latchOnOOM) {
    MVKMTLBufferAllocation* mtlBuffAlloc = getCommandEncodingPool()->acquireMTLBufferAllocation(length, isPrivate, isDedicated);
    // ⚠  : a null allocation must NOT get a completion handler — the block would
    // dereference it when the command buffer completes, converting a reported OOM into a crash
    // later. Callers already test the returned pointer (16 guards, 24 operands, all previously
    // dead because the allocator wrapped a nil MTLBuffer in a non-null object). Same shape as
    // getTempMeshDrawsICB() below.
    // ⚠  : the emergency region is owned by the MVKMTLBufferAllocator and is NEVER
    // returned, so it must not get a completion handler either — one handler per refused request
    // would be a lie about ownership even though the pool's own early-out makes returnToPool() a
    // no-op. A refusal, served or not, latches the command buffer's result here: this function is
    // the funnel 100 of the 101 consumers pass through, which is why the fix needs no site edits.
    bool isEmergency = mtlBuffAlloc && mtlBuffAlloc->isEmergency();
    // recorded BEFORE noteEncodingOutOfMemory, so a refusal is attributed to the site that
    // asked rather than to whatever the latch does next.
    if (mvkTempAllocObsIsOn()) {
        mvkTempAllocObsNote(siteFile, siteLine, length, isPrivate, isDedicated,
                            !mtlBuffAlloc ? 2 : (isEmergency ? 1 : 0),
                            std::max<NSUInteger>(kMVKEmergencyRegionLength, getMetalFeatures().mtlBufferAlignment));
    }
    if (mtlBuffAlloc && !isEmergency && _mtlCmdBuffer) {
        MVKCommandPool* cmdPool = _cmdBuffer->getCommandPool();
        MVKDevice* mvkDev = getDevice();
        cmdPool->retain();
        beginAsyncCompletion();
        [_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
            mtlBuffAlloc->returnToPool();
            cmdPool->release();
            mvkDev->endAsyncCompletion();
        }];
    }
    if ( !mtlBuffAlloc || isEmergency ) {
        if ( !latchOnOOM ) { return nullptr; }
        noteEncodingOutOfMemory();
    }
    return mtlBuffAlloc;
}

void MVKCommandEncoder::noteEncodingOutOfMemory() {
	// Live submission encode: latch per-submission so concurrent SIMULTANEOUS_USE submits never
	// race on or corrupt _cmdBuffer->_configurationResult. Prefill encode (_cmdSubmission == nullptr,
	// which excludes SIMULTANEOUS_USE in begin()) still latches on _cmdBuffer.
	if (_cmdSubmission) {
		_cmdSubmission->setConfigurationResult(VK_ERROR_OUT_OF_DEVICE_MEMORY);
	} else {
		_cmdBuffer->setConfigurationResult(VK_ERROR_OUT_OF_DEVICE_MEMORY);
	}
	if (_pEncodingContext) { _pEncodingContext->faultSummary.cbFlags |= kMVKCBSummaryHadOOM; }
	if (isInRenderPass()) { _oomSkipRestOfPass = true; }
}

// pooled draw ICBs with the getTempMTLBuffer lifecycle — returned to the
// encoding pool when this command buffer completes (until then their commands are in flight).
// Retain MVKCommandPool across async completion handlers so vkWaitSemaphores + vkDestroyCommandPool()
// cannot free the encoding pool before Metal invokes addCompletedHandler.
id<MTLIndirectCommandBuffer> MVKCommandEncoder::getTempMeshDrawsICB(uint32_t cmdCount) {
	if ( !_mtlCmdBuffer ) { return nil; }
	MVKCommandEncodingPool* pool = getCommandEncodingPool();
	id<MTLIndirectCommandBuffer> icb = pool->acquireMeshDrawsICB(cmdCount);
	if (icb) {
		MVKCommandPool* cmdPool = _cmdBuffer->getCommandPool();
		MVKDevice* mvkDev = getDevice();
		cmdPool->retain();
		beginAsyncCompletion();
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			pool->returnMeshDrawsICB(icb);
			cmdPool->release();
			mvkDev->endAsyncCompletion();
		}];
	}
	return icb;
}

id<MTLIndirectCommandBuffer> MVKCommandEncoder::getTempPlainDrawsICB(uint32_t cmdCount) {
	if ( !_mtlCmdBuffer ) { return nil; }
	MVKCommandEncodingPool* pool = getCommandEncodingPool();
	id<MTLIndirectCommandBuffer> icb = pool->acquirePlainDrawsICB(cmdCount);
	if (icb) {
		MVKCommandPool* cmdPool = _cmdBuffer->getCommandPool();
		MVKDevice* mvkDev = getDevice();
		cmdPool->retain();
		beginAsyncCompletion();
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			pool->returnPlainDrawsICB(icb);
			cmdPool->release();
			mvkDev->endAsyncCompletion();
		}];
	}
	return icb;
}

bool MVKCommandEncoder::getTempDrawsICBs(uint32_t maxDrawCount, bool isMesh,
										 id<MTLIndirectCommandBuffer>* outICBs,
										 uint32_t& outChunkCount) {
	outChunkCount = 0;
	if ( !_mtlCmdBuffer || !outICBs || maxDrawCount == 0 || maxDrawCount > kMVKICBMaxDrawCount ) { return false; }
	uint32_t chunkCount = mvkCeilingDivide(maxDrawCount, kMVKICBChunkCapacity);
	if (chunkCount == 0 || chunkCount > kMVKICBMaxChunks) { return false; }

	MVKCommandEncodingPool* pool = getCommandEncodingPool();
	const bool failChunk1 = mvkICBTestFailChunk1Acquire();
	uint32_t acquired = 0;
	for (uint32_t c = 0; c < chunkCount; c++) {
		uint32_t chunkOffset = c * kMVKICBChunkCapacity;
		uint32_t rem = maxDrawCount - chunkOffset;
		uint32_t chunkMaxDraws = std::min(kMVKICBChunkCapacity, rem);
		id<MTLIndirectCommandBuffer> icb = nil;
		if ( !(failChunk1 && c == 1) ) {
			icb = isMesh ? pool->acquireMeshDrawsICB(chunkMaxDraws)
						 : pool->acquirePlainDrawsICB(chunkMaxDraws);
		}
		if ( !icb ) {
			for (uint32_t r = 0; r < acquired; r++) {
				if (isMesh) { pool->returnMeshDrawsICB(outICBs[r]); }
				else { pool->returnPlainDrawsICB(outICBs[r]); }
				outICBs[r] = nil;
			}
			return false;
		}
		outICBs[acquired++] = icb;
	}

	outChunkCount = chunkCount;
	MVKCommandPool* cmdPool = _cmdBuffer->getCommandPool();
	MVKDevice* mvkDev = getDevice();
	cmdPool->retain();
	beginAsyncCompletion();
	if (chunkCount == 1) {
		id<MTLIndirectCommandBuffer> icb0 = outICBs[0];
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			if (isMesh) { pool->returnMeshDrawsICB(icb0); }
			else { pool->returnPlainDrawsICB(icb0); }
			cmdPool->release();
			mvkDev->endAsyncCompletion();
		}];
	} else {
		struct MVKChunkedICBsRef {
			id<MTLIndirectCommandBuffer> icbs[kMVKICBMaxChunks];
			uint32_t count;
		} ref = {};
		for (uint32_t c = 0; c < chunkCount; c++) { ref.icbs[c] = outICBs[c]; }
		ref.count = chunkCount;
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
			for (uint32_t c = 0; c < ref.count; c++) {
				if (isMesh) { pool->returnMeshDrawsICB(ref.icbs[c]); }
				else { pool->returnPlainDrawsICB(ref.icbs[c]); }
			}
			cmdPool->release();
			mvkDev->endAsyncCompletion();
		}];
	}
	return true;
}

void MVKCommandEncoder::setHoistedOverflowICBs(MVKHoistedCountDraw& h, const id<MTLIndirectCommandBuffer>* icbs, uint32_t chunkCount) {
	if (chunkCount <= 2) { return; }
	if ( !_hoistedOverflowICBs ) { _hoistedOverflowICBs = new std::vector<id<MTLIndirectCommandBuffer>>(); }
	h.overflowOffset = (uint32_t)_hoistedOverflowICBs->size();
	for (uint32_t c = 2; c < chunkCount; c++) { _hoistedOverflowICBs->push_back(icbs[c]); }
}

id<MTLIndirectCommandBuffer> MVKCommandEncoder::getHoistedCountDrawICB(const MVKHoistedCountDraw& h, uint32_t chunkIdx) const {
	if (chunkIdx >= h.chunkCount) { return nil; }
	if (chunkIdx == 0) { return h.icb; }
	if (chunkIdx == 1) { return h.icb1; }
	if ( !_hoistedOverflowICBs ) { return nil; }
	uint32_t idx = h.overflowOffset + (chunkIdx - 2);
	return idx < _hoistedOverflowICBs->size() ? (*_hoistedOverflowICBs)[idx] : nil;
}

// Draws encode in the order the plan was scanned, so the cursor only ever moves forward; a
// planned draw that never looks itself up (it cannot happen today — the lookup is the first
// thing a planned draw does — but a future early-return would) is simply skipped over.
MVKCommandEncoder::MVKHoistedCountDraw* MVKCommandEncoder::takeHoistedCountDraw(MVKCommand* cmd) {
	uint32_t n = (uint32_t)_hoistedCountDraws.size();
	for (uint32_t i = _hoistedCountDrawCursor; i < n; i++) {
		MVKHoistedCountDraw& h = _hoistedCountDraws[i];
		if (h.cmd != cmd) { continue; }
		_hoistedCountDrawCursor = i + 1;
		if (h.consumed) { return nullptr; }
		h.consumed = true;
		return &h;
	}
	return nullptr;
}

MVKCommandEncoder::MVKHoistedGSDraw& MVKCommandEncoder::addHoistedGSDraw() {
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->hoistedGSDraws) {
		_pDeferredEncodeState->hoistedGSDraws = new MVKSmallVector<MVKHoistedGSDraw, 8>();
	}
	_pDeferredEncodeState->hoistedGSDraws->emplace_back();
	return _pDeferredEncodeState->hoistedGSDraws->back();
}

MVKCommandEncoder::MVKHoistedGSDraw* MVKCommandEncoder::takeHoistedGSDraw(const MVKCommand* cmd) {
	if (!_pDeferredEncodeState || !_pDeferredEncodeState->hoistedGSDraws) { return nullptr; }
	auto& list = *_pDeferredEncodeState->hoistedGSDraws;
	const uint32_t n = static_cast<uint32_t>(list.size());
	for (uint32_t i = _pDeferredEncodeState->hoistedGSDrawCursor; i < n; i++) {
		MVKHoistedGSDraw& h = list[i];
		if (h.cmd != cmd) { continue; }
		_pDeferredEncodeState->hoistedGSDrawCursor = i + 1;
		if (h.consumed) { return nullptr; }
		h.consumed = true;
		return &h;
	}
	return nullptr;
}

void MVKCommandEncoder::resetHoistedGSDraws() {
	if (_pDeferredEncodeState && _pDeferredEncodeState->hoistedGSDraws) {
		_pDeferredEncodeState->hoistedGSDraws->clear();
		_pDeferredEncodeState->hoistedGSDrawCursor = 0;
	}
}

MVKCommandEncodingPool* MVKCommandEncoder::getCommandEncodingPool() {
	return _cmdBuffer->getCommandPool()->getCommandEncodingPool();
}

// Copies the specified bytes into a temporary allocation within a pooled MTLBuffer, and returns the MTLBuffer allocation.
const MVKMTLBufferAllocation* MVKCommandEncoder::copyToTempMTLBufferAllocation(const void* bytes, NSUInteger length, bool isDedicated,
                                                                               const char* siteFile, int siteLine) {
	// forward the CALLER's site, not this line. Without this the four >4 KiB memcpy paths all
	// report as one row here (see the header's note on this function).
	const MVKMTLBufferAllocation* mtlBuffAlloc = getTempMTLBuffer(length, false, isDedicated, siteFile, siteLine);
    void* pBuffData = mtlBuffAlloc->getContents();
    memcpy(pBuffData, bytes, length);

    return mtlBuffAlloc;
}


#pragma mark Transform feedback (VK_EXT_transform_feedback)

void MVKCommandEncoder::bindXfbBuffers(uint32_t firstBinding, uint32_t bindingCount, const MVKXfbMTLBufferBinding* pBindings) {
	for (uint32_t bindIdx = 0; bindIdx < bindingCount; bindIdx++) {
		_xfbState.buffers[firstBinding + bindIdx] = pBindings[bindIdx];
	}
}

// Returns whether any of the given counter buffers is real, i.e. whether the app is asking to
// resume a capture from, or store one back to, a byte offset held in GPU memory.
static bool mvkHasXfbCounterBuffer(uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters) {
	for (uint32_t cbIdx = 0; cbIdx < counterBufferCount; cbIdx++) {
		if (pCounters[cbIdx].mtlBuffer) { return true; }
	}
	return false;
}

// Transform feedback slice 3b: the running capture byte counters normally live on the CPU, advanced as
// each draw is encoded. Once a GPU-side value has to feed them — a Begin resume counter — they must
// move to a buffer the GPU can read and advance. Seeding from capturedBytes is exact: promotion
// only ever happens BEFORE the first build-params dispatch is encoded, so nothing on the GPU has
// written the buffer, and the CPU totals accumulated so far are its whole history.
bool MVKCommandEncoder::promoteXfbCountersToGPU() {
	if (_xfbState.gpuCounters) { return true; }

	uint32_t seed[kMVKMaxTransformFeedbackBuffers];
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		// A Vulkan counter value is a uint32, so a capture offset can never exceed one anyway.
		seed[xfbBuff] = uint32_t(std::min(_xfbState.capturedBytes[xfbBuff], VkDeviceSize(UINT32_MAX)));
	}
	_xfbState.runningCounters = copyToTempMTLBufferAllocation(seed, sizeof(seed));
	_xfbState.paramsBuffer = getTempMTLBuffer(2 * kMVKMaxTransformFeedbackBuffers * sizeof(uint64_t), true);
	if ( !_xfbState.runningCounters || !_xfbState.paramsBuffer ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the transform-feedback capture byte counters.");
		return false;
	}
	_xfbState.gpuCounters = true;
	return true;
}

bool MVKCommandEncoder::encodeXfbBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const VkDeviceSize* drawBytes,
											 const uint32_t* strides, uint32_t queryVertsPerPrim, uint32_t queryDrawVerts, uint32_t queryInstanceCount,
											 uint32_t queryStream, const uint32_t* bufferStreams) {
	id<MTLComputePipelineState> buildCPS = getCommandEncodingPool()->getCmdXfbBuildParamsMTLComputePipelineState();
	if ( !buildCPS ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that builds the transform-feedback capture parameters.");
		return false;
	}

	// Must match the XfbBuildParams struct the cmdXfbBuildParams kernel consumes.
	struct {
		uint32_t capacity[kMVKMaxTransformFeedbackBuffers];
		uint32_t drawBytes[kMVKMaxTransformFeedbackBuffers];
		uint32_t activeMask;
		uint32_t loadCounterMask;
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
		uint32_t queryVertsPerPrim;
		uint32_t queryDrawVerts;
		uint32_t queryInstanceCount;
		uint32_t queryStream;
		uint32_t bufferStream[kMVKMaxTransformFeedbackBuffers];
	} buildParams = {};
	buildParams.queryStream = queryStream;
	if (bufferStreams) {
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			buildParams.bufferStream[xfbBuff] = bufferStreams[xfbBuff];
		}
	}
	// A nonzero stride marks a buffer the shader captures to; those are the ones the window clamps
	// and this draw advances. A bound-but-uncaptured buffer must NOT be clamped — the kernel's
	// inactive branch carries its resume counter through untouched — so the mask derives from the
	// strides, never from whether a buffer happens to be bound.
	buildParams.queryVertsPerPrim = queryVertsPerPrim;
	buildParams.queryDrawVerts = queryDrawVerts;
	buildParams.queryInstanceCount = queryInstanceCount;
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& binding = _xfbState.buffers[xfbBuff];
		if (strides && strides[xfbBuff]) {
			buildParams.stride[xfbBuff] = strides[xfbBuff];
			buildParams.activeMask |= (1u << xfbBuff);
		}
		if ( !binding.mtlBuffer ) { continue; }
		// Flooring to 4 (or 2 for 16-bit odd-2B XfbStride) keeps capacity aligned to the capture ABI;
		// a capture window past UINT32_MAX is unreachable through a uint32 counter in the first place.
		// The draw byte count is already capacity-clamped, so it fits the same uint32.
		uint32_t capAlign = (strides && strides[xfbBuff] && (strides[xfbBuff] & 3u) != 0u) ? 2u : 4u;
		buildParams.capacity[xfbBuff] = uint32_t(std::min(mvkAlignByteCount(binding.size, capAlign, true), VkDeviceSize(UINT32_MAX)));
		buildParams.drawBytes[xfbBuff] = uint32_t(std::min(drawBytes[xfbBuff], VkDeviceSize(UINT32_MAX)));
	}
	// The resume counters fold in exactly once per Begin: on every later draw the running counters
	// already carry them, and adding them again would skip the capture forward by that much.
	if (_xfbState.needsCounterLoad) {
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			if (_xfbState.beginCounters[xfbBuff].mtlBuffer) { buildParams.loadCounterMask |= (1u << xfbBuff); }
		}
	}

	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, buildCPS);
	state.bindBuffer(mtlEncoder, _xfbState.paramsBuffer->_mtlBuffer, _xfbState.paramsBuffer->_offset, 0);
	state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 1);
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& counter = _xfbState.beginCounters[xfbBuff];
		// Metal requires every argument bound; loadCounterMask keeps the kernel from reading a
		// counter this Begin never supplied, so an absent one ALIASES the running counters.
		if (counter.mtlBuffer) {
			state.bindBuffer(mtlEncoder, counter.mtlBuffer, counter.offset, 2 + xfbBuff);
		} else {
			state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 2 + xfbBuff);
		}
	}
	state.bindStructBytes(mtlEncoder, &buildParams, 6);
	// The stream-query stats slot; absent one, an ALIASED placeholder that queryVertsPerPrim (0
	// whenever no query is active) keeps the kernel from writing.
	if (_xfbState.queryResultsBuffer && queryVertsPerPrim) {
		state.bindBuffer(mtlEncoder, _xfbState.queryResultsBuffer, _xfbState.queryResultsOffset, 7);
	} else {
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 7);
	}
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	_xfbState.needsCounterLoad = false;
	return true;
}

// Transform feedback: encodeXfbBuildParams' ByteCount sibling — the same params fill and bind layout
// (buffers 0..7), plus the app draw counter (8), the capture dispatch args block (9) and the
// ByteCount constants (10) the cmdXfbByteCountBuildParams kernel consumes. drawBytes and
// queryDrawVerts stay 0 in the CPU-filled struct: both derive from the GPU-side vertex count.
bool MVKCommandEncoder::encodeXfbByteCountBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const uint32_t* strides,
													  uint32_t queryVertsPerPrim, uint32_t queryInstanceCount,
													  id<MTLBuffer> drawCounterBuff, NSUInteger drawCounterBuffOffset,
													  uint32_t counterOffset, uint32_t vertexStride,
													  uint32_t instanceCount, uint32_t firstInstance,
													  uint32_t budgetVerts, uint32_t threadExecWidth,
													  const MVKMTLBufferAllocation* capArgsBuff) {
	id<MTLComputePipelineState> buildCPS = getCommandEncodingPool()->getCmdXfbByteCountBuildParamsMTLComputePipelineState();
	if ( !buildCPS ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that builds the transform-feedback capture parameters for a byte-count draw.");
		return false;
	}

	// Must match the XfbBuildParams struct the kernel consumes (the cmdXfbBuildParams fill, with
	// the GPU-derived fields zero).
	struct {
		uint32_t capacity[kMVKMaxTransformFeedbackBuffers];
		uint32_t drawBytes[kMVKMaxTransformFeedbackBuffers];
		uint32_t activeMask;
		uint32_t loadCounterMask;
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
		uint32_t queryVertsPerPrim;
		uint32_t queryDrawVerts;
		uint32_t queryInstanceCount;
		uint32_t queryStream;
		uint32_t bufferStream[kMVKMaxTransformFeedbackBuffers];
	} buildParams = {};
	buildParams.queryVertsPerPrim = queryVertsPerPrim;
	buildParams.queryInstanceCount = queryInstanceCount;
	buildParams.queryStream = _xfbState.queryStream;
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& binding = _xfbState.buffers[xfbBuff];
		if (strides && strides[xfbBuff]) {
			buildParams.stride[xfbBuff] = strides[xfbBuff];
			buildParams.activeMask |= (1u << xfbBuff);
		}
		if ( !binding.mtlBuffer ) { continue; }
		buildParams.capacity[xfbBuff] = uint32_t(std::min(mvkAlignByteCount(binding.size, 4, true), VkDeviceSize(UINT32_MAX)));
	}
	if (_xfbState.needsCounterLoad) {
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			if (_xfbState.beginCounters[xfbBuff].mtlBuffer) { buildParams.loadCounterMask |= (1u << xfbBuff); }
		}
	}

	// Must match the XfbByteCountCaptureParams struct the kernel consumes.
	struct {
		uint32_t counterOffset, vertexStride, instanceCount, firstInstance, budgetVerts, threadExecWidth;
	} bcParams = { counterOffset, vertexStride, instanceCount, firstInstance, budgetVerts, threadExecWidth };

	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, buildCPS);
	state.bindBuffer(mtlEncoder, _xfbState.paramsBuffer->_mtlBuffer, _xfbState.paramsBuffer->_offset, 0);
	state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 1);
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& counter = _xfbState.beginCounters[xfbBuff];
		// Metal requires every argument bound; loadCounterMask keeps the kernel from reading a
		// counter this Begin never supplied, so an absent one ALIASES the running counters.
		if (counter.mtlBuffer) {
			state.bindBuffer(mtlEncoder, counter.mtlBuffer, counter.offset, 2 + xfbBuff);
		} else {
			state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 2 + xfbBuff);
		}
	}
	state.bindStructBytes(mtlEncoder, &buildParams, 6);
	// The stream-query stats slot; absent one, an ALIASED placeholder that queryVertsPerPrim (0
	// whenever no query is active) keeps the kernel from writing.
	if (_xfbState.queryResultsBuffer && queryVertsPerPrim) {
		state.bindBuffer(mtlEncoder, _xfbState.queryResultsBuffer, _xfbState.queryResultsOffset, 7);
	} else {
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 7);
	}
	state.bindBuffer(mtlEncoder, drawCounterBuff, drawCounterBuffOffset, 8);
	state.bindBuffer(mtlEncoder, capArgsBuff->_mtlBuffer, capArgsBuff->_offset, 9);
	state.bindStructBytes(mtlEncoder, &bcParams, 10);
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	_xfbState.needsCounterLoad = false;
	return true;
}

// Transform feedback: encodeXfbByteCountBuildParams' general-indirect sibling — the same params fill and
// bind layout (buffers 0..7), plus the draw's indirect-argument block (8), the capture dispatch
// args block (9) and the indirect-capture constants (10) the cmdXfbIndirectBuildParams kernel
// consumes. drawBytes, queryDrawVerts and queryInstanceCount stay 0 in the CPU-filled struct:
// all three derive from the GPU-side VkDrawIndirectCommand.
bool MVKCommandEncoder::encodeXfbIndirectBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const uint32_t* strides,
													 uint32_t queryVertsPerPrim,
													 id<MTLBuffer> drawArgsBuff, NSUInteger drawArgsBuffOffset, uint32_t argBase,
													 uint32_t budgetRecs, uint32_t threadExecWidth,
													 const MVKMTLBufferAllocation* capArgsBuff) {
	id<MTLComputePipelineState> buildCPS = getCommandEncodingPool()->getCmdXfbIndirectBuildParamsMTLComputePipelineState();
	if ( !buildCPS ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that builds the transform-feedback capture parameters for an indirect draw.");
		return false;
	}

	// Must match the XfbBuildParams struct the kernel consumes (the cmdXfbBuildParams fill, with
	// the GPU-derived fields zero).
	struct {
		uint32_t capacity[kMVKMaxTransformFeedbackBuffers];
		uint32_t drawBytes[kMVKMaxTransformFeedbackBuffers];
		uint32_t activeMask;
		uint32_t loadCounterMask;
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
		uint32_t queryVertsPerPrim;
		uint32_t queryDrawVerts;
		uint32_t queryInstanceCount;
		uint32_t queryStream;
		uint32_t bufferStream[kMVKMaxTransformFeedbackBuffers];
	} buildParams = {};
	buildParams.queryVertsPerPrim = queryVertsPerPrim;
	buildParams.queryStream = _xfbState.queryStream;
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& binding = _xfbState.buffers[xfbBuff];
		if (strides && strides[xfbBuff]) {
			buildParams.stride[xfbBuff] = strides[xfbBuff];
			buildParams.activeMask |= (1u << xfbBuff);
		}
		if ( !binding.mtlBuffer ) { continue; }
		buildParams.capacity[xfbBuff] = uint32_t(std::min(mvkAlignByteCount(binding.size, 4, true), VkDeviceSize(UINT32_MAX)));
	}
	if (_xfbState.needsCounterLoad) {
		for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
			if (_xfbState.beginCounters[xfbBuff].mtlBuffer) { buildParams.loadCounterMask |= (1u << xfbBuff); }
		}
	}

	// Must match the XfbIndirectCaptureParams struct the kernel consumes.
	struct {
		uint32_t argBase, budgetRecs, threadExecWidth;
	} icParams = { argBase, budgetRecs, threadExecWidth };

	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, buildCPS);
	state.bindBuffer(mtlEncoder, _xfbState.paramsBuffer->_mtlBuffer, _xfbState.paramsBuffer->_offset, 0);
	state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 1);
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& counter = _xfbState.beginCounters[xfbBuff];
		// Metal requires every argument bound; loadCounterMask keeps the kernel from reading a
		// counter this Begin never supplied, so an absent one ALIASES the running counters.
		if (counter.mtlBuffer) {
			state.bindBuffer(mtlEncoder, counter.mtlBuffer, counter.offset, 2 + xfbBuff);
		} else {
			state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 2 + xfbBuff);
		}
	}
	state.bindStructBytes(mtlEncoder, &buildParams, 6);
	// The stream-query stats slot; absent one, an ALIASED placeholder that queryVertsPerPrim (0
	// whenever no query is active) keeps the kernel from writing.
	if (_xfbState.queryResultsBuffer && queryVertsPerPrim) {
		state.bindBuffer(mtlEncoder, _xfbState.queryResultsBuffer, _xfbState.queryResultsOffset, 7);
	} else {
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 7);
	}
	state.bindBuffer(mtlEncoder, drawArgsBuff, drawArgsBuffOffset, 8);
	state.bindBuffer(mtlEncoder, capArgsBuff->_mtlBuffer, capArgsBuff->_offset, 9);
	state.bindStructBytes(mtlEncoder, &icParams, 10);
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	_xfbState.needsCounterLoad = false;
	return true;
}

bool MVKCommandEncoder::encodeXfbGSIndirectBuildParams(id<MTLComputeCommandEncoder> mtlEncoder,
													   MVKGraphicsPipeline* pipeline,
													   id<MTLBuffer> meshParamsBuff, NSUInteger meshParamsOffset,
													   id<MTLBuffer> meshArgsBuff, NSUInteger meshArgsOffset,
													   const MVKMTLBufferAllocation* dynScanParamsBuff,
													   const MVKMTLBufferAllocation* dynCompactParamsBuff,
													   uint32_t maxDynThreads) {
	id<MTLComputePipelineState> buildCPS = getCommandEncodingPool()->getCmdXfbGSIndirectBuildParamsMTLComputePipelineState();
	if ( !buildCPS ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that builds transform-feedback parameters for an indirect/restart geometry-shader draw.");
		return false;
	}

	const bool isDynamic = pipeline->isGSXfbDynamic();
	const bool queryActive = (_xfbState.queryResultsBuffer != nil);
	const uint32_t rasterStream = pipeline->getGSRasterizationStream();
	const uint32_t xfbK = pipeline->getGSXfbVertsPerOutPrim();

	// Must match XfbGSIndirectParams in MVKCommandPipelineStateFactoryShaderSource.h.
	struct {
		uint32_t capacity[kMVKMaxTransformFeedbackBuffers];
		uint32_t stride[kMVKMaxTransformFeedbackBuffers];
		uint32_t recsPerInputPrim[kMVKMaxTransformFeedbackBuffers];
		uint32_t vertsPerOutPrim[kMVKMaxTransformFeedbackBuffers];
		uint32_t bufferStream[kMVKMaxTransformFeedbackBuffers];
		uint32_t activeMask;
		uint32_t loadCounterMask;
		uint32_t queryVertsPerPrim;
		uint32_t queryRecsPerInputPrim;
		uint32_t queryStream;
		uint32_t isDynamic;
		uint32_t gsInvocations;
		uint32_t maxDynThreads;
	} params = {};
	params.queryStream = _xfbState.queryStream;
	params.isDynamic = isDynamic ? 1u : 0u;
	params.gsInvocations = std::max<uint32_t>(pipeline->getGSInvocations(), 1u);
	params.maxDynThreads = maxDynThreads;
	if (queryActive && !isDynamic) {
		params.queryVertsPerPrim = (_xfbState.queryStream == rasterStream) ? xfbK : 1u;
		params.queryRecsPerInputPrim = pipeline->getGSXfbRecordsForStream(_xfbState.queryStream);
	}
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
		auto& binding = _xfbState.buffers[b];
		uint32_t stride = pipeline->getXfbStride(b);
		if (stride) {
			params.stride[b] = stride;
			params.recsPerInputPrim[b] = pipeline->getGSXfbRecordsForBuffer(b);
			params.bufferStream[b] = pipeline->getGSXfbBufferStream(b);
			params.vertsPerOutPrim[b] = (params.bufferStream[b] == rasterStream) ? xfbK : 1u;
			params.activeMask |= (1u << b);
		}
		if ( !binding.mtlBuffer ) { continue; }
		uint32_t capAlign = (stride && (stride & 3u) != 0u) ? 2u : 4u;
		params.capacity[b] = uint32_t(std::min(mvkAlignByteCount(binding.size, capAlign, true), VkDeviceSize(UINT32_MAX)));
	}
	if (_xfbState.needsCounterLoad) {
		for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
			if (_xfbState.beginCounters[b].mtlBuffer) { params.loadCounterMask |= (1u << b); }
		}
	}

	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, buildCPS);
	state.bindBuffer(mtlEncoder, _xfbState.paramsBuffer->_mtlBuffer, _xfbState.paramsBuffer->_offset, 0);
	state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 1);
	for (uint32_t b = 0; b < kMVKMaxTransformFeedbackBuffers; b++) {
		auto& counter = _xfbState.beginCounters[b];
		if (counter.mtlBuffer) {
			state.bindBuffer(mtlEncoder, counter.mtlBuffer, counter.offset, 2 + b);
		} else {
			state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 2 + b);
		}
	}
	state.bindStructBytes(mtlEncoder, &params, 6);
	if (queryActive && !isDynamic && params.queryVertsPerPrim) {
		state.bindBuffer(mtlEncoder, _xfbState.queryResultsBuffer, _xfbState.queryResultsOffset, 7);
	} else {
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 7);
	}
	state.bindBuffer(mtlEncoder, meshParamsBuff, meshParamsOffset, 8);
	state.bindBuffer(mtlEncoder, meshArgsBuff, meshArgsOffset, 9);
	if (isDynamic && dynScanParamsBuff && dynCompactParamsBuff) {
		state.bindBuffer(mtlEncoder, dynScanParamsBuff->_mtlBuffer, dynScanParamsBuff->_offset, 10);
		state.bindBuffer(mtlEncoder, dynCompactParamsBuff->_mtlBuffer, dynCompactParamsBuff->_offset, 11);
	} else {
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 10);
		state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 11);
	}
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
	_xfbState.needsCounterLoad = false;
	return true;
}

void MVKCommandEncoder::beginXfbStreamQuery(MVKTransformFeedbackQueryPool* pQueryPool, uint32_t query) {
	if (_xfbState.queryResultsBuffer) {
		// Transform feedback multi-stream bound: ONE active stream query at a time — the build/scan
		// dispatches accumulate a single {written, needed} slot. Reject rather than mis-count
		// (Vulkan allows concurrent indexed queries; revisit if a real consumer needs them).
		// The dropped query must STILL be activated: without it the query never becomes
		// available and a vkGetQueryPoolResults WAIT on it deadlocks (review-caught) — this way
		// it finalizes available with its reset {0, 0} value.
		reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdBeginQueryIndexedEXT(): only one transform-feedback stream query can be active at a time.");
		addActivatedQueries(pQueryPool, query, 1);
		return;
	}
	_xfbState.queryResultsBuffer = pQueryPool->getResultsMTLBuffer();
	_xfbState.queryResultsOffset = MVKTransformFeedbackQueryPool::getResultOffset(query);
	_xfbState.queryStream = _xfbPendingQueryStream;	// staged by MVKCmdBeginQuery (0 for plain vkCmdBeginQuery)
	addActivatedQueries(pQueryPool, query, 1);
}

void MVKCommandEncoder::endXfbStreamQuery() {
	_xfbState.queryResultsBuffer = nil;
	_xfbState.queryResultsOffset = 0;
	_xfbState.queryStream = 0;
}

void MVKCommandEncoder::beginTransformFeedback(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters) {
	// Counters not supplied to this Begin start capture at 0, so clear all before applying.
	for (auto& c : _xfbState.beginCounters) { c = {}; }
	for (auto& capturedBytes : _xfbState.capturedBytes) { capturedBytes = 0; }
	_xfbState.runningCounters = nullptr;
	_xfbState.paramsBuffer = nullptr;
	_xfbState.gpuCounters = false;
	_xfbState.needsCounterLoad = false;
	for (uint32_t cbIdx = 0; cbIdx < counterBufferCount; cbIdx++) {
		_xfbState.beginCounters[firstCounterBuffer + cbIdx] = pCounters[cbIdx];
	}
	if (mvkHasXfbCounterBuffer(counterBufferCount, pCounters)) {
		// Resuming: the start offset lives in GPU memory, so the running counters must too. The
		// first build-params dispatch folds the counter values in (needsCounterLoad).
		if ( !promoteXfbCountersToGPU() ) { return; }
		_xfbState.needsCounterLoad = true;
	}
	_xfbState.isActive = true;
}

void MVKCommandEncoder::endTransformFeedback(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters) {
	if (mvkHasXfbCounterBuffer(counterBufferCount, pCounters)) { encodeXfbStoreCounters(firstCounterBuffer, counterBufferCount, pCounters); }
	_xfbState.isActive = false;
	_xfbState.needsCounterLoad = false;
	_xfbState.gpuCounters = false;
	_xfbState.runningCounters = nullptr;
	_xfbState.paramsBuffer = nullptr;
}

// Transform feedback slice 3b: stores the running capture byte counters back to this End's counter
// buffers, so a later Begin can resume where this capture stopped.
void MVKCommandEncoder::encodeXfbStoreCounters(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters) {
	// A capture driven entirely by CPU-known draw counts never needed GPU counters; promoting now
	// seeds them with the exact totals, which keeps this one store-back path for both cases.
	if ( !promoteXfbCountersToGPU() ) { return; }

	id<MTLComputePipelineState> storeCPS = getCommandEncodingPool()->getCmdXfbStoreCountersMTLComputePipelineState();
	if ( !storeCPS ) {
		reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not create the compute pipeline that stores the transform-feedback capture byte counters.");
		return;
	}

	// The pending render-pass store actions must be flushed before switching to compute.
	encodeStoreActions(true);
	id<MTLComputeCommandEncoder> mtlEncoder = getMTLComputeEncoder(kMVKCommandUseTessellationVertexTessCtl);

	// A Begin..End that captured nothing never reached a draw's build-params dispatch, so the
	// resume counters it loaded are still only in the app's counter buffers. Fold them in with a
	// zero-length, no-capture dispatch (activeMask 0: nothing is clamped, every counter is carried
	// through), or the store-back below would overwrite them with this Begin's 0 start.
	if (_xfbState.needsCounterLoad) {
		VkDeviceSize noDrawBytes[kMVKMaxTransformFeedbackBuffers] = {};
		if ( !encodeXfbBuildParams(mtlEncoder, noDrawBytes, nullptr, 0, 0, 0) ) { return; }
	}

	// pCounters is indexed within [firstCounterBuffer, +count); spread it over xfb buffer indices,
	// the way beginTransformFeedback does, so a counter always lines up with the buffer it counts.
	MVKXfbCounterMTLBufferBinding endCounters[kMVKMaxTransformFeedbackBuffers] = {};
	for (uint32_t cbIdx = 0; cbIdx < counterBufferCount; cbIdx++) {
		endCounters[firstCounterBuffer + cbIdx] = pCounters[cbIdx];
	}

	uint32_t storeMask = 0;
	MVKMetalComputeCommandEncoderState& state = getMtlCompute();
	state.bindPipeline(mtlEncoder, storeCPS);
	state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 0);
	for (uint32_t xfbBuff = 0; xfbBuff < kMVKMaxTransformFeedbackBuffers; xfbBuff++) {
		auto& counter = endCounters[xfbBuff];
		if (counter.mtlBuffer) {
			storeMask |= (1u << xfbBuff);
			state.bindBuffer(mtlEncoder, counter.mtlBuffer, counter.offset, 1 + xfbBuff);
		} else {
			// Absent counter: an ALIASED placeholder storeMask keeps the kernel from writing.
			state.bindBuffer(mtlEncoder, _xfbState.runningCounters->_mtlBuffer, _xfbState.runningCounters->_offset, 1 + xfbBuff);
		}
	}
	state.bindStructBytes(mtlEncoder, &storeMask, 5);
	[mtlEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

	// The store ran on a compute encoder, which ended the render pass; restart it so the enclosing
	// render pass stays live for whatever the app encodes next (as the capture pass itself does).
	restartInternalMetalRenderPass();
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

static uint32_t mvkTimestampWaitStageMask(VkPipelineStageFlags2 stage, const BarrierFenceSlots& fs, const MVKDevice* device) {
	if (mvkTimestampIsStartBoundStage(stage)) { return 0; }
	if (stage == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT || stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
		return fs.unwaitedStages;
	}
	uint64_t bmask = mvkBarrierStagesFromPipelineStageFlags(stage, device);
	return (uint32_t)(bmask & ((1ull << kMVKBarrierStageCount) - 1ull));
}

static uint32_t mvkBarrierStageWillWaitMask(const BarrierFenceSlots& fs, MVKBarrierStage consumerStage) {
	uint32_t mask = 0;
	for (int i = 0; i < kMVKBarrierStageCount; ++i) {
		const bool hasLiveUpdate = (fs.update[i] > 0) || (fs.update[i] == 0 && (fs.unwaitedStages & (1u << i)) != 0);
		if (hasLiveUpdate && (fs.wait[consumerStage][i] == fs.update[i] || ((fs.waitExtra[consumerStage][i] >> fs.update[i]) & 1ull))) {
			mask |= (1u << i) | fs.transitiveWaitedBy[i];
		}
	}
	return mask;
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
	if (!_mtlRenderEncoder && !_mtlComputeEncoder && !_mtlBlitEncoder && !_mtlAccelerationStructureEncoder) {
		encodeTimestampStageCounterSamples();
	}
}

// Diagnostic override disabling subpass-entry Memoryless planner.
static bool mvkOccupancyTestNoSubpassMemorylessPlanner() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_SUBPASS_MEMORYLESS_PLANNER")); }();
	return on;
#else
	return false;
#endif
}

bool MVKCommandEncoder::initialRenderStateMayRestartMetalRenderPass(VkSampleCountFlagBits rpSamples,
																	bool subpassStartsWithBindGfxPipe) {
	if (mvkForceFullStateReissueEvery() != 0) { return true; }
	if (_occlusionQueryState.hasPendingRenderPassQueries()) { return true; }
	if (getState().mtlGraphics()._numSamplePositions > 0 ||
		getVkGraphics().getSamplePositions().size() > 0 ||
		getVkGraphics()._renderState.enable.has(MVKRenderStateEnableFlag::SampleLocations)) {
		return true;
	}
	if (rpSamples > VK_SAMPLE_COUNT_1_BIT &&
		(getVkGraphics().isBresenhamLines() ||
		 getVkGraphics()._renderState.lineRasterizationMode == MVKLineRasterizationMode::Bresenham)) {
		return true;
	}
	// Always check dynamic primitive topology unconditionally! A pipeline bound later
	// with VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY + static TRIANGLE_LIST inherits an earlier
	// vkCmdSetPrimitiveTopology(TRIANGLE_FAN / adjacency) and expands via compute at draw time.
	if (getVkGraphics()._dynamicVkPrimitiveTopology != VK_PRIMITIVE_TOPOLOGY_MAX_ENUM &&
		mvkTopologyNeedsComputeExpansion(getVkGraphics()._dynamicVkPrimitiveTopology)) {
		return true;
	}
	if (!subpassStartsWithBindGfxPipe) {
		if (MVKGraphicsPipeline* curGfxPipe = getGraphicsPipeline()) {
			if (curGfxPipe->isTessellationPipeline() ||
				curGfxPipe->isGeometryPipeline() ||
				curGfxPipe->isXfbPipeline() ||
				curGfxPipe->requiresUnfusedSubpassSplit() ||
				(isInDynamicLocalReadAttIdxMode() && !curGfxPipe->usesLocalReadAttIdxOrder())) {
				return true;
			}
			if (mvkTopologyNeedsComputeExpansion(getVkGraphics().getVkPrimitiveTopology())) { return true; }
		}
	}
	if (getVkGraphics()._indexBuffer.vkIndexType == VK_INDEX_TYPE_UINT8) { return true; }
	return false;
}

bool MVKCommandEncoder::commandMayRestartMetalRenderPass(const MVKCommand* cmd,
														 VkSampleCountFlagBits rpSamples,
														 bool subpassHasInputOverlap,
														 bool forTimestampLookAhead) {
	if (cmd->mayRestartMetalRenderPass()) { return true; }
	const MVKCommandKind k = cmd->getKind();
	if (k == kMVKCommandKindSyncInsidePass ||
		k == kMVKCommandKindDrawIndirectCount ||
		k == kMVKCommandKindDrawIndexedIndirectCount ||
		k == kMVKCommandKindDrawMeshTasksIndirectCount ||
		k == kMVKCommandKindTransformFeedbackRestart ||
		k == kMVKCommandKindRenderingAttachmentMap) {
		return true;
	}
	if (k == kMVKCommandKindDrawIndirect || k == kMVKCommandKindDrawIndexedIndirect) {
		if (forTimestampLookAhead) { return true; }
		MVKRenderSubpass* sp = getSubpass();
		if (sp && sp->isMultiview() && getPhysicalDevice()->canUseInstancingForMultiview()) {
			return true;
		}
		const uint32_t drawCount = (k == kMVKCommandKindDrawIndexedIndirect)
			? static_cast<const MVKCmdDrawIndexedIndirect*>(cmd)->getIndirectParams().maxDrawCount
			: static_cast<const MVKCmdDrawIndirect*>(cmd)->getIndirectParams().maxDrawCount;
		if (drawCount > kMVKICBMinDrawCount && !hasPlannedHoistedICB(cmd)) {
			return true;
		}
		return false;
	}
	if (k == kMVKCommandKindClearAttachments && (forTimestampLookAhead || subpassHasInputOverlap)) {
		return true;
	}
	if (k == kMVKCommandKindBindGraphicsPipeline) {
		auto* bp = static_cast<const MVKCmdBindGraphicsPipeline*>(cmd);
		if (bp->isTessellationPipeline() ||
			bp->isGeometryPipeline() ||
			bp->isXfbPipeline() ||
			mvkTopologyNeedsComputeExpansion(bp->getVkPrimitiveTopology())) {
			return true;
		}
		if (auto* gp = static_cast<const MVKGraphicsPipeline*>(bp->getPipeline())) {
			if (gp->requiresUnfusedSubpassSplit() ||
				(isInDynamicLocalReadAttIdxMode() && !gp->usesLocalReadAttIdxOrder())) { return true; }
			const auto& sd = gp->getStaticStateData();
			const auto& dyn = gp->getDynamicStateFlags();
			const bool staticSampleLoc = !dyn.has(MVKRenderStateFlag::SampleLocationsEnable) &&
										 sd.enable.has(MVKRenderStateEnableFlag::SampleLocations);
			const bool staticBres = (rpSamples > VK_SAMPLE_COUNT_1_BIT) &&
									!dyn.has(MVKRenderStateFlag::LineRasterizationMode) &&
									(sd.lineRasterizationMode == MVKLineRasterizationMode::Bresenham);
			if (staticSampleLoc || staticBres) { return true; }
		}
	} else if (k == kMVKCommandKindBindIndexBuffer) {
		if (static_cast<const MVKCmdBindIndexBuffer*>(cmd)->getVkIndexType() == VK_INDEX_TYPE_UINT8) {
			return true;
		}
	} else if (k == kMVKCommandKindSetPrimitiveTopology) {
		VkPrimitiveTopology topo = static_cast<const MVKCmdSetPrimitiveTopology*>(cmd)->getValue();
		if (mvkTopologyNeedsComputeExpansion(topo)) { return true; }
		if (rpSamples > VK_SAMPLE_COUNT_1_BIT && mvkIsLinePrimitiveTopology(topo)) { return true; }
	} else if (k == kMVKCommandKindSetPolygonMode) {
		if (rpSamples > VK_SAMPLE_COUNT_1_BIT &&
			static_cast<const MVKCmdSetPolygonMode*>(cmd)->getValue() == VK_POLYGON_MODE_LINE) {
			return true;
		}
	}
	return false;
}

bool MVKCommandEncoder::doesSubpassRangeMayRestartMetalRenderPass(MVKCommand* startCmd,
																  VkSampleCountFlagBits rpSamples,
																  bool subpassHasInputOverlap,
																  uint32_t depth,
																  MVKCommand* coalescedEndCmd,
																  uint32_t inGroupNextSubpassRemaining) {
	if (depth > 8u) { return true; }
	bool sawEnd = (depth > 0u);
	bool inCoalescedGap = false;
	for (MVKCommand* scan = startCmd; scan; scan = scan->_next) {
		const MVKCommandKind k = scan->getKind();
		if (depth == 0u && inCoalescedGap) {
			if (k == kMVKCommandKindBeginRendering) {
				inCoalescedGap = false;
				continue;
			}
			if (scan->isPipelineBarrier()) {
				// Verified zero-source gap barrier inside coalesced chain: never splits or materializes memoryless.
				continue;
			}
		}
		if (depth == 0u &&
			(k == kMVKCommandKindNextSubpass ||
			 k == kMVKCommandKindEndRenderPass ||
			 k == kMVKCommandKindEndRendering)) {
			if (k == kMVKCommandKindNextSubpass && inGroupNextSubpassRemaining > 0u) {
				inGroupNextSubpassRemaining--;
				continue;
			}
			if (k == kMVKCommandKindEndRendering && coalescedEndCmd && scan != coalescedEndCmd) {
				inCoalescedGap = true;
				continue;
			}
			sawEnd = true;
			break;
		}
		if (k == kMVKCommandKindExecuteCommands) {
			auto secCBs = scan->getSecondaryCommandBuffers();
			if (secCBs.size() == 0) { return true; }
			for (const MVKCommandBuffer* secCB : secCBs) {
				if (!secCB || secCB->hasSecondaryInheritanceRenderingRemap()) { return true; }
				if (doesSubpassRangeMayRestartMetalRenderPass(secCB->getHeadCommand(),
															  rpSamples,
															  subpassHasInputOverlap,
															  depth + 1u)) {
					return true;
				}
			}
			continue;
		}
		if (commandMayRestartMetalRenderPass(scan, rpSamples, subpassHasInputOverlap, false)) {
			return true;
		}
	}
	return !sawEnd;
}

void MVKCommandEncoder::planSubpassMemorylessMaterialization(MVKCommand* subpassCmd,
															 VkSubpassContents subpassContents) {
	(void)subpassContents;
	if (mvkOccupancyTestNoSubpassMemorylessPlanner()) { return; }
	MVKRenderPass* renderPass = _pEncodingContext->getRenderPass();
	MVKRenderSubpass* subpass = getSubpass();
	if (!renderPass || !subpass) { return; }

	auto materializeResolveIdx = [&](uint32_t rslvAttIdx) {
		if (rslvAttIdx == VK_ATTACHMENT_UNUSED || rslvAttIdx >= _attachments.size()) { return; }
		MVKImageView* view = _attachments[rslvAttIdx];
		if (view && view->getImage() && view->getImage()->hasMemorylessAttachmentBacking()) {
			view->getImage()->materializeMemorylessBacking();
		}
	};
	const uint32_t rslvCnt = uint32_t(subpass->_resolveAttachments.size());
	for (uint32_t i = 0; i < rslvCnt; ++i) {
		materializeResolveIdx(subpass->_resolveAttachments[i].attachment);
	}
	if (subpass->_depthResolveMode != VK_RESOLVE_MODE_NONE) {
		materializeResolveIdx(subpass->_depthResolveAttachment.attachment);
	}
	if (subpass->_stencilResolveMode != VK_RESOLVE_MODE_NONE) {
		materializeResolveIdx(subpass->_stencilResolveAttachment.attachment);
	}

	MVKSmallVector<MVKImage*, 10> remainingMemoryless;
	const bool useUnifiedMem = subpass->usesUnifiedGroupLayout(isInUnfusedSubpassEncoder());
	const MVKFusedSubpassGroup& group = subpass->getFusedSubpassGroup();
	auto considerAttachment = [&](uint32_t rpAttIdx, bool needsShaderResolve) {
		if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _attachments.size()) { return; }
		MVKImageView* view = _attachments[rpAttIdx];
		MVKImage* img = view ? view->getImage() : nullptr;
		if (!img || !img->hasMemorylessAttachmentBacking()) { return; }
		if (needsShaderResolve ||
			renderPass->_attachments[rpAttIdx].requiresPersistentAttachmentBacking(
				subpass, view, _isRenderingEntireAttachment, false, useUnifiedMem)) {
			img->materializeMemorylessBacking();
			return;
		}
		for (MVKImage* existing : remainingMemoryless) {
			if (existing == img) { return; }
		}
		remainingMemoryless.push_back(img);
	};
	MVKPixelFormats* pixFmts = getPixelFormats();
	if (useUnifiedMem && group.usesFramebufferFetch && group.lastSubpass > group.firstSubpass) {
		for (uint32_t u = 0; u < group.unifiedColorSlotCount; ++u) {
			considerAttachment(group.unifiedColorRPAtts[u], false);
		}
		considerAttachment(group.depthRPAtt, false);
		considerAttachment(group.stencilRPAtt, false);
	} else {
		const uint32_t caCnt = subpass->getColorAttachmentCount();
		for (uint32_t caIdx = 0; caIdx < caCnt; ++caIdx) {
			uint32_t rslvIdx = (caIdx < rslvCnt) ? subpass->_resolveAttachments[caIdx].attachment : VK_ATTACHMENT_UNUSED;
			bool needsShaderColorResolve = (rslvIdx != VK_ATTACHMENT_UNUSED && rslvIdx < _attachments.size() &&
											_attachments[rslvIdx] &&
											!mvkAreAllFlagsEnabled(pixFmts->getCapabilities(_attachments[rslvIdx]->getMTLPixelFormat()),
																   kMVKMTLFmtCapsResolve));
			considerAttachment(subpass->getColorAttachmentIndex(caIdx), needsShaderColorResolve);
		}
		considerAttachment(subpass->_depthAttachment.attachment, false);
		considerAttachment(subpass->_stencilAttachment.attachment, false);
	}

	if (remainingMemoryless.empty()) { return; } // O(1) zero-traversal fast path

	const VkSampleCountFlagBits rpSamples = getSampleCount();
	const bool subpassStartsWithBindGfxPipe =
		(_renderSubpassIndex > 0u) && subpassCmd && subpassCmd->_next &&
		(subpassCmd->_next->getKind() == kMVKCommandKindBindGraphicsPipeline);
	const bool hasEffectiveInputOverlap = (useUnifiedMem && group.usesFramebufferFetch)
		? group.hasDepthOrStencilInputAttachment
		: subpass->hasAnyInputAttachmentOverlap();
	const uint32_t inGroupNextSpRem = (useUnifiedMem && group.usesFramebufferFetch && group.lastSubpass > _renderSubpassIndex)
		? (group.lastSubpass - _renderSubpassIndex)
		: 0u;
	const bool maySplit =
		(_cmdBuffer->_immediateCmdEncoder != nullptr) ||
		_isEncodingSecondary ||
		!subpassCmd ||
		renderPass->hasInternalSparseAliasRiskForGroup(this, group) ||
		(!_isRenderingEntireAttachment && hasEffectiveInputOverlap) ||
		initialRenderStateMayRestartMetalRenderPass(rpSamples, subpassStartsWithBindGfxPipe) ||
		doesSubpassRangeMayRestartMetalRenderPass(subpassCmd->_next,
												  rpSamples,
												  hasEffectiveInputOverlap,
												  0u,
												  getCoalescedEndCmd(),
												  inGroupNextSpRem);
	if (maySplit) {
		for (MVKImage* img : remainingMemoryless) {
			img->materializeMemorylessBacking();
		}
	}
}

void MVKCommandEncoder::attachStageTimestampsToRenderPassDescriptor(MTLRenderPassDescriptor* mtlRPDesc, bool canLookAheadEnd) {
	if (!mvkIsAnyFlagEnabled(getMetalFeatures().counterSamplingPoints, MVK_COUNTER_SAMPLING_AT_PIPELINE_STAGE) ||
		timestampTestForceStagePassFallback()) {
		return;
	}
	auto attachStart = [&](const GPUCounterQuery& tsQry) -> bool {
		id<MTLCounterSampleBuffer> csb = tsQry.queryPool->getMTLCounterBuffer();
		for (NSUInteger i = 0; i < kMVKTimestampAttachmentSlotCount; ++i) {
			auto* sb = mtlRPDesc.sampleBufferAttachments[i];
			if (sb.sampleBuffer == nil || sb.sampleBuffer == csb) {
				if (sb.sampleBuffer == csb && sb.startOfVertexSampleIndex != MTLCounterDontSample) { return false; }
				sb.sampleBuffer = csb;
				sb.startOfVertexSampleIndex = tsQry.query;
				return true;
			}
		}
		return false;
	};
	if (!_timestampStageCounterQueries.empty()) { encodeTimestampStageCounterSamples(); }
	MVKSmallVector<GPUCounterQuery, 8> leftover;
	for (const auto& q : _pendingStartTimestamps) {
		if (!attachStart(q)) { leftover.push_back(q); }
	}
	_pendingStartTimestamps.clear();
	for (const auto& q : leftover) { _timestampStageCounterQueries.push_back(q); }
	if (!_timestampStageCounterQueries.empty()) { encodeTimestampStageCounterSamples(); }

	if (!canLookAheadEnd || !_currentEncodeCmd || _cmdBuffer->_immediateCmdEncoder || !_cmdBuffer->_hasStageCounterTimestampCommand) { return; }
	MVKRenderSubpass* subpass = getSubpass();
	if (!subpass || subpass->hasUnresolvableAttachments(this, _attachments.contents())) { return; }
	const MVKFusedSubpassGroup& tsGrp = subpass->getFusedSubpassGroup();
	const bool useUnifiedTS = subpass->usesUnifiedGroupLayout(isInUnfusedSubpassEncoder()) && tsGrp.usesFramebufferFetch;
	MVKRenderPass* tsRP = _pEncodingContext->getRenderPass();
	if (useUnifiedTS && tsRP && tsRP->hasInternalSparseAliasRiskForGroup(this, tsGrp)) { return; }
	const bool tsInputOverlap = useUnifiedTS ? tsGrp.hasDepthOrStencilInputAttachment : subpass->hasAnyInputAttachmentOverlap();
	if (!_isRenderingEntireAttachment && tsInputOverlap) { return; }
	const VkSampleCountFlagBits rpSamples = getSampleCount();
	if (initialRenderStateMayRestartMetalRenderPass(rpSamples, false)) { return; }

	bool sawMetalDraw = false;
	bool sawClassicDraw = false;
	bool sawMeshDraw = false;
	if (!_isRenderingEntireAttachment) {
		MVKClearAttachments clearAtts;
		subpass->populateClearAttachments(clearAtts, _clearValues.contents(), isInUnfusedSubpassEncoder());
		if (!clearAtts.empty()) { sawMetalDraw = true; sawClassicDraw = true; }
	}
	MVKCommand* scan = _currentEncodeCmd->_next;
	MVKCommand* coalescedEndCmd = getCoalescedEndCmd();
	uint32_t remInGroupNextSp = (useUnifiedTS && tsGrp.lastSubpass > _renderSubpassIndex)
		? (tsGrp.lastSubpass - _renderSubpassIndex)
		: 0u;
	bool inCoalescedGap = false;
	bool sawEnd = false;
	while (scan) {
		MVKCommandKind k = scan->getKind();
		if (inCoalescedGap) {
			if (k == kMVKCommandKindBeginRendering) {
				inCoalescedGap = false;
				scan = scan->_next;
				continue;
			}
			if (scan->isPipelineBarrier()) {
				scan = scan->_next;
				continue;
			}
			if (k == kMVKCommandKindNextSubpass || k == kMVKCommandKindExecuteCommands || k == kMVKCommandKindWriteTimestamp) {
				return;
			}
			if (commandMayRestartMetalRenderPass(scan, rpSamples, tsInputOverlap, true)) {
				return;
			}
			scan = scan->_next;
			continue;
		}
		if (k == kMVKCommandKindNextSubpass) {
			if (remInGroupNextSp > 0u) {
				remInGroupNextSp--;
				scan = scan->_next;
				continue;
			}
			return;
		}
		if (k == kMVKCommandKindExecuteCommands || k == kMVKCommandKindWriteTimestamp) {
			return;
		}
		if (commandMayRestartMetalRenderPass(scan, rpSamples, tsInputOverlap, true)) {
			return;
		}
		if (scan->encodesMetalMeshDraw()) { sawMeshDraw = true; sawMetalDraw = true; }
		else if (scan->encodesMetalRenderDraw()) { sawClassicDraw = true; sawMetalDraw = true; }
		if (k == kMVKCommandKindEndRenderPass || k == kMVKCommandKindEndRendering) {
			if (k == kMVKCommandKindEndRendering && coalescedEndCmd && scan != coalescedEndCmd) {
				inCoalescedGap = true;
				scan = scan->_next;
				continue;
			}
			sawEnd = true;
			scan = scan->_next;
			break;
		}
		scan = scan->_next;
	}
	if (!sawEnd) { return; }

	const auto& fs = _pEncodingContext->fenceSlots;
	uint32_t willWaitVertex = 0;
	uint32_t willWaitFrag = 0;
	if (getDevice()->barriersUseFences()) {
		willWaitVertex = mvkBarrierStageWillWaitMask(fs, kMVKBarrierStageVertex);
		willWaitFrag = mvkBarrierStageWillWaitMask(fs, kMVKBarrierStageFragment);
		if (sawClassicDraw && !_subpassMayHaveObjectMeshWork) {
			willWaitFrag |= willWaitVertex;
		}
		if (sawMeshDraw) {
			willWaitFrag |= mvkBarrierStageWillWaitMask(fs, kMVKBarrierStageObjectMesh);
		}
	}
	const uint32_t nonRenderStagesMask = ((1u << kMVKBarrierStageCompute) | (1u << kMVKBarrierStageCopy) | (1u << kMVKBarrierStageAccelerationStructure));
	const uint32_t unorderedForFragMask = nonRenderStagesMask | (1u << kMVKBarrierStageObjectMesh);
	const uint32_t unorderedForVertexMask = unorderedForFragMask | (1u << kMVKBarrierStageFragment);

	while (scan && scan->getKind() == kMVKCommandKindWriteTimestamp) {
		auto* tsCmd = static_cast<MVKCmdWriteTimestamp*>(scan);
		VkPipelineStageFlags2 st = tsCmd->getStage();
		if (mvkTimestampIsStartBoundStage(st)) { break; }
		// MTLRenderPassSampleBufferAttachmentDescriptor exposes only {start,end}OfVertexSampleIndex
		// and {start,end}OfFragmentSampleIndex. mvkTimestampIsPreFragRenderStage() deliberately excludes
		// TASK_SHADER_BIT_EXT, MESH_SHADER_BIT_EXT, GEOMETRY_SHADER_BIT, and PRE_RASTERIZATION_SHADERS_BIT,
		// so whenever sawMetalDraw == true (including sawMeshDraw), isVertexEnd is false and all four attach
		// conservatively to endOfFragmentSampleIndex.
		bool isVertexEnd = !sawMetalDraw || mvkTimestampIsPreFragRenderStage(st);
		uint32_t unorderedMask = isVertexEnd ? unorderedForVertexMask : unorderedForFragMask;
		uint32_t willWait = isVertexEnd ? willWaitVertex : willWaitFrag;
		uint64_t bmask = mvkBarrierStagesFromPipelineStageFlags(st, getDevice());
		if (bmask & nonRenderStagesMask) {
			if (st != VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT && st != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) { break; }
		}
		uint32_t requiredReadyMask = (st == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT || st == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
			? unorderedMask
			: ((uint32_t)bmask & unorderedMask);
		if ((fs.unwaitedStages & requiredReadyMask & ~willWait) != 0) { break; }
		auto* tsPool = static_cast<MVKTimestampQueryPool*>(tsCmd->getQueryPool());
		id<MTLCounterSampleBuffer> csb = tsPool ? tsPool->getMTLCounterBuffer() : nil;
		if (!csb) { break; }

		bool attached = false;
		for (NSUInteger i = 0; i < kMVKTimestampAttachmentSlotCount; ++i) {
			auto* sb = mtlRPDesc.sampleBufferAttachments[i];
			if (sb.sampleBuffer == nil || sb.sampleBuffer == csb) {
				NSUInteger cur = isVertexEnd ? sb.endOfVertexSampleIndex : sb.endOfFragmentSampleIndex;
				if (sb.sampleBuffer == csb && cur != MTLCounterDontSample) { break; }
				sb.sampleBuffer = csb;
				if (isVertexEnd) { sb.endOfVertexSampleIndex = tsCmd->getQuery(); }
				else { sb.endOfFragmentSampleIndex = tsCmd->getQuery(); }
				attached = true;
				break;
			}
		}
		if (!attached) { break; }
		_consumedLookAheadTimestamps.push_back({ tsCmd, tsCmd->getQuery() });
		scan = scan->_next;
	}
}

template <typename TPassDesc>
void MVKCommandEncoder::attachStageTimestampsToPassDescriptor(TPassDesc* mtlPassDesc, MVKBarrierStage passStage, char encKind, MTLDispatchType dispatchType, MVKCommandUse openUse) {
	if (!mvkIsAnyFlagEnabled(getMetalFeatures().counterSamplingPoints, MVK_COUNTER_SAMPLING_AT_PIPELINE_STAGE) ||
		timestampTestForceStagePassFallback()) {
		return;
	}
	auto attachSlot = [&](id<MTLCounterSampleBuffer> csb, uint32_t query, bool isStart) -> bool {
		for (NSUInteger i = 0; i < kMVKTimestampAttachmentSlotCount; ++i) {
			auto* sb = mtlPassDesc.sampleBufferAttachments[i];
			if (sb.sampleBuffer == nil || sb.sampleBuffer == csb) {
				if (sb.sampleBuffer == csb) {
					NSUInteger existing = isStart ? sb.startOfEncoderSampleIndex : sb.endOfEncoderSampleIndex;
					if (existing != MTLCounterDontSample) { return false; }
				}
				sb.sampleBuffer = csb;
				if (isStart) { sb.startOfEncoderSampleIndex = query; }
				else { sb.endOfEncoderSampleIndex = query; }
				return true;
			}
		}
		return false;
	};
	if (!_timestampStageCounterQueries.empty()) { encodeTimestampStageCounterSamples(); }
	MVKSmallVector<GPUCounterQuery, 8> leftover;
	for (const auto& q : _pendingStartTimestamps) {
		if (!attachSlot(q.queryPool->getMTLCounterBuffer(), q.query, true)) { leftover.push_back(q); }
	}
	_pendingStartTimestamps.clear();
	for (const auto& q : leftover) { _timestampStageCounterQueries.push_back(q); }
	if (!_timestampStageCounterQueries.empty()) { encodeTimestampStageCounterSamples(); }

	if (_flushingASHeaderCopies || !_currentEncodeCmd || _cmdBuffer->_immediateCmdEncoder || !_cmdBuffer->_hasStageCounterTimestampCommand) { return; }
	const VkDeviceSize copyAlign = getMetalFeatures().mtlCopyBufferAlignment;
	if (!_currentEncodeCmd->allowsEndTimestampLookAhead(copyAlign)) { return; }

	// Bounded forward scan over pass-safe commands (state binds,
	// and for app-dispatch Compute passes without RT/serial encoder splits, non-splitting
	// ComputeWork and dry-run-provable consolidating PipelineBarriers) to claim trailing
	// end-of-encoder WriteTimestamp(s) on this Metal pass descriptor.
	const bool allowComputePassScan = (encKind == 'C' &&
									   passStage == kMVKBarrierStageCompute &&
									   openUse == kMVKCommandUseDispatch &&
									   !getMVKConfig().rtDispatchEncoderSplit &&
									   !_device->getEncoderSerialFence());
	constexpr uint32_t kMaxLookAheadScan = 64u;
	MVKCommand* scan = _currentEncodeCmd->_next;
	uint32_t scanned = 0u;
	while (scan && scan->getKind() != kMVKCommandKindWriteTimestamp && scanned < kMaxLookAheadScan) {
		++scanned;
		if (scan->isTimestampPassSafeState() || scan->isHostDeferredQueryCopy()) {
			scan = scan->_next;
			continue;
		}
		if (allowComputePassScan) {
			if (scan->getKind() == kMVKCommandKindComputeWork && scan->allowsEndTimestampLookAhead(copyAlign)) {
				scan = scan->_next;
				continue;
			}
			if (scan->isPipelineBarrier() && scan->provablyConsolidatesIntoOpenCompute(this)) {
				scan = scan->_next;
				continue;
			}
		}
		break;
	}

	const uint32_t ownStageBit = (1u << passStage);
	const uint32_t otherStagesMask = (((1u << kMVKBarrierStageCount) - 1u) & ~ownStageBit);
	const auto& fs = _pEncodingContext->fenceSlots;
	const uint32_t willWaitMask = getDevice()->barriersUseFences() ? mvkBarrierStageWillWaitMask(fs, passStage) : 0u;
	if (scan && scan->getKind() == kMVKCommandKindWriteTimestamp &&
		!mvkTimestampIsStartBoundStage(static_cast<MVKCmdWriteTimestamp*>(scan)->getStage())) {
		MVKCommand* afterTs = scan;
		while (afterTs) {
			if (afterTs->getKind() == kMVKCommandKindWriteTimestamp) {
				if (mvkTimestampIsStartBoundStage(static_cast<MVKCmdWriteTimestamp*>(afterTs)->getStage())) {
					break;	// Closes open non-render encoder at start-bound WriteTimestamp
				}
				afterTs = afterTs->_next;
				continue;
			}
			if (afterTs->isHostDeferredQueryCopy()) {
				afterTs = afterTs->_next;
				continue;
			}
			break;
		}
		uint32_t afterStateSkip = 0u;
		while (afterTs && afterTs->isTimestampPassSafeState() && afterStateSkip < kMaxLookAheadScan) {
			afterTs = afterTs->_next;
			++afterStateSkip;
		}
		bool closesAfterTs = false;
		if (!afterTs) {
			closesAfterTs = !_isEncodingSecondary;
		} else if (afterTs->getKind() == kMVKCommandKindWriteTimestamp) {
			closesAfterTs = mvkTimestampIsStartBoundStage(static_cast<MVKCmdWriteTimestamp*>(afterTs)->getStage());
		} else if (afterTs->isPipelineBarrier()) {
			closesAfterTs = !(allowComputePassScan && afterTs->provablyConsolidatesIntoOpenCompute(this));
		} else {
			closesAfterTs = !afterTs->allowsEndTimestampLookAhead(copyAlign) ||
							mvkCommandKindClosesNonRenderEncoder(afterTs->getKind(), encKind, passStage, dispatchType, getDevice()->concurrentAppCompute());
		}
		if (closesAfterTs) {
			bool needOwnStageSelfBarrier = false;
			const bool canSelfFenceOwnStage = getDevice()->barriersUseFences() &&
											  _pEncodingContext->mvkQueue != nullptr &&
											  commandUseToBarrierStage(openUse) == passStage &&
											  fs.update[passStage] >= 0;
			while (scan && scan->getKind() == kMVKCommandKindWriteTimestamp) {
				auto* tsCmd = static_cast<MVKCmdWriteTimestamp*>(scan);
				VkPipelineStageFlags2 st = tsCmd->getStage();
				if (mvkTimestampIsStartBoundStage(st)) { break; }
				uint64_t bmask = mvkBarrierStagesFromPipelineStageFlags(st, getDevice());
				if (!(bmask & ownStageBit) || ((bmask & otherStagesMask) &&
					st != VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT && st != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) {
					break;
				}
				const uint32_t requiredReadyMask =
					(st == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT || st == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
						? ((1u << kMVKBarrierStageCount) - 1u)
						: (uint32_t)bmask;
				const uint32_t pendingStages = fs.unwaitedStages | (fs.updatedInSubmissionMask & ownStageBit);
				const uint32_t missingMask = pendingStages & requiredReadyMask & ~willWaitMask;
				if (missingMask != 0 && (missingMask != ownStageBit || !canSelfFenceOwnStage)) {
					break;
				}
				auto* tsPool = static_cast<MVKTimestampQueryPool*>(tsCmd->getQueryPool());
				id<MTLCounterSampleBuffer> csb = tsPool ? tsPool->getMTLCounterBuffer() : nil;
				if (!csb || !attachSlot(csb, tsCmd->getQuery(), false)) { break; }
				if (missingMask == ownStageBit) { needOwnStageSelfBarrier = true; }
				_consumedLookAheadTimestamps.push_back({ tsCmd, tsCmd->getQuery() });
				scan = scan->_next;
			}
			if (needOwnStageSelfBarrier) {
				// Only own stage had unwaited prior work: emit a same-stage fence wait on this
				// encoder (consumed immediately by encodeBarrierWaits(openUse)) so the attached
				// endOfEncoderSampleIndex stays monotonic with zero 1x1 dummy pass and zero
				// cross-engine _stageCountersMTLFence serialization.
				setBarrier(ownStageBit, ownStageBit);
			}
		}
	}
}

void MVKCommandEncoder::markTimestamp(MVKTimestampQueryPool* pQueryPool, uint32_t query, VkPipelineStageFlags2 stage) {
    uint32_t queryCount = 1;
    if (isInRenderPass() && getSubpass()->isMultiview()) {
        queryCount = getSubpass()->getViewCountInMetalPass(_multiviewPassIndex);
    }
	addActivatedQueries(pQueryPool, query, queryCount);

	if (pQueryPool->hasMTLCounterBuffer()) {
		MVKCounterSamplingFlags sampPts = getMetalFeatures().counterSamplingPoints;
		const bool stageBound = mvkIsAnyFlagEnabled(sampPts, MVK_COUNTER_SAMPLING_AT_PIPELINE_STAGE);
		for (uint32_t qOfst = 0; qOfst < queryCount; qOfst++) {
			uint32_t q = query + qOfst;
			if (!stageBound) {
				encodeGPUCounterSample(pQueryPool, q, sampPts);
				continue;
			}
			if (consumeLookAheadTimestamp(_currentEncodeCmd, q)) {
				if (!isInRenderPass() && _consumedLookAheadTimestamps.empty()) {
					endCurrentMetalEncoding();
				}
				continue;
			}
			// A start-bound timestamp outside a render pass closes any
			// open non-render encoder first so it attaches as startOfEncoderSampleIndex on the next
			// encoder (or flushes cleanly at endEncoding() if no encoder follows) instead of spawning
			// a dummy stage-pass encoder.
			if (!isInRenderPass() && mvkTimestampIsStartBoundStage(stage) && !timestampTestForceStagePassFallback()) {
				if (_mtlComputeEncoder || _mtlBlitEncoder || _mtlAccelerationStructureEncoder) {
					endCurrentMetalEncoding();
				}
				bool samePoolPending = false;
				for (const auto& entry : _pendingStartTimestamps) {
					if (entry.queryPool == pQueryPool) {
						samePoolPending = true;
						break;
					}
				}
				if (_pendingStartTimestamps.size() >= kMVKTimestampAttachmentSlotCount || samePoolPending) {
					flushPendingStageTimestamps();
				}
				_pendingStartTimestamps.push_back({ pQueryPool, q, 0, true });
				continue;
			}
			if (!_pendingStartTimestamps.empty()) {
				for (const auto& entry : _pendingStartTimestamps) {
					_timestampStageCounterQueries.push_back(entry);
				}
				_pendingStartTimestamps.clear();
			}
			uint32_t wmask = mvkTimestampWaitStageMask(stage, _pEncodingContext->fenceSlots, getDevice());
			if (stage == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT || stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
				// Include the currently-open encoder's active barrier stages so encodeTimestampStageCounterSamples()
				// waits on the fences encodeBarrierUpdates emits when this encoder closes (e.g.
				// compute-inlined vkCmdCopyBuffer followed directly by WriteTimestamp(BOTTOM_OF_PIPE)).
				if (_mtlRenderEncoder) {
					if (_mtlRenderEncoderHasVertexWork) { wmask |= (1u << kMVKBarrierStageVertex); }
					if (_mtlRenderEncoderHasObjectMeshWork) { wmask |= (1u << kMVKBarrierStageObjectMesh); }
					wmask |= (1u << kMVKBarrierStageFragment);
				}
				if (_mtlComputeEncoder) { wmask |= _mtlComputeEncoderStageMask; }
				if (_mtlBlitEncoder) { wmask |= _mtlBlitEncoderStageMask; }
				if (_mtlAccelerationStructureEncoder) { wmask |= (1u << kMVKBarrierStageAccelerationStructure); }
			}
			_timestampStageCounterQueries.push_back({ pQueryPool, q, wmask, false });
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
	if (qCnt == 0) { return; }

	// ⚠ Do NOT close encoders here. This function's ONLY caller is the tail of
	// endCurrentMetalEncoding(), which has already closed every encoder immediately above —
	// so a call to it would be redundant, and it is also unbounded recursion, because that
	// tail calls straight back into this function. `qCnt == 0` cannot break the cycle:
	// _timestampStageCounterQueries is not cleared until after the loop below, so the
	// re-entrant call still sees a non-empty vector. Adding the call cost a stack-overflow
	// SIGSEGV on every submit carrying a stage-counter timestamp, which took
	// out query-pool reset and timestamp synchronization issues. The sampling encoders below are local (mtlEnc) and are
	// never stored in _mtlRenderEncoder, so there is nothing here that needs closing.

	uint32_t qIdx = 0;
	while (qIdx < qCnt) {
		auto* rpDesc = [MTLRenderPassDescriptor new];
		rpDesc.renderTargetWidth = 1;
		rpDesc.renderTargetHeight = 1;
		rpDesc.defaultRasterSampleCount = 1;

		auto* sbAttDesc = rpDesc.sampleBufferAttachments[0];
		auto& tsQry0 = _timestampStageCounterQueries[qIdx++];
		sbAttDesc.sampleBuffer = tsQry0.queryPool->getMTLCounterBuffer();
		sbAttDesc.startOfVertexSampleIndex = tsQry0.query;
		uint32_t waitMask = tsQry0.stageMask;

		if (qIdx < qCnt && _timestampStageCounterQueries[qIdx].queryPool == tsQry0.queryPool) {
			auto& tsQry1 = _timestampStageCounterQueries[qIdx++];
			sbAttDesc.endOfVertexSampleIndex = tsQry1.query;
			waitMask |= tsQry1.stageMask;
		} else {
			sbAttDesc.endOfVertexSampleIndex = MTLCounterDontSample;
		}

		auto* mtlEnc = [_mtlCmdBuffer renderCommandEncoderWithDescriptor: rpDesc];
		if (!mtlEnc) { [rpDesc release]; handleFailedAuxRenderPass(kMVKCommandUseRecordGPUCounterSample, "nil timestamp render encoder"); break; }
		if ( !mvkLongCBTestMiscountMTLEncoder() ) { noteMTLEncoderOpened(kMVKEncoderCountRender); }
		if (MVKEncoderJournal* j = _pEncodingContext->journal()) { j->stageTimestampDummyPasses++; }
		_cmdBuffer->setMetalObjectLabel(mtlEnc, mvkMTLRenderCommandEncoderLabel(kMVKCommandUseRecordGPUCounterSample));
		[rpDesc release];
		if (timestampTestForceStagePassFallback()) {
			if (_stageCountersSignaler != kMVKStageCountersSignalerNone) {
				if (id<MTLFence> f = getStageCountersMTLFence()) {
					[mtlEnc waitForFence: f beforeStages: getPreFragmentMTLRenderStages()];
				}
			}
			if (id<MTLFence> f = getStageCountersMTLFence()) {
				[mtlEnc updateFence: f afterStages: MTLRenderStageFragment];
				_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
			} else {
				_stageCountersSignaler = kMVKStageCountersSignalerNone;
			}
		} else if (getDevice()->barriersUseFences() && _pEncodingContext->mvkQueue) {
			MVKQueue* mvkQueue = _pEncodingContext->mvkQueue;
			auto& fs = _pEncodingContext->fenceSlots;
			for (int s = 0; s < kMVKBarrierStageCount; ++s) {
				if (!(waitMask & (1u << s))) { continue; }
				uint64_t waitSlots = fs.unionPendingForProducer(s) | fs.unionWaitsForProducer(s);
				if ((fs.update[s] > 0) || (fs.update[s] == 0 && (fs.unwaitedStages & (1u << s)))) {
					waitSlots |= (1ull << fs.update[s]);
				}
				while (waitSlots) {
					int slot = __builtin_ctzll(waitSlots);
					waitSlots &= (waitSlots - 1);
					[mtlEnc waitForFence: mvkQueue->getFence((MVKBarrierStage)s, slot) beforeStages: MTLRenderStageVertex];
					if (s == kMVKBarrierStageCompute) {
						_pEncodingContext->crossStageWaitedComputeSlots |= (1ull << slot);
					}
				}
			}
			if (_stageCountersSignaler != kMVKStageCountersSignalerNone) {
				if (id<MTLFence> f = getStageCountersMTLFence()) {
					[mtlEnc waitForFence: f beforeStages: getPreFragmentMTLRenderStages()];
				}
			}
			if (id<MTLFence> f = getStageCountersMTLFence()) {
				[mtlEnc updateFence: f afterStages: MTLRenderStageFragment];
				_stageCountersSignaler = kMVKStageCountersSignalerRenderOrCompute;
			} else {
				_stageCountersSignaler = kMVKStageCountersSignalerNone;
			}
		}
		[mtlEnc endEncoding];
	}
	_timestampStageCounterQueries.clear();
}

id<MTLFence> MVKCommandEncoder::getAccelSerializeMTLFence() {
	if ( !_accelSerializeMTLFence && _mtlCmdBuffer ) {
		// Created as a local ref and released by the command buffer's completion handler, the
		// same lifetime the convert fence below uses.
		id<MTLFence> mtlFence = [getMTLDevice() newFence];
		if (mtlFence) {
			MVKDevice* mvkDev = getDevice();
			beginAsyncCompletion();
			[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
				[mtlFence release];
				mvkDev->endAsyncCompletion();
			}];

			_accelSerializeMTLFence = mtlFence;		// retained
		}
	}
	return _accelSerializeMTLFence;
}

id<MTLFence> MVKCommandEncoder::getAccelConvertMTLFence() {
	if ( !_accelConvertMTLFence && _mtlCmdBuffer ) {
		// Create MTLFence as local ref and pass to completion handler
		// block to release once MTLCommandBuffer no longer needs it.
		id<MTLFence> mtlFence = [getMTLDevice() newFence];
		if (mtlFence) {
			MVKDevice* mvkDev = getDevice();
			beginAsyncCompletion();
			[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
				[mtlFence release];
				mvkDev->endAsyncCompletion();
			}];

			_accelConvertMTLFence = mtlFence;		// retained
		}
	}
	return _accelConvertMTLFence;
}

id<MTLFence> MVKCommandEncoder::getStageCountersMTLFence() {
	if ( !_stageCountersMTLFence && _mtlCmdBuffer ) {
		// Create MTLFence as local ref and pass to completion handler
		// block to release once MTLCommandBuffer no longer needs it.
		id<MTLFence> mtlFence = [getMTLDevice() newFence];
		if (mtlFence) {
			MVKDevice* mvkDev = getDevice();
			beginAsyncCompletion();
			[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
				[mtlFence release];
				mvkDev->endAsyncCompletion();
			}];

			_stageCountersMTLFence = mtlFence;		// retained
		}
	}
	return _stageCountersMTLFence;
}

void MVKCommandEncoder::markAccelerationStructureQueries(MVKQueryPool* pQueryPool, uint32_t firstQuery, uint32_t queryCount) {
    addActivatedQueries(pQueryPool, firstQuery, queryCount);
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
    if ( !pQueryPool ) { return; }
    if ( !_pActivatedQueries ) { _pActivatedQueries = new MVKActivatedQueries(); }
    auto [it, inserted] = _pActivatedQueries->try_emplace(pQueryPool);
    if (inserted && !MVKDevice::mvkSyncTestSkipDeviceAsyncDrain()) {
        pQueryPool->retain();
    }
    pQueryPool->appendActivatedQueries(query, queryCount, it->second);
}

// Register a command buffer completion handler that finishes each activated query.
// Ownership of the collection of activated queries is passed to the handler.
void MVKCommandEncoder::finishQueries() {
    if ( !_pActivatedQueries ) { return; }

    MVKActivatedQueries* pAQs = _pActivatedQueries;
    _pActivatedQueries = nullptr;
    const bool skipRetain = MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
    if ( !_mtlCmdBuffer ) {
        if ( !skipRetain ) {
            for (auto& qryPair : *pAQs) { qryPair.first->release(); }
        }
        delete pAQs;
        return;
    }

    MVKDevice* mvkDev = getDevice();
    beginAsyncCompletion();
    [_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mtlCmdBuff) {
        for (auto& qryPair : *pAQs) {
            qryPair.first->finishQueries(qryPair.second.contents());
            if ( !skipRetain ) { qryPair.first->release(); }
        }
        delete pAQs;
        mvkDev->endAsyncCompletion();
    }];
}

// Runs the vkCmdCopyQueryPoolResults() destination writes that could not be produced by GPU
// work inside this command buffer (see PendingQueryHostCopy). Called from endEncoding()
// STRICTLY AFTER finishQueries(): Metal runs completed handlers in the order they were
// added, and the handler finishQueries() installs is what promotes these queries from
// DeviceAvailable to Available. Installing this one first would make every query read back
// as unavailable and write nothing.
void MVKCommandEncoder::flushPendingQueryHostCopiesSlow() {
	if ( !_pDeferredEncodeState || !_pDeferredEncodeState->queryHostCopies ) { return; }

	auto* pCopies = _pDeferredEncodeState->queryHostCopies;
	_pDeferredEncodeState->queryHostCopies = nullptr;
	maybeDeleteDeferredEncodeState();
	const bool skipRetain = MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();

	if ( !_mtlCmdBuffer ) {
		for (auto& c : *pCopies) {
			if (!skipRetain && c.queryPool) { c.queryPool->release(); }
			[c.destMTLBuffer release];
		}
		delete pCopies;
		return;
	}

	MVKDevice* mvkDev = getDevice();
	beginAsyncCompletion();
	[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mtlCmdBuff) {
		for (auto& c : *pCopies) {
			c.queryPool->writeHostResults(c.firstQuery, c.queryCount, c.destMTLBuffer,
										  c.destOffset, c.stride, c.flags);
			if (!skipRetain && c.queryPool) { c.queryPool->release(); }
			[c.destMTLBuffer release];
		}
		delete pCopies;
		mvkDev->endAsyncCompletion();
	}];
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
	if (queryPool && !MVKDevice::mvkSyncTestSkipDeviceAsyncDrain()) { queryPool->retain(); }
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

void MVKCommandEncoder::flushRetainedIOSurfaceTexturesSlow() {
	if (!_pDeferredEncodeState || !_pDeferredEncodeState->retainedIOSurfaceTextures) { return; }
	NSMutableArray<id<MTLTexture>>* retained = _pDeferredEncodeState->retainedIOSurfaceTextures;
	_pDeferredEncodeState->retainedIOSurfaceTextures = nil;
	maybeDeleteDeferredEncodeState();
	if (_mtlCmdBuffer) {
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) { (void)retained; }];
	}
	[retained release];
}

const MVKStagedSwapchainDescriptorSet* MVKCommandEncoder::getOrStageSwapchainMetal3Set(
	const MVKDescriptorSet* set,
	const MVKDescriptorSetSamplerRecords* sr) {
	if (!set || !sr || !set->layout || !set->gpuBuffer) { return nullptr; }
	const MVKDescriptorSetLayout* dsl = set->layout;
	// Variable-count layouts store only the pre-variable prefix in _gpuSize; when aux offsets
	// (spvDescMeta / OutlinedData IUBs) are present, MVKDescriptorPool::initDescriptorSet() records
	// the full aligned per-set byte length (including trailing aux/IUB payload) in set->gpuBufferSize.
	const uint32_t exactGpuSize = (dsl->isMainGPUBufferVariable() && dsl->numAuxOffsets() > 0u)
		? set->gpuBufferSize
		: std::min<uint32_t>(set->gpuBufferSize, dsl->gpuSize(set->variableDescriptorCount));
	if (exactGpuSize == 0u) { return nullptr; }

	const bool cacheable = !dsl->isPushDescriptorSetLayout();
	const uint64_t rev = sr->recordRevision.load(std::memory_order_acquire);
	MVKStagedSwapchainDescriptorSet* existingSlot = nullptr;
	if (cacheable && _pDeferredEncodeState && _pDeferredEncodeState->stagedSwapchainSets) {
		for (auto& entry : *_pDeferredEncodeState->stagedSwapchainSets) {
			if (entry.set == set) {
				if (entry.recordRevision == rev && entry.stagedAlloc && entry.stagedAlloc->_mtlBuffer) {
					return &entry;
				}
				// Mid-CB revision miss: park old +1 retained textures until endEncoding()/split/dtor
				// so RETAIN_CB_REFERENCES=1 / ABA never see a premature mid-CB release.
				if (!entry.resolvedTextures.empty()) {
					if (!_pDeferredEncodeState->evictedSwapchainTextures) {
						_pDeferredEncodeState->evictedSwapchainTextures = new MVKSmallVector<id<MTLTexture>, 4>();
					}
					for (auto& rt : entry.resolvedTextures) {
						if (rt.tex) {
							_pDeferredEncodeState->evictedSwapchainTextures->push_back(rt.tex);
						}
					}
					entry.resolvedTextures.clear();
				}
				entry.stagedAlloc = nullptr;
				entry.recordRevision = 0u;
				existingSlot = &entry;
				break;
			}
		}
	}

	struct SwapSnap {
		MVKRetainedImageView view;
		uint32_t binding;
		uint32_t elementIndex;
		VkShaderStageFlags stageFlags;
		uint8_t planeIndex;
		uint8_t isWritable;
	};
	MVKSmallVector<SwapSnap, 4> snap;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		for (uint32_t i = 0, n = sr->ioSurfaceCount; i < n; i++) {
			const auto& e = sr->ioSurfaceEntries[i];
			if (e.isSwapchainView && e.swapchainImageView) {
				snap.push_back({ MVKRetainedImageView(e.swapchainImageView),
				                 e.binding, e.elementIndex, e.stageFlags, e.planeIndex, e.isWritable });
			}
		}
	}

	const MVKMTLBufferAllocation* staged = tryGetTempMTLBuffer(exactGpuSize);
	if (!staged || staged->isEmergency() || !staged->_mtlBuffer || staged->_length < exactGpuSize || !staged->getContents()) {
		noteEncodingOutOfMemory();
		return nullptr;
	}

	char* stagedBase = static_cast<char*>(staged->getContents());
	memcpy(stagedBase, set->gpuBuffer, exactGpuSize);
	const uint64_t stagedGPUAddr = staged->_mtlBuffer.gpuAddress + staged->_offset;
	mvkRebaseMetal3StagedArgBufPointers(dsl, set->variableDescriptorCount, set->auxIndices, stagedBase, stagedGPUAddr);

	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->stagedSwapchainSets) {
		_pDeferredEncodeState->stagedSwapchainSets = new MVKSmallVector<MVKStagedSwapchainDescriptorSet, 4>();
	}
	if (!existingSlot) {
		_pDeferredEncodeState->stagedSwapchainSets->emplace_back();
		existingSlot = &_pDeferredEncodeState->stagedSwapchainSets->back();
	}
	existingSlot->set = cacheable ? set : nullptr;
	existingSlot->recordRevision = rev;
	existingSlot->stagedAlloc = staged;
	existingSlot->resolvedTextures.clear();

	for (const auto& s : snap) {
		id<MTLTexture> tex = nil;
		MTLResourceID resID = {0};
		uint64_t bufAddr = 0;
		if (s.view.get()->tryResolveCurrentSwapchainTexture(s.planeIndex, &tex, &resID, &bufAddr, nullptr) && tex != nil) {
			mvkPatchMetal3SwapchainEntry(dsl, set->variableDescriptorCount, stagedBase, exactGpuSize,
			                             s.binding, s.elementIndex, s.planeIndex, resID, bufAddr);
			existingSlot->resolvedTextures.push_back({ tex, s.binding, s.elementIndex, s.stageFlags, s.planeIndex, s.isWritable });
		} else {
			if (tex) { [tex release]; }
			mvkPatchMetal3SwapchainEntry(dsl, set->variableDescriptorCount, stagedBase, exactGpuSize,
			                             s.binding, s.elementIndex, s.planeIndex, MTLResourceID{0}, 0);
		}
	}
	return existingSlot;
}

int32_t MVKCommandEncoder::getOrResolveSwapchainOffSet(
	const MVKDescriptorSet* set,
	const MVKDescriptorSetSamplerRecords* sr) {
	if (!set || !sr) { return -1; }
	const uint64_t rev = sr->recordRevision.load(std::memory_order_acquire);
	int32_t existingIdx = -1;
	if (_pDeferredEncodeState && _pDeferredEncodeState->resolvedOffSwapchainSets) {
		auto& vec = *_pDeferredEncodeState->resolvedOffSwapchainSets;
		for (size_t i = 0, n = vec.size(); i < n; i++) {
			auto& entry = vec[i];
			if (entry.set == set) {
				if (entry.recordRevision == rev) {
					return static_cast<int32_t>(i);
				}
				if (!entry.resolvedTextures.empty()) {
					if (!_pDeferredEncodeState->evictedSwapchainTextures) {
						_pDeferredEncodeState->evictedSwapchainTextures = new MVKSmallVector<id<MTLTexture>, 4>();
					}
					for (auto& rt : entry.resolvedTextures) {
						if (rt.tex) {
							_pDeferredEncodeState->evictedSwapchainTextures->push_back(rt.tex);
						}
					}
					entry.resolvedTextures.clear();
				}
				existingIdx = static_cast<int32_t>(i);
				break;
			}
		}
	}

	struct SwapSnap {
		MVKRetainedImageView view;
		uint32_t binding;
		uint32_t elementIndex;
		VkShaderStageFlags stageFlags;
		uint8_t planeIndex;
		uint8_t isWritable;
	};
	MVKSmallVector<SwapSnap, 4> snap;
	{
		MVKUnfairLockGuard lock(sr->ioSurfaceLock);
		for (uint32_t i = 0, n = sr->ioSurfaceCount; i < n; i++) {
			const auto& e = sr->ioSurfaceEntries[i];
			if (e.isSwapchainView && e.swapchainImageView) {
				snap.push_back({ MVKRetainedImageView(e.swapchainImageView),
				                 e.binding, e.elementIndex, e.stageFlags, e.planeIndex, e.isWritable });
			}
		}
	}
	if (snap.empty()) { return -1; }

	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->resolvedOffSwapchainSets) {
		_pDeferredEncodeState->resolvedOffSwapchainSets = new MVKSmallVector<MVKResolvedOffSwapchainSet, 4>();
	}
	auto& vec = *_pDeferredEncodeState->resolvedOffSwapchainSets;
	if (existingIdx < 0) {
		existingIdx = static_cast<int32_t>(vec.size());
		vec.emplace_back();
	}
	auto& slot = vec[static_cast<size_t>(existingIdx)];
	slot.set = set;
	slot.recordRevision = rev;
	slot.resolvedTextures.clear();

	for (const auto& s : snap) {
		id<MTLTexture> tex = nil;
		if (!s.view.get()->tryResolveCurrentSwapchainTexture(s.planeIndex, &tex, nullptr, nullptr, nullptr)) {
			if (tex) { [tex release]; tex = nil; }
		}
		// Keep even nil entries in resolvedTextures so executeBindOps binds nil rather than stale cpuBuffer.
		slot.resolvedTextures.push_back({ tex, s.binding, s.elementIndex, s.stageFlags, s.planeIndex, s.isWritable });
	}
	return existingIdx;
}

void MVKCommandEncoder::setPushSwapchainTexEntries(uint32_t bindPointIdx, MVKSmallVector<MVKResolvedSwapchainTex, 2>&& entries) {
	if (bindPointIdx >= 3u) {
		for (auto& e : entries) {
			if (e.tex) { [e.tex release]; }
		}
		entries.clear();
		return;
	}
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->pushSwapchainTexEntries) {
		_pDeferredEncodeState->pushSwapchainTexEntries = new std::array<MVKSmallVector<MVKResolvedSwapchainTex, 2>, 3>();
	}
	auto& dst = (*_pDeferredEncodeState->pushSwapchainTexEntries)[bindPointIdx];
	if (!dst.empty()) {
		if (!_pDeferredEncodeState->evictedSwapchainTextures) {
			_pDeferredEncodeState->evictedSwapchainTextures = new MVKSmallVector<id<MTLTexture>, 4>();
		}
		for (auto& old : dst) {
			if (old.tex) { _pDeferredEncodeState->evictedSwapchainTextures->push_back(old.tex); }
		}
		dst.clear();
	}
	for (auto& e : entries) {
		dst.push_back(e);
	}
	entries.clear();
}

void MVKCommandEncoder::clearPushSwapchainTexEntriesSlow(uint32_t bindPointIdx) {
	if (bindPointIdx >= 3u || !_pDeferredEncodeState || !_pDeferredEncodeState->pushSwapchainTexEntries) { return; }
	auto& dst = (*_pDeferredEncodeState->pushSwapchainTexEntries)[bindPointIdx];
	if (dst.empty()) { return; }
	if (!_pDeferredEncodeState->evictedSwapchainTextures) {
		_pDeferredEncodeState->evictedSwapchainTextures = new MVKSmallVector<id<MTLTexture>, 4>();
	}
	for (auto& old : dst) {
		if (old.tex) { _pDeferredEncodeState->evictedSwapchainTextures->push_back(old.tex); }
	}
	dst.clear();
}

void MVKCommandEncoder::clearStagedSwapchainSetsSlow() {
	if (!_pDeferredEncodeState) { return; }
	if (_pDeferredEncodeState->stagedSwapchainSets) {
		for (auto& entry : *_pDeferredEncodeState->stagedSwapchainSets) {
			for (auto& rt : entry.resolvedTextures) {
				if (rt.tex) { [rt.tex release]; }
			}
		}
		delete _pDeferredEncodeState->stagedSwapchainSets;
		_pDeferredEncodeState->stagedSwapchainSets = nullptr;
	}
	if (_pDeferredEncodeState->resolvedOffSwapchainSets) {
		for (auto& entry : *_pDeferredEncodeState->resolvedOffSwapchainSets) {
			for (auto& rt : entry.resolvedTextures) {
				if (rt.tex) { [rt.tex release]; }
			}
		}
		delete _pDeferredEncodeState->resolvedOffSwapchainSets;
		_pDeferredEncodeState->resolvedOffSwapchainSets = nullptr;
	}
	if (_pDeferredEncodeState->pushSwapchainTexEntries) {
		for (auto& vec : *_pDeferredEncodeState->pushSwapchainTexEntries) {
			for (auto& rt : vec) {
				if (rt.tex) { [rt.tex release]; }
			}
		}
		delete _pDeferredEncodeState->pushSwapchainTexEntries;
		_pDeferredEncodeState->pushSwapchainTexEntries = nullptr;
	}
	if (_pDeferredEncodeState->evictedSwapchainTextures) {
		for (id<MTLTexture> tex : *_pDeferredEncodeState->evictedSwapchainTextures) {
			if (tex) { [tex release]; }
		}
		delete _pDeferredEncodeState->evictedSwapchainTextures;
		_pDeferredEncodeState->evictedSwapchainTextures = nullptr;
	}
	maybeDeleteDeferredEncodeState();
}

id<MTLComputeCommandEncoder> MVKCommandEncoder::beginMetalFXInternalComputeEncoding() {
	// Close any active encoder first so MetalFX Step 2b helper kernels open a fresh compute
	// encoder. All helper dispatches (prepareMV, reactiveR8, exposure1x1) read disjoint inputs
	// and write strictly disjoint scratch outputs, so concurrent dispatch has zero hazard.
	endCurrentMetalEncoding();
	id<MTLComputeCommandEncoder> ce = getMTLComputeEncoder(kMVKCommandUseDispatch);
	_state.mtlCompute().reset();
	_state.mtlShared().reset();
	return ce;
}

void MVKCommandEncoder::endMetalFXInternalComputeEncoding() {
	endCurrentMetalEncoding();
}

bool MVKCommandEncoder::encodeMetalFXSpanBegin(bool anySparseBound,
                                               MVKMetalFXSpanContext& outSpanCtx,
                                               bool& outUnsignaledFenceError) {
	outSpanCtx = {};
	outUnsignaledFenceError = false;
	if (!_mtlCmdBuffer) { return false; }

	if (!_pendingStartTimestamps.empty()) {
		flushPendingStageTimestamps();
	}

	MVKEncoderJournal* journal = _pEncodingContext ? _pEncodingContext->journal() : nullptr;
	outSpanCtx.journal = journal;

	const bool noFenceBridge = _device->isMetalFXTestNoFenceBridge();
	const bool useFenceBridge = !noFenceBridge &&
	                            getDevice()->barriersUseFences() &&
	                            _pEncodingContext &&
	                            _pEncodingContext->mvkQueue != nullptr;

	const bool placementSparse = _device->getPhysicalDevice()->getMetalFeatures()->placementSparse;
	const uint64_t rsEpoch = placementSparse ? _device->getSparseResourceStateEpoch() : 0u;
	// Read-only sparse RS check: NEVER mutates MVKQueue::_consumedSparseRSEpoch[0..3].
	// For prefill (_cmdSubmission == nullptr), emit conservatively even when rsEpoch == 0u;
	// for submit-time encoding, needsSparseResourceStateBarrierForMetalFX() returns false if rsEpoch == 0u.
	const bool needsSparseRS = anySparseBound && placementSparse && !mvkSparseTestNoResourceStateBarrier() &&
	                           (_cmdSubmission != nullptr
	                                ? (_pEncodingContext && _pEncodingContext->mvkQueue &&
	                                   _pEncodingContext->mvkQueue->needsSparseResourceStateBarrierForMetalFX(rsEpoch))
	                                : true);

	id<MTLFence> serialFence = _device->getEncoderSerialFence();
	const bool needsGatherEnc = useFenceBridge || needsSparseRS || (journal != nullptr) ||
	                            (serialFence != nil && !noFenceBridge);

	int preWaitSlots[kMVKBarrierStageCount];
	bool hadPreComputeWaits = false;
	for (int k = 0; k < kMVKBarrierStageCount; ++k) {
		if (useFenceBridge && _pEncodingContext) {
			const auto& fs = _pEncodingContext->fenceSlots;
			preWaitSlots[k] = fs.wait[kMVKBarrierStageCompute][k];
			if (preWaitSlots[k] >= 0 || fs.waitExtra[kMVKBarrierStageCompute][k] != 0ull) {
				hadPreComputeWaits = true;
			}
		} else {
			preWaitSlots[k] = -1;
		}
	}
	int fxSlot = -1;

	// Direct Compute-fence chaining:
	// When kMVKBarrierStageCompute's own intra-submission fence is already signaled in this
	// active MTLCommandBuffer (hasPriorMTLCommandBufferWork, not awaiting cross-submit rotation),
	// no non-Compute stage has waited on curSlot in this MTLCommandBuffer (crossStageWaitedComputeSlots),
	// neither row Compute nor column Compute carries a cross-stage wait on curSlot, and no
	// journal/serialFence/sparseRS/stageCounters work is needed, hand the live Compute fence
	// directly to MetalFX (wait + update) and skip opening an empty MTLBlitCommandEncoder.
	bool canDirectChainComputeFence = false;
	if (useFenceBridge && !_device->isMetalFXTestUnsignaledFenceGuard() && (_cmdSubmission != nullptr) &&
	    _pEncodingContext->hasPriorMTLCommandBufferWork &&
	    !needsSparseRS && (journal == nullptr) && (serialFence == nil) &&
	    (_stageCountersSignaler == kMVKStageCountersSignalerNone)) {
		const auto& fs = _pEncodingContext->fenceSlots;
		const int curSlot = fs.update[kMVKBarrierStageCompute];
		const uint32_t compBit = 1u << kMVKBarrierStageCompute;
		if (curSlot > 0 &&
		    ((fs.updatedInSubmissionMask & compBit) != 0u) &&
		    ((fs.crossSubmitRotateMask & compBit) == 0u) &&
		    (((_pEncodingContext->crossStageWaitedComputeSlots >> curSlot) & 1ull) == 0ull) &&
		    (fs.wait[kMVKBarrierStageCompute][kMVKBarrierStageCompute] < 0 ||
		     fs.wait[kMVKBarrierStageCompute][kMVKBarrierStageCompute] == curSlot) &&
		    fs.waitExtra[kMVKBarrierStageCompute][kMVKBarrierStageCompute] == 0ull) {
			canDirectChainComputeFence = true;
			for (int i = 0; i < kMVKBarrierStageCount; ++i) {
				if (i == kMVKBarrierStageCompute) { continue; }
				// Row Compute: Compute waiting on another stage i
				if (fs.wait[kMVKBarrierStageCompute][i] >= 0 ||
				    fs.waitExtra[kMVKBarrierStageCompute][i] != 0ull) {
					canDirectChainComputeFence = false;
					break;
				}
				// Column Compute: another stage i waiting on curSlot
				if (fs.wait[i][kMVKBarrierStageCompute] == curSlot ||
				    ((fs.waitExtra[i][kMVKBarrierStageCompute] >> curSlot) & 1ull) != 0ull) {
					canDirectChainComputeFence = false;
					break;
				}
			}
		}
	}

	if (canDirectChainComputeFence) {
		auto& fs = _pEncodingContext->fenceSlots;
		const int curSlot = fs.update[kMVKBarrierStageCompute];
		const uint64_t slotBit = 1ull << curSlot;
		const uint32_t compBit = 1u << kMVKBarrierStageCompute;
		if (fs.wait[kMVKBarrierStageCompute][kMVKBarrierStageCompute] == curSlot) {
			fs.subsumedByUpdate[kMVKBarrierStageCompute] |= compBit;
		}
		mvkDisableFlags(fs.updateDirtyBits, compBit);
		if (barConsTestE7PerCB()) { _unfencedPriorCompute = true; }
		mvkDisableFlags(fs.crossSubmitRotateMask, compBit);
		fs.lastUpdateRotatedMask &= ~compBit;
		// Preserve fs.currentUpdateSubsumesSlots[Compute][p] for p != Compute (valid by
		// transitivity: p -> C0(curSlot) -> MetalFX(waits curSlot, updates curSlot)).
		fs.currentUpdateSubsumesSlots[kMVKBarrierStageCompute][kMVKBarrierStageCompute] =
			fs.dominatedByUpdate[kMVKBarrierStageCompute];
		fs.transitiveWaitedBy[kMVKBarrierStageCompute] = 0;
		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if (j != kMVKBarrierStageCompute) {
				fs.currentUpdateSubsumesSlots[j][kMVKBarrierStageCompute] &= ~slotBit;
				_pEncodingContext->encoderSubsumedSlots[j][kMVKBarrierStageCompute] &= ~slotBit;
			}
			fs.transitiveWaitedBy[j] &= ~compBit;
			fs.pendingByPair[j][kMVKBarrierStageCompute] =
				(fs.pendingByPair[j][kMVKBarrierStageCompute] & ~fs.dominatedByUpdate[kMVKBarrierStageCompute]) | slotBit;
			if (j != kMVKBarrierStageCompute) {
				fs.subsumedByUpdate[j] &= ~compBit;
				fs.waitedInCurrentEncoder[j] &= ~compBit;
			}
		}
		fs.updatedInSubmissionMask |= compBit;
		fs.unwaitedStages |= compBit;
		_pEncodingContext->clearEncoderStageState(kMVKBarrierStageCompute);
		_encoderWaitedStagesMask = 0;
		_encoderVertexWaitedStagesMask = 0;
		_encoderObjectMeshWaitedStagesMask = 0;
		_pEncodingContext->hasPriorMTLCommandBufferWork = true;
		fxSlot = curSlot;
		outSpanCtx.fxFence = _pEncodingContext->mvkQueue->getFence(kMVKBarrierStageCompute, curSlot);
		outSpanCtx.fenceSignaledInCB = (outSpanCtx.fxFence != nil);
	} else if (needsGatherEnc) {
		const bool isFirstEncoderInCB = (!_pEncodingContext || !_pEncodingContext->hasPriorMTLCommandBufferWork);
		id<MTLBlitCommandEncoder> gatherEnc = [_mtlCmdBuffer blitCommandEncoder];
		noteMTLEncoderOpened(kMVKEncoderCountBlit);
		if (isFirstEncoderInCB && !_device->isMetalFXTestUnsignaledFenceGuard()) {
			if (const MVKMTLBufferAllocation* stampBuf = tryGetTempMTLBuffer(4, /*isPrivate=*/true)) {
				[gatherEnc fillBuffer: stampBuf->_mtlBuffer
				                range: NSMakeRange(stampBuf->_offset, 4)
				                value: 0];
			}
		}
		waitPendingStageCountersFence(gatherEnc);
		if (needsSparseRS) {
#if MVK_XCODE_26 && !MVK_OS_SIMULATOR
			if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
				if ([gatherEnc respondsToSelector: @selector(barrierAfterQueueStages:beforeStages:)]) {
					[gatherEnc barrierAfterQueueStages: MTLStageResourceState beforeStages: MTLStageAll];
				}
			}
#endif
		}
		_encoderWaitedStagesMask = 0;
		_encoderVertexWaitedStagesMask = 0;
		_encoderObjectMeshWaitedStagesMask = 0;
		if (serialFence != nil) {
			[gatherEnc waitForFence: serialFence];
		}
		if (useFenceBridge) {
			auto& fs = _pEncodingContext->fenceSlots;
			barrierWait(kMVKBarrierStageCompute, gatherEnc);
			if (serialFence != nil) {
				_encoderWaitedStagesMask |= fs.unwaitedStages;
			}
			if (!_device->isMetalFXTestUnsignaledFenceGuard()) {
				barrierUpdate(kMVKBarrierStageCompute, gatherEnc);
				if (barConsTestE7PerCB()) { _unfencedPriorCompute = true; }
				fxSlot = fs.update[kMVKBarrierStageCompute];
				if (fxSlot >= 0) {
					if (hadPreComputeWaits) {
						fs.retireSubsumedWaitsForStage(kMVKBarrierStageCompute, 1ull << kMVKBarrierStageCompute);
						fs.wait[kMVKBarrierStageCompute][kMVKBarrierStageCompute] = fxSlot;
						fs.waitExtra[kMVKBarrierStageCompute][kMVKBarrierStageCompute] = 0ull;
						fs.subsumedByUpdate[kMVKBarrierStageCompute] |= (1u << kMVKBarrierStageCompute);
					}
					outSpanCtx.fxFence = _pEncodingContext->mvkQueue->getFence(kMVKBarrierStageCompute, fxSlot);
					outSpanCtx.fenceSignaledInCB = (outSpanCtx.fxFence != nil);
				}
			} else {
				// diagnostic toggle: omit updateFence to exercise pre-encode fail-fast handling.
				outSpanCtx.fxFence = _pEncodingContext->mvkQueue->getFence(kMVKBarrierStageCompute, 0);
				outSpanCtx.fenceSignaledInCB = false;
				if (serialFence != nil) {
					[gatherEnc updateFence: serialFence];
				}
				_pEncodingContext->clearEncoderStageState(kMVKBarrierStageCompute);
			}
		} else if (serialFence != nil && !noFenceBridge) {
			[gatherEnc updateFence: serialFence];
			outSpanCtx.fxFence = serialFence;
			outSpanCtx.fenceSignaledInCB = true;
		} else if (needsSparseRS && !noFenceBridge && serialFence == nil &&
		           _pEncodingContext && _pEncodingContext->mvkQueue) {
			id<MTLFence> rsFence = _pEncodingContext->mvkQueue->getFence(kMVKBarrierStageCompute, 0);
			if (rsFence != nil) {
				[gatherEnc updateFence: rsFence];
				outSpanCtx.fxFence = rsFence;
				outSpanCtx.fenceSignaledInCB = true;
			}
		}

		if (journal != nullptr && !(outSpanCtx.fxFence != nil && !outSpanCtx.fenceSignaledInCB)) {
			outSpanCtx.spanId = journal->nextMetalFXSpanId++;
			NSString* lbl = [[NSString alloc] initWithFormat: @"MVKMetalFXSpanBegin:%u", outSpanCtx.spanId];
			_cmdBuffer->setMetalObjectLabel(gatherEnc, lbl);
			[lbl release];
		}
		[gatherEnc endEncoding];
		_encoderWaitedStagesMask = 0;
		_encoderVertexWaitedStagesMask = 0;
		_encoderObjectMeshWaitedStagesMask = 0;
	}

	if (outSpanCtx.fxFence != nil && !outSpanCtx.fenceSignaledInCB) {
		outUnsignaledFenceError = true;
		return false;
	}

	if (journal != nullptr) {
		uint32_t preBeginIdx = journal->mtlEncoderCount - 1u;
		MVKEncoderJournalEntry je = {};
		je.kind = 'X';
		je.use = kMVKCommandUseDispatch;
		je.mtlEncoder = preBeginIdx;
		je.stages[0] = kMVKBarrierStageCompute;
		for (int k = 0; k < kMVKBarrierStageCount; ++k) {
			je.waitSlots[0][k] = preWaitSlots[k];
		}
		je.updateSlots[0] = fxSlot;
		journal->encoders.push_back(je);
		journal->metalFXSpans.push_back({ outSpanCtx.spanId, (uint32_t)(journal->encoders.size() - 1u), preBeginIdx });
	}

	outSpanCtx.mtlCmdBuffer = _mtlCmdBuffer;
	return true;
}

void MVKCommandEncoder::encodeMetalFXSpanEnd(const MVKMetalFXSpanContext& spanCtx) {
	if (!_mtlCmdBuffer) { return; }
	if (!_cmdSubmission) {
		MVKAssert(false, "encodeMetalFXSpanEnd() must not be called during immediate prefill.");
		return;
	}
	// MetalFX scalers may execute work asynchronously outside encoder-local MTLFence scope;
	// serialize post-encode completion via a per-queue MTLEvent signal+wait strictly before
	// endMark, proxy blit, or any subsequent encoder/CB consumer.
	if (_pEncodingContext && _pEncodingContext->mvkQueue &&
		getMetalFeatures().events && !_device->isMetalFXTestNoPostEventBarrier()) {
		if (id<MTLEvent> mfxEv = _pEncodingContext->mvkQueue->getMetalFXSyncEvent()) {
			uint64_t seq = _pEncodingContext->mvkQueue->allocateMetalFXSyncSeq();
			[_mtlCmdBuffer encodeSignalEvent: mfxEv value: seq];
			[_mtlCmdBuffer encodeWaitForEvent: mfxEv value: seq];
			_pEncodingContext->metalFXPendingPostEventSeq = seq;
		}
	}
	id<MTLFence> serialFence = _device->getEncoderSerialFence();
	const bool stageFallback = _cmdBuffer->_hasStageCounterTimestampCommand && timestampTestForceStagePassFallback();
	if ((spanCtx.journal != nullptr) || (serialFence != nil && spanCtx.fxFence != nil) || stageFallback) {
		id<MTLBlitCommandEncoder> endMark = [_mtlCmdBuffer blitCommandEncoder];
		noteMTLEncoderOpened(kMVKEncoderCountBlit);
		if (spanCtx.journal != nullptr) {
			NSString* lbl = [[NSString alloc] initWithFormat: @"MVKMetalFXSpanEnd:%u", spanCtx.spanId];
			_cmdBuffer->setMetalObjectLabel(endMark, lbl);
			[lbl release];
		}
		if (spanCtx.fxFence != nil && (serialFence != nil || stageFallback)) {
			[endMark waitForFence: spanCtx.fxFence];
		}
		if (serialFence != nil && spanCtx.fxFence != nil) {
			[endMark updateFence: serialFence];
		}
		if (stageFallback) {
			if (id<MTLFence> sf = getStageCountersMTLFence()) {
				[endMark updateFence: sf];
				_stageCountersSignaler = kMVKStageCountersSignalerBlit;
			}
		}
		[endMark endEncoding];
	}
}

void MVKCommandEncoder::encodeMetalFXProxyBlit(id<MTLTexture> srcProxy,
                                               id<MTLTexture> dstOut,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t dstOffX,
                                               uint32_t dstOffY) {
	if (!srcProxy || !dstOut || width == 0u || height == 0u) { return; }
	setBarrier(1ull << kMVKBarrierStageCompute, 1ull << kMVKBarrierStageCompute);
	id<MTLBlitCommandEncoder> outBlit = getMTLBlitEncoder(kMVKCommandUseDispatch);
	[outBlit copyFromTexture: srcProxy
	             sourceSlice: 0
	             sourceLevel: 0
	            sourceOrigin: MTLOriginMake(0, 0, 0)
	              sourceSize: MTLSizeMake(width, height, 1)
	               toTexture: dstOut
	        destinationSlice: 0
	        destinationLevel: 0
	       destinationOrigin: MTLOriginMake(dstOffX, dstOffY, 0)];
	endCurrentMetalEncoding();
}

void MVKCommandEncoder::reportMetalFXEncodeError(VkResult res, const char* msg) {
	VkResult reported = reportError(res, "%s", msg ? msg : "MetalFX encode error");
	if (_cmdSubmission) {
		_cmdSubmission->setConfigurationResult(reported);
	} else if (_cmdBuffer) {
		_cmdBuffer->setConfigurationResult(reported);
	}
}

void MVKCommandEncoder::retainMetalFXScalerForCB(MVKMetalFXScalerEntry* entry) {
	if (!entry) { return; }
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->retainedMetalFXState) {
		_pDeferredEncodeState->retainedMetalFXState = new MVKMetalFXCBRetainedState();
	}
	auto& vec = _pDeferredEncodeState->retainedMetalFXState->scalerEntries;
	for (MVKMetalFXScalerEntry* existing : vec) {
		if (existing == entry) { return; }
	}
	entry->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
	vec.push_back(entry);
}

void MVKCommandEncoder::retainMetalFXScratchForCB(MVKMetalFXScratchEntry* entry) {
	if (!entry) { return; }
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->retainedMetalFXState) {
		_pDeferredEncodeState->retainedMetalFXState = new MVKMetalFXCBRetainedState();
	}
	auto& vec = _pDeferredEncodeState->retainedMetalFXState->scratchEntries;
	for (MVKMetalFXScratchEntry* existing : vec) {
		if (existing == entry) { return; }
	}
	entry->activeRefCount.fetch_add(1u, std::memory_order_acq_rel);
	vec.push_back(entry);
}

void MVKCommandEncoder::transferRetainedMetalFXTexture(id<MTLTexture> retainedTex) {
	if (!retainedTex) { return; }
	if (!_mtlCmdBuffer) {
		[retainedTex release];
		return;
	}
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->retainedMetalFXState) {
		_pDeferredEncodeState->retainedMetalFXState = new MVKMetalFXCBRetainedState();
	}
	auto& vec = _pDeferredEncodeState->retainedMetalFXState->textures;
	for (id<MTLTexture> existing : vec) {
		if (existing == retainedTex) {
			[retainedTex release];
			return;
		}
	}
	vec.push_back(retainedTex);
}

MVKMetalFXCBRetainedState::~MVKMetalFXCBRetainedState() {
	for (MVKMetalFXScalerEntry* e : scalerEntries) {
		MVKMetalFXManager::releaseScalerEntryRef(e);
	}
	for (MVKMetalFXScratchEntry* s : scratchEntries) {
		MVKMetalFXManager::releaseScratchEntryRef(s);
	}
	for (id<MTLTexture> t : textures) {
		[t release];
	}
}

void MVKCommandEncoder::flushRetainedMetalFXStateSlow() {
	if (!_pDeferredEncodeState || !_pDeferredEncodeState->retainedMetalFXState) { return; }
	MVKMetalFXCBRetainedState* retained = _pDeferredEncodeState->retainedMetalFXState;
	_pDeferredEncodeState->retainedMetalFXState = nullptr;
	maybeDeleteDeferredEncodeState();

	if (_mtlCmdBuffer) {
		const bool trackDrain = !MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
		std::shared_ptr<std::atomic<MVKDevice*>> liveDev = trackDrain ? getDevice()->getLiveDeviceToken() : nullptr;
		if (trackDrain) { beginAsyncCompletion(); }
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) {
			delete retained;
			if (trackDrain && liveDev) {
				if (MVKDevice* d = liveDev->load(std::memory_order_acquire)) {
					d->endAsyncCompletion();
				}
			}
		}];
	} else {
		delete retained;
	}
}

void MVKCommandEncoder::flushRetainedEmbeddedSlicesSlow() {
	if (!_pDeferredEncodeState || !_pDeferredEncodeState->retainedEmbeddedSlices) { return; }
	auto* vec = _pDeferredEncodeState->retainedEmbeddedSlices;
	_pDeferredEncodeState->retainedEmbeddedSlices = nullptr;
	maybeDeleteDeferredEncodeState();

	if (_mtlCmdBuffer) {
		const bool trackDrain = !MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
		std::shared_ptr<std::atomic<MVKDevice*>> liveDev = trackDrain ? getDevice()->getLiveDeviceToken() : nullptr;
		if (trackDrain) { beginAsyncCompletion(); }
		[_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) {
			MVKDevice* d = liveDev ? liveDev->load(std::memory_order_acquire) : nullptr;
			for (MVKEmbeddedSamplerSlice* s : *vec) {
				if (trackDrain && d) { s->release(); }
				else { s->releaseDetachedAfterDeviceTeardown(); }
			}
			delete vec;
			if (trackDrain && d) { d->endAsyncCompletion(); }
		}];
	} else {
		for (MVKEmbeddedSamplerSlice* s : *vec) { s->release(); }
		delete vec;
	}
}


#pragma mark Construction

MVKCommandEncoder::MVKCommandEncoder(MVKCommandBuffer* cmdBuffer, MVKPrefillMetalCommandBuffersStyle prefillStyle)
	: MVKBaseDeviceObject(cmdBuffer->getDevice())
	, _cmdBuffer(cmdBuffer)
	, _prefillStyle(prefillStyle) {
	_pActivatedQueries = nullptr;
	_pDeferredEncodeState = nullptr;
	_pPendingASHeaderCopies = nullptr;
	_mtlCmdBuffer = nil;
	_mtlRenderEncoder = nil;
	_mtlComputeEncoder = nil;
	_mtlComputeEncoderUse = kMVKCommandUseNone;
	_mtlComputeEncoderIsConcurrent = false;
	_computeEncoderHasInlinedQueryReset = false;
	_computeEncoderHasInlinedCopy = false;
	_computeEncoderRelabeledForInlineReset = false;
	_pendingInEncoderCopyBarrierScope = 0;
	_mtlBlitEncoder = nil;
	_mtlBlitEncoderUse = kMVKCommandUseNone;
    _mtlAccelerationStructureEncoder = nil;
    _mtlAccelerationStructureEncoderUse = kMVKCommandUseNone;
	_pEncodingContext = nullptr;
	_stageCountersMTLFence = nil;
	_accelConvertMTLFence = nil;
	_accelSerializeMTLFence = nil;
	_flushCount = 0;
}

MVKCommandEncoder::~MVKCommandEncoder() {
	// One MVKCommandEncoder exists per command-buffer encode pass, so the destructor is the
	// one place that catches all three creation paths (submit-time, deferred prefill, and
	// the immediate prefill encoder that never calls encode()).
	reportBarrierStats();
	if (_pActivatedQueries) {
		if ( !MVKDevice::mvkSyncTestSkipDeviceAsyncDrain() ) {
			for (auto& qryPair : *_pActivatedQueries) { qryPair.first->release(); }
		}
		delete _pActivatedQueries;
		_pActivatedQueries = nullptr;
	}
	// Normally handed to a completion handler by flushPendingQueryHostCopies(); this catches
	// the encoder that is destroyed without ever reaching endEncoding() (the immediate
	// prefill encoder that never calls encode()), which would otherwise leak the retains.
	clearStagedSwapchainSets();
	if (_pDeferredEncodeState) {
		if (_pDeferredEncodeState->queryHostCopies) {
			const bool skipRetain = MVKDevice::mvkSyncTestSkipDeviceAsyncDrain();
			for (auto& c : *_pDeferredEncodeState->queryHostCopies) {
				if (!skipRetain && c.queryPool) { c.queryPool->release(); }
				[c.destMTLBuffer release];
			}
			delete _pDeferredEncodeState->queryHostCopies;
			_pDeferredEncodeState->queryHostCopies = nullptr;
		}
		if (_pDeferredEncodeState->retainedIOSurfaceTextures) {
			[_pDeferredEncodeState->retainedIOSurfaceTextures release];
			_pDeferredEncodeState->retainedIOSurfaceTextures = nil;
		}
		if (_pDeferredEncodeState->retainedMetalFXState) {
			delete _pDeferredEncodeState->retainedMetalFXState;
			_pDeferredEncodeState->retainedMetalFXState = nullptr;
		}
		if (_pDeferredEncodeState->retainedEmbeddedSlices) {
			for (MVKEmbeddedSamplerSlice* s : *_pDeferredEncodeState->retainedEmbeddedSlices) {
				s->release();
			}
			delete _pDeferredEncodeState->retainedEmbeddedSlices;
			_pDeferredEncodeState->retainedEmbeddedSlices = nullptr;
		}
		if (_pDeferredEncodeState->dbState) {
			delete _pDeferredEncodeState->dbState;
			_pDeferredEncodeState->dbState = nullptr;
		}
		delete _pDeferredEncodeState->deferredInPassBarrierPairs;
		_pDeferredEncodeState->deferredInPassBarrierPairs = nullptr;
		delete _pDeferredEncodeState->hoistedGSDraws;
		_pDeferredEncodeState->hoistedGSDraws = nullptr;
		_pDeferredEncodeState->hoistedGSDrawCursor = 0;
		_pDeferredEncodeState->outerPrimaryEncodeCmd = nullptr;
		delete _pDeferredEncodeState;
		_pDeferredEncodeState = nullptr;
	}
	// Holds no retains (the range buffers are owned by their acceleration structures), so this
	// is a plain free. A non-empty list here means an encoder died without endEncoding(), the
	// immediate-prefill path above; those copies were never going to reach the GPU anyway.
	delete _pPendingASHeaderCopies;
	_pPendingASHeaderCopies = nullptr;
	delete _hoistedOverflowICBs;
	_hoistedOverflowICBs = nullptr;
	[_mtlRenderEncoder release];
	[_mtlComputeEncoder release];
	[_mtlBlitEncoder release];
	[_mtlAccelerationStructureEncoder release];
	// _stageCountersMTLFence is released after Metal command buffer completion
}

void MVKCommandEncoder::maybeDeleteDeferredEncodeState() {
	if (_pDeferredEncodeState &&
		!_pDeferredEncodeState->queryHostCopies &&
		!_pDeferredEncodeState->retainedIOSurfaceTextures &&
		!_pDeferredEncodeState->retainedMetalFXState &&
		!_pDeferredEncodeState->retainedEmbeddedSlices &&
		!_pDeferredEncodeState->dbState &&
		!_pDeferredEncodeState->deferredInPassBarrierPairs &&
		!_pDeferredEncodeState->hoistedGSDraws &&
		!_pDeferredEncodeState->outerPrimaryEncodeCmd &&
		!_pDeferredEncodeState->hasGSIndirectScratch &&
		!_pDeferredEncodeState->hasSwapchainEncodeCaches()) {
		delete _pDeferredEncodeState;
		_pDeferredEncodeState = nullptr;
	}
}

void MVKCommandEncoder::deferInPassBarrierPair(uint64_t srcMask, uint64_t dstMask) {
	if (!srcMask || !dstMask) { return; }
	if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
	if (!_pDeferredEncodeState->deferredInPassBarrierPairs) {
		_pDeferredEncodeState->deferredInPassBarrierPairs = new MVKSmallVector<std::pair<uint64_t, uint64_t>, 4>();
	}
	for (auto& p : *_pDeferredEncodeState->deferredInPassBarrierPairs) {
		if (p.first == srcMask) {
			p.second |= dstMask;
			return;
		}
	}
	_pDeferredEncodeState->deferredInPassBarrierPairs->emplace_back(srcMask, dstMask);
}

void MVKCommandEncoder::drainDeferredInPassBarrierPairs() {
	if (!_pDeferredEncodeState || !_pDeferredEncodeState->deferredInPassBarrierPairs ||
		_pDeferredEncodeState->deferredInPassBarrierPairs->empty()) {
		return;
	}
	for (const auto& pair : *_pDeferredEncodeState->deferredInPassBarrierPairs) {
		setBarrier(pair.first, pair.second);
	}
	_pDeferredEncodeState->deferredInPassBarrierPairs->clear();
}

void MVKCommandEncoder::clearDeferredInPassBarrierPairs() {
	if (_pDeferredEncodeState && _pDeferredEncodeState->deferredInPassBarrierPairs) {
		_pDeferredEncodeState->deferredInPassBarrierPairs->clear();
	}
}

void MVKCommandEncoder::setSecondaryExecutionContext(MVKCommand* outerPrimaryCmd, bool remainingMayHaveObjectMesh) {
	if (outerPrimaryCmd || _pDeferredEncodeState) {
		if (!_pDeferredEncodeState) { _pDeferredEncodeState = new DeferredEncodeState(); }
		_pDeferredEncodeState->outerPrimaryEncodeCmd = outerPrimaryCmd;
		if (!outerPrimaryCmd) { maybeDeleteDeferredEncodeState(); }
	}
	_remainingSecondaryCBsMayHaveObjectMesh = remainingMayHaveObjectMesh;
}

void MVKCommandEncoder::restoreSecondaryExecutionContext(MVKCommand* prevOuterPrimaryCmd, bool prevRemaining) {
	if (_pDeferredEncodeState) {
		_pDeferredEncodeState->outerPrimaryEncodeCmd = prevOuterPrimaryCmd;
		if (!prevOuterPrimaryCmd) { maybeDeleteDeferredEncodeState(); }
	}
	_remainingSecondaryCBsMayHaveObjectMesh = prevRemaining;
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
		case kMVKCommandUseRecordGPUCounterSample:          return @"Record GPU Counter Sample RenderEncoder";
        default:                                            return @"Unknown Use RenderEncoder";
    }
}

NSString* mvkMTLBlitCommandEncoderLabel(MVKCommandUse cmdUse) {
    switch (cmdUse) {
        case kMVKCommandUsePipelineBarrier:                 return @"vkCmdPipelineBarrier BlitEncoder";
        case kMVKCommandUseDispatch:                        return @"vkCmdDispatch (MetalFX adapter) BlitEncoder";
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
		case kMVKCommandUseDrawIndirectConvertBuffers:      return @"vkCmdDraw (convert indirect buffers) BlitEncoder";
		case kMVKCommandUseIndirectCountPrep:               return @"vkCmdDrawIndirectCount (prep hoisted to pass start) BlitEncoder";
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
		case kMVKCommandUseIndirectCountPrep:               return @"vkCmdDrawIndirectCount (prep hoisted to pass start) ComputeEncoder";
        case kMVKCommandUseResetQueryPool:                  return @"vkCmdResetQueryPool ComputeEncoder";
        case kMVKCommandUseCopyQueryPoolResults:            return @"vkCmdCopyQueryPoolResults ComputeEncoder";
        case kMVKCommandUseAccumOcclusionQuery:             return @"Post-render-pass occlusion query accumulation ComputeEncoder";
        case kMVKCommandConvertUint8Indices:                return @"Convert Uint8 indices to Uint16 ComputeEncoder";
        case kMVKCommandUseBuildAccelerationStructureConvertBuffers:  return @"vkCmdBuildAccelerationStructures (convert instance buffers) ComputeEncoder";
        default:                                                      return @"Unknown Use ComputeEncoder";
    }
}

NSString* mvkMTLAccelerationStructureCommandEncoderLabel(MVKCommandUse cmdUse) {
    switch (cmdUse) {
        case kMVKCommandUseBuildAccelerationStructure:            return @"vkCmdBuildAccelerationStructures AccelerationStructureEncoder";
        case kMVKCommandUseCopyAccelerationStructure:             return @"vkCmdCopyAccelerationStructure AccelerationStructureEncoder";
        case kMVKCommandUseCopyAccelerationStructureToMemory:     return @"vkCmdCopyAccelerationStructureToMemory AccelerationStructureEncoder";
        case kMVKCommandUseCopyMemoryToAccelerationStructure:     return @"vkCmdCopyMemoryToAccelerationStructure AccelerationStructureEncoder";
        case kMVKCommandUseWriteAccelerationStructuresProperties: return @"vkCmdWriteAccelerationStructureProperties AccelerationStructureEncoder";
        default:                                                  return @"Unknown Use AccelerationStructureEncoder";
    }
}
