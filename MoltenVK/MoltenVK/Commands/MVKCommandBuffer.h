/*
 * MVKCommandBuffer.h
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
#pragma once

#include "MVKDevice.h"
#include "MVKCommand.h"
#include "MVKCommandEncoderState.h"
#include "MVKMTLBufferAllocation.h"
#include "MVKRenderPass.h"
#include "MVKCmdPipeline.h"
#include "MVKQueryPool.h"
#include "MVKSmallVector.h"
#include <unordered_map>

class MVKCommandPool;
class MVKQueue;
class MVKQueueCommandBufferSubmission;
class MVKCommandEncoder;
class MVKCommandEncodingPool;
class MVKRenderPass;
class MVKFramebuffer;
class MVKRenderSubpass;
class MVKQueryPool;
class MVKPipeline;
class MVKGraphicsPipeline;
class MVKComputePipeline;
class MVKCmdBeginRenderingBase;

typedef uint64_t MVKMTLCommandBufferID;


#pragma mark -
#pragma mark MVKCommandEncodingContext

struct BarrierFenceSlots {
	uint32_t updateDirtyBits = ~0;
	int update[kMVKBarrierStageCount] = {};
	int wait[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};
};

/**
 * Long command-buffer attribution (long command-buffer stall tracking, internal architecture
 * step 4): while MVK_PRESENT_OBS_FILE is armed, every Metal encoder opened into a queue
 * MTLCommandBuffer is journaled — kind, MoltenVK use, the barrier-fence slots it waits on and
 * updates, and for a render pass its attachments — and the completed handler appends one X block
 * per command buffer whose GPU span (GPUEndTime−GPUStartTime) exceeds MVK_LONG_CB_MS (default 200):
 * one line per encoder, in encode order. The stalling pass is deterministic in position (#12 of
 * the 93-encoder setup CB in the earlier profile), so a single record names its attachments
 * and the fences it waited on. Costs one small struct per encoder while armed; nothing when not.
 * A command buffer that ends in ERROR writes its block whatever its span, followed by Metal's
 * per-encoder fault state joined to these entries (X.fs / X.f, MVKQueue.mm) — which is why arming
 * the journal also requests MTLCommandBufferErrorOptionEncoderExecutionStatus on every command buffer.
 */
struct MVKEncoderJournalEntry {
	struct Attachment { const void* mtlTexture; uint32_t mtlPixelFormat; uint32_t width, height; bool isSwapchain; };
	char kind = '?';							/**< 'R' render, 'C' compute, 'B' blit, 'A' acceleration structure. */
	MVKCommandUse use = kMVKCommandUseNone;
	int waitSlots[3][kMVKBarrierStageCount] = {};	/**< Fence slots waited: render = [Vertex row, Fragment row, ObjectMesh row]; others = [own stage row, ...]. */
	int updateSlots[3] = {};					/**< Fence slots updated at close: render = [Vertex, Fragment, ObjectMesh]; others = [own stage, ...]. */
	MVKBarrierStage stages[3] = { kMVKBarrierStageNone, kMVKBarrierStageNone, kMVKBarrierStageNone };
	MVKSmallVector<Attachment, 3> attachments;	/**< Render passes: color then depth/stencil, in subpass order. */
	VkExtent2D renderArea = {};
	/**
	 * Compute entries: WHICH kernel ran, and how large its launch was. The X.e line names only the
	 * Vulkan command, and the earlier workload path-tracing capture showed why that is not enough: it
	 * attributed 422.9 ms to "one vkCmdDispatch" and could say nothing more — the title's modules are
	 * name-stripped, and no dump existed to match against. shaderHash is the SAME key
	 * MVK_CONFIG_SHADER_DUMP_DIR names its files by (shader-cs-<hash>.metal/.spv), so a long command
	 * buffer's record joins straight to the source of the kernel that ran in it.
	 * An encoder can hold several dispatches when compute barriers are consolidated: the first
	 * kMaxDispatches are kept, dispatchCount counts them all.
	 */
	struct Dispatch { uint64_t shaderHash; uint32_t groups[3]; uint32_t threads[3]; bool indirect; };
	static constexpr uint32_t kMaxDispatches = 16;
	MVKSmallVector<Dispatch, 2> dispatches;
	uint32_t dispatchCount = 0;
	/**
	 * Ray-tracing PIPELINE launches encoded into this compute entry (the X.r line). A launch takes
	 * its encoder as kMVKCommandUseDispatch — deliberately, a command use of its own would move the
	 * encoder-restart and barrier behaviour of the default path — so the X.e line prints it as
	 * "vkCmdDispatch" and, until this existed, recorded no dispatch dimensions for compute telemetry
	 * path-tracing captures were first read as "no vkCmdTraceRays in the frame" for exactly that
	 * reason. raygenHashes are the code hashes of the bound pipeline's raygen stage modules, the SAME
	 * key MVK_CONFIG_SHADER_DUMP_DIR names an RT stage file by (shader-<hash>, no stage tag). Which
	 * of them runs is chosen by the shader binding table on the GPU, so a pipeline with several
	 * lists them all; raygenCount counts them even past kMaxRaygen. afterDispatches is how many
	 * X.d dispatches of this entry were encoded BEFORE the launch — the X.d lines print first, so
	 * without it the order inside a shared encoder would be lost. tg is the threadgroup shape the
	 * launch was dispatched with (the X.r line's `tg=`), known on the indirect path too: it is what
	 */
	struct RTLaunch {
		static constexpr uint32_t kMaxRaygen = 4;
		uint64_t raygenHashes[kMaxRaygen]; uint32_t raygenCount; uint32_t stageCount; uint32_t size[3]; uint32_t tg[3]; uint32_t afterDispatches; bool indirect;
	};
	static constexpr uint32_t kMaxRTLaunches = 8;
	MVKSmallVector<RTLaunch, 1> rtLaunches;
	uint32_t rtLaunchCount = 0;
	/**
	 * Which METAL encoder of the MTLCommandBuffer this entry lives in, counting every encoder opened
	 * into it (MVKEncoderJournal::mtlEncoderCount). NOT the entry's own ordinal, in both directions:
	 * a compute, blit or acceleration-structure encoder that is re-purposed for another command use
	 * gets a second ENTRY in the same Metal encoder, and several paths open a Metal encoder the
	 * journal never sees (the timestamp sampler, the image blit / resolve / clear render passes, the
	 * closing fence sync). Metal's per-encoder fault list is indexed by this number, so the X.f
	 * record joins through it — see tests for what that list holds.
	 */
	uint32_t mtlEncoder = UINT32_MAX;
};

/**
 * One Metal event wait carried by a queue MTLCommandBuffer — either a CB-level semaphore wait
 * encoded before any of its work (MVKQueueCommandBufferSubmission::execute) or a mid-CB
 * vkCmdWaitEvents (MVKCmdWaitEvents::encode). This is what separates the two remaining monster
 * hypotheses: a GPU idling because a wait is unsatisfied names its producer here, while a GPU
 * idling with every wait already satisfied puts the stall below Metal.
 */
struct MVKEncoderJournalWait {
	const void* mtlEvent = nullptr;	/**< The MTLEvent waited on — the ring key, and the X.w line's identity. */
	uint64_t value = 0;				/**< The value waited for. */
	uint64_t sigAtEnc = 0;			/**< The event's signaledValue when the wait was journaled — valid iff sharedEvent. >= value decides "already satisfied" without the signal ring. */
	uint64_t encodeMs = 0;			/**< CLOCK_MONOTONIC_RAW ms at which the wait was encoded (the obs file's `t=` clock). */
	uint32_t afterEncoder = 0;		/**< Journaled encoders already recorded: 0 = the command buffer's head. */
	uint32_t blockedMs = 0;			/**< Host-blocking ('M') waits only: how long the submit thread was held. */
	char kind = '?';				/**< As MVKSemaphoreJournalInfo::kind. */
	bool sharedEvent = false;		/**< Whether signaledValue is readable at record time. */
	bool encodesWait = false;		/**< False when the wait resolved without encoding anything. */
};

/** Per-MTLCommandBuffer attribution: the encoders opened into it, and the event waits it carries. */
struct MVKEncoderJournal {
	MVKSmallVector<MVKEncoderJournalEntry, 128> encoders;
	MVKSmallVector<MVKEncoderJournalWait, 4> waits;
	/** Metal encoders opened into this MTLCommandBuffer so far, journaled or not (see MVKEncoderJournalEntry::mtlEncoder). */
	uint32_t mtlEncoderCount = 0;
	/** Non-journaled 1x1 stage-timestamp sampling passes opened into this MTLCommandBuffer. */
	uint32_t stageTimestampDummyPasses = 0;
	/** MoltenVK (MetalFX): bracketed spans around opaque [MTLFXScaler encodeToCommandBuffer:] encoders. */
	struct MVKMetalFXJournalSpan {
		uint32_t spanId;
		uint32_t journalOrdinal;
		uint32_t preSpanBeginMtlEncoder;
	};
	uint32_t nextMetalFXSpanId = 0;
	MVKSmallVector<MVKMetalFXJournalSpan, 4> metalFXSpans;
};

/** Whether the encoder journal + long-CB attribution record are armed (MVK_PRESENT_OBS_FILE set). */
bool mvkEncoderJournalArmed();
/** The obs file path (nullptr when unarmed) — the same file the P/C/D present records go to. */
const char* mvkEncoderJournalObsPath();
/** Threshold in ms above which a completed command buffer's journal is written (MVK_LONG_CB_MS, default 200). */
double mvkLongCommandBufferThresholdMs();

enum MVKEncoderCountKind : uint8_t {
	kMVKEncoderCountOther   = 0,
	kMVKEncoderCountRender  = 1,
	kMVKEncoderCountCompute = 2,
	kMVKEncoderCountBlit    = 3,
	kMVKEncoderCountAccel   = 4,
};

enum MVKCBFaultSummaryFlags : uint8_t {
	kMVKCBSummaryValid     = 1u << 0,
	kMVKCBSummaryPrefilled = 1u << 1,
	kMVKCBSummaryHadOOM    = 1u << 2,
};

enum MVKPeakRPFlags : uint8_t {
	kMVKPeakRPAttachmentless = 1u << 0,
	kMVKPeakRPMultiview      = 1u << 1,
	kMVKPeakRPElidedLayers   = 1u << 2,
	kMVKPeakRPEmptyCollapsed = 1u << 3,
	kMVKPeakRPFailClosedTBDR = 1u << 4,
};

struct MVKCommandBufferFaultSummary {
	uint64_t peakRPTiles32        = 0;
	uint32_t peakRPWidth          = 0;
	uint32_t peakRPHeight         = 0;
	uint32_t peakRPLayers         = 0;
	uint32_t peakRPFBLayers       = 0;
	uint32_t peakRPSamples        = 0;
	uint32_t totalEncoders        = 0;
	uint32_t renderEncoders       = 0;
	uint32_t computeEncoders      = 0;
	uint32_t blitEncoders         = 0;
	uint32_t accelEncoders        = 0;
	uint16_t failedRenderEncoders = 0;
	uint8_t  peakRPFlags          = 0;
	uint8_t  peakRPCommandUse     = 0;
	uint8_t  cbFlags              = 0;
	uint8_t  _pad[3]              = {};

	void noteEncoder(MVKEncoderCountKind kind) {
		totalEncoders++;
		switch (kind) {
			case kMVKEncoderCountRender:  renderEncoders++;  break;
			case kMVKEncoderCountCompute: computeEncoders++; break;
			case kMVKEncoderCountBlit:    blitEncoders++;    break;
			case kMVKEncoderCountAccel:   accelEncoders++;   break;
			default: break;
		}
	}
};
static_assert(sizeof(MVKCommandBufferFaultSummary) == 56, "keep CB fault summary compact");
static_assert(std::is_trivially_copyable<MVKCommandBufferFaultSummary>::value, "POD value capture");
static_assert(std::is_trivially_destructible<MVKCommandBufferFaultSummary>::value, "no destructor in ObjC block");

static inline bool mvkMTLRenderPassHasAttachments(MTLRenderPassDescriptor* mtlRPDesc, uint32_t colorAttCnt) {
	const uint32_t caCnt = std::min(colorAttCnt, 8u);
	for (uint32_t i = 0; i < caCnt; i++) {
		MTLRenderPassColorAttachmentDescriptor* ca = mtlRPDesc.colorAttachments[i];
		if (ca.texture || ca.resolveTexture) { return true; }
	}
	if (mtlRPDesc.depthAttachment.texture || mtlRPDesc.depthAttachment.resolveTexture) { return true; }
	if (mtlRPDesc.stencilAttachment.texture || mtlRPDesc.stencilAttachment.resolveTexture) { return true; }
	return false;
}

/** One deferred MTLCommandBuffer debug group push/pop recorded while inside a coalesced render pass gap. */
struct MVKDeferredCmdBufDebugOp {
	NSString* name = nil; // retained while queued under -fno-objc-arc; nil for pop
	bool isPush = false;
};

/** Per-submission transient state for sequential dynamic rendering pass coalescing (0 bytes on MVKCommandEncoder). */
struct MVKRenderPassCoalesceState {
	MVKCommand* coalescedEndCmd = nullptr;
	size_t prevConsumedTimestampCount = 0;
	bool anyHoistCandidate = false;
	bool disableEndTimestampLookAhead = false;
	MVKSmallVector<MVKDeferredCmdBufDebugOp, 8> deferredDebugOps;

	void clear(bool releaseNames = true) {
		coalescedEndCmd = nullptr;
		prevConsumedTimestampCount = 0;
		anyHoistCandidate = false;
		disableEndTimestampLookAhead = false;
		if (__builtin_expect(!deferredDebugOps.empty(), 0)) {
			if (releaseNames) {
				for (auto& op : deferredDebugOps) { [op.name release]; }
			}
			deferredDebugOps.clear();
		}
	}
};

/** Context for tracking information across multiple encodings. */
typedef struct MVKCommandEncodingContext {
	uint32_t firstVisibilityResultOffsetInRenderPass = 0;
	MVKVisibilityBuffer visibilityResultBuffer;
	BarrierFenceSlots fenceSlots;

	void syncFences(MVKDevice *device, id<MTLCommandBuffer> mtlCommandBuffer);
	MVKRenderPass* getRenderPass() { return _renderPass; }
	MVKFramebuffer* getFramebuffer() { return _framebuffer; }
	void setRenderingContext(MVKRenderPass* renderPass, MVKFramebuffer* framebuffer);
	VkRenderingFlags getRenderingFlags() { return _renderPass ? _renderPass->getRenderingFlags() : 0; }
	~MVKCommandEncodingContext();

private:
	MVKRenderPass* _renderPass = nullptr;
	MVKFramebuffer* _framebuffer = nullptr;
} MVKCommandEncodingContext;


#pragma mark -
#pragma mark MVKCurrentSubpassInfo

/** Tracks current render subpass information. */
typedef struct MVKCurrentSubpassInfo {
	MVKRenderPass* renderpass = nullptr;
	uint32_t subpassIndex = 0;
	uint32_t subpassViewMask = 0;

	void beginRenderpass(MVKRenderPass* rp);
	void nextSubpass();
	void beginRendering(uint32_t viewMask);

private:
	void updateViewMask();
} MVKCurrentSubpassInfo;


#pragma mark -
#pragma mark MVKCommandBuffer

/** Represents a Vulkan command pool. */
class MVKCommandBuffer : public MVKDispatchableVulkanAPIObject,
						 public MVKDeviceTrackingMixin,
						 public MVKLinkableMixin<MVKCommandBuffer> {
public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_COMMAND_BUFFER; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_COMMAND_BUFFER_EXT; }

	/** Returns a pointer to the Vulkan instance. */
	MVKInstance* getInstance() override { return _device->getInstance(); }

	/** Prepares this instance to receive commands. */
	VkResult begin(const VkCommandBufferBeginInfo* pBeginInfo);

	/** Resets this instance to allow it to receive new commands. */
	VkResult reset(VkCommandBufferResetFlags flags);

	/** Closes this buffer from receiving commands and prepares for submission to a queue. */
	VkResult end();

	/** Adds the specified execution command at the end of this command buffer. */
	void addCommand(MVKCommand* command);

	/** Returns the number of commands currently in this command buffer. */
	uint32_t getCommandCount() { return _commandCount; }

	/** Returns the command pool backing this command buffer. */
	MVKCommandPool* getCommandPool() { return _commandPool; }

	/** Submit the commands in this buffer as part of the queue submission. */
	void submit(MVKQueueCommandBufferSubmission* cmdBuffSubmit, MVKCommandEncodingContext* pEncodingContext);

	/**
	 * Prepares this command buffer for a NEW submission cycle.
	 *
	 * ⚠ MUST be called BEFORE the submission samples getConfigurationResult(). Its only callers are
	 * MVKQueueFullCommandBufferSubmission's two constructors, which is where that sample happens;
	 * calling it any later (submit(), for one) is measurably too late. See the definition.
	 */
	void prepareForSubmissionCycle();

    /** Returns whether this command buffer can be submitted to a queue more than once. */
    bool getIsReusable() { return _isReusable; }

	/**
	 * If this is a secondary command buffer, returns the number of views inherited
	 * from the primary command buffer. If this is a primary command buffer, returns 1.
	 */
	uint32_t getViewCount() const;

	/** Updated as renderpass commands are added. */
	MVKCurrentSubpassInfo _currentSubpassInfo;

    /**
     * Metal requires that a visibility buffer is established when a render pass is created, 
     * but Vulkan permits it to be set during a render pass. When the first occlusion query
     * command is added, it sets this value so that it can be applied when the first renderpass
     * is begun.
     */
    bool _needsVisibilityResultMTLBuffer;

	/** Called when a MVKCmdExecuteCommands is added to this command buffer. */
	void recordExecuteCommands(MVKArrayRef<MVKCommandBuffer*const> secondaryCommandBuffers);

	/** Called when a timestamp command is added. */
	void recordTimestampCommand();

	MVKCommand* getHeadCommand() const { return _head; }
	inline MVKCmdBeginRenderingBase* getActiveDynamicRenderingCmd() const { return _activeDynamicRenderingCmd; }
	bool mayBindObjectMeshPipeline() const { return _hasObjectMeshPipelineBind; }
	bool hasSecondaryInheritanceRenderingRemap() const {
		return _hasSecondaryInheritanceColorAttachmentLocations ||
			   _hasSecondaryInheritanceColorAttachmentInputIndices ||
			   _hasSecondaryInheritanceDepthAttachmentInputIndex ||
			   _hasSecondaryInheritanceStencilAttachmentInputIndex;
	}


#pragma mark Tessellation constituent command management

	/** Update the last recorded pipeline with tessellation shaders */
	void recordBindPipeline(MVKCmdBindPipeline* mvkBindPipeline);

	/** The most recent recorded tessellation pipeline */
	MVKCmdBindPipeline* _lastTessellationPipeline;


#pragma mark Construction

	MVKCommandBuffer(MVKDevice* device) : MVKDeviceTrackingMixin(device) {}

	~MVKCommandBuffer() override;

    /**
     * Returns a reference to this object suitable for use as a Vulkan API handle.
     * This is the compliment of the getMVKCommandBuffer() method.
     */
	VkCommandBuffer getVkCommandBuffer() { return (VkCommandBuffer)getVkHandle(); }

    /**
     * Retrieves the MVKCommandBuffer instance referenced by the VkCommandBuffer handle.
     * This is the compliment of the getVkCommandBuffer() method.
     */
    static MVKCommandBuffer* getMVKCommandBuffer(VkCommandBuffer vkCommandBuffer) {
        return (MVKCommandBuffer*)getDispatchableObject(vkCommandBuffer);
    }

protected:
	friend class MVKCommandEncoder;
	friend class MVKCommandPool;

	void propagateDebugName() override {}
	void init(const VkCommandBufferAllocateInfo* pAllocateInfo);
	bool canExecute();
	void clearPrefilledMTLCommandBuffer();
    void releaseCommands(MVKCommand* command);
	void releaseRecordedCommands();
	void flushImmediateCmdEncoder();
	void checkDeferredEncoding();
	void beginSecondaryEncoding(MVKCommandEncoder* cmdEncoder);

	MVKCommand* _head = nullptr;
	MVKCommand* _tail = nullptr;
	MVKCommand* _activeSubpassCmd = nullptr;
	MVKCmdBeginRenderingBase* _activeDynamicRenderingCmd = nullptr;
	uint32_t _activeDynamicRenderingStartCmdCount = 0;
	MVKCmdBeginRenderingBase* _lastEndedDynamicRenderingCmd = nullptr;
	uint32_t _lastEndedDynamicRenderingEndCmdCount = 0;
	MVKSmallVector<VkFormat, kMVKDefaultAttachmentCount> _secondaryInheritanceColorAttachmentFormats;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _secondaryInheritanceColorAttachmentLocations;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _secondaryInheritanceColorAttachmentInputIndices;
	MVKCommandPool* _commandPool;
	VkCommandBufferInheritanceInfo _secondaryInheritanceInfo;
	VkCommandBufferInheritanceRenderingInfo _secondaryInheritanceRenderingInfo;
	VkRenderingAttachmentLocationInfo _secondaryInheritanceRenderingAttachmentLocationInfo;
	VkRenderingInputAttachmentIndexInfo _secondaryInheritanceRenderingInputAttachmentIndexInfo;
	id<MTLCommandBuffer> _prefilledMTLCmdBuffer = nil;
    MVKCommandEncodingContext* _immediateCmdEncodingContext = nullptr;
    MVKCommandEncoder* _immediateCmdEncoder = nullptr;
	MVKCommandBufferFaultSummary _prefillFaultSummary;
	uint32_t _prefillAsyncCompletions = 0;
	uint32_t _commandCount;
	uint32_t _secondaryInheritanceDepthAttachmentInputIndex;
	uint32_t _secondaryInheritanceStencilAttachmentInputIndex;
	std::atomic_flag _isExecutingNonConcurrently;
	bool _isSecondary;
	bool _doesContinueRenderPass;
	bool _canAcceptCommands;
	bool _isReusable;
	bool _supportsConcurrentExecution;
	bool _wasExecuted;
	bool _hasStageCounterTimestampCommand;
	bool _hasSecondaryInheritanceInfo;
	bool _hasSecondaryInheritanceRenderingInfo;
	bool _hasSecondaryInheritanceColorAttachmentLocations;
	bool _hasSecondaryInheritanceColorAttachmentInputIndices;
	bool _hasSecondaryInheritanceDepthAttachmentInputIndex;
	bool _hasSecondaryInheritanceStencilAttachmentInputIndex;
	bool _hasHoistCandidate = false;
	bool _hasObjectMeshPipelineBind = false;
	bool _hasHoistStopper = false;
	bool _hasGSPipelineBind = false;
};


#pragma mark -
#pragma mark MVKCommandEncoder

/*** Holds a collection of active queries for each query pool. */
typedef std::unordered_map<MVKQueryPool*, MVKSmallVector<uint32_t, kMVKDefaultQueryCount>> MVKActivatedQueries;
static constexpr uint32_t kMVKICBMinDrawCount = 64;

/** 
 * MVKCommandEncoder uses a visitor design pattern iterate the commands in a MVKCommandBuffer, 
 * tracking and caching dynamic encoding state, and encoding the commands onto Metal MTLCommandBuffers.
 *
 * Much of the dynamic cached encoding state has public access and is accessed directly
 * from the commands in the command buffer.
 */
class MVKCommandEncoder : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _cmdBuffer->getVulkanAPIObject(); };

	/** Encode commands from the command buffer onto the Metal command buffer. */
	void encode(id<MTLCommandBuffer> mtlCmdBuff, MVKCommandEncodingContext* pEncodingContext);
    
    void beginEncoding(id<MTLCommandBuffer> mtlCmdBuff, MVKCommandEncodingContext* pEncodingContext);
    void encodeCommands(MVKCommand* command);
    void endEncoding();

	/** Encode commands from the specified secondary command buffer onto the Metal command buffer. */
	void encodeSecondary(MVKCommandBuffer* secondaryCmdBuffer);

	/** Begins a render pass and establishes initial draw state. */
	void beginRenderpass(MVKCommand* passCmd,
						 VkSubpassContents subpassContents,
						 MVKRenderPass* renderPass,
						 MVKFramebuffer* framebuffer,
						 const VkRect2D& renderArea,
						 MVKArrayRef<VkClearValue> clearValues,
						 MVKArrayRef<MVKImageView*> attachments,
						 MVKCommandUse cmdUse);

	/** Begins the next render subpass. */
	void beginNextSubpass(MVKCommand* subpassCmd, VkSubpassContents renderpassContents);

	/** Begins dynamic rendering. */
	void beginRendering(MVKCommand* rendCmd, const VkRenderingInfo* pRenderingInfo);

	/** Returns whether dynamic rendering is active. */
	bool isDynamicRendering();

	struct MVKAttachmentlessPassDrawInfo {
		bool hasDraws;
		bool mayWriteLayer;
	};

	/** Begins a Metal render pass for the current render subpass. */
	void beginMetalRenderPass(MVKCommandUse cmdUse);

	/** 
	 * If a Metal render pass has started, and it needs to be restarted,
	 * then end the existing Metal render pass, and start a new one.
	 */
	void restartMetalRenderPassIfNeeded();

	/** If a render encoder is active, encodes store actions for all attachments to it. */
	void encodeStoreActions(bool storeOverride = false);

	/** Returns whether or not we are presently in a render pass. */
	bool isInRenderPass() { return _pEncodingContext->getRenderPass() != nullptr; }

	/**
	 * set by noteEncodingOutOfMemory when a temporary-buffer allocation is refused INSIDE a
	 * render pass; cleared by encodeCommandsImpl() when that pass ends. While set, every command in
	 * the pass except the structural ones is skipped rather than encoded against a shared region.
	 */
	bool _oomSkipRestOfPass = false;
	bool _renderPassFailed = false;
	bool shouldSkipOOMPass() const { return _oomSkipRestOfPass && !false; }
	bool shouldSkipOOMOrFailedRenderPass() const { return shouldSkipOOMPass() || _renderPassFailed; }
	size_t getConsumedLookAheadTimestampCount() const { return _consumedLookAheadTimestamps.size(); }
	void rollbackConsumedLookAheadTimestamps(size_t prevCount) {
		if (prevCount < _consumedLookAheadTimestamps.size()) { _consumedLookAheadTimestamps.resize(prevCount); }
	}

	/** Returns the render subpass that is currently active. */
	MVKRenderSubpass* getSubpass();

	/** Returns the sample count of the current render subpass. */
	VkSampleCountFlagBits getSampleCount() { return getSubpass()->getSampleCount(); }

	/** The extent of current framebuffer.*/
	VkExtent2D getFramebufferExtent();

	/** The layer count of current framebuffer.*/
	uint32_t getFramebufferLayerCount();

	/** Returns the index of the currently active multiview subpass, or zero if the current render pass is not multiview. */
	uint32_t getMultiviewPassIndex() { return _multiviewPassIndex; }

	/** Begins a Metal compute encoding. */
	void beginMetalComputeEncoding(MVKCommandUse cmdUse);

    /** Binds a pipeline to a bind point. */
    void bindPipeline(VkPipelineBindPoint pipelineBindPoint, MVKPipeline* pipeline);

	/** Encodes an operation to signal an event to a status. */
	void signalEvent(MVKEvent* mvkEvent, bool status);

	/** Clips the rect to ensure it fits inside the render area.  */
	VkRect2D clipToRenderArea(VkRect2D rect);

	/** Clips the scissor to ensure it fits inside the render area.  */
	MTLScissorRect clipToRenderArea(MTLScissorRect scissor);

	/** Returns the active render area and entire-attachment flag for subpass resolve helpers. */
	VkRect2D getRenderArea() const { return _renderArea; }
	bool isRenderingEntireAttachment() const { return _isRenderingEntireAttachment; }
	void markDeferredSubpassResolve() { _hasDeferredSubpassResolve = true; }
	void markDeferredUntrackedDSResolve() { _hasDeferredUntrackedDSResolve = true; }
	void clearDeferredUntrackedDSResolve() { _hasDeferredUntrackedDSResolve = false; }
	bool hasDeferredUntrackedDSResolve() const { return _hasDeferredUntrackedDSResolve; }

	static constexpr uint32_t kMVKMaxColorAttachmentMaskBits = 8u;
	static constexpr uint32_t kMVKDepthAttachmentMaskBit     = 8u;
	static constexpr uint32_t kMVKStencilAttachmentMaskBit   = 9u;

	bool isBoundRenderPassAttachmentMemoryless(uint32_t bit) const {
		return (_boundRenderPassMemorylessAttachmentMask & (uint16_t(1u) << bit)) != 0;
	}
	bool isBoundRenderPassAttachmentResolvable(uint32_t bit) const {
		return (_boundRenderPassResolveAttachmentMask & (uint16_t(1u) << bit)) != 0;
	}
	void clearBoundRenderPassAttachmentMasks() {
		_boundRenderPassMemorylessAttachmentMask = 0;
		_boundRenderPassResolveAttachmentMask = 0;
	}
	bool hasPlannedHoistedICB(const MVKCommand* cmd) const {
		for (const MVKHoistedCountDraw& h : _hoistedCountDraws) {
			if (h.cmd == cmd && h.viaICB) { return true; }
		}
		return false;
	}

	/** Updates the color attachment locations. */
	void updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs);

	/** Updates the list of input attachments. */
	void updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
									  const uint32_t* pDepthInputAttachmentIndex,
									  const uint32_t* pStencilInputAttachmentIndex);

	/** Called by each graphics draw command to establish any outstanding state just prior to performing the draw. */
	void finalizeDrawState(MVKGraphicsStage stage);

    /** Called by each compute dispatch command to establish any outstanding state just prior to performing the dispatch. */
    void finalizeDispatchState();

	/** Ends the current renderpass. */
	void endRenderpass();

	/** Ends the current dymamic rendering. */
	void endRendering();

	/** 
	 * Ends all encoding operations on the current Metal command encoder.
	 *
	 * This must be called once all encoding is complete, and prior 
	 * to each switch between render, compute, and BLIT encoding.
	 */
	void endCurrentMetalEncoding();

	/** Ends encoding operations on the current Metal command encoder if it is a rendering encoder. */
	void endMetalRenderEncoding();

	/** 
	 * Returns the current Metal compute encoder for the specified use,
	 * which determines the label assigned to the returned encoder.
	 *
	 * If the current encoder is a compute encoder, the compute state being tracked can
	 * optionally be marked dirty. Otherwise, if the current encoder is not a compute
	 * encoder, this function ends the current encoder before beginning compute encoding.
	 */
	id<MTLComputeCommandEncoder> getMTLComputeEncoder(MVKCommandUse cmdUse);

	/** Clears the cached acceleration-structure convert fence pointer so the next conversion gets a fresh fence. */
	void resetAccelConvertMTLFence() { _accelConvertMTLFence = nil; }

	/** Clears the cached acceleration-structure serialize fence pointer so the next serialization gets a fresh fence. */
	void resetAccelSerializeMTLFence() { _accelSerializeMTLFence = nil; }

	/**
	 * Returns the current Metal BLIT encoder for the specified use,
     * which determines the label assigned to the returned encoder.
	 *
	 * If the current encoder is not a BLIT encoder, this function ends 
     * the current encoder before beginning BLIT encoding.
	 */
	id<MTLBlitCommandEncoder> getMTLBlitEncoder(MVKCommandUse cmdUse);

	/**
	 * Returns the current Metal encoder, which may be any of the Metal render,
	 * compute, or Blit encoders, or nil if no encoding is currently occurring.
	 */
	id<MTLCommandEncoder> getMTLEncoder();

	/** Returns the command encoder state. */
	MVKCommandEncoderState& getState() { return _state; }

	/** Returns the Vulkan graphics encoder state. */
	const MVKVulkanGraphicsCommandEncoderState& getVkGraphics() const { return _state.vkGraphics(); }

	/** Returns the Metal graphics encoder state. */
	MVKMetalGraphicsCommandEncoderState& getMtlGraphics() { return _state.mtlGraphics(); }

	/** Returns the Vulkan compute encoder state. */
	const MVKVulkanComputeCommandEncoderState& getVkCompute() const { return _state.vkCompute(); }

	/** Returns the Metal compute encoder state. */
	MVKMetalComputeCommandEncoderState& getMtlCompute() { return _state.mtlCompute(); }

	/** Prepares state for a rasterization pipeline draw. */
	void prepareDraw() { _state.prepareDraw(_mtlRenderEncoder, *this); }

	/** Prepares the Metal compute pipeline state to dispatch the given stage of the Vulkan render pipeline. */
	void prepareRenderDispatch(MVKGraphicsStage stage) { _state.prepareRenderDispatch(_mtlComputeEncoder, *this, stage); }

	/** Prepares the Metal compute pipeline state to dispatch the given stage of the Vulkan render pipeline. */
	void prepareComputeDispatch() { _state.prepareComputeDispatch(_mtlComputeEncoder, *this); }

	/** Returns the graphics pipeline. */
	MVKGraphicsPipeline* getGraphicsPipeline() { return getVkGraphics()._pipeline; }

	/** Returns the compute pipeline. */
	MVKComputePipeline* getComputePipeline() { return getVkCompute()._pipeline; }

    /**
	 * Copy bytes into the Metal encoder at a Metal vertex buffer index, and optionally indicate
	 * that this binding might override a desriptor binding. If so, the descriptor binding will
	 * be marked dirty so that it will rebind before the next usage.
	 */
	void setVertexBytes(id<MTLRenderCommandEncoder> mtlEncoder, const void* bytes,
	                    NSUInteger length, uint32_t mtlBuffIndex);

	/**
	 * Copy bytes into the Metal encoder at a Metal fragment buffer index, and optionally indicate
	 * that this binding might override a desriptor binding. If so, the descriptor binding will
	 * be marked dirty so that it will rebind before the next usage.
	 */
	void setFragmentBytes(id<MTLRenderCommandEncoder> mtlEncoder, const void* bytes,
	                      NSUInteger length, uint32_t mtlBuffIndex);

	/**
	 * Copy bytes into the Metal encoder at a Metal compute buffer index, and optionally indicate
	 * that this binding might override a desriptor binding. If so, the descriptor binding will
	 * be marked dirty so that it will rebind before the next usage.
	 */
	void setComputeBytes(id<MTLComputeCommandEncoder> mtlEncoder, const void* bytes,
	                     NSUInteger length, uint32_t mtlBuffIndex);

    /** Get a temporary MTLBuffer that will be returned to a pool after the command buffer is finished. */
    const MVKMTLBufferAllocation* getTempMTLBuffer(NSUInteger length, bool isPrivate = false, bool isDedicated = false);

	/**
	 * writes the temp-allocation size census block (MVK_TEMPALLOC_OBS_FILE) and does NOT
	 * reset the counters — they are process-global and CUMULATIVE, so the LAST block written by
	 * a pid is that pid's whole-run answer and every earlier block is a prefix of it.
	 *
	 * A member rather than a free function only so it can reach getMetalFeatures() for the
	 * effective region, which is max(kMVKEmergencyRegionLength, mtlBufferAlignment) and NOT the
	 * bare constant. No-op unless the env var names a log file.
	 */
	void flushTempAllocObservations();
	bool hasSparseAliasedAttachment(bool conservative);

	/** Copy the bytes to a temporary MTLBuffer that will be returned to a pool after the command buffer is finished. */
	const MVKMTLBufferAllocation* copyToTempMTLBufferAllocation(const void* bytes, NSUInteger length, bool isDedicated = false);

    /** Returns the command encoding pool. */
    MVKCommandEncodingPool* getCommandEncodingPool();

	#pragma mark Barriers

	/** Encode waits in the current command encoder for the stage that corresponds to given use. */
	void encodeBarrierWaits(MVKCommandUse use);

	/** Update fences for the currently executing pipeline stage. */
	void encodeBarrierUpdates();

	/** Insert a new execution barrier */
	void setBarrier(uint64_t sourceStageMask, uint64_t destStageMask);
	static constexpr uint8_t kMVKPendingBarrierDstMask = static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u);

	uint8_t pendingBarrierDstByte(int s) const {
		return static_cast<uint8_t>((_pendingBarrierDstBySrcPacked >> (s * 8)) & 0xFFu);
	}
	bool hasPendingBarriers() const {
		return _pendingBarrierDstBySrcPacked != 0ull;
	}
	bool flushPendingBarriers() {
		uint64_t packed = _pendingBarrierDstBySrcPacked;
		if (__builtin_expect(packed == 0ull, 1)) { return false; }
		_pendingBarrierDstBySrcPacked = 0ull;
		for (int s = 0; packed && s < kMVKBarrierStageCount; ++s, packed >>= 8) {
			const uint8_t entry = static_cast<uint8_t>(packed & 0xFFu);
			if (entry != 0u) {
				setBarrier(1ull << s, static_cast<uint64_t>(entry & kMVKPendingBarrierDstMask));
			}
		}
		return true;
	}

	/** Encoder-cached reusable scratch slots for indirect and multi-TG scan GS draws (with optional OOM step-down). */
	enum MVKGSIndirectScratchSlot : uint32_t {
		kMVKGSIndirectScratchVtxOut    = 0,
		kMVKGSIndirectScratchList      = 1,
		kMVKGSIndirectScratchIdxCopy   = 2,
		kMVKGSIndirectScratchValid     = 3,
		kMVKGSIndirectScratchPrimSrc   = 4,
		kMVKGSIndirectScratchExclMeta  = 5,
		kMVKGSIndirectScratchLocalWin  = 6,
		kMVKGSIndirectScratchBlockSums = 7,
		kMVKGSIndirectScratchBlockWins = 8,
		kMVKGSIndirectScratchSlotCount = 9,
	};

	/** Encode waits for a specific stage in given encoder. */
	void barrierWait(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages beforeStages);
	void barrierWait(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder);
	void barrierWait(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder);

	/** Encode update for a specific stage in given encoder. */
	void barrierUpdate(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages afterStages);
	void barrierUpdate(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder);
	void barrierUpdate(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder);

#pragma mark Indirect-count draw prep hoist

	/**
	 * One vkCmdDraw[Indexed]IndirectCount whose GPU-side prep (blit ICB reset + clamp / ICB-build
	 * dispatch) was encoded at the START of its render subpass by mvkPlanIndirectCountPrep
	 * (MVKCmdDraw.mm), so the draw itself no longer leaves and restarts the Metal render pass.
	 * The predicted encoder state the prep was baked against is kept so the draw can VERIFY it at
	 * its own encode position and take the per-draw path on any mismatch — a misprediction costs
	 * one restart (today's cost), never correctness. Resources follow the getTempMTLBuffer /
	 * getTempPlainDrawsICB lifecycle (returned when this Metal command buffer completes).
	 */
	struct MVKHoistedCountDraw {
		MVKCommand* cmd = nullptr;					/**< The count-draw command this prep belongs to. */
		MVKGraphicsPipeline* pipeline = nullptr;
		MVKIndexMTLBufferBinding indexBuffer = {};	/**< mtlBuffer nil for a non-indexed draw. */
		id<MTLIndirectCommandBuffer> icb = nil;		/**< Chunk 0 ICB. */
		id<MTLIndirectCommandBuffer> icb1 = nil;	/**< Chunk 1 ICB (inline: zero heap alloc for K <= 2). */
		const MVKMTLBufferAllocation* rangeBuff = nullptr;
		union {
			const MVKMTLBufferAllocation* tempBuff = nullptr;	/**< Clamp class temp buffer. */
			uint32_t overflowOffset;							/**< ICB class K > 2: start index in *_hoistedOverflowICBs for chunks 2..K-1. */
		};
		uint32_t maxDrawCount = 0;
		uint8_t argWords = 0;						/**< Input argument words per draw (3=mesh, 4=plain, 5=indexed). */
		uint8_t outWords = 0;						/**< Clamped temp output words per draw (12=dual-grid mesh, else argWords). */
		bool isDualMeshGrid = false;				/**< true: tempBuff holds 48 B {fastNativeGrid, slabObjectGrid, clampedFullGrid}. */
		bool trackHoist = true;						/**< true: count in HSTAT draws/execClamp/mispred/legacy (hasCount || in ICB range). */
		uint8_t chunkCount = 0;
		uint8_t primType = 0;						/**< MTLPrimitiveType baked into the commands. */
		bool viaICB = false;						/**< true: ICB build hoisted; false: clamp hoisted. */
		bool consumed = false;						/**< The draw took (or rejected) it — never handed out twice. */
		bool isMesh = false;						/**< true: vkCmdDrawMeshTasksIndirectCountEXT. */
		bool hasCountBuffer = false;				/**< true: GPU count buffer bound. */
		uint16_t rangeSlotBase = 0;				/**< Starting slot index inside shared per-pass rangeBuff. */
	};

	/** Discards any planned prep (subpass begin, pass end, encode-session begin). */
	void resetHoistedCountDraws() {
		_hoistedCountDraws.clear();
		_hoistedCountDrawCursor = 0;
		if (_hoistedOverflowICBs) { _hoistedOverflowICBs->clear(); }
	}

	/** : one pre-raster hoisted GS draw (Feeder VS + Gather computed before render pass). */
	struct MVKHoistedGSDraw {
		const MVKCommand* cmd = nullptr;
		MVKGraphicsPipeline* pipeline = nullptr;
		const MVKMTLBufferAllocation* meshInputBuff = nullptr;
		MVKIndexMTLBufferBinding indexBuffer = {};
		uint32_t gsPrimCount = 0;
		uint32_t gsMeshRowVerts = 0;
		uint32_t vertexBuffersGeneration = 0;
		VkPrimitiveTopology vkTopology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
		MVKSamplerLoweringSlot loweringSlot = MVKSamplerLoweringSlot::Primary;
		bool indexed = false;
		bool provokingVertexMode = false;
		bool primitiveRestart = false;
		bool consumed = false;
	};

	/** Secondary-CB execution lookahead context (0 B inline bloat via DeferredEncodeState + padding). */
	MVKCommand* getOuterPrimaryEncodeCmd() const { return _pDeferredEncodeState ? _pDeferredEncodeState->outerPrimaryEncodeCmd : nullptr; }

#pragma mark Queries

    /** Begins an occlusion query. */
    void beginOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query, VkQueryControlFlags flags);

    /** Ends the current occlusion query. */
    void endOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query);

    /** Marks a timestamp for the specified query. */
    void markTimestamp(MVKTimestampQueryPool* pQueryPool, uint32_t query);

    /** Records whether the active Metal render encoder actually executed vertex or object/mesh draws. */
    void noteRenderVertexWork() { _mtlRenderEncoderHasVertexWork = true; }
    void noteRenderObjectMeshWork() { _mtlRenderEncoderHasObjectMeshWork = true; }

    /** Flushes any pending stage-timestamp samples whose start could not attach to a following Metal pass. */
    void flushPendingStageTimestamps();
    void endRawRenderPassBarriers(id<MTLRenderCommandEncoder> mtlRendEnc, MTLRenderPassDescriptor* mtlRPDesc = nil, MVKBarrierStage stage = kMVKBarrierStageCopy);

    /** Reset a range of queries. */
    void resetQueries(MVKQueryPool* pQueryPool, uint32_t firstQuery, uint32_t queryCount);

	/**
	 * Defers a vkCmdCopyQueryPoolResults() destination write to Metal command buffer
	 * completion, for query data that does not exist any earlier. See PendingQueryHostCopy.
	 */
	void addPendingQueryHostCopy(MVKQueryPool* queryPool,
								 uint32_t firstQuery,
								 uint32_t queryCount,
								 id<MTLBuffer> destMTLBuffer,
								 NSUInteger destOffset,
								 VkDeviceSize stride,
								 VkQueryResultFlags flags);

	/**
	 * Transfers a +1 retained IOSurface-backed MTLTexture to this encoder's unretained
	 * Metal command buffer so it remains alive until GPU completion (when retainedReferences
	 * is false) before the caller-side descriptor or image releases it.
	 */
	void transferRetainedIOSurfaceTexture(id<MTLTexture> retainedTex);
	inline void flushRetainedIOSurfaceTextures();
	enum MVKStageCountersSignaler {
		kMVKStageCountersSignalerNone,
		kMVKStageCountersSignalerRenderOrCompute,
		kMVKStageCountersSignalerBlit
	} _stageCountersSignaler = kMVKStageCountersSignalerNone;

#pragma mark Dynamic encoding state accessed directly

	/** Context for tracking information across multiple encodings. */
	MVKCommandEncodingContext* _pEncodingContext;

	/** Owning queue submission when encoding for queue submit (nullptr during prefill). */
	MVKQueueCommandBufferSubmission* _cmdSubmission = nullptr;

	/** MoltenVK : per-bind-point (Graphics/Compute/RT), XFB/IB, and VB masks of currently bound SPARSE_ALIASED resources (occupies 8 B slot formerly held by _hasPriorMTLCommandBufferWork + padding). */
	uint8_t _boundDescSetSparseAliasMask[3] = {};
	uint8_t _boundXfbAndIBSparseAliasMask = 0;
	uint32_t _boundVBSparseAliasMask = 0;

	/** The command buffer whose commands are being encoded. */
	MVKCommandBuffer* _cmdBuffer;

	/** The current Metal command buffer. */
	id<MTLCommandBuffer> _mtlCmdBuffer;

	/** The current Metal render encoder. */
	id<MTLRenderCommandEncoder> _mtlRenderEncoder;

	/** Tracks the state of command encoding. */
	MVKCommandEncoderState _state;

	/** Tracks the occlusion query state of the encoder. */
	MVKOcclusionQueryCommandEncoderState _occlusionQueryState;

    /** The size of the threadgroup for the compute shader. */
    MTLSize _mtlThreadgroupSize;

	/** Indicates whether the current render subpass is able to render to an array (layered) framebuffer. */
	bool _canUseLayeredRendering;

	/** Indicates whether the current draw is an indexed draw. */
	bool _isIndexedDraw;

#pragma mark Construction

	MVKCommandEncoder(MVKCommandBuffer* cmdBuffer,
					  MVKPrefillMetalCommandBuffersStyle prefillStyle = MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_NO_PREFILL);

	~MVKCommandEncoder() override;

	// Full-state-reissue chaos knob (MVK_FORCE_FULL_STATE_REISSUE): finalize calls since
	// the last forced reissue. See the knob comment above finalizeDrawState in the .mm.
	uint32_t _forceReissueTick = 0;

	// Argument-observation instrument state: one shared snapshot buffer per observed draw
	// (word 0 = count, then the argument-buffer prefix). Same ownership pattern.
	struct MVKArgObsSlot {
		id<MTLBuffer> buf;			// retained; the completed handler releases
		uint32_t maxDrawCount;
		uint32_t stride;
		uint32_t argWords;
		uint32_t copiedBlocks;
		bool viaICB;
		// MVK_ARG_CMP three-point compare: CPU folds of the same lanes at Encode
		// time (E) and at command-buffer-Scheduled time (S, Metal's last CPU-side
		// moment before execution) against the GPU fold at execute (G). S==G means
		// the consumed content already existed before execution began (a wrong
		// value was WRITTEN wrong); S!=G means the content mutated under an
		// in-flight command buffer (aliasing/lifetime on the serving memory).
		// srcBuf/countBuf are retained while the compare OR the late arm is armed.
		id<MTLBuffer> srcBuf;
		VkDeviceSize srcOfst;
		id<MTLBuffer> countBuf;
		VkDeviceSize countOfst;
		// GPU addresses of the count word and the argument base, captured at ENCODE time
		// (when the buffers are provably alive — srcBuf/countBuf above are only retained
		// when the compare or late arm is on) and logged on the argaddr= line. These are
		// the arenas' only durable identity: every one is MTLStorageModePrivate, so they
		// cannot be named any other way, and producer attribution needs to point a
		// dispatch-side probe at the exact word.
		uint64_t srcAddr;
		uint64_t countAddr;
		uint32_t encCount;
		uint32_t schedCount;
		uint32_t encFold[8];
		uint32_t schedFold[8];
		uint8_t peek;				// bit0: E was CPU-readable, bit1: S was
		// MVK_ARG_OBS_LATE late re-read arm. The draw-time bank samples inside the
		// consumer's own encoder, so it cannot tell "never written" from "not landed yet".
		// TWO further banks, because one cannot be both sound and provably late:
		//
		// lateBuf — re-read at the first Metal encoder boundary after the observed draw,
		//            from a fresh encoder that waits on every barrier stage's current
		//            fence. Strictly after the producer (which precedes the consumer) and
		//            before anything the app encodes afterwards, so nothing later can be
		//            folded in. THIS IS THE BANK THE VERDICT IS READ FROM.
		// endBuf  — re-read again at the end of the encode session. Its only job is to
		//            catch contamination: if it differs from lateBuf, something later in
		//            the same command buffer wrote the arena, and any "the record IS there
		//            late" reading taken from an end-of-buffer sample would have been an
		//            artifact of that write rather than of a visibility race.
		//
		// Sampling only at end-of-session — the obvious design — is unsound for exactly
		// that reason, and would also not be "the end of the command buffer" at all:
		// MVKQueueFullCommandBufferSubmission encodes every VkCommandBuffer of a submit
		// into ONE MTLCommandBuffer, so a later VkCommandBuffer's producers follow it.
		id<MTLBuffer> lateBuf;		// nil unless armed; retained, the handler releases
		id<MTLBuffer> endBuf;		// nil unless armed; retained, the handler releases
		uint32_t copyWords;			// words the raw copy covers, = (blocks-1)*stride/4 + argWords
		bool lateDone;				// the lateBuf dispatch was encoded
		bool endDone;				// the endBuf dispatch was encoded
	};
	std::vector<MVKArgObsSlot>* _argObs = nullptr;

protected:
    void addActivatedQueries(MVKQueryPool* pQueryPool, uint32_t query, uint32_t queryCount);
    void finishQueries();
	inline void flushPendingQueryHostCopies();
	void setSubpass(MVKCommand* passCmd, VkSubpassContents subpassContents, uint32_t subpassIndex, MVKCommandUse cmdUse);
	void clearRenderArea(MVKCommandUse cmdUse);
	bool hasMoreMultiviewPasses();
	void beginNextMultiviewPass();
	void encodeCommandsImpl(MVKCommand* command);
	void encodeGPUCounterSample(MVKGPUCounterQueryPool* mvkQryPool, uint32_t sampleIndex, MVKCounterSamplingFlags samplingPoints);
	void encodeTimestampStageCounterSamples();
	id<MTLFence> getStageCountersMTLFence();
	// Apple Silicon AGX exposes 4 sampleBufferAttachments[] slots per pass descriptor for distinct
	// MTLCounterSet types, NOT multiple timestamp buffers: attaching >= 2 distinct timestamp
	// MTLCounterSampleBuffers to one pass silently leaves all earlier buffers at 0 even under
	// MTL_DEBUG_LAYER=1. Cap timestamp pass
	// attachments to 1 distinct MTLCounterSampleBuffer per pass (same-pool start+end share slot 0).
	static constexpr NSUInteger kMVKTimestampAttachmentSlotCount = 1;
	bool consumeLookAheadTimestamp(const MVKCommand* cmd, uint32_t query);
	NSString* getMTLRenderCommandEncoderName(MVKCommandUse cmdUse);
	template<typename T> void retainIfImmediatelyEncoding(T& mtlEnc);
	template<typename T> void endMetalEncoding(T& mtlEnc);
	id<MTLFence> getBarrierStageFence(MVKBarrierStage stage);

	typedef struct GPUCounterQuery {
		MVKGPUCounterQueryPool* queryPool = nullptr;
		uint32_t query = 0;
		uint32_t stageMask = 0;					/**< Producer MVKBarrierStage bitmask to wait in fallback pass (0 = none). */
		bool isStartPending = false;			/**< Queued pre-encoder start sample waiting for the next Metal pass descriptor. */
	} GPUCounterQuery;

	struct ConsumedTimestampSample {
		const MVKCommand* cmd = nullptr;
		uint32_t query = 0;
	};

	/**
	 * A vkCmdCopyQueryPoolResults() whose destination write is deferred to Metal command
	 * buffer completion, because the source data does not exist any earlier.
	 *
	 * Apple-Silicon stage-boundary timestamp samples are not observable by a GPU-side
	 * -[MTLBlitCommandEncoder resolveCounters:] until the command buffer that TOOK the
	 * sample has COMPLETED -- see tests Encoding the resolve into
	 * the sampling command buffer therefore reads the previous generation's timestamps, so
	 * these copies are performed on the host instead, from a completion handler installed
	 * after the one finishQueries() installs (which is what marks the queries Available).
	 */
	typedef struct PendingQueryHostCopy {
		MVKQueryPool* queryPool = nullptr;
		uint32_t firstQuery = 0;
		uint32_t queryCount = 0;
		id<MTLBuffer> destMTLBuffer = nil;		// retained until the copy runs
		NSUInteger destOffset = 0;
		VkDeviceSize stride = 0;
		VkQueryResultFlags flags = 0;
	} PendingQueryHostCopy;

	VkRect2D _renderArea = {};	// set only by beginRenderpass, so value-initialize it
	MVKCommand* _lastMultiviewPassCmd;
	MVKCommand* _currentEncodeCmd = nullptr;
    MVKActivatedQueries* _pActivatedQueries;
	MVKSmallVector<GPUCounterQuery, 16> _timestampStageCounterQueries;
	MVKSmallVector<GPUCounterQuery, 8> _pendingStartTimestamps;
	MVKSmallVector<ConsumedTimestampSample, 8> _consumedLookAheadTimestamps;
	bool _mtlRenderEncoderHasVertexWork = false;
	bool _mtlRenderEncoderHasObjectMeshWork = false;
	uint32_t _encoderWaitedStagesMask = 0;
	uint32_t _encoderVertexWaitedStagesMask = 0;
	uint32_t _encoderObjectMeshWaitedStagesMask = 0;
	bool _hasDeferredSubpassResolve = false;
	bool _hasDeferredUntrackedDSResolve = false;
	bool _remainingSecondaryCBsMayHaveObjectMesh = false;	// packed in 6B alignment padding before _pDeferredEncodeState
	uint8_t _passClearedDSAspectMask = 0;		// Proposal A: bit0=depth cleared, bit1=stencil cleared via vkCmdClearAttachments
	uint8_t _coalescedPassRemaining = 0;		// Proposal B: remaining coalesced P_2..P_N (<= 8)
	bool _inCoalescedRenderGap = false;			// Proposal B: true strictly in P_k.End -> P_{k+1}.Begin gap
	bool _coalescedChainAbortedNeedsStore = false;	// Proposal B: sticky until endRenderpass() -> forces storeOverride=true
	static constexpr uint8_t kMVKSubpassModeUnfused          = 1u << 0;
	static constexpr uint8_t kMVKSubpassModeDynLocalReadAtt  = 1u << 1;
	static constexpr uint8_t kMVKSubpassModeElidedRODS       = 1u << 2; // Part 2 elided an RO-D/S LATE_FT barrier in current Metal encoder
	static constexpr uint8_t kMVKSubpassModePendingRODSChain = 1u << 3; // Chained across fused NextSubpass or elided COLOR_OUT->FRAG barrier
	static constexpr uint8_t kMVKSubpassModeNeedsSync        = 1u << 4; // Dirty on bindPipeline / pass-subpass transition / chain latch
	uint8_t _subpassModeFlags = 0;		// 1B in remaining padding hole (sizeof == 18024)

protected:
	struct DeferredEncodeState {
		MVKSmallVector<PendingQueryHostCopy, 4>* queryHostCopies = nullptr;
		NSMutableArray<id<MTLTexture>>* retainedIOSurfaceTextures = nil;
		MVKSmallVector<std::pair<uint64_t, uint64_t>, 4>* deferredInPassBarrierPairs = nullptr;
		MVKCommand* outerPrimaryEncodeCmd = nullptr;
		const MVKMTLBufferAllocation* gsIndirectScratchBufs[kMVKGSIndirectScratchSlotCount] = {};
		id<MTLComputeCommandEncoder> gsIndirectScratchLastEnc[kMVKGSIndirectScratchSlotCount] = {};
		bool hasGSIndirectScratch = false;
		MVKSmallVector<MVKHoistedGSDraw, 8>* hoistedGSDraws = nullptr;
		uint32_t hoistedGSDrawCursor = 0;
	};
	DeferredEncodeState* _pDeferredEncodeState = nullptr;
	MVKSmallVector<VkClearValue, kMVKDefaultAttachmentCount> _clearValues;
	MVKSmallVector<MVKImageView*, kMVKDefaultAttachmentCount> _attachments;
	id<MTLComputeCommandEncoder> _mtlComputeEncoder;
	id<MTLBlitCommandEncoder> _mtlBlitEncoder;
    id<MTLAccelerationStructureCommandEncoder> _mtlAccelerationStructureEncoder;
	/** One deferred acceleration-structure inline-header copy; see deferASHeaderCopy(). */
	typedef struct {
		id<MTLBuffer> srcRangeBuff;
		NSUInteger    srcRangeOfst;
		id<MTLBuffer> dstRangeBuff;
		NSUInteger    dstRangeOfst;
		uint32_t      dstInstanceCapacity;
	} PendingASHeaderCopy;
	// Lazily allocated, for the same reason as _pPendingQueryHostCopies below: an
	// acceleration-structure copy only ever happens in a ray-tracing title, while this object is
	// constructed for EVERY command-buffer encode. ⚠ The first draft of this batch held the
	// vector INLINE at capacity 21 — 840 bytes charged to every non-RT encode as well — which is
	// precisely the footprint regression that convention exists to prevent.
	MVKSmallVector<PendingASHeaderCopy, 8>* _pPendingASHeaderCopies = nullptr;
	bool _isEncodingSecondary = false;
	MVKCommandUse _mtlAccelerationStructureEncoderUse;
	uint16_t _boundRenderPassMemorylessAttachmentMask = 0;
	uint16_t _boundRenderPassResolveAttachmentMask = 0;
	id<MTLFence> _stageCountersMTLFence;
	id<MTLFence> _accelConvertMTLFence;
	id<MTLFence> _accelSerializeMTLFence;
	MVKPrefillMetalCommandBuffersStyle _prefillStyle;
	VkSubpassContents _subpassContents;
	uint32_t _renderSubpassIndex;
	uint32_t _multiviewPassIndex;
    uint32_t _flushCount;
	id<MTLComputeCommandEncoder> _rtCompactIFBLastEncoder = nil;
	id<MTLComputeCommandEncoder> _rtShadowHitSBTInd2LastEncoder = nil;
	MVKCommandUse _mtlComputeEncoderUse;
	bool _mtlComputeEncoderIsConcurrent = false;	/**< MoltenVK : the live compute encoder was opened MTLDispatchTypeConcurrent. */
	bool _computeEncoderHasInlinedQueryReset = false;	/**< MoltenVK : at least one vkCmdResetQueryPool has been inlined into the live compute encoder. */
	bool _computeEncoderRelabeledForInlineReset = false;	/**< MoltenVK : live compute encoder label is vkCmdResetQueryPool or vkCmdCopyBuffer; next dispatch restores label + journal entry. */
	uint32_t _mtlComputeEncoderStageMask = 0;		/**< MoltenVK : 1 << barrier stage of EVERY use the live compute encoder served; all are updated at close. */
	MVKCommandUse _mtlBlitEncoderUse;
	bool _isRenderingEntireAttachment;
	uint8_t _pendingInEncoderCopyBarrierScope = 0;
	uint32_t _mtlBlitEncoderStageMask = 0;			/**< MoltenVK : the same for the live blit encoder. */
	std::vector<id<MTLIndirectCommandBuffer>>* _hoistedOverflowICBs = nullptr;	/**< Lazy overflow for hoisted draws with chunkCount > 2. */

	// Compute-barrier consolidation (per-source pending barriers).
	// O(1) packed 6-byte bitfield (bytes 0..5 = per-source dst stage mask; bit 7 = src active,
	// bits 0..5 = dst stages; bytes 6..7 always 0). Synthesized via flushPendingBarriers() on close.
	// sizeof(MVKCommandEncoder) remains 18008 B (+0 B).
	uint64_t _pendingBarrierDstBySrcPacked = 0;

	// Indirect-count draw prep hoist: the current subpass's plan (see MVKHoistedCountDraw).
	MVKSmallVector<MVKHoistedCountDraw, 8> _hoistedCountDraws;
	uint32_t _hoistedCountDrawCursor = 0;
	// Uses [18020..18024) tail padding so sizeof(MVKCommandEncoder) remains unchanged.
	uint16_t _rtCompactIFBRingCursor = 0;

public:
	void noteClearedDSAspectInPass(bool wroteDepth, bool wroteStencil) {
		if (wroteDepth)   { _passClearedDSAspectMask |= (1u << 0); }
		if (wroteStencil) { _passClearedDSAspectMask |= (1u << 1); }
	}
	bool didClearDSAspectInPass(bool isStencil) const {
		return (_passClearedDSAspectMask & (isStencil ? (1u << 1) : (1u << 0))) != 0u;
	}
	bool isInCoalescedRenderGap() const { return _inCoalescedRenderGap; }
	bool isInUnfusedSubpassEncoder() const { return (_subpassModeFlags & kMVKSubpassModeUnfused) != 0u; }
	bool isInDynamicLocalReadAttIdxMode() const { return (_subpassModeFlags & kMVKSubpassModeDynLocalReadAtt) != 0u; }
	void clearRODSPassState() { _subpassModeFlags &= uint8_t(~(kMVKSubpassModeElidedRODS | kMVKSubpassModePendingRODSChain)); }
	void markSubpassModeNeedsSync() { _subpassModeFlags |= kMVKSubpassModeNeedsSync; }
	const MVKCommandEncodingContext* getEncodingContext() const { return _pEncodingContext; }
};


#pragma mark -
#pragma mark Support functions

/** Returns a name, suitable for use as a MTLRenderCommandEncoder label, based on the MVKCommandUse. */
NSString* mvkMTLRenderCommandEncoderLabel(MVKCommandUse cmdUse);

/** Returns a name, suitable for use as a MTLBlitCommandEncoder label, based on the MVKCommandUse. */
NSString* mvkMTLBlitCommandEncoderLabel(MVKCommandUse cmdUse);

/** Returns a name, suitable for use as a MTLComputeCommandEncoder label, based on the MVKCommandUse. */
NSString* mvkMTLComputeCommandEncoderLabel(MVKCommandUse cmdUse);

/** Returns a name, suitable for use as a MTLAccelerationStructureCommandEncoder label, based on the MVKCommandUse. */
NSString* mvkMTLAccelerationStructureCommandEncoderLabel(MVKCommandUse cmdUse);

