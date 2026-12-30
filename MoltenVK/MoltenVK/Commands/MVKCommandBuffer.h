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
#include <array>
#include <unordered_map>
#include <vector>
#include <type_traits>

class MVKCommandPool;
class MVKQueue;
class MVKQueueCommandBufferSubmission;
class MVKCommandEncoder;
class MVKCommandEncodingPool;
class MVKRenderPass;
class MVKFramebuffer;
class MVKRenderSubpass;
class MVKQueryPool;
class MVKTransformFeedbackQueryPool;
class MVKPipeline;
class MVKGraphicsPipeline;
class MVKComputePipeline;
class MVKCmdBeginRenderingBase;
struct MVKMetalFXScalerEntry;
struct MVKMetalFXScratchEntry;

typedef uint64_t MVKMTLCommandBufferID;

/** MoltenVK: diagnostic override disabling un-waited same-stage fence slot rotation. */
bool mvkOccupancyTestNoUnwaitedSlotRotation();


#pragma mark -
#pragma mark MVKCommandEncodingContext

struct BarrierFenceSlots {
	static_assert(kMVKBarrierFenceCount <= 64, "pendingByPair/waitExtra bitmasks require kMVKBarrierFenceCount <= 64");
	static_assert(kMVKBarrierStageCount <= 8, "canonicalSignaledStageMask fits in uint8_t");
	uint32_t updateDirtyBits = ~0u;
	uint32_t crossSubmitRotateMask = 0;			/**< Stage bits updated in a prior submission that must rotate before reuse without altering predicate updateDirtyBits. */
	uint32_t unwaitedStages = 0;				/**< Stage bits with closed producer work not yet waited by a subsequent stage's completion. */
	uint32_t updatedInSubmissionMask = 0;		/**< Stage bits that rotated/updated a producer fence during the active submission. */
	uint32_t lastUpdateRotatedMask = 0;			/**< Stage bits whose most recent acquireUpdateSlot() rotated to a fresh slot. */
	bool objectMeshWaitsOmitted = false;		/**< True when at least one barrier/subpass/event omitted ObjectMesh from broad dst flags while 0 mesh/GS pipelines existed. */
	uint8_t canonicalSignaledStageMask = 0;		/**< Stage bits whose canonical slot-0 MTLFence has been signaled on this queue. */
	uint32_t waitedInCurrentEncoder[kMVKBarrierStageCount] = {};
	uint32_t subsumedByUpdate[kMVKBarrierStageCount] = {};
	uint32_t transitiveWaitedBy[kMVKBarrierStageCount] = {};
	uint64_t currentUpdateSubsumesSlots[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};
	uint64_t selfWaitedInCurrentEncoder[kMVKBarrierStageCount] = {};
	uint64_t dominatedByUpdate[kMVKBarrierStageCount] = {};
	int update[kMVKBarrierStageCount] = {};
	int wait[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};
	uint64_t pendingByPair[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};
	uint64_t waitExtra[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};

	BarrierFenceSlots() { resetUnsignaled(); }

	void resetUnsignaled() {
		updateDirtyBits = ~0u;
		crossSubmitRotateMask = 0;
		unwaitedStages = 0;
		updatedInSubmissionMask = 0;
		lastUpdateRotatedMask = 0;
		objectMeshWaitsOmitted = false;
		canonicalSignaledStageMask = 0;
		for (int i = 0; i < kMVKBarrierStageCount; ++i) {
			waitedInCurrentEncoder[i] = 0;
			subsumedByUpdate[i] = 0;
			transitiveWaitedBy[i] = 0;
			selfWaitedInCurrentEncoder[i] = 0;
			dominatedByUpdate[i] = 0;
			update[i] = -1;
			for (int j = 0; j < kMVKBarrierStageCount; ++j) {
				currentUpdateSubsumesSlots[i][j] = 0;
				wait[i][j] = -1;
				pendingByPair[i][j] = 0;
				waitExtra[i][j] = 0;
			}
		}
	}

	void resetPrefillCanonical(uint8_t activeStageMask) {
		updateDirtyBits = ~0u;
		crossSubmitRotateMask = 0;
		unwaitedStages = 0;
		updatedInSubmissionMask = 0;
		lastUpdateRotatedMask = 0;
		objectMeshWaitsOmitted = false;
		const uint8_t effectiveMask = mvkBarrierTestUnsignaledCanonicalSlot0()
			? static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u)
			: activeStageMask;
		for (int i = 0; i < kMVKBarrierStageCount; ++i) {
			waitedInCurrentEncoder[i] = 0;
			subsumedByUpdate[i] = 0;
			transitiveWaitedBy[i] = 0;
			selfWaitedInCurrentEncoder[i] = 0;
			dominatedByUpdate[i] = 0;
			update[i] = ((effectiveMask & (1u << i)) != 0u) ? 0 : -1;
			for (int j = 0; j < kMVKBarrierStageCount; ++j) {
				currentUpdateSubsumesSlots[i][j] = 0;
				wait[i][j] = ((effectiveMask & (1u << j)) != 0u) ? 0 : -1;
				pendingByPair[i][j] = 0;
				waitExtra[i][j] = 0;
			}
		}
	}

	void noteSelfWait(int stage, int slot, uint64_t extraMask = 0) {
		if (slot >= 0) { selfWaitedInCurrentEncoder[stage] |= (1ull << slot); }
		selfWaitedInCurrentEncoder[stage] |= extraMask;
	}

	bool needsSlotRotation(int stage, bool disableUnwaitedRotation = false) const {
		if (mvkIsAnyFlagEnabled(updateDirtyBits | crossSubmitRotateMask, 1u << stage)) { return true; }
		if (disableUnwaitedRotation) { return false; }
		const int curSlot = update[stage];
		return (curSlot >= 0) && (((selfWaitedInCurrentEncoder[stage] >> curSlot) & 1ull) == 0);
	}

	int acquireUpdateSlot(int stage, bool disableUnwaitedRotation = false) {
		const uint64_t selfWaited = selfWaitedInCurrentEncoder[stage];
		const uint32_t stageBit = 1u << stage;
		const bool explicitRotate = mvkIsAnyFlagEnabled(updateDirtyBits | crossSubmitRotateMask, stageBit);
		if (needsSlotRotation(stage, disableUnwaitedRotation)) {
			const int prevSlot = update[stage];
			mvkDisableFlags(updateDirtyBits, 1 << stage);
			mvkDisableFlags(crossSubmitRotateMask, 1 << stage);
			const int nextSlot = chooseNextUpdateSlot(stage);
			const uint64_t nextSlotBit = 1ull << nextSlot;
			const bool chainedPrev = (prevSlot >= 0) && (((selfWaited >> prevSlot) & 1ull) != 0);
			dominatedByUpdate[stage] =
				((chainedPrev ? dominatedByUpdate[stage] : 0ull) | selfWaited) & ~nextSlotBit;
			const uint64_t undominatedPriorPending =
				unionPendingForProducer(stage) & ~dominatedByUpdate[stage] & ~nextSlotBit;
			update[stage] = nextSlot;
			subsumedByUpdate[stage] = 0;
			if (explicitRotate && undominatedPriorPending == 0) {
				lastUpdateRotatedMask |= stageBit;
			} else {
				lastUpdateRotatedMask &= ~stageBit;
			}
		} else {
			const int curSlot = update[stage];
			dominatedByUpdate[stage] &= selfWaited & ((curSlot >= 0) ? ~(1ull << curSlot) : ~0ull);
			lastUpdateRotatedMask &= ~stageBit;
		}
		const int slot = update[stage];
		for (int p = 0; p < kMVKBarrierStageCount; ++p) {
			currentUpdateSubsumesSlots[stage][p] = 0;
		}
		transitiveWaitedBy[stage] = 0;
		const uint64_t slotClearMask = (slot >= 0 && slot < 64) ? (1ull << slot) : 0ull;
		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if (slotClearMask != 0ull) {
				currentUpdateSubsumesSlots[j][stage] &= ~slotClearMask;
			}
			transitiveWaitedBy[j] &= ~(1u << stage);
		}
		if (slot >= 0) {
			updatedInSubmissionMask |= (1u << stage);
			const uint64_t slotBit = 1ull << slot;
			const uint64_t dom = dominatedByUpdate[stage];
			for (int j = 0; j < kMVKBarrierStageCount; ++j) {
				pendingByPair[j][stage] = (pendingByPair[j][stage] & ~dom) | slotBit;
				if (j != stage) {
					subsumedByUpdate[j] &= ~(1u << stage);
					waitedInCurrentEncoder[j] &= ~(1u << stage);
				}
			}
		}
		return slot;
	}

	uint32_t computeTransitiveCoveredMask(int consumerStage) const {
		uint32_t covered = 0;
		for (int m = 0; m < kMVKBarrierStageCount; ++m) {
			const int upd = update[m];
			if (upd < 0) { continue; }
			if (wait[consumerStage][m] == upd || ((waitExtra[consumerStage][m] >> upd) & 1ull) != 0) {
				for (int p = 0; p < kMVKBarrierStageCount; ++p) {
					if (p == m) { continue; }
					const int pUpd = update[p];
					const bool pHasLive = (pUpd > 0) || (pUpd == 0 && ((unwaitedStages & (1u << p)) != 0));
					if (pHasLive && ((currentUpdateSubsumesSlots[m][p] >> pUpd) & 1ull) != 0) {
						covered |= (1u << p);
					}
				}
			}
		}
		return covered;
	}

	void retireSubsumedWaitsForStage(int consumerStage, uint64_t keepProducersMask = 0) {
		uint32_t mask = subsumedByUpdate[consumerStage];
		for (int p = 0; p < kMVKBarrierStageCount; ++p) {
			if (!((mask >> p) & 1u)) { continue; }
			if ((keepProducersMask >> p) & 1ull) { continue; }
			wait[consumerStage][p] = -1;
			waitExtra[consumerStage][p] = 0;
			subsumedByUpdate[consumerStage] &= ~(1u << p);
		}
	}

	uint64_t unionPendingForProducer(int producerStage) const {
		uint64_t mask = 0;
		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			mask |= pendingByPair[j][producerStage];
		}
		return mask;
	}

	uint64_t unionWaitsForProducer(int producerStage) const {
		uint64_t mask = 0;
		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if (wait[j][producerStage] >= 0) { mask |= (1ull << wait[j][producerStage]); }
			mask |= waitExtra[j][producerStage];
		}
		return mask;
	}

	uint64_t unionLiveSlotsForProducer(int producerStage) const {
		uint64_t mask = unionPendingForProducer(producerStage) | unionWaitsForProducer(producerStage);
		if (update[producerStage] >= 0) { mask |= (1ull << update[producerStage]); }
		return mask;
	}

	int chooseNextUpdateSlot(int stage, bool* outNeedsPreWait = nullptr) const {
		const uint64_t pinned = (unionWaitsForProducer(stage) | unionPendingForProducer(stage)) & ~1ull;
		int prev = update[stage];
		int base = (prev <= 0) ? 0 : prev;
		for (int step = 1; step < (int)kMVKBarrierFenceCount; ++step) {
			int cand = ((base + step - 1) % ((int)kMVKBarrierFenceCount - 1)) + 1;
			if (!((pinned >> cand) & 1ull)) {
				if (outNeedsPreWait) { *outNeedsPreWait = false; }
				return cand;
			}
		}
		int reuse = (prev <= 0) ? 1 : ((prev % ((int)kMVKBarrierFenceCount - 1)) + 1);
		if (outNeedsPreWait) { *outNeedsPreWait = ((pinned >> reuse) & 1ull) != 0; }
		return reuse;
	}

	bool hasAnyLiveSlot() const {
		for (int i = 0; i < kMVKBarrierStageCount; ++i) {
			if ((unionLiveSlotsForProducer(i) & ~1ull) != 0) { return true; }
		}
		return false;
	}

	void promoteUpdatedSlotsToWaits() {
		uint64_t promotedProducersMask = 0;
		for (int i = 0; i < kMVKBarrierStageCount; ++i) {
			const bool touched = ((updatedInSubmissionMask & (1u << i)) != 0) || (unionPendingForProducer(i) != 0);
			if (!touched || update[i] < 0) { continue; }
			promotedProducersMask |= (1ull << i);
		}
		for (int c = 0; c < kMVKBarrierStageCount; ++c) {
			if ((promotedProducersMask >> c) & 1ull) {
				retireSubsumedWaitsForStage(c, 1ull << c);
			}
		}
		for (int i = 0; i < kMVKBarrierStageCount; ++i) {
			if (!((promotedProducersMask >> i) & 1ull)) { continue; }
			if ((subsumedByUpdate[i] & (1u << i)) != 0) {
				wait[i][i] = -1;
				waitExtra[i][i] = 0;
				subsumedByUpdate[i] &= ~(1u << i);
			}
			int upd = update[i];
			const uint64_t updBit = 1ull << upd;
			const uint64_t dom = dominatedByUpdate[i];
			for (int j = 0; j < kMVKBarrierStageCount; ++j) {
				uint64_t prevMask = waitExtra[j][i] | ((wait[j][i] >= 0) ? (1ull << wait[j][i]) : 0ull);
				uint64_t newMask = pendingByPair[j][i] | updBit;
				uint64_t merged = (prevMask | newMask) & ~dom;
				wait[j][i] = upd;
				waitExtra[j][i] = merged & ~updBit;
				pendingByPair[j][i] = 0;
				if (j != i) {
					subsumedByUpdate[j] &= ~(1u << i);
					waitedInCurrentEncoder[j] &= ~(1u << i);
				}
			}
			mvkEnableFlags(updateDirtyBits, 1 << i);
			mvkDisableFlags(crossSubmitRotateMask, 1 << i);
		}
		updatedInSubmissionMask = 0;
	}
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
	 * proves a field leg flew the MVK_RTPIPE_TEST_TG_SHAPE arm it asked for.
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

/** MoltenVK (MetalFX): span bookkeeping returned by encodeMetalFXSpanBegin() and consumed by encodeMetalFXSpanEnd(). */
struct MVKMetalFXSpanContext {
	MVKEncoderJournal* journal = nullptr;
	id<MTLCommandBuffer> mtlCmdBuffer = nil;
	id<MTLFence> fxFence = nil;
	uint32_t spanId = 0u;
	bool fenceSignaledInCB = false;
};

/** MoltenVK (MetalFX): per-CB retained scalers, refcounted scratch entries, and transient texture views. */
struct MVKMetalFXCBRetainedState {
	MVKSmallVector<MVKMetalFXScalerEntry*, 2> scalerEntries;
	MVKSmallVector<MVKMetalFXScratchEntry*, 8> scratchEntries;
	MVKSmallVector<id<MTLTexture>, 8> textures;
	~MVKMetalFXCBRetainedState();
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
	/** Ephemeral per-live-encoder producer-slot subsumption bitmasks (never copied per vkQueueSubmit). */
	uint64_t encoderSubsumedSlots[kMVKBarrierStageCount][kMVKBarrierStageCount] = {};
	/** MoltenVK: compute fence slots waited by any non-Compute stage in the active MTLCommandBuffer. */
	uint64_t crossStageWaitedComputeSlots = 0;
	/** MoltenVK (MetalFX Fix A): pending post-MetalFX MTLEvent sequence to publish on CB commit. */
	uint64_t metalFXPendingPostEventSeq = 0;
	MVKQueue* mvkQueue = nullptr;
	MVKCommandBufferFaultSummary faultSummary;
	MVKRenderPassCoalesceState rpCoalesce;
	/** True once at least one Metal encoder has opened in the active MTLCommandBuffer (persists across CBs in one submit). */
	bool hasPriorMTLCommandBufferWork = false;
	/** True when any command encoded into the active MTLCommandBuffer may have accessed a SPARSE_ALIASED resource. */
	bool activeCBMayHaveTouchedSparseAlias = false;
	/** MoltenVK : true when a render pass in the active CB touched or barriered a sparse-aliased resource (disables isPureRAR). */
	bool activeCBHasUnsplitSparseAliasWrite = false;
	/** MoltenVK : true when this submission has a pending semaphore/timeline wait (async BindSparse may alias before GPU exec). */
	bool submissionHasPendingWait = false;

	void clearAllEncoderSubsumedSlots() {
		memset(encoderSubsumedSlots, 0, sizeof(encoderSubsumedSlots));
	}
	void clearEncoderStageState(MVKBarrierStage stage) {
		fenceSlots.waitedInCurrentEncoder[stage] = 0;
		fenceSlots.selfWaitedInCurrentEncoder[stage] = 0;
		memset(encoderSubsumedSlots[stage], 0, sizeof(encoderSubsumedSlots[stage]));
	}
	void resetUnsignaled() {
		fenceSlots.resetUnsignaled();
		clearAllEncoderSubsumedSlots();
		crossStageWaitedComputeSlots = 0;
	}
	void resetPrefillCanonical() {
		fenceSlots.resetPrefillCanonical(fenceSlots.canonicalSignaledStageMask);
		clearAllEncoderSubsumedSlots();
		crossStageWaitedComputeSlots = 0;
	}
	void resetPrefillCanonical(uint8_t activeStageMask) {
		fenceSlots.resetPrefillCanonical(activeStageMask);
		clearAllEncoderSubsumedSlots();
		crossStageWaitedComputeSlots = 0;
	}
	void promoteUpdatedSlotsToWaits() {
		fenceSlots.promoteUpdatedSlotsToWaits();
		clearAllEncoderSubsumedSlots();
	}
	int acquireBarrierUpdateSlot(MVKBarrierStage stage, bool disableUnwaitedRotation = false) {
		const int slot = fenceSlots.acquireUpdateSlot(stage, disableUnwaitedRotation);
		if (slot >= 0 && slot < 64) {
			const uint64_t slotBit = 1ull << slot;
			for (int j = 0; j < kMVKBarrierStageCount; ++j) {
				encoderSubsumedSlots[j][stage] &= ~slotBit;
			}
		}
		return slot;
	}
	void noteEncoderWait(MVKBarrierStage consumerStage, int producerStage,
						 uint64_t prePruneSlotMask, bool coversLiveUpdate) {
		encoderSubsumedSlots[consumerStage][producerStage] |= prePruneSlotMask;
		if (coversLiveUpdate) {
			for (int q = 0; q < kMVKBarrierStageCount; ++q) {
				encoderSubsumedSlots[consumerStage][q] |= fenceSlots.currentUpdateSubsumesSlots[producerStage][q];
			}
		}
	}
	void commitEncoderUpdate(MVKBarrierStage stage, bool mergeRenderVertex = false, bool mergeRenderObjectMesh = false) {
		uint64_t sub[kMVKBarrierStageCount];
		for (int q = 0; q < kMVKBarrierStageCount; ++q) {
			sub[q] = encoderSubsumedSlots[stage][q];
		}
		if (stage == kMVKBarrierStageFragment) {
			if (mergeRenderVertex) {
				for (int q = 0; q < kMVKBarrierStageCount; ++q) {
					sub[q] |= fenceSlots.currentUpdateSubsumesSlots[kMVKBarrierStageVertex][q];
				}
				if ((fenceSlots.lastUpdateRotatedMask & (1u << kMVKBarrierStageVertex)) &&
					fenceSlots.update[kMVKBarrierStageVertex] >= 0) {
					sub[kMVKBarrierStageVertex] |= (1ull << fenceSlots.update[kMVKBarrierStageVertex]);
				}
			}
			if (mergeRenderObjectMesh) {
				for (int q = 0; q < kMVKBarrierStageCount; ++q) {
					sub[q] |= fenceSlots.currentUpdateSubsumesSlots[kMVKBarrierStageObjectMesh][q];
				}
				if ((fenceSlots.lastUpdateRotatedMask & (1u << kMVKBarrierStageObjectMesh)) &&
					fenceSlots.update[kMVKBarrierStageObjectMesh] >= 0) {
					sub[kMVKBarrierStageObjectMesh] |= (1ull << fenceSlots.update[kMVKBarrierStageObjectMesh]);
				}
			}
		}
		for (int q = 0; q < kMVKBarrierStageCount; ++q) {
			fenceSlots.currentUpdateSubsumesSlots[stage][q] = (q == (int)stage) ? fenceSlots.dominatedByUpdate[stage] : sub[q];
		}
		memset(encoderSubsumedSlots[stage], 0, sizeof(encoderSubsumedSlots[stage]));
	}
	void onSubmissionCommitted() {
		fenceSlots.crossSubmitRotateMask |= fenceSlots.updatedInSubmissionMask;
		fenceSlots.updatedInSubmissionMask = 0;
		fenceSlots.unwaitedStages = 0;
		fenceSlots.lastUpdateRotatedMask = 0;
		memset(fenceSlots.transitiveWaitedBy, 0, sizeof(fenceSlots.transitiveWaitedBy));
		memset(fenceSlots.waitedInCurrentEncoder, 0, sizeof(fenceSlots.waitedInCurrentEncoder));
		memset(fenceSlots.selfWaitedInCurrentEncoder, 0, sizeof(fenceSlots.selfWaitedInCurrentEncoder));
		clearAllEncoderSubsumedSlots();
		crossStageWaitedComputeSlots = 0;
	}
	void onSyncFencesCompleted() {
		fenceSlots.crossSubmitRotateMask = 0;
		fenceSlots.unwaitedStages = 0;
		fenceSlots.updatedInSubmissionMask = 0;
		fenceSlots.lastUpdateRotatedMask = 0;
		fenceSlots.objectMeshWaitsOmitted = false;
		memset(fenceSlots.waitedInCurrentEncoder, 0, sizeof(fenceSlots.waitedInCurrentEncoder));
		memset(fenceSlots.subsumedByUpdate, 0, sizeof(fenceSlots.subsumedByUpdate));
		memset(fenceSlots.transitiveWaitedBy, 0, sizeof(fenceSlots.transitiveWaitedBy));
		memset(fenceSlots.currentUpdateSubsumesSlots, 0, sizeof(fenceSlots.currentUpdateSubsumesSlots));
		memset(fenceSlots.selfWaitedInCurrentEncoder, 0, sizeof(fenceSlots.selfWaitedInCurrentEncoder));
		memset(fenceSlots.dominatedByUpdate, 0, sizeof(fenceSlots.dominatedByUpdate));
		clearAllEncoderSubsumedSlots();
		crossStageWaitedComputeSlots = 0;
	}
	uint64_t collectUncoveredProducerSlots(MVKBarrierStage consumerStage, int producerStage, uint64_t dstStagesForProducer) const {
		if (producerStage < 0 || producerStage >= kMVKBarrierStageCount) { return 0ull; }
		const int updSlot = fenceSlots.update[producerStage];
		uint64_t requiredMask = (updSlot >= 0) ? (1ull << updSlot) : 0ull;
		for (int j = 0; j < kMVKBarrierStageCount; ++j) {
			if ((dstStagesForProducer & (1ull << j)) != 0ull) {
				requiredMask |= fenceSlots.pendingByPair[j][producerStage];
				if (fenceSlots.wait[j][producerStage] >= 0) {
					requiredMask |= (1ull << fenceSlots.wait[j][producerStage]);
				}
				requiredMask |= fenceSlots.waitExtra[j][producerStage];
			}
		}
		return requiredMask & ~encoderSubsumedSlots[consumerStage][producerStage];
	}
	bool areProducerStagesSubsumed(MVKBarrierStage consumerStage, uint64_t xStageSrc,
								   const uint8_t dstBySrc[kMVKBarrierStageCount]) const {
		static constexpr uint8_t kDstMask = static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u);
		for (int i = 0; xStageSrc && i < kMVKBarrierStageCount; ++i) {
			const uint64_t bit = 1ull << i;
			if ((xStageSrc & bit) == 0ull) { continue; }
			xStageSrc &= ~bit;
			if (collectUncoveredProducerSlots(consumerStage, i, static_cast<uint64_t>(dstBySrc[i] & kDstMask)) != 0ull) {
				return false;
			}
		}
		return true;
	}

	void syncFences(MVKDevice *device, id<MTLCommandBuffer> mtlCommandBuffer, uint8_t seedCanonicalStageMask = 0);
	MVKRenderPass* getRenderPass() { return _renderPass; }
	MVKFramebuffer* getFramebuffer() { return _framebuffer; }
	void setRenderingContext(MVKRenderPass* renderPass, MVKFramebuffer* framebuffer);
	VkRenderingFlags getRenderingFlags() { return _renderPass ? _renderPass->getRenderingFlags() : 0; }

	/** Encoder journal for the ACTIVE MTLCommandBuffer (heap-owned; nullptr until the first encoder while armed). */
	MVKEncoderJournal* journal() { if ( !_journal && mvkEncoderJournalArmed()) { _journal = new MVKEncoderJournal(); } return _journal; }
	/** The journal only if one already exists — never arms an otherwise empty command buffer. */
	MVKEncoderJournal* journalIfAny() { return _journal; }
	/**
	 * Long-CB attribution: call once for EVERY Metal encoder opened into the active MTLCommandBuffer,
	 * at the point it is created and before any journalEncoder() for it — including the encoders no
	 * journal entry describes. The count is what joins a journal entry to Metal's per-encoder fault
	 * list, so a site that forgets this shifts every later entry by one; the X.fs line reports that
	 * as a broken join rather than mis-attributing, and encoder-count diagnostics rely on the
	 * call sites. Free when unarmed (journal()'s one branch).
	 */
	void noteMTLEncoderOpened(MVKEncoderCountKind kind = kMVKEncoderCountOther) {
		hasPriorMTLCommandBufferWork = true;
		faultSummary.noteEncoder(kind);
		if (MVKEncoderJournal* j = journal()) { j->mtlEncoderCount++; }
	}
	MVKCommandBufferFaultSummary takeFaultSummary() {
		MVKCommandBufferFaultSummary s = faultSummary;
		s.cbFlags |= kMVKCBSummaryValid;
		faultSummary = {};
		return s;
	}
	/** Hands the journal to the caller (the commit path) and starts a fresh one for the next MTLCommandBuffer. */
	MVKEncoderJournal* takeJournal() { MVKEncoderJournal* j = _journal; _journal = nullptr; return j; }
	~MVKCommandEncodingContext();

private:
	MVKRenderPass* _renderPass = nullptr;
	MVKFramebuffer* _framebuffer = nullptr;
	MVKEncoderJournal* _journal = nullptr;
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

	/** MoltenVK (MetalFX): marks that this CB (or an executed secondary CB) contains a MetalFX upscale command. */
	void recordMetalFXUpscaleCommand() { _hasMetalFXUpscaleCommand = true; }

	/** Marks that this CB (or an executed secondary CB) binds or pushes a deferred swapchain descriptor set. */
	void recordSwapchainDescriptorBind() { _hasSwapchainDescriptorBind = true; }

	/** Returns true if immediate prefill is active and zero Metal encoders have been opened yet. */
	inline bool canDemoteImmediatePrefillBeforeFirstEncoder();

	/** Returns true only when PREFILL={1,2,3} tracking is active on this CB (0-cost false on PREFILL=0 primary CBs). */
	inline bool needsSwapchainPrefillTracking();

	/** Latches demotion from immediate prefill to live submit-time encoding before the first Metal encoder opens. */
	void requestImmediatePrefillDemotion() { _demoteImmediatePrefill = true; }

	/** Returns true if immediate prefill demotion has been latched for the current command. */
	bool hasPendingImmediatePrefillDemotion() const { return _demoteImmediatePrefill; }

	MVKCommand* getHeadCommand() const { return _head; }
	inline MVKCmdBeginRenderingBase* getActiveDynamicRenderingCmd() const { return _activeDynamicRenderingCmd; }
	bool isImmediateEncoding() const { return _immediateCmdEncoder != nullptr; }
	bool hasHoistCandidate() const { return _hasHoistCandidate; }
	bool hasHoistStopper() const { return _hasHoistStopper; }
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
	MVKCommandPool* _commandPool = nullptr;
	VkCommandBufferInheritanceInfo _secondaryInheritanceInfo = {};
	VkCommandBufferInheritanceRenderingInfo _secondaryInheritanceRenderingInfo = {};
	VkRenderingAttachmentLocationInfo _secondaryInheritanceRenderingAttachmentLocationInfo = {};
	VkRenderingInputAttachmentIndexInfo _secondaryInheritanceRenderingInputAttachmentIndexInfo = {};
	bool isPrefillingMTLCommandBuffer(id<MTLCommandBuffer> mtlCmdBuff) const {
		return _prefilledMTLCmdBuffer != nil && mtlCmdBuff == _prefilledMTLCmdBuffer;
	}
	void addPrefillAsyncCompletion() { _prefillAsyncCompletions++; }
	void flushPrefillAsyncCompletions() {
		if (_prefillAsyncCompletions > 0) {
			_device->beginAsyncCompletion(_prefillAsyncCompletions);
			_prefillAsyncCompletions = 0;
		}
	}

	id<MTLCommandBuffer> _prefilledMTLCmdBuffer = nil;
    MVKCommandEncodingContext* _immediateCmdEncodingContext = nullptr;
    MVKCommandEncoder* _immediateCmdEncoder = nullptr;
	MVKCommandBufferFaultSummary _prefillFaultSummary;
	uint32_t _prefillAsyncCompletions = 0;
	uint32_t _commandCount = 0;
	uint32_t _secondaryInheritanceDepthAttachmentInputIndex = 0;
	uint32_t _secondaryInheritanceStencilAttachmentInputIndex = 0;
	std::atomic_flag _isExecutingNonConcurrently;
	bool _isSecondary = false;
	bool _doesContinueRenderPass = false;
	bool _canAcceptCommands = false;
	bool _isReusable = false;
	bool _supportsConcurrentExecution = false;
	std::atomic<bool> _wasExecuted{false};
	bool _hasStageCounterTimestampCommand = false;
	bool _hasSecondaryInheritanceInfo = false;
	bool _hasSecondaryInheritanceRenderingInfo = false;
	bool _hasSecondaryInheritanceColorAttachmentLocations = false;
	bool _hasSecondaryInheritanceColorAttachmentInputIndices = false;
	bool _hasSecondaryInheritanceDepthAttachmentInputIndex = false;
	bool _hasSecondaryInheritanceStencilAttachmentInputIndex = false;
	bool _hasHoistCandidate = false;
	bool _hasObjectMeshPipelineBind = false;
	bool _hasHoistStopper = false;
	bool _hasGSPipelineBind = false;
	bool _hasMetalFXUpscaleCommand = false;
	bool _hasSwapchainDescriptorBind = false;
	bool _demoteImmediatePrefill = false;
};

/** Per-CB staged Metal 3 argument buffer for a descriptor set containing deferred swapchain views. */
struct MVKStagedSwapchainDescriptorSet {
	const MVKDescriptorSet* set = nullptr;
	uint64_t recordRevision = 0;
	const MVKMTLBufferAllocation* stagedAlloc = nullptr;
	MVKSmallVector<MVKResolvedSwapchainTex, 4> resolvedTextures;
};

/** Per-CB resolved swapchain textures for an Off/GS direct-bind descriptor set. */
struct MVKResolvedOffSwapchainSet {
	const MVKDescriptorSet* set = nullptr;
	uint64_t recordRevision = 0;
	MVKSmallVector<MVKResolvedSwapchainTex, 4> resolvedTextures;

	inline const MVKResolvedSwapchainTex* find(uint32_t binding, uint32_t elemIdx, uint8_t planeIdx) const {
		uint32_t lo = 0u, hi = static_cast<uint32_t>(resolvedTextures.size());
		while (lo < hi) {
			uint32_t mid = lo + ((hi - lo) >> 1);
			const auto& e = resolvedTextures[mid];
			const bool less = (e.binding != binding)
				? (e.binding < binding)
				: ((e.elementIndex != elemIdx) ? (e.elementIndex < elemIdx) : (e.planeIndex < planeIdx));
			if (less) {
				lo = mid + 1u;
			} else {
				hi = mid;
			}
		}
		if (lo < resolvedTextures.size()) {
			const auto& e = resolvedTextures[lo];
			if (e.binding == binding && e.elementIndex == elemIdx && e.planeIndex == planeIdx) {
				return &e;
			}
		}
		return nullptr;
	}
};


#pragma mark -
#pragma mark MVKCommandEncoder

/*** Holds a collection of active queries and per-query reset generations for each query pool. */
typedef MVKSmallVector<MVKActivatedQuery, kMVKDefaultQueryCount> MVKActivatedQueryList;
typedef std::unordered_map<MVKQueryPool*, MVKActivatedQueryList> MVKActivatedQueries;

/**
 * Depth-bounds usage tracking (MVK_DEPTHBOUNDS_OBS_FILE) — see
 * MVKCommandEncoder::observeDepthBounds. Whole instrument is default-off; when the env var
 * is unset every hook costs one predictable branch on a cached pointer.
 */
bool mvkDepthBoundsObsPathIsSet();

/** Census hook for pipeline creation. Called from MVKGraphicsPipeline. */
void mvkDepthBoundsObsNotePipeline(bool staticEnable, bool dynEnable, bool dynRange);

/** Indirect draw count & chunked multi-ICB capacity limits (Wave E ). */
static constexpr uint32_t kMVKMaxIndirectDrawCount = 1u << 20;
static constexpr uint32_t kMVKICBMinDrawCount = 64;
static constexpr uint32_t kMVKICBChunkCapacity = 65536;
static constexpr uint32_t kMVKICBMaxChunks = 16;
static constexpr uint32_t kMVKICBMaxDrawCount = kMVKMaxIndirectDrawCount;
static_assert(kMVKICBMaxChunks * kMVKICBChunkCapacity == kMVKICBMaxDrawCount,
              "kMVKICBMaxChunks * kMVKICBChunkCapacity must equal kMVKICBMaxDrawCount");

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

	/** Returns the Vulkan command buffer being encoded. */
	MVKCommandBuffer* getCommandBuffer() const { return _cmdBuffer; }

	/** Encode commands from the command buffer onto the Metal command buffer. */
	void encode(id<MTLCommandBuffer> mtlCmdBuff,
				MVKCommandEncodingContext* pEncodingContext,
				MVKQueueCommandBufferSubmission* cmdSubmission = nullptr);
    
    void beginEncoding(id<MTLCommandBuffer> mtlCmdBuff,
                       MVKCommandEncodingContext* pEncodingContext,
                       MVKQueueCommandBufferSubmission* cmdSubmission = nullptr);
    void encodeCommands(MVKCommand* command);
    void endEncoding();

	/** Splits the active MTLCommandBuffer across a MTLSharedEvent boundary for SPARSE_ALIASED_BIT coherency. */
	void splitMTLCommandBufferForSparseAlias();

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
	MVKAttachmentlessPassDrawInfo analyzeSubpassDrawsForAttachmentlessPass(MVKCommandUse cmdUse);

	/** Begins a Metal render pass for the current render subpass. */
	void beginMetalRenderPass(MVKCommandUse cmdUse, bool allowEndTimestampLookAhead = true);

	/** 
	 * If a Metal render pass has started, and it needs to be restarted,
	 * then end the existing Metal render pass, and start a new one.
	 * When syncBoundPipelineMode is true, synchronizes fused/unfused and local-read encoder modes
	 * with the currently bound graphics pipeline before opening/restarting the encoder.
	 */
	void restartMetalRenderPassIfNeeded(bool syncBoundPipelineMode = true);

	/**
	 * Synchronizes active fused/unfused subpass and dynamic local-read encoder modes with the
	 * currently bound graphics pipeline (early-returning on OOM/failed render pass).
	 */
	void syncSubpassEncoderModeForBoundPipeline();

	/**
	 * Closes the active internal Metal encoder (render, compute, or blit),
	 * orders active helper stages against V/OM/F and prior Fragment store
	 * against restarted Fragment load (without serializing Vertex/ObjectMesh
	 * behind Fragment), and restarts the Metal render subpass.
	 */
	void restartInternalMetalRenderPass();

	/**
	 * Records fence barriers after closing an internal helper/render encoder
	 * ahead of restarting the Metal render subpass: helperSrcMask -> (V|OM|F)
	 * and Fragment -> Fragment (or Cartesian when SERIALIZE_RESTART_FRAGMENT=1).
	 */
	void setInternalRestartBarriers(uint64_t helperSrcMask);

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
	// CL0 hole [26..27]: bitmask of bind points (0=gfx, 1=cmp, 2=rt) with >= 1 active DB set (+0 B).
	uint8_t _dbBoundBindPointMask = 0;
	static bool mvkAllocTestNoOOMSkip();
	bool shouldSkipOOMPass() const { return _oomSkipRestOfPass && !mvkAllocTestNoOOMSkip(); }
	bool shouldSkipOOMOrFailedRenderPass() const { return shouldSkipOOMPass() || _renderPassFailed; }
	void handleFailedMetalRenderPass(MVKCommandUse cmdUse, const char* reason,
									 uint32_t rtW, uint32_t rtH, uint32_t rtLayers,
									 uint32_t fbLayers, uint32_t samples, uint64_t tiles32,
									 uint8_t rpFlags, size_t rollbackConsumedTSCount);
	void handleFailedAuxRenderPass(MVKCommandUse cmdUse, const char* reason);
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

	/**
	 * Long-CB attribution: journals a mid-command-buffer vkCmdWaitEvents wait, positioned after
	 * the encoders journaled so far. Call BEFORE MVKEvent::encodeWait — an already-set event
	 * encodes no wait, and only the pre-encode read can tell the two apart.
	 */
	void journalEventWait(MVKEvent* mvkEvt);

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
	void endMetalRenderEncoding(bool isSubpassEnd = false);

	/**
	 * Tracks a completion handler attached to the active Metal command buffer, deferring
	 * the device's in-flight increment until submit/reset if encoding a prefilled CB.
	 */
	void beginAsyncCompletion() {
		if (_cmdBuffer && _cmdBuffer->isPrefillingMTLCommandBuffer(_mtlCmdBuffer)) {
			_cmdBuffer->addPrefillAsyncCompletion();
		} else {
			getDevice()->beginAsyncCompletion();
		}
	}

	/** Returns true when this encoder is prefilling a command buffer prior to vkQueueSubmit(). */
	bool isPrefillingCommandBuffer() const {
		return _cmdBuffer && _cmdBuffer->isPrefillingMTLCommandBuffer(_mtlCmdBuffer);
	}

	/** Returns true while this encoder is encoding a secondary command buffer. */
	bool isEncodingSecondary() const { return _isEncodingSecondary; }

	/** 
	 * Returns the current Metal compute encoder for the specified use,
	 * which determines the label assigned to the returned encoder.
	 *
	 * If the current encoder is a compute encoder, the compute state being tracked can
	 * optionally be marked dirty. Otherwise, if the current encoder is not a compute
	 * encoder, this function ends the current encoder before beginning compute encoding.
	 */
	id<MTLComputeCommandEncoder> getMTLComputeEncoder(MVKCommandUse cmdUse, bool allowConcurrentPrep = true);

	/** Returns a fence to bridge acceleration structure conversion dispatches to builds, lazily created per encoding. */
	id<MTLFence> getAccelConvertMTLFence();

	/** Clears the cached acceleration-structure convert fence pointer so the next conversion gets a fresh fence. */
	void resetAccelConvertMTLFence() { _accelConvertMTLFence = nil; }

	/**
	 * Returns a fence bridging the acceleration-structure encoder and the compute encoder in
	 * BOTH directions of serialization, lazily created per encoding. A staging
	 * structure and the buffer aliased over its placement heap are two Metal resources over one
	 * range, which automatic hazard tracking does not relate, and a placement heap is untracked
	 * by default besides — so the ordering is explicit or it does not exist.
	 */
	id<MTLFence> getAccelSerializeMTLFence();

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
    
    id<MTLAccelerationStructureCommandEncoder> getMTLAccelerationStructureEncoder(MVKCommandUse cmdUse); // Write proper comment above

	/**
	 * Defer one acceleration-structure inline-header copy (the one-threadgroup kernel that
	 * MVKCmdCopyAccelerationStructure would otherwise dispatch inline) to the next flush.
	 *
	 * WHY: the header kernel needs a COMPUTE encoder while the copy itself needs an
	 * ACCELERATION-STRUCTURE encoder, and Metal allows only one open encoder per command
	 * buffer — so dispatching it inline made getMTLComputeEncoder() call
	 * endCurrentMetalEncoding(), closing the AS encoder the very next copy has to reopen.
	 * N consecutive copies therefore cost 2N encoders, alternating A,C,A,C,...
	 * MEASURED in the earlier workload path-tracing capture: 21 compaction copies produced
	 * **42 encoders**, every one carrying an identical wait mask and update slot — i.e. the
	 * driver's own barrier tracker already said they were mutually independent. Each encoder
	 * boundary is a GPU pipeline flush.
	 *
	 * SAFETY: the header ranges live in rangeMTLBuffer(), which the AS copies never touch, so
	 * the deferred kernels are independent of the copies AND of each other. Both ranges stay
	 * bound through the accessor pair, so Metal still orders the flush against the builds that
	 * wrote the source table and against every later reader of the destination.
	 * The buffers and the instance capacity are resolved HERE, at record order, so the flush
	 * needs no MVKAccelerationStructure and can never observe a later host-side change.
	 */
	void deferASHeaderCopy(id<MTLBuffer> srcRangeBuff, NSUInteger srcRangeOfst,
						   id<MTLBuffer> dstRangeBuff, NSUInteger dstRangeOfst,
						   uint32_t dstInstanceCapacity);

	/** Emit every deferred inline-header copy into ONE compute encoder. Safe to call when none
	 *  are pending (it returns immediately), and re-entrant-safe: the compute encoder it opens
	 *  calls endCurrentMetalEncoding(), which calls back here. */
	void flushPendingASHeaderCopies();

	/** Whether deferred header kernels may share one compute encoder; see the definition. */
	bool asHeaderBatchingIsSound();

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

	/** Evaluates whether the current graphics draw requires a lazily compiled sampler-lowering pipeline twin. */
	MVKSamplerLoweringSlot prepareSamplerLoweringPipeline();

	/** Returns the active sampler-lowering variant slot for the current graphics draw. */
	MVKSamplerLoweringSlot drawSamplerLoweringSlot() const { return _drawSamplerLoweringSlot; }

	/** Returns per-command-buffer sampler-record gather/upload counters (for MVK_SAMPLER_TEST_OBS_GATHER). */
	MVKSamplerRecordStats& getSamplerRecordStats() { return _samplerRecordStats; }

	/** Returns latched revision-cache bypass flag for this encode pass. */
#if MVK_ENABLE_TEST_KNOBS
	bool samplerTestNoRevisionCache() const { return _samplerTestNoRevisionCache; }
#else
	constexpr bool samplerTestNoRevisionCache() const { return false; }
#endif

	/** Returns the graphics pipeline. */
	MVKGraphicsPipeline* getGraphicsPipeline() { return getVkGraphics()._pipeline; }

	/** Returns the compute pipeline. */
	MVKComputePipeline* getComputePipeline() { return getVkCompute()._pipeline; }

	/** Returns the Vulkan ray tracing encoder state. */
	const MVKVulkanRayTracingCommandEncoderState& getVkRayTracing() const { return _state.vkRayTracing(); }

	/** Returns the ray tracing pipeline. */
	MVKRayTracingPipeline* getRayTracingPipeline() { return getVkRayTracing()._pipeline; }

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

    /**
     * Get a temporary MTLBuffer that will be returned to a pool after the command buffer is finished.
     *
     * ⚠ INSTRUMENT — the last two parameters are NOT for callers. `__builtin_FILE` and
     * `__builtin_LINE()` in DEFAULT-ARGUMENT position are evaluated at the CALL SITE, so every one
     * of the ~101 consumers is attributed with no call-site edit at all. They are clang builtins;
     * `std::source_location` is C++20 and this project is CLANG_CXX_LANGUAGE_STANDARD = "c++17".
     * MEASURED, not assumed: a two-TU probe under Apple clang 21 in -std=c++17 reports the caller's
     * own file and line across a translation-unit boundary.
     *
     * They are UNUSED unless MVK_TEMPALLOC_OBS_FILE is set; what they cost unconditionally is two
     * register arguments per call. See the recorder block in MVKCommandBuffer.mm for why the
     * alternative (`__builtin_return_address(0)` symbolised offline) is worse under this project's
     * Release LTO.
     */
    const MVKMTLBufferAllocation* getTempMTLBuffer(NSUInteger length, bool isPrivate = false, bool isDedicated = false,
                                                   const char* siteFile = __builtin_FILE(),
                                                   int siteLine = __builtin_LINE(),
                                                   bool latchOnOOM = true);

    inline const MVKMTLBufferAllocation* tryGetTempMTLBuffer(NSUInteger length, bool isPrivate = false, bool isDedicated = false,
                                                             const char* siteFile = __builtin_FILE(),
                                                             int siteLine = __builtin_LINE()) {
        return getTempMTLBuffer(length, isPrivate, isDedicated, siteFile, siteLine, /*latchOnOOM=*/false);
    }

	/**
	 * Records that an encode-time temporary-buffer allocation was refused.
	 *
	 * Latches VK_ERROR_OUT_OF_DEVICE_MEMORY on the COMMAND BUFFER — never on the device, which is
	 * sticky and would poison the VkDevice for a per-submission, recoverable condition — and, when
	 * this happens inside a render pass, arms the pass-scoped encode skip.
	 */
	void noteEncodingOutOfMemory();

	/** pooled draw MTLIndirectCommandBuffers, returned to the pool when this command buffer completes. */
	id<MTLIndirectCommandBuffer> getTempMeshDrawsICB(uint32_t cmdCount);
	id<MTLIndirectCommandBuffer> getTempPlainDrawsICB(uint32_t cmdCount);

	/**
	 * Acquires pooled draw ICBs covering maxDrawCount in <= kMVKICBChunkCapacity chunks (K = 1..16).
	 * All-or-nothing: on failure at any chunk, previously acquired chunks are returned synchronously
	 * to _commandEncodingPool without queuing completion handlers.
	 */
	bool getTempDrawsICBs(uint32_t maxDrawCount, bool isMesh,
						  id<MTLIndirectCommandBuffer>* outICBs, uint32_t& outChunkCount);

	/**
	 * Count-observation instrument (MVK_COUNT_OBS_FILE, disappearing-objects triage):
	 * piggybacks a 4-byte GPU copy of an indirect-count draw's count word into a
	 * per-command-buffer shared buffer, inside the caller's current compute encoder,
	 * and logs all observed counts when the command buffer completes. The count is
	 * GPU-decided (engine culling output), so this is the only way to see it per frame.
	 * No-op unless the env var names a log file.
	 */
	void observeIndirectCount(id<MTLComputeCommandEncoder> mtlEncoder,
							  id<MTLBuffer> countBuf, VkDeviceSize countOfst,
							  uint32_t maxDrawCount, bool viaICB);

	/**
	 * returns true when MVK_COUNT_OBS_FILE is armed, and records a zero-max
	 * indirect-count draw without splitting an active render pass or dereferencing
	 * a MTLStorageModePrivate count buffer on CPU.
	 */
	bool isCountObsArmed() const;
	void observeZeroMaxIndirectCount(id<MTLBuffer> countBuf, VkDeviceSize countOfst);
	bool ensureCountObsBuffer(const char* obsPath);

	/**
	 * Argument-content observation instrument (MVK_ARG_OBS_FILE, disappearing-objects triage):
	 * for indirect-count draws at or above MVK_ARG_OBS_THRESHOLD, piggybacks a GPU snapshot of
	 * the count word plus the leading MVK_ARG_OBS_MAXBYTES of the app's argument buffer into a
	 * per-draw shared buffer, inside the caller's current compute encoder — the same data the
	 * clamp/ICB-encode kernel consumes. On completion, the first `count` argument blocks are
	 * XOR-folded per field lane (order-independent, so GPU compaction reorder does not alias
	 * as churn) and logged one line per command buffer. No-op unless the env var names a file.
	 */
	void observeIndirectArgs(id<MTLComputeCommandEncoder> mtlEncoder,
							 id<MTLBuffer> srcBuf, VkDeviceSize srcOfst,
							 uint32_t srcStride, uint32_t argWords,
							 id<MTLBuffer> countBuf, VkDeviceSize countOfst,
							 uint32_t maxDrawCount, bool viaICB);

	/**
	 * MVK_ARG_OBS_LATE late re-read arm: re-samples every armed indirect-count draw's count
	 * word and argument range from a fresh compute encoder that waits on — and then updates
	 * — every barrier stage's current fence, so the read is ordered after all producer work
	 * AND nothing encoded afterwards can race it.
	 *
	 * Called at every Metal encoder boundary (`atSessionEnd` false), which fills each armed
	 * slot's lateBuf once, at the earliest point that is provably after the producer; and
	 * again at the end of the encode session (`atSessionEnd` true), which fills endBuf, the
	 * contamination probe. No-op unless the arm is enabled and a slot is armed.
	 */
	void flushLateArgObservations(bool atSessionEnd);

	/**
	 * Depth-bounds usage tracking (MVK_DEPTHBOUNDS_OBS_FILE).
	 *
	 * We ADVERTISE `VkPhysicalDeviceFeatures::depthBounds` whenever
	 * `MVK_CONFIG_FORCE_DEPTH_BOUNDS` is set, but the Metal call is gated on
	 * `_metalFeatures.depthBoundsTest`, which is false below Apple10 — so on this hardware
	 * the test is advertised and then silently never performed. Skipping it lets MORE
	 * fragments through than the app asked for. If an application enables it on a pass that WRITES
	 * DEPTH, those extra fragments enter the depth buffer that builds next frame's HiZ
	 * pyramid, i.e. we would be feeding the engine's temporal occlusion loop ourselves.
	 * This census decides that, and is built to make a ZERO reading trustworthy.
	 *
	 * Called once per rasterization draw from `finalizeDrawState`, which every rasterizing
	 * path funnels through (direct/indexed/indirect/indirect-count/ICB/tessellation/
	 * emulated-GS/mesh/secondary replay). Deliberately NOT hooked in the encoder-state
	 * depth-bounds block: that block is itself gated on `_metalFeatures.depthBoundsTest`
	 * and would read zero here by construction.
	 *
	 * ⚠ Honest limits, because a zero is meant to KILL a hypothesis:
	 *  - Counts draw COMMANDS, not GPU draws: one `vkCmdDraw*Indirect` counts 1 even though
	 *    the ICB path may issue up to `maxDrawCount`.
	 *  - Multiview re-encodes per view, multiplying counts.
	 *  - Fires even when the pipeline failed to compile (over-counts, safe direction).
	 *  - A pipeline with neither depth nor stencil attachment format never records a static
	 *    enable (MVKPipeline.mm skips the whole depth-stencil copy), so the API-level count
	 *    is a lower bound. Correct per Vulkan — the test is skipped without an attachment.
	 *  - A zero proves no rasterizing draw in THIS capture had the test effectively enabled.
	 *  It does not prove an application never requests the feature, nor anything about other scenes.
	 *
	 * No-op unless the env var names a log file.
	 */
	void observeDepthBounds();

	/** Writes this command buffer's depth-bounds census line and resets the counters. */
	void flushDepthBoundsObservations();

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

	/**
	 * Depth-bounds census: record that the app SET a range / toggled the test.
	 *
	 * Hooked at ENCODE time, not at vkCmd record time: a command buffer that is recorded
	 * and never submitted is not usage, and a reusable one submitted twice is usage twice.
	 */
	void noteDepthBoundsSet() {
		if (mvkDepthBoundsObsPathIsSet()) { _dbObs.cmdBounds++; _dbObs.boundsSet = true; }
	}
	void noteDepthBoundsTestEnable(bool enable) {
		if (mvkDepthBoundsObsPathIsSet()) { (enable ? _dbObs.cmdEnT : _dbObs.cmdEnF)++; }
	}

	/**
	 * Producer attribution (MVK_PRODUCER_OBS_FILE, disappearing-objects triage).
	 *
	 * The defect is count-side — the engine publishes an indirect-draw count exceeding the
	 * records it wrote — but the count word is produced by an engine COMPUTE kernel that no
	 * draw-side instrument can name, and every arena is `MTLStorageModePrivate`, so the
	 * buffer has no identity to log except its GPU address. A differential audit of all 66
	 * atomic-add kernels found none that could write the two defective arenas, so the
	 * producer must be identified by observation rather than by reading shaders.
	 *
	 * Called after every app `vkCmdDispatch`: samples each watched count word into a
	 * per-command-buffer bank, tagged with the dispatching pipeline's shader hash. The
	 * dispatch after which the value first exceeds the arena's written fill IS the producer,
	 * and its hash names the `.spv`/`.metal` in the shader dump directly.
	 *
	 * ⚠ Self-arming from a PREVIOUS frame: the watch list is populated by
	 * `observeIndirectArgs` at draw time, which is necessarily after the producing dispatches
	 * in the same command buffer. The arenas are persistent allocations, so frame N's draw
	 * arms frame N+1's dispatches. Nothing is sampled until an arena has been seen once.
	 * No-op unless the env var names a log file.
	 */
	/** Record one compute dispatch against the journal entry of the encoder it was just encoded into. No-op unless MVK_PRESENT_OBS_FILE is armed. `groups` is ignored when `indirect` (the launch size is GPU-side). */
	void journalDispatch(uint64_t shaderHash, MTLSize groups, MTLSize threadsPerGroup, bool indirect);
	/** Record one ray-tracing pipeline launch against the journal entry of the encoder it was just encoded into (the X.r line). No-op unless MVK_PRESENT_OBS_FILE is armed. The size is ignored when `indirect`; the threadgroup shape never is. */
	void journalRTLaunch(MVKRayTracingPipeline* pipeline, uint32_t width, uint32_t height, uint32_t depth, MTLSize threadsPerGroup, bool indirect);
	/** Long-CB attribution: counts a Metal encoder opened into the active MTLCommandBuffer. See MVKCommandEncodingContext::noteMTLEncoderOpened. */
	void noteMTLEncoderOpened(MVKEncoderCountKind kind = kMVKEncoderCountOther) {
		if (_pEncodingContext) { _pEncodingContext->noteMTLEncoderOpened(kind); }
	}
	/** MoltenVK : records that the active MTLCommandBuffer may have accessed a SPARSE_ALIASED resource. */
	void noteSparseAliasResourceTouched() {
		if (_pEncodingContext) {
			_pEncodingContext->activeCBMayHaveTouchedSparseAlias = true;
			if (_mtlRenderEncoder) { _pEncodingContext->activeCBHasUnsplitSparseAliasWrite = true; }
		}
	}
	void noteBoundDescriptorSetsSparseAlias(VkPipelineBindPoint bindPoint, uint32_t firstSet, uint32_t setCount, MVKDescriptorSet*const* sets);
	void noteBoundPushDescriptorSparseAlias(VkPipelineBindPoint bindPoint, uint32_t set, bool hasSparseAlias);
	void noteBoundVertexBufferSparseAlias(uint32_t binding, bool isSparseAliased);
	void noteBoundIndexBufferSparseAlias(bool isSparseAliased);
	void noteBoundXfbBufferSparseAlias(uint32_t binding, bool isSparseAliased);
	bool hasSparseAliasedAttachment(bool conservative);
	void observeProducerDispatch(id<MTLComputeCommandEncoder> mtlEncoder, uint64_t shaderHash);

	/**
	 * Copy the bytes to a temporary MTLBuffer that will be returned to a pool after the command buffer is finished.
	 *
	 * ⚠ INSTRUMENT — the site parameters are here for the SAME reason they are on
	 * getTempMTLBuffer(), and this second copy of them is load-bearing rather than tidy. Without
	 * it, all 7 copyToTempMTLBufferAllocation requests are attributed to the funnel-internal
	 * getTempMTLBuffer() call inside this function's own body, and the four memcpy paths — the
	 * ones structurally guaranteed to exceed 4 KiB, because setVertexBytes / setFragmentBytes /
	 * setComputeBytes / bindImmediateData only reach here in the ELSE of a `length <=
	 * dynamicMTLBufferSize` (4 KiB) test — collapse into one row. That is the easiest way to get
	 * a wrong answer out of this instrument.
	 */
	const MVKMTLBufferAllocation* copyToTempMTLBufferAllocation(const void* bytes, NSUInteger length, bool isDedicated = false,
	                                                            const char* siteFile = __builtin_FILE(),
	                                                            int siteLine = __builtin_LINE());

    /** Returns the command encoding pool. */
    MVKCommandEncodingPool* getCommandEncodingPool();

	#pragma mark Barriers

	/** Encode waits in the current command encoder for the stage that corresponds to given use. */
	void encodeBarrierWaits(MVKCommandUse use);

	/** Update fences for the currently executing pipeline stage. */
	void encodeBarrierUpdates();

	/** Insert a new execution barrier */
	void setBarrier(uint64_t sourceStageMask, uint64_t destStageMask);

	/** Records that a barrier/subpass/event omitted ObjectMesh from broad dst flags while 0 mesh/GS pipelines existed. */
	void noteObjectMeshWaitsOmitted() {
		if (_pEncodingContext) { _pEncodingContext->fenceSlots.objectMeshWaitsOmitted = true; }
	}

	#pragma mark Compute-barrier consolidation (MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS)

	/**
	 * Evaluates whether one vkCmdPipelineBarrier may be folded into the live compute
	 * encoder instead of ending it (predicates consolidation predicates). The three
	 * per-barrier facts are computed by the caller, which is the only place that can see
	 * the barrier list; everything else is encoder state read here.
	 *
	 * Also accumulates the MVK_DEBUG_BARRIER_STATS histogram. Note the histogram's
	 * "eligible" tally deliberately EXCLUDES predicate (the knob), so a stats leg run with the
	 * knob OFF still answers "how many barriers WOULD consolidate" — which is the whole
	 * point of the initial go/no-go. The returned verdict does include predicate.
	 */
	static constexpr uint8_t kMVKPendingBarrierSrcActiveBit = 0x80u;
	static constexpr uint8_t kMVKPendingBarrierDstMask = static_cast<uint8_t>((1u << kMVKBarrierStageCount) - 1u);
	static_assert(kMVKBarrierStageCount == 6, "0x0000010101010101ull bitmask expects 6 barrier stages");
	static_assert((kMVKPendingBarrierDstMask & kMVKPendingBarrierSrcActiveBit) == 0u,
	              "pending-barrier dst mask must not collide with src-active bit");

	uint8_t pendingBarrierDstByte(int s) const {
		return static_cast<uint8_t>((_pendingBarrierDstBySrcPacked >> (s * 8)) & 0xFFu);
	}
	bool hasPendingBarriers() const {
		return _pendingBarrierDstBySrcPacked != 0ull;
	}
	bool hasPendingBarrierDstStage(MVKBarrierStage dst) const {
		static_assert(kMVKBarrierStageCount == 6, "0x0000010101010101ull bitmask expects 6 barrier stages");
		if (static_cast<uint32_t>(dst) >= kMVKBarrierStageCount) { return false; }
		static constexpr uint64_t kAllStageBytesMask = 0x0000010101010101ull;
		return (_pendingBarrierDstBySrcPacked & (kAllStageBytesMask << static_cast<uint32_t>(dst))) != 0ull;
	}
	uint32_t pendingBarrierNonRenderSrcMaskForDst(MVKBarrierStage dst) const {
		static constexpr MVKBarrierStage kNonRenderProds[3] = {
			kMVKBarrierStageCompute,
			kMVKBarrierStageCopy,
			kMVKBarrierStageAccelerationStructure,
		};
		const uint8_t dstBit = static_cast<uint8_t>(1u << dst);
		uint32_t mask = 0u;
		for (MVKBarrierStage prod : kNonRenderProds) {
			if ((pendingBarrierDstByte(prod) & dstBit) != 0u) {
				mask |= (1u << prod);
			}
		}
		return mask;
	}
	static inline void accumulateBarrierDstBySrc(uint64_t srcStages, uint64_t dstStages,
												 uint8_t dstBySrc[kMVKBarrierStageCount]) {
		const uint8_t dstBits = static_cast<uint8_t>(dstStages & kMVKPendingBarrierDstMask);
		for (int s = 0; s < kMVKBarrierStageCount; ++s) {
			if ((srcStages & (1ull << s)) != 0ull) {
				dstBySrc[s] |= static_cast<uint8_t>(kMVKPendingBarrierSrcActiveBit | dstBits);
			}
		}
	}
	static inline bool subsumedXStageTargetsComputeOrCopy(uint64_t activeInEnc, uint64_t totalDstStages,
														  const uint8_t dstBySrc[kMVKBarrierStageCount]) {
		uint8_t guardedDstBits = 0u;
		if (activeInEnc != 0ull) {
			for (int s = 0; s < kMVKBarrierStageCount; ++s) {
				if ((activeInEnc & (1ull << s)) != 0ull) {
					guardedDstBits |= static_cast<uint8_t>(dstBySrc[s] & kMVKPendingBarrierDstMask);
				}
			}
		} else {
			guardedDstBits = static_cast<uint8_t>(totalDstStages & kMVKPendingBarrierDstMask);
		}
		return (guardedDstBits & ((1u << kMVKBarrierStageCompute) | (1u << kMVKBarrierStageCopy))) != 0u;
	}
	void recordPendingBarrier(uint64_t srcStages, uint64_t dstStages) {
		const uint64_t dstByte = static_cast<uint64_t>(kMVKPendingBarrierSrcActiveBit | (dstStages & kMVKPendingBarrierDstMask));
		uint64_t src = srcStages & ((1ull << kMVKBarrierStageCount) - 1ull);
		while (src) {
			const int s = __builtin_ctzll(src);
			src &= (src - 1ull);
			_pendingBarrierDstBySrcPacked |= (dstByte << (s * 8));
		}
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
	uint64_t inEncoderComputeBarrierSrcMask() const;
	bool areXStageSourcesSubsumedByLiveCompute(uint64_t totalSrcStages,
											   const uint8_t dstBySrc[kMVKBarrierStageCount]) const;

	bool evalComputeBarrierConsolidation(bool typesEligible, bool hostFree, bool srcAllCompute,
										 uint64_t totalSrcStages, uint64_t totalDstStages,
										 const uint8_t dstBySrc[kMVKBarrierStageCount]);

	/** Records one barrier's source-stage bucket mask into the stats histogram. */
	void noteBarrierSrcMask(uint64_t srcStageMask);

	/**
	 * The predicate, kept only as the MVK_BARCONS_TEST_E7_PER_CB diagnostic: the
	 * legacy split path's compute->compute setBarrier() cleared the per-command-buffer flag.
	 */
	void noteLegacyComputeBarrier() { _unfencedPriorCompute = false; }
	bool hasUnfencedPriorCompute() const { return _unfencedPriorCompute; }

	/**
	 * The consolidation itself: emit the scoped memory barrier into the live compute
	 * encoder and accumulate the bucket masks whose fence-matrix setBarrier() will be
	 * synthesized when that encoder closes. Only call when
	 * evalComputeBarrierConsolidation() returned true.
	 */
	void consolidateComputeBarrier(MTLBarrierScope scope, uint64_t srcStages, uint64_t dstStages,
								   const uint8_t dstBySrc[kMVKBarrierStageCount]);

	/**
	 * MoltenVK : whether the LIVE compute encoder was OPENED MTLDispatchTypeConcurrent — the dispatch type
	 * recorded by getMTLComputeEncoder() when it created the encoder, cleared when the encoder ends; never inferred
	 * from the encoder's current use, which a relabelled reuse changes. Every MoltenVK-internal producer->consumer
	 * pair encoded into such an encoder needs its own memoryBarrierWithScope:.
	 */
	bool liveComputeEncoderIsConcurrent() { return _mtlComputeEncoder && _mtlComputeEncoderIsConcurrent; }
	bool hasLiveComputeEncoder() const { return _mtlComputeEncoder != nil; }
	bool hasLiveBlitEncoder() const { return _mtlBlitEncoder != nil; }
	uint32_t getLiveComputeEncoderStageMask() const { return _mtlComputeEncoderStageMask; }

	/**
	 * Evaluates whether an outside-render-pass barrier can be deferred
	 * onto an open MTLBlitCommandEncoder (copy-only stage mask, non-Copy dst, subsumed non-Copy
	 * sources).
	 */
	bool canDeferBlitEncoderBarrier(bool typesEligible, bool hostFree,
									uint64_t totalSrcStages, uint64_t totalDstStages,
									const uint8_t dstBySrc[kMVKBarrierStageCount]) const;

	/**
	 * Large-blit overlap guard (>= 2 MiB) — flushes an open blit
	 * encoder carrying deferred non-Copy-dst barriers before a large transfer so downstream
	 * consumers do not stall behind multi-megabyte blits.
	 */
	static constexpr uint64_t kMVKLargeBlitDeferFlushThresholdBytes = 2ull * 1024ull * 1024ull;
	void flushBlitEncoderIfPendingBarriersAndLarge(uint64_t transferBytes);

	/**
	 * MoltenVK : Scratch slice inside an encoder-cached temp MTLBuffer ring.
	 * `offset` includes `alloc->_offset` for binding / GPU-address calculation;
	 * `needsBarrier` is true when wrapping onto slot 0 inside the same concurrent
	 * compute encoder so all prior ring readers drain before overwriting slot 0.
	 */
	struct MVKRTScratchSlice {
		const MVKMTLBufferAllocation* alloc = nullptr;
		NSUInteger offset = 0;
		bool needsBarrier = false;
	};

	/** Acquire/reuse encoder-cached RT scratch buffers (32-slot compact IFB ring or Indirect2 shadow SBT). */
	MVKRTScratchSlice acquireRTCompactIFBBuffer(NSUInteger minBytes, id<MTLComputeCommandEncoder> mtlEncoder);
	const MVKMTLBufferAllocation* acquireRTShadowHitSBTInd2Buffer(NSUInteger minBytes, id<MTLComputeCommandEncoder> mtlEncoder);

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
	const MVKMTLBufferAllocation* acquireGSIndirectScratchBuffer(uint32_t slot, NSUInteger minBytes,
																 NSUInteger fallbackBytes = 0,
																 id<MTLComputeCommandEncoder> mtlEncoder = nil);

	/**
	 * MoltenVK : whether a MoltenVK-internal producer->consumer pair in the live compute encoder must be
	 * ordered by an explicit memoryBarrierWithScope: — true in a concurrent encoder. The indirect ray-tracing
	 * launch-size conversion and the MVK_PRODUCER_OBS_FILE sampler ask it. MVK_TEST_CONCURRENT_NO_INTERNAL_BARRIERS
	 * makes it false (the fault-injection check of diagnostic).
	 */
	bool needsInternalComputeBarrier() { return liveComputeEncoderIsConcurrent() && !concurrentTestNoInternalBarriers(); }

	/** MVK_TEST_CONCURRENT_NO_INTERNAL_BARRIERS (default off): drop the internal barriers above. getenv, read once. */
	static bool concurrentTestNoInternalBarriers();

	/** MVK_TEST_CONCURRENT_NO_SCOPE_WIDENING (default off): keep the derived scope of a consolidated app barrier in a
	 *  concurrent encoder instead of widening it to Buffers|Textures. getenv, read once. */
	static bool concurrentTestNoScopeWidening();

	/** MVK_BARCONS_TEST_E7_PER_CB (default off, the fault-injection check): predicate predicate reads the per-command-buffer
	 *  _unfencedPriorCompute instead of the Compute stage's fence dirty bit. getenv, read once. */
	static bool barConsTestE7PerCB();

	/** MVK_SPDEP_TEST_LATE_CLOSE (default off, the fault-injection check): setSubpass closes only the render encoder before the
	 *  subpass-dependency barriers, as before . getenv, read once. */
	static bool spdepTestLateClose();

	/** MVK_BARCONS_TEST_REUSE_LAST_STAGE (default off, the fault-injection check): a reused compute or blit encoder updates at close
	 *  only the barrier stage of its LAST use, as before . getenv, read once. */
	static bool reuseTestLastStage();

	/** MVK_SELFDEP_TEST_NO_RESTART_BARRIER (default off, the fault-injection check): an in-pass barrier that restarts the Metal render
	 *  pass records no fence-matrix barrier, as before . getenv, read once. */
	static bool selfDepTestNoRestartBarrier();

	/** MVK_PREFILL_TEST_NO_HANDOFF (default off, the fault-injection check): a prefilled command buffer, and a live one committed
	 *  ahead of a prefilled one, end with no fence handoff to index 0, as before . getenv, read once. */
	static bool prefillTestNoHandoff();

	/** Whether MVK_DEBUG_BARRIER_STATS is armed. Read via getenv, never getMVKConfig(). */
	static bool barrierStatsEnabled();

	/**
	 * Whether anything actually consumes a consolidation verdict right now. In the default
	 * configuration nothing does, and gathering the per-barrier facts costs a pass over the
	 * barrier list — so the caller skips that work entirely rather than adding cost to the
	 * very hot path this change exists to make cheaper.
	 */
	bool barrierConsolidationInstrumented() {
		return barrierStatsEnabled() || getMVKConfig().consolidateComputeBarriers ||
			   getMVKConfig().consolidateXStageBarriers;
	}

	/** Encode waits for a specific stage in given encoder. */
	void barrierWait(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages beforeStages);
	void barrierWait(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder);
	void barrierWait(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder);
	void barrierWait(MVKBarrierStage stage, id<MTLAccelerationStructureCommandEncoder> mtlEncoder);

	/** Encode update for a specific stage in given encoder. */
	void barrierUpdate(MVKBarrierStage stage, id<MTLRenderCommandEncoder> mtlEncoder, MTLRenderStages afterStages);
	void barrierUpdate(MVKBarrierStage stage, id<MTLBlitCommandEncoder> mtlEncoder);
	void barrierUpdate(MVKBarrierStage stage, id<MTLComputeCommandEncoder> mtlEncoder);
	void barrierUpdate(MVKBarrierStage stage, id<MTLAccelerationStructureCommandEncoder> mtlEncoder);

#pragma mark Transform feedback (VK_EXT_transform_feedback)

	/** Tracks transform-feedback state across a command encoding. */
	typedef struct MVKXfbEncoderState {
		MVKXfbMTLBufferBinding buffers[kMVKMaxTransformFeedbackBuffers];
		MVKXfbCounterMTLBufferBinding beginCounters[kMVKMaxTransformFeedbackBuffers];
		/**
		 * Bytes captured to each buffer since the active BeginTransformFeedback, i.e. where the
		 * next draw's capture starts within the bound capture window. Vulkan accumulates the
		 * capture across every draw between Begin and End, so this advances per draw and resets
		 * only at Begin. Valid only while !gpuCounters — once the running total depends on a
		 * GPU-side value, runningCounters is the live copy and this stops being advanced.
		 */
		VkDeviceSize capturedBytes[kMVKMaxTransformFeedbackBuffers] = {};
		/**
		 * The per-buffer running capture byte counters, held GPU-side as uint32[4] once a GPU-side
		 * value feeds them (a Begin resume counter). Null until promoteXfbCountersToGPU().
		 */
		const MVKMTLBufferAllocation* runningCounters = nullptr;
		/** The ulong[8] capture-parameter block cmdXfbBuildParams writes; reused across draws. */
		const MVKMTLBufferAllocation* paramsBuffer = nullptr;
		/** Whether runningCounters, rather than capturedBytes, holds the live running totals. */
		bool gpuCounters = false;
		/** Whether the next build-params dispatch must still fold in this Begin's resume counters. */
		bool needsCounterLoad = false;
		bool isActive = false;
		/**
		 * The active transform-feedback stream query's result slot: {primitivesWritten,
		 * primitivesNeeded} accumulated by cmdXfbBuildParams on each capture draw. Nil while no
		 * VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT query is active. Independent of isActive:
		 * the query may begin before BeginTransformFeedback and span several Begin/End windows —
		 * but only CAPTURE draws (inside a window, on an xfb pipeline) are counted, matching the
		 * extension's tie of both statistics to transform-feedback operation.
		 */
		id<MTLBuffer> queryResultsBuffer = nil;
		NSUInteger queryResultsOffset = 0;
		/**
		 * Transform feedback: the active stream query's vertex stream (vkCmdBeginQueryIndexedEXT
		 * index). Statistics count only that stream's primitives — its buffers bound the written
		 * min, and the draw's per-stream record count feeds the needed arithmetic.
		 */
		uint32_t queryStream = 0;
	} MVKXfbEncoderState;

	/**
	 * Binds transform-feedback capture buffers for a subsequent BeginTransformFeedback.
	 * Tier A slice 1 tracks this state only; the draw-time capture encode (slice 3) consumes it.
	 */
	void bindXfbBuffers(uint32_t firstBinding, uint32_t bindingCount, const MVKXfbMTLBufferBinding* pBindings);

	/** Marks transform feedback active and remembers the counter buffers whose counters are loaded. */
	void beginTransformFeedback(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters);

	/** Marks transform feedback inactive; counters are stored to the given counter buffers. */
	void endTransformFeedback(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters);

	/** Returns the transform-feedback encoder state (consumed, and advanced, by the capture encode). */
	MVKXfbEncoderState& getXfbState() { return _xfbState; }

	/**
	 * Moves the running capture byte counters from the CPU totals to a GPU buffer, so that a
	 * GPU-side value can feed them. No-op once promoted. Returns false (having reported) if the
	 * buffer could not be allocated.
	 */
	bool promoteXfbCountersToGPU();

	/**
	 * Encodes the dispatch that builds the capture-parameter block for one xfb draw from the
	 * GPU-side running counters, and advances them by drawBytes. `strides` gives each capture
	 * buffer's stride (null = no buffer captured to, e.g. the End-with-no-draws counter fold);
	 * a nonzero stride marks the buffers whose running total the window clamps and this draw
	 * advances — other buffers only carry any resume counter through untouched.
	 * While a transform-feedback stream query is active, the same dispatch accumulates the draw's
	 * primitive statistics; `queryVertsPerPrim` (0 = no query), `queryDrawVerts` (per-instance
	 * vertex count) and `queryInstanceCount` describe the draw for that arithmetic.
	 * Must be encoded BEFORE the draw's finalizeDrawState(), which rebinds the compute encoder for
	 * the capture shader. Returns false (having reported) if the dispatch could not be encoded.
	 */
	bool encodeXfbBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const VkDeviceSize* drawBytes,
							  const uint32_t* strides, uint32_t queryVertsPerPrim, uint32_t queryDrawVerts, uint32_t queryInstanceCount,
							  uint32_t queryStream = 0, const uint32_t* bufferStreams = nullptr);

	/**
	 * encodeXfbBuildParams' sibling for a capturing vkCmdDrawIndirectByteCountEXT draw, whose
	 * vertex count exists only GPU-side (the app counter). The cmdXfbByteCountBuildParams kernel
	 * derives it, writes the capture dispatch's indirect args (stage-in region + threadgroups,
	 * clamped to budgetVerts) into capArgsBuff (9 uint32s), and performs the standard
	 * counter/window/query bookkeeping with drawBytes computed GPU-side. Same encode-ordering
	 * contract as encodeXfbBuildParams.
	 */
	bool encodeXfbByteCountBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const uint32_t* strides,
									   uint32_t queryVertsPerPrim, uint32_t queryInstanceCount,
									   id<MTLBuffer> drawCounterBuff, NSUInteger drawCounterBuffOffset,
									   uint32_t counterOffset, uint32_t vertexStride,
									   uint32_t instanceCount, uint32_t firstInstance,
									   uint32_t budgetVerts, uint32_t threadExecWidth,
									   const MVKMTLBufferAllocation* capArgsBuff);

	/**
	 * encodeXfbByteCountBuildParams' general-indirect sibling for one capturing
	 * vkCmdDrawIndirect(/Count) draw on a plain xfb pipeline: the cmdXfbIndirectBuildParams kernel
	 * reads the draw's VkDrawIndirectCommand at uint index `argBase` into `drawArgsBuff`, writes the
	 * capture dispatch's indirect args (stage-in region at the draw's own origin + threadgroups,
	 * the vertex × instance product clamped to budgetRecs) into capArgsBuff (9 uint32s), and
	 * performs the standard counter/window/query bookkeeping with drawBytes computed GPU-side.
	 * A zeroed argument block (an indirect-count draw past the count) is a GPU-encoded no-op.
	 * Same encode-ordering contract as encodeXfbBuildParams.
	 */
	bool encodeXfbIndirectBuildParams(id<MTLComputeCommandEncoder> mtlEncoder, const uint32_t* strides,
									  uint32_t queryVertsPerPrim,
									  id<MTLBuffer> drawArgsBuff, NSUInteger drawArgsBuffOffset, uint32_t argBase,
									  uint32_t budgetRecs, uint32_t threadExecWidth,
									  const MVKMTLBufferAllocation* capArgsBuff);

	/**
	 *  GPU-driven GS transform-feedback parameter/counter/query builder for indirect
	 * and restart-enabled GS-XFB draws (static-emit and dynamic-emit). Reads GPU-written
	 * GSMeshDrawParams::primCount and meshArgs.threadgroupsPerGrid[1] (instanceCount).
	 */
	bool encodeXfbGSIndirectBuildParams(id<MTLComputeCommandEncoder> mtlEncoder,
										MVKGraphicsPipeline* pipeline,
										id<MTLBuffer> meshParamsBuff, NSUInteger meshParamsOffset,
										id<MTLBuffer> meshArgsBuff, NSUInteger meshArgsOffset,
										const MVKMTLBufferAllocation* dynScanParamsBuff,
										const MVKMTLBufferAllocation* dynCompactParamsBuff,
										uint32_t maxDynThreads);

	/** Encodes the dispatch storing the running counters back to an End's counter buffers. */
	void encodeXfbStoreCounters(uint32_t firstCounterBuffer, uint32_t counterBufferCount, const MVKXfbCounterMTLBufferBinding* pCounters);

	/** Marks a transform-feedback stream query active, accumulating into the given pool's slot. */
	void beginXfbStreamQuery(MVKTransformFeedbackQueryPool* pQueryPool, uint32_t query);

	/** Marks the transform-feedback stream query inactive. */
	void endXfbStreamQuery();

	/**
	 * Transform feedback: stages the stream index the NEXT beginXfbStreamQuery consumes
	 * (vkCmdBeginQueryIndexedEXT's index — the query-pool begin hook's signature cannot carry it).
	 * MVKCmdBeginQuery sets this unconditionally (0 for plain vkCmdBeginQuery), so it never goes stale.
	 */
	void setXfbQueryStream(uint32_t stream) { _xfbPendingQueryStream = stream; }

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
	static_assert(sizeof(MVKHoistedCountDraw) == 96, "MVKHoistedCountDraw grew past 96B tail padding");

	/** Appends chunks 2..chunkCount-1 to lazy overflow storage and sets h.overflowOffset. */
	void setHoistedOverflowICBs(MVKHoistedCountDraw& h, const id<MTLIndirectCommandBuffer>* icbs, uint32_t chunkCount);

	/** Returns chunk chunkIdx's ICB (inline for 0..1, *_hoistedOverflowICBs for 2..chunkCount-1). */
	id<MTLIndirectCommandBuffer> getHoistedCountDrawICB(const MVKHoistedCountDraw& h, uint32_t chunkIdx) const;

	/**
	 * Returns the hoisted prep planned for cmd in the current render subpass and marks it consumed,
	 * or nullptr when the draw was not planned (it then takes the per-draw path). Draws encode in
	 * chain order, so this is a cursor walk, not a search.
	 */
	MVKHoistedCountDraw* takeHoistedCountDraw(MVKCommand* cmd);

	/** Discards any planned prep (subpass begin, pass end, encode-session begin). */
	void resetHoistedCountDraws() {
		_hoistedCountDraws.clear();
		_hoistedCountDrawCursor = 0;
		if (_hoistedOverflowICBs) { _hoistedOverflowICBs->clear(); }
	}

	/** Appends a planned prep entry (mvkPlanIndirectCountPrep). */
	MVKHoistedCountDraw& addHoistedCountDraw() { _hoistedCountDraws.emplace_back(); return _hoistedCountDraws.back(); }

	/** The plan for the current subpass, in chain order. */
	MVKArrayRef<MVKHoistedCountDraw> getHoistedCountDraws() { return _hoistedCountDraws.contents(); }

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
	MVKHoistedGSDraw& addHoistedGSDraw();
	MVKHoistedGSDraw* takeHoistedGSDraw(const MVKCommand* cmd);
	void resetHoistedGSDraws();
	bool isForceFullStateReissueArmed() const;

	/**
	 * Defers unsplit in-pass barrier (srcMask, dstMask) pairs recorded while
	 * _mtlRenderEncoder is active so a subsequent mid-pass restartInternalMetalRenderPass()
	 * replays them after closing the prior render encoder and before opening the next one.
	 */
	void deferInPassBarrierPair(uint64_t srcMask, uint64_t dstMask);
	void drainDeferredInPassBarrierPairs();
	void clearDeferredInPassBarrierPairs();

	/** Secondary-CB execution lookahead context (0 B inline bloat via DeferredEncodeState + padding). */
	MVKCommand* getOuterPrimaryEncodeCmd() const { return _pDeferredEncodeState ? _pDeferredEncodeState->outerPrimaryEncodeCmd : nullptr; }
	bool remainingSecondaryCBsMayHaveObjectMesh() const { return _remainingSecondaryCBsMayHaveObjectMesh; }
	void setSecondaryExecutionContext(MVKCommand* outerPrimaryCmd, bool remainingMayHaveObjectMesh);
	void restoreSecondaryExecutionContext(MVKCommand* prevOuterPrimaryCmd, bool prevRemaining);

#pragma mark Queries

    /** Begins an occlusion query. */
    void beginOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query, VkQueryControlFlags flags);

    /** Ends the current occlusion query. */
    void endOcclusionQuery(MVKOcclusionQueryPool* pQueryPool, uint32_t query);

    /** Marks a timestamp for the specified query at the given Vulkan pipeline stage. */
    void markTimestamp(MVKTimestampQueryPool* pQueryPool, uint32_t query, VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    /** Records whether the active Metal render encoder actually executed vertex or object/mesh draws. */
    void noteRenderVertexWork() { _mtlRenderEncoderHasVertexWork = true; }
    void noteRenderObjectMeshWork() { _mtlRenderEncoderHasObjectMeshWork = true; }

    /** Flushes any pending stage-timestamp samples whose start could not attach to a following Metal pass. */
    void flushPendingStageTimestamps();
    void attachStageTimestampsToRenderPassDescriptor(MTLRenderPassDescriptor* mtlRPDesc, bool canLookAheadEnd);
	void planSubpassMemorylessMaterialization(MVKCommand* subpassCmd, VkSubpassContents subpassContents);
	bool initialRenderStateMayRestartMetalRenderPass(VkSampleCountFlagBits rpSamples, bool subpassStartsWithBindGfxPipe);
	bool commandMayRestartMetalRenderPass(const MVKCommand* cmd, VkSampleCountFlagBits rpSamples,
										  bool subpassHasInputOverlap, bool forTimestampLookAhead);
	bool doesSubpassRangeMayRestartMetalRenderPass(MVKCommand* startCmd, VkSampleCountFlagBits rpSamples,
												   bool subpassHasInputOverlap, uint32_t depth,
												   MVKCommand* coalescedEndCmd = nullptr,
												   uint32_t inGroupNextSubpassRemaining = 0u);
    static bool occupancyTestUint8StageCopy();
    static bool occupancyTestSerializeRestartFragment();
    void encodeSparseResourceStateBarrier(id<MTLCommandEncoder> mtlEnc, uint32_t kindIdx);
    void beginRawRenderPassBarriers(id<MTLRenderCommandEncoder> mtlRendEnc, MVKBarrierStage stage = kMVKBarrierStageCopy);
    void endRawRenderPassBarriers(id<MTLRenderCommandEncoder> mtlRendEnc, MTLRenderPassDescriptor* mtlRPDesc = nil, MVKBarrierStage stage = kMVKBarrierStageCopy);

    /** Marks a range of acceleration structure property queries as activated. */
    void markAccelerationStructureQueries(MVKQueryPool* pQueryPool, uint32_t firstQuery, uint32_t queryCount);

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

	/** Bind/encode-time deferred swapchain descriptor staging & resolution caches (lazy inside DeferredEncodeState). */
	const MVKStagedSwapchainDescriptorSet* getOrStageSwapchainMetal3Set(const MVKDescriptorSet* set, const MVKDescriptorSetSamplerRecords* sr);
	int32_t getOrResolveSwapchainOffSet(const MVKDescriptorSet* set, const MVKDescriptorSetSamplerRecords* sr);
	inline const MVKResolvedOffSwapchainSet* getResolvedOffSwapchainSetAt(int32_t idx) const;
	void setPushSwapchainTexEntries(uint32_t bindPointIdx, MVKSmallVector<MVKResolvedSwapchainTex, 2>&& entries);
	inline const MVKSmallVector<MVKResolvedSwapchainTex, 2>* getPushSwapchainTexEntries(uint32_t bindPointIdx) const;
	inline void clearPushSwapchainTexEntries(uint32_t bindPointIdx);
	inline void clearStagedSwapchainSets();

	/** MoltenVK (MetalFX): encapsulated command-encoder hooks for MetalFX upscaling. */
	id<MTLComputeCommandEncoder> beginMetalFXInternalComputeEncoding();
	void endMetalFXInternalComputeEncoding();
	bool encodeMetalFXSpanBegin(bool anySparseBound, MVKMetalFXSpanContext& outSpanCtx, bool& outUnsignaledFenceError);
	void encodeMetalFXSpanEnd(const MVKMetalFXSpanContext& spanCtx);
	void encodeMetalFXProxyBlit(id<MTLTexture> srcProxy, id<MTLTexture> dstOut,
	                            uint32_t width, uint32_t height,
	                            uint32_t dstOffX, uint32_t dstOffY);
	void reportMetalFXEncodeError(VkResult res, const char* msg);
	bool hasMetalFXCommandSubmission() const { return _cmdSubmission != nullptr; }
	const void* getMetalFXQueueKey() const {
		return (_pEncodingContext && _pEncodingContext->mvkQueue) ? (const void*)_pEncodingContext->mvkQueue : nullptr;
	}
	void retainMetalFXScalerForCB(MVKMetalFXScalerEntry* entry);
	void retainMetalFXScratchForCB(MVKMetalFXScratchEntry* entry);
	void transferRetainedMetalFXTexture(id<MTLTexture> retainedTex);
	inline void flushRetainedMetalFXState();

	/** Fence for synchronizing stage GPU counter sampling, resolving, and copying. */
	id<MTLFence> getStageCountersMTLFence();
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

	/** Active sampler-lowering slot for the current graphics draw. */
	MVKSamplerLoweringSlot _drawSamplerLoweringSlot = MVKSamplerLoweringSlot::Primary;

	/** Per-command-buffer sampler-record gather telemetry (SRSTAT). */
	MVKSamplerRecordStats _samplerRecordStats = {};

	/** Latched once per beginEncoding() to avoid per-draw getenv() in gatherSamplerRecords. */
#if MVK_ENABLE_TEST_KNOBS
	bool _samplerTestNoRevisionCache = false;
#else
	[[maybe_unused]] uint8_t _samplerTestNoRevisionCachePad = 0;
#endif

#pragma mark Construction

	MVKCommandEncoder(MVKCommandBuffer* cmdBuffer,
					  MVKPrefillMetalCommandBuffersStyle prefillStyle = MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_NO_PREFILL);

	~MVKCommandEncoder() override;

protected:
	// Count-observation instrument state: the shared MTLBuffer receiving GPU count copies
	// and the CPU-side per-slot maxDrawCounts. Heap-owned so the completed handler can
	// outlive this encoder; reset to null after the handler is registered.
	id<MTLBuffer> _countObsBuf = nil;
	std::vector<uint32_t>* _countObsMax = nullptr;
	// Producer attribution (MVK_PRODUCER_OBS_FILE): one sample of each watched count word
	// after each app dispatch, tagged with that dispatch's shader hash.
	id<MTLBuffer> _prodObsBuf = nil;
	std::vector<uint64_t>* _prodObsTag = nullptr;
	uint32_t _prodObsDispatchOrdinal = 0;

	// Full-state-reissue chaos knob (MVK_FORCE_FULL_STATE_REISSUE): finalize calls since
	// the last forced reissue. See the knob comment above finalizeDrawState in the .mm.
	uint32_t _forceReissueTick = 0;
	bool shouldForceFullStateReissue();

	// Depth-bounds census (MVK_DEPTHBOUNDS_OBS_FILE). Per-encoder and single-threaded by
	// construction, so plain members — no atomics on the per-draw path, which matters
	// because the phenomenon under study is a temporal loop that a timing perturbation
	// would itself disturb.
	struct MVKDepthBoundsObs {
		uint64_t draws = 0;			// rasterization draws seen
		uint64_t dbOn = 0;			// ... with the bounds test effectively enabled
		uint64_t dbNT = 0;			// ... and a NON-TRIVIAL range (can actually reject)
		uint64_t dbNTdw = 0;		// ... and depth writes enabled   <- THE VERDICT
		uint64_t dbNTsw = 0;		// ... and stencil writes enabled (one hop from HiZ)
		uint64_t boundsUnset = 0;	// enabled while no range was ever set (see below)
		uint64_t cmdBounds = 0;		// vkCmdSetDepthBounds calls encoded
		uint64_t cmdEnT = 0, cmdEnF = 0;	// vkCmdSetDepthBoundsTestEnable true/false
		bool boundsSet = false;		// ⚠ MVKDepthBounds defaults to (0,0), NOT (0,1), so an
									// unset dynamic range looks "non-trivial" and would
									// manufacture a false ALIVE. This bit separates them.
		bool any() const { return draws || cmdBounds || cmdEnT || cmdEnF; }
	};
	MVKDepthBoundsObs _dbObs;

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

    void addActivatedQueries(MVKQueryPool* pQueryPool, uint32_t query, uint32_t queryCount);
    void finishQueries();
	inline void flushPendingQueryHostCopies();
	void flushPendingQueryHostCopiesSlow();
	void flushRetainedIOSurfaceTexturesSlow();
	void clearPushSwapchainTexEntriesSlow(uint32_t bindPointIdx);
	void clearStagedSwapchainSetsSlow();
	void flushRetainedMetalFXStateSlow();
	inline void flushRetainedEmbeddedSlices();
	void flushRetainedEmbeddedSlicesSlow();
	void retainEmbeddedSamplerSliceForCB(MVKEmbeddedSamplerSlice* slice);
	void maybeDeleteDeferredEncodeState();
	uint32_t planCoalescedDynamicRenderingChain(const MVKCmdBeginRenderingBase* p1,
												VkRenderingInfo& mergedInfo,
												VkRenderingAttachmentInfo mergedColorAtts[kMVKMaxColorAttachmentCount],
												VkRenderingAttachmentInfo& mergedDepthAtt,
												VkRenderingAttachmentInfo& mergedStencilAtt,
												MVKCommand*& outCoalescedEndCmd,
												bool& outAnyHoistCandidate,
												bool& outDisableEndTimestampLookAhead);
	void setSubpass(MVKCommand* passCmd, VkSubpassContents subpassContents, uint32_t subpassIndex, MVKCommandUse cmdUse);
	void encodeFusedNextSubpass(MVKCommand* subpassCmd, VkSubpassContents subpassContents, uint32_t subpassIndex);
	void syncSubpassEncoderModeFast();
	void syncSubpassEncoderModeForBoundPipelineSlow(MVKGraphicsPipeline* gp);
	void clearRenderArea(MVKCommandUse cmdUse);
	bool hasMoreMultiviewPasses();
	void beginNextMultiviewPass();
	void encodeCommandsImpl(MVKCommand* command);
	void encodeGPUCounterSample(MVKGPUCounterQueryPool* mvkQryPool, uint32_t sampleIndex, MVKCounterSamplingFlags samplingPoints);
	void encodeTimestampStageCounterSamples();
	bool timestampTestForceStagePassFallback() const { return _device->isTimestampTestForceStagePassFallback(); }
	MTLRenderStages getPreFragmentMTLRenderStages() const {
		return getPhysicalDevice()->supportsMeshShaders()
			? (MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh)
			: MTLRenderStageVertex;
	}
	void waitPendingStageCountersFence(id<MTLRenderCommandEncoder> mtlRendEnc);
	void waitPendingStageCountersFence(id<MTLComputeCommandEncoder> mtlCompEnc);
	void waitPendingStageCountersFence(id<MTLBlitCommandEncoder> mtlBlitEnc);
	void waitPendingStageCountersFence(id<MTLAccelerationStructureCommandEncoder> mtlASEnc);
	// Apple Silicon AGX exposes 4 sampleBufferAttachments[] slots per pass descriptor for distinct
	// MTLCounterSet types, NOT multiple timestamp buffers: attaching >= 2 distinct timestamp
	// MTLCounterSampleBuffers to one pass silently leaves all earlier buffers at 0 even under
	// MTL_DEBUG_LAYER=1. Cap timestamp pass
	// attachments to 1 distinct MTLCounterSampleBuffer per pass (same-pool start+end share slot 0).
	static constexpr NSUInteger kMVKTimestampAttachmentSlotCount = 1;
	template <typename TPassDesc>
	void attachStageTimestampsToPassDescriptor(TPassDesc* mtlPassDesc, MVKBarrierStage passStage, char encKind = 'C', MTLDispatchType dispatchType = MTLDispatchTypeSerial, MVKCommandUse openUse = kMVKCommandUseNone);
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
	MVKXfbEncoderState _xfbState;
	uint32_t _xfbPendingQueryStream = 0;	/**< Transform feedback: staged vkCmdBeginQueryIndexedEXT index. */
	MVKCommand* _lastMultiviewPassCmd;
	MVKCommand* _currentEncodeCmd = nullptr;
    MVKActivatedQueries* _pActivatedQueries;
	MVKSmallVector<GPUCounterQuery, 16> _timestampStageCounterQueries;
	MVKSmallVector<GPUCounterQuery, 8> _pendingStartTimestamps;
	MVKSmallVector<ConsumedTimestampSample, 8> _consumedLookAheadTimestamps;
	bool _mtlRenderEncoderHasVertexWork = false;
	bool _mtlRenderEncoderHasObjectMeshWork = false;
	// The predicate, kept only as the MVK_BARCONS_TEST_E7_PER_CB diagnostic (packed in 2B alignment hole before _encoderWaitedStagesMask -> +0 B).
	bool _unfencedPriorCompute = false;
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
	// Lazily allocated, like _pActivatedQueries above: deferred copies are rare, and this
	// object is constructed for every command buffer encode, so it is not grown inline.
public:
	// Descriptor buffer state (VK_EXT_descriptor_buffer).
	// Heap-allocated lazily inside DeferredEncodeState so sizeof(MVKCommandEncoder) remains 18008 B (+0 B).
	struct MVKDescriptorBufferEncoderState {
		static constexpr uint32_t kMaxBoundBuffers = 32;
		static constexpr uint32_t kBindPointCount = 3;
		static constexpr size_t kUsageStageCount = static_cast<size_t>(MVKResourceUsageStages::Count);
		struct BufferBinding {
			id<MTLBuffer> mtlBuffer = nil;
			VkDeviceSize offset = 0;
		};
		struct SetEntry {
			id<MTLBuffer> mtlBuffer = nil;
			VkDeviceSize offset = 0;
		};
		BufferBinding boundBuffers[kMaxBoundBuffers] = {};
		SetEntry sets[kBindPointCount][kMVKMaxDescriptorSetCount] = {};
		MVKEmbeddedSamplerSlice* boundEmbeddedSlices[kBindPointCount][kMVKMaxDescriptorSetCount] = {};
		uint8_t setMasks[kBindPointCount] = {};
		uint8_t embeddedSetMasks[kBindPointCount] = {};
		uint32_t boundBufferCount = 0;
		id<MTLCommandEncoder> lastDBIOSurfEnc = nil;
		uint64_t lastDBIOSurfGen[kUsageStageCount] = {};

		~MVKDescriptorBufferEncoderState() {
			releaseBoundEmbeddedSlices();
		}
		void releaseBoundEmbeddedSlices() {
			for (uint32_t bp = 0; bp < kBindPointCount; bp++) {
				for (uint32_t s = 0; s < kMVKMaxDescriptorSetCount; s++) {
					if (MVKEmbeddedSamplerSlice* slice = boundEmbeddedSlices[bp][s]) {
						boundEmbeddedSlices[bp][s] = nullptr;
						slice->release();
					}
				}
			}
		}
		void clearIOSurfaceDedup() {
			lastDBIOSurfEnc = nil;
			memset(lastDBIOSurfGen, 0, sizeof(lastDBIOSurfGen));
		}
		void resetBindings() {
			releaseBoundEmbeddedSlices();
			memset(setMasks, 0, sizeof(setMasks));
			memset(embeddedSetMasks, 0, sizeof(embeddedSetMasks));
			memset(sets, 0, sizeof(sets));
			clearIOSurfaceDedup();
		}
	};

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
		MVKMetalFXCBRetainedState* retainedMetalFXState = nullptr;
		MVKDescriptorBufferEncoderState* dbState = nullptr;
		MVKSmallVector<MVKEmbeddedSamplerSlice*, 4>* retainedEmbeddedSlices = nullptr;
		MVKSmallVector<MVKStagedSwapchainDescriptorSet, 4>* stagedSwapchainSets = nullptr;
		MVKSmallVector<MVKResolvedOffSwapchainSet, 4>* resolvedOffSwapchainSets = nullptr;
		std::array<MVKSmallVector<MVKResolvedSwapchainTex, 2>, 3>* pushSwapchainTexEntries = nullptr;
		MVKSmallVector<id<MTLTexture>, 4>* evictedSwapchainTextures = nullptr;

		inline bool hasSwapchainEncodeCaches() const {
			return stagedSwapchainSets != nullptr ||
			       resolvedOffSwapchainSets != nullptr ||
			       pushSwapchainTexEntries != nullptr ||
			       evictedSwapchainTextures != nullptr;
		}
	};
	DeferredEncodeState* _pDeferredEncodeState = nullptr;
	void clearGSIndirectScratchBuffers();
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
	bool _flushingASHeaderCopies = false;
	bool _isEncodingSecondary = false;
	MVKCommandUse _mtlAccelerationStructureEncoderUse;
	bool _isRenderingEntireAttachment;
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
	const MVKMTLBufferAllocation* _rtCompactIFBBuf = nullptr;
	id<MTLComputeCommandEncoder> _rtCompactIFBLastEncoder = nil;
	const MVKMTLBufferAllocation* _rtShadowHitSBTInd2Buf = nullptr;
	id<MTLComputeCommandEncoder> _rtShadowHitSBTInd2LastEncoder = nil;
	MVKCommandUse _mtlComputeEncoderUse;
	bool _mtlComputeEncoderIsConcurrent = false;	/**< MoltenVK : the live compute encoder was opened MTLDispatchTypeConcurrent. */
	bool _computeEncoderHasInlinedQueryReset = false;	/**< MoltenVK : at least one vkCmdResetQueryPool has been inlined into the live compute encoder. */
	bool _computeEncoderRelabeledForInlineReset = false;	/**< MoltenVK : live compute encoder label is vkCmdResetQueryPool or vkCmdCopyBuffer; next dispatch restores label + journal entry. */
	uint32_t _mtlComputeEncoderStageMask = 0;		/**< MoltenVK : 1 << barrier stage of EVERY use the live compute encoder served; all are updated at close. */
	MVKCommandUse _mtlBlitEncoderUse;
	bool _computeEncoderHasInlinedCopy = false;		/**< MoltenVK : at least one vkCmdCopyBuffer has been inlined into the live compute encoder (packed in _mtlBlitEncoderUse padding hole). */
	bool _subpassMayHaveObjectMeshWork = false;		/**< MoltenVK : true if current Metal render pass may run Object/Mesh or GS->Mesh draws (packed in _mtlBlitEncoderUse padding hole). */
	// Pending in-encoder Copy-stage MTLBarrierScope bits (Buffers | Textures)
	// deferred from consolidated compute barriers that targeted Copy without emitting a scope barrier
	// (packed in 1B alignment hole before _mtlBlitEncoderStageMask -> same cache line, +0 B).
	static_assert((MTLBarrierScopeBuffers | MTLBarrierScopeTextures) <= 0xFFu,
	              "MTLBarrierScope copy bits fit in uint8_t");
	uint8_t _pendingInEncoderCopyBarrierScope = 0;
	uint32_t _mtlBlitEncoderStageMask = 0;			/**< MoltenVK : the same for the live blit encoder. */
	std::vector<id<MTLIndirectCommandBuffer>>* _hoistedOverflowICBs = nullptr;	/**< Lazy overflow for hoisted draws with chunkCount > 2. */

	// Compute-barrier consolidation (per-source pending barriers).
	// O(1) packed 6-byte bitfield (bytes 0..5 = per-source dst stage mask; bit 7 = src active,
	// bits 0..5 = dst stages; bytes 6..7 always 0). Synthesized via flushPendingBarriers() on close.
	// sizeof(MVKCommandEncoder) remains 18008 B (+0 B).
	uint64_t _pendingBarrierDstBySrcPacked = 0;

	// MVK_DEBUG_BARRIER_STATS histogram, emitted once per command-buffer encode pass.
	// inelig[] is indexed 0..8 for predicates predicate..predicate and is counted INDEPENDENTLY per
	// predicate (not first-failure), so the counts may sum to more than bar - elig; that is
	// what makes "which predicate actually blocks this game" readable rather than masked by
	// whichever test happens to run first.
	//
	// v2 (added after the earlier initial profiling, whose three instrument gaps are recorded
	// in profiling):
	//  - comboHist[]: per INELIGIBLE command, the exact failure SET as a bitmask over
	//    predicates 5..10 (bit 0 = first dynamic predicate; earlier ones are constant inside the argbuf branch).
	//    The independent inelig[] counts could bound but not answer "what does relaxing compute-only source
	//    alone buy" — combo[bit4 only] is that answer, directly.
	//  - srcE9onlyHist[]: source-mask histogram restricted to commands whose failure set is
	//    exactly {predicate} — the masks the extension must admit to convert them.
	//  - The report line carries pid (several processes write one stderr capture), pres=
	//    (the unconditional present counter — the frame denominator the initial leg lacked)
	//    and dev= (DXVK/vkd3d can hold their own VkDevice in the same process; same
	//    attribution rationale as flushDepthBoundsObservations).
	struct MVKBarrierStats {
		uint32_t computeEncoderOpens = 0;
		uint32_t barriers = 0;
		uint32_t eligible = 0;
		uint32_t inelig[9] = {};
		uint32_t srcMaskHist[1 << kMVKBarrierStageCount] = {};
		uint32_t comboHist[1 << 6] = {};
		uint32_t srcE9onlyHist[1 << kMVKBarrierStageCount] = {};
	};
	MVKBarrierStats _barrierStats;
	MVKSmallVector<uint64_t, 8> _barrierStatsCmdSrcMasks;	// src masks of the command being evaluated
	void reportBarrierStats();

	// Indirect-count draw prep hoist: the current subpass's plan (see MVKHoistedCountDraw).
	MVKSmallVector<MVKHoistedCountDraw, 8> _hoistedCountDraws;
	uint32_t _hoistedCountDrawCursor = 0;
	// Uses [18020..18024) tail padding so sizeof(MVKCommandEncoder) remains unchanged.
	uint16_t _rtCompactIFBRingCursor = 0;
	uint16_t _rtCompactIFBRingCap = 0;

	// Long-CB attribution: journal one opened/re-purposed encoder (see MVKEncoderJournalEntry).
	void journalEncoder(char kind, MVKCommandUse cmdUse);
	void journalEncoderClose();	// rewrites the closing encoder's update slots after the rotation

public:
	/** Returns the per-bind-point index [0..2] for descriptor-buffer tracking, or ~0u if unsupported. */
	static constexpr uint32_t descriptorBufferBindPointIndex(VkPipelineBindPoint bindPoint) {
		switch (bindPoint) {
			case VK_PIPELINE_BIND_POINT_GRAPHICS:        return 0u;
			case VK_PIPELINE_BIND_POINT_COMPUTE:         return 1u;
			case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: return 2u;
			default:                                     return ~0u;
		}
	}

	/** Returns whether any descriptor-buffer set is bound on any bind point (1 CL0 byte load). */
	bool hasAnyDescriptorBufferSet() const { return _dbBoundBindPointMask != 0u; }

	/** Returns whether any descriptor buffer or descriptor-buffer set is bound on this encoder (CB-scoped). */
	bool hasBoundDescriptorBuffers() const {
		return _dbBoundBindPointMask != 0u ||
		       (_pDeferredEncodeState && _pDeferredEncodeState->dbState && _pDeferredEncodeState->dbState->boundBufferCount != 0u);
	}

	/** Returns whether slot `setIdx` on bind point `bp` is currently backed by a descriptor buffer. */
	bool hasDescriptorBufferSet(uint32_t bp, uint32_t setIdx) const {
		return bp < MVKDescriptorBufferEncoderState::kBindPointCount &&
		       setIdx < kMVKMaxDescriptorSetCount &&
		       (_dbBoundBindPointMask & (1u << bp)) != 0u &&
		       _pDeferredEncodeState && _pDeferredEncodeState->dbState &&
		       (_pDeferredEncodeState->dbState->setMasks[bp] & (1u << setIdx)) != 0u;
	}

	/** Inline fast-path DB state fetch for bind point `bp` (zero noinline calls; null if bp has no DB sets). */
	const MVKDescriptorBufferEncoderState* getDescriptorBufferStateForBindPointInline(uint32_t bp) const {
		return ((_dbBoundBindPointMask & (1u << bp)) != 0u && _pDeferredEncodeState) ? _pDeferredEncodeState->dbState : nullptr;
	}

	/** Returns mutable DB state if allocated (for IOSurface dedup cache updates). */
	MVKDescriptorBufferEncoderState* getMutableDescriptorBufferState() const {
		return _pDeferredEncodeState ? _pDeferredEncodeState->dbState : nullptr;
	}

	/** Executes vkCmdBindDescriptorBuffersEXT on this encoder's descriptor-buffer state. */
	void bindDescriptorBuffers(uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT* pBindingInfos);

	/** Executes vkCmdSetDescriptorBufferOffsetsEXT on this encoder's descriptor-buffer state. */
	void setDescriptorBufferOffsets(VkPipelineBindPoint bindPoint,
	                                uint32_t firstSet,
	                                uint32_t setCount,
	                                const uint32_t* pBufferIndices,
	                                const VkDeviceSize* pOffsets);

	/** Executes vkCmdBindDescriptorBufferEmbeddedSamplersEXT on this encoder's descriptor-buffer state. */
	void bindDescriptorBufferEmbeddedSamplers(VkPipelineBindPoint bindPoint,
	                                          uint32_t set,
	                                          MVKEmbeddedSamplerSlice* slice);

	/** Clears descriptor-buffer slot tracking for `[firstSet, firstSet + setCount)` on `bindPoint`. */
	void clearDescriptorBufferSets(VkPipelineBindPoint bindPoint, uint32_t firstSet, uint32_t setCount);

protected:
	MVKDescriptorBufferEncoderState& ensureDescriptorBufferState();

public:
	bool hasPendingStageTimestamps() const;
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
	bool hasElidedRODSBarrierInPass() const { return (_subpassModeFlags & kMVKSubpassModeElidedRODS) != 0u; }
	bool hasPendingRODSChainGuard() const { return (_subpassModeFlags & kMVKSubpassModePendingRODSChain) != 0u; }
	void setInUnfusedSubpassEncoder(bool unfused) {
		if (unfused) { _subpassModeFlags |= kMVKSubpassModeUnfused; }
		else         { _subpassModeFlags &= uint8_t(~kMVKSubpassModeUnfused); }
	}
	void setInDynamicLocalReadAttIdxMode(bool attIdx) {
		if (attIdx) { _subpassModeFlags |= kMVKSubpassModeDynLocalReadAtt; }
		else        { _subpassModeFlags &= uint8_t(~kMVKSubpassModeDynLocalReadAtt); }
	}
	void noteElidedRODSBarrierInPass() { _subpassModeFlags |= kMVKSubpassModeElidedRODS; }
	void latchPendingRODSChainGuard() { _subpassModeFlags |= (kMVKSubpassModePendingRODSChain | kMVKSubpassModeNeedsSync); }
	void clearRODSPassState() { _subpassModeFlags &= uint8_t(~(kMVKSubpassModeElidedRODS | kMVKSubpassModePendingRODSChain)); }
	void markSubpassModeNeedsSync() { _subpassModeFlags |= kMVKSubpassModeNeedsSync; }
	MVKSmallVector<MVKImageView*, kMVKDefaultAttachmentCount>& getAttachments() { return _attachments; }
	MVKCommand* getCoalescedEndCmd() const { return _pEncodingContext ? _pEncodingContext->rpCoalesce.coalescedEndCmd : nullptr; }
	bool hasCoalescedHoistCandidate() const { return _pEncodingContext && _pEncodingContext->rpCoalesce.anyHoistCandidate; }
	const MVKCommandEncodingContext* getEncodingContext() const { return _pEncodingContext; }
	void deferCoalescedCmdBufDebugPush(NSString* name);
	void deferCoalescedCmdBufDebugPop();
	void flushDeferredCmdBufDebugOps();
	void abortCoalescedRenderPassChain(bool rollbackTimestamps);
	void resetCoalescedRenderPassState();
	bool canCoalesceIndirectPrepIntoLiveCompute() const;
	id<MTLComputeCommandEncoder> prepareCoalescedIndirectCountPrep();
	bool canInlineComputeQueryReset(size_t byteCount) const;
	id<MTLComputeCommandEncoder> prepareInlineComputeQueryReset();
	bool canInlineComputeCopyBuffer() const;
	id<MTLComputeCommandEncoder> prepareInlineComputeCopyBuffer();
	bool canConsolidateInlinedCopyBarrier(uint64_t totalSrcStages) const;
	bool canCoalesceASConvertIntoLiveCompute() const;
	id<MTLComputeCommandEncoder> getCoalescedOrNewASConvertEncoder();
	static bool mvkICBTestNoInlinePrepBarrier();
	static bool mvkCopyTestNoInlineBarrier();
	static bool mvkBarConsTestSplitInlineCopy();
	static bool mvkASTestNoInlineConvertBarrier();
	static bool mvkQueryTestNoInlineResetBarrier();
};

static_assert(sizeof(MVKCommandEncoder::MVKHoistedCountDraw) == 96 &&
              alignof(MVKCommandEncoder::MVKHoistedCountDraw) == 8,
              "MVKHoistedCountDraw ABI must stay 96 B / 8 B aligned");
static_assert(std::is_trivially_destructible_v<MVKCommandEncoder::MVKHoistedCountDraw>,
              "MVKHoistedCountDraw must stay trivially destructible");
static_assert(std::is_trivially_copyable_v<MVKCommandEncoder::MVKHoistedCountDraw>,
              "MVKHoistedCountDraw must stay trivially copyable");
static_assert(sizeof(MVKCommandEncoder) == 18008,
              "MVKCommandEncoder footprint must stay 18008 B (-16 B from 18024 B via per-src pending barriers)");

inline void MVKCommandEncoder::flushPendingQueryHostCopies() {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->queryHostCopies, 0)) {
		flushPendingQueryHostCopiesSlow();
	}
}

inline void MVKCommandEncoder::flushRetainedIOSurfaceTextures() {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->retainedIOSurfaceTextures, 0)) {
		flushRetainedIOSurfaceTexturesSlow();
	}
}

inline void MVKCommandEncoder::flushRetainedMetalFXState() {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->retainedMetalFXState, 0)) {
		flushRetainedMetalFXStateSlow();
	}
}

inline bool MVKCommandBuffer::canDemoteImmediatePrefillBeforeFirstEncoder() {
	return _immediateCmdEncoder != nullptr &&
	       _immediateCmdEncodingContext != nullptr &&
	       _immediateCmdEncodingContext->faultSummary.totalEncoders == 0 &&
	       _immediateCmdEncoder->getMTLEncoder() == nil;
}

inline bool MVKCommandBuffer::needsSwapchainPrefillTracking() {
	if (canDemoteImmediatePrefillBeforeFirstEncoder()) {
		return !_demoteImmediatePrefill && _device->hasAnySwapchainImage();
	}
	if (_hasSwapchainDescriptorBind) { return false; }
	if (_prefilledMTLCmdBuffer != nil) {
		return _device->hasAnySwapchainImage();
	}
	return _isSecondary &&
	       _device->hasAnySwapchainImage() &&
	       getMVKConfig().prefillMetalCommandBuffers != MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_NO_PREFILL;
}

inline const MVKResolvedOffSwapchainSet* MVKCommandEncoder::getResolvedOffSwapchainSetAt(int32_t idx) const {
	if (idx < 0 || !_pDeferredEncodeState || !_pDeferredEncodeState->resolvedOffSwapchainSets) { return nullptr; }
	const auto& vec = *_pDeferredEncodeState->resolvedOffSwapchainSets;
	return (static_cast<size_t>(idx) < vec.size()) ? &vec[static_cast<size_t>(idx)] : nullptr;
}

inline const MVKSmallVector<MVKResolvedSwapchainTex, 2>* MVKCommandEncoder::getPushSwapchainTexEntries(uint32_t bindPointIdx) const {
	if (bindPointIdx >= 3u || !_pDeferredEncodeState || !_pDeferredEncodeState->pushSwapchainTexEntries) { return nullptr; }
	return &(*_pDeferredEncodeState->pushSwapchainTexEntries)[bindPointIdx];
}

inline void MVKCommandEncoder::clearPushSwapchainTexEntries(uint32_t bindPointIdx) {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->pushSwapchainTexEntries, 0)) {
		clearPushSwapchainTexEntriesSlow(bindPointIdx);
	}
}

inline void MVKCommandEncoder::clearStagedSwapchainSets() {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->hasSwapchainEncodeCaches(), 0)) {
		clearStagedSwapchainSetsSlow();
	}
}

inline void MVKCommandEncoder::flushRetainedEmbeddedSlices() {
	if (__builtin_expect(_pDeferredEncodeState && _pDeferredEncodeState->retainedEmbeddedSlices, 0)) {
		flushRetainedEmbeddedSlicesSlow();
	}
}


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

/** Returns true when MVK_TIMESTAMP_TEST_FORCE_STAGE_PASS_FALLBACK=1 is set at device creation. */
bool mvkTimestampTestForceStagePassFallback();
