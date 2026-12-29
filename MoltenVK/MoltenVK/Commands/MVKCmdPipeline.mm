/*
 * MVKCmdPipeline.mm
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
#include "MVKCmdPipeline.h"
#include "MVKCmdRendering.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKImage.h"
#include "MVKBuffer.h"
#include "MVKAccelerationStructure.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "mvk_datatypes.hpp"







// Shared pipeline-barrier stage mapping helpers (used identically by both
// provablyConsolidatesIntoOpenCompute() and MVKCmdPipelineBarrier::encode()).
// Per Vulkan 1.3 §7.4: TOP_OF_PIPE in src specifies no stages (strip when other src stages
// are present OR srcAccessMask == 0; fail-closed on solo TOP_OF_PIPE with non-zero srcAccessMask),
// and BOTTOM_OF_PIPE in dst specifies no stages.
static inline uint64_t mvkBarrierSrcStagesForPipelineBarrier(const MVKPipelineBarrier& b,
															 const MVKDevice* mvkDvc,
															 bool legacyZeroSrc) {
	if (!legacyZeroSrc &&
		((b.srcStageMask & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) != 0 || b.srcAccessMask == 0)) {
		return mvkBarrierSrcStagesFromPipelineStageFlags(b.srcStageMask, mvkDvc);
	}
	return mvkBarrierStagesFromPipelineStageFlags(b.srcStageMask, mvkDvc);
}

static inline uint64_t mvkBarrierDstStagesForPipelineBarrier(const MVKPipelineBarrier& b,
															 const MVKDevice* mvkDvc,
															 bool legacyZeroSrc,
															 bool* outOmittedOM = nullptr) {
	if (!legacyZeroSrc &&
		((b.dstStageMask & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) != 0 || b.dstAccessMask == 0)) {
		return mvkBarrierDstStagesFromPipelineStageFlags(b.dstStageMask, mvkDvc, outOmittedOM);
	}
	return mvkBarrierStagesFromPipelineStageFlags(b.dstStageMask, mvkDvc, outOmittedOM);
}

static inline MTLBarrierScope mvkConsolidatedComputeScopeFromAccess2(VkAccessFlags2 flags) {
	MTLBarrierScope s = mvkMTLBarrierScopeFromVkAccessFlags(flags);
	if (mvkIsAnyFlagEnabled(flags, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)) {
		s |= MTLBarrierScopeTextures;
	}
	if (mvkIsAnyFlagEnabled(flags, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)) {
		s |= (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
	}
	if (mvkIsAnyFlagEnabled(flags, VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT)) {
		s |= MTLBarrierScopeBuffers;
	}
	return s & (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
}


#pragma mark -
#pragma mark MVKCmdExecuteCommands

template <size_t N>
VkResult MVKCmdExecuteCommands<N>::setContent(MVKCommandBuffer* cmdBuff,
											  uint32_t commandBuffersCount,
											  const VkCommandBuffer* pCommandBuffers) {
	// Add clear values
	_secondaryCommandBuffers.clear();	// Clear for reuse
	_secondaryCommandBuffers.reserve(commandBuffersCount);
	for (uint32_t cbIdx = 0; cbIdx < commandBuffersCount; cbIdx++) {
		_secondaryCommandBuffers.push_back(MVKCommandBuffer::getMVKCommandBuffer(pCommandBuffers[cbIdx]));
	}
	cmdBuff->recordExecuteCommands(_secondaryCommandBuffers.contents());

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdExecuteCommands<N>::encode(MVKCommandEncoder* cmdEncoder) {
    for (auto& cb : _secondaryCommandBuffers) { cmdEncoder->encodeSecondary(cb); }
}

template class MVKCmdExecuteCommands<1>;
template class MVKCmdExecuteCommands<16>;


#pragma mark -
#pragma mark MVKCmdPipelineBarrier

static inline bool mvkSparseAliasNeedsConservativeCheck(const MVKDevice* mvkDvc,
														const MVKCommandEncodingContext* ctx) {
	return mvkDvc && ctx && ctx->submissionHasPendingWait && mvkDvc->hasSparseAliasedResources();
}

static inline bool mvkBarrierCoversSparseAlias(const MVKPipelineBarrier& b,
											   bool imageHasLayoutChange,
											   const MVKDevice* mvkDvc,
											   const MVKCommandEncodingContext* ctx,
											   bool assumeMemoryTouched = false,
											   bool assumeUnsplitRPWrite = false,
											   bool hasBoundDB = false) {
	if (!mvkDvc || false) { return false; }
	if (false && mvkDvc->hasSparseAliasedResources()) { return true; }
	const bool conservativePendingWait = mvkSparseAliasNeedsConservativeCheck(mvkDvc, ctx);
	if (!mvkDvc->hasActiveSparsePhysicalAliases() && !conservativePendingWait) { return false; }
	constexpr VkAccessFlags2 kMVKReadOnlyAccessMask =
		VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
		VK_ACCESS_2_INDEX_READ_BIT |
		VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
		VK_ACCESS_2_UNIFORM_READ_BIT |
		VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_SHADER_READ_BIT |
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
		VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_TRANSFER_READ_BIT |
		VK_ACCESS_2_HOST_READ_BIT |
		VK_ACCESS_2_MEMORY_READ_BIT |
		VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
		VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
		VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
		VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
		VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
		VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
		VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
	const bool hasLayoutChange = (b.type == MVKPipelineBarrier::Image) && imageHasLayoutChange;
	const bool isPureExec = (b.srcAccessMask == 0u && b.dstAccessMask == 0u);
	// Pure Read-After-Read requires BOTH masks non-zero and read-only so Sync2 split
	// availability (WRITE -> 0) and visibility (0 -> READ) half-barriers are never skipped.
	// Disabled after an unsplit render-pass write to a sparse-aliased resource.
	const bool hasUnsplitRPWrite = assumeUnsplitRPWrite || (ctx && ctx->activeCBHasUnsplitSparseAliasWrite);
	const bool isPureRAR = !hasUnsplitRPWrite &&
						   (b.srcAccessMask != 0u && b.dstAccessMask != 0u) &&
						   (((b.srcAccessMask | b.dstAccessMask) & ~kMVKReadOnlyAccessMask) == 0u);
	if (!hasLayoutChange && (isPureExec || isPureRAR)) { return false; }
	switch (b.type) {
		case MVKPipelineBarrier::Buffer:
			return b.mvkBuffer && (conservativePendingWait ? b.mvkBuffer->isSparseAliased() : b.mvkBuffer->isActivelySparseAliased());
		case MVKPipelineBarrier::Image:
			return b.mvkImage && (conservativePendingWait ? b.mvkImage->isSparseAliased() : b.mvkImage->isActivelySparseAliased());
		case MVKPipelineBarrier::Memory:
			return assumeMemoryTouched || !ctx || ctx->activeCBMayHaveTouchedSparseAlias ||
				   (conservativePendingWait ? mvkDvc->hasSparseAliasedBDAResources() : mvkDvc->hasActiveSparseAliasedBDABuffers()) ||
				   hasBoundDB;
		case MVKPipelineBarrier::None:
		default:
			return false;
	}
}

bool MVKCmdPipelineBarrierBase::hasOnlyZeroSourceBarriers() const {
	MVKArrayRef<const MVKPipelineBarrier> bars = getBarriers();
	for (size_t i = 0; i < bars.size(); ++i) {
		const MVKPipelineBarrier& b = bars[i];
		const bool isRawZeroSrc =
			(b.srcStageMask == VK_PIPELINE_STAGE_2_NONE ||
			 b.srcStageMask == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) &&
			(b.srcAccessMask == 0u);
		if (!isRawZeroSrc) { return false; }
		if (mvkIsAnyFlagEnabled(b.dstStageMask, VK_PIPELINE_STAGE_2_HOST_BIT) ||
			mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT)) {
			return false;
		}
	}
	return true;
}

bool MVKCmdPipelineBarrierBase::canAbsorbZeroSourceGapBarrier(const MVKCommandEncoder* cmdEncoder,
															   const MVKCmdBeginRenderingBase* p1) const {
	if (!cmdEncoder || !p1) { return false; }
	const MVKDevice* mvkDvc = cmdEncoder->getDevice();
	const MVKCommandEncodingContext* ctx = cmdEncoder->getEncodingContext();
	if (!mvkDvc || !ctx) { return false; }

	const bool allowUnsafe = false;
	if (!allowUnsafe && false) { return false; }

	// Fast-reject non-zero-source (RAW/WAR) or HOST-synced barriers BEFORE touching P1 attachments
	// or sparse-alias queries — every RAW/WAR barrier in a failed lookahead storm exits here in O(1).
	MVKArrayRef<const MVKPipelineBarrier> bars = getBarriers();
	bool anyImageBarrier = false;
	for (size_t i = 0; i < bars.size(); ++i) {
		const MVKPipelineBarrier& b = bars[i];
		if (!allowUnsafe) {
			const bool isRawZeroSrc =
				(b.srcStageMask == VK_PIPELINE_STAGE_2_NONE ||
				 b.srcStageMask == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) &&
				(b.srcAccessMask == 0u);
			if (!isRawZeroSrc) { return false; }
		}
		if (mvkIsAnyFlagEnabled(b.dstStageMask, VK_PIPELINE_STAGE_2_HOST_BIT) ||
			mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT)) {
			return false;
		}
		if (b.type == MVKPipelineBarrier::Image) {
			if (!b.mvkImage || b.mvkImage->needsHostSyncOrPull(b)) { return false; }
			anyImageBarrier = true;
		}
	}

	MVKImage* activeAttImgs[kMVKMaxColorAttachmentCount + 2];
	uint32_t activeAttCnt = 0;
	bool anyActiveAttSparseAliased = false;
	const bool checkSparse = !false;
	if (checkSparse && false && mvkDvc->hasSparseAliasedResources()) {
		return false;
	}
	const bool activeSparseAlias = checkSparse &&
		(mvkDvc->hasActiveSparsePhysicalAliases() || mvkSparseAliasNeedsConservativeCheck(mvkDvc, ctx));
	if (activeSparseAlias || (anyImageBarrier && !allowUnsafe)) {
		auto noteAtt = [&](const VkRenderingAttachmentInfo* att) {
			if (!att || att->imageView == VK_NULL_HANDLE) { return; }
			MVKImageView* iv = (MVKImageView*)att->imageView;
			MVKImage* img = iv ? iv->getImage() : nullptr;
			if (!img) { return; }
			if (img->isSparseAliased()) { anyActiveAttSparseAliased = true; }
			if (activeAttCnt < (kMVKMaxColorAttachmentCount + 2)) {
				activeAttImgs[activeAttCnt++] = img;
			}
		};
		const VkRenderingInfo& r1 = p1->getRenderingInfo();
		const uint32_t caCnt = std::min(r1.colorAttachmentCount, kMVKMaxColorAttachmentCount);
		for (uint32_t i = 0; i < caCnt; ++i) { noteAtt(&r1.pColorAttachments[i]); }
		noteAtt(r1.pDepthAttachment);
		noteAtt(r1.pStencilAttachment);
		if (activeSparseAlias && anyActiveAttSparseAliased) { return false; }
	}

	for (size_t i = 0; i < bars.size(); ++i) {
		const MVKPipelineBarrier& b = bars[i];
		if (b.type == MVKPipelineBarrier::Image) {
			if (!allowUnsafe) {
				for (uint32_t j = 0; j < activeAttCnt; ++j) {
					if (b.mvkImage == activeAttImgs[j]) { return false; }
				}
			}
		}
		if (activeSparseAlias &&
			mvkBarrierCoversSparseAlias(b, hasBarrierLayoutChange(i), mvkDvc, ctx, true, true)) {
			return false;
		}
	}
	return true;
}

#pragma mark -
#pragma mark MVKCmdPipelineBarrier

template <size_t N>
VkResult MVKCmdPipelineBarrier<N>::setContent(MVKCommandBuffer* cmdBuff,
											  const VkDependencyInfo* pDependencyInfo) {
	_dependencyFlags = pDependencyInfo->dependencyFlags;

	_barriers.clear();	// Clear for reuse
	_barriers.reserve(pDependencyInfo->memoryBarrierCount + 
					  pDependencyInfo->bufferMemoryBarrierCount +
					  pDependencyInfo->imageMemoryBarrierCount);

	for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
		_barriers.emplace_back(pDependencyInfo->pMemoryBarriers[i]);
	}
	for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
		_barriers.emplace_back(pDependencyInfo->pBufferMemoryBarriers[i]);
	}
	for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
		_barriers.emplace_back(pDependencyInfo->pImageMemoryBarriers[i]);
	}

	return VK_SUCCESS;
}

template <size_t N>
VkResult MVKCmdPipelineBarrier<N>::setContent(MVKCommandBuffer* cmdBuff,
											  VkPipelineStageFlags srcStageMask,
											  VkPipelineStageFlags dstStageMask,
											  VkDependencyFlags dependencyFlags,
											  uint32_t memoryBarrierCount,
											  const VkMemoryBarrier* pMemoryBarriers,
											  uint32_t bufferMemoryBarrierCount,
											  const VkBufferMemoryBarrier* pBufferMemoryBarriers,
											  uint32_t imageMemoryBarrierCount,
											  const VkImageMemoryBarrier* pImageMemoryBarriers) {
	_dependencyFlags = dependencyFlags;

	_barriers.clear();	// Clear for reuse
	_barriers.reserve(memoryBarrierCount + bufferMemoryBarrierCount + imageMemoryBarrierCount);

	for (uint32_t i = 0; i < memoryBarrierCount; i++) {
		_barriers.emplace_back(pMemoryBarriers[i], srcStageMask, dstStageMask);
	}
	for (uint32_t i = 0; i < bufferMemoryBarrierCount; i++) {
		_barriers.emplace_back(pBufferMemoryBarriers[i], srcStageMask, dstStageMask);
	}
	for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
		_barriers.emplace_back(pImageMemoryBarriers[i], srcStageMask, dstStageMask);
	}

	return VK_SUCCESS;
}

template <size_t N>
bool MVKCmdPipelineBarrier<N>::provablyConsolidatesIntoOpenCompute(MVKCommandEncoder* cmdEncoder) {
	if (!cmdEncoder || cmdEncoder->isInRenderPass()) { return false; }
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	if (!mvkDvc || !mvkDvc->barriersUseFences() || mvkDvc->getEncoderSerialFence()) { return false; }
	// Dry-run match of predicate + skipZeroSrcBarrier + sparse-alias exclusion (zero stats/state mutation).
	const bool e7 = false
		? !false
		: mvkAreAllFlagsEnabled(cmdEncoder->_pEncodingContext->fenceSlots.updateDirtyBits, 1 << kMVKBarrierStageCompute);
	if (!e7) { return false; }
	const bool checkSparse = !false;
	if (checkSparse && false && mvkDvc->hasSparseAliasedResources()) { return false; }
	const bool activeSparseAlias = checkSparse &&
		(mvkDvc->hasActiveSparsePhysicalAliases() || mvkSparseAliasNeedsConservativeCheck(mvkDvc, cmdEncoder->_pEncodingContext));
	const bool legacyZeroSrc = false;
	const size_t barCount = _barriers.size();
	uint64_t totalSrcStages = 0;
	uint64_t totalDstStages = 0;
	uint8_t dstBySrc[kMVKBarrierStageCount] = {};
	bool allSrcComputeLegacy = true;
	for (size_t i = 0; i < barCount; ++i) {
		MVKPipelineBarrier& b = _barriers[i];
		if (mvkIsAnyFlagEnabled(b.dstStageMask, VK_PIPELINE_STAGE_HOST_BIT) ||
			mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT) ||
			(b.type == MVKPipelineBarrier::Image && b.mvkImage && b.mvkImage->needsHostSyncOrPull(b))) {
			return false;
		}
		if (b.type != MVKPipelineBarrier::None && b.type != MVKPipelineBarrier::Memory &&
			b.type != MVKPipelineBarrier::Buffer &&
			(b.type != MVKPipelineBarrier::Image || false)) {
			return false;
		}
		if (activeSparseAlias) {
			// Conservative on Memory barriers: an intermediate scanned bind could touch a SPARSE_ALIASED set.
			if (b.type == MVKPipelineBarrier::Memory) {
				if (mvkBarrierCoversSparseAlias(b, false, mvkDvc, cmdEncoder->_pEncodingContext, true)) { return false; }
			} else if (mvkBarrierCoversSparseAlias(b, barrierHasLayoutChange(i), mvkDvc, cmdEncoder->_pEncodingContext, false, false, false)) {
				return false;
			}
		}
		uint64_t bSrc = mvkBarrierSrcStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc);
		totalSrcStages |= bSrc;
		if (bSrc != (1ull << kMVKBarrierStageCompute)) { allSrcComputeLegacy = false; }
		if (bSrc != 0 || legacyZeroSrc) {
			uint64_t bDst = mvkBarrierDstStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc);
			totalDstStages |= bDst;
			MVKCommandEncoder::accumulateBarrierDstBySrc(bSrc, bDst, dstBySrc);
		}
	}
	if (totalSrcStages == 0 && !legacyZeroSrc) { return true; }
	const bool srcAllCompute = legacyZeroSrc ? allSrcComputeLegacy : (totalSrcStages == (1ull << kMVKBarrierStageCompute));
	if (srcAllCompute) { return cmdEncoder->getMVKConfig().consolidateComputeBarriers != VK_FALSE; }
	if (totalSrcStages == 0ull) { return false; }
	// Pre-open sound Subsumed-XStage check — never inspect encoderSubsumedSlots[Compute]
	// before encodeBarrierWaits(); admit only when every non-Compute producer has zero live slots.
	if (cmdEncoder->getMVKConfig().consolidateComputeBarriers != VK_FALSE &&
	    !false) {
		constexpr uint64_t kInEncSrc = (1ull << kMVKBarrierStageCompute);
		const bool targetsComputeOrCopy =
			MVKCommandEncoder::subsumedXStageTargetsComputeOrCopy(totalSrcStages & kInEncSrc, totalDstStages, dstBySrc);
		const bool copyGuardOk =
			((totalSrcStages & (1ull << kMVKBarrierStageCopy)) == 0ull) ||
			!false;
		if (targetsComputeOrCopy && copyGuardOk) {
			const auto& fs = cmdEncoder->_pEncodingContext->fenceSlots;
			bool allOtherUnsignaled = true;
			uint64_t otherSrc = totalSrcStages & ~kInEncSrc;
			for (int i = 0; otherSrc && i < kMVKBarrierStageCount; ++i) {
				if ((otherSrc & (1ull << i)) == 0ull) { continue; }
				otherSrc &= ~(1ull << i);
				if (fs.unionLiveSlotsForProducer(i) != 0ull) {
					allOtherUnsignaled = false;
					break;
				}
			}
			if (allOtherUnsignaled &&
			    (!cmdEncoder->hasLiveComputeEncoder() ||
			     (cmdEncoder->getLiveComputeEncoderStageMask() & static_cast<uint32_t>(totalSrcStages & ~kInEncSrc)) == 0u)) {
				return true;
			}
		}
	}
	if (cmdEncoder->getMVKConfig().consolidateXStageBarriers != VK_FALSE) {
		return !cmdEncoder->hasLiveComputeEncoder() ||
		       (cmdEncoder->getLiveComputeEncoderStageMask() & ~(1u << kMVKBarrierStageCompute)) == 0u;
	}
	return false;
}

template <size_t N>
void MVKCmdPipelineBarrier<N>::encode(MVKCommandEncoder* cmdEncoder) {
	
	auto& mtlFeats = cmdEncoder->getMetalFeatures();

#if MVK_MACOS
	// Calls below invoke MTLBlitCommandEncoder so must apply this first.
	// Check if pipeline barriers are available and we are in a renderpass.
	if (mtlFeats.memoryBarriers && cmdEncoder->_mtlRenderEncoder) {
		for (auto& b : _barriers) {
			MTLRenderStages srcStages = mvkMTLRenderStagesFromVkPipelineStageFlags(b.srcStageMask, false);
			MTLRenderStages dstStages = mvkMTLRenderStagesFromVkPipelineStageFlags(b.dstStageMask, true);
			switch (b.type) {
				case MVKPipelineBarrier::Memory: {
					MTLBarrierScope scope = (mvkMTLBarrierScopeFromVkAccessFlags(b.srcAccessMask) |
											 mvkMTLBarrierScopeFromVkAccessFlags(b.dstAccessMask));
					[cmdEncoder->_mtlRenderEncoder memoryBarrierWithScope: scope
															  afterStages: srcStages
															 beforeStages: dstStages];
					break;
				}

				case MVKPipelineBarrier::Buffer: {
					id<MTLResource> mtlRez = b.mvkBuffer->getMTLBuffer();
					[cmdEncoder->_mtlRenderEncoder memoryBarrierWithResources: &mtlRez
																		count: 1
																  afterStages: srcStages
																 beforeStages: dstStages];
					break;
				}
				case MVKPipelineBarrier::Image: {
					uint32_t plnCnt = b.mvkImage->getPlaneCount();
					id<MTLResource> mtlRezs[plnCnt];
					for (uint8_t plnIdx = 0; plnIdx < plnCnt; plnIdx++) {
						mtlRezs[plnIdx] = b.mvkImage->getMTLTexture(plnIdx);
					}
					[cmdEncoder->_mtlRenderEncoder memoryBarrierWithResources: mtlRezs
																		count: plnCnt
																  afterStages: srcStages
																 beforeStages: dstStages];
					break;
				}
				default:
					break;
			}
		}
	}
#endif

	if (!cmdEncoder->_mtlRenderEncoder && cmdEncoder->isUsingMetalArgumentBuffers() && cmdEncoder->getDevice()->hasResidencySet()) {
		cmdEncoder->endCurrentMetalEncoding();

		for (auto& b : _barriers) {
			uint64_t sourceStageMask = mvkBarrierStagesFromPipelineStageFlags(b.srcStageMask), destStageMask = mvkBarrierStagesFromPipelineStageFlags(b.dstStageMask);
			cmdEncoder->setBarrier(sourceStageMask, destStageMask);
		}
	}

	// Apple GPUs do not support renderpass barriers, and do not support rendering/writing
	// to an attachment and then reading from that attachment within a single renderpass.
	// So, in the case where we are inside a Metal renderpass, we need to split those activities
	// into separate Metal renderpasses. Since this is a potentially expensive operation,
	// verify that at least one attachment is being used both as an input and render attachment
	// by checking for a VK_IMAGE_LAYOUT_GENERAL layout.
	// During subpass changes, or with dynamic rendering, if an input attachment is being used,
	// both VK_DEPENDENCY_BY_REGION_BIT and VK_ACCESS_INPUT_ATTACHMENT_READ_BIT will be set.
	if (cmdEncoder->_mtlRenderEncoder && mtlFeats.tileBasedDeferredRendering) {
		bool needsRenderpassRestart = false;
		for (auto& b : _barriers) {
			if (b.type == MVKPipelineBarrier::Image && b.newLayout == VK_IMAGE_LAYOUT_GENERAL) {
				needsRenderpassRestart = true;
				break;
			}
			if (mvkIsAnyFlagEnabled(_dependencyFlags, VK_DEPENDENCY_BY_REGION_BIT) &&
				mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_INPUT_ATTACHMENT_READ_BIT)) {

				needsRenderpassRestart = true;
				break;
			}
		}
		if (needsRenderpassRestart) {
			cmdEncoder->encodeStoreActions(true);
			cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
		}
	}

	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	MVKCommandUse cmdUse = kMVKCommandUsePipelineBarrier;

	for (auto& b : _barriers) {
		switch (b.type) {
			case MVKPipelineBarrier::Memory:
				mvkDvc->applyMemoryBarrier(b, cmdEncoder, cmdUse);
				break;

			case MVKPipelineBarrier::Buffer:
				b.mvkBuffer->applyBufferMemoryBarrier(b, cmdEncoder, cmdUse);
				break;

			case MVKPipelineBarrier::Image:
				b.mvkImage->applyImageMemoryBarrier(b, cmdEncoder, cmdUse);
				break;

			default:
				break;
		}
	}
}

template <size_t N>
bool MVKCmdPipelineBarrier<N>::coversTextures() {
	for (auto& b : _barriers) {
		switch (b.type) {
			case MVKPipelineBarrier::Memory:	return true;
			case MVKPipelineBarrier::Image: 	return true;
			default: 							break;
		}
	}
	return false;
}

template class MVKCmdPipelineBarrier<1>;
template class MVKCmdPipelineBarrier<4>;
template class MVKCmdPipelineBarrier<32>;


#pragma mark -
#pragma mark MVKCmdBindPipeline

VkResult MVKCmdBindPipeline::setContent(MVKCommandBuffer* cmdBuff, VkPipeline pipeline) {
	_pipeline = (MVKPipeline*)pipeline;

	cmdBuff->recordBindPipeline(this);

	return VK_SUCCESS;
}


#pragma mark -
#pragma mark MVKCmdBindGraphicsPipeline

void MVKCmdBindGraphicsPipeline::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->bindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, _pipeline);
}

bool MVKCmdBindGraphicsPipeline::isTessellationPipeline() const {
	return _pipeline && ((MVKGraphicsPipeline*)_pipeline)->isTessellationPipeline();
}

bool MVKCmdBindGraphicsPipeline::isGeometryPipeline() const {
	return _pipeline && ((MVKGraphicsPipeline*)_pipeline)->isGeometryPipeline();
}

bool MVKCmdBindGraphicsPipeline::isXfbPipeline() const {
	return _pipeline && ((MVKGraphicsPipeline*)_pipeline)->isXfbPipeline();
}

VkPrimitiveTopology MVKCmdBindGraphicsPipeline::getVkPrimitiveTopology() const {
	return _pipeline ? ((MVKGraphicsPipeline*)_pipeline)->getVkPrimitiveTopology() : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

uint8_t MVKCmdBindGraphicsPipeline::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
														 MVKVulkanSharedCommandEncoderState& shared,
														 bool& outIbUnknown,
														 bool& outPushDescMutated,
														 bool& outXfbActive) const {
	(void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
	MVKGraphicsPipeline* gp = static_cast<MVKGraphicsPipeline*>(_pipeline);
	vk._pipeline = gp;
	if (!gp) { return kMVKGSHoistDirtyNone; }
	MVKPipelineLayout* layout = gp->getLayout();
	if (vk._layout != layout) {
		if (!vk._layout || vk._layout->getPushConstantsLength() < layout->getPushConstantsLength()) {
			mvkEnsureSize(shared._pushConstants, layout->getPushConstantsLength());
		}
		vk.setLayout(layout);
		return kMVKGSHoistDirtyAll;
	}
	return kMVKGSHoistDirtyNone;
}


#pragma mark -
#pragma mark MVKCmdBindComputePipeline

void MVKCmdBindComputePipeline::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->bindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, _pipeline);
}


#pragma mark -
#pragma mark MVKCmdBindRayTracingPipeline

void MVKCmdBindRayTracingPipeline::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->bindPipeline(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, _pipeline);
}


#pragma mark -
#pragma mark MVKCmdBindDescriptorSetsStatic

template <size_t N>
VkResult MVKCmdBindDescriptorSetsStatic<N>::setContent(MVKCommandBuffer* cmdBuff,
													   VkPipelineBindPoint pipelineBindPoint,
													   VkPipelineLayout layout,
													   uint32_t firstSet,
													   uint32_t setCount,
													   const VkDescriptorSet* pDescriptorSets) {
	if (_pipelineLayout) { _pipelineLayout->release(); }

	_pipelineBindPoint = pipelineBindPoint;
	_pipelineLayout = (MVKPipelineLayout*)layout;
	_firstSet = firstSet;

	_pipelineLayout->retain();

	// Add the descriptor sets
	_descriptorSets.clear();	// Clear for reuse
	_descriptorSets.reserve(setCount);
	for (uint32_t dsIdx = 0; dsIdx < setCount; dsIdx++) {
		_descriptorSets.push_back((MVKDescriptorSet*)pDescriptorSets[dsIdx]);
	}

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdBindDescriptorSetsStatic<N>::encode(MVKCommandEncoder* cmdEncoder) {
	encode(cmdEncoder, MVKArrayRef<uint32_t>());
}

template <size_t N>
void MVKCmdBindDescriptorSetsStatic<N>::encode(MVKCommandEncoder* cmdEncoder, MVKArrayRef<uint32_t> dynamicOffsets) {
	cmdEncoder->noteBoundDescriptorSetsSparseAlias(_pipelineBindPoint, _firstSet, static_cast<uint32_t>(_descriptorSets.size()), _descriptorSets.data());
	cmdEncoder->getState().bindDescriptorSets(_pipelineBindPoint, _pipelineLayout, _firstSet, static_cast<uint32_t>(_descriptorSets.size()), _descriptorSets.data(), static_cast<uint32_t>(dynamicOffsets.size()), dynamicOffsets.data());
}

template <size_t N>
uint8_t MVKCmdBindDescriptorSetsStatic<N>::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
																MVKVulkanSharedCommandEncoderState& shared,
																bool& outIbUnknown,
																bool& outPushDescMutated,
																bool& outXfbActive) const {
	(void)shared; (void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
	if (_pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS || _firstSet >= kMVKMaxDescriptorSetCount) { return kMVKGSHoistDirtyNone; }
	const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(_descriptorSets.size()), kMVKMaxDescriptorSetCount - _firstSet);
	MVKDescriptorSet* tmpSets[kMVKMaxDescriptorSetCount];
	for (uint32_t i = 0; i < cnt; i++) { tmpSets[i] = const_cast<MVKDescriptorSet*>(_descriptorSets[i]); }
	vk.bindDescriptorSets(_pipelineLayout, _firstSet, cnt, tmpSets, 0, nullptr);
	return kMVKGSHoistDirtyDescSets | kMVKGSHoistDirtyDynOff | kMVKGSHoistDirtyBufSize | kMVKGSHoistDirtySwizzle;
}

template <size_t N>
MVKCmdBindDescriptorSetsStatic<N>::~MVKCmdBindDescriptorSetsStatic() {
	if (_pipelineLayout) { _pipelineLayout->release(); }
}

template class MVKCmdBindDescriptorSetsStatic<1>;
template class MVKCmdBindDescriptorSetsStatic<4>;
template class MVKCmdBindDescriptorSetsStatic<8>;


#pragma mark -
#pragma mark MVKCmdBindDescriptorSetsDynamic

template <size_t N>
VkResult MVKCmdBindDescriptorSetsDynamic<N>::setContent(MVKCommandBuffer* cmdBuff,
														VkPipelineBindPoint pipelineBindPoint,
														VkPipelineLayout layout,
														uint32_t firstSet,
														uint32_t setCount,
														const VkDescriptorSet* pDescriptorSets,
														uint32_t dynamicOffsetCount,
														const uint32_t* pDynamicOffsets) {

	MVKCmdBindDescriptorSetsStatic<N>::setContent(cmdBuff, pipelineBindPoint, layout,
												  firstSet, setCount, pDescriptorSets);

	// Add the dynamic offsets
	_dynamicOffsets.clear();	// Clear for reuse
	_dynamicOffsets.reserve(dynamicOffsetCount);
	for (uint32_t doIdx = 0; doIdx < dynamicOffsetCount; doIdx++) {
		_dynamicOffsets.push_back(pDynamicOffsets[doIdx]);
	}

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdBindDescriptorSetsDynamic<N>::encode(MVKCommandEncoder* cmdEncoder) {
	MVKCmdBindDescriptorSetsStatic<N>::encode(cmdEncoder, _dynamicOffsets.contents());
}

template <size_t N>
uint8_t MVKCmdBindDescriptorSetsDynamic<N>::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
																 MVKVulkanSharedCommandEncoderState& shared,
																 bool& outIbUnknown,
																 bool& outPushDescMutated,
																 bool& outXfbActive) const {
	(void)shared; (void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
	if (this->_pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS || this->_firstSet >= kMVKMaxDescriptorSetCount) { return kMVKGSHoistDirtyNone; }
	const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(this->_descriptorSets.size()), kMVKMaxDescriptorSetCount - this->_firstSet);
	MVKDescriptorSet* tmpSets[kMVKMaxDescriptorSetCount];
	for (uint32_t i = 0; i < cnt; i++) { tmpSets[i] = const_cast<MVKDescriptorSet*>(this->_descriptorSets[i]); }
	vk.bindDescriptorSets(this->_pipelineLayout, this->_firstSet, cnt, tmpSets,
						  static_cast<uint32_t>(_dynamicOffsets.size()), _dynamicOffsets.data());
	return kMVKGSHoistDirtyDescSets | kMVKGSHoistDirtyDynOff | kMVKGSHoistDirtyBufSize | kMVKGSHoistDirtySwizzle;
}

template class MVKCmdBindDescriptorSetsDynamic<4>;
template class MVKCmdBindDescriptorSetsDynamic<8>;


#pragma mark -
#pragma mark MVKCmdPushConstants

template <size_t N>
VkResult MVKCmdPushConstants<N>::setContent(MVKCommandBuffer* cmdBuff,
											VkPipelineLayout layout,
											VkShaderStageFlags stageFlags,
											uint32_t offset,
											uint32_t size,
											const void* pValues) {
	_stageFlags = stageFlags;
	_offset = offset;

	_pushConstants.resize(size);
	std::copy_n((char*)pValues, size, _pushConstants.begin());

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdPushConstants<N>::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->getState().pushConstants(_offset, static_cast<uint32_t>(_pushConstants.byteSize()), _pushConstants.data());
}

template <size_t N>
uint8_t MVKCmdPushConstants<N>::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
													 MVKVulkanSharedCommandEncoderState& shared,
													 bool& outIbUnknown,
													 bool& outPushDescMutated,
													 bool& outXfbActive) const {
	(void)vk; (void)outIbUnknown; (void)outPushDescMutated; (void)outXfbActive;
	const uint32_t sz = static_cast<uint32_t>(_pushConstants.byteSize());
	mvkEnsureSize(shared._pushConstants, _offset + sz);
	if (sz > 0) {
		memcpy(shared._pushConstants.data() + _offset, _pushConstants.data(), sz);
	}
	return kMVKGSHoistDirtyPushConst;
}

template class MVKCmdPushConstants<64>;
template class MVKCmdPushConstants<128>;
template class MVKCmdPushConstants<512>;


#pragma mark -
#pragma mark MVKCmdPushDescriptorSet

VkResult MVKCmdPushDescriptorSet::setContent(MVKCommandBuffer* cmdBuff,
											 VkPipelineBindPoint pipelineBindPoint,
											 VkPipelineLayout layout,
											 uint32_t set,
											 uint32_t descriptorWriteCount,
											 const VkWriteDescriptorSet* pDescriptorWrites) {
	if (_pipelineLayout) { _pipelineLayout->release(); }

	_pipelineBindPoint = pipelineBindPoint;
	_pipelineLayout = (MVKPipelineLayout*)layout;
	_set = set;

	_pipelineLayout->retain();

	// Add the descriptor writes
	clearDescriptorWrites();	// Clear for reuse
	_descriptorWrites.reserve(descriptorWriteCount);
	for (uint32_t dwIdx = 0; dwIdx < descriptorWriteCount; dwIdx++) {
		_descriptorWrites.push_back(pDescriptorWrites[dwIdx]);
		VkWriteDescriptorSet& descWrite = _descriptorWrites.back();
		// Make a copy of the associated data.
		if (descWrite.pImageInfo) {
			auto* pNewImageInfo = new VkDescriptorImageInfo[descWrite.descriptorCount];
			std::copy_n(descWrite.pImageInfo, descWrite.descriptorCount, pNewImageInfo);
			descWrite.pImageInfo = pNewImageInfo;
		}
		if (descWrite.pBufferInfo) {
			auto* pNewBufferInfo = new VkDescriptorBufferInfo[descWrite.descriptorCount];
			std::copy_n(descWrite.pBufferInfo, descWrite.descriptorCount, pNewBufferInfo);
			descWrite.pBufferInfo = pNewBufferInfo;
		}
		if (descWrite.pTexelBufferView) {
			auto* pNewTexelBufferView = new VkBufferView[descWrite.descriptorCount];
			std::copy_n(descWrite.pTexelBufferView, descWrite.descriptorCount, pNewTexelBufferView);
			descWrite.pTexelBufferView = pNewTexelBufferView;
		}
		// ⚠ THE APPLICATION'S pNext CHAIN MUST NOT SURVIVE THIS CALL, AND COPYING THE NODE IS NOT
		// ENOUGH -- ITS PAYLOAD IS APPLICATION MEMORY TOO.
		//
		// This command is POOLED (MVK_CMD_TYPE_POOL(PushDescriptorSet), MVKCommandTypePools.def) and
		// its encode() runs at vkQueueSubmit, not here: MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS
		// defaults to NO_PREFILL, so addCommand only links the command into the buffer. Vulkan
		// requires pDescriptorWrites and everything it points at to be live only for the duration of
		// THIS call, so any application pointer kept here is read after free. The three sibling
		// arrays above are deep-copied for exactly that reason; pNext was not.
		//
		// Both structures MoltenVK actually consumes off a VkWriteDescriptorSet are read at ENCODE
		// time, through mvkFindStructInChain in getDescriptorWriteSource (MVKDescriptorSet.mm):
		//   - VkWriteDescriptorSetInlineUniformBlock -> pData, memcpy'd into the CPU buffer;
		//   - VkWriteDescriptorSetAccelerationStructureKHR -> pAccelerationStructures, dereferenced
		//     and then used to call getMTLAccelerationStructure() on the object it names.
		// Each needs BOTH the node and its payload copied. The old code copied neither for the
		// acceleration-structure case (it left the application's whole chain in place) and, for the
		// inline-uniform case, copied the node while leaving pData pointing at application memory.
		//
		// An ARBITRARY chain cannot be deep-copied -- an unknown sType has an unknown size -- so the
		// chain is REPLACED by at most one driver-owned node. Dropping structures this driver does
		// not consume is what "ignore unrecognised pNext" already licenses, and it is what makes
		// clearDescriptorWrites total: past this point descWrite.pNext is either null or exactly one
		// node THIS class allocated, whose own pNext is null. That invariant is why the teardown
		// below can free by sType without ever walking, reading, or deleting application memory.
		const void* pAppNext = descWrite.pNext;
		descWrite.pNext = nullptr;					// the application's chain never survives this line

		// Find both candidates, then choose by the type the write DECLARES -- not by which appears
		// first in the chain.
		//
		// ⚠ CHAIN ORDER MUST NOT DECIDE THIS. Taking the first consumable structure would let a
		// chain carrying both drop the one the write actually needs, and that is not a symmetric
		// loss: getDescriptorWriteSource null-tests its acceleration-structure lookup but
		// dereferences the inline-uniform one directly (MVKDescriptorSet.mm, `...->pData`), so
		// dropping the inline-uniform node would convert this use-after-free into a null
		// dereference. Dispatching on descriptorType mirrors what the consumer itself does in
		// getDescriptorUpdateSourceType and removes the ordering dependence entirely.
		const VkWriteDescriptorSetInlineUniformBlock* pIUBSrc = nullptr;
		const VkWriteDescriptorSetAccelerationStructureKHR* pASSrc = nullptr;
		for (const auto* next = (const VkBaseInStructure*)pAppNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK:
					if ( !pIUBSrc ) { pIUBSrc = (const VkWriteDescriptorSetInlineUniformBlock*)next; }
					break;
				case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR:
					if ( !pASSrc ) { pASSrc = (const VkWriteDescriptorSetAccelerationStructureKHR*)next; }
					break;
				default:
					break;
			}
		}
		const bool wantAS = (descWrite.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
		if (pASSrc && (wantAS || !pIUBSrc)) {
			auto* pAS = new VkWriteDescriptorSetAccelerationStructureKHR(*pASSrc);
			pAS->pNext = nullptr;
			if (pAS->pAccelerationStructures && pAS->accelerationStructureCount) {
				auto* pNewASes = new VkAccelerationStructureKHR[pAS->accelerationStructureCount];
				std::copy_n(pAS->pAccelerationStructures, pAS->accelerationStructureCount, pNewASes);
				pAS->pAccelerationStructures = pNewASes;
			} else {
				pAS->pAccelerationStructures = nullptr;
				pAS->accelerationStructureCount = 0;
			}
			descWrite.pNext = pAS;
		} else if (pIUBSrc) {
			auto* pIUB = new VkWriteDescriptorSetInlineUniformBlock(*pIUBSrc);
			pIUB->pNext = nullptr;
			if (pIUB->pData && pIUB->dataSize) {
				auto* pNewData = new uint8_t[pIUB->dataSize];
				memcpy(pNewData, pIUB->pData, pIUB->dataSize);
				pIUB->pData = pNewData;
			} else {
				pIUB->pData = nullptr;
				pIUB->dataSize = 0;
			}
			descWrite.pNext = pIUB;
		}
	}

	return VK_SUCCESS;
}

void MVKCmdPushDescriptorSet::encode(MVKCommandEncoder* cmdEncoder) {
	if (cmdEncoder->getDevice()->hasSparseAliasedResources()) {
		bool touchedSA = false;
		for (const auto& w : _descriptorWrites) {
			switch (w.descriptorType) {
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
					if (w.pBufferInfo) {
						for (uint32_t i = 0; i < w.descriptorCount && !touchedSA; ++i) {
							auto* buf = reinterpret_cast<MVKBuffer*>(w.pBufferInfo[i].buffer);
							if (buf && buf->isSparseAliased()) { touchedSA = true; }
						}
					}
					break;
				case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
					if (w.pTexelBufferView) {
						for (uint32_t i = 0; i < w.descriptorCount && !touchedSA; ++i) {
							auto* bv = reinterpret_cast<MVKBufferView*>(w.pTexelBufferView[i]);
							if (bv && bv->getBuffer() && bv->getBuffer()->isSparseAliased()) { touchedSA = true; }
						}
					}
					break;
				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
					if (w.pImageInfo) {
						for (uint32_t i = 0; i < w.descriptorCount && !touchedSA; ++i) {
							auto* iv = reinterpret_cast<MVKImageView*>(w.pImageInfo[i].imageView);
							if (iv && iv->getImage() && iv->getImage()->isSparseAliased()) { touchedSA = true; }
						}
					}
					break;
				case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
					if (auto* next = reinterpret_cast<const VkBaseInStructure*>(w.pNext)) {
						if (next->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
							const auto* pAS = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(next);
							if (pAS->pAccelerationStructures) {
								for (uint32_t i = 0; i < pAS->accelerationStructureCount && !touchedSA; ++i) {
									auto* as = reinterpret_cast<MVKAccelerationStructure*>(pAS->pAccelerationStructures[i]);
									if (as && as->getBuffer() && as->getBuffer()->isSparseAliased()) { touchedSA = true; }
								}
							}
						}
					}
					break;
				case VK_DESCRIPTOR_TYPE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
				default:
					break;
			}
			if (touchedSA) { break; }
		}
		cmdEncoder->noteBoundPushDescriptorSparseAlias(_pipelineBindPoint, _set, touchedSA);
	}
	cmdEncoder->getState().pushDescriptorSet(_pipelineBindPoint, _pipelineLayout, _set, static_cast<uint32_t>(_descriptorWrites.size()), _descriptorWrites.data());
}

uint8_t MVKCmdPushDescriptorSet::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
													  MVKVulkanSharedCommandEncoderState& shared,
													  bool& outIbUnknown,
													  bool& outPushDescMutated,
													  bool& outXfbActive) const {
	(void)vk; (void)shared; (void)outIbUnknown; (void)outXfbActive;
	if (_pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
		outPushDescMutated = true;
	}
	return kMVKGSHoistDirtyNone;
}

MVKCmdPushDescriptorSet::~MVKCmdPushDescriptorSet() {
	clearDescriptorWrites();
	if (_pipelineLayout) { _pipelineLayout->release(); }
}

void MVKCmdPushDescriptorSet::clearDescriptorWrites() {
	for (VkWriteDescriptorSet &descWrite : _descriptorWrites) {
		if (descWrite.pImageInfo) { delete[] descWrite.pImageInfo; }
		if (descWrite.pBufferInfo) { delete[] descWrite.pBufferInfo; }
		if (descWrite.pTexelBufferView) { delete[] descWrite.pTexelBufferView; }

		// pNext is DRIVER-OWNED by construction (see setContent): either null, or exactly one node
		// allocated there whose own pNext is null. So this frees by sType with no walk at all.
		//
		// The walk this replaced was the second half of the same defect. It iterated whatever chain
		// the VkWriteDescriptorSet still carried -- application memory, in every non-inline-uniform
		// case -- which is a use-after-free read on its own; and because it then deleted anything
		// whose sType happened to read as an inline-uniform block, freed bytes that happened to
		// contain that value turned it into a `delete` of an application pointer. It also ran on
		// REUSE (setContent calls this at the top), not only in the destructor.
		if (auto* next = (const VkBaseInStructure*)descWrite.pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK: {
					auto* pIUB = (VkWriteDescriptorSetInlineUniformBlock*)next;
					delete[] (const uint8_t*)pIUB->pData;
					delete pIUB;
					break;
				}
				case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR: {
					auto* pAS = (VkWriteDescriptorSetAccelerationStructureKHR*)next;
					delete[] pAS->pAccelerationStructures;
					delete pAS;
					break;
				}
				default:
					break;
			}
			descWrite.pNext = nullptr;
		}
	}
	_descriptorWrites.clear();
}


#pragma mark -
#pragma mark MVKCmdPushDescriptorSetWithTemplate

VkResult MVKCmdPushDescriptorSetWithTemplate::setContent(MVKCommandBuffer* cmdBuff,
														 VkDescriptorUpdateTemplate descUpdateTemplate,
														 VkPipelineLayout layout,
														 uint32_t set,
														 const void* pData) {
	if (_pipelineLayout) { _pipelineLayout->release(); }
	_pipelineLayout = (MVKPipelineLayout*)layout;
	_pipelineLayout->retain();
	_set = set;

	// Retain the template exactly as the pipeline layout beside it is retained. This command is
	// pooled and its encode() runs at vkQueueSubmit, not here, and neither VkDescriptorUpdateTemplate
	// nor VkPipelineLayout carries a "all submitted commands that refer to it must have completed
	// execution" valid-usage statement at its vkDestroy entry point -- unlike VkBuffer, VkImage,
	// VkEvent, VkQueryPool, VkRenderPass, VkFramebuffer, VkPipeline, VkSampler and VkDescriptorSet,
	// every one of which does. So an application may legally destroy the template between the
	// vkCmdPushDescriptorSetWithTemplate call and the submit that encodes it, and without this
	// retain that submit dereferences freed memory.
	if (_descUpdateTemplate) { _descUpdateTemplate->release(); }
	_descUpdateTemplate = (MVKDescriptorUpdateTemplate*)descUpdateTemplate;
	_descUpdateTemplate->retain();

	size_t oldSize = _dataSize;
	_dataSize = _descUpdateTemplate->getSize();
	if (_dataSize > oldSize) {
		free(_pData);
		_pData = malloc(_dataSize);
	}
	if (_pData && pData) {
		mvkCopy(_pData, pData, _dataSize);
	}

	return VK_SUCCESS;
}

void MVKCmdPushDescriptorSetWithTemplate::encode(MVKCommandEncoder* cmdEncoder) {
	if (cmdEncoder->getDevice()->hasSparseAliasedResources() && _descUpdateTemplate && _pData) {
		bool touchedSA = false;
		for (uint32_t i = 0; i < _descUpdateTemplate->getNumberOfEntries() && !touchedSA; ++i) {
			const VkDescriptorUpdateTemplateEntry* e = _descUpdateTemplate->getEntry(i);
			const char* base = static_cast<const char*>(_pData) + e->offset;
			switch (e->descriptorType) {
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
					for (uint32_t j = 0; j < e->descriptorCount && !touchedSA; ++j) {
						const auto* info = reinterpret_cast<const VkDescriptorBufferInfo*>(base + j * e->stride);
						auto* buf = reinterpret_cast<MVKBuffer*>(info->buffer);
						if (buf && buf->isSparseAliased()) { touchedSA = true; }
					}
					break;
				case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
					for (uint32_t j = 0; j < e->descriptorCount && !touchedSA; ++j) {
						VkBufferView bvh = *reinterpret_cast<const VkBufferView*>(base + j * e->stride);
						auto* bv = reinterpret_cast<MVKBufferView*>(bvh);
						if (bv && bv->getBuffer() && bv->getBuffer()->isSparseAliased()) { touchedSA = true; }
					}
					break;
				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
					for (uint32_t j = 0; j < e->descriptorCount && !touchedSA; ++j) {
						const auto* info = reinterpret_cast<const VkDescriptorImageInfo*>(base + j * e->stride);
						auto* iv = reinterpret_cast<MVKImageView*>(info->imageView);
						if (iv && iv->getImage() && iv->getImage()->isSparseAliased()) { touchedSA = true; }
					}
					break;
				case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
					for (uint32_t j = 0; j < e->descriptorCount && !touchedSA; ++j) {
						VkAccelerationStructureKHR asHandle = *reinterpret_cast<const VkAccelerationStructureKHR*>(base + j * e->stride);
						auto* as = reinterpret_cast<MVKAccelerationStructure*>(asHandle);
						if (as && as->getBuffer() && as->getBuffer()->isSparseAliased()) { touchedSA = true; }
					}
					break;
				default:
					break;
			}
		}
		cmdEncoder->noteBoundPushDescriptorSparseAlias(_descUpdateTemplate->getBindPoint(), _set, touchedSA);
	}
	cmdEncoder->getState().pushDescriptorSet(_descUpdateTemplate, _pipelineLayout, _set, _pData);
}

uint8_t MVKCmdPushDescriptorSetWithTemplate::applyToGSHoistShadow(MVKVulkanGraphicsCommandEncoderState& vk,
																  MVKVulkanSharedCommandEncoderState& shared,
																  bool& outIbUnknown,
																  bool& outPushDescMutated,
																  bool& outXfbActive) const {
	(void)vk; (void)shared; (void)outIbUnknown; (void)outXfbActive;
	if (_descUpdateTemplate && _descUpdateTemplate->getBindPoint() == VK_PIPELINE_BIND_POINT_GRAPHICS) {
		outPushDescMutated = true;
	}
	return kMVKGSHoistDirtyNone;
}

MVKCmdPushDescriptorSetWithTemplate::~MVKCmdPushDescriptorSetWithTemplate() {
	if (_pipelineLayout) { _pipelineLayout->release(); }
	if (_descUpdateTemplate) { _descUpdateTemplate->release(); }
	free(_pData);
}


#pragma mark -
#pragma mark MVKCmdSetEvent

VkResult MVKCmdSetEvent::setContent(MVKCommandBuffer* cmdBuff,
									VkEvent event,
									VkPipelineStageFlags stageMask) {
	_mvkEvent = (MVKEvent*)event;

	return VK_SUCCESS;
}

VkResult MVKCmdSetEvent::setContent(MVKCommandBuffer* cmdBuff,
									VkEvent event,
									const VkDependencyInfo* pDependencyInfo) {
	_mvkEvent = (MVKEvent*)event;

	return VK_SUCCESS;
}

void MVKCmdSetEvent::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->signalEvent(_mvkEvent, true);
}


#pragma mark -
#pragma mark MVKCmdResetEvent

VkResult MVKCmdResetEvent::setContent(MVKCommandBuffer* cmdBuff,
									  VkEvent event,
									  VkPipelineStageFlags2 stageMask) {
	_mvkEvent = (MVKEvent*)event;

	return VK_SUCCESS;
}

void MVKCmdResetEvent::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->signalEvent(_mvkEvent, false);
}


#pragma mark -
#pragma mark MVKCmdWaitEvents

template <size_t N>
VkResult MVKCmdWaitEvents<N>::setContent(MVKCommandBuffer* cmdBuff,
										 uint32_t eventCount,
										 const VkEvent* pEvents,
										 const VkDependencyInfo* pDependencyInfos) {
	_mvkEvents.clear();	// Clear for reuse
	_mvkEvents.reserve(eventCount);
	for (uint32_t i = 0; i < eventCount; i++) {
		_mvkEvents.push_back((MVKEvent*)pEvents[i]);
	}

	return VK_SUCCESS;
}

template <size_t N>
VkResult MVKCmdWaitEvents<N>::setContent(MVKCommandBuffer* cmdBuff,
										 uint32_t eventCount,
										 const VkEvent* pEvents,
										 VkPipelineStageFlags srcStageMask,
										 VkPipelineStageFlags dstStageMask,
										 uint32_t memoryBarrierCount,
										 const VkMemoryBarrier* pMemoryBarriers,
										 uint32_t bufferMemoryBarrierCount,
										 const VkBufferMemoryBarrier* pBufferMemoryBarriers,
										 uint32_t imageMemoryBarrierCount,
										 const VkImageMemoryBarrier* pImageMemoryBarriers) {
	_mvkEvents.clear();	// Clear for reuse
	_mvkEvents.reserve(eventCount);
	for (uint32_t i = 0; i < eventCount; i++) {
		_mvkEvents.push_back((MVKEvent*)pEvents[i]);
	}

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdWaitEvents<N>::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->endCurrentMetalEncoding();
	for (MVKEvent* mvkEvt : _mvkEvents) {
		mvkEvt->encodeWait(cmdEncoder->_mtlCmdBuffer);
	}
}

template class MVKCmdWaitEvents<1>;
template class MVKCmdWaitEvents<8>;

