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
#include "MVKTestKnobs.h"
#include "MVKCmdRendering.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKImage.h"
#include "MVKBuffer.h"
#include "MVKAccelerationStructure.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"


// Test-only diagnostic knob for image-barrier consolidation. Forces the barrier-elision predicate
// TRUE, i.e. restores the pre-fork behaviour in which an Image barrier is as consolidation-
// eligible as a Memory or Buffer one. predicate exists because a VkImageMemoryBarrier may carry a
// layout transition, which an in-encoder memoryBarrierWithScope: cannot perform, so it is the
// last predicate still gating the xstage path. With this armed, inelig[type] stops being
// reported at all (reportBarrierStats prints a predicate only when its counter is non-zero),
// which is what the gate's knob-ON arm asserts. Default off; never set it outside the gate.
// diagnostic hook blocking Image barrier consolidation (predicate) so regression fails.
static bool mvkBarConsTestBlockImageBarriers() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_BARCONS_TEST_BLOCK_IMAGE_BARRIERS");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// diagnostic hook forcing the Compute dst-stage bit so consolidateComputeBarrier emits
// memoryBarrierWithScope even when no barrier targets Compute.
static bool mvkBarConsTestForceDstScope() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_BARCONS_TEST_FORCE_DST_SCOPE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// diagnostic hook restoring the narrow shader-write -> shader-read renderpass restart predicate.
static bool mvkCmdBarTestLegacyInPassRestart() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_CMDBAR_TEST_LEGACY_INPASS_RESTART");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// diagnostic hook skipping execution-only / unlabeled-WAR in-render-pass restarts.
static bool mvkCmdBarTestSkipExecWarRestart() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_CMDBAR_TEST_SKIP_EXEC_WAR_RESTART");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// diagnostic hook restoring legacy consolidated barrier scope narrowing across heap-aliased resources.
static bool mvkBarConsTestNarrowHeapAliasScope() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_BARCONS_TEST_NARROW_HEAP_ALIAS_SCOPE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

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
	const size_t n = _secondaryCommandBuffers.size();
	if (n == 0) { return; }
	MVKCommand* prevOuter = cmdEncoder->getOuterPrimaryEncodeCmd();
	bool prevRem = cmdEncoder->remainingSecondaryCBsMayHaveObjectMesh();
	MVKSmallVector<uint8_t, 16> suffixOM(n, 0);
	bool anyOM = prevRem;
	for (size_t i = n; i-- > 0; ) {
		MVKCommandBuffer* sb = _secondaryCommandBuffers[i];
		if (!sb || sb->mayBindObjectMeshPipeline()) { anyOM = true; }
		suffixOM[i] = anyOM ? 1u : 0u;
	}
	MVKCommand* outerCmd = prevOuter ? prevOuter : static_cast<MVKCommand*>(this);
	for (size_t i = 0; i < n; i++) {
		if (cmdEncoder->shouldSkipOOMPass()) { break; }
		if (__builtin_expect(cmdEncoder->getCommandBuffer() && cmdEncoder->getCommandBuffer()->hasPendingImmediatePrefillDemotion(), 0)) { break; }
		cmdEncoder->setSecondaryExecutionContext(outerCmd, suffixOM[i] != 0u);
		cmdEncoder->encodeSecondary(_secondaryCommandBuffers[i]);
	}
	cmdEncoder->restoreSecondaryExecutionContext(prevOuter, prevRem);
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
	if (!mvkDvc || mvkSparseTestNoAliasCoherency()) { return false; }
	if (mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()) { return true; }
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

	const bool allowUnsafe = mvkDvc->isTBDRTestAllowUnsafeGapBarrier();
	if (!allowUnsafe && mvkDvc->isBarConsTestLegacyZeroSrc()) { return false; }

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
	const bool checkSparse = !mvkSparseTestNoAliasCoherency();
	if (checkSparse && mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()) {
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

template <size_t N>
VkResult MVKCmdPipelineBarrier<N>::setContent(MVKCommandBuffer* cmdBuff,
											  const VkDependencyInfo* pDependencyInfo) {
	_dependencyFlags = pDependencyInfo->dependencyFlags;
	_imageLayoutChangeMask = 0;
	_overflowImageLayoutChange = false;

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
		const size_t bIdx = _barriers.size();
		if (pDependencyInfo->pImageMemoryBarriers[i].oldLayout != pDependencyInfo->pImageMemoryBarriers[i].newLayout) {
			if (bIdx < 64u) { _imageLayoutChangeMask |= (1ull << bIdx); }
			else { _overflowImageLayoutChange = true; }
		}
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
	_imageLayoutChangeMask = 0;
	_overflowImageLayoutChange = false;

	_barriers.clear();	// Clear for reuse
	_barriers.reserve(memoryBarrierCount + bufferMemoryBarrierCount + imageMemoryBarrierCount);

	for (uint32_t i = 0; i < memoryBarrierCount; i++) {
		_barriers.emplace_back(pMemoryBarriers[i], srcStageMask, dstStageMask);
	}
	for (uint32_t i = 0; i < bufferMemoryBarrierCount; i++) {
		_barriers.emplace_back(pBufferMemoryBarriers[i], srcStageMask, dstStageMask);
	}
	for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
		const size_t bIdx = _barriers.size();
		if (pImageMemoryBarriers[i].oldLayout != pImageMemoryBarriers[i].newLayout) {
			if (bIdx < 64u) { _imageLayoutChangeMask |= (1ull << bIdx); }
			else { _overflowImageLayoutChange = true; }
		}
		_barriers.emplace_back(pImageMemoryBarriers[i], srcStageMask, dstStageMask);
	}
	if (memoryBarrierCount == 0 && bufferMemoryBarrierCount == 0 && imageMemoryBarrierCount == 0) {
		_barriers.emplace_back(srcStageMask, dstStageMask);
	}

	return VK_SUCCESS;
}

template <size_t N>
bool MVKCmdPipelineBarrier<N>::provablyConsolidatesIntoOpenCompute(MVKCommandEncoder* cmdEncoder) {
	if (!cmdEncoder || cmdEncoder->isInRenderPass()) { return false; }
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	if (!mvkDvc || !mvkDvc->barriersUseFences() || mvkDvc->getEncoderSerialFence()) { return false; }
	// Dry-run match of predicate + skipZeroSrcBarrier + sparse-alias exclusion (zero stats/state mutation).
	const bool e7 = MVKCommandEncoder::barConsTestE7PerCB()
		? !cmdEncoder->hasUnfencedPriorCompute()
		: mvkAreAllFlagsEnabled(cmdEncoder->_pEncodingContext->fenceSlots.updateDirtyBits, 1 << kMVKBarrierStageCompute);
	if (!e7) { return false; }
	const bool checkSparse = !mvkSparseTestNoAliasCoherency();
	if (checkSparse && mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()) { return false; }
	const bool activeSparseAlias = checkSparse &&
		(mvkDvc->hasActiveSparsePhysicalAliases() || mvkSparseAliasNeedsConservativeCheck(mvkDvc, cmdEncoder->_pEncodingContext));
	const bool legacyZeroSrc = mvkDvc->isBarConsTestLegacyZeroSrc();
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
			(b.type != MVKPipelineBarrier::Image || mvkBarConsTestBlockImageBarriers())) {
			return false;
		}
		if (activeSparseAlias) {
			// Conservative on Memory barriers: an intermediate scanned bind could touch a SPARSE_ALIASED set.
			if (b.type == MVKPipelineBarrier::Memory) {
				if (mvkBarrierCoversSparseAlias(b, false, mvkDvc, cmdEncoder->_pEncodingContext, true)) { return false; }
			} else if (mvkBarrierCoversSparseAlias(b, barrierHasLayoutChange(i), mvkDvc, cmdEncoder->_pEncodingContext, false, false, cmdEncoder->hasBoundDescriptorBuffers())) {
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
	    !mvkDvc->isBarConsTestNoSubsumedXStage()) {
		constexpr uint64_t kInEncSrc = (1ull << kMVKBarrierStageCompute);
		const bool targetsComputeOrCopy =
			MVKCommandEncoder::subsumedXStageTargetsComputeOrCopy(totalSrcStages & kInEncSrc, totalDstStages, dstBySrc);
		const bool copyGuardOk =
			((totalSrcStages & (1ull << kMVKBarrierStageCopy)) == 0ull) ||
			!MVKCommandEncoder::mvkBarConsTestSplitInlineCopy();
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
	// Proposal B: verified zero-source non-attachment gap barrier inside a coalesced dynamic
	// rendering chain — zero GPU producers, zero host sync/pull, zero active-attachment aliasing.
	// Skip memoryBarrierWithScope, fence matrix, and TBDR restart; run pure-CPU layout tracking only.
	if (cmdEncoder->isInCoalescedRenderGap()) {
		for (auto& b : _barriers) {
			if (b.type == MVKPipelineBarrier::Image && b.mvkImage) {
				b.mvkImage->applyImageMemoryBarrier(b, cmdEncoder, kMVKCommandUsePipelineBarrier);
			}
		}
		return;
	}
	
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

	const bool wasInRenderPass = (cmdEncoder->_mtlRenderEncoder != nil);
	bool hasSparseAliasBarrier = false;
	if (!mvkSparseTestNoAliasCoherency()) {
		MVKDevice* mvkDvc = cmdEncoder->getDevice();
		MVKCommandEncodingContext* ctx = cmdEncoder->_pEncodingContext;
		const bool canHitSparseAlias = mvkDvc->hasActiveSparsePhysicalAliases() ||
									   mvkSparseAliasNeedsConservativeCheck(mvkDvc, ctx);
		if (mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()) {
			hasSparseAliasBarrier = true;
		} else if (canHitSparseAlias) {
			const bool hasBoundDB = cmdEncoder->hasBoundDescriptorBuffers();
			for (size_t i = 0; i < _barriers.size(); ++i) {
				if (mvkBarrierCoversSparseAlias(_barriers[i], barrierHasLayoutChange(i), mvkDvc, ctx, false, false, hasBoundDB)) {
					hasSparseAliasBarrier = true;
					break;
				}
			}
		}
		if (wasInRenderPass && hasSparseAliasBarrier && ctx) {
			ctx->activeCBHasUnsplitSparseAliasWrite = true;
		}
	}
	const bool forceSplitForSparseAlias = hasSparseAliasBarrier;

	if (!cmdEncoder->_mtlRenderEncoder && cmdEncoder->getDevice()->barriersUseFences()) {
		MVKDevice* mvkDvc = cmdEncoder->getDevice();
		const size_t barCount = _barriers.size();
		const bool instrumented = (!forceSplitForSparseAlias && cmdEncoder->barrierConsolidationInstrumented());
		const bool scanDeferFacts = (!forceSplitForSparseAlias && (instrumented || cmdEncoder->hasLiveBlitEncoder()));
		const bool legacyZeroSrc = mvkDvc->isBarConsTestLegacyZeroSrc();

		MVKSmallVector<uint64_t, N> srcStagesCache;
		MVKSmallVector<uint64_t, N> dstStagesCache;
		srcStagesCache.reserve(barCount);
		dstStagesCache.reserve(barCount);
		uint64_t totalSrcStages = 0;
		uint64_t totalDstStages = 0;
		uint8_t dstBySrc[kMVKBarrierStageCount] = {};
		bool omittedOM = false;
		bool hostFree = true;
		bool typesEligible = true;
		bool allSrcComputeLegacy = true;

		for (size_t i = 0; i < barCount; ++i) {
			MVKPipelineBarrier& b = _barriers[i];
			uint64_t bSrc = mvkBarrierSrcStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc);
			srcStagesCache.push_back(bSrc);
			totalSrcStages |= bSrc;
			if (bSrc != (1ull << kMVKBarrierStageCompute)) { allSrcComputeLegacy = false; }
			uint64_t bDst = 0;
			if (bSrc != 0 || legacyZeroSrc) {
				bool bOmittedOM = false;
				bDst = mvkBarrierDstStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc, &bOmittedOM);
				if (bOmittedOM && bSrc != 0) { omittedOM = true; }
				totalDstStages |= bDst;
				MVKCommandEncoder::accumulateBarrierDstBySrc(bSrc, bDst, dstBySrc);
			}
			dstStagesCache.push_back(bDst);
			if (hostFree && (bSrc == 0 || scanDeferFacts)) {
				if (mvkIsAnyFlagEnabled(b.dstStageMask, VK_PIPELINE_STAGE_HOST_BIT) ||
					mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT) ||
					(b.type == MVKPipelineBarrier::Image && b.mvkImage && b.mvkImage->needsHostSyncOrPull(b))) {
					hostFree = false;
				}
			}
			if (scanDeferFacts) {
				if (b.type != MVKPipelineBarrier::None && b.type != MVKPipelineBarrier::Memory &&
					b.type != MVKPipelineBarrier::Buffer &&
					(b.type != MVKPipelineBarrier::Image || mvkBarConsTestBlockImageBarriers())) { typesEligible = false; }
			}
		}

		// Pure srcStageMask == VK_PIPELINE_STAGE_2_NONE barriers have no GPU producer to wait on,
		// so skip splitting the compute encoder, stats accounting, and setBarrier() when host-free.
		const bool skipZeroSrcBarrier = (!forceSplitForSparseAlias && hostFree && totalSrcStages == 0 && !legacyZeroSrc);

		if (!skipZeroSrcBarrier) {
			// Compute-barrier consolidation (design; initial profiling earlier,
			// ).
			//
			// Only the per-barrier facts predicate are visible here; the rest of predicate is
			// encoder state, read inside evalComputeBarrierConsolidation. predicate pins every
			// barrier's source to the Compute bucket exactly: an in-encoder memory barrier can
			// only order producers living in THIS encoder, a Copy/Vertex/AS source names work in
			// some earlier one, and TOP/BOTTOM/ALL_COMMANDS fan out across buckets and so fail it
			// automatically. RAY_TRACING_SHADER maps into the Compute bucket and is allowed.
			//
			// Skipped entirely in the default configuration: with neither the stats env nor the
			// knob armed nothing reads the verdict, and this pass over the barrier list would be
			// pure added cost on the very hot path this change exists to relieve.
			bool consolidate = false;
			if (instrumented) {
				if (MVKCommandEncoder::barrierStatsEnabled()) {
					for (uint64_t bSrc : srcStagesCache) {
						if (bSrc != 0 || legacyZeroSrc) {
							cmdEncoder->noteBarrierSrcMask(bSrc);
						}
					}
				}
				const bool srcAllCompute = legacyZeroSrc ? allSrcComputeLegacy : (totalSrcStages == (1ull << kMVKBarrierStageCompute));
				consolidate = cmdEncoder->evalComputeBarrierConsolidation(typesEligible, hostFree, srcAllCompute,
																		  totalSrcStages, totalDstStages, dstBySrc);
			}

			if (consolidate) {
				// Fold into the live encoder instead of ending it. The scoped barrier orders any
				// later dispatch in this same encoder (explicit even under serial dispatch, and
				// correct if the dispatch type ever becomes concurrent); every other consumer
				// reaches its encoder through endCurrentMetalEncoding(), which synthesizes the
				// matrix setBarrier() from the masks accumulated here — no path to a consumer
				// skips the synthesis, because Metal allows one active encoder per CB.
				const bool narrowTest = mvkBarConsTestNarrowHeapAliasScope();
				const bool concurrentWiden = cmdEncoder->liveComputeEncoderIsConcurrent() &&
											 !MVKCommandEncoder::concurrentTestNoScopeWidening() &&
											 !narrowTest;
				MTLBarrierScope scope = concurrentWiden ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures) : MTLBarrierScope(0);
				uint64_t srcStages = 0;
				uint64_t dstStages = totalDstStages;
				for (size_t i = 0; i < barCount; ++i) {
					uint64_t bSrc = srcStagesCache[i];
					if (bSrc == 0 && !legacyZeroSrc) { continue; }
					const auto& b = _barriers[i];
					if (concurrentWiden) {
						// consolidateComputeBarrier() unconditionally widens concurrent compute encoders
						// to Buffers | Textures; skip per-barrier alias/atomic scans on this hot path.
					} else if (narrowTest) {
						scope |= mvkMTLBarrierScopeFromVkAccessFlags(b.srcAccessMask);
						scope |= mvkMTLBarrierScopeFromVkAccessFlags(b.dstAccessMask);
						if (b.type == MVKPipelineBarrier::Image) {
							scope |= MTLBarrierScopeTextures;
							if (b.mvkImage && b.mvkImage->hasTexelBuffer()) { scope |= MTLBarrierScopeBuffers; }
						}
					} else if (b.type == MVKPipelineBarrier::Buffer) {
						MTLBarrierScope bScope = MTLBarrierScopeBuffers;
						VkAccessFlags2 both = b.srcAccessMask | b.dstAccessMask;
						if ( !b.mvkBuffer ||
							 mvkIsAnyFlagEnabled(both, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) ||
							 mvkIsAnyFlagEnabled(b.mvkBuffer->getUsage(), VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) ||
							 b.mvkBuffer->mayAliasImageMemory() ) {
							bScope |= MTLBarrierScopeTextures;
						}
						scope |= bScope;
					} else if (b.type == MVKPipelineBarrier::Image) {
						MTLBarrierScope bScope = MTLBarrierScopeTextures;
						if ( !b.mvkImage ||
							 b.mvkImage->hasTexelBuffer() ||
							 b.mvkImage->mayAliasBufferMemory() ) {
							bScope |= MTLBarrierScopeBuffers;
						}
						scope |= bScope;
					} else {
						MTLBarrierScope bScope = mvkConsolidatedComputeScopeFromAccess2(b.srcAccessMask) |
												 mvkConsolidatedComputeScopeFromAccess2(b.dstAccessMask);
						if (bScope == MTLBarrierScope(0)) {
							bScope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
						}
						scope |= bScope;
					}
					srcStages |= bSrc;
				}
				// RenderTargets scope is render-encoder-only; and an access pair that maps to no
				// scope at all must still order, so fall back to the full non-render scope.
				scope &= (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
				if (scope == MTLBarrierScope(0)) { scope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures; }
				if (mvkBarConsTestForceDstScope()) {
					dstStages |= (1ull << kMVKBarrierStageCompute);
					for (int s = 0; s < kMVKBarrierStageCount; ++s) {
						if (dstBySrc[s] != 0u) {
							dstBySrc[s] |= static_cast<uint8_t>(1u << kMVKBarrierStageCompute);
						}
					}
				}

				if (omittedOM && srcStages != 0) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
				cmdEncoder->consolidateComputeBarrier(scope, srcStages, dstStages, dstBySrc);
			} else if (!forceSplitForSparseAlias &&
					   cmdEncoder->canDeferBlitEncoderBarrier(typesEligible, hostFree, totalSrcStages, totalDstStages, dstBySrc)) {
				// Defer non-Copy-dst barrier onto open MTLBlitCommandEncoder.
				// endCurrentMetalEncoding() flushes per-source pending barriers into the fence
				// matrix before any downstream consumer encoder opens; hostFree guarantees
				// applyImageMemoryBarrier() below is pure-CPU layout tracking only.
				if (omittedOM && totalSrcStages != 0) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
				for (size_t i = 0; i < barCount; ++i) {
					const uint64_t bSrc = srcStagesCache[i];
					if (bSrc == 0 && !legacyZeroSrc) { continue; }
					cmdEncoder->recordPendingBarrier(bSrc, dstStagesCache[i]);
				}
			} else {
				cmdEncoder->endCurrentMetalEncoding();

				if (omittedOM) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
				bool coversCompute = false;
				for (size_t i = 0; i < barCount; ++i) {
					uint64_t sourceStageMask = srcStagesCache[i];
					uint64_t destStageMask = dstStagesCache[i];
					cmdEncoder->setBarrier(sourceStageMask, destStageMask);
					if (mvkIsAnyFlagEnabled(sourceStageMask, 1ull << kMVKBarrierStageCompute) &&
						mvkIsAnyFlagEnabled(destStageMask, 1ull << kMVKBarrierStageCompute)) {
						coversCompute = true;
					}
				}
				// Pre- predicate bookkeeping, read only under MVK_BARCONS_TEST_E7_PER_CB. The shipped predicate is the
				// Compute stage's fence dirty bit, which setBarrier() above sets for every Compute source.
				if (coversCompute && MVKCommandEncoder::barConsTestE7PerCB()) { cmdEncoder->noteLegacyComputeBarrier(); }
			}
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
	//
	// a SHADER-WRITE -> SHADER-READ dependency on a non-attachment resource also needs the
	// split, and it does NOT arrive with VK_DEPENDENCY_BY_REGION_BIT. Vulkan forbids buffer barriers
	// and non-attachment image barriers inside a render pass (VUID-vkCmdPipelineBarrier-*-01178 /
	// -04073), so an app ordering, say, a task-shader storage-image write against a later draw's
	// mesh-shader read has only ONE legal expression: a plain VkMemoryBarrier under a subpass SELF
	// dependency, whose dependencyFlags the app is free to leave 0 — which is exactly what
	// mesh_shader.ext.synchronization.task_to_mesh.*.subpass_dependency does. Keyed on the ACCESS
	// masks rather than on BY_REGION for that reason. Instead added SHADER_READ to the BY_REGION
	// arm; that arm never fires for this shape, and measurement confirmed it moved no test
	// (mesh_shader.ext.synchronization remained 80 P / 1 F), so it is
	// reverted here rather than left widening a hot path for nothing.
	//
	// This stays narrow on purpose: a barrier is only legal inside a render pass when the subpass
	// declares a matching self dependency, so any barrier we see here is already a deliberate app
	// sync point, not incidental traffic.
	if (cmdEncoder->_mtlRenderEncoder && mtlFeats.tileBasedDeferredRendering) {
		MVKRenderSubpass* curSubpass = cmdEncoder->getSubpass();
		const bool inFBFetchEncoder = curSubpass &&
			!cmdEncoder->isInUnfusedSubpassEncoder() &&
			(cmdEncoder->isDynamicRendering()
				? cmdEncoder->isInDynamicLocalReadAttIdxMode()
				: curSubpass->getFusedSubpassGroup().usesFramebufferFetch);
		const bool byRegionFlagSet = mvkIsAnyFlagEnabled(_dependencyFlags, VK_DEPENDENCY_BY_REGION_BIT);
		const bool noByRegionElideKnob = cmdEncoder->getDevice()->isFBFetchTestNoByRegionElide();
		auto& activeAtts = cmdEncoder->getAttachments();

		auto canElideFBFetchColorByRegionBarrier = [&](size_t barIdx, const MVKPipelineBarrier& b, const char** outReason) -> bool {
			if (!inFBFetchEncoder) { *outReason = "not_fbfetch_encoder"; return false; }
			if (noByRegionElideKnob) { *outReason = "no_by_region_knob"; return false; }
			if (hasSparseAliasBarrier) { *outReason = "sparse_alias"; return false; }
			if (!byRegionFlagSet) { *outReason = "no_by_region_bit"; return false; }

			// Strictly color-only BY_REGION stage & access masks (ZERO EARLY/LATE_FRAGMENT_TESTS or D/S write!).
			constexpr VkPipelineStageFlags2 kAllowedColorTileStages =
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
			constexpr VkAccessFlags2 kAllowedColorTileAccesses =
				VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
				VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
				VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;

			if (b.srcStageMask == 0u || (b.srcStageMask & ~kAllowedColorTileStages) != 0u ||
				b.dstStageMask == 0u || (b.dstStageMask & ~kAllowedColorTileStages) != 0u) {
				*outReason = "non_color_stage";
				return false;
			}
			if (mvkIsAnyFlagEnabled(b.srcStageMask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) &&
				!mvkIsAnyFlagEnabled(b.srcAccessMask, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
				*outReason = "frag_src_without_input_read";
				return false;
			}
			if (mvkIsAnyFlagEnabled(b.dstStageMask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) &&
				!mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
				*outReason = "frag_dst_without_input_read";
				return false;
			}
			if ((b.srcAccessMask & ~kAllowedColorTileAccesses) != 0u ||
				(b.dstAccessMask & ~kAllowedColorTileAccesses) != 0u) {
				*outReason = "non_color_access";
				return false;
			}
			if (b.srcAccessMask == 0u && b.dstAccessMask == 0u) {
				*outReason = "exec_only";
				return false;
			}
			if (b.type == MVKPipelineBarrier::Memory) {
				*outReason = "ok_mem";
				return true;
			}
			if (b.type == MVKPipelineBarrier::Image) {
				if (!b.mvkImage || b.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
					*outReason = "non_color_image";
					return false;
				}
				const bool layoutOk = (b.newLayout != VK_IMAGE_LAYOUT_GENERAL) ||
									  !this->hasBarrierLayoutChange(barIdx);
				if (!layoutOk) {
					*outReason = "general_layout_transition";
					return false;
				}
				bool matchesActiveFBFetchColor = false;
				if (cmdEncoder->isDynamicRendering()) {
					const uint32_t caCnt = curSubpass->getColorAttachmentCount();
					for (uint32_t caIdx = 0; caIdx < caCnt; ++caIdx) {
						uint32_t rpAtt = curSubpass->getColorAttachmentIndex(caIdx);
						if (rpAtt != VK_ATTACHMENT_UNUSED && rpAtt < activeAtts.size() &&
							activeAtts[rpAtt] && activeAtts[rpAtt]->getImage() == b.mvkImage) {
							matchesActiveFBFetchColor = true;
							break;
						}
					}
				} else {
					const MVKFusedSubpassGroup& grp = curSubpass->getFusedSubpassGroup();
					for (uint32_t u = 0; u < grp.unifiedColorSlotCount; ++u) {
						uint32_t rpAtt = grp.unifiedColorRPAtts[u];
						if (rpAtt != VK_ATTACHMENT_UNUSED && rpAtt < activeAtts.size() &&
							activeAtts[rpAtt] && activeAtts[rpAtt]->getImage() == b.mvkImage &&
							curSubpass->isColorAttachmentFramebufferFetchedInGroup(u)) {
							matchesActiveFBFetchColor = true;
							break;
						}
					}
				}
				if (!matchesActiveFBFetchColor) {
					*outReason = "non_fbfetch_image";
					return false;
				}
				*outReason = "ok_img";
				return true;
			}
			*outReason = "non_mem_or_img";
			return false;
		};

		auto canElideReadOnlyDSByRegionBarrier = [&](const MVKPipelineBarrier& b, const char** outReason) -> bool {
			if (!curSubpass) { *outReason = "no_subpass"; return false; }
			if (cmdEncoder->getDevice()->isFBFetchTestDisabled()) { *outReason = "fbfetch_disabled"; return false; }
			if (noByRegionElideKnob) { *outReason = "no_by_region_knob"; return false; }
			if (mvkCmdBarTestLegacyInPassRestart()) { *outReason = "legacy_inpass_knob"; return false; }
			if (hasSparseAliasBarrier) { *outReason = "sparse_alias"; return false; }
			if (!byRegionFlagSet) { *outReason = "no_by_region_bit"; return false; }
			if (b.type != MVKPipelineBarrier::Memory) { *outReason = "non_memory"; return false; }
			if (b.srcStageMask == 0u || (b.srcStageMask & ~kMVKRODSPureRARSrcStages) != 0u) {
				*outReason = "ro_ds_src_stage";
				return false;
			}
			if (b.dstStageMask != kMVKRODSPureRARDstStages) {
				*outReason = "ro_ds_dst_stage";
				return false;
			}
			if (b.srcAccessMask == 0u || (b.srcAccessMask & ~kMVKRODSPureRARSrcAccesses) != 0u) {
				*outReason = "ro_ds_src_access";
				return false;
			}
			if (b.dstAccessMask == 0u || (b.dstAccessMask & ~kMVKRODSPureRARDstAccesses) != 0u) {
				*outReason = "ro_ds_dst_access";
				return false;
			}
			if (cmdEncoder->didClearDSAspectInPass(false) || cmdEncoder->didClearDSAspectInPass(true)) {
				*outReason = "ro_ds_prior_clear";
				return false;
			}
			if (!curSubpass->hasOnlyStrictColorAndReadOnlyDSLayouts(/*requireFBFetchForColorSelfInput=*/true, inFBFetchEncoder)) {
				*outReason = "ro_ds_layout";
				return false;
			}
			if (!cmdEncoder->isDynamicRendering() && inFBFetchEncoder) {
				const MVKFusedSubpassGroup& grp = curSubpass->getFusedSubpassGroup();
				if ((grp.depthRPAtt != VK_ATTACHMENT_UNUSED && !grp.isDepthReadOnlyAcrossGroup) ||
					(grp.stencilRPAtt != VK_ATTACHMENT_UNUSED && !grp.isStencilReadOnlyAcrossGroup)) {
					*outReason = "ro_ds_group_writable";
					return false;
				}
				MVKRenderPass* rp = curSubpass->getRenderPass();
				if (!rp) { *outReason = "no_renderpass"; return false; }
				for (uint32_t spIdx = grp.firstSubpass; spIdx <= grp.lastSubpass; ++spIdx) {
					MVKRenderSubpass* sp = rp->getSubpass(spIdx);
					if (!sp || !sp->hasOnlyStrictColorAndReadOnlyDSLayouts(/*requireFBFetchForColorSelfInput=*/true, /*inFBFetchEncoder=*/true)) {
						*outReason = "ro_ds_group_layout";
						return false;
					}
				}
			}
			*outReason = "ok_ro_ds_rar";
			return true;
		};

		constexpr VkPipelineStageFlags2 kRODSChainSrcStages =
			VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
			VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		constexpr VkPipelineStageFlags2 kRODSChainDstStages =
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
			VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

		bool needsRenderpassRestart = false;
		const char* obsRejectReason = nullptr;
		uint32_t elidedColorCount = 0u;
		uint32_t elidedRODSCount = 0u;
		const char* firstElidedColorReason = nullptr;
		bool hasNonRestartingRODSChainBarrier = false;
		for (size_t barIdx = 0; barIdx < _barriers.size(); ++barIdx) {
			auto& b = _barriers[barIdx];
			const char* elideReason = nullptr;
			if (canElideFBFetchColorByRegionBarrier(barIdx, b, &elideReason)) {
				elidedColorCount++;
				if (!firstElidedColorReason) { firstElidedColorReason = elideReason; }
				if (mvkIsAnyFlagEnabled(b.srcStageMask, kRODSChainSrcStages) &&
					mvkIsAnyFlagEnabled(b.dstStageMask, kRODSChainDstStages)) {
					hasNonRestartingRODSChainBarrier = true;
				}
				continue;
			}
			const char* roDSReason = nullptr;
			if (canElideReadOnlyDSByRegionBarrier(b, &roDSReason)) {
				elidedRODSCount++;
				continue;
			}
			const char* effRejectReason = (b.type == MVKPipelineBarrier::Memory && b.dstStageMask == kMVKRODSPureRARDstStages)
				? roDSReason : elideReason;
			if (b.type == MVKPipelineBarrier::Image && b.newLayout == VK_IMAGE_LAYOUT_GENERAL) {
				needsRenderpassRestart = true;
				obsRejectReason = effRejectReason;
				break;
			}
			if (mvkIsAnyFlagEnabled(_dependencyFlags, VK_DEPENDENCY_BY_REGION_BIT) &&
				mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_INPUT_ATTACHMENT_READ_BIT)) {

				needsRenderpassRestart = true;
				obsRejectReason = effRejectReason;
				break;
			}
			if (mvkCmdBarTestLegacyInPassRestart()) {
				// Diagnostic narrow check: only Memory/Image shader-write -> shader-read.
				if ((b.type == MVKPipelineBarrier::Memory || b.type == MVKPipelineBarrier::Image) &&
					mvkIsAnyFlagEnabled(b.srcAccessMask, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) &&
					mvkIsAnyFlagEnabled(b.dstAccessMask, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
														 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)) {

					needsRenderpassRestart = true;
					obsRejectReason = effRejectReason;
					break;
				}
			} else if (b.type == MVKPipelineBarrier::Memory ||
					   b.type == MVKPipelineBarrier::Buffer ||
					   b.type == MVKPipelineBarrier::Image ||
					   b.type == MVKPipelineBarrier::None) {
				// + exact data- and execution-hazard predicate (RAW, WAW, and Vulkan §7.1
				// execution-only / half-labeled WAR) across None, Memory, Buffer, and Image barriers
				// inside an active Metal render pass, while skipping stage-empty (NONE/TOP/BOTTOM)
				// no-ops and explicit Read-After-Read (RAR) barriers.
				constexpr VkPipelineStageFlags2 kMVKInRenderPassActiveStageMask =
					VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
					VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
					VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
					VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
					VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
					VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
					VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
					VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
					VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
					VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
					VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
					VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
					VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
					VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
					VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
					VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
					VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
					VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
				constexpr VkAccessFlags2 kMVKInRenderPassWriteAccessMask =
					VK_ACCESS_2_SHADER_WRITE_BIT |
					VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
					VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
					VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
					VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
					VK_ACCESS_2_MEMORY_WRITE_BIT;
				constexpr VkAccessFlags2 kMVKInRenderPassReadAccessMask =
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
					VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
					VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
					VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
					VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
					VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
					VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
					VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
					VK_ACCESS_2_MEMORY_READ_BIT;
				const bool hasActiveSrcStage = mvkIsAnyFlagEnabled(b.srcStageMask, kMVKInRenderPassActiveStageMask);
				const bool hasActiveDstStage = mvkIsAnyFlagEnabled(b.dstStageMask, kMVKInRenderPassActiveStageMask);
				const bool hasWriteInSrc = mvkIsAnyFlagEnabled(b.srcAccessMask, kMVKInRenderPassWriteAccessMask);
				const bool hasReadInSrc = mvkIsAnyFlagEnabled(b.srcAccessMask, kMVKInRenderPassReadAccessMask);
				const bool hasWriteInDst = mvkIsAnyFlagEnabled(b.dstAccessMask, kMVKInRenderPassWriteAccessMask);
				const bool hasReadInDst = mvkIsAnyFlagEnabled(b.dstAccessMask, kMVKInRenderPassReadAccessMask);
				const bool hasLabeledDataHazard =
					(hasWriteInSrc && (hasReadInDst || hasWriteInDst)) || (hasReadInSrc && hasWriteInDst);
				const bool isPureReadToRead =
					(b.srcAccessMask != 0 && !hasWriteInSrc && (b.srcAccessMask & ~kMVKInRenderPassReadAccessMask) == 0) &&
					(b.dstAccessMask != 0 && !hasWriteInDst && (b.dstAccessMask & ~kMVKInRenderPassReadAccessMask) == 0);
				const bool hasExecOrWarHazard =
					hasActiveSrcStage && hasActiveDstStage && !isPureReadToRead && !mvkCmdBarTestSkipExecWarRestart();
				if ((b.type != MVKPipelineBarrier::None && hasLabeledDataHazard) || hasExecOrWarHazard) {
					needsRenderpassRestart = true;
					obsRejectReason = effRejectReason;
					break;
				}
			}
			// Non-restarting barrier (e.g. explicit isPureReadToRead): check if it chains after an elided RO-D/S barrier.
			if (mvkIsAnyFlagEnabled(b.srcStageMask, kRODSChainSrcStages) &&
				mvkIsAnyFlagEnabled(b.dstStageMask, kRODSChainDstStages)) {
				hasNonRestartingRODSChainBarrier = true;
			}
		}
		if (hasSparseAliasBarrier) {
			needsRenderpassRestart = true;
			obsRejectReason = "sparse_alias";
		}
		if (!needsRenderpassRestart) {
			if (elidedRODSCount > 0u) {
				cmdEncoder->noteElidedRODSBarrierInPass();
				if (__builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
					fprintf(stderr, "FBFETCH_BYREGION elided=1 reason=ok_ro_ds_rar\n");
					fflush(stderr);
				}
			}
			if (elidedColorCount > 0u && __builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
				fprintf(stderr, "FBFETCH_BYREGION elided=1 reason=%s\n", firstElidedColorReason);
				fflush(stderr);
			}
			if (hasNonRestartingRODSChainBarrier && cmdEncoder->hasElidedRODSBarrierInPass()) {
				cmdEncoder->latchPendingRODSChainGuard();
			}
		}
		if (needsRenderpassRestart && inFBFetchEncoder && __builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
			fprintf(stderr, "FBFETCH_BYREGION elided=0 reason=%s\n", obsRejectReason ? obsRejectReason : "restart");
			fflush(stderr);
		}
		if (needsRenderpassRestart && __builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
			static std::atomic<uint32_t> sObsInPassBarrierCount{0};
			if (sObsInPassBarrierCount.fetch_add(1u, std::memory_order_relaxed) < 32u) {
				const uint32_t spIdx = curSubpass ? curSubpass->getSubpassIndex() : 0u;
				for (size_t bi = 0; bi < _barriers.size(); ++bi) {
					const auto& bb = _barriers[bi];
					fprintf(stderr, "FBFETCH_INPASS_BARRIER sp=%u dyn=%u inFB=%u reason=%s depFlags=0x%x bar[%zu] type=%u srcStage=0x%llx dstStage=0x%llx srcAccess=0x%llx dstAccess=0x%llx aspect=0x%x newLayout=%d layoutChg=%u\n",
							spIdx, cmdEncoder->isDynamicRendering() ? 1u : 0u, inFBFetchEncoder ? 1u : 0u,
							obsRejectReason ? obsRejectReason : "restart",
							uint32_t(_dependencyFlags), bi, uint32_t(bb.type),
							(unsigned long long)bb.srcStageMask, (unsigned long long)bb.dstStageMask,
							(unsigned long long)bb.srcAccessMask, (unsigned long long)bb.dstAccessMask,
							uint32_t(bb.aspectMask), int(bb.newLayout), this->hasBarrierLayoutChange(bi) ? 1u : 0u);
				}
				fflush(stderr);
			}
		}
		if (needsRenderpassRestart) {
			cmdEncoder->encodeStoreActions(true);
			// the fence matrix above is skipped while a render encoder is open, so record the barrier HERE,
			// in the required order (close, record, open): the closing render encoder rotates and updates its Vertex and
			// Fragment fences, setBarrier() points the restarted encoder's waits at those slots, and its own close
			// in beginMetalRenderPass is then a nil walk. Before (and under MVK_SELFDEP_TEST_NO_RESTART_BARRIER)
			// the restarted encoder waited slots this pass never wrote. A dynamic-rendering barrier takes this path too.
			if (cmdEncoder->getDevice()->barriersUseFences() && !MVKCommandEncoder::selfDepTestNoRestartBarrier()) {
				MVKDevice* mvkDvc = cmdEncoder->getDevice();
				cmdEncoder->endCurrentMetalEncoding();	// render encoder (+ any occlusion accumulate) closes HERE: V/F rotate + update + deferred drain
				for (auto& b : _barriers) {
					bool omittedOM = false;
					uint64_t srcMask = mvkBarrierSrcStagesFromPipelineStageFlags(b.srcStageMask, mvkDvc);
					uint64_t dstMask = mvkBarrierDstStagesFromPipelineStageFlags(b.dstStageMask, mvkDvc, &omittedOM);
					if (srcMask != 0 && dstMask != 0) {
						if (omittedOM) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
						cmdEncoder->setBarrier(srcMask, dstMask);
					}
				}
				cmdEncoder->setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
			}
			if (hasSparseAliasBarrier) {
				cmdEncoder->endCurrentMetalEncoding();
				cmdEncoder->splitMTLCommandBufferForSparseAlias();
			}
			cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);	// its own close is now a nil walk
		} else if (cmdEncoder->getDevice()->barriersUseFences() && !MVKCommandEncoder::selfDepTestNoRestartBarrier()) {
			// Defer unsplit in-pass barrier pairs so a subsequent mid-pass helper restart
			// (restartInternalMetalRenderPass) replays them after closing the prior render encoder.
			MVKDevice* mvkDvc = cmdEncoder->getDevice();
			for (auto& b : _barriers) {
				bool omittedOM = false;
				uint64_t srcMask = mvkBarrierSrcStagesFromPipelineStageFlags(b.srcStageMask, mvkDvc);
				uint64_t dstMask = mvkBarrierDstStagesFromPipelineStageFlags(b.dstStageMask, mvkDvc, &omittedOM);
				if (srcMask != 0 && dstMask != 0) {
					if (omittedOM) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
					cmdEncoder->deferInPassBarrierPair(srcMask, dstMask);
				}
			}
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

	if (forceSplitForSparseAlias && !wasInRenderPass) {
		cmdEncoder->splitMTLCommandBufferForSparseAlias();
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
	if (__builtin_expect(cmdBuff && cmdBuff->needsSwapchainPrefillTracking(), 0)) {
		for (uint32_t dsIdx = 0; dsIdx < setCount; dsIdx++) {
			MVKDescriptorSet* ds = _descriptorSets[dsIdx];
			if (!ds) { continue; }
			if (const auto* sr = ds->getColdRecords()) {
				if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
					cmdBuff->recordSwapchainDescriptorBind();
					if (cmdBuff->canDemoteImmediatePrefillBeforeFirstEncoder()) {
						cmdBuff->requestImmediatePrefillDemotion();
					}
					break;
				}
			}
		}
	}

	return VK_SUCCESS;
}

__attribute__((noinline))
static bool mvkTryDemotePrefillForSwapchainDescSets(MVKCommandEncoder* cmdEncoder,
													const MVKDescriptorSet* const* sets,
													size_t setCount) {
	MVKCommandBuffer* cb = cmdEncoder->getCommandBuffer();
	if (!cb || !cb->canDemoteImmediatePrefillBeforeFirstEncoder()) { return false; }
	for (size_t i = 0; i < setCount; ++i) {
		const MVKDescriptorSet* ds = sets[i];
		if (!ds) { continue; }
		if (const auto* sr = ds->getColdRecords()) {
			if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
				cb->recordSwapchainDescriptorBind();
				cb->requestImmediatePrefillDemotion();
				return true;
			}
		}
	}
	return false;
}

template <size_t N>
void MVKCmdBindDescriptorSetsStatic<N>::encode(MVKCommandEncoder* cmdEncoder) {
	encode(cmdEncoder, MVKArrayRef<uint32_t>());
}

template <size_t N>
void MVKCmdBindDescriptorSetsStatic<N>::encode(MVKCommandEncoder* cmdEncoder, MVKArrayRef<uint32_t> dynamicOffsets) {
	if (__builtin_expect(cmdEncoder->isEncodingSecondary() && cmdEncoder->isPrefillingCommandBuffer() && cmdEncoder->getDevice()->hasAnySwapchainImage(), 0)) {
		if (mvkTryDemotePrefillForSwapchainDescSets(cmdEncoder, _descriptorSets.data(), _descriptorSets.size())) { return; }
	}
	if (cmdEncoder->hasAnyDescriptorBufferSet()) [[unlikely]] {
		cmdEncoder->clearDescriptorBufferSets(_pipelineBindPoint, _firstSet, static_cast<uint32_t>(_descriptorSets.size()));
	}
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
	const bool trackSwapchainPrefill =
		cmdBuff && cmdBuff->needsSwapchainPrefillTracking() && !mvkDescTestEagerSwapchainView();
	bool latchedSwapchainPrefill = false;
	for (uint32_t dwIdx = 0; dwIdx < descriptorWriteCount; dwIdx++) {
		_descriptorWrites.push_back(pDescriptorWrites[dwIdx]);
		VkWriteDescriptorSet& descWrite = _descriptorWrites.back();
		// Make a copy of the associated data.
		if (descWrite.pImageInfo) {
			auto* pNewImageInfo = new VkDescriptorImageInfo[descWrite.descriptorCount];
			std::copy_n(descWrite.pImageInfo, descWrite.descriptorCount, pNewImageInfo);
			descWrite.pImageInfo = pNewImageInfo;
			if (__builtin_expect(trackSwapchainPrefill && !latchedSwapchainPrefill, 0)) {
				switch (descWrite.descriptorType) {
					case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
					case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
					case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
					case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
						for (uint32_t imgIdx = 0; imgIdx < descWrite.descriptorCount; ++imgIdx) {
							auto* iv = reinterpret_cast<MVKImageView*>(pNewImageInfo[imgIdx].imageView);
							if (iv && iv->isSwapchainImageView()) {
								cmdBuff->recordSwapchainDescriptorBind();
								if (cmdBuff->canDemoteImmediatePrefillBeforeFirstEncoder()) {
									cmdBuff->requestImmediatePrefillDemotion();
								}
								latchedSwapchainPrefill = true;
								break;
							}
						}
						break;
					default:
						break;
				}
			}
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
	if (cmdEncoder->hasAnyDescriptorBufferSet()) [[unlikely]] {
		cmdEncoder->clearDescriptorBufferSets(_pipelineBindPoint, _set, 1u);
	}
	cmdEncoder->clearPushSwapchainTexEntries(MVKCommandEncoder::descriptorBufferBindPointIndex(_pipelineBindPoint));
	cmdEncoder->getState().pushDescriptorSet(_pipelineBindPoint, _pipelineLayout, _set, static_cast<uint32_t>(_descriptorWrites.size()), _descriptorWrites.data());
	if (__builtin_expect(cmdEncoder->isEncodingSecondary() && cmdEncoder->isPrefillingCommandBuffer() && cmdEncoder->getDevice()->hasAnySwapchainImage(), 0)) {
		if (MVKCommandBuffer* cb = cmdEncoder->getCommandBuffer()) {
			if (cb->canDemoteImmediatePrefillBeforeFirstEncoder()) {
				if (const MVKDescriptorSet* pushDS = cmdEncoder->getState().getPushDescriptorSet(_pipelineBindPoint)) {
					if (const auto* sr = pushDS->getColdRecords()) {
						if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
							cb->recordSwapchainDescriptorBind();
							cb->requestImmediatePrefillDemotion();
						}
					}
				}
			}
		}
	}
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
	if (__builtin_expect(cmdBuff && cmdBuff->needsSwapchainPrefillTracking() && !mvkDescTestEagerSwapchainView() && _descUpdateTemplate && _pData, 0)) {
		bool latched = false;
		for (uint32_t i = 0; i < _descUpdateTemplate->getNumberOfEntries() && !latched; ++i) {
			const VkDescriptorUpdateTemplateEntry* e = _descUpdateTemplate->getEntry(i);
			switch (e->descriptorType) {
				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
					const char* base = static_cast<const char*>(_pData) + e->offset;
					for (uint32_t j = 0; j < e->descriptorCount; ++j) {
						const auto* info = reinterpret_cast<const VkDescriptorImageInfo*>(base + j * e->stride);
						auto* iv = reinterpret_cast<MVKImageView*>(info->imageView);
						if (iv && iv->isSwapchainImageView()) {
							cmdBuff->recordSwapchainDescriptorBind();
							if (cmdBuff->canDemoteImmediatePrefillBeforeFirstEncoder()) {
								cmdBuff->requestImmediatePrefillDemotion();
							}
							latched = true;
							break;
						}
					}
					break;
				}
				default:
					break;
			}
		}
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
	if (cmdEncoder->hasAnyDescriptorBufferSet() && _descUpdateTemplate) [[unlikely]] {
		cmdEncoder->clearDescriptorBufferSets(_descUpdateTemplate->getBindPoint(), _set, 1u);
	}
	if (_descUpdateTemplate) {
		cmdEncoder->clearPushSwapchainTexEntries(MVKCommandEncoder::descriptorBufferBindPointIndex(_descUpdateTemplate->getBindPoint()));
	}
	cmdEncoder->getState().pushDescriptorSet(_descUpdateTemplate, _pipelineLayout, _set, _pData);
	if (__builtin_expect(cmdEncoder->isEncodingSecondary() && cmdEncoder->isPrefillingCommandBuffer() && _descUpdateTemplate && cmdEncoder->getDevice()->hasAnySwapchainImage(), 0)) {
		if (MVKCommandBuffer* cb = cmdEncoder->getCommandBuffer()) {
			if (cb->canDemoteImmediatePrefillBeforeFirstEncoder()) {
				const VkPipelineBindPoint bp = _descUpdateTemplate->getBindPoint();
				if (const MVKDescriptorSet* pushDS = cmdEncoder->getState().getPushDescriptorSet(bp)) {
					if (const auto* sr = pushDS->getColdRecords()) {
						if (__builtin_expect(sr->swapchainStageMask.load(std::memory_order_acquire) != 0u, 0)) {
							cb->recordSwapchainDescriptorBind();
							cb->requestImmediatePrefillDemotion();
						}
					}
				}
			}
		}
	}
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


// Note: diagnostic hook disabling fence barrier emission inside MVKCmdWaitEvents.
static bool mvkOccupancyTestNoEventBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_EVENT_BARRIER")); }();
	return on;
#else
	return false;
#endif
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
	_barriers.clear();
	_srcStageMask = 0;
	_dstStageMask = 0;
	_imageLayoutChangeMask = 0;
	_overflowImageLayoutChange = false;
	size_t totalBarriers = 0;
	if (pDependencyInfos) {
		for (uint32_t i = 0; i < eventCount; i++) {
			totalBarriers += pDependencyInfos[i].memoryBarrierCount +
			                 pDependencyInfos[i].bufferMemoryBarrierCount +
			                 pDependencyInfos[i].imageMemoryBarrierCount;
		}
		_barriers.reserve(totalBarriers);
	}
	for (uint32_t i = 0; i < eventCount; i++) {
		_mvkEvents.push_back((MVKEvent*)pEvents[i]);
		if (pDependencyInfos) {
			const VkDependencyInfo& dep = pDependencyInfos[i];
			for (uint32_t j = 0; j < dep.memoryBarrierCount; j++) { _barriers.emplace_back(dep.pMemoryBarriers[j]); }
			for (uint32_t j = 0; j < dep.bufferMemoryBarrierCount; j++) { _barriers.emplace_back(dep.pBufferMemoryBarriers[j]); }
			for (uint32_t j = 0; j < dep.imageMemoryBarrierCount; j++) {
				const size_t bIdx = _barriers.size();
				if (dep.pImageMemoryBarriers[j].oldLayout != dep.pImageMemoryBarriers[j].newLayout) {
					if (bIdx < 64u) { _imageLayoutChangeMask |= (1ull << bIdx); }
					else { _overflowImageLayoutChange = true; }
				}
				_barriers.emplace_back(dep.pImageMemoryBarriers[j]);
			}
		}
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
	_srcStageMask = srcStageMask;
	_dstStageMask = dstStageMask;
	_imageLayoutChangeMask = 0;
	_overflowImageLayoutChange = false;
	_barriers.clear();
	_barriers.reserve(memoryBarrierCount + bufferMemoryBarrierCount + imageMemoryBarrierCount);
	for (uint32_t i = 0; i < memoryBarrierCount; i++) { _barriers.emplace_back(pMemoryBarriers[i], srcStageMask, dstStageMask); }
	for (uint32_t i = 0; i < bufferMemoryBarrierCount; i++) { _barriers.emplace_back(pBufferMemoryBarriers[i], srcStageMask, dstStageMask); }
	for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
		const size_t bIdx = _barriers.size();
		if (pImageMemoryBarriers[i].oldLayout != pImageMemoryBarriers[i].newLayout) {
			if (bIdx < 64u) { _imageLayoutChangeMask |= (1ull << bIdx); }
			else { _overflowImageLayoutChange = true; }
		}
		_barriers.emplace_back(pImageMemoryBarriers[i], srcStageMask, dstStageMask);
	}

	return VK_SUCCESS;
}

template <size_t N>
void MVKCmdWaitEvents<N>::encode(MVKCommandEncoder* cmdEncoder) {
	const bool wasInRenderPass = cmdEncoder->isInRenderPass();
	if (cmdEncoder->_mtlRenderEncoder) { cmdEncoder->encodeStoreActions(true); }
	cmdEncoder->endCurrentMetalEncoding();
	for (MVKEvent* mvkEvt : _mvkEvents) {
		cmdEncoder->journalEventWait(mvkEvt);	// Before the encode: a set event encodes no wait.
		mvkEvt->encodeWait(cmdEncoder->_mtlCmdBuffer);
	}
	const bool noEventBarrier = mvkOccupancyTestNoEventBarrier();
	size_t barrierEmitCnt = ((_srcStageMask || _dstStageMask) ? 1u : 0u) + _barriers.size();
	mvkLogOccupancyObs("event_barrier emitted=%d count=%zu\n", noEventBarrier ? 0 : 1, barrierEmitCnt);
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	const bool legacyZeroSrc = mvkDvc->isBarConsTestLegacyZeroSrc();
	if (!noEventBarrier && (_srcStageMask || _dstStageMask)) {
		bool anyNonZeroSrcAccess = false;
		bool anyNonZeroDstAccess = false;
		for (const auto& b : _barriers) {
			if (b.srcAccessMask != 0) { anyNonZeroSrcAccess = true; }
			if (b.dstAccessMask != 0) { anyNonZeroDstAccess = true; }
		}
		bool omittedOM = false;
		uint64_t srcMask = (!legacyZeroSrc &&
							((_srcStageMask & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) != 0 || !anyNonZeroSrcAccess))
			? mvkBarrierSrcStagesFromPipelineStageFlags(_srcStageMask, mvkDvc)
			: mvkBarrierStagesFromPipelineStageFlags(_srcStageMask, mvkDvc);
		uint64_t dstMask = (!legacyZeroSrc &&
							((_dstStageMask & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) != 0 || !anyNonZeroDstAccess))
			? mvkBarrierDstStagesFromPipelineStageFlags(_dstStageMask, mvkDvc, &omittedOM)
			: mvkBarrierStagesFromPipelineStageFlags(_dstStageMask, mvkDvc, &omittedOM);
		if (srcMask != 0) {
			if (omittedOM) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
			cmdEncoder->setBarrier(srcMask, dstMask);
		}
	}
	MVKCommandUse cmdUse = kMVKCommandUsePipelineBarrier;
	const bool checkSparseAlias = !mvkSparseTestNoAliasCoherency() &&
								  (mvkDvc->hasActiveSparsePhysicalAliases() ||
								   mvkSparseAliasNeedsConservativeCheck(mvkDvc, cmdEncoder->_pEncodingContext) ||
								   (mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()));
	bool hasSparseAliasedTarget = checkSparseAlias && mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources();
	const bool hasBoundDB = cmdEncoder->hasBoundDescriptorBuffers();
	for (size_t i = 0; i < _barriers.size(); ++i) {
		auto& b = _barriers[i];
		if (checkSparseAlias && !hasSparseAliasedTarget && mvkBarrierCoversSparseAlias(b, barrierHasLayoutChange(i), mvkDvc, cmdEncoder->_pEncodingContext, false, false, hasBoundDB)) {
			hasSparseAliasedTarget = true;
		}
		bool omittedOM = false;
		uint64_t srcMask = mvkBarrierSrcStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc);
		uint64_t dstMask = mvkBarrierDstStagesForPipelineBarrier(b, mvkDvc, legacyZeroSrc, &omittedOM);
		if (!noEventBarrier && srcMask != 0) {
			if (omittedOM) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
			cmdEncoder->setBarrier(srcMask, dstMask);
		}
		switch (b.type) {
			case MVKPipelineBarrier::Memory: mvkDvc->applyMemoryBarrier(b, cmdEncoder, cmdUse); break;
			case MVKPipelineBarrier::Buffer: b.mvkBuffer->applyBufferMemoryBarrier(b, cmdEncoder, cmdUse); break;
			case MVKPipelineBarrier::Image:  b.mvkImage->applyImageMemoryBarrier(b, cmdEncoder, cmdUse); break;
			default: break;
		}
	}
	if (wasInRenderPass) {
		if (!noEventBarrier && mvkDvc->barriersUseFences()) {
			cmdEncoder->setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
		}
		if (checkSparseAlias && hasSparseAliasedTarget) {
			cmdEncoder->splitMTLCommandBufferForSparseAlias();
		}
		cmdEncoder->beginMetalRenderPass(kMVKCommandUseRestartSubpass);
	} else if (checkSparseAlias && hasSparseAliasedTarget) {
		cmdEncoder->splitMTLCommandBufferForSparseAlias();
	}
}

template class MVKCmdWaitEvents<1>;
template class MVKCmdWaitEvents<8>;


#pragma mark -
#pragma mark MVKCmdBindDescriptorBuffers

VkResult MVKCmdBindDescriptorBuffers::setContent(MVKCommandBuffer* cmdBuff,
												 uint32_t bufferCount,
												 const VkDescriptorBufferBindingInfoEXT* pBindingInfos) {
	(void)cmdBuff;
	_bindingInfos.clear();
	if (bufferCount && pBindingInfos) {
		_bindingInfos.reserve(bufferCount);
		for (uint32_t i = 0; i < bufferCount; i++) {
			VkDescriptorBufferBindingInfoEXT info = pBindingInfos[i];
			info.pNext = nullptr;
			_bindingInfos.push_back(info);
		}
	}
	return VK_SUCCESS;
}

void MVKCmdBindDescriptorBuffers::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->bindDescriptorBuffers(static_cast<uint32_t>(_bindingInfos.size()), _bindingInfos.data());
}


#pragma mark -
#pragma mark MVKCmdSetDescriptorBufferOffsets

VkResult MVKCmdSetDescriptorBufferOffsets::setContent(MVKCommandBuffer* cmdBuff,
													  VkPipelineBindPoint pipelineBindPoint,
													  VkPipelineLayout layout,
													  uint32_t firstSet,
													  uint32_t setCount,
													  const uint32_t* pBufferIndices,
													  const VkDeviceSize* pOffsets) {
	(void)cmdBuff;
	(void)layout;
	_pipelineBindPoint = pipelineBindPoint;
	_firstSet = firstSet;
	_bufferIndices.clear();
	_offsets.clear();
	if (setCount) {
		_bufferIndices.reserve(setCount);
		_offsets.reserve(setCount);
		for (uint32_t i = 0; i < setCount; i++) {
			_bufferIndices.push_back(pBufferIndices ? pBufferIndices[i] : ~0u);
			_offsets.push_back(pOffsets ? pOffsets[i] : 0);
		}
	}
	return VK_SUCCESS;
}

void MVKCmdSetDescriptorBufferOffsets::encode(MVKCommandEncoder* cmdEncoder) {
	cmdEncoder->setDescriptorBufferOffsets(_pipelineBindPoint,
										   _firstSet,
										   static_cast<uint32_t>(_bufferIndices.size()),
										   _bufferIndices.data(),
										   _offsets.data());
}


#pragma mark -
#pragma mark MVKCmdBindDescriptorBufferEmbeddedSamplers

VkResult MVKCmdBindDescriptorBufferEmbeddedSamplers::setContent(MVKCommandBuffer* cmdBuff,
																VkPipelineBindPoint pipelineBindPoint,
																VkPipelineLayout layout,
																uint32_t set) {
	_pipelineBindPoint = pipelineBindPoint;
	_set = set;

	MVKEmbeddedSamplerSlice* newSlice = nullptr;
	MVKPipelineLayout* mvkPL = reinterpret_cast<MVKPipelineLayout*>(layout);
	if (!mvkPL || set >= mvkPL->getDescriptorSetCount() || set >= kMVKMaxDescriptorSetCount) {
		_set = ~0u;
		cmdBuff->getDevice()->reportError(VK_ERROR_UNKNOWN,
										  "vkCmdBindDescriptorBufferEmbeddedSamplersEXT(): invalid pipeline layout or set index %u.",
										  set);
	} else {
		MVKDescriptorSetLayout* dsl = mvkPL->getDescriptorSetLayout(set);
		if (!dsl || !dsl->isEmbeddedImmutableSamplers()) {
			_set = ~0u;
			cmdBuff->getDevice()->reportError(VK_ERROR_UNKNOWN,
											  "vkCmdBindDescriptorBufferEmbeddedSamplersEXT(): descriptor set layout at set %u was not created with VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT (VUID-vkCmdBindDescriptorBufferEmbeddedSamplersEXT-set-08070).",
											  set);
		} else {
			const uint32_t sliceIdx = dsl->getEmbeddedSamplerIndex();
			if (sliceIdx != ~0u) {
				newSlice = cmdBuff->getDevice()->retainEmbeddedSamplerSlice(sliceIdx);
			}
		}
	}

	if (_slice) { _slice->release(); }
	_slice = newSlice;
	return VK_SUCCESS;
}

void MVKCmdBindDescriptorBufferEmbeddedSamplers::encode(MVKCommandEncoder* cmdEncoder) {
	if (_set >= kMVKMaxDescriptorSetCount) { return; }
	cmdEncoder->bindDescriptorBufferEmbeddedSamplers(_pipelineBindPoint, _set, _slice);
}

MVKCmdBindDescriptorBufferEmbeddedSamplers::~MVKCmdBindDescriptorBufferEmbeddedSamplers() {
	if (_slice) {
		_slice->release();
		_slice = nullptr;
	}
}
