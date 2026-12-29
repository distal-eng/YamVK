/*
 * MVKRenderPass.mm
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
#include "MVKRenderPass.h"
#include "MVKFramebuffer.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandEncodingPool.h"
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"

#include <cassert>

using namespace std;

#if MVK_USE_METAL_PRIVATE_API
// An extension of the MTLRenderPassDescriptor interface to declare additional private APIs.
@interface MTLRenderPassDescriptor (MoltenVK)
- (void)setDitherEnabled:(BOOL)enabled;
- (void)setOpenGLModeEnabled:(BOOL)enabled;
@end
#endif


#pragma mark -
#pragma mark MVKRenderSubpass

MVKVulkanAPIObject* MVKRenderSubpass::getVulkanAPIObject() { return _renderPass->getVulkanAPIObject(); };

const MVKFusedSubpassGroup& MVKRenderSubpass::getFusedSubpassGroup() const {
	return _renderPass->getFusedSubpassGroup(_fusedGroupIndex);
}

VkFormat MVKRenderSubpass::getUnifiedColorAttachmentFormat(uint32_t unifiedSlot) const {
	uint32_t rpAttIdx = getUnifiedColorAttachmentIndex(unifiedSlot);
	if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _renderPass->_attachments.size()) {
		return VK_FORMAT_UNDEFINED;
	}
	return _renderPass->_attachments[rpAttIdx].getFormat();
}

bool MVKRenderSubpass::isColorAttachmentFramebufferFetchedInGroup(uint32_t unifiedSlot) const {
	const MVKFusedSubpassGroup& group = getFusedSubpassGroup();
	if (!group.usesFramebufferFetch || unifiedSlot >= group.unifiedColorSlotCount) { return false; }
	for (uint32_t spIdx = group.firstSubpass; spIdx <= group.lastSubpass; ++spIdx) {
		const MVKRenderSubpass& sp = _renderPass->_subpasses[spIdx];
		for (uint8_t slot : sp._inputAttToUnifiedSlot) {
			if (slot == unifiedSlot) { return true; }
		}
	}
	return false;
}

VkFormat MVKRenderSubpass::getGroupDepthFormat() const {
	uint32_t rpAttIdx = getGroupDepthAttachmentIndex();
	if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _renderPass->_attachments.size()) {
		return VK_FORMAT_UNDEFINED;
	}
	return _renderPass->_attachments[rpAttIdx].getFormat();
}

VkFormat MVKRenderSubpass::getGroupStencilFormat() const {
	uint32_t rpAttIdx = getGroupStencilAttachmentIndex();
	if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _renderPass->_attachments.size()) {
		return VK_FORMAT_UNDEFINED;
	}
	return _renderPass->_attachments[rpAttIdx].getFormat();
}

bool MVKRenderSubpass::hasColorAttachments() {
	for (auto& ca : _colorAttachments) {
		if (ca.attachment != VK_ATTACHMENT_UNUSED) { return true; }
	}
	return false;
}

// For non-dynamic rendering, with renderpass and subpass, the clear color
// attachments are aligned, so just return the subpass attachment index.
// For dynamic rendering, the clear color index returned is half of the attachment index
// within MVKRenderPass, to accommodate for the interleaved resolve attachments there.
uint32_t MVKRenderSubpass::getClearColorAttachmentIndex(uint32_t colorAttIdx) {
	if (_isDynamicRendering) {
		uint32_t rpAttIdx = _colorAttachments[colorAttIdx].attachment;
		if (rpAttIdx != VK_ATTACHMENT_UNUSED) { rpAttIdx /= 2; }
		return rpAttIdx;
	} else {
		return colorAttIdx;
	}
}

VkFormat MVKRenderSubpass::getColorAttachmentFormat(uint32_t colorAttIdx) {
	if (colorAttIdx < _colorAttachments.size()) {
		uint32_t rpAttIdx = _colorAttachments[colorAttIdx].attachment;
		if (rpAttIdx == VK_ATTACHMENT_UNUSED) { return VK_FORMAT_UNDEFINED; }
		return _renderPass->_attachments[rpAttIdx].getFormat();
	}
	return VK_FORMAT_UNDEFINED;
}

bool MVKRenderSubpass::isColorAttachmentUsed(uint32_t colorAttIdx) {
	if (colorAttIdx >= _colorAttachments.size()) { return false; }
	return _colorAttachments[colorAttIdx].attachment != VK_ATTACHMENT_UNUSED;
}


bool MVKRenderSubpass::isColorAttachmentAlsoInputAttachment(uint32_t colorAttIdx) {
	if (colorAttIdx >= _colorAttachments.size()) { return false; }

	uint32_t rspAttIdx = _colorAttachments[colorAttIdx].attachment;
	if (rspAttIdx == VK_ATTACHMENT_UNUSED) { return false; }

	for (auto& inAtt : _inputAttachments) {
		if (inAtt.attachment == rspAttIdx) { return true; }
	}
	return false;
}

VkFormat MVKRenderSubpass::getDepthFormat() {
	return isDepthAttachmentUsed() ? _renderPass->_attachments[_depthAttachment.attachment].getFormat() : VK_FORMAT_UNDEFINED;
}

VkFormat MVKRenderSubpass::getStencilFormat() {
	return isStencilAttachmentUsed() ? _renderPass->_attachments[_stencilAttachment.attachment].getFormat() : VK_FORMAT_UNDEFINED;
}

VkSampleCountFlagBits MVKRenderSubpass::getSampleCount() {
	for (auto& ca : _colorAttachments) {
		uint32_t rpAttIdx = ca.attachment;
		if (rpAttIdx != VK_ATTACHMENT_UNUSED) {
			return _renderPass->_attachments[rpAttIdx].getSampleCount();
		}
	}
	if (_depthAttachment.attachment != VK_ATTACHMENT_UNUSED) {
		return _renderPass->_attachments[_depthAttachment.attachment].getSampleCount();
	}
	if (_stencilAttachment.attachment != VK_ATTACHMENT_UNUSED) {
		return _renderPass->_attachments[_stencilAttachment.attachment].getSampleCount();
	}
	return VK_SAMPLE_COUNT_1_BIT;
}

// Get the portion of the view mask that will be rendered in the specified Metal render pass.
uint32_t MVKRenderSubpass::getViewMaskGroupForMetalPass(uint32_t passIdx) {
	if (!_pipelineRenderingCreateInfo.viewMask) { return 0; }
	assert(passIdx < getMultiviewMetalPassCount());
	if (!_renderPass->getPhysicalDevice()->canUseInstancingForMultiview()) {
		return 1 << getFirstViewIndexInMetalPass(passIdx);
	}
	uint32_t mask = _pipelineRenderingCreateInfo.viewMask, groupMask = 0;
	for (uint32_t i = 0; i <= passIdx; ++i) {
		mask = mvkGetNextViewMaskGroup(mask, nullptr, nullptr, &groupMask);
	}
	return groupMask;
}

uint32_t MVKRenderSubpass::getMultiviewMetalPassCount() const {
	return _renderPass->getDevice()->getMultiviewMetalPassCount(_pipelineRenderingCreateInfo.viewMask);
}

uint32_t MVKRenderSubpass::getFirstViewIndexInMetalPass(uint32_t passIdx) const {
	return _renderPass->getDevice()->getFirstViewIndexInMetalPass(_pipelineRenderingCreateInfo.viewMask, passIdx);
}

uint32_t MVKRenderSubpass::getViewCountInMetalPass(uint32_t passIdx) const {
	return _renderPass->getDevice()->getViewCountInMetalPass(_pipelineRenderingCreateInfo.viewMask, passIdx);
}

uint32_t MVKRenderSubpass::getViewCountUpToMetalPass(uint32_t passIdx) const {
	if (!_pipelineRenderingCreateInfo.viewMask) { return 0; }
	if (!_renderPass->getPhysicalDevice()->canUseInstancingForMultiview()) {
		return passIdx+1;
	}
	uint32_t mask = _pipelineRenderingCreateInfo.viewMask;
	uint32_t totalViewCount = 0;
	for (uint32_t i = 0; i <= passIdx; ++i) {
		uint32_t viewCount;
		mask = mvkGetNextViewMaskGroup(mask, nullptr, &viewCount);
		totalViewCount += viewCount;
	}
	return totalViewCount;
}

void MVKRenderSubpass::populateMTLRenderPassDescriptor(MTLRenderPassDescriptor* mtlRPDesc,
													   uint32_t passIdx,
													   MVKFramebuffer* framebuffer,
													   MVKArrayRef<MVKImageView*const> attachments,
													   MVKArrayRef<const VkClearValue> clearValues,
													   bool isRenderingEntireAttachment,
													   bool loadOverride,
													   bool useUnfusedSubpass) {
	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	const bool useUnified = usesUnifiedGroupLayout(useUnfusedSubpass);
	const MVKFusedSubpassGroup& group = getFusedSubpassGroup();
	const bool isSingletonGroup = (!useUnified || group.firstSubpass == group.lastSubpass);

	// Populate the Metal color attachments
	uint32_t caCnt = useUnified ? group.unifiedColorSlotCount : getColorAttachmentCount();
	uint32_t caUsedCnt = 0;
	for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
		uint32_t clrRPAttIdx = useUnified ? group.unifiedColorRPAtts[caIdx] : _colorAttachments[caIdx].attachment;
        if (clrRPAttIdx != VK_ATTACHMENT_UNUSED) {
			++caUsedCnt;
            MTLRenderPassColorAttachmentDescriptor* mtlColorAttDesc = mtlRPDesc.colorAttachments[caIdx];

            // If it exists, configure the resolve attachment first,
            // as it affects the store action of the color attachment.
            uint32_t rslvRPAttIdx = (isSingletonGroup && caIdx < _resolveAttachments.size()) ? _resolveAttachments[caIdx].attachment : VK_ATTACHMENT_UNUSED;
            bool hasResolveAttachment = (rslvRPAttIdx != VK_ATTACHMENT_UNUSED);
			bool canResolveFormat = true;
			if (hasResolveAttachment) {
				MVKImageView* raImgView = attachments[rslvRPAttIdx];
				canResolveFormat = mvkAreAllFlagsEnabled(pixFmts->getCapabilities(raImgView->getMTLPixelFormat()), kMVKMTLFmtCapsResolve);
				if (canResolveFormat) {
					raImgView->populateMTLRenderPassAttachmentDescriptorResolve(mtlColorAttDesc);

					// In a multiview render pass, we need to override the starting layer to ensure
					// only the enabled views are loaded.
					if (isMultiview()) {
						uint32_t startView = getFirstViewIndexInMetalPass(passIdx);
						if (mtlColorAttDesc.resolveTexture.textureType == MTLTextureType3D)
							mtlColorAttDesc.resolveDepthPlane += startView;
						else
							mtlColorAttDesc.resolveSlice += startView;
					}
				}
			}

            // Configure the color attachment
            MVKAttachmentDescription* clrMVKRPAtt = &_renderPass->_attachments[clrRPAttIdx];
			if (clrMVKRPAtt->populateMTLRenderPassAttachmentDescriptor(mtlColorAttDesc, this, attachments[clrRPAttIdx],
                                                                       isRenderingEntireAttachment,
                                                                       hasResolveAttachment, canResolveFormat,
																	   false, loadOverride, useUnified)) {
				mtlColorAttDesc.clearColor = pixFmts->getMTLClearColor(clearValues[clrRPAttIdx].color, clrMVKRPAtt->getFormat());
			}
			if (isMultiview()) {
				uint32_t startView = getFirstViewIndexInMetalPass(passIdx);
				if (mtlColorAttDesc.texture.textureType == MTLTextureType3D)
					mtlColorAttDesc.depthPlane += startView;
				else
					mtlColorAttDesc.slice += startView;
			}
		}
	}

	// Populate the Metal depth attachment
	const uint32_t fbLayerCount = framebuffer ? framebuffer->getLayerCount() : 0u;
	uint32_t depthRPAttIdx = useUnified ? group.depthRPAtt : _depthAttachment.attachment;
	if (depthRPAttIdx != VK_ATTACHMENT_UNUSED) {
		MVKAttachmentDescription* depthMVKRPAtt = &_renderPass->_attachments[depthRPAttIdx];
		MVKImageView* depthImage = attachments[depthRPAttIdx];

		MVKImageView* depthRslvImage = nullptr;
		uint32_t depthRslvRPAttIdx = isSingletonGroup ? _depthResolveAttachment.attachment : VK_ATTACHMENT_UNUSED;
		if (depthRslvRPAttIdx != VK_ATTACHMENT_UNUSED) {
			depthRslvImage = attachments[depthRslvRPAttIdx];
		}

		MTLRenderPassDepthAttachmentDescriptor* mtlDepthAttDesc = mtlRPDesc.depthAttachment;
		bool hasDepthResolve = depthRslvRPAttIdx != VK_ATTACHMENT_UNUSED && _depthResolveMode != VK_RESOLVE_MODE_NONE;
		bool canResolveDepth = hasDepthResolve && !needsShaderDepthResolve(isRenderingEntireAttachment, attachments, passIdx, fbLayerCount);
		if (canResolveDepth) {
			depthRslvImage->populateMTLRenderPassAttachmentDescriptorResolve(mtlDepthAttDesc);
			mtlDepthAttDesc.depthResolveFilter = mvkMTLMultisampleDepthResolveFilterFromVkResolveModeFlagBits(_depthResolveMode);
			if (isMultiview()) {
				mtlDepthAttDesc.resolveSlice += getFirstViewIndexInMetalPass(passIdx);
			}
		}
		if (depthMVKRPAtt->populateMTLRenderPassAttachmentDescriptor(mtlDepthAttDesc, this, depthImage,
																	 isRenderingEntireAttachment,
																	 hasDepthResolve, canResolveDepth,
																	 false, loadOverride, useUnified)) {
			mtlDepthAttDesc.clearDepth = pixFmts->getMTLClearDepthValue(clearValues[depthRPAttIdx].depthStencil);
		}
		if (isMultiview()) {
			mtlDepthAttDesc.slice += getFirstViewIndexInMetalPass(passIdx);
		}
	}

	// Populate the Metal stencil attachment
	uint32_t stencilRPAttIdx = useUnified ? group.stencilRPAtt : _stencilAttachment.attachment;
	if (stencilRPAttIdx != VK_ATTACHMENT_UNUSED) {
		MVKAttachmentDescription* stencilMVKRPAtt = &_renderPass->_attachments[stencilRPAttIdx];
		MVKImageView* stencilImage = attachments[stencilRPAttIdx];

		MVKImageView* stencilRslvImage = nullptr;
		uint32_t stencilRslvRPAttIdx = isSingletonGroup ? _stencilResolveAttachment.attachment : VK_ATTACHMENT_UNUSED;
		if (stencilRslvRPAttIdx != VK_ATTACHMENT_UNUSED) {
			stencilRslvImage = attachments[stencilRslvRPAttIdx];
		}

		MTLRenderPassStencilAttachmentDescriptor* mtlStencilAttDesc = mtlRPDesc.stencilAttachment;
		bool hasStencilResolve = (stencilRslvRPAttIdx != VK_ATTACHMENT_UNUSED && _stencilResolveMode != VK_RESOLVE_MODE_NONE);
		bool canResolveStencil = hasStencilResolve && !needsShaderStencilResolve(isRenderingEntireAttachment, attachments, passIdx, fbLayerCount);
		if (canResolveStencil) {
			stencilRslvImage->populateMTLRenderPassAttachmentDescriptorResolve(mtlStencilAttDesc);
			mtlStencilAttDesc.stencilResolveFilter = mvkMTLMultisampleStencilResolveFilterFromVkResolveModeFlagBits(_stencilResolveMode);
			if (isMultiview()) {
				mtlStencilAttDesc.resolveSlice += getFirstViewIndexInMetalPass(passIdx);
			}
		}
		if (stencilMVKRPAtt->populateMTLRenderPassAttachmentDescriptor(mtlStencilAttDesc, this, stencilImage,
																	   isRenderingEntireAttachment,
																	   hasStencilResolve, canResolveStencil,
																	   true, loadOverride, useUnified)) {
			mtlStencilAttDesc.clearStencil = pixFmts->getMTLClearStencilValue(clearValues[stencilRPAttIdx].depthStencil);
		}
		if (isMultiview()) {
			mtlStencilAttDesc.slice += getFirstViewIndexInMetalPass(passIdx);
		}
	}

	if (caUsedCnt == 0 && depthRPAttIdx == VK_ATTACHMENT_UNUSED && stencilRPAttIdx == VK_ATTACHMENT_UNUSED) {
        mtlRPDesc.defaultRasterSampleCount = mvkSampleCountFromVkSampleCountFlagBits(_defaultSampleCount);
	}

#if MVK_USE_METAL_PRIVATE_API
	if (getMVKConfig().useMetalPrivateAPI) {
		if ([mtlRPDesc respondsToSelector: @selector(setDitherEnabled:)]) {
			[mtlRPDesc setDitherEnabled:_isDitheringEnabled];
		}
		if ([mtlRPDesc respondsToSelector: @selector(setOpenGLModeEnabled:)]) {
			// Unlocks APIs such as setPrimitiveRestartEnabled.
			[mtlRPDesc setOpenGLModeEnabled:true];
		}
	}
#endif
}

void MVKRenderSubpass::encodeStoreActions(MVKCommandEncoder* cmdEncoder,
                                          bool isRenderingEntireAttachment,
                                          MVKArrayRef<MVKImageView*const> attachments,
                                          bool storeOverride,
                                          bool useUnfusedSubpass) {
    if (!cmdEncoder->_mtlRenderEncoder) { return; }

	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	const bool useUnified = usesUnifiedGroupLayout(useUnfusedSubpass);
	const MVKFusedSubpassGroup& group = getFusedSubpassGroup();
	const bool isSingletonGroup = (!useUnified || group.firstSubpass == group.lastSubpass);

    uint32_t caCnt = useUnified ? group.unifiedColorSlotCount : getColorAttachmentCount();
    for (uint32_t caIdx = 0; caIdx < caCnt; ++caIdx) {
        uint32_t clrRPAttIdx = useUnified ? group.unifiedColorRPAtts[caIdx] : _colorAttachments[caIdx].attachment;
        if (clrRPAttIdx != VK_ATTACHMENT_UNUSED) {
			uint32_t rslvRPAttIdx = (isSingletonGroup && caIdx < _resolveAttachments.size()) ? _resolveAttachments[caIdx].attachment : VK_ATTACHMENT_UNUSED;
			bool hasResolveAttachment = (rslvRPAttIdx != VK_ATTACHMENT_UNUSED);
			bool canResolveFormat = hasResolveAttachment && mvkAreAllFlagsEnabled(pixFmts->getCapabilities(attachments[rslvRPAttIdx]->getMTLPixelFormat()), kMVKMTLFmtCapsResolve);
			if (canResolveFormat && caIdx < MVKCommandEncoder::kMVKMaxColorAttachmentMaskBits &&
				!cmdEncoder->isBoundRenderPassAttachmentResolvable(caIdx)) {
				hasResolveAttachment = false; canResolveFormat = false;
			}
			_renderPass->_attachments[clrRPAttIdx].encodeStoreAction(cmdEncoder, this, attachments[clrRPAttIdx], isRenderingEntireAttachment, hasResolveAttachment, canResolveFormat, caIdx, caIdx, false, storeOverride, useUnified);
        }
    }
	const uint32_t passIdx = cmdEncoder->getMultiviewPassIndex();
	const uint32_t fbLayerCount = cmdEncoder->getFramebufferLayerCount();
	uint32_t depthRPAttIdx = useUnified ? group.depthRPAtt : _depthAttachment.attachment;
	if (depthRPAttIdx != VK_ATTACHMENT_UNUSED) {
		bool hasDepthResolve = (isSingletonGroup && _depthResolveAttachment.attachment != VK_ATTACHMENT_UNUSED && _depthResolveMode != VK_RESOLVE_MODE_NONE);
		bool canResolveDepth = hasDepthResolve && !needsShaderDepthResolve(isRenderingEntireAttachment, attachments, passIdx, fbLayerCount, false, cmdEncoder);
		if (storeOverride && hasDepthResolve && canResolveDepth &&
			!cmdEncoder->isBoundRenderPassAttachmentMemoryless(MVKCommandEncoder::kMVKDepthAttachmentMaskBit) &&
			depthRPAttIdx < attachments.size() &&
			_depthResolveAttachment.attachment < attachments.size() &&
			isShaderDSResolveRequired(attachments[depthRPAttIdx], attachments[_depthResolveAttachment.attachment], false, passIdx, fbLayerCount, cmdEncoder)) {
			canResolveDepth = false;
			cmdEncoder->markDeferredUntrackedDSResolve();
			cmdEncoder->markDeferredSubpassResolve();
		}
		_renderPass->_attachments[depthRPAttIdx].encodeStoreAction(cmdEncoder, this, attachments[depthRPAttIdx], isRenderingEntireAttachment,
																 hasDepthResolve, canResolveDepth, 0, MVKCommandEncoder::kMVKDepthAttachmentMaskBit, false, storeOverride, useUnified);
	}
	uint32_t stencilRPAttIdx = useUnified ? group.stencilRPAtt : _stencilAttachment.attachment;
	if (stencilRPAttIdx != VK_ATTACHMENT_UNUSED) {
		bool hasStencilResolve = (isSingletonGroup && _stencilResolveAttachment.attachment != VK_ATTACHMENT_UNUSED && _stencilResolveMode != VK_RESOLVE_MODE_NONE);
		bool canResolveStencil = hasStencilResolve && !needsShaderStencilResolve(isRenderingEntireAttachment, attachments, passIdx, fbLayerCount, false, cmdEncoder);
		if (storeOverride && hasStencilResolve && canResolveStencil &&
			!cmdEncoder->isBoundRenderPassAttachmentMemoryless(MVKCommandEncoder::kMVKStencilAttachmentMaskBit) &&
			stencilRPAttIdx < attachments.size() &&
			_stencilResolveAttachment.attachment < attachments.size() &&
			isShaderDSResolveRequired(attachments[stencilRPAttIdx], attachments[_stencilResolveAttachment.attachment], true, passIdx, fbLayerCount, cmdEncoder)) {
			canResolveStencil = false;
			cmdEncoder->markDeferredUntrackedDSResolve();
			cmdEncoder->markDeferredSubpassResolve();
		}
		_renderPass->_attachments[stencilRPAttIdx].encodeStoreAction(cmdEncoder, this, attachments[stencilRPAttIdx], isRenderingEntireAttachment,
																   hasStencilResolve, canResolveStencil, 0, MVKCommandEncoder::kMVKStencilAttachmentMaskBit, true, storeOverride, useUnified);
	}
}

void MVKRenderSubpass::populateClearAttachments(MVKClearAttachments& clearAtts,
												MVKArrayRef<const VkClearValue> clearValues,
												bool useUnfusedSubpass) {
	const bool useUnified = usesUnifiedGroupLayout(useUnfusedSubpass);
	const MVKFusedSubpassGroup& group = getFusedSubpassGroup();
	uint32_t caCnt = useUnified ? group.unifiedColorSlotCount : getColorAttachmentCount();
	for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
		uint32_t attIdx = useUnified ? group.unifiedColorRPAtts[caIdx] : _colorAttachments[caIdx].attachment;
		if ((attIdx != VK_ATTACHMENT_UNUSED) && _renderPass->_attachments[attIdx].shouldClearAttachment(this, false, useUnified)) {
			clearAtts.push_back( { VK_IMAGE_ASPECT_COLOR_BIT, caIdx, clearValues[attIdx] } );
		}
	}

	// If depth and stencil both need clearing and are the same attachment, just clear once, otherwise, clear them separately.
	uint32_t depthRPAttIdx = useUnified ? group.depthRPAtt : _depthAttachment.attachment;
	uint32_t stencilRPAttIdx = useUnified ? group.stencilRPAtt : _stencilAttachment.attachment;
	bool shouldClearDepth = (depthRPAttIdx != VK_ATTACHMENT_UNUSED &&
							 _renderPass->_attachments[depthRPAttIdx].shouldClearAttachment(this, false, useUnified));
	bool shouldClearStencil = (stencilRPAttIdx != VK_ATTACHMENT_UNUSED &&
							   _renderPass->_attachments[stencilRPAttIdx].shouldClearAttachment(this, true, useUnified));

	if (shouldClearDepth && shouldClearStencil && depthRPAttIdx == stencilRPAttIdx) {
		clearAtts.push_back( { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, clearValues[depthRPAttIdx] } );
	} else {
		if (shouldClearDepth) {
			clearAtts.push_back( { VK_IMAGE_ASPECT_DEPTH_BIT, 0, clearValues[depthRPAttIdx] } );
		}
		if (shouldClearStencil) {
			clearAtts.push_back( { VK_IMAGE_ASPECT_STENCIL_BIT, 0, clearValues[stencilRPAttIdx] } );
		}
	}
}

void MVKRenderSubpass::populateMultiviewClearRects(MVKSmallVector<VkClearRect, 1>& clearRects,
												   MVKCommandEncoder* cmdEncoder,
												   uint32_t caIdx, VkImageAspectFlags aspectMask) {
	if (mvkIsAnyFlagEnabled(aspectMask, VK_IMAGE_ASPECT_COLOR_BIT)) {
		uint32_t clrAttIdx = _colorAttachments[caIdx].attachment;
		if (clrAttIdx != VK_ATTACHMENT_UNUSED) {
			_renderPass->_attachments[clrAttIdx].populateMultiviewClearRects(clearRects, cmdEncoder);
		}
	}

	// If depth and stencil are the same attachment, only clear once.
	if (mvkIsAnyFlagEnabled(aspectMask, VK_IMAGE_ASPECT_DEPTH_BIT) &&
		_depthAttachment.attachment != VK_ATTACHMENT_UNUSED) {

		_renderPass->_attachments[_depthAttachment.attachment].populateMultiviewClearRects(clearRects, cmdEncoder);
	}
	if (mvkIsAnyFlagEnabled(aspectMask, VK_IMAGE_ASPECT_STENCIL_BIT) &&
		_stencilAttachment.attachment != VK_ATTACHMENT_UNUSED &&
		_stencilAttachment.attachment != _depthAttachment.attachment) {

		_renderPass->_attachments[_stencilAttachment.attachment].populateMultiviewClearRects(clearRects, cmdEncoder);
	}
}

// Returns the format capabilities required by this render subpass.
// It is possible for a subpass to use a single framebuffer attachment for multiple purposes.
// For example, a subpass may use a color or depth attachment as an input attachment as well.
// So, accumulate the capabilities from all possible attachments, just to be safe.
MVKMTLFmtCaps MVKRenderSubpass::getRequiredFormatCapabilitiesForAttachmentAt(uint32_t rpAttIdx) {
	MVKMTLFmtCaps caps = kMVKMTLFmtCapsNone;

	for (auto& att : _inputAttachments) {
		if (att.attachment == rpAttIdx) {
			mvkEnableFlags(caps, kMVKMTLFmtCapsRead);
			break;
		}
	}
	for (auto& att : _colorAttachments) {
		if (att.attachment == rpAttIdx) {
			mvkEnableFlags(caps, kMVKMTLFmtCapsColorAtt);
			break;
		}
	}
	for (auto& att : _resolveAttachments) {
		if (att.attachment == rpAttIdx) {
			mvkEnableFlags(caps, kMVKMTLFmtCapsResolve);
			break;
		}
	}
	if (_depthAttachment.attachment == rpAttIdx || _stencilAttachment.attachment == rpAttIdx) {
		mvkEnableFlags(caps, kMVKMTLFmtCapsDSAtt);
	}
	if (_depthResolveAttachment.attachment == rpAttIdx || _stencilResolveAttachment.attachment == rpAttIdx) {
		mvkEnableFlags(caps, kMVKMTLFmtCapsResolve);
	}

	return caps;
}

bool MVKRenderSubpass::hasAnyInputAttachmentOverlap() {
	if (_isInputAttachmentDepthStencilAttachment) { return true; }
	size_t caCnt = _colorAttachments.size();
	for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
		if (isColorAttachmentAlsoInputAttachment(caIdx)) { return true; }
	}
	return false;
}

// Note: diagnostic override disabling explicit fenced MSAA depth/stencil resolve pass.
static bool mvkOccupancyTestNoUntrackedDSResolvePass() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_UNTRACKED_DS_RESOLVE_PASS")); }();
	return on;
#else
	return false;
#endif
}

static NSUInteger mvkGetTextureSliceCount(id<MTLTexture> tex) {
	if (!tex) { return 0u; }
	return (tex.textureType == MTLTextureTypeCube || tex.textureType == MTLTextureTypeCubeArray)
	       ? (tex.arrayLength * 6u)
	       : tex.arrayLength;
}

bool MVKRenderSubpass::canUseShaderDSResolve(MVKImageView* msaaView, MVKImageView* rslvView, bool isStencil,
											 const MVKCommandEncoder* cmdEncoder) const {
	if (mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT)) { return false; }
	if (!msaaView || !rslvView || msaaView->getSampleCount() <= VK_SAMPLE_COUNT_1_BIT) { return false; }
	MVKImage* msaaImg = msaaView->getImage();
	MVKImage* rslvImg = rslvView->getImage();
	if (!msaaImg || !rslvImg) { return false; }
	const uint32_t dsBit = isStencil
		? MVKCommandEncoder::kMVKStencilAttachmentMaskBit
		: MVKCommandEncoder::kMVKDepthAttachmentMaskBit;
	const bool msaaIsMemoryless = cmdEncoder
		? cmdEncoder->isBoundRenderPassAttachmentMemoryless(dsBit)
		: msaaImg->hasMemorylessAttachmentBacking();
	if (msaaIsMemoryless || rslvImg->hasMemorylessAttachmentBacking()) {
		return false;
	}
	id<MTLTexture> srcTex = msaaImg->getMTLTexture(0);
	if (!srcTex || (srcTex.usage != MTLTextureUsageUnknown && !mvkAreAllFlagsEnabled(srcTex.usage, MTLTextureUsageShaderRead))) {
		return false;
	}
	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	if (isStencil) {
		if (!_renderPass->getMetalFeatures().stencilFeedback) { return false; }
		MTLPixelFormat msaaBaseFmt = msaaImg->getMTLPixelFormat(0);
		if (pixFmts->isDepthFormat(msaaBaseFmt) && pixFmts->isStencilFormat(msaaBaseFmt) &&
			srcTex.usage != MTLTextureUsageUnknown && !mvkAreAllFlagsEnabled(srcTex.usage, MTLTextureUsagePixelFormatView)) {
			return false;
		}
		return pixFmts->isStencilFormat(msaaView->getMTLPixelFormat()) &&
		       pixFmts->isStencilFormat(rslvView->getMTLPixelFormat());
	}
	return pixFmts->isDepthFormat(msaaView->getMTLPixelFormat()) &&
	       pixFmts->isDepthFormat(rslvView->getMTLPixelFormat());
}

bool MVKRenderSubpass::isShaderDSResolveRequired(MVKImageView* msaaView, MVKImageView* rslvView, bool isStencil,
												 uint32_t passIdx, uint32_t fbLayerCount,
												 const MVKCommandEncoder* cmdEncoder) const {
	if (!canUseShaderDSResolve(msaaView, rslvView, isStencil, cmdEncoder)) { return false; }

	// Trigger A: AGXMetal executes MTLStoreAction*MultisampleResolve on Untracked
	// MSAA/resolve depth/stencil attachments via an un-fenced post-pass.
	if (!mvkOccupancyTestNoUntrackedDSResolvePass() &&
		_renderPass->getDevice()->barriersUseFences() &&
		(msaaView->getImage()->getMTLHazardTrackingMode() == MTLHazardTrackingModeUntracked ||
		 rslvView->getImage()->getMTLHazardTrackingMode() == MTLHazardTrackingModeUntracked)) {
		return true;
	}

	// Trigger B (Apple9 Metal HW layered DS resolve bug): active on both Tracked and Untracked
	// whenever layered rendering resolves depth/stencil into a non-zero starting slice.
	uint32_t totalLayers = isMultiview() ? getViewCountInMetalPass(passIdx) : fbLayerCount;
	if (totalLayers > 1u && _renderPass->getMetalFeatures().layeredRendering) {
		uint32_t startView = isMultiview() ? getFirstViewIndexInMetalPass(passIdx) : 0u;
		if (startView > 0u || (rslvView ? rslvView->getBaseArrayLayer() : 0u) > 0u || (msaaView ? msaaView->getBaseArrayLayer() : 0u) > 0u) {
			return true;
		}
	}

	return false;
}

bool MVKRenderSubpass::needsShaderDepthResolve(bool isRenderingEntireAttachment, MVKArrayRef<MVKImageView*const> attachments,
											   uint32_t passIdx, uint32_t fbLayerCount, bool forceIfCandidate,
											   const MVKCommandEncoder* cmdEncoder) {
	if (_depthAttachment.attachment == VK_ATTACHMENT_UNUSED ||
		_depthResolveAttachment.attachment == VK_ATTACHMENT_UNUSED ||
		_depthResolveMode == VK_RESOLVE_MODE_NONE) {
		return false;
	}
	if (_depthAttachment.attachment >= attachments.size() ||
		_depthResolveAttachment.attachment >= attachments.size()) {
		return false;
	}
	if (cmdEncoder && cmdEncoder->isBoundRenderPassAttachmentResolvable(MVKCommandEncoder::kMVKDepthAttachmentMaskBit) && !forceIfCandidate) {
		return false;
	}
	MVKImageView* msaaView = attachments[_depthAttachment.attachment];
	MVKImageView* rslvView = attachments[_depthResolveAttachment.attachment];
	if (!isShaderDSResolveRequired(msaaView, rslvView, false, passIdx, fbLayerCount, cmdEncoder)) { return false; }
	if (forceIfCandidate) { return true; }
	bool isMemoryless = cmdEncoder
		? cmdEncoder->isBoundRenderPassAttachmentMemoryless(MVKCommandEncoder::kMVKDepthAttachmentMaskBit)
		: msaaView->getImage()->hasMemorylessAttachmentBacking();
	MTLStoreAction sa = _renderPass->_attachments[_depthAttachment.attachment].getMTLStoreAction(
		this, isRenderingEntireAttachment, isMemoryless, true, true, false, false);
	return sa == MTLStoreActionStoreAndMultisampleResolve || sa == MTLStoreActionMultisampleResolve;
}

bool MVKRenderSubpass::needsShaderStencilResolve(bool isRenderingEntireAttachment, MVKArrayRef<MVKImageView*const> attachments,
												 uint32_t passIdx, uint32_t fbLayerCount, bool forceIfCandidate,
												 const MVKCommandEncoder* cmdEncoder) {
	if (_stencilAttachment.attachment == VK_ATTACHMENT_UNUSED ||
		_stencilResolveAttachment.attachment == VK_ATTACHMENT_UNUSED ||
		_stencilResolveMode == VK_RESOLVE_MODE_NONE) {
		return false;
	}
	if (_stencilAttachment.attachment >= attachments.size() ||
		_stencilResolveAttachment.attachment >= attachments.size()) {
		return false;
	}
	if (cmdEncoder && cmdEncoder->isBoundRenderPassAttachmentResolvable(MVKCommandEncoder::kMVKStencilAttachmentMaskBit) && !forceIfCandidate) {
		return false;
	}
	MVKImageView* msaaView = attachments[_stencilAttachment.attachment];
	MVKImageView* rslvView = attachments[_stencilResolveAttachment.attachment];
	if (!isShaderDSResolveRequired(msaaView, rslvView, true, passIdx, fbLayerCount, cmdEncoder)) { return false; }
	if (forceIfCandidate) { return true; }
	bool isMemoryless = cmdEncoder
		? cmdEncoder->isBoundRenderPassAttachmentMemoryless(MVKCommandEncoder::kMVKStencilAttachmentMaskBit)
		: msaaView->getImage()->hasMemorylessAttachmentBacking();
	MTLStoreAction sa = _renderPass->_attachments[_stencilAttachment.attachment].getMTLStoreAction(
		this, isRenderingEntireAttachment, isMemoryless, true, true, true, false);
	return sa == MTLStoreActionStoreAndMultisampleResolve || sa == MTLStoreActionMultisampleResolve;
}

bool MVKRenderSubpass::hasUnresolvableAttachments(MVKCommandEncoder* cmdEncoder, MVKArrayRef<MVKImageView*const> attachments) {
	MVKPixelFormats* pixFmts = cmdEncoder->getPixelFormats();
	if (!mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT)) {
		size_t raCnt = _resolveAttachments.size();
		for (uint32_t raIdx = 0; raIdx < raCnt; raIdx++) {
			auto& ra = _resolveAttachments[raIdx];
			auto& ca = _colorAttachments[raIdx];
			if (ra.attachment != VK_ATTACHMENT_UNUSED && ca.attachment != VK_ATTACHMENT_UNUSED) {
				MVKImageView* raImgView = attachments[ra.attachment];
				if (!mvkAreAllFlagsEnabled(pixFmts->getCapabilities(raImgView->getMTLPixelFormat()), kMVKMTLFmtCapsResolve)) {
					return true;
				}
			}
		}
	}
	const bool deferredDS = cmdEncoder->hasDeferredUntrackedDSResolve();
	const bool isEntire = cmdEncoder->isRenderingEntireAttachment();
	const uint32_t passIdx = cmdEncoder->getMultiviewPassIndex();
	const uint32_t fbLayerCount = cmdEncoder->getFramebufferLayerCount();
	if (needsShaderDepthResolve(isEntire, attachments, passIdx, fbLayerCount, deferredDS, cmdEncoder) ||
		needsShaderStencilResolve(isEntire, attachments, passIdx, fbLayerCount, deferredDS, cmdEncoder)) {
		return true;
	}
	return false;
}

// Note: diagnostic hook disabling Compute subpass-resolve barrier after Fragment MSAA writes.
static bool mvkOccupancyTestNoResolveComputeBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_RESOLVE_COMPUTE_BARRIER")); }();
	return on;
#else
	return false;
#endif
}

struct MVKResolveColorImageParams {
	uint32_t offsetX;
	uint32_t offsetY;
	uint32_t width;
	uint32_t height;
	uint32_t startLayer;
	uint32_t layerCount;
};

void MVKRenderSubpass::resolveUnresolvableAttachments(MVKCommandEncoder* cmdEncoder, MVKArrayRef<MVKImageView*const> attachments) {
	MVKPixelFormats* pixFmts = cmdEncoder->getPixelFormats();
	size_t raCnt = _resolveAttachments.size();
	bool didResolveBarrier = false;
	VkExtent2D colorFbExtent = cmdEncoder->getFramebufferExtent();
	VkRect2D colorRA = cmdEncoder->getRenderArea();
	VkRect2D colorRect = (colorRA.extent.width > 0 && colorRA.extent.height > 0 && colorFbExtent.width > 0 && colorFbExtent.height > 0)
		? cmdEncoder->clipToRenderArea({ {0, 0}, colorFbExtent })
		: VkRect2D{ {0, 0}, {0, 0} };
	if (!mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT) && colorRect.extent.width > 0 && colorRect.extent.height > 0) {
		const uint32_t cPassIdx = cmdEncoder->getMultiviewPassIndex();
		const uint32_t cFbLayers = cmdEncoder->getFramebufferLayerCount();
		const uint32_t cStartView = isMultiview() ? getFirstViewIndexInMetalPass(cPassIdx) : 0u;
		uint32_t cTotalLayers = isMultiview() ? getViewCountInMetalPass(cPassIdx) : cFbLayers;
		if (cTotalLayers == 0) { cTotalLayers = 1; }
		for (uint32_t raIdx = 0; raIdx < raCnt; raIdx++) {
			auto& ra = _resolveAttachments[raIdx];
			auto& ca = _colorAttachments[raIdx];
			if (ra.attachment != VK_ATTACHMENT_UNUSED && ca.attachment != VK_ATTACHMENT_UNUSED) {
				MVKImageView* raImgView = attachments[ra.attachment];
				MVKImageView* caImgView = attachments[ca.attachment];

				if ( !mvkAreAllFlagsEnabled(pixFmts->getCapabilities(raImgView->getMTLPixelFormat()), kMVKMTLFmtCapsResolve) ) {
					if (!didResolveBarrier) {
						didResolveBarrier = true;
						const bool noResolveBarrier = mvkOccupancyTestNoResolveComputeBarrier();
						mvkLogOccupancyObs("resolve_compute_barrier=%d\n", noResolveBarrier ? 0 : 1);
						if (!noResolveBarrier && cmdEncoder->getDevice()->barriersUseFences()) {
							cmdEncoder->endCurrentMetalEncoding();
							cmdEncoder->setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
						}
					}
					MVKFormatType mvkFmtType = _renderPass->getPixelFormats()->getFormatType(raImgView->getMTLPixelFormat());
					id<MTLTexture> raTex = raImgView->getMTLTexture();
					id<MTLTexture> caTex = caImgView->getMTLTexture();
					if (!raTex || !caTex) { continue; }
					if (raTex.storageMode == MTLStorageModeMemoryless || caTex.storageMode == MTLStorageModeMemoryless) { continue; }
					const bool isRaCube = (raTex.textureType == MTLTextureTypeCube || raTex.textureType == MTLTextureTypeCubeArray);
					const bool isRaArray = (raTex.textureType == MTLTextureType2DArray);
					const bool isCaArray = (caTex.textureType == MTLTextureType2DMultisampleArray);
					const bool isTextureArray = isRaArray || isCaArray || isRaCube;
					if (isTextureArray && !isRaArray) {
						if (raTex.textureType != MTLTextureType2D && !isRaCube) { continue; }
						const NSUInteger raSliceCount = isRaCube ? (raTex.arrayLength * 6u) : 1u;
						id<MTLTexture> tmp = [raTex newTextureViewWithPixelFormat: raTex.pixelFormat
																	  textureType: MTLTextureType2DArray
																		   levels: NSMakeRange(0, 1)
																		   slices: NSMakeRange(0, raSliceCount)];
						if (!tmp) { continue; }
						if (cmdEncoder->_mtlCmdBuffer) {
							[cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) { (void)tmp; }];
							[tmp release];
						} else {
							[tmp release];
							continue;
						}
						raTex = tmp;
					}
					if (isTextureArray && !isCaArray) {
						if (caTex.textureType != MTLTextureType2DMultisample || !cmdEncoder->getMetalFeatures().multisampleArrayTextures) { continue; }
						id<MTLTexture> tmp = [caTex newTextureViewWithPixelFormat: caTex.pixelFormat
																	  textureType: MTLTextureType2DMultisampleArray
																		   levels: NSMakeRange(0, 1)
																		   slices: NSMakeRange(0, 1)];
						if (!tmp) { continue; }
						if (cmdEncoder->_mtlCmdBuffer) {
							[cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer>) { (void)tmp; }];
							[tmp release];
						} else {
							[tmp release];
							continue;
						}
						caTex = tmp;
					}
					id<MTLComputePipelineState> mtlRslvState = cmdEncoder->getCommandEncodingPool()->getCmdResolveColorImageMTLComputePipelineState(mvkFmtType, isTextureArray);
					if (!mtlRslvState) { continue; }
					id<MTLComputeCommandEncoder> mtlComputeEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseResolveSubpassAttachment);
					MVKMetalComputeCommandEncoderState& state = cmdEncoder->getMtlCompute();
					state.bindPipeline(mtlComputeEnc, mtlRslvState);
					state.bindTexture(mtlComputeEnc, raTex, 0);
					state.bindTexture(mtlComputeEnc, caTex, 1);
					MVKResolveColorImageParams rslvParams = {
						(uint32_t)colorRect.offset.x,
						(uint32_t)colorRect.offset.y,
						colorRect.extent.width,
						colorRect.extent.height,
						cStartView,
						cTotalLayers
					};
					state.bindStructBytes(mtlComputeEnc, &rslvParams, 0);
					MTLSize gridSize = MTLSizeMake(colorRect.extent.width, colorRect.extent.height, 1);
					MTLSize tgSize = MTLSizeMake(mtlRslvState.threadExecutionWidth, 1, 1);
					if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
						[mtlComputeEnc dispatchThreads: gridSize threadsPerThreadgroup: tgSize];
					} else {
						MTLSize tgCount = MTLSizeMake(gridSize.width / tgSize.width, gridSize.height, gridSize.depth);
						if (gridSize.width % tgSize.width) { tgCount.width += 1; }
						[mtlComputeEnc dispatchThreadgroups: tgCount threadsPerThreadgroup: tgSize];
					}
				}
			}
		}
	}

	const bool deferredDS = cmdEncoder->hasDeferredUntrackedDSResolve();
	const bool isEntire = cmdEncoder->isRenderingEntireAttachment();
	const uint32_t passIdx = cmdEncoder->getMultiviewPassIndex();
	const uint32_t fbLayerCount = cmdEncoder->getFramebufferLayerCount();
	const bool doDepth = needsShaderDepthResolve(isEntire, attachments, passIdx, fbLayerCount, deferredDS, cmdEncoder);
	const bool doStencil = needsShaderStencilResolve(isEntire, attachments, passIdx, fbLayerCount, deferredDS, cmdEncoder);
	cmdEncoder->clearDeferredUntrackedDSResolve();
	if (!doDepth && !doStencil) { return; }

	VkExtent2D fbExtent = cmdEncoder->getFramebufferExtent();
	VkRect2D renderArea = cmdEncoder->getRenderArea();
	if (renderArea.extent.width == 0 || renderArea.extent.height == 0 || fbExtent.width == 0 || fbExtent.height == 0) { return; }
	VkRect2D rect = cmdEncoder->clipToRenderArea({ {0, 0}, fbExtent });
	if (rect.extent.width == 0 || rect.extent.height == 0) { return; }

	const bool noResolveBarrier = mvkOccupancyTestNoResolveComputeBarrier();
	mvkLogOccupancyObs("resolve_ds_barrier=%d\n", noResolveBarrier ? 0 : 1);
	cmdEncoder->endCurrentMetalEncoding();
	if (!noResolveBarrier && cmdEncoder->getDevice()->barriersUseFences()) {
		cmdEncoder->setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
	}

	uint32_t startView = isMultiview() ? getFirstViewIndexInMetalPass(passIdx) : 0u;
	uint32_t totalLayers = isMultiview() ? getViewCountInMetalPass(passIdx) : fbLayerCount;
	if (totalLayers == 0) { totalLayers = 1; }
	const auto& mtlFeats = cmdEncoder->getMetalFeatures();
	const bool canLayered = (totalLayers > 1) && mtlFeats.layeredRendering;
	const uint32_t passLayerLoop = canLayered ? 1u : totalLayers;
	const uint32_t instCnt = canLayered ? totalLayers : 1u;

	auto encodeDSPass = [&](bool passDepth, bool passStencil, bool emitPreBarrier) -> bool {
		MVKImageView* msaaDepthView = passDepth ? attachments[_depthAttachment.attachment] : nullptr;
		MVKImageView* rslvDepthView = passDepth ? attachments[_depthResolveAttachment.attachment] : nullptr;
		MVKImageView* msaaStencilView = passStencil ? attachments[_stencilAttachment.attachment] : nullptr;
		MVKImageView* rslvStencilView = passStencil ? attachments[_stencilResolveAttachment.attachment] : nullptr;

		id<MTLTexture> srcDepthTex = passDepth ? msaaDepthView->getImage()->getMTLTexture(0) : nil;
		id<MTLTexture> srcStencilTex = nil;
		if (passStencil) {
			MTLPixelFormat msaaStencilBaseFmt = msaaStencilView->getImage()->getMTLPixelFormat(0);
			MTLPixelFormat stencilViewFmt = msaaStencilBaseFmt;
			if (pixFmts->isDepthFormat(msaaStencilBaseFmt) && pixFmts->isStencilFormat(msaaStencilBaseFmt)) {
				if (msaaStencilBaseFmt == MTLPixelFormatDepth32Float_Stencil8) {
					stencilViewFmt = MTLPixelFormatX32_Stencil8;
#if MVK_MACOS
				} else if (msaaStencilBaseFmt == MTLPixelFormatDepth24Unorm_Stencil8) {
					stencilViewFmt = MTLPixelFormatX24_Stencil8;
#endif
				}
			}
			srcStencilTex = msaaStencilView->getImage()->getMTLTexture(0, stencilViewFmt);
		}
		if ((passDepth && !srcDepthTex) || (passStencil && !srcStencilTex)) { return true; }

		uint32_t msaaDepthBaseLayer = msaaDepthView ? msaaDepthView->getBaseArrayLayer() : 0u;
		uint32_t msaaStencilBaseLayer = msaaStencilView ? msaaStencilView->getBaseArrayLayer() : 0u;
		bool isSrcDepthArray = passDepth && (srcDepthTex.textureType == MTLTextureType2DMultisampleArray);
		bool isSrcStencilArray = passStencil && (srcStencilTex.textureType == MTLTextureType2DMultisampleArray);

		MTLRenderPassDescriptor* mtlRPDesc = [MTLRenderPassDescriptor renderPassDescriptor];
		MTLRenderPassDepthAttachmentDescriptor* mtlDepthAttDesc = nil;
		MTLRenderPassStencilAttachmentDescriptor* mtlStencilAttDesc = nil;
		NSUInteger baseDepthSlice = 0;
		NSUInteger baseStencilSlice = 0;

		if (passDepth) {
			mtlDepthAttDesc = mtlRPDesc.depthAttachment;
			rslvDepthView->populateMTLRenderPassAttachmentDescriptor(mtlDepthAttDesc);
			baseDepthSlice = mtlDepthAttDesc.slice;
		}
		if (passStencil) {
			mtlStencilAttDesc = mtlRPDesc.stencilAttachment;
			rslvStencilView->populateMTLRenderPassAttachmentDescriptor(mtlStencilAttDesc);
			if (mtlStencilAttDesc.texture.pixelFormat == MTLPixelFormatX32_Stencil8
#if MVK_MACOS
				|| mtlStencilAttDesc.texture.pixelFormat == MTLPixelFormatX24_Stencil8
#endif
				) {
				id<MTLTexture> baseTex = rslvStencilView->getImage()->getMTLTexture(0);
				if (baseTex) {
					mtlStencilAttDesc.level += mtlStencilAttDesc.texture.parentRelativeLevel;
					mtlStencilAttDesc.slice += mtlStencilAttDesc.texture.parentRelativeSlice;
					mtlStencilAttDesc.texture = baseTex;
				}
			}
			baseStencilSlice = mtlStencilAttDesc.slice;
		}
		if (passDepth && passStencil &&
			rslvDepthView->getImage() == rslvStencilView->getImage() &&
			mtlDepthAttDesc.texture != mtlStencilAttDesc.texture) {
			id<MTLTexture> baseTex = rslvDepthView->getImage()->getMTLTexture(0);
			if (baseTex) {
				if (mtlDepthAttDesc.texture && mtlDepthAttDesc.texture != baseTex) {
					mtlDepthAttDesc.level += mtlDepthAttDesc.texture.parentRelativeLevel;
					mtlDepthAttDesc.slice += mtlDepthAttDesc.texture.parentRelativeSlice;
					mtlDepthAttDesc.texture = baseTex;
					baseDepthSlice = mtlDepthAttDesc.slice;
				}
				if (mtlStencilAttDesc.texture && mtlStencilAttDesc.texture != baseTex) {
					mtlStencilAttDesc.level += mtlStencilAttDesc.texture.parentRelativeLevel;
					mtlStencilAttDesc.slice += mtlStencilAttDesc.texture.parentRelativeSlice;
					mtlStencilAttDesc.texture = baseTex;
					baseStencilSlice = mtlStencilAttDesc.slice;
				}
			}
		}

		if ((passDepth && !mtlDepthAttDesc.texture) || (passStencil && !mtlStencilAttDesc.texture)) { return true; }
		id<MTLTexture> refTex = passDepth ? mtlDepthAttDesc.texture : mtlStencilAttDesc.texture;
		NSUInteger refLvl = passDepth ? mtlDepthAttDesc.level : mtlStencilAttDesc.level;
		uint32_t attW = std::max<uint32_t>((uint32_t)(refTex.width >> refLvl), 1u);
		uint32_t attH = std::max<uint32_t>((uint32_t)(refTex.height >> refLvl), 1u);
		if (rect.offset.x >= (int32_t)attW || rect.offset.y >= (int32_t)attH) { return true; }
		VkRect2D passRect = rect;
		passRect.extent.width = std::min<uint32_t>(passRect.extent.width, attW - (uint32_t)passRect.offset.x);
		passRect.extent.height = std::min<uint32_t>(passRect.extent.height, attH - (uint32_t)passRect.offset.y);
		if (passRect.extent.width == 0 || passRect.extent.height == 0) { return true; }

		const bool passCoversEntireAtt = isEntire &&
			passRect.offset.x == 0 && passRect.offset.y == 0 &&
			passRect.extent.width == attW && passRect.extent.height == attH;
		const MTLLoadAction rslvLoadAction = passCoversEntireAtt ? MTLLoadActionDontCare : MTLLoadActionLoad;
		if (passDepth) {
			mtlDepthAttDesc.loadAction = rslvLoadAction;
			mtlDepthAttDesc.storeAction = MTLStoreActionStore;
		}
		if (passStencil) {
			mtlStencilAttDesc.loadAction = rslvLoadAction;
			mtlStencilAttDesc.storeAction = MTLStoreActionStore;
		}

		if (canLayered) {
			mtlRPDesc.renderTargetArrayLength = totalLayers;
		}

		MVKRPSKeyResolveDSAtt rpsKey;
		rpsKey.depthMTLPixelFormat = passDepth ? (uint16_t)mtlDepthAttDesc.texture.pixelFormat : 0;
		rpsKey.stencilMTLPixelFormat = passStencil ? (uint16_t)mtlStencilAttDesc.texture.pixelFormat : 0;
		rpsKey.sampleCount = (uint8_t)mvkSampleCountFromVkSampleCountFlagBits(
			passDepth ? msaaDepthView->getSampleCount() : msaaStencilView->getSampleCount());
		if (passDepth) {
			switch (mvkMTLMultisampleDepthResolveFilterFromVkResolveModeFlagBits(_depthResolveMode)) {
				case MTLMultisampleDepthResolveFilterMin:
					rpsKey.depthResolveMode = (uint8_t)VK_RESOLVE_MODE_MIN_BIT;
					break;
				case MTLMultisampleDepthResolveFilterMax:
					rpsKey.depthResolveMode = (uint8_t)VK_RESOLVE_MODE_MAX_BIT;
					break;
				case MTLMultisampleDepthResolveFilterSample0:
				default:
					rpsKey.depthResolveMode = (uint8_t)VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
					break;
			}
		} else {
			rpsKey.depthResolveMode = 0;
		}
		if (passStencil) {
			(void)mvkMTLMultisampleStencilResolveFilterFromVkResolveModeFlagBits(_stencilResolveMode);
			rpsKey.stencilResolveMode = (uint8_t)VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
		} else {
			rpsKey.stencilResolveMode = 0;
		}
		rpsKey.flags = (isSrcDepthArray ? kMVKResolveDSKeyFlagSrcDepthArray : 0u) |
		               (isSrcStencilArray ? kMVKResolveDSKeyFlagSrcStencilArray : 0u) |
		               (canLayered ? kMVKResolveDSKeyFlagLayered : 0u);
		id<MTLRenderPipelineState> mtlRPS = cmdEncoder->getCommandEncodingPool()->getCmdResolveDSAttachmentMTLRenderPipelineState(rpsKey);
		if (!mtlRPS) { return true; }
		id<MTLDepthStencilState> mtlDSS = cmdEncoder->getCommandEncodingPool()->getMTLDepthStencilState(passDepth, passStencil);

		for (uint32_t layOffset = 0; layOffset < passLayerLoop; ++layOffset) {
			if ((emitPreBarrier || layOffset > 0) && !noResolveBarrier && cmdEncoder->getDevice()->barriersUseFences()) {
				cmdEncoder->setBarrier(1ull << kMVKBarrierStageFragment, 1ull << kMVKBarrierStageFragment);
			}
			emitPreBarrier = false;
			if (passDepth) { mtlDepthAttDesc.slice = baseDepthSlice + startView + layOffset; }
			if (passStencil) { mtlStencilAttDesc.slice = baseStencilSlice + startView + layOffset; }

			MVKResolveDSParams params;
			params.rectOffsetX = (uint32_t)passRect.offset.x;
			params.rectOffsetY = (uint32_t)passRect.offset.y;
			params.rectWidth = passRect.extent.width;
			params.rectHeight = passRect.extent.height;
			params.attachmentWidth = attW;
			params.attachmentHeight = attH;
			params.srcDepthBaseLayer = passDepth ? (msaaDepthBaseLayer + startView + layOffset) : 0u;
			params.srcStencilBaseLayer = passStencil ? (msaaStencilBaseLayer + startView + layOffset) : 0u;

			const size_t prevConsumedTS = cmdEncoder->getConsumedLookAheadTimestampCount();
			cmdEncoder->attachStageTimestampsToRenderPassDescriptor(mtlRPDesc, false);
			id<MTLRenderCommandEncoder> mtlRendEnc = [cmdEncoder->_mtlCmdBuffer renderCommandEncoderWithDescriptor: mtlRPDesc];
			if (!mtlRendEnc) { cmdEncoder->rollbackConsumedLookAheadTimestamps(prevConsumedTS); cmdEncoder->handleFailedAuxRenderPass(kMVKCommandUseResolveSubpassAttachment, "nil DS resolve render encoder"); return false; }
			cmdEncoder->noteMTLEncoderOpened(kMVKEncoderCountRender);
			cmdEncoder->_cmdBuffer->setMetalObjectLabel(mtlRendEnc, mvkMTLRenderCommandEncoderLabel(kMVKCommandUseResolveSubpassAttachment));
			cmdEncoder->beginRawRenderPassBarriers(mtlRendEnc, kMVKBarrierStageFragment);

			[mtlRendEnc pushDebugGroup: @"ResolveDepthStencilAttachments"];
			[mtlRendEnc setRenderPipelineState: mtlRPS];
			[mtlRendEnc setDepthStencilState: mtlDSS];
			if (passStencil) { [mtlRendEnc setStencilReferenceValue: 0]; }
			[mtlRendEnc setViewport: { 0.0, 0.0, (double)attW, (double)attH, 0.0, 1.0 }];
			[mtlRendEnc setScissorRect: { (NSUInteger)passRect.offset.x, (NSUInteger)passRect.offset.y, (NSUInteger)passRect.extent.width, (NSUInteger)passRect.extent.height }];
			if (passDepth) { [mtlRendEnc setFragmentTexture: srcDepthTex atIndex: 0]; }
			if (passStencil) { [mtlRendEnc setFragmentTexture: srcStencilTex atIndex: 1]; }
			cmdEncoder->setVertexBytes(mtlRendEnc, &params, sizeof(params), 0);
			cmdEncoder->setFragmentBytes(mtlRendEnc, &params, sizeof(params), 0);
			[mtlRendEnc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 6 instanceCount: instCnt];
			[mtlRendEnc popDebugGroup];

			cmdEncoder->endRawRenderPassBarriers(mtlRendEnc, mtlRPDesc, kMVKBarrierStageFragment);
			[mtlRendEnc endEncoding];
		}
		return true;
	};

	bool canCombine = false;
	if (doDepth && doStencil) {
		MVKImageView* rslvD = attachments[_depthResolveAttachment.attachment];
		MVKImageView* rslvS = attachments[_stencilResolveAttachment.attachment];
		if (rslvD == rslvS) {
			canCombine = true;
		} else {
			MVKImage* imgD = rslvD->getImage();
			MVKImage* imgS = rslvS->getImage();
			MTLPixelFormat fmtD = imgD->getMTLPixelFormat(0);
			MTLPixelFormat fmtS = imgS->getMTLPixelFormat(0);
			bool combinedD = pixFmts->isDepthFormat(fmtD) && pixFmts->isStencilFormat(fmtD);
			bool combinedS = pixFmts->isDepthFormat(fmtS) && pixFmts->isStencilFormat(fmtS);
			if (imgD == imgS || (!combinedD && !combinedS)) {
				MTLRenderPassDepthAttachmentDescriptor* tmpD = [MTLRenderPassDepthAttachmentDescriptor new];
				MTLRenderPassStencilAttachmentDescriptor* tmpS = [MTLRenderPassStencilAttachmentDescriptor new];
				rslvD->populateMTLRenderPassAttachmentDescriptor(tmpD);
				rslvS->populateMTLRenderPassAttachmentDescriptor(tmpS);
				if (tmpS.texture.pixelFormat == MTLPixelFormatX32_Stencil8
#if MVK_MACOS
					|| tmpS.texture.pixelFormat == MTLPixelFormatX24_Stencil8
#endif
					) {
					id<MTLTexture> baseTex = imgS->getMTLTexture(0);
					if (baseTex) {
						tmpS.level += tmpS.texture.parentRelativeLevel;
						tmpS.slice += tmpS.texture.parentRelativeSlice;
						tmpS.texture = baseTex;
					}
				}
				if (imgD == imgS && tmpD.texture != tmpS.texture) {
					id<MTLTexture> baseTex = imgD->getMTLTexture(0);
					if (baseTex) {
						if (tmpD.texture && tmpD.texture != baseTex) {
							tmpD.level += tmpD.texture.parentRelativeLevel;
							tmpD.slice += tmpD.texture.parentRelativeSlice;
							tmpD.texture = baseTex;
						}
						if (tmpS.texture && tmpS.texture != baseTex) {
							tmpS.level += tmpS.texture.parentRelativeLevel;
							tmpS.slice += tmpS.texture.parentRelativeSlice;
							tmpS.texture = baseTex;
						}
					}
				}
				uint32_t dW = tmpD.texture ? std::max<uint32_t>((uint32_t)(tmpD.texture.width >> tmpD.level), 1u) : 0u;
				uint32_t dH = tmpD.texture ? std::max<uint32_t>((uint32_t)(tmpD.texture.height >> tmpD.level), 1u) : 0u;
				uint32_t sW = tmpS.texture ? std::max<uint32_t>((uint32_t)(tmpS.texture.width >> tmpS.level), 1u) : 0u;
				uint32_t sH = tmpS.texture ? std::max<uint32_t>((uint32_t)(tmpS.texture.height >> tmpS.level), 1u) : 0u;
				bool sameTargetOk = (imgD != imgS) ||
				                    (tmpD.texture == tmpS.texture && tmpD.level == tmpS.level && tmpD.slice == tmpS.slice);
				canCombine = sameTargetOk &&
				             (dW != 0 && dW == sW && dH == sH) &&
				             (!canLayered || (mvkGetTextureSliceCount(tmpD.texture) >= tmpD.slice + startView + totalLayers &&
				                              mvkGetTextureSliceCount(tmpS.texture) >= tmpS.slice + startView + totalLayers));
				[tmpD release];
				[tmpS release];
			}
		}
	}

	if (canCombine) {
		encodeDSPass(true, true, false);
	} else {
		bool ok = true;
		if (doDepth) { ok = encodeDSPass(true, false, false); }
		if (ok && doStencil) { encodeDSPass(false, true, doDepth); }
	}
}

void MVKRenderSubpass::populatePipelineRenderingCreateInfo() {
	_pipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	_pipelineRenderingCreateInfo.pNext = nullptr;

	uint32_t caCnt = getColorAttachmentCount();
	for (uint32_t caIdx = 0; caIdx < caCnt; caIdx++) {
		_colorAttachmentFormats.push_back(getColorAttachmentFormat(caIdx));
	}
	_pipelineRenderingCreateInfo.colorAttachmentCount = caCnt;
	_pipelineRenderingCreateInfo.pColorAttachmentFormats = _colorAttachmentFormats.data();
	_pipelineRenderingCreateInfo.depthAttachmentFormat = getDepthFormat();
	_pipelineRenderingCreateInfo.stencilAttachmentFormat = getStencilFormat();

	// Needed to understand if we need to force the depth/stencil write to post fragment execution
	// since Metal may try to do the write pre fragment exeuction which is against Vulkan
	bool depthAttachmentUsed = isDepthAttachmentUsed();
	bool stencilAttachmentUsed = isStencilAttachmentUsed();
	for (uint32_t i = 0u; i < _inputAttachments.size(); ++i) {
		bool isDepthInput = depthAttachmentUsed && (_inputAttachments[i].attachment == _depthAttachment.attachment) &&
							  (_inputAttachments[i].aspectMask & _depthAttachment.aspectMask);
		bool isStencilInput = stencilAttachmentUsed && (_inputAttachments[i].attachment == _stencilAttachment.attachment) &&
							  (_inputAttachments[i].aspectMask & _stencilAttachment.aspectMask);
		if (isDepthInput || isStencilInput) {
			_isInputAttachmentDepthStencilAttachment = true;
			break;
		}
	}
}

static const VkAttachmentReference2 _unusedAttachment = {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED, 0};

static size_t getRemappedColorSlotCount(size_t baseCnt,
                                        const MVKArrayRef<uint32_t> colorAttLocs,
                                        bool allowGrowth) {
	size_t cnt = baseCnt;
	if (!allowGrowth) { return cnt; }
	for (uint32_t loc : colorAttLocs) {
		if (loc != VK_ATTACHMENT_UNUSED && loc < kMVKMaxColorAttachmentCount && (size_t)loc + 1 > cnt) {
			cnt = (size_t)loc + 1;
		}
	}
	return cnt;
}

bool MVKRenderSubpass::isChangingColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
														  const MVKArrayRef<MVKImageView*> attachments) {

	size_t slotCnt = getRemappedColorSlotCount(_colorAttachments.size(), colorAttLocs, !mvkOs27TestNoLocalReadFix());

	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> colorAtts;
	colorAtts.assign(_colorAttachments.begin(), _colorAttachments.end());
	if (colorAtts.size() < slotCnt) { colorAtts.resize(slotCnt, _unusedAttachment); }

	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> resolveAtts;
	resolveAtts.assign(_resolveAttachments.begin(), _resolveAttachments.end());
	if (resolveAtts.size() < slotCnt) { resolveAtts.resize(slotCnt, _unusedAttachment); }

	updateColorAttachmentLocations(colorAttLocs, attachments, colorAtts.contents(), resolveAtts.contents());

	for (uint32_t attIdx = 0; attIdx < slotCnt; attIdx++) {
		uint32_t curClr = attIdx < _colorAttachments.size() ? _colorAttachments[attIdx].attachment : VK_ATTACHMENT_UNUSED;
		uint32_t curRslv = attIdx < _resolveAttachments.size() ? _resolveAttachments[attIdx].attachment : VK_ATTACHMENT_UNUSED;
		if (colorAtts[attIdx].attachment != curClr) { return true; }
		if (resolveAtts[attIdx].attachment != curRslv) { return true; }
	}
	return false;
}

void MVKRenderSubpass::updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
													  const MVKArrayRef<MVKImageView*> attachments) {
	recordDynamicColorAttachmentLocations(colorAttLocs);
	size_t slotCnt = getRemappedColorSlotCount(_dynamicOrigColorAttCount, colorAttLocs, !mvkOs27TestNoLocalReadFix());
	_colorAttachments.resize(slotCnt, _unusedAttachment);
	_resolveAttachments.resize(slotCnt, _unusedAttachment);
	updateColorAttachmentLocations(colorAttLocs, attachments, _colorAttachments.contents(), _resolveAttachments.contents());
	_renderPass->linkAttachments();
}

void MVKRenderSubpass::recordDynamicColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs) {
	_savedDynamicColorAttLocs.assign(colorAttLocs.begin(), colorAttLocs.end());
	_hasSavedDynamicColorAttLocs = true;
}

void MVKRenderSubpass::applyDynamicColorAttachmentSlotMode(bool attIdxMode, const MVKArrayRef<MVKImageView*> attachments) {
	if (attIdxMode) {
		MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> identityLocs;
		identityLocs.reserve(_dynamicOrigColorAttCount);
		for (uint32_t i = 0; i < _dynamicOrigColorAttCount; ++i) { identityLocs.push_back(i); }
		_colorAttachments.resize(_dynamicOrigColorAttCount, _unusedAttachment);
		_resolveAttachments.resize(_dynamicOrigColorAttCount, _unusedAttachment);
		updateColorAttachmentLocations(identityLocs.contents(), attachments, _colorAttachments.contents(), _resolveAttachments.contents());
		_renderPass->linkAttachments();
	} else if (_hasSavedDynamicColorAttLocs) {
		size_t slotCnt = getRemappedColorSlotCount(_dynamicOrigColorAttCount, _savedDynamicColorAttLocs.contents(), !mvkOs27TestNoLocalReadFix());
		_colorAttachments.resize(slotCnt, _unusedAttachment);
		_resolveAttachments.resize(slotCnt, _unusedAttachment);
		updateColorAttachmentLocations(_savedDynamicColorAttLocs.contents(), attachments, _colorAttachments.contents(), _resolveAttachments.contents());
		_renderPass->linkAttachments();
	} else {
		applyDynamicColorAttachmentSlotMode(true, attachments);
	}
}

bool MVKRenderSubpass::isChangingDynamicDSInputIndices(const uint32_t* pDepthInputAttachmentIndex,
													   const uint32_t* pStencilInputAttachmentIndex) const {
	const bool hasD = (pDepthInputAttachmentIndex != nullptr);
	const bool hasS = (pStencilInputAttachmentIndex != nullptr);
	const uint32_t dIdx = hasD ? *pDepthInputAttachmentIndex : VK_ATTACHMENT_UNUSED;
	const uint32_t sIdx = hasS ? *pStencilInputAttachmentIndex : VK_ATTACHMENT_UNUSED;
	return (hasD != _hasDynamicDepthInput) || (hasD && dIdx != _dynamicDepthInputIdx) ||
		   (hasS != _hasDynamicStencilInput) || (hasS && sIdx != _dynamicStencilInputIdx);
}

bool MVKRenderSubpass::computeCanUseDynamicLocalReadAttIdxMode() const {
	MVKDevice* device = _renderPass ? _renderPass->getDevice() : nullptr;
	if (!_isDynamicRendering || !device) { return false; }
	if (!device->getPhysicalDevice()->supportsFramebufferFetchSubpasses() ||
		device->isFBFetchTestDisabled() ||
		mvkOs27TestNoLocalReadFix()) {
		return false;
	}
	if (isMultiview()) { return false; }
	if (_dynamicOrigColorAttCount == 0u || _dynamicOrigColorAttCount > kMVKMaxColorAttachmentCount) { return false; }

	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	const auto gpuCaps = _renderPass->getPhysicalDevice()->getMTLDeviceCapabilities();
	const uint32_t maxColorTileBytes = gpuCaps.supportsApple9 ? 128u : 32u;
	uint32_t totalTileBytes = 0u;
	for (uint32_t i = 0; i < _dynamicOrigColorAttCount; ++i) {
		uint32_t rpAtt = i * 2u;
		if (rpAtt >= _renderPass->_attachments.size()) { continue; }
		auto& att = _renderPass->_attachments[rpAtt];
		VkFormat fmt = att.getFormat();
		if (fmt == VK_FORMAT_UNDEFINED) { continue; }
		if (att.getSampleCount() != VK_SAMPLE_COUNT_1_BIT) { return false; }
		if (pixFmts->getChromaSubsamplingPlaneCount(fmt) > 1u) { return false; }
		MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(fmt);
		if (mtlFmt == MTLPixelFormatInvalid || pixFmts->isDepthFormat(mtlFmt) || pixFmts->isStencilFormat(mtlFmt)) { return false; }
		if (!mvkAreAllFlagsEnabled(pixFmts->getCapabilities(mtlFmt), kMVKMTLFmtCapsColorAtt)) { return false; }
		VkExtent2D blk = pixFmts->getBlockTexelSize(mtlFmt);
		uint32_t bpp = pixFmts->getBytesPerBlock(mtlFmt);
		if (blk.width != 1u || blk.height != 1u || bpp == 0u) { return false; }
		totalTileBytes += bpp;
	}
	if (isDepthAttachmentUsed() && _renderPass->_attachments[_depthAttachment.attachment].getSampleCount() != VK_SAMPLE_COUNT_1_BIT) {
		return false;
	}
	if (isStencilAttachmentUsed() && _renderPass->_attachments[_stencilAttachment.attachment].getSampleCount() != VK_SAMPLE_COUNT_1_BIT) {
		return false;
	}
	return totalTileBytes <= maxColorTileBytes;
}

// Update the dynamic attachment value of the existing color attachments.
// For dynamic rendering, we always create the potential resolve attachments, which are alternated
// with the color attachments, so the color attachment index needs to be doubled.
void MVKRenderSubpass::updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
													  const MVKArrayRef<MVKImageView*> attachments,
													  MVKArrayRef<VkAttachmentReference2> colorAtts,
													  MVKArrayRef<VkAttachmentReference2> resolveAtts) {

	// Make sure any attachments we don't explicitly set here are set to unused.
	auto attCnt = colorAtts.size();
	for (uint32_t attIdx = 0; attIdx < attCnt; attIdx++) {
		colorAtts[attIdx].attachment = VK_ATTACHMENT_UNUSED;
		if (attIdx < resolveAtts.size()) {
			resolveAtts[attIdx].attachment = VK_ATTACHMENT_UNUSED;
		}
	}

	attCnt = colorAttLocs.size();
	for (uint32_t attIdx = 0; attIdx < attCnt; attIdx++) {
		auto attLoc = colorAttLocs[attIdx];
		if (attLoc != VK_ATTACHMENT_UNUSED && attLoc < colorAtts.size()) {
			uint32_t clrAttIdx = attIdx * 2;
			if (clrAttIdx < attachments.size() && attachments[clrAttIdx]) {
				colorAtts[attLoc].attachment = clrAttIdx;
			}
			uint32_t rslvAttIdx = clrAttIdx + 1;
			if (attLoc < resolveAtts.size() && rslvAttIdx < attachments.size() && attachments[rslvAttIdx]) {
				resolveAtts[attLoc].attachment = rslvAttIdx;
			}
		}
	}
}

static size_t getAttachmentCount(const MVKArrayRef<uint32_t> colorAttIdxs,
                                 const uint32_t* pDepthInputAttachmentIndex,
                                 const uint32_t* pStencilInputAttachmentIndex)
{
	size_t cnt = colorAttIdxs.size();
	if (pDepthInputAttachmentIndex)   { ++cnt; }
	if (pStencilInputAttachmentIndex) { ++cnt; }
	return cnt;
}

bool MVKRenderSubpass::isChangingAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
														const uint32_t* pDepthInputAttachmentIndex,
														const uint32_t* pStencilInputAttachmentIndex) {

	size_t attCnt = getAttachmentCount(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex);
	if (attCnt != _inputAttachments.size()) { return true; }
	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> inputAtts(_inputAttachments);
	updateAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex, inputAtts.contents());

	for (uint32_t attIdx = 0; attIdx < attCnt; attIdx++) {
		if (inputAtts[attIdx].attachment != _inputAttachments[attIdx].attachment) { return true; }
	}
	return false;
}

// Populate the attachment value of the input attachments from the color, depth & stencil attachment values.
// The input attachments are effectively empty except for the attachment value.
void MVKRenderSubpass::updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
													const uint32_t* pDepthInputAttachmentIndex,
													const uint32_t* pStencilInputAttachmentIndex) {
	_hasDynamicDepthInput = (pDepthInputAttachmentIndex != nullptr);
	_dynamicDepthInputIdx = _hasDynamicDepthInput ? *pDepthInputAttachmentIndex : VK_ATTACHMENT_UNUSED;
	_hasDynamicStencilInput = (pStencilInputAttachmentIndex != nullptr);
	_dynamicStencilInputIdx = _hasDynamicStencilInput ? *pStencilInputAttachmentIndex : VK_ATTACHMENT_UNUSED;
	if (_isDynamicRendering) {
		_isInputAttachmentDepthStencilAttachment =
			(_hasDynamicDepthInput && _dynamicDepthInputIdx != VK_ATTACHMENT_UNUSED) ||
			(_hasDynamicStencilInput && _dynamicStencilInputIdx != VK_ATTACHMENT_UNUSED);
	}
	_inputAttachments.resize(getAttachmentCount(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex));
	updateAttachmentInputIndices(colorAttIdxs, pDepthInputAttachmentIndex, pStencilInputAttachmentIndex, _inputAttachments.contents());
}

void MVKRenderSubpass::updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
													const uint32_t* pDepthInputAttachmentIndex,
													const uint32_t* pStencilInputAttachmentIndex,
													MVKArrayRef<VkAttachmentReference2> inputAtts) {
	uint32_t clrAttIdx = 0;
	auto clrAttCnt = colorAttIdxs.size();
	while (clrAttIdx < clrAttCnt) {
		inputAtts[clrAttIdx].attachment = colorAttIdxs[clrAttIdx];
		clrAttIdx++;
	}
	if (pDepthInputAttachmentIndex) {
		inputAtts[clrAttIdx++].attachment = *pDepthInputAttachmentIndex;
	}
	if (pStencilInputAttachmentIndex) {
		inputAtts[clrAttIdx++].attachment = *pStencilInputAttachmentIndex;
	}
}

MVKRenderSubpass::MVKRenderSubpass(MVKRenderPass* renderPass, const VkSubpassDescription2* pCreateInfo) {

	VkSubpassDescriptionDepthStencilResolve* pDSResolveInfo = nullptr;
	for (auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE:
				pDSResolveInfo = (VkSubpassDescriptionDepthStencilResolve*)next;
				break;
			default:
				break;
		}
	}

	_renderPass = renderPass;
	_subpassIndex = (uint32_t)_renderPass->_subpasses.size();
	_isDitheringEnabled = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_SUBPASS_DESCRIPTION_ENABLE_LEGACY_DITHERING_BIT_EXT);
	_pipelineRenderingCreateInfo.viewMask = pCreateInfo->viewMask;

	// Add attachments
	_inputAttachments.reserve(pCreateInfo->inputAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->inputAttachmentCount; i++) {
		_inputAttachments.push_back(pCreateInfo->pInputAttachments[i]);
		_inputAttachments.back().pNext = nullptr;
	}

	_colorAttachments.reserve(pCreateInfo->colorAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->colorAttachmentCount; i++) {
		_colorAttachments.push_back(pCreateInfo->pColorAttachments[i]);
		_colorAttachments.back().pNext = nullptr;
	}

	if (pCreateInfo->pResolveAttachments) {
		_resolveAttachments.reserve(pCreateInfo->colorAttachmentCount);
		for (uint32_t i = 0; i < pCreateInfo->colorAttachmentCount; i++) {
			_resolveAttachments.push_back(pCreateInfo->pResolveAttachments[i]);
			_resolveAttachments.back().pNext = nullptr;
		}
	}

	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();

	_depthAttachment = _unusedAttachment;
	_stencilAttachment = _unusedAttachment;
	const auto* pDSAtt = pCreateInfo->pDepthStencilAttachment;
	if (pDSAtt && pDSAtt->attachment != VK_ATTACHMENT_UNUSED) {
		VkImageLayout stencilLayout = pDSAtt->layout;
		for (const auto* next = (const VkBaseInStructure*)pDSAtt->pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT) {
				stencilLayout = ((const VkAttachmentReferenceStencilLayout*)next)->stencilLayout;
				break;
			}
		}
		MTLPixelFormat mtlDSFormat = pixFmts->getMTLPixelFormat(_renderPass->_attachments[pDSAtt->attachment].getFormat());
		if (pixFmts->isDepthFormat(mtlDSFormat)) {
			_depthAttachment = *pDSAtt;
			_depthAttachment.pNext = nullptr;
		}
		if (pixFmts->isStencilFormat(mtlDSFormat)) {
			_stencilAttachment = *pDSAtt;
			_stencilAttachment.pNext = nullptr;
			_stencilAttachment.layout = stencilLayout;
		}
	}

	_depthResolveAttachment = _unusedAttachment;
	_stencilResolveAttachment = _unusedAttachment;
	const auto* pDSRslvAtt = pDSResolveInfo ? pDSResolveInfo->pDepthStencilResolveAttachment : nullptr;
	if (pDSRslvAtt && pDSRslvAtt->attachment != VK_ATTACHMENT_UNUSED) {
		VkImageLayout stencilRslvLayout = pDSRslvAtt->layout;
		for (const auto* next = (const VkBaseInStructure*)pDSRslvAtt->pNext; next; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT) {
				stencilRslvLayout = ((const VkAttachmentReferenceStencilLayout*)next)->stencilLayout;
				break;
			}
		}
		MTLPixelFormat mtlDSFormat = pixFmts->getMTLPixelFormat(_renderPass->_attachments[pDSRslvAtt->attachment].getFormat());
		if (pixFmts->isDepthFormat(mtlDSFormat)) {
			_depthResolveAttachment = *pDSRslvAtt;
			_depthResolveAttachment.pNext = nullptr;
			_depthResolveMode = pDSResolveInfo->depthResolveMode;
		}
		if (pixFmts->isStencilFormat(mtlDSFormat)) {
			_stencilResolveAttachment = *pDSRslvAtt;
			_stencilResolveAttachment.pNext = nullptr;
			_stencilResolveAttachment.layout = stencilRslvLayout;
			_stencilResolveMode = pDSResolveInfo->stencilResolveMode;
		}
	}

	_preserveAttachments.reserve(pCreateInfo->preserveAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->preserveAttachmentCount; i++) {
		_preserveAttachments.push_back(pCreateInfo->pPreserveAttachments[i]);
	}

	_dynamicOrigColorAttCount = uint32_t(_colorAttachments.size());
	populatePipelineRenderingCreateInfo();
}

MVKRenderSubpass::MVKRenderSubpass(MVKRenderPass* renderPass,
								   const VkSubpassDescription* pCreateInfo,
								   const VkRenderPassInputAttachmentAspectCreateInfo* pInputAspects,
								   uint32_t viewMask) {
	_renderPass = renderPass;
	_subpassIndex = (uint32_t)_renderPass->_subpasses.size();
	_isDitheringEnabled = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_SUBPASS_DESCRIPTION_ENABLE_LEGACY_DITHERING_BIT_EXT);
	_pipelineRenderingCreateInfo.viewMask = viewMask;

	// Add attachments
	_inputAttachments.reserve(pCreateInfo->inputAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->inputAttachmentCount; i++) {
		const VkAttachmentReference& att = pCreateInfo->pInputAttachments[i];
		_inputAttachments.push_back({VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, att.attachment, att.layout, VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT});
	}
	if (pInputAspects && pInputAspects->aspectReferenceCount) {
		for (uint32_t i = 0; i < pInputAspects->aspectReferenceCount; i++) {
			const VkInputAttachmentAspectReference& aspectRef = pInputAspects->pAspectReferences[i];
			if (aspectRef.subpass == _subpassIndex) {
				_inputAttachments[aspectRef.inputAttachmentIndex].aspectMask = aspectRef.aspectMask;
			}
		}
	}

	_colorAttachments.reserve(pCreateInfo->colorAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->colorAttachmentCount; i++) {
		const VkAttachmentReference& att = pCreateInfo->pColorAttachments[i];
		_colorAttachments.push_back({VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, att.attachment, att.layout, VK_IMAGE_ASPECT_COLOR_BIT});
	}

	if (pCreateInfo->pResolveAttachments) {
		_resolveAttachments.reserve(pCreateInfo->colorAttachmentCount);
		for (uint32_t i = 0; i < pCreateInfo->colorAttachmentCount; i++) {
			const VkAttachmentReference& att = pCreateInfo->pResolveAttachments[i];
			_resolveAttachments.push_back({VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, att.attachment, att.layout, VK_IMAGE_ASPECT_COLOR_BIT});
		}
	}

	_depthAttachment = _unusedAttachment;
	_stencilAttachment = _unusedAttachment;
	if (pCreateInfo->pDepthStencilAttachment) {
		auto* dsAtt = pCreateInfo->pDepthStencilAttachment;
		uint32_t dsAttIdx = dsAtt->attachment;
		if (dsAttIdx != VK_ATTACHMENT_UNUSED) {
			MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
			MTLPixelFormat mtlDSFormat = pixFmts->getMTLPixelFormat(_renderPass->_attachments[dsAttIdx].getFormat());
			if (pixFmts->isDepthFormat(mtlDSFormat)) {
				_depthAttachment = {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, dsAtt->attachment, dsAtt->layout, VK_IMAGE_ASPECT_DEPTH_BIT};
			}
			if (pixFmts->isStencilFormat(mtlDSFormat)) {
				_stencilAttachment = {VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, dsAtt->attachment, dsAtt->layout, VK_IMAGE_ASPECT_STENCIL_BIT};
			}
		}
	}

	_depthResolveAttachment = _unusedAttachment;
	_stencilResolveAttachment = _unusedAttachment;

	_preserveAttachments.reserve(pCreateInfo->preserveAttachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->preserveAttachmentCount; i++) {
		_preserveAttachments.push_back(pCreateInfo->pPreserveAttachments[i]);
	}

	populatePipelineRenderingCreateInfo();

}

MVKRenderSubpass::MVKRenderSubpass(MVKRenderPass* renderPass, const VkRenderingInfo* pRenderingInfo) {

	_isDynamicRendering = true;
	_renderPass = renderPass;
	_subpassIndex = (uint32_t)_renderPass->_subpasses.size();
	_isDitheringEnabled = mvkIsAnyFlagEnabled(pRenderingInfo->flags, VK_RENDERING_ENABLE_LEGACY_DITHERING_BIT_EXT);
	_pipelineRenderingCreateInfo.viewMask = pRenderingInfo->viewMask;

	_depthAttachment = _unusedAttachment;
	_depthResolveAttachment = _unusedAttachment;
	_stencilAttachment = _unusedAttachment;
	_stencilResolveAttachment = _unusedAttachment;

	uint32_t attIdx = 0;
	_dynamicHasOnlyStrictColorLayouts = true;
	MVKRenderingAttachmentIterator attIter(pRenderingInfo);
	attIter.iterate([&](const VkRenderingAttachmentInfo* pAttInfo, VkImageAspectFlagBits aspect, MVKImageView* imgView, bool isResolveAttachment)->void {
		uint32_t atchmt = imgView ? attIdx : VK_ATTACHMENT_UNUSED;
		VkImageLayout attLayout = isResolveAttachment ? pAttInfo->resolveImageLayout : pAttInfo->imageLayout;
		VkAttachmentReference2 attRef = { VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, atchmt, attLayout, aspect };
		switch (aspect) {
			case VK_IMAGE_ASPECT_COLOR_BIT:
				if (atchmt != VK_ATTACHMENT_UNUSED && !mvkIsStrictColorAttachmentOnlyLayout(attLayout)) {
					_dynamicHasOnlyStrictColorLayouts = false;
				}
				if (isResolveAttachment) {
					_resolveAttachments.push_back(attRef);
				} else {
					_colorAttachments.push_back(attRef);
				}
				break;

			case VK_IMAGE_ASPECT_DEPTH_BIT:
				if (isResolveAttachment) {
					_depthResolveAttachment = attRef;
					_depthResolveMode = pAttInfo->resolveMode;
				} else {
					_depthAttachment = attRef;
				}
				break;
			case VK_IMAGE_ASPECT_STENCIL_BIT:
				if (isResolveAttachment) {
					_stencilResolveAttachment = attRef;
					_stencilResolveMode = pAttInfo->resolveMode;
				} else {
					_stencilAttachment = attRef;
				}
				break;

			default:
				break;
		}
		attIdx++;
	});

	_dynamicOrigColorAttCount = uint32_t(_colorAttachments.size());
	_canUseDynamicLocalReadAttIdxMode = computeCanUseDynamicLocalReadAttIdxMode();
	populatePipelineRenderingCreateInfo();
}

bool MVKRenderSubpass::hasSameSubpassColorInputOverlap() const {
	for (const auto& ca : _colorAttachments) {
		if (ca.attachment == VK_ATTACHMENT_UNUSED) { continue; }
		for (const auto& ia : _inputAttachments) {
			if (ia.attachment == ca.attachment &&
				mvkIsAnyFlagEnabled(ia.aspectMask, VK_IMAGE_ASPECT_COLOR_BIT)) {
				return true;
			}
		}
	}
	return false;
}

bool MVKRenderSubpass::hasOnlyStrictColorAndReadOnlyDSLayouts(bool requireFBFetchForColorSelfInput, bool inFBFetchEncoder) const {
	if (isDepthAttachmentUsed() && !mvkIsReadOnlyAttachmentLayout(getDepthStencilLayout(false), false)) { return false; }
	if (isStencilAttachmentUsed() && !mvkIsReadOnlyAttachmentLayout(getDepthStencilLayout(true), true)) { return false; }
	if (_depthResolveAttachment.attachment != VK_ATTACHMENT_UNUSED ||
		_stencilResolveAttachment.attachment != VK_ATTACHMENT_UNUSED) { return false; }

	if (_isDynamicRendering) {
		return _dynamicHasOnlyStrictColorLayouts;
	}
	for (const auto& ca : _colorAttachments) {
		if (ca.attachment != VK_ATTACHMENT_UNUSED && !mvkIsStrictColorAttachmentOnlyLayout(ca.layout)) {
			return false;
		}
	}
	for (const auto& ra : _resolveAttachments) {
		if (ra.attachment != VK_ATTACHMENT_UNUSED && !mvkIsStrictColorAttachmentOnlyLayout(ra.layout)) {
			return false;
		}
	}
	if (requireFBFetchForColorSelfInput && !inFBFetchEncoder && hasSameSubpassColorInputOverlap()) {
		return false;
	}
	return true;
}


#pragma mark -
#pragma mark MVKAttachmentDescription

MVKVulkanAPIObject* MVKAttachmentDescription::getVulkanAPIObject() { return _renderPass->getVulkanAPIObject(); };

VkFormat MVKAttachmentDescription::getFormat() { return _info.format; }

VkSampleCountFlagBits MVKAttachmentDescription::getSampleCount() { return _info.samples; }

bool MVKAttachmentDescription::requiresPersistentAttachmentBacking(MVKRenderSubpass* subpass,
																	   MVKImageView* attachment,
																	   bool isRenderingEntireAttachment,
																	   bool loadOverride,
																	   bool useUnifiedGroup) {
	const bool hasStencil = attachment && _renderPass->getPixelFormats()->isStencilFormat(attachment->getMTLPixelFormat());
	bool hasSelfDep = _renderPass->hasSelfDependency(subpass->_subpassIndex);
	if (useUnifiedGroup && !hasSelfDep) {
		const MVKFusedSubpassGroup& group = subpass->getFusedSubpassGroup();
		for (uint32_t spIdx = group.firstSubpass; spIdx <= group.lastSubpass; ++spIdx) {
			if (_renderPass->hasSelfDependency(spIdx)) { hasSelfDep = true; break; }
		}
	}
	return mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT) ||
		   loadOverride ||
		   !isRenderingEntireAttachment ||
		   !isFirstUseOfAttachment(subpass, useUnifiedGroup) ||
		   !isLastUseOfAttachment(subpass, useUnifiedGroup) ||
		   _info.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
		   _info.loadOp == VK_ATTACHMENT_LOAD_OP_NONE ||
		   _info.storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
		   (hasStencil && (_info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
						   _info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_NONE ||
						   _info.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE)) ||
		   (subpass->isMultiview() && subpass->getMultiviewMetalPassCount() > 1) ||
		   hasSelfDep;
}

bool MVKAttachmentDescription::populateMTLRenderPassAttachmentDescriptor(MTLRenderPassAttachmentDescriptor* mtlAttDesc,
																		 MVKRenderSubpass* subpass,
																		 MVKImageView* attachment,
																		 bool isRenderingEntireAttachment,
																		 bool hasResolveAttachment,
																		 bool canResolveFormat,
																		 bool isStencil,
																		 bool loadOverride,
																		 bool useUnifiedGroup) {
	if (attachment && attachment->getImage() &&
		attachment->getImage()->hasMemorylessAttachmentBacking() &&
		((hasResolveAttachment && !canResolveFormat) || requiresPersistentAttachmentBacking(subpass, attachment, isRenderingEntireAttachment, loadOverride, useUnifiedGroup))) {
		attachment->getImage()->materializeMemorylessBacking();
	}

	// Populate from the attachment image view
	attachment->populateMTLRenderPassAttachmentDescriptor(mtlAttDesc);

	bool isMemorylessAttachment = mtlAttDesc.texture
		? (mtlAttDesc.texture.storageMode == MTLStorageModeMemoryless)
		: (attachment && attachment->getImage() && attachment->getImage()->hasMemorylessAttachmentBacking());
	bool isResuming = mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_RESUMING_BIT);

	// Only allow clearing of entire attachment if we're actually
	// rendering to the entire attachment AND we're in the first subpass.
	// If the renderpass was suspended, and is now being resumed, load the contents.
	MTLLoadAction mtlLA;
	if (loadOverride || isResuming || !isRenderingEntireAttachment || !isFirstUseOfAttachment(subpass, useUnifiedGroup)) {
		mtlLA = MTLLoadActionLoad;
    } else {
        VkAttachmentLoadOp loadOp = isStencil ? _info.stencilLoadOp : _info.loadOp;
		mtlLA = mvkMTLLoadActionFromVkAttachmentLoadOp(loadOp);
    }

	// Memoryless can be cleared, but can't be loaded, so force load to don't care.
	if (isMemorylessAttachment && mtlLA == MTLLoadActionLoad) { mtlLA = MTLLoadActionDontCare; }

	mtlAttDesc.loadAction = mtlLA;

    // Use late-specified store actions and then set them later.
    // That way, if we wind up doing a tessellated draw, we can set the store action to store then,
    // and then when the render pass actually ends, we can use the true store action.
    mtlAttDesc.storeAction = MTLStoreActionUnknown;
    return (mtlLA == MTLLoadActionClear);
}

void MVKAttachmentDescription::encodeStoreAction(MVKCommandEncoder* cmdEncoder,
												 MVKRenderSubpass* subpass,
												 MVKImageView* attachment,
												 bool isRenderingEntireAttachment,
												 bool hasResolveAttachment,
												 bool canResolveFormat,
												 uint32_t caIdx,
												 uint32_t boundAttMaskBit,
												 bool isStencil,
												 bool storeOverride,
												 bool useUnifiedGroup) {
	// For a combined depth-stencil format in an attachment with VK_IMAGE_ASPECT_STENCIL_BIT,
	// the attachment format may have been swizzled to a stencil-only format. In this case,
	// we must avoid either storing, or leaving unknown, the non-existent depth component.
	// We check for depth swizzling by looking at the original image format as well.
	MTLPixelFormat mtlFmt = attachment->getMTLPixelFormat();
	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	bool isStencilFormat = pixFmts->isStencilFormat(mtlFmt);
	bool isDepthFormat = pixFmts->isDepthFormat(mtlFmt);
	bool isDepthSwizzled = false;
	if (isStencilFormat && !isDepthFormat) {
		isDepthFormat = pixFmts->isDepthFormat(attachment->getImage()->getMTLPixelFormat());
		isDepthSwizzled = isDepthFormat;
	}
	bool isColorFormat = !(isDepthFormat || isStencilFormat);

	bool isMemorylessAttachment = (boundAttMaskBit <= MVKCommandEncoder::kMVKStencilAttachmentMaskBit)
		? cmdEncoder->isBoundRenderPassAttachmentMemoryless(boundAttMaskBit)
		: (attachment && attachment->getImage() && attachment->getImage()->hasMemorylessAttachmentBacking());
	MTLStoreAction storeAction = getMTLStoreAction(subpass, isRenderingEntireAttachment, isMemorylessAttachment,
												   hasResolveAttachment, canResolveFormat, isStencil, storeOverride,
												   cmdEncoder, attachment, useUnifiedGroup);
	if (isColorFormat) {
		[cmdEncoder->_mtlRenderEncoder setColorStoreAction: storeAction atIndex: caIdx];
	} else if (isDepthFormat && !isStencil) {
		[cmdEncoder->_mtlRenderEncoder setDepthStoreAction: (isDepthSwizzled ? MTLStoreActionDontCare : storeAction)];
	} else if (isStencilFormat && isStencil) {
		[cmdEncoder->_mtlRenderEncoder setStencilStoreAction: storeAction];
	}
}

void MVKAttachmentDescription::populateMultiviewClearRects(MVKSmallVector<VkClearRect, 1>& clearRects, MVKCommandEncoder* cmdEncoder) {
	MVKRenderSubpass* subpass = cmdEncoder->getSubpass();
	uint32_t clearMask = subpass->getViewMaskGroupForMetalPass(cmdEncoder->getMultiviewPassIndex()) & _firstUseViewMasks[subpass->_subpassIndex];

	if (!clearMask) { return; }
	VkRect2D renderArea = cmdEncoder->clipToRenderArea({{0, 0}, {kMVKUndefinedLargeUInt32, kMVKUndefinedLargeUInt32}});
	uint32_t startView, viewCount;
	do {
		clearMask = mvkGetNextViewMaskGroup(clearMask, &startView, &viewCount);
		clearRects.push_back({renderArea, startView, viewCount});
	} while (clearMask);
}

bool MVKAttachmentDescription::isFirstUseOfAttachment(MVKRenderSubpass* subpass, bool useUnifiedGroup) {
	if ( subpass->isMultiview() ) {
		return _firstUseViewMasks[subpass->_subpassIndex] == subpass->_pipelineRenderingCreateInfo.viewMask;
	} else if (useUnifiedGroup) {
		const MVKFusedSubpassGroup& group = subpass->getFusedSubpassGroup();
		return subpass->_subpassIndex == group.firstSubpass &&
		       _firstUseSubpassIdx >= group.firstSubpass &&
		       _firstUseSubpassIdx <= group.lastSubpass;
	} else {
		return _firstUseSubpassIdx == subpass->_subpassIndex;
	}
}

bool MVKAttachmentDescription::isLastUseOfAttachment(MVKRenderSubpass* subpass, bool useUnifiedGroup) {
	if ( subpass->isMultiview() ) {
		return _lastUseViewMasks[subpass->_subpassIndex] == subpass->_pipelineRenderingCreateInfo.viewMask;
	} else if (useUnifiedGroup) {
		const MVKFusedSubpassGroup& group = subpass->getFusedSubpassGroup();
		return _lastUseSubpassIdx <= group.lastSubpass;
	} else {
		return _lastUseSubpassIdx == subpass->_subpassIndex;
	}
}

MTLStoreAction MVKAttachmentDescription::getMTLStoreAction(MVKRenderSubpass* subpass,
														   bool isRenderingEntireAttachment,
														   bool isMemorylessAttachment,
														   bool hasResolveAttachment,
														   bool canResolveFormat,
														   bool isStencil,
														   bool storeOverride,
														   const MVKCommandEncoder* cmdEncoder,
														   MVKImageView* attachment,
														   bool useUnifiedGroup) {

	// Memoryless can't be stored (and must not resolve prematurely on a suspending or split pass).
	if (isMemorylessAttachment) {
		if (storeOverride || mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT)) {
			return MTLStoreActionDontCare;
		}
		return (hasResolveAttachment && canResolveFormat) ? MTLStoreActionMultisampleResolve : MTLStoreActionDontCare;
	}

	// If the renderpass is going to be suspended, and resumed later, store the contents to preserve them until then.
	if (mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_SUSPENDING_BIT)) {
		return MTLStoreActionStore;
	}

	// If a resolve attachment exists, this attachment must resolve once complete.
    if (hasResolveAttachment && canResolveFormat && !_renderPass->getMetalFeatures().combinedStoreResolveAction) {
        return MTLStoreActionMultisampleResolve;
    }

	// Only allow the attachment to be discarded if we're actually
	// rendering to the entire attachment and we're at the last use of the attachment.
	const bool isAtLastUse = useUnifiedGroup
		? (subpass->_subpassIndex == subpass->getFusedSubpassGroup().lastSubpass && isLastUseOfAttachment(subpass, true))
		: isLastUseOfAttachment(subpass, false);
	if (storeOverride || !isRenderingEntireAttachment || !isAtLastUse) {
		return hasResolveAttachment && canResolveFormat ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore;
	}

	VkAttachmentLoadOp loadOp = isStencil ? _info.stencilLoadOp : _info.loadOp;
	VkAttachmentStoreOp storeOp = isStencil ? _info.stencilStoreOp : _info.storeOp;
	MVKImage* img = attachment ? attachment->getImage() : nullptr;

	// Proposal A (Apple Silicon TBDR declarative MTLStoreActionDontCare elision):
	// On Apple Silicon TBDR, Load + DontCare preserves unmodified Private attachment tiles bit-exactly
	// (verified across 2D/2DArray/3D, Standalone/HeapAuto/HeapPlaced, Tracked/Untracked, Lossless,
	// and split-aspect D32S8 in tests).
	// Strictly fail-closed to 1x, non-resolve, non-imported Private non-swapchain non-IOSurface
	// attachments with loadOp != CLEAR:
	//  - Explicit VK_ATTACHMENT_STORE_OP_NONE (color, depth, stencil).
	//  - Declarative Vulkan read-only D/S layouts (VUID-vkCmdDraw-None-06886/06887,
	//            VUID-vkCmdDraw-imageView-06172..06177) with zero vkCmdClearAttachments on that aspect.
	if (cmdEncoder && attachment && img &&
		_renderPass->getMetalFeatures().tileBasedDeferredRendering &&
		!hasResolveAttachment &&
		_info.samples == VK_SAMPLE_COUNT_1_BIT &&
		!img->getIsSwapchainImage() &&
		!attachment->mayHaveIOSurface() &&
		!img->importsMetalTexture() &&
		img->getMTLStorageMode() == MTLStorageModePrivate &&
		loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
		MTLPixelFormat mtlFmt = attachment->getMTLPixelFormat();
		MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
		const bool isDepthOrStencilAspect = isStencil
			? pixFmts->isStencilFormat(mtlFmt)
			: pixFmts->isDepthFormat(mtlFmt);
		const bool isReadOnlyDSLayout = useUnifiedGroup
			? (isStencil ? subpass->getFusedSubpassGroup().isStencilReadOnlyAcrossGroup
						 : subpass->getFusedSubpassGroup().isDepthReadOnlyAcrossGroup)
			: mvkIsReadOnlyAttachmentLayout(subpass->getDepthStencilLayout(isStencil), isStencil);
		const char* elideKind = nullptr;
		if (storeOp == VK_ATTACHMENT_STORE_OP_NONE &&
			!cmdEncoder->getDevice()->isTBDRTestNoStoreOpNoneElision()) {
			elideKind = "none";
		} else if (isDepthOrStencilAspect &&
				   storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
				   isReadOnlyDSLayout &&
				   !cmdEncoder->didClearDSAspectInPass(isStencil) &&
				   !cmdEncoder->getDevice()->isTBDRTestNoRODSLayoutElision()) {
			elideKind = "ro_layout";
		}
		if (elideKind) {
			if (__builtin_expect(mvkTBDRTestObsTBDR(), 0)) {
				const char aspectCh = isStencil ? 'S' : (isDepthOrStencilAspect ? 'D' : 'C');
				fprintf(stderr, "TBDR_STORE_ELIDE kind=%s aspect=%c\n", elideKind, aspectCh);
				fflush(stderr);
			}
			return MTLStoreActionDontCare;
		}
	}

	return mvkMTLStoreActionFromVkAttachmentStoreOp(storeOp, hasResolveAttachment, canResolveFormat);
}

bool MVKAttachmentDescription::shouldClearAttachment(MVKRenderSubpass* subpass, bool isStencil, bool useUnifiedGroup) {

	// If the renderpass is being resumed after being suspended, don't clear this attachment.
	if (mvkIsAnyFlagEnabled(_renderPass->getRenderingFlags(), VK_RENDERING_RESUMING_BIT)) { return false; }

	// If the subpass is not the first subpass to use this attachment, don't clear this attachment.
	if (subpass->isMultiview()) {
		if (_firstUseViewMasks[subpass->_subpassIndex] == 0) { return false; }
	} else if (useUnifiedGroup) {
		const MVKFusedSubpassGroup& group = subpass->getFusedSubpassGroup();
		if (subpass->_subpassIndex != group.firstSubpass ||
			_firstUseSubpassIdx < group.firstSubpass ||
			_firstUseSubpassIdx > group.lastSubpass) { return false; }
	} else {
		if (subpass->_subpassIndex != _firstUseSubpassIdx) { return false; }
	}
	VkAttachmentLoadOp loadOp = isStencil ? _info.stencilLoadOp : _info.loadOp;
	return loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
}

// Must be called after renderpass has both subpasses and attachments bound
void MVKAttachmentDescription::linkToSubpasses() {
	// Validate pixel format is supported
	MVKPixelFormats* pixFmts = _renderPass->getPixelFormats();
	if (_info.format && !pixFmts->isSupportedOrSubstitutable(_info.format) ) {
		_renderPass->setConfigurationResult(reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "vkCreateRenderPass(): Attachment format %s is not supported on this device.", _renderPass->getPixelFormats()->getName(_info.format)));
	}

	// Determine the indices of the first and last render subpasses to use this attachment.
	_firstUseSubpassIdx = kMVKUndefinedLargeUInt32;
	_lastUseSubpassIdx = 0;
	if (_renderPass->_subpasses[0].isMultiview()) {
		_firstUseViewMasks.resize(_renderPass->_subpasses.size());
		_lastUseViewMasks.resize(_renderPass->_subpasses.size());
	}
	for (auto& subPass : _renderPass->_subpasses) {
		// If it uses this attachment, the subpass will identify required format capabilities.
		MVKMTLFmtCaps reqCaps = subPass.getRequiredFormatCapabilitiesForAttachmentAt(_attachmentIndex);
		if (reqCaps) {
			uint32_t spIdx = subPass._subpassIndex;
			_firstUseSubpassIdx = min(spIdx, _firstUseSubpassIdx);
			_lastUseSubpassIdx = max(spIdx, _lastUseSubpassIdx);
			if ( subPass.isMultiview() ) {
				uint32_t viewMask = subPass._pipelineRenderingCreateInfo.viewMask;
				std::for_each(_lastUseViewMasks.begin(), _lastUseViewMasks.begin() + spIdx, [viewMask](uint32_t& mask) { mask &= ~viewMask; });
				_lastUseViewMasks[spIdx] = viewMask;
				std::for_each(_firstUseViewMasks.begin(), _firstUseViewMasks.begin() + spIdx, [&viewMask](uint32_t mask) { viewMask &= ~mask; });
				_firstUseViewMasks[spIdx] = viewMask;
			}

			// Validate that the attachment pixel format supports the capabilities required by the subpass.
			// Use MTLPixelFormat to look up capabilities to permit Metal format substitution.
			// It's okay if the format does not support the resolve capability, as this can be handled via a compute shader.
			MVKMTLFmtCaps availCaps = pixFmts->getCapabilities(pixFmts->getMTLPixelFormat(_info.format));
			mvkEnableFlags(availCaps, kMVKMTLFmtCapsResolve);
			if ( !mvkAreAllFlagsEnabled(availCaps, reqCaps) ) {
				_renderPass->setConfigurationResult(reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "vkCreateRenderPass(): Attachment format %s on this device does not support the VkFormat attachment capabilities required by the subpass at index %d.", _renderPass->getPixelFormats()->getName(_info.format), spIdx));
			}
		}
	}
}

MVKAttachmentDescription::MVKAttachmentDescription(MVKRenderPass* renderPass,
												   const VkAttachmentDescription* pCreateInfo) {
	_info.flags = pCreateInfo->flags;
	_info.format = pCreateInfo->format;
	_info.samples = pCreateInfo->samples;
	_info.loadOp = pCreateInfo->loadOp;
	_info.storeOp = pCreateInfo->storeOp;
	_info.stencilLoadOp = pCreateInfo->stencilLoadOp;
	_info.stencilStoreOp = pCreateInfo->stencilStoreOp;
	_info.initialLayout = pCreateInfo->initialLayout;
	_info.finalLayout = pCreateInfo->finalLayout;
	_renderPass = renderPass;
	_attachmentIndex = uint32_t(_renderPass->_attachments.size());
}

MVKAttachmentDescription::MVKAttachmentDescription(MVKRenderPass* renderPass,
												   const VkAttachmentDescription2* pCreateInfo) {
	_info = *pCreateInfo;
	_renderPass = renderPass;
	_attachmentIndex = uint32_t(_renderPass->_attachments.size());
}

MVKAttachmentDescription::MVKAttachmentDescription(MVKRenderPass* renderPass,
												   const VkRenderingAttachmentInfo* pAttInfo,
												   bool isResolveAttachment) {
	if (isResolveAttachment) {
		MVKImageView* imgVw = (MVKImageView*)pAttInfo->resolveImageView;
		_info.flags = 0;
		_info.format = imgVw ? imgVw->getVkFormat() : VK_FORMAT_UNDEFINED;
		_info.samples = VK_SAMPLE_COUNT_1_BIT;
		_info.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		_info.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		_info.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
		_info.initialLayout = pAttInfo->resolveImageLayout;
		_info.finalLayout = pAttInfo->resolveImageLayout;
	} else {
		MVKImageView* imgVw = (MVKImageView*)pAttInfo->imageView;
		_info.flags = 0;
		_info.format = imgVw ? imgVw->getVkFormat() : VK_FORMAT_UNDEFINED;
		_info.samples = imgVw ? imgVw->getSampleCount() : VK_SAMPLE_COUNT_1_BIT;
		_info.loadOp = pAttInfo->loadOp;
		_info.storeOp = pAttInfo->storeOp;
		_info.stencilLoadOp = pAttInfo->loadOp;
		_info.stencilStoreOp = pAttInfo->storeOp;
		_info.initialLayout = pAttInfo->imageLayout;
		_info.finalLayout = pAttInfo->imageLayout;
	}
	_renderPass = renderPass;
	_attachmentIndex = uint32_t(_renderPass->_attachments.size());
}


#pragma mark -
#pragma mark MVKRenderPass

MVKSubpassDependency::MVKSubpassDependency(const VkSubpassDependency& spDep, int32_t viewOffset) :
	srcSubpass(spDep.srcSubpass),
	dstSubpass(spDep.dstSubpass),
	srcStageMask(spDep.srcStageMask),
	dstStageMask(spDep.dstStageMask),
	srcAccessMask(spDep.srcAccessMask),
	dstAccessMask(spDep.dstAccessMask),
	dependencyFlags(spDep.dependencyFlags),
	viewOffset(viewOffset) {}

MVKSubpassDependency::MVKSubpassDependency(const VkSubpassDependency2& spDep, const VkMemoryBarrier2* pMemBar) :
	srcSubpass(spDep.srcSubpass),
	dstSubpass(spDep.dstSubpass),
	srcStageMask(pMemBar ? pMemBar->srcStageMask : spDep.srcStageMask),
	dstStageMask(pMemBar ? pMemBar->dstStageMask : spDep.dstStageMask),
	srcAccessMask(pMemBar ? pMemBar->srcAccessMask : spDep.srcAccessMask),
	dstAccessMask(pMemBar ? pMemBar->dstAccessMask : spDep.dstAccessMask),
	dependencyFlags(spDep.dependencyFlags),
	viewOffset(spDep.viewOffset) {}

VkExtent2D MVKRenderPass::getRenderAreaGranularity() {
    if (getMetalFeatures().tileBasedDeferredRendering) {
        // This is the tile area.
        // FIXME: We really ought to use MTLRenderCommandEncoder.tile{Width,Height}, but that requires
        // creating a command buffer.
        return { 32, 32 };
    }
    return { 1, 1 };
}

// Records the fence waits for every dependency INTO dstSubpass, at the point the encoder enters it.
//
// SELF dependencies (srcSubpass == dstSubpass) are included: their stage masks still have to reach
// setBarrier() so the Metal encoder this subpass is about to open waits on the producing stages.
// What they must not do here is split the render pass, which fails twice over:
//   - MVKCommandEncoder::setSubpass() calls us AFTER endCurrentMetalEncoding() but BEFORE it assigns
//     _renderSubpassIndex / _multiviewPassIndex / _canUseLayeredRendering, so a beginMetalRenderPass()
//     from in here resolves getSubpass() to the PREVIOUS subpass and builds an encoder over the wrong
//     attachments — which the caller's own beginMetalRenderPass() then immediately tears down.
//   - Subpass entry is the wrong place regardless: a self dependency orders work INSIDE the subpass,
//     and there are no draws yet to flush. The split has to happen where the dependency is consumed,
//     which is MVKCmdPipelineBarrier::encode()'s renderpass-restart path.
// (The waits are not consumed by being encoded — barrierWait() only reads fenceSlots.wait — so the
// pass the caller opens next still picks them up.)
static bool mvkSubpassDependencyNeedsSparseAliasSplit(const MVKSubpassDependency& spDep,
													  MVKCommandEncoder* cmdEncoder) {
	if (spDep.srcSubpass == spDep.dstSubpass) { return false; }
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	MVKCommandEncodingContext* ctx = cmdEncoder->_pEncodingContext;
	const bool conservativePendingWait = mvkDvc && ctx && ctx->submissionHasPendingWait && mvkDvc->hasSparseAliasedResources();
	const bool canHitSparseAlias = mvkDvc && !mvkSparseTestNoAliasCoherency() &&
								   (mvkDvc->hasActiveSparsePhysicalAliases() ||
									conservativePendingWait ||
									(mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()));
	if (!canHitSparseAlias) { return false; }
	if (mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()) { return true; }
	constexpr VkAccessFlags2 kMVKSubpassReadOnlyAccessMask =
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
	const bool isPureExec = (spDep.srcAccessMask == 0u && spDep.dstAccessMask == 0u);
	const bool hasUnsplitRPWrite = ctx && ctx->activeCBHasUnsplitSparseAliasWrite;
	const bool isPureRAR = !hasUnsplitRPWrite &&
						   (spDep.srcAccessMask != 0u && spDep.dstAccessMask != 0u) &&
						   (((spDep.srcAccessMask | spDep.dstAccessMask) & ~kMVKSubpassReadOnlyAccessMask) == 0u);
	if (isPureExec || isPureRAR) { return false; }
	const bool aliasTouched = !ctx || ctx->activeCBMayHaveTouchedSparseAlias ||
							  (conservativePendingWait ? mvkDvc->hasSparseAliasedBDAResources() : mvkDvc->hasActiveSparseAliasedBDABuffers()) ||
							  cmdEncoder->hasBoundDescriptorBuffers() ||
							  cmdEncoder->hasSparseAliasedAttachment(conservativePendingWait);
	return aliasTouched;
}

bool MVKRenderPass::needsSparseAliasSplitForSubpass(MVKCommandEncoder* cmdEncoder, uint32_t dstSubpass) const {
	for (const auto& spDep : _subpassDependencies) {
		if (spDep.dstSubpass != dstSubpass) { continue; }
		if (mvkSubpassDependencyNeedsSparseAliasSplit(spDep, cmdEncoder)) { return true; }
	}
	return false;
}

bool MVKRenderPass::hasInternalSparseAliasRiskForGroup(MVKCommandEncoder* cmdEncoder, const MVKFusedSubpassGroup& group) const {
	if (!group.usesFramebufferFetch || group.lastSubpass <= group.firstSubpass) { return false; }
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	MVKCommandEncodingContext* ctx = cmdEncoder->_pEncodingContext;
	const bool conservativePendingWait = mvkDvc && ctx && ctx->submissionHasPendingWait && mvkDvc->hasSparseAliasedResources();
	const bool canHitSparseAlias = mvkDvc && !mvkSparseTestNoAliasCoherency() &&
								   (mvkDvc->hasActiveSparsePhysicalAliases() ||
									conservativePendingWait ||
									(mvkSparseTestUnscopedAliasBarrier() && mvkDvc->hasSparseAliasedResources()));
	if (!canHitSparseAlias) { return false; }
	for (const auto& spDep : _subpassDependencies) {
		if (spDep.srcSubpass != VK_SUBPASS_EXTERNAL &&
			spDep.dstSubpass != VK_SUBPASS_EXTERNAL &&
			spDep.srcSubpass >= group.firstSubpass &&
			spDep.dstSubpass > group.firstSubpass &&
			spDep.dstSubpass <= group.lastSubpass &&
			spDep.srcSubpass != spDep.dstSubpass) {
			return true;
		}
	}
	return false;
}

void MVKRenderPass::encodeSubpassDependencyBarriers(MVKCommandEncoder* cmdEncoder, uint32_t dstSubpass) {
	MVKDevice* mvkDvc = cmdEncoder->getDevice();
	bool needSparseAliasSplit = false;
	bool hoistGroupExternalDeps = false;
	uint32_t hoistGroupLastSp = dstSubpass;
	if (dstSubpass != VK_SUBPASS_EXTERNAL && dstSubpass < _subpasses.size()) {
		const MVKFusedSubpassGroup& grp = _subpasses[dstSubpass].getFusedSubpassGroup();
		if (grp.usesFramebufferFetch && grp.lastSubpass > grp.firstSubpass && dstSubpass == grp.firstSubpass) {
			hoistGroupExternalDeps = true;
			hoistGroupLastSp = grp.lastSubpass;
		}
	}
	for (auto& spDep : _subpassDependencies) {
		const bool matchesDirect = (spDep.dstSubpass == dstSubpass);
		const bool matchesHoistedExternal = hoistGroupExternalDeps &&
											(spDep.srcSubpass == VK_SUBPASS_EXTERNAL) &&
											(spDep.dstSubpass > dstSubpass) &&
											(spDep.dstSubpass <= hoistGroupLastSp);
		if (!matchesDirect && !matchesHoistedExternal) { continue; }

		bool omittedOM = false;
		uint64_t sourceStageMask = mvkBarrierStagesFromPipelineStageFlags(spDep.srcStageMask, mvkDvc);
		uint64_t destStageMask = mvkBarrierStagesFromPipelineStageFlags(spDep.dstStageMask, mvkDvc, &omittedOM);
		if (omittedOM && sourceStageMask != 0) { cmdEncoder->noteObjectMeshWaitsOmitted(); }
		cmdEncoder->setBarrier(sourceStageMask, destStageMask);

		// non-self subpass dependencies (EXTERNAL -> subpass, subpass N -> N+1, subpass -> EXTERNAL)
		// must also flush Metal 4 placement-sparse UAT aliases across an MTLCommandBuffer split.
		if (!needSparseAliasSplit && mvkSubpassDependencyNeedsSparseAliasSplit(spDep, cmdEncoder)) {
			needSparseAliasSplit = true;
		}
	}
	if (needSparseAliasSplit) {
		cmdEncoder->endCurrentMetalEncoding();
		cmdEncoder->splitMTLCommandBufferForSparseAlias();
	}
}

bool MVKRenderPass::hasSubpassDependenciesFor(uint32_t dstSubpass) const {
	bool hoistGroupExternalDeps = false;
	uint32_t hoistGroupLastSp = dstSubpass;
	if (dstSubpass != VK_SUBPASS_EXTERNAL && dstSubpass < _subpasses.size()) {
		const MVKFusedSubpassGroup& grp = _subpasses[dstSubpass].getFusedSubpassGroup();
		if (grp.usesFramebufferFetch && grp.lastSubpass > grp.firstSubpass && dstSubpass == grp.firstSubpass) {
			hoistGroupExternalDeps = true;
			hoistGroupLastSp = grp.lastSubpass;
		}
	}
	for (const auto& spDep : _subpassDependencies) {
		const bool matchesDirect = (spDep.dstSubpass == dstSubpass);
		const bool matchesHoistedExternal = hoistGroupExternalDeps &&
											(spDep.srcSubpass == VK_SUBPASS_EXTERNAL) &&
											(spDep.dstSubpass > dstSubpass) &&
											(spDep.dstSubpass <= hoistGroupLastSp);
		if ((matchesDirect || matchesHoistedExternal) &&
			mvkBarrierStagesFromPipelineStageFlags(spDep.srcStageMask, _device) != 0 &&
			mvkBarrierStagesFromPipelineStageFlags(spDep.dstStageMask, _device) != 0) {
			return true;
		}
	}
	return false;
}

bool MVKRenderPass::hasSelfDependency(uint32_t subpassIndex) const {
	for (const auto& spDep : _subpassDependencies) {
		if (spDep.srcSubpass == subpassIndex && spDep.dstSubpass == subpassIndex) {
			return true;
		}
	}
	return false;
}

MVKRenderPass::MVKRenderPass(MVKDevice* device,
							 const VkRenderPassCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {

	const VkRenderPassInputAttachmentAspectCreateInfo* pInputAspectCreateInfo = nullptr;
	const VkRenderPassMultiviewCreateInfo* pMultiviewCreateInfo = nullptr;
	for (auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
		case VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO:
			pInputAspectCreateInfo = (const VkRenderPassInputAttachmentAspectCreateInfo*)next;
			break;
		case VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO:
			pMultiviewCreateInfo = (const VkRenderPassMultiviewCreateInfo*)next;
			break;
		default:
			break;
		}
	}

	const uint32_t* viewMasks = nullptr;
	const int32_t* viewOffsets = nullptr;
	if (pMultiviewCreateInfo && pMultiviewCreateInfo->subpassCount) {
		viewMasks = pMultiviewCreateInfo->pViewMasks;
	}
	if (pMultiviewCreateInfo && pMultiviewCreateInfo->dependencyCount) {
		viewOffsets = pMultiviewCreateInfo->pViewOffsets;
	}

	// Add attachments first so subpasses can access them during creation
	_attachments.reserve(pCreateInfo->attachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
		_attachments.emplace_back(this, &pCreateInfo->pAttachments[i]);
	}

	// Add subpasses and dependencies
	_subpasses.reserve(pCreateInfo->subpassCount);
	for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
		_subpasses.emplace_back(this, &pCreateInfo->pSubpasses[i], pInputAspectCreateInfo, viewMasks ? viewMasks[i] : 0);
	}
	_subpassDependencies.reserve(pCreateInfo->dependencyCount);
	for (uint32_t i = 0; i < pCreateInfo->dependencyCount; i++) {
		_subpassDependencies.emplace_back(pCreateInfo->pDependencies[i], viewOffsets ? viewOffsets[i] : 0);
	}

	// Link attachments to subpasses
	linkAttachments();
}

MVKRenderPass::MVKRenderPass(MVKDevice* device,
							 const VkRenderPassCreateInfo2* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {

	// Add attachments first so subpasses can access them during creation
	_attachments.reserve(pCreateInfo->attachmentCount);
	for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
		_attachments.emplace_back(this, &pCreateInfo->pAttachments[i]);
	}

	// Add subpasses and dependencies
	_subpasses.reserve(pCreateInfo->subpassCount);
	for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
		_subpasses.emplace_back(this, &pCreateInfo->pSubpasses[i]);
	}
	_subpassDependencies.reserve(pCreateInfo->dependencyCount);
	for (uint32_t i = 0; i < pCreateInfo->dependencyCount; i++) {
		auto& spDep = pCreateInfo->pDependencies[i];

		const VkMemoryBarrier2* pMemoryBarrier2 = nullptr;
		for (auto* next = (const VkBaseInStructure*)spDep.pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_MEMORY_BARRIER_2:
					pMemoryBarrier2 = (const VkMemoryBarrier2*)next;
					break;
				default:
					break;
			}
		}
		_subpassDependencies.emplace_back(spDep, pMemoryBarrier2);
	}

	// Link attachments to subpasses
	linkAttachments();
}

MVKRenderPass::MVKRenderPass(MVKDevice* device, const VkRenderingInfo* pRenderingInfo) : MVKVulkanAPIDeviceObject(device) {

	_renderingFlags = pRenderingInfo->flags;

	// Add attachments first so subpasses can access them during creation
	// Attachments alternate between color and resolve, even if resolved are unused, then with depth, depth resolve, stencil, and stencil resolve at the end.
	// Both the dynamic Framebuffer attachments, and the attachments and clear values in MVKCommandEncoder::beginRendering() need to be laid out identically.
	uint32_t attCnt = 0;
	MVKRenderingAttachmentIterator attIter(pRenderingInfo);
	attIter.iterate([&](const VkRenderingAttachmentInfo* pAttInfo, VkImageAspectFlagBits aspect, MVKImageView* imgView, bool isResolveAttachment)->void {
		attCnt++;
	});
	_attachments.reserve(attCnt);
	attIter.iterate([&](const VkRenderingAttachmentInfo* pAttInfo, VkImageAspectFlagBits aspect, MVKImageView* imgView, bool isResolveAttachment)->void {
		_attachments.emplace_back(this, pAttInfo, isResolveAttachment);
	});

	// Add subpass
	_subpasses.emplace_back(this, pRenderingInfo);

	// Link attachments to subpasses
	linkAttachments();
}

// Link attachments to subpasses
void MVKRenderPass::linkAttachments() {
	for (auto& att : _attachments) {
		att.linkToSubpasses();
	}
	planFusedSubpassGroups();
}

void MVKRenderPass::initSingletonFusedSubpassGroups() {
	_fusedSubpassGroups.clear();
	_fusedSubpassGroups.reserve(_subpasses.size());
	for (uint32_t spIdx = 0; spIdx < _subpasses.size(); ++spIdx) {
		MVKRenderSubpass& sp = _subpasses[spIdx];
		MVKFusedSubpassGroup group;
		group.firstSubpass = spIdx;
		group.lastSubpass = spIdx;
		const uint32_t caCnt = uint32_t(sp._colorAttachments.size());
		group.unifiedColorSlotCount = std::min(caCnt, kMVKMaxColorAttachmentCount);
		sp._colorAttToUnifiedSlot.clear();
		sp._colorAttToUnifiedSlot.resize(caCnt, 0xFFu);
		for (uint32_t caIdx = 0; caIdx < group.unifiedColorSlotCount; ++caIdx) {
			uint32_t rpAtt = sp._colorAttachments[caIdx].attachment;
			group.unifiedColorRPAtts[caIdx] = rpAtt;
			if (rpAtt != VK_ATTACHMENT_UNUSED) {
				sp._colorAttToUnifiedSlot[caIdx] = static_cast<uint8_t>(caIdx);
			}
		}
		sp._inputAttToUnifiedSlot.clear();
		sp._inputAttToUnifiedSlot.resize(sp._inputAttachments.size(), 0xFFu);
		group.depthRPAtt = sp._depthAttachment.attachment;
		group.stencilRPAtt = sp._stencilAttachment.attachment;
		group.sampleCount = sp.getSampleCount();
		group.usesFramebufferFetch = false;
		group.isDepthReadOnlyAcrossGroup = sp.isDepthAttachmentUsed() &&
			mvkIsReadOnlyAttachmentLayout(sp._depthAttachment.layout, false);
		group.isStencilReadOnlyAcrossGroup = sp.isStencilAttachmentUsed() &&
			mvkIsReadOnlyAttachmentLayout(sp._stencilAttachment.layout, true);
		group.hasDepthOrStencilInputAttachment = sp._isInputAttachmentDepthStencilAttachment;
		sp._fusedGroupIndex = uint32_t(_fusedSubpassGroups.size());
		_fusedSubpassGroups.push_back(group);
	}
}

static inline void mvkLogFBFetchReject(uint32_t firstSp, uint32_t candSp, const char* reason) {
	if (__builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
		fprintf(stderr, "FBFETCH_REJECT first=%u cand=%u reason=%s\n", firstSp, candSp, reason);
		fflush(stderr);
	}
}

void MVKRenderPass::planFusedSubpassGroups() {
	// Rule 1 & device preconditions: legacy render pass only on Apple Silicon TBDR (MSL >= 2.3).
	if (_subpasses.empty() ||
		_subpasses[0].isDynamicRendering() ||
		!_device ||
		!_device->getPhysicalDevice()->supportsFramebufferFetchSubpasses() ||
		_device->isFBFetchTestDisabled()) {
		initSingletonFusedSubpassGroups();
		return;
	}

	MVKPixelFormats* pixFmts = getPixelFormats();
	const auto gpuCaps = getPhysicalDevice()->getMTLDeviceCapabilities();
	const uint32_t maxColorTileBytes = gpuCaps.supportsApple9 ? 128u : 32u;
	const bool noSlotRemap = _device->isFBFetchTestNoSlotRemap();

	constexpr VkPipelineStageFlags2 kMVKFBFetchRenderStages =
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	constexpr VkAccessFlags2 kMVKFBFetchTileAccesses =
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;

	auto isValidColorAtt = [&](uint32_t rpAttIdx, uint32_t* outBpp = nullptr) -> bool {
		if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _attachments.size()) { return false; }
		MVKAttachmentDescription& att = _attachments[rpAttIdx];
		if (att.getSampleCount() != VK_SAMPLE_COUNT_1_BIT) { return false; }
		VkFormat vkFmt = att.getFormat();
		if (pixFmts->getChromaSubsamplingPlaneCount(vkFmt) > 1u) { return false; }
		MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(vkFmt);
		if (mtlFmt == MTLPixelFormatInvalid ||
			pixFmts->isDepthFormat(mtlFmt) ||
			pixFmts->isStencilFormat(mtlFmt)) { return false; }
		if (!mvkAreAllFlagsEnabled(pixFmts->getCapabilities(mtlFmt), kMVKMTLFmtCapsColorAtt)) { return false; }
		VkExtent2D blk = pixFmts->getBlockTexelSize(mtlFmt);
		uint32_t bpp = pixFmts->getBytesPerBlock(mtlFmt);
		if (blk.width != 1u || blk.height != 1u || bpp == 0u) { return false; }
		if (outBpp) { *outBpp = bpp; }
		return true;
	};

	auto isColorAspectRPAtt = [&](uint32_t rpAttIdx) -> bool {
		if (rpAttIdx == VK_ATTACHMENT_UNUSED || rpAttIdx >= _attachments.size()) { return false; }
		MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(_attachments[rpAttIdx].getFormat());
		return mtlFmt != MTLPixelFormatInvalid && !pixFmts->isDepthFormat(mtlFmt) && !pixFmts->isStencilFormat(mtlFmt);
	};

	auto subpassHasResolves = [&](const MVKRenderSubpass& sp) -> bool {
		for (const auto& ra : sp._resolveAttachments) {
			if (ra.attachment != VK_ATTACHMENT_UNUSED) { return true; }
		}
		return (sp._depthResolveAttachment.attachment != VK_ATTACHMENT_UNUSED && sp._depthResolveMode != VK_RESOLVE_MODE_NONE) ||
		       (sp._stencilResolveAttachment.attachment != VK_ATTACHMENT_UNUSED && sp._stencilResolveMode != VK_RESOLVE_MODE_NONE);
	};

	auto subpassBaseEligible = [&](MVKRenderSubpass& sp, const char** outReason) -> bool {
		if (sp.isMultiview()) { *outReason = "multiview"; return false; }
		if (!sp.hasColorAttachments() && !sp.isDepthAttachmentUsed() && !sp.isStencilAttachmentUsed()) {
			*outReason = "attachmentless";
			return false;
		}
		if (sp.getSampleCount() != VK_SAMPLE_COUNT_1_BIT) { *outReason = "msaa"; return false; }
		if (sp.isDepthAttachmentUsed() && _attachments[sp._depthAttachment.attachment].getSampleCount() != VK_SAMPLE_COUNT_1_BIT) {
			*outReason = "msaa";
			return false;
		}
		if (sp.isStencilAttachmentUsed() && _attachments[sp._stencilAttachment.attachment].getSampleCount() != VK_SAMPLE_COUNT_1_BIT) {
			*outReason = "msaa";
			return false;
		}
		if (subpassHasResolves(sp)) { *outReason = "resolve_attachment"; return false; }
		for (const auto& ca : sp._colorAttachments) {
			if (ca.attachment != VK_ATTACHMENT_UNUSED && !isValidColorAtt(ca.attachment)) {
				*outReason = "unsupported_color_fmt";
				return false;
			}
		}
		return true;
	};

	auto internalDepIsTilePure = [&](const MVKSubpassDependency& dep, const char** outReason) -> bool {
		if (!mvkIsAnyFlagEnabled(dep.dependencyFlags, VK_DEPENDENCY_BY_REGION_BIT)) {
			*outReason = "no_by_region_dep";
			return false;
		}
		if ((dep.srcStageMask & ~kMVKFBFetchRenderStages) != 0u ||
			(dep.dstStageMask & ~kMVKFBFetchRenderStages) != 0u) {
			*outReason = "non_tile_internal_dep";
			return false;
		}
		if (mvkIsAnyFlagEnabled(dep.srcStageMask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) &&
			!mvkIsAnyFlagEnabled(dep.srcAccessMask, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
			*outReason = "exec_only_frag_dep";
			return false;
		}
		if (mvkIsAnyFlagEnabled(dep.dstStageMask, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) &&
			!mvkIsAnyFlagEnabled(dep.dstAccessMask, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
			*outReason = "exec_only_frag_dep";
			return false;
		}
		if ((dep.srcAccessMask & ~kMVKFBFetchTileAccesses) != 0u ||
			(dep.dstAccessMask & ~kMVKFBFetchTileAccesses) != 0u) {
			*outReason = "non_tile_internal_dep";
			return false;
		}
		return true;
	};

	auto selfDepIsElidableRODS = [](const MVKSubpassDependency& dep, const MVKRenderSubpass& sp) -> bool {
		return mvkIsAnyFlagEnabled(dep.dependencyFlags, VK_DEPENDENCY_BY_REGION_BIT) &&
			   dep.srcStageMask != 0u && (dep.srcStageMask & ~kMVKRODSPureRARSrcStages) == 0u &&
			   dep.dstStageMask == kMVKRODSPureRARDstStages &&
			   dep.srcAccessMask != 0u && (dep.srcAccessMask & ~kMVKRODSPureRARSrcAccesses) == 0u &&
			   dep.dstAccessMask != 0u && (dep.dstAccessMask & ~kMVKRODSPureRARDstAccesses) == 0u &&
			   sp.hasOnlyStrictColorAndReadOnlyDSLayouts(/*requireFBFetchForColorSelfInput=*/false, /*inFBFetchEncoder=*/false);
	};

	auto findInArray = [](const uint32_t* arr, uint32_t cnt, uint32_t rpAtt) -> int32_t {
		for (uint32_t i = 0; i < cnt; ++i) {
			if (arr[i] == rpAtt) { return int32_t(i); }
		}
		return -1;
	};

	auto subpassRefsAttachment = [](const MVKRenderSubpass& sp, uint32_t rpAtt) -> bool {
		for (const auto& ca : sp._colorAttachments) {
			if (ca.attachment == rpAtt) { return true; }
		}
		for (const auto& ia : sp._inputAttachments) {
			if (ia.attachment == rpAtt) { return true; }
		}
		for (uint32_t pa : sp._preserveAttachments) {
			if (pa == rpAtt) { return true; }
		}
		return false;
	};

	_fusedSubpassGroups.clear();
	_fusedSubpassGroups.reserve(_subpasses.size());

	const uint32_t spCount = uint32_t(_subpasses.size());
	uint32_t firstSp = 0u;
	while (firstSp < spCount) {
		MVKRenderSubpass& sp0 = _subpasses[firstSp];
		MVKFusedSubpassGroup group;
		group.firstSubpass = firstSp;
		group.lastSubpass = firstSp;
		group.sampleCount = sp0.getSampleCount();
		group.depthRPAtt = sp0._depthAttachment.attachment;
		group.stencilRPAtt = sp0._stencilAttachment.attachment;
		group.isDepthReadOnlyAcrossGroup = sp0.isDepthAttachmentUsed() &&
			mvkIsReadOnlyAttachmentLayout(sp0._depthAttachment.layout, false);
		group.isStencilReadOnlyAcrossGroup = sp0.isStencilAttachmentUsed() &&
			mvkIsReadOnlyAttachmentLayout(sp0._stencilAttachment.layout, true);
		group.hasDepthOrStencilInputAttachment = sp0._isInputAttachmentDepthStencilAttachment;

		const char* baseFailReason = nullptr;
		const bool sp0Eligible = subpassBaseEligible(sp0, &baseFailReason) &&
			(sp0._colorAttachments.size() <= kMVKMaxColorAttachmentCount);

		// Populate initial unified color slots strictly from sp0._colorAttachments.
		uint32_t initCaCnt = uint32_t(sp0._colorAttachments.size());
		group.unifiedColorSlotCount = std::min(initCaCnt, kMVKMaxColorAttachmentCount);
		for (uint32_t u = 0; u < group.unifiedColorSlotCount; ++u) {
			group.unifiedColorRPAtts[u] = sp0._colorAttachments[u].attachment;
		}

		uint32_t groupTileBytes = 0u;
		bool sp0TileOk = sp0Eligible;
		if (sp0TileOk) {
			for (uint32_t u = 0; u < group.unifiedColorSlotCount; ++u) {
				if (group.unifiedColorRPAtts[u] != VK_ATTACHMENT_UNUSED) {
					uint32_t bpp = 0u;
					if (!isValidColorAtt(group.unifiedColorRPAtts[u], &bpp)) { sp0TileOk = false; baseFailReason = "unsupported_color_fmt"; break; }
					groupTileBytes += bpp;
				}
			}
			if (sp0TileOk && groupTileBytes > maxColorTileBytes) {
				sp0TileOk = false;
				baseFailReason = "tile_bytes_exceeded";
			}
		}

		if (sp0TileOk) {
			// Greedily try to join s_next = firstSp + 1, ...
			for (uint32_t sNext = firstSp + 1u; sNext < spCount; ++sNext) {
				MVKRenderSubpass& candSp = _subpasses[sNext];
				const char* rejectReason = nullptr;

				// Rules 2, 3, 4, 5 (format): base subpass eligibility.
				if (!subpassBaseEligible(candSp, &rejectReason)) {
					mvkLogFBFetchReject(firstSp, sNext, rejectReason);
					break;
				}
				// Rule 13: legacy dithering parity.
				if (candSp._isDitheringEnabled != sp0._isDitheringEnabled) {
					mvkLogFBFetchReject(firstSp, sNext, "dithering_mismatch");
					break;
				}
				// Rule 10a & 10b: synchronization & dependency soundness.
				bool depOk = true;
				bool candUsedElidableRODSSelfDep = false;
				for (const auto& dep : _subpassDependencies) {
					if (dep.dstSubpass == sNext) {
						if (dep.srcSubpass == VK_SUBPASS_EXTERNAL) {
							if (dep.srcStageMask == 0u || dep.dstStageMask == 0u ||
								(dep.srcStageMask & ~kMVKFBFetchRenderStages) != 0u ||
								(dep.dstStageMask & ~kMVKFBFetchRenderStages) != 0u) {
								rejectReason = "external_non_render_dep";
								depOk = false;
								break;
							}
						} else if (dep.srcSubpass < firstSp) {
							rejectReason = "earlier_group_dep";
							depOk = false;
							break;
						}
					}
					if (dep.srcSubpass != VK_SUBPASS_EXTERNAL &&
						dep.dstSubpass != VK_SUBPASS_EXTERNAL &&
						dep.srcSubpass >= firstSp && dep.srcSubpass <= sNext &&
						dep.dstSubpass >= firstSp && dep.dstSubpass <= sNext) {
						if (dep.srcSubpass < dep.dstSubpass) {
							if (!internalDepIsTilePure(dep, &rejectReason)) {
								depOk = false;
								break;
							}
						} else if (dep.srcSubpass == dep.dstSubpass) {
							const char* selfDepReject = nullptr;
							if (!internalDepIsTilePure(dep, &selfDepReject)) {
								const MVKRenderSubpass& selfSp = _subpasses[dep.srcSubpass];
								if (selfDepIsElidableRODS(dep, selfSp) && !selfSp.hasSameSubpassColorInputOverlap()) {
									candUsedElidableRODSSelfDep = true;
								} else {
									rejectReason = selfDepReject;
									depOk = false;
									break;
								}
							}
						}
					}
				}
				if (!depOk) {
					mvkLogFBFetchReject(firstSp, sNext, rejectReason);
					break;
				}

				// Rule 5: tentative unified color slots strictly from _colorAttachments.
				uint32_t candSlots[kMVKMaxColorAttachmentCount];
				for (uint32_t u = 0; u < kMVKMaxColorAttachmentCount; ++u) {
					candSlots[u] = (u < group.unifiedColorSlotCount) ? group.unifiedColorRPAtts[u] : VK_ATTACHMENT_UNUSED;
				}
				uint32_t candSlotCnt = group.unifiedColorSlotCount;
				bool introducedNewColor = false;
				bool slotOk = true;
				for (uint32_t caIdx = 0; caIdx < candSp._colorAttachments.size(); ++caIdx) {
					uint32_t rpAtt = candSp._colorAttachments[caIdx].attachment;
					if (rpAtt == VK_ATTACHMENT_UNUSED) { continue; }
					int32_t existing = findInArray(candSlots, candSlotCnt, rpAtt);
					uint32_t assignedSlot = 0u;
					if (existing >= 0) {
						assignedSlot = uint32_t(existing);
					} else {
						// Reuse any empty UNUSED slot only if caIdx itself is UNUSED? Keep deterministic append
						// (or slot caIdx if unused and < candSlotCnt? No: append keeps earlier subpass slot indices stable!).
						if (candSlotCnt >= kMVKMaxColorAttachmentCount) {
							rejectReason = "color_slot_overflow";
							slotOk = false;
							break;
						}
						assignedSlot = candSlotCnt++;
						candSlots[assignedSlot] = rpAtt;
						introducedNewColor = true;
					}
					if (noSlotRemap && assignedSlot != caIdx) {
						rejectReason = "no_slot_remap_knob";
						slotOk = false;
						break;
					}
				}
				if (!slotOk) {
					mvkLogFBFetchReject(firstSp, sNext, rejectReason);
					break;
				}

				// Rule 12: positive color tile-sharing requirement with [firstSp..sNext-1].
				bool sharesColorWithPrev = false;
				for (const auto& ca : candSp._colorAttachments) {
					if (ca.attachment != VK_ATTACHMENT_UNUSED &&
						findInArray(group.unifiedColorRPAtts, group.unifiedColorSlotCount, ca.attachment) >= 0) {
						sharesColorWithPrev = true;
						break;
					}
				}
				if (!sharesColorWithPrev) {
					for (const auto& ia : candSp._inputAttachments) {
						if (ia.attachment != VK_ATTACHMENT_UNUSED &&
							findInArray(group.unifiedColorRPAtts, group.unifiedColorSlotCount, ia.attachment) >= 0) {
							sharesColorWithPrev = true;
							break;
						}
					}
				}
				if (!sharesColorWithPrev) {
					mvkLogFBFetchReject(firstSp, sNext, "disjoint_subpasses");
					break;
				}

				// Rule 6: Apple Silicon color tile-memory cap (D/S accounted separately).
				uint32_t candTileBytes = 0u;
				for (uint32_t u = 0; u < candSlotCnt; ++u) {
					if (candSlots[u] != VK_ATTACHMENT_UNUSED) {
						uint32_t bpp = 0u;
						if (!isValidColorAtt(candSlots[u], &bpp)) {
							rejectReason = "unsupported_color_fmt";
							break;
						}
						candTileBytes += bpp;
					}
				}
				if (rejectReason) {
					mvkLogFBFetchReject(firstSp, sNext, rejectReason);
					break;
				}
				if (candTileBytes > maxColorTileBytes) {
					mvkLogFBFetchReject(firstSp, sNext, "tile_bytes_exceeded");
					break;
				}

				// Rule 7: compatible depth & stencil attachments + combined D32S8 RW-depth -> RO-stencil guard.
				uint32_t candDepthAtt = group.depthRPAtt;
				uint32_t candStencilAtt = group.stencilRPAtt;
				if (candSp.isDepthAttachmentUsed()) {
					if (candDepthAtt != VK_ATTACHMENT_UNUSED && candDepthAtt != candSp._depthAttachment.attachment) {
						mvkLogFBFetchReject(firstSp, sNext, "ds_mismatch");
						break;
					}
					candDepthAtt = candSp._depthAttachment.attachment;
				}
				if (candSp.isStencilAttachmentUsed()) {
					if (candStencilAtt != VK_ATTACHMENT_UNUSED && candStencilAtt != candSp._stencilAttachment.attachment) {
						mvkLogFBFetchReject(firstSp, sNext, "ds_mismatch");
						break;
					}
					candStencilAtt = candSp._stencilAttachment.attachment;
				}
				bool anyDepthUsed = false;
				bool candDepthRO = true;
				bool anyStencilUsed = false;
				bool candStencilRO = true;
				bool sawRWDepthBefore = false;
				bool combinedRWDepthToROStencil = false;
				for (uint32_t spIdx = firstSp; spIdx <= sNext; ++spIdx) {
					const MVKRenderSubpass& sp = _subpasses[spIdx];
					if (sp.isDepthAttachmentUsed()) {
						anyDepthUsed = true;
						bool ro = mvkIsReadOnlyAttachmentLayout(sp._depthAttachment.layout, false);
						if (!ro) {
							candDepthRO = false;
							sawRWDepthBefore = true;
						}
					}
					if (sp.isStencilAttachmentUsed()) {
						anyStencilUsed = true;
						bool ro = mvkIsReadOnlyAttachmentLayout(sp._stencilAttachment.layout, true);
						if (!ro) { candStencilRO = false; }
						if (candDepthAtt != VK_ATTACHMENT_UNUSED && candDepthAtt == candStencilAtt &&
							sawRWDepthBefore && ro) {
							combinedRWDepthToROStencil = true;
						}
					}
				}
				candDepthRO = anyDepthUsed && candDepthRO;
				candStencilRO = anyStencilUsed && candStencilRO;
				if (combinedRWDepthToROStencil) {
					mvkLogFBFetchReject(firstSp, sNext, "combined_ds_rw_to_ro_stencil");
					break;
				}
				if (candUsedElidableRODSSelfDep) {
					bool roDSGroupOk = (candDepthAtt == VK_ATTACHMENT_UNUSED || candDepthRO) &&
									   (candStencilAtt == VK_ATTACHMENT_UNUSED || candStencilRO);
					for (uint32_t spIdx = firstSp; spIdx <= sNext && roDSGroupOk; ++spIdx) {
						if (!_subpasses[spIdx].hasOnlyStrictColorAndReadOnlyDSLayouts(/*requireFBFetchForColorSelfInput=*/false, /*inFBFetchEncoder=*/false)) {
							roDSGroupOk = false;
						}
					}
					if (!roDSGroupOk) {
						mvkLogFBFetchReject(firstSp, sNext, "ro_ds_selfdep_group_mismatch");
						break;
					}
				}

				// Rule 8 & Rule 9: D/S input attachment guard + color input eligibility + <= 8 inputs & iaIdx <= 254.
				bool candHasDSInput = false;
				bool candHasDepthInput = false;
				bool candHasStencilInput = false;
				bool inputsOk = true;
				for (uint32_t spIdx = firstSp; spIdx <= sNext && inputsOk; ++spIdx) {
					const MVKRenderSubpass& sp = _subpasses[spIdx];
					uint32_t mappedColorInputs = 0u;
					for (uint32_t inIdx = 0; inIdx < sp._inputAttachments.size(); ++inIdx) {
						const auto& inRef = sp._inputAttachments[inIdx];
						uint32_t rpAtt = inRef.attachment;
						if (rpAtt == VK_ATTACHMENT_UNUSED) { continue; }
						if (rpAtt >= _attachments.size()) {
							rejectReason = "invalid_input_att";
							inputsOk = false;
							break;
						}
						MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(_attachments[rpAtt].getFormat());
						bool isDepthIn = pixFmts->isDepthFormat(mtlFmt) && mvkIsAnyFlagEnabled(inRef.aspectMask, VK_IMAGE_ASPECT_DEPTH_BIT);
						bool isStencilIn = pixFmts->isStencilFormat(mtlFmt) && mvkIsAnyFlagEnabled(inRef.aspectMask, VK_IMAGE_ASPECT_STENCIL_BIT);
						if (isDepthIn || isStencilIn) {
							if (isDepthIn && rpAtt == candDepthAtt) {
								candHasDepthInput = true;
								candHasDSInput = true;
							}
							if (isStencilIn && rpAtt == candStencilAtt) {
								candHasStencilInput = true;
								candHasDSInput = true;
							}
							continue;
						}
						int32_t slot = findInArray(candSlots, candSlotCnt, rpAtt);
						if (slot >= 0) {
							if (inIdx > 254u || mappedColorInputs >= kMVKMaxColorAttachmentCount) {
								rejectReason = "input_count_or_index_overflow";
								inputsOk = false;
								break;
							}
							mappedColorInputs++;
						} else if (spIdx > firstSp) {
							rejectReason = "unattached_color_input";
							inputsOk = false;
							break;
						}
					}
				}
				if (!inputsOk) {
					mvkLogFBFetchReject(firstSp, sNext, rejectReason);
					break;
				}
				const bool combinedDS = (candDepthAtt != VK_ATTACHMENT_UNUSED && candDepthAtt == candStencilAtt);
				if (candHasDepthInput) {
					if (!candDepthRO || (combinedDS && !candStencilRO)) {
						mvkLogFBFetchReject(firstSp, sNext, combinedDS && candDepthRO ? "writable_combined_ds_input" : "writable_ds_input");
						break;
					}
					if (_attachments[candDepthAtt]._info.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
						(combinedDS && _attachments[candDepthAtt]._info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)) {
						mvkLogFBFetchReject(firstSp, sNext, "clear_ro_ds_input");
						break;
					}
				}
				if (candHasStencilInput) {
					if (!candStencilRO || (combinedDS && !candDepthRO)) {
						mvkLogFBFetchReject(firstSp, sNext, combinedDS && candStencilRO ? "writable_combined_ds_input" : "writable_ds_input");
						break;
					}
					if (_attachments[candStencilAtt]._info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
						(combinedDS && _attachments[candStencilAtt]._info.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)) {
						mvkLogFBFetchReject(firstSp, sNext, "clear_ro_ds_input");
						break;
					}
				}

				// Rule 11: Strengthened anti-VkFramebuffer-aliasing invariant.
				// If sNext introduces any new color attachment, EVERY color-aspect attachment
				// previously referenced in [firstSp..sNext-1] (_color U color _input U color _preserve)
				// MUST remain referenced in sNext.
				if (introducedNewColor) {
					bool aliasSafe = true;
					for (uint32_t spIdx = firstSp; spIdx < sNext && aliasSafe; ++spIdx) {
						const MVKRenderSubpass& prevSp = _subpasses[spIdx];
						for (const auto& ca : prevSp._colorAttachments) {
							if (isColorAspectRPAtt(ca.attachment) && !subpassRefsAttachment(candSp, ca.attachment)) {
								aliasSafe = false;
								break;
							}
						}
						if (!aliasSafe) { break; }
						for (const auto& ia : prevSp._inputAttachments) {
							if (isColorAspectRPAtt(ia.attachment) && !subpassRefsAttachment(candSp, ia.attachment)) {
								aliasSafe = false;
								break;
							}
						}
						if (!aliasSafe) { break; }
						for (uint32_t pa : prevSp._preserveAttachments) {
							if (isColorAspectRPAtt(pa) && !subpassRefsAttachment(candSp, pa)) {
								aliasSafe = false;
								break;
							}
						}
					}
					if (!aliasSafe) {
						mvkLogFBFetchReject(firstSp, sNext, "fb_alias_risk");
						break;
					}
				}

				// All 13 rules passed — commit sNext into group!
				group.lastSubpass = sNext;
				group.unifiedColorSlotCount = candSlotCnt;
				for (uint32_t u = 0; u < kMVKMaxColorAttachmentCount; ++u) {
					group.unifiedColorRPAtts[u] = candSlots[u];
				}
				group.depthRPAtt = candDepthAtt;
				group.stencilRPAtt = candStencilAtt;
				group.isDepthReadOnlyAcrossGroup = candDepthRO;
				group.isStencilReadOnlyAcrossGroup = candStencilRO;
				group.hasDepthOrStencilInputAttachment = candHasDSInput;
				groupTileBytes = candTileBytes;
			}
		} else if (baseFailReason && firstSp + 1u < spCount) {
			mvkLogFBFetchReject(firstSp, firstSp + 1u, baseFailReason);
		}

		if (group.lastSubpass > group.firstSubpass) {
			group.usesFramebufferFetch = true;
		} else if (sp0TileOk) {
			// Single-subpass color self-dependency [s..s]: enable FB-fetch if sp0 reads one of its own color outputs
			// and satisfies Rules 5/6/8/10b.
			bool hasColorSelfOverlap = false;
			uint32_t mappedColorInputs = 0u;
			bool selfInputOk = true;
			bool hasDepthInput = false;
			bool hasStencilInput = false;
			for (uint32_t inIdx = 0; inIdx < sp0._inputAttachments.size(); ++inIdx) {
				const auto& inRef = sp0._inputAttachments[inIdx];
				uint32_t rpAtt = inRef.attachment;
				if (rpAtt == VK_ATTACHMENT_UNUSED) { continue; }
				if (rpAtt >= _attachments.size()) { selfInputOk = false; break; }
				MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(_attachments[rpAtt].getFormat());
				bool isDepthIn = pixFmts->isDepthFormat(mtlFmt) && mvkIsAnyFlagEnabled(inRef.aspectMask, VK_IMAGE_ASPECT_DEPTH_BIT);
				bool isStencilIn = pixFmts->isStencilFormat(mtlFmt) && mvkIsAnyFlagEnabled(inRef.aspectMask, VK_IMAGE_ASPECT_STENCIL_BIT);
				if (isDepthIn || isStencilIn) {
					if (isDepthIn && rpAtt == group.depthRPAtt) { hasDepthInput = true; }
					if (isStencilIn && rpAtt == group.stencilRPAtt) { hasStencilInput = true; }
					continue;
				}
				int32_t slot = findInArray(group.unifiedColorRPAtts, group.unifiedColorSlotCount, rpAtt);
				if (slot >= 0) {
					if (inIdx > 254u || mappedColorInputs >= kMVKMaxColorAttachmentCount) {
						selfInputOk = false;
						break;
					}
					mappedColorInputs++;
					hasColorSelfOverlap = true;
				}
			}
			if (hasColorSelfOverlap && selfInputOk) {
				bool dsOk = true;
				const bool combinedDS = (group.depthRPAtt != VK_ATTACHMENT_UNUSED && group.depthRPAtt == group.stencilRPAtt);
				if (hasDepthInput && (!group.isDepthReadOnlyAcrossGroup || (combinedDS && !group.isStencilReadOnlyAcrossGroup) ||
									  _attachments[group.depthRPAtt]._info.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
									  (combinedDS && _attachments[group.depthRPAtt]._info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))) {
					dsOk = false;
					const bool allRO = group.isDepthReadOnlyAcrossGroup && (!combinedDS || group.isStencilReadOnlyAcrossGroup);
					mvkLogFBFetchReject(firstSp, firstSp, allRO ? "clear_ro_ds_input" : (combinedDS && group.isDepthReadOnlyAcrossGroup ? "writable_combined_ds_input" : "writable_ds_input"));
				}
				if (dsOk && hasStencilInput && (!group.isStencilReadOnlyAcrossGroup || (combinedDS && !group.isDepthReadOnlyAcrossGroup) ||
												_attachments[group.stencilRPAtt]._info.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
												(combinedDS && _attachments[group.stencilRPAtt]._info.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))) {
					dsOk = false;
					const bool allRO = group.isStencilReadOnlyAcrossGroup && (!combinedDS || group.isDepthReadOnlyAcrossGroup);
					mvkLogFBFetchReject(firstSp, firstSp, allRO ? "clear_ro_ds_input" : (combinedDS && group.isStencilReadOnlyAcrossGroup ? "writable_combined_ds_input" : "writable_ds_input"));
				}
				bool selfDepOk = dsOk;
				bool hasSelfDep = false;
				const char* selfDepReject = nullptr;
				for (const auto& dep : _subpassDependencies) {
					if (!selfDepOk) { break; }
					if (dep.srcSubpass == firstSp && dep.dstSubpass == firstSp) {
						hasSelfDep = true;
						if (!internalDepIsTilePure(dep, &selfDepReject)) {
							selfDepOk = false;
							mvkLogFBFetchReject(firstSp, firstSp, selfDepReject);
						}
					}
				}
				if (selfDepOk && hasSelfDep) {
					group.usesFramebufferFetch = true;
					group.hasDepthOrStencilInputAttachment = (hasDepthInput || hasStencilInput);
				}
			}
		}

		const uint32_t groupIdx = uint32_t(_fusedSubpassGroups.size());
		_fusedSubpassGroups.push_back(group);

		for (uint32_t spIdx = group.firstSubpass; spIdx <= group.lastSubpass; ++spIdx) {
			MVKRenderSubpass& sp = _subpasses[spIdx];
			sp._fusedGroupIndex = groupIdx;
			const uint32_t caCnt = uint32_t(sp._colorAttachments.size());
			sp._colorAttToUnifiedSlot.clear();
			sp._colorAttToUnifiedSlot.resize(caCnt, 0xFFu);
			for (uint32_t caIdx = 0; caIdx < caCnt; ++caIdx) {
				uint32_t rpAtt = sp._colorAttachments[caIdx].attachment;
				if (rpAtt == VK_ATTACHMENT_UNUSED) { continue; }
				int32_t u = findInArray(group.unifiedColorRPAtts, group.unifiedColorSlotCount, rpAtt);
				if (u >= 0) {
					sp._colorAttToUnifiedSlot[caIdx] = static_cast<uint8_t>(u);
				}
			}
			sp._inputAttToUnifiedSlot.clear();
			sp._inputAttToUnifiedSlot.resize(sp._inputAttachments.size(), 0xFFu);
			if (group.usesFramebufferFetch) {
				for (uint32_t inIdx = 0; inIdx < sp._inputAttachments.size(); ++inIdx) {
					const auto& inRef = sp._inputAttachments[inIdx];
					uint32_t rpAtt = inRef.attachment;
					if (rpAtt == VK_ATTACHMENT_UNUSED || !isColorAspectRPAtt(rpAtt)) { continue; }
					int32_t u = findInArray(group.unifiedColorRPAtts, group.unifiedColorSlotCount, rpAtt);
					if (u >= 0) {
						sp._inputAttToUnifiedSlot[inIdx] = static_cast<uint8_t>(u);
					}
				}
			}
		}

		if (group.usesFramebufferFetch && __builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
			fprintf(stderr, "FBFETCH_GROUP first=%u last=%u span=%u slots=%u tileBytes=%u roD=%u roS=%u dsIn=%u\n",
					group.firstSubpass, group.lastSubpass,
					group.lastSubpass - group.firstSubpass + 1u,
					group.unifiedColorSlotCount, groupTileBytes,
					group.isDepthReadOnlyAcrossGroup ? 1u : 0u,
					group.isStencilReadOnlyAcrossGroup ? 1u : 0u,
					group.hasDepthOrStencilInputAttachment ? 1u : 0u);
			fflush(stderr);
		}

		firstSp = group.lastSubpass + 1u;
	}

	if (_subpasses.size() > 1u && __builtin_expect(mvkFBFetchTestObsFBFetch(), 0)) {
		fprintf(stderr, "FBFETCH_RP_INFO subpasses=%zu attachments=%zu deps=%zu groups=%zu\n",
				_subpasses.size(), _attachments.size(), _subpassDependencies.size(), _fusedSubpassGroups.size());
		for (size_t aIdx = 0; aIdx < _attachments.size(); ++aIdx) {
			const auto& a = _attachments[aIdx]._info;
			fprintf(stderr, "  FBFETCH_RP_ATT[%zu] fmt=%d samples=%u load=%d store=%d sLoad=%d sStore=%d initL=%d finL=%d\n",
					aIdx, int(a.format), uint32_t(a.samples), int(a.loadOp), int(a.storeOp),
					int(a.stencilLoadOp), int(a.stencilStoreOp), int(a.initialLayout), int(a.finalLayout));
		}
		for (size_t spIdx = 0; spIdx < _subpasses.size(); ++spIdx) {
			const auto& sp = _subpasses[spIdx];
			fprintf(stderr, "  FBFETCH_RP_SP[%zu] colors=%zu inputs=%zu preserves=%zu depth=%u(L=%d) stencil=%u(L=%d)\n",
					spIdx, sp._colorAttachments.size(), sp._inputAttachments.size(), sp._preserveAttachments.size(),
					sp._depthAttachment.attachment, int(sp._depthAttachment.layout),
					sp._stencilAttachment.attachment, int(sp._stencilAttachment.layout));
			for (size_t cIdx = 0; cIdx < sp._colorAttachments.size(); ++cIdx) {
				fprintf(stderr, "    color[%zu]=%u(L=%d)\n", cIdx, sp._colorAttachments[cIdx].attachment, int(sp._colorAttachments[cIdx].layout));
			}
			for (size_t iIdx = 0; iIdx < sp._inputAttachments.size(); ++iIdx) {
				fprintf(stderr, "    input[%zu]=%u(L=%d aspect=0x%x)\n", iIdx, sp._inputAttachments[iIdx].attachment,
						int(sp._inputAttachments[iIdx].layout), uint32_t(sp._inputAttachments[iIdx].aspectMask));
			}
		}
		for (size_t dIdx = 0; dIdx < _subpassDependencies.size(); ++dIdx) {
			const auto& dep = _subpassDependencies[dIdx];
			fprintf(stderr, "  FBFETCH_RP_DEP[%zu] src=%u dst=%u srcStage=0x%llx dstStage=0x%llx srcAccess=0x%llx dstAccess=0x%llx flags=0x%x\n",
					dIdx, dep.srcSubpass, dep.dstSubpass,
					(unsigned long long)dep.srcStageMask, (unsigned long long)dep.dstStageMask,
					(unsigned long long)dep.srcAccessMask, (unsigned long long)dep.dstAccessMask,
					uint32_t(dep.dependencyFlags));
		}
		fflush(stderr);
	}
}


#pragma mark -
#pragma mark MVKRenderingAttachmentIterator

void MVKRenderingAttachmentIterator::iterate(MVKRenderingAttachmentInfoOperation attOperation) {
	for (uint32_t caIdx = 0; caIdx < _renderingInfo.colorAttachmentCount; caIdx++) {
		handleAttachment(&_renderingInfo.pColorAttachments[caIdx], VK_IMAGE_ASPECT_COLOR_BIT, attOperation);
	}
	handleAttachment(_renderingInfo.pDepthAttachment, VK_IMAGE_ASPECT_DEPTH_BIT, attOperation);
	handleAttachment(_renderingInfo.pStencilAttachment, VK_IMAGE_ASPECT_STENCIL_BIT, attOperation);
}

void MVKRenderingAttachmentIterator::handleAttachment(const VkRenderingAttachmentInfo* pAttInfo,
													  VkImageAspectFlagBits aspect,
													  MVKRenderingAttachmentInfoOperation attOperation) {
	if (pAttInfo) {
		attOperation(pAttInfo, aspect, (MVKImageView*)pAttInfo->imageView, false);
		attOperation(pAttInfo, aspect, (MVKImageView*)pAttInfo->resolveImageView, true);
	}
}

MVKRenderingAttachmentIterator::MVKRenderingAttachmentIterator(const VkRenderingInfo* pRenderingInfo) {
	_renderingInfo = *pRenderingInfo;
}


#pragma mark -
#pragma mark Support functions

bool mvkIsColorAttachmentUsed(const VkPipelineRenderingCreateInfo* pRendInfo, uint32_t colorAttIdx) {
	return pRendInfo && pRendInfo->pColorAttachmentFormats[colorAttIdx];
}

bool mvkHasColorAttachments(const VkPipelineRenderingCreateInfo* pRendInfo) {
	if (pRendInfo) {
		for (uint32_t caIdx = 0; caIdx < pRendInfo->colorAttachmentCount; caIdx++) {
			if (mvkIsColorAttachmentUsed(pRendInfo, caIdx)) { return true; }
		}
	}
	return false;
}

uint32_t mvkGetNextViewMaskGroup(uint32_t viewMask, uint32_t* startView, uint32_t* viewCount, uint32_t *groupMask) {
	// First, find the first set bit. This is the start of the next clump of views to be rendered.
	// n.b. ffs(3) returns a 1-based index. This actually bit me during development of this feature.
	int pos = ffs(viewMask) - 1;
	int end = pos;
	if (groupMask) { *groupMask = 0; }
	// Now we'll step through the bits one at a time until we find a bit that isn't set.
	// This is one past the end of the next clump. Clear the bits as we go, so we can use
	// ffs(3) again on the next clump.
	// TODO: Find a way to make this faster.
	while (viewMask & (1 << end)) {
		if (groupMask) { *groupMask |= viewMask & (1 << end); }
		viewMask &= ~(1 << (end++));
	}
	if (startView) { *startView = pos; }
	if (viewCount) { *viewCount = end - pos; }
	return viewMask;
}
