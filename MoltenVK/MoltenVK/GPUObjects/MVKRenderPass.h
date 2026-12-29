/*
 * MVKRenderPass.h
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
#include "MVKSmallVector.h"

#import <Metal/Metal.h>

class MVKRenderPass;
class MVKFramebuffer;
class MVKCommandEncoder;


// Parameters to define the sizing of inline collections
const static uint32_t kMVKDefaultAttachmentCount = 8;

/** Collection of attachment clears . */
typedef MVKSmallVector<VkClearAttachment, kMVKDefaultAttachmentCount> MVKClearAttachments;

/**
 * Describes a contiguous range of Vulkan subpasses [firstSubpass..lastSubpass] that share
 * a single unified Metal render pass descriptor and tile attachment layout.
 * Non-fused subpasses are represented as 1:1 singleton groups [s..s] with usesFramebufferFetch = false.
 */
struct MVKFusedSubpassGroup {
	uint32_t firstSubpass = 0;
	uint32_t lastSubpass = 0;
	uint32_t unifiedColorSlotCount = 0;
	uint32_t unifiedColorRPAtts[kMVKMaxColorAttachmentCount] = {
		VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED,
		VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED, VK_ATTACHMENT_UNUSED
	};
	uint32_t depthRPAtt = VK_ATTACHMENT_UNUSED;
	uint32_t stencilRPAtt = VK_ATTACHMENT_UNUSED;
	VkSampleCountFlagBits sampleCount = VK_SAMPLE_COUNT_1_BIT;
	bool usesFramebufferFetch = false;
	bool isDepthReadOnlyAcrossGroup = false;
	bool isStencilReadOnlyAcrossGroup = false;
	bool hasDepthOrStencilInputAttachment = false;
};

#pragma mark -
#pragma mark MVKRenderSubpass

/** Represents a Vulkan render subpass. */
class MVKRenderSubpass : public MVKBaseObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

	/** Returns the parent render pass of this subpass. */
	MVKRenderPass* getRenderPass() { return _renderPass; }

	/** Returns the index of this subpass in its parent render pass. */
	uint32_t getSubpassIndex() { return _subpassIndex; }

	/** Returns whether this subpass has any color attachments. */
	bool hasColorAttachments();

	/** Returns the number of color attachments, which may be zero for depth-only rendering. */
	uint32_t getColorAttachmentCount() { return uint32_t(_colorAttachments.size()); }

	/** Returns the number of input attachments declared by this subpass. */
	uint32_t getInputAttachmentCount() const { return uint32_t(_inputAttachments.size()); }

	/** Returns the input attachment reference at inputAttIdx. */
	const VkAttachmentReference2& getInputAttachment(uint32_t inputAttIdx) const { return _inputAttachments[inputAttIdx]; }

	/** Returns whether legacy dithering is enabled on this subpass. */
	bool isDitheringEnabled() const { return _isDitheringEnabled; }

	/** Returns the fused subpass group owning this subpass (1:1 singleton [s..s] when unfused). */
	const MVKFusedSubpassGroup& getFusedSubpassGroup() const;

	/** Returns whether this subpass belongs to a framebuffer-fetch fused group. */
	bool isFusedSubpass() const { return getFusedSubpassGroup().usesFramebufferFetch; }

	/** Returns whether the unified group layout should be used for Metal descriptor/store/clear routing. */
	bool usesUnifiedGroupLayout(bool useUnfusedSubpass = false) const {
		return !useUnfusedSubpass && (getFusedSubpassGroup().usesFramebufferFetch || _colorAttachments.size() <= kMVKMaxColorAttachmentCount);
	}

	/** Returns the unified color slot count of this subpass's group. */
	uint32_t getUnifiedColorSlotCount() const { return getFusedSubpassGroup().unifiedColorSlotCount; }

	/** Returns the render-pass attachment index bound at the given unified color slot (or VK_ATTACHMENT_UNUSED). */
	uint32_t getUnifiedColorAttachmentIndex(uint32_t unifiedSlot) const {
		const MVKFusedSubpassGroup& grp = getFusedSubpassGroup();
		return unifiedSlot < grp.unifiedColorSlotCount ? grp.unifiedColorRPAtts[unifiedSlot] : VK_ATTACHMENT_UNUSED;
	}

	/** Returns the Vulkan format of the attachment bound at the given unified color slot. */
	VkFormat getUnifiedColorAttachmentFormat(uint32_t unifiedSlot) const;

	/** Returns the unified Metal color slot for subpass color attachment caIdx (or 0xFF if unused/unmapped). */
	uint8_t getUnifiedColorSlotForColorAttachment(uint32_t colorAttIdx) const {
		return colorAttIdx < _colorAttToUnifiedSlot.size() ? _colorAttToUnifiedSlot[colorAttIdx] : 0xFFu;
	}

	/** Returns the unified Metal color slot for subpass input attachment inputAttIdx (or 0xFF if not FB-fetched). */
	uint8_t getUnifiedColorSlotForInputAttachment(uint32_t inputAttIdx) const {
		return inputAttIdx < _inputAttToUnifiedSlot.size() ? _inputAttToUnifiedSlot[inputAttIdx] : 0xFFu;
	}

	/** Returns whether subpass input attachment inputAttIdx is read via framebuffer fetch [[color(N)]]. */
	bool isInputAttachmentFramebufferFetched(uint32_t inputAttIdx) const {
		return getUnifiedColorSlotForInputAttachment(inputAttIdx) < kMVKMaxColorAttachmentCount;
	}

	/** Returns whether the attachment at unified color slot u is read via framebuffer fetch by any subpass in this group. */
	bool isColorAttachmentFramebufferFetchedInGroup(uint32_t unifiedSlot) const;

	/** Returns the unified depth attachment render-pass index for this subpass's group. */
	uint32_t getGroupDepthAttachmentIndex() const { return getFusedSubpassGroup().depthRPAtt; }

	/** Returns the unified stencil attachment render-pass index for this subpass's group. */
	uint32_t getGroupStencilAttachmentIndex() const { return getFusedSubpassGroup().stencilRPAtt; }

	/** Returns the Vulkan format of the unified depth attachment for this subpass's group. */
	VkFormat getGroupDepthFormat() const;

	/** Returns the Vulkan format of the unified stencil attachment for this subpass's group. */
	VkFormat getGroupStencilFormat() const;

	/** Render-pass attachment index of the color attachment at colorAttIdx (VK_ATTACHMENT_UNUSED if none). Long-CB attribution journal. */
	uint32_t getColorAttachmentIndex(uint32_t colorAttIdx) { return colorAttIdx < _colorAttachments.size() ? _colorAttachments[colorAttIdx].attachment : VK_ATTACHMENT_UNUSED; }

	/** Render-pass attachment index of the depth attachment (VK_ATTACHMENT_UNUSED if none). */
	uint32_t getDepthAttachmentIndex() { return _depthAttachment.attachment; }

	/** Render-pass attachment index of the stencil attachment (VK_ATTACHMENT_UNUSED if none). */
	uint32_t getStencilAttachmentIndex() { return _stencilAttachment.attachment; }

	/** Returns the clear-attachments color index for the color attachment. */
	uint32_t getClearColorAttachmentIndex(uint32_t colorAttIdx);

	/** Returns the format of the color attachment at the specified index. */
	VkFormat getColorAttachmentFormat(uint32_t colorAttIdx);

	/** Returns whether or not the color attachment at the specified index is being used. */
	bool isColorAttachmentUsed(uint32_t colorAttIdx);

	/** Returns whether or not the color attachment is used as both a color attachment and an input attachment. */
	bool isColorAttachmentAlsoInputAttachment(uint32_t colorAttIdx);

	/** Returns whether or not the depth attachment is being used. */
	bool isDepthAttachmentUsed() const { return _depthAttachment.attachment != VK_ATTACHMENT_UNUSED; }

	/** Returns whether or not the stencil attachment is being used. */
	bool isStencilAttachmentUsed() const { return _stencilAttachment.attachment != VK_ATTACHMENT_UNUSED; }

	/** Return the depth attachment format. */
	VkFormat getDepthFormat();

	/** Return the stencil attachment format. */
	VkFormat getStencilFormat();

	/** Returns the Vulkan sample count of the attachments used in this subpass. */
	VkSampleCountFlagBits getSampleCount();

	/** Returns the default sample count for when there are no attachments used in this subpass. */
	VkSampleCountFlagBits getDefaultSampleCount() { return _defaultSampleCount; }

	/** Sets the default sample count for when there are no attachments used in this subpass. */
	void setDefaultSampleCount(VkSampleCountFlagBits count) { _defaultSampleCount = count; }

	/** Returns whether or not this is a multiview subpass. */
	bool isMultiview() const { return _pipelineRenderingCreateInfo.viewMask != 0; }

	/** Returns whether or not the depth stencil is being used as input attachment */
	bool isInputAttachmentDepthStencilAttachment() const { return _isInputAttachmentDepthStencilAttachment; }

	/** Returns whether any color, depth, or stencil attachment also appears as an input attachment. */
	bool hasAnyInputAttachmentOverlap();

	/** Returns whether any resolve attachment in this subpass requires compute fallback. */
	bool hasUnresolvableAttachments(MVKCommandEncoder* cmdEncoder, MVKArrayRef<MVKImageView*const> attachments);

	/** Returns whether this subpass is rendering dynamically.  */
	bool isDynamicRendering() { return _isDynamicRendering; }

	/** Returns the multiview view mask. */
	uint32_t getViewMask() const { return _pipelineRenderingCreateInfo.viewMask; }

	/** Returns the number of Metal render passes needed to render all views. */
	uint32_t getMultiviewMetalPassCount() const;

	/** Returns the first view to be rendered in the given multiview pass. */
	uint32_t getFirstViewIndexInMetalPass(uint32_t passIdx) const;

	/** Returns the number of views to be rendered in the given multiview pass. */
	uint32_t getViewCountInMetalPass(uint32_t passIdx) const;

	/** Returns the number of views to be rendered in all multiview passes up to the given one. */
	uint32_t getViewCountUpToMetalPass(uint32_t passIdx) const;

	/** Returns pipeline rendering create info that describes this subpass. */
	const VkPipelineRenderingCreateInfo* getPipelineRenderingCreateInfo() { return &_pipelineRenderingCreateInfo; }

	/** 
	 * Populates the specified Metal MTLRenderPassDescriptor with content from this
	 * instance, the specified framebuffer, and the specified array of clear values
	 * for the specified multiview pass.
	 */
	void populateMTLRenderPassDescriptor(MTLRenderPassDescriptor* mtlRPDesc,
										 uint32_t passIdx,
										 MVKFramebuffer* framebuffer,
										 MVKArrayRef<MVKImageView*const> attachments,
										 MVKArrayRef<const VkClearValue> clearValues,
										 bool isRenderingEntireAttachment,
                                         bool loadOverride = false,
										 bool useUnfusedSubpass = false);

	/**
	 * Populates the specified vector with the attachments that need to be cleared
	 * when the render area is smaller than the full framebuffer size.
	 */
	void populateClearAttachments(MVKClearAttachments& clearAtts,
								  MVKArrayRef<const VkClearValue> clearValues,
								  bool useUnfusedSubpass = false);

	/**
	 * Populates the specified vector with VkClearRects for clearing views of a specified multiview
	 * attachment on first use, when the render area is smaller than the full framebuffer size
	 * and/or not all views used in this subpass need to be cleared.
	 */
	void populateMultiviewClearRects(MVKSmallVector<VkClearRect, 1>& clearRects,
									 MVKCommandEncoder* cmdEncoder,
									 uint32_t caIdx, VkImageAspectFlags aspectMask);

	/** If a render encoder is active, sets the store actions for all attachments to it. */
	void encodeStoreActions(MVKCommandEncoder* cmdEncoder,
							bool isRenderingEntireAttachment,
							MVKArrayRef<MVKImageView*const> attachments,
							bool storeOverride = false,
							bool useUnfusedSubpass = false);

	/** Resolves any resolve attachments that cannot be handled by native Metal subpass resolve behavior. */
	void resolveUnresolvableAttachments(MVKCommandEncoder* cmdEncoder, MVKArrayRef<MVKImageView*const> attachments);

	/**
	 * Returns whether the color attachment locations are different than the current attachment locations.
	 * Since updateColorAttachmentLocations() can require a new Metal renderpass to be effective, this can
	 * be called to determine whether that is necessary.
	 */
	bool isChangingColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
											const MVKArrayRef<MVKImageView*> attachments);

	/** Change the color attachment locations. */
	void updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
										const MVKArrayRef<MVKImageView*> attachments);

	/** Records the active Vulkan dynamic color attachment locations without mutating Metal slots. */
	void recordDynamicColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs);

	/** Returns whether explicit dynamic color attachment locations were recorded for this pass. */
	bool hasSavedDynamicColorAttachmentLocations() const { return _hasSavedDynamicColorAttLocs; }

	/** Switches dynamic rendering color attachment slots between attIdx order (true) and saved Vulkan locations (false). */
	void applyDynamicColorAttachmentSlotMode(bool attIdxMode, const MVKArrayRef<MVKImageView*> attachments);

	/** Returns whether dynamic rendering D/S input attachment indices are changing (ignoring color input indices). */
	bool isChangingDynamicDSInputIndices(const uint32_t* pDepthInputAttachmentIndex,
										 const uint32_t* pStencilInputAttachmentIndex) const;

	/** Returns whether this dynamic rendering subpass is eligible for in-encoder attIdx-ordered local read. */
	bool canUseDynamicLocalReadAttIdxMode() const { return _canUseDynamicLocalReadAttIdxMode; }

	/** Returns whether any active color attachment of this subpass is also referenced as a color input attachment. */
	bool hasSameSubpassColorInputOverlap() const;

	/**
	 * Returns whether all active depth/stencil attachments of this subpass are strictly read-only (with unused
	 * D/S resolve targets) and all active color/resolve attachments use strict color-attachment-only layouts
	 * (forbidding texture2d SHADER_READ feedback loops). When requireFBFetchForColorSelfInput is true on a
	 * classic render pass, also requires inFBFetchEncoder if any color attachment is read as a color input.
	 */
	bool hasOnlyStrictColorAndReadOnlyDSLayouts(bool requireFBFetchForColorSelfInput, bool inFBFetchEncoder) const;

	/**
	 * Returns whether the input attachment indexes are different than the current attachment indexes.
	 * Since updateAttachmentInputIndices() can require a new Metal renderpass to be effective, this can
	 * be called to determine whether that is necessary.
	 */
	bool isChangingAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
										  const uint32_t* pDepthInputAttachmentIndex,
										  const uint32_t* pStencilInputAttachmentIndex);

	/** Returns the attachment image layout declared for the depth or stencil attachment of this subpass. */
	VkImageLayout getDepthStencilLayout(bool isStencil) const {
		const VkAttachmentReference2& ref = isStencil ? _stencilAttachment : _depthAttachment;
		return (ref.attachment != VK_ATTACHMENT_UNUSED) ? ref.layout : VK_IMAGE_LAYOUT_UNDEFINED;
	}

	/** Change the input attachment locations. */
	void updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
									  const uint32_t* pDepthInputAttachmentIndex,
									  const uint32_t* pStencilInputAttachmentIndex);

	MVKRenderSubpass(MVKRenderPass* renderPass, const VkSubpassDescription* pCreateInfo,
					 const VkRenderPassInputAttachmentAspectCreateInfo* pInputAspects,
					 uint32_t viewMask);

	MVKRenderSubpass(MVKRenderPass* renderPass, const VkSubpassDescription2* pCreateInfo);

	MVKRenderSubpass(MVKRenderPass* renderPass, const VkRenderingInfo* pRenderingInfo);

protected:
	friend class MVKRenderPass;
	friend class MVKAttachmentDescription;
	friend class MVKCommandEncoder;

	uint32_t getViewMaskGroupForMetalPass(uint32_t passIdx);
	MVKMTLFmtCaps getRequiredFormatCapabilitiesForAttachmentAt(uint32_t rpAttIdx);
	bool canUseShaderDSResolve(MVKImageView* msaaView, MVKImageView* rslvView, bool isStencil,
							   const MVKCommandEncoder* cmdEncoder = nullptr) const;
	bool isShaderDSResolveRequired(MVKImageView* msaaView, MVKImageView* rslvView, bool isStencil,
								   uint32_t passIdx, uint32_t fbLayerCount,
								   const MVKCommandEncoder* cmdEncoder = nullptr) const;
	bool needsShaderDepthResolve(bool isRenderingEntireAttachment, MVKArrayRef<MVKImageView*const> attachments,
								 uint32_t passIdx, uint32_t fbLayerCount, bool forceIfCandidate = false,
								 const MVKCommandEncoder* cmdEncoder = nullptr);
	bool needsShaderStencilResolve(bool isRenderingEntireAttachment, MVKArrayRef<MVKImageView*const> attachments,
								   uint32_t passIdx, uint32_t fbLayerCount, bool forceIfCandidate = false,
								   const MVKCommandEncoder* cmdEncoder = nullptr);
	void populatePipelineRenderingCreateInfo();
	void updateColorAttachmentLocations(const MVKArrayRef<uint32_t> colorAttLocs,
										const MVKArrayRef<MVKImageView*> attachments,
										MVKArrayRef<VkAttachmentReference2> colorAtts,
										MVKArrayRef<VkAttachmentReference2> resolveAtts);
	void updateAttachmentInputIndices(const MVKArrayRef<uint32_t> colorAttIdxs,
									  const uint32_t* pDepthInputAttachmentIndex,
									  const uint32_t* pStencilInputAttachmentIndex,
									  MVKArrayRef<VkAttachmentReference2> inputAtts);

	MVKRenderPass* _renderPass;
	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> _inputAttachments;
	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> _colorAttachments;
	MVKSmallVector<VkAttachmentReference2, kMVKDefaultAttachmentCount> _resolveAttachments;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _preserveAttachments;
	MVKSmallVector<VkFormat, kMVKDefaultAttachmentCount> _colorAttachmentFormats;
	MVKSmallVector<uint8_t, kMVKDefaultAttachmentCount> _colorAttToUnifiedSlot;
	MVKSmallVector<uint8_t, kMVKDefaultAttachmentCount> _inputAttToUnifiedSlot;
	MVKSmallVector<uint32_t, kMVKDefaultAttachmentCount> _savedDynamicColorAttLocs;
	VkPipelineRenderingCreateInfo _pipelineRenderingCreateInfo;
	VkAttachmentReference2 _depthAttachment;
	VkAttachmentReference2 _stencilAttachment;
	VkAttachmentReference2 _depthResolveAttachment;
	VkAttachmentReference2 _stencilResolveAttachment;
	VkResolveModeFlagBits _depthResolveMode = VK_RESOLVE_MODE_NONE;
	VkResolveModeFlagBits _stencilResolveMode = VK_RESOLVE_MODE_NONE;
	VkSampleCountFlagBits _defaultSampleCount = VK_SAMPLE_COUNT_1_BIT;
	uint32_t _subpassIndex;
	uint32_t _fusedGroupIndex = 0;
	uint32_t _dynamicOrigColorAttCount = 0;
	uint32_t _dynamicDepthInputIdx = VK_ATTACHMENT_UNUSED;
	uint32_t _dynamicStencilInputIdx = VK_ATTACHMENT_UNUSED;
	bool computeCanUseDynamicLocalReadAttIdxMode() const;
	bool _isDitheringEnabled = false;
	bool _isInputAttachmentDepthStencilAttachment = false;
	bool _isDynamicRendering = false;
	bool _hasSavedDynamicColorAttLocs = false;
	bool _hasDynamicDepthInput = false;
	bool _hasDynamicStencilInput = false;
	bool _canUseDynamicLocalReadAttIdxMode = false;
	bool _dynamicHasOnlyStrictColorLayouts = true;
};


#pragma mark -
#pragma mark MVKAttachmentDescription

/** Represents an attachment within a Vulkan render pass. */
class MVKAttachmentDescription : public MVKBaseObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

    /** Returns the Vulkan format of this attachment. */
    VkFormat getFormat();

	/** Returns the Vulkan sample count of this attachment. */
	VkSampleCountFlagBits getSampleCount();

    /**
     * Populates the specified Metal color attachment description with the load and store actions for
     * the specified render subpass, and returns whether the load action will clear the attachment.
     */
    bool populateMTLRenderPassAttachmentDescriptor(MTLRenderPassAttachmentDescriptor* mtlAttDesc,
                                                   MVKRenderSubpass* subpass,
												   MVKImageView* attachment,
                                                   bool isRenderingEntireAttachment,
												   bool hasResolveAttachment,
												   bool canResolveFormat,
                                                   bool isStencil,
                                                   bool loadOverride,
												   bool useUnifiedGroup = false);

	bool requiresPersistentAttachmentBacking(MVKRenderSubpass* subpass,
											 MVKImageView* attachment,
											 bool isRenderingEntireAttachment,
											 bool loadOverride,
											 bool useUnifiedGroup = false);

	/** If a render encoder is active, sets the store action for this attachment to it. */
	void encodeStoreAction(MVKCommandEncoder* cmdEncoder,
						   MVKRenderSubpass* subpass,
						   MVKImageView* attachment,
						   bool isRenderingEntireAttachment,
						   bool hasResolveAttachment,
						   bool canResolveFormat,
						   uint32_t caIdx,
						   uint32_t boundAttMaskBit,
					   	   bool isStencil,
						   bool storeOverride = false,
						   bool useUnifiedGroup = false);

	/** Populates the specified vector with VkClearRects for clearing views of a multiview attachment on first use. */
	void populateMultiviewClearRects(MVKSmallVector<VkClearRect, 1>& clearRects, MVKCommandEncoder* cmdEncoder);

    /** Returns whether this attachment should be cleared in the subpass. */
    bool shouldClearAttachment(MVKRenderSubpass* subpass, bool isStencil, bool useUnifiedGroup = false);

	MVKAttachmentDescription(MVKRenderPass* renderPass,
							const VkAttachmentDescription* pCreateInfo);

	MVKAttachmentDescription(MVKRenderPass* renderPass,
							const VkAttachmentDescription2* pCreateInfo);

	MVKAttachmentDescription(MVKRenderPass* renderPass,
							const VkRenderingAttachmentInfo* pAttInfo,
							bool isResolveAttachment);

protected:
	friend class MVKRenderPass;
	friend class MVKRenderSubpass;

	bool isFirstUseOfAttachment(MVKRenderSubpass* subpass, bool useUnifiedGroup = false);
	bool isLastUseOfAttachment(MVKRenderSubpass* subpass, bool useUnifiedGroup = false);
	MTLStoreAction getMTLStoreAction(MVKRenderSubpass* subpass,
									 bool isRenderingEntireAttachment,
									 bool isMemorylessAttachment,
									 bool hasResolveAttachment,
									 bool canResolveFormat,
									 bool isStencil,
									 bool storeOverride = false,
									 const MVKCommandEncoder* cmdEncoder = nullptr,
									 MVKImageView* attachment = nullptr,
									 bool useUnifiedGroup = false);
	void linkToSubpasses();

	VkAttachmentDescription2 _info;
	MVKRenderPass* _renderPass;
	uint32_t _attachmentIndex;
	uint32_t _firstUseSubpassIdx;
	uint32_t _lastUseSubpassIdx;
	MVKSmallVector<uint32_t> _firstUseViewMasks;
	MVKSmallVector<uint32_t> _lastUseViewMasks;
};


#pragma mark -
#pragma mark MVKRenderPass

/** Collects together VkSubpassDependency and VkMemoryBarrier2. */
typedef struct MVKSubpassDependency {
	uint32_t              srcSubpass;
	uint32_t              dstSubpass;
	VkPipelineStageFlags2 srcStageMask;
	VkPipelineStageFlags2 dstStageMask;
	VkAccessFlags2        srcAccessMask;
	VkAccessFlags2        dstAccessMask;
	VkDependencyFlags     dependencyFlags;
	int32_t               viewOffset;

	MVKSubpassDependency(const VkSubpassDependency& spDep, int32_t viewOffset);
	MVKSubpassDependency(const VkSubpassDependency2& spDep, const VkMemoryBarrier2* pMemBar);

} MVKSubpassDependency;

/** Represents a Vulkan render pass. */
class MVKRenderPass : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_RENDER_PASS; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_RENDER_PASS_EXT; }

    /** Returns the granularity of the render area of this instance.  */
    VkExtent2D getRenderAreaGranularity();

	/** Returns the number of subpasses. */
	size_t getSubpassCount() { return _subpasses.size(); }

	/** Returns the subpass at the specified index. */
	MVKRenderSubpass* getSubpass(uint32_t subpassIndex) { return &_subpasses[subpassIndex]; }

	/** Returns the fused subpass group at the specified index. */
	const MVKFusedSubpassGroup& getFusedSubpassGroup(uint32_t groupIndex) const { return _fusedSubpassGroups[groupIndex]; }

	/** Returns whether two subpasses belong to the same framebuffer-fetch fused group. */
	bool isSubpassInSameFusedGroup(uint32_t spA, uint32_t spB) const {
		if (spA >= _subpasses.size() || spB >= _subpasses.size()) { return false; }
		uint32_t gA = _subpasses[spA]._fusedGroupIndex;
		return gA == _subpasses[spB]._fusedGroupIndex &&
		       gA < _fusedSubpassGroups.size() &&
		       _fusedSubpassGroups[gA].usesFramebufferFetch;
	}

	/** Returns whether or not this render pass is a multiview render pass. */
	bool isMultiview() const;

	/** Encodes barriers for subpass dependencies with the specified destination subpass. */
	void encodeSubpassDependencyBarriers(MVKCommandEncoder* cmdEncoder, uint32_t dstSubpass);

	/** Returns whether entering dstSubpass inside a fused group requires a sparse-alias CB split. */
	bool needsSparseAliasSplitForSubpass(MVKCommandEncoder* cmdEncoder, uint32_t dstSubpass) const;

	/** Returns whether any internal transition inside group may hit a sparse-alias CB split. */
	bool hasInternalSparseAliasRiskForGroup(MVKCommandEncoder* cmdEncoder, const MVKFusedSubpassGroup& group) const;

	/** Returns whether any subpass dependency (including subpass self-dependencies) with non-host device barrier stages targets dstSubpass. */
	bool hasSubpassDependenciesFor(uint32_t dstSubpass) const;

	/** Returns whether subpassIndex has any self-dependency (srcSubpass == dstSubpass). */
	bool hasSelfDependency(uint32_t subpassIndex) const;

	/** Returns the dynamic rendering flags. */
	VkRenderingFlags getRenderingFlags() { return _renderingFlags; }

	/** Sets the dynamic rendering flags. */
	void setRenderingFlags(VkRenderingFlags renderingFlags) { _renderingFlags = renderingFlags; }

	MVKRenderPass(MVKDevice* device, const VkRenderPassCreateInfo* pCreateInfo);

	MVKRenderPass(MVKDevice* device, const VkRenderPassCreateInfo2* pCreateInfo);

	MVKRenderPass(MVKDevice* device, const VkRenderingInfo* pRenderingInfo);

protected:
	friend class MVKRenderSubpass;
	friend class MVKAttachmentDescription;
	friend class MVKCommandEncoder;

	void propagateDebugName() override {}
	void linkAttachments();
	void initSingletonFusedSubpassGroups();
	void planFusedSubpassGroups();

	MVKSmallVector<MVKAttachmentDescription> _attachments;
	MVKSmallVector<MVKRenderSubpass> _subpasses;
	MVKSmallVector<MVKSubpassDependency> _subpassDependencies;
	MVKSmallVector<MVKFusedSubpassGroup, 4> _fusedSubpassGroups;
	VkRenderingFlags _renderingFlags = 0;

};


#pragma mark -
#pragma mark MVKRenderingAttachmentIterator

typedef std::function<void(const VkRenderingAttachmentInfo* pAttInfo,
						   VkImageAspectFlagBits aspect,
						   MVKImageView* imgView,
						   bool isResolveAttachment)> MVKRenderingAttachmentInfoOperation;

/**
 * Iterates the attachments in a VkRenderingInfo, and processes an operation
 * on each attachment, once for the imageView, and once for the resolveImageView.
 *
 * Attachments are sequentially processed in this order:
 *     [color, color-resolve], ...,
 *     depth, depth-resolve,
 *     stencil, stencil-resolve
 */
class MVKRenderingAttachmentIterator : public MVKBaseObject {

public:

	MVKVulkanAPIObject* getVulkanAPIObject() override { return nullptr; }

	/** Iterates the attachments with the specified lambda function. */
	void iterate(MVKRenderingAttachmentInfoOperation attOperation);

	MVKRenderingAttachmentIterator(const VkRenderingInfo* pRenderingInfo);

protected:
	void handleAttachment(const VkRenderingAttachmentInfo* pAttInfo,
						  VkImageAspectFlagBits aspect,
						  MVKRenderingAttachmentInfoOperation attOperation);

	VkRenderingInfo _renderingInfo;
};


#pragma mark -
#pragma mark Support functions

/** Returns whether the view mask uses multiview. */
static constexpr bool mvkIsMultiview(uint32_t viewMask) { return viewMask != 0; }

/** Returns whether the specified Vulkan image layout is read-only for the given depth/stencil aspect. */
static inline bool mvkIsReadOnlyAttachmentLayout(VkImageLayout layout, bool isStencil) {
	switch (layout) {
		case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
			return true;
		case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
		case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
			return !isStencil;
		case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
		case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
			return isStencil;
		default:
			return false;
	}
}

/**
 * Shared Vulkan §7.1 / §13.1.1 masks for elidable BY_REGION read-only D/S pure-RAR barriers
 * (single source of truth shared between MVKRenderPass Rule 10b and MVKCmdPipelineBarrier).
 */
static constexpr VkPipelineStageFlags2 kMVKRODSPureRARSrcStages =
	VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
	VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
static constexpr VkPipelineStageFlags2 kMVKRODSPureRARDstStages =
	VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
static constexpr VkAccessFlags2 kMVKRODSPureRARSrcAccesses =
	VK_ACCESS_2_SHADER_READ_BIT |
	VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
	VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
	VK_ACCESS_2_UNIFORM_READ_BIT |
	VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
	VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
static constexpr VkAccessFlags2 kMVKRODSPureRARDstAccesses =
	VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
	VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

/**
 * Returns whether the layout strictly permits color attachment writes only (forbidding texture2d
 * SHADER_READ feedback loops: rejects GENERAL, ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
 * RENDERING_LOCAL_READ, SHARED_PRESENT_KHR).
 */
static inline bool mvkIsStrictColorAttachmentOnlyLayout(VkImageLayout layout) {
	return layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
		   layout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
}

/** Returns whether the attachment is being used. */
bool mvkIsColorAttachmentUsed(const VkPipelineRenderingCreateInfo* pRendInfo, uint32_t colorAttIdx);

/** Returns whether any attachment is being used. */
bool mvkHasColorAttachments(const VkPipelineRenderingCreateInfo* pRendInfo);

/**
 * Extracts the first view, number of views, and the portion of the mask
 * to be rendered from the lowest clump of set bits in a view mask.
 */
uint32_t mvkGetNextViewMaskGroup(uint32_t viewMask, uint32_t* startView,
								 uint32_t* viewCount, uint32_t *groupMask = nullptr);
