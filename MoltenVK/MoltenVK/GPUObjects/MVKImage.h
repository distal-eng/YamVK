/*
 * MVKImage.h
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

#include "MVKResource.h"
#include "MVKCommandResourceFactory.h"
#include "MVKSync.h"
#include "MVKSmallVector.h"
#include <MoltenVKShaderConverter/SPIRVToMSLConverter.h>
#include <unordered_map>
#include <mutex>
#include <atomic>

#import <IOSurface/IOSurfaceRef.h>

class MVKImage;
class MVKImageView;
class MVKSwapchain;
class MVKQueue;
class MVKCommandEncoder;
class MVKQueueBindSparseSubmission;

/** Per-mip tile grid metadata for a Metal 4 placement-sparse image plane. */
struct MVKSparseMipLevelLayout {
	uint32_t tilesX = 0;
	uint32_t tilesY = 0;
	uint32_t tilesZ = 0;
	uint32_t sliceTileOffset = 0;
};

/** Canonical tile layout mapping Vulkan sparse image offsets <-> Metal 4 placement-sparse regions. */
struct MVKSparseTextureLayout {
	VkExtent3D granularity = { 0, 0, 0 };
	uint32_t firstMipInTail = 0;
	uint32_t nonTailTilesPerSlice = 0;
	uint32_t totalNonTailTiles = 0;
	uint32_t tailTilesPerSlice = 0;
	uint64_t totalTiles = 0;
	bool hasMipTail = false;
	MVKSmallVector<MVKSparseMipLevelLayout, 16> mips;
};

/** Packed buffer subresource slice for opaque-sparse images backed by a placement-sparse MTLBuffer. */
struct MVKOpaqueSparseSlice {
	uint64_t bufOffset = 0;
	uint32_t level = 0;
	uint32_t slice = 0;
	MTLSize size = {};
	NSUInteger bytesPerRow = 0;
	NSUInteger bytesPerImg = 0;
	MTLBlitOption blitOptions = MTLBlitOptionNone;
};


#pragma mark -
#pragma mark MVKImagePlane

/** Tracks the state of an image subresource.  */
typedef struct {
    VkImageSubresource subresource;
    VkSubresourceLayout layout;
    VkImageLayout layoutState;
	/**
	 * . ONE-SHOT: true from creation iff initialLayout was VK_IMAGE_LAYOUT_PREINITIALIZED, and
	 * consumed by the FIRST vkTransitionImageLayout that names this subresource, whatever that
	 * transition's oldLayout is.
	 *
	 * ⚠ IT IS A LATCH RATHER THAN A PREDICATE, AND THE 384 CASES THAT DEMANDED IT ARE NAMED IN
	 * MVKImage::hostTransitionLayout(). PREINITIALIZED does not describe a synchronisation state;
	 * it says the CONTENT IS IN THE HOST'S MAPPING AND NOT YET IN THE TEXTURE, which is true at
	 * most once and stops being true the moment anything writes the texture. `layoutState` cannot
	 * carry this: a caller may legally transition an image INTO PREINITIALIZED (the CTS does), so
	 * a driver keying only on the layout would push a second time over content the DEVICE
	 * produced and destroy it.
	 */
	bool preinitPushPending;
} MVKImageSubresource;

class MVKImagePlane : public MVKBaseObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

	/** Returns the Metal texture underlying this image plane. */
    id<MTLTexture> getMTLTexture();

    /** Returns a Metal texture that interprets the pixels in the specified format. */
    id<MTLTexture> getMTLTexture(MTLPixelFormat mtlPixFmt);

    /** Returns the cached Metal GPU resource ID of the underlying texture. */
    MTLResourceID getMTLResourceID();

    /** Returns the cached Metal GPU address (including offset) when backed by a texel buffer, or 0. */
    uint64_t getMTLTexelBufferGPUAddress();

    struct MVKDetachedPlaneTextures {
        id<MTLTexture> baseTex = nil;
        id<MTLTexture> retiredMemorylessTex = nil;
        MVKSmallVector<id<MTLTexture>, 4> views;
    };
    void detachMTLTextureLocked(MVKDetachedPlaneTextures& out);
    void releaseDetachedMTLTextures(MVKDevice* dev, MVKDetachedPlaneTextures& out);
    void releaseMTLTexture();

    ~MVKImagePlane();

protected:
	friend class MVKImageMemoryBinding;
	friend MVKImage;
	friend class MVKImageViewPlane;
	friend class MVKQueueBindSparseSubmission;

    MTLTextureDescriptor* newMTLTextureDescriptor();
    void initSubresources(const VkImageCreateInfo* pCreateInfo);
    void initSparseLayout();
    const MVKSparseTextureLayout& getSparseLayout() const { return _sparseLayout; }
    MVKImageSubresource* getSubresource(uint32_t mipLevel, uint32_t arrayLayer);
    void updateMTLTextureContent(MVKImageSubresource& subresource, VkDeviceSize offset, VkDeviceSize size);
    void getMTLTextureContent(MVKImageSubresource& subresource, VkDeviceSize offset, VkDeviceSize size);
	bool overlaps(VkSubresourceLayout& imgLayout, VkDeviceSize offset, VkDeviceSize size);
	bool isTextureAliasedOverOwnMemory();
    void propagateDebugName();
    MVKImageMemoryBinding* getMemoryBinding() const;
	void applyImageMemoryBarrier(MVKPipelineBarrier& barrier,
								 MVKCommandEncoder* cmdEncoder,
								 MVKCommandUse cmdUse);
	// ⚠  — mappedRange IS BY VALUE, AND MUST STAY BY VALUE. This parameter used to be
	// `const MVKMappedMemoryRange&`, and the implementation captures it in an
	// addCompletedHandler: block that outlives the caller's frame. An Objective-C block copies
	// a C++ reference variable as its ADDRESS, not by copying the referent, and the caller
	// bound it to a ternary prvalue — a temporary even on the non-null branch. Measured by
	// tests on x86_64: the block read
	// 0xDEADBEEFCAFEF00D out of the reused frame.
	void pullFromDeviceOnCompletion(MVKCommandEncoder* cmdEncoder,
									MVKImageSubresource& subresource,
									MVKMappedMemoryRange mappedRange);

    MVKImagePlane(MVKImage* image, uint8_t planeIndex);

    MVKImage* _image;
    uint8_t _planeIndex;
    VkExtent2D _blockTexelSize;
    uint32_t _bytesPerBlock;
    MTLPixelFormat _mtlPixFmt;
    std::atomic<id<MTLTexture>> _mtlTexture{nil};
    id<MTLTexture> _retiredMemorylessMTLTexture = nil;
    /**
     * The format view CURRENTLY in use for each foreign pixel format.
     *
     * ⚠ Read and written ONLY under _image->_lock. It used to carry an unlocked
     * `_mtlTextureViews[fmt]` fast path, which is not a read at all:
     * std::unordered_map::operator[] INSERTS on a miss, so that line structurally mutated the
     * map — rehash included — concurrently with the locked writers. See MVKImage.mm.
     */
    std::unordered_map<NSUInteger, id<MTLTexture>> _mtlTextureViews;
    /**
     * Format views retired because the swapchain image's drawable rotated out from under
     * them. Kept (retained, live-listed) until releaseMTLTexture: an in-flight command
     * buffer may still reference a retired view, so it cannot be released mid-frame.
     *
     * ⚠ OWNERSHIP. Every view built by newTextureViewWithPixelFormat: carries exactly one +1,
     * owned by exactly ONE of _mtlTextureViews / _retiredMTLTextureViews at any moment.
     * Retiring MOVES it here; recycling MOVES it back and ERASES the entry here.
     * releaseMTLTexture() releases both containers, so a view left in both is released twice
     * against one +1. Recycling must also NOT call getLiveResources().add() again: that list is
     * refcounted and its add/remove pair straddles CREATE and DESTROY, not container moves.
     *
     * ⚠ THE RECYCLE KEY is the view's own `.parentTexture` (plus `.pixelFormat`), which is right
     * HERE only because these views are built directly over the image's texture — unlike
     * MVKImageViewPlane, whose 2D-view-of-3D and block-texel views sit on a heap ALIAS that makes
     * parentTexture structurally wrong. The key needs no separate
     * retain: a texture view holds a strong reference to its parent (measured: retainCount 1 -> 2,
     * parent outlives the creator's release), so a retired view's parentTexture cannot dangle
     * while the view itself is retained — which is until the image dies.
     */
    MVKSmallVector<id<MTLTexture>, 2> _retiredMTLTextureViews;
    MVKSmallVector<MVKImageSubresource, 1> _subresources;
    MVKSparseTextureLayout _sparseLayout;
    HeapAllocation _heapAllocation;
    std::atomic<uint64_t> _mtlResourceID{0};
    std::atomic<uint64_t> _mtlTexelBufferGPUAddress{0};
};


#pragma mark -
#pragma mark MVKImageMemoryBinding

class MVKImageMemoryBinding : public MVKResource {

public:
    
    /** Returns the Vulkan type of this object. */
    VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_UNKNOWN; }

    /** Returns the debug report object type of this object. */
    VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT; }

    /** Returns the memory requirements of this resource by populating the specified structure. */
    VkResult getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements);

    /** Returns the memory requirements of this resource by populating the specified structure. */
    VkResult getMemoryRequirements(VkMemoryRequirements2* pMemoryRequirements);

    /** Binds this resource to the specified offset within the specified memory allocation. */
    VkResult bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) override;

    /** Applies the specified global memory barrier. */
    void applyMemoryBarrier(MVKPipelineBarrier& barrier,
                            MVKCommandEncoder* cmdEncoder,
                            MVKCommandUse cmdUse) override;

    ~MVKImageMemoryBinding();

public:
	MVKImage* getImage() const { return _image; }

protected:
    friend MVKDeviceMemory;
    friend MVKImagePlane;
    friend MVKImage;

    void propagateDebugName() override;
    bool needsHostReadSync(const MVKPipelineBarrier& barrier);
    bool shouldFlushHostMemory();
    VkResult flushToDevice(VkDeviceSize offset, VkDeviceSize size);
    VkResult pullFromDevice(VkDeviceSize offset, VkDeviceSize size);
    uint8_t beginPlaneIndex() const;
    uint8_t endPlaneIndex() const;

    MVKImageMemoryBinding(MVKDevice* device, MVKImage* image, uint8_t planeIndex);

    MVKImage* _image;
    id<MTLBuffer> _mtlTexelBuffer = nil;
    NSUInteger _mtlTexelBufferOffset = 0;
    uint8_t _planeIndex;
    bool _ownsTexelBuffer = false;
};


#pragma mark -
#pragma mark MVKImage

/** Represents a Vulkan image. */
class MVKImage : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_IMAGE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_EXT; }

    /** Returns the plane index of VkImageAspectFlags. */
    static uint8_t getPlaneFromVkImageAspectFlags(VkImageAspectFlags aspectMask);

	/**
	 * Returns the Vulkan image type of this image.
	 * This may be different than the value originally specified for the image
	 * if a 1D texture is being handled via a Metal 2D texture with height of 1.
	 */
    VkImageType getImageType();

    /** Returns the Vulkan image format of this image. */
    VkFormat getVkFormat() { return _vkFormat; };

	/** Returns whether this image has a depth or stencil format. */
	bool getIsDepthStencil();

	/** Returns whether this image is compressed. */
	bool getIsCompressed();

	/** Returns whether this image has a linear memory layout. */
	bool getIsLinear() { return _isLinear; }

	/** Returns whether this image is allowed to alias another image. */
	bool getIsAliasable() { return _isAliasable; }

	/** Returns whether this image was created with sparse binding/residency flags. */
	bool isSparse() const { return _isSparse; }

	/** Returns whether this image was created with VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT. */
	bool isSparseResidency() const { return _isSparseResidency; }

	/** Returns whether this image is a live placement-sparse aliased resource. */
	bool isSparseAliased() const { return _registeredSparseAliased; }

	/** Returns whether any virtual tile of this image currently shares a 64 KiB physical tile with >= 1 other virtual tile. */
	bool isActivelySparseAliased() const {
		return (_activeSparseAliasOverlapTiles.load(std::memory_order_acquire) > 0u) ||
			   (_registeredSparseAliased && mvkSparseTestLatchAliasCount() && _device && _device->hasActiveSparsePhysicalAliases());
	}

	/** Returns whether this image uses native Metal 4 placement-sparse backing. */
	bool usePlacementSparse() const { return _isSparse && getMetalFeatures().placementSparse; }

	/** Returns whether this image uses a direct Metal 4 placement-sparse MTLTexture. */
	bool useDirectPlacementSparseTexture() const { return _isDirectPlacementSparse; }

	/** Returns whether this image uses an opaque placement-sparse MTLBuffer backing synced to its MTLTexture. */
	bool useOpaqueBufferSparse() const { return _isOpaqueBufferSparse; }

	/** Returns canonical Metal 4 placement-sparse tile layout for the specified plane. */
	const MVKSparseTextureLayout& getSparseLayout(uint8_t planeIndex = 0) const { return _planes[planeIndex]->getSparseLayout(); }

	/**
	 * Returns whether this image is a swapchain image, whose underlying Metal texture can
	 * ROTATE to a different CAMetalDrawable at every acquire. Any cached derivative of
	 * getMTLTexture() (texture views, baked attachment refs) taken from such an image must
	 * be re-validated against the current texture before reuse — a derivative of a prior
	 * drawable generation aims GPU writes at a surface that is meanwhile on screen or owned
	 * by another swapchain image (corruption-hunt profiling's frame-constant rewind fingerprint).
	 */
	bool getIsSwapchainImage() { return _isSwapchainImage; }

	/**  Returns the 3D extent of this image at the specified mipmap level. */
	VkExtent3D getExtent3D(uint8_t planeIndex = 0, uint32_t mipLevel = 0);

	/** Returns the number of mipmap levels in this image. */
	uint32_t getMipLevelCount() { return _mipLevels; }

	/**
	 * Returns the number of layers at each mipmap level. For an array image type, this is
	 * the number of elements in the array. For cube image type, this is a multiple of 6.
	 */
	uint32_t getLayerCount() { return _arrayLayers; }

    /** Returns the number of samples for each pixel of this image. */
    VkSampleCountFlagBits getSampleCount() { return _samples; }

	/**
	 * Returns the number of bytes per image row for the mip with the given width.
	 * For non-compressed formats, this is the number of bytes in a row of texels.
	 * For compressed formats, this is the number of bytes in a row of blocks, which
	 * will typically span more than one row of texels.
	 */
	VkDeviceSize getBytesPerRow(MTLPixelFormat planePixelFormat, uint32_t mipWidth);
	
	/**
	 * Returns the number of bytes per image layer (for cube, array, or 3D images) 
	 * for the mip with the given extent. This value will normally be the number
	 * of bytes per row (as returned by the getBytesPerRow() function, multiplied by
	 * the height of each 2D image.
	 */
	VkDeviceSize getBytesPerLayer(uint8_t planeIndex, VkExtent3D mipExtent);
	
    /** Returns the number of planes of this image view. */
    uint8_t getPlaneCount() { return _planes.size(); }

	/** Returns whether or not the image format requires swizzling. */
	bool needsSwizzle() { return getPixelFormats()->needsSwizzle(_vkFormat); }

	/** Populates the specified layout for the specified sub-resource. */
	VkResult getSubresourceLayout(const VkImageSubresource* pSubresource,
								  VkSubresourceLayout* pLayout);

	/** Populates the specified layout for the specified sub-resource. */
	VkResult getSubresourceLayout(const VkImageSubresource2* pSubresource,
								  VkSubresourceLayout2* pLayout);

    /** Populates the specified transfer image descriptor data structure. */
    void getTransferDescriptorData(MVKImageDescriptorData& imgData);

    MTLTextureDescriptor* newMTLTextureDescriptor(uint32_t planeIndex);

#pragma mark Resource memory

	/** Returns the memory requirements of this resource by populating the specified structure. */
	VkResult getMemoryRequirements(VkMemoryRequirements* pMemoryRequirements, uint8_t planeIndex);

	/** Returns the memory requirements of this resource by populating the specified structure. */
	VkResult getMemoryRequirements(const VkImageMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements);

	VkResult getMemoryRequirements(VkMemoryRequirements2* pMemoryRequirements, uint8_t planeIndex);

	/** Populates the sparse image memory requirements for this image. */
	void getSparseMemoryRequirements(uint32_t* pSparseMemoryRequirementCount,
									 VkSparseImageMemoryRequirements* pSparseMemoryRequirements);

	/** Populates the sparse image memory requirements (2) for this image. */
	void getSparseMemoryRequirements(uint32_t* pSparseMemoryRequirementCount,
									 VkSparseImageMemoryRequirements2* pSparseMemoryRequirements);

	/** Binds this resource to the specified offset within the specified memory allocation. */
	virtual VkResult bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset, uint8_t planeIndex);

	/** Binds this resource to the specified offset within the specified memory allocation. */
	virtual VkResult bindDeviceMemory2(const VkBindImageMemoryInfo* pBindInfo);

	/** Applies the specified image memory barrier. */
	void applyImageMemoryBarrier(MVKPipelineBarrier& barrier,
								 MVKCommandEncoder* cmdEncoder,
								 MVKCommandUse cmdUse);

    /** Flush underlying buffer memory into the image if necessary */
    void flushToDevice(VkDeviceSize offset, VkDeviceSize size);

	/** Host-copy the content of an image to another using the CPU. */
	static VkResult copyImageToImage(const VkCopyImageToImageInfo* pCopyImageToImageInfo);

	/** Host-copy the content of an image to memory using the CPU. */
	VkResult copyImageToMemory(const VkCopyImageToMemoryInfo* pCopyImageToMemoryInfo);

	/** Host-copy the content of an image from memory using the CPU. */
	VkResult copyMemoryToImage(const VkCopyMemoryToImageInfo* pCopyMemoryToImageInfo);

	/**
	 * Applies one vkTransitionImageLayout transition.
	 *
	 * Metal has no image layouts, so this is a no-op for every oldLayout but one: a transition
	 * OUT OF VK_IMAGE_LAYOUT_PREINITIALIZED is the point at which the application's own writes
	 * into the mapped memory become the image's content, and on this driver it is the only
	 * event between that write and any use of the image. See the definition for the measurement.
	 */
	VkResult hostTransitionLayout(const VkHostImageLayoutTransitionInfo& transition);


#pragma mark Metal

	/** Returns the Metal texture underlying this image. */
	virtual id<MTLTexture> getMTLTexture(uint8_t planeIndex = 0);

	/** Returns a Metal texture that interprets the pixels in the specified format. */
	id<MTLTexture> getMTLTexture(uint8_t planeIndex, MTLPixelFormat mtlPixFmt);

    /**
     * Sets this image to use the specified MTLTexture.
     *
     * Any differences in the properties of mtlTexture and this image will modify the 
     * properties of this image.
     *
     * If a MTLTexture has already been created for this image, it will be destroyed.
     */
    VkResult setMTLTexture(uint8_t planeIndex, id<MTLTexture> mtlTexture);

    /**
     * Indicates that this VkImage should use an IOSurface to underlay the Metal texture.
     *
     * If ioSurface is provided and is not nil, it will be used as the IOSurface.
     *
     * If ioSurface is not provided, or is nil, this image will create and use an IOSurface
     * whose properties are compatible with the properties of this image.
     *
     * If a MTLTexture has already been created for this image, it will be destroyed.
     *
     * Returns:
     *   - VK_SUCCESS.
     *   - VK_ERROR_FEATURE_NOT_PRESENT if IOSurfaces are not supported on the platform.
     *   - VK_ERROR_INITIALIZATION_FAILED if ioSurface is specified and is not compatible with this VkImage.
     */
    VkResult useIOSurface(IOSurfaceRef ioSurface = nil);

    /**
     * Returns the IOSurface underlying the MTLTexture,
     * or nil if no IOSurface has been set via useIOSurface().
     */
    IOSurfaceRef getIOSurface();

	/** Returns whether this image may be backed by an IOSurface or swapchain drawable. */
	inline bool mayHaveIOSurface() const { return _mayHaveIOSurface.load(std::memory_order_acquire); }

	/** Marks this image as potentially backed by an IOSurface or swapchain drawable. */
	inline void markMayHaveIOSurface() { _mayHaveIOSurface.store(true, std::memory_order_release); }

	/** MoltenVK (MetalFX): Dekker seq_cst registration & teardown flags, monotonic backing epoch, and locked plane retain. */
	inline void markHasMetalFXViewRegistrations() { _hasMetalFXViewRegistrations.store(true, std::memory_order_seq_cst); }
	inline bool isMetalFXDestroyed() const { return _metalFXDestroyed.load(std::memory_order_seq_cst); }
	inline uint64_t getMetalFXBackingEpoch() const { return _metalFXBackingEpoch.load(std::memory_order_acquire); }
	id<MTLTexture> tryRetainPlaneMTLTexture(uint8_t planeIndex, uint64_t* outBackingEpoch = nullptr) MVK_EXCLUDES(_lock);
	void invalidateMetalFXBacking();

	/** MoltenVK (MetalFX): returns whether plane-0 storage textures should carry MTLTextureUsageRenderTarget for zero-copy MetalFX output. */
	bool shouldPromoteForMetalFXOutput(MTLPixelFormat mtlPixFmt) const;

	/** Returns the Metal pixel format of this image. */
	inline MTLPixelFormat getMTLPixelFormat(uint8_t planeIndex = 0) { return _planes[planeIndex]->_mtlPixFmt; }

	/** Returns the Metal texture type of this image. */
	inline MTLTextureType getMTLTextureType() { return _mtlTextureType; }

    /** 
     * Returns whether the Metal texel size is the same as the Vulkan texel size.
     *
     * If a different MTLPixelFormat was substituted for the desired VkFormat, the texel 
     * size may be different. This can occur for certain depth formats when the format 
     * is not supported on a platform, and the application has not verified this. 
     * In this case, a different depth format will automatically be substituted. 
     * With depth formats, this is usually accpetable, but can cause problems when
     * attempting to copy a depth image with a substituted format to and from a buffer.
     */
    inline bool hasExpectedTexelSize() { return _hasExpectedTexelSize; }

	/** Returns whether the texture has the PixelFormatView usage flag, allowing it to be reinterpreted. */
	inline bool hasPixelFormatView(uint32_t planeIndex) { return mvkIsAnyFlagEnabled(getMTLTexture(planeIndex).usage, MTLTextureUsagePixelFormatView); }

	/** Returns whether this image is a swapchain-owned image. */
	bool getIsSwapchainImage() const { return _isSwapchainImage; }

	/** Returns whether any plane memory binding holds a Metal texel buffer. */
	bool hasTexelBuffer() {
		for (auto* mb : _memoryBindings) {
			if (mb && mb->_mtlTexelBuffer) { return true; }
		}
		return false;
	}

	/** Returns whether any plane memory binding is backed by a Metal placement heap. */
	bool hasMTLHeap() {
		for (auto* mb : _memoryBindings) {
			if (mb && mb->getDeviceMemory() && mb->getDeviceMemory()->getMTLHeap()) { return true; }
		}
		return false;
	}

	/** Returns whether this image's backing memory may alias a buffer (heap, shared buffer, sparse, or external). */
	bool mayAliasBufferMemory() {
		if (_isSparse || _isSparseAliased || useOpaqueBufferSparse()) { return true; }
		for (auto* mb : _memoryBindings) {
			if (mb && mb->getDeviceMemory() && mb->getDeviceMemory()->mayAliasBufferAndImage()) { return true; }
		}
		return false;
	}

	/** Returns whether this image or any plane's bound device memory imports an external Metal texture. */
	bool importsMetalTexture() const {
		if (_importsMetalTexture) { return true; }
		for (size_t i = 0; i < _memoryBindings.size(); i++) {
			const auto* mb = _memoryBindings[i];
			if (mb && mb->getDeviceMemory() && mb->getDeviceMemory()->_importsMetalTexture) { return true; }
		}
		return false;
	}

	/** Returns whether an image memory barrier requires a host blit sync or completion pull. */
	bool needsHostSyncOrPull(const MVKPipelineBarrier& barrier);

	/** Returns true when this image or plane must retain MTLHazardTrackingModeTracked. */
	bool requiresTrackedMetalResource(uint8_t planeIndex = 0) const;

	/** Returns the Metal hazard tracking mode for the specified image plane. */
	MTLHazardTrackingMode getMTLHazardTrackingMode(uint8_t planeIndex = 0);

	/** Returns the Metal resource options for this image. */
    MTLStorageMode getMTLStorageMode();

	/** Returns true when this image or any plane currently holds unpromoted Memoryless backing. */
	bool hasMemorylessAttachmentBacking() const;

	/** Promotes a lazily-allocated (Memoryless) image to Private backing before split/resume/store/load reuse. */
	void materializeMemorylessBacking() MVK_EXCLUDES(_lock);

	/** Returns the Metal CPU cache mode used by this image. */
	MTLCPUCacheMode getMTLCPUCacheMode();

	HeapAllocation* getHeapAllocation(uint32_t planeIndex);


#pragma mark Construction

	MVKImage(MVKDevice* device, const VkImageCreateInfo* pCreateInfo);

	~MVKImage() override;

	void destroy() override;

protected:
    friend MVKDeviceMemory;
    friend MVKDevice;
    friend MVKImageMemoryBinding;
    friend MVKImagePlane;
    friend class MVKImageViewPlane;
	friend MVKImageView;
	friend class MVKQueueBindSparseSubmission;

	void propagateDebugName() override;
	void validateConfig(const VkImageCreateInfo* pCreateInfo, bool isAttachment);
	VkSampleCountFlagBits validateSamples(const VkImageCreateInfo* pCreateInfo, bool isAttachment);
	uint32_t validateMipLevels(const VkImageCreateInfo* pCreateInfo, bool isAttachment);
	bool validateLinear(const VkImageCreateInfo* pCreateInfo, bool isAttachment);
	void initExternalMemory(VkExternalMemoryHandleTypeFlags handleTypes);
    void releaseIOSurface();
	void initOpaqueSparseBacking();
	void releaseOpaqueSparseBacking();
	void unregisterSparseAliasedResource();
	void unregisterMetalFXImage();
	id<MTLBuffer> getOpaqueSparseBackingBuffer() const { return _sparseOpaqueBackingBuffer; }
	void updateOpaqueSparseBoundPages(uint64_t startPage, uint64_t pageCount, bool mapped);
	bool isOpaqueSparseFullyBound() const;
	bool hasOpaqueSparseDirtyTexture() const { return _opaqueSparseDirtyInTex; }
	void encodeOpaqueSparseFlush(id<MTLCommandBuffer> cb);
	void encodeOpaqueSparseReload(id<MTLCommandBuffer> cb);
	bool getIsValidViewFormat(VkFormat viewFormat);
	VkImageUsageFlags getCombinedUsage() { return _usage | _stencilUsage; }
	MTLTextureUsage getMTLTextureUsage(MTLPixelFormat mtlPixFmt, uint8_t planeIndex = 0);
	id<MTLTexture> newDedicatedExportMTLTexture(MVKDeviceMemory* dvcMem, bool wantsHeap);
	bool needsPixelFormatReinterpretation(MTLPixelFormat mtlPixFmt);
	uint8_t getMemoryBindingCount() const { return (uint8_t)_memoryBindings.size(); }
	uint8_t getMemoryBindingIndex(uint8_t planeIndex) const;
	MVKImageMemoryBinding* getMemoryBinding(uint8_t planeIndex);
	template<typename CopyInfo> VkResult copyContent(const CopyInfo* pCopyInfo);
	VkResult copyContent(id<MTLTexture> mtlTex,
						 VkMemoryToImageCopy imgRgn, uint32_t mipLevel, uint32_t slice,
						 void* pImgBytes, size_t rowPitch, size_t depthPitch);
	VkResult copyContent(id<MTLTexture> mtlTex,
						 VkImageToMemoryCopy imgRgn, uint32_t mipLevel, uint32_t slice,
						 void* pImgBytes, size_t rowPitch, size_t depthPitch);

    MVKSmallVector<MVKImageMemoryBinding*, 3> _memoryBindings;
    MVKSmallVector<MVKImagePlane*, 3> _planes;
	MVKSmallVector<VkFormat, 2> _viewFormats;
    VkExtent3D _extent;
    uint32_t _mipLevels;
    uint32_t _arrayLayers;
    VkSampleCountFlagBits _samples;
    VkImageUsageFlags _usage;
	VkImageUsageFlags _stencilUsage;
    VkFormat _vkFormat;
	MTLTextureType _mtlTextureType;
    std::mutex _lock;
    IOSurfaceRef _ioSurface;
	VkDeviceSize _rowByteAlignment;
    bool _isDepthStencilAttachment;
    bool _hasExpectedTexelSize;
    bool _hasChromaSubsampling;
	bool _isLinear;
	bool _isAliasable;
	bool _exportsMetalObject = false;
	bool _importsMetalTexture = false;
	bool _isSwapchainImage = false;		// set by the MVKSwapchainImage constructor
	std::atomic<bool> _mayHaveIOSurface{false};
	std::atomic<bool> _hasMaterializedMemorylessBacking{false};
	bool _hasExtendedUsage;
	bool _hasMutableFormat;
	bool _shouldSupportAtomics;
	bool _isLinearForAtomics;
	bool _is2DViewOn3DImageCompatible = false;
	bool _isBlockTexelViewCompatible = false;
	bool _isSparse = false;
	bool _isSparseResidency = false;
	bool _isSparseAliased = false;
	bool _isDirectPlacementSparse = false;
	bool _isOpaqueBufferSparse = false;
	bool _opaqueSparseDirtyInTex = false;
	bool _registeredSparseAliased = false;
	std::atomic<bool> _hasMetalFXViewRegistrations{false};
	std::atomic<bool> _metalFXDestroyed{false};
	std::atomic<uint64_t> _metalFXBackingEpoch{0};
	std::atomic<uint32_t> _activeSparseAliasOverlapTiles{0};
	std::unordered_map<uint64_t, MVKSparsePhysTileKey> _sparseBoundPhysTiles MVK_GUARDED_BY(_device->getSparseAliasLock());
	id<MTLBuffer> _sparseOpaqueBackingBuffer = nil;
	MVKSmallVector<MVKOpaqueSparseSlice, 8> _sparseOpaqueSlices;
	MVKSmallVector<uint8_t, 16> _sparseOpaqueBoundPages;
};


#pragma mark -
#pragma mark MVKSwapchainImage

/** Abstract class of Vulkan image used as a rendering destination within a swapchain. */
class MVKSwapchainImage : public MVKImage {

public:

	VkResult bindDeviceMemory(MVKDeviceMemory* mvkMem, VkDeviceSize memOffset, uint8_t planeIndex) override;

	/** MoltenVK: safely retains the live plane-0 texture while holding a swapchain reference. */
	virtual id<MTLTexture> tryRetainCurrentMTLTexture(VkResult* outErr = nullptr,
													  bool onlyIfAcquired = false,
													  bool* outUnacquired = nullptr) MVK_EXCLUDES(_detachmentLock) {
		(void)onlyIfAcquired;
		if (outErr) { *outErr = VK_SUCCESS; }
		if (outUnacquired) { *outUnacquired = false; }
		return nil;
	}

	/** Returns whether this swapchain image has been detached from its owning swapchain. */
	bool isSwapchainDetached() const MVK_EXCLUDES(_detachmentLock);


#pragma mark Construction

	MVKSwapchainImage(MVKDevice* device,
					  const VkImageCreateInfo* pCreateInfo,
					  MVKSwapchain* swapchain,
					  uint32_t swapchainIndex);

	void destroy() override;

protected:
	friend class MVKPeerSwapchainImage;

	void detachSwapchain();

	mutable std::mutex _detachmentLock;
	MVKSwapchain* _swapchain;
	uint32_t _swapchainIndex;
	bool _hasDescriptorBufferDevice = false;
};


#pragma mark -
#pragma mark MVKPresentableSwapchainImage

/** Indicates the relative availability of each image in the swapchain. */
typedef struct MVKSwapchainImageAvailability {
	uint64_t acquisitionID;			/**< When this image was last made available, relative to the other images in the swapchain. Smaller value is earlier. */
	bool isAvailable;				/**< Indicates whether this image is currently available. */

	bool operator< (const MVKSwapchainImageAvailability& rhs) const;
} MVKSwapchainImageAvailability;

/** Presentation info. */
typedef struct  {
	MVKPresentableSwapchainImage* presentableImage;
	MVKQueue* queue;				// The queue on which the vkQueuePresentKHR() command was executed.
	MVKFence* fence;				// VK_EXT_swapchain_maintenance1 fence signaled when resources can be destroyed
	uint64_t presentId;				// VK_KHR_present_id presentId
	uint64_t desiredPresentTime;	// VK_GOOGLE_display_timing desired presentation time in nanoseconds
	uint32_t presentIDGoogle;	// VK_GOOGLE_display_timing presentID
	VkPresentModeKHR presentMode;	// VK_EXT_swapchain_maintenance1 present mode specialization
	uint64_t callingThreadID;		// Calling app thread ID for obs P records under SYNCHRONOUS_QUEUE_SUBMITS=0
	MVKSemaphore* unreadySignalSemaphore;
} MVKImagePresentInfo;

/** Tracks a semaphore and fence for later signaling. */
struct MVKSwapchainSignaler {
	MVKFence* fence;
	MVKSemaphore* semaphore;
	uint64_t semaphoreSignalToken;
	bool hasUnreadySignal = false;
};


/** Result of an unlocked CAMetalDrawable vend attempt. */
struct MVKVendDrawableResult {
	id<CAMetalDrawable> drawable = nil;	// +1 retained on success
	uint32_t attempts = 0u;
	uint64_t perfStartTime = 0u;
	bool invalidFormat = false;
	bool poolExhausted = false;
};


/** Represents a Vulkan swapchain image that can be submitted to the presentation engine. */
class MVKPresentableSwapchainImage : public MVKSwapchainImage {

public:

#pragma mark Metal

	id<MTLTexture> getMTLTexture(uint8_t planeIndex) override;

	/** MoltenVK: safely retains the live drawable/headless plane-0 texture while holding a swapchain reference across acquisition. */
	id<MTLTexture> tryRetainCurrentMTLTexture(VkResult* outErr = nullptr,
											  bool onlyIfAcquired = false,
											  bool* outUnacquired = nullptr) override MVK_EXCLUDES(_drawableLock, _availabilityLock, _detachmentLock);

	/** Presents the contained drawable to the OS. */
	VkResult presentCAMetalDrawable(id<MTLCommandBuffer> mtlCmdBuff, MVKImagePresentInfo& presentInfo);

	/** Atomically extracts any already-vended CAMetalDrawable without vending a new one. */
	id<CAMetalDrawable> takeExistingCAMetalDrawable() MVK_EXCLUDES(_drawableLock);

	/** Called when the presentation begins. */
	void beginPresentation(const MVKImagePresentInfo& presentInfo);

	/** Called via callback when the presentation completes. */
	void endPresentation(const MVKImagePresentInfo& presentInfo,
						 const MVKSwapchainSignaler& signaler,
						 uint64_t actualPresentTime = 0,
						 uint64_t holdSeq = 0);

#pragma mark Construction

	MVKPresentableSwapchainImage(MVKDevice* device, const VkImageCreateInfo* pCreateInfo,
								 MVKSwapchain* swapchain, uint32_t swapchainIndex);

	void destroy() override;

	~MVKPresentableSwapchainImage() override;

protected:
	friend MVKSwapchain;

	MVKVendDrawableResult vendCAMetalDrawableUnlocked(MVKSwapchain* sc, CAMetalLayer* mtlLayer, uint32_t attemptCnt) MVK_EXCLUDES(_drawableLock, _availabilityLock, _detachmentLock);
	id<CAMetalDrawable> getCAMetalDrawable() MVK_EXCLUDES(_drawableLock, _availabilityLock, _detachmentLock);
	id<CAMetalDrawable> takeCAMetalDrawable() MVK_EXCLUDES(_drawableLock, _availabilityLock, _detachmentLock);
	void addPresentedHandler(id<CAMetalDrawable> mtlDrawable, MVKImagePresentInfo presentInfo, MVKSwapchainSignaler signaler, uint64_t obsSerial, uint64_t holdSeq);
	void releaseMetalDrawable() MVK_EXCLUDES(_drawableLock);
	MVKSwapchainImageAvailability getAvailability();
	void makeAvailable();
	VkResult acquireAndSignalWhenAvailable(MVKSemaphore* semaphore, MVKFence* fence);
	MVKSwapchainSignaler getPresentationSignaler();

	id<MTLTexture> _mtlTextureHeadless = nil;
	MVKSwapchainImageAvailability _availability;
	MVKSmallVector<MVKSwapchainSignaler, 1> _availabilitySignalers;
	uint32_t _outstandingAcquires MVK_GUARDED_BY(_availabilityLock) = 0;
	std::mutex _availabilityLock;
	std::mutex _drawableLock MVK_ACQUIRED_AFTER(_availabilityLock);
	id<CAMetalDrawable> _mtlDrawable MVK_GUARDED_BY(_drawableLock) = nil;
	bool _isDetaching MVK_GUARDED_BY(_drawableLock) = false;
	uint64_t _beginPresentTime = 0;
	uint64_t _presentationStartTime = 0;
	std::atomic<uint64_t> _vendHoldSeq{0};	// seq of this image's last present (0 = never / knob off)
};


#pragma mark -
#pragma mark MVKPeerSwapchainImage

/** Represents a Vulkan swapchain image that can be associated as a peer to a swapchain image. */
class MVKPeerSwapchainImage : public MVKSwapchainImage {

public:

	id<MTLTexture> getMTLTexture(uint8_t planeIndex) override;

	/** MoltenVK: safely retains the live peer swapchain image plane-0 texture without UAF/OOB. */
	id<MTLTexture> tryRetainCurrentMTLTexture(VkResult* outErr = nullptr,
											  bool onlyIfAcquired = false,
											  bool* outUnacquired = nullptr) override MVK_EXCLUDES(_detachmentLock);

	VkResult bindDeviceMemory2(const VkBindImageMemoryInfo* pBindInfo) override;


#pragma mark Construction

	MVKPeerSwapchainImage(MVKDevice* device,
						  const VkImageCreateInfo* pCreateInfo,
						  MVKSwapchain* swapchain,
						  uint32_t swapchainIndex);
};


#pragma mark -
#pragma mark MVKImageViewPlane

/**
 * ⚠ A DIAGNOSTIC THE ALIAS PLACEMENT CAPTURES UNDER A LOCK AND EMITS AFTER IT.
 *
 * MVKImageViewPlane::newMTLTextureFromBaseMTLTexture() runs with MVKImageView::_lock held (its one
 * caller, getMTLTexture, takes it before calling), and the refusal path reports clearly. A
 * `reportWarning` there would be a blocking write to stderr — plus app-supplied
 * VkDebugUtilsMessengerEXT callbacks — with a non-reentrant, timeout-free lock held, parking every
 * other holder behind a pipe. lock-safety static checks caught
 * exactly that on the first build of the fix, which is what this type exists for.
 *
 * The placement formats into `text` (snprintf is not I/O); the object is declared BEFORE the scoped
 * lock in getMTLTexture(), so C++'s reverse-order destruction emits it AFTER the unlock, on EVERY
 * return path out of that function — which is the property a hand-placed emit before each of its
 * three returns would not have.
 *
 * Note: the wording above is load-bearing so lock-order static checks discover lock-bearing
 * files with a grep for the scoped-lock type names, and this header has no lock of its own. Writing
 * that type name here (even in a comment) puts MVKImage.h in the discovered set while the region
 * tracker finds nothing in it, and the gate FAILS on the two methods disagreeing — measured, not
 * predicted, on the first draft of this comment. Say "scoped lock", never the type.
 */
struct MVKDeferredPlaneWarning;
struct MVKDeferredPresentObsRecord;

class MVKImageViewPlane : public MVKBaseDeviceObject {

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override;

public:
    /** Returns the Metal texture underlying this image view. */
    id<MTLTexture> getMTLTexture();

    /** Returns the cached Metal GPU resource ID of the view texture. */
    MTLResourceID getMTLResourceID();

    /** Returns the cached Metal GPU texel buffer address of the view texture, or 0. */
    uint64_t getMTLTexelBufferGPUAddress();

	/** Returns the packed component swizzle of this image view. */
	uint32_t getPackedSwizzle() { return _useShaderSwizzle ? mvkPackSwizzle(_componentSwizzle) : 0; }

    ~MVKImageViewPlane();

protected:
    /** Drops the alias to the current view. Does NOT free it — _rotatedViews owns every view
     *  this plane derives, so a view the GPU may still be reading is never freed underneath it;
     *  entries are released by sweepRotatedViews() (non-swapchain, at base-change detection,
     *  under the caller-synchronization contract) or at destruction. See MVKImage.mm.
     *
     *  ⚠ PROTECTED ON PURPOSE. Both callers are members (getMTLTexture() and the destructor), and
     *  the whole correctness argument — that nothing frees a view an in-flight command buffer may
     *  still read — holds only while that stays true. A future external caller now fails to
     *  COMPILE, which is strictly stronger than a grep or a review comment. Contrast
     *  MVKImagePlane::releaseMTLTexture(), which is public because MVKSwapchainImage::destroy()
     *  must call it from outside. */
    void releaseMTLTexture();
    void propagateDebugName();
    void initializeMTLTexture(id<MTLTexture> mtlTexture);
    id<MTLTexture> newMTLTextureFromBaseMTLTexture(id<MTLTexture> baseMTLTexture,
                                                   MVKDeferredPlaneWarning* pDeferredWarning);
    bool usesHeapAliasView(bool* pIs2dViewOf3d = nullptr, bool* pIsBlockTexelView = nullptr);
    bool matchesMTLTextureViewBase(id<MTLTexture> mtlTexture);
    void sweepRotatedViews(id<MTLTexture> keepView);
    void resolveMTLTextureForBaseLocked(id<MTLTexture> base, id<MTLTexture>* outTex, MTLResourceID* outResID, uint64_t* outBufAddr,
                                        MVKDeferredPlaneWarning& aliasWarn, MVKDeferredPresentObsRecord& obsRec);
    void resolveMTLTexture(id<MTLTexture>* outTex, MTLResourceID* outResID, uint64_t* outBufAddr);
    VkResult initSwizzledMTLPixelFormat(const VkImageViewCreateInfo* pCreateInfo);
    MVKImageViewPlane(MVKImageView* imageView, uint8_t planeIndex, MTLPixelFormat mtlPixFmt, const VkImageViewCreateInfo* pCreateInfo);

    friend MVKImageView;
    MVKImageView* _imageView;
	std::atomic<id<MTLTexture>> _mtlTexture;
	std::atomic<id<MTLTexture>> _mtlTextureBase;
	std::atomic<uint64_t> _mtlTextureResourceID{0};
	std::atomic<uint64_t> _mtlTexelBufferGPUAddress{0};
	std::atomic<uint64_t> _cacheSeq{0};
	/**
	 * The IOSurfaceGetID of the current base, recorded when the base is published
	 * so matchesMTLTextureViewBase()'s equivalence clause never has to message the
	 * recorded base pointer — which, now that the sweep below actually frees outgoing pairs,
	 * could be a stale load of freed memory in a lock-free reader. PLAIN, not atomic, on
	 * purpose: it is written under _imageView->_lock beside the base publish, and read only by
	 * the full predicate, which since the same change runs exclusively under that lock (the
	 * unlocked fast path is pointer-equality only). 0 = the base carries no IOSurface.
	 *
	 * _mtlTextureBaseSurfPlane narrows the equivalence to same-plane matches
	 * ): two textures over different planes of one multi-planar surface report the SAME
	 * IOSurfaceGetID (measured), so the ID alone false-matches
	 * across planes, which unlike the same-plane re-wrap is different memory in a different
	 * format. Same locking rules as the ID.
	 */
	uint32_t _mtlTextureBaseSurfID = 0;
	NSUInteger _mtlTextureBaseSurfPlane = 0;
	/**
	 * EVERY texture view this plane has derived — swapchain and non-swapchain alike — as
	 * {base, view} pairs. This container OWNS both halves: the view is retained when created and
	 * the base is retained alongside it; both are released by sweepRotatedViews() when a
	 * NON-swapchain base is stepped off (see below), and whatever remains is released in
	 * ~MVKImageViewPlane(). _mtlTexture is never more than an alias into an entry.
	 *
	 * ⚠ The key is the IMAGE TEXTURE THE VIEW WAS DERIVED FROM, which is NOT the view's
	 * parentTexture: for a 2D-view-of-3D or a block-texel view, newMTLTextureFromBaseMTLTexture()
	 * builds the view over a heap ALIAS texture, so parentTexture is the alias and matching on it
	 * is exactly the bug this design replaced. Key on the base.
	 *
	 * Reclamation is split by image kind:
	 *
	 * SWAPCHAIN images park and never sweep. A drawable rotates out from under views while prior
	 * frames are in flight, so an outgoing pair cannot be freed at detection; the pool is small
	 * and closed and the recycle scan bounds the list at pool depth. Freed at destruction.
	 *
	 * NON-swapchain images sweep at detection. Their base changes ONLY via the deprecated
	 * mid-life rebase API (vkSetMTLTextureMVK / vkUseIOSurfaceMVK — every in-driver caller runs
	 * inside vkCreateImage), and that rebase is CALLER-SYNCHRONISED per mvk_deprecated_api.h
	 * (by contract no submitted work referencing the image is in flight at
	 * the rebase, so at the next resolve the outgoing pair is unreferenced and
	 * sweepRotatedViews() frees it. Size therefore stays 1 where it used to grow one pair
	 * (+ one pinned base, 16.7 MB each at 2048×2048 RGBA8 — measured) per rebase, unboundedly.
	 */
	struct MVKRotatedTextureView {
		id<MTLTexture> base = nil;
		id<MTLTexture> view = nil;
		MTLResourceID resourceID = {0};
		uint64_t texelBufferGPUAddress = 0;
	};
	MVKSmallVector<MVKRotatedTextureView, 4> _rotatedViews;
	VkComponentMapping _componentSwizzle;
    MTLPixelFormat _mtlPixFmt;
	uint8_t _planeIndex;
    bool _useMTLTextureView;
	bool _useNativeSwizzle;
	bool _useShaderSwizzle;
};


#pragma mark -
#pragma mark MVKImageView

/** Represents a Vulkan image view. */
class MVKImageView : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_IMAGE_VIEW; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_VIEW_EXT; }

	/**  Returns the 3D extent of this image at the specified mipmap level. */
	VkExtent3D getExtent3D(uint8_t planeIndex = 0, uint32_t mipLevel = 0) { return _image->getExtent3D(planeIndex < _planes.size() ? _planes[planeIndex]->_planeIndex : planeIndex, _subresourceRange.baseMipLevel + mipLevel); }

	/** Return the underlying image. */
	MVKImage* getImage() { return _image; }

	/** Returns whether the underlying image may be backed by an IOSurface or swapchain drawable. */
	inline bool mayHaveIOSurface() const { return _image && _image->mayHaveIOSurface(); }

	/** Returns whether this image view wraps a swapchain image. */
	inline bool isSwapchainImageView() const { return _image && _image->getIsSwapchainImage(); }

	/**
	 * Pure-C++ scalar equivalence check for render-pass attachment compatibility
	 * (same underlying MVKImage, subresource range, texture type, plane formats, swizzle, and minLod).
	 */
	bool isAttachmentCompatibleWith(const MVKImageView* other) const {
		if (this == other) { return true; }
		if (!other || _image != other->_image || _planes.size() != other->_planes.size() || _planes.empty()) { return false; }
		if (_mtlTextureType != other->_mtlTextureType ||
			_subresourceRange.aspectMask != other->_subresourceRange.aspectMask ||
			_subresourceRange.baseMipLevel != other->_subresourceRange.baseMipLevel ||
			_subresourceRange.levelCount != other->_subresourceRange.levelCount ||
			_subresourceRange.baseArrayLayer != other->_subresourceRange.baseArrayLayer ||
			_subresourceRange.layerCount != other->_subresourceRange.layerCount ||
			_minLod != other->_minLod) {
			return false;
		}
		for (size_t i = 0; i < _planes.size(); i++) {
			const auto* p1 = _planes[i];
			const auto* p2 = other->_planes[i];
			if (p1->_planeIndex != p2->_planeIndex ||
				p1->_mtlPixFmt != p2->_mtlPixFmt ||
				p1->_useNativeSwizzle != p2->_useNativeSwizzle ||
				!mvkVkComponentMappingsMatch(p1->_componentSwizzle, p2->_componentSwizzle)) {
				return false;
			}
		}
		return true;
	}

#pragma mark Metal

	/** Returns the Metal texture underlying this image view.  */
	id<MTLTexture> getMTLTexture(uint8_t planeIndex = 0) { return planeIndex < _planes.size() ? _planes[planeIndex]->getMTLTexture() : nil; }	// Guard against destroyed instance retained in a descriptor.

	/** Returns the cached Metal GPU resource ID of this image view. */
	MTLResourceID getMTLResourceID(uint8_t planeIndex = 0) { return planeIndex < _planes.size() ? _planes[planeIndex]->getMTLResourceID() : MTLResourceID{0}; }

	/** Returns the cached Metal GPU texel buffer address of this image view, or 0. */
	uint64_t getMTLTexelBufferGPUAddress(uint8_t planeIndex = 0) { return planeIndex < _planes.size() ? _planes[planeIndex]->getMTLTexelBufferGPUAddress() : 0; }

	/** Returns the Metal pixel format of this image view. */
	MTLPixelFormat getMTLPixelFormat(uint8_t planeIndex = 0) { return planeIndex < _planes.size() ? _planes[planeIndex]->_mtlPixFmt : MTLPixelFormatInvalid; }	// Guard against destroyed instance retained in a descriptor.

	/** Returns the Vulkan pixel format of this image view. */
	VkFormat getVkFormat(uint8_t planeIndex = 0) { return getPixelFormats()->getVkFormat(getMTLPixelFormat(planeIndex)); }

	/** Returns the number of samples for each pixel of this image view. */
	VkSampleCountFlagBits getSampleCount() { return _image->getSampleCount(); }

	/** Returns the packed component swizzle of this image view. */
	uint32_t getPackedSwizzle() { return _planes.empty() ? 0 : _planes[0]->getPackedSwizzle(); }	// Guard against destroyed instance retained in a descriptor.

	/** Returns the number of planes of this image view. */
	uint8_t getPlaneCount() { return _planes.size(); }

	/** Returns the base array layer of this image view. */
	uint32_t getBaseArrayLayer() const { return _subresourceRange.baseArrayLayer; }

	/** Returns the full Vulkan subresource range of this image view. */
	const VkImageSubresourceRange& getSubresourceRange() const { return _subresourceRange; }

	/** Returns whether planeIndex resolves through a heap-alias view (2D-view-of-3D or block-texel view). */
	bool usesHeapAliasView(uint32_t planeIndex = 0) {
		return planeIndex < _planes.size() && _planes[planeIndex]->usesHeapAliasView();
	}

	/** MoltenVK (MetalFX): immutable post-construction swizzle accessors and epoch-stable view retain. */
	bool usesNativeSwizzle(uint8_t planeIndex = 0) const {
		return planeIndex < _planes.size() && _planes[planeIndex] && _planes[planeIndex]->_useNativeSwizzle;
	}
	VkComponentMapping getComponentSwizzle(uint8_t planeIndex = 0) const {
		if (planeIndex < _planes.size() && _planes[planeIndex]) {
			return _planes[planeIndex]->_componentSwizzle;
		}
		return { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
		         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
	}
	id<MTLTexture> tryRetainMetalFXMTLTexture(uint8_t planeIndex = 0, uint64_t* outBackingEpoch = nullptr) MVK_EXCLUDES(_lock);

	/** Safely resolves and retains the currently acquired swapchain texture (or derived view) without vending unacquired drawables. */
	bool tryResolveCurrentSwapchainTexture(uint8_t planeIndex,
										   id<MTLTexture>* outRetainedTex,
										   MTLResourceID* outResID = nullptr,
										   uint64_t* outBufAddr = nullptr,
										   bool* outUnacquired = nullptr) MVK_EXCLUDES(_lock);

	/** Pre-warms an already-acquired swapchain drawable outside descriptor locks (no-op when unacquired). */
	void prewarmAcquiredSwapchainDrawable();

	/** MoltenVK (MetalFX): atomic fast-path registry slot hint owned by MVKMetalFXManager. */
	uint32_t getMetalFXRegistrySlot() const { return _metalFXRegistrySlot.load(std::memory_order_acquire); }
	void setMetalFXRegistrySlot(uint32_t slot) { _metalFXRegistrySlot.store(slot, std::memory_order_release); }

	/** Returns the Metal texture type of this image view. */
	MTLTextureType getMTLTextureType() { return _mtlTextureType; }

	bool getIs2dViewOf3d() {
		return _image->_is2DViewOn3DImageCompatible &&
				_image->getImageType() == VK_IMAGE_TYPE_3D &&
				(_mtlTextureType == MTLTextureType2D || _mtlTextureType == MTLTextureType2DArray);
	}

	/**
	 * Populates the texture of the specified render pass descriptor
	 * with the Metal texture underlying this image.
	 */
	void populateMTLRenderPassAttachmentDescriptor(MTLRenderPassAttachmentDescriptor* mtlAttDesc);

	/**
	 * Populates the resolve texture of the specified render pass descriptor
	 * with the Metal texture underlying this image.
	 */
	void populateMTLRenderPassAttachmentDescriptorResolve(MTLRenderPassAttachmentDescriptor* mtlAttDesc);


#pragma mark Construction

	MVKImageView(MVKDevice* device, const VkImageViewCreateInfo* pCreateInfo);

	~MVKImageView();

	void destroy() override;

protected:
    friend MVKImageViewPlane;
    
	void propagateDebugName() override;
	void detachMemory() MVK_EXCLUDES(_lock);

    MVKImage* _image;
    MVKSmallVector<MVKImageViewPlane*, 3> _planes;
    VkImageSubresourceRange _subresourceRange;
    VkImageUsageFlags _usage;
	std::mutex _lock;
	MTLTextureType _mtlTextureType;
	float _minLod = 0.0f;
	std::atomic<uint32_t> _metalFXRegistrySlot{~0u};
};


#pragma mark -
#pragma mark MVKSamplerYcbcrConversion

/** Represents a Vulkan sampler ycbcr conversion. */
class MVKSamplerYcbcrConversion : public MVKVulkanAPIDeviceObject {

public:
    /** Returns the Vulkan type of this object. */
    VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION; }

    /** Returns the debug report object type of this object. */
    VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION_EXT; }
    
    /** Returns the number of planes of this ycbcr conversion. */
    uint8_t getPlaneCount() { return _planes; }

    /** Writes this conversion settings to a MSL constant sampler */
    void updateConstExprSampler(SPIRV_CROSS_NAMESPACE::MSLConstexprSampler& constExprSampler) const;

    MVKSamplerYcbcrConversion(MVKDevice* device, const VkSamplerYcbcrConversionCreateInfo* pCreateInfo);

    ~MVKSamplerYcbcrConversion() override {}

protected:
    void propagateDebugName() override {}

    uint8_t _planes, _bpc;
    SPIRV_CROSS_NAMESPACE::MSLFormatResolution _resolution;
    SPIRV_CROSS_NAMESPACE::MSLSamplerFilter _chroma_filter;
    SPIRV_CROSS_NAMESPACE::MSLChromaLocation _x_chroma_offset, _y_chroma_offset;
    SPIRV_CROSS_NAMESPACE::MSLComponentSwizzle _swizzle[4];
    SPIRV_CROSS_NAMESPACE::MSLSamplerYCbCrModelConversion _ycbcr_model;
    SPIRV_CROSS_NAMESPACE::MSLSamplerYCbCrRange _ycbcr_range;
    bool _forceExplicitReconstruction;
};


#pragma mark -
#pragma mark MVKSampler

/** Represents a Vulkan sampler. */
class MVKSampler : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SAMPLER; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SAMPLER_EXT; }

	/** Returns the Metal sampler state. */
	id<MTLSamplerState> getMTLSamplerState() { return _mtlSamplerState; }

	/** Returns the cached Metal GPU resource ID of the sampler state. */
	inline MTLResourceID getMTLResourceID() const { return _gpuResourceID; }

	/** Returns the shader-emulation record for this sampler ({0, 0} when native sampling suffices). */
	const MVKSamplerRecord& getSamplerRecord() const { return _record; }
    
    /** Returns the number of planes if this is a ycbcr conversion or 0 otherwise. */
    uint8_t getPlaneCount() { return (_ycbcrConversion) ? _ycbcrConversion->getPlaneCount() : 0; }

	/** Returns whether this is a ycbcr sampler. */
	bool isYCBCR() { return _ycbcrConversion; }

	/**
	 * If this sampler requires hardcoding in MSL, populates the hardcoded sampler in the resource binding.
	 * Returns whether this sampler requires hardcoding in MSL, and the constant sampler was populated.
	 */
	bool getConstexprSampler(mvk::MSLResourceBinding& resourceBinding);

	/** Returns whether this sampler must be implemented as a hardcoded constant sampler in the shader MSL code. */
	inline 	bool getRequiresConstExprSampler() { return _requiresConstExprSampler; }

	/** Returns the Metal MTLSamplerAddressMode corresponding to the specified Vulkan VkSamplerAddressMode. */
	MTLSamplerAddressMode getMTLSamplerAddressMode(VkSamplerAddressMode vkMode);

	MVKSampler(MVKDevice* device, const VkSamplerCreateInfo* pCreateInfo);

	~MVKSampler() override;

	void destroy() override;

protected:
	void propagateDebugName() override {}
	MTLSamplerDescriptor* newMTLSamplerDescriptor(const VkSamplerCreateInfo* pCreateInfo);
	void initConstExprSampler(const VkSamplerCreateInfo* pCreateInfo);
	void detachMemory();

	id<MTLSamplerState> _mtlSamplerState;
	MTLResourceID _gpuResourceID = {0};
	SPIRV_CROSS_NAMESPACE::MSLConstexprSampler _constExprSampler;
	MVKSamplerYcbcrConversion* _ycbcrConversion;
	bool _requiresConstExprSampler;
	MVKSamplerRecord _record;
};


#pragma mark -
#pragma mark Host-copy steering, shared with MVKPhysicalDevice

/**
 * MoltenVK . Whether MVK_IMGPLANE_TEST_NO_HOSTSHADOW_GUARD=1 is armed.
 *
 * Note: this declaration exists so the knob stays single-sourced. The steering in
 * MVKImagePlane::getMTLTexture() refuses a placement heap to an OPTIMAL host-transfer image, and
 * MVKPhysicalDevice::getImageFormatProperties() must report
 * VkHostImageCopyDevicePerformanceQuery::identicalMemoryLayout = VK_FALSE for exactly that class —
 * so both sites read the same guard through this one accessor rather than through two
 * `getenv`-once statics that could disagree. The definition, and the knob's full brief, are in
 * MVKImage.mm; keep host-copy steering and layout reporting in sync.
 * advertisement, and the two are twins by construction.
 */
bool mvkImagePlaneNoHostShadowGuard();
