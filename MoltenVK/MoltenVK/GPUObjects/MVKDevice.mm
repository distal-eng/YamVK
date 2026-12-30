/*
 * MVKDevice.mm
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
#include "MVKInstance.h"
#include "MVKDevice.h"
#include "MVKQueue.h"
#include "MVKSurface.h"
#include "MVKBuffer.h"
#include "MVKImage.h"
#include "MVKSwapchain.h"
#include "MVKQueryPool.h"
#include "MVKShaderModule.h"
#include "MVKPipeline.h"
#include "MVKFramebuffer.h"
#include "MVKRenderPass.h"
#include "MVKSync.h"
#include "MVKCommandPool.h"
#include "MVKCommandBuffer.h"
#include "mvk_datatypes.hpp"
#include "MVKMTLBufferAllocation.h"		// mvkCreate/DestroyDeviceEmergencyRegions
#include "MVKFoundation.h"
#include "MVKTestKnobs.h"
#include "MVKStrings.h"
#include "MVKAccelerationStructure.h"
#include "MVKDescriptorSet.h"
#include "MVKMetalFXManager.h"
#include "MVKPersistentBinaryArchiveCache.h"
#include <MoltenVKShaderConverter/SPIRVToMSLConverter.h>

#import "CAMetalLayer+MoltenVK.h"

#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>		// getpid/unlink for the deterministic GPU-capture pipe
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <fcntl.h>

using namespace std;


#if MVK_MACOS
#	include <AppKit/AppKit.h>
#	define MVKViewClass		NSView
#else
#	include <UIKit/UIKit.h>
#	define MVKViewClass		UIView
#endif

static const uint32_t kAMDVendorId = 0x1002;
static const uint32_t kAppleVendorId = 0x106b;
static const uint32_t kIntelVendorId = 0x8086;
static const uint32_t kNVVendorId = 0x10de;

// These appear in conditional code, and may be unused on some platform builds.
[[maybe_unused]] static const uint32_t kAMDRadeonRX5700DeviceId = 0x731f;
[[maybe_unused]] static const uint32_t kAMDRadeonRX5500DeviceId = 0x7340;
[[maybe_unused]] static const uint32_t kAMDRadeonPROW6800XDeviceId = 0x73ab;
[[maybe_unused]] static const uint32_t kAMDRadeonRX6800DeviceId = 0x73bf;
[[maybe_unused]] static const uint32_t kAMDRadeonRX6700DeviceId = 0x73df;
[[maybe_unused]] static const uint32_t kAMDRadeonRX6600DeviceId = 0x73ff;

static const uint32_t kMaxTimeDomains = 2;

/**
 * There is deliberately no advertisement constant for `robustBufferAccess2` or
 * `nullDescriptor` any more.  Both read a plain `false` at the one report site, exactly as upstream
 * MoltenVK writes them, because neither feature is implemented here any longer.
 *
 * The pair used to be one constant each, so the bit an app saw and the machinery the driver laid
 * out could not drift.  That discipline is still worth having if either is ever re-implemented —
 * but re-implementing them needs a reader, and common translation layers (vkd3d-proton,
 * which requires both at device creation) never reached the requirement: it fails one stage
 * earlier, at instance creation, on an entry point placed permanently out of scope.
 *
 * ⚠ `robustBufferAccess` — the Vulkan 1.0 feature — is a DIFFERENT bit and is still honoured here.
 * Its implementation is the bounds clamps (`MVKDevice:robustBufferAccessByDefault`).
 */


#pragma mark -
#pragma mark MVKMTLDeviceCapabilities

#define supportsGPUFam(gpuFam, mtlDev)  [mtlDev supportsFamily: MTLGPUFamily ##gpuFam]

#define returnGPUValIf(gpuType, gpuIdx)  if (supports ##gpuType ##gpuIdx) { return gpuIdx; }

uint8_t MVKMTLDeviceCapabilities::getHighestAppleGPU() const {
	returnGPUValIf(Apple, 11);
	returnGPUValIf(Apple, 10);
	returnGPUValIf(Apple, 9);
	returnGPUValIf(Apple, 8);
	returnGPUValIf(Apple, 7);
	returnGPUValIf(Apple, 6);
	returnGPUValIf(Apple, 5);
	returnGPUValIf(Apple, 4);
	returnGPUValIf(Apple, 3);
	returnGPUValIf(Apple, 2);
	returnGPUValIf(Apple, 1);
	return 0;
}

uint8_t MVKMTLDeviceCapabilities::getHighestMacGPU() const {
	returnGPUValIf(Mac, 2);
	return 0;
}

MVKMTLDeviceCapabilities::MVKMTLDeviceCapabilities(id<MTLDevice> mtlDev) {
	mvkClear(this);
	supportsMetal3 = supportsGPUFam(Metal3, mtlDev);
#if MVK_XCODE_26 && !MVK_OS_SIMULATOR
	supportsMetal4 = supportsGPUFam(Metal4, mtlDev);
#endif
	supportsApple1 = supportsGPUFam(Apple1, mtlDev);
	supportsApple2 = supportsGPUFam(Apple2, mtlDev);
	supportsApple3 = supportsGPUFam(Apple3, mtlDev);
	supportsApple4 = supportsGPUFam(Apple4, mtlDev);
	supportsApple5 = supportsGPUFam(Apple5, mtlDev);
	supportsApple6 = supportsGPUFam(Apple6, mtlDev);
	supportsApple7 = supportsGPUFam(Apple7, mtlDev);
	supportsApple8 = supportsGPUFam(Apple8, mtlDev);
	supportsApple9 = supportsGPUFam(Apple9, mtlDev);
#if MVK_XCODE_26
	supportsApple10 = supportsGPUFam(Apple10, mtlDev);
	supportsApple11 = [mtlDev supportsFamily: (MTLGPUFamily)1011];
#endif
	supportsMac1 = MVK_MACOS;
	supportsMac2 = supportsGPUFam(Mac2, mtlDev) || supportsGPUFam(MacCatalyst2, mtlDev);

	isAppleGPU = supportsApple1;

	if ([mtlDev respondsToSelector: @selector(supportsBCTextureCompression)]) {
		supportsBCTextureCompression = mtlDev.supportsBCTextureCompression;
	}
	if ([mtlDev respondsToSelector: @selector(supports32BitFloatFiltering)]) {
		supports32BitFloatFiltering = mtlDev.supports32BitFloatFiltering;
	}
	if ([mtlDev respondsToSelector: @selector(supports32BitMSAA)]) {
		supports32BitMSAA = mtlDev.supports32BitMSAA;
	}
#if MVK_MACOS
	supportsDepth24Stencil8 = mtlDev.isDepth24Stencil8PixelFormatSupported;
#endif
#if !MVK_OS_SIMULATOR
	supportsRenderLinearTextures = supportsApple1;
#endif
#if MVK_XCODE_26
	bool hasReductionModeSelector = false;
	if (supportsApple10 && mvkOSVersionIsAtLeast(26.0)) {
		if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
			MTLSamplerDescriptor* sampDesc = [MTLSamplerDescriptor new];
			hasReductionModeSelector = [sampDesc respondsToSelector: @selector(setReductionMode:)];
			[sampDesc release];
		}
	}
	supportsSamplerReduction = supportsApple10 && mvkOSVersionIsAtLeast(26.0) && hasReductionModeSelector;
	// MVK_SAMPLERREDUCTION_TEST_FORCE=1 ORs the capability on so the advertisement gate can be
	// shown FLIPPING on hardware that does not have it. ⚠ It does NOT make min/max filtering work:
	// measured on Metal below Apple10, `reductionMode` is SILENTLY INERT (a 4x4 R32Float sampled
	// linearly at a texel corner returns avg/min/max all 2.5000 against a truth of 2.5/0.0/5.0),
	// which is exactly why the real guard is a hardware check and not a version check.
#if MVK_ENABLE_TEST_KNOBS
	{
		static const bool forceReduction = [] {
			const char* e = getenv("MVK_SAMPLERREDUCTION_TEST_FORCE");
			return mvkTestKnobOn(e);
		}();
		if (forceReduction) { supportsSamplerReduction = true; }
	}
#endif
	supportsVertexValue = supportsApple10 && supportsMetal4 && mvkOSVersionIsAtLeast(26.0);
	// MVK_BARYCENTRIC_TEST_FORCE_ADVERTISE=1 forces vertex_value<T> capability advertisement & MSL 4.0
	// PerVertexKHR lowering on < Apple10 hardware (where metal::vertex_value<T>::get() returns constant
	// junk) for diagnostic testing; FORCE_UNSUPPORTED wins if both are set.
	if (mvkBarycentricTestForceAdvertise()) {
		supportsVertexValue = true;
	}
	if (mvkBarycentricTestForceUnsupported()) {
		supportsVertexValue = false;
	}
#endif
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (mvkOSVersionIsAtLeast(mvkMakeOSVersion(26, 4, 0))) {
		if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
			if ([mtlDev respondsToSelector: @selector(supportsPlacementSparse)] &&
				[mtlDev respondsToSelector: @selector(newMTL4CommandQueue)] &&
				!mvkSparseTestDisablePlacement()) {
				supportsPlacementSparse = mtlDev.supportsPlacementSparse;
			}
		}
	}
#endif
#if MVK_XCODE_27 && !MVK_OS_SIMULATOR
	if (mvkOSVersionIsAtLeast(27.0)) {
		if (@available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, *)) {
			bool hasMinLodSelector = false;
			if (supportsApple11) {
				MTLTextureViewDescriptor* tvd = [MTLTextureViewDescriptor new];
				hasMinLodSelector = [tvd respondsToSelector: @selector(setMinLOD:)];
				[tvd release];
			}
			supportsTextureViewMinLOD = supportsApple11 && hasMinLodSelector;
			supportsRGBTextureBuffers = supportsApple11;
		}
	}
	if (mvkOs27TestForceMinLod()) {
		supportsTextureViewMinLOD = true;
	}
#endif
}


#pragma mark -
#pragma mark MVKPhysicalDevice

#define supportsMTLGPUFamily(gpuFam)  _gpuCapabilities.supports ##gpuFam

VkResult MVKPhysicalDevice::getExtensionProperties(const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProperties) {
	return _supportedExtensions.getProperties(pCount, pProperties);
}

void MVKPhysicalDevice::getFeatures(VkPhysicalDeviceFeatures* features) {
    *features = _features;

	// Diagnostic: list the core features we report as UNSUPPORTED. An app that silently
	// refuses the device before vkCreateDevice is almost always reacting to one of these.
	if (getMVKConfig().debugMode) {
		static const char* featNames[] = {
			"robustBufferAccess", "fullDrawIndexUint32", "imageCubeArray", "independentBlend",
			"geometryShader", "tessellationShader", "sampleRateShading", "dualSrcBlend",
			"logicOp", "multiDrawIndirect", "drawIndirectFirstInstance", "depthClamp",
			"depthBiasClamp", "fillModeNonSolid", "depthBounds", "wideLines", "largePoints",
			"alphaToOne", "multiViewport", "samplerAnisotropy", "textureCompressionETC2",
			"textureCompressionASTC_LDR", "textureCompressionBC", "occlusionQueryPrecise",
			"pipelineStatisticsQuery", "vertexPipelineStoresAndAtomics", "fragmentStoresAndAtomics",
			"shaderTessellationAndGeometryPointSize", "shaderImageGatherExtended",
			"shaderStorageImageExtendedFormats", "shaderStorageImageMultisample",
			"shaderStorageImageReadWithoutFormat", "shaderStorageImageWriteWithoutFormat",
			"shaderUniformBufferArrayDynamicIndexing", "shaderSampledImageArrayDynamicIndexing",
			"shaderStorageBufferArrayDynamicIndexing", "shaderStorageImageArrayDynamicIndexing",
			"shaderClipDistance", "shaderCullDistance", "shaderFloat64", "shaderInt64",
			"shaderInt16", "shaderResourceResidency", "shaderResourceMinLod", "sparseBinding",
			"sparseResidencyBuffer", "sparseResidencyImage2D", "sparseResidencyImage3D",
			"sparseResidency2Samples", "sparseResidency4Samples", "sparseResidency8Samples",
			"sparseResidency16Samples", "sparseResidencyAliased", "variableMultisampleRate",
			"inheritedQueries",
		};
		static_assert(sizeof(featNames) / sizeof(featNames[0]) ==
					  sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32),
					  "featNames must name every VkPhysicalDeviceFeatures member, in order");
		const VkBool32* bools = (const VkBool32*)features;
		const uint32_t cnt = sizeof(featNames) / sizeof(featNames[0]);
		MVKLogInfo("[diag] vkGetPhysicalDeviceFeatures — UNSUPPORTED core features:");
		for (uint32_t i = 0; i < cnt; i++) {
			if ( !bools[i] ) { MVKLogInfo("[diag]   [%u] %s = FALSE", i + 1, featNames[i]); }
		}
	}
}

// Diagnostic: log every sType an app chains onto a query, so we can see exactly which
// capabilities it is interrogating. Gated on MVK_CONFIG_DEBUG=1 so it costs nothing normally.
// Used to root-cause apps that silently reject the device before calling vkCreateDevice.
// A macro rather than a function because MVKLogInfo() and getMVKConfig() are member-context.
#define MVKDiagLogPNextChain(funcName, pNextChain)                                            \
	do {                                                                                      \
		if (getMVKConfig().debugMode) {                                                       \
			MVKLogInfo("[diag] %s pNext chain:", funcName);                                   \
			uint32_t _diagIdx = 0;                                                            \
			for (auto* _n = (const VkBaseInStructure*)(pNextChain); _n; _n = _n->pNext) {      \
				MVKLogInfo("[diag]   [%u] sType = %u (0x%x)", _diagIdx++, _n->sType, _n->sType); \
			}                                                                                 \
			if ( !_diagIdx ) { MVKLogInfo("[diag]   (empty)"); }                              \
		}                                                                                     \
	} while (0)

void MVKPhysicalDevice::getFeatures(VkPhysicalDeviceFeatures2* features) {
	MVKDiagLogPNextChain("vkGetPhysicalDeviceFeatures2", features->pNext);

	// Create a SSOT for these Vulkan 1.1 features, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan11Features supportedFeats11 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		.pNext = nullptr,
		.storageBuffer16BitAccess = true,
		.uniformAndStorageBuffer16BitAccess = true,
		.storagePushConstant16 = true,
		.storageInputOutput16 = true,
		.multiview = true,
		.multiviewGeometryShader = false,
		.multiviewTessellationShader = false,		// FIXME
		.variablePointersStorageBuffer = true,
		.variablePointers = true,
		.protectedMemory = false,
		.samplerYcbcrConversion = true,
		.shaderDrawParameters = true,
	};

	// Create a SSOT for these Vulkan 1.2 features, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan12Features supportedFeats12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = nullptr,
		.samplerMirrorClampToEdge = _vulkan12NoExtFeatures.samplerMirrorClampToEdge,
		.drawIndirectCount = _vulkan12NoExtFeatures.drawIndirectCount,
		.storageBuffer8BitAccess = true,
		.uniformAndStorageBuffer8BitAccess = true,
		.storagePushConstant8 = true,
		// NATIVELY false on current Metal (previously, do not
		// re-attempt): Metal's entire 64-bit atomic surface is void-returning UNSIGNED
		// min/max on device memory (MSL spec 6.16.4.6 Table 6.28; Apple9). The Feature
		// Set Tables' "full set of 64-bit atomic operations ... starting with Apple9"
		// footnote means that min/max set on all PLATFORMS, not the full op list — the
		// frontend rejects ulong for load/store/exchange/CAS/fetch-arith builtins, and
		// the toolchain has no capability macro that could ever enable them. The
		// converter still lowers the unused-result unsigned min/max shape for shaders
		// that arrive despite this bit being false (supports_device_atomic64_min_max).
		// MVK_CONFIG_EMULATE_INT64_ATOMICS instead lowers the FULL op set through a
		// device-owned 32-bit-CAS lock table (internal architecture,
		// Phase-0-proven; Apple7+ for solid simd_ballot; MVK_XCODE_16 for residency set,
		// snapshotted once into _emulatesInt64Atomics in initFeatures()). Threadgroup
		// 64-bit atomics have no emulation — shaderSharedInt64Atomics stays false.
		.shaderBufferInt64Atomics = _emulatesInt64Atomics,
		.shaderSharedInt64Atomics = false,
		.shaderFloat16 = true,
		.shaderInt8 = true,
		.descriptorIndexing = _vulkan12NoExtFeatures.descriptorIndexing,
		.shaderInputAttachmentArrayDynamicIndexing = _metalFeatures.arrayOfTextures,
		.shaderUniformTexelBufferArrayDynamicIndexing = _metalFeatures.arrayOfTextures,
		.shaderStorageTexelBufferArrayDynamicIndexing = _metalFeatures.arrayOfTextures,
		.shaderUniformBufferArrayNonUniformIndexing = true,
		.shaderSampledImageArrayNonUniformIndexing = _metalFeatures.arrayOfTextures && _metalFeatures.arrayOfSamplers,
		.shaderStorageBufferArrayNonUniformIndexing = true,
		.shaderStorageImageArrayNonUniformIndexing = _metalFeatures.arrayOfTextures,
		.shaderInputAttachmentArrayNonUniformIndexing = _metalFeatures.arrayOfTextures,
		.shaderUniformTexelBufferArrayNonUniformIndexing = _metalFeatures.arrayOfTextures,
		.shaderStorageTexelBufferArrayNonUniformIndexing = _metalFeatures.arrayOfTextures,
		.descriptorBindingUniformBufferUpdateAfterBind = true,
		.descriptorBindingSampledImageUpdateAfterBind = true,
		.descriptorBindingStorageImageUpdateAfterBind = true,
		.descriptorBindingStorageBufferUpdateAfterBind = true,
		.descriptorBindingUniformTexelBufferUpdateAfterBind = true,
		.descriptorBindingStorageTexelBufferUpdateAfterBind = true,
		.descriptorBindingUpdateUnusedWhilePending = true,
		.descriptorBindingPartiallyBound = true,
		.descriptorBindingVariableDescriptorCount = true,
		.runtimeDescriptorArray = true,
		.samplerFilterMinmax = _vulkan12NoExtFeatures.samplerFilterMinmax,
		.scalarBlockLayout = true,
		.imagelessFramebuffer = true,
		.uniformBufferStandardLayout = true,
		.shaderSubgroupExtendedTypes = _metalFeatures.simdPermute || _metalFeatures.quadPermute,
		.separateDepthStencilLayouts = true,
		.hostQueryReset = true,
		.timelineSemaphore = true,
		.bufferDeviceAddress = mvkSupportsBufferDeviceAddress(),
		.bufferDeviceAddressCaptureReplay = false,
		.bufferDeviceAddressMultiDevice = false,
		.vulkanMemoryModel = true,
		.vulkanMemoryModelDeviceScope = true,
		.vulkanMemoryModelAvailabilityVisibilityChains = false,
		.shaderOutputViewportIndex = _vulkan12NoExtFeatures.shaderOutputViewportIndex,
		.shaderOutputLayer = _vulkan12NoExtFeatures.shaderOutputLayer,
		.subgroupBroadcastDynamicId = _vulkan12NoExtFeatures.subgroupBroadcastDynamicId,
	};

	// Create a SSOT for these Vulkan 1.3 features, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan13Features supportedFeats13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.pNext = nullptr,
		.robustImageAccess = true, // NOTE: Required by spec, not fully supported by non-Apple GPUs.
		.inlineUniformBlock = true,
		.descriptorBindingInlineUniformBlockUpdateAfterBind = true,
		.pipelineCreationCacheControl = true,
		.privateData = true,
		.shaderDemoteToHelperInvocation = true,
		.shaderTerminateInvocation = true,
		.subgroupSizeControl = _metalFeatures.simdPermute || _metalFeatures.quadPermute,
		.computeFullSubgroups = _metalFeatures.simdPermute || _metalFeatures.quadPermute,
		.synchronization2 = true,
		.textureCompressionASTC_HDR = _metalFeatures.astcHDRTextures,
		.shaderZeroInitializeWorkgroupMemory = true,
		.dynamicRendering = true,
		.shaderIntegerDotProduct = true,
		.maintenance4 = true,
	};

	// Create a SSOT for these Vulkan 1.4 features, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan14Features supportedFeats14 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
		.pNext = nullptr,
		.globalPriorityQuery = true,
		.shaderSubgroupRotate = _metalFeatures.simdPermute || _metalFeatures.quadPermute,
		.shaderSubgroupRotateClustered = _metalFeatures.simdPermute || _metalFeatures.quadPermute,
		.shaderFloatControls2 = true,
		.shaderExpectAssume = true,
		.rectangularLines = false,
		.bresenhamLines = true,
		.smoothLines = false,
		.stippledRectangularLines = false,
		.stippledBresenhamLines = false,
		.stippledSmoothLines = false,
		.vertexAttributeInstanceRateDivisor = true,
		.vertexAttributeInstanceRateZeroDivisor = true,
		.indexTypeUint8 = true,
		.dynamicRenderingLocalRead = true,
		.maintenance5 = true,
		.maintenance6 = true,
		.pipelineProtectedAccess = false,	// Required only if VkPhysicalDeviceVulkan11Features::protectedMemory is enabled
		.pipelineRobustness = true,
		.hostImageCopy = true,
		.pushDescriptor = _vulkan14NoExtFeatures.pushDescriptor,
	};

	features->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	features->features = _features;
	for (auto* next = (VkBaseOutStructure*)features->pNext; next; next = next->pNext) {
		switch ((uint32_t)next->sType) {
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
				// Copy from supportedFeats11, but keep pNext as is.
				auto* pFeats11 = (VkPhysicalDeviceVulkan11Features*)next;
				supportedFeats11.pNext = pFeats11->pNext;
				*pFeats11 = supportedFeats11;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
				// Copy from supportedFeats12, but keep pNext as is.
				auto* pFeats12 = (VkPhysicalDeviceVulkan12Features*)next;
				supportedFeats12.pNext = pFeats12->pNext;
				*pFeats12 = supportedFeats12;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
				// Copy from supportedFeats13, but keep pNext as is.
				auto* pFeats13 = (VkPhysicalDeviceVulkan13Features*)next;
				supportedFeats13.pNext = pFeats13->pNext;
				*pFeats13 = supportedFeats13;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: {
				// Copy from supportedFeats14, but keep pNext as is.
				auto* pFeats14 = (VkPhysicalDeviceVulkan14Features*)next;
				supportedFeats14.pNext = pFeats14->pNext;
				*pFeats14 = supportedFeats14;
				break;
			}

			// For consistency and ease of admin, keep the following list in the same order as in MVKDeviceFeatureStructs.def
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
				auto* storageFeatures = (VkPhysicalDevice16BitStorageFeatures*)next;
				storageFeatures->storageBuffer16BitAccess = supportedFeats11.storageBuffer16BitAccess;
				storageFeatures->uniformAndStorageBuffer16BitAccess = supportedFeats11.uniformAndStorageBuffer16BitAccess;
				storageFeatures->storagePushConstant16 = supportedFeats11.storagePushConstant16;
				storageFeatures->storageInputOutput16 = supportedFeats11.storageInputOutput16;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
				auto* storageFeatures = (VkPhysicalDevice8BitStorageFeatures*)next;
				storageFeatures->storageBuffer8BitAccess = supportedFeats12.storagePushConstant8;
				storageFeatures->uniformAndStorageBuffer8BitAccess = supportedFeats12.storagePushConstant8;
				storageFeatures->storagePushConstant8 = supportedFeats12.storagePushConstant8;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: {
				auto* accStructFeatures = (VkPhysicalDeviceAccelerationStructureFeaturesKHR*)next;
				accStructFeatures->accelerationStructure = _metalFeatures.accelerationStructures;
				accStructFeatures->accelerationStructureCaptureReplay = false;
				accStructFeatures->accelerationStructureIndirectBuild = false;
				accStructFeatures->accelerationStructureHostCommands = false;
				accStructFeatures->descriptorBindingAccelerationStructureUpdateAfterBind = _metalFeatures.accelerationStructures;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: {
				auto* rayQueryFeatures = (VkPhysicalDeviceRayQueryFeaturesKHR*)next;
				rayQueryFeatures->rayQuery = _metalFeatures.accelerationStructures;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR: {
				auto* rayTracingMaint1Features = (VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR*)next;
				rayTracingMaint1Features->rayTracingMaintenance1 = _metalFeatures.accelerationStructures;
				rayTracingMaint1Features->rayTracingPipelineTraceRaysIndirect2 =
					_metalFeatures.accelerationStructures && getMVKConfig().enableRayTracingPipeline;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR: {
				auto* rayTracingPipelineFeatures = (VkPhysicalDeviceRayTracingPipelineFeaturesKHR*)next;
				bool rtPipelineSupported = _metalFeatures.accelerationStructures && getMVKConfig().enableRayTracingPipeline;
				rayTracingPipelineFeatures->rayTracingPipeline = rtPipelineSupported;
				rayTracingPipelineFeatures->rayTracingPipelineShaderGroupHandleCaptureReplay = false;
				rayTracingPipelineFeatures->rayTracingPipelineShaderGroupHandleCaptureReplayMixed = false;
				rayTracingPipelineFeatures->rayTracingPipelineTraceRaysIndirect = rtPipelineSupported;
				rayTracingPipelineFeatures->rayTraversalPrimitiveCulling = rtPipelineSupported;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT: {
				auto* bufferDeviceAddressFeatures = (VkPhysicalDeviceBufferDeviceAddressFeatures*)next;
				bufferDeviceAddressFeatures->bufferDeviceAddress = supportedFeats12.bufferDeviceAddress;
				bufferDeviceAddressFeatures->bufferDeviceAddressCaptureReplay = supportedFeats12.bufferDeviceAddressCaptureReplay;
				bufferDeviceAddressFeatures->bufferDeviceAddressMultiDevice = supportedFeats12.bufferDeviceAddressMultiDevice;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
				auto* pDescIdxFeatures = (VkPhysicalDeviceDescriptorIndexingFeatures*)next;
				pDescIdxFeatures->shaderInputAttachmentArrayDynamicIndexing = supportedFeats12.shaderInputAttachmentArrayDynamicIndexing;
				pDescIdxFeatures->shaderUniformTexelBufferArrayDynamicIndexing = supportedFeats12.shaderUniformTexelBufferArrayDynamicIndexing;
				pDescIdxFeatures->shaderStorageTexelBufferArrayDynamicIndexing = supportedFeats12.shaderStorageTexelBufferArrayDynamicIndexing;
				pDescIdxFeatures->shaderUniformBufferArrayNonUniformIndexing = supportedFeats12.shaderUniformBufferArrayNonUniformIndexing;
				pDescIdxFeatures->shaderSampledImageArrayNonUniformIndexing = supportedFeats12.shaderSampledImageArrayNonUniformIndexing;
				pDescIdxFeatures->shaderStorageBufferArrayNonUniformIndexing = supportedFeats12.shaderStorageBufferArrayNonUniformIndexing;
				pDescIdxFeatures->shaderStorageImageArrayNonUniformIndexing = supportedFeats12.shaderStorageImageArrayNonUniformIndexing;
				pDescIdxFeatures->shaderInputAttachmentArrayNonUniformIndexing = supportedFeats12.shaderInputAttachmentArrayNonUniformIndexing;
				pDescIdxFeatures->shaderUniformTexelBufferArrayNonUniformIndexing = supportedFeats12.shaderUniformTexelBufferArrayNonUniformIndexing;
				pDescIdxFeatures->shaderStorageTexelBufferArrayNonUniformIndexing = supportedFeats12.shaderStorageTexelBufferArrayNonUniformIndexing;
				pDescIdxFeatures->descriptorBindingUniformBufferUpdateAfterBind = supportedFeats12.descriptorBindingUniformBufferUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingSampledImageUpdateAfterBind = supportedFeats12.descriptorBindingSampledImageUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingStorageImageUpdateAfterBind = supportedFeats12.descriptorBindingStorageImageUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingStorageBufferUpdateAfterBind = supportedFeats12.descriptorBindingStorageBufferUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingUniformTexelBufferUpdateAfterBind = supportedFeats12.descriptorBindingUniformTexelBufferUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingStorageTexelBufferUpdateAfterBind = supportedFeats12.descriptorBindingStorageTexelBufferUpdateAfterBind;
				pDescIdxFeatures->descriptorBindingUpdateUnusedWhilePending = supportedFeats12.descriptorBindingUpdateUnusedWhilePending;
				pDescIdxFeatures->descriptorBindingPartiallyBound = supportedFeats12.descriptorBindingPartiallyBound;
				pDescIdxFeatures->descriptorBindingVariableDescriptorCount = supportedFeats12.descriptorBindingVariableDescriptorCount;
				pDescIdxFeatures->runtimeDescriptorArray = supportedFeats12.runtimeDescriptorArray;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: {
				auto* dynamicRenderingFeatures = (VkPhysicalDeviceDynamicRenderingFeatures*)next;
				dynamicRenderingFeatures->dynamicRendering = supportedFeats13.dynamicRendering;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES: {
				auto* dynamicRenderingLocalReadFeatures = (VkPhysicalDeviceDynamicRenderingLocalReadFeatures*)next;
				dynamicRenderingLocalReadFeatures->dynamicRenderingLocalRead = supportedFeats14.dynamicRenderingLocalRead;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES: {
				auto* globalPriorityFeatures = (VkPhysicalDeviceGlobalPriorityQueryFeatures*)next;
				globalPriorityFeatures->globalPriorityQuery = supportedFeats14.globalPriorityQuery;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES: {
				auto* hostImageCopyFeatures = (VkPhysicalDeviceHostImageCopyFeatures*)next;
				hostImageCopyFeatures->hostImageCopy = supportedFeats14.hostImageCopy;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES: {
				auto* hostQueryResetFeatures = (VkPhysicalDeviceHostQueryResetFeatures*)next;
				hostQueryResetFeatures->hostQueryReset = supportedFeats12.hostQueryReset;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES: {
				auto* imagelessFramebufferFeatures = (VkPhysicalDeviceImagelessFramebufferFeatures*)next;
				imagelessFramebufferFeatures->imagelessFramebuffer = supportedFeats12.imagelessFramebuffer;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES: {
				auto *imageRobustnessFeatures = (VkPhysicalDeviceImageRobustnessFeatures*)next;
				imageRobustnessFeatures->robustImageAccess = supportedFeats13.robustImageAccess;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES: {
				auto* indexTypeUint8Features = (VkPhysicalDeviceIndexTypeUint8Features*)next;
				indexTypeUint8Features->indexTypeUint8 = supportedFeats14.indexTypeUint8;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES: {
				auto* inlineUniformBlockFeatures = (VkPhysicalDeviceInlineUniformBlockFeatures*)next;
				inlineUniformBlockFeatures->inlineUniformBlock = supportedFeats13.inlineUniformBlock;
				inlineUniformBlockFeatures->descriptorBindingInlineUniformBlockUpdateAfterBind = supportedFeats13.descriptorBindingInlineUniformBlockUpdateAfterBind;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES: {
				auto* lineRasterizationFeatures = (VkPhysicalDeviceLineRasterizationFeatures*)next;
				lineRasterizationFeatures->rectangularLines = supportedFeats14.rectangularLines;
				lineRasterizationFeatures->bresenhamLines = supportedFeats14.bresenhamLines;
				lineRasterizationFeatures->smoothLines = supportedFeats14.smoothLines;
				lineRasterizationFeatures->stippledRectangularLines = supportedFeats14.stippledRectangularLines;
				lineRasterizationFeatures->stippledBresenhamLines = supportedFeats14.stippledBresenhamLines;
				lineRasterizationFeatures->stippledSmoothLines = supportedFeats14.stippledSmoothLines;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: {
				auto* maintenace4Features = (VkPhysicalDeviceMaintenance4Features*)next;
				maintenace4Features->maintenance4 = supportedFeats13.maintenance4;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES: {
				auto* maintenance5Features = (VkPhysicalDeviceMaintenance5Features*)next;
				maintenance5Features->maintenance5 = supportedFeats14.maintenance5;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES: {
				auto* maintenance6Features = (VkPhysicalDeviceMaintenance6Features*)next;
				maintenance6Features->maintenance6 = supportedFeats14.maintenance6;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
				auto* multiviewFeatures = (VkPhysicalDeviceMultiviewFeatures*)next;
				multiviewFeatures->multiview = supportedFeats11.multiview;
				multiviewFeatures->multiviewGeometryShader = supportedFeats11.multiviewGeometryShader;
				multiviewFeatures->multiviewTessellationShader = supportedFeats11.multiviewTessellationShader;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES: {
				auto* pipelineCreationCacheControlFeatures = (VkPhysicalDevicePipelineCreationCacheControlFeatures*)next;
				pipelineCreationCacheControlFeatures->pipelineCreationCacheControl = supportedFeats13.pipelineCreationCacheControl;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES: {
				auto* pipelineProtectedAccessFeatures = (VkPhysicalDevicePipelineProtectedAccessFeatures*)next;
				pipelineProtectedAccessFeatures->pipelineProtectedAccess = supportedFeats14.pipelineProtectedAccess;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES: {
				auto* pipelineRobustnessFeatures = (VkPhysicalDevicePipelineRobustnessFeatures*)next;
				pipelineRobustnessFeatures->pipelineRobustness = supportedFeats14.pipelineRobustness;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES: {
				auto* privateDataFeatures = (VkPhysicalDevicePrivateDataFeatures*)next;
				privateDataFeatures->privateData = supportedFeats13.privateData;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES: {
				auto* protectedMemFeatures = (VkPhysicalDeviceProtectedMemoryFeatures*)next;
				protectedMemFeatures->protectedMemory = supportedFeats11.protectedMemory;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES: {
				auto* samplerYcbcrConvFeatures = (VkPhysicalDeviceSamplerYcbcrConversionFeatures*)next;
				samplerYcbcrConvFeatures->samplerYcbcrConversion = supportedFeats11.samplerYcbcrConversion;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES: {
				auto* scalarLayoutFeatures = (VkPhysicalDeviceScalarBlockLayoutFeatures*)next;
				scalarLayoutFeatures->scalarBlockLayout = supportedFeats12.scalarBlockLayout;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES: {
				auto* separateDepthStencilLayoutsFeatures = (VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures*)next;
				separateDepthStencilLayoutsFeatures->separateDepthStencilLayouts = supportedFeats12.separateDepthStencilLayouts;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
				auto* i64Features = (VkPhysicalDeviceShaderAtomicInt64Features*)next;
				i64Features->shaderBufferInt64Atomics = supportedFeats12.shaderBufferInt64Atomics;
				i64Features->shaderSharedInt64Atomics = supportedFeats12.shaderSharedInt64Atomics;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES: {
				auto* demoteFeatures = (VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*)next;
				demoteFeatures->shaderDemoteToHelperInvocation = supportedFeats13.shaderDemoteToHelperInvocation;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: {
				auto* shaderDrawParamsFeatures = (VkPhysicalDeviceShaderDrawParametersFeatures*)next;
				shaderDrawParamsFeatures->shaderDrawParameters = supportedFeats11.shaderDrawParameters;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES: {
				auto* shaderExpectAssumeFeatures = (VkPhysicalDeviceShaderExpectAssumeFeatures*)next;
				shaderExpectAssumeFeatures->shaderExpectAssume = supportedFeats14.shaderExpectAssume;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES: {
				auto* shaderFloatControl2Features = (VkPhysicalDeviceShaderFloatControls2Features*)next;
				shaderFloatControl2Features->shaderFloatControls2 = supportedFeats14.shaderFloatControls2;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
				auto* f16Features = (VkPhysicalDeviceShaderFloat16Int8Features*)next;
				f16Features->shaderFloat16 = supportedFeats12.shaderFloat16;
				f16Features->shaderInt8 = supportedFeats12.shaderInt8;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
				auto* shaderIntDotFeatures = (VkPhysicalDeviceShaderIntegerDotProductFeatures*)next;
				shaderIntDotFeatures->shaderIntegerDotProduct = supportedFeats13.shaderIntegerDotProduct;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES: {
				auto* shaderSGTypesFeatures = (VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*)next;
				shaderSGTypesFeatures->shaderSubgroupExtendedTypes = supportedFeats12.shaderSubgroupExtendedTypes;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES: {
				auto* shaderSGRotateFeatures = (VkPhysicalDeviceShaderSubgroupRotateFeatures*)next;
				shaderSGRotateFeatures->shaderSubgroupRotate = supportedFeats14.shaderSubgroupRotate;
				shaderSGRotateFeatures->shaderSubgroupRotateClustered = supportedFeats14.shaderSubgroupRotateClustered;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES: {
				auto* terminateFeatures = (VkPhysicalDeviceShaderTerminateInvocationFeatures*)next;
				terminateFeatures->shaderTerminateInvocation = supportedFeats13.shaderTerminateInvocation;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
				auto* subgroupSizeFeatures = (VkPhysicalDeviceSubgroupSizeControlFeatures*)next;
				subgroupSizeFeatures->subgroupSizeControl = supportedFeats13.subgroupSizeControl;
				subgroupSizeFeatures->computeFullSubgroups = supportedFeats13.computeFullSubgroups;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
				auto* synch2Features = (VkPhysicalDeviceSynchronization2Features*)next;
				synch2Features->synchronization2 = supportedFeats13.synchronization2;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES: {
				auto* astcHDRFeatures = (VkPhysicalDeviceTextureCompressionASTCHDRFeatures*)next;
				astcHDRFeatures->textureCompressionASTC_HDR = supportedFeats13.textureCompressionASTC_HDR;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
				auto* timelineSem4Features = (VkPhysicalDeviceTimelineSemaphoreFeatures*)next;
				timelineSem4Features->timelineSemaphore = supportedFeats12.timelineSemaphore;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES: {
				auto* uboLayoutFeatures = (VkPhysicalDeviceUniformBufferStandardLayoutFeatures*)next;
				uboLayoutFeatures->uniformBufferStandardLayout = supportedFeats12.uniformBufferStandardLayout;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTER_FEATURES: {
				auto* varPtrFeatures = (VkPhysicalDeviceVariablePointerFeatures*)next;
				varPtrFeatures->variablePointersStorageBuffer = supportedFeats11.variablePointersStorageBuffer;
				varPtrFeatures->variablePointers = supportedFeats11.variablePointers;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES: {
				auto* divisorFeatures = (VkPhysicalDeviceVertexAttributeDivisorFeatures*)next;
				divisorFeatures->vertexAttributeInstanceRateDivisor = supportedFeats14.vertexAttributeInstanceRateDivisor;
				divisorFeatures->vertexAttributeInstanceRateZeroDivisor = supportedFeats14.vertexAttributeInstanceRateZeroDivisor;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
				auto* vmmFeatures = (VkPhysicalDeviceVulkanMemoryModelFeatures*)next;
				vmmFeatures->vulkanMemoryModel = supportedFeats12.vulkanMemoryModel;
				vmmFeatures->vulkanMemoryModelDeviceScope = supportedFeats12.vulkanMemoryModelDeviceScope;
				vmmFeatures->vulkanMemoryModelAvailabilityVisibilityChains = supportedFeats12.vulkanMemoryModelAvailabilityVisibilityChains;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES: {
				auto* zeroInitWorkgroupMemFeatures = (VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures*)next;
				zeroInitWorkgroupMemFeatures->shaderZeroInitializeWorkgroupMemory = supportedFeats13.shaderZeroInitializeWorkgroupMemory;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR: {
				auto* barycentricFeatures = (VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR*)next;
				barycentricFeatures->fragmentShaderBarycentric = supportsFragmentShaderBarycentric();
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR: {
				auto* maintenance7Features = (VkPhysicalDeviceMaintenance7FeaturesKHR*)next;
				maintenance7Features->maintenance7 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR: {
				auto* maintenance8Features = (VkPhysicalDeviceMaintenance8FeaturesKHR*)next;
				maintenance8Features->maintenance8 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR: {
				auto* maintenance9Features = (VkPhysicalDeviceMaintenance9FeaturesKHR*)next;
				maintenance9Features->maintenance9 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR: {
				auto* portabilityFeatures = (VkPhysicalDevicePortabilitySubsetFeaturesKHR*)next;
				portabilityFeatures->constantAlphaColorBlendFactors = true;
				portabilityFeatures->events = true;
				portabilityFeatures->imageViewFormatReinterpretation = true;
				portabilityFeatures->imageViewFormatSwizzle = true;
				portabilityFeatures->imageView2DOn3DImage = _metalFeatures.placementHeaps;
				portabilityFeatures->multisampleArrayImage = _metalFeatures.multisampleArrayTextures;
				portabilityFeatures->mutableComparisonSamplers = _metalFeatures.depthSampleCompare;
				portabilityFeatures->pointPolygons = false;
				portabilityFeatures->samplerMipLodBias = _metalFeatures.samplerMipLodBias || _emulatesSamplerLodBias;
				portabilityFeatures->separateStencilMaskRef = true;
				portabilityFeatures->shaderSampleRateInterpolationFunctions = _metalFeatures.pullModelInterpolation;
				portabilityFeatures->tessellationIsolines = false;
				portabilityFeatures->tessellationPointMode = false;
				portabilityFeatures->triangleFans = true;
				portabilityFeatures->vertexAttributeAccessBeyondStride = true;	// Costs additional buffers. Should make configuration switch.
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR: {
				auto* presentIdFeatures = (VkPhysicalDevicePresentIdFeaturesKHR*)next;
				presentIdFeatures->presentId = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR: {
				auto* presentId2Features = (VkPhysicalDevicePresentId2FeaturesKHR*)next;
				presentId2Features->presentId2 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR: {
				auto* presentWaitFeatures = (VkPhysicalDevicePresentWaitFeaturesKHR*)next;
				presentWaitFeatures->presentWait = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR: {
				auto* presentWait2Features = (VkPhysicalDevicePresentWait2FeaturesKHR*)next;
				presentWait2Features->presentWait2 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR: {
				auto* robustness2Features = (VkPhysicalDeviceRobustness2FeaturesKHR*)next;
				// back to upstream's two `false`s, byte for byte. Both bits were
				// implemented and advertised for ONE reader — vkd3d-proton, which requires
				// them at device creation — and that reader never reached the requirement: it fails a
				// stage earlier, at instance creation, and put that permanently out of scope by
				// decision.  `robustImageAccess2` is untouched and was never part of it.
				robustness2Features->robustBufferAccess2 = false;
				robustness2Features->robustImageAccess2 = _gpuCapabilities.isAppleGPU;
				robustness2Features->nullDescriptor = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR: {
				auto* shaderFmaFeatures = (VkPhysicalDeviceShaderFmaFeaturesKHR*)next;
				shaderFmaFeatures->shaderFmaFloat16 = true;
				shaderFmaFeatures->shaderFmaFloat32 = true;
				shaderFmaFeatures->shaderFmaFloat64 = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR: {
				auto* shaderReconvergenceFeatures = (VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*)next;
				shaderReconvergenceFeatures->shaderMaximalReconvergence = _metalFeatures.maximalReconvergence;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR: {
				auto* shaderQuadControlFeatures = (VkPhysicalDeviceShaderQuadControlFeaturesKHR*)next;
				shaderQuadControlFeatures->shaderQuadControl = _metalFeatures.quadControlFlow && _metalFeatures.quadPermute;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR: {
				auto* shaderRelaxedFeatures = (VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR*)next;
				shaderRelaxedFeatures->shaderRelaxedExtendedInstruction = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR: {
				auto* shaderSGUniformFeatures = (VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*)next;
				shaderSGUniformFeatures->shaderSubgroupUniformControlFlow = _metalFeatures.subgroupUniformControlFlow;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR: {
				auto* swapchainMaintenance1Features = (VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR*)next;
				swapchainMaintenance1Features->swapchainMaintenance1 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT: {
				auto* formatFeatures = (VkPhysicalDevice4444FormatsFeaturesEXT*)next;
				bool canSupport4444 = _metalFeatures.tileBasedDeferredRendering;
				formatFeatures->formatA4R4G4B4 = canSupport4444;
				formatFeatures->formatA4B4G4R4 = canSupport4444;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT: {
				auto* depthFeatures = (VkPhysicalDeviceDepthClipControlFeaturesEXT*)next;
				depthFeatures->depthClipControl = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT: {
				auto* extDynState = (VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*)next;
				extDynState->extendedDynamicState = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
				auto* extDynState2 = (VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*)next;
				extDynState2->extendedDynamicState2 = true;
				extDynState2->extendedDynamicState2LogicOp = false;
				extDynState2->extendedDynamicState2PatchControlPoints = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: {
				auto* extDynState3 = (VkPhysicalDeviceExtendedDynamicState3FeaturesEXT*)next;
				extDynState3->extendedDynamicState3TessellationDomainOrigin = false;
				extDynState3->extendedDynamicState3DepthClampEnable = true;
				extDynState3->extendedDynamicState3PolygonMode = true;
				extDynState3->extendedDynamicState3RasterizationSamples = false;
				extDynState3->extendedDynamicState3SampleMask = false;
				extDynState3->extendedDynamicState3AlphaToCoverageEnable = false;
				extDynState3->extendedDynamicState3AlphaToOneEnable = false;
				extDynState3->extendedDynamicState3LogicOpEnable = false;
				extDynState3->extendedDynamicState3ColorBlendEnable = false;
				extDynState3->extendedDynamicState3ColorBlendEquation = false;
				extDynState3->extendedDynamicState3ColorWriteMask = false;
				extDynState3->extendedDynamicState3RasterizationStream = false;
				extDynState3->extendedDynamicState3ConservativeRasterizationMode = false;
				extDynState3->extendedDynamicState3ExtraPrimitiveOverestimationSize = false;
				extDynState3->extendedDynamicState3DepthClipEnable = true;
				extDynState3->extendedDynamicState3SampleLocationsEnable = true;
				extDynState3->extendedDynamicState3ColorBlendAdvanced = false;
				extDynState3->extendedDynamicState3ProvokingVertexMode = getMVKConfig().useMetalPrivateAPI;
				extDynState3->extendedDynamicState3LineRasterizationMode = true;
				extDynState3->extendedDynamicState3LineStippleEnable = false;
				extDynState3->extendedDynamicState3DepthClipNegativeOneToOne = false;
				extDynState3->extendedDynamicState3ViewportWScalingEnable = false;
				extDynState3->extendedDynamicState3ViewportSwizzle = false;
				extDynState3->extendedDynamicState3CoverageToColorEnable = false;
				extDynState3->extendedDynamicState3CoverageToColorLocation = false;
				extDynState3->extendedDynamicState3CoverageModulationMode = false;
				extDynState3->extendedDynamicState3CoverageModulationTableEnable = false;
				extDynState3->extendedDynamicState3CoverageModulationTable = false;
				extDynState3->extendedDynamicState3CoverageReductionMode = false;
				extDynState3->extendedDynamicState3RepresentativeFragmentTestEnable = false;
				extDynState3->extendedDynamicState3ShadingRateImageEnable = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT: {
				auto* interlockFeatures = (VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT*)next;
				interlockFeatures->fragmentShaderSampleInterlock = _metalFeatures.rasterOrderGroups;
				interlockFeatures->fragmentShaderPixelInterlock = _metalFeatures.rasterOrderGroups;
				interlockFeatures->fragmentShaderShadingRateInterlock = false;    // Requires variable rate shading; not supported yet in Metal
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT: {
				auto* extFeatures = (VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*)next;
				extFeatures->image2DViewOf3D = _metalFeatures.placementHeaps;
				extFeatures->sampler2DViewOf3D = _metalFeatures.placementHeaps;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT: {
				auto* minLodFeatures = (VkPhysicalDeviceImageViewMinLodFeaturesEXT*)next;
				minLodFeatures->minLod = _metalFeatures.textureViewMinLOD;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_DITHERING_FEATURES_EXT: {
				auto* legacyDitheringFeatures = (VkPhysicalDeviceLegacyDitheringFeaturesEXT*)next;
				legacyDitheringFeatures->legacyDithering = getMVKConfig().useMetalPrivateAPI;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT: {
				auto* nonSeamlessFeatures = (VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*)next;
				nonSeamlessFeatures->nonSeamlessCubeMap = getMVKConfig().useMetalPrivateAPI;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: {
				auto* listRestartFeatures = (VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*)next;
				listRestartFeatures->primitiveTopologyListRestart = getMVKConfig().useMetalPrivateAPI;
				listRestartFeatures->primitiveTopologyPatchListRestart = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: {
				auto* provokingVertexFeatures = (VkPhysicalDeviceProvokingVertexFeaturesEXT*)next;
				provokingVertexFeatures->provokingVertexLast = getMVKConfig().useMetalPrivateAPI;
				provokingVertexFeatures->transformFeedbackPreservesProvokingVertex = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
				auto* atomicFloatFeatures = (VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*)next;
				bool atomicFloatEnabled = _metalFeatures.mslVersion >= 30000;	// decimal, = make_msl_version(3, 0); the leading-zero literal here was octal (12288)
				atomicFloatFeatures->shaderBufferFloat32Atomics = atomicFloatEnabled;
				atomicFloatFeatures->shaderBufferFloat32AtomicAdd = atomicFloatEnabled;
				atomicFloatFeatures->shaderBufferFloat64Atomics = false;
				atomicFloatFeatures->shaderBufferFloat64AtomicAdd = false;
				atomicFloatFeatures->shaderSharedFloat32Atomics = atomicFloatEnabled;
				// Metal defines __HAVE_ATOMIC_THREADGROUP_FLOAT__ only for MSL 4.1 (metal_config `__METAL_VERSION__ == 410`); the converter lowers shared float load/store/exchange ("shaderSharedFloat32Atomics") by uint bitcast, but not
				// "32-bit floating-point add atomic operations on shared and payload memory" (VkPhysicalDeviceShaderAtomicFloatFeaturesEXT). 40100 = make_msl_version(4, 1), decimal (as `30000` above is, since ).
				atomicFloatFeatures->shaderSharedFloat32AtomicAdd = _metalFeatures.mslVersion >= 40100;
				atomicFloatFeatures->shaderSharedFloat64Atomics = false;
				atomicFloatFeatures->shaderSharedFloat64AtomicAdd = false;
				atomicFloatFeatures->shaderImageFloat32Atomics = false;
				atomicFloatFeatures->shaderImageFloat32AtomicAdd = false;
				atomicFloatFeatures->sparseImageFloat32Atomics = false;
				atomicFloatFeatures->sparseImageFloat32AtomicAdd = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT: {
				auto* texelBuffAlignFeatures = (VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*)next;
				texelBuffAlignFeatures->texelBufferAlignment = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT: {
				// Transform feedback: tier A emulates stream-out by running the last pre-raster stage as
				// compute and storing the Xfb-decorated outputs to the bound capture buffers.
				// geometryStreams: multi-stream GS SO on the mesh substrate — the
				// rasterization stream's markers drive the mesh outputs, other streams store
				// capture records directly at their emit sites (points-only class, matching
				// transformFeedbackStreamsLinesTriangles = false).
				auto* xfbFeatures = (VkPhysicalDeviceTransformFeedbackFeaturesEXT*)next;
				xfbFeatures->transformFeedback = true;
				xfbFeatures->geometryStreams = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT: {
				// Mesh shader (VK_EXT_mesh_shader): mesh pipelines ride the Metal mesh-shader substrate;
				// the task stage is the Metal object stage. meshShader, taskShader
				// (both keyed on the MSL-4.0/M3 gate, like geometryShader). meshShaderQueries
				// stays false (Metal has no mesh pipeline statistics). multiviewMeshShader and
				// primitiveFragmentShadingRateMeshShader stay false (multiview/VRS not exposed for mesh).
				auto* meshFeatures = (VkPhysicalDeviceMeshShaderFeaturesEXT*)next;
				const bool meshSupported = supportsMeshShaders();
				meshFeatures->taskShader = meshSupported;
				meshFeatures->meshShader = meshSupported;
				meshFeatures->multiviewMeshShader = false;
				meshFeatures->primitiveFragmentShadingRateMeshShader = false;
				meshFeatures->meshShaderQueries = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_NV: {
				// VK_NV_mesh_shader is advertised strictly for NVIDIA Turing+ capability probes
				// when spoofVendorID == 0x10de && spoofDriverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
				// zero NV mesh features deterministically so apps fall back to VK_EXT_mesh_shader.
				auto* nvMeshFeatures = (VkPhysicalDeviceMeshShaderFeaturesNV*)next;
				nvMeshFeatures->taskShader = VK_FALSE;
				nvMeshFeatures->meshShader = VK_FALSE;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_FUNCTIONS_2_FEATURES_INTEL: {
				auto* shaderIntFuncsFeatures = (VkPhysicalDeviceShaderIntegerFunctions2FeaturesINTEL*)next;
				shaderIntFuncsFeatures->shaderIntegerFunctions2 = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT: {
				auto* dbFeatures = (VkPhysicalDeviceDescriptorBufferFeaturesEXT*)next;
				const bool supported = supportsDescriptorBuffer();
				dbFeatures->descriptorBuffer = supported ? VK_TRUE : VK_FALSE;
				dbFeatures->descriptorBufferCaptureReplay = VK_FALSE;
				dbFeatures->descriptorBufferImageLayoutIgnored = supported ? VK_TRUE : VK_FALSE;
				dbFeatures->descriptorBufferPushDescriptors = supported ? VK_TRUE : VK_FALSE;
				break;
			}
			default:
				break;
		}
	}
}

void MVKPhysicalDevice::getProperties(VkPhysicalDeviceProperties* properties) {
	updateTimestampPeriod();
	*properties = _properties;

	// Apply the reported-identity overrides last, and only to the copy handed to the app.
	// _properties keeps the real IDs, which is what MoltenVK's own vendor-dependent
	// behaviour and the pipeline cache UUID key off. See MVK_CONFIG_SPOOF_VENDOR_ID.
	auto& cfg = getMVKConfig();
	if (cfg.spoofVendorID)      { properties->vendorID = cfg.spoofVendorID; }
	if (cfg.spoofDeviceID)      { properties->deviceID = cfg.spoofDeviceID; }
	if (cfg.spoofDriverVersion) { properties->driverVersion = cfg.spoofDriverVersion; }
	if (cfg.spoofDeviceName && *cfg.spoofDeviceName) {
		strlcpy(properties->deviceName, cfg.spoofDeviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
	}
}

void MVKPhysicalDevice::getProperties(VkPhysicalDeviceProperties2* properties) {

	MVKDiagLogPNextChain("vkGetPhysicalDeviceProperties2", properties->pNext);

	properties->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
	getProperties(&properties->properties);

	if ( !properties->pNext ) { return; }

	uint32_t uintMax = std::numeric_limits<uint32_t>::max();
	const MVKDescriptorCapacity cap = getDescriptorCapacity();

	// Create a SSOT for these Vulkan 1.1 properties, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan11Properties supportedProps11;
	supportedProps11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
	supportedProps11.pNext = nullptr;
	populateDeviceIDProperties(&supportedProps11);
	populateSubgroupProperties(&supportedProps11);
	supportedProps11.pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
	supportedProps11.maxMultiviewViewCount = 32;
	supportedProps11.maxMultiviewInstanceIndex = canUseInstancingForMultiview() ? uintMax / 32 : uintMax;
	supportedProps11.protectedNoFault = false;
	supportedProps11.maxPerSetDescriptors = cap.perSetDescriptors;
	supportedProps11.maxMemoryAllocationSize = _metalFeatures.maxMTLBufferSize;

	// Override the reported subgroup stage mask. Metal offers SIMD-group functions only in
	// fragment and kernel functions, so MoltenVK legitimately reports a narrower set than a
	// desktop GPU. Apps that require subgroup ops in, say, the vertex stage may refuse the
	// device outright. See MVK_CONFIG_SPOOF_SUBGROUP_STAGES — this claims support MoltenVK
	// cannot actually deliver, so shaders using subgroup ops in those stages may fail to
	// compile. Diagnostic/compatibility use only.
	if (getMVKConfig().spoofSubgroupStages) {
		supportedProps11.subgroupSupportedStages = (VkShaderStageFlags)getMVKConfig().spoofSubgroupStages;
	}

	// Create a SSOT for these Vulkan 1.2 properties, which can be queried via two mechanisms here.
	bool isTier2 = isTier2MetalArgumentBuffers();
	static constexpr VkConformanceVersion testedCTSVer = { 1, 4, 4, 0 };	// Latest version of CTS used to test
	VkPhysicalDeviceVulkan12Properties supportedProps12;
	supportedProps12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
	supportedProps12.pNext = nullptr;
	// See MVK_CONFIG_SPOOF_DRIVER_ID — for apps that gate on a known driverID.
	supportedProps12.driverID = (getMVKConfig().spoofDriverID
								 ? (VkDriverId)getMVKConfig().spoofDriverID
								 : VK_DRIVER_ID_MOLTENVK);
	strcpy(supportedProps12.driverName, MVK_DRIVER_NAME);
	strcpy(supportedProps12.driverInfo, MVK_DRIVER_INFO);
	supportedProps12.conformanceVersion = testedCTSVer;
	supportedProps12.denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
	supportedProps12.roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
	supportedProps12.shaderSignedZeroInfNanPreserveFloat16 = true;
	supportedProps12.shaderSignedZeroInfNanPreserveFloat32 = true;
	supportedProps12.shaderSignedZeroInfNanPreserveFloat64 = false;
	supportedProps12.shaderDenormPreserveFloat16 = false;
	supportedProps12.shaderDenormPreserveFloat32 = false;
	supportedProps12.shaderDenormPreserveFloat64 = false;
	supportedProps12.shaderDenormFlushToZeroFloat16 = false;
	supportedProps12.shaderDenormFlushToZeroFloat32 = false;
	supportedProps12.shaderDenormFlushToZeroFloat64 = false;
	supportedProps12.shaderRoundingModeRTEFloat16 = true;
	supportedProps12.shaderRoundingModeRTEFloat32 = true;
	supportedProps12.shaderRoundingModeRTEFloat64 = false;
	supportedProps12.shaderRoundingModeRTZFloat16 = false;
	supportedProps12.shaderRoundingModeRTZFloat32 = false;
	supportedProps12.shaderRoundingModeRTZFloat64 = false;
	supportedProps12.maxUpdateAfterBindDescriptorsInAllPools				= kMVKUndefinedLargeUInt32;
	supportedProps12.shaderUniformBufferArrayNonUniformIndexingNative		= false;
	supportedProps12.shaderSampledImageArrayNonUniformIndexingNative		= _metalFeatures.arrayOfTextures && _metalFeatures.arrayOfSamplers;
	supportedProps12.shaderStorageBufferArrayNonUniformIndexingNative		= false;
	supportedProps12.shaderStorageImageArrayNonUniformIndexingNative		= _metalFeatures.arrayOfTextures;
	supportedProps12.shaderInputAttachmentArrayNonUniformIndexingNative		= _metalFeatures.arrayOfTextures;
	supportedProps12.robustBufferAccessUpdateAfterBind						= _features.robustBufferAccess;
	supportedProps12.quadDivergentImplicitLod								= false;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindSamplers			= isTier2 ? cap.argumentBuffer.samplers : _properties.limits.maxPerStageDescriptorSamplers;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindUniformBuffers		= isTier2 ? cap.argumentBuffer.uniformBuffers : _properties.limits.maxPerStageDescriptorUniformBuffers;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindStorageBuffers		= isTier2 ? cap.argumentBuffer.storageBuffers : _properties.limits.maxPerStageDescriptorStorageBuffers;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindSampledImages		= isTier2 ? cap.argumentBuffer.sampledImages : _properties.limits.maxPerStageDescriptorSampledImages;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindStorageImages		= isTier2 ? cap.argumentBuffer.storageImages : _properties.limits.maxPerStageDescriptorStorageImages;
	supportedProps12.maxPerStageDescriptorUpdateAfterBindInputAttachments	= _properties.limits.maxPerStageDescriptorInputAttachments;
	supportedProps12.maxPerStageUpdateAfterBindResources					= isTier2 ? cap.argumentBuffer.resources : _properties.limits.maxPerStageResources;
	supportedProps12.maxDescriptorSetUpdateAfterBindSamplers				= isTier2 ? cap.argumentBuffer.samplers : _properties.limits.maxDescriptorSetSamplers;
	supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffers			= isTier2 ? cap.argumentBuffer.uniformBuffers : _properties.limits.maxDescriptorSetUniformBuffers;
	supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic	= isTier2 ? cap.argumentBuffer.uniformBuffers : _properties.limits.maxDescriptorSetUniformBuffersDynamic;
	supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffers			= isTier2 ? cap.argumentBuffer.storageBuffers : _properties.limits.maxDescriptorSetStorageBuffers;
	supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic	= isTier2 ? cap.argumentBuffer.storageBuffers : _properties.limits.maxDescriptorSetStorageBuffersDynamic;
	supportedProps12.maxDescriptorSetUpdateAfterBindSampledImages			= isTier2 ? cap.argumentBuffer.sampledImages : _properties.limits.maxDescriptorSetSampledImages;
	supportedProps12.maxDescriptorSetUpdateAfterBindStorageImages			= isTier2 ? cap.argumentBuffer.storageImages : _properties.limits.maxDescriptorSetStorageImages;
	supportedProps12.maxDescriptorSetUpdateAfterBindInputAttachments		= _properties.limits.maxDescriptorSetInputAttachments;
	supportedProps12.supportedDepthResolveModes = (_metalFeatures.depthResolve
												   ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT
												   : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT);
	supportedProps12.supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;	// Metal allows you to set the stencil resolve filter to either Sample0 or the same sample used for depth resolve. This is impossible to express in Vulkan.
	supportedProps12.independentResolveNone = true;
	supportedProps12.independentResolve = true;
	supportedProps12.filterMinmaxSingleComponentFormats = advertisesSamplerReduction();
	supportedProps12.filterMinmaxImageComponentMapping = advertisesSamplerReduction();
	supportedProps12.maxTimelineSemaphoreValueDifference = std::numeric_limits<uint64_t>::max();
	supportedProps12.framebufferIntegerColorSampleCounts = _metalFeatures.supportedSampleCounts;

	// Create a SSOT for these Vulkan 1.3 properties, which can be queried via two mechanisms here.
	VkPhysicalDeviceVulkan13Properties supportedProps13;
	supportedProps13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
	supportedProps13.pNext = nullptr;
	supportedProps13.minSubgroupSize = _metalFeatures.minSubgroupSize;
	supportedProps13.maxSubgroupSize = _metalFeatures.maxSubgroupSize;
	supportedProps13.maxComputeWorkgroupSubgroups = _properties.limits.maxComputeWorkGroupInvocations / _metalFeatures.minSubgroupSize;
	// With min == max, any requiredSubgroupSize an app can legally chain is exactly the
	// width every kernel/object/mesh stage is compiled (fixed_subgroup_size) and executed at,
	// so requiring a size is validation, not work. Advertised for compute plus task/mesh
	// (when mesh shaders and subgroup permutes are supported; geometry stays excluded by
	// design because GSToMeshTransform packs multiple primitives per simdgroup). Scoped to
	// Apple GPUs — the AMD/Intel eGPU paths can't guarantee the Metal compiler's width choice.
	supportedProps13.requiredSubgroupSizeStages = 0;
	if (_properties.vendorID == kAppleVendorId &&
		_metalFeatures.minSubgroupSize == _metalFeatures.maxSubgroupSize) {
		supportedProps13.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
		if (supportsMeshShaders() && (_metalFeatures.simdPermute || _metalFeatures.quadPermute)) {
			supportedProps13.requiredSubgroupSizeStages |= (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT);
		}
	}
	supportedProps13.maxInlineUniformBlockSize = _metalFeatures.dynamicMTLBufferSize;
	supportedProps13.maxPerStageDescriptorInlineUniformBlocks = _metalFeatures.dynamicMTLBufferSize ? _metalFeatures.maxPerStageDynamicMTLBufferCount - 1 : 0;    // Less one for push constants
	supportedProps13.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = supportedProps13.maxPerStageDescriptorInlineUniformBlocks;
	supportedProps13.maxDescriptorSetInlineUniformBlocks = supportedProps13.maxPerStageDescriptorInlineUniformBlocks * 4;
	supportedProps13.maxDescriptorSetUpdateAfterBindInlineUniformBlocks = supportedProps13.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks * 4;
	supportedProps13.maxInlineUniformTotalSize = kMVKUndefinedLargeUInt32;
	supportedProps13.integerDotProduct8BitUnsignedAccelerated = false;
	supportedProps13.integerDotProduct8BitSignedAccelerated = false;
	supportedProps13.integerDotProduct8BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProduct4x8BitPackedUnsignedAccelerated = false;
	supportedProps13.integerDotProduct4x8BitPackedSignedAccelerated = false;
	supportedProps13.integerDotProduct4x8BitPackedMixedSignednessAccelerated = false;
	supportedProps13.integerDotProduct16BitUnsignedAccelerated = false;
	supportedProps13.integerDotProduct16BitSignedAccelerated = false;
	supportedProps13.integerDotProduct16BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProduct32BitUnsignedAccelerated = false;
	supportedProps13.integerDotProduct32BitSignedAccelerated = false;
	supportedProps13.integerDotProduct32BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProduct64BitUnsignedAccelerated = false;
	supportedProps13.integerDotProduct64BitSignedAccelerated = false;
	supportedProps13.integerDotProduct64BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating8BitSignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating16BitSignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating32BitSignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating64BitSignedAccelerated = false;
	supportedProps13.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false;
	supportedProps13.storageTexelBufferOffsetAlignmentBytes = _texelBuffAlignProperties.storageTexelBufferOffsetAlignmentBytes;
	supportedProps13.storageTexelBufferOffsetSingleTexelAlignment = _texelBuffAlignProperties.storageTexelBufferOffsetSingleTexelAlignment;
	supportedProps13.uniformTexelBufferOffsetAlignmentBytes = _texelBuffAlignProperties.uniformTexelBufferOffsetAlignmentBytes;
	supportedProps13.uniformTexelBufferOffsetSingleTexelAlignment = _texelBuffAlignProperties.uniformTexelBufferOffsetSingleTexelAlignment;
	supportedProps13.maxBufferSize = _metalFeatures.maxMTLBufferSize;

	// Create a SSOT for these Vulkan 1.4 properties, which can be queried via two mechanisms here.
	const auto bufferRobustness = _gpuCapabilities.isAppleGPU ? VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS : VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
	const auto imageRobustness = _gpuCapabilities.isAppleGPU ? VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 : VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED;
	VkPhysicalDeviceVulkan14Properties supportedProps14;
	supportedProps14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
	supportedProps14.pNext = nullptr;
	supportedProps14.lineSubPixelPrecisionBits = 4;
	supportedProps14.maxVertexAttribDivisor = kMVKUndefinedLargeUInt32;
	supportedProps14.supportsNonZeroFirstInstance = true;
	supportedProps14.maxPushDescriptors = cap.bindingTable.resources;
	supportedProps14.dynamicRenderingLocalReadDepthStencilAttachments = true;
	supportedProps14.dynamicRenderingLocalReadMultisampledAttachments = true;
	supportedProps14.earlyFragmentMultisampleCoverageAfterSampleCounting = true;
	supportedProps14.earlyFragmentSampleMaskTestBeforeSampleCounting = false;
	supportedProps14.depthStencilSwizzleOneSupport = true;
	supportedProps14.polygonModePointSize = true;
	supportedProps14.nonStrictSinglePixelWideLinesUseParallelogram = !_properties.limits.strictLines;
	supportedProps14.nonStrictWideLinesUseParallelogram = !_properties.limits.strictLines;
	supportedProps14.blockTexelViewCompatibleMultipleLayers = false;
	supportedProps14.maxCombinedImageSamplerDescriptorCount = 3;
	supportedProps14.fragmentShadingRateClampCombinerInputs = false;
	supportedProps14.defaultRobustnessStorageBuffers = bufferRobustness;
	supportedProps14.defaultRobustnessUniformBuffers = bufferRobustness;
	supportedProps14.defaultRobustnessVertexInputs = bufferRobustness;
	supportedProps14.defaultRobustnessImages = imageRobustness;

	for (auto* next = (VkBaseOutStructure*)properties->pNext; next; next = next->pNext) {
		switch ((uint32_t)next->sType) {
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
				// Copy from supportedProps11, but keep pNext as is.
				auto* pProps11 = (VkPhysicalDeviceVulkan11Properties*)next;
				supportedProps11.pNext = pProps11->pNext;
				*pProps11 = supportedProps11;
				// See MVK_CONFIG_SUPPRESS_DEVICE_LUID.
				if (getMVKConfig().suppressDeviceLUID) { pProps11->deviceLUIDValid = VK_FALSE; }
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
				// Copy from supportedProps12, but keep pNext as is.
				auto* pProps12 = (VkPhysicalDeviceVulkan12Properties*)next;
				supportedProps12.pNext = pProps12->pNext;
				*pProps12 = supportedProps12;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
				// Copy from supportedProps13, but keep pNext as is.
				auto* pProps13 = (VkPhysicalDeviceVulkan13Properties*)next;
				supportedProps13.pNext = pProps13->pNext;
				*pProps13 = supportedProps13;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES: {
				// Copy from supportedProps14, but keep pNext as is.
				// Also keep layout allocations as they are, and populate them dynamically.
				auto* pProps14 = (VkPhysicalDeviceVulkan14Properties*)next;
				supportedProps14.pNext = pProps14->pNext;
				supportedProps14.copySrcLayoutCount = pProps14->copySrcLayoutCount;
				supportedProps14.pCopySrcLayouts = pProps14->pCopySrcLayouts;
				supportedProps14.copyDstLayoutCount = pProps14->copyDstLayoutCount;
				supportedProps14.pCopyDstLayouts = pProps14->pCopyDstLayouts;
				populateHostImageCopyProperties(&supportedProps14);
				*pProps14 = supportedProps14;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES: {
				populateHostImageCopyProperties((VkPhysicalDeviceHostImageCopyProperties*)next);
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR: {
				auto* accStructProps = (VkPhysicalDeviceAccelerationStructurePropertiesKHR*)next;
        accStructProps->maxGeometryCount = 1 << 24;
        accStructProps->maxInstanceCount = 1 << 24;
        accStructProps->maxPrimitiveCount = (1u << 29) - 1;   // Vulkan required minimum

        accStructProps->maxPerStageDescriptorAccelerationStructures = _metalFeatures.maxPerStageBufferCount;
        accStructProps->maxDescriptorSetAccelerationStructures = accStructProps->maxPerStageDescriptorAccelerationStructures * 5;
        // Update-after-bind descriptors live in GPU-addressed argument buffers, so the
        // UAB variants follow the descriptor-indexing convention (tier-aware, 1e6 on
        // tier 2) rather than the per-stage Metal buffer-slot count — the spec floor
        // for UAB limits is 500,000.
        accStructProps->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = supportedProps12.maxPerStageDescriptorUpdateAfterBindStorageBuffers;
        accStructProps->maxDescriptorSetUpdateAfterBindAccelerationStructures = supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffers;
        accStructProps->minAccelerationStructureScratchOffsetAlignment = std::max<uint32_t>((uint32_t)_metalFeatures.mtlBufferAlignment, 256u);
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR: {
				// Values per internal architecture. Handles are 32 bytes (spec constant);
				// recursion depth 4 is validated exactly by tests's rayShift=3
				// phase (nested traces from closest-hit; spvTraceRay ctx save/restore).
				auto* rayTracingPipelineProps = (VkPhysicalDeviceRayTracingPipelinePropertiesKHR*)next;
				rayTracingPipelineProps->shaderGroupHandleSize = 32;
				rayTracingPipelineProps->maxRayRecursionDepth = 4;
				rayTracingPipelineProps->maxShaderGroupStride = 4096;
				rayTracingPipelineProps->shaderGroupBaseAlignment = 64;
				rayTracingPipelineProps->shaderGroupHandleCaptureReplaySize = 32;
				rayTracingPipelineProps->maxRayDispatchInvocationCount = 1 << 30;
				rayTracingPipelineProps->shaderGroupHandleAlignment = 32;
				rayTracingPipelineProps->maxRayHitAttributeSize = 32;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
				auto* dvcIDProps = (VkPhysicalDeviceIDProperties*)next;
				mvkCopy(dvcIDProps->deviceUUID, supportedProps11.deviceUUID, VK_UUID_SIZE);
				mvkCopy(dvcIDProps->driverUUID, supportedProps11.driverUUID, VK_UUID_SIZE);
				mvkCopy(dvcIDProps->deviceLUID, supportedProps11.deviceLUID, VK_LUID_SIZE);
				dvcIDProps->deviceNodeMask = supportedProps11.deviceNodeMask;
				dvcIDProps->deviceLUIDValid = supportedProps11.deviceLUIDValid;
				// See MVK_CONFIG_SUPPRESS_DEVICE_LUID.
				if (getMVKConfig().suppressDeviceLUID) { dvcIDProps->deviceLUIDValid = VK_FALSE; }
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
				auto* subgroupProps = (VkPhysicalDeviceSubgroupProperties*)next;
				subgroupProps->subgroupSize = supportedProps11.subgroupSize;
				subgroupProps->supportedStages = supportedProps11.subgroupSupportedStages;
				subgroupProps->supportedOperations = supportedProps11.subgroupSupportedOperations;
				subgroupProps->quadOperationsInAllStages = supportedProps11.subgroupQuadOperationsInAllStages;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES: {
				auto* pointClipProps = (VkPhysicalDevicePointClippingProperties*)next;
				pointClipProps->pointClippingBehavior = supportedProps11.pointClippingBehavior;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES: {
				auto* multiviewProps = (VkPhysicalDeviceMultiviewProperties*)next;
				multiviewProps->maxMultiviewViewCount = supportedProps11.maxMultiviewViewCount;
				multiviewProps->maxMultiviewInstanceIndex = supportedProps11.maxMultiviewInstanceIndex;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES: {
				auto* protectedMemProps = (VkPhysicalDeviceProtectedMemoryProperties*)next;
				protectedMemProps->protectedNoFault = supportedProps11.protectedNoFault;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: {
				auto* maint3Props = (VkPhysicalDeviceMaintenance3Properties*)next;
				maint3Props->maxPerSetDescriptors = supportedProps11.maxPerSetDescriptors;
				maint3Props->maxMemoryAllocationSize = supportedProps11.maxMemoryAllocationSize;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES: {
				auto* maintenance4Props = (VkPhysicalDeviceMaintenance4Properties*)next;
				maintenance4Props->maxBufferSize = _metalFeatures.maxMTLBufferSize;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES: {
				auto* maintenance5Properties = (VkPhysicalDeviceMaintenance5Properties*)next;
				maintenance5Properties->earlyFragmentMultisampleCoverageAfterSampleCounting = supportedProps14.earlyFragmentMultisampleCoverageAfterSampleCounting;
				maintenance5Properties->earlyFragmentSampleMaskTestBeforeSampleCounting = supportedProps14.earlyFragmentSampleMaskTestBeforeSampleCounting;
				maintenance5Properties->depthStencilSwizzleOneSupport = supportedProps14.depthStencilSwizzleOneSupport;
				maintenance5Properties->polygonModePointSize = supportedProps14.polygonModePointSize;
				maintenance5Properties->nonStrictSinglePixelWideLinesUseParallelogram = supportedProps14.nonStrictSinglePixelWideLinesUseParallelogram;
				maintenance5Properties->nonStrictWideLinesUseParallelogram = supportedProps14.nonStrictWideLinesUseParallelogram;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES: {
				auto* maintenance6Properties = (VkPhysicalDeviceMaintenance6Properties*)next;
				maintenance6Properties->blockTexelViewCompatibleMultipleLayers = supportedProps14.blockTexelViewCompatibleMultipleLayers;
				maintenance6Properties->maxCombinedImageSamplerDescriptorCount = supportedProps14.maxCombinedImageSamplerDescriptorCount;
				maintenance6Properties->fragmentShadingRateClampCombinerInputs = supportedProps14.fragmentShadingRateClampCombinerInputs;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES: {
				auto* pipelineRobustnessProps = (VkPhysicalDevicePipelineRobustnessProperties*)next;
				pipelineRobustnessProps->defaultRobustnessStorageBuffers = supportedProps14.defaultRobustnessStorageBuffers;
				pipelineRobustnessProps->defaultRobustnessUniformBuffers = supportedProps14.defaultRobustnessUniformBuffers;
				pipelineRobustnessProps->defaultRobustnessVertexInputs = supportedProps14.defaultRobustnessVertexInputs;
				pipelineRobustnessProps->defaultRobustnessImages = supportedProps14.defaultRobustnessImages;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES: {
				auto* pushDescProps = (VkPhysicalDevicePushDescriptorProperties*)next;
				pushDescProps->maxPushDescriptors = supportedProps14.maxPushDescriptors;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES: {
				auto* depthStencilResolveProps = (VkPhysicalDeviceDepthStencilResolveProperties*)next;
				depthStencilResolveProps->supportedDepthResolveModes = supportedProps12.supportedDepthResolveModes;
				depthStencilResolveProps->supportedStencilResolveModes = supportedProps12.supportedStencilResolveModes;
				depthStencilResolveProps->independentResolveNone = supportedProps12.independentResolveNone;
				depthStencilResolveProps->independentResolve = supportedProps12.independentResolve;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
				auto* physicalDeviceDriverProps = (VkPhysicalDeviceDriverProperties*)next;
				physicalDeviceDriverProps->driverID = supportedProps12.driverID;
				mvkCopy(physicalDeviceDriverProps->driverName, supportedProps12.driverName, VK_MAX_DRIVER_NAME_SIZE);
				mvkCopy(physicalDeviceDriverProps->driverInfo, supportedProps12.driverInfo, VK_MAX_DRIVER_INFO_SIZE);
				physicalDeviceDriverProps->conformanceVersion = supportedProps12.conformanceVersion;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES: {
				auto* sfmmProps = (VkPhysicalDeviceSamplerFilterMinmaxProperties*)next;
				sfmmProps->filterMinmaxSingleComponentFormats = supportedProps12.filterMinmaxSingleComponentFormats;
				sfmmProps->filterMinmaxImageComponentMapping = supportedProps12.filterMinmaxImageComponentMapping;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: {
                auto* timelineSem4Props = (VkPhysicalDeviceTimelineSemaphoreProperties*)next;
                timelineSem4Props->maxTimelineSemaphoreValueDifference = supportedProps12.maxTimelineSemaphoreValueDifference;
                break;
            }
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
				auto* pDescIdxProps = (VkPhysicalDeviceDescriptorIndexingProperties*)next;
				pDescIdxProps->maxUpdateAfterBindDescriptorsInAllPools				= supportedProps12.maxUpdateAfterBindDescriptorsInAllPools;
				pDescIdxProps->shaderUniformBufferArrayNonUniformIndexingNative		= supportedProps12.shaderUniformBufferArrayNonUniformIndexingNative;
				pDescIdxProps->shaderSampledImageArrayNonUniformIndexingNative		= supportedProps12.shaderSampledImageArrayNonUniformIndexingNative;
				pDescIdxProps->shaderStorageBufferArrayNonUniformIndexingNative		= supportedProps12.shaderStorageBufferArrayNonUniformIndexingNative;
				pDescIdxProps->shaderStorageImageArrayNonUniformIndexingNative		= supportedProps12.shaderStorageImageArrayNonUniformIndexingNative;
				pDescIdxProps->shaderInputAttachmentArrayNonUniformIndexingNative	= supportedProps12.shaderInputAttachmentArrayNonUniformIndexingNative;
				pDescIdxProps->robustBufferAccessUpdateAfterBind					= supportedProps12.robustBufferAccessUpdateAfterBind;
				pDescIdxProps->quadDivergentImplicitLod								= supportedProps12.quadDivergentImplicitLod;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindSamplers			= supportedProps12.maxPerStageDescriptorUpdateAfterBindSamplers;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindUniformBuffers	= supportedProps12.maxPerStageDescriptorUpdateAfterBindUniformBuffers;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindStorageBuffers	= supportedProps12.maxPerStageDescriptorUpdateAfterBindStorageBuffers;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindSampledImages	= supportedProps12.maxPerStageDescriptorUpdateAfterBindSampledImages;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindStorageImages	= supportedProps12.maxPerStageDescriptorUpdateAfterBindStorageImages;
				pDescIdxProps->maxPerStageDescriptorUpdateAfterBindInputAttachments	= supportedProps12.maxPerStageDescriptorUpdateAfterBindInputAttachments;
				pDescIdxProps->maxPerStageUpdateAfterBindResources					= supportedProps12.maxPerStageUpdateAfterBindResources;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindSamplers				= supportedProps12.maxDescriptorSetUpdateAfterBindSamplers;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindUniformBuffers		= supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffers;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic	= supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindStorageBuffers		= supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffers;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic	= supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindSampledImages			= supportedProps12.maxDescriptorSetUpdateAfterBindSampledImages;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindStorageImages			= supportedProps12.maxDescriptorSetUpdateAfterBindStorageImages;
				pDescIdxProps->maxDescriptorSetUpdateAfterBindInputAttachments		= supportedProps12.maxDescriptorSetUpdateAfterBindInputAttachments;
				break;
			}
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES: {
				auto* inlineUniformBlockProps = (VkPhysicalDeviceInlineUniformBlockProperties*)next;
				inlineUniformBlockProps->maxInlineUniformBlockSize = supportedProps13.maxInlineUniformBlockSize;
				inlineUniformBlockProps->maxPerStageDescriptorInlineUniformBlocks = supportedProps13.maxPerStageDescriptorInlineUniformBlocks;
				inlineUniformBlockProps->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = supportedProps13.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks;
				inlineUniformBlockProps->maxDescriptorSetInlineUniformBlocks = supportedProps13.maxDescriptorSetInlineUniformBlocks;
				inlineUniformBlockProps->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = supportedProps13.maxDescriptorSetUpdateAfterBindInlineUniformBlocks;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES: {
				auto* lineRasterizationProps = (VkPhysicalDeviceLineRasterizationProperties*)next;
				lineRasterizationProps->lineSubPixelPrecisionBits = supportedProps14.lineSubPixelPrecisionBits;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
				auto* subgroupSizeProps = (VkPhysicalDeviceSubgroupSizeControlProperties*)next;
				subgroupSizeProps->minSubgroupSize = supportedProps13.minSubgroupSize;
				subgroupSizeProps->maxSubgroupSize = supportedProps13.maxSubgroupSize;
				subgroupSizeProps->maxComputeWorkgroupSubgroups = supportedProps13.maxComputeWorkgroupSubgroups;
				subgroupSizeProps->requiredSubgroupSizeStages = supportedProps13.requiredSubgroupSizeStages;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES: {
				// Save the 'next' pointer; we'll unintentionally overwrite it
				// on the next line. Put it back when we're done.
				auto* texelBuffAlignProps = (VkPhysicalDeviceTexelBufferAlignmentProperties*)next;
				void* pNext = texelBuffAlignProps->pNext;
				*texelBuffAlignProps = _texelBuffAlignProperties;
				texelBuffAlignProps->pNext = pNext;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
				auto* floatControlsProperties = (VkPhysicalDeviceFloatControlsProperties*)next;
				floatControlsProperties->denormBehaviorIndependence = supportedProps12.denormBehaviorIndependence;
				floatControlsProperties->roundingModeIndependence = supportedProps12.roundingModeIndependence;
				floatControlsProperties->shaderSignedZeroInfNanPreserveFloat16 = supportedProps12.shaderSignedZeroInfNanPreserveFloat16;
				floatControlsProperties->shaderSignedZeroInfNanPreserveFloat32 = supportedProps12.shaderSignedZeroInfNanPreserveFloat32;
				floatControlsProperties->shaderSignedZeroInfNanPreserveFloat64 = supportedProps12.shaderSignedZeroInfNanPreserveFloat64;
				floatControlsProperties->shaderDenormPreserveFloat16 = supportedProps12.shaderDenormPreserveFloat16;
				floatControlsProperties->shaderDenormPreserveFloat32 = supportedProps12.shaderDenormPreserveFloat32;
				floatControlsProperties->shaderDenormPreserveFloat64 = supportedProps12.shaderDenormPreserveFloat64;
				floatControlsProperties->shaderDenormFlushToZeroFloat16 = supportedProps12.shaderDenormFlushToZeroFloat16;
				floatControlsProperties->shaderDenormFlushToZeroFloat32 = supportedProps12.shaderDenormFlushToZeroFloat32;
				floatControlsProperties->shaderDenormFlushToZeroFloat64 = supportedProps12.shaderDenormFlushToZeroFloat64;
				floatControlsProperties->shaderRoundingModeRTEFloat16 = supportedProps12.shaderRoundingModeRTEFloat16;
				floatControlsProperties->shaderRoundingModeRTEFloat32 = supportedProps12.shaderRoundingModeRTEFloat32;
				floatControlsProperties->shaderRoundingModeRTEFloat64 = supportedProps12.shaderRoundingModeRTEFloat64;
				floatControlsProperties->shaderRoundingModeRTZFloat16 = supportedProps12.shaderRoundingModeRTZFloat16;
				floatControlsProperties->shaderRoundingModeRTZFloat32 = supportedProps12.shaderRoundingModeRTZFloat32;
				floatControlsProperties->shaderRoundingModeRTZFloat64 = supportedProps12.shaderRoundingModeRTZFloat64;
				break;
			}
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_PROPERTIES_KHR: {
                auto* barycentricProperties = (VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR*)next;
                barycentricProperties->triStripVertexOrderIndependentOfProvokingVertex = false;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR: {
                auto* layeredApiPropertiesList = (VkPhysicalDeviceLayeredApiPropertiesListKHR*)next;
                if (layeredApiPropertiesList->pLayeredApis == nullptr) {
                    // Populate with the total number of layered APIs.
                    layeredApiPropertiesList->layeredApiCount = 1;
                } else {
                    // Populate with all layered APIs that will fit.
                    layeredApiPropertiesList->layeredApiCount = std::min(layeredApiPropertiesList->layeredApiCount, 1u);
                    if (layeredApiPropertiesList->layeredApiCount >= 1) {
                        auto& layeredApiProperties = layeredApiPropertiesList->pLayeredApis[0];
                        layeredApiProperties.vendorID = _properties.vendorID;
                        layeredApiProperties.deviceID = _properties.deviceID;
                        layeredApiProperties.layeredAPI = VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR;
                        strlcpy(layeredApiProperties.deviceName, _properties.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
                    }
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR: {
                auto* maintenance7Properties = (VkPhysicalDeviceMaintenance7PropertiesKHR*)next;
                maintenance7Properties->robustFragmentShadingRateAttachmentAccess = false;
                maintenance7Properties->separateDepthStencilAttachmentAccess = true;
                maintenance7Properties->maxDescriptorSetTotalUniformBuffersDynamic = _properties.limits.maxDescriptorSetUniformBuffersDynamic;
                maintenance7Properties->maxDescriptorSetTotalStorageBuffersDynamic = _properties.limits.maxDescriptorSetStorageBuffersDynamic;
                maintenance7Properties->maxDescriptorSetTotalBuffersDynamic =
                        _properties.limits.maxDescriptorSetUniformBuffersDynamic + _properties.limits.maxDescriptorSetStorageBuffersDynamic;
                maintenance7Properties->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic;
                maintenance7Properties->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic;
                maintenance7Properties->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic =
                        supportedProps12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic + supportedProps12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR: {
                auto* maintenance9Properties = (VkPhysicalDeviceMaintenance9PropertiesKHR*)next;
                maintenance9Properties->image2DViewOf3DSparse = false;
                maintenance9Properties->defaultVertexAttributeValue = VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR;
                break;
            }
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: {
				auto* shaderIntDotProperties = (VkPhysicalDeviceShaderIntegerDotProductProperties*)next;
				shaderIntDotProperties->integerDotProduct8BitUnsignedAccelerated = supportedProps13.integerDotProduct8BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProduct8BitSignedAccelerated = supportedProps13.integerDotProduct8BitSignedAccelerated;
				shaderIntDotProperties->integerDotProduct8BitMixedSignednessAccelerated = supportedProps13.integerDotProduct8BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProduct4x8BitPackedUnsignedAccelerated = supportedProps13.integerDotProduct4x8BitPackedUnsignedAccelerated;
				shaderIntDotProperties->integerDotProduct4x8BitPackedSignedAccelerated = supportedProps13.integerDotProduct4x8BitPackedSignedAccelerated;
				shaderIntDotProperties->integerDotProduct4x8BitPackedMixedSignednessAccelerated = supportedProps13.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProduct16BitUnsignedAccelerated = supportedProps13.integerDotProduct16BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProduct16BitSignedAccelerated = supportedProps13.integerDotProduct16BitSignedAccelerated;
				shaderIntDotProperties->integerDotProduct16BitMixedSignednessAccelerated = supportedProps13.integerDotProduct16BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProduct32BitUnsignedAccelerated = supportedProps13.integerDotProduct32BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProduct32BitSignedAccelerated = supportedProps13.integerDotProduct32BitSignedAccelerated;
				shaderIntDotProperties->integerDotProduct32BitMixedSignednessAccelerated = supportedProps13.integerDotProduct32BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProduct64BitUnsignedAccelerated = supportedProps13.integerDotProduct64BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProduct64BitSignedAccelerated = supportedProps13.integerDotProduct64BitSignedAccelerated;
				shaderIntDotProperties->integerDotProduct64BitMixedSignednessAccelerated = supportedProps13.integerDotProduct64BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating8BitSignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating8BitSignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = supportedProps13.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = supportedProps13.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating16BitSignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating16BitSignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = supportedProps13.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating32BitSignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating32BitSignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = supportedProps13.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating64BitSignedAccelerated = supportedProps13.integerDotProductAccumulatingSaturating64BitSignedAccelerated;
				shaderIntDotProperties->integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = supportedProps13.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES: {
				auto* divisorProps = (VkPhysicalDeviceVertexAttributeDivisorProperties*)next;
				divisorProps->maxVertexAttribDivisor = supportedProps14.maxVertexAttribDivisor;
				divisorProps->supportsNonZeroFirstInstance = supportedProps14.supportsNonZeroFirstInstance;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_PROPERTIES_KHR: {
				auto* portabilityProps = (VkPhysicalDevicePortabilitySubsetPropertiesKHR*)next;
				portabilityProps->minVertexInputBindingStrideAlignment = (uint32_t)_metalFeatures.vertexStrideAlignment;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT: {
				auto* extDynState3Props = (VkPhysicalDeviceExtendedDynamicState3PropertiesEXT*)next;
				extDynState3Props->dynamicPrimitiveTopologyUnrestricted = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: {
				auto* extMemHostProps = (VkPhysicalDeviceExternalMemoryHostPropertiesEXT*)next;
				extMemHostProps->minImportedHostPointerAlignment = _metalFeatures.hostMemoryPageSize;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_KHR: {
				// This isn't implemented yet, but when it is, it is expected that we'll wind up doing it manually.
				auto* robustness2Props = (VkPhysicalDeviceRobustness2PropertiesKHR*)next;
				robustness2Props->robustStorageBufferAccessSizeAlignment = 1;
				robustness2Props->robustUniformBufferAccessSizeAlignment = 1;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT: {
				auto* provokingVertexProps = (VkPhysicalDeviceProvokingVertexPropertiesEXT*)next;
				provokingVertexProps->provokingVertexModePerPipeline = getMVKConfig().useMetalPrivateAPI;
				provokingVertexProps->transformFeedbackPreservesTriangleFanProvokingVertex = false;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT: {
				// VK_EXT_mesh_shader: Spec minima unless Metal is provably better,
				// using Vulkan spec minima unless Metal guarantees higher limits:
				//  - Metal mesh<> compiles to 256 verts / 512 prims; advertise the spec minima 256/256.
				//  - Payload cap is exactly 16384 (== spec min). TG-memory pool is one 32 KB region.
				//  - The mesh-grid COUNT limits are the primary limit constraint: the real Metal ceiling is per-dim
				//    65535 + a shape-dependent total (< the advertised 2^22); we advertise the spec
				//    minima (required by the D3D12 DispatchMesh contract) and clamp/reject GPU-side.
				auto* meshProps = (VkPhysicalDeviceMeshShaderPropertiesEXT*)next;
				meshProps->maxTaskWorkGroupTotalCount = 4194304;               // 2^22 spec min
				meshProps->maxTaskWorkGroupCount[0] = 65535;
				meshProps->maxTaskWorkGroupCount[1] = 65535;
				meshProps->maxTaskWorkGroupCount[2] = 65535;
				meshProps->maxTaskWorkGroupInvocations = 1024;                 // Metal maxThreadsPerThreadgroup
				meshProps->maxTaskWorkGroupSize[0] = 1024;
				meshProps->maxTaskWorkGroupSize[1] = 1024;
				meshProps->maxTaskWorkGroupSize[2] = 1024;
				meshProps->maxTaskPayloadSize = 16384;                         // Metal payload cap == spec min
				// Metal reserves 16 B of the object stage's threadgroup memory for the
				// mesh_grid_properties store (measured: device probing — object-stage ceiling is
				// maxThreadgroupMemoryLength - 16 with and without a payload arg; the mesh stage
				// gets the full length). Advertise what a task shader can actually allocate;
				// 16 B under the spec minimum, same hardware-limit deviation class.
				const NSUInteger rawTGMem = _mtlDevice.maxThreadgroupMemoryLength;
				meshProps->maxTaskSharedMemorySize = (rawTGMem >= 16) ? (uint32_t)(rawTGMem - 16) : 0u;
				meshProps->maxTaskPayloadAndSharedMemorySize = std::max(32768u, meshProps->maxTaskSharedMemorySize);
				meshProps->maxMeshWorkGroupTotalCount = 4194304;               // 2^22 spec min
				meshProps->maxMeshWorkGroupCount[0] = 65535;                   // also vkd3d Max1DDispatchMeshSize
				meshProps->maxMeshWorkGroupCount[1] = 65535;
				meshProps->maxMeshWorkGroupCount[2] = 65535;
				meshProps->maxMeshWorkGroupInvocations = 1024;
				meshProps->maxMeshWorkGroupSize[0] = 1024;
				meshProps->maxMeshWorkGroupSize[1] = 1024;
				meshProps->maxMeshWorkGroupSize[2] = 1024;
				meshProps->maxMeshSharedMemorySize = 28672;                    // spec min; budget-reject enforces reality
				meshProps->maxMeshPayloadAndSharedMemorySize = 28672;
				// Metal enforces a COMBINED "threadgroup memory + mesh size" budget of 61440 B at
				// mesh PSO creation ("Threadgroup memory size and mesh size
				// (32648 + 31104) exceed the maximum limit allowed (61440)"), and the emulation's
				// copy-out stages every output in threadgroup memory — so output bytes count
				// against BOTH halves. 29696 is the largest value whose CTS-shaped consumption
				// (mesh_shader.ext.properties.max_mesh_output_size_*) fits: at 32768 the derived
				// 18/19-location shapes measure 61832+; the 17-location shape fits with margin.
				// 3 KB under the spec minimum — same hardware-limit deviation class.
				meshProps->maxMeshOutputMemorySize = 29696;
				meshProps->maxMeshPayloadAndOutputMemorySize = 48128;          // spec min; never binds (16384 payload + 29696 output = 46080)
				// Metal's mesh->fragment varying budget is 124 scalar components (
				// "Number of varying components(125) exceeds the limit (124)"); 4 under spec min.
				meshProps->maxMeshOutputComponents = 124;
				meshProps->maxMeshOutputVertices = 256;                        // Metal mesh<> vertex ceiling
				meshProps->maxMeshOutputPrimitives = 256;                      // spec min (Metal allows 512)
				meshProps->maxMeshOutputLayers = _properties.limits.maxFramebufferLayers;   // helps vkd3d options9
				meshProps->maxMeshMultiviewViewCount = 1;                      // multiview feature 0
				meshProps->meshOutputPerVertexGranularity = 32;
				meshProps->meshOutputPerPrimitiveGranularity = 32;
				meshProps->maxPreferredTaskWorkGroupInvocations = 32;          // Apple SIMD width
				meshProps->maxPreferredMeshWorkGroupInvocations = 32;
				meshProps->prefersLocalInvocationVertexOutput = true;          // backend copy pass is invocation-indexed
				meshProps->prefersLocalInvocationPrimitiveOutput = true;
				meshProps->prefersCompactVertexOutput = true;                  // tight SetMeshOutputs counts skip copies
				meshProps->prefersCompactPrimitiveOutput = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_NV: {
				auto* meshPropsNV = (VkPhysicalDeviceMeshShaderPropertiesNV*)next;
				memset(&meshPropsNV->maxDrawMeshTasksCount, 0,
					   sizeof(VkPhysicalDeviceMeshShaderPropertiesNV) - offsetof(VkPhysicalDeviceMeshShaderPropertiesNV, maxDrawMeshTasksCount));
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT: {
				// Transform feedback. maxTransformFeedbackStreams = 4 (multi-stream geometryStreams — D3D11's
				// stream count). transformFeedbackDraw covers tier B's vkCmdDrawIndirectByteCountEXT;
				// transformFeedbackQueries covers VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT on any
				// stream index. streamsLinesTriangles stays FALSE: the spec then REQUIRES
				// multi-stream geometry shaders to be OutputPoints
				// (VUID-RuntimeSpirv-transformFeedbackStreamsLinesTriangles-06311), which is the
				// supported class. rasterizationStreamSelect is nearly free on this emulation —
				// the GS->mesh transform simply picks which stream's markers drive the mesh
				// outputs. Data-size/stride limits match D3D11 stream-out requirements.
				auto* xfbProps = (VkPhysicalDeviceTransformFeedbackPropertiesEXT*)next;
				xfbProps->maxTransformFeedbackStreams = 4;
				xfbProps->maxTransformFeedbackBuffers = kMVKMaxTransformFeedbackBuffers;
				xfbProps->maxTransformFeedbackBufferSize = _metalFeatures.maxMTLBufferSize;
				xfbProps->maxTransformFeedbackStreamDataSize = 512;
				xfbProps->maxTransformFeedbackBufferDataSize = 512;
				xfbProps->maxTransformFeedbackBufferDataStride = 2048;
				xfbProps->transformFeedbackQueries = true;
				xfbProps->transformFeedbackStreamsLinesTriangles = false;
				xfbProps->transformFeedbackRasterizationStreamSelect = true;
				xfbProps->transformFeedbackDraw = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT: {
				auto* sampLocnProps = (VkPhysicalDeviceSampleLocationsPropertiesEXT*)next;
				sampLocnProps->sampleLocationSampleCounts = _metalFeatures.supportedSamplePosCounts;
				sampLocnProps->maxSampleLocationGridSize = kMVKSampleLocationPixelGridSize;
				sampLocnProps->sampleLocationCoordinateRange[0] = kMVKMinSampleLocationCoordinate;
				sampLocnProps->sampleLocationCoordinateRange[1] = kMVKMaxSampleLocationCoordinate;
				sampLocnProps->sampleLocationSubPixelBits = mvkPowerOfTwoExponent(kMVKSampleLocationCoordinateGridSize);
				sampLocnProps->variableSampleLocations = true;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT: {
				// VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT is different than the promoted VkPhysicalDeviceVertexAttributeDivisorProperties.
				auto* divisorProps = (VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT*)next;
				divisorProps->maxVertexAttribDivisor = supportedProps14.maxVertexAttribDivisor;
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT: {
				auto* dbProps = (VkPhysicalDeviceDescriptorBufferPropertiesEXT*)next;
				dbProps->combinedImageSamplerDescriptorSingleArray = VK_FALSE;
				dbProps->bufferlessPushDescriptors = VK_TRUE;
				dbProps->allowSamplerImageViewPostSubmitCreation = VK_FALSE;
				dbProps->descriptorBufferOffsetAlignment = std::max<VkDeviceSize>(16, _metalFeatures.mtlConstantBufferAlignment);
				dbProps->maxDescriptorBufferBindings = 32;
				dbProps->maxResourceDescriptorBufferBindings = 32;
				dbProps->maxSamplerDescriptorBufferBindings = 32;
				dbProps->maxEmbeddedImmutableSamplerBindings = kMVKMaxDescriptorSetCount;
				dbProps->maxEmbeddedImmutableSamplers = getMaxSamplerCount();
				dbProps->bufferCaptureReplayDescriptorDataSize = 0;
				dbProps->imageCaptureReplayDescriptorDataSize = 0;
				dbProps->imageViewCaptureReplayDescriptorDataSize = 0;
				dbProps->samplerCaptureReplayDescriptorDataSize = 0;
				dbProps->accelerationStructureCaptureReplayDescriptorDataSize = 0;
				dbProps->samplerDescriptorSize = 8;
				dbProps->combinedImageSamplerDescriptorSize = 16;
				dbProps->sampledImageDescriptorSize = 8;
				dbProps->storageImageDescriptorSize = 8;
				dbProps->uniformTexelBufferDescriptorSize = 8;
				dbProps->robustUniformTexelBufferDescriptorSize = 8;
				dbProps->storageTexelBufferDescriptorSize = 8;
				dbProps->robustStorageTexelBufferDescriptorSize = 8;
				dbProps->uniformBufferDescriptorSize = 16;
				dbProps->robustUniformBufferDescriptorSize = 16;
				dbProps->storageBufferDescriptorSize = 16;
				dbProps->robustStorageBufferDescriptorSize = 16;
				dbProps->inputAttachmentDescriptorSize = 8;
				dbProps->accelerationStructureDescriptorSize = 8;
				const VkDeviceSize maxRange = std::min<VkDeviceSize>(_metalFeatures.maxMTLBufferSize, _memoryProperties.memoryHeaps[0].size);
				dbProps->maxSamplerDescriptorBufferRange = maxRange;
				dbProps->maxResourceDescriptorBufferRange = maxRange;
				dbProps->samplerDescriptorBufferAddressSpaceSize = _memoryProperties.memoryHeaps[0].size;
				dbProps->resourceDescriptorBufferAddressSpaceSize = _memoryProperties.memoryHeaps[0].size;
				dbProps->descriptorBufferAddressSpaceSize = _memoryProperties.memoryHeaps[0].size;
				break;
			}
			default:
				break;
		}
	}

	// Diagnostic second pass: dump the VALUES we just handed back for the property structs
	// that apps most often gate on. An app that inspects these and then refuses the device
	// without ever calling vkCreateDevice is reacting to one of these numbers.
	if (getMVKConfig().debugMode) {
		for (auto* next = (VkBaseOutStructure*)properties->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
					auto* p = (VkPhysicalDeviceDriverProperties*)next;
					MVKLogInfo("[diag] DRIVER_PROPERTIES driverID=%u name='%s' info='%s' conformance=%u.%u.%u.%u",
							   p->driverID, p->driverName, p->driverInfo,
							   p->conformanceVersion.major, p->conformanceVersion.minor,
							   p->conformanceVersion.subminor, p->conformanceVersion.patch);
					break;
				}
				case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
					auto* p = (VkPhysicalDeviceSubgroupProperties*)next;
					MVKLogInfo("[diag] SUBGROUP_PROPERTIES size=%u supportedStages=0x%x supportedOps=0x%x quadAllStages=%u",
							   p->subgroupSize, p->supportedStages, p->supportedOperations,
							   p->quadOperationsInAllStages);
					break;
				}
				case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
					auto* p = (VkPhysicalDeviceDescriptorIndexingProperties*)next;
					MVKLogInfo("[diag] DESCRIPTOR_INDEXING maxUpdateAfterBindDescriptorsInAllPools=%u",
							   p->maxUpdateAfterBindDescriptorsInAllPools);
					MVKLogInfo("[diag]   maxPerStageUpdateAfterBindResources=%u maxPerStageDescriptorUpdateAfterBindSampledImages=%u",
							   p->maxPerStageUpdateAfterBindResources,
							   p->maxPerStageDescriptorUpdateAfterBindSampledImages);
					MVKLogInfo("[diag]   maxDescriptorSetUpdateAfterBindSampledImages=%u maxDescriptorSetUpdateAfterBindStorageBuffers=%u",
							   p->maxDescriptorSetUpdateAfterBindSampledImages,
							   p->maxDescriptorSetUpdateAfterBindStorageBuffers);
					MVKLogInfo("[diag]   shaderSampledImageArrayNonUniformIndexingNative=%u runtimeDescriptorArrayNonUniform(sampled)=%u",
							   p->shaderSampledImageArrayNonUniformIndexingNative,
							   p->shaderStorageBufferArrayNonUniformIndexingNative);
					break;
				}
				case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
					auto* p = (VkPhysicalDeviceIDProperties*)next;
					MVKLogInfo("[diag] ID_PROPERTIES deviceLUIDValid=%u deviceNodeMask=%u",
							   p->deviceLUIDValid, p->deviceNodeMask);
					break;
				}
				default:
					break;
			}
		}
	}
}

template<typename HostImageCopyProps>
void MVKPhysicalDevice::populateHostImageCopyProperties(HostImageCopyProps* pHostImageCopyProps) {

	// Metal lacks the concept of image layouts, and so does not restrict
	// host copy transfers based on them. Assume all image layouts are supported.
	// TODO: As extensions that add layouts are implemented, this list should be extended.
	VkImageLayout supportedImgLayouts[] =  {
		VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_IMAGE_LAYOUT_PREINITIALIZED,
		VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
		VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
		VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	};
	uint32_t supportedImgLayoutsCnt = sizeof(supportedImgLayouts) / sizeof(VkImageLayout);

	// pCopySrcLayouts
	// If pCopySrcLayouts is NULL, return the number of supported layouts.
	if (pHostImageCopyProps->pCopySrcLayouts) {
		mvkCopy(pHostImageCopyProps->pCopySrcLayouts, supportedImgLayouts, min(pHostImageCopyProps->copySrcLayoutCount, supportedImgLayoutsCnt));
	} else {
		pHostImageCopyProps->copySrcLayoutCount = supportedImgLayoutsCnt;
	}

	// pCopyDstLayouts
	// If pCopyDstLayouts is NULL, return the number of supported layouts.
	if (pHostImageCopyProps->pCopyDstLayouts) {
		mvkCopy(pHostImageCopyProps->pCopyDstLayouts, supportedImgLayouts, min(pHostImageCopyProps->copyDstLayoutCount, supportedImgLayoutsCnt));
	} else {
		pHostImageCopyProps->copyDstLayoutCount = supportedImgLayoutsCnt;
	}

	// optimalTilingLayoutUUID
	// Since optimalTilingLayoutUUID is an uint8_t array, use Big-Endian byte ordering,
	// so a hex dump of the array is human readable in its parts.
	uint8_t* uuid = pHostImageCopyProps->optimalTilingLayoutUUID;
	size_t uuidComponentOffset = 0;
	mvkClear(uuid, VK_UUID_SIZE);

	// First 4 bytes contains GPU vendor ID.
	// Use Big-Endian byte ordering, so a hex dump is human readable
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(_properties.vendorID);
	uuidComponentOffset += sizeof(uint32_t);

	// Next 4 bytes contains GPU device ID
	// Use Big-Endian byte ordering, so a hex dump is human readable
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(_properties.deviceID);
	uuidComponentOffset += sizeof(uint32_t);

	// Next 4 bytes contains OS version
	*(MVKOSVersion*)&uuid[uuidComponentOffset] = mvkOSVersion();
	uuidComponentOffset += sizeof(MVKOSVersion);

	// Last 4 bytes are left zero

	// identicalMemoryTypeRequirements
	// Metal cannot use Private storage mode with host memory access.
	pHostImageCopyProps->identicalMemoryTypeRequirements = false;
}

// Since these are uint8_t arrays, use Big-Endian byte ordering,
// so a hex dump of the array is human readable in its parts.
void MVKPhysicalDevice::populateDeviceIDProperties(VkPhysicalDeviceVulkan11Properties* pVk11Props) {
	uint8_t* uuid;
	size_t uuidComponentOffset;

	//  ---- Device UUID ----------------------------------------------
	uuid = pVk11Props->deviceUUID;
	uuidComponentOffset = 0;
	mvkClear(uuid, VK_UUID_SIZE);

	// From Vulkan spec: deviceUUID must be universally unique for the device,
	// AND must be immutable for a given device across instances, processes,
	// driver APIs, driver versions, and system reboots.

	// First 4 bytes contains GPU vendor ID
	uint32_t vendorID = _properties.vendorID;
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(vendorID);
	uuidComponentOffset += sizeof(vendorID);

	// Next 4 bytes contains GPU device ID
	uint32_t deviceID = _properties.deviceID;
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(deviceID);
	uuidComponentOffset += sizeof(deviceID);

	// Last 8 bytes contain the GPU location identifier
	uint64_t locID = mvkGetLocationID(_mtlDevice);
	*(uint64_t*)&uuid[uuidComponentOffset] = NSSwapHostLongLongToBig(locID);
	uuidComponentOffset += sizeof(locID);

	// ---- Driver ID ----------------------------------------------
	uuid = pVk11Props->driverUUID;
	uuidComponentOffset = 0;
	mvkClear(uuid, VK_UUID_SIZE);

	// First 4 bytes contains MoltenVK prefix
	const char* mvkPfx = "MVK";
	size_t mvkPfxLen = strlen(mvkPfx);
	mvkCopy(&uuid[uuidComponentOffset], (uint8_t*)mvkPfx, mvkPfxLen);
	uuidComponentOffset += mvkPfxLen + 1;

	// Next 4 bytes contains MoltenVK version
	uint32_t mvkVersion = MVK_VERSION;
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(mvkVersion);
	uuidComponentOffset += sizeof(mvkVersion);

	// Next 4 bytes contains highest GPU capability supported by this device
	uint32_t gpuCap = getHighestGPUCapability();
	*(uint32_t*)&uuid[uuidComponentOffset] = NSSwapHostIntToBig(gpuCap);
	uuidComponentOffset += sizeof(gpuCap);

	// ---- Device LUID ------------------------
	*(uint64_t*)pVk11Props->deviceLUID = NSSwapHostLongLongToBig(_mtlDevice.registryID);
	pVk11Props->deviceNodeMask = 1;		// Per Vulkan spec
	pVk11Props->deviceLUIDValid = VK_TRUE;
}

void MVKPhysicalDevice::populateSubgroupProperties(VkPhysicalDeviceVulkan11Properties* pVk11Props) {
	pVk11Props->subgroupSize = _metalFeatures.maxSubgroupSize;
	pVk11Props->subgroupSupportedStages = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
	if (_features.tessellationShader) {
		pVk11Props->subgroupSupportedStages |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
	}
	if (supportsMeshShaders() && (_metalFeatures.simdPermute || _metalFeatures.quadPermute)) {
		pVk11Props->subgroupSupportedStages |= (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT);
	}
	pVk11Props->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT;
	if (_metalFeatures.simdPermute || _metalFeatures.quadPermute) {
		pVk11Props->subgroupSupportedOperations |= (VK_SUBGROUP_FEATURE_VOTE_BIT |
													VK_SUBGROUP_FEATURE_BALLOT_BIT |
													VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
													VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
													VK_SUBGROUP_FEATURE_ROTATE_BIT |
													VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT);
	}
	if (_metalFeatures.quadPermute && _metalFeatures.simdReduction) {
		pVk11Props->subgroupSupportedOperations |= VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
	}
	if (_metalFeatures.simdReduction) {
		pVk11Props->subgroupSupportedOperations |= VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
	}
	if (_metalFeatures.quadPermute) {
		pVk11Props->subgroupSupportedOperations |= VK_SUBGROUP_FEATURE_QUAD_BIT;
	}
	pVk11Props->subgroupQuadOperationsInAllStages = _metalFeatures.quadPermute;
}

void MVKPhysicalDevice::getFormatProperties(VkFormat format, VkFormatProperties* pFormatProperties) {
	*pFormatProperties = _pixelFormats.getVkFormatProperties(format);
	// Diagnostic: which format was probed, and what we told the app about it.
	if (getMVKConfig().debugMode) {
		MVKLogInfo("[diag] vkGetPhysicalDeviceFormatProperties format=%u linear=0x%x optimal=0x%x buffer=0x%x",
				   format, pFormatProperties->linearTilingFeatures,
				   pFormatProperties->optimalTilingFeatures, pFormatProperties->bufferFeatures);
	}
}

void MVKPhysicalDevice::getFormatProperties(VkFormat format, VkFormatProperties2KHR* pFormatProperties) {
	MVKDiagLogPNextChain("vkGetPhysicalDeviceFormatProperties2", pFormatProperties->pNext);
	pFormatProperties->sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2_KHR;

    for (auto* next = (VkBaseOutStructure*)pFormatProperties->pNext; next; next = next->pNext) {
        switch (next->sType) {
            case VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: {
                auto* properties3 = (VkFormatProperties3*)next;
                auto& properties = _pixelFormats.getVkFormatProperties3(format);
                properties3->linearTilingFeatures = properties.linearTilingFeatures;
                properties3->optimalTilingFeatures = properties.optimalTilingFeatures;
                properties3->bufferFeatures = properties.bufferFeatures;
                break;
            }
            default:
                break;
        }
    }

	getFormatProperties(format, &pFormatProperties->formatProperties);
}

void MVKPhysicalDevice::getMultisampleProperties(VkSampleCountFlagBits samples,
												 VkMultisamplePropertiesEXT* pMultisampleProperties) {
	if (pMultisampleProperties) {
		pMultisampleProperties->maxSampleLocationGridSize = (mvkIsOnlyAnyFlagEnabled(samples, _metalFeatures.supportedSamplePosCounts)
															 ? kMVKSampleLocationPixelGridSize
															 : kMVKSampleLocationPixelGridSizeNotSupported);
	}
}

static bool mvkImageUsageSupportedForTiling(MVKPixelFormats& pixelFormats,
										   VkFormat format,
										   VkImageTiling tiling,
										   VkImageUsageFlags usage) {
	constexpr VkImageUsageFlags supportedUsageFlags = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
	if (usage & ~supportedUsageFlags) {
		return false;
	}

	auto& formatProps = pixelFormats.getVkFormatProperties3(format);
	VkFlags64 formatFeatures = tiling == VK_IMAGE_TILING_LINEAR ? formatProps.linearTilingFeatures : formatProps.optimalTilingFeatures;
	if (formatFeatures == 0) {
		return false;
	}
	static const std::pair<VkFlags, VkFlags64> usageFeatureCombos[] = {
		{VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT},
		{VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT},
		{VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT},
		{VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT},
		{VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT},
		{VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT},
		{VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT},
		{VK_IMAGE_USAGE_HOST_TRANSFER_BIT, VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT},
	};
	for (auto combo : usageFeatureCombos) {
		if (mvkIsAnyFlagEnabled(usage, combo.first) &&
			!mvkIsAnyFlagEnabled(formatFeatures, combo.second)) {
			return false;
		}
	}
	return true;
}

VkResult MVKPhysicalDevice::getImageFormatProperties(VkFormat format,
													 VkImageType type,
													 VkImageTiling tiling,
													 VkImageUsageFlags usage,
													 VkImageCreateFlags flags,
													 VkImageFormatProperties* pImageFormatProperties) {

	if ( !_pixelFormats.isSupported(format) ) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }

	if ( !pImageFormatProperties ) { return VK_SUCCESS; }

	mvkClear(pImageFormatProperties);

	// Usage flags not recognized by MoltenVK or unsupported for format+tiling should result in VK_ERROR_FORMAT_NOT_SUPPORTED.
	if (!mvkImageUsageSupportedForTiling(_pixelFormats, format, tiling, usage)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	// These features require placement heaps to alias textures.
	const auto placementHeapFlags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
	                                VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
	                                VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
	if (!_metalFeatures.placementHeaps && mvkIsAnyFlagEnabled(flags, placementHeapFlags)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	// Subresource offsets for block texel views are tuned for Apple Silicon GPUs.
	if (!_gpuCapabilities.isAppleGPU && mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	// Metal does not support split-instance images.
	if (mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	if (mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT) &&
		!mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	MVKFormatType mvkFmt = _pixelFormats.getFormatType(format);
	bool isChromaSubsampled = _pixelFormats.getChromaSubsamplingPlaneCount(format) > 0;
	bool isMultiPlanar = _pixelFormats.getChromaSubsamplingPlaneCount(format) > 1;
	bool isBGRG = isChromaSubsampled && !isMultiPlanar && _pixelFormats.getBlockTexelSize(format).width > 1;
	bool hasAttachmentUsage = mvkIsAnyFlagEnabled(usage, (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
														  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
														  VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
														  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));

	// Disjoint memory requires a multiplanar format.
	if (!isMultiPlanar && mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_DISJOINT_BIT)) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	VkPhysicalDeviceLimits* pLimits = &_properties.limits;
	VkExtent3D maxExt = { 1, 1, 1};
	uint32_t maxLevels = 1;
	uint32_t maxLayers = hasAttachmentUsage ? pLimits->maxFramebufferLayers : pLimits->maxImageArrayLayers;

	bool supportsMSAA =  mvkAreAllFlagsEnabled(_pixelFormats.getCapabilities(format), kMVKMTLFmtCapsMSAA);
	VkSampleCountFlags sampleCounts = supportsMSAA ? _metalFeatures.supportedSampleCounts : VK_SAMPLE_COUNT_1_BIT;

	switch (type) {
		case VK_IMAGE_TYPE_1D:
			maxExt.height = 1;
			maxExt.depth = 1;
			if (!getMVKConfig().texture1DAs2D) {
				maxExt.width = pLimits->maxImageDimension1D;
				maxLevels = 1;
				sampleCounts = VK_SAMPLE_COUNT_1_BIT;

				// Metal does not allow native 1D textures to be used as attachments
				if (hasAttachmentUsage ) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }

				// Metal does not allow linear tiling on native 1D textures
				if (tiling == VK_IMAGE_TILING_LINEAR) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }

				// Metal does not allow compressed or depth/stencil formats on native 1D textures
				if (mvkFmt == kMVKFormatDepthStencil) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				if (mvkFmt == kMVKFormatCompressed) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				if (isChromaSubsampled) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				break;
			}

			// A 420 1D image doesn't make much sense.
			if (isChromaSubsampled && _pixelFormats.getBlockTexelSize(format).height > 1) {
				return VK_ERROR_FORMAT_NOT_SUPPORTED;
			}
			// Vulkan doesn't allow 1D multisampled images.
			sampleCounts = VK_SAMPLE_COUNT_1_BIT;
			/* fallthrough */
		case VK_IMAGE_TYPE_2D:
			if (mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ) {
				// Chroma-subsampled cube images aren't supported.
				if (isChromaSubsampled) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				// 1D cube images aren't supported.
				if (type == VK_IMAGE_TYPE_1D) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				maxExt.width = pLimits->maxImageDimensionCube;
				maxExt.height = pLimits->maxImageDimensionCube;
			} else {
				maxExt.width = pLimits->maxImageDimension2D;
				maxExt.height = (type == VK_IMAGE_TYPE_1D ? 1 : pLimits->maxImageDimension2D);
			}
			maxExt.depth = 1;
			if (tiling == VK_IMAGE_TILING_LINEAR) {
				// Linear textures have additional restrictions under Metal:
				// - They may not be depth/stencil, compressed, or chroma subsampled textures.
				//   We allow multi-planar formats because those internally use non-subsampled formats.
				if (mvkFmt == kMVKFormatDepthStencil || mvkFmt == kMVKFormatCompressed || isBGRG) {
					return VK_ERROR_FORMAT_NOT_SUPPORTED;
				}
				// - On macOS IMR GPUs, Linear textures may not be used as framebuffer attachments.
				if (hasAttachmentUsage && !_metalFeatures.renderLinearTextures) { return VK_ERROR_FORMAT_NOT_SUPPORTED; }
				// Linear textures may only have one mip level, layer & sample.
				maxLevels = 1;
				maxLayers = 1;
				sampleCounts = VK_SAMPLE_COUNT_1_BIT;
			} else {
				VkFormatProperties3& fmtProps = _pixelFormats.getVkFormatProperties3(format);
				// Compressed multisampled textures aren't supported.
				// Chroma-subsampled multisampled textures aren't supported.
				// Multisampled cube textures aren't supported.
				// Non-renderable multisampled textures aren't supported.
				if (mvkFmt == kMVKFormatCompressed || isChromaSubsampled ||
					mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ||
					!mvkIsAnyFlagEnabled(fmtProps.optimalTilingFeatures, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) ) {
					sampleCounts = VK_SAMPLE_COUNT_1_BIT;
				}
				// BGRG and GBGR images may only have one mip level and one layer.
				// Other chroma subsampled formats may have multiple mip levels, but still only one layer.
				if (isChromaSubsampled) {
					maxLevels = isBGRG ? 1 : mvkMipmapLevels3D(maxExt);
					maxLayers = 1;
				} else {
					maxLevels = mvkMipmapLevels3D(maxExt);
				}
			}
			break;

		case VK_IMAGE_TYPE_3D:
			// Metal does not allow linear tiling on 3D textures
			if (tiling == VK_IMAGE_TILING_LINEAR) {
				return VK_ERROR_FORMAT_NOT_SUPPORTED;
			}
			// Metal does not allow compressed or depth/stencil formats on 3D textures
			if (mvkFmt == kMVKFormatDepthStencil || isChromaSubsampled
				|| (mvkFmt == kMVKFormatCompressed && !_metalFeatures.native3DCompressedTextures)) {
				return VK_ERROR_FORMAT_NOT_SUPPORTED;
			}
			// ETC2 and EAC formats aren't supported for 3D textures.
			switch (format) {
				case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
				case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
				case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
				case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
				case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
				case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
				case VK_FORMAT_EAC_R11_UNORM_BLOCK:
				case VK_FORMAT_EAC_R11_SNORM_BLOCK:
				case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
				case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
					return VK_ERROR_FORMAT_NOT_SUPPORTED;
				default:
					break;
			}
			maxExt.width = pLimits->maxImageDimension3D;
			maxExt.height = pLimits->maxImageDimension3D;
			maxExt.depth = pLimits->maxImageDimension3D;
			maxLevels = mvkMipmapLevels3D(maxExt);
			maxLayers = 1;
			sampleCounts = VK_SAMPLE_COUNT_1_BIT;
			break;

		default:
			return VK_ERROR_FORMAT_NOT_SUPPORTED;	// Illegal VkImageType
	}

	if (mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
		sampleCounts = VK_SAMPLE_COUNT_1_BIT;
	}
	if (mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
		if (!supportsPlacementSparseImage(format, type, tiling, VK_SAMPLE_COUNT_1_BIT, usage, flags,
										  mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT), nullptr)) {
			return VK_ERROR_FORMAT_NOT_SUPPORTED;
		}
	}

	pImageFormatProperties->maxExtent = maxExt;
	pImageFormatProperties->maxMipLevels = maxLevels;
	pImageFormatProperties->maxArrayLayers = maxLayers;
	pImageFormatProperties->sampleCounts = sampleCounts;
	pImageFormatProperties->maxResourceSize = kMVKUndefinedLargeUInt64;

	return VK_SUCCESS;
}

// MVK_PHYSDEV_TEST_FORCE_IDENTICAL_LAYOUT=1 restores the UNCONDITIONAL
// `identicalMemoryLayout = VK_TRUE` this driver shipped until, on the SAME binary as the fix.
// Diagnostic toggle: a previous build cannot isolate this hunk on the same binary
// for a record that ships WITH the fix, and no archived build has this knob, so the 2x2's pre-fix
// cell has to be reachable here. With it armed, the driver advertises an identical memory layout
// for a class whose steering guarantees is NOT identical, and the aliased readbacks of the two
// twins disagree — which is exactly the eight
// dEQP-VK.image.host_image_copy.identical_memory_layout.optimal.* failures names.
static bool mvkPhysDevForceIdenticalLayout() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool force = [] {
		const char* s = getenv("MVK_PHYSDEV_TEST_FORCE_IDENTICAL_LAYOUT");
		return mvkTestKnobOn(s);
	}();
	return force;
#else
	return false;
#endif
}

// THE QUERY-TIME TWIN OF the `needsLinearHostShadow`, AND THE ONLY REASON
// VkHostImageCopyDevicePerformanceQuery::identicalMemoryLayout can be answered honestly.
//
// Keep this predicate in sync with the host-copy steering logic.
// pins the steering EXACTLY (test) and this predicate EXACTLY (test) precisely so that neither
// can move alone; the runtime binding is the regression arm of tests
// aliased host-delivery checks asserting the answer against what an aliased VkBuffer reads.
//
// THE CONJUNCT MAP, term by term, against MVKImage.mm's steering:
//   placementHeaps                        <- the placement arm's own `dvcMem->getMTLHeap()`
//                                            precondition; with MVK_CONFIG_USE_MTLHEAP=0 no image
//                                            is placed, both twins are standalone, and the layouts
//                                            ARE identical (MEASURED: all 8 optimal cases pass).
//   usage & HOST_TRANSFER                 <- conjunct 1, verbatim. `usage` at the call site has
//                                            already absorbed VkImageStencilUsageCreateInfo.
//   (isMemoryHostAccessible())            <- conjunct 2, IMPLIED and not re-derived here:
//                                            MVKImage::getMemoryRequirements() disables every
//                                            private memory type for a HOST_TRANSFER image ("the
//                                            memory cannot be private"), so such an image can only
//                                            ever be bound to host-visible memory. That line is
//                                            the load-bearing step of this whole mapping.
//   tiling != VK_IMAGE_TILING_LINEAR      <- conjunct 3 `!_isLinear`. ⚠ RESIDUE, STATED: _isLinear
//                                            is the VALIDATED linearity, and MVKImage::validateLinear
//                                            can demote a LINEAR request (3D, mip>1, layers>1, MSAA,
//                                            depth/stencil, compressed, non-renderable linear
//                                            attachment). For those shapes this answers TRUE where
//                                            the image would in fact be steered — OPTIMISTIC, and
// the same state as before, not a new one. Every
//                                            such shape is NotSupported for HOST_TRANSFER on this
//                                            device today, so no CTS case reaches it.
//   (!_isLinearForAtomics)                <- conjunct 4, OMITTED. It needs STORAGE usage plus an
//                                            R32 format and no Vulkan query exposes it; omitting it
//                                            answers FALSE where the image would in fact be placed,
//                                            which is CONSERVATIVE. The CTS throws NotSupported on
//                                            FALSE and can never fail on it.
//   !(flags & 2D_ARRAY|2D_VIEW)           <- conjunct 5, the exact flag set MVKImage.mm assigns
//                                            _is2DViewOn3DImageCompatible from (offheapexc test).
//   !(flags & BLOCK_TEXEL_VIEW)           <- conjunct 6, likewise for _isBlockTexelViewCompatible
//                                            (offheapexc test).
//   !mvkImagePlaneNoHostShadowGuard()     <- conjunct 7, THE SAME FUNCTION, not a copy of it. With
//                                            the knob armed the image IS placed and VK_TRUE is then
//                                            the honest answer.
// Depth/stencil is a second CONSERVATIVE residue: the placement arm also requires
// `!_image->getIsDepthStencil()`, so neither twin of a D/S pair is ever placed and their layouts do
// agree — this predicate says FALSE for them anyway. Both D/S cases in the CTS group are already
// NotSupported for other reasons, so nothing moves; being conservative on an optimisation hint is
// safe in a way that being optimistic is not.
static bool mvkHostCopyLayoutIsIdentical(VkImageTiling tiling, VkImageUsageFlags usage,
										 VkImageCreateFlags flags, bool placementHeaps) {
	return !(placementHeaps && mvkIsAnyFlagEnabled(usage, VK_IMAGE_USAGE_HOST_TRANSFER_BIT) && tiling != VK_IMAGE_TILING_LINEAR && !mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT | VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) && !mvkIsAnyFlagEnabled(flags, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) && !mvkImagePlaneNoHostShadowGuard());
}

bool MVKPhysicalDevice::supportsPlacementSparseImage(VkFormat format,
													 VkImageType type,
													 VkImageTiling tiling,
													 VkSampleCountFlagBits samples,
													 VkImageUsageFlags usage,
													 VkImageCreateFlags flags,
													 bool residencyRequired,
													 VkExtent3D* pOutGranularity) {
	if (pOutGranularity) { *pOutGranularity = { 0, 0, 0 }; }
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (!_metalFeatures.placementSparse) { return false; }
	if (!_pixelFormats.isSupported(format)) { return false; }
	if (tiling != VK_IMAGE_TILING_OPTIMAL) { return false; }
	if (_pixelFormats.getVkFormatProperties3(format).optimalTilingFeatures == 0) { return false; }
	if (type != VK_IMAGE_TYPE_1D && type != VK_IMAGE_TYPE_2D && type != VK_IMAGE_TYPE_3D) { return false; }
	if (_pixelFormats.getChromaSubsamplingPlaneCount(format) > 0) { return false; }
	if (!mvkImageUsageSupportedForTiling(_pixelFormats, format, tiling, usage)) { return false; }
	if (mvkIsAnyFlagEnabled(usage, VK_IMAGE_USAGE_HOST_TRANSFER_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) { return false; }
	if (mvkIsAnyFlagEnabled(flags, (VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT |
									VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
									VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
									VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
									VK_IMAGE_CREATE_DISJOINT_BIT))) {
		return false;
	}

	MTLPixelFormat mtlPixFmt = _pixelFormats.getMTLPixelFormat(format);
	if (mtlPixFmt == MTLPixelFormatInvalid) { return false; }

	if (residencyRequired) {
		if (type != VK_IMAGE_TYPE_2D) { return false; }
		if (samples != VK_SAMPLE_COUNT_1_BIT) { return false; }
		MVKFormatType mvkFmt = _pixelFormats.getFormatType(format);
		if (mvkFmt == kMVKFormatDepthStencil || mvkFmt == kMVKFormatCompressed) { return false; }
		uint32_t bytesPerBlock = _pixelFormats.getBytesPerBlock(format);
		if (bytesPerBlock == 0 || bytesPerBlock > 16 || !mvkIsPowerOfTwo(bytesPerBlock)) { return false; }
	}

	if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
		if (type == VK_IMAGE_TYPE_2D) {
			MTLTextureType tileTexType = (samples == VK_SAMPLE_COUNT_1_BIT) ? MTLTextureType2D : MTLTextureType2DMultisample;
			MTLSize tileSz = [_mtlDevice sparseTileSizeWithTextureType: tileTexType
														   pixelFormat: mtlPixFmt
														   sampleCount: (NSUInteger)mvkSampleCountFromVkSampleCountFlagBits(samples)
														sparsePageSize: MTLSparsePageSize64];
			if (tileSz.width == 0 || tileSz.height == 0 || tileSz.depth == 0) {
				if (residencyRequired || samples != VK_SAMPLE_COUNT_1_BIT) { return false; }
			} else if (pOutGranularity) {
				*pOutGranularity = { (uint32_t)tileSz.width, (uint32_t)tileSz.height, (uint32_t)tileSz.depth };
			}
		} else if (residencyRequired) {
			return false;
		}
		return true;
	}
#endif
	return false;
}

void MVKPhysicalDevice::getSparseImageFormatProperties(VkFormat format,
													   VkImageType type,
													   VkSampleCountFlagBits samples,
													   VkImageUsageFlags usage,
													   VkImageTiling tiling,
													   uint32_t* pPropertyCount,
													   VkSparseImageFormatProperties* pProperties) {
	if (!pPropertyCount) { return; }

	VkExtent3D granularity = {};
	if (!supportsPlacementSparseImage(format, type, tiling, samples, usage, 0, true, &granularity)) {
		*pPropertyCount = 0;
		return;
	}

	if (!pProperties) {
		*pPropertyCount = 1;
		return;
	}

	if (*pPropertyCount == 0) { return; }

	pProperties[0].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	pProperties[0].imageGranularity = granularity;
	pProperties[0].flags = 0;
	*pPropertyCount = 1;
}

void MVKPhysicalDevice::getSparseImageFormatProperties(const VkPhysicalDeviceSparseImageFormatInfo2* pFormatInfo,
													   uint32_t* pPropertyCount,
													   VkSparseImageFormatProperties2* pProperties) {
	if (!pFormatInfo || !pPropertyCount) { return; }
	if (!pProperties) {
		getSparseImageFormatProperties(pFormatInfo->format, pFormatInfo->type, pFormatInfo->samples,
									   pFormatInfo->usage, pFormatInfo->tiling, pPropertyCount, nullptr);
		return;
	}

	VkSparseImageFormatProperties props = {};
	uint32_t cnt = (*pPropertyCount > 0) ? 1 : 0;
	getSparseImageFormatProperties(pFormatInfo->format, pFormatInfo->type, pFormatInfo->samples,
								   pFormatInfo->usage, pFormatInfo->tiling, &cnt, cnt ? &props : nullptr);
	*pPropertyCount = cnt;
	if (cnt > 0) {
		pProperties[0].sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2;
		pProperties[0].properties = props;
	}
}

VkResult MVKPhysicalDevice::getImageFormatProperties(const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
													 VkImageFormatProperties2* pImageFormatProperties) {

	auto usage = pImageFormatInfo->usage;
	bool isExtMemUnsupported = false;
	for (const auto* nextInfo = (VkBaseInStructure*)pImageFormatInfo->pNext; nextInfo; nextInfo = nextInfo->pNext) {
		switch (nextInfo->sType) {
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO: {
				// Return information about external memory support for Metal and host handles.
				// Per Vulkan spec, handleType == 0 behaves as if VkPhysicalDeviceExternalImageFormatInfo were absent,
				// while an incompatible non-zero handleType returns VK_ERROR_FORMAT_NOT_SUPPORTED.
				auto* pExtImgFmtInfo = (VkPhysicalDeviceExternalImageFormatInfo*)nextInfo;
				if (pExtImgFmtInfo->handleType) {
					auto& extMemProps = getExternalImageProperties(pImageFormatInfo->format,
																   pExtImgFmtInfo->handleType,
																   pImageFormatInfo->flags);
					isExtMemUnsupported = !(extMemProps.compatibleHandleTypes & pExtImgFmtInfo->handleType);
					for (auto* nextProps = (VkBaseOutStructure*)pImageFormatProperties->pNext; nextProps; nextProps = nextProps->pNext) {
						if (nextProps->sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) {
							auto* pExtImgFmtProps = (VkExternalImageFormatProperties*)nextProps;
							pExtImgFmtProps->externalMemoryProperties = extMemProps;
						}
					}
				}
				break;
			}
			case VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO: {
				// If the format includes a stencil component, combine any separate stencil usage with non-stencil usage.
				if (_pixelFormats.isStencilFormat(_pixelFormats.getMTLPixelFormat(pImageFormatInfo->format))) {
					usage |= ((VkImageStencilUsageCreateInfo*)nextInfo)->stencilUsage;
				}
				break;
			}
			default:
				break;
		}
	}

    for (const auto* nextProps = (VkBaseInStructure*)pImageFormatProperties->pNext; nextProps; nextProps = nextProps->pNext) {
        switch (nextProps->sType) {
            case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES: {
                auto* samplerYcbcrConvProps = (VkSamplerYcbcrConversionImageFormatProperties*)nextProps;
                samplerYcbcrConvProps->combinedImageSamplerDescriptorCount = std::max(_pixelFormats.getChromaSubsamplingPlaneCount(pImageFormatInfo->format), (uint8_t)1u);
                break;
            }
			case VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY: {
				// Upstream's comment here read "Under Metal, VK_IMAGE_USAGE_HOST_TRANSFER_BIT does not
				// affect either memory layout or access, therefore, both identicalMemoryLayout and
				// optimalDeviceAccess should be VK_TRUE." ⚠ THAT PREMISE STOPPED
				// BEING TRUE WHEN LANDED, AND THE FORK ADVERTISED A LAYOUT IT GUARANTEES IS NOT
				// IDENTICAL FOR SEVEN WEEKS. Since MVKImage.mm's `needsLinearHostShadow`, the usage bit
				// IS a conjunct of whether the image's texture lives inside the VkDeviceMemory it is
				// bound to: the HOST_TRANSFER twin is refused the placement heap and gets a standalone
				// MTLTexture, while its non-HOST_TRANSFER twin is placed. MEASURED, single-process
				// deqp-vk, the 20-case sub-tree: on the pre-fix build the eight
				// dEQP-VK.image.host_image_copy.identical_memory_layout.optimal.* cases each Fail as
				// "Base image and host copy image data differs at byte 0: 0xNN vs 0x00" — the CTS
				// aliases a VkBuffer over each image's own memory and compares, having OPTED IN at
				// vktImageHostImageCopyTests.cpp:2649 on the strength of this very answer. It calls no
				// host-copy entry point at all, so the defect was never in a copy path.
				//
				// ⚠ optimalDeviceAccess STAYS VK_TRUE, and that is not laziness. QueryTestInstance
				// (vktImageHostImageCopyTests.cpp:2137-2147) FAILS a block-compressed format whose
				// query returned VK_SUCCESS with optimalDeviceAccess != VK_TRUE, and
				// host_image_copy.query.optimal.bc5_snorm_block / bc7_unorm_block are live passes in
				// host-image-copy conformance queries. The spec's one-way implication at :2126 (identicalMemoryLayout TRUE
				// implies optimalDeviceAccess TRUE) is satisfied by narrowing identicalMemoryLayout
				// alone. Whether "device access is optimal" is still the right word for a standalone
				// private texture is a live tension, recorded rather than resolved: the CTS requires
				// TRUE for BC formats, so the answer is not available regardless.
				auto* hostImgCopyPerfQry = (VkHostImageCopyDevicePerformanceQuery*)nextProps;
				hostImgCopyPerfQry->optimalDeviceAccess = VK_TRUE;
				hostImgCopyPerfQry->identicalMemoryLayout =
					(mvkPhysDevForceIdenticalLayout() ||
					 mvkHostCopyLayoutIsIdentical(pImageFormatInfo->tiling, usage,
												  pImageFormatInfo->flags,
												  _metalFeatures.placementHeaps)) ? VK_TRUE : VK_FALSE;
				break;
			}
            default:
                break;
        }
    }

	if ( !_pixelFormats.isSupported(pImageFormatInfo->format) || isExtMemUnsupported ) {
		return VK_ERROR_FORMAT_NOT_SUPPORTED;
	}

	return getImageFormatProperties(pImageFormatInfo->format, pImageFormatInfo->type,
									pImageFormatInfo->tiling, usage,
									pImageFormatInfo->flags,
									&pImageFormatProperties->imageFormatProperties);
}

static constexpr VkBufferCreateFlags kMVKSparseBufferFlags = (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
															  VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
															  VK_BUFFER_CREATE_SPARSE_ALIASED_BIT);

static constexpr VkImageCreateFlags kMVKSparseImageFlags = (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
															VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
															VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);

// Diagnostic override re-exposing external memory handles on sparse resources.
static bool mvkSparseTestAllowExternalMemory() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool allow = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_ALLOW_EXTERNAL_MEMORY"));
	return allow;
#else
	return false;
#endif
}

bool MVKPhysicalDevice::sparseTestAllowsExternalMemory() const {
	return mvkSparseTestAllowExternalMemory();
}

void MVKPhysicalDevice::getExternalBufferProperties(const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
													VkExternalBufferProperties* pExternalBufferProperties) {
	pExternalBufferProperties->externalMemoryProperties = getExternalBufferProperties(pExternalBufferInfo->handleType,
																					  pExternalBufferInfo->flags);
}

static const VkExternalMemoryProperties _emptyExtMemProps = {};

const VkExternalMemoryProperties& MVKPhysicalDevice::getExternalBufferProperties(VkExternalMemoryHandleTypeFlagBits handleType,
																				 VkBufferCreateFlags flags) const {
	// Sparse buffers bind 64 KiB placement-sparse pages via vkQueueBindSparse and cannot be backed by external handles.
	if (mvkIsAnyFlagEnabled(flags, kMVKSparseBufferFlags) && !mvkSparseTestAllowExternalMemory()) {
		return _emptyExtMemProps;
	}
	switch (handleType) {
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT:
			return _hostPointerExternalMemoryProperties;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
			return _mtlBufferExternalMemoryProperties;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
			return _mtlBufferHeapExternalMemoryProperties;
		default:
			return _emptyExtMemProps;
	}
}

const VkExternalMemoryProperties& MVKPhysicalDevice::getExternalImageProperties(VkFormat format,
																				VkExternalMemoryHandleTypeFlagBits handleType,
																				VkImageCreateFlags flags) const {
	// Sparse images bind 64 KiB placement-sparse tiles/pages via vkQueueBindSparse (never dedicated allocations;
	// VUID-VkMemoryDedicatedAllocateInfo-image-01434) and cannot be backed by external handles.
	if (mvkIsAnyFlagEnabled(flags, kMVKSparseImageFlags) && !mvkSparseTestAllowExternalMemory()) {
		return _emptyExtMemProps;
	}
	switch (handleType) {
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT:
			return _hostPointerExternalMemoryProperties;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT:
			// We cannot export images that have no Metal counterparts. This is because we are emulating them via multiple MTLTextures
			// and we would require to export multiple MTLTextures.
			if (const_cast<MVKPixelFormats&>(_pixelFormats).getChromaSubsamplingPlaneCount(format) > 1u)
				return _emptyExtMemProps;
			return _mtlTextureExternalMemoryProperties;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
			return _mtlTextureHeapExternalMemoryProperties;
		default:
			return _emptyExtMemProps;
	}
}

uint32_t MVKPhysicalDevice::getExternalResourceMemoryTypeBits(VkExternalMemoryHandleTypeFlagBits handleType,
															  const void* handle) const {
	// MTLBuffer and MTLTextures are resources. MTLHeap is not according to Metal
	const bool isResource = handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
	const MTLStorageMode storageMode = isResource ? ((id<MTLResource>)handle).storageMode : ((id<MTLHeap>)handle).storageMode;
	uint32_t memoryTypeBits = 0u;
	switch (storageMode) {
	case MTLStorageModeShared:
		memoryTypeBits = _hostCoherentMemoryTypes;
		break;
#if MVK_MACOS
	case MTLStorageModeManaged:
		memoryTypeBits = _hostVisibleMemoryTypes;
		break;
#endif
	case MTLStorageModePrivate:
		memoryTypeBits = _privateMemoryTypes;
		break;
	case MTLStorageModeMemoryless:
		memoryTypeBits = _lazilyAllocatedMemoryTypes;
		break;
	default:
		// This should never be reached, but just to be future-proof
		break;
	};
	return memoryTypeBits;
}

static const VkExternalFenceProperties _emptyExtFenceProps = {VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES, nullptr, 0, 0, 0};

void MVKPhysicalDevice::getExternalFenceProperties(const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
												   VkExternalFenceProperties* pExternalFenceProperties) {
	void* next = pExternalFenceProperties->pNext;
	*pExternalFenceProperties = _emptyExtFenceProps;
	pExternalFenceProperties->pNext = next;
}

static const VkExternalSemaphoreProperties _emptyExtSemProps = {VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES, nullptr, 0, 0, 0};

void MVKPhysicalDevice::getExternalSemaphoreProperties(const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
													   VkExternalSemaphoreProperties* pExternalSemaphoreProperties) {
	void* next = pExternalSemaphoreProperties->pNext;
	*pExternalSemaphoreProperties = _emptyExtSemProps;
	pExternalSemaphoreProperties->pNext = next;
}

VkResult MVKPhysicalDevice::getCalibrateableTimeDomains(uint32_t* pTimeDomainCount, VkTimeDomainEXT* pTimeDomains) {
	if (!pTimeDomains) {
		*pTimeDomainCount = kMaxTimeDomains;
		return VK_SUCCESS;
	}
	// XXX CLOCK_MONOTONIC_RAW is mach_continuous_time(), but
	// -[MTLDevice sampleTimestamps:gpuTimestamp:] returns the CPU
	// timestamp in the mach_absolute_time() domain, which is CLOCK_UPTIME_RAW
	// (cf. Libc/gen/clock_gettime.c).
	static const VkTimeDomainEXT domains[] = { VK_TIME_DOMAIN_DEVICE_EXT, VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_EXT };
	std::copy_n(domains, min(*pTimeDomainCount, kMaxTimeDomains), pTimeDomains);
	if (*pTimeDomainCount < kMaxTimeDomains) { return VK_INCOMPLETE; }
	*pTimeDomainCount = kMaxTimeDomains;
	return VK_SUCCESS;
}

VkResult MVKPhysicalDevice::getToolProperties(uint32_t* pToolCount, VkPhysicalDeviceToolProperties* pToolProperties) {
	// Metal does not currently have a standard way to detect attached tools, so report nothing.
	*pToolCount = 0;
	return VK_SUCCESS;
}


#pragma mark Surfaces

// restores pre-fix unvalidated surface/queueFamilyIndex check for regression testing.
static bool mvkWsiTestSkipSurfaceValidation() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_WSI_TEST_SKIP_SURFACE_VALIDATION"));
#else
	return false;
#endif
}

VkResult MVKPhysicalDevice::getSurfaceSupport(uint32_t queueFamilyIndex,
											  MVKSurface* surface,
											  VkBool32* pSupported) {
    // Check whether this is a headless device
    bool isHeadless = false;
#if MVK_MACOS
    isHeadless = _mtlDevice.isHeadless;
#endif

	if (mvkWsiTestSkipSurfaceValidation()) {
		*pSupported = isHeadless ? (surface && surface->isHeadless()) : wasConfigurationSuccessful();
		return *pSupported ? VK_SUCCESS : (surface ? surface->getConfigurationResult() : getConfigurationResult());
	}

	// If this device is headless, the surface must be headless, and lost surfaces must report
	// VK_ERROR_SURFACE_LOST_KHR rather than masking behind physical-device configuration state.
	bool isSurfaceSupported = surface && wasConfigurationSuccessful() && surface->wasConfigurationSuccessful() && (!isHeadless || surface->isHeadless());
	if ( !isSurfaceSupported ) {
		*pSupported = VK_FALSE;
		return (surface && !surface->wasConfigurationSuccessful()) ? surface->getConfigurationResult() : getConfigurationResult();
	}

	// Every valid Metal queue family can schedule presentDrawable:, and VK_EXT_metal_surface /
	// VK_EXT_headless_surface define presentation support as universal across all queue families
	// (dEQP-VK.wsi.{metal,headless}.surface.query_presentation_support). Reject only out-of-bounds
	// queueFamilyIndex values with VK_FALSE while keeping valid specialized CT/T queue families
	// WSI-conformant.
	auto qFams = getQueueFamilies();
	if (queueFamilyIndex >= qFams.size()) {
		*pSupported = VK_FALSE;
		return VK_SUCCESS;
	}

	*pSupported = VK_TRUE;
	return VK_SUCCESS;
}

VkResult MVKPhysicalDevice::getSurfaceCapabilities(VkSurfaceKHR surface,
												   VkSurfaceCapabilitiesKHR* pSurfaceCapabilities) {
	VkPhysicalDeviceSurfaceInfo2KHR surfaceInfo;
	surfaceInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR;
	surfaceInfo.pNext = nullptr;
	surfaceInfo.surface = surface;

	VkSurfaceCapabilities2KHR surfaceCaps;
	surfaceCaps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR;
	surfaceCaps.pNext = nullptr;
	surfaceCaps.surfaceCapabilities = *pSurfaceCapabilities;

	VkResult rslt = getSurfaceCapabilities(&surfaceInfo, &surfaceCaps);

	*pSurfaceCapabilities = surfaceCaps.surfaceCapabilities;

	return rslt;
}

VkResult MVKPhysicalDevice::getSurfaceCapabilities(	const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
												   VkSurfaceCapabilities2KHR* pSurfaceCapabilities) {

	// Retrieve the present mode if it is supplied in this query.
	VkPresentModeKHR presentMode = VK_PRESENT_MODE_MAX_ENUM_KHR;
	for (auto* next = (const VkBaseInStructure*)pSurfaceInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR: {
				presentMode = ((VkSurfacePresentModeKHR*)next)->presentMode;
				break;
			}
			default:
				break;
		}
	}

	// Retrieve the scaling and present mode compatibility structs if they are supplied in this query.
	VkSurfacePresentScalingCapabilitiesKHR* pScalingCaps = nullptr;
	VkSurfacePresentModeCompatibilityKHR* pCompatibility = nullptr;
	for (auto* next = (VkBaseOutStructure*)pSurfaceCapabilities->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
				pScalingCaps = (VkSurfacePresentScalingCapabilitiesKHR*)next;
				break;
			}
			case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
				pCompatibility = (VkSurfacePresentModeCompatibilityKHR*)next;
				break;
			}
			case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
				// Not supported.
				((VkSurfaceProtectedCapabilitiesKHR*)next)->supportsProtected = false;
				break;
			}
			case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR: {
				((VkSurfaceCapabilitiesPresentId2KHR*)next)->presentId2Supported = true;
				break;
			}
			case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR: {
				((VkSurfaceCapabilitiesPresentWait2KHR*)next)->presentWait2Supported = true;
				break;
			}
			default:
				break;
		}
	}

	// The CAlayer underlying the surface must be a CAMetalLayer.
	MVKSurface* surface = (MVKSurface*)pSurfaceInfo->surface;
	if ( !surface->wasConfigurationSuccessful() ) { return surface->getConfigurationResult(); }

	VkSurfaceCapabilitiesKHR& surfCaps = pSurfaceCapabilities->surfaceCapabilities;
	surfCaps.minImageCount = _metalFeatures.minSwapchainImageCount;
	surfCaps.maxImageCount = _metalFeatures.maxSwapchainImageCount;
	surfCaps.currentExtent = surface->getNaturalExtent();
	surfCaps.minImageExtent = { 1, 1 };
	surfCaps.maxImageExtent = { _properties.limits.maxImageDimension2D, _properties.limits.maxImageDimension2D };
	surfCaps.maxImageArrayLayers = 1;
	surfCaps.supportedTransforms = (VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
	surfCaps.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	surfCaps.supportedCompositeAlpha = (VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
										VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR |
										VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR);
	surfCaps.supportedUsageFlags = (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
									VK_IMAGE_USAGE_STORAGE_BIT |
									VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
									VK_IMAGE_USAGE_TRANSFER_DST_BIT |
									VK_IMAGE_USAGE_SAMPLED_BIT);

	// Swapchain-to-surface scaling capabilities.
	if (pScalingCaps) {
		pScalingCaps->supportedPresentScaling = (VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR |
												 VK_PRESENT_SCALING_ASPECT_RATIO_STRETCH_BIT_KHR |
												 VK_PRESENT_SCALING_STRETCH_BIT_KHR);
		pScalingCaps->supportedPresentGravityX = (VK_PRESENT_GRAVITY_MIN_BIT_KHR |
												  VK_PRESENT_GRAVITY_MAX_BIT_KHR |
												  VK_PRESENT_GRAVITY_CENTERED_BIT_KHR);
		pScalingCaps->supportedPresentGravityY = (VK_PRESENT_GRAVITY_MIN_BIT_KHR |
												  VK_PRESENT_GRAVITY_MAX_BIT_KHR |
												  VK_PRESENT_GRAVITY_CENTERED_BIT_KHR);
		pScalingCaps->minScaledImageExtent = surfCaps.minImageExtent;
		pScalingCaps->maxScaledImageExtent = surfCaps.maxImageExtent;
	}


	// Per spec, always include the queried present mode in returned compatibility results.
	MVKSmallVector<VkPresentModeKHR> compatiblePresentModes;
	if (presentMode != VK_PRESENT_MODE_MAX_ENUM_KHR) { compatiblePresentModes.push_back(presentMode); }

	// Customize results based on the provided present mode.
	switch (presentMode) {
		case VK_PRESENT_MODE_FIFO_KHR:
			// This could be dodgy, because Metal may not match the Vulkan spec's tight
			// requirements for transitioning from FIFO to IMMEDIATE, because the change to
			// IMMEDIATE may occur while some FIFO items are still on the GPU queue.
			if (_metalFeatures.presentModeImmediate) {
				compatiblePresentModes.push_back(VK_PRESENT_MODE_IMMEDIATE_KHR);
			}
			break;
		case VK_PRESENT_MODE_IMMEDIATE_KHR:
			compatiblePresentModes.push_back(VK_PRESENT_MODE_FIFO_KHR);
			surfCaps.minImageCount = surfCaps.maxImageCount;	// Recommend always using max count to avoid visual tearing.
			break;
		case VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR:
		case VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR:
			// Although these are not advertised as supported, per spec, counts must be 1.
			surfCaps.minImageCount = 1;
			surfCaps.maxImageCount = 1;
			break;

		default:
			break;
	}

	// If compatible present modes are requested, return them, otherwise return the count of them.
	if (pCompatibility) {
		if (pCompatibility->pPresentModes) {
			pCompatibility->presentModeCount = min(pCompatibility->presentModeCount, (uint32_t)compatiblePresentModes.size());
			for (uint32_t pmIdx = 0; pmIdx < pCompatibility->presentModeCount; pmIdx++) {
				pCompatibility->pPresentModes[pmIdx] = compatiblePresentModes[pmIdx];
			}
		} else {
			pCompatibility->presentModeCount = (uint32_t)compatiblePresentModes.size();
		}
	}

	return VK_SUCCESS;
}

VkResult MVKPhysicalDevice::getSurfaceFormats(MVKSurface* surface,
											  uint32_t* pCount,
											  VkSurfaceFormatKHR* pSurfaceFormats) {

	if ( !surface->wasConfigurationSuccessful() ) { return surface->getConfigurationResult(); }

#define addSurfFmt(MTL_FMT) \
	do { \
		if (_pixelFormats.isSupported(MTLPixelFormat ##MTL_FMT)) { \
			VkFormat vkFmt = _pixelFormats.getVkFormat(MTLPixelFormat ##MTL_FMT); \
			if (vkFmt) { vkFormats.push_back(vkFmt); } \
		} \
	} while(false)

	MVKSmallVector<VkFormat, 16> vkFormats;
	addSurfFmt(BGRA8Unorm);
	addSurfFmt(BGRA8Unorm_sRGB);
	addSurfFmt(RGBA16Float);
	// Advertise hardware-FBC / direct-scanout formats before non-FBC formats:
	// Apple display engines natively scan out BGRA-ordered 10-bit surfaces (BGR10A2Unorm),
	// whereas RGB10A2Unorm disables framebuffer compression and forces compositing.
#if MVK_ENABLE_TEST_KNOBS
	const bool preferRGB10A2 = mvkHDRTestPreferRGB10A2();
	if (preferRGB10A2) {
		addSurfFmt(RGB10A2Unorm);
	}
#endif
	addSurfFmt(BGR10A2Unorm);
#if !MVK_OS_SIMULATOR
	if (_gpuCapabilities.isAppleGPU) {
		addSurfFmt(BGRA10_XR);
		addSurfFmt(BGRA10_XR_sRGB);
		addSurfFmt(BGR10_XR);
		addSurfFmt(BGR10_XR_sRGB);
	}
#endif
#if MVK_ENABLE_TEST_KNOBS
	if (!preferRGB10A2) {
		addSurfFmt(RGB10A2Unorm);
	}
#else
	addSurfFmt(RGB10A2Unorm);
#endif

	MVKSmallVector<VkColorSpaceKHR, 16> colorSpaces;
	colorSpaces.push_back(VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    colorSpaces.push_back(VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_BT709_NONLINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_PASS_THROUGH_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_BT2020_LINEAR_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_HDR10_HLG_EXT);
    colorSpaces.push_back(VK_COLOR_SPACE_HDR10_ST2084_EXT);
#if MVK_MACOS
    colorSpaces.push_back(VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT);
#else
    colorSpaces.push_back(VK_COLOR_SPACE_DCI_P3_LINEAR_EXT);
#endif

	size_t vkFmtsCnt = vkFormats.size();
	size_t vkColSpcFmtsCnt = vkFmtsCnt * colorSpaces.size();

	// If properties aren't actually being requested yet, simply update the returned count
	if ( !pSurfaceFormats ) {
		*pCount = (uint32_t)vkColSpcFmtsCnt;
		return VK_SUCCESS;
	}

	// Determine how many results we'll return, and return that number
	VkResult result = (*pCount >= vkColSpcFmtsCnt) ? VK_SUCCESS : VK_INCOMPLETE;
	*pCount = min(*pCount, (uint32_t)vkColSpcFmtsCnt);

	// Now populate the supplied array
	for (uint csIdx = 0, idx = 0; idx < *pCount && csIdx < colorSpaces.size(); csIdx++) {
		for (uint fmtIdx = 0; idx < *pCount && fmtIdx < vkFmtsCnt; fmtIdx++, idx++) {
			pSurfaceFormats[idx].format = vkFormats[fmtIdx];
			pSurfaceFormats[idx].colorSpace = colorSpaces[csIdx];
		}
	}

	return result;
}

VkResult MVKPhysicalDevice::getSurfaceFormats(MVKSurface* surface,
											  uint32_t* pCount,
											  VkSurfaceFormat2KHR* pSurfaceFormats) {
	VkResult rslt;
	if (pSurfaceFormats) {
		// Populate temp array of VkSurfaceFormatKHR then copy into array of VkSurfaceFormat2KHR.
		// The value of *pCount may be reduced during call, but will always be <= size of temp array.
		VkSurfaceFormatKHR surfFmts[*pCount];
		rslt = getSurfaceFormats(surface, pCount, surfFmts);
		for (uint32_t fmtIdx = 0; fmtIdx < *pCount; fmtIdx++) {
			auto pSF = &pSurfaceFormats[fmtIdx];
			pSF->sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
			pSF->pNext = nullptr;
			pSF->surfaceFormat = surfFmts[fmtIdx];
		}
	} else {
		rslt = getSurfaceFormats(surface, pCount, (VkSurfaceFormatKHR*)nullptr);
	}
	return rslt;
}

VkResult MVKPhysicalDevice::getSurfacePresentModes(MVKSurface* surface,
												   uint32_t* pCount,
												   VkPresentModeKHR* pPresentModes) {

	if ( !surface->wasConfigurationSuccessful() ) { return surface->getConfigurationResult(); }

#define ADD_VK_PRESENT_MODE(VK_PM)																	\
	do {																							\
		if (pPresentModes && presentModesCnt < *pCount) { pPresentModes[presentModesCnt] = VK_PM; }	\
		presentModesCnt++;																			\
	} while(false)

	uint32_t presentModesCnt = 0;

	ADD_VK_PRESENT_MODE(VK_PRESENT_MODE_FIFO_KHR);

	if (_metalFeatures.presentModeImmediate) {
		ADD_VK_PRESENT_MODE(VK_PRESENT_MODE_IMMEDIATE_KHR);
	}

	if (pPresentModes && *pCount < presentModesCnt) {
		return VK_INCOMPLETE;
	}

	*pCount = presentModesCnt;
	return VK_SUCCESS;
}

VkResult MVKPhysicalDevice::getPresentRectangles(MVKSurface* surface,
												 uint32_t* pRectCount,
												 VkRect2D* pRects) {

	if ( !surface->wasConfigurationSuccessful() ) { return surface->getConfigurationResult(); }

	if ( !pRects ) {
		*pRectCount = 1;
		return VK_SUCCESS;
	}

	if (*pRectCount == 0) { return VK_INCOMPLETE; }

	*pRectCount = 1;

	pRects[0].offset = { 0, 0 };
	pRects[0].extent = surface->getNaturalExtent();

	return VK_SUCCESS;
}


#pragma mark Queues

// Returns the queue families supported by this instance, lazily creating them if necessary.
// Metal does not distinguish functionality between queues, which would normally lead us
// to create only only one general-purpose queue family. However, Vulkan associates command
// buffers with a queue family, whereas Metal associates command buffers with a Metal queue.
// In order to allow a Metal command buffer to be prefilled before it is formally submitted to
// a Vulkan queue, we need to enforce that each Vulkan queue family can have only one Metal queue.
// In order to provide parallel queue operations, we therefore provide multiple queue families.
// In addition, Metal queues are always general purpose, so the default behaviour is for all
// queue families to support graphics + compute + transfer, unless the app indicates it
// requires queue family specialization.
MVKArrayRef<MVKQueueFamily*> MVKPhysicalDevice::getQueueFamilies() {
	if (_queueFamilies.empty()) {
		VkQueueFamilyProperties qfProps;
		bool specialize = getMVKConfig().specializedQueueFamilies;
		uint32_t qfIdx = 0;

		qfProps.queueCount = kMVKQueueCountPerQueueFamily;
		qfProps.timestampValidBits = 64;
		qfProps.minImageTransferGranularity = { 1, 1, 1};

		const VkQueueFlags sparseFlags = _metalFeatures.placementSparse ? VK_QUEUE_SPARSE_BINDING_BIT : 0;

		// General-purpose queue family
		qfProps.queueFlags = (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT) | sparseFlags;
		_queueFamilies.push_back(new MVKQueueFamily(this, qfIdx++, &qfProps));

		// Single queue semaphore requires using a single queue for everything
		// So don't allow anyone to have more than one
		if (_vkSemaphoreStyle != MVKSemaphoreStyleSingleQueue) {
			// Dedicated graphics queue family...or another general-purpose queue family.
			if (specialize) { qfProps.queueFlags = (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT) | sparseFlags; }
			_queueFamilies.push_back(new MVKQueueFamily(this, qfIdx++, &qfProps));

			// Dedicated compute queue family...or another general-purpose queue family.
			if (specialize) { qfProps.queueFlags = (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT) | sparseFlags; }
			_queueFamilies.push_back(new MVKQueueFamily(this, qfIdx++, &qfProps));

			// Dedicated transfer queue family...or another general-purpose queue family.
			if (specialize) { qfProps.queueFlags = VK_QUEUE_TRANSFER_BIT | sparseFlags; }
			_queueFamilies.push_back(new MVKQueueFamily(this, qfIdx++, &qfProps));
		}

		MVKAssert(kMVKQueueFamilyCount >= _queueFamilies.size(), "Adjust value of kMVKQueueFamilyCount.");
	}
	return _queueFamilies.contents();
}

VkResult MVKPhysicalDevice::getQueueFamilyProperties(uint32_t* pCount,
													 VkQueueFamilyProperties* pQueueFamilyProperties) {
	auto qFams = getQueueFamilies();
	uint32_t qfCnt = uint32_t(qFams.size());

	// If properties aren't actually being requested yet, simply update the returned count
	if ( !pQueueFamilyProperties ) {
		*pCount = qfCnt;
		return VK_SUCCESS;
	}

	// Determine how many families we'll return, and return that number
	VkResult rslt = (*pCount >= qfCnt) ? VK_SUCCESS : VK_INCOMPLETE;
	*pCount = min(*pCount, qfCnt);

	// Now populate the queue families
	if (pQueueFamilyProperties) {
		for (uint32_t qfIdx = 0; qfIdx < *pCount; qfIdx++) {
			qFams[qfIdx]->getProperties(&pQueueFamilyProperties[qfIdx]);
		}
	}

	return rslt;
}

VkResult MVKPhysicalDevice::getQueueFamilyProperties(uint32_t* pCount,
													 VkQueueFamilyProperties2KHR* pQueueFamilyProperties) {
	VkResult rslt;
	if (pQueueFamilyProperties) {
		// Populate temp array of VkQueueFamilyProperties then copy into array of VkQueueFamilyProperties2KHR.
		// The value of *pCount may be reduced during call, but will always be <= size of temp array.
		VkQueueFamilyProperties qProps[*pCount];
		rslt = getQueueFamilyProperties(pCount, qProps);
		for (uint32_t qpIdx = 0; qpIdx < *pCount; qpIdx++) {
			auto pQP = &pQueueFamilyProperties[qpIdx];
			pQP->queueFamilyProperties = qProps[qpIdx];
			for (const auto* next = (VkBaseInStructure*)pQP->pNext; next; next = next->pNext) {
				switch (next->sType) {
					case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
						auto* pGlobalPriorityProps = (VkQueueFamilyGlobalPriorityProperties*)next;
						// For all queue families, we support three priorities: low, medium (default), and high.
						pGlobalPriorityProps->priorityCount = 3;
						pGlobalPriorityProps->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_LOW;
						pGlobalPriorityProps->priorities[1] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
						pGlobalPriorityProps->priorities[2] = VK_QUEUE_GLOBAL_PRIORITY_HIGH;
						break;
					}
					default:
						break;
				}
			}
		}
	} else {
		rslt = getQueueFamilyProperties(pCount, (VkQueueFamilyProperties*)nullptr);
	}
	return rslt;
}

// If needed, update the timestamp period for this device, using a crude lowpass filter to level out
// wild temporary changes, particularly during initial queries before much GPU activity has occurred.
// On Apple GPUs, CPU & GPU timestamps are the same, and timestamp period never changes.
void MVKPhysicalDevice::updateTimestampPeriod() {
	if (!_gpuCapabilities.isAppleGPU) {
		MTLTimestamp earlierCPUTs = _prevCPUTimestamp;
		MTLTimestamp earlierGPUTs = _prevGPUTimestamp;
		[_mtlDevice sampleTimestamps: &_prevCPUTimestamp gpuTimestamp: &_prevGPUTimestamp];
		double elapsedCPUNanos = _prevCPUTimestamp - earlierCPUTs;
		double elapsedGPUTicks = _prevGPUTimestamp - earlierGPUTs;

		// Don't update period the first time through, or if no time elapsed.
		if (earlierCPUTs && elapsedCPUNanos && elapsedGPUTicks) {
			// Basic lowpass filter TPout = (1 - A)TPout + (A * TPin).
			// The lower A is, the slower TPout will change over time.
			auto& vkTsp = _properties.limits.timestampPeriod;
			float a = getMVKConfig().timestampPeriodLowPassAlpha;
			float tsPeriod = elapsedCPUNanos / elapsedGPUTicks;
			vkTsp = ((1.0 - a) * vkTsp) + (a * tsPeriod);
		}
	}
}


#pragma mark Memory models

/** Populates the specified memory properties with the memory characteristics of this device. */
VkResult MVKPhysicalDevice::getMemoryProperties(VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
	*pMemoryProperties = _memoryProperties;
	return VK_SUCCESS;
}

VkResult MVKPhysicalDevice::getMemoryProperties(VkPhysicalDeviceMemoryProperties2* pMemoryProperties) {
	pMemoryProperties->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
	pMemoryProperties->memoryProperties = _memoryProperties;
	for (auto* next = (VkBaseOutStructure*)pMemoryProperties->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
				auto* budgetProps = (VkPhysicalDeviceMemoryBudgetPropertiesEXT*)next;
				mvkClear(budgetProps->heapBudget, VK_MAX_MEMORY_HEAPS);
				mvkClear(budgetProps->heapUsage, VK_MAX_MEMORY_HEAPS);
				if ( !_hasUnifiedMemory ) {
					budgetProps->heapBudget[1] = (VkDeviceSize)mvkGetAvailableMemorySize();
					budgetProps->heapUsage[1] = (VkDeviceSize)mvkGetUsedMemorySize();
				}
				budgetProps->heapBudget[0] = (VkDeviceSize)getRecommendedMaxWorkingSetSize();
				auto currentAllocatedSize = (VkDeviceSize)getCurrentAllocatedSize();
				if (budgetProps->heapUsage[1] > currentAllocatedSize) {
					// mapped memory can't be larger than total memory, so ignore and zero-out
					budgetProps->heapUsage[1] = 0;
				}
				budgetProps->heapUsage[0] = currentAllocatedSize - budgetProps->heapUsage[1];
				break;
			}
			default:
				break;
		}
	}
	return VK_SUCCESS;
}


#pragma mark Construction

MVKPhysicalDevice::MVKPhysicalDevice(MVKInstance* mvkInstance, id<MTLDevice> mtlDevice) :
	_mvkInstance(mvkInstance),
	_mtlDevice([mtlDevice retain]),
	_gpuCapabilities(mtlDevice),
	_supportedExtensions(this, true),
	_pixelFormats(this) {				// Set after _mtlDevice & _gpuCapabilities

	initMTLDevice();           			// Call first.
	initProperties();           		// Call second.
	initMetalFeatures();        		// Call third.
	initSamplerEmulation();
	initFeatures();             		// Call fourth.
	initExtensions();           		// Call fifth (finalizes _supportedExtensions for initLimits() in L2).
	initLimits();						// Call sixth (L2 reads supportsDescriptorBuffer()).
	initMemoryProperties();
	initExternalMemoryProperties();
	initCounterSets();
	initVkSemaphoreStyle();
	logGPUInfo();
}

static MVKPhysicalDeviceArgumentBufferSizes::Entry getArgumentBufferSize(id<MTLDevice> dev, MTLDataType type) {
	MTLArgumentDescriptor* desc = [MTLArgumentDescriptor argumentDescriptor];
	[desc setIndex:0];
	[desc setDataType:type];
	[desc setArrayLength:0];
	[desc setAccess:type == MTLDataTypeSampler ? MTLArgumentAccessReadOnly : MTLArgumentAccessReadWrite];
	if (type == MTLDataTypeTexture)
		[desc setTextureType:MTLTextureType2D];
	id<MTLArgumentEncoder> enc = [dev newArgumentEncoderWithArguments:@[desc]];
	MVKPhysicalDeviceArgumentBufferSizes::Entry res;
	res.size = static_cast<uint16_t>([enc encodedLength]);
	res.align = static_cast<uint16_t>([enc alignment]);
	[enc release];
	return res;
}

void MVKPhysicalDevice::initMTLDevice() {
#if MVK_MACOS
	// Apple Silicon will respond false to isLowPower, but never hits it.
	_hasUnifiedMemory = _mtlDevice.hasUnifiedMemory;

#if !MVK_MACCAT
	if ([_mtlDevice respondsToSelector: @selector(setShouldMaximizeConcurrentCompilation:)]) {
		[_mtlDevice setShouldMaximizeConcurrentCompilation: getMVKConfig().shouldMaximizeConcurrentCompilation];
		MVKLogInfoIf(getMVKConfig().debugMode, "maximumConcurrentCompilationTaskCount %lu", _mtlDevice.maximumConcurrentCompilationTaskCount);
	}
#endif

#endif  // MVK_MACOS
}

// Initializes the physical device properties (except limits).
void MVKPhysicalDevice::initProperties() {
	mvkClear(&_properties);	// Start with everything cleared

	_properties.apiVersion = getInstance()->getAPIVersion();
	_properties.driverVersion = MVK_VERSION;

	initGPUInfoProperties();
	initAppleGPUCoreCount();
	initPipelineCacheUUID();
}

// Initializes the Metal-specific physical device features of this instance.
void MVKPhysicalDevice::initMetalFeatures() {

	// Start with all Metal features cleared
	mvkClear(&_metalFeatures);

	_metalFeatures.hostMemoryPageSize = mvkGetHostMemoryPageSize();

	_metalFeatures.maxPerStageBufferCount = 31;
	_metalFeatures.dynamicMTLBufferSize = (4 * KIBI);
    _metalFeatures.maxPerStageDynamicMTLBufferCount = 0;

    _metalFeatures.maxPerStageSamplerCount = 16;
    _metalFeatures.maxQueryBufferSize = (64 * KIBI);

	_metalFeatures.vertexStrideAlignment = 4;
	_metalFeatures.pushConstantSizeAlignment = 16;     // Min float4 alignment for typical uniform structs.

	_metalFeatures.maxTextureLayers = (2 * KIBI);

	// Metal supports 2 or 3 concurrent CAMetalLayer drawables.
	_metalFeatures.minSwapchainImageCount = kMVKMinSwapchainImageCount;
	_metalFeatures.maxSwapchainImageCount = kMVKMaxSwapchainImageCount;

	// GPU-specific features
	switch (_properties.vendorID) {
		case kAMDVendorId:
			_metalFeatures.clearColorFloatRounding = MVK_FLOAT_ROUNDING_DOWN;
			break;
		case kAppleVendorId:
			// TODO: Other GPUs?
			if (!mvkOSVersionIsAtLeast(14.0, 17.0, 1.0)) {
				_metalFeatures.needsSampleDrefLodArrayWorkaround = true;
			}
			_metalFeatures.needsCubeGradWorkaround = true;
			// fallthrough
		case kIntelVendorId:
		case kNVVendorId:
		default:
			_metalFeatures.clearColorFloatRounding = MVK_FLOAT_ROUNDING_NEAREST;
			break;
	}

	// AMD support for MTLHeap is buggy.
	auto cfgUseMTLHeap = getMVKConfig().useMTLHeap;
	auto allowMTLHeap = (_properties.vendorID == kAMDVendorId
	                     ? cfgUseMTLHeap == MVK_CONFIG_USE_MTLHEAP_ALWAYS
	                     : cfgUseMTLHeap != MVK_CONFIG_USE_MTLHEAP_NEVER);
	_metalFeatures.placementHeaps = allowMTLHeap && (supportsMTLGPUFamily(Apple2) || supportsMTLGPUFamily(Mac2));
	_metalFeatures.multisampleArrayTextures = !MVK_TVOS || mvkOSVersionIsAtLeast(16.0);

	// Dynamic vertex stride needs to have everything aligned - compiled with support for vertex stride calls, and supported by both runtime OS and GPU.
	_metalFeatures.dynamicVertexStride = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0) && (supportsMTLGPUFamily(Apple4) || supportsMTLGPUFamily(Mac2));
	_metalFeatures.nativeTextureAtomics = mvkOSVersionIsAtLeast(14.0, 17.0, 1.0) && (supportsMTLGPUFamily(Metal3) || supportsMTLGPUFamily(Apple6) || supportsMTLGPUFamily(Mac2));

	_metalFeatures.renderLinearTextures = _gpuCapabilities.supportsRenderLinearTextures;
	_metalFeatures.nativeTextureSwizzle = false;

	if (supportsMTLGPUFamily(Mac1)) {
		_metalFeatures.mtlBufferAlignment = 256;
		_metalFeatures.mtlConstantBufferAlignment = 32;
		_metalFeatures.mtlCopyBufferAlignment = 4;
		_metalFeatures.maxPerStageTextureCount = 128;
		_metalFeatures.maxTextureDimension = (16 * KIBI);
		_metalFeatures.maxQueryBufferSize = (256 * KIBI);
		_metalFeatures.maxPerStageDynamicMTLBufferCount = 14;

		_metalFeatures.baseVertexInstanceDrawing = true;
		_metalFeatures.layeredRendering = true;
		_metalFeatures.depthSampleCompare = true;
		_metalFeatures.samplerMirrorClampToEdge = true;
		_metalFeatures.indirectDrawing = true;
		_metalFeatures.indirectTessellationDrawing = true;
		_metalFeatures.samplerClampToBorder = true;
		_metalFeatures.combinedStoreResolveAction = true;
		_metalFeatures.arrayOfTextures = true;
		_metalFeatures.arrayOfSamplers = true;
		_metalFeatures.presentModeImmediate = true;
		_metalFeatures.nonUniformThreadgroups = true;
		_metalFeatures.native3DCompressedTextures = true;
		_metalFeatures.simdPermute = true;
		_metalFeatures.memoryBarriers = true;
	}

    if (supportsMTLGPUFamily(Mac2)) {
		_metalFeatures.multisampleLayeredRendering = true;
		_metalFeatures.stencilFeedback = true;
		_metalFeatures.depthResolve = true;
		_metalFeatures.stencilResolve = true;
		_metalFeatures.quadPermute = true;
		_metalFeatures.simdReduction = true;
		_metalFeatures.nativeTextureSwizzle = true;
    }

	// Intel UHD 630 (Gen9) reports Mac2 family through Metal,
	// but simd_reduction operations (simd_sum, etc.) produce
	// incorrect results on this hardware.
	if (_properties.vendorID == kIntelVendorId) {
		_metalFeatures.simdReduction = false;
	}

    if (supportsMTLGPUFamily(Apple1)) {
		_metalFeatures.mtlBufferAlignment = 64;
		_metalFeatures.mtlConstantBufferAlignment = 4;
		_metalFeatures.mtlCopyBufferAlignment = 1;
		_metalFeatures.maxPerStageTextureCount = 31;
		_metalFeatures.maxTextureDimension = (8 * KIBI);
		_metalFeatures.maxQueryBufferSize = (64 * KIBI);

		_metalFeatures.maxPerStageDynamicMTLBufferCount = _metalFeatures.maxPerStageBufferCount;
		_metalFeatures.tileBasedDeferredRendering = true;
		_metalFeatures.nativeTextureSwizzle = true;

		// From testing, these guarantees are only true on Apple GPUs.
		_metalFeatures.subgroupUniformControlFlow = true;
		_metalFeatures.maximalReconvergence = true;

		// FIXME: Fails tests using fragment terminate with quads on Apple GPUs.
		_metalFeatures.quadControlFlow = false;

		// Don't use barriers in render passes on Apple GPUs. Apple GPUs don't support them,
		// and in fact Metal's validation layer will complain if you try to use them.
		// Texture barriers deprecated as of macOS 10.14.
		_metalFeatures.memoryBarriers = false;
	}

	if (supportsMTLGPUFamily(Apple3)) {
		// Min float4 alignment for typical vertex buffers. MTLBuffer may go down to 4 bytes for other data.
		_metalFeatures.mtlBufferAlignment = 16;
		_metalFeatures.maxTextureDimension = (16 * KIBI);

		_metalFeatures.indirectDrawing = true;
		_metalFeatures.baseVertexInstanceDrawing = true;
		_metalFeatures.combinedStoreResolveAction = true;
		_metalFeatures.depthSampleCompare = true;
		_metalFeatures.depthResolve = true;
		_metalFeatures.arrayOfTextures = true;
		_metalFeatures.arrayOfSamplers = true;
		_metalFeatures.native3DCompressedTextures = true;
	}

	if (supportsMTLGPUFamily(Apple4)) {
		_metalFeatures.maxPerStageTextureCount = 96;

		_metalFeatures.postDepthCoverage = true;
		_metalFeatures.nonUniformThreadgroups = true;
		_metalFeatures.quadPermute = true;
	}

	if (supportsMTLGPUFamily(Apple5)) {
		_metalFeatures.vertexStrideAlignment = 1;

		_metalFeatures.layeredRendering = true;
		_metalFeatures.stencilFeedback = true;
		_metalFeatures.indirectTessellationDrawing = true;
		_metalFeatures.stencilResolve = true;
	}

	if (supportsMTLGPUFamily(Apple6)) {
		_metalFeatures.maxPerStageTextureCount = 128;

		_metalFeatures.astcHDRTextures = !MVK_TVOS || mvkOSVersionIsAtLeast(16.0);
		_metalFeatures.residencySets = mvkOSVersionIsAtLeast(15.0, 18.0, 2.0);
		_metalFeatures.simdPermute = true;
	}

	if (supportsMTLGPUFamily(Apple7)) {
		_metalFeatures.maxQueryBufferSize = (256 * KIBI);

		_metalFeatures.multisampleLayeredRendering = _metalFeatures.layeredRendering;
		_metalFeatures.samplerClampToBorder = !MVK_TVOS || mvkOSVersionIsAtLeast(16.0);
		_metalFeatures.samplerMirrorClampToEdge = !MVK_TVOS || mvkOSVersionIsAtLeast(16.0);
		_metalFeatures.simdReduction = true;
	}

	if (supportsMTLGPUFamily(Apple10)) {
		_metalFeatures.maxTextureDimension = (32 * KIBI);
#if MVK_XCODE_26 && !MVK_OS_SIMULATOR
		if (mvkOSVersionIsAtLeast(26.0)) {
			if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
				MTLSamplerDescriptor* sampDesc = [MTLSamplerDescriptor new];
				_metalFeatures.samplerMipLodBias = [sampDesc respondsToSelector: @selector(setLodBias:)];
				[sampDesc release];
				_metalFeatures.depthBoundsTest = true; // Metal setDepthTestMinBound:maxBound: requires Apple10 + OS 26.0.
			}
		}
#endif
	}

// iOS, tvOS and visionOS adjustments necessary when running on the simulator.
#if MVK_OS_SIMULATOR
	_metalFeatures.mtlBufferAlignment = 256;	// Even on Apple Silicon
	_metalFeatures.mtlConstantBufferAlignment = 256;
#endif

	// Metal ray tracing support, used for acceleration structure building.
	// Requires indirect instance descriptors (macOS 14/iOS 17) and residency sets
	// (macOS 15/iOS 18), because acceleration structure synchronization runs through
	// the barrier fence machinery, which is active only with residency sets.
	if ( mvkOSVersionIsAtLeast(14.0, 17.0, 1.0) ) {
		_metalFeatures.accelerationStructures = _mtlDevice.supportsRaytracing && _metalFeatures.residencySets;
		// MVK_TEST_FORCE_NO_ACCEL_STRUCT=1 drives the acceleration-structure kill-switch as if
		// Metal had no ray tracing, so the gate asserting "extension off => ray_query and
		// ray_tracing_maintenance1 off too" re-proves itself on hardware that DOES support them.
		//
		// ⚠ IT FORCES THE CAUSE, NOT THE SYMPTOM, and that distinction was a measurement. Clearing
		// only the extension flag at the kill-switch left
		// VkPhysicalDeviceAccelerationStructureFeaturesKHR::accelerationStructure still reading 1
		// — a state the driver can never actually be in, because every one of those feature bits
		// is filled from this field.
#if MVK_ENABLE_TEST_KNOBS
		{
			static const bool forceNoAccel = [] {
				const char* e = getenv("MVK_TEST_FORCE_NO_ACCEL_STRUCT");
				return mvkTestKnobOn(e);
			}();
			if (forceNoAccel) { _metalFeatures.accelerationStructures = false; }
		}
#endif
	}

	_metalFeatures.placementSparse = (_gpuCapabilities.supportsPlacementSparse &&
									  _gpuCapabilities.supportsMetal4 &&
									  _metalFeatures.placementHeaps &&
									  _metalFeatures.residencySets);
	_metalFeatures.textureViewMinLOD = _gpuCapabilities.supportsTextureViewMinLOD;
	_metalFeatures.rgbTextureBuffers = _gpuCapabilities.supportsRGBTextureBuffers;

#define setMSLVersion(maj, min)	\
	_metalFeatures.mslVersion = SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::make_msl_version(maj, min);

#if MVK_XCODE_27
	if ( mvkOSVersionIsAtLeast(27.0) && !mvkOs27TestNoMSL41() ) {
		if (@available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, *)) {
			_metalFeatures.mslVersionEnum = MTLLanguageVersion4_1;
			setMSLVersion(4, 1);
		} else {
			_metalFeatures.mslVersionEnum = MTLLanguageVersion4_0;
			setMSLVersion(4, 0);
		}
	} else
#endif
#if MVK_XCODE_26
	if ( mvkOSVersionIsAtLeast(26.0) ) {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion4_0;
		setMSLVersion(4, 0);
	} else
#endif
#if MVK_XCODE_16
	if ( mvkOSVersionIsAtLeast(15.0, 18.0, 2.0) ) {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion3_2;
		setMSLVersion(3, 2);
	} else
#endif
	if ( mvkOSVersionIsAtLeast(14.0, 17.0, 1.0) ) {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion3_1;
		setMSLVersion(3, 1);
	} else if ( mvkOSVersionIsAtLeast(13.0, 16.0, 1.0) ) {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion3_0;
		setMSLVersion(3, 0);
	} else {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion2_4;
		setMSLVersion(2, 4);
	}

	_metalFeatures.programmableSamplePositions = _mtlDevice.areProgrammableSamplePositionsSupported;
	_metalFeatures.rasterOrderGroups = _mtlDevice.areRasterOrderGroupsSupported;
	_metalFeatures.pullModelInterpolation = _mtlDevice.supportsPullModelInterpolation;

	// Both current and deprecated properties are retrieved and OR'd together, due to a
	// Metal bug that, in some environments, returned true for one and false for the other.
	bool bcProp1 = false;
	bool bcProp2 = false;
	if ( [_mtlDevice respondsToSelector: @selector(supportsShaderBarycentricCoordinates)] ) {
		bcProp1 = _mtlDevice.supportsShaderBarycentricCoordinates;
	}
	if ( [_mtlDevice respondsToSelector: @selector(areBarycentricCoordsSupported)] ) {
		bcProp2 = _mtlDevice.areBarycentricCoordsSupported;
	}
	_metalFeatures.shaderBarycentricCoordinates = bcProp1 || bcProp2;

    _metalFeatures.maxMTLBufferSize = _mtlDevice.maxBufferLength;

    for (uint32_t sc = VK_SAMPLE_COUNT_1_BIT; sc <= VK_SAMPLE_COUNT_64_BIT; sc <<= 1) {
        if ([_mtlDevice supportsTextureSampleCount: mvkSampleCountFromVkSampleCountFlagBits((VkSampleCountFlagBits)sc)]) {
            _metalFeatures.supportedSampleCounts |= sc;

            // Metal asserts: "count (1) is not a supported sample count for custom positions."
            if (sc != VK_SAMPLE_COUNT_1_BIT) {
                _metalFeatures.supportedSamplePosCounts |= sc;
            }
        }
    }

    _metalFeatures.minSubgroupSize = _metalFeatures.maxSubgroupSize = 1;
    if (_metalFeatures.simdPermute) {
        // Based on data from Sascha Willems' Vulkan Hardware Database.
        // This would be a lot easier and less painful if MTLDevice had properties for this...
        switch (_properties.vendorID) {
            case kIntelVendorId:
                _metalFeatures.maxSubgroupSize = 32;
                _metalFeatures.minSubgroupSize = 8;
                break;
            case kAMDVendorId:
                // Metal simdgroup operations (simd_shuffle_xor, etc.) produce incorrect
                // results on AMD GPUs with 64-wide subgroups. Use 32-wide subgroups which
                // matches RDNA wave32 mode and works correctly.
                _metalFeatures.maxSubgroupSize = 32;
                _metalFeatures.minSubgroupSize = 32;
                break;
            case kAppleVendorId:
                _metalFeatures.maxSubgroupSize = 32;
                // Apple-silicon GPUs execute SIMD-groups at exactly 32 lanes in every stage,
                // and every stage is already compiled with fixed_subgroup_size = 32 unless the
                // app opts into ALLOW_VARYING. Reporting min == max == 32 states that, and makes
                // every requiredSubgroupSize an app can legally request trivially honourable —
                // which is what lets requiredSubgroupSizeStages advertise the compute stage
                // (some engines hard-require wave32 compute).
                _metalFeatures.minSubgroupSize = 32;
                break;
            default:
                // Apply a sane default.
                _metalFeatures.maxSubgroupSize = _metalFeatures.minSubgroupSize = 32;
                break;
        }
    } else if (_metalFeatures.quadPermute) {
        _metalFeatures.minSubgroupSize = _metalFeatures.maxSubgroupSize = 4;
    }

	// Argument buffers
	_metalFeatures.argumentBuffersTier = _mtlDevice.argumentBuffersSupport;

	// Metal argument buffer support for descriptor sets is supported on macOS 11.0 or later,
	// or on older versions of macOS using an Intel GPU, or on iOS & tvOS 16.0 or later (Metal 3).
	_metalFeatures.descriptorSetArgumentBuffers = (mvkOSVersionIsAtLeast(11.0, 16.0, 1.0) ||
													_properties.vendorID == kIntelVendorId);

	// Argument encoders are not needed if Metal 3 plus Tier 2 argument buffers.
	_metalFeatures.needsArgumentBufferEncoders = !(mvkOSVersionIsAtLeast(13.0, 16.0, 1.0) &&
													supportsMTLGPUFamily(Metal3) &&
													_metalFeatures.argumentBuffersTier >= MTLArgumentBuffersTier2);

	_isUsingMetalArgumentBuffers = _metalFeatures.descriptorSetArgumentBuffers && getMVKConfig().useMetalArgumentBuffers;
#if MVK_OS_SIMULATOR
	_supportsMeshShaders = false;
#else
	_supportsMeshShaders = !mvkMeshTestForceUnsupported() &&
						   _metalFeatures.mslVersion >= 40000 &&
						   (_gpuCapabilities.supportsApple7 ||
							(_gpuCapabilities.supportsMac2 && _gpuCapabilities.supportsMetal3));
#endif

#define checkSupportsMTLCounterSamplingPoint(mtlSP, mvkSP)  \
	if ([_mtlDevice supportsCounterSampling: MTLCounterSamplingPointAt ##mtlSP ##Boundary]) {  \
		_metalFeatures.counterSamplingPoints |= MVK_COUNTER_SAMPLING_AT_ ##mvkSP;  \
	}

	checkSupportsMTLCounterSamplingPoint(Draw, DRAW);
	checkSupportsMTLCounterSamplingPoint(Dispatch, DISPATCH);
	checkSupportsMTLCounterSamplingPoint(Blit, BLIT);
	checkSupportsMTLCounterSamplingPoint(Stage, PIPELINE_STAGE);

#if MVK_MACOS
	// On macOS, if we couldn't query supported sample points (on macOS 11),
	// but the platform can support immediate-mode sample points, indicate that here.
	if (!_metalFeatures.counterSamplingPoints && !supportsMTLGPUFamily(Apple1)) {
		_metalFeatures.counterSamplingPoints = MVK_COUNTER_SAMPLING_AT_DRAW | MVK_COUNTER_SAMPLING_AT_DISPATCH | MVK_COUNTER_SAMPLING_AT_BLIT;
	}
#endif

	if (_isUsingMetalArgumentBuffers) {
		_argumentBufferSizes.texture = getArgumentBufferSize(_mtlDevice, MTLDataTypeTexture);
		_argumentBufferSizes.sampler = getArgumentBufferSize(_mtlDevice, MTLDataTypeSampler);
		_argumentBufferSizes.pointer = getArgumentBufferSize(_mtlDevice, MTLDataTypePointer);
		_argumentBufferSizes.ulong   = getArgumentBufferSize(_mtlDevice, MTLDataTypeULong);
	} else {
		_argumentBufferSizes = {};
	}

	// Set features for all platforms based on previous settings.
	// Bump resources up for Tier2 GPU, to meet Vulkan conformance.
	// Affects push constants limit so keep it reasonable.
	if (isTier2MetalArgumentBuffers()) {
		_metalFeatures.maxPerStageTextureCount = 256;
	}
	_metalFeatures.maxPerStageStorageTextureCount = _metalFeatures.maxPerStageTextureCount;

	// Deprecated options which are always true.
	_metalFeatures.texelBuffers = true;
	_metalFeatures.sharedLinearTextures = true;
	_metalFeatures.textureBuffers = true;
	_metalFeatures.shaderSpecialization = true;
	_metalFeatures.stencilViews = true;
	_metalFeatures.fences = true;
	_metalFeatures.deferredStoreActions = true;
	_metalFeatures.argumentBuffers = true;
	_metalFeatures.events = true;
	_metalFeatures.ioSurfaces = true;
	_metalFeatures.renderWithoutAttachments = true;

	// MVK_TEST_FORCE_NO_SIMD_REDUCTION=1 simulates the ONE configuration where the three
	// emulate_subgroups sites used to disagree: simdPermute available, simdReduction not.
	//
	// ⚠ THAT CONFIGURATION IS INTEL-ONLY AND UNREACHABLE HERE, which is exactly why this knob has
	// to exist. MVKDevice.mm turns simdReduction off for kIntelVendorId because simd_sum and
	// friends give wrong answers on that hardware; on every Apple GPU both flags are true, so the
	// old `!simdPermute || !simdReduction` and the new `!simdPermute` are BOTH false and no test
	// on this machine could tell them apart. Armed, the driver's third site would have emulated
	// subgroups while the other two did not.
	//
	// ⚠ SET AT THE VERY END, not inside the Apple7 block: that block ASSIGNS simdReduction = true,
	// so a knob placed inside it would be overwritten by the next family check.
#if MVK_ENABLE_TEST_KNOBS
	{
		static const bool forceNoSimdReduction = [] {
			const char* e = getenv("MVK_TEST_FORCE_NO_SIMD_REDUCTION");
			return mvkTestKnobOn(e);
		}();
		if (forceNoSimdReduction) { _metalFeatures.simdReduction = false; }
	}
#endif
}

bool MVKPhysicalDevice::isTier2MetalArgumentBuffers() {
	return _isUsingMetalArgumentBuffers && (_metalFeatures.argumentBuffersTier >= MTLArgumentBuffersTier2);
}

void MVKPhysicalDevice::initSamplerEmulation() {
	const uint32_t kMinMSLVersion = MVK_MACOS
		? SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::make_msl_version(2, 2)
		: SPIRV_CROSS_NAMESPACE::CompilerMSL::Options::make_msl_version(2, 3);
	const bool channel = _gpuCapabilities.isAppleGPU &&
						 getMVKConfig().prefillMetalCommandBuffers == MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_NO_PREFILL &&
						 (!_isUsingMetalArgumentBuffers ||
						  !_metalFeatures.needsArgumentBufferEncoders) &&
						 _metalFeatures.nativeTextureSwizzle &&
						 _metalFeatures.mslVersion >= kMinMSLVersion;
	const auto redKnob = getMVKConfig().emulateSamplerReduction;
	const bool wantsRed = (redKnob == MVK_CONFIG_SAMPLER_EMULATION_ALWAYS) ||
						  (redKnob == MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED && !_gpuCapabilities.supportsSamplerReduction);
	_emulatesSamplerReduction = wantsRed && channel && getMVKConfig().texture1DAs2D;
	const auto biasKnob = getMVKConfig().emulateSamplerLodBias;
	const bool wantsBias = (biasKnob == MVK_CONFIG_SAMPLER_EMULATION_ALWAYS) ||
						   (biasKnob == MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED && !_metalFeatures.samplerMipLodBias);
	_emulatesSamplerLodBias = wantsBias && channel && getMVKConfig().texture1DAs2D;
	if (_emulatesSamplerReduction) {
		_pixelFormats.enableSamplerFilterMinmax();
		if (_gpuCapabilities.supportsSamplerReduction) {
			MVKLogInfo("VK_EXT_sampler_filter_minmax on GPU %s: shader gather emulation forced via MVK_CONFIG_EMULATE_SAMPLER_REDUCTION=2 (overriding native MTLSamplerDescriptor.reductionMode).",
					   getName());
		} else {
			MVKLogInfo("VK_EXT_sampler_filter_minmax on GPU %s: native MTLSamplerDescriptor.reductionMode unsupported (< MTLGPUFamilyApple10); lazy shader gather emulation armed (MVK_CONFIG_EMULATE_SAMPLER_REDUCTION=1).",
					   getName());
		}
	} else if (_gpuCapabilities.supportsSamplerReduction) {
		MVKLogInfo("VK_EXT_sampler_filter_minmax on GPU %s: using native hardware MTLSamplerDescriptor.reductionMode.",
				   getName());
	} else {
		MVKLogInfo("VK_EXT_sampler_filter_minmax on GPU %s: disabled (native MTLSamplerDescriptor.reductionMode unsupported and shader emulation %s).",
				   getName(),
				   (redKnob == MVK_CONFIG_SAMPLER_EMULATION_NEVER)
					   ? "disabled via MVK_CONFIG_EMULATE_SAMPLER_REDUCTION=0"
					   : "unavailable under active descriptor/prefill configuration");
	}
	if (_emulatesSamplerLodBias) {
		if (_metalFeatures.samplerMipLodBias) {
			MVKLogInfo("Sampler mipLodBias on GPU %s: shader emulation forced via MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS=2 (overriding native MTLSamplerDescriptor.lodBias).",
					   getName());
		} else {
			MVKLogInfo("Sampler mipLodBias on GPU %s: native MTLSamplerDescriptor.lodBias unsupported (< MTLGPUFamilyApple10); lazy shader emulation armed (MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS=1).",
					   getName());
		}
	} else if (_metalFeatures.samplerMipLodBias) {
		MVKLogInfo("Sampler mipLodBias on GPU %s: using native hardware MTLSamplerDescriptor.lodBias.",
				   getName());
	} else {
		MVKLogInfo("Sampler mipLodBias on GPU %s: disabled (native MTLSamplerDescriptor.lodBias unsupported and shader emulation %s).",
				   getName(),
				   (biasKnob == MVK_CONFIG_SAMPLER_EMULATION_NEVER)
					   ? "disabled via MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS=0"
					   : "unavailable under active descriptor/prefill configuration");
	}
	initPipelineCacheUUID();
}

// Initializes the physical device features of this instance.
void MVKPhysicalDevice::initFeatures() {
	mvkClear(&_features);	// Start with everything cleared

    _features.robustBufferAccess = true; // NOTE: Required by spec, not fully supported by non-Apple GPUs.
    _features.fullDrawIndexUint32 = true;
    _features.independentBlend = true;
    _features.sampleRateShading = true;
	_features.logicOp = getMVKConfig().useMetalPrivateAPI;
    _features.depthBiasClamp = true;
    _features.fillModeNonSolid = true;
    _features.largePoints = true;
	_features.wideLines = getMVKConfig().useMetalPrivateAPI;
    _features.alphaToOne = true;
    _features.samplerAnisotropy = true;
    _features.shaderImageGatherExtended = true;
    _features.shaderStorageImageExtendedFormats = true;
    _features.shaderStorageImageReadWithoutFormat = true;
    _features.shaderStorageImageWriteWithoutFormat = true;
    _features.shaderUniformBufferArrayDynamicIndexing = true;
    _features.shaderStorageBufferArrayDynamicIndexing = true;
    _features.shaderClipDistance = true;
    _features.shaderInt16 = true;
    _features.multiDrawIndirect = true;
    _features.inheritedQueries = true;
	_features.vertexPipelineStoresAndAtomics = true;
	_features.fragmentStoresAndAtomics = true;

	_features.shaderSampledImageArrayDynamicIndexing = _metalFeatures.arrayOfTextures;
	_features.textureCompressionBC = _gpuCapabilities.supportsBCTextureCompression;

	_features.drawIndirectFirstInstance = _metalFeatures.indirectDrawing && _metalFeatures.baseVertexInstanceDrawing;

    _features.dualSrcBlend = true;
    _features.depthClamp = true;

    _features.shaderStorageImageArrayDynamicIndexing = _metalFeatures.arrayOfTextures;
    // Note the deliberate asymmetry with _metalFeatures.depthBoundsTest, which stays false
    // on pre-Apple10 GPUs. The encoder only issues -setDepthTestMinBound:maxBound: when that
    // Metal flag is set, so advertising the Vulkan feature here makes the test a silent no-op
    // rather than a trap. See MVK_CONFIG_FORCE_DEPTH_BOUNDS.
    _features.depthBounds = _metalFeatures.depthBoundsTest || getMVKConfig().forceDepthBounds;

    if ( supportsMTLGPUFamily(Apple1) ) {
        _features.textureCompressionETC2 = true;
        _features.textureCompressionASTC_LDR = true;
    }

    if (supportsMTLGPUFamily(Apple3)) {
        _features.occlusionQueryPrecise = true;
		_features.tessellationShader = true;
		_features.shaderTessellationAndGeometryPointSize = true;
		_features.shaderInt64 = true;
	}

	if (supportsMTLGPUFamily(Apple4)) {
		_features.imageCubeArray = true;
	}

	if (supportsMTLGPUFamily(Apple5)) {
		_features.multiViewport = true;
	}

	if (supportsMTLGPUFamily(Apple6)) {
        _features.shaderResourceMinLod = true;
	}

    if (supportsMTLGPUFamily(Mac1)) {
		_features.occlusionQueryPrecise = true;
    	_features.imageCubeArray = true;
		_features.tessellationShader = true;
		_features.shaderTessellationAndGeometryPointSize = true;
		_features.multiViewport = true;
		_features.shaderResourceMinLod = true;
		_features.shaderInt64 = true;
    }

	// Emulated geometry shader Increment 4: emulated geometry shaders (the GS is lowered to a Metal mesh
	// stage, fed by the vertex shader running as a compute kernel). Gated on this driver's
	// MSL 4.0 / mesh-shader baseline. The corresponding maxGeometry* limits (32 invocations,
	// >=64 input/output components, 256 vertices, 1024 total components) are populated in
	// initPhysicalDeviceProperties() below.
	_features.geometryShader = supportsMeshShaders();

	// Cull-to-clip lowering (Increment 5): cull distance, via two lowerings that never touch Metal's
	// nonexistent [[cull_distance]] (MSL ignores the attribute, then rejects the struct):
	// plain pipelines rewrite BuiltIn CullDistance onto the hardware clip path at the SPIR-V
	// level (fully-outside primitives disappear exactly as with true
	// culling; straddling primitives are clipped at the plane instead of kept whole), and
	// geometry shaders cull correctly per-primitive via CullPrimitiveEXT on the Metal mesh
	// substrate. Gated with geometryShader: DXVK hard-requires BOTH bits at device creation,
	// and this driver's verified envelope is the same MSL 4.0 baseline.
	_features.shaderCullDistance = _features.geometryShader;

	if (_metalFeatures.placementSparse) {
		_features.sparseBinding = true;
		_features.sparseResidencyBuffer = true;
		_features.sparseResidencyImage2D = true;
		// Metal 4 MTLTextureType3D mip-tails ignore separate 1-tile MTLHeap mappings beyond tile 0 and
		// under-report tailSizeInBytes relative to physical heap consumption.
		// Keep sparseResidencyImage3D off while supporting 3D opaque VK_IMAGE_CREATE_SPARSE_BINDING_BIT cleanly.
		_features.sparseResidencyImage3D = false;
		_features.sparseResidencyAliased = true;
	}

	// Additional non-extension Vulkan 1.2 features.
	mvkClear(&_vulkan12NoExtFeatures);		// Start with everything cleared
	_vulkan12NoExtFeatures.samplerMirrorClampToEdge = _metalFeatures.samplerMirrorClampToEdge;
	_vulkan12NoExtFeatures.drawIndirectCount = true;		// Real vkCmdDraw{,Indexed}IndirectCount + mesh count via the shared clamp kernel
	_vulkan12NoExtFeatures.descriptorIndexing = _metalFeatures.arrayOfTextures && _metalFeatures.arrayOfSamplers;
	_vulkan12NoExtFeatures.samplerFilterMinmax = advertisesSamplerReduction();
	_vulkan12NoExtFeatures.shaderOutputViewportIndex = _features.multiViewport;
	_vulkan12NoExtFeatures.shaderOutputLayer = _metalFeatures.layeredRendering;
	_vulkan12NoExtFeatures.subgroupBroadcastDynamicId = _metalFeatures.simdPermute || _metalFeatures.quadPermute;

	// Additional non-extension Vulkan 1.4 features.
	mvkClear(&_vulkan14NoExtFeatures);		// Start with everything cleared
	_vulkan14NoExtFeatures.pushDescriptor = true;

#if MVK_XCODE_16
	_emulatesInt64Atomics = (bool)getMVKConfig().emulateInt64Atomics && _gpuCapabilities.supportsApple7;
#else
	_emulatesInt64Atomics = false;
#endif
}

// Initializes the physical device property limits.
void MVKPhysicalDevice::initLimits() {
    _properties.limits.maxColorAttachments = kMVKMaxColorAttachmentCount;

    _properties.limits.maxFragmentOutputAttachments = _properties.limits.maxColorAttachments;
    _properties.limits.maxFragmentDualSrcAttachments = _features.dualSrcBlend ? 1 : 0;

	_properties.limits.framebufferColorSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.framebufferDepthSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.framebufferStencilSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.framebufferNoAttachmentsSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.sampledImageColorSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.sampledImageIntegerSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.sampledImageDepthSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.sampledImageStencilSampleCounts = _metalFeatures.supportedSampleCounts;
	_properties.limits.storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;

	_properties.limits.maxSampleMaskWords = 1;

	_properties.limits.maxImageDimension1D = _metalFeatures.maxTextureDimension;
	_properties.limits.maxImageDimension2D = _metalFeatures.maxTextureDimension;
	_properties.limits.maxImageDimensionCube = _metalFeatures.maxTextureDimension;
	_properties.limits.maxFramebufferWidth = _metalFeatures.maxTextureDimension;
	_properties.limits.maxFramebufferHeight = _metalFeatures.maxTextureDimension;
	_properties.limits.maxFramebufferLayers = _metalFeatures.layeredRendering ? _metalFeatures.maxTextureLayers : 1;

    _properties.limits.maxViewportDimensions[0] = _metalFeatures.maxTextureDimension;
    _properties.limits.maxViewportDimensions[1] = _metalFeatures.maxTextureDimension;
    float maxVPDim = max(_properties.limits.maxViewportDimensions[0], _properties.limits.maxViewportDimensions[1]);
    _properties.limits.viewportBoundsRange[0] = (-2.0 * maxVPDim);
    _properties.limits.viewportBoundsRange[1] = (2.0 * maxVPDim) - 1;
    _properties.limits.maxViewports = _features.multiViewport ? kMVKMaxViewportScissorCount : 1;

	_properties.limits.maxImageDimension3D = _metalFeatures.maxTextureLayers;
	_properties.limits.maxImageArrayLayers = _metalFeatures.maxTextureLayers;
	_properties.limits.maxSamplerLodBias = 15.999;
	_properties.limits.maxSamplerAnisotropy = 16;

    _properties.limits.maxVertexInputAttributes = kMVKMaxVertexInputAttributes;	// also sizes bindVertexInputBounds' table
    _properties.limits.maxVertexInputBindings = kMVKMaxBufferCount;	// a binding occupies a Metal buffer slot

    _properties.limits.maxVertexInputBindingStride = supportsMTLGPUFamily(Apple2) ? kMVKUndefinedLargeUInt32 : (4 * KIBI);
	_properties.limits.maxVertexInputAttributeOffset = _properties.limits.maxVertexInputBindingStride - 1;

	const MVKDescriptorCapacity cap = getDescriptorCapacity();
	const bool useArgBufPlain = supportsDescriptorBuffer();
	const MVKDescriptorCapacity::Counts& plainStage = useArgBufPlain ? cap.argumentBuffer : cap.bindingTable;
	const MVKDescriptorCapacity::Counts& plainSet = useArgBufPlain ? cap.argumentBuffer : cap.bindingTablePerSet;

	_properties.limits.maxPerStageDescriptorSamplers = plainStage.samplers;
	_properties.limits.maxPerStageDescriptorUniformBuffers = plainStage.uniformBuffers;
	_properties.limits.maxPerStageDescriptorStorageBuffers = plainStage.storageBuffers;
	_properties.limits.maxPerStageDescriptorSampledImages = plainStage.sampledImages;
	_properties.limits.maxPerStageDescriptorStorageImages = plainStage.storageImages;
	_properties.limits.maxPerStageDescriptorInputAttachments = cap.bindingTable.sampledImages;

    _properties.limits.maxPerStageResources = plainStage.resources;
    _properties.limits.maxFragmentCombinedOutputResources = cap.bindingTable.resources;

	// The maxDescriptorSet* aggregate limits are perStage × (number of supported programmable
	// stages sharing a set). Emulated geometry shader adds the geometry stage, so the multiplier is 6
	// (vertex, tessControl, tessEval, geometry, fragment, compute) — not 5. This also keeps the
	// values above CTS's shaderStages-scaled minima: with geometryShader advertised, deqp-VK
	// info.device_properties requires maxDescriptorSetSamplers >= 6·maxPerStageDescriptorSamplers,
	// which the old ×5 (80) violated (ground rule 5 in the dEQP runbook).
	_properties.limits.maxDescriptorSetSamplers = plainSet.samplers;
	_properties.limits.maxDescriptorSetUniformBuffers = plainSet.uniformBuffers;
	_properties.limits.maxDescriptorSetUniformBuffersDynamic = cap.bindingTablePerSet.uniformBuffers;
	_properties.limits.maxDescriptorSetStorageBuffers = plainSet.storageBuffers;
	_properties.limits.maxDescriptorSetStorageBuffersDynamic = cap.bindingTablePerSet.storageBuffers;
	_properties.limits.maxDescriptorSetSampledImages = plainSet.sampledImages;
	_properties.limits.maxDescriptorSetStorageImages = plainSet.storageImages;
	_properties.limits.maxDescriptorSetInputAttachments = cap.bindingTablePerSet.sampledImages;

	_properties.limits.maxClipDistances = 8;	// Per Apple engineers.
	// Cull-to-clip lowering: cull distances are lowered onto the clip-distance hardware (plain
	// pipelines) or the mesh per-primitive cull (GS pipelines), so they share clip's 8 slots —
	// the combined limit stays max(), not the sum (matches D3D11's 8 combined, which is what
	// DXVK exposes).
	_properties.limits.maxCullDistances = _features.shaderCullDistance ? 8 : 0;
	_properties.limits.maxCombinedClipAndCullDistances = max(_properties.limits.maxClipDistances,
															 _properties.limits.maxCullDistances);  // These consume the same slots.

	// Whether handled as a real texture buffer or a 2D texture, this value is likely nowhere near the size of a buffer,
	// needs to fit in 32 bits, and some apps (I'm looking at you, CTS), assume it is low when doing 32-bit math.
	_properties.limits.maxTexelBufferElements = _properties.limits.maxImageDimension2D * (4 * KIBI);
	if (supportsMTLGPUFamily(Apple1)) {
		_properties.limits.maxUniformBufferRange = (uint32_t)min(_metalFeatures.maxMTLBufferSize, (VkDeviceSize)std::numeric_limits<uint32_t>::max());
	} else {
		_properties.limits.maxUniformBufferRange = (64 * KIBI);
	}
	_properties.limits.maxStorageBufferRange = (uint32_t)min(_metalFeatures.maxMTLBufferSize, (VkDeviceSize)std::numeric_limits<uint32_t>::max());
	_properties.limits.maxPushConstantsSize = (4 * KIBI);

    _properties.limits.minMemoryMapAlignment = max(_metalFeatures.mtlBufferAlignment, (VkDeviceSize)64);	// Vulkan spec requires MIN of 64
    _properties.limits.minUniformBufferOffsetAlignment = _metalFeatures.mtlBufferAlignment;
    _properties.limits.minStorageBufferOffsetAlignment = 16;
    // On placement-heap GPUs, align bufferImageGranularity to MTLHeap buffer placement alignment (256 B on Apple Silicon)
    // so adjacent buffers and optimal/linear images do not alias within a heap placement granule (<= 4096 B Roadmap 2022).
    VkDeviceSize bufImgGranularity = _metalFeatures.mtlBufferAlignment;
    if (_metalFeatures.placementHeaps) {
        MTLSizeAndAlign heapBufSA = [_mtlDevice heapBufferSizeAndAlignWithLength: _metalFeatures.mtlBufferAlignment
                                                                         options: MTLResourceStorageModePrivate];
        if (heapBufSA.align > 0) {
            bufImgGranularity = std::max<VkDeviceSize>(bufImgGranularity, mvkEnsurePowerOfTwo(heapBufSA.align));
        }
    }
    _properties.limits.bufferImageGranularity = bufImgGranularity;
    _properties.limits.nonCoherentAtomSize = _metalFeatures.mtlBufferAlignment;

    // Figure out the greatest alignment required by all supported formats, and whether
	// or not they only require alignment to a single texel. We'll use this information
	// to fill out the VkPhysicalDeviceTexelBufferAlignmentProperties struct.
    uint32_t maxStorage = 0, maxUniform = 0;
    bool singleTexelStorage = true, singleTexelUniform = true;

	VkFormatProperties3 fmtProps = {}; // We don't initialize sType as enumerateSupportedFormats doesn't care.
	fmtProps.bufferFeatures = VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT | VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT;

    _pixelFormats.enumerateSupportedFormats(fmtProps, true, [&](VkFormat vk) {
		MTLPixelFormat mtlFmt = _pixelFormats.getMTLPixelFormat(vk);
		if ( !mtlFmt ) { return false; }	// If format is invalid, avoid validation errors on MTLDevice format alignment calls

        NSUInteger alignment = [_mtlDevice minimumTextureBufferAlignmentForPixelFormat: mtlFmt];
        VkFormatProperties3& props = _pixelFormats.getVkFormatProperties3(vk);
        // For uncompressed formats, this is the size of a single texel.
        // Note that no implementations of Metal support compressed formats
        // in a linear texture (including texture buffers). It's likely that even
        // if they did, this would be the absolute minimum alignment.
        uint32_t texelSize = _pixelFormats.getBytesPerBlock(vk);
        // From the spec:
        //   "If the size of a single texel is a multiple of three bytes, then
        //    the size of a single component of the format is used instead."
        if (texelSize % 3 == 0) {
            switch (_pixelFormats.getFormatType(vk)) {
            case kMVKFormatColorInt8:
            case kMVKFormatColorUInt8:
                texelSize = 1;
                break;
            case kMVKFormatColorHalf:
            case kMVKFormatColorInt16:
            case kMVKFormatColorUInt16:
                texelSize = 2;
                break;
            case kMVKFormatColorFloat:
            case kMVKFormatColorInt32:
            case kMVKFormatColorUInt32:
            default:
                texelSize = 4;
                break;
            }
        }
        // back to upstream's test, which is Metal's alignment against the
        // format's texel size and nothing else. added a `residualOK` escape here so both
        // properties could be advertised TRUE while MVKBufferView carried the leftover bytes as a
        // per-descriptor residual the converter added to every texel-buffer coordinate.  That was
        // built for ONE reader, vkd3d-proton, which requires single-texel alignment at device
        // creation -- and it never created a device on this driver . On this hardware every
        // alignment is 16 and most formats are narrower, so both properties now read FALSE, as
        // upstream MoltenVK reports them.
        if (mvkAreAllFlagsEnabled(props.bufferFeatures, VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT)) {
            maxUniform = max(maxUniform, uint32_t(alignment));
            if (alignment > texelSize) { singleTexelUniform = false; }
        }
        if (mvkAreAllFlagsEnabled(props.bufferFeatures, VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT)) {
            maxStorage = max(maxStorage, uint32_t(alignment));
            if (alignment > texelSize) { singleTexelStorage = false; }
        }
        return true;
    });
    _texelBuffAlignProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
    _texelBuffAlignProperties.storageTexelBufferOffsetAlignmentBytes = maxStorage;
    _texelBuffAlignProperties.storageTexelBufferOffsetSingleTexelAlignment = singleTexelStorage;
    _texelBuffAlignProperties.uniformTexelBufferOffsetAlignmentBytes = maxUniform;
    _texelBuffAlignProperties.uniformTexelBufferOffsetSingleTexelAlignment = singleTexelUniform;
    // `_useTexelBufferResidual` used to be derived here and drove the texture
    // construction, the published metadata and the MSL option together.  All three are gone.
    _properties.limits.minTexelBufferOffsetAlignment = max(maxStorage, maxUniform);

    if (supportsMTLGPUFamily(Apple3)) {
        _properties.limits.optimalBufferCopyOffsetAlignment = 16;
    } else if (supportsMTLGPUFamily(Mac1)) {
        _properties.limits.optimalBufferCopyOffsetAlignment = 256;
    } else {
        _properties.limits.optimalBufferCopyOffsetAlignment = 64;
    }

    if (supportsMTLGPUFamily(Apple4) || supportsMTLGPUFamily(Mac1)) {
        _properties.limits.maxFragmentInputComponents = 124;
    } else {
        _properties.limits.maxFragmentInputComponents = 60;
    }

    if (supportsMTLGPUFamily(Apple5) || supportsMTLGPUFamily(Mac1)) {
        _properties.limits.maxTessellationGenerationLevel = 64;
        _properties.limits.maxTessellationPatchSize = 32;
    } else if (supportsMTLGPUFamily(Apple3)) {
        _properties.limits.maxTessellationGenerationLevel = 16;
        _properties.limits.maxTessellationPatchSize = 32;
    } else {
        _properties.limits.maxTessellationGenerationLevel = 0;
        _properties.limits.maxTessellationPatchSize = 0;
    }

    _properties.limits.maxVertexOutputComponents = _properties.limits.maxFragmentInputComponents;

    if (_features.tessellationShader) {
        _properties.limits.maxTessellationControlPerVertexInputComponents = _properties.limits.maxVertexOutputComponents;
        _properties.limits.maxTessellationControlPerVertexOutputComponents = _properties.limits.maxTessellationControlPerVertexInputComponents;
        // Reserve a few for the tessellation levels.
        _properties.limits.maxTessellationControlPerPatchOutputComponents = std::max(_properties.limits.maxFragmentInputComponents - 8, 120u);
        _properties.limits.maxTessellationControlTotalOutputComponents = _properties.limits.maxTessellationPatchSize * _properties.limits.maxTessellationControlPerVertexOutputComponents + _properties.limits.maxTessellationControlPerPatchOutputComponents;
        _properties.limits.maxTessellationEvaluationInputComponents = _properties.limits.maxTessellationControlPerVertexInputComponents;
        _properties.limits.maxTessellationEvaluationOutputComponents = _properties.limits.maxTessellationEvaluationInputComponents;
    } else {
        _properties.limits.maxTessellationControlPerVertexInputComponents = 0;
        _properties.limits.maxTessellationControlPerVertexOutputComponents = 0;
        _properties.limits.maxTessellationControlPerPatchOutputComponents = 0;
        _properties.limits.maxTessellationControlTotalOutputComponents = 0;
        _properties.limits.maxTessellationEvaluationInputComponents = 0;
        _properties.limits.maxTessellationEvaluationOutputComponents = 0;
    }

    _properties.limits.optimalBufferCopyRowPitchAlignment = 1;

	_properties.limits.timestampComputeAndGraphics = VK_TRUE;

	// On non-Apple GPU's, this can vary over time, and is calculated based on actual GPU activity.
	_properties.limits.timestampPeriod = 1.0;
	updateTimestampPeriod();

    _properties.limits.pointSizeRange[0] = 1;
	switch (_properties.vendorID) {
		case kAppleVendorId:
			_properties.limits.pointSizeRange[1] = 511;
			break;
		case kIntelVendorId:
			_properties.limits.pointSizeRange[1] = 256;
			break;
		case kAMDVendorId:
		case kNVVendorId:
		default:
			_properties.limits.pointSizeRange[1] = 64;
			break;
	}

    _properties.limits.pointSizeGranularity = 0.125;
    _properties.limits.lineWidthRange[0] = 1;
    _properties.limits.lineWidthRange[1] = _features.wideLines ? 8 : 1;
    _properties.limits.lineWidthGranularity = _features.wideLines ? 0.125f : 0;

    _properties.limits.standardSampleLocations = VK_TRUE;
    _properties.limits.strictLines = _properties.vendorID == kNVVendorId;

	VkExtent3D wgSize = mvkVkExtent3DFromMTLSize(_mtlDevice.maxThreadsPerThreadgroup);
	_properties.limits.maxComputeWorkGroupSize[0] = wgSize.width;
	_properties.limits.maxComputeWorkGroupSize[1] = wgSize.height;
	_properties.limits.maxComputeWorkGroupSize[2] = wgSize.depth;
	_properties.limits.maxComputeWorkGroupInvocations = max({wgSize.width, wgSize.height, wgSize.depth});

	_properties.limits.maxComputeSharedMemorySize = (uint32_t)_mtlDevice.maxThreadgroupMemoryLength;

    _properties.limits.minTexelOffset = -8;
    _properties.limits.maxTexelOffset = 7;
    _properties.limits.minTexelGatherOffset = _properties.limits.minTexelOffset;
    _properties.limits.maxTexelGatherOffset = _properties.limits.maxTexelOffset;


    // Features with no specific limits - default to effectively unlimited int values

    _properties.limits.maxMemoryAllocationCount = kMVKUndefinedLargeUInt32;
	_properties.limits.maxSamplerAllocationCount = getMaxSamplerCount();
    _properties.limits.maxBoundDescriptorSets = kMVKMaxDescriptorSetCount;

    // Non-power-of-two (INT32_MAX / 2 = 0x3FFFFFFF, matching maxVertexInputAttributeOffset above) so
    // 32-bit (maxComputeWorkGroupCount[i] * local_size) never wraps to 0 for power-of-two workgroup
    // sizes >= 4 while preserving signed int32 addition safety and >= 4,194,304 CTS floor.
    constexpr uint32_t kMVKMaxComputeWorkGroupCount = kMVKUndefinedLargeUInt32 - 1;
    _properties.limits.maxComputeWorkGroupCount[0] = kMVKMaxComputeWorkGroupCount;
    _properties.limits.maxComputeWorkGroupCount[1] = kMVKMaxComputeWorkGroupCount;
    _properties.limits.maxComputeWorkGroupCount[2] = kMVKMaxComputeWorkGroupCount;

    _properties.limits.maxDrawIndexedIndexValue = numeric_limits<uint32_t>::max();
    _properties.limits.maxDrawIndirectCount = kMVKMaxIndirectDrawCount; // 1u << 20 (1,048,576; reconciled with ICB/clamp cap)


    // Features with unknown limits - default to Vulkan required limits

    _properties.limits.subPixelPrecisionBits = 8;
    _properties.limits.subTexelPrecisionBits = 8;
    _properties.limits.mipmapPrecisionBits = 6;
    _properties.limits.viewportSubPixelBits = 0;

    _properties.limits.discreteQueuePriorities = 2;

    _properties.limits.minInterpolationOffset = -0.5;
    _properties.limits.maxInterpolationOffset = 0.5;
    _properties.limits.subPixelInterpolationOffsetBits = 4;


    // Unsupported features - set to zeros generally

    if (_metalFeatures.placementSparse) {
        _properties.limits.sparseAddressSpaceSize = std::max<VkDeviceSize>(16ULL * GIBI, (VkDeviceSize)_metalFeatures.maxMTLBufferSize * 4ULL);
        _properties.sparseProperties.residencyStandard2DBlockShape = VK_TRUE;
        _properties.sparseProperties.residencyStandard2DMultisampleBlockShape = VK_FALSE;
        _properties.sparseProperties.residencyStandard3DBlockShape = VK_FALSE;
        _properties.sparseProperties.residencyAlignedMipSize = VK_FALSE;
        _properties.sparseProperties.residencyNonResidentStrict = VK_FALSE;
    } else {
        _properties.limits.sparseAddressSpaceSize = 0;
    }

    // Emulated geometry shader: geometryShader is advertised (each GS invocation is lowered to a Metal
    // mesh/object pipeline — ). The limits must therefore meet
    // the spec minima for a geometry-capable device; report honest values the GS→mesh path
    // can actually carry. Ceilings come from the mesh substrate (256 vertices == Metal mesh<>
    // vertex cap; per-vertex components ride the vertex/fragment IO width); the Vulkan spec
    // minima (32/64/64/256/1024) are the floor so the advertised feature bit stays legal on
    // every GPU family. (Leaving these 0 while geometryShader=VK_TRUE fails CTS
    // dEQP-VK.info.device_properties — ground rule 5 in the dEQP runbook.)
    _properties.limits.maxGeometryShaderInvocations     = 32;   // spec min; GS instancing via the per-invocation loop
    _properties.limits.maxGeometryInputComponents       = std::max(_properties.limits.maxVertexOutputComponents, 64u);
    _properties.limits.maxGeometryOutputComponents      = std::max(_properties.limits.maxFragmentInputComponents, 64u);
    _properties.limits.maxGeometryOutputVertices        = 256;  // Metal mesh<> vertex ceiling (== spec min)
    _properties.limits.maxGeometryTotalOutputComponents = 1024; // spec min; bounded by the mesh threadgroup output budget
}

#if MVK_MACOS

static uint32_t mvkGetEntryProperty(io_registry_entry_t entry, CFStringRef propertyName) {

	uint32_t value = 0;

	CFTypeRef cfProp = IORegistryEntrySearchCFProperty(entry,
													   kIOServicePlane,
													   propertyName,
													   kCFAllocatorDefault,
													   kIORegistryIterateRecursively |
													   kIORegistryIterateParents);
	if (cfProp) {
		const uint32_t* pValue = reinterpret_cast<const uint32_t*>(CFDataGetBytePtr((CFDataRef)cfProp));
		if (pValue) { value = *pValue; }
		CFRelease(cfProp);
	}

	return value;
}

void MVKPhysicalDevice::initGPUInfoProperties() {
	_properties.deviceType = _hasUnifiedMemory ? VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU : VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
	strlcpy(_properties.deviceName, _mtlDevice.name.UTF8String, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);

	// For Apple Silicon, the Device ID is determined by the highest
	// GPU capability, which is a combination of OS version and GPU type.
	// We determine Apple Silicon directly from the GPU, instead
	// of from the build, in case we are running Rosetta2.
	if (_gpuCapabilities.isAppleGPU) {
		_properties.vendorID = kAppleVendorId;
		_properties.deviceID = getHighestGPUCapability();
		return;
	}

	// If the device has an associated registry ID, we can use that to get the associated IOKit node.
	// The match dictionary is consumed by IOServiceGetMatchingServices and does not need to be released.
	bool isFound = false;
	io_registry_entry_t entry;
	uint64_t regID = _mtlDevice.registryID;
	if (regID) {
		entry = IOServiceGetMatchingService(MACH_PORT_NULL, IORegistryEntryIDMatching(regID));
		if (entry) {
			// That returned the IOGraphicsAccelerator nub. Its parent, then, is the actual PCI device.
			io_registry_entry_t parent;
			if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) == kIOReturnSuccess) {
				isFound = true;
				_properties.vendorID = mvkGetEntryProperty(parent, CFSTR("vendor-id"));
				_properties.deviceID = mvkGetEntryProperty(parent, CFSTR("device-id"));
				IOObjectRelease(parent);
			}
			IOObjectRelease(entry);
		}
	}
	// Iterate all GPU's, looking for a match.
	// The match dictionary is consumed by IOServiceGetMatchingServices and does not need to be released.
	io_iterator_t entryIterator;
	if (!isFound && IOServiceGetMatchingServices(MACH_PORT_NULL,
												 IOServiceMatching("IOPCIDevice"),
												 &entryIterator) == kIOReturnSuccess) {
		while ( !isFound && (entry = IOIteratorNext(entryIterator)) ) {
			if (mvkGetEntryProperty(entry, CFSTR("class-code")) == 0x30000) {	// 0x30000 : DISPLAY_VGA

				// The Intel GPU will always be marked as integrated.
				// Return on a match of either Intel && unified memory, or non-Intel and non-unified memory.
				uint32_t vendorID = mvkGetEntryProperty(entry, CFSTR("vendor-id"));
				if ( (vendorID == kIntelVendorId) == _hasUnifiedMemory) {
					isFound = true;
					_properties.vendorID = vendorID;
					_properties.deviceID = mvkGetEntryProperty(entry, CFSTR("device-id"));
				}
			}
		}
		IOObjectRelease(entryIterator);
	}
}

// Sourced from https://admin.pci-ids.ucw.cz/read/PC/1002
bool MVKPhysicalDevice::isAMDRDNAGPU() {
	assert(_properties.vendorID == kAMDVendorId);
	switch (_properties.deviceID) {
		// RDNA 1
		case 0x7310:	// Radeon PRO W5700X
		case 0x7312:	// Radeon PRO W5700
		case 0x7319:	// Radeon PRO 5700 XT
		case 0x731b:	// Radeon PRO 5700
		case kAMDRadeonRX5700DeviceId:
		case kAMDRadeonRX5500DeviceId:
		case 0x7341:	// Radeon PRO W5500
		case 0x7347:	// Radeon PRO W5500M
		case 0x734f:	// Radeon PRO W5300M
		case 0x7360:	// Radeon PRO 5600M
		case 0x7362:	// Radeon PRO V520/V540

		// RDNA 2
		case 0x73a1:	// Radeon PRO V620
		case 0x73a2:	// Radeon PRO W6900X
		case 0x73a3:	// Radeon PRO W6800
		case 0x73a5:	// Radeon RX 6950 XT
		case kAMDRadeonPROW6800XDeviceId:
		case 0x73ae:	// Radeon PRO V620 Mx
		case 0x73af:	// Radeon RX 6900 XT
		case kAMDRadeonRX6800DeviceId:
		case kAMDRadeonRX6700DeviceId:
		case 0x73e1:	// Radeon PRO W6600M
		case 0x73e3:	// Radeon PRO W6600
		case 0x73ef:	// Radeon RX 6650 XT
		case kAMDRadeonRX6600DeviceId:
		case 0x7421:	// Radeon PRO W6500M
		case 0x7422:	// Radeon PRO W6400
		case 0x7423:	// Radeon PRO W6300(M)
		case 0x7424:	// Radeon RX 6300
		case 0x743f:	// Radeon RX 6400/6500
			return true;
		default:
			return false;
	}
}

#else	//MVK_MACOS

// For Apple Silicon, the Device ID is determined by the highest
// GPU capability, which is a combination of OS version and GPU type.
void MVKPhysicalDevice::initGPUInfoProperties() {
	_properties.vendorID = kAppleVendorId;
	_properties.deviceID = getHighestGPUCapability();
	_properties.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
	strlcpy(_properties.deviceName, _mtlDevice.name.UTF8String, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
}

bool MVKPhysicalDevice::isAMDRDNAGPU() {
	return false;
}

#endif	//MVK_MACOS

// query exact Apple Silicon GPU core count (IOKit on macOS, P-core tier
// fallback on sandboxed iOS/visionOS) to scale the TBDR low-BW coalescing vertex budget
// proportionally to SoC TA throughput without platform-specific #if MVK_IOS heuristics.
void MVKPhysicalDevice::initAppleGPUCoreCount() {
	_gpuCoreCount = 0u;
	if (!_gpuCapabilities.isAppleGPU) { return; }

#if MVK_MACOS
	uint64_t regID = _mtlDevice.registryID;
	if (regID) {
		io_registry_entry_t entry = IOServiceGetMatchingService(MACH_PORT_NULL, IORegistryEntryIDMatching(regID));
		if (entry) {
			CFTypeRef cfProp = IORegistryEntrySearchCFProperty(entry,
															   kIOServicePlane,
															   CFSTR("gpu-core-count"),
															   kCFAllocatorDefault,
															   kIORegistryIterateRecursively |
															   kIORegistryIterateParents);
			if (cfProp) {
				int32_t val = 0;
				if (CFGetTypeID(cfProp) == CFNumberGetTypeID()) {
					CFNumberGetValue((CFNumberRef)cfProp, kCFNumberSInt32Type, &val);
				} else if (CFGetTypeID(cfProp) == CFDataGetTypeID() &&
						   CFDataGetLength((CFDataRef)cfProp) >= (CFIndex)sizeof(val)) {
					memcpy(&val, CFDataGetBytePtr((CFDataRef)cfProp), sizeof(val));
				}
				if (val > 0 && val <= 256) { _gpuCoreCount = (uint32_t)val; }
				CFRelease(cfProp);
			}
			IOObjectRelease(entry);
		}
	}
#endif	// MVK_MACOS

	if (_gpuCoreCount == 0u) {
		int32_t pCores = 0;
		size_t sz = sizeof(pCores);
		if (sysctlbyname("hw.perflevel0.physicalcpu", &pCores, &sz, nullptr, 0) != 0 || pCores < 0) {
			pCores = 0;
		}
		if (pCores == 0 || pCores <= 2) { _gpuCoreCount = 6u; }
		else if (pCores <= 4)           { _gpuCoreCount = 8u; }
		else if (pCores <= 10)          { _gpuCoreCount = 16u; }
		else                            { _gpuCoreCount = 32u; }
	}
}

// Since this is a uint8_t array, use Big-Endian byte ordering,
// so a hex dump of the array is human readable in its parts.
void MVKPhysicalDevice::initPipelineCacheUUID() {
	// Clear the UUID
	mvkClear(&_properties.pipelineCacheUUID, VK_UUID_SIZE);

	size_t uuidComponentOffset = 0;

	// First 4 bytes contains MoltenVK revision.
	// This is captured either as the MoltenVK Git revision, or if that's not available, as the MoltenVK version.
	uint32_t mvkRev = getMoltenVKGitRevision();
	if ( !mvkRev ) { mvkRev = MVK_VERSION; }
	*(uint32_t*)&_properties.pipelineCacheUUID[uuidComponentOffset] = NSSwapHostIntToBig(mvkRev);
	uuidComponentOffset += sizeof(mvkRev);

	// Next 4 bytes contains highest GPU capability supported by this device
	uint32_t gpuCap = getHighestGPUCapability();
	*(uint32_t*)&_properties.pipelineCacheUUID[uuidComponentOffset] = NSSwapHostIntToBig(gpuCap);
	uuidComponentOffset += sizeof(gpuCap);

	// Next 4 bytes contains flags based on enabled Metal features that
	// might affect the contents of the pipeline cache (mostly MSL content).
	uint32_t mtlFeatures = 0;
	mtlFeatures |= (_isUsingMetalArgumentBuffers ? 1u : 0u) << 0;
	mtlFeatures |= (_emulatesSamplerReduction ? 1u : 0u) << 1;
	mtlFeatures |= (_emulatesSamplerLodBias ? 1u : 0u) << 2;
	mtlFeatures |= (supportsFragmentShaderBarycentric() ? 1u : 0u) << 3;
	mtlFeatures |= (getMVKConfig().enableRobustBufferAccess ? 1u : 0u) << 4;
	mtlFeatures |= (getMVKConfig().forcePositionInvariant ? 1u : 0u) << 5;
	mtlFeatures |= ((supportsFramebufferFetchSubpasses() && !mvkFBFetchTestDisabled()) ? 1u : 0u) << 6;
	mtlFeatures |= ((_gpuCapabilities.isAppleGPU && !mvkUBOTestNoDeviceDemote()) ? 1u : 0u) << 7;
	mtlFeatures |= (!mvkSamplerTestNoFCSpecialize() ? 1u : 0u) << 8;
	mtlFeatures |= (!mvkSamplerTestNoReduceGather() ? 1u : 0u) << 9;
	*(uint32_t*)&_properties.pipelineCacheUUID[uuidComponentOffset] = NSSwapHostIntToBig(mtlFeatures);
	uuidComponentOffset += sizeof(mtlFeatures);

	// Monotonic pipeline-cache schema version covering Cereal archive layout and runtime identity.
	constexpr uint32_t kMVKPipelineCacheSchemaVersion = 40;
	*(uint32_t*)&_properties.pipelineCacheUUID[uuidComponentOffset] = NSSwapHostIntToBig(kMVKPipelineCacheSchemaVersion);
	uuidComponentOffset += sizeof(kMVKPipelineCacheSchemaVersion);
}

// Combine OS major (8 bits), OS minor (8 bits), Mac GPU family (8 bits), and
// Apple GPU family (8 bits) into one 32-bit value summarizing highest GPU capability.
uint32_t MVKPhysicalDevice::getHighestGPUCapability() {
	float fosMaj;
	float fosMin = modf(mvkOSVersion(), &fosMaj);
	uint8_t osMaj = (uint8_t)fosMaj;
	uint8_t osMin = (uint8_t)(fosMin * 100);
	uint8_t gpuM = _gpuCapabilities.getHighestMacGPU();
	uint8_t gpuA = _gpuCapabilities.getHighestAppleGPU();
	return (osMaj << 24) + (osMin << 16) + (gpuM << 8) + gpuA;
}

// Retrieve the SPIRV-Cross Git revision hash from a derived header file,
// which is generated in advance, either statically, or more typically in
// an early build phase script, and contains a line similar to the following:
// static const char* mvkRevString = "fc0750d67cfe825b887dd2cf25a42e9d9a013eb2";
uint32_t MVKPhysicalDevice::getMoltenVKGitRevision() {

#include "mvkGitRevDerived.h"

	static const string revStr(mvkRevString, 0, 8);		// We just need the first 8 chars
	static const string lut("0123456789ABCDEF");

	uint32_t revVal = 0;
	for (char c : revStr) {
		size_t cVal = lut.find(toupper(c));
		if (cVal != string::npos) {
			revVal <<= 4;
			revVal += cVal;
		}
	}
	return revVal;
}

void MVKPhysicalDevice::setMemoryHeap(uint32_t heapIndex, VkDeviceSize heapSize, VkMemoryHeapFlags heapFlags) {
	_memoryProperties.memoryHeaps[heapIndex].size = heapSize;
	_memoryProperties.memoryHeaps[heapIndex].flags = heapFlags;
}

void MVKPhysicalDevice::setMemoryType(uint32_t typeIndex, uint32_t heapIndex, VkMemoryPropertyFlags propertyFlags) {
	_memoryProperties.memoryTypes[typeIndex].heapIndex = heapIndex;
	_memoryProperties.memoryTypes[typeIndex].propertyFlags = propertyFlags;
}

bool MVKPhysicalDevice::isNVIDIAGPU() const {
	return _properties.vendorID == kNVVendorId;
}

bool MVKPhysicalDevice::isIntelGPU() const {
	return _properties.vendorID == kIntelVendorId;
}

bool MVKPhysicalDevice::isMacGPUFamily1() const {
	return !_gpuCapabilities.isAppleGPU && _gpuCapabilities.supportsMac1 && !_gpuCapabilities.supportsMac2;
}

bool MVKPhysicalDevice::shouldEmulateReversedDepthViewport() const {
	// Reversed Metal viewport depth is broken on legacy AMD Mac2 GPUs without Metal 3 support.
	// This is roughly Radeon Pro 5xx-class hardware.
	return _properties.vendorID == kAMDVendorId && _gpuCapabilities.supportsMac2 && !_gpuCapabilities.supportsMetal3;
}

void MVKPhysicalDevice::initMemoryProperties() {

	mvkClear(&_memoryProperties);	// Start with everything cleared

	// Main heap
	uint32_t mainHeapIdx = 0;
	setMemoryHeap(mainHeapIdx, getVRAMSize(), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);

	// Optional second heap for shared memory
	uint32_t sharedHeapIdx;
	VkMemoryPropertyFlags sharedTypePropFlags;
	if (_hasUnifiedMemory) {
		// Shared memory goes in the single main heap in unified memory, and per Vulkan spec must be marked local
		sharedHeapIdx = mainHeapIdx;
		sharedTypePropFlags = MVK_VK_MEMORY_TYPE_METAL_SHARED | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	} else {
		// Define a second heap to mark the shared memory as non-local
		sharedHeapIdx = mainHeapIdx + 1;
		setMemoryHeap(sharedHeapIdx, mvkGetSystemMemorySize(), 0);
		sharedTypePropFlags = MVK_VK_MEMORY_TYPE_METAL_SHARED;
	}

	_memoryProperties.memoryHeapCount = sharedHeapIdx + 1;

	// Memory types
	uint32_t typeIdx = 0;

	// Private storage
	uint32_t privateBit = 1 << typeIdx;
	setMemoryType(typeIdx, mainHeapIdx, MVK_VK_MEMORY_TYPE_METAL_PRIVATE);
	typeIdx++;

	// Shared storage
	uint32_t sharedBit = 1 << typeIdx;
	setMemoryType(typeIdx, sharedHeapIdx, sharedTypePropFlags);
	typeIdx++;

	// Managed storage. On all Apple Silicon, use Shared instead.
	uint32_t managedBit = 0;
#if MVK_MACOS
	if ( !_gpuCapabilities.isAppleGPU ) {
		managedBit = 1 << typeIdx;
		setMemoryType(typeIdx, mainHeapIdx, MVK_VK_MEMORY_TYPE_METAL_MANAGED);
		typeIdx++;
	}
#endif

	// Memoryless storage
	uint32_t memlessBit = 0;
	if (supportsMTLGPUFamily(Apple1)) {
		memlessBit = 1 << typeIdx;
		setMemoryType(typeIdx, mainHeapIdx, MVK_VK_MEMORY_TYPE_METAL_MEMORYLESS);
		typeIdx++;
	}

	_memoryProperties.memoryTypeCount = typeIdx;

	_privateMemoryTypes			= privateBit | memlessBit;
	_hostVisibleMemoryTypes		= sharedBit | managedBit;
	_hostCoherentMemoryTypes 	= sharedBit;
	_lazilyAllocatedMemoryTypes	= memlessBit;
	_allMemoryTypes				= privateBit | sharedBit | managedBit | memlessBit;
}

MVK_PUBLIC_SYMBOL MTLStorageMode MVKPhysicalDevice::getMTLStorageModeFromVkMemoryPropertyFlags(VkMemoryPropertyFlags vkFlags) {

	// If not visible to the host, use Private, or Memoryless if available and lazily allocated.
	if ( !mvkAreAllFlagsEnabled(vkFlags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ) {
#if !MVK_OS_SIMULATOR
		if (_gpuCapabilities.isAppleGPU && mvkAreAllFlagsEnabled(vkFlags, VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)) {
			return MTLStorageModeMemoryless;
		}
#endif
		return MTLStorageModePrivate;
	}

	// If visible to the host and coherent: Shared
	if (mvkAreAllFlagsEnabled(vkFlags, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
		return MTLStorageModeShared;
	}

	// If visible to the host, but not coherent: Shared on Apple Silicon, Managed on other GPUs.
#if MVK_MACOS
	return _gpuCapabilities.isAppleGPU ? MTLStorageModeShared : MTLStorageModeManaged;
#else
	return MTLStorageModeShared;
#endif
}

uint64_t MVKPhysicalDevice::getVRAMSize() {
	if (_hasUnifiedMemory) {
		return mvkGetSystemMemorySize();
	} else {
		// There's actually no way to query the total physical VRAM on the device in Metal.
		// Just default to using the recommended max working set size (i.e. the budget).
		return getRecommendedMaxWorkingSetSize();
	}
}

// If possible, retrieve from the MTLDevice, otherwise from available memory size, or a fixed conservative estimate.
uint64_t MVKPhysicalDevice::getRecommendedMaxWorkingSetSize() const {
	if ( [_mtlDevice respondsToSelector: @selector(recommendedMaxWorkingSetSize)]) {
		return _mtlDevice.recommendedMaxWorkingSetSize;
	}
	uint64_t freeMem = mvkGetAvailableMemorySize();
	return freeMem ? freeMem : 256 * MEBI;
}

// If possible, retrieve from the MTLDevice, otherwise use the current memory used by this process.
size_t MVKPhysicalDevice::getCurrentAllocatedSize() const {
	return _mtlDevice.currentAllocatedSize;
}

// When using argument buffers, Metal imposes a hard limit on the number of MTLSamplerState
// objects that can be created within the app. When not using argument buffers, no such
// limit is imposed. This has been verified with testing up to 1M MTLSamplerStates.
uint32_t MVKPhysicalDevice::getMaxSamplerCount() const {
	if (_isUsingMetalArgumentBuffers) {
		return (uint32_t)_mtlDevice.maxArgumentBufferSamplerCount;
	} else {
		return 1000000u;
	}
}

MVKDescriptorCapacity MVKPhysicalDevice::getDescriptorCapacity() const {
	MVKDescriptorCapacity cap = {};

	cap.bindingTable.samplers = _metalFeatures.maxPerStageSamplerCount;
	cap.bindingTable.uniformBuffers = _metalFeatures.maxPerStageBufferCount;
	cap.bindingTable.storageBuffers = _metalFeatures.maxPerStageBufferCount;
	cap.bindingTable.sampledImages = _metalFeatures.maxPerStageTextureCount;
	cap.bindingTable.storageImages = _metalFeatures.maxPerStageStorageTextureCount;
	cap.bindingTable.resources = _metalFeatures.maxPerStageBufferCount + _metalFeatures.maxPerStageTextureCount;

	const uint32_t descriptorSetStageCount = 6u;
	cap.bindingTablePerSet.samplers = descriptorSetStageCount * cap.bindingTable.samplers;
	cap.bindingTablePerSet.uniformBuffers = descriptorSetStageCount * cap.bindingTable.uniformBuffers;
	cap.bindingTablePerSet.storageBuffers = descriptorSetStageCount * cap.bindingTable.storageBuffers;
	cap.bindingTablePerSet.sampledImages = descriptorSetStageCount * cap.bindingTable.sampledImages;
	cap.bindingTablePerSet.storageImages = descriptorSetStageCount * cap.bindingTable.storageImages;
	cap.bindingTablePerSet.resources = descriptorSetStageCount * cap.bindingTable.resources;

	cap.argumentBuffer.samplers = getMaxSamplerCount();
	cap.argumentBuffer.uniformBuffers = 1000000u;
	cap.argumentBuffer.storageBuffers = 1000000u;
	cap.argumentBuffer.sampledImages = 1000000u;
	cap.argumentBuffer.storageImages = 1000000u;
	cap.argumentBuffer.resources = 1000000u;

	// Vulkan imposes a minimum maximum of 1024 descriptors per set.
	if (supportsDescriptorBuffer()) {
		cap.perSetDescriptors = std::max(std::min(cap.argumentBuffer.samplers, cap.argumentBuffer.resources), 1024u);
	} else {
		cap.perSetDescriptors = std::max(4u * (_metalFeatures.maxPerStageBufferCount +
											   _metalFeatures.maxPerStageTextureCount +
											   _metalFeatures.maxPerStageSamplerCount), 1024u);
	}
	return cap;
}

void MVKPhysicalDevice::initExternalMemoryProperties() {

	// Common
	_hostPointerExternalMemoryProperties.externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
	_hostPointerExternalMemoryProperties.exportFromImportedHandleTypes = 0;
	_hostPointerExternalMemoryProperties.compatibleHandleTypes = (VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT |
																  VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT);

	// Buffers
	_mtlBufferExternalMemoryProperties.externalMemoryFeatures = (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
																 VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
	_mtlBufferExternalMemoryProperties.exportFromImportedHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT;
	_mtlBufferExternalMemoryProperties.compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT;

	// Images
	_mtlTextureExternalMemoryProperties.externalMemoryFeatures = (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
																  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT |
																  VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
	_mtlTextureExternalMemoryProperties.exportFromImportedHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT;
	_mtlTextureExternalMemoryProperties.compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT;

	if (_metalFeatures.placementHeaps) {
		_mtlBufferHeapExternalMemoryProperties = _mtlBufferExternalMemoryProperties;
		_mtlBufferHeapExternalMemoryProperties.exportFromImportedHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
		_mtlBufferHeapExternalMemoryProperties.compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;

		_mtlTextureHeapExternalMemoryProperties = _mtlTextureExternalMemoryProperties;
		_mtlTextureHeapExternalMemoryProperties.exportFromImportedHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
		_mtlTextureHeapExternalMemoryProperties.compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
	} else {
		_mtlBufferHeapExternalMemoryProperties = _emptyExtMemProps;
		_mtlTextureHeapExternalMemoryProperties = _emptyExtMemProps;
	}
}

void MVKPhysicalDevice::initExtensions() {
	MVKExtensionList* pWritableExtns = (MVKExtensionList*)&_supportedExtensions;
	pWritableExtns->disableAllButEnabledDeviceExtensions();

	if (!_metalFeatures.subgroupUniformControlFlow) {
		pWritableExtns->vk_KHR_shader_subgroup_uniform_control_flow.enabled = false;
	}
	if (!_metalFeatures.maximalReconvergence) {
		pWritableExtns->vk_KHR_shader_maximal_reconvergence.enabled = false;
	}
	if (!_metalFeatures.quadControlFlow || !_metalFeatures.quadPermute) {
		pWritableExtns->vk_KHR_shader_quad_control.enabled = false;
	}
	if (!_metalFeatures.samplerMirrorClampToEdge) {
		pWritableExtns->vk_KHR_sampler_mirror_clamp_to_edge.enabled = false;
	}
	if (!_metalFeatures.programmableSamplePositions) {
		pWritableExtns->vk_EXT_sample_locations.enabled = false;
	}
	if (!_metalFeatures.rasterOrderGroups) {
		pWritableExtns->vk_EXT_fragment_shader_interlock.enabled = false;
	}
	if (!_metalFeatures.postDepthCoverage) {
		pWritableExtns->vk_EXT_post_depth_coverage.enabled = false;
	}
	if (!_metalFeatures.stencilFeedback) {
		pWritableExtns->vk_EXT_shader_stencil_export.enabled = false;
	}
	if (!_metalFeatures.astcHDRTextures) {
		pWritableExtns->vk_EXT_texture_compression_astc_hdr.enabled = false;
	}
	if (!_metalFeatures.simdPermute && !_metalFeatures.quadPermute) {
		pWritableExtns->vk_KHR_shader_subgroup_extended_types.enabled = false;
		pWritableExtns->vk_KHR_shader_subgroup_rotate.enabled = false;
		pWritableExtns->vk_EXT_shader_subgroup_ballot.enabled = false;
		pWritableExtns->vk_EXT_shader_subgroup_vote.enabled = false;
	}
	if (!supportsFragmentShaderBarycentric()) {
		pWritableExtns->vk_KHR_fragment_shader_barycentric.enabled = false;
		pWritableExtns->vk_NV_fragment_shader_barycentric.enabled = false;
	}
	if (!supportsMeshShaders()) {
		pWritableExtns->vk_EXT_mesh_shader.enabled = false;
	}
	if (!_metalFeatures.arrayOfTextures || !_metalFeatures.arrayOfSamplers) {
		pWritableExtns->vk_EXT_descriptor_indexing.enabled = false;

		// Depends on descriptor indexing
		pWritableExtns->vk_KHR_acceleration_structure.enabled = false;
	}
	if (!_metalFeatures.placementHeaps) {
		pWritableExtns->vk_EXT_image_2d_view_of_3d.enabled = false;
	}
	if (!_metalFeatures.textureViewMinLOD) {
		pWritableExtns->vk_EXT_image_view_min_lod.enabled = false;
	}
	if (!_metalFeatures.accelerationStructures) {
		pWritableExtns->vk_KHR_acceleration_structure.enabled = false;
	}
	if (!advertisesSamplerReduction()) {
		pWritableExtns->vk_EXT_sampler_filter_minmax.enabled = false;
	}

    // gpuAddress requires Tier2 argument buffer support (per feedback from Apple engineers).
    if (_metalFeatures.argumentBuffersTier < MTLArgumentBuffersTier2) {
		pWritableExtns->vk_KHR_buffer_device_address.enabled = false;
		pWritableExtns->vk_EXT_buffer_device_address.enabled = false;

        // Depends on device address
        pWritableExtns->vk_KHR_acceleration_structure.enabled = false;
	}

	// Ray queries depend on acceleration structures.
	if (!pWritableExtns->vk_KHR_acceleration_structure.enabled) {
		pWritableExtns->vk_KHR_ray_query.enabled = false;
		pWritableExtns->vk_KHR_ray_tracing_maintenance1.enabled = false;
	}

	// Ray tracing pipelines depend on acceleration structures, and stay config-gated
	// while under development.
	if (!pWritableExtns->vk_KHR_acceleration_structure.enabled || !getMVKConfig().enableRayTracingPipeline) {
		pWritableExtns->vk_KHR_ray_tracing_pipeline.enabled = false;
	}

	if (!_emulatesInt64Atomics) {
		pWritableExtns->vk_KHR_shader_atomic_int64.enabled = false;
	}

	if (!_gpuCapabilities.isAppleGPU) {
		pWritableExtns->vk_AMD_shader_image_load_store_lod.enabled = false;
		pWritableExtns->vk_IMG_format_pvrtc.enabled = false;
	}

#if MVK_USE_METAL_PRIVATE_API
	if (!getMVKConfig().useMetalPrivateAPI) {
#endif
		pWritableExtns->vk_EXT_legacy_dithering.enabled = false;
		pWritableExtns->vk_EXT_non_seamless_cube_map.enabled = false;
		pWritableExtns->vk_EXT_primitive_topology_list_restart.enabled = false;
		pWritableExtns->vk_EXT_provoking_vertex.enabled = false;
#if MVK_USE_METAL_PRIVATE_API
	}
#endif

	// Descriptor buffer requires Metal 3 argument buffers (tier 2), residency sets, native texture
	// swizzle & atomics, Vulkan spec minimums (using getVRAMSize() since initMemoryProperties()
	// runs after initExtensions()), and explicit user opt-in (the single read of enableDescriptorBuffer).
	if (
#if !MVK_XCODE_16
		true ||
#endif
		!_isUsingMetalArgumentBuffers ||
		_metalFeatures.needsArgumentBufferEncoders ||
		_metalFeatures.argumentBuffersTier < MTLArgumentBuffersTier2 ||
		!_metalFeatures.residencySets ||
		!_metalFeatures.nativeTextureSwizzle ||
		!_metalFeatures.nativeTextureAtomics ||
		getMaxSamplerCount() < 2032u ||
		_metalFeatures.maxMTLBufferSize < (((1ull << 20) - (1ull << 15)) * 16ull) ||
		getVRAMSize() < (1ull << 27) ||
		std::max<VkDeviceSize>(16u, _metalFeatures.mtlConstantBufferAlignment) > 256u ||
		!getMVKConfig().enableDescriptorBuffer) {
		pWritableExtns->vk_EXT_descriptor_buffer.enabled = false;
	}

#if MVK_USE_METALFX
	// Streamline 2.x Vulkan DLSS plugins statically request VK_NVX_binary_import and
	// VK_NVX_image_view_handle at device creation while routing DLSS execution through our
	// MetalFX NGX provider. Advertise both strictly when NVIDIA vendor spoofing + MetalFX
	// are explicitly enabled on a MetalFX-capable device; invisible to CTS and native apps.
	if (mvkIsAnyFlagEnabled(getMVKConfig().advertiseExtensions, MVK_CONFIG_ADVERTISE_EXTENSIONS_ALL) &&
		getMVKConfig().metalFXUpscaleEnabled &&
		getMVKConfig().spoofVendorID == 0x10de &&
		MVKMetalFXManager::isSupportedMTLDevice(_mtlDevice)) {
		pWritableExtns->vk_NVX_binary_import.enabled = true;
		pWritableExtns->vk_NVX_image_view_handle.enabled = true;
		// When NVIDIA proprietary driver spoofing is also armed (Streamline/RTX capability probe),
		// advertise VK_NV_mesh_shader so Turing+ RTX detection succeeds while drawing uses VK_EXT_mesh_shader.
		if (getMVKConfig().spoofDriverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
			pWritableExtns->vk_NV_mesh_shader.enabled = true;
		}
	}
#endif
}

void MVKPhysicalDevice::initCounterSets() {
	_timestampMTLCounterSet = nil;
	@autoreleasepool {
		if (_metalFeatures.counterSamplingPoints) {
			NSArray<id<MTLCounterSet>>* counterSets = _mtlDevice.counterSets;

			if (needsCounterSetRetained()) { [counterSets retain]; }

			for (id<MTLCounterSet> cs in counterSets){
				NSString* csName = cs.name;
				if ( [csName caseInsensitiveCompare: MTLCommonCounterSetTimestamp] == NSOrderedSame) {
					NSArray<id<MTLCounter>>* countersInSet = cs.counters;
					for(id<MTLCounter> ctr in countersInSet) {
						if ( [ctr.name caseInsensitiveCompare: MTLCommonCounterTimestamp] == NSOrderedSame) {
							_timestampMTLCounterSet = [cs retain];		// retained
							break;
						}
					}
					break;
				}
			}
		}
	}
}

// Determine whether Vulkan semaphores should use a MTLEvent, CPU callbacks, or should limit
// Vulkan to a single queue and use Metal's implicit guarantees that all operations submitted
// to a queue will give the same result as if they had been run in submission order.
// MTLEvents for semaphores are preferred, but can sometimes prove troublesome on some platforms,
// and so may be disabled on those platforms, unless explicitly requested. If MTLEvents are
// unusable,
void MVKPhysicalDevice::initVkSemaphoreStyle() {

	// Default to single queue if other options unavailable.
	_vkSemaphoreStyle = MVKSemaphoreStyleSingleQueue;

	switch (getMVKConfig().semaphoreSupportStyle) {
		case MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_METAL_EVENTS_WHERE_SAFE: {
			bool isNVIDIA = _properties.vendorID == kNVVendorId;
			bool isRosetta2 = _gpuCapabilities.isAppleGPU && !TARGET_CPU_ARM64;
			if (!(isRosetta2 || isNVIDIA)) { _vkSemaphoreStyle = MVKSemaphoreStyleUseMTLEvent; }
			break;
		}
		case MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_METAL_EVENTS:
			_vkSemaphoreStyle = MVKSemaphoreStyleUseMTLEvent;
			break;
		case MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_CALLBACK:
			_vkSemaphoreStyle = MVKSemaphoreStyleUseEmulation;
			break;
		case MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_SINGLE_QUEUE:
		default:
			break;
	}
}

// Workaround for a bug in Intel Iris Plus Graphics driver where the counterSets array is
// not properly retained internally, and becomes a zombie when counterSets is called more
// than once, which occurs when an app creates more than one VkInstance. This workaround
// will cause a very small memory leak on systems that do not have this bug, so we apply
// the workaround only when absolutely needed for specific devices. The list of deviceIDs
// is sourced from the list of Intel Iris Plus Graphics Gen11 tier G7 devices found here:
// https://en.wikipedia.org/wiki/List_of_Intel_graphics_processing_units#Gen11
bool MVKPhysicalDevice::needsCounterSetRetained() {

#if MVK_MACOS
	switch (_properties.vendorID) {
		case kIntelVendorId:
			switch (_properties.deviceID) {
				case 0x8a51:
				case 0x8a52:
				case 0x8a53:
				case 0x8a5a:
				case 0x8a5c:
					return true;
				default:
					return false;
			}
		default:
			return false;
	}
#else
	return false;
#endif
}

void MVKPhysicalDevice::logGPUInfo() {
	string logMsg = "GPU device:";
	logMsg += "\n\tmodel: %s";
	logMsg += "\n\ttype: %s";
	logMsg += "\n\tvendorID: %#06x";
	logMsg += "\n\tdeviceID: %#06x";
	logMsg += "\n\tpipelineCacheUUID: %s";
	logMsg += "\n\tGPU memory available: %llu MB";
	logMsg += "\n\tGPU memory used: %llu MB";
	logMsg += "\n\tMetal Shading Language %s";
	logMsg += "\n\tsupports the following GPU Features:";

	if (supportsMTLGPUFamily(Metal4)) { logMsg += "\n\t\tGPU Family Metal 4"; } else
	if (supportsMTLGPUFamily(Metal3)) { logMsg += "\n\t\tGPU Family Metal 3"; }

	if (supportsMTLGPUFamily(Apple11)) { logMsg += "\n\t\tGPU Family Apple 11"; } else
	if (supportsMTLGPUFamily(Apple10)) { logMsg += "\n\t\tGPU Family Apple 10"; } else
	if (supportsMTLGPUFamily(Apple9)) { logMsg += "\n\t\tGPU Family Apple 9"; } else
	if (supportsMTLGPUFamily(Apple8)) { logMsg += "\n\t\tGPU Family Apple 8"; } else
	if (supportsMTLGPUFamily(Apple7)) { logMsg += "\n\t\tGPU Family Apple 7"; } else
	if (supportsMTLGPUFamily(Apple6)) { logMsg += "\n\t\tGPU Family Apple 6"; } else
	if (supportsMTLGPUFamily(Apple5)) { logMsg += "\n\t\tGPU Family Apple 5"; } else
	if (supportsMTLGPUFamily(Apple4)) { logMsg += "\n\t\tGPU Family Apple 4"; } else
	if (supportsMTLGPUFamily(Apple3)) { logMsg += "\n\t\tGPU Family Apple 3"; } else
	if (supportsMTLGPUFamily(Apple2)) { logMsg += "\n\t\tGPU Family Apple 2"; } else
	if (supportsMTLGPUFamily(Apple1)) { logMsg += "\n\t\tGPU Family Apple 1"; }

	if (supportsMTLGPUFamily(Mac1)) { logMsg += "\n\t\tGPU Family Mac 1"; }
	if (supportsMTLGPUFamily(Mac2)) { logMsg += "\n\t\tGPU Family Mac 2"; }

	logMsg += "\n\t\tRead-Write Texture Tier ";
	logMsg += _mtlDevice.readWriteTextureSupport == MTLReadWriteTextureTier2 ? "2" : "1";

	string devTypeStr;
	switch (_properties.deviceType) {
		case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
			devTypeStr = "Discrete";
			break;
		case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
			devTypeStr = "Integrated";
			break;
		case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
			devTypeStr = "Virtual";
			break;
		case VK_PHYSICAL_DEVICE_TYPE_CPU:
			devTypeStr = "CPU Emulation";
			break;
		default:
			devTypeStr = "Unknown";
			break;
	}

	NSUUID* nsUUID = [[NSUUID alloc] initWithUUIDBytes: _properties.pipelineCacheUUID];		// temp retain
	MVKLogInfo(logMsg.c_str(), getName(), devTypeStr.c_str(),
             _properties.vendorID, _properties.deviceID, nsUUID.UUIDString.UTF8String,
             getRecommendedMaxWorkingSetSize() / MEBI, getCurrentAllocatedSize() / MEBI,
             mvk::SPIRVToMSLConversionOptions::printMSLVersion(_metalFeatures.mslVersion).c_str());
	[nsUUID release];																		// temp release
}

MVKPhysicalDevice::~MVKPhysicalDevice() {
	mvkDestroyContainerContents(_queueFamilies);
	[_timestampMTLCounterSet release];

	uint64_t memUsed = getCurrentAllocatedSize();	// Retrieve before releasing MTLDevice
	[_mtlDevice release];

	MVKLogInfo("Destroyed VkPhysicalDevice for GPU %s with %llu MB of GPU memory still allocated.", getName(), memUsed / MEBI);
}

#pragma mark - MVKLiveList

MVKLiveList::Group* MVKLiveList::getGroup(id object) {
	static constexpr size_t GOLDEN_RATIO = 0x9e3779b97f4a7c16ull;
	size_t idx = reinterpret_cast<size_t>(object) * GOLDEN_RATIO;
	idx >>= sizeof(size_t) * CHAR_BIT - GROUP_BITS;
	return &groups[idx];
}

void MVKLiveList::add(id object) {
	_adds.fetch_add(1, std::memory_order_relaxed);
	Group* group = getGroup(object);
	std::lock_guard<Lock> guard(group->lock);
	group->entries[object]++;
}

// Walk all 16 groups. Called once, at device destruction, so the per-group lock cost is irrelevant
// and taking them one at a time is fine: nothing else is running by then.
void MVKLiveList::stats(size_t& outEntries, uint64_t& outRefSum, uint64_t& outAdds) {
	size_t entries = 0;
	uint64_t refSum = 0;
	for (auto& group : groups) {
		std::lock_guard<Lock> guard(group.lock);
		entries += group.entries.size();
		for (auto& e : group.entries) { refSum += e.second; }
	}
	outEntries = entries;
	outRefSum = refSum;
	outAdds = _adds.load(std::memory_order_relaxed);
}

void MVKLiveList::remove(id object) {
	Group* group = getGroup(object);
	std::lock_guard<Lock> guard(group->lock);
	auto it = group->entries.find(object);
	if (it == group->entries.end())
		return;
	if (it->second <= 1)
		group->entries.erase(it);
	else
		it->second--;
}

std::pair<MVKLiveList::Lock*, bool> MVKLiveList::isLive_(id object) {
	Group* group = getGroup(object);
	group->lock.lock();
	return { &group->lock, group->entries.find(object) != group->entries.end() };
}

#pragma mark - MVKVisibilityBuffer

#if MVK_ENABLE_TEST_KNOBS
// Gate self-test knob for the low/high fence boundary — see MVKVisibilityBuffer::currentFence().
bool MVKVisibilityBuffer::_faultLoHiBoundary = [] {
	const char* s = getenv("MVK_VIZFENCE_TEST_LOHI_BUG");
	return mvkTestKnobOn(s);
}();
#endif

MVKVisibilityBuffer::MVKVisibilityBuffer(id<MTLDevice> device, NSUInteger size, uint32_t nameIdx) {
	_halfSize = static_cast<uint32_t>(size / 2);
	assert(_halfSize % kMVKQuerySlotSizeInBytes == 0);
	@autoreleasepool {
		MTLResourceOptions options = MTLResourceHazardTrackingModeUntracked | MTLResourceStorageModePrivate;
		_buffer = [device newBufferWithLength:_halfSize * 2 options:options];
		if (_buffer) {
			[_buffer setLabel:[NSString stringWithFormat:@"Metal Visibility Result Buffer %d", nameIdx]];
			for (uint32_t gid = 0; gid < std::size(_fences); gid++) {
				for (uint32_t lohi = 0; lohi < std::size(_fences[0]); lohi++) {
					_fences[gid][lohi] = [device newFence];
					[_fences[gid][lohi] setLabel:[NSString stringWithFormat:@"Visibility Fence %d %c%d", nameIdx, lohi ? 'H' : 'L', gid]];
				}
			}
		}
	}
	runFenceBoundarySelfTest();		// no-op unless boundary self-test is armed
}

#if MVK_ENABLE_TEST_KNOBS
void MVKVisibilityBuffer::runFenceBoundarySelfTest() const {
	static const char* path = getenv("MVK_VIZFENCE_SELFTEST");
	if ( !path || !*path || !_buffer ) { return; }

	uint32_t violations = 0, slots = 0;
	uint32_t prev = fenceHalfForOffset(0);
	for (uint32_t ofs = 0; ofs < _halfSize * 2; ofs += kMVKQuerySlotSizeInBytes) {
		uint32_t idx = fenceHalfForOffset(ofs);
		bool isFirst = (ofs == 0 || ofs == _halfSize);		// == isFirstWithCurrentFence()
		bool changed = (ofs == 0) || (idx != prev);
		if (isFirst != changed) { violations++; }
		// A slot must also land in the half it physically lives in, or a wait would be
		// placed on a fence guarding the other half's memory entirely.
		if (idx != (ofs < _halfSize ? 0u : 1u)) { violations++; }
		prev = idx;
		slots++;
	}
	if (FILE* f = fopen(path, "a")) {
		fprintf(f, "vizfence_selftest=%u:%u:%u\n", violations, slots,
				_halfSize / (uint32_t)kMVKQuerySlotSizeInBytes);
		fclose(f);
	}
}
#endif

MVKVisibilityBuffer::~MVKVisibilityBuffer() {
	if (_buffer) {
		[_buffer release];
		for (auto& groups : _fences)
			for (auto& fence : groups)
				[fence release];
	}
}

uint32_t MVKVisibilityBuffer::advanceOffset() {
	_currentOffset += kMVKQuerySlotSizeInBytes;
	if (_currentOffset >= _halfSize * 2) {
		_currentOffset = 0;
		for (int lohi = 0; lohi < 2; lohi++) {
			// Rotate fences so that the new prevRead is the previous read
			id<MTLFence> read = _fences[0][lohi];
			for (int i = 0; i < 2; i++)
				_fences[i][lohi] = _fences[i + 1][lohi];
			_fences[2][lohi] = read;
		}
		return 0;
	}
	return _currentOffset;
}

#pragma mark -
#pragma mark MVKDevice

// the emulated-atomic64 lock table's size, shared by the allocation in
// MVKDevice::init and the converter option set in MVKPipeline, so the emitted hash can never
// address more cells than exist. See MVKDevice.h for the full rationale and the getenv rule.
// Parsed once. An unparsable or out-of-range value falls back to the shipped default rather
// than half-applying, because a driver/shader mismatch here is silent memory corruption.
uint32_t mvkAtomic64LockCellsLog2() {
	static const uint32_t cellsLog2 = [] {
		constexpr uint32_t kDefault = 12;	// 4096 cells, 16 KB — the shipped size
		const char* s = getenv("MVK_ATOMIC64_LOCK_CELLS_LOG2");
		if ( !s || !*s ) { return kDefault; }
		char* end = nullptr;
		unsigned long v = strtoul(s, &end, 0);
		if (end == s || *end || v < 8 || v > 22) { return kDefault; }
		return (uint32_t)v;
	}();
	return cellsLog2;
}

// the emulated-atomic64 measurement mode (MVKDevice.h). Parsed once, and only an
// exact "1" arms it — anything else, including "true"/"yes"/"0"/junk, leaves the lock in place.
// A racy-by-construction lowering is not something to enable on a typo.
bool mvkAtomic64LockFreeUnsafe() {
	const bool lockFree = [] {
		const char* s = getenv("MVK_ATOMIC64_LOCK_FREE_UNSAFE");
		return s && s[0] == '1' && s[1] == '\0';
	}();
	return lockFree;
}

bool mvkRobustBufferAccessForced() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool forced = mvkTestKnobOn(getenv("MVK_ROBUST_TEST_FORCE_CLAMP"));
	return forced;
#else
	return false;
#endif
}

bool mvkRobustBufferAccessTestNoClamp() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noClamp = mvkTestKnobOn(getenv("MVK_ROBUST_TEST_NO_CLAMP"));
	return noClamp;
#else
	return false;
#endif
}

bool mvkRobustBufferAccessTestIgnorePipelineInfo() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool ignoreInfo = mvkTestKnobOn(getenv("MVK_ROBUST_TEST_IGNORE_PIPELINE_INFO"));	// not `ignore`: std::ignore, -Wshadow
	return ignoreInfo;
#else
	return false;
#endif
}

bool mvkDescMetaTestNoElementOffset() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noOffset = mvkTestKnobOn(getenv("MVK_DESCMETA_TEST_NO_ELEMENT_OFFSET"));
	return noOffset;
#else
	return false;
#endif
}

bool mvkRobustBufferAccessTestUnboundedSizes() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool unbounded = mvkTestKnobOn(getenv("MVK_ROBUST_TEST_UNBOUNDED_SIZES"));
	return unbounded;
#else
	return false;
#endif
}

bool mvkDescMetaTestAuxIndexProxy() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool proxy = mvkTestKnobOn(getenv("MVK_DESCMETA_TEST_AUXINDEX_PROXY"));
	return proxy;
#else
	return false;
#endif
}

bool mvkDescMetaTestAuxIndexOverflow() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool overflow = mvkTestKnobOn(getenv("MVK_DESCMETA_TEST_AUXINDEX_OVERFLOW"));
	return overflow;
#else
	return false;
#endif
}

bool mvkSparseTestDisablePlacement() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SPARSE_TEST_DISABLE_PLACEMENT"));
#else
	return false;
#endif
}

bool mvkSparseTestNoResourceStateBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool skip = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_NO_RS_BARRIER"));
	return skip;
#else
	return false;
#endif
}

bool mvkSparseTestNoSyncBridge() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noBridge = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_NO_SYNC_BRIDGE"));
	return noBridge;
#else
	return false;
#endif
}

bool mvkSparseTestNoAliasCoherency() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noCoherency = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_NO_ALIAS_COHERENCY"));
	return noCoherency;
#else
	return false;
#endif
}

bool mvkOs27TestForceMinLod() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool force = mvkTestKnobOn(getenv("MVK_OS27_TEST_FORCE_MIN_LOD"));
	return force;
#else
	return false;
#endif
}

bool mvkOs27TestNoMSL41() {
#if MVK_ENABLE_TEST_KNOBS
	const bool disable = mvkTestKnobOn(getenv("MVK_OS27_TEST_NO_MSL41"));
	return disable;
#else
	return false;
#endif
}

bool mvkOs27TestNoLocalReadFix() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool disable = mvkTestKnobOn(getenv("MVK_OS27_TEST_NO_LOCAL_READ_FIX"));
	return disable;
#else
	return false;
#endif
}

bool mvkBarycentricTestForceAdvertise() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool force = mvkTestKnobOn(getenv("MVK_BARYCENTRIC_TEST_FORCE_ADVERTISE"));
	return force;
#else
	return false;
#endif
}

bool mvkBarycentricTestForceUnsupported() {
#if MVK_ENABLE_TEST_KNOBS
	const bool disable = mvkTestKnobOn(getenv("MVK_BARYCENTRIC_TEST_FORCE_UNSUPPORTED"));
	return disable;
#else
	return false;
#endif
}

bool mvkSparseTestNoBatchCoalesce() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SPARSE_TEST_NO_BATCH_COALESCE"));
#else
	return false;
#endif
}

bool mvkSparseTestForceWaitBlocked() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool force = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_FORCE_WAIT_BLOCKED"));
	return force;
#else
	return false;
#endif
}

bool mvkSamplerTestCoupleReductionAndBias() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SAMPLER_TEST_COUPLE_REDUCTION_AND_BIAS"));
#else
	return false;
#endif
}

bool mvkSamplerTestNoRevisionCache() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SAMPLER_TEST_NO_REVISION_CACHE"));
#else
	return false;
#endif
}

bool mvkSamplerTestObsGather() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_SAMPLER_TEST_OBS_GATHER"));
#else
	return false;
#endif
}

#if MVK_ENABLE_TEST_KNOBS
static bool mvkBarrierTestGlobalFences() {
	return mvkTestKnobOn(getenv("MVK_BARRIER_TEST_GLOBAL_FENCES"));
}

static bool mvkBarrierTestSyncFences() {
	return mvkTestKnobOn(getenv("MVK_BARRIER_TEST_SYNC_FENCES"));
}
#endif

static bool mvkOccupancyTestDisableSingleQueueUntracked() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_DISABLE_SINGLE_QUEUE_UNTRACKED"));
#else
	return false;
#endif
}

#if MVK_ENABLE_TEST_KNOBS
static bool mvkResidencyTestForceBDAUseResource() {
	return mvkTestKnobOn(getenv("MVK_RESIDENCY_TEST_FORCE_BDA_USERESOURCE"));
}

static bool mvkResidencyTestNoDeferredRelease() {
	return mvkTestKnobOn(getenv("MVK_RESIDENCY_TEST_NO_DEFERRED_RELEASE"));
}
#endif

bool MVKDevice::mvkSyncTestSkipDeviceAsyncDrain() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SYNC_TEST_SKIP_DEVICE_ASYNC_DRAIN")); }();
	return on;
#else
	return false;
#endif
}

bool MVKDevice::mvkSyncTestLatchAsyncDrain() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SYNC_TEST_LATCH_ASYNC_DRAIN")); }();
	return on;
#else
	return false;
#endif
}

void mvkLogOccupancyObs(const char* fmt, ...) {
	const char* path = getenv("MVK_OCCUPANCY_OBS_FILE");
	if (!path || !*path) { return; }
	char line[1024];
	va_list args;
	va_start(args, fmt);
	int len = vsnprintf(line, sizeof(line), fmt, args);
	va_end(args);
	if (len <= 0) { return; }
	size_t n = ((size_t)len < sizeof(line)) ? (size_t)len : (sizeof(line) - 1);
	int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
	if (fd < 0) { return; }
	ssize_t wrote = ::write(fd, line, n);
	(void)wrote;
	::close(fd);
}

// Test-only device-teardown idle counter verification knob.
static bool mvkDescBufTestIdleCounters() {
#if MVK_ENABLE_TEST_KNOBS
	return mvkTestKnobOn(getenv("MVK_DESCBUF_TEST_IDLE_COUNTERS"));
#else
	return false;
#endif
}

// Returns core device commands and enabled extension device commands.
PFN_vkVoidFunction MVKDevice::getProcAddr(const char* pName) {
	MVKInstance* pMVKInst = _physicalDevice->_mvkInstance;
	MVKEntryPoint* pMVKPA = pMVKInst->getEntryPoint(pName);
	uint32_t apiVersion = pMVKInst->_appInfo.apiVersion;

	bool isSupported = (pMVKPA &&																			// Command exists and...
						pMVKPA->isDevice &&																	// ...is a device command and...
						pMVKPA->isEnabled(apiVersion, _enabledExtensions, &pMVKInst->_enabledExtensions));	// ...is a core or enabled extension command.

	return isSupported ? pMVKPA->functionPointer : nullptr;
}

MVKQueue* MVKDevice::getQueue(uint32_t queueFamilyIndex, uint32_t queueIndex) {
	return _queuesByQueueFamilyIndex[queueFamilyIndex][queueIndex];
}

MVKQueue* MVKDevice::getQueueIfPresent(uint32_t queueFamilyIndex, uint32_t queueIndex) {
	if (queueFamilyIndex >= _queuesByQueueFamilyIndex.size()) { return nullptr; }
	auto& queues = _queuesByQueueFamilyIndex[queueFamilyIndex];
	return (queueIndex < queues.size()) ? queues[queueIndex] : nullptr;
}

uint32_t MVKDevice::getTotalQueueCount() const {
	uint32_t cnt = 0;
	for (const auto& queues : _queuesByQueueFamilyIndex) { cnt += (uint32_t)queues.size(); }
	return cnt;
}

MVKQueue* MVKDevice::getQueue(const VkDeviceQueueInfo2* queueInfo) {
	return _queuesByQueueFamilyIndex[queueInfo->queueFamilyIndex][queueInfo->queueIndex];
}

MVKQueue* MVKDevice::getAnyQueue() {
	for (auto& queues : _queuesByQueueFamilyIndex) {
		for (MVKQueue* q : queues) {
			if (q) { return q; };
		}
	}
	return nullptr;
}

VkResult MVKDevice::waitIdle() {
	VkResult rslt = VK_SUCCESS;
	for (auto& queues : _queuesByQueueFamilyIndex) {
		for (MVKQueue* q : queues) {
			auto qRslt = q->waitIdle(kMVKCommandUseDeviceWaitIdle);
			if(rslt == VK_SUCCESS) { rslt = qRslt; }
		}
	}
	if (rslt == VK_SUCCESS) { waitAsyncCompletionsIdle(); }
	return (rslt == VK_SUCCESS) ? getConfigurationResult() : rslt;
}

// Test knob (getenv-once; registered in tests).
//   MVK_SYNC_TEST_NO_MARKLOST_RELEASE_ALL=1  restore single release() in markLost() to reproduce stranded waiters.
static bool mvkSyncTestNoMarkLostReleaseAll() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_SYNC_TEST_NO_MARKLOST_RELEASE_ALL")); }();
	return on;
#else
	return false;
#endif
}

VkResult MVKDevice::markLost(bool alsoMarkPhysicalDevice) {
	MVKSmallVector<std::pair<MVKTimelineSemaphore*, uint64_t>> awaitingTL;
	{
		lock_guard<mutex> lock(_sem4Lock);

		setConfigurationResult(VK_ERROR_DEVICE_LOST);
		if (alsoMarkPhysicalDevice) { _physicalDevice->setConfigurationResult(VK_ERROR_DEVICE_LOST); }

		for (auto* sem4 : _awaitingSemaphores) {
			if (mvkSyncTestNoMarkLostReleaseAll()) {
				sem4->release();
			} else {
				sem4->releaseAll();
			}
		}
		_awaitingSemaphores.clear();
		awaitingTL.swap(_awaitingTimelineSem4s);
		for (auto& sem4AndValue : awaitingTL) {
			if (sem4AndValue.first) { sem4AndValue.first->retain(); }
		}
	}
	for (auto& sem4AndValue : awaitingTL) {
		if (sem4AndValue.first) {
			VkSemaphoreSignalInfo signalInfo = {};
			signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
			signalInfo.semaphore = (VkSemaphore)sem4AndValue.first;
			signalInfo.value = sem4AndValue.second;
			sem4AndValue.first->signal(&signalInfo);
			sem4AndValue.first->release();
		}
	}

	notifySparseFinishWaiters();
	return getConfigurationResult();
}

static inline uint32_t mvkSubClampU32(uint32_t cap, uint64_t used) {
	return (used >= cap) ? 0u : static_cast<uint32_t>(cap - used);
}

void MVKDevice::getDescriptorSetLayoutSupport(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
											  VkDescriptorSetLayoutSupport* pSupport) {
	// According to the Vulkan spec:
	//   "If the descriptor set layout satisfies the VkPhysicalDeviceMaintenance3Properties::maxPerSetDescriptors
	//   limit, this command is guaranteed to return VK_TRUE in VkDescriptorSetLayout::supported...
	//   "This command does not consider other limits such as maxPerStageDescriptor*..."
	const VkDescriptorSetLayoutBindingFlagsCreateInfo* pBindingFlags = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
			pBindingFlags = (const VkDescriptorSetLayoutBindingFlagsCreateInfo*)next;
			break;
		}
	}
	const uint32_t flagCnt = (pBindingFlags && pBindingFlags->pBindingFlags)
		? std::min(pBindingFlags->bindingCount, pCreateInfo->bindingCount)
		: 0u;

	int32_t varBindingIdx = -1;
	uint64_t descriptorCount = 0;
	for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
		const auto& b = pCreateInfo->pBindings[i];
		const bool isVar = (i < flagCnt) &&
			mvkIsAnyFlagEnabled(pBindingFlags->pBindingFlags[i], VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT);
		if (isVar && varBindingIdx < 0) {
			varBindingIdx = static_cast<int32_t>(i);
		}
		uint64_t bCount = (b.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
			? ((isVar || b.descriptorCount > 0) ? 1u : 0u)
			: ((isVar && b.descriptorCount == 0) ? 1u : static_cast<uint64_t>(b.descriptorCount));
		descriptorCount += bCount;
	}
	const MVKDescriptorCapacity cap = _physicalDevice->getDescriptorCapacity();
	const bool isPush = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
	const uint32_t maxLayoutDescriptors = isPush ? cap.bindingTable.resources : cap.perSetDescriptors;
	pSupport->supported = (descriptorCount <= maxLayoutDescriptors);

	// Check whether the layout has a variable-count descriptor, and if so, whether we can support it.
	VkDescriptorSetVariableDescriptorCountLayoutSupport* pVarDescSetCountSupport = nullptr;
	for (auto* next = (VkBaseOutStructure*)pSupport->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
			pVarDescSetCountSupport = (VkDescriptorSetVariableDescriptorCountLayoutSupport*)next;
			break;
		}
	}
	if (varBindingIdx >= 0) {
		VkDescriptorSetVariableDescriptorCountLayoutSupport localVarSupport = {
			VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
			nullptr,
			0
		};
		getDescriptorVariableDescriptorCountLayoutSupport(
			pCreateInfo,
			pSupport,
			pVarDescSetCountSupport ? pVarDescSetCountSupport : &localVarSupport);
	} else if (pVarDescSetCountSupport) {
		pVarDescSetCountSupport->maxVariableDescriptorCount = 0;
	}
}

// Check whether the layout has a variable-count descriptor, and if so, whether we can support it.
void MVKDevice::getDescriptorVariableDescriptorCountLayoutSupport(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
																  VkDescriptorSetLayoutSupport* pSupport,
																  VkDescriptorSetVariableDescriptorCountLayoutSupport* pVarDescSetCountSupport) {
	// Assume we don't need this, then set appropriately if we do.
	pVarDescSetCountSupport->maxVariableDescriptorCount = 0;

	// Look for a variable length descriptor and remember its index.
	const VkDescriptorSetLayoutBindingFlagsCreateInfo* pBindingFlags = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
			pBindingFlags = (const VkDescriptorSetLayoutBindingFlagsCreateInfo*)next;
			break;
		}
	}
	const uint32_t flagCnt = (pBindingFlags && pBindingFlags->pBindingFlags)
		? std::min(pBindingFlags->bindingCount, pCreateInfo->bindingCount)
		: 0u;
	int32_t varBindingIdx = -1;
	for (uint32_t bindIdx = 0; bindIdx < flagCnt; bindIdx++) {
		if (mvkIsAnyFlagEnabled(pBindingFlags->pBindingFlags[bindIdx], VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
			varBindingIdx = static_cast<int32_t>(bindIdx);
			break;
		}
	}

	// If no variable length descriptor is found, we can skip the rest.
	if (varBindingIdx < 0) { return; }

	// Device does not support variable descriptor counts but it has been requested.
	if ( !_enabledDescriptorIndexingFeatures.descriptorBindingVariableDescriptorCount ) {
		pSupport->supported = VK_FALSE;
		return;
	}

	const MVKDescriptorCapacity cap = _physicalDevice->getDescriptorCapacity();
	const bool isPush = mvkIsAnyFlagEnabled(pCreateInfo->flags, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
	const bool useArgBufPlain = _physicalDevice->supportsDescriptorBuffer() && !isPush;
	const MVKDescriptorCapacity::Counts& plainStage = useArgBufPlain ? cap.argumentBuffer : cap.bindingTable;
	const uint32_t maxLayoutDescriptors = isPush ? cap.bindingTable.resources : cap.perSetDescriptors;
	auto& mtlFeats = _physicalDevice->_metalFeatures;

	uint64_t otherDescCnt = 0;
	uint64_t mtlBuffCnt = 0;
	uint64_t mtlDynBuffCnt = 0;
	uint64_t mtlTexCnt = 0;
	uint64_t mtlInputAttCnt = 0;
	uint64_t mtlSampCnt = 0;
	uint64_t requestedCount = 0;
	uint32_t maxVarDescCount = 0;

	// Determine the number of descriptors available for use by the variable descriptor by
	// accumulating the number of resources accumulated by other descriptors and subtracting
	// that from the device's per-stage max counts. This is not perfect because it does not
	// take into consideration other descriptor sets in the pipeline layout, but we can't
	// anticipate that here. The variable descriptor must have the highest binding number,
	// but it may not be the last descriptor in the array. The handling here accommodates that.
	for (uint32_t bindIdx = 0; bindIdx < pCreateInfo->bindingCount; bindIdx++) {
		const auto* pBind = &pCreateInfo->pBindings[bindIdx];
		if (static_cast<int32_t>(bindIdx) == varBindingIdx) {
			if (pBind->descriptorCount == 0) {
				requestedCount = (pBind->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) ? 4u : 1u;
			} else {
				requestedCount = pBind->descriptorCount;
			}
		} else {
			const uint64_t bCount = pBind->descriptorCount;
			otherDescCnt += (pBind->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
				? (bCount > 0 ? 1u : 0u)
				: bCount;
			switch (pBind->descriptorType) {
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
				case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
					mtlBuffCnt += bCount;
					break;
				case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
				case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
					mtlBuffCnt += bCount;
					mtlDynBuffCnt += bCount;
					break;
				case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
					break;
				case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
				case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
					mtlTexCnt += bCount;
					break;
				case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
					mtlTexCnt += bCount;
					mtlInputAttCnt += bCount;
					break;
				case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
				case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
					mtlTexCnt += bCount;
					if (!mtlFeats.nativeTextureAtomics) {
						mtlBuffCnt += bCount;
					}
					break;
				case VK_DESCRIPTOR_TYPE_SAMPLER:
					mtlSampCnt += bCount;
					break;
				case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
					mtlTexCnt += bCount;
					mtlSampCnt += bCount;
					break;
				default:
					break;
			}
		}
	}

	const VkDescriptorType varType = pCreateInfo->pBindings[varBindingIdx].descriptorType;
	switch (varType) {
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			maxVarDescCount = mvkSubClampU32(plainStage.uniformBuffers, mtlBuffCnt);
			break;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
			maxVarDescCount = mvkSubClampU32(cap.bindingTable.uniformBuffers, useArgBufPlain ? mtlDynBuffCnt : mtlBuffCnt);
			break;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
		case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
			maxVarDescCount = mvkSubClampU32(plainStage.storageBuffers, mtlBuffCnt);
			break;
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
			maxVarDescCount = mvkSubClampU32(cap.bindingTable.storageBuffers, useArgBufPlain ? mtlDynBuffCnt : mtlBuffCnt);
			break;
		case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
			maxVarDescCount = (uint32_t)min<VkDeviceSize>(mtlFeats.maxMTLBufferSize, numeric_limits<uint32_t>::max());
			break;
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
			maxVarDescCount = mvkSubClampU32(plainStage.sampledImages, mtlTexCnt);
			break;
		case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
			maxVarDescCount = mvkSubClampU32(cap.bindingTable.sampledImages, useArgBufPlain ? mtlInputAttCnt : mtlTexCnt);
			break;
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
			maxVarDescCount = mvkSubClampU32(plainStage.storageImages, mtlTexCnt);
			if (!mtlFeats.nativeTextureAtomics) {
				maxVarDescCount = min(maxVarDescCount, mvkSubClampU32(plainStage.storageBuffers, mtlBuffCnt));
			}
			break;
		case VK_DESCRIPTOR_TYPE_SAMPLER:
			maxVarDescCount = mvkSubClampU32(plainStage.samplers, mtlSampCnt);
			break;
		case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			maxVarDescCount = min(mvkSubClampU32(plainStage.sampledImages, mtlTexCnt),
								  mvkSubClampU32(plainStage.samplers, mtlSampCnt));
			break;
		default:
			break;
	}

	if (varType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
		maxVarDescCount = min(maxVarDescCount, mvkSubClampU32(maxLayoutDescriptors, otherDescCnt));
	}

	if (!pSupport->supported || requestedCount > maxVarDescCount) {
		pSupport->supported = VK_FALSE;
		pVarDescSetCountSupport->maxVariableDescriptorCount = 0;
	} else {
		pSupport->supported = VK_TRUE;
		pVarDescSetCountSupport->maxVariableDescriptorCount = maxVarDescCount;
	}
}

VkResult MVKDevice::getDeviceGroupPresentCapabilities(VkDeviceGroupPresentCapabilitiesKHR* pDeviceGroupPresentCapabilities) {
	mvkClear(pDeviceGroupPresentCapabilities->presentMask, VK_MAX_DEVICE_GROUP_SIZE);
	pDeviceGroupPresentCapabilities->presentMask[0] = 0x1;

	pDeviceGroupPresentCapabilities->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;

	return VK_SUCCESS;
}

VkResult MVKDevice::getDeviceGroupSurfacePresentModes(MVKSurface* surface, VkDeviceGroupPresentModeFlagsKHR* pModes) {
	*pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
	return VK_SUCCESS;
}

void MVKDevice::getPeerMemoryFeatures(uint32_t heapIndex, uint32_t localDevice, uint32_t remoteDevice, VkPeerMemoryFeatureFlags* pPeerMemoryFeatures) {
	*pPeerMemoryFeatures = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT;
}

VkResult MVKDevice::getMemoryHostPointerProperties(VkExternalMemoryHandleTypeFlagBits handleType,
												   const void* pHostPointer,
												   VkMemoryHostPointerPropertiesEXT* pMemHostPtrProps) {
	if (pMemHostPtrProps) {
		switch (handleType) {
			case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
			case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT:
				pMemHostPtrProps->memoryTypeBits = _physicalDevice->getHostVisibleMemoryTypes();
				break;
			default:
				pMemHostPtrProps->memoryTypeBits = 0;
				break;
		}
	}
	return VK_SUCCESS;
}

void MVKDevice::getCalibratedTimestamps(uint32_t timestampCount,
										const VkCalibratedTimestampInfoEXT* pTimestampInfos,
										uint64_t* pTimestamps,
										uint64_t* pMaxDeviation) {
	MTLTimestamp cpuStamp, gpuStamp;
	uint64_t cpuStart, cpuEnd;

	cpuStart = mvkGetContinuousNanoseconds();
	[_physicalDevice->_mtlDevice sampleTimestamps: &cpuStamp gpuTimestamp: &gpuStamp];
	// Sample again to calculate the maximum deviation. Note that the
	// -[MTLDevice sampleTimestamps:gpuTimestamp:] method guarantees that CPU
	// timestamps are in nanoseconds. We don't want to call the method again,
	// because that could result in an expensive syscall to query the GPU time-
	// stamp.
	cpuEnd = mvkGetContinuousNanoseconds();
	for (uint32_t tsIdx = 0; tsIdx < timestampCount; ++tsIdx) {
		switch (pTimestampInfos[tsIdx].timeDomain) {
			case VK_TIME_DOMAIN_DEVICE_EXT:
				pTimestamps[tsIdx] = gpuStamp;
				break;
			// XXX Should be VK_TIME_DOMAIN_CLOCK_UPTIME_RAW_EXT
			case VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_EXT:
				pTimestamps[tsIdx] = cpuStart;
				break;
			default:
				continue;
		}
	}
	*pMaxDeviation = cpuEnd - cpuStart;
}

VkExtent2D MVKDevice::getDynamicRenderAreaGranularity() {
    if (_physicalDevice->_metalFeatures.tileBasedDeferredRendering) {
        // This is the tile area.
        // FIXME: We really ought to use MTLRenderCommandEncoder.tile{Width,Height}, but that requires
        // creating a command buffer.
        return { 32, 32 };
    }
    return { 1, 1 };
}

/**
 * MVK_ADDRMAP_TEST_OBS_SIZE=1 emits one `ADRMAP track=<0|1> size=<n>` line on stderr per
 * buffer-device-address registry mutation that gets past the zero-base early return, where <n> is
 * the map's entry count AFTER the mutation.
 *
 * An INSTRUMENT, not a diagnostic (see ray-tracing validation): it carries no fault-injection check of its own, and the gate
 * that reads it goes red under MVK_BUFFER_TEST_NO_UNTRACK. The diagnostic exposes a count
 * and there was none — the registry-size invariant ("every tracked address is untracked again") is
 * the deterministic half of ray-tracing validation, and it is unobservable from Vulkan without this.
 *
 * stderr rather than the MVK log, per the barrier stats/RSTAT idiom, so it survives MVK_CONFIG_LOG_LEVEL=1.
 */
static bool mvkAddrMapTestObsSize() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_ADDRMAP_TEST_OBS_SIZE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

void MVKDevice::trackBufferAddress(MVKBuffer* mvkBuff, bool track) {
	if (!mvkBuff || !_gpuBufferAddressMap) { return; }

	if (!track) {
		// Read ONLY the cached atomic GPU address during untrack — NEVER call
		// getMTLBufferGPUAddress(), getMTLBuffer(), or exportMTLBuffer() here, because a
		// concurrent ~MVKDeviceMemory() may have already zeroed _gpuAddress and detached
		// _deviceMemory.
		const uint64_t baseAddr = mvkBuff->peekCachedGPUAddress();
		if (baseAddr == 0) { return; }
		MVKAddressMap::Entry entry;
		entry.baseAddress = baseAddr;
		entry.size = mvkBuff->getByteCount();
		entry.value = mvkBuff;
		_gpuBufferAddressMap->removeEntry(entry);
		if (mvkAddrMapTestObsSize()) {
			fprintf(stderr, "ADRMAP track=0 size=%zu\n", _gpuBufferAddressMap->size());
			fflush(stderr);
		}
		return;
	}

	const uint64_t baseAddr = mvkBuff->getMTLBufferGPUAddress();
	if (baseAddr == 0) { return; }

	MVKAddressMap::Entry entry;
	entry.baseAddress = baseAddr;
	entry.size = mvkBuff->getByteCount();
	entry.value = mvkBuff;

	MVKDeviceMemory* mvkMem = mvkBuff->getDeviceMemory();
	id<MTLHeap> mtlHeap = mvkMem ? mvkMem->getMTLHeap() : nil;

	if (hasEnabledDescriptorBuffers()) {
		// Gate whole-heap exportMTLBuffer() strictly on descriptor-buffer
		// devices so non-DB apps (non-descriptor-buffer workloads) never allocate whole slabs.
		id<MTLBuffer> mtlBuf = mvkBuff->getMTLBuffer();
		id<MTLBuffer> backingBuf = nil;
		uint64_t backingOffset = 0;
		uint64_t backingLength = 0;
		const bool isPlacementSparse = mvkBuff->usePlacementSparse();

		if (mtlHeap && !mvkBuff->requiresTrackedMetalResource() && !isPlacementSparse) {
			id<MTLBuffer> wholeBuf = mvkMem->exportMTLBuffer();
			const uint64_t memOffset = mvkBuff->getDeviceMemoryOffset();
			const uint64_t bufSize = mvkBuff->getByteCount();
			if (wholeBuf && mtlBuf &&
			    ([wholeBuf gpuAddress] + memOffset == [mtlBuf gpuAddress]) &&
			    bufSize <= wholeBuf.length && memOffset <= wholeBuf.length - bufSize) {
				backingBuf = wholeBuf;
				backingOffset = memOffset;
				backingLength = wholeBuf.length;
			}
		}
		if (!backingBuf && mtlBuf) {
			backingBuf = mtlBuf;
			backingOffset = mvkBuff->getMTLBufferOffset();
			backingLength = mtlBuf.length;
		}

		entry.mtlBuffer = (__bridge const void*)backingBuf;
		entry.mtlHeap = (__bridge const void*)mtlHeap;
		entry.mtlBufOffset = backingOffset;
		entry.mtlBufLength = backingLength;
		entry.isPlacementSparse = isPlacementSparse;
	} else {
		// Non-DB device — record only zero-Metal-call C++ pointers so
		// ~MVKDeviceMemory() can purge stale address-map entries on concurrent free with zero
		// whole-slab allocations and zero objc_msgSend.
		entry.mtlHeap = (__bridge const void*)mtlHeap;
		if (!mtlHeap && mvkMem) {
			entry.mtlBuffer = (__bridge const void*)mvkMem->getMTLBuffer();
		}
	}

	_gpuBufferAddressMap->addEntry(entry);

	if (mvkAddrMapTestObsSize()) {
		fprintf(stderr, "ADRMAP track=1 size=%zu\n", _gpuBufferAddressMap->size());
		fflush(stderr);
	}
}

void MVKDevice::untrackAddressMapBackingBuffer(id<MTLBuffer> mtlBuff) {
	if (!mtlBuff || !_gpuBufferAddressMap) { return; }
	_gpuBufferAddressMap->removeEntriesByBackingBuffer((__bridge const void*)mtlBuff);
}

void MVKDevice::untrackAndPurgeAddressMapBackingHeap(id<MTLHeap> mtlHeap) {
	if (!mtlHeap || !_gpuBufferAddressMap) { return; }
	MVKSmallVector<id<MTLBuffer>, 4> retainedBackingBufs;
	_gpuBufferAddressMap->removeEntriesByBackingHeap((__bridge const void*)mtlHeap, [&](const MVKAddressMap::Entry& e) {
		// Retain non-null fallback e.mtlBuffer INSIDE MVKAddressMap::_lock to prevent
		// pointer-recycling ABA before purgeDescriptorBufferTexelViews() runs outside _lock.
		if (e.mtlBuffer) {
			id<MTLBuffer> b = (__bridge id<MTLBuffer>)e.mtlBuffer;
			if (!mvkContains(retainedBackingBufs, b)) {
				retainedBackingBufs.push_back([b retain]);
			}
		}
	});
	for (id<MTLBuffer> b : retainedBackingBufs) {
		purgeDescriptorBufferTexelViews(b);
		[b release];
	}
}

uint64_t MVKDevice::resolveDescriptorBufferRemainingSize(uint64_t address) const {
	return (address && _gpuBufferAddressMap) ? _gpuBufferAddressMap->resolveMaxRemainingBytes(address) : 0u;
}

MVKBuffer* MVKDevice::getBufferAtAddress(uint64_t address)
{
    void* value = nullptr;
    _gpuBufferAddressMap->getValue(address, value);
    return (MVKBuffer*)value;
}

MVKResolvedBufferRegion MVKDevice::resolveBufferDeviceAddress(uint64_t address) {
	MVKResolvedBufferRegion region;
	if ( !address ) { return region; }
	MVKBuffer* mvkBuff = getBufferAtAddress(address);
	if ( !mvkBuff ) {
		reportError(VK_ERROR_UNKNOWN, "Could not resolve buffer device address 0x%llx to a VkBuffer.", address);
		return region;
	}
	region.buffer = mvkBuff;
	region.mtlBuffer = mvkBuff->getMTLBuffer();
	uint64_t intraOffset = address - mvkBuff->getMTLBufferGPUAddress();	// getBufferAtAddress() found the buffer containing `address`
	region.offset = intraOffset + mvkBuff->getMTLBufferOffset();
	region.length = (intraOffset < mvkBuff->getByteCount()) ? (mvkBuff->getByteCount() - intraOffset) : 0;	//
	return region;
}

// Answers whether a serialized acceleration structure can be deserialized on THIS device, by
// comparing the two UUIDs the spec puts at the head of the serialized image against ours.
//
// ⚠ This used to ignore pVersionInfo entirely and answer COMPATIBLE whenever the feature was
// enabled — so a structure serialized by ANY driver on ANY device was declared replayable here
// . That was inert only while deserialization refused outright, and it is precisely the
// deserialize support that removes the inertness: an application doing the conformant thing —
// query, then deserialize if the answer is yes — would be told yes for foreign bytes and hand
// the driver an image it cannot interpret.
//
// pVersionData is 2 * VK_UUID_SIZE bytes, driver UUID first, then the acceleration-structure
// compatibility UUID (VkPhysicalDeviceIDProperties::driverUUID and
// VkPhysicalDeviceProperties::pipelineCacheUUID). Both are DERIVED HERE FROM THEIR ONE SOURCE
// rather than re-computed: populateDeviceIDProperties() is the SSOT for the driver UUID and
// _properties.pipelineCacheUUID is written once at physical-device init, so this cannot drift
// away from what vkGetPhysicalDeviceProperties2() reports to the application that wrote the
// header. A second hand-rolled derivation of either UUID would be a drift hazard, not a saving.
VkAccelerationStructureCompatibilityKHR MVKDevice::getAccelerationStructureCompatibility(const VkAccelerationStructureVersionInfoKHR* pVersionInfo) {
    if ( !_enabledAccelerationStructureFeatures.accelerationStructure ) {
        return VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
    }

    // The spec requires pVersionInfo and its pVersionData to be valid pointers, so a null here
    // is invalid usage; refuse rather than read it, because the alternative is a crash inside
    // the driver on a query whose whole purpose is to let the application avoid one.
    if ( !pVersionInfo || !pVersionInfo->pVersionData ) {
        return VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
    }

    VkPhysicalDeviceVulkan11Properties vk11Props;
    vk11Props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    vk11Props.pNext = nullptr;
    _physicalDevice->populateDeviceIDProperties(&vk11Props);

    const uint8_t* pSrcDriverUUID = pVersionInfo->pVersionData;
    const uint8_t* pSrcCompatUUID = pVersionInfo->pVersionData + VK_UUID_SIZE;

    if (memcmp(pSrcDriverUUID, vk11Props.driverUUID, VK_UUID_SIZE) != 0) {
        return VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
    }
    if (memcmp(pSrcCompatUUID, _physicalDevice->_properties.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
        return VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
    }

    return VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
}

// The two UUIDs a serialized acceleration structure carries, in the spec's order: driver UUID
// then acceleration-structure compatibility UUID. pUUIDs is
// 2 * VK_UUID_SIZE bytes.
//
// ⚠ DERIVED FROM THE SAME ONE SOURCE EACH as getAccelerationStructureCompatibility() above, and
// that is the point of it being a method rather than two memcpys at the serialize site: what the
// serializer WRITES and what the compatibility query COMPARES must be the same bytes, or an
// application doing the conformant thing (query, then deserialize if yes) is told no about its
// own image. A second hand-rolled derivation of either UUID would be a drift hazard.
void MVKDevice::getSerializedAccelerationStructureUUIDs(uint8_t* pUUIDs) {
    VkPhysicalDeviceVulkan11Properties vk11Props;
    vk11Props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    vk11Props.pNext = nullptr;
    _physicalDevice->populateDeviceIDProperties(&vk11Props);

    memcpy(pUUIDs, vk11Props.driverUUID, VK_UUID_SIZE);
    memcpy(pUUIDs + VK_UUID_SIZE, _physicalDevice->_properties.pipelineCacheUUID, VK_UUID_SIZE);
}

#pragma mark Object lifecycle

uint32_t MVKDevice::getVulkanMemoryTypeIndex(MTLStorageMode mtlStorageMode) {
    VkMemoryPropertyFlags vkMemFlags;
    switch (mtlStorageMode) {
        case MTLStorageModePrivate:
            vkMemFlags = MVK_VK_MEMORY_TYPE_METAL_PRIVATE;
            break;
        case MTLStorageModeShared:
            vkMemFlags = MVK_VK_MEMORY_TYPE_METAL_SHARED;
            break;
#if MVK_MACOS
        case MTLStorageModeManaged:
            vkMemFlags = MVK_VK_MEMORY_TYPE_METAL_MANAGED;
            break;
#endif
        case MTLStorageModeMemoryless:
            vkMemFlags = MVK_VK_MEMORY_TYPE_METAL_MEMORYLESS;
            break;
        default:
            vkMemFlags = MVK_VK_MEMORY_TYPE_METAL_SHARED;
            break;
    }

	auto& memProps = _physicalDevice->_memoryProperties;
    for (uint32_t mtIdx = 0; mtIdx < memProps.memoryTypeCount; mtIdx++) {
        if (memProps.memoryTypes[mtIdx].propertyFlags == vkMemFlags) { return mtIdx; }
    }
    MVKAssert(false, "Could not find memory type corresponding to VkMemoryPropertyFlags %d", vkMemFlags);
    return 0;
}

MVKBuffer* MVKDevice::createBuffer(const VkBufferCreateInfo* pCreateInfo,
								   const VkAllocationCallbacks* pAllocator) {
    return addBuffer(new MVKBuffer(this, pCreateInfo));
}

void MVKDevice::destroyBuffer(MVKBuffer* mvkBuff,
							  const VkAllocationCallbacks* pAllocator) {
	if ( !mvkBuff ) { return; }
	removeBuffer(mvkBuff);
	mvkBuff->destroy();
}

MVKBufferView* MVKDevice::createBufferView(const VkBufferViewCreateInfo* pCreateInfo,
                                           const VkAllocationCallbacks* pAllocator) {
    return new MVKBufferView(this, pCreateInfo);
}

void MVKDevice::destroyBufferView(MVKBufferView* mvkBuffView,
                                  const VkAllocationCallbacks* pAllocator) {
	if (mvkBuffView) { mvkBuffView->destroy(); }
}

MVKImage* MVKDevice::createImage(const VkImageCreateInfo* pCreateInfo,
								 const VkAllocationCallbacks* pAllocator) {
	// If there's a VkImageSwapchainCreateInfoKHR, then we need to create a swapchain image.
	const VkImageSwapchainCreateInfoKHR* swapchainInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
		case VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR:
			swapchainInfo = (const VkImageSwapchainCreateInfoKHR*)next;
			break;
		default:
			break;
		}
	}
    MVKImage* mvkImg = (swapchainInfo)
        ? new MVKPeerSwapchainImage(this, pCreateInfo, (MVKSwapchain*)swapchainInfo->swapchain, uint32_t(-1))
        : new MVKImage(this, pCreateInfo);
	return addImage(mvkImg);
}

void MVKDevice::destroyImage(MVKImage* mvkImg,
							 const VkAllocationCallbacks* pAllocator) {
	if ( !mvkImg ) { return; }
	removeImage(mvkImg);
	mvkImg->destroy();
}

MVKImageView* MVKDevice::createImageView(const VkImageViewCreateInfo* pCreateInfo,
										 const VkAllocationCallbacks* pAllocator) {
	return new MVKImageView(this, pCreateInfo);
}

void MVKDevice::destroyImageView(MVKImageView* mvkImgView,
								 const VkAllocationCallbacks* pAllocator) {
	if (mvkImgView) { mvkImgView->destroy(); }
}

MVKSwapchain* MVKDevice::createSwapchain(const VkSwapchainCreateInfoKHR* pCreateInfo,
										 const VkAllocationCallbacks* pAllocator) {
	return new MVKSwapchain(this, pCreateInfo);
}

void MVKDevice::destroySwapchain(MVKSwapchain* mvkSwpChn,
								 const VkAllocationCallbacks* pAllocator) {
	if (mvkSwpChn) { mvkSwpChn->destroy(); }
}

MVKPresentableSwapchainImage* MVKDevice::createPresentableSwapchainImage(const VkImageCreateInfo* pCreateInfo,
																		 MVKSwapchain* swapchain,
																		 uint32_t swapchainIndex,
																		 const VkAllocationCallbacks* pAllocator) {
	auto* pImg = new MVKPresentableSwapchainImage(this, pCreateInfo, swapchain, swapchainIndex);
	addImage(pImg);
	return pImg;
}

void MVKDevice::destroyPresentableSwapchainImage(MVKPresentableSwapchainImage* mvkImg,
												 const VkAllocationCallbacks* pAllocator) {
	if ( !mvkImg ) { return; }
	removeImage(mvkImg);
	mvkImg->destroy();
}

MVKFence* MVKDevice::createFence(const VkFenceCreateInfo* pCreateInfo,
								 const VkAllocationCallbacks* pAllocator) {
	return new MVKFence(this, pCreateInfo);
}

void MVKDevice::destroyFence(MVKFence* mvkFence,
							 const VkAllocationCallbacks* pAllocator) {
	if (mvkFence) { mvkFence->destroy(); }
}

MVKSemaphore* MVKDevice::createSemaphore(const VkSemaphoreCreateInfo* pCreateInfo,
										 const VkAllocationCallbacks* pAllocator) {
	const VkSemaphoreTypeCreateInfo* pTypeCreateInfo = nullptr;
	const VkExportMetalObjectCreateInfoEXT* pExportInfo = nullptr;
	const VkImportMetalSharedEventInfoEXT* pImportInfo = nullptr;
	for (auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO:
				pTypeCreateInfo = (VkSemaphoreTypeCreateInfo*)next;
				break;
			case VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT:
				pExportInfo = (VkExportMetalObjectCreateInfoEXT*)next;
				break;
			case VK_STRUCTURE_TYPE_IMPORT_METAL_SHARED_EVENT_INFO_EXT:
				pImportInfo = (VkImportMetalSharedEventInfoEXT*)next;
				break;
			default:
				break;
		}
	}

	if (pTypeCreateInfo && pTypeCreateInfo->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
		return new MVKTimelineSemaphoreMTLEvent(this, pCreateInfo, pTypeCreateInfo, pExportInfo, pImportInfo);
	} else {
		switch (_physicalDevice->_vkSemaphoreStyle) {
			case MVKSemaphoreStyleUseMTLEvent:  return new MVKSemaphoreMTLEvent(this, pCreateInfo, pExportInfo, pImportInfo);
			case MVKSemaphoreStyleUseEmulation: return new MVKSemaphoreEmulated(this, pCreateInfo, pExportInfo, pImportInfo);
			case MVKSemaphoreStyleSingleQueue:  return new MVKSemaphoreSingleQueue(this, pCreateInfo, pExportInfo, pImportInfo);
		}
	}
}

void MVKDevice::destroySemaphore(MVKSemaphore* mvkSem4,
								 const VkAllocationCallbacks* pAllocator) {
	if (mvkSem4) { mvkSem4->destroy(); }
}

MVKDeferredOperation* MVKDevice::createDeferredOperation(const VkAllocationCallbacks* pAllocator) {
    return new MVKDeferredOperation(this);
}

void MVKDevice::destroyDeferredOperation(MVKDeferredOperation* mvkDeferredOperation,
                                         const VkAllocationCallbacks* pAllocator) {
    if(mvkDeferredOperation) { mvkDeferredOperation->destroy(); }
}

MVKEvent* MVKDevice::createEvent(const VkEventCreateInfo* pCreateInfo,
								 const VkAllocationCallbacks* pAllocator) {
	const VkExportMetalObjectCreateInfoEXT* pExportInfo = nullptr;
	const VkImportMetalSharedEventInfoEXT* pImportInfo = nullptr;
	for (auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT:
				pExportInfo = (VkExportMetalObjectCreateInfoEXT*)next;
				break;
			case VK_STRUCTURE_TYPE_IMPORT_METAL_SHARED_EVENT_INFO_EXT:
				pImportInfo = (VkImportMetalSharedEventInfoEXT*)next;
				break;
			default:
				break;
		}
	}

	return new MVKEventNative(this, pCreateInfo, pExportInfo, pImportInfo);
}

void MVKDevice::destroyEvent(MVKEvent* mvkEvent, const VkAllocationCallbacks* pAllocator) {
	if (mvkEvent) { mvkEvent->destroy(); }
}

MVKQueryPool* MVKDevice::createQueryPool(const VkQueryPoolCreateInfo* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator) {
	@autoreleasepool {
		switch (pCreateInfo->queryType) {
			case VK_QUERY_TYPE_OCCLUSION:
				return new MVKOcclusionQueryPool(this, pCreateInfo);
			case VK_QUERY_TYPE_TIMESTAMP:
				return new MVKTimestampQueryPool(this, pCreateInfo);
			case VK_QUERY_TYPE_PIPELINE_STATISTICS:
				return new MVKPipelineStatisticsQueryPool(this, pCreateInfo);
			case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
			case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
			// SERIALIZATION_SIZE joined these on : it is the same 64-bit result in the same
			// pool, written by a one-thread kernel rather than by Metal.
			// ⚠ SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR deliberately does NOT: it belongs to
			// VK_KHR_ray_tracing_maintenance1, which this driver disables, so it stays an
			// unsupported pool (nothing unadvertised is answered).
			case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
				return new MVKAccelerationStructureQueryPool(this, pCreateInfo);
			case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
				return new MVKTransformFeedbackQueryPool(this, pCreateInfo);
			default:
				return new MVKUnsupportedQueryPool(this, pCreateInfo);
		}
	}
}

void MVKDevice::destroyQueryPool(MVKQueryPool* mvkQP,
								 const VkAllocationCallbacks* pAllocator) {
	if (mvkQP) { mvkQP->destroy(); }
}

MVKShaderModule* MVKDevice::createShaderModule(const VkShaderModuleCreateInfo* pCreateInfo,
											   const VkAllocationCallbacks* pAllocator) {
	return new MVKShaderModule(this, pCreateInfo);
}

void MVKDevice::destroyShaderModule(MVKShaderModule* mvkShdrMod,
									const VkAllocationCallbacks* pAllocator) {
	if (mvkShdrMod) { mvkShdrMod->destroy(); }
}

MVKPipelineCache* MVKDevice::createPipelineCache(const VkPipelineCacheCreateInfo* pCreateInfo,
												 const VkAllocationCallbacks* pAllocator) {
	return new MVKPipelineCache(this, pCreateInfo);
}

void MVKDevice::destroyPipelineCache(MVKPipelineCache* mvkPLC,
									 const VkAllocationCallbacks* pAllocator) {
	if (mvkPLC) {
		mvkPLC->detachLiveHandle();
		mvkPLC->destroy();
	}
}

MVKPipelineLayout* MVKDevice::createPipelineLayout(const VkPipelineLayoutCreateInfo* pCreateInfo,
                                                   const VkAllocationCallbacks* pAllocator) {
	return MVKPipelineLayout::Create(this, pCreateInfo);
}

void MVKDevice::destroyPipelineLayout(MVKPipelineLayout* mvkPLL,
									  const VkAllocationCallbacks* pAllocator) {
	if (mvkPLL) { mvkPLL->destroy(); }
}

MVKAccelerationStructure* MVKDevice::createAccelerationStructure(const VkAccelerationStructureCreateInfoKHR* pCreateInfo,
                                                                 const VkAllocationCallbacks*                pAllocator) {
    return new MVKAccelerationStructure(this, pCreateInfo);
}

void MVKDevice::destroyAccelerationStructure(MVKAccelerationStructure*     mvkAccStruct,
                                             const VkAllocationCallbacks*  pAllocator) {
    if (mvkAccStruct) { mvkAccStruct->destroy(); }
}

template<typename PipelineType, typename PipelineInfoType>
VkResult MVKDevice::createPipelines(VkPipelineCache pipelineCache,
                                    uint32_t count,
                                    const PipelineInfoType* pCreateInfos,
                                    const VkAllocationCallbacks* pAllocator,
                                    VkPipeline* pPipelines) {
	bool ignoreFurtherPipelines = false;
    VkResult rslt = VK_SUCCESS;
    MVKPipelineCache* mvkPLC = (MVKPipelineCache*)pipelineCache;

	@autoreleasepool {
		for (uint32_t plIdx = 0; plIdx < count; plIdx++) {

			// Ensure all slots are purposefully set.
			pPipelines[plIdx] = VK_NULL_HANDLE;
			if (ignoreFurtherPipelines) { continue; }

			const PipelineInfoType* pCreateInfo = &pCreateInfos[plIdx];
			const VkPipelineCreateFlags2 createFlags = MVKPipeline::getPipelineCreateFlags(pCreateInfo);

			// See if this pipeline has a parent. This can come either directly
			// via basePipelineHandle or indirectly via basePipelineIndex.
			MVKPipeline* parentPL = VK_NULL_HANDLE;
			if ( mvkAreAllFlagsEnabled(createFlags, VK_PIPELINE_CREATE_2_DERIVATIVE_BIT) ) {
				VkPipeline vkParentPL = pCreateInfo->basePipelineHandle;
				int32_t parentPLIdx = pCreateInfo->basePipelineIndex;
				if ( !vkParentPL && (parentPLIdx >= 0)) { vkParentPL = pPipelines[parentPLIdx]; }
				parentPL = vkParentPL ? (MVKPipeline*)vkParentPL : VK_NULL_HANDLE;
			}

			// Create the pipeline and if creation was successful, insert the new pipeline in the return array.
			MVKPipeline* mvkPL = new PipelineType(this, mvkPLC, parentPL, pCreateInfo);
			VkResult plRslt = mvkPL->getConfigurationResult();
			if (plRslt == VK_SUCCESS) {
				pPipelines[plIdx] = (VkPipeline)mvkPL;
			} else {
				// If creation was unsuccessful, destroy the broken pipeline, change the result
				// code of this function, and if the VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT
				// flag is set, don't build any further pipelines.
				mvkPL->destroy();
				if (rslt == VK_SUCCESS || (rslt > 0 && plRslt < 0)) { rslt = plRslt; }
				ignoreFurtherPipelines = (_enabledPipelineCreationCacheControlFeatures.pipelineCreationCacheControl &&
										  mvkIsAnyFlagEnabled(createFlags, VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT));
			}
		}
	}

    return rslt;
}

// Create concrete implementations of the two variations of the mvkCreatePipelines() function
// that we will be using. This is required since the template definition is located in this
// implementation file instead of in the header file. This is a realistic approach if the
// universe of possible template implementation variations is small and known in advance.
template VkResult MVKDevice::createPipelines<MVKGraphicsPipeline, VkGraphicsPipelineCreateInfo>(VkPipelineCache pipelineCache,
                                                                                                uint32_t count,
                                                                                                const VkGraphicsPipelineCreateInfo* pCreateInfos,
                                                                                                const VkAllocationCallbacks* pAllocator,
                                                                                                VkPipeline* pPipelines);

template VkResult MVKDevice::createPipelines<MVKComputePipeline, VkComputePipelineCreateInfo>(VkPipelineCache pipelineCache,
                                                                                              uint32_t count,
                                                                                              const VkComputePipelineCreateInfo* pCreateInfos,
                                                                                              const VkAllocationCallbacks* pAllocator,
                                                                                              VkPipeline* pPipelines);

template VkResult MVKDevice::createPipelines<MVKRayTracingPipeline, VkRayTracingPipelineCreateInfoKHR>(VkPipelineCache pipelineCache,
                                                                                                       uint32_t count,
                                                                                                       const VkRayTracingPipelineCreateInfoKHR* pCreateInfos,
                                                                                                       const VkAllocationCallbacks* pAllocator,
                                                                                                       VkPipeline* pPipelines);

void MVKDevice::destroyPipeline(MVKPipeline* mvkPL,
                                const VkAllocationCallbacks* pAllocator) {
	if (mvkPL) { mvkPL->destroy(); }
}

MVKSampler* MVKDevice::createSampler(const VkSamplerCreateInfo* pCreateInfo,
									 const VkAllocationCallbacks* pAllocator) {
	return new MVKSampler(this, pCreateInfo);
}

void MVKDevice::destroySampler(MVKSampler* mvkSamp,
							   const VkAllocationCallbacks* pAllocator) {
	if (mvkSamp) { mvkSamp->destroy(); }
}

MVKSamplerYcbcrConversion* MVKDevice::createSamplerYcbcrConversion(const VkSamplerYcbcrConversionCreateInfo* pCreateInfo,
																   const VkAllocationCallbacks* pAllocator) {
	return new MVKSamplerYcbcrConversion(this, pCreateInfo);
}

void MVKDevice::destroySamplerYcbcrConversion(MVKSamplerYcbcrConversion* mvkSampConv,
											  const VkAllocationCallbacks* pAllocator) {
	mvkSampConv->destroy();
}

MVKDescriptorSetLayout* MVKDevice::createDescriptorSetLayout(const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
                                                             const VkAllocationCallbacks* pAllocator) {
	return MVKDescriptorSetLayout::Create(this, pCreateInfo);
}

void MVKDevice::destroyDescriptorSetLayout(MVKDescriptorSetLayout* mvkDSL,
										   const VkAllocationCallbacks* pAllocator) {
	if (mvkDSL) { mvkDSL->destroy(); }
}

void MVKDevice::getDescriptor(const VkDescriptorGetInfoEXT* pDescriptorInfo,
							  size_t dataSize,
							  void* pDescriptor) {
	mvkGetDescriptor(this, pDescriptorInfo, dataSize, pDescriptor);
}

MVKDescriptorPool* MVKDevice::createDescriptorPool(const VkDescriptorPoolCreateInfo* pCreateInfo,
                                                   const VkAllocationCallbacks* pAllocator) {
	return MVKDescriptorPool::Create(this, pCreateInfo);
}

void MVKDevice::destroyDescriptorPool(MVKDescriptorPool* mvkDP,
									  const VkAllocationCallbacks* pAllocator) {
	if (mvkDP) { mvkDP->destroy(); }
}

MVKDescriptorUpdateTemplate* MVKDevice::createDescriptorUpdateTemplate(
	const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
	const VkAllocationCallbacks* pAllocator) {
	return new MVKDescriptorUpdateTemplate(this, pCreateInfo);
}

void MVKDevice::destroyDescriptorUpdateTemplate(MVKDescriptorUpdateTemplate* mvkDUT,
												const VkAllocationCallbacks* pAllocator) {
	if (mvkDUT) { mvkDUT->destroy(); }
}

MVKFramebuffer* MVKDevice::createFramebuffer(const VkFramebufferCreateInfo* pCreateInfo,
											 const VkAllocationCallbacks* pAllocator) {
	return new MVKFramebuffer(this, pCreateInfo);
}

MVKFramebuffer* MVKDevice::createFramebuffer(const VkRenderingInfo* pRenderingInfo,
											 const VkAllocationCallbacks* pAllocator) {
	return new MVKFramebuffer(this, pRenderingInfo);
}

void MVKDevice::destroyFramebuffer(MVKFramebuffer* mvkFB,
								   const VkAllocationCallbacks* pAllocator) {
	if (mvkFB) { mvkFB->destroy(); }
}

MVKRenderPass* MVKDevice::createRenderPass(const VkRenderPassCreateInfo* pCreateInfo,
										   const VkAllocationCallbacks* pAllocator) {
	return new MVKRenderPass(this, pCreateInfo);
}

MVKRenderPass* MVKDevice::createRenderPass(const VkRenderPassCreateInfo2* pCreateInfo,
										   const VkAllocationCallbacks* pAllocator) {
	return new MVKRenderPass(this, pCreateInfo);
}

MVKRenderPass* MVKDevice::createRenderPass(const VkRenderingInfo* pRenderingInfo,
										   const VkAllocationCallbacks* pAllocator) {
	return new MVKRenderPass(this, pRenderingInfo);
}

void MVKDevice::destroyRenderPass(MVKRenderPass* mvkRP,
								  const VkAllocationCallbacks* pAllocator) {
	if (mvkRP) { mvkRP->destroy(); }
}

MVKCommandPool* MVKDevice::createCommandPool(const VkCommandPoolCreateInfo* pCreateInfo,
											const VkAllocationCallbacks* pAllocator) {
	return new MVKCommandPool(this, pCreateInfo, getMVKConfig().useCommandPooling);
}

void MVKDevice::destroyCommandPool(MVKCommandPool* mvkCmdPool,
								   const VkAllocationCallbacks* pAllocator) {
	if (mvkCmdPool) { mvkCmdPool->destroy(); }
}

MVKDeviceMemory* MVKDevice::allocateMemory(const VkMemoryAllocateInfo* pAllocateInfo,
										   const VkAllocationCallbacks* pAllocator,
										   bool forceTracked) {
	return new MVKDeviceMemory(this, pAllocateInfo, pAllocator, forceTracked);
}

void MVKDevice::freeMemory(MVKDeviceMemory* mvkDevMem,
						   const VkAllocationCallbacks* pAllocator) {
	if (mvkDevMem) { mvkDevMem->destroy(); }
}

// Look for an available pre-reserved private data slot and return its address if found.
// Otherwise create a new instance and return it.
VkResult MVKDevice::createPrivateDataSlot(const VkPrivateDataSlotCreateInfoEXT* pCreateInfo,
										  const VkAllocationCallbacks* pAllocator,
										  VkPrivateDataSlot* pPrivateDataSlot) {
	MVKPrivateDataSlot* mvkPDS = nullptr;

	size_t slotCnt = _privateDataSlots.size();
	for (size_t slotIdx = 0; slotIdx < slotCnt; slotIdx++) {
		if ( _privateDataSlotsAvailability[slotIdx] ) {
			_privateDataSlotsAvailability[slotIdx] = false;
			mvkPDS = _privateDataSlots[slotIdx];
			break;
		}
	}

	if ( !mvkPDS ) { mvkPDS = new MVKPrivateDataSlot(this); }

	*pPrivateDataSlot = (VkPrivateDataSlot)mvkPDS;
	return VK_SUCCESS;
}

// If the private data slot is one of the pre-reserved slots, clear it and mark it as available.
// Otherwise destroy it.
void MVKDevice::destroyPrivateDataSlot(VkPrivateDataSlot privateDataSlot,
									   const VkAllocationCallbacks* pAllocator) {

	MVKPrivateDataSlot* mvkPDS = (MVKPrivateDataSlot*)privateDataSlot;

	size_t slotCnt = _privateDataSlots.size();
	for (size_t slotIdx = 0; slotIdx < slotCnt; slotIdx++) {
		if (mvkPDS == _privateDataSlots[slotIdx]) {
			mvkPDS->clearData();
			_privateDataSlotsAvailability[slotIdx] = true;
			return;
		}
	}

	mvkPDS->destroy();
}

#pragma mark Operations

// If the underlying MTLBuffer is referenced in a shader only via its gpuAddress,
// the GPU might not be aware that the MTLBuffer needs to be made resident.
// Track the buffer as needing to be made resident if a shader is bound that uses
// PhysicalStorageBufferAddresses to access the contents of the underlying MTLBuffer.
MVKBuffer* MVKDevice::addBuffer(MVKBuffer* mvkBuff) {
	if ( !mvkBuff ) { return mvkBuff; }

	lock_guard<mutex> lock(_rezLock);
	_resources.push_back(mvkBuff);
	if ((!hasResidencySet() || isResidencyTestForceBDAUseResource()) &&
		mvkIsAnyFlagEnabled(mvkBuff->getUsage(), VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT)) {
		_gpuAddressableBuffers.push_back(mvkBuff);
	}
	return mvkBuff;
}

MVKBuffer* MVKDevice::removeBuffer(MVKBuffer* mvkBuff) {
	if ( !mvkBuff ) { return mvkBuff; }

	lock_guard<mutex> lock(_rezLock);
	mvkRemoveFirstOccurance(_resources, mvkBuff);
	if ((!hasResidencySet() || isResidencyTestForceBDAUseResource()) &&
		mvkIsAnyFlagEnabled(mvkBuff->getUsage(), VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT)) {
		mvkRemoveFirstOccurance(_gpuAddressableBuffers, mvkBuff);
	}
	return mvkBuff;
}

void MVKDevice::encodeGPUAddressableBuffers(MVKUseResourceHelper& resources, MVKResourceUsageStages stage) {
	if (hasResidencySet() && !isResidencyTestForceBDAUseResource()) { return; }
	_bdaUseResourceCalls.fetch_add(1, std::memory_order_relaxed);
	lock_guard<mutex> lock(_rezLock);
	_bdaUseResourceBuffers.fetch_add(_gpuAddressableBuffers.size(), std::memory_order_relaxed);
	for (auto& buff : _gpuAddressableBuffers) {
		resources.add(buff->getMTLBuffer(), stage, true);
	}
}

void MVKDevice::registerDescriptorBufferIOSurface(MVKImageView* view, uint8_t planeIndex, id<MTLTexture> tex, bool isWritable) {
	if (!_descriptorBufferState || !view || !tex) { return; }
	MVKImage* img = view->getImage();
	const MVKDBIOSurfaceKey key{ view, planeIndex };
	id<MTLTexture> oldTex = nil;
	{
		lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
		const uint64_t regSeq = _descriptorBufferState->ioSurfaceRegSeq.fetch_add(1, std::memory_order_acq_rel) + 1u;
		auto& map = _descriptorBufferState->ioSurfaceMap;
		auto it = map.find(key);
		if (it != map.end()) {
			if (it->second.mtlTexture == tex) {
				it->second.regSeq = regSeq;
				if (isWritable && !it->second.isWritable) {
					it->second.isWritable = 1;
					_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
				}
				return;
			}
			oldTex = it->second.mtlTexture;
			MVKImage* prevImg = it->second.image;
			if (prevImg != img) {
				if (prevImg) {
					auto imgIt = _descriptorBufferState->ioSurfaceByImage.find(prevImg);
					if (imgIt != _descriptorBufferState->ioSurfaceByImage.end()) {
						auto& vec = imgIt->second;
						for (size_t i = 0; i < vec.size(); i++) {
							if (vec[i] == key) { vec.erase(vec.begin() + i); break; }
						}
						if (vec.empty()) { _descriptorBufferState->ioSurfaceByImage.erase(imgIt); }
					}
				}
				if (img) { _descriptorBufferState->ioSurfaceByImage[img].push_back(key); }
			}
			it->second.mtlTexture = [tex retain];
			it->second.image = img;
			it->second.regSeq = regSeq;
			// Latch writability so subsequent read-only descriptors on the same (view, planeIndex) keep MTLResourceUsageWrite.
			it->second.isWritable = (it->second.isWritable || isWritable) ? 1 : 0;
		} else {
			MVKDBIOSurfaceVal val;
			val.image = img;
			val.mtlTexture = [tex retain];
			val.regSeq = regSeq;
			val.isWritable = isWritable ? 1 : 0;
			map.emplace(key, val);
			if (img) { _descriptorBufferState->ioSurfaceByImage[img].push_back(key); }
		}
		_descriptorBufferState->activeIOSurfaceCount.store(static_cast<uint32_t>(map.size()), std::memory_order_release);
		_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
	}
	if (oldTex) { [oldTex release]; }
}

void MVKDevice::purgeDescriptorBufferIOSurfaceView(MVKImageView* view) {
	if (!_descriptorBufferState || !view ||
	    _descriptorBufferState->activeIOSurfaceCount.load(std::memory_order_acquire) == 0) {
		return;
	}
	MVKSmallVector<id<MTLTexture>, 4> toRelease;
	{
		lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
		auto& map = _descriptorBufferState->ioSurfaceMap;
		auto& byImg = _descriptorBufferState->ioSurfaceByImage;
		bool removed = false;
		for (uint8_t planeIdx = 0; planeIdx < 3; planeIdx++) {
			const MVKDBIOSurfaceKey key{ view, planeIdx };
			auto it = map.find(key);
			if (it == map.end()) { continue; }
			if (it->second.mtlTexture) { toRelease.push_back(it->second.mtlTexture); }
			if (MVKImage* img = it->second.image) {
				auto imgIt = byImg.find(img);
				if (imgIt != byImg.end()) {
					auto& vec = imgIt->second;
					for (size_t i = 0; i < vec.size(); i++) {
						if (vec[i] == key) { vec.erase(vec.begin() + i); break; }
					}
					if (vec.empty()) { byImg.erase(imgIt); }
				}
			}
			map.erase(it);
			removed = true;
		}
		if (removed) {
			_descriptorBufferState->activeIOSurfaceCount.store(static_cast<uint32_t>(map.size()), std::memory_order_release);
			_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
		}
	}
	for (id<MTLTexture> tex : toRelease) { [tex release]; }
}

void MVKDevice::purgeDescriptorBufferIOSurfaceImage(MVKImage* image) {
	if (!_descriptorBufferState || !image ||
	    _descriptorBufferState->activeIOSurfaceCount.load(std::memory_order_acquire) == 0) {
		return;
	}
	MVKSmallVector<id<MTLTexture>, 4> toRelease;
	{
		lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
		auto& map = _descriptorBufferState->ioSurfaceMap;
		auto& byImg = _descriptorBufferState->ioSurfaceByImage;
		auto imgIt = byImg.find(image);
		if (imgIt != byImg.end()) {
			for (const MVKDBIOSurfaceKey& key : imgIt->second) {
				auto it = map.find(key);
				if (it != map.end()) {
					if (it->second.mtlTexture) { toRelease.push_back(it->second.mtlTexture); }
					map.erase(it);
				}
			}
			byImg.erase(imgIt);
			_descriptorBufferState->activeIOSurfaceCount.store(static_cast<uint32_t>(map.size()), std::memory_order_release);
			_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
		}
	}
	for (id<MTLTexture> tex : toRelease) { [tex release]; }
}

void MVKDevice::purgeDescriptorBufferIOSurfaceTexture(MVKImage* image, const void* targetTex, uint64_t maxRegSeq) {
	if (!_descriptorBufferState || !image || !targetTex ||
	    _descriptorBufferState->activeIOSurfaceCount.load(std::memory_order_acquire) == 0) {
		return;
	}
	MVKSmallVector<id<MTLTexture>, 4> toRelease;
	{
		lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
		auto& map = _descriptorBufferState->ioSurfaceMap;
		auto& byImg = _descriptorBufferState->ioSurfaceByImage;
		auto imgIt = byImg.find(image);
		if (imgIt != byImg.end()) {
			auto& vec = imgIt->second;
			size_t writeIdx = 0;
			bool removed = false;
			for (size_t i = 0; i < vec.size(); i++) {
				const MVKDBIOSurfaceKey& key = vec[i];
				auto it = map.find(key);
				if (it != map.end() &&
				    static_cast<const void*>(it->second.mtlTexture) == targetTex &&
				    it->second.regSeq <= maxRegSeq) {
					toRelease.push_back(it->second.mtlTexture);
					map.erase(it);
					removed = true;
				} else if (it != map.end()) {
					if (writeIdx != i) { vec[writeIdx] = key; }
					writeIdx++;
				}
			}
			if (writeIdx == 0) {
				byImg.erase(imgIt);
			} else if (writeIdx != vec.size()) {
				vec.resize(writeIdx);
			}
			if (removed) {
				_descriptorBufferState->activeIOSurfaceCount.store(static_cast<uint32_t>(map.size()), std::memory_order_release);
				_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
			}
		}
	}
	for (id<MTLTexture> tex : toRelease) { [tex release]; }
}

uint64_t MVKDevice::snapshotDescriptorBufferIOSurfaces(MVKSmallVector<MVKDBIOSurfaceSnapshot, 8>& outSnapshot) {
	if (!_descriptorBufferState ||
	    _descriptorBufferState->activeIOSurfaceCount.load(std::memory_order_acquire) == 0) {
		return 0;
	}
	lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
	const auto& map = _descriptorBufferState->ioSurfaceMap;
	outSnapshot.reserve(map.size());
	for (const auto& kv : map) {
		if (kv.second.mtlTexture) {
			outSnapshot.push_back({ [kv.second.mtlTexture retain], kv.second.isWritable != 0 });
		}
	}
	return _descriptorBufferState->ioSurfaceGen.load(std::memory_order_acquire);
}

namespace {

// Tier 1 (L1): dlclose-safe lazy heap per-thread 64-set x 4-way texel-view cache
// (mirrors MVKSync.mm:347-368). Only 24 B in __DATA,__thread_bss; 0 B heap and 0 _tlv_atexit
// registrations on non-DB / DB=0 threads.
struct alignas(32) MVKDBTexelTLSSlot {
	uint64_t address;
	uint64_t range;
	uint64_t resID;     // MTLResourceID._impl (never 0 when valid)
	uint32_t vkFormat;  // static_cast<uint32_t>(VkFormat)
	uint8_t  isStorage; // 0 or 1
	uint8_t  _pad[3];
};
static_assert(sizeof(MVKDBTexelTLSSlot) == 32, "4 ways == 128B Apple Silicon L1D line");

struct alignas(128) MVKDBTexelTLSCache {
	static constexpr uint32_t kNumSets = 64u;
	static constexpr uint32_t kNumWays = 4u;
	uint64_t stateId;              // +0   (8 B)
	uint64_t addrMapGen;           // +8   (8 B)
	uint64_t backingGen;           // +16  (8 B)
	uint64_t validBits[4];         // +24  (32 B: 4 bits/set * 64 sets = 256 bits)
	uint8_t  replaceWay[kNumSets]; // +56  (64 B: per-set 2-bit FIFO cursor)
	alignas(128) MVKDBTexelTLSSlot sets[kNumSets][kNumWays]; // 64 x 128 B = 8,192 B
};
static_assert(std::is_trivially_copyable_v<MVKDBTexelTLSCache>, "POD TLS cache");
static_assert(std::is_trivially_destructible_v<MVKDBTexelTLSCache>, "POD TLS cache");
static_assert(sizeof(MVKDBTexelTLSCache) == 8320, "128B header + 64 * 128B sets");

static thread_local MVKDBTexelTLSCache* sTexelTLSCache = nullptr;
static thread_local bool sTexelTLSCacheRetired = false;

struct MVKDBTexelTLSTeardown {
	~MVKDBTexelTLSTeardown() {
		sTexelTLSCacheRetired = true;
		if (MVKDBTexelTLSCache* p = sTexelTLSCache) {
			sTexelTLSCache = nullptr;
			std::free(p);
		}
	}
};
static thread_local MVKDBTexelTLSTeardown sTexelTLSTeardown;

static inline MTLResourceID mvkDBTexelTLSLookup(uint64_t stateId,
                                                uint64_t curAddrMapGen,
                                                uint64_t curBackingGen,
                                                const MVKDBTexelAddrKey& key) {
	MVKDBTexelTLSCache* c = sTexelTLSCache;
	if (__builtin_expect(!c, 0)) { return MTLResourceID{0}; }
	if (__builtin_expect(c->stateId != stateId ||
	                     c->addrMapGen != curAddrMapGen ||
	                     c->backingGen != curBackingGen, 0)) {
		return MTLResourceID{0};
	}
	const uint32_t setIdx = static_cast<uint32_t>(mvkDBTexelAddrHash64(key)) & (MVKDBTexelTLSCache::kNumSets - 1u);
	const uint32_t wordIdx = setIdx >> 4;
	const uint32_t bitShift = (setIdx & 15u) << 2;
	const uint32_t vmask = static_cast<uint32_t>((c->validBits[wordIdx] >> bitShift) & 0xFu);
	if (vmask == 0u) { return MTLResourceID{0}; }
	const MVKDBTexelTLSSlot* ways = c->sets[setIdx];
	const uint32_t fmtU32 = static_cast<uint32_t>(key.vkFormat);
	for (uint32_t w = 0u; w < MVKDBTexelTLSCache::kNumWays; ++w) {
		if ((vmask & (1u << w)) == 0u) { continue; }
		const MVKDBTexelTLSSlot& s = ways[w];
		if (s.address == key.address &&
		    s.range == key.range &&
		    s.vkFormat == fmtU32 &&
		    s.isStorage == key.isStorage) {
			return MTLResourceID{ s.resID };
		}
	}
	return MTLResourceID{0};
}

static inline void mvkDBTexelTLSInsert(uint64_t stateId,
                                       uint64_t snapAddrMapGen,
                                       uint64_t snapBackingGen,
                                       const MVKDBTexelAddrKey& key,
                                       MTLResourceID resID,
                                       const MVKAddressMap* addrMap,
                                       const MVKDescriptorBufferDeviceState* dbState) {
	if (snapAddrMapGen == 0 || snapBackingGen == 0 || resID._impl == 0 || !addrMap || !dbState) { return; }
	// Never clobber a newer TLS epoch with a superseded snapshot.
	if (addrMap->generation() != snapAddrMapGen ||
	    dbState->texelBackingGen.load(std::memory_order_acquire) != snapBackingGen) {
		return;
	}
	MVKDBTexelTLSCache* c = sTexelTLSCache;
	if (__builtin_expect(!c, 0)) {
		if (__builtin_expect(sTexelTLSCacheRetired, 0)) { return; }
		(void)&sTexelTLSTeardown; // ODR-use registers dlclose-safe _tlv_atexit strictly on DB texel threads.
		void* raw = nullptr;
		if (::posix_memalign(&raw, 128u, sizeof(MVKDBTexelTLSCache)) != 0 || !raw) { return; }
		std::memset(raw, 0, sizeof(MVKDBTexelTLSCache));
		c = static_cast<MVKDBTexelTLSCache*>(raw);
		sTexelTLSCache = c;
	}
	if (__builtin_expect(c->stateId != stateId ||
	                     c->addrMapGen != snapAddrMapGen ||
	                     c->backingGen != snapBackingGen, 0)) {
		c->validBits[0] = 0ull;
		c->validBits[1] = 0ull;
		c->validBits[2] = 0ull;
		c->validBits[3] = 0ull;
		c->stateId = stateId;
		c->addrMapGen = snapAddrMapGen;
		c->backingGen = snapBackingGen;
	}
	const uint32_t setIdx = static_cast<uint32_t>(mvkDBTexelAddrHash64(key)) & (MVKDBTexelTLSCache::kNumSets - 1u);
	const uint32_t wordIdx = setIdx >> 4;
	const uint32_t bitShift = (setIdx & 15u) << 2;
	const uint32_t vmask = static_cast<uint32_t>((c->validBits[wordIdx] >> bitShift) & 0xFu);
	MVKDBTexelTLSSlot* ways = c->sets[setIdx];
	const uint32_t fmtU32 = static_cast<uint32_t>(key.vkFormat);
	uint32_t targetWay = MVKDBTexelTLSCache::kNumWays;
	for (uint32_t w = 0u; w < MVKDBTexelTLSCache::kNumWays; ++w) {
		if (vmask & (1u << w)) {
			if (ways[w].address == key.address &&
			    ways[w].range == key.range &&
			    ways[w].vkFormat == fmtU32 &&
			    ways[w].isStorage == key.isStorage) {
				ways[w].resID = resID._impl;
				return;
			}
		} else if (targetWay == MVKDBTexelTLSCache::kNumWays) {
			targetWay = w;
		}
	}
	if (targetWay == MVKDBTexelTLSCache::kNumWays) {
		targetWay = c->replaceWay[setIdx]++ & (MVKDBTexelTLSCache::kNumWays - 1u);
	}
	MVKDBTexelTLSSlot& dst = ways[targetWay];
	dst.address = key.address;
	dst.range = key.range;
	dst.resID = resID._impl;
	dst.vkFormat = fmtU32;
	dst.isStorage = key.isStorage;
	c->validBits[wordIdx] |= (1ull << (bitShift + targetWay));
}

} // namespace

MTLResourceID MVKDevice::getOrCreateDescriptorBufferTexelView(const VkDescriptorAddressInfoEXT* pAddrInfo, bool isStorage) {
	if (!_descriptorBufferState || !pAddrInfo || pAddrInfo->address == 0 || pAddrInfo->format == VK_FORMAT_UNDEFINED) {
		return MTLResourceID{0};
	}

	const MVKDBTexelAddrKey addrKey{
		pAddrInfo->address,
		pAddrInfo->range,
		pAddrInfo->format,
		isStorage ? uint8_t(1) : uint8_t(0)
	};

	// Fast paths (Tier 1 lock-free lazy TLS -> Tier 2 shared-lock flat open-addressed table).
	if (_gpuBufferAddressMap && !_descriptorBufferState->disableTexelFastPath) {
		const uint64_t curAddrMapGen = _gpuBufferAddressMap->generation();
		if (curAddrMapGen != 0) {
			const uint64_t curBackingGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_acquire);
			if (MTLResourceID l1ID = mvkDBTexelTLSLookup(_descriptorBufferState->stateId, curAddrMapGen, curBackingGen, addrKey);
			    l1ID._impl != 0) {
#if MVK_ENABLE_TEST_KNOBS
				if (__builtin_expect(_descriptorBufferState->trackIdleCounters, 0)) {
					_descriptorBufferState->texelL1Hits.fetch_add(1, std::memory_order_relaxed);
				}
#endif
				return l1ID;
			}
			if (_descriptorBufferState->activeTexelViewCount.load(std::memory_order_acquire) != 0) {
				uint64_t l2BackingGen = 0;
				MTLResourceID l2ID{0};
				{
					std::shared_lock<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
					MVKSharedLockCapability cap(lk, _descriptorBufferState->texelViewLock);
					l2ID = _descriptorBufferState->lookupTexelViewByAddrLocked(addrKey, curAddrMapGen, l2BackingGen);
				}
				if (l2ID._impl != 0) {
					mvkDBTexelTLSInsert(_descriptorBufferState->stateId, curAddrMapGen, l2BackingGen, addrKey, l2ID,
					                    _gpuBufferAddressMap, _descriptorBufferState);
#if MVK_ENABLE_TEST_KNOBS
					if (__builtin_expect(_descriptorBufferState->trackIdleCounters, 0)) {
						_descriptorBufferState->texelL2Hits.fetch_add(1, std::memory_order_relaxed);
					}
#endif
					return l2ID;
				}
			}
		}
	}

#if MVK_ENABLE_TEST_KNOBS
	if (__builtin_expect(_descriptorBufferState->trackIdleCounters, 0)) {
		_descriptorBufferState->texelL3Hits.fetch_add(1, std::memory_order_relaxed);
	}
#endif

	MVKPixelFormats* pixFmts = &_physicalDevice->_pixelFormats;
	const VkFormat vkFmt = pAddrInfo->format;
	const MTLPixelFormat mtlFmt = pixFmts->getMTLPixelFormat(vkFmt);
	const VkFormatFeatureFlags2 reqBufFeat = isStorage
		? VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT
		: VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
	const VkFormatFeatureFlags2 bufFeats = pixFmts->getVkFormatProperties3(vkFmt).bufferFeatures;
	if (mtlFmt == MTLPixelFormatInvalid || !mvkIsAnyFlagEnabled(bufFeats, reqBufFeat)) {
		reportError(VK_ERROR_FORMAT_NOT_SUPPORTED,
		            "vkGetDescriptorEXT(): texel buffer format %s (%d) is not supported on this device.",
		            pixFmts->getName(vkFmt), (int)vkFmt);
		return MTLResourceID{0};
	}
	const VkExtent2D fmtBlockSize = pixFmts->getBlockTexelSize(vkFmt);
	const size_t bytesPerBlock = pixFmts->getBytesPerBlock(vkFmt);
	if (bytesPerBlock == 0 || fmtBlockSize.width == 0) { return MTLResourceID{0}; }

	const MVKMTLFmtCaps mtlCaps = pixFmts->getCapabilities(mtlFmt);
	const bool allowStorage = isStorage && mvkIsAnyFlagEnabled(mtlCaps, kMVKMTLFmtCapsWrite);

	// Resolve backing MTLBuffer & immutable Entry geometry under MVKAddressMap shared lock
	// (0 objc_msgSend under _lock; underflow guard; 0 releases under _lock;
	// Separate maxLogicalBytes from maxPhysicalBytes so effRange/width respects VkBuffer bounds
	// while bytesPerRow alignment clamps strictly against physical MTLBuffer capacity).
	id<MTLBuffer> mtlBuf = nil;
	VkDeviceSize mtlBufOffset = 0;
	VkDeviceSize maxLogicalBytes = 0;
	VkDeviceSize maxPhysicalBytes = 0;
	bool isPlacementSparse = false;
	uint64_t backingGen = 0;
	uint64_t snapAddrMapGen = 0;
	MVKSmallVector<id<MTLBuffer>, 2> supersededBufs;
	if (_gpuBufferAddressMap) {
		_gpuBufferAddressMap->withEntrySharedLockedWithGen(pAddrInfo->address, snapAddrMapGen, [&](const MVKAddressMap::Entry& e) -> bool {
			if (!e.mtlBuffer) { return false; }
			const uint64_t delta = pAddrInfo->address - e.baseAddress;
			const uint64_t offset = e.mtlBufOffset + delta;
			if (offset < e.mtlBufOffset || offset >= e.mtlBufLength) { return false; }
			const uint64_t physAvail = e.mtlBufLength - offset;
			const uint64_t logicalAvail = std::min<uint64_t>(e.size - delta, physAvail);
			if (!mtlBuf || logicalAvail > maxLogicalBytes ||
			    (logicalAvail == maxLogicalBytes && physAvail > maxPhysicalBytes)) {
				id<MTLBuffer> candidate = (__bridge id<MTLBuffer>)e.mtlBuffer;
				if (candidate != mtlBuf) {
					if (mtlBuf) { supersededBufs.push_back(mtlBuf); }
					mtlBuf = [candidate retain];
				}
				mtlBufOffset = offset;
				maxLogicalBytes = logicalAvail;
				maxPhysicalBytes = physAvail;
				isPlacementSparse = e.isPlacementSparse;
				backingGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_acquire);
			}
			return false; // scan all covering entries (1 iteration when non-overlapping)
		});
	}
	for (id<MTLBuffer> oldBuf : supersededBufs) { [oldBuf release]; }
	if (!mtlBuf) {
		reportError(VK_ERROR_UNKNOWN,
		            "vkGetDescriptorEXT(): Could not resolve texel buffer device address 0x%llx to a backing VkBuffer.",
		            (unsigned long long)pAddrInfo->address);
		return MTLResourceID{0};
	}

	const NSUInteger mtlAlign = _descriptorBufferState->getCachedTexelBufferAlignment(_physicalDevice->_mtlDevice, mtlFmt);
	const bool isMisaligned = (mtlAlign > 1 && (mtlBufOffset % mtlAlign) != 0);
	if (isMisaligned) {
		reportWarning(VK_ERROR_UNKNOWN,
		              "vkGetDescriptorEXT(): texel buffer address 0x%llx (Metal buffer offset %llu) of format %s is not a multiple of Metal's %lu-byte texture buffer alignment; Metal truncates the base address, so this view reads and writes the wrong texels.",
		              (unsigned long long)pAddrInfo->address, (unsigned long long)mtlBufOffset,
		              pixFmts->getName(vkFmt), (unsigned long)mtlAlign);
	}
	const bool canCacheByAddr = !isMisaligned && !_descriptorBufferState->disableTexelFastPath && snapAddrMapGen != 0;

	const VkDeviceSize fmtAlign = mtlAlign
		? static_cast<VkDeviceSize>(mtlAlign)
		: _physicalDevice->_properties.limits.minTexelBufferOffsetAlignment;
	// Defensive tolerance: VUID-VkDescriptorAddressInfoEXT-nullDescriptor-08939 forbids VK_WHOLE_SIZE when address != 0.
	VkDeviceSize effRange = pAddrInfo->range;
	if (effRange == VK_WHOLE_SIZE || effRange > maxLogicalBytes) {
		effRange = maxLogicalBytes;
	}
	if (effRange < bytesPerBlock) {
		[mtlBuf release];
		return MTLResourceID{0};
	}

	// Clamp blockCount to [1, maxTexelBufferElements / fmtBlockSize.width] BEFORE uint32_t cast
	// AND clamp aligned bytesPerRow ONLY against maxPhysicalBytes (never maxLogicalBytes, preserving small unaligned-size CTS buffers).
	const uint64_t maxTexels = std::max<uint64_t>(1ull, static_cast<uint64_t>(_physicalDevice->_properties.limits.maxTexelBufferElements));
	const uint64_t maxBlocksByLimit = std::max<uint64_t>(1ull, maxTexels / fmtBlockSize.width);
	uint64_t blockCount = effRange / bytesPerBlock;
	if (blockCount > maxBlocksByLimit) { blockCount = maxBlocksByLimit; }
	if (blockCount == 0) {
		[mtlBuf release];
		return MTLResourceID{0};
	}

	VkDeviceSize viewByteCount = blockCount * bytesPerBlock;
	NSUInteger bytesPerRow = static_cast<NSUInteger>(mvkAlignByteCount(viewByteCount, fmtAlign));
	if (bytesPerRow > maxPhysicalBytes) {
		const uint64_t alignedPhysAvail = (fmtAlign > 1) ? ((maxPhysicalBytes / fmtAlign) * fmtAlign) : maxPhysicalBytes;
		blockCount = alignedPhysAvail / bytesPerBlock;
		if (blockCount > maxBlocksByLimit) { blockCount = maxBlocksByLimit; }
		if (blockCount == 0) {
			[mtlBuf release];
			return MTLResourceID{0};
		}
		viewByteCount = blockCount * bytesPerBlock;
		bytesPerRow = static_cast<NSUInteger>(mvkAlignByteCount(viewByteCount, fmtAlign));
	}
	const uint32_t width = static_cast<uint32_t>(blockCount * fmtBlockSize.width);

	const MVKDBTexelViewKey key{
		(__bridge const void*)mtlBuf,
		mtlBufOffset,
		width,
		bytesPerRow,
		mtlFmt,
		allowStorage ? uint8_t(1) : uint8_t(0),
		isPlacementSparse ? uint8_t(1) : uint8_t(0)
	};

	// Step A: Parallel shared-lock canonical lookup (const MVK_REQUIRES_SHARED; 0 objc_msgSend under lock).
	MTLResourceID hitID{0};
	uint64_t hitBackingGen = 0;
	bool promoteL2 = false;
	{
		std::shared_lock<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
		MVKSharedLockCapability cap(lk, _descriptorBufferState->texelViewLock);
		hitID = _descriptorBufferState->lookupTexelViewLocked(key);
		if (hitID._impl != 0) {
			hitBackingGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_relaxed);
			promoteL2 = canCacheByAddr && _descriptorBufferState->shouldPromoteTexelViewByAddrLocked(addrKey, snapAddrMapGen);
		}
	}
	if (hitID._impl) {
		bool canPopulateL1 = canCacheByAddr;
		{
			MVKSmallVector<std::vector<MVKDBTexelAddrL2Slot>, 2> oldL2Slots;
			if (promoteL2 && _gpuBufferAddressMap && _gpuBufferAddressMap->generation() == snapAddrMapGen) {
				std::lock_guard<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
				// Re-verify canonical key is STILL live under exclusive lock to prevent purged-view resurrection.
				if (_descriptorBufferState->lookupTexelViewLocked(key)._impl == hitID._impl &&
				    _gpuBufferAddressMap->generation() == snapAddrMapGen) {
					_descriptorBufferState->insertTexelViewByAddrLocked(addrKey, hitID, snapAddrMapGen, oldL2Slots);
					hitBackingGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_relaxed);
				} else {
					canPopulateL1 = false;
				}
			}
		} // oldL2Slots freed strictly outside texelViewLock
		if (canPopulateL1) {
			mvkDBTexelTLSInsert(_descriptorBufferState->stateId, snapAddrMapGen, hitBackingGen, addrKey, hitID,
			                    _gpuBufferAddressMap, _descriptorBufferState);
		}
		[mtlBuf release];
		return hitID;
	}

	// Step B: Create Metal texture buffer strictly outside all locks (via shared factory).
	id<MTLTexture> newTex = mvkNewTexelBufferMTLTexture(this, pixFmts, mtlBuf, mtlBufOffset, width, bytesPerRow, mtlFmt, allowStorage, isPlacementSparse);
	if (!newTex) {
		[mtlBuf release];
		return MTLResourceID{0};
	}
	const MTLResourceID newResID = newTex.gpuResourceID;

	// Step C: Exclusive-lock ABA-safe insert (0 objc_msgSend under lock).
	MTLResourceID resID{0};
	id<MTLTexture> texToRelease = nil;
	bool didReverify = false;
	uint64_t pubBackingGen = 0;
	{
		MVKSmallVector<std::vector<MVKDBTexelAddrL2Slot>, 2> oldL2Slots;
		for (;;) {
			bool needReverify = false;
			{
				std::lock_guard<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
				if (_descriptorBufferState->texelBackingGen.load(std::memory_order_acquire) != backingGen) {
					needReverify = true;
				} else {
					// Always returns canonical winner resID (never a duplicate resID).
					resID = _descriptorBufferState->insertTexelViewLocked(key, newTex, newResID, texToRelease);
					if (resID._impl != 0 && canCacheByAddr && !didReverify &&
					    _gpuBufferAddressMap && _gpuBufferAddressMap->generation() == snapAddrMapGen) {
						_descriptorBufferState->insertTexelViewByAddrLocked(addrKey, resID, snapAddrMapGen, oldL2Slots);
						pubBackingGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_relaxed);
					}
					break;
				}
			}
			if (needReverify) {
				didReverify = true;
				bool stillLive = false;
				uint64_t nextGen = 0;
				if (_gpuBufferAddressMap) {
					_gpuBufferAddressMap->withEntrySharedLocked(pAddrInfo->address, [&](const MVKAddressMap::Entry& e) -> bool {
						if (e.mtlBuffer != (__bridge const void*)mtlBuf) { return false; }
						const uint64_t delta = pAddrInfo->address - e.baseAddress;
						const uint64_t off = e.mtlBufOffset + delta;
						if (off == mtlBufOffset && off < e.mtlBufLength && (e.mtlBufLength - off) >= bytesPerRow &&
						    e.isPlacementSparse == isPlacementSparse) {
							stillLive = true;
							nextGen = _descriptorBufferState->texelBackingGen.load(std::memory_order_acquire);
							return true;
						}
						return false;
					});
				}
				if (!stillLive) {
					texToRelease = newTex;
					resID = MTLResourceID{0};
					break;
				}
				backingGen = nextGen;
			}
		}
	} // oldL2Slots freed strictly outside texelViewLock

	if (texToRelease) {
		getLiveResources().remove(texToRelease);
		releaseResidencyAllocation(texToRelease);
	}
	if (pubBackingGen != 0) {
		mvkDBTexelTLSInsert(_descriptorBufferState->stateId, snapAddrMapGen, pubBackingGen, addrKey, resID,
		                    _gpuBufferAddressMap, _descriptorBufferState);
	}
	[mtlBuf release];
	return resID;
}

void MVKDevice::purgeDescriptorBufferTexelViews(id<MTLBuffer> mtlBuf) {
	if (!_descriptorBufferState || !mtlBuf) { return; }
	MVKSmallVector<id<MTLTexture>, 4> toRelease;
	{
		// Acquire texelViewLock BEFORE bumping texelBackingGen, invalidating L2,
		// and checking activeTexelViewCount so a Step C insert that already passed the gen check
		// cannot race with an unlocked empty-cache early return and orphan a dead-buffer view.
		std::lock_guard<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
		_descriptorBufferState->bumpTexelBackingGenLocked();
		_descriptorBufferState->invalidateTexelViewsByAddrLocked();
		if (_descriptorBufferState->activeTexelViewCount.load(std::memory_order_relaxed) != 0) {
			_descriptorBufferState->stealTexelViewsForBufferLocked((__bridge const void*)mtlBuf, toRelease);
		}
	}
	for (id<MTLTexture> tex : toRelease) {
		getLiveResources().remove(tex);
		releaseResidencyAllocation(tex);
	}
}

static void releaseDetachedEmbeddedSamplerSlice(MVKEmbeddedSamplerSlice* slice) {
	id<MTLDevice> mtlDev = slice->mtlDevice;
	slice->mtlDevice = nil;
	if (!slice->samplers.empty()) {
		if (mtlDev) {
			@synchronized (mtlDev) {
				for (id<MTLSamplerState> s : slice->samplers) { [s release]; }
			}
		} else {
			for (id<MTLSamplerState> s : slice->samplers) { [s release]; }
		}
		slice->samplers.clear();
	}
	if (mtlDev) { [mtlDev release]; }
	delete slice;
}

void MVKEmbeddedSamplerSlice::release() {
	if (refCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
		MVKDevice* dev = liveDevice ? liveDevice->load(std::memory_order_acquire) : nullptr;
		if (dev) {
			dev->reclaimEmbeddedSamplerSlice(this);
		} else {
			releaseDetachedEmbeddedSamplerSlice(this);
		}
	}
}

void MVKEmbeddedSamplerSlice::releaseDetachedAfterDeviceTeardown() {
	if (refCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
		releaseDetachedEmbeddedSamplerSlice(this);
	}
}

bool MVKDevice::allocateEmbeddedSamplerSlice(const MVKDescriptorSetLayout* layout,
											 uint32_t sliceBytes,
											 uint32_t alignBytes,
											 uint32_t& outEntryIndex) {
	outEntryIndex = ~0u;
	if (!_descriptorBufferState || !layout) { return false; }
	if (sliceBytes == 0u) { return true; }

	const uint32_t effAlign = std::max<uint32_t>(16u, alignBytes);
	const uint64_t alignedSize64 = mvkAlignByteCount(static_cast<uint64_t>(sliceBytes), static_cast<uint64_t>(effAlign));
	const uint64_t maxBufBytes = std::min<uint64_t>(_physicalDevice->_metalFeatures.maxMTLBufferSize,
	                                                static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
	if (alignedSize64 == 0u || alignedSize64 > maxBufBytes) { return false; }
	const uint32_t alignedSize = static_cast<uint32_t>(alignedSize64);

	// Collect, sort, and deduplicate MTLSamplerStates outside @synchronized,
	// then retain the unique set under @synchronized (mtlDev) strictly outside embeddedSamplerLock.
	MVKSmallVector<id<MTLSamplerState>, 4> retainedSamplers;
	{
		const auto immSamps = layout->immutableSamplers();
		MVKSmallVector<uintptr_t, 4> rawSamplers;
		rawSamplers.reserve(immSamps.size());
		for (MVKSampler* samp : immSamps) {
			if (!samp) { continue; }
			if (id<MTLSamplerState> mtlSamp = samp->getMTLSamplerState()) {
				rawSamplers.push_back(reinterpret_cast<uintptr_t>(mtlSamp));
			}
		}
		if (rawSamplers.size() > 1) {
			uintptr_t* rawBeg = rawSamplers.data();
			uintptr_t* rawEnd = rawBeg + rawSamplers.size();
			std::sort(rawBeg, rawEnd);
			rawSamplers.resize(static_cast<size_t>(std::unique(rawBeg, rawEnd) - rawBeg));
		}
		if (!rawSamplers.empty()) {
			retainedSamplers.reserve(rawSamplers.size());
			id<MTLDevice> mtlDev = _physicalDevice->_mtlDevice;
			@synchronized (mtlDev) {
				for (uintptr_t raw : rawSamplers) {
					id<MTLSamplerState> mtlSamp = reinterpret_cast<id<MTLSamplerState>>(raw);
					retainedSamplers.push_back([mtlSamp retain]);
				}
			}
		}
	}

	uint32_t slabIdx = 0;
	uint32_t sliceOffset = 0;
	id<MTLBuffer> slabBuf = nil;
	char* slabContents = nullptr;
	bool allocated = false;
	{
		lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
		allocated = _descriptorBufferState->tryAllocEmbeddedSlabLocked(alignedSize, effAlign, slabIdx, sliceOffset, slabBuf, slabContents);
	}

	if (!allocated) {
		// 2-step unlocked slab creation (resident via makeResident, NOT in _liveResources).
		constexpr uint64_t kMinEmbeddedSlabBytes = 64ull * 1024ull;
		const uint64_t slabCap64 = std::max<uint64_t>(kMinEmbeddedSlabBytes, mvkAlignByteCount(alignedSize64, 4096ull));
		id<MTLBuffer> newSlabBuf = nil;
		if (slabCap64 <= maxBufBytes) {
			newSlabBuf = [_physicalDevice->_mtlDevice newBufferWithLength: static_cast<NSUInteger>(slabCap64)
			                                                      options: MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
		}
		if (!newSlabBuf || !newSlabBuf.contents) {
			if (newSlabBuf) { [newSlabBuf release]; }
			id<MTLDevice> mtlDev = _physicalDevice->_mtlDevice;
			@synchronized (mtlDev) {
				for (id<MTLSamplerState> s : retainedSamplers) { [s release]; }
			}
			return false;
		}
		makeResident(newSlabBuf);
		id<MTLBuffer> unusedNewSlab = nil;
		{
			lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
			if (_descriptorBufferState->tryAllocEmbeddedSlabLocked(alignedSize, effAlign, slabIdx, sliceOffset, slabBuf, slabContents)) {
				unusedNewSlab = newSlabBuf;
			} else {
				MVKEmbeddedSamplerSlab newSlab;
				newSlab.buffer = newSlabBuf;
				newSlab.contents = static_cast<char*>(newSlabBuf.contents);
				newSlab.capacity = static_cast<uint32_t>(slabCap64);
				newSlab.bumpCursor = alignedSize;
				newSlab.liveBytes = alignedSize;
				slabIdx = static_cast<uint32_t>(_descriptorBufferState->embeddedSlabs.size());
				sliceOffset = 0u;
				slabBuf = newSlab.buffer;
				slabContents = newSlab.contents;
				_descriptorBufferState->embeddedSlabs.push_back(std::move(newSlab));
			}
		}
		if (unusedNewSlab) {
			removeResidency(unusedNewSlab);
			[unusedNewSlab release];
		}
	}

	// Populate argument-buffer sampler slots strictly outside lock via shared Metal3 fixup writer.
	mvkWriteArgBufMetal3EmbeddedSamplers(layout, slabContents + sliceOffset, alignedSize);

	auto* slice = new MVKEmbeddedSamplerSlice();
	slice->liveDevice = getLiveDeviceToken();
	slice->mtlDevice = [_physicalDevice->_mtlDevice retain];
	slice->slabBuffer = slabBuf;
	slice->slabIndex = slabIdx;
	slice->offset = sliceOffset;
	slice->size = alignedSize;
	slice->samplers = std::move(retainedSamplers);

	{
		lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
		if (!_descriptorBufferState->embeddedFreeIndices.empty()) {
			outEntryIndex = _descriptorBufferState->embeddedFreeIndices.back();
			_descriptorBufferState->embeddedFreeIndices.pop_back();
			_descriptorBufferState->embeddedEntries[outEntryIndex] = slice;
		} else {
			outEntryIndex = static_cast<uint32_t>(_descriptorBufferState->embeddedEntries.size());
			_descriptorBufferState->embeddedEntries.push_back(slice);
		}
	}
	return true;
}

MVKEmbeddedSamplerSlice* MVKDevice::retainEmbeddedSamplerSlice(uint32_t entryIndex) {
	if (!_descriptorBufferState || entryIndex == ~0u) { return nullptr; }
	lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
	if (entryIndex >= _descriptorBufferState->embeddedEntries.size()) { return nullptr; }
	MVKEmbeddedSamplerSlice* slice = _descriptorBufferState->embeddedEntries[entryIndex];
	if (slice) { slice->retain(); }
	return slice;
}

void MVKDevice::detachEmbeddedSamplerSlice(uint32_t entryIndex) {
	if (!_descriptorBufferState || entryIndex == ~0u) { return; }
	MVKEmbeddedSamplerSlice* detached = nullptr;
	{
		lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
		if (entryIndex < _descriptorBufferState->embeddedEntries.size()) {
			detached = _descriptorBufferState->embeddedEntries[entryIndex];
			_descriptorBufferState->embeddedEntries[entryIndex] = nullptr;
			_descriptorBufferState->embeddedFreeIndices.push_back(entryIndex);
		}
	}
	if (detached) { detached->release(); }
}

void MVKDevice::reclaimEmbeddedSamplerSlice(MVKEmbeddedSamplerSlice* slice) {
	if (!slice) { return; }
	id<MTLDevice> mtlDev = slice->mtlDevice;
	slice->mtlDevice = nil;
	// Release retained MTLSamplerStates strictly outside embeddedSamplerLock.
	if (!slice->samplers.empty()) {
		id<MTLDevice> syncDev = mtlDev ? mtlDev : _physicalDevice->_mtlDevice;
		@synchronized (syncDev) {
			for (id<MTLSamplerState> s : slice->samplers) { [s release]; }
		}
		slice->samplers.clear();
	}
	if (_descriptorBufferState) {
		lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
		_descriptorBufferState->freeEmbeddedSlabRangeLocked(slice->slabIndex, slice->offset, slice->size);
	}
	if (mtlDev) { [mtlDev release]; }
	delete slice;
}

void MVKDevice::tearDownDescriptorBufferResources() {
	if (!_descriptorBufferState) { return; }
	MVKSmallVector<id<MTLTexture>, 4> leftoverIOSurfaces;
	{
		lock_guard<mutex> lock(_descriptorBufferState->ioSurfaceLock);
		auto& map = _descriptorBufferState->ioSurfaceMap;
		leftoverIOSurfaces.reserve(map.size());
		for (const auto& kv : map) {
			if (kv.second.mtlTexture) { leftoverIOSurfaces.push_back(kv.second.mtlTexture); }
		}
		map.clear();
		_descriptorBufferState->ioSurfaceByImage.clear();
		_descriptorBufferState->activeIOSurfaceCount.store(0, std::memory_order_release);
		_descriptorBufferState->ioSurfaceGen.fetch_add(1, std::memory_order_release);
	}
	for (id<MTLTexture> tex : leftoverIOSurfaces) { [tex release]; }

	MVKSmallVector<id<MTLTexture>, 8> leftoverTexelViews;
	std::vector<MVKDBTexelAddrL2Slot> deadL2Slots;
	{
		std::lock_guard<MVKSharedMutex> lk(_descriptorBufferState->texelViewLock);
		_descriptorBufferState->bumpTexelBackingGenLocked();
		_descriptorBufferState->releaseTexelViewsByAddrLocked(deadL2Slots);
		_descriptorBufferState->stealAllTexelViewsLocked(leftoverTexelViews);
	}
	deadL2Slots.clear();
	deadL2Slots.shrink_to_fit();
	for (id<MTLTexture> tex : leftoverTexelViews) {
		getLiveResources().remove(tex);
		releaseResidencyAllocation(tex);
	}

	MVKSmallVector<MVKEmbeddedSamplerSlice*, 8> leftoverEmbeddedSlices;
	MVKSmallVector<id<MTLBuffer>, 4> leftoverEmbeddedSlabs;
	{
		lock_guard<mutex> lock(_descriptorBufferState->embeddedSamplerLock);
		for (MVKEmbeddedSamplerSlice*& entry : _descriptorBufferState->embeddedEntries) {
			if (entry) {
				leftoverEmbeddedSlices.push_back(entry);
				entry = nullptr;
			}
		}
		_descriptorBufferState->embeddedEntries.clear();
		_descriptorBufferState->embeddedFreeIndices.clear();
		for (auto& slab : _descriptorBufferState->embeddedSlabs) {
			if (slab.buffer) {
				leftoverEmbeddedSlabs.push_back(slab.buffer);
				slab.buffer = nil;
				slab.contents = nullptr;
			}
		}
		_descriptorBufferState->embeddedSlabs.clear();
	}
	for (MVKEmbeddedSamplerSlice* slice : leftoverEmbeddedSlices) {
		slice->releaseDetachedAfterDeviceTeardown();
	}
	for (id<MTLBuffer> slabBuf : leftoverEmbeddedSlabs) {
		removeResidency(slabBuf);
		[slabBuf release];
	}
}

MVKImage* MVKDevice::addImage(MVKImage* mvkImg) {
	if ( !mvkImg ) { return mvkImg; }

	lock_guard<mutex> lock(_rezLock);
	for (auto& mb : mvkImg->_memoryBindings) {
		_resources.push_back(mb);
	}
	return mvkImg;
}

MVKImage* MVKDevice::removeImage(MVKImage* mvkImg) {
	if ( !mvkImg ) { return mvkImg; }

	lock_guard<mutex> lock(_rezLock);
	for (auto& mb : mvkImg->_memoryBindings) {
		mvkRemoveFirstOccurance(_resources, mb);
	}
	return mvkImg;
}

void MVKDevice::addSemaphore(MVKSemaphoreImpl* sem4) {
	lock_guard<mutex> lock(_sem4Lock);
	if (getConfigurationResult() != VK_SUCCESS) {
		sem4->releaseAll();
		return;
	}
	_awaitingSemaphores.push_back(sem4);
}

void MVKDevice::removeSemaphore(MVKSemaphoreImpl* sem4) {
	lock_guard<mutex> lock(_sem4Lock);
	mvkRemoveFirstOccurance(_awaitingSemaphores, sem4);
}

size_t MVKDevice::getAwaitingSemaphoreCount() {
	lock_guard<mutex> lock(_sem4Lock);
	return _awaitingSemaphores.size();
}

void MVKDevice::addTimelineSemaphore(MVKTimelineSemaphore* sem4, uint64_t value) {
	lock_guard<mutex> lock(_sem4Lock);
	_awaitingTimelineSem4s.emplace_back(sem4, value);
}

void MVKDevice::removeTimelineSemaphore(MVKTimelineSemaphore* sem4, uint64_t value) {
	lock_guard<mutex> lock(_sem4Lock);
	mvkRemoveFirstOccurance(_awaitingTimelineSem4s, make_pair(sem4, value));
}

void MVKDevice::applyMemoryBarrier(MVKPipelineBarrier& barrier,
								   MVKCommandEncoder* cmdEncoder,
								   MVKCommandUse cmdUse) {
	if (!mvkIsAnyFlagEnabled(barrier.dstStageMask, VK_PIPELINE_STAGE_HOST_BIT) ||
		!mvkIsAnyFlagEnabled(barrier.dstAccessMask, VK_ACCESS_HOST_READ_BIT) ) { return; }
	lock_guard<mutex> lock(_rezLock);
	for (auto& rez : _resources) {
		rez->applyMemoryBarrier(barrier, cmdEncoder, cmdUse);
	}
}

void MVKDevice::updateActivityPerformance(MVKPerformanceTracker& activity, double currentValue) {
	bool shouldLogImmediate = false;
	MVKActivityPerformanceValueType valType = MVKActivityPerformanceValueTypeDuration;
	const char* desc = nullptr;
	MVKPerformanceTracker activitySnap = {};
	{
		lock_guard<mutex> lock(_perfLock);

		activity.previous = activity.latest;
		activity.latest = currentValue;
		activity.minimum = ((activity.minimum == 0.0)
									? currentValue :
									min(currentValue, activity.minimum));
		activity.maximum = max(currentValue, activity.maximum);
		double total = (activity.average * activity.count++) + currentValue;
		activity.average = total / activity.count;

		shouldLogImmediate = _isPerformanceTracking &&
							 (getMVKConfig().activityPerformanceLoggingStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_IMMEDIATE);
		if (shouldLogImmediate) {
			valType = getActivityPerformanceValueType(activity, _performanceStats);
			desc = getActivityPerformanceDescription(activity, _performanceStats);
			activitySnap = activity;
		}
	}
	if (shouldLogImmediate) {
		if (valType == MVKActivityPerformanceValueTypeByteCount) {
			MVKLogInfo("%s avg: %5llu MB, latest: %5llu MB, prev: %5llu MB, min: %5llu MB, max: %5llu MB, count: %d",
					   desc,
					   uint64_t(activitySnap.average) / KIBI,
					   uint64_t(activitySnap.latest) / KIBI,
					   uint64_t(activitySnap.previous) / KIBI,
					   uint64_t(activitySnap.minimum) / KIBI,
					   uint64_t(activitySnap.maximum) / KIBI,
					   activitySnap.count);
		} else {
			MVKLogInfo("%s performance avg: %.3f ms, latest: %.3f ms, prev: %.3f ms, min: %.3f ms, max: %.3f ms, count: %d",
					   desc,
					   activitySnap.average,
					   activitySnap.latest,
					   activitySnap.previous,
					   activitySnap.minimum,
					   activitySnap.maximum,
					   activitySnap.count);
		}
	}
}

void MVKDevice::logActivityInline(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats) {
	if (getActivityPerformanceValueType(activity, _performanceStats) == MVKActivityPerformanceValueTypeByteCount) {
		logActivityByteCount(activity, _performanceStats, true);
	} else {
		logActivityDuration(activity, _performanceStats, true);
	}
}
void MVKDevice::logActivityDuration(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats, bool isInline) {
	const char* fmt = (isInline
					   ? "%s performance avg: %.3f ms, latest: %.3f ms, prev: %.3f ms, min: %.3f ms, max: %.3f ms, count: %d"
					   : "  %-45s avg: %.3f ms, latest: %.3f ms, prev: %.3f ms, min: %.3f ms, max: %.3f ms, count: %d");
	MVKLogInfo(fmt,
			   getActivityPerformanceDescription(activity, perfStats),
			   activity.average,
			   activity.latest,
			   activity.previous,
			   activity.minimum,
			   activity.maximum,
			   activity.count);
}

void MVKDevice::logActivityByteCount(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats, bool isInline) {
	const char* fmt = (isInline
					   ? "%s avg: %5llu MB, latest: %5llu MB, prev: %5llu MB, min: %5llu MB, max: %5llu MB, count: %d"
					   : "  %-45s avg: %5llu MB, latest: %5llu MB, prev: %5llu MB, min: %5llu MB, max: %5llu MB, count: %d");
	MVKLogInfo(fmt,
			   getActivityPerformanceDescription(activity, perfStats),
			   uint64_t(activity.average) / KIBI,
			   uint64_t(activity.latest) / KIBI,
			   uint64_t(activity.previous) / KIBI,
			   uint64_t(activity.minimum) / KIBI,
			   uint64_t(activity.maximum) / KIBI,
			   activity.count);
}

void MVKDevice::logPerformanceSummary() {

	// Get a copy to minimize time under lock
	MVKPerformanceStatistics perfStats;
	getPerformanceStatistics(&perfStats);

#define logDuration(s)   logActivityDuration(perfStats.s, perfStats)
#define logByteCount(s)  logActivityByteCount(perfStats.s, perfStats)

	logDuration(queue.frameInterval);
	logDuration(queue.retrieveMTLCommandBuffer);
	logDuration(queue.commandBufferEncoding);
	logDuration(queue.submitCommandBuffers);
	logDuration(queue.mtlCommandBufferExecution);
	logDuration(queue.retrieveCAMetalDrawable);
	logDuration(queue.presentSwapchains);
	logDuration(shaderCompilation.hashShaderCode);
	logDuration(shaderCompilation.spirvToMSL);
	logDuration(shaderCompilation.mslCompile);
	logDuration(shaderCompilation.mslLoad);
	logDuration(shaderCompilation.mslCompress);
	logDuration(shaderCompilation.mslDecompress);
	logDuration(shaderCompilation.shaderLibraryFromCache);
	logDuration(shaderCompilation.functionRetrieval);
	logDuration(shaderCompilation.functionSpecialization);
	logDuration(shaderCompilation.pipelineCompile);
	logDuration(pipelineCache.sizePipelineCache);
	logDuration(pipelineCache.readPipelineCache);
	logDuration(pipelineCache.writePipelineCache);
	logByteCount(device.gpuMemoryAllocated);
	logDuration(device.commandPoolReleasingResets);
	logDuration(device.mtlCommandBufferGPUExecution);
#undef logDuration
#undef logByteCount
}

const char* MVKDevice::getActivityPerformanceDescription(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats) {
#define ifActivityReturnName(s, n)  if (&activity == &perfStats.s) return n
	ifActivityReturnName(shaderCompilation.hashShaderCode,         "Hash shader SPIR-V code");
	ifActivityReturnName(shaderCompilation.spirvToMSL,             "Convert SPIR-V to MSL source code");
	ifActivityReturnName(shaderCompilation.mslCompile,             "Compile MSL into a MTLLibrary");
	ifActivityReturnName(shaderCompilation.mslLoad,                "Load pre-compiled MSL into a MTLLibrary");
	ifActivityReturnName(shaderCompilation.mslCompress,            "Compress MSL after compiling a MTLLibrary");
	ifActivityReturnName(shaderCompilation.mslDecompress,          "Decompress MSL for pipeline cache write");
	ifActivityReturnName(shaderCompilation.shaderLibraryFromCache, "Retrieve shader library from the cache");
	ifActivityReturnName(shaderCompilation.functionRetrieval,      "Retrieve a MTLFunction from a MTLLibrary");
	ifActivityReturnName(shaderCompilation.functionSpecialization, "Specialize a retrieved MTLFunction");
	ifActivityReturnName(shaderCompilation.pipelineCompile,        "Compile MTLFunctions into a pipeline");
	ifActivityReturnName(pipelineCache.sizePipelineCache,          "Calculate pipeline cache size");
	ifActivityReturnName(pipelineCache.readPipelineCache,          "Read MSL from pipeline cache");
	ifActivityReturnName(pipelineCache.writePipelineCache,         "Write MSL to pipeline cache");
	ifActivityReturnName(queue.retrieveMTLCommandBuffer,           "Retrieve a MTLCommandBuffer");
	ifActivityReturnName(queue.commandBufferEncoding,              "Encode VkCommandBuffer to MTLCommandBuffer");
	ifActivityReturnName(queue.submitCommandBuffers,               "vkQueueSubmit() encoding to MTLCommandBuffers");
	ifActivityReturnName(queue.mtlCommandBufferExecution,          "Execute a MTLCommandBuffer on GPU");
	ifActivityReturnName(queue.retrieveCAMetalDrawable,            "Retrieve a CAMetalDrawable");
	ifActivityReturnName(queue.presentSwapchains,                  "Present swapchains in on GPU");
	ifActivityReturnName(queue.frameInterval,                      "Frame interval");
	ifActivityReturnName(device.gpuMemoryAllocated,                "GPU memory allocated");
	ifActivityReturnName(device.commandPoolReleasingResets,        "vkResetCommandPool(RELEASE_RESOURCES)");
	ifActivityReturnName(device.mtlCommandBufferGPUExecution,      "MTLCommandBuffer GPU execution span");
	return                                                         "Unknown performance activity";
#undef ifActivityReturnName
}

MVKActivityPerformanceValueType MVKDevice::getActivityPerformanceValueType(MVKPerformanceTracker& activity, MVKPerformanceStatistics& perfStats) {
	if (&activity == &perfStats.device.gpuMemoryAllocated) return MVKActivityPerformanceValueTypeByteCount;
	return MVKActivityPerformanceValueTypeDuration;
}

void MVKDevice::getPerformanceStatistics(MVKPerformanceStatistics* pPerf) {
	if (_isPerformanceTracking) {
		updateActivityPerformance(_performanceStats.device.gpuMemoryAllocated,
								  double(_physicalDevice->getCurrentAllocatedSize() / KIBI));
	}
	lock_guard<mutex> lock(_perfLock);
    if (pPerf) { *pPerf = _performanceStats; }
}

VkResult MVKDevice::invalidateMappedMemoryRanges(uint32_t memRangeCount, const VkMappedMemoryRange* pMemRanges) {
	@autoreleasepool {
		VkResult rslt = VK_SUCCESS;
		MVKMTLBlitEncoder mvkBlitEnc;
		for (uint32_t i = 0; i < memRangeCount; i++) {
			const VkMappedMemoryRange* pMem = &pMemRanges[i];
			MVKDeviceMemory* mvkMem = (MVKDeviceMemory*)pMem->memory;
			VkResult r = mvkMem->pullFromDevice(pMem->offset, pMem->size, &mvkBlitEnc);
			if (rslt == VK_SUCCESS) { rslt = r; }
		}
		if (mvkBlitEnc.mtlBlitEncoder) { [mvkBlitEnc.mtlBlitEncoder endEncoding]; }
		if (mvkBlitEnc.mtlCmdBuffer) {
			[mvkBlitEnc.mtlCmdBuffer commit];
			[mvkBlitEnc.mtlCmdBuffer waitUntilCompleted];
		}
		return rslt;
	}
}

uint32_t MVKDevice::getMultiviewMetalPassCount(uint32_t viewMask) const {
	if ( !viewMask ) { return 0; }
	if ( !_physicalDevice->canUseInstancingForMultiview() ) {
		// If we can't use instanced drawing for this, we'll have to unroll the render pass.
		return __builtin_popcount(viewMask);
	}
	uint32_t mask = viewMask;
	uint32_t count;
	// Step through each clump until there are no more clumps. I'll know this has
	// happened when the mask becomes 0, since mvkGetNextViewMaskGroup() clears each group of bits
	// as it finds them, and returns the remainder of the mask.
	for (count = 0; mask != 0; ++count) {
		mask = mvkGetNextViewMaskGroup(mask, nullptr, nullptr);
	}
	return count;
}

uint32_t MVKDevice::getFirstViewIndexInMetalPass(uint32_t viewMask, uint32_t passIdx) const {
	if ( !viewMask ) { return 0; }
	assert(passIdx < getMultiviewMetalPassCount(viewMask));
	uint32_t mask = viewMask;
	uint32_t startView = 0, viewCount = 0;
	if ( !_physicalDevice->canUseInstancingForMultiview() ) {
		while (mask != 0) {
			mask = mvkGetNextViewMaskGroup(mask, &startView, &viewCount);
			while (passIdx-- > 0 && viewCount-- > 0) {
				startView++;
			}
		}
	} else {
		for (uint32_t i = 0; i <= passIdx; ++i) {
			mask = mvkGetNextViewMaskGroup(mask, &startView, nullptr);
		}
	}
	return startView;
}

uint32_t MVKDevice::getViewCountInMetalPass(uint32_t viewMask, uint32_t passIdx) const {
	if ( !viewMask ) { return 0; }
	assert(passIdx < getMultiviewMetalPassCount(viewMask));
	if ( !_physicalDevice->canUseInstancingForMultiview() ) {
		return 1;
	}
	uint32_t mask = viewMask;
	uint32_t viewCount = 0;
	for (uint32_t i = 0; i <= passIdx; ++i) {
		mask = mvkGetNextViewMaskGroup(mask, nullptr, &viewCount);
	}
	return viewCount;
}


#pragma mark Metal

uint32_t MVKDevice::getMetalBufferIndexForVertexAttributeBinding(uint32_t binding) {
	return ((_physicalDevice->_metalFeatures.maxPerStageBufferCount - 1) - binding);
}

VkDeviceSize MVKDevice::getVkFormatTexelBufferAlignment(VkFormat format, MVKBaseObject* mvkObj) {
	VkDeviceSize deviceAlignment = 0;
	id<MTLDevice> mtlDev = _physicalDevice->_mtlDevice;
	MVKPixelFormats* mvkPixFmts = &_physicalDevice->_pixelFormats;

	MTLPixelFormat mtlPixFmt = mvkPixFmts->getMTLPixelFormat(format);
	if (mvkPixFmts->getChromaSubsamplingPlaneCount(format) >= 2) {
		// Use plane 1 to get the alignment requirements. In a 2-plane format, this will
		// typically have stricter alignment requirements due to it being a 2-component format.
		mtlPixFmt = mvkPixFmts->getChromaSubsamplingPlaneMTLPixelFormat(format, 1);
	}
	if (mtlPixFmt) {
		deviceAlignment = [mtlDev minimumTextureBufferAlignmentForPixelFormat: mtlPixFmt];
	}

	return deviceAlignment ? deviceAlignment : _physicalDevice->_properties.limits.minTexelBufferOffsetAlignment;
}

MVKVisibilityBuffer MVKDevice::getVisibilityBuffer() {
	std::lock_guard<std::mutex> guard(_vizLock);
	if (_visibilityBuffers.empty())
		return MVKVisibilityBuffer(_physicalDevice->_mtlDevice, _physicalDevice->_metalFeatures.maxQueryBufferSize, _visibilityBufferCount++);
	MVKVisibilityBuffer res = std::move(_visibilityBuffers.back());
	_visibilityBuffers.pop_back();
	return res;
}

void MVKDevice::returnVisibilityBuffer(MVKVisibilityBuffer&& buffer) {
	assert(buffer.buffer());
	std::lock_guard<std::mutex> guard(_vizLock);
	_visibilityBuffers.emplace_back(std::move(buffer));
}

id<MTLSamplerState> MVKDevice::getDefaultMTLSamplerState() {
	if ( !_defaultMTLSamplerState ) {

		// Lock and check again in case another thread has created the sampler.
		lock_guard<mutex> lock(_rezLock);
		if ( !_defaultMTLSamplerState ) {
			@autoreleasepool {
				MTLSamplerDescriptor* mtlSampDesc = [[MTLSamplerDescriptor new] autorelease];
				mtlSampDesc.supportArgumentBuffers = _physicalDevice->_isUsingMetalArgumentBuffers;
				_defaultMTLSamplerState = [_physicalDevice->_mtlDevice newSamplerStateWithDescriptor: mtlSampDesc];	// retained
			}
		}
	}
	return _defaultMTLSamplerState;
}

id<MTLBuffer> MVKDevice::getDummyBlitMTLBuffer() {
	if ( !_dummyBlitMTLBuffer ) {
		bool refused = false;
		{
			// Lock and check again in case another thread has created the buffer.
			lock_guard<mutex> lock(_rezLock);
			if ( !_dummyBlitMTLBuffer ) {
				@autoreleasepool {
					_dummyBlitMTLBuffer = [_physicalDevice->_mtlDevice newBufferWithLength: 1 options: MTLResourceStorageModePrivate];
				}
				refused = !_dummyBlitMTLBuffer;
			}
		}
		// Three callers bind this straight into acceleration-structure descriptors; a nil there is a
		// Metal validation error, not a crash in this code, but it must be REPORTED — after the
		// unlock, never under _rezLock.
		if (refused) { reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the 1-byte dummy blit buffer."); }
	}
	return _dummyBlitMTLBuffer;
}

// Test-only: MVK_AS_TEST_NULL_RANGE_ALIAS_FIRST, armed by the caller. Writes
// one top-level structure's Metal resource ID over the null range's zero, so every "null"
// acceleration-structure descriptor on this device traces THAT structure and the null-descriptor
// gates read a hit where the contract says miss. The exchange makes the first caller win, so the
// structure aliased is the first one a probe builds; the range's zero table words then give the
// hit instance-SBT offset 0. A plain host store into Shared memory that no command buffer is
// reading yet — the probes build their structures before they trace.
#if MVK_ENABLE_TEST_KNOBS
void MVKDevice::aliasNullAccelerationStructureRangeForTest(uint64_t mtlResourceID) {
	if ( !_nullASRangeMTLBuffer || _nullASRangeAliased.exchange(true) ) { return; }
	// Not the publish-before-init shape `nilguards` sweeps for: the range was zeroed through a
	// local and published in the constructor; this is a deliberate later overwrite of one word.
	uint8_t* header = (uint8_t*)_nullASRangeMTLBuffer.contents;
	memcpy(header, &mtlResourceID, sizeof(mtlResourceID));
}
#endif

// the zero vertex buffer a null vertex-buffer binding is bound to.
// Storage mode SHARED and an explicit memset, not Private: Metal does not promise a new buffer's
// contents, and "reads return zero" is the whole point of this allocation.  256 bytes is plenty —
// per tests arm V a fetch past the end reads zero too, so the length only
// has to be legal, not large.  Reported the same way the dummy blit buffer is, and for the same
// reason: the failure is a Metal validation error at draw time, not a crash here —
// the report happens after the unlock).
id<MTLBuffer> MVKDevice::getNullVertexMTLBuffer() {
	if ( !_nullVertexMTLBuffer ) {
		bool refused = false;
		{
			lock_guard<mutex> lock(_rezLock);
			if ( !_nullVertexMTLBuffer ) {
				@autoreleasepool {
					// ⚠ BUILD INTO A LOCAL AND PUBLISH LAST (end-of-session review R1). The outer
					// test above runs WITHOUT _rezLock, so the instant this member is non-nil a
					// second thread can return it from that test and bind it to a draw. Assigning
					// the member BEFORE the memset published a buffer whose contents were not yet
					// zero — the one property this allocation exists to have. Metal does not
					// promise a new buffer's contents, so nothing else makes them zero.
					// The nil-guard gate's `publish` arm asserts the shape: no `.contents` write
					// may go through the member itself. Keep the memset on the local.
					id<MTLBuffer> nullVtxBuf = [_physicalDevice->_mtlDevice newBufferWithLength: 256
																						options: MTLResourceStorageModeShared];
					if (nullVtxBuf) { memset(nullVtxBuf.contents, 0, 256); }
					_nullVertexMTLBuffer = nullVtxBuf;
				}
				refused = !_nullVertexMTLBuffer;
			}
		}
		if (refused) { reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the 256-byte zero vertex buffer."); }
	}
	return _nullVertexMTLBuffer;
}

static NSString* const _MVKRTPatchHitSBTHandlesShaderSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct spvRTFnHandlePair {
    ulong plainID;
    ulong loweredID;
};

struct spvRTPatchSBTParams {
    ulong srcSBTAddress;
    ulong sbtSize;
    ulong sbtStride;
    uint pairCount;
    uint pad;
};

struct spvRTPatchSBTIndirect2Params {
    ulong srcCmd2Address;
    ulong shadowSBTAddress;
    ulong shadowSBTMaxBytes;
    uint pairCount;
    uint pad;
};

static inline ulong spvTranslateRTFnHandle(ulong h, constant spvRTFnHandlePair* pairs, uint pairCount) {
    if (h == 0ul) { return 0ul; }
    for (uint i = 0u; i < pairCount; i++) {
        if (pairs[i].plainID == h) { return pairs[i].loweredID; }
    }
    return h;
}

static inline void spvCopyAndPatchHitSBT(device uchar* dstBytes,
                                         ulong srcSBTAddress,
                                         ulong sbtSize,
                                         ulong sbtStride,
                                         constant spvRTFnHandlePair* pairs,
                                         uint pairCount,
                                         uint tid,
                                         uint gridThreads) {
    if (srcSBTAddress == 0ul || sbtSize == 0ul) { return; }
    device const uchar* srcBytes = reinterpret_cast<device const uchar*>(srcSBTAddress);
    if ((srcSBTAddress & 7ul) != 0ul) {
        if (tid == 0u) {
            for (ulong b = 0ul; b < sbtSize; b++) { dstBytes[b] = srcBytes[b]; }
        }
        return;
    }
    ulong fullWords = sbtSize >> 3;
    device ulong* dstWords = reinterpret_cast<device ulong*>(dstBytes);
    device const ulong* srcWords = reinterpret_cast<device const ulong*>(srcBytes);
    bool canTranslate = (sbtSize >= 32ul && (sbtStride == 0ul || (sbtStride >= 32ul && (sbtStride & 7ul) == 0ul)));
    for (ulong w = tid; w < fullWords; w += gridThreads) {
        ulong val = srcWords[w];
        if (canTranslate && val != 0ul) {
            ulong byteOff = w << 3;
            ulong inRec = (sbtStride == 0ul) ? byteOff : (byteOff % sbtStride);
            if ((inRec == 0ul || inRec == 8ul) && (byteOff - inRec + 32ul <= sbtSize)) {
                ulong recBaseWord = (byteOff - inRec) >> 3;
                device const uint* hdr = reinterpret_cast<device const uint*>(&srcWords[recBaseWord]);
                if ((hdr[4] | hdr[5] | hdr[6] | hdr[7]) != 0u) {
                    val = spvTranslateRTFnHandle(val, pairs, pairCount);
                }
            }
        }
        dstWords[w] = val;
    }
    if (tid == 0u) {
        for (ulong b = (fullWords << 3); b < sbtSize; b++) {
            dstBytes[b] = srcBytes[b];
        }
    }
}

kernel void spvPatchRTHitSBTHandles(device uchar* dstSBT [[buffer(0)]],
                                    constant spvRTPatchSBTParams& p [[buffer(1)]],
                                    constant spvRTFnHandlePair* pairs [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]],
                                    uint gridThreads [[threads_per_grid]]) {
    spvCopyAndPatchHitSBT(dstSBT, p.srcSBTAddress, p.sbtSize, p.sbtStride, pairs, p.pairCount, tid, gridThreads);
}

inline ulong spvLoadU64FromU32Words(device const uint* words, uint qwordIdx) {
    return static_cast<ulong>(words[qwordIdx * 2u]) |
           (static_cast<ulong>(words[qwordIdx * 2u + 1u]) << 32);
}

kernel void spvPatchRTHitSBTHandlesIndirect2(device ulong* dstCmd2 [[buffer(0)]],
                                             device uchar* dstSBT [[buffer(1)]],
                                             constant spvRTPatchSBTIndirect2Params& p [[buffer(2)]],
                                             constant spvRTFnHandlePair* pairs [[buffer(3)]],
                                             uint tid [[thread_position_in_grid]],
                                             uint gridThreads [[threads_per_grid]]) {
    device const uint* srcCmd2 = reinterpret_cast<device const uint*>(p.srcCmd2Address);
    ulong srcHitAddr = spvLoadU64FromU32Words(srcCmd2, 5u);
    ulong srcHitSize = spvLoadU64FromU32Words(srcCmd2, 6u);
    ulong srcHitStride = spvLoadU64FromU32Words(srcCmd2, 7u);
    bool redirect = (srcHitAddr != 0ul && srcHitSize >= 32ul && (srcHitStride == 0ul || srcHitStride >= 32ul) && srcHitSize <= p.shadowSBTMaxBytes);
    if (tid == 0u) {
        for (uint i = 0u; i < 11u; i++) {
            dstCmd2[i] = spvLoadU64FromU32Words(srcCmd2, i);
        }
        if (redirect) {
            dstCmd2[5] = p.shadowSBTAddress;
        } else if (srcHitAddr != 0ul && srcHitSize > p.shadowSBTMaxBytes) {
            dstCmd2[5] = 0ul;
            dstCmd2[6] = 0ul;
        }
        device const uint* srcLaunch = srcCmd2 + 22u;
        device uint* dstLaunch = reinterpret_cast<device uint*>(dstCmd2 + 11);
        dstLaunch[0] = srcLaunch[0];
        dstLaunch[1] = srcLaunch[1];
        dstLaunch[2] = srcLaunch[2];
        dstLaunch[3] = 0u;
    }
    if (redirect) {
        spvCopyAndPatchHitSBT(dstSBT, srcHitAddr, srcHitSize, srcHitStride, pairs, p.pairCount, tid, gridThreads);
    }
}

struct spvRTCompactIFBParams {
    ulong srcSBTAddress;
    ulong sbtSize;
    ulong sbtStride;
    ulong minStride;
    uint maxRecords;
    uint bankStrideQwords;
};

struct spvRTCompactIFBIndirect2Params {
    ulong srcCmd2Address;
    ulong minStride;
    uint maxRecords;
    uint bankStrideQwords;
};

static inline void spvCompactHitSBTRecordsPlanar(device ulong* dstCompact,
                                                 ulong srcSBTAddress,
                                                 ulong sbtSize,
                                                 ulong sbtStride,
                                                 ulong minStride,
                                                 uint maxRecords,
                                                 uint bankStrideQwords,
                                                 uint tid,
                                                 uint gridThreads) {
    if (srcSBTAddress == 0ul || sbtSize < 32ul || maxRecords == 0u) { return; }
    bool zeroStride = (minStride <= 32ul) && (sbtStride == 0ul);
    if (!zeroStride && (sbtStride < minStride || sbtStride == 0ul)) { return; }
    ulong recCount = zeroStride ? 1ul : min(((sbtSize - 32ul) / sbtStride) + 1ul, (ulong)maxRecords);
    ulong bankQwords = (ulong)bankStrideQwords;
    if ((srcSBTAddress & 7ul) == 0ul && (sbtStride & 7ul) == 0ul) {
        if (bankQwords == 0ul) {
            for (ulong r = tid; r < recCount; r += gridThreads) {
                dstCompact[r] = *reinterpret_cast<device const ulong*>(srcSBTAddress + r * sbtStride);
            }
        } else {
            for (ulong r = tid; r < recCount; r += gridThreads) {
                device const ulong* rec = reinterpret_cast<device const ulong*>(srcSBTAddress + r * sbtStride);
                dstCompact[r] = rec[0];
                dstCompact[bankQwords + r] = rec[1];
            }
        }
        return;
    }
    for (ulong r = tid; r < recCount; r += gridThreads) {
        device const uchar* recBytes = reinterpret_cast<device const uchar*>(srcSBTAddress + r * sbtStride);
        ulong h0 = 0ul;
        for (uint b = 0u; b < 8u; b++) {
            h0 |= (ulong)recBytes[b] << (b * 8u);
        }
        dstCompact[r] = h0;
        if (bankQwords != 0ul) {
            ulong h1 = 0ul;
            for (uint b = 0u; b < 8u; b++) {
                h1 |= (ulong)recBytes[8u + b] << (b * 8u);
            }
            dstCompact[bankQwords + r] = h1;
        }
    }
}

kernel void spvCompactRTHitSBTIFB(device ulong* dstCompact [[buffer(0)]],
                                  constant spvRTCompactIFBParams& p [[buffer(1)]],
                                  uint tid [[thread_position_in_grid]],
                                  uint gridThreads [[threads_per_grid]]) {
    spvCompactHitSBTRecordsPlanar(dstCompact, p.srcSBTAddress, p.sbtSize, p.sbtStride,
                                  p.minStride, p.maxRecords, p.bankStrideQwords, tid, gridThreads);
}

kernel void spvCompactRTHitSBTIFBIndirect2(device ulong* dstCompact [[buffer(0)]],
                                           constant spvRTCompactIFBIndirect2Params& p [[buffer(1)]],
                                           uint tid [[thread_position_in_grid]],
                                           uint gridThreads [[threads_per_grid]]) {
    device const uint* srcCmd2 = reinterpret_cast<device const uint*>(p.srcCmd2Address);
    spvCompactHitSBTRecordsPlanar(dstCompact,
                                  spvLoadU64FromU32Words(srcCmd2, 5u),
                                  spvLoadU64FromU32Words(srcCmd2, 6u),
                                  spvLoadU64FromU32Words(srcCmd2, 7u),
                                  p.minStride, p.maxRecords, p.bankStrideQwords, tid, gridThreads);
}
)MSL";

id<MTLComputePipelineState> MVKDevice::getRTUtilityMTLComputePipelineState(id<MTLComputePipelineState>& slot,
																			 NSString* fnName,
																			 const char* errLabel) {
	id<MTLComputePipelineState> cps = nil;
	std::string errMsg;
	long errCode = 0;
	bool failed = false;
	{
		lock_guard<mutex> lock(_rtPatchHitSBTLock);
		if (!slot) {
			@autoreleasepool {
				NSError* err = nil;
				id<MTLLibrary> lib = [_physicalDevice->getMTLDevice() newLibraryWithSource: _MVKRTPatchHitSBTHandlesShaderSource
																				   options: getMTLCompileOptions()
																					 error: &err];
				if (lib && !err) {
					id<MTLFunction> fn = [lib newFunctionWithName: fnName];
					if (fn) {
						slot = [_physicalDevice->getMTLDevice() newComputePipelineStateWithFunction: fn error: &err];
						[fn release];
					}
				}
				[lib release];
				if (!slot) {
					failed = true;
					errCode = err ? (long)err.code : 0;
					if (err && err.localizedDescription) { errMsg = err.localizedDescription.UTF8String; }
				}
			}
		}
		cps = slot;
	}
	if (failed) {
		reportError(VK_ERROR_INITIALIZATION_FAILED,
					"Could not compile %s (Error code %li): %s",
					errLabel, errCode, errMsg.empty() ? "unknown" : errMsg.c_str());
	}
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getRTPatchHitSBTHandlesMTLComputePipelineState(bool indirect2) {
	return getRTUtilityMTLComputePipelineState(
		indirect2 ? _rtPatchHitSBTHandlesIndirect2MTLComputePipelineState : _rtPatchHitSBTHandlesMTLComputePipelineState,
		indirect2 ? @"spvPatchRTHitSBTHandlesIndirect2" : @"spvPatchRTHitSBTHandles",
		"ray tracing SBT handle translation kernel");
}

id<MTLComputePipelineState> MVKDevice::getRTCompactHitSBTIFBMTLComputePipelineState(bool indirect2) {
	return getRTUtilityMTLComputePipelineState(
		indirect2 ? _rtCompactHitSBTIFBIndirect2MTLComputePipelineState : _rtCompactHitSBTIFBMTLComputePipelineState,
		indirect2 ? @"spvCompactRTHitSBTIFBIndirect2" : @"spvCompactRTHitSBTIFB",
		"ray tracing IFB compaction kernel");
}

id<MTLComputePipelineState> MVKDevice::getCmdTraceRaysConvertDispatchMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_traceRaysConvertMTLComputePipelineState ) {
		_traceRaysConvertMTLComputePipelineState =
			_commandResourceFactory->newCmdTraceRaysConvertDispatchMTLComputePipelineState(owner);	// retained
	}
	auto cps = _traceRaysConvertMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructConvertMTLComputePipelineState ) {
		_accStructConvertMTLComputePipelineState =
			_commandResourceFactory->newCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructConvertMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructConditionAABBsMTLComputePipelineState ) {
		_accStructConditionAABBsMTLComputePipelineState =
			_commandResourceFactory->newCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructConditionAABBsMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructTransposeTransformMTLComputePipelineState ) {
		_accStructTransposeTransformMTLComputePipelineState =
			_commandResourceFactory->newCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructTransposeTransformMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructCopyVerticesMTLComputePipelineState ) {
		_accStructCopyVerticesMTLComputePipelineState =
			_commandResourceFactory->newCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructCopyVerticesMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdCopyAccelerationStructureHeaderMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructCopyHeaderMTLComputePipelineState ) {
		_accStructCopyHeaderMTLComputePipelineState =
			_commandResourceFactory->newCmdCopyAccelerationStructureHeaderMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructCopyHeaderMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdSerializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructSerializeMTLComputePipelineState ) {
		_accStructSerializeMTLComputePipelineState =
			_commandResourceFactory->newCmdSerializeAccelerationStructureMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructSerializeMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdDeserializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructDeserializeMTLComputePipelineState ) {
		_accStructDeserializeMTLComputePipelineState =
			_commandResourceFactory->newCmdDeserializeAccelerationStructureMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructDeserializeMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructSerializedSizeMTLComputePipelineState ) {
		_accStructSerializedSizeMTLComputePipelineState =
			_commandResourceFactory->newCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructSerializedSizeMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

id<MTLComputePipelineState> MVKDevice::getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	os_unfair_lock_lock(&_convertPSOLock);
	if ( !_accStructFloorCompactedSizeMTLComputePipelineState ) {
		_accStructFloorCompactedSizeMTLComputePipelineState =
			_commandResourceFactory->newCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(owner);	// retained
	}
	auto cps = _accStructFloorCompactedSizeMTLComputePipelineState;
	os_unfair_lock_unlock(&_convertPSOLock);
	return cps;
}

MTLCompileOptions* MVKDevice::getMTLCompileOptions(uint32_t fpFastMathFlags,
												   bool preserveInvariance) {
	MTLCompileOptions* mtlCompOpt = [MTLCompileOptions new];
	mtlCompOpt.languageVersion = _physicalDevice->_metalFeatures.mslVersionEnum;

	switch (getMVKConfig().fastMathEnabled) {
		case MVK_CONFIG_FAST_MATH_ALWAYS:
			fpFastMathFlags = mvk::kSPIRVFPFastMathModesSupported;
			break;
		case MVK_CONFIG_FAST_MATH_NEVER:
			fpFastMathFlags = spv::FPFastMathModeMaskNone;
			break;
		default:
			break;
	}

#if MVK_XCODE_16
	// Match Metal FP options as closely as possible to SPIR-V FPFastMathModeMask flags.
	// TODO: Some MSL functions have different behavour than Vulkan and could probably been overwritten
	// during shader compilation. For example, MSL fract() doesn't handle Inf->NaN like Vulkan.
	if ([mtlCompOpt respondsToSelector: @selector(mathMode)]) {
		MTLMathMode mtlMathMode = MTLMathModeSafe;
		MTLMathFloatingPointFunctions mtlFPFuncs = MTLMathFloatingPointFunctionsPrecise;
		if (mvkAreAllFlagsEnabled(fpFastMathFlags, (spv::FPFastMathModeNSZMask | spv::FPFastMathModeAllowRecipMask |
													spv::FPFastMathModeAllowReassocMask | spv::FPFastMathModeAllowContractMask))) {
			mtlMathMode = MTLMathModeRelaxed;
			if (mvkAreAllFlagsEnabled(fpFastMathFlags, (spv::FPFastMathModeNotNaNMask | spv::FPFastMathModeNotInfMask))) {
				mtlMathMode = MTLMathModeFast;
				mtlFPFuncs = MTLMathFloatingPointFunctionsFast;
			}
		}
		mtlCompOpt.mathMode = mtlMathMode;
		mtlCompOpt.mathFloatingPointFunctions = mtlFPFuncs;
	} else
#endif
	{
		mtlCompOpt.fastMathEnabled = mvkAreAllFlagsEnabled(fpFastMathFlags, mvk::kSPIRVFPFastMathModesSupported);
	}

	if ([mtlCompOpt respondsToSelector: @selector(optimizationLevel)]) {
		mtlCompOpt.optimizationLevel = MTLLibraryOptimizationLevelDefault;
	}

	mtlCompOpt.preserveInvariance = preserveInvariance;
	return [mtlCompOpt autorelease];
}

// Can't use prefilled Metal command buffers if any of the resource descriptors can be updated after binding,
// or if placement-sparse aliasing is enabled (prefilled CBs have no active submission for alias CB splits).
bool MVKDevice::shouldPrefillMTLCommandBuffers() {
	return (getMVKConfig().prefillMetalCommandBuffers &&
			!hasConfirmedMetalFXSentinel() &&
			!(_enabledFeatures.sparseResidencyAliased && _physicalDevice->getMetalFeatures()->placementSparse) &&
			!(_enabledDescriptorIndexingFeatures.descriptorBindingUniformBufferUpdateAfterBind ||
			  _enabledDescriptorIndexingFeatures.descriptorBindingSampledImageUpdateAfterBind ||
			  _enabledDescriptorIndexingFeatures.descriptorBindingStorageImageUpdateAfterBind ||
			  _enabledDescriptorIndexingFeatures.descriptorBindingStorageBufferUpdateAfterBind ||
			  _enabledDescriptorIndexingFeatures.descriptorBindingUniformTexelBufferUpdateAfterBind ||
			  _enabledDescriptorIndexingFeatures.descriptorBindingStorageTexelBufferUpdateAfterBind ||
			  _enabledInlineUniformBlockFeatures.descriptorBindingInlineUniformBlockUpdateAfterBind));
}

#pragma mark -
#pragma mark Auto-GPU-capture delivery

// the environment override for the auto-GPU-capture scope and output path. Each
// device resolves getenv FIRST and its own getMVKConfig() second (see the constructor).
//
// Why this bypass exists. Two ON_DEMAND capture attempts ended with no
// /tmp/MoltenVKCapturePipe-* owned by the game, so the trigger had nothing to signal — while the
// environment demonstrably reached that same process (the Metal HUD showed "GPU Frame Capture
// Enabled", so MTL_CAPTURE_ENABLED arrived, and the getenv-based MVK_PRESENT_OBS_FILE wrote
// continuously) and the feature was demonstrably in the deployed dylib. Cold-launch stderr showed
// 5 "Created VkDevice" lines, 3 pipes created and ZERO pipe errors: ON_DEMAND was live for three
// devices in other processes and the branch simply was not entered for the target process. The
// root cause is still unknown — this routes the diagnostic around the uncertain read rather than
// blocking the capture leg on finding it, and makes the resolution self-reporting on stderr.
//
// ⚠ This is NOT the driver's old "getMVKConfig is empty in external loaders" story. MVKEnvironment.cpp
// documents that as a MISDIAGNOSIS of the string-holder aliasing bug, fixed
// and verified so config strings do not alias — and the deployed dylib
// post-dates that fix, so aliasing cannot explain either failed attempt. It is still worth taking
// the OUTPUT PATH from the environment: it is an MVK_CONFIG_MEMBER_STRING, the exact class that
// bug corrupted, and a capture leg sets three string variables at once, so a stillborn capture
// would otherwise have two candidate causes instead of one.
// The environment half only. The configuration half stays per-device (MVKDevice::getMVKConfig(),
// which is the instance's config, not necessarily the global one), so this override ADDS a
// channel rather than replacing one.
struct MVKAutoGPUCaptureEnvOverride {
	bool hasScope;
	MVKConfigAutoGPUCaptureScope scope;
	bool hasOutput;
	std::string outputPath;
};

static const MVKAutoGPUCaptureEnvOverride& mvkAutoGPUCaptureEnvOverride() {
	static const MVKAutoGPUCaptureEnvOverride capEnv = []() {
		MVKAutoGPUCaptureEnvOverride e = { false, MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_NONE, false, std::string() };

		const char* evScope = getenv("MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE");
		if (evScope && *evScope) {
			char* end = nullptr;
			long v = strtol(evScope, &end, 0);
			if (end != evScope && !*end &&
				v >= MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_NONE && v <= MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND) {
				e.hasScope = true;
				e.scope = (MVKConfigAutoGPUCaptureScope)v;
			} else {
				// Never half-apply: an unparsable value keeps the configured scope, and says so.
				MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_ERROR,
											 "MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE=\"%s\" is not a scope in [%d..%d]; keeping the configured scope.",
											 evScope, MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_NONE,
											 MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND);
			}
		}

		const char* evOutput = getenv("MVK_CONFIG_AUTO_GPU_CAPTURE_OUTPUT_FILE");
		if (evOutput && *evOutput) {
			e.hasOutput = true;
			e.outputPath = evOutput;
		}
		return e;
	}();
	return capEnv;
}

void MVKDevice::startAutoGPUCapture(MVKConfigAutoGPUCaptureScope autoGPUCaptureScope, id mtlCaptureObject) {

	if (_isCurrentlyAutoGPUCapturing || (_effectiveAutoGPUCaptureScope != autoGPUCaptureScope)) { return; }

	if (autoGPUCaptureScope == MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND && !readGPUCapturePipe()) return;

	_isCurrentlyAutoGPUCapturing = true;

	@autoreleasepool {
		MTLCaptureManager *captureMgr = [MTLCaptureManager sharedCaptureManager];

		MTLCaptureDescriptor *captureDesc = [[MTLCaptureDescriptor new] autorelease];
		captureDesc.captureObject = mtlCaptureObject;
		captureDesc.destination = MTLCaptureDestinationDeveloperTools;

		const char* filePath = _effectiveCaptureOutputPath.c_str();
		if (strlen(filePath)) {
			if ([captureMgr respondsToSelector: @selector(supportsDestination:)] &&
				[captureMgr supportsDestination: MTLCaptureDestinationGPUTraceDocument] ) {

				NSString* expandedFilePath = [[NSString stringWithUTF8String: filePath] stringByExpandingTildeInPath];
				MVKLogInfo("Capturing GPU trace to file %s.", expandedFilePath.UTF8String);

				captureDesc.destination = MTLCaptureDestinationGPUTraceDocument;
				captureDesc.outputURL = [NSURL fileURLWithPath: expandedFilePath];

			} else {
				reportError(VK_ERROR_FEATURE_NOT_PRESENT, "Capturing GPU traces to a file requires GPU capturing to be enabled. Falling back to Xcode GPU capture.");
			}
		} else {
			MVKLogInfo("Capturing GPU trace to Xcode.");
		}

		// Suppress deprecation warnings for startCaptureWithXXX: on MacCatalyst.
#		pragma clang diagnostic push
#		pragma clang diagnostic ignored "-Wdeprecated-declarations"
		if ([captureMgr respondsToSelector: @selector(startCaptureWithDescriptor:error:)] ) {
			NSError *err = nil;
			if ( ![captureMgr startCaptureWithDescriptor: captureDesc error: &err] ) {
				reportError(VK_ERROR_INITIALIZATION_FAILED, "Failed to automatically start GPU capture session (Error code %li): %s", (long)err.code, err.localizedDescription.UTF8String);
				// a start that FAILED is not a capture in progress. Left set, the flag
				// sends the next present into stopAutoGPUCapture -> [MTLCaptureManager stopCapture]
				// with nothing captured. macOS 26.6 tolerates that (verified
				// it: no crash, and a later byte is still consumed), so this is hardening, not a
				// fix for an observed defect — but the state was simply a lie, and a stricter
				// stopCapture on some other OS would turn it into a process death inside a
				// diagnostic path. The realistic way in is a leg that arms the capture scope and
				// omits MTL_CAPTURE_ENABLED.
				_isCurrentlyAutoGPUCapturing = false;
			}
		} else if ([mtlCaptureObject conformsToProtocol:@protocol(MTLCommandQueue)]) {
			[captureMgr startCaptureWithCommandQueue: mtlCaptureObject];
		} else if ([mtlCaptureObject conformsToProtocol:@protocol(MTLDevice)]) {
			[captureMgr startCaptureWithDevice: mtlCaptureObject];
		}
#		pragma clang diagnostic pop
	}
}

void MVKDevice::stopAutoGPUCapture(MVKConfigAutoGPUCaptureScope autoGPUCaptureScope) {
	if (_isCurrentlyAutoGPUCapturing && _effectiveAutoGPUCaptureScope == autoGPUCaptureScope) {
		if (autoGPUCaptureScope == MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND && readGPUCapturePipe()) return;
		[[MTLCaptureManager sharedCaptureManager] stopCapture];
		_isCurrentlyAutoGPUCapturing = false;
	}
}

void MVKDevice::getMetalObjects(VkExportMetalObjectsInfoEXT* pMetalObjectsInfo) {
	for (auto* next = (VkBaseOutStructure*)pMetalObjectsInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT: {
				auto* pDvcInfo = (VkExportMetalDeviceInfoEXT*)next;
				pDvcInfo->mtlDevice = _physicalDevice->_mtlDevice;
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT: {
				auto* pQInfo = (VkExportMetalCommandQueueInfoEXT*)next;
				MVKQueue* mvkQ = MVKQueue::getMVKQueue(pQInfo->queue);
				pQInfo->mtlCommandQueue = mvkQ->getMTLCommandQueue();
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT: {
				auto* pBuffInfo = (VkExportMetalBufferInfoEXT*)next;
				auto* mvkDevMem = (MVKDeviceMemory*)pBuffInfo->memory;
				// Skip eager whole-slab MTLBuffer creation on Private placement MTLHeaps
				// during vkBindBufferMemory; materialize it lazily when explicitly exported.
				pBuffInfo->mtlBuffer = mvkDevMem ? mvkDevMem->exportMTLBuffer() : nil;
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT: {
				auto* pImgInfo = (VkExportMetalTextureInfoEXT*)next;
				uint8_t planeIndex = MVKImage::getPlaneFromVkImageAspectFlags(pImgInfo->plane);
				auto* mvkImg = (MVKImage*)pImgInfo->image;
				auto* mvkImgView = (MVKImageView*)pImgInfo->imageView;
				auto* mvkBuffView = (MVKBufferView*)pImgInfo->bufferView;
				if (mvkImg) {
					pImgInfo->mtlTexture = mvkImg->getMTLTexture(planeIndex);
				} else if (mvkImgView) {
					pImgInfo->mtlTexture = mvkImgView->getMTLTexture(planeIndex);
				} else {
					pImgInfo->mtlTexture = mvkBuffView->getMTLTexture();
				}
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_IO_SURFACE_INFO_EXT: {
				auto* pIOSurfInfo = (VkExportMetalIOSurfaceInfoEXT*)next;
				auto* mvkImg = (MVKImage*)pIOSurfInfo->image;
				pIOSurfInfo->ioSurface = mvkImg->getIOSurface();
				break;
			}
			case VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT: {
				auto* pShEvtInfo = (VkExportMetalSharedEventInfoEXT*)next;
				auto* mvkSem4 = (MVKSemaphore*)pShEvtInfo->semaphore;
				auto* mvkEvt = (MVKEvent*)pShEvtInfo->event;
				if (mvkSem4) {
					pShEvtInfo->mtlSharedEvent = mvkSem4->getMTLSharedEvent();
				} else if (mvkEvt) {
					pShEvtInfo->mtlSharedEvent = mvkEvt->getMTLSharedEvent();
				}
				break;
			}
			default:
				break;
		}
	}
}

void* MVKDevice::getResourceIdFromHandle(const VkMemoryGetMetalHandleInfoEXT* pGetMetalHandleInfo) const
{
	if (!pGetMetalHandleInfo || !pGetMetalHandleInfo->memory) { return nil; }
	void* handle = nil;
	MVKDeviceMemory* memory = (MVKDeviceMemory*)pGetMetalHandleInfo->memory;
	switch (pGetMetalHandleInfo->handleType) {
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
			handle = memory->getMTLBuffer();
			break;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT:
			handle = memory->getMTLTexture();
			break;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
			handle = memory->getMTLHeap();
			break;
		default:
			break;
	}
	return handle;
}

VkResult MVKDevice::getMemoryMetalHandle(const VkMemoryGetMetalHandleInfoEXT* pGetMetalHandleInfo, void** pHandle) {
	if (!pHandle) {
		return reportError(VK_ERROR_VALIDATION_FAILED_EXT, "vkGetMemoryMetalHandleEXT(): pHandle is NULL.");
	}
	*pHandle = nullptr;
	if (!pGetMetalHandleInfo || !pGetMetalHandleInfo->memory) {
		return reportError(VK_ERROR_VALIDATION_FAILED_EXT, "vkGetMemoryMetalHandleEXT(): pGetMetalHandleInfo or memory is NULL.");
	}
	const VkExternalMemoryHandleTypeFlagBits hType = pGetMetalHandleInfo->handleType;
	const bool validMetalType = (hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT ||
								 hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT ||
								 hType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT);
	if (!validMetalType) {
		return reportError(VK_ERROR_VALIDATION_FAILED_EXT, "vkGetMemoryMetalHandleEXT(): unsupported handleType 0x%x.", hType);
	}
	MVKDeviceMemory* memory = (MVKDeviceMemory*)pGetMetalHandleInfo->memory;
	if (!MVKDeviceMemory::extMemTestNoImportExportSplit() &&
		((memory->getExportMemoryHandleTypes() & hType) != hType)) {
		return reportError(VK_ERROR_VALIDATION_FAILED_EXT, "vkGetMemoryMetalHandleEXT(): handleType 0x%x was not specified in VkExportMemoryAllocateInfo::handleTypes.", hType);
	}
	void* handle = getResourceIdFromHandle(pGetMetalHandleInfo);
	if (!handle) {
		return reportError(VK_ERROR_UNKNOWN, "vkGetMemoryMetalHandleEXT(): underlying Metal handle for handleType 0x%x is nil.", hType);
	}
	*pHandle = handle;
	return VK_SUCCESS;
}

VkResult MVKDevice::getMemoryMetalHandleProperties(VkExternalMemoryHandleTypeFlagBits handleType,
												   const void* handle,
												   VkMemoryMetalHandlePropertiesEXT* pMemoryMetalHandleProperties) {
	if (!pMemoryMetalHandleProperties) {
		return reportError(VK_ERROR_VALIDATION_FAILED_EXT, "vkGetMemoryMetalHandlePropertiesEXT(): pMemoryMetalHandleProperties is NULL.");
	}
	pMemoryMetalHandleProperties->memoryTypeBits = 0u;
	if (!handle) {
		return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): handle is NULL.");
	}
	id rawObj = (id)handle;
	switch (handleType) {
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
			if (![rawObj conformsToProtocol: @protocol(MTLBuffer)]) {
				return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): handle does not conform to id<MTLBuffer>.");
			}
			break;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT:
			if (![rawObj conformsToProtocol: @protocol(MTLTexture)]) {
				return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): handle does not conform to id<MTLTexture>.");
			}
			break;
		case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
			if (!_physicalDevice->getMetalFeatures()->placementHeaps || ![rawObj conformsToProtocol: @protocol(MTLHeap)]) {
				return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): handle does not conform to id<MTLHeap> or placement heaps are disabled.");
			}
			break;
		default:
			return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): unsupported handleType 0x%x.", handleType);
	}
	uint32_t bits = _physicalDevice->getExternalResourceMemoryTypeBits(handleType, handle);
	if (bits == 0u) {
		return reportError(VK_ERROR_INVALID_EXTERNAL_HANDLE, "vkGetMemoryMetalHandlePropertiesEXT(): handle storageMode has no compatible memoryTypeBits.");
	}
	pMemoryMetalHandleProperties->memoryTypeBits = bits;
	return VK_SUCCESS;
}


#pragma mark Construction

struct MVKDevice::MVKDescriptorPoolDirectory {
	struct Range {
		uintptr_t begin = 0;
		uintptr_t end = 0;
		MVKDescriptorPool* pool = nullptr;
	};
	std::mutex lock;
	std::vector<Range> ranges MVK_GUARDED_BY(lock);
};

bool MVKDevice::tryReserveRetainedSPIRVBytes(size_t bytes) {
	if (bytes == 0) { return true; }
	const size_t maxBytes = getMaxRetainedSPIRVBytes();
	if (bytes > maxBytes) { return false; }
	uint64_t raw = _retainedCompressedSPIRVBytes.load(std::memory_order_relaxed);
	while (true) {
		const size_t cur = static_cast<size_t>(raw & 0xFFFFFFFFull);
		const size_t prevFail = static_cast<size_t>(raw >> 32);
		if (cur > maxBytes - bytes) {
			// Record the smallest failed near-cap reservation (<= kMVKNearCapLatchMaxBytes = 64 KiB)
			// when cur > 0 so FAIL_ON_COMPILE_REQUIRED selects the eager key in 1 pass when saturated,
			// while preventing large-shader failures from poisoning >99.9% of the 64 MiB cap;
			// conditional CAS preserves any concurrent release.
			if (cur > 0 && bytes <= kMVKNearCapLatchMaxBytes && (prevFail == 0 || bytes < prevFail)) {
				const uint64_t nextRaw = (static_cast<uint64_t>(bytes) << 32) | static_cast<uint64_t>(cur);
				if (!_retainedCompressedSPIRVBytes.compare_exchange_weak(
						raw, nextRaw, std::memory_order_acq_rel, std::memory_order_relaxed)) {
					continue;
				}
			}
			return false;
		}
		const size_t nextCur = cur + bytes;
		const size_t nextFail = (prevFail > 0 && nextCur > maxBytes - prevFail) ? prevFail : 0;
		const uint64_t nextRaw = (static_cast<uint64_t>(nextFail) << 32) | static_cast<uint64_t>(nextCur);
		if (_retainedCompressedSPIRVBytes.compare_exchange_weak(
				raw, nextRaw, std::memory_order_acq_rel, std::memory_order_relaxed)) {
			return true;
		}
	}
}

void MVKDevice::releaseRetainedSPIRVBytes(size_t bytes) {
	if (bytes == 0) { return; }
	const size_t maxBytes = getMaxRetainedSPIRVBytes();
	uint64_t raw = _retainedCompressedSPIRVBytes.load(std::memory_order_relaxed);
	while (true) {
		const size_t cur = static_cast<size_t>(raw & 0xFFFFFFFFull);
		const size_t prevFail = static_cast<size_t>(raw >> 32);
		assert(cur >= bytes);
		const size_t nextCur = (cur >= bytes) ? (cur - bytes) : 0;
		const size_t nextFail = (prevFail > 0 && nextCur > maxBytes - prevFail) ? prevFail : 0;
		const uint64_t nextRaw = (static_cast<uint64_t>(nextFail) << 32) | static_cast<uint64_t>(nextCur);
		if (_retainedCompressedSPIRVBytes.compare_exchange_weak(
				raw, nextRaw, std::memory_order_acq_rel, std::memory_order_relaxed)) {
			return;
		}
	}
}

void MVKDevice::registerDescriptorPool(const void* setBegin, const void* setEnd, MVKDescriptorPool* pool) {
	if (!_descriptorPoolDirectory || setBegin == setEnd) { return; }
	const uintptr_t b = reinterpret_cast<uintptr_t>(setBegin);
	const uintptr_t e = reinterpret_cast<uintptr_t>(setEnd);
	std::lock_guard<std::mutex> guard(_descriptorPoolDirectory->lock);
	auto& v = _descriptorPoolDirectory->ranges;
	auto it = std::lower_bound(v.begin(), v.end(), b, [](const auto& r, uintptr_t val) { return r.begin < val; });
	v.insert(it, {b, e, pool});
}

void MVKDevice::unregisterDescriptorPool(MVKDescriptorPool* pool) {
	if (!_descriptorPoolDirectory) { return; }
	std::lock_guard<std::mutex> guard(_descriptorPoolDirectory->lock);
	auto& v = _descriptorPoolDirectory->ranges;
	for (auto it = v.begin(); it != v.end(); ++it) {
		if (it->pool == pool) {
			v.erase(it);
			break;
		}
	}
}

MVKDescriptorPool* MVKDevice::findDescriptorPool(const MVKDescriptorSet* set) {
	if (!_descriptorPoolDirectory || !set) { return nullptr; }
	const uintptr_t addr = reinterpret_cast<uintptr_t>(set);
	std::lock_guard<std::mutex> guard(_descriptorPoolDirectory->lock);
	const auto& v = _descriptorPoolDirectory->ranges;
	auto it = std::upper_bound(v.begin(), v.end(), addr, [](uintptr_t val, const auto& r) { return val < r.begin; });
	if (it == v.begin()) { return nullptr; }
	--it;
	return (addr >= it->begin && addr < it->end) ? it->pool : nullptr;
}

NSString* mvkBarrierStageName(MVKBarrierStage stage) {
	switch (stage) {
	case kMVKBarrierStageVertex:                return @"Vertex";
	case kMVKBarrierStageFragment:              return @"Fragment";
	case kMVKBarrierStageCompute:               return @"Compute";
	case kMVKBarrierStageCopy:                  return @"Copy";
	case kMVKBarrierStageAccelerationStructure: return @"AccelStruct";
	case kMVKBarrierStageObjectMesh:            return @"ObjectMesh";
	default:                                    return [NSString stringWithFormat:@"Invalid (%d)", stage];
	}
}

#if MVK_ENABLE_TEST_KNOBS
struct MVKDevice::MVKTestGlobalBarrierState {
	std::mutex lock;
	BarrierFenceSlots slots MVK_GUARDED_BY(lock);
	id<MTLFence> fences[kMVKBarrierStageCount][kMVKBarrierFenceCount] = {};
	std::once_flag stageOnce[kMVKBarrierStageCount];
	MVKTestGlobalBarrierState() { slots.resetUnsignaled(); }
	~MVKTestGlobalBarrierState() {
		for (auto& stageFences : fences) {
			for (id<MTLFence> f : stageFences) { [f release]; }
		}
	}
};

id<MTLFence> MVKDevice::getTestGlobalFence(MVKBarrierStage stage, int index) {
	if ( !_testGlobalBarrierState || stage < 0 || stage >= kMVKBarrierStageCount ||
		 index < 0 || index >= (int)kMVKBarrierFenceCount ) {
		return nil;
	}
	auto* st = _testGlobalBarrierState;
	std::call_once(st->stageOnce[stage], [this, st, stage] {
		@autoreleasepool {
			id<MTLDevice> mtlDev = _physicalDevice->getMTLDevice();
			for (int idx = 0; idx < (int)kMVKBarrierFenceCount; ++idx) {
				id<MTLFence> f = [mtlDev newFence];
				[f setLabel:[NSString stringWithFormat:@"Global %@ Fence %d", mvkBarrierStageName(stage), idx]];
				st->fences[stage][idx] = f;
			}
		}
	});
	return st->fences[stage][index];
}

void MVKDevice::loadTestGlobalBarrierSlots(BarrierFenceSlots& dst) {
	if ( !_testGlobalBarrierState ) {
		dst.resetUnsignaled();
		return;
	}
	std::lock_guard<std::mutex> guard(_testGlobalBarrierState->lock);
	dst = _testGlobalBarrierState->slots;
}

void MVKDevice::storeTestGlobalBarrierSlots(const BarrierFenceSlots& src) {
	if ( !_testGlobalBarrierState ) { return; }
	std::lock_guard<std::mutex> guard(_testGlobalBarrierState->lock);
	_testGlobalBarrierState->slots = src;
}

static bool mvkOccupancyTestNoTransitiveFencePrune() {
	return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_NO_TRANSITIVE_FENCE_PRUNE"));
}

static bool mvkOccupancyTestEagerObjectMeshWait() {
	return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_EAGER_OBJECT_MESH_WAIT"));
}
#endif

MVKDevice::MVKDevice(MVKPhysicalDevice* physicalDevice, const VkDeviceCreateInfo* pCreateInfo) : _enabledExtensions(this) {

	_liveDeviceToken = std::make_shared<std::atomic<MVKDevice*>>(this);

	// If the physical device is lost, bail.
	// Must have initialized everything accessed in destructor to null.
	if (physicalDevice->getConfigurationResult() != VK_SUCCESS) {
		setConfigurationResult(physicalDevice->getConfigurationResult());
		return;
	}

	_atomic64LockFreeUnsafe = mvkAtomic64LockFreeUnsafe();
	_disableIndirectCountICB = mvkTestKnobOn(getenv("MVK_DISABLE_INDIRECT_COUNT_ICB"));
	_supportsApple7 = physicalDevice->getMTLDeviceCapabilities().supportsApple7;
#if MVK_ENABLE_TEST_KNOBS
	_barrierTestGlobalFences = mvkBarrierTestGlobalFences();
	_barrierTestSyncFences = mvkBarrierTestSyncFences();
	_barrierTestFoldMeshToFragment = mvkBarrierTestFoldMeshToFragment();
	_timestampTestForceStagePassFallback = mvkTimestampTestForceStagePassFallback();
	_occupancyTestNoTransitiveFencePrune = mvkOccupancyTestNoTransitiveFencePrune();
	_occupancyTestEagerObjectMeshWait = mvkOccupancyTestEagerObjectMeshWait();
	_tbdrTestKnobBits = (mvkTBDRTestNoStoreOpNoneElision() ? (1u << 0) : 0u) |
						(mvkTBDRTestNoRODSLayoutElision()  ? (1u << 1) : 0u) |
						(mvkTBDRTestNoRPCoalesce()         ? (1u << 2) : 0u) |
						(mvkTBDRTestAllowUnsafeGapBarrier() ? (1u << 3) : 0u) |
						(mvkFBFetchTestDisabled()          ? (1u << 4) : 0u) |
						(mvkFBFetchTestNoByRegionElide()   ? (1u << 5) : 0u) |
						(mvkFBFetchTestNoSlotRemap()       ? (1u << 6) : 0u) |
						(mvkTBDRTestNoLowBWCoalesceCap()   ? (1u << 7) : 0u);
	_barConsTestKnobBits = (mvkBarConsTestNoSubsumedXStage() ? (1u << 0) : 0u) |
						   (mvkBarConsTestNoBlitDefer()      ? (1u << 1) : 0u) |
						   (mvkBarConsTestLegacyZeroSrc()    ? (1u << 2) : 0u) |
						   (mvkCopyTestForceInlineBarrier()  ? (1u << 3) : 0u) |
						   (mvkSamplerTestPoisonCacheOnCap() ? (1u << 4) : 0u) |
						   (mvkUBOTestNoDeviceDemote()       ? (1u << 5) : 0u) |
						   (mvkSamplerTestNoFCSpecialize()   ? (1u << 6) : 0u) |
						   (mvkSamplerTestNoReduceGather()   ? (1u << 7) : 0u);
	_metalFXTestKnobBits = (mvkMetalFXTestNoFenceBridge()         ? (1u << 0) : 0u) |
						   (mvkMetalFXTestUnsignaledFenceGuard()  ? (1u << 1) : 0u) |
						   (mvkMetalFXTestKeepDepthSwizzle()      ? (1u << 2) : 0u) |
						   (mvkMetalFXTestStaleViewToken()        ? (1u << 3) : 0u) |
						   (mvkMetalFXTestDisableRTUsagePromote() ? (1u << 4) : 0u) |
						   (mvkMetalFXTestForceSpatialFallback()  ? (1u << 5) : 0u) |
						   (mvkMetalFXTestNoPostEventBarrier()    ? (1u << 6) : 0u);
	_residencyTestForceBDAUseResource = mvkResidencyTestForceBDAUseResource();
	_residencyTestNoDeferredRelease = mvkResidencyTestNoDeferredRelease();
#if MVK_XCODE_16
	_residencyForceSlowFlush = mvkResidencyTestNoDirtyCheck() || mvkResidencyTestObsEnabled();
#endif
	_residencySkipHostSignalFlush = mvkResidencyTestSkipHostSignalFlush();
	_residencySkipPreCommitFlush = mvkResidencyTestSkipPreCommitFlush();
#endif
	mvkRefreshSamplerObsLogPath();
	const char* gpuObsPath = getenv("MVK_PRESENT_OBS_FILE");
	if (gpuObsPath && *gpuObsPath) {
		_gpuIntervalObsArmed = true;
	}
#if MVK_ENABLE_TEST_KNOBS
	_obsTestDropGPUIntervals = mvkTestKnobOn(getenv("MVK_OBS_TEST_DROP_GPU_INTERVALS"));
	if (_gpuIntervalObsArmed && !_obsTestDropGPUIntervals) {
		_gpuIntervalRecorder = std::make_shared<MVKGPUIntervalRecorder>(gpuObsPath);
	}
	if (_barrierTestGlobalFences) {
		_testGlobalBarrierState = new MVKTestGlobalBarrierState();
	}
#else
	if (_gpuIntervalObsArmed) {
		_gpuIntervalRecorder = std::make_shared<MVKGPUIntervalRecorder>(gpuObsPath);
	}
#endif

	initPhysicalDevice(physicalDevice, pCreateInfo);
	initPerformanceTracking();
	enableExtensions(pCreateInfo);
	enableFeatures(pCreateInfo);
	{
		const bool minmaxEnabled = _enabledVulkan12NoExtFeatures.samplerFilterMinmax ||
								   _enabledExtensions.vk_EXT_sampler_filter_minmax.enabled;
		_usesSamplerReduction = _physicalDevice->emulatesSamplerReduction() && minmaxEnabled;
		_usesSamplerLodBias = _physicalDevice->emulatesSamplerLodBias();
		_usesSamplerRecords = _usesSamplerReduction || _usesSamplerLodBias;
	}
	initRobustnessMachinery();
	initQueues(pCreateInfo);
	if (_enabledDescriptorBufferFeatures.descriptorBuffer && !hasResidencySet()) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "vkCreateDevice(): %s requires an active Metal residency set.",
										   VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME));
	}
	if (_enabledDescriptorBufferFeatures.descriptorBuffer && getConfigurationResult() == VK_SUCCESS) {
		_descriptorBufferState = new MVKDescriptorBufferDeviceState(mvkDescBufTestIdleCounters(), mvkDescBufTestNoTexelFastPath());
	}
	if (usesDescriptorSetColdRecords()) {
		_descriptorPoolDirectory = std::make_unique<MVKDescriptorPoolDirectory>();
	}
	reservePrivateData(pCreateInfo);
	initConfiguration();

	if (!physicalDevice->_gpuCapabilities.isAppleGPU &&
	        (_enabledFeatures.robustBufferAccess || _enabledImageRobustnessFeatures.robustImageAccess)) {
		reportWarning(VK_ERROR_FEATURE_NOT_PRESENT, "Non-Apple GPUs do not fully support robustness.");
	}

	// Fences for execution barriers are now owned and lazily created per (MVKQueue, MVKBarrierStage).
	// Retain only the diagnostic encoder-serialization fence device-wide when armed.
	if (getMVKConfig().forceEncoderSerialization) {
		@autoreleasepool {
			_encoderSerialFence = [_physicalDevice->getMTLDevice() newFence];
			[_encoderSerialFence setLabel:@"Encoder Serialization Fence"];
		}
	}

	// Resolve MTLHazardTrackingModeUntracked before creating _commandResourceFactory so
	// internal scratch/transfer pools and subsequent user DEVICE_LOCAL allocations agree.
	_useUntrackedMetalResources = computeShouldUseUntrackedMetalResources();
	mvkLogOccupancyObs("untracked armed=%d cfg=%d fences=%d single_queue=%d\n",
	                   _useUntrackedMetalResources ? 1 : 0,
	                   getMVKConfig().untrackedVulkanResources ? 1 : 0,
	                   barriersUseFences() ? 1 : 0,
	                   usesSingleQueueSemaphores() ? 1 : 0);
	if (_useUntrackedMetalResources) {
		MVKLogInfo("Untracked Vulkan resources armed on GPU %s "
		           "(MTLHazardTrackingModeUntracked for internal DEVICE_LOCAL resources; "
		           "MVK_CONFIG_UNTRACKED_VULKAN_RESOURCES=0 restores Tracked).", getName());
	}

	// the emergency temp-buffer regions, one per allocator role, for the
	// device's whole life. They used to be allocated three-per-VkCommandPool in
	// MVKMTLBufferAllocator's constructor, so an app with N pools paid N x 192 KiB of permanently
	// allocated, permanently non-volatile device memory whether or not those pools ever encoded
	// Creating them here also moves the allocation earlier and safer: the load-bearing
	// property is that the region is obtained while memory is still available, not under the
	// pressure that is refusing pool buffers, and vkCreateDevice is strictly earlier than
	// vkCreateCommandPool.
	// ⚠ Failure is not fatal and there is no early return: each entry is independently nil-able,
	// MVKMTLBufferAllocator nil-tests what it borrows, and a nil region restores the
	// report-then-refuse path — which is exactly what MVK_ALLOC_TEST_FAIL_EMERGENCY_REGION arms.
	mvkCreateDeviceEmergencyRegions(this, _emergencyMTLBuffers, &_emergencyRegionLength);

	// 64-bit-atomics emulation lock table.
	// 2^mvkAtomic64LockCellsLog2() x atomic_uint cells, zero = unlocked. Shared storage (unified
	// memory; the Phase-0 testbed measured 535 M emulated ops/s on shared) avoids a blit at this
	// early init point; resident for the device's lifetime so shaders reach it by raw GPU address.
	// (MVK_XCODE_16-gated with the residency set: the table is reached by raw GPU
	// address, which is only lifetime-safe through device-set residency.)
#if MVK_XCODE_16
	if (_enabledShaderAtomicInt64Features.shaderBufferInt64Atomics) {
		NSUInteger a64Cells = (NSUInteger)1 << mvkAtomic64LockCellsLog2();
		_atomic64LockTableBuffer = [_physicalDevice->getMTLDevice() newBufferWithLength: a64Cells * sizeof(uint32_t)
		                                                                        options: MTLResourceStorageModeShared];	// retained
		if ( !_atomic64LockTableBuffer ) {
			// Left nil on purpose: getAtomic64LockTableAddress() and ~MVKDevice both test it. No early
			// return — the MVK_MACOS switch-GPU block below must still run.
			reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Could not allocate the %lu-byte int64-atomic emulation lock table; int64 atomics stay unemulated on this device.", (unsigned long)(a64Cells * sizeof(uint32_t)));
		} else {
		memset(_atomic64LockTableBuffer.contents, 0, _atomic64LockTableBuffer.length);
		setMetalObjectLabel(_atomic64LockTableBuffer, @"Atomic64 emulation lock table");
		makeResident(_atomic64LockTableBuffer);
		}
		// Delivery control for MVK_ATOMIC64_LOCK_CELLS_LOG2. A size sweep whose rungs cannot be
		// shown to have applied is worthless — "no effect" and "never delivered" look identical
		// in the result, which is the string-holder aliasing trap. Logged only when
		// the knob moves the size, so default runs stay quiet.
		if (_atomic64LockTableBuffer && mvkAtomic64LockCellsLog2() != 12) {
			MVKLogInfo("Atomic64 emulation lock table sized to %lu cells (%lu KB) by "
					   "MVK_ATOMIC64_LOCK_CELLS_LOG2=%u; default is 4096.",
					   (unsigned long)a64Cells,
					   (unsigned long)(_atomic64LockTableBuffer.length >> 10),
					   mvkAtomic64LockCellsLog2());
		}
		// Delivery proof for the measurement mode, at WARNING so it survives filtered log levels.
		// The table above is still allocated and still resident on purpose — the arms must differ
		// by the emitted lock alone. This is the loud half; the emitted MSL carries the other.
		if (_atomic64LockTableBuffer && _atomic64LockFreeUnsafe) {
			reportWarning(VK_SUCCESS,
						  "MVK_ATOMIC64_LOCK_FREE_UNSAFE=1: emulated 64-bit atomics are being lowered "
						  "WITHOUT the lock table. This is a MEASUREMENT MODE "
						  "and is RACY BY CONSTRUCTION — concurrent SIMD-groups on one address can lose "
						  "updates. Do not ship or benchmark correctness with this armed.");
		}
	}
#endif

	// Design note: the NULL ACCELERATION-STRUCTURE RANGE.
	// A null acceleration-structure descriptor holds THIS buffer's address, never 0, because no
	// shader handles null any more: the five-line null arm in front of a hardware trace is what
	// made the ray-tracing pipeline path ~1.75x slower.
	// Laid out as the range of a version-2 structure with no instances — resource ID 0 (Metal's
	// null structure, so the one unconditional header load every trace makes yields a miss),
	// instance count 0, the header version, then zero table words (kMVKNullASRangeLength).
	// ⚠ EAGER, so the descriptor-write path takes no lock and tests nothing; built into a LOCAL,
	// zeroed and made resident BEFORE it is published, address LAST (the nilguards `publish`
	// rule — and here no other thread can exist yet: vkCreateDevice has not returned a handle).
	// After initQueues, which is what creates the residency set this relies on.
	// ⚠ A REFUSAL FAILS vkCreateDevice. The alternative is a device whose null descriptors hold
	// address 0, which the shaders now load through — a GPU fault where Vulkan promises a miss.
	if (_enabledExtensions.vk_KHR_acceleration_structure.enabled) {
		id<MTLBuffer> nullRange = [_physicalDevice->getMTLDevice() newBufferWithLength: kMVKNullASRangeLength
		                                                                        options: MTLResourceStorageModeShared];	// retained
		if ( !nullRange ) {
			setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateDevice(): could not allocate the %llu-byte null acceleration-structure range; a device with VK_KHR_acceleration_structure enabled cannot represent a null acceleration-structure descriptor without it.", (unsigned long long)kMVKNullASRangeLength));
		} else {
			uint8_t* words = (uint8_t*)nullRange.contents;
			memset(words, 0, kMVKNullASRangeLength);
			const uint32_t version = kMVKASHeaderVersion;
			memcpy(words + kMVKASHeaderVersionOffset, &version, sizeof(version));
			setMetalObjectLabel(nullRange, @"Null acceleration structure range");
			makeResident(nullRange);
			_nullASRangeMTLBuffer = nullRange;
			_nullASRangeAddress = nullRange.gpuAddress;
		}
	}

	// device-resident 128B zero buffer for branchless device SSBO
	// robustBufferAccess loads <= 128B. Graceful nil fallback leaves _robustZeroMTLBuffer = nil
	// so pipelines fall back to bounded branch guards if allocation fails.
	{
		id<MTLBuffer> zeroBuf = [_physicalDevice->getMTLDevice() newBufferWithLength: 128
		                                                                      options: MTLResourceStorageModeShared];	// retained
		if ( !zeroBuf ) {
			reportWarning(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateDevice(): could not allocate 128-byte robust zero buffer; device SSBO robust loads will use branch guards.");
		} else {
			memset(zeroBuf.contents, 0, 128);
			setMetalObjectLabel(zeroBuf, @"Robust zero buffer");
			makeResident(zeroBuf);
			_robustZeroMTLBuffer = zeroBuf;
		}
	}

#if MVK_MACOS
	// After enableExtensions
	// If the VK_KHR_swapchain extension is enabled, we expect to render to the screen.
	// In a multi-GPU system, if we are using the high-power GPU and want the window system
	// to also use that GPU to avoid copying content between GPUs, force the window system
	// to use the high-power GPU by calling the MTLCreateSystemDefaultDevice() function.
	id<MTLDevice> mtlDev = _physicalDevice->_mtlDevice;
	if (_enabledExtensions.vk_KHR_swapchain.enabled && getMVKConfig().switchSystemGPU &&
		!(mtlDev.isLowPower || mtlDev.isHeadless) ) {
			MTLCreateSystemDefaultDevice();
	}
#endif

	MVKLogInfo("Descriptor sets binding resources using %s.",
			   _physicalDevice->_isUsingMetalArgumentBuffers ? (_physicalDevice->_metalFeatures.needsArgumentBufferEncoders
																? "Metal argument buffers" : "Metal3 argument buffers") : "discrete resource indexes");

	_commandResourceFactory = new MVKCommandResourceFactory(this);

    _gpuBufferAddressMap = new MVKAddressMap();

	// resolve the auto-GPU-capture scope + output path ONCE, before ANY of the four
	// sites that gate on them can run — this one, both startAutoGPUCapture() comparisons and
	// stopAutoGPUCapture(). Fixing only the pipe block below would create the pipe and leave the
	// trigger inert. (The early-bail paths above never reach a capture site: every one of them is
	// also guarded by _isCurrentlyAutoGPUCapturing, which is false until a capture actually starts.)
	{
		const MVKAutoGPUCaptureEnvOverride& capEnv = mvkAutoGPUCaptureEnvOverride();
		_effectiveAutoGPUCaptureScope = capEnv.hasScope ? capEnv.scope : getMVKConfig().autoGPUCaptureScope;
		const char* cfgOutput = getMVKConfig().autoGPUCaptureOutputFilepath;
		_effectiveCaptureOutputPath = capEnv.hasOutput ? capEnv.outputPath
													  : (cfgOutput ? std::string(cfgOutput) : std::string());
	}

	startAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_DEVICE, _physicalDevice->_mtlDevice);

	// the ON_DEMAND capture pipe, at a DETERMINISTIC path.
	//
	// This was mktemp() + mkfifo() in a 3-try loop, which made the name unguessable: the trigger
	// script had to spray every /tmp/MoltenVKCapturePipe-* it could see and could not tell the
	// game's pipe from a decoy left by a dead device — profiling found three stale pipes, all owned
	// by steamwebhelper, none by the game. A pid names the owner, so `lsof` and the trigger can
	// both answer "does the game hold one?" directly. A file already at this exact path belongs
	// to a dead process of the same pid by definition, so unlinking it first is safe (and is what
	// makes a decoy impossible rather than merely unlikely).
	//
	// The success/failure lines below are the point of the change as much as the pipe is: their
	// absence is what left two capture attempts undiagnosable, and MoltenVK has no os_log sink.
	if (_effectiveAutoGPUCaptureScope == MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND) {
		const MVKAutoGPUCaptureEnvOverride& capEnv = mvkAutoGPUCaptureEnvOverride();

		// A process may create more than one ON_DEMAND device (a multi-device process may stand up multiple VkDevices
		// and 3 pipes across its processes; per-process multiplicity is possible, not measured).
		// Suffix the later ones and log every name, so the trigger has the whole set to choose from.
		static std::atomic<uint32_t> _onDemandDeviceOrdinal{0};
		uint32_t ordinal = _onDemandDeviceOrdinal.fetch_add(1);
		std::string pipeName = "/tmp/MoltenVKCapturePipe-" + std::to_string(getpid());
		if (ordinal) { pipeName += "-" + std::to_string(ordinal); }

		unlink(pipeName.c_str());
		if (mkfifo(pipeName.c_str(), 0600) < 0) {
			reportMessage(MVK_CONFIG_LOG_LEVEL_ERROR, "Could not create named pipe for signaling GPU capture at path %s: %s\n", pipeName.c_str(), strerror(errno));
		} else {
			_capturePipeFileName = pipeName;
			_capturePipeFileDesc = open(pipeName.c_str(), O_RDONLY | O_NONBLOCK);
			if (_capturePipeFileDesc < 0) {
				reportMessage(MVK_CONFIG_LOG_LEVEL_ERROR, "Could not open named pipe for signaling GPU capture at path %s: %s\n", pipeName.c_str(), strerror(errno));
			} else {
				MVKLogInfo("ON_DEMAND GPU capture armed: pipe=%s output=%s (scope from %s, output from %s). One byte written to the pipe captures one frame.",
						   pipeName.c_str(),
						   _effectiveCaptureOutputPath.empty() ? "(Xcode)" : _effectiveCaptureOutputPath.c_str(),
						   capEnv.hasScope ? "env" : "config",
						   capEnv.hasOutput ? "env" : "config");
			}
		}
	} else {
		MVKLogInfo("Auto GPU capture scope resolved to %d from %s; no capture pipe created (ON_DEMAND is %d).",
				   _effectiveAutoGPUCaptureScope,
				   mvkAutoGPUCaptureEnvOverride().hasScope ? "MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE (env)" : "MVKConfiguration",
				   MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_ON_DEMAND);
	}

	// MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH, cached for the device's lifetime. The Apple test
	// reads the METAL device (MTLGPUFamilyApple1 support), never the reported Vulkan identity, which an environment may
	// spoof — and deliberately not MVK_APPLE_SILICON_ONLY, which is a build declaration: a build that declares it
	// and is then loaded against an AMD or Intel GPU must still never get concurrent compute.
	_isAppleGPU = _physicalDevice->_gpuCapabilities.isAppleGPU;
	_concurrentAppComputeArmed = getMVKConfig().concurrentComputeDispatch && _isAppleGPU;
	initPersistentRaygenTelemetry();
	_persistentBinaryArchiveCache = MVKPersistentBinaryArchiveCache::createIfEnabled(this, _physicalDevice->_properties.pipelineCacheUUID);

	MVKLogInfo("Created VkDevice to run on GPU %s with the following %d Vulkan extensions enabled:%s",
			   getName(), _enabledExtensions.getEnabledCount(), _enabledExtensions.enabledNamesString("\n\t", true).c_str());
}

// the delivery record of MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH -- ONE info line per device,
// written at the first MTLDispatchTypeConcurrent app compute encoder actually OPENED, so it says the path was
// taken and not merely armed. The once-guard keeps it to one line however many encoders a device opens.
void MVKDevice::noteConcurrentComputeEncoderOpened() {
	if (_concurrentComputeAnnounced.load(std::memory_order_relaxed)) { return; }
	if (_concurrentComputeAnnounced.exchange(true, std::memory_order_relaxed)) { return; }
	MVKLogInfo("Concurrent compute dispatch: app compute encoders on GPU %s open MTLDispatchTypeConcurrent "
			   "(MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH=0 restores serial dispatch).", getName());
}

bool MVKDevice::computeShouldUseUntrackedMetalResources() {
	return getMVKConfig().untrackedVulkanResources &&
	       barriersUseFences() &&
	       !(usesSingleQueueSemaphores() && mvkOccupancyTestDisableSingleQueueUntracked());
}

// Perf stats that last the duration of the app process.
static std::mutex _processPerformanceStatsLock;
static MVKPerformanceStatistics _processPerformanceStats MVK_GUARDED_BY(_processPerformanceStatsLock) = {};

void MVKDevice::initPerformanceTracking() {
	_isPerformanceTracking = getMVKConfig().performanceTracking;
	MVKPerformanceStatistics procSnap = {};
	{
		lock_guard<mutex> procLock(_processPerformanceStatsLock);
		procSnap = _processPerformanceStats;
	}
	lock_guard<mutex> perfLock(_perfLock);
	_performanceStats = procSnap;
}

void MVKDevice::initConfiguration() {
	bool needsLiveTrackingForCopy = _physicalDevice->_isUsingMetalArgumentBuffers && _physicalDevice->_metalFeatures.needsArgumentBufferEncoders;
	// "No set" here means "no set covering the argument-buffer binds": a set created for ray tracing
	// with argument buffers OFF leaves the direct-bind live tracking exactly as it was.
	bool needsLiveTrackingForEncode = !residencySetCoversDirectBinds() && (getMVKConfig().liveCheckAllResources || _enabledDescriptorIndexingFeatures.descriptorBindingPartiallyBound);
	_liveResources.enabled = needsLiveTrackingForCopy || needsLiveTrackingForEncode;
}

void MVKDevice::initPhysicalDevice(MVKPhysicalDevice* physicalDevice, const VkDeviceCreateInfo* pCreateInfo) {

	const VkDeviceGroupDeviceCreateInfo* pGroupCreateInfo = nullptr;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
		case VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO:
			pGroupCreateInfo = (const VkDeviceGroupDeviceCreateInfo*)next;
			break;
		default:
			break;
		}
	}

	// If I was given physical devices for a grouped device, use them.
	// At this time, we only support device groups consisting of a single member,
	// so this is sufficient for now.
	if (pGroupCreateInfo && pGroupCreateInfo->physicalDeviceCount)
		_physicalDevice = MVKPhysicalDevice::getMVKPhysicalDevice(pGroupCreateInfo->pPhysicalDevices[0]);
	else
		_physicalDevice = physicalDevice;

	static constexpr uint32_t kMVKCoalesceLowBWVertsPerGPUCore = 1280u; // 5 * 256
	static constexpr uint32_t kMVKCoalesceLowBWVertsMin        = 8192u;
	static constexpr uint32_t kMVKCoalesceLowBWVertsMax        = 65536u;
	_maxCoalescedLowBWVertices = (uint32_t)std::clamp<uint64_t>(
		(uint64_t)_physicalDevice->getGPUCoreCount() * kMVKCoalesceLowBWVertsPerGPUCore,
		kMVKCoalesceLowBWVertsMin, kMVKCoalesceLowBWVertsMax);

	switch (_physicalDevice->_vkSemaphoreStyle) {
		case MVKSemaphoreStyleUseMTLEvent:
			MVKLogInfo("Vulkan semaphores using MTLEvent.");
			break;
		case MVKSemaphoreStyleUseEmulation:
			MVKLogInfo("Vulkan semaphores using CPU callbacks upon GPU submission completion.");
			break;
		case MVKSemaphoreStyleSingleQueue:
			MVKLogInfo("Vulkan semaphores using Metal implicit guarantees within a single queue.");
			break;
	}
}

// derive the robustness machinery predicates from what this VkDevice
// ENABLED.  Called from the constructor immediately after enableFeatures() and before initQueues(),
// so it is settled before anything can create a descriptor set layout, a descriptor pool or a
// pipeline — the three things that have to agree about it.
//
// ⚠ ENABLED, not advertised.  `robustBufferAccess` is a Vulkan FEATURE: a device that did not ask
// for it is not owed its behaviour, and arming the clamps for it would change the MSL of every
// shader it compiles to implement a contract it never entered.
//
// this used to derive a second predicate, `_useNullDescriptor`, from `VK_KHR_robustness2`.
// Both robustness2 buffer-side bits are gone — advertised `false` and implemented nowhere — so the
// only question left here is whether the v1 clamps are on.
void MVKDevice::initRobustnessMachinery() {
	// `robustBufferAccess` (the Vulkan 1.0 feature) is advertised true, but only arms
	// buffer and vertex-input clamps by default when MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS=1
	// (permanent default-off opt-in, `enableRobustBufferAccess`), or under the test force knob.
	// Note `_useInlineUniformBlockMeta` is ALSO enabled whenever both `inlineUniformBlock` and
	// `pipelineRobustness` are enabled so per-pipeline VkPipelineRobustnessCreateInfo overrides
	// work on inline uniform blocks even when global opt-in is off.
	const bool enableRBA = (bool)getMVKConfig().enableRobustBufferAccess;
	_robustBufferAccessByDefault = (_enabledFeatures.robustBufferAccess && enableRBA) ||
	                               mvkRobustBufferAccessForced();
	_useInlineUniformBlockMeta = _robustBufferAccessByDefault ||
	                             (_enabledInlineUniformBlockFeatures.inlineUniformBlock &&
	                              _enabledPipelineRobustnessFeatures.pipelineRobustness);

	// One record per VkDevice on the observation channel the perf legs already arm
	// (MVK_PRESENT_OBS_FILE; append, like every record there).  It is what lets a real-title leg say
	// which device it measured WITHOUT trusting the process environment: the opt-in, the bit the app
	// ENABLED, and the two predicates above.
	static const char* const obsPath = getenv("MVK_PRESENT_OBS_FILE");
	if (obsPath && *obsPath) {
		mvkAppendPresentObsFmt(obsPath, "RB enable_rba=%d rba=%d use_iub_meta=%d robust_default=%d\n",
		                       (int)enableRBA, (int)_enabledFeatures.robustBufferAccess,
		                       (int)_useInlineUniformBlockMeta, (int)_robustBufferAccessByDefault);
	}
}

void MVKDevice::enableFeatures(const VkDeviceCreateInfo* pCreateInfo) {
	VkStructureType sType;
	VkBaseInStructure* pPrevStruct = nullptr;

	// Clear and set the sType of each VkDevice enabled feature iVar (_enabledXXXFeatures),
	// and create a chain of identical structs that will be sent to the MVKPhysicalDevice
	// to query which features are supported.
#define MVK_DEVICE_FEATURE(structName, enumName, flagCount) \
	sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##enumName##_FEATURES; \
	mvkClear(&_enabled##structName##Features); \
	_enabled##structName##Features.sType = sType; \
	VkPhysicalDevice##structName##Features pd##structName##Features; \
	pd##structName##Features.sType = sType; \
	pd##structName##Features.pNext = pPrevStruct; \
	pPrevStruct = (VkBaseInStructure*)&pd##structName##Features;

#define MVK_DEVICE_FEATURE_EXTN(structName, enumName, extnSfx, flagCount) \
	sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##enumName##_FEATURES_##extnSfx; \
	mvkClear(&_enabled##structName##Features); \
	_enabled##structName##Features.sType = sType; \
	VkPhysicalDevice##structName##Features##extnSfx pd##structName##Features; \
	pd##structName##Features.sType = sType; \
	pd##structName##Features.pNext = pPrevStruct; \
	pPrevStruct = (VkBaseInStructure*)&pd##structName##Features;

#include "MVKDeviceFeatureStructs.def"

	mvkClear(&_enabledVulkan12NoExtFeatures);
	mvkClear(&_enabledVulkan14NoExtFeatures);

	sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	mvkClear(&_enabledFeatures);
	VkPhysicalDeviceFeatures2 pdFeats2;
	pdFeats2.sType = sType;
	pdFeats2.pNext = pPrevStruct;

	_physicalDevice->getFeatures(&pdFeats2);

	//Enable device features based on requested and available features,
	// including extended features that are requested in the pNext chain.
	if (pCreateInfo->pEnabledFeatures) {
		enableFeatures(pCreateInfo->pEnabledFeatures,
					   &_enabledFeatures.robustBufferAccess,
					   &pCreateInfo->pEnabledFeatures->robustBufferAccess,
					   &pdFeats2.features.robustBufferAccess, 55);
	}

	for (const auto* next = (VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch ((uint32_t)next->sType) {
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
				auto* requestedFeatures = (VkPhysicalDeviceFeatures2*)next;
				enableFeatures(requestedFeatures,
							   &_enabledFeatures.robustBufferAccess,
							   &requestedFeatures->features.robustBufferAccess,
							   &pdFeats2.features.robustBufferAccess, 55);
				break;
			}

	// Enable promoted Vulkan version features.
#define enablePromotedFeatures(structName, startFeat, count)  \
    enableFeatures(requestedFeatures,  \
                   &_enabled##structName##Features.startFeat,  \
                   &requestedFeatures->startFeat,  \
                   &pd##structName##Features.startFeat, count)

			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
				auto* requestedFeatures = (VkPhysicalDeviceVulkan11Features*)next;
				enablePromotedFeatures(16BitStorage, storageBuffer16BitAccess, 4);
				enablePromotedFeatures(Multiview, multiview, 3);
				enablePromotedFeatures(VariablePointer, variablePointersStorageBuffer, 2);
				enablePromotedFeatures(ProtectedMemory, protectedMemory, 1);
				enablePromotedFeatures(SamplerYcbcrConversion, samplerYcbcrConversion, 1);
				enablePromotedFeatures(ShaderDrawParameters, shaderDrawParameters, 1);
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
				auto& pdVulkan12NoExtFeatures = _physicalDevice->_vulkan12NoExtFeatures;
				auto* requestedFeatures = (VkPhysicalDeviceVulkan12Features*)next;
				enablePromotedFeatures(Vulkan12NoExt, samplerMirrorClampToEdge, 2);
				enablePromotedFeatures(8BitStorage, storageBuffer8BitAccess, 3);
				enablePromotedFeatures(ShaderAtomicInt64, shaderBufferInt64Atomics, 2);
				enablePromotedFeatures(ShaderFloat16Int8, shaderFloat16, 2);
				enablePromotedFeatures(Vulkan12NoExt, descriptorIndexing, 1);
				enablePromotedFeatures(DescriptorIndexing, shaderInputAttachmentArrayDynamicIndexing, 20);
				enablePromotedFeatures(Vulkan12NoExt, samplerFilterMinmax, 1);
				enablePromotedFeatures(ScalarBlockLayout, scalarBlockLayout, 1);
				enablePromotedFeatures(ImagelessFramebuffer, imagelessFramebuffer, 1);
				enablePromotedFeatures(UniformBufferStandardLayout, uniformBufferStandardLayout, 1);
				enablePromotedFeatures(ShaderSubgroupExtendedTypes, shaderSubgroupExtendedTypes, 1);
				enablePromotedFeatures(SeparateDepthStencilLayouts, separateDepthStencilLayouts, 1);
				enablePromotedFeatures(HostQueryReset, hostQueryReset, 1);
				enablePromotedFeatures(TimelineSemaphore, timelineSemaphore, 1);
				enablePromotedFeatures(BufferDeviceAddress, bufferDeviceAddress, 3);
				enablePromotedFeatures(VulkanMemoryModel, vulkanMemoryModel, 3);
				enablePromotedFeatures(Vulkan12NoExt, shaderOutputViewportIndex, 3);
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
				auto* requestedFeatures = (VkPhysicalDeviceVulkan13Features*)next;
				enablePromotedFeatures(ImageRobustness, robustImageAccess, 1);
				enablePromotedFeatures(InlineUniformBlock, inlineUniformBlock, 2);
				enablePromotedFeatures(PipelineCreationCacheControl, pipelineCreationCacheControl, 1);
				enablePromotedFeatures(PrivateData, privateData, 1);
				enablePromotedFeatures(ShaderDemoteToHelperInvocation, shaderDemoteToHelperInvocation, 1);
				enablePromotedFeatures(ShaderTerminateInvocation, shaderTerminateInvocation, 1);
				enablePromotedFeatures(SubgroupSizeControl, subgroupSizeControl, 2);
				enablePromotedFeatures(Synchronization2, synchronization2, 1);
				enablePromotedFeatures(TextureCompressionASTCHDR, textureCompressionASTC_HDR, 1);
				enablePromotedFeatures(ZeroInitializeWorkgroupMemory, shaderZeroInitializeWorkgroupMemory, 1);
				enablePromotedFeatures(DynamicRendering, dynamicRendering, 1);
				enablePromotedFeatures(ShaderIntegerDotProduct, shaderIntegerDotProduct, 1);
				enablePromotedFeatures(Maintenance4, maintenance4, 1);
				break;
			}
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: {
				auto& pdVulkan14NoExtFeatures = _physicalDevice->_vulkan14NoExtFeatures;
				auto* requestedFeatures = (VkPhysicalDeviceVulkan14Features*)next;
				enablePromotedFeatures(GlobalPriorityQuery, globalPriorityQuery, 1);
				enablePromotedFeatures(ShaderSubgroupRotate, shaderSubgroupRotate, 2);
				enablePromotedFeatures(ShaderFloatControls2, shaderFloatControls2, 1);
				enablePromotedFeatures(ShaderExpectAssume, shaderExpectAssume, 1);
				enablePromotedFeatures(LineRasterization, rectangularLines, 6);
				enablePromotedFeatures(VertexAttributeDivisor, vertexAttributeInstanceRateDivisor, 2);
				enablePromotedFeatures(IndexTypeUint8, indexTypeUint8, 1);
				enablePromotedFeatures(DynamicRenderingLocalRead, dynamicRenderingLocalRead, 1);
				enablePromotedFeatures(Maintenance5, maintenance5, 1);
				enablePromotedFeatures(Maintenance6, maintenance6, 1);
				enablePromotedFeatures(PipelineProtectedAccess, pipelineProtectedAccess, 1);
				enablePromotedFeatures(PipelineRobustness, pipelineRobustness, 1);
				enablePromotedFeatures(HostImageCopy, hostImageCopy, 1);
				enablePromotedFeatures(Vulkan14NoExt, pushDescriptor, 1);
				break;
			}

    // Enable extension features.
#define MVK_DEVICE_FEATURE(structName, enumName, flagCount) \
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##enumName##_FEATURES: { \
				enableFeatures(&_enabled##structName##Features, \
							   (VkPhysicalDevice##structName##Features*)next, \
							   &pd##structName##Features, \
							   flagCount); \
				break; \
			}
#define MVK_DEVICE_FEATURE_EXTN(structName, enumName, extnSfx, flagCount) \
			case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##enumName##_FEATURES_##extnSfx: { \
				enableFeatures(&_enabled##structName##Features, \
							   (VkPhysicalDevice##structName##Features##extnSfx*)next, \
							   &pd##structName##Features, \
							   flagCount); \
				break; \
			}
#include "MVKDeviceFeatureStructs.def"

			default:
				break;
		}
	}
}

template<typename S>
void MVKDevice::enableFeatures(S* pEnabled, const S* pRequested, const S* pAvailable, uint32_t count) {
	enableFeatures(pRequested,
				   (VkBool32*)mvkGetAddressOfFirstMember(pEnabled),
				   (VkBool32*)mvkGetAddressOfFirstMember(pRequested),
				   (VkBool32*)mvkGetAddressOfFirstMember(pAvailable),
				   count);
}

template<typename S>
void MVKDevice::enableFeatures(S* pRequested, VkBool32* pEnabledBools, const VkBool32* pRequestedBools, const VkBool32* pAvailableBools, uint32_t count) {
	for (uint32_t i = 0; i < count; i++) {
		pEnabledBools[i] = pRequestedBools[i] && pAvailableBools[i];
		if (pRequestedBools[i] && !pAvailableBools[i]) {
			uintptr_t mbrOffset = (uintptr_t)&pRequestedBools[i] - (uintptr_t)mvkGetAddressOfFirstMember(pRequested);
			size_t mbrIdxOrd = (mbrOffset / sizeof(VkBool32)) + 1;
			// The unsupported feature is masked off _enabled* above either way; the only
			// effect of the error is the vkCreateDevice() result. The tolerate knob lets
			// apps that request a fixed feature set without checking availability proceed
			// with the (identical) masked device. See MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES.
			if (getMVKConfig().tolerateUnsupportedFeatures) {
				reportMessage(MVK_CONFIG_LOG_LEVEL_WARNING, "vkCreateDevice(): Requested physical device feature specified by the %zu%s flag in %s is not available on this device, and has been disabled (MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES).", mbrIdxOrd, mvk::getOrdinalSuffix(mbrIdxOrd), mvk::getTypeName(pRequested).c_str());
			} else {
				setConfigurationResult(reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCreateDevice(): Requested physical device feature specified by the %zu%s flag in %s is not available on this device.", mbrIdxOrd, mvk::getOrdinalSuffix(mbrIdxOrd), mvk::getTypeName(pRequested).c_str()));
			}
		}
	}
}

void MVKDevice::enableExtensions(const VkDeviceCreateInfo* pCreateInfo) {
	setConfigurationResult(_enabledExtensions.enable(pCreateInfo->enabledExtensionCount,
													 pCreateInfo->ppEnabledExtensionNames,
													 &_physicalDevice->_supportedExtensions));
}

// Create the command queues
void MVKDevice::initQueues(const VkDeviceCreateInfo* pCreateInfo) {
#if MVK_XCODE_16
	// The residency set exists for Metal argument buffers (resources reached through an argument
	// buffer are bound by no Metal bind call) AND for ray tracing on this driver, argument buffers or
	// not (internal architecture): a ray query dereferences the Metal acceleration
	// structures by resource ID and the convert kernel dereferences every BLAS range header by raw
	// device address, and no `setBuffer:` covers either. With argument buffers OFF the set was
	// never created, `makeResident()` was a no-op on nil, and a 64-instance CTS TLAS traversed
	// whatever happened to be resident — MEASURED: the same cases fail with argument buffers ON
	// under MVK_RESIDENCY_TEST_NO_SET=1. Residency sets are already a hard precondition of the
	// acceleration-structure feature (`_metalFeatures.accelerationStructures` above), so a device
	// that enabled VK_KHR_acceleration_structure can always create one. Scoped to the LOGICAL
	// device's enabled extension so an Off-mode device that never ray-traces pays nothing new.
	bool needsSetForRayTracing = _enabledExtensions.vk_KHR_acceleration_structure.enabled;
	bool needsSetForPlacementSparse = _physicalDevice->_metalFeatures.placementSparse;
	bool needsSetForAtomic64 = (bool)_enabledShaderAtomicInt64Features.shaderBufferInt64Atomics;
	if ((_physicalDevice->_isUsingMetalArgumentBuffers || needsSetForRayTracing || needsSetForPlacementSparse || needsSetForAtomic64) &&
		_physicalDevice->_metalFeatures.residencySets && !mvkResidencyTestNoSet()) {
		MTLResidencySetDescriptor *setDescriptor;
		setDescriptor = [MTLResidencySetDescriptor new];
		setDescriptor.label = @"Primary residency set";
		setDescriptor.initialCapacity = 256;

		NSError *error;
		_residencySet = [_physicalDevice->getMTLDevice() newResidencySetWithDescriptor:setDescriptor
																				 error:&error];
		if (error) {
			reportMessage(MVK_CONFIG_LOG_LEVEL_ERROR, "Error allocating residency set: %s", error.description.UTF8String);
		}
		[setDescriptor release];
	}
#endif

	auto qFams = _physicalDevice->getQueueFamilies();
	uint32_t qrCnt = pCreateInfo->queueCreateInfoCount;
	for (uint32_t qrIdx = 0; qrIdx < qrCnt; qrIdx++) {
		const VkDeviceQueueCreateInfo* pQFInfo = &pCreateInfo->pQueueCreateInfos[qrIdx];
		uint32_t qfIdx = pQFInfo->queueFamilyIndex;
		MVKQueueFamily* qFam = qFams[qfIdx];
		VkQueueFamilyProperties qfProps;
		qFam->getProperties(&qfProps);

		auto globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM; // Required to default to medium.
		for (const auto* next = (VkBaseInStructure*)pQFInfo->pNext; next; next = next->pNext) {
			switch (next->sType) {
				case VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: {
					auto* pGlobalPriorityInfo = (VkDeviceQueueGlobalPriorityCreateInfo*)next;
					globalPriority = pGlobalPriorityInfo->globalPriority;
					break;
				}
				default:
					break;
			}
		}

		if (globalPriority != VK_QUEUE_GLOBAL_PRIORITY_LOW && globalPriority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM &&
			globalPriority != VK_QUEUE_GLOBAL_PRIORITY_HIGH) {
			// Must report VK_ERROR_INITIALIZATION_FAILED only when globalPriorityQuery is enabled,
			// otherwise we can report VK_ERROR_NOT_PERMITTED instead.
			auto error = _enabledGlobalPriorityQueryFeatures.globalPriorityQuery ? VK_ERROR_INITIALIZATION_FAILED : VK_ERROR_NOT_PERMITTED;
			setConfigurationResult(reportError(error, "vkCreateDevice(): Unsupported global queue priority %u", globalPriority));
			return;
		}

		// Ensure an entry for this queue family exists
		uint32_t qfCntMin = qfIdx + 1;
		if (_queuesByQueueFamilyIndex.size() < qfCntMin) {
			_queuesByQueueFamilyIndex.resize(qfCntMin);
		}
		auto& queues = _queuesByQueueFamilyIndex[qfIdx];
		uint32_t qCnt = min(pQFInfo->queueCount, qfProps.queueCount);
		for (uint32_t qIdx = 0; qIdx < qCnt; qIdx++) {
			queues.push_back(new MVKQueue(this, qFam, qIdx, pQFInfo->pQueuePriorities[qIdx], globalPriority));
		}
	}
	if (usesSingleQueueSemaphores()) {
		MVKAssert(getTotalQueueCount() <= 1, "Single-queue semaphore mode supports at most 1 VkQueue across the device (got %u).", getTotalQueueCount());
	}
}

void MVKDevice::reservePrivateData(const VkDeviceCreateInfo* pCreateInfo) {
	size_t slotCnt = 0;
	for (const auto* next = (const VkBaseInStructure*)pCreateInfo->pNext; next; next = next->pNext) {
		switch (next->sType) {
			case VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO: {
				auto* pPDCreateInfo = (const VkDevicePrivateDataCreateInfo*)next;
				slotCnt += pPDCreateInfo->privateDataSlotRequestCount;
				break;
			}
			default:
				break;
		}
	}

	_privateDataSlots.reserve(slotCnt);
	_privateDataSlotsAvailability.reserve(slotCnt);
	for (uint32_t slotIdx = 0; slotIdx < slotCnt; slotIdx++) {
		_privateDataSlots.push_back(new MVKPrivateDataSlot(this));
		_privateDataSlotsAvailability.push_back(true);
	}
}

MVKMetalFXManager* MVKDevice::getMetalFXManager() {
	MVKMetalFXManager* mfx = _metalFXManager.load(std::memory_order_acquire);
	if (__builtin_expect(mfx != nullptr, 1)) { return mfx; }
	// Load MetalFX.framework via process-global std::call_once strictly OUTSIDE _metalFXInitLock.
	mvkEnsureMetalFXFrameworkLoaded();
	std::lock_guard<std::mutex> lock(_metalFXInitLock);
	mfx = _metalFXManager.load(std::memory_order_relaxed);
	if (!mfx) {
		mfx = new MVKMetalFXManager(this);
		_metalFXManager.store(mfx, std::memory_order_release);
	}
	return mfx;
}

MVKDevice::~MVKDevice() {
	waitAllQueueExecQueuesIdle();
	waitAsyncCompletionsIdle();

	if (MVKMetalFXManager* mfx = _metalFXManager.exchange(nullptr, std::memory_order_acq_rel)) {
		delete mfx;
	}

	if (_isPerformanceTracking) {
		auto perfLogStyle = getMVKConfig().activityPerformanceLoggingStyle;
		if (perfLogStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_DEVICE_LIFETIME) {
			MVKLogInfo("Device activity performance summary:");
			logPerformanceSummary();
		} else if (perfLogStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_DEVICE_LIFETIME_ACCUMULATE) {
			MVKLogInfo("Process activity performance summary:");
			logPerformanceSummary();
			MVKPerformanceStatistics perfSnap = {};
			getPerformanceStatistics(&perfSnap);
			lock_guard<mutex> procLock(_processPerformanceStatsLock);
			_processPerformanceStats = perfSnap;
		}
	}

	if (_liveDeviceToken) {
		_liveDeviceToken->store(nullptr, std::memory_order_release);
	}
	{
		std::lock_guard<std::mutex> lock(_sparseFinishMutex);
	}
	_sparseFinishCV.notify_all();
	if (_sparseEventListener && _sparseEventQueue) {
		dispatch_sync(_sparseEventQueue, ^{});
	}

	tearDownDescriptorBufferResources();

	for (auto& queues : _queuesByQueueFamilyIndex) {
		mvkDestroyContainerContents(queues);
	}
	drainAllDeferredResidencyAllocations();
	drainPersistentRaygenTelemetryQueue();
	if (_persistentBinaryArchiveCache) {
		_persistentBinaryArchiveCache->shutdownAndDestroy();
		_persistentBinaryArchiveCache = nullptr;
	}

	flushGPUQueueIntervals(true);
	if (const char* obsPath = getenv("MVK_PRESENT_OBS_FILE")) {
		if (*obsPath) {
			const uint64_t asyncState = _asyncCompletionState.load(std::memory_order_acquire);
			mvkAppendPresentObsFmt(obsPath,
			                       "BDARES calls=%llu bufs=%llu\nASCOND pooled=%llu unpooled=%llu\nASCOPY m0=%llu m1=%llu m2=%llu m3=%llu\nASYNCDRAIN calls=%llu latched=%u residual=%llu\n",
			                       (unsigned long long)_bdaUseResourceCalls.load(std::memory_order_relaxed),
			                       (unsigned long long)_bdaUseResourceBuffers.load(std::memory_order_relaxed),
			                       (unsigned long long)_asConditionPooledCount.load(std::memory_order_relaxed),
			                       (unsigned long long)_asConditionUnpooledCount.load(std::memory_order_relaxed),
			                       (unsigned long long)_asCopyVerticesModeCount[0].load(std::memory_order_relaxed),
			                       (unsigned long long)_asCopyVerticesModeCount[1].load(std::memory_order_relaxed),
			                       (unsigned long long)_asCopyVerticesModeCount[2].load(std::memory_order_relaxed),
			                       (unsigned long long)_asCopyVerticesModeCount[3].load(std::memory_order_relaxed),
			                       (unsigned long long)_asyncDrainCalls.load(std::memory_order_relaxed),
			                       (asyncState & kAsyncDrainWaitingBit) ? 1u : 0u,
			                       (unsigned long long)(asyncState & kAsyncDrainCountMask));
		}
	}

	if (_commandResourceFactory) { _commandResourceFactory->destroy(); }

    if (_gpuBufferAddressMap) { delete _gpuBufferAddressMap; }

#if MVK_ENABLE_TEST_KNOBS
	delete _testGlobalBarrierState;
	_testGlobalBarrierState = nullptr;
#endif
	[_encoderSerialFence release];

	if (_atomic64LockTableBuffer) {
		removeResidency(_atomic64LockTableBuffer);
		[_atomic64LockTableBuffer release];
	}

	if (_robustZeroMTLBuffer) {
		removeResidency(_robustZeroMTLBuffer);
		[_robustZeroMTLBuffer release];
	}

	// the null acceleration-structure range. Every descriptor set that holds
	// its address is a child object and is gone by now (VUID-vkDestroyDevice-device-05137).
	if (_nullASRangeMTLBuffer) {
		removeResidency(_nullASRangeMTLBuffer);
		[_nullASRangeMTLBuffer release];
	}

	// the emergency regions. ⚠ AFTER the command pools, which are destroyed by
	// the application before vkDestroyDevice (VUID-vkDestroyDevice-device-05137 requires every
	// child object to be gone), so no MVKMTLBufferAllocator can still be holding an
	// MVKMTLBufferAllocation over one of these buffers when this runs. A device-lifetime
	// allocation is a device-lifetime LEAK if this line is ever lost, which is why the
	// per-device accounting asserts live == 0 and liveBytes == 0 after vkDestroyDevice
	// rather than only asserting the create side.
	mvkDestroyDeviceEmergencyRegions(this, _emergencyMTLBuffers, _emergencyRegionLength);
	releaseFreeDrawICBs();

	if (_sparseEventListener) {
		[_sparseEventListener release];
		_sparseEventListener = nil;
	}
	if (_sparseEventQueue) {
		dispatch_release(_sparseEventQueue);
		_sparseEventQueue = nullptr;
	}

#if MVK_XCODE_16
	[_residencySet release];
#endif
	[_defaultMTLSamplerState release];
	[_dummyBlitMTLBuffer release];
	[_nullVertexMTLBuffer release];	//
	[_rtSchedulerMTLFunction release];
	[_rtSchedulerMTLFunctionSW release];
	[_rtSchedulerMTLFunctionTelemetry release];
	[_traceRaysConvertMTLComputePipelineState release];
	[_accStructConvertMTLComputePipelineState release];
	[_accStructConditionAABBsMTLComputePipelineState release];
	[_accStructTransposeTransformMTLComputePipelineState release];
	[_accStructCopyVerticesMTLComputePipelineState release];
	[_accStructCopyHeaderMTLComputePipelineState release];
	[_accStructFloorCompactedSizeMTLComputePipelineState release];
	[_accStructSerializeMTLComputePipelineState release];
	[_accStructDeserializeMTLComputePipelineState release];
	[_accStructSerializedSizeMTLComputePipelineState release];
	[_rtPatchHitSBTHandlesMTLComputePipelineState release];
	[_rtPatchHitSBTHandlesIndirect2MTLComputePipelineState release];
	[_rtCompactHitSBTIFBMTLComputePipelineState release];
	[_rtCompactHitSBTIFBIndirect2MTLComputePipelineState release];

	stopAutoGPUCapture(MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_DEVICE);

	if (!_capturePipeFileName.empty()) { unlink(_capturePipeFileName.c_str()); }

	mvkDestroyContainerContents(_privateDataSlots);

	if (mvkDescBufTestIdleCounters()) {
		const uint64_t bound = _descriptorBufferState ? _descriptorBufferState->boundBuffers.load(std::memory_order_relaxed) : 0ull;
		const uint64_t offsets = _descriptorBufferState ? _descriptorBufferState->setOffsets.load(std::memory_order_relaxed) : 0ull;
		const uint64_t writes = _descriptorBufferState ? _descriptorBufferState->descriptorWrites.load(std::memory_order_relaxed) : 0ull;
		fprintf(stderr, "DBIDLE state=%d bound=%llu offsets=%llu writes=%llu\n",
				_descriptorBufferState ? 1 : 0,
				(unsigned long long)bound,
				(unsigned long long)offsets,
				(unsigned long long)writes);
#if MVK_ENABLE_TEST_KNOBS
		if (_descriptorBufferState) {
			fprintf(stderr, "DBTEXEL l1=%llu l2=%llu l3=%llu\n",
					(unsigned long long)_descriptorBufferState->texelL1Hits.load(std::memory_order_relaxed),
					(unsigned long long)_descriptorBufferState->texelL2Hits.load(std::memory_order_relaxed),
					(unsigned long long)_descriptorBufferState->texelL3Hits.load(std::memory_order_relaxed));
		}
#endif
	}
	if (_descriptorBufferState) {
		delete _descriptorBufferState;
		_descriptorBufferState = nullptr;
	}

	// LR record: the live-resource ledger's closing balance, emitted LAST so every other release in
	// this destructor has already run.
	//
	// ⚠ THIS BOOKKEEPING HAS EFFECTIVELY NEVER EXECUTED ON APPLE-SILICON macOS >= 15. `enabled` is
	// false unless argument buffers are off (no residency set) AND liveCheckAllResources is on, so
	// a runtime assertion over it is satisfied by an EMPTY SET in every ordinary run — coverage
	// that measures nothing. `adds` is in the record precisely so a gate can tell "clean" from
	// "never switched on": a disabled ledger reports 0/0/0.
	//
	// entries vs refsum: remove() erases only at count 1, so a stray add and a skipped remove both
	// leave ONE entry. Only the refcount sum separates them. Report both, always.
	// Local, because mvkPresentObsPath() is file-static in MVKImage.mm. Same variable, same
	// read-once-at-first-use semantics; the channel is off unless MVK_PRESENT_OBS_FILE is set.
	static const char* const obsPathForLR = [] {
		const char* s = getenv("MVK_PRESENT_OBS_FILE");
		return (s && *s) ? s : nullptr;
	}();
	if (const char* obsPath = obsPathForLR) {
		size_t texEntries = 0; uint64_t texRefSum = 0, texAdds = 0;
		_liveResources.stats(texEntries, texRefSum, texAdds);
		mvkAppendPresentObsFmt(obsPath, "LR enabled=%d tex_live=%zu tex_refsum=%llu tex_adds=%llu\n",
		                       (int)_liveResources.enabled, texEntries,
		                       (unsigned long long)texRefSum, (unsigned long long)texAdds);
	}

	MVKLogInfo("Destroyed VkDevice on GPU %s with %d Vulkan extensions enabled.",
			   getName(), _enabledExtensions.getEnabledCount());
}


#pragma mark -
#pragma mark Support functions

NSArray<id<MTLDevice>>* mvkGetAvailableMTLDevicesArray(MVKInstance* instance) {
	NSMutableArray* mtlDevs = [NSMutableArray array];	// autoreleased

#if MVK_MACOS
	NSArray* rawMTLDevs = [MTLCopyAllDevices() autorelease];
	bool forceLowPower = mvkGetMVKConfig(instance).forceLowPowerGPU;

	// Populate the array of appropriate MTLDevices
	for (id<MTLDevice> md in rawMTLDevs) {
		if ( !forceLowPower || md.isLowPower ) { [mtlDevs addObject: md]; }
	}

	// Sort by power
	[mtlDevs sortUsingComparator: ^(id<MTLDevice> md1, id<MTLDevice> md2) {
		BOOL md1IsLP = md1.isLowPower;
		BOOL md2IsLP = md2.isLowPower;

		if (md1IsLP == md2IsLP) {
			// If one device is headless and the other one is not, select the
			// one that is not headless first.
			BOOL md1IsHeadless = md1.isHeadless;
			BOOL md2IsHeadless = md2.isHeadless;
			if (md1IsHeadless == md2IsHeadless ) {
				return NSOrderedSame;
			}
			return md2IsHeadless ? NSOrderedAscending : NSOrderedDescending;
		}

		return md2IsLP ? NSOrderedAscending : NSOrderedDescending;
	}];

	// If the survey found at least one device, return the array.
	if (mtlDevs.count) { return mtlDevs; }

#endif	// MVK_MACOS

	// For other OS's, or for macOS if the survey returned empty, use the default device.
	id<MTLDevice> md = [MTLCreateSystemDefaultDevice() autorelease];
	if (md) { [mtlDevs addObject: md]; }

	return mtlDevs;		// retained
}

uint64_t mvkGetLocationID(id<MTLDevice> mtlDevice) {
	uint64_t hash = 0;

#if MVK_MACOS && !MVK_MACCAT
	// All of these device properties were added at the same time,
	// so only need to check for the presence of one of them.
	uint64_t val;

	val = mtlDevice.location;
	hash = mvkHash(&val, 1, hash);

	val = mtlDevice.locationNumber;
	hash = mvkHash(&val, 1, hash);

	val = mtlDevice.peerGroupID;
	hash = mvkHash(&val, 1, hash);

	val = mtlDevice.peerIndex;
	hash = mvkHash(&val, 1, hash);
#endif

	return hash;
}

namespace {
enum : uint32_t {
	kMVKEmuLogSamplerReduction    = 1u << 0,
	kMVKEmuLogSamplerLodBias      = 1u << 1,
	kMVKEmuLogSamplerLodBiasDrop  = 1u << 2,
	kMVKEmuLogSparseBinding       = 1u << 3,
	kMVKEmuLogForcedDepthBounds   = 1u << 4,
	kMVKEmuLogRTPipelineCompute   = 1u << 5,
	kMVKEmuLogRTPipelineDualPass  = 1u << 6,
	kMVKEmuLogRTSWRayQuery        = 1u << 7,
	kMVKEmuLogRTSWForcedKnob           = 1u << 8,
	kMVKEmuLogUntrackedBufferHeapFallback = 1u << 9,
};
}

void MVKDevice::warnSamplerReductionEmulationUse(uint32_t mode) {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogSamplerReduction, std::memory_order_relaxed) & kMVKEmuLogSamplerReduction) == 0u) {
		reportWarning(VK_SUCCESS,
					  "VK_EXT_sampler_filter_minmax: VkSampler created with shader-emulated %s reduction; "
					  "pipelines sampling this descriptor compile and dispatch a multi-tap gather twin. Reported once per device.",
					  (mode == 1u) ? "MIN" : "MAX");
	}
}

void MVKDevice::noteSamplerLodBiasEmulated(float bias) {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogSamplerLodBias, std::memory_order_relaxed) & kMVKEmuLogSamplerLodBias) == 0u) {
		MVKLogInfo("VkSampler created with shader-emulated mipLodBias (%.3f) packed into MVKSamplerRecord. Reported once per device.",
				   bias);
	}
}

void MVKDevice::warnSamplerLodBiasDropped(float bias) {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogSamplerLodBiasDrop, std::memory_order_relaxed) & kMVKEmuLogSamplerLodBiasDrop) == 0u) {
		reportWarning(VK_SUCCESS,
					  "VkSampler created with non-zero mipLodBias (%.3f), which Metal ignores below MTLGPUFamilyApple10 "
					  "unless shader sampler-record emulation is active for that sampler. Reported once per device.",
					  bias);
	}
}

void MVKDevice::warnSparseBindingEmulationUse() {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogSparseBinding, std::memory_order_relaxed) & kMVKEmuLogSparseBinding) == 0u) {
		reportWarning(VK_SUCCESS,
					  "MVK_CONFIG_EMULATE_SPARSE_BINDING=1: allocating full resident backing upfront for sparse VkBuffer; "
					  "vkQueueBindSparse() is a synchronization-only no-op and host vkMapMemory() writes to separate "
					  "VkDeviceMemory allocations will not alias this buffer. Reported once per device.");
	}
}

void MVKDevice::warnUntrackedBufferHeapFallback() {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogUntrackedBufferHeapFallback, std::memory_order_relaxed) & kMVKEmuLogUntrackedBufferHeapFallback) == 0u) {
		reportWarning(VK_SUCCESS,
					  "VkBuffer bound to an Untracked MTLHeap is falling back to Tracked MTLStorageMode/MTLHazardTrackingModeTracked "
					  "due to external/host/dedicated-buffer hazard guards. Reported once per device.");
	}
}

MTLSharedEventListener* MVKDevice::getSparseSharedEventListener() {
	std::lock_guard<std::mutex> lock(_sparseLock);
	if (!_sparseEventListener) {
		if (!_sparseEventQueue) {
			_sparseEventQueue = dispatch_queue_create("MoltenVK.SparseSyncEvent", DISPATCH_QUEUE_SERIAL);
		}
		_sparseEventListener = _sparseEventQueue ? [[MTLSharedEventListener alloc] initWithDispatchQueue: _sparseEventQueue] : nil;
	}
	return _sparseEventListener;
}

void MVKDevice::notifySparseFinishWaiters() {
	{
		std::lock_guard<std::mutex> lock(_sparseFinishMutex);
	}
	_sparseFinishCV.notify_all();
}

bool mvkSparseTestLatchAliasCount() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool v = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_LATCH_ALIAS_COUNT"));
	return v;
#else
	return false;
#endif
}

bool mvkSparseTestUnscopedAliasBarrier() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool v = mvkTestKnobOn(getenv("MVK_SPARSE_TEST_UNSCOPED_ALIAS_BARRIER"));
	return v;
#else
	return false;
#endif
}

bool MVKDevice::waitForQueueSparseSeqOnHost(MVKQueue* queue, uint64_t targetSeq) {
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	if (!queue || targetSeq == 0 || getConfigurationResult() != VK_SUCCESS) {
		return getConfigurationResult() == VK_SUCCESS;
	}
	id<MTLSharedEvent> syncEvent = queue->getSparseSyncEvent();
	if (!syncEvent) { return getConfigurationResult() == VK_SUCCESS; }
	while (getConfigurationResult() == VK_SUCCESS &&
		   queue->getLastFinishedSparseSeq() < targetSeq &&
		   syncEvent.signaledValue < targetSeq) {
		std::unique_lock<std::mutex> lock(_sparseFinishMutex);
		if (getConfigurationResult() != VK_SUCCESS ||
			queue->getLastFinishedSparseSeq() >= targetSeq ||
			syncEvent.signaledValue >= targetSeq) {
			break;
		}
		_sparseFinishCV.wait_for(lock, std::chrono::microseconds(100));
	}
#else
	(void)queue;
	(void)targetSeq;
#endif
	return getConfigurationResult() == VK_SUCCESS;
}

bool MVKDevice::waitForQueueSparseHostFinish(MVKQueue* queue) {
	if (!queue || getConfigurationResult() != VK_SUCCESS) {
		return getConfigurationResult() == VK_SUCCESS;
	}
	while (getConfigurationResult() == VK_SUCCESS &&
		   queue->hasInFlightSparseSubmissions()) {
		std::unique_lock<std::mutex> lock(_sparseFinishMutex);
		if (getConfigurationResult() != VK_SUCCESS ||
			!queue->hasInFlightSparseSubmissions()) {
			break;
		}
		_sparseFinishCV.wait_for(lock, std::chrono::microseconds(100));
	}
	return getConfigurationResult() == VK_SUCCESS;
}

#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
bool MVKDevice::drainDeviceMTL3WorkBeforeSparseBind(MVKQueue* sparseQueue,
													id<MTL4CommandQueue> q4,
													bool needsOpaquePreFlush,
													bool hasPendingTimelineWait,
													MVKSparsePreFlushFn preFlushFn,
													void* preFlushCtx,
													bool& outAnyPreCBTimelineWait,
													VkResult& outErr) {
	outErr = VK_SUCCESS;
	outAnyPreCBTimelineWait = false;
	if (!q4) { return true; }

	struct MVKSparsePreDrainWait {
		id<MTLEvent> event = nil;
		uint64_t seq = 0;
	};
	MVKSmallVector<MVKSparsePreDrainWait, 8> preWaits;
	MVKSmallVector<id<MTLCommandBuffer>, 8> preCBs;
	MVKSmallVector<MVKQueue*, 8> preCBQueues;
	bool preDrainAllocFailed = false;
	bool preDrainEventMissing = false;
	{
		std::lock_guard<std::mutex> submitLock(_sparseSubmitMutex);
		for (auto& queues : _queuesByQueueFamilyIndex) {
			for (MVKQueue* q : queues) {
				if (!q) { continue; }
				bool isSparseQ = (q == sparseQueue);
				id<MTLSharedEvent> qPreEv = q->getSparsePreDrainEvent();
				uint64_t wfSeq = 0;
				uint64_t wfMfxSeq = 0;
				uint64_t preMfxWaitSeq = 0;
				bool qBlocked = false;
				bool qHadWork = false;
				{
					std::lock_guard<std::mutex> drainLock(q->getMTL3DrainMutex());
					qBlocked = q->hasPendingTimelineWait() || (q->getPendingSparseTimelineWaitCount() > 0);
					wfSeq = q->getLastWaitFreePreDrainSeq();
					wfMfxSeq = q->getLastWaitFreeCommittedMetalFXSeq();
					preMfxWaitSeq = qBlocked ? wfMfxSeq : q->peekCommittedMetalFXPostEventSeq();
					if (!qBlocked) {
						qHadWork = q->exchangeMTL3HasWorkSinceSparseSync(false);
					}
				}
				if (qBlocked) {
					if (wfSeq > 0) {
						if (!qPreEv) {
							preDrainEventMissing = true;
							preDrainAllocFailed = true;
							break;
						}
						preWaits.push_back({ qPreEv, wfSeq });
					}
					if (wfMfxSeq > 0) {
						if (id<MTLEvent> mfxEv = q->getMetalFXSyncEvent()) {
							preWaits.push_back({ mfxEv, wfMfxSeq });
						}
					}
					if (!isSparseQ || !needsOpaquePreFlush) {
						if (isSparseQ && hasResidencySet()) {
							// Preserve MVKQueue::getMTLCommandBuffer() and host-signal wakeups in MVKSync.mm as the flushResidencySet() call sites (residency policy invariant).
							id<MTLCommandBuffer> flushCB = q->getMTLCommandBuffer(kMVKCommandUseQueueSubmit);
							if (!flushCB) {
								preDrainAllocFailed = true;
								break;
							}
							[flushCB commit];
						}
						continue;
					}
				} else if (!qHadWork && !(isSparseQ && (needsOpaquePreFlush || hasResidencySet()))) {
					continue;
				}
				if (!qPreEv) {
					preDrainEventMissing = true;
					preDrainAllocFailed = true;
					break;
				}
				// Preserve MVKQueue::getMTLCommandBuffer() and host-signal wakeups in MVKSync.mm as the flushResidencySet() call sites (residency policy invariant).
				id<MTLCommandBuffer> preCB = isSparseQ
											 ? q->getMTLCommandBuffer(kMVKCommandUseQueueSubmit)
											 : q->createPreDrainMTLCommandBuffer();
				if (!preCB) {
					preDrainAllocFailed = true;
					break;
				}
				if (preMfxWaitSeq > 0) {
					q->encodeMetalFXPostEventWaitValue(preCB, preMfxWaitSeq);
				}
				if (isSparseQ && needsOpaquePreFlush && preFlushFn) {
					preFlushFn(preFlushCtx, preCB);
				}
				{
					std::lock_guard<std::mutex> drainLock(q->getMTL3DrainMutex());
					const bool qBlockedNow = q->hasPendingTimelineWait() || (q->getPendingSparseTimelineWaitCount() > 0);
					wfSeq = q->getLastWaitFreePreDrainSeq();
					if ((!isSparseQ || !needsOpaquePreFlush) && qBlockedNow) {
						if (qHadWork) { q->noteMTL3WorkSubmitted(); }
						if (wfSeq > 0) { preWaits.push_back({ qPreEv, wfSeq }); }
						const uint64_t wfMfxNow = q->getLastWaitFreeCommittedMetalFXSeq();
						if (wfMfxNow > 0) {
							if (id<MTLEvent> mfxEv = q->getMetalFXSyncEvent()) {
								preWaits.push_back({ mfxEv, wfMfxNow });
							}
						}
						[preCB commit];
						continue;
					}
					if (isSparseQ) {
						q->exchangeMTL3HasWorkSinceSparseSync(false);
					}
					const bool preCBWaitBlocked = isSparseQ && needsOpaquePreFlush && (qBlockedNow || hasPendingTimelineWait);
					if (preCBWaitBlocked) {
						outAnyPreCBTimelineWait = true;
						if (auto tlCounter = q->getPendingTimelineWaitCounter()) {
							tlCounter->fetch_add(1, std::memory_order_acq_rel);
							[preCB addCompletedHandler: ^(id<MTLCommandBuffer>) {
								tlCounter->fetch_sub(1, std::memory_order_acq_rel);
							}];
						}
					}
					const uint64_t postMfxWaitSeq = (!qBlockedNow && !preCBWaitBlocked)
														? q->peekCommittedMetalFXPostEventSeq()
														: q->getLastWaitFreeCommittedMetalFXSeq();
					if (postMfxWaitSeq > preMfxWaitSeq) {
						q->encodeMetalFXPostEventWaitValue(preCB, postMfxWaitSeq);
					}
					// Signal each queue's independent pre-drain event with zero cross-queue chaining
					// so an unsatisfied wait on queue i cannot deadlock a signaler on queue j.
					uint64_t qSeq = q->allocateSparsePreDrainSeq();
					[preCB encodeSignalEvent: qPreEv value: qSeq];
					if (!qBlockedNow && !preCBWaitBlocked) {
						q->advanceLastWaitFreePreDrainSeq(qSeq);
					}
					[preCB commit];
					preCBs.push_back([preCB retain]);
					preCBQueues.push_back(q);
					preWaits.push_back({ qPreEv, qSeq });
				}
			}
			if (preDrainAllocFailed) { break; }
		}
	}

	if (preDrainAllocFailed) {
		for (const auto& w : preWaits) {
			[q4 waitForEvent: w.event value: w.seq];
		}
		for (id<MTLCommandBuffer> cb : preCBs) {
			[cb release];
		}
		outErr = reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
							 preDrainEventMissing
							 ? "vkQueueBindSparse(): Failed to allocate Metal sparse pre-drain event."
							 : "vkQueueBindSparse(): Failed to allocate Metal pre-drain command buffer.");
		return false;
	}
	if (!hasPendingTimelineWait && !outAnyPreCBTimelineWait && getConfigurationResult() == VK_SUCCESS) {
		for (size_t i = 0; i < preCBs.size(); ++i) {
			MVKQueue* cbQ = preCBQueues[i];
			if (cbQ && !cbQ->hasPendingTimelineWait() && cbQ->getPendingSparseTimelineWaitCount() == 0) {
				[preCBs[i] waitUntilCompleted];
			}
		}
	}
	for (id<MTLCommandBuffer> cb : preCBs) {
		[cb release];
	}
	for (const auto& w : preWaits) {
		[q4 waitForEvent: w.event value: w.seq];
	}
	return true;
}
#endif

void MVKDevice::consumeSparseSyncForSubmission(MVKQueue* queue, MVKQueueCommandBufferSubmission* sub) {
	if (!queue || !sub || !hasAnySparseBind() || getConfigurationResult() != VK_SUCCESS) { return; }
#if MVK_XCODE_26_4 && !MVK_OS_SIMULATOR
	id<MTLCommandBuffer> waitCB = nil;
	for (auto& queues : _queuesByQueueFamilyIndex) {
		for (MVKQueue* srcQ : queues) {
			if (!srcQ) { continue; }
			uint64_t pendingSeq = srcQ->getPendingSparseSeq();
			uint32_t srcSlot = srcQ->getSparseQueueSlot();
			if (pendingSeq == 0 || srcSlot >= MVKQueue::kMaxSparseQueues ||
				pendingSeq <= queue->getConsumedSparseSeq(srcSlot)) {
				continue;
			}
			id<MTLSharedEvent> syncEvent = srcQ->getSparseSyncEvent();
			bool tlBlocked = srcQ->isSparseTimelineBlocked(pendingSeq);
			// While srcQ's bindSparse is still waiting behind an unsatisfied timeline semaphore on GPU,
			// never inject implicit syncEvent barriers onto unrelated/signaler-queue submissions,
			// but still wait on any earlier wait-free sparse bind on srcQ if not yet consumed.
			if (tlBlocked && (!syncEvent || syncEvent.signaledValue < pendingSeq)) {
				uint64_t unblockedSeq = srcQ->getLastNonTimelineBlockedSparseSeq();
				if (unblockedSeq > queue->getConsumedSparseSeq(srcSlot)) {
					pendingSeq = unblockedSeq;
					tlBlocked = false;
				} else {
					continue;
				}
			}
			if (!tlBlocked) {
				if (!waitForQueueSparseSeqOnHost(srcQ, pendingSeq)) {
					sub->setConfigurationResult(getConfigurationResult());
					return;
				}
			}
			if (!waitCB) {
				waitCB = sub->getActiveMTLCommandBuffer();
				if (!waitCB) {
					sub->setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
															"vkQueueSubmit(): Failed to allocate Metal command buffer for sparse sync wait."));
					return;
				}
			}
			if (syncEvent) {
				[waitCB encodeWaitForEvent: syncEvent value: pendingSeq];
			}
			queue->advanceConsumedSparseSeq(srcSlot, pendingSeq);
		}
	}
#endif
}

void MVKDevice::warnForcedDepthBoundsSkipped(float minBound, float maxBound) {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogForcedDepthBounds, std::memory_order_relaxed) & kMVKEmuLogForcedDepthBounds) == 0u) {
		reportWarning(VK_SUCCESS,
					  "MVK_CONFIG_FORCE_DEPTH_BOUNDS=1: skipping active narrowing depth-bounds test [%.3f, %.3f] "
					  "because hardware depth bounds testing requires MTLGPUFamilyApple10+. Reported once per device.",
					  minBound, maxBound);
	}
}

void MVKDevice::noteRayTracingPipelineCreated(MVKRTSWTraversalReason swReason, bool dualPassHW) {
	if ((_emulationLogMask.fetch_or(kMVKEmuLogRTPipelineCompute, std::memory_order_relaxed) & kMVKEmuLogRTPipelineCompute) == 0u) {
		MVKLogInfo("VK_KHR_ray_tracing_pipeline lowered to Metal compute scheduler + MTLVisibleFunctionTable. Reported once per device.");
	}
	if (dualPassHW &&
		(_emulationLogMask.fetch_or(kMVKEmuLogRTPipelineDualPass, std::memory_order_relaxed) & kMVKEmuLogRTPipelineDualPass) == 0u) {
		MVKLogInfo("VK_KHR_ray_tracing_pipeline procedural intersection stages using dual-pass native hardware IFB traversal "
				   "(zero-copy plain-triangle + SBT+0 when no any-hit; planar 64B-aligned compact banks on Apple10+ or SBT+8/SBT+0 on < Apple10). Reported once per device.");
	}
	switch (swReason) {
		case MVKRTSWTraversalReason::None:
			break;
		case MVKRTSWTraversalReason::RayQueryInTraversalStage:
			if ((_emulationLogMask.fetch_or(kMVKEmuLogRTSWRayQuery, std::memory_order_relaxed) & kMVKEmuLogRTSWRayQuery) == 0u) {
				reportWarning(VK_SUCCESS,
							  "VK_KHR_ray_tracing_pipeline stage reaches OpRayQuery* inside an any-hit or intersection shader, "
							  "which Metal intersection functions forbid; lowering ray traversal to intersection_query + "
							  "MTLVisibleFunctionTable candidate loop. Reported once per device.");
			}
			break;
		case MVKRTSWTraversalReason::ForcedByTestKnob:
#if MVK_ENABLE_TEST_KNOBS
			if ((_emulationLogMask.fetch_or(kMVKEmuLogRTSWForcedKnob, std::memory_order_relaxed) & kMVKEmuLogRTSWForcedKnob) == 0u) {
				reportWarning(VK_SUCCESS,
							  "VK_KHR_ray_tracing_pipeline lowered to intersection_query + MTLVisibleFunctionTable candidate loop "
							  "via MVK_RTPIPE_TEST_FORCE_SW_TRAVERSAL=1. Reported once per device.");
			}
#endif
			break;
	}
}

void MVKDevice::noteObservedLodBiasBinding(uint64_t dslSamplerHash, uint64_t bitMask) {
	if (dslSamplerHash == 0 || bitMask == 0) { return; }
	std::lock_guard<std::mutex> lock(_observedSamplerMasksLock);
	_observedLodBiasMasks[dslSamplerHash] |= bitMask;
}

uint64_t MVKDevice::getObservedLodBiasMask(uint64_t dslSamplerHash) const {
	if (dslSamplerHash == 0) { return 0; }
	std::lock_guard<std::mutex> lock(_observedSamplerMasksLock);
	auto it = _observedLodBiasMasks.find(dslSamplerHash);
	return (it != _observedLodBiasMasks.end()) ? it->second : 0ull;
}

void MVKDevice::noteObservedReductionBinding(uint64_t dslSamplerHash, uint64_t bitMask) {
	if (dslSamplerHash == 0 || bitMask == 0) { return; }
	std::lock_guard<std::mutex> lock(_observedSamplerMasksLock);
	_observedReductionMasks[dslSamplerHash] |= bitMask;
}

uint64_t MVKDevice::getObservedReductionMask(uint64_t dslSamplerHash) const {
	if (dslSamplerHash == 0) { return 0; }
	std::lock_guard<std::mutex> lock(_observedSamplerMasksLock);
	auto it = _observedReductionMasks.find(dslSamplerHash);
	return (it != _observedReductionMasks.end()) ? it->second : 0ull;
}

id<MTLIndirectCommandBuffer> MVKDevice::acquirePooledDrawICB(bool isMesh, uint32_t bucket, bool& outContended) {
	if (MVKDeviceDrawICBPool::slotCapForBucket(bucket, isMesh) == 0) {
		outContended = false;
		return nil;
	}
	if (!_drawICBPoolLock.try_lock()) {
		outContended = true;
		_drawICBPoolLock.lock();
	} else {
		outContended = false;
	}
	auto& pool = isMesh ? _meshDrawsICBs : _plainDrawsICBs;
	uint8_t& n = pool.counts[bucket];
	id<MTLIndirectCommandBuffer> hit = nil;
	if (n > 0) {
		hit = pool.icbs[bucket][--n];
		pool.icbs[bucket][n] = nil;
		uint64_t bytes = MVKDeviceDrawICBPool::bytesForBucket(bucket, isMesh);
		_retainedDrawICBBytes = (_retainedDrawICBBytes >= bytes) ? (_retainedDrawICBBytes - bytes) : 0;
	}
	_drawICBPoolLock.unlock();
	return hit;
}

bool MVKDevice::returnPooledDrawICB(bool isMesh, uint32_t bucket, id<MTLIndirectCommandBuffer> icb) {
	if (!icb) { return false; }
	uint32_t cap = MVKDeviceDrawICBPool::slotCapForBucket(bucket, isMesh);
	if (cap == 0) { return false; }
	uint64_t bytes = MVKDeviceDrawICBPool::bytesForBucket(bucket, isMesh);
	std::lock_guard<std::mutex> lock(_drawICBPoolLock);
	auto& pool = isMesh ? _meshDrawsICBs : _plainDrawsICBs;
	uint8_t& n = pool.counts[bucket];
	if (n < cap && (_retainedDrawICBBytes + bytes) <= MVKDeviceDrawICBPool::kMaxRetainedBytes) {
		pool.icbs[bucket][n++] = icb;
		_retainedDrawICBBytes += bytes;
		return true;
	}
	return false;
}

void MVKDevice::releaseFreeDrawICBs() {
	std::lock_guard<std::mutex> lock(_drawICBPoolLock);
	for (auto* pool : { &_meshDrawsICBs, &_plainDrawsICBs }) {
		for (uint32_t b = 0; b < MVKDeviceDrawICBPool::kBucketCount; b++) {
			for (uint32_t i = 0; i < pool->counts[b]; i++) {
				[pool->icbs[b][i] release];
				pool->icbs[b][i] = nil;
			}
			pool->counts[b] = 0;
		}
	}
	_retainedDrawICBBytes = 0;
}

void MVKDevice::waitAllQueueExecQueuesIdle() {
	for (auto& queues : _queuesByQueueFamilyIndex) {
		for (MVKQueue* q : queues) {
			if (q) { q->waitExecQueueIdle(); }
		}
	}
}

void MVKDevice::waitAsyncCompletionsIdle() {
	if (mvkSyncTestSkipDeviceAsyncDrain() || MVKQueue::isInCompletionCallback()) { return; }
	MVKUniqueLock lock(_asyncCompletionMutex);
	if (mvkSyncTestLatchAsyncDrain()) {
		uint64_t prev = _asyncCompletionState.fetch_or(kAsyncDrainWaitingBit, std::memory_order_acq_rel);
		if ((prev & kAsyncDrainCountMask) == 0) {
			_asyncCompletionsDrained = true;
			_asyncDrainCalls.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		while (!_asyncCompletionsDrained) {
			_asyncCompletionCV.wait(lock.raw());
		}
		_asyncDrainCalls.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	while ((_asyncDrainTargetEpoch - _asyncDrainedEpoch) >= (kAsyncDrainGenMask / 2u) ||
		   (_asyncCompletionState.load(std::memory_order_acquire) & kAsyncDrainNotifiersMask) != 0) {
		_asyncCompletionCV.wait(lock.raw());
	}
	_asyncDrainWaiters++;
	const uint64_t myEpoch = ++_asyncDrainTargetEpoch;
	const uint32_t myGen = static_cast<uint32_t>(myEpoch & kAsyncDrainGenMask);
	uint64_t expected = _asyncCompletionState.load(std::memory_order_acquire);
	uint64_t desired = 0;
	do {
		desired = (expected & (kAsyncDrainNotifiersMask | kAsyncDrainCountMask))
				| kAsyncDrainWaitingBit
				| (uint64_t(myGen) << kAsyncDrainGenShift);
	} while (!_asyncCompletionState.compare_exchange_weak(
				 expected, desired, std::memory_order_acq_rel, std::memory_order_acquire));

	if ((desired & kAsyncDrainCountMask) != 0) {
		while (_asyncDrainedEpoch < myEpoch ||
			   (_asyncCompletionState.load(std::memory_order_acquire) & kAsyncDrainNotifiersMask) != 0) {
			_asyncCompletionCV.wait(lock.raw());
		}
	} else {
		while ((_asyncCompletionState.load(std::memory_order_acquire) & kAsyncDrainNotifiersMask) != 0) {
			_asyncCompletionCV.wait(lock.raw());
		}
		if (_asyncDrainedEpoch < myEpoch) {
			_asyncDrainedEpoch = myEpoch;
			if (_asyncDrainWaiters > 1) {
				_asyncCompletionCV.notify_all();
			}
		}
	}
	if (--_asyncDrainWaiters == 0) {
		uint64_t clr = _asyncCompletionState.load(std::memory_order_acquire);
		while ((clr & kAsyncDrainWaitingBit) &&
			   !_asyncCompletionState.compare_exchange_weak(
				   clr, clr & ~kAsyncDrainWaitingBit,
				   std::memory_order_acq_rel, std::memory_order_acquire)) {}
		_asyncCompletionsDrained = false;
	}
	_asyncDrainCalls.fetch_add(1, std::memory_order_relaxed);
}

void MVKDevice::recordCommandBufferCompletionPerf(uint64_t startTime, id<MTLCommandBuffer> mtlCB) {
	if (!_isPerformanceTracking) { return; }
	updateActivityPerformance(_performanceStats.queue.mtlCommandBufferExecution, mvkGetElapsedMilliseconds(startTime));
	if (mtlCB) {
		const double gpuStart = mtlCB.GPUStartTime;
		const double gpuEnd = mtlCB.GPUEndTime;
		if (std::isfinite(gpuStart) && std::isfinite(gpuEnd) && gpuStart > 0.0 && gpuEnd > gpuStart && gpuEnd < 1.8e10) {
			updateActivityPerformance(_performanceStats.device.mtlCommandBufferGPUExecution, (gpuEnd - gpuStart) * 1000.0);
		}
	}
}

void MVKDevice::MVKGPUIntervalRecorder::flush(bool blocking) {
	if (obsPath.empty()) { return; }
	if (!blocking && pendingCount.load(std::memory_order_acquire) == 0u) { return; }

	std::vector<MVKGPUCBInterval> localScratch;
	std::string localOutBuf;
	{
		MVKUniqueLock lock(_flushStateLock);
		if (!blocking) {
			if (_flushInProgress) { return; }
		} else {
			while (_flushInProgress) {
				_flushCV.wait(lock.raw());
			}
		}
		_flushInProgress = true;
		localScratch.swap(_scratch);
		localOutBuf.swap(_outBuf);
	}

	struct FlushResetGuard {
		MVKGPUIntervalRecorder* rec;
		std::vector<MVKGPUCBInterval>& localScratch;
		std::string& localOutBuf;
		~FlushResetGuard() {
			localScratch.clear();
			localOutBuf.clear();
			{
				std::lock_guard<std::mutex> lock(rec->_flushStateLock);
				rec->_scratch.swap(localScratch);
				rec->_outBuf.swap(localOutBuf);
				rec->_flushInProgress = false;
			}
			rec->_flushCV.notify_all();
		}
	} flushGuard{this, localScratch, localOutBuf};

	_highWater.store(false, std::memory_order_release);
	localOutBuf.clear();
	for (uint32_t qf = 0; qf < kMVKQueueFamilyCount; qf++) {
		localScratch.clear();
		uint64_t drops = 0;
		rings[qf].drainTo(localScratch, drops, pendingCount);
		for (const MVKGPUCBInterval& entry : localScratch) {
			char line[128];
			int len = snprintf(line, sizeof(line), "G,%u,%u,%llu,%llu\n",
							   entry.qfIdx, entry.qIdx,
							   (unsigned long long)entry.gpuStartNs,
							   (unsigned long long)entry.gpuEndNs);
			if (len > 0) {
				localOutBuf.append(line, (size_t)std::min<int>(len, (int)sizeof(line) - 1));
			}
		}
		if (drops > 0u) {
			char line[96];
			int len = snprintf(line, sizeof(line), "G_DROP,%u,%llu\n", qf, (unsigned long long)drops);
			if (len > 0) {
				localOutBuf.append(line, (size_t)std::min<int>(len, (int)sizeof(line) - 1));
			}
		}
	}

	if (!localOutBuf.empty()) {
		mvkAppendPresentObsBytes(obsPath.c_str(), localOutBuf.data(), localOutBuf.size());
	}
}

void MVKDevice::noteASConditionAllocation(bool pooled) {
	if (pooled) {
		_asConditionPooledCount.fetch_add(1, std::memory_order_relaxed);
	} else {
		_asConditionUnpooledCount.fetch_add(1, std::memory_order_relaxed);
	}
}

void MVKDevice::noteASCopyVerticesMode(uint32_t mode) {
	if (mode < 4u) {
		_asCopyVerticesModeCount[mode].fetch_add(1, std::memory_order_relaxed);
	}
}

#if MVK_XCODE_16
void MVKDevice::releaseResidencyAllocation(id<MTLAllocation> allocation) {
	if (!allocation) { return; }
	if (!hasResidencySet() || !getMVKConfig().retainCbReferences || isResidencyTestNoDeferredRelease()) {
		removeResidency(allocation);
		[allocation release];
		return;
	}
	if (_pendingRetainedResidencyCount.load(std::memory_order_relaxed) >= 256) {
		reapDeferredResidencyAllocations();
	}

	MVKSmallVector<MVKDeferredResidencyBatch::QueueWait, 4> pendingWaits;
	for (auto& qVec : _queuesByQueueFamilyIndex) {
		for (MVKQueue* q : qVec) {
			uint64_t head = q->getHeadRetainTicket();
			uint64_t completed = q->getCompletedRetainTicket();
			if (completed < head) {
				pendingWaits.push_back({ q, head });
			}
		}
	}
	if (pendingWaits.empty()) {
		removeResidency(allocation);
		[allocation release];
		return;
	}

	bool deferred = false;
	{
		MVKUniqueLock lock(_retainedResidencyLock);
		_pendingRetainedResidencyCount.fetch_add(1, std::memory_order_seq_cst);
		pendingWaits.clear();
		for (auto& qVec : _queuesByQueueFamilyIndex) {
			for (MVKQueue* q : qVec) {
				uint64_t head = q->getHeadRetainTicket();
				uint64_t completed = q->getCompletedRetainTicket();
				if (completed < head) {
					pendingWaits.push_back({ q, head });
				}
			}
		}
		if (pendingWaits.empty()) {
			_pendingRetainedResidencyCount.fetch_sub(1, std::memory_order_seq_cst);
		} else {
			deferred = true;
			bool coalesced = false;
			if (!_deferredResidencyBatches.empty()) {
				auto& last = _deferredResidencyBatches.back();
				if (last.waits.size() == pendingWaits.size()) {
					bool same = true;
					for (size_t i = 0; i < pendingWaits.size(); i++) {
						if (last.waits[i].queue != pendingWaits[i].queue ||
							last.waits[i].targetTicket != pendingWaits[i].targetTicket) {
							same = false;
							break;
						}
					}
					if (same) {
						last.allocations.push_back(allocation);
						coalesced = true;
					}
				}
			}
			if (!coalesced) {
				MVKDeferredResidencyBatch batch;
				batch.waits = std::move(pendingWaits);
				batch.allocations.push_back(allocation);
				_deferredResidencyBatches.push_back(std::move(batch));
			}
		}
	}
	if (!deferred) {
		removeResidency(allocation);
		[allocation release];
	}
}
#endif

void MVKDevice::reapDeferredResidencyAllocations() {
#if MVK_XCODE_16
	if (_pendingRetainedResidencyCount.load(std::memory_order_seq_cst) == 0) { return; }
	MVKSmallVector<id<MTLAllocation>, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_retainedResidencyLock);
		uint32_t reapedCount = 0;
		size_t writeIdx = 0;
		for (size_t i = 0; i < _deferredResidencyBatches.size(); i++) {
			auto& batch = _deferredResidencyBatches[i];
			bool ready = true;
			for (const auto& w : batch.waits) {
				if (w.queue->getCompletedRetainTicket() < w.targetTicket) {
					ready = false;
					break;
				}
			}
			if (ready) {
				reapedCount += (uint32_t)batch.allocations.size();
				for (id<MTLAllocation> a : batch.allocations) {
					toRelease.push_back(a);
				}
			} else {
				if (writeIdx != i) {
					_deferredResidencyBatches[writeIdx] = std::move(batch);
				}
				writeIdx++;
			}
		}
		if (writeIdx < _deferredResidencyBatches.size()) {
			_deferredResidencyBatches.resize(writeIdx);
		}
		if (reapedCount > 0) {
			_pendingRetainedResidencyCount.fetch_sub(reapedCount, std::memory_order_seq_cst);
		}
	}
	for (id<MTLAllocation> a : toRelease) {
		removeResidency(a);
		[a release];
	}
#endif
}

void MVKDevice::drainAllDeferredResidencyAllocations() {
#if MVK_XCODE_16
	MVKSmallVector<id<MTLAllocation>, 16> toRelease;
	{
		std::lock_guard<std::mutex> lock(_retainedResidencyLock);
		uint32_t drainedCount = 0;
		for (auto& batch : _deferredResidencyBatches) {
			drainedCount += (uint32_t)batch.allocations.size();
			for (id<MTLAllocation> a : batch.allocations) {
				toRelease.push_back(a);
			}
		}
		_deferredResidencyBatches.clear();
		if (drainedCount > 0) {
			_pendingRetainedResidencyCount.store(0, std::memory_order_seq_cst);
		}
	}
	for (id<MTLAllocation> a : toRelease) {
		removeResidency(a);
		[a release];
	}
#endif
}

// exact 64 KiB physical sparse-alias tracker & descriptor-set alias index.
void MVKDevice::adjustSparseAliasOverlapLocked(const MVKSparseVirtTileRef& ref, int32_t delta) {
	if (!ref.resource || delta == 0) { return; }
	if (ref.kind == MVKSparseAliasResourceKind::Buffer) {
		auto* buf = static_cast<MVKBuffer*>(ref.resource);
		if (delta > 0) {
			uint32_t prev = buf->_activeSparseAliasOverlapTiles.fetch_add((uint32_t)delta, std::memory_order_acq_rel);
			if (prev == 0u && buf->hasShaderDeviceAddressUsage()) {
				_activeSparseAliasedBDABufferCount.fetch_add(1u, std::memory_order_release);
			}
		} else {
			uint32_t dec = (uint32_t)(-delta);
			uint32_t prev = buf->_activeSparseAliasOverlapTiles.fetch_sub(dec, std::memory_order_acq_rel);
			assert(prev >= dec && "MVKBuffer::_activeSparseAliasOverlapTiles underflow");
			if (prev == dec && buf->hasShaderDeviceAddressUsage()) {
				uint32_t prevBDA = _activeSparseAliasedBDABufferCount.fetch_sub(1u, std::memory_order_acq_rel);
				assert(prevBDA > 0u && "MVKDevice::_activeSparseAliasedBDABufferCount underflow");
				(void)prevBDA;
			}
		}
	} else {
		auto* img = static_cast<MVKImage*>(ref.resource);
		if (delta > 0) {
			img->_activeSparseAliasOverlapTiles.fetch_add((uint32_t)delta, std::memory_order_acq_rel);
		} else {
			uint32_t dec = (uint32_t)(-delta);
			uint32_t prev = img->_activeSparseAliasOverlapTiles.fetch_sub(dec, std::memory_order_acq_rel);
			assert(prev >= dec && "MVKImage::_activeSparseAliasOverlapTiles underflow");
			(void)prev;
		}
	}
}

void MVKDevice::unbindSparseVirtTileLocked(std::unordered_map<uint64_t, MVKSparsePhysTileKey>& boundTiles,
										   void* resource, MVKSparseAliasResourceKind kind,
										   uint64_t virtKey) {
	auto it = boundTiles.find(virtKey);
	if (it == boundTiles.end()) { return; }
	MVKSparsePhysTileKey oldKey = it->second;
	boundTiles.erase(it);

	auto mit = _sparsePhysTileMap.find(oldKey);
	if (mit == _sparsePhysTileMap.end()) { return; }
	auto& vec = mit->second;
	MVKSparseVirtTileRef target{ resource, virtKey, kind };
	size_t foundIdx = vec.size();
	for (size_t i = 0; i < vec.size(); ++i) {
		if (vec[i] == target) {
			foundIdx = i;
			break;
		}
	}
	if (foundIdx == vec.size()) { return; }
	const size_t oldSize = vec.size();
	if (foundIdx + 1u < oldSize) { vec[foundIdx] = vec.back(); }
	vec.pop_back();
	const size_t newSize = vec.size();
	if (oldSize == 2u && newSize == 1u) {
		uint32_t prev = _activeSparsePhysicalAliasTileCount.fetch_sub(1u, std::memory_order_acq_rel);
		assert(prev > 0u && "MVKDevice::_activeSparsePhysicalAliasTileCount underflow");
		(void)prev;
		adjustSparseAliasOverlapLocked(target, -1);
		adjustSparseAliasOverlapLocked(vec[0], -1);
	} else if (oldSize >= 3u) {
		adjustSparseAliasOverlapLocked(target, -1);
	}
	if (newSize == 0u) {
		_sparsePhysTileMap.erase(mit);
	}
}

void MVKDevice::bindSparseVirtTileLocked(std::unordered_map<uint64_t, MVKSparsePhysTileKey>& boundTiles,
										 void* resource, MVKSparseAliasResourceKind kind,
										 uint64_t virtKey, MVKSparsePhysTileKey physKey) {
	auto it = boundTiles.find(virtKey);
	if (it != boundTiles.end()) {
		if (it->second == physKey) { return; }
		unbindSparseVirtTileLocked(boundTiles, resource, kind, virtKey);
	}
	boundTiles[virtKey] = physKey;
	MVKSparseVirtTileRef ref{ resource, virtKey, kind };
	auto& vec = _sparsePhysTileMap[physKey];
	const size_t oldSize = vec.size();
	vec.push_back(ref);
	if (oldSize == 1u) {
		_activeSparsePhysicalAliasTileCount.fetch_add(1u, std::memory_order_release);
		_latchedSparsePhysicalAlias.store(true, std::memory_order_release);
		adjustSparseAliasOverlapLocked(vec[0], 1);
		adjustSparseAliasOverlapLocked(ref, 1);
	} else if (oldSize >= 2u) {
		adjustSparseAliasOverlapLocked(ref, 1);
	}
}

void MVKDevice::updateSparseBufferAliasMappings(MVKBuffer* mvkBuff, uint64_t firstTile, uint64_t tileCount,
												MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
	if (!mvkBuff || !mvkBuff->isSparseAliased() || tileCount == 0u) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasLock);
	assertSameDeviceSparseAliasLock(mvkBuff->_device);
	const bool isMap = (mvkMem != nullptr && mvkMem->getMTLHeap() != nil);
	const uint64_t memID = isMap ? mvkMem->getSparseMemoryID() : 0ull;
	const uint64_t physStart = isMap ? (uint64_t)(memOffset / kMVKSparseBufferBlockSize) : 0ull;
	for (uint64_t t = 0; t < tileCount; ++t) {
		const uint64_t virtKey = firstTile + t;
		if (isMap) {
			bindSparseVirtTileLocked(mvkBuff->_sparseBoundPhysTiles, mvkBuff,
									 MVKSparseAliasResourceKind::Buffer, virtKey, { memID, physStart + t });
		} else {
			unbindSparseVirtTileLocked(mvkBuff->_sparseBoundPhysTiles, mvkBuff,
									   MVKSparseAliasResourceKind::Buffer, virtKey);
		}
	}
}

void MVKDevice::updateSparseImageOpaqueAliasMappings(MVKImage* mvkImg, uint64_t firstTile, uint64_t tileCount,
													 MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
	if (!mvkImg || !mvkImg->isSparseAliased() || tileCount == 0u) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasLock);
	assertSameDeviceSparseAliasLock(mvkImg->_device);
	const bool isMap = (mvkMem != nullptr && mvkMem->getMTLHeap() != nil);
	const uint64_t memID = isMap ? mvkMem->getSparseMemoryID() : 0ull;
	const uint64_t physStart = isMap ? (uint64_t)(memOffset / kMVKSparseBufferBlockSize) : 0ull;
	for (uint64_t t = 0; t < tileCount; ++t) {
		const uint64_t virtKey = (firstTile + t) & ~(1ull << 63);
		if (isMap) {
			bindSparseVirtTileLocked(mvkImg->_sparseBoundPhysTiles, mvkImg,
									 MVKSparseAliasResourceKind::Image, virtKey, { memID, physStart + t });
		} else {
			unbindSparseVirtTileLocked(mvkImg->_sparseBoundPhysTiles, mvkImg,
									   MVKSparseAliasResourceKind::Image, virtKey);
		}
	}
}

void MVKDevice::updateSparseImageBlockAliasMappings(MVKImage* mvkImg,
													uint32_t mip, uint32_t layer,
													uint32_t tx, uint32_t ty, uint32_t tz,
													uint32_t tw, uint32_t th, uint32_t td,
													uint32_t tilesX, uint32_t tilesY,
													MVKDeviceMemory* mvkMem, VkDeviceSize memOffset) {
	if (!mvkImg || !mvkImg->isSparseAliased() || tw == 0u || th == 0u || td == 0u) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasLock);
	assertSameDeviceSparseAliasLock(mvkImg->_device);
	const bool isMap = (mvkMem != nullptr && mvkMem->getMTLHeap() != nil);
	const uint64_t memID = isMap ? mvkMem->getSparseMemoryID() : 0ull;
	const uint64_t physStart = isMap ? (uint64_t)(memOffset / kMVKSparseBufferBlockSize) : 0ull;
	// Unified non-buffer image sparse virtual-tile key (bit 63 = 1; bit 63 = 0 reserved strictly for
	// useOpaqueBufferSparse() buffer-backed images). Drop aspectMask so Metal plane-0 maps one canonical
	// tile per (mip, layer, tx, ty, tz) across both opaque and residency-block binds/unbinds.
	const uint64_t prefix = (1ull << 63) |
							(((uint64_t)(mip & 0xFFu)) << 48) |
							(((uint64_t)(layer & 0xFFFFu)) << 32);
	const uint64_t strideX = (tilesX > 0u) ? (uint64_t)tilesX : (uint64_t)(tx + tw);
	const uint64_t strideXY = strideX * ((tilesY > 0u) ? (uint64_t)tilesY : (uint64_t)(ty + th));
	uint64_t seq = 0;
	for (uint32_t dz = 0; dz < td; ++dz) {
		for (uint32_t dy = 0; dy < th; ++dy) {
			for (uint32_t dx = 0; dx < tw; ++dx) {
				const uint32_t linearTile = (uint32_t)(((uint64_t)(tz + dz) * strideXY) +
													   ((uint64_t)(ty + dy) * strideX) +
													   (uint64_t)(tx + dx));
				const uint64_t virtKey = prefix | (uint64_t)linearTile;
				if (isMap) {
					bindSparseVirtTileLocked(mvkImg->_sparseBoundPhysTiles, mvkImg,
											 MVKSparseAliasResourceKind::Image, virtKey, { memID, physStart + seq });
				} else {
					unbindSparseVirtTileLocked(mvkImg->_sparseBoundPhysTiles, mvkImg,
											   MVKSparseAliasResourceKind::Image, virtKey);
				}
				++seq;
			}
		}
	}
}

void MVKDevice::clearSparseBufferAliases(MVKBuffer* mvkBuff) {
	if (!mvkBuff) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasLock);
	assertSameDeviceSparseAliasLock(mvkBuff->_device);
	while (!mvkBuff->_sparseBoundPhysTiles.empty()) {
		uint64_t virtKey = mvkBuff->_sparseBoundPhysTiles.begin()->first;
		unbindSparseVirtTileLocked(mvkBuff->_sparseBoundPhysTiles, mvkBuff, MVKSparseAliasResourceKind::Buffer, virtKey);
	}
}

void MVKDevice::clearSparseImageAliases(MVKImage* mvkImg) {
	if (!mvkImg) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasLock);
	assertSameDeviceSparseAliasLock(mvkImg->_device);
	while (!mvkImg->_sparseBoundPhysTiles.empty()) {
		uint64_t virtKey = mvkImg->_sparseBoundPhysTiles.begin()->first;
		unbindSparseVirtTileLocked(mvkImg->_sparseBoundPhysTiles, mvkImg, MVKSparseAliasResourceKind::Image, virtKey);
	}
}

void MVKDevice::noteDescriptorSetSparseAliased(const MVKDescriptorSet* set) {
	if (!set) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasedDescSetsLock);
	if (_sparseAliasedDescriptorSets.insert(set).second) {
		_sparseAliasedDescriptorSetCount.fetch_add(1u, std::memory_order_release);
	}
}

bool MVKDevice::isDescriptorSetSparseAliased(const MVKDescriptorSet* set) const {
	if (!set || !hasSparseAliasedDescriptorSets()) { return false; }
	std::lock_guard<std::mutex> lock(_sparseAliasedDescSetsLock);
	return _sparseAliasedDescriptorSets.find(set) != _sparseAliasedDescriptorSets.end();
}

void MVKDevice::clearDescriptorSetsSparseAliased(uint32_t count, const VkDescriptorSet* sets) {
	if (count == 0u || !sets || !hasSparseAliasedDescriptorSets()) { return; }
	std::lock_guard<std::mutex> lock(_sparseAliasedDescSetsLock);
	uint32_t removed = 0;
	for (uint32_t i = 0; i < count; ++i) {
		if (sets[i] != VK_NULL_HANDLE &&
			_sparseAliasedDescriptorSets.erase(reinterpret_cast<const MVKDescriptorSet*>(sets[i])) > 0u) {
			++removed;
		}
	}
	if (removed > 0u) {
		_sparseAliasedDescriptorSetCount.fetch_sub(removed, std::memory_order_acq_rel);
	}
}

void MVKDevice::clearDescriptorSetsSparseAliasedInRange(const void* firstSet, const void* lastSet) {
	if (!firstSet || !lastSet || !hasSparseAliasedDescriptorSets()) { return; }
	const uintptr_t lo = reinterpret_cast<uintptr_t>(firstSet);
	const uintptr_t hi = reinterpret_cast<uintptr_t>(lastSet);
	std::lock_guard<std::mutex> lock(_sparseAliasedDescSetsLock);
	uint32_t removed = 0;
	for (auto it = _sparseAliasedDescriptorSets.begin(); it != _sparseAliasedDescriptorSets.end(); ) {
		uintptr_t p = reinterpret_cast<uintptr_t>(*it);
		if (p >= lo && p <= hi) {
			it = _sparseAliasedDescriptorSets.erase(it);
			++removed;
		} else {
			++it;
		}
	}
	if (removed > 0u) {
		_sparseAliasedDescriptorSetCount.fetch_sub(removed, std::memory_order_acq_rel);
	}
}

#pragma mark -
#pragma mark Persistent RT RayGen Telemetry

static constexpr uint32_t kMVKRTPersistentTelemetryMagic = 0x544B564Du;	// "MVKT"
static constexpr uint32_t kMVKRTPersistentTelemetryVersion = 1u;
static constexpr size_t kMVKMaxPersistentRTTelemetryEntries = 4096u;
static constexpr size_t kMVKRTPersistentTelemetryHeaderBytes = 32u;
static constexpr size_t kMVKRTPersistentTelemetryRecordBytes = 16u;

static std::atomic<bool> sRTPersistentTelemetryQueueUsed{false};

static dispatch_queue_t mvkGetRTPersistentTelemetryQueue() {
	static dispatch_queue_t q = dispatch_queue_create("com.moltenvk.rt-telemetry-persist", DISPATCH_QUEUE_SERIAL);
	sRTPersistentTelemetryQueueUsed.store(true, std::memory_order_release);
	return q;
}

void MVKDevice::drainPersistentRaygenTelemetryQueue() {
	if (!sRTPersistentTelemetryQueueUsed.load(std::memory_order_acquire)) { return; }
	dispatch_sync(mvkGetRTPersistentTelemetryQueue(), ^{});
}

static std::string mvkResolveRTPersistentTelemetryPath(bool& outDisabled) {
	outDisabled = false;
	const char* envPath = getenv("MVK_RT_TELEMETRY_CACHE_FILE");
	if (envPath != nullptr) {
		if (*envPath == '\0' || strcmp(envPath, "0") == 0) {
			outDisabled = true;
			return {};
		}
		return std::string(envPath);
	}
	std::string result;
	@autoreleasepool {
		std::string baseDir = mvkResolveDefaultDarwinCacheBaseDir();
		if (!baseDir.empty()) {
#if MVK_MACOS
			NSString* bundleID = [[NSBundle mainBundle] bundleIdentifier];
			if (bundleID && bundleID.length > 0) {
				const char* rawBid = bundleID.UTF8String;
				std::string bid = mvkSanitizeCachePathComponent(rawBid ? rawBid : "", 64u, true);
				if (bid.empty()) { bid = "app"; }
				result = baseDir + "/" + bid + "/com.apple.metal/mvk_rt_raygen_telemetry_v1.bin";
			} else {
				const char* rawProg = getprogname();
				std::string prog = mvkSanitizeCachePathComponent(rawProg ? rawProg : "", 64u, true);
				if (prog.empty()) { prog = "cli"; }
				result = baseDir + "/com.apple.metal/mvk_rt_raygen_telemetry_" + prog + "_v1.bin";
			}
#else
			result = baseDir + "/com.apple.metal/mvk_rt_raygen_telemetry_v1.bin";
#endif
		}
	}
	if (result.empty()) {
		outDisabled = true;
	}
	return result;
}

void MVKDevice::initPersistentRaygenTelemetry() {
	_rtPersistentTelemetryPath = mvkResolveRTPersistentTelemetryPath(_rtPersistentTelemetryDisabled);
	if (_rtPersistentTelemetryPath.empty()) {
		_rtPersistentTelemetryDisabled = true;
	} else {
		_rtPersistentTelemetryFlushState = std::make_shared<MVKRTPersistentTelemetryFlushState>();
	}
}

static bool mvkEnsureTelemetryParentDirs(const std::string& filePath) {
	size_t slash = filePath.find_last_of('/');
	if (slash == std::string::npos || slash == 0) { return true; }
	std::string dir = filePath.substr(0, slash);
	struct stat st = {};
	if (stat(dir.c_str(), &st) == 0) { return S_ISDIR(st.st_mode); }
	@autoreleasepool {
		NSString* nsDir = [NSString stringWithUTF8String: dir.c_str()];
		if (nsDir && nsDir.length > 0) {
			[[NSFileManager defaultManager] createDirectoryAtPath: nsDir
									  withIntermediateDirectories: YES
													   attributes: nil
															error: nil];
		}
	}
	return (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}

static bool mvkReadRTPersistentTelemetryFile(const std::string& path,
                                             const uint8_t expectedUUID[VK_UUID_SIZE],
                                             std::vector<std::pair<uint64_t, uint64_t>>& outEntries) {
	outEntries.clear();
	if (path.empty()) { return false; }
	int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	if (fd < 0) { return false; }
	struct stat st = {};
	const size_t maxBytes = kMVKRTPersistentTelemetryHeaderBytes +
		kMVKMaxPersistentRTTelemetryEntries * kMVKRTPersistentTelemetryRecordBytes;
	if (fstat(fd, &st) != 0 ||
		!S_ISREG(st.st_mode) ||
		st.st_size < static_cast<off_t>(kMVKRTPersistentTelemetryHeaderBytes) ||
		static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(maxBytes)) {
		close(fd);
		return false;
	}
	const size_t fileBytes = static_cast<size_t>(st.st_size);
	if (((fileBytes - kMVKRTPersistentTelemetryHeaderBytes) % kMVKRTPersistentTelemetryRecordBytes) != 0) {
		close(fd);
		return false;
	}
	std::vector<uint8_t> buf(fileBytes);
	size_t totalRead = 0;
	while (totalRead < fileBytes) {
		ssize_t n = read(fd, buf.data() + totalRead, fileBytes - totalRead);
		if (n < 0) {
			if (errno == EINTR) { continue; }
			close(fd);
			return false;
		}
		if (n == 0) {
			close(fd);
			return false;
		}
		totalRead += static_cast<size_t>(n);
	}
	close(fd);

	uint32_t magic = 0, version = 0, entryCount = 0, reserved = 0;
	memcpy(&magic, buf.data() + 0, 4);
	memcpy(&version, buf.data() + 4, 4);
	memcpy(&entryCount, buf.data() + 24, 4);
	memcpy(&reserved, buf.data() + 28, 4);
	if (magic != kMVKRTPersistentTelemetryMagic ||
		version != kMVKRTPersistentTelemetryVersion ||
		reserved != 0u ||
		memcmp(buf.data() + 8, expectedUUID, VK_UUID_SIZE) != 0) {
		return false;
	}
	const size_t expectedEntries = (fileBytes - kMVKRTPersistentTelemetryHeaderBytes) / kMVKRTPersistentTelemetryRecordBytes;
	if (entryCount != expectedEntries || entryCount > kMVKMaxPersistentRTTelemetryEntries) {
		return false;
	}
	outEntries.reserve(entryCount);
	for (uint32_t i = 0; i < entryCount; ++i) {
		const size_t ofs = kMVKRTPersistentTelemetryHeaderBytes + static_cast<size_t>(i) * kMVKRTPersistentTelemetryRecordBytes;
		uint64_t k = 0, m = 0;
		memcpy(&k, buf.data() + ofs, 8);
		memcpy(&m, buf.data() + ofs + 8, 8);
		if (k != 0 && m != 0) {
			outEntries.emplace_back(k, m);
		}
	}
	return true;
}

struct MVKTelemetryFlockGuard {
	int fd = -1;
	explicit MVKTelemetryFlockGuard(int f) : fd(f) {}
	~MVKTelemetryFlockGuard() {
		if (fd >= 0) {
			(void)flock(fd, LOCK_UN);
			close(fd);
		}
	}
};

static bool mvkWriteRTPersistentTelemetryFile(const std::string& path,
                                              const std::array<uint8_t, VK_UUID_SIZE>& devUUID,
                                              const std::vector<std::pair<uint64_t, uint64_t>>& snapshot) {
	if (path.empty() || snapshot.empty()) { return false; }
	if (!mvkEnsureTelemetryParentDirs(path)) { return false; }

	std::string lockPath = path + ".lock";
	int lockFd = open(lockPath.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
	if (lockFd < 0) { return false; }
	MVKTelemetryFlockGuard flockGuard(lockFd);
	struct stat lockSt{};
	if (fstat(lockFd, &lockSt) != 0 || !S_ISREG(lockSt.st_mode)) { return false; }
	while (flock(lockFd, LOCK_EX) != 0) {
		if (errno != EINTR) { return false; }
	}

	std::unordered_map<uint64_t, uint64_t> merged;
	merged.reserve(snapshot.size() + 16u);
	std::vector<std::pair<uint64_t, uint64_t>> onDisk;
	if (mvkReadRTPersistentTelemetryFile(path, devUUID.data(), onDisk)) {
		for (const auto& kv : onDisk) {
			if (kv.first != 0 && kv.second != 0 &&
				(merged.size() < kMVKMaxPersistentRTTelemetryEntries || merged.find(kv.first) != merged.end())) {
				merged[kv.first] |= kv.second;
			}
		}
	}
	for (const auto& kv : snapshot) {
		if (kv.first != 0 && kv.second != 0 &&
			(merged.size() < kMVKMaxPersistentRTTelemetryEntries || merged.find(kv.first) != merged.end())) {
			merged[kv.first] |= kv.second;
		}
	}
	if (merged.empty()) { return false; }

	std::vector<std::pair<uint64_t, uint64_t>> sorted(merged.begin(), merged.end());
	std::sort(sorted.begin(), sorted.end(),
	          [](const std::pair<uint64_t, uint64_t>& a, const std::pair<uint64_t, uint64_t>& b) {
		          return a.first < b.first;
	          });

	const uint32_t entryCount = static_cast<uint32_t>(sorted.size());
	const size_t totalBytes = kMVKRTPersistentTelemetryHeaderBytes +
		static_cast<size_t>(entryCount) * kMVKRTPersistentTelemetryRecordBytes;
	std::vector<uint8_t> out(totalBytes, 0u);
	const uint32_t magic = kMVKRTPersistentTelemetryMagic;
	const uint32_t version = kMVKRTPersistentTelemetryVersion;
	const uint32_t reserved = 0u;
	memcpy(out.data() + 0, &magic, 4);
	memcpy(out.data() + 4, &version, 4);
	memcpy(out.data() + 8, devUUID.data(), VK_UUID_SIZE);
	memcpy(out.data() + 24, &entryCount, 4);
	memcpy(out.data() + 28, &reserved, 4);
	for (uint32_t i = 0; i < entryCount; ++i) {
		const size_t ofs = kMVKRTPersistentTelemetryHeaderBytes + static_cast<size_t>(i) * kMVKRTPersistentTelemetryRecordBytes;
		memcpy(out.data() + ofs, &sorted[i].first, 8);
		memcpy(out.data() + ofs + 8, &sorted[i].second, 8);
	}

	static std::atomic<uint64_t> tmpSeq{1};
	const uint64_t seq = tmpSeq.fetch_add(1u, std::memory_order_relaxed);
	char suffix[64];
	snprintf(suffix, sizeof(suffix), ".tmp.%d.%llu", static_cast<int>(getpid()), static_cast<unsigned long long>(seq));
	std::string tmpPath = path + suffix;
	int tmpFd = open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (tmpFd < 0) { return false; }

	bool ok = true;
	size_t totalWritten = 0;
	while (totalWritten < totalBytes) {
		ssize_t n = write(tmpFd, out.data() + totalWritten, totalBytes - totalWritten);
		if (n < 0) {
			if (errno == EINTR) { continue; }
			ok = false;
			break;
		}
		if (n == 0) {
			ok = false;
			break;
		}
		totalWritten += static_cast<size_t>(n);
	}
	if (ok && fsync(tmpFd) != 0) { ok = false; }
	if (close(tmpFd) != 0) { ok = false; }
	if (!ok || rename(tmpPath.c_str(), path.c_str()) != 0) {
		unlink(tmpPath.c_str());
		return false;
	}
	return true;
}

bool MVKDevice::getPersistentActive2DRaygenMask(uint64_t pipelineKey, uint64_t& outMask) {
	outMask = 0;
	if (_rtPersistentTelemetryDisabled || pipelineKey == 0) { return false; }
	bool needLoad = false;
	{
		std::lock_guard<std::mutex> lock(_rtPersistentTelemetryLock);
		if (_rtPersistentTelemetryLoaded) {
			auto it = _rtPersistentActive2DRaygenMasks.find(pipelineKey);
			if (it != _rtPersistentActive2DRaygenMasks.end() && it->second != 0) {
				outMask = it->second;
				return true;
			}
			return false;
		}
		needLoad = true;
	}
	std::vector<std::pair<uint64_t, uint64_t>> loaded;
	if (needLoad) {
		mvkReadRTPersistentTelemetryFile(_rtPersistentTelemetryPath, _physicalDevice->_properties.pipelineCacheUUID, loaded);
	}
	std::lock_guard<std::mutex> lock(_rtPersistentTelemetryLock);
	if (!_rtPersistentTelemetryLoaded) {
		for (const auto& kv : loaded) {
			if (kv.first != 0 && kv.second != 0 &&
				(_rtPersistentActive2DRaygenMasks.size() < kMVKMaxPersistentRTTelemetryEntries ||
				 _rtPersistentActive2DRaygenMasks.find(kv.first) != _rtPersistentActive2DRaygenMasks.end())) {
				_rtPersistentActive2DRaygenMasks[kv.first] |= kv.second;
			}
		}
		_rtPersistentTelemetryLoaded = true;
	}
	auto it = _rtPersistentActive2DRaygenMasks.find(pipelineKey);
	if (it != _rtPersistentActive2DRaygenMasks.end() && it->second != 0) {
		outMask = it->second;
		return true;
	}
	return false;
}

void MVKDevice::recordPersistentActive2DRaygenMask(uint64_t pipelineKey, uint64_t mask, bool waitForDisk) {
	if (_rtPersistentTelemetryDisabled || !_rtPersistentTelemetryFlushState) { return; }
	if (pipelineKey == 0 || mask == 0) {
		if (waitForDisk) { drainPersistentRaygenTelemetryQueue(); }
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> snapshot;
	uint64_t myGen = 0;
	bool needWrite = false;
	std::shared_ptr<MVKRTPersistentTelemetryFlushState> flushState = _rtPersistentTelemetryFlushState;
	{
		std::lock_guard<std::mutex> lock(_rtPersistentTelemetryLock);
		bool changed = false;
		auto it = _rtPersistentActive2DRaygenMasks.find(pipelineKey);
		if (it != _rtPersistentActive2DRaygenMasks.end()) {
			if ((it->second & mask) != mask) {
				it->second |= mask;
				changed = true;
			}
		} else if (_rtPersistentActive2DRaygenMasks.size() < kMVKMaxPersistentRTTelemetryEntries) {
			_rtPersistentActive2DRaygenMasks.emplace(pipelineKey, mask);
			changed = true;
		}
		if (changed) {
			myGen = ++_rtPersistentTelemetryDirtyGen;
		} else {
			myGen = _rtPersistentTelemetryDirtyGen;
		}
		if (changed || (waitForDisk && myGen > flushState->flushedGen.load(std::memory_order_acquire))) {
			needWrite = true;
			snapshot.reserve(_rtPersistentActive2DRaygenMasks.size());
			for (const auto& kv : _rtPersistentActive2DRaygenMasks) {
				if (kv.first != 0 && kv.second != 0) {
					snapshot.emplace_back(kv.first, kv.second);
				}
			}
		}
	}
	if (needWrite && !snapshot.empty()) {
		std::string finalPath = _rtPersistentTelemetryPath;
		std::array<uint8_t, VK_UUID_SIZE> devUUID = {};
		memcpy(devUUID.data(), _physicalDevice->_properties.pipelineCacheUUID, VK_UUID_SIZE);
		if (waitForDisk) {
			dispatch_sync(mvkGetRTPersistentTelemetryQueue(), ^{
				if (flushState->flushedGen.load(std::memory_order_acquire) >= myGen) { return; }
				if (mvkWriteRTPersistentTelemetryFile(finalPath, devUUID, snapshot)) {
					flushState->flushedGen.store(myGen, std::memory_order_release);
				}
			});
		} else {
			dispatch_async(mvkGetRTPersistentTelemetryQueue(), ^{
				if (flushState->flushedGen.load(std::memory_order_acquire) >= myGen) { return; }
				if (mvkWriteRTPersistentTelemetryFile(finalPath, devUUID, snapshot)) {
					flushState->flushedGen.store(myGen, std::memory_order_release);
				}
			});
		}
		return;
	}
	if (waitForDisk) {
		drainPersistentRaygenTelemetryQueue();
	}
}
