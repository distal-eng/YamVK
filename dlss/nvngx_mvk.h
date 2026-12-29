/*
 * nvngx_mvk.h
 *
 * Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
 * SPDX-License-Identifier: Apache-2.0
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

#ifndef NVNGX_MVK_H
#define NVNGX_MVK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

#include "../MoltenVK/MoltenVK/Utility/MVKMetalFXWire.h"

#if defined(__GNUC__) || defined(__clang__)
#define MVK_MS_ABI __attribute__((ms_abi))
#else
#define MVK_MS_ABI
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Minimal Freestanding Vulkan 1.0 Core Declarations (x86_64 Windows ABI)
 * ========================================================================== */
#ifndef VULKAN_CORE_H_

#ifndef VK_DEFINE_HANDLE
#define VK_DEFINE_HANDLE(object) typedef struct object##_T* object;
#define VK_DEFINE_NON_DISPATCHABLE_HANDLE(object) typedef struct object##_T* object;
#endif

#ifndef VKAPI_PTR
#define VKAPI_PTR
#endif

#ifndef VK_NULL_HANDLE
#define VK_NULL_HANDLE ((void*)0)
#endif

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;

VK_DEFINE_HANDLE(VkInstance)
VK_DEFINE_HANDLE(VkPhysicalDevice)
VK_DEFINE_HANDLE(VkDevice)
VK_DEFINE_HANDLE(VkCommandBuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImage)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImageView)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDeviceMemory)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSetLayout)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorPool)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSet)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSampler)

typedef enum VkResult {
	VK_SUCCESS = 0,
	VK_ERROR_INITIALIZATION_FAILED = -3,
	VK_ERROR_OUT_OF_DEVICE_MEMORY = -2
} VkResult;

typedef enum VkStructureType {
	VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
	VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
	VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
	VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
	VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
	VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35
} VkStructureType;

typedef enum VkSharingMode {
	VK_SHARING_MODE_EXCLUSIVE = 0
} VkSharingMode;

typedef enum VkDescriptorType {
	VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 2,
	VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3,
	VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6
} VkDescriptorType;

typedef enum VkImageLayout {
	VK_IMAGE_LAYOUT_GENERAL = 1,
	VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL = 5
} VkImageLayout;

enum {
	VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u,
	VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x00000010u,
	VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u,
	VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u,
	VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u,
	VK_MAX_EXTENSION_NAME_SIZE = 256,
	VK_MAX_MEMORY_TYPES = 32,
	VK_MAX_MEMORY_HEAPS = 16
};

typedef uint32_t VkFormat;

typedef struct VkExtensionProperties {
	char     extensionName[VK_MAX_EXTENSION_NAME_SIZE];
	uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkImageSubresourceRange {
	VkFlags  aspectMask;
	uint32_t baseMipLevel;
	uint32_t levelCount;
	uint32_t baseArrayLayer;
	uint32_t layerCount;
} VkImageSubresourceRange;

typedef struct VkMemoryRequirements {
	VkDeviceSize size;
	VkDeviceSize alignment;
	uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryType {
	VkFlags  propertyFlags;
	uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
	VkDeviceSize size;
	VkFlags      flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
	uint32_t     memoryTypeCount;
	VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
	uint32_t     memoryHeapCount;
	VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkBufferCreateInfo {
	VkStructureType sType;
	const void*     pNext;
	VkFlags         flags;
	VkDeviceSize    size;
	VkFlags         usage;
	VkSharingMode   sharingMode;
	uint32_t        queueFamilyIndexCount;
	const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryAllocateInfo {
	VkStructureType sType;
	const void*     pNext;
	VkDeviceSize    allocationSize;
	uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkDescriptorSetLayoutBinding {
	uint32_t         binding;
	VkDescriptorType descriptorType;
	uint32_t         descriptorCount;
	VkFlags          stageFlags;
	const VkSampler* pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
	VkStructureType                     sType;
	const void*                         pNext;
	VkFlags                             flags;
	uint32_t                            bindingCount;
	const VkDescriptorSetLayoutBinding* pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkDescriptorPoolSize {
	VkDescriptorType type;
	uint32_t         descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
	VkStructureType             sType;
	const void*                 pNext;
	VkFlags                     flags;
	uint32_t                    maxSets;
	uint32_t                    poolSizeCount;
	const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
	VkStructureType              sType;
	const void*                  pNext;
	VkDescriptorPool             descriptorPool;
	uint32_t                     descriptorSetCount;
	const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorImageInfo {
	VkSampler     sampler;
	VkImageView   imageView;
	VkImageLayout imageLayout;
} VkDescriptorImageInfo;

typedef struct VkDescriptorBufferInfo {
	VkBuffer     buffer;
	VkDeviceSize offset;
	VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
	VkStructureType               sType;
	const void*                   pNext;
	VkDescriptorSet               dstSet;
	uint32_t                      dstBinding;
	uint32_t                      dstArrayElement;
	uint32_t                      descriptorCount;
	VkDescriptorType              descriptorType;
	const VkDescriptorImageInfo*  pImageInfo;
	const VkDescriptorBufferInfo* pBufferInfo;
	const void*                   pTexelBufferView;
} VkWriteDescriptorSet;

typedef void (VKAPI_PTR *PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (VKAPI_PTR *PFN_vkGetInstanceProcAddr)(VkInstance instance, const char* pName);
typedef PFN_vkVoidFunction (VKAPI_PTR *PFN_vkGetDeviceProcAddr)(VkDevice device, const char* pName);

#endif /* !VULKAN_CORE_H_ */

/* ==========================================================================
 * Public NVIDIA NGX / DLSS ABI Definitions & Macro Constants (MSVC x64)
 * ========================================================================== */
typedef uint32_t NVSDK_NGX_Result;

#define NVSDK_NGX_Version_API                            0x00000015u

#define NVSDK_NGX_Result_Success                         ((NVSDK_NGX_Result)0x00000001u)
#define NVSDK_NGX_Result_Fail                            ((NVSDK_NGX_Result)0xBAD00000u)
#define NVSDK_NGX_Result_FAIL_FeatureNotSupported        ((NVSDK_NGX_Result)0xBAD00001u)
#define NVSDK_NGX_Result_FAIL_PlatformError              ((NVSDK_NGX_Result)0xBAD00002u)
#define NVSDK_NGX_Result_FAIL_FeatureAlreadyExists       ((NVSDK_NGX_Result)0xBAD00003u)
#define NVSDK_NGX_Result_FAIL_FeatureNotFound            ((NVSDK_NGX_Result)0xBAD00004u)
#define NVSDK_NGX_Result_FAIL_InvalidParameter           ((NVSDK_NGX_Result)0xBAD00005u)
#define NVSDK_NGX_Result_FAIL_ScratchBufferTooSmall      ((NVSDK_NGX_Result)0xBAD00006u)
#define NVSDK_NGX_Result_FAIL_NotInitialized             ((NVSDK_NGX_Result)0xBAD00007u)
#define NVSDK_NGX_Result_FAIL_UnsupportedInputFormat     ((NVSDK_NGX_Result)0xBAD00008u)
#define NVSDK_NGX_Result_FAIL_RWFlagMissing              ((NVSDK_NGX_Result)0xBAD00009u)
#define NVSDK_NGX_Result_FAIL_MissingInput               ((NVSDK_NGX_Result)0xBAD0000Au)
#define NVSDK_NGX_Result_FAIL_UnableToInitializeFeature  ((NVSDK_NGX_Result)0xBAD0000Bu)
#define NVSDK_NGX_Result_FAIL_OutOfDate                  ((NVSDK_NGX_Result)0xBAD0000Cu)
#define NVSDK_NGX_Result_FAIL_OutOfGPUMemory             ((NVSDK_NGX_Result)0xBAD0000Du)

/* Public NGX DLSS feature creation flag constants */
#define NVSDK_NGX_DLSS_Feature_Flags_IsInvalid           (1u << 31)
#define NVSDK_NGX_DLSS_Feature_Flags_None                0u
#define NVSDK_NGX_DLSS_Feature_Flags_IsHDR               MVK_NGX_DLSS_FLAG_IS_HDR
#define NVSDK_NGX_DLSS_Feature_Flags_MVLowRes            MVK_NGX_DLSS_FLAG_MV_LOW_RES
#define NVSDK_NGX_DLSS_Feature_Flags_MVJittered          MVK_NGX_DLSS_FLAG_MV_JITTERED
#define NVSDK_NGX_DLSS_Feature_Flags_DepthInverted       MVK_NGX_DLSS_FLAG_DEPTH_INVERTED
#define NVSDK_NGX_DLSS_Feature_Flags_DoSharpening        MVK_NGX_DLSS_FLAG_DO_SHARPENING
#define NVSDK_NGX_DLSS_Feature_Flags_AutoExposure        MVK_NGX_DLSS_FLAG_AUTO_EXPOSURE

/* Public NGX Parameter Key Constants (from public NVIDIA NGX SDK headers) */
#define NVSDK_NGX_Parameter_SuperSampling_Available                     "SuperSampling.Available"
#define NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver            "SuperSampling.NeedsUpdatedDriver"
#define NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor         "SuperSampling.MinDriverVersionMajor"
#define NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor         "SuperSampling.MinDriverVersionMinor"
#define NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult             "SuperSampling.FeatureInitResult"
#define NVSDK_NGX_Parameter_SuperSamplingDenoising_Available            "SuperSamplingDenoising.Available"
#define NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult    "SuperSamplingDenoising.FeatureInitResult"
#define NVSDK_NGX_Parameter_FrameGeneration_Available                   "FrameGeneration.Available"
#define NVSDK_NGX_Parameter_FrameGeneration_FeatureInitResult           "FrameGeneration.FeatureInitResult"
#define NVSDK_NGX_Parameter_FrameInterpolation_Available                "FrameInterpolation.Available"
#define NVSDK_NGX_Parameter_FrameInterpolation_FeatureInitResult        "FrameInterpolation.FeatureInitResult"
#define NVSDK_NGX_Parameter_OpticalFlow_Available                       "OpticalFlow.Available"
#define NVSDK_NGX_Parameter_DeepDVC_Available                           "DeepDVC.Available"
#define NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback                 "DLSSOptimalSettingsCallback"
#define NVSDK_NGX_Parameter_DLSSGetStatsCallback                        "DLSSGetStatsCallback"
#define NVSDK_NGX_Parameter_Width                                       "Width"
#define NVSDK_NGX_Parameter_Height                                      "Height"
#define NVSDK_NGX_Parameter_OutWidth                                    "OutWidth"
#define NVSDK_NGX_Parameter_OutHeight                                   "OutHeight"
#define NVSDK_NGX_Parameter_Sharpness                                   "Sharpness"
#define NVSDK_NGX_Parameter_PerfQualityValue                            "PerfQualityValue"
#define NVSDK_NGX_Parameter_Reset                                       "Reset"
#define NVSDK_NGX_Parameter_Color                                       "Color"
#define NVSDK_NGX_Parameter_Output                                      "Output"
#define NVSDK_NGX_Parameter_Depth                                       "Depth"
#define NVSDK_NGX_Parameter_MotionVectors                               "MotionVectors"
#define NVSDK_NGX_Parameter_ExposureTexture                             "ExposureTexture"
#define NVSDK_NGX_Parameter_TransparencyMask                            "TransparencyMask"
#define NVSDK_NGX_Parameter_Jitter_Offset_X                             "Jitter.Offset.X"
#define NVSDK_NGX_Parameter_Jitter_Offset_Y                             "Jitter.Offset.Y"
#define NVSDK_NGX_Parameter_MV_Scale_X                                  "MV.Scale.X"
#define NVSDK_NGX_Parameter_MV_Scale_Y                                  "MV.Scale.Y"
#define NVSDK_NGX_Parameter_DLSS_Pre_Exposure                           "DLSS.Pre.Exposure"
#define NVSDK_NGX_Parameter_DLSS_Exposure_Scale                         "DLSS.Exposure.Scale"
#define NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags                   "DLSS.Feature.Create.Flags"
#define NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects                 "DLSS.Enable.Output.Subrects"
#define NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width        "DLSS.Render.Subrect.Dimensions.Width"
#define NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height       "DLSS.Render.Subrect.Dimensions.Height"
#define NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width           "DLSS.Get.Dynamic.Max.Render.Width"
#define NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height          "DLSS.Get.Dynamic.Max.Render.Height"
#define NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width           "DLSS.Get.Dynamic.Min.Render.Width"
#define NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height          "DLSS.Get.Dynamic.Min.Render.Height"
#define NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X             "DLSS.Input.Color.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y             "DLSS.Input.Color.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X             "DLSS.Input.Depth.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y             "DLSS.Input.Depth.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_DLSS_Input_MV_Subrect_Base_X                "DLSS.Input.MV.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Input_MV_Subrect_Base_Y                "DLSS.Input.MV.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_X      "DLSS.Input.Translucency.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Input_Translucency_Subrect_Base_Y      "DLSS.Input.Translucency.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask          "DLSS.Input.Bias.Current.Color.Mask"
#define NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Active        "DLSS.Input.Bias.Current.Color.Active"
#define NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Subrect_Base_X "DLSS.Input.Bias.Current.Color.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Subrect_Base_Y "DLSS.Input.Bias.Current.Color.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X                  "DLSS.Output.Subrect.Base.X"
#define NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y                  "DLSS.Output.Subrect.Base.Y"
#define NVSDK_NGX_Parameter_SizeInBytes                                 "SizeInBytes"
#define NVSDK_NGX_Parameter_VRAMAllocatedBytes                          "VRAMAllocatedBytes"
#define NVSDK_NGX_Parameter_OptLevel                                    "Snippet.OptLevel"
#define NVSDK_NGX_Parameter_IsDevSnippetBranch                          "Snippet.IsDevBranch"
#define NVSDK_NGX_EParameter_OptLevel                                   "#\x44"
#define NVSDK_NGX_EParameter_IsDevSnippetBranch                         "#\x45"

typedef enum NVSDK_NGX_Feature {
	NVSDK_NGX_Feature_Reserved0         = 0,
	NVSDK_NGX_Feature_SuperSampling     = 1,
	NVSDK_NGX_Feature_InPainting        = 2,
	NVSDK_NGX_Feature_ImageSuperResolution = 3,
	NVSDK_NGX_Feature_SlowMotion        = 4,
	NVSDK_NGX_Feature_VideoSuperResolution = 5,
	NVSDK_NGX_Feature_Reserved1         = 6,
	NVSDK_NGX_Feature_Reserved2         = 7,
	NVSDK_NGX_Feature_Reserved3         = 8,
	NVSDK_NGX_Feature_ImageSignalProcessing = 9,
	NVSDK_NGX_Feature_DeepResolve       = 10,
	NVSDK_NGX_Feature_FrameGeneration   = 11,
	NVSDK_NGX_Feature_DeepDVC           = 12,
	NVSDK_NGX_Feature_RayReconstruction = 13
} NVSDK_NGX_Feature;

typedef enum NVSDK_NGX_PerfQuality_Value {
	NVSDK_NGX_PerfQuality_Value_MaxPerf          = 0,
	NVSDK_NGX_PerfQuality_Value_Balanced         = 1,
	NVSDK_NGX_PerfQuality_Value_MaxQuality       = 2,
	NVSDK_NGX_PerfQuality_Value_UltraPerformance = 3,
	NVSDK_NGX_PerfQuality_Value_UltraQuality     = 4,
	NVSDK_NGX_PerfQuality_Value_DLAA             = 5
} NVSDK_NGX_PerfQuality_Value;

typedef enum NVSDK_NGX_EngineType {
	NVSDK_NGX_ENGINE_TYPE_CUSTOM = 0,
	NVSDK_NGX_ENGINE_TYPE_UNREAL = 1,
	NVSDK_NGX_ENGINE_TYPE_UNITY  = 2
} NVSDK_NGX_EngineType;

typedef uint32_t NVSDK_NGX_Version;

typedef struct NVSDK_NGX_Handle {
	unsigned int Id;
} NVSDK_NGX_Handle;

typedef struct ID3D11Resource ID3D11Resource;
typedef struct ID3D12Resource ID3D12Resource;
typedef struct NVSDK_NGX_Parameter NVSDK_NGX_Parameter;

/*
 * Exact 17-slot MSVC x64 reversed-overload virtual table for NVSDK_NGX_Parameter.
 * In MSVC C++ ABI, contiguous overloaded virtual method declarations with the same
 * name are emitted in reverse declaration order within their overload group.
 */
typedef struct NVSDK_NGX_Parameter_Vtbl {
	void             (MVK_MS_ABI *SetVoidPointer)(NVSDK_NGX_Parameter* self, const char* name, void* val);
	void             (MVK_MS_ABI *SetD3d12Resource)(NVSDK_NGX_Parameter* self, const char* name, ID3D12Resource* val);
	void             (MVK_MS_ABI *SetD3d11Resource)(NVSDK_NGX_Parameter* self, const char* name, ID3D11Resource* val);
	void             (MVK_MS_ABI *SetI)(NVSDK_NGX_Parameter* self, const char* name, int val);
	void             (MVK_MS_ABI *SetUI)(NVSDK_NGX_Parameter* self, const char* name, unsigned int val);
	void             (MVK_MS_ABI *SetD)(NVSDK_NGX_Parameter* self, const char* name, double val);
	void             (MVK_MS_ABI *SetF)(NVSDK_NGX_Parameter* self, const char* name, float val);
	void             (MVK_MS_ABI *SetULL)(NVSDK_NGX_Parameter* self, const char* name, unsigned long long val);

	NVSDK_NGX_Result (MVK_MS_ABI *GetVoidPointer)(const NVSDK_NGX_Parameter* self, const char* name, void** outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetD3d12Resource)(const NVSDK_NGX_Parameter* self, const char* name, ID3D12Resource** outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetD3d11Resource)(const NVSDK_NGX_Parameter* self, const char* name, ID3D11Resource** outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetI)(const NVSDK_NGX_Parameter* self, const char* name, int* outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetUI)(const NVSDK_NGX_Parameter* self, const char* name, unsigned int* outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetD)(const NVSDK_NGX_Parameter* self, const char* name, double* outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetF)(const NVSDK_NGX_Parameter* self, const char* name, float* outVal);
	NVSDK_NGX_Result (MVK_MS_ABI *GetULL)(const NVSDK_NGX_Parameter* self, const char* name, unsigned long long* outVal);

	void             (MVK_MS_ABI *Reset)(NVSDK_NGX_Parameter* self);
} NVSDK_NGX_Parameter_Vtbl;

struct NVSDK_NGX_Parameter {
	const NVSDK_NGX_Parameter_Vtbl* vtbl;
};

typedef struct NVSDK_NGX_PathListInfo {
	const wchar_t* const* Path;
	unsigned int          Length;
} NVSDK_NGX_PathListInfo;

typedef struct NVSDK_NGX_LoggingInfo {
	void*    LoggingCallback;
	uint32_t MinimumLoggingLevel;
	bool     DisableOtherLoggingSinks; /* 1-byte C++ bool + 3 pad bytes on MSVC x64 */
} NVSDK_NGX_LoggingInfo;

typedef struct NVSDK_NGX_FeatureCommonInfo {
	NVSDK_NGX_PathListInfo PathListInfo;
	void*                  InternalData;
	NVSDK_NGX_LoggingInfo  LoggingInfo;
} NVSDK_NGX_FeatureCommonInfo;

typedef enum NVSDK_NGX_Application_Identifier_Type {
	NVSDK_NGX_Application_Identifier_Type_Application_Id = 0,
	NVSDK_NGX_Application_Identifier_Type_Project_Id     = 1
} NVSDK_NGX_Application_Identifier_Type;

typedef struct NVSDK_NGX_ProjectIdDescription {
	const char*          ProjectId;
	NVSDK_NGX_EngineType EngineType;
	const char*          EngineVersion;
} NVSDK_NGX_ProjectIdDescription;

typedef struct NVSDK_NGX_Application_Identifier {
	NVSDK_NGX_Application_Identifier_Type IdentifierType;
	union {
		NVSDK_NGX_ProjectIdDescription ProjectDesc;
		unsigned long long             ApplicationId;
	} v;
} NVSDK_NGX_Application_Identifier;

typedef struct NVSDK_NGX_FeatureDiscoveryInfo {
	NVSDK_NGX_Version                  SDKVersion;
	NVSDK_NGX_Feature                  FeatureID;
	NVSDK_NGX_Application_Identifier   Identifier;
	const wchar_t*                     ApplicationDataPath;
	const NVSDK_NGX_FeatureCommonInfo* FeatureInfo;
} NVSDK_NGX_FeatureDiscoveryInfo;

typedef enum NVSDK_NGX_Feature_Support_Result {
	NVSDK_NGX_FeatureSupportResult_Supported                      = 0,
	NVSDK_NGX_FeatureSupportResult_CheckNotPresent                = 1,
	NVSDK_NGX_FeatureSupportResult_DriverVersionUnsupported       = 2,
	NVSDK_NGX_FeatureSupportResult_AdapterUnsupported             = 4,
	NVSDK_NGX_FeatureSupportResult_OSVersionBelowMinimumSupported = 8,
	NVSDK_NGX_FeatureSupportResult_NotImplemented                 = 16
} NVSDK_NGX_Feature_Support_Result;

typedef struct NVSDK_NGX_FeatureRequirement {
	NVSDK_NGX_Feature_Support_Result FeatureSupported;
	unsigned int                     MinHWArchitecture;
	char                             MinOSVersion[255];
} NVSDK_NGX_FeatureRequirement;

typedef enum NVSDK_NGX_Resource_VK_Type {
	NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0,
	NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER    = 1
} NVSDK_NGX_Resource_VK_Type;

typedef struct NVSDK_NGX_ImageViewInfo_VK {
	VkImageView             ImageView;
	VkImage                 Image;
	VkImageSubresourceRange SubresourceRange;
	VkFormat                Format;
	unsigned int            Width;
	unsigned int            Height;
} NVSDK_NGX_ImageViewInfo_VK;

typedef struct NVSDK_NGX_BufferInfo_VK {
	VkBuffer     Buffer;
	unsigned int SizeInBytes;
} NVSDK_NGX_BufferInfo_VK;

typedef struct NVSDK_NGX_Resource_VK {
	union {
		NVSDK_NGX_ImageViewInfo_VK ImageViewInfo;
		NVSDK_NGX_BufferInfo_VK    BufferInfo;
	} Resource;
	NVSDK_NGX_Resource_VK_Type Type;
	bool                       ReadWrite; /* 1-byte C++ bool + 3 pad bytes on MSVC x64 */
} NVSDK_NGX_Resource_VK;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && defined(__x86_64__)
_Static_assert(sizeof(NVSDK_NGX_Parameter_Vtbl) == 136,
               "MSVC x64 NVSDK_NGX_Parameter vtable must be 17 slots (136 B)");
_Static_assert(sizeof(NVSDK_NGX_Resource_VK) == 56,
               "MSVC x64 NVSDK_NGX_Resource_VK must be 56 B");
_Static_assert(offsetof(NVSDK_NGX_Resource_VK, Type) == 48,
               "MSVC x64 NVSDK_NGX_Resource_VK::Type offset must be 48");
_Static_assert(offsetof(NVSDK_NGX_Resource_VK, ReadWrite) == 52,
               "MSVC x64 NVSDK_NGX_Resource_VK::ReadWrite offset must be 52");
_Static_assert(sizeof(NVSDK_NGX_FeatureDiscoveryInfo) == 56,
               "MSVC x64 NVSDK_NGX_FeatureDiscoveryInfo must be 56 B");
_Static_assert(sizeof(NVSDK_NGX_FeatureRequirement) == 264,
               "MSVC x64 NVSDK_NGX_FeatureRequirement must be 264 B");
_Static_assert(sizeof(NVSDK_NGX_LoggingInfo) == 16,
               "MSVC x64 NVSDK_NGX_LoggingInfo must be 16 B");
_Static_assert(sizeof(NVSDK_NGX_FeatureCommonInfo) == 40,
               "MSVC x64 NVSDK_NGX_FeatureCommonInfo must be 40 B");
#endif

typedef void (MVK_MS_ABI *PFN_NVSDK_NGX_ProgressCallback_C)(float InCurrentProgress, bool* OutShouldCancel);
typedef NVSDK_NGX_Result (MVK_MS_ABI *PFN_NVSDK_NGX_DLSS_OptimalSettingsCallback)(NVSDK_NGX_Parameter* InParams);
typedef NVSDK_NGX_Result (MVK_MS_ABI *PFN_NVSDK_NGX_DLSS_GetStatsCallback)(NVSDK_NGX_Parameter* InParams);

#ifdef __cplusplus
}
#endif

#endif /* NVNGX_MVK_H */
