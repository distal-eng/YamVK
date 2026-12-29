/*
 * MVKCmdAccelerationStructure.h
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
 * Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Contains portions adapted from KhronosGroup/MoltenVK PR #1967 (AntarticCoder, TheApplePieGod) under Apache-2.0.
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

#pragma once

#include "MVKDevice.h"
#include "MVKCommand.h"
#include "MVKSmallVector.h"

#import <Metal/Metal.h>
#import <Metal/MTLAccelerationStructure.h>
#import <Metal/MTLAccelerationStructureTypes.h>

class MVKAccelerationStructure;


#pragma mark -
#pragma mark MVKCmdBuildAccelerationStructure

/** Vulkan command to build or refit acceleration structures. */
class MVKCmdBuildAccelerationStructure : public MVKCommand {

public:
    VkResult setContent(MVKCommandBuffer*                                       cmdBuff,
                        uint32_t                                                infoCount,
                        const VkAccelerationStructureBuildGeometryInfoKHR*      pInfos,
                        const VkAccelerationStructureBuildRangeInfoKHR* const*  ppBuildRangeInfos);

    void encode(MVKCommandEncoder* cmdEncoder) override;
    MVKCommandKind getKind() const override { return kMVKCommandKindASWork; }
    bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }

protected:
    struct MVKAccelerationStructureBuildInfo {
        VkAccelerationStructureBuildGeometryInfoKHR info;
        MVKSmallVector<VkAccelerationStructureGeometryKHR, 3> geometries;
        MVKSmallVector<VkAccelerationStructureBuildRangeInfoKHR, 3> ranges;
    };

    MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    MVKSmallVector<MVKAccelerationStructureBuildInfo, 1> _buildInfos;
};


#pragma mark -
#pragma mark MVKCmdCopyAccelerationStructure

/** Vulkan command to copy or compact an acceleration structure. */
class MVKCmdCopyAccelerationStructure : public MVKCommand {

public:
    VkResult setContent(MVKCommandBuffer* cmdBuff,
                        VkAccelerationStructureKHR srcAccelerationStructure,
                        VkAccelerationStructureKHR dstAccelerationStructure,
                        VkCopyAccelerationStructureModeKHR copyMode);

    void encode(MVKCommandEncoder* cmdEncoder) override;
    MVKCommandKind getKind() const override { return kMVKCommandKindASWork; }
    bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }

protected:
    MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    id<MTLAccelerationStructure> _srcAccelerationStructure;
    id<MTLAccelerationStructure> _dstAccelerationStructure;
    // The Vulkan objects too: the inline-header copy kernel
    // binds each structure's RANGE through its accessor pair. Unretained, like every other
    // object a recorded command names — Vulkan's pending-use rule keeps them alive.
    MVKAccelerationStructure* _srcAS = nullptr;
    MVKAccelerationStructure* _dstAS = nullptr;
    VkCopyAccelerationStructureModeKHR _copyMode;
};


#pragma mark -
#pragma mark MVKCmdCopyAccelerationStructureToMemory

/**
 * Vulkan command to serialize an acceleration structure to memory.
 *
 * The DEVICE path only. vulkan.mm's host `vkCopyAccelerationStructureToMemoryKHR` still refuses,
 * and that refusal is conformant with the Vulkan specification: `accelerationStructureHostCommands` is
 * VK_FALSE here, so unimplemented host commands are not advertised.
 */
class MVKCmdCopyAccelerationStructureToMemory : public MVKCommand {

public:
    VkResult setContent(MVKCommandBuffer* cmdBuff,
                        VkAccelerationStructureKHR srcAccelerationStructure,
                        uint64_t dstAddress,
                        VkCopyAccelerationStructureModeKHR copyMode);

    void encode(MVKCommandEncoder* cmdEncoder) override;
    MVKCommandKind getKind() const override { return kMVKCommandKindASWork; }
    bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }

protected:
    MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    // Unretained, like every other object a recorded command names: Vulkan's pending-use rule
    // keeps the structure alive for as long as the command buffer can execute.
    MVKAccelerationStructure* _srcAS = nullptr;
    uint64_t _dstAddress = 0;
};


#pragma mark -
#pragma mark MVKCmdCopyMemoryToAccelerationStructure

/** Vulkan command to deserialize an acceleration structure from memory. */
class MVKCmdCopyMemoryToAccelerationStructure : public MVKCommand {

public:
    VkResult setContent(MVKCommandBuffer* cmdBuff,
                        uint64_t srcAddress,
                        VkAccelerationStructureKHR dstAccelerationStructure,
                        VkCopyAccelerationStructureModeKHR copyMode);

    void encode(MVKCommandEncoder* cmdEncoder) override;
    MVKCommandKind getKind() const override { return kMVKCommandKindASWork; }
    bool allowsEndTimestampLookAhead(VkDeviceSize) const override { return false; }

protected:
    MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    uint64_t _srcAddress = 0;
    MVKAccelerationStructure* _dstAS = nullptr;
};


#pragma mark -
#pragma mark MVKCmdWriteAccelerationStructuresProperties

/** Vulkan command to write acceleration structure properties to a query pool. */
class MVKCmdWriteAccelerationStructuresProperties : public MVKCommand {

public:
    VkResult setContent(MVKCommandBuffer* cmdBuff,
                        uint32_t accelerationStructureCount,
                        const VkAccelerationStructureKHR* pAccelerationStructures,
                        VkQueryType queryType,
                        VkQueryPool queryPool,
                        uint32_t firstQuery);

    void encode(MVKCommandEncoder* cmdEncoder) override;
    MVKCommandKind getKind() const override { return kMVKCommandKindRenderPassDisqualifying; }

protected:
    MVKCommandTypePool<MVKCommand>* getTypePool(MVKCommandPool* cmdPool) override;

    MVKSmallVector<VkAccelerationStructureKHR, 4> _accelerationStructures;
    VkQueryType _queryType;
    VkQueryPool _queryPool;
    uint32_t _firstQuery;
};
