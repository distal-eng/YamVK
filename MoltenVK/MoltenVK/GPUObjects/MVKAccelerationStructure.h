/*
 * MVKAccelerationStructure.h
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
#include "MVKBuffer.h"

#import <Metal/MTLAccelerationStructure.h>
#import <Metal/MTLAccelerationStructureTypes.h>

#include <atomic>
#include <mutex>

class MVKBuffer;

/**
 * The tightly packed AABB stride — two float3 corners — that MoltenVK hands Metal's
 * bounding box acceleration structure builds. Every Vulkan AABB geometry is conditioned
 * into this layout (with a conservative 1-ULP inflation) by a compute pre-pass at build
 * encode time; see MVKCmdBuildAccelerationStructure::encode().
 */
static constexpr uint32_t kMVKMTLBoundingBoxStride = 24;

/**
 * The inline acceleration-structure header (internal architecture, previously;
 * version 2 previously by the header update. The Vulkan range of an acceleration structure
 * (VkAccelerationStructureCreateInfoKHR buffer + offset, size) is driver-owned and laid out as
 *
 *     [0, 8)          uint64  MTLResourceID._impl of the Metal acceleration structure  (host, at the first build / copy)
 *     [8, 12)         uint32  instanceCount of the most recent TLAS build; 0 for a BLAS  (GPU, every build)
 *     [12, 16)        uint32  headerVersion = 2                                        (host, at the first build / copy)
 *     [16, 16+4N)     uint32  instanceShaderBindingTableRecordOffset per instance      (GPU, every TLAS build)
 *     [16+4N, 16+12N) uint32  the referenced BLAS device address per instance, LO then HI  (GPU, every TLAS build)
 *
 * The Metal acceleration structure is a separate allocation and never touches this range; the
 * fork's own shaders and kernels read it through the device address (spvTraceRay, the ray-query
 * lowering, the instance-conversion kernel for a BLAS reference, the copy and floor kernels).
 * A BLAS needs exactly kMVKASHeaderSize bytes, a TLAS kMVKASHeaderSize + 12 * N.
 *
 * ⚠ WHY THE HANDLE LIST IS HERE AND WHY IT IS RECORDED AT BUILD TIME. Vulkan's serialized
 * acceleration structure carries, after its two UUIDs and two sizes, a handleCount and that many
 * BOTTOM-LEVEL DEVICE ADDRESSES, and vkCmdCopyMemoryToAccelerationStructureKHR must re-point a
 * deserialized top-level structure's instance references at them (VK-GL-CTS rewrites that array
 * between the bottom deserializations and the top one, vkRayTracingUtil.cpp:4275). The list
 * CANNOT be recovered from the built Metal structure, which holds resolved MTLResourceIDs and not
 * addresses — but the instance-conversion dispatch already dereferences exactly these addresses at
 * build encode time to obtain those IDs, so it writes them down as it goes (at build encode time).
 *
 * ⚠ EACH ADDRESS IS TWO uint32 WORDS, LO THEN HI, DELIBERATELY. The array starts at 16 + 4N, which
 * is 8-byte aligned only when N is even, so a `device ulong` store would be misaligned for every
 * odd instance count. Splitting the value keeps the whole header a uint32 array with no padding
 * word whose position host and kernel could compute differently.
 */
static constexpr VkDeviceSize kMVKASHeaderSize = 16;
static constexpr uint32_t kMVKASHeaderVersion = 2;
static constexpr uint32_t kMVKASHeaderInstanceCountOffset = 8;
static constexpr uint32_t kMVKASHeaderVersionOffset = 12;

/** Header words per top-level instance: one SBT-offset word plus the two halves of its BLAS address. */
static constexpr uint32_t kMVKASHeaderWordsPerInstance = 3;

/**
 * Length of the device's NULL acceleration-structure range (internal architecture;
 * MVKDevice::getNullAccelerationStructureAddress()): the 16-byte header — resource ID 0, instance
 * count 0, the header version — and twelve zero table words. Production reads only the first 8
 * bytes (a structure that cannot be hit never reaches the hit-record formula); the table words
 * exist for MVK_AS_TEST_NULL_RANGE_ALIAS_FIRST, which makes the null range HIT, so that the
 * `vk_tlas + 16 + 4 * instance_id` read that follows indexes zeros and not a neighbour's bytes.
 */
static constexpr VkDeviceSize kMVKNullASRangeLength = kMVKASHeaderSize + 4 * 12;


#pragma mark -
#pragma mark MVKAccelerationStructure

/**
 * Represents a Vulkan acceleration structure.
 *
 * The Metal acceleration structure is a standalone device resource. The VkBuffer range named
 * at creation is the structure's Vulkan RANGE, and it carries the inline header above: the
 * value returned by vkGetAccelerationStructureDeviceAddressKHR is the buffer-device address of
 * that range's first byte, a real pointer, so every shader
 * derives the Metal structure and the per-instance SBT-offset table from the one value it
 * has — a descriptor slot, an instance reference, or OpConvertUToAccelerationStructureKHR.
 * There is no address registry and no per-dispatch state.
 */
class MVKAccelerationStructure : public MVKVulkanAPIDeviceObject {

public:
    VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR; }

    VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override {
        return VK_DEBUG_REPORT_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR_EXT;
    }

    /** Returns the Metal acceleration structure. */
    id<MTLAccelerationStructure> getMTLAccelerationStructure() { return _accelerationStructure; }

    /**
     * Returns the acceleration structure device address: the buffer-device address of the
     * structure's range (MVKBuffer::getMTLBufferGPUAddress + the creation offset).
     * Derived lazily at the first query and cached — VU 09541 guarantees the buffer is bound
     * by then, and creating a structure on a still-unbound buffer is legal — and 0 while the
     * buffer is unbound. Pure arithmetic: it writes nothing (the header is written by the
     * structure's first build or copy, never by creation or by this query — ).
     */
    uint64_t getDeviceAddress();

    /**
     * THE ONE accessor pair for every host-side or blit byte offset into the structure's
     * range: the range lives at rangeMTLBufferOffset bytes into rangeMTLBuffer,
     * where the offset already folds the device-memory offset of a non-heap binding. No site
     * re-derives either from [mtlBuffer gpuAddress] or hand-adds the creation offset.
     */
    id<MTLBuffer> rangeMTLBuffer();
    NSUInteger rangeMTLBufferOffset();

    /**
     * Writes the host-owned header words — the Metal resource ID at [0, 8), 0 at [8, 12) and
     * the header version at [12, 16) — into the range, once, if the buffer is bound and host
     * accessible. Idempotent and safe to call from any thread; every path that hands the
     * address to the GPU (the address query, a build encode, a descriptor write) calls it.
     */
    void ensureHeaderWritten();

    /** Returns the size of this acceleration structure, as declared at creation. */
    VkDeviceSize getSize() const { return _size; }

    /** Returns the backing Vulkan buffer of this acceleration structure. */
    MVKBuffer* getBuffer() const { return _buffer; }

    /**
     * Returns the type this structure was CREATED with (TOP_LEVEL, BOTTOM_LEVEL or GENERIC) — a
     * constant of the object, unlike the role a GENERIC structure's latest build gave it. : a
     * structure created BOTTOM_LEVEL can only ever be built bottom-level, so its header count word
     * is invariantly the zero the host wrote, and its builds need no header dispatch.
     */
    VkAccelerationStructureTypeKHR getType() const { return _type; }

    /**
     * Populates a new Metal acceleration structure descriptor from a Vulkan build info.
     * Exactly one of pRangeInfos (build/refit time) and pMaxPrimitiveCounts (size query
     * time) must be non-null. At size-query time, buffer device addresses in the build
     * info may be null and are not resolved. The caller is responsible for releasing
     * the returned object. Returns nil if the build info cannot be translated.
     */
    static MTLAccelerationStructureDescriptor* newMTLAccelerationStructureDescriptor(MVKDevice* mvkDvc,
                                                                                     const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
                                                                                     const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfos,
                                                                                     const uint32_t* pMaxPrimitiveCounts);

    /**
     * Returns a retained, fully populated Metal descriptor for a build targeting this
     * acceleration structure, reusing the descriptor object graph cached from a prior
     * build of the same shape (per-frame refits and rebuilds), or creating a fresh one.
     * Return the descriptor via recycleMTLDescriptor(). Returns nil if the build info
     * cannot be translated. Thread-safe.
     */
    MTLAccelerationStructureDescriptor* acquireMTLDescriptor(MVKDevice* mvkDvc,
                                                             const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
                                                             const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfos,
                                                             uint64_t& outShapeKey);

    /**
     * Returns a descriptor obtained from acquireMTLDescriptor() to this acceleration
     * structure's cache, or releases it if the cache slot is occupied or contended.
     * Data buffer references are cleared, so a cached descriptor never extends the
     * lifetime of the buffers of the build it came from. Thread-safe.
     */
    void recycleMTLDescriptor(MTLAccelerationStructureDescriptor* descriptor, uint64_t shapeKey);

    /** Populates the required build sizes for an acceleration structure and its scratch buffer. */
    static void getBuildSizes(MVKDevice* mvkDvc,
                              VkAccelerationStructureBuildTypeKHR buildType,
                              const VkAccelerationStructureBuildGeometryInfoKHR* pBuildInfo,
                              const uint32_t* pMaxPrimitiveCounts,
                              VkAccelerationStructureBuildSizesInfoKHR* pSizeInfo);

    MVKAccelerationStructure(MVKDevice* device, const VkAccelerationStructureCreateInfoKHR* pCreateInfo);

    ~MVKAccelerationStructure() override;

protected:
    void propagateDebugName() override {}

    id<MTLAccelerationStructure> _accelerationStructure = nil;
    MVKBuffer* _buffer = nullptr;
    VkDeviceSize _bufferOffset = 0;
    VkDeviceSize _size = 0;
    VkAccelerationStructureTypeKHR _type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
    std::atomic<uint64_t> _address { 0 };
    std::atomic<bool> _headerWritten { false };
    MVKSparseHeaderBackingKey _writtenHeaderStart MVK_GUARDED_BY(_headerWriteMutex);
    MVKSparseHeaderBackingKey _writtenHeaderEnd MVK_GUARDED_BY(_headerWriteMutex);
    std::mutex _headerWriteMutex;
    MTLAccelerationStructureDescriptor* _cachedDescriptor = nil;
    uint64_t _cachedShapeKey = 0;
    os_unfair_lock _descriptorLock = OS_UNFAIR_LOCK_INIT;
};
