/*
 * MVKCmdAccelerationStructure.mm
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

#include "MVKCmdAccelerationStructure.h"
#include "MVKCmdDebug.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKAccelerationStructure.h"
#include "MVKBuffer.h"
#include "MVKFoundation.h"
#include "MVKQueryPool.h"
#include "MVKTestKnobs.h"

#include <Metal/Metal.h>
#include <cstdio>
#include <numeric>

/**
 * MVK_AS_TEST_NO_AABB_COMPACT=1 tells the AABB conditioning kernel the source array is ALREADY
 * packed at kMVKMTLBoundingBoxStride, ignoring the app's declared stride — the diagnostic for
 * acceleration-structure compaction. Every Vulkan AABB geometry is rewritten into a
 * dedicated 24-byte-stride buffer, and the whole point of passing `aabbData.stride` to the kernel
 * is that the SOURCE may be at any legal stride >= 24; a build that reads a 32-byte-strided array
 * as if it were packed picks up each box's padding as the next box's coordinates.
 *
 * ⚠ THIS IS NOT THE INFLATION CLAUSE, and it deliberately leaves the 1-ULP conditioning alone.
 * The inflation, NaN-inactive and denormal clauses of ray-tracing validation all turn on what Metal's bounding-box
 * candidate test does with an edge-valued box — unmeasured on this hardware, and if Metal produces
 * a candidate for a NaN box the correct driver rejects.
 *
 * ⚠ WHY NOT "BIND THE SOURCE STRIDE ON THE DESCRIPTOR" (the more obvious knob). That makes Metal
 * read the PACKED destination buffer at a larger stride, i.e. off the end of an allocation sized
 * aabbCount * 24 — an out-of-bounds GPU read whose result is a property of the temp-buffer pool,
 * not of the compaction. Mis-telling the KERNEL keeps every access in bounds and makes the wrong
 * box exactly computable from the fixture.
 */
static bool mvkASTestNoAabbCompact() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_NO_AABB_COMPACT");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

static bool mvkASTestUnpooledConditionCopy() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_UNPOOLED_CONDITION_COPY");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

static bool mvkASTestScalarCopyVertices() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SCALAR_COPY_VERTICES");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

// diagnostic hook retaining convert/serialize MTLFences across builds/serializations in one CB.
static bool mvkASTestReuseConvertFence() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_REUSE_CONVERT_FENCE");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

// Lightweight non-TEST observation flag logging convert/serialize MTLFence pointers on update/wait.
static void mvkASObsFence(const char* kind, id<MTLFence> fence) {
    static const bool on = mvkTestKnobOn(getenv("MVK_AS_OBS_FENCE"));
    if (on) {
        fprintf(stderr, "ASFENCE kind=%s fence=%p\n", kind, fence);
        fflush(stderr);
    }
}

static inline NSUInteger mvkAlignByteOffsetGeneral(NSUInteger offset, NSUInteger align) {
    if (align <= 1) { return offset; }
    NSUInteger rem = offset % align;
    return rem ? (offset + (align - rem)) : offset;
}

/*
 * Note: on Apple Silicon, encoding a full build from the same descriptor produces identical
 * geometry to a refit (the source supplies topology). Use `MVK_AS_TEST_REFIT_SRC_IS_DST`
 * below to test incorrect refit source selection.
 */

/**
 * MVK_AS_TEST_REFIT_SRC_IS_DST=1 passes the DESTINATION structure where the refit's source
 * belongs, ignoring `buildInfo.srcAccelerationStructure` — the diagnostic for the second half
 * of refit source acceleration-structure lifetime, and the shape a
 * copy-paste in this five-argument message actually takes.
 *
 * ⚠ It is deliberately invisible to an IN-PLACE refit, where src == dst by definition. That is
 * what makes the pair attributable: the in-place arm is the control that shows a refit still works
 * under the knob, and only the out-of-place arm — whose destination was never built — goes red.
 */
static bool mvkASTestRefitSrcIsDst() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_REFIT_SRC_IS_DST");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_SKIP_TABLE_WRITE=1 makes the instance-conversion kernel leave the destination's
 * inline header alone — no count word at [8, 12), no table words at [16, 16 + 4N) and no handle
 * words at [16 + 4N, 16 + 12N) — while still
 * converting the instance descriptors the Metal build consumes.
 * The fault-injection check for acceleration-structure header validation (build, refit, and GENERIC): the structure still
 * builds and traces, only the header the driver's own shaders read goes stale, which is exactly the
 * regression the arms exist to catch. A bottom-level or N = 0 build, whose dispatch does nothing
 * else, is skipped entirely under the knob.
 */
// Diagnostic toggle (MVK_AS_TEST_NO_SRC_LENGTH_CLAMP=1): skip the instance-source length clamp below, so a
// top-level build whose source VkBuffer holds fewer instances than its primitiveCount converts and
// builds every instance it was asked for, reading past the source — the driver on the same
// binary. Short-source header validation must FAIL under it (the header's [8,12) count reads the unclamped N).
static bool mvkASTestNoSrcLengthClamp() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_NO_SRC_LENGTH_CLAMP");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

static bool mvkASTestSkipTableWrite() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SKIP_TABLE_WRITE");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_TABLE_AT_ZERO=1 makes the instance-conversion kernel write 0 for every per-instance
 * SBT-offset word of the table (the count word, the handle array and the descriptors are
 * untouched — this knob is about the record offset, and zeroing the handle array here would
 * silently disarm serialization's arms for an unrelated reason). The fault-injection check for
 * regression arms a-d: every trace and every ray query then resolves record 0 / offset 0 instead
 * of the instance's own instanceShaderBindingTableRecordOffset, so the arms' distinct-record
 * markers collapse and must FAIL. Independent of MVK_AS_TEST_ADDR_ALIAS_FIRST, the second fault-injection check
 * route (through the address rather than the table).
 */
static bool mvkASTestTableAtZero() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_TABLE_AT_ZERO");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_NULL_RANGE_ALIAS_FIRST=1 (internal architecture) points the device's
 * NULL acceleration-structure range at the first top-level structure a build targets: its
 * resource-ID word, 0 in production (Metal's null structure, a miss), becomes that structure's
 * Metal resource ID. Every "null" descriptor then TRACES A REAL STRUCTURE, so the null-descriptor
 * gates — regression in a ray-tracing pipeline, regression through a ray query — read a hit
 * where the contract says miss, and fail BY VALUE.
 * ⚠ THAT SHAPE IS THE POINT. The obvious fault-injection check, writing address 0 where the null range belongs,
 * would make the shader load through address 0: a GPU fault, in the per-build net, on a machine
 * that has panicked under exactly that. A refusal proof never arms a fault (rebuild plan rule 9).
 */
static bool mvkASTestNullRangeAliasFirst() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_NULL_RANGE_ALIAS_FIRST");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_ALWAYS_HEADER_DISPATCH=1 restores the Phase-3 behaviour in which EVERY build
 * info encodes the convert kernel, a bottom-level build into a bottom-level-typed structure
 * included — a compute pass whose only effect is `dstHeader[2] = 0`, a zero the host already wrote.
 * MEASURED at +3 us of CPU encode (+15-20 %) and +7-10 % on the GPU timeline per build or refit
 * The fault-injection check of header-dispatch validation, which reads the
 * MVK_AS_TEST_CONVERT_OBS record below.
 */
static bool mvkASTestAlwaysHeaderDispatch() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_ALWAYS_HEADER_DISPATCH");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_CONVERT_OBS=1 prints one record per build info at encode time, on stderr:
 *     ASCONV created=<type> build=<type> convert=<n> dispatch=<0|1>
 * `created` is the destination's creation type and `build` the build's (0 TOP_LEVEL, 1 BOTTOM_LEVEL,
 * 2 GENERIC, the Vulkan enum values), `convert` the instances the kernel converts, and `dispatch`
 * whether the convert / header kernel was encoded for this build info. It is the driver-side
 * counter that header-dispatch validation reads: the property — "no compute pass for a bottom-level-typed
 * build" — has no other observable, because the pass it removes wrote a value that was already there.
 */
static bool mvkASTestConvertObs() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_CONVERT_OBS");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_COPY_NO_HEADER=1 skips the header-copy kernel after a clone / compact copy, so the
 * destination keeps whatever [8, 16 + 12N) held (zero count, no table, no handles) while Metal's copy of the
 * structure itself completes. The fault-injection check for acceleration-structure header validation (clone and compact).
 */
static bool mvkASTestCopyNoHeader() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_COPY_NO_HEADER");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_SERIAL_NO_RANGE=1 serializes Vulkan's header and the payload but NOT the driver's own
 * inline range, and on deserialize writes no destination header at all. The fault-injection check for the
 * serialization arms that read a per-instance SBT record back: Vulkan's format has nowhere to
 * carry that table, so a deserialized top-level structure traces with a zero table and every
 * instance resolves record 0.
 */
static bool mvkASTestSerialNoRange() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SERIAL_NO_RANGE");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_SERIAL_NO_PAYLOAD=1 moves the header and the driver range but not the structure's
 * byte image. The fault-injection check for every arm that TRACES a deserialized structure: the headers are all
 * correct and the traversal data is absent, which is exactly test's discrimination
 * control expressed as a knob — an arm that passes under this one was not reading the payload.
 */
static bool mvkASTestSerialNoPayload() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SERIAL_NO_PAYLOAD");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_SERIAL_NO_REPOINT=1 takes the deserialized structure's handle array from the FORK
 * RANGE that rode with the payload — the addresses the SOURCE referenced — instead of from
 * Vulkan's header, which the application has rewritten to the new bottom-level addresses. The
 * diagnostic toggle for handle re-pointing: a shallow re-serialization then lists the old
 * addresses and `areAddressesTheSame(outAddrs, header)` fails, which is the one comparison
 * VK-GL-CTS's RayTracingHeaderBottomAddressTestInstance makes.
 */
static bool mvkASTestSerialNoRepoint() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SERIAL_NO_REPOINT");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

/**
 * MVK_AS_TEST_SERIAL_DEST_PAYLOAD=1 restores a REFUTED derivation: the deserialize kernel sizes the
 * payload from the DESTINATION's heap footprint instead of from the image's own serializedSize.
 * Vulkan requires only that the destination be at least `deserializedSize` (VU 03414), so an
 * application may deserialize into a LARGER structure — and this then reads past the end of the
 * application's buffer and puts the driver range's base past where it was written. Found by review,
 * not by a red arm: the CTS creates its destination at exactly `deserializedSize` in both
 * serialization groups, so no case in either reaches it. The fault-injection check for serialized-TLAS header validation's
 * oversized-destination assertions.
 */
static bool mvkASTestSerialDestPayload() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] {
        const char* s = getenv("MVK_AS_TEST_SERIAL_DEST_PAYLOAD");
        return mvkTestKnobOn(s);
    }();
    return on;
#else
    return false;
#endif
}

// The serialization flag word the two kernels read (MVKCommandResourceFactory.mm).
static uint32_t mvkASSerialFlags() {
    return (mvkASTestSerialNoRange()    ? 1u : 0u)
         | (mvkASTestSerialNoPayload()  ? 2u : 0u)
         | (mvkASTestSerialNoRepoint()  ? 4u : 0u)
         | (mvkASTestSerialDestPayload()? 8u : 0u);
}

// The number of INSTANCES a structure's range can describe behind its 16-byte header — three
// words each, one SBT-offset word and the two halves of the instance's BLAS device address
// . A conforming app never sees this bind: the size rule reserves 16 + 12 * N.
static uint32_t mvkASInstanceCapacity(MVKAccelerationStructure* as) {
    VkDeviceSize size = as->getSize();
    if (size <= kMVKASHeaderSize) { return 0; }
    VkDeviceSize words = (size - kMVKASHeaderSize) / sizeof(uint32_t);
    return (uint32_t)std::min<VkDeviceSize>(words / kMVKASHeaderWordsPerInstance, UINT32_MAX);
}

#pragma mark -
#pragma mark MVKCmdBuildAccelerationStructure

VkResult MVKCmdBuildAccelerationStructure::setContent(MVKCommandBuffer* cmdBuff,
                                                      uint32_t infoCount,
                                                      const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
                                                      const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos) {
    _buildInfos.clear();
    _buildInfos.reserve(infoCount);
    for (uint32_t i = 0; i < infoCount; i++) {
        MVKAccelerationStructureBuildInfo& info = _buildInfos.emplace_back();
        info.info = pInfos[i];
        info.info.pNext = nullptr;

        uint32_t geomCount = pInfos[i].geometryCount;
        info.geometries.reserve(geomCount);
        for (uint32_t g = 0; g < geomCount; g++) {
            info.geometries.push_back(pInfos[i].pGeometries ? pInfos[i].pGeometries[g] : *pInfos[i].ppGeometries[g]);
        }
        info.ranges.assign(ppBuildRangeInfos[i], ppBuildRangeInfos[i] + geomCount);

        info.info.pGeometries = info.geometries.data();
        info.info.ppGeometries = nullptr;
    }

    return VK_SUCCESS;
}

void MVKCmdBuildAccelerationStructure::encode(MVKCommandEncoder* cmdEncoder) {
    MVKDevice* mvkDvc = cmdEncoder->getDevice();
    // The conversion dispatches below mutate the Metal compute encoder's pipeline and
    // buffer slots 0-3. Route every mutation through the compute state tracker so a
    // subsequent app vkCmdDispatch sharing this encoder rebinds what changed —
    // raw [encoder setX] calls here leave the tracker describing bindings the encoder
    // no longer has, and the next tracker-skipped rebind executes the WRONG pipeline
    // or reads a conversion temp as a descriptor argument buffer (Invalid Resource
    // device loss, heavy path-tracing workloads menu entry; same invariant MVKCmdTraceRays maintains).
    auto& mtlComputeState = cmdEncoder->getState().mtlCompute();

    // Phase 1: Convert the Vulkan instance arrays of all top-level builds to Metal
    // indirect instance descriptors, batched into a single compute pass, and write every
    // destination's inline header: the SAME kernel runs for
    // EVERY build — TOP or BOTTOM, mode BUILD or UPDATE, N = 0 included — with max(N, 1)
    // threads, so thread 0 always writes the instance count word (0 for a bottom-level
    // build, which keeps a GENERIC structure honest after it changes role) and each converted
    // instance writes its SBT record offset into the destination's own table at 16 + 4·i and the
    // BLAS address it references into the handle array at 16 + 4·N + 8·i. An
    // instance's accelerationStructureReference is the referenced structure's range address;
    // the kernel dereferences it for the Metal resource ID in that range's first 8 bytes.
    MVKSmallVector<const MVKMTLBufferAllocation*, 4> instanceBuffs;
    instanceBuffs.reserve(_buildInfos.size());
    bool needsConvertFence = false;

    // Metal requires an instance count buffer per indirect instance descriptor;
    // gather the counts of all top-level builds into one upload.
    MVKSmallVector<int32_t, 4> countSlots;
    countSlots.reserve(_buildInfos.size());
    MVKSmallVector<uint32_t, 4> instanceCounts;

    // Every bottom-level AABB geometry is conditioned by the same compute pass — compacted to
    // the packed 24-byte stride and inflated outward by 1 ULP per component — and the build is
    // pointed at the conditioned copy below. The inflation works around Metal treating AABB
    // boundaries as exclusive during candidate generation: a ray lying exactly in the shared
    // face plane of adjacent boxes otherwise yields no candidate from either box (proven on
    // device; the dEQP-VK.*.aabbs.*.padded family fails 3,072 CTS cases through exactly that
    // shape). Vulkan explicitly allows conservative AABB candidates, so every client is safe.
    // Records which Metal geometry descriptor to rebind, by the same index the descriptor
    // array is built with.
    struct AABBCondition {
        size_t entryIdx;
        uint32_t geomObjIdx;
        id<MTLBuffer> mtlBuffer;    // conditioned copy, at offset aligned to lcm(24, mtlBufferAlignment)
        NSUInteger offset;
    };
    MVKSmallVector<AABBCondition, 4> aabbConditions;

    // Triangle geometries with a transformData buffer: Metal expects an
    // MTLPackedFloat4x3 (four packed columns) where Vulkan supplies a row-major
    // 3x4 VkTransformMatrixKHR — even the identity does not survive binding the
    // app bytes directly. A one-thread kernel transposes into a 48-byte temp,
    // rebound in phase 2 (the TLAS instance convert kernel already does the same
    // transpose for instance transforms). Same record/rebind scheme as AABBs.
    struct TransformCondition {
        size_t entryIdx;
        uint32_t geomObjIdx;
        id<MTLBuffer> mtlBuffer;    // transposed matrix, 48 bytes
        NSUInteger offset;
    };
    MVKSmallVector<TransformCondition, 4> transformConditions;

    // Triangle geometries whose Metal vertexBufferOffset would not be a multiple
    // of vertexStride: the consumed vertex range is copied to offset 0 of a
    // dedicated temp buffer (same record/rebind scheme).
    MVKSmallVector<TransformCondition, 4> vertexConditions;

    // Round-7 conversion-cost instrumentation.
    // A gameplay capture put 75% of GPU time in this one encoder at ~131 ms per
    // frame, and it carries four different dispatches. These counters say which
    // one, and with how much data, so the sub-path can be attributed without
    // guessing. Gated on MVK_CONFIG_PERFORMANCE_TRACKING; zero cost when off.
    struct ConvertStats {
        uint32_t instanceDispatches = 0, aabbDispatches = 0;
        uint32_t transposeDispatches = 0, vertexCopies = 0;
        uint64_t instances = 0, aabbs = 0, vertexCopyBytes = 0, vertexCopyMaxBytes = 0;
    } convStats;
    const bool trackConvert = cmdEncoder->getMVKConfig().performanceTracking;

    for (size_t entryIdx = 0; entryIdx < _buildInfos.size(); entryIdx++) {
        MVKAccelerationStructureBuildInfo& entry = _buildInfos[entryIdx];
        const auto& buildInfo = entry.info;
        const MVKMTLBufferAllocation* tmpBuff = nullptr;

        if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
            // bound the instance READ by the source VkBuffer before anything downstream reads
            // the count. `MVKResolvedBufferRegion::length` is the bytes from the address to the end
            // of the app's buffer; Metal itself completes a build against a 1-byte instance buffer
            // with no error, so an app whose range claims more instances
            // than its buffer holds — a VU violation, VUID-vkCmdBuildAccelerationStructuresKHR-
            // pInfos-03715 — was a SILENT out-of-bounds GPU read. Clamping the range's own
            // primitiveCount here narrows every consumer at once: the count buffer (next line),
            // the conversion (convertCount), the header's [8,12) instance count and Metal's
            // maxInstanceCount (acquireMTLDescriptor takes entry.ranges below).
            if (!entry.ranges.empty() && entry.ranges[0].primitiveCount > 0 &&
                buildInfo.geometryCount == 1 &&
                buildInfo.pGeometries[0].geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR &&
                !mvkASTestNoSrcLengthClamp()) {
                const VkAccelerationStructureGeometryInstancesDataKHR& instData = buildInfo.pGeometries[0].geometry.instances;
                MVKResolvedBufferRegion src = mvkDvc->resolveBufferDeviceAddress(instData.data.deviceAddress);
                if (src) {
                    const VkDeviceSize recBytes = instData.arrayOfPointers ? sizeof(VkDeviceAddress) : sizeof(VkAccelerationStructureInstanceKHR);
                    VkDeviceSize primOff = entry.ranges[0].primitiveOffset;
                    if (primOff > src.length) { primOff = src.length; }	// clamp the low end first
                    const VkDeviceSize avail = src.length - primOff;	// then subtract, which cannot underflow
                    const uint32_t fit = (uint32_t)std::min<VkDeviceSize>(avail / recBytes, UINT32_MAX);
                    if (entry.ranges[0].primitiveCount > fit) {
                        mvkDvc->reportError(VK_ERROR_UNKNOWN, "vkCmdBuildAccelerationStructuresKHR(): a top-level build asks for %u instance%s but its source (device address 0x%llx, primitiveOffset %llu) holds only %u in the %llu bytes left in its VkBuffer; building the %u it holds.",
                                            entry.ranges[0].primitiveCount, entry.ranges[0].primitiveCount == 1 ? "" : "s",
                                            (unsigned long long)instData.data.deviceAddress, (unsigned long long)primOff,
                                            fit, (unsigned long long)src.length, fit);
                        entry.ranges[0].primitiveCount = fit;
                    }
                }
            }
            countSlots.push_back((int32_t)instanceCounts.size());
            instanceCounts.push_back(entry.ranges.empty() ? 0 : entry.ranges[0].primitiveCount);
        } else {
            countSlots.push_back(-1);
        }

        auto* dstAccStruct = (MVKAccelerationStructure*)buildInfo.dstAccelerationStructure;
        // The host-owned header words exist before any GPU write into the range (a
        // structure created on a then-unbound buffer is written here at the latest).
        dstAccStruct->ensureHeaderWritten();
        // TEST ONLY (see the knob): the first top-level build's structure stands in for "null".
        if (mvkASTestNullRangeAliasFirst() && buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
            mvkDvc->aliasNullAccelerationStructureRangeForTest(dstAccStruct->getMTLAccelerationStructure().gpuResourceID._impl);
        }

        uint32_t instanceCount = 0;			// the build's primitiveCount for a TLAS, 0 for a BLAS
        uint32_t convertCount = 0;			// instances the kernel converts (the source resolved)
        MVKResolvedBufferRegion instSrc;
        NSUInteger srcOffset = 0;
        uint32_t arrayOfPointers = 0;
        if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
            buildInfo.geometryCount == 1 &&
            buildInfo.pGeometries[0].geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR &&
            !entry.ranges.empty()) {
            const VkAccelerationStructureGeometryInstancesDataKHR& instData = buildInfo.pGeometries[0].geometry.instances;
            instanceCount = entry.ranges[0].primitiveCount;
            arrayOfPointers = instData.arrayOfPointers ? 1u : 0u;
            if (instanceCount > 0) {
                instSrc = mvkDvc->resolveBufferDeviceAddress(instData.data.deviceAddress);
                if (instSrc) {
                    srcOffset = instSrc.offset + entry.ranges[0].primitiveOffset;
                    convertCount = instanceCount;
                    tmpBuff = cmdEncoder->getTempMTLBuffer(sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) * instanceCount, true);
                }
            }
        }

        // Unreachable for a conforming app (the size rule reserves 16 + 12·N): report and
        // clamp the table write to what the range holds, so the kernel never writes past it.
        uint32_t instanceCapacity = mvkASInstanceCapacity(dstAccStruct);
        if (convertCount > instanceCapacity) {
            mvkDvc->reportError(VK_ERROR_UNKNOWN, "vkCmdBuildAccelerationStructuresKHR(): a top-level build of %u instances targets an acceleration structure of %llu bytes, which holds %u instances behind its inline header; vkGetAccelerationStructureBuildSizesKHR reports 16 + 12 * maxInstanceCount. The table is clamped.", convertCount, (unsigned long long)dstAccStruct->getSize(), instanceCapacity);
        }
        const bool skipHeader = mvkASTestSkipTableWrite();
        // a HEADER-ONLY dispatch (nothing to convert) exists to
        // write the count word, and for a destination CREATED bottom-level that word is invariantly
        // the zero ensureHeaderWritten() put there from the host: such a structure can only ever be
        // built bottom-level, a copy from a bottom-level source carries N = 0, and no valid path
        // writes anything else. So it gets no compute pass at all — which is what a bottom-level
        // build cost before inline-header layout, and MEASURED +3 us CPU and +7-10 % GPU per build or refit
        // since. TOP_LEVEL and GENERIC keep the dispatch.
        // ⚠ GENERIC MUST KEEP IT, and must not be "optimised" with a host-tracked "was ever built
        // top-level" flag: a GENERIC structure changes role between builds, and two command
        // buffers recorded out of execution order defeat any host-side memory of which role came
        // last — the reason gives for reading N on the GPU in the first place.
        const bool headerOnlyIsRedundant = dstAccStruct->getType() == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
                                           !mvkASTestAlwaysHeaderDispatch();
        // Under the SKIP_TABLE_WRITE fault-injection check a dispatch that would only write the header has nothing
        // left to do; every other build still converts its instance descriptors.
        const bool encodeConvert = convertCount > 0 || !(skipHeader || headerOnlyIsRedundant);
        if (mvkASTestConvertObs()) {
            fprintf(stderr, "ASCONV created=%d build=%d convert=%u dispatch=%d\n", (int)dstAccStruct->getType(),
                    (int)buildInfo.type, convertCount, encodeConvert ? 1 : 0);
        }
        if (encodeConvert) {
            id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getCoalescedOrNewASConvertEncoder();
            id<MTLComputePipelineState> mtlConvertState = cmdEncoder->getCommandEncodingPool()->getCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState();
            mtlComputeState.bindPipeline(mtlConvertEncoder, mtlConvertState);
            id<MTLBuffer> dummyBuff = mvkDvc->getDummyBlitMTLBuffer();
            mtlComputeState.bindBuffer(mtlConvertEncoder, instSrc ? instSrc.mtlBuffer : dummyBuff, instSrc ? srcOffset : 0, 0);
            mtlComputeState.bindBuffer(mtlConvertEncoder, tmpBuff ? tmpBuff->_mtlBuffer : dummyBuff, tmpBuff ? tmpBuff->_offset : 0, 1);
            struct { uint32_t srcStride, instanceCount, arrayOfPointers, headerInstanceCount, instanceCapacity, flags; } convertParams = {
                (uint32_t)sizeof(VkAccelerationStructureInstanceKHR),
                convertCount,
                arrayOfPointers,
                std::min(convertCount, instanceCapacity),
                instanceCapacity,
                (skipHeader ? 1u : 0u) | (mvkASTestTableAtZero() ? 2u : 0u),
            };
            cmdEncoder->setComputeBytes(mtlConvertEncoder, &convertParams, sizeof(convertParams), 2);
            // The destination's RANGE, bound through the one accessor pair so the header
            // and table writes land inside the app's own buffer at the structure's offset — a
            // tracked binding, so Metal orders it against every later reader of that buffer.
            mtlComputeState.bindBuffer(mtlConvertEncoder, dstAccStruct->rangeMTLBuffer(), dstAccStruct->rangeMTLBufferOffset(), 3);

            NSUInteger threadCount = std::max<NSUInteger>(convertCount, 1);
            if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
                [mtlConvertEncoder dispatchThreads: MTLSizeMake(threadCount, 1, 1)
                             threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
            } else {
                [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(threadCount, mtlConvertState.threadExecutionWidth), 1, 1)
                                  threadsPerThreadgroup: MTLSizeMake(mtlConvertState.threadExecutionWidth, 1, 1)];
            }
            needsConvertFence = true;
            if (trackConvert) { convStats.instanceDispatches++; convStats.instances += convertCount; }
        }
        instanceBuffs.push_back(tmpBuff);

        if (buildInfo.type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) { continue; }

        uint32_t geomObjIdx = 0;
        for (uint32_t g = 0; g < buildInfo.geometryCount && g < entry.ranges.size(); g++) {
            const VkAccelerationStructureGeometryKHR& geom = buildInfo.pGeometries[g];
            // Walk the geometry descriptor index exactly as the descriptor array is built and
            // updated: unsupported geometry types are skipped there without consuming a slot.
            if (geom.geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
                geom.geometryType != VK_GEOMETRY_TYPE_AABBS_KHR) { continue; }
            uint32_t thisGeomObjIdx = geomObjIdx++;

            if (geom.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                const VkAccelerationStructureGeometryTrianglesDataKHR& triData = geom.geometry.triangles;

                // Metal requires vertexBufferOffset to be a multiple of vertexStride,
                // but Vulkan only requires vertex-component alignment — Amber, for one,
                // packs per-geometry vertex data at 8-aligned offsets with stride 12,
                // which makes the Metal build silently produce garbage. Copy the
                // consumed vertex range to offset 0 of a dedicated temp when misaligned.
                bool useIndices = triData.indexType != VK_INDEX_TYPE_NONE_KHR;
                uint32_t primCount = entry.ranges[g].primitiveCount;
                if (triData.vertexStride && primCount) {
                    auto vtx = mvkDvc->resolveBufferDeviceAddress(triData.vertexData.deviceAddress);
                    NSUInteger effOffset = vtx ? vtx.offset + (entry.ranges[g].firstVertex * triData.vertexStride)
                                                 + (useIndices ? 0 : entry.ranges[g].primitiveOffset)
                                               : 0;
                    if (vtx && (effOffset % triData.vertexStride) != 0) {
                        NSUInteger copyLen = (useIndices ? (NSUInteger)triData.maxVertex + 1
                                                         : (NSUInteger)primCount * 3) * triData.vertexStride;
                        const NSUInteger stride = triData.vertexStride;
                        const uint64_t lcm16 = (stride <= 4096) ? ((16ull / std::gcd<uint64_t>(16ull, stride)) * stride) : uint64_t(stride);
                        const NSUInteger alignTo = (lcm16 <= 4096ull) ? (NSUInteger)lcm16 : stride;
                        const NSUInteger padMax = (alignTo > 1) ? (alignTo - 1) : 0;
                        const NSUInteger maxPrivateLen = cmdEncoder->getMetalFeatures().maxMTLBufferSize;
                        const bool unpooled = mvkASTestUnpooledConditionCopy();
                        id<MTLBuffer> vertBuff = nil;
                        NSUInteger vertBuffBaseOfs = 0;
                        NSUInteger alignedVertOfs = 0;
                        if (!unpooled && padMax < maxPrivateLen && copyLen <= maxPrivateLen - padMax) {
                            if (const MVKMTLBufferAllocation* alloc = cmdEncoder->getTempMTLBuffer(copyLen + padMax, true, false)) {
                                vertBuff = alloc->_mtlBuffer;
                                vertBuffBaseOfs = alloc->_offset;
                                alignedVertOfs = mvkAlignByteOffsetGeneral(vertBuffBaseOfs, alignTo);
                                mvkDvc->noteASConditionAllocation(true);
                            }
                        } else {
                            id<MTLBuffer> bigBuff = [cmdEncoder->getMTLDevice() newBufferWithLength: copyLen
                                                                                            options: MTLResourceStorageModePrivate];	// retained
                            if (bigBuff) {
                                mvkDvc->noteASConditionAllocation(false);
                                if (cmdEncoder->_mtlCmdBuffer) {
                                    cmdEncoder->beginAsyncCompletion();
                                    [cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
                                        [bigBuff release];
                                        mvkDvc->endAsyncCompletion();
                                    }];
                                    vertBuff = bigBuff;
                                } else {
                                    [bigBuff release];
                                }
                            }
                        }
                        if (vertBuff) {
                            id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getCoalescedOrNewASConvertEncoder();
                            id<MTLComputePipelineState> mtlCopyState = cmdEncoder->getCommandEncodingPool()->getCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState();
                            mtlComputeState.bindPipeline(mtlConvertEncoder, mtlCopyState);
                            // The copy kernel's offsets are 32-bit: bind the source at an aligned base
                            // below effOffset so only the small residual rides the kernel param (a raw
                            // (uint32_t)effOffset truncates for vertex data past 4 GiB in a large buffer).
                            NSUInteger srcBaseOfs = effOffset & ~(NSUInteger)0xFF;   // 256 B: >= any Metal buffer-offset alignment
                            mtlComputeState.bindBuffer(mtlConvertEncoder, vtx.mtlBuffer, srcBaseOfs, 0);
                            mtlComputeState.bindBuffer(mtlConvertEncoder, vertBuff, vertBuffBaseOfs, 1);
                            // Choose copy granularity from true Metal-buffer offsets (vtx.offset already includes
                            // mtlBufferOffset, and both id<MTLBuffer> bases are page/256B-aligned). Modes 3 (uint4,
                            // 16B-aligned) and 2 (packed_uint4, 4B-aligned) copy 16B/thread; mode 0 copies bytes
                            // (2-byte vertex formats at 2-aligned offsets); mode 1 is the 4B/thread diagnostic.
                            uint32_t srcResidual = (uint32_t)(effOffset - srcBaseOfs);
                            uint32_t dstResidual = (uint32_t)(alignedVertOfs - vertBuffBaseOfs);
                            const NSUInteger combinedAlign = (srcBaseOfs + srcResidual) | (vertBuffBaseOfs + dstResidual);
                            uint32_t wordMode;
                            if (mvkASTestScalarCopyVertices()) {
                                wordMode = ((combinedAlign & 3u) == 0u) ? 1u : 0u;
                            } else if ((combinedAlign & 15u) == 0u) {
                                wordMode = 3u;
                            } else if ((combinedAlign & 3u) == 0u) {
                                wordMode = 2u;
                            } else {
                                wordMode = 0u;
                            }
                            struct MVKCopyVerticesParamsCPU { uint32_t srcOffset, dstOffset, wordMode, _pad; uint64_t size; };
                            static_assert(sizeof(MVKCopyVerticesParamsCPU) == 24 && alignof(MVKCopyVerticesParamsCPU) == 8,
                                          "MVKCopyVerticesParamsCPU ABI mismatch");
                            MVKCopyVerticesParamsCPU copyInfo = { srcResidual, dstResidual, wordMode, 0u, (uint64_t)copyLen };
                            cmdEncoder->setComputeBytes(mtlConvertEncoder, &copyInfo, sizeof(copyInfo), 2);
                            NSUInteger copyThreads = (wordMode >= 2u)
                                ? ((copyLen >> 4) + ((copyLen & 15u) >> 2) + (copyLen & 3u))
                                : (wordMode ? ((copyLen >> 2) + (copyLen & 3u)) : copyLen);
                            mvkDvc->noteASCopyVerticesMode(wordMode);
                            if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
                                [mtlConvertEncoder dispatchThreads: MTLSizeMake(copyThreads, 1, 1)
                                             threadsPerThreadgroup: MTLSizeMake(mtlCopyState.threadExecutionWidth, 1, 1)];
                            } else {
                                [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(copyThreads, mtlCopyState.threadExecutionWidth), 1, 1)
                                                  threadsPerThreadgroup: MTLSizeMake(mtlCopyState.threadExecutionWidth, 1, 1)];
                            }
                            needsConvertFence = true;
                            if (trackConvert) {
                                convStats.vertexCopies++;
                                convStats.vertexCopyBytes += copyLen;
                                convStats.vertexCopyMaxBytes = std::max(convStats.vertexCopyMaxBytes, (uint64_t)copyLen);
                            }
                            vertexConditions.push_back({entryIdx, thisGeomObjIdx, vertBuff, alignedVertOfs});
                        }
                    }
                }

                if (triData.transformData.deviceAddress) {
                    auto src = mvkDvc->resolveBufferDeviceAddress(triData.transformData.deviceAddress);
                    if (src) {
                        const MVKMTLBufferAllocation* xposeBuff = cmdEncoder->getTempMTLBuffer(sizeof(MTLPackedFloat4x3), true);
                        id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getCoalescedOrNewASConvertEncoder();
                        id<MTLComputePipelineState> mtlXposeState = cmdEncoder->getCommandEncodingPool()->getCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState();
                        mtlComputeState.bindPipeline(mtlConvertEncoder, mtlXposeState);
                        mtlComputeState.bindBuffer(mtlConvertEncoder, src.mtlBuffer,
                                                   src.offset + entry.ranges[g].transformOffset, 0);
                        mtlComputeState.bindBuffer(mtlConvertEncoder, xposeBuff->_mtlBuffer,
                                                   xposeBuff->_offset, 1);
                        [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1)
                                          threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
                        needsConvertFence = true;
                        if (trackConvert) { convStats.transposeDispatches++; }
                        transformConditions.push_back({entryIdx, thisGeomObjIdx, xposeBuff->_mtlBuffer, xposeBuff->_offset});
                    }
                }
                continue;
            }

            if (geom.geometryType != VK_GEOMETRY_TYPE_AABBS_KHR) { continue; }
            const VkAccelerationStructureGeometryAabbsDataKHR& aabbData = geom.geometry.aabbs;
            uint32_t aabbCount = entry.ranges[g].primitiveCount;
            if ( !aabbCount ) { continue; }

            auto src = mvkDvc->resolveBufferDeviceAddress(aabbData.data.deviceAddress);
            if ( !src ) { continue; }

            // The conditioned copy must sit at a stride-24-multiple offset (Metal requires
            // boundingBoxBufferOffset % boundingBoxStride == 0) AND satisfy Metal compute
            // setBuffer:offset: alignment (mtlBufferAlignment). Aligning suballocations to
            // lcm(24, mtlBufferAlignment) satisfies both with zero kernel changes.
            NSUInteger packedLen = (NSUInteger)aabbCount * kMVKMTLBoundingBoxStride;
            const NSUInteger aabbAlign = 3u * std::max<NSUInteger>(8u, cmdEncoder->getMetalFeatures().mtlBufferAlignment);
            const NSUInteger padMax = (aabbAlign > 1) ? (aabbAlign - 1) : 0;
            const NSUInteger maxPrivateLen = cmdEncoder->getMetalFeatures().maxMTLBufferSize;
            const bool unpooled = mvkASTestUnpooledConditionCopy();
            id<MTLBuffer> condBuff = nil;
            NSUInteger condOfs = 0;
            if (!unpooled && padMax < maxPrivateLen && packedLen <= maxPrivateLen - padMax) {
                const MVKMTLBufferAllocation* alloc = cmdEncoder->getTempMTLBuffer(packedLen + padMax, true, false);
                if ( !alloc ) { continue; }
                condBuff = alloc->_mtlBuffer;
                condOfs = mvkAlignByteOffsetGeneral(alloc->_offset, aabbAlign);
                mvkDvc->noteASConditionAllocation(true);
            } else {
                id<MTLBuffer> bigBuff = [cmdEncoder->getMTLDevice() newBufferWithLength: packedLen
                                                                                options: MTLResourceStorageModePrivate];	// retained
                // Allocation failure (memory pressure at >maxMTLBufferSize of AABBs): skip conditioning
                // and keep the app's strided buffer bound — the pre-fix behavior, still a valid
                // build, rather than an undefined nil binding at dispatch.
                if ( !bigBuff ) { continue; }
                mvkDvc->noteASConditionAllocation(false);
                if (cmdEncoder->_mtlCmdBuffer) {
                    cmdEncoder->beginAsyncCompletion();
                    [cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
                        [bigBuff release];
                        mvkDvc->endAsyncCompletion();
                    }];
                    condBuff = bigBuff;
                } else {
                    [bigBuff release];
                    continue;
                }
            }

            id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getCoalescedOrNewASConvertEncoder();
            id<MTLComputePipelineState> mtlConditionState = cmdEncoder->getCommandEncodingPool()->getCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState();
            mtlComputeState.bindPipeline(mtlConvertEncoder, mtlConditionState);
            mtlComputeState.bindBuffer(mtlConvertEncoder, src.mtlBuffer,
                                       src.offset + entry.ranges[g].primitiveOffset, 0);
            mtlComputeState.bindBuffer(mtlConvertEncoder, condBuff, condOfs, 1);
            struct { uint32_t srcStride, aabbCount; } conditionParams = {
                mvkASTestNoAabbCompact() ? kMVKMTLBoundingBoxStride : (uint32_t)aabbData.stride,
                aabbCount };
            cmdEncoder->setComputeBytes(mtlConvertEncoder, &conditionParams, sizeof(conditionParams), 2);

            if (cmdEncoder->getMetalFeatures().nonUniformThreadgroups) {
                [mtlConvertEncoder dispatchThreads: MTLSizeMake(aabbCount, 1, 1)
                             threadsPerThreadgroup: MTLSizeMake(mtlConditionState.threadExecutionWidth, 1, 1)];
            } else {
                [mtlConvertEncoder dispatchThreadgroups: MTLSizeMake(mvkCeilingDivide<NSUInteger>(aabbCount, mtlConditionState.threadExecutionWidth), 1, 1)
                                  threadsPerThreadgroup: MTLSizeMake(mtlConditionState.threadExecutionWidth, 1, 1)];
            }
            needsConvertFence = true;
            if (trackConvert) { convStats.aabbDispatches++; convStats.aabbs += aabbCount; }
            aabbConditions.push_back({entryIdx, thisGeomObjIdx, condBuff, condOfs});
        }
    }

    // One summary line per vkCmdBuildAccelerationStructures encode: which
    // sub-paths of the conversion encoder fired, and how much work each got.
    // (The per-copy detail line this instrumentation once carried is gone —
    // it wrote 370K lines in one gameplay session and the copy is parallel now.)
    if (trackConvert && (convStats.instanceDispatches || convStats.aabbDispatches ||
                         convStats.transposeDispatches || convStats.vertexCopies)) {
        MVKLogInfo("[r7-asconv] build encode: %u builds | instance-conv %u disp / %llu inst"
                   " | vtx-copy %u disp / %llu B (max %llu B)"
                   " | aabb-cond %u disp / %llu aabb | transpose %u disp",
                   (uint32_t)_buildInfos.size(),
                   convStats.instanceDispatches, (unsigned long long)convStats.instances,
                   convStats.vertexCopies, (unsigned long long)convStats.vertexCopyBytes,
                   (unsigned long long)convStats.vertexCopyMaxBytes,
                   convStats.aabbDispatches, (unsigned long long)convStats.aabbs,
                   convStats.transposeDispatches);
    }

    // The conversion writes are consumed by the acceleration structure encoder through a
    // descriptor rather than a bound resource, so bridge the encoder transition with an
    // explicit fence, reused for the lifetime of this command encoding.
    if (needsConvertFence) {
        id<MTLComputeCommandEncoder> mtlConvertEncoder = cmdEncoder->getCoalescedOrNewASConvertEncoder();
        if (id<MTLFence> f = cmdEncoder->getAccelConvertMTLFence()) {
            mvkASObsFence("convert", f);
            [mtlConvertEncoder updateFence: cmdEncoder->getAccelConvertMTLFence()];
        }
        mtlComputeState._exists.descriptorSetData.reset();
    }

    // Upload all top-level instance counts in a single temp allocation.
    const MVKMTLBufferAllocation* countsBuff = instanceCounts.empty()
        ? nullptr
        : cmdEncoder->copyToTempMTLBufferAllocation(instanceCounts.data(), instanceCounts.size() * sizeof(uint32_t));

    // Phase 2: Encode all builds and refits in a single acceleration structure encoder.
    id<MTLAccelerationStructureCommandEncoder> accStructEncoder = cmdEncoder->getMTLAccelerationStructureEncoder(kMVKCommandUseBuildAccelerationStructure);
    if (needsConvertFence) {
        if (id<MTLFence> f = cmdEncoder->getAccelConvertMTLFence()) {
            mvkASObsFence("convert", f);
            [accStructEncoder waitForFence: cmdEncoder->getAccelConvertMTLFence()];
        }
        if ( !mvkASTestReuseConvertFence() ) { cmdEncoder->resetAccelConvertMTLFence(); }
    }

    for (size_t entryIdx = 0; entryIdx < _buildInfos.size(); entryIdx++) {
        MVKAccelerationStructureBuildInfo& entry = _buildInfos[entryIdx];
        const auto& buildInfo = entry.info;

        auto* mvkDstAccStruct = (MVKAccelerationStructure*)buildInfo.dstAccelerationStructure;
        id<MTLAccelerationStructure> dstAccStruct = mvkDstAccStruct->getMTLAccelerationStructure();

        auto scratch = mvkDvc->resolveBufferDeviceAddress(buildInfo.scratchData.deviceAddress);
        if ( !scratch ) { continue; }

        // Reuses the descriptor object graph cached on the destination structure
        // when the shape is unchanged, as with per-frame refits and rebuilds.
        uint64_t shapeKey = 0;
        MTLAccelerationStructureDescriptor* descriptor = mvkDstAccStruct->acquireMTLDescriptor(mvkDvc, buildInfo, entry.ranges.data(), shapeKey);	// temp retained
        if ( !descriptor ) { continue; }

        // Point every conditioned AABB geometry at its packed, inflated copy. Offset aligned to
        // lcm(24, mtlBufferAlignment) satisfies Metal's offset-multiple-of-stride requirement.
        for (const AABBCondition& cond : aabbConditions) {
            if (cond.entryIdx != entryIdx) { continue; }
            NSArray* geoms = ((MTLPrimitiveAccelerationStructureDescriptor*)descriptor).geometryDescriptors;
            if (cond.geomObjIdx >= geoms.count) { continue; }
            auto* aabbs = (MTLAccelerationStructureBoundingBoxGeometryDescriptor*)geoms[cond.geomObjIdx];
            aabbs.boundingBoxBuffer = cond.mtlBuffer;
            aabbs.boundingBoxBufferOffset = cond.offset;
            aabbs.boundingBoxStride = kMVKMTLBoundingBoxStride;
        }

        // Point every triangle geometry with a transform at its transposed copy.
        for (const TransformCondition& cond : transformConditions) {
            if (cond.entryIdx != entryIdx) { continue; }
            NSArray* geoms = ((MTLPrimitiveAccelerationStructureDescriptor*)descriptor).geometryDescriptors;
            if (cond.geomObjIdx >= geoms.count) { continue; }
            auto* tri = (MTLAccelerationStructureTriangleGeometryDescriptor*)geoms[cond.geomObjIdx];
            tri.transformationMatrixBuffer = cond.mtlBuffer;
            tri.transformationMatrixBufferOffset = cond.offset;
        }

        // Point every stride-misaligned triangle geometry at its aligned copy.
        for (const TransformCondition& cond : vertexConditions) {
            if (cond.entryIdx != entryIdx) { continue; }
            NSArray* geoms = ((MTLPrimitiveAccelerationStructureDescriptor*)descriptor).geometryDescriptors;
            if (cond.geomObjIdx >= geoms.count) { continue; }
            auto* tri = (MTLAccelerationStructureTriangleGeometryDescriptor*)geoms[cond.geomObjIdx];
            tri.vertexBuffer = cond.mtlBuffer;
            tri.vertexBufferOffset = cond.offset;
        }

        if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
            auto* tlasDesc = (MTLIndirectInstanceAccelerationStructureDescriptor*)descriptor;
            if (const MVKMTLBufferAllocation* tmpBuff = instanceBuffs[entryIdx]) {
                tlasDesc.instanceDescriptorBuffer = tmpBuff->_mtlBuffer;
                tlasDesc.instanceDescriptorBufferOffset = tmpBuff->_offset;
            } else {
                tlasDesc.instanceDescriptorBuffer = mvkDvc->getDummyBlitMTLBuffer();
                tlasDesc.instanceDescriptorBufferOffset = 0;
            }
            tlasDesc.instanceCountBuffer = countsBuff->_mtlBuffer;
            tlasDesc.instanceCountBufferOffset = countsBuff->_offset + (countSlots[entryIdx] * sizeof(uint32_t));
        }

        switch (buildInfo.mode) {
            case VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR:
                [accStructEncoder buildAccelerationStructure: dstAccStruct
                                                  descriptor: descriptor
                                               scratchBuffer: scratch.mtlBuffer
                                         scratchBufferOffset: scratch.offset];
                break;

            case VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR: {
                auto* mvkSrcAccStruct = (MVKAccelerationStructure*)buildInfo.srcAccelerationStructure;
                [accStructEncoder refitAccelerationStructure: (mvkASTestRefitSrcIsDst()
                                                               ? dstAccStruct
                                                               : mvkSrcAccStruct->getMTLAccelerationStructure())
                                                  descriptor: descriptor
                                                 destination: dstAccStruct
                                               scratchBuffer: scratch.mtlBuffer
                                         scratchBufferOffset: scratch.offset];
                break;
            }

            default:
                mvkDvc->reportError(VK_ERROR_UNKNOWN, "vkCmdBuildAccelerationStructuresKHR(): Invalid build mode %d.", buildInfo.mode);
                break;
        }

        mvkDstAccStruct->recycleMTLDescriptor(descriptor, shapeKey);	// temp released, into the cache when possible
    }
}


#pragma mark -
#pragma mark MVKCmdCopyAccelerationStructure

VkResult MVKCmdCopyAccelerationStructure::setContent(MVKCommandBuffer* cmdBuff,
                                                     VkAccelerationStructureKHR srcAccelerationStructure,
                                                     VkAccelerationStructureKHR dstAccelerationStructure,
                                                     VkCopyAccelerationStructureModeKHR copyMode) {

    auto* mvkSrcAccStruct = (MVKAccelerationStructure*)srcAccelerationStructure;
    auto* mvkDstAccStruct = (MVKAccelerationStructure*)dstAccelerationStructure;

    _srcAccelerationStructure = mvkSrcAccStruct->getMTLAccelerationStructure();
    _dstAccelerationStructure = mvkDstAccStruct->getMTLAccelerationStructure();
    _srcAS = mvkSrcAccStruct;
    _dstAS = mvkDstAccStruct;
    _copyMode = copyMode;

    switch (copyMode) {
        case VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR:
        case VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR:
            return VK_SUCCESS;
        default:
            return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdCopyAccelerationStructureKHR(): Unsupported copy mode %d.", copyMode);
    }
}

void MVKCmdCopyAccelerationStructure::encode(MVKCommandEncoder* cmdEncoder) {
    id<MTLAccelerationStructureCommandEncoder> accStructEncoder = cmdEncoder->getMTLAccelerationStructureEncoder(kMVKCommandUseCopyAccelerationStructure);

    if (_copyMode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR) {
        [accStructEncoder copyAndCompactAccelerationStructure: _srcAccelerationStructure
                                      toAccelerationStructure: _dstAccelerationStructure];
    } else {
        [accStructEncoder copyAccelerationStructure: _srcAccelerationStructure
                            toAccelerationStructure: _dstAccelerationStructure];
    }

    // The inline header: one one-threadgroup kernel copies the
    // count, the version and the N-word SBT-offset table — [8, 16 + 4N) — from the source range
    // into the destination range, N read from the SOURCE header in command order. The
    // destination keeps its OWN resource-ID word at [0, 8), written at its creation. A kernel
    // rather than a blit because N is known only to the GPU in command order; a host-tracked N
    // would race two command buffers recorded out of execution order. Both ranges are bound
    // (tracked) through the accessor pair, so Metal orders this against the builds that wrote
    // the source table and against every later reader of the destination.
    if (mvkASTestCopyNoHeader()) { return; }
    _srcAS->ensureHeaderWritten();
    _dstAS->ensureHeaderWritten();
    // DEFERRED, not dispatched here. The kernel needs a COMPUTE encoder while the copy above
    // needs an ACCELERATION-STRUCTURE one, and Metal keeps at most one encoder open, so
    // dispatching inline closed the AS encoder that the very next copy had to reopen: N
    // consecutive copies cost 2N encoders (A,C,A,C,...) under heavy streaming BLAS/TLAS copy bursts
    // path-tracing frame -- 21 compaction copies, **42 encoders**, all 42 carrying an identical
    // wait mask and update slot, i.e. already independent by the driver's own barrier tracking.
    // Batched they are one AS encoder and one compute encoder. Ordering against the builds that
    // wrote the source table and against every later reader is unchanged: both ranges stay bound
    // through the accessor pair, and the encoder flushes the batch before any other consumer.
    cmdEncoder->deferASHeaderCopy(_srcAS->rangeMTLBuffer(), _srcAS->rangeMTLBufferOffset(),
                                 _dstAS->rangeMTLBuffer(), _dstAS->rangeMTLBufferOffset(),
                                 mvkASInstanceCapacity(_dstAS));
}


#pragma mark -
#pragma mark Deferred acceleration-structure inline-header copies
//
// Defined here rather than in MVKCommandBuffer.mm so the RT header layout stays with the rest of
// the RT code; the encoder holds only resolved buffers, never an MVKAccelerationStructure.

// ⚠ The batch is CAPPED. deferASHeaderCopy() scans the pending list on every call, so an
// unbounded batch is O(N^2) in CPU encode time for an app that records a very long run of copies
// — a CPU regression in exchange for a GPU saving, which is not a trade this change is entitled
// to make. 64 keeps the scan under ~2k pointer compares per batch while still collapsing the
// 21-deep run the path-tracing frame actually records.
static const size_t kMVKMaxPendingASHeaderCopies = 64;

/**
 * MVK_AS_TEST_COPY_NO_BATCH=1 flushes after every defer, reproducing the pre-batching shape
 * exactly: one AS encoder and one compute encoder per copy, A,C,A,C,...
 *
 * It is the A/B ARM as well as the fault-injection check. Measuring the batch against an ARCHIVED dylib would
 * confound the change with everything else that moved between builds and with build-to-build
 * codegen noise; one binary under two env settings does not. Toggle it to A/B header copy batching
 * to prove the batch is observable, and the encoder-journal A/B uses it to count the encoders
 * each shape emits.
 */
static bool mvkASTestCopyNoBatch() {
#if MVK_ENABLE_TEST_KNOBS
    static const bool on = [] { return mvkTestKnobOn(getenv("MVK_AS_TEST_COPY_NO_BATCH")); }();
    return on;
#else
    return false;
#endif
}


void MVKCommandEncoder::deferASHeaderCopy(id<MTLBuffer> srcRangeBuff, NSUInteger srcRangeOfst,
                                          id<MTLBuffer> dstRangeBuff, NSUInteger dstRangeOfst,
                                          uint32_t dstInstanceCapacity) {
    if ( !_pPendingASHeaderCopies ) { _pPendingASHeaderCopies = new MVKSmallVector<PendingASHeaderCopy, 8>(); }
    _pPendingASHeaderCopies->push_back({ srcRangeBuff, srcRangeOfst, dstRangeBuff, dstRangeOfst, dstInstanceCapacity });

    // O(1), every time. A per-defer dependency SCAN would be O(N^2) across a batch and would buy
    // nothing: serial dispatch inside the flushed encoder already orders a chained compaction and
    // a repeated destination (see MVKCommandEncoder::asHeaderBatchingIsSound). The cap bounds the
    // list rather than the comparisons; MVK_AS_TEST_COPY_NO_BATCH is the A/B arm.
    //
    // ⚠ NEVER held across vkCmd* calls when encoding IMMEDIATELY (prefilled Metal command buffers).
    // The list keeps raw, unretained MTLBuffers. Under deferred encoding that is safe: the whole
    // command buffer encodes inside vkQueueSubmit, where everything it references must be alive.
    // Under immediate prefill the flush could land at a LATER vkCmd*, at vkEndCommandBuffer, or at
    // vkResetCommandBuffer (reset() -> flushImmediateCmdEncoder() -> endEncoding()) -- and "record
    // the copy, destroy the structure, reset the command buffer without ever submitting it" is
    // LEGAL Vulkan, which would bind a released buffer. Found by the end-of-session review, not by
    // a gate: a lifetime window is guard-malloc territory. Flushing at once gives that mode
    // exactly the pre-batch shape.
    if (mvkASTestCopyNoBatch() || _cmdBuffer->_immediateCmdEncoder || !asHeaderBatchingIsSound() ||
        _pPendingASHeaderCopies->size() >= kMVKMaxPendingASHeaderCopies) { flushPendingASHeaderCopies(); }
}

void MVKCommandEncoder::flushPendingASHeaderCopies() {
    // Early-out FIRST and as cheaply as possible: endCurrentMetalEncoding() calls this on every
    // encoder transition in the whole driver, and the overwhelming majority of command buffers
    // never touch an acceleration structure at all. One null check is the whole cost there.
    if ( !_pPendingASHeaderCopies || _pPendingASHeaderCopies->empty() || _flushingASHeaderCopies ) { return; }
    _flushingASHeaderCopies = true;

    auto& mtlComputeState = getState().mtlCompute();
    id<MTLComputeCommandEncoder> mtlCopyEncoder = getMTLComputeEncoder(kMVKCommandUseCopyAccelerationStructure);
    id<MTLComputePipelineState> mtlCopyState = getCommandEncodingPool()->getCmdCopyAccelerationStructureHeaderMTLComputePipelineState();
    // Bound ONCE for the batch rather than once per copy — the pipeline is the same for every
    // header kernel, and the tracked bind would elide the repeats anyway.
    mtlComputeState.bindPipeline(mtlCopyEncoder, mtlCopyState);
    NSUInteger tgWidth = std::min<NSUInteger>(mtlCopyState.maxTotalThreadsPerThreadgroup, 256);
    for (auto& pc : *_pPendingASHeaderCopies) {
        mtlComputeState.bindBuffer(mtlCopyEncoder, pc.srcRangeBuff, pc.srcRangeOfst, 0);
        mtlComputeState.bindBuffer(mtlCopyEncoder, pc.dstRangeBuff, pc.dstRangeOfst, 1);
        struct { uint32_t dstInstanceCapacity; } copyParams = { pc.dstInstanceCapacity };
        setComputeBytes(mtlCopyEncoder, &copyParams, sizeof(copyParams), 2);
        [mtlCopyEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
    }
    // Slots 0-2 of the compute encoder now hold conversion temps; a subsequent app dispatch that
    // shares this encoder must rebind its argument buffers (the MVKCmdBuildAccelerationStructure
    // invariant). Once for the batch — the slots hold the LAST copy's temps either way.
    mtlComputeState._exists.descriptorSetData.reset();

    _pPendingASHeaderCopies->clear();
    _flushingASHeaderCopies = false;
}


#pragma mark -
#pragma mark MVKCmdCopyAccelerationStructureToMemory

// Staging for both directions: a PLACEMENT heap holding one
// acceleration structure at offset 0, plus an MTLBuffer aliased over the same range so the
// structure's byte image is readable and writable. Allocation for ordinary structures does NOT
// move onto heaps — that would cost 36.6x footprint on a small BLAS and the RT capture path —
// because copyAccelerationStructure: crosses the device-allocated / heap-placed boundary in BOTH
// directions, so a placed structure is serialize/deserialize staging only, paid for by the app
// that called the entry point.
//
// Every object here outlives the COMMAND BUFFER, not the encode: they are created at encode time
// and read by the GPU later. Released from the command buffer's completion handler, the pattern
// the oversized vertex-copy buffer above already uses.
typedef struct {
    id<MTLHeap> heap;
    id<MTLAccelerationStructure> structure;
    id<MTLBuffer> alias;
    NSUInteger payloadBytes;
} MVKASSerialStaging;

static bool mvkASMakeSerialStaging(MVKCommandEncoder* cmdEncoder,
                                   MVKAccelerationStructure* as,
                                   const char* cmdName,
                                   MVKASSerialStaging& out) {
    out = {};
    if ( !cmdEncoder->_mtlCmdBuffer ) { return false; }
    id<MTLDevice> mtlDev = cmdEncoder->getMTLDevice();
    VkDeviceSize creationSize = as->getSize();
    MTLSizeAndAlign sa = [mtlDev heapAccelerationStructureSizeAndAlignWithSize: creationSize];

    // The kernels copy at uint granularity. A heap footprint that is not a multiple
    // of 4 would leave a tail no uint store can reach, so it is refused rather than truncated —
    // a silent short copy is the failure mode this whole path exists to avoid. Never observed on
    // this hardware (a 448 B structure reports a 448 B footprint).
    if ((sa.size & 3) != 0) {
        cmdEncoder->getDevice()->reportError(VK_ERROR_FEATURE_NOT_PRESENT,
            "%s(): Metal reports a %llu-byte heap footprint for a %llu-byte acceleration structure, which is not a multiple of 4.",
            cmdName, (unsigned long long)sa.size, (unsigned long long)creationSize);
        return false;
    }

    MTLHeapDescriptor* hDesc = [MTLHeapDescriptor new];                                 // temp retain
    hDesc.type = MTLHeapTypePlacement;
    hDesc.storageMode = MTLStorageModePrivate;
    hDesc.size = sa.size;
    id<MTLHeap> heap = [mtlDev newHeapWithDescriptor: hDesc];                           // retained
    [hDesc release];                                                                    // temp release
    if ( !heap ) {
        cmdEncoder->getDevice()->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
            "%s(): Could not create a %llu-byte placement heap for serialization staging.",
            cmdName, (unsigned long long)sa.size);
        return false;
    }

    id<MTLAccelerationStructure> staged = [heap newAccelerationStructureWithSize: creationSize
                                                                         offset: 0];   // retained
    if ( !staged ) {
        [heap release];
        cmdEncoder->getDevice()->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
            "%s(): Could not place a %llu-byte acceleration structure on the staging heap.",
            cmdName, (unsigned long long)creationSize);
        return false;
    }

    id<MTLBuffer> alias = [heap newBufferWithLength: sa.size
                                            options: MTLResourceStorageModePrivate
                                             offset: 0];                                // retained
    if ( !alias ) {
        [staged release];
        [heap release];
        cmdEncoder->getDevice()->reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY,
            "%s(): Could not alias a buffer over the %llu-byte staging heap range.",
            cmdName, (unsigned long long)sa.size);
        return false;
    }

    MVKDevice* mvkDev = cmdEncoder->getDevice();
    cmdEncoder->beginAsyncCompletion();
    [cmdEncoder->_mtlCmdBuffer addCompletedHandler: ^(id<MTLCommandBuffer> mcb) {
        [alias release];
        [staged release];
        [heap release];
        mvkDev->endAsyncCompletion();
    }];

    out.heap = heap;
    out.structure = staged;
    out.alias = alias;
    out.payloadBytes = sa.size;
    return true;
}

// The parameter block both serialization kernels read. Mirrors MVKAccelStructSerialParams in
// MVKCommandResourceFactory.mm; the `asheadersrc` source arm pins the pair.
typedef struct {
    uint32_t uuidWords[8];
    uint64_t payloadBytes;
    uint64_t serializedBase;
    uint64_t deserializedSize;
    uint32_t flags;
    uint32_t pad;
} MVKASSerialParams;

// Fills the two UUIDs the spec puts at the head of a serialized image, from their ONE source
// each — the same values vkGetPhysicalDeviceProperties2 reports, so what we write is what
// vkGetDeviceAccelerationStructureCompatibilityKHR compares (MVKDevice.mm).
static void mvkASFillSerialUUIDs(MVKDevice* mvkDvc, MVKASSerialParams& params) {
    uint8_t uuids[2 * VK_UUID_SIZE];
    mvkDvc->getSerializedAccelerationStructureUUIDs(uuids);
    memcpy(params.uuidWords, uuids, sizeof(params.uuidWords));
}

// The host-known part of the serialized size: 56 (Vulkan's header) + the payload + 16 (the
// fork's own header). The kernels add 20 * N for the handle array and the per-instance table.
static uint64_t mvkASSerializedBase(NSUInteger payloadBytes) {
    return 56ull + (uint64_t)payloadBytes + (uint64_t)kMVKASHeaderSize;
}

// Dispatch shape for the two grid-strided copy kernels: enough threads to be worth the launch,
// never more than the work. The kernels bounds-check every loop, so any grid is safe.
static void mvkASDispatchSerialCopy(id<MTLComputeCommandEncoder> mtlEnc,
                                    id<MTLComputePipelineState> mtlState,
                                    NSUInteger payloadBytes) {
    NSUInteger tgWidth = std::min<NSUInteger>(mtlState.maxTotalThreadsPerThreadgroup, 256);
    NSUInteger words = payloadBytes / sizeof(uint32_t);
    NSUInteger tgCount = std::min<NSUInteger>((words + tgWidth - 1) / tgWidth, 1024);
    if (tgCount < 1) { tgCount = 1; }
    [mtlEnc dispatchThreadgroups: MTLSizeMake(tgCount, 1, 1)
           threadsPerThreadgroup: MTLSizeMake(tgWidth, 1, 1)];
}

VkResult MVKCmdCopyAccelerationStructureToMemory::setContent(MVKCommandBuffer* cmdBuff,
                                                             VkAccelerationStructureKHR srcAccelerationStructure,
                                                             uint64_t dstAddress,
                                                             VkCopyAccelerationStructureModeKHR copyMode) {
    _srcAS = (MVKAccelerationStructure*)srcAccelerationStructure;
    _dstAddress = dstAddress;

    // VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR is the only mode this entry point takes
    // (VU 03412); anything else is invalid usage and is refused rather than interpreted.
    if (copyMode != VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdCopyAccelerationStructureToMemoryKHR(): Unsupported copy mode %d.", copyMode);
    }
    return VK_SUCCESS;
}

void MVKCmdCopyAccelerationStructureToMemory::encode(MVKCommandEncoder* cmdEncoder) {
    MVKDevice* mvkDvc = cmdEncoder->getDevice();
    auto dstRegion = mvkDvc->resolveBufferDeviceAddress(_dstAddress);
    if ( !dstRegion || !_srcAS ) { return; }

    MVKASSerialStaging staging;
    if ( !mvkASMakeSerialStaging(cmdEncoder, _srcAS, "vkCmdCopyAccelerationStructureToMemoryKHR", staging) ) { return; }

    // Metal's copy into the placed staging structure, then the fence that is the whole ordering
    // between it and the kernel that reads the same bytes through the alias: two resources over
    // one heap range are unrelated to automatic hazard tracking, and a placement heap is
    // untracked besides.
    id<MTLAccelerationStructureCommandEncoder> accStructEncoder =
        cmdEncoder->getMTLAccelerationStructureEncoder(kMVKCommandUseCopyAccelerationStructure);
    [accStructEncoder copyAccelerationStructure: _srcAS->getMTLAccelerationStructure()
                        toAccelerationStructure: staging.structure];
    if (id<MTLFence> f = cmdEncoder->getAccelSerializeMTLFence()) {
        mvkASObsFence("serialize", f);
        [accStructEncoder updateFence: f];
    }

    _srcAS->ensureHeaderWritten();

    MVKASSerialParams params = {};
    mvkASFillSerialUUIDs(mvkDvc, params);
    params.payloadBytes = staging.payloadBytes;
    params.serializedBase = mvkASSerializedBase(staging.payloadBytes);
    params.deserializedSize = _srcAS->getSize();
    params.flags = mvkASSerialFlags();

    auto& mtlComputeState = cmdEncoder->getState().mtlCompute();
    id<MTLComputeCommandEncoder> mtlEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyAccelerationStructure);
    if (id<MTLFence> f = cmdEncoder->getAccelSerializeMTLFence()) {
        mvkASObsFence("serialize", f);
        [mtlEnc waitForFence: f];
    }
    if ( !mvkASTestReuseConvertFence() ) { cmdEncoder->resetAccelSerializeMTLFence(); }
    [mtlEnc useResource: staging.alias usage: MTLResourceUsageRead];
    id<MTLComputePipelineState> mtlState = cmdEncoder->getCommandEncodingPool()->getCmdSerializeAccelerationStructureMTLComputePipelineState();
    mtlComputeState.bindPipeline(mtlEnc, mtlState);
    mtlComputeState.bindBuffer(mtlEnc, staging.alias, 0, 0);
    mtlComputeState.bindBuffer(mtlEnc, dstRegion.mtlBuffer, dstRegion.offset, 1);
    mtlComputeState.bindBuffer(mtlEnc, _srcAS->rangeMTLBuffer(), _srcAS->rangeMTLBufferOffset(), 2);
    cmdEncoder->setComputeBytes(mtlEnc, &params, sizeof(params), 3);
    mvkASDispatchSerialCopy(mtlEnc, mtlState, staging.payloadBytes);
    // Slots 0-3 now hold serialization temps; a later app dispatch sharing this encoder must
    // rebind its argument buffers (the MVKCmdBuildAccelerationStructure invariant).
    mtlComputeState._exists.descriptorSetData.reset();
}


#pragma mark -
#pragma mark MVKCmdCopyMemoryToAccelerationStructure

VkResult MVKCmdCopyMemoryToAccelerationStructure::setContent(MVKCommandBuffer* cmdBuff,
                                                             uint64_t srcAddress,
                                                             VkAccelerationStructureKHR dstAccelerationStructure,
                                                             VkCopyAccelerationStructureModeKHR copyMode) {
    _srcAddress = srcAddress;
    _dstAS = (MVKAccelerationStructure*)dstAccelerationStructure;

    if (copyMode != VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR) {
        return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdCopyMemoryToAccelerationStructureKHR(): Unsupported copy mode %d.", copyMode);
    }
    return VK_SUCCESS;
}

void MVKCmdCopyMemoryToAccelerationStructure::encode(MVKCommandEncoder* cmdEncoder) {
    MVKDevice* mvkDvc = cmdEncoder->getDevice();
    auto srcRegion = mvkDvc->resolveBufferDeviceAddress(_srcAddress);
    if ( !srcRegion || !_dstAS ) { return; }

    MVKASSerialStaging staging;
    if ( !mvkASMakeSerialStaging(cmdEncoder, _dstAS, "vkCmdCopyMemoryToAccelerationStructureKHR", staging) ) { return; }

    // The destination keeps its OWN resource-ID word; this is also what makes [0, 8) correct for
    // a structure that has never been built.
    _dstAS->ensureHeaderWritten();

    MVKASSerialParams params = {};
    mvkASFillSerialUUIDs(mvkDvc, params);
    params.payloadBytes = staging.payloadBytes;
    params.serializedBase = mvkASSerializedBase(staging.payloadBytes);
    params.deserializedSize = _dstAS->getSize();
    params.flags = mvkASSerialFlags();

    auto& mtlComputeState = cmdEncoder->getState().mtlCompute();
    id<MTLComputeCommandEncoder> mtlEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseCopyAccelerationStructure);
    [mtlEnc useResource: staging.alias usage: MTLResourceUsageWrite];
    id<MTLComputePipelineState> mtlState = cmdEncoder->getCommandEncodingPool()->getCmdDeserializeAccelerationStructureMTLComputePipelineState();
    mtlComputeState.bindPipeline(mtlEnc, mtlState);
    mtlComputeState.bindBuffer(mtlEnc, srcRegion.mtlBuffer, srcRegion.offset, 0);
    mtlComputeState.bindBuffer(mtlEnc, staging.alias, 0, 1);
    mtlComputeState.bindBuffer(mtlEnc, _dstAS->rangeMTLBuffer(), _dstAS->rangeMTLBufferOffset(), 2);
    cmdEncoder->setComputeBytes(mtlEnc, &params, sizeof(params), 3);
    mvkASDispatchSerialCopy(mtlEnc, mtlState, staging.payloadBytes);
    if (id<MTLFence> f = cmdEncoder->getAccelSerializeMTLFence()) {
        mvkASObsFence("serialize", f);
        [mtlEnc updateFence: f];
    }
    mtlComputeState._exists.descriptorSetData.reset();

    // ...then Metal copies the restored image out of the placed structure into the destination.
    // Note: the destination handle is created by the application before this command, which the
    // restore arms did not cover — every one of them created the handle after the bytes landed.
    // It is safe here for a different reason: nothing is blitted UNDER a live structure. The
    // bytes land in the staging structure, and the destination receives them through
    // copyAccelerationStructure:, which is the same call a clone uses.
    id<MTLAccelerationStructureCommandEncoder> accStructEncoder =
        cmdEncoder->getMTLAccelerationStructureEncoder(kMVKCommandUseCopyAccelerationStructure);
    if (id<MTLFence> f = cmdEncoder->getAccelSerializeMTLFence()) {
        mvkASObsFence("serialize", f);
        [accStructEncoder waitForFence: f];
    }
    if ( !mvkASTestReuseConvertFence() ) { cmdEncoder->resetAccelSerializeMTLFence(); }
    [accStructEncoder copyAccelerationStructure: staging.structure
                        toAccelerationStructure: _dstAS->getMTLAccelerationStructure()];
}


#pragma mark -
#pragma mark MVKCmdWriteAccelerationStructuresProperties

VkResult MVKCmdWriteAccelerationStructuresProperties::setContent(MVKCommandBuffer* cmdBuff,
                                                                 uint32_t accelerationStructureCount,
                                                                 const VkAccelerationStructureKHR* pAccelerationStructures,
                                                                 VkQueryType queryType,
                                                                 VkQueryPool queryPool,
                                                                 uint32_t firstQuery) {
    _accelerationStructures.assign(pAccelerationStructures, pAccelerationStructures + accelerationStructureCount);
    _queryType = queryType;
    _queryPool = queryPool;
    _firstQuery = firstQuery;

    switch (queryType) {
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
        // SERIALIZATION_SIZE joined these on . It is pure arithmetic in the instance count
        // — 56 + 8N (Vulkan's header) + the payload + 16 + 12N (inline header range)
        // — but N is GPU-known in command order, so unlike SIZE_KHR it cannot be staged from the
        // host and is written by a one-thread kernel instead.
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
            return VK_SUCCESS;
        default:
            // SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR belongs to VK_KHR_ray_tracing_maintenance1,
            // which this driver does not advertise.
            return cmdBuff->reportError(VK_ERROR_FEATURE_NOT_PRESENT, "vkCmdWriteAccelerationStructuresPropertiesKHR(): Unsupported query type %d.", queryType);
    }
}

void MVKCmdWriteAccelerationStructuresProperties::encode(MVKCommandEncoder* cmdEncoder) {
    auto* qPool = (MVKAccelerationStructureQueryPool*)_queryPool;
    id<MTLBuffer> resultBuff = qPool->getResultsMTLBuffer();
    uint32_t asCount = (uint32_t)_accelerationStructures.size();
    if (MVKDevice* mvkDvc = cmdEncoder->getDevice()) {
        const bool conservativePendingWait = cmdEncoder->_pEncodingContext &&
                                             cmdEncoder->_pEncodingContext->submissionHasPendingWait &&
                                             mvkDvc->hasSparseAliasedResources();
        if (mvkDvc->hasActiveSparsePhysicalAliases() || conservativePendingWait) {
            for (uint32_t asIdx = 0; asIdx < asCount; asIdx++) {
                auto* mvkAccStruct = (MVKAccelerationStructure*)_accelerationStructures[asIdx];
                MVKBuffer* asBuf = mvkAccStruct ? mvkAccStruct->getBuffer() : nullptr;
                if (asBuf && (conservativePendingWait ? asBuf->isSparseAliased() : asBuf->isActivelySparseAliased())) {
                    cmdEncoder->noteSparseAliasResourceTouched();
                    break;
                }
            }
        }
    }

    if (_queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) {
        id<MTLAccelerationStructureCommandEncoder> accStructEncoder = cmdEncoder->getMTLAccelerationStructureEncoder(kMVKCommandUseWriteAccelerationStructuresProperties);
        for (uint32_t asIdx = 0; asIdx < asCount; asIdx++) {
            auto* mvkAccStruct = (MVKAccelerationStructure*)_accelerationStructures[asIdx];
            [accStructEncoder writeCompactedAccelerationStructureSize: mvkAccStruct->getMTLAccelerationStructure()
                                                             toBuffer: resultBuff
                                                               offset: MVKAccelerationStructureQueryPool::getResultOffset(_firstQuery + asIdx)
                                                         sizeDataType: MTLDataTypeULong];
        }
        // The inline-header floor: after Metal's GPU write, one
        // thread per structure floors the result at 16 + 4N — N from the structure's own header
        // — so a structure created at the compacted size holds its header and table. The results
        // buffer is bound (tracked) on both encoders, so Metal orders the AS encoder's write
        // before this read-modify-write. MEASURED dead on this hardware (every compacted size
        // is 23-63x the need, tests); kept because it is free, pinned by a
        // source check, asserted by acceleration-structure compaction validation.
        auto& mtlComputeState = cmdEncoder->getState().mtlCompute();
        id<MTLComputeCommandEncoder> mtlFloorEncoder = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseWriteAccelerationStructuresProperties);
        id<MTLComputePipelineState> mtlFloorState = cmdEncoder->getCommandEncodingPool()->getCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState();
        mtlComputeState.bindPipeline(mtlFloorEncoder, mtlFloorState);
        for (uint32_t asIdx = 0; asIdx < asCount; asIdx++) {
            auto* mvkAccStruct = (MVKAccelerationStructure*)_accelerationStructures[asIdx];
            mvkAccStruct->ensureHeaderWritten();
            mtlComputeState.bindBuffer(mtlFloorEncoder, resultBuff, MVKAccelerationStructureQueryPool::getResultOffset(_firstQuery + asIdx), 0);
            mtlComputeState.bindBuffer(mtlFloorEncoder, mvkAccStruct->rangeMTLBuffer(), mvkAccStruct->rangeMTLBufferOffset(), 1);
            [mtlFloorEncoder dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
        }
        mtlComputeState._exists.descriptorSetData.reset();
    } else if (_queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR) {
        // One thread per structure, each reading that structure's OWN count word in command
        // order, so a build recorded earlier in this command buffer is accounted for and a
        // host-tracked N cannot race it ('s reason, applied to the size query).
        auto& mtlComputeState = cmdEncoder->getState().mtlCompute();
        id<MTLComputeCommandEncoder> mtlEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseWriteAccelerationStructuresProperties);
        id<MTLComputePipelineState> mtlState = cmdEncoder->getCommandEncodingPool()->getCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState();
        mtlComputeState.bindPipeline(mtlEnc, mtlState);
        for (uint32_t asIdx = 0; asIdx < asCount; asIdx++) {
            auto* mvkAccStruct = (MVKAccelerationStructure*)_accelerationStructures[asIdx];
            mvkAccStruct->ensureHeaderWritten();
            MTLSizeAndAlign sa = [cmdEncoder->getMTLDevice() heapAccelerationStructureSizeAndAlignWithSize: mvkAccStruct->getSize()];
            uint64_t serializedBase = mvkASSerializedBase(sa.size);
            mtlComputeState.bindBuffer(mtlEnc, resultBuff, MVKAccelerationStructureQueryPool::getResultOffset(_firstQuery + asIdx), 0);
            mtlComputeState.bindBuffer(mtlEnc, mvkAccStruct->rangeMTLBuffer(), mvkAccStruct->rangeMTLBufferOffset(), 1);
            cmdEncoder->setComputeBytes(mtlEnc, &serializedBase, sizeof(serializedBase), 2);
            [mtlEnc dispatchThreadgroups: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
        }
        mtlComputeState._exists.descriptorSetData.reset();
    } else {
        // VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR: the creation size is already known
        // here, but result availability must follow this command's execution, so stage the
        // values through a temp buffer and copy GPU-side into the contiguous query slots.
        MVKSmallVector<uint64_t, 4> sizes;
        sizes.reserve(asCount);
        for (VkAccelerationStructureKHR vkAS : _accelerationStructures) {
            sizes.push_back(((MVKAccelerationStructure*)vkAS)->getSize());
        }
        const MVKMTLBufferAllocation* tmpBuff = cmdEncoder->copyToTempMTLBufferAllocation(sizes.data(), asCount * sizeof(uint64_t));
        id<MTLBlitCommandEncoder> blitEncoder = cmdEncoder->getMTLBlitEncoder(kMVKCommandUseWriteAccelerationStructuresProperties);
        [blitEncoder copyFromBuffer: tmpBuff->_mtlBuffer
                       sourceOffset: tmpBuff->_offset
                           toBuffer: resultBuff
                  destinationOffset: MVKAccelerationStructureQueryPool::getResultOffset(_firstQuery)
                               size: asCount * sizeof(uint64_t)];
    }

    cmdEncoder->markAccelerationStructureQueries(qPool, _firstQuery, asCount);
    for (uint32_t asIdx = 0; asIdx < asCount; asIdx++) {
        qPool->endQuery(_firstQuery + asIdx, cmdEncoder);
    }
}
