/*
 * MVKAccelerationStructure.mm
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

#include "MVKDevice.h"
#include "MVKBuffer.h"
#include "MVKAccelerationStructure.h"
#include "MVKTestKnobs.h"
#include "mvk_datatypes.hpp"

#include <Metal/Metal.h>
#include <atomic>
#include <cstdio>

// The conversion compute kernel writes MTLIndirectAccelerationStructureInstanceDescriptor
// with a hand-matched MSL struct layout; guard against SDK layout drift.
static_assert(sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) == 72,
			  "MTLIndirectAccelerationStructureInstanceDescriptor layout has changed; update the conversion kernel.");


#pragma mark -
#pragma mark MVKAccelerationStructure

// Returns the geometry at the given index, from either the inline or pointer array form.
static inline const VkAccelerationStructureGeometryKHR* mvkGetGeometry(const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
																		uint32_t index) {
	return buildInfo.pGeometries ? &buildInfo.pGeometries[index] : buildInfo.ppGeometries[index];
}

/**
 * MVK_AS_TEST_SHAPEKEY_CONST=1 collapses mvkASShapeKey() to a constant, so EVERY rebuild of an
 * acceleration structure reuses whatever descriptor object graph that structure last cached —
 * the diagnostic for testing sentinel: what a shape-key collision costs.
 *
 * ⚠ WHY A CONSTANT AND NOT `return key | 1;` (THE LITERAL PRE-FIX LINE). previously:
 * the `| 1` collision is UNREACHABLE on Apple Metal. It only merges two shapes that differ in
 * their LAST geometry's type, and AGX applies the FIRST geometry descriptor's class to every
 * geometry in a MTLPrimitiveAccelerationStructureDescriptor — a mixed triangle/bounding-box
 * primitive structure faults inside `-[MTLDevice accelerationStructureSizesWithDescriptor:]`
 * before any of our code runs. Enumerated over every
 * Metal-buildable shape up to 32 geometries, `| 1` produces ZERO collisions, so a knob
 * restoring it would be green on both sides. The constant reproduces the same MECHANISM —
 * a cached graph reused for a build whose classes differ — on shapes Metal will build.
 * The `| 1` ALGEBRA is gated separately, on the real source text, by
 * Static invariants verify this constraint.
 */
static bool mvkASTestShapeKeyConst() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_SHAPEKEY_CONST");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_AS_TEST_ADDR_ALIAS_FIRST=1 makes every acceleration structure report the FIRST structure's
 * device address as its own — the diagnostic for testing ray-tracing validation, which is not "is the address
 * well-formed" but "does the address IDENTIFY this structure".
 *
 * ⚠ Unlike a bitwise XOR (which corrupts the address), XOR corrupts the
 * address, and the vertex-alignment test already fails under a corrupt address (it reads the address into an
 * instance struct and demands the ray hit), so an XOR knob re-breaks what an existing gate catches
 * and buys a call site rather than coverage. Aliasing keeps every address INDIVIDUALLY well-formed
 * — it is the real device address of a real live structure's range — and collapses only the
 * identity, which is the plausible shape of a caching bug and the only shape that reaches the row.
 *
 * Since inline-header layout of the inline AS header the collapse happens at the
 * first getDeviceAddress(), which is where the address is derived, so the address the app is handed
 * and the instance reference the TLAS instance-conversion kernel DEREFERENCES for the Metal
 * resource ID (MVKCommandResourceFactory.mm, `ref ? *(device ulong*)ref : 0`) are the same
 * wrong-but-valid value: two aliased references read the same header word and resolve to the
 * same Metal structure, so `asaddr identity` still reads t = (5, 5). Deterministic, not a race.
 * The mechanism moved from the resource ID to the address and keeps its fault-injection check — re-measured by
 * the `identity` fail_gate on every build.
 */
static uint64_t mvkASTestAddrAliasFirst(uint64_t address, VkAccelerationStructureTypeKHR type) {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_ADDR_ALIAS_FIRST");
		return mvkTestKnobOn(s);
	}();
	if ( !on ) { return address; }
	static std::atomic<uint64_t> firstBottom { 0 };
	static std::atomic<uint64_t> firstTop { 0 };
	std::atomic<uint64_t>& first = (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) ? firstBottom : firstTop;
	uint64_t expected = 0;
	first.compare_exchange_strong(expected, address);
	return first.load();
#else
	(void)type;
	return address;
#endif
}

/*
 * ⚠ THREE KNOBS WERE RETIRED HERE WITH THE MECHANISM THEY ARMED (inline-header layout):
 * MVK_AS_TEST_SBT_NO_DOUBLING, MVK_AS_TEST_FREE_SBT_ON_GROW and MVK_AS_TEST_OBS_RETIRED armed the
 * per-TLAS side table of instance SBT offsets — its doubling growth, its retire-not-free rule
 * and the ASSBT observation record (diagnostic check, the heavy path-tracing workloads Invalid Resource fix). The
 * table now lives INSIDE the acceleration structure's own Vulkan range, at +16 behind the inline
 * header, so there is no driver-owned allocation to grow, retire
 * or free: the range is the app's, under Vulkan's own lifetime rules, and the use-after-free class
 * those knobs guarded cannot recur. Acceleration-structure header validation is the per-build check for
 * the table now; the AS SBT-growth test and its three gates were retired with the knobs.
 */

/**
 * MVK_AS_TEST_HEADER_VERSION_ZERO=1 writes headerVersion 0 instead of kMVKASHeaderVersion into
 * [12, 16) of every acceleration structure's range — the fault-injection check for acceleration-structure header validation, which reads
 * the host-written header words back through the app's own mapping. The version word is the one
 * a future reader must refuse a layout it does not know by, so a build that stops writing
 * it must read red rather than "the bytes happened to be right".
 */
static bool mvkASTestHeaderVersionZero() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_HEADER_VERSION_ZERO");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

/**
 * MVK_AS_TEST_HEADER_AT_CREATE=1 writes the header words at vkCreateAccelerationStructureKHR — the
 * shape the landing first shipped and the one CTS refutes: dEQP-VK.ray_tracing_pipeline.misc.
 * reuse_creation_buffer_{top,bottom} build a structure in a buffer, then CREATE a second structure
 * over the same range without building it and expect the first one to keep working ("the creation
 * operation is supposed to avoid touching the buffer", vktRayTracingMiscTests.cpp). A header
 * written at creation overwrites the live structure's resource ID with the unbuilt one's, and the
 * next trace resolves the wrong structure (previously: both cases Fail, "Unexpected value
 * found in buffer: 0"). So the words are written by the first BUILD / COPY that targets the range
 * , never by creation, and creation-header validation pins that with a poisoned range this knob
 * must overwrite.
 */
static bool mvkASTestHeaderAtCreate() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_AS_TEST_HEADER_AT_CREATE");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

// Returns a key identifying the Metal descriptor *object graph* a build info needs:
// the descriptor classes and their count, nothing about the data bound to them.
// Two build infos with equal keys can share one descriptor object graph, with the
// data-population pass overwriting every mutable property. Never returns 0, so 0
// can mean "no cached shape".
//
// ⚠ THE ZERO SENTINEL IS MAPPED, NOT MASKED (zero-sentinel check, previously). This used to end
// `return key | 1;`, which forces bit 0 on and therefore destroys one bit of the key. The last
// geometry contributes `key = key*31 + geometryType`, and VK_GEOMETRY_TYPE_TRIANGLES_KHR (0)
// and VK_GEOMETRY_TYPE_AABBS_KHR (1) differ by exactly 1 — so two shapes that differ ONLY in
// their last geometry's type collapsed to the same key whenever the pre-mask key was even.
// `0x9E3779B97F4A7C15 ^ VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR` is EVEN and *31
// preserves parity, so that is exactly the shapes where geometryCount plus the sum of the
// preceding geometry types is even: 7 of the 15 last-slot TRI/AABB pairs of length 1-4,
// starting at the two-geometry pair `[TRI,TRI]` / `[TRI,AABB]`
// (0xd9be3983fcdd22ee / ...ef, both masked to ...ef). acquireMTLDescriptor() would then hand a
// cached MTLAccelerationStructureTriangleGeometryDescriptor to an AABB build, and
// updateMTLAccelerationStructureDescriptor() sends it -setBoundingBoxCount:.
// `key ? key : 1` keeps every bit and still never returns the 0 sentinel.
//
// ⚠ NO SUCH COLLISION IS REACHABLE ON APPLE METAL TODAY, and that is measured, not assumed —
// AGX rejects the mixed-class shapes the collision needs (see mvkASTestShapeKeyConst() above,
// and tests). The fix ships because the key is wrong on its own
// terms and costs nothing to correct; the gate on it is a source gate,
// static checks over the hash function across type sequences
// every type sequence. Do not read the absence of a runtime gate here as an absence of one.
static uint64_t mvkASShapeKey(const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo) {
	if (mvkASTestShapeKeyConst()) { return 1; }
	uint64_t key = 0x9E3779B97F4A7C15ull ^ (uint64_t)buildInfo.type;
	key = (key * 31) + buildInfo.geometryCount;
	if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
		for (uint32_t i = 0; i < buildInfo.geometryCount; i++) {
			key = (key * 31) + mvkGetGeometry(buildInfo, i)->geometryType;
		}
	}
	return key ? key : 1;
}

// Allocates the Metal descriptor object graph for a build info: the descriptor and,
// for bottom-level builds, one geometry descriptor per geometry, of the matching
// class. No data is bound; that is updateMTLAccelerationStructureDescriptor()'s job.
// Returns nil (and reports) if the build info cannot be translated.
static MTLAccelerationStructureDescriptor* newMTLShapeDescriptor(MVKDevice* mvkDvc,
																 const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo) {
	switch (buildInfo.type) {
		case VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR: {
			MTLPrimitiveAccelerationStructureDescriptor* primitive = [MTLPrimitiveAccelerationStructureDescriptor new];	// retained

			MVKSmallVector<id, 16> geomObjs;
			geomObjs.reserve(buildInfo.geometryCount);
			for (uint32_t i = 0; i < buildInfo.geometryCount; i++) {
				switch (mvkGetGeometry(buildInfo, i)->geometryType) {
					case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
						geomObjs.push_back([MTLAccelerationStructureTriangleGeometryDescriptor new]);		// temp retained
						break;
					case VK_GEOMETRY_TYPE_AABBS_KHR:
						geomObjs.push_back([MTLAccelerationStructureBoundingBoxGeometryDescriptor new]);	// temp retained
						break;
					default:
						mvkDvc->reportError(VK_ERROR_UNKNOWN, "Invalid geometry type %d in bottom-level acceleration structure build.", mvkGetGeometry(buildInfo, i)->geometryType);
						continue;
				}
			}
			primitive.geometryDescriptors = [NSArray arrayWithObjects: geomObjs.data() count: geomObjs.size()];
			for (id geomObj : geomObjs) { [geomObj release]; }	// temp released; retained by the array
			return primitive;
		}

		case VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR: {
			if (buildInfo.geometryCount != 1 ||
				mvkGetGeometry(buildInfo, 0)->geometryType != VK_GEOMETRY_TYPE_INSTANCES_KHR) {
				mvkDvc->reportError(VK_ERROR_UNKNOWN, "A top-level acceleration structure build must supply exactly one geometry of instance type.");
				return nil;
			}

			// Instances reference bottom-level structures by acceleration structure device
			// address — the address of the referenced structure's range, whose first 8 bytes
			// hold its Metal resource ID (the inline header, internal architecture) —
			// so the conversion compute dispatch that populates the indirect instance
			// descriptor buffer at encode time dereferences each reference for the ID
			// (see MVKCmdBuildAccelerationStructure and the convert kernel).
			MTLIndirectInstanceAccelerationStructureDescriptor* tlas = [MTLIndirectInstanceAccelerationStructureDescriptor new];	// retained
			tlas.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
			tlas.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
			return tlas;
		}

		default:
			mvkDvc->reportError(VK_ERROR_UNKNOWN, "Invalid acceleration structure type %d.", buildInfo.type);
			return nil;
	}
}

// Populates every mutable property of a shape-compatible descriptor from a build info:
// counts, strides, formats, flags, usage, and data buffer bindings. Safe to call
// repeatedly on the same descriptor; every property set here is set on every call.
static void updateMTLAccelerationStructureDescriptor(MTLAccelerationStructureDescriptor* descriptor,
													  MVKDevice* mvkDvc,
													  const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
													  const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfos,
													  const uint32_t* pMaxPrimitiveCounts) {
	if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
		NSArray* geoms = ((MTLPrimitiveAccelerationStructureDescriptor*)descriptor).geometryDescriptors;
		uint32_t geomObjIdx = 0;
		for (uint32_t i = 0; i < buildInfo.geometryCount; i++) {
			const VkAccelerationStructureGeometryKHR& geom = *mvkGetGeometry(buildInfo, i);
			uint32_t primitiveCount = pRangeInfos ? pRangeInfos[i].primitiveCount : pMaxPrimitiveCounts[i];

			MTLAccelerationStructureGeometryDescriptor* geomDesc = nil;
			switch (geom.geometryType) {
				case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
					const VkAccelerationStructureGeometryTrianglesDataKHR& triangleData = geom.geometry.triangles;
					auto* tri = (MTLAccelerationStructureTriangleGeometryDescriptor*)geoms[geomObjIdx];
					tri.triangleCount = primitiveCount;
					tri.vertexStride = triangleData.vertexStride;
					tri.vertexFormat = (MTLAttributeFormat)mvkMTLVertexFormatFromVkFormat(triangleData.vertexFormat);

					bool useIndices = triangleData.indexType != VK_INDEX_TYPE_NONE_KHR;
					// Unconditional, like every sibling property here. This descriptor may be a
					// RECYCLED graph (acquireMTLDescriptor) still carrying the previous build's
					// values, and mvkASShapeKey() hashes the geometry CLASSES only — not the index
					// mode — so an indexed build followed by a non-indexed rebuild of the SAME
					// VkAccelerationStructureKHR is a cache HIT. Under the old `if (useIndices)`
					// guard that rebuild kept the stale MTLIndexTypeUInt32 beside a correctly-nil
					// indexBuffer — and MEASURED (tests test), a FRESH
					// MTLAccelerationStructureTriangleGeometryDescriptor carries MTLIndexTypeUInt32
					// too, NOT UInt16 as this comment used to assert, so the pre-fix "stale" pairing
					// was already the fresh-descriptor state and every non-indexed BLAS this driver
					// ever built from a fresh descriptor was in it. No `else` is needed: this
					// driver's own mvkMTLIndexTypeFromVkIndexType() maps VK_INDEX_TYPE_NONE_KHR to
					// MTLIndexTypeUInt16 through its `default:` arm (mvk_datatypes.mm) — a DRIVER
					// choice, not Metal's default, which test measured as UInt32 (1) while the
					// three properties Apple does document a default for all read back exactly the
					// documented value.
					tri.indexType = mvkMTLIndexTypeFromVkIndexType(triangleData.indexType);

					// Buffer contents are only needed at build/refit time. At size-query
					// time the device addresses are allowed to be null, but Metal derives
					// the sizes from the descriptor's *structure* — an indexed geometry
					// without an index buffer is sized as non-indexed — so bind a dummy
					// buffer wherever the Vulkan build info promises one will exist.
					if ( !pRangeInfos ) {
						id<MTLBuffer> dummyBuff = mvkDvc->getDummyBlitMTLBuffer();
						tri.vertexBuffer = dummyBuff;
						tri.vertexBufferOffset = 0;
						tri.indexBuffer = useIndices ? dummyBuff : nil;
						tri.indexBufferOffset = 0;
						tri.transformationMatrixBuffer = triangleData.transformData.deviceAddress ? dummyBuff : nil;
						tri.transformationMatrixBufferOffset = 0;
					} else {
						const VkAccelerationStructureBuildRangeInfoKHR& range = pRangeInfos[i];

						auto vtx = mvkDvc->resolveBufferDeviceAddress(triangleData.vertexData.deviceAddress);
						tri.vertexBuffer = vtx.mtlBuffer;
						// firstVertex biases index values for indexed geometry, and selects
						// the first consumed vertex for non-indexed geometry. Metal has no
						// index bias, so both forms fold into the vertex buffer offset.
						// TODO: Metal requires vertexBufferOffset to be a multiple of vertexStride.
						tri.vertexBufferOffset = vtx ? vtx.offset + (range.firstVertex * triangleData.vertexStride)
														+ (useIndices ? 0 : range.primitiveOffset)
													 : 0;

						auto idx = useIndices ? mvkDvc->resolveBufferDeviceAddress(triangleData.indexData.deviceAddress)
											  : decltype(mvkDvc->resolveBufferDeviceAddress(0)){};
						tri.indexBuffer = idx.mtlBuffer;
						tri.indexBufferOffset = idx ? idx.offset + range.primitiveOffset : 0;

						auto tfm = mvkDvc->resolveBufferDeviceAddress(triangleData.transformData.deviceAddress);
						tri.transformationMatrixBuffer = tfm.mtlBuffer;
						tri.transformationMatrixBufferOffset = tfm ? tfm.offset + range.transformOffset : 0;
					}
					geomDesc = tri;
				} break;

				case VK_GEOMETRY_TYPE_AABBS_KHR: {
					const VkAccelerationStructureGeometryAabbsDataKHR& aabbData = geom.geometry.aabbs;
					auto* aabbs = (MTLAccelerationStructureBoundingBoxGeometryDescriptor*)geoms[geomObjIdx];
					aabbs.boundingBoxCount = primitiveCount;
					aabbs.boundingBoxStride = aabbData.stride;

					if (pRangeInfos) {
						auto bb = mvkDvc->resolveBufferDeviceAddress(aabbData.data.deviceAddress);
						aabbs.boundingBoxBuffer = bb.mtlBuffer;
						aabbs.boundingBoxBufferOffset = bb ? bb.offset + pRangeInfos[i].primitiveOffset : 0;
					} else {
						aabbs.boundingBoxBuffer = mvkDvc->getDummyBlitMTLBuffer();
						aabbs.boundingBoxBufferOffset = 0;
					}
					geomDesc = aabbs;
				} break;

				default:
					// Skipped identically by newMTLShapeDescriptor(), which already reported it.
					continue;
			}
			geomObjIdx++;

			geomDesc.opaque = mvkIsAnyFlagEnabled(geom.flags, VK_GEOMETRY_OPAQUE_BIT_KHR);
			geomDesc.allowDuplicateIntersectionFunctionInvocation = !mvkIsAnyFlagEnabled(geom.flags, VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR);
			// Metal's intersection-function selection adds geometry_multiplier ×
			// this descriptor offset (not the geometry index); baking the index
			// here completes the Vulkan hit-record formula sbtRecordOffset +
			// sbtRecordStride × geometryIndex + instanceSbtOffset.
			geomDesc.intersectionFunctionTableOffset = i;
		}
	} else if (buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
		auto* tlas = (MTLIndirectInstanceAccelerationStructureDescriptor*)descriptor;
		tlas.maxInstanceCount = pRangeInfos ? pRangeInfos[0].primitiveCount : pMaxPrimitiveCounts[0];
	}

	MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsageNone;
	if (mvkIsAnyFlagEnabled(buildInfo.flags, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)) {
		usage |= MTLAccelerationStructureUsageRefit;
	}
	if (mvkIsAnyFlagEnabled(buildInfo.flags, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)) {
		usage |= MTLAccelerationStructureUsagePreferFastBuild;
	}
#if MVK_XCODE_26 && !MVK_OS_SIMULATOR
	else if (mvkIsAnyFlagEnabled(buildInfo.flags, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)) {
		if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
			usage |= MTLAccelerationStructureUsagePreferFastIntersection;
		}
	}
#endif
	descriptor.usage = usage;
}

MTLAccelerationStructureDescriptor* MVKAccelerationStructure::newMTLAccelerationStructureDescriptor(MVKDevice* mvkDvc,
																									const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
																									const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfos,
																									const uint32_t* pMaxPrimitiveCounts) {
	MTLAccelerationStructureDescriptor* descriptor = newMTLShapeDescriptor(mvkDvc, buildInfo);
	if (descriptor) {
		updateMTLAccelerationStructureDescriptor(descriptor, mvkDvc, buildInfo, pRangeInfos, pMaxPrimitiveCounts);
	}
	return descriptor;
}

MTLAccelerationStructureDescriptor* MVKAccelerationStructure::acquireMTLDescriptor(MVKDevice* mvkDvc,
																				   const VkAccelerationStructureBuildGeometryInfoKHR& buildInfo,
																				   const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfos,
																				   uint64_t& outShapeKey) {
	uint64_t shapeKey = mvkASShapeKey(buildInfo);
	outShapeKey = shapeKey;

	// Take ownership of the cached descriptor if the shape matches. On lock
	// contention (two threads legally recording builds targeting this structure),
	// fall through and build a fresh descriptor instead of waiting.
	MTLAccelerationStructureDescriptor* descriptor = nil;
	if (os_unfair_lock_trylock(&_descriptorLock)) {
		if (_cachedDescriptor && _cachedShapeKey == shapeKey) {
			descriptor = _cachedDescriptor;
			_cachedDescriptor = nil;
			_cachedShapeKey = 0;
		}
		os_unfair_lock_unlock(&_descriptorLock);
	}
	if ( !descriptor ) {
		descriptor = newMTLShapeDescriptor(mvkDvc, buildInfo);
		if ( !descriptor ) { return nil; }
	}
	updateMTLAccelerationStructureDescriptor(descriptor, mvkDvc, buildInfo, pRangeInfos, nullptr);
	return descriptor;
}

void MVKAccelerationStructure::recycleMTLDescriptor(MTLAccelerationStructureDescriptor* descriptor, uint64_t shapeKey) {
	if ( !descriptor ) { return; }

	// Drop the data buffer references so the cache never pins buffer memory,
	// keeping only the descriptor object graph itself.
	if ([descriptor isKindOfClass: MTLPrimitiveAccelerationStructureDescriptor.class]) {
		for (MTLAccelerationStructureGeometryDescriptor* geomDesc in ((MTLPrimitiveAccelerationStructureDescriptor*)descriptor).geometryDescriptors) {
			if ([geomDesc isKindOfClass: MTLAccelerationStructureTriangleGeometryDescriptor.class]) {
				auto* tri = (MTLAccelerationStructureTriangleGeometryDescriptor*)geomDesc;
				tri.vertexBuffer = nil;
				tri.indexBuffer = nil;
				tri.transformationMatrixBuffer = nil;
			} else if ([geomDesc isKindOfClass: MTLAccelerationStructureBoundingBoxGeometryDescriptor.class]) {
				((MTLAccelerationStructureBoundingBoxGeometryDescriptor*)geomDesc).boundingBoxBuffer = nil;
			}
		}
	} else if ([descriptor isKindOfClass: MTLIndirectInstanceAccelerationStructureDescriptor.class]) {
		auto* tlas = (MTLIndirectInstanceAccelerationStructureDescriptor*)descriptor;
		tlas.instanceDescriptorBuffer = nil;
		tlas.instanceCountBuffer = nil;
	}

	if (os_unfair_lock_trylock(&_descriptorLock)) {
		if ( !_cachedDescriptor ) {
			_cachedDescriptor = descriptor;		// transfer ownership to the cache
			_cachedShapeKey = shapeKey;
			descriptor = nil;
		}
		os_unfair_lock_unlock(&_descriptorLock);
	}
	[descriptor release];	// cache slot occupied or contended
}

void MVKAccelerationStructure::getBuildSizes(MVKDevice* mvkDvc,
											 VkAccelerationStructureBuildTypeKHR buildType,
											 const VkAccelerationStructureBuildGeometryInfoKHR* pBuildInfo,
											 const uint32_t* pMaxPrimitiveCounts,
											 VkAccelerationStructureBuildSizesInfoKHR* pSizeInfo) {
	@autoreleasepool {
		MTLAccelerationStructureDescriptor* descriptor = newMTLAccelerationStructureDescriptor(mvkDvc, *pBuildInfo, nullptr, pMaxPrimitiveCounts);
		if ( !descriptor ) { return; }

		MTLAccelerationStructureSizes sizes = [mvkDvc->getPhysicalDevice()->getMTLDevice() accelerationStructureSizesWithDescriptor: descriptor];
		// Metal reports refitScratchBufferSize = 0 on Apple silicon (and could do the same for
		// the other sizes on degenerate inputs). Apps size real VkBuffers directly from these
		// values — a 0 forces them into creating a zero-size buffer and allocating zero-size
		// memory, both illegal (CTS ray_query.misc.update_empty_* fails exactly there). A
		// larger-than-needed size is always legal, so floor each at one buffer alignment.
		VkDeviceSize sizeFloor = mvkDvc->getPhysicalDevice()->getMetalFeatures()->mtlBufferAlignment;
		// The inline header: the structure's Vulkan range carries
		// 16 bytes of header plus, for a top-level structure, THREE 4-byte words per instance —
		// the SBT-offset word indexed by Metal's instance_id, and the two halves of the referenced
		// BLAS device address that serialization's handle array needs. So
		// `need = TOP ? 16 + 12 * maxInstanceCount : 16`, up to pMaxPrimitiveCounts[0] (VU 03785
		// bounds it by maxInstanceCount = 1 << 24, so the largest need is 201,326,608 bytes).
		// accelerationStructureSize = max(metal, need, floor).
		// ⚠ MEASURED DEAD ON THIS HARDWARE (tests, both slices): the smallest
		// structure Metal sizes is 448 B against a 16 B BLAS header and every TLAS size is 23-63x
		// the need across N = 0 .. 2^24, so this max() never binds here. It stays because it is
		// free and a future Metal could shrink its structures; it is pinned as a SOURCE arm
		// and runtime acceleration-structure header validation asserts the inequality as a
		// named measurement rather than arming a knob that is green on both sides.
		VkDeviceSize headerNeed = kMVKASHeaderSize;
		if (pBuildInfo->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR && pMaxPrimitiveCounts) {
			headerNeed += (VkDeviceSize)pMaxPrimitiveCounts[0] * kMVKASHeaderWordsPerInstance * sizeof(uint32_t);
		}
		pSizeInfo->accelerationStructureSize = std::max<VkDeviceSize>(std::max<VkDeviceSize>(sizes.accelerationStructureSize, headerNeed), sizeFloor);
		pSizeInfo->buildScratchSize = std::max<VkDeviceSize>(sizes.buildScratchBufferSize, sizeFloor);
		pSizeInfo->updateScratchSize = std::max<VkDeviceSize>(sizes.refitScratchBufferSize, sizeFloor);

		[descriptor release];
	}
}

MVKAccelerationStructure::MVKAccelerationStructure(MVKDevice* device,
												   const VkAccelerationStructureCreateInfoKHR* pCreateInfo) : MVKVulkanAPIDeviceObject(device) {
	_buffer = (MVKBuffer*)pCreateInfo->buffer;
	_bufferOffset = pCreateInfo->offset;
	_size = pCreateInfo->size;
	_type = pCreateInfo->type;

	_accelerationStructure = [getMTLDevice() newAccelerationStructureWithSize: _size];	// retained
	if ( !_accelerationStructure ) {
		setConfigurationResult(reportError(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkCreateAccelerationStructureKHR(): Could not create a MTLAccelerationStructure of size %llu bytes.", _size));
		return;
	}

	getDevice()->makeResident(_accelerationStructure);
	// The address is derived lazily (getDeviceAddress) — the buffer may still be unbound here
	// (no VU forbids it, and VU 09541 binds only the address query). CREATION DOES NOT TOUCH THE
	// RANGE: the header words are written by the first build or copy that targets this
	// structure. CTS reuse_creation_buffer_{top,bottom} create a second structure over a LIVE
	// one's range without building it and expect the live one to keep tracing — a header written
	// here overwrote its resource ID. The fault-injection knob below
	// restores the refuted shape so creation-header validation can prove its poisoned range stays intact.
	if (mvkASTestHeaderAtCreate()) { ensureHeaderWritten(); }
}

MVKAccelerationStructure::~MVKAccelerationStructure() {
	if (_accelerationStructure) {
		getDevice()->releaseResidencyAllocation(_accelerationStructure);
		_accelerationStructure = nil;
	}
	[_cachedDescriptor release];
	_cachedDescriptor = nil;
}

id<MTLBuffer> MVKAccelerationStructure::rangeMTLBuffer() {
	return _buffer ? _buffer->getMTLBuffer() : nil;
}

NSUInteger MVKAccelerationStructure::rangeMTLBufferOffset() {
	return (_buffer ? _buffer->getMTLBufferOffset() : 0) + (NSUInteger)_bufferOffset;
}

uint64_t MVKAccelerationStructure::getDeviceAddress() {
	uint64_t address = _address.load(std::memory_order_acquire);
	if (address) { return address; }
	// Unbound (getMTLBuffer() is nil until vkBindBufferMemory): no address yet, never a
	// fabricated one. A conforming app cannot query it here (VU 09541).
	if ( !_buffer || !_buffer->getMTLBuffer() ) { return 0; }
	// The ONE helper: MVKBuffer:getMTLBufferGPUAddress already
	// folds getMTLBufferOffset(), the device-memory offset of a non-heap binding — the offset
	// the discarded series dropped at three GPU-side sites by hand-adding _bufferOffset to a
	// bare [mtlBuffer gpuAddress]. Nothing here re-derives it.
	address = mvkASTestAddrAliasFirst(_buffer->getMTLBufferGPUAddress() + _bufferOffset, _type);
	// No header write here either: an address is arithmetic on the range, and a structure whose
	// address is taken before it is built (a BLAS referenced by a TLAS instance) is built before
	// that reference is consumed — its own build writes the words the convert kernel then reads.
	// Benign race: two threads derive the same value; the first store wins and both return it.
	uint64_t expected = 0;
	if ( !_address.compare_exchange_strong(expected, address, std::memory_order_acq_rel) ) { address = expected; }
	return address;
}

void MVKAccelerationStructure::ensureHeaderWritten() {
	if ( !_buffer || !_accelerationStructure ) { return; }

	id<MTLBuffer> mtlBuff = _buffer->getMTLBuffer();
	if ( !mtlBuff ) { return; }		// not yet bound; a later caller writes it

	bool isPlacementSparse = _buffer->usePlacementSparse();
	if (_size < kMVKASHeaderSize) {
		reportError(VK_ERROR_UNKNOWN, "vkCmdBuildAccelerationStructuresKHR(): acceleration structure size %llu is smaller than its %llu-byte inline header; vkGetAccelerationStructureBuildSizesKHR reports the floor.", _size, kMVKASHeaderSize);
		return;
	}

	bool reportMissingHostWrite = false;
	{
		std::lock_guard<std::mutex> lock(_headerWriteMutex);
		MVKSparseHeaderBackingKey startKey;
		MVKSparseHeaderBackingKey endKey;
		do {
			if (isPlacementSparse) {
				if ( !_buffer->resolveSparseHeaderBacking(_bufferOffset, kMVKASHeaderSize, startKey, endKey) ) {
					break;		// tile covering this acceleration structure range is not yet bound
				}
				if (_headerWritten.load(std::memory_order_acquire) &&
					startKey == _writtenHeaderStart &&
					endKey == _writtenHeaderEnd) {
					break;
				}
			} else if (_headerWritten.load(std::memory_order_acquire)) {
				break;
			}

			uint8_t* header = nullptr;
			id<MTLBuffer> sparseHostBuf = nil;
			VkDeviceSize sparseHostOff = 0;
			if (isPlacementSparse) {
				void* sparsePtr = nullptr;
				if ( !_buffer->resolveSparseHostPointer(_bufferOffset, &sparsePtr, &sparseHostBuf, &sparseHostOff) ) {
					break;
				}
				if ( !sparsePtr ) {
					if (sparseHostBuf) { [sparseHostBuf release]; }
					reportMissingHostWrite = true;
					break;
				}
				header = (uint8_t*)sparsePtr;
			} else {
				// Host-visible requirement: an AS-storage buffer reports only host-visible memory types, so a
				// conforming binding always has contents. A private binding (VU 01035 violated) gets one
				// report and no header — the GPU would then read zeros, a null structure, never garbage
				// this driver wrote.
				uint8_t* contents = (uint8_t*)mtlBuff.contents;
				if ( !contents ) {
					reportMissingHostWrite = true;
					break;
				}
				header = contents + rangeMTLBufferOffset();
			}

			uint64_t rid = _accelerationStructure.gpuResourceID._impl;
			uint32_t instanceCount = 0;
			uint32_t version = mvkASTestHeaderVersionZero() ? 0u : kMVKASHeaderVersion;
			memcpy(header, &rid, sizeof(rid));
			memcpy(header + kMVKASHeaderInstanceCountOffset, &instanceCount, sizeof(instanceCount));
			memcpy(header + kMVKASHeaderVersionOffset, &version, sizeof(version));
			// Apple silicon: the host-visible set is exactly the Shared type, coherent with no flush
			// . A Managed binding (non-Apple GPUs, outside this driver's measured scope) needs the
			// same flush an app's vkFlushMappedMemoryRanges would issue — the rule, not a measurement.
			if (isPlacementSparse) {
#if MVK_MACOS
				if (sparseHostBuf && !isUnifiedMemoryGPU() && sparseHostBuf.storageMode == MTLStorageModeManaged) {
					[sparseHostBuf didModifyRange: NSMakeRange(sparseHostOff, kMVKASHeaderSize)];
				}
#endif
				if (sparseHostBuf) { [sparseHostBuf release]; }
				_writtenHeaderStart = startKey;
				_writtenHeaderEnd = endKey;
			} else if ( !_buffer->isMemoryHostCoherent() && _buffer->getDeviceMemory() ) {
				_buffer->getDeviceMemory()->flushToDevice(_buffer->getDeviceMemoryOffset() + _bufferOffset, kMVKASHeaderSize);
			}
			_headerWritten.store(true, std::memory_order_release);
		} while (false);
	}
	if (reportMissingHostWrite) {
		reportError(VK_ERROR_UNKNOWN, "vkCmdBuildAccelerationStructuresKHR(): the acceleration structure's buffer is bound to memory the host cannot write (VUID-vkBindBufferMemory-memory-01035: an ACCELERATION_STRUCTURE_STORAGE buffer reports only host-visible memory types on this device); its inline header cannot be written.");
	}
}
