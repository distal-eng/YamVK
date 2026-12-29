/*
 * MVKCommandPipelineStateFactoryShaderSource.h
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
#include "MVKDevice.h"

#import <Foundation/Foundation.h>


/** This file contains static MSL source code for the MoltenVK command shaders. */

static NSString* _MVKStaticCmdShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

typedef struct {
	float2 a_position [[attribute(0)]];
	float3 a_texCoord [[attribute(1)]];
} AttributesPosTex;

typedef struct {
	float4 v_position [[position]];
	float3 v_texCoord;
} VaryingsPosTex;

typedef struct {
	float4 v_position [[position]];
	float3 v_texCoord;
	uint v_layer [[render_target_array_index]];
} VaryingsPosTexLayer;

typedef size_t VkDeviceSize;

typedef enum : uint32_t {
	VK_FORMAT_BC1_RGB_UNORM_BLOCK = 131,
	VK_FORMAT_BC1_RGB_SRGB_BLOCK = 132,
	VK_FORMAT_BC1_RGBA_UNORM_BLOCK = 133,
	VK_FORMAT_BC1_RGBA_SRGB_BLOCK = 134,
	VK_FORMAT_BC2_UNORM_BLOCK = 135,
	VK_FORMAT_BC2_SRGB_BLOCK = 136,
	VK_FORMAT_BC3_UNORM_BLOCK = 137,
	VK_FORMAT_BC3_SRGB_BLOCK = 138,
} VkFormat;

typedef struct {
	uint32_t width;
	uint32_t height;
} VkExtent2D;

typedef struct {
	uint32_t width;
	uint32_t height;
	uint32_t depth;
} __attribute__((packed)) VkExtent3D;

typedef struct {
	int32_t x;
	int32_t y;
	int32_t z;
} __attribute__((packed)) VkOffset3D;
)"
#define MVK_DECOMPRESS_CODE(...) #__VA_ARGS__
#include "MVKDXTnCodec.def"
#undef MVK_DECOMPRESS_CODE
R"(
vertex VaryingsPosTex vtxCmdBlitImage(AttributesPosTex attributes [[stage_in]]) {
	VaryingsPosTex varyings;
	varyings.v_position = float4(attributes.a_position, 0.0, 1.0);
	varyings.v_texCoord = attributes.a_texCoord;
	return varyings;
}

vertex VaryingsPosTexLayer vtxCmdBlitImageLayered(AttributesPosTex attributes [[stage_in]],
                                                  uint instanceID [[instance_id]],
                                                  constant float &zIncr [[buffer(0)]]) {
	VaryingsPosTexLayer varyings;
	varyings.v_position = float4(attributes.a_position, 0.0, 1.0);
	varyings.v_texCoord = float3(attributes.a_texCoord.xy, attributes.a_texCoord.z + (instanceID + 0.5) * zIncr);
	varyings.v_layer = instanceID;
	return varyings;
}

typedef struct {
	uint32_t srcOffset;
	uint32_t dstOffset;
	uint32_t size;
} CopyInfo;

kernel void cmdCopyBufferBytes(device uint8_t* src [[ buffer(0) ]],
                               device uint8_t* dst [[ buffer(1) ]],
                               constant CopyInfo& info [[ buffer(2) ]]) {
	for (size_t i = 0; i < info.size; i++) {
		dst[i + info.dstOffset] = src[i + info.srcOffset];
	}
}

typedef struct {
	uint32_t srcWordOffset;
	uint32_t dstWordOffset;
	uint32_t vec4Count;
	uint32_t tailWords;
} MVKInlineCopyBufferInfo;

kernel void cmdCopyBufferWords(const device uint* src [[ buffer(0) ]],
                               device uint* dst [[ buffer(1) ]],
                               constant MVKInlineCopyBufferInfo& info [[ buffer(2) ]],
                               uint tid [[thread_position_in_grid]]) {
	if (tid < info.vec4Count) {
		const uint sIdx = info.srcWordOffset + (tid << 2);
		const uint dIdx = info.dstWordOffset + (tid << 2);
		if (((info.srcWordOffset | info.dstWordOffset) & 3u) == 0u) {
			*reinterpret_cast<device uint4*>(dst + dIdx) =
				*reinterpret_cast<const device uint4*>(src + sIdx);
		} else {
			*reinterpret_cast<device packed_uint4*>(dst + dIdx) =
				*reinterpret_cast<const device packed_uint4*>(src + sIdx);
		}
	} else {
		const uint rem = tid - info.vec4Count;
		if (rem < info.tailWords) {
			const uint base = info.vec4Count << 2;
			dst[info.dstWordOffset + base + rem] = src[info.srcWordOffset + base + rem];
		}
	}
}

kernel void cmdObsCopyWords(const device uint32_t* src [[ buffer(0) ]],
                            device uint32_t* dst [[ buffer(1) ]],
                            constant uint32_t& wordCount [[ buffer(2) ]],
                            uint i [[thread_position_in_grid]]) {
	if (i < wordCount) { dst[i] = src[i]; }
}

kernel void cmdFillBuffer(device uint32_t* dst [[ buffer(0) ]],
                          constant uint32_t& fillValue [[ buffer(1) ]],
                          uint pos [[thread_position_in_grid]]) {
	dst[pos] = fillValue;
}

kernel void cmdClearColorImage2DFloat(texture2d<float, access::write> dst [[ texture(0) ]],
                                      constant float4& clearValue [[ buffer(0) ]],
                                      uint2 pos [[thread_position_in_grid]]) {
	dst.write(clearValue, pos);
}

kernel void cmdClearColorImage2DFloatArray(texture2d_array<float, access::write> dst [[ texture(0) ]],
                                           constant float4& clearValue [[ buffer(0) ]],
                                           uint2 pos [[thread_position_in_grid]]) {
	for (uint i = 0u; i < dst.get_array_size(); ++i) {
		dst.write(clearValue, pos, i);
	}
}

kernel void cmdClearColorImage2DUInt(texture2d<uint, access::write> dst [[ texture(0) ]],
                                     constant uint4& clearValue [[ buffer(0) ]],
                                     uint2 pos [[thread_position_in_grid]]) {
	dst.write(clearValue, pos);
}

kernel void cmdClearColorImage2DUIntArray(texture2d_array<uint, access::write> dst [[ texture(0) ]],
                                          constant uint4& clearValue [[ buffer(0) ]],
                                          uint2 pos [[thread_position_in_grid]]) {
	for (uint i = 0u; i < dst.get_array_size(); ++i) {
		dst.write(clearValue, pos, i);
	}
}

kernel void cmdClearColorImage2DInt(texture2d<int, access::write> dst [[ texture(0) ]],
                                    constant int4& clearValue [[ buffer(0) ]],
                                    uint2 pos [[thread_position_in_grid]]) {
	dst.write(clearValue, pos);
}

kernel void cmdClearColorImage2DIntArray(texture2d_array<int, access::write> dst [[ texture(0) ]],
                                         constant int4& clearValue [[ buffer(0) ]],
                                         uint2 pos [[thread_position_in_grid]]) {
	for (uint i = 0u; i < dst.get_array_size(); ++i) {
		dst.write(clearValue, pos, i);
	}
}

typedef struct {
	uint offsetX;
	uint offsetY;
	uint width;
	uint height;
	uint startLayer;
	uint layerCount;
} MVKResolveColorImageParams;

kernel void cmdResolveColorImage2DFloat(texture2d<float, access::write> dst [[ texture(0) ]],
                                        texture2d_ms<float, access::read> src [[ texture(1) ]],
                                        constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                        uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	dst.write(src.read(coord, 0), coord);
}

#if __HAVE_TEXTURE_2D_MS_ARRAY__
kernel void cmdResolveColorImage2DFloatArray(texture2d_array<float, access::write> dst [[ texture(0) ]],
                                             texture2d_ms_array<float, access::read> src [[ texture(1) ]],
                                             constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                             uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	const uint endLayer = min(min(src.get_array_size(), dst.get_array_size()), params.startLayer + params.layerCount);
	for (uint i = params.startLayer; i < endLayer; ++i) {
		dst.write(src.read(coord, i, 0), coord, i);
	}
}
#endif

kernel void cmdResolveColorImage2DUInt(texture2d<uint, access::write> dst [[ texture(0) ]],
                                       texture2d_ms<uint, access::read> src [[ texture(1) ]],
                                       constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                       uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	dst.write(src.read(coord, 0), coord);
}

#if __HAVE_TEXTURE_2D_MS_ARRAY__
kernel void cmdResolveColorImage2DUIntArray(texture2d_array<uint, access::write> dst [[ texture(0) ]],
                                            texture2d_ms_array<uint, access::read> src [[ texture(1) ]],
                                            constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                            uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	const uint endLayer = min(min(src.get_array_size(), dst.get_array_size()), params.startLayer + params.layerCount);
	for (uint i = params.startLayer; i < endLayer; ++i) {
		dst.write(src.read(coord, i, 0), coord, i);
	}
}
#endif

kernel void cmdResolveColorImage2DInt(texture2d<int, access::write> dst [[ texture(0) ]],
                                      texture2d_ms<int, access::read> src [[ texture(1) ]],
                                      constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                      uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	dst.write(src.read(coord, 0), coord);
}

#if __HAVE_TEXTURE_2D_MS_ARRAY__
kernel void cmdResolveColorImage2DIntArray(texture2d_array<int, access::write> dst [[ texture(0) ]],
                                           texture2d_ms_array<int, access::read> src [[ texture(1) ]],
                                           constant MVKResolveColorImageParams& params [[ buffer(0) ]],
                                           uint2 pos [[thread_position_in_grid]]) {
	if (pos.x >= params.width || pos.y >= params.height) { return; }
	uint2 coord = pos + uint2(params.offsetX, params.offsetY);
	if (coord.x >= min(src.get_width(), dst.get_width()) || coord.y >= min(src.get_height(), dst.get_height())) { return; }
	const uint endLayer = min(min(src.get_array_size(), dst.get_array_size()), params.startLayer + params.layerCount);
	for (uint i = params.startLayer; i < endLayer; ++i) {
		dst.write(src.read(coord, i, 0), coord, i);
	}
}
#endif

// This structure is missing from the MSL headers. :/
struct MTLStageInRegionIndirectArguments {
	uint32_t stageInOrigin[3];
	uint32_t stageInSize[3];
};

typedef enum : uint8_t {
	MTLIndexTypeUInt16 = 0,
	MTLIndexTypeUInt32 = 1,
} MTLIndexType;

typedef enum : uint8_t {
	kMVKAdjacencyNone = 0,
	kMVKAdjacencyLineList = 1,
	kMVKAdjacencyLineStrip = 2,
	kMVKAdjacencyTriangleList = 3,
	kMVKAdjacencyTriangleStrip = 4,
} MVKAdjacencyMode;

typedef struct MVKVtxAdj {
	MTLIndexType idxType;
	bool isMultiView;
	bool isTriFan;
	bool isPrimRestart;
	bool isUint8Index;
	bool isProvokingVertexLast;
	uint8_t adjacencyMode;
} MVKVtxAdj;

// Populates triangle vertex indexes for a triangle fan.
//
// maxOutIdxs bounds the write: triIdxs points into a FIXED-SIZE per-encode temp buffer
// (kMVKMaxDrawIndirectVertexCount entries, shared by every draw in the command), and the output
// length is a function of app-supplied index counts, so it is not otherwise bounded by anything.
template<typename T>
static inline void populateTriIndxsFromTriFan(device T* triIdxs,
                                              constant T* triFanIdxs,
                                              uint32_t triFanIdxCnt,
                                              constant MVKVtxAdj& vtxAdj,
                                              uint32_t maxOutIdxs,
                                              thread uint32_t& outIdxCnt) {
	T primRestartSentinel = vtxAdj.isUint8Index ? (T)0xFF : (T)0xFFFFFFFF;
	uint32_t triIdxIdx = 0;
	uint32_t triFanBaseIdx = 0;
	uint32_t triFanIdxIdx = triFanBaseIdx + 2;
	while (triFanIdxIdx < triFanIdxCnt) {
		uint32_t triFanBaseIdxCurr = triFanBaseIdx;

		// Detect primitive restart on any index, to catch possible consecutive restarts
		T triIdx0 = triFanIdxs[triFanBaseIdx];
		if (vtxAdj.isPrimRestart && triIdx0 == primRestartSentinel)
			triFanBaseIdx++;

		T triIdx1 = triFanIdxs[triFanIdxIdx - 1];
		if (vtxAdj.isPrimRestart && triIdx1 == primRestartSentinel)
			triFanBaseIdx = triFanIdxIdx;

		T triIdx2 = triFanIdxs[triFanIdxIdx];
		if (vtxAdj.isPrimRestart && triIdx2 == primRestartSentinel)
			triFanBaseIdx = triFanIdxIdx + 1;

		if (triFanBaseIdx != triFanBaseIdxCurr) {    // Restart the triangle fan
			triFanIdxIdx = triFanBaseIdx + 2;
		} else {
			if (triIdxIdx + 3 > maxOutIdxs) { break; }
			// Provoking vertex is 1 in triangle fan but 0 in triangle list
			triIdxs[triIdxIdx++] = vtxAdj.isProvokingVertexLast ? triIdx0 : triIdx1;
			triIdxs[triIdxIdx++] = vtxAdj.isProvokingVertexLast ? triIdx1 : triIdx2;
			triIdxs[triIdxIdx++] = vtxAdj.isProvokingVertexLast ? triIdx2 : triIdx0;
			triFanIdxIdx++;
		}
	}
	outIdxCnt = triIdxIdx;
}

// Populates primitive indices for adjacency topologies (drops the adjacency-only vertices and
// re-indexes what is left into the topology Metal actually draws).
//
// ⚠ THE OUTPUT SHAPE MUST MATCH THE MTLPrimitiveType THE DRAW USES, and that type is NOT chosen
// here — mvkMTLPrimitiveTypeFromVkPrimitiveTopology() collapses each adjacency topology onto its
// plain twin (LINE_LIST_WITH_ADJACENCY -> Line, LINE_STRIP_WITH_ADJACENCY -> LineStrip,
// TRIANGLE_LIST_WITH_ADJACENCY -> Triangle, TRIANGLE_STRIP_WITH_ADJACENCY -> TriangleStrip) and
// MVKCmdDraw.mm draws with getMtlGraphics().getPrimitiveType(). So the two LIST modes emit a list
// (2 / 3 indices per primitive) and the two STRIP modes must emit a STRIP, not a de-stripped list:
// a list stream drawn as a strip rasterizes spurious primitives from the overlapping windows
// (an earlier revision shipped the de-stripped form and the 7 residual *_strip_with_adjacency dEQP rows were
// exactly that). Separate strips are re-joined with a primitive-restart sentinel, which Metal
// honours because MVKCommandEncoderState sets setPrimitiveRestartEnabled:index: from the SAME
// mvkPrimRestartIndexFromVkIndexType() value this computes (uint8 keeps its 0xFF sentinel inside
// its uint16 container). When restart is disabled there is only ever one strip, so no separator
// is needed and none is emitted.
//
// Provoking vertex needs no fixup in any mode. Vulkan's provoking vertex for the adjacency
// topologies is first=4i+1/6i, last=4i+2/6i+4, and the emitted order already puts those in
// Metal's first and last slots; the strips reduce to plain strips, whose provoking-vertex
// handling Metal already matches. (an earlier revision rotated the triangles under isProvokingVertexLast, which
// moved the FIRST-mode vertex into the last slot — inverted.)
//
// maxOutIdxs bounds the write — see populateTriIndxsFromTriFan. A restart-disabled
// LINE_STRIP_WITH_ADJACENCY draw alone emits ~65,534 indices, so this is not a theoretical margin.
template<typename T>
static inline void populateIdxsFromAdjacency(device T* dstIdxs,
                                             constant T* srcIdxs,
                                             uint32_t srcIdxCnt,
                                             constant MVKVtxAdj& vtxAdj,
                                             uint32_t maxOutIdxs,
                                             thread uint32_t& outIdxCnt) {
	T primRestartSentinel = vtxAdj.isUint8Index ? (T)0xFF : (T)0xFFFFFFFF;
	uint32_t dstIdx = 0;
	bool anyStripEmitted = false;

	switch ((MVKAdjacencyMode)vtxAdj.adjacencyMode) {
		case kMVKAdjacencyLineList: {
			uint32_t primCount = srcIdxCnt / 4;
			for (uint32_t k = 0; k < primCount; k++) {
				uint32_t base = k * 4;
				T i0 = srcIdxs[base + 0];
				T i1 = srcIdxs[base + 1];
				T i2 = srcIdxs[base + 2];
				T i3 = srcIdxs[base + 3];
				if (vtxAdj.isPrimRestart &&
				    (i0 == primRestartSentinel || i1 == primRestartSentinel ||
				     i2 == primRestartSentinel || i3 == primRestartSentinel)) {
					continue;
				}
				if (dstIdx + 2 > maxOutIdxs) { break; }
				dstIdxs[dstIdx++] = i1;
				dstIdxs[dstIdx++] = i2;
			}
			break;
		}
		case kMVKAdjacencyLineStrip: {
			uint32_t stripStart = 0;
			while (stripStart < srcIdxCnt) {
				while (stripStart < srcIdxCnt && vtxAdj.isPrimRestart && srcIdxs[stripStart] == primRestartSentinel) {
					stripStart++;
				}
				if (stripStart >= srcIdxCnt) break;

				uint32_t stripEnd = stripStart;
				while (stripEnd < srcIdxCnt && (!vtxAdj.isPrimRestart || srcIdxs[stripEnd] != primRestartSentinel)) {
					stripEnd++;
				}

				// N adjacency vertices carry N-3 segments, segment i being (i+1, i+2): dropping the
				// leading and trailing adjacency vertex leaves exactly a plain line strip.
				uint32_t stripVertCount = stripEnd - stripStart;
				if (stripVertCount >= 4) {
					// A strip must be emitted whole or not at all — a truncated one rasterizes
					// garbage — so stop at the last strip that fits rather than clipping mid-strip.
					uint32_t need = (stripVertCount - 2) + (anyStripEmitted ? 1 : 0);
					if (dstIdx + need > maxOutIdxs) { break; }
					if (anyStripEmitted) { dstIdxs[dstIdx++] = primRestartSentinel; }
					for (uint32_t s = 1; s <= stripVertCount - 2; s++) {
						dstIdxs[dstIdx++] = srcIdxs[stripStart + s];
					}
					anyStripEmitted = true;
				}
				stripStart = stripEnd + 1;
			}
			break;
		}
		case kMVKAdjacencyTriangleList: {
			uint32_t primCount = srcIdxCnt / 6;
			for (uint32_t k = 0; k < primCount; k++) {
				uint32_t base = k * 6;
				T i0 = srcIdxs[base + 0];
				T i1 = srcIdxs[base + 1];
				T i2 = srcIdxs[base + 2];
				T i3 = srcIdxs[base + 3];
				T i4 = srcIdxs[base + 4];
				T i5 = srcIdxs[base + 5];
				if (vtxAdj.isPrimRestart &&
				    (i0 == primRestartSentinel || i1 == primRestartSentinel ||
				     i2 == primRestartSentinel || i3 == primRestartSentinel ||
				     i4 == primRestartSentinel || i5 == primRestartSentinel)) {
					continue;
				}
				if (dstIdx + 3 > maxOutIdxs) { break; }
				dstIdxs[dstIdx++] = i0;
				dstIdxs[dstIdx++] = i2;
				dstIdxs[dstIdx++] = i4;
			}
			break;
		}
		case kMVKAdjacencyTriangleStrip: {
			uint32_t stripStart = 0;
			while (stripStart < srcIdxCnt) {
				while (stripStart < srcIdxCnt && vtxAdj.isPrimRestart && srcIdxs[stripStart] == primRestartSentinel) {
					stripStart++;
				}
				if (stripStart >= srcIdxCnt) break;

				uint32_t stripEnd = stripStart;
				while (stripEnd < srcIdxCnt && (!vtxAdj.isPrimRestart || srcIdxs[stripEnd] != primRestartSentinel)) {
					stripEnd++;
				}

				// 2n+4 adjacency vertices carry n triangles, triangle i being (2i, 2i+2, 2i+4) for
				// even i and (2i+2, 2i, 2i+4) for odd i — i.e. every SECOND vertex, in order, is a
				// plain triangle strip, and Metal's own odd-triangle winding flip reproduces the
				// odd-i ordering exactly. So emit s[0], s[2] … s[2n+2] and let Metal strip it.
				uint32_t stripVertCount = stripEnd - stripStart;
				if (stripVertCount >= 6) {
					uint32_t triCount = (stripVertCount - 4) / 2;
					// Whole-strip-or-nothing, as in the line-strip case above.
					uint32_t need = (triCount + 2) + (anyStripEmitted ? 1 : 0);
					if (dstIdx + need > maxOutIdxs) { break; }
					if (anyStripEmitted) { dstIdxs[dstIdx++] = primRestartSentinel; }
					for (uint32_t t = 0; t < triCount + 2; t++) {
						dstIdxs[dstIdx++] = srcIdxs[stripStart + 2 * t];
					}
					anyStripEmitted = true;
				}
				stripStart = stripEnd + 1;
			}
			break;
		}
		default:
			break;
	}
	outIdxCnt = dstIdx;
}

kernel void cmdDrawIndirectPopulateIndexes(const device char* srcBuff [[buffer(0)]],
                                           device MTLDrawIndexedPrimitivesIndirectArguments* destBuff [[buffer(1)]],
                                           constant uint32_t& srcStride [[buffer(2)]],
                                           constant uint32_t& drawCount [[buffer(3)]],
                                           device uint32_t* idxBuff [[buffer(4)]],
                                           constant uint32_t& maxOutIdxs [[buffer(5)]],
                                           uint idx [[thread_position_in_grid]]) {
	if (idx >= drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(srcStride));
	device auto& dst = destBuff[idx];
	dst.baseVertex = 0;
	dst.instanceCount = src.instanceCount;
	dst.baseInstance = src.baseInstance;

	// Same fixed-size shared temp as cmdDrawIndexedIndirectConvertBuffers: writing the synthetic
	// indices at the app's firstVertex overruns idxBuff whenever firstVertex + vertexCount exceeds
	// its capacity. Take a per-draw slice and rebase; the index VALUES still have to be the real
	// vertex numbers (baseVertex is 0), so they keep counting from src.vertexStart.
	uint32_t outCap = maxOutIdxs / drawCount;
	uint32_t outBase = idx * outCap;
	dst.indexCount = min(src.vertexCount, outCap);
	dst.indexStart = outBase;

	for (uint32_t idxIdx = 0; idxIdx < dst.indexCount; idxIdx++) {
		idxBuff[outBase + idxIdx] = src.vertexStart + idxIdx;
	}
}

kernel void cmdDrawIndirectConvertBuffers(const device char* srcBuff [[buffer(0)]],
                                          device MTLDrawPrimitivesIndirectArguments* destBuff [[buffer(1)]],
                                          constant uint32_t& srcStride [[buffer(2)]],
                                          constant uint32_t& drawCount [[buffer(3)]],
                                          constant uint32_t& viewCount [[buffer(4)]],
                                          uint idx [[thread_position_in_grid]]) {
	if (idx >= drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(srcStride));
	destBuff[idx] = src;
	destBuff[idx].instanceCount *= viewCount;
}

kernel void cmdDrawIndexedIndirectConvertBuffers(const device char* srcBuff [[buffer(0)]],
                                                 device MTLDrawIndexedPrimitivesIndirectArguments* destBuff [[buffer(1)]],
                                                 constant uint32_t& srcStride [[buffer(2)]],
                                                 constant uint32_t& drawCount [[buffer(3)]],
                                                 constant uint32_t& viewCount [[buffer(4)]],
                                                 constant MVKVtxAdj& vtxAdj [[buffer(5)]],
                                                 device void* triIdxs [[buffer(6)]],
                                                 constant void* triFanIdxs [[buffer(7)]],
                                                 constant uint32_t& maxOutIdxs [[buffer(8)]],
                                                 uint idx [[thread_position_in_grid]]) {
	if (idx >= drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawIndexedPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(srcStride));
	destBuff[idx] = src;

	device auto& dst = destBuff[idx];
	if (vtxAdj.isMultiView) {
		dst.instanceCount *= viewCount;
	}

	// ⚠ triIdxs is a FIXED-SIZE temp (maxOutIdxs entries) shared by every draw in this command, and
	// dst.indexStart arrives as the app's firstIndex — an offset into the APP's index buffer, which
	// has nothing to do with this temp's extent. Writing the remapped output AT dst.indexStart (as
	// this did) runs off the end as soon as firstIndex + output count exceeds the temp; a single
	// restart-disabled LINE_STRIP_WITH_ADJACENCY draw already emits ~65,534 entries against a
	// 131,072-entry temp. Give each draw its own slice and REBASE dst.indexStart onto it — correct
	// for any firstIndex and any drawCount, since the draw reads the temp, not the app buffer.
	uint32_t outCap = maxOutIdxs / drawCount;
	uint32_t outBase = idx * outCap;

	if (vtxAdj.isTriFan) {
		uint32_t outIdxCount = 0;
		switch (vtxAdj.idxType) {
			case MTLIndexTypeUInt16:
				populateTriIndxsFromTriFan(&((device uint16_t*)triIdxs)[outBase],
				                           ((constant uint16_t*)triFanIdxs) + ulong(src.indexStart),
				                           src.indexCount,
				                           vtxAdj,
				                           outCap,
				                           outIdxCount);
				break;
			case MTLIndexTypeUInt32:
				populateTriIndxsFromTriFan(&((device uint32_t*)triIdxs)[outBase],
				                           ((constant uint32_t*)triFanIdxs) + ulong(src.indexStart),
				                           src.indexCount,
				                           vtxAdj,
				                           outCap,
				                           outIdxCount);
				break;
		}
		dst.indexCount = outIdxCount;
		dst.indexStart = outBase;
	} else if (vtxAdj.adjacencyMode != 0) {
		uint32_t outIdxCount = 0;
		switch (vtxAdj.idxType) {
			case MTLIndexTypeUInt16:
				populateIdxsFromAdjacency(&((device uint16_t*)triIdxs)[outBase],
				                          ((constant uint16_t*)triFanIdxs) + ulong(src.indexStart),
				                          src.indexCount,
				                          vtxAdj,
				                          outCap,
				                          outIdxCount);
				break;
			case MTLIndexTypeUInt32:
				populateIdxsFromAdjacency(&((device uint32_t*)triIdxs)[outBase],
				                          ((constant uint32_t*)triFanIdxs) + ulong(src.indexStart),
				                          src.indexCount,
				                          vtxAdj,
				                          outCap,
				                          outIdxCount);
				break;
		}
		dst.indexCount = outIdxCount;
		dst.indexStart = outBase;
	}
}

// Mesh shader: compact an indirect-draw buffer against a GPU-side count. Emits maxDrawCount
// tightly-packed (argWords x uint32) blocks: block i copies argWords words from the app buffer when
// i < count, else is zeroed so the matching draw becomes a no-op (zero grid / zero vertex+instance
// count). count = min(*countBuff, maxDrawCount). Shared by the mesh (argWords=3), plain (4) and
// indexed (5) indirect-count paths — the one kernel behind vkCmdDrawMeshTasksIndirectCountEXT and the
// de-stubbed vkCmdDraw{,Indexed}IndirectCount.
// Count adjustment (MVK_INDIRECT_COUNT_PROFILE, disappearing-objects triage). The engine
// publishes indirect-draw counts that EXCEED the argument records it actually wrote, and each
// counted-but-unwritten position rasterizes whatever stale record the ring holds there
// (vanish + stray) diagnostic word-copy utility.
// These rules only ever REDUCE the drawn count or neutralize a record — never add coverage,
// which is what makes them safe against the engine's HiZ occlusion feedback loop (the count
// FLOOR experiment perturbed that loop and garbled the scene; see the same doc).
//
// ⚠ `cap` and `evenMinusOne` key on maxDrawCount alone, which is NOT a unique batch identity:
// two different command buffers can carry the same maxDrawCount with different true fills
// (measured: the 46-capacity batch riding with 44c/71i/82i is honest at a constant 46, while
// the one riding with 157i/300i/45c/72i obeys the parity law). A rule applied to the wrong one
// EATS A REAL DRAW. `tailGuardBits` is the self-discriminating rule and needs no such keying.
typedef struct {
	uint32_t floor;			// 0 = inert. MVK_FORCE_MIN_INDIRECT_DRAW_COUNT (raises the count).
	uint32_t cap;			// 0 = inert. count = min(count, cap).
	uint32_t flags;			// bit0 = evenMinusOne: an EVEN count drops its last position.
	uint32_t tailGuard;		// 0 = inert. See mvkIndirectCountTailIsForeign().
	uint32_t prefixGuard;	// 0 = inert. See mvkIndirectCountPrefixLimit().
	uint32_t trimGuard;		// 0 = inert. See mvkIndirectCountTrimLimit(). PREFER THIS ONE.
} MVKCountAdjust;

// Self-discriminating tail guard. Every measured event ends on a FOREIGN last record — a
// stale ring resident from a different index pool — so the last counted record is tested
// against the SPAN of the records before it, on the field that names the pool (firstIndex
// for indexed draws, firstVertex for plain ones: word 2 either way). A last record an order
// of magnitude outside that span is from another pool.
//
// ⚠ DO NOT re-implement this as a bit-prefix comparison ("do the top N bits of the first and
// last record match"). That was tried, shipped, and had to be reverted: it fires whenever a
// batch's own records straddle a power-of-two boundary, which is the NORMAL case — application
// 129-arena records span 333-338 M, straddling 2^24 at 335,544,320, so first and last differ
// in their top byte on most honest frames. Measured against the real captured records:
// bit-prefix false-fired on 56.9 % of clean frames (1397/2457) and in game it dropped a real
// draw so often that an object vanished continuously. The span test measures 0/2457 false
// fires on the same data while still catching 67.2 % of the real events.
//
// The span is computed only for small arenas: the scan is O(count) per thread, and the
// susceptible arenas are 46 and 129. Larger batches leave the guard inert rather than paying
// for it.
static inline bool mvkIndirectCountTailIsForeign(const device char* srcBuff, uint32_t srcStride,
                                                 uint32_t count, uint32_t argWords, uint32_t enabled) {
	// argWords < 4 is a mesh draw {groupCountX,Y,Z}: word 2 is a grid dimension, not a pool
	// identifier, so the guard has nothing to compare and must stay inert.
	if (enabled == 0u || argWords < 4u || count < 3u || count > 256u) { return false; }
	uint32_t lo = 0xFFFFFFFFu, hi = 0u;
	for (uint32_t i = 0u; i + 1u < count; i++) {
		uint32_t v = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(i) * srcStride)[2];
		lo = min(lo, v);
		hi = max(hi, v);
	}
	uint32_t last = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(count - 1u) * srcStride)[2];
	// Shifted rather than multiplied so a high `hi` cannot wrap the comparison.
	return (last < (lo >> 1u)) || ((last >> 1u) > hi);
}

// Prefix scan: the self-calibrating form of the tail guard, for arenas whose counted-but-
// unwritten region is not a single tail position. The whole-arena events clamp a count word of
// ~316 down to the arena's 129, leaving 121 counted-but-unwritten positions — a tail guard
// removes ONE of those and the object still vanishes.
//
// Anchor on record 0, walk forward accepting records that stay within an order of magnitude of
// the running span, and stop at the first outlier. The corrected count is what was accepted,
// so it needs NO per-scene constant: a scene that legitimately draws 12 keeps 12, while a fill
// of 8 followed by stale ring content is cut to exactly 8.
//
// ⚠ Validated per-arena against captured records before shipping, because it is NOT universal:
//   129 arena     0/2457 wrong cuts on honest frames, 930/936 (99.4%) cut to the exact fill
//   46 world      336/3131 = 10.7% WRONG CUTS -- that batch's own records legitimately span
//                 more than an order of magnitude, so the scan breaks early on a real record.
// Enable it per signature, and never assume it transfers to an arena it was not measured on.
static inline uint32_t mvkIndirectCountPrefixLimit(const device char* srcBuff, uint32_t srcStride,
                                                   uint32_t count, uint32_t argWords, uint32_t enabled) {
	if (enabled == 0u || argWords < 4u || count < 2u || count > 256u) { return count; }
	uint32_t lo = reinterpret_cast<const device uint32_t*>(srcBuff)[2];
	uint32_t hi = lo;
	uint32_t n = 1u;
	for (uint32_t i = 1u; i < count; i++) {
		uint32_t v = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(i) * srcStride)[2];
		if (v < (lo >> 1u) || (v >> 1u) > hi) { break; }
		lo = min(lo, v);
		hi = max(hi, v);
		n++;
	}
	return n;
}

// Trim guard — the rule to prefer, and the one measured safe on every arena tested.
//
// Take the reference span from a TRUSTED HEAD (the first quarter, at least 2 records), then
// remove trailing records that fall an order of magnitude outside it. Two properties the other
// rules lack:
//   * it only ever removes a CONTIGUOUS TAIL, so a batch that legitimately draws from two
//     pools keeps everything after the pool change. Prefix guard cuts at the FIRST outlier
//     and therefore truncates such a batch from that point on — which is how it regressed
//     flags in game while measuring 0% wrong cuts on the menu capture that lacked that shape.
//   * the reference span excludes the tail it is judging, so unlike a naive repeat-the-tail-
//     test it does not widen its own threshold with the very records it should reject
//     (that variant measured only 66% effective for the same reason).
//
// Measured against captured records before shipping, on both defective arenas:
//   129 arena   0/2457 wrong cuts on honest frames, 915/935 (97.9%) cut to the exact fill
//   46 world    0/3131 wrong cuts on honest frames, 258/259 (99.6%) cut to the exact fill
static inline uint32_t mvkIndirectCountTrimLimit(const device char* srcBuff, uint32_t srcStride,
                                                 uint32_t count, uint32_t argWords, uint32_t enabled) {
	if (enabled == 0u || argWords < 4u || count < 3u || count > 256u) { return count; }
	uint32_t k = max(2u, count / 4u);
	uint32_t lo = 0xFFFFFFFFu, hi = 0u;
	for (uint32_t i = 0u; i < k; i++) {
		uint32_t v = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(i) * srcStride)[2];
		lo = min(lo, v);
		hi = max(hi, v);
	}
	uint32_t n = count;
	while (n > k) {
		uint32_t v = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(n - 1u) * srcStride)[2];
		if (v < (lo >> 1u) || (v >> 1u) > hi) { n--; } else { break; }
	}
	return n;
}

// ⚠ Nothing this returns may exceed maxDrawCount: the floor is min'd against it and every
// guard only ever shrinks the count. For the ICB encode kernels below that ceiling is half
// of the pooled-ICB stale-slot contract — full statement at
// MVKICBExecRange.
static inline uint32_t mvkAdjustIndirectDrawCount(uint32_t rawCount, uint32_t maxDrawCount,
                                                  constant MVKCountAdjust& adj,
                                                  const device char* srcBuff, uint32_t srcStride,
                                                  uint32_t argWords) {
	uint32_t count = clamp(rawCount, min(adj.floor, maxDrawCount), maxDrawCount);
	if (adj.cap != 0u) { count = min(count, adj.cap); }
	if ((adj.flags & 1u) != 0u && count != 0u && (count & 1u) == 0u) { count -= 1u; }
	if (mvkIndirectCountTailIsForeign(srcBuff, srcStride, count, argWords, adj.tailGuard)) { count -= 1u; }
	count = mvkIndirectCountPrefixLimit(srcBuff, srcStride, count, argWords, adj.prefixGuard);
	count = mvkIndirectCountTrimLimit(srcBuff, srcStride, count, argWords, adj.trimGuard);
	return count;
}

kernel void cmdDrawIndirectTessConvertBuffers(const device char* srcBuff [[buffer(0)]],
                                              device char* destBuff [[buffer(1)]],
                                              device char* paramsBuff [[buffer(2)]],
                                              constant uint32_t& srcStride [[buffer(3)]],
                                              constant uint32_t& inControlPointCount [[buffer(4)]],
                                              constant uint32_t& outControlPointCount [[buffer(5)]],
                                              constant uint32_t& drawCount [[buffer(6)]],
                                              constant uint32_t& vtxThreadExecWidth [[buffer(7)]],
                                              constant uint32_t& tcWorkgroupSize [[buffer(8)]],
                                              uint idx [[thread_position_in_grid]]) {
	if (idx >= drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(srcStride));
	device char* dest;
	device auto* params = reinterpret_cast<device uint32_t*>(paramsBuff + ulong(idx) * 256ul);
	dest = destBuff + ulong(idx) * ulong(sizeof(MTLStageInRegionIndirectArguments) + sizeof(MTLDispatchThreadgroupsIndirectArguments) * 2 + sizeof(MTLDrawPatchIndirectArguments));
	device auto& destSI = *(device MTLStageInRegionIndirectArguments*)dest;
	dest += sizeof(MTLStageInRegionIndirectArguments);
	device auto& destVtx = *(device MTLDispatchThreadgroupsIndirectArguments*)dest;
	device auto& destTC = *(device MTLDispatchThreadgroupsIndirectArguments*)(dest + sizeof(MTLDispatchThreadgroupsIndirectArguments));
	device auto& destTE = *(device MTLDrawPatchIndirectArguments*)(dest + sizeof(MTLDispatchThreadgroupsIndirectArguments) * 2);
	uint32_t patchCount = (src.vertexCount * src.instanceCount + inControlPointCount - 1) / inControlPointCount;
	params[0] = inControlPointCount;
	params[1] = patchCount;
	destVtx.threadgroupsPerGrid[0] = (src.vertexCount + vtxThreadExecWidth - 1) / vtxThreadExecWidth;
	destVtx.threadgroupsPerGrid[1] = src.instanceCount;
	destVtx.threadgroupsPerGrid[2] = 1;
	destTC.threadgroupsPerGrid[0] = (patchCount * outControlPointCount + tcWorkgroupSize - 1) / tcWorkgroupSize;
	destTC.threadgroupsPerGrid[1] = destTC.threadgroupsPerGrid[2] = 1;
	destTE.patchCount = patchCount;
	destTE.instanceCount = 1;
	destTE.patchStart = destTE.baseInstance = 0;
	destSI.stageInOrigin[0] = src.vertexStart;
	destSI.stageInOrigin[1] = src.baseInstance;
	destSI.stageInOrigin[2] = 0;
	destSI.stageInSize[0] = src.vertexCount;
	destSI.stageInSize[1] = src.instanceCount;
	destSI.stageInSize[2] = 1;
}

kernel void cmdDrawIndexedIndirectTessConvertBuffers(const device char* srcBuff [[buffer(0)]],
                                                     device char* destBuff [[buffer(1)]],
                                                     device char* paramsBuff [[buffer(2)]],
                                                     constant uint32_t& srcStride [[buffer(3)]],
                                                     constant uint32_t& inControlPointCount [[buffer(4)]],
                                                     constant uint32_t& outControlPointCount [[buffer(5)]],
                                                     constant uint32_t& drawCount [[buffer(6)]],
                                                     constant uint32_t& vtxThreadExecWidth [[buffer(7)]],
                                                     constant uint32_t& tcWorkgroupSize [[buffer(8)]],
                                                     uint idx [[thread_position_in_grid]]) {
	if (idx >= drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawIndexedPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(srcStride));
	device char* dest;
	device auto* params = reinterpret_cast<device uint32_t*>(paramsBuff + ulong(idx) * 256ul);
	dest = destBuff + ulong(idx) * ulong(sizeof(MTLStageInRegionIndirectArguments) + sizeof(MTLDispatchThreadgroupsIndirectArguments) * 2 + sizeof(MTLDrawPatchIndirectArguments));
	device auto& destSI = *(device MTLStageInRegionIndirectArguments*)dest;
	dest += sizeof(MTLStageInRegionIndirectArguments);
	device auto& destVtx = *(device MTLDispatchThreadgroupsIndirectArguments*)dest;
	device auto& destTC = *(device MTLDispatchThreadgroupsIndirectArguments*)(dest + sizeof(MTLDispatchThreadgroupsIndirectArguments));
	device auto& destTE = *(device MTLDrawPatchIndirectArguments*)(dest + sizeof(MTLDispatchThreadgroupsIndirectArguments) * 2);
	uint32_t patchCount = (src.indexCount * src.instanceCount + inControlPointCount - 1) / inControlPointCount;
	params[0] = inControlPointCount;
	params[1] = patchCount;
	destVtx.threadgroupsPerGrid[0] = (src.indexCount + vtxThreadExecWidth - 1) / vtxThreadExecWidth;
	destVtx.threadgroupsPerGrid[1] = src.instanceCount;
	destVtx.threadgroupsPerGrid[2] = 1;
	destTC.threadgroupsPerGrid[0] = (patchCount * outControlPointCount + tcWorkgroupSize - 1) / tcWorkgroupSize;
	destTC.threadgroupsPerGrid[1] = destTC.threadgroupsPerGrid[2] = 1;
	destTE.patchCount = patchCount;
	destTE.instanceCount = 1;
	destTE.patchStart = destTE.baseInstance = 0;
	destSI.stageInOrigin[0] = src.baseVertex;
	destSI.stageInOrigin[1] = src.baseInstance;
	destSI.stageInOrigin[2] = 0;
	destSI.stageInSize[0] = src.indexCount;
	destSI.stageInSize[1] = src.instanceCount;
	destSI.stageInSize[2] = 1;
}

kernel void cmdDrawIndexedCopyIndex16Buffer(const device uint16_t* srcBuff [[buffer(0)]],
                                            device uint16_t* destBuff [[buffer(1)]],
                                            const device MTLDrawIndexedPrimitivesIndirectArguments& params [[buffer(2)]],
                                            uint i [[thread_position_in_grid]]) {
	destBuff[i] = srcBuff[ulong(params.indexStart) + ulong(i)];
}

kernel void cmdDrawIndexedCopyIndex32Buffer(const device uint32_t* srcBuff [[buffer(0)]],
                                            device uint32_t* destBuff [[buffer(1)]],
                                            const device MTLDrawIndexedPrimitivesIndirectArguments& params [[buffer(2)]],
                                            uint i [[thread_position_in_grid]]) {
	destBuff[i] = srcBuff[ulong(params.indexStart) + ulong(i)];
}

typedef struct alignas(8) {
	uint32_t count;
	uint32_t countHigh;
} VisibilityBuffer;

typedef struct alignas(8) {
	atomic_uint count;
	atomic_uint countHigh;
} AtomicVisibilityBuffer;

typedef struct alignas(8) {
	uint32_t dst;
	uint32_t src;
} QueryResultOffsets;

typedef enum {
	Initial,
	DeviceAvailable,
	Available
} QueryStatus;

typedef enum {
	VK_QUERY_RESULT_64_BIT                = 0x00000001,
	VK_QUERY_RESULT_WAIT_BIT              = 0x00000002,
	VK_QUERY_RESULT_WITH_AVAILABILITY_BIT = 0x00000004,
	VK_QUERY_RESULT_PARTIAL_BIT           = 0x00000008,
} VkQueryResultFlagBits;

kernel void cmdCopyQueryPoolResultsToBuffer(const device VisibilityBuffer* src [[buffer(0)]],
                                            device uint8_t* dest [[buffer(1)]],
                                            constant uint& stride [[buffer(2)]],
                                            constant uint& numQueries [[buffer(3)]],
                                            constant uint& flags [[buffer(4)]],
                                            constant QueryStatus* availability [[buffer(5)]],
                                            uint query [[thread_position_in_grid]]) {
	if (query >= numQueries) { return; }
	device uint32_t* destCount = (device uint32_t*)(dest + stride * query);
	if (availability[query] != Initial || flags & VK_QUERY_RESULT_PARTIAL_BIT) {
		destCount[0] = src[query].count;
		if (flags & VK_QUERY_RESULT_64_BIT) { destCount[1] = src[query].countHigh; }
	}
	if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
		if (flags & VK_QUERY_RESULT_64_BIT) {
			destCount[2] = availability[query] != Initial ? 1 : 0;
			destCount[3] = 0;
		} else {
			destCount[1] = availability[query] != Initial ? 1 : 0;
		}
	}
}

kernel void accumulateOcclusionQueryResults(uint pos [[thread_position_in_grid]],
                                            const device QueryResultOffsets* offsets  [[buffer(0)]],
                                            device AtomicVisibilityBuffer* dst_buffer [[buffer(1)]],
                                            const device VisibilityBuffer* src_buffer [[buffer(2)]])
{
	VisibilityBuffer src = src_buffer[offsets[pos].src];
	device AtomicVisibilityBuffer& dst = dst_buffer[offsets[pos].dst];
	uint32_t prev_lo = atomic_fetch_add_explicit(&dst.count, src.count, memory_order_relaxed);
	uint32_t next_lo = prev_lo + src.count;
	atomic_fetch_add_explicit(&dst.countHigh, src.countHigh, memory_order_relaxed);
	if (next_lo < prev_lo)
		atomic_fetch_add_explicit(&dst.countHigh, 1, memory_order_relaxed);
}

kernel void convertUint8Indices(device uint8_t* src [[ buffer(0) ]],
                                device uint16_t* dst [[ buffer(1) ]],
                                uint pos [[thread_position_in_grid]]) {
	uint8_t idx = src[pos];
	dst[pos] = idx == 0xFF ? 0xFFFF : idx;
}

kernel void convertUint8IndicesRaw(device uint8_t* src [[ buffer(0) ]],
                                   device uint16_t* dst [[ buffer(1) ]],
                                   uint pos [[thread_position_in_grid]]) {
	uint8_t idx = src[pos];
	dst[pos] = idx;
}

// Precompiled no-op fragment shaders for rasterized fragmentless mesh/GS pipelines.
// kMVKNoOpFragSampleMask is specialized via MTLFunctionConstantValues only when the pipeline's
// effective fixed sampleMask != 0xFFFFFFFFu and private sampleMask is unavailable.
constant uint kMVKNoOpFragSampleMask [[function_constant(0)]];

struct MVKNoOpFragSampleMaskOut {
	uint sampleMask [[sample_mask]];
};

fragment void mvkNoOpFragment() {}

fragment MVKNoOpFragSampleMaskOut mvkNoOpFragmentSampleMask() {
	MVKNoOpFragSampleMaskOut out;
	out.sampleMask = kMVKNoOpFragSampleMask;
	return out;
}

)";
