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

// 32-bit overflow-free mesh slab decomposition (0 udiv i64).
// Caller clamps `g` to <= 65535 per axis so `otherProd <= 65535 * 65535 = 4,294,836,225 <= UINT32_MAX`,
// and floor((1048575 * D) / (D * otherProd)) == floor(1048575u / otherProd) identically.
static inline void mvkComputeMeshSlabExtent(uint3 g, thread uint& outD, thread uint& outAxis,
                                            thread uint& outExtent, thread uint& outSlabs, thread bool& outOverCap) {
	const uint kCap32 = 1048575u;
	if (g.x == 0u || g.y == 0u || g.z == 0u) {
		outD = 0u; outAxis = 0u; outExtent = 0u; outSlabs = 0u; outOverCap = false;
		return;
	}
	uint otherProd;
	if (g.z >= g.x && g.z >= g.y)      { outD = g.z; outAxis = 2u; otherProd = g.x * g.y; }
	else if (g.y >= g.x)               { outD = g.y; outAxis = 1u; otherProd = g.x * g.z; }
	else                               { outD = g.x; outAxis = 0u; otherProd = g.y * g.z; }
	if (ulong(outD) * ulong(otherProd) <= ulong(kCap32)) {
		outExtent = outD; outSlabs = 1u; outOverCap = false;
	} else {
		uint ext = kCap32 / otherProd;	// Pure 32-bit unsigned division (0 udiv i64)
		if (ext == 0u) { ext = 1u; }
		outExtent = ext;
		outSlabs = min((outD + ext - 1u) / ext, 8u);
		outOverCap = true;
	}
}

kernel void cmdClampIndirectDrawCount(const device char* srcBuff [[buffer(0)]],
                                      device uint32_t* dstBuff [[buffer(1)]],
                                      const device uint32_t* countBuff [[buffer(2)]],
                                      constant uint32_t& srcStride [[buffer(3)]],
                                      constant uint32_t& maxDrawCount [[buffer(4)]],
                                      constant uint32_t& argWordsAndFlags [[buffer(5)]],
                                      constant MVKCountAdjust& countAdj [[buffer(6)]],
                                      uint idx [[thread_position_in_grid]]) {
    if (idx >= maxDrawCount) { return; }
    const uint32_t argWords  = argWordsAndFlags & 0x0FFFFFFFu;
    const bool forceStub     = (argWordsAndFlags & 0x10000000u) != 0u;
    const bool noCountBuf    = (argWordsAndFlags & 0x20000000u) != 0u;
    const bool emitDualMesh  = (argWordsAndFlags & 0x40000000u) != 0u;
    const bool clamp65535    = (argWordsAndFlags & 0x80000000u) != 0u;
    const uint32_t outWords  = emitDualMesh ? 12u : argWords;
    uint32_t count = noCountBuf
        ? maxDrawCount
        : mvkAdjustIndirectDrawCount(countBuff[0], maxDrawCount, countAdj, srcBuff, srcStride, argWords);
    device uint32_t* dst = dstBuff + ulong(idx) * ulong(outWords);
    if (idx < count) {
        const device uint32_t* src = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(idx) * ulong(srcStride));
        if (!emitDualMesh) {
            for (uint32_t w = 0u; w < argWords; w++) {
                dst[w] = clamp65535 ? min(src[w], 65535u) : src[w];
            }
        } else {
            uint3 rawG = uint3(src[0], src[1], src[2]);
            uint3 g = clamp65535 ? min(rawG, uint3(65535u)) : rawG;
            uint D, axis, ext, slabs;
            bool overCap;
            mvkComputeMeshSlabExtent(g, D, axis, ext, slabs, overCap);
            bool useSlab = overCap || (slabs > 0u && forceStub);
            dst[0] = useSlab ? 0u : g.x;   dst[1] = useSlab ? 0u : g.y; dst[2] = useSlab ? 0u : g.z;	// +0:  fastNativeGrid
            dst[3] = useSlab ? slabs : 0u; dst[4] = useSlab ? 1u : 0u;  dst[5] = useSlab ? 1u : 0u;	// +12: slabObjectGrid
            dst[6] = g.x;                  dst[7] = g.y;                dst[8] = g.z;				// +24: clampedFullGrid
            dst[9] = 0u;                   dst[10] = 0u;                dst[11] = 0u;
        }
    } else {
        for (uint32_t w = 0u; w < outWords; w++) { dst[w] = 0u; }
    }
}

// GPU-encodes an ICB for a mesh indirect/indirect-count draw, replacing the
// CPU-side maxDrawCount loop with executeCommandsInBuffer:indirectBuffer:.
// Dual-Range Adaptive mode (flags bit 1): 1-slot/thread dispatch (0 TG mem, 0 barriers, 0 loops)
// classifies each live draw against kMVKMeshSlabSpawnBudget (1,048,575) and writes CPU-zeroed
// dualOut.anyOverCap ONLY when a draw is over-cap (0 atomic stores on the <1M fast path!),
// finalized by 1 thread/chunk in cmdFinalizeMeshICBDualRanges.
typedef struct {
	uint32_t srcStride;			// app indirect-buffer stride, bytes
	uint32_t maxDrawCount;
	uint32_t objThreads[3];		// threadsPerObjectThreadgroup (1,1,1 without a task stage)
	uint32_t meshThreads[3];	// threadsPerMeshThreadgroup
	uint32_t flags;				// bit0=hasCountBuffer, bit1=adaptiveDualRange, bit2=forceStubUnder1M, bit3=unclampedMesh
} EncodeMeshDrawsICBParams;
static_assert(sizeof(EncodeMeshDrawsICBParams) == 36 && alignof(EncodeMeshDrawsICBParams) == 4,
              "EncodeMeshDrawsICBParams ABI must stay 36 B / 4 B aligned");

// Note: the ICB kernels need the MSL render_command
// mesh API (MSL 3.1+). This source compiles as ONE library on the runtime-compile fallback
// path (no embedded metallib — static-library/upstream builds), where an unguarded compile
// error here would nil the entire internal shader library. Unreachable on supported
// MSL 4.0 floor; the guard exists so the source stays upstreamable.
#if __METAL_VERSION__ >= 310

typedef struct { command_buffer icb; } MVKICBRef;			// gpuResourceID written CPU-side

// == MTLIndirectCommandBufferExecutionRange.
// STALE-SLOT CONTRACT: every encode kernel below writes
// execRange.length <= params.maxDrawCount (plain/indexed through mvkAdjustIndirectDrawCount's
// ceiling, mesh through its inline min). The ICB being filled is POOLED at pow2 capacity
// >= maxDrawCount and recycled ACROSS frames, so slots past maxDrawCount hold a PREVIOUS
// use's commands — including baked index-buffer gpuAddresses of buffers that may since have
// been freed — until they are reset. previously (inline reset optimization) that reset happens IN
// THESE KERNELS: the dispatch covers the ICB's FULL capacity (MVKICBSlotParams.capacity, the
// dispatch width — not maxDrawCount), and every thread resets its slot (render_command::reset)
// BEFORE the count / zero-draw early-outs, so a tail slot, a zero-draw slot and an encoded slot
// all start from a no-op, on every dispatch, unconditionally. There is no separate blit reset
// any more — the 18 resetCommandsInBuffer commands per frame it cost were 2.0-2.2 ms of GPU idle
// (in-kernel tail reset avoids per-command CPU reset overhead on recycled ICBs).
// Both layers are still load-bearing: widen this range past maxDrawCount, or move the reset
// below an early-out, and the other layer is the only thing standing between a pool recycle
// and freed-memory draws (stale zero-count command reset protection for recycled indirect command buffers).
typedef struct { uint32_t location, length; } MVKICBExecRange;

// Dual execution ranges + relaxed over-cap flag stored inside one uniform 256 B
// mvkICBChunkSlotStride slot in MTLStorageModeShared rangeBuff (CPU zeroes anyOverCap before dispatch).
typedef struct {
	MVKICBExecRange fastNativeRange;	// +0  (executed with mainPSO -> 0 object TGs!)
	MVKICBExecRange companionRange;		// +8  (executed with companionPSO -> only when >= 1 draw > 1,048,575)
	uint32_t chunkDrawCount;			// +16 (outLen written by tid==0)
	atomic_uint anyOverCap;				// +20 (CPU-zeroed; set to 1 only on >1M / forceStub draw)
} MVKMeshICBDualRanges;
static_assert(sizeof(MVKMeshICBDualRanges) == 24 && alignof(MVKMeshICBDualRanges) == 4 &&
              sizeof(MVKMeshICBDualRanges) <= 256,
              "MVKMeshICBDualRanges must stay 24 B / 4 B aligned inside one 256 B mvkICBChunkSlotStride slot");

// Slot-contract inputs shared by every ICB encode kernel (buffer 6), bound by mvkEncodeICBBuildChunk:
//   capacity          = icb.size, the pooled ICB's full slot count and the dispatch width. A
//                       thread at or past it returns before touching the ICB (the
//                       threadgroups fallback dispatch rounds up).
//   testSkipTailReset = diagnostic flag: tail threads (>= chunkCount) skip reset()
//                       return WITHOUT resetting and execRange.length is left at capacity,
//                       reconstructing the stale-tail hazard for fault-injection tests. Never enabled in production.
//   drawOffset        = global draw index offset for this chunk (chunkIdx * 65536).
//   chunkMaxDraws     = max draws owned by this chunk (min(65536, maxDrawCount - drawOffset)).
typedef struct {
	uint32_t capacity;
	uint32_t testSkipTailReset;
	uint32_t drawOffset;
	uint32_t chunkMaxDraws;
} MVKICBSlotParams;
static_assert(sizeof(MVKICBSlotParams) == 16 && alignof(MVKICBSlotParams) == 4,
              "MVKICBSlotParams ABI must stay 16 B / 4 B aligned");

// the plain and indexed siblings of cmdEncodeMeshDrawsICB below. Only the
// no-adjustment class reaches these (no multiview instance-fold, no triangle-fan rewrite, no
// private-API restart/provoking rewrites, no draw-ID feed — the encode-time gate routes every
// adjusted shape to the CPU-loop path), so the commands are arg pass-throughs. primType is the
// draw's MTLPrimitiveType (numerically identical to MSL primitive_type).
typedef struct {
	uint32_t srcStride;			// app indirect-buffer stride, bytes
	uint32_t maxDrawCount;
	uint32_t primType;
	MVKCountAdjust countAdj;	// normally all-zero = inert; see mvkAdjustIndirectDrawCount
	uint32_t hasCountBuffer;	// nonzero: read countBuff[0]; zero: full maxDrawCount without reading countBuff
	ulong maxIndexCount;		// bound index-buffer element capacity (64-bit; ignored by non-indexed kernel)
} EncodeDrawsICBParams;
static_assert(sizeof(EncodeDrawsICBParams) == 48 && alignof(EncodeDrawsICBParams) == 8,
              "EncodeDrawsICBParams ABI must stay 48 B / 8 B aligned");

static inline uint mvkICBChunkDrawCount(uint totalCount, constant MVKICBSlotParams& slots) {
	return (totalCount > slots.drawOffset) ? min(totalCount - slots.drawOffset, slots.chunkMaxDraws) : 0u;
}

kernel void cmdEncodeDrawsICB(const device char* srcBuff [[buffer(0)]],
                              const device uint32_t* countBuff [[buffer(1)]],
                              device MVKICBExecRange& execRange [[buffer(2)]],
                              device MVKICBRef& icbRef [[buffer(3)]],
                              constant EncodeDrawsICBParams& params [[buffer(4)]],
                              constant MVKICBSlotParams& slots [[buffer(6)]],
                              uint tid [[thread_position_in_grid]]) {
	if (tid >= slots.capacity) { return; }
	// Stale-slot contract: reset EVERY slot inside capacity unconditionally BEFORE reading
	// count/zero-draw early-outs (including chunks whose chunkCount == 0).
	render_command cmd(icbRef.icb, tid);
	if (slots.testSkipTailReset == 0u) { cmd.reset(); }
	uint32_t rawCount = (params.hasCountBuffer != 0u) ? countBuff[0] : params.maxDrawCount;
	uint32_t totalCount = mvkAdjustIndirectDrawCount(rawCount, params.maxDrawCount, params.countAdj,
	                                                 srcBuff, params.srcStride, 4u);
	uint chunkCount = mvkICBChunkDrawCount(totalCount, slots);
	if (tid == 0) {
		execRange.location = 0;
		execRange.length = (slots.testSkipTailReset != 0u) ? slots.capacity : chunkCount;
	}
	if (tid >= chunkCount) { return; }
	if (slots.testSkipTailReset != 0u) { cmd.reset(); }
	uint idx = slots.drawOffset + tid;
	// VkDrawIndirectCommand = {vertexCount, instanceCount, firstVertex, firstInstance}
	const device uint32_t* src = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(idx) * ulong(params.srcStride));
	if (src[0] == 0u || src[1] == 0u) { return; }	// zero draw: the slot stays reset
	cmd.draw_primitives(static_cast<primitive_type>(params.primType), src[2], src[0], src[1], src[3]);
}

// Shared body of the two index-width variants (review fix: they were byte-identical twins —
// the populateTriIndxsFromTriFan template precedent).
template<typename T>
static inline void mvkEncodeDrawIndexedICBOne(const device char* srcBuff,
                                              const device uint32_t* countBuff,
                                              device MVKICBExecRange& execRange,
                                              device MVKICBRef& icbRef,
                                              constant EncodeDrawsICBParams& params,
                                              const device T* idxBuff,
                                              constant MVKICBSlotParams& slots,
                                              uint tid) {
	if (tid >= slots.capacity) { return; }
	render_command cmd(icbRef.icb, tid);
	if (slots.testSkipTailReset == 0u) { cmd.reset(); }
	uint32_t rawCount = (params.hasCountBuffer != 0u) ? countBuff[0] : params.maxDrawCount;
	uint32_t totalCount = mvkAdjustIndirectDrawCount(rawCount, params.maxDrawCount, params.countAdj,
	                                                 srcBuff, params.srcStride, 5u);
	uint chunkCount = mvkICBChunkDrawCount(totalCount, slots);
	if (tid == 0) {
		execRange.location = 0;
		execRange.length = (slots.testSkipTailReset != 0u) ? slots.capacity : chunkCount;
	}
	if (tid >= chunkCount) { return; }
	if (slots.testSkipTailReset != 0u) { cmd.reset(); }
	uint idx = slots.drawOffset + tid;
	// VkDrawIndexedIndirectCommand = {indexCount, instanceCount, firstIndex, vertexOffset(i32), firstInstance}
	const device uint32_t* src = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(idx) * ulong(params.srcStride));
	if (src[0] == 0u || src[1] == 0u || ulong(src[2]) >= params.maxIndexCount) { return; }	// zero/OOB draw: the slot stays reset
	const uint clampedIdxCnt = uint(min(ulong(src[0]), params.maxIndexCount - ulong(src[2])));
	cmd.draw_indexed_primitives(static_cast<primitive_type>(params.primType), clampedIdxCnt, idxBuff + ulong(src[2]),
	                            src[1], src[3], src[4]);
}

kernel void cmdEncodeDrawsIndexedICB16(const device char* srcBuff [[buffer(0)]],
                                       const device uint32_t* countBuff [[buffer(1)]],
                                       device MVKICBExecRange& execRange [[buffer(2)]],
                                       device MVKICBRef& icbRef [[buffer(3)]],
                                       constant EncodeDrawsICBParams& params [[buffer(4)]],
                                       const device ushort* idxBuff [[buffer(5)]],
                                       constant MVKICBSlotParams& slots [[buffer(6)]],
                                       uint tid [[thread_position_in_grid]]) {
	mvkEncodeDrawIndexedICBOne<ushort>(srcBuff, countBuff, execRange, icbRef, params, idxBuff, slots, tid);
}

kernel void cmdEncodeDrawsIndexedICB32(const device char* srcBuff [[buffer(0)]],
                                       const device uint32_t* countBuff [[buffer(1)]],
                                       device MVKICBExecRange& execRange [[buffer(2)]],
                                       device MVKICBRef& icbRef [[buffer(3)]],
                                       constant EncodeDrawsICBParams& params [[buffer(4)]],
                                       const device uint32_t* idxBuff [[buffer(5)]],
                                       constant MVKICBSlotParams& slots [[buffer(6)]],
                                       uint tid [[thread_position_in_grid]]) {
	mvkEncodeDrawIndexedICBOne<uint32_t>(srcBuff, countBuff, execRange, icbRef, params, idxBuff, slots, tid);
}

kernel void cmdEncodeMeshDrawsICB(const device char* srcBuff [[buffer(0)]],
                                  const device uint32_t* countBuff [[buffer(1)]],
                                  device MVKMeshICBDualRanges& dualOut [[buffer(2)]],
                                  device MVKICBRef& icbRef [[buffer(3)]],
                                  constant EncodeMeshDrawsICBParams& params [[buffer(4)]],
                                  constant MVKICBSlotParams& slots [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]]) {
	if (tid >= slots.capacity) { return; }
	// Stale-slot contract: reset EVERY slot inside capacity unconditionally BEFORE reading
	// count/zero-draw early-outs (including chunks whose chunkCount == 0).
	render_command cmd(icbRef.icb, tid);
	if (slots.testSkipTailReset == 0u) { cmd.reset(); }
	const bool hasCount       = (params.flags & 1u) != 0u;
	const bool adaptiveDual   = (params.flags & 2u) != 0u;
	const bool forceStub      = (params.flags & 4u) != 0u;
	const bool unclamped      = (params.flags & 8u) != 0u;
	const uint32_t rawCount   = hasCount ? countBuff[0] : params.maxDrawCount;
	const uint32_t totalCount = min(rawCount, params.maxDrawCount);	// ceiling load-bearing: MVKICBExecRange contract
	const uint chunkCount     = mvkICBChunkDrawCount(totalCount, slots);
	if (tid == 0u) {
		const uint outLen = (slots.testSkipTailReset != 0u) ? slots.capacity : chunkCount;
		dualOut.fastNativeRange.location = 0u;
		dualOut.fastNativeRange.length   = outLen;
		dualOut.companionRange.location  = 0u;
		dualOut.companionRange.length    = 0u;
		dualOut.chunkDrawCount           = outLen;
	}
	if (tid >= chunkCount) { return; }
	if (slots.testSkipTailReset != 0u) { cmd.reset(); }
	const uint idx = slots.drawOffset + tid;
	const device uint32_t* src = reinterpret_cast<const device uint32_t*>(srcBuff + ulong(idx) * ulong(params.srcStride));
	const uint3 rawG = uint3(src[0], src[1], src[2]);
	const uint3 grid = unclamped ? rawG : min(rawG, uint3(65535u));
	if (grid.x == 0u || grid.y == 0u || grid.z == 0u) { return; }	// zero grid: slot stays reset
	if (adaptiveDual) {
		const ulong total = ulong(grid.x) * ulong(grid.y) * ulong(grid.z);
		if (total > 1048575ul || forceStub) {
			if (simd_is_first()) {
				atomic_store_explicit(&dualOut.anyOverCap, 1u, memory_order_relaxed);
			}
		}
	}
	const uint3 objT  = uint3(params.objThreads[0], params.objThreads[1], params.objThreads[2]);
	const uint3 meshT = uint3(params.meshThreads[0], params.meshThreads[1], params.meshThreads[2]);
	cmd.draw_mesh_threadgroups(grid, objT, meshT);
}

kernel void cmdFinalizeMeshICBDualRanges(device char* rangeBuffBase [[buffer(0)]],
                                         constant uint32_t& slotStride [[buffer(1)]],
                                         constant uint32_t& chunkCount [[buffer(2)]],
                                         uint tid [[thread_position_in_grid]]) {
	if (tid >= chunkCount) { return; }
	device MVKMeshICBDualRanges* d = reinterpret_cast<device MVKMeshICBDualRanges*>(rangeBuffBase + ulong(tid) * ulong(slotStride));
	const uint anyOver = atomic_load_explicit(&d->anyOverCap, memory_order_relaxed);
	const uint outLen = d->chunkDrawCount;
	d->fastNativeRange.location = 0u;
	d->fastNativeRange.length   = anyOver ? 0u : outLen;
	d->companionRange.location  = 0u;
	d->companionRange.length    = anyOver ? outLen : 0u;
}

#endif	// __METAL_VERSION__ >= 310 (the ICB encode kernels)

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
                                            constant uint& elementCount [[buffer(6)]],
                                            uint query [[thread_position_in_grid]]) {
	if (query >= numQueries) { return; }
	device uint32_t* destCount = (device uint32_t*)(dest + ulong(stride) * ulong(query));
	if (availability[query] != Initial || flags & VK_QUERY_RESULT_PARTIAL_BIT) {
		for (uint elem = 0; elem < elementCount; elem++) {
			const device VisibilityBuffer& val = src[ulong(query) * ulong(elementCount) + ulong(elem)];
			if (flags & VK_QUERY_RESULT_64_BIT) {
				destCount[2 * elem] = val.count;
				destCount[2 * elem + 1] = val.countHigh;
			} else {
				destCount[elem] = val.count;
			}
		}
	}
	if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
		if (flags & VK_QUERY_RESULT_64_BIT) {
			destCount[2 * elementCount] = availability[query] != Initial ? 1 : 0;
			destCount[2 * elementCount + 1] = 0;
		} else {
			destCount[elementCount] = availability[query] != Initial ? 1 : 0;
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

typedef struct {
	uint32_t primCount;		// number of list-expanded input primitives, per draw instance
	uint32_t mode;			// MVKGSGatherMode 0..9
	uint32_t stride16;		// vertex record stride, in 16-byte units (records end with a vec4, so stride is always 16-aligned)
	uint32_t srcRowVerts;	// feeder capture row stride, in records (one row per draw instance)
} GSGatherStripToListParams;

// Input vertices per primitive for authoritative MVKGSGatherMode 0..9.
static inline uint32_t mvkGSGatherIVP(uint32_t mode) {
	switch (mode) {
		case 7u:  return 1u;	// point list restart
		case 0u:				// line strip
		case 8u:  return 2u;	// line list restart
		case 1u:				// triangle strip
		case 2u:				// triangle fan
		case 9u:  return 3u;	// triangle list restart
		case 3u:				// line list with adjacency
		case 4u:  return 4u;	// line strip with adjacency
		case 5u:				// triangle list with adjacency
		case 6u:  return 6u;	// triangle strip with adjacency
		default:  return 3u;
	}
}

// Vulkan §21.1.9 exact 5-case triangle-strip-with-adjacency vertex mapping.
static inline uint32_t mvkTriStripAdjSrcVtx(uint32_t base, uint32_t winStart, bool isFirst, bool isLast, bool isOdd, uint32_t k) {
	if (!isOdd) {
		switch (k) {
			case 0u: return base;
			case 1u: return isFirst ? (winStart + 1u) : (base - 2u);
			case 2u: return base + 2u;
			case 3u: return isLast ? (base + 5u) : (base + 6u);
			case 4u: return base + 4u;
			default: return base + 3u;
		}
	} else {
		switch (k) {
			case 0u: return base;
			case 1u: return base + 3u;
			case 2u: return base + 4u;
			case 3u: return isLast ? (base + 5u) : (base + 6u);
			case 4u: return base + 2u;
			default: return base - 2u;
		}
	}
}

// The Vulkan spec-pinned slot order shared by VS-XFB primitive-order expansion (kept
// dedicated for cmdXfbExpandIndices so XFB separation remains intact):
// mode 0 = line strip, 1 = triangle strip, 2 = triangle fan.
static inline uint32_t stripFanSrcVtx(uint32_t mode, uint32_t prim, uint32_t k) {
	switch (mode) {
		case 0:  return prim + k;
		case 1:  return prim + (((prim & 1u) && k > 0u) ? (3u - k) : k);
		default: return (k == 2u) ? 0u : (prim + 1u + k);
	}
}

// GS non-restart gather source-vertex lookup across MVKGSGatherMode 0..9.
static inline uint32_t mvkGSGatherSrcVtx(uint32_t mode, uint32_t prim, uint32_t primCount, uint32_t k) {
	switch (mode) {
		case 0u: return prim + k;
		case 1u: return prim + (((prim & 1u) && k > 0u) ? (3u - k) : k);
		case 2u: return (k == 2u) ? 0u : (prim + 1u + k);
		case 3u: return prim * 4u + k;
		case 4u: return prim + k;
		case 5u: return prim * 6u + k;
		case 6u: return mvkTriStripAdjSrcVtx(prim * 2u, 0u, prim == 0u, (prim + 1u) == primCount, (prim & 1u) != 0u, k);
		case 7u: return prim;
		case 8u: return prim * 2u + k;
		case 9u: return prim * 3u + k;
		default: return prim + k;
	}
}

// 100% SIMD-coalesced uint4 (16 B) word gather (0 per-lane strided loops,
// 0 udiv i64). pos.x indexes output uint4 words within one instance row; pos.y indexes draw instance.
kernel void cmdDrawGSGatherStripToList(const device uint4* srcBuff [[ buffer(0) ]],
                                       device uint4* dstBuff [[ buffer(1) ]],
                                       constant GSGatherStripToListParams& params [[ buffer(2) ]],
                                       uint2 pos [[thread_position_in_grid]]) {
	uint32_t ivp = mvkGSGatherIVP(params.mode);
	uint32_t rowVerts = params.primCount * ivp;
	uint32_t rowWords = rowVerts * params.stride16;
	if (pos.x >= rowWords) { return; }
	uint32_t outSlot = pos.x / params.stride16;
	uint32_t w = pos.x - outSlot * params.stride16;
	uint32_t prim = outSlot / ivp;
	uint32_t k = outSlot - prim * ivp;
	uint32_t srcVtx = mvkGSGatherSrcVtx(params.mode, prim, params.primCount, k);
	ulong srcRec = ulong(pos.y) * ulong(params.srcRowVerts) + ulong(srcVtx);
	dstBuff[ulong(pos.y) * ulong(rowWords) + ulong(pos.x)] = srcBuff[srcRec * ulong(params.stride16) + ulong(w)];
}

typedef struct {
	uint32_t indexCount;
	uint32_t sentinel;	// the restart sentinel VALUE in this stream — NOT always the type max:
						// the uint8->uint16 conversion under the Metal private API keeps the raw
						// 0xFF sentinel (convertUint8IndicesRaw); see mvkEncodeGSRestartSanitize.
} GSSanitizeIndicesParams;

// Replaces primitive-restart sentinel indices with index 0 so the feeder's stage-in fetch never
// reads vertex attributes out of bounds (sentinel positions then produce placeholder records the
// restart-aware gather never references), and records each position's validity for the scan.
kernel void cmdDrawGSSanitizeIndices16(const device ushort* src [[ buffer(0) ]],
                                       device ushort* dst [[ buffer(1) ]],
                                       device uchar* valid [[ buffer(2) ]],
                                       constant GSSanitizeIndicesParams& params [[ buffer(3) ]],
                                       uint pos [[thread_position_in_grid]]) {
	if (pos >= params.indexCount) { return; }
	ushort v = src[pos];
	bool ok = (uint32_t(v) != params.sentinel);
	dst[pos] = ok ? v : ushort(0u);
	valid[pos] = ok ? uchar(1u) : uchar(0u);
}

kernel void cmdDrawGSSanitizeIndices32(const device uint32_t* src [[ buffer(0) ]],
                                       device uint32_t* dst [[ buffer(1) ]],
                                       device uchar* valid [[ buffer(2) ]],
                                       constant GSSanitizeIndicesParams& params [[ buffer(3) ]],
                                       uint pos [[thread_position_in_grid]]) {
	if (pos >= params.indexCount) { return; }
	uint32_t v = src[pos];
	bool ok = (v != params.sentinel);
	dst[pos] = ok ? v : 0u;
	valid[pos] = ok ? uchar(1u) : uchar(0u);
}

typedef struct {
	uint32_t indexCount;	// index positions to scan
	uint32_t mode;			// bits 0..7 = MVKGSGatherMode 0..9; bits 8..15 = gsInvocations (0/1=1); bit 16 = provLast
	uint32_t batchSize;		// mesh threadgroup size B (shapes the mesh dispatch args)
	uint32_t instanceCount;
	uint32_t gatherTGWidth;	// threadsPerThreadgroup.x the indirect gather dispatch will use
} GSRestartScanParams;

// GPU-written draw params for an emulated geometry-shader draw (16 B GSMeshDrawParamsV2).
// MUST match the synthetic params UBO emitted by GSToMeshTransform.cpp.
typedef struct {
	uint32_t primCount;			// input primitives per draw instance (unmultiplied by gsInvocations)
	uint32_t vertsPerInstance;	// list-expanded record row stride, in records
	uint32_t flags;				// bit 0 = (provokingVertexMode == MTLProvokingVertexModeLast)
	uint32_t _pad;
} GSMeshDrawParams;
static_assert(sizeof(GSMeshDrawParams) == 16, "GSMeshDrawParams must match 16 B non-restart floor");

// The threadgroup width of cmdDrawGSRestartScan and the multi-TG restart scan kernels.
// MUST match kMVKGSRestartScanTGWidth in MVKCmdDraw.mm.
#define MVK_GS_RESTART_SCAN_TG_WIDTH 256

// Uniform-flow inclusive prefix max within one simdgroup (0 TG memory, 0 bank conflicts).
static inline uint32_t mvkSimdPrefixMaxInclusive(uint32_t v, uint sgLid, uint sgSize) {
	uint32_t t;
	t = simd_shuffle_up(v, 1u);  if (sgLid >= 1u)  { v = max(v, t); }
	t = simd_shuffle_up(v, 2u);  if (sgLid >= 2u)  { v = max(v, t); }
	t = simd_shuffle_up(v, 4u);  if (sgLid >= 4u)  { v = max(v, t); }
	if (sgSize > 8u) {
		t = simd_shuffle_up(v, 8u);  if (sgLid >= 8u)  { v = max(v, t); }
	}
	if (sgSize > 16u) {
		t = simd_shuffle_up(v, 16u); if (sgLid >= 16u) { v = max(v, t); }
	}
	if (sgSize > 32u) {
		t = simd_shuffle_up(v, 32u); if (sgLid >= 32u) { v = max(v, t); }
	}
	return v;
}

// Publishes GPU-written GSMeshDrawParams and dispatchArgs[0..1] (mesh + coalesced 2D uint4 gather).
// gatherTGWidth packs threadsPerThreadgroup.x in bits 0..15 and stride16 in bits 16..31
// (stride16 == 0 defaults to 1 so cmdXfbRestartEmitIndices stays 100% compatible).
static inline void mvkGSRestartEmitOutputs(uint32_t primCount,
                                           uint32_t ivp,
                                           uint32_t gsInv,
                                           uint32_t provLastFlag,
                                           constant GSRestartScanParams& params,
                                           device GSMeshDrawParams* meshParams,
                                           device MTLDispatchThreadgroupsIndirectArguments* dispatchArgs) {
	meshParams->primCount = primCount;
	meshParams->vertsPerInstance = primCount * ivp;
	meshParams->flags = provLastFlag;
	meshParams->_pad = 0u;
	ulong totalWork = ulong(primCount) * ulong(gsInv);
	uint32_t tw32 = uint32_t(min(totalWork, ulong(0xFFFFFFFFu)));
	uint32_t bsz = max(1u, params.batchSize);
	dispatchArgs[0].threadgroupsPerGrid[0] = (tw32 / bsz) + ((tw32 % bsz) != 0u ? 1u : 0u);
	dispatchArgs[0].threadgroupsPerGrid[1] = params.instanceCount;
	dispatchArgs[0].threadgroupsPerGrid[2] = 1u;
	uint32_t gTGW = max(1u, params.gatherTGWidth & 0xFFFFu);
	uint32_t gS16 = params.gatherTGWidth >> 16u;
	if (gS16 == 0u) { gS16 = 1u; }
	ulong gw64 = ulong(primCount) * ulong(ivp) * ulong(gS16);
	uint32_t gWords = uint32_t(min(gw64, ulong(0xFFFFFFFFu)));
	uint32_t gGroupsX = (gWords > 0u && params.instanceCount > 0u)
		? ((gWords / gTGW) + ((gWords % gTGW) != 0u ? 1u : 0u)) : 0u;
	dispatchArgs[1].threadgroupsPerGrid[0] = gGroupsX;
	dispatchArgs[1].threadgroupsPerGrid[1] = (gGroupsX > 0u) ? params.instanceCount : 1u;
	dispatchArgs[1].threadgroupsPerGrid[2] = 1u;
}

// Halo-only primitive emission predicate for the 5 stride==1 core restart topologies {0, 1, 2, 4, 7}.
// Zero dependency on prior blocks' carryWin (TRIANGLE_FAN i > winStart <=> i >= 1 && valid[i - 1]).
static inline bool mvkGSRestartCoreIsPrim(uint32_t mode, uint32_t i, uint32_t n, bool v, const device uchar* valid) {
	if (!v) { return false; }
	switch (mode) {
		case 0u:  return (i + 1u < n) && (valid[i + 1u] != 0u);
		case 1u:  return (i + 2u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u);
		case 2u:  return (i >= 1u) && (valid[i - 1u] != 0u) && (i + 1u < n) && (valid[i + 1u] != 0u);
		case 4u:  return (i + 3u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u) && (valid[i + 3u] != 0u);
		case 7u:  return true;
		default:  return false;
	}
}

// General primitive emission predicate across all 10 MVKGSGatherMode values (0..9), given global winStart.
// Returns bitmask: bit 0 = isPrim, bit 1 = isLastInWin (value return -> 0 alloca in Metal AIR).
static inline uint32_t mvkGSRestartEvalPrim(uint32_t mode, uint32_t i, uint32_t n, bool v, uint32_t winStart,
                                            const device uchar* valid) {
	if (!v) { return 0u; }
	const uint32_t rel = i - winStart;
	bool isPrim = false;
	bool isLastInWin = false;
	switch (mode) {
		case 0u:  isPrim = (i + 1u < n) && (valid[i + 1u] != 0u); break;
		case 1u:  isPrim = (i + 2u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u); break;
		case 2u:  isPrim = (i + 1u < n) && (valid[i + 1u] != 0u) && (i > winStart); break;
		case 3u:  isPrim = ((rel & 3u) == 0u) && (i + 3u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u) && (valid[i + 3u] != 0u); break;
		case 4u:  isPrim = (i + 3u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u) && (valid[i + 3u] != 0u); break;
		case 5u:  isPrim = ((rel % 6u) == 0u) && (i + 5u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u) && (valid[i + 3u] != 0u) && (valid[i + 4u] != 0u) && (valid[i + 5u] != 0u); break;
		case 6u:
			isPrim = ((rel & 1u) == 0u) && (i + 5u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u) && (valid[i + 3u] != 0u) && (valid[i + 4u] != 0u) && (valid[i + 5u] != 0u);
			isLastInWin = isPrim && !((i + 7u < n) && (valid[i + 6u] != 0u) && (valid[i + 7u] != 0u));
			break;
		case 7u:  isPrim = true; break;
		case 8u:  isPrim = ((rel & 1u) == 0u) && (i + 1u < n) && (valid[i + 1u] != 0u); break;
		case 9u:  isPrim = ((rel % 3u) == 0u) && (i + 2u < n) && (valid[i + 1u] != 0u) && (valid[i + 2u] != 0u); break;
		default:  break;
	}
	return (isPrim ? 1u : 0u) | (isLastInWin ? 2u : 0u);
}

// Single-TG SIMD-prefix fast path (<= 1024 direct restart indices & VS-XFB
// restart expansion). Uses conflict-free tgWin[32]/tgSum[32] covering SIMD8/16/32/64 (0 alloca, 0 udiv i64).
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdDrawGSRestartScan(const device uchar* valid [[ buffer(0) ]],
                                 device uint2* primSrc [[ buffer(1) ]],
                                 device GSMeshDrawParams* meshParams [[ buffer(2) ]],
                                 device MTLDispatchThreadgroupsIndirectArguments* dispatchArgs [[ buffer(3) ]],
                                 constant GSRestartScanParams& params [[ buffer(4) ]],
                                 uint lid [[thread_position_in_threadgroup]],
                                 uint sgLid [[thread_index_in_simdgroup]],
                                 uint sgIdx [[simdgroup_index_in_threadgroup]],
                                 uint sgSize [[threads_per_simdgroup]],
                                 uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgWin[32];
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockWin, tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t n = params.indexCount;
	const uint32_t mode = params.mode & 0xFFu;
	const uint32_t gsInv = max(1u, (params.mode >> 8u) & 0xFFu);
	const uint32_t provLastFlag = (params.mode >> 16u) & 1u;
	const uint32_t ivp = mvkGSGatherIVP(mode);
	uint32_t carrySum = 0u;
	uint32_t carryWin = 0u;
	for (uint32_t base = 0u; base < n; base += MVK_GS_RESTART_SCAN_TG_WIDTH) {
		uint32_t i = base + lid;
		bool v = (i < n) && (valid[i] != 0u);
		uint32_t winVal = (i < n && !v) ? (i + 1u) : 0u;
		uint32_t wIncl = mvkSimdPrefixMaxInclusive(winVal, sgLid, sgSize);
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgWin[sgIdx] = wIncl; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t sVal = (sgLid < nSg) ? tgWin[sgLid] : 0u;
				uint32_t sIncl = mvkSimdPrefixMaxInclusive(sVal, sgLid, sgSize);
				uint32_t sPrev = simd_shuffle_up(sIncl, 1u);
				uint32_t sExcl = (sgLid > 0u) ? sPrev : 0u;
				if (sgLid < nSg) { tgWin[sgLid] = sExcl; }
				if (sgLid + 1u == nSg) { tgBlockWin = sIncl; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t w = tgWin[k];
				tgWin[k] = acc;
				acc = max(acc, w);
			}
			tgBlockWin = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		uint32_t sgWinBase = (sgIdx < 32u) ? tgWin[sgIdx] : 0u;
		uint32_t winStart = max(carryWin, max(wIncl, sgWinBase));
		const uint32_t evalBits = mvkGSRestartEvalPrim(mode, i, n, v, winStart, valid);
		const bool isPrim = (evalBits & 1u) != 0u;
		const bool isLastInWin = (evalBits & 2u) != 0u;
		uint32_t pVal = isPrim ? 1u : 0u;
		uint32_t pExcl = simd_prefix_exclusive_sum(pVal);
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + pVal; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t sVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
				uint32_t sExcl = simd_prefix_exclusive_sum(sVal);
				if (sgLid < nSg) { tgSum[sgLid] = sExcl; }
				if (sgLid + 1u == nSg) { tgBlockSum = sExcl + sVal; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t s = tgSum[k];
				tgSum[k] = acc;
				acc += s;
			}
			tgBlockSum = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (isPrim) {
			uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
			primSrc[carrySum + pExcl + sgSumBase] = uint2(i, winStart | (isLastInWin ? 0x80000000u : 0u));
		}
		carrySum += tgBlockSum;
		carryWin = max(carryWin, tgBlockWin);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0u) {
		mvkGSRestartEmitOutputs(carrySum, ivp, gsInv, provLastFlag, params, meshParams, dispatchArgs);
	}
}

// 3-Pass Fused Multi-TG Restart Scan Pass 1 of 3 for core stride==1
// topologies {0, 1, 2, 4, 7}. Computes BOTH exclMeta (exclLocal | isPrim<<31) AND localWinOut
// in 2 barriers total using conflict-free tgWin[32]/tgSum[32] covering SIMD8/16/32/64.
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartBlockCountAndLocalWin(const device uchar* valid [[ buffer(0) ]],
                                              device uint32_t* exclMeta [[ buffer(1) ]],
                                              device uint32_t* localWinOut [[ buffer(2) ]],
                                              device uint32_t* blockSums [[ buffer(3) ]],
                                              device uint32_t* blockWins [[ buffer(4) ]],
                                              constant GSRestartScanParams& params [[ buffer(5) ]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint lid [[thread_position_in_threadgroup]],
                                              uint sgLid [[thread_index_in_simdgroup]],
                                              uint sgIdx [[simdgroup_index_in_threadgroup]],
                                              uint sgSize [[threads_per_simdgroup]],
                                              uint sgCnt [[simdgroups_per_threadgroup]]) {
	const uint32_t n = params.indexCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	if (tgid >= numBlocks) { return; }
	threadgroup uint32_t tgWin[32];
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockWin, tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t mode = params.mode & 0xFFu;
	const uint32_t i = (tgid << 8u) + lid;
	const bool v = (i < n) && (valid[i] != 0u);
	const uint32_t winVal = (i < n && !v) ? (i + 1u) : 0u;
	const bool isPrim = mvkGSRestartCoreIsPrim(mode, i, n, v, valid);
	const uint32_t pVal = isPrim ? 1u : 0u;

	const uint32_t wIncl = mvkSimdPrefixMaxInclusive(winVal, sgLid, sgSize);
	const uint32_t pExcl = simd_prefix_exclusive_sum(pVal);
	if (sgLid == sgSize - 1u && sgIdx < 32u) {
		tgWin[sgIdx] = wIncl;
		tgSum[sgIdx] = pExcl + pVal;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (nSg <= sgSize) {
		if (sgIdx == 0u) {
			uint32_t wVal = (sgLid < nSg) ? tgWin[sgLid] : 0u;
			uint32_t wScan = mvkSimdPrefixMaxInclusive(wVal, sgLid, sgSize);
			uint32_t wPrev = simd_shuffle_up(wScan, 1u);
			uint32_t wExcl = (sgLid > 0u) ? wPrev : 0u;
			uint32_t sVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
			uint32_t sExcl = simd_prefix_exclusive_sum(sVal);
			if (sgLid < nSg) {
				tgWin[sgLid] = wExcl;
				tgSum[sgLid] = sExcl;
			}
			if (sgLid + 1u == nSg) {
				tgBlockWin = wScan;
				tgBlockSum = sExcl + sVal;
			}
		}
	} else if (lid == 0u) {
		uint32_t accW = 0u, accS = 0u;
		for (uint k = 0u; k < nSg; k++) {
			uint32_t vw = tgWin[k], vs = tgSum[k];
			tgWin[k] = accW;
			tgSum[k] = accS;
			accW = max(accW, vw);
			accS += vs;
		}
		tgBlockWin = accW;
		tgBlockSum = accS;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (i < n) {
		uint32_t sgWinBase = (sgIdx < 32u) ? tgWin[sgIdx] : 0u;
		uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
		localWinOut[i] = max(wIncl, sgWinBase);
		exclMeta[i] = (pExcl + sgSumBase) | (isPrim ? 0x80000000u : 0u);
	}
	if (lid == 0u) {
		blockSums[tgid] = tgBlockSum;
		blockWins[tgid] = tgBlockWin;
	}
}

// 3-Pass Fused Multi-TG Restart Scan Pass 2 of 3 (single-TG {1,1,1}).
// In-place exclusive prefix-sum on blockSums[] + exclusive prefix-max on blockWins[], and emits
// GSMeshDrawParams + dispatchArgs[0..1]. Loops over arbitrary numBlocks (handles > 65,536 indices).
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartFusedDualSpine(device uint32_t* blockSums [[ buffer(0) ]],
                                       device uint32_t* blockWins [[ buffer(1) ]],
                                       device GSMeshDrawParams* meshParams [[ buffer(2) ]],
                                       device MTLDispatchThreadgroupsIndirectArguments* dispatchArgs [[ buffer(3) ]],
                                       constant GSRestartScanParams& params [[ buffer(4) ]],
                                       uint lid [[thread_position_in_threadgroup]],
                                       uint sgLid [[thread_index_in_simdgroup]],
                                       uint sgIdx [[simdgroup_index_in_threadgroup]],
                                       uint sgSize [[threads_per_simdgroup]],
                                       uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgWin[32];
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockWin, tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t n = params.indexCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	const uint32_t mode = params.mode & 0xFFu;
	const uint32_t gsInv = max(1u, (params.mode >> 8u) & 0xFFu);
	const uint32_t provLastFlag = (params.mode >> 16u) & 1u;
	const uint32_t ivp = mvkGSGatherIVP(mode);
	uint32_t carrySum = 0u;
	uint32_t carryWin = 0u;
	for (uint32_t base = 0u; base < numBlocks; base += MVK_GS_RESTART_SCAN_TG_WIDTH) {
		uint32_t b = base + lid;
		uint32_t sVal = (b < numBlocks) ? blockSums[b] : 0u;
		uint32_t wVal = (b < numBlocks) ? blockWins[b] : 0u;
		uint32_t pExcl = simd_prefix_exclusive_sum(sVal);
		uint32_t wIncl = mvkSimdPrefixMaxInclusive(wVal, sgLid, sgSize);
		uint32_t wPrev = simd_shuffle_up(wIncl, 1u);
		uint32_t wLaneExcl = (sgLid > 0u) ? wPrev : 0u;
		if (sgLid == sgSize - 1u && sgIdx < 32u) {
			tgSum[sgIdx] = pExcl + sVal;
			tgWin[sgIdx] = wIncl;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t gsVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
				uint32_t gsExcl = simd_prefix_exclusive_sum(gsVal);
				uint32_t gwVal = (sgLid < nSg) ? tgWin[sgLid] : 0u;
				uint32_t gwIncl = mvkSimdPrefixMaxInclusive(gwVal, sgLid, sgSize);
				uint32_t gwPrev = simd_shuffle_up(gwIncl, 1u);
				uint32_t gwExcl = (sgLid > 0u) ? gwPrev : 0u;
				if (sgLid < nSg) {
					tgSum[sgLid] = gsExcl;
					tgWin[sgLid] = gwExcl;
				}
				if (sgLid + 1u == nSg) {
					tgBlockSum = gsExcl + gsVal;
					tgBlockWin = gwIncl;
				}
			}
		} else if (lid == 0u) {
			uint32_t accS = 0u, accW = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t vs = tgSum[k], vw = tgWin[k];
				tgSum[k] = accS;
				tgWin[k] = accW;
				accS += vs;
				accW = max(accW, vw);
			}
			tgBlockSum = accS;
			tgBlockWin = accW;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (b < numBlocks) {
			uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
			uint32_t sgWinBase = (sgIdx < 32u) ? tgWin[sgIdx] : 0u;
			blockSums[b] = carrySum + pExcl + sgSumBase;
			blockWins[b] = max(carryWin, max(wLaneExcl, sgWinBase));
		}
		carrySum += tgBlockSum;
		carryWin = max(carryWin, tgBlockWin);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0u) {
		mvkGSRestartEmitOutputs(carrySum, ivp, gsInv, provLastFlag, params, meshParams, dispatchArgs);
	}
}

// 5-Pass Modulo-Phase Multi-TG Restart Scan Pass 1 of 5 (modes {3,5,6,8,9}).
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartModWinBlock(const device uchar* valid [[ buffer(0) ]],
                                    device uint32_t* localWinOut [[ buffer(1) ]],
                                    device uint32_t* blockWins [[ buffer(2) ]],
                                    constant GSRestartScanParams& params [[ buffer(3) ]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint sgLid [[thread_index_in_simdgroup]],
                                    uint sgIdx [[simdgroup_index_in_threadgroup]],
                                    uint sgSize [[threads_per_simdgroup]],
                                    uint sgCnt [[simdgroups_per_threadgroup]]) {
	const uint32_t n = params.indexCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	if (tgid >= numBlocks) { return; }
	threadgroup uint32_t tgWin[32];
	threadgroup uint32_t tgBlockWin;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t i = (tgid << 8u) + lid;
	const bool v = (i < n) && (valid[i] != 0u);
	const uint32_t winVal = (i < n && !v) ? (i + 1u) : 0u;
	const uint32_t wIncl = mvkSimdPrefixMaxInclusive(winVal, sgLid, sgSize);
	if (sgLid == sgSize - 1u && sgIdx < 32u) { tgWin[sgIdx] = wIncl; }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (nSg <= sgSize) {
		if (sgIdx == 0u) {
			uint32_t wVal = (sgLid < nSg) ? tgWin[sgLid] : 0u;
			uint32_t wScan = mvkSimdPrefixMaxInclusive(wVal, sgLid, sgSize);
			uint32_t wPrev = simd_shuffle_up(wScan, 1u);
			uint32_t wExcl = (sgLid > 0u) ? wPrev : 0u;
			if (sgLid < nSg) { tgWin[sgLid] = wExcl; }
			if (sgLid + 1u == nSg) { tgBlockWin = wScan; }
		}
	} else if (lid == 0u) {
		uint32_t acc = 0u;
		for (uint k = 0u; k < nSg; k++) {
			uint32_t w = tgWin[k];
			tgWin[k] = acc;
			acc = max(acc, w);
		}
		tgBlockWin = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (i < n) {
		uint32_t sgWinBase = (sgIdx < 32u) ? tgWin[sgIdx] : 0u;
		localWinOut[i] = max(wIncl, sgWinBase);
	}
	if (lid == 0u) { blockWins[tgid] = tgBlockWin; }
}

// 5-Pass Modulo-Phase Multi-TG Restart Scan Pass 2 of 5 (single-TG {1,1,1}).
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartModWinSpine(device uint32_t* blockWins [[ buffer(0) ]],
                                    constant GSRestartScanParams& params [[ buffer(1) ]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint sgLid [[thread_index_in_simdgroup]],
                                    uint sgIdx [[simdgroup_index_in_threadgroup]],
                                    uint sgSize [[threads_per_simdgroup]],
                                    uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgWin[32];
	threadgroup uint32_t tgBlockWin;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t numBlocks = (params.indexCount + 255u) >> 8u;
	uint32_t carryWin = 0u;
	for (uint32_t base = 0u; base < numBlocks; base += MVK_GS_RESTART_SCAN_TG_WIDTH) {
		uint32_t b = base + lid;
		uint32_t wVal = (b < numBlocks) ? blockWins[b] : 0u;
		uint32_t wIncl = mvkSimdPrefixMaxInclusive(wVal, sgLid, sgSize);
		uint32_t wPrev = simd_shuffle_up(wIncl, 1u);
		uint32_t wLaneExcl = (sgLid > 0u) ? wPrev : 0u;
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgWin[sgIdx] = wIncl; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t gwVal = (sgLid < nSg) ? tgWin[sgLid] : 0u;
				uint32_t gwIncl = mvkSimdPrefixMaxInclusive(gwVal, sgLid, sgSize);
				uint32_t gwPrev = simd_shuffle_up(gwIncl, 1u);
				uint32_t gwExcl = (sgLid > 0u) ? gwPrev : 0u;
				if (sgLid < nSg) { tgWin[sgLid] = gwExcl; }
				if (sgLid + 1u == nSg) { tgBlockWin = gwIncl; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t w = tgWin[k];
				tgWin[k] = acc;
				acc = max(acc, w);
			}
			tgBlockWin = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (b < numBlocks) {
			uint32_t sgWinBase = (sgIdx < 32u) ? tgWin[sgIdx] : 0u;
			blockWins[b] = max(carryWin, max(wLaneExcl, sgWinBase));
		}
		carryWin = max(carryWin, tgBlockWin);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

// 5-Pass Modulo-Phase Multi-TG Restart Scan Pass 3 of 5.
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartModCountBlock(const device uchar* valid [[ buffer(0) ]],
                                      const device uint32_t* localWinOut [[ buffer(1) ]],
                                      const device uint32_t* blockWins [[ buffer(2) ]],
                                      device uint32_t* exclMeta [[ buffer(3) ]],
                                      device uint32_t* blockSums [[ buffer(4) ]],
                                      constant GSRestartScanParams& params [[ buffer(5) ]],
                                      uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint sgLid [[thread_index_in_simdgroup]],
                                      uint sgIdx [[simdgroup_index_in_threadgroup]],
                                      uint sgSize [[threads_per_simdgroup]],
                                      uint sgCnt [[simdgroups_per_threadgroup]]) {
	const uint32_t n = params.indexCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	if (tgid >= numBlocks) { return; }
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t mode = params.mode & 0xFFu;
	const uint32_t i = (tgid << 8u) + lid;
	const bool v = (i < n) && (valid[i] != 0u);
	const uint32_t globalWin = (i < n) ? max(localWinOut[i], blockWins[tgid]) : 0u;
	const uint32_t evalBits = mvkGSRestartEvalPrim(mode, i, n, v, globalWin, valid);
	const bool isPrim = (evalBits & 1u) != 0u;
	const bool isLastInWin = (evalBits & 2u) != 0u;
	const uint32_t pVal = isPrim ? 1u : 0u;
	const uint32_t pExcl = simd_prefix_exclusive_sum(pVal);
	if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + pVal; }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (nSg <= sgSize) {
		if (sgIdx == 0u) {
			uint32_t sVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
			uint32_t sExcl = simd_prefix_exclusive_sum(sVal);
			if (sgLid < nSg) { tgSum[sgLid] = sExcl; }
			if (sgLid + 1u == nSg) { tgBlockSum = sExcl + sVal; }
		}
	} else if (lid == 0u) {
		uint32_t acc = 0u;
		for (uint k = 0u; k < nSg; k++) {
			uint32_t s = tgSum[k];
			tgSum[k] = acc;
			acc += s;
		}
		tgBlockSum = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (i < n) {
		uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
		exclMeta[i] = (pExcl + sgSumBase) | (isPrim ? 0x80000000u : 0u) | (isLastInWin ? 0x40000000u : 0u);
	}
	if (lid == 0u) { blockSums[tgid] = tgBlockSum; }
}

// 5-Pass Modulo-Phase Multi-TG Restart Scan Pass 4 of 5 (single-TG {1,1,1}).
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartModSumSpine(device uint32_t* blockSums [[ buffer(0) ]],
                                    device GSMeshDrawParams* meshParams [[ buffer(1) ]],
                                    device MTLDispatchThreadgroupsIndirectArguments* dispatchArgs [[ buffer(2) ]],
                                    constant GSRestartScanParams& params [[ buffer(3) ]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint sgLid [[thread_index_in_simdgroup]],
                                    uint sgIdx [[simdgroup_index_in_threadgroup]],
                                    uint sgSize [[threads_per_simdgroup]],
                                    uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t n = params.indexCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	const uint32_t mode = params.mode & 0xFFu;
	const uint32_t gsInv = max(1u, (params.mode >> 8u) & 0xFFu);
	const uint32_t provLastFlag = (params.mode >> 16u) & 1u;
	const uint32_t ivp = mvkGSGatherIVP(mode);
	uint32_t carrySum = 0u;
	for (uint32_t base = 0u; base < numBlocks; base += MVK_GS_RESTART_SCAN_TG_WIDTH) {
		uint32_t b = base + lid;
		uint32_t sVal = (b < numBlocks) ? blockSums[b] : 0u;
		uint32_t pExcl = simd_prefix_exclusive_sum(sVal);
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + sVal; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t gsVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
				uint32_t gsExcl = simd_prefix_exclusive_sum(gsVal);
				if (sgLid < nSg) { tgSum[sgLid] = gsExcl; }
				if (sgLid + 1u == nSg) { tgBlockSum = gsExcl + gsVal; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t s = tgSum[k];
				tgSum[k] = acc;
				acc += s;
			}
			tgBlockSum = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (b < numBlocks) {
			uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
			blockSums[b] = carrySum + pExcl + sgSumBase;
		}
		carrySum += tgBlockSum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0u) {
		mvkGSRestartEmitOutputs(carrySum, ivp, gsInv, provLastFlag, params, meshParams, dispatchArgs);
	}
}

// Shared final Scatter pass for both 3-pass core and 5-pass modulo scans.
[[max_total_threads_per_threadgroup(MVK_GS_RESTART_SCAN_TG_WIDTH)]]
kernel void cmdGSRestartScatter(const device uint32_t* exclMeta [[ buffer(0) ]],
                                const device uint32_t* localWinOut [[ buffer(1) ]],
                                const device uint32_t* blockSums [[ buffer(2) ]],
                                const device uint32_t* blockWins [[ buffer(3) ]],
                                device uint2* primSrc [[ buffer(4) ]],
                                constant GSRestartScanParams& params [[ buffer(5) ]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint lid [[thread_position_in_threadgroup]]) {
	const uint32_t i = (tgid << 8u) + lid;
	if (i >= params.indexCount) { return; }
	const uint32_t meta = exclMeta[i];
	if ((meta & 0x80000000u) == 0u) { return; }
	const uint32_t globalWin = max(localWinOut[i], blockWins[tgid]);
	const uint32_t outIdx = blockSums[tgid] + (meta & 0x3FFFFFFFu);
	const uint32_t winWord = globalWin | ((meta & 0x40000000u) != 0u ? 0x80000000u : 0u);
	primSrc[outIdx] = uint2(i, winWord);
}

typedef struct {
	uint32_t mode;			// MVKGSGatherMode 0..9
	uint32_t stride16;		// vertex record stride, in 16-byte units
	uint32_t srcRowVerts;	// feeder capture row stride, in records (one row per draw instance)
	uint32_t instanceCount;
} GSGatherRestartParams;

// 100% SIMD-coalesced 2D uint4 word restart gather across all MVKGSGatherMode 0..9.
// pos.x indexes output uint4 words within one instance row; pos.y indexes draw instance.
// Dispatched indirectly off the scan/spine pass's dispatchArgs[1].
kernel void cmdDrawGSGatherRestartToList(const device uint4* srcBuff [[ buffer(0) ]],
                                         device uint4* dstBuff [[ buffer(1) ]],
                                         const device uint2* primSrc [[ buffer(2) ]],
                                         const device GSMeshDrawParams& meshParams [[ buffer(3) ]],
                                         constant GSGatherRestartParams& params [[ buffer(4) ]],
                                         uint2 pos [[thread_position_in_grid]]) {
	if (pos.y >= params.instanceCount) { return; }
	uint32_t ivp = mvkGSGatherIVP(params.mode);
	uint32_t rowVerts = meshParams.primCount * ivp;
	uint32_t rowWords = rowVerts * params.stride16;
	if (pos.x >= rowWords) { return; }
	uint32_t outVtx = pos.x / params.stride16;
	uint32_t w = pos.x - outVtx * params.stride16;
	uint32_t prim = outVtx / ivp;
	uint32_t k = outVtx - prim * ivp;
	uint2 src = primSrc[prim];
	uint32_t winStart = src.y & 0x7FFFFFFFu;
	bool isLastInWin = (src.y & 0x80000000u) != 0u;
	uint32_t srcVtx;
	switch (params.mode) {
		case 0u:
		case 3u:
		case 4u:
		case 5u:
		case 7u:
		case 8u:
		case 9u:
			srcVtx = src.x + k;
			break;
		case 1u: {
			uint32_t odd = (src.x - winStart) & 1u;
			srcVtx = src.x + ((odd != 0u && k > 0u) ? (3u - k) : k);
			break;
		}
		case 2u:
			srcVtx = (k == 2u) ? winStart : (src.x + k);
			break;
		case 6u: {
			uint32_t triIdx = (src.x - winStart) >> 1u;
			srcVtx = mvkTriStripAdjSrcVtx(src.x, winStart, triIdx == 0u, isLastInWin, (triIdx & 1u) != 0u, k);
			break;
		}
		default:
			srcVtx = src.x + k;
			break;
	}
	ulong srcRec = ulong(pos.y) * ulong(params.srcRowVerts) + ulong(srcVtx);
	dstBuff[ulong(pos.y) * ulong(rowWords) + ulong(pos.x)] = srcBuff[srcRec * ulong(params.stride16) + ulong(w)];
}

typedef struct {
	uint32_t srcStride;		// app indirect-buffer stride, in bytes
	uint32_t drawCount;
	uint32_t gatherMode;	// 0/1/2 = strip-fan gather modes, ~0u = list (no gather)
	uint32_t ivp;			// GS input vertices per primitive
	uint32_t feederTEW;		// feeder pipeline threadExecutionWidth
	uint32_t batchSize;		// mesh threadgroup size B
	uint32_t gatherTGWidth;	// threadsPerThreadgroup.x of the gather dispatch
	uint32_t stride16;		// vertex record stride, in 16-byte units
	uint32_t capRecords;	// feeder-capture record budget (rowVerts * instances is clamped to it)
	uint32_t capIndices;	// per-draw index-copy/sanitize budget (<= capRecords; == capRecords when non-indexed)
	uint32_t gsInvocations;	// GS Invocations count (1..255; 1-thread-per-(prim, inv) dispatch)
	uint32_t flags;			// bit 0 = (provokingVertexMode == MTLProvokingVertexModeLast)
} GSConvertParams;

// Per-draw GPU-side argument block for an INDIRECT emulated geometry-shader draw. The encode
// side steps through these with matching offsets — keep the member order in sync with
// MVKCmdDraw.mm's MVKGSIndirectArgs struct.
typedef struct {
	MTLStageInRegionIndirectArguments feederSI;			// feeder stage-in region
	MTLDispatchThreadgroupsIndirectArguments copyIdx;	// 1D (y=1) index copy/sanitize dispatch
	MTLDispatchThreadgroupsIndirectArguments feeder;	// 2D (y=inst) feeder (VS-as-compute) dispatch
	MTLDispatchThreadgroupsIndirectArguments mesh;		// mesh-stage draw threadgroups
	MTLDispatchThreadgroupsIndirectArguments gather;	// strip/fan gather dispatch (gather modes)
} GSIndirectArgs;

// Converts one MTLDraw[Indexed]PrimitivesIndirectArguments per draw into the dispatch
// arguments + params of the emulated-GS pipeline chain (feeder -> optional strip/fan gather ->
// mesh draw). The vertex/instance counts are GPU-side, so everything the direct path computes
// on the CPU (mvkGSFeederRowVerts, primCount by topology, dispatch sizes, the params UBO)
// is computed here instead. Counts are CLAMPED to the caller's capture budget (capRecords /
// capIndices): an absurd indirect draw degrades to fewer instances/vertices rather than writing
// past the worst-case temp buffers (never garbage). The mesh and gather params land in SEPARATE
// per-draw-strided buffers so each setBuffer bind stays on the constant-buffer offset
// alignment (a combined struct would put the gather block at +8, fine on Apple-family GPUs
// but a contract violation everywhere else).
static inline void mvkGSConvertOne(uint32_t vertexCount, uint32_t instanceCount,
                                   uint32_t firstVertex, uint32_t firstInstance,
                                   constant GSConvertParams& p,
                                   device GSIndirectArgs& args,
                                   device GSMeshDrawParams& meshParams,
                                   device GSGatherStripToListParams& gatherParams) {
	uint32_t v = min(vertexCount, min(p.capRecords, p.capIndices));
	// The feeder's capture row stride is spvStageInputSize.x — the STAGE-IN REGION width
	// ([[grid_size]]), i.e. the EXACT vertex count — NOT the TG-rounded dispatch width.
	uint32_t rowVerts = v;
	uint32_t inst = (rowVerts > 0u) ? min(instanceCount, p.capRecords / rowVerts) : 0u;
	uint32_t primCount;
	switch (p.gatherMode) {
		case 0u:  primCount = (v >= 2u) ? v - 1u : 0u; break;			// line strip
		case 1u:														// triangle strip
		case 2u:  primCount = (v >= 3u) ? v - 2u : 0u; break;			// triangle fan
		case 3u:  primCount = v / 4u; break;							// line list with adjacency
		case 4u:  primCount = (v >= 4u) ? v - 3u : 0u; break;			// line strip with adjacency
		case 5u:  primCount = v / 6u; break;							// triangle list with adjacency
		case 6u:  primCount = (v >= 6u) ? ((v - 4u) / 2u) : 0u; break;	// triangle strip with adjacency
		case 7u:  primCount = v; break;									// point list restart
		case 8u:  primCount = v / 2u; break;							// line list restart
		case 9u:  primCount = v / 3u; break;							// triangle list restart
		default:  primCount = v / p.ivp; break;							// list order (no gather)
	}
	if (inst == 0u) { primCount = 0u; }
	const bool hasGather = (p.gatherMode != ~0u);
	args.feederSI.stageInOrigin[0] = firstVertex;
	args.feederSI.stageInOrigin[1] = firstInstance;
	args.feederSI.stageInOrigin[2] = 0u;
	args.feederSI.stageInSize[0] = v;
	args.feederSI.stageInSize[1] = inst;
	args.feederSI.stageInSize[2] = 1u;
	uint32_t copyGroupsX = (v > 0u && inst > 0u) ? ((v + p.feederTEW - 1u) / p.feederTEW) : 0u;
	args.copyIdx.threadgroupsPerGrid[0] = copyGroupsX;
	args.copyIdx.threadgroupsPerGrid[1] = (copyGroupsX > 0u) ? 1u : 0u;
	args.copyIdx.threadgroupsPerGrid[2] = 1u;
	args.feeder.threadgroupsPerGrid[0] = (v + p.feederTEW - 1u) / p.feederTEW;
	args.feeder.threadgroupsPerGrid[1] = inst;
	args.feeder.threadgroupsPerGrid[2] = 1u;
	// Coalesced uint4 word gather dispatch width (1 thread per output uint4 word).
	uint32_t outWords = hasGather ? (primCount * p.ivp * p.stride16) : 0u;
	args.gather.threadgroupsPerGrid[0] = (outWords + p.gatherTGWidth - 1u) / p.gatherTGWidth;
	args.gather.threadgroupsPerGrid[1] = inst;
	args.gather.threadgroupsPerGrid[2] = 1u;
	uint32_t gsInv = max(1u, p.gsInvocations);
	ulong totalWork = ulong(primCount) * ulong(gsInv);
	uint32_t tw32 = uint32_t(min(totalWork, ulong(0xFFFFFFFFu)));
	uint32_t bsz = max(1u, p.batchSize);
	args.mesh.threadgroupsPerGrid[0] = (tw32 / bsz) + ((tw32 % bsz) != 0u ? 1u : 0u);
	args.mesh.threadgroupsPerGrid[1] = inst;
	args.mesh.threadgroupsPerGrid[2] = 1u;
	meshParams.primCount = primCount;
	meshParams.vertsPerInstance = hasGather ? (primCount * p.ivp) : rowVerts;
	meshParams.flags = p.flags & 1u;
	meshParams._pad = 0u;
	// List mode has no gather pass and the caller may alias the gather-params slot onto the
	// mesh params as scratch — writing it there would clobber vertsPerInstance.
	if (hasGather) {
		gatherParams.primCount = primCount;
		gatherParams.mode = p.gatherMode;
		gatherParams.stride16 = p.stride16;
		gatherParams.srcRowVerts = rowVerts;
	}
}

kernel void cmdDrawIndirectGSConvertBuffers(const device char* srcBuff [[ buffer(0) ]],
                                            device GSIndirectArgs* argsBuff [[ buffer(1) ]],
                                            device char* meshParamsBuff [[ buffer(2) ]],
                                            constant GSConvertParams& p [[ buffer(3) ]],
                                            constant uint32_t& paramsStride [[ buffer(4) ]],
                                            device char* gatherParamsBuff [[ buffer(5) ]],
                                            uint idx [[thread_position_in_grid]]) {
	if (idx >= p.drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(p.srcStride));
	device auto& meshParams = *reinterpret_cast<device GSMeshDrawParams*>(meshParamsBuff + ulong(idx) * ulong(paramsStride));
	device auto& gatherParams = *reinterpret_cast<device GSGatherStripToListParams*>(gatherParamsBuff + ulong(idx) * ulong(paramsStride));
	mvkGSConvertOne(src.vertexCount, src.instanceCount, src.vertexStart, src.baseInstance,
	                p, argsBuff[idx], meshParams, gatherParams);
}

// INDEXED variant of cmdDrawIndirectGSConvertBuffers (vkCmdDrawIndexedIndirect + GS). The only
// differences from the non-indexed kernel: the source is MTLDrawIndexedPrimitivesIndirectArguments
// and the feeder's stage-in ORIGIN comes from baseVertex, NOT indexStart. The app's firstIndex
// (indexStart) is applied GPU-side by the index-copy pass (cmdDrawGSCopyIndex*Buffer) that writes
// the draw's index range to a fresh buffer at position 0; the indexed feeder then reads that copy
// from position 0 and adds baseVertex as the vertex-fetch base — exactly the direct indexed path's
// MTLRegionMake2D(_vertexOffset, _firstInstance, _indexCount, _instanceCount). indexCount takes
// vertexCount's role. Restart-enabled indexed indirect GS draws route to the dedicated
// cmdDrawGSCopySanitizeIndex* + cmdDrawIndexedIndirectGSConvertBuffersRestart path below.
kernel void cmdDrawIndexedIndirectGSConvertBuffers(const device char* srcBuff [[ buffer(0) ]],
                                                   device GSIndirectArgs* argsBuff [[ buffer(1) ]],
                                                   device char* meshParamsBuff [[ buffer(2) ]],
                                                   constant GSConvertParams& p [[ buffer(3) ]],
                                                   constant uint32_t& paramsStride [[ buffer(4) ]],
                                                   device char* gatherParamsBuff [[ buffer(5) ]],
                                                   uint idx [[thread_position_in_grid]]) {
	if (idx >= p.drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawIndexedPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(p.srcStride));
	device auto& meshParams = *reinterpret_cast<device GSMeshDrawParams*>(meshParamsBuff + ulong(idx) * ulong(paramsStride));
	device auto& gatherParams = *reinterpret_cast<device GSGatherStripToListParams*>(gatherParamsBuff + ulong(idx) * ulong(paramsStride));
	mvkGSConvertOne(src.indexCount, src.instanceCount, uint32_t(src.baseVertex), src.baseInstance,
	                p, argsBuff[idx], meshParams, gatherParams);
}

// Copies one draw's index range [indexStart, indexStart+indexCount) into a fresh buffer at
// position 0 for a vkCmdDrawIndexedIndirect + GS draw's feeder — Metal cannot GPU-offset a bound
// index buffer, and the app's firstIndex (indexStart) is GPU-side. The copy is bounds-guarded on
// both dst capacity (min(indexCount, capIndices)) and bound src length (srcIndexCount), and
// dispatched via the 1D (y=1) copyIdx indirect args.
typedef struct {
	uint32_t capIndices;	// right-sized index-copy dst budget
	uint32_t srcIndexCount;	// total indices in the bound app index buffer from ibb.offset
} GSCopyIndexParams;

kernel void cmdDrawGSCopyIndex16Buffer(const device ushort* src [[ buffer(0) ]],
                                       device ushort* dst [[ buffer(1) ]],
                                       const device MTLDrawIndexedPrimitivesIndirectArguments& params [[ buffer(2) ]],
                                       constant GSCopyIndexParams& cp [[ buffer(3) ]],
                                       uint i [[thread_position_in_grid]]) {
	if (i >= min(params.indexCount, cp.capIndices)) { return; }
	ulong srcIdx = ulong(params.indexStart) + ulong(i);
	dst[i] = (srcIdx < ulong(cp.srcIndexCount)) ? src[srcIdx] : ushort(0u);
}

kernel void cmdDrawGSCopyIndex32Buffer(const device uint32_t* src [[ buffer(0) ]],
                                       device uint32_t* dst [[ buffer(1) ]],
                                       const device MTLDrawIndexedPrimitivesIndirectArguments& params [[ buffer(2) ]],
                                       constant GSCopyIndexParams& cp [[ buffer(3) ]],
                                       uint i [[thread_position_in_grid]]) {
	if (i >= min(params.indexCount, cp.capIndices)) { return; }
	ulong srcIdx = ulong(params.indexStart) + ulong(i);
	dst[i] = (srcIdx < ulong(cp.srcIndexCount)) ? src[srcIdx] : 0u;
}

// GPU-side divisor-0 (MTLStepFunctionConstant) firstInstance gather for indirect GS.
// Reads each draw's GPU firstInstance directly from the indirect buffer (including MTLStorageModePrivate),
// bounds-checks against remaining vertex-buffer length (zero-filling on OOB), and packs one
// 16-byte-aligned element per draw into dstScratch[drawIdx * slotStride].
typedef struct {
	uint32_t drawCount;
	uint32_t indirectStride;      // byte stride between indirect commands
	uint32_t firstInstByteOffset; // 12 for VkDrawIndirectCommand, 16 for VkDrawIndexedIndirectCommand
	uint32_t elemStride;          // vertex binding stride in bytes (indexes firstInstance)
	uint32_t copyBytes;           // bytes to copy per draw: max(elemStride, maxAttrEnd)
	uint32_t slotStride;          // 16-byte-aligned per-draw slot stride in dstScratch (>= copyBytes)
	uint32_t srcAlignMask;        // low 2 bits of bound srcVB base offset (0 when 4B-aligned)
	uint32_t _pad;
	ulong    vbRemLength;         // remaining valid bytes from bound vb.offset + translationOffset
} GSGatherZeroDivParams;

kernel void cmdDrawIndirectGSGatherZeroDivisor(const device uchar* indBuff [[ buffer(0) ]],
                                               const device uchar* srcVB [[ buffer(1) ]],
                                               device uchar* dstScratch [[ buffer(2) ]],
                                               constant GSGatherZeroDivParams& p [[ buffer(3) ]],
                                               uint drawIdx [[thread_position_in_grid]]) {
	if (drawIdx >= p.drawCount) { return; }
	uint32_t firstInst = *reinterpret_cast<const device uint32_t*>(
		indBuff + ulong(drawIdx) * ulong(p.indirectStride) + ulong(p.firstInstByteOffset));
	ulong srcByteOff = ulong(firstInst) * ulong(p.elemStride);
	ulong dstByteOff = ulong(drawIdx) * ulong(p.slotStride);
	ulong avail = (srcByteOff < p.vbRemLength) ? (p.vbRemLength - srcByteOff) : 0ul;
	uint32_t nCopy = uint32_t(min(ulong(p.copyBytes), avail));
	uint32_t b = 0u;
	if (((srcByteOff | ulong(nCopy) | ulong(p.srcAlignMask)) & 3ul) == 0ul) {
		const device uint32_t* srcW = reinterpret_cast<const device uint32_t*>(srcVB + srcByteOff);
		device uint32_t* dstW = reinterpret_cast<device uint32_t*>(dstScratch + dstByteOff);
		uint32_t nWords = nCopy >> 2u;
		for (uint32_t w = 0u; w < nWords; w++) { dstW[w] = srcW[w]; }
		b = nCopy;
	} else {
		for (; b < nCopy; b++) { dstScratch[dstByteOff + ulong(b)] = srcVB[srcByteOff + ulong(b)]; }
	}
	for (; b < p.slotStride; b++) { dstScratch[dstByteOff + ulong(b)] = uchar(0u); }
}

// --- Restart-enabled vkCmdDrawIndexedIndirect + GS (GPU sanitize + segmented scan) ---------------
// The restart path folds the index copy AND the sanitize into one pass (cmdDrawGSCopySanitizeIndex*),
// then reuses the existing restart scan (cmdDrawGSRestartScan) + restart gather
// (cmdDrawGSGatherRestartToList), fed the GPU-side indexCount/instanceCount via GPU-written params
// (the restart convert kernel writes them) instead of setBytes.

typedef struct {
	uint32_t capIndices;	// right-sized copy+sanitize dst budget
	uint32_t sentinel;		// the restart sentinel VALUE in this stream (see mvkEncodeGSRestartSanitize)
	uint32_t srcIndexCount;	// total indices in the bound app index buffer from ibb.offset
} GSCopySanitizeParams;

// Copy + sanitize in one pass for a restart-enabled vkCmdDrawIndexedIndirect + GS draw: reads the
// app index buffer at the GPU-side firstIndex (indexStart), writes the sanitized value (restart
// sentinel -> 0, so the feeder's stage-in fetch never reads vertex attributes out of bounds) into
// a fresh buffer at position 0, and records each position's validity for the scan. Bounds-guarded
// on both min(indexCount, capIndices) and srcIndexCount, dispatched via 1D (y=1) copyIdx args.
kernel void cmdDrawGSCopySanitizeIndex16Buffer(const device ushort* src [[ buffer(0) ]],
                                               device ushort* dst [[ buffer(1) ]],
                                               device uchar* valid [[ buffer(2) ]],
                                               const device MTLDrawIndexedPrimitivesIndirectArguments& params [[ buffer(3) ]],
                                               constant GSCopySanitizeParams& cp [[ buffer(4) ]],
                                               uint i [[thread_position_in_grid]]) {
	if (i >= min(params.indexCount, cp.capIndices)) { return; }
	ulong srcIdx = ulong(params.indexStart) + ulong(i);
	if (srcIdx >= ulong(cp.srcIndexCount)) {
		dst[i] = ushort(0u);
		valid[i] = uchar(0u);
		return;
	}
	ushort v = src[srcIdx];
	bool ok = (uint32_t(v) != cp.sentinel);
	dst[i] = ok ? v : ushort(0u);
	valid[i] = ok ? uchar(1u) : uchar(0u);
}

kernel void cmdDrawGSCopySanitizeIndex32Buffer(const device uint32_t* src [[ buffer(0) ]],
                                               device uint32_t* dst [[ buffer(1) ]],
                                               device uchar* valid [[ buffer(2) ]],
                                               const device MTLDrawIndexedPrimitivesIndirectArguments& params [[ buffer(3) ]],
                                               constant GSCopySanitizeParams& cp [[ buffer(4) ]],
                                               uint i [[thread_position_in_grid]]) {
	if (i >= min(params.indexCount, cp.capIndices)) { return; }
	ulong srcIdx = ulong(params.indexStart) + ulong(i);
	if (srcIdx >= ulong(cp.srcIndexCount)) {
		dst[i] = 0u;
		valid[i] = uchar(0u);
		return;
	}
	uint32_t v = src[srcIdx];
	bool ok = (v != cp.sentinel);
	dst[i] = ok ? v : 0u;
	valid[i] = ok ? uchar(1u) : uchar(0u);
}

// Per-draw GPU-side argument block for restart-enabled indexed-indirect GS.
// First 3 fields match GSIndirectArgs offsets identically (0, 24, 36).
typedef struct {
	MTLStageInRegionIndirectArguments        feederSI;
	MTLDispatchThreadgroupsIndirectArguments copyIdx;
	MTLDispatchThreadgroupsIndirectArguments feeder;
	MTLDispatchThreadgroupsIndirectArguments scanBlocksArgs;
	MTLDispatchThreadgroupsIndirectArguments meshAndGather[2];
} GSRestartIndirectArgsV2;

// Restart variant of the indexed-indirect convert kernel ( V2). Writes feeder stage-in +
// copyIdx/feeder/scanBlocksArgs plus GSRestartScanParams (@2, with stride16 packed in gatherTGWidth>>16)
// and GSGatherRestartParams (@5). Spine writes meshAndGather[0..1] + GSMeshDrawParams.
kernel void cmdDrawIndexedIndirectGSConvertBuffersRestart(const device char* srcBuff [[ buffer(0) ]],
                                                          device GSRestartIndirectArgsV2* argsBuff [[ buffer(1) ]],
                                                          device char* scanParamsBuff [[ buffer(2) ]],
                                                          constant GSConvertParams& p [[ buffer(3) ]],
                                                          constant uint32_t& paramsStride [[ buffer(4) ]],
                                                          device char* gatherParamsBuff [[ buffer(5) ]],
                                                          uint idx [[thread_position_in_grid]]) {
	if (idx >= p.drawCount) { return; }
	const device auto& src = *reinterpret_cast<const device MTLDrawIndexedPrimitivesIndirectArguments*>(srcBuff + ulong(idx) * ulong(p.srcStride));
	uint32_t v = min(src.indexCount, min(p.capRecords, p.capIndices));
	uint32_t inst = (v > 0u) ? min(src.instanceCount, p.capRecords / v) : 0u;
	if (inst == 0u) { v = 0u; }
	device auto& args = argsBuff[idx];
	args.feederSI.stageInOrigin[0] = uint32_t(src.baseVertex);
	args.feederSI.stageInOrigin[1] = src.baseInstance;
	args.feederSI.stageInOrigin[2] = 0u;
	args.feederSI.stageInSize[0] = v;
	args.feederSI.stageInSize[1] = inst;
	args.feederSI.stageInSize[2] = 1u;
	uint32_t copyGroupsX = (v > 0u && inst > 0u) ? ((v + p.feederTEW - 1u) / p.feederTEW) : 0u;
	args.copyIdx.threadgroupsPerGrid[0] = copyGroupsX;
	args.copyIdx.threadgroupsPerGrid[1] = (copyGroupsX > 0u) ? 1u : 0u;
	args.copyIdx.threadgroupsPerGrid[2] = 1u;
	args.feeder.threadgroupsPerGrid[0] = (v + p.feederTEW - 1u) / p.feederTEW;
	args.feeder.threadgroupsPerGrid[1] = inst;
	args.feeder.threadgroupsPerGrid[2] = 1u;
	uint32_t scanBlocks = (v > 0u) ? ((v + 255u) >> 8u) : 0u;
	args.scanBlocksArgs.threadgroupsPerGrid[0] = scanBlocks;
	args.scanBlocksArgs.threadgroupsPerGrid[1] = (scanBlocks > 0u) ? 1u : 0u;
	args.scanBlocksArgs.threadgroupsPerGrid[2] = 1u;
	// The spine writes meshAndGather[0..1]; leave them zero here.
	args.meshAndGather[0].threadgroupsPerGrid[0] = 0u; args.meshAndGather[0].threadgroupsPerGrid[1] = 0u; args.meshAndGather[0].threadgroupsPerGrid[2] = 0u;
	args.meshAndGather[1].threadgroupsPerGrid[0] = 0u; args.meshAndGather[1].threadgroupsPerGrid[1] = 0u; args.meshAndGather[1].threadgroupsPerGrid[2] = 0u;
	device auto& sp = *reinterpret_cast<device GSRestartScanParams*>(scanParamsBuff + ulong(idx) * ulong(paramsStride));
	sp.indexCount = v;
	sp.mode = (p.gatherMode & 0xFFu) | (clamp(p.gsInvocations, 1u, 255u) << 8u) | ((p.flags & 1u) << 16u);
	sp.batchSize = p.batchSize;
	sp.instanceCount = inst;
	sp.gatherTGWidth = (p.gatherTGWidth & 0xFFFFu) | ((p.stride16 & 0xFFFFu) << 16u);
	device auto& gp = *reinterpret_cast<device GSGatherRestartParams*>(gatherParamsBuff + ulong(idx) * ulong(paramsStride));
	gp.mode = p.gatherMode;
	gp.stride16 = p.stride16;
	gp.srcRowVerts = v;
	gp.instanceCount = inst;
}

typedef struct {
	uint32_t capacity[4];		// per-buffer capture capacity in bytes, measured from the bound offset
	uint32_t drawBytes[4];		// bytes this draw captures to each buffer (pre-clamped to capacity)
	uint32_t activeMask;		// bit b: a capture buffer is bound at xfb buffer b
	uint32_t loadCounterMask;	// bit b: ADD counter b's value into the running total (resume, once per Begin)
	uint32_t stride[4];			// per-buffer capture stride in bytes (bytes per captured vertex)
	uint32_t queryVertsPerPrim;	// vertices per assembled primitive ON THE QUERY'S STREAM; 0 = no stream query
	uint32_t queryDrawVerts;	// this draw's per-instance vertex count on the query's stream
	uint32_t queryInstanceCount;
	uint32_t queryStream;		// Transform feedback: the active stream query's vertex stream
	uint32_t bufferStream[4];	// Transform feedback: the stream captured to each buffer (0 for VS capture)
} XfbBuildParams;

// Transform feedback slice 3b: builds the capture-parameter block an xfb-capturing vertex shader consumes
// (the ulong[8] ABI documented on CompilerMSL::Options::capture_xfb_outputs) out of the per-buffer
// running byte counters, and advances those counters past this draw. Runs single-threaded: it is
// pure bookkeeping over at most 4 buffers.
//
// The running counters live GPU-side precisely because a resumed capture's start offset does
// (vkCmdBeginTransformFeedbackEXT's counter buffers), so the CPU cannot fold it in while encoding.
// Counter buffers absent from this Begin are bound as ALIASED PLACEHOLDERS (Metal still requires
// every argument bound); loadCounterMask guards every read, so a placeholder is never dereferenced.
//
// Vulkan's counter values are 32-bit, so a capture offset is inherently a uint32; the arithmetic
// widens to ulong only so that a start+drawBytes sum cannot wrap before it is clamped.
//
// Tier B stream queries: while a VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT query is active
// (queryVertsPerPrim != 0), this same dispatch accumulates the draw's primitive statistics into
// queryStats = {primitivesWritten, primitivesNeeded}: it already computes exactly how many bytes
// each buffer accepts, and it runs once per capture draw in GPU order, so no atomics are needed.
// A vertex counts as written only if it fit EVERY captured-to buffer (the min below); primitives
// assemble per instance, so a partially-captured draw splits into full instance rows + a leftover.
// When no query is active queryStats aliases the running counters, guarded by queryVertsPerPrim.
kernel void cmdXfbBuildParams(device ulong* xfbParams [[ buffer(0) ]],
                              device uint32_t* running [[ buffer(1) ]],
                              const device uint32_t* counter0 [[ buffer(2) ]],
                              const device uint32_t* counter1 [[ buffer(3) ]],
                              const device uint32_t* counter2 [[ buffer(4) ]],
                              const device uint32_t* counter3 [[ buffer(5) ]],
                              constant XfbBuildParams& p [[ buffer(6) ]],
                              device ulong* queryStats [[ buffer(7) ]],
                              uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	const device uint32_t* counters[4] = { counter0, counter1, counter2, counter3 };
	ulong writtenVerts = ~0ul;
	bool queryHasBuffer = false;	// some captured-to buffer belongs to the query's stream
	for (uint32_t b = 0u; b < 4u; b++) {
		ulong start = ulong(running[b]);
		if (p.loadCounterMask & (1u << b)) { start += ulong(counters[b][0]); }
		if (p.activeMask & (1u << b)) {
			// A bound buffer's window bounds both where this draw starts and how far it may run.
			ulong cap = ulong(p.capacity[b]);
			start = min(start, cap);
			xfbParams[b] = start;
			xfbParams[4u + b] = cap;
			ulong end = min(start + ulong(p.drawBytes[b]), cap);
			running[b] = uint32_t(end);
			// Whole vertices this buffer accepts from this draw; the shader's own guard stores
			// exactly this many, so flooring here matches what actually lands in memory. Only the
			// query stream's buffers bound the query statistics (a multi-stream GS partitions
			// the buffers by stream; VS capture and single-stream GS report stream 0 everywhere,
			// keeping the original all-buffers min).
			if (p.stride[b] != 0u && p.bufferStream[b] == p.queryStream) {
				writtenVerts = min(writtenVerts, (end - start) / ulong(p.stride[b]));
				queryHasBuffer = true;
			}
		} else {
			// Nothing is captured to b, so the shader binds neither its pointer nor its params.
			// Carry any resume counter through unclamped: End must store back what Begin loaded.
			xfbParams[b] = 0ul;
			xfbParams[4u + b] = 0ul;
			running[b] = uint32_t(min(start, ulong(0xFFFFFFFFu)));
		}
	}
	if (p.queryVertsPerPrim != 0u) {
		ulong drawVerts = ulong(p.queryDrawVerts);
		ulong vertsPerPrim = ulong(p.queryVertsPerPrim);
		ulong primsPerInstance = drawVerts / vertsPerPrim;
		// A stream that emits but has NO captured-to buffer writes nothing anywhere: its written
		// count is 0, not the un-min'd seed (needed when filtering by stream).
		if ( !queryHasBuffer ) { writtenVerts = 0ul; }
		writtenVerts = min(writtenVerts, drawVerts * ulong(p.queryInstanceCount));
		ulong fullInstances = (drawVerts != 0ul) ? (writtenVerts / drawVerts) : 0ul;
		ulong leftoverVerts = (drawVerts != 0ul) ? (writtenVerts % drawVerts) : 0ul;
		queryStats[0] += fullInstances * primsPerInstance + leftoverVerts / vertsPerPrim;
		queryStats[1] += primsPerInstance * ulong(p.queryInstanceCount);
	}
}

// Transform feedback slice 3b: stores the running capture byte counters back to the counter buffers of
// vkCmdEndTransformFeedbackEXT, so a later Begin can resume the capture where this one stopped (and
// tier B's vkCmdDrawIndirectByteCountEXT can turn the byte count into draw arguments). Counter
// buffers absent from this End are bound as ALIASED PLACEHOLDERS that storeMask guards, exactly as
// in cmdXfbBuildParams — here the guard matters more, since an unguarded store would corrupt them.
kernel void cmdXfbStoreCounters(const device uint32_t* running [[ buffer(0) ]],
                                device uint32_t* counter0 [[ buffer(1) ]],
                                device uint32_t* counter1 [[ buffer(2) ]],
                                device uint32_t* counter2 [[ buffer(3) ]],
                                device uint32_t* counter3 [[ buffer(4) ]],
                                constant uint32_t& storeMask [[ buffer(5) ]],
                                uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	device uint32_t* counters[4] = { counter0, counter1, counter2, counter3 };
	for (uint32_t b = 0u; b < 4u; b++) {
		if (storeMask & (1u << b)) { counters[b][0] = running[b]; }
	}
}

// --- Transform feedback: dynamic-emit geometry-shader transform feedback --------------------
// A dynamic-emit GS's capture-record placement is data-dependent, so the mesh stage writes its
// records DENSELY per thread into a worst-case SCRATCH buffer (the capture bindings are
// redirected there with a whole-scratch params window) plus one emitted-primitive count per
// thread. After the draw, this pair packs the capture gapless in primitive order: the scan
// turns the counts into exclusive per-thread primitive bases (stream order = instance-major
// thread order, preserving Vulkan's capture order), advances the running byte counters by the
// clamped totals, accumulates the stream-query statistics, and writes the compaction pass's
// indirect dispatch args; the compaction copies each real record from its thread's scratch
// region to its dense position in the REAL capture buffers, whole-primitive window-clamped.

typedef struct {
	uint32_t threadCount;		// live mesh threads = primCount * instanceCount (counts[] length)
	uint32_t vertsPerPrim;		// K: capture records per emitted primitive
	uint32_t stride[4];			// per-buffer capture stride in bytes (0 = not captured to)
	uint32_t queryActive;		// 1 = accumulate {written, needed} into queryStats
	uint32_t compactTGWidth;	// threadsPerThreadgroup.x of the indirect compact dispatch
	uint32_t wcRecsPerThread;	// worst-case REAL records per thread (excludes the scratch prim slot)
} XfbGSDynScanParams;

// The threadgroup width of cmdXfbGSDynScan. MUST match kMVKXfbGSDynScanTGWidth in MVKCmdDraw.mm
// (the scan is dispatched as exactly one threadgroup of this width).
#define MVK_XFB_GS_DYN_SCAN_TG_WIDTH 256

// Shared post-scan finalize for both single-TG cmdXfbGSDynScan and multi-TG cmdXfbGSDynSpine:
// writes excl[n] = totalPrims, advances 32-bit running counters without udiv i64, updates stream
// queryStats, and sizes compactArgs from ACTUAL emitted vertices (0 TGs when totalPrims == 0).
static inline void mvkXfbGSDynFinalize(uint32_t totalPrims,
                                       device uint32_t* excl,
                                       const device ulong* xfbParams,
                                       device uint32_t* running,
                                       device ulong* queryStats,
                                       device MTLDispatchThreadgroupsIndirectArguments* compactArgs,
                                       constant XfbGSDynScanParams& p) {
	excl[p.threadCount] = totalPrims;
	uint32_t minWritten = totalPrims;
	for (uint32_t b = 0u; b < 4u; b++) {
		uint32_t st = p.stride[b];
		if (!st) { continue; }
		ulong start = xfbParams[b];
		ulong cap   = xfbParams[4u + b];
		uint32_t rem32 = (cap > start) ? uint32_t(min(cap - start, ulong(0xFFFFFFFFu))) : 0u;
		uint32_t primBytes = p.vertsPerPrim * st;
		uint32_t fit = (primBytes != 0u) ? (rem32 / primBytes) : 0u;
		uint32_t written = min(totalPrims, fit);
		running[b] = uint32_t(start + ulong(written) * ulong(primBytes));
		minWritten = min(minWritten, written);
	}
	if (p.queryActive != 0u) {
		queryStats[0] += ulong(minWritten);
		queryStats[1] += ulong(totalPrims);
	}
	ulong totVerts64 = ulong(totalPrims) * ulong(p.vertsPerPrim);
	uint32_t totVerts = uint32_t(min(totVerts64, ulong(0xFFFFFFFFu)));
	uint32_t cTGW = max(1u, p.compactTGWidth);
	compactArgs->threadgroupsPerGrid[0] = (totVerts > 0u) ? ((totVerts / cTGW) + ((totVerts % cTGW) != 0u ? 1u : 0u)) : 0u;
	compactArgs->threadgroupsPerGrid[1] = 1u;
	compactArgs->threadgroupsPerGrid[2] = 1u;
}

// Single-TG SIMD-prefix fast path (<= 1024 threads) for dynamic GS-XFB.
// Writes excl[0..n] (incl. totalPrims at excl[n]) using 32 B conflict-free tgSum[8] (0 alloca, 0 udiv i64).
[[max_total_threads_per_threadgroup(MVK_XFB_GS_DYN_SCAN_TG_WIDTH)]]
kernel void cmdXfbGSDynScan(const device uint32_t* counts [[ buffer(0) ]],
                            device uint32_t* excl [[ buffer(1) ]],
                            const device ulong* xfbParams [[ buffer(2) ]],
                            device uint32_t* running [[ buffer(3) ]],
                            device ulong* queryStats [[ buffer(4) ]],
                            device MTLDispatchThreadgroupsIndirectArguments* compactArgs [[ buffer(5) ]],
                            constant XfbGSDynScanParams& p [[ buffer(6) ]],
                            uint lid [[thread_position_in_threadgroup]],
                            uint sgLid [[thread_index_in_simdgroup]],
                            uint sgIdx [[simdgroup_index_in_threadgroup]],
                            uint sgSize [[threads_per_simdgroup]],
                            uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t n = p.threadCount;
	uint32_t carry = 0u;
	for (uint32_t base = 0u; base < n; base += MVK_XFB_GS_DYN_SCAN_TG_WIDTH) {
		uint32_t i = base + lid;
		uint32_t v = (i < n) ? counts[i] : 0u;
		uint32_t pExcl = simd_prefix_exclusive_sum(v);
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + v; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t sVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
				uint32_t sExcl = simd_prefix_exclusive_sum(sVal);
				if (sgLid < nSg) { tgSum[sgLid] = sExcl; }
				if (sgLid + 1u == nSg) { tgBlockSum = sExcl + sVal; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t s = tgSum[k];
				tgSum[k] = acc;
				acc += s;
			}
			tgBlockSum = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (i < n) {
			uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
			excl[i] = carry + pExcl + sgSumBase;
		}
		carry += tgBlockSum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0u) {
		mvkXfbGSDynFinalize(carry, excl, xfbParams, running, queryStats, compactArgs, p);
	}
}

// Multi-TG dynamic GS-XFB scan Pass 1 of 3 (block-local SIMD exclusive sum).
[[max_total_threads_per_threadgroup(MVK_XFB_GS_DYN_SCAN_TG_WIDTH)]]
kernel void cmdXfbGSDynBlockScan(const device uint32_t* counts [[ buffer(0) ]],
                                 device uint32_t* excl [[ buffer(1) ]],
                                 device uint32_t* blockSums [[ buffer(2) ]],
                                 constant XfbGSDynScanParams& p [[ buffer(3) ]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]],
                                 uint sgLid [[thread_index_in_simdgroup]],
                                 uint sgIdx [[simdgroup_index_in_threadgroup]],
                                 uint sgSize [[threads_per_simdgroup]],
                                 uint sgCnt [[simdgroups_per_threadgroup]]) {
	const uint32_t n = p.threadCount;
	const uint32_t numBlocks = (n + 255u) >> 8u;
	if (tgid >= numBlocks) { return; }
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t i = (tgid << 8u) + lid;
	const uint32_t v = (i < n) ? counts[i] : 0u;
	const uint32_t pExcl = simd_prefix_exclusive_sum(v);
	if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + v; }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (nSg <= sgSize) {
		if (sgIdx == 0u) {
			uint32_t sVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
			uint32_t sExcl = simd_prefix_exclusive_sum(sVal);
			if (sgLid < nSg) { tgSum[sgLid] = sExcl; }
			if (sgLid + 1u == nSg) { tgBlockSum = sExcl + sVal; }
		}
	} else if (lid == 0u) {
		uint32_t acc = 0u;
		for (uint k = 0u; k < nSg; k++) {
			uint32_t s = tgSum[k];
			tgSum[k] = acc;
			acc += s;
		}
		tgBlockSum = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (i < n) {
		uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
		excl[i] = pExcl + sgSumBase;
	}
	if (lid == 0u) { blockSums[tgid] = tgBlockSum; }
}

// Multi-TG dynamic GS-XFB scan Pass 2 of 3 (single-TG {1,1,1} spine + finalize).
[[max_total_threads_per_threadgroup(MVK_XFB_GS_DYN_SCAN_TG_WIDTH)]]
kernel void cmdXfbGSDynSpine(device uint32_t* blockSums [[ buffer(0) ]],
                             device uint32_t* excl [[ buffer(1) ]],
                             const device ulong* xfbParams [[ buffer(2) ]],
                             device uint32_t* running [[ buffer(3) ]],
                             device ulong* queryStats [[ buffer(4) ]],
                             device MTLDispatchThreadgroupsIndirectArguments* compactArgs [[ buffer(5) ]],
                             constant XfbGSDynScanParams& p [[ buffer(6) ]],
                             uint lid [[thread_position_in_threadgroup]],
                             uint sgLid [[thread_index_in_simdgroup]],
                             uint sgIdx [[simdgroup_index_in_threadgroup]],
                             uint sgSize [[threads_per_simdgroup]],
                             uint sgCnt [[simdgroups_per_threadgroup]]) {
	threadgroup uint32_t tgSum[32];
	threadgroup uint32_t tgBlockSum;
	const uint nSg = min(sgCnt, 32u);
	const uint32_t numBlocks = (p.threadCount + 255u) >> 8u;
	uint32_t carry = 0u;
	for (uint32_t base = 0u; base < numBlocks; base += MVK_XFB_GS_DYN_SCAN_TG_WIDTH) {
		uint32_t b = base + lid;
		uint32_t sVal = (b < numBlocks) ? blockSums[b] : 0u;
		uint32_t pExcl = simd_prefix_exclusive_sum(sVal);
		if (sgLid == sgSize - 1u && sgIdx < 32u) { tgSum[sgIdx] = pExcl + sVal; }
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (nSg <= sgSize) {
			if (sgIdx == 0u) {
				uint32_t gsVal = (sgLid < nSg) ? tgSum[sgLid] : 0u;
				uint32_t gsExcl = simd_prefix_exclusive_sum(gsVal);
				if (sgLid < nSg) { tgSum[sgLid] = gsExcl; }
				if (sgLid + 1u == nSg) { tgBlockSum = gsExcl + gsVal; }
			}
		} else if (lid == 0u) {
			uint32_t acc = 0u;
			for (uint k = 0u; k < nSg; k++) {
				uint32_t s = tgSum[k];
				tgSum[k] = acc;
				acc += s;
			}
			tgBlockSum = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (b < numBlocks) {
			uint32_t sgSumBase = (sgIdx < 32u) ? tgSum[sgIdx] : 0u;
			blockSums[b] = carry + pExcl + sgSumBase;
		}
		carry += tgBlockSum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0u) {
		mvkXfbGSDynFinalize(carry, excl, xfbParams, running, queryStats, compactArgs, p);
	}
}

// Multi-TG dynamic GS-XFB scan Pass 3 of 3 (add block offsets).
[[max_total_threads_per_threadgroup(MVK_XFB_GS_DYN_SCAN_TG_WIDTH)]]
kernel void cmdXfbGSDynAddBlockOffsets(device uint32_t* excl [[ buffer(0) ]],
                                       const device uint32_t* blockSums [[ buffer(1) ]],
                                       constant XfbGSDynScanParams& p [[ buffer(2) ]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint lid [[thread_position_in_threadgroup]]) {
	const uint32_t i = (tgid << 8u) + lid;
	if (i >= p.threadCount) { return; }
	excl[i] += blockSums[tgid];
}

typedef struct {
	uint32_t threadCount;			// live mesh threads (counts[]/excl[] length; excl[] has threadCount+1 entries)
	uint32_t vertsPerPrim;			// K
	uint32_t wcRecsPerThread;		// worst-case REAL records per thread (maxP * K)
	uint32_t recsPerThreadRegion;	// scratch region stride in records (maxP * K)
	uint32_t stride[4];				// per-buffer capture stride in bytes (0 = not captured to)
} XfbGSDynCompactParams;

// GPU-indirect actual-count dynamic GS-XFB compaction.
// Dispatches 1 thread per ACTUALLY emitted output vertex (0 TGs when totalEmittedPrims == 0),
// binary-searching excl[0..threadCount] to land on the unique thread t with counts[t] > 0
// satisfying excl[t] <= globalPrim < excl[t + 1] (zero wasted lanes across empty threads).
kernel void cmdXfbGSDynCompactActual(const device uint32_t* scratch0 [[ buffer(0) ]],
                                     const device uint32_t* scratch1 [[ buffer(1) ]],
                                     const device uint32_t* scratch2 [[ buffer(2) ]],
                                     const device uint32_t* scratch3 [[ buffer(3) ]],
                                     device uint32_t* real0 [[ buffer(4) ]],
                                     device uint32_t* real1 [[ buffer(5) ]],
                                     device uint32_t* real2 [[ buffer(6) ]],
                                     device uint32_t* real3 [[ buffer(7) ]],
                                     const device uint32_t* excl [[ buffer(8) ]],
                                     const device uint32_t* counts [[ buffer(9) ]],
                                     const device ulong* xfbParams [[ buffer(10) ]],
                                     constant XfbGSDynCompactParams& p [[ buffer(11) ]],
                                     uint pos [[thread_position_in_grid]]) {
	(void)counts;
	const uint32_t n = p.threadCount;
	if (n == 0u || p.vertsPerPrim == 0u) { return; }
	const uint32_t totalPrims = excl[n];
	const uint32_t totVerts = totalPrims * p.vertsPerPrim;
	if (pos >= totVerts) { return; }
	const uint32_t globalPrim = pos / p.vertsPerPrim;
	const uint32_t vInPrim = pos - globalPrim * p.vertsPerPrim;
	uint32_t lo = 0u, hi = n;
	while (lo + 1u < hi) {
		uint32_t mid = lo + ((hi - lo) >> 1u);
		if (excl[mid] <= globalPrim) { lo = mid; } else { hi = mid; }
	}
	const uint32_t t = lo;
	const uint32_t localPrim = globalPrim - excl[t];
	const uint32_t r = localPrim * p.vertsPerPrim + vInPrim;
	if (r >= p.wcRecsPerThread) { return; }
	const uint32_t srcRec = t * p.recsPerThreadRegion + r;
	const uint32_t dstPrim = globalPrim;
	const uint32_t dstRec = pos;
	for (uint32_t b = 0u; b < 4u; b++) {
		uint32_t stride = p.stride[b];
		if (!stride) { continue; }
		ulong start = xfbParams[b];
		ulong cap   = xfbParams[4u + b];
		ulong primEnd = start + ulong(dstPrim + 1u) * ulong(p.vertsPerPrim) * ulong(stride);
		if (primEnd > cap) { continue; }
		const device uint32_t* srcB = (b == 0u) ? scratch0 : (b == 1u) ? scratch1 : (b == 2u) ? scratch2 : scratch3;
		device uint32_t* dstB = (b == 0u) ? real0 : (b == 1u) ? real1 : (b == 2u) ? real2 : real3;
		if (((stride | uint32_t(start)) & 3u) == 0u) {
			uint32_t words = stride >> 2u;
			ulong srcW = ulong(srcRec) * ulong(words);
			ulong dstW = (start >> 2u) + ulong(dstRec) * ulong(words);
			for (uint32_t w = 0u; w < words; w++) { dstB[dstW + ulong(w)] = srcB[srcW + ulong(w)]; }
		} else {
			const device ushort* srcH = reinterpret_cast<const device ushort*>(srcB);
			device ushort* dstH = reinterpret_cast<device ushort*>(dstB);
			uint32_t halfWords = stride >> 1u;
			ulong srcOff = ulong(srcRec) * ulong(halfWords);
			ulong dstOff = (start >> 1u) + ulong(dstRec) * ulong(halfWords);
			for (uint32_t h = 0u; h < halfWords; h++) { dstH[dstOff + ulong(h)] = srcH[srcOff + ulong(h)]; }
		}
	}
}

typedef struct {
	uint32_t primCount;
	uint32_t mode;			// 0 = line strip, 1 = triangle strip, 2 = triangle fan (MVKGSGatherMode)
	uint32_t srcIndexed;	// 1 = compose through the app's bound index stream
	uint32_t srcIndex32;	// 1 = 32-bit app indices (else 16-bit)
	uint32_t srcIndexBase;	// element offset of the draw's first index within the bound stream
} XfbExpandIndicesParams;

// Transform feedback tier B: builds the synthesized uint32 index buffer that expands a strip/fan draw
// into primitive-assembly order, so the INDEXED capture dispatch writes one transform-feedback
// record per assembled-primitive vertex (Vulkan captures vertices as primitive assembly repeats
// them, which for strips/fans is NOT the input vertex order). The per-primitive slot orders are
// stripFanSrcVtx's — the SAME shared mapping cmdDrawGSGatherStripToList assembles with, so the
// capture stream and the raster/GS stream can never disagree. An indexed draw composes through
// the app's index stream here, so the capture dispatch consumes only the synthesized uint32
// stream; a non-indexed draw binds a placeholder that srcIndexed keeps unread. Restart is
// rejected upstream — a sentinel is never a valid element.
kernel void cmdXfbExpandIndices(device uint32_t* dst [[ buffer(0) ]],
                                const device uchar* srcIdxRaw [[ buffer(1) ]],
                                constant XfbExpandIndicesParams& p [[ buffer(2) ]],
                                uint pos [[thread_position_in_grid]]) {
	uint32_t ivp = p.mode == 0u ? 2u : 3u;
	uint32_t outCount = p.primCount * ivp;
	if (pos >= outCount) { return; }
	uint32_t prim = pos / ivp;
	uint32_t k = pos - prim * ivp;
	uint32_t v = stripFanSrcVtx(p.mode, prim, k);
	if (p.srcIndexed) {
		ulong elem = ulong(p.srcIndexBase) + ulong(v);
		v = p.srcIndex32 ? reinterpret_cast<const device uint32_t*>(srcIdxRaw)[elem]
		                 : uint32_t(reinterpret_cast<const device ushort*>(srcIdxRaw)[elem]);
	}
	dst[pos] = v;
}

typedef struct {
	uint32_t counterOffset;		// byte offset subtracted from the counter value before the divide
	uint32_t vertexStride;		// bytes per captured vertex (the divisor)
	uint32_t instanceCount;
	uint32_t firstInstance;
} XfbByteCountDrawParams;

// Transform feedback tier B: turns a captured transform-feedback byte count (in a counter buffer, written
// by a prior vkCmdEndTransformFeedbackEXT store-back) into a draw-primitives indirect-args block for
// vkCmdDrawIndirectByteCountEXT (D3D DrawAuto). The vertex count is
// (counterValue - counterOffset) / vertexStride, floored at 0. `counter` points at the byte count
// itself (its buffer offset is applied CPU-side), and vertexStride is guaranteed nonzero by the API.
kernel void cmdDrawIndirectByteCountConvert(const device uint32_t* counter [[ buffer(0) ]],
                                            device MTLDrawPrimitivesIndirectArguments* args [[ buffer(1) ]],
                                            constant XfbByteCountDrawParams& p [[ buffer(2) ]],
                                            uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	uint32_t bytes = counter[0];
	uint32_t avail = (bytes > p.counterOffset) ? (bytes - p.counterOffset) : 0u;
	args->vertexCount = (p.vertexStride != 0u) ? (avail / p.vertexStride) : 0u;
	args->instanceCount = p.instanceCount;
	args->vertexStart = 0u;
	args->baseInstance = p.firstInstance;
}

typedef struct {
	uint32_t counterOffset;		// byte offset subtracted from the counter value before the divide
	uint32_t vertexStride;		// bytes per drawn vertex (the divisor)
	uint32_t instanceCount;
	uint32_t firstInstance;
	uint32_t budgetVerts;		// per-instance vertex clamp for the CAPTURE dispatch (temp-buffer/window budget)
	uint32_t threadExecWidth;	// the capture pipeline's threadgroup width (dispatch group math)
} XfbByteCountCaptureParams;

// Transform feedback: cmdXfbBuildParams' sibling for a CAPTURING vkCmdDrawIndirectByteCountEXT draw
// (the dEQP backward_dependency shape: a resumed capture whose second draw's vertex count IS the
// stored counter). The draw's vertex count exists only GPU-side, so this dispatch derives it from
// the app counter, emits the capture dispatch's indirect args (stage-in region + threadgroups,
// clamped to the encode-time budget — out-of-window vertices store nothing, so the clamp is
// unobservable), and then performs cmdXfbBuildParams' own bookkeeping verbatim with
// drawBytes = capVerts * instances * stride computed here (ulong math, window-clamped by the same
// min-against-capacity). p.drawBytes and p.queryDrawVerts arrive as 0: both are GPU-derived.
kernel void cmdXfbByteCountBuildParams(device ulong* xfbParams [[ buffer(0) ]],
                                       device uint32_t* running [[ buffer(1) ]],
                                       const device uint32_t* counter0 [[ buffer(2) ]],
                                       const device uint32_t* counter1 [[ buffer(3) ]],
                                       const device uint32_t* counter2 [[ buffer(4) ]],
                                       const device uint32_t* counter3 [[ buffer(5) ]],
                                       constant XfbBuildParams& p [[ buffer(6) ]],
                                       device ulong* queryStats [[ buffer(7) ]],
                                       const device uint32_t* drawCounter [[ buffer(8) ]],
                                       device uint32_t* capArgs [[ buffer(9) ]],
                                       constant XfbByteCountCaptureParams& bc [[ buffer(10) ]],
                                       uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	uint32_t bytes = drawCounter[0];
	uint32_t avail = (bytes > bc.counterOffset) ? (bytes - bc.counterOffset) : 0u;
	uint32_t verts = (bc.vertexStride != 0u) ? (avail / bc.vertexStride) : 0u;
	uint32_t capVerts = min(verts, bc.budgetVerts);
	// MTLStageInRegionIndirectArguments {origin[3], size[3]} then MTLDispatchThreadgroupsIndirectArguments.
	capArgs[0] = 0u;        capArgs[1] = bc.firstInstance;  capArgs[2] = 0u;
	capArgs[3] = capVerts;  capArgs[4] = bc.instanceCount;  capArgs[5] = 1u;
	capArgs[6] = (bc.threadExecWidth != 0u) ? ((capVerts + bc.threadExecWidth - 1u) / bc.threadExecWidth) : 0u;
	capArgs[7] = bc.instanceCount;
	capArgs[8] = 1u;
	const device uint32_t* counters[4] = { counter0, counter1, counter2, counter3 };
	ulong writtenVerts = ~0ul;
	bool queryHasBuffer = false;
	for (uint32_t b = 0u; b < 4u; b++) {
		ulong start = ulong(running[b]);
		if (p.loadCounterMask & (1u << b)) { start += ulong(counters[b][0]); }
		if (p.activeMask & (1u << b)) {
			ulong cap = ulong(p.capacity[b]);
			start = min(start, cap);
			xfbParams[b] = start;
			xfbParams[4u + b] = cap;
			ulong drawBytes = ulong(capVerts) * ulong(bc.instanceCount) * ulong(p.stride[b]);
			ulong end = min(start + drawBytes, cap);
			running[b] = uint32_t(end);
			if (p.stride[b] != 0u && p.bufferStream[b] == p.queryStream) {
				writtenVerts = min(writtenVerts, (end - start) / ulong(p.stride[b]));
				queryHasBuffer = true;
			}
		} else {
			xfbParams[b] = 0ul;
			xfbParams[4u + b] = 0ul;
			running[b] = uint32_t(min(start, ulong(0xFFFFFFFFu)));
		}
	}
	if (p.queryVertsPerPrim != 0u) {
		ulong drawVerts = ulong(capVerts);	// GPU-derived; the CPU could not fill queryDrawVerts
		ulong vertsPerPrim = ulong(p.queryVertsPerPrim);
		ulong primsPerInstance = drawVerts / vertsPerPrim;
		if ( !queryHasBuffer ) { writtenVerts = 0ul; }
		writtenVerts = min(writtenVerts, drawVerts * ulong(p.queryInstanceCount));
		ulong fullInstances = (drawVerts != 0ul) ? (writtenVerts / drawVerts) : 0ul;
		ulong leftoverVerts = (drawVerts != 0ul) ? (writtenVerts % drawVerts) : 0ul;
		queryStats[0] += fullInstances * primsPerInstance + leftoverVerts / vertsPerPrim;
		queryStats[1] += primsPerInstance * ulong(p.queryInstanceCount);
	}
}

typedef struct {
	uint32_t argBase;			// uint index of this draw's VkDrawIndirectCommand in drawArgs
	uint32_t budgetRecs;		// total capture-record budget (bounds capVerts * capInsts)
	uint32_t threadExecWidth;	// the capture pipeline's threadgroup width (dispatch group math)
} XfbIndirectCaptureParams;

// Transform feedback: cmdXfbByteCountBuildParams' general-indirect sibling — a capturing
// vkCmdDrawIndirect(/Count) draw on a plain xfb pipeline, whose per-draw
// {vertexCount, instanceCount, firstVertex, firstInstance} exist only GPU-side. Reads the draw's
// VkDrawIndirectCommand, emits the capture dispatch's indirect args (stage-in region carries the
// draw's own origin so gl_VertexIndex/gl_InstanceIndex match the raster draw; sizes clamped to the
// encode-time record budget — out-of-window vertices store nothing, so the clamp is unobservable),
// then performs cmdXfbBuildParams' bookkeeping with drawBytes = capVerts * capInsts * stride.
// A zeroed argument block (an indirect-count draw past *countBuffer) yields 0-sized dispatch args
// and 0 drawBytes: a GPU-encoded no-op. Unlike the ByteCount kernel the instance count is
// GPU-side, so the record budget splits between the two dims here: capInsts first, then
// capVerts = budget / capInsts (floor — the product may never exceed the capture buffer).
// Query statistics: "needed" counts the draw's UNCLAMPED primitives (the direct path's
// queryDrawVerts semantics — overflow must report needed > written); the written split uses the
// per-instance record count the dispatch actually stores (capVerts).
kernel void cmdXfbIndirectBuildParams(device ulong* xfbParams [[ buffer(0) ]],
                                      device uint32_t* running [[ buffer(1) ]],
                                      const device uint32_t* counter0 [[ buffer(2) ]],
                                      const device uint32_t* counter1 [[ buffer(3) ]],
                                      const device uint32_t* counter2 [[ buffer(4) ]],
                                      const device uint32_t* counter3 [[ buffer(5) ]],
                                      constant XfbBuildParams& p [[ buffer(6) ]],
                                      device ulong* queryStats [[ buffer(7) ]],
                                      const device uint32_t* drawArgs [[ buffer(8) ]],
                                      device uint32_t* capArgs [[ buffer(9) ]],
                                      constant XfbIndirectCaptureParams& ic [[ buffer(10) ]],
                                      uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	uint32_t verts     = drawArgs[ulong(ic.argBase) + 0ul];
	uint32_t insts     = drawArgs[ulong(ic.argBase) + 1ul];
	uint32_t firstVtx  = drawArgs[ulong(ic.argBase) + 2ul];
	uint32_t firstInst = drawArgs[ulong(ic.argBase) + 3ul];
	uint32_t capInsts = min(insts, ic.budgetRecs);
	uint32_t capVerts = (capInsts != 0u) ? min(verts, ic.budgetRecs / capInsts) : 0u;
	// MTLStageInRegionIndirectArguments {origin[3], size[3]} then MTLDispatchThreadgroupsIndirectArguments.
	capArgs[0] = firstVtx;  capArgs[1] = firstInst; capArgs[2] = 0u;
	capArgs[3] = capVerts;  capArgs[4] = capInsts;  capArgs[5] = 1u;
	capArgs[6] = (ic.threadExecWidth != 0u) ? ((capVerts + ic.threadExecWidth - 1u) / ic.threadExecWidth) : 0u;
	capArgs[7] = capInsts;
	capArgs[8] = 1u;
	const device uint32_t* counters[4] = { counter0, counter1, counter2, counter3 };
	ulong writtenVerts = ~0ul;
	bool queryHasBuffer = false;
	for (uint32_t b = 0u; b < 4u; b++) {
		ulong start = ulong(running[b]);
		if (p.loadCounterMask & (1u << b)) { start += ulong(counters[b][0]); }
		if (p.activeMask & (1u << b)) {
			ulong cap = ulong(p.capacity[b]);
			start = min(start, cap);
			xfbParams[b] = start;
			xfbParams[4u + b] = cap;
			ulong drawBytes = ulong(capVerts) * ulong(capInsts) * ulong(p.stride[b]);
			ulong end = min(start + drawBytes, cap);
			running[b] = uint32_t(end);
			if (p.stride[b] != 0u && p.bufferStream[b] == p.queryStream) {
				writtenVerts = min(writtenVerts, (end - start) / ulong(p.stride[b]));
				queryHasBuffer = true;
			}
		} else {
			xfbParams[b] = 0ul;
			xfbParams[4u + b] = 0ul;
			running[b] = uint32_t(min(start, ulong(0xFFFFFFFFu)));
		}
	}
	if (p.queryVertsPerPrim != 0u) {
		ulong storedVertsPerInst = ulong(capVerts);	// records each dispatched instance stores
		ulong vertsPerPrim = ulong(p.queryVertsPerPrim);
		if ( !queryHasBuffer ) { writtenVerts = 0ul; }
		writtenVerts = min(writtenVerts, storedVertsPerInst * ulong(capInsts));
		ulong fullInstances = (storedVertsPerInst != 0ul) ? (writtenVerts / storedVertsPerInst) : 0ul;
		ulong leftoverVerts = (storedVertsPerInst != 0ul) ? (writtenVerts % storedVertsPerInst) : 0ul;
		queryStats[0] += fullInstances * (storedVertsPerInst / vertsPerPrim) + leftoverVerts / vertsPerPrim;
		queryStats[1] += (ulong(verts) / vertsPerPrim) * ulong(insts);
	}
}

typedef struct {
	uint32_t mode;			// 0 = line strip, 1 = triangle strip (MVKGSGatherMode; fans keep the reject)
	uint32_t srcIndex32;	// 1 = 32-bit app indices (else 16-bit)
	uint32_t srcIndexBase;	// element offset of the draw's first index within the bound stream
} XfbRestartEmitParams;

// Transform feedback: pass 2 of the restart-aware strip xfb capture — expands the app's index
// stream to cut-aware primitive-assembly order. primSrc[] and the primitive count come from
// cmdDrawGSRestartScan (pass 1, shared with the GS restart gather): primSrc[prim] =
// {firstSlotPos, windowStartPos} in stream order, so the dense output preserves Vulkan's capture
// order. Each thread fills one output slot with the APP INDEX VALUE at its assembled position
// (the indexed capture dispatch consumes the result as a synthesized uint32 stream, exactly like
// cmdXfbExpandIndices' output); the strip winding parity counts WITHIN the cut window — assembly
// restarts at each cut, so the even/odd swap rule does too. Thread 0 also publishes the expanded
// vertex count into the synthesized VkDrawIndirectCommand block the capture build kernel reads
// (the CPU pre-fills the other three fields AND a zero count, so a stream with no surviving
// primitives — a dispatch of zero threadgroups where thread 0 never runs — stays a GPU no-op).
kernel void cmdXfbRestartEmitIndices(const device uint2* primSrc [[ buffer(0) ]],
                                     const device uint32_t* scanCounts [[ buffer(1) ]],
                                     const device uchar* srcIdxRaw [[ buffer(2) ]],
                                     device uint32_t* dst [[ buffer(3) ]],
                                     device uint32_t* drawArgs [[ buffer(4) ]],
                                     constant XfbRestartEmitParams& p [[ buffer(5) ]],
                                     uint pos [[thread_position_in_grid]]) {
	uint32_t primCount = scanCounts[0];		// GSMeshDrawParams.primCount
	uint32_t ivp = (p.mode == 0u) ? 2u : 3u;
	if (pos == 0u) { drawArgs[0] = primCount * ivp; }
	uint32_t prim = pos / ivp;
	if (prim >= primCount) { return; }
	uint32_t k = pos - prim * ivp;
	uint2 ps = primSrc[prim];
	uint32_t rel = ps.x - ps.y;				// primitive ordinal within its cut window
	uint32_t slot = ps.x + (((p.mode == 1u) && (rel & 1u) && k > 0u) ? (3u - k) : k);
	ulong elem = ulong(p.srcIndexBase) + ulong(slot);
	dst[pos] = p.srcIndex32 ? reinterpret_cast<const device uint32_t*>(srcIdxRaw)[elem]
	                        : uint32_t(reinterpret_cast<const device ushort*>(srcIdxRaw)[elem]);
}

// GPU-driven GS transform-feedback parameter/counter/query builder for both
// indirect GS-XFB and restart-enabled GS-XFB (static-emit and dynamic-emit). Reads the exact
// GPU-computed primCount (from GSMeshDrawParams) and instanceCount (from meshArgs.y):
// - Static-emit (isDynamic == 0): builds xfbParams [start, cap], advances running[] by whole
//   primitives that fit, and updates optional stream queryStats.
// - Dynamic-emit (isDynamic != 0): loads any resume beginCounters into running[], snapshots
//   xfbParams [start, cap] without advancing running[] (cmdXfbGSDynScan advances post-draw),
//   and patches word 0 (threadCount) of dynScanParams & dynCompactParams.
typedef struct {
	uint32_t capacity[4];
	uint32_t stride[4];
	uint32_t recsPerInputPrim[4];
	uint32_t vertsPerOutPrim[4];
	uint32_t bufferStream[4];
	uint32_t activeMask;
	uint32_t loadCounterMask;
	uint32_t queryVertsPerPrim;
	uint32_t queryRecsPerInputPrim;
	uint32_t queryStream;
	uint32_t isDynamic;
	uint32_t gsInvocations;
	uint32_t maxDynThreads;
} XfbGSIndirectParams;

static inline uint32_t mvkXfbSelectCounter(uint32_t b,
                                           const device uint32_t* c0,
                                           const device uint32_t* c1,
                                           const device uint32_t* c2,
                                           const device uint32_t* c3) {
	return (b == 0u) ? c0[0] : (b == 1u) ? c1[0] : (b == 2u) ? c2[0] : c3[0];
}

kernel void cmdXfbGSIndirectBuildParams(device ulong* xfbParams [[ buffer(0) ]],
                                        device uint32_t* running [[ buffer(1) ]],
                                        const device uint32_t* counter0 [[ buffer(2) ]],
                                        const device uint32_t* counter1 [[ buffer(3) ]],
                                        const device uint32_t* counter2 [[ buffer(4) ]],
                                        const device uint32_t* counter3 [[ buffer(5) ]],
                                        constant XfbGSIndirectParams& p [[ buffer(6) ]],
                                        device ulong* queryStats [[ buffer(7) ]],
                                        const device GSMeshDrawParams& meshParams [[ buffer(8) ]],
                                        const device MTLDispatchThreadgroupsIndirectArguments& meshArgs [[ buffer(9) ]],
                                        device uint32_t* dynScanParams [[ buffer(10) ]],
                                        device uint32_t* dynCompactParams [[ buffer(11) ]],
                                        uint pos [[thread_position_in_grid]]) {
	if (pos != 0u) { return; }
	uint32_t primCount = meshParams.primCount;
	uint32_t insts = meshArgs.threadgroupsPerGrid[1];
	if (p.isDynamic != 0u) {
		for (uint32_t b = 0u; b < 4u; b++) {
			ulong start = ulong(running[b]);
			if (p.loadCounterMask & (1u << b)) {
				start += ulong(mvkXfbSelectCounter(b, counter0, counter1, counter2, counter3));
			}
			if (p.activeMask & (1u << b)) {
				ulong cap = ulong(p.capacity[b]);
				start = min(start, cap);
				xfbParams[b] = start;
				xfbParams[4u + b] = cap;
				running[b] = uint32_t(start);
			} else {
				xfbParams[b] = 0ul;
				xfbParams[4u + b] = 0ul;
				running[b] = uint32_t(min(start, ulong(0xFFFFFFFFu)));
			}
		}
		uint32_t dynThreads = uint32_t(min(ulong(primCount) * ulong(max(1u, p.gsInvocations)) * ulong(insts), ulong(p.maxDynThreads)));
		dynScanParams[0] = dynThreads;
		dynCompactParams[0] = dynThreads;
		return;
	}
	ulong writtenVerts = ~0ul;
	bool queryHasBuffer = false;
	for (uint32_t b = 0u; b < 4u; b++) {
		ulong start = ulong(running[b]);
		if (p.loadCounterMask & (1u << b)) {
			start += ulong(mvkXfbSelectCounter(b, counter0, counter1, counter2, counter3));
		}
		if (p.activeMask & (1u << b)) {
			uint32_t cap32 = p.capacity[b];
			uint32_t start32 = uint32_t(min(start, ulong(cap32)));
			xfbParams[b] = ulong(start32);
			xfbParams[4u + b] = ulong(cap32);
			uint32_t stride32 = p.stride[b];
			uint32_t vpp32 = max(1u, p.vertsPerOutPrim[b]);
			uint32_t rem32 = cap32 - start32;
			ulong primBytes64 = ulong(vpp32) * ulong(stride32);
			uint32_t fitPrims = (primBytes64 != 0ul && primBytes64 <= ulong(rem32)) ? (rem32 / uint32_t(primBytes64)) : 0u;
			ulong totalRecs = ulong(primCount) * ulong(p.recsPerInputPrim[b]) * ulong(insts);
			ulong fitRecs = ulong(fitPrims) * ulong(vpp32);
			ulong written = min(totalRecs, fitRecs);
			running[b] = uint32_t(ulong(start32) + written * ulong(stride32));
			if (stride32 != 0u && p.bufferStream[b] == p.queryStream) {
				writtenVerts = min(writtenVerts, written);
				queryHasBuffer = true;
			}
		} else {
			xfbParams[b] = 0ul;
			xfbParams[4u + b] = 0ul;
			running[b] = uint32_t(min(start, ulong(0xFFFFFFFFu)));
		}
	}
	if (p.queryVertsPerPrim != 0u) {
		uint32_t vpp = p.queryVertsPerPrim;
		uint32_t primsPerInPrim = p.queryRecsPerInputPrim / vpp;
		ulong primsPerInstance = ulong(primCount) * ulong(primsPerInPrim);
		ulong drawVerts = ulong(primCount) * ulong(p.queryRecsPerInputPrim);
		if (!queryHasBuffer) { writtenVerts = 0ul; }
		writtenVerts = min(writtenVerts, drawVerts * ulong(insts));
		uint32_t wv32 = uint32_t(min(writtenVerts, ulong(0xFFFFFFFFu)));
		ulong writtenPrims = 0ul;
		if (drawVerts != 0ul) {
			if (ulong(wv32) < drawVerts) {
				writtenPrims = ulong(wv32 / vpp);
			} else {
				uint32_t dv32 = uint32_t(drawVerts);
				uint32_t fullInsts = wv32 / dv32;
				uint32_t remVerts = wv32 - fullInsts * dv32;
				writtenPrims = ulong(fullInsts) * primsPerInstance + ulong(remVerts / vpp);
			}
		}
		queryStats[0] += writtenPrims;
		queryStats[1] += primsPerInstance * ulong(insts);
	}
}

#if __METAL_VERSION__ >= 300
// Mesh shader slab dispatch: object stub of the mesh-only slab-companion PSO. Metal drops any
// directly-dispatched (or single-spawned) mesh grid whose TOTAL threadgroup count reaches
// maxTotalThreadgroupsPerMeshGrid (2^20; the limit is EXCLUSIVE — exactly 2^20 already drops),
// but the cap is per SPAWNED grid, so each of up to 8 one-thread object threadgroups slices the
// app's full grid along its largest dimension into <= (2^20 - 1)-threadgroup slabs, spawns its
// slab, and passes {slabOrigin, fullGrid} for the mesh-side builtin remap
// (spirv-cross Options::mesh_slab_dispatch). Threadgroups past the needed slab count spawn
// (0,0,0), which Metal tolerates — that lets the INDIRECT route dispatch a fixed 8 object TGs
// while reading the app's VkDrawMeshTasksIndirectCommandEXT straight from GPU memory. Legal
// grids (total <= 2^22, the advertised maxMeshWorkGroupTotalCount) need at most 5 slabs.
// fullGrid is device + packed (12 B): the indirect route binds the app buffer at the per-draw
// arg offset, where exactly 12 bytes may remain before the buffer end — a uint3 load could
// fetch 16 bytes and cross it. Slab math mirrored CPU-side by mvkMeshSlabCount (MVKCmdDraw.mm);
// Verified end to end for mesh-only companion slab dispatches.
struct MVKMeshSlabPayload {
	uint32_t ox, oy, oz;	// slab origin, in threadgroups, on the app's full grid
	uint32_t gx, gy, gz;	// the app's full grid
};

[[object]] void mvkMeshSlabObjectStub(const device packed_uint3& fullGrid [[ buffer(0) ]],
                                      object_data MVKMeshSlabPayload& sp [[ payload ]],
                                      mesh_grid_properties mgp,
                                      uint tgIdx [[threadgroup_position_in_grid]]) {
	// Clamp per-axis to 65535 before product so (0x10000000, 0x10000000, 0x100) cannot
	// overflow ulong to 0 and single-axis >65535 grids stay inside Metal's envelope (0 udiv i64).
	uint3 g = min(uint3(fullGrid.x, fullGrid.y, fullGrid.z), uint3(65535u));
	uint D, d, extent, slabs;
	bool overCap;
	mvkComputeMeshSlabExtent(g, D, d, extent, slabs, overCap);
	uint start = tgIdx * extent;
	if (D == 0u || start >= D) {
		mgp.set_threadgroups_per_grid(uint3(0u, 0u, 0u));
		return;
	}
	uint3 spawn = g;
	spawn[d] = min(extent, D - start);
	sp.ox = (d == 0u) ? start : 0u;
	sp.oy = (d == 1u) ? start : 0u;
	sp.oz = (d == 2u) ? start : 0u;
	sp.gx = g.x; sp.gy = g.y; sp.gz = g.z;
	mgp.set_threadgroups_per_grid(spawn);
}

// Buffer-free one-thread object stub for mesh-only ICBs (`inheritBuffers = YES`,
// `maxTotalThreadgroupsPerMeshGrid = 1`). Each object threadgroup spawns a single (1,1,1)
// mesh threadgroup and passes (tgPos, fullGrid) in MVKMeshSlabPayload so mesh-only indirect
// grids >= 2^20 (e.g. 1024x1024x1) never hit AGX's silent mesh-grid drop cliff while
// preserving gl_WorkGroupID / gl_NumWorkGroups bit-identically.
[[object]] void mvkMeshICBObjectStub(object_data MVKMeshSlabPayload& sp [[ payload ]],
                                     mesh_grid_properties mgp,
                                     uint3 tgPos [[threadgroup_position_in_grid]],
                                     uint3 fullGrid [[threadgroups_per_grid]]) {
	sp.ox = tgPos.x;
	sp.oy = tgPos.y;
	sp.oz = tgPos.z;
	sp.gx = fullGrid.x;
	sp.gy = fullGrid.y;
	sp.gz = fullGrid.z;
	mgp.set_threadgroups_per_grid(uint3(1u, 1u, 1u));
}
#endif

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
