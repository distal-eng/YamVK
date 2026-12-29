/*
 * MVKCommandResourceFactory.mm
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
#include "MVKCommandResourceFactory.h"
#include "MVKCommandPipelineStateFactoryShaderSource.h"
#include "MVKImage.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include "MVKBuffer.h"
#include "MVKTestKnobs.h"

static bool mvkOccupancyTestUntrackedScratchPools() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] { return mvkTestKnobOn(getenv("MVK_OCCUPANCY_TEST_UNTRACKED_SCRATCH_POOLS")); }();
	return on;
#else
	return false;
#endif
}
#include "NSString+MoltenVK.h"
#include "MTLRenderPipelineDescriptor+MoltenVK.h"
#include <dlfcn.h>
#include <mach-o/getsect.h>

using namespace std;


#pragma mark -
#pragma mark MVKCommandResourceFactory

id<MTLRenderPipelineState> MVKCommandResourceFactory::newCmdBlitImageMTLRenderPipelineState(MVKRPSKeyBlitImg& blitKey,
																							MVKVulkanAPIDeviceObject* owner) {
	bool isLayeredBlit = blitKey.dstSampleCount > 1 ? getMetalFeatures().multisampleLayeredRendering : getMetalFeatures().layeredRendering;
	id<MTLFunction> vtxFunc = newFunctionNamed(isLayeredBlit ? "vtxCmdBlitImageLayered" : "vtxCmdBlitImage");	// temp retain
	id<MTLFunction> fragFunc = newBlitFragFunction(blitKey);													// temp retain
    MTLRenderPipelineDescriptor* plDesc = [MTLRenderPipelineDescriptor new];									// temp retain
	owner->setMetalObjectLabel(plDesc, @"vkCmdBlitImage");

	plDesc.rasterSampleCount = blitKey.dstSampleCount;
	if (isLayeredBlit) {
		plDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	}

	if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT))) {
		plDesc.depthAttachmentPixelFormat = blitKey.getDstMTLPixelFormat();
	}
	if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
		plDesc.stencilAttachmentPixelFormat = blitKey.getDstMTLPixelFormat();
	}
	if (!mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
		plDesc.colorAttachments[0].pixelFormat = blitKey.getDstMTLPixelFormat();
	}

    MTLVertexDescriptor* vtxDesc = plDesc.vertexDescriptor;

    // Vertex attribute descriptors
    MTLVertexAttributeDescriptorArray* vaDescArray = vtxDesc.attributes;
    MTLVertexAttributeDescriptor* vaDesc;
    NSUInteger vtxBuffIdx = _device->getMetalBufferIndexForVertexAttributeBinding(kMVKVertexContentBufferIndex);
    NSUInteger vtxStride = 0;

    // Vertex location
    vaDesc = vaDescArray[0];
    vaDesc.format = MTLVertexFormatFloat2;
    vaDesc.bufferIndex = vtxBuffIdx;
    vaDesc.offset = vtxStride;
    vtxStride += sizeof(simd::float4);

    // Vertex texture coords
    vaDesc = vaDescArray[1];
    vaDesc.format = MTLVertexFormatFloat3;
    vaDesc.bufferIndex = vtxBuffIdx;
    vaDesc.offset = vtxStride;
    vtxStride += sizeof(simd::float4);

    // Vertex attribute buffer.
    MTLVertexBufferLayoutDescriptorArray* vbDescArray = vtxDesc.layouts;
    MTLVertexBufferLayoutDescriptor* vbDesc = vbDescArray[vtxBuffIdx];
    vbDesc.stepFunction = MTLVertexStepFunctionPerVertex;
    vbDesc.stepRate = 1;
    vbDesc.stride = vtxStride;

	return compileAndReleaseMTLRenderPipelineState(plDesc, vtxFunc, fragFunc, owner);
}

id<MTLSamplerState> MVKCommandResourceFactory::newCmdBlitImageMTLSamplerState(MTLSamplerMinMagFilter mtlFilter) {

    MTLSamplerDescriptor* sDesc = [MTLSamplerDescriptor new];					// temp retain
    sDesc.rAddressMode = MTLSamplerAddressModeClampToZero;
    sDesc.sAddressMode = MTLSamplerAddressModeClampToZero;
    sDesc.tAddressMode = MTLSamplerAddressModeClampToZero;
    sDesc.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sDesc.normalizedCoordinates = YES;
    sDesc.minFilter = mtlFilter;
    sDesc.magFilter = mtlFilter;

	id<MTLSamplerState> ss = nil;
	@synchronized (getMTLDevice()) {
		ss = [getMTLDevice() newSamplerStateWithDescriptor: sDesc];
		[sDesc release];															// temp release
	}

	return ss;
}

id<MTLRenderPipelineState> MVKCommandResourceFactory::newCmdClearMTLRenderPipelineState(MVKRPSKeyClearAtt& attKey,
																						MVKVulkanAPIDeviceObject* owner) {
	MVKPixelFormats* pixFmts = getPixelFormats();

	id<MTLFunction> vtxFunc = newClearVertFunction(attKey);						// temp retain
	id<MTLFunction> fragFunc = newClearFragFunction(attKey);					// temp retain
	MTLRenderPipelineDescriptor* plDesc = [MTLRenderPipelineDescriptor new];	// temp retain
	owner->setMetalObjectLabel(plDesc, @"ClearRenderAttachments");
	plDesc.rasterSampleCount = attKey.mtlSampleCount;
	plDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;

    for (uint32_t caIdx = 0; caIdx < kMVKClearColorAttachmentCount; caIdx++) {
        MTLRenderPipelineColorAttachmentDescriptor* colorDesc = plDesc.colorAttachments[caIdx];
        colorDesc.pixelFormat = (MTLPixelFormat)attKey.attachmentMTLPixelFormats[caIdx];
        colorDesc.writeMask = attKey.isAttachmentEnabled(caIdx) ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
    }

	MTLPixelFormat mtlDepthFormat = (MTLPixelFormat)attKey.attachmentMTLPixelFormats[kMVKClearAttachmentDepthIndex];
    if (pixFmts->isDepthFormat(mtlDepthFormat)) { plDesc.depthAttachmentPixelFormat = mtlDepthFormat; }

	MTLPixelFormat mtlStencilFormat = (MTLPixelFormat)attKey.attachmentMTLPixelFormats[kMVKClearAttachmentStencilIndex];
	if (pixFmts->isStencilFormat(mtlStencilFormat)) { plDesc.stencilAttachmentPixelFormat = mtlStencilFormat; }

    MTLVertexDescriptor* vtxDesc = plDesc.vertexDescriptor;

    // Vertex attribute descriptors
    MTLVertexAttributeDescriptorArray* vaDescArray = vtxDesc.attributes;
    MTLVertexAttributeDescriptor* vaDesc;
    NSUInteger vtxBuffIdx = _device->getMetalBufferIndexForVertexAttributeBinding(kMVKVertexContentBufferIndex);
    NSUInteger vtxStride = 0;

    // Vertex location
    vaDesc = vaDescArray[0];
    vaDesc.format = MTLVertexFormatFloat4;
    vaDesc.bufferIndex = vtxBuffIdx;
    vaDesc.offset = vtxStride;
    vtxStride += sizeof(simd::float4);

    // Vertex attribute buffer.
    MTLVertexBufferLayoutDescriptorArray* vbDescArray = vtxDesc.layouts;
    MTLVertexBufferLayoutDescriptor* vbDesc = vbDescArray[vtxBuffIdx];
    vbDesc.stepFunction = MTLVertexStepFunctionPerVertex;
    vbDesc.stepRate = 1;
    vbDesc.stride = vtxStride;

	return compileAndReleaseMTLRenderPipelineState(plDesc, vtxFunc, fragFunc, owner);
}

id<MTLRenderPipelineState> MVKCommandResourceFactory::newCmdResolveDSAttachmentMTLRenderPipelineState(const MVKRPSKeyResolveDSAtt& rpsKey, MVKVulkanAPIDeviceObject* owner) {
	const bool isLayered = (rpsKey.flags & kMVKResolveDSKeyFlagLayered) != 0;
	id<MTLFunction> vtxFunc = newResolveDSVertFunction(rpsKey);			// temp retain
	id<MTLFunction> fragFunc = newResolveDSFragFunction(rpsKey);		// temp retain
	MTLRenderPipelineDescriptor* plDesc = [MTLRenderPipelineDescriptor new];	// temp retain
	owner->setMetalObjectLabel(plDesc, @"ResolveDepthStencilAttachments");
	plDesc.rasterSampleCount = 1;
	if (isLayered) {
		plDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	}
	if (rpsKey.depthMTLPixelFormat != MTLPixelFormatInvalid) {
		plDesc.depthAttachmentPixelFormat = (MTLPixelFormat)rpsKey.depthMTLPixelFormat;
	}
	if (rpsKey.stencilMTLPixelFormat != MTLPixelFormatInvalid) {
		plDesc.stencilAttachmentPixelFormat = (MTLPixelFormat)rpsKey.stencilMTLPixelFormat;
	}

	return compileAndReleaseMTLRenderPipelineState(plDesc, vtxFunc, fragFunc, owner);
}

id<MTLFunction> MVKCommandResourceFactory::newResolveDSVertFunction(const MVKRPSKeyResolveDSAtt& rpsKey) {
	@autoreleasepool {
		const bool isLayered = (rpsKey.flags & kMVKResolveDSKeyFlagLayered) != 0;
		NSMutableString* msl = [NSMutableString stringWithCapacity: (2 * KIBI)];
		[msl appendLineMVK: @"#include <metal_stdlib>"];
		[msl appendLineMVK: @"using namespace metal;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 v_position [[position]];"];
		if (isLayered) {
			[msl appendLineMVK: @"    uint v_layer [[render_target_array_index]];"];
		}
		[msl appendLineMVK: @"} VaryingsResolveDS;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    uint rectOffsetX;"];
		[msl appendLineMVK: @"    uint rectOffsetY;"];
		[msl appendLineMVK: @"    uint rectWidth;"];
		[msl appendLineMVK: @"    uint rectHeight;"];
		[msl appendLineMVK: @"    uint attachmentWidth;"];
		[msl appendLineMVK: @"    uint attachmentHeight;"];
		[msl appendLineMVK: @"    uint srcDepthBaseLayer;"];
		[msl appendLineMVK: @"    uint srcStencilBaseLayer;"];
		[msl appendLineMVK: @"} ResolveDSParams;"];
		[msl appendLineMVK];
		NSString* funcName = @"vtxResolveDS";
		[msl appendFormat: @"vertex VaryingsResolveDS %@(uint vid [[vertex_id]],", funcName];
		[msl appendLineMVK];
		if (isLayered) {
			[msl appendLineMVK: @"                                   uint iid [[instance_id]],"];
		}
		[msl appendLineMVK: @"                                   constant ResolveDSParams& params [[buffer(0)]]) {"];
		[msl appendLineMVK: @"    float2 corners[6] = {"];
		[msl appendLineMVK: @"        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),"];
		[msl appendLineMVK: @"        float2(0.0f, 1.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f)"];
		[msl appendLineMVK: @"    };"];
		[msl appendLineMVK: @"    float2 c = corners[vid];"];
		[msl appendLineMVK: @"    float px = float(params.rectOffsetX) + c.x * float(params.rectWidth);"];
		[msl appendLineMVK: @"    float py = float(params.rectOffsetY) + c.y * float(params.rectHeight);"];
		[msl appendLineMVK: @"    float nx = (px / float(params.attachmentWidth)) * 2.0f - 1.0f;"];
		[msl appendLineMVK: @"    float ny = 1.0f - (py / float(params.attachmentHeight)) * 2.0f;"];
		[msl appendLineMVK: @"    VaryingsResolveDS out;"];
		[msl appendLineMVK: @"    out.v_position = float4(nx, ny, 0.0f, 1.0f);"];
		if (isLayered) {
			[msl appendLineMVK: @"    out.v_layer = iid;"];
		}
		[msl appendLineMVK: @"    return out;"];
		[msl appendLineMVK: @"}"];
		return newMTLFunction(msl, funcName);
	}
}

id<MTLFunction> MVKCommandResourceFactory::newResolveDSFragFunction(const MVKRPSKeyResolveDSAtt& rpsKey) {
	@autoreleasepool {
		const bool doDepth = (rpsKey.depthMTLPixelFormat != MTLPixelFormatInvalid);
		const bool doStencil = (rpsKey.stencilMTLPixelFormat != MTLPixelFormatInvalid);
		const bool isSrcDepthArray = (rpsKey.flags & kMVKResolveDSKeyFlagSrcDepthArray) != 0;
		const bool isSrcStencilArray = (rpsKey.flags & kMVKResolveDSKeyFlagSrcStencilArray) != 0;
		const bool isLayered = (rpsKey.flags & kMVKResolveDSKeyFlagLayered) != 0;
		const uint32_t sampleCount = std::max<uint32_t>(rpsKey.sampleCount, 1u);

		NSMutableString* msl = [NSMutableString stringWithCapacity: (2 * KIBI)];
		[msl appendLineMVK: @"#include <metal_stdlib>"];
		[msl appendLineMVK: @"using namespace metal;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 v_position [[position]];"];
		if (isLayered) {
			[msl appendLineMVK: @"    uint v_layer [[render_target_array_index]];"];
		}
		[msl appendLineMVK: @"} VaryingsResolveDS;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		if (doDepth) {
			[msl appendLineMVK: @"    float depth [[depth(any)]];"];
		}
		if (doStencil) {
			[msl appendLineMVK: @"    uint stencil [[stencil]];"];
		}
		[msl appendLineMVK: @"} ResolveDSOut;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    uint rectOffsetX;"];
		[msl appendLineMVK: @"    uint rectOffsetY;"];
		[msl appendLineMVK: @"    uint rectWidth;"];
		[msl appendLineMVK: @"    uint rectHeight;"];
		[msl appendLineMVK: @"    uint attachmentWidth;"];
		[msl appendLineMVK: @"    uint attachmentHeight;"];
		[msl appendLineMVK: @"    uint srcDepthBaseLayer;"];
		[msl appendLineMVK: @"    uint srcStencilBaseLayer;"];
		[msl appendLineMVK: @"} ResolveDSParams;"];
		[msl appendLineMVK];
		NSString* funcName = @"fragResolveDS";
		[msl appendFormat: @"fragment ResolveDSOut %@(VaryingsResolveDS varyings [[stage_in]],", funcName];
		[msl appendLineMVK];
		if (doDepth) {
			[msl appendFormat: @"                                     %s depthTex [[texture(0)]],",
			                   isSrcDepthArray ? "depth2d_ms_array<float, access::read>" : "depth2d_ms<float, access::read>"];
			[msl appendLineMVK];
		}
		if (doStencil) {
			[msl appendFormat: @"                                     %s stencilTex [[texture(1)]],",
			                   isSrcStencilArray ? "texture2d_ms_array<uint, access::read>" : "texture2d_ms<uint, access::read>"];
			[msl appendLineMVK];
		}
		[msl appendLineMVK: @"                                     constant ResolveDSParams& params [[buffer(0)]]) {"];
		if (!(doDepth && isSrcDepthArray) && !(doStencil && isSrcStencilArray)) {
			[msl appendLineMVK: @"    (void)params;"];
		}
		[msl appendLineMVK: @"    uint2 pos = uint2(varyings.v_position.xy);"];
		[msl appendLineMVK: @"    ResolveDSOut out;"];
		if (doDepth) {
			NSString* dSlice = isSrcDepthArray
				? (isLayered ? @", params.srcDepthBaseLayer + varyings.v_layer" : @", params.srcDepthBaseLayer")
				: @"";
			switch (rpsKey.depthResolveMode) {
				case VK_RESOLVE_MODE_MIN_BIT:
				case VK_RESOLVE_MODE_MAX_BIT: {
					const char* op = (rpsKey.depthResolveMode == VK_RESOLVE_MODE_MIN_BIT) ? "min" : "max";
					[msl appendFormat: @"    float d = depthTex.read(pos%@, 0u);", dSlice];
					[msl appendLineMVK];
					[msl appendFormat: @"    for (uint s = 1u; s < %uu; ++s) { d = %s(d, depthTex.read(pos%@, s)); }",
					                   sampleCount, op, dSlice];
					[msl appendLineMVK];
					[msl appendLineMVK: @"    out.depth = d;"];
					break;
				}
				case VK_RESOLVE_MODE_AVERAGE_BIT: {
					[msl appendLineMVK: @"    float d = 0.0f;"];
					[msl appendFormat: @"    for (uint s = 0u; s < %uu; ++s) { d += depthTex.read(pos%@, s); }",
					                   sampleCount, dSlice];
					[msl appendLineMVK];
					[msl appendFormat: @"    out.depth = d * (1.0f / %.1ff);", (float)sampleCount];
					[msl appendLineMVK];
					break;
				}
				case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT:
				default:
					[msl appendFormat: @"    out.depth = depthTex.read(pos%@, 0u);", dSlice];
					[msl appendLineMVK];
					break;
			}
		}
		if (doStencil) {
			NSString* sSlice = isSrcStencilArray
				? (isLayered ? @", params.srcStencilBaseLayer + varyings.v_layer" : @", params.srcStencilBaseLayer")
				: @"";
			switch (rpsKey.stencilResolveMode) {
				case VK_RESOLVE_MODE_MIN_BIT:
				case VK_RESOLVE_MODE_MAX_BIT: {
					const char* op = (rpsKey.stencilResolveMode == VK_RESOLVE_MODE_MIN_BIT) ? "min" : "max";
					[msl appendFormat: @"    uint st = stencilTex.read(pos%@, 0u).x;", sSlice];
					[msl appendLineMVK];
					[msl appendFormat: @"    for (uint s = 1u; s < %uu; ++s) { st = %s(st, stencilTex.read(pos%@, s).x); }",
					                   sampleCount, op, sSlice];
					[msl appendLineMVK];
					[msl appendLineMVK: @"    out.stencil = st;"];
					break;
				}
				case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT:
				default:
					[msl appendFormat: @"    out.stencil = stencilTex.read(pos%@, 0u).x;", sSlice];
					[msl appendLineMVK];
					break;
			}
		}
		[msl appendLineMVK: @"    return out;"];
		[msl appendLineMVK: @"}"];
		return newMTLFunction(msl, funcName);
	}
}

static NSString* getSwizzleComponentExpr(VkComponentSwizzle swizzle, const char* identityComponent, bool isFloat) {
	switch (swizzle) {
		case VK_COMPONENT_SWIZZLE_ZERO:     return isFloat ? @"0.0" : @"0";
		case VK_COMPONENT_SWIZZLE_ONE:      return isFloat ? @"1.0" : @"1";
		case VK_COMPONENT_SWIZZLE_R:        return @"sample.x";
		case VK_COMPONENT_SWIZZLE_G:        return @"sample.y";
		case VK_COMPONENT_SWIZZLE_B:        return @"sample.z";
		case VK_COMPONENT_SWIZZLE_A:        return @"sample.w";
		case VK_COMPONENT_SWIZZLE_IDENTITY:
		default:                            return [NSString stringWithUTF8String: identityComponent];
	}
}

static NSString* getSwizzledSampleExpr(uint32_t packedSwizzle, NSString* typeStr) {
	if (!packedSwizzle) { return @"sample"; }

	VkComponentMapping swizzle = mvkUnpackSwizzle(packedSwizzle);
	bool isFloat = [typeStr isEqualToString: @"float"];
	return [NSString stringWithFormat: @"%@4(%@, %@, %@, %@)",
			typeStr,
			getSwizzleComponentExpr(swizzle.r, "sample.x", isFloat),
			getSwizzleComponentExpr(swizzle.g, "sample.y", isFloat),
			getSwizzleComponentExpr(swizzle.b, "sample.z", isFloat),
			getSwizzleComponentExpr(swizzle.a, "sample.w", isFloat)];
}

id<MTLFunction> MVKCommandResourceFactory::newBlitFragFunction(MVKRPSKeyBlitImg& blitKey) {
	@autoreleasepool {
		bool isLayeredBlit = blitKey.dstSampleCount > 1 ? getMetalFeatures().multisampleLayeredRendering : getMetalFeatures().layeredRendering;
		NSString* typeStr = getMTLFormatTypeString(blitKey.getSrcMTLPixelFormat());

		bool isArrayType = blitKey.isSrcArrayType();
		bool isLinearFilter = (blitKey.getSrcMTLSamplerMinMagFilter() == MTLSamplerMinMagFilterLinear);
		NSString* typePrefix = @"texture";
		NSString* typeSuffix;
		NSString* coordArg;
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT))) {
			typePrefix = @"depth";
		}
		switch (blitKey.getSrcMTLTextureType()) {
			case MTLTextureType1D:
				typeSuffix = @"1d";
				coordArg = @".x";
				break;
			case MTLTextureType1DArray:
				typeSuffix = @"1d_array";
				coordArg = @".x";
				break;
			case MTLTextureType2D:
				typeSuffix = @"2d";
				coordArg = @".xy";
				break;
			case MTLTextureType2DArray:
				typeSuffix = @"2d_array";
				coordArg = @".xy";
				break;
			case MTLTextureType3D:
				typeSuffix = @"3d";
				coordArg = @"";
				break;
			default:
				typeSuffix = @"unsupported";
				coordArg = @"";
				break;
		}
		NSString* sliceArg = isArrayType ? (isLayeredBlit ? @", subRez.slice + varyings.v_layer" : @", subRez.slice") : @"";
		NSString* srcFilter = isLinearFilter ? @"linear" : @"nearest";

		NSMutableString* msl = [NSMutableString stringWithCapacity: (2 * KIBI) ];
		[msl appendLineMVK: @"#include <metal_stdlib>"];
		[msl appendLineMVK: @"using namespace metal;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 v_position [[position]];"];
		[msl appendLineMVK: @"    float3 v_texCoord;"];
		if (isLayeredBlit && isArrayType) {
			[msl appendLineMVK: @"    uint v_layer [[render_target_array_index]];"];
		}
		[msl appendLineMVK: @"} VaryingsPosTex;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT))) {
			[msl appendFormat: @"    %@ depth [[depth(any)]];", typeStr];
			[msl appendLineMVK];
		}
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendLineMVK: @"    uint stencil [[stencil]];"];
		}
		if (!mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"    %@4 color [[color(0)]];", typeStr];
			[msl appendLineMVK];
		}
		[msl appendLineMVK: @"} FragmentOutputs;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    uint slice;"];
		[msl appendLineMVK: @"    float lod;"];
		[msl appendLineMVK: @"} TexSubrez;"];
		[msl appendLineMVK];

		if (!mvkIsOnlyAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"constexpr sampler ce_sampler(mip_filter::nearest, filter::%@);", srcFilter];
			[msl appendLineMVK];
		}
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendLineMVK: @"constexpr sampler ce_stencil_sampler(mip_filter::nearest);"];
		}

		NSString* funcName = @"fragCmdBlitImage";
		[msl appendFormat: @"fragment FragmentOutputs %@(VaryingsPosTex varyings [[stage_in]],", funcName];
		[msl appendLineMVK];
		if (!mvkIsOnlyAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"                         %@%@<%@> tex [[texture(0)]],", typePrefix, typeSuffix, typeStr];
			[msl appendLineMVK];
		}
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"                         texture%@<uint> stencilTex [[texture(1)]],", typeSuffix];
			[msl appendLineMVK];
		}
		[msl appendLineMVK: @"                         constant TexSubrez& subRez [[buffer(0)]]) {"];
		[msl appendLineMVK: @"    FragmentOutputs out;"];
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT))) {
			[msl appendFormat: @"    out.depth = tex.sample(ce_sampler, varyings.v_texCoord%@%@, level(subRez.lod));", coordArg, sliceArg];
			[msl appendLineMVK];
		}
		if (mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"    out.stencil = stencilTex.sample(ce_stencil_sampler, varyings.v_texCoord%@%@, level(subRez.lod)).x;", coordArg, sliceArg];
			[msl appendLineMVK];
		}
		if (!mvkIsAnyFlagEnabled(blitKey.srcAspect, (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
			[msl appendFormat: @"    auto sample = tex.sample(ce_sampler, varyings.v_texCoord%@%@, level(subRez.lod));", coordArg, sliceArg];
			[msl appendLineMVK];
			[msl appendFormat: @"    out.color = %@;", getSwizzledSampleExpr(blitKey.srcSwizzle, typeStr)];
			[msl appendLineMVK];
		}
		[msl appendLineMVK: @"    return out;"];
		[msl appendLineMVK: @"}"];

//		MVKLogInfo("\n%s", msl.UTF8String);

		return newMTLFunction(msl, funcName);
	}
}

id<MTLFunction> MVKCommandResourceFactory::newClearVertFunction(MVKRPSKeyClearAtt& attKey) {
	@autoreleasepool {
		NSMutableString* msl = [NSMutableString stringWithCapacity: (2 * KIBI) ];
		[msl appendLineMVK: @"#include <metal_stdlib>"];
		[msl appendLineMVK: @"using namespace metal;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 a_position [[attribute(0)]];"];
		[msl appendLineMVK: @"} AttributesPos;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 colors[9];"];
		[msl appendLineMVK: @"} ClearColorsIn;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 v_position [[position]];"];
		[msl appendFormat:  @"    uint layer%s;", attKey.isLayeredRenderingEnabled() ? " [[render_target_array_index]]" : ""];
		[msl appendLineMVK: @"} VaryingsPos;"];
		[msl appendLineMVK];

		NSString* funcName = @"vertClear";
		[msl appendFormat:  @"vertex VaryingsPos %@(AttributesPos attributes [[stage_in]], constant ClearColorsIn& ccIn [[buffer(0)]]) {", funcName];
		[msl appendLineMVK];
		[msl appendLineMVK: @"    VaryingsPos varyings;"];
		[msl appendFormat:  @"    varyings.v_position = float4(attributes.a_position.x, -attributes.a_position.y, ccIn.colors[%d].r, 1.0);", kMVKClearAttachmentDepthIndex];
		[msl appendLineMVK];
		[msl appendLineMVK: @"    varyings.layer = uint(attributes.a_position.w);"];
		[msl appendLineMVK: @"    return varyings;"];
		[msl appendLineMVK: @"}"];

//		MVKLogInfo("\n%s", msl.UTF8String);

		return newMTLFunction(msl, funcName);
	}
}

id<MTLFunction> MVKCommandResourceFactory::newClearFragFunction(MVKRPSKeyClearAtt& attKey) {
	@autoreleasepool {
		NSMutableString* msl = [NSMutableString stringWithCapacity: (2 * KIBI) ];
		[msl appendLineMVK: @"#include <metal_stdlib>"];
		[msl appendLineMVK: @"using namespace metal;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 v_position [[position]];"];
		[msl appendLineMVK: @"} VaryingsPos;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		[msl appendLineMVK: @"    float4 colors[9];"];
		[msl appendLineMVK: @"} ClearColorsIn;"];
		[msl appendLineMVK];
		[msl appendLineMVK: @"typedef struct {"];
		for (uint32_t caIdx = 0; caIdx < kMVKClearColorAttachmentCount; caIdx++) {
			if (attKey.isAttachmentUsed(caIdx)) {
				NSString* typeStr = getMTLFormatTypeString((MTLPixelFormat)attKey.attachmentMTLPixelFormats[caIdx]);
				[msl appendFormat: @"    %@4 color%u [[color(%u)]];", typeStr, caIdx, caIdx];
				[msl appendLineMVK];
			}
		}
		[msl appendLineMVK: @"} ClearColorsOut;"];
		[msl appendLineMVK];

		NSString* funcName = @"fragClear";
		[msl appendFormat: @"fragment ClearColorsOut %@(VaryingsPos varyings [[stage_in]], constant ClearColorsIn& ccIn [[buffer(0)]]) {", funcName];
		[msl appendLineMVK];
		[msl appendLineMVK: @"    ClearColorsOut ccOut;"];
		for (uint32_t caIdx = 0; caIdx < kMVKClearColorAttachmentCount; caIdx++) {
			if (attKey.isAttachmentUsed(caIdx)) {
				NSString* typeStr = getMTLFormatTypeString((MTLPixelFormat)attKey.attachmentMTLPixelFormats[caIdx]);
				[msl appendFormat: @"    ccOut.color%u = %@4(ccIn.colors[%u]);", caIdx, typeStr, caIdx];
				[msl appendLineMVK];
			}
		}
		[msl appendLineMVK: @"    return ccOut;"];
		[msl appendLineMVK: @"}"];

//		MVKLogInfo("\n%s", msl.UTF8String);

		return newMTLFunction(msl, funcName);
	}
}

NSString* MVKCommandResourceFactory::getMTLFormatTypeString(MTLPixelFormat mtlPixFmt) {
	switch (getPixelFormats()->getFormatType(mtlPixFmt)) {
		case kMVKFormatColorInt8:
		case kMVKFormatColorInt16:		return @"short";
		case kMVKFormatColorUInt8:
		case kMVKFormatColorUInt16:		return @"ushort";
		case kMVKFormatColorInt32:		return @"int";
		case kMVKFormatColorUInt32:		return @"uint";
		case kMVKFormatColorHalf:		return @"half";
		case kMVKFormatColorFloat:
		case kMVKFormatDepthStencil:
		case kMVKFormatCompressed:		return @"float";
		case kMVKFormatNone:			return @"unexpected_MTLPixelFormatInvalid";
	}
}

id<MTLDepthStencilState> MVKCommandResourceFactory::newMTLDepthStencilState(bool useDepth, bool useStencil) {

	MTLDepthStencilDescriptor* dsDesc = [MTLDepthStencilDescriptor new];	// temp retain
	dsDesc.depthCompareFunction = MTLCompareFunctionAlways;
	dsDesc.depthWriteEnabled = useDepth;

	MTLStencilDescriptor* sDesc = nil;										// temp retain
	if (useStencil) {
		sDesc = [MTLStencilDescriptor new];
		sDesc.stencilCompareFunction = MTLCompareFunctionAlways;
		sDesc.stencilFailureOperation = MTLStencilOperationReplace;
		sDesc.depthFailureOperation = MTLStencilOperationReplace;
		sDesc.depthStencilPassOperation = MTLStencilOperationReplace;

		dsDesc.frontFaceStencil = sDesc;
		dsDesc.backFaceStencil = sDesc;
	} else {
		dsDesc.frontFaceStencil = nil;
		dsDesc.backFaceStencil = nil;
	}

	id<MTLDepthStencilState> dss = nil;
	@synchronized (getMTLDevice()) {
		dss = [getMTLDevice() newDepthStencilStateWithDescriptor: dsDesc];
		[sDesc release];													// temp release
		[dsDesc release];														// temp release
	}

	return dss;
}

id<MTLDepthStencilState> MVKCommandResourceFactory::newMTLDepthStencilState(MVKMTLDepthStencilDescriptorData& dsData) {
	bool testStencil = dsData.stencilTestEnabled;
	auto* fsDesc = testStencil ? newMTLStencilDescriptor(dsData.frontFaceStencilData) : nil;  // temp retain
	auto* bsDesc = testStencil ? newMTLStencilDescriptor(dsData.backFaceStencilData) : nil;   // temp retain
	auto* dsDesc = [MTLDepthStencilDescriptor new];											  // temp retain
    dsDesc.depthCompareFunction = (MTLCompareFunction)dsData.depthCompareFunction;
    dsDesc.depthWriteEnabled = dsData.depthWriteEnabled;
	dsDesc.frontFaceStencil = fsDesc;
    dsDesc.backFaceStencil = bsDesc;

	id<MTLDepthStencilState> dss = nil;
	@synchronized (getMTLDevice()) {
		dss = [getMTLDevice() newDepthStencilStateWithDescriptor: dsDesc];
		[fsDesc release];	// temp release
		[bsDesc release];	// temp release
		[dsDesc release];	// temp release
	}

	return dss;
}

MTLStencilDescriptor* MVKCommandResourceFactory::newMTLStencilDescriptor(MVKMTLStencilDescriptorData& sData) {
    MTLStencilDescriptor* sDesc = [MTLStencilDescriptor new];		// retained
    sDesc.stencilCompareFunction = (MTLCompareFunction)sData.op.stencilCompareFunction;
    sDesc.stencilFailureOperation = (MTLStencilOperation)sData.op.stencilFailureOperation;
    sDesc.depthFailureOperation = (MTLStencilOperation)sData.op.depthFailureOperation;
    sDesc.depthStencilPassOperation = (MTLStencilOperation)sData.op.depthStencilPassOperation;
    sDesc.readMask = sData.readMask;
    sDesc.writeMask = sData.writeMask;
    return sDesc;
}

MVKImage* MVKCommandResourceFactory::newMVKImage(MVKImageDescriptorData& imgData) {
    const VkImageCreateInfo createInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = NULL,
        .flags = 0,
        .imageType = imgData.imageType,
        .format = imgData.format,
        .extent = imgData.extent,
        .mipLevels = imgData.mipLevels,
        .arrayLayers = imgData.arrayLayers,
        .samples = imgData.samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = imgData.usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED
    };
	MVKImage* mvkImg = _device->createImage(&createInfo, nullptr);
	mvkImg->bindDeviceMemory(_transferImageMemory, 0, 0);
	return mvkImg;
}

MVKBuffer* MVKCommandResourceFactory::newMVKBuffer(MVKBufferDescriptorData& buffData, MVKDeviceMemory*& buffMem) {
    const VkBufferCreateInfo createInfo = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = buffData.size,
        .usage = buffData.usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    MVKBuffer* mvkBuff = _device->createBuffer(&createInfo, nullptr);
    const VkMemoryDedicatedAllocateInfo dedicatedInfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = nullptr,
        .image = VK_NULL_HANDLE,
        .buffer = (VkBuffer)mvkBuff,
    };
    const VkMemoryAllocateInfo allocInfo = {
    	.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    	.pNext = &dedicatedInfo,
    	.allocationSize = buffData.size,
    	.memoryTypeIndex = _device->getVulkanMemoryTypeIndex(MTLStorageModePrivate),
    };
    // Invariant : internal scratch buffer pools suballocate across commands without
    // Vulkan barriers tracking individual scratch slices; keep forceTracked=true by default.
    const bool forceTracked = !mvkOccupancyTestUntrackedScratchPools();
    mvkLogOccupancyObs("scratch_pool kind=temp_buf hazard=%s\n", forceTracked ? "tracked" : "untracked");
    buffMem = _device->allocateMemory(&allocInfo, nullptr, forceTracked);
    mvkBuff->bindDeviceMemory(buffMem, 0);
    return mvkBuff;
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdCopyBufferBytesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdCopyBufferBytes", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdCopyBufferWordsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdCopyBufferWords", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdObsCopyWordsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdObsCopyWords", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdFillBufferMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdFillBuffer", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdClearColorImageMTLComputePipelineState(MVKFormatType type,
					MVKVulkanAPIDeviceObject* owner,
					bool isTextureArray) {
	const char* funcName;
	switch (type) {
		case kMVKFormatColorHalf:
		case kMVKFormatColorFloat:
			funcName = isTextureArray ? "cmdClearColorImage2DFloatArray" : "cmdClearColorImage2DFloat";
			break;
		case kMVKFormatColorInt8:
		case kMVKFormatColorInt16:
		case kMVKFormatColorInt32:
			funcName = isTextureArray ? "cmdClearColorImage2DIntArray" : "cmdClearColorImage2DInt";
			break;
		case kMVKFormatColorUInt8:
		case kMVKFormatColorUInt16:
		case kMVKFormatColorUInt32:
			funcName = isTextureArray ? "cmdClearColorImage2DUIntArray" : "cmdClearColorImage2DUInt";
			break;
		default:
			owner->reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "Format type %u is not supported for clearing with a compute shader.", type);
			return nil;
	}
	return newMTLComputePipelineState(funcName, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdResolveColorImageMTLComputePipelineState(MVKFormatType type,
																									  MVKVulkanAPIDeviceObject* owner,
																									  bool isTextureArray) {
	const char* funcName;
	switch (type) {
		case kMVKFormatColorHalf:
		case kMVKFormatColorFloat:
			funcName = isTextureArray ? "cmdResolveColorImage2DFloatArray" : "cmdResolveColorImage2DFloat";
			break;
		case kMVKFormatColorInt8:
		case kMVKFormatColorInt16:
		case kMVKFormatColorInt32:
			funcName = isTextureArray ? "cmdResolveColorImage2DIntArray" : "cmdResolveColorImage2DInt";
			break;
		case kMVKFormatColorUInt8:
		case kMVKFormatColorUInt16:
		case kMVKFormatColorUInt32:
			funcName = isTextureArray ? "cmdResolveColorImage2DUIntArray" : "cmdResolveColorImage2DUInt";
			break;
		default:
			owner->reportError(VK_ERROR_FORMAT_NOT_SUPPORTED, "Format type %u is not supported for resolving with a compute shader.", type);
			return nil;
	}
	return newMTLComputePipelineState(funcName, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectConvertBuffersMTLComputePipelineState(bool indexed,
																											   MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(indexed
									  ? "cmdDrawIndexedIndirectConvertBuffers"
									  : "cmdDrawIndirectConvertBuffers", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectPopulateIndexesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawIndirectPopulateIndexes", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdClampIndirectDrawCountMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdClampIndirectDrawCount", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdEncodeMeshDrawsICBMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	if ( !getPhysicalDevice()->supportsMeshShaders() ) { return nil; }
	return newMTLComputePipelineState("cmdEncodeMeshDrawsICB", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdFinalizeMeshICBDualRangesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	if ( !getPhysicalDevice()->supportsMeshShaders() ) { return nil; }
	return newMTLComputePipelineState("cmdFinalizeMeshICBDualRanges", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdEncodeDrawsICBMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdEncodeDrawsICB", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdEncodeDrawsIndexedICBMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(type == MTLIndexTypeUInt16 ? "cmdEncodeDrawsIndexedICB16" : "cmdEncodeDrawsIndexedICB32", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectTessConvertBuffersMTLComputePipelineState(bool indexed,
																												   MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(indexed
									  ? "cmdDrawIndexedIndirectTessConvertBuffers"
									  : "cmdDrawIndirectTessConvertBuffers", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndexedCopyIndexBufferMTLComputePipelineState(MTLIndexType type,
																											   MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(type == MTLIndexTypeUInt16
									  ? "cmdDrawIndexedCopyIndex16Buffer"
									  : "cmdDrawIndexedCopyIndex32Buffer", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdCopyQueryPoolResultsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdCopyQueryPoolResultsToBuffer", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newAccumulateOcclusionQueryResultsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("accumulateOcclusionQueryResults", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newConvertUint8IndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
#if MVK_USE_METAL_PRIVATE_API
	if (getMVKConfig().useMetalPrivateAPI) {
		// Private API allows us to control restart index and enable. Do not convert restart sentinels.
		return newMTLComputePipelineState("convertUint8IndicesRaw", owner);
	}
#endif
	return newMTLComputePipelineState("convertUint8Indices", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSGatherStripToListMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawGSGatherStripToList", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSRestartSanitizeIndicesMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(type == MTLIndexTypeUInt16 ? "cmdDrawGSSanitizeIndices16"
																 : "cmdDrawGSSanitizeIndices32", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectGSConvertBuffersMTLComputePipelineState(bool indexed, MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(indexed
									  ? "cmdDrawIndexedIndirectGSConvertBuffers"
									  : "cmdDrawIndirectGSConvertBuffers", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectGSGatherZeroDivisorMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawIndirectGSGatherZeroDivisor", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSCopyIndexBufferMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(type == MTLIndexTypeUInt16
									  ? "cmdDrawGSCopyIndex16Buffer"
									  : "cmdDrawGSCopyIndex32Buffer", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSCopySanitizeIndexBufferMTLComputePipelineState(MTLIndexType type, MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState(type == MTLIndexTypeUInt16
									  ? "cmdDrawGSCopySanitizeIndex16Buffer"
									  : "cmdDrawGSCopySanitizeIndex32Buffer", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndexedIndirectGSConvertBuffersRestartMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawIndexedIndirectGSConvertBuffersRestart", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSRestartScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawGSRestartScan", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawGSGatherRestartToListMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawGSGatherRestartToList", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartBlockCountAndLocalWinMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartBlockCountAndLocalWin", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartFusedDualSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartFusedDualSpine", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartModWinBlockMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartModWinBlock", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartModWinSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartModWinSpine", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartModCountBlockMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartModCountBlock", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartModSumSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartModSumSpine", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdGSRestartScatterMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdGSRestartScatter", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbBuildParams", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbExpandIndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbExpandIndices", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbStoreCountersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbStoreCounters", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSDynScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSDynScan", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSDynBlockScanMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSDynBlockScan", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSDynSpineMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSDynSpine", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSDynAddBlockOffsetsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSDynAddBlockOffsets", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSDynCompactMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSDynCompactActual", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDrawIndirectByteCountConvertMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdDrawIndirectByteCountConvert", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbByteCountBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbByteCountBuildParams", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbIndirectBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbIndirectBuildParams", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbGSIndirectBuildParamsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbGSIndirectBuildParams", owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdXfbRestartEmitIndicesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	return newMTLComputePipelineState("cmdXfbRestartEmitIndices", owner);
}
// Converts VkAccelerationStructureInstanceKHR arrays to Metal indirect instance
// descriptors for top-level acceleration structure builds, and writes the inline
// acceleration-structure header of the destination:
// an accelerationStructureReference is the device address of the referenced
// structure's RANGE, whose first 8 bytes hold its Metal resource ID, so the kernel
// dereferences it (`ref ? *(device ulong*)ref : 0`, no thresholds — a zero reference
// is an inactive instance and stays a zero Metal ID). The output struct is
// layout-matched to MTLIndirectAccelerationStructureInstanceDescriptor (verified
// by a host-side static_assert in MVKAccelerationStructure.mm), and the four
// VkGeometryInstanceFlagsKHR bits Metal mirrors (0x1 disable culling, 0x2 CCW,
// 0x4 opaque, 0x8 no-opaque) are copied through a 4-bit MASK that drops the two
// EXT opacity-micromap bits — never an XOR (the discarded series' `^ 0x2` flipped
// every instance's winding and broke instance-winding geometry.
// This source is compiled on demand, and only on devices exposing
// VK_KHR_acceleration_structure, so the static command shader library remains
// valid on systems without Metal ray tracing support.
static NSString* _MVKAccelStructConvertShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

typedef struct {
	float transform[12];					// VkTransformMatrixKHR: 3 rows x 4 columns, row-major
	uint customIndexAndMask;				// instanceCustomIndex:24 | mask:8
	uint sbtOffsetAndFlags;					// instanceShaderBindingTableRecordOffset:24 | flags:8
	ulong accelerationStructureReference;	// Vulkan AS device address: the referenced range, [0, 8) = Metal resource ID
} VkAccStructInstance;

typedef struct {
	packed_float3 transformColumns[4];		// MTLPackedFloat4x3, column-major
	uint options;
	uint mask;
	uint intersectionFunctionTableOffset;
	uint userID;
	ulong accelerationStructureID;
} MVKIndirectInstanceDescriptor;

// flags bits: 1 = skip header/table writes (diagnostic mode),
//             2 = write 0 for every table word (diagnostic mode).
typedef struct {
	uint srcStride;
	uint instanceCount;			// instances to convert (0 for a bottom-level build)
	uint arrayOfPointers;
	uint headerInstanceCount;	// the count word [8, 12) of the destination header
	uint instanceCapacity;		// instances the destination range can hold ((size - 16) / 12)
	uint flags;
} MVKAccelStructConvertParams;

// The destination's inline header, as 32-bit words: [0,8) resource ID (host-owned,
// never written here), word 2 = instanceCount, word 3 = version (host-owned), words 4 .. 4+N =
// the per-instance SBT record offsets, and words 4+N .. 4+3N the referenced BLAS device address
// of each instance as LO,HI pairs — the handle array Vulkan's serialized image carries, recorded
// here because the built Metal structure keeps resolved resource IDs and not addresses, and this
// dispatch is the one place that holds both. Bound as the destination RANGE at its offset
// (buffer 3).
kernel void cmdBuildAccelerationStructureConvertBuffers(const device char* srcBuff [[buffer(0)]],
                                                        device MVKIndirectInstanceDescriptor* dstBuff [[buffer(1)]],
                                                        constant MVKAccelStructConvertParams& params [[buffer(2)]],
                                                        device uint* dstHeader [[buffer(3)]],
                                                        uint idx [[thread_position_in_grid]]) {
	const bool writeHeader = (params.flags & 1u) == 0u;
	// Thread 0 writes the count word on EVERY build — TOP or BOTTOM, mode BUILD or UPDATE,
	// N = 0 included — so a GENERIC structure that changes role stays honest.
	if (idx == 0 && writeHeader) { dstHeader[2] = params.headerInstanceCount; }
	if (idx >= params.instanceCount) { return; }
	const bool writeTable = writeHeader && idx < params.instanceCapacity;
	// The handle array sits after the N-word table, so its base moves with the count word this
	// very dispatch writes; both are derived from headerInstanceCount so they agree.
	const uint handleWord = 4u + params.headerInstanceCount + 2u * idx;
	const device VkAccStructInstance* pSrc;
	if (params.arrayOfPointers) {
		// Each element is the buffer device address of one instance struct. Device
		// addresses are real Metal GPU addresses, and every addressable buffer is in
		// the device residency set, so the pointer can be consumed directly.
		ulong srcAddr = reinterpret_cast<const device ulong*>(srcBuff)[idx];
		if (srcAddr == 0) {
			dstBuff[idx] = {};	// Inactive instance
			if (writeTable) {
				dstHeader[4 + idx] = 0;
				dstHeader[handleWord] = 0; dstHeader[handleWord + 1] = 0;
			}
			return;
		}
		pSrc = reinterpret_cast<const device VkAccStructInstance*>(srcAddr);
	} else {
		pSrc = reinterpret_cast<const device VkAccStructInstance*>(srcBuff + idx * params.srcStride);
	}
	const device auto& src = *pSrc;
	device auto& dst = dstBuff[idx];
	dst.userID = src.customIndexAndMask & 0x00FFFFFFu;
	dst.mask = src.customIndexAndMask >> 24;
	dst.intersectionFunctionTableOffset = src.sbtOffsetAndFlags & 0x00FFFFFFu;
	dst.options = (src.sbtOffsetAndFlags >> 24) & 0xFu;
	ulong ref = src.accelerationStructureReference;
	dst.accelerationStructureID = ref ? *reinterpret_cast<const device ulong*>(ref) : 0ul;

	// Per-instance SBT record offset consumed by the hit-record formula, written into
	// the destination's own range at 16 + 4 * idx, where spvTraceRay, the intersection
	// prologue and the ray-query lowering index it by Metal's instance_id.
	if (writeTable) {
		dstHeader[4 + idx] = (params.flags & 2u) ? 0u : (src.sbtOffsetAndFlags & 0x00FFFFFFu);
		// The instance's BLAS device address, LO then HI, for serialization's handle array
		// . Written unconditionally of the table-at-zero fault-injection check, which is about the SBT
		// record offset and must not silently disarm the handle list as well. A zero reference
		// (an inactive instance) records a zero handle, the same value it gives the Metal ID.
		dstHeader[handleWord] = (uint)(ref & 0xFFFFFFFFul);
		dstHeader[handleWord + 1] = (uint)(ref >> 32);
	}

	// Transpose the row-major 3x4 transform to Metal's four packed columns.
	for (uint c = 0; c < 4; c++) {
		dst.transformColumns[c] = packed_float3(src.transform[c], src.transform[4 + c], src.transform[8 + c]);
	}
}

typedef struct {
	uint dstInstanceCapacity;	// instances the destination range can hold ((size - 16) / 12)
} MVKAccelStructCopyHeaderParams;

// vkCmdCopyAccelerationStructureKHR (clone / compact), after the Metal copy: copies the
// count, the version, the N-word table and the 2N-word handle array — [8, 16 + 12N) — from
// the source range to the destination range, N read from the SOURCE header in command order
// (a host-tracked N would race two command buffers recorded out of execution order).
// The destination keeps its OWN resource-ID word at [0, 8), written at its creation.
// ⚠ The handle array must ride along: a clone of a top-level structure is serializable in its
// own right, and its handle array is the clone's, not a stale copy of anything else. One
// threadgroup.
kernel void cmdCopyAccelerationStructureHeader(const device uint* srcHeader [[buffer(0)]],
                                               device uint* dstHeader [[buffer(1)]],
                                               constant MVKAccelStructCopyHeaderParams& params [[buffer(2)]],
                                               uint tid [[thread_position_in_threadgroup]],
                                               uint tgSize [[threads_per_threadgroup]]) {
	uint srcN = srcHeader[2];
	uint n = min(srcN, params.dstInstanceCapacity);
	uint words = 2u + 3u * n;	// count + version + n table words + 2n handle words
	// ⚠ NOT one contiguous run. The table base is fixed at word 4 but the handle base is
	// 4 + N, so when the destination clamps n below the source's N the two regions come from
	// DIFFERENT source words; a single `dstHeader[w] = srcHeader[w]` would fill the handle
	// region with the tail of the source's table. The clamp is unreachable for a conforming
	// app, which is exactly why it must be right here.
	for (uint i = tid; i < words; i += tgSize) {
		if (i == 0u) { dstHeader[2] = n; continue; }
		if (i == 1u) { dstHeader[3] = srcHeader[3]; continue; }
		uint k = i - 2u;						// 0 .. 3n-1
		if (k < n) { dstHeader[4u + k] = srcHeader[4u + k]; }			// table word k
		else {
			uint h = k - n;						// 0 .. 2n-1
			dstHeader[4u + n + h] = srcHeader[4u + srcN + h];			// handle word h
		}
	}
}

// vkCmdWriteAccelerationStructuresPropertiesKHR(COMPACTED_SIZE), after Metal's GPU write of
// the result word: floors it at 16 + 12N so a structure created at the compacted size can hold
// its own inline header, table and handle array. N from the structure's own header.
// Defensive floor: Metal compacted sizes normally exceed 16 + 12N, but flooring guarantees
// the inline header, SBT-offset table, and handle array always fit inside the compacted buffer.
kernel void cmdFloorCompactedAccelerationStructureSize(device ulong* result [[buffer(0)]],
                                                       const device uint* srcHeader [[buffer(1)]],
                                                       uint idx [[thread_position_in_grid]]) {
	if (idx > 0) { return; }
	ulong need = 16ul + 12ul * (ulong)srcHeader[2];
	if (result[0] < need) { result[0] = need; }
}

typedef struct {
	uint srcOffset;			// residual byte offset below the (aligned) bound source base
	uint dstOffset;
	uint wordMode;			// 3 = uint4 (16B aligned), 2 = packed_uint4 (4B aligned), 1 = uint (4B diagnostic), 0 = byte
	uint _pad;
	ulong size;				// bytes to copy
} MVKAccelStructCopyVerticesParams;

// Parallel conditioning copy for vertex ranges whose Metal buffer offset is not a
// multiple of the vertex stride (Metal requires vertexBufferOffset % vertexStride == 0).
// Modes 3 (uint4, 16B-aligned) and 2 (packed_uint4, 4B-aligned) copy 16B per thread for
// whole 16B vectors, then 1 uint per remaining 4B word and 1 byte per tail byte; mode 1
// copies 4B/thread; mode 0 copies 1B/thread. Every thread bounds-checks so threadgroup-
// rounded dispatch is safe.
kernel void cmdBuildAccelerationStructureCopyVertices(const device uint8_t* srcBuff [[buffer(0)]],
                                                      device uint8_t* dstBuff [[buffer(1)]],
                                                      constant MVKAccelStructCopyVerticesParams& params [[buffer(2)]],
                                                      uint rawIdx [[thread_position_in_grid]]) {
	ulong idx = ulong(rawIdx);
	if (params.wordMode >= 2u) {
		ulong vecs = params.size >> 4;
		if (idx < vecs) {
			if (params.wordMode == 3u) {
				const device uint4* src = reinterpret_cast<const device uint4*>(srcBuff + params.srcOffset);
				device uint4* dst = reinterpret_cast<device uint4*>(dstBuff + params.dstOffset);
				dst[idx] = src[idx];
			} else {
				const device packed_uint4* src = reinterpret_cast<const device packed_uint4*>(srcBuff + params.srcOffset);
				device packed_uint4* dst = reinterpret_cast<device packed_uint4*>(dstBuff + params.dstOffset);
				dst[idx] = uint4(src[idx]);
			}
		} else {
			ulong vecTailIdx = idx - vecs;
			ulong remWords = (params.size & 15ul) >> 2;
			if (vecTailIdx < remWords) {
				ulong wordIdx = (vecs << 2) + vecTailIdx;
				const device uint* src = reinterpret_cast<const device uint*>(srcBuff + params.srcOffset);
				device uint* dst = reinterpret_cast<device uint*>(dstBuff + params.dstOffset);
				dst[wordIdx] = src[wordIdx];
			} else {
				ulong byteIdx = (params.size & ~3ul) + (vecTailIdx - remWords);
				if (byteIdx < params.size) {
					dstBuff[byteIdx + params.dstOffset] = srcBuff[byteIdx + params.srcOffset];
				}
			}
		}
	} else if (params.wordMode) {
		ulong words = params.size >> 2;
		if (idx < words) {
			const device uint* src = reinterpret_cast<const device uint*>(srcBuff + params.srcOffset);
			device uint* dst = reinterpret_cast<device uint*>(dstBuff + params.dstOffset);
			dst[idx] = src[idx];
		} else {
			ulong byteIdx = (params.size & ~3ul) + (idx - words);
			if (byteIdx < params.size) {
				dstBuff[byteIdx + params.dstOffset] = srcBuff[byteIdx + params.srcOffset];
			}
		}
	} else if (idx < params.size) {
		dstBuff[idx + params.dstOffset] = srcBuff[idx + params.srcOffset];
	}
}

typedef struct {
	uint srcStride;			// source AABB stride in bytes: >= 24 and a multiple of 8 (Vulkan VUID 03545)
	uint aabbCount;
} MVKAccelStructConditionAABBsParams;

// One representable step below/above x, holding NaN (a NaN min.x marks a Vulkan
// INACTIVE AABB, which must stay inactive) and infinities in place. Values whose
// neighbor is denormal step to +-FLT_MIN instead: Apple GPUs flush denormals, and a
// flushed bound compares equal to 0.0 — exactly the boundary-equality this inflation
// exists to break.
static inline float mvkUlpBelow(float x) {
	if (isnan(x) || isinf(x)) { return x; }
	if (x > -FLT_MIN && x < FLT_MIN) { return -FLT_MIN; }
	uint u = as_type<uint>(x);
	return as_type<float>(x > 0.0f ? u - 1 : u + 1);
}
static inline float mvkUlpAbove(float x) {
	if (isnan(x) || isinf(x)) { return x; }
	if (x > -FLT_MIN && x < FLT_MIN) { return FLT_MIN; }
	uint u = as_type<uint>(x);
	return as_type<float>(x < 0.0f ? u - 1 : u + 1);
}

// Conditions a Vulkan AABB array for a Metal bounding box acceleration structure build:
// compacts any legal stride to the tightly packed 24-byte layout, and inflates every box
// outward by one representable step per component. The inflation is the load-bearing part:
// Metal's candidate test treats box boundaries as EXCLUSIVE, so a ray lying exactly in the
// shared face plane of two adjacent AABBs produces no candidate from either box (proven on
// device with a standalone intersection_query probe; dEQP-VK.*.aabbs.*.padded fails 3,072
// CTS cases through exactly this shape — quadrant boxes meeting at the ray's position).
// Vulkan requires AABB candidate generation to be conservative, and explicitly allows
// false positives, so a 1-ULP inflation is spec-legal for every client. One thread per AABB.
kernel void cmdBuildAccelerationStructureConditionAABBs(const device char* srcBuff [[buffer(0)]],
                                                        device float* dstBuff [[buffer(1)]],
                                                        constant MVKAccelStructConditionAABBsParams& params [[buffer(2)]],
                                                        uint idx [[thread_position_in_grid]]) {
	if (idx >= params.aabbCount) { return; }
	// The Vulkan AABB array base is 8-byte aligned and the stride a multiple of 4, so
	// every element — and every packed 24-byte destination slot — is 4-byte aligned.
	const device float* src = reinterpret_cast<const device float*>(srcBuff + idx * params.srcStride);
	device float* dst = dstBuff + idx * 6;
	for (uint c = 0; c < 3; c++) {
		dst[c]     = mvkUlpBelow(src[c]);
		dst[c + 3] = mvkUlpAbove(src[c + 3]);
	}
}

// Transposes a Vulkan VkTransformMatrixKHR (3 rows x 4 columns, row-major) into the
// MTLPackedFloat4x3 (four packed_float3 columns) Metal expects in a triangle geometry's
// transformationMatrixBuffer. The instance-descriptor convert kernel above performs the
// same transpose for TLAS instance transforms; per-geometry transforms need their own
// pass because the app's row-major buffer is otherwise bound to Metal directly (even the
// identity matrix does not survive the reinterpretation). One thread per matrix.
kernel void cmdBuildAccelerationStructureTransposeTransform(const device float* srcBuff [[buffer(0)]],
                                                            device packed_float3* dstBuff [[buffer(1)]],
                                                            uint idx [[thread_position_in_grid]]) {
	if (idx > 0) { return; }
	for (uint c = 0; c < 4; c++) {
		dstBuff[c] = packed_float3(srcBuff[c], srcBuff[4 + c], srcBuff[8 + c]);
	}
}

// ---- Acceleration Structure Serialization --------------------------------------------------
//
// THE SERIALIZED IMAGE, and why the driver's own range has to ride in it. Vulkan's format is
//
//     [0, 16)                 driverUUID
//     [16, 32)                acceleration-structure compatibility UUID
//     [32, 40)                serializedSize     (uint64)
//     [40, 48)                deserializedSize   (uint64)
//     [48, 56)                handleCount = N    (uint64; 0 for a bottom-level structure)
//     [56, 56 + 8N)           N bottom-level device addresses
//
// and it has NOWHERE to put the inline header keeps in the structure's own range. Three of
// that header's four fields are recoverable from the image (the count is handleCount, the version
// is a constant, the handle array is Vulkan's own) but the FOURTH is not: the per-instance
// instanceShaderBindingTableRecordOffset table is APP data, read out of the instance buffer at
// build encode time, and after the build it survives only inside Metal's opaque instance
// descriptors, which Metal offers no way to read back. So the source's [0, 16 + 12N) rides AFTER
// the payload and the sizes are
//
//     serializedSize   = 56 + 8N + payload + 16 + 12N  =  (72 + payload) + 20N
//     deserializedSize = the structure's creation size
//
// still pure arithmetic in N, which is why the size query stages like the SIZE_KHR path.
//
// ⚠ THE PAYLOAD CANNOT MOVE BY BLIT, and that is what makes these kernels rather than blits. A
// blit's offsets are fixed when the command is ENCODED, and the payload begins at 56 + 8N, which
// only the GPU knows in command order — the same constraint that makes 's header copy a
// kernel, and the same race (two command buffers recorded out of execution order) if a
// host-tracked N were used instead. Every offset here is therefore derived on the GPU from the
// count word the structure carries.
//
// ⚠ UINT GRANULARITY IS SAFE. Vulkan requires `dst.deviceAddress` (VU 03740) and
// `src.deviceAddress` (VU 03742) to be 256-byte aligned, 56 + 8N is 8-byte aligned for every N,
// and the base of the buffer aliased over the staging heap is page-aligned.
typedef struct {
	uint  uuidWords[8];		// the two 16-byte UUIDs, host-filled, as 8 little-endian uint32
	ulong payloadBytes;		// the staging structure's byte image; a multiple of 4
	ulong serializedBase;	// 72 + payloadBytes; the kernel adds 20 * N
	ulong deserializedSize;	// the structure's creation size
	uint  flags;			// 1 = omit the driver range, 2 = omit the payload,
							// 4 = take the handle array from the driver range instead of the header,
							// 8 = size the payload from the DESTINATION rather than from the image
	uint  pad;
} MVKAccelStructSerialParams;

// vkCmdCopyAccelerationStructureToMemoryKHR(SERIALIZE), after the Metal copy into the placed
// staging structure. Writes Vulkan's header, then the handle array out of the source's inline
// header ( — the one place those addresses exist after a build, because the built Metal
// structure holds resolved MTLResourceIDs), then the payload, then the driver's own range.
// Grid-strided: the payload dominates and is unbounded in N.
kernel void cmdSerializeAccelerationStructure(const device uint* payload [[buffer(0)]],
                                              device uint* dst [[buffer(1)]],
                                              const device uint* srcHeader [[buffer(2)]],
                                              constant MVKAccelStructSerialParams& params [[buffer(3)]],
                                              uint tid [[thread_position_in_grid]],
                                              uint gridSize [[threads_per_grid]]) {
	const uint n = srcHeader[2];					// instanceCount; 0 for a bottom-level structure
	const uint hdrWords = 14u + 2u * n;				// (56 + 8N) / 4
	const uint payWords = (uint)(params.payloadBytes >> 2);
	const uint rangeWords = 4u + 3u * n;			// (16 + 12N) / 4

	if (tid == 0) {
		for (uint i = 0; i < 8u; i++) { dst[i] = params.uuidWords[i]; }
		const ulong ser = params.serializedBase + 20ul * (ulong)n;
		dst[8]  = (uint)(ser & 0xFFFFFFFFul);				dst[9]  = (uint)(ser >> 32);
		dst[10] = (uint)(params.deserializedSize & 0xFFFFFFFFul);
		dst[11] = (uint)(params.deserializedSize >> 32);
		dst[12] = n;										dst[13] = 0u;	// handleCount, uint64
	}
	// Vulkan's handle array, from the source's own. A bottom-level structure has n == 0 and
	// writes none, which is what the spec says handleCount means for it.
	for (uint i = tid; i < 2u * n; i += gridSize) { dst[14u + i] = srcHeader[4u + n + i]; }

	if ((params.flags & 2u) == 0u) {
		for (uint i = tid; i < payWords; i += gridSize) { dst[hdrWords + i] = payload[i]; }
	}
	if ((params.flags & 1u) == 0u) {
		const uint base = hdrWords + payWords;
		for (uint i = tid; i < rangeWords; i += gridSize) { dst[base + i] = srcHeader[i]; }
	}
}

// vkCmdCopyAccelerationStructureToMemoryKHR's inverse, BEFORE the Metal copy out of the placed
// staging structure. Moves the payload into the staging image and writes the destination's inline
// header — count, version and the SBT table from the driver range that rode along, and the handle
// array from VULKAN'S header.
//
// ⚠ THE HANDLE ARRAY COMES FROM VULKAN'S HEADER, NOT FROM THE FORK RANGE COPY, AND THAT IS THE
// WHOLE OF THE RE-POINTING. Between the bottom deserializations and the top one the
// application rewrites that array to the NEW bottom addresses — VK-GL-CTS does it in
// `createAndDeserializeBottoms` — and `RayTracingHeaderBottomAddressTestInstance` then requires a
// shallow re-serialization of the result to list exactly those, with a matching count. The fork
// range's copy still holds the addresses the SOURCE referenced, so taking the array from there
// would reproduce the input and fail that comparison. Flag 4 is exactly that diagnostic.
//
// ⚠ [0, 8) IS NOT TOUCHED. The destination keeps its OWN Metal resource-ID word; only a
// build or copy that targets the structure writes it, host-side.
kernel void cmdDeserializeAccelerationStructure(const device uint* src [[buffer(0)]],
                                                device uint* payload [[buffer(1)]],
                                                device uint* dstHeader [[buffer(2)]],
                                                constant MVKAccelStructSerialParams& params [[buffer(3)]],
                                                uint tid [[thread_position_in_grid]],
                                                uint gridSize [[threads_per_grid]]) {
	const uint n = src[12];							// handleCount's low word
	const uint hdrWords = 14u + 2u * n;
	// ⚠ THE PAYLOAD LENGTH COMES FROM THE IMAGE, NEVER FROM THE DESTINATION. Vulkan requires only
	// that the destination be at least `deserializedSize` (VU 03414), so an application may
	// deserialize into a LARGER structure — and the destination's heap footprint is then bigger
	// than the payload the image actually carries. Deriving it from the destination would read
	// past the end of the application's buffer and put the driver range's base past where it was
	// written. `serializedSize` is in the image at [32, 40) and is exact: the payload is
	// serializedSize - 72 - 20N by construction. Clamped to the staging structure's own
	// capacity so a malformed or foreign image cannot write past the heap even if the
	// compatibility query was bypassed.
	const ulong imageSerialized = (ulong)src[8] | ((ulong)src[9] << 32);
	const ulong fixedPart = 72ul + 20ul * (ulong)n;
	const ulong imagePayload = imageSerialized > fixedPart ? imageSerialized - fixedPart : 0ul;
	// Flag 8 restores the refuted derivation so the oversized-destination assertions can be shown
	// red on a build that is otherwise correct.
	const ulong effective = (params.flags & 8u) ? params.payloadBytes : imagePayload;
	const ulong capped = min(effective, params.payloadBytes);
	const uint payWords = (uint)(capped >> 2);
	const uint rangeBase = hdrWords + (uint)(effective >> 2);	// the range follows the IMAGE's payload

	if ((params.flags & 2u) == 0u) {
		for (uint i = tid; i < payWords; i += gridSize) { payload[i] = src[hdrWords + i]; }
	}
	if ((params.flags & 1u) != 0u) { return; }

	if (tid == 0) {
		dstHeader[2] = n;							// count
		dstHeader[3] = src[rangeBase + 3];			// version, as the source wrote it
	}
	for (uint i = tid; i < n; i += gridSize) {		// the SBT table, app data, only in the range
		dstHeader[4u + i] = src[rangeBase + 4u + i];
	}
	for (uint i = tid; i < 2u * n; i += gridSize) {	// the handle array — Vulkan's, see above
		dstHeader[4u + n + i] = ((params.flags & 4u) == 0u) ? src[14u + i]
		                                                    : src[rangeBase + 4u + n + i];
	}
}

// vkCmdWriteAccelerationStructuresPropertiesKHR(SERIALIZATION_SIZE_KHR). Pure arithmetic in the
// count word the structure carries, so it stages exactly like the SIZE_KHR path except that N is
// GPU-known and the base is not. One thread per structure.
kernel void cmdWriteSerializedAccelerationStructureSize(device ulong* result [[buffer(0)]],
                                                        const device uint* srcHeader [[buffer(1)]],
                                                        constant ulong& serializedBase [[buffer(2)]],
                                                        uint idx [[thread_position_in_grid]]) {
	if (idx > 0) { return; }
	result[0] = serializedBase + 20ul * (ulong)srcHeader[2];
}
)";

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdBuildAccelerationStructureConditionAABBsMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdBuildAccelerationStructureConditionAABBs");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdBuildAccelerationStructureConditionAABBs");				// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdBuildAccelerationStructureCopyVerticesMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdBuildAccelerationStructureCopyVertices");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdBuildAccelerationStructureCopyVertices");					// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdCopyAccelerationStructureHeaderMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdCopyAccelerationStructureHeader");			// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdCopyAccelerationStructureHeader");							// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdSerializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdSerializeAccelerationStructure");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdSerializeAccelerationStructure");					// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdDeserializeAccelerationStructureMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdDeserializeAccelerationStructure");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdDeserializeAccelerationStructure");					// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdWriteSerializedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdWriteSerializedAccelerationStructureSize");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdWriteSerializedAccelerationStructureSize");					// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdFloorCompactedAccelerationStructureSizeMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdFloorCompactedAccelerationStructureSize");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdFloorCompactedAccelerationStructureSize");					// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdBuildAccelerationStructureTransposeTransformMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdBuildAccelerationStructureTransposeTransform");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdBuildAccelerationStructureTransposeTransform");			// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdBuildAccelerationStructureConvertBuffersMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	id<MTLFunction> mtlFunc = newEmbeddedFunctionNamed("cmdBuildAccelerationStructureConvertBuffers");	// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(_MVKAccelStructConvertShaderSource,
								 @"cmdBuildAccelerationStructureConvertBuffers");				// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}

// Converts the VkTraceRaysIndirectCommandKHR launch thread counts, read via buffer
// device address, into Metal threadgroup counts for an indirect dispatch of the ray
// tracing scheduler kernel (vkCmdTraceRaysIndirectKHR). The output matches
// MTLDispatchThreadgroupsIndirectArguments. Compiled on demand, and only on devices
// exposing VK_KHR_ray_tracing_pipeline, so the static command shader library remains
// valid on systems without Metal ray tracing support.
static NSString* _MVKTraceRaysConvertShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

typedef struct {
	uint threadgroupsPerGrid[3];		// MTLDispatchThreadgroupsIndirectArguments
} MVKDispatchIndirectArguments;

typedef struct {
	ulong srcAddress;					// device address of VkTraceRaysIndirectCommandKHR
	uint tgWidth, tgHeight, tgDepth;	// threadsPerThreadgroup of the scheduler dispatch
	uint pad;
} MVKTraceRaysConvertParams;

kernel void cmdTraceRaysConvertDispatch(device MVKDispatchIndirectArguments* dst [[buffer(0)]],
                                        constant MVKTraceRaysConvertParams& params [[buffer(1)]]) {
	// Device addresses are real Metal GPU addresses, and every addressable buffer is in
	// the device residency set, so the pointer can be consumed directly.
	const device uint* src = reinterpret_cast<const device uint*>(params.srcAddress);
	dst->threadgroupsPerGrid[0] = (src[0] + params.tgWidth  - 1) / params.tgWidth;
	dst->threadgroupsPerGrid[1] = (src[1] + params.tgHeight - 1) / params.tgHeight;
	dst->threadgroupsPerGrid[2] = (src[2] + params.tgDepth  - 1) / params.tgDepth;
}
)";

/**
 * MVK_RTPIPE_TEST_CLAMPED_DIVIDE=1 replaces the kernel's ceil-divide with `max(1u, src/tg)`, and
 * MVK_RTPIPE_TEST_FLOOR_DIVIDE=1 with a plain `src/tg`. Both are diagnostic toggles for testing
 * non-multiple indirect ray-tracing launch widths.
 *
 * When either toggle is active, compilation must bypass the embedded metallib since `newEmbeddedFunctionNamed` returns the
 * build-time compile of the UNMUTATED source, so an armed knob that took that path would be
 * inert and its arm silently green. Each replacement is checked for having actually applied.
 */
#if MVK_ENABLE_TEST_KNOBS
static bool mvkRTPipeTestClampedDivide() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_CLAMPED_DIVIDE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

static bool mvkRTPipeTestFloorDivide() {
	static const bool on = [] {
		const char* s = getenv("MVK_RTPIPE_TEST_FLOOR_DIVIDE");
		return mvkTestKnobOn(s);
	}();
	return on;
}

// The three production ceil-divide statements, verbatim. Kept beside the source they mutate so a
// reformat of the kernel breaks the LOOKUP (reported below) rather than the mutation's meaning.
static NSString* const _MVKTraceRaysCeilStmts[3] = {
	@"(src[0] + params.tgWidth  - 1) / params.tgWidth",
	@"(src[1] + params.tgHeight - 1) / params.tgHeight",
	@"(src[2] + params.tgDepth  - 1) / params.tgDepth",
};
static NSString* const _MVKTraceRaysClampedStmts[3] = {
	@"max(1u, src[0] / params.tgWidth)",
	@"max(1u, src[1] / params.tgHeight)",
	@"max(1u, src[2] / params.tgDepth)",
};
static NSString* const _MVKTraceRaysFloorStmts[3] = {
	@"(src[0] / params.tgWidth)",
	@"(src[1] / params.tgHeight)",
	@"(src[2] / params.tgDepth)",
};
#endif

id<MTLComputePipelineState> MVKCommandResourceFactory::newCmdTraceRaysConvertDispatchMTLComputePipelineState(MVKVulkanAPIDeviceObject* owner) {
	NSString* convSrc = _MVKTraceRaysConvertShaderSource;
	bool mutated = false;
#if MVK_ENABLE_TEST_KNOBS
	bool clamped = mvkRTPipeTestClampedDivide();
	bool floored = mvkRTPipeTestFloorDivide();
	mutated = clamped || floored;
	if (mutated) {
		NSString* const* repl = clamped ? _MVKTraceRaysClampedStmts : _MVKTraceRaysFloorStmts;
		for (uint32_t i = 0; i < 3; i++) {
			NSString* was = convSrc;
			convSrc = [convSrc stringByReplacingOccurrencesOfString: _MVKTraceRaysCeilStmts[i]
														 withString: repl[i]];
			if ([convSrc isEqualToString: was]) {
				owner->reportError(VK_ERROR_INITIALIZATION_FAILED,
								   "MVK_RTPIPE_TEST_%s_DIVIDE is armed but ceil-divide statement %u was not "
								   "found in the trace-rays conversion kernel; the knob is INERT. Re-sync "
								   "_MVKTraceRaysCeilStmts with the kernel text.",
								   clamped ? "CLAMPED" : "FLOOR", i);
			}
		}
	}
#endif
	// A mutated source must never resolve to the embedded (unmutated) build-time compile.
	id<MTLFunction> mtlFunc = mutated
		? nil
		: newEmbeddedFunctionNamed("cmdTraceRaysConvertDispatch");								// temp retain
	if ( !mtlFunc ) {
		mtlFunc = newMTLFunction(convSrc,
								 @"cmdTraceRaysConvertDispatch");								// temp retain
	}
	return compileAndReleaseMTLComputePipelineState(mtlFunc, owner);
}


#pragma mark Support methods

id<MTLFunction> MVKCommandResourceFactory::newEmbeddedFunctionNamed(const char* funcName) {
	return _mtlLibraryIsEmbedded ? newFunctionNamed(funcName) : nil;
}

id<MTLFunction> MVKCommandResourceFactory::newMeshSlabObjectStubFunction() {
	{
		std::lock_guard<std::mutex> lock(_meshStubLock);
		if (_meshSlabObjectStubMTLFunction) {
			return [_meshSlabObjectStubMTLFunction retain];	// +1 owned by caller
		}
	}
	id<MTLFunction> created = _mtlLibrary ? newFunctionNamed("mvkMeshSlabObjectStub") : nil;	// +1 outside _meshStubLock
	if ( !created ) { return nil; }
	id<MTLFunction> winner = nil;
	id<MTLFunction> duplicate = nil;
	{
		std::lock_guard<std::mutex> lock(_meshStubLock);
		if ( !_meshSlabObjectStubMTLFunction ) {
			_meshSlabObjectStubMTLFunction = created;			// +1 owned by cache
			winner = [created retain];							// +1 owned by caller
		} else {
			winner = [_meshSlabObjectStubMTLFunction retain];	// +1 owned by caller
			duplicate = created;								// release race loser outside _meshStubLock
		}
	}
	if (duplicate) { releaseMetalObjects(duplicate); }
	return winner;
}

id<MTLFunction> MVKCommandResourceFactory::newMeshICBObjectStubFunction() {
	{
		std::lock_guard<std::mutex> lock(_meshStubLock);
		if (_meshICBObjectStubMTLFunction) {
			return [_meshICBObjectStubMTLFunction retain];	// +1 owned by caller
		}
	}
	id<MTLFunction> created = _mtlLibrary ? newFunctionNamed("mvkMeshICBObjectStub") : nil;	// +1 outside _meshStubLock
	if ( !created ) { return nil; }
	id<MTLFunction> winner = nil;
	id<MTLFunction> duplicate = nil;
	{
		std::lock_guard<std::mutex> lock(_meshStubLock);
		if ( !_meshICBObjectStubMTLFunction ) {
			_meshICBObjectStubMTLFunction = created;			// +1 owned by cache
			winner = [created retain];							// +1 owned by caller
		} else {
			winner = [_meshICBObjectStubMTLFunction retain];	// +1 owned by caller
			duplicate = created;								// release race loser outside _meshStubLock
		}
	}
	if (duplicate) { releaseMetalObjects(duplicate); }
	return winner;
}

id<MTLFunction> MVKCommandResourceFactory::compileNoOpFragmentFromSource(NSString* src,
																		 NSString* funcName,
																		 MVKBaseObject* errorReporter) {
	@autoreleasepool {
		NSError* err = nil;
		MTLCompileOptions* opts = getDevice()->getMTLCompileOptions();
		auto mtlDev = getMTLDevice();
		uint64_t startTime = getPerformanceTimestamp();
		id<MTLLibrary> mtlLib = nil;
		@synchronized (mtlDev) {
			mtlLib = [mtlDev newLibraryWithSource: src options: opts error: &err];	// temp retain
		}
		addPerformanceInterval(getPerformanceStats().shaderCompilation.mslCompile, startTime);
		id<MTLFunction> mtlFunc = nil;
		if ( !mtlLib ) {
			long errCode = err ? (long)err.code : 0;
			const char* errDesc = err ? err.localizedDescription.UTF8String : "unknown";
			if (errorReporter) {
				errorReporter->reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "Could not compile no-op fragment shader %s (Error code %li):\n%s",
										   funcName.UTF8String, errCode, errDesc);
			} else {
				MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_ERROR,
											 "Could not compile no-op fragment shader %s (Error code %li):\n%s",
											 funcName.UTF8String, errCode, errDesc);
			}
			return nil;
		}
		startTime = getPerformanceTimestamp();
		@synchronized (mtlDev) {
			mtlFunc = [mtlLib newFunctionWithName: funcName];
		}
		addPerformanceInterval(getPerformanceStats().shaderCompilation.functionRetrieval, startTime);
		releaseMetalObjects(mtlLib);
		if ( !mtlFunc ) {
			if (errorReporter) {
				errorReporter->reportError(VK_ERROR_INITIALIZATION_FAILED,
										   "Could not retrieve no-op fragment function %s from compiled library.",
										   funcName.UTF8String);
			} else {
				MVKBaseObject::reportMessage(nullptr, MVK_CONFIG_LOG_LEVEL_ERROR,
											 "Could not retrieve no-op fragment function %s from compiled library.",
											 funcName.UTF8String);
			}
		}
		return mtlFunc;
	}
}

id<MTLFunction> MVKCommandResourceFactory::newNoOpFragmentFunction() {
	if (mvkMeshTestUncachedNoOpFrag()) {
		// diagnostic slow arm (noop_fragment_uncached_vs_cached_compile):
		// reproduce legacy per-pipeline MSL source compile strictly outside _noOpFragmentLock.
		return compileNoOpFragmentFromSource(
			@"#include <metal_stdlib>\n"
			"using namespace metal;\n"
			"fragment void mvkNoOpFragment() {}\n",
			@"mvkNoOpFragment",
			this);
	}
	{
		std::lock_guard<std::mutex> lock(_noOpFragmentLock);
		if (_noOpFragmentMTLFunction) {
			return [_noOpFragmentMTLFunction retain];	// +1 owned by caller
		}
	}
	id<MTLFunction> created = _mtlLibrary ? newFunctionNamed("mvkNoOpFragment") : nil;	// +1 owned locally, outside _noOpFragmentLock
	if ( !created ) { return nil; }
	id<MTLFunction> winner = nil;
	id<MTLFunction> duplicate = nil;
	{
		std::lock_guard<std::mutex> lock(_noOpFragmentLock);
		if ( !_noOpFragmentMTLFunction ) {
			_noOpFragmentMTLFunction = created;			// +1 owned by cache
			winner = [created retain];					// +1 owned by caller
		} else {
			winner = [_noOpFragmentMTLFunction retain];	// +1 owned by caller
			duplicate = created;						// release race loser outside _noOpFragmentLock
		}
	}
	if (duplicate) { releaseMetalObjects(duplicate); }
	return winner;
}

id<MTLFunction> MVKCommandResourceFactory::newNoOpFragmentFunctionWithSampleMask(uint32_t effectiveSampleMask,
																				 MVKVulkanAPIDeviceObject* owner) {
	if (effectiveSampleMask == 0xFFFFFFFFu) {
		if (mvkMeshTestUncachedNoOpFrag()) {
			return compileNoOpFragmentFromSource(
				@"#include <metal_stdlib>\n"
				"using namespace metal;\n"
				"fragment void mvkNoOpFragment() {}\n",
				@"mvkNoOpFragment",
				owner);
		}
		return newNoOpFragmentFunction();
	}
	if (mvkMeshTestUncachedNoOpFrag()) {
		@autoreleasepool {
			NSString* src = [NSString stringWithFormat:
				@"#include <metal_stdlib>\n"
				"using namespace metal;\n"
				"struct MVKNoOpFragSampleMaskOut { uint sampleMask [[sample_mask]]; };\n"
				"fragment MVKNoOpFragSampleMaskOut mvkNoOpFragmentSampleMask() {\n"
				"    MVKNoOpFragSampleMaskOut out;\n"
				"    out.sampleMask = %uu;\n"
				"    return out;\n"
				"}\n", effectiveSampleMask];
			return compileNoOpFragmentFromSource(src, @"mvkNoOpFragmentSampleMask", owner);
		}
	}
	{
		std::lock_guard<std::mutex> lock(_noOpFragmentLock);
		auto it = _noOpFragmentSampleMaskCache.find(effectiveSampleMask);
		if (it != _noOpFragmentSampleMaskCache.end()) {
			return [it->second retain];	// +1 owned by caller
		}
	}
	if ( !_mtlLibrary ) { return nil; }

	// Specialize outside _noOpFragmentLock; use disposable sink when owner == nullptr (twin compile)
	// so MVKMetalCompiler::deferError never poisons MVKDevice or a live MVKGraphicsPipeline.
	id<MTLFunction> created = nil;
	@autoreleasepool {
		MTLFunctionConstantValues* fcVals = [[MTLFunctionConstantValues new] autorelease];
		[fcVals setConstantValue: &effectiveSampleMask type: MTLDataTypeUInt atIndex: 0];
		MVKDeferredCompileDiagnostics localDiag;
		MVKSamplerReductionCompileSink* localSink = owner ? nullptr : new MVKSamplerReductionCompileSink(_device);
		MVKVulkanAPIDeviceObject* fsOwner = localSink ? static_cast<MVKVulkanAPIDeviceObject*>(localSink) : owner;
		MVKFunctionSpecializer* fs = new MVKFunctionSpecializer(fsOwner);
		created = fs->newMTLFunction(_mtlLibrary, @"mvkNoOpFragmentSampleMask", fcVals, &localDiag);	// +1 retained
		fs->destroy();
		localDiag.emit();
		if (localSink) { localSink->destroy(); }
	}
	if ( !created ) { return nil; }

	// Only cache sample-count-bounded masks (<= 0xFFu for <= 8x MSAA -> max 255 entries device-wide).
	if (effectiveSampleMask > 0xFFu) {
		return created;		// +1 owned by caller without unbounded map growth
	}
	id<MTLFunction> winner = nil;
	id<MTLFunction> duplicate = nil;
	{
		std::lock_guard<std::mutex> lock(_noOpFragmentLock);
		auto [it, inserted] = _noOpFragmentSampleMaskCache.emplace(effectiveSampleMask, created);
		if (inserted) {
			winner = [created retain];		// +1 owned by cache, +1 owned by caller
		} else {
			winner = [it->second retain];	// +1 owned by caller
			duplicate = created;			// release race loser outside _noOpFragmentLock
		}
	}
	if (duplicate) { releaseMetalObjects(duplicate); }
	return winner;
}

// Returns the retained MTLFunction with the name.
// The caller is responsible for releasing the returned function object.
id<MTLFunction> MVKCommandResourceFactory::newFunctionNamed(const char* funcName) {
	uint64_t startTime = getPerformanceTimestamp();
	NSString* nsFuncName = [[NSString alloc] initWithUTF8String: funcName];		// temp retained
	id<MTLFunction> mtlFunc = nil;
	@synchronized (getMTLDevice()) {
		mtlFunc = [_mtlLibrary newFunctionWithName: nsFuncName];	// retained
		[nsFuncName release];														// temp release
	}
	addPerformanceInterval(getPerformanceStats().shaderCompilation.functionRetrieval, startTime);
	return mtlFunc;
}

id<MTLFunction> MVKCommandResourceFactory::newMTLFunction(NSString* mslSrcCode, NSString* funcName) {
	@autoreleasepool {
		id<MTLFunction> mtlFunc = nil;
		NSError* err = nil;

		MTLCompileOptions* opts = getDevice()->getMTLCompileOptions();
		auto mtlDev = getMTLDevice();
		uint64_t startTime = getPerformanceTimestamp();
		id<MTLLibrary> mtlLib = nil;
		@synchronized (mtlDev) {
			mtlLib = [mtlDev newLibraryWithSource: mslSrcCode
										  options: opts
											error: &err];	// temp retain
		}
		addPerformanceInterval(getPerformanceStats().shaderCompilation.mslCompile, startTime);

		if (err) {
			reportError(VK_ERROR_INITIALIZATION_FAILED,
						"Could not compile support shader from MSL source (Error code %li):\n%s\n%s",
						(long)err.code, mslSrcCode.UTF8String, err.localizedDescription.UTF8String);
		} else {
			startTime = getPerformanceTimestamp();
			@synchronized (mtlDev) {
				mtlFunc = [mtlLib newFunctionWithName: funcName];
			}
			addPerformanceInterval(getPerformanceStats().shaderCompilation.functionRetrieval, startTime);
		}

		if (mtlLib) {
			releaseMetalObjects(mtlLib);
		}

		return mtlFunc;
	}
}

id<MTLRenderPipelineState> MVKCommandResourceFactory::newMTLRenderPipelineState(MTLRenderPipelineDescriptor* plDesc, MVKVulkanAPIDeviceObject* owner) {
	MVKDeferredCompileDiagnostics localDiag;
	MVKRenderPipelineCompiler* plc = new MVKRenderPipelineCompiler(owner);
	id<MTLRenderPipelineState> rps = plc->newMTLRenderPipelineState(plDesc, &localDiag);	// retained
	plc->destroy();
	localDiag.emit();
    return rps;
}

id<MTLRenderPipelineState> MVKCommandResourceFactory::compileAndReleaseMTLRenderPipelineState(MTLRenderPipelineDescriptor* plDesc,
																											  id<MTLFunction> vtxFunc,
																											  id<MTLFunction> fragFunc,
																											  MVKVulkanAPIDeviceObject* owner) {
	plDesc.vertexFunction = vtxFunc;
	plDesc.fragmentFunction = fragFunc;
	id<MTLRenderPipelineState> rps = (vtxFunc && fragFunc) ? newMTLRenderPipelineState(plDesc, owner) : nil;
	releaseMetalObjects(plDesc, vtxFunc, fragFunc);
	return rps;
}

id<MTLComputePipelineState> MVKCommandResourceFactory::compileAndReleaseMTLComputePipelineState(id<MTLFunction> mtlFunc,
																												MVKVulkanAPIDeviceObject* owner) {
	// Providing a function directly may cause issues with Metal shader validation layer object
	// management for some reason, so create a temporary pipeline descriptor to provide instead.
	MTLComputePipelineDescriptor* plDesc = [MTLComputePipelineDescriptor new];		// temp retain
	plDesc.computeFunction = mtlFunc;
	id<MTLComputePipelineState> cps = nil;
	if (mtlFunc) {
		MVKDeferredCompileDiagnostics localDiag;
		MVKComputePipelineCompiler* plc = new MVKComputePipelineCompiler(owner);
		cps = plc->newMTLComputePipelineState(plDesc, &localDiag);					// retained
		plc->destroy();
		localDiag.emit();
	}
	releaseMetalObjects(plDesc, mtlFunc);
	return cps;
}

id<MTLComputePipelineState> MVKCommandResourceFactory::newMTLComputePipelineState(const char* funcName,
																				  MVKVulkanAPIDeviceObject* owner) {
	return compileAndReleaseMTLComputePipelineState(newFunctionNamed(funcName), owner);
}


#pragma mark Construction

MVKCommandResourceFactory::MVKCommandResourceFactory(MVKDevice* device) : MVKBaseDeviceObject(device) {
	initMTLLibrary();
	initImageDeviceMemory();
}

// Initializes the Metal shaders used for command activity. When this image carries the
// build-time internal-shader metallib (dylib builds; see Scripts/gen_internal_metallib.sh),
// load it instead of paying an MSL front-end compile at every vkCreateDevice — on a cold
// Metal cache that compile includes the multi-hundred-ms compiler-service spin-up. The
// embedded library also carries the on-demand convert kernels and the RT scheduler.
// Builds without the section (static-library targets, upstream) keep the source path.
void MVKCommandResourceFactory::initMTLLibrary() {
    @autoreleasepool {
        NSError* err = nil;
		uint64_t startTime = getPerformanceTimestamp();

		static const char mvkImageMarker = 0;
		Dl_info dlInfo = {};
		unsigned long sectSize = 0;
		uint8_t* sectData = nullptr;
		if (dladdr(&mvkImageMarker, &dlInfo) && dlInfo.dli_fbase) {
			sectData = getsectiondata((const struct mach_header_64*)dlInfo.dli_fbase,
									  "__TEXT", "__mvk_metallib", &sectSize);
		}
		if (sectData && sectSize) {
			// The section lives in __TEXT and is immortal: hand Metal the bytes without copying.
			dispatch_data_t shdrData = dispatch_data_create(sectData, sectSize, NULL, ^{});
			auto mtlDev = getMTLDevice();
			@synchronized (mtlDev) {
				_mtlLibrary = [mtlDev newLibraryWithData: shdrData error: &err];	// retained
				[shdrData release];
			}
			if (_mtlLibrary && !err) {
				_mtlLibraryIsEmbedded = true;
				addPerformanceInterval(getPerformanceStats().shaderCompilation.mslLoad, startTime);
				return;
			}
			MVKLogError("Could not load embedded command shader library (Error code %li):\n%s. Falling back to runtime compile.",
						(long)(err ? err.code : 0), err ? err.localizedDescription.UTF8String : "unknown");
			if (_mtlLibrary) {
				releaseMetalObjects(_mtlLibrary);
				_mtlLibrary = nil;
			}
			err = nil;
		}

        MTLCompileOptions* opts = getDevice()->getMTLCompileOptions();
        auto mtlDev = getMTLDevice();
        @synchronized (mtlDev) {
            _mtlLibrary = [mtlDev newLibraryWithSource: _MVKStaticCmdShaderSource
                                               options: opts
                                                 error: &err];    // retained
        }
		MVKAssert( !err, "Could not compile command shaders (Error code %li):\n%s", (long)err.code, err.localizedDescription.UTF8String);
		addPerformanceInterval(getPerformanceStats().shaderCompilation.mslCompile, startTime);
    }
}

// Initializes the empty device memory used to back temporary VkImages.
void MVKCommandResourceFactory::initImageDeviceMemory() {
	VkMemoryAllocateInfo allocInfo = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = NULL,
		.allocationSize = 0,
		.memoryTypeIndex = _device->getVulkanMemoryTypeIndex(MTLStorageModePrivate),
	};
	// Invariant : internal transfer-image backing stays Tracked (forceTracked=true).
	const bool forceTracked = !mvkOccupancyTestUntrackedScratchPools();
	mvkLogOccupancyObs("scratch_pool kind=transfer_img hazard=%s\n", forceTracked ? "tracked" : "untracked");
	_transferImageMemory = _device->allocateMemory(&allocInfo, nullptr, forceTracked);
}

MVKCommandResourceFactory::~MVKCommandResourceFactory() {
	id<MTLFunction> baseNoOp = nil;
	std::unordered_map<uint32_t, id<MTLFunction>> maskNoOps;
	{
		std::lock_guard<std::mutex> lock(_noOpFragmentLock);
		baseNoOp = _noOpFragmentMTLFunction;
		_noOpFragmentMTLFunction = nil;
		maskNoOps.swap(_noOpFragmentSampleMaskCache);
	}
	if (baseNoOp) { releaseMetalObjects(baseNoOp); }
	for (auto& kv : maskNoOps) {
		if (kv.second) { releaseMetalObjects(kv.second); }
	}
	id<MTLFunction> meshSlabStub = nil;
	id<MTLFunction> meshICBStub = nil;
	{
		std::lock_guard<std::mutex> lock(_meshStubLock);
		meshSlabStub = _meshSlabObjectStubMTLFunction;
		_meshSlabObjectStubMTLFunction = nil;
		meshICBStub = _meshICBObjectStubMTLFunction;
		_meshICBObjectStubMTLFunction = nil;
	}
	if (meshSlabStub) { releaseMetalObjects(meshSlabStub); }
	if (meshICBStub) { releaseMetalObjects(meshICBStub); }
	if (_mtlLibrary) {
		releaseMetalObjects(_mtlLibrary);
		_mtlLibrary = nil;
	}
	if (_transferImageMemory) { _transferImageMemory->destroy(); }
}

