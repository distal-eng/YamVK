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

	plDesc.vertexFunction = vtxFunc;
	plDesc.fragmentFunction = fragFunc;
	plDesc.sampleCount = blitKey.dstSampleCount;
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

    id<MTLRenderPipelineState> rps = newMTLRenderPipelineState(plDesc, owner);

	[vtxFunc release];															// temp release
	[fragFunc release];															// temp release
	[plDesc release];															// temp release

	return rps;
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
	plDesc.vertexFunction = vtxFunc;
    plDesc.fragmentFunction = fragFunc;
	plDesc.sampleCount = attKey.mtlSampleCount;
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

	id<MTLRenderPipelineState> rps = newMTLRenderPipelineState(plDesc, owner);

	[vtxFunc release];															// temp release
	[fragFunc release];															// temp release
	[plDesc release];															// temp release

	return rps;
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
    const bool forceTracked = !false;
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
	if (false) {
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
		if (false) {
			return compileNoOpFragmentFromSource(
				@"#include <metal_stdlib>\n"
				"using namespace metal;\n"
				"fragment void mvkNoOpFragment() {}\n",
				@"mvkNoOpFragment",
				owner);
		}
		return newNoOpFragmentFunction();
	}
	if (false) {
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
	const bool forceTracked = !false;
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

