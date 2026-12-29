/*
 * SPIRVToMSLConverter.cpp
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
#include "SPIRVToMSLConverter.h"
#include "SPIRVReflection.h"
#include "MVKCommonEnvironment.h"
#include "MVKStrings.h"
#include "FileSupport.h"
#include "SPIRVSupport.h"
#include "GSToMeshTransform.h"
#include "CullDistanceToClipTransform.h"
#include "StageControlInlineTransform.h"
#include "FragmentInterfaceHarmonizeTransform.h"
#include <fstream>

using namespace mvk;
using namespace std;
using namespace spv;
using namespace SPIRV_CROSS_NAMESPACE;


#pragma mark -
#pragma mark SPIRVToMSLConversionConfiguration

// Maps MoltenVK's aliased stage-slot execution models (MeshEXT -> Geometry, TaskEXT -> Vertex)
// to the ExecutionModel tag used in resourceBindings, dynamicBufferDescriptors, and samplerRecordDescriptors.
static inline ExecutionModel mvkEffectiveResourceStage(ExecutionModel stage) {
	if (stage == ExecutionModelMeshEXT) { return ExecutionModelGeometry; }
	if (stage == ExecutionModelTaskEXT) { return ExecutionModelVertex; }
	return stage;
}

// Returns whether the container contains an item equal to the value.
template<class C, class T>
bool contains(const C& container, const T& val) {
	for (const T& cVal : container) { if (cVal == val) { return true; } }
	return false;
}

// Returns whether the vector contains the value (using a matches(T&) comparison member function). */
template<class T>
bool containsMatching(const vector<T>& vec, const T& val) {
    for (const T& vecVal : vec) { if (vecVal.matches(val)) { return true; } }
    return false;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionOptions::matches(const SPIRVToMSLConversionOptions& other) const {
	if (memcmp(&mslOptions, &other.mslOptions, sizeof(mslOptions)) != 0) { return false; }
	if (entryPointStage != other.entryPointStage) { return false; }
	if (entryPointName != other.entryPointName) { return false; }
	if (mslEntryPointNameOverride != other.mslEntryPointNameOverride) { return false; }
	if (rtEmbeddedAnyHitName != other.rtEmbeddedAnyHitName) { return false; }
	if (rtSoftwareTraversal != other.rtSoftwareTraversal) { return false; }
	if (tessPatchKind != other.tessPatchKind) { return false; }
	if (numTessControlPoints != other.numTessControlPoints) { return false; }
	if (shouldFlipVertexY != other.shouldFlipVertexY) { return false; }
	if (shouldFixupClipSpace != other.shouldFixupClipSpace) { return false; }
	if (gsMeshInputBufferIndex != other.gsMeshInputBufferIndex) { return false; }
	if (gsXfbParamsBufferIndex != other.gsXfbParamsBufferIndex) { return false; }
	if (gsXfbBufferIndexBase != other.gsXfbBufferIndexBase) { return false; }
	if (gsXfbCountsBufferIndex != other.gsXfbCountsBufferIndex) { return false; }
	if (gsRasterizationStream != other.gsRasterizationStream) { return false; }
	if (gsMeshPrimCountBufferIndex != other.gsMeshPrimCountBufferIndex) { return false; }
	if (gsProvokingVertexMode != other.gsProvokingVertexMode) { return false; }
	return true;
}

MVK_PUBLIC_SYMBOL string SPIRVToMSLConversionOptions::printMSLVersion(uint32_t mslVersion, bool includePatch) {
	string verStr;

	uint32_t major = mslVersion / 10000;
	verStr += to_string(major);

	uint32_t minor = (mslVersion - CompilerMSL::Options::make_msl_version(major)) / 100;
	verStr += ".";
	verStr += to_string(minor);

	if (includePatch) {
		uint32_t patch = mslVersion - CompilerMSL::Options::make_msl_version(major, minor);
		verStr += ".";
		verStr += to_string(patch);
	}

	return verStr;
}

MVK_PUBLIC_SYMBOL SPIRVToMSLConversionOptions::SPIRVToMSLConversionOptions() {
	// Explicitly set mslOptions to defaults over cleared memory to ensure all instances
	// have exactly the same memory layout when using memory comparison in matches().
	memset(&mslOptions, 0, sizeof(mslOptions));
	mslOptions = CompilerMSL::Options();

#if MVK_MACOS
	mslOptions.platform = CompilerMSL::Options::macOS;
#else
	mslOptions.platform = CompilerMSL::Options::iOS;
#endif

	mslOptions.pad_fragment_output_components = true;
}

MVK_PUBLIC_SYMBOL bool mvk::MSLShaderInterfaceVariable::matches(const mvk::MSLShaderInterfaceVariable& other) const {
	if (memcmp(&shaderVar, &other.shaderVar, sizeof(shaderVar)) != 0) { return false; }
	if (binding != other.binding) { return false; }
	if (prevStageBaseType != other.prevStageBaseType) { return false; }
	return true;
}

MVK_PUBLIC_SYMBOL mvk::MSLShaderInterfaceVariable::MSLShaderInterfaceVariable() {
	// Explicitly set shaderVar to defaults over cleared memory to ensure all instances
	// have exactly the same memory layout when using memory comparison in matches().
	memset(&shaderVar, 0, sizeof(shaderVar));
	shaderVar = SPIRV_CROSS_NAMESPACE::MSLShaderInterfaceVariable();
}

// If requiresConstExprSampler is false, constExprSampler can be ignored
MVK_PUBLIC_SYMBOL bool mvk::MSLResourceBinding::matches(const MSLResourceBinding& other) const {
	if (memcmp(&resourceBinding, &other.resourceBinding, sizeof(resourceBinding)) != 0) { return false; }
	if (requiresConstExprSampler != other.requiresConstExprSampler) { return false; }
	if (isInlineUniformBlock != other.isInlineUniformBlock) { return false; }
	if (requiresConstExprSampler) {
		if (memcmp(&constExprSampler, &other.constExprSampler, sizeof(constExprSampler)) != 0) { return false; }
	}
	return true;
}

MVK_PUBLIC_SYMBOL mvk::MSLResourceBinding::MSLResourceBinding() {
	// Explicitly set resourceBinding and constExprSampler to defaults over cleared memory to ensure
	// all instances have exactly the same memory layout when using memory comparison in matches().
	memset(&resourceBinding, 0, sizeof(resourceBinding));
	resourceBinding = SPIRV_CROSS_NAMESPACE::MSLResourceBinding();
	memset(&constExprSampler, 0, sizeof(constExprSampler));
	constExprSampler = SPIRV_CROSS_NAMESPACE::MSLConstexprSampler();
}

MVK_PUBLIC_SYMBOL bool mvk::DescriptorBinding::matches(const mvk::DescriptorBinding& other) const {
	if (stage != other.stage) { return false; }
	if (descriptorSet != other.descriptorSet) { return false; }
	if (binding != other.binding) { return false; }
	if (index != other.index) { return false; }
	return true;
}

MVK_PUBLIC_SYMBOL bool mvk::SamplerRecordDescriptor::matches(const mvk::SamplerRecordDescriptor& other) const {
	if (stage != other.stage) { return false; }
	if (descriptorSet != other.descriptorSet) { return false; }
	if (binding != other.binding) { return false; }
	if (isConstant != other.isConstant) { return false; }
	if (indexOrWord0 != other.indexOrWord0) { return false; }
	if (isConstant && word1 != other.word1) { return false; }
	return true;
}

MVK_PUBLIC_SYMBOL bool mvk::MSLFramebufferFetchSlotMap::isIdentity() const {
	if (subpassInputCount != 0) { return false; }
	for (uint8_t i = 0; i < 8; i++) {
		if (fragOutputColorSlots[i] != i) { return false; }
	}
	return true;
}

MVK_PUBLIC_SYMBOL bool mvk::MSLFramebufferFetchSlotMap::matches(const mvk::MSLFramebufferFetchSlotMap& other) const {
	if (subpassInputCount != other.subpassInputCount) { return false; }
	if (memcmp(fragOutputColorSlots, other.fragOutputColorSlots, sizeof(fragOutputColorSlots)) != 0) { return false; }
	const uint8_t cnt = (subpassInputCount <= 8) ? subpassInputCount : 8;
	for (uint8_t i = 0; i < cnt; i++) {
		if (subpassInputs[i].inputIndex != other.subpassInputs[i].inputIndex ||
			subpassInputs[i].metalColorIndex != other.subpassInputs[i].metalColorIndex) {
			return false;
		}
	}
	return true;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::stageSupportsVertexAttributes() const {
	return (options.entryPointStage == ExecutionModelVertex ||
			options.entryPointStage == ExecutionModelTessellationControl ||
			options.entryPointStage == ExecutionModelTessellationEvaluation);
}

// Check them all in case inactive VA's duplicate locations used by active VA's.
MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::isShaderInputLocationUsed(uint32_t location) const {
    for (auto& si : shaderInputs) {
        if ((si.shaderVar.location == location) && si.outIsUsedByShader) { return true; }
    }
    return false;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::isShaderInputBuiltInUsed(spv::BuiltIn builtin) const {
    for (auto& si : shaderInputs) {
        if ((si.shaderVar.builtin == builtin) && si.outIsUsedByShader) { return true; }
    }
    return false;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::isShaderOutputLocationUsed(uint32_t location) const {
    for (auto& so : shaderOutputs) {
        if ((so.shaderVar.location == location) && so.outIsUsedByShader) { return true; }
    }
    return false;
}

MVK_PUBLIC_SYMBOL uint32_t SPIRVToMSLConversionConfiguration::countShaderInputsAt(uint32_t binding) const {
	uint32_t siCnt = 0;
	for (auto& si : shaderInputs) {
		if ((si.binding == binding) && si.outIsUsedByShader) { siCnt++; }
	}
	return siCnt;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::isResourceUsed(ExecutionModel stage, uint32_t descSet, uint32_t binding) const {
	for (auto& rb : resourceBindings) {
		auto& rbb = rb.resourceBinding;
		if (rbb.stage == stage && rbb.desc_set == descSet && rbb.binding == binding) {
			return rb.outIsUsedByShader;
		}
	}
	return false;
}

MVK_PUBLIC_SYMBOL void SPIRVToMSLConversionConfiguration::markAllInterfaceVarsAndResourcesUsed() {
	for (auto& si : shaderInputs) { si.outIsUsedByShader = true; }
	for (auto& so : shaderOutputs) { so.outIsUsedByShader = true; }
	for (auto& rb : resourceBindings) { rb.outIsUsedByShader = true; }
}

// A single SPIRVToMSLConversionConfiguration instance is used for all pipeline shader stages,
// and the resources can be spread across these shader stages. To improve cache hits when using
// this function to find a cached shader for a particular shader stage, only consider the resources
// that are used in that shader stage. By contrast, discreteDescriptorSet apply across all stages,
// and shaderInputs and shaderOutputs are populated before each stage, so neither needs to be filtered by stage here.
MVK_PUBLIC_SYMBOL bool SPIRVToMSLConversionConfiguration::matches(const SPIRVToMSLConversionConfiguration& other) const {

    if ( !options.matches(other.options) ) { return false; }

	// Emulated geometry shader: the feeder-output mask changes the generated capture struct, so it is part
	// of conversion identity. MoltenVK builds the list deterministically (ascending reflection
	// order), so plain equality suffices.
	if (gsMaskedVertexOutputLocComps != other.gsMaskedVertexOutputLocComps) { return false; }
	if (gsMaskVertexOutputBuiltins != other.gsMaskVertexOutputBuiltins) { return false; }
	if (gsKeptVertexOutputBuiltins != other.gsKeptVertexOutputBuiltins) { return false; }
	if (gsSuppressCullToClipLowering != other.gsSuppressCullToClipLowering) { return false; }
	if (sizedBufferDescriptorSetMask != other.sizedBufferDescriptorSetMask) { return false; }
	if (elementMajorPlanarDescriptorSetMask != other.elementMajorPlanarDescriptorSetMask) { return false; }
	if (prevStageOutputsComplete != other.prevStageOutputsComplete) { return false; }
	// Baked spec-constant values change the emitted interface structs (member counts), so they
	// are part of conversion identity. MVKShaderModule builds the list sorted by constant ID,
	// so plain equality suffices.
	if (fixedSpecConstants != other.fixedSpecConstants) { return false; }
	if ( !fbFetchSlotMap.matches(other.fbFetchSlotMap) ) { return false; }

	const ExecutionModel srStage = mvkEffectiveResourceStage(options.entryPointStage);

	for (const auto& si : shaderInputs) {
		if (si.outIsUsedByShader && !containsMatching(other.shaderInputs, si)) { return false; }
	}
	for (const auto& si : other.shaderInputs) {
		if (si.outIsUsedByShader && !containsMatching(shaderInputs, si)) { return false; }
	}

	for (const auto& so : shaderOutputs) {
		if (so.outIsUsedByShader && !containsMatching(other.shaderOutputs, so)) { return false; }
	}
	for (const auto& so : other.shaderOutputs) {
		if (so.outIsUsedByShader && !containsMatching(shaderOutputs, so)) { return false; }
	}

	for (const auto& rb : resourceBindings) {
		if (rb.resourceBinding.stage == srStage &&
			rb.outIsUsedByShader &&
			!containsMatching(other.resourceBindings, rb)) { return false; }
	}
	for (const auto& rb : other.resourceBindings) {
		if (rb.resourceBinding.stage == srStage &&
			rb.outIsUsedByShader &&
			!containsMatching(resourceBindings, rb)) { return false; }
	}

	auto hasExplicitBinding = [](const vector<MSLResourceBinding>& list, const MSLFallbackUsedBinding& fb) {
		for (const auto& rb : list) {
			if (fb.matchesExplicit(rb.resourceBinding)) { return true; }
		}
		return false;
	};
	for (const auto& fb : outFallbackUsedBindings) {
		if (fb.stage == srStage && hasExplicitBinding(other.resourceBindings, fb)) { return false; }
	}
	for (const auto& fb : other.outFallbackUsedBindings) {
		if (fb.stage == srStage && hasExplicitBinding(resourceBindings, fb)) { return false; }
	}
	if (options.mslOptions.argument_buffers) {
		for (const auto& db : dynamicBufferDescriptors) {
			if (db.stage == srStage &&
				!containsMatching(other.dynamicBufferDescriptors, db)) { return false; }
		}
		for (const auto& db : other.dynamicBufferDescriptors) {
			if (db.stage == srStage &&
				!containsMatching(dynamicBufferDescriptors, db)) { return false; }
		}
	}

	for (const auto& sr : samplerRecordDescriptors) {
		if (sr.stage == srStage &&
			!containsMatching(other.samplerRecordDescriptors, sr)) { return false; }
	}
	for (const auto& sr : other.samplerRecordDescriptors) {
		if (sr.stage == srStage &&
			!containsMatching(samplerRecordDescriptors, sr)) { return false; }
	}

	if (options.mslOptions.argument_buffers) {
		for (uint32_t dsIdx : discreteDescriptorSets) {
			if ( !contains(other.discreteDescriptorSets, dsIdx)) { return false; }
		}
		for (uint32_t dsIdx : other.discreteDescriptorSets) {
			if ( !contains(discreteDescriptorSets, dsIdx)) { return false; }
		}
	}

    return true;
}


MVK_PUBLIC_SYMBOL void SPIRVToMSLConversionConfiguration::alignWith(const SPIRVToMSLConversionConfiguration& srcContext) {

	for (auto& si : shaderInputs) {
		si.outIsUsedByShader = false;
		for (auto& srcSI : srcContext.shaderInputs) {
			if (si.matches(srcSI)) { si.outIsUsedByShader = srcSI.outIsUsedByShader; }
		}
	}

	for (auto& so : shaderOutputs) {
		so.outIsUsedByShader = false;
		for (auto& srcSO : srcContext.shaderOutputs) {
			if (so.matches(srcSO)) { so.outIsUsedByShader = srcSO.outIsUsedByShader; }
		}
	}

    for (auto& rb : resourceBindings) {
        rb.outIsUsedByShader = false;
        for (auto& srcRB : srcContext.resourceBindings) {
			if (rb.matches(srcRB)) {
				rb.outIsUsedByShader = srcRB.outIsUsedByShader;
			}
        }
    }

	outFallbackUsedBindings = srcContext.outFallbackUsedBindings;
}


#pragma mark -
#pragma mark SPIRVToMSLConverter

MVK_PUBLIC_SYMBOL void SPIRVToMSLConverter::setSPIRV(const uint32_t* spirvCode, size_t length) {
	if (spirvCode && length > 0) {
		_spirv = std::make_shared<const std::vector<uint32_t>>(spirvCode, spirvCode + length);
	} else {
		_spirv.reset();
	}
}

// Conservative MSL-natural size/alignment of a SPIR-V type (RT payloads, HitAttributes, and
// TaskPayloadWorkgroupEXT): 3-component vectors count as 4 (MSL float3 is 16 bytes), matrices as
// column arrays, arrays peel outermost-last and apply evaluated SpecId/OpSpecConstantOp bounds.
// When honorExplicitLayout is true, explicit SPIR-V ArrayStride, Offset, and MatrixStride
// decorations are folded via std::max so undecorated GLSL payload structs and explicit-layout
// DXIL/Slang structs share one path without throwing. Uses uint64_t arithmetic clamped to
// UINT32_MAX so huge arrays cannot wrap modulo 2^32 past maxTaskPayloadSize checks.
static uint32_t mvkNaturalSPIRVTypeSize(const SPIRV_CROSS_NAMESPACE::Compiler& compiler,
										uint32_t typeID,
										uint32_t& alignOut,
										bool honorExplicitLayout,
										uint64_t leafMatrixFloorBytes = 0,
										bool inStruct = false,
										bool rowMajor = false) {
	using namespace SPIRV_CROSS_NAMESPACE;
	const auto& type = compiler.get_type(typeID);

	if (!type.array.empty()) {
		uint32_t dimCount = 1;
		if (type.array_size_literal.back()) {
			dimCount = type.array.back();
		} else if (mvkMaybeGetSPV<SPIRConstant>(compiler, type.array.back()) ||
		           mvkMaybeGetSPV<SPIRConstantOp>(compiler, type.array.back())) {
			dimCount = compiler.evaluate_constant_u32(type.array.back());
		}
		uint32_t elemAlign = 0;
		uint64_t elemSize = mvkNaturalSPIRVTypeSize(compiler, type.parent_type, elemAlign, honorExplicitLayout, leafMatrixFloorBytes, inStruct, rowMajor);
		elemAlign = std::max(elemAlign, 1u);
		uint64_t stride = (elemSize + elemAlign - 1) / elemAlign * elemAlign;
		if (honorExplicitLayout && compiler.has_decoration(typeID, spv::DecorationArrayStride)) {
			stride = std::max<uint64_t>(stride, compiler.get_decoration(typeID, spv::DecorationArrayStride));
		}
		alignOut = elemAlign;
		uint64_t count = std::max(dimCount, 1u);
		if (stride > 0 && count > UINT32_MAX / stride) { return UINT32_MAX; }
		return (uint32_t)(stride * count);
	}
	if (type.pointer) {
		alignOut = 8;
		return 8;
	}
	if (type.basetype == SPIRType::Struct) {
		if (type.member_types.empty()) {
			alignOut = 1;
			return 1;
		}
		uint64_t endOffset = 0;
		uint32_t maxAlign = 1;
		for (uint32_t mbrIdx = 0; mbrIdx < type.member_types.size(); mbrIdx++) {
			uint32_t mbrTypeID = type.member_types[mbrIdx];
			bool mbrRowMajor = compiler.has_member_decoration(type.self, mbrIdx, spv::DecorationRowMajor);
			uint64_t matFloor = 0;
			if (honorExplicitLayout && compiler.has_member_decoration(type.self, mbrIdx, spv::DecorationMatrixStride)) {
				const auto& mbrType = compiler.get_type(mbrTypeID);
				uint64_t matStride = compiler.get_member_decoration(type.self, mbrIdx, spv::DecorationMatrixStride);
				uint64_t matCols = mbrRowMajor ? mbrType.vecsize : mbrType.columns;
				matFloor = matStride * std::max<uint64_t>(matCols, 1u);
			}
			uint32_t mbrAlign = 0;
			uint64_t mbrSize = mvkNaturalSPIRVTypeSize(compiler, mbrTypeID, mbrAlign, honorExplicitLayout, matFloor, true, mbrRowMajor);
			mbrAlign = std::max(mbrAlign, 1u);
			uint64_t offset = (endOffset + mbrAlign - 1) / mbrAlign * mbrAlign;
			if (honorExplicitLayout && compiler.has_member_decoration(type.self, mbrIdx, spv::DecorationOffset)) {
				uint64_t explicitOffset = compiler.get_member_decoration(type.self, mbrIdx, spv::DecorationOffset);
				offset = std::max(offset, explicitOffset);
			}
			endOffset = (offset > UINT32_MAX - mbrSize) ? (uint64_t)UINT32_MAX : std::max(endOffset, offset + mbrSize);
			maxAlign = std::max(maxAlign, mbrAlign);
		}
		alignOut = maxAlign;
		uint64_t total = (endOffset + maxAlign - 1) / maxAlign * maxAlign;
		return (uint32_t)std::min<uint64_t>(total, UINT32_MAX);
	}
	uint32_t scalarSize = (type.basetype == SPIRType::Boolean && inStruct) ? 2u : std::max(type.width / 8, 1u);
	uint32_t mslVecSize = (rowMajor && type.columns > 1) ? type.columns : type.vecsize;
	uint32_t mslCols = (rowMajor && type.columns > 1) ? type.vecsize : std::max(type.columns, 1u);
	uint32_t comps = mslVecSize == 3 ? 4 : mslVecSize;
	comps = std::max(comps, 1u);
	alignOut = scalarSize * comps;
	uint64_t total = std::max<uint64_t>((uint64_t)alignOut * mslCols, leafMatrixFloorBytes);
	return (uint32_t)std::min<uint64_t>(total, UINT32_MAX);
}

// Computes the TaskPayloadWorkgroupEXT byte size of the compiled TaskEXT module after
// fixedSpecConstants have already been applied to pMSLCompiler's IR. Replaces the broken
// get_active_interface_variables() + get_declared_struct_size() query: SPIRV-Cross excludes
// TaskPayloadWorkgroupEXT from storage_class_is_interface(), and get_declared_struct_size()
// throws on GLSL taskPayloadSharedEXT structs lacking DecorationOffset.
static uint32_t mvkReflectTaskPayloadByteSize(const SPIRV_CROSS_NAMESPACE::CompilerMSL& compiler,
											  const mvk::SPIRVToMSLConversionConfiguration& shaderConfig) {
	using namespace SPIRV_CROSS_NAMESPACE;
	auto varPayloadSize = [&](uint32_t vid) -> uint32_t {
		const auto& varType = compiler.get_type_from_variable(vid);
		uint32_t dataTypeID = (varType.pointer && varType.parent_type)
			? varType.parent_type
			: variant_get<SPIRVariable>(compiler.get_ir().ids[vid]).basetype;
		uint32_t align = 1;
		return mvkNaturalSPIRVTypeSize(compiler, dataTypeID, align, true);
	};

	uint32_t payloadSize = 0;
	if (shaderConfig.options.hasEntryPoint()) {
		const std::string& epName = shaderConfig.options.mslEntryPointNameOverride.empty()
			? shaderConfig.options.entryPointName
			: shaderConfig.options.mslEntryPointNameOverride;
		const auto& ep = compiler.get_entry_point(epName, shaderConfig.options.entryPointStage);
		std::unordered_set<uint32_t> epPayloadVars;
		// Populate epPayloadVars exclusively from instructions statically reachable from
		// ep.self (not unconditionally from ep.interface_variables) so SPIR-V 1.4+ task shaders that
		// declare an unreferenced TaskPayloadWorkgroupEXT variable reflect 0 B instead of reserving
		// up to 16 KiB of AGX object->mesh payload ring memory, while still finding all live
		// references in pre-1.4 and 1.4+ modules without pulling in sibling entry-point variables.
		const auto& ir = compiler.get_ir();
		std::unordered_set<uint32_t> visitedFuncs;
		std::vector<uint32_t> worklist;
		if (ep.self && visitedFuncs.insert(ep.self).second) { worklist.push_back(ep.self); }
		auto recordPayloadVar = [&](uint32_t candID) {
			if (candID < ir.ids.size()) {
				if (const auto* pVar = mvkMaybeGetSPV<SPIRVariable>(compiler, candID)) {
					if (pVar->storage == spv::StorageClassTaskPayloadWorkgroupEXT) {
						epPayloadVars.insert(candID);
					}
				}
			}
		};
		while (!worklist.empty()) {
			uint32_t fnID = worklist.back();
			worklist.pop_back();
			const auto* pFn = mvkMaybeGetSPV<SPIRFunction>(compiler, fnID);
			if (!pFn) { continue; }
			for (uint32_t blkID : pFn->blocks) {
				const auto* pBlk = mvkMaybeGetSPV<SPIRBlock>(compiler, blkID);
				if (!pBlk) { continue; }
				// spirv_parser.cpp moves OpEmitMeshTasksEXT and OpPhi out of pBlk->ops into
				// pBlk->mesh.payload and pBlk->phi_variables, so inspect those fields directly.
				if (pBlk->terminator == SPIRBlock::EmitMeshTasks && pBlk->mesh.payload) {
					recordPayloadVar(pBlk->mesh.payload);
				}
				for (const auto& phi : pBlk->phi_variables) {
					recordPayloadVar(phi.local_variable);
					recordPayloadVar(phi.function_variable);
				}
				for (const auto& instr : pBlk->ops) {
					if (instr.is_embedded()) { continue; }
					const uint32_t* ops = ir.spirv.data() + instr.offset;
					switch (instr.op) {
						case spv::OpFunctionCall:
							if (instr.length >= 3) {
								uint32_t callee = ops[2];
								if (callee && visitedFuncs.insert(callee).second) { worklist.push_back(callee); }
								for (uint32_t k = 3; k < instr.length; k++) { recordPayloadVar(ops[k]); }
							}
							break;
						case spv::OpStore:
						case spv::OpAtomicStore:
						case spv::OpAtomicFlagClear:
							if (instr.length >= 1) { recordPayloadVar(ops[0]); }
							break;
						case spv::OpCopyMemory:
						case spv::OpCopyMemorySized:
							if (instr.length >= 2) { recordPayloadVar(ops[0]); recordPayloadVar(ops[1]); }
							break;
						case spv::OpSelect:
							if (instr.length >= 5) { recordPayloadVar(ops[3]); recordPayloadVar(ops[4]); }
							break;
						case spv::OpLoad:
						case spv::OpAccessChain:
						case spv::OpInBoundsAccessChain:
						case spv::OpPtrAccessChain:
						case spv::OpInBoundsPtrAccessChain:
						case spv::OpCopyObject:
						case spv::OpArrayLength:
						case spv::OpAtomicLoad:
						case spv::OpAtomicExchange:
						case spv::OpAtomicCompareExchange:
						case spv::OpAtomicCompareExchangeWeak:
						case spv::OpAtomicIIncrement:
						case spv::OpAtomicIDecrement:
						case spv::OpAtomicIAdd:
						case spv::OpAtomicISub:
						case spv::OpAtomicSMin:
						case spv::OpAtomicUMin:
						case spv::OpAtomicSMax:
						case spv::OpAtomicUMax:
						case spv::OpAtomicAnd:
						case spv::OpAtomicOr:
						case spv::OpAtomicXor:
						case spv::OpAtomicFAddEXT:
						case spv::OpAtomicFMinEXT:
						case spv::OpAtomicFMaxEXT:
						case spv::OpAtomicFlagTestAndSet:
							if (instr.length >= 3) { recordPayloadVar(ops[2]); }
							break;
						default:
							break;
					}
				}
			}
		}
		for (uint32_t vid : epPayloadVars) {
			payloadSize = std::max(payloadSize, varPayloadSize(vid));
		}
	} else {
		compiler.get_ir().for_each_typed_id<SPIRVariable>([&](uint32_t vid, const SPIRVariable& var) {
			if (var.storage != spv::StorageClassTaskPayloadWorkgroupEXT) { return; }
			payloadSize = std::max(payloadSize, varPayloadSize(vid));
		});
	}
	return payloadSize;
}

// Mesh shader (VK_EXT_mesh_shader): an APP-supplied MeshEXT/TaskEXT module takes the STOCK
// spirv-cross mesh/object path (no GS transform). Runs the mandatory pre-compile fixups + reflection
// + structured rejects (never garbage). Must be called AFTER set_entry_point and BEFORE compile().
// Returns false (with resultLog set) on a structured reject.
static bool prepareAppMeshModule(CompilerMSL* pMSLCompiler,
								 SPIRVToMSLConversionConfiguration& shaderConfig,
								 SPIRVToMSLConversionResult& conversionResult) {
	const bool isMesh = (shaderConfig.options.entryPointStage == ExecutionModelMeshEXT);

	if (isMesh) {
		// Declared output caps. Metal mesh<> compiles to <=256 verts / <=512 prims; we advertise the
		// spec minima 256/256, so a module exceeding either exceeds the advertised limit -> reject.
		uint32_t outV = pMSLCompiler->get_execution_mode_argument(ExecutionModeOutputVertices);
		uint32_t outP = pMSLCompiler->get_execution_mode_argument(ExecutionModeOutputPrimitivesEXT);
		if (outV > 256) {
			conversionResult.resultLog += "\nMesh shader declares " + std::to_string(outV) +
				" output vertices, exceeding the maxMeshOutputVertices limit (256).\n";
			return false;
		}
		if (outP > 256) {
			conversionResult.resultLog += "\nMesh shader declares " + std::to_string(outP) +
				" output primitives, exceeding the maxMeshOutputPrimitives limit (256).\n";
			return false;
		}

		pMSLCompiler->update_active_builtins();
		// gl_DrawID in the mesh stage: the stock backend's spvDrawIndex emulation works here since
		// the wrapper's local matches the variable's declared type (an int-vs-uint argument-lift mismatch
		// was an int-vs-uint arg-lift mismatch, fixed in spirv_msl.cpp); needsDrawId reflection below
		// makes MoltenVK bind the per-draw index buffer at the mesh stage.
		// Per-primitive shading rate is not exposed (primitiveFragmentShadingRateMeshShader = 0).
		if (pMSLCompiler->has_active_builtin(BuiltInPrimitiveShadingRateKHR, StorageClassOutput)) {
			conversionResult.resultLog += "\nMesh shader writes PrimitiveShadingRate, which is not "
				"supported (primitiveFragmentShadingRateMeshShader is not enabled).\n";
			return false;
		}
	} else {
		// TASK (Metal object) stage. Reflect the TaskPayloadWorkgroupEXT
		// byte size for the PSO's payloadMemoryLength (0 when no payload is declared so Metal does
		// not reserve 16 KiB per object threadgroup unnecessarily). Metal caps the payload at 16384
		// (matching maxTaskPayloadSize); reject a larger declared payload rather than
		// let the PSO fail with Metal's message.
		uint32_t payloadSize = mvkReflectTaskPayloadByteSize(*pMSLCompiler, shaderConfig);
		if (payloadSize > 16384) {
			conversionResult.resultLog += "\nTask shader declares a " + std::to_string(payloadSize) +
				"-byte payload, exceeding the maxTaskPayloadSize limit (16384).\n";
			return false;
		}
		conversionResult.resultInfo.taskPayloadSize = payloadSize;
	}
	// NOTE: arrayed (T x[][N]) / matrix (matN) per-vertex/primitive outputs (composite-IO
	// upstream FIXME) currently fall through to a clean Metal compile error at PSO creation (a
	// pipeline failure, not garbage); a dedicated structured reject is a documented refinement.
	return true;
}

MVK_PUBLIC_SYMBOL bool SPIRVToMSLConverter::convert(SPIRVToMSLConversionConfiguration& shaderConfig,
													SPIRVToMSLConversionResult& conversionResult,
													bool shouldLogSPIRV,
													bool shouldLogMSL,
                                                    bool shouldLogGLSL) {

	// Uncomment to write SPIR-V to file as a debugging aid
//	ofstream spvFile("spirv.spv", ios::binary);
//	spvFile.write((char*)_spirv.data(), _spirv.size() << 2);
//	spvFile.close();

	if (shouldLogSPIRV) { logSPIRV(conversionResult.resultLog, "Converting"); }

	// Fork pre-passes (GS->mesh, cull->clip, RT/Task helper inlining, fragment-input harmonization)
	// REWRITE the module for THIS conversion's configuration, so they operate lazily copy-on-write
	// on `mutableSpirv` ONLY when a pre-pass actually rewrites the module; unmodified modules stay
	// zero-copy on the shared immutable `_spirv` snapshot.
	const std::vector<uint32_t>& origSpirv = getSPIRV();
	std::vector<uint32_t> mutableSpirv;
	auto activeSpirv = [&]() -> const std::vector<uint32_t>& {
		return mutableSpirv.empty() ? origSpirv : mutableSpirv;
	};
	auto ensureMutableSpirv = [&]() -> std::vector<uint32_t>& {
		if (mutableSpirv.empty()) { mutableSpirv = origSpirv; }
		return mutableSpirv;
	};

	// Always restore entryPointStage (Geometry -> MeshEXT flip) on every return or exception path.
	struct MVKScopedEntryPointStageRestore {
		ExecutionModel& stageRef;
		ExecutionModel origStage;
		explicit MVKScopedEntryPointStageRestore(ExecutionModel& s) : stageRef(s), origStage(s) {}
		~MVKScopedEntryPointStageRestore() { stageRef = origStage; }
	};
	MVKScopedEntryPointStageRestore entryPointStageGuard(shaderConfig.options.entryPointStage);

	CompilerMSL* pMSLCompiler = nullptr;
	bool wasConverted = true;

	// Emulated geometry shader: state carried from the GS->mesh lowering (below) to the resource-binding step.
	bool gsLoweredToMesh = false;
	ExecutionModel gsOriginalStage = ExecutionModelMax;   // the pre-flip stage (Geometry) for binding matching
	uint32_t gsSyntheticDescriptorSet = 0;                // where the transform put its input SSBO / primCount UBO

	// Cull-to-clip lowering: the cull->clip pass reports which clip elements are CULL-born; the MSL
	// backend saturates them at end of main so the hardware slot gets cull, not clip, semantics.
	uint32_t cullSatFirst = 0xFFFFFFFFu, cullSatEnd = 0;
	shaderConfig.outFallbackUsedBindings.clear();
	conversionResult.resultInfo.needsSamplerRecordsBuffer = false;
	conversionResult.resultInfo.needsRobustZeroBuffer = false;
	conversionResult.resultInfo.emitsMeshSlabDispatch = false;
	conversionResult.resultInfo.needsMeshSlabSpecConstant = false;
	conversionResult.resultInfo.meshSlabSpecConstantID = 0;

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
	try {
#endif
		// Emulated geometry shader: a geometry shader is first lowered to a VK_EXT_mesh_shader module by the
		// first-party SPIR-V transform, then consumed by the STOCK CompilerMSL mesh path (its 2a/2b
		// geometry guard stays frozen as defense-in-depth; after the transform the module is MeshEXT,
		// so the guard never fires). An unsupported GS class is a structured conversion error, never
		// garbage. (Dormant until Increment 4 flips geometryShader; the VS feeder + draw/PSO wiring
		// that consume gsMeshThreadsPerThreadgroup / gsInputVertsPerPrim land in the rest of Increment 3.)
		if (shaderConfig.options.entryPointStage == ExecutionModelGeometry) {
			mvk::GSToMeshConfig gsCfg;
			// CompilerMSL is the single authoritative owner of fixup_clipspace and
			// flip_vert_y for MeshEXT (both native app-mesh and lowered GS->Mesh).
			gsCfg.fixupClipSpace = false;
			gsCfg.entryPointName = shaderConfig.options.entryPointName;
			gsCfg.fixedSpecConstants = shaderConfig.fixedSpecConstants;
			gsCfg.demoteFp64ToFp32 = shaderConfig.options.mslOptions.demote_fp64_to_fp32;
			gsCfg.provokingVertexMode = shaderConfig.options.gsProvokingVertexMode;
			gsCfg.rasterizationStream = shaderConfig.options.gsRasterizationStream;   // multi-stream
			if ( !mvk::transformGeometryToMesh(ensureMutableSpirv(), gsCfg) ) {
				conversionResult.resultLog += "\nGeometry-shader lowering failed: " + gsCfg.errorMsg + "\n";
				return false;
			}
			gsOriginalStage = ExecutionModelGeometry;
			shaderConfig.options.entryPointStage = ExecutionModelMeshEXT;   // the module is now a mesh shader
			gsLoweredToMesh = true;
			gsSyntheticDescriptorSet = gsCfg.syntheticDescriptorSet;
			conversionResult.resultInfo.gsMeshThreadsPerThreadgroup = gsCfg.batchSize;
			conversionResult.resultInfo.gsInputVertsPerPrim = gsCfg.inputVertsPerPrim;
			conversionResult.resultInfo.gsInputRecordStride = gsCfg.inputRecordStride;
			conversionResult.resultInfo.gsRecordNodes = std::move(gsCfg.recordNodes);
			conversionResult.resultInfo.gsInputIsAdjacency = gsCfg.inputIsAdjacency;
			conversionResult.resultInfo.gsInvocations = static_cast<uint8_t>(std::min<uint32_t>(gsCfg.invocations, 255u));
			conversionResult.resultInfo.gsInputBuiltins = gsCfg.inputBuiltins;
			conversionResult.resultInfo.gsInputClipDistances = gsCfg.inputClipDistances;
			conversionResult.resultInfo.gsInputCullDistances = gsCfg.inputCullDistances;
			// Transform feedback: the lowered module captures to transform-feedback buffers.
			conversionResult.resultInfo.gsHasXfb = gsCfg.hasXfb;
			conversionResult.resultInfo.gsXfbDynamic = gsCfg.hasXfb && gsCfg.dynamicEmit;   // multi-stream
			for (uint32_t b = 0; b < 4; ++b) { conversionResult.resultInfo.gsXfbStrides[b] = gsCfg.xfbStrides[b]; }
			conversionResult.resultInfo.gsXfbVertsPerOutPrim = gsCfg.xfbVertsPerOutPrim;
			conversionResult.resultInfo.gsXfbRecordsPerInputPrim = gsCfg.xfbRecordsPerInputPrim;
			for (uint32_t b = 0; b < 4; ++b) {   // per-buffer stream + per-stream records
				conversionResult.resultInfo.gsXfbBufferStream[b] = gsCfg.xfbBufferStream[b];
				conversionResult.resultInfo.gsXfbStreamRecordsPerInputPrim[b] = gsCfg.xfbStreamRecordsPerInputPrim[b];
			}
		}
		// Cull-to-clip lowering tier A: for plain (non-geometry) graphics stages, lower BuiltIn
		// CullDistance onto the hardware clip path — Metal has no cull distance, and the stock
		// backend's vertex-stage cull codegen does not compile. The geometry path deliberately
		// does NOT use this: a GS's gl_CullDistance rides the mesh transform's per-primitive
		// CullPrimitiveEXT above (correct Vulkan cull semantics) — and therefore EVERY stage of
		// an emulated-geometry pipeline skips the merge (gsSuppressCullToClipLowering): the
		// feeder VS captures, and the fragment stage consumes, the raw unmerged clip/cull
		// interface the GS declares (gl_in plumb-through + raw user(cull) mesh varyings).
		// A raw-decoration scan keeps the common no-cull module near-free; an unsupported shape
		// is a structured conversion error (-> pipeline error), never garbage.
		// The app mesh stage joins the plain stages here: its per-vertex CullDistance members
		// otherwise ride inert user(cullN) varyings and nothing ever culls
		// (mesh_shader.ext.builtin.cull_distance render mismatch). The merged module's saturation
		// runs in the mesh copy-out's [[clip_distance]] twin store, not the raster epilogue.
		else if ((shaderConfig.options.entryPointStage == ExecutionModelVertex ||
				  shaderConfig.options.entryPointStage == ExecutionModelTessellationControl ||
				  shaderConfig.options.entryPointStage == ExecutionModelTessellationEvaluation ||
				  shaderConfig.options.entryPointStage == ExecutionModelMeshEXT ||
				  shaderConfig.options.entryPointStage == ExecutionModelFragment) &&
				 !shaderConfig.gsSuppressCullToClipLowering) {
			if (mvk::hasCullDistanceDecoration(activeSpirv())) {
				std::string c2cErr;
				if (mvk::transformCullDistanceToClip(activeSpirv(), mutableSpirv, c2cErr,
													 &cullSatFirst, &cullSatEnd,
													 &shaderConfig.fixedSpecConstants) == mvk::CullToClipResult::Error) {
					conversionResult.resultLog += "\nCull-distance lowering failed: " + c2cErr + "\n";
					return false;
				}
			}
		}
		// a trace/execute-callable/report/ignore/terminate op in a non-inlined
		// helper cannot be lowered (it needs entry-scope dispatch state, and ignore/terminate
		// must return from the stage) — inline the module's calls first. Every other RT module
		// keeps its helpers non-inlined (real DXR modules can be large).
		else if (shaderConfig.options.entryPointStage == ExecutionModelRayGenerationKHR ||
				 shaderConfig.options.entryPointStage == ExecutionModelIntersectionKHR ||
				 shaderConfig.options.entryPointStage == ExecutionModelAnyHitKHR ||
				 shaderConfig.options.entryPointStage == ExecutionModelClosestHitKHR ||
				 shaderConfig.options.entryPointStage == ExecutionModelMissKHR ||
				 shaderConfig.options.entryPointStage == ExecutionModelCallableKHR) {
			if (mvk::hasNonEntryRTStageControlOp(activeSpirv())) {
				std::string rtErr;
				if (mvk::inlineRTStageControlHelpers(ensureMutableSpirv(), rtErr) == mvk::InlineRTHelpersResult::Error) {
					conversionResult.resultLog += "\nRay-tracing helper inlining failed: " + rtErr + "\n";
					return false;
				}
			}
		}
		//  : OpEmitMeshTasksEXT in a non-entry helper terminates the entire TaskEXT
		// invocation in SPIR-V; inline call chains into the entry point before CompilerMSL parses.
		else if (shaderConfig.options.entryPointStage == ExecutionModelTaskEXT) {
			if (mvk::hasNonEntryTaskStageControlOp(activeSpirv())) {
				std::string taskErr;
				if (mvk::inlineTaskStageControlHelpers(ensureMutableSpirv(), taskErr) == mvk::InlineRTHelpersResult::Error) {
					conversionResult.resultLog += "\nTask-shader helper inlining failed: " + taskErr + "\n";
					return false;
				}
			}
		}

		// Fragment-input harmonization: Metal fails the whole
		// PSO when a fragment [[user(locnN)]] input's type mismatches the vertex output or its
		// location is never written — both legal in D3D-translated Vulkan (typeless DXBC
		// registers; d3d9 unbound varyings). Rewrite the fragment module against the previous
		// stage's reflected outputs (bitcast retype / Private zero-fill). Runs IN ADDITION to the
		// cull-distance branch above; a matched interface returns Unchanged without a parse.
		// A pre-pass Error deliberately proceeds with the original module — the Metal compile
		// then fails exactly as it does today, as a pipeline error rather than a converter one.
		if (shaderConfig.options.entryPointStage == ExecutionModelFragment && !shaderConfig.shaderInputs.empty()) {
			std::vector<mvk::FragInputPrevOutput> prevOuts;
			prevOuts.reserve(shaderConfig.shaderInputs.size());
			for (const auto& si : shaderConfig.shaderInputs) {
				if (si.shaderVar.builtin != spv::BuiltInMax) { continue; }
				mvk::FragInputPrevOutput po;
				po.location = si.shaderVar.location;
				po.component = si.shaderVar.component;
				po.baseType = si.prevStageBaseType;
				po.vecWidth = si.shaderVar.vecsize;
				po.perPrimitive = (si.shaderVar.rate == SPIRV_CROSS_NAMESPACE::MSL_SHADER_VARIABLE_RATE_PER_PRIMITIVE);
				prevOuts.push_back(po);
			}
			std::string fhErr;
			if (mvk::harmonizeFragmentInputInterface(activeSpirv(), mutableSpirv, prevOuts,
													 shaderConfig.prevStageOutputsComplete,
													 fhErr, &shaderConfig.fixedSpecConstants) == mvk::HarmonizeFragInResult::Error) {
				conversionResult.resultLog += "\nFragment-input harmonization skipped: " + fhErr + "\n";
			}
		}

		// Report the post-pre-pass module for the shader-dump path (the dump must show what
		// SPIRV-Cross actually consumed; the member `_spirv` deliberately stays pristine).
		if (!mutableSpirv.empty() && mutableSpirv != origSpirv) { conversionResult.transformedSPIRV = mutableSpirv; }

		pMSLCompiler = new CompilerMSL(activeSpirv());

		if (shaderConfig.options.hasEntryPoint()) {
			pMSLCompiler->set_entry_point(shaderConfig.options.entryPointName, shaderConfig.options.entryPointStage);
			if ( !shaderConfig.options.mslEntryPointNameOverride.empty() ) {
				pMSLCompiler->rename_entry_point(shaderConfig.options.entryPointName,
												 shaderConfig.options.mslEntryPointNameOverride,
												 shaderConfig.options.entryPointStage);
			}
		}

		if ( !shaderConfig.options.rtEmbeddedAnyHitName.empty() ) {
			pMSLCompiler->set_rt_embedded_any_hit_name(shaderConfig.options.rtEmbeddedAnyHitName);
		}

		// software traversal. Set unconditionally (not only when true) so
		// a recycled compiler object can never carry a stale mode into the next conversion.
		pMSLCompiler->set_rt_software_traversal(shaderConfig.options.rtSoftwareTraversal);

		// Resolve IO-layout-affecting specialization constants to literals (see the field's doc in
		// SPIRVToMSLConverter.h). Must run BEFORE compile() — the stage-in/out flattening reads
		// array sizes via to_array_size_literal, which evaluates the constant's CURRENT value.
		// Dropping SpecId turns the constant into a plain literal everywhere (no macro fallback,
		// no function constant), keeping the struct text and every use consistent.
		for (auto& fsc : shaderConfig.fixedSpecConstants) {
			for (auto& sc : pMSLCompiler->get_specialization_constants()) {
				if (sc.constant_id != fsc.first) { continue; }
				const auto* pConstCheck = mvkMaybeGetSPV<SPIRConstant>(*pMSLCompiler, sc.id);
				if (!pConstCheck) { continue; }
				auto& c = pMSLCompiler->get_constant(sc.id);
				if (c.m.c[0].vecsize == 1) {   // scalar spec constants only (array sizes always are)
					c.m.c[0].r[0].u32 = fsc.second;
					pMSLCompiler->unset_decoration(sc.id, spv::DecorationSpecId);
				}
			}
		}
		if (shaderConfig.options.mslOptions.rt_monolithic_stage) {
			for (auto& sc : pMSLCompiler->get_specialization_constants()) {
				pMSLCompiler->unset_decoration(sc.id, spv::DecorationSpecId);
			}
		}
		// Unified LocalSizeId folding: when all three LocalSizeId operands have zero
		// remaining live DecorationSpecId leaves (literal constants or baked OpSpecConstantOp),
		// fold ExecutionModeLocalSizeId -> ExecutionModeLocalSize on Mesh/Task or whenever any
		// dimension is a SPIRConstantOp. Mixed (SpecId0, baked SpecId1 * 2, 1) keeps LocalSizeId
		// so CompilerMSL's unified wg_size_deferred emits constant uint3 gl_WorkGroupSize.
		if (pMSLCompiler->get_execution_mode_bitset().get(ExecutionModeLocalSizeId)) {
			uint32_t idx = pMSLCompiler->get_execution_mode_argument(ExecutionModeLocalSizeId, 0);
			uint32_t idy = pMSLCompiler->get_execution_mode_argument(ExecutionModeLocalSizeId, 1);
			uint32_t idz = pMSLCompiler->get_execution_mode_argument(ExecutionModeLocalSizeId, 2);
			std::unordered_set<uint32_t> visited;
			std::function<bool(uint32_t)> hasLiveSpecLeaf = [&](uint32_t id) -> bool {
				if (!id || !visited.insert(id).second) { return false; }
				if (const auto* sc = mvkMaybeGetSPV<SPIRConstant>(*pMSLCompiler, id)) {
					return sc->specialization && pMSLCompiler->has_decoration(id, spv::DecorationSpecId);
				}
				if (const auto* op = mvkMaybeGetSPV<SPIRConstantOp>(*pMSLCompiler, id)) {
					for (uint32_t arg : op->arguments) {
						if (hasLiveSpecLeaf(arg)) { return true; }
					}
				}
				return false;
			};
			auto isConstOp = [&](uint32_t id) -> bool {
				return id && mvkMaybeGetSPV<SPIRConstantOp>(*pMSLCompiler, id) != nullptr;
			};
			const bool isMeshOrTask = (shaderConfig.options.entryPointStage == ExecutionModelMeshEXT ||
									   shaderConfig.options.entryPointStage == ExecutionModelTaskEXT);
			visited.clear();
			const bool anyLiveSpec = hasLiveSpecLeaf(idx) || hasLiveSpecLeaf(idy) || hasLiveSpecLeaf(idz);
			if (!anyLiveSpec && (isMeshOrTask || isConstOp(idx) || isConstOp(idy) || isConstOp(idz))) {
				uint32_t wgSize[3] = { 1, 1, 1 };
				if (shaderConfig.options.hasEntryPoint()) {
					const std::string& epName = shaderConfig.options.mslEntryPointNameOverride.empty()
						? shaderConfig.options.entryPointName
						: shaderConfig.options.mslEntryPointNameOverride;
					const auto& spvEP = pMSLCompiler->get_entry_point(epName, shaderConfig.options.entryPointStage);
					mvkEvaluateEntryPointWorkgroupSize(*pMSLCompiler, spvEP, wgSize);
				} else {
					const auto& eps = pMSLCompiler->get_entry_points_and_stages();
					if (!eps.empty()) {
						const auto& spvEP = pMSLCompiler->get_entry_point(eps[0].name, eps[0].execution_model);
						mvkEvaluateEntryPointWorkgroupSize(*pMSLCompiler, spvEP, wgSize);
					}
				}
				pMSLCompiler->unset_execution_mode(ExecutionModeLocalSizeId);
				pMSLCompiler->set_execution_mode(ExecutionModeLocalSize,
												 std::max(wgSize[0], 1u),
												 std::max(wgSize[1], 1u),
												 std::max(wgSize[2], 1u));
			}
		}

		// Mesh shader: an APP-supplied mesh/task module (NOT a lowered GS — that path sets its own
		// LocalSize + reflection above) needs the LocalSizeId resolve + reflection + structured rejects.
		if ((shaderConfig.options.entryPointStage == ExecutionModelMeshEXT ||
			 shaderConfig.options.entryPointStage == ExecutionModelTaskEXT) && !gsLoweredToMesh) {
			if ( !prepareAppMeshModule(pMSLCompiler, shaderConfig, conversionResult) ) {
				delete pMSLCompiler;
				return false;
			}
		}

		// Set up tessellation parameters if needed.
		if (shaderConfig.options.entryPointStage == ExecutionModelTessellationControl ||
			shaderConfig.options.entryPointStage == ExecutionModelTessellationEvaluation) {
			if (shaderConfig.options.tessPatchKind != ExecutionModeMax) {
				pMSLCompiler->set_execution_mode(shaderConfig.options.tessPatchKind);
			}
			if (shaderConfig.options.numTessControlPoints != 0) {
				pMSLCompiler->set_execution_mode(ExecutionModeOutputVertices, shaderConfig.options.numTessControlPoints);
			}
		}

		// Establish the MSL options for the compiler
		// This needs to be done in two steps...for CompilerMSL and its superclass.
		{
			auto mslOpts = shaderConfig.options.mslOptions;
			// Cull-to-clip lowering: hand the cull->clip pass's cull-born element range to the MSL
			// saturation hook on raster stages and to collect_merged_clip_xfb_capture() on XFB
			// capture stages (non-XFB capture_output_to_buffer refuses cull saturation).
			if (!mslOpts.capture_output_to_buffer || mslOpts.capture_xfb_outputs) {
				mslOpts.cull_clip_saturate_first = cullSatFirst;
				mslOpts.cull_clip_saturate_end = cullSatEnd;
			} else {
				mslOpts.cull_clip_saturate_first = 0xFFFFFFFFu;
				mslOpts.cull_clip_saturate_end = 0;
			}
			pMSLCompiler->set_msl_options(mslOpts);
		}

		auto scOpts = pMSLCompiler->get_common_options();
		scOpts.vertex.flip_vert_y = shaderConfig.options.shouldFlipVertexY;
		scOpts.vertex.fixup_clipspace = shaderConfig.options.shouldFixupClipSpace;
		scOpts.force_zero_initialized_variables = true;
		pMSLCompiler->set_common_options(scOpts);

		// Add shader inputs and outputs
		for (auto& si : shaderConfig.shaderInputs) {
			pMSLCompiler->add_msl_shader_input(si.shaderVar);
		}

		for (auto& so : shaderConfig.shaderOutputs) {
			pMSLCompiler->add_msl_shader_output(so.shaderVar);
		}

		// Emulated geometry shader: for the VS-as-compute feeder of an emulated geometry pipeline, mask the
		// vertex outputs the GS does not consume, so the captured output record contains exactly
		// the GS's inputs (user inputs by location, gl_Position last — the transform's input ABI).
		for (const auto& lc : shaderConfig.gsMaskedVertexOutputLocComps) {
			pMSLCompiler->mask_stage_output_by_location(lc.first, lc.second);
		}
		if (shaderConfig.gsMaskVertexOutputBuiltins) {
			// Builtins the GS reads from gl_in stay unmasked: they are record members after
			// gl_Position, and the feeder capture must carry their values (gl_in plumb-through).
			if ( !(shaderConfig.gsKeptVertexOutputBuiltins & mvk::kGSInputBuiltinPointSize) ) {
				pMSLCompiler->mask_stage_output_by_builtin(spv::BuiltInPointSize);
			}
			if ( !(shaderConfig.gsKeptVertexOutputBuiltins & mvk::kGSInputBuiltinClipDistance) ) {
				pMSLCompiler->mask_stage_output_by_builtin(spv::BuiltInClipDistance);
			}
			if ( !(shaderConfig.gsKeptVertexOutputBuiltins & mvk::kGSInputBuiltinCullDistance) ) {
				pMSLCompiler->mask_stage_output_by_builtin(spv::BuiltInCullDistance);
			}
		}

		// Add resource bindings and hardcoded constexpr samplers.
		// Emulated geometry shader: a lowered GS has entryPointStage flipped Geometry->MeshEXT, but MoltenVK
		// tagged its resource bindings with the original Geometry stage. Match against that stage and
		// re-tag each to MeshEXT so spirv-cross (which applies bindings whose stage == the entry
		// point's) still binds the GS's own descriptors (e.g. the normal-debug projection UBO).
		// Mesh shader: an APP mesh/task module rides an aliased slot (mesh->Geometry slot,
		// task->Vertex slot), so MoltenVK tags its bindings with that slot's stage; match the slot
		// stage and re-tag to the real entry point (MeshEXT/TaskEXT) so spirv-cross binds them.
		const ExecutionModel compiledStage = shaderConfig.options.entryPointStage;
		const ExecutionModel bindingMatchStage = gsLoweredToMesh ? gsOriginalStage : mvkEffectiveResourceStage(compiledStage);
		for (auto& rb : shaderConfig.resourceBindings) {
			auto rbb = rb.resourceBinding;   // copy: may re-tag stage below
			if (rbb.stage == bindingMatchStage) {
				if (rbb.stage != compiledStage) { rbb.stage = compiledStage; }
				pMSLCompiler->add_msl_resource_binding(rbb);
				if (rb.requiresConstExprSampler) {
					pMSLCompiler->remap_constexpr_sampler_by_binding(rbb.desc_set, rbb.binding, rb.constExprSampler);
				}
				if (rb.isInlineUniformBlock && shaderConfig.options.mslOptions.argument_buffers) {
					pMSLCompiler->add_inline_uniform_block(rbb.desc_set, rbb.binding, rbb.count);
				}
			}
		}

		// Emulated geometry shader: map the transform's synthetic resources (input vertex-record SSBO at
		// (syntheticSet, 0), primCount UBO at (syntheticSet, 1)) onto the MoltenVK-reserved Metal
		// buffer indices, so the feeder/draw code (Increment 3) binds the real buffers where the
		// generated mesh MSL expects them. The set was chosen by the transform above every user set.
		if (gsLoweredToMesh) {
			auto addSyntheticBuffer = [&](uint32_t binding, uint32_t mslBuffer) {
				SPIRV_CROSS_NAMESPACE::MSLResourceBinding rb;
				rb.stage      = ExecutionModelMeshEXT;
				rb.basetype   = SPIRType::Void;   // MoltenVK's buffer convention; Struct trips the argument-buffer padding registrar
				rb.desc_set   = gsSyntheticDescriptorSet;
				rb.binding    = binding;
				rb.count      = 1;
				rb.msl_buffer = mslBuffer;
				pMSLCompiler->add_msl_resource_binding(rb);
			};
			addSyntheticBuffer(0, shaderConfig.options.gsMeshInputBufferIndex);
			addSyntheticBuffer(1, shaderConfig.options.gsMeshPrimCountBufferIndex);
			// Transform feedback: the xfb capture interface (bindings 2..6) — mapped
			// unconditionally (a binding the module does not declare is simply never matched).
			addSyntheticBuffer(2, shaderConfig.options.gsXfbParamsBufferIndex);
			for (uint32_t b = 0; b < 4; ++b) {
				addSyntheticBuffer(3 + b, shaderConfig.options.gsXfbBufferIndexBase + b);
			}
			// Transform feedback: the dynamic-emit per-thread count SSBO (binding 7).
			addSyntheticBuffer(7, shaderConfig.options.gsXfbCountsBufferIndex);
			// and the whole synthetic set is exempt from robustBufferAccess2's clamps. Every
			// binding above is bound DIRECTLY by MoltenVK (setMeshBuffer / setMeshBytes at the
			// reserved indices), so none of them is a Vulkan descriptor and nothing ever writes
			// their entry in the buffer-size buffer. SPIRV-Cross exempts its own implicit buffers by
			// the ABSENCE of DescriptorSet/Binding decorations, which these must carry for the
			// remap above to match them — so the exemption has to be stated. MEASURED without it:
			// the mesh body's primitive count clamped to 0, every invocation early-returned, and a
			// robustBufferAccess2 device drew NOTHING from any emulated geometry shader
			// (without it, geometry culling fails on both drawn
			// triangles while its CULLED expectation still "passed", which is why that arm alone
			// could never have caught this).
			pMSLCompiler->add_robust_buffer_access_exempt_descriptor_set(gsSyntheticDescriptorSet);
			// The synthetic set is not a Vulkan descriptor set: MoltenVK binds both buffers
			// directly (setMeshBuffer/setMeshBytes at the reserved indices), so it must bypass
			// Metal argument buffers — otherwise the argument-buffer padding pass rejects the
			// synthetic entries ("all descriptor set resources must be supplied with a base type").
			if (shaderConfig.options.mslOptions.argument_buffers) {
				pMSLCompiler->add_discrete_descriptor_set(gsSyntheticDescriptorSet);
			}
		}

		// Add any descriptor sets that are not using Metal argument buffers.
		// This only has an effect if SPIRVToMSLConversionConfiguration::options::mslOptions::argument_buffers is enabled.
		for (uint32_t dsIdx : shaderConfig.discreteDescriptorSets) {
			pMSLCompiler->add_discrete_descriptor_set(dsIdx);
		}

		// VK_EXT_descriptor_buffer: opt-in per descriptor set to 16-byte sized buffer descriptors.
		if (shaderConfig.options.mslOptions.argument_buffers && shaderConfig.sizedBufferDescriptorSetMask != 0u) {
			for (uint32_t dsIdx = 0; dsIdx < SPIRV_CROSS_NAMESPACE::kMaxArgumentBuffers; ++dsIdx) {
				if (shaderConfig.sizedBufferDescriptorSetMask & (1u << dsIdx)) {
					pMSLCompiler->set_argument_buffer_sized_buffer_descriptors(dsIdx, true);
				}
			}
		}

		// VK_EXT_descriptor_buffer: opt-in per descriptor set to element-major [N * P] YCbCr planes.
		if (shaderConfig.options.mslOptions.argument_buffers && shaderConfig.elementMajorPlanarDescriptorSetMask != 0u) {
			for (uint32_t dsIdx = 0; dsIdx < SPIRV_CROSS_NAMESPACE::kMaxArgumentBuffers; ++dsIdx) {
				if (shaderConfig.elementMajorPlanarDescriptorSetMask & (1u << dsIdx)) {
					pMSLCompiler->set_argument_buffer_planes_element_major(dsIdx, true);
				}
			}
		}

		// Add any dynamic buffer bindings.
		// This only has an applies if SPIRVToMSLConversionConfiguration::options::mslOptions::argument_buffers is enabled.
		// (For a lowered GS, dynamic-buffer descriptors are tagged with the original Geometry stage.)
		if (shaderConfig.options.mslOptions.argument_buffers) {
			for (auto& db : shaderConfig.dynamicBufferDescriptors) {
				if (db.stage == bindingMatchStage) {
					pMSLCompiler->add_dynamic_buffer(db.descriptorSet, db.binding, db.index);
				}
			}
		}

		// Add any sampler reduction records for this stage.
		for (const auto& sr : shaderConfig.samplerRecordDescriptors) {
			if (sr.stage == bindingMatchStage) {
				if (sr.isConstant) {
					pMSLCompiler->add_constant_sampler_record(sr.descriptorSet, sr.binding, sr.indexOrWord0, sr.word1);
				} else {
					pMSLCompiler->add_dynamic_sampler_record(sr.descriptorSet, sr.binding, sr.indexOrWord0);
				}
			}
		}

		// Forward fragment framebuffer-fetch color input and output slot remappings.
		if (compiledStage == ExecutionModelFragment) {
			const auto& fbMap = shaderConfig.fbFetchSlotMap;
			for (uint32_t loc = 0; loc < 8; loc++) {
				uint8_t slot = fbMap.fragOutputColorSlots[loc];
				if (slot == 0xFFu) {
					pMSLCompiler->add_msl_fragment_output_color_attachment_mapping(loc, ~0u);
				} else if (slot != loc) {
					pMSLCompiler->add_msl_fragment_output_color_attachment_mapping(loc, slot);
				}
			}
			const uint32_t inCnt = (fbMap.subpassInputCount <= 8u) ? fbMap.subpassInputCount : 8u;
			for (uint32_t i = 0; i < inCnt; i++) {
				pMSLCompiler->add_msl_subpass_input_color_attachment_mapping(
					fbMap.subpassInputs[i].inputIndex,
					fbMap.subpassInputs[i].metalColorIndex);
			}
		}

		conversionResult.resultInfo.samplerRecordFCs.clear();
		conversionResult.msl = pMSLCompiler->compile();
		conversionResult.resultInfo.needsSamplerRecordsBuffer = pMSLCompiler->needs_sampler_records_buffer();
		conversionResult.resultInfo.needsRobustZeroBuffer = pMSLCompiler->needs_robust_zero_buffer();
		conversionResult.resultInfo.emitsMeshSlabDispatch = pMSLCompiler->emits_mesh_slab_dispatch();
		conversionResult.resultInfo.needsMeshSlabSpecConstant = pMSLCompiler->needs_mesh_slab_spec_constant();
		conversionResult.resultInfo.hasDemotedFramebufferFetchInput = pMSLCompiler->has_demoted_msl_framebuffer_fetch_subpass_input();
		conversionResult.resultInfo.meshSlabSpecConstantID = pMSLCompiler->get_mesh_slab_spec_constant_id();
		const auto& scSamplerFCs = pMSLCompiler->get_sampler_record_function_constants();
		conversionResult.resultInfo.samplerRecordFCs.reserve(scSamplerFCs.size());
		for (const auto& fc : scSamplerFCs) {
			SPIRVToMSLSamplerRecordFC outFC;
			outFC.descriptorSet = fc.desc_set;
			outFC.binding = fc.binding;
			outFC.constantIdX = fc.constant_id_x;
			outFC.constantIdY = fc.constant_id_y;
			outFC.usageFlags = (fc.used_for_reduction ? kSPIRVToMSLSamplerRecordFCUsedForReduction : 0u) |
							   (fc.used_for_lod_bias  ? kSPIRVToMSLSamplerRecordFCUsedForLodBias   : 0u) |
							   (fc.used_for_query_lod ? kSPIRVToMSLSamplerRecordFCUsedForQueryLod  : 0u);
			conversionResult.resultInfo.samplerRecordFCs.push_back(outFC);
		}

        if (shouldLogMSL) { logSource(conversionResult.resultLog, conversionResult.msl, "MSL", "Converted"); }

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
	} catch (CompilerError& ex) {
		string errMsg("SPIR-V to MSL conversion error: ");
		errMsg += ex.what();
		logError(conversionResult.resultLog, errMsg.data());
        if (shouldLogMSL && pMSLCompiler) {
			auto partialMSL = pMSLCompiler->get_partial_source();
            logSource(conversionResult.resultLog, partialMSL, "MSL", "Partially converted");
        }
	} catch (std::exception& ex) {
		// GS/mesh lowering: the GS->mesh and mesh/task lowering paths run SPIRV-Tools plus the
		// first-party transforms inside this try. Those can throw std::exception subclasses that
		// are NOT spirv_cross::CompilerError (e.g. std::out_of_range / std::length_error from an
		// unexpected module shape, a SPIRV-Tools build failure). Without this catch such an
		// exception escapes MoltenVK entirely and ABORTS the host process — dEQP records
		// "FATAL ERROR: std::exception" as a Crash, which poisons every other test in the batch.
		// Any conversion-time exception must degrade to a structured conversion error, never a crash.
		string errMsg("SPIR-V to MSL conversion error: ");
		errMsg += ex.what();
		logError(conversionResult.resultLog, errMsg.data());
	} catch (...) {
		// Last-resort net for non-std exception types (keeps a converter bug from ever crashing
		// the host). Still a clean conversion error -> VK_ERROR_INITIALIZATION_FAILED.
		logError(conversionResult.resultLog, "SPIR-V to MSL conversion error: unknown exception during conversion");
	}
#endif

	// Populate the shader conversion results with info from the compilation run,
	// and mark which vertex attributes and resource bindings are used by the shader
	populateEntryPoint(pMSLCompiler, shaderConfig.options, conversionResult.resultInfo.entryPoint);
	conversionResult.resultInfo.isRasterizationDisabled = pMSLCompiler && pMSLCompiler->get_is_rasterization_disabled();
	conversionResult.resultInfo.isPositionInvariant = pMSLCompiler && pMSLCompiler->is_emitted_position_invariant();
	conversionResult.resultInfo.needsSwizzleBuffer = pMSLCompiler && pMSLCompiler->needs_swizzle_buffer();
	conversionResult.resultInfo.needsOutputBuffer = pMSLCompiler && pMSLCompiler->needs_output_buffer();
	conversionResult.resultInfo.needsPatchOutputBuffer = pMSLCompiler && pMSLCompiler->needs_patch_output_buffer();
	conversionResult.resultInfo.needsBufferSizeBuffer = pMSLCompiler && pMSLCompiler->needs_buffer_size_buffer();
	conversionResult.resultInfo.needsInputThreadgroupMem = pMSLCompiler && pMSLCompiler->needs_input_threadgroup_mem();
	conversionResult.resultInfo.needsDispatchBaseBuffer = pMSLCompiler && pMSLCompiler->needs_dispatch_base_buffer();
	conversionResult.resultInfo.needsViewRangeBuffer = pMSLCompiler && pMSLCompiler->needs_view_mask_buffer();
	conversionResult.resultInfo.needsDrawId = pMSLCompiler && pMSLCompiler->has_active_builtin(spv::BuiltInDrawIndex, spv::StorageClassInput);
	conversionResult.resultInfo.usesPhysicalStorageBufferAddressesCapability = usesPhysicalStorageBufferAddressesCapability(pMSLCompiler);
	conversionResult.resultInfo.needsAtomic64LockTable = pMSLCompiler && pMSLCompiler->needs_atomic64_lock_table();
	conversionResult.resultInfo.usesEmulatedInt64Atomics = pMSLCompiler && pMSLCompiler->uses_emulated_int64_atomics();
	conversionResult.resultInfo.emulatedInt64AtomicsMinMaxOnly = pMSLCompiler && pMSLCompiler->emulated_int64_atomics_min_max_only();
	populateSpecializationMacros(pMSLCompiler, conversionResult.resultInfo.specializationMacros);

	// When using Metal argument buffers, if the shader is provided with dynamic buffer offsets,
	// then it needs a buffer to hold these dynamic offsets.
	// (For a lowered GS, descriptors carry the original Geometry stage tag; for an app mesh/task
	// module they carry the aliased slot stage — mesh->Geometry, task->Vertex.)
	const ExecutionModel compiledStage = shaderConfig.options.entryPointStage;
	const ExecutionModel rbMatchStage = gsLoweredToMesh ? gsOriginalStage : mvkEffectiveResourceStage(compiledStage);
	const bool isRTStage = (compiledStage >= ExecutionModelRayGenerationKHR &&
							compiledStage <= ExecutionModelCallableKHR);
	conversionResult.resultInfo.needsDynamicOffsetBuffer = false;
	if (isRTStage) {
		conversionResult.resultInfo.needsDynamicOffsetBuffer = (pMSLCompiler && pMSLCompiler->has_active_dynamic_buffer());
	} else if (shaderConfig.options.mslOptions.argument_buffers) {
		for (auto& db : shaderConfig.dynamicBufferDescriptors) {
			if (db.stage == rbMatchStage) {
				conversionResult.resultInfo.needsDynamicOffsetBuffer = true;
			}
		}
	}

	// These "used by shader" queries dereference pMSLCompiler, which is NULL when the conversion
	// failed before the compiler was constructed — e.g. the Emulated geometry shader GS->mesh transform (which
	// runs before `new CompilerMSL`) threw and was caught above. (Lines 634-644 already guard each
	// pMSLCompiler access for exactly this reason.) Without this guard a failed GS conversion
	// segfaults here on a null `this` (EXC_BAD_ACCESS in is_msl_resource_binding_used) instead of
	// degrading to a clean pipeline error via the empty MSL. The default outIsUsedByShader (false)
	// is correct for a shader that never compiled.
	if (pMSLCompiler) {
		for (auto& ctxSI : shaderConfig.shaderInputs) {
			if (ctxSI.shaderVar.builtin != spv::BuiltInMax) {
				ctxSI.outIsUsedByShader = pMSLCompiler->has_active_builtin(ctxSI.shaderVar.builtin, spv::StorageClassInput);
			} else {
				ctxSI.outIsUsedByShader = pMSLCompiler->is_msl_shader_input_used(ctxSI.shaderVar.location);
			}
		}
		for (auto& ctxSO : shaderConfig.shaderOutputs) {
			if (ctxSO.shaderVar.builtin != spv::BuiltInMax) {
				ctxSO.outIsUsedByShader = pMSLCompiler->has_active_builtin(ctxSO.shaderVar.builtin, spv::StorageClassOutput);
			} else {
				ctxSO.outIsUsedByShader = pMSLCompiler->is_msl_shader_output_used(ctxSO.shaderVar.location);
			}
		}
		for (auto& ctxRB : shaderConfig.resourceBindings) {
			if (ctxRB.resourceBinding.stage == rbMatchStage) {
				// For a lowered GS or app mesh/task module, spirv-cross's used-map is keyed by
				// compiledStage (MeshEXT/TaskEXT), while the config's binding keeps the aliased
				// slot stage (Geometry/Vertex).
				ctxRB.outIsUsedByShader = pMSLCompiler->is_msl_resource_binding_used(compiledStage,
																					 ctxRB.resourceBinding.desc_set,
																					 ctxRB.resourceBinding.binding);
			}
		}

		// Record any active SPIR-V descriptor/push-constant binding that had no explicit
		// entry in shaderConfig.resourceBindings (and thus took CompilerMSL's fallback index),
		// without mutating resourceBindings so repeat identical pre-convert queries remain hits.
		if (wasConverted) {
			auto hasExplicitRB = [&](uint32_t descSet, uint32_t binding) -> bool {
				for (const auto& ctxRB : shaderConfig.resourceBindings) {
					const auto& rbb = ctxRB.resourceBinding;
					if (rbb.stage == rbMatchStage && rbb.desc_set == descSet && rbb.binding == binding) {
						return true;
					}
				}
				return false;
			};
			auto recordFallback = [&](uint32_t descSet, uint32_t binding) {
				if (gsLoweredToMesh && descSet == gsSyntheticDescriptorSet) { return; }
				if (hasExplicitRB(descSet, binding)) { return; }
				MSLFallbackUsedBinding fb{ rbMatchStage, descSet, binding };
				if (!contains(shaderConfig.outFallbackUsedBindings, fb)) {
					shaderConfig.outFallbackUsedBindings.push_back(fb);
				}
			};
			const auto activeVars = pMSLCompiler->get_active_interface_variables();
			const ShaderResources activeRes = pMSLCompiler->get_shader_resources(activeVars);
			auto scanResources = [&](const SmallVector<Resource>& list) {
				for (const auto& res : list) {
					uint32_t descSet = pMSLCompiler->get_decoration(res.id, spv::DecorationDescriptorSet);
					uint32_t binding = pMSLCompiler->get_decoration(res.id, spv::DecorationBinding);
					recordFallback(descSet, binding);
				}
			};
			scanResources(activeRes.uniform_buffers);
			scanResources(activeRes.storage_buffers);
			scanResources(activeRes.sampled_images);
			scanResources(activeRes.separate_images);
			scanResources(activeRes.separate_samplers);
			scanResources(activeRes.storage_images);
			for (const auto& res : activeRes.subpass_inputs) {
				if (pMSLCompiler->is_msl_subpass_input_framebuffer_fetched(res.id)) { continue; }
				uint32_t descSet = pMSLCompiler->get_decoration(res.id, spv::DecorationDescriptorSet);
				uint32_t binding = pMSLCompiler->get_decoration(res.id, spv::DecorationBinding);
				recordFallback(descSet, binding);
			}
			scanResources(activeRes.atomic_counters);
			scanResources(activeRes.acceleration_structures);
			if (!activeRes.push_constant_buffers.empty()) {
				recordFallback(SPIRV_CROSS_NAMESPACE::kPushConstDescSet, SPIRV_CROSS_NAMESPACE::kPushConstBinding);
			}
		}
	}

	delete pMSLCompiler;

    // To check GLSL conversion
    if (shouldLogGLSL) {
		CompilerGLSL* pGLSLCompiler = nullptr;

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		try {
#endif
			pGLSLCompiler = new CompilerGLSL(getSPIRV());
			auto options = pGLSLCompiler->get_common_options();
			options.vulkan_semantics = true;
			options.separate_shader_objects = true;
			pGLSLCompiler->set_common_options(options);
			string glsl = pGLSLCompiler->compile();
            logSource(conversionResult.resultLog, glsl, "GLSL", "Estimated original");
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
        } catch (CompilerError& ex) {
            string errMsg("Original GLSL extraction error: ");
            errMsg += ex.what();
            logMsg(conversionResult.resultLog, errMsg.data());
			if (pGLSLCompiler) {
				string glsl = pGLSLCompiler->get_partial_source();
				logSource(conversionResult.resultLog, glsl, "GLSL", "Partially converted");
			}
        }
#endif
		delete pGLSLCompiler;
	}

	return wasConverted;
}

// Appends the message text to the result log.
void SPIRVToMSLConverter::logMsg(string& log, const char* logMsg) {
	string trimMsg = trim(logMsg);
	if ( !trimMsg.empty() ) {
		log += trimMsg;
		log += "\n\n";
	}
}

// Appends the error text to the result log, and returns false to indicate an error.
bool SPIRVToMSLConverter::logError(string& log, const char* errMsg) {
	logMsg(log, errMsg);
	fprintf(stderr, "[mvk-error] %s\n", errMsg);
	return false;
}

// Appends the SPIR-V to the result log, indicating whether it is being converted or was converted.
void SPIRVToMSLConverter::logSPIRV(string& log, const char* opDesc) {

	log += opDesc;
	log += " SPIR-V:\n";
	mvk::logSPIRV(getSPIRV(), log);
	log += "\nEnd SPIR-V\n\n";

	// Uncomment one or both of the following lines to get additional debugging and tracability capabilities.
	// The SPIR-V can be written in binary form to a file, and/or logged in human readable form to the console.
	// These can be helpful if errors occur during conversion of SPIR-V to MSL.
//	writeSPIRVToFile("spvout.spv", log);
//	printf("\n%s\n", log.c_str());
}

// Writes the SPIR-V code to a file. This can be useful for debugging
// when the SPRIR-V did not originally come from a known file
void SPIRVToMSLConverter::writeSPIRVToFile(string spvFilepath, string& log) {
	vector<char> fileContents;
	spirvToBytes(getSPIRV(), fileContents);
	string errMsg;
	if (writeFile(spvFilepath, fileContents, errMsg)) {
		log += "Saved SPIR-V to file: " + absolutePath(spvFilepath) + "\n\n";
	} else {
		log += "Could not write SPIR-V file. " + errMsg + "\n\n";
	}
}

// Validates that the SPIR-V code will disassemble during logging.
bool SPIRVToMSLConverter::validateSPIRV() {
	const auto& spv = getSPIRV();
	if (spv.size() < 5) { return false; }
	if (spv[0] != MagicNumber) { return false; }
	if (spv[4] != 0) { return false; }
	return true;
}

// Appends the source to the result log, prepending with the operation.
void SPIRVToMSLConverter::logSource(string& log, string& src, const char* srcLang, const char* opDesc) {
    log += opDesc;
    log += " ";
    log += srcLang;
    log += ":\n";
    log += src;
    log += "\nEnd ";
    log += srcLang;
    log += "\n\n";
}

void SPIRVToMSLConverter::populateWorkgroupDimension(SPIRVWorkgroupSizeDimension& wgDim,
													 uint32_t size,
													 SpecializationConstant& spvSpecConst) {
	wgDim.size = max(size, 1u);
	wgDim.isSpecialized = (uint32_t(spvSpecConst.id) != 0);
	wgDim.specializationID = spvSpecConst.constant_id;
}

// Populates the entry point with info extracted from the SPRI-V compiler.
void SPIRVToMSLConverter::populateEntryPoint(CompilerMSL* pMSLCompiler,
											 SPIRVToMSLConversionOptions& options,
											 SPIRVEntryPoint& entryPoint) {

	if ( !pMSLCompiler ) { return; }

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
	try {
#endif
		SPIREntryPoint spvEP;
		if (options.hasEntryPoint()) {
			// If the entry point was renamed during conversion, it is now registered under the new name.
			const std::string& epName = options.mslEntryPointNameOverride.empty() ? options.entryPointName
																				  : options.mslEntryPointNameOverride;
			spvEP = pMSLCompiler->get_entry_point(epName, options.entryPointStage);
		} else {
			const auto& entryPoints = pMSLCompiler->get_entry_points_and_stages();
			if ( !entryPoints.empty() ) {
				auto& ep = entryPoints[0];
				spvEP = pMSLCompiler->get_entry_point(ep.name, ep.execution_model);
			}
		}

		entryPoint.mtlFunctionName = spvEP.name;
		entryPoint.fpFastMathFlags = pMSLCompiler->get_fp_fast_math_flags(true);

		uint32_t wgDims[3] = { 0, 0, 0 };
		mvkEvaluateEntryPointWorkgroupSize(*pMSLCompiler, spvEP, wgDims);
		uint32_t x = wgDims[0], y = wgDims[1], z = wgDims[2];

		SpecializationConstant widthSC, heightSC, depthSC;
		pMSLCompiler->get_work_group_size_specialization_constants(widthSC, heightSC, depthSC);
		// Clear undecorated/baked spec-constant IDs so constant_id == 0 never collides with an unrelated SpecId 0.
		if (widthSC.id != 0 && !pMSLCompiler->has_decoration(widthSC.id, spv::DecorationSpecId)) { widthSC = { 0, 0 }; }
		if (heightSC.id != 0 && !pMSLCompiler->has_decoration(heightSC.id, spv::DecorationSpecId)) { heightSC = { 0, 0 }; }
		if (depthSC.id != 0 && !pMSLCompiler->has_decoration(depthSC.id, spv::DecorationSpecId)) { depthSC = { 0, 0 }; }

		auto& wgSize = entryPoint.workgroupSize;
		populateWorkgroupDimension(wgSize.width,  x, widthSC);
		populateWorkgroupDimension(wgSize.height, y, heightSC);
		populateWorkgroupDimension(wgSize.depth,  z, depthSC);
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
	} catch (const CompilerError&) {
		// Degrade gracefully when prior compilation threw before workgroup/entry reflection completed.
	}
#endif
}

bool SPIRVToMSLConverter::usesPhysicalStorageBufferAddressesCapability(Compiler* pCompiler) {
	if (pCompiler) {
		auto& declaredCapabilities = pCompiler->get_declared_capabilities();
		for(auto dc: declaredCapabilities) {
			if (dc == CapabilityPhysicalStorageBufferAddresses) {
				return true;
			}
		}
	}
	return false;
}

void SPIRVToMSLConverter::populateSpecializationMacros(CompilerMSL* pMSLCompiler,
													   map<uint32_t, MSLSpecializationMacroInfo>& specializationMacros)
{
	if (pMSLCompiler) {
		auto spec_consts = pMSLCompiler->get_specialization_constants();
		for (auto& c: spec_consts) {
			uint32_t id = c.constant_id;
			if (pMSLCompiler->specialization_constant_is_macro(id)) {
				const SPIRConstant* pConstant = mvkMaybeGetSPV<SPIRConstant>(*pMSLCompiler, c.id);
				if (!pConstant) { continue; }
				const SPIRConstant& constant = *pConstant;
				const SPIRType& type = pMSLCompiler->get_type(constant.constant_type);
				MSLSpecializationMacroInfo info;

				switch (type.basetype) {
					case SPIRType::SByte:
					case SPIRType::Short:
					case SPIRType::Int:
					case SPIRType::Int64:
						info.isFloat = false;
						info.isSigned = true;
						break;
					case SPIRType::UByte:
					case SPIRType::UShort:
					case SPIRType::UInt:
					case SPIRType::UInt64:
					case SPIRType::Boolean:
						info.isFloat = false;
						info.isSigned = false;
						break;
					case SPIRType::Half:
					case SPIRType::Float:
					case SPIRType::Double:
						info.isFloat = true;
						info.isSigned = false;
						break;
					default:
						continue;  // Ignore unsupported types
				}
				info.name = pMSLCompiler->constant_value_macro_name(id);
				specializationMacros[id] = info;
			}
		}
	}
}

#pragma mark -
#pragma mark Ray payload size scan

namespace mvk {

// Payload variables are not surfaced by Compiler::get_shader_resources(), so a
// thin subclass walks the parsed IR directly (ir is a protected member).
class MVKRayPayloadScanner : public SPIRV_CROSS_NAMESPACE::Compiler {
public:
	using SPIRV_CROSS_NAMESPACE::Compiler::Compiler;

	// Conservative MSL-natural size/alignment of a payload type: 3-component
	// vectors count as 4 (MSL float3 is 16 bytes), matrices as column arrays,
	// structs use natural member alignment. Over-estimation only wastes a few
	// traversal-payload bytes; under-estimation would corrupt payload data.
	uint32_t naturalSize(uint32_t typeID, uint32_t& alignOut) {
		return mvkNaturalSPIRVTypeSize(*this, typeID, alignOut, false, 0, false, false);
	}

	// The largest variable in ONE storage class, with the module's spec constants applied.
	// Making the storage class a parameter rather than copying the walk: the
	// traversal record now sizes BOTH its variable-length fields from this scanner, and two
	// size models that could disagree would be a defect only a pipeline carrying both kinds
	// would find.
	uint32_t scanStorage(const std::map<uint32_t, uint64_t>& specConstValues,
						 spv::StorageClass sc, spv::StorageClass scAlso) {
		using namespace SPIRV_CROSS_NAMESPACE;

		for (auto& specConst : get_specialization_constants()) {
			auto iter = specConstValues.find(specConst.constant_id);
			if (iter == specConstValues.end()) { continue; }
			get_constant(specConst.id).m.c[0].r[0].u64 = iter->second;
		}

		uint32_t maxSize = 0;
		ir.for_each_typed_id<SPIRVariable>([&](uint32_t, SPIRVariable& var) {
			if (var.storage != sc && var.storage != scAlso) { return; }
			uint32_t align = 0;
			maxSize = std::max(maxSize, naturalSize(get_variable_data_type_id(var), align));
		});
		return maxSize;
	}

	uint32_t scan(const std::map<uint32_t, uint64_t>& specConstValues) {
		return scanStorage(specConstValues, spv::StorageClassRayPayloadKHR,
						   spv::StorageClassIncomingRayPayloadKHR);
	}

	uint32_t scanHitAttributes(const std::map<uint32_t, uint64_t>& specConstValues) {
		// One storage class, so the second is the same one — HitAttributeKHR has no
		// "incoming" twin (a traversal-time stage's attributes arrive in the same class).
		return scanStorage(specConstValues, spv::StorageClassHitAttributeKHR,
						   spv::StorageClassHitAttributeKHR);
	}
};

uint32_t getRayTracingPayloadByteSize(const std::vector<uint32_t>& spirv,
									  const std::map<uint32_t, uint64_t>& specConstValues) {
	try {
		MVKRayPayloadScanner scanner(spirv);
		return scanner.scan(specConstValues);
	} catch (...) {
		return 0;
	}
}

uint32_t getRayTracingHitAttributeByteSize(const std::vector<uint32_t>& spirv,
										   const std::map<uint32_t, uint64_t>& specConstValues) {
	try {
		MVKRayPayloadScanner scanner(spirv);
		return scanner.scanHitAttributes(specConstValues);
	} catch (...) {
		// 0 is "unknown" to the caller, which keeps the advertised 32. See the header note:
		// an exception here must never be read as "this pipeline needs no attribute bytes".
		return 0;
	}
}

// does this entry point REACH an OpRayQueryInitializeKHR?
//
// ⚠ REACHABILITY, NOT "does the module mention one". The two differ for a module carrying an
// uncalled helper that runs a query — a shared GLSL header of ray-query utilities included by
// an any-hit shader that never calls them is enough, and glslang keeps such functions. That
// module converts and runs on the traversal hardware today, so answering "contains" for it
// would move a WORKING pipeline onto the software path, which is exactly the regression
// is required not to cause.
//
// It walks with SPIRV-Cross's own traverse_all_reachable_opcodes over the entry point's
// function, which is the same machinery the converter's refusal is built on
// (uses_ray_query_init, set by the opcode preprocessor). Deriving the answer from the same
// traversal rather than re-implementing one is deliberate: if the two could disagree, a
// pipeline could be selected for the hardware path and then refused by the converter.
class MVKRTStageReachScanner : public SPIRV_CROSS_NAMESPACE::Compiler {
public:
	using SPIRV_CROSS_NAMESPACE::Compiler::Compiler;

	struct Handler : SPIRV_CROSS_NAMESPACE::Compiler::OpcodeHandler {
		explicit Handler(SPIRV_CROSS_NAMESPACE::Compiler& c) : OpcodeHandler(c) {}
		mvk::MVKRTStageReachability reach;
		std::unordered_set<uint32_t> worldSpaceVarIDs;
		std::unordered_map<uint32_t, uint32_t> fnTraceCounts;
		std::unordered_map<uint32_t, uint32_t> fnCallableCounts;
		std::vector<uint32_t> fnStack;
		std::unordered_set<uint32_t> activeStackFns;
		static uint32_t satAddU32(uint32_t a, uint32_t b) {
			return (a > UINT32_MAX - b) ? UINT32_MAX : (a + b);
		}
		bool follow_function_call(const SPIRV_CROSS_NAMESPACE::SPIRFunction& func) override {
			if (activeStackFns.count(func.self)) { return false; }
			auto it = fnTraceCounts.find(func.self);
			if (it != fnTraceCounts.end()) {
				uint32_t addTrace = it->second;
				auto cit = fnCallableCounts.find(func.self);
				uint32_t addCall = (cit != fnCallableCounts.end()) ? cit->second : 0u;
				if (!fnStack.empty()) {
					uint32_t callerID = fnStack.back();
					fnTraceCounts[callerID] = satAddU32(fnTraceCounts[callerID], addTrace);
					fnCallableCounts[callerID] = satAddU32(fnCallableCounts[callerID], addCall);
				}
				reach.traceRayCallCount = satAddU32(reach.traceRayCallCount, addTrace);
				reach.callableCallCount = satAddU32(reach.callableCallCount, addCall);
				return false;
			}
			return true;
		}
		bool begin_function_scope(const uint32_t* args, uint32_t) override {
			uint32_t calleeID = args[2];
			fnStack.push_back(calleeID);
			activeStackFns.insert(calleeID);
			fnTraceCounts[calleeID] = 0;
			fnCallableCounts[calleeID] = 0;
			return true;
		}
		bool end_function_scope(const uint32_t*, uint32_t) override {
			uint32_t calleeID = fnStack.back();
			uint32_t subTrace = fnTraceCounts[calleeID];
			uint32_t subCall = fnCallableCounts[calleeID];
			fnStack.pop_back();
			activeStackFns.erase(calleeID);
			if (!fnStack.empty()) {
				uint32_t callerID = fnStack.back();
				fnTraceCounts[callerID] = satAddU32(fnTraceCounts[callerID], subTrace);
				fnCallableCounts[callerID] = satAddU32(fnCallableCounts[callerID], subCall);
			}
			return true;
		}
		bool handle(spv::Op opcode, const uint32_t* args, uint32_t length) override {
			if (opcode == spv::OpRayQueryInitializeKHR) { reach.reachesRayQuery = true; }
			else if (opcode == spv::OpTraceRayKHR) {
				reach.reachesTraceRay = true;
				reach.traceRayCallCount = satAddU32(reach.traceRayCallCount, 1u);
				if (!fnStack.empty()) {
					uint32_t callerID = fnStack.back();
					fnTraceCounts[callerID] = satAddU32(fnTraceCounts[callerID], 1u);
				}
			}
			else if (opcode == spv::OpExecuteCallableKHR) {
				reach.reachesCallable = true;
				reach.callableCallCount = satAddU32(reach.callableCallCount, 1u);
				if (!fnStack.empty()) {
					uint32_t callerID = fnStack.back();
					fnCallableCounts[callerID] = satAddU32(fnCallableCounts[callerID], 1u);
				}
			}
			if (!reach.readsWorldSpaceBuiltins && !worldSpaceVarIDs.empty() && args) {
				for (uint32_t i = 0; i < length; i++) {
					if (worldSpaceVarIDs.count(args[i])) {
						reach.readsWorldSpaceBuiltins = true;
						break;
					}
				}
			}
			return true;
		}
	};

	mvk::MVKRTStageReachability scan(const std::string& entryName, spv::ExecutionModel model) {
		auto& ep = get_entry_point(entryName, model);
		Handler handler(*this);
		ir.for_each_typed_id<SPIRV_CROSS_NAMESPACE::SPIRVariable>([&](uint32_t id, const SPIRV_CROSS_NAMESPACE::SPIRVariable& var) {
			if (var.storage != spv::StorageClassInput) { return; }
			if (!has_decoration(id, spv::DecorationBuiltIn)) { return; }
			auto bi = static_cast<spv::BuiltIn>(get_decoration(id, spv::DecorationBuiltIn));
			if (bi == spv::BuiltInObjectToWorldKHR ||
				bi == spv::BuiltInWorldToObjectKHR ||
				bi == spv::BuiltInObjectRayOriginKHR ||
				bi == spv::BuiltInObjectRayDirectionKHR) {
				handler.worldSpaceVarIDs.insert(id);
			}
		});
		handler.fnStack.push_back(ep.self);
		handler.activeStackFns.insert(ep.self);
		handler.fnTraceCounts[ep.self] = 0;
		handler.fnCallableCounts[ep.self] = 0;
		traverse_all_reachable_opcodes(get<SPIRV_CROSS_NAMESPACE::SPIRFunction>(ep.self), handler);
		return handler.reach;
	}
};

MVK_PUBLIC_SYMBOL MVKRTStageReachability getRayTracingStageReachability(const std::vector<uint32_t>& spirv,
																	  const std::string& entryName,
																	  spv::ExecutionModel model) {
	try {
		MVKRTStageReachScanner scanner(spirv);
		return scanner.scan(entryName, model);
	} catch (...) {
		// Unparseable, or no such entry point. Return conservatively true on every dimension
		// so software-traversal gating refuses unsafe IFB ray-query stages and maxCallStackDepth
		// falls back to the full API budget.
		return {true, true, true, true, UINT32_MAX, UINT32_MAX};
	}
}

MVK_PUBLIC_SYMBOL bool rayTracingStageReachesRayQuery(const std::vector<uint32_t>& spirv,
													  const std::string& entryName,
													  spv::ExecutionModel model) {
	return getRayTracingStageReachability(spirv, entryName, model).reachesRayQuery;
}

}
