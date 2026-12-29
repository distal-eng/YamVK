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
	if (tessPatchKind != other.tessPatchKind) { return false; }
	if (numTessControlPoints != other.numTessControlPoints) { return false; }
	if (shouldFlipVertexY != other.shouldFlipVertexY) { return false; }
	if (shouldFixupClipSpace != other.shouldFixupClipSpace) { return false; }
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

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
	try {
#endif
		// a trace/execute-callable/report/ignore/terminate op in a non-inlined
		// helper cannot be lowered (it needs entry-scope dispatch state, and ignore/terminate
		// must return from the stage) — inline the module's calls first. Every other RT module
		// keeps its helpers non-inlined (real DXR modules can be large).
		if (shaderConfig.options.entryPointStage == ExecutionModelRayGenerationKHR ||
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
		}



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
		pMSLCompiler->set_msl_options(shaderConfig.options.mslOptions);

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
			}
		}

		// Add any descriptor sets that are not using Metal argument buffers.
		// This only has an effect if SPIRVToMSLConversionConfiguration::options::mslOptions::argument_buffers is enabled.
		for (uint32_t dsIdx : shaderConfig.discreteDescriptorSets) {
			pMSLCompiler->add_discrete_descriptor_set(dsIdx);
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

		conversionResult.msl = pMSLCompiler->compile();
		conversionResult.resultInfo.hasDemotedFramebufferFetchInput = pMSLCompiler->has_demoted_msl_framebuffer_fetch_subpass_input();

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
	(void)isRTStage;
	if (shaderConfig.options.mslOptions.argument_buffers) {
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
			spvEP = pMSLCompiler->get_entry_point(options.entryPointName, options.entryPointStage);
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

