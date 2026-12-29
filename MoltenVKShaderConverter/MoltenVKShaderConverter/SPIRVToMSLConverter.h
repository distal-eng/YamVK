/*
 * SPIRVToMSLConverter.h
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
#ifndef __SPIRVToMSLConverter_h_
#define __SPIRVToMSLConverter_h_ 1

#include "SPIRVFeederRecordLayout.h"
#include <spirv.hpp>
#include <spirv_msl.hpp>
#include <string>
#include <vector>
#include <map>
#include <memory>


namespace mvk {

#pragma mark -
#pragma mark SPIRVToMSLConversionConfiguration

	/**
	 * Options for converting SPIR-V to Metal Shading Language
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct SPIRVToMSLConversionOptions {
		SPIRV_CROSS_NAMESPACE::CompilerMSL::Options mslOptions;
		std::string entryPointName;

		/**
		 * If non-empty, the MSL function emitted for the entry point is given this name,
		 * instead of the automatic rename of the SPIR-V entry point name. Ray tracing
		 * pipeline stages require this: all stage functions of a pipeline are linked into
		 * a single Metal compute pipeline, so each needs a unique MSL function name.
		 */
		std::string mslEntryPointNameOverride;

		/**
		 * Embedded any-hit for procedural hit groups (procedural hit-group ABI).
		 * If non-empty on an any-hit stage, the stage is emitted as a [[visible]] bool
		 * function with the frozen embedded signature (named via mslEntryPointNameOverride,
		 * which must equal this name). If non-empty on an intersection stage, the emitted
		 * intersection function declares this name extern and calls it before committing
		 * each OpReportIntersectionKHR candidate. The pair is linked at pipeline creation
		 * through MTLLinkedFunctions.privateFunctions.
		 */
		std::string rtEmbeddedAnyHitName;

		/**
		 * SOFTWARE TRAVERSAL.
		 * Set on EVERY stage conversion of a ray-tracing pipeline whose any-hit or
		 * intersection stage reaches a ray query. Metal forbids ray traversal inside an
		 * intersection function , so those stages are emitted as ordinary [[visible]]
		 * dispatch-context stage functions instead, and OpTraceRayKHR walks an
		 * intersection_query loop that calls them per candidate.
		 *
		 * ⚠ Must be identical across all stage conversions of one pipeline — it changes the
		 * entry-point signature of two stage kinds and which function table their handles
		 * index. It lives here rather than in mslOptions so it participates in matches() and
		 * in the pipeline-cache archive without growing the byte-compared Options struct.
		 *
		 * ⚠ FALSE for any pipeline Metal can traverse in hardware, which is every pipeline
		 * that works today: this path exists only for ones that cannot be created at all.
		 */
		bool rtSoftwareTraversal = false;

		spv::ExecutionModel entryPointStage = spv::ExecutionModelMax;
		spv::ExecutionMode tessPatchKind = spv::ExecutionModeMax;
		uint32_t numTessControlPoints = 0;
		bool shouldFlipVertexY = true;
		bool shouldFixupClipSpace = false;

		/**
		 * Emulated geometry shader: reserved Metal buffer indices for the synthetic resources the GS->mesh
		 * transform injects, set by MoltenVK when entryPointStage == Geometry (mapped via
		 * add_msl_resource_binding onto (GSToMeshConfig::syntheticDescriptorSet, 0/1)). Ignored for
		 * every other stage. MoltenVK binds the feeder's vertex-record SSBO / the primCount UBO at
		 * these indices at draw time.
		 */
		uint32_t gsMeshInputBufferIndex = 0;
		uint32_t gsMeshPrimCountBufferIndex = 0;
		/// Transform feedback: reserved mesh-stage indices for the transform's xfb capture
		/// interface — the ulong[8] params block at gsXfbParamsBufferIndex ((syntheticSet, 2)) and
		/// capture buffer b at gsXfbBufferIndexBase + b ((syntheticSet, 3+b)). Only bound when the
		/// lowered GS reports gsHasXfb.
		uint32_t gsXfbParamsBufferIndex = 0;
		uint32_t gsXfbBufferIndexBase = 0;
		/// Transform feedback: reserved mesh-stage index for the dynamic-emit per-thread
		/// emitted-primitive count SSBO ((syntheticSet, 7)). Only bound when the lowered GS reports
		/// gsHasXfb && gsXfbDynamic.
		uint32_t gsXfbCountsBufferIndex = 0;
		/// Transform feedback: the vertex stream that rasterizes
		/// (VkPipelineRasterizationStateStreamCreateInfoEXT::rasterizationStream, default 0) —
		/// that stream's markers drive the mesh outputs; other streams are capture-only.
		uint32_t gsRasterizationStream = 0;
		/// Provoking vertex mode for GS->Mesh OutputTriangleStrip & per-prim builtins.
		GSProvokingVertexMode gsProvokingVertexMode = GSProvokingVertexMode::First;

		/**
		 * Returns whether the specified options match this one.
		 * It does if all corresponding elements are equal.
		 */
		bool matches(const SPIRVToMSLConversionOptions& other) const;

		bool hasEntryPoint() const {
			return !entryPointName.empty() && entryPointStage != spv::ExecutionModelMax;
		}

		static std::string printMSLVersion(uint32_t mslVersion, bool includePatch = false);

		SPIRVToMSLConversionOptions();

	} SPIRVToMSLConversionOptions;

	/**
	 * Defines MSL characteristics of a shader interface variable at a particular location.
	 *
	 * The outIsUsedByShader flag is set to true during conversion of SPIR-V to MSL if the shader
	 * makes use of this interface variable. This allows a pipeline to be optimized, and for two
	 * shader conversion configurations to be compared only against the attributes that are
	 * actually used by the shader.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct MSLShaderInterfaceVariable {
		SPIRV_CROSS_NAMESPACE::MSLShaderInterfaceVariable shaderVar;
		uint32_t binding = 0;
		/** Fragment-input harmonization: the previous stage's scalar base type at this location
		 (FragInputPrevOutput encoding — 0 unknown, 1 f32, 2 i32, 3 u32). Part of conversion identity. */
		uint32_t prevStageBaseType = 0;
		bool outIsUsedByShader = false;

		/**
		 * Returns whether the specified interface variable match this one.
		 * It does if all corresponding elements except outIsUsedByShader are equal.
		 */
		bool matches(const MSLShaderInterfaceVariable& other) const;

		MSLShaderInterfaceVariable();

	} MSLShaderInterfaceVariable, MSLShaderInput;

	/**
	 * Matches the binding index of a MSL resource for a binding within a descriptor set.
	 * Taken together, the stage, desc_set and binding combine to form a reference to a resource
	 * descriptor used in a particular shading stage. Generally, only one of the buffer, texture,
	 * or sampler elements will be populated. The outIsUsedByShader flag is set to true during
	 * compilation of SPIR-V to MSL if the shader makes use of this vertex attribute.
	 *
	 * If requiresConstExprSampler is true, the resource is a sampler whose content must be
	 * hardcoded into the MSL as a constexpr type, instead of passed in as a runtime-bound variable.
	 * The content of that constexpr sampler is defined in the constExprSampler parameter.
	 *
	 * The outIsUsedByShader value is set by the shader converter based on the content of the SPIR-V
	 * (and resulting MSL), and is set to true if the shader makes use of this resource binding.
	 * This allows a pipeline to be optimized, and for two shader conversion configurations to
	 * be compared only against the resource bindings that are actually used by the shader.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct MSLResourceBinding {
		SPIRV_CROSS_NAMESPACE::MSLResourceBinding resourceBinding;
		SPIRV_CROSS_NAMESPACE::MSLConstexprSampler constExprSampler;
		bool requiresConstExprSampler = false;
		bool outIsUsedByShader = false;
		bool isInlineUniformBlock = false;

		/**
		 * Returns whether the specified resource binding match this one.
		 * It does if all corresponding elements except outIsUsedByShader are equal.
		 */
		bool matches(const MSLResourceBinding& other) const;

		MSLResourceBinding();

	} MSLResourceBinding;

	/**
	 * Identifies a descriptor binding, and the index into a buffer that
	 * can be used for providing dynamic content like dynamic buffer offsets.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct DescriptorBinding {
		spv::ExecutionModel stage = spv::ExecutionModelMax;
		uint32_t descriptorSet = 0;
		uint32_t binding = 0;
		uint32_t index = 0;

		bool matches(const DescriptorBinding& other) const;

	} DescriptorBinding;

	/**
	 * Identifies a sampler reduction record for a descriptor binding, either carrying the two
	 * constant packed record words directly (immutable sampler) or the index into the per-stage
	 * sampler records buffer (mutable sampler).
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct SamplerRecordDescriptor {
		spv::ExecutionModel stage = spv::ExecutionModelMax;
		uint32_t descriptorSet = 0;
		uint32_t binding = 0;
		uint32_t indexOrWord0 = 0;
		uint32_t word1 = 0;
		bool isConstant = false;

		bool matches(const SamplerRecordDescriptor& other) const;

	} SamplerRecordDescriptor;
	static_assert(sizeof(SamplerRecordDescriptor) == 24, "SamplerRecordDescriptor layout changed; update Cereal archive padding.");

	/**
	 * Identifies a SPIR-V resource binding used by the shader through CompilerMSL's automatic
	 * fallback index assignment (when no explicit MSLResourceBinding was supplied in the
	 * configuration). Recorded separately from resourceBindings so identical repeat pre-convert
	 * queries remain cache hits while conflicting explicit layouts miss cleanly.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct MSLFallbackUsedBinding {
		spv::ExecutionModel stage = spv::ExecutionModelMax;
		uint32_t descriptorSet = 0;
		uint32_t binding = 0;

		bool matchesExplicit(const SPIRV_CROSS_NAMESPACE::MSLResourceBinding& rb) const {
			return stage == rb.stage && descriptorSet == rb.desc_set && binding == rb.binding;
		}

		bool operator==(const MSLFallbackUsedBinding& other) const {
			return stage == other.stage && descriptorSet == other.descriptorSet && binding == other.binding;
		}
	} MSLFallbackUsedBinding;
	static_assert(sizeof(MSLFallbackUsedBinding) == 12, "MSLFallbackUsedBinding layout changed; update Cereal archive padding.");

	/**
	 * Maps one SPIR-V InputAttachmentIndex (0..254) to a Metal [[color(N)]] slot (0..7)
	 * for multi-subpass color framebuffer fetch and VK_KHR_dynamic_rendering_local_read.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct MSLSubpassInputColorEntry {
		uint8_t inputIndex = 0;
		uint8_t metalColorIndex = 0;
	} MSLSubpassInputColorEntry;
	static_assert(sizeof(MSLSubpassInputColorEntry) == 2, "MSLSubpassInputColorEntry layout changed; update Cereal archive padding.");

	/**
	 * Compact 25 B inline POD carrying fragment output [[color(N)]] remaps and mapped color
	 * subpass input [[color(N)]] slots (zero heap allocations).
	 * - fragOutputColorSlots[loc]: default identity {0..7}; trailing [caCnt..7] stay identity
	 *   {caCnt..7}; 0xFF = explicit VK_ATTACHMENT_UNUSED inside [0..caCnt-1].
	 * - subpassInputs[0..subpassInputCount-1]: canonically sorted by inputIndex; unused tail
	 *   [subpassInputCount..7] strictly zeroed {0,0} for deterministic comparison.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct MSLFramebufferFetchSlotMap {
		uint8_t fragOutputColorSlots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
		uint8_t subpassInputCount = 0;
		MSLSubpassInputColorEntry subpassInputs[8] = {};

		bool isIdentity() const;
		bool matches(const MSLFramebufferFetchSlotMap& other) const;
	} MSLFramebufferFetchSlotMap;
	static_assert(sizeof(MSLFramebufferFetchSlotMap) == 25, "MSLFramebufferFetchSlotMap layout changed; update Cereal archive padding.");

	/// Bit flags for gsKeptVertexOutputBuiltins / SPIRVToMSLConversionResultInfo::gsInputBuiltins
	/// live in SPIRVFeederRecordLayout.h (R3 SSOT).
	static_assert(kGSInputBuiltinPointSize == (1u << 0) &&
	              kGSInputBuiltinClipDistance == (1u << 1) &&
	              kGSInputBuiltinCullDistance == (1u << 2),
	              "kGSInputBuiltin* SSOT parity check");

	/**
	 * Configuration passed to the SPIRVToMSLConverter.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct SPIRVToMSLConversionConfiguration {
		SPIRVToMSLConversionOptions options;
		std::vector<MSLShaderInterfaceVariable> shaderInputs;
		std::vector<MSLShaderInterfaceVariable> shaderOutputs;
		std::vector<MSLResourceBinding> resourceBindings;
		std::vector<uint32_t> discreteDescriptorSets;
		std::vector<DescriptorBinding> dynamicBufferDescriptors;

		// Emulated geometry shader: when compiling the vertex stage as the compute feeder of an
		// emulated geometry pipeline, the captured output record must contain exactly the GS's
		// inputs. (location, component) pairs listed here plus, when the flag is set, the
		// PointSize/ClipDistance/CullDistance builtins are masked out of the vertex stage's output
		// interface (mask_stage_output_by_*). Empty/false for every other pipeline kind.
		std::vector<std::pair<uint32_t, uint32_t>> gsMaskedVertexOutputLocComps;
		bool gsMaskVertexOutputBuiltins = false;
		/** shaderInputs (the previous stage's outputs) is a COMPLETE description of that
		 stage's user-location interface. Gates the fragment harmonization pre-pass's zero-fill
		 of inputs at locations the previous stage never writes. Part of conversion identity. */
		bool prevStageOutputsComplete = false;
		/** kGSInputBuiltin* bitmask of builtins the GS reads from gl_in: these stay UNMASKED in the
		 feeder's capture (record members after gl_Position) when gsMaskVertexOutputBuiltins is set. */
		uint32_t gsKeptVertexOutputBuiltins = 0;
		/** Cull-to-clip/GS lowering: set for EVERY stage of an emulated-geometry pipeline. Suppresses the
		 cull->clip lowering pre-pass (transformCullDistanceToClip): the GS path keeps RAW cull for
		 its per-primitive CullPrimitiveEXT rider, so the feeder VS must capture (and the fragment
		 stage must consume) the raw, unmerged clip/cull interface. Part of conversion identity —
		 the same VS/FS module converts differently inside and outside a geometry pipeline. */
		bool gsSuppressCullToClipLowering = false;
		/** VK_EXT_descriptor_buffer: per-descriptor-set bitmask (bit d => set d) whose UBO/SSBO
		 argument-buffer entries use 16-byte spvBufferDescriptor<AS T*> with inline uint length.
		 Placed in the existing 4-byte alignment hole after gsSuppressCullToClipLowering (+532, +0 B). */
		uint32_t sizedBufferDescriptorSetMask = 0;
		/** Specialization constants to resolve to literals BEFORE MSL generation, as sorted
		 (constantID, value) pairs. Needed when a spec constant sizes an INPUT/OUTPUT interface
		 array: the flattened stage-in/out struct's member COUNT bakes into the MSL text, so the
		 macro/function-constant specialization mechanisms (which reuse one MSL text for all
		 values) cannot represent it — the conversion itself must see the final value. Populated
		 by MVKShaderModule only for modules that HAVE such arrays; empty otherwise, leaving
		 conversion identity (and cache keys) untouched. Part of conversion identity. */
		std::vector<std::pair<uint32_t, uint32_t>> fixedSpecConstants;
		std::vector<SamplerRecordDescriptor> samplerRecordDescriptors;
		std::vector<MSLFallbackUsedBinding> outFallbackUsedBindings;
		MSLFramebufferFetchSlotMap fbFetchSlotMap;
		/** VK_EXT_descriptor_buffer: per-descriptor-set bitmask (bit d => set d) whose multi-planar
		 YCbCr combined image-sampler bindings pack planes element-major (`[N * P]`) inside the argument
		 buffer struct. Placed in the trailing 4-byte tail hole after fbFetchSlotMap (+636, +0 B). */
		uint32_t elementMajorPlanarDescriptorSetMask = 0;


		/** Returns whether the pipeline stage being converted supports vertex attributes. */
		bool stageSupportsVertexAttributes() const;

        /** Returns whether the shader input variable at the specified location is used by the shader. */
        bool isShaderInputLocationUsed(uint32_t location) const;

		/** Returns whether the specified built-in shader input variable is used by the shader. */
		bool isShaderInputBuiltInUsed(spv::BuiltIn builtin) const;

		/** Returns the number of shader input variables bound to the specified Vulkan buffer binding, and used by the shader. */
		uint32_t countShaderInputsAt(uint32_t binding) const;

        /** Returns whether the shader output variable at the specified location is used by the shader. */
        bool isShaderOutputLocationUsed(uint32_t location) const;

        /** Returns whether the vertex buffer at the specified Vulkan binding is used by the shader. */
		bool isVertexBufferUsed(uint32_t binding) const { return countShaderInputsAt(binding) > 0; }

		/** Returns whether the resource at the specified descriptor set binding is used by the shader. */
		bool isResourceUsed(spv::ExecutionModel stage, uint32_t descSet, uint32_t binding) const;

		/** Marks all interface variables and resources as being used by the shader. */
		void markAllInterfaceVarsAndResourcesUsed();

        /**
         * Returns whether this configuration matches the other configuration. It does if
		 * the respective options match and any vertex attributes and resource bindings used
		 * by this configuration can be found in the other configuration. Vertex attributes
		 * and resource bindings that are in the other configuration but are not used by
		 * the shader that created this configuration, are ignored.
         */
        bool matches(const SPIRVToMSLConversionConfiguration& other) const;

        /** Aligns certain aspects of this configuration with the source configuration. */
        void alignWith(const SPIRVToMSLConversionConfiguration& srcContext);

	} SPIRVToMSLConversionConfiguration;


#pragma mark -
#pragma mark SPIRVToMSLConversionResult

	/** Supported fast math modes. */
	static inline uint32_t kSPIRVFPFastMathModesSupported = (spv::FPFastMathModeNotNaNMask |
															 spv::FPFastMathModeNotInfMask |
															 spv::FPFastMathModeNSZMask |
															 spv::FPFastMathModeAllowRecipMask |
															 spv::FPFastMathModeAllowReassocMask |
															 spv::FPFastMathModeAllowContractMask);

    /**
     * Describes one dimension of the workgroup size of a SPIR-V entry point, including whether
	 * it is specialized, and if so, the value of the corresponding specialization ID, which
	 * is used to map to a value which will be provided when the MSL is compiled into a pipeline.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
     */
	typedef struct SPIRVWorkgroupSizeDimension {
		uint32_t size = 1;
		uint32_t specializationID = 0;
		bool isSpecialized = false;
	} SPIRVWorkgroupSizeDimension;

	/**
     * Describes a SPIRV entry point, including the Metal function name (which may be
     * different than the Vulkan entry point name if the original name was illegal in Metal),
     * and the size of each workgroup, if the shader is a compute shader.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
     */
	typedef struct SPIRVEntryPoint {
		std::string mtlFunctionName = "main0";
		struct {
			SPIRVWorkgroupSizeDimension width;
			SPIRVWorkgroupSizeDimension height;
			SPIRVWorkgroupSizeDimension depth;
		} workgroupSize;
		uint32_t fpFastMathFlags;
	} SPIRVEntryPoint;

	typedef struct MSLSpecializationMacroInfo {
		std::string name;
		bool isFloat;
		bool isSigned;
	} MSLSpecializationMacroInfo;

	/** Usage bitmask for a reflected scalar dynamic sampler-record function constant . */
	enum SPIRVToMSLSamplerRecordFCUsageFlags : uint32_t {
		kSPIRVToMSLSamplerRecordFCUsedForReduction = 1u << 0,
		kSPIRVToMSLSamplerRecordFCUsedForLodBias   = 1u << 1,
		kSPIRVToMSLSamplerRecordFCUsedForQueryLod  = 1u << 2,
	};

	/**
	 * Reflected hybrid [[function_constant]] pair for a scalar dynamic sampler record.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIPELINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct SPIRVToMSLSamplerRecordFC {
		uint32_t descriptorSet = 0;
		uint32_t binding       = 0;
		uint32_t constantIdX   = 0;
		uint32_t constantIdY   = 0;
		uint32_t usageFlags    = 0;

		bool operator==(const SPIRVToMSLSamplerRecordFC& other) const {
			return descriptorSet == other.descriptorSet &&
				   binding == other.binding &&
				   constantIdX == other.constantIdX &&
				   constantIdY == other.constantIdY &&
				   usageFlags == other.usageFlags;
		}
	} SPIRVToMSLSamplerRecordFC;
	static_assert(sizeof(SPIRVToMSLSamplerRecordFC) == 20 && alignof(SPIRVToMSLSamplerRecordFC) == 4,
				  "SPIRVToMSLSamplerRecordFC layout changed; update Cereal archive padding.");

	/**
	 * Contains information about a shader conversion that can be used to populate a pipeline.
	 *
	 * THIS STRUCT IS STREAMED OUT AS PART OF THE PIEPLINE CACHE.
	 * CHANGES TO THIS STRUCT SHOULD BE CAPTURED IN THE STREAMING LOGIC OF THE PIPELINE CACHE.
	 */
	typedef struct SPIRVToMSLConversionResultInfo {
		SPIRVEntryPoint entryPoint;
		bool isRasterizationDisabled = false;
		bool isPositionInvariant = false;
		bool needsSwizzleBuffer = false;
		bool needsOutputBuffer = false;
		bool needsPatchOutputBuffer = false;
		bool needsBufferSizeBuffer = false;
		bool needsDynamicOffsetBuffer = false;
		bool needsInputThreadgroupMem = false;
		bool needsDispatchBaseBuffer = false;
		bool needsViewRangeBuffer = false;
		bool needsDrawId = false;
		bool usesPhysicalStorageBufferAddressesCapability = false;

		// the per-instance SBT-offset table used to be delivered through an implicit
		// table-address argument (non-RT stages) and a reflected ray-query TLAS binding; both
		// are gone since inline-header layout of the inline AS header — the
		// table lives inside each acceleration structure's own range and the converter reads it
		// through the address every shader already has. No reflection field remains.
		bool needsAtomic64LockTable = false;
		bool usesEmulatedInt64Atomics = false;
		bool emulatedInt64AtomicsMinMaxOnly = false;
		bool needsSamplerRecordsBuffer = false;
		bool needsRobustZeroBuffer = false;
		bool emitsMeshSlabDispatch = false;
		bool needsMeshSlabSpecConstant = false;
		bool hasDemotedFramebufferFetchInput = false;
		std::map<uint32_t, MSLSpecializationMacroInfo> specializationMacros;

		// Emulated geometry shader: set when a geometry shader was lowered to a MeshEXT function
		// (mvk::transformGeometryToMesh). gsMeshThreadsPerThreadgroup is the batch factor B (mesh
		// threads per threadgroup, also the required maxTotalThreadsPerMeshThreadgroup); gsInputVertsPerPrim
		// is the input vertices per primitive (points=1/lines=2/triangles=3) the VS feeder writes;
		// gsInputRecordStride is the byte stride of one input-vertex record in the synthetic input
		// SSBO (== the feeder capture struct's stride; sizes the per-draw capture buffer). All 0
		// when the shader is not a lowered geometry shader.
		uint32_t gsMeshThreadsPerThreadgroup = 0;
		uint32_t gsInputVertsPerPrim = 0;
		uint32_t gsInputRecordStride = 0;
		/// Authoritative recursive Metal C++ feeder record node arena.
		/// MoltenVK shapes the feeder's masked/padded output interface from this.
		std::vector<MVKGSRecordNode> gsRecordNodes;
		/// kGSInputBuiltin* bitmask of gl_in builtins (beyond gl_Position) the GS reads — record
		/// members after gl_Position; the feeder must keep the matching VS outputs unmasked and
		/// declare them next-stage inputs so the capture carries their values.
		uint32_t gsInputBuiltins = 0;
		/// Declared gl_in ClipDistance/CullDistance float-array lengths (valid iff the matching
		/// gsInputBuiltins flag is set). The record carries that many scalar floats per builtin;
		/// the feeder must verify the VS declares the same lengths (record <-> capture byte match).
		uint32_t gsInputClipDistances = 0;
		uint32_t gsInputCullDistances = 0;

		// Transform feedback: set when the lowered GS captures to transform-feedback buffers
		// (single stream). The mesh module expects the tier-A ulong[8] capture params at
		// (syntheticSet, binding 2) and capture buffer b at (syntheticSet, binding 3+b);
		// MoltenVK derives per-draw capture bytes from records-per-input-primitive × strides.
		// gsXfbDynamic: the module has data-dependent emit counts — capture bindings must
		// be redirected to a worst-case SCRATCH buffer, the per-thread emitted-primitive count SSBO
		// (syntheticSet, binding 7) is written on return, and the draw needs the post-draw prefix
		// scan + compaction chain (records-per-input-prim is then the WORST-CASE region stride,
		// whose last primitive slot is per-thread scratch).
		bool     gsHasXfb = false;
		bool     gsXfbDynamic = false;
		bool     gsInputIsAdjacency = false;
		uint8_t  gsInvocations = 0;
		uint32_t gsXfbStrides[4] = {};
		uint32_t gsXfbVertsPerOutPrim = 0;
		uint32_t gsXfbRecordsPerInputPrim = 0;
		/// Transform feedback: the vertex stream captured to each xfb buffer
		/// (valid where gsXfbStrides != 0) and the capture records one input primitive produces
		/// per draw instance PER STREAM — the per-buffer byte accounting is
		/// records[stream[b]] × stride[b]. Single-stream modules report stream 0 everywhere.
		uint32_t gsXfbBufferStream[4] = {};
		uint32_t gsXfbStreamRecordsPerInputPrim[4] = {};

		// Mesh shader (VK_EXT_mesh_shader): taskPayloadSize is the reflected reachable
		// TaskPayloadWorkgroupEXT byte size of a TASK module (0 for a mesh module or a task with
		// no reachable payload — the PSO's payloadMemoryLength). meshSlabSpecConstantID is the
		// dynamic [[function_constant]] index in [0..65535] allocated when needsMeshSlabSpecConstant
		// is true (0 when omitted on zero-grid-builtin mesh-only shaders).
		uint32_t taskPayloadSize = 0;
		uint32_t meshSlabSpecConstantID = 0;

		// reflected hybrid [[function_constant]] bindings for scalar dynamic sampler records.
		std::vector<SPIRVToMSLSamplerRecordFC> samplerRecordFCs;

	} SPIRVToMSLConversionResultInfo;

	/** The results of a SPIRV to MSL conversion. */
	typedef struct SPIRVToMSLConversionResult {
		SPIRVToMSLConversionResultInfo resultInfo = {};
		std::string msl;
		std::string resultLog;
		/** The per-conversion module the driver pre-passes produced (GS->mesh / cull->clip /
		 RT inlining / fragment harmonization), when any of them rewrote it; empty otherwise.
		 The pre-passes work on a per-call COPY of the module (conversions with different
		 configurations rewrite differently, and concurrent conversions must not race), so the
		 post-transform module — what SPIRV-Cross actually consumed — is reported here for the
		 shader-dump path. Per-call state only: NOT part of the pipeline-cache serialization. */
		std::vector<uint32_t> transformedSPIRV;
	} SPIRVToMSLConversionResult;


#pragma mark -
#pragma mark SPIRVToMSLConverter

	/** Converts SPIR-V code to Metal Shading Language code. */
	class SPIRVToMSLConverter {

	public:

		/** Sets the SPIRV code. */
		void setSPIRV(const std::vector<uint32_t>& spirv) {
			_spirv = spirv.empty() ? nullptr : std::make_shared<const std::vector<uint32_t>>(spirv);
		}

		/**
		 * Sets the SPIRV code from the specified array of values.
		 * The length parameter indicates the number of uint values to store.
		 */
		void setSPIRV(const uint32_t* spirvCode, size_t length);

		/** Shares an immutable SPIR-V snapshot without copying. */
		void setSPIRV(std::shared_ptr<const std::vector<uint32_t>> spirv) { _spirv = std::move(spirv); }

		/** Returns a reference to the SPIRV code, set by one of the setSPIRV() functions. */
		const std::vector<uint32_t>& getSPIRV() const {
			static const std::vector<uint32_t> kEmpty;
			return _spirv ? *_spirv : kEmpty;
		}

		/** Returns whether the SPIR-V code has been set. */
		bool hasSPIRV() const { return _spirv && !_spirv->empty(); }

		/**
		 * Converts SPIR-V code, set using setSPIRV() to MSL code.
		 *
		 * The boolean flags indicate whether the original SPIR-V code, the resulting MSL code, 
         * and optionally, the original GLSL (as converted from the SPIR_V), should be logged 
         * to the result log of this converter. This can be useful during shader debugging.
		 */
		bool convert(SPIRVToMSLConversionConfiguration& shaderConfig,
					 SPIRVToMSLConversionResult& conversionResult,
					 bool shouldLogSPIRV = false,
					 bool shouldLogMSL = false,
					 bool shouldLogGLSL = false);

	protected:
		void logMsg(std::string& log, const char* logMsg);
		bool logError(std::string& log, const char* errMsg);
		void logSPIRV(std::string& log, const char* opDesc);
		void logSource(std::string& log, std::string& src, const char* srcLang, const char* opDesc);
		bool validateSPIRV();
		void writeSPIRVToFile(std::string spvFilepath, std::string& log);
		void populateWorkgroupDimension(SPIRVWorkgroupSizeDimension& wgDim, uint32_t size, SPIRV_CROSS_NAMESPACE::SpecializationConstant& spvSpecConst);
		void populateEntryPoint(SPIRV_CROSS_NAMESPACE::CompilerMSL* pMSLCompiler, SPIRVToMSLConversionOptions& options, SPIRVEntryPoint& entryPoint);
		bool usesPhysicalStorageBufferAddressesCapability(SPIRV_CROSS_NAMESPACE::Compiler* pCompiler);
		void populateSpecializationMacros(SPIRV_CROSS_NAMESPACE::CompilerMSL* pMSLCompiler, std::map<uint32_t, MSLSpecializationMacroInfo>& specializationMacros);

		std::shared_ptr<const std::vector<uint32_t>> _spirv;
	};

	/**
	 * returns the byte size (MSL-natural layout, conservatively
	 * rounded up) of the largest RayPayloadKHR / IncomingRayPayloadKHR variable
	 * declared by the module, with specialization-constant values applied
	 * (payload arrays are commonly sized by spec constants). Returns 0 if the
	 * module declares no ray payload or cannot be parsed. Used to size the
	 * per-pipeline traversal payload when the app supplies no
	 * VkRayTracingPipelineInterfaceCreateInfoKHR.
	 */
	uint32_t getRayTracingPayloadByteSize(const std::vector<uint32_t>& spirv,
	                                      const std::map<uint32_t, uint64_t>& specConstValues);

	/**
	 * Ray tracing: the same measurement for HitAttributeKHR variables — the
	 * byte size (MSL-natural layout, conservatively rounded up) of the largest one the
	 * module declares, with specialization-constant values applied. Returns 0 if the module
	 * declares no hit attribute or cannot be parsed.
	 *
	 * ⚠ A ZERO IS "UNKNOWN", NOT "NOTHING". The caller must keep the advertised
	 * maxRayHitAttributeSize (32) in that case: the traversal record's hitAttributes field
	 * is what an accepted OpReportIntersectionKHR's bytes are copied into, and sizing it
	 * from a scan that answered 0 because it threw would truncate them silently.
	 *
	 * Shares naturalSize() with the payload scan above, deliberately: the two answer the
	 * same question about two storage classes, and a second size model that could disagree
	 * with the first is a defect waiting to be found by a pipeline that has both.
	 */
	uint32_t getRayTracingHitAttributeByteSize(const std::vector<uint32_t>& spirv,
	                                           const std::map<uint32_t, uint64_t>& specConstValues);

	/**
	 * static SPIR-V call-graph reachability summary for one ray-tracing stage
	 * entry point across all functions statically reachable from it.
	 */
	struct MVKRTStageReachability {
		bool reachesRayQuery = false;
		bool reachesTraceRay = false;
		bool reachesCallable = false;
		bool readsWorldSpaceBuiltins = false;
		uint32_t traceRayCallCount = 0;
		uint32_t callableCallCount = 0;
	};

	/**
	 * Ray tracing: returns static SPIR-V reachability of OpRayQueryInitializeKHR,
	 * OpTraceRayKHR, and OpExecuteCallableKHR from the named entry point in a single IR walk.
	 * On parse or entry-point lookup failure returns all true conservatively.
	 */
	MVKRTStageReachability getRayTracingStageReachability(const std::vector<uint32_t>& spirv,
	                                                      const std::string& entryName,
	                                                      spv::ExecutionModel model);

	/**
	 * returns whether the named entry point of this module REACHES an
	 * OpRayQueryInitializeKHR. Asked of a pipeline's any-hit and intersection stages: a
	 * yes on either means Metal cannot run that stage as an intersection function ,
	 * so the whole pipeline switches to software traversal.
	 *
	 * ⚠ Reachability, not "the module mentions one" — a module with an uncalled ray-query
	 * helper works on the traversal hardware today and must keep doing so.
	 *
	 * Returns true (the safe answer) if the module cannot be parsed or has no such entry
	 * point; such a module fails conversion regardless.
	 */
	bool rayTracingStageReachesRayQuery(const std::vector<uint32_t>& spirv,
	                                    const std::string& entryName,
	                                    spv::ExecutionModel model);

}
#endif
