/*
 * SPIRVReflection.h
 *
 * Copyright (c) 2019-2026 Chip Davis for Codeweavers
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
#ifndef __SPIRVReflection_h_
#define __SPIRVReflection_h_ 1

#include <spirv.hpp>
#include <spirv_common.hpp>
#include <spirv_parser.hpp>
#include <spirv_reflect.hpp>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>


namespace mvk {

#pragma mark -
#pragma mark SPIRVTessReflectionData

	/**
	 * Reflection data for a pair of tessellation shaders.
	 * This contains the information needed to construct a tessellation pipeline.
	 */
	struct SPIRVTessReflectionData {
		/** The partition mode, one of SpacingEqual, SpacingFractionalEven, or SpacingFractionalOdd. */
		spv::ExecutionMode partitionMode = spv::ExecutionModeMax;

		/** The winding order of generated triangles, one of VertexOrderCw or VertexOrderCcw. */
		spv::ExecutionMode windingOrder = spv::ExecutionModeMax;

		/** Whether or not tessellation should produce points instead of lines or triangles. */
		bool pointMode = false;

		/** The kind of patch expected as input, one of Triangles, Quads, or Isolines. */
		spv::ExecutionMode patchKind = spv::ExecutionModeMax;

		/** The number of control points output by the tessellation control shader. */
		uint32_t numControlPoints = 0;
	};

#pragma mark -
#pragma mark SPIRVShaderInterfaceVariable

	/**
	 * Reflection data on a single interface variable of a shader.
	 * This contains the information needed to construct a
	 * stage-input descriptor for the next stage of a pipeline.
	 */
	struct SPIRVShaderInterfaceVariable {
		/** The type of the variable. */
		SPIRV_CROSS_NAMESPACE::SPIRType::BaseType baseType;

		/** The vector size, if a vector. */
		uint32_t vecWidth;

		/** The location number of the variable. */
		uint32_t location;

		/** The component index of the variable. */
		uint32_t component;

		/**
		 * If this is the first member of a struct, this will contain the alignment
		 * of the struct containing this variable, otherwise this will be zero.
		 */
		uint32_t firstStructMemberAlignment;

		/** If this is a builtin, the kind of builtin this is. */
		spv::BuiltIn builtin;

		/** Whether this is a per-patch or per-vertex variable. Only meaningful for tessellation shaders. */
		bool perPatch;

		/** Whether this variable is actually used (read or written) by the shader. */
		bool isUsed;

		/** Whether this is a per-primitive variable (MeshEXT output / Fragment input). */
		bool perPrimitive = false;

		/** Whether this 32-bit uint2/uint4 slot was split from a 64-bit integer stage I/O variable (with_i64). */
		bool isSplit64BitInt = false;

		/** Original signedness when isSplit64BitInt is true (true = Int64, false = UInt64). */
		bool isSigned64BitInt = false;

		/** Exact Metal C++ byte footprint/alignment for wholly-unwritten composite Feeder VS outputs. */
		uint32_t compositeByteSize = 0;
		uint32_t compositeByteAlign = 0;
	};
	typedef SPIRVShaderInterfaceVariable SPIRVShaderOutput;


#pragma mark -
#pragma mark Functions

	template<typename T>
	static inline const T* mvkMaybeGetSPV(const SPIRV_CROSS_NAMESPACE::Compiler& compiler, uint32_t id) {
		const auto& ir = compiler.get_ir();
		if (id == 0 || id >= ir.ids.size() ||
		    ir.ids[id].get_type() != static_cast<SPIRV_CROSS_NAMESPACE::Types>(T::type)) {
			return nullptr;
		}
		return &SPIRV_CROSS_NAMESPACE::variant_get<T>(ir.ids[id]);
	}

	/**
	 * Authoritative workgroup-size evaluator across ExecutionModeLocalSize,
	 * ExecutionModeLocalSizeId (literal constants, specialization constants, and
	 * OpSpecConstantOp), and BuiltInWorkgroupSize.
	 */
	static inline void mvkEvaluateEntryPointWorkgroupSize(const SPIRV_CROSS_NAMESPACE::Compiler& compiler,
														  const SPIRV_CROSS_NAMESPACE::SPIREntryPoint& spvEP,
														  uint32_t outSize[3]) {
		const auto& wgSz = spvEP.workgroup_size;
		auto evalDim = [&](uint32_t id, uint32_t cur) -> uint32_t {
			if (cur != 0) { return cur; }
			if (!id) { return 0; }
			if (const auto* sc = mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstant>(compiler, id)) {
				return sc->scalar();
			}
			if (mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstantOp>(compiler, id)) {
				uint32_t val = 0;
				return compiler.try_evaluate_constant_u32(id, val) ? val : 0;
			}
			return 0;
		};
		if (spvEP.flags.get(spv::ExecutionModeLocalSizeId)) {
			outSize[0] = evalDim(wgSz.id_x, wgSz.x);
			outSize[1] = evalDim(wgSz.id_y, wgSz.y);
			outSize[2] = evalDim(wgSz.id_z, wgSz.z);
		} else {
			outSize[0] = wgSz.x;
			outSize[1] = wgSz.y;
			outSize[2] = wgSz.z;
		}
	}

	/**
	 * Given a tessellation control shader and a tessellation evaluation shader,
	 * both in SPIR-V format, returns tessellation reflection data.
	 */
	template<typename Vs>
	static inline bool getTessReflectionData(const Vs& tesc, const std::string& tescEntryName,
											 const Vs& tese, const std::string& teseEntryName,
											 SPIRVTessReflectionData& reflectData, std::string& errorLog) {
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		try {
#endif
			SPIRV_CROSS_NAMESPACE::CompilerReflection tescReflect(tesc);
			SPIRV_CROSS_NAMESPACE::CompilerReflection teseReflect(tese);

			if (!tescEntryName.empty()) {
				tescReflect.set_entry_point(tescEntryName, spv::ExecutionModelTessellationControl);
			}
			if (!teseEntryName.empty()) {
				teseReflect.set_entry_point(teseEntryName, spv::ExecutionModelTessellationEvaluation);
			}

			tescReflect.compile();
			teseReflect.compile();

			const SPIRV_CROSS_NAMESPACE::Bitset& tescModes = tescReflect.get_execution_mode_bitset();
			const SPIRV_CROSS_NAMESPACE::Bitset& teseModes = teseReflect.get_execution_mode_bitset();

			// Extract the parameters from the shaders.
			if (tescModes.get(spv::ExecutionModeTriangles)) {
				reflectData.patchKind = spv::ExecutionModeTriangles;
			} else if (tescModes.get(spv::ExecutionModeQuads)) {
				reflectData.patchKind = spv::ExecutionModeQuads;
			} else if (tescModes.get(spv::ExecutionModeIsolines)) {
				reflectData.patchKind = spv::ExecutionModeIsolines;
			} else if (teseModes.get(spv::ExecutionModeTriangles)) {
				reflectData.patchKind = spv::ExecutionModeTriangles;
			} else if (teseModes.get(spv::ExecutionModeQuads)) {
				reflectData.patchKind = spv::ExecutionModeQuads;
			} else if (teseModes.get(spv::ExecutionModeIsolines)) {
				reflectData.patchKind = spv::ExecutionModeIsolines;
			} else {
				errorLog = "Neither tessellation shader specifies a patch input mode (Triangles, Quads, or Isolines).";
				return false;
			}

			if (tescModes.get(spv::ExecutionModeVertexOrderCw)) {
				reflectData.windingOrder = spv::ExecutionModeVertexOrderCw;
			} else if (tescModes.get(spv::ExecutionModeVertexOrderCcw)) {
				reflectData.windingOrder = spv::ExecutionModeVertexOrderCcw;
			} else if (teseModes.get(spv::ExecutionModeVertexOrderCw)) {
				reflectData.windingOrder = spv::ExecutionModeVertexOrderCw;
			} else if (teseModes.get(spv::ExecutionModeVertexOrderCcw)) {
				reflectData.windingOrder = spv::ExecutionModeVertexOrderCcw;
			} else {
				errorLog = "Neither tessellation shader specifies a winding order mode (VertexOrderCw or VertexOrderCcw).";
				return false;
			}

			reflectData.pointMode = tescModes.get(spv::ExecutionModePointMode) || teseModes.get(spv::ExecutionModePointMode);

			if (tescModes.get(spv::ExecutionModeSpacingEqual)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingEqual;
			} else if (tescModes.get(spv::ExecutionModeSpacingFractionalEven)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingFractionalEven;
			} else if (tescModes.get(spv::ExecutionModeSpacingFractionalOdd)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingFractionalOdd;
			} else if (teseModes.get(spv::ExecutionModeSpacingEqual)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingEqual;
			} else if (teseModes.get(spv::ExecutionModeSpacingFractionalEven)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingFractionalEven;
			} else if (teseModes.get(spv::ExecutionModeSpacingFractionalOdd)) {
				reflectData.partitionMode = spv::ExecutionModeSpacingFractionalOdd;
			} else {
				errorLog = "Neither tessellation shader specifies a partition mode (SpacingEqual, SpacingFractionalOdd, or SpacingFractionalEven).";
				return false;
			}

			if (tescModes.get(spv::ExecutionModeOutputVertices)) {
				reflectData.numControlPoints = tescReflect.get_execution_mode_argument(spv::ExecutionModeOutputVertices);
			} else if (teseModes.get(spv::ExecutionModeOutputVertices)) {
				reflectData.numControlPoints = teseReflect.get_execution_mode_argument(spv::ExecutionModeOutputVertices);
			} else {
				errorLog = "Neither tessellation shader specifies the number of output control points.";
				return false;
			}

			return true;

#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		} catch (SPIRV_CROSS_NAMESPACE::CompilerError& ex) {
			errorLog = ex.what();
			return false;
		}
#endif
	}

	/**
	 * Fast header-only SPIR-V entry-point matcher for execution-mode queries below.
	 * Scans up to the first OpFunction (execution modes strictly precede all functions).
	 */
	static inline bool matchEntryPointLiteral(const uint32_t* nameWords, size_t maxBytes, const std::string& entryName) {
		if (entryName.empty()) { return true; }
		const char* name = reinterpret_cast<const char*>(nameWords);
		return strnlen(name, maxBytes) == entryName.length() && memcmp(name, entryName.c_str(), entryName.length()) == 0;
	}

	/**
	 * Mesh shader: returns the output-topology execution mode (OutputPoints,
	 * OutputLinesEXT, or OutputTrianglesEXT) of the MeshEXT entry point in the given
	 * SPIR-V, matching entryName when non-empty. An app-mesh pipeline has no
	 * input-assembly topology, so this plays that role for every raster-state decision
	 * keyed on the topology class. Raw header-instruction scan — execution modes precede
	 * all functions, so this never parses the module body. Returns false when there is
	 * no matching MeshEXT entry point or it declares no output topology.
	 */
	static inline bool getMeshOutputTopology(const uint32_t* code, size_t wordCount,
											 const std::string& entryName,
											 spv::ExecutionMode& outTopology) {
		if (!code || wordCount < 5) { return false; }
		uint32_t meshEntryId = 0;
		size_t i = 5;
		while (i < wordCount) {
			uint32_t op = code[i] & 0xffffu;
			uint32_t len = code[i] >> 16;
			if (len == 0 || i + len > wordCount) { return false; }
			if (op == spv::OpEntryPoint && len >= 4) {
				if (code[i+1] == spv::ExecutionModelMeshEXT && !meshEntryId &&
					matchEntryPointLiteral(&code[i+3], (size_t)(len - 3) * 4, entryName)) {
					meshEntryId = code[i+2];
				}
			} else if (op == spv::OpExecutionMode && len >= 3 && meshEntryId && code[i+1] == meshEntryId) {
				spv::ExecutionMode m = spv::ExecutionMode(code[i+2]);
				if (m == spv::ExecutionModeOutputPoints || m == spv::ExecutionModeOutputLinesEXT ||
					m == spv::ExecutionModeOutputTrianglesEXT) {
					outTopology = m;
					return true;
				}
			} else if (op == spv::OpFunction) {
				break;
			}
			i += len;
		}
		return false;
	}

	/**
	 * Returns the output-topology execution mode (OutputPoints, OutputLineStrip, or
	 * OutputTriangleStrip) of the Geometry entry point in the given SPIR-V, matching
	 * entryName when non-empty. Optionally reports whether ExecutionModeXfb is declared on
	 * that entry point in the same O(header) pass.
	 */
	static inline bool getGeometryOutputTopology(const uint32_t* code, size_t wordCount,
												 const std::string& entryName,
												 spv::ExecutionMode& outTopology,
												 bool* pOutHasXfb = nullptr) {
		if (pOutHasXfb) { *pOutHasXfb = false; }
		if (!code || wordCount < 5) { return false; }
		uint32_t gsEntryId = 0;
		bool foundTopo = false;
		size_t i = 5;
		while (i < wordCount) {
			uint32_t op = code[i] & 0xffffu;
			uint32_t len = code[i] >> 16;
			if (len == 0 || i + len > wordCount) { return false; }
			if (op == spv::OpEntryPoint && len >= 4) {
				if (code[i+1] == spv::ExecutionModelGeometry && !gsEntryId &&
					matchEntryPointLiteral(&code[i+3], (size_t)(len - 3) * 4, entryName)) {
					gsEntryId = code[i+2];
				}
			} else if (op == spv::OpExecutionMode && len >= 3 && gsEntryId && code[i+1] == gsEntryId) {
				spv::ExecutionMode m = spv::ExecutionMode(code[i+2]);
				if (m == spv::ExecutionModeOutputPoints || m == spv::ExecutionModeOutputLineStrip ||
					m == spv::ExecutionModeOutputTriangleStrip) {
					outTopology = m;
					foundTopo = true;
					if (!pOutHasXfb) { return true; }
				} else if (m == spv::ExecutionModeXfb && pOutHasXfb) {
					*pOutHasXfb = true;
				}
			} else if (op == spv::OpFunction) {
				break;
			}
			i += len;
		}
		return foundTopo;
	}

	/**
	 * Returns the effective output-topology execution mode declared on a TessellationControl
	 * or TessellationEvaluation entry point. Scans all OpExecutionMode declarations up to OpFunction
	 * so ExecutionModePointMode takes precedence over the patch domain (Triangles, Quads, Isolines)
	 * per Vulkan §23.2.
	 */
	static inline bool getTessStageOutputTopology(const uint32_t* code, size_t wordCount,
												  spv::ExecutionModel execModel,
												  const std::string& entryName,
												  spv::ExecutionMode& outTopology) {
		if (!code || wordCount < 5) { return false; }
		uint32_t entryId = 0;
		bool hasPointMode = false;
		bool hasDomainMode = false;
		spv::ExecutionMode domainMode = spv::ExecutionModeTriangles;
		size_t i = 5;
		while (i < wordCount) {
			uint32_t op = code[i] & 0xffffu;
			uint32_t len = code[i] >> 16;
			if (len == 0 || i + len > wordCount) { return false; }
			if (op == spv::OpEntryPoint && len >= 4) {
				if (code[i+1] == static_cast<uint32_t>(execModel) && !entryId &&
					matchEntryPointLiteral(&code[i+3], (size_t)(len - 3) * 4, entryName)) {
					entryId = code[i+2];
				}
			} else if (op == spv::OpExecutionMode && len >= 3 && entryId && code[i+1] == entryId) {
				spv::ExecutionMode m = spv::ExecutionMode(code[i+2]);
				if (m == spv::ExecutionModePointMode) {
					hasPointMode = true;
				} else if (m == spv::ExecutionModeIsolines || m == spv::ExecutionModeTriangles ||
						   m == spv::ExecutionModeQuads) {
					domainMode = m;
					hasDomainMode = true;
				}
			} else if (op == spv::OpFunction) {
				break;
			}
			i += len;
		}
		if (hasPointMode) {
			outTopology = spv::ExecutionModePointMode;
			return true;
		}
		if (hasDomainMode) {
			outTopology = domainMode;
			return true;
		}
		return false;
	}

	static inline bool getTessEvalOutputTopology(const uint32_t* code, size_t wordCount,
												 const std::string& entryName,
												 spv::ExecutionMode& outTopology) {
		return getTessStageOutputTopology(code, wordCount, spv::ExecutionModelTessellationEvaluation, entryName, outTopology);
	}

	/**
	 * Fast header-only check whether the specified SPIR-V entry point declares the given
	 * OpExecutionMode (zero heap allocations, stops at first OpFunction).
	 */
	static inline bool hasExecutionMode(const uint32_t* code, size_t wordCount,
										spv::ExecutionModel model,
										const std::string& entryName,
										spv::ExecutionMode mode) {
		if (!code || wordCount < 5) { return false; }
		uint32_t entryId = 0;
		size_t i = 5;
		while (i < wordCount) {
			uint32_t op = code[i] & 0xffffu;
			uint32_t len = code[i] >> 16;
			if (len == 0 || i + len > wordCount) { return false; }
			if (op == spv::OpEntryPoint && len >= 4) {
				if (code[i+1] == static_cast<uint32_t>(model) && !entryId &&
					matchEntryPointLiteral(&code[i+3], (size_t)(len - 3) * 4, entryName)) {
					entryId = code[i+2];
				}
			} else if (op == spv::OpExecutionMode && len >= 3 && entryId && code[i+1] == entryId) {
				if (code[i+2] == static_cast<uint32_t>(mode)) { return true; }
			} else if (op == spv::OpFunction) {
				break;
			}
			i += len;
		}
		return false;
	}

	/** Returns the size in bytes of the interface variable. */
	static inline uint32_t getShaderInterfaceVariableSize(const SPIRVShaderInterfaceVariable& var) {
		if ( !var.isUsed ) { return 0; }		// Unused variables consume no buffer space.

		uint32_t vecWidth = var.vecWidth;
		if (vecWidth == 3) { vecWidth = 4; }	// Metal 3-vectors consume same as 4-vectors.
		switch (var.baseType) {
			case SPIRV_CROSS_NAMESPACE::SPIRType::SByte:
			case SPIRV_CROSS_NAMESPACE::SPIRType::UByte:
				return 1 * vecWidth;
			case SPIRV_CROSS_NAMESPACE::SPIRType::Short:
			case SPIRV_CROSS_NAMESPACE::SPIRType::UShort:
			case SPIRV_CROSS_NAMESPACE::SPIRType::Half:
				return 2 * vecWidth;
			case SPIRV_CROSS_NAMESPACE::SPIRType::Int64:
			case SPIRV_CROSS_NAMESPACE::SPIRType::UInt64:
			case SPIRV_CROSS_NAMESPACE::SPIRType::Double:
				return 8 * vecWidth;
			case SPIRV_CROSS_NAMESPACE::SPIRType::Int:
			case SPIRV_CROSS_NAMESPACE::SPIRType::UInt:
			case SPIRV_CROSS_NAMESPACE::SPIRType::Float:
			default:
				return 4 * vecWidth;
		}
	}
	static inline uint32_t getShaderOutputSize(const SPIRVShaderOutput& output) {
		return getShaderInterfaceVariableSize(output);
	}

	/**
	 * Returns the alignment of the shader interface variable, which typically matches the size of the variable,
	 * but the first member of a nested struct may inherit special alignment from the struct.
	 */
	static inline uint32_t getShaderInterfaceVariableAlignment(const SPIRVShaderInterfaceVariable& var) {
		if(var.firstStructMemberAlignment && var.isUsed) {
			return var.firstStructMemberAlignment;
		} else {
			return getShaderOutputSize(var);
		}
	}
	static inline uint32_t getShaderOutputAlignment(const SPIRVShaderOutput& output) {
		return getShaderInterfaceVariableAlignment(output);
	}

	auto addSat = [](uint32_t a, uint32_t b) { return a == uint32_t(-1) ? a : a + b; };

	static inline uint32_t evalShaderInterfaceArrayDim(const SPIRV_CROSS_NAMESPACE::CompilerReflection& reflect,
													   const SPIRV_CROSS_NAMESPACE::SPIRType* type,
													   size_t dimIdx) {
		if (type->array_size_literal[dimIdx]) { return type->array[dimIdx]; }
		uint32_t dimID = type->array[dimIdx];
		if (const auto* sc = mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstant>(reflect, dimID)) {
			return sc->scalar() ? sc->scalar() : 1u;
		}
		if (mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstantOp>(reflect, dimID)) {
			uint32_t val = 0;
			return (reflect.try_evaluate_constant_u32(dimID, val) && val) ? val : 1u;
		}
		return 1u;
	}

	template<typename Vi>
	static inline uint32_t emitShaderInterfaceTypeLeaves(const SPIRV_CROSS_NAMESPACE::CompilerReflection& reflect,
														 Vi& vars, size_t& parentFirstMemberIdx,
														 const SPIRV_CROSS_NAMESPACE::SPIRType* type,
														 spv::StorageClass storage,
														 bool patch, bool perPrimitive,
														 spv::BuiltIn biType, bool isUsed,
														 uint32_t loc, uint32_t cmp,
														 bool split64BitIntStageIO) {
		constexpr size_t kInvalidIdx = std::numeric_limits<size_t>::max();
		if (!type->array.empty()) {
			const uint32_t dimLen = evalShaderInterfaceArrayDim(reflect, type, type->array.size() - 1);
			const SPIRV_CROSS_NAMESPACE::SPIRType* elemType = &reflect.get_type(type->parent_type);
			for (uint32_t i = 0; i < dimLen; i++) {
				loc = emitShaderInterfaceTypeLeaves(reflect, vars, parentFirstMemberIdx, elemType, storage,
													patch, perPrimitive, biType, isUsed, loc, cmp, split64BitIntStageIO);
			}
			return loc;
		}

		if (type->basetype == SPIRV_CROSS_NAMESPACE::SPIRType::Struct) {
			size_t firstMemberIdx = kInvalidIdx;
			size_t mbrCnt = type->member_types.size();
			for (uint32_t mbrIdx = 0; mbrIdx < mbrCnt; mbrIdx++) {
				// Each member may have a location decoration. If not, each member
				// gets an incrementing location based on the base location for the struct.
				uint32_t mbrCmp = cmp;
				if (reflect.has_member_decoration(type->self, mbrIdx, spv::DecorationLocation)) {
					loc = reflect.get_member_decoration(type->self, mbrIdx, spv::DecorationLocation);
					mbrCmp = reflect.get_member_decoration(type->self, mbrIdx, spv::DecorationComponent);
				} else if (reflect.has_member_decoration(type->self, mbrIdx, spv::DecorationComponent)) {
					mbrCmp = reflect.get_member_decoration(type->self, mbrIdx, spv::DecorationComponent);
				}
				// Reset per-member state so builtin/patch/perPrimitive decorations never leak onto subsequent members.
				bool mbrUsed = isUsed;
				auto mbrBiType = biType;
				bool mbrPatch = patch || reflect.has_member_decoration(type->self, mbrIdx, spv::DecorationPatch);
				bool mbrPerPrim = perPrimitive || reflect.has_member_decoration(type->self, mbrIdx, spv::DecorationPerPrimitiveEXT);
				if (reflect.has_member_decoration(type->self, mbrIdx, spv::DecorationBuiltIn)) {
					mbrBiType = (spv::BuiltIn)reflect.get_member_decoration(type->self, mbrIdx, spv::DecorationBuiltIn);
					if (storage == spv::StorageClassOutput &&
						(mbrBiType == spv::BuiltInPrimitivePointIndicesEXT ||
						 mbrBiType == spv::BuiltInPrimitiveLineIndicesEXT ||
						 mbrBiType == spv::BuiltInPrimitiveTriangleIndicesEXT)) {
						continue;
					}
					mbrUsed = reflect.has_active_builtin(mbrBiType, storage);
				}
				const SPIRV_CROSS_NAMESPACE::SPIRType* mbrType = &reflect.get_type(type->member_types[mbrIdx]);
				loc = emitShaderInterfaceTypeLeaves(reflect, vars, firstMemberIdx, mbrType, storage,
													mbrPatch, mbrPerPrim, mbrBiType, mbrUsed, loc, mbrCmp, split64BitIntStageIO);
			}
			// Set the parent's first member alignment to the largest alignment found so far.
			if (parentFirstMemberIdx == kInvalidIdx) {
				parentFirstMemberIdx = firstMemberIdx;
			} else if (firstMemberIdx != kInvalidIdx) {
				vars[parentFirstMemberIdx].firstStructMemberAlignment =
					std::max(vars[parentFirstMemberIdx].firstStructMemberAlignment, vars[firstMemberIdx].firstStructMemberAlignment);
			}
			return loc;
		}

		const bool isI64 = (type->basetype == SPIRV_CROSS_NAMESPACE::SPIRType::Int64 ||
							type->basetype == SPIRV_CROSS_NAMESPACE::SPIRType::UInt64);
		const bool is64Bit = isI64 || (type->basetype == SPIRV_CROSS_NAMESPACE::SPIRType::Double);
		const uint32_t colCnt = std::max(type->columns, 1u);
		for (uint32_t colIdx = 0; colIdx < colCnt; colIdx++) {
			if (split64BitIntStageIO && isI64 && biType == spv::BuiltInMax) {
				const bool isSigned = (type->basetype == SPIRV_CROSS_NAMESPACE::SPIRType::Int64);
				if (type->vecsize <= 2) {
					const uint32_t slotW = type->vecsize * 2u;
					const size_t currIdx = vars.size();
					vars.push_back({SPIRV_CROSS_NAMESPACE::SPIRType::UInt, slotW, loc, cmp, 0, biType, patch, isUsed, perPrimitive, true, isSigned});
					if (parentFirstMemberIdx == kInvalidIdx) { parentFirstMemberIdx = currIdx; }
					vars[parentFirstMemberIdx].firstStructMemberAlignment =
						std::max(vars[parentFirstMemberIdx].firstStructMemberAlignment, getShaderOutputSize(vars[currIdx]));
					loc = addSat(loc, 1);
				} else {
					const uint32_t hiW = (type->vecsize - 2u) * 2u;
					const size_t currIdx0 = vars.size();
					vars.push_back({SPIRV_CROSS_NAMESPACE::SPIRType::UInt, 4u, loc, cmp, 0, biType, patch, isUsed, perPrimitive, true, isSigned});
					if (parentFirstMemberIdx == kInvalidIdx) { parentFirstMemberIdx = currIdx0; }
					vars[parentFirstMemberIdx].firstStructMemberAlignment =
						std::max(vars[parentFirstMemberIdx].firstStructMemberAlignment, getShaderOutputSize(vars[currIdx0]));
					const size_t currIdx1 = vars.size();
					vars.push_back({SPIRV_CROSS_NAMESPACE::SPIRType::UInt, hiW, addSat(loc, 1), 0u, 0, biType, patch, isUsed, perPrimitive, true, isSigned});
					vars[parentFirstMemberIdx].firstStructMemberAlignment =
						std::max(vars[parentFirstMemberIdx].firstStructMemberAlignment, getShaderOutputSize(vars[currIdx1]));
					loc = addSat(loc, 2);
				}
			} else {
				// Use indices instead of raw pointers: vars (MVKSmallVector) may reallocate mid-struct.
				const size_t currIdx = vars.size();
				vars.push_back({type->basetype, type->vecsize, loc, cmp, 0, biType, patch, isUsed, perPrimitive, false, false});
				if (parentFirstMemberIdx == kInvalidIdx) { parentFirstMemberIdx = currIdx; }
				vars[parentFirstMemberIdx].firstStructMemberAlignment =
					std::max(vars[parentFirstMemberIdx].firstStructMemberAlignment, getShaderOutputSize(vars[currIdx]));
				loc = addSat(loc, (is64Bit && type->vecsize >= 3) ? 2u : 1u);
			}
		}
		return loc;
	}

	template<typename Vi>
	static inline uint32_t getShaderInterfaceStructMembers(const SPIRV_CROSS_NAMESPACE::CompilerReflection& reflect,
														   Vi& vars, size_t& parentFirstMemberIdx,
														   const SPIRV_CROSS_NAMESPACE::SPIRType* structType, spv::StorageClass storage,
														   bool patch, uint32_t loc,
														   bool perPrimitive = false, bool split64BitIntStageIO = false) {
		return emitShaderInterfaceTypeLeaves(reflect, vars, parentFirstMemberIdx, structType, storage,
											 patch, perPrimitive, spv::BuiltInMax, true, loc, 0, split64BitIntStageIO);
	}
	template<typename Vo>
	static inline uint32_t getShaderOutputStructMembers(const SPIRV_CROSS_NAMESPACE::CompilerReflection& reflect,
														Vo& outputs, size_t& parentFirstMemberIdx,
														const SPIRV_CROSS_NAMESPACE::SPIRType* structType, spv::StorageClass storage,
														bool patch, uint32_t loc,
														bool perPrimitive = false, bool split64BitIntStageIO = false) {
		return getShaderInterfaceStructMembers(reflect, outputs, parentFirstMemberIdx, structType, storage,
											   patch, loc, perPrimitive, split64BitIntStageIO);
	}

	/** Given a shader in SPIR-V format, returns interface reflection data. */
	template<typename Vs, typename Vi>
	static inline bool getShaderInterfaceVariables(const Vs& spirv, spv::StorageClass storage, spv::ExecutionModel model,
												   const std::string& entryName, Vi& vars, std::string& errorLog,
												   const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecConstants = {},
												   bool split64BitIntStageIO = false) {
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		try {
#endif
			SPIRV_CROSS_NAMESPACE::Parser parser(spirv);
			parser.parse();
			SPIRV_CROSS_NAMESPACE::CompilerReflection reflect(parser.get_parsed_ir());
			if (!entryName.empty()) {
				reflect.set_entry_point(entryName, model);
			}
			for (const auto& fsc : fixedSpecConstants) {
				for (const auto& sc : reflect.get_specialization_constants()) {
					if (sc.constant_id != fsc.first) { continue; }
					if (!mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstant>(reflect, sc.id)) { continue; }
					auto& c = reflect.get_constant(sc.id);
					if (c.m.c[0].vecsize == 1) {
						c.m.c[0].r[0].u32 = fsc.second;
						c.specialization = false;
						reflect.unset_decoration(sc.id, spv::DecorationSpecId);
					}
				}
			}
			reflect.update_active_builtins();

			vars.clear();

			for (auto varID : reflect.get_active_interface_variables()) {
				if (storage != reflect.get_storage_class(varID)) { continue; }

				bool isUsed = true;
				const auto* type = &reflect.get_type(reflect.get_type_from_variable(varID).parent_type);
				bool patch = reflect.has_decoration(varID, spv::DecorationPatch);
				bool perPrimitive = reflect.has_decoration(varID, spv::DecorationPerPrimitiveEXT);
				if (reflect.has_decoration(type->self, spv::DecorationBlock)) {
					// In this case, the Patch decoration is on the members.
					// FIXME It is theoretically possible for some members of a block to have
					// the decoration and some not. What then?
					patch = reflect.has_member_decoration(type->self, 0, spv::DecorationPatch);
				}
				auto biType = spv::BuiltInMax;
				if (reflect.has_decoration(varID, spv::DecorationBuiltIn)) {
					biType = (spv::BuiltIn)reflect.get_decoration(varID, spv::DecorationBuiltIn);
					if (model == spv::ExecutionModelMeshEXT && storage == spv::StorageClassOutput &&
						(biType == spv::BuiltInPrimitivePointIndicesEXT ||
						 biType == spv::BuiltInPrimitiveLineIndicesEXT ||
						 biType == spv::BuiltInPrimitiveTriangleIndicesEXT)) {
						continue;
					}
					isUsed = reflect.has_active_builtin(biType, storage);
				}
				uint32_t loc = -1;
				uint32_t cmp = 0;
				if (reflect.has_decoration(varID, spv::DecorationLocation)) {
					loc = reflect.get_decoration(varID, spv::DecorationLocation);
				}
				if (reflect.has_decoration(varID, spv::DecorationComponent)) {
					cmp = reflect.get_decoration(varID, spv::DecorationComponent);
				}
				// For tessellation shaders and MeshEXT outputs, peel away the outermost vertex/primitive
				// array dimension. SPIRV-Cross adds/indexes the outer array automatically.
				if (((model == spv::ExecutionModelTessellationControl ||
					  (model == spv::ExecutionModelTessellationEvaluation && storage == spv::StorageClassInput)) && !patch &&
					 (biType == spv::BuiltInMax || biType == spv::BuiltInPosition || biType == spv::BuiltInPointSize ||
					  biType == spv::BuiltInClipDistance || biType == spv::BuiltInCullDistance)) ||
					(model == spv::ExecutionModelMeshEXT && storage == spv::StorageClassOutput && !type->array.empty())) {
					type = &reflect.get_type(type->parent_type);
				}

				size_t firstMemberIdx = std::numeric_limits<size_t>::max();
				emitShaderInterfaceTypeLeaves(reflect, vars, firstMemberIdx, type, storage,
											  patch, perPrimitive, biType, isUsed, loc, cmp, split64BitIntStageIO);
			}
			// Sort variables by ascending location.
			std::stable_sort(vars.begin(), vars.end(), [](const SPIRVShaderInterfaceVariable& a, const SPIRVShaderInterfaceVariable& b) {
				return a.location < b.location;
			});
			// Assign locations to variables that don't have one.
			// For MeshEXT and Fragment-feeding raster reflection (split64BitIntStageIO), never assign
			// synthetic user locations to BuiltIn entries so builtins cannot collide with user varyings;
			// tessellation capture-buffer stages still assign sequential attribute locations to builtins.
			const bool skipBuiltinAutoLocation = split64BitIntStageIO || (model == spv::ExecutionModelMeshEXT);
			uint32_t loc = -1;
			for (SPIRVShaderInterfaceVariable& var : vars) {
				if (skipBuiltinAutoLocation && var.builtin != spv::BuiltInMax) { continue; }
				if (var.location == uint32_t(-1)) { var.location = loc + 1; }
				loc = var.location;
			}
			return true;
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		} catch (SPIRV_CROSS_NAMESPACE::CompilerError& ex) {
			errorLog = ex.what();
			return false;
		}
#endif
	}
	template<typename Vs, typename Vo>
	static inline bool getShaderOutputs(const Vs& spirv, spv::ExecutionModel model, const std::string& entryName,
										Vo& outputs, std::string& errorLog,
										const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecConstants = {},
										bool split64BitIntStageIO = false) {
		return getShaderInterfaceVariables(spirv, spv::StorageClassOutput, model, entryName, outputs, errorLog,
										   fixedSpecConstants, split64BitIntStageIO);
	}
	template<typename Vs, typename Vo>
	static inline bool getShaderInputs(const Vs& spirv, spv::ExecutionModel model, const std::string& entryName,
									   Vo& outputs, std::string& errorLog,
									   const std::vector<std::pair<uint32_t, uint32_t>>& fixedSpecConstants = {},
									   bool split64BitIntStageIO = false) {
		return getShaderInterfaceVariables(spirv, spv::StorageClassInput, model, entryName, outputs, errorLog,
										   fixedSpecConstants, split64BitIntStageIO);
	}

	/**
	 * Given a shader in SPIR-V format, returns in isXfb whether the entry point declares the Xfb
	 * execution mode (i.e. whether it captures outputs to transform-feedback buffers honoring the
	 * XfbBuffer/XfbStride/Offset decorations), and in xfbStrides[b] the XfbStride
	 * of each xfb buffer the outputs target, or 0 where nothing targets buffer b.
	 *
	 * The strides are what lets the runtime advance its per-buffer byte counters across the draws
	 * of one capture; the MSL backend knows them but does not report them. They are read here from
	 * EVERY output variable rather than only those surviving into the emitted interface, which
	 * makes this a superset of the buffers the backend will declare — so a declared capture buffer
	 * can never go unbound. The backend stays the sole authority on whether a capture shape is
	 * legal: it throws (failing pipeline creation) on shapes this deliberately does not re-check.
	 */
	template<typename Vs>
	static inline bool getShaderXfbCapture(const Vs& spirv, spv::ExecutionModel model, const std::string& entryName,
										   bool& isXfb, uint32_t* xfbStrides, uint32_t xfbBufferCount,
										   std::string& errorLog) {
		isXfb = false;
		for (uint32_t xfbBuff = 0; xfbBuff < xfbBufferCount; xfbBuff++) { xfbStrides[xfbBuff] = 0; }
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		try {
#endif
			SPIRV_CROSS_NAMESPACE::Parser parser(spirv);
			parser.parse();
			SPIRV_CROSS_NAMESPACE::CompilerReflection reflect(parser.get_parsed_ir());
			if (!entryName.empty()) {
				reflect.set_entry_point(entryName, model);
			}
			isXfb = reflect.get_execution_mode_bitset().get(spv::ExecutionModeXfb);
			if (!isXfb) { return true; }

			auto setStride = [&](uint32_t xfbBuff, uint32_t stride) {
				// Out-of-range buffers and invalid strides are the backend's throw to make.
				if (xfbBuff < xfbBufferCount) { xfbStrides[xfbBuff] = stride; }
			};
			reflect.get_ir().for_each_typed_id<SPIRV_CROSS_NAMESPACE::SPIRVariable>(
				[&](uint32_t varID, const SPIRV_CROSS_NAMESPACE::SPIRVariable& var) {
					if (var.storage != spv::StorageClassOutput) { return; }

					// Standalone variables carry XfbBuffer/XfbStride/Offset themselves (the DXVK shape).
					if (reflect.has_decoration(varID, spv::DecorationXfbBuffer) &&
						reflect.has_decoration(varID, spv::DecorationOffset)) {
						setStride(reflect.get_decoration(varID, spv::DecorationXfbBuffer),
								  reflect.get_decoration(varID, spv::DecorationXfbStride));
					}

					// Block members carry Offset (and possibly XfbBuffer/XfbStride) on the member,
					// falling back to the variable's own XfbBuffer/XfbStride (the glslang shape).
					// An INSTANCED block (Block b[N]) hangs the same member Offsets off the BASE
					// struct — the member decorations are not visible on the array type — and per
					// the GLSL xfb rules instance i captures to buffer base+i: peel the array
					// levels and fan each member's stride across the instance range. Non-literal
					// instance counts stay at 1 — the backend throws on that shape anyway, and this
					// reflection only needs to stay a SUPERSET of the buffers the backend declares.
					uint32_t blockTypeID = reflect.get_type_from_variable(varID).parent_type;
					const auto* blockType = &reflect.get_type(blockTypeID);
					uint32_t instances = 1;
					while (!blockType->array.empty()) {
						if (blockType->array_size_literal.back()) { instances *= blockType->array.back(); }
						blockTypeID = blockType->parent_type;
						blockType = &reflect.get_type(blockTypeID);
					}
					if (blockType->basetype != SPIRV_CROSS_NAMESPACE::SPIRType::Struct) { return; }
					for (uint32_t mbrIdx = 0; mbrIdx < blockType->member_types.size(); mbrIdx++) {
						bool hasMbrBuff = reflect.has_member_decoration(blockTypeID, mbrIdx, spv::DecorationXfbBuffer);
						if ( !reflect.has_member_decoration(blockTypeID, mbrIdx, spv::DecorationOffset) ||
							 !(hasMbrBuff || reflect.has_decoration(varID, spv::DecorationXfbBuffer)) ) { continue; }
						uint32_t xfbBuff = hasMbrBuff ? reflect.get_member_decoration(blockTypeID, mbrIdx, spv::DecorationXfbBuffer)
													  : reflect.get_decoration(varID, spv::DecorationXfbBuffer);
						uint32_t stride = reflect.has_member_decoration(blockTypeID, mbrIdx, spv::DecorationXfbStride)
											  ? reflect.get_member_decoration(blockTypeID, mbrIdx, spv::DecorationXfbStride)
											  : reflect.get_decoration(varID, spv::DecorationXfbStride);
						for (uint32_t inst = 0; inst < instances; inst++) { setStride(xfbBuff + inst, stride); }
					}
				});
			return true;
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		} catch (SPIRV_CROSS_NAMESPACE::CompilerError& ex) {
			errorLog = ex.what();
			return false;
		}
#endif
	}

	/**
	 * Returns (sorted, deduplicated) the SpecIds of all specialization constants whose values
	 * structurally reshape generated MSL at conversion time (and thus belong in
	 * `SPIRVToMSLConversionConfiguration::fixedSpecConstants`):
	 *   1. Recursive `OpSpecConstant` / `OpSpecConstantOp` chains sizing arrays reachable from
	 *      Input / Output / TaskPayloadWorkgroupEXT variables (which alter stage-IO/payload
	 *      struct member counts);
	 *   2. Entry-point `ExecutionModeLocalSizeId` dimensions supplied via `OpSpecConstantOp`
	 *      (which pre-compile passes flatten to literal `LocalSize` unless kept as a direct
	 *      specialized `OpSpecConstant` `[[function_constant]]`).
	 */
	template<typename Vs>
	static inline bool getIOArraySizeSpecConstantIDs(const Vs& spirv, spv::ExecutionModel model,
													 const std::string& entryName,
													 std::vector<uint32_t>& specIDs, std::string& errorLog) {
		specIDs.clear();
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		try {
#endif
			SPIRV_CROSS_NAMESPACE::Parser parser(spirv);
			parser.parse();
			SPIRV_CROSS_NAMESPACE::CompilerReflection reflect(parser.get_parsed_ir());
			if (!entryName.empty()) {
				reflect.set_entry_point(entryName, model);
			}

			const auto& reflectIR = reflect.get_ir();
			if (model == spv::ExecutionModelGeometry) {
				//  : Geometry shaders may freeze scalar spec-constant loop
				// trip counts and EmitVertex guards before lowering to MeshEXT; collect all
				// <= 32-bit scalar DecorationSpecId constants in the module.
				reflectIR.for_each_typed_id<SPIRV_CROSS_NAMESPACE::SPIRConstant>(
					[&](uint32_t id, const SPIRV_CROSS_NAMESPACE::SPIRConstant& c) {
						if (!c.specialization || !reflect.has_decoration(id, spv::DecorationSpecId)) { return; }
						const auto& t = reflect.get_type(c.constant_type);
						if (t.vecsize == 1 && t.columns == 1 && t.width <= 32) {
							specIDs.push_back(reflect.get_decoration(id, spv::DecorationSpecId));
						}
					});
			} else {
				auto maybeGetConstOp = [&](uint32_t id) -> const SPIRV_CROSS_NAMESPACE::SPIRConstantOp* {
					return mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRConstantOp>(reflect, id);
				};
				std::unordered_set<uint32_t> visitedTypes;
				std::unordered_set<uint32_t> visitedConsts;
				std::function<void(uint32_t)> collectConstSpecIDs = [&](uint32_t constID) {
					if (constID == 0 || !visitedConsts.insert(constID).second) { return; }
					if (reflect.has_decoration(constID, spv::DecorationSpecId)) {
						specIDs.push_back(reflect.get_decoration(constID, spv::DecorationSpecId));
					}
					if (const auto* pConstOp = maybeGetConstOp(constID)) {
						for (uint32_t argID : pConstOp->arguments) {
							collectConstSpecIDs(argID);
						}
					}
				};
				std::function<void(uint32_t)> visitType = [&](uint32_t typeID) {
					if (!visitedTypes.insert(typeID).second) { return; }
					const auto& type = reflect.get_type(typeID);
					for (uint32_t lvl = 0; lvl < type.array.size(); lvl++) {
						if (type.array_size_literal[lvl]) { continue; }
						collectConstSpecIDs(type.array[lvl]);
					}
					for (auto mbrTypeID : type.member_types) { visitType(mbrTypeID); }
				};

				// Scope Input / Output / TaskPayloadWorkgroupEXT spec-constant discovery strictly
				// to the selected entry point.
				std::unordered_set<uint32_t> epInterfaceVars;
				std::unordered_set<uint32_t> epReachablePayloadVars;
				bool hasTargetEP = false;
				auto epIt = reflectIR.entry_points.find(reflectIR.default_entry_point);
				if (epIt != reflectIR.entry_points.end()) {
					hasTargetEP = true;
					const auto& targetEP = epIt->second;
					epInterfaceVars.insert(targetEP.interface_variables.begin(), targetEP.interface_variables.end());

					std::unordered_set<uint32_t> visitedFuncs;
					std::vector<uint32_t> worklist;
					if (targetEP.self && visitedFuncs.insert(targetEP.self).second) { worklist.push_back(targetEP.self); }
					auto recordPayloadVar = [&](uint32_t candID) {
						if (const auto* pVar = mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRVariable>(reflect, candID)) {
							if (pVar->storage == spv::StorageClassTaskPayloadWorkgroupEXT) {
								epReachablePayloadVars.insert(candID);
							}
						}
					};
					while (!worklist.empty()) {
						uint32_t fnID = worklist.back();
						worklist.pop_back();
						const auto* pFn = mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRFunction>(reflect, fnID);
						if (!pFn) { continue; }
						for (uint32_t blkID : pFn->blocks) {
							const auto* pBlk = mvkMaybeGetSPV<SPIRV_CROSS_NAMESPACE::SPIRBlock>(reflect, blkID);
							if (!pBlk) { continue; }
							if (pBlk->terminator == SPIRV_CROSS_NAMESPACE::SPIRBlock::EmitMeshTasks && pBlk->mesh.payload) {
								recordPayloadVar(pBlk->mesh.payload);
							}
							for (const auto& phi : pBlk->phi_variables) {
								recordPayloadVar(phi.local_variable);
								recordPayloadVar(phi.function_variable);
							}
							for (const auto& instr : pBlk->ops) {
								if (instr.is_embedded()) { continue; }
								const uint32_t* ops = reflectIR.spirv.data() + instr.offset;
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
				}

				const bool spv14Plus = (reflectIR.get_spirv_version() >= 0x00010400u);
				reflectIR.for_each_typed_id<SPIRV_CROSS_NAMESPACE::SPIRVariable>(
					[&](uint32_t varID, const SPIRV_CROSS_NAMESPACE::SPIRVariable& var) {
						if (var.storage == spv::StorageClassOutput || var.storage == spv::StorageClassInput) {
							if (hasTargetEP && epInterfaceVars.count(varID) == 0) { return; }
							visitType(reflect.get_type_from_variable(varID).parent_type);
						} else if (var.storage == spv::StorageClassTaskPayloadWorkgroupEXT) {
							if (hasTargetEP) {
								if (epReachablePayloadVars.count(varID) == 0) { return; }
								if (spv14Plus && epInterfaceVars.count(varID) == 0) { return; }
							}
							visitType(reflect.get_type_from_variable(varID).parent_type);
						}
					});

				if (reflect.get_execution_mode_bitset().get(spv::ExecutionModeLocalSizeId)) {
					for (uint32_t dimIdx = 0; dimIdx < 3; dimIdx++) {
						uint32_t dimID = reflect.get_execution_mode_argument(spv::ExecutionModeLocalSizeId, dimIdx);
						if (maybeGetConstOp(dimID)) { collectConstSpecIDs(dimID); }
					}
				}
			}

			std::sort(specIDs.begin(), specIDs.end());
			specIDs.erase(std::unique(specIDs.begin(), specIDs.end()), specIDs.end());
			return true;
#ifndef SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
		} catch (SPIRV_CROSS_NAMESPACE::CompilerError& ex) {
			errorLog = ex.what();
			return false;
		}
#endif
	}

}
#endif
