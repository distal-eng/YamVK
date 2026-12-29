/*
 * MVKShaderModule.mm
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
#include "MVKShaderModule.h"
#include "MVKPipeline.h"
#include "MVKFoundation.h"
#include <MoltenVKShaderConverter/SPIRVReflection.h>
#include <atomic>
#include <sys/stat.h>

using namespace std;
using namespace mvk;

// Stage tag used in shader<tag>-<codeHash>.metal, shared by MVK_CONFIG_SHADER_DUMP_DIR,
// MVK_CONFIG_SHADER_SUBST_DIR, and the substitution's cache-bypass check. Kept in ONE
// place on purpose: if the dump and the substitution ever disagreed on the tag, a
// hand-edited shader would land under a name nothing looks for and silently do nothing.
// ⚠ previously — the ORIGINAL REASON RECORDED HERE WAS WRONG.
// This used to say the config-system string member "comes back EMPTY in external loaders". It
// does not, and the loader was never involved. The real defect was in the driver's own env
// init: every MVK_CONFIG_MEMBER_STRING shared ONE std::string holder, and
// mvkGetEnvVarString() returns holder.c_str() after overwriting it — so with two or more
// string variables set, each earlier member pointed at the LAST one's text (and could
// dangle, since reassigning a std::string may reallocate). .def order puts spoofDeviceName
// last, so on a machine spoofing a device name this member read back as the spoofed NAME.
// The unexplained proof sat on disk for days: this substitution's marker files were written
// into a directory literally named "NVIDIA GeForce RTX 4080" under the game's install.
// Fixed in MVKEnvironment.cpp (one holder per member) and gated by regression
// "config strings do not alias", which reproduces the old behavior NATIVELY.
// getenv is kept here anyway — it is the driver's convention for instruments, it is immune to
// this class of bug by construction, and switching back would be churn for no gain. But the
// config system is NOT untrustworthy, and no future instrument should avoid it for the
// reason this comment used to give.
static const char* mvkShaderSubstDir() {
	static const std::string* dir = [] { const char* s = getenv("MVK_CONFIG_SHADER_SUBST_DIR"); return (s && *s) ? new std::string(s) : nullptr; }();
	return dir ? dir->c_str() : nullptr;
}






static constexpr size_t kMaxTwinCachedShaderLibraries = 8;

static std::atomic<uint32_t> gTwinLibHits{0};
static std::atomic<uint32_t> gTwinLibMisses{0};
static std::atomic<uint32_t> gTwinLibOverflows{0};

static std::atomic<bool> gSamplerObsArmed{false};

MVKMTLFunction::MVKMTLFunction(id<MTLFunction> mtlFunc, const SPIRVToMSLConversionResultInfo scRslts, MTLSize tgSize) {
	_mtlFunction = [mtlFunc retain];		// retained
	shaderConversionResults = scRslts;
	threadGroupSize = tgSize;
}

MVKMTLFunction::MVKMTLFunction(const MVKMTLFunction& other) {
	_mtlFunction = [other._mtlFunction retain];		// retained
	shaderConversionResults = other.shaderConversionResults;
	threadGroupSize = other.threadGroupSize;
}

MVKMTLFunction& MVKMTLFunction::operator=(const MVKMTLFunction& other) {
	// Retain new object first in case it's the same object
	[other._mtlFunction retain];
	[_mtlFunction release];
	_mtlFunction = other._mtlFunction;

	shaderConversionResults = other.shaderConversionResults;
	threadGroupSize = other.threadGroupSize;
	return *this;
}

MVKMTLFunction::~MVKMTLFunction() {
	[_mtlFunction release];
}


#pragma mark -
#pragma mark MVKShaderLibrary

// If the size of the workgroup dimension is specialized, extract it from the
// specialization info, otherwise use the value specified in the SPIR-V shader code.
static uint32_t getWorkgroupDimensionSize(const SPIRVWorkgroupSizeDimension& wgDim, const VkSpecializationInfo* pSpecInfo) {
	if (wgDim.isSpecialized && pSpecInfo) {
		for (uint32_t specIdx = 0; specIdx < pSpecInfo->mapEntryCount; specIdx++) {
			const VkSpecializationMapEntry* pMapEntry = &pSpecInfo->pMapEntries[specIdx];
			if (pMapEntry->constantID == wgDim.specializationID) {
				return *reinterpret_cast<uint32_t*>((uintptr_t)pSpecInfo->pData + pMapEntry->offset) ;
			}
		}
	}
	return wgDim.size;
}

void mvkSnapshotReflectedFunctionConstants(NSArray<MTLFunctionConstant*>* mtlFCs,
										   MVKSmallVector<MVKReflectedFunctionConstant, 16>& outFCs) {
	outFCs.clear();
	if (!mtlFCs || mtlFCs.count == 0) { return; }
	outFCs.reserve(mtlFCs.count);
	for (MTLFunctionConstant* mfc in mtlFCs) {
		if (!mfc) { continue; }
		outFCs.push_back({ static_cast<uint32_t>(mfc.index), mfc.type });
	}
	std::sort(outFCs.begin(), outFCs.end(), [](const MVKReflectedFunctionConstant& a, const MVKReflectedFunctionConstant& b) {
		return a.index < b.index;
	});
}

MVKMTLFunction MVKShaderLibrary::getMTLFunction(const VkSpecializationInfo* pSpecializationInfo,
												VkPipelineCreationFeedback* pShaderFeedback,
												MVKShaderModule* shaderModule) {

	if ( !_mtlLibrary ) { return MVKMTLFunctionNull; }

	id<MTLLibrary> lib = _mtlLibrary;

	// If specialization happens on constants mapped to macro, find or compile a library variant
	// with proper macro definition instead of the "generic" library
	if (pSpecializationInfo && _maySpecializeWithMacro) {
		// Create the list of macro-value mapping
		vector<pair<uint32_t, MVKShaderMacroValue>> spec_list;
		for (uint32_t specIdx = 0; specIdx < pSpecializationInfo->mapEntryCount; specIdx++) {
			const VkSpecializationMapEntry* pMapEntry = &pSpecializationInfo->pMapEntries[specIdx];
			uint32_t const_id = pMapEntry->constantID;
			MVKShaderMacroValue macro_value = {};
			size_t size = min(pMapEntry->size, sizeof(macro_value.value));

			memcpy(&macro_value.value, (char *)pSpecializationInfo->pData + pMapEntry->offset, size);
			macro_value.size = size;
			if (_shaderConversionResultInfo.specializationMacros.find(const_id) != _shaderConversionResultInfo.specializationMacros.end()) {
				spec_list.push_back(make_pair(const_id, macro_value));
			}
		}

		if (!spec_list.empty()) {
			// Sort the specialization list before it is used as a key to index the variants
			std::sort(spec_list.begin(), spec_list.end());
			auto entry = _specializationVariants.find(spec_list);
			if (entry != _specializationVariants.end()) {
				lib = entry->second->_mtlLibrary;
			} else {
				MVKShaderLibrary *new_mvklib = new MVKShaderLibrary(_owner, _shaderConversionResultInfo, _compressedMSL, &spec_list);
				_specializationVariants[spec_list] = new_mvklib;
				lib = new_mvklib->_mtlLibrary;
			}
		}
	}


	@synchronized (getMTLDevice()) {
		@autoreleasepool {
			NSString* mtlFuncName = @(_shaderConversionResultInfo.entryPoint.mtlFunctionName.c_str());

			uint64_t startTime = pShaderFeedback ? mvkGetTimestamp() : getPerformanceTimestamp();
			id<MTLFunction> mtlFunc = [[lib newFunctionWithName: mtlFuncName] autorelease];
			addPerformanceInterval(getPerformanceStats().shaderCompilation.functionRetrieval, startTime);
			if (pShaderFeedback) {
				if (mtlFunc) {
					mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
				}
				pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
			}

			if (mtlFunc) {
				// If the Metal function expects to be specialized, populate Metal function constant values from
				// the Vulkan specialization info, and compile a specialized Metal function, otherwise simply use
				// the unspecialized Metal function.
				NSArray<MTLFunctionConstant*>* mtlFCs = mtlFunc.functionConstantsDictionary.allValues;
				if (mtlFCs.count > 0) {
					// The Metal shader contains function constants and expects to be specialized.
					// Populate the Metal function constant values from the Vulkan specialization info.
					MTLFunctionConstantValues* mtlFCVals = [[MTLFunctionConstantValues new] autorelease];
					if (pSpecializationInfo) {
						// Iterate through the provided Vulkan specialization entries, and populate the
						// Metal function constant value that matches the Vulkan specialization constantID.
						for (uint32_t specIdx = 0; specIdx < pSpecializationInfo->mapEntryCount; specIdx++) {
							const VkSpecializationMapEntry* pMapEntry = &pSpecializationInfo->pMapEntries[specIdx];
							for (MTLFunctionConstant* mfc in mtlFCs) {
								if (mfc.index == pMapEntry->constantID) {
									[mtlFCVals setConstantValue: ((char*)pSpecializationInfo->pData + pMapEntry->offset)
														   type: mfc.type
														atIndex: mfc.index];
									break;
								}
							}
						}
					}

					// Compile the specialized Metal function, and use it instead of the unspecialized Metal function.
					MVKFunctionSpecializer fs(_owner);
					if (pShaderFeedback) {
						startTime = mvkGetTimestamp();
					}
					mtlFunc = [fs.newMTLFunction(lib, mtlFuncName, mtlFCVals) autorelease];
					if (pShaderFeedback) {
						pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
					}
				}
			}

			// Set the debug name. First try name of shader module, otherwise try name of owner.
			NSString* dbName = shaderModule->getDebugName();
			if ( !dbName ) { dbName = _owner->getDebugName(); }
			_owner->setMetalObjectLabel(mtlFunc, dbName);

			auto& wgSize = _shaderConversionResultInfo.entryPoint.workgroupSize;
			return MVKMTLFunction(mtlFunc, _shaderConversionResultInfo, MTLSizeMake(getWorkgroupDimensionSize(wgSize.width, pSpecializationInfo),
																					getWorkgroupDimensionSize(wgSize.height, pSpecializationInfo),
																					getWorkgroupDimensionSize(wgSize.depth, pSpecializationInfo)));
		}
	}
}

void MVKShaderLibrary::setEntryPointName(string& funcName) {
	_shaderConversionResultInfo.entryPoint.mtlFunctionName = funcName;
}

void MVKShaderLibrary::setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z) {
	_directWorkgroupSizeX.store(x, std::memory_order_relaxed);
	_directWorkgroupSizeY.store(y, std::memory_order_relaxed);
	_directWorkgroupSizeZ.store(z, std::memory_order_relaxed);
	_hasDirectWorkgroupSize.store(true, std::memory_order_release);
}

// Sets the cached MSL source code, after first compressing it.
void MVKShaderLibrary::compressMSL(const string& msl) {
	uint64_t startTime = getPerformanceTimestamp();
	_compressedMSL.compress(msl, getMVKConfig().shaderSourceCompressionAlgorithm);
	addPerformanceInterval(getPerformanceStats().shaderCompilation.mslCompress, startTime);
}

// Decompresses the cached MSL into the string.
bool MVKShaderLibrary::decompressMSL(string& msl) {
	uint64_t startTime = getPerformanceTimestamp();
	bool ok = _compressedMSL.decompress(msl);
	addPerformanceInterval(getPerformanceStats().shaderCompilation.mslDecompress, startTime);
	return ok;
}

MVKShaderLibrary::MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
								   const SPIRVToMSLConversionResult& conversionResult) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(true) {

	_shaderConversionResultInfo = conversionResult.resultInfo;
	compressMSL(conversionResult.msl);
	compileLibrary(conversionResult.msl);
}

MVKShaderLibrary::MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
								   const SPIRVToMSLConversionResultInfo& resultInfo,
								   const MVKCompressor<std::string> compressedMSL,
								   const vector<pair<uint32_t, MVKShaderMacroValue> >* specializationMacroDef) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(specializationMacroDef == nullptr) {

	_shaderConversionResultInfo = resultInfo;
	_compressedMSL = compressedMSL;
	string msl;
	decompressMSL(msl);
	compileLibrary(msl, specializationMacroDef);
}

void MVKShaderLibrary::compileLibrary(const string& msl,
									  const vector<pair<uint32_t, MVKShaderMacroValue> >* specializationMacroDef) {
	MVKShaderLibraryCompiler* slc = new MVKShaderLibraryCompiler(_owner);
	NSString* nsSrc = [[NSString alloc] initWithUTF8String: msl.c_str()];	// temp retained

	// If specialization macro is used, translate the id to macro information and pass it to compiler
	vector<pair<MSLSpecializationMacroInfo, MVKShaderMacroValue>> macro_def;
	if (specializationMacroDef) {
		for (auto& def: *specializationMacroDef) {
			const auto& macro_name_iter = _shaderConversionResultInfo.specializationMacros.find(def.first);
			if (macro_name_iter != _shaderConversionResultInfo.specializationMacros.end()) {
				macro_def.push_back(make_pair(macro_name_iter->second, def.second));
			}
		}
	}

	_mtlLibrary = slc->newMTLLibrary(nsSrc, _shaderConversionResultInfo, macro_def);	// retained
	[nsSrc release];														// release temp string
	slc->destroy();
}

MVKShaderLibrary::MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
                                   const void* mslCompiledCodeData,
                                   size_t mslCompiledCodeLength) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(false) {

    uint64_t startTime = getPerformanceTimestamp();
    @autoreleasepool {
        dispatch_data_t shdrData = dispatch_data_create(mslCompiledCodeData,
                                                        mslCompiledCodeLength,
                                                        NULL,
                                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* err = nil;
        _mtlLibrary = [getMTLDevice() newLibraryWithData: shdrData error: &err];    // retained
        handleCompilationError(err, "Compiled shader module creation");
        [shdrData release];
    }
	addPerformanceInterval(getPerformanceStats().shaderCompilation.mslLoad, startTime);
}

MVKShaderLibrary::MVKShaderLibrary(const MVKShaderLibrary& other) :
	MVKBaseDeviceObject(other._device),
	_owner(other._owner),
	_maySpecializeWithMacro(other._maySpecializeWithMacro),
	_specializationVariants(other._specializationVariants) {

	_mtlLibrary = [other._mtlLibrary retain];
	_shaderConversionResultInfo = other._shaderConversionResultInfo;
	_compressedMSL = other._compressedMSL;
}

MVKShaderLibrary& MVKShaderLibrary::operator=(const MVKShaderLibrary& other) {
	if (_mtlLibrary != other._mtlLibrary) {
		[_mtlLibrary release];
		_mtlLibrary = [other._mtlLibrary retain];
	}
	_owner = other._owner;
	_shaderConversionResultInfo = other._shaderConversionResultInfo;
	_compressedMSL = other._compressedMSL;
	return *this;
}

// If err object is nil, the compilation succeeded without any warnings.
// If err object exists, and the MTLLibrary was created, the compilation succeeded, but with warnings.
// If err object exists, and the MTLLibrary was not created, the compilation failed.
void MVKShaderLibrary::handleCompilationError(NSError* err, const char* opDesc) {
    if ( !err ) return;

    if (_mtlLibrary) {
        MVKLogInfo("%s succeeded with warnings (Error code %li):\n%s", opDesc, (long)err.code, err.localizedDescription.UTF8String);
    } else {
		_owner->setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
												   "%s failed (Error code %li):\n%s",
												   opDesc, (long)err.code,
												   err.localizedDescription.UTF8String));
    }
}

MVKShaderLibrary::~MVKShaderLibrary() {
	[_mtlLibrary release];

	for (auto& item: _specializationVariants) {
		delete item.second;
	}
}


#pragma mark -
#pragma mark MVKShaderLibraryCache

MVKShaderLibrary* MVKShaderLibraryCache::getShaderLibrary(SPIRVToMSLConversionConfiguration* pShaderConfig,
														  MVKShaderModule* shaderModule, MVKPipeline* pipeline,
														  bool* pWasAdded, VkPipelineCreationFeedback* pShaderFeedback,
														  uint64_t startTime) {
	bool wasAdded = false;
	MVKShaderLibrary* shLib = findShaderLibrary(pShaderConfig, pShaderFeedback, startTime);
	if ( !shLib && !pipeline->shouldFailOnPipelineCompileRequired() ) {
		SPIRVToMSLConversionResult conversionResult;
		if (shaderModule->convert(pShaderConfig, conversionResult)) {
			shLib = addShaderLibrary(pShaderConfig, conversionResult);
			if (pShaderFeedback) {
				pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
			}
			wasAdded = true;
		}
	}

	if (pWasAdded) { *pWasAdded = wasAdded; }

	return shLib;
}

// Finds and returns a shader library matching the shader config, or returns nullptr if it doesn't exist.
// If a match is found, the shader config is aligned with the shader config of the matching library.
MVKShaderLibrary* MVKShaderLibraryCache::findShaderLibrary(SPIRVToMSLConversionConfiguration* pShaderConfig,
														   VkPipelineCreationFeedback* pShaderFeedback,
														   uint64_t startTime) {
	for (auto& slPair : _shaderLibraries) {
		if (slPair.first.matches(*pShaderConfig)) {
			pShaderConfig->alignWith(slPair.first);
			addPerformanceInterval(getPerformanceStats().shaderCompilation.shaderLibraryFromCache, startTime);
			if (pShaderFeedback) {
				pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
			}
			return slPair.second;
		}
	}
	return nullptr;
}

// Adds and returns a new shader library configured from the specified conversion configuration.
MVKShaderLibrary* MVKShaderLibraryCache::addShaderLibrary(const SPIRVToMSLConversionConfiguration* pShaderConfig,
														  const SPIRVToMSLConversionResult& conversionResult) {
	MVKShaderLibrary* shLib = new MVKShaderLibrary(_owner, conversionResult);
	_shaderLibraries.emplace_back(*pShaderConfig, shLib);
	return shLib;
}

// Adds and returns a new shader library configured from contents read from a pipeline cache.
MVKShaderLibrary* MVKShaderLibraryCache::addShaderLibrary(const SPIRVToMSLConversionConfiguration* pShaderConfig,
														  const SPIRVToMSLConversionResultInfo& resultInfo,
														  const MVKCompressor<std::string> compressedMSL) {
	MVKShaderLibrary* shLib = new MVKShaderLibrary(_owner, resultInfo, compressedMSL);
	_shaderLibraries.emplace_back(*pShaderConfig, shLib);
	return shLib;
}

// Merge another shader library cache with this one. Handle null input.
void MVKShaderLibraryCache::merge(MVKShaderLibraryCache* other) {
	if ( !other ) { return; }
	for (auto& otherPair : other->_shaderLibraries) {
		if ( !findShaderLibrary(&otherPair.first) ) {
			_shaderLibraries.emplace_back(otherPair.first, new MVKShaderLibrary(*otherPair.second));
			_shaderLibraries.back().second->_owner = _owner;
		}
	}
}

MVKShaderLibraryCache::~MVKShaderLibraryCache() {
	for (auto& slPair : _shaderLibraries) { slPair.second->destroy(); }
}


#pragma mark -
#pragma mark MVKShaderModule

// Returns (computing lazily per entry point) the SpecIds of spec constants that structurally
// reshape generated MSL at conversion time (IO-interface arrays or ExecutionModeLocalSizeId
// OpSpecConstantOp dimensions). Direct-MSL modules have no SPIR-V and return empty.
std::vector<uint32_t> MVKShaderModule::getIOArraySizeSpecIDs(SPIRVToMSLConversionConfiguration* pShaderConfig) {
	lock_guard<mutex> lock(_accessLock);
	const spv::ExecutionModel execModel = pShaderConfig->options.entryPointStage;
	const std::string& entryName = pShaderConfig->options.entryPointName;
	for (const auto& entry : _ioArraySizeSpecIDsCache) {
		if (entry.execModel == execModel && entry.entryPointName == entryName) {
			return entry.specIDs;
		}
	}

	std::vector<uint32_t> specIDs;
	if (!_directMSLLibrary) {
		const auto& spvVec = _spvConverter.getSPIRV();
		if ( !spvVec.empty() ) {
			std::string errorLog;
			if ( !mvk::getIOArraySizeSpecConstantIDs(spvVec, execModel, entryName, specIDs, errorLog) ) {
				specIDs.clear();   // scan failure keeps today's behavior (no bake)
			}
		}
	}
	_ioArraySizeSpecIDsCache.push_back({ execModel, entryName, specIDs });
	return specIDs;
}

std::vector<MVKSPIRVSpecConstantDesc> MVKShaderModule::getSPIRVSpecConstantDescs() {
	lock_guard<mutex> lock(_accessLock);
	if (_spirvSpecConstantsCached) {
		return _spirvSpecConstants;
	}

	std::vector<MVKSPIRVSpecConstantDesc> descs;
	if (!_directMSLLibrary) {
		const std::vector<uint32_t>& words = _spvConverter.getSPIRV();
		if (words.size() >= 5 && words[0] == spv::MagicNumber) {
			const uint32_t bound = words[3];
			if (bound > 0 && bound <= (1u << 22)) {
				struct SPVScalarType {
					uint8_t byteSize = 0;
					bool isBool = false;
				};
				struct SPVRawSpecConst {
					uint32_t id = 0;
					uint32_t typeId = 0;
					uint32_t rawWord = 0;
					bool isBoolLit = false;
					bool boolVal = false;
				};
				std::vector<uint32_t> specIDOf(bound, 0);
				std::vector<uint8_t> hasSpecID(bound, 0);
				std::vector<std::pair<uint32_t, uint32_t>> groupDecoratePairs;
				std::vector<SPVScalarType> scalarTypes(bound);
				std::vector<SPVRawSpecConst> rawSpecConsts;

				const size_t wordEnd = words.size();
				for (size_t idx = 5; idx < wordEnd; ) {
					uint32_t word0 = words[idx];
					uint32_t wc = word0 >> 16;
					spv::Op op = static_cast<spv::Op>(word0 & 0xFFFFu);
					if (wc == 0 || wc > wordEnd - idx) { break; }
					if (op == spv::OpFunction) { break; }
					const uint32_t* w = &words[idx];
					idx += wc;

					switch (op) {
						case spv::OpDecorate:
							if (wc >= 4 && w[1] < bound && w[2] == spv::DecorationSpecId) {
								specIDOf[w[1]] = w[3];
								hasSpecID[w[1]] = 1;
							}
							break;
						case spv::OpGroupDecorate:
							if (wc >= 2 && w[1] < bound) {
								for (uint32_t tIdx = 2; tIdx < wc; tIdx++) {
									if (w[tIdx] < bound) {
										groupDecoratePairs.emplace_back(w[1], w[tIdx]);
									}
								}
							}
							break;
						case spv::OpTypeBool:
							if (wc >= 2 && w[1] < bound) {
								scalarTypes[w[1]] = { 4, true };
							}
							break;
						case spv::OpTypeInt:
							if (wc >= 4 && w[1] < bound && (w[2] == 8u || w[2] == 16u || w[2] == 32u)) {
								scalarTypes[w[1]] = { static_cast<uint8_t>(w[2] / 8u), false };
							}
							break;
						case spv::OpTypeFloat:
							if (wc >= 3 && w[1] < bound && (w[2] == 16u || w[2] == 32u)) {
								scalarTypes[w[1]] = { static_cast<uint8_t>(w[2] / 8u), false };
							}
							break;
						case spv::OpSpecConstantTrue:
							if (wc >= 3 && w[1] < bound && w[2] < bound) {
								rawSpecConsts.push_back({ w[2], w[1], 1u, true, true });
							}
							break;
						case spv::OpSpecConstantFalse:
							if (wc >= 3 && w[1] < bound && w[2] < bound) {
								rawSpecConsts.push_back({ w[2], w[1], 0u, true, false });
							}
							break;
						case spv::OpSpecConstant:
							if (wc >= 4 && w[1] < bound && w[2] < bound) {
								rawSpecConsts.push_back({ w[2], w[1], w[3], false, false });
							}
							break;
						default:
							break;
					}
				}

				for (const auto& gp : groupDecoratePairs) {
					if (hasSpecID[gp.first] && !hasSpecID[gp.second]) {
						specIDOf[gp.second] = specIDOf[gp.first];
						hasSpecID[gp.second] = 1;
					}
				}

				std::vector<MVKSPIRVSpecConstantDesc> rawDescs;
				rawDescs.reserve(rawSpecConsts.size());
				for (const auto& rc : rawSpecConsts) {
					if (!hasSpecID[rc.id]) { continue; }
					const SPVScalarType st = scalarTypes[rc.typeId];
					if (st.byteSize == 0) { continue; }
					uint32_t defVal = 0u;
					if (st.isBool) {
						defVal = rc.isBoolLit ? (rc.boolVal ? 1u : 0u) : (rc.rawWord != 0u ? 1u : 0u);
					} else {
						const uint32_t mask = (st.byteSize == 1u) ? 0xFFu : ((st.byteSize == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
						defVal = rc.rawWord & mask;
					}
					rawDescs.push_back({ specIDOf[rc.id], defVal, st.byteSize, st.isBool, true });
				}

				std::sort(rawDescs.begin(), rawDescs.end(), [](const MVKSPIRVSpecConstantDesc& a, const MVKSPIRVSpecConstantDesc& b) {
					return a.specID < b.specID;
				});

				descs.reserve(rawDescs.size());
				for (const auto& d : rawDescs) {
					if (!descs.empty() && descs.back().specID == d.specID) {
						auto& prev = descs.back();
						if (prev.defaultU32 != d.defaultU32 || prev.byteSize != d.byteSize || prev.isBool != d.isBool) {
							prev.hasUniformDefault = false;
							prev.byteSize = std::max(prev.byteSize, d.byteSize);
							prev.isBool = prev.isBool && d.isBool;
						}
					} else {
						descs.push_back(d);
					}
				}
			}
		}
	}

	_spirvSpecConstants = std::move(descs);
	_spirvSpecConstantsCached = true;
	return _spirvSpecConstants;
}

void MVKShaderModule::populateCanonicalFixedSpecConstants(const VkSpecializationInfo* pSpecializationInfo,
														  bool allDeclaredSpecConstants,
														  SPIRVToMSLConversionConfiguration* pShaderConfig) {
	if (!pShaderConfig) { return; }
	pShaderConfig->fixedSpecConstants.clear();
	if (!pSpecializationInfo || pSpecializationInfo->mapEntryCount == 0 ||
		!pSpecializationInfo->pMapEntries || !pSpecializationInfo->pData) {
		return;
	}

	const uint8_t* rawBytes = static_cast<const uint8_t*>(pSpecializationInfo->pData);
	const size_t dataSize = pSpecializationInfo->dataSize;
	auto extractValue = [&](uint32_t targetSpecID, const MVKSPIRVSpecConstantDesc& desc, uint32_t& outVal) -> bool {
		for (uint32_t mi = 0; mi < pSpecializationInfo->mapEntryCount; mi++) {
			const VkSpecializationMapEntry& me = pSpecializationInfo->pMapEntries[mi];
			if (me.constantID != targetSpecID) { continue; }
			if (me.size == 0 || me.offset > dataSize || me.size > (dataSize - me.offset)) {
				return false;
			}
			uint32_t val = 0u;
			if (desc.isBool) {
				uint32_t rawBool = 0u;
				memcpy(&rawBool, rawBytes + me.offset, std::min<size_t>(me.size, sizeof(uint32_t)));
				val = (rawBool != 0u) ? 1u : 0u;
			} else {
				const size_t copyLen = std::min<size_t>(me.size, desc.byteSize);
				memcpy(&val, rawBytes + me.offset, copyLen);
			}
			outVal = val;
			return true;
		}
		return false;
	};

	if (allDeclaredSpecConstants) {
		const std::vector<MVKSPIRVSpecConstantDesc> descs = getSPIRVSpecConstantDescs();
		for (const auto& desc : descs) {
			uint32_t val = 0u;
			if (extractValue(desc.specID, desc, val)) {
				if (!(desc.hasUniformDefault && val == desc.defaultU32)) {
					pShaderConfig->fixedSpecConstants.emplace_back(desc.specID, val);
				}
			}
		}
		return;
	}

	const std::vector<uint32_t> ioIDs = getIOArraySizeSpecIDs(pShaderConfig);
	if (ioIDs.empty()) { return; }
	const std::vector<MVKSPIRVSpecConstantDesc> descs = getSPIRVSpecConstantDescs();
	for (uint32_t specID : ioIDs) {
		MVKSPIRVSpecConstantDesc desc = { specID, 0u, 4, false, false };
		auto it = std::lower_bound(descs.begin(), descs.end(), specID, [](const MVKSPIRVSpecConstantDesc& a, uint32_t id) {
			return a.specID < id;
		});
		if (it != descs.end() && it->specID == specID) {
			desc = *it;
		}
		uint32_t val = 0u;
		if (extractValue(specID, desc, val)) {
			pShaderConfig->fixedSpecConstants.emplace_back(specID, val);
		}
	}
}

static bool mvkWriteDumpFileAtomic(const char* finalPath,
									 const void* p1, size_t n1,
									 const void* p2 = nullptr, size_t n2 = 0) {
	if (!finalPath || !*finalPath) { return false; }
	static std::atomic<uint64_t> sDumpSeq{0};
	uint64_t seq = sDumpSeq.fetch_add(1, std::memory_order_relaxed);
	char tmpPath[PATH_MAX];
	int tlen = snprintf(tmpPath, sizeof(tmpPath), "%s.tmp.%ld.%llu",
						finalPath, (long)getpid(), (unsigned long long)seq);
	if (tlen <= 0 || static_cast<size_t>(tlen) >= sizeof(tmpPath)) { return false; }
	FILE* file = fopen(tmpPath, "wb");
	if (!file) { return false; }
	bool ok = true;
	if (p1 && n1 > 0 && fwrite(p1, 1, n1, file) != n1) { ok = false; }
	if (ok && p2 && n2 > 0 && fwrite(p2, 1, n2, file) != n2) { ok = false; }
	if (fclose(file) != 0) { ok = false; }
	if (!ok || rename(tmpPath, finalPath) != 0) {
		unlink(tmpPath);
		return false;
	}
	return true;
}

void MVKShaderModule::prepareShaderConfig(SPIRVToMSLConversionConfiguration* pShaderConfig,
										  const VkSpecializationInfo* pSpecializationInfo) {
	// the memory-model fences are the converter's default and stay on; the one funnel every
	// conversion passes through (graphics, compute, ray tracing, and the geometry / mesh paths) sets
	// the option explicitly BEFORE the cache lookups below, so the knob that turns it off reaches every
	// stage and is part of every cache key.
	pShaderConfig->options.mslOptions.memory_model_fences = !false;

	// Spec constants that size IO-interface arrays bake the flattened stage-in/out struct's
	// member COUNT into the MSL text, so their values are part of conversion identity
	// (fixedSpecConstants; see SPIRVToMSLConverter.h). Always overwrite — one shaderConfig
	// object serves every stage of a pipeline, so a previous stage's list must not leak in.
	populateCanonicalFixedSpecConstants(pSpecializationInfo, false, pShaderConfig);
}


#pragma mark -
#pragma mark MVKShaderModule

MVKMTLFunction MVKShaderModule::getMTLFunction(SPIRVToMSLConversionConfiguration* pShaderConfig,
											   const VkSpecializationInfo* pSpecializationInfo,
											   MVKPipeline* pipeline,
											   VkPipelineCreationFeedback* pShaderFeedback) {
	MVKShaderLibrary* mvkLib = _directMSLLibrary;
	if ( !mvkLib ) {
		uint64_t startTime = pShaderFeedback ? mvkGetTimestamp() : getPerformanceTimestamp();
		MVKPipelineCache* pipelineCache = pipeline->getPipelineCache();
		if (pipelineCache) {
			mvkLib = pipelineCache->getShaderLibrary(pShaderConfig, this, pipeline, pShaderFeedback, startTime);
		} else {
			lock_guard<mutex> lock(_accessLock);
			mvkLib = _shaderLibraryCache.getShaderLibrary(pShaderConfig, this, pipeline, nullptr, pShaderFeedback, startTime);
		}
	} else {
		mvkLib->setEntryPointName(pShaderConfig->options.entryPointName);
		pShaderConfig->markAllInterfaceVarsAndResourcesUsed();
	}

	return mvkLib ? mvkLib->getMTLFunction(pSpecializationInfo, pShaderFeedback, this) : MVKMTLFunctionNull;
}

bool MVKShaderModule::convert(SPIRVToMSLConversionConfiguration* pShaderConfig,
							  SPIRVToMSLConversionResult& conversionResult) {
	const auto& mvkCfg = getMVKConfig();
	bool shouldLogCode = mvkCfg.debugMode;
	bool shouldLogEstimatedGLSL = shouldLogCode && mvkCfg.shaderLogEstimatedGLSL;

	uint64_t startTime = getPerformanceTimestamp();
	bool wasConverted = _spvConverter.convert(*pShaderConfig, conversionResult, shouldLogCode, shouldLogCode, shouldLogEstimatedGLSL);
	addPerformanceInterval(getPerformanceStats().shaderCompilation.spirvToMSL, startTime);

	const char* dumpDir = getMVKConfig().shaderDumpDir;
	if (dumpDir && *dumpDir) {
		char path[PATH_MAX];
		const char* type;
		switch (pShaderConfig->options.entryPointStage) {
			case spv::ExecutionModelVertex:                 type = "-vs"; break;
			case spv::ExecutionModelTessellationControl:    type = "-tcs"; break;
			case spv::ExecutionModelTessellationEvaluation: type = "-tes"; break;
			case spv::ExecutionModelFragment:               type = "-fs"; break;
			case spv::ExecutionModelGeometry:               type = "-gs"; break;
			case spv::ExecutionModelTaskNV:                 type = "-ts"; break;
			case spv::ExecutionModelMeshNV:                 type = "-ms"; break;
			case spv::ExecutionModelGLCompute:              type = "-cs"; break;
			default:                                        type = "";    break;
		}
		mkdir(dumpDir, 0755);
		snprintf(path, sizeof(path), "%s/shader%s-%016zx.spv", dumpDir, type, _key.codeHash);
		FILE* file = fopen(path, "wb");
		if (file) {
			fwrite(_spvConverter.getSPIRV().data(), sizeof(uint32_t), _spvConverter.getSPIRV().size(), file);
			fclose(file);
		}
		snprintf(path, sizeof(path), "%s/shader%s-%016zx.metal", dumpDir, type, _key.codeHash);
		file = fopen(path, "wb");
		if (file) {
			if (wasConverted) {
				fwrite(conversionResult.msl.data(), 1, conversionResult.msl.size(), file);
				fclose(file);
			} else {
				fputs("Failed to convert:\n", file);
				fwrite(conversionResult.resultLog.data(), 1, conversionResult.resultLog.size(), file);
				fclose(file);
			}
		}
	}

	if (wasConverted) {
		if (shouldLogCode) { MVKLogInfo("%s", conversionResult.resultLog.c_str()); }
	} else {
		reportError(VK_ERROR_INITIALIZATION_FAILED, "Unable to convert SPIR-V to MSL:\n%s", conversionResult.resultLog.c_str());
	}
	return wasConverted;
}

std::shared_ptr<const std::vector<uint32_t>> MVKShaderModule::getSPIRVSnapshotLocked() {
	if (_spirvSnapshot && !_spirvSnapshot->empty()) {
		return _spirvSnapshot;
	}
	{
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		if (!_compressedSPIRV._compressed.empty()) {
			std::vector<uint8_t> rawBytes;
			if (!_compressedSPIRV.decompress(rawBytes, SIZE_MAX)) {
				static const auto kEmpty = std::make_shared<const std::vector<uint32_t>>();
				return kEmpty;
			}
			auto vec = std::make_shared<std::vector<uint32_t>>(rawBytes.size() / sizeof(uint32_t));
			if (!vec->empty()) {
				memcpy(vec->data(), rawBytes.data(), vec->size() * sizeof(uint32_t));
			}
			// Deliberately NOT stored in _spirvSnapshot so trimmed modules stay trimmed (U2 64 MiB cap).
			return vec;
		}
	}
	static const auto kEmpty = std::make_shared<const std::vector<uint32_t>>();
	return kEmpty;
}

void MVKShaderModule::trimUncompressedSPIRV() {
	lock_guard<mutex> accessLock(_accessLock);
	_spirvSnapshot.reset();
	for (auto& slPair : _shaderLibraryCache._shaderLibraries) {
		slPair.second->destroy();
	}
	_shaderLibraryCache._shaderLibraries.clear();
}

void MVKShaderModule::retainForLibrary() {
	{
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		_libraryRetainCount++;
	}
	retain();
}

void MVKShaderModule::setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z) {
	if(_directMSLLibrary) { _directMSLLibrary->setWorkgroupSize(x, y, z); }
}


#pragma mark Construction

MVKShaderModule::MVKShaderModule(MVKDevice* device,
								 const VkShaderModuleCreateInfo* pCreateInfo) : MVKVulkanAPIDeviceObject(device), _shaderLibraryCache(this) {

	_directMSLLibrary = nullptr;

	size_t codeSize = pCreateInfo->codeSize;

    // Ensure something is there.
    if ( (pCreateInfo->pCode == VK_NULL_HANDLE) || (codeSize < 4) ) {
		setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateShaderModule(): Shader module contains no shader code."));
		return;
	}

	size_t codeHash = 0;

	// Retrieve the magic number to determine what type of shader code has been loaded.
	// NOTE: Shader code should be submitted as SPIR-V. Although some simple direct MSL shaders may work,
	// direct loading of MSL source code or compiled MSL code is not officially supported at this time.
	// Future versions of MoltenVK may support direct MSL submission again.
	uint32_t magicNum = *pCreateInfo->pCode;
	switch (magicNum) {
		case kMVKMagicNumberSPIRVCode: {					// SPIR-V code
			size_t spvCount = (codeSize + 3) >> 2;			// Round up if byte length not exactly on uint32_t boundary

			uint64_t startTime = getPerformanceTimestamp();
			codeHash = mvkHash(pCreateInfo->pCode, spvCount);
			addPerformanceInterval(getPerformanceStats().shaderCompilation.hashShaderCode, startTime);

			_spvConverter.setSPIRV(pCreateInfo->pCode, spvCount);

			break;
		}
		case kMVKMagicNumberMSLSourceCode: {				// MSL source code
			size_t hdrSize = sizeof(MVKMSLSPIRVHeader);
			char* pMSLCode = (char*)(uintptr_t(pCreateInfo->pCode) + hdrSize);
			size_t mslCodeLen = codeSize - hdrSize;

			uint64_t startTime = getPerformanceTimestamp();
			codeHash = mvkHash(&magicNum);
			codeHash = mvkHash(pMSLCode, mslCodeLen, codeHash);
			addPerformanceInterval(getPerformanceStats().shaderCompilation.hashShaderCode, startTime);

			SPIRVToMSLConversionResult conversionResult;
			conversionResult.msl = pMSLCode;
			_directMSLLibrary = new MVKShaderLibrary(this, conversionResult);

			break;
		}
		case kMVKMagicNumberMSLCompiledCode: {				// MSL compiled binary code
			size_t hdrSize = sizeof(MVKMSLSPIRVHeader);
			char* pMSLCode = (char*)(uintptr_t(pCreateInfo->pCode) + hdrSize);
			size_t mslCodeLen = codeSize - hdrSize;

			uint64_t startTime = getPerformanceTimestamp();
			codeHash = mvkHash(&magicNum);
			codeHash = mvkHash(pMSLCode, mslCodeLen, codeHash);
			addPerformanceInterval(getPerformanceStats().shaderCompilation.hashShaderCode, startTime);

			_directMSLLibrary = new MVKShaderLibrary(this, (void*)(pMSLCode), mslCodeLen);

			break;
		}
		default:
			setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateShaderModule(): The SPIR-V contains an invalid magic number %x.", magicNum));
			break;
	}

	_key = MVKShaderModuleKey(codeSize, codeHash);
}

MVKShaderModule::~MVKShaderModule() {
	if (_directMSLLibrary) { _directMSLLibrary->destroy(); }
}


#pragma mark -
#pragma mark MVKShaderLibraryCompiler

id<MTLLibrary> MVKShaderLibraryCompiler::newMTLLibrary(NSString* mslSourceCode,
													   const SPIRVToMSLConversionResultInfo& shaderConversionResults,
													   const vector<pair<MSLSpecializationMacroInfo, MVKShaderMacroValue>>& specializationMacroDef) {
	unique_lock<mutex> lock(_completionLock);

	compile(lock, ^{
		auto mtlDev = getMTLDevice();
		@synchronized (mtlDev) {
			@autoreleasepool {
				auto mtlCompileOptions = getDevice()->getMTLCompileOptions(shaderConversionResults.entryPoint.fpFastMathFlags,
																		   shaderConversionResults.isPositionInvariant);
				if (!specializationMacroDef.empty()) {
					size_t macro_count = specializationMacroDef.size();
					NSString *macro_names[macro_count];
					NSNumber *macro_values[macro_count];
					for (uint32_t i = 0; i < specializationMacroDef.size(); i++) {
						macro_names[i] = @(specializationMacroDef[i].first.name.c_str());
						macro_values[i] = getMacroValue(specializationMacroDef[i].first, specializationMacroDef[i].second);
					}
					mtlCompileOptions.preprocessorMacros = [NSDictionary dictionaryWithObjects: macro_values
																					   forKeys: macro_names
																						 count: macro_count];
				}
				logCompilation(mtlCompileOptions);

				[mtlDev newLibraryWithSource: mslSourceCode
									options: mtlCompileOptions
						completionHandler: ^(id<MTLLibrary> mtlLib, NSError* error) {
							bool isLate = compileComplete(mtlLib, error);
							if (isLate) { destroy(); }
						}];
			}
		}
	});

	return [_mtlLibrary retain];
}

NSNumber *MVKShaderLibraryCompiler::getMacroValue(const MSLSpecializationMacroInfo& info,
												  const MVKShaderMacroValue& value) {
	NSNumber *result;

	if (info.isFloat) {
		if (value.size == sizeof(double)) {
			result = [NSNumber numberWithDouble: value.value.f64];
		} else {
			result = [NSNumber numberWithFloat: value.value.f32];
		}
	} else {
		if (info.isSigned) {
			switch (value.size) {
				case 1:
					result = [NSNumber numberWithChar: value.value.si8];
					break;
				case 2:
					result = [NSNumber numberWithShort: value.value.si16];
					break;
				case 4:
					result = [NSNumber numberWithInt: value.value.si32];
					break;
				case 8:
					result = [NSNumber numberWithLongLong: value.value.si64];
					break;
				default:
					result = [NSNumber numberWithInt: value.value.si32];
					break;
			}
		} else {
			switch (value.size) {
				case 1:
					result = [NSNumber numberWithUnsignedChar: value.value.ui8];
					break;
				case 2:
					result = [NSNumber numberWithUnsignedShort: value.value.ui16];
					break;
				case 4:
					result = [NSNumber numberWithUnsignedInt: value.value.ui32];
					break;
				case 8:
					result = [NSNumber numberWithUnsignedLongLong: value.value.ui64];
					break;
				default:
					result = [NSNumber numberWithUnsignedInt: value.value.ui32];
					break;
			}
		}
	}

	return result;
}

void MVKShaderLibraryCompiler::handleError() {
	if (_mtlLibrary) {
		MVKLogInfo("%s compilation succeeded with warnings (Error code %li):\n%s", _compilerType.c_str(),
				   (long)_compileError.code, _compileError.localizedDescription.UTF8String);
	} else {
		MVKMetalCompiler::handleError();
	}
}

bool MVKShaderLibraryCompiler::compileComplete(id<MTLLibrary> mtlLibrary, NSError* compileError) {
	lock_guard<mutex> lock(_completionLock);

	_mtlLibrary = [mtlLibrary retain];		// retained
	return endCompile(compileError);
}

void MVKShaderLibraryCompiler::logCompilation(MTLCompileOptions* mtlCompOpt) {
	if ( !getMVKConfig().debugMode ) { return; }

#if MVK_XCODE_16
	if ([mtlCompOpt respondsToSelector: @selector(mathMode)]) {
		const char* mathModeName = "Unknown";
		switch (mtlCompOpt.mathMode) {
			case MTLMathModeFast:
				mathModeName = "Fast";
				break;
			case MTLMathModeRelaxed:
				mathModeName = "Relaxed";
				break;
			case MTLMathModeSafe:
				mathModeName = "Safe";
				break;
			default:
				break;
		}
		const char* mathFPFName = "Unknown";
		switch (mtlCompOpt.mathFloatingPointFunctions) {
			case MTLMathFloatingPointFunctionsFast:
				mathFPFName = "Fast";
				break;
			case MTLMathFloatingPointFunctionsPrecise:
				mathFPFName = "Precise";
				break;
			default:
				break;
		}
		MVKLogInfo("Compiling Metal shader with MathMode %s, MathFloatingPointFunctions %s, and PreserveInvariance %sabled.",
				   mathModeName, mathFPFName, mtlCompOpt.preserveInvariance ? "en" : "dis");
	} else
#endif
	{
		MVKLogInfo("Compiling Metal shader with FastMath %sabled and PreserveInvariance %sabled.",
				   mtlCompOpt.fastMathEnabled ? "en" : "dis", mtlCompOpt.preserveInvariance ? "en" : "dis");
	}
}

std::string MVKShaderLibraryCompiler::formatCompilationLog(MTLCompileOptions* mtlCompOpt) {
	if ( !getMVKConfig().debugMode ) { return ""; }

#if MVK_XCODE_16
	if ([mtlCompOpt respondsToSelector: @selector(mathMode)]) {
		const char* mathModeName = "Unknown";
		switch (mtlCompOpt.mathMode) {
			case MTLMathModeFast:
				mathModeName = "Fast";
				break;
			case MTLMathModeRelaxed:
				mathModeName = "Relaxed";
				break;
			case MTLMathModeSafe:
				mathModeName = "Safe";
				break;
			default:
				break;
		}
		const char* mathFPFName = "Unknown";
		switch (mtlCompOpt.mathFloatingPointFunctions) {
			case MTLMathFloatingPointFunctionsFast:
				mathFPFName = "Fast";
				break;
			case MTLMathFloatingPointFunctionsPrecise:
				mathFPFName = "Precise";
				break;
			default:
				break;
		}
		NSString* msg = [NSString stringWithFormat: @"Compiling Metal shader with MathMode %s, MathFloatingPointFunctions %s, and PreserveInvariance %sabled.",
						 mathModeName, mathFPFName, mtlCompOpt.preserveInvariance ? "en" : "dis"];
		return msg ? msg.UTF8String : "";
	} else
#endif
	{
		NSString* msg = [NSString stringWithFormat: @"Compiling Metal shader with FastMath %sabled and PreserveInvariance %sabled.",
						 mtlCompOpt.fastMathEnabled ? "en" : "dis", mtlCompOpt.preserveInvariance ? "en" : "dis"];
		return msg ? msg.UTF8String : "";
	}
}


#pragma mark Construction

MVKShaderLibraryCompiler::~MVKShaderLibraryCompiler() {
	if (_mtlLibrary) {
		@synchronized (_mtlDevice) {
			[_mtlLibrary release];
		}
	}
}


#pragma mark -
#pragma mark MVKFunctionSpecializer

id<MTLFunction> MVKFunctionSpecializer::newMTLFunction(id<MTLLibrary> mtlLibrary,
													   NSString* funcName,
													   MTLFunctionConstantValues* constantValues,
													   MVKDeferredCompileDiagnostics* pDeferredDiag) {
	// Always route compile diagnostics and Y-records through pActiveDiag and emit
	// strictly after _completionLock releases, so no reportError(), stderr/file I/O, or reentrant
	// VkDebugUtilsMessengerEXT callback ever runs under _completionLock.
	id<MTLDevice> mtlDev = _mtlDevice;
	const bool holdDevLock = false;
	MTLFunctionConstantValues* cvCopy = [constantValues copy];
	MVKDeferredCompileDiagnostics localDiag;
	MVKDeferredCompileDiagnostics* pActiveDiag = pDeferredDiag ? pDeferredDiag : &localDiag;
	std::string compObs;
	id<MTLFunction> mtlFn = nil;
	{
		unique_lock<mutex> lock(_completionLock);

		compile(lock, compObs, ^{
			auto startSpec = [&]() {
				[mtlLibrary newFunctionWithName: funcName
								 constantValues: cvCopy
							  completionHandler: ^(id<MTLFunction> mtlFunc, NSError* error) {
								  bool isLate = compileComplete(mtlFunc, error);
								  if (isLate) { destroy(); }
							  }];
			};
			if (holdDevLock) {
				startSpec();
			} else {
				@synchronized (mtlDev) {
					startSpec();
				}
			}
		}, pActiveDiag);

		mtlFn = [_mtlFunction retain];
	}
	[cvCopy release];
	if (!compObs.empty()) {
		pActiveDiag->compileObs.push_back(std::move(compObs));
	}
	if (!pDeferredDiag) {
		localDiag.emit();
	}
	return mtlFn;
}

bool MVKFunctionSpecializer::compileComplete(id<MTLFunction> mtlFunction, NSError* compileError) {
	lock_guard<mutex> lock(_completionLock);

	_mtlFunction = [mtlFunction retain];		// retained
	return endCompile(compileError);
}

#pragma mark Construction

MVKFunctionSpecializer::~MVKFunctionSpecializer() {
	if (_mtlFunction) {
		@synchronized (_mtlDevice) {
			[_mtlFunction release];
		}
	}
}

