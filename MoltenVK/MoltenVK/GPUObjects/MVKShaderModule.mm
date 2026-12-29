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
#include "MVKTestKnobs.h"
#include <MoltenVKShaderConverter/SPIRVReflection.h>
#include <atomic>
#include <sys/stat.h>
#include <unistd.h>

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

// The dump half of the same round trip, and it had the SAME defect the note above describes:
// it was still reading getMVKConfig().shaderDumpDir, so in external loaders it silently wrote
// nothing. An earlier fix updated the substitution side and left this one behind.
// earlier, when a Medium-settings re-dump produced an empty directory while the run
// demonstrably happened (44 MoltenVK banners and the GPU hang, both in the same stderr log).
// Non-static because MVKPipeline.mm dumps the pipeline-level file through the same knob;
// declared in MVKShaderModule.h so the two cannot drift apart on which variable they read.
const char* mvkShaderDumpDir() {
	static const std::string* dir = [] { const char* s = getenv("MVK_CONFIG_SHADER_DUMP_DIR"); return (s && *s) ? new std::string(s) : nullptr; }();
	return dir ? dir->c_str() : nullptr;
}

/**
 * MVK_MEMSEM_TEST_NO_FENCES=1 converts EVERY shader with the converter's `memory_model_fences` OFF —
 * Legacy emission, in which the ordering half of SPIR-V memory semantics (Release / Acquire /
 * AcquireRelease / SequentiallyConsistent on atomics, MakeTexelAvailable / MakeTexelVisible on image
 * operands) is dropped and every atomic is a bare memory_order_relaxed call.
 *
 * ⚠ THIS IS A CONFORMANCE DEFECT ON PURPOSE, AND IT IS THE ONLY WAY THE GATE CAN HAVE FAULT-INJECTION. Image
 * message passing races inside one dispatch without the fences — measured on the CTS kernel
 * memory_model.write_after_read.ext.u32.coherent.atomic_atomic.atomicrmw.queuefamily.payload_local.
 * image.guard_local.image.comp, and in bare Metal.
 * regression `memsem` reads the MSL this knob makes the driver emit and requires it to be the
 * default emission with exactly the fence lines removed.
 *
 * ⚠ IT CHANGES THE SHADER CACHE KEY, by design: `memory_model_fences` is archived with the rest of
 * CompilerMSL::Options (mvkValidateCerealArchiveSize requires every member to be), so a pipeline
 * compiled under this knob can never be served to a run without it.
 *
 * ⚠ NEVER ON IN A SHIPPING RUN.
 */
static bool mvkMemsemTestNoFences() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_MEMSEM_TEST_NO_FENCES");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkSamplerTestUncachedTwinConvert() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool on = [] {
		const char* s = getenv("MVK_SAMPLER_TEST_UNCACHED_TWIN_CONVERT");
		return mvkTestKnobOn(s);
	}();
	return on;
#else
	return false;
#endif
}

static bool mvkSpecCompTestHoldDevLock() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool hold = [] {
		const char* e = getenv("MVK_SPECCOMP_TEST_HOLD_DEV_LOCK");
		return mvkTestKnobOn(e);
	}();
	return hold;
#else
	return false;
#endif
}

static bool mvkSpecCompTestNoHydrateLock() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noLock = [] {
		const char* e = getenv("MVK_SPECCOMP_TEST_NO_HYDRATE_LOCK");
		return mvkTestKnobOn(e);
	}();
	return noLock;
#else
	return false;
#endif
}

static bool mvkSpecCompTestNoFCCacheControl() {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noFC = [] {
		const char* e = getenv("MVK_SPECCOMP_TEST_NO_FC_CACHE_CONTROL");
		return mvkTestKnobOn(e);
	}();
	return noFC;
#else
	return false;
#endif
}

static constexpr size_t kMaxTwinCachedShaderLibraries = 8;

static std::atomic<uint32_t> gTwinLibHits{0};
static std::atomic<uint32_t> gTwinLibMisses{0};
static std::atomic<uint32_t> gTwinLibOverflows{0};

static std::atomic<bool> gSamplerObsArmed{false};
static std::mutex gSamplerObsPathLock;
static std::string gSamplerObsPath MVK_GUARDED_BY(gSamplerObsPathLock);

void mvkRefreshSamplerObsLogPath() {
	const char* envPath = getenv("MVK_SAMPLER_OBS_LOG");
	const bool armed = (envPath && *envPath);
	{
		std::lock_guard<std::mutex> lk(gSamplerObsPathLock);
		gSamplerObsPath = armed ? std::string(envPath) : std::string();
	}
	gSamplerObsArmed.store(armed, std::memory_order_release);
}

void mvkRecordSamplerObsLine(const char* line) {
	if (!line || !*line || !gSamplerObsArmed.load(std::memory_order_acquire)) { return; }
	std::string pathCopy;
	{
		std::lock_guard<std::mutex> lk(gSamplerObsPathLock);
		pathCopy = gSamplerObsPath;
	}
	if (pathCopy.empty()) { return; }
	std::string buf(line);
	buf.push_back('\n');
	if (pathCopy == "1") {
		const char* p = buf.data();
		size_t rem = buf.size();
		while (rem > 0) {
			ssize_t w = ::write(STDERR_FILENO, p, rem);
			if (w > 0) {
				p += w;
				rem -= static_cast<size_t>(w);
			} else if (w < 0 && errno == EINTR) {
				continue;
			} else {
				break;
			}
		}
		return;
	}
	mvkAppendPresentObsBytes(pathCopy.c_str(), buf.data(), buf.size());
}

static void mvkRecordTwinLibObs(const char* event, bool isHit, bool isOverflow) {
	uint32_t hits = gTwinLibHits.load(std::memory_order_relaxed);
	uint32_t misses = gTwinLibMisses.load(std::memory_order_relaxed);
	uint32_t overflows = gTwinLibOverflows.load(std::memory_order_relaxed);
	if (isHit) {
		hits = gTwinLibHits.fetch_add(1, std::memory_order_relaxed) + 1;
	} else {
		misses = gTwinLibMisses.fetch_add(1, std::memory_order_relaxed) + 1;
		if (isOverflow) {
			overflows = gTwinLibOverflows.fetch_add(1, std::memory_order_relaxed) + 1;
		}
	}
	char line[160];
	snprintf(line, sizeof(line), "TWINLIB event=%s hits=%u misses=%u overflows=%u",
			 event, hits, misses, overflows);
	mvkRecordSamplerObsLine(line);
}

static const char* mvkShaderStageTag(spv::ExecutionModel stage) {
	switch (stage) {
		case spv::ExecutionModelVertex:                 return "-vs";
		case spv::ExecutionModelTessellationControl:    return "-tcs";
		case spv::ExecutionModelTessellationEvaluation: return "-tes";
		case spv::ExecutionModelFragment:               return "-fs";
		case spv::ExecutionModelGeometry:               return "-gs";
		case spv::ExecutionModelTaskNV:
		case spv::ExecutionModelTaskEXT:               return "-ts";
		case spv::ExecutionModelMeshNV:
		case spv::ExecutionModelMeshEXT:               return "-ms";
		case spv::ExecutionModelGLCompute:              return "-cs";
		default:                                        return "";
	}
}

// The file stem the dump, the substitution and the substitution's cache-bypass check all use:
// shader<tag>-<codeHash>, plus -<entry> for a ray-tracing pipeline's PAIR conversion.
// ⚠ An RT pipeline converts one SPIR-V module more than once: an any-hit also becomes the embedded
// function a procedural hit group AIR-inlines (spvEmbeddedAH<i>_<a>), and an intersection also gets
// that pair's flavor (spvRTStage<i>_<a>). Those conversions run CONCURRENTLY (via
// dispatch_apply). Under one name, the dump kept whichever finished last and the substitution served
// one text to both conversions, so a substitute written for one conversion broke the other. MEASURED
// earlier: fault-injection testing observed the canonical text where the embedded
// one in 1 of 20 runs, and failed pipeline creation (exit 2) instead of their assertion. A pair
// conversion now has a file of its own. Every canonical name is unchanged.
static void mvkShaderFileStem(char* out, size_t outSize, const SPIRVToMSLConversionConfiguration* pShaderConfig,
							  size_t codeHash, bool includeSamplerSuffix = true) {
	const char* tag = mvkShaderStageTag(pShaderConfig->options.entryPointStage);
	// The MSL name the pipeline gave this conversion; the SPIR-V entry point (options.entryPointName)
	// is the same for every conversion of a module, so it cannot tell them apart.
	const std::string& entry = pShaderConfig->options.mslEntryPointNameOverride;
	const char* srSuffix = !includeSamplerSuffix ? "" :
						   (pShaderConfig->options.mslOptions.emulate_sampler_reduction ? "-sr" :
						   (pShaderConfig->options.mslOptions.emulate_sampler_lod_bias ? "-slb" : ""));
	bool isPair = entry.rfind("spvEmbeddedAH", 0) == 0 ||
				  (entry.rfind("spvRTStage", 0) == 0 && entry.find('_') != std::string::npos);
	if (isPair) {
		snprintf(out, outSize, "shader%s-%016zx-%s%s", tag, codeHash, entry.c_str(), srSuffix);
	} else {
		snprintf(out, outSize, "shader%s-%016zx%s", tag, codeHash, srSuffix);
	}
}

static bool mvkResolveShaderSubstitutePath(const SPIRVToMSLConversionConfiguration* pShaderConfig,
										   size_t codeHash,
										   char* outSubstPath,
										   size_t outSubstPathSize) {
	const char* substDir = mvkShaderSubstDir();
	if (!substDir || !pShaderConfig || !outSubstPath || outSubstPathSize == 0) { return false; }

	char stem[512];
	mvkShaderFileStem(stem, sizeof(stem), pShaderConfig, codeHash, /*includeSamplerSuffix=*/true);
	int n = snprintf(outSubstPath, outSubstPathSize, "%s/%s.metal", substDir, stem);
	if (n > 0 && static_cast<size_t>(n) < outSubstPathSize && access(outSubstPath, R_OK) == 0) {
		return true;
	}
	if (pShaderConfig->options.mslOptions.emulate_sampler_reduction ||
		pShaderConfig->options.mslOptions.emulate_sampler_lod_bias) {
		char baseStem[512];
		mvkShaderFileStem(baseStem, sizeof(baseStem), pShaderConfig, codeHash, /*includeSamplerSuffix=*/false);
		n = snprintf(outSubstPath, outSubstPathSize, "%s/%s.metal", substDir, baseStem);
		if (n > 0 && static_cast<size_t>(n) < outSubstPathSize && access(outSubstPath, R_OK) == 0) {
			return true;
		}
	}
	outSubstPath[0] = '\0';
	return false;
}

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

static size_t mvkMTLDataTypeByteSize(MTLDataType dt) {
	switch (dt) {
		case MTLDataTypeBool:
		case MTLDataTypeChar:
		case MTLDataTypeUChar:   return 1;
		case MTLDataTypeShort:
		case MTLDataTypeUShort:
		case MTLDataTypeHalf:
		case MTLDataTypeBFloat:  return 2;
		case MTLDataTypeInt:
		case MTLDataTypeUInt:
		case MTLDataTypeFloat:   return 4;
		case MTLDataTypeLong:
		case MTLDataTypeULong:   return 8;
		default:                 return 8;
	}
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

void mvkPopulateMTLFunctionConstantValues(const MVKSmallVector<MVKReflectedFunctionConstant, 16>& reflectedFCs,
										  const VkSpecializationMapEntry* pMapEntries,
										  uint32_t mapEntryCount,
										  const void* pData,
										  size_t dataSize,
										  MTLFunctionConstantValues* outVals,
										  std::string* outCanonicalKey,
										  const char* entryPointCStr,
										  uint32_t reservedGateConstantID,
										  bool* outHasReservedGate,
										  MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC> reservedSamplerRecordFCs) {
	if (outHasReservedGate) { *outHasReservedGate = false; }
	if (outCanonicalKey) {
		outCanonicalKey->clear();
		if (entryPointCStr && *entryPointCStr) {
			outCanonicalKey->append(entryPointCStr);
		}
		outCanonicalKey->push_back('\0');
	}
	const uint8_t* rawBytes = static_cast<const uint8_t*>(pData);
	for (const MVKReflectedFunctionConstant& fc : reflectedFCs) {
		if (reservedGateConstantID != UINT32_MAX && fc.index == reservedGateConstantID) {
			uint8_t gateOn = 1u;
			if (outVals) { [outVals setConstantValue: &gateOn type: fc.type atIndex: fc.index]; }
			if (outHasReservedGate) { *outHasReservedGate = true; }
			continue;
		}
		// Vulkan §10.7: ignore app specialization entries colliding with reserved synthetic
		// sampler-record function constants so fallback PSOs keep spvSmpRecHasConst_k == false.
		bool isReservedSamplerRecordFC = false;
		for (const auto& srFC : reservedSamplerRecordFCs) {
			if (fc.index == srFC.constantIdX || fc.index == srFC.constantIdY) {
				isReservedSamplerRecordFC = true;
				break;
			}
		}
		if (isReservedSamplerRecordFC) { continue; }
		const VkSpecializationMapEntry* matched = nullptr;
		if (pMapEntries && rawBytes && mapEntryCount > 0) {
			for (uint32_t i = 0; i < mapEntryCount; ++i) {
				const VkSpecializationMapEntry& me = pMapEntries[i];
				if (me.constantID == fc.index) {
					if (me.size > 0 && me.offset <= dataSize && me.size <= (dataSize - me.offset)) {
						matched = &me;
					}
					break;
				}
			}
		}
		if (!matched) { continue; }
		uint8_t valBuf[64] = {};
		size_t valWidth = 0;
		if (fc.type == MTLDataTypeBool) {
			uint32_t rawBool = 0;
			size_t copyLen = std::min<size_t>(matched->size, sizeof(uint32_t));
			memcpy(&rawBool, rawBytes + matched->offset, copyLen);
			valBuf[0] = (rawBool != 0u) ? 1u : 0u;
			valWidth = 1;
		} else {
			valWidth = std::min<size_t>(mvkMTLDataTypeByteSize(fc.type), sizeof(valBuf));
			size_t copyLen = std::min<size_t>(matched->size, valWidth);
			memcpy(valBuf, rawBytes + matched->offset, copyLen);
		}
		if (outVals) {
			[outVals setConstantValue: valBuf type: fc.type atIndex: fc.index];
		}
		if (outCanonicalKey) {
			uint32_t idxLE = fc.index;
			uint32_t typeLE = static_cast<uint32_t>(fc.type);
			uint8_t widthByte = static_cast<uint8_t>(valWidth);
			outCanonicalKey->append(reinterpret_cast<const char*>(&idxLE), sizeof(idxLE));
			outCanonicalKey->append(reinterpret_cast<const char*>(&typeLE), sizeof(typeLE));
			outCanonicalKey->push_back(static_cast<char>(widthByte));
			outCanonicalKey->append(reinterpret_cast<const char*>(valBuf), valWidth);
		}
	}
}

// If the size of the workgroup dimension is specialized, extract it from the
// specialization info, otherwise use the value specified in the SPIR-V shader code.
static uint32_t getWorkgroupDimensionSize(const SPIRVWorkgroupSizeDimension& wgDim, const VkSpecializationInfo* pSpecInfo) {
	if (wgDim.isSpecialized && pSpecInfo && pSpecInfo->pMapEntries && pSpecInfo->pData) {
		for (uint32_t specIdx = 0; specIdx < pSpecInfo->mapEntryCount; specIdx++) {
			const VkSpecializationMapEntry* pMapEntry = &pSpecInfo->pMapEntries[specIdx];
			if (pMapEntry->constantID == wgDim.specializationID) {
				if (pMapEntry->size >= sizeof(uint32_t) &&
				    pMapEntry->offset <= pSpecInfo->dataSize &&
				    (pSpecInfo->dataSize - pMapEntry->offset) >= sizeof(uint32_t)) {
					uint32_t dimSize = wgDim.size;
					memcpy(&dimSize, reinterpret_cast<const uint8_t*>(pSpecInfo->pData) + pMapEntry->offset, sizeof(uint32_t));
					return dimSize;
				}
				break;
			}
		}
	}
	return wgDim.size;
}

MVKMTLFunction MVKShaderLibrary::getMTLFunction(const VkSpecializationInfo* pSpecializationInfo,
												VkPipelineCreationFeedback* pShaderFeedback,
												MVKShaderModule* shaderModule,
												id<MTLLibrary>* pOutMTLLib,
												MVKVulkanAPIDeviceObject* compileOwner,
												bool failIfCompileRequired,
												const char* entryPointNameOverride,
												MVKDeferredCompileDiagnostics* pOutDeferredDiag,
												MTLFunctionConstantValues** pOutBaseFCValues) {
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }

	auto clearInvalidStageFeedback = [&]() {
		if (pShaderFeedback) {
			pShaderFeedback->flags = 0;
			pShaderFeedback->duration = 0;
		}
	};

	if ( !_mtlLibrary ) {
		clearInvalidStageFeedback();
		return MVKMTLFunctionNull;
	}

	MVKShaderLibrary* targetLib = this;
	id<MTLLibrary> lib = _mtlLibrary;
	MVKVulkanAPIDeviceObject* ownerSnap = _owner.load(std::memory_order_acquire);
	MVKPipelineCacheLoadCompileSink* nullOwnerSink = (!ownerSnap && !compileOwner && _device)
		? new MVKPipelineCacheLoadCompileSink(_device)
		: nullptr;
	struct NullOwnerSinkGuard {
		MVKPipelineCacheLoadCompileSink* sink;
		~NullOwnerSinkGuard() { if (sink) { sink->destroy(); } }
	} nullOwnerGuard{nullOwnerSink};
	MVKVulkanAPIDeviceObject* fallbackOwner = ownerSnap ? ownerSnap : static_cast<MVKVulkanAPIDeviceObject*>(nullOwnerSink);
	MVKVulkanAPIDeviceObject* specOwner = compileOwner ? compileOwner : fallbackOwner;
	bool dirtyOwner = false;

	// If specialization happens on constants mapped to macro, find or compile a library variant
	// with proper macro definition instead of the "generic" library
	if (pSpecializationInfo && pSpecializationInfo->pMapEntries && pSpecializationInfo->pData && _maySpecializeWithMacro) {
		vector<pair<uint32_t, MVKShaderMacroValue>> spec_list;
		MVKSmallVector<uint32_t, 16> seenMacroIDs;
		for (uint32_t specIdx = 0; specIdx < pSpecializationInfo->mapEntryCount; specIdx++) {
			const VkSpecializationMapEntry* pMapEntry = &pSpecializationInfo->pMapEntries[specIdx];
			uint32_t const_id = pMapEntry->constantID;
			if (_shaderConversionResultInfo.specializationMacros.find(const_id) == _shaderConversionResultInfo.specializationMacros.end()) {
				continue;
			}
			bool alreadySeen = false;
			for (uint32_t seenID : seenMacroIDs) {
				if (seenID == const_id) { alreadySeen = true; break; }
			}
			if (alreadySeen) { continue; }
			seenMacroIDs.push_back(const_id);
			if (pMapEntry->size == 0 ||
				pMapEntry->offset > pSpecializationInfo->dataSize ||
				pMapEntry->size > (pSpecializationInfo->dataSize - pMapEntry->offset)) {
				continue;
			}
			MVKShaderMacroValue macro_value = {};
			size_t size = min(pMapEntry->size, sizeof(macro_value.value));
			memcpy(&macro_value.value, static_cast<const char*>(pSpecializationInfo->pData) + pMapEntry->offset, size);
			macro_value.size = size;
			spec_list.push_back(make_pair(const_id, macro_value));
		}

		if (!spec_list.empty()) {
			std::sort(spec_list.begin(), spec_list.end());
			bool foundVariant = false;
			{
				std::lock_guard<std::mutex> specLock(_specializationLock);
				auto entry = _specializationVariants.find(spec_list);
				if (entry != _specializationVariants.end()) {
					targetLib = entry->second;
					lib = targetLib->_mtlLibrary;
					foundVariant = true;
				}
			}
			if (!foundVariant) {
				if (pShaderFeedback) { mvkDisableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT); }
				if (failIfCompileRequired) {
					clearInvalidStageFeedback();
					return MVKMTLFunctionNull;
				}
				MVKShaderLibrary* new_mvklib = new MVKShaderLibrary(ownerSnap ? ownerSnap : specOwner, _shaderConversionResultInfo, _compressedMSL, &spec_list, specOwner, pOutDeferredDiag);
				if (!ownerSnap) { new_mvklib->setOwner(nullptr); }
				if (!new_mvklib->hasValidMTLLibrary()) {
					new_mvklib->destroy();
					clearInvalidStageFeedback();
					return MVKMTLFunctionNull;
				}
				MVKShaderLibrary* duplicateLib = nullptr;
				{
					std::lock_guard<std::mutex> specLock(_specializationLock);
					auto entry = _specializationVariants.find(spec_list);
					if (entry != _specializationVariants.end()) {
						targetLib = entry->second;
						lib = targetLib->_mtlLibrary;
						duplicateLib = new_mvklib;
					} else {
						_specializationVariants[spec_list] = new_mvklib;
						targetLib = new_mvklib;
						lib = targetLib->_mtlLibrary;
						dirtyOwner = true;
					}
				}
				if (duplicateLib) { duplicateLib->destroy(); }
			}
		}
	}

	if (pOutMTLLib) { *pOutMTLLib = lib; }

	const bool holdDevLock = mvkSpecCompTestHoldDevLock();
	const bool noHydrateLock = mvkSpecCompTestNoHydrateLock();
	const bool noFCCacheControl = mvkSpecCompTestNoFCCacheControl();
	const char* epCStr = (entryPointNameOverride && *entryPointNameOverride)
		? entryPointNameOverride
		: _shaderConversionResultInfo.entryPoint.mtlFunctionName.c_str();

	MVKMTLFunction outFn = MVKMTLFunctionNull;
	@autoreleasepool {
		NSString* mtlFuncName = @(epCStr);

		uint64_t startTime = pShaderFeedback ? mvkGetTimestamp() : getPerformanceTimestamp();
		id<MTLFunction> mtlFunc = nil;
		MVKSmallVector<MVKReflectedFunctionConstant, 16> reflectedFCs;
		@synchronized (getMTLDevice()) {
			mtlFunc = [[lib newFunctionWithName: mtlFuncName] autorelease];
			NSArray<MTLFunctionConstant*>* mtlFCs = mtlFunc ? mtlFunc.functionConstantsDictionary.allValues : nil;
			mvkSnapshotReflectedFunctionConstants(mtlFCs, reflectedFCs);
		}
		addPerformanceInterval(getPerformanceStats().shaderCompilation.functionRetrieval, startTime);
		if (pShaderFeedback) {
			pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
		}

		bool didSpecializeFunction = false;
		bool didHitFuncCache = false;
		bool didPreLabelFunc = false;
		MTLFunctionConstantValues* baseFCVals = nil;
		if (mtlFunc && !reflectedFCs.empty()) {
			MTLFunctionConstantValues* mtlFCVals = [[MTLFunctionConstantValues new] autorelease];
			std::string canonicalFCKey;
			mvkPopulateMTLFunctionConstantValues(
				reflectedFCs,
				pSpecializationInfo ? pSpecializationInfo->pMapEntries : nullptr,
				pSpecializationInfo ? pSpecializationInfo->mapEntryCount : 0,
				pSpecializationInfo ? pSpecializationInfo->pData : nullptr,
				pSpecializationInfo ? pSpecializationInfo->dataSize : 0,
				mtlFCVals,
				&canonicalFCKey,
				epCStr,
				UINT32_MAX,
				nullptr,
				MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC>(
					targetLib->_shaderConversionResultInfo.samplerRecordFCs.data(),
					targetLib->_shaderConversionResultInfo.samplerRecordFCs.size()));
			baseFCVals = mtlFCVals;

			bool wasFCSpecialized = true;
			id<MTLFunction> cachedFunc = nil;
			if (!noFCCacheControl) {
				std::lock_guard<std::mutex> specLock(targetLib->_specializationLock);
				wasFCSpecialized = (targetLib->_specializedFunctionKeys.find(canonicalFCKey) != targetLib->_specializedFunctionKeys.end());
				if (wasFCSpecialized && !noHydrateLock) {
					auto fnIt = targetLib->_cachedSpecializedFunctions.find(canonicalFCKey);
					if (fnIt != targetLib->_cachedSpecializedFunctions.end()) {
						cachedFunc = [fnIt->second retain];
					}
				}
			}
			if (!wasFCSpecialized) {
				if (pShaderFeedback) {
					mvkDisableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
				}
				if (failIfCompileRequired) {
					clearInvalidStageFeedback();
					if (dirtyOwner) { notifyOwnerDirty(); }
					return MVKMTLFunctionNull;
				}
			}

			if (cachedFunc) {
				mtlFunc = [cachedFunc autorelease];
				didHitFuncCache = true;
			} else {
				auto runSpecializer = [&](MVKDeferredCompileDiagnostics* diag) {
					MVKFunctionSpecializer* fs = new MVKFunctionSpecializer(specOwner);
					if (pShaderFeedback) {
						startTime = mvkGetTimestamp();
					}
					mtlFunc = [fs->newMTLFunction(lib, mtlFuncName, mtlFCVals, diag) autorelease];
					fs->destroy();
					if (pShaderFeedback) {
						pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
					}
				};
				bool didSpecialize = false;
				std::shared_ptr<MVKShaderLibraryHydrationGate> gate = targetLib->_hydrationGate;
				if (holdDevLock) {
					MVKDeferredCompileDiagnostics holdDiag;
					@synchronized (getMTLDevice()) {
						runSpecializer(&holdDiag);
					}
					didSpecialize = true;
					didSpecializeFunction = true;
					if (pOutDeferredDiag) {
						pOutDeferredDiag->appendFrom(holdDiag);
					} else {
						holdDiag.emit();
					}
				} else if (gate && !gate->hydrated.load(std::memory_order_acquire)) {
					if (!noHydrateLock) {
						MVKDeferredCompileDiagnostics hydrateDiag;
						{
							std::lock_guard<std::mutex> hydrateLock(gate->lock);
							if (!gate->hydrated.load(std::memory_order_relaxed)) {
								runSpecializer(&hydrateDiag);
								didSpecialize = true;
								didSpecializeFunction = true;
								if (mtlFunc) {
									gate->hydrated.store(true, std::memory_order_release);
								}
							}
						}
						if (pOutDeferredDiag) {
							pOutDeferredDiag->appendFrom(hydrateDiag);
						} else {
							hydrateDiag.emit();
						}
					} else {
						uint32_t cur = gate->unhydratedInFlight.fetch_add(1, std::memory_order_acq_rel) + 1;
						uint32_t prevMax = gate->maxConcurrentUnhydrated.load(std::memory_order_relaxed);
						while (cur > prevMax &&
							   !gate->maxConcurrentUnhydrated.compare_exchange_weak(prevMax, cur, std::memory_order_acq_rel, std::memory_order_relaxed)) {}
						runSpecializer(pOutDeferredDiag);
						didSpecialize = true;
						didSpecializeFunction = true;
						uint32_t peak = gate->maxConcurrentUnhydrated.load(std::memory_order_acquire);
						gate->unhydratedInFlight.fetch_sub(1, std::memory_order_acq_rel);
						if (mtlFunc) {
							gate->hydrated.store(true, std::memory_order_release);
						}
						if (peak > 1) {
							char msg[160];
							snprintf(msg, sizeof(msg),
									 "SPECCOMP-UNHYDRATED-STAMPEDE: %u threads concurrently specialized unhydrated MTLLibrary.", peak);
							specOwner->setConfigurationResult(VK_ERROR_INITIALIZATION_FAILED);
							if (pOutDeferredDiag) {
								pOutDeferredDiag->recordDiagnostic(specOwner, false, msg);
							} else {
								specOwner->reportError(VK_ERROR_INITIALIZATION_FAILED, "%s", msg);
							}
							clearInvalidStageFeedback();
							if (dirtyOwner) { notifyOwnerDirty(); }
							return MVKMTLFunctionNull;
						}
					}
				}
				if (!didSpecialize) {
					runSpecializer(pOutDeferredDiag);
					didSpecializeFunction = true;
				}
				if (mtlFunc && !noFCCacheControl) {
					// Pre-publish label strictly BEFORE inserting into _cachedSpecializedFunctions
					// so shared cached MTLFunction.label is immutable after publication.
					NSString* dbName = shaderModule ? shaderModule->copyDebugName() : nil;
					if (!dbName && ownerSnap) { dbName = ownerSnap->copyDebugName(); }
					if (ownerSnap) { ownerSnap->setMetalObjectLabel(mtlFunc, dbName); }
					else if (_device) { _device->setMetalObjectLabel(mtlFunc, dbName); }
					[dbName release];
					didPreLabelFunc = true;

					std::lock_guard<std::mutex> specLock(targetLib->_specializationLock);
					auto ins = targetLib->_specializedFunctionKeys.insert(canonicalFCKey);
					if (ins.second) {
						dirtyOwner = true;
					}
					if (!noHydrateLock &&
						targetLib->_cachedSpecializedFunctions.size() < kMaxCachedSpecializedFunctions &&
						targetLib->_cachedSpecializedFunctions.find(canonicalFCKey) == targetLib->_cachedSpecializedFunctions.end()) {
						targetLib->_cachedSpecializedFunctions.emplace(canonicalFCKey, [mtlFunc retain]);
					}
				}
			}
		}

		if (!mtlFunc) {
			clearInvalidStageFeedback();
			if (dirtyOwner) { notifyOwnerDirty(); }
			return MVKMTLFunctionNull;
		}
		if (pOutBaseFCValues && baseFCVals) {
			*pOutBaseFCValues = [baseFCVals copy];
		}
		if (pShaderFeedback) {
			mvkEnableFlags(pShaderFeedback->flags, VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
		}

		if (!didHitFuncCache && !didPreLabelFunc && (didSpecializeFunction || mtlFunc.label == nil)) {
			NSString* dbName = shaderModule ? shaderModule->copyDebugName() : nil;
			if (!dbName && ownerSnap) { dbName = ownerSnap->copyDebugName(); }
			if (ownerSnap) { ownerSnap->setMetalObjectLabel(mtlFunc, dbName); }
			else if (_device) { _device->setMetalObjectLabel(mtlFunc, dbName); }
			[dbName release];
		}

		SPIRVToMSLConversionResultInfo resultInfo = _shaderConversionResultInfo;
		if (entryPointNameOverride && *entryPointNameOverride) {
			resultInfo.entryPoint.mtlFunctionName = entryPointNameOverride;
		}
		if (_hasDirectWorkgroupSize.load(std::memory_order_acquire)) {
			resultInfo.entryPoint.workgroupSize.width.size = _directWorkgroupSizeX.load(std::memory_order_relaxed);
			resultInfo.entryPoint.workgroupSize.height.size = _directWorkgroupSizeY.load(std::memory_order_relaxed);
			resultInfo.entryPoint.workgroupSize.depth.size = _directWorkgroupSizeZ.load(std::memory_order_relaxed);
		}
		auto& wgSize = resultInfo.entryPoint.workgroupSize;
		outFn = MVKMTLFunction(mtlFunc, resultInfo, MTLSizeMake(getWorkgroupDimensionSize(wgSize.width, pSpecializationInfo),
																getWorkgroupDimensionSize(wgSize.height, pSpecializationInfo),
																getWorkgroupDimensionSize(wgSize.depth, pSpecializationInfo)));
	}

	if (dirtyOwner) {
		notifyOwnerDirty();
	}
	return outFn;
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
								   const SPIRVToMSLConversionResult& conversionResult,
								   bool shouldCompressMSL,
								   MVKVulkanAPIDeviceObject* compileErrorOwner,
								   MVKDeferredCompileDiagnostics* pDeferredDiag) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(shouldCompressMSL),
	_hydrationGate(std::make_shared<MVKShaderLibraryHydrationGate>()) {

	_shaderConversionResultInfo = conversionResult.resultInfo;
	if (shouldCompressMSL) { compressMSL(conversionResult.msl); }
	compileLibrary(conversionResult.msl, nullptr, compileErrorOwner, pDeferredDiag);
}

MVKShaderLibrary::MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
								   const SPIRVToMSLConversionResultInfo& resultInfo,
								   const MVKCompressor<std::string> compressedMSL,
								   const vector<pair<uint32_t, MVKShaderMacroValue> >* specializationMacroDef,
								   MVKVulkanAPIDeviceObject* compileErrorOwner,
								   MVKDeferredCompileDiagnostics* pDeferredDiag) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(specializationMacroDef == nullptr),
	_hydrationGate(std::make_shared<MVKShaderLibraryHydrationGate>()) {

	_shaderConversionResultInfo = resultInfo;
	_compressedMSL = compressedMSL;
	string msl;
	if (!decompressMSL(msl)) {
		_mtlLibrary = nil;
		return;
	}
	compileLibrary(msl, specializationMacroDef, compileErrorOwner, pDeferredDiag);
}

void MVKShaderLibrary::compileLibrary(const string& msl,
									  const vector<pair<uint32_t, MVKShaderMacroValue> >* specializationMacroDef,
									  MVKVulkanAPIDeviceObject* compileErrorOwner,
									  MVKDeferredCompileDiagnostics* pDeferredDiag) {
	MVKVulkanAPIDeviceObject* ownerSnap = _owner.load(std::memory_order_acquire);
	MVKPipelineCacheLoadCompileSink* nullOwnerSink = (!compileErrorOwner && !ownerSnap && _device)
		? new MVKPipelineCacheLoadCompileSink(_device)
		: nullptr;
	struct NullOwnerSinkGuard {
		MVKPipelineCacheLoadCompileSink* sink;
		~NullOwnerSinkGuard() { if (sink) { sink->destroy(); } }
	} nullOwnerGuard{nullOwnerSink};
	MVKVulkanAPIDeviceObject* effOwner = compileErrorOwner ? compileErrorOwner : (ownerSnap ? ownerSnap : static_cast<MVKVulkanAPIDeviceObject*>(nullOwnerSink));
	MVKShaderLibraryCompiler* slc = new MVKShaderLibraryCompiler(effOwner);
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

	if (!_hydrationGate) { _hydrationGate = std::make_shared<MVKShaderLibraryHydrationGate>(); }
	_mtlLibrary = slc->newMTLLibrary(nsSrc, _shaderConversionResultInfo, macro_def, pDeferredDiag);	// retained
	[nsSrc release];														// release temp string
	slc->destroy();
}

MVKShaderLibrary::MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
                                   const void* mslCompiledCodeData,
                                   size_t mslCompiledCodeLength) :
	MVKBaseDeviceObject(owner->getDevice()),
	_owner(owner),
	_maySpecializeWithMacro(false),
	_hydrationGate(std::make_shared<MVKShaderLibraryHydrationGate>()) {

    uint64_t startTime = getPerformanceTimestamp();
    @autoreleasepool {
        dispatch_data_t shdrData = dispatch_data_create(mslCompiledCodeData,
                                                        mslCompiledCodeLength,
                                                        NULL,
                                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* err = nil;
        auto mtlDev = getMTLDevice();
        @synchronized (mtlDev) {
            _mtlLibrary = [mtlDev newLibraryWithData: shdrData error: &err];    // retained
        }
        handleCompilationError(err, "Compiled shader module creation");
        [shdrData release];
    }
	addPerformanceInterval(getPerformanceStats().shaderCompilation.mslLoad, startTime);
}

MVKShaderLibrary::MVKShaderLibrary(const MVKShaderLibrary& other) :
	MVKBaseDeviceObject(other._device),
	_owner(nullptr),
	_mtlLibrary(nil),
	_maySpecializeWithMacro(false) {

	std::lock_guard<std::mutex> otherLock(other._specializationLock);
	_owner.store(other._owner.load(std::memory_order_acquire), std::memory_order_release);
	_maySpecializeWithMacro = other._maySpecializeWithMacro;
	@synchronized (getMTLDevice()) { _mtlLibrary = [other._mtlLibrary retain]; }
	_hydrationGate = other._hydrationGate ? other._hydrationGate : std::make_shared<MVKShaderLibraryHydrationGate>();
	if (other._hasDirectWorkgroupSize.load(std::memory_order_acquire)) {
		_directWorkgroupSizeX.store(other._directWorkgroupSizeX.load(std::memory_order_relaxed), std::memory_order_relaxed);
		_directWorkgroupSizeY.store(other._directWorkgroupSizeY.load(std::memory_order_relaxed), std::memory_order_relaxed);
		_directWorkgroupSizeZ.store(other._directWorkgroupSizeZ.load(std::memory_order_relaxed), std::memory_order_relaxed);
		_hasDirectWorkgroupSize.store(true, std::memory_order_release);
	}
	_shaderConversionResultInfo = other._shaderConversionResultInfo;
	_compressedMSL = other._compressedMSL;
	_specializedFunctionKeys = other._specializedFunctionKeys;

	for (const auto& item : other._specializationVariants) {
		if (item.second && item.second->hasValidMTLLibrary()) {
			_specializationVariants[item.first] = new MVKShaderLibrary(*item.second);
		}
	}
}

void MVKShaderLibrary::setOwner(MVKVulkanAPIDeviceObject* owner) {
	std::lock_guard<std::mutex> specLock(_specializationLock);
	_owner.store(owner, std::memory_order_release);
	for (auto& item : _specializationVariants) {
		if (item.second) { item.second->setOwner(owner); }
	}
}

void MVKShaderLibrary::notifyOwnerDirty() {
	MVKVulkanAPIDeviceObject* ownerSnap = _owner.load(std::memory_order_acquire);
	if (ownerSnap && ownerSnap->getVkObjectType() == VK_OBJECT_TYPE_PIPELINE_CACHE) {
		static_cast<MVKPipelineCache*>(ownerSnap)->markDirtySynchronized();
	}
}

std::vector<std::string> MVKShaderLibrary::getSpecializedFunctionKeysSnapshot() const {
	std::lock_guard<std::mutex> specLock(_specializationLock);
	return std::vector<std::string>(_specializedFunctionKeys.begin(), _specializedFunctionKeys.end());
}

void MVKShaderLibrary::restoreSpecializedFunctionKeys(const std::vector<std::string>& keys) {
	if (keys.empty()) { return; }
	std::lock_guard<std::mutex> specLock(_specializationLock);
	_specializedFunctionKeys.insert(keys.begin(), keys.end());
}

void MVKShaderLibrary::mergeSpecializationsFrom(const MVKShaderLibrary& other) {
	if (&other == this) { return; }
	using MacroKey = std::vector<std::pair<uint32_t, MVKShaderMacroValue>>;
	std::set<MacroKey> existingMacros;
	{
		std::lock_guard<std::mutex> selfLock(_specializationLock);
		for (const auto& kv : _specializationVariants) {
			existingMacros.insert(kv.first);
		}
	}
	std::vector<std::string> otherFCKeys;
	std::vector<std::pair<MacroKey, MVKShaderLibrary*>> newClones;
	std::vector<std::pair<MacroKey, std::vector<std::string>>> overlapMacroFCKeys;
	{
		std::lock_guard<std::mutex> otherLock(other._specializationLock);
		otherFCKeys.assign(other._specializedFunctionKeys.begin(), other._specializedFunctionKeys.end());
		for (const auto& kv : other._specializationVariants) {
			if (!kv.second || !kv.second->hasValidMTLLibrary()) { continue; }
			if (existingMacros.find(kv.first) == existingMacros.end()) {
				newClones.emplace_back(kv.first, new MVKShaderLibrary(*kv.second));
			} else {
				std::vector<std::string> subKeys = kv.second->getSpecializedFunctionKeysSnapshot();
				if (!subKeys.empty()) {
					overlapMacroFCKeys.emplace_back(kv.first, std::move(subKeys));
				}
			}
		}
	}
	MVKVulkanAPIDeviceObject* selfOwner = _owner.load(std::memory_order_acquire);
	for (auto& cp : newClones) {
		cp.second->setOwner(selfOwner);
	}
	std::vector<MVKShaderLibrary*> raceLosers;
	{
		std::lock_guard<std::mutex> selfLock(_specializationLock);
		_specializedFunctionKeys.insert(otherFCKeys.begin(), otherFCKeys.end());
		for (auto& cp : newClones) {
			auto it = _specializationVariants.find(cp.first);
			if (it == _specializationVariants.end()) {
				_specializationVariants.emplace(std::move(cp.first), cp.second);
			} else {
				if (it->second) {
					std::vector<std::string> subKeys = cp.second->getSpecializedFunctionKeysSnapshot();
					it->second->restoreSpecializedFunctionKeys(subKeys);
				}
				raceLosers.push_back(cp.second);
			}
		}
		for (const auto& ov : overlapMacroFCKeys) {
			auto it = _specializationVariants.find(ov.first);
			if (it != _specializationVariants.end() && it->second) {
				it->second->restoreSpecializedFunctionKeys(ov.second);
			}
		}
	}
	for (MVKShaderLibrary* loser : raceLosers) {
		loser->destroy();
	}
}

// If err object is nil, the compilation succeeded without any warnings.
// If err object exists, and the MTLLibrary was created, the compilation succeeded, but with warnings.
// If err object exists, and the MTLLibrary was not created, the compilation failed.
void MVKShaderLibrary::handleCompilationError(NSError* err, const char* opDesc) {
    if ( !err ) return;

    if (_mtlLibrary) {
        MVKLogInfo("%s succeeded with warnings (Error code %li):\n%s", opDesc, (long)err.code, err.localizedDescription.UTF8String);
    } else {
		VkResult errRslt = reportError(VK_ERROR_INITIALIZATION_FAILED,
									   "%s failed (Error code %li):\n%s",
									   opDesc, (long)err.code,
									   err.localizedDescription.UTF8String);
		if (MVKVulkanAPIDeviceObject* ownerSnap = _owner.load(std::memory_order_acquire)) {
			ownerSnap->setConfigurationResult(errRslt);
		}
    }
}

MVKShaderLibrary::~MVKShaderLibrary() {
	if (_mtlLibrary) {
		@synchronized (getMTLDevice()) {
			[_mtlLibrary release];
		}
	}

	MVKSmallVector<id<MTLFunction>, 8> cachedFuncs;
	std::map<std::vector<std::pair<uint32_t, MVKShaderMacroValue>>, MVKShaderLibrary*> variants;
	{
		std::lock_guard<std::mutex> specLock(_specializationLock);
		variants.swap(_specializationVariants);
		cachedFuncs.reserve(_cachedSpecializedFunctions.size());
		for (auto& kv : _cachedSpecializedFunctions) {
			if (kv.second) { cachedFuncs.push_back(kv.second); }
		}
		_cachedSpecializedFunctions.clear();
	}
	if (!cachedFuncs.empty()) {
		@synchronized (getMTLDevice()) {
			for (id<MTLFunction> fn : cachedFuncs) {
				[fn release];
			}
		}
	}
	for (auto& item: variants) {
		delete item.second;
	}
}


#pragma mark -
#pragma mark MVKShaderLibraryCache

MVKShaderLibrary* MVKShaderLibraryCache::getShaderLibrary(SPIRVToMSLConversionConfiguration* pShaderConfig,
														  MVKShaderModule* shaderModule, MVKPipeline* pipeline,
														  bool* pWasAdded, VkPipelineCreationFeedback* pShaderFeedback,
														  uint64_t startTime,
														  MVKVulkanAPIDeviceObject* compileErrorOwner,
														  MVKDeferredCompileDiagnostics* pDeferredDiag) {
	bool wasAdded = false;
	MVKShaderLibrary* shLib = findShaderLibrary(pShaderConfig, pShaderFeedback, startTime);
	if ( !shLib && !(pipeline && pipeline->shouldFailOnPipelineCompileRequired()) ) {
		MVKAssert(_owner != shaderModule || pipeline != nullptr,
				  "MVKShaderModule::_shaderLibraryCache requires non-null pipeline to avoid re-entering _accessLock.");
		SPIRVToMSLConversionResult conversionResult;
		if (shaderModule->convert(pShaderConfig, conversionResult, pipeline == nullptr)) {
			shLib = addShaderLibrary(pShaderConfig, conversionResult,
									 compileErrorOwner ? compileErrorOwner : static_cast<MVKVulkanAPIDeviceObject*>(pipeline),
									 pDeferredDiag);
			if (pShaderFeedback) {
				pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime);
			}
			wasAdded = (shLib != nullptr);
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
														  const SPIRVToMSLConversionResult& conversionResult,
														  MVKVulkanAPIDeviceObject* compileErrorOwner,
														  MVKDeferredCompileDiagnostics* pDeferredDiag) {
	MVKShaderLibrary* shLib = new MVKShaderLibrary(_owner, conversionResult, true, compileErrorOwner, pDeferredDiag);
	if (!shLib->hasValidMTLLibrary()) {
		shLib->destroy();
		return nullptr;
	}
	_shaderLibraries.emplace_back(*pShaderConfig, shLib);
	return shLib;
}

// Adds and returns a new shader library configured from contents read from a pipeline cache.
MVKShaderLibrary* MVKShaderLibraryCache::addShaderLibrary(const SPIRVToMSLConversionConfiguration* pShaderConfig,
														  const SPIRVToMSLConversionResultInfo& resultInfo,
														  const MVKCompressor<std::string> compressedMSL,
														  MVKVulkanAPIDeviceObject* compileErrorOwner,
														  MVKDeferredCompileDiagnostics* pDeferredDiag) {
	MVKShaderLibrary* shLib = new MVKShaderLibrary(_owner, resultInfo, compressedMSL, nullptr, compileErrorOwner, pDeferredDiag);
	if (!shLib->hasValidMTLLibrary()) {
		shLib->destroy();
		return nullptr;
	}
	_shaderLibraries.emplace_back(*pShaderConfig, shLib);
	return shLib;
}

// Adds and takes ownership of a shader library that was constructed outside this cache,
// so its Metal compile could run outside the cache lock.
MVKShaderLibrary* MVKShaderLibraryCache::addShaderLibrary(const SPIRVToMSLConversionConfiguration* pShaderConfig,
														  MVKShaderLibrary* shLib) {
	if (!shLib || !shLib->hasValidMTLLibrary()) { return nullptr; }
	_shaderLibraries.emplace_back(*pShaderConfig, shLib);
	return shLib;
}

// Merge another shader library cache with this one. Handle null input.
void MVKShaderLibraryCache::merge(MVKShaderLibraryCache* other) {
	if ( !other ) { return; }
	for (const auto& otherPair : other->_shaderLibraries) {
		if (!otherPair.second || !otherPair.second->hasValidMTLLibrary()) { continue; }
		SPIRVToMSLConversionConfiguration lookupCfg = otherPair.first;
		if (MVKShaderLibrary* existing = findShaderLibrary(&lookupCfg)) {
			existing->mergeSpecializationsFrom(*otherPair.second);
		} else {
			MVKShaderLibrary* cloned = new MVKShaderLibrary(*otherPair.second);
			cloned->setOwner(_owner);
			_shaderLibraries.emplace_back(otherPair.first, cloned);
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
		auto spvSnap = getSPIRVSnapshotLocked();
		if ( !spvSnap->empty() ) {
			std::string errorLog;
			if ( !mvk::getIOArraySizeSpecConstantIDs(*spvSnap, execModel, entryName, specIDs, errorLog) ) {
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
		auto spvSnap = getSPIRVSnapshotLocked();
		const std::vector<uint32_t>& words = *spvSnap;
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

static MVKSamplerLoweringUsage mvkComputeSPIRVSamplerLoweringUsage(const std::vector<uint32_t>& words,
																  spv::ExecutionModel execModel,
																  const std::string& entryPointName,
																  bool texture1DAs2D,
																  bool emulateCubeArray) {
	MVKSamplerLoweringUsage out;
	if (words.size() < 5 || words[0] != spv::MagicNumber) { return out; }
	uint32_t bound = words[3];
	if (bound == 0 || bound > (1u << 22)) { return out; }

	struct SPVImageType {
		uint32_t dim = 0;
		uint32_t arrayed = 0;
		uint32_t ms = 0;
		bool valid = false;
	};
	struct SPVCallSite {
		int32_t callerIdx = -1;
		uint32_t callResId = 0;
		uint32_t calleeId = 0;
		std::vector<uint32_t> args;
	};
	struct SPVSampleSite {
		spv::Op op = spv::OpNop;
		uint32_t sampledImgId = 0;
		uint32_t flags = 0;
	};
	struct SPVFuncInfo {
		std::vector<uint32_t> params;
		std::vector<uint32_t> returnIds;
		std::vector<size_t> callIndices;
		std::vector<SPVSampleSite> sampleSites;
		bool hasFunctionPointerCall = false;
	};

	std::vector<SPVImageType> imageTypes(bound);
	std::vector<uint8_t> isSamplerType(bound, 0);
	std::vector<uint8_t> isPointerType(bound, 0);
	std::vector<uint8_t> isArrayType(bound, 0);
	std::vector<uint8_t> isUniformConstantVar(bound, 0);
	std::vector<uint32_t> sampledImageUnderlying(bound, 0);
	std::vector<uint32_t> elemType(bound, 0);
	std::vector<uint32_t> resultTypeOf(bound, 0);
	std::vector<uint32_t> descSetOf(bound, 0);
	std::vector<uint32_t> bindingOf(bound, 0);
	std::vector<uint8_t> hasDescSet(bound, 0);
	std::vector<uint8_t> hasBinding(bound, 0);
	std::vector<uint32_t> uniformConstantVars;
	std::vector<int32_t> funcIndexOf(bound, -1);
	std::vector<int32_t> paramOwnerFunc(bound, -1);
	std::vector<uint32_t> paramIndexOf(bound, 0);
	std::vector<int32_t> callSiteOfRes(bound, -1);
	std::vector<SPVFuncInfo> funcs;
	std::vector<SPVCallSite> allCallSites;
	std::vector<std::pair<uint32_t, uint32_t>> rawEdges;
	struct MVKGroupDecoratePair { uint32_t groupID; uint32_t targetID; };
	MVKSmallVector<MVKGroupDecoratePair, 16> groupDecoratePairs;

	auto isArrayLikeType = [&](uint32_t typeId) -> bool {
		uint32_t depth = 0;
		for (; depth < 16 && typeId < bound && isPointerType[typeId] != 0; depth++) {
			typeId = elemType[typeId];
		}
		if (depth >= 16 || typeId >= bound) { return true; }
		return isArrayType[typeId] != 0;
	};

	uint32_t entryFuncId = 0;
	int32_t curFuncIdx = -1;

	const size_t wordEnd = words.size();
	for (size_t idx = 5; idx < wordEnd; ) {
		uint32_t word0 = words[idx];
		uint32_t wc = word0 >> 16;
		spv::Op op = static_cast<spv::Op>(word0 & 0xFFFFu);
		if (wc == 0 || wc > wordEnd - idx) { return out; }
		const uint32_t* w = &words[idx];
		idx += wc;

		switch (op) {
			case spv::OpEntryPoint:
				if (wc >= 4 && w[1] == static_cast<uint32_t>(execModel) && w[2] < bound) {
					const char* namePtr = reinterpret_cast<const char*>(&w[3]);
					size_t maxBytes = static_cast<size_t>(wc - 3) * sizeof(uint32_t);
					if (entryPointName.size() < maxBytes &&
					    std::memcmp(namePtr, entryPointName.data(), entryPointName.size()) == 0 &&
					    namePtr[entryPointName.size()] == '\0') {
						entryFuncId = w[2];
					}
				}
				break;
			case spv::OpDecorate:
				if (wc >= 4 && w[1] < bound) {
					if (w[2] == spv::DecorationDescriptorSet) {
						descSetOf[w[1]] = w[3];
						hasDescSet[w[1]] = 1;
					} else if (w[2] == spv::DecorationBinding) {
						bindingOf[w[1]] = w[3];
						hasBinding[w[1]] = 1;
					}
				}
				break;
			case spv::OpGroupDecorate:
				if (wc >= 2 && w[1] < bound) {
					for (uint32_t tIdx = 2; tIdx < wc; tIdx++) {
						if (w[tIdx] < bound) {
							groupDecoratePairs.push_back({ w[1], w[tIdx] });
						}
					}
				}
				break;
			case spv::OpTypeImage:
				if (wc >= 9 && w[1] < bound) {
					imageTypes[w[1]] = { w[3], w[5], w[6], true };
				}
				break;
			case spv::OpTypeSampler:
				if (wc >= 2 && w[1] < bound) { isSamplerType[w[1]] = 1; }
				break;
			case spv::OpTypeSampledImage:
				if (wc >= 3 && w[1] < bound) { sampledImageUnderlying[w[1]] = w[2]; }
				break;
			case spv::OpTypeArray:
				if (wc >= 4 && w[1] < bound) {
					elemType[w[1]] = w[2];
					isArrayType[w[1]] = 1;
				}
				break;
			case spv::OpTypeRuntimeArray:
				if (wc >= 3 && w[1] < bound) {
					elemType[w[1]] = w[2];
					isArrayType[w[1]] = 1;
				}
				break;
			case spv::OpTypePointer:
				if (wc >= 4 && w[1] < bound) {
					elemType[w[1]] = w[3];
					isPointerType[w[1]] = 1;
				}
				break;
			case spv::OpTypeStruct:
				if (wc >= 2 && w[1] < bound) {
					for (uint32_t m = 2; m < wc; m++) {
						if (w[m] < bound && isArrayLikeType(w[m])) {
							isArrayType[w[1]] = 1;
							break;
						}
					}
				}
				break;
			case spv::OpVariable:
				if (wc >= 4 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx < 0 && w[3] == spv::StorageClassUniformConstant) {
						isUniformConstantVar[w[2]] = 1;
						uniformConstantVars.push_back(w[2]);
					}
				}
				break;
			case spv::OpFunction:
				if (wc >= 5 && w[2] < bound) {
					curFuncIdx = static_cast<int32_t>(funcs.size());
					funcIndexOf[w[2]] = curFuncIdx;
					funcs.emplace_back();
				}
				break;
			case spv::OpFunctionParameter:
				if (curFuncIdx >= 0 && wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					paramOwnerFunc[w[2]] = curFuncIdx;
					paramIndexOf[w[2]] = static_cast<uint32_t>(funcs[curFuncIdx].params.size());
					funcs[curFuncIdx].params.push_back(w[2]);
				}
				break;
			case spv::OpFunctionEnd:
				curFuncIdx = -1;
				break;
			case spv::OpLoad:
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain:
			case spv::OpPtrAccessChain:
			case spv::OpInBoundsPtrAccessChain:
			case spv::OpCopyObject:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 4 && w[3] < bound) {
						rawEdges.emplace_back(w[2], w[3]);
					}
				}
				break;
			case spv::OpSelect:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 6) {
						if (w[4] < bound) { rawEdges.emplace_back(w[2], w[4]); }
						if (w[5] < bound) { rawEdges.emplace_back(w[2], w[5]); }
					}
				}
				break;
			case spv::OpPhi:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0) {
						for (uint32_t p = 3; p + 1 < wc; p += 2) {
							if (w[p] < bound) { rawEdges.emplace_back(w[2], w[p]); }
						}
					}
				}
				break;
			case spv::OpSampledImage:
				// Track ONLY the sampler operand (w[4]), never the texture operand (w[3]),
				// matching SPIRV-Cross get_sampler_record_source().
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 5 && w[4] < bound) {
						rawEdges.emplace_back(w[2], w[4]);
					}
				}
				break;
			case spv::OpCompositeExtract:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 4 && w[3] < bound) {
						rawEdges.emplace_back(w[2], w[3]);
					}
				}
				break;
			case spv::OpCompositeConstruct:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0) {
						for (uint32_t cIdx = 3; cIdx < wc; cIdx++) {
							if (w[cIdx] < bound) { rawEdges.emplace_back(w[2], w[cIdx]); }
						}
					}
				}
				break;
			case spv::OpStore:
				if (curFuncIdx >= 0 && wc >= 3 && w[1] < bound && w[2] < bound) {
					rawEdges.emplace_back(w[1], w[2]);
				}
				break;
			case spv::OpFunctionCall:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 4 && w[3] < bound) {
						SPVCallSite cs;
						cs.callerIdx = curFuncIdx;
						cs.callResId = w[2];
						cs.calleeId = w[3];
						cs.args.assign(w + 4, w + wc);
						size_t csIdx = allCallSites.size();
						allCallSites.push_back(std::move(cs));
						funcs[curFuncIdx].callIndices.push_back(csIdx);
						callSiteOfRes[w[2]] = static_cast<int32_t>(csIdx);
					}
				}
				break;
			case spv::OpFunctionPointerCallINTEL:
				if (curFuncIdx >= 0) {
					funcs[curFuncIdx].hasFunctionPointerCall = true;
				}
				break;
			case spv::OpReturnValue:
				if (curFuncIdx >= 0 && wc >= 2 && w[1] < bound) {
					funcs[curFuncIdx].returnIds.push_back(w[1]);
				}
				break;
			case spv::OpImageQueryLod:
			case spv::OpImageSampleImplicitLod:
			case spv::OpImageSampleExplicitLod:
			case spv::OpImageSampleProjImplicitLod:
			case spv::OpImageSampleProjExplicitLod:
				if (wc >= 3 && w[2] < bound) {
					resultTypeOf[w[2]] = w[1];
					if (curFuncIdx >= 0 && wc >= 5 && w[3] < bound) {
						uint32_t flags = (op != spv::OpImageQueryLod && wc > 5) ? w[5] : 0u;
						funcs[curFuncIdx].sampleSites.push_back({ op, w[3], flags });
					}
				}
				break;
			default:
				break;
		}
	}

	if (entryFuncId == 0 || funcIndexOf[entryFuncId] < 0) { return out; }
	const int32_t entryIdx = funcIndexOf[entryFuncId];

	std::vector<uint8_t> funcReachable(funcs.size(), 0);
	std::vector<int32_t> funcQueue;
	std::vector<std::vector<size_t>> callSitesByCallee(funcs.size());
	funcQueue.push_back(entryIdx);
	funcReachable[entryIdx] = 1;
	for (size_t qi = 0; qi < funcQueue.size(); qi++) {
		const SPVFuncInfo& caller = funcs[funcQueue[qi]];
		if (caller.hasFunctionPointerCall) { return out; }
		for (size_t csIdx : caller.callIndices) {
			const SPVCallSite& cs = allCallSites[csIdx];
			int32_t calleeIdx = (cs.calleeId < bound) ? funcIndexOf[cs.calleeId] : -1;
			if (calleeIdx < 0) { return out; }
			callSitesByCallee[calleeIdx].push_back(csIdx);
			if (!funcReachable[calleeIdx]) {
				funcReachable[calleeIdx] = 1;
				funcQueue.push_back(calleeIdx);
			}
		}
	}

	std::vector<uint32_t> edgeOffset(bound + 1, 0);
	std::vector<uint32_t> flatSrcs;
	if (!rawEdges.empty()) {
		std::vector<uint32_t> edgeCount(bound, 0);
		for (const auto& e : rawEdges) { edgeCount[e.first]++; }
		for (uint32_t i = 0; i < bound; i++) { edgeOffset[i + 1] = edgeOffset[i] + edgeCount[i]; }
		std::vector<uint32_t> cursor = edgeOffset;
		flatSrcs.resize(rawEdges.size());
		for (const auto& e : rawEdges) { flatSrcs[cursor[e.first]++] = e.second; }
	}

	// Phase 2: monotone per-function return summaries (call-site-sensitive for scalar params,
	// conservative for array params, matching SPIRV-Cross array bounds deduction).
	auto insertUnique = [](std::vector<uint32_t>& vec, uint32_t val) -> bool {
		for (uint32_t existing : vec) {
			if (existing == val) { return false; }
		}
		vec.push_back(val);
		return true;
	};
	std::vector<std::vector<uint32_t>> retScalarParams(funcs.size());
	std::vector<std::vector<uint32_t>> retArrayParams(funcs.size());
	std::vector<std::vector<uint32_t>> retGlobalVars(funcs.size());
	std::vector<uint8_t> isReturnedCallResult(allCallSites.size(), 0);
	std::vector<uint32_t> seenEpoch(bound, 0);
	uint32_t curEpoch = 0;
	std::vector<uint32_t> sq;

	bool summaryChanged = true;
	while (summaryChanged) {
		summaryChanged = false;
		for (int32_t fIdx : funcQueue) {
			const auto& fn = funcs[fIdx];
			if (fn.returnIds.empty()) { continue; }
			curEpoch++;
			sq.clear();
			for (uint32_t rv : fn.returnIds) {
				if (rv < bound && seenEpoch[rv] != curEpoch) {
					seenEpoch[rv] = curEpoch;
					sq.push_back(rv);
				}
			}
			for (size_t si = 0; si < sq.size(); si++) {
				uint32_t u = sq[si];
				if (paramOwnerFunc[u] == fIdx) {
					uint32_t pIdx = paramIndexOf[u];
					auto& targetVec = isArrayLikeType(resultTypeOf[u]) ? retArrayParams[fIdx] : retScalarParams[fIdx];
					if (insertUnique(targetVec, pIdx)) { summaryChanged = true; }
				} else if (isUniformConstantVar[u]) {
					if (insertUnique(retGlobalVars[fIdx], u)) { summaryChanged = true; }
				}
				for (uint32_t ei = edgeOffset[u], end = edgeOffset[u + 1]; ei < end; ei++) {
					uint32_t v = flatSrcs[ei];
					if (v < bound && seenEpoch[v] != curEpoch) {
						seenEpoch[v] = curEpoch;
						sq.push_back(v);
					}
				}
				int32_t csIdx = callSiteOfRes[u];
				if (csIdx >= 0) {
					if (!isReturnedCallResult[csIdx]) {
						isReturnedCallResult[csIdx] = 1;
						summaryChanged = true;
					}
					const SPVCallSite& cs = allCallSites[csIdx];
					int32_t gIdx = (cs.calleeId < bound) ? funcIndexOf[cs.calleeId] : -1;
					if (gIdx >= 0) {
						for (uint32_t gv : retGlobalVars[gIdx]) {
							if (insertUnique(retGlobalVars[fIdx], gv)) { summaryChanged = true; }
						}
						for (uint32_t k : retScalarParams[gIdx]) {
							if (k < cs.args.size()) {
								uint32_t argId = cs.args[k];
								if (argId < bound && seenEpoch[argId] != curEpoch) {
									seenEpoch[argId] = curEpoch;
									sq.push_back(argId);
								}
							}
						}
						for (uint32_t k : retArrayParams[gIdx]) {
							if (k < cs.args.size()) {
								uint32_t argId = cs.args[k];
								if (argId < bound && seenEpoch[argId] != curEpoch) {
									seenEpoch[argId] = curEpoch;
									sq.push_back(argId);
								}
							}
						}
					}
				}
			}
		}
	}

	const bool isRTStage = (execModel == spv::ExecutionModelRayGenerationKHR ||
							execModel == spv::ExecutionModelIntersectionKHR ||
							execModel == spv::ExecutionModelAnyHitKHR ||
							execModel == spv::ExecutionModelClosestHitKHR ||
							execModel == spv::ExecutionModelMissKHR ||
							execModel == spv::ExecutionModelCallableKHR);

	std::vector<uint8_t> visitedMask(bound, 0);
	std::vector<uint8_t> unconditionalMask(bound, 0);
	std::vector<uint8_t> returnDemandMask(funcs.size(), 0);
	std::vector<uint32_t> worklist;
	std::vector<std::pair<int32_t, uint8_t>> retQueue;

	auto pushUnconditional = [&](uint32_t id, uint8_t mask) {
		if (id >= bound || mask == 0) { return; }
		visitedMask[id] |= mask;
		if ((unconditionalMask[id] & mask) != mask) {
			unconditionalMask[id] |= mask;
			worklist.push_back(id);
		}
	};

	auto activateReturnCallee = [&](int32_t startFuncIdx, uint8_t initMask) {
		retQueue.clear();
		retQueue.emplace_back(startFuncIdx, initMask);
		for (size_t ri = 0; ri < retQueue.size(); ri++) {
			int32_t fIdx = retQueue[ri].first;
			uint8_t mask = retQueue[ri].second;
			if (fIdx < 0 || static_cast<size_t>(fIdx) >= funcs.size() || fIdx == entryIdx) { continue; }
			uint8_t newM = mask & ~returnDemandMask[fIdx];
			if (newM == 0) { continue; }
			returnDemandMask[fIdx] |= newM;

			for (uint32_t gv : retGlobalVars[fIdx]) {
				pushUnconditional(gv, newM);
			}
			for (uint32_t k : retArrayParams[fIdx]) {
				if (k < funcs[fIdx].params.size()) {
					pushUnconditional(funcs[fIdx].params[k], newM);
				}
			}
			for (size_t csIdx : funcs[fIdx].callIndices) {
				if (isReturnedCallResult[csIdx]) {
					const SPVCallSite& subCs = allCallSites[csIdx];
					int32_t subCalleeIdx = (subCs.calleeId < bound) ? funcIndexOf[subCs.calleeId] : -1;
					if (subCalleeIdx >= 0) {
						retQueue.emplace_back(subCalleeIdx, newM);
					}
				}
			}
		}
	};

	for (int32_t fIdx : funcQueue) {
		for (const SPVSampleSite& site : funcs[fIdx].sampleSites) {
			uint32_t sampImgType = (site.sampledImgId < bound) ? resultTypeOf[site.sampledImgId] : 0u;
			uint32_t imgTypeId = (sampImgType < bound && sampledImageUnderlying[sampImgType] != 0)
								 ? sampledImageUnderlying[sampImgType] : sampImgType;
			if (imgTypeId >= bound || !imageTypes[imgTypeId].valid) { return out; }
			const SPVImageType& it = imageTypes[imgTypeId];
			if (it.ms != 0 || it.dim == spv::DimBuffer || it.dim == spv::DimSubpassData) { continue; }

			uint8_t mask = 0;
			if (site.op == spv::OpImageQueryLod) {
				if (it.dim != spv::Dim1D || texture1DAs2D) { mask |= kMVKSamplerLowerLodBias; }
			} else {
				const bool isImplicit = (site.op == spv::OpImageSampleImplicitLod ||
										 site.op == spv::OpImageSampleProjImplicitLod);
				const bool hasBiasOrLodOrGrad = (site.flags & (spv::ImageOperandsBiasMask |
																spv::ImageOperandsLodMask |
																spv::ImageOperandsGradMask)) != 0;
				if ((it.dim != spv::Dim1D || texture1DAs2D) &&
				    (hasBiasOrLodOrGrad || !isImplicit || execModel == spv::ExecutionModelFragment)) {
					mask |= kMVKSamplerLowerLodBias;
				}
				const bool isProj = (site.op == spv::OpImageSampleProjImplicitLod ||
									 site.op == spv::OpImageSampleProjExplicitLod);
				const bool dimLowered = (it.dim == spv::Dim2D || it.dim == spv::Dim3D ||
										 (it.dim == spv::DimCube && !isProj && !(it.arrayed != 0 && emulateCubeArray)) ||
										 (it.dim == spv::Dim1D && texture1DAs2D));
				const bool implicitInRT = isRTStage &&
										  (site.flags & (spv::ImageOperandsGradMask | spv::ImageOperandsLodMask)) == 0;
				if (dimLowered && !implicitInRT) { mask |= kMVKSamplerLowerReduction; }
			}

			if (mask != 0) {
				pushUnconditional(site.sampledImgId, mask);
			}
		}
	}

	for (size_t wi = 0; wi < worklist.size(); wi++) {
		uint32_t u = worklist[wi];
		uint8_t m = unconditionalMask[u];

		int32_t pOwner = paramOwnerFunc[u];
		if (pOwner >= 0) {
			uint32_t k = paramIndexOf[u];
			for (size_t csIdx : callSitesByCallee[pOwner]) {
				const SPVCallSite& cs = allCallSites[csIdx];
				if (k < cs.args.size()) {
					pushUnconditional(cs.args[k], m);
				}
			}
		}

		int32_t csIdx = callSiteOfRes[u];
		if (csIdx >= 0) {
			const SPVCallSite& cs = allCallSites[csIdx];
			int32_t gIdx = (cs.calleeId < bound) ? funcIndexOf[cs.calleeId] : -1;
			if (gIdx >= 0) {
				activateReturnCallee(gIdx, m);
				for (uint32_t k : retScalarParams[gIdx]) {
					if (k < cs.args.size()) {
						pushUnconditional(cs.args[k], m);
					}
				}
			}
		}

		for (uint32_t ei = edgeOffset[u], end = edgeOffset[u + 1]; ei < end; ei++) {
			pushUnconditional(flatSrcs[ei], m);
		}
	}

	// Resolve OpGroupDecorate copies in order-independent pass before collecting bindings.
	for (const auto& gd : groupDecoratePairs) {
		if (hasDescSet[gd.groupID] && !hasDescSet[gd.targetID]) {
			descSetOf[gd.targetID] = descSetOf[gd.groupID];
			hasDescSet[gd.targetID] = 1;
		}
		if (hasBinding[gd.groupID] && !hasBinding[gd.targetID]) {
			bindingOf[gd.targetID] = bindingOf[gd.groupID];
			hasBinding[gd.targetID] = 1;
		}
	}

	for (uint32_t varId : uniformConstantVars) {
		uint8_t mask = visitedMask[varId];
		if (mask == 0) { continue; }
		// Fail closed (`out.valid = false`) whenever a used sampler/image lacks (set, binding)
		// or its type cannot be resolved cleanly — never skip silently with `out.valid = true`.
		if (!hasDescSet[varId] || !hasBinding[varId]) { return out; }
		uint32_t tId = resultTypeOf[varId];
		for (uint32_t depth = 0; depth < 16 && tId < bound && elemType[tId] != 0; depth++) {
			tId = elemType[tId];
		}
		if (tId >= bound || elemType[tId] != 0) { return out; }
		if (isSamplerType[tId] == 0 && sampledImageUnderlying[tId] == 0) { return out; }
		uint32_t setIdx = descSetOf[varId];
		uint32_t bindIdx = bindingOf[varId];
		bool merged = false;
		for (auto& existing : out.bindings) {
			if (existing.descriptorSet == setIdx && existing.binding == bindIdx) {
				existing.loweringMask |= mask;
				merged = true;
				break;
			}
		}
		if (!merged) {
			out.bindings.push_back({ setIdx, bindIdx, mask });
		}
	}

	out.valid = true;
	return out;
}

MVKSamplerLoweringUsage MVKShaderModule::getSamplerLoweringUsage(spv::ExecutionModel execModel,
																 const std::string& entryPointName,
																 bool texture1DAs2D,
																 bool emulateCubeArray) {
	lock_guard<mutex> lock(_accessLock);
	for (const auto& entry : _samplerLoweringUsageCache) {
		if (entry.execModel == execModel &&
		    entry.texture1DAs2D == texture1DAs2D &&
		    entry.emulateCubeArray == emulateCubeArray &&
		    entry.entryPointName == entryPointName) {
			return entry.usage;
		}
	}

	MVKSamplerLoweringUsage usage;
	if (!_directMSLLibrary) {
		auto spvSnap = getSPIRVSnapshotLocked();
		if (!spvSnap->empty()) {
			usage = mvkComputeSPIRVSamplerLoweringUsage(*spvSnap, execModel, entryPointName, texture1DAs2D, emulateCubeArray);
		}
	}

	_samplerLoweringUsageCache.push_back({ execModel, entryPointName, texture1DAs2D, emulateCubeArray, usage });
	return usage;
}

static bool prepareCachedShaderDumpPath(const SPIRVToMSLConversionConfiguration* pShaderConfig,
										size_t codeHash,
										const char*& outDumpDir,
										std::string& outPath) {
#if MVK_ENABLE_TEST_KNOBS
	static const bool noCachedDump = [] { return mvkTestKnobOn(getenv("MVK_SHADERDUMP_TEST_NO_CACHED_DUMP")); }();
	if (noCachedDump) { return false; }
#endif
	const char* dumpDir = mvkShaderDumpDir();
	if (!dumpDir || !*dumpDir) { return false; }

	char stem[512], path[PATH_MAX];
	mvkShaderFileStem(stem, sizeof(stem), pShaderConfig, codeHash);
	snprintf(path, sizeof(path), "%s/%s.metal", dumpDir, stem);
	if (access(path, F_OK) == 0) { return false; }

	outDumpDir = dumpDir;
	outPath = path;
	return true;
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

static void writeCachedShaderDump(const char* dumpDir,
								  const char* path,
								  const std::string& msl) {
	if (!dumpDir || !path || msl.empty()) { return; }
	mkdir(dumpDir, 0755);
	static const char kHeader[] =
		"// MVK_CONFIG_SHADER_DUMP_DIR: written from the PIPELINE CACHE (convert() did not run for this module in this process)\n";
	mvkWriteDumpFileAtomic(path, kHeader, sizeof(kHeader) - 1, msl.data(), msl.size());
}

void MVKShaderModule::dumpCachedShaderLibrary(MVKShaderLibrary* mvkLib,
											  const SPIRVToMSLConversionConfiguration* pShaderConfig,
											  size_t codeHash) {
	// MVK_CONFIG_SHADER_DUMP_DIR writes inside convert(), i.e. on CONVERSION only — so a warm app
	// pipeline cache, where convert() never runs, produced NO file, and a capture leg could come
	// back without the one kernel it was flown for (the conf's own note: "a warm pipeline cache
	// that hits produces no file"). The cached MSL is what actually runs, so on a hit write THAT.
	// Skipped when the file already exists — convert() wrote it this process, or an earlier hit
	// did — so it costs one access() per lookup while armed and one cached-pointer test when not.
	// The header line tells a reader which of the two sources a given file came from.
	// fault-injection check for regression: MVK_SHADERDUMP_TEST_NO_CACHED_DUMP=1 restores the
	// conversion-only dump, under which a cache hit writes nothing.
	const char* dumpDir = nullptr;
	std::string path;
	if (!mvkLib || !prepareCachedShaderDumpPath(pShaderConfig, codeHash, dumpDir, path)) { return; }

	std::string msl;
	if (!mvkLib->decompressMSL(msl)) { return; }
	writeCachedShaderDump(dumpDir, path.c_str(), msl);
}

void MVKShaderModule::prepareShaderConfig(SPIRVToMSLConversionConfiguration* pShaderConfig,
										  const VkSpecializationInfo* pSpecializationInfo) {
	// the memory-model fences are the converter's default and stay on; the one funnel every
	// conversion passes through (graphics, compute, ray tracing, and the geometry / mesh paths) sets
	// the option explicitly BEFORE the cache lookups below, so the knob that turns it off reaches every
	// stage and is part of every cache key.
	pShaderConfig->options.mslOptions.memory_model_fences = !mvkMemsemTestNoFences();

	// Spec constants that size IO-interface arrays bake the flattened stage-in/out struct's
	// member COUNT into the MSL text, so their values are part of conversion identity
	// (fixedSpecConstants; see SPIRVToMSLConverter.h). Always overwrite — one shaderConfig
	// object serves every stage of a pipeline, so a previous stage's list must not leak in.
	populateCanonicalFixedSpecConstants(pSpecializationInfo, false, pShaderConfig);
}

bool MVKShaderModule::checkShaderSubstitute(const SPIRVToMSLConversionConfiguration* pShaderConfig,
											std::string& outSubstPath) const {
	char substPath[PATH_MAX];
	if (mvkResolveShaderSubstitutePath(pShaderConfig, _key.codeHash, substPath, sizeof(substPath))) {
		outSubstPath = substPath;
		return true;
	}
	return false;
}

MVKMTLFunction MVKShaderModule::getMTLFunction(SPIRVToMSLConversionConfiguration* pShaderConfig,
											   const VkSpecializationInfo* pSpecializationInfo,
											   MVKPipeline* pipeline,
											   VkPipelineCreationFeedback* pShaderFeedback,
											   id<MTLLibrary>* pOutMTLLib,
											   MVKVulkanAPIDeviceObject* compileErrorOwnerOverride,
											   MTLFunctionConstantValues** pOutBaseFCValues) {
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }
	prepareShaderConfig(pShaderConfig, pSpecializationInfo);

	MVKVulkanAPIDeviceObject* errOwner = compileErrorOwnerOverride
		? compileErrorOwnerOverride
		: (pipeline ? static_cast<MVKVulkanAPIDeviceObject*>(pipeline)
					: static_cast<MVKVulkanAPIDeviceObject*>(this));

	const char* directEPName = nullptr;
	MVKShaderLibrary* mvkLib = _directMSLLibrary;
	if ( !mvkLib ) {
		uint64_t startTime = pShaderFeedback ? mvkGetTimestamp() : getPerformanceTimestamp();
		// ⚠⚠ MVK_CONFIG_SHADER_SUBST_DIR MUST BYPASS THE APP'S PIPELINE CACHE — BUT ONLY
		// FOR THE SHADERS IT ACTUALLY SUBSTITUTES.
		// Substitution happens inside convert(), but a warm VkPipelineCache returns a
		// ready-made library WITHOUT converting, so with a cache present the substitute
		// silently never runs and the experiment reads as "the patch changed nothing" —
		// which is exactly how this seam's first in-game trial produced no
		// effect and no evidence.
		// ⚠ The first fix bypassed the cache for EVERY shader, which made the whole
		// menu-load set convert from scratch at once and CRASHED the game before the
		// patched kernel was ever reached. Scope it: only a module with a substitute file
		// on disk skips the cache; everything else keeps the app's warm cache and normal
		// load time. One stat() per shader module, on substitution runs only.
		// ⚠ previously (by design): this block also appended a `HIT `/`miss` line to
		// `<substDir>/.considered.log` for EVERY module lookup — an fopen/fprintf/fclose per
		// lookup, unconditional whenever the seam was armed, which is a real cost on a path
		// the game walks 1,770 distinct shaders deep (273,862 lines / 8.7 MB accumulated in
		// a container environment). It answered one narrow question — "is the driver even looking
		// for this hash?" — which matters only when a warm app pipeline cache means convert()
		// never runs, so neither the dump nor the `.applied` marker appears and "did not
		// fire" and "was never considered" look identical. If that question returns, put the
		// write back behind its OWN env arm (never unconditional), and re-run the
		// `substitution leaves no unarmed readback` gate, which exists to catch a silent
		// reintroduction.
		MVKPipelineCache* pipelineCache = pipeline ? pipeline->getPipelineCache() : nullptr;
		std::string substPath;
		if (checkShaderSubstitute(pShaderConfig, substPath)) {
			if (pipeline && pipeline->getLayout() && pipeline->getLayout()->hasSamplerRecordBindings()) {
				errOwner->setConfigurationResult(reportError(VK_ERROR_INITIALIZATION_FAILED,
					"MVK_CONFIG_SHADER_SUBST_DIR: refusing substitute %s because the pipeline layout uses sampler emulation records.",
					substPath.c_str()));
				return MVKMTLFunctionNull;
			}
			if (pipeline) { pipeline->markShaderSubstituteUsed(); }
			pipelineCache = nullptr;
		}
		if (pipelineCache) {
			mvkLib = pipelineCache->getShaderLibrary(pShaderConfig, this, pipeline, pShaderFeedback, startTime, compileErrorOwnerOverride);
		} else {
			{
				lock_guard<mutex> lock(_accessLock);
				mvkLib = _shaderLibraryCache.findShaderLibrary(pShaderConfig, pShaderFeedback, startTime);
			}
			if (!mvkLib && !(pipeline && pipeline->shouldFailOnPipelineCompileRequired())) {
				SPIRVToMSLConversionResult conversionResult;
				if (convert(pShaderConfig, conversionResult, true)) {
					MVKShaderLibrary* newLib = new MVKShaderLibrary(this, conversionResult, true, errOwner);
					if (newLib->hasValidMTLLibrary()) {
						lock_guard<mutex> lock(_accessLock);
						MVKShaderLibrary* winLib = _shaderLibraryCache.findShaderLibrary(pShaderConfig, nullptr, getPerformanceTimestamp());
						if (winLib) {
							newLib->destroy();
							mvkLib = winLib;
						} else {
							_shaderLibraryCache.addShaderLibrary(pShaderConfig, newLib);
							mvkLib = newLib;
						}
					} else {
						newLib->destroy();
					}
					if (pShaderFeedback) { pShaderFeedback->duration += mvkGetElapsedNanoseconds(startTime); }
				}
			}
		}
	} else {
		directEPName = pShaderConfig->options.entryPointName.c_str();
		pShaderConfig->markAllInterfaceVarsAndResourcesUsed();
	}

	dumpCachedShaderLibrary(mvkLib, pShaderConfig, _key.codeHash);

	return mvkLib ? mvkLib->getMTLFunction(pSpecializationInfo, pShaderFeedback, this, pOutMTLLib,
										   errOwner,
										   pipeline && pipeline->shouldFailOnPipelineCompileRequired(),
										   directEPName, nullptr, pOutBaseFCValues)
				  : MVKMTLFunctionNull;
}

MVKMTLFunction MVKShaderModule::getUncachedMTLFunction(SPIRVToMSLConversionConfiguration* pShaderConfig,
													   const VkSpecializationInfo* pSpecializationInfo,
													   MVKPipeline* pipeline,
													   id<MTLLibrary>* pOutMTLLib,
													   MTLFunctionConstantValues** pOutBaseFCValues) {
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }
	prepareShaderConfig(pShaderConfig, pSpecializationInfo);

	if (_directMSLLibrary) { return MVKMTLFunctionNull; }

	std::string substPath;
	if (checkShaderSubstitute(pShaderConfig, substPath)) {
		if (!pipeline || (pipeline->getLayout() && pipeline->getLayout()->hasSamplerRecordBindings())) {
			reportError(VK_ERROR_INITIALIZATION_FAILED,
				"MVK_CONFIG_SHADER_SUBST_DIR: refusing substitute %s because the pipeline layout uses sampler emulation records.",
				substPath.c_str());
			return MVKMTLFunctionNull;
		}
		pipeline->markShaderSubstituteUsed();
	}

	SPIRVToMSLConversionResult conversionResult;
	if (!convert(pShaderConfig, conversionResult, true)) {
		return MVKMTLFunctionNull;
	}

	bool needMacroMSL = pSpecializationInfo &&
						pSpecializationInfo->mapEntryCount > 0 &&
						!conversionResult.resultInfo.specializationMacros.empty();
	MVKShaderLibrary* localLib = new MVKShaderLibrary(&_twinCompileSink, conversionResult, needMacroMSL);
	MVKMTLFunction fn = localLib->getMTLFunction(pSpecializationInfo, nullptr, nullptr, pOutMTLLib,
												 nullptr, false, nullptr, nullptr, pOutBaseFCValues);
	if (pOutMTLLib && *pOutMTLLib) {
		*pOutMTLLib = [[*pOutMTLLib retain] autorelease];
	}
	localLib->destroy();
	return fn;
}

MVKMTLFunction MVKShaderModule::getTwinMTLFunction(SPIRVToMSLConversionConfiguration* pShaderConfig,
												   const VkSpecializationInfo* pSpecializationInfo,
												   const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
												   id<MTLLibrary>* pOutMTLLib,
												   MTLFunctionConstantValues** pOutBaseFCValues) {
	if (pOutBaseFCValues) { *pOutBaseFCValues = nil; }
	if (_directMSLLibrary) { return MVKMTLFunctionNull; }

	prepareShaderConfig(pShaderConfig, pSpecializationInfo);

	std::string substPath;
	if (checkShaderSubstitute(pShaderConfig, substPath)) {
		reportError(VK_ERROR_INITIALIZATION_FAILED,
			"MVK_CONFIG_SHADER_SUBST_DIR: refusing substitute %s because the pipeline layout uses sampler emulation records.",
			substPath.c_str());
		return MVKMTLFunctionNull;
	}

	bool hasLiveCacheHit = false;
	MVKMTLFunction fn = MVKMTLFunctionNull;
	if (liveCache) {
		const char* dumpDir = nullptr;
		std::string dumpPath;
		std::string cachedDumpMSL;
		prepareCachedShaderDumpPath(pShaderConfig, _key.codeHash, dumpDir, dumpPath);
		MVKDeferredCompileDiagnostics twinDeferredDiag;
		{
			std::shared_lock<std::shared_mutex> lk(liveCache->lock);
			if (MVKPipelineCache* livePC = liveCache->cache) {
				hasLiveCacheHit = true;
				uint64_t startTime = getPerformanceTimestamp();
				MVKShaderLibrary* mvkLib = livePC->getShaderLibrary(pShaderConfig, this, nullptr, nullptr, startTime, &_twinCompileSink, &twinDeferredDiag);
				if (mvkLib && !dumpPath.empty()) {
					if (!mvkLib->decompressMSL(cachedDumpMSL)) {
						cachedDumpMSL.clear();
					}
				}
				fn = mvkLib ? mvkLib->getMTLFunction(pSpecializationInfo, nullptr, nullptr, pOutMTLLib, &_twinCompileSink, false, nullptr, &twinDeferredDiag, pOutBaseFCValues) : MVKMTLFunctionNull;
				if (pOutMTLLib && *pOutMTLLib) {
					*pOutMTLLib = [[*pOutMTLLib retain] autorelease];
				}
			}
		}
		twinDeferredDiag.emit();
		if (hasLiveCacheHit) {
			if (!cachedDumpMSL.empty()) {
				writeCachedShaderDump(dumpDir, dumpPath.c_str(), cachedDumpMSL);
			}
			return fn;
		}
	}

	if (mvkSamplerTestUncachedTwinConvert()) {
		mvkRecordTwinLibObs("uncached", false, false);
		return getUncachedMTLFunction(pShaderConfig, pSpecializationInfo, nullptr, pOutMTLLib, pOutBaseFCValues);
	}

	const uint64_t startTime = getPerformanceTimestamp();
	MVKShaderLibrary* resolvedLib = nullptr;
	const char* obsEvent = nullptr;
	bool obsIsHit = false;
	bool cacheFull = false;
	{
		lock_guard<mutex> lock(_accessLock);
		if (MVKShaderLibrary* mvkLib = _twinShaderLibraryCache.findShaderLibrary(pShaderConfig, nullptr, startTime)) {
			resolvedLib = mvkLib;
			_twinResolvesInFlight++;
			retain();
			obsEvent = "hit";
			obsIsHit = true;
		} else if (_twinShaderLibraryCache._shaderLibraries.size() >= kMaxTwinCachedShaderLibraries) {
			cacheFull = true;
		}
	}

	if (!resolvedLib) {
		if (cacheFull) {
			mvkRecordTwinLibObs("overflow", false, true);
			return getUncachedMTLFunction(pShaderConfig, pSpecializationInfo, nullptr, pOutMTLLib, pOutBaseFCValues);
		}

		SPIRVToMSLConversionResult conversionResult;
		if (!convert(pShaderConfig, conversionResult, true)) {
			return MVKMTLFunctionNull;
		}

		MVKShaderLibrary* newLib = new MVKShaderLibrary(&_twinCompileSink, conversionResult, true);
		if (!newLib->hasValidMTLLibrary()) {
			newLib->destroy();
			return MVKMTLFunctionNull;
		}
		MVKShaderLibrary* libToDestroy = nullptr;
		{
			lock_guard<mutex> lock(_accessLock);
			if (MVKShaderLibrary* winLib = _twinShaderLibraryCache.findShaderLibrary(pShaderConfig, nullptr, getPerformanceTimestamp())) {
				resolvedLib = winLib;
				_twinResolvesInFlight++;
				retain();
				libToDestroy = newLib;
				obsEvent = "racehit";
				obsIsHit = true;
			} else if (_twinShaderLibraryCache._shaderLibraries.size() < kMaxTwinCachedShaderLibraries) {
				_twinShaderLibraryCache.addShaderLibrary(pShaderConfig, newLib);
				resolvedLib = newLib;
				_twinResolvesInFlight++;
				retain();
				obsEvent = "insert";
				obsIsHit = false;
			}
		}
		if (libToDestroy) {
			libToDestroy->destroy();
		}
		if (!resolvedLib) {
			// Concurrent overflow while compiling outside _accessLock: run one-shot and destroy without evicting.
			mvkRecordTwinLibObs("overflow", false, true);
			dumpCachedShaderLibrary(newLib, pShaderConfig, _key.codeHash);
			fn = newLib->getMTLFunction(pSpecializationInfo, nullptr, nullptr, pOutMTLLib, &_twinCompileSink,
										false, nullptr, nullptr, pOutBaseFCValues);
			if (pOutMTLLib && *pOutMTLLib) {
				*pOutMTLLib = [[*pOutMTLLib retain] autorelease];
			}
			newLib->destroy();
			return fn;
		}
	}

	mvkRecordTwinLibObs(obsEvent, obsIsHit, false);
	dumpCachedShaderLibrary(resolvedLib, pShaderConfig, _key.codeHash);
	fn = resolvedLib->getMTLFunction(pSpecializationInfo, nullptr, nullptr, pOutMTLLib, &_twinCompileSink,
									 false, nullptr, nullptr, pOutBaseFCValues);
	if (pOutMTLLib && *pOutMTLLib) {
		*pOutMTLLib = [[*pOutMTLLib retain] autorelease];
	}

	MVKSmallVector<MVKShaderLibrary*, 8> deferredDestroyLibs;
	{
		lock_guard<mutex> lock(_accessLock);
		assert(_twinResolvesInFlight > 0);
		if (--_twinResolvesInFlight == 0 && !_deferredTwinDestroyLibs.empty()) {
			for (MVKShaderLibrary* dLib : _deferredTwinDestroyLibs) {
				deferredDestroyLibs.push_back(dLib);
			}
			_deferredTwinDestroyLibs.clear();
		}
	}
	for (MVKShaderLibrary* dLib : deferredDestroyLibs) {
		dLib->destroy();
	}
	release();
	return fn;
}

bool MVKShaderModule::convert(SPIRVToMSLConversionConfiguration* pShaderConfig,
							  SPIRVToMSLConversionResult& conversionResult,
							  bool useLocalConverter) {
	const auto& mvkCfg = getMVKConfig();
	bool shouldLogCode = mvkCfg.debugMode;
	bool shouldLogEstimatedGLSL = shouldLogCode && mvkCfg.shaderLogEstimatedGLSL;

	// Share the immutable SPIR-V snapshot into a stack-local SPIRVToMSLConverter in O(1)
	// under _accessLock -> _compressedSPIRVLock so concurrent convert() / trimUncompressedSPIRV()
	// never race, and release all locks before converting or touching dump/substitute I/O.
	SPIRVToMSLConverter localConverter;
	SPIRVToMSLConverter* activeConverter = &localConverter;
	localConverter.setSPIRV(getSPIRVSnapshot());
	(void)useLocalConverter;

	uint64_t startTime = getPerformanceTimestamp();
	bool wasConverted = activeConverter->convert(*pShaderConfig, conversionResult, shouldLogCode, shouldLogCode, shouldLogEstimatedGLSL);
	addPerformanceInterval(getPerformanceStats().shaderCompilation.spirvToMSL, startTime);

	char stem[512];
	mvkShaderFileStem(stem, sizeof(stem), pShaderConfig, _key.codeHash);

	const char* dumpDir = mvkShaderDumpDir();	// getenv, NOT getMVKConfig() — see MVKShaderModule.mm
	if (dumpDir && *dumpDir) {
		char path[PATH_MAX];
		mkdir(dumpDir, 0755);
		snprintf(path, sizeof(path), "%s/%s.spv", dumpDir, stem);
		const std::vector<uint32_t>& dumpSpv = conversionResult.transformedSPIRV.empty()
			? activeConverter->getSPIRV() : conversionResult.transformedSPIRV;
		mvkWriteDumpFileAtomic(path, dumpSpv.data(), dumpSpv.size() * sizeof(uint32_t));
		snprintf(path, sizeof(path), "%s/%s.metal", dumpDir, stem);
		if (wasConverted) {
			if (pShaderConfig->options.mslOptions.rt_monolithic_stage) {
				SPIRVToMSLConversionConfiguration standaloneCfg = *pShaderConfig;
				standaloneCfg.options.mslOptions.rt_monolithic_stage = false;
				SPIRVToMSLConversionResult standaloneRes;
				if (activeConverter->convert(standaloneCfg, standaloneRes, false, false, false) && !standaloneRes.msl.empty()) {
					mvkWriteDumpFileAtomic(path, standaloneRes.msl.data(), standaloneRes.msl.size());
				} else {
					mvkWriteDumpFileAtomic(path, conversionResult.msl.data(), conversionResult.msl.size());
				}
			} else {
				mvkWriteDumpFileAtomic(path, conversionResult.msl.data(), conversionResult.msl.size());
			}
		} else {
			static const char kFailHdr[] = "Failed to convert:\n";
			mvkWriteDumpFileAtomic(path, kFailHdr, sizeof(kFailHdr) - 1,
								   conversionResult.resultLog.data(), conversionResult.resultLog.size());
		}
	}

	// MVK_CONFIG_SHADER_SUBST_DIR — replace the converted MSL with a hand-edited file, keyed
	// by the SAME name the dump writes (mvkShaderFileStem: shader<type>-<codeHash>[-<pair entry>].metal).
	// Dump, edit, point SUBST_DIR at it; nothing else changes.
	//
	// Allows local developer debugging and shader-level workarounds on converted MSL without
	// rebuilding application shaders.
	//
	// ⚠ Substituted stages bypass VkPipelineCache::_shaderCache (getMTLFunction caches only in
	// this MVKShaderModule's in-process _shaderLibraryCache) and MVKPipeline skips
	// MVKPipelineCache::applyMTLBinaryArchive[RT] whenever any stage was substituted, so a warm
	// VkPipelineCache never shadows a substitute and a substituted binary never pollutes or
	// dirties VkPipelineCache's _shaderCache or MTLBinaryArchive.
	// ⚠ Deliberately does NOT touch the .spv: the substitute is MSL, and rewriting the
	// dumped SPIR-V would make the pair inconsistent for anyone diffing them.
	const char* substDir = mvkShaderSubstDir();
	char path[PATH_MAX];
	if (wasConverted && substDir && mvkResolveShaderSubstitutePath(pShaderConfig, _key.codeHash, path, sizeof(path))) {
		FILE* file = fopen(path, "rb");
		if (file) {
			std::string subst;
			char buf[4096];
			size_t n;
			while ((n = fread(buf, 1, sizeof(buf), file)) > 0) { subst.append(buf, n); }
			fclose(file);
			// An empty or unreadable file would silently blank the shader; refuse it loudly
			// rather than hand Metal an empty translation unit.
			if (subst.empty()) {
				reportError(VK_ERROR_INITIALIZATION_FAILED,
							"MVK_CONFIG_SHADER_SUBST_DIR: substitute %s is empty; keeping converted MSL", path);
			} else {
				if (pShaderConfig->options.mslOptions.robust_buffer_access &&
					subst.find("spvBufferSizeConstants") == std::string::npos) {
					reportWarning(VK_SUCCESS,
								  "MVK_CONFIG_SHADER_SUBST_DIR: substitute %s for %s lacks spvBufferSizeConstants while robust_buffer_access is enabled; converter robustBufferAccess clamping is overridden.",
								  path, stem);
				}
				conversionResult.msl = std::move(subst);
				MVKLogInfo("Substituted MSL for %s from %s", stem, path);
				// ⚠ FILE-BASED READBACK, NOT JUST A LOG LINE. Under external loader, MoltenVK's
				// stderr goes nowhere readable — the earlier first trial of this seam
				// produced no evidence either way, so "the guard did not fix it" and "the
				// substitution never ran" were indistinguishable. A trial with no readback
				// does not count (five runs died that way on silently-dropped cvars). This
				// marker survives the process and is greppable afterwards.
				char mark[PATH_MAX];
				snprintf(mark, sizeof(mark), "%s/.applied-%s", substDir, stem);
				FILE* mf = fopen(mark, "w");
				if (mf) { fprintf(mf, "%zu bytes\n", conversionResult.msl.size()); fclose(mf); }
			}
		}
	}

	if (wasConverted) {
		if (pShaderConfig->options.mslOptions.emulate_sampler_reduction ||
		    pShaderConfig->options.mslOptions.emulate_sampler_lod_bias) {
			MVKLogDebug("Sampler emulation lowered %s (needsSamplerRecordsBuffer=%d).",
			            stem, conversionResult.resultInfo.needsSamplerRecordsBuffer ? 1 : 0);
		}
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

std::shared_ptr<const std::vector<uint32_t>> MVKShaderModule::getSPIRVSnapshot() {
	lock_guard<mutex> accessLock(_accessLock);
	return getSPIRVSnapshotLocked();
}

bool MVKShaderModule::retainForLazySamplerLowering() {
	if (_directMSLLibrary) { return false; }
	// Enforce global lock hierarchy `_accessLock` -> `_compressedSPIRVLock` everywhere.
	lock_guard<mutex> accessLock(_accessLock);
	lock_guard<mutex> compLock(_compressedSPIRVLock);
	if (_lazyPipelineRetainCount == 0) {
		if (_compressedSPIRV._compressed.empty()) {
			if (!_spirvSnapshot || _spirvSnapshot->empty()) { return false; }
			const std::vector<uint32_t>& spv = *_spirvSnapshot;
			const size_t rawSize = spv.size() * sizeof(uint32_t);
			// Strict pre-compression fast bailout when remaining headroom cannot fit any valid LZFSE frame (< 32 B);
			// avoids false rejections on compressible shaders while authoritative cap enforcement remains tryReserveRetainedSPIRVBytes().
			if (_device->isRetainedSPIRVCapExhausted()) { return false; }
			std::vector<uint8_t> rawBytes(rawSize);
			memcpy(rawBytes.data(), spv.data(), rawBytes.size());
			MVKCompressor<std::vector<uint8_t>> comp;
			comp.compress(rawBytes, MVK_CONFIG_COMPRESSION_ALGORITHM_LZFSE);
			size_t compBytes = comp._compressed.size();
			if (!_device->tryReserveRetainedSPIRVBytes(compBytes)) {
				return false;
			}
			_compressedSPIRV = std::move(comp);
			_reservedSPIRVBytes = compBytes;
		}
		_lazyPipelineRetainCount = 1;
	} else {
		_lazyPipelineRetainCount++;
	}
	retain();
	return true;
}

bool MVKShaderModule::hasReservedLazySPIRV() const {
	if (_directMSLLibrary) { return false; }
	lock_guard<mutex> compLock(_compressedSPIRVLock);
	return _reservedSPIRVBytes > 0 || _lazyPipelineRetainCount > 0;
}

void MVKShaderModule::trimUncompressedSPIRV() {
	lock_guard<mutex> accessLock(_accessLock);
	_spirvSnapshot.reset();
	for (auto& slPair : _shaderLibraryCache._shaderLibraries) {
		slPair.second->destroy();
	}
	_shaderLibraryCache._shaderLibraries.clear();
}

void MVKShaderModule::releaseFromLazySamplerLowering() {
	MVKSmallVector<MVKShaderLibrary*, 8> staleTwinLibs;
	{
		lock_guard<mutex> accessLock(_accessLock);
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		assert(_lazyPipelineRetainCount > 0);
		if (--_lazyPipelineRetainCount == 0) {
			for (auto& slPair : _twinShaderLibraryCache._shaderLibraries) {
				if (_twinResolvesInFlight > 0) {
					_deferredTwinDestroyLibs.push_back(slPair.second);
				} else {
					staleTwinLibs.push_back(slPair.second);
				}
			}
			_twinShaderLibraryCache._shaderLibraries.clear();
			if (_libraryRetainCount == 0) {
				if (_reservedSPIRVBytes > 0) {
					_device->releaseRetainedSPIRVBytes(_reservedSPIRVBytes);
					_reservedSPIRVBytes = 0;
				}
				_compressedSPIRV._compressed.clear();
				_compressedSPIRV._compressed.shrink_to_fit();
				_compressedSPIRV._uncompressedSize = 0;
			}
		}
	}
	for (MVKShaderLibrary* lib : staleTwinLibs) {
		lib->destroy();
	}
	release();
}

void MVKShaderModule::retainForLibrary() {
	{
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		_libraryRetainCount++;
	}
	retain();
}

void MVKShaderModule::releaseFromLibrary() {
	bool shouldTrim = false;
	{
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		assert(_libraryRetainCount > 0);
		if (--_libraryRetainCount == 0) {
			if (_lazyPipelineRetainCount == 0) {
				if (_reservedSPIRVBytes > 0) {
					_device->releaseRetainedSPIRVBytes(_reservedSPIRVBytes);
					_reservedSPIRVBytes = 0;
				}
				_compressedSPIRV._compressed.clear();
				_compressedSPIRV._compressed.shrink_to_fit();
				_compressedSPIRV._uncompressedSize = 0;
			} else if (_appDestroyed) {
				shouldTrim = true;
			}
		}
	}
	if (shouldTrim) {
		trimUncompressedSPIRV();
	}
	release();
}

void MVKShaderModule::destroy() {
	bool shouldTrim = false;
	{
		lock_guard<mutex> compLock(_compressedSPIRVLock);
		if (!_appDestroyed && _lazyPipelineRetainCount > 0 && _libraryRetainCount == 0) {
			shouldTrim = true;
		}
		_appDestroyed = true;
	}
	if (shouldTrim) {
		trimUncompressedSPIRV();
	}
	MVKVulkanAPIDeviceObject::destroy();
}

void MVKShaderModule::setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z) {
	if(_directMSLLibrary) { _directMSLLibrary->setWorkgroupSize(x, y, z); }
}


#pragma mark Construction

MVKShaderModule::MVKShaderModule(MVKDevice* device,
								 const VkShaderModuleCreateInfo* pCreateInfo) :
	MVKVulkanAPIDeviceObject(device),
	_twinCompileSink(device),
	_shaderLibraryCache(this),
	_twinShaderLibraryCache(&_twinCompileSink) {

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
			codeHash = mvkHashBlob(pCreateInfo->pCode, codeSize);
			addPerformanceInterval(getPerformanceStats().shaderCompilation.hashShaderCode, startTime);

			_spirvSnapshot = std::make_shared<const std::vector<uint32_t>>(
				pCreateInfo->pCode, pCreateInfo->pCode + spvCount);
			{
				const uint32_t* spv = pCreateInfo->pCode;
				bool mayRayQuery = false;
				bool hasInputAttCap = false;
				bool hasSubpassImg = false;
				if (!spv || spvCount < 5 || spv[0] != spv::MagicNumber) {
					mayRayQuery = true;
				} else {
					size_t idx = 5;
					while (idx < spvCount) {
						uint32_t word0 = spv[idx];
						uint32_t wc = word0 >> spv::WordCountShift;
						uint32_t op = word0 & spv::OpCodeMask;
						if (wc == 0 || wc > spvCount - idx) { mayRayQuery = true; break; }
						if (op != spv::OpCapability) { break; }
						if (wc >= 2) {
							const uint32_t cap = spv[idx + 1];
							if (cap == spv::CapabilityRayQueryKHR) { mayRayQuery = true; }
							if (cap == spv::CapabilityInputAttachment ||
								cap == spv::CapabilityInputAttachmentArrayDynamicIndexing ||
								cap == spv::CapabilityInputAttachmentArrayNonUniformIndexing) {
								hasInputAttCap = true;
							}
						}
						idx += wc;
					}
					if (hasInputAttCap) {
						while (idx < spvCount) {
							uint32_t word0 = spv[idx];
							uint32_t wc = word0 >> spv::WordCountShift;
							uint32_t op = word0 & spv::OpCodeMask;
							if (wc == 0 || wc > spvCount - idx) { break; }
							if (op == spv::OpFunction) { break; }
							if (op == spv::OpTypeImage && wc >= 4 && spv[idx + 3] == spv::DimSubpassData) {
								hasSubpassImg = true;
								break;
							}
							idx += wc;
						}
					}
				}
				_mayUseRayQuery = mayRayQuery;
				_hasSubpassInput = hasSubpassImg;
			}

			break;
		}
		case kMVKMagicNumberMSLSourceCode: {				// MSL source code
			size_t hdrSize = sizeof(MVKMSLSPIRVHeader);
			char* pMSLCode = (char*)(uintptr_t(pCreateInfo->pCode) + hdrSize);
			size_t mslCodeLen = codeSize - hdrSize;

			uint64_t startTime = getPerformanceTimestamp();
			codeHash = mvkHash(&magicNum);
			codeHash = mvkHashBlob(pMSLCode, mslCodeLen, codeHash);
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
			codeHash = mvkHashBlob(pMSLCode, mslCodeLen, codeHash);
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
	for (MVKShaderLibrary* lib : _deferredTwinDestroyLibs) {
		lib->destroy();
	}
	_deferredTwinDestroyLibs.clear();
	if (_reservedSPIRVBytes > 0 && _device) {
		_device->releaseRetainedSPIRVBytes(_reservedSPIRVBytes);
		_reservedSPIRVBytes = 0;
	}
	if (_directMSLLibrary) { _directMSLLibrary->destroy(); }
}


#pragma mark -
#pragma mark MVKShaderLibraryCompiler

id<MTLLibrary> MVKShaderLibraryCompiler::newMTLLibrary(NSString* mslSourceCode,
													   const SPIRVToMSLConversionResultInfo& shaderConversionResults,
													   const vector<pair<MSLSpecializationMacroInfo, MVKShaderMacroValue>>& specializationMacroDef,
													   MVKDeferredCompileDiagnostics* pDeferredDiag) {
	// compile runs entirely under _completionLock (the lock is passed in held and
	// wait_for() re-acquires it), so its Y observation record is captured here and written
	// below, after this scope ends.
	MTLCompileOptions* mtlCompileOptions = nil;
	std::string compLogMsg;
	@autoreleasepool {
		mtlCompileOptions = [getDevice()->getMTLCompileOptions(shaderConversionResults.entryPoint.fpFastMathFlags,
															   shaderConversionResults.isPositionInvariant) retain];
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
		compLogMsg = formatCompilationLog(mtlCompileOptions);
	}
	if (!compLogMsg.empty()) {
		if (pDeferredDiag) {
			pDeferredDiag->recordDiagnostic(_owner, true, std::move(compLogMsg));
		} else {
			MVKLogInfo("%s", compLogMsg.c_str());
		}
	}

	id<MTLDevice> mtlDev = _mtlDevice;
	std::string compObs;
	id<MTLLibrary> mtlLibResult = nil;
	{	// the lock scope; the emit below is deliberately outside it
	unique_lock<mutex> lock(_completionLock);

	compile(lock, compObs, ^{
		@autoreleasepool {
			@synchronized (mtlDev) {
				[mtlDev newLibraryWithSource: mslSourceCode
									 options: mtlCompileOptions
						   completionHandler: ^(id<MTLLibrary> mtlLib, NSError* error) {
							   bool isLate = compileComplete(mtlLib, error);
							   if (isLate) { destroy(); }
						   }];
			}
		}
	}, pDeferredDiag);

	mtlLibResult = [_mtlLibrary retain];
	}	// _completionLock released here
	[mtlCompileOptions release];
	if (pDeferredDiag) {
		if (!compObs.empty()) { pDeferredDiag->compileObs.push_back(std::move(compObs)); }
	} else {
		mvkEmitMetalCompileObs(compObs);
	}
	return mtlLibResult;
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

void MVKShaderLibraryCompiler::deferError(MVKDeferredCompileDiagnostics& diag) {
	if (_mtlLibrary) {
		@autoreleasepool {
			NSString* desc = _compileError.localizedDescription;
			NSString* formatted = [NSString stringWithFormat: @"%s compilation succeeded with warnings (Error code %li):\n%s",
								   _compilerType.c_str(), (long)_compileError.code,
								   desc ? desc.UTF8String : "(null)"];
			diag.recordDiagnostic(_owner, true, formatted ? formatted.UTF8String : "");
		}
	} else {
		MVKMetalCompiler::deferError(diag);
	}
}

bool MVKShaderLibraryCompiler::compileComplete(id<MTLLibrary> mtlLibrary, NSError* compileError) {
	lock_guard<mutex> lock(_completionLock);

	_mtlLibrary = [mtlLibrary retain];		// retained
	return endCompile(compileError);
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
	const bool holdDevLock = mvkSpecCompTestHoldDevLock();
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

