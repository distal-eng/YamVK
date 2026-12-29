/*
 * MVKShaderModule.h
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
#pragma once

#include "MVKDevice.h"
#include "MVKSync.h"
#include "MVKCodec.h"
#include "MVKSmallVector.h"
#include <MoltenVKShaderConverter/SPIRVToMSLConverter.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <set>
#include <unordered_map>

#import <Metal/Metal.h>

class MVKPipelineCache;
class MVKRayTracingPipeline;
class MVKShaderCacheIterator;
class MVKShaderLibraryCache;
class MVKShaderModule;

/**
 * Shared thread-safe handle to a live non-externally-synchronized MVKPipelineCache.
 * Lazy sampler-lowering twins hold a shared_ptr to this handle so they can populate
 * the app's cache and binary archive if it is still alive, and cleanly fall back to
 * uncached compilation once the cache has been destroyed.
 */
struct MVKLivePipelineCacheHandle {
	mutable std::shared_mutex lock;
	MVKPipelineCache* cache = nullptr;
};

/**
 * MVK_CONFIG_SHADER_DUMP_DIR, or nullptr when unset/empty.
 *
 * ⚠ getenv, NOT getMVKConfig(). This knob was left on the config path when earlier fixes moved
 * its sibling off it, and it cost a Medium-settings re-dump that wrote an empty directory
 * while the run demonstrably happened. CORRECTION earlier: the cause was NOT "loader
 * does not deliver" — it was one shared std::string holder across all
 * string config members in our env init, so every member but the last read the last one's
 * text. Fixed in MVKEnvironment.cpp and gated natively. Both dump sites (MVKShaderModule and the pipeline-level file in
 * MVKPipeline) go through this one function so they cannot disagree about the source.
 */
const char* mvkShaderDumpDir();

/**
 * Refreshes the cached MVK_SAMPLER_OBS_LOG destination path from getenv() on device creation
 * so background async specialization threads never call getenv() or race with setenv().
 */
void mvkRefreshSamplerObsLogPath();

/**
 * Emits one line to MVK_SAMPLER_OBS_LOG (stderr if "1", else atomically appended via O_APPEND
 * to the cached path) when armed. No-op when unarmed (single relaxed atomic check, zero getenv
 * and zero lock). Must be called strictly outside driver locks.
 */
void mvkRecordSamplerObsLine(const char* line);

#pragma mark -
#pragma mark MVKShaderLibrary

/** A MTLFunction and corresponding result information resulting from a shader conversion. */
typedef struct MVKMTLFunction {
  mvk::SPIRVToMSLConversionResultInfo shaderConversionResults;
	MTLSize threadGroupSize;
	id<MTLFunction> getMTLFunction() { return _mtlFunction; }

	MVKMTLFunction(id<MTLFunction> mtlFunc, const mvk::SPIRVToMSLConversionResultInfo scRslts, MTLSize tgSize);
	MVKMTLFunction(const MVKMTLFunction& other);
	MVKMTLFunction& operator=(const MVKMTLFunction& other);
	MVKMTLFunction() {}
	~MVKMTLFunction();

private:
	id<MTLFunction> _mtlFunction = nil;

} MVKMTLFunction;

/** A MVKMTLFunction indicating an invalid MTLFunction. The mtlFunction member is nil. */
const MVKMTLFunction MVKMTLFunctionNull(nil, mvk::SPIRVToMSLConversionResultInfo(), MTLSizeMake(1, 1, 1));

/** POD snapshot of a reflected Metal function constant sorted by constant index. */
struct MVKReflectedFunctionConstant {
	uint32_t index = 0;
	MTLDataType type = MTLDataTypeNone;
};

/** Canonical description of a SPIR-V scalar specialization constant declared in a shader module. */
struct MVKSPIRVSpecConstantDesc {
	uint32_t specID = 0;
	uint32_t defaultU32 = 0;
	uint8_t byteSize = 4;
	bool isBool = false;
	bool hasUniformDefault = true;
};

void mvkSnapshotReflectedFunctionConstants(NSArray<MTLFunctionConstant*>* mtlFCs,
										   MVKSmallVector<MVKReflectedFunctionConstant, 16>& outFCs);

void mvkPopulateMTLFunctionConstantValues(const MVKSmallVector<MVKReflectedFunctionConstant, 16>& reflectedFCs,
										  const VkSpecializationMapEntry* pMapEntries,
										  uint32_t mapEntryCount,
										  const void* pData,
										  size_t dataSize,
										  MTLFunctionConstantValues* outVals,
										  std::string* outCanonicalKey = nullptr,
										  const char* entryPointCStr = nullptr,
										  uint32_t reservedGateConstantID = UINT32_MAX,
										  bool* outHasReservedGate = nullptr,
										  MVKArrayRef<const mvk::SPIRVToMSLSamplerRecordFC> reservedSamplerRecordFCs = {});

typedef struct MVKShaderMacroValue {
	union {
		int8_t si8;
		uint8_t ui8;
		int16_t si16;
		uint16_t ui16;
		int32_t si32;
		uint32_t ui32;
		int64_t si64;
		uint64_t ui64;
		float f32;
		double f64;
	} value;
	size_t size;

	inline bool operator<(const MVKShaderMacroValue& other) const {
		return value.ui64 < other.value.ui64 ||
			   (value.ui64 == other.value.ui64 && size < other.size);
	}
} MVKShaderMacroValue;

/**
 * Shared hydration gate for an underlying id<MTLLibrary>. Held across
 * MVKShaderLibrary::MVKShaderLibrary(const MVKShaderLibrary&) copies (e.g.
 * vkMergePipelineCaches) so only the first specialization against a freshly
 * created or deserialized MTLLibrary runs serialized while subsequent clones
 * and specializations execute lock-free.
 */
struct MVKShaderLibraryHydrationGate {
	std::mutex lock;
	std::atomic<bool> hydrated{false};
	std::atomic<uint32_t> unhydratedInFlight{0};
	std::atomic<uint32_t> maxConcurrentUnhydrated{0};
};

/**
 * Wraps a single MTLLibrary or a set of MTLLibrary variants with macro-based specialization
 *
 * The latter case is used when Vulkan specialization constants cannot be realized with
 * Metal function constants. Those specialization constants are turned into macros, and
 * when specialized, we have to *recompile* the MTLLibrary from source.
 *
 * To keep the details transparent to users, when specialization on macro occurs,
 * MVKShaderLibrary creates specialized variants (each one also a MVKShaderLibrary) behind
 * the scene and cache them in a map according to the macro-value mapping.
 */
class MVKShaderLibrary : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override {
		MVKVulkanAPIDeviceObject* owner = _owner.load(std::memory_order_acquire);
		return owner ? owner->getVulkanAPIObject() : (_device ? _device->getVulkanAPIObject() : nullptr);
	};

	/** Returns whether a valid MTLLibrary was created. */
	bool hasValidMTLLibrary() const { return _mtlLibrary != nil; }

    /**
	 * Sets the number of threads in a single compute kernel workgroup, per dimension.
	 *
	 * This is usually set automatically during shader conversion from SPIR-V to MSL.
	 * For a library that was created directly from MSL, this function can be used to
	 * set the workgroup size..
	 */
    void setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z);
    
	MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
					 const mvk::SPIRVToMSLConversionResult& conversionResult,
					 bool shouldCompressMSL = true,
					 MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
					 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);

	/**
	 * When specializationMacroDef is not null, creates a macro-specialized library
	 * specializationMacroDef contains (specialization id, value) mappings, should be sorted
	 */
	MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
					 const mvk::SPIRVToMSLConversionResultInfo& resultInfo,
					 const MVKCompressor<std::string> compressedMSL,
					 const std::vector<std::pair<uint32_t, MVKShaderMacroValue>>* specializationMacroDef = nullptr,
					 MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
					 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);

	MVKShaderLibrary(MVKVulkanAPIDeviceObject* owner,
					 const void* mslCompiledCodeData,
					 size_t mslCompiledCodeLength);

	MVKShaderLibrary(const MVKShaderLibrary& other);

	MVKShaderLibrary& operator=(const MVKShaderLibrary& other) = delete;

	~MVKShaderLibrary() override;

protected:
	friend MVKShaderCacheIterator;
	friend MVKShaderLibraryCache;
	friend MVKShaderModule;
	friend MVKPipelineCache;
	friend class MVKGraphicsPipeline;
	friend MVKRayTracingPipeline;

	MVKMTLFunction getMTLFunction(const VkSpecializationInfo* pSpecializationInfo,
								  VkPipelineCreationFeedback* pShaderFeedback,
								  MVKShaderModule* shaderModule,
								  id<MTLLibrary>* pOutMTLLib = nullptr,
								  MVKVulkanAPIDeviceObject* compileOwner = nullptr,
								  bool failIfCompileRequired = false,
								  const char* entryPointNameOverride = nullptr,
								  MVKDeferredCompileDiagnostics* pOutDeferredDiag = nullptr,
								  MTLFunctionConstantValues** pOutBaseFCValues = nullptr) MVK_EXCLUDES(_specializationLock);
	void handleCompilationError(NSError* err, const char* opDesc);
    MTLFunctionConstant* getFunctionConstant(NSArray<MTLFunctionConstant*>* mtlFCs, NSUInteger mtlFCID);
	void compileLibrary(const std::string& msl,
						const std::vector<std::pair<uint32_t, MVKShaderMacroValue> >* specializationMacroDef = nullptr,
						MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
						MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);
	void compressMSL(const std::string& msl);
	bool decompressMSL(std::string& msl);
	MVKCompressor<std::string>& getCompressedMSL() { return _compressedMSL; }
	void setOwner(MVKVulkanAPIDeviceObject* owner) MVK_EXCLUDES(_specializationLock);
	void notifyOwnerDirty() MVK_EXCLUDES(_specializationLock);
	void mergeSpecializationsFrom(const MVKShaderLibrary& other) MVK_EXCLUDES(_specializationLock);
	std::vector<std::string> getSpecializedFunctionKeysSnapshot() const MVK_EXCLUDES(_specializationLock);
	void restoreSpecializedFunctionKeys(const std::vector<std::string>& keys) MVK_EXCLUDES(_specializationLock);

	std::atomic<MVKVulkanAPIDeviceObject*> _owner{nullptr};
	id<MTLLibrary> _mtlLibrary;
	MVKCompressor<std::string> _compressedMSL;
	mvk::SPIRVToMSLConversionResultInfo _shaderConversionResultInfo;

	/** When true, representing a library created with source, but never specialized */
	bool _maySpecializeWithMacro;
	/** Guards _specializationVariants across concurrent pipeline creation and lazy twin compilation. */
	mutable std::mutex _specializationLock;
	/** Can only be populated when _maySpecializeWithMacro is true */
	std::map<std::vector<std::pair<uint32_t, MVKShaderMacroValue>>, MVKShaderLibrary *> _specializationVariants MVK_GUARDED_BY(_specializationLock);
	std::set<std::string> _specializedFunctionKeys MVK_GUARDED_BY(_specializationLock);
	static constexpr size_t kMaxCachedSpecializedFunctions = 64;
	std::unordered_map<std::string, id<MTLFunction>> _cachedSpecializedFunctions MVK_GUARDED_BY(_specializationLock);
	/**
	 * Shared across MVKShaderLibrary clones of the same retained id<MTLLibrary> so only the
	 * first specialization hydrates Metal's per-library specialization/FSCache state while
	 * subsequent clones and specializations run lock-free.
	 */
	std::shared_ptr<MVKShaderLibraryHydrationGate> _hydrationGate;
	std::atomic<uint32_t> _directWorkgroupSizeX{0};
	std::atomic<uint32_t> _directWorkgroupSizeY{0};
	std::atomic<uint32_t> _directWorkgroupSizeZ{0};
	std::atomic<bool> _hasDirectWorkgroupSize{false};
};


#pragma mark -
#pragma mark MVKShaderLibraryCache

/** Represents a cache of shader libraries for one shader module. */
class MVKShaderLibraryCache : public MVKBaseDeviceObject {

public:

	/** Returns the Vulkan API opaque object controlling this object. */
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _owner ? _owner->getVulkanAPIObject() : (_device ? _device->getVulkanAPIObject() : nullptr); };

	/**
	 * Returns a shader library from the shader conversion configuration sourced from the
	 * shader module, lazily creating the shader library from source code in the shader
	 * module, if needed, and if the pipeline is not configured to fail if a pipeline compile
	 * is required. In that case, the new shader library is not created, and nil is returned.
	 *
	 * If pWasAdded is not nil, this function will set it to true if a new shader library was created,
	 * and to false if an existing shader library was found and returned.
	 */
	MVKShaderLibrary* getShaderLibrary(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
									   MVKShaderModule* shaderModule, MVKPipeline* pipeline,
									   bool* pWasAdded, VkPipelineCreationFeedback* pShaderFeedback,
									   uint64_t startTime = 0,
									   MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
									   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);

	MVKShaderLibraryCache(MVKVulkanAPIDeviceObject* owner) : MVKBaseDeviceObject(owner->getDevice()), _owner(owner) {};

	~MVKShaderLibraryCache() override;

protected:
	friend MVKShaderCacheIterator;
	friend MVKPipelineCache;
	friend MVKShaderModule;

	MVKShaderLibrary* findShaderLibrary(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
										VkPipelineCreationFeedback* pShaderFeedback = nullptr,
										uint64_t startTime = 0);
	MVKShaderLibrary* addShaderLibrary(const mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
									   const mvk::SPIRVToMSLConversionResult& conversionResult,
									   MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
									   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);
	MVKShaderLibrary* addShaderLibrary(const mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
									   const mvk::SPIRVToMSLConversionResultInfo& resultInfo,
									   const MVKCompressor<std::string> compressedMSL,
									   MVKVulkanAPIDeviceObject* compileErrorOwner = nullptr,
									   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);
	MVKShaderLibrary* addShaderLibrary(const mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
									   MVKShaderLibrary* shLib);
	void merge(MVKShaderLibraryCache* other);

	MVKVulkanAPIDeviceObject* _owner;
	MVKSmallVector<std::pair<mvk::SPIRVToMSLConversionConfiguration, MVKShaderLibrary*>> _shaderLibraries;
};


#pragma mark -
#pragma mark MVKShaderModule

typedef struct MVKShaderModuleKey {
	std::size_t codeSize;
	std::size_t codeHash;

	bool operator==(const MVKShaderModuleKey& rhs) const {
		return ((codeSize == rhs.codeSize) && (codeHash == rhs.codeHash));
	}
	MVKShaderModuleKey(std::size_t codeSize, std::size_t codeHash) : codeSize(codeSize), codeHash(codeHash) {}
	MVKShaderModuleKey() :  MVKShaderModuleKey(0, 0) {}
} MVKShaderModuleKey;

/**
 * Hash structure implementation for MVKShaderModuleKey in std namespace,
 * so MVKShaderModuleKey can be used as a key in a std::map and std::unordered_map.
 */
namespace std {
	template <>
	struct hash<MVKShaderModuleKey> {
		std::size_t operator()(const MVKShaderModuleKey& k) const { return k.codeHash; }
	};
}

/**
 * Disposable error/configuration sink for VkPipelineCache deserialization MSL rehydration.
 * Absorbs setConfigurationResult() so a corrupt or incompatible cached MSL entry never
 * poisons MVKPipelineCache::_configurationResult with VK_ERROR_INITIALIZATION_FAILED.
 */
class MVKPipelineCacheLoadCompileSink : public MVKVulkanAPIDeviceObject {

public:
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_DEVICE; }
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_EXT; }
	MVKVulkanAPIObject* getVulkanAPIObject() override { return _device; }
	MVKPipelineCacheLoadCompileSink(MVKDevice* device) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}
};

/**
 * Disposable error/configuration sink for dispatch- or draw-time lazy sampler-reduction
 * shader-library and PSO compilation. Absorbs setConfigurationResult() from MVKShaderLibrary
 * and MVKMetalCompiler while forwarding reportError() to the parent VkInstance/VkDevice, so
 * a lazy-twin compilation failure never mutates a live MVKShaderModule or MVKPipeline.
 */
class MVKSamplerReductionCompileSink : public MVKVulkanAPIDeviceObject {

public:
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_PIPELINE; }
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_EXT; }
	MVKSamplerReductionCompileSink(MVKDevice* device) : MVKVulkanAPIDeviceObject(device) {}

protected:
	void propagateDebugName() override {}
};

/** Per-(set, binding) sampler lowering needs reflected from SPIR-V for a specific entry point. */
struct MVKSamplerLoweringBindingUsage {
	uint32_t descriptorSet = 0;
	uint32_t binding = 0;
	uint8_t loweringMask = 0; /**< MVKSamplerLoweringBits mask (lod-bias and/or reduction). */
};

/** Aggregated sampler lowering needs for one shader module entry point. */
struct MVKSamplerLoweringUsage {
	bool valid = false; /**< False for direct-MSL modules or malformed SPIR-V; callers fall back conservatively. */
	std::vector<MVKSamplerLoweringBindingUsage> bindings;
};

/** Represents a Vulkan shader module. */
class MVKShaderModule : public MVKVulkanAPIDeviceObject {

public:

	/** Returns the Vulkan type of this object. */
	VkObjectType getVkObjectType() override { return VK_OBJECT_TYPE_SHADER_MODULE; }

	/** Returns the debug report object type of this object. */
	VkDebugReportObjectTypeEXT getVkDebugReportObjectType() override { return VK_DEBUG_REPORT_OBJECT_TYPE_SHADER_MODULE_EXT; }

	/**
	 * Returns the Metal shader function, possibly specialized.
	 * If pOutMTLLib is not null, it receives the (unretained) MTLLibrary the function came
	 * from — mesh shader slab dispatch uses it to lazily specialize the mesh slab-companion variant.
	 */
	MVKMTLFunction getMTLFunction(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
								  const VkSpecializationInfo* pSpecializationInfo,
								  MVKPipeline* pipeline,
								  VkPipelineCreationFeedback* pShaderFeedback,
								  id<MTLLibrary>* pOutMTLLib = nullptr,
								  MVKVulkanAPIDeviceObject* compileErrorOwnerOverride = nullptr,
								  MTLFunctionConstantValues** pOutBaseFCValues = nullptr) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Compiles and returns a Metal shader function directly from this module's retained
	 * SPIR-V without consulting or populating _shaderLibraryCache or any VkPipelineCache.
	 * Safe to call concurrently at dispatch/draw time, including concurrently with or after
	 * vkDestroyShaderModule(). If pOutMTLLib is non-null, *pOutMTLLib receives an autoreleased
	 * MTLLibrary reference.
	 */
	MVKMTLFunction getUncachedMTLFunction(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
										  const VkSpecializationInfo* pSpecializationInfo,
										  MVKPipeline* pipeline,
										  id<MTLLibrary>* pOutMTLLib = nullptr,
										  MTLFunctionConstantValues** pOutBaseFCValues = nullptr) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Compiles or fetches a lazy sampler-lowering twin shader function. When `liveCache` is
	 * non-null and still attached to a live VkPipelineCache, populates that cache so subsequent
	 * warm runs hit without reconversion or recompilation; otherwise falls back to uncached
	 * compilation from retained LZFSE-compressed SPIR-V.
	 */
	MVKMTLFunction getTwinMTLFunction(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
									  const VkSpecializationInfo* pSpecializationInfo,
									  const std::shared_ptr<MVKLivePipelineCacheHandle>& liveCache,
									  id<MTLLibrary>* pOutMTLLib = nullptr,
									  MTLFunctionConstantValues** pOutBaseFCValues = nullptr) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/** Convert the SPIR-V to MSL, using the specified shader conversion configuration. */
	bool convert(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
               mvk::SPIRVToMSLConversionResult& conversionResult,
               bool useLocalConverter = false) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Returns an immutable shared snapshot of this module's SPIR-V words in O(1),
	 * decompressing transiently from LZFSE-retained storage when uncompressed SPIR-V
	 * has been trimmed by vkDestroyShaderModule().
	 */
	std::shared_ptr<const std::vector<uint32_t>> getSPIRVSnapshot() MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Returns true if this module's SPIR-V declares CapabilityRayQueryKHR (or if static
	 * inspection is unavailable, e.g. direct MSL). Computed once at creation; immutable thereafter.
	 */
	bool mayUseRayQuery() const { return _mayUseRayQuery; }

	/**
	 * Returns true if this module's SPIR-V declares an OpTypeImage with DimSubpassData.
	 * Computed once at creation; immutable thereafter (lock-free, zero LZFSE decompression).
	 */
	bool hasSubpassInput() const { return _hasSubpassInput; }

	/** Returns true if this module was created directly from precompiled or source MSL. */
	bool hasDirectMSLLibrary() const { return _directMSLLibrary != nullptr; }

	void prepareShaderConfig(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
							 const VkSpecializationInfo* pSpecializationInfo) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Populates pShaderConfig->fixedSpecConstants with canonicalized first-wins scalar
	 * specialization constant values validated against pSpecializationInfo and this module's
	 * SPIR-V declarations. When allDeclaredSpecConstants is true (monolithic/hybrid RT), all
	 * declared 1/2/4-byte scalar SpecIds whose canonical value differs from an unambiguous
	 * SPIR-V default are emitted; otherwise only IO/workgroup-layout SpecIds are emitted.
	 */
	void populateCanonicalFixedSpecConstants(const VkSpecializationInfo* pSpecializationInfo,
											 bool allDeclaredSpecConstants,
											 mvk::SPIRVToMSLConversionConfiguration* pShaderConfig) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	bool checkShaderSubstitute(const mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
							   std::string& outSubstPath) const;

    /** Sets the number of threads in a single compute kernel workgroup, per dimension. */
    void setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z);
    
	/** Returns a key as a means of identifying this shader module in a pipeline cache. */
	MVKShaderModuleKey getKey() { return _key; }

	/**
	 * Reflects static SPIR-V reachability for the given entry point to determine which (set, binding)
	 * samplers require lod-bias and/or reduction lowering. Cached under _accessLock.
	 */
	MVKSamplerLoweringUsage getSamplerLoweringUsage(spv::ExecutionModel execModel,
													const std::string& entryPointName,
													bool texture1DAs2D,
													bool emulateCubeArray) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Retains this shader module for lazy sampler-reduction twin compilation, charging its
	 * LZFSE-compressed SPIR-V size against the per-device 64 MiB cap (U2). Returns false if
	 * the module has no SPIR-V (direct MSL) or if the per-device cap would be exceeded.
	 */
	bool retainForLazySamplerLowering() MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/**
	 * Returns whether this shader module already holds reserved compressed SPIR-V or an active
	 * lazy-sampler-lowering retain count (0 compression, 0 budget mutation).
	 */
	bool hasReservedLazySPIRV() const MVK_EXCLUDES(_compressedSPIRVLock);

	/** Releases a lazy sampler-reduction pipeline's hold on this shader module, refunding the cap when the last lazy pipeline releases. */
	void releaseFromLazySamplerLowering() MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/** Retains this shader module for an RT library pipeline so lazy trimming never discards SPIR-V while the library exists. */
	void retainForLibrary() MVK_EXCLUDES(_compressedSPIRVLock);

	/** Releases an RT library pipeline's hold on this shader module. */
	void releaseFromLibrary() MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	/** Trims uncompressed SPIR-V and cached shader libraries when destroyed by the app while still retained by lazy pipelines. */
	void destroy() override MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);

	MVKShaderModule(MVKDevice* device, const VkShaderModuleCreateInfo* pCreateInfo);

	~MVKShaderModule() override;

protected:
	friend MVKShaderCacheIterator;

	void propagateDebugName() override {}
	std::shared_ptr<const std::vector<uint32_t>> getSPIRVSnapshotLocked() MVK_REQUIRES(_accessLock) MVK_EXCLUDES(_compressedSPIRVLock);
	void trimUncompressedSPIRV() MVK_EXCLUDES(_accessLock);
	std::vector<uint32_t> getIOArraySizeSpecIDs(mvk::SPIRVToMSLConversionConfiguration* pShaderConfig) MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);
	std::vector<MVKSPIRVSpecConstantDesc> getSPIRVSpecConstantDescs() MVK_EXCLUDES(_accessLock, _compressedSPIRVLock);
	static void dumpCachedShaderLibrary(MVKShaderLibrary* mvkLib,
										const mvk::SPIRVToMSLConversionConfiguration* pShaderConfig,
										size_t codeHash);

	MVKSamplerReductionCompileSink _twinCompileSink;
	MVKShaderLibraryCache _shaderLibraryCache;
	MVKShaderLibrary* _directMSLLibrary;
	MVKShaderModuleKey _key;
    std::mutex _accessLock;
	std::shared_ptr<const std::vector<uint32_t>> _spirvSnapshot MVK_GUARDED_BY(_accessLock);
	// SpecIds of spec constants that structurally reshape generated MSL at conversion time (see
	// fixedSpecConstants in SPIRVToMSLConverter.h). Keyed by (entryPointStage, entryPointName) under
	// _accessLock because ExecutionModeLocalSizeId OpSpecConstantOp SpecIds are entry-point-specific.
	struct IOArraySizeSpecIDsCacheEntry {
		spv::ExecutionModel execModel = spv::ExecutionModelMax;
		std::string entryPointName;
		std::vector<uint32_t> specIDs;
	};
	std::vector<IOArraySizeSpecIDsCacheEntry> _ioArraySizeSpecIDsCache MVK_GUARDED_BY(_accessLock);
	struct SamplerLoweringUsageCacheEntry {
		spv::ExecutionModel execModel = spv::ExecutionModelMax;
		std::string entryPointName;
		bool texture1DAs2D = false;
		bool emulateCubeArray = false;
		MVKSamplerLoweringUsage usage;
	};
	std::vector<SamplerLoweringUsageCacheEntry> _samplerLoweringUsageCache MVK_GUARDED_BY(_accessLock);
	MVKShaderLibraryCache _twinShaderLibraryCache MVK_GUARDED_BY(_accessLock);
	uint32_t _twinResolvesInFlight MVK_GUARDED_BY(_accessLock) = 0;
	MVKSmallVector<MVKShaderLibrary*, 8> _deferredTwinDestroyLibs MVK_GUARDED_BY(_accessLock);
	bool _spirvSpecConstantsCached MVK_GUARDED_BY(_accessLock) = false;
	std::vector<MVKSPIRVSpecConstantDesc> _spirvSpecConstants MVK_GUARDED_BY(_accessLock);
	mutable std::mutex _compressedSPIRVLock MVK_ACQUIRED_AFTER(_accessLock);
	MVKCompressor<std::vector<uint8_t>> _compressedSPIRV MVK_GUARDED_BY(_compressedSPIRVLock);
	size_t _reservedSPIRVBytes MVK_GUARDED_BY(_compressedSPIRVLock) = 0;
	uint32_t _lazyPipelineRetainCount MVK_GUARDED_BY(_compressedSPIRVLock) = 0;
	uint32_t _libraryRetainCount MVK_GUARDED_BY(_compressedSPIRVLock) = 0;
	bool _appDestroyed MVK_GUARDED_BY(_compressedSPIRVLock) = false;
	bool _mayUseRayQuery = true;
	bool _hasSubpassInput = false;
};


#pragma mark -
#pragma mark MVKShaderLibraryCompiler

/**
 * Creates a MTLLibrary from source code.
 *
 * Instances of this class are one-shot, and can only be used for a single library compilation.
 */
class MVKShaderLibraryCompiler : public MVKMetalCompiler {

public:

	/**
	 * Returns a new (retained) MTLLibrary object compiled from the MSL source code.
	 *
	 * If the Metal library compiler does not return within MVKConfiguration::metalCompileTimeout
	 * nanoseconds, an error will be generated and logged, and nil will be returned.
	 */
	id<MTLLibrary> newMTLLibrary(NSString* mslSourceCode,
								 const mvk::SPIRVToMSLConversionResultInfo& shaderConversionResults,
								 const std::vector<std::pair<mvk::MSLSpecializationMacroInfo, MVKShaderMacroValue>>& macroDef,
								 MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);


#pragma mark Construction

	MVKShaderLibraryCompiler(MVKVulkanAPIDeviceObject* owner) : MVKMetalCompiler(owner) {
		_compilerType = "Shader library";
		_pPerformanceTracker = &getPerformanceStats().shaderCompilation.mslCompile;
	}

	~MVKShaderLibraryCompiler() override;

protected:
	NSNumber *getMacroValue(const mvk::MSLSpecializationMacroInfo& info, const MVKShaderMacroValue& value);
	bool compileComplete(id<MTLLibrary> mtlLibrary, NSError *error);
	void handleError() override;
	void deferError(MVKDeferredCompileDiagnostics& diag) override;
	std::string formatCompilationLog(MTLCompileOptions*);

	id<MTLLibrary> _mtlLibrary = nil;
};


#pragma mark -
#pragma mark MVKFunctionSpecializer

/**
 * Compiles a specialized MTLFunction.
 *
 * Instances of this class are one-shot, and can only be used for a single function compilation.
 */
class MVKFunctionSpecializer : public MVKMetalCompiler {

public:

	/**
	 * Returns a new (retained) MTLFunction object compiled from the MTLLibrary and specialization constants.
	 *
	 * If the Metal function compiler does not return within MVKConfiguration::metalCompileTimeout
	 * nanoseconds, an error will be generated and logged, and nil will be returned.
	 */
	id<MTLFunction> newMTLFunction(id<MTLLibrary> mtlLibrary, NSString* funcName, MTLFunctionConstantValues* constantValues,
								   MVKDeferredCompileDiagnostics* pDeferredDiag = nullptr);


#pragma mark Construction

	MVKFunctionSpecializer(MVKVulkanAPIDeviceObject* owner) : MVKMetalCompiler(owner) {
		_compilerType = "Function specialization";
		_pPerformanceTracker = &getPerformanceStats().shaderCompilation.functionSpecialization;
	}

	~MVKFunctionSpecializer() override;

protected:
	bool compileComplete(id<MTLFunction> mtlFunction, NSError *error);

	id<MTLFunction> _mtlFunction = nil;
};
