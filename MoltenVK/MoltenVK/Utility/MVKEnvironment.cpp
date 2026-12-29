/*
 * MVKEnvironment.cpp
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
#include "MVKEnvironment.h"
#include "MVKOSExtensions.h"
#include "MVKFoundation.h"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <mutex>

static bool mvkAsciiCaseEquals(const char* a, size_t len, const char* lowerLit) {
	if (strlen(lowerLit) != len) { return false; }
	for (size_t i = 0; i < len; ++i) {
		unsigned char c = (unsigned char)a[i];
		if (c >= 'A' && c <= 'Z') { c = (unsigned char)(c - 'A' + 'a'); }
		if (c != (unsigned char)lowerLit[i]) { return false; }
	}
	return true;
}

static bool mvkIsAsciiSpace(unsigned char c) {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

// Unified boolean env parser shared in semantics with dlss/nvngx_mvk.c.
// Returns 1 and writes 0/1 to *outVal on recognized boolean/numeric strings;
// returns 0 on NULL, empty/whitespace-only, or unrecognized tokens so callers fall through.
static int mvkParseMetalFXEnvBool(const char* s, int* outVal) {
	if (!s) { return 0; }
	const char* start = s;
	while (*start && mvkIsAsciiSpace((unsigned char)*start)) { ++start; }
	const char* end = start + strlen(start);
	while (end > start && mvkIsAsciiSpace((unsigned char)end[-1])) { --end; }
	const size_t len = (size_t)(end - start);
	if (len == 0u) { return 0; }

	if (mvkAsciiCaseEquals(start, len, "0") ||
	    mvkAsciiCaseEquals(start, len, "false") ||
	    mvkAsciiCaseEquals(start, len, "no") ||
	    mvkAsciiCaseEquals(start, len, "off")) {
		*outVal = 0;
		return 1;
	}
	if (mvkAsciiCaseEquals(start, len, "1") ||
	    mvkAsciiCaseEquals(start, len, "true") ||
	    mvkAsciiCaseEquals(start, len, "yes") ||
	    mvkAsciiCaseEquals(start, len, "on")) {
		*outVal = 1;
		return 1;
	}

	char* numEnd = nullptr;
	double d = strtod(start, &numEnd);
	if (numEnd != start) {
		while (numEnd < end && mvkIsAsciiSpace((unsigned char)*numEnd)) { ++numEnd; }
		if (numEnd == end) {
			*outVal = (d != 0.0) ? 1 : 0;
			return 1;
		}
	}
	return 0;
}

// Strict base-10 integer parser for MVK_CONFIG_HDR_METADATA_TONEMAPPING.
// Accepts only trimmed integer tokens in [NEVER (0), ALWAYS (2)] so empty, non-numeric,
// trailing-junk, overflow, or out-of-range env values never silently resolve to NEVER (0).
static bool mvkParseHDRMetadataToneMappingEnv(const char* s, MVKConfigHDRMetadataToneMapping& outVal) {
	if (!s) { return false; }
	const char* start = s;
	while (*start && mvkIsAsciiSpace((unsigned char)*start)) { ++start; }
	if (*start == '\0') { return false; }
	errno = 0;
	char* end = nullptr;
	long val = strtol(start, &end, 10);
	if (end == start || errno == ERANGE) { return false; }
	while (*end && mvkIsAsciiSpace((unsigned char)*end)) { ++end; }
	if (*end != '\0') { return false; }
	if (val < MVK_CONFIG_HDR_METADATA_TONEMAPPING_NEVER || val > MVK_CONFIG_HDR_METADATA_TONEMAPPING_ALWAYS) {
		return false;
	}
	outVal = (MVKConfigHDRMetadataToneMapping)val;
	return true;
}


#pragma mark Support functions

// Return the expected size of MVKConfiguration, based on contents of MVKConfigMembers.def.
static constexpr uint32_t getExpectedMVKConfigurationSize() {
#define MVK_CONFIG_MEMBER(member, mbrType, name)         cfgSize += sizeof(mbrType);
	uint32_t cfgSize = 0;
#include "MVKConfigMembers.def"
	cfgSize += kMVKConfigurationInternalPaddingByteCount;
	return cfgSize;
}

// Return the expected number of string members in MVKConfiguration, based on contents of MVKConfigMembers.def.
static constexpr uint32_t getExpectedMVKConfigurationStringCount() {
#define MVK_CONFIG_MEMBER(member, mbrType, name)
#define MVK_CONFIG_MEMBER_STRING(member, mbrType, name)  strCnt++;
	uint32_t strCnt = 0;
#include "MVKConfigMembers.def"
	return strCnt;
}


#pragma mark Set configuration values

// Expand the shortcut versions, Add the VK_HEADER_VERSION.
static uint32_t expandAPIVersion(uint32_t apiVer) {
	switch (apiVer) {
		case  0:  return VK_API_VERSION_1_0;
		case 10:  return VK_API_VERSION_1_0;
		case 11:  return VK_API_VERSION_1_1;
		case 12:  return VK_API_VERSION_1_2;
		case 13:  return VK_API_VERSION_1_3;
		case 14:  return VK_API_VERSION_1_4;
		default:  return std::min(apiVer, MVK_VULKAN_API_VERSION);
	}
}

// Sets destination config content from the source content, validates content,
// and ensures the content of any string members of MVKConfiguration are copied locally.
void mvkSetConfig(MVKConfiguration& dstMVKConfig, const MVKConfiguration& srcMVKConfig, std::string* stringHolders) {

	dstMVKConfig = srcMVKConfig;

	// Expand the shortcut versions, and add the VK_HEADER_VERSION.
	dstMVKConfig.apiVersionToAdvertise = MVK_VULKAN_API_VERSION_HEADER(expandAPIVersion(dstMVKConfig.apiVersionToAdvertise));

	// Deprecated legacy support for specific case where both legacy semaphoreUseMTLEvent
	// (now aliased to semaphoreSupportStyle) and legacy semaphoreUseMTLFence are explicitly
	// disabled by the app. In this case the app had been using CPU emulation, so use
	// MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_CALLBACK.
	if ( !dstMVKConfig.semaphoreUseMTLEvent && !dstMVKConfig.semaphoreUseMTLFence ) {
		dstMVKConfig.semaphoreSupportStyle = MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_CALLBACK;
	}

	// Clamp timestampPeriodLowPassAlpha between 0.0 and 1.0.
	dstMVKConfig.timestampPeriodLowPassAlpha = mvkClamp(dstMVKConfig.timestampPeriodLowPassAlpha, 0.0f, 1.0f);

	// Only allow useMetalPrivateAPI to be enabled if we were built with support for it.
	dstMVKConfig.useMetalPrivateAPI = dstMVKConfig.useMetalPrivateAPI && MVK_USE_METAL_PRIVATE_API;

	// Only allow metalFXUpscaleEnabled to be enabled on platforms built with MetalFX support.
	dstMVKConfig.metalFXUpscaleEnabled = dstMVKConfig.metalFXUpscaleEnabled && MVK_USE_METALFX;

	// For each string member of the destination MVKConfiguration, store the contents
	// in a std::string, then repoint the member to the contents of the std::string.
#define MVK_CONFIG_MEMBER(member, mbrType, name)
#define MVK_CONFIG_MEMBER_STRING(member, mbrType, name)  \
	if (dstMVKConfig.member) { stringHolders[strIdx] = dstMVKConfig.member; }  \
	dstMVKConfig.member = stringHolders[strIdx++].c_str();

	static_assert(getExpectedMVKConfigurationStringCount() == kMVKConfigurationStringCount, "Each string member in MVKConfiguration needs a separate std::string to hold its content.");
	uint32_t strIdx = 0;
#include "MVKConfigMembers.def"
	assert(strIdx == kMVKConfigurationStringCount);  // Ensure all string members of MVKConfiguration were stored in separate std::strings.
}


#pragma mark Load global configuration from environment variables

std::atomic<bool> _mvkGlobalConfigInitialized{false};
std::atomic<MVKConfigTraceVulkanCalls> _mvkTraceVulkanCalls{MVK_CONFIG_TRACE_VULKAN_CALLS_NONE};
MVKConfiguration _globalMVKConfig;
static std::string _globalMVKConfigStringHolders[kMVKConfigurationStringCount] = {};
static std::once_flag _mvkGlobalConfigInitOnce;
static std::mutex _mvkGlobalConfigMutex;

static void mvkSetGlobalConfigLocked(const MVKConfiguration& srcMVKConfig) {
	mvkSetConfig(_globalMVKConfig, srcMVKConfig, _globalMVKConfigStringHolders);
	_mvkTraceVulkanCalls.store(_globalMVKConfig.traceVulkanCalls, std::memory_order_relaxed);
}

static void mvkInitGlobalConfigFromEnvVars() {
	static_assert(getExpectedMVKConfigurationSize() == sizeof(MVKConfiguration), "MVKConfigMembers.def does not match the members of MVKConfiguration.");

	MVKConfiguration evCfg;

	// the driver ⚠ ONE HOLDER PER STRING MEMBER — NOT ONE SHARED HOLDER.
	// This used to pass a single std::string to every MVK_CONFIG_MEMBER_STRING expansion.
	// mvkGetEnvVarString() returns holder.c_str() AFTER overwriting the holder, so with two
	// or more string variables set, every earlier member ended up pointing at the LAST one's
	// text — and, because reassigning a std::string can reallocate, the earlier pointers
	// could dangle outright rather than merely read wrong.
	//
	// It stayed invisible upstream because upstream sets one string variable. This fork added
	// three more (shaderDumpDir, shaderSubstDir, spoofDeviceName), and .def order puts
	// spoofDeviceName LAST — so on a machine spoofing a device name, MVK_CONFIG_SHADER_SUBST_DIR
	// read back as the spoofed name. The proof sat on disk unexplained for days: the shader
	// substitution's marker files were written into a directory literally named
	// "NVIDIA GeForce RTX 4080" under the game's install.
	//
	// This is the true cause of what this driver recorded as "getMVKConfig is empty under
	// the translation layer". It was never the translation layer, never the
	// environment delivery, and not environment-specific — it reproduces anywhere two string
	// config variables are set at once. The getenv-based instruments those commits switched to
	// still work and are staying, but their stated reason was wrong.
	//
	// mvkSetConfig() below already does this correctly, indexing a holder per member and
	// asserting the count — this path simply did not follow it. Gated by regression
	// "config strings do not alias".
	std::string evStrHolders[kMVKConfigurationStringCount];
	uint32_t evStrIdx = 0;

#define STR(name) #name

#define MVK_CONFIG_MEMBER(member, mbrType, name) \
	evCfg.member = (mbrType)mvkGetEnvVarNumber(STR(MVK_CONFIG_##name), MVK_CONFIG_##name);

#define MVK_CONFIG_MEMBER_STRING(member, mbrType, name) \
	evCfg.member = mvkGetEnvVarString(STR(MVK_CONFIG_##name), evStrHolders[evStrIdx++], MVK_CONFIG_##name);

#include "MVKConfigMembers.def"

	// Same invariant mvkSetConfig() asserts: every string member got its own holder. If a new
	// MVK_CONFIG_MEMBER_STRING is added without bumping kMVKConfigurationStringCount, this
	// catches it here rather than through a member silently reading another's text.
	assert(evStrIdx == kMVKConfigurationStringCount);

	// Unified MetalFX boolean env parsing (precedence: MVK_CONFIG_METALFX_UPSCALE_ENABLED >
	// D3DM_ENABLE_METALFX environment fallback > default). Unconditionally overrides
	// the raw strtod parse from MVKConfigMembers.def so empty strings fall through and tokens like
	// "true"/"false"/"yes"/"no"/"on"/"off" parse identically in MoltenVK and nvngx_mvk.
	{
		std::string mfxEnvStr;
		int parsedVal = 0;
		if (mvkGetEnvVar("MVK_CONFIG_METALFX_UPSCALE_ENABLED", mfxEnvStr) &&
		    mvkParseMetalFXEnvBool(mfxEnvStr.c_str(), &parsedVal)) {
			evCfg.metalFXUpscaleEnabled = parsedVal ? VK_TRUE : VK_FALSE;
		} else if (mvkGetEnvVar("D3DM_ENABLE_METALFX", mfxEnvStr) &&
		           mvkParseMetalFXEnvBool(mfxEnvStr.c_str(), &parsedVal)) {
			evCfg.metalFXUpscaleEnabled = parsedVal ? VK_TRUE : VK_FALSE;
		} else {
			evCfg.metalFXUpscaleEnabled = MVK_CONFIG_METALFX_UPSCALE_ENABLED ? VK_TRUE : VK_FALSE;
		}
	}

	// Strict integer env parsing for MVK_CONFIG_HDR_METADATA_TONEMAPPING.
	// Unconditionally overwrites the raw strtod parse from MVKConfigMembers.def so empty,
	// non-numeric, overflow, or out-of-range env strings fall back to the default (SDR_DISPLAY = 1)
	// rather than silently mapping to NEVER (0).
	{
		std::string hdrTmEnvStr;
		MVKConfigHDRMetadataToneMapping parsedMode = MVK_CONFIG_HDR_METADATA_TONEMAPPING;
		if (mvkGetEnvVar("MVK_CONFIG_HDR_METADATA_TONEMAPPING", hdrTmEnvStr) &&
		    mvkParseHDRMetadataToneMappingEnv(hdrTmEnvStr.c_str(), parsedMode)) {
			evCfg.hdrMetadataToneMapping = parsedMode;
		} else {
			evCfg.hdrMetadataToneMapping = MVK_CONFIG_HDR_METADATA_TONEMAPPING;
		}
	}

	// At this point, debugMode has been set by env var MVK_CONFIG_DEBUG.
	// MVK_CONFIG_DEBUG replaced the deprecataed MVK_DEBUG env var, so for 
	// legacy use, if the MVK_DEBUG env var is explicitly set, override debugMode.
	double noEV = -3.1415;		// An unlikely env var value.
	double cvMVKDebug = mvkGetEnvVarNumber("MVK_DEBUG", noEV);
	if (cvMVKDebug != noEV) { evCfg.debugMode = cvMVKDebug; }

	// Deprected legacy VkSemaphore MVK_ALLOW_METAL_FENCES and MVK_ALLOW_METAL_EVENTS config.
	// Legacy MVK_ALLOW_METAL_EVENTS is covered by MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE,
	// but for backwards compatibility, if legacy MVK_ALLOW_METAL_EVENTS is explicitly
	// disabled, disable semaphoreUseMTLEvent (aliased as semaphoreSupportStyle value
	// MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_SINGLE_QUEUE), and let mvkSetGlobalConfig()
	// further process legacy behavior of MVK_ALLOW_METAL_FENCES.
	if ( !mvkGetEnvVarNumber("MVK_CONFIG_ALLOW_METAL_EVENTS", 1.0) ) {
		evCfg.semaphoreUseMTLEvent = (MVKVkSemaphoreSupportStyle)false;		// Disabled. Also semaphoreSupportStyle MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_SINGLE_QUEUE.
	}

	// Deprecated legacy env var MVK_CONFIG_PERFORMANCE_LOGGING_INLINE config. If legacy
	// MVK_CONFIG_PERFORMANCE_LOGGING_INLINE env var was used, and activityPerformanceLoggingStyle
	// was not already set by MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE, set
	// activityPerformanceLoggingStyle to MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_IMMEDIATE.
	bool logPerfInline = mvkGetEnvVarNumber("MVK_CONFIG_PERFORMANCE_LOGGING_INLINE", 0.0);
	if (logPerfInline && evCfg.activityPerformanceLoggingStyle == MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_FRAME_COUNT) {
		evCfg.activityPerformanceLoggingStyle = MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_IMMEDIATE;
	}

	{
		std::lock_guard<std::mutex> lock(_mvkGlobalConfigMutex);
		mvkSetGlobalConfigLocked(evCfg);
	}
	_mvkGlobalConfigInitialized.store(true, std::memory_order_release);
}

// Returns the MoltenVK config, lazily initializing it if necessary.
// We initialize lazily instead of in a library constructor function to
// ensure the NSProcessInfo environment is available when called upon.
[[gnu::noinline]] const MVKConfiguration& mvkGetGlobalConfigSlow() {
	std::call_once(_mvkGlobalConfigInitOnce, mvkInitGlobalConfigFromEnvVars);
	return _globalMVKConfig;
}

// Runtime callers of deprecated vkSetMoltenVKConfigurationMVK must externally synchronize
// with readers of full MVKConfiguration; traceVulkanCalls is mirrored atomically for hot entry points.
void mvkSetGlobalConfig(const MVKConfiguration& srcMVKConfig) {
	std::call_once(_mvkGlobalConfigInitOnce, mvkInitGlobalConfigFromEnvVars);
	std::lock_guard<std::mutex> lock(_mvkGlobalConfigMutex);
	mvkSetGlobalConfigLocked(srcMVKConfig);
}

