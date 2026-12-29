/*
 * MVKEnvironment.h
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

#include "MVKCommonEnvironment.h"
#include "mvk_vulkan.h"
#include "mvk_deprecated_api.h"
#include "MVKLogging.h"
#ifdef __cplusplus
#include <atomic>
#include <string>
#endif


// Expose MoltenVK Apple surface extension functionality
#ifdef VK_USE_PLATFORM_IOS_MVK
#	define vkCreate_PLATFORM_SurfaceMVK			vkCreateIOSSurfaceMVK
#	define Vk_PLATFORM_SurfaceCreateInfoMVK		VkIOSSurfaceCreateInfoMVK
#endif

#ifdef VK_USE_PLATFORM_MACOS_MVK
#	define vkCreate_PLATFORM_SurfaceMVK			vkCreateMacOSSurfaceMVK
#	define Vk_PLATFORM_SurfaceCreateInfoMVK		VkMacOSSurfaceCreateInfoMVK
#endif

/** Standard Vulkan variant. */
#define MVK_VULKAN_VARIANT						0

/** Macro to adjust the specified Vulkan to include the VK_HEADER_VERSION patch value. */
#define MVK_VULKAN_API_VERSION_HEADER(api_ver)	VK_MAKE_API_VERSION(MVK_VULKAN_VARIANT,  \
                                                                    VK_VERSION_MAJOR(api_ver),	\
                                                                    VK_VERSION_MINOR(api_ver),	\
                                                                    VK_HEADER_VERSION)

/** 
 * Macro to adjust the specified Vulkan version to a value that can be compared for conformance 
 * against another Vulkan version. This macro strips the patch value from the specified Vulkan
 * version and replaces it with zero. A Vulkan version is comformant with another version if it
 * has the same or higher major and minor values, regardless of the patch value of each version.
 * In particular, by definition, a Vulkan version is conformant with another Vulkan version that
 * has a larger patch number, as long as it has a same or greater major and minor value.
 */
#define MVK_VULKAN_API_VERSION_CONFORM(api_ver)	VK_MAKE_API_VERSION(MVK_VULKAN_VARIANT,  \
                                                                    VK_VERSION_MAJOR(api_ver),	\
                                                                    VK_VERSION_MINOR(api_ver),	\
                                                                    0)

/** Macro to determine the Vulkan version supported by MoltenVK. */
#define MVK_VULKAN_API_VERSION					MVK_VULKAN_API_VERSION_HEADER(VK_API_VERSION_1_4)

/** the driver driver identity and version strings (preserving MVK_VERSION_STRING for upstream ABI). */
#define YAMVK_VERSION_STRING					"1.0"
#define MVK_DRIVER_NAME							"YamVK"
#define MVK_DRIVER_INFO							YAMVK_VERSION_STRING " (MoltenVK " MVK_STRINGIFY(MVK_VERSION_MAJOR) "." MVK_STRINGIFY(MVK_VERSION_MINOR) "." MVK_STRINGIFY(MVK_VERSION_PATCH) " fork)"
#ifdef __cplusplus
static_assert(sizeof(MVK_DRIVER_NAME) <= VK_MAX_DRIVER_NAME_SIZE, "MVK_DRIVER_NAME exceeds VK_MAX_DRIVER_NAME_SIZE.");
static_assert(sizeof(MVK_DRIVER_INFO) <= VK_MAX_DRIVER_INFO_SIZE, "MVK_DRIVER_INFO exceeds VK_MAX_DRIVER_INFO_SIZE.");
#endif


#pragma mark -
#pragma mark MoltenVK Configuration

#ifdef __cplusplus

/** The number of members of MVKConfiguration that are strings. */
static constexpr uint32_t kMVKConfigurationStringCount = 4;	// +1 for shaderSubstDir (MVK_CONFIG_SHADER_SUBST_DIR)

extern std::atomic<bool> _mvkGlobalConfigInitialized;
extern std::atomic<MVKConfigTraceVulkanCalls> _mvkTraceVulkanCalls;
extern MVKConfiguration _globalMVKConfig;

/** Slow initialization path for getGlobalMVKConfig(). */
const MVKConfiguration& mvkGetGlobalConfigSlow();

/** Global function to access MoltenVK configuration info. */
inline const MVKConfiguration& getGlobalMVKConfig() {
	if (__builtin_expect(_mvkGlobalConfigInitialized.load(std::memory_order_acquire), 1)) {
		return _globalMVKConfig;
	}
	return mvkGetGlobalConfigSlow();
}

/** Atomic read of traceVulkanCalls for the hot Vulkan entry-point wrapper (race-free under runtime vkSetMoltenVKConfigurationMVK). */
inline MVKConfigTraceVulkanCalls mvkGetTraceVulkanCalls() {
	if (__builtin_expect(_mvkGlobalConfigInitialized.load(std::memory_order_acquire), 1)) {
		return _mvkTraceVulkanCalls.load(std::memory_order_relaxed);
	}
	(void)mvkGetGlobalConfigSlow();
	return _mvkTraceVulkanCalls.load(std::memory_order_relaxed);
}

/** Sets the MoltenVK global configuration content. */
void mvkSetGlobalConfig(const MVKConfiguration& srcMVKConfig);

/** 
 * Sets the content from the source config into the destination 
 * config, while using the string object to retain string content.
 */
void mvkSetConfig(MVKConfiguration& dstMVKConfig, const MVKConfiguration& srcMVKConfig, std::string* stringHolders);

#endif

/**
 * Enable debug mode.
 * By default, disabled for Release builds and enabled for Debug builds.
 */
#ifndef MVK_CONFIG_DEBUG
#	define MVK_CONFIG_DEBUG		MVK_DEBUG
#endif

/** Flip the vertex coordinate in shaders. Enabled by default. */
#ifndef MVK_CONFIG_SHADER_CONVERSION_FLIP_VERTEX_Y
#   define MVK_CONFIG_SHADER_CONVERSION_FLIP_VERTEX_Y    1
#endif

/** Process command queue submissions on the same thread on which the submission call was made. */
#ifndef MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS
#   define MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS    1
#endif

/** Fill a Metal command buffer when each Vulkan command buffer is filled. */
#ifndef MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS
#   define MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS    MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS_STYLE_NO_PREFILL
#endif

/**
 * The maximum number of Metal command buffers that can be concurrently
 * active per Vulkan queue. Default is Metal's default value of 64.
 */
#ifndef MVK_CONFIG_MAX_ACTIVE_METAL_COMMAND_BUFFERS_PER_QUEUE
#   define MVK_CONFIG_MAX_ACTIVE_METAL_COMMAND_BUFFERS_PER_QUEUE    64
#endif

/** Support more than 8192 or 32768 occlusion queries per device. Always enabled. */
#ifndef MVK_CONFIG_SUPPORT_LARGE_QUERY_POOLS       // Deprecated
#   define MVK_CONFIG_SUPPORT_LARGE_QUERY_POOLS    1
#endif

/** Present surfaces using a command buffer. Enabled by default. */
#ifndef MVK_CONFIG_PRESENT_WITH_COMMAND_BUFFER
#   define MVK_CONFIG_PRESENT_WITH_COMMAND_BUFFER    1
#endif

/** Use nearest sampling to minify or magnify swapchain images. Enabled by default. Second macro name is deprecated legacy. */
#ifndef MVK_CONFIG_SWAPCHAIN_MIN_MAG_FILTER_USE_NEAREST
#   define MVK_CONFIG_SWAPCHAIN_MIN_MAG_FILTER_USE_NEAREST    1
#endif
#ifndef MVK_CONFIG_SWAPCHAIN_MAG_FILTER_USE_NEAREST
#   define MVK_CONFIG_SWAPCHAIN_MAG_FILTER_USE_NEAREST    MVK_CONFIG_SWAPCHAIN_MIN_MAG_FILTER_USE_NEAREST
#endif

/** The maximum amount of time, in nanoseconds, to wait for a Metal library. Default is infinite. */
#ifndef MVK_CONFIG_METAL_COMPILE_TIMEOUT
#   define MVK_CONFIG_METAL_COMPILE_TIMEOUT    INT64_MAX
#endif

/** Track performance. Disabled by default. */
#ifndef MVK_CONFIG_PERFORMANCE_TRACKING
#   define MVK_CONFIG_PERFORMANCE_TRACKING    0
#endif

/** Log performance once every this number of frames. Default is zero (never). */
#ifndef MVK_CONFIG_PERFORMANCE_LOGGING_FRAME_COUNT
#   define MVK_CONFIG_PERFORMANCE_LOGGING_FRAME_COUNT    0
#endif

/** Activity performance logging style. Default is to log after a configured number of frames. */
#	ifndef MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE
#   	define MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE    MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE_FRAME_COUNT
#	endif
#	ifndef MVK_CONFIG_PERFORMANCE_LOGGING_INLINE	// Deprecated
#   	define MVK_CONFIG_PERFORMANCE_LOGGING_INLINE    0
#	endif

/** Display the MoltenVK logo watermark. Disabled by default. */
#ifndef MVK_CONFIG_DISPLAY_WATERMARK
#   define MVK_CONFIG_DISPLAY_WATERMARK    0
#endif

/** Advertise specialized queue families (GCT, GT, CT, T when MTLEvent semaphores are active). Enabled by default. */
#ifndef MVK_CONFIG_SPECIALIZED_QUEUE_FAMILIES
#   define MVK_CONFIG_SPECIALIZED_QUEUE_FAMILIES    1
#endif

/** If the Vulkan app selects a high-power GPU, force the system to use it. Enabled by default. */
#ifndef MVK_CONFIG_SWITCH_SYSTEM_GPU
#   define MVK_CONFIG_SWITCH_SYSTEM_GPU    1
#endif

/** Obsolete, deprecated, and ignored. */
#ifndef MVK_CONFIG_FULL_IMAGE_VIEW_SWIZZLE
#   define MVK_CONFIG_FULL_IMAGE_VIEW_SWIZZLE    0
#endif

/** Set the fast math Metal Compiler options. By default, set to use fast math as determined by the shader. */
#ifndef MVK_CONFIG_FAST_MATH_ENABLED
#   define MVK_CONFIG_FAST_MATH_ENABLED    MVK_CONFIG_FAST_MATH_ON_DEMAND
#endif

/** Set the logging level: */
#ifndef MVK_CONFIG_LOG_LEVEL
#   define MVK_CONFIG_LOG_LEVEL    MVK_CONFIG_LOG_LEVEL_INFO
#endif

/** Set the Vulkan call logging level. */
#ifndef MVK_CONFIG_TRACE_VULKAN_CALLS
#   define MVK_CONFIG_TRACE_VULKAN_CALLS    MVK_CONFIG_TRACE_VULKAN_CALLS_NONE
#endif

/**
 * The index of the queue family whose presentation submissions will
 * be used as the default GPU Capture Scope during debugging in Xcode.
 */
#ifndef MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX
#   define MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX    0
#endif

/**
 * The index of the queue, within the queue family identified by the
 * MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX setting, whose presentation
 * submissions will be used as the default GPU Capture Scope during debugging in Xcode.
 */
#ifndef MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_INDEX
#   define MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_INDEX    0
#endif

/**
 * The scope under which to automatically run a GPU capture within Xcode, without the
 * developer having to trigger it manually via the Xcode UI. This is useful when trying
 * to capture a one-shot trace, such as when running a Vulkan CTS test case.
 */
#ifndef MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE
#   define MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE    	MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE_NONE
#endif

/**
 * The file to capture automatic GPU traces to, instead of capturing to Xcode. This is
 * useful when trying to capture a one-shot trace, but the program cannot be run under
 * Xcode's control. Tilde paths may be used to place the trace document in a user's home
 * directory. This functionality requires macOS 10.15 or iOS 13. If left blank, automatic
 * traces will be captured to Xcode.
 */
#ifndef MVK_CONFIG_AUTO_GPU_CAPTURE_OUTPUT_FILE
#	define MVK_CONFIG_AUTO_GPU_CAPTURE_OUTPUT_FILE	""
#endif

/** Force the use of a low-power GPU if it exists. Disabled by default. */
#ifndef MVK_CONFIG_FORCE_LOW_POWER_GPU
#   define MVK_CONFIG_FORCE_LOW_POWER_GPU    0
#endif

/**
 * Determines the style used to implement Vulkan semaphore (VkSemaphore) functionality in Metal.
 * By default, use Metal events, if availalble, on most platforms.
 */
#ifndef MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE
#   define MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE    MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_METAL_EVENTS_WHERE_SAFE
#endif
#ifndef MVK_CONFIG_ALLOW_METAL_EVENTS
#   define MVK_CONFIG_ALLOW_METAL_EVENTS    1
#endif
#ifndef MVK_ALLOW_METAL_EVENTS				// Deprecated
#   define MVK_ALLOW_METAL_EVENTS    		MVK_CONFIG_ALLOW_METAL_EVENTS
#endif
#ifndef MVK_CONFIG_ALLOW_METAL_FENCES
#   define MVK_CONFIG_ALLOW_METAL_FENCES    1
#endif
#ifndef MVK_ALLOW_METAL_FENCES				// Deprecated
#   define MVK_ALLOW_METAL_FENCES    		MVK_CONFIG_ALLOW_METAL_FENCES
#endif

/** Substitute Metal 2D textures for Vulkan 1D images. Enabled by default. */
#ifndef MVK_CONFIG_TEXTURE_1D_AS_2D
#   define MVK_CONFIG_TEXTURE_1D_AS_2D    1
#endif

/** Obsolete, deprecated, and ignored. */
#ifndef MVK_CONFIG_PREALLOCATE_DESCRIPTORS
#   define MVK_CONFIG_PREALLOCATE_DESCRIPTORS    1
#endif

/** Use pooling for command resources in a VkCommandPool. Enabled by default. */
#ifndef MVK_CONFIG_USE_COMMAND_POOLING
#  	define MVK_CONFIG_USE_COMMAND_POOLING    1
#endif

/**
 * Use MTLHeap when allocating MTLBuffers and MTLTextures.
 * Enabled by default where safe to use MTLHeap on the platform.
 */
#ifndef MVK_CONFIG_USE_MTLHEAP
#  	define MVK_CONFIG_USE_MTLHEAP    MVK_CONFIG_USE_MTLHEAP_WHERE_SAFE
#endif

/** The Vulkan API version to advertise. Defaults to MVK_VULKAN_API_VERSION. */
#ifndef MVK_CONFIG_API_VERSION_TO_ADVERTISE
#  	define MVK_CONFIG_API_VERSION_TO_ADVERTISE    MVK_VULKAN_API_VERSION
#endif

/** Advertise supported extensions. Defaults to all. */
#ifndef MVK_CONFIG_ADVERTISE_EXTENSIONS
#  	define MVK_CONFIG_ADVERTISE_EXTENSIONS    MVK_CONFIG_ADVERTISE_EXTENSIONS_ALL
#endif

/** Resume MVKDevice VK_ERROR_DEVICE_LOST errors that do not cause MVKPhysicalDevice errors. Disabled by default. */
#ifndef MVK_CONFIG_RESUME_LOST_DEVICE
#   define MVK_CONFIG_RESUME_LOST_DEVICE    0
#endif

/** Support Metal argument buffers. Enabled by default. */
#ifndef MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS
#   define MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS    1
#endif

/** Compress MSL shader source code in a pipeline cache. Defaults to no compression. */
#ifndef MVK_CONFIG_SHADER_COMPRESSION_ALGORITHM
#  	define MVK_CONFIG_SHADER_COMPRESSION_ALGORITHM    MVK_CONFIG_COMPRESSION_ALGORITHM_NONE
#endif

/**
 * Maximize the concurrent executing compilation tasks.
 * This functionality requires macOS 13.3. Disabled by default,
 * except in Apple-silicon-only builds, where the OS floor guarantees it.
 */
#ifndef MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION
#  	define MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION    MVK_APPLE_SILICON_ONLY
#endif

/**
 * The alpha value of a lowpass filter tracking VkPhysicalDeviceLimits::timestampPeriod.
 * This can be set to a float between 0.0 and 1.0.
 */
#ifndef MVK_CONFIG_TIMESTAMP_PERIOD_LOWPASS_ALPHA
#  	define MVK_CONFIG_TIMESTAMP_PERIOD_LOWPASS_ALPHA    1.0
#endif

/**
 * Enable the use of Metal private interfaces, also known as "Service Provider Interfaces" (SPIs),
 * to support Vulkan features. Enabled by default if support is included.
 */
#ifndef MVK_CONFIG_USE_METAL_PRIVATE_API
#	define MVK_CONFIG_USE_METAL_PRIVATE_API MVK_USE_METAL_PRIVATE_API
#endif

/** If set, MVK will dump spirv input, translated msl, and pipelines into the given directory. */
#ifndef MVK_CONFIG_SHADER_DUMP_DIR
#   define MVK_CONFIG_SHADER_DUMP_DIR ""
#endif

/**
 * If set, MVK will replace the MSL it generated for a shader with the contents of
 * <dir>/shader<stage>-<codeHash>.metal when that file exists — the SAME name
 * MVK_CONFIG_SHADER_DUMP_DIR writes, so dump/edit/substitute is a trivial round trip.
 * Intended for repairing a defective shader shipped inside an application. See
 * MVKShaderModule:convert and internal architecture.
 */
#ifndef MVK_CONFIG_SHADER_SUBST_DIR
#   define MVK_CONFIG_SHADER_SUBST_DIR ""
#endif

/**
 * Enable logging estimated GLSL code during shader conversion.
 * Disabled by default.
 */
#ifndef MVK_CONFIG_SHADER_LOG_ESTIMATED_GLSL
#	define MVK_CONFIG_SHADER_LOG_ESTIMATED_GLSL		0
#endif

/*
 * If set, MVK will treat all resources as if they had `MVK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` set.
 * This is mainly for getting more CTS coverage of the live resource tracking system,
 * but it can also be used as a debug tool if MVK is crashing trying to bind destroyed resources.
 * If setting this helps your application, your application is probably violating the Vulkan spec.
 */
#ifndef MVK_CONFIG_LIVE_CHECK_ALL_RESOURCES
#   define MVK_CONFIG_LIVE_CHECK_ALL_RESOURCES 0
#endif

/**
 * Advertise and enable VK_KHR_ray_tracing_pipeline on devices that support acceleration
 * structures. Enabled by default: all RP0-RP5 milestones
 * are green (recursion depth 4, callable/any-hit/intersection stages, direct + both
 * indirect trace paths). Disable to hide the extension.
 */
#ifndef MVK_CONFIG_ENABLE_RAY_TRACING_PIPELINE
#   define MVK_CONFIG_ENABLE_RAY_TRACING_PIPELINE 1
#endif

/**
 * Override the vendorID, deviceID and driverVersion reported through
 * vkGetPhysicalDeviceProperties() and vkGetPhysicalDeviceProperties2().
 *
 * These exist for apps that gate startup on a GPU vendor allowlist and reject
 * Apple's vendorID (0x106b) outright — some Vulkan launchers are
 * the motivating case; it recognizes only NVIDIA, AMD and Intel, and applies a
 * per-vendor driverVersion floor on top, so vendor and version must be set
 * together to clear the check. This is the same escape hatch DXVK exposes as
 * customVendorId/customDeviceId.
 *
 * A value of 0 (the default) means "report the real value". These affect ONLY
 * what is reported to the application: MoltenVK's own vendor-dependent
 * behaviour keys off the real IDs in _properties and is deliberately left
 * untouched, so spoofing cannot change how anything is rendered.
 *
 * Note that the pipeline cache UUID is also derived from the real vendorID and
 * is likewise unaffected, so caches stay valid across a change of these values.
 */
#ifndef MVK_CONFIG_SPOOF_VENDOR_ID
#   define MVK_CONFIG_SPOOF_VENDOR_ID 0
#endif
#ifndef MVK_CONFIG_SPOOF_DEVICE_ID
#   define MVK_CONFIG_SPOOF_DEVICE_ID 0
#endif
#ifndef MVK_CONFIG_SPOOF_DRIVER_VERSION
#   define MVK_CONFIG_SPOOF_DRIVER_VERSION 0
#endif

/**
 * Report VkPhysicalDeviceIDProperties::deviceLUIDValid as VK_FALSE.
 *
 * MoltenVK derives deviceLUID from the Metal registryID, which is meaningful
 * only on macOS. Under Wine/external loader an app that maps its Vulkan device onto a
 * DXGI adapter by comparing LUIDs will never find a match, and may then conclude
 * the device has no attached display. Headless and virtualized setups are the motivating
 * case: it creates a Vulkan 1.0 instance with just
 * VK_KHR_external_memory_capabilities and VK_KHR_get_physical_device_properties2
 * — a LUID query — and dies with "No valid monitors found".
 *
 * Reporting the LUID as invalid is legal (the spec makes deviceLUID meaningful
 * only when deviceLUIDValid is set) and pushes such apps onto their fallback
 * path. Disabled by default; enable only for apps that need it.
 */
#ifndef MVK_CONFIG_SUPPRESS_DEVICE_LUID
#   define MVK_CONFIG_SUPPRESS_DEVICE_LUID 0
#endif

/**
 * Advertise VkPhysicalDeviceFeatures::depthBounds even where Metal cannot perform
 * the depth bounds test, in which case the test is silently skipped.
 *
 * Metal exposes -[MTLRenderCommandEncoder setDepthTestMinBound:maxBound:] from
 * macOS 26, but it only FUNCTIONS on Apple10 (M4) and later. On Apple9 GPUs,
 * -respondsToSelector: returns YES, and calling it then traps with SIGTRAP —
 * so a respondsToSelector check is not a safe guard, and _metalFeatures.depthBoundsTest
 * must stay gated on the GPU family.
 *
 * Games that require the feature at vkCreateDevice time otherwise fail outright
 * with VK_ERROR_FEATURE_NOT_PRESENT — older Vulkan renderers are the
 * motivating case. Depth bounds is normally a culling optimization, so skipping
 * it lets MORE fragments through than intended: expect correct-but-slower output
 * in the common case, and possible artifacts where an app relies on it to mask.
 * Disabled by default; this trades conformance for making such apps launch.
 */
#ifndef MVK_CONFIG_FORCE_DEPTH_BOUNDS
#   define MVK_CONFIG_FORCE_DEPTH_BOUNDS 0
#endif

/**
 * Override VkPhysicalDeviceSubgroupProperties::supportedStages with this bitmask.
 * Metal exposes SIMD-group functions only in fragment and kernel functions, so MoltenVK
 * reports FRAGMENT|COMPUTE (plus TESSELLATION_CONTROL, which it runs as a kernel), while a
 * desktop GPU reports every stage. Apps that demand subgroup ops in e.g. the vertex stage
 * may refuse the device. Set to a VkShaderStageFlags value (0x3f = all six core stages).
 * WARNING: this claims capability Metal cannot deliver — shaders using subgroup ops in the
 * extra stages may fail to compile. Diagnostic/compatibility use only. 0 = report the truth.
 */
#ifndef MVK_CONFIG_SPOOF_SUBGROUP_STAGES
#   define MVK_CONFIG_SPOOF_SUBGROUP_STAGES 0
#endif

/**
 * Override VkPhysicalDeviceDriverProperties::driverID (and the Vulkan 1.2 properties copy).
 * MoltenVK reports VK_DRIVER_ID_MOLTENVK (14); apps that switch on a known driverID may not
 * recognise it. E.g. 1 = VK_DRIVER_ID_AMD_PROPRIETARY. 0 = report the real value.
 */
#ifndef MVK_CONFIG_SPOOF_DRIVER_ID
#   define MVK_CONFIG_SPOOF_DRIVER_ID 0
#endif
#ifndef MVK_CONFIG_SPOOF_DEVICE_NAME
#   define MVK_CONFIG_SPOOF_DEVICE_NAME ""
#endif

/**
 * Disables the pipeline cache's MTLBinaryArchive use (both the general and the RT
 * scheduler archive). PSOs then compile without archive attach/serialize.
 *
 * This exists for Metal Frame Capture: Apple's capture tooling REFUSES to start a
 * capture on a mesh-shader workload that uses binary archives ("Capturing Mesh
 * Shaders with Binary Archives is not supported"), which otherwise makes the GS->mesh
 * and mesh_shader paths uncapturable. Costs cold-start pipeline compile time, so it
 * is a diagnostic knob, not a shipping default.
 */
#ifndef MVK_CONFIG_DISABLE_BINARY_ARCHIVES
#   define MVK_CONFIG_DISABLE_BINARY_ARCHIVES 0
#endif

/**
 * Makes vkCmdDraw{,Indexed}IndirectCount ignore the app's GPU-side count buffer and
 * always issue maxDrawCount draws.
 *
 * Diagnostic sledgehammer for "objects sporadically disappear": when an engine culls
 * on the GPU by lowering that count, forcing the maximum makes the dropped draws
 * reappear, which localises the loss to the count buffer (i.e. to the engine's culling
 * output) rather than to anything the driver does afterwards. Draws past the real count
 * read whatever is in the argument buffer, so expect stale or garbage geometry — this is
 * for A/B diagnosis, never for play.
 */
#ifndef MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT
#   define MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT 0
#endif

/**
 * When an app requests a physical-device feature that is not available, vkCreateDevice()
 * normally fails with VK_ERROR_FEATURE_NOT_PRESENT. The unsupported features are ALREADY
 * masked off the enabled set either way (enabled = requested && available), so the error
 * is the ONLY difference — the device an app would get is identical. Setting this knob
 * downgrades the per-feature error to a logged warning, for apps that request
 * a fixed feature set without checking availability and would otherwise refuse to start.
 * The app may then hit the missing features at runtime; this trades strict conformance
 * for launchability. Disabled by default.
 */
#ifndef MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES
#   define MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES 0
#endif

/**
 * Emulate sparse buffer binding by making every sparse-flagged buffer fully resident.
 * Metal has no sparse-buffer API, so this is an emulation of the common engine usage,
 * not a faithful implementation: the buffer's full-size backing is allocated at
 * vkCreateBuffer() time (so vkGetBufferDeviceAddress() is valid immediately — some engines
 * reads it before binding anything), and vkQueueBindSparse() becomes a signalling no-op
 * that ignores the requested binds — page data must reach the buffer through GPU work
 * (copies/dispatches), which is how the measured engines write it. Host-mapped chunk
 * memory is NOT redirected into the backing store; an engine that writes pages through
 * vkMapMemory() of the bound chunks will not see those writes land.
 * The sparseBinding/sparseResidencyBuffer FEATURES stay unadvertised either way — this
 * knob exists for apps that ignore the feature bits and create sparse buffers anyway
 * (pair it with MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES). Costs full residency per
 * sparse buffer. Disabled by default. See internal architecture.
 */
#ifndef MVK_CONFIG_EMULATE_SPARSE_BINDING
#   define MVK_CONFIG_EMULATE_SPARSE_BINDING 0
#endif

/**
 * emulate shaderBufferInt64Atomics through a device-owned 32-bit-CAS
 * lock table with elected-lane SIMD serialization (internal architecture;
 * initial design validation).
 * Permanent opt-in exception (default 0, explicit opt-in): on Apple Silicon AGX,
 * heavy multi-atomic contention (e.g. dEQP-VK.memory_model.message_passing.ext.u64.*) can
 * trigger CAS-spinlock convoys, CDM Kill timeouts, and WindowServer watchdog resets, while
 * Metal 4.1 still lacks native 64-bit load/store/exchange/add/CAS. When opted in (1),
 * advertises VK_KHR_shader_atomic_int64 and shaderBufferInt64Atomics on Apple7+ (Xcode 16+)
 * and allocates the lock table / lowers 64-bit buffer atomics only on VkDevices that enable
 * shaderBufferInt64Atomics; non-atomic64 devices pay 0 bytes (no lock table, no residency
 * set) and preserve native Apple9+ void-u64 atomicMin/atomicMax.
 */
#ifndef MVK_CONFIG_EMULATE_INT64_ATOMICS
#   define MVK_CONFIG_EMULATE_INT64_ATOMICS 0
#endif

/**
 * present swapchain drawables via [MTLCommandBuffer presentDrawable:] so
 * the drawable can latch only after its present command buffer (the encoded semaphore
 * waits) completes. The upstream scheduled-handler pattern ([MTLDrawable present] at
 * schedule time, Apple's performance recommendation) lets the glass latch an
 * UNFINISHED drawable under load — measured live in heavy workloads: 8/5,755 displayed
 * presents latched before their content was done, worst -853 ms
 * (measured live); strict measured 0/6,663
 * with a +15.4 ms floor and no observed glass-delay cost. Presents carrying a
 * VK_GOOGLE_display_timing desired time still use the handler path (presentAtTime
 * requires it). Enabled by default in this driver; MVK_CONFIG_PRESENT_STRICT=0 restores
 * the upstream pattern.
 */
#ifndef MVK_CONFIG_PRESENT_STRICT
#   define MVK_CONFIG_PRESENT_STRICT 1
#endif

/**
 * under strict present, register the drawable with CoreAnimation from the
 * present command buffer's COMPLETED handler ([MTLDrawable present]) instead of encoding
 * [MTLCommandBuffer presentDrawable:]. Both of the older paths hand the drawable to CA
 * when the present CB is SCHEDULED — measured at ~74 ms before the fence the flip is
 * (correctly, under MVK_CONFIG_PRESENT_STRICT) deferred to. During that window the
 * compositor may composite the window from the surface's pre-render memory and flip that
 * sample on time: the right surface at the right time carrying the PREVIOUS tenancy's
 * content, which presents to the player as the frame jumping backwards. CA cannot snapshot
 * a surface it has not been told about, so registering after completion closes the window.
 * Measured live in heavy workloads over four 180 s windows, two per arm
 * the storm-class band fell from 8.6 % / 13.1 %
 * of content transitions to 0.0 % / 0.0 %, and the scene-independent stale-memory marker
 * rate from 0.0432 to 0.0003 per frame (144x). A CPU readback of the drawable's own memory
 * in that same handler showed the render HAD landed on 196/196 and 308/309 of the control
 * arm's stale presents, so this is a compositor sampling window and not a missing fence.
 * Cost: present-CB-completion to glass grows ~5 ms (15.7 -> 20.5 ms median), no systematic
 * frame-rate loss, and the worst inter-flip hitch improved (1300 -> 100/525 ms); the
 * [present] call itself blocks ~8 ms when made from a Metal completion thread, and the
 * fence signal is behind it.
 *
 * REQUIRES MVK_CONFIG_PRESENT_STRICT: the legacy path presents from the scheduled handler
 * and ignores this knob entirely, so with MVK_CONFIG_PRESENT_STRICT=0 this is a no-op by
 * construction. Enabled by default in this driver; MVK_CONFIG_PRESENT_LATE=0 restores the
 * strict-only path (encoded presentDrawable:, the profiling flip fence without the profiling
 * registration fix) and is the control arm for present-path A/Bs.
 */
#ifndef MVK_CONFIG_PRESENT_LATE
#   define MVK_CONFIG_PRESENT_LATE 1
#endif

/**
 * give a 2-image swapchain that can present IMMEDIATE a third
 * CAMetalLayer drawable (maximumDrawableCount 3 instead of imageCount). Under
 * strict present the drawable latches only at present-CB completion, so with a
 * 2-deep layer pool the next nextDrawable blocks until the PREVIOUS frame is
 * replaced on glass — the frame loop serializes against compositor pickup.
 * Measured live in heavy workloads (profiling video, earlier): VSYNC "off" = IMMEDIATE
 * + minImageCount 2, static settings menu at 10-12 fps / 74-85 ms while triple
 * buffering runs ~35 fps. The spare drawable restores pipelining; VkImage count
 * (the app-visible surface) is unchanged. FIFO-only swapchains keep pool ==
 * imageCount: FIFO acquire-throttling is app-visible pacing behavior and profiling/
 * T5 parity was measured on it. MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK=0 restores
 * pool == imageCount everywhere (the in-game A/B control).
 */
#ifndef MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK
#   define MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK 1
#endif

/**
 * in Metal-argument-buffer + residency-set mode, let an eligible
 * outside-renderpass pipeline barrier be encoded INTO the live compute encoder
 * (memoryBarrierWithScope:) instead of ending that encoder and routing ordering
 * through the cross-encoder MTLFence slot matrix. Ordering for anything that is
 * not a later dispatch in the same encoder is preserved by synthesizing the
 * matrix setBarrier() when the encoder does eventually close — Metal allows only
 * one open encoder per command buffer, so every other consumer necessarily
 * passes through that close.
 *
 * Motivation: high-throughput GPU-driven
 * dispatch->barrier->dispatch chains become ~350 compute encoders per frame with
 * an 8 us median occupancy, a ~490-encoder main command buffer, ~1,750
 * waitForFence: calls per frame at encoder opens, and a 64-slot barrier fence
 * pool that wraps ~5x per frame.
 *
 * Eligibility is deliberately narrow ( consolidation predicates): compute-only source
 * stages, no image barriers, no host destinations, no diagnostic encoder
 * serialization, and no Compute encoder closed since the submission's last Compute barrier.
 * MVK_DEBUG_BARRIER_STATS=1 logs the per-command-buffer eligibility histogram.
 *
 * Default ON previously (design): the in-game A/B measured 1.31x fewer
 * compute-encoder opens per frame (471 -> 382 p50, ~590 waitForFence: removed,
 * the 568-encoder streaming CBs collapsed to <= 76), the
 * 15,383-case both-knob CTS sweep was verdict-identical outside the documented
 * memory_model race family, and the knob-ON gameplay leg showed no vanish-family
 * signature. MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS=0 restores the legacy
 * split-per-barrier path (the A/B control).
 */
#ifndef MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS
#   define MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS 1
#endif

/**
 * open the Metal compute encoders that carry APP dispatches
 * (kMVKCommandUseDispatch: vkCmdDispatch*, vkCmdTraceRays*) as MTLDispatchTypeConcurrent
 * instead of MTLDispatchTypeSerial, so barrier-free dispatches recorded back to back may
 * overlap on the GPU exactly as Vulkan allows. Every MoltenVK-internal compute use
 * (indirect-draw conversion, tessellation stages, transfers via compute, query copies,
 * acceleration-structure work) stays serial. Ordering between app dispatches then comes only
 * from the app's barriers: a consolidated in-encoder vkCmdPipelineBarrier is encoded as
 * memoryBarrierWithScope: Buffers|Textures, and every other barrier ends the encoder and
 * routes through the MTLFence matrix. The driver's own producer->consumer pairs inside such
 * an encoder (the indirect ray-tracing launch-size conversion, the MVK_PRODUCER_OBS_FILE
 * sampler) carry their own memoryBarrierWithScope:.
 *
 * Applies ONLY on Apple GPUs (Metal MTLGPUFamilyApple1 support, never the reported or spoofed
 * Vulkan identity) and only while barriers use the fence matrix (a residency set), because only
 * then does vkCmdPipelineBarrier order compute at all. Never on AMD or Intel: upstream's
 * concurrent-compute change (PR #2431) broke compute on AMD RX 6000 and was reverted.
 *
 * Risk: an app that omits a barrier Vulkan requires between dependent dispatches can race.
 * Desktop drivers overlap barrier-free dispatches too, so that is an app bug, not a spec gap.
 * MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH=0 restores serial dispatch (the A/B control and the
 * escape).
 *
 * Measured record (notes): "earlier, afternoon — CONCURRENT
 * compute dispatch as a scratch prototype", "earlier, night — the TITLE A/B of concurrent
 * compute dispatch" and "earlier, midnight — contrarian review of the concurrent-compute
 * prototype and of this session's claims".
 *
 * Enabled by default.
 */
#ifndef MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH
#   define MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH 1
#endif

/**
 * extend compute-barrier consolidation to barriers whose source stages are
 * NOT strictly the Compute bucket — predicate predicate (the "mid-encoder wait"
 * extension). This predicate exists because an in-encoder `memoryBarrierWithScope:` can only order
 * producers living in THIS encoder, so a Vertex/Fragment/Copy/AS source — naming work in
 * some earlier encoder — forced the split. The extension keeps the encoder open and
 * encodes, into it, exactly the fence waits the freshly-opened encoder would have taken:
 * `waitForFence:` on each non-Compute source stage's CURRENT update slot, which is what
 * `setBarrier` would have written into `wait[Compute][stage]` a moment later. Under
 * MTLDispatchTypeSerial the wait orders every dispatch encoded after it, and the pending
 * masks still synthesize the full `setBarrier` when the encoder finally closes, so
 * consumers in other encoders are ordered exactly as before.
 *
 * Barrier telemetry indicates compute-only source eligibility is the
 * dominant blocker at 60.7% of all barriers, and 45,318 barriers — 20.4% of the whole
 * ineligible population (combo 0x10). Their source masks are
 * Vertex|Fragment|Compute (41,002), Vertex|Fragment|Compute|Copy (2,158) and
 * Compute|AccelStruct (2,158).
 *
 * Disabled by default: experimental opt-in, and the split it removes
 * is load-bearing for ordering. Promote only on a measured leg plus a CTS sweep, the way
 * MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS was previously.
 */
#ifndef MVK_CONFIG_CONSOLIDATE_XSTAGE_BARRIERS
#   define MVK_CONFIG_CONSOLIDATE_XSTAGE_BARRIERS 0
#endif

/**
 * attach MTLCommandBufferErrorOptionEncoderExecutionStatus to every
 * MTLCommandBuffer so a GPU execution fault reports which encoder faulted (the
 * existing per-encoder walk in MVKQueue::handleMTLCommandBufferError). The same
 * attribution rides on MVK_CONFIG_DEBUG, but debug mode wedges some titles (some titles:
 * Bink startup waits); this knob is JUST the fault attribution.
 * Disabled by default.
 */
#ifndef MVK_CONFIG_CB_ERROR_ATTRIBUTION
#   define MVK_CONFIG_CB_ERROR_ATTRIBUTION 0
#endif

/**
 * create every queue MTLCommandBuffer with retained references,
 * not just present CBs (upstream retains those for exactly this ghost —
 * "objects destroyed too early ... could not determine which objects").
 * Diagnostic/mitigation for execution-time Invalid Resource faults whose
 * object dies between commit and GPU execution: Metal then keeps every
 * referenced object alive for the CB's lifetime, at some CPU retain/release
 * cost per encoded object.
 * Disabled by default.
 */
#ifndef MVK_CONFIG_RETAIN_CB_REFERENCES
#   define MVK_CONFIG_RETAIN_CB_REFERENCES 0
#endif

/**
 * attribution-only measurement mode. Each vkCmdTraceRays
 * takes its OWN compute encoder, labeled "vkCmdTraceRays", so Instruments-level
 * GPU timelines (which bucket by encoder label and do NOT record compute debug
 * groups) can split the dispatch bucket between RT traversal and ordinary compute.
 * Costs extra encoder begin/end pairs per trace, so numbers taken with it carry
 * that overhead; attribution SHARES remain valid.
 * Disabled by default.
 */
#ifndef MVK_CONFIG_RT_DISPATCH_ENCODER_SPLIT
#   define MVK_CONFIG_RT_DISPATCH_ENCODER_SPLIT 0
#endif

/**
 * diagnostic sync sledgehammer. Every Metal encoder waits on a single
 * dedicated MTLFence at begin and updates it at end, forcing strict encoder-order
 * execution within and across command buffers on the queue. In argument-buffer +
 * residency-set mode, cross-encoder ordering normally rests entirely on the barrier
 * fence matrix (device-address access is invisible to Metal hazard tracking), so if a
 * timing-dependent rendering artifact vanishes under this knob, some producer→consumer
 * edge is missing from that matrix. Costs all encoder overlap; measurement only.
 * Disabled by default.
 */
#ifndef MVK_CONFIG_FORCE_ENCODER_SERIALIZATION
#   define MVK_CONFIG_FORCE_ENCODER_SERIALIZATION 0
#endif

/**
 * Controls shader emulation of VK_EXT_sampler_filter_minmax / Vulkan 1.2 samplerFilterMinmax:
 *   - MVK_CONFIG_SAMPLER_EMULATION_NEVER (0): Never emulate sampler reduction in shaders.
 *   - MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED (1, default): Emulate sampler reduction in
 *     shaders on Apple GPUs that lack native Metal sampler reduction support, when Metal 3 argument
 *     buffers or discrete descriptor sets, native texture swizzle, texture1DAs2D, and non-prefilled
 *     command buffers are active.
 *   - MVK_CONFIG_SAMPLER_EMULATION_ALWAYS (2): Always emulate sampler reduction in shaders when
 *     those channel prerequisites are met, even on GPUs with native Metal support.
 * Out-of-range values are treated as MVK_CONFIG_SAMPLER_EMULATION_NEVER.
 */
#ifndef MVK_CONFIG_EMULATE_SAMPLER_REDUCTION
#   define MVK_CONFIG_EMULATE_SAMPLER_REDUCTION MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED
#endif

/**
 * Controls shader emulation of VkSamplerCreateInfo::mipLodBias / VK_KHR_portability_subset
 * samplerMipLodBias:
 *   - MVK_CONFIG_SAMPLER_EMULATION_NEVER (0): Never emulate sampler mipLodBias in shaders.
 *   - MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED (1, default): Emulate sampler mipLodBias in
 *     shaders on Apple GPUs that lack native Metal MTLSamplerDescriptor.lodBias support, when
 *     Metal 3 argument buffers or discrete descriptor sets, native texture swizzle, texture1DAs2D,
 *     and non-prefilled command buffers are active.
 *   - MVK_CONFIG_SAMPLER_EMULATION_ALWAYS (2): Always emulate sampler mipLodBias in shaders when
 *     those channel prerequisites are met, even on GPUs with native Metal support.
 * Out-of-range values are treated as MVK_CONFIG_SAMPLER_EMULATION_NEVER.
 */
#ifndef MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS
#   define MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED
#endif

/**
 * Enable MTLHazardTrackingModeUntracked on non-external, non-host-visible DEVICE_LOCAL
 * MTLHeap, MTLBuffer, and MTLTexture allocations when stage-fence barriers are active
 * and multi-queue MTLEvent synchronization is active (default-on).
 */
#ifndef MVK_CONFIG_UNTRACKED_VULKAN_RESOURCES
#   define MVK_CONFIG_UNTRACKED_VULKAN_RESOURCES 1
#endif

/** Force ray-tracing hit-SBT planar 8B-stride compact IFB table even when native IFB strides would be legal. Disabled by default. */
#ifndef MVK_CONFIG_FORCE_COMPACT_IFB
#   define MVK_CONFIG_FORCE_COMPACT_IFB 0
#endif

/**
 * Controls whether an enabled VkPhysicalDeviceFeatures::robustBufferAccess arms MoltenVK's
 * buffer and vertex-input robustness clamps by default. Disabled by default (`0`, permanent
 * opt-in) for performance; per-pipeline VkPipelineRobustnessCreateInfo overrides are always honored.
 */
#ifndef MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS
#   define MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS 0
#endif

/**
 * Coalesce hoisted IndirectCountPrep dispatches into a live app compute encoder when legal,
 * inserting a buffer-scope memory barrier on concurrent compute encoders. Enabled by default (`1`).
 */
#ifndef MVK_CONFIG_COALESCE_INDIRECT_PREP_COMPUTE
#   define MVK_CONFIG_COALESCE_INDIRECT_PREP_COMPUTE 1
#endif

/**
 * Inline small (<= 64 KiB, 4B-aligned) vkCmdResetQueryPool buffer zeroing into a live app compute
 * encoder via a tiny compute fill dispatch instead of splitting onto a blit encoder. Enabled by default (`1`).
 */
#ifndef MVK_CONFIG_INLINE_COMPUTE_QUERY_RESET
#   define MVK_CONFIG_INLINE_COMPUTE_QUERY_RESET 1
#endif

/**
 * Inline small (<= 64 KiB, 4B-aligned, <= 16 non-overlapping regions) vkCmdCopyBuffer /
 * vkCmdCopyBuffer2 transfers into a live app compute encoder via a vectorized compute copy
 * kernel instead of splitting onto a blit encoder. Enabled by default (`1`).
 */
#ifndef MVK_CONFIG_INLINE_COMPUTE_COPY_BUFFER
#   define MVK_CONFIG_INLINE_COMPUTE_COPY_BUFFER 1
#endif

/**
 * Coalesce vkCmdBuildAccelerationStructuresKHR Phase-1 buffer conversion dispatches
 * (instance/vertex/transform/AABB conditioning) into a live app compute encoder when
 * dispatch types match, inserting a memory barrier on concurrent encoders or pending
 * AccelerationStructure targets. Enabled by default (`1`).
 */
#ifndef MVK_CONFIG_COALESCE_AS_CONVERT_COMPUTE
#   define MVK_CONFIG_COALESCE_AS_CONVERT_COMPUTE 1
#endif

/**
 * Force [[position, invariant]] and invariant-store temporary materialization on rasterizing
 * Vertex, TessellationEvaluation, Geometry, and MeshEXT shaders that explicitly output
 * BuiltInPosition (MSL >= 2.1). Defaults to `1` (promoted under after ~0.00% clock-controlled
 * throughput delta across representative graphics and ray-tracing workloads; set to `0` to opt out).
 */
#ifndef MVK_CONFIG_FORCE_POSITION_INVARIANT
#   define MVK_CONFIG_FORCE_POSITION_INVARIANT 1
#endif

/**
 * Enable native Apple MetalFX temporal upscaling (`MTLFXTemporalScaler`, with `MTLFXSpatialScaler`
 * and Catmull-Rom compute out-of-scale fallback) for NGX/DLSS Vulkan interop (`dlss/`)
 * and narrow `+0 B` `MTLTextureUsageRenderTarget` output promotion on qualifying 2D storage images.
 * When `MVK_CONFIG_METALFX_UPSCALE_ENABLED` is unset, `D3DM_ENABLE_METALFX` acts as a process-wide
 * fallback knob. Defaults to `MVK_USE_METALFX` (`1` on physical macOS/iOS, `0` on visionOS/tvOS/Mac Catalyst/Simulators).
 */
#ifndef MVK_CONFIG_METALFX_UPSCALE_ENABLED
#   define MVK_CONFIG_METALFX_UPSCALE_ENABLED MVK_USE_METALFX
#endif

/**
 * Enable advertising VK_EXT_descriptor_buffer on Metal 3 argument-buffer devices with residency sets.
 * Enabled by default (default-enabled); set to 0 to disable advertising VK_EXT_descriptor_buffer and
 * restore classic descriptor limits. Sampler reduction and mipLodBias emulation are isolated per
 * descriptor set layout (classic sets keep emulation; descriptor-buffer sets use native 8-byte
 * hardware samplers); see Docs/MoltenVK_Configuration_Parameters.md.
 */
#ifndef MVK_CONFIG_ENABLE_DESCRIPTOR_BUFFER
#   define MVK_CONFIG_ENABLE_DESCRIPTOR_BUFFER 1
#endif

/**
 * Controls when CoreAnimation EDR metadata (CAEDRMetadata) is attached to a CAMetalLayer during
 * vkSetHdrMetadataEXT() on extended-range / HDR swapchains (non-extended SDR color spaces always
 * remain untagged).
 *
 * Valid values (environment variable MVK_CONFIG_HDR_METADATA_TONEMAPPING, or VK_EXT_layer_settings
 * setting "MVK_CONFIG_HDR_METADATA_TONEMAPPING" of type VK_LAYER_SETTING_TYPE_INT32_EXT or
 * VK_LAYER_SETTING_TYPE_UINT32_EXT):
 *   - 0 (MVK_CONFIG_HDR_METADATA_TONEMAPPING_NEVER): Never attach CAEDRMetadata; always preserve
 *       direct-to-display scanout (highlights above display EDR headroom may clip).
 *   - 1 (MVK_CONFIG_HDR_METADATA_TONEMAPPING_SDR_DISPLAY, default): Attach CAEDRMetadata only when
 *       the target display reports no EDR headroom (<= 1.0) or headroom cannot be determined; omit
 *       on EDR/HDR-capable displays (> 1.0) to preserve direct scanout and avoid OS HDR compositing.
 *       Malformed or out-of-range values fall back to this default.
 *   - 2 (MVK_CONFIG_HDR_METADATA_TONEMAPPING_ALWAYS): Always attach CAEDRMetadata on extended/HDR
 *       swapchains to engage OS HDR tone-mapping even on HDR displays (recommended escape hatch for
 *       low-peak external HDR displays with 1.0 < headroom < 2.0 such as DisplayHDR 400 where the
 *       app does not tone-map to display peak, or when dragging a window from an HDR display to an
 *       SDR display without swapchain recreation or re-calling vkSetHdrMetadataEXT()).
 *
 * When CAEDRMetadata is attached via HDR10MetadataWithDisplayInfo:, opticalOutputScale uses
 * 10000 cd/m^2 for normalized formats and ST 2084 PQ, 80 cd/m^2 for IEEE-float extended sRGB
 * (IEC 61966-2-2 scRGB), and 100 cd/m^2 for other display-referred linear IEEE-float spaces;
 * VK_COLOR_SPACE_HDR10_HLG_EXT attaches CAEDRMetadata.HLGMetadata.
 */
#ifndef MVK_CONFIG_HDR_METADATA_TONEMAPPING
#   define MVK_CONFIG_HDR_METADATA_TONEMAPPING MVK_CONFIG_HDR_METADATA_TONEMAPPING_SDR_DISPLAY
#endif

/**
 * Enable the auxiliary per-application persistent Metal binary archive cache on disk.
 *
 * When enabled (default: 1) and MVK_CONFIG_DISABLE_BINARY_ARCHIVES is 0, MoltenVK caches
 * compiled Metal pipeline binaries in isolated per-application, build/configuration-keyed
 * content-addressed binary archive shards under the platform user cache directory (or the
 * directory specified by the MVK_PERSISTENT_PIPELINE_CACHE_DIR environment variable; setting
 * MVK_PERSISTENT_PIPELINE_CACHE_DIR to empty, "0", "false", or "off" disables persistence).
 *
 * Strictly auxiliary to application VkPipelineCache objects: lazy hydration incurs zero disk
 * I/O on devices that never miss an application pipeline cache, never alters VkPipelineCache
 * serialization or VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT, and
 * automatically suspends during Metal frame capture. Set to 0 to disable.
 */
#ifndef MVK_CONFIG_PERSISTENT_PIPELINE_CACHE
#   define MVK_CONFIG_PERSISTENT_PIPELINE_CACHE 1
#endif
