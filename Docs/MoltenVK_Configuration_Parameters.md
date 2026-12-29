<a class="site-logo" href="https://github.com/KhronosGroup/MoltenVK" title="MoltenVK">
	<img src="images/MoltenVK-Logo-Banner.png" alt="MoltenVK" style="width:256px;height:auto">
</a>



MoltenVK Configuration Parameters
=================================

Copyright (c) 2015-2026 [The Brenwill Workshop Ltd.](http://www.brenwill.com)

[comment]: # "This document is written in Markdown (http://en.wikipedia.org/wiki/Markdown) format."
[comment]: # "For best results, use a Markdown reader."



**MoltenVK** provides the ability to configure and optimize **MoltenVK** for your particular
application runtime requirements and development-time needs.

At runtime, configuration can be helpful in situtations where _Metal_ behavior is different
than _Vulkan_ behavior, and the results or performance you receive can depend on how **MoltenVK**
works around those differences, which, in turn, may depend on how you are using _Vulkan_.
Different apps might benefit differently in this handling.

Additional configuration parameters can be helpful at development time by providing you with
additional tracing, debugging, and performance measuring capabilities.

Each configuration parameter has a *name* and *value*, and can be passed to **MoltenVK**
via any of the following mechanisms:

- The standard _Vulkan_ `VK_EXT_layer_settings` extension.
- Application runtime environment variables.
- Build settings at **MoltenVK** build time.

Parameter values configured by build settings at **MoltenVK** build time can be overridden
by values set by environment variables, which, in turn, can be overridden during `VkInstance`
creation via the _Vulkan_ `VK_EXT_layer_settings` extension.

Using the `VK_EXT_layer_settings` extension is the preferred mechanism, as it is a standard
_Vulkan_ extension, and is supported by the _Vulkan_ loader and layers. When using the
`VK_EXT_layer_settings` extension, set `VkLayerSettingEXT::pLayerName` to the value of
`kMVKMoltenVKDriverLayerName` found in the `mvk_vulkan.h` header (or simply to `"MoltenVK"`).

Using environment variables can be a convinient mechanism to modify configuration parameters
during runtime debugging in the field (if the settings are *not* overridden during `VkInstance`
creation via the _Vulkan_ `VK_EXT_layer_settings` extension).


---------------------------------------
#### MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE

##### Type: Enumeration
- `0`: Log repeatedly every number of frames configured by the `MVK_CONFIG_PERFORMANCE_LOGGING_FRAME_COUNT` parameter.
- `1`: Log immediately after each performance measurement.
- `2`: Log at the end of the `VkDevice` lifetime. This is useful for one-shot apps such as testing frameworks.
- `3`: Log at the end of the `VkDevice` lifetime, but continue to accumulate across mulitiple `VkDevices`
  throughout the app process. This is useful for testing frameworks that create many `VkDevices` serially.

##### Default: `0`

If the `MVK_CONFIG_PERFORMANCE_TRACKING` parameter is enabled, this parameter controls
when **MoltenVK** should log activity performance events.


---------------------------------------
#### MVK_CONFIG_ADVERTISE_EXTENSIONS

##### Type: UInt32
##### Default: `1`

Controls which extensions **MoltenVK** should advertise it supports in `vkEnumerateInstanceExtensionProperties()`
and `vkEnumerateDeviceExtensionProperties()`. This can be useful when testing **MoltenVK** against specific
limited functionality. The value of this parameter is a `Bitwise-OR` of the following values:

- `1`: All supported extensions.
- `2`: WSI extensions supported on the platform.
- `4`: _Vulkan_ Portability Subset extensions.


Any prerequisite extensions are also advertised. If bit `1` is included, all supported
extensions will be advertised. A value of zero means no extensions will be advertised.


---------------------------------------
#### MVK_CONFIG_API_VERSION_TO_ADVERTISE

##### Type: UInt32
##### Default: `4210688` (decimal number for `VK_API_VERSION_1_4`)

Controls the _Vulkan_ API version that **MoltenVK** should advertise in `vkEnumerateInstanceVersion()`,
after **MoltenVK** adds the `VK_HEADER_VERSION` component.

Set this value to one of:

- `4210688`  (decimal number for `VK_API_VERSION_1_4`)
- `4206592`  (decimal number for `VK_API_VERSION_1_3`)
- `4202496`  (decimal number for `VK_API_VERSION_1_2`)
- `4198400`  (decimal number for `VK_API_VERSION_1_1`)
- `4194304`  (decimal number for `VK_API_VERSION_1_0`)

or one of the shorthand versions:

- `14`  (`VK_API_VERSION_1_4`)
- `13`  (`VK_API_VERSION_1_3`)
- `12`  (`VK_API_VERSION_1_2`)
- `11`  (`VK_API_VERSION_1_1`)
- `10`  (`VK_API_VERSION_1_0`)

The shorthand versions are a user convenience, and  **MoltenVK** will 
convert the shorthand value to the actual Vulkan version value upon setting.


---------------------------------------
#### MVK_CONFIG_AUTO_GPU_CAPTURE_OUTPUT_FILE

##### Type: String
##### Default: `""`

_(The default value is an empty string)._

If `MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE` is any value other than `0`, this is the path to a
file where the automatic GPU capture will be saved. If this parameter is an empty string
(the default), automatic GPU capture will be handled by the _Xcode_ user interface.

If this parameter is set to a valid file path, the _Xcode_ scheme need not have _Metal_ GPU capture
enabled, and in fact the app need not be run under _Xcode_'s control at all. This is useful in case
the app cannot be run under _Xcode_'s control. A path starting with '~' can be used to place it in
a user's home directory.


---------------------------------------
#### MVK_CONFIG_AUTO_GPU_CAPTURE_SCOPE

##### Type: Enumeration
- `0`: No automatic GPU capture.
- `1`: Automatically capture all GPU activity during the lifetime of a `VkDevice`.
- `2`: Automatically capture all GPU activity during the rendering and presentation of the first frame.
- `3`: Automatically capture all GPU activity while signaled on a temporary named pipe. Automatically 
  begins recording whenever the pipe is not empty, and records as many frames as the pipe contains bytes.

##### Default: `0`

Controls whether _Metal_ should run an automatic GPU capture without the user having to
trigger it manually via the _Xcode_ user interface, and controls the scope under which
that GPU capture will occur. This is useful when trying to capture a one-shot GPU trace,
such as when running a _Vulkan_ CTS test case, or for triggering the capture via an
IPC on a temporary named pipe. 

For values `2` and `3`, the queue for which the frames are captured is identifed by 
the values of the `MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX` and 
`MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_INDEX` configuration parameters.

For the automatic GPU capture to occur, the environment variable `MTL_CAPTURE_ENABLED` must be enabled,
or, if running the app from _Xcode_, the _GPU Frame Capture_ option can be set to _Metal_.

To manually trigger a GPU capture via the _Xcode_ user interface, leave this parameter at `0`.


---------------------------------------
#### MVK_CONFIG_CB_ERROR_ATTRIBUTION

##### Type: Boolean
##### Default: `0`

Attaches `MTLCommandBufferErrorOptionEncoderExecutionStatus` to submitted _Metal_ command buffers
so GPU execution faults report which command encoder faulted, without enabling full debug mode
(`MVK_CONFIG_DEBUG`).


---------------------------------------
#### MVK_CONFIG_COALESCE_AS_CONVERT_COMPUTE

##### Type: Boolean
##### Default: `1`

Coalesce `vkCmdBuildAccelerationStructuresKHR` Phase-1 buffer conversion dispatches (instance,
misaligned-vertex, transform-transpose, and AABB conditioning) into an already-active application
compute command encoder when _Metal_ dispatch types match, inserting a memory barrier so
conversion reads stay ordered after producer dispatches without splitting onto a separate compute
encoder. Set to `0` to force a dedicated acceleration-structure conversion compute encoder.


---------------------------------------
#### MVK_CONFIG_COALESCE_INDIRECT_PREP_COMPUTE

##### Type: Boolean
##### Default: `1`

Coalesce hoisted `vkCmdDrawIndirectCount` / `vkCmdDrawIndexedIndirectCount` indirect-argument
preparation dispatches into an already-active application compute command encoder when legal,
inserting a buffer-scope memory barrier on concurrent compute encoders so preparation reads stay
ordered after producer dispatches without splitting onto a separate compute encoder. Set to `0`
to force a dedicated indirect-count preparation compute encoder.


---------------------------------------
#### MVK_CONFIG_CONCURRENT_COMPUTE_DISPATCH

##### Type: Boolean
##### Default: `1`

Open application dispatch compute encoders (`vkCmdDispatch*`, `vkCmdTraceRays*`) using
`MTLDispatchTypeConcurrent` on _Apple_ GPUs when fence-matrix barriers are active so barrier-free
dispatches can overlap on the GPU as allowed by _Vulkan_. Internal driver compute passes remain
serial. Set to `0` to force `MTLDispatchTypeSerial` dispatch.


---------------------------------------
#### MVK_CONFIG_CONSOLIDATE_COMPUTE_BARRIERS

##### Type: Boolean
##### Default: `1`

When _Metal_ argument buffers and residency sets are active, encode eligible outside-renderpass
compute pipeline barriers directly into the open compute encoder via `memoryBarrierWithScope:`
instead of closing the encoder and routing through the cross-encoder `MTLFence` matrix,
synthesizing the matrix barrier when the encoder closes. Set to `0` to split encoders per barrier.


---------------------------------------
#### MVK_CONFIG_CONSOLIDATE_XSTAGE_BARRIERS

##### Type: Boolean
##### Default: `0`

Extends compute-barrier consolidation to barriers with non-compute source stages by encoding
mid-encoder `waitForFence:` waits for upstream stage fences rather than closing the active
compute encoder. Disabled by default.


---------------------------------------
#### MVK_CONFIG_DEBUG

##### Type: Boolean
##### Default: `0`

_(The default value is `1` if **MoltenVK** was built in Debug mode)._

If enabled, debugging capabilities will be enabled, including logging shader code during runtime shader conversion.


---------------------------------------
#### MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX

##### Type: UInt32
##### Default: `0`

The index of the queue family whose presentation submissions will be
used as the default GPU Capture Scope, when GPU Capture is active.


---------------------------------------
#### MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_INDEX

##### Type: UInt32
##### Default: `0`

The index of the queue, within the queue family identified by the
`MVK_CONFIG_DEFAULT_GPU_CAPTURE_SCOPE_QUEUE_FAMILY_INDEX` parameter, whose presentation
submissions will be used as the default GPU Capture Scope, when GPU Capture is active.


---------------------------------------
#### MVK_CONFIG_DISABLE_BINARY_ARCHIVES

##### Type: Boolean
##### Default: `0`

Disables `MTLBinaryArchive` attachment and serialization for general and ray-tracing pipeline
compilations (and automatically disables `MVK_CONFIG_PERSISTENT_PIPELINE_CACHE`). Useful when
running _Metal_ Frame Capture on mesh-shader workloads where binary archives are not supported
by capture tooling.


---------------------------------------
#### MVK_CONFIG_DISPLAY_WATERMARK

##### Type: Boolean
##### Default: `0`

If enabled, a **MoltenVK** logo watermark will be rendered on top of the scene.
This can be enabled for publicity during demos.


---------------------------------------
#### MVK_CONFIG_EMULATE_INT64_ATOMICS

##### Type: Boolean
##### Default: `0`

Permanent default-off opt-in controlling whether `VK_KHR_shader_atomic_int64` and _Vulkan 1.2_
`shaderBufferInt64Atomics` are advertised on _Apple7+_ GPUs by emulating 64-bit storage-buffer
atomics through a device-owned 32-bit-CAS lock table with elected-lane SIMD serialization.

This parameter stays disabled by default (`0`) because heavy multi-atomic contention on Apple
Silicon GPUs can trigger CAS-spinlock convoys and GPU watchdog timeouts while _Metal 4.1_ lacks
native 64-bit load/store/exchange/add/CAS atomics.

When opted in (`1`), lock-table allocation, `MTLResidencySet` residency, and shader lowering are
strictly feature-gated on `shaderBufferInt64Atomics` being enabled on the `VkDevice`:
- Devices that do not enable `shaderBufferInt64Atomics` allocate zero lock-table bytes and retain
  native _Apple9+_ unused-result unsigned 64-bit `atomicMin`/`atomicMax`.
- `shaderSharedInt64Atomics` remains `VK_FALSE`.
- At the default (`0`), `VK_KHR_shader_atomic_int64` and `shaderBufferInt64Atomics` are not
  advertised and `vkCreateDevice()` requesting `shaderBufferInt64Atomics` returns
  `VK_ERROR_FEATURE_NOT_PRESENT`.


---------------------------------------
#### MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS

##### Type: Enumeration
- `0`: Never emulate `VkSamplerCreateInfo::mipLodBias` in shaders (`MVK_CONFIG_SAMPLER_EMULATION_NEVER`).
- `1`: Emulate `VkSamplerCreateInfo::mipLodBias` in shaders and advertise `VK_KHR_portability_subset` `samplerMipLodBias` on _Apple_ GPUs where native _Metal_ `MTLSamplerDescriptor.lodBias` is unavailable (`MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED`).
- `2`: Always emulate `VkSamplerCreateInfo::mipLodBias` in shaders on eligible _Apple_ GPUs, even when native _Metal_ `MTLSamplerDescriptor.lodBias` is supported (`MVK_CONFIG_SAMPLER_EMULATION_ALWAYS`).

##### Default: `1`

Controls whether `VkSamplerCreateInfo::mipLodBias` (and `VkPhysicalDevicePortabilitySubsetFeaturesKHR::samplerMipLodBias`)
is emulated in shaders by packing signed 8.8 fixed-point bias into per-sampler records and folding
it into sample LOD, bias, gradient, and `OpImageQueryLod` operations. Requires an _Apple_ GPU
with _Metal 3_ argument buffers or discrete descriptor sets, native texture swizzle,
`MVK_CONFIG_TEXTURE_1D_AS_2D=1`, and `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS=0`. Out-of-range
values are treated as `0`.


---------------------------------------
#### MVK_CONFIG_EMULATE_SAMPLER_REDUCTION

##### Type: Enumeration
- `0`: Never emulate `VK_EXT_sampler_filter_minmax` / _Vulkan 1.2_ `samplerFilterMinmax` in shaders (`MVK_CONFIG_SAMPLER_EMULATION_NEVER`).
- `1`: Emulate `VK_SAMPLER_REDUCTION_MODE_MIN` and `VK_SAMPLER_REDUCTION_MODE_MAX` in shaders on _Apple_ GPUs where native _Metal_ sampler min/max reduction is unavailable (`MVK_CONFIG_SAMPLER_EMULATION_WHERE_UNSUPPORTED`).
- `2`: Always emulate `VK_SAMPLER_REDUCTION_MODE_MIN` and `VK_SAMPLER_REDUCTION_MODE_MAX` in shaders on eligible _Apple_ GPUs, even when native _Metal_ sampler min/max reduction is supported (`MVK_CONFIG_SAMPLER_EMULATION_ALWAYS`).

##### Default: `1`

Controls whether `VK_EXT_sampler_filter_minmax` and _Vulkan 1.2_ `samplerFilterMinmax` are
emulated in shaders using explicit footprint sampling and `min`/`max` reduction (accelerated by
function-constant specialization and guarded mip-0 `gather()`). Requires an _Apple_ GPU with
_Metal 3_ argument buffers or discrete descriptor sets, native texture swizzle,
`MVK_CONFIG_TEXTURE_1D_AS_2D=1`, and `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS=0`. Out-of-range
values are treated as `0`.


---------------------------------------
#### MVK_CONFIG_EMULATE_SPARSE_BINDING

##### Type: Boolean
##### Default: `0`

Compatibility fallback that allocates full resident backing at `vkCreateBuffer()` time for
sparse-flagged buffers and treats `vkQueueBindSparse()` buffer binds as signaling no-ops.
Disabled by default; native _Metal 4_ placement-sparse buffers and textures are used where
supported.


---------------------------------------
#### MVK_CONFIG_ENABLE_DESCRIPTOR_BUFFER

##### Type: Boolean
##### Default: `1`

Controls whether `VK_EXT_descriptor_buffer` is advertised and enabled on devices that support
_Metal 3_ argument buffers and residency sets (`MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=1`).
Enabled by default (`1`); set to `0` to hide `VK_EXT_descriptor_buffer` and restore classic
descriptor-count limits.

When enabled (`1`), per-layout sampler isolation allows descriptor buffers to coexist with shader
sampler emulation (`MVK_CONFIG_EMULATE_SAMPLER_REDUCTION` and
`MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS`): classic descriptor sets keep shader sampler emulation,
while layouts created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` carry
isolated 8-byte hardware descriptors. When sampler emulation is active on devices without native
hardware sampler reduction or LOD bias:
- Encoding a `MIN`/`MAX` reduction sampler via `vkGetDescriptorEXT()` reports
  `VK_ERROR_FEATURE_NOT_PRESENT` while still writing the 8-byte `MTLResourceID`.
- Creating a descriptor-buffer layout with an immutable `MIN`/`MAX` reduction sampler fails with
  `VK_ERROR_UNKNOWN`.
- Encoding a non-zero `mipLodBias` via `vkGetDescriptorEXT()` logs a one-time warning per device.

While advertised, non-update-after-bind descriptor-count limits (`maxPerStageDescriptor*`,
`maxPerStageResources`, and `maxDescriptorSet*` excluding `*InputAttachments`, `*Dynamic`,
`maxFragmentCombinedOutputResources`, and `maxPushDescriptors`) match the _Metal_ argument-buffer
`max*UpdateAfterBind*` limits, and `maxPerSetDescriptors` is raised accordingly. Read at
`VkInstance` creation time.


---------------------------------------
#### MVK_CONFIG_ENABLE_RAY_TRACING_PIPELINE

##### Type: Boolean
##### Default: `1`

Controls whether `VK_KHR_ray_tracing_pipeline` is advertised and enabled on devices that support
hardware acceleration structures (_Apple9+_ GPUs). Ray tracing pipelines execute via _Metal_
compute dispatches of a per-pipeline scheduler kernel with visible and intersection functions.
Set to `0` to hide the extension and expose a ray-query-only profile.


---------------------------------------
#### MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS

##### Type: Boolean
##### Default: `0`

Permanent default-off opt-in controlling whether enabling core
`VkPhysicalDeviceFeatures::robustBufferAccess` arms shader buffer bounds clamps, inline uniform
block metadata bounds, and vertex-input robustness guards by default.

At the default (`0`), enabling core `robustBufferAccess` alone does not arm shader buffer bounds
clamps, avoiding clamp overhead for translation layers that enable core `robustBufferAccess`
unconditionally. Setting this parameter to `1` restores default bounds enforcement across core
`robustBufferAccess` devices.

Explicit per-pipeline overrides via `VkPipelineRobustnessCreateInfo`
(`VK_EXT_pipeline_robustness` / _Vulkan 1.4_) are always honored regardless of this setting:
- `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT` follows this parameter.
- `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS` and
  `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2` enable bounds checks even when
  this parameter is `0`.
- `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED` disables bounds checks even when this
  parameter is `1`.

`robustImageAccess2` is unaffected (Apple GPUs bounds-check image accesses natively). Folded into
`VkPhysicalDeviceProperties::pipelineCacheUUID` to keep cached pipelines isolated between `0`
and `1`.


---------------------------------------
#### MVK_CONFIG_FAST_MATH_ENABLED

##### Type: Enumeration
- `0`: _Metal_ shaders will never be compiled with the fast math option.
- `1`: _Metal_ shaders will always be compiled with the fast math option.
- `2`: _Metal_ shaders will be compiled with the fast math option. However, each shader can
  limit the types of fast-math used, through the `VK_KHR_shader_float_controls2` extension, 
  or by enabling execution capabilities, such as `SignedZeroInfNanPreserve` or `ContractionOff`.

##### Default: `2`

Identifies when _Metal_ shaders will be compiled with the _Metal_ fast math option enabled.

Shaders compiled with the _Metal_ fast math option enabled perform floating point math significantly
faster, but may optimize floating point operations in ways that violate the IEEE 754 standard.

Enabling _Metal_ fast math can dramatically improve shader performance, and has little practical
effect on the numerical accuracy of most shaders. As such, disabling fast math should be done
carefully and deliberately. For most applications, always enabling fast math is the preferred choice.

Apps that have specific accuracy and handling needs for particular shaders, may elect to set
the value of this property to `2`, which compiles shaders with fast math, but allows each shader 
to limit the types of fast-math used, as described in the value description above.


---------------------------------------
#### MVK_CONFIG_FORCE_COMPACT_IFB

##### Type: Boolean
##### Default: `0`

Forces emission and binding of the planar 8-byte-stride compacted intersection-function-buffer
shadow table for ray-tracing hit-SBT records even when the device natively supports the hit-SBT
stride. Intended for cross-hardware differential validation.


---------------------------------------
#### MVK_CONFIG_FORCE_DEPTH_BOUNDS

##### Type: Boolean
##### Default: `0`

Compatibility opt-in that advertises `VkPhysicalDeviceFeatures::depthBounds` on _Apple9_ GPUs
where _Metal_ hardware depth-bounds testing is unavailable, treating `vkCmdSetDepthBounds()` as a
no-op. _Apple10+_ GPUs execute hardware depth-bounds testing natively regardless of this setting.


---------------------------------------
#### MVK_CONFIG_FORCE_ENCODER_SERIALIZATION

##### Type: Boolean
##### Default: `0`

Diagnostic synchronization override that forces every _Metal_ command encoder to wait on and
update a single shared `MTLFence`, eliminating cross-encoder GPU overlap to isolate missing
barrier edges.


---------------------------------------
#### MVK_CONFIG_FORCE_LOW_POWER_GPU

##### Type: Boolean
##### Default: `0`

Forces **MoltenVK** to only advertise the low-power GPUs, if availble on the device.


---------------------------------------
#### MVK_CONFIG_FORCE_MAX_INDIRECT_DRAW_COUNT

##### Type: Boolean
##### Default: `0`

Diagnostic override that causes `vkCmdDrawIndirectCount()` and `vkCmdDrawIndexedIndirectCount()`
to ignore the GPU count buffer and issue `maxDrawCount` draws.


---------------------------------------
#### MVK_CONFIG_FORCE_POSITION_INVARIANT

##### Type: Boolean
##### Default: `1`

Forces MSL `[[position, invariant]]` and invariant-store temporary materialization (plus _Metal_
`preserveInvariance = YES`) on rasterizing `Vertex`, `TessellationEvaluation`, `Geometry`
(lowered to `MeshEXT`), and `MeshEXT` shaders that explicitly output `BuiltInPosition`
(`MSL >= 2.1`, excluding transform feedback, rasterizer-discard, and tessellation-vertex
shaders), without disabling fast math or mutating `DecorationInvariant` onto shared input blocks.
Folded into `VkPhysicalDeviceProperties::pipelineCacheUUID` so caches created with `0` and `1`
remain isolated. Set to `0` to opt out.


---------------------------------------
#### MVK_CONFIG_HDR_METADATA_TONEMAPPING

##### Type: Enumeration (`VK_LAYER_SETTING_TYPE_INT32_EXT` or `VK_LAYER_SETTING_TYPE_UINT32_EXT` via `VK_EXT_layer_settings`, layer name `"MoltenVK"`)
- `0` (`MVK_CONFIG_HDR_METADATA_TONEMAPPING_NEVER`): Never attach `CAEDRMetadata` to the `CAMetalLayer` during `vkSetHdrMetadataEXT()`. Always preserves direct-to-display scanout; highlights above display EDR headroom may clip.
- `1` (`MVK_CONFIG_HDR_METADATA_TONEMAPPING_SDR_DISPLAY`): Attach `CAEDRMetadata` only when the target display reports no EDR headroom (`<= 1.0`) or its headroom cannot be determined; omit `CAEDRMetadata` on HDR/EDR-capable displays (`> 1.0`) to preserve direct-to-display scanout and avoid OS HDR compositing.
- `2` (`MVK_CONFIG_HDR_METADATA_TONEMAPPING_ALWAYS`): Always attach `CAEDRMetadata` when `vkSetHdrMetadataEXT()` is called on extended-range or HDR swapchains, engaging OS HDR tone-mapping even on HDR displays.

##### Default: `1` (`MVK_CONFIG_HDR_METADATA_TONEMAPPING_SDR_DISPLAY`)

Controls when CoreAnimation `CAEDRMetadata` is attached to the swapchain's `CAMetalLayer` during
`vkSetHdrMetadataEXT()`. Malformed, empty, non-numeric, or out-of-range values fall back to `1`
(`SDR_DISPLAY`).

Non-extended `[0.0, 1.0]` SDR swapchain color spaces never opt into EDR or attach `CAEDRMetadata`,
and stale `CAEDRMetadata` on a reused `CAMetalLayer` is cleared on swapchain creation. When
attached, `VK_COLOR_SPACE_HDR10_HLG_EXT` uses `CAEDRMetadata.HLGMetadata`, and other extended/HDR
spaces use `HDR10MetadataWithDisplayInfo:contentInfo:opticalOutputScale:` with `10000.0` cd/m^2
for normalized formats and ST 2084 PQ, `80.0` cd/m^2 for IEEE floating-point extended sRGB
(scRGB), and `100.0` cd/m^2 for other linear floating-point spaces. Set to `2` as an escape hatch
for low-peak external HDR displays (`1.0 < headroom < 2.0`) or when moving windows between HDR
and SDR displays without swapchain recreation.


---------------------------------------
#### MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK

##### Type: Boolean
##### Default: `1`

Allocates a third `CAMetalLayer` drawable (`maximumDrawableCount = 3`) for 2-image swapchains
that can present with `VK_PRESENT_MODE_IMMEDIATE_KHR` without changing the app-visible `VkImage`
count, preventing frame-loop stalls under strict presentation. FIFO-only swapchains keep
`maximumDrawableCount == imageCount`. Set to `0` to match layer drawable count to `imageCount`.


---------------------------------------
#### MVK_CONFIG_INLINE_COMPUTE_COPY_BUFFER

##### Type: Boolean
##### Default: `1`

Inline small (`<= 64 KiB`, 4-byte-aligned, `<= 16` pairwise non-overlapping regions)
`vkCmdCopyBuffer()` / `vkCmdCopyBuffer2()` transfers into an already-active application compute
command encoder via a vectorized compute copy dispatch instead of ending the compute encoder to
run a _Metal_ blit copy. Set to `0` to force the separate blit-encoder copy path.


---------------------------------------
#### MVK_CONFIG_INLINE_COMPUTE_QUERY_RESET

##### Type: Boolean
##### Default: `1`

Inline small (`<= 64 KiB`, 4-byte-aligned) `vkCmdResetQueryPool()` buffer zeroing into an
already-active application compute command encoder via a compute fill dispatch instead of ending
the compute encoder to run a _Metal_ blit fill. Set to `0` to force the separate blit-encoder
query-reset path.


---------------------------------------
#### MVK_CONFIG_LOG_LEVEL

##### Type: Enumeration
- `0`: No logging.
- `1`: Log errors only.
- `2`: Log errors and warning messages.
- `3`: Log errors, warnings and informational messages.
- `4`: Log errors, warnings, infos and debug messages.

##### Default: `3`

Controls the level of logging performed by **MoltenVK**.


---------------------------------------
#### MVK_CONFIG_MAX_ACTIVE_METAL_COMMAND_BUFFERS_PER_QUEUE

##### Type: UInt32
##### Default: `64`

The maximum number of _Metal_ command buffers that can be concurrently active per _Vulkan_ queue. The number
of active _Metal_ command buffers required depends on the `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS` parameter.
If `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS` is set to anything other than `0`, one _Metal_ command buffer
is required per _Vulkan_ command buffer, otherwise one _Metal_ command buffer is required per command buffer
queue submission, which will typically be significantly less than the number of _Vulkan_ command buffers.


---------------------------------------
#### MVK_CONFIG_METALFX_UPSCALE_ENABLED

##### Type: Boolean
##### Default: Value of `MVK_USE_METALFX` (`1` on macOS and iOS; `0` on visionOS, tvOS, Mac Catalyst, and Simulators)

Controls whether native Apple `MetalFX.framework` temporal upscaling (`MTLFXTemporalScaler`,
with automatic `MTLFXSpatialScaler` and 1-dispatch Catmull-Rom compute fallback outside supported
hardware scale bounds) is enabled for Vulkan NGX/DLSS interop (`dlss/`), promoting qualifying
optimal-tiled 1x-sampled 2D `VK_IMAGE_USAGE_STORAGE_BIT` non-sRGB color textures (`RGBA16Float`,
`RG11B10Float`, `RGBA8Unorm`, `BGRA8Unorm`, `RGB10A2Unorm`, `BGR10A2Unorm`; `>= 256x144`,
single-mip/single-layer, non-swapchain, non-mutable, non-sparse, non-aliasable, non-atomic,
non-attachment, non-host-transfer, on _Apple7+_ GPUs) to include `MTLTextureUsageRenderTarget`
for zero-copy MetalFX output.

Automatically masked to `0` at runtime on visionOS, tvOS, Mac Catalyst, and Simulators. When
`MVK_CONFIG_METALFX_UPSCALE_ENABLED` is unset or empty in the process environment,
`D3DM_ENABLE_METALFX` acts as a fallback setting (accepting `0`/`1`/`true`/`false`/`yes`/`no`/`on`/`off`).
While any confirmed MetalFX interop sentinel buffer is active on a device,
`MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS` (`1`–`3`) automatically falls back to submit-time
encoding so stateful temporal history executes strictly in queue-submission order. When both
`MVK_CONFIG_METALFX_UPSCALE_ENABLED=1` and `MVK_CONFIG_SPOOF_VENDOR_ID=4318` (`0x10DE`) are
active on a MetalFX-capable device, fail-safe `VK_NVX_binary_import` and
`VK_NVX_image_view_handle` entry points are conditionally exposed for Streamline discovery; when
`MVK_CONFIG_SPOOF_DRIVER_ID=4` (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`) is also active,
`VK_NV_mesh_shader` is conditionally advertised with zeroed NV mesh-shader feature bits so apps
fall back cleanly to `VK_EXT_mesh_shader`.


---------------------------------------
#### MVK_CONFIG_METAL_COMPILE_TIMEOUT

##### Type: UInt64
##### Default: `INT64_MAX`

The maximum amount of time, in nanoseconds, to wait for a _Metal_ library, function, or
pipeline state object to be compiled and created by the _Metal_ compiler. An internal error
within the _Metal_ compiler may stall the thread for up to 30 seconds. Setting this value
limits that delay to a specified amount of time, allowing shader compilations to fail fast.


---------------------------------------
#### MVK_CONFIG_PERFORMANCE_LOGGING_FRAME_COUNT

##### Type: UInt32
##### Default: `0`

If the `MVK_CONFIG_PERFORMANCE_TRACKING` parameter is enabled, and this parameter is non-zero,
performance and frame-based statistics will be logged, on a repeating cycle, once per this many frames.
If this parameter is zero, or the `MVK_CONFIG_PERFORMANCE_TRACKING` parameter is disabled,
no frame-based performance statistics will be logged.


---------------------------------------
#### MVK_CONFIG_PERFORMANCE_TRACKING

##### Type: Boolean
##### Default: `0`

If enabled, performance statistics, as defined by the `MVKPerformanceStatistics` structure,
are collected, and can be retrieved via the private-API `vkGetPerformanceStatisticsMVK()` function.

You can also use the `MVK_CONFIG_ACTIVITY_PERFORMANCE_LOGGING_STYLE` and
`MVK_CONFIG_PERFORMANCE_LOGGING_FRAME_COUNT` parameters to configure when to log the performance statistics collected by this parameter.


---------------------------------------
#### MVK_CONFIG_PERSISTENT_PIPELINE_CACHE

##### Type: Boolean (`VK_LAYER_SETTING_TYPE_BOOL32_EXT` via `VK_EXT_layer_settings`, layer name `"MoltenVK"`)
##### Default: `1`

Controls whether an auxiliary, per-application persistent on-disk _Metal_ binary archive cache
(`MTLBinaryArchive` shards) is maintained to accelerate cold and cross-process pipeline creation,
including pipelines created with `VK_NULL_HANDLE` or newly created/merged `VkPipelineCache`
handles.

- **Precedence:** Disabled automatically (with zero filesystem I/O) when
  `MVK_CONFIG_DISABLE_BINARY_ARCHIVES=1`, when `MVK_CONFIG_PERSISTENT_PIPELINE_CACHE=0`, when
  _Metal_ frame capture (`MTLCaptureManager.isCapturing`) is active, or when
  `MVK_PERSISTENT_PIPELINE_CACHE_DIR` is set to an empty string, `"0"`, `"false"`, or `"off"`.
- **Storage location (`MVK_PERSISTENT_PIPELINE_CACHE_DIR`):** Defaults to
  `<DARWIN_USER_CACHE_DIR>/<bundleID>/MoltenVK/pipeline_cache_v1` on macOS (or
  `<DARWIN_USER_CACHE_DIR>/MoltenVK/pipeline_cache_v1` for bundle-less executables) and
  `<NSCachesDirectory>/MoltenVK/pipeline_cache_v1` on iOS, visionOS, and tvOS. Set the runtime
  environment variable `MVK_PERSISTENT_PIPELINE_CACHE_DIR` to override the cache root directory.
- **Isolation & integrity:** Each application receives an isolated subdirectory keyed by
  sanitized application identity and build/OS/GPU/configuration compatibility digest, split into
  General and Ray Tracing shard domains. Every shard is verified via pre-Metal `SHA-256` over a
  read-only private clone before loading, and corrupt shards are silently rejected and
  quarantined.
- **Vulkan specification conformance:** Strictly auxiliary to application `VkPipelineCache`
  objects: never alters `vkGetPipelineCacheData()` output, never sets
  `VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT` on device-cache hits, never
  hydrates from disk under `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`, and honors
  `VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT`.


---------------------------------------
#### MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS

##### Type: Enumeration
- `0`: During _Vulkan_ command buffer filling, do not prefill a _Metal_ command buffer for each _Vulkan_
  command buffer. A single _Metal_ command buffer will be created and encoded for all the _Vulkan_ command
  buffers included when `vkQueueSubmit()` is called. **MoltenVK** automatically creates and drains
  a single _Metal_ object autorelease pool when `vkQueueSubmit()` is called. This is the fastest option,
  but potentially has the largest memory footprint.
- `1`: During _Vulkan_ command buffer filling, encode to the _Metal_ command buffer when `vkEndCommandBuffer()`
  is called. **MoltenVK** automatically creates and drains a single _Metal_ object autorelease pool when
  `vkEndCommandBuffer()` is called. This option has the fastest performance, and the largest memory footprint,
  of the prefilling options using autorelease pools.
- `2`: During _Vulkan_ command buffer filling, as each
  command is submitted to the _Vulkan_ command buffer, immediately encode it to the _Metal_ command buffer,
  and do not retain any command content in the _Vulkan_ command buffer. **MoltenVK** automatically creates
  and drains a _Metal_ object autorelease pool for each and every command added to the _Vulkan_ command buffer.
  This option has the smallest memory footprint,
  and the slowest performance, of the prefilling options using autorelease pools.
- `3`: During _Vulkan_ command buffer filling, as each
  command is submitted to the _Vulkan_ command buffer, immediately encode it to the _Metal_ command buffer,
  do not retain any command content in the _Vulkan_ command buffer, and assume the app will ensure that each
  thread that fills commands into a _Vulkan_ command buffer has a _Metal_ autorelease pool. **MoltenVK** will
  not create and drain any autorelease pools during encoding. This is the fastest prefilling option, and
  generally has a small memory footprint, depending on when the app-provided autorelease pool drains.

##### Default: `0`

For any value other than `0`, be aware of the following:

- One _Metal_ command buffer is required for each _Vulkan_ command buffer. Depending on the
  number of command buffers that you use, you may also need to change the value of the
  `MVK_CONFIG_MAX_ACTIVE_METAL_COMMAND_BUFFERS_PER_QUEUE` parameter.
- Prefilling of a _Metal_ command buffer will not occur during the filling of secondary command buffers
  (`VK_COMMAND_BUFFER_LEVEL_SECONDARY`), or for primary command buffers that are intended to be submitted
  to multiple queues concurrently (`VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`).
- For primary command buffers that are intended to be reused (`VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT`
  is not set), prefilling will only apply to the first submission. Later submissions of the same command buffer
  will behave as if this configuration parameter is set to `0`.
- If you have recorded commands to a _Vulkan_ command buffer, and then choose to reset that command buffer
  instead of submitting it, the corresponding prefilled _Metal_ command buffer will still be submitted.
  This is because _Metal_ command buffers do not support the concept of being reset after being filled.
  Depending on when and how often you do this, it may cause unexpected visual artifacts and unnecessary GPU load.
- This configuration is incompatible with updating descriptors after binding. If any of the _UpdateAfterBind_
  feature flags of `VkPhysicalDeviceDescriptorIndexingFeatures` or `VkPhysicalDeviceInlineUniformBlockFeatures`
  have been enabled, the value of this parameter will be ignored and treated as if it is `0`.


---------------------------------------
#### MVK_CONFIG_PRESENT_LATE

##### Type: Boolean
##### Default: `1`

Under `MVK_CONFIG_PRESENT_STRICT=1`, registers swapchain drawables with CoreAnimation from the
present command buffer's completion handler (`[MTLDrawable present]`) instead of encoding
`[MTLCommandBuffer presentDrawable:]` at schedule time, preventing premature compositor sampling
of in-flight swapchain surfaces. Ignored when `MVK_CONFIG_PRESENT_STRICT=0`. Set to `0` to use
encoded `[MTLCommandBuffer presentDrawable:]` presentation.


---------------------------------------
#### MVK_CONFIG_PRESENT_STRICT

##### Type: Boolean
##### Default: `1`

Defers swapchain drawable presentation until present command-buffer completion (either via
`[MTLCommandBuffer presentDrawable:]` or completion-handler presentation when
`MVK_CONFIG_PRESENT_LATE=1`) so drawables cannot latch before encoded semaphore waits finish.
Set to `0` to restore upstream scheduled-handler presentation.


---------------------------------------
#### MVK_CONFIG_RESUME_LOST_DEVICE

##### Type: Boolean
##### Default: `0`

Controls whether **MoltenVK** should treat a lost `VkDevice` as resumable, unless the corresponding
`VkPhysicalDevice` has also been lost. The `VK_ERROR_DEVICE_LOST` error has a broad definitional range,
and can mean anything from a GPU hiccup on the current command buffer submission, to a physically removed
GPU. In the case where this error does not impact the `VkPhysicalDevice`, _Vulkan_ requires that the app
destroy and re-create a new `VkDevice`. However, not all apps (including CTS) respect that requirement,
leading to what might be a transient command submission failure causing an unexpected catastrophic app failure.

If this parameter is enabled, in the case of a `VK_ERROR_DEVICE_LOST` error that does NOT impact
the `VkPhysicalDevice`, **MoltenVK** will log the error, but will not mark the `VkDevice` as lost,
allowing the `VkDevice` to continue to be used. If this parameter is disabled, **MoltenVK** will
mark the `VkDevice` as lost, and subsequent use of that `VkDevice` will be reduced or prohibited.


---------------------------------------
#### MVK_CONFIG_RETAIN_CB_REFERENCES

##### Type: Boolean
##### Default: `0`

Diagnostic option that creates queue `MTLCommandBuffer` instances with retained resource
references instead of `commandBufferWithUnretainedReferences`, keeping referenced _Metal_ objects
alive until GPU execution completes at the cost of extra CPU retain/release overhead.


---------------------------------------
#### MVK_CONFIG_RT_DISPATCH_ENCODER_SPLIT

##### Type: Boolean
##### Default: `0`

Profiling option that encodes each `vkCmdTraceRays*` dispatch in its own labeled compute command
encoder so GPU timeline profilers separate ray-tracing dispatches from ordinary compute work.


---------------------------------------
#### MVK_CONFIG_SAFE_SUBGROUP_REDUCE

##### Type: Boolean (runtime environment variable only)
##### Default: `0`

Diagnostic shader-conversion option that lowers integer subgroup add-reduction and exclusive-scan
operations via an explicit fold over `simd_active_threads_mask()` instead of `simd_sum()` /
`simd_prefix_exclusive_sum()`, isolating inactive-lane behavior during debugging.


---------------------------------------
#### MVK_CONFIG_SHADER_COMPRESSION_ALGORITHM

##### Type: Enumeration
- `0`: No compression.
- `1`: `LZFSE`: Apple proprietary. Good balance of high performance and small compression size, particularly for larger data content.
- `2`: `ZLib`: Open cross-platform format. For smaller data content, has better performance and smaller size than `LZFSE`.
- `3`: `LZ4`: Fastest performance. Largest compression size.
- `4`: `LZMA`: Slowest performance. Smallest compression size, particular with larger content.

##### Default: `0`

Controls the type of compression to use on the MSL source code that is stored in memory for use in a pipeline cache.
After being converted from SPIR-V, or loaded directly into a `VkShaderModule`, and then compiled into a `MTLLibrary`,
the MSL source code is no longer needed for operation, but it is retained so it can be written out as part of a
pipeline cache export. When a large number of shaders are loaded, this can consume significant memory. In such a case,
this parameter can be used to compress the MSL source code that is awaiting export as part of a pipeline cache.


---------------------------------------
#### MVK_CONFIG_SHADER_CONVERSION_FLIP_VERTEX_Y

##### Type: Boolean
##### Default: `1`

If enabled, MSL vertex shader code created during runtime shader conversion will
flip the Y-axis of each vertex, as the _Vulkan_ Y-axis is the inverse of *OpenGL*.

An alternate way to reverse the Y-axis is to employ a negative Y-axis value on
the viewport, in which case this parameter can be disabled.


---------------------------------------
#### MVK_CONFIG_SHADER_DUMP_DIR

##### Type: String
##### Default: `""`

_(The default value is an empty string)._

If not empty, **MoltenVK** will dump all SPIR-V shaders, compiled MSL shaders, and pipeline shader lists to the given directory.
The directory will be non-recursively created if it doesn't already exist.


---------------------------------------
#### MVK_CONFIG_SHADER_LOG_ESTIMATED_GLSL

##### Type: Boolean
##### Default: `0`

If the `MVK_CONFIG_DEBUG` parameter is enabled, and this parameter is enabled, when 
SPIR-V code is converted to MSL, an estimate of the equivalent GLSL shader will be logged.


---------------------------------------
#### MVK_CONFIG_SHADER_SUBST_DIR

##### Type: String
##### Default: `""`

Diagnostic directory for substituting generated MSL with `<dir>/shader<stage>-<codeHash>.metal`
files matching the naming written by `MVK_CONFIG_SHADER_DUMP_DIR`. Matched shaders bypass the
pipeline cache; substitutions are refused for pipelines requiring sampler emulation records.


---------------------------------------
#### MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION

##### Type: Boolean
##### Default: `1` (value of `MVK_APPLE_SILICON_ONLY`; `0` otherwise)

Maximize the concurrent executing compilation tasks.

To have effect, this parameter requires _macOS 13.3+_, and has no effect on _iOS_ or _tvOS_.


---------------------------------------
#### MVK_CONFIG_SPECIALIZED_QUEUE_FAMILIES

##### Type: Boolean
##### Default: `1`

_Metal_ does not distinguish functionality between queues, which would normally mean only a single
general-purpose queue family with multiple queues is needed. However, _Vulkan_ associates command
buffers with a queue family, whereas _Metal_ associates command buffers with a specific _Metal_ queue.
In order to allow a _Metal_ command buffer to be prefilled before it is formally submitted to a _Vulkan_ queue,
each _Vulkan_ queue family can support only a single _Metal_ queue. As a result, in order to provide parallel
queue operations, **MoltenVK** provides multiple queue families, each with a single queue.

If this parameter is disabled, all queue families will be advertised as having general-purpose
graphics + compute + transfer functionality, which is how the actual _Metal_ queues behave.

If this parameter is enabled, one queue family will be advertised as having general-purpose
graphics + compute + transfer functionality, and the remaining queue families will be advertised
as having specialized graphics *or* compute *or* transfer functionality, to make it easier for some
apps to select a queue family with the appropriate requirements.


---------------------------------------
#### MVK_CONFIG_SPOOF_DEVICE_ID

##### Type: UInt32
##### Default: `0`

Overrides `VkPhysicalDeviceProperties::deviceID` reported to applications (`0` reports the real
hardware device ID). Affects only values returned to application queries; internal driver
capabilities and `pipelineCacheUUID` remain keyed on the real Apple GPU identity.


---------------------------------------
#### MVK_CONFIG_SPOOF_DEVICE_NAME

##### Type: String
##### Default: `""`

Overrides `VkPhysicalDeviceProperties::deviceName` reported to applications. An empty string
reports the real device name.


---------------------------------------
#### MVK_CONFIG_SPOOF_DRIVER_ID

##### Type: UInt32
##### Default: `0`

Overrides `VkPhysicalDeviceDriverProperties::driverID` (and `VkPhysicalDeviceVulkan12Properties::driverID`)
reported to applications (for example `4` for `VK_DRIVER_ID_NVIDIA_PROPRIETARY` or `1` for
`VK_DRIVER_ID_AMD_PROPRIETARY`). A value of `0` reports `VK_DRIVER_ID_MOLTENVK`.


---------------------------------------
#### MVK_CONFIG_SPOOF_DRIVER_VERSION

##### Type: UInt32
##### Default: `0`

Overrides `VkPhysicalDeviceProperties::driverVersion` reported to applications (`0` reports the
real driver version). Pair with `MVK_CONFIG_SPOOF_VENDOR_ID` when an application enforces a
vendor-specific minimum driver version check.


---------------------------------------
#### MVK_CONFIG_SPOOF_SUBGROUP_STAGES

##### Type: UInt32
##### Default: `0`

Compatibility/diagnostic `VkShaderStageFlags` bitmask overriding
`VkPhysicalDeviceSubgroupProperties::supportedStages` (`0` reports the true supported stages).
Claiming stages where _Metal_ does not support SIMD-group operations may cause shader compilation
failures if an application actually emits subgroup operations in those stages.


---------------------------------------
#### MVK_CONFIG_SPOOF_VENDOR_ID

##### Type: UInt32
##### Default: `0`

Overrides `VkPhysicalDeviceProperties::vendorID` reported to applications (for example `4318` /
`0x10DE` for NVIDIA; `0` reports Apple's `0x106B`). Affects only application-visible queries;
internal driver behavior and `pipelineCacheUUID` remain keyed on the real hardware vendor ID.


---------------------------------------
#### MVK_CONFIG_SUBGROUP_OP_BARRIER

##### Type: Boolean (runtime environment variable only)
##### Default: `1`

Emits an execution separator after mask-reading `simd_*` subgroup operations to prevent the
_Metal_ compiler from common-subexpression folding identical subgroup calls across divergent
active-lane masks. Set to `0` to disable for diagnostic A/B comparison.


---------------------------------------
#### MVK_CONFIG_SUPPRESS_DEVICE_LUID

##### Type: Boolean
##### Default: `0`

Reports `VkPhysicalDeviceIDProperties::deviceLUIDValid` as `VK_FALSE`. Useful under Wine /
CrossOver when applications attempt to match macOS _Metal_ registry-derived LUIDs against DXGI
adapter LUIDs and fail display enumeration.


---------------------------------------
#### MVK_CONFIG_SWAPCHAIN_MIN_MAG_FILTER_USE_NEAREST

##### Type: Boolean
##### Default: `1`

If enabled, swapchain images will use simple _Nearest_ sampling when minifying or magnifying
the swapchain image to fit a physical display surface. If disabled, swapchain images will
use _Linear_ sampling when magnifying the swapchain image to fit a physical display surface.
Enabling this setting avoids smearing effects when swapchain images are simple interger
multiples of display pixels (eg- _macOS Retina_, and typical of graphics apps and games),
but may cause aliasing effects when using non-integer display scaling.


---------------------------------------
#### MVK_CONFIG_SWITCH_SYSTEM_GPU

##### Type: Boolean
##### Default: `1`

If enabled, when the app creates a `VkDevice` from a `VkPhysicalDevice` (GPU) that is neither
headless nor low-power, and is different than the GPU used by the windowing system, the
windowing system will be forced to switch to use the GPU selected by the _Vulkan_ app.
When the _Vulkan_ app is ended, the windowing system will automatically switch back to
using the previous GPU, depending on the usage requirements of other running apps.

If disabled, the _Vulkan_ app will render using its selected GPU, and if the windowing
system uses a different GPU, the windowing system compositor will automatically copy
framebuffer content from the app GPU to the windowing system GPU.

The value of this parmeter has no effect on systems with a single GPU, or when the
_Vulkan_ app creates a `VkDevice` from a low-power or headless `VkPhysicalDevice` (GPU).

Switching the windowing system GPU to match the _Vulkan_ app GPU maximizes app performance,
because it avoids the windowing system compositor from having to copy framebuffer content
between GPUs on each rendered frame. However, doing so forces the entire system to
potentially switch to using a GPU that may consume more power while the app is running.

Some _Vulkan_ apps may want to render using a high-power GPU, but leave it up to the
system window compositor to determine how best to blend content with the windowing
system, and as a result, may want to disable this parameter.


---------------------------------------
#### MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS

##### Type: Boolean
##### Default: `1`

If enabled, queue command submissions `vkQueueSubmit()` and `vkQueuePresentKHR()`
will be processed on the thread that called the submission function. If disabled,
processing will be dispatched to a GCD `dispatch_queue` whose priority is determined
by `VkDeviceQueueCreateInfo::pQueuePriorities` during `vkCreateDevice()`.


---------------------------------------
#### MVK_CONFIG_TEXTURE_1D_AS_2D

##### Type: Boolean
##### Default: `1`

Controls whether **MoltenVK** should use a _Metal_ 2D texture with a height of 1 for a
_Vulkan_ 1D image, or use a native _Metal_ 1D texture. _Metal_ imposes significant restrictions
on native 1D textures, including not being renderable, clearable, or permitting mipmaps.
Using a _Metal_ 2D texture allows _Vulkan_ 1D textures to support this additional functionality.


---------------------------------------
#### MVK_CONFIG_TIMESTAMP_PERIOD_LOWPASS_ALPHA

##### Type: Float32
##### Default: `1.0`

This parameter is ignored on Apple Silicon (Apple GPU) devices.

Non-Apple GPUs can have a dynamic timestamp period, which varies over time according to GPU
workload. Depending on how often the app samples the `VkPhysicalDeviceLimits::timestampPeriod`
value using `vkGetPhysicalDeviceProperties()`, the app may want up-to-date, but potentially
volatile values, or it may find average values more useful.

The value of this parameter sets the alpha `(A)` value of a simple lowpass filter on the
`timestampPeriod` value, of the form:

    TPout = (1 - A)TPout + (A * TPin)

The alpha value can be set to a float between `0.0` and `1.0`. Values of alpha closer to `0.0`
cause the value of `timestampPeriod` to vary slowly over time and be less volatile, and values
of alpha closer to `1.0` cause the value of `timestampPeriod` to vary quickly and be more volatile.

Apps that query the `timestampPeriod` value infrequently will prefer low volatility, whereas
apps that query frequently may prefer higher volatility, to track more recent changes.


---------------------------------------
#### MVK_CONFIG_TOLERATE_UNSUPPORTED_FEATURES

##### Type: Boolean
##### Default: `0`

Compatibility opt-in that downgrades unavailable requested features during `vkCreateDevice()`
from `VK_ERROR_FEATURE_NOT_PRESENT` to a logged warning while still masking unsupported features
off the enabled feature set. Trades strict _Vulkan_ conformance for launchability of applications
that request fixed feature sets without checking availability.


---------------------------------------
#### MVK_CONFIG_TRACE_VULKAN_CALLS

##### Type: Enumeration
- `0`: No _Vulkan_ call logging.
- `1`: Log the name of each _Vulkan_ call when the call is entered.
- `2`: Log the name and thread ID of each _Vulkan_ call when the call is entered.
- `3`: Log the name of each _Vulkan_ call when the call is entered and exited.
  This effectively brackets any other logging activity within the scope of the _Vulkan_ call.
- `4`: Log the name and thread ID of each _Vulkan_ call when the call is entered, and name when exited.
  This effectively brackets any other logging activity within the scope of the _Vulkan_ call.
- `5`: Same as `3`, plus logs the time spent inside the _Vulkan_ function.
- `6`: Same as `4`, plus logs the time spent inside the _Vulkan_ function.

##### Default: `0`

Controls the information **MoltenVK** logs for each _Vulkan_ call made by the application.


---------------------------------------
#### MVK_CONFIG_UNTRACKED_VULKAN_RESOURCES

##### Type: Boolean
##### Default: `1`

Allocates non-external, non-host-visible `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` heaps, buffers,
and textures (including placement-sparse buffers and textures) with
`MTLHazardTrackingModeUntracked` when _Metal_ stage-fence barriers and `MTLEvent` multi-queue
semaphore synchronization are active. Swapchain images, `IOSurface`-backed images, imported or
exportable _Metal_ handles, opaque sparse buffers, single-queue semaphore devices, and internal
scratch/transfer pools remain `MTLHazardTrackingModeTracked`. Set to `0` to force
`MTLHazardTrackingModeTracked` on all resources.


---------------------------------------
#### MVK_CONFIG_USE_COMMAND_POOLING

##### Type: Boolean
##### Default: `1`

Controls whether **MoltenVK** should use pools to manage memory used when adding commands to command buffers.
If this setting is enabled, **MoltenVK** will use a pool to hold command resources for reuse during command execution.
If this setting is disabled, command memory is allocated and destroyed each time a command is executed.
This is a classic time-space trade off. When command pooling is active, the memory in the pool can be
cleared via a call to the `vkTrimCommandPoolKHR()` command.


---------------------------------------
#### MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS

##### Type: Boolean
##### Default: `1`

Controls whether **MoltenVK** should use _Metal_ argument buffers for resources defined in descriptor sets,
if _Metal_ argument buffers are supported on the platform. Using _Metal_ argument buffers dramatically
increases the number of buffers, textures and samplers that can be bound to a pipeline shader, and in most
cases improves performance.


---------------------------------------
#### MVK_CONFIG_USE_METAL_PRIVATE_API

##### Type: Boolean
##### Default: Value of `MVK_USE_METAL_PRIVATE_API`

If enabled, **MoltenVK** will _use_ private interfaces exposed by _Metal_ to implement _Vulkan_
features that are difficult to support otherwise.

Unlike `MVK_USE_METAL_PRIVATE_API`, this setting may be overridden at run time.

This option is not available unless **MoltenVK** was built with `MVK_USE_METAL_PRIVATE_API` set to `1`.


---------------------------------------
#### MVK_CONFIG_USE_MTLHEAP

##### Type: Enumeration
- `0`: Do not use `MTLHeap` for allocating resources.
- `1`: Use `MTLHeap` for allocating resources, where safe to do so. On AMD GPUs, this is the same as `0`, 
  due to potential challenges with `MTLHeap` usage on those platforms. On other GPUs this is the same as `2`.
- `2`: Use `MTLHeap` for allocating resources.

##### Default: `1`

Controls whether **MoltenVK** should use `MTLHeap` for allocating textures and buffers from device memory.
If this setting is active, **MoltenVK** will allocate a placement `MTLHeap` for each `VkDeviceMemory` instance, 
and allocate textures and buffers from that placement heap. If this parameter is not active, **MoltenVK** will 
allocate textures and buffers from general device memory.

Vulkan extension `VK_EXT_image_2d_view_of_3d` requires this parameter to be active, 
to allow aliasing of texture memory between the 3D image and the 2D view.

`VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` also requires this parameter to be active,
to allow aliasing of texture memory between the compressed image and the uncompressed view.
Note that this is only compatible with Apple GPUs.

To force `MTLHeap` to be used on AMD GPUs, set this parameter to `2`. 
To disable the use of `MTLHeap` on any GPU, set this parameter to `0`.


---------------------------------------
#### MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE

##### Type: Enumeration
- `0`: Limit _Vulkan_ to a single queue, with no explicit semaphore synchronization, and use _Metal's_ implicit
  guarantees that all operations submitted to a queue will give the same result as if they had been run in submission order.
- `1`: Use _Metal_ events (`MTLEvent`) when available on the platform, and where safe. This will revert to the same as `0` on some
  _NVIDIA_ GPUs and _Rosetta2_, due to potential challenges with `MTLEvents` on those platforms, or in older environments where
  `MTLEvents` are not supported.
- `2`: Always use _Metal_ events (`MTLEvent`) when available on the platform. This will revert to the same as `0` in older
  environments where `MTLEvents` are not supported.
- `3`: Use CPU callbacks upon GPU submission completion. This is the slowest technique, but allows multiple queues, compared to `0`.

##### Default: `1`

Determines the style used to implement _Vulkan_ semaphore (`VkSemaphore`) functionality in _Metal_.

In the special case of `VK_SEMAPHORE_TYPE_TIMELINE` semaphores, **MoltenVK** will always use
`MTLSharedEvent`, regardless of the value of this parameter.


---------------------------------------
#### MVK_CONFIG_LIVE_CHECK_ALL_RESOURCES

##### Type: Boolean
##### Default: `0`

Makes MoltenVK treat all descriptors as if they had `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` set.
Versions of MoltenVK with this flag are less forgiving of applications that bind descriptors that point to
destroyed objects, so this option can be used to temporarily work around any breakage that may have caused.
