# YamVK (`distal-eng/YamVK`)

Copyright (c) 2015-2026 [The Brenwill Workshop Ltd.](http://www.brenwill.com)  
Copyright (c) 2026 distal-eng (AI-generated; see [NOTICE](NOTICE))

**YamVK** (*"Yet Another MoltenVK"*) is an unofficial, Apple Silicon–focused (`Apple9+` GPU / hardware
ray-tracing) fork of [**MoltenVK**](https://github.com/KhronosGroup/MoltenVK) (`v1.4.2` baseline) designed
to run **modern Vulkan workloads** on macOS via Metal while working as a drop-in replacement for
CrossOver's MoltenVK fork (`libMoltenVK.dylib`).

> **Disclaimer:** **YamVK** is an independent, unofficial community fork maintained by `distal-eng`; it is
> not affiliated with, sponsored, or endorsed by The Khronos Group Inc. or The Brenwill Workshop Ltd., and
> is not a conformant Vulkan® implementation. *Vulkan* is a registered trademark of The Khronos Group Inc.;
> *MoltenVK* is a trademark of The Brenwill Workshop Ltd. / The Khronos Group Inc. Apple, macOS, iOS,
> iPadOS, visionOS, Metal, and MetalFX are trademarks of Apple Inc.; all other product and company names
> are trademarks of their respective holders.

### YamVK Highlights

- **Ray Tracing support** — hardware-accelerated `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`,
  `VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_maintenance1`, and `VK_KHR_pipeline_library` with
  3-tier pipeline lowering and `Apple10+` native intersection function tables.
- **MetalFX behind DLSS (similar to D3DMetal)** — native Apple `MetalFX` temporal & spatial upscaling
  exposed behind Vulkan DLSS / NGX via the included independent Dual-API NGX provider (`dlss/`).
- **Geometry shaders** — Vulkan `geometryShader` support compiled onto Metal compute & mesh stages (with
  adjacency topologies, multi-stream outputs, provoking-vertex, and `VK_EXT_transform_feedback` stream-out).
- **Mesh shaders** — full `VK_EXT_mesh_shader` task + mesh pipelines on Metal object & mesh stages,
  including dual-range indirect command buffers and slabbed large-grid dispatch.
- **Vulkan Descriptor Buffers (`VK_EXT_descriptor_buffer`)** — default-on hardware-accelerated
  descriptor buffers with per-layout sampler isolation, 16-byte sized UBO/SSBO descriptors,
  byte-extent inline uniform blocks, three-tier fast-path texel buffers, embedded immutable
  samplers, push-descriptor coexistence, and element-major multi-planar YCbCr support.
- **Native Metal 4 placement sparse resources & modern Vulkan features** — hardware `sparseBinding`
  placement heaps, `VK_KHR_dynamic_rendering_local_read`, `VK_KHR_fragment_shader_barycentric`,
  `VK_EXT_sampler_filter_minmax`, `samplerMipLodBias`, `shaderCullDistance`, `drawIndirectCount` up to
  `2^20`, and `VK_EXT_image_view_min_lod` (`Apple11`).
- **Major Apple Silicon TBDR, display, shader-compiler & pipeline-cache optimizations** — per-application
  Seal-Once persistent `MTLBinaryArchive` caching (eliminating cross-process Metal shader-cache lock
  contention), direct-to-display HDR10/HLG scanout with hardware FBC and `CAEDRMetadata` gating,
  TBDR dynamic-rendering pass coalescing, framebuffer-fetch subpass fusion, large-UBO `constant` to
  `const device` demotion, hybrid function-constant sampler specialization & guarded mip-0 `gather()`,
  default-on untracked hazard tracking, and barrier/copy/compute coalescing.
- **Lots and lots of other minor features, bug fixes, and performance optimizations** (see the complete
  76-item extension and feature table below).

### Why?

- Mac gaming, especially on `M3` and later Apple Silicon chips, is held back mostly by software that has
  not been written yet. I believe this is a case of *"if we build it, they will come"*, so I am making
  this contribution to the Mac gaming community.
- Upstream MoltenVK, as it stood at the inception of this project (summer 2026), was far from ready for
  modern Vulkan workloads.
- The arrival of frontier AI coding agents in 2026 made it possible for a strong engineer to actually pull
  this off.

### Goals

- Support **DOOM: The Dark Ages** with the lowest possible translation overhead.
- Work as a drop-in replacement for CrossOver's MoltenVK fork — this is why YamVK includes Geometry
  Shaders support, implemented via Metal Mesh & Compute Shaders.
- Build a high-quality and maximally performant Vulkan implementation for modern Vulkan games and apps.

### Non-Goals

- **Upstreaming anything.** Everything was built with strong engineering rigor and commits are structured
  so upstream can benefit, but I cannot afford the time to pursue upstreaming.
- **Further enabling DXVK, vkd3d-proton, and other non-Vulkan workloads.** While EzBench via DXVK was used
  during geometry shader development, stacking translation layers brings very real performance compromises
  that prevent users from getting the most out of their hardware.

### Minimum System Requirements

- **GPU:** `Apple9` GPU or later (Apple Silicon `M3` or `A17 Pro` chips and newer). Optimizations and
  features added on top of upstream MoltenVK do not all include fallback paths for older GPU families
  (`Apple7` M1, `Apple8` M2, or Intel Macs), so older GPUs are unsupported and may crash or fail pipeline
  creation. (`Apple10` and `Apple11` hardware features are enabled conditionally at runtime.)
- **OS:** `macOS`, `iOS`, `iPadOS`, or `visionOS` **27 or later** (required for Metal 4.1 / MSL 4.1
  compiler and runtime APIs; prebuilt binaries target OS 27, OS 26 is unsupported, and **Xcode 27+** is
  required to build from source).
- **CrossOver Bottles:** Best performance can only be achieved with **ARM64 bottles** (while universal
  `arm64` + `x86_64` binaries are provided for Rosetta compatibility, native ARM64 bottles avoid `x86_64`
  translation overhead).

### Primary Workloads

Workloads used for development and testing:

- **DOOM: The Dark Ages.** Looks and plays great; there should be no remaining visual artifacts.
- **EzBench Particles benchmark.** Used extensively for Geometry Shader development.
- **3DMark Solar Bay Extreme.** Renders the same as D3DMetal and should achieve similar scores.
- **3DMark Steel Nomad.**
- **GravityMark.** Used as a vertex-intensive benchmark and for developing Vulkan Mesh Shader support.
- **Petafab** by Sebastian Aaltonen. The game you can't ignore if you claim you're targeting modern Vulkan
  apps.

### AI-Generated Codebase Disclosure

**100% of the fork additions in YamVK were generated by AI coding agents.** The human maintainer
(`distal-eng`) did not hand-write a single line of code. Every fork-authored line of C++ and
Objective-C++ driver and shader-compiler logic, SPIR-V transformation passes, Metal shaders, and build
configuration was produced by AI coding agents under human-defined goals, architectural review, debugging
direction, and hardware/game QA — verified privately via an 80+-harness automated gate suite
(`-Werror=thread-safety`, Metal 4.0+/4.1 AIR compilation, 1,400+ shader-compiler corpus tests,
bare-Metal hardware probes, 2,000+ custom regression gates, and 30,000+ `VK-GL-CTS` cases) and
multi-pass agentic code review. See [`NOTICE`](NOTICE) for licensing and AI-provenance terms
(`Apache-2.0` with a `CC0-1.0` fallback).

### Added & Changed Vulkan Extensions and Features

| Extension / Feature | Change | Summary |
|---|---|---|
| `Apple Silicon Large-UBO Device Demotion` | Added | Demotes qualifying large Apple Silicon Uniform Block UBOs from the constant address space to read-only device memory to relieve 512-byte uniform register pressure and improve shader occupancy. |
| `BuiltInPosition` | Changed | Enables default-on `MVK_CONFIG_FORCE_POSITION_INVARIANT` (`invariant` qualifier on vertex, geometry, and mesh `[[position]]` outputs, keyed in `pipelineCacheUUID`) alongside AGX infinite-`w` sanitization to eliminate depth-prepass invariance mismatch artifacts under fast math. |
| `depthBounds` | Changed | Enables hardware depth-bounds testing on `Apple10+` GPUs with clamped bounds and adds opt-in no-op feature advertisement via `MVK_CONFIG_FORCE_DEPTH_BOUNDS` on `Apple9`. |
| `drawIndirectCount` | Added | Enables Vulkan 1.2 `vkCmdDrawIndirectCount` and `vkCmdDrawIndexedIndirectCount` via GPU-clamped pooled and chunked Multi-ICB translation with render-pass prologue and secondary command-buffer hoisting. |
| `geometryShader` | Added | Compiles Vulkan geometry shaders onto Metal compute and mesh stages via modular SPIR-V transform passes with instancing, multi-stream outputs, adjacency topologies, primitive restart, `LAST_VERTEX` provoking-vertex support, and spec-compliant limits. |
| `maxComputeWorkGroupCount` | Changed | Raises the reported per-axis compute workgroup count limit to `0x3FFFFFFF` (`1,073,741,823`, non-power-of-two) for Vulkan compute dispatch limit conformance. |
| `maxDrawIndirectCount` | Changed | Raises `maxDrawIndirectCount` to `1,048,576` (`2^20`) across direct, mesh, and chunked Multi-ICB indirect draws with GPU grid clamping and bounded command-pool sizing. |
| `mipmapPrecisionBits` | Changed | Reports `mipmapPrecisionBits = 6` to match Apple Silicon hardware explicit-LOD sampling precision. |
| `Native MetalFX Temporal Upscaling (Vulkan NGX/DLSS Bridge)` | Added | Bridges Vulkan DLSS/NGX upscaling onto native Apple MetalFX temporal and spatial scalers (with Catmull-Rom compute fallback) via an included independent Dual-API NGX provider under `dlss/` and default-on `MVK_CONFIG_METALFX_UPSCALE_ENABLED` on macOS and iOS. |
| `occlusionQueryPrecise` | Changed | Fixes the `MVKVisibilityBuffer` fence-half wrap boundary check and guards occlusion query result reads against nil visibility buffers. |
| `robustBufferAccess` | Changed | Enforces per-descriptor `spvDescMeta` bounds clamping, device-zero SSBO robust loads, and vertex-input bounds clamping behind permanent default-off opt-in `MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS`. |
| `samplerMipLodBias` | Added | Emulates `VkSamplerCreateInfo::mipLodBias` in shaders on pre-`Apple10` GPUs with hybrid `[[function_constant]]` specialization behind default-on `MVK_CONFIG_EMULATE_SAMPLER_LOD_BIAS` and uses native `MTLSamplerDescriptor.lodBias` on `Apple10+`. |
| `shaderBufferInt64Atomics` | Added | Lowers unused-result 64-bit unsigned min/max buffer atomics natively on `Apple9+` and emulates full 64-bit buffer atomics behind permanent default-off `MVK_CONFIG_EMULATE_INT64_ATOMICS` via a device-gated `simd_ballot`-coalesced lock table with `Apple11` forward-progress hints. |
| `shaderCullDistance` | Added | Enables `shaderCullDistance` (`maxCullDistances = 8`) via a dedicated SPIR-V clip-plane saturation pass on vertex pipelines and per-primitive `CullPrimitiveEXT` culling on geometry and mesh pipelines. |
| `shaderInt64` | Changed | Lowers 64-bit integer stage inputs and outputs across vertex, mesh, and fragment interfaces (`uint2`/`uint4` splitting, including `PerVertexKHR`) alongside 64-bit subgroup operations. |
| `shaderSharedFloat32AtomicAdd` | Added | Enables native Metal 4.1 (`MSL 4.1`) threadgroup 32-bit float atomic addition alongside `uint`-bitcast threadgroup float load, store, and exchange lowering. |
| `sparseBinding` | Changed | Implements native Metal 4 placement-sparse buffers and textures with exact 64 KiB physical sparse-alias scoping, occlusion-query flush on split, `MTLStageResourceState` barriers, coalesced `vkQueueBindSparse` mappings, and external-memory requirement reconciliation. |
| `VK_EXT_buffer_device_address` | Changed | Shares the interval-tree `MVKAddressMap`, generation-checked pointer lookup table, packed `PhysicalStorageBuffer` pointer-escape canonicalization, and `__may_alias__` TBAA fixes with `VK_KHR_buffer_device_address`. |
| `VK_EXT_calibrated_timestamps` | Changed | Propagates `VK_INCOMPLETE` from `vkGetPhysicalDeviceCalibrateableTimeDomainsEXT` on truncated output arrays, maps mesh/task/geometry render-pass timestamp stages conservatively, and defers `vkCmdCopyQueryPoolResults` timestamp writes until command-buffer completion. |
| `VK_EXT_depth_clip_control` | Changed | Propagates `negativeOneToOne` clip-space depth-range fixup (`fixup_clipspace`) through `VK_EXT_mesh_shader` and Geometry-to-Mesh pipelines in addition to vertex pipelines. |
| `VK_EXT_descriptor_buffer` | Added | Implements default-on hardware descriptor buffers (`MVK_CONFIG_ENABLE_DESCRIPTOR_BUFFER=1`) with per-layout sampler isolation, 16-byte sized UBO/SSBO descriptors, byte-extent inline uniform blocks, three-tier cached texel-view fast paths, embedded immutable samplers, push-descriptor coexistence, and element-major multi-planar YCbCr bindings. |
| `VK_EXT_descriptor_indexing` | Changed | Extends Metal argument-buffer descriptor indexing with acceleration-structure update-after-bind descriptors, variable-count sizing, aliased combined image-samplers, `IOSurface` residency tracking, and six-stage aggregate limits. |
| `VK_EXT_external_memory_metal` | Changed | Splits import and export memory handle-type flags, enforces `EXPORTABLE_BIT` strictly on export, hardens `vkGetMemoryMetalHandlePropertiesEXT` validation, fixes `MTLHEAP_BIT_EXT` import and imported `MTLTexture` retain lifetimes, and reconciles sparse dedicated-allocation requirements. |
| `VK_EXT_hdr_metadata` | Changed | Gates `CAEDRMetadata` attachment via `MVK_CONFIG_HDR_METADATA_TONEMAPPING` (default `SDR_DISPLAY`) to preserve direct-to-display HDR10/HLG scanout without WindowServer HDR compositing, clears stale EDR metadata on recreate, and adds format-aware optical output scaling and `HLGMetadata` support. |
| `VK_EXT_host_image_copy` | Changed | Fixes subresource `arrayPitch` initialization, placement-heap offset alignment, aliased self-copy hazards, packed depth-stencil transfer reporting, and `identicalMemoryLayout` queries. |
| `VK_EXT_image_2d_view_of_3d` | Changed | Fixes `MVKImageViewPlane` Metal texture-view reuse across heap-aliased 2D-array views of 3D images and block-texel views so derived views are recycled rather than leaked per use. |
| `VK_EXT_image_view_min_lod` | Added | Implements `VkImageViewMinLodCreateInfoEXT` via native `MTLTextureViewDescriptor.minLOD` clamping on `Apple11` GPUs. |
| `VK_EXT_inline_uniform_block` | Changed | Hardens inline uniform block descriptor-pool allocation, reset accounting, and update-after-bind descriptor updates, and adds byte-extent inline uniform block lowering with load-pressure-gated `const device` promotion for descriptor buffers. |
| `VK_EXT_load_store_op_none` | Changed | Translates `VK_ATTACHMENT_STORE_OP_NONE_EXT` and read-only depth/stencil attachments to `MTLStoreActionDontCare` on Apple Silicon TBDR hardware to elide redundant tile-memory store writebacks. |
| `VK_EXT_mesh_shader` | Added | Implements task and mesh shader pipelines on Metal object and mesh stages (`MSL 4.0+`), including direct `metal::mesh` emission, threadgroup-shadow payload atomics, dual-range ICB indirect draws, secondary command-buffer hoisting, and slabbed large-grid dispatch. |
| `VK_EXT_pipeline_creation_cache_control` | Changed | Adds `MTLBinaryArchive`-backed pipeline serialization (`MVKBinaryArchiveGate` reader-writer concurrency, async archive registration, lazy sampler TwinSlot archive persistence, and bounds-checked cache deserialization), a default-on per-application Seal-Once persistent Metal binary archive cache (`MVK_CONFIG_PERSISTENT_PIPELINE_CACHE`), non-macro specialized function-constant caching, bounded 64 MiB lazy SPIR-V retention, leaf device-lock narrowing, and overcommit worker queues. |
| `VK_EXT_pipeline_robustness` | Changed | Always honors per-pipeline stage buffer bounds clamping and vertex-input stride/range clamping when requested via `VkPipelineRobustnessCreateInfo`, independent of `MVK_CONFIG_ENABLE_ROBUST_BUFFER_ACCESS`. |
| `VK_EXT_primitive_topology_list_restart` | Changed | Decouples vertex primitive-restart state tracking from `MVK_USE_METAL_PRIVATE_API` and routes strip/fan restart indices through a multi-threadgroup SIMD scan-and-gather pass on geometry-emulated pipelines. |
| `VK_EXT_provoking_vertex` | Changed | Propagates `VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT` flat-interpolation vertex selection into Geometry-to-Mesh lowered pipelines alongside adjacency topology support. |
| `VK_EXT_robustness2` | Changed | Aligns `robustBufferAccess2` and `nullDescriptor` feature reporting strictly with hardware-verifiable Metal guarantees while retaining `robustImageAccess2` on Apple GPUs. |
| `VK_EXT_sampler_filter_minmax` | Changed | Enables min/max sampler reduction on `Apple9` GPUs via default-on lazy-twin shader emulation (`MVK_CONFIG_EMULATE_SAMPLER_REDUCTION`) accelerated by hybrid `[[function_constant]]` specialization and a guarded mip-0 `gather()` fast path while executing natively via `MTLSamplerDescriptor.reductionMode` on `Apple10+`. |
| `VK_EXT_scalar_block_layout` | Changed | Fixes nested scalar-layout struct and array repacking, non-value buffer and `Workgroup` array lowering, and `OpSpecConstantOp` array extraction in `SPIRV-Cross`. |
| `VK_EXT_shader_demote_to_helper_invocation` | Changed | Fixes fragment helper-invocation demotion interactions with subgroup operations and discard-state tracking in generated MSL. |
| `VK_EXT_subgroup_size_control` | Changed | Raises Apple Silicon `minSubgroupSize` to `32`, advertises compute, task, and mesh stages in `subgroupSupportedStages` and `requiredSubgroupSizeStages`, and hardens non-uniform ballot, shuffle, broadcast, and reduction lowering with `spvSgArg` CSE protection. |
| `VK_EXT_transform_feedback` | Added | Implements stream-out capture, counter buffers, pause/resume, multi-stream geometry shader stream-out with GPU-indirect XFB compaction, `vkCmdDrawIndirectByteCountEXT`, and transform-feedback stream queries. |
| `VK_EXT_vertex_attribute_divisor` | Changed | Fixes zero-divisor base-instance offset indexing across direct, indirect, and Geometry-to-Mesh draws alongside unaligned vertex attribute strides, wide formats, and guard buffer bindings. |
| `VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` | Changed | Enables bit-exact `VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT` for `RGB9E5Float` render targets on Apple Silicon and suppresses writes under alpha-only color write masks. |
| `VK_KHR_16bit_storage` | Changed | Fixes 16-bit stage input/output interface width adaptation and 8-bit/16-bit `std140`/`std430` padded struct and array layout lowering in `SPIRV-Cross`. |
| `VK_KHR_acceleration_structure` | Added | Implements hardware BLAS and TLAS builds, updates, GPU-timeline serialization, compacted-size queries, overlap-safe copies, vectorized `CopyVertices`, and `PreferFastIntersection` hints. |
| `VK_KHR_buffer_device_address` | Changed | Replaces linear buffer GPU-address scans with an interval-tree `MVKAddressMap` and generation-checked lookup table, and fixes `PhysicalStorageBuffer` alignment packing, pointer-escape casts, and `__may_alias__` TBAA aliasing. |
| `VK_KHR_calibrated_timestamps` | Changed | Propagates `VK_INCOMPLETE` from `vkGetPhysicalDeviceCalibrateableTimeDomainsKHR` on truncated output arrays, maps mesh/task/geometry render-pass timestamp stages conservatively, and defers `vkCmdCopyQueryPoolResults` timestamp writes until command-buffer completion. |
| `VK_KHR_create_renderpass2` | Changed | Fuses compatible multi-subpass color input attachments onto native Metal framebuffer fetch, elides read-only depth/stencil `BY_REGION` barriers, and materializes on-demand memoryless attachments safely. |
| `VK_KHR_deferred_host_operations` | Changed | Wires deferred-operation handle acceptance and synchronous `VK_OPERATION_NOT_DEFERRED_KHR` completion semantics into ray-tracing pipeline and acceleration-structure commands. |
| `VK_KHR_descriptor_update_template` | Changed | Eliminates use-after-free hazards in pooled `vkCmdPushDescriptorSetWithTemplateKHR` commands by deep-copying `pNext` structures and retaining referenced handles until execution completes. |
| `VK_KHR_driver_properties` | Changed | Reports `driverName = "YamVK"` and `driverInfo = "1.0 (MoltenVK 1.4.2 fork)"` while keeping `VK_DRIVER_ID_MOLTENVK` by default, and adds opt-in `MVK_CONFIG_SPOOF_*` device/driver identity and `MVK_CONFIG_SUPPRESS_DEVICE_LUID` overrides on app queries while keeping real Apple hardware IDs internally. |
| `VK_KHR_dynamic_rendering` | Changed | Fixes unused/omitted attachment format hazards, elides empty attachmentless render-pass layers with a 64M-tile fail-closed guard, and coalesces compatible same-command-buffer sequential dynamic rendering passes on Apple Silicon TBDR. |
| `VK_KHR_dynamic_rendering_local_read` | Changed | Executes dynamic rendering local-read passes natively via in-encoder Metal framebuffer fetch (`MSLFramebufferFetchSlotMap`, keyed in `pipelineCacheUUID`) with accurate sparse color-attachment count and output-mask tracking. |
| `VK_KHR_fragment_shader_barycentric` | Changed | Lowers `PerVertexKHR` inputs natively via Metal 4 `vertex_value` (including 64-bit integer `uint2`/`uint4` splitting) and fixes `FragmentBarycentricKHR` interpolation across fragment, mesh, and geometry-emulated raster pipelines. |
| `VK_KHR_load_store_op_none` | Changed | Translates `VK_ATTACHMENT_STORE_OP_NONE_KHR` and read-only depth/stencil attachments to `MTLStoreActionDontCare` on Apple Silicon TBDR hardware to eliminate wasted tile-memory store bandwidth. |
| `VK_KHR_maintenance4` | Changed | Harmonizes unwritten and base-type-mismatched fragment shader `user(locnN)` inputs against previous-stage outputs via a dedicated SPIR-V bitcast and zero-constant pass so Metal PSO compilation succeeds. |
| `VK_KHR_maintenance5` | Changed | Handles invalid inline `VkShaderModuleCreateInfo` pipeline-stage payloads via clean early exit alongside concurrent binary-archive hydration and bounded lazy SPIR-V retention. |
| `VK_KHR_maintenance6` | Changed | Wires `vkCmdBindDescriptorSets2` dynamic buffer offsets and descriptor bindings across ray-tracing and mesh pipelines. |
| `VK_KHR_pipeline_library` | Added | Adds ray-tracing pipeline library compilation, shader-group retention, and final pipeline linking. |
| `VK_KHR_push_descriptor` | Changed | Retains pushed image, buffer, and acceleration-structure handles, deep-copies write `pNext` chains across pooled command-buffer recording, and lazily promotes overflowing non-RT push descriptor sets onto argument-buffer twins. |
| `VK_KHR_ray_query` | Added | Implements inline `rayQueryEXT` hardware BVH traversal across compute, fragment, vertex, mesh, and ray-tracing stages with helper-function flag forwarding, stateless AABB culling, and software BVH fallback inside any-hit and intersection shaders. |
| `VK_KHR_ray_tracing_maintenance1` | Added | Adds `rayTracingMaintenance1`, `vkCmdTraceRaysIndirect2KHR` indirect trace dispatch, `CullMaskKHR` builtin lowering, and acceleration-structure synchronization stages. |
| `VK_KHR_ray_tracing_pipeline` | Added | Implements 3-tier structural ray-tracing pipeline lowering (per-CHIT outlining, acyclic callable monolithic inlining, hybrid hot-RayGen + VFT fallback with persistent RayGen telemetry, and pure VFT), hardware intersection function table dual-kind traversal, compact IFB, capture-safe VFT dispatch cleanup, RT dynamic offsets, and procedural AABBs. |
| `VK_KHR_robustness2` | Changed | Synchronizes `KHR_robustness2` feature advertisement with `EXT_robustness2` so only hardware-backed robustness guarantees are exposed. |
| `VK_KHR_shader_atomic_int64` | Added | Advertises `VK_KHR_shader_atomic_int64` behind permanent opt-in `MVK_CONFIG_EMULATE_INT64_ATOMICS`, isolating lock-table buffer and residency allocation strictly to devices enabling `shaderBufferInt64Atomics`. |
| `VK_KHR_shader_draw_parameters` | Changed | Propagates `gl_DrawID` and `DrawIndex` across task, mesh, Geometry-to-Mesh, and pooled `MTLIndirectCommandBuffer` multi-draw indirect dispatches. |
| `VK_KHR_shader_float_controls` | Changed | Fixes `SPIRV-Cross` MSL lowering of `OpFOrdNotEqual` so `NaN` operands evaluate to `false` per IEEE-754 and Vulkan float-controls semantics. |
| `VK_KHR_shader_subgroup_extended_types` | Changed | Implements 64-bit integer and floating-point subgroup operations, dual-regime active-lane bitwise/min/max scans, dynamic-mask shuffles, and `±INF`-exact clustered `FMin`/`FMax` across compute, fragment, task, and mesh stages. |
| `VK_KHR_swapchain` | Changed | Prioritizes Apple hardware-FBC Direct-scanout HDR formats (`BGR10A2Unorm` and `RGBA16Float`) ahead of `RGB10A2Unorm`, clears stale `CAMetalLayer` EDR state on recreate, and adds `MVK_CONFIG_PRESENT_STRICT`, default-on `MVK_CONFIG_PRESENT_LATE`, and `MVK_CONFIG_IMMEDIATE_DRAWABLE_SLACK` to prevent presentation reordering and drawable starvation. |
| `VK_KHR_synchronization2` | Changed | Enables default-on `MTLHazardTrackingModeUntracked` resources, transitive `MTLFence` pruning, directional `TOP_OF_PIPE`/`BOTTOM_OF_PIPE` and blit-encoder barrier deferral, subsumed compute barrier and unbarriered inline `vkCmdCopyBuffer` membar elision, and inline compute coalescing. |
| `VK_KHR_timeline_semaphore` | Changed | Hardens `MTLSharedEvent` timeline semaphore signaling, pre-scanned `vkWaitForFences` fast paths, sticky `VK_ERROR_DEVICE_LOST` waiter wakeups, and multi-batch queue submission ordering. |
| `VK_KHR_variable_pointers` | Changed | Adds a fixed-point `StorageBuffer` pointer qualifier solver, packed `PhysicalStorageBuffer` pointer-escape canonicalization, and cross-storage-class `Volatile`/`Coherent` qualification in `SPIRV-Cross`. |
| `VK_KHR_vertex_attribute_divisor` | Changed | Mirrors the zero-divisor indirect `firstInstance` and unaligned vertex stride fixes across the promoted `KHR` vertex-divisor path. |
| `VK_KHR_vulkan_memory_model` | Changed | Lowers Vulkan Memory Model acquire, release, acquire-release, and sequentially consistent atomics and `OpMemoryBarrier` onto Metal `atomic_thread_fence` primitives alongside Apple Silicon AGX two-domain texture WAR/WAW fences. |
| `VK_NV_mesh_shader` | Added | Conditionally advertises fail-safe NV mesh-shader entry points with zeroed feature bits when NVIDIA vendor and driver spoofing plus MetalFX upscaling are active so Streamline-enabled apps fall back cleanly onto `VK_EXT_mesh_shader`. |
| `VK_NVX_binary_import` | Added | Conditionally exposes fail-safe Vulkan Streamline discovery entry points when NVIDIA vendor spoofing and MetalFX upscaling are enabled on MetalFX-capable devices. |
| `VK_NVX_image_view_handle` | Added | Conditionally exposes fail-safe image-view handle query entry points alongside `VK_NVX_binary_import` for Vulkan Streamline device creation compatibility. |

### How Do I Use This?

1. **Option 1 — Official Prebuilt Binaries ([GitHub Releases](https://github.com/distal-eng/YamVK/releases)):**
   Official release archives (`YamVK-<version>-macOS-universal.zip`, containing universal `arm64` + `x86_64`
   `libMoltenVK.dylib`, `MoltenVK_icd.json`, and the `dlss/` NGX bridge `_nvngx.dll` / `nvngx.dll`)
   are published alongside `SHA256SUMS.txt` on the [**GitHub Releases**](https://github.com/distal-eng/YamVK/releases)
   page (git repositories remain source-only). Release binaries are built from the exact tagged commits and
   **ad-hoc signed (`-`)** with no Apple Developer certificate or notarization:
   - Only download binaries from official `distal-eng` GitHub Releases, and verify integrity with
     `shasum -a 256 -c SHA256SUMS.txt`.
   - Download via `curl -LO` or `gh release download` to avoid browser quarantine, or clear macOS Gatekeeper
     quarantine after unzipping a browser download:
     `xattr -dr com.apple.quarantine <extracted-dir>`.
2. **Option 2 — Build from Source (Recommended with an AI Coding Agent):**
   Open a local clone in your preferred AI coding agent (**Claude Code**, **Cursor**, **Codex**, etc.)
   and have it drive the build and CrossOver setup:
   - **In this repository:** Point your agent at the [Building **MoltenVK**](#building) instructions below and
     [**`Docs/MoltenVK_Configuration_Parameters.md`**](Docs/MoltenVK_Configuration_Parameters.md) to fetch
     dependencies (`./fetchDependencies --macos`) and build
     `Package/Latest/MoltenVK/dylib/macOS/libMoltenVK.dylib` (`make macos`).
   - **In the companion tooling repository ([`distal-eng/YamVK-Tools`](https://github.com/distal-eng/YamVK-Tools)):**
     Clone the companion repo alongside this one for step-by-step **CrossOver build & deployment guides** (`Docs/`),
     ready-to-run **AI agent skills** (`Docs/skills/build-and-push-to-crossover/`,
     `Docs/skills/enable-game-with-yamvk/`), and per-game profiles, launch helpers (including the 3DMark Solar
     Bay Extreme & Steel Nomad CLI runner), and Win64/ARM64 compatibility shims under `games/<game>/`.

---

## Upstream MoltenVK Documentation


Table of Contents
-----------------

- [Introduction to **MoltenVK**](#intro)
- [Developing Vulkan Applications on *macOS, iOS, tvOS, and visionOS*](#developing_vulkan)
	- [Using the *Vulkan SDK*](#sdk)
	- [Using MoltenVK Directly](#download)
- [Fetching **MoltenVK** Source Code](#install)
- [Building **MoltenVK**](#building)
	- [Building With _Xcode_](#xcode_build)
	- [Building From the Command Line](#command_line_build)
	- [Hiding _Vulkan_ API Symbols](#hiding_vulkan_symbols)
	- [Accessing _Metal_ Private API Calls](#metal_private_api)
	- [Install *MoltenVK* to Replace The _Vulkan SDK_ `libMoltenVK.dylib`](#install_vksdk)
- [Running **MoltenVK** Demo Applications](#demos)
- [Using **MoltenVK** in Your Application](#using)
- [**MoltenVK** and *Vulkan* Compliance](#compliance)
- [Getting Support](#support)
- [Contributing to **MoltenVK** Development](#contributing)



<a name="intro"></a>
Introduction to MoltenVK
------------------------

**MoltenVK** is a layered implementation of [*Vulkan 1.4*](https://www.khronos.org/vulkan)
graphics and compute functionality, that is built on Apple's [*Metal*](https://developer.apple.com/metal)
graphics and compute framework on *macOS*, *iOS*, *tvOS*, and *visionOS*. **MoltenVK** allows
you to use *Vulkan* graphics and compute functionality to develop modern, cross-platform,
high-performance graphical games and applications, and to run them across many platforms,
including *macOS*, *iOS*, *tvOS*, *visionOS*, *Simulators*, and *Mac Catalyst*,
and all *Apple* architectures, including *Apple Silicon*.

*Metal* uses a different shading language, the *Metal Shading Language (MSL)*, than
*Vulkan*, which uses *SPIR-V*. **MoltenVK** automatically converts your *SPIR-V* shaders
to their *MSL* equivalents.

To provide *Vulkan* capability to the *macOS*, *iOS*, *tvOS*, and *visionOS* platforms,
**MoltenVK** uses *Apple's* publicly available API's, including *Metal*. **MoltenVK**
does **_not_** use any private or undocumented API calls or features, so your app will
be compatible with all standard distribution channels, including *Apple's App Store*.

The **MoltenVK** runtime package contains two products:

- **MoltenVK** is a implementation of an almost-complete subset of the
  [*Vulkan 1.4*](https://www.khronos.org/vulkan) graphics and compute API.

- **MoltenVKShaderConverter** converts *SPIR-V* shader code to *Metal Shading Language (MSL)* shader code.
  The converter is embedded in the **MoltenVK** runtime to automatically convert *SPIR-V* shaders
  to their *MSL* equivalents. In addition, the *SPIR-V* converter is packaged into a stand-alone command-line
  `MoltenVKShaderConverter` *macOS* tool for converting shaders at development time from the command line.



<a name="developing_vulkan"></a>
Developing *Vulkan* Applications for *macOS, iOS, tvOS, and visionOS*
---------------------------------------------------------------------

<a name="sdk"></a>
### Using the *Vulkan SDK*

The recommended method for developing a *Vulkan* application for *macOS* is to use the
[*Vulkan SDK*](https://vulkan.lunarg.com/sdk/home).

The *Vulkan SDK* includes a **MoltenVK** runtime library for *macOS*. *Vulkan* is a layered
architecture that allows applications to add additional functionality without modifying the
application itself. The *Validation Layers* included in the *Vulkan SDK* are an essential debugging
tool for application developers because they identify inappropriate use of the *Vulkan API*.
If you are developing a *Vulkan* application for *macOS*, it is highly recommended that you use the
[*Vulkan SDK*](https://vulkan.lunarg.com/sdk/home) and the **MoltenVK** library included in it.
Refer to the *Vulkan SDK [Getting Started](https://vulkan.lunarg.com/doc/sdk/latest/mac/getting_started.html)*
document for more info.

Because **MoltenVK** supports the `VK_KHR_portability_subset` extension, when using the
*Vulkan Loader* from the *Vulkan SDK* to run **MoltenVK** on *macOS*, the *Vulkan Loader*
will only include **MoltenVK** `VkPhysicalDevices` in the list returned by
`vkEnumeratePhysicalDevices()` if the `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`
flag is enabled in `vkCreateInstance()`. See the description of the `VK_KHR_portability_enumeration`
extension in the *Vulkan* specification for more information about the use of the
`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` flag.

<a name="download"></a>
### Using MoltenVK Directly

If you are developing a *Vulkan* application for *iOS*, *tvOS*, or *visionOS*, or are
developing a *Vulkan* application for *macOS* and want to use a different version or
build of the **MoltenVK** runtime library than provided in the *macOS Vulkan SDK*,
you can access a pre-built MoltenVK binary library from the **MoltenVK** repository, by
[selecting a repository commit from the list](https://github.com/KhronosGroup/MoltenVK/actions),
and downloading the associated **MoltenVK** runtime library artifact.

Finally, if you want a customized build of **MoltenVK**, you can follow the [instructions below](#install)
to create a **MoltenVK** runtime library by fetching and building the **MoltenVK** source code.

To learn how to integrate the **MoltenVK** runtime library into a game or application,
see the [`MoltenVK_Runtime_UserGuide.md `](Docs/MoltenVK_Runtime_UserGuide.md)
document in the `Docs` directory.



<a name="install"></a>
Fetching **MoltenVK** Source Code
---------------------------------

To fetch **MoltenVK** source code, clone this `MoltenVK` repository, and then run the
`fetchDependencies` script to retrieve and build several external open-source libraries
on which **MoltenVK** relies:

1. Ensure you have `cmake` and `python3` installed:

		brew install cmake
		brew install python3

   For faster dependency builds, you can also optionally install `ninja`:

		brew install ninja

2. Clone the `MoltenVK` repository:

		git clone https://github.com/KhronosGroup/MoltenVK.git

3. Retrieve and build the external libraries:

		cd MoltenVK
		./fetchDependencies [platform...]

When running the `fetchDependencies` script, you must specify one or more platforms
for which to build the external libraries. The platform choices include:

	--all
	--macos
	--ios
	--iossim
	--maccat
	--tvos
	--tvossim

You can specify multiple of these selections. The result is a single `XCFramework`
for each external dependency library, with each `XCFramework` containing binaries for
each of the requested platforms.

The `--all` selection is the same as entering all of the other platform choices,
and will result in a single `XCFramework` for each external dependency library,
with each `XCFramework` containing binaries for all supported platforms and simulators.

Running `fetchDependencies` repeatedly with different platforms will accumulate targets
in the `XCFramework`, if the `--keep-cache` option is used on each invocation.

For more information about the external open-source libraries used by **MoltenVK**,
see the [`ExternalRevisions/README.md`](ExternalRevisions/README.md) document.


<a name="building"></a>
Building **MoltenVK**
-------------------

During building, **MoltenVK** references the latest *Apple SDK* frameworks. To access these frameworks,
and to avoid build errors, be sure to use the latest publicly available version of *Xcode*.

MoltenVK currently supports being built with *Xcode 15.0.1* or later. Support is based on the
earliest version of Xcode that can be verified in CI workflows.

Once built, the **MoltenVK** libraries can be run on *macOS*, *iOS*, *tvOS*, or *visionOS* devices
that support *Metal*,or on the *Xcode* *iOS Simulator*, *tvOS Simulator*, or *visionOS Simulator*.

- The minimum runtime OS versions are indicated in the _Deployment Target_ build settings in `MoltenVK.xcodeproj`.
- Information on *macOS* devices that are compatible with *Metal* can be found in
  [this article](http://www.idownloadblog.com/2015/06/22/how-to-find-mac-el-capitan-metal-compatible).
- Information on *iOS* devices that are compatible with *Metal* can be found in
  [this article](https://developer.apple.com/library/content/documentation/DeviceInformation/Reference/iOSDeviceCompatibility/HardwareGPUInformation/HardwareGPUInformation.html).


<a name="xcode_build"></a>
### Building With _Xcode_

The `MoltenVKPackaging.xcodeproj` *Xcode* project contains targets and schemes to build
and package the entire **MoltenVK** runtime distribution package, or to build individual
**MoltenVK** or **MoltenVKShaderConverter** components.

To build a **MoltenVK** runtime distribution package, suitable for testing and integrating into an app,
open `MoltenVKPackaging.xcodeproj` in *Xcode*, and use one of the following *Xcode Schemes*, depending
on whether you want a **_Release_** or **_Debug_** configuration, and whether you want to build for all
platforms, or just one platform (in **_Release_** configuration):

- **MoltenVK Package**
- **MoltenVK Package (Debug)**
- **MoltenVK Package (macOS only)**
- **MoltenVK Package (iOS only)**
- **MoltenVK Package (tvOS only)**
- **MoltenVK Package (visionOS only)**  _(requires Xcode 15+)_

Each of these`MoltenVKPackaging.xcodeproj` *Xcode* project *Schemes* puts the resulting packages in the
`Package` directory, creating it if necessary. This directory contains separate `Release` and `Debug`
directories, holding the most recent **_Release_** and **_Debug_** builds, respectively.

_**Note:**_ Due to technical limitations in the dynamic library build tools, dynamic frameworks and libraries cannot be created
for the _tvOS Simulator_, or _MacCatalyst_ platforms. Static frameworks are created for these, and all other, platforms.

A separate `Latest` directory links to  the most recent build, regardless of whether it was a **_Release_**
or **_Debug_** build. Effectively, the `Package/Latest` directory points to whichever of the `Package/Release`
or `Package/Debug` directories was most recently updated.

With this packaging structure, you can follow the [instructions below](#using) to link your application
to the **MoltenVK** libraries and frameworks in the `Package/Latest` directory, to provide the flexibility
to test your app with either a **_Debug_** build, or a higher-performance **_Release_** build.


<a name="command_line_build"></a>
### Building From the Command Line

If you prefer to build **MoltenVK** from the command line, or to include the activity in a larger build script,
you can do so by executing a command similar to the following command within the `MoltenVK` repository folder,
and identifying one of the *Xcode Schemes* from the list above. For example, the following command will build
**MoltenVK** in the **_Debug_** configuration for *macOS* only:

	xcodebuild build -quiet -project MoltenVKPackaging.xcodeproj -scheme "MoltenVK Package (macOS only)" -configuration "Debug"

Alternately, you can use the basic `Makefile` in the `MoltenVK` repository folder to build **MoltenVK**
from the command line. The following `make` targets are provided:

	make
	make all
	make macos
	make ios
	make iossim
	make maccat
	make tvos
	make tvossim
	
	make all-debug
	make macos-debug
	make ios-debug
	make iossim-debug
	make maccat-debug
	make tvos-debug
	make tvossim-debug
	
	make clean
	make install

- Running `make` repeatedly with different targets will accumulate binaries for these different targets.
- The `all` target executes all platform targets.
- The `all` target is the default target. Running `make` with no arguments is the same as running `make all`.
- The `*-debug` targets build the binaries using the **_Debug_** configuration.
- The `install` target will copy the most recently built `Package/Latest/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib`
  into the `/usr/local/lib` system directory on your computer. Since `/usr/local/lib` is protected, you will generally
  need to run it as `sudo make install` and enter your password. The `install` target does not build **MoltenVK**,
  and you need to run `make macos` or `make macos-debug` first.

The `make` targets all require that *Xcode* is installed on your system.

_**Note:**_ Due to technical limitations within _Xcode_, a dynamic framework is not created for the _MacCatalyst_ platform.

Building from the command line creates the same `Package` folder structure described above when
building from within *Xcode*.

When building from the command line, you can set any of the build settings documented
in the `MoltenVK_Configuration_Parameters.md` file, by passing them in the command line,
as in the following examples:

	make MVK_CONFIG_LOG_LEVEL=0
or
	make macos MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=1

...etc.


<a name="hiding_vulkan_symbols"></a>
### Hiding _Vulkan_ API Symbols

You can optionally build **MoltenVK** with the _Vulkan_ API static call symbols (`vk*`) hidden, to avoid 
library linking conflicts when statically bound to a _Vulkan_ loader that also exports identical symbols.

To do so, when building **MoltenVK**, set the build setting `MVK_HIDE_VULKAN_SYMBOLS=1`.
This build setting can be set in the `MoltenVK.xcodeproj` *Xcode* project, or it can be 
included in any of the `make` command-line build commands [mentioned above](#command_line_build).

With `MVK_HIDE_VULKAN_SYMBOLS=1`, the _Vulkan_ `vkGetInstanceProcAddr()` call remains
statically bound, to provide the application with the ability to retrieve the remaining
_Vulkan_ API calls as function pointers.


<a name="metal_private_api"></a>
### Accessing _Metal_ Private API Calls

You can optionally build **MoltenVK** with access to private _Metal_ API calls, also known
as "Service Provider Interfaces" (SPIs). Doing so will allow **MoltenVK** to extend its
functionality by using certain private _Metal_ API calls, but it will also disqualify the
app from being distributed via _Apple_ App Stores.

To do so, when building **MoltenVK**, set the build setting `MVK_USE_METAL_PRIVATE_API=1`.
This build setting can be set in the `MoltenVK.xcodeproj` *Xcode* project, or it can be 
included in any of the `make` command-line build commands [mentioned above](#command_line_build).

Functionality added with `MVK_USE_METAL_PRIVATE_API` enabled includes:
- `VkPhysicalDeviceFeatures::wideLines`
- `VkPhysicalDeviceFeatures::logicOp`
- `VkGraphicsPipelineRasterizationCreateInfo::sampleMask`, using `MTLRenderPipelineDescriptor.sampleMask` instead of emulating it in the fragment shader


<a name="install_vksdk"></a>
### Install **MoltenVK** to Replace the _Vulkan SDK_ `libMoltenVK.dylib`

To replace the version of the **MoltenVK** installed on _macOS_ via the 
*[Vulkan SDK](https://vulkan.lunarg.com/sdk/home)* standard install process, 
perform the following steps:

1. Build a _macOS_ version of **MoltenVK**, as described [above](#building).
   The default config for command-line **MoltenVK** build has verbose logging info turned on. 
   If you want **MoltenVK** to log like the original _Vulkan SDK_ install, use this command when building **MoltenVK**:

   ```bash
   $ make macos MVK_CONFIG_LOG_LEVEL=1
   ```

2. From a command line terminal, execute the following command:

   ```bash
   $ sudo make install
   ```

This will copy your latest _macOS_ build of **MoltenVK** into `/usr/local/lib/libMoltenVK.dylib`,
overwriting the file installed by the _Vulkan SDK_ install process.


<a name="demos"></a>
Running **MoltenVK** Demo Applications
--------------------------------------

Once you have compiled and built the **MoltenVK** runtime distribution package from this **MoltenVK** repository,
as described in the [Building **MoltenVK**](#building) section, you can explore how **MoltenVK** provides *Vulkan*
support on  *macOS*, *iOS*, and *tvOS* by investigating and running the demo application that is included in **MoltenVK**.

The **MoltenVK** _Cube_ demo app is located in the `Demos` folder. The demo app is available as an *Xcode* project.
To review and run the included demo app, open the `Demos/Demos.xcworkspace` workspace in *Xcode*.

Please read the [`Demos/README.md`](Demos/README.md) document for a description and instructions for running the
included *Cube* demo app, and for external links to more sophisticated demo applications that can be run on **MoltenVK**.



<a name="using"></a>
Using **MoltenVK** in Your Application
--------------------------------------

Once you have compiled and built the **MoltenVK** runtime distribution package from this **MoltenVK** repository,
as described in the [Building **MoltenVK**](#building) section, follow the instructions in the Installation
section of the [`Docs/MoltenVK_Runtime_UserGuide.md`](Docs/MoltenVK_Runtime_UserGuide.md#install) document
in the `Docs` directory, to link the **MoltenVK** libraries and frameworks to your application.

The runtime distribution package in the `Package/Latest` directory is a stand-alone package, and you can copy
the contents of that directory out of this **MoltenVK** repository into your own application building environment.



<a name="compliance"></a>
**MoltenVK** and *Vulkan* Compliance
------------------------------------

**MoltenVK** is designed to be an implementation of a *Vulkan 1.4* subset that runs on *macOS*, *iOS*,
*tvOS*, and *visionOS* platforms by mapping *Vulkan* capability to native *Metal* capability.

The fundamental design and development goal of **MoltenVK** is to provide this capability in a way that
is both maximally compliant with the *Vulkan 1.4* specification, and maximally  performant.

Such compliance and performance is inherently affected by the capability available through *Metal*,
as the native graphics driver on *macOS*, *iOS*, *tvOS*, and *visionOS* platforms. *Vulkan*
compliance may fall into one of the following categories:

- Direct mapping between *Vulkan* capabilities and *Metal* capabilities. Within **MoltenVK**, the vast
  majority of *Vulkan* capability is the result of this type of direct mapping.

- Synthesized compliance through alternate implementation. A small amount of capability is provided using
  this mechanism, such as via an extra render or compute shader stage.

- Non-compliance. This appears where the capabilities of *Vulkan* and *Metal* are sufficiently different, that
  there is no practical, or reasonably performant, mechanism to implement a *Vulkan* capability in *Metal*.
  Because of design differences between *Vulkan* and *Metal*, a very small amount of capability falls into this
  category, and at present **MoltenVK** is **_not_** fully compliant with the *Vulkan* specification. A list of
  known limitations is documented in the [`MoltenVK_Runtime_UserGuide.md`](Docs/MoltenVK_Runtime_UserGuide.md#limitations)
  document in the `Docs` directory.

The **MoltenVK** development team welcomes you to [post Issues](https://github.com/KhronosGroup/MoltenVK/issues)
of non-compliance, and engage in discussions about how compliance can be improved, and non-compliant features can
be implemented or worked around.

**MoltenVK** is a key component of the
[*Khronos Vulkan Portability Initiative*](https://www.khronos.org/vulkan/portability-initiative),
whose intention is to provide specifications, resources, and tools to allow developers to understand and design
their *Vulkan* apps for maximum cross-platform compatibility and portability, including on platforms, such as
*macOS*, *iOS*, *tvOS*, and *visionOS*, where a native *Vulkan* driver is not available.



<a name="support"></a>

Getting Support
----------------

- If you have a question about using **MoltenVK**, you can ask it in
  [*MoltenVK Discussions*](https://github.com/KhronosGroup/MoltenVK/discussions).
  This forum is monitored by **MoltenVK** contributors and users.

- If you encounter an issue with the behavior of **MoltenVK**, or want to request an enhancement,
  you can report it in the [*MoltenVK Issues List*](https://github.com/KhronosGroup/MoltenVK/issues).

- If you encounter an issue with the *Vulkan SDK*, including the *Validation Layers*, you can report it in the
  [*Vulkan SDK Issues List*](https://vulkan.lunarg.com/issue/home).

- If you explore **MoltenVK** and determine that it does not meet your requirements at this time, we would appreciate
  hearing why that is so, in [*MoltenVK Discussions*](https://github.com/KhronosGroup/MoltenVK/discussions).
  The goal of **MoltenVK** is to increase the value of *Vulkan* as a true cross-platform ecosystem, by providing
  *Vulkan* on *Apple* platforms. Hearing why this is currently not working for you will help us in that goal.



<a name="contributing"></a>

Contributing to **MoltenVK** Development
----------------------------------------

As a public open-source project, **MoltenVK** benefits from code contributions from a wide range of developers,
and we encourage you to get involved and contribute code to this **MoltenVK** repository.

To contribute your code, submit a [Pull Request](https://github.com/KhronosGroup/MoltenVK/pulls)
to this repository. The first time you do this, you will be asked to agree to the **MoltenVK**
[Contributor License Agreement](https://cla-assistant.io/KhronosGroup/MoltenVK).


### Licensing

**MoltenVK** is licensed under the Apache 2.0 license. All new source code files should include a
copyright header at the top, containing your authorship copyright and the Apache 2.0 licensing stub.
You may copy the text from an existing source code file as a template.

The Apache 2.0 license guarantees that code in the **MoltenVK** repository is free of Intellectual Property
encumbrances. In submitting code to this repository, you are agreeing that the code is free of any Intellectual
Property claims. 


### *Vulkan* Validation

Despite running on top of *Metal*, **MoltenVK** operates as a *Vulkan* core layer. As such, as per the
error handling guidelines of the [*Vulkan* specification](https://www.khronos.org/registry/vulkan/specs/latest/html/vkspec.html#fundamentals-errors), **MoltenVK** should not perform *Vulkan* validation. When adding functionality
to **MoltenVK**, avoid adding unnecessary validation code.

Validation and error generation **_is_** appropriate within **MoltenVK** in cases where **MoltenVK** deviates
from behavior defined by the *Vulkan* specification. This most commonly occurs when required behavior cannot
be mapped to functionality available within *Metal*. In that situation, it is important to provide feedback to
the application developer to that effect, by performing the necessary validation, and reporting an error.

Currently, there is some excess *Vulkan* validation and error reporting code within **MoltenVK**, added before
this guideline was introduced. You are encouraged to remove such code if you encounter it while performing other
**MoltenVK** development. Do not remove validation and error reporting code that is covering a deviation in
behavior from the *Vulkan* specification.


### Memory Management

*Metal*, and other *Objective-C* objects in *Apple's SDK* frameworks, use reference counting for memory management.
As a contributor to **MoltenVK**, when instantiating *Objective-C* objects, it is important that you do not rely on
the app providing *autorelease pools* to do memory management for you. Because many *Vulkan* games and apps may be
ported from other platforms, they will often not automatically include autorelease pools in their threading models.

As a contributor to **MoltenVK**, avoid the use of the *Metal* `autorelease` method, or any object *Metal* creation
methods that imply internal use of `autorelease`, (eg- `[NSString stringWithFormat: ]`, etc). Instead, favor object
creation methods that return a retained object (eg- `[[NSString alloc] initWithFormat: ]`, etc), and manually track
and release those objects. If you need to use autoreleased objects, wrap your code in an `@autoreleasepool {...}` block.


### Code Formatting

When contributing code, please honour the code formatting style found in existing **MoltenVK** source code.
In future, this will formally be enforced using `clang-format`.
