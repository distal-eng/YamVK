# Clean-Room DLSS / MetalFX Provider (`dlss/`)

Clean-room (`Apache-2.0`) `x86_64` Windows PE Dual-API NGX provider (`_nvngx.dll` / `nvngx.dll`, 81 exports) that bridges Vulkan DLSS Super Resolution & DLAA calls from Streamline 2.x / NGX titles onto Apple `MetalFX.framework` temporal upscaling (`MTLFXTemporalScaler`, with automatic `MTLFXSpatialScaler` and 1-dispatch Catmull-Rom compute out-of-scale fallback), while transparently forwarding D3D11/D3D12 NGX calls to Apple's `nvngx_d3dmetal.dll`.

**Zero modifications to Wine, CrossOver, Apple GPTK, NVIDIA Streamline, or game binaries.**

---

## Interoperability & Trademark Notice

This clean-room interoperability shim is implemented independently from publicly documented Vulkan and NGX API conventions for software interoperability purposes (including under 17 U.S.C. § 1201(f) and comparable interoperability laws where applicable). It contains no proprietary NVIDIA binaries, SDK headers, or code.

**Non-affiliation notice:** NVIDIA, DLSS, NGX, GeForce, and RTX are trademarks or registered trademarks of NVIDIA Corporation. Apple, Metal, MetalFX, and macOS are trademarks of Apple Inc. Vulkan is a registered trademark of the Khronos Group Inc. This project is an independent open-source effort and is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation, Apple Inc., or the Khronos Group.

---

## Architecture & Separation of Concerns

```text
  Vulkan Game / Streamline 2.x (sl.interposer -> sl.dlss -> _nvngx.dll)
       │
       ├── Vulkan NGX (NVSDK_NGX_VULKAN_*) ──────────────────────────────┐
       │                                                                  ▼
       │                                              dlss/ (_nvngx.dll / nvngx.dll)
       │                                              • 17-slot MSVC x64 Parameter vtable
       │                                              • 24 KiB 3-region sentinel UBO wire
       │                                                (MVKMetalFXWire.h, CRC32C)
       │                                              • Standard Vulkan descriptors/vkCmdUpdateBuffer
       │                                                                  │
       │                                                                  ▼
       │                                              MoltenVK/ (MVKMetalFXManager)
       │                                              • Intercepts sentinel layout & commands
       │                                              • Generational VkImageView registry
       │                                              • MTLFXTemporalScaler -> Spatial -> Catmull-Rom
       │                                              • MetalFX.framework (native Apple Silicon)
       │
       └── D3D11 / D3D12 NGX (NVSDK_NGX_D3D{11,12}_*) ──► Lazy forwarder (InitOnceExecuteOnce)
                                                                          │
                                                                          ▼
                                                          nvngx_d3dmetal.dll (Apple D3DMetal)
```

- **Wire Protocol (`MoltenVK/MoltenVK/Utility/MVKMetalFXWire.h`):** Uses a `24 KiB` (`24,576 B`) persistently mapped sentinel UBO split into three `8 KiB` regions — Region A (`[0..8192)`, `32 × 256 B` eval packet banks), Region B (`[8192..16384)`, `64 B` control packets for `RELEASE_FEATURE` / `SHUTDOWN_DEV`), and Region C (`[16384..24576)`, `vkCmdUpdateBuffer` sink) — validated with hardware/table CRC32C and marshaled strictly through standard `vk.xml` `VkWriteDescriptorSet` calls across Winevulkan/Rosetta.

---

## Prerequisites & Building

Requires MinGW-w64 (`x86_64-w64-mingw32-gcc`, e.g. `brew install mingw-w64`) and `python3`:

```sh
sh dlss/build.sh
```

`dlss/build.sh` compiles `dlss/nvngx_mvk.c` + `dlss/nvngx_mvk.def` with `-std=c17 -O2 -g0 -Wall -Wextra -Werror`, emits both `dlss/build/_nvngx.dll` and `dlss/build/nvngx.dll` (identical Dual-API PE binaries with deterministic timestamps and scrubbed source paths), and verifies exact `81/81` PE export parity (and zero forwarders) against `dlss/nvngx_mvk.def`.

---

## Wine / CrossOver Bottle Configuration

1. **Dual-API NGX Provider + D3DMetal Coexistence:** Place `_nvngx.dll`, `nvngx.dll`, and (for D3D11/D3D12 coexistence) Apple's D3DMetal `nvngx.dll` renamed to `nvngx_d3dmetal.dll` into the bottle's `drive_c/windows/system32/` and `drive_c/Program Files/NVIDIA Corporation/NGX/` directories.
2. **Wine Registry:** Register `[Software\\NVIDIA Corporation\\Global\\NGXCore]` (`FullPath` + `Installed=dword:00000001`) in `system.reg` and `"_nvngx"="native,builtin"` / `"nvngx"="native,builtin"` in `user.reg` (`[Software\\Wine\\DllOverrides]`).
3. **Vulkan Spoof Identity (optional for vendor-gated titles):** Configure `MVK_CONFIG_SPOOF_VENDOR_ID`, `MVK_CONFIG_SPOOF_DEVICE_ID`, `MVK_CONFIG_SPOOF_DRIVER_VERSION`, `MVK_CONFIG_SPOOF_DEVICE_NAME`, and `MVK_CONFIG_SPOOF_DRIVER_ID` in the bottle environment to expose the spoof-gated `VK_NVX_binary_import`, `VK_NVX_image_view_handle`, and `VK_NV_mesh_shader` compatibility bridge.

### Environment Precedence & Runtime Toggle

Both `dlss/nvngx_mvk.c` and `MoltenVK/MoltenVK/Utility/MVKEnvironment.cpp` evaluate MetalFX upscaling enablement with identical boolean parsing (`0`/`1`/`true`/`false`/`yes`/`no`/`on`/`off`) and strict precedence:

```text
MVK_CONFIG_METALFX_UPSCALE_ENABLED  >  D3DM_ENABLE_METALFX  >  1 (default enabled)
```

Set `D3DM_ENABLE_METALFX=0` or `MVK_CONFIG_METALFX_UPSCALE_ENABLED=0` to disable MetalFX upscaling and DLSS feature reporting cleanly at runtime with zero bottle file edits.

---

## D3D11 / D3D12 Coexistence

Inside `dlss/nvngx_mvk.c`, all 36 `NVSDK_NGX_D3D11_*` and `NVSDK_NGX_D3D12_*` exports resolve lazily via `InitOnceExecuteOnce` (strictly outside global locks to prevent Windows loader-lock AB-BA deadlocks) and forward via exact-arity thunks (`DEFINE_D3D_FWD0..7`, with canonical fallbacks for `EvaluateFeature_C`, `Init_Ext2`, and `Init_ProjectID_Ext`). A self-forward guard rejects any `nvngx_d3dmetal.dll` exporting `NVSDK_NGX_VULKAN_Init` to prevent recursive self-forwarding.
