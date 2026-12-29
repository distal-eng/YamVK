# Third-Party Notices & Attributions (`distal-eng/YamVK`)

**YamVK** (`distal-eng/YamVK`) is an unofficial community fork of Khronos **MoltenVK**
distributed under the **Apache License, Version 2.0 (`Apache-2.0`)**. See [`LICENSE`](LICENSE)
for the full Apache-2.0 license text and [`NOTICE`](NOTICE) for AI-generated codebase
provenance, the scoped `CC0 1.0 Universal` (`CC0-1.0`) fallback on original `distal-eng` fork
additions, and warranty disclaimers.

Upstream MoltenVK code, Khronos PR #1967 contributions, and third-party components listed below
retain their original copyright notices and license terms unchanged.

---

## 1. Upstream MoltenVK — The Brenwill Workshop Ltd.

- **Project:** MoltenVK ([`https://github.com/KhronosGroup/MoltenVK`](https://github.com/KhronosGroup/MoltenVK))
- **Copyright:** `Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)`
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Scope:** Core MoltenVK Vulkan-on-Metal driver, shader converter, build scripts, and upstream
  documentation (`v1.4.2` baseline).

---

## 2. CodeWeavers (`Evan Tang`, `Chip Davis`)

- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Copyrights & Files:**
  - `Copyright (c) 2023-2026 Evan Tang for CodeWeavers` —
    `MoltenVK/MoltenVK/Utility/MVKBitArray.h` (jointly with The Brenwill Workshop Ltd.),
    `MoltenVK/MoltenVK/Utility/MVKInlineArray.h`,
    `MoltenVK/MoltenVK/Utility/MVKInlineObjectConstructor.h`.
  - `Copyright (c) 2024-2026 Evan Tang for CodeWeavers` —
    `MoltenVK/MoltenVK/Utility/MVKStateTracking.h`.
  - `Copyright (c) 2018-2026 Chip Davis for CodeWeavers` —
    `MoltenVK/MoltenVK/Utility/MVKCodec.h`,
    `MoltenVK/MoltenVK/Utility/MVKCodec.mm`,
    `MoltenVK/MoltenVK/Utility/MVKDXTnCodec.def`.
  - `Copyright (c) 2019-2026 Chip Davis for CodeWeavers` —
    `MoltenVK/MoltenVK/Utility/MVKBlockObserver.h`,
    `MoltenVK/MoltenVK/Utility/MVKBlockObserver.m`,
    `MoltenVKShaderConverter/MoltenVKShaderConverter/SPIRVReflection.h`.
- **Additional Provenance:** Upstream `MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS` synchronous queue
  submission architecture originally contributed by CodeWeavers.

---

## 3. Dr. Torsten Hans

- **Copyright:** `Copyright (c) 2012-2026 Dr. Torsten Hans (hans@ipacs.de)`
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Files:** `MoltenVK/MoltenVK/Utility/MVKSmallVector.h`,
  `MoltenVK/MoltenVK/Utility/MVKSmallVectorAllocator.h`.

---

## 4. KhronosGroup/MoltenVK PR #1967 (`AntarticCoder`, `TheApplePieGod`)

- **Origin:** `KhronosGroup/MoltenVK` Pull Request #1967 (`AntarticCoder`, `TheApplePieGod`)
- **License:** Apache License, Version 2.0 (`Apache-2.0`, retaining The Brenwill Workshop Ltd.
  copyright notices alongside `Copyright (c) 2026 distal-eng (AI-generated; see NOTICE)`)
- **Files:**
  - `MoltenVK/MoltenVK/GPUObjects/MVKAccelerationStructure.h`
  - `MoltenVK/MoltenVK/GPUObjects/MVKAccelerationStructure.mm`
  - `MoltenVK/MoltenVK/Commands/MVKCmdAccelerationStructure.h`
  - `MoltenVK/MoltenVK/Commands/MVKCmdAccelerationStructure.mm`
  - `MoltenVK/MoltenVK/Utility/MVKAddressMap.h`
  - `MoltenVK/MoltenVK/Utility/MVKAddressMap.cpp`

---

## 5. The Khronos Group Inc. — External Dependencies

Fetched at build time via `fetchDependencies` or CMake (`ExternalRevisions/*_repo_revision`):

- **SPIRV-Cross:** Upstream [`https://github.com/KhronosGroup/SPIRV-Cross`](https://github.com/KhronosGroup/SPIRV-Cross)
  (curated fork at [`https://github.com/distal-eng/SPIRV-Cross`](https://github.com/distal-eng/SPIRV-Cross)) —
  Apache License, Version 2.0 (`Apache-2.0`).
- **SPIRV-Tools:** [`https://github.com/KhronosGroup/SPIRV-Tools`](https://github.com/KhronosGroup/SPIRV-Tools) —
  Apache License, Version 2.0 (`Apache-2.0`). Pre-generated header tables packaged in
  `Templates/spirv-tools/build.zip` are derived from upstream `SPIRV-Tools` under `Apache-2.0`.
- **SPIRV-Headers:** [`https://github.com/KhronosGroup/SPIRV-Headers`](https://github.com/KhronosGroup/SPIRV-Headers) —
  MIT License (Copyright The Khronos Group Inc.).
- **Vulkan-Headers:** [`https://github.com/KhronosGroup/Vulkan-Headers`](https://github.com/KhronosGroup/Vulkan-Headers) —
  `Apache-2.0 OR MIT` (Copyright The Khronos Group Inc.).
- **Vulkan-Tools:** [`https://github.com/KhronosGroup/Vulkan-Tools`](https://github.com/KhronosGroup/Vulkan-Tools) —
  Apache License, Version 2.0 (`Apache-2.0`).

---

## 6. USCiLab/cereal

- **Project:** [`https://github.com/USCiLab/cereal`](https://github.com/USCiLab/cereal)
- **Copyright:** `Copyright (c) 2013-2022, Randolph Voorhies, Shane Grant`
- **License:** BSD 3-Clause License (`BSD-3-Clause`)
- **Notice:** Redistribution and use in source and binary forms, with or without modification,
  are permitted provided that redistributions retain the copyright notice, license conditions,
  and warranty disclaimer, and neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from this software without
  specific prior written permission.

---

## 7. zeux/volk

- **Project:** [`https://github.com/zeux/volk`](https://github.com/zeux/volk)
- **Copyright:** `Copyright (c) 2018-2026 Arseny Kapoulkine`
- **License:** MIT License (`MIT`)
- **Notice:** Permission is granted under the MIT License to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the software subject to retaining the copyright
  and permission notice, provided "AS IS" without warranty of any kind.

---

## 8. CPM.cmake

- **Project:** [`https://github.com/cpm-cmake/CPM.cmake`](https://github.com/cpm-cmake/CPM.cmake)
- **License:** MIT License (`MIT`)
- **Scope:** CMake package download recipe in `cmake/recipes/CPM.cmake` (`v0.40.8`, verified
  with SHA-256 `EXPECTED_HASH` and `TLS_VERIFY ON`).

---

## 9. Independent `dlss/` Provider — Interoperability (`17 U.S.C. § 1201(f)`) & NVIDIA Non-Affiliation

The optional Dual-API NGX interoperability provider under [`dlss/`](dlss/README.md)
(`nvngx_mvk.c`, `nvngx_mvk.h`, `nvngx_mvk.def`, `build.sh`, sharing
`MoltenVK/MoltenVK/Utility/MVKMetalFXWire.h`) is an original independent implementation
distributed under `Apache-2.0` (with the scoped `CC0-1.0` fallback in [`NOTICE`](NOTICE)).

- **Independent Provenance:** Authored independently from publicly documented Vulkan
  specifications, public NVIDIA NGX / Streamline interface conventions, and public Apple
  `MetalFX` SDK headers strictly for software interoperability in accordance with
  **17 U.S.C. § 1201(f)** and comparable interoperability laws where applicable. It contains no
  proprietary NVIDIA binaries, proprietary SDK headers, reverse-engineered disassembly, or
  copyleft reference code.
- **NVIDIA Non-Affiliation & Trademark Notice:** NVIDIA, GeForce, RTX, DLSS, NGX, and
  Streamline are trademarks or registered trademarks of NVIDIA Corporation. Apple, macOS, iOS,
  iPadOS, visionOS, Xcode, Metal, and MetalFX are trademarks of Apple Inc. Vulkan is a
  registered trademark of The Khronos Group Inc. MoltenVK is a trademark of The Brenwill
  Workshop Ltd. / The Khronos Group Inc. CrossOver is a trademark of CodeWeavers Inc.
  `distal-eng` and **YamVK** are independent open-source efforts and are not affiliated with,
  endorsed by, or sponsored by NVIDIA Corporation, Apple Inc., CodeWeavers Inc., The Khronos
  Group Inc., or The Brenwill Workshop Ltd.
