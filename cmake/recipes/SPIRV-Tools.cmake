# Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
# SPIRV-Tools (https://github.com/KhronosGroup/SPIRV-Tools)
# License: Apache-2.0
if(TARGET SPIRV-Tools::SPIRV-Tools)
    return()
endif()

message(STATUS "External: creating target 'SPIRV-Tools::SPIRV-Tools'")

# SPIRV-Tools requires SPIRV-Headers
include(SPIRV-Headers)

set(SPIRV_TOOLS_BUILD_STATIC ON)

# Read Git commit hash from ExternalRevisions file
file(READ "${MOLTEN_VK_EXTERNAL_REVISIONS_DIR}/SPIRV-Tools_repo_revision" SPIRV_TOOLS_COMMIT_HASH)
string(STRIP "${SPIRV_TOOLS_COMMIT_HASH}" SPIRV_TOOLS_COMMIT_HASH)

include(CPM)
CPMAddPackage(
    NAME SPIRV-Tools
    GITHUB_REPOSITORY KhronosGroup/SPIRV-Tools
    GIT_TAG ${SPIRV_TOOLS_COMMIT_HASH}
    OPTIONS
        "SPIRV_SKIP_TESTS ON"
        "SPIRV_SKIP_EXECUTABLES ON"
)

foreach(_t IN ITEMS SPIRV-Tools-static SPIRV-Tools-opt)
    target_compile_options(${_t} PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-g0>
        ${MVK_THIN_LTO_FLAG}
        ${MVK_ARCH_TUNE_FLAGS}
        ${MVK_PREFIX_MAP_FLAGS}
    )
endforeach()

add_library(SPIRV-Tools_MVK INTERFACE)
add_library(SPIRV-Tools::SPIRV-Tools ALIAS SPIRV-Tools_MVK)
target_link_libraries(SPIRV-Tools_MVK INTERFACE
    SPIRV-Tools-opt
    SPIRV-Tools-static
    SPIRV-Headers::SPIRV-Headers
)
target_include_directories(SPIRV-Tools_MVK INTERFACE
    "${SPIRV-Tools_SOURCE_DIR}"
    "${SPIRV-Tools_BINARY_DIR}"
)