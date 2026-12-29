# Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
# Detects whether this is a top-level project
get_directory_property(HAS_PARENT PARENT_DIRECTORY)
if(HAS_PARENT)
	set(MOLTEN_VK_TOPLEVEL_PROJECT OFF)
else()
	set(MOLTEN_VK_TOPLEVEL_PROJECT ON)
endif()

# Check required CMake version
set(REQUIRED_CMAKE_VERSION "3.18.0")
if(MOLTEN_VK_TOPLEVEL_PROJECT)
	cmake_minimum_required(VERSION ${REQUIRED_CMAKE_VERSION})
else()
	# Don't use cmake_minimum_required here to avoid implicitly overriding parent policies
	if(${CMAKE_VERSION} VERSION_LESS ${REQUIRED_CMAKE_VERSION})
		message(FATAL_ERROR "CMake required version to build MoltenVK is ${REQUIRED_CMAKE_VERSION}")
	endif()
endif()

# Include user-provided default options if available. We do that before the main
# `project()` so that we can define the C/C++ compilers from the option file.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/MoltenVKOptions.cmake)
	message(STATUS "Using local options file: ${CMAKE_CURRENT_SOURCE_DIR}/MoltenVKOptions.cmake")
	include(${CMAKE_CURRENT_SOURCE_DIR}/MoltenVKOptions.cmake)
endif()

# Enable ccache if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
	option(MOLTEN_VK_WITH_CCACHE "Enable ccache when building MoltenVK" ${MOLTEN_VK_TOPLEVEL_PROJECT})
else()
	option(MOLTEN_VK_WITH_CCACHE "Enable ccache when building MoltenVK" OFF)
endif()
if(MOLTEN_VK_WITH_CCACHE AND CCACHE_PROGRAM)
	message(STATUS "Enabling Ccache support (${CCACHE_PROGRAM})")
	set(ccacheEnv
		CCACHE_BASEDIR=${CMAKE_BINARY_DIR}
		CCACHE_SLOPPINESS=clang_index_store,include_file_ctime,include_file_mtime,locale,pch_defines,time_macros
	)
	foreach(lang IN ITEMS C CXX)
		set(CMAKE_${lang}_COMPILER_LAUNCHER
			${CMAKE_COMMAND} -E env ${ccacheEnv} ${CCACHE_PROGRAM}
		)
	endforeach()
endif()

################################################################################
# CMake Policies
################################################################################

cmake_policy(SET CMP0054 NEW) # Only interpret if() arguments as variables or keywords when unquoted.
cmake_policy(SET CMP0057 NEW) # Support new IN_LIST if() operator.
cmake_policy(SET CMP0076 NEW) # target_sources() command converts relative paths to absolute.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
	cmake_policy(SET CMP0135 NEW) # Set the timestamps of all extracted contents to the time of the extraction.
endif()
cmake_policy(SET CMP0114 NEW) # Support the Xcode "new build system"

################################################################################

if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
	set(CMAKE_OSX_DEPLOYMENT_TARGET "27.0" CACHE STRING "macOS deployment target" FORCE)
endif()

project(MoltenVK
	DESCRIPTION "YamVK (fork of MoltenVK) is a Vulkan Portability implementation. It layers a subset of the high-performance, industry-standard Vulkan graphics and compute API over Apple's Metal graphics framework, enabling Vulkan applications to run on macOS, iOS and tvOS."
	LANGUAGES C CXX OBJC OBJCXX
	VERSION "1.4.2")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(MVK_CONFIG_LOG_LEVEL "info" CACHE STRING "Set the default log level for MoltenVK. Options are: debug, info, warn, error, off. Default is 'info'.")
set_property(CACHE MVK_CONFIG_LOG_LEVEL PROPERTY STRINGS "debug" "info" "warn" "error" "off")

option(MVK_EXCLUDE_SPIRV_TOOLS "Exclude the SPIRV-Tools dependency. If excluded, disables printing debug SPIR-V disassembly." OFF)
option(MVK_EXCLUDE_CEREAL "Exclude the cereal dependency. If excluded, disables reading and writing pipeline caches." OFF)
option(MVK_USE_METAL_PRIVATE_API "If enabled, MoltenVK will use private interfaces exposed by Metal to implement Vulkan features that are difficult to support otherwise." OFF)
option(MVK_APPLE_SILICON_ONLY "Restrict build to Apple Silicon GPUs." ON)
option(MVK_ENABLE_TEST_KNOBS "Enable diagnostic test knobs." OFF)
option(MVK_ENABLE_THIN_LTO "Enable ThinLTO in Release builds." ON)

option(MVK_BUILD_SHADER_CONVERTER_TOOL "If enabled, the MoltenVKShaderConverter executable will be built." OFF)

if(MVK_EXCLUDE_SPIRV_TOOLS)
	message(FATAL_ERROR "MVK_EXCLUDE_SPIRV_TOOLS=ON is unsupported: MoltenVKShaderConverter SPIR-V transforms require SPIRV-Tools-opt.")
endif()

# Set default minimum C++ standard
if(MOLTEN_VK_TOPLEVEL_PROJECT)
	set(CMAKE_CXX_STANDARD 17)
	set(CMAKE_CXX_STANDARD_REQUIRED ON)
	set(CMAKE_CXX_EXTENSIONS OFF)
endif()

### Configuration
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/MoltenVK/")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/recipes/")

# General CMake utils
set(CPM_USE_NAMED_CACHE_DIRECTORIES 1)
include(MoltenVK_CPM_Cache)

# Generate position-independent code by default
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED MOLTEN_VK_EXTERNAL_REVISIONS_DIR)
	set(MOLTEN_VK_EXTERNAL_REVISIONS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ExternalRevisions")
endif()

# Release tuning, ThinLTO, and deterministic path prefix-maps (matching Xcode Release builds).
set(MVK_THIN_LTO_FLAG "$<$<AND:$<BOOL:${MVK_ENABLE_THIN_LTO}>,$<CONFIG:Release>>:-flto=thin>")
set(MVK_PREFIX_MAP_FLAGS
	"-ffile-prefix-map=${PROJECT_SOURCE_DIR}=."
	"-fmacro-prefix-map=${PROJECT_SOURCE_DIR}=."
	"-ffile-prefix-map=${PROJECT_BINARY_DIR}=."
)
if(CPM_SOURCE_CACHE)
	list(APPEND MVK_PREFIX_MAP_FLAGS "-ffile-prefix-map=${CPM_SOURCE_CACHE}=.")
elseif(DEFINED ENV{CPM_SOURCE_CACHE} AND NOT "$ENV{CPM_SOURCE_CACHE}" STREQUAL "")
	list(APPEND MVK_PREFIX_MAP_FLAGS "-ffile-prefix-map=$ENV{CPM_SOURCE_CACHE}=.")
endif()

set(_mvk_arches "${CMAKE_OSX_ARCHITECTURES}")
if(NOT _mvk_arches OR _mvk_arches STREQUAL "$(ARCHS_STANDARD)" OR _mvk_arches STREQUAL "$(ARCHS_STANDARD_64_BIT)")
	if(CMAKE_GENERATOR STREQUAL "Xcode")
		set(_mvk_arches "arm64;x86_64")
	else()
		set(_mvk_arches "${CMAKE_SYSTEM_PROCESSOR}")
	endif()
endif()
set(MVK_ARCH_TUNE_FLAGS)
if(APPLE AND CMAKE_SYSTEM_NAME STREQUAL "Darwin")
	list(LENGTH _mvk_arches _mvk_num_arches)
	if(_mvk_num_arches GREATER 1)
		if("arm64" IN_LIST _mvk_arches)
			list(APPEND MVK_ARCH_TUNE_FLAGS "$<$<CONFIG:Release>:SHELL:-Xarch_arm64 -mcpu=apple-m3>")
		endif()
		if("x86_64" IN_LIST _mvk_arches)
			list(APPEND MVK_ARCH_TUNE_FLAGS "$<$<CONFIG:Release>:SHELL:-Xarch_x86_64 -march=x86-64-v2>")
		endif()
	elseif(_mvk_arches STREQUAL "arm64")
		list(APPEND MVK_ARCH_TUNE_FLAGS "$<$<CONFIG:Release>:-mcpu=apple-m3>")
	elseif(_mvk_arches STREQUAL "x86_64")
		list(APPEND MVK_ARCH_TUNE_FLAGS "$<$<CONFIG:Release>:-march=x86-64-v2>")
	endif()
endif()

################################################################################
# MoltenVK Libraries
################################################################################

# MoltenVK::Common
add_subdirectory("Common")

# MoltenVK::ShaderConverter
add_subdirectory("MoltenVKShaderConverter/MoltenVKShaderConverter")

## MoltenVK::MoltenVK
add_subdirectory("MoltenVK")

## MoltenVKShaderConverter
if(MVK_BUILD_SHADER_CONVERTER_TOOL)
    add_subdirectory("MoltenVKShaderConverter/MoltenVKShaderConverterTool")
endif()

################################################################################
# Install
################################################################################

if(MOLTEN_VK_TOPLEVEL_PROJECT)
	include(GNUInstallDirs)

	install(TARGETS MoltenVK
			LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
			PUBLIC_HEADER DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/MoltenVK")

	configure_file("${CMAKE_CURRENT_SOURCE_DIR}/Templates/cmake/MoltenVK.pc.in" MoltenVK.pc @ONLY)
	install(FILES ${CMAKE_BINARY_DIR}/MoltenVK.pc
			DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/Templates/cmake/MoltenVK_icd.json.in" MoltenVK_icd.json @ONLY)
    install(FILES ${CMAKE_BINARY_DIR}/MoltenVK_icd.json
            DESTINATION ${CMAKE_INSTALL_PREFIX}/etc/vulkan/icd.d)

    if(MVK_BUILD_SHADER_CONVERTER_TOOL)
        install(TARGETS MoltenVKShaderConverter)
    endif()
endif()
