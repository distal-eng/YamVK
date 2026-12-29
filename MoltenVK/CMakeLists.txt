# Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
################################################################################
# MoltenVK::MoltenVK Library
################################################################################

# Find the source files in this directory. We prefer to use GLOB because it is
# easier to maintain in conjunction with the Xcode project file.
file(GLOB_RECURSE SOURCES "MoltenVK/*.c" "MoltenVK/*.cpp" "MoltenVK/*.m" "MoltenVK/*.mm")

add_library(MoltenVK SHARED ${SOURCES})
add_library(MoltenVK::MoltenVK ALIAS MoltenVK)

set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Vulkan/vulkan.mm" PROPERTIES
	COMPILE_OPTIONS "$<$<CONFIG:Release>:-fno-lto>"
)
target_compile_options(MoltenVK PRIVATE ${MVK_THIN_LTO_FLAG})
target_link_options(MoltenVK PRIVATE ${MVK_THIN_LTO_FLAG})

string(TOLOWER "${CMAKE_OSX_SYSROOT}" _mvk_sysroot_lc)
if(APPLE AND (CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
   AND NOT _mvk_sysroot_lc MATCHES "simulator" AND NOT _mvk_sysroot_lc MATCHES "maccatalyst")
	target_link_options(MoltenVK PRIVATE "SHELL:-weak_framework MetalFX")
endif()

# Precompile and embed internal MSL shaders into __TEXT,__mvk_metallib (matching Xcode Release dylib).
set(MVK_METAL_SDK_NAME "macosx")
if(_mvk_sysroot_lc MATCHES "iphonesimulator")
	set(MVK_METAL_SDK_NAME "iphonesimulator")
elseif(_mvk_sysroot_lc MATCHES "iphoneos")
	set(MVK_METAL_SDK_NAME "iphoneos")
elseif(_mvk_sysroot_lc MATCHES "appletvsimulator")
	set(MVK_METAL_SDK_NAME "appletvsimulator")
elseif(_mvk_sysroot_lc MATCHES "appletvos")
	set(MVK_METAL_SDK_NAME "appletvos")
elseif(_mvk_sysroot_lc MATCHES "xrsimulator")
	set(MVK_METAL_SDK_NAME "xrsimulator")
elseif(_mvk_sysroot_lc MATCHES "xros")
	set(MVK_METAL_SDK_NAME "xros")
elseif(CMAKE_SYSTEM_NAME STREQUAL "iOS")
	set(MVK_METAL_SDK_NAME "iphoneos")
elseif(CMAKE_SYSTEM_NAME STREQUAL "tvOS")
	set(MVK_METAL_SDK_NAME "appletvos")
elseif(CMAKE_SYSTEM_NAME STREQUAL "visionOS")
	set(MVK_METAL_SDK_NAME "xros")
endif()

add_custom_command(
	OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/MVKInternal.metallib"
	COMMAND "${CMAKE_COMMAND}" -E env "SDK_NAME=${MVK_METAL_SDK_NAME}"
		/bin/bash "${PROJECT_SOURCE_DIR}/Scripts/gen_internal_metallib.sh"
		"${CMAKE_CURRENT_BINARY_DIR}/MVKInternal.metallib"
	DEPENDS
		"${PROJECT_SOURCE_DIR}/Scripts/gen_internal_metallib.sh"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Commands/MVKCommandPipelineStateFactoryShaderSource.h"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Utility/MVKDXTnCodec.def"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Commands/MVKCommandResourceFactory.mm"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/GPUObjects/MVKPipeline.mm"
	COMMENT "Generating MVKInternal.metallib"
	VERBATIM
)
add_custom_target(MoltenVK_InternalMetallib DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/MVKInternal.metallib")
add_dependencies(MoltenVK MoltenVK_InternalMetallib)
target_link_options(MoltenVK PRIVATE
	"$<$<STREQUAL:$<TARGET_PROPERTY:MoltenVK,TYPE>,SHARED_LIBRARY>:LINKER:-sectcreate,__TEXT,__mvk_metallib,${CMAKE_CURRENT_BINARY_DIR}/MVKInternal.metallib>"
)

target_include_directories(MoltenVK
	PUBLIC
		"${CMAKE_CURRENT_SOURCE_DIR}/include"
	PRIVATE
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/API"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Commands"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/GPUObjects"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Layers"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/OS"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Utility"
		"${CMAKE_CURRENT_SOURCE_DIR}/MoltenVK/Vulkan"
		"${CMAKE_CURRENT_BINARY_DIR}" # for mvkGitRevDerived.h
)

# Record the MoltenVK GIT revision as a derived header file suitable for including in a build
find_package(Git)
set(MVK_GIT_REV "${PROJECT_VERSION}")
if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
	execute_process(
		COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
		WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
		RESULT_VARIABLE _mvk_git_rc
		OUTPUT_VARIABLE _mvk_git_out
		ERROR_QUIET
		OUTPUT_STRIP_TRAILING_WHITESPACE
	)
	if(_mvk_git_rc EQUAL 0 AND NOT _mvk_git_out STREQUAL "")
		set(MVK_GIT_REV "${_mvk_git_out}")
	endif()
endif()
configure_file(
	"${CMAKE_CURRENT_SOURCE_DIR}/../Templates/cmake/mvkGitRevDerived.h.in"
	"${CMAKE_CURRENT_BINARY_DIR}/mvkGitRevDerived.h"
)

target_compile_definitions(MoltenVK PUBLIC
	"MVK_FRAMEWORK_VERSION=${PROJECT_VERSION}"
)

set_target_properties(MoltenVK PROPERTIES VERSION ${PROJECT_VERSION})
set_target_properties(MoltenVK PROPERTIES SOVERSION ${PROJECT_VERSION_MAJOR})

################################################################################
# Dependencies
################################################################################

target_link_libraries(MoltenVK PUBLIC MoltenVK::ShaderConverter)

if (NOT MVK_EXCLUDE_CEREAL)
	include(cereal)
	target_link_libraries(MoltenVK PRIVATE cereal::cereal)
else()
	target_compile_definitions(MoltenVK PUBLIC MVK_USE_CEREAL=0)
endif()

include(Vulkan-Headers)
target_link_libraries(MoltenVK PUBLIC Vulkan::Headers)