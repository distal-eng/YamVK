# Modified by distal-eng (AI-generated), 2026. Licensed under Apache-2.0; see NOTICE.
################################################################################
# MoltenVKShaderConverter Executable
################################################################################

# Find the source files in this directory. We prefer to use GLOB because it is
# easier to maintain in conjunction with the Xcode project file.
file(GLOB_RECURSE SOURCES "*.c" "*.cpp" "*.m" "*.mm")

add_executable(MoltenVKShaderConverter ${SOURCES})
target_compile_options(MoltenVKShaderConverter PRIVATE ${MVK_THIN_LTO_FLAG})
target_link_options(MoltenVKShaderConverter PRIVATE ${MVK_THIN_LTO_FLAG})

target_include_directories(MoltenVKShaderConverter PUBLIC
	"${CMAKE_CURRENT_SOURCE_DIR}/../MoltenVKShaderConverter"
)

################################################################################
# Dependencies
################################################################################

target_link_libraries(MoltenVKShaderConverter PRIVATE MoltenVK::MoltenVK)