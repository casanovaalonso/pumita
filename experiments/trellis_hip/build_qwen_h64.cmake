# Build only the Qwen4 BF16 refined circular encoder. No device is opened.
cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_HOST_WIN32)
    message(FATAL_ERROR "The Qwen4 H64 DLL requires the Windows HIP SDK")
endif()
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" sdk)
set(version_header "${sdk}/include/hip/hip_version.h")
if(NOT EXISTS "${version_header}")
    message(FATAL_ERROR "Set HIP_PATH to the Windows HIP 6.4 SDK directory")
endif()
file(STRINGS "${version_header}" major REGEX "^#define HIP_VERSION_MAJOR +6$")
file(STRINGS "${version_header}" minor REGEX "^#define HIP_VERSION_MINOR +4$")
if(NOT major OR NOT minor)
    message(FATAL_ERROR "Expected HIP 6.4 in ${sdk}")
endif()

if(NOT DEFINED OUT)
    set(OUT "${CMAKE_CURRENT_LIST_DIR}/../../build/trellis-hip/qwen-quality/refined")
endif()
get_filename_component(out_dir "${OUT}" ABSOLUTE)
# Discard experiment switches and cached SDK paths, including HIP_CLANG.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${out_dir}" -G Ninja
            -UTRELLIS_* -UHIP_* "-DHIP_ROOT:PATH=${sdk}" -DHIP_ARCH=gfx1201
            -DHIP64_MSVC_GUARDS=ON -DTRELLIS_SOLVE_ROWS=ON
            -DTRELLIS_VITERBI=circular -DTRELLIS_RERANK=ON -DTRELLIS_REFINE=ON
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${out_dir}" --target trellis_tiled --verbose
    COMMAND_ERROR_IS_FATAL ANY)
file(SHA256 "${out_dir}/trellis_tiled.dll" digest)
message(STATUS "${out_dir}/trellis_tiled.dll SHA256 ${digest}")
