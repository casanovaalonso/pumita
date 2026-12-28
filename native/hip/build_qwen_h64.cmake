# Build only the Qwen4 BF16 refined circular encoder. No device is opened.
cmake_minimum_required(VERSION 3.24)
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" sdk)
include("${CMAKE_CURRENT_LIST_DIR}/check_sdk.cmake")
if(CHECK_ONLY)
    message(STATUS "CPU-only configuration check passed; no compilation or runtime load")
    return()
endif()
find_program(dumpbin dumpbin REQUIRED)

if(NOT DEFINED OUT)
    set(OUT "${CMAKE_CURRENT_LIST_DIR}/../../build/trellis-hip/qwen-quality/hip721/refined")
endif()
get_filename_component(out_dir "${OUT}" ABSOLUTE)
# Historical callers can retain an existing experimental CMake build directory.
if(NOT DEFINED PUMITA_HIP_SOURCE_DIR)
    set(PUMITA_HIP_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
else()
    set(historical_flags -DHIP64_MSVC_GUARDS=OFF -DTRELLIS_SOLVE_ROWS=ON
        -DTRELLIS_VITERBI=circular -DTRELLIS_RERANK=ON -DTRELLIS_REFINE=ON)
endif()
# Discard experiment switches and cached SDK paths, including HIP_CLANG.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${PUMITA_HIP_SOURCE_DIR}" -B "${out_dir}" -G Ninja
            -UTRELLIS_* -UHIP_* "-DHIP_ROOT:PATH=${sdk}" -DHIP_ARCH=gfx1201
            ${historical_flags}
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${out_dir}" --target trellis_tiled --verbose
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${dumpbin}" /dependents "${out_dir}/trellis_tiled.dll"
    OUTPUT_VARIABLE imports COMMAND_ERROR_IS_FATAL ANY)
string(TOLOWER "${imports}" imports)
if(NOT imports MATCHES "amdhip64_7[.]dll" OR imports MATCHES "amdhip64_6[.]dll")
    message(FATAL_ERROR "Unexpected encoder runtime dependencies: ${imports}")
endif()
file(SHA256 "${out_dir}/trellis_tiled.dll" digest)
message(STATUS "${out_dir}/trellis_tiled.dll SHA256 ${digest}")
