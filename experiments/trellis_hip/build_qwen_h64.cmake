# Build only the Qwen4 BF16 refined circular encoder. No device is opened.
cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_HOST_WIN32)
    message(FATAL_ERROR "The Qwen4 H64 DLL requires the Windows HIP SDK")
endif()
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" sdk)
set(version_header "${sdk}/include/hip/hip_version.h")
if(NOT EXISTS "${version_header}")
    message(FATAL_ERROR "Set HIP_PATH to the Windows HIP 7.2.1 SDK directory")
endif()
foreach(field MAJOR MINOR PATCH)
    if(field STREQUAL "MAJOR")
        set(expected 7)
    elseif(field STREQUAL "MINOR")
        set(expected 2)
    else()
        set(expected 53211)
    endif()
    file(STRINGS "${version_header}" value REGEX "^[ \t]*#define[ \t]+HIP_VERSION_${field}[ \t]+[0-9]+[ \t]*$")
    list(LENGTH value count)
    if(NOT count EQUAL 1 OR NOT value MATCHES "HIP_VERSION_${field}[ \t]+${expected}[ \t]*$")
        message(FATAL_ERROR "Expected HIP 7.2.1 (${field}=${expected}) in ${sdk}")
    endif()
endforeach()

if(NOT EXISTS "${sdk}/bin/amdhip64_7.dll")
    message(FATAL_ERROR "Missing HIP 7 runtime in ${sdk}/bin")
endif()
if(CHECK_ONLY)
    message(STATUS "CPU-only configuration check passed; no compilation or runtime load")
    return()
endif()
find_program(dumpbin dumpbin REQUIRED)

if(NOT DEFINED OUT)
    set(OUT "${CMAKE_CURRENT_LIST_DIR}/../../build/trellis-hip/qwen-quality/hip721/refined")
endif()
get_filename_component(out_dir "${OUT}" ABSOLUTE)
# Discard experiment switches and cached SDK paths, including HIP_CLANG.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${out_dir}" -G Ninja
            -UTRELLIS_* -UHIP_* "-DHIP_ROOT:PATH=${sdk}" -DHIP_ARCH=gfx1201
            -DHIP64_MSVC_GUARDS=OFF -DTRELLIS_SOLVE_ROWS=ON
            -DTRELLIS_VITERBI=circular -DTRELLIS_RERANK=ON -DTRELLIS_REFINE=ON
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
