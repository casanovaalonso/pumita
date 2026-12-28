# Standalone diagnostic. No GPU is opened during compilation.
cmake_minimum_required(VERSION 3.24)
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" sdk)
include("${CMAKE_CURRENT_LIST_DIR}/check_sdk.cmake")
if(CHECK_ONLY)
    message(STATUS "CPU-only configuration check passed; no compilation or runtime load")
    return()
endif()
find_program(dumpbin dumpbin REQUIRED)

if(NOT DEFINED OUT OR OUT STREQUAL "")
    message(FATAL_ERROR "Pass -DOUT=<output directory>")
endif()
get_filename_component(out_dir "${OUT}" ABSOLUTE)
file(MAKE_DIRECTORY "${out_dir}")
find_program(compiler clang++ PATHS "${sdk}/bin" "${sdk}/lib/llvm/bin" NO_DEFAULT_PATH REQUIRED)
set(sdk_flags)
if(EXISTS "${sdk}/lib/llvm/amdgcn/bitcode")
    set(sdk_flags "--rocm-path=${sdk}" "--hip-path=${sdk}"
        "--rocm-device-lib-path=${sdk}/lib/llvm/amdgcn/bitcode" "-I${sdk}/include")
endif()
set(dll "${out_dir}/qwen_mixed_probe.dll")
execute_process(
    COMMAND "${compiler}" -x hip --offload-arch=gfx1201 ${sdk_flags}
            -O3 -std=c++20 -shared -ffp-contract=off
            "${CMAKE_CURRENT_LIST_DIR}/qwen_mixed_probe.hip" -o "${dll}" "-L${sdk}/lib" -lamdhip64
    WORKING_DIRECTORY "${out_dir}" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${dumpbin}" /dependents "${dll}"
    OUTPUT_VARIABLE imports COMMAND_ERROR_IS_FATAL ANY)
string(TOLOWER "${imports}" imports)
if(NOT imports MATCHES "amdhip64_7[.]dll" OR imports MATCHES "amdhip64_6[.]dll")
    message(FATAL_ERROR "Unexpected runtime dependencies: ${imports}")
endif()
execute_process(COMMAND "${dumpbin}" /exports "${dll}"
    OUTPUT_VARIABLE exports COMMAND_ERROR_IS_FATAL ANY)
if(NOT exports MATCHES "qwen_pack_q4")
    message(FATAL_ERROR "Missing Q4 probe entry point")
endif()
file(SHA256 "${dll}" digest)
message(STATUS "${dll} SHA256 ${digest}")
