# Explicit opt-in build of the existing rocBLAS Qwen pipeline; never loads a DLL.
cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_HOST_WIN32)
    message(FATAL_ERROR "The Qwen moments DLL requires the Windows HIP SDK")
endif()
if(NOT DEFINED HIP_ROOT)
    set(HIP_ROOT "$ENV{HIP_PATH}")
endif()
file(TO_CMAKE_PATH "${HIP_ROOT}" sdk)
foreach(required include/hip/hip_version.h include/rocblas/rocblas.h lib/rocblas.lib
                 lib/amdhip64.lib bin/amdhip64_7.dll bin/rocblas.dll)
    if(NOT EXISTS "${sdk}/${required}")
        message(FATAL_ERROR "Missing SDK component: ${sdk}/${required}")
    endif()
endforeach()
find_program(moment_clang clang++ PATHS "${sdk}/bin" "${sdk}/lib/llvm/bin" NO_DEFAULT_PATH REQUIRED)
foreach(field MAJOR MINOR PATCH)
    if(field STREQUAL "MAJOR")
        set(expected 7)
    elseif(field STREQUAL "MINOR")
        set(expected 2)
    else()
        set(expected 53211)
    endif()
    file(STRINGS "${sdk}/include/hip/hip_version.h" value REGEX "^[ \t]*#define[ \t]+HIP_VERSION_${field}[ \t]+[0-9]+[ \t]*$")
    list(LENGTH value count)
    if(NOT count EQUAL 1 OR NOT value MATCHES "HIP_VERSION_${field}[ \t]+${expected}[ \t]*$")
        message(FATAL_ERROR "Expected HIP 7.2.1 (${field}=${expected}) in ${sdk}")
    endif()
endforeach()
# Exact header build from the pinned 7.2.1 lock; package provenance remains separate.
if(NOT DEFINED OUT)
    message(FATAL_ERROR "Set OUT to a separate moments build directory")
endif()
get_filename_component(out_dir "${OUT}" ABSOLUTE)
if(out_dir STREQUAL CMAKE_CURRENT_LIST_DIR)
    message(FATAL_ERROR "OUT must not be the source directory")
endif()
message(STATUS "Qwen rocBLAS: SDK=${sdk}; OUT=${out_dir}; arch=gfx1201")
if(CHECK_ONLY)
    message(STATUS "CPU-only configuration check passed; no compilation or runtime load")
    return()
endif()
find_program(dumpbin dumpbin REQUIRED)
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${out_dir}" -G Ninja
        -UTRELLIS_* -UHIP_* "-DHIP_ROOT:PATH=${sdk}" -DHIP_ARCH=gfx1201
        -DHIP64_MSVC_GUARDS=OFF -DTRELLIS_QWEN_ROCBLAS=ON
        -DTRELLIS_SOLVE_ROWS=ON -DTRELLIS_VITERBI=circular
        -DTRELLIS_RERANK=ON -DTRELLIS_REFINE=ON
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${out_dir}" --target qwen_rocblas --verbose
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${dumpbin}" /dependents "${out_dir}/qwen_rocblas.dll"
    OUTPUT_VARIABLE imports COMMAND_ERROR_IS_FATAL ANY)
string(TOLOWER "${imports}" imports)
if(NOT imports MATCHES "amdhip64_7[.]dll" OR NOT imports MATCHES "rocblas[.]dll"
   OR imports MATCHES "amdhip64_6[.]dll")
    message(FATAL_ERROR "Unexpected moments runtime dependencies: ${imports}")
endif()
file(SHA256 "${out_dir}/qwen_rocblas.dll" digest)
message(STATUS "${out_dir}/qwen_rocblas.dll SHA256 ${digest}")
