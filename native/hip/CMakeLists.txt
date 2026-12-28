cmake_minimum_required(VERSION 3.24)
project(pumita_hip LANGUAGES NONE)

set(HIP_ROOT "$ENV{HIP_PATH}" CACHE PATH "AMD HIP 7.2.1 development SDK")
set(HIP_ARCH "gfx1201" CACHE STRING "HIP GPU target")
file(TO_CMAKE_PATH "${HIP_ROOT}" sdk)
include("${CMAKE_CURRENT_LIST_DIR}/check_sdk.cmake")
find_program(HIP_CLANG clang++ PATHS "${sdk}/bin" "${sdk}/lib/llvm/bin" NO_DEFAULT_PATH REQUIRED)

set(sdk_flags)
if(EXISTS "${sdk}/lib/llvm/amdgcn/bitcode")
    set(sdk_flags "--rocm-path=${sdk}" "--hip-path=${sdk}"
        "--rocm-device-lib-path=${sdk}/lib/llvm/amdgcn/bitcode" "-I${sdk}/include")
endif()

function(encoder_dll name source)
    add_custom_command(OUTPUT "${name}.dll"
        COMMAND "${HIP_CLANG}" -x hip "--offload-arch=${HIP_ARCH}" ${sdk_flags}
                -O3 -std=c++20 -shared -ffp-contract=off ${ARGN}
                "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${name}.dll"
                "-L${sdk}/lib" -lamdhip64
        DEPENDS "${source}" ${encoder_headers} VERBATIM)
    add_custom_target(${name} ALL DEPENDS "${name}.dll")
endfunction()

set(encoder_headers common.hpp factor.hpp beam.hpp wide.hpp viterbi.hpp rerank.hpp channel_gain.hpp
    cholesky.hpp resident.hpp trace.hpp search_bench.hpp)
encoder_dll(trellis_tiled encoder.hip
    -DTRELLIS_TILED -DTRELLIS_BEAM_WIDTH=4 -DTRELLIS_SCALE_TRIALS=3
    -DTRELLIS_VITERBI=2 -DTRELLIS_SOLVE_ROWS=1 -DTRELLIS_RERANK=1 -DTRELLIS_REFINE=1)
set(encoder_headers)
encoder_dll(qwen_mixed_probe qwen_mixed_probe.hip)
