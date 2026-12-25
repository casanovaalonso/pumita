# Explicit Windows SDK integration check. Compiles without loading the DLL.
cmake_minimum_required(VERSION 3.24)
set(src "${CMAKE_CURRENT_LIST_DIR}/../experiments/trellis_hip")
string(RANDOM LENGTH 12 suffix)
set(out "${CMAKE_CURRENT_BINARY_DIR}/build/h64 check ${suffix}")
find_program(dumpbin dumpbin REQUIRED)
# Reject legacy, preview, and incomplete 7.2 headers before configuration.
set(old "${out}/old-sdk")
file(MAKE_DIRECTORY "${old}/include/hip")
foreach(patch legacy 26024 53212 missing)
    set(header "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n")
    if(patch STREQUAL "legacy")
        set(header "#define HIP_VERSION_MAJOR 6\n#define HIP_VERSION_MINOR 4\n")
    elseif(NOT patch STREQUAL "missing")
        string(APPEND header "#define HIP_VERSION_PATCH ${patch}\n")
    endif()
    file(WRITE "${old}/include/hip/hip_version.h" "${header}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "HIP_PATH=${old}"
                "${CMAKE_COMMAND}" "-DOUT=${out}/rejected" -P "${src}/build_qwen_h64.cmake"
        RESULT_VARIABLE status ERROR_VARIABLE error)
    if(status EQUAL 0 OR NOT error MATCHES "Expected HIP 7[.]2[.]1" OR EXISTS "${out}/rejected")
        message(FATAL_ERROR "HIP patch ${patch} rejection failed: ${error}")
    endif()
endforeach()

# Seed a conflicting experiment in a disposable build directory.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${src}" -B "${out}" -G Ninja
            -DHIP_ARCH=gfx1100 -DTRELLIS_VITERBI=reset -DTRELLIS_PANEL_256=ON
            -DTRELLIS_UPDATE_REUSE=ON -DHIP64_MSVC_GUARDS=ON
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" "-DOUT=${out}" -P "${src}/build_qwen_h64.cmake"
    OUTPUT_VARIABLE log ECHO_OUTPUT_VARIABLE COMMAND_ERROR_IS_FATAL ANY)
foreach(flag --offload-arch=gfx1201 -ffp-contract=off -DTRELLIS_TILED
             -DTRELLIS_VITERBI=2 -DTRELLIS_RERANK=1 -DTRELLIS_REFINE=1
             -DTRELLIS_SOLVE_ROWS=1 -DTRELLIS_SCALE_TRIALS=3 -DTRELLIS_BEAM_WIDTH=4)
    if(NOT log MATCHES "${flag} ")
        message(FATAL_ERROR "Missing compiler flag ${flag}")
    endif()
endforeach()
if(log MATCHES "-DTRELLIS_(PANEL_256|UPDATE_REUSE)|-D__CLANG")
    message(FATAL_ERROR "Stale experiment settings in encoder build")
endif()
execute_process(
    COMMAND "${dumpbin}" /dependents /exports "${out}/trellis_tiled.dll"
    OUTPUT_VARIABLE pe COMMAND_ERROR_IS_FATAL ANY)
foreach(symbol amdhip64_7.dll trellis_mode trellis_ablation create_encoder destroy_encoder)
    string(FIND "${pe}" "${symbol}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Missing ${symbol} in dumpbin output")
    endif()
endforeach()
message(STATUS "H64 encoder build passed in ${out}")
