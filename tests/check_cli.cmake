execute_process(COMMAND "${EXE}" --device "${DEVICE}" RESULT_VARIABLE status
                OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 30)
message("${out}${err}")
if(CONFIG STREQUAL "Debug")
    set(expected "validation=VK_LAYER_KHRONOS_validation sync=on")
else()
    set(expected "validation=off")
endif()
string(FIND "${out}" "selected=${DEVICE}" selected)
if(NOT "${status}" STREQUAL "0" OR selected LESS 0 OR NOT out MATCHES "${expected}"
   OR NOT out MATCHES "uploadMemoryType=[0-9]+ coherent=[01]"
   OR NOT out MATCHES "readbackMemoryType=[0-9]+ coherent=[01]"
   OR NOT out MATCHES "verified_words=4099 gpu_ns=[0-9]+")
    message(FATAL_ERROR "Unexpected Vulkan CLI result (${status}, ${CONFIG})")
endif()
