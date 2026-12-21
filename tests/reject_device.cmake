execute_process(COMMAND "${EXE}" --device "${DEVICE}" RESULT_VARIABLE status
                OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 20)
string(FIND "${err}" "No matching discrete GPU: ${DEVICE}" match)
if(NOT "${status}" STREQUAL "2" OR match EQUAL -1 OR out MATCHES "selected=" OR err MATCHES "VUID-|VULKAN ERROR")
    message(FATAL_ERROR "Unexpected device selection: ${status} ${out} ${err}")
endif()
