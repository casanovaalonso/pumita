# Windows research profile. Build the locked fork separately with Ninja Release.
set(QWEN_LLAMA_SOURCE "" CACHE PATH "Trellis2 fork source tree")
set(QWEN_LLAMA_BUILD "" CACHE PATH "Built llama.cpp DLLs and import libraries")
set(QWEN_PYTHON "" CACHE FILEPATH "Python with ROCm")

function(qwen_require_file variable suffix)
    if(NOT IS_ABSOLUTE "${${variable}}" OR NOT EXISTS "${${variable}}${suffix}"
            OR IS_DIRECTORY "${${variable}}${suffix}")
        message(FATAL_ERROR "Set -D${variable} to a valid path. Required file: ${${variable}}${suffix}")
    endif()
endfunction()

foreach(file IN ITEMS ggml/include/ggml.h ggml/include/gguf.h ggml/src/trellis2-table.inc)
    qwen_require_file(QWEN_LLAMA_SOURCE "/${file}")
endforeach()
foreach(file IN ITEMS ggml/src/ggml-base.lib bin/ggml-base.dll)
    qwen_require_file(QWEN_LLAMA_BUILD "/${file}")
endforeach()
if(QUANT_QWEN3_TESTS AND BUILD_TESTING)
    foreach(file IN ITEMS include/llama.h include/llama-cpp.h gguf-py/gguf/__init__.py)
        qwen_require_file(QWEN_LLAMA_SOURCE "/${file}")
    endforeach()
    foreach(file IN ITEMS src/llama.lib ggml/src/ggml.lib
            bin/llama.dll bin/ggml.dll bin/ggml-cpu.dll bin/ggml-vulkan.dll)
        qwen_require_file(QWEN_LLAMA_BUILD "/${file}")
    endforeach()
    qwen_require_file(QWEN_PYTHON "")
endif()
