cmake_minimum_required(VERSION 3.24)
project(moe_vulkan LANGUAGES CXX)
find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)
find_program(SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(MOE_DEVICE "AMD Radeon RX 9070 XT" CACHE STRING "Exact discrete GPU name")
function(compile_shader shader)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp")
    set(dst "${CMAKE_CURRENT_BINARY_DIR}/${shader}.spv")
    add_custom_command(OUTPUT "${dst}"
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -o "${dst}.tmp" "${src}"
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${dst}.tmp"
        COMMAND "${CMAKE_COMMAND}" -E rename "${dst}.tmp" "${dst}"
        DEPENDS "${src}" ${ARGN} VERBATIM)
    add_custom_target(shader_${shader} DEPENDS "${dst}")
endfunction()
compile_shader(smoke)
set(SPV "${CMAKE_CURRENT_BINARY_DIR}/smoke.spv")
add_library(vk_context src/vk_context.cpp src/vk_device.cpp)
target_include_directories(vk_context PUBLIC src)
target_compile_features(vk_context PUBLIC cxx_std_20)
target_link_libraries(vk_context PRIVATE Vulkan::Vulkan)
option(QUANT_VK_VALIDATE "Enable Vulkan validation and synchronization checks in all configurations" OFF)
target_compile_definitions(vk_context PRIVATE $<$<OR:$<CONFIG:Debug>,$<BOOL:${QUANT_VK_VALIDATE}>>:MOE_VALIDATE>)
add_executable(quant-amd src/quant/doctor.cpp)
target_link_libraries(quant-amd PRIVATE vk_context Vulkan::Vulkan)
if(MSVC)
    target_compile_options(quant-amd PRIVATE /W4 /permissive- /utf-8)
endif()
if(MSVC)
    target_compile_options(vk_context PRIVATE /W4 /permissive- /bigobj /utf-8)
endif()
add_executable(moe_bench src/main.cpp)
target_link_libraries(moe_bench PRIVATE vk_context)
target_compile_definitions(moe_bench PRIVATE MOE_SHADER="${SPV}")
add_dependencies(moe_bench shader_smoke)
compile_shader(rotate)
compile_shader(gemv shaders/rtr2.glsl shaders/bf16.glsl)
compile_shader(activate shaders/bf16.glsl)
add_library(experts src/expert.cpp)
target_link_libraries(experts PUBLIC vk_context)
add_dependencies(experts shader_rotate shader_gemv shader_activate)
compile_shader(dense shaders/bf16.glsl)
compile_shader(router)
compile_shader(combine shaders/bf16.glsl)
add_library(moe src/moe.cpp src/trace.cpp)
target_link_libraries(moe PUBLIC experts)
add_dependencies(moe shader_dense shader_router shader_combine)
compile_shader(delay)
target_sources(moe_bench PRIVATE src/bench.cpp src/cache.cpp)
target_link_libraries(moe_bench PRIVATE moe Vulkan::Vulkan)
target_compile_definitions(moe_bench PRIVATE $<$<CONFIG:Debug>:MOE_VALIDATE>)
if(MSVC)
    target_compile_options(moe_bench PRIVATE /bigobj /utf-8 /W4)
endif()
add_dependencies(moe_bench shader_delay)
function(bench_variants prefix)
foreach(wg IN ITEMS 64 128 256)
    foreach(sub IN ITEMS 0 1)
        set(name ${prefix}_${wg}_${sub})
        set(dst "${CMAKE_CURRENT_BINARY_DIR}/${name}.spv")
        add_custom_command(OUTPUT "${dst}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 ${ARGN} -DWG=${wg} -DUSE_SUBGROUP=${sub}
                -o "${dst}.tmp" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/bench_gemv.comp"
            COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${dst}.tmp"
            COMMAND "${CMAKE_COMMAND}" -E rename "${dst}.tmp" "${dst}"
            DEPENDS shaders/bench_gemv.comp shaders/rtr2.glsl VERBATIM)
        add_custom_target(shader_${name} DEPENDS "${dst}")
        add_dependencies(moe_bench shader_${name})
    endforeach()
endforeach()
endfunction()
bench_variants(bench)
bench_variants(bench7 -DRTR2P25=1)
add_library(nano_vulkan SHARED src/inference.cpp)
target_link_libraries(nano_vulkan PRIVATE vk_context Vulkan::Vulkan)
target_compile_definitions(nano_vulkan PRIVATE MOE_SHADER="${SPV}")
if(MSVC)
    target_compile_options(nano_vulkan PRIVATE /bigobj /utf-8 /W4)
endif()
foreach(kernel IN ITEMS engine_expert resident)
    compile_shader(${kernel} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/expert_body.glsl")
    add_dependencies(nano_vulkan shader_${kernel})
endforeach()
foreach(kernel IN ITEMS engine_linear engine_vec engine_gdp engine_attention engine_index engine_q2 engine_h64 engine_ldlq trellis_encode trellis_viterbi)
    compile_shader(${kernel})
    add_dependencies(nano_vulkan shader_${kernel})
endforeach()
add_dependencies(nano_vulkan shader_router shader_activate shader_combine shader_rotate)
add_library(quant_amd SHARED src/quant/context.cpp src/quant/codec.cpp)
target_include_directories(quant_amd PUBLIC include)
target_compile_features(quant_amd PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(quant_amd PRIVATE /W4 /permissive- /utf-8 /fp:precise)
endif()
include(CTest)
option(QUANT_QWEN3_BASE "Build the Windows Qwen3 BF16 base converter" OFF)
option(QUANT_GGUF_CALIBRATION "Build the CPU FFN activation capture helper" OFF)
if(QUANT_GGUF_CALIBRATION)
    if(NOT WIN32)
        message(FATAL_ERROR "The activation capture helper requires the Windows llama.cpp fork build")
    endif()
    include(cmake/Dependencies.cmake)
    add_executable(quant-amd-calibrate src/quant/calibrate_gguf.cpp)
    target_compile_features(quant-amd-calibrate PRIVATE cxx_std_20)
    target_include_directories(quant-amd-calibrate PRIVATE
        "${QWEN_LLAMA_SOURCE}/include" "${QWEN_LLAMA_SOURCE}/ggml/include")
    target_link_libraries(quant-amd-calibrate PRIVATE
        "${QWEN_LLAMA_BUILD}/src/llama.lib" "${QWEN_LLAMA_BUILD}/ggml/src/ggml-base.lib")
    if(MSVC)
        target_compile_options(quant-amd-calibrate PRIVATE /W4 /permissive- /utf-8)
    endif()
    file(GLOB calibration_dlls CONFIGURE_DEPENDS
        "${QWEN_LLAMA_BUILD}/bin/llama.dll" "${QWEN_LLAMA_BUILD}/bin/ggml*.dll")
    # A fork DLL can change without forcing the helper to relink.
    add_custom_target(calibration_runtime
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:quant-amd-calibrate>"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${calibration_dlls}
            "$<TARGET_FILE_DIR:quant-amd-calibrate>" VERBATIM)
    add_dependencies(quant-amd-calibrate calibration_runtime)
    install(TARGETS quant-amd-calibrate RUNTIME DESTINATION bin COMPONENT calibration)
    install(FILES ${calibration_dlls} DESTINATION bin COMPONENT calibration)
endif()
if(QUANT_QWEN3_BASE)
    if(NOT WIN32)
        message(FATAL_ERROR "The base converter requires Windows x64")
    endif()
    include(cmake/Dependencies.cmake)
    set(assets "${CMAKE_CURRENT_BINARY_DIR}/quant_encoder_assets.hpp")
    set(ggml_base "${QWEN_LLAMA_BUILD}/bin/ggml-base.dll")
    add_custom_command(OUTPUT "${assets}"
        COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${assets}" "-DGGML_BASE=${ggml_base}"
            "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EncoderAssets.cmake"
        DEPENDS cmake/EncoderAssets.cmake profiles/qwen3-8b-base.json "${ggml_base}"
            "${CMAKE_CURRENT_BINARY_DIR}/trellis_encode.spv" "${CMAKE_CURRENT_BINARY_DIR}/engine_h64.spv"
        VERBATIM)
    add_dependencies(quant-amd shader_engine_h64 shader_trellis_encode)
    target_sources(quant-amd PRIVATE src/quant/cli.cpp src/inference.cpp "${assets}")
    target_include_directories(quant-amd PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
        "${QWEN_LLAMA_SOURCE}/ggml/include" "${QWEN_LLAMA_SOURCE}/ggml/src")
    target_compile_definitions(quant-amd PRIVATE QUANT_EMBED_ENCODER MOE_SHADER="")
    target_link_libraries(quant-amd PRIVATE bcrypt "${QWEN_LLAMA_BUILD}/ggml/src/ggml-base.lib")
    if(MSVC)
        target_compile_options(quant-amd PRIVATE /bigobj /fp:precise)
    endif()
    add_custom_command(TARGET quant-amd POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${ggml_base}" "$<TARGET_FILE_DIR:quant-amd>/ggml-base.dll" VERBATIM)
    install(TARGETS quant-amd RUNTIME DESTINATION bin COMPONENT core)
    install(FILES "${ggml_base}" DESTINATION bin COMPONENT core)
endif()
if(BUILD_TESTING)
    if(WIN32)
        add_executable(gguf_staging tests/gguf_staging.cpp)
        target_include_directories(gguf_staging PRIVATE src)
        target_compile_features(gguf_staging PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(gguf_staging PRIVATE /W4 /permissive- /utf-8)
        endif()
        add_test(NAME gguf_staging COMMAND gguf_staging)
        add_executable(gguf_digest tests/gguf_digest.cpp)
        target_include_directories(gguf_digest PRIVATE src)
        target_compile_features(gguf_digest PRIVATE cxx_std_20)
        target_link_libraries(gguf_digest PRIVATE bcrypt)
        add_test(NAME gguf_digest COMMAND gguf_digest)
    endif()
    add_executable(quant_codec tests/quant_codec.cpp)
    target_link_libraries(quant_codec PRIVATE quant_amd)
    if(MSVC)
        target_compile_options(quant_codec PRIVATE /W4 /permissive- /utf-8)
    endif()
    target_compile_features(quant_codec PRIVATE cxx_std_20)
    add_test(NAME codec_roundtrip COMMAND quant_codec roundtrip)
    add_test(NAME codec_invalid_size COMMAND quant_codec invalid)
    set(QUANT_DEVICE "auto" CACHE STRING "AMD test selector: auto, exact name or uuid:<32 hex digits>")
    add_executable(amd_dispatch tests/amd_dispatch.cpp src/inference.cpp)
    target_link_libraries(amd_dispatch PRIVATE vk_context Vulkan::Vulkan)
    target_compile_definitions(amd_dispatch PRIVATE MOE_DISPATCH_TEST MOE_SHADER="${SPV}")
    if(MSVC)
        target_compile_options(amd_dispatch PRIVATE /W4 /bigobj /permissive- /utf-8)
    endif()
    add_dependencies(amd_dispatch nano_vulkan)
    add_test(NAME amd_dispatch COMMAND amd_dispatch "${QUANT_DEVICE}")
    set_tests_properties(amd_dispatch PROPERTIES RESOURCE_LOCK amd_gpu TIMEOUT 120
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    option(QUANT_QWEN3_TESTS "Enable Qwen3 experiments with the local llama.cpp fork" OFF)
    if(QUANT_QWEN3_TESTS)
        include(cmake/Dependencies.cmake)
        foreach(check IN ITEMS gguf_q8 gguf_contract gguf_ffn gguf_base)
            add_executable(${check} tests/${check}.cpp)
            target_compile_features(${check} PRIVATE cxx_std_20)
            target_include_directories(${check} PRIVATE src "${QWEN_LLAMA_SOURCE}/ggml/include")
            target_link_libraries(${check} PRIVATE "${QWEN_LLAMA_BUILD}/ggml/src/ggml-base.lib")
            if(MSVC)
                target_compile_options(${check} PRIVATE /W4 /permissive- /utf-8 /fp:precise)
            endif()
            add_test(NAME ${check} COMMAND ${check})
            set_tests_properties(${check} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${QWEN_LLAMA_BUILD}/bin")
        endforeach()
        foreach(check IN ITEMS gguf_trellis gguf_trellis_gpu)
            add_executable(${check} tests/gguf_trellis.cpp)
            target_compile_features(${check} PRIVATE cxx_std_20)
            target_include_directories(${check} PRIVATE src "${QWEN_LLAMA_SOURCE}/ggml/src")
        endforeach()
        target_compile_definitions(gguf_trellis PRIVATE QUANT_TRELLIS_MOCK)
        add_test(NAME gguf_trellis COMMAND gguf_trellis)
        target_link_libraries(gguf_trellis_gpu PRIVATE nano_vulkan)
        add_executable(quant_ggml tests/quant_ggml.cpp)
        target_compile_features(quant_ggml PRIVATE cxx_std_20)
        target_include_directories(quant_ggml PRIVATE
            "${QWEN_LLAMA_SOURCE}/ggml/include" "${QWEN_LLAMA_SOURCE}/ggml/src")
        target_link_libraries(quant_ggml PRIVATE quant_amd "${QWEN_LLAMA_BUILD}/ggml/src/ggml-base.lib")
        if(MSVC)
            target_compile_options(quant_ggml PRIVATE /W4 /permissive- /utf-8)
        endif()
        add_test(NAME codec_ggml COMMAND quant_ggml)
        set_tests_properties(codec_ggml PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${QWEN_LLAMA_BUILD}/bin")
        add_executable(qwen3_choices EXCLUDE_FROM_ALL tests/qwen3_choices.cpp tests/quant_matmul.cpp)
        add_executable(qwen3_logits tests/qwen3_logits.cpp)
        add_executable(moe_logits EXCLUDE_FROM_ALL tests/moe_logits.cpp)
        target_compile_features(moe_logits PRIVATE cxx_std_20)
        target_link_libraries(moe_logits PRIVATE "${QWEN_LLAMA_BUILD}/ggml/src/ggml-cpu.lib")
        add_executable(qwen3_generate tests/qwen3_generate.cpp)
        target_compile_features(qwen3_choices PRIVATE cxx_std_17)
        target_compile_features(qwen3_logits PRIVATE cxx_std_20)
        target_compile_features(qwen3_generate PRIVATE cxx_std_20)
        target_link_libraries(qwen3_logits PRIVATE bcrypt)
        foreach(reader IN ITEMS qwen3_choices qwen3_logits qwen3_generate moe_logits)
            target_include_directories(${reader} PRIVATE
                "${QWEN_LLAMA_SOURCE}/include" "${QWEN_LLAMA_SOURCE}/ggml/include")
            target_link_libraries(${reader} PRIVATE
                "${QWEN_LLAMA_BUILD}/src/llama.lib"
                "${QWEN_LLAMA_BUILD}/ggml/src/ggml.lib"
                "${QWEN_LLAMA_BUILD}/ggml/src/ggml-base.lib")
            set_target_properties(${reader} PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "$<1:${QWEN_LLAMA_BUILD}/bin>")
            if(MSVC)
                target_compile_options(${reader} PRIVATE /W4 /permissive- /utf-8)
            endif()
        endforeach()
        add_test(NAME qwen3_logits_preflight COMMAND "${QWEN_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_qwen3_logits.py" "$<TARGET_FILE:qwen3_logits>")
        add_test(NAME qwen3_generate_preflight COMMAND "${QWEN_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_qwen3_generate.py" "$<TARGET_FILE:qwen3_generate>")
        foreach(check IN ITEMS optimize viterbi)
            add_test(NAME qwen3_${check} COMMAND "${QWEN_PYTHON}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_qwen3_${check}.py")
            set_tests_properties(qwen3_${check} PROPERTIES TIMEOUT 120
                ENVIRONMENT "OPENBLAS_NUM_THREADS=6;OMP_NUM_THREADS=6;QWEN_LLAMA_SOURCE=${QWEN_LLAMA_SOURCE};QWEN_LLAMA_BUILD=${QWEN_LLAMA_BUILD};QWEN_NANO_DLL=$<TARGET_FILE:nano_vulkan>")
        endforeach()
        add_dependencies(qwen3_choices quant-amd)
        set_property(TEST qwen3_viterbi APPEND PROPERTY ENVIRONMENT
            "QWEN_DOCTOR=$<TARGET_FILE:quant-amd>" "QWEN_DEVICE=${QUANT_DEVICE}")
        if(QUANT_VK_VALIDATE)
            # Also validate the reader subprocess. SDK 1.4.335 predates its
            # optional cooperative-matrix maintenance1 feature structure.
            set_property(TEST qwen3_viterbi APPEND PROPERTY ENVIRONMENT
                "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
                "GGML_VK_DISABLE_COOPMAT_MAINTENANCE1=1")
        endif()
        set_tests_properties(qwen3_viterbi PROPERTIES RESOURCE_LOCK amd_gpu TIMEOUT 240
            FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    endif()
    add_executable(router_shader tests/router.cpp)
    target_link_libraries(router_shader PRIVATE vk_context)
    add_dependencies(router_shader shader_router)
    add_test(NAME router_shader COMMAND router_shader "${MOE_DEVICE}" "${CMAKE_CURRENT_BINARY_DIR}/router.spv")
    set_tests_properties(router_shader PROPERTIES TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    add_executable(cache tests/cache.cpp src/cache.cpp)
    target_link_libraries(cache PRIVATE experts)
    add_test(NAME cache COMMAND cache)
    add_test(NAME streaming COMMAND moe_bench --device "${MOE_DEVICE}" --layer 5
        --data "${CMAKE_CURRENT_SOURCE_DIR}/data/l5" --check)
    set_tests_properties(streaming PROPERTIES FIXTURES_REQUIRED t1_vectors TIMEOUT 240
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    add_executable(t4 tests/t4.cpp)
    target_link_libraries(t4 PRIVATE experts)
    set(T4_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv-agent/Scripts/python.exe" CACHE FILEPATH "Python with torch")
    if(WIN32)
        add_test(NAME engine_attention COMMAND "${T4_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine_attention.py" --gpu "${MOE_DEVICE}"
            --dll "$<TARGET_FILE:nano_vulkan>")
        set_tests_properties(engine_attention PROPERTIES TIMEOUT 90
            FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    endif()
    set(LAMQ_ROOT "$ENV{TEMP}/lamq-audit" CACHE PATH "Pinned LookAtMyQuant checkout")
    set(T4_REF "${CMAKE_CURRENT_BINARY_DIR}/t4-verified")
    set(L7_REF "${CMAKE_CURRENT_BINARY_DIR}/l7-verified")
    set(L7_DATA "${CMAKE_CURRENT_SOURCE_DIR}/data/l7")
    set(L7_DEBUG "${CMAKE_CURRENT_BINARY_DIR}/debug_indices7.spv")
    add_custom_command(OUTPUT "${L7_DEBUG}"
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -DRTR2P25=1
            -o "${L7_DEBUG}.tmp" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/debug_indices.comp"
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${L7_DEBUG}.tmp"
        COMMAND "${CMAKE_COMMAND}" -E rename "${L7_DEBUG}.tmp" "${L7_DEBUG}"
        DEPENDS shaders/debug_indices.comp shaders/rtr2.glsl VERBATIM)
    add_executable(codec7 tests/codec.cpp "${L7_DEBUG}")
    target_compile_definitions(codec7 PRIVATE RTR2P25=1)
    target_link_libraries(codec7 PRIVATE vk_context)
    add_test(NAME l7_inputs COMMAND "${T4_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/l7_inputs.py"
        "${L7_REF}" "${LAMQ_ROOT}")
    set_tests_properties(l7_inputs PROPERTIES FIXTURES_SETUP l7_vectors TIMEOUT 600)
    add_test(NAME codec7 COMMAND codec7 "${MOE_DEVICE}" "${L7_DEBUG}" "${L7_DATA}")
    add_test(NAME streaming7 COMMAND moe_bench --device "${MOE_DEVICE}" --layer 7 --data "${L7_DATA}" --check)
    set_tests_properties(codec7 streaming7 PROPERTIES FIXTURES_REQUIRED l7_vectors TIMEOUT 240
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    foreach(layer IN ITEMS 5 7)
        if(layer EQUAL 5)
            set(vectors t1_vectors)
        else()
            set(vectors l7_vectors)
        endif()
        add_test(NAME direct${layer} COMMAND moe_bench --device "${MOE_DEVICE}" --layer ${layer}
            --data "${CMAKE_CURRENT_SOURCE_DIR}/data/l${layer}" --transfer compare --check)
        set_tests_properties(direct${layer} PROPERTIES FIXTURES_REQUIRED ${vectors} TIMEOUT 240
            PASS_REGULAR_EXPRESSION "paired outputs bit-exact"
            FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    endforeach()
    add_test(NAME t4_inputs COMMAND "${T4_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/t4_inputs.py"
        "${T4_REF}" "${LAMQ_ROOT}")
    set_tests_properties(t4_inputs PROPERTIES FIXTURES_REQUIRED pinned_rtr2 FIXTURES_SETUP t1_vectors TIMEOUT 600)
    add_executable(block tests/block.cpp)
    target_link_libraries(block PRIVATE moe)
    add_test(NAME block COMMAND "${T4_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/block.py"
        "$<TARGET_FILE:block>" "${MOE_DEVICE}" "${CMAKE_CURRENT_BINARY_DIR}" "${T4_REF}"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/l5")
    set_tests_properties(block PROPERTIES FIXTURES_REQUIRED t1_vectors TIMEOUT 420
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    foreach(op IN ITEMS rotate expert)
        add_test(NAME ${op} COMMAND "${T4_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/${op}.py"
            "$<TARGET_FILE:t4>" "${MOE_DEVICE}" "${CMAKE_CURRENT_BINARY_DIR}" "${T4_REF}" "${LAMQ_ROOT}")
        set_tests_properties(${op} PROPERTIES FIXTURES_REQUIRED t1_vectors TIMEOUT 240
            FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    endforeach()
    compile_shader(fp32)
    compile_shader(debug_indices shaders/rtr2.glsl)
    add_executable(codec tests/codec.cpp)
    add_dependencies(codec shader_debug_indices)
    target_link_libraries(codec PRIVATE vk_context)
    add_test(NAME codec_inputs COMMAND "${CMAKE_COMMAND}"
        "-DDATA=${CMAKE_CURRENT_SOURCE_DIR}/data/l5" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_codec_inputs.cmake")
    set_tests_properties(codec_inputs PROPERTIES FIXTURES_SETUP pinned_rtr2)
    add_test(NAME codec COMMAND codec "${MOE_DEVICE}" "${CMAKE_CURRENT_BINARY_DIR}/debug_indices.spv"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/l5")
    set_tests_properties(codec PROPERTIES FIXTURES_REQUIRED pinned_rtr2 TIMEOUT 180
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
    add_executable(smoke tests/smoke.cpp)
    target_link_libraries(smoke PRIVATE vk_context)
    add_dependencies(smoke shader_smoke shader_fp32)
    add_test(NAME smoke COMMAND smoke "${MOE_DEVICE}" "${SPV}" "${CMAKE_CURRENT_BINARY_DIR}/fp32.spv")
    add_test(NAME cli COMMAND "${CMAKE_COMMAND}" "-DEXE=$<TARGET_FILE:moe_bench>"
        "-DDEVICE=${MOE_DEVICE}" "-DCONFIG=$<CONFIG>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli.cmake")
    foreach(name IN ITEMS "missing_gpu_t2" "AMD Radeon(TM) Graphics" "AMD Radeon")
        add_test(NAME "reject_${name}" COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:moe_bench>" "-DDEVICE=${name}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/reject_device.cmake")
    endforeach()
    set_tests_properties(smoke cli PROPERTIES TIMEOUT 60 FAIL_REGULAR_EXPRESSION "Validation Error;VUID-;VULKAN ERROR")
endif()

# Standalone experimental parity probe, built explicitly.
compile_shader(p7_trellis)
compile_shader(p7_h64)
add_executable(p7_vulkan EXCLUDE_FROM_ALL tests/p7_vulkan.cpp)
target_link_libraries(p7_vulkan PRIVATE vk_context)
add_dependencies(p7_vulkan shader_p7_trellis shader_p7_h64 shader_engine_h64)
