"""Prepare an isolated Vulkan harness for the RX 9070 XT experiment."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'build/coop'
out.mkdir(parents=True, exist_ok=True)
src = (root / 'src/vk_device.cpp').read_text()
anchor = 'vk::PhysicalDeviceHostQueryResetFeatures hostReset(true);'
assert src.count(anchor) == 1
(out/'vk_device.cpp').write_text(src.replace(anchor, anchor + '''
    bool found = false;
    for (auto &p : physical.getCooperativeMatrixPropertiesKHR()) {
        using T = vk::ComponentTypeKHR;
        if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 &&
            p.AType == T::eFloat16 && p.BType == T::eFloat16 &&
            p.CType == T::eFloat32 && p.ResultType == T::eFloat32 &&
            p.scope == vk::ScopeKHR::eSubgroup && !p.saturatingAccumulation) found = true;
    }
    if (!found) throw std::runtime_error("Need subgroup FP16xFP16->FP32 16x16x16");
    const char* ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = &ext;
    vk::PhysicalDeviceCooperativeMatrixFeaturesKHR coop(true);
    vk::PhysicalDeviceShaderFloat16Int8Features fp(true);
    hostReset.pNext = &coop;
    coop.pNext = &fp;
'''))
(out/'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.20)
project(coop LANGUAGES CXX)
find_package(Vulkan REQUIRED)
add_library(trial SHARED vk_device.cpp ../../src/vk_context.cpp ../../src/inference.cpp)
target_include_directories(trial PRIVATE ../../src)
target_compile_features(trial PRIVATE cxx_std_20)
target_compile_options(trial PRIVATE /bigobj /utf-8 /permissive-)
target_link_libraries(trial PRIVATE Vulkan::Vulkan)
target_compile_definitions(trial PRIVATE MOE_SHADER="${CMAKE_CURRENT_SOURCE_DIR}/coop.spv")
''')
