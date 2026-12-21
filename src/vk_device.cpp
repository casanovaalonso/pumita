#include "vk_device.hpp"
#include "vk_context.hpp"
#include "quant/device.hpp"

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

#ifdef MOE_VALIDATE
VKAPI_ATTR vk::Bool32 VKAPI_CALL validationCallback(
    vk::DebugUtilsMessageSeverityFlagBitsEXT,
    vk::DebugUtilsMessageTypeFlagsEXT,
    const vk::DebugUtilsMessengerCallbackDataEXT* data,
    void* userData) noexcept {
    static_cast<std::atomic_bool*>(userData)->store(true, std::memory_order_relaxed);
    std::fprintf(stderr, "VULKAN ERROR: %s\n", data->pMessage);
    return VK_FALSE;
}
#endif

std::string hexBytes(const auto& bytes) {
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (auto byte : bytes) out << std::setw(2) << unsigned(byte);
    return out.str();
}

void printDeviceInfo(const vk::raii::PhysicalDevice& physical, uint32_t selectedFamily) {
    const auto properties = physical.getProperties2<
        vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties,
        vk::PhysicalDeviceDriverProperties, vk::PhysicalDeviceSubgroupProperties>();
    const auto& props = properties.get<vk::PhysicalDeviceProperties2>().properties;
    const auto& ids = properties.get<vk::PhysicalDeviceIDProperties>();
    const auto& driver = properties.get<vk::PhysicalDeviceDriverProperties>();
    const auto& subgroup = properties.get<vk::PhysicalDeviceSubgroupProperties>();
    const auto& limits = props.limits;
    std::cout << "selected=" << props.deviceName.data()
              << "\napi=" << VK_API_VERSION_MAJOR(props.apiVersion) << '.'
              << VK_API_VERSION_MINOR(props.apiVersion) << '.' << VK_API_VERSION_PATCH(props.apiVersion)
#ifdef MOE_VALIDATE
              << " validation=VK_LAYER_KHRONOS_validation sync=on"
#else
              << " validation=off"
#endif
              << "\ndeviceUUID=" << hexBytes(ids.deviceUUID)
              << "\ndriverID=" << vk::to_string(driver.driverID)
              << " driverName=" << driver.driverName.data()
              << " driverInfo=" << driver.driverInfo.data()
              << " driverVersion=" << props.driverVersion
              << "\nsubgroupSize=" << subgroup.subgroupSize
              << " subgroupStages=" << vk::to_string(subgroup.supportedStages)
              << " subgroupOperations=" << vk::to_string(subgroup.supportedOperations)
              << " quadOperationsInAllStages=" << subgroup.quadOperationsInAllStages
              << "\nmaxStorageBufferRange=" << limits.maxStorageBufferRange
              << " maxUniformBufferRange=" << limits.maxUniformBufferRange
              << " minStorageBufferOffsetAlignment=" << limits.minStorageBufferOffsetAlignment
              << " minUniformBufferOffsetAlignment=" << limits.minUniformBufferOffsetAlignment
              << " nonCoherentAtomSize=" << limits.nonCoherentAtomSize
              << " maxMemoryAllocationCount=" << limits.maxMemoryAllocationCount
              << "\ntimestampPeriod=" << limits.timestampPeriod
              << " selectedQueueFamily=" << selectedFamily << '\n';

    const auto queues = physical.getQueueFamilyProperties();
    for (uint32_t i = 0; i < queues.size(); ++i) {
        const auto& queue = queues[i];
        std::cout << "queueFamily=" << i << " flags=" << vk::to_string(queue.queueFlags)
                  << " queueCount=" << queue.queueCount
                  << " timestampValidBits=" << queue.timestampValidBits << '\n';
    }

    const auto extensions = physical.enumerateDeviceExtensionProperties();
    const bool hasMemoryBudget = std::ranges::any_of(extensions, [](const auto& extension) {
        return std::string_view(extension.extensionName.data()) == VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    });
    auto heaps = physical.getMemoryProperties();
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    if (hasMemoryBudget) {
        const auto memory = physical.getMemoryProperties2<
            vk::PhysicalDeviceMemoryProperties2, vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
        heaps = memory.get<vk::PhysicalDeviceMemoryProperties2>().memoryProperties;
        budget = memory.get<vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
    }
    for (uint32_t i = 0; i < heaps.memoryHeapCount; ++i) {
        std::cout << "heap=" << i << " size=" << heaps.memoryHeaps[i].size
                  << " flags=" << vk::to_string(heaps.memoryHeaps[i].flags);
        if (hasMemoryBudget) {
            std::cout << " budget=" << budget.heapBudget[i] << " usage=" << budget.heapUsage[i];
        }
        std::cout << '\n';
    }
}

using quant_amd::Adapter;

// Never combine separate heaps into one apparently contiguous allocation.
uint64_t available(const vk::PhysicalDeviceMemoryBudgetPropertiesEXT& b, uint32_t i) {
    return b.heapBudget[i] - std::min(b.heapBudget[i], b.heapUsage[i]);
}

Adapter inspect(const vk::raii::PhysicalDevice& device) {
    Adapter d;
    const auto p = device.getProperties();
    d.name = p.deviceName.data();
    d.api = p.apiVersion;
    d.driver = std::to_string(p.driverVersion);
    d.discrete = p.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
    d.invocations = p.limits.maxComputeWorkGroupInvocations;
    d.groupX = p.limits.maxComputeWorkGroupSize[0];
    d.shared = p.limits.maxComputeSharedMemorySize;
    d.stage = p.limits.maxPerStageDescriptorStorageBuffers;
    d.set = p.limits.maxDescriptorSetStorageBuffers;
    d.push = p.limits.maxPushConstantsSize;
    d.range = p.limits.maxStorageBufferRange;
    const auto queues = device.getQueueFamilyProperties();
    for (uint32_t i = 0; i < queues.size(); ++i) {
        const auto& q = queues[i];
        if (q.queueCount && q.timestampValidBits && (q.queueFlags & vk::QueueFlagBits::eCompute)) {
            d.family = i;
            d.timestampBits = q.timestampValidBits;
            break;
        }
    }

    for (const auto& ext : device.enumerateDeviceExtensionProperties())
        d.extensions.emplace_back(ext.extensionName.data());
    if (d.api < VK_API_VERSION_1_1) return d;
    const auto ids = device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>()
        .get<vk::PhysicalDeviceIDProperties>();
    d.uuid = hexBytes(ids.deviceUUID);
    if (ids.deviceLUIDValid) d.luid = hexBytes(ids.deviceLUID);
    if (std::ranges::find(d.extensions, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) != d.extensions.end()) {
        const auto pci = device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDevicePCIBusInfoPropertiesEXT>()
            .get<vk::PhysicalDevicePCIBusInfoPropertiesEXT>();
        std::ostringstream out;
        out << std::hex << std::setfill('0') << std::setw(4) << pci.pciDomain << ':'
            << std::setw(2) << pci.pciBus << ':' << std::setw(2) << pci.pciDevice << '.' << pci.pciFunction;
        d.pci = out.str();
    }
    if (std::ranges::find(d.extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) != d.extensions.end()) {
        const auto memory = device.getMemoryProperties2<
            vk::PhysicalDeviceMemoryProperties2, vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
        const auto& heaps = memory.get<vk::PhysicalDeviceMemoryProperties2>().memoryProperties;
        for (uint32_t i = 0; i < heaps.memoryHeapCount; ++i) {
            if (heaps.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
                d.budget = std::max(d.budget.value_or(0),
                    available(memory.get<vk::PhysicalDeviceMemoryBudgetPropertiesEXT>(), i));
        }
    }
    if (d.api >= VK_API_VERSION_1_2) {
        const auto driver = device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDriverProperties>()
            .get<vk::PhysicalDeviceDriverProperties>();
        d.driver = std::string(driver.driverName.data()) + " " + driver.driverInfo.data() + " " + d.driver;
        const auto features = device.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features>();
        const auto& f = features.get<vk::PhysicalDeviceVulkan12Features>();
        d.timeline = f.timelineSemaphore != 0;
        d.hostReset = f.hostQueryReset != 0;
        d.dynamic = features.get<vk::PhysicalDeviceFeatures2>().features.shaderStorageBufferArrayDynamicIndexing != 0;
    }
    return d;
}

size_t choose(const std::vector<Adapter>& adapters, const std::string& name, bool streaming, bool requireQwen) {
    const bool automatic = name.empty() || name == "auto";
    const bool byUuid = name.starts_with("uuid:");
    std::string uuid;
    if (byUuid) {
        uuid = name.substr(5);
        if (uuid.size() != 32 || uuid.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
            throw std::invalid_argument("Expected uuid:<32 hex digits>");
        for (char& c : uuid) if (c >= 'A' && c <= 'F') c = char(c - 'A' + 'a');
    }
    std::optional<size_t> selected;
    for (size_t i = 0; i < adapters.size(); ++i) {
        const auto& d = adapters[i];
        if (!d.discrete) continue;
        if (automatic ? !d.ready(streaming, requireQwen) : (byUuid ? uuid != d.uuid : name != d.name))
            continue;
        if (selected) throw std::runtime_error("Ambiguous discrete GPU selector, specify a unique uuid:<32 hex digits>");
        selected = i;
    }
    if (!selected) throw DeviceNotFound("No matching suitable discrete GPU: " + name);
    if (!adapters[*selected].ready(streaming, requireQwen))
        throw std::runtime_error("Selected GPU lacks required Vulkan capabilities. See quant-amd doctor --json");
    return *selected;
}

} // namespace

std::string quant_amd::Adapter::apiString() const {
    return std::to_string(VK_API_VERSION_MAJOR(api)) + "." + std::to_string(VK_API_VERSION_MINOR(api)) +
           "." + std::to_string(VK_API_VERSION_PATCH(api));
}

bool quant_amd::Adapter::ready(bool streaming, bool requireQwen) const {
    if (api < VK_API_VERSION_1_3 || !timestampBits) return false;
    if (streaming && !(timeline && hostReset && dynamic)) return false;
    return !requireQwen || (streaming && stage >= 9 && set >= 9 && push >= 128 &&
        std::ranges::all_of(shaders, [this](auto s) { return supports(s); }));
}

std::vector<quant_amd::Adapter> quant_amd::inventory() {
    vk::raii::Context context;
    vk::ApplicationInfo app{};
    app.apiVersion = VK_API_VERSION_1_3;
    vk::raii::Instance instance(context, vk::InstanceCreateInfo({}, &app));
    std::vector<Adapter> adapters;
    for (const auto& device : instance.enumeratePhysicalDevices()) adapters.push_back(inspect(device));
    return adapters;
}

std::optional<uint64_t> Gpu::availableBytes(uint32_t heap) const {
    const auto extensions = physical.enumerateDeviceExtensionProperties();
    if (!std::ranges::any_of(extensions, [](const auto& ext) {
        return std::string_view(ext.extensionName.data()) == VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    })) return std::nullopt;
    const auto memory = physical.getMemoryProperties2<
        vk::PhysicalDeviceMemoryProperties2, vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
    if (heap >= memory.get<vk::PhysicalDeviceMemoryProperties2>().memoryProperties.memoryHeapCount)
        throw std::out_of_range("Unknown memory heap");
    return available(memory.get<vk::PhysicalDeviceMemoryBudgetPropertiesEXT>(), heap);
}

Gpu::Gpu(const std::string& name, bool streaming, bool verbose, bool requireQwen) {
    vk::ApplicationInfo appInfo{};
    appInfo.pApplicationName = "moe_vulkan";
    appInfo.apiVersion = VK_API_VERSION_1_3;
    vk::InstanceCreateInfo instanceInfo{};
    instanceInfo.pApplicationInfo = &appInfo;

#ifdef MOE_VALIDATE
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* extensions[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
                                VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME};
    const auto sync = vk::ValidationFeatureEnableEXT::eSynchronizationValidation;
    vk::ValidationFeaturesEXT validation;
    validation.setEnabledValidationFeatures(sync);
    vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{};
    messengerInfo.messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
    messengerInfo.messageType = vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
                                vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
                                vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance;
    messengerInfo.pfnUserCallback = validationCallback;
    messengerInfo.pUserData = &validationFailed;
    instanceInfo.enabledLayerCount = 1;
    instanceInfo.ppEnabledLayerNames = &layer;
    instanceInfo.setPEnabledExtensionNames(extensions);
    validation.pNext = &messengerInfo;
    instanceInfo.pNext = &validation;
#endif

    instance = vk::raii::Instance(context, instanceInfo);
#ifdef MOE_VALIDATE
    messenger = vk::raii::DebugUtilsMessengerEXT(instance, messengerInfo);
#endif

    auto devices = instance.enumeratePhysicalDevices();
    std::vector<Adapter> adapters;
    for (const auto& candidate : devices) adapters.push_back(inspect(candidate));
    checkValidation();
    const auto selected = choose(adapters, name, streaming, requireQwen);
    family = adapters[selected].family;
    timestampBits = adapters[selected].timestampBits;
    physical = std::move(devices[selected]);

    const float priority = 1.0f;
    vk::DeviceQueueCreateInfo queueInfo{};
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    vk::DeviceCreateInfo deviceInfo{};
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    vk::PhysicalDeviceTimelineSemaphoreFeatures timeline(true);
    vk::PhysicalDeviceHostQueryResetFeatures hostReset(true);
    vk::PhysicalDeviceFeatures enabled;
    vk::DeviceQueueCreateInfo queues[]{queueInfo, queueInfo};
    transferFamily = family;
    transferBits = timestampBits;
    if (streaming) {
        timeline.pNext = &hostReset;
        deviceInfo.pNext = &timeline;
        enabled.shaderStorageBufferArrayDynamicIndexing = true;
        deviceInfo.pEnabledFeatures = &enabled;
        auto families = physical.getQueueFamilyProperties();
        using Q = vk::QueueFlagBits;
        for (uint32_t i = 0; i < families.size(); ++i) {
            const auto& q = families[i];
            if (q.queueCount && q.timestampValidBits && (q.queueFlags & Q::eTransfer)
                && !(q.queueFlags & (Q::eGraphics | Q::eCompute))) {
                transferFamily = queues[1].queueFamilyIndex = i;
                transferBits = q.timestampValidBits;
                deviceInfo.setQueueCreateInfos(queues);
                break;
            }
        }
    }
    device = vk::raii::Device(physical, deviceInfo);
    if (verbose) printDeviceInfo(physical, family);
    checkValidation();
}

void Gpu::checkValidation() const {
    if (validationFailed.load(std::memory_order_relaxed)) {
        throw std::runtime_error("VULKAN ERROR: Vulkan validation reported an error");
    }
}
