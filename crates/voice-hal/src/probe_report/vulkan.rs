//! Dynamic Vulkan Compute capability probe via `dlopen("libvulkan.so")`.

#[cfg(unix)]
use std::ffi::{c_char, c_void, CStr, CString};

#[cfg(unix)]
use super::fastrpc::{dlsym_opt, probe_dlopen_flags, ProbeDlHandle};
#[cfg(unix)]
use super::sanitize::sanitize_display;
#[cfg(unix)]
use super::VulkanDeviceInfo;
use super::VulkanProbeInfo;

/// Dynamic Vulkan Compute capability probe via `dlopen("libvulkan.so")`.
///
/// Creates a minimal headless `VkInstance` (no surface extensions), enumerates physical devices,
/// queries compute queue count, subgroup size, FP16/INT8/16-bit storage features (respecting
/// Vulkan 1.1+ / 1.2+ `apiVersion`), and inferred UMA heap ratio. Destroys `VkInstance` BEFORE
/// `dlclose` on every exit path via RAII drop ordering.
pub fn probe_vulkan_compute() -> VulkanProbeInfo {
    #[cfg(not(unix))]
    {
        return VulkanProbeInfo::failed("unsupported");
    }
    #[cfg(unix)]
    {
        probe_vulkan_compute_unix()
    }
}

#[cfg(unix)]
fn probe_vulkan_compute_unix() -> VulkanProbeInfo {
    // Standard Vulkan 1.0/1.1/1.2 C-ABI structures (verified against Khronos vulkan_core.h).
    const VK_SUCCESS: i32 = 0;
    const VK_INCOMPLETE: i32 = 5;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1_000_177_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 =
        1_000_280_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1_000_506_000;
    const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: u32 = 0x0000_0004;
    const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: u32 = 0x0000_0010;
    const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C, align(8))]
    struct VkPhysicalDeviceLimitsPrefix {
        // Complete VkPhysicalDeviceLimits is 504 bytes (align 8) on 64-bit;
        // maxComputeWorkGroupInvocations sits at exact byte offset 232.
        raw: [u8; 504],
    }

    #[repr(C)]
    struct VkPhysicalDeviceSparseProperties {
        residency_standard_2d_block_shape: u32,
        residency_standard_2d_multisample_block_shape: u32,
        residency_standard_3d_block_shape: u32,
        residency_aligned_mip_size: u32,
        residency_non_resident_strict: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [c_char; 256],
        pipeline_cache_uuid: [u8; 16],
        limits: VkPhysicalDeviceLimitsPrefix,
        sparse_properties: VkPhysicalDeviceSparseProperties,
    }

    #[repr(C)]
    struct VkExtent3D {
        width: u32,
        height: u32,
        depth: u32,
    }

    #[repr(C)]
    struct VkQueueFamilyProperties {
        queue_flags: u32,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: VkExtent3D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
        _pad: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkPhysicalDeviceSubgroupProperties {
        s_type: u32,
        p_next: *mut c_void,
        subgroup_size: u32,
        supported_stages: u32,
        supported_operations: u32,
        quad_operations_in_all_stages: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties2 {
        s_type: u32,
        p_next: *mut c_void,
        properties: VkPhysicalDeviceProperties,
    }

    #[repr(C)]
    struct VkPhysicalDevice16BitStorageFeatures {
        s_type: u32,
        p_next: *mut c_void,
        storage_buffer_16bit_access: u32,
        uniform_and_storage_buffer_16bit_access: u32,
        storage_push_constant_16: u32,
        storage_input_output_16: u32,
    }

    #[repr(C)]
    struct VkPhysicalDevice8BitStorageFeatures {
        s_type: u32,
        p_next: *mut c_void,
        storage_buffer_8bit_access: u32,
        uniform_and_storage_buffer_8bit_access: u32,
        storage_push_constant_8: u32,
    }

    #[repr(C)]
    struct VkExtensionProperties {
        extension_name: [c_char; 256],
        spec_version: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceShaderFloat16Int8Features {
        s_type: u32,
        p_next: *mut c_void,
        shader_float16: u32,
        shader_int8: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan12Features {
        s_type: u32,
        p_next: *mut c_void,
        // 47 VkBool32 fields in VkPhysicalDeviceVulkan12Features (verified against NDK vulkan_core.h):
        // index 2 = storageBuffer8BitAccess, index 7 = shaderFloat16, index 8 = shaderInt8.
        bools: [u32; 47],
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan13Features {
        s_type: u32,
        p_next: *mut c_void,
        // 15 VkBool32 fields in VkPhysicalDeviceVulkan13Features (NDK r29 size=80):
        // index 13 (offset 68) = shaderIntegerDotProduct.
        bools: [u32; 15],
    }

    #[repr(C)]
    struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
        s_type: u32,
        p_next: *mut c_void,
        shader_integer_dot_product: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
        s_type: u32,
        p_next: *mut c_void,
        cooperative_matrix: u32,
        cooperative_matrix_robust_buffer_access: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        features: [u32; 55],
    }

    // Compile-time layout assertions verified against NDK r29 `<vulkan/vulkan_core.h>` on 64-bit.
    #[cfg(target_pointer_width = "64")]
    {
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties>() == 824);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceProperties, limits) == 296);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps) == 264);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceVulkan12Features>() == 208);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceVulkan13Features>() == 80);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceShaderIntegerDotProductFeatures>() == 24);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceShaderIntegerDotProductFeatures, shader_integer_dot_product) == 16);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>() == 24);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceCooperativeMatrixFeaturesKHR, cooperative_matrix) == 16);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties2>() == 840);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceFeatures2>() == 240);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceSubgroupProperties>() == 32);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceSubgroupProperties, supported_operations) == 24);
    }

    type FnGetInstanceProcAddr = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    type FnCreateInstance =
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type FnDestroyInstance = unsafe extern "C" fn(*mut c_void, *const c_void);
    type FnEnumPhysDevs = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type FnGetPhysProps = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceProperties);
    type FnGetPhysMemProps =
        unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);
    type FnGetQueueProps =
        unsafe extern "C" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties);
    type FnEnumDevExts = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> i32;
    type FnGetPhysProps2 = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceProperties2);
    type FnGetPhysFeats2 = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceFeatures2);

    struct VkInstanceGuard {
        instance: *mut c_void,
        destroy: FnDestroyInstance,
    }
    impl Drop for VkInstanceGuard {
        fn drop(&mut self) {
            if !self.instance.is_null() {
                unsafe {
                    (self.destroy)(self.instance, std::ptr::null());
                }
                self.instance = std::ptr::null_mut();
            }
        }
    }

    let c_lib_candidates = ["libvulkan.so", "libvulkan.so.1"];
    let mut dl_raw: *mut c_void = std::ptr::null_mut();
    for cand in c_lib_candidates {
        if let Ok(c_name) = CString::new(cand) {
            dl_raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
            if !dl_raw.is_null() {
                break;
            }
        }
    }
    if dl_raw.is_null() {
        return VulkanProbeInfo::failed("unavailable");
    }
    // Declare `_dl_guard` BEFORE `vk_guard` so `vkDestroyInstance` runs BEFORE `dlclose`!
    let _dl_guard = ProbeDlHandle(dl_raw);

    let Some(get_proc) = (unsafe { dlsym_opt::<FnGetInstanceProcAddr>(_dl_guard.0, "vkGetInstanceProcAddr") }) else {
        return VulkanProbeInfo::failed("symbols_missing");
    };
    // Verify a reliable loader `vkDestroyInstance` BEFORE creating any VkInstance so an
    // allocated instance can never leak across `dlclose`.
    let loader_destroy = unsafe { dlsym_opt::<FnDestroyInstance>(_dl_guard.0, "vkDestroyInstance") };

    let resolve_vk = |inst: *mut c_void, name: &CStr| -> *mut c_void {
        unsafe { get_proc(inst, name.as_ptr()) }
    };

    let create_ptr = resolve_vk(std::ptr::null_mut(), c"vkCreateInstance");
    if create_ptr.is_null() || loader_destroy.is_none() {
        return VulkanProbeInfo::failed("symbols_missing");
    }
    let fn_create: FnCreateInstance = unsafe { std::mem::transmute(create_ptr) };

    // Request Vulkan 1.3 -> 1.2 -> 1.1 -> 1.0 in descending order; record negotiated instance API level.
    let mut instance: *mut c_void = std::ptr::null_mut();
    let mut negotiated_minor: u32 = 0;
    for (minor_ver, api_ver) in [
        (3u32, (1u32 << 22) | (3u32 << 12)),
        (2u32, (1u32 << 22) | (2u32 << 12)),
        (1u32, (1u32 << 22) | (1u32 << 12)),
        (0u32, 1u32 << 22),
    ] {
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: c"BellbirdDetect".as_ptr(),
            application_version: 1,
            p_engine_name: c"voice-hal".as_ptr(),
            engine_version: 1,
            api_version: api_ver,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
        };
        let rc = unsafe { fn_create(&create_info, std::ptr::null(), &mut instance) };
        if rc == VK_SUCCESS && !instance.is_null() {
            negotiated_minor = minor_ver;
            break;
        }
        instance = std::ptr::null_mut();
    }
    if instance.is_null() {
        return VulkanProbeInfo::failed("create_instance_failed");
    }

    // Immediately wrap in RAII guard using instance-resolved destroy (falling back to loader).
    let destroy_ptr = resolve_vk(instance, c"vkDestroyInstance");
    let fn_destroy: FnDestroyInstance = if !destroy_ptr.is_null() {
        unsafe { std::mem::transmute::<*mut c_void, FnDestroyInstance>(destroy_ptr) }
    } else {
        loader_destroy.unwrap()
    };
    let vk_guard = VkInstanceGuard {
        instance,
        destroy: fn_destroy,
    };

    let enum_ptr = resolve_vk(vk_guard.instance, c"vkEnumeratePhysicalDevices");
    let props_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceProperties");
    let mem_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceMemoryProperties");
    let queue_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceQueueFamilyProperties");
    let dev_ext_ptr = resolve_vk(vk_guard.instance, c"vkEnumerateDeviceExtensionProperties");
    if enum_ptr.is_null() || props_ptr.is_null() || mem_ptr.is_null() || queue_ptr.is_null() {
        return VulkanProbeInfo::failed("symbols_missing");
    }

    let fn_enum: FnEnumPhysDevs = unsafe { std::mem::transmute(enum_ptr) };
    let fn_props: FnGetPhysProps = unsafe { std::mem::transmute(props_ptr) };
    let fn_mem: FnGetPhysMemProps = unsafe { std::mem::transmute(mem_ptr) };
    let fn_queues: FnGetQueueProps = unsafe { std::mem::transmute(queue_ptr) };
    let fn_dev_exts: Option<FnEnumDevExts> = if !dev_ext_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnEnumDevExts>(dev_ext_ptr) })
    } else {
        None
    };

    let props2_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceProperties2");
    let feats2_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceFeatures2");
    let fn_props2: Option<FnGetPhysProps2> = if !props2_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnGetPhysProps2>(props2_ptr) })
    } else {
        None
    };
    let fn_feats2: Option<FnGetPhysFeats2> = if !feats2_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnGetPhysFeats2>(feats2_ptr) })
    } else {
        None
    };

    let mut dev_count: u32 = 0;
    let rc = unsafe { fn_enum(vk_guard.instance, &mut dev_count, std::ptr::null_mut()) };
    if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
        return VulkanProbeInfo::failed("enumerate_failed");
    }
    if dev_count == 0 {
        return VulkanProbeInfo {
            status: "no_devices".to_string(),
            devices: Vec::new(),
        };
    }
    let mut partial = rc == VK_INCOMPLETE;
    let mut cap = dev_count.min(8);
    if dev_count > 8 {
        partial = true;
    }
    let mut phys_devs = vec![std::ptr::null_mut(); cap as usize];
    let rc2 = unsafe { fn_enum(vk_guard.instance, &mut cap, phys_devs.as_mut_ptr()) };
    if rc2 != VK_SUCCESS && rc2 != VK_INCOMPLETE {
        return VulkanProbeInfo::failed("enumerate_failed");
    }
    if rc2 == VK_INCOMPLETE {
        partial = true;
    }
    phys_devs.truncate((cap as usize).min(phys_devs.len()));

    let mut devices = Vec::with_capacity(phys_devs.len());
    for pdev in phys_devs {
        if pdev.is_null() {
            continue;
        }
        let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        unsafe { fn_props(pdev, &mut props) };
        let major = (props.api_version >> 22) & 0x7f;
        let minor = (props.api_version >> 12) & 0x3ff;
        let patch = props.api_version & 0xfff;

        let nul_pos = props
            .device_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(props.device_name.len());
        let name_bytes: Vec<u8> = props.device_name[..nul_pos].iter().map(|&c| c as u8).collect();
        let name = sanitize_display(&String::from_utf8_lossy(&name_bytes), 64);

        let device_type = match props.device_type {
            1 => "INTEGRATED_GPU",
            2 => "DISCRETE_GPU",
            3 => "VIRTUAL_GPU",
            4 => "CPU",
            _ => "OTHER",
        }
        .to_string();

        // Exact byte offsets inside VkPhysicalDeviceLimits verified against NDK r29 vulkan_core.h:
        //   216 = maxComputeSharedMemorySize, 232 = maxComputeWorkGroupInvocations,
        //   236..248 = maxComputeWorkGroupSize[3].
        let read_limit_u32 = |off: usize| -> u32 {
            u32::from_ne_bytes([
                props.limits.raw[off],
                props.limits.raw[off + 1],
                props.limits.raw[off + 2],
                props.limits.raw[off + 3],
            ])
        };
        let max_shared_mem = read_limit_u32(216);
        let max_wg_invocations = read_limit_u32(232);
        let max_wg_size = [
            read_limit_u32(236),
            read_limit_u32(240),
            read_limit_u32(244),
        ];

        // Compute queue families
        let mut q_count: u32 = 0;
        unsafe { fn_queues(pdev, &mut q_count, std::ptr::null_mut()) };
        if q_count > 16 {
            partial = true;
        }
        let q_cap = q_count.min(16) as usize;
        let mut q_props: Vec<VkQueueFamilyProperties> =
            (0..q_cap).map(|_| unsafe { std::mem::zeroed() }).collect();
        let mut q_got = q_cap as u32;
        if q_got > 0 {
            unsafe { fn_queues(pdev, &mut q_got, q_props.as_mut_ptr()) };
        }
        let q_valid = (q_got as usize).min(q_props.len());
        let compute_queue_count: u32 = q_props[..q_valid]
            .iter()
            .filter(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .map(|q| q.queue_count)
            .sum();

        // Memory properties -> device_local_mb & UMA inference
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { fn_mem(pdev, &mut mem_props) };
        let heap_count = (mem_props.memory_heap_count as usize).min(16);
        let type_count = (mem_props.memory_type_count as usize).min(32);
        let mut heap_host_visible = [false; 16];
        for mt in &mem_props.memory_types[..type_count] {
            let hi = mt.heap_index as usize;
            if hi < heap_count
                && (mt.property_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                && (mt.property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0
            {
                heap_host_visible[hi] = true;
            }
        }
        let mut total_dev_local: u64 = 0;
        let mut host_vis_dev_local: u64 = 0;
        for (hi, h) in mem_props.memory_heaps[..heap_count].iter().enumerate() {
            if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                total_dev_local = total_dev_local.saturating_add(h.size);
                if heap_host_visible[hi] {
                    host_vis_dev_local = host_vis_dev_local.saturating_add(h.size);
                }
            }
        }
        let uma_inferred = total_dev_local > 0
            && (host_vis_dev_local.saturating_mul(100) >= total_dev_local.saturating_mul(75));

        // Vulkan 1.1+ Subgroup properties & shader/storage/dot/cooperative-matrix features
        let mut subgroup_size = None;
        let mut subgroup_arithmetic = None;
        let mut subgroup_shuffle = None;
        let mut shader_float16 = None;
        let mut shader_int8 = None;
        let mut storage_16bit = None;
        let mut storage_8bit = None;
        let mut shader_integer_dot_product = None;
        let mut cooperative_matrix = None;

        // Effective API level is min(negotiated instance version, physical device version).
        let eff_v13 = (major > 1 || (major == 1 && minor >= 3)) && negotiated_minor >= 3;
        let eff_v12 = (major > 1 || (major == 1 && minor >= 2)) && negotiated_minor >= 2;
        let eff_v11 = (major > 1 || (major == 1 && minor >= 1)) && negotiated_minor >= 1;

        if eff_v11 {
            if let Some(f2) = fn_props2 {
                let mut sg = VkPhysicalDeviceSubgroupProperties {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                    p_next: std::ptr::null_mut(),
                    subgroup_size: 0,
                    supported_stages: 0,
                    supported_operations: 0,
                    quad_operations_in_all_stages: 0,
                };
                let mut p2 = VkPhysicalDeviceProperties2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    p_next: (&mut sg as *mut VkPhysicalDeviceSubgroupProperties).cast(),
                    properties: unsafe { std::mem::zeroed() },
                };
                unsafe { f2(pdev, &mut p2) };
                if sg.subgroup_size > 0 {
                    subgroup_size = Some(sg.subgroup_size);
                    subgroup_arithmetic =
                        Some((sg.supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
                    subgroup_shuffle =
                        Some((sg.supported_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0);
                }
            }

            if let Some(f2) = fn_feats2 {
                // Enumerate device extensions so KHR feature structs are ONLY chained when advertised.
                let mut has_fp16_i8_ext = false;
                let mut has_8bit_ext = false;
                let mut has_int8_dot_ext = false;
                let mut has_coop_matrix_ext = false;
                if let Some(enum_ext) = fn_dev_exts {
                    let mut ext_count: u32 = 0;
                    let erc = unsafe {
                        enum_ext(pdev, std::ptr::null(), &mut ext_count, std::ptr::null_mut())
                    };
                    if erc != VK_SUCCESS {
                        partial = true;
                    }
                    if (erc == VK_SUCCESS || erc == VK_INCOMPLETE) && ext_count > 0 {
                        if ext_count > 512 {
                            partial = true;
                        }
                        let mut cap_e = ext_count.min(512);
                        let mut exts: Vec<VkExtensionProperties> = (0..cap_e)
                            .map(|_| unsafe { std::mem::zeroed() })
                            .collect();
                        let erc2 = unsafe {
                            enum_ext(pdev, std::ptr::null(), &mut cap_e, exts.as_mut_ptr())
                        };
                        if erc2 != VK_SUCCESS {
                            partial = true;
                        }
                        if erc2 == VK_SUCCESS || erc2 == VK_INCOMPLETE {
                            let n = (cap_e as usize).min(exts.len());
                            for e in &exts[..n] {
                                let nul = e
                                    .extension_name
                                    .iter()
                                    .position(|&c| c == 0)
                                    .unwrap_or(e.extension_name.len());
                                let bytes: Vec<u8> =
                                    e.extension_name[..nul].iter().map(|&c| c as u8).collect();
                                match bytes.as_slice() {
                                    b"VK_KHR_shader_float16_int8" => has_fp16_i8_ext = true,
                                    b"VK_KHR_8bit_storage" => has_8bit_ext = true,
                                    b"VK_KHR_shader_integer_dot_product" => has_int8_dot_ext = true,
                                    b"VK_KHR_cooperative_matrix" => has_coop_matrix_ext = true,
                                    _ => {}
                                }
                            }
                        }
                    }
                } else {
                    partial = true;
                }

                let mut s16 = VkPhysicalDevice16BitStorageFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                    p_next: std::ptr::null_mut(),
                    storage_buffer_16bit_access: 0,
                    uniform_and_storage_buffer_16bit_access: 0,
                    storage_push_constant_16: 0,
                    storage_input_output_16: 0,
                };
                let mut head: *mut c_void =
                    (&mut s16 as *mut VkPhysicalDevice16BitStorageFeatures).cast();

                let mut v12 = VkPhysicalDeviceVulkan12Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                    p_next: std::ptr::null_mut(),
                    bools: [0; 47],
                };
                let mut v13 = VkPhysicalDeviceVulkan13Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                    p_next: std::ptr::null_mut(),
                    bools: [0; 15],
                };
                let mut fp16_i8 = VkPhysicalDeviceShaderFloat16Int8Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                    p_next: std::ptr::null_mut(),
                    shader_float16: 0,
                    shader_int8: 0,
                };
                let mut s8 = VkPhysicalDevice8BitStorageFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                    p_next: std::ptr::null_mut(),
                    storage_buffer_8bit_access: 0,
                    uniform_and_storage_buffer_8bit_access: 0,
                    storage_push_constant_8: 0,
                };
                let mut dot_khr = VkPhysicalDeviceShaderIntegerDotProductFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                    p_next: std::ptr::null_mut(),
                    shader_integer_dot_product: 0,
                };
                let mut coop_khr = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                    p_next: std::ptr::null_mut(),
                    cooperative_matrix: 0,
                    cooperative_matrix_robust_buffer_access: 0,
                };

                if eff_v12 {
                    v12.p_next = head;
                    head = (&mut v12 as *mut VkPhysicalDeviceVulkan12Features).cast();
                } else {
                    if has_fp16_i8_ext {
                        fp16_i8.p_next = head;
                        head = (&mut fp16_i8 as *mut VkPhysicalDeviceShaderFloat16Int8Features)
                            .cast();
                    }
                    if has_8bit_ext {
                        s8.p_next = head;
                        head = (&mut s8 as *mut VkPhysicalDevice8BitStorageFeatures).cast();
                    }
                }
                if eff_v13 {
                    v13.p_next = head;
                    head = (&mut v13 as *mut VkPhysicalDeviceVulkan13Features).cast();
                } else if has_int8_dot_ext {
                    dot_khr.p_next = head;
                    head = (&mut dot_khr as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures)
                        .cast();
                }
                if has_coop_matrix_ext {
                    coop_khr.p_next = head;
                    head = (&mut coop_khr as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                        .cast();
                }

                let mut feat2 = VkPhysicalDeviceFeatures2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    p_next: head,
                    features: [0; 55],
                };
                unsafe { f2(pdev, &mut feat2) };
                storage_16bit = Some(s16.storage_buffer_16bit_access != 0);
                if eff_v12 {
                    storage_8bit = Some(v12.bools[2] != 0);
                    shader_float16 = Some(v12.bools[7] != 0);
                    shader_int8 = Some(v12.bools[8] != 0);
                } else {
                    if has_fp16_i8_ext {
                        shader_float16 = Some(fp16_i8.shader_float16 != 0);
                        shader_int8 = Some(fp16_i8.shader_int8 != 0);
                    }
                    if has_8bit_ext {
                        storage_8bit = Some(s8.storage_buffer_8bit_access != 0);
                    }
                }
                if eff_v13 {
                    shader_integer_dot_product = Some(v13.bools[13] != 0);
                } else if has_int8_dot_ext {
                    shader_integer_dot_product = Some(dot_khr.shader_integer_dot_product != 0);
                } else {
                    shader_integer_dot_product = Some(false);
                }
                cooperative_matrix = Some(has_coop_matrix_ext && coop_khr.cooperative_matrix != 0);
            }
        }

        devices.push(VulkanDeviceInfo {
            name,
            vendor_id_hex: format!("0x{:04x}", props.vendor_id),
            device_type,
            api_version: format!("{major}.{minor}.{patch}"),
            driver_version_hex: format!("0x{:x}", props.driver_version),
            compute_queue_count,
            max_compute_shared_memory_bytes: max_shared_mem,
            max_compute_workgroup_invocations: max_wg_invocations,
            max_compute_workgroup_size: max_wg_size,
            subgroup_size,
            subgroup_arithmetic,
            subgroup_shuffle,
            shader_float16,
            shader_int8,
            storage_16bit,
            storage_8bit,
            shader_integer_dot_product,
            cooperative_matrix,
            device_local_mb: total_dev_local / (1024 * 1024),
            uma_inferred,
        });
    }

    drop(vk_guard);
    VulkanProbeInfo {
        status: if partial { "partial" } else { "ok" }.to_string(),
        devices,
    }
}
