use std::borrow::Cow;
use tweak_shader_core::wgpu;

#[derive(Debug)]
pub struct GpuBgraPipelines {
    pub unpack_pipeline: wgpu::ComputePipeline,
    pub unpack_layout: wgpu::BindGroupLayout,
    pub pack_pipeline: wgpu::ComputePipeline,
    pub pack_layout: wgpu::BindGroupLayout,
}

impl GpuBgraPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let unpack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_bgra32f_unpack layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let pack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_bgra32f_pack layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let unpack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_bgra32f_unpack"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "./resources/gpu_bgra32f_unpack.wgsl"
            ))),
        });
        let pack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_bgra32f_pack"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "./resources/gpu_bgra32f_pack.wgsl"
            ))),
        });

        let unpack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_bgra32f_unpack pl"),
            bind_group_layouts: &[Some(&unpack_layout)],
            immediate_size: 0,
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_bgra32f_pack pl"),
            bind_group_layouts: &[Some(&pack_layout)],
            immediate_size: 0,
        });

        let unpack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_bgra32f_unpack"),
            layout: Some(&unpack_pl),
            module: &unpack_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_bgra32f_pack"),
            layout: Some(&pack_pl),
            module: &pack_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            unpack_pipeline,
            unpack_layout,
            pack_pipeline,
            pack_layout,
        }
    }
}

#[cfg(target_os = "windows")]
mod win_cuda {
    use super::GpuBgraPipelines;
    use crate::render::{collect_frame_params, evaluate_audio, sync_worker_uniforms, upload_audio_textures};
    use crate::{Local, PluginState, TweakShaderGlobal};
    use after_effects as ae;
    use after_effects::{
        Error, GpuDeviceSetdownExtra, GpuDeviceSetupExtra, GpuFramework, OutFlags2,
        SmartRenderCallbacks, SmartRenderExtra, pf,
    };
    use ash::vk;
    use bytemuck::{Pod, Zeroable};
    use libloading::Library;
    use parking_lot::Mutex;
    use std::ffi::c_void;
    use std::sync::Arc;
    use tweak_shader_core::wgpu;
    use tweak_shader_core::wgpu::util::DeviceExt;

    type CuResult = i32;
    type CuDevicePtr = u64;
    type CuContext = *mut c_void;
    type CuStream = *mut c_void;
    type CuExternalMemory = *mut c_void;

    const CUDA_SUCCESS: CuResult = 0;
    const CU_MEMORYTYPE_DEVICE: u32 = 2;
    const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32: u32 = 2;

    #[repr(C)]
    struct CudaExternalMemoryHandleDesc {
        handle_type: u32,
        _pad0: u32,
        win32_handle: *mut c_void,
        win32_name: *const c_void,
        size: u64,
        flags: u32,
        reserved: [u32; 16],
    }

    #[repr(C)]
    struct CudaExternalMemoryBufferDesc {
        offset: u64,
        size: u64,
        flags: u32,
        reserved: [u32; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CudaMemcpy2D {
        src_x_in_bytes: usize,
        src_y: usize,
        src_memory_type: u32,
        _pad_src: u32,
        src_host: *const c_void,
        src_device: CuDevicePtr,
        src_array: *mut c_void,
        src_pitch: usize,
        dst_x_in_bytes: usize,
        dst_y: usize,
        dst_memory_type: u32,
        _pad_dst: u32,
        dst_host: *mut c_void,
        dst_device: CuDevicePtr,
        dst_array: *mut c_void,
        dst_pitch: usize,
        width_in_bytes: usize,
        height: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct BgraParams {
        width: u32,
        height: u32,
        stride_pixels: u32,
        _pad: u32,
    }

    struct CudaApi {
        _lib: Library,
        cu_ctx_push_current: unsafe extern "C" fn(CuContext) -> CuResult,
        cu_ctx_pop_current: unsafe extern "C" fn(*mut CuContext) -> CuResult,
        cu_import_external_memory:
            unsafe extern "C" fn(*mut CuExternalMemory, *const CudaExternalMemoryHandleDesc) -> CuResult,
        cu_external_memory_get_mapped_buffer: unsafe extern "C" fn(
            *mut CuDevicePtr,
            CuExternalMemory,
            *const CudaExternalMemoryBufferDesc,
        ) -> CuResult,
        cu_destroy_external_memory: unsafe extern "C" fn(CuExternalMemory) -> CuResult,
        cu_memcpy_2d_async: unsafe extern "C" fn(*const CudaMemcpy2D, CuStream) -> CuResult,
        cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
        cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    }

    // Safety: CUDA driver API function pointers are process-wide and thread-safe.
    unsafe impl Send for CudaApi {}
    unsafe impl Sync for CudaApi {}

    impl CudaApi {
        fn load() -> Result<Self, String> {
            unsafe {
                let lib = Library::new("nvcuda.dll")
                    .map_err(|e| format!("Failed to load nvcuda.dll: {e}"))?;
                let cu_ctx_push_current = *lib
                    .get::<unsafe extern "C" fn(CuContext) -> CuResult>(b"cuCtxPushCurrent_v2\0")
                    .map_err(|e| format!("missing cuCtxPushCurrent_v2: {e}"))?;
                let cu_ctx_pop_current = *lib
                    .get::<unsafe extern "C" fn(*mut CuContext) -> CuResult>(b"cuCtxPopCurrent_v2\0")
                    .map_err(|e| format!("missing cuCtxPopCurrent_v2: {e}"))?;
                let cu_import_external_memory = *lib
                    .get::<unsafe extern "C" fn(
                        *mut CuExternalMemory,
                        *const CudaExternalMemoryHandleDesc,
                    ) -> CuResult>(b"cuImportExternalMemory\0")
                    .map_err(|e| format!("missing cuImportExternalMemory: {e}"))?;
                let cu_external_memory_get_mapped_buffer = *lib
                    .get::<unsafe extern "C" fn(
                        *mut CuDevicePtr,
                        CuExternalMemory,
                        *const CudaExternalMemoryBufferDesc,
                    ) -> CuResult>(b"cuExternalMemoryGetMappedBuffer\0")
                    .map_err(|e| format!("missing cuExternalMemoryGetMappedBuffer: {e}"))?;
                let cu_destroy_external_memory = *lib
                    .get::<unsafe extern "C" fn(CuExternalMemory) -> CuResult>(
                        b"cuDestroyExternalMemory\0",
                    )
                    .map_err(|e| format!("missing cuDestroyExternalMemory: {e}"))?;
                let cu_memcpy_2d_async = *lib
                    .get::<unsafe extern "C" fn(*const CudaMemcpy2D, CuStream) -> CuResult>(
                        b"cuMemcpy2DAsync_v2\0",
                    )
                    .map_err(|e| format!("missing cuMemcpy2DAsync_v2: {e}"))?;
                let cu_stream_synchronize = *lib
                    .get::<unsafe extern "C" fn(CuStream) -> CuResult>(b"cuStreamSynchronize\0")
                    .map_err(|e| format!("missing cuStreamSynchronize: {e}"))?;
                let cu_mem_free = *lib
                    .get::<unsafe extern "C" fn(CuDevicePtr) -> CuResult>(b"cuMemFree_v2\0")
                    .map_err(|e| format!("missing cuMemFree_v2: {e}"))?;

                Ok(Self {
                    _lib: lib,
                    cu_ctx_push_current,
                    cu_ctx_pop_current,
                    cu_import_external_memory,
                    cu_external_memory_get_mapped_buffer,
                    cu_destroy_external_memory,
                    cu_memcpy_2d_async,
                    cu_stream_synchronize,
                    cu_mem_free,
                })
            }
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    struct SharedCudaVulkanBuffer {
        wgpu_buffer: Option<wgpu::Buffer>,
        vk_buffer: vk::Buffer,
        vk_memory: vk::DeviceMemory,
        cuda_ext_mem: CuExternalMemory,
        cuda_ptr: CuDevicePtr,
        size: u64,
        raw_device: ash::Device,
        cuda: Arc<CudaApi>,
    }

    unsafe impl Send for SharedCudaVulkanBuffer {}
    unsafe impl Sync for SharedCudaVulkanBuffer {}

    impl SharedCudaVulkanBuffer {
        fn new(device: &wgpu::Device, cuda: Arc<CudaApi>, size: u64) -> Result<Self, String> {
            let aligned_size = size.max(256);

            let (raw_instance, raw_device, phys_dev) = unsafe {
                let Some(hal_dev) = device.as_hal::<wgpu::hal::api::Vulkan>() else {
                    return Err("wgpu device is not running on Vulkan backend".to_owned());
                };
                if !hal_dev
                    .enabled_device_extensions()
                    .contains(&ash::khr::external_memory_win32::NAME)
                {
                    return Err("VK_KHR_external_memory_win32 not enabled on Vulkan device".to_owned());
                }
                (
                    hal_dev.shared_instance().raw_instance().clone(),
                    hal_dev.raw_device().clone(),
                    hal_dev.raw_physical_device(),
                )
            };

            let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let buf_info = vk::BufferCreateInfo::default()
                .size(aligned_size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext_buf_info);

            let vk_buffer = unsafe { raw_device.create_buffer(&buf_info, None) }
                .map_err(|e| format!("vkCreateBuffer failed: {e:?}"))?;

            let mem_reqs = unsafe { raw_device.get_buffer_memory_requirements(vk_buffer) };
            let mem_props =
                unsafe { raw_instance.get_physical_device_memory_properties(phys_dev) };

            let mem_type_idx = (0..mem_props.memory_type_count)
                .find(|&i| {
                    let supported = (mem_reqs.memory_type_bits & (1 << i)) != 0;
                    let dev_local = mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                    supported && dev_local
                })
                .ok_or_else(|| {
                    unsafe { raw_device.destroy_buffer(vk_buffer, None) };
                    "No suitable DEVICE_LOCAL Vulkan memory type".to_owned()
                })?;

            let mut export_info = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_reqs.size)
                .memory_type_index(mem_type_idx)
                .push_next(&mut export_info);

            let vk_memory = unsafe { raw_device.allocate_memory(&alloc_info, None) }.map_err(|e| {
                unsafe { raw_device.destroy_buffer(vk_buffer, None) };
                format!("vkAllocateMemory failed: {e:?}")
            })?;

            if let Err(e) = unsafe { raw_device.bind_buffer_memory(vk_buffer, vk_memory, 0) } {
                unsafe {
                    raw_device.free_memory(vk_memory, None);
                    raw_device.destroy_buffer(vk_buffer, None);
                }
                return Err(format!("vkBindBufferMemory failed: {e:?}"));
            }

            let ext_mem_fn = ash::khr::external_memory_win32::Device::new(&raw_instance, &raw_device);
            let win32_info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(vk_memory)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

            let win32_handle = unsafe { ext_mem_fn.get_memory_win32_handle(&win32_info) }.map_err(
                |e| {
                    unsafe {
                        raw_device.free_memory(vk_memory, None);
                        raw_device.destroy_buffer(vk_buffer, None);
                    }
                    format!("vkGetMemoryWin32HandleKHR failed: {e:?}")
                },
            )?;

            let cu_handle_desc = CudaExternalMemoryHandleDesc {
                handle_type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
                _pad0: 0,
                win32_handle: win32_handle as *mut c_void,
                win32_name: std::ptr::null(),
                size: mem_reqs.size,
                flags: 0,
                reserved: [0; 16],
            };

            let mut cuda_ext_mem: CuExternalMemory = std::ptr::null_mut();
            let import_res =
                unsafe { (cuda.cu_import_external_memory)(&mut cuda_ext_mem, &cu_handle_desc) };
            unsafe {
                let _ = CloseHandle(win32_handle as *mut c_void);
            }

            if import_res != CUDA_SUCCESS || cuda_ext_mem.is_null() {
                unsafe {
                    raw_device.free_memory(vk_memory, None);
                    raw_device.destroy_buffer(vk_buffer, None);
                }
                return Err(format!("cuImportExternalMemory failed with code {import_res}"));
            }

            let buf_desc = CudaExternalMemoryBufferDesc {
                offset: 0,
                size: aligned_size,
                flags: 0,
                reserved: [0; 16],
            };
            let mut cuda_ptr: CuDevicePtr = 0;
            let map_res = unsafe {
                (cuda.cu_external_memory_get_mapped_buffer)(&mut cuda_ptr, cuda_ext_mem, &buf_desc)
            };
            if map_res != CUDA_SUCCESS || cuda_ptr == 0 {
                unsafe {
                    (cuda.cu_destroy_external_memory)(cuda_ext_mem);
                    raw_device.free_memory(vk_memory, None);
                    raw_device.destroy_buffer(vk_buffer, None);
                }
                return Err(format!(
                    "cuExternalMemoryGetMappedBuffer failed with code {map_res}"
                ));
            }

            let hal_buf = unsafe { wgpu::hal::vulkan::Buffer::from_raw(vk_buffer) };
            let wgpu_buffer = unsafe {
                device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                    hal_buf,
                    &wgpu::BufferDescriptor {
                        label: Some("CUDA-Vulkan Shared Buffer"),
                        size: aligned_size,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                )
            };

            Ok(Self {
                wgpu_buffer: Some(wgpu_buffer),
                vk_buffer,
                vk_memory,
                cuda_ext_mem,
                cuda_ptr,
                size: aligned_size,
                raw_device,
                cuda,
            })
        }
    }

    impl Drop for SharedCudaVulkanBuffer {
        fn drop(&mut self) {
            drop(self.wgpu_buffer.take());
            unsafe {
                if self.cuda_ptr != 0 {
                    let _ = (self.cuda.cu_mem_free)(self.cuda_ptr);
                }
                if !self.cuda_ext_mem.is_null() {
                    let _ = (self.cuda.cu_destroy_external_memory)(self.cuda_ext_mem);
                }
                self.raw_device.destroy_buffer(self.vk_buffer, None);
                self.raw_device.free_memory(self.vk_memory, None);
            }
        }
    }

    struct CudaContextGuard<'a> {
        cuda: &'a CudaApi,
        active: bool,
    }

    impl<'a> CudaContextGuard<'a> {
        fn push(cuda: &'a CudaApi, ctx: CuContext) -> Result<Self, String> {
            let res = unsafe { (cuda.cu_ctx_push_current)(ctx) };
            if res != CUDA_SUCCESS {
                return Err(format!("cuCtxPushCurrent_v2 failed: {res}"));
            }
            Ok(Self { cuda, active: true })
        }
    }

    impl Drop for CudaContextGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                let mut popped: CuContext = std::ptr::null_mut();
                unsafe {
                    let _ = (self.cuda.cu_ctx_pop_current)(&mut popped);
                }
            }
        }
    }

    struct GpuInputSlot {
        shared: SharedCudaVulkanBuffer,
        tex: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    }

    struct InteropScratch {
        inputs: std::collections::HashMap<String, GpuInputSlot>,
        output_shared: Option<SharedCudaVulkanBuffer>,
        output_tex: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    }

    pub struct CudaInteropDevice {
        cuda: Arc<CudaApi>,
        context: CuContext,
        stream: CuStream,
        scratch: Mutex<InteropScratch>,
    }

    unsafe impl Send for CudaInteropDevice {}
    unsafe impl Sync for CudaInteropDevice {}

    pub fn supports_vulkan_external_memory(device: &wgpu::Device) -> bool {
        unsafe {
            device
                .as_hal::<wgpu::hal::api::Vulkan>()
                .is_some_and(|hal| {
                    hal.enabled_device_extensions()
                        .contains(&ash::khr::external_memory_win32::NAME)
                })
        }
    }

    pub fn handle_gpu_device_setup(
        global: &TweakShaderGlobal,
        in_data: ae::InData,
        mut out_data: ae::OutData,
        extra: &mut GpuDeviceSetupExtra,
    ) -> Result<(), Error> {
        if extra.what_gpu() != GpuFramework::Cuda {
            return Ok(());
        }

        let Some(g) = global.as_init() else {
            return Ok(());
        };
        if !g.supports_vulkan_external_mem {
            log::info!("GpuDeviceSetup: Vulkan external memory unavailable; using CPU SmartRender.");
            return Ok(());
        }

        let Ok(cuda) = CudaApi::load() else {
            log::info!("GpuDeviceSetup: nvcuda.dll unavailable; using CPU SmartRender.");
            return Ok(());
        };

        let suite = pf::suites::GPUDevice::new()?;
        let info = suite.device_info(in_data.effect_ref(), extra.device_index())?;
        if info.contextPV.is_null() {
            log::warn!("GpuDeviceSetup: AE CUDA contextPV is null; falling back to SmartRender.");
            return Ok(());
        }

        let interop = CudaInteropDevice {
            cuda: Arc::new(cuda),
            context: info.contextPV,
            stream: info.command_queuePV,
            scratch: Mutex::new(InteropScratch {
                inputs: std::collections::HashMap::new(),
                output_shared: None,
                output_tex: None,
            }),
        };

        extra.set_gpu_data(interop);
        out_data.set_out_flag2(OutFlags2::SupportsGpuRenderF32, true);
        log::info!("GpuDeviceSetup: CUDA-Vulkan GPU Direct 32-bpc enabled.");
        Ok(())
    }

    pub fn handle_gpu_device_setdown(extra: &mut GpuDeviceSetdownExtra) -> Result<(), Error> {
        if extra.what_gpu() == GpuFramework::Cuda {
            extra.destroy_gpu_data::<CudaInteropDevice>();
        }
        Ok(())
    }

    struct CheckedOutGpuLayer {
        cb: SmartRenderCallbacks,
        checkout_id: u32,
        layer: ae::Layer,
    }

    impl Drop for CheckedOutGpuLayer {
        fn drop(&mut self) {
            let _ = self.cb.checkin_layer_pixels(self.checkout_id);
        }
    }

    pub fn render_gpu(
        state: &mut PluginState,
        instance: &mut Local,
        extra: &SmartRenderExtra,
    ) -> Result<(), Error> {
        let Some(global) = state.global.as_init() else {
            return Err(Error::Generic);
        };
        let global = Arc::clone(global);

        let Some(interop) = extra.gpu_data::<CudaInteropDevice>() else {
            return Err(Error::Generic);
        };

        let compiled = {
            if instance
                .local_init
                .as_ref()
                .is_none_or(|l| l.fmt != wgpu::TextureFormat::Rgba32Float)
            {
                instance.init_or_update(&global, crate::BitDepth::F32);
            }
            let Some(local_init) = instance.local_init.as_ref() else {
                return Err(Error::Generic);
            };
            Arc::clone(&local_init.compiled)
        };

        let frame_params = collect_frame_params(&compiled, state)?;
        let audio_frame = evaluate_audio(&global.audio_analyzer, &state.in_data, &frame_params);

        let cb = extra.callbacks();
        let checked_out: Vec<(String, CheckedOutGpuLayer)> = frame_params
            .image_layers
            .iter()
            .filter_map(|(name, index)| {
                let id = index.idx() as u32;
                let layer = cb.checkout_layer_pixels(id).ok()??;
                Some((
                    name.clone(),
                    CheckedOutGpuLayer {
                        cb,
                        checkout_id: id,
                        layer,
                    },
                ))
            })
            .collect();

        let _primary_input_guard = if checked_out.is_empty() {
            let in_id = crate::INPUT_LAYER_CHECKOUT_ID.idx() as u32;
            cb.checkout_layer_pixels(in_id)
                .ok()
                .flatten()
                .map(|layer| CheckedOutGpuLayer {
                    cb,
                    checkout_id: in_id,
                    layer,
                })
        } else {
            None
        };

        let Some(mut out_layer) = cb.checkout_output()? else {
            return Ok(());
        };
        let width = out_layer.width() as u32;
        let height = out_layer.height() as u32;
        if width == 0 || height == 0 {
            return Ok(());
        }

        crate::types::log_render_path_once(
            compiled.id,
            32,
            true,
            width,
            height,
            audio_frame.is_some(),
        );
        log::debug!(
            "GPU SmartRenderGpu: t={:.3}s {}x{} 32bpc shader_id={}",
            frame_params.time_secs,
            width,
            height,
            compiled.id,
        );

        let gpu_suite = pf::suites::GPUDevice::new()?;
        let out_ptr = gpu_suite.gpu_world_data(state.in_data.effect_ref(), &mut out_layer)? as CuDevicePtr;
        let out_pitch = out_layer.buffer_stride();

        let res = execute_cuda_vulkan_frame(
            &global,
            &global.gpu_bgra_pipelines,
            interop,
            &compiled,
            state,
            &frame_params,
            audio_frame.as_deref(),
            &gpu_suite,
            checked_out,
            out_ptr,
            out_pitch,
            width,
            height,
        );

        if let Err(err) = res {
            log::error!("SmartRenderGpu failed: {err}");
            state.out_data.set_error_msg(&format!("GPU Direct error: {err}"));
            return Err(Error::Generic);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_cuda_vulkan_frame(
        global: &crate::InnerGlobal,
        bgra_pipes: &GpuBgraPipelines,
        interop: &CudaInteropDevice,
        compiled: &Arc<tweak_shader_core::CompiledShader>,
        state: &PluginState,
        frame_params: &crate::render::FrameParams,
        audio_frame: Option<&crate::audio::AudioFrame>,
        gpu_suite: &pf::suites::GPUDevice,
        mut checked_out: Vec<(String, CheckedOutGpuLayer)>,
        out_cuda_ptr: CuDevicePtr,
        out_pitch: usize,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let _ctx_guard = CudaContextGuard::push(&interop.cuda, interop.context)?;

        let out_bytes = (width as u64) * (height as u64) * 16;
        let mut scratch = interop.scratch.lock();

        let need_out_shared = scratch
            .output_shared
            .as_ref()
            .is_none_or(|b| b.size < out_bytes);
        if need_out_shared {
            scratch.output_shared = Some(SharedCudaVulkanBuffer::new(
                &global.device,
                Arc::clone(&interop.cuda),
                out_bytes,
            )?);
        }

        let need_out_tex = scratch
            .output_tex
            .as_ref()
            .is_none_or(|(_, _, w, h)| *w != width || *h != height);
        if need_out_tex {
            let tex = global.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("GPU Direct Out Rgba32f"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&Default::default());
            scratch.output_tex = Some((tex, view, width, height));
        }

        let pool = global
            .worker_pools
            .get_or_create(compiled, &global.device, &global.queue, None);

        pool.with_worker(&global.device, &global.queue, |worker| {
            sync_worker_uniforms(&mut worker.instance, state, frame_params, audio_frame)
                .map_err(|e| format!("Failed syncing parameters: {e:?}"))?;

            if let Some(audio) = audio_frame {
                upload_audio_textures(
                    &mut worker.instance,
                    audio,
                    frame_params.auto_bind_audio,
                    &global.device,
                    &global.queue,
                );
            }

            let mut encoder =
                global
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("GPU Direct Encoder"),
                    });

            // Copy each checked-out GPU input world into its own dedicated CUDA-Vulkan slot
            for (name, checked) in checked_out.iter_mut() {
                let lw = checked.layer.width() as u32;
                let lh = checked.layer.height() as u32;
                if lw == 0 || lh == 0 {
                    continue;
                }
                let in_pitch = checked.layer.buffer_stride();
                let in_bytes = (lw as u64) * (lh as u64) * 16;

                let in_ptr = gpu_suite
                    .gpu_world_data(state.in_data.effect_ref(), &mut checked.layer)
                    .map_err(|e| format!("gpu_world_data input failed: {e:?}"))?
                    as CuDevicePtr;

                let need_realloc = scratch.inputs.get(name).is_none_or(|slot| {
                    slot.shared.size < in_bytes || slot.width != lw || slot.height != lh
                });
                if need_realloc {
                    let shared = SharedCudaVulkanBuffer::new(
                        &global.device,
                        Arc::clone(&interop.cuda),
                        in_bytes,
                    )?;
                    let tex = global.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("GPU Direct In Rgba32f"),
                        size: wgpu::Extent3d {
                            width: lw,
                            height: lh,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba32Float,
                        usage: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    let view = tex.create_view(&Default::default());
                    scratch.inputs.insert(
                        name.clone(),
                        GpuInputSlot {
                            shared,
                            tex,
                            view,
                            width: lw,
                            height: lh,
                        },
                    );
                }

                let slot = scratch.inputs.get(name).unwrap();
                let copy = CudaMemcpy2D {
                    src_x_in_bytes: 0,
                    src_y: 0,
                    src_memory_type: CU_MEMORYTYPE_DEVICE,
                    _pad_src: 0,
                    src_host: std::ptr::null(),
                    src_device: in_ptr,
                    src_array: std::ptr::null_mut(),
                    src_pitch: in_pitch,
                    dst_x_in_bytes: 0,
                    dst_y: 0,
                    dst_memory_type: CU_MEMORYTYPE_DEVICE,
                    _pad_dst: 0,
                    dst_host: std::ptr::null_mut(),
                    dst_device: slot.shared.cuda_ptr,
                    dst_array: std::ptr::null_mut(),
                    dst_pitch: (lw as usize) * 16,
                    width_in_bytes: (lw as usize) * 16,
                    height: lh as usize,
                };
                let copy_res = unsafe { (interop.cuda.cu_memcpy_2d_async)(&copy, interop.stream) };
                if copy_res != CUDA_SUCCESS {
                    return Err(format!("cuMemcpy2DAsync input failed: {copy_res}"));
                }
                let sync_res = unsafe { (interop.cuda.cu_stream_synchronize)(interop.stream) };
                if sync_res != CUDA_SUCCESS {
                    return Err(format!("cuStreamSynchronize input failed: {sync_res}"));
                }

                let params_buf =
                    global
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("bgra unpack params"),
                            contents: bytemuck::bytes_of(&BgraParams {
                                width: lw,
                                height: lh,
                                stride_pixels: lw,
                                _pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let bg = global.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &bgra_pipes.unpack_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: slot
                                .shared
                                .wgpu_buffer
                                .as_ref()
                                .unwrap()
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&slot.view),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gpu_bgra32f_unpack"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&bgra_pipes.unpack_pipeline);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(lw.div_ceil(16), lh.div_ceil(16), 1);
                }
                worker.instance.load_shared_texture(&slot.tex, name);
            }

            let (_, out_view, _, _) = scratch.output_tex.as_ref().unwrap();
            worker.instance.update_resolution([width as f32, height as f32]);
            worker.instance.encode_render(
                &global.queue,
                &global.device,
                &mut encoder,
                out_view.clone(),
                width,
                height,
            );

            let out_shared = scratch.output_shared.as_ref().unwrap();
            let pack_params =
                global
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("bgra pack params"),
                        contents: bytemuck::bytes_of(&BgraParams {
                            width,
                            height,
                            stride_pixels: width,
                            _pad: 0,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            let pack_bg = global.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgra_pipes.pack_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pack_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(out_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_shared
                            .wgpu_buffer
                            .as_ref()
                            .unwrap()
                            .as_entire_binding(),
                    },
                ],
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu_bgra32f_pack"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&bgra_pipes.pack_pipeline);
                cpass.set_bind_group(0, &pack_bg, &[]);
                cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
            }

            global.queue.submit([encoder.finish()]);
            let _ = global.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });

            let copy_out = CudaMemcpy2D {
                src_x_in_bytes: 0,
                src_y: 0,
                src_memory_type: CU_MEMORYTYPE_DEVICE,
                _pad_src: 0,
                src_host: std::ptr::null(),
                src_device: out_shared.cuda_ptr,
                src_array: std::ptr::null_mut(),
                src_pitch: (width as usize) * 16,
                dst_x_in_bytes: 0,
                dst_y: 0,
                dst_memory_type: CU_MEMORYTYPE_DEVICE,
                _pad_dst: 0,
                dst_host: std::ptr::null_mut(),
                dst_device: out_cuda_ptr,
                dst_array: std::ptr::null_mut(),
                dst_pitch: out_pitch,
                width_in_bytes: (width as usize) * 16,
                height: height as usize,
            };
            let copy_res = unsafe { (interop.cuda.cu_memcpy_2d_async)(&copy_out, interop.stream) };
            if copy_res != CUDA_SUCCESS {
                return Err(format!("cuMemcpy2DAsync output failed: {copy_res}"));
            }
            let sync_res = unsafe { (interop.cuda.cu_stream_synchronize)(interop.stream) };
            if sync_res != CUDA_SUCCESS {
                return Err(format!("cuStreamSynchronize output failed: {sync_res}"));
            }
            Ok(())
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cuda_driver_loads_and_vulkan_external_memory_is_checkable() {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::VULKAN;
            let instance = wgpu::Instance::new(desc);
            let Some(adapter) = pollster::block_on(instance.request_adapter(
                &wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                },
            ))
            .ok() else {
                return;
            };
            let Ok((device, _queue)) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: Default::default(),
                    experimental_features: Default::default(),
                    trace: Default::default(),
                    default_queue: Default::default(),
                },
            )) else {
                return;
            };

            let _pipes = GpuBgraPipelines::new(&device);
            let ext_mem = supports_vulkan_external_memory(&device);
            if let Ok(cuda) = CudaApi::load() {
                if ext_mem {
                    // Verify CUDA init/export/import when primary context exists; if no CUDA ctx
                    // has been created in this headless unit test, SharedCudaVulkanBuffer::new
                    // simply reports an error without crashing.
                    let _ = SharedCudaVulkanBuffer::new(&device, Arc::new(cuda), 4096);
                }
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod non_win_stub {
    use crate::{Local, PluginState, TweakShaderGlobal};
    use after_effects as ae;
    use after_effects::{Error, GpuDeviceSetdownExtra, GpuDeviceSetupExtra, SmartRenderExtra};
    use tweak_shader_core::wgpu;

    pub fn supports_vulkan_external_memory(_device: &wgpu::Device) -> bool {
        false
    }

    pub fn handle_gpu_device_setup(
        _global: &TweakShaderGlobal,
        _in_data: ae::InData,
        _out_data: ae::OutData,
        _extra: &mut GpuDeviceSetupExtra,
    ) -> Result<(), Error> {
        Ok(())
    }

    pub fn handle_gpu_device_setdown(_extra: &mut GpuDeviceSetdownExtra) -> Result<(), Error> {
        Ok(())
    }

    pub fn render_gpu(
        _state: &mut PluginState,
        _instance: &mut Local,
        _extra: &SmartRenderExtra,
    ) -> Result<(), Error> {
        Err(Error::Generic)
    }
}

#[cfg(target_os = "windows")]
pub use win_cuda::{
    handle_gpu_device_setdown, handle_gpu_device_setup, render_gpu,
    supports_vulkan_external_memory,
};

#[cfg(not(target_os = "windows"))]
pub use non_win_stub::{
    handle_gpu_device_setdown, handle_gpu_device_setup, render_gpu,
    supports_vulkan_external_memory,
};
