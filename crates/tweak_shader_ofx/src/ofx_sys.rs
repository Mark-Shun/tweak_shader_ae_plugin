#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_uint, c_void};

pub type OfxStatus = c_int;
pub type OfxTime = c_double;
pub type OfxPropertySetHandle = *mut c_void;
pub type OfxImageEffectHandle = *mut c_void;
pub type OfxImageClipHandle = *mut c_void;
pub type OfxImageMemoryHandle = *mut c_void;
pub type OfxParamSetHandle = *mut c_void;
pub type OfxParamHandle = *mut c_void;

pub const kOfxStatOK: OfxStatus = 0;
pub const kOfxStatFailed: OfxStatus = 1;
pub const kOfxStatErrFatal: OfxStatus = 2;
pub const kOfxStatErrUnsupported: OfxStatus = 6;
pub const kOfxStatErrMissingHostFeature: OfxStatus = 10;
pub const kOfxStatReplyDefault: OfxStatus = 14;

pub const kOfxActionLoad: &str = "OfxActionLoad";
pub const kOfxActionUnload: &str = "OfxActionUnload";
pub const kOfxActionDescribe: &str = "OfxActionDescribe";
pub const kOfxActionCreateInstance: &str = "OfxActionCreateInstance";
pub const kOfxActionDestroyInstance: &str = "OfxActionDestroyInstance";
pub const kOfxActionInstanceChanged: &str = "OfxActionInstanceChanged";
pub const kOfxImageEffectActionDescribeInContext: &str = "OfxImageEffectActionDescribeInContext";
pub const kOfxImageEffectActionGetClipPreferences: &str = "OfxImageEffectActionGetClipPreferences";
pub const kOfxImageEffectActionGetRegionOfDefinition: &str =
    "OfxImageEffectActionGetRegionOfDefinition";
pub const kOfxImageEffectActionIsIdentity: &str = "OfxImageEffectActionIsIdentity";
pub const kOfxImageEffectActionRender: &str = "OfxImageEffectActionRender";

pub const kOfxImageEffectPluginApi: *const c_char = c"OfxImageEffectPluginAPI".as_ptr();
pub const kOfxPluginIdentifier: *const c_char = c"com.sfedit.TweakShaderSFEdit".as_ptr();

pub const kOfxPropertySuite: &CStr = c"OfxPropertySuite";
pub const kOfxImageEffectSuite: &CStr = c"OfxImageEffectSuite";
pub const kOfxParameterSuite: &CStr = c"OfxParameterSuite";

pub const kOfxImageEffectContextFilter: &CStr = c"OfxImageEffectContextFilter";
pub const kOfxImageEffectContextGeneral: &CStr = c"OfxImageEffectContextGeneral";

pub const kOfxBitDepthFloat: &CStr = c"OfxBitDepthFloat";
pub const kOfxBitDepthShort: &CStr = c"OfxBitDepthShort";
pub const kOfxBitDepthByte: &CStr = c"OfxBitDepthByte";
pub const kOfxImageComponentRGBA: &CStr = c"OfxImageComponentRGBA";
pub const kOfxImageEffectRenderFullySafe: &CStr = c"OfxImageEffectRenderFullySafe";

pub const kOfxImageEffectOutputClipName: &CStr = c"Output";
pub const kOfxImageEffectSimpleSourceClipName: &CStr = c"Source";

// Common property names
pub const kOfxPropLabel: &CStr = c"OfxPropLabel";
pub const kOfxPropName: &CStr = c"OfxPropName";
pub const kOfxPropType: &CStr = c"OfxPropType";
pub const kOfxPropTime: &CStr = c"OfxPropTime";
pub const kOfxPropInstanceData: &CStr = c"OfxPropInstanceData";
pub const kOfxPropChangeReason: &CStr = c"OfxPropChangeReason";
pub const kOfxTypeParameter: &str = "OfxTypeParameter";

pub const kOfxImageEffectPluginPropGrouping: &CStr = c"OfxImageEffectPluginPropGrouping";
pub const kOfxImageEffectPropSupportedContexts: &CStr = c"OfxImageEffectPropSupportedContexts";
pub const kOfxImageEffectPropSupportedPixelDepths: &CStr =
    c"OfxImageEffectPropSupportedPixelDepths";
pub const kOfxImageEffectPropSupportsTiles: &CStr = c"OfxImageEffectPropSupportsTiles";
pub const kOfxImageEffectPropSupportsMultiResolution: &CStr =
    c"OfxImageEffectPropSupportsMultiResolution";
pub const kOfxImageEffectPropRenderThreadSafety: &CStr = c"OfxImageEffectPropRenderThreadSafety";
pub const kOfxImageEffectPropContext: &CStr = c"OfxImageEffectPropContext";
pub const kOfxImageEffectPropSupportedComponents: &CStr =
    c"OfxImageEffectPropSupportedComponents";
pub const kOfxImageClipPropOptional: &CStr = c"OfxImageClipPropOptional";
pub const kOfxImageClipPropConnected: &CStr = c"OfxImageClipPropConnected";
pub const kOfxImageEffectFrameVarying: &CStr = c"OfxImageEffectFrameVarying";
pub const kOfxImageEffectPropRenderWindow: &CStr = c"OfxImageEffectPropRenderWindow";

pub const kOfxImagePropData: &CStr = c"OfxImagePropData";
pub const kOfxImagePropBounds: &CStr = c"OfxImagePropBounds";
pub const kOfxImagePropRowBytes: &CStr = c"OfxImagePropRowBytes";
pub const kOfxImageEffectPropPixelDepth: &CStr = c"OfxImageEffectPropPixelDepth";
pub const kOfxImageEffectPropComponents: &CStr = c"OfxImageEffectPropComponents";

// Param types
pub const kOfxParamTypeDouble: &CStr = c"OfxParamTypeDouble";
pub const kOfxParamTypeInteger: &CStr = c"OfxParamTypeInteger";
pub const kOfxParamTypeBoolean: &CStr = c"OfxParamTypeBoolean";
pub const kOfxParamTypeChoice: &CStr = c"OfxParamTypeChoice";
pub const kOfxParamTypeRGBA: &CStr = c"OfxParamTypeRGBA";
pub const kOfxParamTypeDouble2D: &CStr = c"OfxParamTypeDouble2D";
pub const kOfxParamTypeString: &CStr = c"OfxParamTypeString";
pub const kOfxParamTypePushButton: &CStr = c"OfxParamTypePushButton";
pub const kOfxParamTypeGroup: &CStr = c"OfxParamTypeGroup";

// Param properties
pub const kOfxParamPropSecret: &CStr = c"OfxParamPropSecret";
pub const kOfxParamPropDefault: &CStr = c"OfxParamPropDefault";
pub const kOfxParamPropMin: &CStr = c"OfxParamPropMin";
pub const kOfxParamPropMax: &CStr = c"OfxParamPropMax";
pub const kOfxParamPropDisplayMin: &CStr = c"OfxParamPropDisplayMin";
pub const kOfxParamPropDisplayMax: &CStr = c"OfxParamPropDisplayMax";
pub const kOfxParamPropChoiceOption: &CStr = c"OfxParamPropChoiceOption";
pub const kOfxParamPropAnimates: &CStr = c"OfxParamPropAnimates";
pub const kOfxParamPropEvaluateOnChange: &CStr = c"OfxParamPropEvaluateOnChange";
pub const kOfxParamPropParent: &CStr = c"OfxParamPropParent";
pub const kOfxParamPropGroupOpen: &CStr = c"OfxParamPropGroupOpen";
pub const kOfxParamPropStringMode: &CStr = c"OfxParamPropStringMode";
pub const kOfxParamStringIsFilePath: &CStr = c"OfxParamStringIsFilePath";
pub const kOfxParamPropStringFilePathExists: &CStr = c"OfxParamPropStringFilePathExists";
pub const kOfxParamPropDimensionLabel: &CStr = c"OfxParamPropDimensionLabel";

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OfxRectI {
    pub x1: c_int,
    pub y1: c_int,
    pub x2: c_int,
    pub y2: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OfxRectD {
    pub x1: c_double,
    pub y1: c_double,
    pub x2: c_double,
    pub y2: c_double,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OfxRangeD {
    pub min: c_double,
    pub max: c_double,
}

#[repr(C)]
pub struct OfxHost {
    pub host: OfxPropertySetHandle,
    pub fetch_suite: Option<
        unsafe extern "C" fn(
            host: OfxPropertySetHandle,
            suite_name: *const c_char,
            suite_version: c_int,
        ) -> *const c_void,
    >,
}

pub type OfxPluginEntryPoint = unsafe extern "C" fn(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus;

#[repr(C)]
pub struct OfxPlugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: Option<unsafe extern "C" fn(host: *mut OfxHost)>,
    pub main_entry: Option<OfxPluginEntryPoint>,
}

#[repr(C)]
pub struct OfxPropertySuiteV1 {
    pub prop_set_pointer: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *mut c_void,
    ) -> OfxStatus,
    pub prop_set_string: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *const c_char,
    ) -> OfxStatus,
    pub prop_set_double: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: c_double,
    ) -> OfxStatus,
    pub prop_set_int: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: c_int,
    ) -> OfxStatus,
    pub prop_set_pointer_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *const *mut c_void,
    ) -> OfxStatus,
    pub prop_set_string_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *const *const c_char,
    ) -> OfxStatus,
    pub prop_set_double_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *const c_double,
    ) -> OfxStatus,
    pub prop_set_int_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *const c_int,
    ) -> OfxStatus,
    pub prop_get_pointer: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *mut *mut c_void,
    ) -> OfxStatus,
    pub prop_get_string: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *mut *mut c_char,
    ) -> OfxStatus,
    pub prop_get_double: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *mut c_double,
    ) -> OfxStatus,
    pub prop_get_int: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        index: c_int,
        value: *mut c_int,
    ) -> OfxStatus,
    pub prop_get_pointer_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *mut *mut c_void,
    ) -> OfxStatus,
    pub prop_get_string_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *mut *mut c_char,
    ) -> OfxStatus,
    pub prop_get_double_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *mut c_double,
    ) -> OfxStatus,
    pub prop_get_int_n: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: c_int,
        value: *mut c_int,
    ) -> OfxStatus,
    pub prop_reset: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
    ) -> OfxStatus,
    pub prop_get_dimension: unsafe extern "C" fn(
        properties: OfxPropertySetHandle,
        property: *const c_char,
        count: *mut c_int,
    ) -> OfxStatus,
}

#[repr(C)]
pub struct OfxParameterSuiteV1 {
    pub param_define: unsafe extern "C" fn(
        param_set: OfxParamSetHandle,
        param_type: *const c_char,
        name: *const c_char,
        property_set: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub param_get_handle: unsafe extern "C" fn(
        param_set: OfxParamSetHandle,
        name: *const c_char,
        param: *mut OfxParamHandle,
        property_set: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub param_set_get_property_set: unsafe extern "C" fn(
        param_set: OfxParamSetHandle,
        prop_handle: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub param_get_property_set: unsafe extern "C" fn(
        param: OfxParamHandle,
        prop_handle: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub param_get_value: unsafe extern "C" fn(param_handle: OfxParamHandle, ...) -> OfxStatus,
    pub param_get_value_at_time:
        unsafe extern "C" fn(param_handle: OfxParamHandle, time: OfxTime, ...) -> OfxStatus,
    pub param_get_derivative:
        unsafe extern "C" fn(param_handle: OfxParamHandle, time: OfxTime, ...) -> OfxStatus,
    pub param_get_integral: unsafe extern "C" fn(
        param_handle: OfxParamHandle,
        time1: OfxTime,
        time2: OfxTime,
        ...
    ) -> OfxStatus,
    pub param_set_value: unsafe extern "C" fn(param_handle: OfxParamHandle, ...) -> OfxStatus,
    pub param_set_value_at_time:
        unsafe extern "C" fn(param_handle: OfxParamHandle, time: OfxTime, ...) -> OfxStatus,
    pub param_get_num_keys: unsafe extern "C" fn(
        param_handle: OfxParamHandle,
        number_of_keys: *mut c_uint,
    ) -> OfxStatus,
    pub param_get_key_time: unsafe extern "C" fn(
        param_handle: OfxParamHandle,
        nth_key: c_uint,
        time: *mut OfxTime,
    ) -> OfxStatus,
    pub param_get_key_index: unsafe extern "C" fn(
        param_handle: OfxParamHandle,
        time: OfxTime,
        direction: c_int,
        index: *mut c_int,
    ) -> OfxStatus,
    pub param_delete_key:
        unsafe extern "C" fn(param_handle: OfxParamHandle, time: OfxTime) -> OfxStatus,
    pub param_delete_all_keys: unsafe extern "C" fn(param_handle: OfxParamHandle) -> OfxStatus,
    pub param_copy: unsafe extern "C" fn(
        param_to: OfxParamHandle,
        param_from: OfxParamHandle,
        dst_offset: OfxTime,
        frame_range: *const OfxRangeD,
    ) -> OfxStatus,
    pub param_edit_begin:
        unsafe extern "C" fn(param_set: OfxParamSetHandle, name: *const c_char) -> OfxStatus,
    pub param_edit_end: unsafe extern "C" fn(param_set: OfxParamSetHandle) -> OfxStatus,
}

#[repr(C)]
pub struct OfxImageEffectSuiteV1 {
    pub get_property_set: unsafe extern "C" fn(
        image_effect: OfxImageEffectHandle,
        prop_handle: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub get_param_set: unsafe extern "C" fn(
        image_effect: OfxImageEffectHandle,
        param_set: *mut OfxParamSetHandle,
    ) -> OfxStatus,
    pub clip_define: unsafe extern "C" fn(
        image_effect: OfxImageEffectHandle,
        name: *const c_char,
        property_set: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub clip_get_handle: unsafe extern "C" fn(
        image_effect: OfxImageEffectHandle,
        name: *const c_char,
        clip: *mut OfxImageClipHandle,
        property_set: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub clip_get_property_set: unsafe extern "C" fn(
        clip: OfxImageClipHandle,
        prop_handle: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub clip_get_image: unsafe extern "C" fn(
        clip: OfxImageClipHandle,
        time: OfxTime,
        region: *const OfxRectD,
        image_handle: *mut OfxPropertySetHandle,
    ) -> OfxStatus,
    pub clip_release_image:
        unsafe extern "C" fn(image_handle: OfxPropertySetHandle) -> OfxStatus,
    pub clip_get_region_of_definition: unsafe extern "C" fn(
        clip: OfxImageClipHandle,
        time: OfxTime,
        bounds: *mut OfxRectD,
    ) -> OfxStatus,
    pub abort: unsafe extern "C" fn(image_effect: OfxImageEffectHandle) -> c_int,
    pub image_memory_alloc: unsafe extern "C" fn(
        instance_handle: OfxImageEffectHandle,
        n_bytes: usize,
        memory_handle: *mut OfxImageMemoryHandle,
    ) -> OfxStatus,
    pub image_memory_free: unsafe extern "C" fn(memory_handle: OfxImageMemoryHandle) -> OfxStatus,
    pub image_memory_lock: unsafe extern "C" fn(
        memory_handle: OfxImageMemoryHandle,
        returned_ptr: *mut *mut c_void,
    ) -> OfxStatus,
    pub image_memory_unlock: unsafe extern "C" fn(memory_handle: OfxImageMemoryHandle) -> OfxStatus,
}

#[derive(Clone, Copy)]
pub struct OfxSuites {
    pub prop: &'static OfxPropertySuiteV1,
    pub effect: &'static OfxImageEffectSuiteV1,
    pub param: &'static OfxParameterSuiteV1,
}

impl OfxSuites {
    /// Fetches OpenFX v1 suites from the host handle.
    pub unsafe fn fetch(host: *const OfxHost) -> Option<Self> {
        let host_ref = unsafe { host.as_ref()? };
        let fetch = host_ref.fetch_suite?;
        let prop_ptr = unsafe { fetch(host_ref.host, kOfxPropertySuite.as_ptr(), 1) }
            as *const OfxPropertySuiteV1;
        let effect_ptr = unsafe { fetch(host_ref.host, kOfxImageEffectSuite.as_ptr(), 1) }
            as *const OfxImageEffectSuiteV1;
        let param_ptr = unsafe { fetch(host_ref.host, kOfxParameterSuite.as_ptr(), 1) }
            as *const OfxParameterSuiteV1;
        Some(Self {
            prop: unsafe { prop_ptr.as_ref()? },
            effect: unsafe { effect_ptr.as_ref()? },
            param: unsafe { param_ptr.as_ref()? },
        })
    }

    pub fn prop_set_int(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
        value: i32,
    ) {
        if !props.is_null() {
            unsafe {
                let _ = (self.prop.prop_set_int)(props, name.as_ptr(), index, value);
            }
        }
    }

    pub fn prop_set_double(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
        value: f64,
    ) {
        if !props.is_null() {
            unsafe {
                let _ = (self.prop.prop_set_double)(props, name.as_ptr(), index, value);
            }
        }
    }

    pub fn prop_set_double_n(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        values: &[f64],
    ) {
        if !props.is_null() && !values.is_empty() {
            unsafe {
                let _ = (self.prop.prop_set_double_n)(
                    props,
                    name.as_ptr(),
                    values.len() as c_int,
                    values.as_ptr(),
                );
            }
        }
    }

    pub fn prop_set_cstr(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
        value: &CStr,
    ) {
        if !props.is_null() {
            unsafe {
                let _ = (self.prop.prop_set_string)(props, name.as_ptr(), index, value.as_ptr());
            }
        }
    }

    pub fn prop_set_str(&self, props: OfxPropertySetHandle, name: &CStr, index: i32, value: &str) {
        if let Ok(cstr) = CString::new(value) {
            self.prop_set_cstr(props, name, index, &cstr);
        }
    }

    pub fn prop_set_pointer(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
        value: *mut c_void,
    ) {
        if !props.is_null() {
            unsafe {
                let _ = (self.prop.prop_set_pointer)(props, name.as_ptr(), index, value);
            }
        }
    }

    pub fn prop_reset(&self, props: OfxPropertySetHandle, name: &CStr) {
        if !props.is_null() {
            unsafe {
                let _ = (self.prop.prop_reset)(props, name.as_ptr());
            }
        }
    }

    pub fn prop_get_int(&self, props: OfxPropertySetHandle, name: &CStr, index: i32) -> Option<i32> {
        if props.is_null() {
            return None;
        }
        let mut out: c_int = 0;
        let st = unsafe { (self.prop.prop_get_int)(props, name.as_ptr(), index, &mut out) };
        (st == kOfxStatOK).then_some(out)
    }

    pub fn prop_get_int4(&self, props: OfxPropertySetHandle, name: &CStr) -> Option<[i32; 4]> {
        if props.is_null() {
            return None;
        }
        let mut out = [0 as c_int; 4];
        let st = unsafe { (self.prop.prop_get_int_n)(props, name.as_ptr(), 4, out.as_mut_ptr()) };
        (st == kOfxStatOK).then_some(out)
    }

    pub fn prop_get_double(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
    ) -> Option<f64> {
        if props.is_null() {
            return None;
        }
        let mut out: c_double = 0.0;
        let st = unsafe { (self.prop.prop_get_double)(props, name.as_ptr(), index, &mut out) };
        (st == kOfxStatOK).then_some(out)
    }

    pub fn prop_get_pointer(
        &self,
        props: OfxPropertySetHandle,
        name: &CStr,
        index: i32,
    ) -> Option<*mut c_void> {
        if props.is_null() {
            return None;
        }
        let mut out: *mut c_void = std::ptr::null_mut();
        let st = unsafe { (self.prop.prop_get_pointer)(props, name.as_ptr(), index, &mut out) };
        (st == kOfxStatOK).then_some(out)
    }

    pub fn prop_get_str(&self, props: OfxPropertySetHandle, name: &CStr, index: i32) -> Option<String> {
        if props.is_null() {
            return None;
        }
        let mut out: *mut c_char = std::ptr::null_mut();
        let st = unsafe { (self.prop.prop_get_string)(props, name.as_ptr(), index, &mut out) };
        if st != kOfxStatOK || out.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned())
    }

    pub fn get_param_handle(
        &self,
        param_set: OfxParamSetHandle,
        name: &CStr,
    ) -> Option<(OfxParamHandle, OfxPropertySetHandle)> {
        if param_set.is_null() {
            return None;
        }
        let mut param: OfxParamHandle = std::ptr::null_mut();
        let mut props: OfxPropertySetHandle = std::ptr::null_mut();
        let st = unsafe {
            (self.param.param_get_handle)(param_set, name.as_ptr(), &mut param, &mut props)
        };
        if st == kOfxStatOK && !param.is_null() {
            Some((param, props))
        } else {
            None
        }
    }

    pub fn param_get_double(&self, param: OfxParamHandle, time: f64) -> Option<f64> {
        let mut v: c_double = 0.0;
        let st = unsafe { (self.param.param_get_value_at_time)(param, time, &mut v as *mut c_double) };
        (st == kOfxStatOK).then_some(v)
    }

    pub fn param_get_double2(&self, param: OfxParamHandle, time: f64) -> Option<[f64; 2]> {
        let mut x: c_double = 0.0;
        let mut y: c_double = 0.0;
        let st = unsafe {
            (self.param.param_get_value_at_time)(
                param,
                time,
                &mut x as *mut c_double,
                &mut y as *mut c_double,
            )
        };
        (st == kOfxStatOK).then_some([x, y])
    }

    pub fn param_get_rgba(&self, param: OfxParamHandle, time: f64) -> Option<[f64; 4]> {
        let mut r: c_double = 0.0;
        let mut g: c_double = 0.0;
        let mut b: c_double = 0.0;
        let mut a: c_double = 1.0;
        let st = unsafe {
            (self.param.param_get_value_at_time)(
                param,
                time,
                &mut r as *mut c_double,
                &mut g as *mut c_double,
                &mut b as *mut c_double,
                &mut a as *mut c_double,
            )
        };
        (st == kOfxStatOK).then_some([r, g, b, a])
    }

    pub fn param_get_int(&self, param: OfxParamHandle, time: f64) -> Option<i32> {
        let mut v: c_int = 0;
        let st = unsafe { (self.param.param_get_value_at_time)(param, time, &mut v as *mut c_int) };
        (st == kOfxStatOK).then_some(v)
    }

    pub fn param_get_bool(&self, param: OfxParamHandle, time: f64) -> Option<bool> {
        self.param_get_int(param, time).map(|v| v != 0)
    }

    pub fn param_get_string(&self, param: OfxParamHandle, time: f64) -> Option<String> {
        let mut ptr: *mut c_char = std::ptr::null_mut();
        let st =
            unsafe { (self.param.param_get_value_at_time)(param, time, &mut ptr as *mut *mut c_char) };
        if st != kOfxStatOK || ptr.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
    }

    pub fn param_set_double(&self, param: OfxParamHandle, v: f64) {
        if !param.is_null() {
            unsafe {
                let _ = (self.param.param_set_value)(param, v as c_double);
            }
        }
    }

    pub fn param_set_double2(&self, param: OfxParamHandle, x: f64, y: f64) {
        if !param.is_null() {
            unsafe {
                let _ = (self.param.param_set_value)(param, x as c_double, y as c_double);
            }
        }
    }

    pub fn param_set_rgba(&self, param: OfxParamHandle, rgba: [f64; 4]) {
        if !param.is_null() {
            unsafe {
                let _ = (self.param.param_set_value)(
                    param,
                    rgba[0] as c_double,
                    rgba[1] as c_double,
                    rgba[2] as c_double,
                    rgba[3] as c_double,
                );
            }
        }
    }

    pub fn param_set_int(&self, param: OfxParamHandle, v: i32) {
        if !param.is_null() {
            unsafe {
                let _ = (self.param.param_set_value)(param, v as c_int);
            }
        }
    }

    pub fn param_set_str(&self, param: OfxParamHandle, v: &str) {
        if !param.is_null() {
            if let Ok(cstr) = CString::new(v) {
                unsafe {
                    let _ = (self.param.param_set_value)(param, cstr.as_ptr());
                }
            }
        }
    }
}
