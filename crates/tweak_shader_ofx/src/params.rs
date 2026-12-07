use std::ffi::{CStr, CString};
use std::sync::Mutex as StdMutex;
use std::sync::{Arc, OnceLock};

use tweak_shader_core::parsing::Document;
use tweak_shader_core::{CompiledShader, InputType};

use crate::ofx_sys::*;

pub const MAX_INPUTS: usize = 48;
pub const AUX_CLIP_NAMES: [&CStr; 4] = [c"Input 2", c"Input 3", c"Input 4", c"Input 5"];
pub const AUX_CLIP_DEFAULT_LABELS: [&str; 4] = ["Input 2", "Input 3", "Input 4", "Input 5"];

// Static parameter names
pub const P_SHADER_FILE: &CStr = c"shader_file";
pub const P_RELOAD_SHADER: &CStr = c"reload_shader";
pub const P_UNLOAD_SHADER: &CStr = c"unload_shader";
pub const P_AUTO_RELOAD: &CStr = c"auto_reload";
pub const P_IS_IMAGE_FILTER: &CStr = c"is_image_filter";
pub const P_USE_TIMELINE_TIME: &CStr = c"use_timeline_time";
pub const P_MANUAL_TIME: &CStr = c"manual_time";

pub const P_AUDIO_GROUP: &CStr = c"audio_group";
pub const P_AUDIO_FILE: &CStr = c"audio_file";
pub const P_AUDIO_OFFSET: &CStr = c"audio_offset";
pub const P_AUDIO_GAIN: &CStr = c"audio_gain";
pub const P_AUDIO_SMOOTHING: &CStr = c"audio_smoothing";
pub const P_AUTO_BIND_AUDIO: &CStr = c"auto_bind_audio";

pub const P_LOG_LEVEL: &CStr = c"log_level";

static CSTR_POOL: OnceLock<StdMutex<Vec<&'static CStr>>> = OnceLock::new();

/// Returns a stable `'static` CStr for dynamically named OFX parameters (`dyn_float_0`, etc.).
fn dyn_name_cstr(name: String) -> &'static CStr {
    let pool = CSTR_POOL.get_or_init(|| StdMutex::new(Vec::new()));
    let mut guard = pool.lock().unwrap();
    for &existing in guard.iter() {
        if existing.to_str().ok() == Some(name.as_str()) {
            return existing;
        }
    }
    let cstr = CString::new(name).unwrap_or_default();
    let leaked: &'static CStr = Box::leak(cstr.into_boxed_c_str());
    guard.push(leaked);
    leaked
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DynSlotKind {
    Float,
    Int,
    Choice,
    Point,
    Bool,
    Color,
}

impl DynSlotKind {
    pub fn from_input(input: &InputType) -> Option<Self> {
        match input {
            InputType::Float(_) => Some(Self::Float),
            InputType::Int(_, None) => Some(Self::Int),
            InputType::Int(_, Some(_)) => Some(Self::Choice),
            InputType::Point(_) => Some(Self::Point),
            InputType::Bool(_) => Some(Self::Bool),
            InputType::Color(_) => Some(Self::Color),
            _ => None,
        }
    }

    pub fn param_name(self, slot: usize) -> &'static CStr {
        let prefix = match self {
            Self::Float => "dyn_float",
            Self::Int => "dyn_int",
            Self::Choice => "dyn_choice",
            Self::Point => "dyn_point",
            Self::Bool => "dyn_bool",
            Self::Color => "dyn_color",
        };
        dyn_name_cstr(format!("{prefix}_{slot}"))
    }
}

pub fn all_dyn_param_names() -> Vec<&'static CStr> {
    let kinds = [
        DynSlotKind::Float,
        DynSlotKind::Int,
        DynSlotKind::Choice,
        DynSlotKind::Point,
        DynSlotKind::Bool,
        DynSlotKind::Color,
    ];
    let mut out = Vec::with_capacity(MAX_INPUTS * kinds.len());
    for i in 0..MAX_INPUTS {
        for kind in kinds {
            out.push(kind.param_name(i));
        }
    }
    out
}

pub fn define_params(suites: &OfxSuites, param_set: OfxParamSetHandle) {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();

    // Shader File (file picker)
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeString.as_ptr(),
            P_SHADER_FILE.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Shader File (.glsl / .wgsl)");
            suites.prop_set_cstr(
                props,
                kOfxParamPropStringMode,
                0,
                kOfxParamStringIsFilePath,
            );
            suites.prop_set_int(props, kOfxParamPropStringFilePathExists, 0, 1);
            suites.prop_set_int(props, kOfxParamPropAnimates, 0, 0);
            suites.prop_set_int(props, kOfxParamPropEvaluateOnChange, 0, 1);
        }
    }

    // Reload / Unload buttons
    for (name, label) in [
        (P_RELOAD_SHADER, "Reload Shader"),
        (P_UNLOAD_SHADER, "Unload Shader"),
    ] {
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypePushButton.as_ptr(),
                name.as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, label);
            }
        }
    }

    // Auto-Reload / Image Filter / Use Timeline Time
    for (name, label, default_val) in [
        (P_AUTO_RELOAD, "Auto-Reload on Save", 1),
        (P_IS_IMAGE_FILTER, "Use As Image Filter", 1),
        (P_USE_TIMELINE_TIME, "Use Timeline Time", 1),
    ] {
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeBoolean.as_ptr(),
                name.as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, label);
                suites.prop_set_int(props, kOfxParamPropDefault, 0, default_val);
                suites.prop_set_int(props, kOfxParamPropAnimates, 0, 0);
            }
        }
    }

    // Manual Time slider (shown only when Use Timeline Time == false)
    props = std::ptr::null_mut();
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeDouble.as_ptr(),
            P_MANUAL_TIME.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Time");
            suites.prop_set_double(props, kOfxParamPropDefault, 0, 0.0);
            suites.prop_set_double(props, kOfxParamPropMin, 0, -100000.0);
            suites.prop_set_double(props, kOfxParamPropMax, 0, 100000.0);
            suites.prop_set_double(props, kOfxParamPropDisplayMin, 0, 0.0);
            suites.prop_set_double(props, kOfxParamPropDisplayMax, 0, 60.0);
            suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
        }
    }

    // Audio Reactivity Group
    props = std::ptr::null_mut();
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeGroup.as_ptr(),
            P_AUDIO_GROUP.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Audio Reactivity");
            suites.prop_set_int(props, kOfxParamPropGroupOpen, 0, 0);
        }
    }

    props = std::ptr::null_mut();
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeString.as_ptr(),
            P_AUDIO_FILE.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Audio File (.wav/.mp3/.flac)");
            suites.prop_set_cstr(props, kOfxParamPropParent, 0, P_AUDIO_GROUP);
            suites.prop_set_cstr(
                props,
                kOfxParamPropStringMode,
                0,
                kOfxParamStringIsFilePath,
            );
            suites.prop_set_int(props, kOfxParamPropStringFilePathExists, 0, 1);
            suites.prop_set_int(props, kOfxParamPropAnimates, 0, 0);
        }
    }

    for (name, label, def, min, max, dmin, dmax) in [
        (P_AUDIO_OFFSET, "Audio Offset (s)", 0.0, -3600.0, 3600.0, -10.0, 10.0),
        (P_AUDIO_GAIN, "Audio Gain", 1.0, 0.0, 16.0, 0.0, 4.0),
        (P_AUDIO_SMOOTHING, "Audio Smoothing", 0.5, 0.0, 0.95, 0.0, 0.95),
    ] {
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeDouble.as_ptr(),
                name.as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, label);
                suites.prop_set_cstr(props, kOfxParamPropParent, 0, P_AUDIO_GROUP);
                suites.prop_set_double(props, kOfxParamPropDefault, 0, def);
                suites.prop_set_double(props, kOfxParamPropMin, 0, min);
                suites.prop_set_double(props, kOfxParamPropMax, 0, max);
                suites.prop_set_double(props, kOfxParamPropDisplayMin, 0, dmin);
                suites.prop_set_double(props, kOfxParamPropDisplayMax, 0, dmax);
            }
        }
    }

    props = std::ptr::null_mut();
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeBoolean.as_ptr(),
            P_AUTO_BIND_AUDIO.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Auto-Bind iChannel Audio");
            suites.prop_set_cstr(props, kOfxParamPropParent, 0, P_AUDIO_GROUP);
            suites.prop_set_int(props, kOfxParamPropDefault, 0, 1);
            suites.prop_set_int(props, kOfxParamPropAnimates, 0, 0);
        }
    }

    // Log Level Choice
    props = std::ptr::null_mut();
    unsafe {
        if (suites.param.param_define)(
            param_set,
            kOfxParamTypeChoice.as_ptr(),
            P_LOG_LEVEL.as_ptr(),
            &mut props,
        ) == kOfxStatOK
        {
            suites.prop_set_str(props, kOfxPropLabel, 0, "Log Level");
            for (idx, opt) in ["Off", "Errors", "Info", "Trace"].iter().enumerate() {
                suites.prop_set_str(props, kOfxParamPropChoiceOption, idx as i32, opt);
            }
            suites.prop_set_int(props, kOfxParamPropDefault, 0, 2);
            suites.prop_set_int(props, kOfxParamPropAnimates, 0, 0);
        }
    }

    // Pre-register MAX_INPUTS dynamic slots per parameter variant (hidden by default)
    for i in 0..MAX_INPUTS {
        // Float
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeDouble.as_ptr(),
                DynSlotKind::Float.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Float {}", i + 1));
                suites.prop_set_double(props, kOfxParamPropDefault, 0, 0.0);
                suites.prop_set_double(props, kOfxParamPropMin, 0, -100000.0);
                suites.prop_set_double(props, kOfxParamPropMax, 0, 100000.0);
                suites.prop_set_double(props, kOfxParamPropDisplayMin, 0, 0.0);
                suites.prop_set_double(props, kOfxParamPropDisplayMax, 0, 1.0);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }

        // Int
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeInteger.as_ptr(),
                DynSlotKind::Int.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Int {}", i + 1));
                suites.prop_set_int(props, kOfxParamPropDefault, 0, 0);
                suites.prop_set_int(props, kOfxParamPropMin, 0, -100000);
                suites.prop_set_int(props, kOfxParamPropMax, 0, 100000);
                suites.prop_set_int(props, kOfxParamPropDisplayMin, 0, 0);
                suites.prop_set_int(props, kOfxParamPropDisplayMax, 0, 100);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }

        // Choice
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeChoice.as_ptr(),
                DynSlotKind::Choice.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Choice {}", i + 1));
                for c_idx in 0..16 {
                    suites.prop_set_str(
                        props,
                        kOfxParamPropChoiceOption,
                        c_idx,
                        &format!("{}", c_idx + 1),
                    );
                }
                suites.prop_set_int(props, kOfxParamPropDefault, 0, 0);
                suites.prop_set_int(props, kOfxParamPropEvaluateOnChange, 0, 1);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }

        // Point (Double2D)
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeDouble2D.as_ptr(),
                DynSlotKind::Point.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Point {}", i + 1));
                suites.prop_set_double_n(props, kOfxParamPropDefault, &[0.5, 0.5]);
                suites.prop_set_double_n(props, kOfxParamPropMin, &[-10000.0, -10000.0]);
                suites.prop_set_double_n(props, kOfxParamPropMax, &[10000.0, 10000.0]);
                suites.prop_set_double_n(props, kOfxParamPropDisplayMin, &[0.0, 0.0]);
                suites.prop_set_double_n(props, kOfxParamPropDisplayMax, &[1.0, 1.0]);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }

        // Bool
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeBoolean.as_ptr(),
                DynSlotKind::Bool.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Toggle {}", i + 1));
                suites.prop_set_int(props, kOfxParamPropDefault, 0, 0);
                suites.prop_set_int(props, kOfxParamPropEvaluateOnChange, 0, 1);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }

        // Color (RGBA)
        props = std::ptr::null_mut();
        unsafe {
            if (suites.param.param_define)(
                param_set,
                kOfxParamTypeRGBA.as_ptr(),
                DynSlotKind::Color.param_name(i).as_ptr(),
                &mut props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(props, kOfxPropLabel, 0, &format!("Color {}", i + 1));
                suites.prop_set_double_n(props, kOfxParamPropDefault, &[1.0, 1.0, 1.0, 1.0]);
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }
    }
}

pub fn read_driver_int_value(
    suites: &OfxSuites,
    param_set: OfxParamSetHandle,
    doc: &Document,
    target_name: &str,
    time: f64,
) -> Option<i32> {
    let (idx, (_, input)) = doc
        .inputs
        .iter()
        .enumerate()
        .find(|(_, (k, _))| k.as_str() == target_name)?;
    let kind = DynSlotKind::from_input(input)?;
    let (param, _) = suites.get_param_handle(param_set, kind.param_name(idx))?;

    match input {
        InputType::Int(_, Some(labels)) => {
            let choice_idx = suites.param_get_int(param, time)?.max(0) as usize;
            labels.get(choice_idx).map(|(_, v)| *v)
        }
        InputType::Int(_, None) => suites.param_get_int(param, time),
        InputType::Bool(_) => suites.param_get_bool(param, time).map(|b| if b { 1 } else { 0 }),
        _ => None,
    }
}

pub fn is_input_visible(
    suites: &OfxSuites,
    param_set: OfxParamSetHandle,
    doc: &Document,
    input_name: &str,
    time: f64,
) -> bool {
    let Some(cond) = doc.input_visibility.get(input_name) else {
        return true;
    };
    cond.evaluate(|target| read_driver_int_value(suites, param_set, doc, target, time))
}

/// Refreshes OFX parameter visibility, labels, bounds, and defaults on shader load or interaction.
pub fn sync_shader_ui(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    param_set: OfxParamSetHandle,
    compiled: Option<&Arc<CompiledShader>>,
    apply_shader_defaults: bool,
    time: f64,
) {
    let has_shader = compiled.is_some();

    let use_timeline = suites
        .get_param_handle(param_set, P_USE_TIMELINE_TIME)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);

    for name in [
        P_RELOAD_SHADER,
        P_UNLOAD_SHADER,
        P_AUTO_RELOAD,
        P_USE_TIMELINE_TIME,
    ] {
        if let Some((_, props)) = suites.get_param_handle(param_set, name) {
            suites.prop_set_int(props, kOfxParamPropSecret, 0, if has_shader { 0 } else { 1 });
        }
    }

    if let Some((_, props)) = suites.get_param_handle(param_set, P_MANUAL_TIME) {
        suites.prop_set_int(
            props,
            kOfxParamPropSecret,
            0,
            if has_shader && !use_timeline { 0 } else { 1 },
        );
    }

    let has_user_images = compiled.is_some_and(|c| c.has_user_image_inputs());
    if let Some((_, props)) = suites.get_param_handle(param_set, P_IS_IMAGE_FILTER) {
        suites.prop_set_int(
            props,
            kOfxParamPropSecret,
            0,
            if has_shader && has_user_images { 0 } else { 1 },
        );
    }

    if let Some((_, props)) = suites.get_param_handle(param_set, P_AUDIO_GROUP) {
        suites.prop_set_int(props, kOfxParamPropSecret, 0, if has_shader { 0 } else { 1 });
    }

    // Hide all dynamic slots if no shader loaded
    let Some(compiled) = compiled else {
        for name in all_dyn_param_names() {
            if let Some((_, props)) = suites.get_param_handle(param_set, name) {
                suites.prop_set_int(props, kOfxParamPropSecret, 0, 1);
            }
        }
        reset_aux_clip_labels(suites, effect);
        return;
    };

    // Pass 1: Update parameter metadata and shader defaults
    if apply_shader_defaults {
        for (i, (name, input)) in compiled
            .document
            .inputs
            .iter()
            .enumerate()
            .take(MAX_INPUTS)
        {
            let Some(kind) = DynSlotKind::from_input(input) else {
                continue;
            };
            let Some((param, props)) = suites.get_param_handle(param_set, kind.param_name(i))
            else {
                continue;
            };

            suites.prop_set_str(props, kOfxPropLabel, 0, name);

            match input {
                InputType::Float(f) => {
                    let (vmin, vmax) = ordered_f64(f.min as f64, f.max as f64);
                    suites.prop_set_double(props, kOfxParamPropDefault, 0, f.default as f64);
                    suites.prop_set_double(props, kOfxParamPropMin, 0, vmin);
                    suites.prop_set_double(props, kOfxParamPropMax, 0, vmax);
                    suites.prop_set_double(props, kOfxParamPropDisplayMin, 0, vmin);
                    suites.prop_set_double(props, kOfxParamPropDisplayMax, 0, vmax);
                    suites.param_set_double(param, f.current as f64);
                }
                InputType::Int(iv, None) => {
                    let (vmin, vmax) = ordered_i32(iv.min, iv.max);
                    suites.prop_set_int(props, kOfxParamPropDefault, 0, iv.default);
                    suites.prop_set_int(props, kOfxParamPropMin, 0, vmin);
                    suites.prop_set_int(props, kOfxParamPropMax, 0, vmax);
                    suites.prop_set_int(props, kOfxParamPropDisplayMin, 0, vmin);
                    suites.prop_set_int(props, kOfxParamPropDisplayMax, 0, vmax);
                    suites.param_set_int(param, iv.current);
                }
                InputType::Int(iv, Some(labels)) => {
                    suites.prop_reset(props, kOfxParamPropChoiceOption);
                    if labels.is_empty() {
                        suites.prop_set_str(props, kOfxParamPropChoiceOption, 0, "Option 1");
                        suites.prop_set_int(props, kOfxParamPropDefault, 0, 0);
                        suites.param_set_int(param, 0);
                    } else {
                        for (idx, (lbl, _)) in labels.iter().enumerate() {
                            suites.prop_set_str(
                                props,
                                kOfxParamPropChoiceOption,
                                idx as i32,
                                lbl,
                            );
                        }
                        let def_idx = labels
                            .iter()
                            .position(|(_, v)| *v == iv.default)
                            .unwrap_or(0) as i32;
                        let cur_idx = labels
                            .iter()
                            .position(|(_, v)| *v == iv.current)
                            .unwrap_or(def_idx as usize) as i32;
                        suites.prop_set_int(props, kOfxParamPropDefault, 0, def_idx);
                        suites.param_set_int(param, cur_idx);
                    }
                }
                InputType::Point(p) => {
                    suites.prop_set_double_n(
                        props,
                        kOfxParamPropDefault,
                        &[p.default[0] as f64, p.default[1] as f64],
                    );
                    suites.param_set_double2(param, p.current[0] as f64, p.current[1] as f64);
                }
                InputType::Bool(b) => {
                    let def_v = if b.default.is_true() { 1 } else { 0 };
                    let cur_v = if b.current.is_true() { 1 } else { 0 };
                    suites.prop_set_int(props, kOfxParamPropDefault, 0, def_v);
                    suites.param_set_int(param, cur_v);
                }
                InputType::Color(c) => {
                    suites.prop_set_double_n(
                        props,
                        kOfxParamPropDefault,
                        &[
                            c.default[0] as f64,
                            c.default[1] as f64,
                            c.default[2] as f64,
                            c.default[3] as f64,
                        ],
                    );
                    suites.param_set_rgba(
                        param,
                        [
                            c.current[0] as f64,
                            c.current[1] as f64,
                            c.current[2] as f64,
                            c.current[3] as f64,
                        ],
                    );
                }
                _ => {}
            }
        }
    }

    // Pass 2: Evaluate conditional show_if visibility and hide unused slots
    let mut active: Vec<bool> = vec![false; MAX_INPUTS * 6];
    let mut aux_labels: Vec<Option<String>> = vec![None; AUX_CLIP_NAMES.len()];
    let is_image_filter = suites
        .get_param_handle(param_set, P_IS_IMAGE_FILTER)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);

    let mut first_image = true;
    let mut aux_idx = 0usize;

    for (i, (name, input)) in compiled
        .document
        .inputs
        .iter()
        .enumerate()
        .take(MAX_INPUTS)
    {
        if input.is_user_image_input() {
            if first_image && is_image_filter {
                first_image = false;
                continue;
            }
            if aux_idx < AUX_CLIP_NAMES.len() {
                aux_labels[aux_idx] = Some(name.clone());
                aux_idx += 1;
            }
            continue;
        }
        let Some(kind) = DynSlotKind::from_input(input) else {
            continue;
        };
        if !is_input_visible(suites, param_set, &compiled.document, name, time) {
            continue;
        }
        let kind_off = match kind {
            DynSlotKind::Float => 0,
            DynSlotKind::Int => 1,
            DynSlotKind::Choice => 2,
            DynSlotKind::Point => 3,
            DynSlotKind::Bool => 4,
            DynSlotKind::Color => 5,
        };
        active[i * 6 + kind_off] = true;
    }

    let kinds = [
        DynSlotKind::Float,
        DynSlotKind::Int,
        DynSlotKind::Choice,
        DynSlotKind::Point,
        DynSlotKind::Bool,
        DynSlotKind::Color,
    ];
    for i in 0..MAX_INPUTS {
        for (k_off, &kind) in kinds.iter().enumerate() {
            if let Some((_, props)) = suites.get_param_handle(param_set, kind.param_name(i)) {
                let secret = if active[i * 6 + k_off] { 0 } else { 1 };
                suites.prop_set_int(props, kOfxParamPropSecret, 0, secret);
            }
        }
    }

    // Update aux clip labels dynamically so Resolve Fusion/Color pins show depth_map / custom_pattern
    for (idx, clip_name) in AUX_CLIP_NAMES.iter().enumerate() {
        let mut clip_handle: OfxImageClipHandle = std::ptr::null_mut();
        let mut clip_props: OfxPropertySetHandle = std::ptr::null_mut();
        unsafe {
            if (suites.effect.clip_get_handle)(
                effect,
                clip_name.as_ptr(),
                &mut clip_handle,
                &mut clip_props,
            ) == kOfxStatOK
            {
                let lbl = aux_labels[idx]
                    .as_deref()
                    .unwrap_or(AUX_CLIP_DEFAULT_LABELS[idx]);
                suites.prop_set_str(clip_props, kOfxPropLabel, 0, lbl);
            }
        }
    }
}

fn reset_aux_clip_labels(suites: &OfxSuites, effect: OfxImageEffectHandle) {
    for (idx, clip_name) in AUX_CLIP_NAMES.iter().enumerate() {
        let mut clip_handle: OfxImageClipHandle = std::ptr::null_mut();
        let mut clip_props: OfxPropertySetHandle = std::ptr::null_mut();
        unsafe {
            if (suites.effect.clip_get_handle)(
                effect,
                clip_name.as_ptr(),
                &mut clip_handle,
                &mut clip_props,
            ) == kOfxStatOK
            {
                suites.prop_set_str(
                    clip_props,
                    kOfxPropLabel,
                    0,
                    AUX_CLIP_DEFAULT_LABELS[idx],
                );
            }
        }
    }
}

fn ordered_f64(a: f64, b: f64) -> (f64, f64) {
    if a <= b { (a, b) } else { (b, a) }
}

fn ordered_i32(a: i32, b: i32) -> (i32, i32) {
    if a <= b { (a, b) } else { (b, a) }
}
