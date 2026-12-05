use crate::types::{Local, ParamIdx, SavedParamValue};
use after_effects as ae;
use after_effects::aegp::DynamicStreamFlags;
use after_effects::{Error, ParamFlag, ParamUIFlags};
use after_effects_sys::PF_Pixel;
use tweak_shader_core::InputType;

pub const MAX_INPUTS: i32 = 32;
pub const PARAM_TYPE_COUNT: i32 = 7;
pub const STATIC_PARAMS_OFFSET: i32 = ParamIdx::LogLevel.idx() + 1;
pub const PARAM_COUNT: i32 = (PARAM_TYPE_COUNT * MAX_INPUTS) + STATIC_PARAMS_OFFSET;

#[repr(i32)]
#[derive(Clone, Copy)]
pub enum Variant {
    Float = 0,
    Int = 1,
    IntList = 2,
    Point = 3,
    Bool = 4,
    Color = 5,
    Image = 6,
}

pub fn variant_tag(variant: &InputType) -> Option<u8> {
    match variant {
        InputType::Float(_) => Some(Variant::Float as u8),
        InputType::Int(_, None) => Some(Variant::Int as u8),
        InputType::Int(_, Some(_)) => Some(Variant::IntList as u8),
        InputType::Point(_) => Some(Variant::Point as u8),
        InputType::Bool(_) => Some(Variant::Bool as u8),
        InputType::Color(_) => Some(Variant::Color as u8),
        _ => None,
    }
}

pub fn as_param_index(index: usize, variant: &InputType) -> ParamIdx {
    let variant_offset = match variant {
        InputType::Float(_) => Variant::Float as i32,
        InputType::Int(_, None) => Variant::Int as i32,
        InputType::Int(_, Some(_)) => Variant::IntList as i32,
        InputType::Point(_) => Variant::Point as i32,
        InputType::Bool(_) => Variant::Bool as i32,
        InputType::Color(_) => Variant::Color as i32,
        InputType::Image(_) => Variant::Image as i32,
        _ => Variant::Float as i32,
    };

    let raw = ((index as i32) * PARAM_TYPE_COUNT) + STATIC_PARAMS_OFFSET + variant_offset;
    ParamIdx::Dynamic(raw.clamp(STATIC_PARAMS_OFFSET, u8::MAX as i32) as u8)
}

fn truncate_ae_name(name: &str) -> &str {
    const MAX_AE_NAME_BYTES: usize = 31;
    if name.len() <= MAX_AE_NAME_BYTES {
        return name;
    }
    let mut end = MAX_AE_NAME_BYTES;
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

pub fn params_setup(params: &mut ae::Parameters<ParamIdx>) -> Result<(), Error> {
    params.add_with_flags(
        ParamIdx::LoadButton,
        "Load Shader",
        ae::ButtonDef::setup(|btn| {
            btn.set_label("Open File...");
        }),
        ParamFlag::SUPERVISE,
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::UnloadButton,
        "Unload Shader",
        ae::ButtonDef::setup(|btn| {
            btn.set_label("Unload");
        }),
        ParamFlag::SUPERVISE,
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::ReloadButton,
        "Reload Shader",
        ae::ButtonDef::setup(|btn| {
            btn.set_label("Reload");
        }),
        ParamFlag::SUPERVISE,
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::AutoReload,
        "Auto-Reload on Save",
        ae::CheckBoxDef::setup(|cb| {
            cb.set_default(true);
            cb.set_label("Watch Shader File");
        }),
        ParamFlag::SUPERVISE | ParamFlag::CANNOT_TIME_VARY,
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::Time,
        "Shader Time",
        ae::FloatSliderDef::setup(|fl| {
            fl.set_valid_min(-10000.0);
            fl.set_valid_max(10000.0);
            fl.set_slider_min(0.0);
            fl.set_slider_max(60.0);
            fl.set_default(0.0);
            fl.set_value(0.0);
            fl.set_precision(3);
        }),
        ParamFlag::empty(),
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::IsImageFilter,
        "Use As Image Filter",
        ae::CheckBoxDef::setup(|cb| {
            cb.set_default(true);
            cb.set_label("Feed Layer Pixels");
        }),
        ParamFlag::SUPERVISE,
        ParamUIFlags::NONE,
    )?;

    params.add_with_flags(
        ParamIdx::UseLayerTime,
        "Use Layer Time",
        ae::CheckBoxDef::setup(|cb| {
            cb.set_default(true);
            cb.set_label("Comp / Layer Clock");
        }),
        ParamFlag::SUPERVISE,
        ParamUIFlags::NONE,
    )?;

    params.add_group(
        ParamIdx::AudioTopicStart,
        ParamIdx::AudioTopicEnd,
        "Audio Reactivity",
        true,
        |group| {
            group.add(
                ParamIdx::AudioLayer,
                "Audio Layer",
                ae::LayerDef::setup(|ld| {
                    ld.set_default_to_this_layer();
                }),
            )?;

            group.add(
                ParamIdx::AudioGain,
                "Audio Gain",
                ae::FloatSliderDef::setup(|fl| {
                    fl.set_valid_min(0.0);
                    fl.set_valid_max(16.0);
                    fl.set_slider_min(0.0);
                    fl.set_slider_max(4.0);
                    fl.set_default(1.0);
                    fl.set_value(1.0);
                    fl.set_precision(2);
                }),
            )?;

            group.add(
                ParamIdx::AudioSmoothing,
                "Audio Smoothing",
                ae::FloatSliderDef::setup(|fl| {
                    fl.set_valid_min(0.0);
                    fl.set_valid_max(0.98);
                    fl.set_slider_min(0.0);
                    fl.set_slider_max(0.95);
                    fl.set_default(0.5);
                    fl.set_value(0.5);
                    fl.set_precision(2);
                }),
            )?;

            group.add_with_flags(
                ParamIdx::AutoBindAudio,
                "Auto-Bind iChannel Audio",
                ae::CheckBoxDef::setup(|cb| {
                    cb.set_default(true);
                    cb.set_label("Drive Unassigned Audio");
                }),
                ParamFlag::SUPERVISE,
                ParamUIFlags::NONE,
            )?;

            Ok(())
        },
    )?;

    params.add_with_flags(
        ParamIdx::LogLevel,
        "Log Level",
        ae::PopupDef::setup(|p| {
            p.set_options(&["Off", "Errors", "Info", "Trace"]);
            p.set_default(3);
            p.set_value(3);
        }),
        ParamFlag::SUPERVISE | ParamFlag::CANNOT_TIME_VARY,
        ParamUIFlags::NONE,
    )?;

    // Register dynamic slots (indices 15 .. 238)
    for i in 0..MAX_INPUTS {
        let base = STATIC_PARAMS_OFFSET + i * PARAM_TYPE_COUNT;

        let float_idx = ParamIdx::Dynamic((base + Variant::Float as i32) as u8);
        params.add(
            float_idx,
            &format!("Float {}", i + 1),
            ae::FloatSliderDef::setup(|fl| {
                fl.set_valid_min(-100000.0);
                fl.set_valid_max(100000.0);
                fl.set_slider_min(0.0);
                fl.set_slider_max(1.0);
                fl.set_default(0.0);
                fl.set_value(0.0);
                fl.set_precision(3);
            }),
        )?;

        let int_idx = ParamIdx::Dynamic((base + Variant::Int as i32) as u8);
        params.add(
            int_idx,
            &format!("Int {}", i + 1),
            ae::SliderDef::setup(|s| {
                s.set_valid_min(-100000);
                s.set_valid_max(100000);
                s.set_slider_min(0);
                s.set_slider_max(100);
                s.set_default(0);
                s.set_value(0);
            }),
        )?;

        let list_idx = ParamIdx::Dynamic((base + Variant::IntList as i32) as u8);
        params.add(
            list_idx,
            &format!("Choice {}", i + 1),
            ae::PopupDef::setup(|p| {
                p.set_options(&["Option 1"]);
                p.set_default(1);
                p.set_value(1);
            }),
        )?;

        let point_idx = ParamIdx::Dynamic((base + Variant::Point as i32) as u8);
        params.add(
            point_idx,
            &format!("Point {}", i + 1),
            ae::PointDef::setup(|pt| {
                pt.set_default((0.5, 0.5));
                pt.set_value((0.5, 0.5));
            }),
        )?;

        let bool_idx = ParamIdx::Dynamic((base + Variant::Bool as i32) as u8);
        params.add(
            bool_idx,
            &format!("Toggle {}", i + 1),
            ae::CheckBoxDef::setup(|cb| {
                cb.set_default(false);
                cb.set_value(false);
                cb.set_label("");
            }),
        )?;

        let color_idx = ParamIdx::Dynamic((base + Variant::Color as i32) as u8);
        params.add(
            color_idx,
            &format!("Color {}", i + 1),
            ae::ColorDef::setup(|c| {
                let white = PF_Pixel {
                    alpha: 255,
                    red: 255,
                    green: 255,
                    blue: 255,
                };
                c.set_default(white);
                c.set_value(white);
            }),
        )?;

        let image_idx = ParamIdx::Dynamic((base + Variant::Image as i32) as u8);
        params.add(
            image_idx,
            &format!("Texture {}", i + 1),
            ae::LayerDef::setup(|_| {}),
        )?;
    }

    debug_assert_eq!(
        params.index(ParamIdx::LoadButton),
        Some(ParamIdx::LoadButton.idx() as usize)
    );
    debug_assert_eq!(
        params.index(ParamIdx::AudioTopicEnd),
        Some(ParamIdx::AudioTopicEnd.idx() as usize)
    );
    debug_assert_eq!(
        params.index(ParamIdx::Dynamic(STATIC_PARAMS_OFFSET as u8)),
        Some(STATIC_PARAMS_OFFSET as usize)
    );

    Ok(())
}

pub fn snapshot_current_params(state: &crate::PluginState, local: &mut Local) {
    let Some(local_init) = local.local_init.as_ref() else {
        return;
    };

    for (i, (name, input)) in local_init.compiled.document.inputs.iter().enumerate() {
        if !input.is_ae_param_input() || input.is_user_image_input() {
            continue;
        }
        let Some(tag) = variant_tag(input) else {
            continue;
        };
        let param_idx = as_param_index(i, input);
        let Ok(def) = state.params.get(param_idx) else {
            continue;
        };
        let Ok(param) = def.as_param() else {
            continue;
        };

        let saved = match param {
            ae::Param::FloatSlider(fl) => Some(SavedParamValue::Float(fl.value())),
            ae::Param::Slider(s) => Some(SavedParamValue::Int(s.value())),
            ae::Param::Popup(p) => Some(SavedParamValue::Int(p.value())),
            ae::Param::Point(pt) => {
                let (x, y) = pt.value();
                Some(SavedParamValue::Point(x, y))
            }
            ae::Param::CheckBox(cb) => Some(SavedParamValue::Bool(cb.value())),
            ae::Param::Color(c) => {
                let px = c.value();
                Some(SavedParamValue::Color(px.red, px.green, px.blue, px.alpha))
            }
            _ => None,
        };

        if let Some(val) = saved {
            local.saved_params.insert((name.clone(), tag), val);
        }
    }
}

struct StreamBatch {
    stream_suite: ae::aegp::suites::Stream,
    dynamic_suite: ae::aegp::suites::DynamicStream,
    effect_ref: ae::aegp::EffectRefHandle,
}

impl StreamBatch {
    fn acquire(in_data: ae::InData) -> Result<Option<Self>, Error> {
        let Some(&plugin_id) = crate::PLUGIN_ID.get() else {
            return Ok(None);
        };
        let pf_interface = ae::aegp::suites::PFInterface::new()?;
        let stream_suite = ae::aegp::suites::Stream::new()?;
        let dynamic_suite = ae::aegp::suites::DynamicStream::new()?;
        let effect_ref = pf_interface.new_effect_for_effect(in_data.effect(), plugin_id)?;
        Ok(Some(Self {
            stream_suite,
            dynamic_suite,
            effect_ref,
        }))
    }

    fn set_visible(
        &self,
        plugin_id: i32,
        param_index: i32,
        visible: bool,
        cache: &mut [bool],
        force: bool,
    ) -> Result<(), Error> {
        let idx_usize = param_index as usize;
        if let Some(cached) = cache.get(idx_usize) {
            if !force && *cached == visible {
                return Ok(());
            }
        }

        if let Ok(stream) =
            self.stream_suite
                .new_effect_stream_by_index(&self.effect_ref, plugin_id, param_index)
        {
            self.dynamic_suite.set_dynamic_stream_flag(
                &stream,
                DynamicStreamFlags::Hidden,
                false,
                !visible,
            )?;
            if let Some(slot) = cache.get_mut(idx_usize) {
                *slot = visible;
            }
        }
        Ok(())
    }
}

pub fn update_param_ui(state: &mut crate::PluginState, local: &mut Local) -> Result<(), Error> {
    let force_sync = local.visible_cache.len() != PARAM_COUNT as usize;
    if force_sync {
        // Initialize opposite of default visibility on first pass so hidden params get hidden cleanly once
        local.visible_cache = vec![true; PARAM_COUNT as usize];
    }

    let Some(&plugin_id) = crate::PLUGIN_ID.get() else {
        return Ok(());
    };
    let Some(batch) = StreamBatch::acquire(state.in_data)? else {
        return Ok(());
    };

    let has_shader = local.local_init.is_some();

    // Static UI visibility
    batch.set_visible(
        plugin_id,
        ParamIdx::LoadButton.idx(),
        true,
        &mut local.visible_cache,
        force_sync,
    )?;
    batch.set_visible(
        plugin_id,
        ParamIdx::UnloadButton.idx(),
        has_shader,
        &mut local.visible_cache,
        force_sync,
    )?;
    batch.set_visible(
        plugin_id,
        ParamIdx::ReloadButton.idx(),
        has_shader,
        &mut local.visible_cache,
        force_sync,
    )?;
    batch.set_visible(
        plugin_id,
        ParamIdx::AutoReload.idx(),
        has_shader,
        &mut local.visible_cache,
        force_sync,
    )?;
    batch.set_visible(
        plugin_id,
        ParamIdx::UseLayerTime.idx(),
        has_shader,
        &mut local.visible_cache,
        force_sync,
    )?;

    let use_layer_time = state
        .params
        .get(ParamIdx::UseLayerTime)
        .ok()
        .and_then(|p| p.as_checkbox().ok().map(|cb| cb.value()))
        .unwrap_or(true);
    batch.set_visible(
        plugin_id,
        ParamIdx::Time.idx(),
        has_shader && !use_layer_time,
        &mut local.visible_cache,
        force_sync,
    )?;

    let has_user_images = local
        .local_init
        .as_ref()
        .is_some_and(|l| l.compiled.has_user_image_inputs());
    batch.set_visible(
        plugin_id,
        ParamIdx::IsImageFilter.idx(),
        has_shader && has_user_images,
        &mut local.visible_cache,
        force_sync,
    )?;

    for audio_idx in [
        ParamIdx::AudioTopicStart,
        ParamIdx::AudioLayer,
        ParamIdx::AudioGain,
        ParamIdx::AudioSmoothing,
        ParamIdx::AutoBindAudio,
        ParamIdx::AudioTopicEnd,
    ] {
        batch.set_visible(
            plugin_id,
            audio_idx.idx(),
            has_shader,
            &mut local.visible_cache,
            force_sync,
        )?;
    }

    batch.set_visible(
        plugin_id,
        ParamIdx::LogLevel.idx(),
        true,
        &mut local.visible_cache,
        force_sync,
    )?;

    if !has_shader {
        for raw_idx in STATIC_PARAMS_OFFSET..PARAM_COUNT {
            batch.set_visible(
                plugin_id,
                raw_idx,
                false,
                &mut local.visible_cache,
                force_sync,
            )?;
        }
        return Ok(());
    }

    let is_image_filter = state
        .params
        .get(ParamIdx::IsImageFilter)
        .ok()
        .and_then(|p| p.as_checkbox().ok().map(|cb| cb.value()))
        .unwrap_or(true);

    // Collect desired active dynamic params and check if labels/defaults need refresh
    let mut active_mask = vec![false; PARAM_COUNT as usize];
    let compiled = std::sync::Arc::clone(&local.local_init.as_ref().unwrap().compiled);
    let needs_param_meta_update =
        local.last_ui_shader_id != Some(compiled.id)
            || local
                .local_init
                .as_ref()
                .is_some_and(|l| l.param_visibility_dirty);

    let mut hidden_first_image = false;
    for (i, (_, input)) in compiled
        .document
        .inputs
        .iter()
        .enumerate()
        .take(MAX_INPUTS as usize)
    {
        if !input.is_ae_param_input() {
            continue;
        }
        if input.is_user_image_input() && is_image_filter && !hidden_first_image {
            hidden_first_image = true;
            continue;
        }
        let param_idx = as_param_index(i, input);
        let raw = param_idx.idx() as usize;
        if let Some(slot) = active_mask.get_mut(raw) {
            *slot = true;
        }
    }

    for raw_idx in STATIC_PARAMS_OFFSET..PARAM_COUNT {
        let desired = active_mask[raw_idx as usize];
        batch.set_visible(
            plugin_id,
            raw_idx,
            desired,
            &mut local.visible_cache,
            force_sync,
        )?;
    }

    if !needs_param_meta_update {
        return Ok(());
    }

    let param_util_suite = ae::pf::suites::ParamUtils::new()?;

    for (i, (name, input)) in compiled
        .document
        .inputs
        .iter()
        .enumerate()
        .take(MAX_INPUTS as usize)
    {
        if !input.is_ae_param_input() {
            continue;
        }

        let param_idx = as_param_index(i, input);
        let ae_idx = param_idx.idx();
        let saved = variant_tag(input).and_then(|tag| local.saved_params.get(&(name.clone(), tag)).cloned());

        let mut def = state.params.get_mut(param_idx)?;
        let _ = def.set_name(truncate_ae_name(name));
        def.set_value_changed();

        let in_data = state.in_data;
        let mut _popup_cstr: Option<std::ffi::CString> = None;

        match (def.as_param_mut()?, input) {
            (ae::Param::CheckBox(mut cb), InputType::Bool(b)) => {
                let default_val = b.default.is_true();
                cb.set_default(default_val);
                let restored = match saved {
                    Some(SavedParamValue::Bool(v)) => v,
                    _ => b.current.is_true(),
                };
                cb.set_value(restored);
            }
            (ae::Param::Color(mut co), InputType::Color(c)) => {
                let def_px = rgba_f32_to_pixel8(c.default);
                co.set_default(def_px);
                let val_px = match saved {
                    Some(SavedParamValue::Color(r, g, b, a)) => PF_Pixel {
                        red: r,
                        green: g,
                        blue: b,
                        alpha: a,
                    },
                    _ => rgba_f32_to_pixel8(c.current),
                };
                co.set_value(val_px);
            }
            (ae::Param::FloatSlider(mut fl), InputType::Float(f)) => {
                let (vmin, vmax) = ordered_bounds_f32(f.min, f.max);
                fl.set_valid_min(vmin);
                fl.set_valid_max(vmax);
                fl.set_slider_min(vmin);
                fl.set_slider_max(vmax);
                fl.set_default(f.default as f64);
                let val = match saved {
                    Some(SavedParamValue::Float(v)) => v.clamp(vmin as f64, vmax as f64),
                    _ => f.current as f64,
                };
                fl.set_value(val);
            }
            (ae::Param::Slider(mut sl), InputType::Int(iv, None)) => {
                let (vmin, vmax) = ordered_bounds_i32(iv.min, iv.max);
                sl.set_valid_min(vmin);
                sl.set_valid_max(vmax);
                sl.set_slider_min(vmin);
                sl.set_slider_max(vmax);
                sl.set_default(iv.default);
                let val = match saved {
                    Some(SavedParamValue::Int(v)) => v.clamp(vmin, vmax),
                    _ => iv.current,
                };
                sl.set_value(val);
            }
            (ae::Param::Popup(mut popup), InputType::Int(iv, Some(labels))) => {
                let option_names: Vec<&str> = if labels.is_empty() {
                    vec!["Option 1"]
                } else {
                    labels.iter().map(|(label, _)| label.as_str()).collect()
                };
                let joined = option_names.join("|").replace('\0', " ");
                let cstr = std::ffi::CString::new(joined).unwrap_or_default();
                let count = option_names.len() as i16;

                let default_choice = labels
                    .iter()
                    .position(|(_, v)| *v == iv.default)
                    .map(|idx| (idx + 1) as i32)
                    .unwrap_or(1);
                popup.set_default(default_choice);

                let current_choice = match saved {
                    Some(SavedParamValue::Int(v)) => {
                        v.clamp(1, option_names.len().max(1) as i32)
                    }
                    _ => labels
                        .iter()
                        .position(|(_, v)| *v == iv.current)
                        .map(|idx| (idx + 1) as i32)
                        .unwrap_or(default_choice),
                };
                popup.set_value(current_choice);
                drop(popup);

                def.as_mut().u.pd.u.namesptr = cstr.as_ptr();
                def.as_mut().u.pd.num_choices = count;
                _popup_cstr = Some(cstr);
            }
            (ae::Param::Point(mut pt), InputType::Point(p)) => {
                pt.set_default((p.default[0], p.default[1]));
                let val = match saved {
                    Some(SavedParamValue::Point(x, y)) => (x, y),
                    _ => (p.current[0], p.current[1]),
                };
                pt.set_value(val);
            }
            _ => {}
        }

        param_util_suite.update_param_ui(in_data.effect(), ae_idx, &def)?;
    }

    local.last_ui_shader_id = Some(compiled.id);
    if let Some(init) = local.local_init.as_mut() {
        init.param_visibility_dirty = false;
    }

    Ok(())
}

fn rgba_f32_to_pixel8(c: [f32; 4]) -> PF_Pixel {
    PF_Pixel {
        red: (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        green: (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        blue: (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        alpha: (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    }
}

fn ordered_bounds_f32(a: f32, b: f32) -> (f32, f32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn ordered_bounds_i32(a: i32, b: i32) -> (i32, i32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}
