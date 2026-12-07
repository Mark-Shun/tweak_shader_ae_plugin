use pipl::*;

const PF_PLUG_IN_VERSION: u16 = 13;
const PF_PLUG_IN_SUBVERS: u16 = 28;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(does_dialog, with_premiere, threaded_rendering, catch_panics)");
    println!("cargo:rustc-cfg=catch_panics");
    println!("cargo:rustc-cfg=threaded_rendering");

    pipl::plugin_build(vec![
        Property::Kind(PIPLType::AEEffect),
        Property::Name("TweakShader - SF Edit"),
        Property::Category("Shaders"),
        #[cfg(target_os = "windows")]
        Property::CodeWin64X86("EffectMain"),
        #[cfg(target_os = "macos")]
        Property::CodeMacIntel64("EffectMain"),
        #[cfg(target_os = "macos")]
        Property::CodeMacARM64("EffectMain"),
        Property::AE_PiPL_Version { major: 2, minor: 0 },
        Property::AE_Effect_Spec_Version {
            major: PF_PLUG_IN_VERSION,
            minor: PF_PLUG_IN_SUBVERS,
        },
        Property::AE_Effect_Version {
            version: 2,
            subversion: 0,
            bugversion: 0,
            stage: Stage::Release,
            build: 0,
        },
        Property::AE_Effect_Info_Flags(0),
        Property::AE_Effect_Global_OutFlags(
            OutFlags::IDoDialog
                | OutFlags::PixIndependent
                | OutFlags::SequenceDataNeedsFlattening
                | OutFlags::DeepColorAware
                | OutFlags::SendUpdateParamsUI
                | OutFlags::NonParamVary
                | OutFlags::IUseAudio,
        ),
        Property::AE_Effect_Global_OutFlags_2(
            OutFlags2::FloatColorAware
                | OutFlags2::SupportsSmartRender
                | OutFlags2::IMixGuidDependencies
                | OutFlags2::SupportsThreadedRendering
                | OutFlags2::SupportsGetFlattenedSequenceData
                | OutFlags2::ParamGroupStartCollapsedFlag
                | OutFlags2::SupportsGpuRenderF32,
        ),
        Property::AE_Effect_Match_Name("TweakShaderSFEdit"),
        Property::AE_Reserved_Info(0),
        Property::AE_Effect_Support_URL("github/Mark-Shun/tweak_shader_ae_plugin"),
    ])
}
