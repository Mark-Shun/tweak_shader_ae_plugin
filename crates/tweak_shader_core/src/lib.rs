pub mod input_type;
pub(crate) mod naga_bridge;
pub mod parsing;
pub mod pipeline;
pub mod uniforms;
pub(crate) mod validation;

pub use input_type::{AudioBandInput, AudioBandKind, InputType, InputVariant, MutInput, ShaderBool};
pub use parsing::{Document, ShaderLanguage};
pub use pipeline::{CompiledShader, PipelineCache, RenderInstance, hash_str};
pub use uniforms::TextureDesc;
pub use wgpu;

use thiserror::Error;

#[derive(Debug, Clone, Default)]
pub struct ErrorLocation {
    pub line: u32,
    pub column: u32,
}

#[derive(Debug, Clone)]
pub struct ShaderError {
    pub location: ErrorLocation,
    pub message: String,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Shader compilation failed:\n{display}")]
    ShaderCompilationFailed {
        display: String,
        errors: Vec<ShaderError>,
    },

    #[error("Document parsing failed: {0}")]
    DocumentParsingFailed(#[from] parsing::Error),

    #[error("Uniform setup failed: {0}")]
    UniformError(#[from] uniforms::Error),
}
