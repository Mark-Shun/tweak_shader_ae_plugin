use crate::input_type::{
    AudioBandInput, AudioBandKind, BoundedInput, InputType, ShaderBool, TextureStatus,
};
use nom::{
    IResult as NomResult,
    branch::alt,
    bytes::complete::{escaped, tag},
    character::complete::{alpha1, alphanumeric1, char, multispace0, none_of, space0},
    combinator::{map, recognize},
    error::{VerboseError, convert_error},
    multi::{many0_count, separated_list0},
    number::complete::float,
    sequence::{delimited, pair, preceded, separated_pair, tuple},
};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::str::FromStr;
use thiserror::Error;
use wgpu::naga::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderLanguage {
    Glsl,
    Wgsl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityOp {
    Eq,
    Ne,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibilityClause {
    pub target: String,
    pub op: VisibilityOp,
    pub values: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibilityCondition {
    pub clauses: Vec<VisibilityClause>,
}

impl VisibilityCondition {
    /// Parses conjunction expressions such as `"pattern_source==1,2 && wrap_mode!=0"`.
    pub fn parse(expr: &str) -> Result<Self, String> {
        let mut clauses = Vec::new();
        for raw_clause in expr.split("&&") {
            let clause = raw_clause.trim();
            if clause.is_empty() {
                return Err(format!("empty clause in show_if expression `{expr}`"));
            }
            let (target_raw, op, rhs_raw) = if let Some((l, r)) = clause.split_once("==") {
                (l, VisibilityOp::Eq, r)
            } else if let Some((l, r)) = clause.split_once("!=") {
                (l, VisibilityOp::Ne, r)
            } else {
                return Err(format!(
                    "expected `==` or `!=` in show_if clause `{clause}`"
                ));
            };
            let target = target_raw.trim();
            if target.is_empty() {
                return Err(format!("missing target parameter in show_if `{clause}`"));
            }
            let mut values = Vec::new();
            for tok in rhs_raw.split(',') {
                let t = tok.trim();
                let parsed = match t.to_ascii_lowercase().as_str() {
                    "true" => 1,
                    "false" => 0,
                    _ => t.parse::<i32>().map_err(|_| {
                        format!("invalid integer/bool token `{t}` in show_if `{clause}`")
                    })?,
                };
                values.push(parsed);
            }
            if values.is_empty() {
                return Err(format!("missing comparison values in show_if `{clause}`"));
            }
            clauses.push(VisibilityClause {
                target: target.to_owned(),
                op,
                values,
            });
        }
        Ok(Self { clauses })
    }

    /// Evaluates all clauses against a parameter-value lookup closure.
    /// Unknown driver parameters fail open (`true`) so broken refs never trap controls.
    pub fn evaluate(&self, mut lookup: impl FnMut(&str) -> Option<i32>) -> bool {
        self.clauses.iter().all(|clause| {
            let Some(actual) = lookup(&clause.target) else {
                return true;
            };
            match clause.op {
                VisibilityOp::Eq => clause.values.contains(&actual),
                VisibilityOp::Ne => !clause.values.contains(&actual),
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct Document {
    pub utility_block_name: Option<String>,
    pub stage: ShaderStage,
    pub language: Option<ShaderLanguage>,
    pub inputs: IndexMap<String, InputType>,
    pub input_visibility: HashMap<String, VisibilityCondition>,
    pub passes: Vec<RenderPass>,
    pub relays: Vec<Relay>,
    pub buffers: Vec<Buffer>,
    pub targets: Vec<Target>,
    pub samplers: Vec<SamplerDesc>,
}

impl Default for Document {
    fn default() -> Self {
        Document {
            utility_block_name: None,
            stage: ShaderStage::Fragment,
            language: None,
            buffers: vec![],
            passes: vec![],
            targets: vec![],
            samplers: vec![],
            relays: vec![],
            inputs: IndexMap::new(),
            input_visibility: HashMap::new(),
        }
    }
}

#[derive(Debug, Error)]
pub enum Error {
    #[error(
        "Unknown type in input directive: #pragma input{0} must be one of color, float, int, point, image, audio, audio_band, bool."
    )]
    UnknownType(String),

    #[error(
        "Malformed input directive in #pragma input{0}: must start with one of color, float, int, point, image, audio, audio_band, bool."
    )]
    MalformedInput(String),

    #[error("Missing name in input directive: #pragma input{0}")]
    MissingName(String),

    #[error(
        "Invalid pass directive #pragma pass{0}: needs an index specifier as the first field, such as #pragma pass(1)."
    )]
    InvalidPassDescriptor(String),

    #[error(
        "Invalid sampler directive #pragma sampler{0}: must be of the form #pragma sampler(name='foo', linear|nearest, <clamp|repeat|mirror>)."
    )]
    InvalidSamplerDescriptor(String),

    #[error(
        "Invalid target directive, must be of the form #pragma target(name='var_name', <persistent>, <screen>, <height=n>, <width=n>), found #pragma target{0}"
    )]
    InvalidTarget(String),

    #[error(
        "Invalid buffer directive, must be of the form #pragma buffer(name='var_name', <persistent>, length=n), found #pragma buffer{0}"
    )]
    InvalidBuffer(String),

    #[error("Buffer directive missing length attribute.")]
    MissingBufferLength,

    #[error("Invalid pass descriptor #pragma pass{0}: {1}")]
    MalformedPass(String, String),

    #[error("Error in pragma: {0}")]
    Parsing(String),

    #[error("Utility block defined two or more times in the same document.")]
    MultipleUtilityBlocks,

    #[error(
        "Invalid utility block directive {0}: utility block should have one and only one argument, the utility block uniform name."
    )]
    MalformedUtilityBlock(String),

    #[error(
        "There must only be one stage specifier of the form: #pragma stage('compute'|'fragment'), found #pragma stage{0}"
    )]
    StageSpecifier(String),

    #[error(
        "There must only be one language specifier of the form: #pragma language('glsl'|'wgsl'), found #pragma language{0}"
    )]
    LanguageSpecifier(String),

    #[error("Invalid Int Input {0}: List inputs must have `values` and `labels` keys.")]
    MalformedIntList(String),

    #[error("Invalid Audio Band Input {0}: {1}")]
    InvalidAudioBand(String, String),

    #[error("Type Error: {0}")]
    UnexpectedType(String),

    #[error("Error Parsing input directive {0}: {1}")]
    Input(String, String),
}

fn map_input_err(err: String, line: &str) -> Error {
    Error::Input(line.to_owned(), err)
}

#[derive(Debug, PartialEq, Clone)]
pub enum QVal {
    Id(String),
    String(String),
    Num(f32),
    List(Vec<f32>),
    StringList(Vec<String>),
}

#[derive(Debug, Clone, Default)]
pub struct RenderPass {
    pub index: usize,
    pub persistent: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub target_texture: Option<String>,
}

impl RenderPass {
    pub fn is_compute_compatible(&self) -> bool {
        self.width.is_none()
            && self.height.is_none()
            && self.target_texture.is_none()
            && !self.persistent
    }
}

impl FromStr for RenderPass {
    type Err = Error;

    fn from_str(pass: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(pass).map_err(|e| display_err(pass, e))?;
        match list.as_slice() {
            [(QVal::Num(pass_idx), None), rest @ ..] => {
                let pass = create_pass(rest, *pass_idx as usize)
                    .map_err(|e| Error::MalformedPass(pass.to_owned(), format!("{e}")))?;
                Ok(pass)
            }
            _ => Err(Error::InvalidPassDescriptor(pass.into())),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Target {
    pub name: String,
    pub persistent: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

impl FromStr for Target {
    type Err = Error;

    fn from_str(target: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(target).map_err(|e| display_err(target, e))?;

        let [(QVal::Id(name_literal), Some(QVal::String(name) | QVal::Id(name))), rest @ ..] =
            list.as_slice()
        else {
            return Err(Error::InvalidTarget(target.into()));
        };

        match (name_literal.as_str(), name, rest) {
            ("name", name, rest) => create_target(name, rest),
            _ => Err(Error::InvalidTarget(target.into())),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Relay {
    pub name: String,
    pub target: String,
    pub persistent: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

impl FromStr for Relay {
    type Err = Error;

    fn from_str(target: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(target).map_err(|e| display_err(target, e))?;

        let [(QVal::Id(name_literal), Some(QVal::String(name) | QVal::Id(name))), (QVal::Id(target_literal), Some(QVal::String(target_name) | QVal::Id(target_name))), rest @ ..] =
            list.as_slice()
        else {
            return Err(Error::InvalidTarget(target.into()));
        };

        match (
            name_literal.as_str(),
            name,
            target_literal.as_str(),
            target_name,
            rest,
        ) {
            ("name", name, "target", target_name, rest) => create_relay(name, target_name, rest),
            _ => Err(Error::InvalidTarget(target.into())),
        }
    }
}

struct InputEntry(String, InputType, Option<VisibilityCondition>);

impl FromStr for InputEntry {
    type Err = Error;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(input).map_err(|e| display_err(input, e))?;
        let bail = |e| map_input_err(e, input);

        let [(QVal::Id(type_id), None), rest @ ..] = list.as_slice() else {
            return Err(Error::MalformedInput(input.into()));
        };

        let show_if = if let Some(raw_cond) = seek::<String>(rest, "show_if") {
            let expr = raw_cond?;
            Some(VisibilityCondition::parse(&expr).map_err(bail)?)
        } else {
            None
        };

        match type_id.as_str() {
            "color" => {
                let (name, color) = create_input(rest).map_err(bail)?;
                Ok(InputEntry(name, InputType::Color(color), show_if))
            }
            "float" => {
                let (name, float) = create_input(rest).map_err(bail)?;
                Ok(InputEntry(name, InputType::Float(float), show_if))
            }
            "int" => {
                let (name, int) = create_input(rest).map_err(bail)?;

                let list = if let Some(labels) = seek::<Vec<String>>(rest, "labels") {
                    let labels = labels?;
                    if let Some(values) = seek::<Vec<i32>>(rest, "values") {
                        let values = values?;
                        Some(labels.into_iter().zip(values).collect())
                    } else {
                        return Err(Error::MalformedIntList(input.to_owned()));
                    }
                } else {
                    None
                };

                Ok(InputEntry(name, InputType::Int(int, list), show_if))
            }
            "point" => {
                let (name, point) = create_input(rest).map_err(bail)?;
                Ok(InputEntry(name, InputType::Point(point), show_if))
            }
            "bool" => {
                let (name, booli) = create_input::<ShaderBool, _>(rest).map_err(bail)?;
                Ok(InputEntry(name, InputType::Bool(booli), show_if))
            }
            "image" => {
                let name = seek(rest, "name").ok_or_else(|| Error::MissingName(input.into()))?;
                let name: String = name.map_err(|e| map_input_err(format!("{e}"), input))?;
                Ok(InputEntry(
                    name,
                    InputType::Image(TextureStatus::Uninit),
                    show_if,
                ))
            }
            "audio" => {
                let name = seek(rest, "name").ok_or_else(|| Error::MissingName(input.into()))?;
                let name: String = name.map_err(|e| map_input_err(format!("{e}"), input))?;
                Ok(InputEntry(
                    name,
                    InputType::AudioTexture(TextureStatus::Uninit),
                    show_if,
                ))
            }
            "audio_band" => {
                let (name, mut value) =
                    create_input::<f32, BoundedInput<f32>>(rest).map_err(bail)?;
                if seek::<f32>(rest, "min").is_none() {
                    value.min = 0.0;
                }
                if seek::<f32>(rest, "max").is_none() {
                    value.max = 1.0;
                }

                let kind = if let Some(band_res) = seek::<String>(rest, "band") {
                    let band_name = band_res?;
                    match band_name.to_ascii_lowercase().as_str() {
                        "sub_bass" | "subbass" => AudioBandKind::SubBass,
                        "bass" => AudioBandKind::Bass,
                        "low_mid" | "lowmid" => AudioBandKind::LowMid,
                        "mid" => AudioBandKind::Mid,
                        "high_mid" | "highmid" => AudioBandKind::HighMid,
                        "treble" => AudioBandKind::Treble,
                        "volume" | "rms" => AudioBandKind::Volume,
                        other => {
                            return Err(Error::InvalidAudioBand(
                                input.to_owned(),
                                format!("unknown band '{other}'"),
                            ));
                        }
                    }
                } else {
                    let min_hz = seek::<f32>(rest, "min_hz").transpose()?;
                    let max_hz = seek::<f32>(rest, "max_hz").transpose()?;
                    match (min_hz, max_hz) {
                        (Some(lo), Some(hi)) if lo >= 0.0 && hi > lo => AudioBandKind::CustomHz {
                            min_hz: lo,
                            max_hz: hi,
                        },
                        (Some(_), Some(_)) => {
                            return Err(Error::InvalidAudioBand(
                                input.to_owned(),
                                "max_hz must be greater than min_hz >= 0".to_owned(),
                            ));
                        }
                        _ => AudioBandKind::Bass,
                    }
                };

                Ok(InputEntry(
                    name,
                    InputType::AudioBand(AudioBandInput { value, kind }),
                    show_if,
                ))
            }
            _ => Err(Error::UnknownType(input.into())),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Buffer {
    pub _name: String,
    pub persistent: bool,
    pub length: u32,
}

impl FromStr for Buffer {
    type Err = Error;

    fn from_str(buffer: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(buffer).map_err(|e| display_err(buffer, e))?;

        let [(QVal::Id(name_literal), Some(QVal::String(name) | QVal::Id(name))), rest @ ..] =
            list.as_slice()
        else {
            return Err(Error::InvalidBuffer(buffer.into()));
        };

        match (name_literal.as_str(), name, rest) {
            ("name", name, rest) => create_buffer(name, rest),
            _ => Err(Error::InvalidBuffer(buffer.into())),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SamplerDesc {
    pub name: String,
    pub filter_mode: wgpu::FilterMode,
    pub clamp_mode: wgpu::AddressMode,
}

impl FromStr for SamplerDesc {
    type Err = Error;

    fn from_str(sampler: &str) -> Result<Self, Self::Err> {
        let (_, list) = parse_qualifier_list(sampler).map_err(|e| display_err(sampler, e))?;

        let [(QVal::Id(name_literal), Some(QVal::String(name) | QVal::Id(name))), rest @ ..] =
            list.as_slice()
        else {
            return Err(Error::InvalidSamplerDescriptor(sampler.into()));
        };

        match (name_literal.as_str(), name, rest) {
            ("name", name, rest) => {
                let mut filter_mode = wgpu::FilterMode::Nearest;
                let mut clamp_mode = wgpu::AddressMode::ClampToEdge;

                for item in rest {
                    let (QVal::Id(specifier), None) = item else {
                        return Err(Error::InvalidSamplerDescriptor(sampler.into()));
                    };

                    match specifier.as_str() {
                        "linear" => filter_mode = wgpu::FilterMode::Linear,
                        "nearest" => filter_mode = wgpu::FilterMode::Nearest,
                        "clamp" => clamp_mode = wgpu::AddressMode::ClampToEdge,
                        "repeat" => clamp_mode = wgpu::AddressMode::Repeat,
                        "mirror" => clamp_mode = wgpu::AddressMode::MirrorRepeat,
                        _ => {
                            return Err(Error::InvalidSamplerDescriptor(sampler.into()));
                        }
                    }
                }

                Ok(SamplerDesc {
                    name: name.to_owned(),
                    filter_mode,
                    clamp_mode,
                })
            }
            _ => Err(Error::InvalidSamplerDescriptor(sampler.into())),
        }
    }
}

/// Strips optional `//` comment prefix on a pragma line so WGSL files can write `//#pragma ...`
/// or `#pragma ...` identically.
fn pragma_line_body(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.starts_with("#pragma") {
        Some(trimmed)
    } else if let Some(after_slash) = trimmed.strip_prefix("//") {
        let after = after_slash.trim_start();
        if after.starts_with("#pragma") {
            Some(after)
        } else {
            None
        }
    } else {
        None
    }
}

/// Strips `#pragma` lines into `// ...` comments while preserving exact 1-based line numbers.
pub fn strip_pragmas(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    for (idx, line) in source.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("#pragma") {
            out.push_str("//");
            out.push_str(line);
        } else {
            out.push_str(line);
        }
    }
    out
}

pub fn detect_language(source: &str, doc: &Document, hint: Option<ShaderLanguage>) -> ShaderLanguage {
    if let Some(lang) = doc.language {
        return lang;
    }
    if let Some(lang) = hint {
        return lang;
    }
    let stripped = strip_pragmas(source);
    if stripped.contains("@fragment")
        || stripped.contains("@compute")
        || stripped.contains("var<uniform>")
        || stripped.contains("var<immediate>")
    {
        ShaderLanguage::Wgsl
    } else {
        ShaderLanguage::Glsl
    }
}

pub fn parse_document(input: &str) -> Result<Document, Error> {
    let mut desc = Document::default();

    let mut stage = input
        .lines()
        .filter_map(pragma_line_body)
        .filter_map(|line| line.strip_prefix("#pragma stage"));

    if let Some(rest) = stage.next() {
        let (_, list) = parse_qualifier_list(rest).map_err(|e| display_err(rest, e))?;
        match list.as_slice() {
            [(QVal::Id(id) | QVal::String(id), None), ..] => {
                match id.as_str() {
                    "fragment" => desc.stage = ShaderStage::Fragment,
                    "compute" => desc.stage = ShaderStage::Compute,
                    _ => return Err(Error::StageSpecifier(rest.to_owned())),
                }
                if stage.next().is_some() {
                    return Err(Error::StageSpecifier(rest.to_owned()));
                }
            }
            _ => return Err(Error::StageSpecifier(rest.to_owned())),
        }
    }

    let mut language = input
        .lines()
        .filter_map(pragma_line_body)
        .filter_map(|line| line.strip_prefix("#pragma language"));

    if let Some(rest) = language.next() {
        let (_, list) = parse_qualifier_list(rest).map_err(|e| display_err(rest, e))?;
        match list.as_slice() {
            [(QVal::Id(id) | QVal::String(id), None), ..] => {
                match id.to_ascii_lowercase().as_str() {
                    "glsl" => desc.language = Some(ShaderLanguage::Glsl),
                    "wgsl" => desc.language = Some(ShaderLanguage::Wgsl),
                    _ => return Err(Error::LanguageSpecifier(rest.to_owned())),
                }
                if language.next().is_some() {
                    return Err(Error::LanguageSpecifier(rest.to_owned()));
                }
            }
            _ => return Err(Error::LanguageSpecifier(rest.to_owned())),
        }
    }

    let mut utility_block = input
        .lines()
        .filter_map(pragma_line_body)
        .filter_map(|line| line.strip_prefix("#pragma utility_block"));

    if let Some(rest) = utility_block.next() {
        let (_, list) = parse_qualifier_list(rest).map_err(|e| display_err(rest, e))?;
        match list.as_slice() {
            [(QVal::Id(id) | QVal::String(id), None), ..] => {
                if utility_block.next().is_none() {
                    desc.utility_block_name = Some(id.clone());
                } else {
                    return Err(Error::MultipleUtilityBlocks);
                }
            }
            _ => return Err(Error::MalformedUtilityBlock(rest.to_owned())),
        }
    }

    for line in input.lines().filter_map(pragma_line_body) {
        if let Some(pass) = line.strip_prefix("#pragma pass") {
            desc.passes.push(pass.parse()?);
        } else if let Some(buffer) = line.strip_prefix("#pragma buffer") {
            desc.buffers.push(buffer.parse()?);
        } else if let Some(target) = line.strip_prefix("#pragma target") {
            desc.targets.push(target.parse()?);
        } else if let Some(relay) = line.strip_prefix("#pragma relay") {
            desc.relays.push(relay.parse()?);
        } else if let Some(sampler) = line.strip_prefix("#pragma sampler") {
            desc.samplers.push(sampler.parse()?);
        } else if let Some(input_str) = line.strip_prefix("#pragma input") {
            let InputEntry(name, entry, show_if) = input_str.parse()?;
            if let Some(cond) = show_if {
                desc.input_visibility.insert(name.clone(), cond);
            }
            desc.inputs.insert(name, entry);
        }
    }

    desc.passes.sort_by_key(|pass| pass.index);

    Ok(desc)
}

pub fn seek<I: TryFrom<QVal, Error = Error>>(
    slice: &[(QVal, Option<QVal>)],
    id: &str,
) -> Option<Result<I, Error>> {
    for (key, val) in slice {
        let QVal::Id(identifier) = key else {
            continue;
        };

        if identifier != id {
            continue;
        }

        if let Some(value) = val {
            return Some(I::try_from(value.clone()));
        } else {
            return None;
        }
    }
    None
}

fn create_buffer(name: &str, slice: &[(QVal, Option<QVal>)]) -> Result<Buffer, Error> {
    let length = seek::<u32>(slice, "length")
        .transpose()?
        .ok_or(Error::MissingBufferLength)?;

    let persistent = slice
        .iter()
        .any(|(q, _)| matches!(q, QVal::Id(id) if id == "persistent"));

    Ok(Buffer {
        _name: name.to_owned(),
        persistent,
        length,
    })
}

fn create_relay(
    name: &str,
    target: &str,
    slice: &[(QVal, Option<QVal>)],
) -> Result<Relay, Error> {
    Ok(Relay {
        name: name.to_owned(),
        target: target.to_owned(),
        height: seek::<u32>(slice, "height").transpose()?,
        width: seek::<u32>(slice, "width").transpose()?,
        persistent: slice
            .iter()
            .any(|(q, _)| matches!(q, QVal::Id(id) if id == "persistent")),
    })
}

fn create_target(name: &str, slice: &[(QVal, Option<QVal>)]) -> Result<Target, Error> {
    Ok(Target {
        name: name.to_owned(),
        height: seek::<u32>(slice, "height").transpose()?,
        width: seek::<u32>(slice, "width").transpose()?,
        persistent: slice
            .iter()
            .any(|(q, _)| matches!(q, QVal::Id(id) if id == "persistent")),
    })
}

fn create_pass(slice: &[(QVal, Option<QVal>)], index: usize) -> Result<RenderPass, Error> {
    Ok(RenderPass {
        index,
        height: seek::<u32>(slice, "height").transpose()?,
        width: seek::<u32>(slice, "width").transpose()?,
        target_texture: seek::<String>(slice, "target").transpose()?,
        persistent: slice
            .iter()
            .any(|(q, _)| matches!(q, QVal::Id(id) if id == "persistent")),
    })
}

fn create_input<I: TryFrom<QVal, Error = Error>, T: FromRanges<I>>(
    slice: &[(QVal, Option<QVal>)],
) -> Result<(String, T), String> {
    let mut name: Option<String> = None;
    let mut min: Option<I> = None;
    let mut max: Option<I> = None;
    let mut default: Option<I> = None;

    for (key, val) in slice {
        let QVal::Id(identifier) = key else { continue };
        let Some(val) = val.as_ref() else { continue };

        match identifier.as_str() {
            "min" => min = Some(I::try_from(val.clone()).map_err(|e| format!("{e}"))?),
            "max" => max = Some(I::try_from(val.clone()).map_err(|e| format!("{e}"))?),
            "default" => default = Some(I::try_from(val.clone()).map_err(|e| format!("{e}"))?),
            "name" => match val {
                QVal::Id(name_id) | QVal::String(name_id) => {
                    name = Some(name_id.clone());
                }
                _ => return Err("Name should be a string or identifier".to_string()),
            },
            _ => {}
        }
    }

    match name {
        Some(name_value) => Ok((name_value, T::from_ranges(min, max, default))),
        None => Err("name field not found".to_string()),
    }
}

pub trait FromRanges<I> {
    fn from_ranges(min: Option<I>, max: Option<I>, default: Option<I>) -> Self;
}

impl TryFrom<QVal> for () {
    type Error = Error;
    fn try_from(_: QVal) -> Result<Self, Self::Error> {
        Ok(())
    }
}

impl TryFrom<QVal> for ShaderBool {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::Id(id) | QVal::String(id) = value {
            match id.as_str() {
                "false" => Ok(ShaderBool::False),
                "true" => Ok(ShaderBool::True),
                _ => Err(Error::UnexpectedType(format!(
                    "expected `true` or `false`, found `{id}`"
                ))),
            }
        } else {
            Err(Error::UnexpectedType("Expected type bool".to_string()))
        }
    }
}

impl TryFrom<QVal> for Vec<String> {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::StringList(v) = value {
            Ok(v)
        } else {
            Err(Error::UnexpectedType(
                "Expected list of strings".to_string(),
            ))
        }
    }
}

impl TryFrom<QVal> for String {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::Id(s) | QVal::String(s) = value {
            Ok(s)
        } else {
            Err(Error::UnexpectedType("Expected type String".to_string()))
        }
    }
}

impl TryFrom<QVal> for Vec<i32> {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::List(v) = value {
            Ok(v.into_iter().map(|f| f as i32).collect())
        } else {
            Err(Error::UnexpectedType("Expected list of ints".to_string()))
        }
    }
}

impl TryFrom<QVal> for u32 {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::Num(num) = value {
            Ok(f32::abs(num) as u32)
        } else {
            Err(Error::UnexpectedType("Expected type u32".to_string()))
        }
    }
}

impl TryFrom<QVal> for i32 {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::Num(num) = value {
            Ok(num as i32)
        } else {
            Err(Error::UnexpectedType("Expected type i32".to_string()))
        }
    }
}

impl TryFrom<QVal> for f32 {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::Num(num) = value {
            Ok(num)
        } else {
            Err(Error::UnexpectedType("Expected type f32".to_string()))
        }
    }
}

impl TryFrom<QVal> for [f32; 2] {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::List(list) = value {
            if list.len() == 2 {
                Ok([list[0], list[1]])
            } else {
                Err(Error::UnexpectedType(
                    "Wrong number of elements in point list".to_string(),
                ))
            }
        } else {
            Err(Error::UnexpectedType(
                "Expected type Point ([f32; 2])".to_string(),
            ))
        }
    }
}

impl TryFrom<QVal> for [f32; 4] {
    type Error = Error;

    fn try_from(value: QVal) -> Result<Self, Self::Error> {
        if let QVal::List(list) = value {
            if list.len() == 4 {
                Ok([list[0], list[1], list[2], list[3]])
            } else {
                Err(Error::UnexpectedType(
                    "Wrong number of elements in color list".to_string(),
                ))
            }
        } else {
            Err(Error::UnexpectedType(
                "Expected type Color ([f32; 4])".to_string(),
            ))
        }
    }
}

pub type IResult<I, O, E = VerboseError<I>> = NomResult<I, O, E>;

fn display_err(input: &str, e: nom::Err<VerboseError<&str>>) -> Error {
    let out = match e {
        nom::Err::Incomplete(_) => format!("pragma incomplete: {input}"),
        nom::Err::Error(e) | nom::Err::Failure(e) => convert_error(input, e),
    };
    Error::Parsing(out)
}

fn parse_qualifier_list(input: &str) -> IResult<&str, Vec<(QVal, Option<QVal>)>> {
    delimited(
        delimited(multispace0, char('('), multispace0),
        separated_list0(
            delimited(multispace0, char(','), multispace0),
            parse_qualifier,
        ),
        delimited(multispace0, char(')'), multispace0),
    )(input)
}

fn parse_identifier(input: &str) -> IResult<&str, QVal> {
    map(
        recognize(pair(
            alt((alpha1, tag("_"))),
            many0_count(alt((alphanumeric1, tag("_")))),
        )),
        |s: &str| QVal::Id(s.to_string()),
    )(input)
}

fn parse_floating_point(input: &str) -> IResult<&str, QVal> {
    map(float, QVal::Num)(input)
}

fn parse_quoted_string_inner(input: &str) -> IResult<&str, String> {
    let double_esc = escaped(none_of("\\\""), '\\', tag("\""));
    let double = delimited(tag("\""), alt((double_esc, tag(""))), tag("\""));

    let single_esc = escaped(none_of("\\'"), '\\', tag("'"));
    let single = delimited(tag("'"), alt((single_esc, tag(""))), tag("'"));

    let (rest, inner) = alt((double, single))(input)?;
    Ok((rest, inner.to_owned()))
}

fn parse_quoted_string(input: &str) -> IResult<&str, QVal> {
    let res = parse_quoted_string_inner(input)?;
    Ok((res.0, QVal::String(res.1)))
}

fn parse_string_list(input: &str) -> IResult<&str, QVal> {
    delimited(
        char('['),
        map(
            separated_list0(char(','), preceded(space0, parse_quoted_string_inner)),
            QVal::StringList,
        ),
        char(']'),
    )(input)
}

fn parse_list(input: &str) -> IResult<&str, QVal> {
    delimited(
        char('['),
        map(
            separated_list0(char(','), preceded(space0, float)),
            QVal::List,
        ),
        char(']'),
    )(input)
}

fn parse_value(input: &str) -> IResult<&str, QVal> {
    alt((
        parse_floating_point,
        parse_quoted_string,
        parse_identifier,
        parse_list,
        parse_string_list,
    ))(input)
}

fn parse_key_name(input: &str) -> IResult<&str, QVal> {
    map(
        alt((parse_identifier, parse_quoted_string)),
        |out| match out {
            QVal::Id(id) | QVal::String(id) => QVal::Id(id),
            _ => unreachable!(),
        },
    )(input)
}

fn parse_key_value(input: &str) -> IResult<&str, (QVal, Option<QVal>)> {
    separated_pair(
        parse_identifier,
        tuple((multispace0, char('='), multispace0)),
        parse_value,
    )(input)
    .map(|(rest, (key, value))| (rest, (key, Some(value))))
}

fn parse_qualifier(input: &str) -> IResult<&str, (QVal, Option<QVal>)> {
    alt((
        parse_key_value,
        map(parse_key_name, |s| (s, None)),
        map(parse_floating_point, |s| (s, None)),
    ))(input)
}
