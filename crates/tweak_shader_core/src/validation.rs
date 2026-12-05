use crate::input_type::InputType;
use crate::uniforms::{Error, GlobalData};
use bytemuck::offset_of;
use wgpu::naga::{self, ScalarKind, TypeInner};

impl GlobalData {
    pub fn validate(it: impl Iterator<Item = (TypeInner, usize)>) -> Result<(), Error> {
        let f32_ty = TypeInner::Scalar(naga::Scalar {
            width: 4,
            kind: ScalarKind::Float,
        });
        let u32_ty = TypeInner::Scalar(naga::Scalar {
            width: 4,
            kind: ScalarKind::Uint,
        });
        let vec4_ty = TypeInner::Vector {
            scalar: naga::Scalar {
                kind: ScalarKind::Float,
                width: 4,
            },
            size: naga::VectorSize::Quad,
        };
        let vec3_ty = TypeInner::Vector {
            scalar: naga::Scalar {
                kind: ScalarKind::Float,
                width: 4,
            },
            size: naga::VectorSize::Tri,
        };

        let expected = [
            (f32_ty.clone(), offset_of!(GlobalData, time)),
            (f32_ty.clone(), offset_of!(GlobalData, time_delta)),
            (f32_ty, offset_of!(GlobalData, frame_rate)),
            (u32_ty.clone(), offset_of!(GlobalData, frame)),
            (vec4_ty.clone(), offset_of!(GlobalData, mouse)),
            (vec4_ty, offset_of!(GlobalData, date)),
            (vec3_ty, offset_of!(GlobalData, resolution)),
            (u32_ty, offset_of!(GlobalData, pass_index)),
        ];

        let actual: Vec<_> = it.collect();
        if actual.len() == expected.len() && expected.iter().zip(actual.iter()).all(|(a, b)| a == b)
        {
            Ok(())
        } else {
            Err(Error::UtilityBlockType)
        }
    }
}

impl InputType {
    pub(crate) fn validate(&self, reflection: &TypeInner) -> Result<(), Error> {
        match (self, reflection) {
            (
                InputType::Float(_) | InputType::AudioBand(_),
                TypeInner::Scalar(naga::Scalar {
                    kind: ScalarKind::Float,
                    width: 4,
                }),
            ) => Ok(()),
            (
                InputType::Int(_, _),
                TypeInner::Scalar(naga::Scalar {
                    kind: ScalarKind::Sint,
                    width: 4,
                }),
            ) => Ok(()),
            (
                InputType::Point(_),
                TypeInner::Vector {
                    scalar:
                        naga::Scalar {
                            kind: ScalarKind::Float,
                            width: 4,
                        },
                    size: naga::VectorSize::Bi,
                },
            ) => Ok(()),
            (
                InputType::Bool(_),
                TypeInner::Scalar(naga::Scalar {
                    kind: ScalarKind::Sint,
                    width: 4,
                }),
            )
            | (
                InputType::Bool(_),
                TypeInner::Scalar(naga::Scalar {
                    kind: ScalarKind::Uint,
                    width: 4,
                }),
            ) => Ok(()),
            (
                InputType::Color(_),
                TypeInner::Vector {
                    scalar:
                        naga::Scalar {
                            kind: ScalarKind::Float,
                            width: 4,
                        },
                    size: naga::VectorSize::Quad,
                },
            ) => Ok(()),
            (user_pragma, naga_ty) => Err(Error::InputTypeErr(
                format!("{user_pragma}"),
                format!("{naga_ty:?}"),
            )),
        }
    }
}
