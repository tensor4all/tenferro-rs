//! The core operation registry: one `api_ops!` invocation, the single source of
//! the public core grammar (#2552 §7.2).
//!
//! The concrete layer is generated (`CoreOps`). The traced layer (`TracedTensor`
//! inherent methods) and the eager layer (`EagerSession` inherent methods) stay
//! inherent and are described here, including the per-layer differences of the
//! operation sets. Generated with `/tmp/2552-s6/gen_core.py` for S6 and edited
//! by hand from then on.

use tenferro_extension_macros::api_ops;

api_ops! {
    family: core;
    destination_policy;

    layer concrete {
        trait_doc: "Core tensor operations on anything that implements `AsView`: owned and borrowed tensors, typed tensors and strided views. Results are `Tensor`s for erased inputs and typed tensors for typed inputs. Axes are signed (`-1` is the last axis); the engine is always the last argument.";
        trait_def: pub trait CoreOps: tenferro_tensor::AsView;
        impl_def: impl<X: tenferro_tensor::AsView + ?Sized> CoreOps for X;
        method_where: [Self::Repr: crate::CoreRepr];
        receiver: self;
        tensor_arg: &impl tenferro_tensor::AsView<Repr = Self::Repr>;
        exec: &mut dyn tenferro_tensor::Engine;
        dest: tenferro_tensor::Dest<<Self::Repr as tenferro_tensor::Repr>::Write<'_>>;
        result: tenferro_tensor::Result;
        types {
            V = <Self::Repr as tenferro_tensor::Repr>::Value,
            R = <Self::Repr as crate::CoreRepr>::Real,
            B = <Self::Repr as crate::CoreRepr>::Bool
        }
        forward: crate::api::concrete;
        extra_decls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token);
        }
        extra_impls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token) {}
        }
    }
    layer traced { describe_only; }
    layer eager { describe_only; }

    op exp {
        summary: "Elementwise exponential.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `exp_into` validates the overwrite destination before any provider work, runs the allocating `exp` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.exp(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op neg {
        summary: "Elementwise negation.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `neg_into` writes the result into the destination's storage.";
        errors: [Validation, Unsupported];
        omissions: ["traced: only `neg`; `neg_into` exists on the concrete and eager layers (eager: `EagerSession::neg_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.neg(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op sign {
        summary: "Elementwise sign.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sign_into` validates the overwrite destination before any provider work, runs the allocating `sign` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.sign(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op conj {
        summary: "Elementwise complex conjugate (identity on real dtypes).";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `conj_into` writes the result into the destination's storage.";
        errors: [Validation, Unsupported];
        omissions: ["traced: only `conj`; `conj_into` exists on the concrete and eager layers (eager: `EagerSession::conj_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.conj(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op log {
        summary: "Elementwise natural logarithm.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `log_into` validates the overwrite destination before any provider work, runs the allocating `log` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.log(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op expm1 {
        summary: "Elementwise `exp(x) - 1`.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `expm1_into` validates the overwrite destination before any provider work, runs the allocating `expm1` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.expm1(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op log1p {
        summary: "Elementwise `log(1 + x)`.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `log1p_into` validates the overwrite destination before any provider work, runs the allocating `log1p` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.log1p(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op erf {
        summary: "Elementwise error function.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `erf_into` validates the overwrite destination before any provider work, runs the allocating `erf` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.erf(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op erfc {
        summary: "Elementwise complementary error function.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `erfc_into` validates the overwrite destination before any provider work, runs the allocating `erfc` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::erfc(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64, 1.0, -1.0, 2.0])?;
let y = a.erfc(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op sin {
        summary: "Elementwise sine.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sin_into` validates the overwrite destination before any provider work, runs the allocating `sin` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.sin(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op cos {
        summary: "Elementwise cosine.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `cos_into` validates the overwrite destination before any provider work, runs the allocating `cos` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.cos(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op tanh {
        summary: "Elementwise hyperbolic tangent.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `tanh_into` validates the overwrite destination before any provider work, runs the allocating `tanh` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.tanh(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op sqrt {
        summary: "Elementwise square root.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sqrt_into` validates the overwrite destination before any provider work, runs the allocating `sqrt` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.sqrt(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op rsqrt {
        summary: "Elementwise reciprocal square root.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `rsqrt_into` validates the overwrite destination before any provider work, runs the allocating `rsqrt` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.rsqrt(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op abs {
        summary: "Elementwise absolute value; complex inputs return their modulus.";
        operands: (a);
        options: none;
        output: R;
        dest: tenferro_tensor::Dest<<<Self::Repr as crate::CoreRepr>::RealRepr as tenferro_tensor::Repr>::Write<'_>>;
        dtypes: "Any numeric dtype; complex inputs return the real dtype of the same precision.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `abs_into` validates the overwrite destination shape, placement, overlap and the real result dtype (complex inputs produce their real component type) before any provider work, runs the allocating `abs` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the result is rejected before writing. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.abs(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op sigmoid {
        summary: "Logistic sigmoid.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `sigmoid_into` validates the overwrite destination before any provider work, runs the allocating `sigmoid` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.sigmoid(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op silu {
        summary: "SiLU (`x * sigmoid(x)`).";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `silu_into` validates the overwrite destination before any provider work, runs the allocating `silu` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.silu(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op softplus {
        summary: "Softplus `log(1 + exp(x))`.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `softplus_into` validates the overwrite destination before any provider work, runs the allocating `softplus` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.softplus(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op gelu {
        summary: "GELU with the exact error function.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `gelu_into` validates the overwrite destination before any provider work, runs the allocating `gelu` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.gelu(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op gelu_tanh {
        summary: "GELU with the tanh approximation.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `gelu_tanh_into` validates the overwrite destination before any provider work, runs the allocating `gelu_tanh` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.gelu_tanh(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op mul {
        summary: "Elementwise product with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `mul_into` writes the result into the destination's storage.";
        errors: [Validation, Unsupported];
        omissions: ["traced: only `mul`; `mul_into` exists on the concrete and eager layers (eager: `EagerSession::mul_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.mul(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op sub {
        summary: "Elementwise difference with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sub_into` writes the result into the destination's storage.";
        errors: [Validation, Unsupported];
        omissions: ["traced: only `sub`; `sub_into` exists on the concrete and eager layers (eager: `EagerSession::sub_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.sub(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op div {
        summary: "Elementwise quotient with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `div_into` writes the result into the destination's storage. An integer division by zero is a numerical failure; `div_into` may report it after writing, which leaves the destination contents unspecified.";
        errors: [Validation, Unsupported, NumericalFailure];
        omissions: ["traced: only `div`; `div_into` exists on the concrete and eager layers (eager: `EagerSession::div_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.div(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op rem {
        summary: "Elementwise remainder with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `rem_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `rem` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.rem(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op pow {
        summary: "Elementwise power with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `pow_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `pow` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.pow(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op xlogy {
        summary: "Elementwise x * log(y) with xlogy(0, y) = 0 for non-NaN y, with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a real float dtype (f32 or f64); the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `xlogy_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `xlogy` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::xlogy(&self, &tenferro_runtime::traced::TracedTensor) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64, 2.0, 3.0, 4.0])?;
let b = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64, 1.0, 2.0, 3.0])?;
let y = a.xlogy(&b, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op maximum {
        summary: "Elementwise maximum with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `maximum_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `maximum` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.maximum(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op minimum {
        summary: "Elementwise minimum with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `minimum_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `minimum` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.minimum(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op add {
        summary: "Elementwise sum with broadcasting.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a numeric dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `add_into` writes the result into the destination's storage.";
        errors: [Validation, Unsupported];
        omissions: ["traced: only `add`; `add_into` exists on the concrete and eager layers (eager: `EagerSession::add_into` writes a caller-owned `Tensor` destination and rejects tracked operands)"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.add(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op matmul {
        summary: "Matrix product of two rank-2 operands; use `dot_general` for batched products.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Both operands share a floating-point or complex dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite, accumulate, scaled];
        target_into: [overwrite, accumulate, scaled];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `matmul_into` validates the rank-2 shape helper (`matmul_config_for_shapes`), shared operand/destination dtype, `Dest` scalar dtypes, and non-overlapping destination storage, then dispatches through `Engine::dot_general_read_into_accum` with `Dest::Overwrite`, `Dest::Accumulate`, or `Dest::Scaled` semantics (`Overwrite` and `beta == 0` never read previous destination values; validation and unsupported errors occur before writes). On CUDA an owned destination is written directly by cuTENSOR; a strided or offset destination view computes in a same-device compact scratch and is copied once, and host, foreign, read-only, over-rank or unsupported-dtype destinations are refused before staging or writing.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `matmul`; `matmul_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.matmul(&a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);

let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.matmul_into(&a, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
a.matmul_into(&a, &mut engine, Dest::scaled(&mut out, 0.5_f64, 1.0_f64))?;
assert_eq!(out.shape(), &[2, 2]);
assert_eq!(out.as_slice::<f64>()?, &[10.5, 15.0, 22.5, 33.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op compare {
        summary: "Elementwise comparison with broadcasting; returns a `bool` tensor.";
        operands: (a, b, dir: tenferro_tensor::CompareDir);
        options: none;
        output: B;
        dest: tenferro_tensor::Dest<<<Self::Repr as crate::CoreRepr>::BoolRepr as tenferro_tensor::Repr>::Write<'_>>;
        dtypes: "Both operands share a dtype; the result is `bool`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `compare_into` validates the overwrite destination shape, placement, overlap and the `Bool` result dtype before any provider work, runs the allocating `compare` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the `Bool` result is rejected before writing. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{CompareDir, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.compare(&a, CompareDir::Eq, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op clamp {
        summary: "Elementwise clamp to `[lower, upper]` with broadcasting.";
        operands: (a, lower, upper);
        options: none;
        output: V;
        dtypes: "All operands share a real dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `clamp_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `clamp` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.clamp(&a, &a, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op where_select {
        summary: "Elementwise selection: `on_true` where the receiver is true, `on_false` elsewhere, with broadcasting. The receiver is the `bool` condition; a typed receiver must be `TypedTensor<bool>`.";
        generics: <Y: crate::SelectOperand<Self::Repr> + ?Sized>;
        operands: (condition, on_true: &Y, on_false: &impl tenferro_tensor::AsView<Repr = Y::Repr>);
        options: none;
        output: <Y::Repr as tenferro_tensor::Repr>::Value;
        dest: tenferro_tensor::Dest<<Y::Repr as tenferro_tensor::Repr>::Write<'_>>;
        dtypes: "Receiver `bool`; the branches share a dtype, which is the result dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `where_select_into` validates the overwrite destination shape, placement, overlap and the selected branch dtype before any provider work, runs the allocating `where_select` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the selected branch result is rejected before writing. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::TypedTensor;

let mut engine = CpuEngine::serial();
let c = TypedTensor::<bool>::from_vec_col_major(vec![2], vec![true, false])?;
let x = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
let y = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![3.0, 4.0])?;
let z = c.where_select(&x, &y, &mut engine)?;
assert_eq!(z.host_data()?, &[1.0, 4.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op dot_general {
        summary: "General contraction with batch dimensions (`DotGeneralConfig`); `DotGeneralOptions` conjugates an operand.";
        operands: (a, b, config: tenferro_tensor::DotGeneralConfig);
        options: tenferro_tensor::DotGeneralOptions;
        output: V;
        dtypes: "Both operands share a floating-point or complex dtype; the result has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite, accumulate, scaled];
        target_into: [overwrite, accumulate, scaled];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dot_general_into` validates shared operand/destination dtype, `Dest` scalar dtypes, and non-overlapping destination storage, maps `DotGeneralOptions` conjugation and `Dest` through `Dest::into_accumulation`, and dispatches through `Engine::dot_general_read_into_accum` (`Overwrite` and `beta == 0` never read previous destination values; validation and unsupported errors occur before writes). On CUDA an owned destination is written directly by cuTENSOR; a strided or offset destination view computes in a same-device compact scratch and is copied once, and host, foreign, read-only, over-rank or unsupported-dtype destinations are refused before staging or writing.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced: no `dot_general_with`; conjugate an operand with `conj()` first",
            "traced and eager: no `dot_general_into`; `dot_general_into` exists on the concrete layer only"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Conj, Dest, DotGeneralConfig, DotGeneralOptions, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let cfg = DotGeneralConfig {
    lhs_contracting_dims: [1usize].into_iter().collect(),
    rhs_contracting_dims: [0usize].into_iter().collect(),
    lhs_batch_dims: Default::default(),
    rhs_batch_dims: Default::default(),
};
let y = a.dot_general(&a, cfg.clone(), &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);

let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
a.dot_general_into(
    &a,
    cfg,
    &DotGeneralOptions::default().lhs(Conj::No),
    &mut engine,
    Dest::accumulate(&mut out),
)?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_sum {
        summary: "Sum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_sum_into` normalizes the signed axes with the same rules as `reduce_sum`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_sum(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_max {
        summary: "Maximum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_max_into` normalizes the signed axes with the same rules as `reduce_max`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_max(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_min {
        summary: "Minimum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_min_into` normalizes the signed axes with the same rules as `reduce_min`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_min(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_prod {
        summary: "Product over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_prod_into` normalizes the signed axes with the same rules as `reduce_prod`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_prod(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_sum_squares {
        summary: "Sum of squared magnitudes over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_sum_squares_into` normalizes the signed axes with the same rules as `reduce_sum_squares`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_sum_squares(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_mean {
        summary: "Mean over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `reduce_mean_into` normalizes the signed axes with the same rules as `reduce_mean`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_mean(Some(&[-1]), &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reshape {
        summary: "Reshape to `shape` in column-major element order.";
        operands: (a, shape: &[usize]);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: conditional_view;
        destructive_aliasing: forbidden;
        into_rationale: "Conditional view transform: no destination spelling; concrete returns an owned copy, eager shares a retained view when the layout can express it and otherwise materializes, and traced `Reshape` folds/reuses a compact source only conditionally (#3359).";
        layout: "Concrete execution calls `Engine::reshape_read` and returns an owned compact result (a copy). Eager execution shares the retained container as a view when its layout can express the new shape and otherwise materializes through the engine. Traced execution records `Reshape`: the compiler folds it as an input view only from a compact engine result with no pending view, reads a standalone borrowed input as a view when the view form applies, relabels a last-use owned compact tensor in place, and otherwise materializes; a noncompact strided source materializes.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reshape(&[4], &mut engine)?;
assert_eq!(y.shape(), &[4]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op broadcast_in_dim {
        summary: "Broadcast to `shape`; `dims[i]` is the output axis of input axis `i` (an IR-level dimension map, unsigned like the `*Config` structs).";
        operands: (a, shape: &[usize], dims: &[usize]);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
        into_rationale: "View transform: no destination spelling; concrete returns an owned copy, eager shares a stride-0 retained view, and traced `BroadcastInDim` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359).";
        layout: "Concrete execution calls `Engine::broadcast_in_dim_read` and materializes an owned compact result (zero-stride reads, copied on output). Eager execution shares the retained container as a stride-0 view without copying. Traced execution records `BroadcastInDim`: the compiler folds it as a zero-stride metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.broadcast_in_dim(&[2, 2, 3], &[0, 1], &mut engine)?;
assert_eq!(y.shape(), &[2, 2, 3]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op transpose {
        summary: "Permute axes; `perm` is signed (`-1` is the last axis).";
        operands: (a, perm: &[isize]);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
        into_rationale: "View transform: no destination spelling; concrete returns an owned copy, eager shares a retained view, and traced `Transpose` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359).";
        layout: "Concrete execution calls `Engine::transpose_read` and returns an owned compact result. Eager execution shares the retained container as a view without copying. Traced execution records `Transpose`: the compiler folds it as a metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.transpose(&[1, 0], &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reverse {
        summary: "Reverse the order of elements along `axes` (signed).";
        operands: (a, axes: &[isize]);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: materializing;
        destructive_aliasing: forbidden;
        into_rationale: "Materializing transform: no destination spelling; concrete, eager and traced `Reverse` materialize an owned result because reverse has no metadata view form (#3359).";
        layout: "Concrete execution calls `Engine::reverse_read` and returns an owned compact result; eager execution runs the engine op and returns an owned result. Traced execution records `Reverse` as a materializing command; reverse is not in `InputView`, so it never folds to a metadata view.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reverse(&[-1], &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op tril {
        summary: "Lower triangle of the two leading axes relative to diagonal `k`.";
        operands: (a, k: i64);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `tril_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the mask through `tril_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `tril`; `tril_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.tril(0, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op triu {
        summary: "Upper triangle of the two leading axes relative to diagonal `k`.";
        operands: (a, k: i64);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `triu_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the mask through `triu_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `triu`; `triu_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.triu(0, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op extract_diag {
        summary: "Extract the diagonal of axes `axis_a` and `axis_b` (signed).";
        operands: (a, axis_a: isize, axis_b: isize);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. The extracted diagonal may be read as a view internally, but `extract_diag_into` writes independent destination storage: it validates the overwrite destination and rejects storage overlapping the input, computes the diagonal through `extract_diagonal_read`, and copies it with `copy_read_into` (one same-placement temporary); this is a materialize-and-copy route, not a direct write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `extract_diag`; `extract_diag_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.extract_diag(0, 1, &mut engine)?;
assert_eq!(y.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op embed_diag {
        summary: "Embed axis `axis_a` of the receiver as the diagonal of a new axis pair; `axis_b` (signed, against the output rank) is the position of the inserted axis.";
        operands: (a, axis_a: isize, axis_b: isize);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `embed_diag_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the embedded diagonal including all structural zeros through `embed_diagonal_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `embed_diag`; `embed_diag_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.embed_diag(0, -1, &mut engine)?;
assert_eq!(y.shape(), &[2, 2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op slice {
        summary: "Static strided slice (`SliceConfig`).";
        operands: (a, config: tenferro_tensor::SliceConfig);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
        into_rationale: "View transform: no destination spelling; concrete returns an owned copy, eager shares a retained view, and traced `Slice` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359).";
        layout: "Concrete execution calls `Engine::slice_read` and returns an owned compact result. Eager execution shares the retained container as a view without copying. Traced execution records `Slice`: the compiler folds it as a metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{SliceConfig, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.slice(SliceConfig { starts: vec![0, 0], limits: vec![1, 2], strides: vec![1, 1] }, &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op pad {
        summary: "Pad with edge and interior padding (`PadConfig`).";
        operands: (a, config: tenferro_tensor::PadConfig);
        options: none;
        output: V;
        dtypes: "Any numeric dtype the engine supports for the operation; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `pad_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes all padded regions (including nonzero edge and interior padding) through `pad_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `pad`; `pad_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{PadConfig, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.pad(PadConfig { edge_padding_low: vec![1, 0], edge_padding_high: vec![0, 0], interior_padding: vec![0, 0] }, &mut engine)?;
assert_eq!(y.shape(), &[3, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op gather {
        summary: "XLA-style gather (`GatherConfig`); `indices` is an integer tensor of any representation.";
        operands: (a, indices: &impl tenferro_tensor::AsView, config: tenferro_tensor::GatherConfig);
        options: none;
        output: V;
        dtypes: "Operand: any dtype; indices: an integer dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `gather_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (from the gather configuration and operand/index shapes), writable storage, placement and non-overlap with the operand and indices before the provider runs, computes the gather through `gather_read`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, dimension numbers and clamping of out-of-range index values; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `gather`; `gather_into` exists on the concrete layer only",
            "`gather_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_runtime::CoreOps;

// See the `gather` tests for a complete configuration.
fn _uses_gather<X: CoreOps>() {}"#;
    }
    op scatter {
        summary: "XLA-style scatter (`ScatterConfig`); `indices` and `updates` may have any representation.";
        operands: (a, indices: &impl tenferro_tensor::AsView, updates: &impl tenferro_tensor::AsView, config: tenferro_tensor::ScatterConfig);
        options: none;
        output: V;
        dtypes: "Operand and updates share a dtype; indices: an integer dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scatter_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, operand shape, writable storage, placement and non-overlap with the operand, indices and updates before the provider runs, computes the scatter through `scatter_read`, and copies the complete result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, dimension numbers, clamping of out-of-range indices and duplicate-index semantics; every untouched element equals the allocating result even when the destination initially holds garbage, and the additive scatter within the operation does not enable `Dest::Accumulate`. The base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `scatter`; `scatter_into` exists on the concrete layer only",
            "`scatter_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_runtime::CoreOps;

// See the `scatter` tests for a complete configuration.
fn _uses_scatter<X: CoreOps>() {}"#;
    }
    op dynamic_slice {
        summary: "Slice of `sizes` starting at the run-time `starts` (an integer vector).";
        operands: (a, starts: &impl tenferro_tensor::AsView, sizes: &[usize]);
        options: none;
        output: V;
        dtypes: "Operand: any dtype; starts: an integer dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dynamic_slice_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (`sizes`), writable storage, placement and non-overlap with the operand and starts before the provider runs, computes the slice through `dynamic_slice_read`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, range clamping and empty-selection behavior; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `dynamic_slice`; `dynamic_slice_into` exists on the concrete layer only",
            "`dynamic_slice_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let starts = Tensor::from_vec_col_major(vec![2], vec![1_i64, 0])?;
let y = a.dynamic_slice(&starts, &[1, 2], &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op dynamic_update_slice {
        summary: "Copy of the receiver with `update` written at the run-time `starts`.";
        operands: (a, update, starts: &impl tenferro_tensor::AsView);
        options: none;
        output: V;
        dtypes: "Operand and update share a dtype; starts: an integer dtype.";
        layers: [concrete];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dynamic_update_slice_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, operand shape, writable storage, placement and non-overlap with the operand, update and starts before the provider runs, computes the updated tensor through `dynamic_update_slice_read`, and copies the complete result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation and start clamping; every untouched element equals the allocating result even when the destination initially holds garbage, and the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: not available",
            "`dynamic_update_slice_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let u = Tensor::from_vec_col_major(vec![1, 2], vec![9.0_f64, 9.0])?;
let starts = Tensor::from_vec_col_major(vec![2], vec![1_i64, 0])?;
let y = a.dynamic_update_slice(&u, &starts, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op concatenate {
        summary: "Concatenate `inputs` along `axis` (signed). Called as `CoreOps::concatenate(&[&a, &b], axis, exec)`.";
        associated;
        operands: (inputs: &[&Self], axis: isize);
        options: none;
        output: V;
        dtypes: "All inputs share a dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `concatenate_into` is the associated concrete-layer materialize-and-copy route: it validates the overwrite destination against every input, concatenates along the signed axis through `concatenate_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates any input. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager: only `concatenate`; `concatenate_into` exists on the concrete layer only"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = Tensor::concatenate(&[&a, &a], -1, &mut engine)?;
assert_eq!(y.shape(), &[2, 4]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op convert {
        summary: "Checked dtype conversion along tenferro's promotion lattice. The result is a dtype-erased `Tensor` because its dtype is a run-time value.";
        operands: (a, to: tenferro_tensor::DType);
        options: none;
        output: tenferro_tensor::Tensor;
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>;
        dtypes: "Any source dtype the conversion supports; the result has dtype `to`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host. `convert_into` validates the overwrite destination against the input shape and the runtime-selected result dtype `to` through the erased write face before any provider work, runs the allocating `convert` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from `to` is rejected before writing. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{DType, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.convert(DType::C64, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op cast {
        summary: "Explicit, possibly lossy dtype projection. The result is a dtype-erased `Tensor` because its dtype is a run-time value.";
        operands: (a, to: tenferro_tensor::DType);
        options: none;
        output: tenferro_tensor::Tensor;
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>;
        dtypes: "Any source dtype the conversion supports; the result has dtype `to`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host. `cast_into` validates the overwrite destination against the input shape and the runtime-selected result dtype `to` through the erased write face before any provider work, runs the allocating `cast` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from `to` is rejected before writing. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{DType, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.cast(DType::F32, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op scale_real {
        summary: "Multiply by a real scalar.";
        operands: (a, factor: f64);
        options: none;
        output: V;
        dtypes: "f32, f64, Complex32 or Complex64; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scale_real_into` validates the overwrite mode and destination before any provider work, then converts the factor with the same rules as the allocating route. It runs the allocating `scale_real` route (scalar multiply on the same device, including engines that do not override `Engine::scale_read_into`) into one same-device result temporary and copies it through the engine's validated `copy_read_into` path; integer dtypes and the unsupported `Bool` case behave like the allocating route. It is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.scale_real(2.0, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op scale_complex {
        summary: "Multiply by a complex scalar.";
        operands: (a, factor: num_complex::Complex64);
        options: none;
        output: V;
        dtypes: "Complex32 or Complex64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scale_complex_into` validates the overwrite mode and destination before any provider work, then converts the complex factor (rejecting non-complex dtypes) with the same rules as the allocating route. It runs the allocating `scale_complex` route on the same device, including engines that do not override `Engine::scale_read_into`, into one same-device result temporary and copies it through the engine's validated `copy_read_into` path. It is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 0.0)])?;
let y = a.scale_complex(Complex64::new(0.0, 1.0), &mut engine)?;
assert_eq!(y.shape(), &[1]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op softmax {
        summary: "Softmax along `axis` (signed). `softmax_into` overwrites a destination.";
        operands: (a, axis: isize);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `softmax_into` calls the same provider route as `softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the input placement, and not overlap the input; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `softmax`; `softmax_into` exists on the concrete layer only",
            "`softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.softmax(-1, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.softmax_into(-1, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op log_softmax {
        summary: "Log-softmax along `axis` (signed). `log_softmax_into` overwrites a destination.";
        operands: (a, axis: isize);
        options: none;
        output: V;
        dtypes: "f32 or f64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `log_softmax_into` calls the same provider route as `log_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the input placement, and not overlap the input; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `log_softmax`; `log_softmax_into` exists on the concrete layer only",
            "`log_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.log_softmax(-1, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.log_softmax_into(-1, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op masked_softmax {
        summary: "Softmax along `axis` over the entries where `mask` is true. `masked_softmax_into` overwrites a destination.";
        operands: (a, mask: &impl tenferro_tensor::AsView, axis: isize);
        options: none;
        output: V;
        dtypes: "Input f32 or f64; mask `bool` of any representation.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `masked_softmax_into` calls the same provider route as `masked_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and mask, and not overlap either operand; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `masked_softmax`; `masked_softmax_into` exists on the concrete layer only",
            "`masked_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let m = Tensor::from_vec_col_major(vec![2, 2], vec![true, true, false, true])?;
let y = a.masked_softmax(&m, -1, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.masked_softmax_into(&m, -1, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op masked_log_softmax {
        summary: "Log-softmax along `axis` over the entries where `mask` is true. `masked_log_softmax_into` overwrites a destination.";
        operands: (a, mask: &impl tenferro_tensor::AsView, axis: isize);
        options: none;
        output: V;
        dtypes: "Input f32 or f64; mask `bool` of any representation.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `masked_log_softmax_into` calls the same provider route as `masked_log_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and mask, and not overlap either operand; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `masked_log_softmax`; `masked_log_softmax_into` exists on the concrete layer only",
            "`masked_log_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let m = Tensor::from_vec_col_major(vec![2, 2], vec![true, true, false, true])?;
let y = a.masked_log_softmax(&m, -1, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.masked_log_softmax_into(&m, -1, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op take_along_axis {
        summary: "Gather along `axis` (signed) with per-position integer `indices`.";
        operands: (a, indices: &impl tenferro_tensor::AsView, axis: isize);
        options: none;
        output: V;
        dtypes: "Input: any dtype; indices: an integer dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `take_along_axis_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (the operand shape with `indices.shape[axis]` along `axis`), writable storage, placement and non-overlap with the operand and indices before the provider runs, runs the same composite gather route as `take_along_axis`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, signed axis normalization and out-of-range index behavior; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `take_along_axis`; `take_along_axis_into` exists on the concrete layer only",
            "`take_along_axis_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let i = Tensor::from_vec_col_major(vec![2, 1], vec![1_i64, 0])?;
let y = a.take_along_axis(&i, -1, &mut engine)?;
assert_eq!(y.shape(), &[2, 1]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op layer_norm {
        summary: "Layer normalization over `axis` (signed) with optional affine `weight` and `bias`. `layer_norm_into` overwrites a destination.";
        operands: (a, axis: isize, weight: Option<&Self>, bias: Option<&Self>, eps: f64);
        options: none;
        output: V;
        dtypes: "f32 or f64; weight and bias share the input representation.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `layer_norm_into` calls the same provider route as `layer_norm` (the CPU fused `NormRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's row-statistic and reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and any supplied weight or bias, and not overlap them; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `layer_norm`; `layer_norm_into` exists on the concrete layer only",
            "`layer_norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.layer_norm(-1, None, None, 1e-5, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.layer_norm_into(-1, None, None, 1e-5, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op rms_norm {
        summary: "RMS normalization over `axis` (signed) with optional affine `weight` and `bias`. `rms_norm_into` overwrites a destination.";
        operands: (a, axis: isize, weight: Option<&Self>, bias: Option<&Self>, eps: f64);
        options: none;
        output: V;
        dtypes: "f32 or f64; weight and bias share the input representation.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `rms_norm_into` calls the same provider route as `rms_norm` (the CPU fused `NormRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's row-statistic and reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and any supplied weight or bias, and not overlap them; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.";
        errors: [Validation, Unsupported];
        omissions: [
            "traced and eager: only `rms_norm`; `rms_norm_into` exists on the concrete layer only",
            "`rms_norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.rms_norm(-1, None, None, 1e-5, &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.rms_norm_into(-1, None, None, 1e-5, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, y.as_slice::<f64>()?);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op select {
        summary: "Alias of `where_select` with the condition as the first argument.";
        operands: (condition, on_true, on_false);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced, eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced/eager alias of `where_select`; the concrete form is intentionally omitted (#3359).";
        layout: "Traced `TracedTensor::select` aliases `where_select` (recorded as `Select`); eager `EagerSession::select` aliases `where_select`. No concrete method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete: use `where_select`"];
    }
    op stack {
        summary: "Stack equally shaped tensors along a new signed axis.";
        operands: (inputs: &[&Self], axis: isize);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced, eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `reshape` and `concatenate` (#3359).";
        layout: "Traced `TracedTensor::stack` reshapes each input and records `Concatenate`; eager `EagerSession::stack` reshapes and concatenates on the session engine. No concrete method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete: not available; use `reshape` and `concatenate`"];
    }
    op index_select {
        summary: "Select positions along a signed axis.";
        operands: (a, axis: isize, positions: &[usize]);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced, eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `gather` (#3359).";
        layout: "Traced `TracedTensor::index_select` records `Gather` with a host-built index tensor; eager `EagerSession::index_select` calls `gather` on the session engine. No concrete method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete: not available; use `gather`"];
    }
    op slice_axis {
        summary: "Slice a range along a signed axis.";
        operands: (a, axis: isize, range: Range<usize>);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced, eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `slice` (#3359).";
        layout: "Traced `TracedTensor::slice_axis` lowers through the slice builder to `Slice`; eager `EagerSession::slice_axis` lowers through the slice builder to `slice`. No concrete method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete: not available; use `slice`"];
    }
    op take_axis {
        summary: "Take the listed positions along a signed axis.";
        operands: (a, axis: isize, indices: &[usize]);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced, eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `gather` (#3359).";
        layout: "Traced `TracedTensor::take_axis` aliases `index_select` (`Gather`); eager `EagerSession::take_axis` aliases `index_select`. No concrete method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete: not available; use `gather`"];
    }
    op take_rows {
        summary: "Take the listed rows of a matrix.";
        operands: (a, indices: &[usize]);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359).";
        layout: "Eager-only helper: `EagerSession::take_rows` forwards to `take_axis(axis 0)` -> `index_select` -> `gather`. No concrete or traced method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete and traced: not available"];
    }
    op take_cols {
        summary: "Take the listed columns of a matrix.";
        operands: (a, indices: &[usize]);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359).";
        layout: "Eager-only helper: `EagerSession::take_cols` forwards to `take_axis(axis 1)` -> `index_select` -> `gather`. No concrete or traced method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete and traced: not available"];
    }
    op take_block {
        summary: "Take a block given row and column positions.";
        operands: (a, rows: &[usize], cols: &[usize]);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359).";
        layout: "Eager-only helper: `EagerSession::take_block` composes `take_rows` and `take_cols` (`gather` twice). No concrete or traced method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete and traced: not available"];
    }
    op dynamic_truncate {
        summary: "Truncate a signed axis to a run-time size.";
        operands: (a, size, axis: isize);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced-only graph op; concrete and eager forms are intentionally omitted (#3359).";
        layout: "Traced-only graph op: `TracedTensor::dynamic_truncate` records `DynamicTruncate { axis }`. No concrete or eager method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete and eager: not available"];
    }
    op pad_to_match {
        summary: "Zero-pad a signed axis to the size of a reference tensor.";
        operands: (a, reference, axis: isize);
        options: none;
        output: V;
        dtypes: "See the method documentation.";
        layers: [traced];
        into: [];
        target_into: [];
        destination_class: non_concrete;
        destructive_aliasing: forbidden;
        into_rationale: "No concrete receiver: traced-only graph op; concrete and eager forms are intentionally omitted (#3359).";
        layout: "Traced-only graph op: `TracedTensor::pad_to_match` records `PadToMatch { axis }`. No concrete or eager method is registered.";
        errors: [Validation, Unsupported];
        omissions: ["concrete and eager: not available"];
    }
    op reduce_sum_keepdims {
        summary: "Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "As `reduce_sum`; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_sum_keepdims_into` normalizes the signed axes with the same rules as `reduce_sum_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::reduce_sum_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_sum_keepdims(Some(&[0]), &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[3.0, 7.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_mean_keepdims {
        summary: "Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with length 1.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "As `reduce_mean`; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_mean_keepdims_into` normalizes the signed axes with the same rules as `reduce_mean_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::reduce_mean_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_mean_keepdims(Some(&[0]), &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[1.5, 3.5]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_max_keepdims {
        summary: "Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "As `reduce_max`; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_max_keepdims_into` normalizes the signed axes with the same rules as `reduce_max_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::reduce_max_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_max_keepdims(Some(&[0]), &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[2.0, 4.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_min_keepdims {
        summary: "Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "As `reduce_min`; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_min_keepdims_into` normalizes the signed axes with the same rules as `reduce_min_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::reduce_min_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_min_keepdims(Some(&[0]), &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[1.0, 3.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op reduce_prod_keepdims {
        summary: "Product over `axes` (`None`: every axis), keeping each reduced axis with length 1.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: V;
        dtypes: "As `reduce_prod`; the result has the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_prod_keepdims_into` normalizes the signed axes with the same rules as `reduce_prod_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::reduce_prod_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.reduce_prod_keepdims(Some(&[0]), &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[2.0, 12.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op expand_dims {
        summary: "Insert axes of length 1 at the signed positions `axes` of the result.";
        operands: (a, axes: &[isize]);
        options: none;
        output: V;
        dtypes: "Any dtype the engine can reshape.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: conditional_view;
        destructive_aliasing: forbidden;
        into_rationale: "Conditional view transform: no destination spelling; composed from `reshape`, so concrete copies, eager shares a retained view only when the layout is expressible, and traced follows the conditional reshape route (#3359).";
        layout: "Composed from `reshape`: concrete execution calls the reshape path and returns an owned compact copy; eager execution shares a retained view when the retained layout can express the reshaped layout and otherwise materializes; traced execution builds `Reshape` and follows its conditional fold, borrowed-view and last-use in-place routes.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::expand_dims(&self, &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let y = a.expand_dims(&[0], &mut engine)?;
assert_eq!(y.shape(), &[1, 2]);
assert_eq!(y.as_slice::<f64>()?, &[1.0, 2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op squeeze {
        summary: "Remove the listed axes, each of which must have length 1.";
        operands: (a, axes: &[isize]);
        options: none;
        output: V;
        dtypes: "Any dtype the engine can reshape.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: conditional_view;
        destructive_aliasing: forbidden;
        into_rationale: "Conditional view transform: no destination spelling; composed from `reshape`, so concrete copies, eager shares a retained view only when the layout is expressible, and traced follows the conditional reshape route (#3359).";
        layout: "Composed from `reshape`: concrete execution calls the reshape path and returns an owned compact copy; eager execution shares a retained view when the retained layout can express the reshaped layout and otherwise materializes; traced execution builds `Reshape` and follows its conditional fold, borrowed-view and last-use in-place routes.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::squeeze(&self, &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?;
let y = a.squeeze(&[0], &mut engine)?;
assert_eq!(y.shape(), &[2]);
assert_eq!(y.as_slice::<f64>()?, &[1.0, 2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op moveaxis {
        summary: "Move the axes `source` to the positions `destination`, keeping the other axes in order.";
        operands: (a, source: &[isize], destination: &[isize]);
        options: none;
        output: V;
        dtypes: "Any dtype the engine can transpose.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: view_transform;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
        into_rationale: "View transform: no destination spelling; composed from `transpose`, so concrete copies, eager shares a retained view, and traced follows the metadata transpose view route and otherwise materializes (#3359).";
        layout: "Composed from `transpose`: concrete execution calls the transpose path and returns an owned compact copy; eager execution shares a retained view; traced execution builds `Transpose` and follows its metadata fold and borrowed-view routes, materializing otherwise.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::moveaxis(&self, &[isize], &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?;
let y = a.moveaxis(&[0], &[1], &mut engine)?;
assert_eq!(y.shape(), &[2, 1]);
assert_eq!(y.as_slice::<f64>()?, &[1.0, 2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op zeros_like {
        summary: "Zero-filled tensor with the shape and dtype of the receiver (`false` for `Bool`).";
        operands: (a);
        options: none;
        output: V;
        dtypes: "Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [overwrite];
        into_rationale: "Overwrite destination not yet implemented; remaining scope is the concrete `zeros_like_into` with the shared destination validation, tracked in #3349.";
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Reads only the receiver's shape and dtype metadata; elements are never read and nothing is read back to host. Allocates on the engine in use.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::zeros_like(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.zeros_like(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(y.as_slice::<f64>()?, &[0.0, 0.0, 0.0, 0.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }
    op ones_like {
        summary: "One-filled tensor with the shape and dtype of the receiver (`true` for `Bool`).";
        operands: (a);
        options: none;
        output: V;
        dtypes: "Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [overwrite];
        into_rationale: "Overwrite destination not yet implemented; remaining scope is the concrete `ones_like_into` with the shared destination validation, tracked in #3349.";
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Reads only the receiver's shape and dtype metadata; elements are never read and nothing is read back to host. Allocates on the engine in use.";
        errors: [Validation, Unsupported];
        omissions: [];
        signature traced: "pub fn tenferro_runtime::traced::TracedTensor::ones_like(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let y = a.ones_like(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(y.as_slice::<f64>()?, &[1.0, 1.0, 1.0, 1.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
    }

    exceptions {
        E04 {
            symbols: [
                "tenferro_runtime::TraceContext",
                "tenferro_runtime::GraphCompiler::compile",
                "tenferro_runtime::Runtime::prepare",
                "tenferro_runtime::Runtime::run",
                "tenferro_runtime::TraceContext::finish"
            ];
            scope: "trace, compile, prepare and run lifecycle";
            category: "lifecycle | builder";
            owner_module: "tenferro_runtime::{trace, graph, runtime}";
            reason: "program construction and execution are not tensor operations; their shapes are fixed by the runtime lifecycle tests";
            verification: "the runtime lifecycle tests; no automated signature gate (the former snapshot diff was removed in #2663)";
            exit_condition: "kept";
            status: retained;
        }
        E05 {
            symbols: [
                "tenferro_tensor::Tensor::shape",
                "tenferro_tensor::Tensor::dtype",
                "tenferro_tensor::TypedTensor::as_view",
                "tenferro_tensor::TypedTensorView::transpose_view",
                "tenferro_tensor::TypedTensorView::slice_view",
                "tenferro_runtime::TracedTensor::rank",
                "tenferro_runtime::TracedTensor::sym_size",
                "tenferro_runtime::TracedTensor::axis_sym_dim",
                "tenferro_runtime::TracedTensor::shape_of"
            ];
            scope: "descriptor-only operations and metadata queries";
            category: "metadata | view";
            owner_module: "tenferro_tensor, tenferro_runtime::traced";
            reason: "they never touch element data, so they take no engine and are not operations of the grammar";
            verification: "tenferro-runtime `metadata_queries_and_views_do_not_copy` (pointer identity)";
            exit_condition: "kept";
            status: retained;
        }
        E06 {
            symbols: [
                "tenferro_cpu::with_borrowed_cpu_engine",
                "tenferro_tensor::Dest::into_accumulation",
                "num_complex::Complex"
            ];
            scope: "approved external types and owner-scoped doc-hidden bridges";
            category: "bridge | external type";
            owner_module: "tenferro_cpu, tenferro_tensor::dest";
            reason: "the lane bridge lets tenferro-linalg reach the lane engine (#2552 S2b); into_accumulation maps a Dest to the backend accumulation descriptor (#2552 Q3); num_complex is the public complex scalar";
            verification: "listed symbol by symbol in api/allowlist.txt; the bridges are #[doc(hidden)]";
            exit_condition: "kept while the owners need the bridge";
            status: retained;
        }
        E09 {
            symbols: ["tenferro_linalg::Error"];
            scope: "domain errors of an operation-family crate";
            category: "error | domain";
            owner_module: "the owning family crates";
            reason: "a family crate reports its domain errors; the grammar's operations wrap them (concrete: tenferro_tensor::Error::Extension, traced/eager: tenferro_runtime::Error::Extension) as the `source()` of the layer error";
            verification: "the error-cause tests of each family";
            exit_condition: "kept";
            status: retained;
        }
        E10 {
            symbols: [
                "tenferro_tensor::Engine",
                "tenferro_tensor::TensorDot",
                "tenferro_tensor::TensorDot::dot_general_read_into_accum",
                "tenferro_tensor::Engine::axpby_read_into_accum",
                "tenferro_tensor::Engine::norm_read",
                "tenferro_tensor::Engine::scale_read_into",
                "tenferro_linalg::provider::LinalgBackend"
            ];
            scope: "backend and provider traits and their read/accumulate hooks";
            category: "provider contract | trait";
            owner_module: "tenferro_tensor::backend, tenferro_linalg::provider";
            reason: "a provider-facing contract, not the user grammar (#3017 decision (a)): the family provider traits live in a `provider` module and leave the crate root and the prelude, and a new hook name must be `op` + `_read` [`_into` [`_accum`]]; existing hooks outside that grammar (`svd_full`, `*_with_options`, ...) are grandfathered and listed by `--report`";
            verification: "the backend contract tests of each crate; scripts/check-api-added-names.py (hook grammar on added names, no provider trait but `Engine` in a prelude)";
            exit_condition: "kept";
            status: retained;
        }
        E16 {
            symbols: ["tenferro_ad::TracedTensorAdExt::checkpoint", "pub fn tenferro_runtime::traced::TracedTensor::checkpoint(&mut self, &mut tenferro_runtime::graph::compiler::GraphCompiler, &tenferro_runtime::runtime::machinery::handle::Runtime, &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine) -> tenferro_runtime::error::Result<()>"];
            scope: "checkpointing a traced tensor (`TracedTensor::checkpoint`, declared by `TracedTensorAdExt`): compile, prepare and run the recorded prefix now and keep its value";
            category: "lifecycle | traced method";
            owner_module: "tenferro_ad::traced";
            reason: "a traced-layer method that runs the graph, so it takes the compiler, the runtime and the execution engine; it is a lifecycle step (E04), not a tensor operation of the grammar, and has no registry row (#3017 evidence row 1)";
            verification: "tenferro-ad `tests/integration/checkpoint.rs`";
            exit_condition: "the checkpoint moves to the runtime lifecycle (prepare/run) or to an eager session method";
            status: retained;
        }
        E17 {
            symbols: [
                "tenferro_tensor::backend::index_select",
                "tenferro_tensor::backend::stack"
            ];
            scope: "provider-side free functions over an engine: `index_select(exec, ..)` and `stack(exec, ..)`";
            category: "provider helper | free function";
            owner_module: "tenferro_tensor::backend";
            reason: "helpers for backend and runtime implementors that take the engine first (the retired convention); the user spellings are `TracedTensor::index_select`/`stack` and the eager session methods (#3017 evidence row 2)";
            verification: "tenferro-tensor `src/tests/backend_default_read_tests.rs`";
            exit_condition: "made crate-private or moved behind the provider module when no other crate calls them";
            status: retained;
        }
        E18 {
            symbols: ["tenferro_cpu::CpuEngine::copy_into"];
            scope: "typed strided copy on the CPU engine";
            category: "engine method | copy";
            owner_module: "tenferro_cpu::engine";
            reason: "an `_into` without `Dest`: an engine-level typed view copy used by CPU kernels, not a tensor operation of the grammar (#3017 evidence row 3)";
            verification: "tenferro-cpu `src/tests/cpu_tests/managed_copy_boundaries.rs`";
            exit_condition: "renamed, or replaced by a `Dest` form, when the engine method surface is revised";
            status: retained;
        }
        E19 {
            symbols: [
                "tenferro_tensor::TensorElementwise",
                "tenferro_tensor::TensorAnalytic",
                "tenferro_tensor::TensorStructural",
                "tenferro_tensor::TensorReduction",
                "tenferro_tensor::TensorDot",
                "tenferro_tensor::SessionCachedDot",
                "tenferro_tensor::TensorIndexing",
                "tenferro_tensor::TensorViewCanonicalization",
                "tenferro_tensor::TensorFusion",
                "tenferro_tensor::TensorBuffer",
                "tenferro_tensor::TensorDeviceTransfer",
                "tenferro_tensor::TensorBackendOps"
            ];
            scope: "tracking row: the provider traits of tenferro-tensor are still re-exported at the crate root";
            category: "provider contract | tracking";
            owner_module: "tenferro_tensor::backend";
            reason: "decision (a) of #3017 moves provider traits out of the user paths; tenferro-tensor's `backend` module is its provider module, and its traits are named through the crate root by every backend and family crate, so that relocation is a separate change. `Engine` stays at the root and in the preludes: it is the `exec` type of the grammar. The hook grammar already applies to these traits";
            verification: "scripts/check-api-added-names.py treats `tenferro_tensor::backend` as a provider module";
            exit_condition: "the root re-exports are removed and the consumers import from `tenferro_tensor::backend`";
            status: retained;
        }
        E24 {
            symbols: [
                "tenferro_gpu::cuda::raw::Session::module",
                "tenferro_gpu::cuda::raw::ModuleHandle::artifact_key",
                "tenferro_gpu::cuda::raw::ModuleHandle::function",
                "tenferro_gpu::cuda::raw::ModuleHandle::launch"
            ];
            scope: "foreign-source CUDA module compilation and launch inside the raw session (`Session::module` and `ModuleHandle`)";
            category: "raw CUDA interop | module lifecycle";
            owner_module: "tenferro_gpu::cuda::raw";
            distinct_from: "module_id";
            reason: "not `ExtensionModule::module_id` (runtime extension identifier): public foreign-source CUDA compilation entry point requested by #3036, #3035, and #2991 item 5 that compiles caller-owned CUDA source through the runtime's bounded persistent artifact cache (`TENFERRO_CUDA_ARTIFACT_CACHE`) with explicit `ModuleOptions::fmad`, caches loaded modules per `CudaRuntime`, and launches on the raw session stream; not a tensor operation of the three-layer grammar";
            verification: "tenferro-gpu `src/cuda/foreign_module/tests.rs` (host fake-compiler unit tests) and `tests/seam_raw.rs::foreign_module_persists_across_processes_via_artifact_cache` (CUDA device test)";
            exit_condition: "kept";
            status: retained;
        }
        E25 {
            symbols: [
                "tenferro_gpu::cuda::raw::Session::alloc_bytes_uninit",
                "tenferro_gpu::cuda::raw::Session::alloc_output_uninit",
                "tenferro_gpu::cuda::raw::UninitOutput::raw_ptr",
                "tenferro_gpu::cuda::raw::UninitOutput::with_ptr",
                "tenferro_gpu::cuda::raw::UninitOutput::shape",
                "tenferro_gpu::cuda::raw::UninitOutput::byte_len",
                "tenferro_gpu::cuda::raw::UninitOutput::assume_init"
            ];
            scope: "uninitialized raw CUDA session allocations (`Session::alloc_bytes_uninit`, `Session::alloc_output_uninit`, and `UninitOutput`)";
            category: "raw CUDA interop | allocation lifecycle";
            owner_module: "tenferro_gpu::cuda::raw";
            reason: "public uninitialized device allocation entries requested by #3065 next to `Session::alloc_bytes` and `Session::alloc_output`, backed by `t4a_cuda_runtime::RawScope::alloc_uninit` without enqueuing `cuMemsetD8Async`; `UninitOutput` exposes only the raw device pointer, shape, and byte length and converts to `TypedTensor` exclusively through `unsafe fn assume_init(self)` (`MaybeUninit`-style); not a tensor operation of the three-layer grammar";
            verification: "tenferro-gpu `src/cuda/raw/tests.rs` (host boundary validation), `UninitOutput` doctests (`compile_fail,E0521` and `compile_fail,E0308`), and `tests/seam_raw.rs` (`uninit_output_written_on_session_stream_reads_back_unchanged`, `uninit_allocations_submit_zero_memsets_and_free_when_dropped_unwritten`, `zeroed_alloc_bytes_and_alloc_output_zero_fill_and_increment_counter`)";
            exit_condition: "kept";
            status: retained;
        }
        E26 {
            symbols: [
                "tenferro_cpu::with_cpu_engine",
                "tenferro_cpu::CpuEngine::uninit_output"
            ];
            scope: "pooled host outputs for extension kernels: recognizing the CPU engine behind a generic `Engine` (`with_cpu_engine`) and taking an uninitialized output from its buffer pool (`CpuEngine::uninit_output`)";
            category: "extension interop | allocation lifecycle";
            owner_module: "tenferro_cpu::engine";
            reason: "#2694 step 2: an extension kernel generic over its engine needs the CPU counterpart of `tenferro_gpu::cuda::raw::with_cuda_engine` and a pooled `UninitOutput` (the public replacement of `tenferro_cpu_basic::PooledUninitOutput`); engine downcast and buffer allocation are not tensor operations of the three-layer grammar";
            verification: "the doctests of `with_cpu_engine` and `CpuEngine::uninit_output`, and `tests/run-extension-authoring-fixture.sh` (the `fixture.pooled.v1` family takes its output from the caller's pool through both and checks pool return)";
            exit_condition: "kept";
            status: retained;
        }
        E27 {
            symbols: [
                "tenferro_cpu::validate_cpu_host_read",
                "tenferro_cpu::validate_cpu_host_write"
            ];
            scope: "CPU host-admission checks for extension kernels (`validate_cpu_host_read`, `validate_cpu_host_write`)";
            category: "provider helper | free function";
            owner_module: "tenferro_cpu::dot_runtime";
            reason: "an extension that runs its own CPU kernel on `TensorRead` / `TensorWrite` operands applies the CPU admission rule (the payload must be host memory; no implicit transfer or synchronization) with the same error as the built-in CPU operations; they validate operands and are not tensor operations of the grammar. They were `#[doc(hidden)]` and become documented so out-of-tree extensions such as einsum use only the public API (#2694); no signature changed";
            verification: "tenferro-cpu `tests/integration/host_admission.rs` and the doctests of both functions";
            exit_condition: "kept while extension crates run CPU kernels on borrowed operands";
            status: retained;
        }
        E28 {
            symbols: [
                "tenferro_runtime::PreparedOperationExecutor",
                "tenferro_runtime::PreparedOperationExecutor::execute",
                "tenferro_runtime::PreparedOperationExecutor::execute_into",
                "tenferro_runtime::PreparedOperationExecutor::execute_on_borrowed_engine",
                "tenferro_runtime::PreparedOperationExecutor::supports_borrowed_engine",
                "tenferro_runtime::PreparedOperationExecutor::supports_subprograms",
                "tenferro_runtime::PreparedOperationExecutor::destination_modes"
            ];
            scope: "the execution bridge an extension provider attaches to a prepared operation (`PreparedOperationExecutor`, held as `PreparedOperationExecutorHandle`)";
            category: "provider contract | trait";
            owner_module: "tenferro_runtime::runtime::contract::capability";
            reason: "an extension-implementor contract, not the user grammar: the runtime calls these methods when it runs a prepared plan built with `PreparedOperationPlan::executable`, and the methods are implemented by `define_extension_runtime!` or by hand (`tenferro-ext-tropical`, `tenferro-ext-sparse`); it was `#[doc(hidden)]` and becomes documented so out-of-tree extensions use only the public API (#2694); no signature changed";
            verification: "tenferro-runtime `src/runtime/tests/capability.rs`, `tests/integration/runtime_preparation_api.rs` and the doctests of `PreparedOperationExecutor` and `PreparedOperationExecutorHandle`";
            exit_condition: "kept while extension providers hand executable plans back to the runtime";
            status: retained;
        }
        E29 {
            symbols: [
                "tenferro_gpu::cuda::upload_tensor",
                "tenferro_gpu::cuda::download_tensor"
            ];
            scope: "explicit CUDA host-device tensor transfer entry points (`upload_tensor`, `download_tensor`)";
            category: "device transfer | free function";
            owner_module: "tenferro_gpu::cuda::transfer";
            reason: "explicit host-to-device and device-to-host transfer functions on a `CudaRuntime` (no implicit transfer in tenferro); already documented in the CUDA guides and raw-session examples, previously `#[doc(hidden)]` and now documented as public API so extension crates, tests, and benchmarks use only the public API (#2694 step 3); no signature changed";
            verification: "tenferro-gpu `src/cuda/transfer.rs` doctests and CUDA transfer integration tests";
            exit_condition: "kept while explicit CUDA runtime transfers are exposed as free functions";
            status: retained;
        }
        E30 {
            symbols: [
                "tenferro_tensor::backend::read_owned_tensor",
                "tenferro_tensor::backend::accumulate_dot_result_into"
            ];
            scope: "backend and extension implementor helpers (`read_owned_tensor`, `accumulate_dot_result_into`)";
            category: "provider helper | free function";
            owner_module: "tenferro_tensor::backend";
            reason: "implementor helpers for backends and extension crates: `read_owned_tensor` rejects borrowed views consistently when an operation only supports owned tensors, and `accumulate_dot_result_into` applies BLAS-style `alpha * dot + beta * out` accumulation into a host `TensorWrite`; they are provider utilities, not tensor operations of the three-layer grammar, and were `#[doc(hidden)]` before #2694";
            verification: "tenferro-tensor `tests/backend_extension_helpers.rs` and the doctests of both functions";
            exit_condition: "kept while backends and extension crates share these helper contracts";
            status: retained;
        }
        E31 {
            symbols: [
                "tenferro_tensor::Error::out_of_memory",
                "tenferro_tensor::Error::requested_bytes"
            ];
            scope: "typed out-of-memory error constructor and size accessor on `tenferro_tensor::Error` (`Error::out_of_memory`, `Error::requested_bytes`)";
            category: "error | diagnostic";
            owner_module: "tenferro_tensor::error";
            reason: "typed out-of-memory error constructor and requested-size accessor added for #3126 next to `Error::runtime_state_source` and `Error::kind`, so callers can classify and recover from device or host OOM without depending on a backend crate; error construction and inspection are not tensor operations of the three-layer grammar";
            verification: "tenferro-tensor `tests::types_tests::out_of_memory_has_its_own_kind_and_requested_size`, tenferro-gpu `cuda::tests::oom_classification`, and the doctests of both methods";
            exit_condition: "kept";
            status: retained;
        }
        E32 {
            symbols: [
                "tenferro_gpu::cuda::CudaRuntime::memory_info"
            ];
            scope: "device and runtime memory snapshot on a CUDA runtime (`CudaRuntime::memory_info` returning `CudaMemoryInfo`)";
            category: "device observability | inherent method";
            owner_module: "tenferro_gpu::cuda::runtime";
            reason: "accepted in #3125: a caller that splits work to fit device memory reads device-wide free and total bytes (`cuMemGetInfo`) beside this runtime's live, allocator-used and allocator-reserved bytes, through a narrow `#[non_exhaustive]` struct instead of the whole `t4a_cuda_runtime::Stats` that `CudaRuntime::stats` returns; a snapshot query, not a tensor operation of the three-layer grammar";
            verification: "tenferro-gpu `tests/seam_runtime.rs::memory_info_reports_the_device_and_counts_a_live_allocation` (CUDA device test) and the doctests of `CudaRuntime::memory_info` and `CudaMemoryInfo`";
            exit_condition: "kept";
            status: retained;
        }
        E33 {
            symbols: [
                "tenferro_runtime::execute_fusible_body"
            ];
            scope: "the standalone kernel of an extension's fusible body (`tenferro_runtime::extension::execute_fusible_body`)";
            category: "extension interop | provider helper";
            owner_module: "tenferro_runtime::extension";
            reason: "#3181 (D4): an extension that declares `ExtensionOp::fusible_body` runs the same body through this helper when the op executes standalone, so the standalone result and the planner's fused splice are bit-identical; an extension-implementor helper called from `ExtensionRuntime` kernels, not a tensor operation of the three-layer grammar";
            verification: "tenferro-runtime `src/fusible_body/tests.rs`, `tests/integration/extension_fusible_body.rs`, `tests/run-extension-authoring-fixture.sh` and the doctest of `execute_fusible_body`";
            exit_condition: "kept while extensions declare fusible bodies";
            status: retained;
        }
        E34 {
            symbols: ["tenferro_gpu::cuda::raw::Session::tensor_write"];
            scope: "checked device span of a borrowed `TensorWrite` for a raw CUDA session (`Session::tensor_write`)";
            category: "raw CUDA interop | borrowed destination";
            owner_module: "tenferro_gpu::cuda::raw";
            reason: "the checked bridge from a caller's borrowed destination, an owned tensor or a compact view at any offset, to the device pointer a vendor call writes through (#3025); `Session::tensor_mut` takes only a whole owned `TypedTensor`. The span borrows the `TensorWrite` exclusively; host, foreign-runtime, wrong-dtype and noncompact data are refused; not a tensor operation of the three-layer grammar";
            verification: "tenferro-gpu `tests/seam_raw.rs` (`tensor_write_spans_an_owned_tensor_and_only_the_window_of_an_offset_view`, `tensor_write_refuses_noncompact_wrong_dtype_host_and_foreign_destinations`) and the `Session::tensor_write` doctests (an executable one and `compile_fail,E0499`)";
            exit_condition: "kept";
            status: retained;
        }
        E35 {
            symbols: [
                "tenferro_cpu::with_materialized_tensor_read",
                "tenferro_cpu::reshape_tensor",
                "tenferro_cpu::ContractionWorkspaces::with_scratch"
            ];
            scope: "the host-side steps around a CPU provider call: materializing a strided read (`with_materialized_tensor_read`), reshaping a compact tensor on the operation's placement (`reshape_tensor`), and borrowing typed N-ary scratch from the caller's workspace store (`ContractionWorkspaces::with_scratch`)";
            category: "provider helper | free function";
            owner_module: "tenferro_cpu::provider, tenferro_cpu::contraction";
            reason: "#3199: an extension kernel that runs its own CPU numerical work needs the same two host steps a built-in CPU provider takes around a vendor call, plus the scratch its planner needs, without a private crate dependency; the three were `#[doc(hidden)]` and are now documented so out-of-tree extensions and tenferro-linalg call only the public API (no signature changed). They operate on an already-entered exec bundle and pool, or on a caller-owned workspace store, so none of them is a tensor operation of the three-layer grammar: they take no destination and no options of their own";
            verification: "the doctests of `with_materialized_tensor_read` and `ContractionWorkspaces::with_scratch`, tenferro-cpu `src/tests/cpu_tests/reshape_tensor_pool.rs` and the `src/contraction/workspaces.rs` tests, and tenferro-linalg `tests/integration/cpu_linalg_source_contract.rs::public_cpu_linalg_read_methods_keep_one_operation_entry` (the vector right-hand-side solve reshapes through `tenferro_cpu::reshape_tensor`)";
            exit_condition: "kept while extension kernels and tenferro-linalg take these host steps through the public CPU surface";
            status: retained;
        }
        E36 {
            symbols: ["tenferro_runtime::api_ops"];
            scope: "the `api_ops!` registry macro re-exported from `tenferro_runtime::extension`";
            category: "extension authoring | macro re-export";
            owner_module: "tenferro_runtime::extension";
            reason: "#3199: an operation-family crate declares its registry through the macro, so the macro is published from the runtime instead of the internal `tenferro-internal-extension-macros` crate that einsum, fft and linalg used to depend on; a macro re-export is not a function of the runtime and has no operation shape of the grammar, and it is the declaration form the grammar check itself reads";
            verification: "the registry macro tests of `tenferro-internal-extension-macros` (`tests/api_ops.rs`), the registry tests of each family crate, and `scripts/check-api-added-names.py` reading the registries it expands";
            exit_condition: "kept while the family crates and out-of-tree extensions declare their registries through `tenferro_runtime::extension::api_ops`";
            status: retained;
        }
        E37 {
            symbols: [
                "tenferro_tensor::BackendStorage::is_read_only",
                "tenferro_tensor::Error::read_only_storage",
                "tenferro_tensor::TensorWrite::is_read_only",
                "tenferro_tensor::TensorWrite::ensure_writable"
            ];
            scope: "the read-only write-admission contract for borrowed or read-only-exported storage (`BackendStorage::is_read_only`, the `Error::read_only_storage` constructor, and `TensorWrite`'s read-only query and admission check)";
            category: "provider contract | write admission";
            owner_module: "tenferro_tensor::memory, tenferro_tensor::error, tenferro_tensor::types::erased::read_write";
            distinct_from: "as_read_only";
            reason: "#3198: every CUDA write path (destinations, accumulators, pending uploads, raw `tensor_mut` and `tensor_write`) must reject a read-only borrowed or export-shared allocation before any write or vendor call with one typed error. These four items are the shared admission vocabulary across tenferro-tensor and tenferro-gpu, not tensor operations of the three-layer grammar; `is_read_only` is the write-admission query, not the read-side `as_read_only` accessor";
            verification: "tenferro-tensor `tests::types_tests::read_only_write_targets_are_refused_for_owners_and_views` and the doctests of the new methods; tenferro-gpu write paths compile against the same check";
            exit_condition: "kept while tenferro-gpu and extension providers share read-only write admission";
            status: retained;
        }
        E38 {
            symbols: [
                "tenferro_cpu::CpuEngine::try_new",
                "tenferro_cpu::TeamReservationError::requested_width",
                "tenferro_cpu::TeamReservationError::elapsed",
                "tenferro_cpu::TeamReservationError::reason",
                "tenferro_cpu::TeamReservationError::into_pool"
            ];
            scope: "fallible CPU engine constructor (`CpuEngine::try_new`) and typed team-reservation error inspection and pool recovery (`TeamReservationError::requested_width`, `elapsed`, `reason`, `into_pool`)";
            category: "engine construction | diagnostic error";
            owner_module: "tenferro_cpu::engine";
            distinct_from: "new";
            reason: "#3159: `CpuEngine::new` remains infallible and best-effort (emitting a stderr diagnostic and falling back to serial execution when a multi-worker pool cannot be reserved within the 10-second retry budget), while `CpuEngine::try_new` provides the opt-in fallible constructor that returns `TeamReservationError` with the pool intact (`into_pool`) instead of falling back; engine construction and error inspection are not tensor operations of the three-layer grammar";
            verification: "tenferro-cpu `engine::tests::cpu_engine_try_new_*` and the doctests of `CpuEngine::try_new` and `TeamReservationError`";
            exit_condition: "kept";
            status: retained;
        }
        E39 {
            symbols: [
                "tenferro_cpu::CpuEngine::per_numa_node",
                "tenferro_cpu::CpuEngine::topology",
                "tenferro_cpu::PerNumaNodeOptions::new",
                "tenferro_cpu::PerNumaNodeOptions::with_topology",
                "tenferro_cpu::PerNumaNodeOptions::with_cpus",
                "tenferro_cpu::PerNumaNodeOptions::with_max_threads_per_node",
                "tenferro_cpu::PerNumaNodeOptions::with_stack_size",
                "tenferro_cpu::PerNumaNodeOptions::with_plan_cache",
                "tenferro_cpu::PerNumaNodeOptions::with_batch_policy"
            ];
            scope: "per-NUMA-node CPU engine construction (`CpuEngine::per_numa_node`, `PerNumaNodeOptions` builder setters) and pool topology inspection (`CpuEngine::topology`)";
            category: "engine construction | placement configuration";
            owner_module: "tenferro_cpu::engine, tenferro_cpu::engine::numa";
            reason: "#2900: builds one `CpuEngine` per NUMA node from `threadteam::Topology::nodes()` and `PoolBuilder::cpus` with `ProcBind::Close`, failing as a whole with `PerNumaNodeError::UnclassifiedCpus` if any CPU is unclassified, and exposes each engine's restricted pool topology via `CpuEngine::topology`; these are CPU engine lifecycle and configuration helpers, not tensor operations of the three-layer grammar";
            verification: "tenferro-cpu `engine::numa::tests` (injected 4-node topology, unequal node widths, unclassified CPUs error, one-node host equivalence) and the doctests of `CpuEngine::per_numa_node`, `CpuEngine::topology`, `PerNumaNodeOptions`, and `PerNumaNodeError`";
            exit_condition: "kept";
            status: retained;
        }
        E40 {
            symbols: [
                "tenferro_cpu::CpuEngine::extension_cache_limits",
                "tenferro_cpu::CpuEngine::set_extension_cache_limits",
                "tenferro_gpu::cuda::CudaEngine::extension_cache_limits",
                "tenferro_gpu::cuda::CudaEngine::set_extension_cache_limits",
                "tenferro_runtime::ExtensionCacheStore::over_limit_insertions"
            ];
            scope: "engine-level extension-cache retention limits (`CpuEngine` and `CudaEngine` `extension_cache_limits`/`set_extension_cache_limits`) and the dropped-insertion counter on the store (`ExtensionCacheStore::over_limit_insertions`)";
            category: "engine configuration | cache control";
            owner_module: "tenferro_cpu::engine, tenferro_gpu::cuda::engine, tenferro_runtime::extension_cache";
            reason: "#3233: the extension cache store's retained-byte bound is an engine option next to `CpuEngine::set_buffer_pool_limit_bytes`, so callers configure it in one call instead of take/set/restore; the store also reports an insertion dropped because the entry alone exceeds the byte bound through its return value and dedicated counter. Cache configuration and diagnostics are not tensor operations of the three-layer grammar";
            verification: "tenferro-cpu `engine::tests::extension_cache_limits_shrink_evicts_immediately` and `extension_cache_limits_set_while_lent_apply_on_restore`, tenferro-gpu `tests/seam_runtime.rs::extension_cache_limits_set_read_and_shrink`, tenferro-runtime `extension_cache::tests::over_limit_insertion_is_reported_and_counted`, and the doctests of the five methods";
            exit_condition: "kept while the extension cache limits and dropped-insertion counter are engine/store configuration";
            status: retained;
        }
        E41 {
            symbols: [
                "tenferro_runtime::CorePrepareContext::widen_for",
                "tenferro_runtime::MinimumInputRequirements::new",
                "tenferro_runtime::MinimumInputRequirements::with_dtype",
                "tenferro_runtime::MinimumInputRequirements::with_rank",
                "tenferro_runtime::MinimumInputRequirements::with_concrete_dimensions",
                "tenferro_runtime::MinimumInputRequirements::with_layout",
                "tenferro_runtime::Prepared::retained_bytes"
            ];
            scope: "runtime preparation specialization widening (`CorePrepareContext::widen_for`, `MinimumInputRequirements` builder methods) and prepared-handle memory accounting (`Prepared::retained_bytes`)";
            category: "provider contract | runtime observability";
            owner_module: "tenferro_runtime::runtime::contract::capability, tenferro_runtime::runtime::contract::specialization, tenferro_runtime::runtime::machinery::execution";
            distinct_from: "with_raw";
            reason: "#3312: core adapters request widening of the single program-wide specialization projection via `CorePrepareContext::widen_for(MinimumInputRequirements)` instead of cloning a per-operation projection, and `Prepared::retained_bytes` reports the logical bytes a prepared handle keeps alive for cache accounting; these are runtime preparation contract and memory-accounting helpers, not tensor operations of the three-layer grammar, and `MinimumInputRequirements::with_rank` sets rank-specialization requirements rather than entering a CUDA raw session (`with_raw`)";
            verification: "tenferro-runtime `runtime::tests::specialization`, `runtime::tests::engine::prepared_retained_bytes_counts_input_keys_projection_once_and_lazy_light_program`, `tests/preparation_scaling.rs`, tenferro-ad `eager::tests::eager_prepared_derivative_cache_*`, and the doctests of `MinimumInputRequirements`, `CorePrepareContext::widen_for`, and `Prepared::retained_bytes`";
            exit_condition: "kept";
            status: retained;
        }
        E42 {
            symbols: [
                "tenferro_xla::kernel_count::count_unfused_stablehlo_ops",
                "tenferro_xla::kernel_count::count_optimized_hlo_kernels"
            ];
            scope: "kernel counts of the XLA fusion report: unfused StableHLO ops of a lowered module, and launches left in the ENTRY computation of XLA's optimized HLO dump";
            category: "diagnostic | report";
            owner_module: "tenferro_xla::kernel_count";
            reason: "#3183: the XLA fusion report (#3181 D6) records the kernel count before and after XLA optimization; both functions inspect a lowered module or an HLO text dump and are not tensor operations of the three-layer grammar (no tensor inputs, exec or destination)";
            verification: "tenferro-xla `kernel_count::tests`, the integration test `kernel_count_report`, and the doctests of both functions";
            exit_condition: "kept while the XLA fusion report is produced from tenferro-xla";
            status: retained;
        }
        E43 {
            symbols: [
                "tenferro_gpu::cuda::CudaEngine::import_dlpack",
                "tenferro_gpu::cuda::CudaEngine::import_dlpack_typed",
                "tenferro_gpu::cuda::dlpack::DlpackTensor::from_raw",
                "tenferro_gpu::cuda::dlpack::DlpackTensor::into_raw",
                "tenferro_gpu::cuda::dlpack::ForeignLease::outstanding",
                "tenferro_gpu::cuda::dlpack::ForeignLease::released"
            ];
            scope: "zero-copy import of a foreign CUDA allocation through DLPack (`CudaEngine::import_dlpack`/`import_dlpack_typed`), ownership of the producer's descriptor (`DlpackTensor::from_raw`/`into_raw`) and release observation (`ForeignLease::outstanding`/`released`)";
            category: "device interop | foreign memory";
            owner_module: "tenferro_gpu::cuda::dlpack";
            distinct_from: "into_real";
            reason: "#2815: a CUDA allocation owned by another library becomes a tenferro tensor without a device copy. Import, FFI descriptor ownership and producer release observation are interop and lifetime operations, not tensor operations of the three-layer grammar: they take no destination and no operation options. `DlpackTensor::into_raw` is the Rust raw-pointer handoff paired with `from_raw`, unrelated to the dtype conversion `into_real`";
            verification: "tenferro-gpu `cuda::dlpack::tests` (host), `tests/seam_dlpack.rs` (CUDA device, ignored by default) and the doctests of the six functions";
            exit_condition: "kept while tenferro-gpu imports foreign CUDA memory through DLPack";
            status: retained;
        }
        E44 {
            symbols: [
                "tenferro_xla::XlaExecutor::compile",
                "tenferro_xla::XlaExecutor::compile_compiled",
                "tenferro_xla::XlaExecutable::stablehlo",
                "tenferro_xla::XlaExecutable::run_many",
                "tenferro_xla::XlaExecutable::run"
            ];
            scope: "compile-once PJRT executable handle (`XlaExecutor::compile`/`compile_compiled` returning `XlaExecutable`, plus `XlaExecutable::stablehlo`/`run_many`/`run`)";
            category: "peer executor | compiled handle";
            owner_module: "tenferro_xla::executor";
            reason: "#3183: the XLA fusion report (#3181 D6) measures steady-state execution time separate from PJRT compilation time; `XlaExecutor::run_with_inputs` compiles on every call, so `compile`/`compile_compiled` return a reusable `XlaExecutable` handle that runs multiple inputs without recompiling. These are peer-executor lifecycle methods on `XlaExecutor`/`XlaExecutable`, not tensor operations of the three-layer grammar";
            verification: "tenferro-xla `executor::tests::default_executor_reports_missing_pjrt_before_dispatch`, `pjrt::execute::tests::validate_inputs_against_specs_checks_count_dtype_and_shape`, `tests/integration/public_api.rs`, `tests/integration/pjrt_execution.rs::pjrt_compiled_executable_runs_repeatedly_without_recompiling_when_configured`, `tests/integration/kernel_count_report.rs`, and the doctests of the five methods";
            exit_condition: "kept while tenferro-xla exposes a compile-once PJRT executable handle";
            status: retained;
        }
        E45 {
            symbols: [
                "tenferro_tensor::fusible::FusibleBody::builder",
                "tenferro_tensor::fusible::FusibleBody::dtype",
                "tenferro_tensor::fusible::FusibleBody::input_count",
                "tenferro_tensor::fusible::FusibleBody::output_count",
                "tenferro_tensor::fusible::FusibleBodyBuilder::input",
                "tenferro_tensor::fusible::FusibleBodyBuilder::apply",
                "tenferro_tensor::fusible::FusibleBodyBuilder::finish"
            ];
            scope: "builder and metadata of the fusible elementwise body an extension returns from `ExtensionOp::fusible_elementwise_body`";
            category: "extension interop | builder";
            owner_module: "tenferro_tensor::fusible";
            distinct_from: "inputs";
            reason: "#3346: an extension describes its forward computation as data for the planner. These methods construct and inspect that program; they take no tensor, engine or destination, so they are not tensor operations of the three-layer grammar. `FusibleBodyBuilder::input` names one input value of the program, unlike an `inputs` accessor that returns a list";
            verification: "tenferro-tensor `fusible::tests`, tenferro-runtime `fusible_body::tests` and `tests/integration/extension_fusible_body.rs`, the doctests of the seven functions, and `tests/run-extension-authoring-fixture.sh`";
            exit_condition: "kept";
            status: retained;
        }
        E46 {
            symbols: [
                "tenferro_runtime::TraceContext::add_extension_with_subprograms",
                "tenferro_runtime::program::SemanticProgramBuilder::add_extension_with_subprograms",
                "tenferro_runtime::program::SemanticOperationView::subprogram_count",
                "tenferro_runtime::ExtensionExecutionContext::with_subprograms",
                "tenferro_runtime::ExtensionExecutionContext::subprogram_count",
                "tenferro_runtime::ExtensionExecutionContext::run_subprogram_into",
                "tenferro_runtime::ExtensionExecutionContext::run_subprogram",
                "tenferro_runtime::ErasedExecutionContext::prepared_subprograms",
                "tenferro_runtime::PreparedSubprograms::len",
                "tenferro_runtime::PreparedSubprograms::is_empty"
            ];
            scope: "attaching sub-programs to an extension operation and running them from its command (`docs/design/subprograms.md`)";
            category: "lifecycle | builder | provider contract";
            owner_module: "tenferro_runtime::{trace, program, extension_execution_context}";
            reason: "#3345: an operation that takes a program as an argument is built by the trace and program builders and runs that program on the engine its extension command already holds; these attach, inspect and run a recorded program and are not tensor operations of the grammar";
            verification: "tenferro-runtime `tests/integration/subprogram_calls.rs`, `subprogram_prepare.rs`, `subprogram_run.rs`, `subprogram_fixed_point.rs` and the doctests of the methods";
            exit_condition: "kept while extension operations carry sub-programs";
            status: retained;
        }
        E47 {
            symbols: [
                "tenferro_runtime::program::Subprogram::close",
                "tenferro_runtime::program::SemanticProgramBuilder::inline"
            ];
            scope: "turning a frozen program into a sub-program and applying a sub-program once while building a program (`docs/design/subprograms.md`)";
            category: "lifecycle | builder";
            owner_module: "tenferro_runtime::program";
            distinct_from: "engine";
            reason: "`inline` copies a sub-program into a builder and has nothing to do with `engine`, whose spelling is close. #3345 (approved in #2691): an AD rule turns a derivative program into the sub-program of an operation it emits, or inlines it; these build programs and are not tensor operations of the grammar";
            verification: "tenferro-runtime `program/subprogram/tests.rs`, tenferro-ad `tests/integration/subprogram_ad.rs` and the doctests of the methods";
            exit_condition: "kept while extension operations carry sub-programs";
            status: retained;
        }
    }
}
