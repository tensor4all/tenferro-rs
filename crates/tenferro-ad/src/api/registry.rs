//! The eager AD, value-extraction and leaf-construction registry (#2602): the
//! `EagerSession` entry points that need an engine, declared once with their
//! canonical compiled signatures, and the exceptions of that scope (E11–E17).
//!
//! The layer is described, not generated: the methods are inherent
//! `EagerSession` methods in `crate::eager`. `scripts/check-api-registry-conformance.py`
//! checks the compiled public surface (the generated profiles of
//! `scripts/api-snapshot.sh`) against the
//! `signature eager:` lines and the exception signatures below.

use tenferro_extension_macros::api_ops;

api_ops! {
    family: eager_ad;

    layer eager { describe_only; }

    op grad {
        summary: "Gradient of a scalar eager output with respect to an eager tensor; returns a composable eager tensor and touches no gradient slot.";
        operands: (output, wrt);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.";
        errors: [ContextMismatch, NonScalarGrad, Validation, UnsupportedAdRule];
        omissions: ["concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::grad(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op vjp {
        summary: "Reverse-mode vector-Jacobian product of eager tensors; touches no gradient slot.";
        operands: (output, wrt, cotangent);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.";
        errors: [ContextMismatch, Validation, UnsupportedAdRule];
        omissions: ["concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::vjp(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op jvp {
        summary: "Forward-mode Jacobian-vector product of eager tensors.";
        operands: (output, wrt, tangent);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.";
        errors: [ContextMismatch, Validation, UnsupportedAdRule];
        omissions: ["concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::jvp(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op backward {
        summary: "Reverse-mode AD from a scalar eager output: accumulates into the `grad()` slots of the reachable tracked leaves and returns nothing; the first gradient of a leaf is moved into its slot.";
        operands: (output);
        options: none;
        output: ();
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.";
        errors: [ContextMismatch, NonScalarGrad, Validation, RuntimeState, UnsupportedAdRule];
        omissions: ["concrete and traced: not available; traced code differentiates with `AdContext::grad` and has no gradient slots"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::backward(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<()>";
    }
    op detach {
        summary: "Detach an eager tensor from the reverse graph: same value and runtime, no gradient flow.";
        operands: (a);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Copies the retained value once through the session's engine (`to_contiguous_read`), at the same placement and dtype.";
        errors: [ContextMismatch, TensorRuntime, RuntimeState];
        omissions: ["concrete and traced: not available; cross-runtime import is `duplicate_value` in the source session plus `constant_from` in the target session"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::detach(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op duplicate_value {
        summary: "Copy an eager value into an independent owned `Tensor` (the one owned-copy spelling; `EagerTensor::into_value` consumes without copying).";
        operands: (a);
        options: none;
        output: Tensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Copies the retained value once through the session's engine (`to_contiguous_read`), at the same placement and dtype.";
        errors: [ContextMismatch, TensorRuntime, RuntimeState];
        omissions: ["concrete and traced: not available"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::duplicate_value(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_tensor::types::Tensor>";
    }
    op constant_from {
        summary: "Import a tensor the engine can read as an untracked eager leaf.";
        operands: (tensor: Tensor);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "The input is read through the session's engine, so a device-resident or strided tensor the engine can read becomes a leaf without a host round trip.";
        errors: [TensorRuntime, RuntimeState];
        omissions: ["concrete and traced: not available; `EagerRuntime::constant_from` is the engine-free form for owned host tensors (E12)"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::constant_from(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op constant_from_host {
        summary: "Upload a host tensor to the session's backend and import it as an untracked eager leaf.";
        operands: (tensor: Tensor);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "Uploads the host tensor once through the session's engine (`upload_host_tensor`); a host copy on a CPU runtime.";
        errors: [TensorRuntime, RuntimeState];
        omissions: ["concrete and traced: not available"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::constant_from_host(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op variable_from {
        summary: "Import a tensor the engine can read as a trainable eager leaf.";
        operands: (tensor: Tensor);
        options: none;
        output: EagerTensor;
        dtypes: "See the method documentation.";
        layers: [eager];
        into: [];
        layout: "The input is read through the session's engine, so a device-resident or strided tensor the engine can read becomes a leaf without a host round trip.";
        errors: [TensorRuntime, RuntimeState];
        omissions: ["concrete and traced: not available; `EagerRuntime::variable_from` is the engine-free form for owned host tensors (E12)"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::variable_from(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op erfc {
        summary: "Elementwise complementary error function on an eager tensor.";
        operands: (a);
        options: none;
        output: EagerTensor;
        dtypes: "f32 or f64; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Executes on the session's engine through `TensorAnalytic::erfc_read` and records the input on the reverse tape when tracked.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::erfc`) and traced (`TracedTensor::erfc`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::erfc(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op xlogy {
        summary: "Elementwise x * log(y) with xlogy(0, y) = 0 for non-NaN y on eager tensors, with broadcasting.";
        operands: (a, b);
        options: none;
        output: EagerTensor;
        dtypes: "Both operands share a real float dtype (f32 or f64); the result has that dtype.";
        layers: [eager];
        into: [];
        layout: "Executes on the session's engine through `TensorAnalytic::xlogy_read` and records both inputs on the reverse tape when tracked.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::xlogy`) and traced (`TracedTensor::xlogy`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::xlogy(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op isnan {
        summary: "Elementwise NaN test; a complex value is NaN when either component is, on eager tensors.";
        operands: (a);
        options: none;
        output: EagerTensor;
        dtypes: "f32, f64, Complex32, Complex64, i32 or i64; `bool` result. `Bool` input is unsupported.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::isnan`) and traced (`TracedTensor::isnan`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::isnan(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op isfinite {
        summary: "Elementwise finiteness test; a complex value is finite when both components are, on eager tensors.";
        operands: (a);
        options: none;
        output: EagerTensor;
        dtypes: "f32, f64, Complex32, Complex64, i32 or i64; `bool` result. `Bool` input is unsupported.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::isfinite`) and traced (`TracedTensor::isfinite`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::isfinite(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op isinf {
        summary: "Elementwise infinity test; a complex value is infinite when either component is, on eager tensors.";
        operands: (a);
        options: none;
        output: EagerTensor;
        dtypes: "f32, f64, Complex32, Complex64, i32 or i64; `bool` result. `Bool` input is unsupported.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::isinf`) and traced (`TracedTensor::isinf`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::isinf(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op all {
        summary: "Whether every element over `axes` is true (`None`: every axis); true over no elements, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "`bool` input and result; other dtypes are unsupported.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::all`) and traced (`TracedTensor::all`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::all(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op any {
        summary: "Whether some element over `axes` is true (`None`: every axis); false over no elements, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "`bool` input and result; other dtypes are unsupported.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::any`) and traced (`TracedTensor::any`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::any(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op reduce_sum_keepdims {
        summary: "Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "As `reduce_sum`; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::reduce_sum_keepdims`) and traced (`TracedTensor::reduce_sum_keepdims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::reduce_sum_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op reduce_mean_keepdims {
        summary: "Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "As `reduce_mean`; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::reduce_mean_keepdims`) and traced (`TracedTensor::reduce_mean_keepdims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::reduce_mean_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op reduce_max_keepdims {
        summary: "Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "As `reduce_max`; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::reduce_max_keepdims`) and traced (`TracedTensor::reduce_max_keepdims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::reduce_max_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op reduce_min_keepdims {
        summary: "Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "As `reduce_min`; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::reduce_min_keepdims`) and traced (`TracedTensor::reduce_min_keepdims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::reduce_min_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op reduce_prod_keepdims {
        summary: "Product over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.";
        operands: (a, axes: Option<&[isize]>);
        options: none;
        output: EagerTensor;
        dtypes: "As `reduce_prod`; the result has the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::reduce_prod_keepdims`) and traced (`TracedTensor::reduce_prod_keepdims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::reduce_prod_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op clamp_scalar {
        summary: "Elementwise clamp to the scalar bounds `[lower, upper]`, on eager tensors.";
        operands: (a, lower: f64, upper: f64);
        options: none;
        output: EagerTensor;
        dtypes: "f32 or f64; the bounds are converted to the input dtype.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::clamp_scalar`) and traced (`TracedTensor::clamp_scalar`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::clamp_scalar(&mut self, &tenferro_ad::EagerTensor, f64, f64) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op expand_dims {
        summary: "Insert axes of length 1 at the signed positions `axes` of the result, on eager tensors.";
        operands: (a, axes: &[isize]);
        options: none;
        output: EagerTensor;
        dtypes: "Any dtype the engine can reshape.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::expand_dims`) and traced (`TracedTensor::expand_dims`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::expand_dims(&mut self, &tenferro_ad::EagerTensor, &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op squeeze {
        summary: "Remove the listed axes, each of which must have length 1, on eager tensors.";
        operands: (a, axes: &[isize]);
        options: none;
        output: EagerTensor;
        dtypes: "Any dtype the engine can reshape.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::squeeze`) and traced (`TracedTensor::squeeze`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::squeeze(&mut self, &tenferro_ad::EagerTensor, &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }
    op moveaxis {
        summary: "Move the axes `source` to the positions `destination`, keeping the other axes in order, on eager tensors.";
        operands: (a, source: &[isize], destination: &[isize]);
        options: none;
        output: EagerTensor;
        dtypes: "Any dtype the engine can transpose.";
        layers: [eager];
        into: [];
        layout: "Composed from recorded eager operations on the session's engine, so reverse AD follows from them.";
        errors: [ContextMismatch, Validation, Unsupported];
        omissions: ["concrete (`CoreOps::moveaxis`) and traced (`TracedTensor::moveaxis`) are registered in the `core` registry"];
        signature eager: "pub fn tenferro_ad::EagerSession<'_>::moveaxis(&mut self, &tenferro_ad::EagerTensor, &[isize], &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>";
    }

    exceptions {
        E11 {
            symbols: [
                "pub fn tenferro_ad::EagerSession<'_>::grad_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>",
                "pub fn tenferro_ad::EagerSession<'_>::vjp_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>",
                "pub fn tenferro_ad::EagerSession<'_>::jvp_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>",
                "pub fn tenferro_ad::EagerSession<'_>::backward_with(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<()>"
            ];
            scope: "the inactive-input result form of the eager functional transforms, and the seeded form of eager backward";
            category: "eager AD | result form, seed operand";
            owner_module: "tenferro_ad::eager";
            reason: "`_optional` returns `None` for an inactive input instead of an error, an output mode the grammar does not otherwise spell as a suffix; `backward_with(&output, &cotangent)` takes the seed as an operand, not an options value, so it is not the `_with` options form (#2602)";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad `eager_session_ad_contract` tests (inactive inputs, seeded backward, foreign seeds)";
            exit_condition: "kept while eager AD distinguishes inactive inputs and seeded backward";
            status: retained;
        }
        E12 {
            symbols: [
                "pub fn tenferro_ad::EagerRuntime::constant_from(&alloc::sync::Arc<Self>, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>",
                "pub fn tenferro_ad::EagerRuntime::variable_from(&alloc::sync::Arc<Self>, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>",
                "pub fn tenferro_ad::EagerTensor::grad(&self) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::GradientValue>>",
                "pub fn tenferro_ad::EagerTensor::into_value(self) -> core::result::Result<tenferro_tensor::types::Tensor, tenferro_ad::IntoValueError<Self>>",
                "pub fn tenferro_ad::GradientValue::to_tensor(&self, &mut dyn tenferro_tensor::backend::Engine) -> tenferro_runtime::error::Result<tenferro_tensor::types::Tensor>"
            ];
            scope: "engine-free eager leaf import, gradient-slot lookup, consuming value extraction, and the stored-gradient copy";
            category: "eager value | engine-free, concrete record";
            owner_module: "tenferro_ad::eager";
            reason: "the runtime constructors import an owned host tensor without an engine and reject device or view inputs (use the session constructors); `grad()` reads a slot and `into_value` moves the allocation out, so neither needs an engine; a `GradientValue` carries no eager-runtime identity and follows the concrete grammar `recv.op(exec)` (#2602)";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad leaf-construction and into_value tests";
            exit_condition: "kept";
            status: retained;
        }
        E13 {
            symbols: [
                "pub fn tenferro_ad::EagerRuntime::with_eager_session<T, E: core::convert::From<tenferro_runtime::error::Error>>(&alloc::sync::Arc<Self>, &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine, impl core::ops::function::FnOnce(&mut tenferro_ad::EagerSession<'_>) -> core::result::Result<T, E>) -> core::result::Result<T, E>",
                "pub fn tenferro_ad::EagerSession<'_>::engine(&mut self) -> &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine",
                "pub fn tenferro_ad::extension::apply_eager(&mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor]) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>"
            ];
            scope: "the eager session boundary, its one engine accessor, and the extension-authoring entry";
            category: "eager boundary | lifecycle, accessor, bridge";
            owner_module: "tenferro_ad::eager, tenferro_ad::extension";
            reason: "`with_eager_session` is where the caller's engine enters; `engine()` lends that engine as `&mut dyn ExecutionEngine` (which is also an `Engine`) for AD-free tensor work inside the boundary; `apply_eager` is the extension-authoring entry that opens its own session for an extension op";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad session-boundary and extension tests";
            exit_condition: "apply_eager moves to an EagerSession method when the extension-authoring facade is revised";
            status: retained;
        }
        E14 {
            symbols: [
                "pub fn tenferro_ad::extension::apply_eager_with_targeted_extension_in_session(&mut tenferro_ad::EagerSession<'_>, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor], impl core::ops::function::FnOnce(tenferro_ad::extension::EagerExtensionTarget) -> tenferro_runtime::error::Result<alloc::sync::Arc<dyn tenferro_runtime::runtime::contract::extension::ExtensionModule>>) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>",
                "pub fn tenferro_ad::extension::prepare_eager_in_place_input(&mut tenferro_ad::EagerSession<'_>, &tenferro_ad::EagerTensor, &'static str, impl core::ops::function::FnOnce(tenferro_ad::extension::EagerExtensionTarget) -> tenferro_runtime::error::Result<alloc::sync::Arc<dyn tenferro_runtime::runtime::contract::extension::ExtensionModule>>) -> tenferro_runtime::error::Result<()>",
                "pub fn tenferro_ad::extension::EagerExtensionTarget::backend_kind(&self) -> tenferro_ad::extension::EagerExtensionBackendKind",
                "pub fn tenferro_ad::extension::EagerExtensionTarget::engine_id(&self) -> &tenferro_runtime::runtime::contract::identity::EngineId",
                "pub fn tenferro_ad::extension::EagerExtensionTarget::into_engine_id(self) -> tenferro_runtime::runtime::contract::identity::EngineId"
            ];
            scope: "extension authoring inside a caller's eager session: the targeted execution entry, the in-place admission step, and the placement accessors of `EagerExtensionTarget`";
            category: "eager boundary | extension authoring";
            owner_module: "tenferro_ad::extension";
            distinct_from: "backend_id";
            reason: "#3199: an operation-family crate owns the eager execution of its own extension op, so it needs the entry that runs an op in a session the caller already opened (`apply_eager_with_targeted_extension_in_session`), the admission check an in-place kernel applies before taking storage (`prepare_eager_in_place_input`, which takes the session and refuses a tracked, captured or foreign-runtime input before the module factory runs), and the engine the session granted as a typed target (three accessors on `EagerExtensionTarget`, whose fields are private: `backend_kind` is the backend family an extension switches its module on, distinct from the existing `backend_id`, the identity of one registered backend). They are a session-lifecycle boundary and a placement descriptor, not tensor operations: none has an operand and destination pair of the grammar, and the session already carries the engine";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad `src/extension/tests.rs` (`eager_extension_targeted_install_and_execution_reuse_the_borrowed_session`, `targeted_session_entry_refuses_a_foreign_session_before_the_factory`, `targeted_session_entry_records_tracked_operands_and_capture`, `in_place_preparation_refuses_a_foreign_session_before_the_factory`, `in_place_preparation_refuses_inputs_during_trace_capture`) and the doctests of both functions";
            exit_condition: "the two entries move onto `EagerSession` methods and the target accessors fold into the execution context they describe";
            status: retained;
        }
        E15 {
            symbols: [
                "pub fn tenferro_ad::extension::record_eager_in_session(&mut tenferro_ad::EagerSession<'_>, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor], alloc::vec::Vec<tenferro_tensor::types::Tensor>) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>"
            ];
            scope: "recording an extension op from outputs the caller already computed in its eager session";
            category: "eager boundary | extension authoring";
            owner_module: "tenferro_ad::extension";
            reason: "#3232: an op whose output extents depend on input values can build its payload only after its kernel ran, so the executing entries would run it twice; this entry records the op with the caller's outputs after validating inputs, engine ingress, pure and all-fresh declarations, output metadata against `infer_output_meta`, output placement and, when it records, the family's module registration. It executes nothing and is not a tensor operation of the grammar";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad `tests/integration/record_eager_extension.rs`, `src/extension/tests.rs` (`record_entry_follows_tracking_capture_and_no_grad`) and the function's doctest";
            exit_condition: "the entry moves onto an `EagerSession` method with the other extension-authoring entries";
            status: retained;
        }
        E16 {
            symbols: [
                "pub const fn tenferro_ad::semantic_extension::SemanticLinearizeRequest<'a>::rule_set(self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet",
                "pub const fn tenferro_ad::semantic_extension::SemanticLinearTransposeRequest<'a>::rule_set(&self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet",
                "pub const fn tenferro_ad::semantic_extension::SemanticPrimalVjpRequest<'a>::rule_set(&self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet"
            ];
            scope: "the active semantic extension rule set, exposed on the three extension AD rule requests";
            category: "extension AD | rule request accessor";
            owner_module: "tenferro_ad::semantic_extension";
            reason: "#3231 (F4 of #2691): a rule derives its pullback from its linearization by running `semantic_vjp`/`semantic_jvp` on a sub-program, which needs the rule set of the transform that dispatched it. The accessor reads a request field; it is not a tensor operation of the grammar";
            verification: "scripts/check-api-registry-conformance.py; tenferro-ad `tests/integration/semantic_rule_set_subprogram.rs` (VJP against a hand-written transpose and dot-product tests for f64 and c64, `grad(grad)` and `jvp(grad)`, `MissingRule` naming the inner family, inactive inputs), `src/semantic_extension/tests.rs` and the accessors' doctests";
            exit_condition: "kept while extension AD rules receive request structs";
            status: retained;
        }
        E17 {
            symbols: [
                "pub fn tenferro_ad::semantic_extension::SemanticLinearTransposeRule::residual_mask_for_op(&self, &dyn tenferro_ops::ext_op::ExtensionOp) -> tenferro_ops::primitive_rules::ResidualSpec",
                "pub fn tenferro_ad::semantic_extension::SemanticPrimalVjpRule::residual_mask_for_op(&self, &dyn tenferro_ops::ext_op::ExtensionOp) -> tenferro_ops::primitive_rules::ResidualSpec"
            ];
            scope: "per-payload residual mask declaration on the two reverse-mode extension AD rule traits";
            category: "extension AD | rule trait declaration";
            owner_module: "tenferro_ad::semantic_extension";
            reason: "#3281: a multi-op extension family whose payloads need different residuals (such as `tenferro-special`'s I0e/I1e in `tenferro-sci-rs#3275`) overrides `residual_mask_for_op` instead of widening the family-wide `residual_mask()`; the default delegates to `residual_mask()`. It declares residual metadata on an AD rule trait, not a tensor operation of the grammar";
            verification: "scripts/check-api-registry-conformance.py; scripts/check-api-added-names.py; tenferro-ad `residual_audit` tests (`extension_residual_mask_can_depend_on_the_op_payload`, `extension_residual_mask_for_op_applies_to_linear_transpose_dispatch`) and both methods' doctests";
            exit_condition: "kept while extension AD rule traits declare per-payload residual masks alongside family-wide residual_mask()";
            status: retained;
        }
    }
}
