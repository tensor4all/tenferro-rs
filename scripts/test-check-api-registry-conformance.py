#!/usr/bin/env python3
"""Self-test of scripts/check-api-registry-conformance.py (#2602) and
scripts/check-api-added-names.py (#3017).

Each case synthesizes a conforming surface from the `api_ops!` registries
themselves (there are no committed snapshot files, #2663), reintroduces one
forbidden shape exactly as `cargo public-api` would render it after a
regeneration, and requires the conformance check to fail. The unmodified
baseline must pass.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_api_registry_conformance", ROOT / "scripts/check-api-registry-conformance.py"
)
assert SPEC and SPEC.loader
CHECKER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKER
SPEC.loader.exec_module(CHECKER)

R = "tenferro_runtime::error::Result"
ET = "tenferro_ad::EagerTensor"
T = "tenferro_tensor::types::Tensor"
EXEC = "&mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine"
ENGINE = "&mut dyn tenferro_tensor::backend::Engine"
SESSION = "pub fn tenferro_ad::EagerSession<'_>::"
GRAD_SIG = f"{SESSION}grad(&mut self, &{ET}, &{ET}) -> {R}<{ET}>"
BACKWARD_SIG = f"{SESSION}backward(&mut self, &{ET}) -> {R}<()>"

# Lines that must each fail the check when added to a regenerated snapshot.
REINTRODUCED = {
    "legacy engine-taking backward": f"pub fn tenferro_ad::EagerTensor::backward(&self, {EXEC}) -> {R}<()>",
    "legacy engine-taking runtime grad": f"pub fn tenferro_ad::EagerRuntime::grad(&alloc::sync::Arc<Self>, {EXEC}, &{ET}, &{ET}) -> {R}<{ET}>",
    "legacy tensor detach": f"pub fn tenferro_ad::EagerTensor::detach(&self, {ENGINE}) -> {R}<Self>",
    "duplicate copy alias on the tensor": f"pub fn tenferro_ad::EagerTensor::to_tensor(&self, {ENGINE}) -> {R}<{T}>",
    "duplicate copy alias on the session": f"{SESSION}to_tensor(&mut self, &{ET}) -> {R}<{T}>",
    "re-exported duplicate copy alias": f"pub fn tenferro_ad::eager::EagerTensor::duplicate_value(&self, {ENGINE}) -> {R}<{T}>",
    "second engine accessor": f"{SESSION}backend_session(&mut self) -> {ENGINE}",
    "engine-free tensor leaf alias": f"pub fn tenferro_ad::EagerTensor::from_tensor_in({T}, alloc::sync::Arc<tenferro_ad::EagerRuntime>) -> {R}<Self>",
    "engine argument on a session method": f"{SESSION}exp_on(&mut self, &{ET}, {ENGINE}) -> {R}<{ET}>",
    "engine-taking free function over eager tensors": f"pub fn tenferro_ad::eager::run_eager({EXEC}, &[&{ET}]) -> {R}<{ET}>",
    # Shapes from the independent review: an excepted name with an engine
    # argument, a changed accessor type, generic/where/concrete engines, other
    # engine traits, copy aliases outside the vocabulary, `pub unsafe fn`.
    "engine argument under an excepted name": f"pub fn tenferro_ad::EagerRuntime::variable_from(&alloc::sync::Arc<Self>, {EXEC}, {T}) -> {R}<{ET}>",
    "engine argument on an _optional form": f"{SESSION}grad_optional(&mut self, {EXEC}, &{ET}, &{ET}) -> {R}<core::option::Option<{ET}>>",
    "accessor returning the other engine type": f"{SESSION}engine(&mut self) -> {ENGINE}",
    "engine as a generic bound": f"pub fn tenferro_ad::EagerTensor::reduce<E: tenferro_runtime::runtime::machinery::engine::ExecutionEngine + ?Sized>(&self, &mut E) -> {R}<{ET}>",
    "engine in a where clause": f"pub fn tenferro_ad::EagerTensor::reduce<E>(&self, &mut E) -> {R}<{ET}> where E: tenferro_runtime::runtime::machinery::engine::ExecutionEngine",
    "concrete engine type": f"pub fn tenferro_ad::EagerTensor::sum_on(&self, &mut tenferro_cpu::CpuEngine) -> {R}<{ET}>",
    "other engine trait": f"pub fn tenferro_ad::EagerTensor::sum_on(&self, &mut dyn tenferro_runtime::ExtensionEngine) -> {R}<{ET}>",
    "copy alias outside the vocabulary": f"{SESSION}copy(&mut self, &{ET}) -> {R}<{T}>",
    "copy alias named clone_value": f"{SESSION}clone_value(&mut self, &{ET}) -> {R}<{T}>",
    "unsafe copy alias": f"pub unsafe fn tenferro_ad::EagerTensor::to_tensor(&self, {ENGINE}) -> {R}<{T}>",
    "copy alias with a non-runtime error type": f"{SESSION}snapshot(&mut self, &{ET}) -> core::result::Result<{T}, tenferro_ad::OtherError>",
    # Retired registry entries (#2685). The first is a linalg free function and
    # the second a trait method of another family; both are `status: retired`.
    "reintroduced retired linalg function": (
        "pub fn tenferro_linalg::svd_with_exec(&tenferro_tensor::types::Tensor, "
        f"{ENGINE}) -> {R}<{T}>"
    ),
    "reintroduced retired einsum trait method": (
        "pub fn tenferro_einsum::TraceContextEinsumExt::einsum(&self, "
        "&tenferro_einsum::TracedTensor, &str) -> "
        "tenferro_runtime::error::Result<tenferro_einsum::TracedTensor>"
    ),
}

# `status: retired` tombstones that the negative fixtures reintroduce.
RETIRED_LINALG = "tenferro_linalg::svd_with_exec"
RETIRED_EINSUM_TRAIT_METHOD = "tenferro_einsum::TraceContextEinsumExt::einsum"


def baseline_surface(tmp: pathlib.Path) -> pathlib.Path:
    """A conforming surface synthesized from the parsed registries.

    Rule 1 applies per profile, so every declared signature of a crate goes
    into each profile of that crate; rule 4 requires every `tenferro_ad`
    exception line in every `tenferro-ad*.txt` profile. `tenferro-linalg.txt`
    carries the declared `tenferro_linalg::` signatures in both of its profiles,
    and the extension-trait case below edits it.
    """
    reg = CHECKER.parse_registries(ROOT)
    surface = tmp / "surface"
    surface.mkdir()
    # Empty profiles for the crates whose retired entries the negative fixtures
    # reintroduce. No registry declares a `tenferro_linalg::` or
    # `tenferro_einsum::` compiled signature, so the files would otherwise not
    # exist; `tenferro-linalg` also has a second (autodiff+cuda) profile.
    profiles: dict[str, list[str]] = {
        "tenferro-linalg.txt": [],
        "tenferro-linalg+autodiff-cuda.txt": [],
        "tenferro-einsum.txt": [],
    }
    for sig in reg.signatures:
        crate = CHECKER.fn_crate(sig)
        assert crate is not None, f"unparsed registry signature: {sig}"
        profiles.setdefault(f"{crate.replace('_', '-')}.txt", []).append(sig)
    ad = sorted(
        s
        for s in list(reg.signatures) + list(reg.exception_lines)
        if CHECKER.fn_crate(s) == "tenferro_ad"
    )
    # Any bare-path `tenferro_ad` exception symbol must be a public function of
    # each profile.
    ad += sorted(f"pub fn {s}(&self)" for s in reg.exceptions if s.startswith("tenferro_ad::"))
    for profile in ("tenferro-ad.txt", "tenferro-ad+cuda.txt"):
        profiles[profile] = list(ad)
    # Rule 1 applies per profile: the autodiff+cuda profile of `tenferro-linalg` carries the same
    # declared signatures as its default profile.
    profiles["tenferro-linalg+autodiff-cuda.txt"] = list(profiles["tenferro-linalg.txt"])
    for name, lines in profiles.items():
        (surface / name).write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
    return surface


def edit(path: pathlib.Path, add: list[str] = (), remove: list[str] = ()) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    for r in remove:
        assert r in lines, f"fixture line not in {path.name}: {r}"
        lines = [line for line in lines if line != r]
    lines.extend(add)
    path.write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")


def errors_after(add: list[str] = (), remove: list[str] = (), file: str = "tenferro-ad.txt") -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        surface = baseline_surface(pathlib.Path(tmp))
        edit(surface / file, add=add, remove=remove)
        return CHECKER.check(surface, ROOT)


def test_baseline_surface_conforms() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        surface = baseline_surface(pathlib.Path(tmp))
        assert CHECKER.check(surface, ROOT) == []


def test_reintroduced_shapes_fail_in_every_profile() -> None:
    for profile in ("tenferro-ad.txt", "tenferro-ad+cuda.txt"):
        for label, line in REINTRODUCED.items():
            errors = errors_after(add=[line], file=profile)
            assert errors, f"{label} in {profile} passed the conformance check:\n  {line}"


def test_extension_trait_method_on_the_session_is_in_scope() -> None:
    trait = "tenferro_linalg::EagerLinalgOps"
    errors = errors_after(
        add=[
            f"impl {trait} for tenferro_ad::EagerSession<'_>",
            f"pub fn {trait}::to_tensor(&mut self, &{ET}) -> {R}<{T}>",
        ],
        file="tenferro-linalg.txt",
    )
    assert any("undeclared eager entry point" in e for e in errors), errors


def test_trait_impl_with_where_clause_is_attributed() -> None:
    trait = "tenferro_ad::SomeExt"
    errors = errors_after(
        add=[
            f"impl<T> {trait} for tenferro_ad::EagerTensor where T: core::marker::Send",
            f"pub fn {trait}::to_tensor(&self, {ENGINE}) -> {R}<{T}>",
        ]
    )
    assert any("undeclared eager entry point" in e for e in errors), errors


def test_missing_declared_signature_fails() -> None:
    errors = errors_after(remove=[GRAD_SIG])
    assert any("missing declared signature of `grad`" in e for e in errors), errors


def test_changed_declared_signature_fails() -> None:
    changed = BACKWARD_SIG.replace("(&mut self, ", f"(&mut self, {EXEC}, ")
    errors = errors_after(add=[changed], remove=[BACKWARD_SIG], file="tenferro-ad+cuda.txt")
    assert any("missing declared signature of `backward`" in e for e in errors), errors
    assert any("names an engine" in e for e in errors), errors


def test_stale_exception_symbol_fails() -> None:
    line = f"pub fn tenferro_ad::GradientValue::to_tensor(&self, {ENGINE}) -> {R}<{T}>"
    errors = errors_after(remove=[line])
    assert any("exception E12 lists a signature that is not public" in e for e in errors), errors


E16_RULE_SET_SIGS = (
    "pub const fn tenferro_ad::semantic_extension::SemanticLinearizeRequest<'a>::rule_set(self)"
    " -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet",
    "pub const fn tenferro_ad::semantic_extension::SemanticLinearTransposeRequest<'a>::rule_set(&self)"
    " -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet",
    "pub const fn tenferro_ad::semantic_extension::SemanticPrimalVjpRequest<'a>::rule_set(&self)"
    " -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet",
)


def test_missing_e16_const_fn_exception_fails() -> None:
    for profile in ("tenferro-ad.txt", "tenferro-ad+cuda.txt"):
        for sig in E16_RULE_SET_SIGS:
            errors = errors_after(remove=[sig], file=profile)
            assert any(
                "exception E16 lists a signature that is not public" in e and sig in e
                for e in errors
            ), (profile, sig, errors)


def test_altered_e16_const_fn_exception_fails() -> None:
    # Dropping `const` from a `pub const fn` exception must fail.
    for sig in E16_RULE_SET_SIGS:
        non_const = sig.replace("pub const fn ", "pub fn ", 1)
        errors = errors_after(add=[non_const], remove=[sig])
        assert any(
            "exception E16 lists a signature that is not public" in e and sig in e
            for e in errors
        ), (sig, errors)
    # Changing receiver or return type must also fail.
    sig = E16_RULE_SET_SIGS[0]
    changed_receiver = sig.replace("(self)", "(&self)")
    errors = errors_after(add=[changed_receiver], remove=[sig])
    assert any("exception E16 lists a signature that is not public" in e for e in errors), errors
    changed_return = sig.replace("SemanticExtensionRuleSet", "()")
    errors = errors_after(add=[changed_return], remove=[sig])
    assert any("exception E16 lists a signature that is not public" in e for e in errors), errors


def test_changed_modifier_on_pub_fn_exception_fails() -> None:
    # Changing a `pub fn` exception to `pub unsafe fn` must fail both rule 2 and rule 4.
    sig = f"pub fn tenferro_ad::EagerTensor::grad(&self) -> {R}<core::option::Option<tenferro_ad::GradientValue>>"
    unsafe_sig = sig.replace("pub fn ", "pub unsafe fn ", 1)
    errors = errors_after(add=[unsafe_sig], remove=[sig])
    assert any("undeclared eager entry point" in e for e in errors), errors
    assert any("exception E12 lists a signature that is not public" in e for e in errors), errors


def test_retired_symbol_with_const_or_unsafe_modifier_still_fails() -> None:
    for prefix in ("pub const fn ", "pub unsafe fn "):
        line = REINTRODUCED["reintroduced retired linalg function"].replace("pub fn ", prefix, 1)
        errors = errors_after(add=[line], file="tenferro-linalg.txt")
        assert any("retired registry entry E08" in e for e in errors), (prefix, errors)


def test_const_fn_declared_signature_is_checked_verbatim() -> None:
    const_sig = "pub const fn tenferro_fixture::Widget::tag(&self) -> u32"
    fixture_registry = (
        "api_ops! {\n"
        "    family: fixture;\n"
        "    op tag {\n"
        f'        signature eager: "{const_sig}";\n'
        "    }\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        root = tmp_path / "root"
        reg_path = root / "crates/tenferro-fixture/src/api/registry.rs"
        reg_path.parent.mkdir(parents=True)
        reg_path.write_text(fixture_registry, encoding="utf-8")
        surface = tmp_path / "surface"
        surface.mkdir()
        profile = surface / "tenferro-fixture.txt"

        profile.write_text(const_sig + "\n", encoding="utf-8")
        assert CHECKER.check(surface, root) == []

        # Dropping `const` must fail rule 1.
        profile.write_text(const_sig.replace("pub const fn ", "pub fn ", 1) + "\n", encoding="utf-8")
        errors = CHECKER.check(surface, root)
        assert any("missing declared signature of `tag`" in e for e in errors), errors

        # Removing the function altogether must fail rule 1.
        profile.write_text("\n", encoding="utf-8")
        errors = CHECKER.check(surface, root)
        assert any("missing declared signature of `tag`" in e for e in errors), errors


def test_retired_entries_are_tombstones_not_allowances() -> None:
    reg = CHECKER.parse_registries(ROOT)
    assert reg.retired[RETIRED_LINALG][0] == "E08"
    assert reg.retired[RETIRED_EINSUM_TRAIT_METHOD][0] == "E07"
    # A retired row permits nothing: it is not a name or signature exception.
    assert RETIRED_LINALG not in reg.exceptions
    assert RETIRED_LINALG not in reg.exception_lines
    assert RETIRED_EINSUM_TRAIT_METHOD not in reg.exceptions
    assert RETIRED_EINSUM_TRAIT_METHOD not in reg.exception_lines


def test_reintroduced_retired_symbols_fail_in_their_own_profiles() -> None:
    for label, line in REINTRODUCED.items():
        if not label.startswith("reintroduced retired"):
            continue
        profile = (
            "tenferro-linalg.txt"
            if "linalg" in label
            else "tenferro-einsum.txt"
        )
        errors = errors_after(add=[line], file=profile)
        entry = "E08" if "linalg" in label else "E07"
        assert any(
            f"retired registry entry {entry} is public in this profile" in e
            for e in errors
        ), (label, errors)


def test_retired_linalg_function_fails_in_every_profile() -> None:
    line = REINTRODUCED["reintroduced retired linalg function"]
    for profile in ("tenferro-linalg.txt", "tenferro-linalg+autodiff-cuda.txt"):
        errors = errors_after(add=[line], file=profile)
        assert any(RETIRED_LINALG in e and profile in e for e in errors), (profile, errors)


def test_retired_free_function_is_matched_after_a_move() -> None:
    # A move or a re-export changes the rendered module path, not the symbol.
    line = f"pub fn tenferro_linalg::with_exec::svd_with_exec(&{T}, {ENGINE}) -> {R}<{T}>"
    errors = errors_after(add=[line], file="tenferro-linalg.txt")
    assert any("retired registry entry E08" in e for e in errors), errors


def test_retired_trait_method_is_matched_without_the_module_path() -> None:
    trait = "tenferro_einsum::TraceContextEinsumExt"
    errors = errors_after(
        add=[
            f"impl {trait} for tenferro_ad::EagerSession<'_>",
            f"pub fn {trait}::einsum(&mut self, &{ET}, &str) -> {R}<{ET}>",
        ]
    )
    assert any("retired registry entry E07" in e for e in errors), errors


def test_retired_trait_method_allows_a_different_owner() -> None:
    # A legitimate same-named method on another trait is not the tombstone.
    line = (
        "pub fn tenferro_einsum::EinsumOps::einsum(&self, "
        "&tenferro_einsum::TracedTensor, &str) -> "
        "tenferro_runtime::error::Result<tenferro_einsum::TracedTensor>"
    )
    errors = errors_after(add=[line], file="tenferro-einsum.txt")
    assert errors == [], errors


# --- new public names (#3017): scripts/check-api-added-names.py ------------

NAMES_SPEC = importlib.util.spec_from_file_location(
    "check_api_added_names", ROOT / "scripts/check-api-added-names.py"
)
assert NAMES_SPEC and NAMES_SPEC.loader
NAMES = importlib.util.module_from_spec(NAMES_SPEC)
sys.modules[NAMES_SPEC.name] = NAMES
NAMES_SPEC.loader.exec_module(NAMES)

TR = "tenferro_tensor::error::Result"
TENSOR = "tenferro_tensor::types::Tensor"
READ = "tenferro_tensor::types::TensorRead<'_>"
LINALG_OPS = "tenferro_linalg::LinalgOps"
BACKEND = "tenferro_linalg::provider::LinalgBackend"

# A small merge-base surface: one registry trait, one provider trait, one user
# type with an existing non-registry method, and the names the stem check
# compares against (`norm`, `svd`, `svdvals`).
BASE_SURFACE = {
    "tenferro-linalg.txt": [
        "pub mod tenferro_linalg",
        f"pub trait {LINALG_OPS}: tenferro_tensor::view::AsView",
        f"pub fn {LINALG_OPS}::svd(&self, {ENGINE}) -> {TR}<()>",
        f"pub fn {LINALG_OPS}::svdvals(&self, {ENGINE}) -> {TR}<()>",
        f"pub trait {BACKEND}: tenferro_tensor::backend::Engine",
        f"pub fn {BACKEND}::svd_read(&mut self, {READ}) -> {TR}<()>",
        f"pub fn {BACKEND}::svd_full(&mut self, &{TENSOR}) -> {TR}<()>",
    ],
    "tenferro-tensor.txt": [
        "pub mod tenferro_tensor",
        f"pub struct {TENSOR}",
        f"impl {TENSOR}",
        f"pub fn {TENSOR}::norm(&self, {ENGINE}) -> {TR}<{TENSOR}>",
        f"pub fn {TENSOR}::legacy_helper(&self) -> usize",
        f"pub fn tenferro_tensor::types::legacy_free({ENGINE}) -> usize",
        f"impl core::clone::Clone for {TENSOR}",
        f"pub fn {TENSOR}::clone(&self) -> Self",
    ],
}

# Exception rows of a fixture registry, next to the real registries: the
# stem check runs on names an exception row admits.
FIXTURE_REGISTRY = """\
api_ops! {
    family: fixture;

    exceptions {
        E90 {
            symbols: ["tenferro_tensor::Tensor::norm_full"];
            scope: "s"; category: "c"; owner_module: "m"; reason: "r";
            verification: "v"; exit_condition: "kept";
            status: retained;
        }
        E91 {
            symbols: ["tenferro_tensor::Tensor::svd_values"];
            scope: "s"; category: "c"; owner_module: "m"; reason: "r";
            verification: "v"; exit_condition: "kept";
            status: retained;
        }
        E92 {
            symbols: ["tenferro_tensor::Tensor::svdval"];
            scope: "s"; category: "c"; owner_module: "m"; reason: "r";
            verification: "v"; exit_condition: "kept";
            status: retained;
        }
        E93 {
            symbols: ["tenferro_tensor::Tensor::svdvalz"];
            scope: "s"; category: "c"; owner_module: "m"; reason: "one value per batch, not the vector";
            verification: "v"; exit_condition: "kept";
            status: retained;
            distinct_from: "svdvals";
        }
        E94 {
            symbols: ["tenferro_tensor::Tensor::norm_checked"];
            scope: "s"; category: "c"; owner_module: "m"; reason: "r";
            verification: "v"; exit_condition: "kept";
            status: retained;
            alias_of: "norm";
        }
    }
}
"""


def names_root(tmp: pathlib.Path) -> pathlib.Path:
    """The real registries plus the fixture registry."""
    root = tmp / "root"
    for path in ROOT.glob("crates/*/src/api/registry.rs"):
        dest = root / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    fixture = root / "crates/fixture/src/api/registry.rs"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(FIXTURE_REGISTRY, encoding="utf-8")
    return root


def write_surface(directory: pathlib.Path, profiles: dict[str, list[str]]) -> pathlib.Path:
    directory.mkdir(parents=True)
    for name, lines in profiles.items():
        # cargo public-api renders a tree: a trait or impl line, then its items.
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def name_errors(
    added: dict[str, list[str]],
    replace: dict[str, list[str]] | None = None,
    grandfathered: dict[str, list[str]] | None = None,
) -> list[str]:
    base = {name: list(lines) for name, lines in BASE_SURFACE.items()}
    for name, lines in (grandfathered or {}).items():
        base.setdefault(name, []).extend(lines)
    head = {name: list(lines) for name, lines in base.items()}
    for name, lines in (replace or {}).items():
        head[name] = list(lines)
    for name, lines in added.items():
        head.setdefault(name, []).extend(lines)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        base_dir = write_surface(tmp / "base", base)
        head_dir = write_surface(tmp / "head", head)
        return NAMES.check(base_dir, head_dir, names_root(tmp))


def tensor_method(name: str) -> list[str]:
    return [f"impl {TENSOR}", f"pub fn {TENSOR}::{name}(&self) -> usize"]


def hook(name: str) -> list[str]:
    return [
        f"pub trait {BACKEND}: tenferro_tensor::backend::Engine",
        f"pub fn {BACKEND}::{name}(&mut self, {READ}) -> {TR}<()>",
    ]


def test_names_unchanged_surface_passes() -> None:
    assert name_errors({}) == []


def test_names_generated_spelling_passes() -> None:
    # `svd_with` and `svd_into` are generated by the linalg registry.
    errors = name_errors(
        {
            "tenferro-linalg.txt": [
                f"pub trait {LINALG_OPS}: tenferro_tensor::view::AsView",
                f"pub fn {LINALG_OPS}::svd_with(&self, &tenferro_linalg::SvdOptions, {ENGINE}) -> {TR}<()>",
                f"pub fn {LINALG_OPS}::cholesky(&self, {ENGINE}) -> {TR}<()>",
            ]
        }
    )
    assert errors == [], errors


def test_names_exception_row_passes() -> None:
    # E18 of the runtime registry admits `CpuEngine::copy_into`.
    errors = name_errors(
        {
            "tenferro-cpu.txt": [
                "pub struct tenferro_cpu::CpuEngine",
                "impl tenferro_cpu::CpuEngine",
                "pub fn tenferro_cpu::CpuEngine::copy_into(&mut self, &A, &mut B) -> "
                f"{TR}<()>",
            ]
        }
    )
    assert errors == [], errors


def test_names_valid_provider_hooks_pass() -> None:
    for name in ("matrix_exp_read", "svd_read_into", "svd_read_into_accum"):
        errors = name_errors({"tenferro-linalg.txt": hook(name)})
        assert errors == [], (name, errors)


def test_names_hand_written_non_registry_item_fails() -> None:
    errors = name_errors({"tenferro-tensor.txt": tensor_method("frobnicate")})
    assert any("Tensor::frobnicate` is not generated" in e for e in errors), errors
    # A free function too, and a name a registry generates for another trait.
    errors = name_errors(
        {
            "tenferro-tensor.txt": [
                f"pub fn tenferro_tensor::types::frobnicate({ENGINE}) -> usize",
                *tensor_method("svd_with"),
            ]
        }
    )
    assert any("tenferro_tensor::frobnicate` is not generated" in e for e in errors), errors
    assert any("Tensor::svd_with` is not generated" in e for e in errors), errors


def test_names_provider_hook_outside_the_grammar_fails() -> None:
    for name in ("svd_with_options", "svd_fast", "read"):
        errors = name_errors({"tenferro-linalg.txt": hook(name)})
        assert any("does not match the hook grammar" in e for e in errors), (name, errors)


def test_names_second_spelling_fails_without_declaration() -> None:
    # `norm_full` next to `norm`; `svd_values` next to `svdvals` (synonym table).
    errors = name_errors({"tenferro-tensor.txt": tensor_method("norm_full")})
    assert any("second spelling of `norm`" in e and "E90" in e for e in errors), errors
    errors = name_errors({"tenferro-tensor.txt": tensor_method("svd_values")})
    assert any("second spelling of `svdvals`" in e for e in errors), errors
    # A hook whose `op` carries retired vocabulary: `svd_full_read` is `svd`.
    errors = name_errors({"tenferro-linalg.txt": hook("svd_full_read")})
    assert any("second spelling of `svd`" in e for e in errors), errors


def test_names_near_name_fails_without_and_passes_with_declaration() -> None:
    errors = name_errors({"tenferro-tensor.txt": tensor_method("svdval")})
    assert any("near name of `svdvals`" in e and "E92" in e for e in errors), errors
    # E93 declares `distinct_from: "svdvals"`, E94 `alias_of: "norm"`.
    assert name_errors({"tenferro-tensor.txt": tensor_method("svdvalz")}) == []
    assert name_errors({"tenferro-tensor.txt": tensor_method("norm_checked")}) == []


def test_names_hook_stem_no_base_name_is_not_a_second_spelling() -> None:
    # #3017 review: `try_wobble` strips to `wobble` and `zzzeta_values` to
    # `zzzeta_vals` (synonym table), and neither is a name of the base surface,
    # so the strip is not a second spelling of anything and the suggested
    # `distinct_from` must not name a symbol that does not exist.
    for name in ("try_wobble_read", "zzzeta_values_read"):
        errors = name_errors({"tenferro-linalg.txt": hook(name)})
        assert errors == [], (name, errors)
    # The same strip next to a name the base does spell still fails, and names
    # that name: `svd_values` -> `svd_vals` -> the existing `svdvals`.
    errors = name_errors({"tenferro-linalg.txt": hook("svd_values_read")})
    assert any(
        "second spelling of `svdvals`" in e and 'distinct_from: "svdvals"' in e for e in errors
    ), errors


def test_names_existing_items_are_grandfathered() -> None:
    # A moved module path and a changed signature are not added names.
    moved = [
        line.replace(
            f"{TENSOR}::legacy_helper(&self)",
            f"{TENSOR}::legacy_helper(&self, u8)",
        ).replace("tenferro_tensor::types::legacy_free", "tenferro_tensor::backend::legacy_free")
        for line in BASE_SURFACE["tenferro-tensor.txt"]
    ]
    assert name_errors({}, replace={"tenferro-tensor.txt": moved}) == []


def test_names_trait_impl_methods_are_not_new_names() -> None:
    errors = name_errors(
        {
            "tenferro-tensor.txt": [
                f"impl core::fmt::Display for {TENSOR}",
                f"pub fn {TENSOR}::fmt(&self, &mut core::fmt::Formatter<'_>) -> core::fmt::Result",
                f"impl core::ops::arith::Add for &{TENSOR}",
                f"pub fn &{TENSOR}::add(self, &{TENSOR}) -> {TENSOR}",
            ]
        }
    )
    assert errors == [], errors


def test_names_internal_crates_are_out_of_scope() -> None:
    errors = name_errors(
        {"tenferro-internal-ops.txt": ["pub fn tenferro_internal_ops::frobnicate() -> usize"]}
    )
    assert errors == [], errors


def test_names_reexport_of_a_function_is_added() -> None:
    # #3020 review: `cargo public-api` renders a re-export as `pub use`, which
    # the `pub fn` prefix never matched, so a name could be added to a
    # user-facing crate by re-export alone.
    reexport = "pub use tenferro_tensor::normalize_all_axes"
    errors = name_errors({"tenferro-runtime.txt": [reexport]})
    assert any(
        "added public re-export" in e and "`tenferro_runtime::normalize_all_axes`" in e
        for e in errors
    ), errors
    # The same line in the base is grandfathered.
    errors = name_errors(
        {"tenferro-runtime.txt": [reexport]}, grandfathered={"tenferro-runtime.txt": [reexport]}
    )
    assert errors == [], errors
    # A re-export of a type is not a name of the function grammar.
    errors = name_errors({"tenferro-runtime.txt": ["pub use tenferro_tensor::Tensor"]})
    assert errors == [], errors
    # A name this surface does not declare, from a crate outside USER_CRATES
    # (`cudarc`, `threadteam`), is that crate's name, not ours.
    errors = name_errors({"tenferro-runtime.txt": ["pub use cudarc::driver::DeviceSlice"]})
    assert errors == [], errors


def test_names_cross_crate_prelude_reexport_fails() -> None:
    # A provider trait re-exported from another crate into a prelude renders as
    # `pub use`, so the `pub trait` rule of decision (a) used to miss it.
    errors = name_errors(
        {"tenferro-runtime.txt": ["pub use tenferro_linalg::prelude::LinalgBackend"]}
    )
    assert any(
        "provider trait `LinalgBackend` is re-exported under a prelude" in e for e in errors
    ), errors
    errors = name_errors({"tenferro-runtime.txt": ["pub use tenferro_ad::prelude::Tensor"]})
    assert errors == [], errors


def test_names_provider_trait_in_a_prelude_fails() -> None:
    errors = name_errors(
        {
            "tenferro-linalg.txt": [
                "pub trait tenferro_linalg::prelude::LinalgBackend: tenferro_tensor::backend::Engine",
            ]
        }
    )
    assert any("provider trait `LinalgBackend` is rendered under a prelude" in e for e in errors), errors
    # `Engine` is the `exec` type of the grammar and stays in the preludes.
    errors = name_errors(
        {
            "tenferro-tensor.txt": [
                "pub trait tenferro_tensor::backend::Engine",
                "pub trait tenferro_tensor::prelude::Engine",
            ]
        }
    )
    assert errors == [], errors


def test_names_report_mode_lists_without_failing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        surface = write_surface(
            tmp / "surface",
            {
                "tenferro-linalg.txt": BASE_SURFACE["tenferro-linalg.txt"],
                "tenferro-tensor.txt": BASE_SURFACE["tenferro-tensor.txt"] + tensor_method("svd_values"),
            },
        )
        out = NAMES.report(surface, names_root(tmp))
    assert "provider hook outside the grammar: 1" in out, out  # svd_full
    assert "not generated, excepted or a hook: 3" in out, out  # norm, legacy_helper, legacy_free
    assert "second spelling: 1" in out, out  # svd_values


# --- the snapshot profiles against the crate set (#3017 review) -------------

SNAPSHOT = ROOT / "scripts/api-snapshot.sh"


def snapshot_profiles() -> dict[str, set[str]]:
    """crate -> feature sets of the `<crate> <suffix> <features>` COMBOS rows."""
    text = SNAPSHOT.read_text(encoding="utf-8")
    block = text.split("COMBOS=(", 1)[1].split("\n)", 1)[0]
    profiles: dict[str, set[str]] = {}
    for row in re.finditer(r'^\s*"(\S+) (\S+) (\S+)"', block, re.M):
        crate, _suffix, features = row.groups()
        profiles.setdefault(crate, set()).add(features)
    return profiles


def published_crates() -> set[str]:
    """Root-workspace packages, less `publish = false` and the proc-macro crate."""
    crates = set()
    for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        text = manifest.read_text(encoding="utf-8")
        name = re.search(r'^name = "([^"]+)"', text, re.M)
        if name is None:
            continue
        if re.search(r"^publish = false", text, re.M):
            continue
        # rustdoc emits no JSON for a proc-macro crate (api/README.md).
        if re.search(r"^proc-macro = true", text, re.M):
            continue
        crates.add(name.group(1))
    return crates


def test_snapshot_profiles_cover_every_published_crate() -> None:
    # #3017 review: the gate only sees the profiles this script generates, so a
    # published crate without a COMBOS row is silently outside it (tenferro-mpi
    # was). The published crate set and the gate's user-facing list must both be
    # covered, so the two cannot drift again.
    profiles = snapshot_profiles()
    assert profiles, "no COMBOS row parsed from scripts/api-snapshot.sh"
    missing = sorted(published_crates() - set(profiles))
    assert missing == [], f"scripts/api-snapshot.sh COMBOS has no row for: {missing}"
    uncovered = sorted(c for c in NAMES.USER_CRATES if c.replace("_", "-") not in profiles)
    assert uncovered == [], f"check-api-added-names.py lists crates without a profile: {uncovered}"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
