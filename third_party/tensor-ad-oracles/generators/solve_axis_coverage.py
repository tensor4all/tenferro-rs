"""Deterministic size and conditioning coverage samples for solve/solve_triangular.

Shared by both the v1 case generator and the live replay validator so that the
eight additive float64 records have a single deterministic source of truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .runtime import normalize_raw_tensor_map, randn_like

SEED = 310011
RHS_COLUMNS = 3
SUPPORTED_OPS: tuple[str, ...] = ("solve", "solve_triangular")
SOURCE_COMMIT = "local-solve-axis-coverage-v1"
SOURCE_FILE = "generators/solve_axis_coverage.py"
SOURCE_FUNCTION = "build_sample"

UPSTREAM_F64_SOLVE_TOLERANCE: dict[str, float | str] = {
    "kind": "allclose",
    "rtol": 1e-3,
    "atol": 1e-5,
}


@dataclass(frozen=True)
class SolveAxisProfile:
    """Profile definition and measured condition-number gate."""

    profile: str
    n: int
    batch: tuple[int, ...]
    grade_end: float | None
    min_cond_2_gate: float
    max_cond_2_gate: float


@dataclass(frozen=True)
class SolveAxisSample:
    """Materialized inputs, probe directions, and coverage metadata for one profile."""

    op: str
    profile: SolveAxisProfile
    case_id: str
    seed: int
    inputs: dict[str, object]
    op_args: list[object]
    op_kwargs: dict[str, object]
    direction: dict[str, object]
    cotangent: dict[str, object]
    coverage: dict[str, object]
    comparison: dict[str, dict[str, float | str]]


PROFILES: tuple[SolveAxisProfile, ...] = (
    SolveAxisProfile(
        profile="n33_b2",
        n=33,
        batch=(2,),
        grade_end=None,
        min_cond_2_gate=1.0,
        max_cond_2_gate=10.0,
    ),
    SolveAxisProfile(
        profile="n100",
        n=100,
        batch=(),
        grade_end=None,
        min_cond_2_gate=1.0,
        max_cond_2_gate=10.0,
    ),
    SolveAxisProfile(
        profile="n10_k1e3",
        n=10,
        batch=(),
        grade_end=1e-3,
        min_cond_2_gate=5e2,
        max_cond_2_gate=2e3,
    ),
    SolveAxisProfile(
        profile="n10_k1e6",
        n=10,
        batch=(),
        grade_end=5e-7,
        min_cond_2_gate=1e6,
        max_cond_2_gate=4e6,
    ),
)

PROFILE_BY_NAME: dict[str, SolveAxisProfile] = {
    profile.profile: profile for profile in PROFILES
}


def case_id_for(op: str, profile_name: str) -> str:
    """Return the stable case ID for an `(op, profile)` synthetic record."""
    if op not in SUPPORTED_OPS:
        raise ValueError(f"unsupported solve axis coverage op: {op!r}")
    if profile_name not in PROFILE_BY_NAME:
        raise ValueError(f"unsupported solve axis coverage profile: {profile_name!r}")
    return f"{op}_f64_identity_axis_{profile_name}"


def is_solve_axis_coverage_record(record: dict) -> bool:
    """Return whether a published case record belongs to the solve axis cohort."""
    if record.get("op") not in SUPPORTED_OPS or record.get("family") != "identity":
        return False
    if "coverage" in record:
        return True
    case_id = record.get("case_id", "")
    return any(
        case_id == case_id_for(record["op"], profile.profile)
        for profile in PROFILES
    )


def default_comparison() -> dict[str, dict[str, float | str]]:
    """Return the upstream f64 solve cross-oracle comparison block."""
    return {
        "first_order": dict(UPSTREAM_F64_SOLVE_TOLERANCE),
        "second_order": dict(UPSTREAM_F64_SOLVE_TOLERANCE),
    }


def effective_matrix(
    torch,
    *,
    op: str,
    a,
    op_kwargs: dict[str, object] | None = None,
):
    """Return the effective matrix in stored dtype after triangle/diagonal flags."""
    if op == "solve":
        return a
    if op == "solve_triangular":
        kwargs = op_kwargs or {}
        upper = bool(kwargs.get("upper", False))
        unitriangular = bool(kwargs.get("unitriangular", False))
        eff = torch.triu(a) if upper else torch.tril(a)
        if unitriangular:
            eff = eff.clone()
            eff.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        return eff
    raise ValueError(f"unsupported solve axis coverage op: {op!r}")


def measure_cond_2_bounds(
    torch,
    *,
    op: str,
    a,
    op_kwargs: dict[str, object] | None = None,
) -> tuple[float, float]:
    """Measure `(min_cond_2, max_cond_2)` over lanes using PyTorch SVD values."""
    eff = effective_matrix(torch, op=op, a=a, op_kwargs=op_kwargs)
    singular_values = torch.linalg.svdvals(eff)
    min_sv = singular_values[..., -1]
    max_sv = singular_values[..., 0]
    cond = torch.where(
        min_sv == 0,
        torch.full_like(min_sv, float("inf")),
        max_sv / min_sv,
    )
    return float(cond.min().item()), float(cond.max().item())


def apply_observable(
    torch,
    *,
    op: str,
    inputs: dict[str, object],
    op_kwargs: dict[str, object] | None = None,
) -> dict[str, object]:
    """Evaluate the differentiable solve or solve_triangular observable."""
    a = inputs["a"]
    b = inputs["b"]
    if op == "solve":
        return {"value": torch.linalg.solve(a, b)}
    if op == "solve_triangular":
        kwargs = op_kwargs or {}
        return {
            "value": torch.linalg.solve_triangular(
                a,
                b,
                upper=bool(kwargs.get("upper", True)),
                left=bool(kwargs.get("left", True)),
                unitriangular=bool(kwargs.get("unitriangular", False)),
            )
        }
    raise ValueError(f"unsupported solve axis coverage op: {op!r}")


def observable_tuple(
    torch,
    *,
    op: str,
    input_names: tuple[str, ...],
    input_values: tuple[object, ...],
    op_kwargs: dict[str, object] | None = None,
) -> tuple[object, ...]:
    """Evaluate the observable from positional inputs for `torch.func`."""
    inputs = dict(zip(input_names, input_values, strict=True))
    output = apply_observable(torch, op=op, inputs=inputs, op_kwargs=op_kwargs)
    return tuple(output.values())


def _row_grade(torch, *, n: int, grade_end: float | None):
    if grade_end is None:
        return None
    return torch.logspace(0.0, math.log10(grade_end), n, dtype=torch.float64)


def build_sample(torch, *, op: str, profile_name: str) -> SolveAxisSample:
    """Build one deterministic synthetic sample for `(op, profile_name)`."""
    if op not in SUPPORTED_OPS:
        raise ValueError(f"unsupported solve axis coverage op: {op!r}")
    try:
        profile = PROFILE_BY_NAME[profile_name]
    except KeyError as exc:
        raise ValueError(f"unsupported solve axis coverage profile: {profile_name!r}") from exc

    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)

    n = profile.n
    batch = profile.batch
    idx = torch.arange(n, dtype=torch.float64)
    diag = torch.diag(1.0 + idx / (2.0 * n))
    if batch:
        diag = diag.expand(*batch, n, n).clone()

    perturbation = (
        (0.2 / n)
        * torch.randint(
            -48,
            49,
            (*batch, n, n),
            generator=generator,
            dtype=torch.int64,
        ).to(torch.float64)
        / 48.0
    )
    a = diag + perturbation
    if op == "solve":
        a = torch.roll(a, shifts=1, dims=-2)
        op_kwargs: dict[str, object] = {}
    else:
        a = torch.triu(a)
        op_kwargs = {
            "left": True,
            "upper": True,
            "unitriangular": False,
        }

    b = (
        torch.randint(
            -48,
            49,
            (*batch, n, RHS_COLUMNS),
            generator=generator,
            dtype=torch.int64,
        ).to(torch.float64)
        / 48.0
    )

    grade = _row_grade(torch, n=n, grade_end=profile.grade_end)
    if grade is not None:
        a = a * grade[:, None]
        b = b * grade[:, None]

    a = a.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    inputs = {"a": a, "b": b}

    da = randn_like(torch, a, generator=generator)
    db = randn_like(torch, b, generator=generator)
    if grade is not None:
        da = da * grade[:, None]
        db = db * grade[:, None]
    direction = normalize_raw_tensor_map(torch, {"a": da, "b": db})

    output = apply_observable(torch, op=op, inputs=inputs, op_kwargs=op_kwargs)
    cotangent = normalize_raw_tensor_map(
        torch,
        {
            name: randn_like(torch, tensor, generator=generator)
            for name, tensor in output.items()
        },
    )

    min_cond_2, max_cond_2 = measure_cond_2_bounds(
        torch,
        op=op,
        a=a,
        op_kwargs=op_kwargs,
    )
    if not (
        math.isfinite(min_cond_2)
        and math.isfinite(max_cond_2)
        and profile.min_cond_2_gate <= min_cond_2 <= max_cond_2 <= profile.max_cond_2_gate
    ):
        raise ValueError(
            f"{op}/{profile.profile} measured cond2 [{min_cond_2:g}, {max_cond_2:g}] "
            f"outside gate [{profile.min_cond_2_gate:g}, {profile.max_cond_2_gate:g}]"
        )

    return SolveAxisSample(
        op=op,
        profile=profile,
        case_id=case_id_for(op, profile.profile),
        seed=SEED,
        inputs=inputs,
        op_args=[],
        op_kwargs=op_kwargs,
        direction=direction,
        cotangent=cotangent,
        coverage={
            "profile": profile.profile,
            "min_cond_2": min_cond_2,
            "max_cond_2": max_cond_2,
        },
        comparison=default_comparison(),
    )


def validate_coverage_metadata(
    torch,
    record: dict,
    inputs: dict[str, object],
) -> SolveAxisProfile:
    """Validate stored coverage metadata, tensor shapes, and recomputed cond2."""
    coverage = record.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("solve axis coverage record is missing typed coverage metadata")
    profile_name = coverage.get("profile")
    if profile_name not in PROFILE_BY_NAME:
        raise ValueError(f"unsupported coverage profile: {profile_name!r}")
    profile = PROFILE_BY_NAME[profile_name]

    expected_id = case_id_for(record["op"], profile.profile)
    if record.get("case_id") != expected_id:
        raise ValueError(
            f"unexpected case_id {record.get('case_id')!r} for coverage profile {profile.profile!r}"
        )
    if record.get("dtype") != "float64":
        raise ValueError(f"solve axis coverage requires float64, got {record.get('dtype')!r}")

    a = inputs.get("a")
    b = inputs.get("b")
    if a is None or b is None:
        raise ValueError("solve axis coverage record requires both 'a' and 'b' inputs")
    if a.ndim < 2:
        raise ValueError(f"matrix 'a' must have rank >= 2, got shape {tuple(a.shape)}")
    core_shape = tuple(a.shape[-2:])
    batch_shape = tuple(a.shape[:-2])
    if core_shape != (profile.n, profile.n):
        raise ValueError(
            f"profile {profile.profile} expects matrix core {(profile.n, profile.n)}, "
            f"got {core_shape}"
        )
    if batch_shape != profile.batch:
        raise ValueError(
            f"profile {profile.profile} expects batch shape {profile.batch}, got {batch_shape}"
        )
    expected_b_shape = (*profile.batch, profile.n, RHS_COLUMNS)
    if tuple(b.shape) != expected_b_shape:
        raise ValueError(
            f"profile {profile.profile} expects RHS shape {expected_b_shape}, "
            f"got {tuple(b.shape)}"
        )

    stored_min = float(coverage["min_cond_2"])
    stored_max = float(coverage["max_cond_2"])
    if not (math.isfinite(stored_min) and math.isfinite(stored_max)):
        raise ValueError("stored coverage cond2 values must be finite")
    if stored_min > stored_max:
        raise ValueError(
            f"stored coverage min_cond_2 ({stored_min:g}) > max_cond_2 ({stored_max:g})"
        )
    if not (
        profile.min_cond_2_gate <= stored_min <= stored_max <= profile.max_cond_2_gate
    ):
        raise ValueError(
            f"stored coverage cond2 [{stored_min:g}, {stored_max:g}] outside "
            f"declared band [{profile.min_cond_2_gate:g}, {profile.max_cond_2_gate:g}]"
        )

    recomputed_min, recomputed_max = measure_cond_2_bounds(
        torch,
        op=record["op"],
        a=a,
        op_kwargs=record.get("op_kwargs", {}),
    )
    if not (
        profile.min_cond_2_gate <= recomputed_min <= recomputed_max <= profile.max_cond_2_gate
    ):
        raise ValueError(
            f"recomputed cond2 [{recomputed_min:g}, {recomputed_max:g}] outside "
            f"declared band [{profile.min_cond_2_gate:g}, {profile.max_cond_2_gate:g}]"
        )
    if not (
        math.isclose(stored_min, recomputed_min, rel_tol=1e-6, abs_tol=1e-9)
        and math.isclose(stored_max, recomputed_max, rel_tol=1e-6, abs_tol=1e-9)
    ):
        raise ValueError(
            f"stored cond2 [{stored_min:g}, {stored_max:g}] disagrees with "
            f"recomputed [{recomputed_min:g}, {recomputed_max:g}]"
        )

    return profile
