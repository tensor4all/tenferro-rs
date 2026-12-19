#!/usr/bin/env python3
"""Generate the exact-bit reference table for log1p/expm1 boundary tests.

tenferro-rs#3245.  The table lives in
`crates/tenferro-cpu/src/tests/simd_math_cases/table.rs`; the tests compare the
CPU kernels against it within the sampled two-step contract documented there.

This script is an offline generator, not part of Cargo or routine CI.  It uses
MPFR through `ctypes` (no Python package) with round-to-nearest, ties-to-even.
Inputs are converted to MPFR exactly with `mpfr_set_d`, the operation runs at a
precision well above the target format (and is cross-checked at twice that
precision), and the result is rounded to the target binary format by MPFR's
`mpfr_get_d` / `mpfr_get_flt` under RNDN.

Reproduce (MPFR 4.2.1, libmpfr.so.6, Ubuntu 24.04):

    python3 scripts/generate_simd_math_bounds.py \
        --output crates/tenferro-cpu/src/tests/simd_math_cases/table.rs
"""

import argparse
import ctypes
import math
import struct
import sys


def _load_mpfr():
    last = None
    for name in ("libmpfr.so.6", "libmpfr.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:  # pragma: no cover - only on a host without MPFR
            last = exc
    else:
        raise SystemExit(f"MPFR is not available: {last}")

    class MPFR(ctypes.Structure):
        _fields_ = [
            ("_mpfr_prec", ctypes.c_long),
            ("_mpfr_sign", ctypes.c_int),
            ("_mpfr_exp", ctypes.c_long),
            ("_mpfr_d", ctypes.POINTER(ctypes.c_ulong)),
        ]

    ptr = ctypes.POINTER(MPFR)
    lib.mpfr_init2.argtypes = [ptr, ctypes.c_long]
    lib.mpfr_clear.argtypes = [ptr]
    lib.mpfr_set_d.argtypes = [ptr, ctypes.c_double, ctypes.c_int]
    lib.mpfr_log1p.argtypes = [ptr, ptr, ctypes.c_int]
    lib.mpfr_expm1.argtypes = [ptr, ptr, ctypes.c_int]
    lib.mpfr_get_d.argtypes = [ptr, ctypes.c_int]
    lib.mpfr_get_d.restype = ctypes.c_double
    lib.mpfr_get_flt.argtypes = [ptr, ctypes.c_int]
    lib.mpfr_get_flt.restype = ctypes.c_float
    lib.mpfr_get_version.argtypes = []
    lib.mpfr_get_version.restype = ctypes.c_char_p
    return lib, MPFR


LIB, MPFR = _load_mpfr()
RNDN = 0
VERSION = LIB.mpfr_get_version().decode()
if not VERSION.startswith("4.2.1"):
    print(f"warning: generated with MPFR {VERSION}, documented with 4.2.1", file=sys.stderr)


def eval_mpfr(op, value, precision, target):
    """Evaluate op(value) at `precision` bits and round to target ('f32'/'f64')."""
    src = MPFR()
    dst = MPFR()
    LIB.mpfr_init2(ctypes.byref(src), precision)
    LIB.mpfr_init2(ctypes.byref(dst), precision)
    LIB.mpfr_set_d(ctypes.byref(src), value, RNDN)
    if op == "log1p":
        LIB.mpfr_log1p(ctypes.byref(dst), ctypes.byref(src), RNDN)
    else:
        LIB.mpfr_expm1(ctypes.byref(dst), ctypes.byref(src), RNDN)
    if target == "f64":
        out = LIB.mpfr_get_d(ctypes.byref(dst), RNDN)
    else:
        out = LIB.mpfr_get_flt(ctypes.byref(dst), RNDN)
    LIB.mpfr_clear(ctypes.byref(src))
    LIB.mpfr_clear(ctypes.byref(dst))
    return out


def bits_from_f64(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def f64_from_bits(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def bits_from_f32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def f32_from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


class Format:
    def __init__(self, name, width, bits_fn, from_bits, precision):
        self.name = name
        self.width = width
        self.bits_fn = bits_fn
        self.from_bits = from_bits
        self.precision = precision
        self.sign = 1 << (width - 1)
        self.mask = (1 << width) - 1
        frac_bits = 23 if width == 32 else 52
        exp_bits = 8 if width == 32 else 11
        self.exp_mask = ((1 << exp_bits) - 1) << frac_bits
        self.frac_mask = (1 << frac_bits) - 1
        self.canonical_nan = (
            0x7FC00000 if width == 32 else 0x7FF8000000000000
        )

    def key(self, bits):
        if bits & self.sign:
            return (~bits) & self.mask
        return bits | self.sign

    def from_key(self, key):
        if key & self.sign:
            return key & ~self.sign
        return (~key) & self.mask

    def next_up(self, bits):
        return self.from_key(self.key(bits) + 1)

    def next_down(self, bits):
        return self.from_key(self.key(bits) - 1)

    def is_inf(self, bits):
        return (bits & self.exp_mask) == self.exp_mask and (bits & self.frac_mask) == 0

    def eval(self, op, input_bits):
        value = self.from_bits(input_bits)
        low = eval_mpfr(op, value, self.precision, self.name)
        high = eval_mpfr(op, value, self.precision * 2, self.name)
        if self.name == "f64":
            low_bits = bits_from_f64(low)
            high_bits = bits_from_f64(high)
        else:
            low_bits = bits_from_f32(low)
            high_bits = bits_from_f32(high)
        low_nan = math.isnan(low)
        high_nan = math.isnan(high)
        if low_nan != high_nan:
            raise SystemExit(
                f"precision disagreement for {self.name} {op} {input_bits:#x}"
            )
        if low_nan:
            return self.canonical_nan
        if low_bits != high_bits:
            raise SystemExit(
                f"precision disagreement for {self.name} {op} {input_bits:#x}: "
                f"{low_bits:#x} != {high_bits:#x}"
            )
        return low_bits

    def overflow_bracket(self, op="expm1"):
        """Adjacent positive inputs whose correctly rounded results are finite and +inf."""
        max_finite = self.exp_mask - 1  # all exponent bits except max, frac all ones
        lo = self.bits_fn(1.0)
        hi = max_finite
        # Invariant: result at `lo` is finite, result at `hi` is +inf or finite.
        if self.is_inf(self.eval(op, hi)):
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if self.is_inf(self.eval(op, mid)):
                    hi = mid
                else:
                    lo = mid
            return lo, hi
        raise SystemExit(f"no overflow transition for {self.name}")


F64 = Format("f64", 64, bits_from_f64, f64_from_bits, 8192)
F32 = Format("f32", 32, bits_from_f32, f32_from_bits, 1024)

COMMON = {
    "f64": [
        bits_from_f64(0.0),
        bits_from_f64(-0.0),
        0x0000000000000001,  # +min subnormal
        0x8000000000000001,  # -min subnormal
        0x0010000000000000,  # +min normal
        0x8010000000000000,  # -min normal
    ],
    "f32": [
        bits_from_f32(0.0),
        bits_from_f32(-0.0),
        0x00000001,
        0x80000001,
        0x00800000,
        0x80800000,
    ],
}


def common_cases(fmt, eps):
    b = fmt.bits_fn
    bits = list(COMMON[fmt.name])
    bits += [
        b(eps / 4.0),
        b(-eps / 4.0),
        b(eps),
        b(-eps),
        b(1.0),
        b(-1.0),
        b(math.inf),
        b(-math.inf),
        fmt.canonical_nan,
    ]
    return bits


def cases_for(fmt, op):
    eps = 2.0**-52 if fmt.name == "f64" else 2.0**-23
    bits = common_cases(fmt, eps)
    b = fmt.bits_fn
    if op == "log1p":
        minus_one = b(-1.0)
        bits += [
            fmt.next_down(minus_one),
            minus_one,
            fmt.next_up(minus_one),
            b(-2.0),
            b(fmt.from_bits(fmt.exp_mask - 1)),
        ]
    else:
        lo, hi = fmt.overflow_bracket("expm1")
        max_finite_bits = fmt.exp_mask - 1
        bits += [
            b(-100.0),
            max_finite_bits | fmt.sign,
            lo,
            hi,
        ]
    # Unique inputs, ordered by numeric value (monotonic bit key).
    unique = sorted(set(bits), key=fmt.key)
    return [(x, fmt.eval(op, x)) for x in unique]


def render_array(name, rows, ty):
    lines = [f"pub(crate) const {name}: &[({ty}, {ty})] = &["]
    for x, y in rows:
        digits = 16 if ty == "u64" else 8
        lines.append(f"    (0x{x:0{digits}x}, 0x{y:0{digits}x}),")
    lines.append("];")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="write to this file instead of stdout")
    args = parser.parse_args()

    out = []
    out.append("// @generated by scripts/generate_simd_math_bounds.py; do not edit by hand.")
    out.append("//")
    out.append(
        f"// Reference bits: MPFR {VERSION}, libmpfr.so.6, round-to-nearest ties-to-even."
    )
    out.append("// Working precision: f64 8192 bits (cross-checked at 16384), f32 1024 bits")
    out.append("// (cross-checked at 2048); exact input conversion with mpfr_set_d; target rounding")
    out.append("// through mpfr_get_d/mpfr_get_flt under RNDN, including subnormals.")
    out.append("//")
    out.append("// Reproduction (offline; MPFR is not a Cargo or CI dependency):")
    out.append("//   python3 scripts/generate_simd_math_bounds.py \\")
    out.append("//     --output crates/tenferro-cpu/src/tests/simd_math_cases/table.rs")
    out.append("")
    for fmt in (F64, F32):
        ty = "u64" if fmt.name == "f64" else "u32"
        for op in ("log1p", "expm1"):
            rows = cases_for(fmt, op)
            out.append(render_array(f"{fmt.name.upper()}_{op.upper()}", rows, ty))
            out.append("")
    text = "\n".join(out).rstrip() + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
