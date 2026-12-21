#!/usr/bin/env python3
"""Independent arbitrary-precision oracle for the no-panic harness binary."""

import re
import struct
import subprocess
import sys

MAX = (1 << (8 * struct.calcsize("P"))) - 1

CASES = [
    ("empty", []),
    ("normal", [2, 3, 4]),
    ("zero", [3, 0, 4]),
    ("zero-before-overflow", [0, MAX, 2]),
    ("exact-max", [MAX]),
    ("max-times-one", [MAX, 1]),
    ("overflow", [MAX, 2]),
    ("overflow-before-zero", [MAX, 2, 0]),
    ("overflow-late", [MAX, 1, 2]),
]


def expected_product(shape):
    product = 1
    for extent in shape:
        if extent == 0:
            product = 0
        elif product > MAX // extent:
            return None
        else:
            product *= extent
    return product


def expected_count(shape):
    if any(extent == 0 for extent in shape):
        return 0
    return expected_product(shape)


def parse_result(line):
    match = re.fullmatch(r"(?:checked_product|checked_logical_element_count)=(.+)", line.strip())
    if match is None:
        raise ValueError(f"unexpected output: {line!r}")
    value = match.group(1)
    if value == "None":
        return None
    parsed = re.fullmatch(r"Some\((\d+)\)", value)
    if parsed is None:
        raise ValueError(f"unexpected result: {value!r}")
    return int(parsed.group(1))


def verify(binary, feature):
    oracle = expected_product if feature == "safe-product" else expected_count
    for name, shape in CASES:
        output = subprocess.check_output([binary, *map(str, shape)], text=True)
        actual = parse_result(output)
        expected = oracle(shape)
        if actual != expected:
            raise SystemExit(
                f"{feature} {name} shape={shape}: expected {expected!r}, got {actual!r}"
            )
    return len(CASES)


if __name__ == "__main__":
    binary, feature = sys.argv[1], sys.argv[2]
    count = verify(binary, feature)
    print(f"oracle_ok={count}")
