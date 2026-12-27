#!/usr/bin/env python3
"""Registry conformance of the compiled public surface (#2602, #2685, #3371).

`scripts/api-snapshot.sh` compiles the public-API surface from the crates as
built; this check decides whether that surface is *allowed*, so it fails on
a surface the `api_ops!` registries do not declare. It reads:

- the `api_ops!` registries (`crates/*/src/api/registry.rs`): every op row with
  a `signature <layer>: "..."` line declares a canonical compiled signature,
  every exception row lists its permitted symbols, and every `destination_policy;`
  registry declares each operation's `into:` (currently compiled concrete
  destination modes), `target_into:` (reviewed policy target) and
  `into_rationale:` (required for empty targets). An exception symbol written as
  a full `pub [...] fn ...` line permits exactly that signature (including
  modifiers such as `const` or `unsafe`); a bare path permits the name with any
  signature but never an engine argument; a row with `status: retired` permits
  nothing at all (rule 5);
- `docs/spec/generated/api-ops.md` (when present under `--root-dir`);
- a directory of generated public-API surface files
  (`--surface-dir DIR`, the temporary directory of `scripts/api-snapshot.sh`).

Rules, over every snapshot profile in the directory (default and CUDA):

1. required: every declared signature appears verbatim in each profile of the
   crate it belongs to (`tenferro_ad` -> `tenferro-ad*.txt`);
2. declared: a public function of an eager receiver (`EagerSession`,
   `EagerTensor`, `EagerRuntime`, `GradientValue`, `Gradients`, including trait
   methods implemented for them and re-exported paths) whose name belongs to the
   eager AD, value-extraction, leaf-construction or engine-accessor vocabulary
   is either a declared signature or an exception symbol. A second spelling of a
   declared operation (a duplicate alias) or an undeclared receiver fails here;
   A method of an eager receiver that takes an `&EagerTensor` and returns an
   owned `Tensor` is a value copy and must be declared whatever its name, so a
   copy alias cannot hide behind a new name;
3. engine argument: a public function whose rendered line mentions an engine
   type anywhere (a `dyn`/`impl` engine trait, a generic bound or `where`
   clause, or a concrete engine such as `CpuEngine`) and names an eager type
   must be a declared signature or an exact-signature exception. Eager
   operations take the engine once, through `EagerRuntime::with_eager_session`;
4. no stale exception: every `tenferro_ad` exception signature (or path)
   exists in every `tenferro-ad` profile;
5. no retired symbol: an exception row whose `status: retired` marks a removed
   symbol is a tombstone, not an allowance (#2685). If any snapshot profile
   contains it, the check fails with the symbol, the profile and the registry
   entry. A retired bare path is matched by crate and name; when it names a
   trait or type method (`crate::Owner::method`, an upper-case owner) the owner
   must match too, so a legitimate same-named method elsewhere is unaffected.
   A module path on a free function is dropped and the name is matched anywhere
   in that crate, because a move or a re-export changes the rendered path, not
   the retired symbol;
6. destination policy classification (#3371): in a `destination_policy;`
   registry (or any op using `target_into`/`into_rationale`), every operation
   must declare `target_into` with valid modes (`overwrite`, `accumulate`,
   `scaled`), every declared `into:` mode must be inside `target_into`, and an
   empty `target_into: []` requires a non-blank `into_rationale`, and any
   unresolved target (planned modes not yet in `into:`) requires a non-blank
   `into_rationale` naming a linked issue (`#<n>`) and the remaining scope.
   Registries without `destination_policy;` remain source-compatible;
7. compiled concrete destination methods (#3371): for every generating layer
   that accepts a destination (`dest:` in `layer concrete { ... }`, e.g.
   `CoreOps` and `LinalgOps`), every op declaring non-empty `into:` must have a
   compiled `<Trait>::<op>_into(...) -> Result<()>` method taking `Dest<...>`
   in every profile of its crate, and no unadvertised `<Trait>::*_into` method
   may exist on that trait;
8. no accidental eager or traced mutation (#3371): no public function may take
   `&mut TracedTensor` or `&mut EagerTensor`, no method on `TracedTensor` or
   `EagerTensor` may take `&mut self`, and no traced receiver/trait
   (`TracedTensor`, `TraceContext`, `TracedLinalgOps`, ...) or eager
   receiver/trait (`EagerTensor`, `EagerRuntime`, `GradientValue`, `Gradients`,
   `EagerLinalgOps`, `EagerSession`) may expose `*_into`, `*_in_place`, or a
   `Dest<...>` parameter unless explicitly declared (exact signature, retained
   exception, or the explicitly documented #2701 untracked `EagerSession::*_into`
   caller-`TensorWrite` entries);
9. generated reference page agreement (#3371): when
   `docs/spec/generated/api-ops.md` exists under `--root-dir`, the summary
   table's `Suffixes` column and the `### Destination policy` matrix for every
   `destination_policy;` family must agree with the registries.

The scope for unregistered eager *core* aliases is rule 2: a second spelling is
rejected when it is a public function owned by, or implemented for, an eager
receiver (`EagerSession`, `EagerTensor`, `EagerRuntime`, `GradientValue`,
`Gradients`), including trait methods and re-exported paths. A free helper that
takes eager values but has no eager receiver is out of scope unless it names an
engine type (rule 3, which catches the legacy engine argument). Extending rule 2
to another receiver set needs a matching entry there and a negative fixture in
`scripts/test-check-api-registry-conformance.py`.

Known limit: rustdoc JSON renders items under the type's own name, so a renamed
re-export (`pub use EagerSession as Session`) is checked under `EagerSession`;
a blanket `impl<T> Trait for T` is not attributed to the eager receivers.

Usage:
    python3 scripts/check-api-registry-conformance.py --surface-dir DIR
    python3 scripts/check-api-registry-conformance.py --destination-report [--surface-dir DIR]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[1]

EAGER_RECEIVERS = ("EagerSession", "EagerTensor", "EagerRuntime", "GradientValue", "Gradients")
EAGER_NON_SESSION_RECEIVERS = ("EagerTensor", "EagerRuntime", "GradientValue", "Gradients")
TRACED_RECEIVERS = ("TracedTensor", "TraceContext")
VALID_INTO_MODES = frozenset({"overwrite", "accumulate", "scaled"})

# Names of the eager AD, value-extraction, leaf-construction and engine-accessor
# vocabulary. A function of an eager receiver with such a name must be declared.
SCOPED_NAME = re.compile(
    r"^(?:"
    r"grad|vjp|jvp|hvp|backward"
    r"|detach|duplicate|to_tensor|to_owned|into_value|copy_value|materialize"
    r"|constant_from|variable_from|from_tensor|from_vec|from_host|requires_grad|leaf"
    r"|engine|backend"
    r")\w*$|session"
)

# Any engine type: the `Engine`/`ExecutionEngine`/`*Engine` traits and the
# concrete engines (`CpuEngine`, `CudaEngine`, ...), in parameters, generic
# bounds, `where` clauses or return types.
ENGINE_TYPE = re.compile(r"\b\w*Engine\b")
COPY_SHAPE = re.compile(r"&tenferro_ad::EagerTensor\b.*\)\s*->.*\btenferro_tensor::types::Tensor\b")
EAGER_TYPE = re.compile(r"\b(?:Eager\w+|GradientValue|Gradients)\b")
UNIT_RESULT_RE = re.compile(r"(?:^|::)Result<\(\)(?:\s*,.*)?>$")
DEST_PARAM_RE = re.compile(r"\bDest<")
MUT_REF = r"&\s*(?:'\w+\s+)?mut\s+"
MUT_EAGER_OR_TRACED_RE = re.compile(MUT_REF + r"(?:[\w:]+::)?(?:TracedTensor|EagerTensor)\b")
MUT_SELF_RE = re.compile(r"^\s*" + MUT_REF + r"self\b")

# The six #2701 untracked, caller-owned destinations; registry prose cannot
# grant additional exceptions. Match the complete cargo-public-api signature.
LEGACY_EAGER_DEST_SIGNATURES = {
    f"pub fn tenferro_ad::EagerSession<'_>::{op}_into(&mut self, "
    + "&tenferro_ad::EagerTensor, " * arity
    + "tenferro_tensor::dest::Dest<tenferro_tensor::types::TensorWrite<'_>>) "
    + "-> tenferro_runtime::error::Result<()>"
    for ops, arity in (("add sub mul div", 2), ("neg conj", 1))
    for op in ops.split()
}

FAMILY_RE = re.compile(r"^\s{4}family:\s*(\w+);$")
DEST_POLICY_RE = re.compile(r"^\s{4}destination_policy;$")
LAYER_RE = re.compile(r"^\s{4}layer\s+(\w+)\s*\{")
TRAIT_DEF_RE = re.compile(r"^\s+trait_def:\s*pub trait\s+(\w+)")
DEST_FIELD_RE = re.compile(r"^\s+dest:\s*(.+);$")
CFG_FIELD_RE = re.compile(r"^\s+cfg:\s*(.+);$")
OP_RE = re.compile(r"^\s{4}op (\w+) \{$")
OPTIONS_RE = re.compile(r"^\s+options:\s*(.+);$")
LAYERS_RE = re.compile(r"^\s+layers:\s*\[(.*)\];$")
INTO_RE = re.compile(r"^\s+into:\s*\[(.*)\];$")
TARGET_INTO_RE = re.compile(r"^\s+target_into:\s*\[(.*)\];$")
INTO_RATIONALE_RE = re.compile(r'^\s+into_rationale:\s*"((?:[^"\\]|\\.)*)";$')
DEST_CLASS_RE = re.compile(r"^\s+destination_class:\s*(\w+);$")
VIEW_ROUTE_RE = re.compile(r"^\s+view_route:\s*(\w+);$")
ALIASING_RE = re.compile(r"^\s+destructive_aliasing:\s*(allowed|forbidden);$")
ALIASING_RATIONALE_RE = re.compile(
    r'^\s+destructive_aliasing_rationale:\s*"((?:[^"\\]|\\.)*)";$'
)
EXAMPLE_RAW_START_RE = re.compile(r'^\s+example\s+\w+:\s*r#"')
SIGNATURE_RE = re.compile(r'^\s+signature (\w+): "(.*)";$')
EXCEPTION_RE = re.compile(r"^\s{8}(E\d+) \{$")
STATUS_RE = re.compile(r"^\s+status: (retained|retired);$")
SYMBOL_RE = re.compile(r'^\s+"(.+)",?$')
FN_PREFIX = re.compile(r'^pub (?:(?:const|unsafe|async|extern(?: "[^"]*")?) )*fn ')
QUOTED_STR_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
ISSUE_REF_RE = re.compile(r"(?:#|/issues/)\d+\b")


def _unescape_rust_str(s: str) -> str:
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _esc_md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _mode_list(modes: list[str]) -> str:
    return ", ".join(modes) if modes else "—"


def _parse_ident_list(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


@dataclass
class LayerSpec:
    name: str
    trait_name: str | None = None
    has_dest: bool = False
    dest_expr: str | None = None
    cfg: str | None = None
    types: dict[str, str] = field(default_factory=dict)


@dataclass
class OpSpec:
    name: str
    layers: list[str] = field(default_factory=list)
    into: list[str] = field(default_factory=list)
    target_into: list[str] | None = None
    into_rationale: str | None = None
    destination_class: str | None = None
    view_route: str | None = None
    destructive_aliasing: str | None = None
    destructive_aliasing_rationale: str | None = None
    options: str | None = None
    dest: str | None = None
    omissions: list[str] = field(default_factory=list)

    @property
    def planned_into(self) -> list[str]:
        if self.target_into is None:
            return []
        return [m for m in self.target_into if m not in self.into]


@dataclass
class FamilyRegistry:
    family: str
    crate: str
    where: str
    destination_policy: bool = False
    layers: dict[str, LayerSpec] = field(default_factory=dict)
    ops: list[OpSpec] = field(default_factory=list)


@dataclass
class Registry:
    signatures: dict[str, tuple[str, str]] = field(default_factory=dict)  # line -> (op, file)
    exceptions: dict[str, str] = field(default_factory=dict)  # bare path -> id
    exception_lines: dict[str, str] = field(default_factory=dict)  # exact `pub [...] fn` line -> id
    retired: dict[str, tuple[str, str]] = field(default_factory=dict)  # retired symbol -> (id, file)
    families: list[FamilyRegistry] = field(default_factory=list)

    def add_exception(self, symbol: str, ex: str, status: str = "retained", where: str = "") -> None:
        if status == "retired":
            self.retired[symbol] = (ex, where)
        elif symbol.startswith("pub "):
            self.exception_lines[symbol] = ex
        else:
            self.exceptions[symbol] = ex

    def generated_layer_traits(self, layer_name: str, *, with_dest: bool | None = None) -> set[str]:
        traits: set[str] = set()
        for fam in self.families:
            layer = fam.layers.get(layer_name)
            if layer is None or layer.trait_name is None:
                continue
            if with_dest is not None and layer.has_dest != with_dest:
                continue
            traits.add(layer.trait_name)
        return traits


def parse_registries(root: pathlib.Path) -> Registry:
    reg = Registry()
    for path in sorted(root.glob("crates/*/src/api/registry.rs")):
        where = str(path.relative_to(root))
        crate = path.parts[-4].replace("-", "_")
        fam = FamilyRegistry(family=crate, crate=crate, where=where)
        reg.families.append(fam)

        layer: LayerSpec | None = None
        op: OpSpec | None = None
        exception: str | None = None
        status: str | None = None
        symbols: list[str] = []
        in_symbols = False
        in_omissions = False
        in_raw_example = False
        in_bracket_field: str | None = None  # "layers" | "into" | "target_into"
        bracket_buf: list[str] = []
        awaiting_rationale = False
        awaiting_aliasing_rationale = False

        def flush_exception() -> None:
            nonlocal exception, status, symbols, in_symbols
            if exception is not None:
                for symbol in symbols:
                    reg.add_exception(symbol, exception, status or "retained", where)
            exception, status, symbols, in_symbols = None, None, [], False

        def apply_bracket_field(target_op: OpSpec, field_name: str, raw: str) -> None:
            items = _parse_ident_list(raw)
            if field_name == "layers":
                target_op.layers = items
            elif field_name == "into":
                target_op.into = items
            elif field_name == "target_into":
                target_op.target_into = items

        for line in path.read_text(encoding="utf-8").splitlines():
            if in_raw_example:
                if line.rstrip().endswith('"#;'):
                    in_raw_example = False
                continue
            if EXAMPLE_RAW_START_RE.match(line):
                if not line.rstrip().endswith('"#;'):
                    in_raw_example = True
                continue

            if m := FAMILY_RE.match(line):
                fam.family = m.group(1)
                continue
            if DEST_POLICY_RE.match(line):
                fam.destination_policy = True
                continue
            if m := LAYER_RE.match(line):
                flush_exception()
                op = None
                in_omissions = False
                in_bracket_field = None
                awaiting_rationale = False
                awaiting_aliasing_rationale = False
                layer = LayerSpec(name=m.group(1))
                fam.layers[layer.name] = layer
                if line.rstrip().endswith("}"):
                    layer = None
                continue
            if m := OP_RE.match(line):
                flush_exception()
                layer = None
                in_omissions = False
                in_bracket_field = None
                awaiting_rationale = False
                awaiting_aliasing_rationale = False
                op = OpSpec(name=m.group(1))
                fam.ops.append(op)
                continue
            if m := EXCEPTION_RE.match(line):
                flush_exception()
                layer = None
                op = None
                in_omissions = False
                in_bracket_field = None
                awaiting_rationale = False
                awaiting_aliasing_rationale = False
                exception = m.group(1)
                continue

            if layer is not None:
                if line.startswith("    }"):
                    layer = None
                    continue
                if m := TRAIT_DEF_RE.match(line):
                    layer.trait_name = m.group(1)
                elif m := DEST_FIELD_RE.match(line):
                    layer.has_dest = True
                    layer.dest_expr = m.group(1).strip()
                elif m := CFG_FIELD_RE.match(line):
                    layer.cfg = m.group(1).strip()
                elif m := re.match(r"^\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*,?\s*$", line):
                    layer.types[m.group(1)] = m.group(2).strip()
                continue

            if op is not None:
                if line.startswith("    }"):
                    op = None
                    in_omissions = False
                    in_bracket_field = None
                    awaiting_rationale = False
                    awaiting_aliasing_rationale = False
                    continue
                if in_omissions:
                    for q in QUOTED_STR_RE.findall(line):
                        op.omissions.append(_unescape_rust_str(q))
                    if line.rstrip().endswith("];"):
                        in_omissions = False
                    continue
                if in_bracket_field is not None:
                    stripped = line.strip()
                    if stripped.endswith("];"):
                        bracket_buf.append(stripped[:-2])
                        apply_bracket_field(op, in_bracket_field, ",".join(bracket_buf))
                        in_bracket_field = None
                        bracket_buf = []
                    else:
                        bracket_buf.append(stripped)
                    continue
                if awaiting_rationale:
                    if m := re.match(r'^\s*"((?:[^"\\]|\\.)*)";$', line):
                        op.into_rationale = _unescape_rust_str(m.group(1))
                    awaiting_rationale = False
                    continue
                if awaiting_aliasing_rationale:
                    if m := re.match(r'^\s*"((?:[^"\\]|\\.)*)";$', line):
                        op.destructive_aliasing_rationale = _unescape_rust_str(m.group(1))
                    awaiting_aliasing_rationale = False
                    continue
                if m := SIGNATURE_RE.match(line):
                    reg.signatures[_unescape_rust_str(m.group(2))] = (op.name, where)
                elif m := OPTIONS_RE.match(line):
                    val = m.group(1).strip()
                    op.options = None if val == "none" else val
                elif m := LAYERS_RE.match(line):
                    op.layers = _parse_ident_list(m.group(1))
                elif m := INTO_RE.match(line):
                    op.into = _parse_ident_list(m.group(1))
                elif m := TARGET_INTO_RE.match(line):
                    op.target_into = _parse_ident_list(m.group(1))
                elif m := INTO_RATIONALE_RE.match(line):
                    op.into_rationale = _unescape_rust_str(m.group(1))
                elif m := DEST_CLASS_RE.match(line):
                    op.destination_class = m.group(1)
                elif m := VIEW_ROUTE_RE.match(line):
                    op.view_route = m.group(1)
                elif m := ALIASING_RE.match(line):
                    op.destructive_aliasing = m.group(1)
                elif m := ALIASING_RATIONALE_RE.match(line):
                    op.destructive_aliasing_rationale = _unescape_rust_str(m.group(1))
                elif line.strip() == "into_rationale:":
                    awaiting_rationale = True
                elif line.strip() == "destructive_aliasing_rationale:":
                    awaiting_aliasing_rationale = True
                elif m := DEST_FIELD_RE.match(line):
                    op.dest = m.group(1).strip()
                elif line.strip().startswith("omissions: ["):
                    for q in QUOTED_STR_RE.findall(line):
                        op.omissions.append(_unescape_rust_str(q))
                    if not line.rstrip().endswith("];"):
                        in_omissions = True
                elif m := re.match(r"^\s+(layers|into|target_into):\s*\[(.*)$", line):
                    in_bracket_field = m.group(1)
                    bracket_buf = [m.group(2)]
                continue

            if exception is not None:
                if line.strip().startswith("symbols: ["):
                    in_symbols = True
                    symbols.extend(re.findall(r'"([^"]+)"', line))
                    if line.rstrip().endswith("];"):
                        in_symbols = False
                    continue
                if in_symbols:
                    if line.strip().startswith("];"):
                        in_symbols = False
                    elif m := SYMBOL_RE.match(line):
                        symbols.append(m.group(1))
                    continue
                if m := STATUS_RE.match(line):
                    status = m.group(1)
        flush_exception()
    return reg


def strip_generics(segment: str) -> str:
    return re.sub(r"<.*>$", "", segment)


def split_path(path: str) -> list[str]:
    """Split `a::B<'_>::c` on `::` outside angle brackets."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(path):
        c = path[i]
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        if depth == 0 and path.startswith("::", i):
            parts.append("".join(cur))
            cur = []
            i += 2
            continue
        cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


@dataclass(frozen=True)
class Item:
    line: str
    path: list[str]
    params: str
    ret: str = ""

    @property
    def name(self) -> str:
        return strip_generics(self.path[-1])

    @property
    def owner(self) -> str:
        return strip_generics(self.path[-2]) if len(self.path) >= 2 else ""


def normalize(line: str) -> str:
    """Strip fn modifiers (`const`/`unsafe`/`async`/`extern`) to `pub fn` for modifier-insensitive matching."""
    return FN_PREFIX.sub("pub fn ", line, count=1)


def fn_crate(line: str) -> str | None:
    """Crate segment of a rendered `pub [...] fn` signature, or None."""
    m = FN_PREFIX.match(line)
    if not m:
        return None
    rest = line[m.end() :]
    if "::" not in rest:
        return None
    return strip_generics(rest.split("::", 1)[0])


def parse_fn(line: str) -> Item | None:
    m = FN_PREFIX.match(line)
    if not m:
        return None
    rest = line[m.end() :]
    # The path ends at the first `(` outside angle brackets.
    depth = 0
    for i, c in enumerate(rest):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            path, tail = rest[:i], rest[i:]
            break
    else:
        return None
    path_parts = split_path(path)
    # Generic parameters of the function itself (`foo<T: X>`) stay on the last
    # segment and are stripped by `name`.
    depth, end = 0, len(tail)
    for i, c in enumerate(tail):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    after = tail[end + 1 :].strip()
    after = re.split(r"\bwhere\b", after, maxsplit=1)[0].strip()
    ret = after[2:].strip() if after.startswith("->") else ""
    return Item(line=line, path=path_parts, params=tail[1:end], ret=ret)


def last_param(params: str) -> str:
    """The generator appends `dest` after all other parameters."""
    depth, start = 0, 0
    for i, c in enumerate(params):
        if c in "<([{":
            depth += 1
        elif c in ")]}>" and not (c == ">" and i > 0 and params[i - 1] == "-"):
            depth -= 1
        elif c == "," and depth == 0:
            start = i + 1
    return params[start:].strip()


def _split_top_level_type_args(inner: str) -> list[str]:
    args: list[str] = []
    depth, start = 0, 0
    for i, c in enumerate(inner):
        if c in "<([{":
            depth += 1
        elif c in ">)]}":
            if not (c == ">" and i > 0 and inner[i - 1] == "-"):
                depth -= 1
        elif c == "," and depth == 0:
            args.append(inner[start:i].strip())
            start = i + 1
    tail = inner[start:].strip()
    if tail or args:
        args.append(tail)
    return args


def _parse_type_expr(text: str) -> tuple[str, list[str] | None, str] | None:
    """Parse a leading balanced type path and its generic arguments.

    Returns `(path, args, rest)` where `rest` is whatever follows the balanced
    type. `args` is None when the path has no angle-bracketed arguments.
    """
    s = text.strip()
    m = re.match(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*", s)
    if m is None:
        return None
    path = m.group(0)
    i = m.end()
    while i < len(s) and s[i].isspace():
        i += 1
    if i < len(s) and s[i] == "<":
        depth = 0
        j = i
        while j < len(s):
            c = s[j]
            if c == "<":
                depth += 1
            elif c == ">":
                if not (j > 0 and s[j - 1] == "-"):
                    depth -= 1
                    if depth == 0:
                        inner = s[i + 1 : j]
                        return path, _split_top_level_type_args(inner), s[j + 1 :]
            j += 1
        return None
    return path, None, s[i:]


def _resolve_type_alias(expr: str, types: dict[str, str], seen: frozenset[str] = frozenset()) -> str:
    s = expr.strip().rstrip(";").strip()
    if s in types and s not in seen:
        return _resolve_type_alias(types[s], types, seen | {s})
    return s


def _canonical_dest_path(path: str, crate: str) -> str:
    if path.startswith("crate::"):
        path = f"{crate}::{path[len('crate::'):]}"
    if path == "tenferro_tensor::Dest":
        return "tenferro_tensor::dest::Dest"
    return path


def _is_dest_type(text: str) -> bool:
    parsed = _parse_type_expr(text)
    if parsed is None:
        return False
    path, args, rest = parsed
    if rest.strip() or path != "tenferro_tensor::dest::Dest":
        return False
    return args is not None and len(args) == 1 and bool(args[0].strip())


def _dest_label(expected_expr: str, layer: LayerSpec) -> str:
    parsed = _parse_type_expr(_resolve_type_alias(expected_expr, layer.types))
    if parsed is None:
        return "destination"
    return strip_generics(parsed[0].split("::")[-1])


def _dest_type_matches(actual: str, expected_expr: str, layer: LayerSpec, crate: str) -> bool:
    """Validate the full balanced destination parameter against the registry."""
    expected = _resolve_type_alias(expected_expr, layer.types)
    parsed_expected = _parse_type_expr(expected)
    if parsed_expected is None:
        return False
    exp_path, exp_args, exp_rest = parsed_expected
    if exp_rest.strip():
        return False
    canonical = _canonical_dest_path(exp_path, crate)
    if canonical == "tenferro_tensor::dest::Dest":
        return _is_dest_type(actual)
    parsed_actual = _parse_type_expr(actual)
    if parsed_actual is None:
        return False
    act_path, act_args, act_rest = parsed_actual
    if act_rest.strip() or act_path != canonical:
        return False
    if exp_args is None or act_args is None or len(act_args) != len(exp_args):
        return False
    for exp_arg, act_arg in zip(exp_args, act_args):
        resolved_arg = _resolve_type_alias(exp_arg, layer.types)
        parsed_arg = _parse_type_expr(resolved_arg)
        if parsed_arg is None:
            return False
        arg_path, _, arg_rest = parsed_arg
        if arg_rest.strip():
            return False
        if _canonical_dest_path(arg_path, crate) == "tenferro_tensor::dest::Dest":
            if not _is_dest_type(act_arg):
                return False
    return True


def trait_impls_for(lines: list[str], target_receivers: tuple[str, ...] | set[str]) -> dict[str, set[str]]:
    """Trait name -> implementing receivers in `target_receivers`, from `impl X for Y` lines."""
    impls: dict[str, set[str]] = {}
    for line in lines:
        line = re.sub(r" where .*$", "", line)
        m = re.match(r"^(?:unsafe )?impl(?:<.*?>)? (.+?) for (.+)$", line)
        if not m:
            continue
        trait = strip_generics(split_path(m.group(1).strip())[-1])
        target = strip_generics(split_path(m.group(2).strip().lstrip("&"))[-1])
        if target in target_receivers:
            impls.setdefault(trait, set()).add(target)
    return impls


def trait_impls(lines: list[str]) -> dict[str, set[str]]:
    """Trait name -> implementing eager receivers, from `impl X for Y` lines."""
    return trait_impls_for(lines, EAGER_RECEIVERS)


def receivers(item: Item, impls: dict[str, set[str]]) -> set[str]:
    owner = item.owner
    if owner in EAGER_RECEIVERS:
        return {owner}
    return set(impls.get(owner, ()))


def symbol_candidates(item: Item, recv: set[str]) -> set[str]:
    full = "::".join(strip_generics(p) for p in item.path)
    out = {full}
    for r in recv:
        out.add(f"tenferro_ad::{r}::{item.name}")
    return out


def surface_keys(lines: list[str], impls: dict[str, set[str]]) -> set[tuple[str, str | None, str]]:
    """`(crate, owner, name)` for every public function the surface renders.

    Uses the same receiver normalization as the exception rules, so a trait
    method implemented for an eager receiver also appears under that receiver.
    """
    keys: set[tuple[str, str | None, str]] = set()
    for line in lines:
        item = parse_fn(line)
        if item is None:
            continue
        for candidate in symbol_candidates(item, receivers(item, impls)):
            parts = split_path(candidate)
            if len(parts) < 2:
                continue
            crate, name = strip_generics(parts[0]), strip_generics(parts[-1])
            owner = strip_generics(parts[-2]) if len(parts) >= 3 else None
            keys.add((crate, owner, name))
    return keys


def retired_is_public(symbol: str, keys: set[tuple[str, str | None, str]], normalized_lines: set[str]) -> bool:
    """Whether a `status: retired` registry symbol is rendered by this profile."""
    if symbol.startswith("pub "):
        return normalize(symbol) in normalized_lines
    parts = split_path(symbol)
    if len(parts) < 2:
        return False
    crate, name = strip_generics(parts[0]), strip_generics(parts[-1])
    owner = strip_generics(parts[-2]) if len(parts) >= 3 else None
    if owner is not None and owner[:1].isupper():
        # A trait or type method: the owner keeps the check narrow.
        return any(c == crate and o == owner and n == name for c, o, n in keys)
    # A free function, including one written with its defining module: a move
    # or a re-export changes the path, not the retired symbol.
    return any(
        c == crate and n == name and (o is None or not o[:1].isupper())
        for c, o, n in keys
    )


def check_destination_policy(reg: Registry) -> list[str]:
    """Rule 6: every op in a `destination_policy;` registry is classified cleanly."""
    errors: list[str] = []
    for fam in reg.families:
        dest_layers = {name for name, layer in fam.layers.items() if layer.has_dest}
        for op in fam.ops:
            for field_name, modes in (("into", op.into), ("target_into", op.target_into or [])):
                seen: set[str] = set()
                for mode in modes:
                    if mode not in VALID_INTO_MODES:
                        errors.append(
                            f"{fam.where}: op `{op.name}` has unknown `{field_name}` mode `{mode}` "
                            f"(expected one of {sorted(VALID_INTO_MODES)})"
                        )
                    elif mode in seen:
                        errors.append(f"{fam.where}: op `{op.name}` repeats `{field_name}` mode `{mode}`")
                    seen.add(mode)
            if op.target_into is None:
                if fam.destination_policy or op.into_rationale is not None:
                    errors.append(
                        f"{fam.where}: op `{op.name}` is unclassified (missing `target_into` decision)"
                    )
            else:
                for mode in op.into:
                    if mode not in op.target_into:
                        errors.append(
                            f"{fam.where}: op `{op.name}` declares `into` mode `{mode}` outside `target_into`"
                        )
                if not op.target_into and op.into_rationale is None:
                    errors.append(
                        f"{fam.where}: op `{op.name}` has an empty `target_into` without `into_rationale`"
                    )
            if op.into_rationale is not None and not op.into_rationale.strip():
                errors.append(f"{fam.where}: op `{op.name}` has a blank `into_rationale`")
            planned = op.planned_into
            if planned:
                rationale = op.into_rationale
                if rationale is None or not rationale.strip():
                    errors.append(
                        f"{fam.where}: op `{op.name}` has unresolved `target_into` mode(s) "
                        f"[{', '.join(planned)}] without an `into_rationale` naming the linked "
                        "blocker and remaining scope"
                    )
                elif not ISSUE_REF_RE.search(rationale):
                    errors.append(
                        f"{fam.where}: op `{op.name}` has unresolved `target_into` mode(s) "
                        f"[{', '.join(planned)}] but its `into_rationale` has no linked issue "
                        "(expected `#<issue>` with the remaining scope)"
                    )
            if op.into and dest_layers and not (set(op.layers) & dest_layers):
                errors.append(
                    f"{fam.where}: op `{op.name}` declares `into: [{', '.join(op.into)}]` "
                    "but does not belong to any destination-bearing layer"
                )
    return errors


def check_compiled_destination_methods(
    reg: Registry, files: list[pathlib.Path], surface: pathlib.Path
) -> list[str]:
    """Rule 7: compiled concrete `*_into` methods match registry `into:` declarations."""
    errors: list[str] = []
    profiles_by_crate: dict[str, list[pathlib.Path]] = {}
    for path in files:
        crate = path.stem.split("+", 1)[0].replace("-", "_")
        profiles_by_crate.setdefault(crate, []).append(path)

    for fam in reg.families:
        dest_layers = [layer for layer in fam.layers.values() if layer.has_dest and layer.trait_name]
        if not dest_layers:
            continue
        crate_profiles = profiles_by_crate.get(fam.crate, [])
        if fam.destination_policy and any(op.into for op in fam.ops) and not crate_profiles:
            errors.append(
                f"{surface}: missing compiled profile for crate `{fam.crate}` with declared "
                f"destination methods ({fam.where})"
            )
            continue
        for path in crate_profiles:
            lines = path.read_text(encoding="utf-8").splitlines()
            trait_methods: dict[tuple[tuple[str, ...], str], list[Item]] = {}
            for raw in lines:
                item = parse_fn(raw)
                if item is None or len(item.path) < 3:
                    continue
                if strip_generics(item.path[0]) != fam.crate:
                    continue
                trait_path = tuple(strip_generics(p) for p in item.path[:-1])
                trait_methods.setdefault((trait_path, item.name), []).append(item)

            for layer in dest_layers:
                assert layer.trait_name is not None
                expected_trait_path = (fam.crate, layer.trait_name)
                declared_into_ops: set[str] = set()
                for op in fam.ops:
                    if layer.name not in op.layers or not op.into:
                        continue
                    # Bare override parameters (e.g. WR) are substituted by codegen
                    # and retain the layer's outer type. Named containers override it.
                    expected_expr = op.dest or layer.dest_expr or ""
                    expected_label = _dest_label(expected_expr, layer)
                    method = f"{op.name}_into"
                    declared_into_ops.add(method)
                    matches = trait_methods.get((expected_trait_path, method), [])
                    if not matches:
                        errors.append(
                            f"{path.name}: advertised destination mode(s) [{', '.join(op.into)}] "
                            f"for `{op.name}` ({fam.where}) has no compiled method "
                            f"`{fam.crate}::{layer.trait_name}::{method}`"
                        )
                        continue
                    valid = False
                    for item in matches:
                        has_dest = _dest_type_matches(
                            last_param(item.params), expected_expr, layer, fam.crate
                        )
                        has_unit_res = bool(UNIT_RESULT_RE.search(item.ret))
                        if has_dest and has_unit_res:
                            valid = True
                            break
                    if not valid:
                        errors.append(
                            f"{path.name}: compiled destination method "
                            f"`{fam.crate}::{layer.trait_name}::{method}` does not take `{expected_label}<...>` "
                            f"and return `Result<()>` ({fam.where}):\n    {matches[0].line}"
                        )
                # Reject unadvertised `*_into` methods compiled onto the concrete layer trait.
                for (trait_path, method), items in sorted(trait_methods.items()):
                    if trait_path != expected_trait_path or not method.endswith("_into"):
                        continue
                    if method in declared_into_ops:
                        continue
                    for item in items:
                        if item.line in reg.signatures or item.line in reg.exception_lines:
                            continue
                        errors.append(
                            f"{path.name}: compiled destination method "
                            f"`{fam.crate}::{layer.trait_name}::{method}` is not declared in "
                            f"`into:` ({fam.where}):\n    {item.line}"
                        )
    return errors


def check_generated_docs(reg: Registry, root: pathlib.Path) -> list[str]:
    """Rule 9: `docs/spec/generated/api-ops.md` agrees with `destination_policy;` registries."""
    doc_path = root / "docs/spec/generated/api-ops.md"
    if not doc_path.exists():
        return []
    text = doc_path.read_text(encoding="utf-8")
    errors: list[str] = []

    for fam in reg.families:
        if not fam.destination_policy:
            continue
        begin = f"<!-- api-ops:{fam.family}:begin -->"
        end = f"<!-- api-ops:{fam.family}:end -->"
        if begin not in text or end not in text:
            errors.append(
                f"docs/spec/generated/api-ops.md: missing `{begin}`..`{end}` section for "
                f"`{fam.family}` ({fam.where})"
            )
            continue
        section = text.split(begin, 1)[1].split(end, 1)[0]

        # 1. Verify `Suffixes` column in the `## <family>` summary table.
        policy_heading = "### Destination policy"
        if policy_heading not in section:
            errors.append(
                f"docs/spec/generated/api-ops.md: `{fam.family}` section is missing "
                f"`{policy_heading}` ({fam.where})"
            )
            continue
        summary_part, after_policy = section.split(policy_heading, 1)
        summary_rows: dict[str, str] = {}
        for line in summary_part.splitlines():
            m = re.match(r"^\| `(\w+)` \|.*\| ([^|]+) \|$", line)
            if m:
                summary_rows[m.group(1)] = m.group(2).strip()
        for op in fam.ops:
            parts = [f"`{op.name}`"]
            if op.options is not None:
                parts.append(f"`{op.name}_with`")
            if op.into:
                parts.append(f"`{op.name}_into` ({_mode_list(op.into)})")
            expected_suffixes = ", ".join(parts)
            got_suffixes = summary_rows.get(op.name)
            if got_suffixes is None:
                errors.append(
                    f"docs/spec/generated/api-ops.md: `{fam.family}` summary table is missing "
                    f"op `{op.name}` ({fam.where})"
                )
            elif got_suffixes != expected_suffixes:
                errors.append(
                    f"docs/spec/generated/api-ops.md: `{fam.family}` summary suffixes for "
                    f"`{op.name}` drift from registry ({fam.where}):\n"
                    f"    expected: {expected_suffixes}\n"
                    f"    found:    {got_suffixes}"
                )
        extra_summary = sorted(set(summary_rows) - {op.name for op in fam.ops})
        for name in extra_summary:
            errors.append(
                f"docs/spec/generated/api-ops.md: `{fam.family}` summary table lists unknown "
                f"op `{name}` ({fam.where})"
            )

        # 2. Verify `### Destination policy` rows.
        policy_rows: list[tuple[str, ...]] = []
        for line in after_policy.splitlines():
            if line.startswith("### "):
                break
            if not line.startswith("| `"):
                continue
            # Split unescaped pipe delimiters (`\|` belongs inside rationale text).
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            if len(cells) == 8:
                policy_rows.append(
                    (
                        cells[0].strip("`"),
                        cells[1],
                        cells[2],
                        cells[3],
                        cells[4],
                        cells[5],
                        cells[6],
                        cells[7],
                    )
                )
        expected_rows: list[tuple[str, ...]] = []
        for op in fam.ops:
            dest_class = op.destination_class or "unclassified"
            view_route = op.view_route or "—"
            if op.destructive_aliasing == "allowed":
                aliasing = "allowed"
                if op.destructive_aliasing_rationale is not None:
                    aliasing += f": {_esc_md(op.destructive_aliasing_rationale)}"
            elif op.destructive_aliasing == "forbidden":
                aliasing = "forbidden"
            else:
                aliasing = "unclassified"
            current = _mode_list(op.into)
            if op.target_into is None:
                target, planned = "Undecided", "—"
            else:
                target = _mode_list(op.target_into)
                planned = _mode_list(op.planned_into)
            rationale = _esc_md(op.into_rationale) if op.into_rationale is not None else "—"
            expected_rows.append(
                (op.name, dest_class, view_route, aliasing, current, target, planned, rationale)
            )

        if policy_rows != expected_rows:
            got_by_op = {row[0]: row for row in policy_rows}
            exp_by_op = {row[0]: row for row in expected_rows}
            reported = False
            for row in expected_rows:
                got = got_by_op.get(row[0])
                if got != row:
                    errors.append(
                        f"docs/spec/generated/api-ops.md: `{fam.family}` destination policy row "
                        f"for `{row[0]}` drifts from registry ({fam.where}):\n"
                        f"    expected: {row}\n"
                        f"    found:    {got}"
                    )
                    reported = True
            for name in sorted(set(got_by_op) - set(exp_by_op)):
                errors.append(
                    f"docs/spec/generated/api-ops.md: `{fam.family}` destination policy table "
                    f"lists unknown op `{name}` ({fam.where})"
                )
                reported = True
            if not reported:
                errors.append(
                    f"docs/spec/generated/api-ops.md: `{fam.family}` destination policy row "
                    f"order drifts from registry ({fam.where})"
                )
    return errors


def check(surface: pathlib.Path, root: pathlib.Path) -> list[str]:
    reg = parse_registries(root)
    errors: list[str] = []
    files = sorted(p for p in surface.glob("*.txt") if p.name != "allowlist.txt")
    if not files:
        return [f"{surface}: no snapshot files"]

    # 6. destination policy classification and integrity
    errors.extend(check_destination_policy(reg))

    # 7. compiled concrete destination methods match declared `into:` modes
    errors.extend(check_compiled_destination_methods(reg, files, surface))

    # 9. generated reference page agrees with destination_policy registries
    errors.extend(check_generated_docs(reg, root))

    traced_traits = reg.generated_layer_traits("traced", with_dest=False)
    eager_traits = reg.generated_layer_traits("eager", with_dest=False)

    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        line_set = set(lines)
        impls = trait_impls(lines)
        traced_impls = trait_impls_for(lines, TRACED_RECEIVERS)
        crate = path.stem.split("+", 1)[0].replace("-", "_")

        # 1. required signatures
        for sig, (op, where) in reg.signatures.items():
            if fn_crate(sig) == crate and sig not in line_set:
                errors.append(f"{path.name}: missing declared signature of `{op}` ({where}):\n    {sig}")

        for raw in lines:
            item = parse_fn(raw)
            if item is None:
                continue
            recv = receivers(item, impls)
            candidates = symbol_candidates(item, recv)
            declared = raw in reg.signatures or raw in reg.exception_lines
            name_excepted = any(c in reg.exceptions for c in candidates)
            names_engine = bool(ENGINE_TYPE.search(raw))
            # 2. declared receiver, spelling and copy shape
            scoped = recv and (SCOPED_NAME.search(item.name) or COPY_SHAPE.search(raw))
            if scoped and not declared and not name_excepted:
                same_name = [sig for sig, (op, _) in reg.signatures.items() if op == item.name]
                hint = (
                    f"; the registry declares `{item.name}` as\n    {same_name[0]}"
                    if same_name
                    else "; declare it in an api_ops! registry (signature or exception) or remove it"
                )
                errors.append(
                    f"{path.name}: undeclared eager entry point {sorted(candidates)[0]}{hint}\n    found: {raw}"
                )
            # 3. engine type on an eager item: only exact declared signatures
            if names_engine and (recv or EAGER_TYPE.search(raw)) and not declared:
                errors.append(
                    f"{path.name}: eager entry point names an engine outside the declared session boundary; "
                    f"make it an EagerSession method or declare its exact signature:\n    {raw}"
                )

            # 8. no accidental eager or traced mutation (#3371)
            if not declared:
                if MUT_EAGER_OR_TRACED_RE.search(item.params):
                    errors.append(
                        f"{path.name}: accidental eager/traced mutation: public function takes "
                        f"`&mut TracedTensor` or `&mut EagerTensor`:\n    {raw}"
                    )
                elif item.owner in ("TracedTensor", "EagerTensor") and MUT_SELF_RE.match(item.params):
                    errors.append(
                        f"{path.name}: accidental eager/traced mutation on `{item.owner}::{item.name}` "
                        f"(`&mut self`):\n    {raw}"
                    )
                else:
                    is_mut_shape = (
                        item.name.endswith("_into")
                        or item.name.endswith("_in_place")
                        or bool(DEST_PARAM_RE.search(item.params))
                    )
                    if is_mut_shape:
                        is_traced_owner = (
                            item.owner in TRACED_RECEIVERS
                            or item.owner in traced_traits
                            or item.owner in traced_impls
                        )
                        is_eager_non_session = (
                            item.owner in EAGER_NON_SESSION_RECEIVERS
                            or item.owner in eager_traits
                            or bool(recv - {"EagerSession"})
                        )
                        is_eager_session = item.owner == "EagerSession" or "EagerSession" in recv
                        if is_traced_owner:
                            errors.append(
                                f"{path.name}: accidental traced mutation method "
                                f"`{item.owner}::{item.name}`:\n    {raw}"
                            )
                        elif is_eager_non_session:
                            errors.append(
                                f"{path.name}: accidental eager mutation method "
                                f"`{item.owner}::{item.name}`:\n    {raw}"
                            )
                        elif is_eager_session and raw not in LEGACY_EAGER_DEST_SIGNATURES:
                            errors.append(
                                f"{path.name}: accidental eager mutation method "
                                f"`{item.owner}::{item.name}` (undeclared eager destination or "
                                f"in-place mutation):\n    {raw}"
                            )

    # 4. stale exceptions, in every tenferro-ad profile
    for profile in sorted(surface.glob("tenferro-ad*.txt")):
        lines = profile.read_text(encoding="utf-8").splitlines()
        line_set = set(lines)
        impls = trait_impls(lines)
        names: set[str] = set()
        for line in lines:
            item = parse_fn(line)
            if item:
                names |= symbol_candidates(item, receivers(item, impls))
        for symbol, ex in sorted(reg.exceptions.items()):
            if symbol.startswith("tenferro_ad::") and symbol not in names:
                errors.append(f"{profile.name}: exception {ex} lists `{symbol}`, which is not a public function")
        for sig, ex in sorted(reg.exception_lines.items()):
            if fn_crate(sig) == "tenferro_ad" and sig not in line_set:
                errors.append(f"{profile.name}: exception {ex} lists a signature that is not public:\n    {sig}")

    # 5. no retired symbol: a tombstone is not an allowance (#2685).
    if reg.retired:
        for path in files:
            lines = path.read_text(encoding="utf-8").splitlines()
            keys = surface_keys(lines, trait_impls(lines))
            normalized = {normalize(line) for line in lines}
            for symbol, (ex, where) in sorted(reg.retired.items()):
                if retired_is_public(symbol, keys, normalized):
                    errors.append(
                        f"{path.name}: retired registry entry {ex} is public in this profile:\n"
                        f"    symbol: {symbol}\n"
                        f"    registry: {where}"
                    )
    return errors


def destination_report(root: pathlib.Path) -> tuple[str, int]:
    """Summarize destination policy progress and flag unresolved #3349 targets.

    Returns `(markdown_report, unresolved_target_count)`. Target declarations
    stay explicitly distinct from per-backend execution evidence.
    """
    reg = parse_registries(root)
    lines: list[str] = [
        "# Destination API Registry Coverage Report (#3349, #3371)",
        "",
        "Registry targets and current `into:` declarations concern public concrete",
        "method signatures only; they do not certify per-backend (CPU, CUDA, Metal,",
        "ROCm) direct write vs. same-device fallback vs. unsupported execution.",
        "",
        "| Family | Registered | Implemented targets | Unresolved targets | Intentional omissions |",
        "|---|---:|---:|---:|---:|",
    ]
    unresolved_rows: list[tuple[str, OpSpec]] = []
    for fam in reg.families:
        if not fam.destination_policy:
            continue
        implemented = 0
        unresolved = 0
        omissions = 0
        for op in fam.ops:
            if op.target_into is None or op.planned_into:
                unresolved += 1
                unresolved_rows.append((fam.family, op))
            elif not op.target_into:
                omissions += 1
            else:
                implemented += 1
        lines.append(
            f"| `{fam.family}` | {len(fam.ops)} | {implemented} | {unresolved} | {omissions} |"
        )

    lines.append("")
    if unresolved_rows:
        lines.append(
            f"Status: UNRESOLVED TARGETS ({len(unresolved_rows)} operations still have planned "
            "modes) — every unresolved target names its linked blocker and remaining scope below; "
            "keep #3349 open until every agreed `target_into` mode is implemented and verified."
        )
        lines.append("")
        lines.append("| Family | Op | Current | Target | Planned | Remaining scope / tracker |")
        lines.append("|---|---|---|---|---|---|")
        for family, op in unresolved_rows:
            current = _mode_list(op.into)
            target = _mode_list(op.target_into) if op.target_into is not None else "Undecided"
            planned = _mode_list(op.planned_into) if op.target_into is not None else "unclassified"
            scope = (
                _esc_md(op.into_rationale)
                if op.into_rationale
                else "UNLINKED — add `into_rationale` naming the linked blocker and remaining scope"
            )
            lines.append(f"| `{family}` | `{op.name}` | {current} | {target} | {planned} | {scope} |")
    else:
        lines.append("Status: ALL TARGETS IMPLEMENTED (0 unresolved targets).")
    return "\n".join(lines) + "\n", len(unresolved_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--surface-dir", type=pathlib.Path)
    parser.add_argument("--root-dir", type=pathlib.Path, default=ROOT)
    parser.add_argument(
        "--destination-report",
        action="store_true",
        help="Print the destination policy coverage report and unresolved #3349 targets.",
    )
    parser.add_argument(
        "--fail-on-unresolved-targets",
        action="store_true",
        help="Exit non-zero if any destination_policy op still has planned target_into modes.",
    )
    args = parser.parse_args()
    if not args.destination_report and args.surface_dir is None:
        parser.error("--surface-dir is required unless --destination-report is given")

    errors: list[str] = []
    if args.surface_dir is not None:
        errors.extend(check(args.surface_dir, args.root_dir))
    else:
        reg = parse_registries(args.root_dir)
        errors.extend(check_destination_policy(reg))
        errors.extend(check_generated_docs(reg, args.root_dir))

    unresolved = 0
    if args.destination_report or args.fail_on_unresolved_targets:
        report_text, unresolved = destination_report(args.root_dir)
        if args.destination_report:
            sys.stdout.write(report_text)
        if args.fail_on_unresolved_targets and unresolved > 0:
            errors.append(
                f"destination policy still has {unresolved} unresolved target(s); keep #3349 open"
            )

    if errors:
        print(
            "api-registry-conformance: the compiled surface or destination policy does not match "
            "the registries (#2602, #2685, #3371):",
            file=sys.stderr,
        )
        for e in errors:
            print(f"- {e}", file=sys.stderr)
        return 1
    print("api-registry-conformance: ok", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
