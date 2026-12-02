# Reject reintroduced retired registry entries (#2685)

Issue: https://github.com/tensor4all/tenferro-rs/issues/2685

## Decisions

- **Treat `status: retired` as a tombstone, not an allowance.** The `api_ops!`
  macro already parsed and validated `retained|retired`, but the conformance
  checker ignored the status and collected retired symbols into the same
  exception sets as retained ones, so a removed symbol could come back without
  a diagnostic. Retired rows now feed a separate set and permit nothing.
- **Match a retired entry by crate and name, not by its rendered path.** The
  compiled surface renders a free function under the module that defines it,
  and rustdoc JSON renders re-exports under the original item, so a literal
  path comparison would pass when a retired function merely moves or is
  re-exported. Matching the name within the crate catches both; the crate
  prefix keeps unrelated crates out.
- **Keep the owner for trait and type methods.** A bare name match would
  reject legitimate same-named methods (`EinsumOps::einsum` is not the retired
  `TraceContextEinsumExt::einsum`), so a symbol with an upper-case owner
  segment is matched with that owner. Lower-case segments are module paths and
  are dropped.
- **Report the symbol, the profile and the registry entry.** Each failure names
  all three, so the fix is a surface change or a registry edit, not a hunt.
- **Classify the checker and its self-test as CI-only.** Neither is Rust and
  the device suite never imports them, so a change to either re-runs the
  CI-configuration lane and must not reserve the paid GPU lane. The self-test
  joins the `ci-config` profile so a CI-only change still runs its only local
  guard (the `api-surface` job already runs it unconditionally).

## Verification conclusions and constraints

- The self-test synthesizes a conforming surface from the registries and now
  reintroduces the retired linalg E08 function and the retired einsum E07 trait
  method; both fail in their own profile and in every other profile, and an
  empty conforming surface still passes. A control case confirms that the same
  method name under a different owner is accepted.
- Scope decision recorded in the checker docstring: rule 2 covers unregistered
  eager core aliases (public functions owned by or implemented for an eager
  receiver, including trait methods and re-exported paths); a free helper over
  eager values with no eager receiver stays out of scope unless it names an
  engine type. This change extends no receiver set.
- Not verified locally: the retired rule against a freshly compiled surface.
  The api-surface job compiles it on code PRs; locally the self-test is the
  guard, and the workspace here has neither the pinned nightly nor
  `cargo-public-api`. Current tree checked by inspection: none of the retired
  names is public, so the new rule has no false positive today.
- The matching rule depends on the rustdoc JSON receiver attribution already
  documented as a known limit: a renamed re-export of an eager type is checked
  under the original type name, and a blanket `impl<T> Trait for T` is not
  attributed to the eager receivers. The same limit applies to a retired trait
  method implemented only through such a blanket impl.
