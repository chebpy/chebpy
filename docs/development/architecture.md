# Architecture

This page describes how the `chebpy` source is organised: the two runtime type
hierarchies, the layered module import graph and its direction rule, where the
`Chebfun` implementation lives, and which files this repository owns versus
those synced from the [Rhiza](https://github.com/jebel-quant/rhiza) template.

## Type hierarchies

`chebpy` has **two** abstract hierarchies that meet in `Classicfun`. One
describes a function on the reference interval `[-1, 1]`; the other places such
a function onto an arbitrary interval `[a, b]`.

```text
Onefun (abstract)                 a function on the reference interval [-1, 1]
└─ Smoothfun (abstract)
   ├─ Chebtech                    Chebyshev series      (aperiodic functions)
   └─ Trigtech                    Fourier series        (periodic functions)

Fun (abstract)
└─ Classicfun (abstract)          maps [-1, 1] ↔ [a, b]; wraps one Onefun
   ├─ Bndfun                      bounded interval, affine map
   ├─ CompactFun                  (semi-)infinite interval via numerical-support truncation
   └─ Singfun                     endpoint singularities via a non-affine clustering map
```

A `Classicfun` **holds an `Onefun`** (its representation on `[-1, 1]`) together
with the interval or map that places it on `[a, b]`. The choice of `Onefun`
subclass is orthogonal to the choice of `Classicfun` subclass: e.g. a `Bndfun`
usually wraps a `Chebtech`, but a periodic piece wraps a `Trigtech`.

### The `Chebfun` container

`Chebfun` is the user-facing class. It is **not** part of the `Fun` hierarchy;
it is a container holding an ordered array of `Fun` pieces over a `Domain`
(one piece per sub-interval between breakpoints). Piecewise operations
(arithmetic, calculus, root-finding, `conv`, …) fan out over the pieces.

```text
Chebfun ──holds──▶ [ Fun, Fun, … ]      one piece per sub-interval
                     each Fun ──holds──▶ Onefun on [-1, 1]
```

## Module layering

Modules are organised into layers. **A module imports only from strictly lower
layers** (plus, in a few cases, siblings in its own layer). There are no
exceptions: see [Import direction](#import-direction).

```text
L7  High-level API / apps   api · quasimatrix · gpr
L6  Container + impl         chebfun · _construction · _convolution ·
                             _pointwise · _singular_construction · _ufuncs
L5  Classicfun pieces        bndfun · compactfun · singfun
L4  Interval-mapped base     classicfun
L3  Reference reps (Onefun)  chebtech · trigtech
L2  Numerical kernels        algorithms · chebyshev
L1  Primitives               utilities · plotting · smoothfun
L0  Foundations              settings · exceptions · decorators · maps · fun · onefun
```

`chebpy/__init__.py` sits above everything as the package facade, re-exporting
the public surface (`chebfun`, `chebpts`, `pwc`, `trigfun`, `CompactFun`,
`Singfun`, `Trigtech`, `Quasimatrix`, `gpr`, …).

Selected module dependencies (runtime imports):

| Module | Imports |
|--------|---------|
| `utilities` | `decorators`, `exceptions`, `settings` |
| `algorithms` | `decorators`, `settings`, `utilities` |
| `chebtech` | `algorithms`, `decorators`, `exceptions`, `plotting`, `settings`, `smoothfun`, `utilities` |
| `trigtech` | as `chebtech`, plus `chebtech` itself |
| `classicfun` | `chebtech`, `trigtech`, `fun`, `decorators`, `exceptions`, `plotting`, `settings`, `utilities` |
| `bndfun` | `classicfun` |
| `compactfun` | `bndfun`, `classicfun`, `exceptions`, `plotting`, `settings`, `utilities` |
| `singfun` | `bndfun`, `classicfun`, `exceptions`, `maps`, `settings`, `utilities` |
| `chebfun` | its five implementation modules, `bndfun`, `decorators`, `exceptions`, `plotting`, `settings`, `utilities` |
| `api` | `algorithms`, `bndfun`, `chebfun`, `exceptions`, `settings`, `utilities` |
| `quasimatrix` | `chebfun`, `exceptions`, `settings` |
| `gpr` | `algorithms`, `chebfun`, `quasimatrix`, `settings` |

## The `Chebfun` implementation modules

`Chebfun` is large, so its self-contained algorithms live in dedicated modules.
The public `Chebfun` methods are **thin, documented wrappers** that delegate:

| Module | Provides | Fronted by |
|--------|----------|------------|
| `_construction.py` | per-piece construction, choosing `Bndfun` or `CompactFun` | the standard Chebfun constructors |
| `_convolution.py` | Hale–Townsend / Gauss–Legendre convolution | `Chebfun.conv` |
| `_pointwise.py` | root-splitting step ops | `Chebfun.abs`, `sign`, `ceil`, `floor`, `maximum`, `minimum` |
| `_singular_construction.py` | endpoint-singularity piece construction | the `sing=` Chebfun constructors |
| `_ufuncs.py` | registers elementwise NumPy ufunc methods | `Chebfun.sin`, `exp`, … |

`_construction` and `_singular_construction` build the list of `Fun` pieces that
a `Chebfun` wraps. They live in this layer, not in `utilities`, because choosing
between `Bndfun`, `CompactFun` and `Singfun` means knowing about the L5 pieces.
None of the implementation modules imports `Chebfun` at runtime, so `chebfun` can
import them all without creating a cycle.

## Import direction

All runtime imports between `chebpy` modules are at module scope, and none points
to a higher layer. The import graph has no cycles, so no function-local imports
are needed to break them.

`_convolution`, `_pointwise` and `_ufuncs` do name `Chebfun` in type annotations.
They import it under `TYPE_CHECKING` only, which has no effect at runtime.

Some modules import a sibling from their own layer: `trigtech` imports `chebtech`,
`chebyshev` imports `algorithms`, `compactfun` and `singfun` import `bndfun`,
`gpr` imports `quasimatrix`, and `chebfun` imports its implementation modules.

## Source ownership: this repo vs Rhiza

This project syncs its development infrastructure from the
[`jebel-quant/rhiza`](https://github.com/jebel-quant/rhiza) template. The
`files:` block of `.rhiza/template.lock` is the authoritative list of
template-owned paths. It is regenerated by every sync, so read it there rather
than trusting a summary kept in prose — a hand-maintained copy of that list goes
stale the first time the template adds or drops a file.

Do not edit those files in place: change them upstream in Rhiza (or via
`.rhiza/template.yml`) and re-sync.

Everything outside that block — and outside `.rhiza/` itself, which is the
template's own config and fixtures — is owned here and may be edited freely:
`src/chebpy/**`, `pyproject.toml`, `README.md`, `mkdocs.yml`, the project
notebooks, and this repo's own tests and docs. Note that the block does reach
into `tests/` and `docs/`, so check it before assuming a file there is ours.

Two seams exist for repo-specific settings that would otherwise tempt an edit to
a template-owned file:

- The root `Makefile` is template-owned, but it is only a shim over
  `uv run rhiza-task <task>`. Repo-specific `make` variables and one-off targets
  belong in an uncommitted `local.mk`, which the shim `-include`s.
- Task settings that differ from the CLI defaults (the coverage floor, extra
  mkdocs packages, ...) live in `[tool.rhiza-task]` in `pyproject.toml`, which is
  owned here.

When scoring or reviewing the repo, attribute gaps in Rhiza-managed files to the
template (fix upstream), and gaps in the owned files to this project.
