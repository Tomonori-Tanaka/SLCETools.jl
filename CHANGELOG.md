# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); this package predates a tagged
release, so everything lives under *Unreleased*.

## [Unreleased]

### Maintenance — Julia 1.13 in the test matrix (2026-12-11)

- The test-only JET bound is widened to `0.11, 0.12, 0.13` (JET 0.11 does not
  install on Julia 1.13) and CI runs the test suite on Julia 1.12 and 1.13. The
  suite passes unchanged on Julia 1.13.5.

### Fixed — a malformed number in a VASP file names the file and the place (2026-11-15)

`read_poscar`, the OSZICAR reader (`M_int` and `lambda*MW_perp` blocks) and the INCAR
value lists (template `MAGMOM` / `SAXIS`, `M_CONSTR`) parsed numbers with a bare
`parse(Float64, …)`, whose error quoted the token and nothing else — on a batch of
hundreds of OSZICARs it did not say which file. They now go through `_vasp_float` /
`_vasp_int`, which name the file, the line or block, and the token (still an
`ArgumentError`). `write_poscar` also checks that its species grouping accounts for
every atom before writing (a dependency on `Crystal`'s species invariant, stated where
it is used). No value read from a valid file changes. (OPEN-WORK T-3.)

### Fixed — CI restored: JET-typed JSON escape loop, `oszicar_to_extxyz` in the manual (2026-10-05)

Both CI jobs had been red since the `oszicar_to_extxyz` landing (2026-08-20, 08-25):

- **JET** flagged `_emit_json`'s `ch < '\x20'` as a non-boolean condition — the
  character iterated from an `AbstractString`-typed value inferred as `Any`, so the
  comparison's return type widened to a union with a third-party `Cmp` type. The loop
  variable is now declared `ch::Char`; no behavior change (every `AbstractChar`
  converts, and the escape table is the same).
- **Documenter** (`checkdocs = :exports`) refused the build because the exported
  `SLCETools.VASP.oszicar_to_extxyz` had no `@docs` entry. The VASP guide gains a
  "Generating a self-contained extended-XYZ training set" subsection with the
  docstring, and the API page's VASP paragraph names it.

### Added — `oszicar_to_extxyz`: the VASP → extended-XYZ generator (2026-08-20, adiabatic-moment step 2)

`SLCETools.VASP.oszicar_to_extxyz(out, oszicars, poscar; incar, constraint_mode,
...)` turns constrained-noncollinear OSZICARs (plus the POSCAR that defines the
structure — an OSZICAR carries no positions) into the self-contained extended-XYZ
training container `SLCE.write_extxyz` owns. This is the ONE place that knows
VASP's vocabulary for the adiabatic-moment channel:

- **both** moment tables are read in one pass — `MW_int` (cols 2-4, the smoothed
  decomposition the constraint acts on) and `M_int` (cols 5-7, `moments_bare`,
  the projection target) — the `lambda*MW_perp` block becomes the constraining
  field, `E_p` is subtracted with the `Oszicar` reader's exact pairing rule, and
  every spin-channel quantity is rotated from the SAXIS frame;
- `constraint_mode` / `soc` are read from the INCAR (`I_CONSTRAINED_M`,
  `LSORBIT`) when not declared, and a declared mode is cross-checked against the
  INCAR (loud on mismatch); **mode 1 requires the INCAR** — the constraint axes
  live in `M_CONSTR` (normalized to unit axes; zero = unconstrained atom) and
  cannot be reconstructed from converged moments where `‖M‖ → 0`;
- the axis-consistency gates (`SLCE.check_moment_gates`) run before writing —
  a violating set never becomes a file — and the info line records
  `field_sign=vasp:lambda*MW_perp` plus `source=oszicar:<n>:sha256:<digest>`;
  after generation the INCAR is never consulted again.

Smoked on the real FeGe τ0.1 archive (20 configs): mode/soc auto-read, bitwise
read-back, bit-agreement with the production `Oszicar` reader on energy/field,
∠(MW, M_CONSTR) p99 0.09°. New dep: the `SHA` stdlib (source digests).

### Fixed — OSZICAR reader: three silent-corruption paths (review 2026-08-11 M8/M9/M10)

- **An empty final `lambda*MW_perp` block now wins as computed-and-zero.** The
  copy was gated on the block having parseable rows, so a final block whose
  constraint no longer acted (or a file truncated mid-block) silently kept an
  EARLIER block's stale nonzero field — injecting stale torque targets into a
  co-fit. The commit is now unconditional per block, with a warning naming the
  empty-final-block case.
- **`E_p` is paired with its own ionic step.** Energy and penalty were
  independently last-wins over the whole file, so a truncated/still-running
  OSZICAR whose tail printed a new `E_p` but no `F=` subtracted an unrelated
  step's penalty (silently, below `ep_warn`). The committed `E_p` is now the
  last one printed before the accepted `F=` line; a final step with no `E_p`
  lines of its own subtracts nothing.
- **A signed collinear template MAGMOM yields magnitudes.** The `n`-length
  branch of `_magmoms_from_template` returned the raw signed values
  (`MAGMOM = 3*3.0 3*-3.0`, the standard AFM idiom, then died far away in
  `_moment_matrix`'s non-negativity check); it now takes `|·|`, matching the
  noncollinear branch's norm. This path was previously untested.

### Fixed — engine doors: mis-sized coefficient fields are refused (review 2026-08-11 M7)

`multipole_average(q, c, lmax)` read `c[lm_index(l, m)]` for every `l ≤ lmax`
under `@inbounds` with no size check — a public-API out-of-bounds read returning
a plausible-looking multipole vector for a short `c`. All three methods now
require `(lmax+1)² ≤ length(c)` (via `_field_lmax`, which also enforces the
perfect square), and `site_potential` derives its order through `_field_lmax`
instead of a bare `isqrt` (a mis-sized field used to silently lose its tail).

### Fixed — `_bisect` converges on the bracket alone

**Changes `thermal_averaged_m` near `T_MF` at up to the ~1e-5 relative level.**
The absolute `|f(m)| ≤ tol` early exit is not scale-free: near `τ → 1`,
`f'(m*) ≈ 2(1/τ − 1) → 0`, so it fired at `|m − m*| ≈ tol/f'` — rel. error
8.6e-6 at τ = 0.99999, throwing away the digits the 0.03 `_langevin` crossover
had just bought, and making `thermal_averaged_m` disagree with the Anderson
path by ~1e-5. Bracket-only convergence reaches ≤ 9.4e-13 absolute across the
grid. New gate: a 256-bit BigFloat bisection oracle, bound 5e-12 absolute (≥ 5×
headroom; the reverted early exit leaves 3.5e-7 at τ = 0.99999, so the mutation
is resolved by 5 orders).

### Fixed — smaller review items

- `_tensor_state`'s ordered-limit gate `norm(g) > 1e-12` is now relative to the
  exchange scale (`g` carries the model's energy units; τ is scale-invariant,
  so the gate must be too — the `_multipole_state` sibling already was).
- Template `SAXIS` is validated at parse: 2 components used to surface as a
  `BoundsError` deep inside `_saxis_rotation`, 4 were silently truncated.
- Every `read_poscar` error message now names the file path (a loop over many
  POSCARs used to fail with "bad lattice vector on line 3" and no file).
- `ExchangeModel(model)`'s dropped-SALC warning no longer mislabels
  displacement-carrying SALCs as "higher-l" and no longer recommends
  `MFASampler(model)` on a joint model (the one call that would then throw);
  the "molecular field" naming collision between `exchange.jl`'s two sign
  conventions is resolved (the aligning field is `h = −g`; `g` is the raw
  contraction `_site_coeffs` consumes).

### Fixed — `_langevin`'s series/closed-form crossover lowered 0.1 → 0.03

**Changes fitted numbers at the ~1e-9 relative level near `T_MF`.** At the old
crossover the Maclaurin branch's truncation error (~κ⁷/4725, up to ~6e-10 just
below 0.1) exceeded the closed form's cancellation error by four orders, and the
~2e-11 branch jump kept `_anderson_solve`'s `tol = 1e-13` unreachable near
`T_MF` — the solver silently burned all 2000 iterations (audit 2026-08-01 #19).
At 0.03 both branches are ≲ 5.4e-15 absolute and the jump is ~1.4e-15 (measured
against a 256-bit BigFloat oracle). New gate: `_langevin` vs the BigFloat
closed form on a grid spanning both branches and the old crossover region, bound
`1e-13` absolute (~20× headroom over the measured worst case; a reverted
crossover leaves ~2e-13…2e-11 error on the in-gap grid points, so the mutation
is resolved), plus odd symmetry and branch continuity.

### Fixed — MFA docstrings no longer contradict the code

Three corrections (audit 2026-08-01 #21), no behavior change: `MFASampler` and
`sample` claimed *every* spin is drawn from `vMF(ê_a, κ_a)` — for tensorial
`ExchangeModel` and any `MultipoleModel` the draw is single-site Metropolis on a
Bingham / higher-multipole potential (the point of P3/P4); `Abar` was described
as "spectral radius 1" — `ρ` is the largest *algebraic* eigenvalue, so a
frustrated reference can leave `Ā`'s spectral radius above 1 (only the largest
eigenvalue is pinned); `sphere_quadrature`'s docstring now states the 256-node
default cap that `_quadrature_size` applies (explicit `ntheta`/`nphi` stay
uncapped).

### Fixed — OSZICAR energies no longer carry the constraint penalty `E_p`

**Changes fitted numbers** for constrained runs away from self-consistency. A
constrained-moment run's `F`/`E0` include exactly one copy of the penalty
`E_p = Σₐ λ‖M_⊥,a‖²` (verified against the OUTCAR component sum) — an artifact of
the constraining machinery, not part of the spin Hamiltonian being fitted. The
`Oszicar` reader used to ignore the `E_p = …` line entirely, so every datum's
energy was biased by a configuration-dependent amount: negligible (~1e-35) near
self-consistency, meV-scale exactly where sampled configurations live (audit
2026-08-01 #20). `read_configs` now parses the line (last one — the converged
step — wins, like every other block) and subtracts it; a new `ep_warn` kwarg
(default `1e-3` eV, `Inf` silences) warns when `|E_p|` is large enough that the
converged moments deviate materially from the directions the datum claims.
Unconstrained files (no `E_p` line) are untouched, so the Magesty-parity oracle
suite is unaffected. Gates: hand-arithmetic energy checks on hand-written
constrained fixtures (`F − E_p`, `E0 − E_p`, last-step-wins), the warning
threshold in both directions, and the unconstrained no-op.

### Changed — `write_inputs` refuses a template MAGMOM as a magnitude source

**Breaking** for callers who relied on `write_inputs(...; base = <INCAR>)` with no
explicit `magmoms`. A template INCAR's MAGMOM is in the *previous run's* POSCAR
(species-grouped) order; `write_inputs` documented the magnitudes it resolves as
crystal-ordered and then applied the POSCAR permutation on top, so on a crystal
whose species are not already grouped each magnitude landed on the wrong atom —
silently, with both files internally well-formed (audit 2026-08-01 #18; verified
on `species = [1,2,1]`, where the second Fe got Nd's moment). Convention decision
(option c): the template's MAGMOM is now **refused** as a magnitude source with a
message naming the two escapes — pass `magmoms` explicitly (scalar / per-atom in
crystal order / per-species map), or call `write_incar` directly to reuse a
template's magnitudes verbatim in the caller's own atom order. A template with
explicit `magmoms` keeps working: its other tags are reused and its MAGMOM /
M_CONSTR lines replaced, as before.

New gates: the refusal itself (fires before anything is written); `base =`
coverage with explicit magnitudes (previously zero); a POSCAR↔INCAR per-atom
identity gate whose oracle matches atoms by *position* through `read_poscar`
(never `_poscar_order`) on a species pattern whose grouping permutation is
non-involutive (`[2,1,2,1]` — the old `[2,1,2]` fixture had `perm == invperm`,
so a perm↔invperm mutation was unkillable); and the same identity on a B2 FeRh
`(3,1,1)` supercell with interleaved species.

### Changed — `reference`/`init` matrices use the family unit-direction door

**Breaking for callers who passed scaled spin vectors.** The MFA and Metropolis
samplers' `reference` (and the Metropolis `init`) no longer normalize anything
nonzero: `_unit_reference` (formerly `_normalize_reference`) delegates to
`SLCE.SpinConfiguration` — each column must be finite and within `1e-6` of unit
norm, and is projected exactly onto the sphere; a moment-scaled column
(`‖e‖ = 1.7`) is **refused** with a message telling the caller to normalize
deliberately. This closes the audit 2026-08-01 #1 rank-3 inconsistency (the
same matrix was refused at SLCE's doors and silently normalized here) and
removes the silent-laundering path for wrong objects (a transposed 3×3 block, a
moment matrix) that unconditional normalization admitted. For a column the old
door accepted as already unit-to-rounding, the projection is the identical
`v/‖v‖` arithmetic, so sampler output is unchanged for legal inputs.

### Changed — internal names spelled out (no public surface touched)

The `STYLE_GUIDE.md` §1 naming contract's safe tier, applied: internal locals and
private helper functions now spell their words out. Nothing exported, nothing in the
`public` tier, no struct field and no persisted key changed, so this is invisible to
every caller and to every file on disk; the suites are green at the same counts.

Locals: `cfg` → `config`, `idx` → `index`. The Unicode transliterations (`Abar`,
`ehat`) and the physics locals stay as `STYLE_GUIDE.md` §2 mandates.

`STYLE_GUIDE.md` §1.9 records what was renamed and what deliberately was not.

### Fixed — `multipole_average` overflowed to `NaN` on a strong single-site field

`exp(-V)` was accumulated without a shift, so once `max(-V)` passed 709 the
normalization and every accumulator became `Inf` and the ratio `NaN`. `V` spans
`field_scale(c) ≈ 2κ` for a vMF field, so this began at κ ≈ 800 — reached by the
multipole path at τ ≲ 0.004 and by an anisotropy-dominated model at *any* τ, including
the anisotropy-weighted paramagnet the sampler exists for. The `NaN` then propagated
into the magnetizations and surfaced as `InexactError: Int64(NaN)` from the quadrature
sizing, an error naming nothing in this package. The kernel now carries a running
minimum of `V` (an online log-sum-exp); the shift cancels exactly in the ratio, and the
rescale factor is always `< 1`, so it cannot overflow either. `site_probabilities` and
the Python viewer already shifted — this was the kernel feeding the physics.
Gate: `⟨cosθ⟩ = L(κ)` against the closed-form Langevin function at κ up to 5000
(`test_site_engine.jl`).

### Fixed — a `;`-joined template INCAR silently kept its own MAGMOM

VASP allows several tags on one line separated by `;`, and resolves a tag at its first
occurrence. `_tag_key` is anchored at the start of the string, so a `MAGMOM` riding on
such a line was neither recognized nor dropped: it survived into the output ahead of the
appended one, so the run used the *template's* moments while the appended `M_CONSTR` (a
unique tag) constrained toward the sampled ones — an internally inconsistent input, and
a whole active-learning batch labelled at the wrong magnetic state. `_process_template`
now splits on `;` before classifying, and the SAXIS override does the same. A `;`-joined
line that loses nothing is still passed through verbatim, comment included.

### Fixed — smaller validation and numerical-hygiene defects

- `read_poscar` returned a silent **zero-atom** `Crystal` for a POSCAR whose species
  line is blank: `all` is vacuously true on an empty token vector, so the VASP4 branch
  accepted it. Both count guards now require a non-empty list.
- `_perron`'s sign-definiteness tolerance never scaled: `maximum(abs, v; init = 1.0)` is
  a *floor* on a LAPACK-normalized eigenvector, so `tol` was pinned at an absolute
  `1e-8`. On a spread-out mode of a large cell the genuine components approach it.
- The three self-consistency non-convergence warnings tested `Δ > 1e-6`, which is
  `false` for `NaN` — a non-finite residual was reported as converged.

### Added — the documentation is published

- **<https://tomonori-tanaka.github.io/SLCETools.jl/dev/>** — the Documenter site is
  now deployed to GitHub Pages by the `documentation build` CI job (`deploydocs`
  in `docs/make.jl`, `permissions: contents: write` on the job). It was being
  built on every push and then thrown away.
- **Per-line source links work**: `remotes = nothing` / `edit_link = nothing` are
  gone in favour of the real repository, so every docstring on the site links to
  its own lines on GitHub and each page has an "Edit on GitHub" link.
- README carries a docs badge, a CI badge and the site URL.

### Changed — BREAKING: the family-wide naming batch

Follows SLCE.jl's third naming batch (see its `CHANGELOG`); landed in all four
repositories together.

- **`natoms` → `n_atoms`** on `ExchangeModel`, `MultipoleModel` and
  `MetropolisSampler` (the struct field, the inner constructors' positional
  parameter, and `show`). The core spells the same quantity `n_atoms`, and this
  package calls `n_atoms(model)` on a fitted model two lines from reading
  `exch.natoms` on its own digest. `n_atoms(::ExchangeModel)` /
  `n_atoms(::MultipoleModel)` are now methods of the core's generic, so the accessor
  reads the same on a `Crystal`, an `SLCEModel` and a coupling digest.
- **`MultipoleTerm` / `multipole_terms` → `SpinMultipoleTerm` /
  `spin_multipole_terms`** (upstream rename; the bridge and the MC sampler follow).
- **`KB_EV` moved to `SLCE`**, and the private `_resolve_kT` is gone in favour of
  `SLCE.resolve_kt`. This package and SLCEMonteCarlo each carried a copy of both —
  character for character identical, which is what made the duplication a drift
  hazard rather than an obvious bug. `SLCETools.KB_EV` still resolves (it is
  re-published from here) and its value is bit-identical.
- **Prose: `SCE` → `SLCE`, "spin–lattice cluster expansion"** — the ratified name.
  Documentary only; no identifier changed.

### Added — test coverage for the off-diagonal `l=2` single-ion branches

- `_l2_coeffs!` writes five coefficients, and every single-ion test in this package fed
  it a **diagonal** tensor (`diag(1,1,-2)`, `diag(0,0,3)`), on which four of the five are
  identically zero (`axy = ayz = axz = 0` and `axx − ayy = 0`). A swapped `axz ↔ ayz`, a
  sign flip or a dropped factor of 2 in the `m = ±1, ±2` branches was therefore silent
  across the entire suite — while the path is reachable in production, where a fitted
  low-symmetry single-ion tensor would produce an anisotropy axis pointing the wrong way.
  Two new gates in `test_tensorial.jl`: a semantic pin of both writers against `Zlm`
  itself (random non-symmetric, non-traceless `A`), and an end-to-end rotational-covariance
  test through `MFASampler` carrying a control that must fail. Verified by mutation — with
  `ayz`/`axz` swapped, only the two new testsets go red and all 635 pre-existing assertions
  stay green. No behaviour changed.

### Fixed

- `sphere_quadrature`'s docstring was attached to the internal helper
  `_quadrature_size` instead of the function it documents: a docstring binds to the
  next *expression*, and the intervening comment block did not separate them. The
  public function was therefore undocumented and the strict docs build failed with
  `no docs found for 'MeanFieldEngine.sphere_quadrature'`. Only the docstring moved;
  no behaviour changed.

### Changed — sync to SLCE's `TrainingDatum` data layer (BREAKING upstream)

- The OSZICAR reader follows SLCE's `SpinDatum`-type → `TrainingDatum` replacement:
  `read_configs(::Oszicar) -> Vector{TrainingDatum}`. **Absent ≠ zero**: an OSZICAR
  with no `lambda*MW_perp` block now yields `field = torques = nothing` (the field
  was not computed — previously a fabricated zero-filled field, which would have
  claimed an observed `τ = 0` and admitted false torque rows once mixed datasets
  became legal); a present block with zero rows still means "computed, those atoms
  unconstrained". Provenance is stamped per datum (`constrained`/`torque_qualified`
  derived from the field block; new `Oszicar(...; setup_id = ...)` keyword labels
  the computational setup for SLCE's one-setup-per-dataset invariant).
- Test/example sync for SLCE's `isotropy` → `soc` keyword inversion
  (`isotropy = true` ⇒ `soc = false` and vice versa; 14 sites).

### Changed — BREAKING: package renamed SCETools.jl → SLCETools.jl (SLCE family, M0)

- The whole family is renamed to the **spin–lattice cluster expansion (SLCE)**
  stem per `docs/specs/spin-lattice-ce-design.md` §2 (SLCE.jl /
  SLCEMonteCarlo.jl / SLCEDynamics.jl / SLCETools.jl). Package + module name
  changed; **UUID kept** (path-dev Manifests stay resolvable). Old model /
  checkpoint artifacts are unaffected (persistence schemas carry versions,
  not package names).

### Changed — quadrature memoization in the Anderson self-consistency

- The tensorial and full-multipole self-consistency loops
  (`_tensor_state`/`_multipole_state`) no longer rebuild a `SphereQuadrature`
  (Gauss–Legendre solve included) per atom per Anderson iteration: a new
  memoizing `multipole_average(cache::AbstractDict{Int,SphereQuadrature}, c,
  lmax)` method reuses grids keyed on the auto-selected node count
  (`_quadrature_size`, now the single size definition). The cached grid is a
  pure function of that key, so results are **bit-identical** to the two-arg
  form (pinned by a unit test); the caches are caller-owned locals — no global
  state. Sampling near critical slowing speeds up ~1.2–1.7× on the bench
  fixture.

### Fixed — review-pass hardening (whole-package review, 2026-07-18)

- `MetropolisSampler`'s rotation proposal now projects the rotated spin back
  onto the unit sphere each move: compounded Rodrigues rotations previously
  random-walked the column norm off unity (~ε·√n_accepted — harmless except in
  very long chains). Statistically invisible; the antipodal-flip branch was
  already exact. Sampled streams shift at machine epsilon relative to earlier
  runs.
- `write_incar`: removed the never-wired `_species`/`_labels` keywords — a
  per-species magmom `Dict` needs the crystal and is resolved by
  `write_inputs`, as the error message already directed. No caller change.
- `SPEC.md`: added the missing `KB_EV` to the public-unexported tier;
  documented the `ExchangeModel`-skips vs `MultipoleModel`-errors asymmetry
  for (unreachable today) repeated-atom self-bonds in `bridge.jl`.
- Tests synced to SCEFitting's canonical (v4) SALC members: `multipole_terms`
  now emits **one** member per physical bond (both directed contributions
  pre-summed), so the dimer fixtures expect 1 term instead of 2. The
  machine-precision energy gates were already passing — the numerics were
  never affected, only the term-count expectations.

### Added — Metropolis Monte-Carlo sampler (`MetropolisSampler`)

- **`MetropolisSampler(model::SCEPredictor; reference = nothing)` + `sample(...) ->
  MCSample`** (`src/mc/metropolis.jl`): single-spin Metropolis on the **joint** Boltzmann
  distribution of the fitted SCE over its training cell — the correlated sibling of the
  single-site mean-field `MFASampler`, behind the same `sample` verb. The control is
  absolute — exactly one of `temperature` (**kelvin**, converted with the public
  `SCETools.KB_EV`; assumes an eV-fitted model) or `kT` (`k_B·T` in the model's energy
  units, for theory/test runs and non-eV models); no reduced `τ`, no `l=1` Perron scale,
  so any body order works — including models without a bilinear channel. Distinct
  keyword names so a kelvin value can never be silently read as an energy.
  Each attempt contracts the fitted terms against the current neighbor harmonics
  (`ΔE = c_a·ΔZ`, exact for any body order); β enters only in the accept step. Keywords:
  `burnin` / `thin` (sweeps), `step`, `rng`, `init`, and `randomize` (one Haar rotation
  per stored copy — for an isotropic model still exact Boltzmann with uniform absolute
  orientation, e.g. anisotropy training data). A multi-temperature call warm-starts each
  next temperature (high→low = annealing). `MCSample` carries `configs` with parallel
  `kT` / `temperature` [K] / `energy` (that stored config's SCE energy, `j0` excluded) /
  `acceptance` diagnostics. Design record: `docs/specs/mc-sampling.md`; guide:
  `docs/src/guide/mc_sampling.md`. Supercell tiling and thermodynamic observables are
  explicitly deferred.
- The `(4π)^(N/2)`-scaled term digest is factored out of `MultipoleModel(model)` into
  `_scaled_multipole_terms` (`mfa/bridge.jl`) and shared by both consumers — still the
  package's single scale-application site (pure refactor; the P4 suite is the gate).
- Gates (`test/unit/test_mc_sampler.jl`): machine-precision local↔global energy
  consistency against `predict_energy`; the exact two-spin correlation `⟨e₁·e₂⟩ = −L(βJ)`
  (and the energy diagnostic against `J·⟨e₁·e₂⟩`); the single-site Langevin limit;
  `randomize` isotropy invariance (energy + Gram matrix); byte-identical seeded runs;
  guards.
- Guide figures (`docs/src/assets/mc_*.svg`, generated by `docs/figures/`): the dimer
  exact-vs-MC-vs-mean-field correlation, an annealing energy/acceptance trace, and the
  `randomize` orientation zero-mode illustration.

### Fixed — Metropolis lobe-trapping bias (the flip proposal)

- **The single-site Metropolis engine gained an antipodal-flip proposal** (`e → −e` with
  probability 0.2, else the random rotation; both components symmetric, so detailed
  balance holds). A rotation-only chain started at `+ê_a` could not cross the equator
  barrier of a strongly bimodal potential — an `e ↔ −e` symmetric single-ion double-well,
  exactly the `m → 0` regime near/above `T_MF` or a single-ion-only atom — so the drawn
  ensemble sampled one lobe: every odd multipole was silently biased (⟨e·ê⟩ ≈ +1 where
  the label said `m ≈ 0`) while the even `⟨Z_2m⟩` cross-checks kept passing. On an
  asymmetric (l=1-dominated) well the flip is simply rejected with weight `e^{−ΔV}`, so
  ordered-regime draws are unaffected. New regression gates: a deep double-well engine
  test (⟨e_z⟩ ≈ 0, ⟨Z_20⟩ ↔ quadrature) and a sampled single-ion-only atom whose ensemble
  now matches its own `m ≈ 0` label. Metropolis RNG streams change; seeded runs remain
  reproducible.
- **The viewer's mean-moment arrows now update with the τ slider** (`viz/mfa_viewer.py`):
  the animation frames only re-sent the density meshes, so the arrows stayed frozen at the
  first frame's `m` for every τ. Each frame now rebuilds every arrow-size group from that
  frame's per-atom `|m|` (visibility is left to the arrow-size slider). The README notes
  the arrow is a magnitude-only indicator (signed `m` is in the JSON; read the sign from
  the sphere colouring).

### Changed (breaking) — pre-registration API polish

- **The deprecated `MultipoleField` binding is removed** (unreleased package; the cheap
  window is now). Use `MultipoleModel`.
- **`MeanFieldEngine` renames**: `_site_potential` → `site_potential`, `_field_scale` →
  `field_scale` — they were de-facto public (viz layer, docs, tests) while `_`-prefixed,
  and the submodule exported `_` names (a private-marker / export contradiction). The
  engine now exports only the public primitives; the remaining `_` internals are imported
  by the parent via explicit qualification.
- The public-but-unexported tier is now declared with the Julia **`public` keyword**
  (`MultipoleModel`, the viz plumbing, `MeanFieldEngine`, `VASP`), machine-checkable via
  `Base.ispublic` / Aqua.
- Tests / docs build synthetic predictors with the core's new public
  `SCEPredictor(basis, j0, jphi)` — the last SALC-internal touch (`basis.salc_basis.keys`)
  is gone. Fixtures that passed a **short** `jphi` through the old unvalidated 4-argument
  constructor (relying on the other SALCs being implicitly ignored) now pass explicit
  zero-padded vectors.

### Added — guards, shared constants, registration infra

- Negative reduced temperatures are rejected loudly (`sample`, `mfa_sublattice_m`,
  `thermal_averaged_m`) instead of silently aliasing the fully ordered limit.
- `_multipole_state` clamps its Anderson iterate to the lmax-implied bound
  `√((2·lmax+1)/4π)` (a fixed ±1.5 would clip a legitimate `⟨Z_l0⟩` for l ≥ 14) and clamps
  the final `m` to `[−1, 1]`; the *absence* of an upper-τ shortcut in the tensorial /
  multipole solvers is now documented as deliberate (single-ion order persists above the
  exchange `T_MF`).
- The tesseral constants are bound to the core's single definition
  (`SCEFitting.Harmonics.N1/A2/B2`), so the forward mapping here and the core's inverse
  cannot drift.
- Test hardening: `fixed`/`uniform`/`randomize` pinned on the Metropolis path; the JSON
  export is parsed by a real JSON parser (new test-only JSON dep); `write_incar`'s `extra`
  kwarg (incl. `.TRUE.`/`.FALSE.`), zero-SAXIS, template-MAGMOM mismatch, `Oszicar`
  `energy_kind`, `ExchangeModel` Hermiticity/onsite-length, `MultipoleModel`-sampler
  dimension guards, an m-collection sweep, and a real rotation check for `randomize`.
- `LICENSE` (MIT) and a CI workflow (tests + Aqua + JET on Ubuntu/macOS, with the
  path-dev `SCEFitting` checked out as a sibling).

### Changed — review-driven refactor (Tier 0 fixes, Tier 1 hot path, Tier 2 structure)

A four-axis review (numerical, generalist, performance, ideal-package) drove a tiered
refactor. Breaking changes are confined to internals and one renamed type; the headline
`MFASampler` / `sample` / `ExchangeModel` / `write_mfa_distributions` / `SCETools.VASP`
path is unchanged. Unit count 377 → 500; Aqua + JET green.

**Tier 0 — correctness / edge cases** (none affecting normal-operation results):
- Ordered limit (`τ → 0`): the saturated order parameter `m → 1` is now gated on a nonzero
  *l=1* molecular field, not on single-ion presence. A purely single-ion (even-l) atom has
  an `e → −e` symmetric distribution, so `⟨e·ê_a⟩ → 0` — reporting `m = 1` was wrong.
- `sample_vmf` returns `μ` directly for `κ = Inf`, avoiding a NaN when `rand()` returns 0.0.
- The JSON emitter escapes `\n \r \t` and all control characters (RFC 8259).
- Each drawn config gets its own `m` vector (no aliasing across co-τ draws); `MFASample`
  gains `firstindex` / `lastindex`. Dropped the unused `Diagonal` / `det` imports.

**Tier 1 — bit-identical hot path** (verified against the `V_a/β = ⟨E|e_a⟩` machine-precision
gate and the Langevin reduction):
- `multipole_average` tabulates `Z_lm(e)` once per quadrature node (was evaluated twice).
- Internal unit-direction paths use `Harmonics.Zlm_unsafe`, skipping the per-call norm check.
- The many-body `_site_coeffs_all!` dispatches each term through a rank-specialized barrier.

**Tier 2 — public API / structure** (breaking):
- **Export tiering**: a lean exported workflow plus a *public but unexported* tier
  (`MultipoleModel`, `SphereGrid`, `fibonacci_sphere`, `harmonic_basis`, `site_probabilities`,
  and the `SCETools.MeanFieldEngine` kernels), reached by qualification.
- **`MultipoleField` → `MultipoleModel`** (a coupling model, the full-fidelity sibling of
  `ExchangeModel`, not a field); `Base.@deprecate_binding` keeps the old name one minor version.
- **`MFASampler{S}`** is now parametric on its coupling source (single `source::S` field,
  `S ∈ {Nothing, ExchangeModel, MultipoleModel}`), replacing the two `Union{Nothing,…}` fields;
  the draw-path dispatch is type-stable (no `::` assertions).
- **Inner constructors** enforce invariants and are the only build path (`ExchangeModel`,
  `MultipoleModel`, `MFASampler`, `MFASample`); the bridge copies the core's introspection
  arrays so a `MultipoleModel` never aliases the fitted model's internals.
- **File reorg**: `sampling/` → `mfa/` with the single-site engine promoted to a
  `module MeanFieldEngine` (`mfa/engine.jl`); the 475-line `exchange.jl` split into
  `types.jl` / `exchange.jl` / `selfconsistency.jl`; `viz/distributions.jl` split into
  `grid.jl` / `distributions.jl` / `serialize.jl`. Removed the empty `active_learning/`
  placeholder (it returns with its first file).

### Changed — follow the `SCEFitting` public-API rename

Track `SCEFitting`'s breaking public-API rename: the bridge and VASP adapter now use
`SCEPredictor` (was `SCEModel`), `n_atoms` (was `num_atoms`), `n_salcs` (was `nsalc`), and the
`SCEBasis.salc_basis` field (was `.salcs`). No change to `SCETools`' own exported names — a
caller passing a fitted model into `MFASampler` / `ExchangeModel` / `MultipoleField` is
unaffected; only the internal import names moved.

### Changed — fitting-core dependency renamed `MagestyRebuild` → `SCEFitting`

The fitting core this package builds on was renamed from `MagestyRebuild`
(`Magesty_rebuild.jl`) to **`SCEFitting`** (`SCEFitting.jl`), unifying the naming under a
shared `SCE*` family. The UUID is unchanged, so this is purely a name update: `using
MagestyRebuild` becomes `using SCEFitting`, the path-dev points at `../SCEFitting.jl`, and the
`SCEFitting.Harmonics` / `multipole_terms` / `bilinear_terms` introspection surface keeps the
same shape. The legacy `Magesty.jl` package used by the `test/oracle/` cross-check is
unaffected and keeps its name.

### Changed — VASP **reader** moved in from SCEFitting (all VASP I/O now here)

The concrete VASP reader (`read_poscar`, `write_poscar`, `Oszicar` → `SpinDatum` via the
`SCEFitting.read_configs` seam) moved out of the fitting core into `SCETools.VASP`, joining
the writer so all VASP I/O lives in one place. The fitting core now keeps only the abstract
DFT-data seam (`AbstractDFTSource` / `SpinDatum` / `SCEDataset`). Reading VASP training data is
now `using SCETools; SCETools.VASP.read_poscar` / `Oszicar`. The unit tests
(`test/unit/test_vaspio.jl`), the `examples/vasp_dft_source.jl` end-to-end example, and the
VASP-vs-Magesty oracle cross-check (`test/oracle/`) came with it. Adds the `StaticArrays`
dependency usage in the VASP module (already a dependency).

### Added — VASP input writing (`SCETools.VASP`)

Turn sampled spin configurations into constrained-noncollinear VASP inputs (the
active-learning "label" step). Part of the `SCETools.VASP` adapter (alongside the reader above).

- **`write_incar(path, directions; magmoms, base, constrain, saxis, …)`** — write one INCAR.
  The MAGMOM (and, under `constrain`, M_CONSTR) is `magnitude · direction` per atom, `%.9f`.
  A `base` template (path or raw text) is preserved verbatim except for MAGMOM / M_CONSTR;
  without one, a minimal noncollinear INCAR is written.
- **`write_inputs(dir, crystal, config; …)` / `write_inputs(rootdir, crystal, configs; …)`** —
  write a full input set (POSCAR via `SCEFitting.VASP.write_poscar` + a matching INCAR), or
  a sweep with one subdirectory per configuration. The INCAR's atom order is regrouped by
  species to match the POSCAR, so the two files are always consistent.
- **Moment magnitudes** (μ_B — the sampler only gives directions) come from a per-atom vector, a
  scalar, a per-species `label => magnitude` map, or the `base` template's MAGMOM norms.
- **SAXIS** — moments are written in the global Cartesian frame by default; a non-default axis
  (from the `saxis` kwarg or the template) writes them in the SAXIS frame, the inverse of the
  reader's `Rz(α)Ry(β)`, so a write → read round-trip is the identity.
- Guards: non-negative magnitudes, atom-count / direction-norm checks, and a typo'd template
  path errors instead of being embedded as a stray line. Adds the `Printf` stdlib dependency.

### Added — initial package: the mean-field spin-configuration sampler

Extracted from `SCEFitting.jl` (where it was developed as phases P0–P4) into this
auxiliary package, which depends on the core for the fitted model and its public
introspection surface (`multipole_terms`, `bilinear_terms`, `SCEFitting.Harmonics`).

- **P0 — single-site engine** (`sampling/site_engine.jl`): the single-site tesseral
  potential `H_a(e) = Σ h^{lm} Z_lm(e)`, the von Mises–Fisher draw (Ulrich/Wood inverse-CDF
  for `p = 3`), a Metropolis sampler for non-vMF (Bingham / higher-multipole) shapes, and a
  field-aware Gauss–Legendre × azimuth sphere quadrature for the multipole averages `⟨Z_lm⟩`.
- **P1 — single global isotropic sampler** (`MFASampler(reference)`): the Langevin
  self-consistency `m = L(3m/τ)` (`L(κ) = coth κ − 1/κ`), with `thermal_averaged_m` /
  `tau_from_magnetization` and a closed-form vMF draw.
- **P2 — multi-sublattice isotropic** (`ExchangeModel(Jiso; onsite)`): the molecular-field
  matrix `A[a,b] = −Jiso[a,b](ê_a·ê_b)`, its Perron scale `T_MF = ρ/3`, the coupled
  `m_a = L(3(Ā m)_a/τ)` solved by depth-1 Anderson acceleration (critical slowing as τ→1⁻),
  and per-atom vMF concentrations.
- **P3 — tensorial exchange + single-ion** (`ExchangeModel(bilinear; onsite)`): the full
  bilinear tensor `S_ab` (Heisenberg + DMI + anisotropic) and single-ion `A_a`, the
  single-site potential `V_a(e) = β(e·g_a + e' A_a e)` whose `l=2` Bingham factor the vMF
  cannot represent, solved as `m_a = ⟨e·ê_a⟩` by quadrature and drawn by Metropolis.
- **P4 — full multipole / many-body** (`MultipoleField` / `MFASampler(model::SCEPredictor)`):
  the mean field over **all** SCE clusters and harmonic orders, with the generalized
  molecular field `h_a^{lm} = Σ_φ jφ·(4π)^(N/2)·folded·∏_{b≠a} ⟨Z_b⟩` and per-atom multipole
  averages `⟨Z_lm⟩_a` iterated to self-consistency.
- **`sce_bridge.jl`** builds `ExchangeModel(model)` / `MultipoleField(model)` /
  `MFASampler(model)` from a fitted SCE **through the core's public introspection**
  (`multipole_terms` / `bilinear_terms`), not its SALC-basis internals.
- Validated by exact reduction to the single-global Langevin curve for a pure-bilinear
  model, coupling-scale invariance, easy-axis / easy-plane / DMI shapes, the
  Metropolis↔quadrature `⟨Z2m⟩` agreement, and the many-body factorization check
  `V_a/β = ⟨E | e_a⟩` to machine precision. Aqua + JET clean.
