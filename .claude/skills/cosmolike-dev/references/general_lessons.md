RULE — read before comparing CosmoLike with another code, adding a
numerical knob, a table grid or an allocation, timing cache-keyed code,
fixing a core bug, and reviewing C code.

# Lessons that generalize

Lessons from Cocoa maintenance that hold for any CosmoLike change. Rules
already in SKILL.md or another reference are named by pointer.

## 1. Cross-code comparisons decompose into layers; test conventions first

- When two codes disagree by FLAT per-bin offsets, suspect input
  INTERPRETATION before numerics: what a table's z column means (bin
  left edge vs sample point), normalization windows, bin conventions.
  A half-cell z-assignment moved cosmic shear by percent; the spline
  choice moved it by 1e-5.
- A rigid shift common to lens and source samples has a cross-probe
  fingerprint: shear moves UP, clustering moves DOWN, gamma_t nearly
  cancels. Opposite signs from one toggle discriminate a rigid shift
  from width or shape errors.
- Per-bin multiplicative layers reveal themselves as
  residual(i,j) = f_i + f_j across pairs. Fit that structure before
  interpreting residuals as physics: fiducial shear m-biases
  (nonzero even at zero sampled nuisances) masqueraded as an n(z)
  effect until factored out.
- Mutual-agreement tests (C vs python, code A vs code B) are blind to
  SHARED conventions and shared upstream typos. Correctness needs an
  independent derivation: re-deriving Legendre coefficients by hand
  settled a FAST-PT table typo that both implementations would have
  agreed on.

## 2. Runtime knobs, not compile flags

- A new numerical choice ships as a runtime field (Ntable/struct),
  set through one init function, declared in every likelihood yaml,
  and mirrored in the notebook wrappers. Unit tests then flip it in
  ONE process - no rebuilds - and a compile-time #ifdef would have
  required two.
- The knob value must enter the cache-invalidation condition of every
  table it influences (a packed integer slot compared alongside the
  existing random works well). The unit test proves it two ways: a
  dead-flag floor (delta^T C^-1 delta > tiny; a stale cache gives
  exactly zero) and a bit-identical round trip back to the default
  (over- and under-invalidation both fail loudly). The full keying
  rule of both cache tiers is in `state_invalidation.md`.
- Defaults are conservative at merge; flipping a default is a
  separate, measured, documented decision. Never ship an unmeasured
  default: run the convergence scan first, then bake the number.

## 3. The two-grid principle

- Accuracy lives in the OUTPUT table density (what the likelihood
  interpolates), not in the smooth internal computation. FAST-PT
  (python), bfmt, and now cfastpt all converged at internal grids far
  coarser than their outputs (cfastpt: <= 1e-9 in delta chi2 at 298
  vs 1100 points). When a table build is slow, split compute grid
  from output grid before buying a faster machine.
- FFTLog engine facts: the point count must be EVEN, and
  N_pad/N_extrap are ln-k SPANS in disguise (span = count * dlnk) -
  scale the counts with the grid so the spans stay fixed, or the
  circular convolution wraps and the truncation edge rings.

## 4. Ntable-keyed persistence (allocation discipline)

- Anything whose SIZE depends only on Ntable (work arrays, spline
  scratch, FFT configs) is allocated once inside the
  fdiff2(cache[1], Ntable.random) block and reused across
  cosmologies - never re-malloc'd per evaluation, and NEVER malloc'd
  inside an OpenMP region.
- A shared helper takes caller-owned scratch as an argument: a
  static inside the helper would be sized by whichever caller ran
  first and overflow for the other.
- Watch alias transitions: when a work pointer may alias the output
  pointer (bypass paths), free the non-aliased one first and guard
  every free against the aliased case.

## 5. Timing cache-keyed code honestly

- To time a cache-keyed rebuild, FORCE it (bump the random the cache
  watches) every repetition. A timing that shows no dependence on
  the knob usually means the code path never ran - a null result is
  a probe bug until proven otherwise.
- Fit cost against the scaling law (N ln N for FFTLog) across
  several settings instead of differencing two noisy medians.
  Laptop numbers are proxies; `perf stat -r 3` on the Linux benchmark
  is what a PR may cite. Quote cosmolike speedups excluding CAMB (on the
  exact-CAMB path everything drowns in the Boltzmann call); SKILL.md
  "Benchmarking standard" holds the full procedure.

## 6. C review rules the maintainer enforces (in addition to the code style sections of SKILL.md)

- Function signatures: one argument per line, a short comment per
  argument.
- Fenced headers carry a "Cache invalidation:" section; the label sits
  on its own line and the explanation starts on the next line:

      // Cache invalidation:
      // recomputes when any of these change:
      //   cosmology.random, nuisance.random_photoz_shear, ...
- No single-letter variable names (they defeat grep); name any magic
  number that appears twice.
- All statics declared at the top of the function.
- Every omp for carries schedule(static); use collapse(2) where the
  loop nest allows - and restructure to allow it (e.g. split a
  per-row setup into its own serial phase) when the outer loop alone
  underfills the thread team (5-10 iterations).
- Local restrict pointers inside collapse(2) bodies, with a comment
  explaining the aliasing consequence in plain words - didactic
  comments must avoid jargon ("injective", "FMA-chain body") in
  favor of what actually happens.

## 7. Fixing the C core

- **Never propose cubic interpolation for the z axis of the
  cosmolike hot-path tables** (p_lin, p_nonlin, growth): it is too
  expensive at run time. Interpolation-grid problems are fixed
  through the node count and node placement handed in by the
  likelihood prototypes, not by raising the interpolation order.
- **Smallest possible diff.** Change only the lines the demonstrated
  failure requires; never restructure around the fix. The FFTLog
  padding repair is the model: three constants became three scaled
  expressions, nothing else moved.
- Verify that results at the unboosted defaults are unchanged (the
  frozen project references must not move) before claiming the fix.

- **Didactic to a physics student.** The comment above the changed
  lines lets a student who has never seen the file understand the
  numerical mechanism: what the quantity is, why the simpler form fails
  (with its measured number, undated), and why the chosen form is right.
  A fix a student cannot learn from is not finished.
- Work on a `bugfix` branch of the core repository. Check
  `git rev-parse --show-toplevel` and the remote first: the core is a
  separate repository pinned by the COSMOLIKE keys. Commit, never push.
