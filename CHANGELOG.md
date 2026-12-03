# Changelog

## 0.2.0 (2026-12-03)

Version 0.2.0 changes several defaults, so its embeddings differ from those
of 0.1.0, the version behind the paper (arXiv:2610.01445v1). To rerun the
paper's experiments, use the `v0.1.0` tag. To get as close to 0.1.0 as this
version allows, see [Reproducing 0.1.0](#reproducing-010) below.

### Changed (results change)

- **Repulsion schedule.** The new `repulsion_schedule` parameter defaults to
  `"auto"`, which resolves to `"event"` for `ibumap` and `hybrid` on CPU and
  CUDA with `attraction_mode="sampling"` and `repulsion_mode="true_loss"`, and
  to `"constant"` otherwise (other algorithms, Metal, true-loss attraction,
  sampled repulsion). Under `"event"`, epoch 0 is a no-op, as in umap-learn,
  instead of a purely repulsive full-step update, and each point's repulsion is
  weighted by its attraction entries that are active in the same epoch.
  `get_time_costs()["repulsion_schedule"]` reports the resolved value. Direct
  calls of the optimizer without a schedule keep `"constant"`.
- **Spectral initialization scaling.** `spectral_scale_policy="auto"` now
  resolves to the new `"umap"` policy for every algorithm: umap-learn 0.5's
  post-processing (scale to `max|x| = 10`, add `N(0, 1e-4)` noise, min-max
  each axis to `[0, 10]`, no axis reflection). In 0.1.0 it resolved to
  `"fft_compact"` for `ibumap`/`hybrid` and to `"legacy_box10"` for
  `umap`/`tfdp`. The direct-call default of
  `initialize_embedding_cpu`/`initialize_embedding_gpu` changes from
  `"legacy_box10"` to `"umap"` as well.
- **CPU spectral Laplacian precision.** The CPU spectral layout no longer casts
  the graph to float64 before building the normalized Laplacian; as in
  umap-learn, degrees and `D^-1/2 G D^-1/2` are computed in the graph's dtype
  (float32 for UMAP graphs) and the solver runs in float64. The new
  `spectral_laplacian_precision` (`"auto"`, `"umap"`, `"float64"`) controls
  this; `"auto"` keeps float64 for the `v010_*` scale policies so that they
  still reproduce 0.1.0. With the defaults, CPU spectral initialization is
  bitwise identical to umap-learn for the same graph and `RandomState`. CUDA is
  unchanged (float32 throughout) and rejects `"float64"`.
- **CPU spectral initialization with several graph components** now matches
  `umap.UMAP.fit`. Three differences from umap-learn's multi-component layout
  are removed: (1) the component centroid distances used the metric name,
  whereas `UMAP.fit` passes its Numba distance function, which scikit-learn
  evaluates with different rounding; (2) components of `2 * dim` to `dim + 2`
  vertices (4 for 2-D) were placed at random, while umap-learn embeds them
  spectrally; (3) the Lanczos vector count was capped at `n - 1`, while SciPy's
  `eigsh` caps umap-learn's larger count at `n`, which changes the result for
  components of at most 7 vertices. Single-component graphs are unchanged.
  When the component-centroid affinity or a component Laplacian has repeated
  eigenvalues, ARPACK restarts from a process-global seed, so neither library
  repeats itself bitwise in that case. The CUDA spectral path is unchanged.
- **CPU graph: exact kNN below 4,096 samples, as in umap-learn.** With fewer
  than 4,096 samples (strict `<`), CPU graph construction (`fit`,
  `fit_transform`, `prepare_fixed_inputs` on CPU and Metal, for every
  algorithm) computes the full pairwise distance matrix with umap-learn's
  distance functions and builds the fuzzy graph from it, as `umap.UMAP.fit`
  does; from 4,096 samples on it runs NN-Descent as before. The exact branch
  reproduces `umap.UMAP(...).fit(X).graph_` bitwise (seeded and unseeded),
  applies umap-learn's default disconnection distance for bounded metrics and
  draws no random numbers. It is as slow as umap-learn's (several seconds near
  4,096 samples). The new `force_approximation_algorithm=True` restores
  NN-Descent for all sizes. `get_time_costs()["graph_knn_method"]` reports
  `"exact"` or `"nn_descent"`; `ibumap.graph.resolve_cpu_knn_method` exposes
  the rule. CUDA graph construction follows cuML's rule and is unchanged.
- With the automatic spectral defaults disabled (`spectral_auto_defaults=False`
  or any explicit solver parameter) and no `spectral_ncv`, the number of
  Lanczos vectors now follows umap-learn, `max(2k + 1, int(sqrt(n)))` per
  connected component, instead of being capped at 64 for components of at
  least 50,000 points. The automatic defaults are unchanged.

### Changed (results unchanged)

- **CPU optimizer threads.** `optimizer_threads` defaults to `"auto"` instead
  of `None`. On Linux with Numba's TBB layer and a pthreads FFTW, it caps the
  Numba thread mask during CPU ibUMAP optimization at 8 threads below 500,000
  points (and at the number of physical cores) and at 16 from 500,000 points,
  within the caller's mask and CPU budget, and restores the mask afterwards;
  elsewhere it inherits the caller's mask. Embeddings do not depend on the
  Numba thread count. `optimizer_threads=None` keeps the old behavior.
- **CPU FFTW threads.** When `FFTConfig.threads` is not set,
  `IBUMAP_FFT_THREADS` is read when the optimizer runs instead of at import,
  and the default is `min(8, available CPUs)` (affinity mask and cgroup quota)
  instead of `min(8, os.cpu_count())`. With an OpenMP pyFFTW wheel whose
  OpenMP runtime cannot wait passively (see Added), the default is 1 thread,
  with a one-time `RuntimeWarning`. The FFTW thread count changes results on
  large grids, so set `FFTConfig(threads=...)` for bitwise-reproducible runs.
- Renamed the 0.1.0 spectral scale policies: `"fft_compact"` →
  `"v010_compact"`, `"legacy_box10"` → `"v010_box10"`,
  `"legacy_box10_unoriented"` → `"v010_box10_unoriented"`. The old names remain
  accepted, keep their behavior bit for bit, and emit a `DeprecationWarning`.
  Diagnostics record the canonical name in `init_spectral_scale_policy` and an
  old name, when used, in `init_spectral_scale_policy_requested`.
- Dependencies: `joblib>=1.3` is now a direct dependency, and `umap-learn` is
  limited to `<0.6` (umap-learn 0.6 is not supported yet).

### Added

- `repulsion_schedule` values for `ibumap`/`hybrid`: `"constant"` (0.1.0
  behavior, bitwise unchanged), `"skip0"` (epoch 0 is a no-op, `"constant"`
  afterwards), `"event"` and `"ramp_global"` (the normalized degree weight
  scaled by the epoch's total active entries). Implemented on CPU (row scan,
  both calendar attraction modes, fused M2P) and CUDA; Metal accepts
  `"constant"` only. The counting schedules use `w / w_max`, so they do not
  depend on the overall scale of a custom graph's weights. The activation counts
  are written by the sampling attraction kernels in the same pass, so the
  counting schedules add no second scan over the edges.
- `spectral_scale_policy="umap"` (the new default, see above) and
  `"umap_centered"` (`"umap"` translated to `[-5, 5]`).
- **Passive OpenMP waiting for pyFFTW wheels.** `import ibumap` first checks,
  without importing pyFFTW, whether pyFFTW is a PyPI wheel that bundles an
  OpenMP FFTW and `libgomp`; if so and `OMP_WAIT_POLICY` is unset, it sets
  `OMP_WAIT_POLICY=PASSIVE`, so idle FFTW threads no longer spin between the
  Numba kernels of each epoch (pure pip install on a 16-thread machine: iris,
  200 epochs, from about 16 s to under 0.1 s). GNU libgomp reads the variable
  only when it is loaded; if pyFFTW, or a PyPI scikit-learn wheel that bundles
  the same `libgomp`, was imported first, CPU FFTW falls back to 1 thread
  unless set explicitly. A user's `OMP_WAIT_POLICY` is never changed.
  `ibumap.get_openmp_wait_status()` reports the decision; `get_time_costs()`
  adds `optimizer_fft_threads_source`, `fftw_threading_type`,
  `openmp_wait_action` and `omp_wait_policy`.
- **Optional oneTBB layout kernels for CPU ibUMAP** (off by default).
  `optimizer_kernels` (`"numba"` default, `"native"`, `"auto"`) runs the
  per-epoch sampled attraction, the range scan from 500,000 points, p=1 binning
  and the fused M2P update in C++ in a persistent oneTBB arena sized to the
  optimizer's Numba mask. The kernels reproduce the Numba kernels statement for
  statement, so embeddings are bitwise identical. `optimizer_tbb_leave_policy`
  (`"default"`, `"fast"`, `"auto"`) holds oneTBB's fast leave policy (2023.1
  preview API) for the duration of the layout, so idle Numba/TBB workers stop
  spinning while FFTW runs. Both need the optional extension
  `ibumap.kernels.cpu._tbb_layout`, built when oneTBB headers and `libtbb` are
  found at install time (`IBUMAP_TBB_ROOT`, `CONDA_PREFIX`, `sys.prefix`;
  `IBUMAP_REQUIRE_TBB_EXT=1` makes a failed build an error,
  `IBUMAP_DISABLE_TBB_EXT=1` skips it), Numba's TBB threading layer and a
  single oneTBB runtime in the process; explicit `"native"`/`"fast"` raise
  otherwise and `"auto"` falls back. Float64 layouts, soft constraints, p > 1,
  calendar attraction schedules, CUDA and Metal keep their kernels.

### Notes

- The four safeguard defaults (`FFTConfig.kernel_clip=4`,
  `repulsion_clip_norm=4`, degree-damping reference `p99`, power `0.5`) were
  re-validated under the `"event"` schedule and stay as in 0.1.0. A larger
  kernel cap improved local metrics on small datasets but lowered the global
  metrics on datasets of 100,000 points and more.
- The oneTBB layout options stay off by default. On an 8-core benchmark host,
  `optimizer_kernels="native"` was only about 4% faster overall. The fast
  leave policy helps only when the Numba and FFTW threads together exceed the
  available CPUs; with spare CPUs it slowed layouts of 2,000-130,000 points by
  4-16%. `optimizer_tbb_leave_policy="auto"` currently resolves to `"fast"`
  whenever the extension is available, so use it only when CPUs are scarce.

### Reproducing 0.1.0

Set `repulsion_schedule="constant"` and the 0.1.0 spectral scale policy
(`spectral_scale_policy="v010_compact"` for `ibumap`/`hybrid`, `"v010_box10"`
for `umap`/`tfdp`; both keep the float64 Laplacian), and on CPU add
`force_approximation_algorithm=True` for inputs with fewer than 4,096 samples.
With the same FFTW thread count (`FFTConfig(threads=...)` here,
`IBUMAP_FFT_THREADS` in 0.1.0), seeded deterministic CPU runs then reproduce
0.1.0 bit for bit; we checked this end to end on seven small datasets under
Numba's TBB threading layer, which the paper environment uses. Under the
OpenMP layer, 0.1.0 itself gave a different embedding on one of them
(`digits`), while 0.2.0 gives the same embedding under both layers. Graphs
with small connected components can still differ, because the
multi-component spectral fix above has no switch; use `v0.1.0` for those.

## 0.1.0 (2026-09-29)

Initial release: the code of arXiv:2610.01445v1.
