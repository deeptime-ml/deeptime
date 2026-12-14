# Changelog

What changes for users of deeptime from one release to the next, newest first.

## Unreleased

### Changed

- **Confidence intervals of `BayesianMSM` are wider.** The effective counts (`count_mode='effective'`, the default of `BayesianMSM`) normalized the autocorrelation by the second moment instead of the variance and came out too large. Error bars were too narrow by a factor of about 1.5 to 2 and are now close to calibrated for timescales and transition probabilities. Results of `MaximumLikelihoodMSM` are not affected. ([#379](https://github.com/deeptime-ml/deeptime/pull/379))
- **Scores and diagnostics of scaled `TICA` and `VAMP` models are corrected.** With `scaling='kinetic_map'` (the default of `TICA`) or `'commute_map'`, the VAMP-E score, `expectation`, and `feature_component_correlation` no longer depend on the scaling: VAMP-E was too low and `feature_component_correlation` was multiplied by the eigenvalue of each component. CK test values of such models were off by the square of each scaling factor. `transform`, the singular vectors, eigenvalues, timescales, and the VAMP-1 and VAMP-2 scores are unchanged, as are models with `scaling=None`. ([#373](https://github.com/deeptime-ml/deeptime/pull/373))
- **The VAMP-E score of Markov state models no longer depends on the amount of test data.** `MarkovStateModel.score(dtrajs, r='E')`, and with it `vamp_score_cv(..., r='E')` of MSM estimators, scaled with the number of test transitions and was only right when there were as many as in the training data. VAMP-1 and VAMP-2 are not affected. ([#372](https://github.com/deeptime-ml/deeptime/pull/372))
- **The VAMP-E score of VAMPNets is corrected.** `vamp_score(..., method='VAMPE')` in `deeptime.decomposition.deep`, and with it `VAMPNet(score_method='VAMPE')`, was only right when the whitened Koopman matrix is symmetric, which needs reversible dynamics and no sampling noise. Value and gradient change most for non-reversible dynamics. VAMP-1 and VAMP-2 are not affected. ([#371](https://github.com/deeptime-ml/deeptime/pull/371))
- The VAMP-E score of `VAMP` and `TICA` models on test data, `score(r='E', test_model=...)` and `vamp_score_cv(..., r='E')`, accounts for the means of the test data differing from those of the training data. It was too high, by an amount that shrinks with the size of the test data. VAMP-1 and VAMP-2 are not affected. ([#373](https://github.com/deeptime-ml/deeptime/pull/373))
- **`vamp_score_cv` with `n_jobs > 1` scores different splits.** Every fold used the same split, so the result was `n` copies of one score. It now gives the same scores as `n_jobs=1` for the same `random_state`. ([#374](https://github.com/deeptime-ml/deeptime/pull/374))
- **The `TVAE` loss sums the KL term over the batch**, like the reconstruction term. It was averaged, so its weight shrank with the batch size. With the same `beta` the latent space is now regularized more strongly and training no longer depends on the batch size. `beta / batch_size` gives the previous loss. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))
- `transform` of `TAE` and `TVAE` models runs the encoder in evaluation mode. `Dropout` and `BatchNorm` layers of a model fetched after training behaved as in training, so the same frames could give different outputs. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))
- `propagate` of `VAMP` models maps back to feature space with the whitening and the mean of the time-lagged data instead of the instantaneous data, which makes a difference for non-reversible or non-stationary data. `TICA` models are unchanged. ([#377](https://github.com/deeptime-ml/deeptime/pull/377))
- `Covariance.fit` with time-lagged covariances uses weights given as a flat list, which it ignored, and applies a single weight array to each trajectory, where it left out all trajectories after the first. Trajectories whose length differs from that of the array raise a `ValueError`. ([#378](https://github.com/deeptime-ml/deeptime/pull/378))
- The CK test of Bayesian models with `err_est=True` no longer adds the identity matrix as an extra sample of every estimate. It widened the confidence intervals of the estimates, by a factor of ten or more for 50 posterior samples and hardly at all for 500. ([#364](https://github.com/deeptime-ml/deeptime/pull/364))
- `ck_test` of a `TICA` model fitted with `var_cutoff` uses as many observables as the model's output dimension when `n_observables` is not given. It used all singular functions. `VAMP` models are not affected. ([#364](https://github.com/deeptime-ml/deeptime/pull/364))
- `HiddenMarkovModel.propagate`, `relaxation_obs`, and `fingerprint_relaxation_obs` map the initial distribution over observable states to the hidden states with the membership probabilities (`metastable_memberships`) instead of the output probabilities, which do not give a distribution. `propagate(p0, k)` now equals `p0 @ transition_matrix_obs(k)`. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))
- `HiddenMarkovModel.submodel` with a subset of the hidden states restricts `state_probabilities` to these states and renormalizes them, and relabels `hidden_state_trajectories` to the new indices, with -1 for frames in removed states. Both kept the numbering of the full model. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))
- `MarkovStateModel.simulate(..., seed=...)` without `start` draws the start state from the seed as well, so the trajectory is reproducible. The start state came from NumPy's global random state. ([#374](https://github.com/deeptime-ml/deeptime/pull/374))
- Indexing `TrajectoriesDataset` and `TimeLaggedConcatDataset` returns the same frames as NumPy indexing of the concatenated data. Strided slices that skip a trajectory and negative indices returned wrong frames, and empty slices raised an error. ([#364](https://github.com/deeptime-ml/deeptime/pull/364))
- `GaussianOutputModel.sample` keeps the drawn means and standard deviations of a model created from integer arrays. They were truncated to integers, so standard deviations below 1 became 0. ([#375](https://github.com/deeptime-ml/deeptime/pull/375))
- Products of kernels (`kernel_1 * kernel_2`) and custom kernels without their own `apply` no longer truncate the kernel matrix of integer data to integers. ([#368](https://github.com/deeptime-ml/deeptime/pull/368))
- A model fetched from a `SINDy` estimator is no longer affected by fitting the estimator again. It shared the feature library and the coefficient array with the estimator, so a later `fit` could change its predictions and equations. ([#381](https://github.com/deeptime-ml/deeptime/pull/381))
- Corrections in kernel methods and sensitivities: `transform` of `KernelCCA` models evaluates the canonical functions, where it used the eigenvectors as expansion coefficients; `KVAD` no longer depends on the mean of the transformed data; and `deeptime.markov.tools.analysis.committor_sensitivity` with `forward=False` had the wrong sign. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))
- Corrections for unusual inputs: `MarkovStateModel.score`, `compute_state_indices`, and `TransitionCountModel.transform_discrete_trajectories_to_submodel` for a submodel whose states are not in ascending order, such as `submodel([2, 0, 1])`; the CK test of Markov state models with different active sets; the state symbols in the count model of an `OOMReweightedMSM` result when the active set shrinks during the estimation; `gather_stats` of Bayesian models for complex quantities, whose imaginary parts were dropped; `pcca` on disconnected transition matrices, such as models estimated with `allow_disconnected=True`; `deeptime.markov.tools.analysis.hitting_probability` on absorbing target states, where it is now 1; and `deeptime.markov.tools.estimation.log_likelihood` of dense matrices with counts on transitions of probability zero, where it is now `-inf`. ([#380](https://github.com/deeptime-ml/deeptime/pull/380))
- Corrections for unusual inputs: `deeptime.util.confidence_interval` and `deeptime.util.diff.finite_difference_operator_midpoints` on integer input, whose results were truncated to integers; in `deeptime.markov.tools`, `bootstrap_counts` (the last transition of a trajectory was never drawn), the non-reversible `tmatrix_sampler` (every `sample()` returned the same array), `eigenvectors(right=False)` and `expected_counts` for complex eigenvalues, and `correlation` and `relaxation` for unsorted `times`; `MarkovStateModel.submodel` of a model without a count model, which lost the lag time; and `blocksplit_trajs` with `sliding=False` for multi-dimensional trajectories shorter than two blocks. ([#374](https://github.com/deeptime-ml/deeptime/pull/374))
- `deeptime.markov.tools.analysis.rdl_decomposition` of sparse non-reversible matrices pairs each left eigenvector with the right eigenvector of the same eigenvalue. For complex eigenvalues it could pair one with the conjugate, and the normalized right eigenvectors became huge, which broke `correlation`, `relaxation`, and the `fingerprint_*` functions with sparse matrices and `k` given. ([#384](https://github.com/deeptime-ml/deeptime/pull/384))

### Added

- **k-means with a Zig backend.** `KMeans`, `MiniBatchKMeans`, `kmeans_plusplus`, and the cluster models take `backend='zig'`, which runs k-means++, the iterations, and the assignment of the Euclidean metric in a library written in Zig. `'c++'` stays the default. Both backends move the centers the same way up to rounding, but k-means++ draws other random numbers, so the same seed gives other initial centers. Building from source now requires the `ziglang` package, which pip installs as a build requirement. ([#363](https://github.com/deeptime-ml/deeptime/pull/363))
- `CovarianceKoopmanModel` has the properties `unscaled_singular_vectors_left` and `unscaled_singular_vectors_right`, the singular vectors without the `scaling`, and takes the scaling as the argument `scaling_factors`. ([#373](https://github.com/deeptime-ml/deeptime/pull/373))
- `KernelCCAModel` has the properties `coefficients` and `offset`: `transform(x)` is `kernel.apply(x, data) @ coefficients + offset`. ([#382](https://github.com/deeptime-ml/deeptime/pull/382))

### Fixed

- **`plot_ck_test` labels its lines correctly.** The legend labels were swapped: the solid line is the estimate, the dashed line the prediction. ([#374](https://github.com/deeptime-ml/deeptime/pull/374))
- `ck_test` works for sparse Markov state models and, with `n_observables`, for `VAMP` and `TICA` models fitted without `dim`. Its predictions for Markov state models are real instead of `complex128` when the lag times are integer multiples of the test model's lag time. ([#364](https://github.com/deeptime-ml/deeptime/pull/364))
- `Covariance.fit` accepts a list with one weight array per trajectory, as documented. It raised a `ValueError`. ([#378](https://github.com/deeptime-ml/deeptime/pull/378))
- Weights given as an object with a `weights(X)` method, as documented, work in `Covariance.partial_fit` and with it in `VAMP.partial_fit`, `TICA.partial_fit`, `VAMP.fit_from_timeseries`, and `Covariance.fit` without time-lagged covariances. They raised a `TypeError`. ([#367](https://github.com/deeptime-ml/deeptime/pull/367))
- `MiniBatchKMeans.partial_fit` without `initial_centers` accepts 1-D data and lists of trajectories on its first call. It raised an error. ([#365](https://github.com/deeptime-ml/deeptime/pull/365))
- `MarkovStateModel.submodel` works for a model created with a `scipy.sparse` matrix such as `csr_matrix` and a subset of states with transitions out of it. It raised a `ValueError`. ([#380](https://github.com/deeptime-ml/deeptime/pull/380))
- `STLSQ.fit` accepts a 1-D target, as documented, and returns 1-D coefficients like `LinearRegression`. `SINDy.fit` accepts a 1-D derivative. Both raised an `IndexError`. ([#376](https://github.com/deeptime-ml/deeptime/pull/376))
- `SINDy.fit` leaves `input_features` as it was given. Without it, the default names `x0`, `x1`, ... of the first fit were stored on the estimator and reused when it was fitted again on data with another number of features. ([#381](https://github.com/deeptime-ml/deeptime/pull/381))
- `plot_markov_model` and `plot_flux` accept a list of colors, one per state, as `state_colors`, as documented. Such a list raised an error. ([#370](https://github.com/deeptime-ml/deeptime/pull/370))
- `plot_markov_model` applies `minflux` to the fluxes of sparse models, as it does for dense ones, and `BayesianMSM.fit` with counts forwards `ignore_counting_mode` and `callback`. ([#374](https://github.com/deeptime-ml/deeptime/pull/374))
- `deeptime.markov.tools.estimation.log_likelihood` accepts sparse arrays, also together with dense ones. It raised an error. ([#359](https://github.com/deeptime-ml/deeptime/pull/359), [#360](https://github.com/deeptime-ml/deeptime/pull/360))

### Performance

- `Covariance.fit` and `Covariance.partial_fit` with `weights` no longer make weighted copies of the data. Peak memory is 25 to 60% lower and the time 20 to 30%, depending on the lag time and the mean removal. ([#333](https://github.com/deeptime-ml/deeptime/pull/333), [#346](https://github.com/deeptime-ml/deeptime/pull/346))
- `TransitionCountEstimator` with `count_mode='effective'`, as used for `BayesianMSM`, is about twice as fast for long trajectories. ([#336](https://github.com/deeptime-ml/deeptime/pull/336), [#338](https://github.com/deeptime-ml/deeptime/pull/338))
- Much faster for larger inputs: `deeptime.markov.tools.estimation.error_perturbation` (more than 100 times for 100 states, and its memory grows with the square instead of the cube of the number of states), `deeptime.markov.tools.analysis.expectation_sensitivity` (about 300 times for 100 states), and `apply` and `gram` of products of kernels (about 100 times). ([#337](https://github.com/deeptime-ml/deeptime/pull/337), [#340](https://github.com/deeptime-ml/deeptime/pull/340), [#343](https://github.com/deeptime-ml/deeptime/pull/343), [#344](https://github.com/deeptime-ml/deeptime/pull/344))
- `deeptime.util.confidence_interval`, and with it `gather_stats` of Bayesian models, is about 3 times faster for array-valued quantities. ([#352](https://github.com/deeptime-ml/deeptime/pull/352))

## 0.5.0 (2026-11-07)

This release modernizes how deeptime is built and tested, raises the minimum Python version, and collects a few bug fixes. Existing code should keep working unchanged apart from the two breaking changes below.

### Breaking changes

- **Python 3.8 and 3.9 are no longer supported.** The minimum is now Python 3.10. Wheels are provided for Python 3.10 through 3.15 on Linux, macOS (x86_64 and arm64), and Windows. ([1f1b5fd](https://github.com/deeptime-ml/deeptime/commit/1f1b5fd2d3acb9d67d2d66e413e322a0f9c393b1), [#329](https://github.com/deeptime-ml/deeptime/pull/329))
- **Sparse matrices are now `scipy.sparse` arrays.** Sparse count matrices and transition matrices, from `TransitionCountModel`, `MarkovStateModel`, and the `deeptime.markov.tools.estimation` functions, are returned as `csr_array` instead of `csr_matrix`. For these objects `*` is elementwise multiplication (use `@` for matrix products) and the `.A` / `.A1` shortcuts are gone (use `.toarray()`). ([#319](https://github.com/deeptime-ml/deeptime/pull/319))

### Added

- **Weighted VAMP.** `VAMP` accepts observation weights on the `compute_ctt=True` code path, and `VAMP.partial_fit()` gained a `weights` argument for incremental weighted fitting. ([#322](https://github.com/deeptime-ml/deeptime/pull/322), [#259](https://github.com/deeptime-ml/deeptime/issues/259))

### Fixed

- `plot_density` no longer swaps the x and y axes. ([#320](https://github.com/deeptime-ml/deeptime/pull/320), [#302](https://github.com/deeptime-ml/deeptime/issues/302))
- `SamplerRev` accepts sparse count matrices and initial distributions. ([#321](https://github.com/deeptime-ml/deeptime/pull/321), [#310](https://github.com/deeptime-ml/deeptime/issues/310))
- TRAM: `restrict_to_submodel` iterated over thermodynamic states instead of trajectories, which skipped trajectories or raised an `IndexError` with replica-exchange input. ([#323](https://github.com/deeptime-ml/deeptime/pull/323), [#299](https://github.com/deeptime-ml/deeptime/issues/299))
- `reactive_flux`: the `transition_matrix_tolerance` check was inverted and rejected valid transition matrices. ([f19b867](https://github.com/deeptime-ml/deeptime/commit/f19b8673dffba67d2e04a6e41931cd59e4e3a431))
- `AugmentedMSMEstimator.uncertainties` raised an `AttributeError`. ([f19b867](https://github.com/deeptime-ml/deeptime/commit/f19b8673dffba67d2e04a6e41931cd59e4e3a431))
- The non-reversible transition-matrix sampler ignored its seed. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- The parallel (`n_jobs > 1`) effective count matrix used the wrong `mact` value, giving results that differed from the serial path. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- The `*_sensitivity` functions returned `None` for sparse transition matrices, and `forward_committor_sensitivity` now sums over the whole target set instead of pairing states elementwise. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- `expectation()` raised when a stationary distribution was passed explicitly. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- Flux: the bottleneck decomposition crashed when the strongest edge directly connects A and B, and producer/consumer detection no longer divides by zero for states without flux. ([#325](https://github.com/deeptime-ml/deeptime/pull/325), [f19b867](https://github.com/deeptime-ml/deeptime/commit/f19b8673dffba67d2e04a6e41931cd59e4e3a431))
- `time_relaxations_direct` raised a `NameError` when the largest requested time did not exceed the number of states. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- `is_rate_matrix` zeroes the diagonal before the non-negativity check instead of broadcasting it across rows, and works for sparse input. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- `MaximumLikelihoodMSM` now raises a clear `ValueError` when the stationary-distribution constraint is zero on some but not all visited states. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- Arguments renamed through `deprecated_argument` were not actually forwarded under the new name. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- The total-variation derivative stopped early because its convergence check only looked at the first component of the update. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- `atleast_nd` works with numpy >= 2. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- `VAMPNet` ignored the requested device and dtype at construction time. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- SINDy stored a feature row in `n_output_features_` instead of the column count. ([#325](https://github.com/deeptime-ml/deeptime/pull/325))
- Multiprocessing uses a fork-safe context, which avoids the `fork()` `DeprecationWarning` on Python 3.13+. ([#319](https://github.com/deeptime-ml/deeptime/pull/319))
- `PBFSimulator.make_animation(..., mode='contourf')` works with matplotlib >= 3.10. Drawing a frame failed because it used the removed `ContourSet.collections`. ([7393d51](https://github.com/deeptime-ml/deeptime/commit/7393d514be297bf66a97cc807b904c494ad3d038))
- `plot_implied_timescales` with `show_sample_mean=True` no longer warns "Mean of empty slice" for lag times whose sampled timescales are all NaN. ([#316](https://github.com/deeptime-ml/deeptime/pull/316))
- `AugmentedMSMEstimator.fit` no longer raises an `AttributeError` when the estimation does not converge within `maxiter` iterations. ([f19b867](https://github.com/deeptime-ml/deeptime/commit/f19b8673dffba67d2e04a6e41931cd59e4e3a431))
- `STLSQ`, the default optimizer of `SINDy`, works with recent scikit-learn releases. Fitting raised an error with them. ([f19b867](https://github.com/deeptime-ml/deeptime/commit/f19b8673dffba67d2e04a6e41931cd59e4e3a431))
- `deeptime.markov.tools.estimation.rate_matrix` with the methods `'KL'` and `'CVE'` works with recent SciPy releases. It raised an error with them. ([#316](https://github.com/deeptime-ml/deeptime/pull/316))
- `vamp_score` could return scores orders of magnitude above the theoretical bound for float32 features with a rank-deficient covariance, such as softmax lobe outputs, because floating-point round-off canceled the eigenvalue regularization. The regularized eigenvalues are now bounded below by `epsilon`, and for float32 input the covariances are accumulated in float64 (except on MPS, which has no float64). ([#331](https://github.com/deeptime-ml/deeptime/pull/331))

### Build and packaging

- Migrated from scikit-build and versioneer to scikit-build-core and setuptools-scm, with a `src/` layout. Building from source requires pybind11 >= 3.1. SciPy is no longer a build-time dependency. ([#316](https://github.com/deeptime-ml/deeptime/pull/316), [#329](https://github.com/deeptime-ml/deeptime/pull/329))
- CI moved from Azure Pipelines to GitHub Actions. The C++ test suite runs again (Catch2 3.7.1) and wheels are published through PyPI trusted publishing. ([#316](https://github.com/deeptime-ml/deeptime/pull/316), [#317](https://github.com/deeptime-ml/deeptime/pull/317), [#318](https://github.com/deeptime-ml/deeptime/pull/318))
- Tests that compared numerical noise, in the Kahan dot product and in the OOM fingerprint timescales, were made robust to compiler and platform differences. ([#330](https://github.com/deeptime-ml/deeptime/pull/330))
- Several tests that did not exercise what they described now do. ([#327](https://github.com/deeptime-ml/deeptime/pull/327), [#328](https://github.com/deeptime-ml/deeptime/pull/328), thanks @dylanpulver)

### Documentation

- The custom estimator examples in the developer guide follow the actual `fetch_model()` interface, and the transition matrix prose correctly describes `P_ij` as the probability of moving from state i to state j. ([#326](https://github.com/deeptime-ml/deeptime/pull/326), thanks @dajiaohuang)
- PCCA+ metastable distributions and `indices_by_distribution` now document how to sample structures when the active set is a strict subset of the full state space. ([#324](https://github.com/deeptime-ml/deeptime/pull/324))
- The example gallery builds again with matplotlib >= 3.9 (`matplotlib.cm.get_cmap` was removed), the API reference links into the numpy, scipy, scikit-learn, PyTorch, and matplotlib documentation through intersphinx, and a few broken cross-references and docstring formatting errors were fixed. ([#332](https://github.com/deeptime-ml/deeptime/pull/332))

## 0.4.5 (2025-04-09)

This release, more than two years after 0.4.4, makes deeptime work with NumPy 2 and Python 3.12 and 3.13, requires scikit-learn 1.5 or newer, and adds Girsanov path reweighting of transition counts.

### Breaking changes

- **deeptime requires scikit-learn 1.5 or newer**, and no wheels are published for Python 3.8 any more. ([#291](https://github.com/deeptime-ml/deeptime/pull/291), [#292](https://github.com/deeptime-ml/deeptime/pull/292), [#295](https://github.com/deeptime-ml/deeptime/pull/295))
- The `normalize` argument of `STLSQ` is removed, following its removal from scikit-learn. Passing it raises a `RuntimeError`. Normalize the data before fitting instead. ([#292](https://github.com/deeptime-ml/deeptime/pull/292))
- `n_jobs=None` runs one job, as documented, instead of one per available core. `n_jobs=-1` now uses all available cores instead of raising a `ValueError`. This affects every function and estimator whose `n_jobs` defaults to `None`, among them `KMeans`, `RegularSpace`, cluster models' `transform`, and the trajectory simulation of the systems in `deeptime.data`. Pass `n_jobs=-1` to keep the previous parallelism. ([#272](https://github.com/deeptime-ml/deeptime/pull/272))
- `ProgressCallback` and `IterationErrorProgressCallback` in `deeptime.util.callbacks` take the text to display as `desc` instead of `description`, as tqdm does. ([#280](https://github.com/deeptime-ml/deeptime/pull/280))

### Added

- **Support for NumPy 2.** ([#295](https://github.com/deeptime-ml/deeptime/pull/295))
- **Girsanov path reweighting of transition counts.** `deeptime.markov.GirsanovReweightingEstimator` estimates a `TransitionCountModel` whose counts are weighted with precomputed per-frame reweighting factors `(g, M)`, passed to `fit` as `reweighting_factors`. `deeptime.markov.tools.estimation.girsanov_reweighted_count_matrix` computes the count matrix directly. Only the `'sliding'` count mode is supported. ([#290](https://github.com/deeptime-ml/deeptime/pull/290))
- Python 3.12 and 3.13 are supported, with wheels for Linux, macOS, and Windows. ([79837fd](https://github.com/deeptime-ml/deeptime/commit/79837fdc7f91c021d0bf95d2d84e5e17724412bf))

### Fixed

- `TransitionCountEstimator` with `sparse=True` and an `n_states` larger than the number of states in the data no longer fails to build the padded sparse count matrix. ([#290](https://github.com/deeptime-ml/deeptime/pull/290))

### Build and packaging

- The build requirements no longer pin NumPy and SciPy (`numpy` without a lower bound, `scipy>=1.9.3` instead of `==1.9.3`), and versioneer 0.29 replaces 0.28. ([#295](https://github.com/deeptime-ml/deeptime/pull/295), [#312](https://github.com/deeptime-ml/deeptime/pull/312))

## 0.4.4 (2022-12-20)

This release drops Python 3.7, adds Python 3.11 with wheels for Linux, macOS, and Windows, raises the minimum versions of the dependencies, and removes the deprecated `chapman_kolmogorov_validator` methods. It adds a total-variation regularized derivative and two new datasets.

### Breaking changes

- **Python 3.7 is no longer supported**, and the minimum versions of the dependencies are raised to numpy 1.20, scipy 1.9.0, scikit-learn 1.1 and threadpoolctl 3.1.0. ([#263](https://github.com/deeptime-ml/deeptime/pull/263))
- The `chapman_kolmogorov_validator` methods of `VAMP`, `TICA`, `MaximumLikelihoodMSM`, `BayesianMSM`, `MaximumLikelihoodHMM`, and `BayesianHMM`, deprecated since 0.4.1, are removed. Use the `ck_test` method of the estimated models instead. ([#258](https://github.com/deeptime-ml/deeptime/pull/258))

### Added

- Python 3.11 is supported. ([#263](https://github.com/deeptime-ml/deeptime/pull/263))
- `deeptime.util.diff.tv_derivative` computes the total-variation regularized derivative of a noisy one-dimensional function sampled on a grid, with optional progress bar. The module also provides `finite_difference_coefficients` and `finite_difference_operator_midpoints`, and `deeptime.util.data.sliding_window` yields sliding windows along a sequence. ([#260](https://github.com/deeptime-ml/deeptime/pull/260), [#261](https://github.com/deeptime-ml/deeptime/pull/261))
- New datasets `deeptime.data.lorenz_system` and `deeptime.data.thomas_attractor`, two chaotic three-dimensional ODE systems. ([#261](https://github.com/deeptime-ml/deeptime/pull/261))
- `stationary_distribution` in `deeptime.markov.tools.analysis` takes a `tol` argument for the check that the input is a transition matrix, and `is_reversible` passes its `tol` on when it computes the stationary distribution itself. ([#262](https://github.com/deeptime-ml/deeptime/pull/262))

### Fixed

- `TRAM` no longer prints the free-energy increment of every iteration, which 0.4.3 did. ([#257](https://github.com/deeptime-ml/deeptime/pull/257))
- Compatibility with scikit-learn 1.2: `STLSQ`, the default optimizer of `SINDy`, no longer passes `normalize` to scikit-learn's `LinearRegression`, which no longer accepts it, and the `repr` of estimators and models no longer relies on a private scikit-learn function. ([#267](https://github.com/deeptime-ml/deeptime/pull/267))
- `Network`, and with it `plot_markov_model`, no longer divides by zero when the adjacency matrix has no off-diagonal entries. `plot_markov_model` and `plot_ck_test` no longer use calls that networkx and matplotlib deprecated. ([#268](https://github.com/deeptime-ml/deeptime/pull/268))
- The `deep-learning` extra installs `torch`. It asked for a package named `pytorch`. ([#264](https://github.com/deeptime-ml/deeptime/pull/264))

### Build and packaging

- Wheels are built with cibuildwheel for CPython 3.8 to 3.11 on Linux (x86_64), macOS (x86_64 and arm64), and Windows (x86_64). ([926751d](https://github.com/deeptime-ml/deeptime/commit/926751d0709cde7a5fbfa808e93068c462da09dc), [3ef679e](https://github.com/deeptime-ml/deeptime/commit/3ef679e55dae67a95195c81a3d5b5a1716556f7d), [2e6ae2d](https://github.com/deeptime-ml/deeptime/commit/2e6ae2d872f1bf5e00ee5da7999611ac038da412), [8ca556a](https://github.com/deeptime-ml/deeptime/commit/8ca556a8dedb391013688ec505558b350791d2d5), [#268](https://github.com/deeptime-ml/deeptime/pull/268))
- The build configuration moved to `pyproject.toml`: `setup.cfg` is gone, versioneer 0.28 and `tomli` (on Python before 3.11) are build requirements instead of `toml`, and the new extras `tests` and `docs` install what the test suite and the documentation need. ([#264](https://github.com/deeptime-ml/deeptime/pull/264), [#267](https://github.com/deeptime-ml/deeptime/pull/267))

## 0.4.3 (2022-09-08)

This release adds a set of plotting functions to `deeptime.plots`, for Markov models, reactive fluxes, networks, energy landscapes, and densities, and fixes several bugs in TRAM.

### Changed

- `TRAM.fit` with data given as a tuple of discrete trajectories and bias matrices (and optionally `ttrajs`) counts transitions at the estimator's `lagtime`. It always used a lag time of 1. Data given as a `TRAMDataset` keeps using the dataset's lag time. A `TRAMDataset` with a trajectory that is not longer than the lag time now raises a `ValueError`. ([#246](https://github.com/deeptime-ml/deeptime/pull/246))

### Added

- **Network plots.** `plot_markov_model` draws the transition graph of a `MarkovStateModel` or transition matrix, `plot_flux` draws a `ReactiveFlux` with states placed along the committor, `plot_adjacency` draws any adjacency matrix, and the `Network` class gives finer control over state sizes, colors, labels, and edges. They need matplotlib, and `plot_markov_model` and `plot_adjacency` also networkx for the automatic layout. ([#236](https://github.com/deeptime-ml/deeptime/pull/236), [#237](https://github.com/deeptime-ml/deeptime/pull/237))
- `deeptime.util.energy2d` estimates a two-dimensional free-energy landscape from samples, optionally weighted, and returns an `EnergyLandscape2d`. `deeptime.plots.plot_energy2d` (or `EnergyLandscape2d.plot`) draws it as a contour plot with a color bar. The returned `Energy2dPlot` can be unpacked into axes, contour, and color bar. ([#234](https://github.com/deeptime-ml/deeptime/pull/234), [#236](https://github.com/deeptime-ml/deeptime/pull/236))
- `deeptime.plots.plot_density` draws a two-dimensional histogram of `(x, y)` samples as a contour plot, and `plot_contour2d_from_xyz` draws a contour plot of values `z` interpolated over scattered points `(x, y)`. ([#247](https://github.com/deeptime-ml/deeptime/pull/247))
- `ChapmanKolmogorovTest.plot` is a shortcut for `plot_ck_test`, and `ImpliedTimescales.plot` returns the axes it plotted on instead of `None`. ([#236](https://github.com/deeptime-ml/deeptime/pull/236))
- `blocksplit_trajs` is exported from `deeptime.decomposition`. ([#236](https://github.com/deeptime-ml/deeptime/pull/236))
- `TrajectoriesDataset.from_numpy` and `TrajectoryDataset.from_trajectories` skip trajectories that are too short for the lag time with a `UserWarning` instead of failing on an assertion. They raise the new `deeptime.util.exceptions.TrajectoryTooShortError` only if all trajectories are too short. `TrajectoryDataset` raises this error, with the lengths in the message, for a single trajectory that is too short. ([#243](https://github.com/deeptime-ml/deeptime/pull/243))

### Fixed

- The variance cutoff of a fitted `TICA` or `VAMP` model can be switched off by setting `model.var_cutoff = None`, so that the output dimension can be set with `model.dim`. Setting it to `None` raised an error. ([#255](https://github.com/deeptime-ml/deeptime/pull/255), [#254](https://github.com/deeptime-ml/deeptime/issues/254))
- `TRAM` no longer issues a `ConvergenceWarning` when it converges between two calls of the callback. The callback is now also called once at convergence with the final increment. ([#245](https://github.com/deeptime-ml/deeptime/pull/245))
- `TRAMDataset` no longer fails when a thermodynamic state has no transitions left after the trajectories are cut at replica exchange swaps. It creates an empty count model for that state as intended. ([#239](https://github.com/deeptime-ml/deeptime/pull/239))
- An exception in the right-hand side of a system created with `deeptime.data.custom_ode` or `custom_sde`, or a right-hand side that returns an array of the wrong dimension, is raised from `trajectory` as a `RuntimeError` with the original message. ([#242](https://github.com/deeptime-ml/deeptime/pull/242))
- `STLSQ`, the default optimizer of `SINDy`, no longer calls a method that recent scikit-learn versions removed from `LinearRegression`. ([#240](https://github.com/deeptime-ml/deeptime/pull/240))
- The source distribution includes the data file of `deeptime.data.double_well_discrete`, which was missing from it. ([#233](https://github.com/deeptime-ml/deeptime/pull/233))

### Build and packaging

- The package declares minimum versions of its dependencies: numpy 1.19.5, scipy 1.1.0, scikit-learn 0.14.1 and threadpoolctl 2.0.0. ([#236](https://github.com/deeptime-ml/deeptime/pull/236))
- Building from a source checkout no longer installs the test suite as a top-level `tests` package. ([#244](https://github.com/deeptime-ml/deeptime/pull/244), [#250](https://github.com/deeptime-ml/deeptime/pull/250))

## 0.4.2 (2022-04-11)

### Changed

- `MarkovStateModel` keeps a stationary distribution given to the constructor or to `update_stationary_distribution`. It was discarded and recomputed from the transition matrix on every access. Models from `MaximumLikelihoodMSM`, now also non-reversible ones, use the stationary distribution of the estimation, so the stationary distribution and the quantities derived from it, such as timescales of reversible models, can differ slightly. ([#219](https://github.com/deeptime-ml/deeptime/pull/219))
- `VAMPNet.fit` and `VAMPNet.validate` switch off TF32 matrix multiplication in PyTorch while they run and restore the setting afterward, so that training on GPUs with TF32 support (NVIDIA Ampere) uses full float32 precision. ([#222](https://github.com/deeptime-ml/deeptime/pull/222), [#220](https://github.com/deeptime-ml/deeptime/issues/220))

### Added

- `TAE` takes a `device` argument, `'cpu'` by default, and moves the encoder and decoder to it. ([#211](https://github.com/deeptime-ml/deeptime/pull/211))
- The progress bar of `TRAM` shows the current iteration error, also during the MBAR initialization. ([#217](https://github.com/deeptime-ml/deeptime/pull/217))

### Fixed

- `import deeptime` no longer fails when importing an optional dependency such as matplotlib raises an error other than `ImportError`. deeptime issues a `RuntimeWarning` and treats the dependency as unavailable. ([#215](https://github.com/deeptime-ml/deeptime/pull/215))

### Performance

- `TRAM` runs its self-consistent iterations in parallel over the Markov states with OpenMP. ([#214](https://github.com/deeptime-ml/deeptime/pull/214), [#217](https://github.com/deeptime-ml/deeptime/pull/217))

### Build and packaging

- The extensions are built with CMake through scikit-build instead of `numpy.distutils`, including the Cython extension. Building from source needs CMake 3.22 or later, pybind11 2.9.0 or later, scikit-build and, outside Windows, Ninja, which pip installs as build requirements. ([#215](https://github.com/deeptime-ml/deeptime/pull/215), [#226](https://github.com/deeptime-ml/deeptime/pull/226), [#228](https://github.com/deeptime-ml/deeptime/pull/228), [#231](https://github.com/deeptime-ml/deeptime/pull/231), [#232](https://github.com/deeptime-ml/deeptime/pull/232))

## 0.4.1 (2022-02-16)

This release replaces the Chapman-Kolmogorov validators with a `ck_test` method on the models, adds implied timescales and CK test plots in the new `deeptime.plots` module, and reworks `TRAM`: free energies are initialized with MBAR, sample weights are computed in log space, and the PMF is normalized.

### Breaking changes

- `BayesianPosterior` in `deeptime.markov` and `deeptime.markov.msm` is renamed to `BayesianMSMPosterior`. `MembershipsChapmanKolmogorovValidator` and `deeptime.util.LaggedModelValidator` are removed. See `ck_test` under Added. ([#202](https://github.com/deeptime-ml/deeptime/pull/202))
- `BayesianMSM` no longer takes the unused argument `confidence`. `BayesianMSM.fit` and `fit_from_msm` with a `MarkovStateModel` whose count model was not estimated with an `effective` counting mode raise a `ValueError` unless `ignore_counting_mode=True` is passed. Before, only a `TransitionCountModel` given to `fit` was checked. ([#200](https://github.com/deeptime-ml/deeptime/pull/200), [#208](https://github.com/deeptime-ml/deeptime/pull/208))
- `TRAMModel.compute_sample_weights` is replaced by `compute_sample_weights_log`, which returns the logarithms of the sample weights, normalized so that the weights sum to one. ([#199](https://github.com/deeptime-ml/deeptime/pull/199), [#201](https://github.com/deeptime-ml/deeptime/pull/201))
- The list of free energy increments of `TRAM` is renamed from `increments` to `energy_increments`. ([#198](https://github.com/deeptime-ml/deeptime/pull/198))
- `TransitionCountModel.transform_discrete_trajectories_to_submodel` and `DiscreteOutputModel.map_observations_to_submodel` return a single array for a single trajectory given as an array, instead of a list holding one array. ([#204](https://github.com/deeptime-ml/deeptime/pull/204))
- A custom progress bar passed as `progress` must have an attribute `n` and an `update` method that takes the number of steps. `TRAM` advances it by `callback_interval` steps per callback instead of one, and bars are completed when an estimation ends early. ([#198](https://github.com/deeptime-ml/deeptime/pull/198), [#200](https://github.com/deeptime-ml/deeptime/pull/200))
- `TrajectoriesDataset.from_numpy` requires a list of trajectories and raises an `AssertionError` for other input such as a single array. ([#202](https://github.com/deeptime-ml/deeptime/pull/202))
- The package requires Python 3.7 or later. The metadata allowed 3.6. ([#197](https://github.com/deeptime-ml/deeptime/pull/197))

### Changed

- `TRAM` initializes the free energies with MBAR by default (`init_strategy='MBAR'`, with `init_maxiter` and `init_maxerr`). `init_strategy=None` keeps the zero initialization. The default `maxiter` is lowered from 10000 to 1000. ([#207](https://github.com/deeptime-ml/deeptime/pull/207), [#209](https://github.com/deeptime-ml/deeptime/pull/209))
- `TRAMModel.compute_PMF` is normalized so that `exp(-pmf)` sums to one over the bins, instead of being shifted to a minimum of zero, and bins without samples are `inf`. It is computed in log space and takes the number of bins as the new argument `n_bins`. ([#199](https://github.com/deeptime-ml/deeptime/pull/199), [#206](https://github.com/deeptime-ml/deeptime/pull/206))
- `TRAMModel.compute_observable` normalizes the sample weights of the given samples to sum to one. They were used unnormalized. ([#201](https://github.com/deeptime-ml/deeptime/pull/201))
- The validation loss of `TAE.fit` and `TVAE.fit` with a `validation_loader` is computed on the validation data. It was computed on the training data. ([#205](https://github.com/deeptime-ml/deeptime/pull/205))

### Added

- **Chapman-Kolmogorov tests are methods of the models.** `MarkovStateModel`, `BayesianMSMPosterior`, `HiddenMarkovModel`, `BayesianHMMPosterior`, and `CovarianceKoopmanModel` (the models of `TICA` and `VAMP`) have a `ck_test` method that takes a list of models estimated at longer lag times and returns a `ChapmanKolmogorovTest`. The general function `deeptime.util.validation.ck_test` evaluates any `Observable` on such a list of models. ([#202](https://github.com/deeptime-ml/deeptime/pull/202), [#208](https://github.com/deeptime-ml/deeptime/pull/208))
- **Plots of implied timescales and CK tests.** The new module `deeptime.plots`, imported with `deeptime` when matplotlib is installed, has `plot_implied_timescales` and `plot_ck_test`. `deeptime.util.validation.implied_timescales` collects the timescales of a list of models, with or without Bayesian samples, into an `ImpliedTimescales` object for plotting. ([#200](https://github.com/deeptime-ml/deeptime/pull/200), [#202](https://github.com/deeptime-ml/deeptime/pull/202), [#208](https://github.com/deeptime-ml/deeptime/pull/208))
- `HiddenMarkovModel` and `BayesianMSMPosterior` have a `timescales` method, and `BayesianMSMPosterior` and `CovarianceKoopmanModel` a `lagtime` property. `MarkovStateModel` takes a `lagtime` for models without a count model, has an `is_real` property, and `msm ** k` gives the model with transition matrix `T^k`. ([#200](https://github.com/deeptime-ml/deeptime/pull/200), [#202](https://github.com/deeptime-ml/deeptime/pull/202), [#208](https://github.com/deeptime-ml/deeptime/pull/208))
- `BayesianMSM` can be fitted directly on discrete trajectories with the new argument `lagtime` or with `fit_from_discrete_timeseries`, which counts transitions in the `effective` mode, and on counts with `fit_from_counts`. ([#208](https://github.com/deeptime-ml/deeptime/pull/208))
- `MaximumLikelihoodMSM(use_lcc=True)` restricts the estimated model to the largest connected set. ([#208](https://github.com/deeptime-ml/deeptime/pull/208))
- `KMeans.fit` and `MiniBatchKMeans.fit` accept a list of arrays, which are concatenated. ([#207](https://github.com/deeptime-ml/deeptime/pull/207))
- `deeptime.util.confidence_interval` takes `remove_nans=True` to ignore NaN values instead of returning NaN, and `deeptime.markov.hmm.init.gaussian.from_data` takes `transition_matrix_kwargs` that are passed on to the transition matrix estimation. ([#200](https://github.com/deeptime-ml/deeptime/pull/200), [#202](https://github.com/deeptime-ml/deeptime/pull/202))

### Fixed

- `TRAM.fit` accepts a `TRAMDataset` as documented. It raised an `InputFormatError`. `TRAMDataset` now supports `len` and indexing by `(trajectory, frame)`. ([#196](https://github.com/deeptime-ml/deeptime/pull/196))

### Deprecated

- `chapman_kolmogorov_validator` of `MaximumLikelihoodMSM`, `BayesianMSM`, `MaximumLikelihoodHMM`, `BayesianHMM`, and `VAMP` is deprecated in favor of `ck_test` of the models. The returned validator still fits models at multiples of the lag time, but its `fetch_model()` now gives a `ChapmanKolmogorovTest`. ([#202](https://github.com/deeptime-ml/deeptime/pull/202))
- The argument `lagtime` of `vamp_score_cv` is renamed to `blocksize`. `lagtime` still works with a `DeprecationWarning`. ([#202](https://github.com/deeptime-ml/deeptime/pull/202))

### Build and packaging

- Building from source requires `toml`, which pip installs as a build requirement. The package metadata moved to `pyproject.toml`, and the PyPI description is the README. ([#197](https://github.com/deeptime-ml/deeptime/pull/197))

## 0.4.0 (2022-01-24)

This release adds TRAM, the transition-based reweighting analysis method, for estimating Markov state models jointly from simulations at several thermodynamic states. It also makes submodels of discrete hidden Markov models consistent with the original state symbols and adds progress bars to `KMeans`.

### Breaking changes

- `deeptime.markov.tools.estimation.transition_matrix` no longer takes the argument `sparse_newton`. The experimental sparse primal-dual interior-point solver it selected is removed. ([#177](https://github.com/deeptime-ml/deeptime/pull/177))
- `SINDyModel.equations` and `SINDyModel.print` get the feature names from the library's `get_feature_names_out` instead of `get_feature_names`, so a custom SINDy library has to provide `get_feature_names_out`. `deeptime.basis.Identity` renames its `get_feature_names` to `get_feature_names_out`. `deeptime.basis.Monomials` has both. ([#184](https://github.com/deeptime-ml/deeptime/pull/184))
- The C++ headers are installed in one tree under `deeptime/src/include/deeptime/`, grouped by subpackage. C++ extensions built against deeptime, such as a custom clustering metric, include them with the `deeptime/` prefix, for example `#include <deeptime/clustering/register_clustering.h>`, and `deeptime.capi_includes` returns the new locations. ([#171](https://github.com/deeptime-ml/deeptime/pull/171), [#184](https://github.com/deeptime-ml/deeptime/pull/184), [#195](https://github.com/deeptime-ml/deeptime/pull/195))

### Changed

- `KMeans` with `max_iter=0` returns the initial centers unchanged and reports the model as converged. It ran one iteration. ([#189](https://github.com/deeptime-ml/deeptime/pull/189))

### Added

- **TRAM estimator for multi-ensemble Markov state models.** `deeptime.markov.msm.TRAM` estimates free energies and one Markov state model per thermodynamic state from discrete trajectories, bias energy matrices and, for replica exchange, optional trajectories of thermodynamic state indices. The resulting `TRAMModel` holds the free energies (`therm_state_energies`, `markov_state_energies`, `biased_conf_energies`), the models as a `MarkovStateModelCollection` (`msm_collection`), and computes sample weights, observables, potentials of mean force, and the log-likelihood (`compute_sample_weights`, `compute_observable`, `compute_PMF`, `compute_log_likelihood`). `TRAM.fit(data, model=...)` continues the estimation from an earlier model, `TRAM` takes a `progress` bar and can record increments and log-likelihoods (`callback_interval`, `track_log_likelihoods`), and it warns with a `ConvergenceWarning` when it does not converge within `maxiter`. ([#168](https://github.com/deeptime-ml/deeptime/pull/168), [#181](https://github.com/deeptime-ml/deeptime/pull/181), [#182](https://github.com/deeptime-ml/deeptime/pull/182), [#183](https://github.com/deeptime-ml/deeptime/pull/183), [#185](https://github.com/deeptime-ml/deeptime/pull/185), [#188](https://github.com/deeptime-ml/deeptime/pull/188), [#190](https://github.com/deeptime-ml/deeptime/pull/190), [#191](https://github.com/deeptime-ml/deeptime/pull/191), [#192](https://github.com/deeptime-ml/deeptime/pull/192), [#195](https://github.com/deeptime-ml/deeptime/pull/195))
- `deeptime.markov.msm.TRAMDataset` prepares the input of `TRAM` and computes its transition count models. `restrict_to_largest_connected_set` restricts the data to the largest connected set with the connectivity `'post_hoc_RE'`, `'BAR_variance'`, or `'summed_count_matrix'`, and `restrict_to_submodel` to a given set of Markov states. Frames with a negative state index are left out, and the trajectory is split there so that no transition is counted across them. ([#185](https://github.com/deeptime-ml/deeptime/pull/185), [#192](https://github.com/deeptime-ml/deeptime/pull/192), [#194](https://github.com/deeptime-ml/deeptime/pull/194))
- `HiddenMarkovModel.compute_viterbi_paths` takes `map_observations_to_submodel=True`, which maps observations given in the symbols of the full model to the observable states of a submodel of a discrete HMM. `DiscreteOutputModel.map_observations_to_submodel` does the same mapping on its own. ([#178](https://github.com/deeptime-ml/deeptime/pull/178))
- `deeptime.markov.DiscreteStatesManager` and `deeptime.markov.map_dtrajs_to_symbols` map between states and state symbols and restrict discrete trajectories to a subset of symbols. `TransitionCountModel` has the property `state_symbols_with_blank`, the state symbols followed by -1. ([#174](https://github.com/deeptime-ml/deeptime/pull/174), [#178](https://github.com/deeptime-ml/deeptime/pull/178))
- `KMeans` takes a `progress` argument, for example `tqdm`, and shows the progress of the k-means++ initialization and of the iterations. `deeptime.util.callbacks.ProgressCallback` and `deeptime.util.callbacks.supports_progress_interface` describe the progress bar interface. ([#195](https://github.com/deeptime-ml/deeptime/pull/195))
- `deeptime.numeric` has Kahan-compensated summation helpers `ksum`, `kdot`, `logsumexp`, and `logsumexp_pair`. ([#168](https://github.com/deeptime-ml/deeptime/pull/168), [#185](https://github.com/deeptime-ml/deeptime/pull/185))

### Fixed

- `TransitionCountModel.states_to_symbols` maps the state -1, which marks frames outside the model in the output of `transform_discrete_trajectories_to_submodel`, back to -1. It returned the last state symbol. ([#174](https://github.com/deeptime-ml/deeptime/pull/174))
- Discrete hidden Markov models raise a `RuntimeError` when observations contain states outside their observable states, for example when `compute_viterbi_paths` of a submodel is given observations in the symbols of the full model. Such observations were not checked. ([#178](https://github.com/deeptime-ml/deeptime/pull/178))
- `HiddenMarkovModel.submodel_disconnect` works with its default `connectivity_threshold='1/n'`, which raised an error. ([#193](https://github.com/deeptime-ml/deeptime/pull/193))
- `fit` and `partial_fit` of estimators accept nested lists and tuples of arrays, such as `(dtrajs, bias_matrices)`, and make all of the arrays read-only during the call. Such input raised an `InputFormatError`. ([#181](https://github.com/deeptime-ml/deeptime/pull/181))

## 0.3.1 (2021-11-15)

### Added

- deeptime builds and is tested on Python 3.10. ([#167](https://github.com/deeptime-ml/deeptime/pull/167))

### Fixed

- `import deeptime` works again with PyTorch versions that have `torch.linalg.eigh` but not `torch.linalg.multi_dot`. Since 0.3.0 it raised an `AttributeError` when such a PyTorch was installed. ([#165](https://github.com/deeptime-ml/deeptime/pull/165))

## 0.3.0 (2021-11-01)

### Breaking changes

- `MaximumLikelihoodHMM` requires `lagtime`, which is now its second argument, before `stride`. It defaulted to 1. ([#157](https://github.com/deeptime-ml/deeptime/pull/157))
- Custom clustering metrics are registered as compiled modules: `deeptime.clustering.metrics.register(name, impl)` takes the module that `deeptime::clustering::registerClusteringImplementation<Metric>` from the header `register_clustering.h` (see `deeptime.capi_includes(inc_clustering=True)`) creates in an extension, instead of a metric class. `deeptime.clustering.Metric` is removed. ([#160](https://github.com/deeptime-ml/deeptime/pull/160))

### Changed

- `double_well_2d` with default arguments uses the noise amplitude `sqrt(0.5)` (about 0.707) instead of 0.7, so simulated trajectories change. ([#159](https://github.com/deeptime-ml/deeptime/pull/159))

### Added

- `double_well_2d` takes `temperature_factor`, `mass`, and `damping`, which set the noise amplitude to `sqrt(0.5 * temperature_factor / (mass * damping))`. ([#159](https://github.com/deeptime-ml/deeptime/pull/159))
- `MaximumLikelihoodHMM.fit` takes `progress` to show a progress bar, for example `tqdm`, over the iterations. ([#156](https://github.com/deeptime-ml/deeptime/pull/156))

## 0.2.9 (2021-07-13)

### Build and packaging

- The data module compiles on macOS with Python 3.6, where building 0.2.8 from source failed. ([#154](https://github.com/deeptime-ml/deeptime/pull/154))

## 0.2.8 (2021-07-12)

This release adds the KVAD estimator, gives estimators `fit_fetch` and `fit_transform`, renames `KoopmanModel` to `TransferOperatorModel`, and merges the dense and sparse implementations in `deeptime.markov.tools.analysis`.

### Breaking changes

- `KoopmanModel` in `deeptime.decomposition` is renamed to `TransferOperatorModel`. ([#151](https://github.com/deeptime-ml/deeptime/pull/151))
- `VAMPNetModel` no longer has the property `instantaneous`. `VAMPNetModel.transform(data, instantaneous=False)` uses the time-lagged lobe, as `VAMPNet.transform` already did. ([#148](https://github.com/deeptime-ml/deeptime/pull/148))
- `TransitionCountEstimator.transform` no longer fits and returns a count model. Use `fit_fetch`. ([#148](https://github.com/deeptime-ml/deeptime/pull/148))
- `DLEstimator` in `deeptime.base_torch` is replaced by `DLEstimatorMixin`, which is combined with an estimator base class. ([#148](https://github.com/deeptime-ml/deeptime/pull/148))
- The submodules `dense` and `sparse` of `deeptime.markov.tools.analysis` no longer contain the implementations of assessment, committors, decomposition, expectations, fingerprints, mean first passage times, and stationary vectors. The functions of `deeptime.markov.tools.analysis` itself are unchanged. ([#151](https://github.com/deeptime-ml/deeptime/pull/151), [#153](https://github.com/deeptime-ml/deeptime/pull/153))

### Changed

- `BickleyJet` and `bickley_jet` apply the periodic boundary in x during the integration, so the right-hand side is evaluated at positions in [0, 20). Before, only the recorded positions were wrapped. `BickleyJet(..., full_periodic=False)` integrates without the boundary and wraps the output, as before. ([#146](https://github.com/deeptime-ml/deeptime/pull/146), [#147](https://github.com/deeptime-ml/deeptime/pull/147))
- `HiddenMarkovModel.transform_discrete_trajectories_to_observed_symbols` maps the observed symbols to themselves instead of to their position in `observation_symbols`, which differs when the model does not observe all symbols. Symbols beyond the model's largest symbol map to -1 instead of raising an `IndexError`. ([#150](https://github.com/deeptime-ml/deeptime/pull/150))

### Added

- **`KVAD` and `KVADModel`**, the kernel embedding based variational approach for dynamical systems, are available in `deeptime.decomposition`. ([#148](https://github.com/deeptime-ml/deeptime/pull/148))
- Every estimator has `fit_fetch(data)`, which fits and returns the model. Estimators whose models transform data (`KMeans`, `VAMP`, `TICA`, `DMD`, `EDMD`, `KernelEDMD`, `KVAD`, `TAE`, `VAMPNet`, `KoopmanWeightingEstimator`) have `fit_transform` and a `transform` that uses the current model. ([#148](https://github.com/deeptime-ml/deeptime/pull/148))
- `deeptime.numeric.spd_truncated_svd` computes a truncated decomposition of a symmetric positive semi-definite matrix, and `CovarianceModel.whiten` takes `epsilon` and `method`. ([#147](https://github.com/deeptime-ml/deeptime/pull/147), [#148](https://github.com/deeptime-ml/deeptime/pull/148))
- `deeptime.markov.tools.analysis.stationary_distribution` takes `mode` (`'fallback'`, `'backward'`, or `'eigenvector'`) and `ncv`, and `timescales_from_eigenvalues` is exported. `TransitionCountModel` has `is_connected`. ([#150](https://github.com/deeptime-ml/deeptime/pull/150), [#151](https://github.com/deeptime-ml/deeptime/pull/151))
- The systems of `deeptime.data` expose their right-hand side as `f` and whether it is vectorized as `vectorized_f`. `trajectory` of time-dependent systems takes `return_time`, and `BickleyJet` has `full_periodic`, `periodic_bc`, and `apply_periodic_boundary_conditions`. ([#145](https://github.com/deeptime-ml/deeptime/pull/145), [#146](https://github.com/deeptime-ml/deeptime/pull/146), [#147](https://github.com/deeptime-ml/deeptime/pull/147))
- The system returned by `prinz_potential` has the positions of its minima as `minima`. ([#153](https://github.com/deeptime-ml/deeptime/pull/153))
- A three-dimensional array is taken as a stack of trajectories by `deeptime.util.types.to_dataset`, and with it by the estimators that use it, and by `ensure_timeseries_data`. ([#153](https://github.com/deeptime-ml/deeptime/pull/153))

### Fixed

- `DMD`, `EDMD`, `KernelEDMD`, and `KernelCCA` accept a list of trajectories with a lag time, or any other dataset. They raised an `AttributeError`. ([#151](https://github.com/deeptime-ml/deeptime/pull/151))
- `HiddenMarkovModel.sample_by_observation_probabilities` works for discrete trajectories that do not contain all observed states of the model. States that do not occur give the index -1. Likewise `deeptime.markov.sample.compute_index_states` accepts a `subset` with states that do not occur in the trajectories. ([#150](https://github.com/deeptime-ml/deeptime/pull/150))
- `deeptime.markov.hmm.init.gaussian.from_data` accepts observation trajectories of shape `(T, 1)`, such as those of the systems in `deeptime.data`. ([#153](https://github.com/deeptime-ml/deeptime/pull/153))
- `CheckpointManager.step` in `deeptime.util.torch` saves the models given as a dictionary. It failed while iterating over the dictionary. ([#150](https://github.com/deeptime-ml/deeptime/pull/150))
- `TorchGaussianKernel` called with two NumPy arrays of points evaluates the kernel for each pair of points. ([#147](https://github.com/deeptime-ml/deeptime/pull/147))

### Build and packaging

- `threadpoolctl`, which deeptime imports, is declared as a dependency. ([#150](https://github.com/deeptime-ml/deeptime/pull/150))

## 0.2.7 (2021-05-11)

This release lets the estimators of time-lagged quantities take their data in several forms through a common dataset type, moves the dataset classes to `deeptime.util.data`, rebuilds the dynamical systems in `deeptime.data` on a common wrapper, and adds several datasets.

### Breaking changes

- The time-lagged dataset classes moved from `deeptime.data` to `deeptime.util.data`, together with `timeshifted_split`. `TimeSeriesDataset` and `TimeLaggedDataset.from_trajectory` are removed. `TrajectoryDataset(lagtime, trajectory)` replaces them. `TimeLaggedDataset` no longer takes a `dtype` and returns the data as stored, and `deeptime.util.torch.create_timelagged_data_loader` is removed. ([#134](https://github.com/deeptime-ml/deeptime/pull/134), [#136](https://github.com/deeptime-ml/deeptime/pull/136))
- The systems returned by `deeptime.data` (`quadruple_well`, `triple_well_2d`, `double_well_2d`, `abc_flow`, `ornstein_uhlenbeck`, `custom_sde`, `custom_ode`, and others) are now `TimeIndependentSystem` or `CustomSystem` objects. The argument `n_evaluations` of `trajectory` is renamed to `length`, and `h` and `n_steps` are read-only. Calling one of the predefined systems on test points uses all cores by default (`n_jobs=None`), so a fixed `seed` now requires passing `n_jobs=1`. ([#138](https://github.com/deeptime-ml/deeptime/pull/138))
- `BickleyJet` is a `TimeDependentSystem` and takes the integrator step size and number of steps as `BickleyJet(h, n_steps)`. `BickleyJet.generate` returns an array of shape `(n_particles, 401, 2)` instead of `(2, 401, n_particles)`. `bickley_jet` keeps its output shape. ([#140](https://github.com/deeptime-ml/deeptime/pull/140))
- `VAMPNet` no longer takes the argument `shuffle`, which it did not use. ([#135](https://github.com/deeptime-ml/deeptime/pull/135))
- The module `deeptime.numeric.slepc` (SVD with SLEPc) is removed. ([#132](https://github.com/deeptime-ml/deeptime/pull/132))

### Changed

- `MLP` in `deeptime.util.torch` no longer starts with a batch normalization layer unless `initial_batchnorm=True` is given. The default was `True`. ([#134](https://github.com/deeptime-ml/deeptime/pull/134))
- `vamp_score_cv` with an integer `random_state` and `n_jobs=1` draws a different split for each of the `n` folds. Every fold used the same split, so all scores were equal. ([#136](https://github.com/deeptime-ml/deeptime/pull/136))
- `ReactiveFlux.coarse_grain` and `deeptime.markov.tools.flux.coarsegrain` for sparse flux matrices no longer put the flux within a set on the diagonal of the coarse-grained gross flux, as for dense matrices. The coarse-grained net flux is unchanged. ([#141](https://github.com/deeptime-ml/deeptime/pull/141))
- `KernelCCAModel` has the diagonal matrix of the square roots of the eigenvalues as `koopman_matrix`, and its `instantaneous_obs` and `timelagged_obs` project onto the eigenvectors. Before, the Koopman matrix was the eigenvectors times the eigenvalues and the observables were the kernel evaluations. `transform` returns the same as before. ([#142](https://github.com/deeptime-ml/deeptime/pull/142))
- `KernelEDMD` solves a linear system with the regularized Gram matrix instead of multiplying with its pseudo-inverse. Results are the same for invertible Gram matrices and can differ for singular ones, which are possible with the default `epsilon=0`. ([#135](https://github.com/deeptime-ml/deeptime/pull/135))

### Added

- **Estimators of time-lagged quantities take a dataset.** `VAMP` and `TICA` (`fit`, `partial_fit`, and `fit_from_timeseries`) accept a trajectory together with the estimator's `lagtime`, a list of trajectories, a tuple `(X, Y)` of instantaneous and time-lagged data, or a dataset. `DMD`, `EDMD`, `KernelEDMD`, and `KernelCCA` accept a tuple, a dataset, or a trajectory with `lagtime` passed to `fit`. The conversion is done by `deeptime.util.types.to_dataset`, and `deeptime.util.data` has the datasets `TrajectoryDataset`, `TrajectoriesDataset`, `TimeLaggedConcatDataset`, and `ConcatDataset`. ([#134](https://github.com/deeptime-ml/deeptime/pull/134), [#136](https://github.com/deeptime-ml/deeptime/pull/136))
- **Chapman-Kolmogorov test for `VAMP`.** `VAMP.chapman_kolmogorov_validator` compares expectations of observables predicted by the model with those estimated at multiples of the lag time. ([#134](https://github.com/deeptime-ml/deeptime/pull/134))
- **New datasets:** `prinz_potential`, a particle in a one-dimensional quadruple-well potential; `time_dependent_quintuple_well`, a two-dimensional time-dependent potential; and `swissroll_model`, a hidden Markov model with swissroll-transformed outputs. ([#134](https://github.com/deeptime-ml/deeptime/pull/134), [#135](https://github.com/deeptime-ml/deeptime/pull/135), [#137](https://github.com/deeptime-ml/deeptime/pull/137))
- The systems of `deeptime.data` simulate trajectories from several initial conditions at once, in parallel with `n_jobs`. Time-dependent systems such as `BickleyJet` and `time_dependent_quintuple_well` take an initial time. `bickley_jet` and `BickleyJet.generate` take a `seed` for the initial positions. ([#137](https://github.com/deeptime-ml/deeptime/pull/137), [#138](https://github.com/deeptime-ml/deeptime/pull/138), [#140](https://github.com/deeptime-ml/deeptime/pull/140))
- `vamp_score_data` computes the VAMP score of instantaneous and time-lagged data, optionally after a transformation. ([#134](https://github.com/deeptime-ml/deeptime/pull/134))
- `TICA` takes an `observable_transform`, as `VAMP` already did. ([#136](https://github.com/deeptime-ml/deeptime/pull/136))
- `BoxDiscretization` and `BoxDiscretizationModel` discretize space into a regular grid of boxes, with `transform_onehot` for one-hot encoded output, and `kmeans_plusplus` is available as a function. ([#142](https://github.com/deeptime-ml/deeptime/pull/142))

### Fixed

- `BayesianHMMPosterior.hidden_state_trajectories_samples` returns the hidden state trajectories of the samples of a `BayesianHMM` with `store_hidden=True`. It was always empty. `BayesianHMMPosterior` no longer takes the argument `hidden_state_trajs`. ([#142](https://github.com/deeptime-ml/deeptime/pull/142))
- `deeptime.markov.tools.flux.total_flux` of a sparse flux matrix without the set `A` returns the total flux. It raised a `TypeError`. ([#141](https://github.com/deeptime-ml/deeptime/pull/141))

## 0.2.6 (2021-02-26)

### Fixed

- `vamp_score_cv` with `blocksplit=True` works for trajectories with more than one dimension, such as the input of `VAMP` and `TICA`. The block splitting ran past the end of such trajectories and produced empty and too short blocks, on which the estimation raised an error. ([#129](https://github.com/deeptime-ml/deeptime/pull/129))
- `RegularSpace` that finds a single cluster center returns a model with one center of the data's dimension. The model's `cluster_centers` had the wrong shape, for multi-dimensional data one one-dimensional center per coordinate. ([#128](https://github.com/deeptime-ml/deeptime/pull/128))

### Performance

- Work done in parallel processes limits BLAS to one thread per process, so the processes no longer compete for cores: `vamp_score_cv` with `n_jobs > 1`, the Chapman-Kolmogorov validators with `n_jobs > 1`, the effective transition counts, and the parallel parts of the `BickleyJet` and `PBFSimulator` datasets. ([#129](https://github.com/deeptime-ml/deeptime/pull/129))

### Build and packaging

- deeptime now imports `threadpoolctl`, which the package does not declare as a requirement. It is installed as a dependency of scikit-learn. ([#129](https://github.com/deeptime-ml/deeptime/pull/129))

## 0.2.5 (2021-02-24)

### Breaking changes

- `deeptime.capi_includes()` returns only the directory of the common C++ headers by default. The header directories of the clustering, Markov, HMM, and data modules are added with `inc_clustering`, `inc_markov`, `inc_markov_hmm`, and `inc_data`. ([#127](https://github.com/deeptime-ml/deeptime/pull/127))

### Build and packaging

- The pip package installs the C++ header files, so the directories returned by `capi_includes` contain the headers needed to build extensions against deeptime. ([#127](https://github.com/deeptime-ml/deeptime/pull/127))

## 0.2.4 (2021-02-24)

This release adds Chapman-Kolmogorov tests and one VAMP scoring and cross-validation interface for Markov state models and covariance-based Koopman models. It restructures the Koopman models, makes the implementation modules private, and renames several classes and functions, so code written for 0.2.3 may need changes.

### Breaking changes

- **The implementation modules are private. Import public names from the subpackages.** Modules such as `deeptime.decomposition.tica`, `deeptime.clustering.kmeans`, `deeptime.markov.msm.markov_state_model`, `deeptime.data.datasets`, and `deeptime.markov.tools.analysis.api` are renamed with a leading underscore, so `from deeptime.decomposition import TICA` works and `from deeptime.decomposition.tica import TICA` does not. The dataset classes (`DoubleWellDiscrete`, `Ellipsoids`, `PBFSimulator`, `DrunkardsWalk`, `BickleyJet`, `BirthDeathChain`), the utilities of the former `deeptime.markov.util` (`number_of_states`, `count_states`, `compute_connected_sets`, `compute_dtrajs_effective`, `compute_effective_stride`), `deeptime.markov.sample`, and `deeptime.markov.hmm.viterbi` are exported from their subpackages. `QuantityStatistics` is no longer exported from `deeptime.markov.msm` (use `deeptime.util`), and `pcca_sets`, `pcca_assignments`, and `pcca_distributions` are no longer exported from `deeptime.markov.tools.analysis`. ([#119](https://github.com/deeptime-ml/deeptime/pull/119))
- The deep-learning estimators and models moved to `deeptime.decomposition.deep`: `VAMPNet`, `VAMPNetModel`, `TAE`, `TAEModel`, `TVAE`, `TVAEModel`, `TVAEEncoder`, `koopman_matrix`, `sym_inverse`, `covariances`, and `kvad_score`. The functions `vampnet.score` and `vampnet.loss` are now `deep.vamp_score` and `deep.vampnet_loss`. ([#119](https://github.com/deeptime-ml/deeptime/pull/119))
- Renamed: `Kmeans` and `MiniBatchKmeans` are now `KMeans` and `MiniBatchKMeans`, `compute_reactive_flux` is now `reactive_flux`, and the `initial_transition_model` property of `MaximumLikelihoodHMM` is now `initial_model`. `ClusterModel` and `KMeansModel` no longer take `n_clusters`. It is derived from the cluster centers. ([#126](https://github.com/deeptime-ml/deeptime/pull/126))
- `KoopmanModel` is constructed from a `koopman_matrix` and the observables `instantaneous_obs` and `timelagged_obs`. `KoopmanBasisTransform` and `IdentityKoopmanBasisTransform` are removed, and `CovarianceKoopmanModel` is constructed from the singular vectors, singular values, and covariances. `transform` of a `CovarianceKoopmanModel` always projects onto the left singular functions and silently ignores the former arguments `forward` and `propagate`. The projection onto the right singular functions is `backward(data, propagate=False)`. The former `forward(trajectory, components)`, which predicts the data one lag time ahead, is now `propagate(trajectory, components)`, and `VAMP.transform` no longer takes `forward`. `KernelCCAModel` takes the data and kernel in its constructor. ([#116](https://github.com/deeptime-ml/deeptime/pull/116), [#118](https://github.com/deeptime-ml/deeptime/pull/118))
- VAMP scores take the score as `r`, a number of at least 1 or `'E'`: `CovarianceKoopmanModel.score(test_model, score_method='VAMP2')` is now `score(r, test_model=None, epsilon=1e-6, dim=None)`, and `MarkovStateModel.score(dtrajs, score_method='VAMP2', score_k=10)` is now `score(dtrajs=None, r=2, dim=None)`. `deeptime.markov.score_cv` and the module `deeptime.metrics` are removed. Cross-validation is `deeptime.decomposition.vamp_score_cv`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116), [#120](https://github.com/deeptime-ml/deeptime/pull/120))
- `Monomials` requires the input dimension, `Monomials(p, d)`, and raises a `ValueError` for data of another dimension. ([#115](https://github.com/deeptime-ml/deeptime/pull/115))
- `CovarianceKoopmanModel.timescales` takes the number of timescales `k` as its first argument, `timescales(k=None, lagtime=None)`. A lag time given positionally is now read as `k`. ([#121](https://github.com/deeptime-ml/deeptime/pull/121))
- `BirthDeathChain` no longer has `transition_matrix_sparse`. Create the chain with `sparse=True`, also available in `deeptime.data.birth_death_chain`, to get a sparse `transition_matrix`. ([#119](https://github.com/deeptime-ml/deeptime/pull/119))

### Changed

- `MarkovStateModel.score` uses all singular values by default. It used at most 10 (`score_k=10`). Scores with default arguments change for models with more than 10 states. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `CovarianceKoopmanModel.propagate` (formerly `forward`) maps the propagated data back to input space with the instantaneous singular vectors and mean instead of the time-lagged ones. Results change for `VAMP` models. `TICA` models are not affected. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `SINDyModel.equations` and `SINDyModel.print` write every coefficient with `precision` decimal places, for example `1.000` instead of `1.0`, and leave out only coefficients that are exactly zero instead of those that round to zero. ([#115](https://github.com/deeptime-ml/deeptime/pull/115))

### Added

- **Chapman-Kolmogorov tests.** `MaximumLikelihoodMSM`, `BayesianMSM`, `MaximumLikelihoodHMM`, and `BayesianHMM` have a `chapman_kolmogorov_validator(..., mlags, test_model=None)` method that returns a validator. Fitting it to the discrete trajectories estimates models at the given multiples of the lag time and yields the estimates and predictions, with confidence intervals for Bayesian models. The MSM variants project onto `n_metastable_sets` PCCA+ sets. The building blocks are `deeptime.markov.MembershipsChapmanKolmogorovValidator` and `deeptime.util.LaggedModelValidator`. ([#121](https://github.com/deeptime-ml/deeptime/pull/121), [#126](https://github.com/deeptime-ml/deeptime/pull/126))
- **VAMP scores for all covariance-based Koopman models.** `deeptime.decomposition.vamp_score` computes VAMP-r scores for any `r >= 1` and the VAMP-E score, and `vamp_score_cv` cross-validates them for `VAMP`, `TICA`, and Markov state model estimators or a custom fit function, with `n_jobs` for parallel folds. `lagtime` is only needed with `blocksplit=True`, which works for multi-dimensional data only from 0.2.6 on. `cvsplit_trajs` splits trajectories into training and test sets. ([#116](https://github.com/deeptime-ml/deeptime/pull/116), [#120](https://github.com/deeptime-ml/deeptime/pull/120), [#125](https://github.com/deeptime-ml/deeptime/pull/125))
- `MarkovStateModel.score` without `dtrajs` scores the model on its own count matrix, and `koopman_model`, `empirical_koopman_model`, and `to_koopman_model` give the model as a `CovarianceKoopmanModel`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `VAMP` takes an `observable_transform` that is applied to the data before the covariances are estimated. `KoopmanModel` has `forward`, `backward`, `koopman_matrix`, `instantaneous_obs`, and `timelagged_obs`. `deeptime.covariance.WhiteningTransform` and `deeptime.basis.Concatenation` are new observables, and `CovarianceModel` has `data_mean_removed`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `KernelEDMDModel` and `KernelCCAModel` are Koopman models, and `KernelCCAModel` has `transform` and `kernel`. ([#118](https://github.com/deeptime-ml/deeptime/pull/118))
- `SINDy` accepts the observables of `deeptime.basis` as `library`. `Observable` is a transformer with `transform`, and `Monomials` and `Identity` have `get_feature_names`. ([#115](https://github.com/deeptime-ml/deeptime/pull/115), [#116](https://github.com/deeptime-ml/deeptime/pull/116))
- Every transformer can be called like a function, `transformer(data)` being `transformer.transform(data)`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `RegularSpace` has `partial_fit`, and its `fit` accepts a list of trajectories. ([#122](https://github.com/deeptime-ml/deeptime/pull/122))
- `ClusterModel` accepts one-dimensional cluster centers and data and has a `dim` property. ([#126](https://github.com/deeptime-ml/deeptime/pull/126))
- `MaximumLikelihoodMSM` takes a `lagtime` for fitting to discrete trajectories directly. `TransitionCountEstimator.fit` takes `n_jobs` for the effective counting mode, and `BayesianPosterior.evaluate_samples` returns a quantity evaluated on each sample. ([#120](https://github.com/deeptime-ml/deeptime/pull/120), [#121](https://github.com/deeptime-ml/deeptime/pull/121))
- `VAMPNet.fit` and `BayesianHMM.fit` take a `progress` argument for a progress bar such as tqdm, and `VAMPNetModel` has `lobe` and `lobe_timelagged`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116), [#126](https://github.com/deeptime-ml/deeptime/pull/126))
- `deeptime.numeric.schatten_norm`, `deeptime.markov.tools.analysis.stationary_distribution(T, check_inputs=True)`, and `deeptime.data.birth_death_chain(q, p, sparse=False)`. ([#116](https://github.com/deeptime-ml/deeptime/pull/116), [#119](https://github.com/deeptime-ml/deeptime/pull/119))

### Fixed

- Models fetched from `VAMPNet`, `TAE`, and `TVAE` hold copies of the networks, so training the estimator further no longer changes models fetched earlier. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))
- `MaximumLikelihoodMSM.fit` skips a connected set on which the estimation raises a `ValueError` and logs a warning. The fit raises only if no set can be estimated. ([#116](https://github.com/deeptime-ml/deeptime/pull/116))

## 0.2.3 (2021-01-29)

This release adds time-lagged autoencoders, kernel EDMD and kernel CCA, and a set of example systems driven by stochastic and ordinary differential equations. VAMPNets are now trained from PyTorch data loaders, and `n_jobs=None` uses all available cores.

### Breaking changes

- `VAMPNet` no longer takes `lagtime`. `VAMPNet.fit` takes a PyTorch `DataLoader` that yields pairs of instantaneous and time-lagged batches, and `validation_loader` instead of `validation_data`. `batch_size` is gone. `deeptime.util.torch.create_timelagged_data_loader(data, lagtime, batch_size)` makes such a loader from an array. `VAMPNetModel.transform` no longer takes `instantaneous`. Set the model's `instantaneous` property instead. ([#99](https://github.com/deeptime-ml/deeptime/pull/99))
- `deeptime.util.pytorch` is renamed to `deeptime.util.torch`. `MLPLobe` from `deeptime.decomposition.vampnet` is replaced by `deeptime.util.torch.MLP`, whose `output_nonlinearity` defaults to none instead of a softmax. ([#99](https://github.com/deeptime-ml/deeptime/pull/99))
- `n_jobs=None`, the default of `Kmeans`, `MiniBatchKmeans`, `RegularSpace`, `ClusterModel.transform`, `bickley_jet`, `position_based_fluids`, and `deeptime.markov.tools.estimation.effective_count_matrix`, uses all available cores, where it used one. Zero and negative values raise a `ValueError`. Zero meant serial execution in clustering and negative values twice the number of cores. As a consequence, `count_mode='effective'` in `TransitionCountEstimator` runs in parallel. ([#114](https://github.com/deeptime-ml/deeptime/pull/114))
- The `sample` method of the sampler returned by `deeptime.markov.tools.estimation.tmatrix_sampler` takes `callback` instead of `call_back`. ([#105](https://github.com/deeptime-ml/deeptime/pull/105))
- `PolynomialKernel` rejects a negative `inhomogeneity`. ([#102](https://github.com/deeptime-ml/deeptime/pull/102))

### Changed

- `EDMDModel.transform` evaluates the eigenfunctions, the basis applied to the data times the eigenvectors. It used the transposed eigenvector matrix, and raised an error when `n_eigs` was smaller than the dimension of the basis. ([#106](https://github.com/deeptime-ml/deeptime/pull/106))
- Indexing a `TimeLaggedDataset` keeps the feature axis of data with a single feature. Frames were squeezed. ([#113](https://github.com/deeptime-ml/deeptime/pull/113))

### Added

- **Time-lagged autoencoders.** `TAE` and the variational `TVAE` (with `TVAEEncoder`) in `deeptime.decomposition` train an encoder and decoder to reconstruct time-lagged data and yield a `TAEModel` or `TVAEModel` that transforms data with the encoder. They need PyTorch. ([#99](https://github.com/deeptime-ml/deeptime/pull/99))
- **Kernel methods for dynamics.** `KernelEDMD` estimates eigenvalues and eigenfunctions of the Koopman operator with kernel EDMD. Its `KernelEDMDModel` evaluates the eigenfunctions on new data with `transform`. `KernelCCA` performs kernel canonical correlation analysis and yields a `KernelCCAModel` with eigenvalues and eigenvectors. ([#95](https://github.com/deeptime-ml/deeptime/pull/95), [#96](https://github.com/deeptime-ml/deeptime/pull/96), [#104](https://github.com/deeptime-ml/deeptime/pull/104))
- **Example systems from differential equations.** `deeptime.data` has `quadruple_well`, `quadruple_well_asymmetric`, `triple_well_1d`, `triple_well_2d`, `double_well_2d`, `ornstein_uhlenbeck`, and `abc_flow`, and `custom_sde` and `custom_ode` integrate a user-defined right-hand side in up to five dimensions. Each returns a system that simulates a trajectory with `trajectory(x0, n_evaluations, seed)` and maps test points forward when called. The potential systems also have `potential`. ([#104](https://github.com/deeptime-ml/deeptime/pull/104), [#105](https://github.com/deeptime-ml/deeptime/pull/105), [#106](https://github.com/deeptime-ml/deeptime/pull/106), [#107](https://github.com/deeptime-ml/deeptime/pull/107), [1cf666f](https://github.com/deeptime-ml/deeptime/commit/1cf666f6b3c61439262d92fa27ef75fed7c17b14))
- `deeptime.data.sqrt_model` samples a two-state hidden Markov process whose emissions are not linearly separable. ([#99](https://github.com/deeptime-ml/deeptime/pull/99), [#100](https://github.com/deeptime-ml/deeptime/pull/100))
- `VAMPNet` records `train_scores` and `validation_scores` during `fit`, and `VAMPNetModel` is exported from `deeptime.decomposition`. ([#99](https://github.com/deeptime-ml/deeptime/pull/99))
- `HiddenMarkovModel.compute_observation_likelihood` returns the log-likelihood of one or more observation trajectories under the model. ([#109](https://github.com/deeptime-ml/deeptime/pull/109))
- `BayesianMSM.sample` draws further samples from the posterior of a prior model, for example to add them to an existing posterior. ([#105](https://github.com/deeptime-ml/deeptime/pull/105))
- `position_based_fluids` takes `initial_positions`, and the `make_animation` methods of `PBFSimulator` and `BickleyJetDataset` take `agg_backend`. The latter also takes `repeat`, `interval`, `fig`, `ax`, and `max_frame`. ([#107](https://github.com/deeptime-ml/deeptime/pull/107))

### Fixed

- `CovarianceModel.whiten` works for one-dimensional data. It raised an error. ([#99](https://github.com/deeptime-ml/deeptime/pull/99))
- `MarkovStateModel.simulate` accepts `seed=None`. It raised an error. ([#100](https://github.com/deeptime-ml/deeptime/pull/100))
- `BayesianMSM.fit` with `n_steps=None` no longer stores the number of sampling steps it chose in the estimator, so a later fit to a model with a different number of states chooses again. ([#105](https://github.com/deeptime-ml/deeptime/pull/105))

### Build and packaging

- Building from source requires a C++17 compiler. ([#105](https://github.com/deeptime-ml/deeptime/pull/105))
- The package declares that it requires Python 3.6 or later. ([f3e860b](https://github.com/deeptime-ml/deeptime/commit/f3e860baae501fa0d10f8b2b0c1087e8ede0bc83))
- The source distribution includes the C++ headers with the `.hpp` extension, one of which the covariance extension needs and which was missing. ([14ec068](https://github.com/deeptime-ml/deeptime/commit/14ec0689776817303efe511996aaa4d22414e5bf))

## 0.2.2 (2020-10-27)

### Breaking changes

- The clustering estimators and the k-means model are renamed: `KmeansClustering` to `Kmeans`, `MiniBatchKmeansClustering` to `MiniBatchKmeans`, `RegularSpaceClustering` to `RegularSpace`, and `KMeansClusteringModel` to `KMeansModel`. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))
- `Monomials` takes data of shape `(n_points, n_dims)` and returns an array of shape `(n_points, n_monomials)`. Both were transposed before. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))
- `deeptime.numeric.sort_by_norm` is renamed to `sort_eigs`, which takes `order='magnitude'` (the previous behavior) or `order='lexicographic'`. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))

### Changed

- `DMD` returns eigenvalues and modes in descending instead of ascending order. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))

### Added

- `EDMD` estimates the Koopman or Perron-Frobenius operator with extended dynamic mode decomposition in a basis such as `deeptime.basis.Monomials` or the new `deeptime.basis.Identity`, and yields an `EDMDModel`. `deeptime.basis` is imported with `deeptime`. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))
- `deeptime.numeric.eigs` computes all eigenvalues and eigenvectors of a matrix, or only `n_eigs` of them with a sparse solver. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))

### Fixed

- `KoopmanModel.transform(data, propagate=True)` multiplies the projected frames with the Koopman operator from the right. It computed `operator.T @ projection`, which only worked when the number of frames equaled the number of dimensions. ([#94](https://github.com/deeptime-ml/deeptime/pull/94))

## 0.2.1 (2020-10-26)

The first release on PyPI.

### Build and packaging

- The source distribution contains the sources of the C++ and Cython extensions and `pyproject.toml`. ([485dbc7](https://github.com/deeptime-ml/deeptime/commit/485dbc7979e68f01d83f99e011ac04af0d6e2d9e))
- pybind11 is taken from the installed `pybind11` package, which is now a build requirement, instead of a git submodule. ([#93](https://github.com/deeptime-ml/deeptime/pull/93))

## 0.2 (2020-10-23)

The package is renamed from scikit-time (`sktime`) to deeptime, and this is in effect its first release under that name. Compared with 0.1 it adds hidden Markov models, augmented Markov models, VAMPNets, DMD, SINDy, kernels, and a set of example datasets, absorbs msmtools as `deeptime.markov.tools`, and reorganizes most of the Markov state model and decomposition API.

### Breaking changes

- **The package is renamed to `deeptime`.** It is installed as `deeptime` and imported with `import deeptime` instead of `import sktime`. ([#90](https://github.com/deeptime-ml/deeptime/pull/90))
- `sktime.markovprocess` is now `deeptime.markov`. Markov state models (`MarkovStateModel`, `MaximumLikelihoodMSM`, `BayesianMSM`, `OOMReweightedMSM`) live in `deeptime.markov.msm`, hidden Markov models in `deeptime.markov.hmm`. ([#47](https://github.com/deeptime-ml/deeptime/pull/47), [#50](https://github.com/deeptime-ml/deeptime/pull/50))
- `MaximumLikelihoodMSM` and `BayesianMSM` no longer take `lagtime` and `count_mode` and no longer count transitions themselves: they are fitted on a count matrix or a `TransitionCountModel` from `TransitionCountEstimator` (`MaximumLikelihoodMSM` also on discrete trajectories with `fit(dtrajs, lagtime=...)`), and `BayesianMSM` also on an existing `MarkovStateModel`. ([#39](https://github.com/deeptime-ml/deeptime/pull/39), [#67](https://github.com/deeptime-ml/deeptime/pull/67))
- Lag times are plain integers. Physical units through pint are removed, and neither pint nor msmtools is needed any more. ([#74](https://github.com/deeptime-ml/deeptime/pull/74), [#76](https://github.com/deeptime-ml/deeptime/pull/76))
- `TICA` and `VAMP` produce a `CovarianceKoopmanModel` instead of `TICAModel` and `VAMPModel`, and `TICA` is a subclass of `VAMP`. The fraction of kinetic variance to keep is given as `var_cutoff`. `dim` takes only an integer, and for `TICA` it defaults to `None` instead of 0.95. ([#66](https://github.com/deeptime-ml/deeptime/pull/66), [#79](https://github.com/deeptime-ml/deeptime/pull/79))
- The covariance estimators are renamed: `OnlineCovariance` to `Covariance` (model `CovarianceModel`) and `KoopmanEstimator` to `KoopmanWeightingEstimator` (model `KoopmanWeightingModel`). ([#50](https://github.com/deeptime-ml/deeptime/pull/50), [#66](https://github.com/deeptime-ml/deeptime/pull/66))
- The `PCCA` model and `PCCAEstimator` are replaced by the function `pcca` and the model `PCCAModel`, which `MarkovStateModel.pcca` returns. `ReactiveFluxEstimator` is removed in favor of `MarkovStateModel.reactive_flux` and `compute_reactive_flux`. ([#37](https://github.com/deeptime-ml/deeptime/pull/37), [#76](https://github.com/deeptime-ml/deeptime/pull/76))
- `BayesianMSM` produces a `BayesianPosterior` instead of a `BayesianMSMPosterior`. ([#33](https://github.com/deeptime-ml/deeptime/pull/33))
- The Chapman-Kolmogorov tests `cktest` and `vamp_cktest` are removed. ([#39](https://github.com/deeptime-ml/deeptime/pull/39), [#44](https://github.com/deeptime-ml/deeptime/pull/44))
- `score_cv` takes a function that fits and returns a model, the discrete trajectories, and the lag time, instead of an MSM estimator. ([#55](https://github.com/deeptime-ml/deeptime/pull/55))
- `sktime.datasets.double_well_discrete` is now `deeptime.data.double_well_discrete`. ([#49](https://github.com/deeptime-ml/deeptime/pull/49))

### Added

- **Hidden Markov models** in `deeptime.markov.hmm`: `HiddenMarkovModel` with `DiscreteOutputModel` and `GaussianOutputModel`, the estimators `MaximumLikelihoodHMM` and `BayesianHMM`, based on the BHMM package, and initial guesses in `deeptime.markov.hmm.init`. ([#33](https://github.com/deeptime-ml/deeptime/pull/33), [#47](https://github.com/deeptime-ml/deeptime/pull/47), [#63](https://github.com/deeptime-ml/deeptime/pull/63), [#79](https://github.com/deeptime-ml/deeptime/pull/79))
- **VAMPNets**: `VAMPNet` in `deeptime.decomposition`, available when PyTorch is installed, together with the VAMP score and loss in `deeptime.decomposition.vampnet` and `kvad_score` in `deeptime.decomposition.kvadnet`. ([#82](https://github.com/deeptime-ml/deeptime/pull/82), [#83](https://github.com/deeptime-ml/deeptime/pull/83))
- `deeptime.markov.tools`, the functions of msmtools for the estimation and analysis of transition matrices and for transition path theory, in the subpackages `analysis`, `estimation`, and `flux`. ([#74](https://github.com/deeptime-ml/deeptime/pull/74))
- Augmented Markov models: `AugmentedMSMEstimator` and `AugmentedMSM` in `deeptime.markov.msm`. ([#56](https://github.com/deeptime-ml/deeptime/pull/56))
- `MaximumLikelihoodMSM` estimates one model per connected set of states and returns them as a `MarkovStateModelCollection`, which behaves like its first model and switches with `select`. `allow_disconnected=True` estimates one model on all states. `TransitionCountModel` can be restricted to subsets of states with `submodel` and `submodel_largest`. ([#39](https://github.com/deeptime-ml/deeptime/pull/39), [#67](https://github.com/deeptime-ml/deeptime/pull/67))
- Dynamic mode decomposition: `DMD` and `DMDModel` in `deeptime.decomposition`, with an optional rank truncation. ([#85](https://github.com/deeptime-ml/deeptime/pull/85), [#89](https://github.com/deeptime-ml/deeptime/pull/89))
- `deeptime.sindy` with `SINDy`, `SINDyModel`, and the sparse regression `STLSQ`. ([#87](https://github.com/deeptime-ml/deeptime/pull/87))
- `deeptime.kernels` with `GaussianKernel`, `GeneralizedGaussianKernel`, `LaplacianKernel`, and `PolynomialKernel`, and `TorchGaussianKernel` for PyTorch. ([#85](https://github.com/deeptime-ml/deeptime/pull/85), [#88](https://github.com/deeptime-ml/deeptime/pull/88))
- `deeptime.basis` with the observable `Monomials`. ([#86](https://github.com/deeptime-ml/deeptime/pull/86))
- Example datasets in `deeptime.data`: `ellipsoids`, `position_based_fluids`, `drunkards_walk`, `bickley_jet`, `birth_death_chain`, and `tmatrix_metropolis1d`, and the dataset classes `TimeSeriesDataset` and `TimeLaggedDataset`. ([#58](https://github.com/deeptime-ml/deeptime/pull/58), [#60](https://github.com/deeptime-ml/deeptime/pull/60), [#69](https://github.com/deeptime-ml/deeptime/pull/69), [#81](https://github.com/deeptime-ml/deeptime/pull/81), [#83](https://github.com/deeptime-ml/deeptime/pull/83), [#85](https://github.com/deeptime-ml/deeptime/pull/85))
- Clustering takes custom metrics implemented in C++, registered in `deeptime.clustering.metrics` (`MetricRegistry`). ([#68](https://github.com/deeptime-ml/deeptime/pull/68))

## 0.1 (2019-10-13)

The first tagged version, published under the name `scikit-time` and imported as `sktime`. It contained:

- `sktime.markovprocess`: Markov state models with the estimators `MaximumLikelihoodMSM`, `BayesianMSM`, and `OOMReweightedMSM` and the models `MarkovStateModel`, `BayesianMSMPosterior`, and `KoopmanReweightedMSM`; `TransitionCountEstimator`, `PCCA`, `ReactiveFlux`, the Chapman-Kolmogorov test `cktest`, and the cross-validated `score_cv`. Lag times carried physical units through pint, and the low-level estimation and analysis came from the separate msmtools package.
- `sktime.decomposition`: `TICA` and `VAMP` with their models `TICAModel` and `VAMPModel`, and a Chapman-Kolmogorov test for VAMP (`vamp_cktest`).
- `sktime.covariance`: the online estimator `OnlineCovariance`, the reweighting estimator `KoopmanEstimator`, and the moment functions `moments_XX`, `moments_XXXY`, `moments_block`, `covar`, and `covars`.
- `sktime.clustering`: `KmeansClustering`, `MiniBatchKmeansClustering`, and `RegularSpaceClustering`, implemented in C++.
- VAMP-1, VAMP-2, and VAMP-E scores in `sktime.metrics`, numerical helpers for symmetric eigenvalue problems in `sktime.numeric.eigen`, and one example dataset, `sktime.datasets.double_well_discrete`.
