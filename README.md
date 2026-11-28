# SCF-Based Supervised Dimensionality Reduction Applied to Environmental Datasets

## Project overview

Can a lower-dimensional representation retain the information needed to classify river contamination or anticipate poor air quality? This project applies the **Self-Consistent Field iteration (SCF)** studied by Cai, Zhang, Bai and Li (2018) to supervised dimensionality reduction. It compares SCF with **Principal Component Analysis (PCA)** and with keeping all inputs. The three representations feed the same **k-nearest neighbors (KNN)** classifier.

The study classifies Hong Kong river samples into exploratory *Escherichia coli* bands and forecasts the **Air Quality Health Index (AQHI)** at Tuen Mun six hours ahead. A separate river experiment adds known irrelevant Gaussian features, holding the original observations and classes fixed. An independent numerical calculation checks the SCF optima, and a synthetic experiment reproduces the main pattern of Figure 2 in Cai et al.

- On the original 28 river inputs, unreduced KNN had the highest held-out macro F1 (0.6281). At 448 inputs, both projections outperformed unreduced KNN under added noise. Their mean scores were close.
- For AQHI, projections compressed 384 inputs to 16 coordinates. SCF had the highest accuracy (82.05%), while PCA had the highest macro F1 and detected 33 of 209 high targets, compared with 20 for SCF.
- The SCF solver reached a numerically verified training optimum in both studies. The AQHI result shows why evaluating the fit requires both numerical checks and measures of what the classifier misses.

The [executed notebook](main.ipynb) and [offline HTML demonstration](demo.html) give the ten-minute presentation. The notebook refits the original river classifiers and runs the SCF solver on the AQHI training data.

## Background and motivation

Each observation is a point with one coordinate per input variable. For a river sample these coordinates describe measurements such as dissolved oxygen, nutrients, suspended solids and metals. For an air forecast they represent recent index readings at several stations. In a Euclidean distance each coordinate contributes a squared difference. Adding many irrelevant coordinates can change which observations are closest, even when the original information is unchanged.

Dimensionality reduction replaces the input coordinates with a smaller set of linear combinations. PCA is unsupervised and seeks directions of high training variance. Trace-ratio SCF is supervised and uses class labels to seek separation between training class means relative to within-class spread. Both can change the geometry that KNN uses. The environmental setting puts that change to a practical test because monitoring measurements can be correlated, incomplete and dependent over time, while rare high-risk observations can matter disproportionately.

## Mathematical methodology

Let $X\in\mathbb{R}^{N\times d}$ contain $N$ preprocessed training observations, written as rows $x_i^\top$, with labels $y_i$. Let $p<d$ be the number of retained coordinates and $V\in\mathbb{R}^{d\times p}$ an orthonormal basis, so $V^\top V=I_p$. The projection is $XV$, with centering for PCA. All centering, scaling and projection parameters come from the training set.

**PCA.** With training mean $\mu$ and centered matrix $X_c=X-\mathbf{1}\mu^\top$, PCA solves
$$
\max_{V^\top V=I_p}\operatorname{tr}(V^\top X_c^\top X_c V/N).
$$
The trace is the total variance captured by the selected coordinates. The implementation uses a full singular value decomposition of $X_c$ and applies the resulting centered, unwhitened projection to later rows.

**KNN.** For each input row, find the five training rows with the smallest Euclidean distance in the supplied representation and predict the class with the most votes. Uniform votes and exact KD-tree search are common to all three fitted methods. Unreduced KNN uses the standardized input coordinates directly.

**Scatter and the trace ratio.** Write $N_c$ for class $c$'s training count and $\mu_c$ for its mean. The matrices are
$$
A=\frac{1}{N}\sum_c N_c(\mu_c-\mu)(\mu_c-\mu)^\top,\qquad
B=\frac{1}{N}\sum_c\sum_{i:y_i=c}(x_i-\mu_c)(x_i-\mu_c)^\top+\alpha I_d.
$$
The between-class scatter $A$ weights departures of the class means by class size. The unregularized part of $B$ measures pooled variation around those means. With correlated inputs some directions can have very small within-class variance. The diagonal shift $\alpha>0$ makes $B$ positive definite and adds a floor to the denominator. The supervised optimization problem is
$$
\max_{V^\top V=I_p}\psi(V),\qquad
\psi(V)=\frac{\operatorname{tr}(V^\top A V)}{\operatorname{tr}(V^\top B V)}.
$$
This objective divides two scalar traces. It scores the whole subspace, and an orthogonal rotation of $V$ leaves the ratio and the Euclidean geometry in $XV$ unchanged.

**Self-consistency.** Set $H(V)=A-\psi(V)B$. At a stationary subspace, $H(V)V=V\Lambda$ with $\Lambda=V^\top H(V)V$. The eigenproblem is nonlinear because the matrix depends on the basis through $\psi$. Theorem 5.5 identifies a global maximizer by the invariant subspace of the $p$ largest algebraic eigenvalues of $H(V)$ at its own ratio. The solver applies that rule repeatedly. [Cai et al., §5.2](https://www.cs.ucdavis.edu/~bai/publications/caizhangbaili18.pdf#page=18)

```text
Check that B is positive definite and initialize V with the first p coordinate vectors.
At each iterate, evaluate r = trace(Vᵀ A V) / trace(Vᵀ B V) and H = A − rB.
Compute the top p + 1 eigenvalues of H and record the residual, cutoff gap and certificate.
Return V when the stopping criteria are satisfied.
Otherwise replace V with the eigenvectors for the p largest algebraic eigenvalues.
```

The current basis has projected trace zero against its own $H(V)$. Choosing the top eigenspace maximizes that trace, so the ratio is nondecreasing in exact arithmetic. The solver checks the normalized nonlinear residual, which measures how far $H(V)V$ lies outside the current subspace. It also checks orthogonality and a certificate based on the sum of the top $p$ eigenvalues. The environmental fits use tolerance $10^{-10}$ and at most 100 updates.

**Independent optimum check.** For a candidate ratio $r$, the largest possible projected trace of $A-rB$ is the sum $f(r)$ of its top $p$ eigenvalues. Since $B$ is positive definite, $f$ decreases and its unique zero is the optimal ratio. The independent check brackets this zero, solves it with a scalar root finder and constructs the top subspace at the root. Agreement of the ratios and projectors verifies the numerical solution. The **cutoff gap** $\delta_*=\lambda_p-\lambda_{p+1}$ uses eigenvalues of $H(V_*)$ in descending order. A positive gap separates the chosen subspace from excluded directions. Under that condition, with symmetric $A,B$ and positive definite $B$, Theorem 5.7 gives convergence from any orthonormal start and a locally quadratic bound on subspace error. [Cai et al., Theorems 5.5 and 5.7](https://www.cs.ucdavis.edu/~bai/publications/caizhangbaili18.pdf#page=20)

## Research design

The two investigations follow chronological training, validation and test splits. Preprocessing, projections and classifiers are fitted on the training rows. The 2023 validation scores select settings, which are frozen **before held-out model scoring**. Descriptive checks had already tabulated later-year class support, coverage and missingness. Methods within a task use the same evaluable observations. Accuracy is the fraction correct, balanced accuracy averages class recalls, and macro F1 averages the per-class harmonic means of precision and recall.

## River water quality

The Hong Kong Environmental Protection Department (EPD) publishes annual English CSVs of historical river water quality. The 2015–2025 snapshot contains 10,309 unique station-date records from 83 stations and 36 river names. The class label uses the *E. coli* measurement from the same sample. Counts per 100 mL of 1,000 or fewer are low, counts above 1,000 through 10,000 inclusive are middle, and counts above 10,000 are high. These exploratory thresholds define sample classes for the analysis. All 162 censored target values (`<1`, `<10` or `<100`) fall within the low class. [EPD river dataset](https://data.gov.hk/en-data/dataset/hk-epd-riverteam-river-water-quality-historical-data-en) · [River dictionary](data/river/historical_river_data_dictionary_en.pdf) · [Individual source URLs and checksums](data/sources.csv)

| Split | Years | Samples | Low | Middle | High |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | 2015–2022 | 7,365 | 2,124 | 2,538 | 2,703 |
| Validation | 2023 | 984 | 281 | 331 | 372 |
| Test | 2024–2025 | 1,960 | 581 | 663 | 716 |

Predictors exclude identifiers, *E. coli*, faecal coliforms and target-derived fields. The 49 nonmicrobial variables met the 40% training missingness threshold. Eighteen exceeded 50% training censoring. Flow was excluded because 24 training stations recorded no values, and dissolved oxygen saturation and salinity duplicated much of the variation in retained oxygen concentration and conductivity. The resulting 28 physical and chemical predictors include pH, water temperature, conductivity, dissolved oxygen, nutrients, suspended solids and selected metals.

The pipeline distinguishes a reported upper limit from a blank. It replaces a censored predictor with half its cell-specific limit, fills missing predictors with training medians in the original units, applies the selected $\log(1+x)$ transforms and standardizes using training means and population standard deviations. Only total Kjeldahl nitrogen and total phosphorus required imputation among retained fields, on the same 491 training rows in 2021. Half-limit substitution creates tied values, and detection limits can change over time. Zinc censoring rose from 36.29% in training to 66.38% in test. [Predictor inventory and censoring rates](results/river_classification/predictor_inventory.csv) · [Frozen inputs and transformations](results/river_classification/classification_settings.json)

Validation compared three preprocessing choices (no log transform, two logged variables, and 25 logged variables), $p=1,2,4,8$ and SCF $\alpha=0.001,0.01,0.1,1$. The mean validation macro F1 across the three KNN methods selected the 25-variable transform, $p=8$ for both projections, and $\alpha=0.001$. SCF alone peaked on validation at $p=4$, $\alpha=0.01$. The common dimension controls for compression in the held-out comparison. [All 63 validation results](results/river_classification/validation_grid.csv)

| Method | Accuracy | Balanced accuracy | Macro F1 | Low recall | Middle recall | High recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unreduced KNN | **0.6250** | **0.6249** | **0.6281** | 64.20% | 57.77% | 65.50% |
| PCA + KNN | 0.6000 | 0.6001 | 0.6032 | 62.13% | 55.05% | 62.85% |
| SCF + KNN | 0.5689 | 0.5705 | 0.5704 | 63.68% | 46.00% | 61.45% |

Unreduced KNN recalled every band best. For the middle band, it correctly classified 383 of 663 samples, compared with 365 for PCA and 305 for SCF. The two-coordinate fits below show substantial class overlap. The scored projections used eight coordinates. Compression may have removed local differences that helped separate the middle band. Which individual neighbor changes drove the result remains untested. [Held-out confusion matrices](results/river_classification/classification_test.json) · [Two-coordinate data](results/river_classification/heldout_embeddings.csv)

![Two-coordinate PCA and SCF views of the same held-out river samples, with substantial class overlap.](results/river_classification/river_embeddings.png)

## Controlled dimensionality and noise

Independent standard Gaussian features were appended using seeds 0, 1, 2, 3 and 4. Each seed supplies separate training and test draws, scaled using the training draw. Within a seed, the larger input matrices extend the same noise prefix, and all methods use the same realizations. The 28 original measurements, row splits, labels, preprocessing, KNN settings, eight-coordinate projections and SCF regularization stay fixed. The design isolates the effect of adding this type of irrelevant coordinate.

| Input dimensions | Unreduced KNN macro F1 | PCA + KNN macro F1 | SCF + KNN macro F1 |
| ---: | ---: | ---: | ---: |
| 28 | 0.6281 ± 0.0000 | 0.6032 ± 0.0000 | 0.5704 ± 0.0000 |
| 56 | 0.5614 ± 0.0112 | 0.5579 ± 0.0099 | 0.5652 ± 0.0078 |
| 112 | 0.5203 ± 0.0063 | 0.5599 ± 0.0133 | 0.5614 ± 0.0076 |
| 224 | 0.4921 ± 0.0101 | 0.5492 ± 0.0140 | 0.5572 ± 0.0076 |
| 448 | 0.4656 ± 0.0129 | 0.5485 ± 0.0099 | 0.5501 ± 0.0163 |

Values are means ± sample standard deviations over noise draws on the same test rows. Both reductions led unreduced KNN at 112, 224 and 448 inputs. At 448 the gains were 8.29 and 8.46 macro F1 percentage points. SCF led PCA on two of five draws, with a paired mean difference of +0.17 points and an SD of 1.90 points. The dispersion measures sensitivity to the Gaussian perturbations. The design supports a finding about robustness to these features, and leaves performance under other kinds of irrelevant input open. [Per-run scores and confusion matrices](results/noise_sensitivity/noise_runs.csv) · [Run configuration](results/noise_sensitivity/config.json)

![River performance at five noise widths. Unreduced KNN declines most steeply. PCA and SCF remain close under heavy noise.](results/noise_sensitivity/river_noise_sensitivity.png)

## Air quality forecasting

AQHI summarizes short-term health risk associated with outdoor pollution, using recent measurements of ozone, nitrogen dioxide, sulfur dioxide and particulate matter. The analysis uses the January 2022–December 2024 EPD archive, within the calculation regime before the March 2025 ozone coefficient update. The 16 input stations had at least 95% direct coverage in 2022 and at least 80% in every 2022 month. Tuen Mun had 95.92% direct coverage and the most 7+ readings (295) among qualifying general stations in training. A six-hour lead was fixed as a practical short-term forecasting task. The target groups the index into 1–3, 4–6 and 7 or more, pooling the official high and higher bands. [EPD AQHI description](https://www.aqhi.gov.hk/en/what-is-aqhi/about-aqhi.html) · [Historical archive](https://www.aqhi.gov.hk/en/past-data/past-aqhi.html) · [AQHI dictionary](data/air_quality/hk_aqhien_en.pdf)

Immediately after the reading at origin $t$, the model uses 24 hourly readings from $t-23$ through $t$ at each of 16 stations, for 384 coordinates. The outcome is the direct Tuen Mun category at $t+6$. Persistence predicts the observed Tuen Mun category at $t$. The monthly files are placed on a complete Hong Kong hourly clock, assigning hour 24 to the following midnight and preserving missing hours. Every window stays within one reporting-year block from $t-25$ through $t+6$. The extra two hours cover the three-hour pollutant averages behind the first input reading, so those averages cannot overlap across splits. [EPD calculation FAQ](https://www.aqhi.gov.hk/en/what-is-aqhi/faqs.html) · [Forecast settings and station list](results/air_quality_forecasting/settings.json)

A forecast requires at least 346 direct input cells and a direct Tuen Mun value at $t$. Evaluation additionally requires a direct target. Asterisked station substitutions, blanks and placeholders count as missing. Training medians and scaling parameters are fitted separately for each station–lag coordinate. The ordinal code for `10+` is 11. Missing targets are left unscored. The 2023 archive lacked 168 August hours and had extensive missing readings in October.

| Split | Scored windows | Class 1–3 | Class 4–6 | Class 7+ | 7+ share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022 training | 8,179 | 5,077 | 2,822 | 280 | 3.42% |
| 2023 validation | 7,098 | 4,037 | 2,889 | 172 | 2.42% |
| 2024 test | 8,182 | 4,954 | 3,019 | 209 | 2.55% |

Of 8,365 test origins satisfying the forecast-time requirements, **8,182 (97.8%)** had direct future targets. The same 183 missing targets are excluded for every method. Mean PCA and SCF validation macro F1 selected $p=16$ from $2,4,8,16$ and $\alpha=0.001$ from $0.001,0.01,0.1$. At the shared 16 coordinates SCF led PCA on validation macro F1 (0.6414 versus 0.6138). The ranking reversed on test. [All 18 validation results](results/air_quality_forecasting/validation_grid.csv) · [Validation and compression figure](results/air_quality_forecasting/validation_compression.png)

| Method | Accuracy | Balanced accuracy | Macro F1 | Recall 1–3 | Recall 4–6 | Recall 7+ | Precision 7+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7699 | 0.5517 | 0.5511 | 83.99% | 70.02% | 11.48% (24/209) | 11.2% |
| Unreduced KNN | 0.7873 | 0.5613 | 0.5741 | 86.19% | 71.18% | 11.00% (23/209) | 28.4% |
| PCA + KNN | 0.7950 | **0.5832** | **0.5984** | 86.13% | 73.04% | **15.79% (33/209)** | **33.0%** |
| SCF + KNN | **0.8205** | 0.5788 | 0.5917 | **89.89%** | **74.20%** | 9.57% (20/209) | 28.2% |

SCF was correct on 4,453 low and 2,240 moderate targets, more than any other method in either common class. Those gains outweighed rare-class misses in overall accuracy. SCF classified 177 of 209 highs as moderate and 12 as low. Of the 185 high targets with an origin below 7, persistence detected none, unreduced KNN 22, PCA 32 and SCF 16. Among the other 24 targets, high at both endpoints, the same methods detected 24, 1, 1 and 4. High at two endpoints allows lower values in the intervening hours. The 209 high targets occurred on only 45 origin dates. [Exact scores and counts](results/air_quality_forecasting/test.json) · [Origin-level predictions](results/air_quality_forecasting/test_predictions.csv)

![Four AQHI confusion matrices showing that PCA identifies more high targets while SCF correctly classifies more low and moderate targets.](results/air_quality_forecasting/test_confusions.png)

## Numerical convergence and paper reproduction

Subspace error is $e_i=\lVert V_iV_i^\top-V_*V_*^\top\rVert_2$, the spectral distance between projectors. Eigenvectors can change sign or rotate within an invariant subspace without changing its projector. The environmental reference $V_*$ comes from the independent scalar-root solve. Theorem 5.7 controls the limiting ratio $e_{i+1}/e_i^2$ in the spectral norm by $\kappa_2\lVert B\rVert_2/\delta_*$, with $\kappa_2$ defined in Eq. (5.19). The positive gap keeps small changes in the matrix from producing large changes in the selected subspace near the optimum.

| Training fit | Updates | Final trace ratio | Reference cutoff gap | Final normalized residual | Final projector error | Resolved local ratios |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| River, 28 inputs | 6 | 0.62909664 | 0.01105 | $6.74\times10^{-13}$ | $2.79\times10^{-12}$ | 0.840, 0.873 |
| River, 448 inputs, seed 0 | 6 | 0.69846634 | 0.01132 | $3.69\times10^{-12}$ | $4.45\times10^{-11}$ | 0.833, 0.862 |
| AQHI, 384 inputs | 9 | 1.63409544 | 0.000503 | $5.70\times10^{-13}$ | $9.88\times10^{-12}$ | 1.22, 1.24 |

The primary river and AQHI fits had orthogonality errors below $3\times10^{-15}$ and absolute top-eigenvalue sums below $3\times10^{-14}$. All 25 river noise-study SCF fits converged in six updates and all 12 AQHI validation-grid fits in 8–11. Each reference history supplies only two local transitions with errors above the numerical floor. The ratios agree with local quadratic behavior and give little precision for estimating an asymptotic rate constant. [River histories and references](results/convergence_analysis/) · [AQHI history](results/air_quality_forecasting/selected_scf_history.csv) · [AQHI convergence figure](results/air_quality_forecasting/scf_convergence.png)

![River trace ratios, residuals, eigengaps and projector distances over six SCF updates. Dotted lines show the numerical floors.](results/convergence_analysis/river_scf_convergence.png)

**Example 2.** The test uses $A=Z\operatorname{diag}(1,\ldots,400)Z$, where $Z=I_{400}-2\mathbf{1}\mathbf{1}^\top/400$ is a Householder reflection. With $L=\operatorname{tridiag}(-1,2,-1)$ of order 20, $B=L\otimes I_{20}+I_{20}\otimes L+\alpha I_{400}$ is a shifted five-point Dirichlet Laplacian. The unshifted matrix is already positive definite. The test retains ten coordinates, starts at the first ten coordinate vectors and stops at a normalized residual of at most $10^{-14}$. Each diagonal shift in $0,2,\ldots,20$ reached tolerance in five to seven updates and passed the independent optimum checks.

Figure 2 estimates a quadratic coefficient using the off-diagonal coupling at a **finite iterate** divided by the measured eigengap, and compares it with an observed successive-error ratio using the terminal subspace as a numerical reference. Equation (5.21) gives the analytical **asymptotic bound**. The reproduced curves peak at shift zero, where the observed ratio is 0.09449 and the estimate is 0.47234. The estimate is above the observed ratio at all eleven shifts. At shift 8 the estimate is 0.1714 here and roughly 0.15 by eye in the paper. The paper leaves the near-terminal iterate unspecified. This reproduction uses the last transition when both quantities are numerically resolved, and eight shifts supplied only one such transition. The result reproduces the pattern and ordering of the curves. [Original Figure 2](https://www.cs.ucdavis.edu/~bai/publications/caizhangbaili18.pdf#page=21) · [All coefficients](results/paper_reproduction/example2_coefficients.csv)

![Reproduced Example 2. The estimated quadratic coefficient lies above the observed error ratio at every shift.](results/paper_reproduction/example2_quadratic_coefficients.png)

## Computational efficiency

The reductions map 28 river measurements to eight coordinates (3.5:1), 448 augmented river inputs to eight (56:1), and 384 AQHI inputs to sixteen (24:1). For AQHI, PCA retains 91.75% of standardized training variance. A projected forecast still requires the full station-hour representation.

| Exact KD-tree batch, fit / test prediction (s) | Unreduced KNN | PCA + KNN | SCF + KNN |
| --- | ---: | ---: | ---: |
| River, 28 inputs and 1,960 test rows | 0.002 / 0.123 | 0.005 / 0.031 | 0.003 / 0.028 |
| River, 448 inputs and 1,960 test rows | 0.023 / 3.844 | 0.284 / 0.037 | 0.096 / 0.029 |
| AQHI, 384 inputs and 8,182 test rows | 0.024 / 8.283 | 0.257 / 0.145 | 0.095 / 0.170 |

These are wall seconds on macOS arm64 with one thread requested. The river values are five-draw means. Fit includes fitting the projection, transforming training rows and fitting the neighbor index. Test prediction includes projection where applicable. These timers exclude shared preprocessing and AQHI’s separate repeat of projection-only fitting. [River timing records](results/noise_sensitivity/noise_summary.csv) · [AQHI timing records](results/air_quality_forecasting/test.json)

The search implementation matters. A separate check on 1,024 evenly spaced **AQHI validation** origins measured exact unreduced KNN at 1.111 s with a KD-tree and 0.157 s with brute force. In PCA coordinates the respective times were 0.020 s and 0.025 s. Predictions agreed within each representation. These are prediction-only medians over five alternating-order runs after warm-up, with one thread requested. The batch timings above document the tested pipelines. Other search methods, machines and single-origin latency require their own measurements.

## Overall findings and limitations

**Established findings.** Unreduced KNN led on the original river task. Both reductions were more robust to the Gaussian perturbation at the higher tested widths. Compared with unreduced KNN, PCA and SCF gained 2.43 and 1.76 macro F1 points on AQHI. AQHI’s highest accuracy came with the lowest recall of its rarest class. KNN accuracy, macro F1 and high-risk recall measure properties the trace-ratio objective does not optimize. The numerically verified optima therefore establish solver correctness for the specified training problems while the predictive results establish how the resulting representations performed on these held-out samples.

**Plausible mechanisms.** Irrelevant coordinates can distort Euclidean neighborhoods, which is compatible with the noise results. In the clean river study the original coordinates may retain useful local distinctions. AQHI’s lagged values are correlated, and PCA retained most of their training variance in a small subspace. Class-size weighting in SCF could favor separation of the two common bands, but the experiment did not isolate that mechanism. Between-class scatter has rank at most two with three classes. Additional SCF coordinates participate in the trace ratio without constituting independent between-class contrasts.

**Limits and open questions.** River observations are repeated at mostly familiar stations, predictor censoring varies over time, and the unit-dependent log transforms and median filling influence distances. AQHI results concern one site, one horizon and one later year. Adjacent origins share 23 input hours, and the 2023 gaps and missing later labels limit coverage. Median filling can dampen extremes and the ordinal code imposes a distance convention. Both studies tuned on one validation year and selected the upper end of the shared dimension grids and lower end of the regularization grids. Performance on unseen sites, benefit from class-balanced scatter, and outcomes under other lead times and independently tuned compression remain open. River classification and AQHI forecasting differ in the outcome, signal, prevalence and temporal structure. Only the Gaussian river comparison holds the task fixed when varying input dimensionality.

## Repository structure and implementation

```text
Environmental_SCF/
├── README.md
├── main.ipynb
├── demo.html
├── requirements.txt
├── MANIFEST.sha256
├── data/
│   ├── sources.csv
│   ├── river/                       Annual CSVs and EPD dictionary
│   └── air_quality/                 Monthly CSVs and EPD dictionary
├── results/
│   ├── river_classification/       Settings, scores, and two-coordinate projections
│   ├── noise_sensitivity/           Run design, draw-level and aggregate scores
│   ├── air_quality_forecasting/    Settings, predictions, timings and forecast figures
│   ├── convergence_analysis/       River SCF histories and independent references
│   └── paper_reproduction/         Example 2 histories, coefficients and figure
├── src/
├── tests/
└── templates/
```

| Source module | Role |
| --- | --- |
| [download_data.py](src/download_data.py), [audit_data.py](src/audit_data.py) | Load or retrieve the original river files and summarize their schema and coverage |
| [audit_aqhi.py](src/audit_aqhi.py), [aqhi_windows.py](src/aqhi_windows.py) | Parse the hourly AQHI archive, construct eligible windows, and fit training preprocessing |
| [modeling.py](src/modeling.py), [scf.py](src/scf.py) | Fit river preprocessing and the shared PCA, SCF and KNN models. Implement trace-ratio optimization and numerical diagnostics |
| [classification.py](src/classification.py), [aqhi_forecast.py](src/aqhi_forecast.py) | Select settings with validation, freeze them and evaluate later outcomes |
| [experiments.py](src/experiments.py), [experiment_diagnostics.py](src/experiment_diagnostics.py), [aqhi_figures.py](src/aqhi_figures.py) | Run the noise experiment and numerical checks, reproduce the paper example and build figures |
| [package_submission.py](src/package_submission.py) | Verify the submission payload, archived notebook outputs and integrity manifest |

The workflow starts with the immutable EPD inputs. Each study parses and chronologically separates rows, fits preprocessing and models on training, selects one prespecified configuration using validation and scores the later test period. Structured JSON and CSV files retain the exact settings, class scores, confusion matrices and numerical diagnostics. The notebook creates the original river score table and AQHI solver check at execution and uses the larger saved results for the presentation.

## Installation and reproduction

The tested environment is **CPython 3.9.6 on macOS arm64**, with CPU execution and the pinned versions in [requirements.txt](requirements.txt). The ZIP contains both data snapshots, so the experiments can run offline once dependencies are installed. Visit the [offline demonstration](demo.html) directly to view the saved outputs in a browser.

**Run all river reproduction commands from an extracted working copy.** The default river commands regenerate tables and figures in place. AQHI validation and scoring use a separate output directory below. Wall-clock times vary between executions.

```sh
unzip -q MATH4225_Environmental_SCF.zip -d submission-check
cd submission-check/Environmental_SCF
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
python -m src.package_submission --verify ../../MATH4225_Environmental_SCF.zip
python -m pytest -q -W error
```

With compatible wheels in `SCF_WHEEL_DIR`, the offline installation command is `python -m pip install --no-index --find-links "$SCF_WHEEL_DIR" -r requirements.txt`. Archive verification checks CRCs, the file list, notebook execution and the SHA-256 digests of packaged and extracted files. Run it before regenerating outputs.

**Notebook and offline export.** A fresh kernel uses local loopback connections. To browse or edit the notebook interactively, run `python -m notebook main.ipynb`.

```sh
python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=120 main.ipynb
python -m nbconvert --to html --no-input --template-file templates/offline_notebook.html.j2 \
  --output demo main.ipynb
```

**River classification, noise and Example 2.** The full experiment command runs the five noise draws, reference checks, plots and the synthetic example. The warning option accommodates the pinned plotting stack.

```sh
python -W error -m src.audit_data
python -W error -m src.classification validate
python -W error -m src.classification test
python -W error -W ignore::DeprecationWarning -m src.experiments
```

**AQHI forecasts and figures.** Use a fresh output path for each validation and scoring run. [Official download URLs and SHA-256 digests](data/sources.csv)

```sh
python -W error -m src.audit_aqhi
python -W error -m src.aqhi_forecast validate --output results/air_quality_reproduction
python -W error -m src.aqhi_forecast test --output results/air_quality_reproduction
python -W error -W ignore::DeprecationWarning -m src.aqhi_forecast figures \
  --output results/air_quality_reproduction
```

## Ten-minute practical demonstration

| Time | What to show |
| --- | --- |
| 0:00–1:15 | The same-sample river label, the six-hour AQHI label and the top-eigenvector update |
| 1:15–2:30 | The original river scores and the overlapping classes in the two-coordinate plots |
| 2:30–4:00 | The Gaussian noise comparison and the paired variation between SCF and PCA |
| 4:00–6:15 | AQHI coverage and the 7+ row of the confusion matrices |
| 6:15–8:15 | The live SCF optimum check, projector error and Example 2’s finite estimate |
| 8:15–10:00 | Compression, exact KD-tree batch timings, and what the metrics establish |

## References

- Cai, Y., Zhang, L.-H., Bai, Z., & Li, R.-C. (2018). On an eigenvector-dependent nonlinear eigenvalue problem. *SIAM Journal on Matrix Analysis and Applications*, 39(3), 1360–1382. [DOI](https://doi.org/10.1137/17M115935X) · [Author-hosted article](https://www.cs.ucdavis.edu/~bai/publications/caizhangbaili18.pdf)
- Ngo, T. T., Bellalij, M., & Saad, Y. (2010). The trace ratio optimization problem for dimensionality reduction. *SIAM Journal on Matrix Analysis and Applications*, 31(5), 2950–2971. [DOI](https://doi.org/10.1137/090776603)
- Hong Kong Environmental Protection Department. *Historical river water quality data*, English annual files for 2015–2025. [DATA.GOV.HK record](https://data.gov.hk/en-data/dataset/hk-epd-riverteam-river-water-quality-historical-data-en) · [Official dictionary](https://cd.epic.epd.gov.hk/riverpsi/historical_river_data_dictionary_en.pdf)
- Hong Kong Environmental Protection Department. *Past records of the Air Quality Health Index*, English monthly files for 2022–2024. [DATA.GOV.HK record](https://data.gov.hk/en-data/dataset/hk-epd-airteam-past-record-of-air-quality-health-index-en) · [EPD monthly archive](https://www.aqhi.gov.hk/en/past-data/past-aqhi.html) · [Official dictionary](https://www.aqhi.gov.hk/psi/dd/hk_aqhien_en.pdf)
