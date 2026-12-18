# A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip

Code, numerical experiments, and reusable figures accompanying the paper

**Pierre Guilbert — _A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip_ (2026).**

This repository contains the C++ and CUDA source code, the tests, and the material used to produce the numerical experiments, the figures and the tables of the paper.

<p align="center">
  <img src="figures/figure_07_full_strip.png" alt="The full strip after four corrugations" width="48%">
  <img src="figures/figure_08_zoom_8.png" alt="Eighth enlargement, where the folds of the last corrugation appear" width="48%">
</p>

_Left: the full strip after four corrugations; only the corrugation associated with $\psi_3$ is resolved at this scale. Right: the eighth enlargement, where the folds of $\psi_0$, $\psi_1$ and $\psi_2$ have appeared._

## Scope

The Nash–Kuiper theorem states that, when $n > k$, any strictly short smooth embedding $\phi_0 : M \to \mathbb{R}^n$ of a compact $k$-dimensional Riemannian manifold $(M, g)$ can be approximated uniformly by $C^1$ isometric embeddings $\phi$. Each such embedding must satisfy the isometry constraint

```math
\phi^{\ast}\langle \cdot, \cdot \rangle_{\mathbb{R}^n} = g .
```

The paper studies corrugations of the flat square Möbius strip, a nonorientable surface with boundary. We take the unit square with metric $g = du^2 + dv^2$ and identify $(u, v)$ with $(u + 1, 1 - v)$:

```math
M = (\mathbb{R} \times [0, 1]) / \langle T \rangle, \qquad g = du^2 + dv^2, \qquad T(u, v) = (u + 1, \, 1 - v).
```

The paper shows that:

- on the Möbius strip, no three globally defined forms $d\psi_j \otimes d\psi_j$ span the space of symmetric bilinear forms at every point (Proposition 4.1);
- four explicit phases, compatible with the identification, decompose the metric defect of a strictly short embedding, and all sufficiently small perturbations of this defect, with positive coefficients;
- using the same four phases at each iteration, successive corrugations give a sequence of embeddings converging in $C^1$ to an isometric embedding of the flat square Möbius strip in $\mathbb{R}^3$;
- in a numerical experiment, four successive corrugations reduce the maximum metric defect observed over $2^{24}$ points from $0.99$ to $0.0241$.

The four phases are, for $s > 0$,

```math
\psi_j(u, v) = v - \tfrac{1}{2} + \tfrac{s}{\pi} \sin\!\Big( \pi u + \tfrac{2 \pi j}{3} \Big), \quad j = 0, 1, 2, \qquad \psi_3(u, v) = u,
```

and a corrugation of frequency $N_k$ and phase $\psi_k$ replaces $\phi_k$ by

```math
\phi_{k+1}(p) = \phi_k(p) + \frac{1}{N_k} \, \Gamma_k\big(p, N_k \psi_k(p)\big),
```

where the 1-periodic profile $\Gamma_k$ is built so that the leading metric correction is the primitive metric $a_k^2 \, d\psi_k \otimes d\psi_k$.

## Implementation

The repository concentrates on the numerical experiments of Section 6: one complete iteration ($\rho = 1$) with $R = L = 0.1$ and $s = 1/4$, which prescribes the metric $(1 - \delta) I_2$ by applying the decomposition to $D_0 - \delta I_2$. The four amplitudes are computed on $\phi_0$ and the corrugations are applied in the order $\psi_3, \psi_0, \psi_1, \psi_2$, with frequencies $N_1 r^k$ for $N_1 = 800.5$ and $r = 500$ (the first is a half-integer, hence $800.5,\ 4.0025 \cdot 10^5,\ 2.00125 \cdot 10^8,\ 1.000625 \cdot 10^{11}$) and $\delta = 0.015$. The program `flatmobius_experiments` compares the 24 orders of the corrugations and sweeps $N_1$, $r$ and $\delta$ for the two orders retained in the paper.

**Pointwise evaluation.** At the highest frequency, a uniform mesh would require more than $10^{10}$ intervals across the strip for a single sample per period. We evaluate the immersion and its Jacobian independently at each point in double precision using C++ and CUDA. No mesh is built.

**Taylor jets.** We start with the Taylor polynomial of $\phi_0$ of total degree five in $(u, v)$. Each corrugation uses the Jacobian of the preceding immersion and costs one order of differentiation. After four corrugations, the linear terms give the final Jacobian. The jets are implemented in `code/cu/jet.h` as a truncated bivariate polynomial `Jet<K>`; the whole stage is the header-only function `EvaluatePoint` of `code/cu/stage_point.h`, shared by the CPU figures and the CUDA kernels.

**Corrugation profile.** At each point we solve

```math
J_0(A) = \frac{1}{\sqrt{1 + a^2 \, \lVert \nabla_g \psi \rVert_g^2}}, \qquad A \in [0, j_{0,1}),
```

by bisection, where $j_{0,1}$ is the first positive zero of $J_0$. The derivatives of $A$ are obtained with Newton steps of fixed slope carried out in the jet algebra: each step fixes one more order of the expansion. The profile $\Gamma$ is integrated term by term from its first 24 Fourier harmonics, whose coefficients are Bessel functions computed by Miller's backward recurrence.

**Half-integer frequency.** The phase $\psi_3$ satisfies $\psi_3 \circ T = \psi_3 + 1$ and therefore requires $N \in \mathbb{N} + \tfrac{1}{2}$ so that the corrugation is compatible with the identification; the three other phases satisfy $\psi_j \circ T = -\psi_j$ and accept any $N > 0$. The product $N \psi$ is reduced modulo one on its constant term only, which keeps double precision for $N$ of order $10^{10}$.

**Measurements.** We use the operator norm and sample the unit square along the low-discrepancy $R_2$ sequence. We report the largest and the mean $\lVert D \rVert$, the smallest eigenvalue of $D$ (strict shortness), the continuity across the identification on pairs of identified points, and the lengths of longitudinal, transverse and diagonal segments compared with those of their images, by stratified Monte Carlo integration.

Where the paper's objects live in the code:

| Paper | Source |
|---|---|
| Initial embedding $\phi_0$, Section 2.2 | `code/cpp/src/mobius.cpp` |
| Phases (19), weights (20) | `code/cpp/src/phase.cpp` |
| Profile (12)–(13) on a grid | `code/cpp/src/profile.cpp` |
| Corrugation (6) | `code/cpp/src/corrugation.cpp` |
| One iteration, Table 1, on a grid (CPU / GPU) | `code/cpp/src/stage.cpp` / `code/cu/stage_gpu_core.cu` |
| Pointwise stage with Taylor jets (Section 6.1) | `code/cu/jet.h`, `code/cu/stage_point.h` |
| Defect, seam and curve-length measurements | `code/cu/stage_jet.cu`, command `flatmobius_jet` (`code/cu/main_jet.cpp`) |
| Experiments of Section 6, Tables 2 to 5 | `code/cu/main_experiments.cpp`, command `flatmobius_experiments` |
| Figures 6, 7, 8 (software renderer) | `code/figures/` |
| All hyperparameters | `code/cpp/include/configuration.h` |

**Coordinates.** The code names the coordinates the other way round: its $u$ runs across the strip and its $v$ along the loop, with the identification $(u, v + 1) \sim (1 - u, v)$. Its $(u, v)$ is the $(v, u)$ of the paper. The figure scripts for Figures 3 and 5 use the coordinates of the paper.

The grid code (`code/cpp`, `code/cu/stage_gpu*`) is the reference against which the jets are tested; it cannot reach the frequencies of Section 6, since its stencil needs a grid.

## Repository structure

```text
FlatSquareMobius/
├── code/
│   ├── cpp/        # reference stage on a grid (Eigen) and its unit tests
│   ├── cu/         # CUDA: grid stage, pointwise jet stage (flatmobius_jet), experiments (flatmobius_experiments)
│   ├── figures/    # software renderer for Figures 6, 7, 8 (no OpenGL, no GPU)
│   ├── viewer/     # optional interactive OpenGL viewer (SDL2)
│   └── CMakeLists.txt
├── experiments/    # results of the experiments of Section 6 (JSON) and their analysis
├── figures/        # figures of the paper, web size
├── docs/           # Publication website
├── scripts/        # Reproduction of the paper, website generation tools
├── CITATION.cff
├── LICENSE
└── README.md
```

## Build and test

Requirements: a C++20 compiler, CMake ≥ 3.16, [Eigen](https://eigen.tuxfamily.org) ≥ 3.3 and zlib (PNG output of the figures). The CUDA targets also need the CUDA toolkit ≥ 12 and an NVIDIA GPU (tested with CUDA 13.1). Python 3 (standard library only; tested with 3.10) formats the tables and two of the figures.

```bash
sudo apt install build-essential cmake libeigen3-dev zlib1g-dev   # Debian / Ubuntu

cmake -S code -B build -DFLATMOBIUS_BUILD_CUDA=ON   # without CUDA: omit the option
cmake --build build -j
cd build && ctest --output-on-failure
```

If `nvcc` is not on the `PATH`, add `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`; to target a given GPU, add `-DCMAKE_CUDA_ARCHITECTURES=86` (the architecture of the installed GPU is detected by default with CMake ≥ 3.24). The build type is `Release` by default. The fully unrolled jet arithmetic is slow to compile: expect about 7 minutes for the CUDA build.

The 11 tests cover the initial band (strictly short, closed at the seam), the Jacobian, the phases, the weights, the profile, one corrugation and one stage on a grid, the CUDA grid stage against the CPU stage, and the jets (against the analytic map, against Richardson-extrapolated central differences, at the seam, and against the grid stage). The two CUDA tests are reported as _skipped_ when no GPU is available. The GPU is chosen with `CUDA_VISIBLE_DEVICES`, e.g. `CUDA_VISIBLE_DEVICES=1`.

## Reproduce the figures and the tables of the paper

One command regenerates them:

```bash
scripts/reproduce_paper.sh
```

It builds the code, renders the figures, reruns all the experiments of Section 6 (24 orders, 105 combinations of $N_1$, $r$ and $\delta$ for each of the two retained orders, final run on $2^{24}$ points), formats the tables and compares every value with the one printed in the paper. It takes about 15 minutes the first time (about 7 minutes for the CUDA build and 7 minutes for the experiments on one GPU) and about 10 minutes afterwards (`--no-build`). Without a GPU, `scripts/reproduce_paper.sh --figures-only` produces the figures only.

Everything is written to `results/paper/`:

| Paper | Output | Produced by |
|---|---|---|
| Figure 3, eigenvalues of $D_0$ | `figures/figure_03_defect_eigenvalues.svg` | `scripts/paper_figures.py` |
| Figure 5, level curves of the four phases | `figures/figure_05_phases.svg` | `scripts/paper_figures.py` |
| Figure 6, individual corrugations of $\phi_0$ | `figures/figure_06_psi0.png` … `psi3.png` | `flatmobius_figures --only phases` |
| Figure 7, the full strip | `figures/figure_07_full_strip.png` | `flatmobius_figures --only stage` |
| Figure 8, successive enlargements | `figures/figure_08_zoom_1.png` … `8.png`, `stage_zooms.json` | `flatmobius_figures --only stage` |
| Table 2, order of the corrugations | `tables/table_2.md`, `table_2.tex` | `flatmobius_experiments`, `scripts/paper_tables.py` |
| Table 3, frequencies and ratio | `tables/table_3.md`, `table_3.tex` | `flatmobius_experiments`, `scripts/paper_tables.py` |
| Table 4, influence of $\delta$ | `tables/table_4.md`, `table_4.tex` | `flatmobius_experiments`, `scripts/paper_tables.py` |
| Table 5, defect after each corrugation | `tables/table_5.md`, `table_5.tex` | `flatmobius_experiments`, `scripts/paper_tables.py` |
| Numbers quoted in Section 6 | `tables/quoted_numbers.md` | `flatmobius_experiments`, `test_stage_jet` |

Figures 1, 2 and 4 are illustrations or third-party images and are not produced here. The `.tex` tables use `booktabs`. The raw experiments (`exp1_geometry.json` to `exp4_final.json`) are written to `results/experiments/`; a reference copy and the analysis of the study are in `experiments/` (see `experiments/experiments_study.md`).

Figures 6, 7 and 8 are rendered with the visualization settings of `configuration.h` ($R = 0.08$, $L = 0.12$, $\delta = 0.03$, frequencies $400.5,\ 1.2 \cdot 10^5,\ 3.6 \cdot 10^7,\ 1.08 \cdot 10^{10}$), which differ from those of the experiments. `scripts/render_final_figures.sh` renders the same views with the settings of Table 5 into `results/final_3012/` and `results/final_0123/`.

The figures are rendered at $2400 \times 1800$ with a transparent background; `python3 scripts/build_site.py` writes the web-size copies of `figures/` and refreshes the gallery of the website.

### Numerical results

Table 5 of the paper, regenerated by the command above ($R = L = 0.1$, $\rho = 1$, $\delta = 0.015$, $r = 500$, order $3012$, $2^{24}$ points):

| Phase | $N$ | $\max\lVert D\rVert$ | Mean $\lVert D\rVert$ | $\min\lambda_{\min}(D)$ |
|---|---:|---:|---:|---:|
| Initial | — | 0.9900 | 0.9900 | 0.0871 |
| $\psi_3$ | $800.5$ | 0.9900 | 0.9900 | 0.0427 |
| $\psi_0$ | $4.0025 \cdot 10^{5}$ | 0.6753 | 0.6701 | 0.0099 |
| $\psi_1$ | $2.00125 \cdot 10^{8}$ | 0.3655 | 0.3502 | 0.0079 |
| $\psi_2$ | $1.000625 \cdot 10^{11}$ | 0.0241 | 0.0164 | 0.0058 |

The largest initial defect occurs across the strip, which explains why the first corrugation barely changes its norm. After the four corrugations, $\max_p \lVert G_1(p) - 0.985 I_2 \rVert = 0.00918$, so the smallest eigenvalue of the defect is $0.00582$: the defect remains positive definite at every sampled point. Increasing the sample size from $2^{22}$ to $2^{26}$ changes the smallest eigenvalue from $0.00588$ to $0.00582$ and the largest defect from $0.02406$ to $0.02411$. These estimates alone do not establish strict shortness on all of $M$.

On $4097$ pairs of identified points, the largest componentwise discrepancies after the four corrugations are $7.4 \cdot 10^{-17}$ for positions and $1.0 \cdot 10^{-7}$ for first derivatives. The largest relative error on the lengths of $33$ segments decreases from $90\%$ to $0.7531\%$; the measured shortenings range from $0.7524\%$ to $0.7531\%$, close to $1 - \sqrt{1 - \delta} \simeq 0.7528\%$ for the prescribed metric. On an NVIDIA RTX PRO 4000 Blackwell, the stage takes about 3 s and the curve lengths about 5 s.

### The experimental study

`flatmobius_experiments` runs, in about 7 minutes, the four experiments behind the choices of Section 6 and writes one JSON file for each:

| File | Question | Paper |
|---|---|---|
| `exp1_geometry.json` | why $R = L = 0.1$ | Section 2.2 |
| `exp2_order.json` | the 24 orders of the corrugations | Table 2 |
| `exp3_sweep.json` | first frequency, ratio and margin | Tables 3 and 4 |
| `exp4_final.json` | final runs on $2^{24}$ points, curve lengths | Table 5 |

```bash
build/cu/flatmobius_experiments --out results/experiments   # --quick: smoke test in a few seconds
```

The runs are deterministic: the same binary on the same GPU gives the same JSON. `experiments/` holds the files produced for the paper and `experiments/experiments_study.md` explains each test and its conclusions.

## Other experiments

`flatmobius_jet` applies the stage with any parameters. Its defaults are those of `code/cpp/include/configuration.h` (the visualization settings); the experiments of the paper pass their parameters explicitly.

```bash
build/cu/flatmobius_jet --band 0.1 0.1 --margin 0.015 --order 3 0 1 2 \
    --frequencies 800.5 400250 200125000 100062500000 \
    --samples 16777216 --curves 1048576 --json stage_final.json   # Table 5, curve lengths, JSON export
build/cu/flatmobius_jet                                         # defaults of configuration.h
build/cu/flatmobius_jet --grid 2048 2048 --window 0.35 0.45 0.70 0.80   # grid over a window
scripts/run_experiments.sh                                      # all the experiments of Section 6
```

| Option | Meaning |
|---|---|
| `--rho R` | fraction of the defect corrected by the stage ($1$ = all of it) |
| `--margin DELTA` | the stage corrects $D_0 - \delta I_2$; $\delta$ must stay below the smallest eigenvalue of $D_0$ ($0.087$ for $R = L = 0.1$) |
| `--frequencies N0 N1 N2 N3` | frequency of each corrugation, in the order they are applied; the first (`ψ3`) must be a half-integer |
| `--order J0 J1 J2 J3` | phase applied by each corrugation (default `3 0 1 2`) |
| `--band L R` | width and radius of the initial band (default `0.12 0.08`) |
| `--s S` | slope of the three oblique phases (default `0.25`) |
| `--samples COUNT` | number of low-discrepancy points |
| `--curves M` | measure curve families with `M` Monte Carlo strata per curve |
| `--json PATH` | write parameters and results |

The figures also have their own options:

```bash
build/figures/flatmobius_figures out/ --only stage    # initial | phases | stage | ply
```

`--only ply` writes light binary PLY meshes of the full strip and of the eight enlargements (colours, normals, coloured outlines) for a web viewer. Image size, zoom centre, zoom factor and mesh resolution are in the `figures` namespace of `configuration.h`.

## Paper

**A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip** 
Pierre Guilbert, 2026.

DOI: [10.5281/zenodo.25292862](https://doi.org/10.5281/zenodo.25292862)

Publication website:

- [Abstract and citation](https://pierreguilbertf.github.io/FlatSquareMobius/papers/flat-square-mobius/)
- [Searchable PDF](https://pierreguilbertf.github.io/FlatSquareMobius/papers/flat-square-mobius/paper.pdf)
- [Figure gallery](https://pierreguilbertf.github.io/FlatSquareMobius/papers/flat-square-mobius/gallery.html)
- [Author ORCID](https://orcid.org/0009-0002-1582-4435)

## Figures

Unless otherwise stated, the original figures in this repository were created by **Pierre Guilbert** and are released under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

You may reuse, redistribute, and adapt them with appropriate attribution.

Suggested attribution for an unchanged figure:

> Figure reproduced from Guilbert, P. (2026). A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip. Zenodo. https://doi.org/10.5281/zenodo.25292862. CC BY 4.0.

For an adapted figure, replace **“reproduced”** with **“adapted”**. The Hévéa images in Figure 1 retain the licenses stated in the paper.

## Citation

If you use the code, figures, or numerical experiments from this repository, please cite the associated paper:

> Guilbert, P. (2026). A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip. Zenodo. https://doi.org/10.5281/zenodo.25292862

```bibtex
@misc{Guilbert2026FlatSquareMobius,
  author    = {Guilbert, Pierre},
  title     = "{A Four-Phase Construction of a $C^1$ Isometric Embedding of the Flat Square M{\"o}bius Strip}",
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25292862},
  url       = {https://doi.org/10.5281/zenodo.25292862}
}
```

A `CITATION.cff` file is also provided for GitHub's **Cite this repository** feature.

## License

- **Source code:** MIT License
- **Figures and graphical material:** CC BY 4.0

See `LICENSE` and the license notice in the `figures/` directory.

## Author

**Pierre Guilbert** 
Independent researcher
