# A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip

Code, numerical experiments, and reusable figures accompanying the paper

**Pierre Guilbert — _A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip_ (2026).**

This repository contains the C++ and CUDA source code, the tests, and the material used to produce the numerical experiments, the figures and the tables of the paper.

<p align="center">
  <img src="figures/figure_08_full_strip.png" alt="The full strip after four corrugations" width="48%">
  <img src="figures/figure_09_zoom_8.png" alt="Eighth enlargement, where the folds of the last corrugation appear" width="48%">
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
- in a numerical experiment, four successive corrugations reduce the maximum metric defect observed over $2^{24}$ points from $0.9856$ to $0.0456$.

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

The repository concentrates on the numerical experiment of Section 6: one complete iteration ($\rho = 1$) with $R = 0.08$, $L = 0.12$, $s = 1/4$, which prescribes the metric $(1 - \delta) I_2$ by applying the decomposition to $D_0 - \delta I_2$. The four amplitudes are computed on $\phi_0$ and the corrugations are applied in the order $\psi_3, \psi_0, \psi_1, \psi_2$, with frequencies $400.5,\ 1.2 \cdot 10^5,\ 3.6 \cdot 10^7,\ 1.08 \cdot 10^{10}$ and $\delta = 0.03$.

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
| Figures 7, 8, 9 (software renderer) | `code/figures/` |
| All hyperparameters | `code/cpp/include/configuration.h` |

**Coordinates.** The code names the coordinates the other way round: its $u$ runs across the strip and its $v$ along the loop, with the identification $(u, v + 1) \sim (1 - u, v)$. Its $(u, v)$ is the $(v, u)$ of the paper. The figure scripts for Figures 3 and 6 use the coordinates of the paper.

The grid code (`code/cpp`, `code/cu/stage_gpu*`) is the reference against which the jets are tested; it cannot reach the frequencies of Section 6, since its stencil needs a grid.

## Repository structure

```text
FlatSquareMobius/
├── code/
│   ├── cpp/        # reference stage on a grid (Eigen) and its unit tests
│   ├── cu/         # CUDA: grid stage, and the pointwise jet stage (flatmobius_jet)
│   ├── figures/    # software renderer for Figures 7, 8, 9 (no OpenGL, no GPU)
│   ├── viewer/     # optional interactive OpenGL viewer (SDL2)
│   └── CMakeLists.txt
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

It builds the code, renders the figures, runs the experiments, formats the tables and compares every value with the one printed in the paper. It takes about 10 minutes the first time (mostly the CUDA build) and about 2 minutes afterwards (`--no-build`). Without a GPU, `scripts/reproduce_paper.sh --figures-only` produces the figures only.

Everything is written to `results/paper/`:

| Paper | Output | Produced by |
|---|---|---|
| Figure 3, eigenvalues of $D_0$ | `figures/figure_03_defect_eigenvalues.svg` | `scripts/paper_figures.py` |
| Figure 6, level curves of the four phases | `figures/figure_06_phases.svg` | `scripts/paper_figures.py` |
| Figure 7, individual corrugations of $\phi_0$ | `figures/figure_07_psi0.png` … `psi3.png` | `flatmobius_figures --only phases` |
| Figure 8, the full strip | `figures/figure_08_full_strip.png` | `flatmobius_figures --only stage` |
| Figure 9, successive enlargements | `figures/figure_09_zoom_1.png` … `8.png` | `flatmobius_figures --only stage` |
| Table 2, influence of the frequencies | `tables/table_2.md`, `table_2.tex` | `flatmobius_jet`, `scripts/paper_tables.py` |
| Table 3, defect after each corrugation | `tables/table_3.md`, `table_3.tex` | `flatmobius_jet`, `scripts/paper_tables.py` |
| Numbers quoted in Section 6.3 | `tables/quoted_numbers.md` | `flatmobius_jet`, `test_stage_jet` |

Figures 1, 2, 4 and 5 are illustrations or third-party images and are not produced here. The `.tex` tables use `booktabs`. The reproduction script writes the raw experiments (JSON with every step and every curve, CSV of the sweep) to `results/experiments/`.

The figures are rendered at $2400 \times 1800$ with a transparent background; `python3 scripts/build_site.py` writes the web-size copies of `figures/` and refreshes the gallery of the website.

### Numerical results

Table 3 of the paper, regenerated by the command above ($\rho = 1$, $\delta = 0.03$, $2^{24}$ points):

| Phase | $N$ | $\max\lVert D\rVert$ | Mean $\lVert D\rVert$ | $\min\lambda_{\min}(D)$ |
|---|---:|---:|---:|---:|
| Initial | — | 0.9856 | 0.9856 | 0.1907 |
| $\psi_3$ | $400.5$ | 0.9856 | 0.9856 | 0.0535 |
| $\psi_0$ | $1.2 \cdot 10^{5}$ | 0.6777 | 0.6721 | 0.0197 |
| $\psi_1$ | $3.6 \cdot 10^{7}$ | 0.3771 | 0.3585 | 0.0158 |
| $\psi_2$ | $1.08 \cdot 10^{10}$ | 0.0456 | 0.0325 | 0.0141 |

The largest initial defect occurs across the strip, which explains why the first corrugation barely changes its norm. The defect remains positive definite at every sampled point after each corrugation. Increasing the sample size from $2^{22}$ to $2^{26}$ changes the mean final defect from $0.0325090$ to $0.0325081$; the observed maximum increases from $0.04547$ to $0.04578$, while the smallest observed eigenvalue decreases from $0.01445$ to $0.01412$. These estimates alone do not establish strict shortness on all of $M$.

On $4097$ pairs of identified points, the largest componentwise discrepancies after the four corrugations are $6.2 \cdot 10^{-17}$ for positions and $1.3 \cdot 10^{-8}$ for first derivatives. The largest relative error on the lengths of $33$ segments decreases from $88\%$ to $1.512\%$, close to $1 - \sqrt{1 - \delta} \simeq 1.511\%$ for the prescribed metric. On an NVIDIA RTX PRO 4500 Blackwell, the stage takes about 4 s and the curve lengths about 8 s.

## Other experiments

`flatmobius_jet` applies the stage with any parameters. Its defaults are those of `code/cpp/include/configuration.h`.

```bash
build/cu/flatmobius_jet                                         # selected stage of the paper
build/cu/flatmobius_jet --curves 1048576 --json stage.json      # + curve lengths, JSON export
build/cu/flatmobius_jet --rho 1 --margin 0.04 \
    --frequencies 200.5 4e4 8e6 1.6e9 --samples 4194304
build/cu/flatmobius_jet --grid 2048 2048 --window 0.35 0.45 0.70 0.80   # grid over a window
scripts/run_experiments.sh                                      # all runs of results/experiments/
```

| Option | Meaning |
|---|---|
| `--rho R` | fraction of the defect corrected by the stage ($1$ = all of it) |
| `--margin DELTA` | the stage corrects $D_0 - \delta I_2$; $\delta$ must stay below the smallest eigenvalue of $D_0$ ($0.19$ here) |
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
  title     = {{A Four-Phase Construction of a $C^1$ Isometric Embedding of the Flat Square M{\"o}bius Strip}},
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
