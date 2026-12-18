# Experimental study: geometry, wave order, margin and frequency ratio

All numbers in this note are produced by one program, `flatmobius_experiments`
(`code/cu/main_experiments.cpp`), and exported to four JSON files in this
directory:

| file | question |
|---|---|
| `exp1_geometry.json` | Why $L=0.12$, $R=0.08$ rather than $L=R=0.1$? |
| `exp2_order.json` | Why apply $\psi_3$ first (order `3012`) rather than last (order `0123`)? |
| `exp3_sweep.json` | How do the margin $\delta$, the first frequency $N_1$ and the ratio $r$ act on the final defect and on strict shortness? |
| `exp4_final.json` | Final runs with the best settings found, for both orders. |

Reproduction (GPU 1, about 7 minutes on an RTX PRO 4000 Blackwell):

```bash
cmake -S code -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target flatmobius_experiments -j
./build/cu/flatmobius_experiments --out experiments
```

`--quick` runs a reduced version in a few seconds (smoke test only). The runs are
deterministic: the same binary on the same GPU gives the same JSON (up to the
`seconds` fields).

## 1. What is measured

One corrugation stage of the paper (4 waves, $\rho=1$, phase slope $s=1/4$),
evaluated pointwise with Taylor jets on the GPU. For a stage with margin
$\delta$ the target is a final defect $D_4\approx\delta I$, where
$D=I-G$ and $G$ is the pulled-back metric. We report

- `sup_defect`: the supremum over the samples of $\|D_4\|_{op}$;
- `min_eig_defect`: the smallest eigenvalue of $D_4$ over the samples. The
  stage is **strictly short** at a sample if it is positive;
- `target_error` $=\sup-\delta$: how far the stage is from the ideal $\delta I$;
- `seam_position_error`, `seam_derivative_error`: the identification
  $(u,v)\sim(u+1,1-v)$ checked on 4097 pairs;
- for the final runs, the lengths of 33 curves (stratified Monte Carlo, $2^{20}$
  strata per curve).

The waves have frequencies $N_1,\ N_1r,\ N_1r^2,\ N_1r^3$ in order of
application. The wave carrying $\psi_3$ takes the nearest half-integer
($\lfloor f\rfloor+\tfrac12$), as the construction requires.

**Feasible** (used to select "best" settings) means: the run is accepted and
`min_eig_defect` $\ge 0.003$. The safety $0.003$ is about ten times the drift of
the minimum eigenvalue observed when the number of samples goes from $2^{22}$
to $2^{26}$ ($\approx 3\cdot 10^{-4}$). The sweep uses $2^{22}$ samples (R2
low-discrepancy sequence); the final runs use $2^{24}$ and are re-verified with
$2^{26}$.

Reading the JSON: every run is an object with `geometry`, `order`, `delta`,
`first_frequency`, `ratio`, `frequencies`, `sup_defect`, `mean_defect`,
`min_eig_defect`, `target_error`, `seam_*`, `feasible`. A rejected run has
`ok=false` and an `error` string.

The two geometries are

- **A**: $L=0.1$, $R=0.1$;
- **B**: $L=0.12$, $R=0.08$ (the current default in `configuration.h`).

## 2. Experiment 1: geometry (`exp1_geometry.json`)

### 2.1 Initial band

| | A ($L=R=0.1$) | B ($L=0.12$, $R=0.08$) |
|---|---|---|
| clearance $R-L/2$ | **0.05** | 0.02 |
| outer length $2\pi(R+L/2)$ | **0.942** | 0.880 |
| $A_{\min}=\min\lambda_{\min}(D_0)$ | 0.0871 | **0.1907** |
| $C=\max\lambda_{\max}(D_0)$ | 0.99 | 0.9856 |
| largest admissible margin ($\delta<A_{\min}$) | 0.0871 | **0.1907** |
| largest $s$ with positive weights, $\delta=0$ | 0.419 | **0.622** |
| largest $s$ with positive weights, $\delta=0.03$ | 0.345 | **0.580** |

Both bands are embedded and strictly short ($D_0>0$). B is much farther from the
boundary of "short": its smallest defect eigenvalue is 2.2 times larger. This is
paid with a smaller clearance and a shorter outer boundary.

### 2.2 Same stage on both geometries

Paper schedule ($N_1=400.5$, $r=300$, order `3012`, $\delta=0.03$, $2^{24}$ samples):

| geometry | sup defect | min eig |
|---|---|---|
| A | 0.04489 | 0.01488 |
| B | 0.04563 | 0.01415 |

Over the 105 grid points $(\delta,N_1,r)$ of experiment 3, at identical settings:

| order | feasible both | feasible only A | feasible only B | B lower sup (of both feasible) | mean $\sup_B/\sup_A$ |
|---|---|---|---|---|---|
| `3012` | 57 | 3 | 0 | 5 / 57 (best ratio 0.994) | 1.026 |
| `0123` | 47 | 1 | 0 | 0 / 47 | 1.005 |

Best feasible run of the sweep: A reaches $\sup=0.02406$, B reaches $0.02431$.

**Conclusion.** For the settings of this study the numerical result does **not**
favour B: A is slightly better (about 2.6 % on average) and feasible at three
more points. The two geometries behave alike because the stage is limited by
the quantity $\sup-\delta$, which depends on the frequencies and the order, not
on the initial band (section 4).

### 2.3 What B buys: room for the weights (`slack_scan_paper_schedule_order_3012`)

The weights of the stage must stay positive, which needs
$s^2<2(A_{\min}-\delta)/(C-\delta)$ and $\delta<A_{\min}$. The scan below runs the
paper schedule for $s\in\{0.25,\dots,0.65\}$ and $\delta\in\{0.03,\dots,0.15\}$.
Cell = geometry A / geometry B; "ok" means accepted and strictly short, "rejected"
means the program refuses the stage (a sample leaves the admissible region).

| $s$ \ $\delta$ | 0.03 | 0.06 | 0.09 | 0.12 | 0.15 |
|---|---|---|---|---|---|
| 0.25 | ok / ok | rejected / ok | rejected / ok | rejected / ok | rejected / ok |
| 0.35 | rejected / ok | rejected / ok | rejected / ok | rejected / ok | rejected / rejected |
| 0.45 | rejected / ok | rejected / ok | rejected / ok | rejected / rejected | rejected / rejected |
| 0.55 | rejected / ok | rejected / rejected | rejected / rejected | rejected / rejected | rejected / rejected |
| 0.65 | rejected / rejected | rejected / rejected | rejected / rejected | rejected / rejected | rejected / rejected |

The accepted region of the program coincides with the analytic condition in all
50 cells (`analytic_weights_positive` in the JSON). Geometry A only works for
$(s,\delta)=(0.25,0.03)$ out of the 25 pairs; B works for 13 of them
and carries $\delta$ up to 0.15 (final defect $\approx\delta$: sup $0.1635$).

**Conclusion.** The change of geometry is a **robustness** choice, not a
precision gain: A leaves a window of $\delta<0.087$ and, at $\delta=0.03$, $s<0.345$; B a window
of $\delta<0.19$ and, at $\delta=0.03$, $s<0.58$. It matters if one wants larger margins, a steeper
phase, or several stages in a row (each stage consumes slack). For the
single-stage numbers of this note A is as good or better. If the report
presents B, the honest statement is: "B was chosen for the room it leaves to
the weights, at no cost in precision for this stage beyond about 3 %, and at the
price of a clearance of 0.02 instead of 0.05".

## 3. Experiment 2: order of the waves (`exp2_order.json`)

### 3.1 All 24 permutations

Settings: $\delta=0.03$, $N_1=400.5$, $r=300$, $2^{22}$ samples. Sup defect and
minimum eigenvalue (geometry A; geometry B gives the same pattern):

| rank | order | sup | min eig |
|---|---|---|---|
| 1 | `3102` | 0.04482 | 0.0150 |
| 2 | `3012` (paper) | 0.04490 | 0.0151 |
| 3 | `3210` | 0.04528 | 0.0146 |
| ... | ... | ... | ... |
| 18 | `1230` | 0.04697 | 0.0131 |
| 19 | `2013` | 0.05091 | 0.0086 |
| 20 | `1023` | 0.05092 | 0.0088 |
| 21 | `1203` | 0.05121 | 0.0085 |
| 22 | **`0123`** | 0.05122 | 0.0086 |
| 23 | `0213` | 0.05127 | 0.0087 |
| 24 | `2103` | 0.05149 | 0.0083 |

The ranking splits into two blocks of 18 and 6. The 6 worst orders are exactly
those where $\psi_3$ is applied **last**; their sup is about 13 % larger and their
minimum eigenvalue about 40 % smaller. Within the first block the differences
(0.0448 to 0.0470) are small. `3102` is 0.2 % better than `3012`, which is
below what we can resolve, so we keep `3012` (the order of the paper).

### 3.2 `3012` against `0123` over the 105-point grid

| geometry | feasible both | only `3012` | only `0123` | `0123` lower sup | mean $\sup_{0123}/\sup_{3012}$ | range |
|---|---|---|---|---|---|---|
| A | 48 | 12 | 0 | 5 / 48 | 1.087 | 0.959 to 1.163 |
| B | 45 | 12 | 2 | 8 / 45 | 1.068 | 0.909 to 1.168 |

`3012` is feasible at 60 of the 105 points against 48 for `0123` (geometry A).
`0123` wins on sup at a handful of points, all with the **lowest first
frequency** $N_1=200.5$ and a large ratio ($r=500$ for A; $r=400$ or $500$ for B),
with gains of 2 to 9 %. This is the regime where `3012` applies its slowest wave
($N_1=200.5$) to $\psi_3$: the first wave then limits the residual (the `3012`
row $N_1=200.5$ of section 4 stagnates near 0.045 whereas $N_1\ge400$ continues
to improve with $r$). With $N_1\ge400.5$ `3012` wins everywhere.

### 3.3 A clean law for the residual

At fixed $\delta=0.03$, geometry A, $N_1=800.5$, the quantity $\sup-\delta$ times the
ratio $r$ is almost constant:

| $r$ | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| $r(\sup-\delta)$, `3012` | 4.39 | 4.42 | 4.44 | 4.44 | 4.45 |
| $r(\sup-\delta)$, `0123` | 6.30 | 6.38 | 6.36 | 6.36 | 6.35 |

So empirically $\sup-\delta\approx c/r$ with $c\approx4.4$ for `3012` and
$c\approx6.35$ for `0123`: putting $\psi_3$ first leaves a residual 1.43 times
smaller for the same frequencies. This is a fit of measured data, not a proven
estimate.

**Conclusion.** Applying $\psi_3$ first is better. It reduces the residual by a
factor 1.43 and lets the margin go lower, which is the origin of the gain
quantified in section 5. The measured price is the seam derivative error:
$10^{-7}$ for `3012` against $2\cdot10^{-10}$ for `0123` (both are far below
$\delta$, and the position error is $<10^{-15}$ in all 420 runs).

## 4. Experiment 3: margin $\delta$, first frequency $N_1$, ratio $r$ (`exp3_sweep.json`)

Grid: $\delta\in\{0.01,0.015,0.02,0.025,0.03,0.04,0.05\}$, $N_1\in\{200.5,400.5,800.5\}$,
$r\in\{100,200,300,400,500\}$, both geometries and both orders: 420 runs, none rejected.
Seam position error $\le1.1\cdot10^{-16}$; seam derivative error between
$1.3\cdot10^{-11}$ and $1.04\cdot10^{-7}$.

Sup defect against $\delta$ (geometry A, order `3012`; `*` = not strictly short with the safety):

| $N_1$, $r$ | 0.01 | 0.015 | 0.02 | 0.025 | 0.03 | 0.04 | 0.05 |
|---|---|---|---|---|---|---|---|
| 200.5, 100 | 0.0548* | 0.0596* | 0.0643* | 0.0691* | 0.0739* | 0.0834* | 0.0929 |
| 400.5, 300 | 0.0252* | 0.0301* | 0.0351 | 0.0400 | 0.0449 | 0.0547 | 0.0646 |
| 800.5, 500 | 0.0191* | **0.0241** | 0.0290 | 0.0340 | 0.0389 | 0.0488 | 0.0587 |

Same for order `0123`:

| $N_1$, $r$ | 0.01 | 0.015 | 0.02 | 0.025 | 0.03 | 0.04 | 0.05 |
|---|---|---|---|---|---|---|---|
| 200.5, 100 | 0.0743* | 0.0789* | 0.0836* | 0.0882* | 0.0929* | 0.1022* | 0.1115* |
| 400.5, 300 | 0.0317* | 0.0366* | 0.0414* | 0.0463 | 0.0512 | 0.0610 | 0.0708 |
| 800.5, 500 | 0.0230* | 0.0280* | **0.0329** | 0.0378 | 0.0427 | 0.0526 | 0.0625 |

Smallest feasible $\delta$ (geometry A):

| $N_1$ | $r=100$ | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| any, `3012` | 0.05 | 0.03 | 0.02 (0.025 at $N_1=200.5$) | 0.015 (0.02 at $N_1=200.5$) | 0.015 (0.02 at $N_1=200.5$) |
| any, `0123` | none | 0.04 | 0.025 | 0.02 | 0.02 |

Effect of each parameter ($\delta=0.03$, geometry A, sup defect):

| $N_1$ | $r=100$ | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| 200.5 | 0.0739 | 0.0526 | 0.0472 | 0.0456 | 0.0446 |
| 400.5 | 0.0738 | 0.0521 | 0.0449 | 0.0413 | 0.0394 |
| 800.5 | 0.0739 | 0.0521 | 0.0448 | 0.0411 | 0.0389 |

**Conclusions.**

1. **The margin trades precision against shortness.** The sup follows $\sup\approx\delta+\varepsilon$
   with $\varepsilon$ set by $r$ and the order (section 3.3). Lowering $\delta$ lowers the
   sup one for one, but the smallest eigenvalue is about $\delta-\varepsilon$, so it
   goes negative once $\delta\lesssim\varepsilon$ (the surface would stop being short, and the
   next stage could not start). For the paper schedule ($r=300$) the limit is
   $\delta\approx0.02$. This is the behaviour "$\delta$ improves precision at the
   risk of being short".
2. **The ratio $r$ is the main lever**: $\varepsilon\propto1/r$, so at $N_1=400.5$ going from
   $r=300$ to $r=500$ lets $\delta$ go from 0.02 down to 0.015 and the sup from 0.0351 to 0.0245.
3. **The first frequency matters little** once it is at least 400: going from
   400.5 to 800.5 changes the sup by 0.0001 to 0.0005. Below that ($N_1=200.5$)
   the first wave is too slow and the sup is larger.
4. **Geometry is almost irrelevant** (section 2).
5. **The optimum is on the edge of the grid.** The best points have $N_1=800.5$ and $r=500$,
   the largest values tested; $\delta$ itself is bracketed ($\delta=0.01$ fails at
   $r=500$). Larger $r$ would still lower the sup, but the highest frequency is
   already $N_1r^3\approx10^{11}$ and the seam derivative error has grown from
   $10^{-8}$ (paper schedule, $10^{10}$) to $10^{-7}$. We did not test beyond.

## 5. Experiment 4: final runs (`exp4_final.json`)

Selection rule: smallest sup defect over the sweep among feasible runs, per order.
Both selected runs are geometry A, $N_1=800.5$, $r=500$, so frequencies
$800.5,\ 4.0025\cdot10^5,\ 2.00125\cdot10^8,\ 1.000625\cdot10^{11}$ (in the order of
application; $\psi_3$ uses the half-integer rounding of the wave it is attached to).
`3012`: $\delta=0.015$. `0123`: $\delta=0.02$. Each setting is run for both orders
($2^{24}$ samples, verification at $2^{26}$ samples, 33 curve lengths).

| run | $\delta$ | sup ($2^{24}$) | mean | min eig ($2^{24}$) | sup ($2^{26}$) | min eig ($2^{26}$) | worst curve length error | floor $1-\sqrt{1-\delta}$ |
|---|---|---|---|---|---|---|---|---|
| best of `3012`, order `3012` | 0.015 | **0.02410** | 0.01643 | 0.00582 | 0.02411 | 0.00582 | 0.00753 | 0.00753 |
| best of `3012`, order `0123` | 0.015 | 0.02805 | 0.01646 | 0.00191 | 0.02812 | 0.00180 | 0.00755 | 0.00753 |
| best of `0123`, order `0123` | 0.02 | 0.03298 | 0.02146 | 0.00698 | 0.03305 | 0.00687 | 0.01007 | 0.01005 |
| best of `0123`, order `3012` | 0.02 | 0.02905 | 0.02142 | 0.01087 | 0.02906 | 0.01087 | 0.01005 | 0.01005 |

All four runs are strictly short at every one of the $2^{26}$ samples. The curve
lengths over the 33 curves (the 17 curves of the axis families have target 1, the
diagonals target $\sqrt2$) reach the floor $1-\sqrt{1-\delta}$ to within $3\cdot10^{-5}$, for instance $0.99247$ for the best `3012` run
(target 1).

Comparison with the paper schedule ($\delta=0.03$, $N_1=400.5$, $r=300$, `3012`, geometry A):
sup $0.0449\to0.0241$ (factor 1.86), length error floor $0.0151\to0.0075$.

**Conclusions.**

- With the best settings of each order, `3012` ends at sup 0.0241 and `0123` at 0.0330:
  $\psi_3$ first is **27 % lower** in sup (0.0241 against 0.0330) and its floor on the
  curve lengths is 25 % lower (0.0075 against 0.0100).
- At the *same* settings, `0123` at $\delta=0.015$ keeps a minimum eigenvalue of only
  0.0018 to 0.0019 (still positive, but below our safety), whereas `3012`
  has 0.0058. This is why the best `0123` margin is 0.02 and not 0.015.
- `3012` at the `0123` settings ($\delta=0.02$) is also better than `0123` there
  (sup 0.0290 against 0.0330, min eig 0.0109 against 0.0070), so the advantage of
  `3012` does not depend on the margin.
- The best settings sit on the edge of the frequency grid, see section 4.

## 6. Limits of this study

- The sup and the minimum eigenvalue are pointwise measures over a low-discrepancy sample. They are not a proof of strict shortness: a certified bound needs a separate argument. The safety $0.003$ and the verification at $2^{26}$ samples are
  only guards against sampling noise.
- The feasibility criterion and the selected "best" settings depend on the safety $0.003$.
- Only $s=1/4$ is used in the sweep, with $\rho=1$.
- The geometry comparison (section 2.2) is made at $s=1/4$, where both bands are valid. The slack scan (section 2.3) is the only place where $s$ and larger $\delta$ vary, and it is run at the paper schedule with $2^{22}$ samples.
- Only geometry A is run in the final experiment, since it is the best on the grid. The best B runs are in `exp1_geometry.json` (`best_feasible`): sup 0.02431 for `3012`.

## 7. Figures of the final runs

`scripts/render_final_figures.sh [build_dir]` renders, with
`flatmobius_figures`, the full view and the nested zooms of the two final runs
(geometry A, $N_1=800.5$, $r=500$), each with its own best margin:

| directory | order | $\delta$ |
|---|---|---|
| `results/final_3012/` | `3012` | 0.015 |
| `results/final_0123/` | `0123` | 0.02 |

Each directory holds `initial.png`, `stage.png`, `stage_zoom_01.png` to
`stage_zoom_09.png`, the light PLY meshes in `ply/` and `stage_zooms.json`, which maps
each zoom level to its figure names, its parameter window and, for each of the four
waves (phase, frequency), its status at that level: `corrugation` (drawn, with at
least `corrugation_min_ripples` = 3 ripples across the square: the corrugation seen),
`bend` (drawn, fewer ripples: it only bends the surface), or `too_fine` (below the
pixel threshold, left out). `flatmobius_figures` now
accepts `--width --radius --margin --order --first-frequency --ratio
--frequencies --last-ripples`, which override `configuration.h`.

Two remarks on reading the images:

- With a ratio of 500 and zooms by a factor 12, the last wave shows 107 ripples on
  zoom 8 and 9 on zoom 9; the default threshold (10 ripples) would skip it, so the
  figures are rendered with `--last-ripples 5`. Zoom 9 is the one that shows the
  fourth wave.
- In the full view, `3012` shows the fine stripes of $\psi_3$ (800 ripples along the
  loop, aliased on screen), while `0123` starts with a wave of the same frequency
  across the strip and looks smooth at that scale. This reflects the order, not a
  difference of precision.
