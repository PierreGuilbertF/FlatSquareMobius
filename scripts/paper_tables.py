#!/usr/bin/env python3
"""Tables 2 to 5 of the paper and the numbers quoted in Section 6 (standard library only).

    python3 scripts/paper_tables.py [EXPERIMENTS_DIR] [OUTPUT_DIR] [--strict]

EXPERIMENTS_DIR  output of scripts/run_experiments.sh   (default: results/experiments)
OUTPUT_DIR       where the tables are written           (default: results/paper/tables)

Reads exp2_order.json, exp3_sweep.json and exp4_final.json (and verification.txt if
present). Writes table_{2,3,4,5}.{md,tex} and quoted_numbers.md. Every value is compared
with the one printed in the paper; --strict turns a mismatch into an error.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = "A"  # R = L = 0.1, the band of the numerical experiments
SAFETY = 0.003  # smallest eigenvalue required of a retained run

# Values printed in the paper.
PAPER_TABLE_2 = [  # rank, order, max, min
    (1, "3102", 0.04482, 0.01499), (2, "3012", 0.04490, 0.01508), (18, "1230", 0.04697, 0.01308),
    (19, "2013", 0.05091, 0.00857), (22, "0123", 0.05122, 0.00857), (24, "2103", 0.05149, 0.00826)]
PAPER_TABLE_3 = {  # (order, N1) -> errors for r = 100 ... 500
    ("3012", 200.5): (0.0453, 0.0228, 0.0174, 0.0158, 0.0147),
    ("3012", 400.5): (0.0450, 0.0224, 0.0149, 0.0113, 0.0095),
    ("3012", 800.5): (0.0451, 0.0225, 0.0150, 0.0112, 0.0090),
    ("0123", 800.5): (0.0649, 0.0324, 0.0213, 0.0161, 0.0127)}
PAPER_TABLE_4 = {  # delta -> (max 3012, min 3012, max 0123, min 0123)
    0.010: (0.0191, 0.0008, 0.0230, -0.0030), 0.015: (0.0241, 0.0059, 0.0280, 0.0020),
    0.020: (0.0290, 0.0109, 0.0329, 0.0071), 0.025: (0.0340, 0.0160, 0.0378, 0.0122),
    0.030: (0.0389, 0.0210, 0.0427, 0.0173), 0.040: (0.0488, 0.0311, 0.0526, 0.0274),
    0.050: (0.0587, 0.0412, 0.0625, 0.0375)}
PAPER_TABLE_5 = [  # label, N, max, mean, min
    ("Initial", None, 0.9900, 0.9900, 0.0871), ("ψ3", 800.5, 0.9900, 0.9900, 0.0427),
    ("ψ0", 400250, 0.6753, 0.6701, 0.0099), ("ψ1", 200125000, 0.3655, 0.3502, 0.0079),
    ("ψ2", 100062500000, 0.0241, 0.0164, 0.0058)]
RATIOS = (100, 200, 300, 400, 500)

mismatches = []


def check(name, value, expected, decimals=4):
    ok = round(value, decimals) == round(expected, decimals)
    if not ok:
        mismatches.append(f"{name}: computed {value:.{decimals + 2}f}, paper {expected:.{decimals}f}")
    return "✓" if ok else "✗"


def signed(x, d=4):
    return f"{x:.{d}f}".replace("-", "−")


def tex_number(x, d=4):
    return f"${x:.{d}f}$"


def tex_frequency(n):
    if n is None:
        return "---"
    if n < 1e6:
        return f"${n:,.10g}$".replace(",", r"\,")
    return f"${n:,.0f}$".replace(",", r"\,")


def frequency_md(n):
    if n is None:
        return "—"
    return f"{n:,.10g}".replace(",", " ") if n < 1e6 else f"{n:,.0f}".replace(",", " ")


def load(experiments, name):
    return json.loads((experiments / name).read_text())


def run_of(runs, order, first_frequency, ratio, delta):
    found = [r for r in runs if r["geometry"].startswith(GEOMETRY) and r["order"] == order
             and abs(r["first_frequency"] - first_frequency) < 1e-9 and r["ratio"] == ratio
             and abs(r["delta"] - delta) < 1e-9]
    assert len(found) == 1, f"sweep run {order} {first_frequency} {ratio} {delta}: {len(found)} found"
    return found[0]


def write(out, name, caption, md, tex):
    (out / f"{name}.md").write_text(f"{caption}\n\n" + "\n".join(md) + "\n\n✓ = identical to the value printed in the paper.\n")
    (out / f"{name}.tex").write_text("% requires booktabs\n" + "\n".join(tex) + "\n")


def table_2(experiments, out):
    ranking = next(g for g in load(experiments, "exp2_order.json")["all_orders_ranking"]
                   if g["geometry"].startswith(GEOMETRY))["by_increasing_sup_defect"]
    md = ["| Rank | Order | $\\max\\lVert D_1\\rVert$ | $\\min\\lambda_{\\min}(D_1)$ |", "|---:|---|---:|---:|"]
    tex = [r"\begin{tabular}{rlrr}", r"\toprule", r"Rank & Order & $\max\lVert D_1\rVert$ & $\min\lambda_{\min}(D_1)$ \\", r"\midrule"]
    for rank, order, high, low in PAPER_TABLE_2:
        run = ranking[rank - 1]
        assert run["rank"] == rank
        name = f"Table 2, rank {rank}"
        if run["order"] != order:
            mismatches.append(f"{name}: order {run['order']}, paper {order}")
        marks = (check(name + " max", run["sup_defect"], high, 5), check(name + " min", run["min_eig_defect"], low, 5))
        md.append(f"| {rank} | `{run['order']}` | {run['sup_defect']:.5f} {marks[0]} | {run['min_eig_defect']:.5f} {marks[1]} |")
        tex.append(f"{rank} & {run['order']} & {run['sup_defect']:.5f} & {run['min_eig_defect']:.5f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write(out, "table_2", "Table 2. Extrema of the final defect on $2^{22}$ points for selected permutations "
          "($\\delta=0.03$, $N_1=400.5$, $r=300$, $R=L=0.1$).", md, tex)
    return ranking


def table_3(experiments, out):
    runs = load(experiments, "exp3_sweep.json")["runs"]
    md = ["| Order | $N_1$ | " + " | ".join(f"$r={r}$" for r in RATIOS) + " |", "|---|---:|" + "---:|" * len(RATIOS)]
    tex = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Order & $N_1$ & $r=100$ & $200$ & $300$ & $400$ & $500$ \\", r"\midrule"]
    for (order, n1), expected in PAPER_TABLE_3.items():
        values = [run_of(runs, order, n1, r, 0.03)["target_error"] for r in RATIOS]
        cells = [f"{v:.4f} {check(f'Table 3 {order} {n1} r={r}', v, e)}" for v, e, r in zip(values, expected, RATIOS)]
        md.append(f"| `{order}` | {n1} | " + " | ".join(cells) + " |")
        tex.append(f"{order} & {n1} & " + " & ".join(f"{v:.4f}" for v in values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write(out, "table_3", "Table 3. Error $\\varepsilon_S$ for $\\delta=0.03$ and $R=L=0.1$ ($2^{22}$ points).", md, tex)
    return runs


def table_4(runs, out):
    md = ["| $\\delta$ | `3012` $\\max\\lVert D_1\\rVert$ | `3012` $\\min\\lambda_{\\min}(D_1)$ "
          "| `0123` $\\max\\lVert D_1\\rVert$ | `0123` $\\min\\lambda_{\\min}(D_1)$ |", "|---:|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{crrrr}", r"\toprule",
           r" & \multicolumn{2}{c}{$3012$} & \multicolumn{2}{c}{$0123$} \\", r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
           r"$\delta$ & $\max\lVert D_1\rVert$ & $\min\lambda_{\min}(D_1)$ & $\max\lVert D_1\rVert$ & $\min\lambda_{\min}(D_1)$ \\", r"\midrule"]
    for delta, expected in PAPER_TABLE_4.items():
        a, b = run_of(runs, "3012", 800.5, 500, delta), run_of(runs, "0123", 800.5, 500, delta)
        values = (a["sup_defect"], a["min_eig_defect"], b["sup_defect"], b["min_eig_defect"])
        cells = [f"{signed(v)} {check(f'Table 4 delta={delta} column {i}', v, e)}" for i, (v, e) in enumerate(zip(values, expected))]
        md.append(f"| {delta:.3f} | " + " | ".join(cells) + " |")
        tex.append(f"{delta:.3f} & " + " & ".join(tex_number(v) for v in values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write(out, "table_4", "Table 4. Influence of $\\delta$ for $N_1=800.5$, $r=500$ and $R=L=0.1$ ($2^{22}$ points).", md, tex)


def final_run(experiments):
    for entry in load(experiments, "exp4_final.json")["final_runs"]:
        if entry["stage"]["order"] == "3012" and abs(entry["stage"]["delta"] - 0.015) < 1e-12:
            return entry
    raise SystemExit("exp4_final.json: no final run for order 3012 and delta 0.015")


def table_5(final, out):
    stage = final["stage"]
    phases = [None] + [int(c) for c in stage["order"]]
    frequencies = [None] + list(stage["frequencies"])
    md = ["| Phase | $N$ | $\\max\\lVert D\\rVert$ | Mean $\\lVert D\\rVert$ | $\\min\\lambda_{\\min}(D)$ |", "|---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Phase & $N$ & $\max\lVert D\rVert$ & Mean $\lVert D\rVert$ & $\min\lambda_{\min}(D)$ \\", r"\midrule"]
    for step, phase, n, (label, n_paper, high, mean, low) in zip(stage["steps"], phases, frequencies, PAPER_TABLE_5):
        name = "Initial" if phase is None else f"ψ{phase}"
        assert name == label, f"order of the phases: {name} != {label}"
        values = (step["sup"], step["mean"], step["min_eig"])
        marks = [check(f"Table 5 {label} {what}", v, e) for what, v, e in zip(("max", "mean", "min"), values, (high, mean, low))]
        if n is not None:
            marks.append(check(f"Table 5 {label} N", n, n_paper, 3))
        tex_name = label if phase is None else f"$\\psi_{phase}$"
        md_name = label if phase is None else f"$\\psi_{phase}$"
        md.append(f"| {md_name} | {frequency_md(n)} | " + " | ".join(f"{v:.4f} {m}" for v, m in zip(values, marks)) + " |")
        tex.append(f"{tex_name} & {tex_frequency(n)} & " + " & ".join(tex_number(v) for v in values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write(out, "table_5", f"Table 5. Metric defect on $2^{{24}}$ points for $R=L=0.1$, $\\delta={stage['delta']}$ and "
          f"$r={stage['ratio']}$ (order {stage['order']}).", md, tex)


def quoted_numbers(experiments, out, ranking, runs, final):
    lines = ["# Numbers quoted in Section 6 of the paper", "", "| Quantity | Computed | Paper | |", "|---|---:|---:|:-:|"]

    def row(name, computed, paper, ok):
        lines.append(f"| {name} | {computed} | {paper} | {'✓' if ok else '✗'} |")
        if not ok:
            mismatches.append(f"{name}: computed {computed}, paper {paper}")

    # Order of the corrugations.
    last = [r for r in ranking if r["order"].endswith("3")]
    others = [r for r in ranking if not r["order"].endswith("3")]
    worst = sorted(ranking, key=lambda r: -r["sup_defect"])[:6]
    row("six largest $\\max\\lVert D_1\\rVert$ all have $\\psi_3$ last", str(all(r["order"].endswith("3") for r in worst)), "True",
        all(r["order"].endswith("3") for r in worst) and len(last) == 6)
    row("range for $\\psi_3$ last", f"{min(r['sup_defect'] for r in last):.4f} to {max(r['sup_defect'] for r in last):.4f}",
        "0.0509 to 0.0515", (round(min(r["sup_defect"] for r in last), 4), round(max(r["sup_defect"] for r in last), 4)) == (0.0509, 0.0515))
    row("range for the other 18 orders", f"{min(r['sup_defect'] for r in others):.4f} to {max(r['sup_defect'] for r in others):.4f}",
        "0.0448 to 0.0470", (round(min(r["sup_defect"] for r in others), 4), round(max(r["sup_defect"] for r in others), 4)) == (0.0448, 0.0470))

    # Frequencies and margin.
    for order, low, high in (("3012", 4.49, 4.51), ("0123", 6.37, 6.49)):
        products = [r * run_of(runs, order, 800.5, r, 0.03)["target_error"] for r in RATIOS]
        row(f"$r\\varepsilon_S$ for $N_1=800.5$, order {order}", f"{min(products):.2f} to {max(products):.2f}", f"{low} to {high}",
            (round(min(products), 2), round(max(products), 2)) == (low, high))
    gain = run_of(runs, "3012", 200.5, 300, 0.03)["target_error"] - run_of(runs, "3012", 200.5, 500, 0.03)["target_error"]
    row("error gain from $r=300$ to $500$, $N_1=200.5$, order 3012", f"{gain:.4f}", "0.0027", round(gain, 4) == 0.0027)
    smallest = run_of(runs, "3012", 800.5, 500, 0.01)["min_eig_defect"]
    row("smallest eigenvalue at $\\delta=0.01$, order 3012", f"{smallest:.4f}", "0.0008", round(smallest, 4) == 0.0008)
    for order, count, delta in (("3012", 60, 0.015), ("0123", 48, 0.02)):
        retained = [r for r in runs if r["geometry"].startswith(GEOMETRY) and r["order"] == order and r["min_eig_defect"] >= SAFETY]
        best = min(retained, key=lambda r: r["sup_defect"])
        smallest_delta = min(r["delta"] for r in retained if r["first_frequency"] == 800.5 and r["ratio"] == 500)
        row(f"runs retained among 105, order {order}", str(len(retained)), str(count), len(retained) == count)
        row(f"best retained run, order {order}", f"$N_1={best['first_frequency']}$, $r={best['ratio']}$", "$N_1=800.5$, $r=500$",
            (best["first_frequency"], best["ratio"]) == (800.5, 500))
        row(f"smallest retained margin ($N_1=800.5$, $r=500$), order {order}", f"{smallest_delta}", f"{delta}", smallest_delta == delta)

    # Numerical results.
    stage, check_run = final["stage"], final["verification"]
    sweep = next(b["sweep_run"] for b in load(experiments, "exp4_final.json")["best_over_the_sweep"] if b["order"] == "3012")
    row("$\\max_p\\lVert G_1-(1-\\delta)I_2\\rVert$", f"{stage['target_error']:.5f}", "0.00918", round(stage["target_error"], 5) == 0.00918)
    row("smallest eigenvalue, $2^{24}$ points", f"{stage['min_eig_defect']:.5f}", "0.00582", round(stage["min_eig_defect"], 5) == 0.00582)
    row("smallest eigenvalue, $2^{22}\\to 2^{26}$ samples", f"{sweep['min_eig_defect']:.5f} → {check_run['min_eig_defect']:.5f}",
        "0.00588 → 0.00582", (round(sweep["min_eig_defect"], 5), round(check_run["min_eig_defect"], 5)) == (0.00588, 0.00582))
    row("largest observed defect, $2^{22}\\to 2^{26}$", f"{sweep['sup_defect']:.5f} → {check_run['sup_defect']:.5f}",
        "0.02406 → 0.02411", (round(sweep["sup_defect"], 5), round(check_run["sup_defect"], 5)) == (0.02406, 0.02411))
    row("seam, positions (4097 pairs)", f"{stage['seam_position_error']:.1e}", "7.4e-17", f"{stage['seam_position_error']:.1e}" == "7.4e-17")
    row("seam, first derivatives (4097 pairs)", f"{stage['seam_derivative_error']:.1e}", "1.0e-07", f"{stage['seam_derivative_error']:.1e}" == "1.0e-07")

    curves = final["curves"]
    shortening = [1 - c["length"][4] / c["target_length"] for fam in curves["families"] for c in fam["curves"]]
    row("number of curves", str(curves["count"]), "33", curves["count"] == 33)
    row("largest relative length error, initial", f"{100 * curves['worst_relative_deviation_per_surface'][0]:.0f}%", "90%",
        round(100 * curves["worst_relative_deviation_per_surface"][0]) == 90)
    row("$1-\\sqrt{1-\\delta}$", f"{100 * (1 - math.sqrt(1 - stage['delta'])):.4f}%", "0.7528%",
        f"{100 * (1 - math.sqrt(1 - stage['delta'])):.4f}" == "0.7528")
    row("measured shortenings, smallest and largest", f"{100 * min(shortening):.4f}% to {100 * max(shortening):.4f}%", "0.7524% to 0.7531%",
        (f"{100 * min(shortening):.4f}", f"{100 * max(shortening):.4f}") == ("0.7524", "0.7531"))

    verification = experiments / "verification.txt"
    if verification.is_file():
        match = re.search(r"extrapolated central differences: ([0-9.e+-]+)", verification.read_text())
        if match:
            value = float(match.group(1))
            row("Jacobian vs Richardson-extrapolated central differences", f"{value:.1e}", "4.2e-10", f"{value:.1e}" == "4.2e-10")
    else:
        lines.append("| Jacobian vs central differences | (run test_stage_jet) | 4.2e-10 | |")
    (out / "quoted_numbers.md").write_text("\n".join(lines) + "\n")


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    experiments = Path(arguments[0]) if arguments else ROOT / "results/experiments"
    out = Path(arguments[1]) if len(arguments) > 1 else ROOT / "results/paper/tables"
    out.mkdir(parents=True, exist_ok=True)

    ranking = table_2(experiments, out)
    runs = table_3(experiments, out)
    table_4(runs, out)
    final = final_run(experiments)
    table_5(final, out)
    quoted_numbers(experiments, out, ranking, runs, final)

    print(f"Wrote tables 2 to 5 and quoted_numbers.md to {out}")
    if mismatches:
        print(f"{len(mismatches)} value(s) differ from the paper:")
        for line in mismatches:
            print("  ", line)
        sys.exit(1 if strict else 0)
    print("All values match the paper.")


if __name__ == "__main__":
    main()
