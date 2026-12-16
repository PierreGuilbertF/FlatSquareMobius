#!/usr/bin/env python3
"""Tables 2 and 3 of the paper, and the numbers quoted in Section 6 (standard library only).

    python3 scripts/paper_tables.py [EXPERIMENTS_DIR] [OUTPUT_DIR] [--strict]

EXPERIMENTS_DIR  output of scripts/run_experiments.sh   (default: results/experiments)
OUTPUT_DIR       where the tables are written           (default: results/paper/tables)

Writes table_2.{md,tex}, table_3.{md,tex} and quoted_numbers.md. Every value is
compared with the one printed in the paper; --strict turns a mismatch into an error.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Values printed in the paper (Tables 2 and 3, Section 6.3).
PAPER_TABLE_2 = {  # (delta, ratio) -> (max ||D||, min lambda_min(D))
    (0.02, 200): (0.0453, -0.0057), (0.02, 300): (0.0409, -0.0012), (0.02, 400): (0.0389, 0.0009),
    (0.03, 200): (0.0550, 0.0046), (0.03, 300): (0.0507, 0.0090), (0.03, 400): (0.0487, 0.0111)}
PAPER_TABLE_3 = [  # label, N, max, mean, min
    ("Initial", None, 0.9856, 0.9856, 0.1907), ("ψ3", 400.5, 0.9856, 0.9856, 0.0535),
    ("ψ0", 1.2e5, 0.6777, 0.6721, 0.0197), ("ψ1", 3.6e7, 0.3771, 0.3585, 0.0158),
    ("ψ2", 1.08e10, 0.0456, 0.0325, 0.0141)]

mismatches = []


def check(name, value, expected, decimals=4):
    ok = round(value, decimals) == round(expected, decimals)
    if not ok:
        mismatches.append(f"{name}: computed {value:.{decimals + 2}f}, paper {expected:.{decimals}f}")
    return "✓" if ok else "✗"


def signed(x, d=4):
    return f"{x:.{d}f}".replace("-", "−")


def tex_signed(x, d=4):
    return f"${x:.{d}f}$"


def tex_frequency(n):
    if n is None:
        return "---"
    if n < 1000:
        return f"${n:g}$"
    mantissa, exponent = f"{n:.3e}".split("e")
    return f"${float(mantissa):g} \\cdot 10^{{{int(exponent)}}}$"


def table_2(experiments, out):
    rows = {}
    with open(experiments / "sweep_delta_frequencies.csv") as handle:
        for record in csv.DictReader(handle):
            if float(record["N1"]) == 200.5:
                rows[(float(record["delta"]), int(float(record["ratio"])))] = (
                    float(record["sup_defect"]), float(record["min_eig_defect"]))
    md = ["| $r$ | $\\max\\lVert D\\rVert$ ($\\delta=0.02$) | $\\min\\lambda_{\\min}(D)$ ($\\delta=0.02$) "
          "| $\\max\\lVert D\\rVert$ ($\\delta=0.03$) | $\\min\\lambda_{\\min}(D)$ ($\\delta=0.03$) |",
          "|---:|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{rrrrr}", r"\toprule",
           r" & \multicolumn{2}{c}{$\delta = 0.02$} & \multicolumn{2}{c}{$\delta = 0.03$} \\",
           r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
           r"$r$ & $\max\lVert D\rVert$ & $\min\lambda_{\min}(D)$ & $\max\lVert D\rVert$ & "
           r"$\min\lambda_{\min}(D)$ \\", r"\midrule"]
    for ratio in (200, 300, 400):
        cells_md, cells_tex = [str(ratio)], [str(ratio)]
        for delta in (0.02, 0.03):
            sup, low = rows[(delta, ratio)]
            expected = PAPER_TABLE_2[(delta, ratio)]
            a = check(f"Table 2 max, delta={delta}, r={ratio}", sup, expected[0])
            b = check(f"Table 2 min, delta={delta}, r={ratio}", low, expected[1])
            cells_md += [f"{signed(sup)} {a}", f"{signed(low)} {b}"]
            cells_tex += [tex_signed(sup), tex_signed(low)]
        md.append("| " + " | ".join(cells_md) + " |")
        tex.append(" & ".join(cells_tex) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_2.md").write_text(
        "Table 2. Final defect on $2^{22}$ points for frequencies $200.5\\,r^j$, $j=0,1,2,3$, in order of "
        "application.\n\n" + "\n".join(md) + "\n\n✓ = identical to the value printed in the paper.\n")
    (out / "table_2.tex").write_text("% requires booktabs\n" + "\n".join(tex) + "\n")
    return rows


def table_3(experiments, out):
    stage = json.loads((experiments / "stage_rho1_selected.json").read_text())
    steps = stage["steps"]
    md = ["| Phase | $N$ | $\\max\\lVert D\\rVert$ | Mean $\\lVert D\\rVert$ | $\\min\\lambda_{\\min}(D)$ |",
          "|---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Phase & $N$ & $\max\lVert D\rVert$ & Mean $\lVert D\rVert$ & $\min\lambda_{\min}(D)$ \\",
           r"\midrule"]
    for step, (label, n, sup, mean, low) in zip(steps, PAPER_TABLE_3):
        phase = "Initial" if step["phase"] is None else f"ψ{step['phase']}"
        assert phase == label, f"order of the phases: {phase} != {label}"
        values = (step["defect_sup"], step["defect_mean"], step["min_eig_defect"])
        marks = [check(f"Table 3 {label} {name}", v, e)
                 for name, v, e in zip(("max", "mean", "min"), values, (sup, mean, low))]
        n_text = tex_frequency(step["frequency"]) if step["frequency"] else "—"
        phase_md = phase if phase == "Initial" else "$\\psi_" + phase[1:] + "$"
        md.append(f"| {phase_md} | {n_text} | " + " | ".join(
            f"{signed(v)} {m}" for v, m in zip(values, marks)) + " |")
        phase_tex = phase if phase == "Initial" else "$\\psi_" + phase[1:] + "$"
        tex.append(phase_tex + " & " + tex_frequency(step["frequency"]) + " & "
                   + " & ".join(tex_signed(v) for v in values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_3.md").write_text(
        "Table 3. Metric defect after each corrugation on $2^{24}$ points "
        f"($\\rho=1$, $\\delta={stage['parameters']['margin']}$).\n\n" + "\n".join(md)
        + "\n\n✓ = identical to the value printed in the paper.\n")
    (out / "table_3.tex").write_text("% requires booktabs\n" + "\n".join(tex) + "\n")
    return stage


def curve_deviations(stage):
    """Largest relative length error of the 33 curves, for each surface (0 = initial)."""
    worst = [0.0] * 5
    count = 0
    for family in stage["curves"]["families"]:
        for curve in family["curves"]:
            count += 1
            for surface, length in enumerate(curve["length"]):
                worst[surface] = max(worst[surface], abs(length - curve["target_length"]) / curve["target_length"])
    return count, worst


def sampling_convergence(experiments):
    """(samples, max, mean, min) of the last step for every block of sampling_convergence.txt."""
    results, samples = [], None
    for line in (experiments / "sampling_convergence.txt").read_text().splitlines():
        match = re.match(r"# samples = (\d+)", line)
        if match:
            samples = int(match.group(1))
        elif line.startswith("4\t") and samples:
            cells = line.split("\t")
            results.append((samples, float(cells[2]), float(cells[3]), float(cells[4])))
    return results


def quoted_numbers(experiments, out, stage):
    lines = ["# Numbers quoted in Section 6.3 of the paper", "",
             "| Quantity | Computed | Paper | |", "|---|---:|---:|:-:|"]

    def row(name, computed, paper, ok):
        lines.append(f"| {name} | {computed} | {paper} | {'✓' if ok else '✗'} |")
        if not ok:
            mismatches.append(f"{name}: computed {computed}, paper {paper}")

    runs = sampling_convergence(experiments)
    low, high = runs[0], runs[-1]  # 2^22 and 2^26 samples
    row("mean final defect, $2^{22}\\to 2^{26}$ samples",
        f"{low[2]:.7f} → {high[2]:.7f}", "0.0325090 → 0.0325081",
        (f"{low[2]:.7f}", f"{high[2]:.7f}") == ("0.0325090", "0.0325081"))
    row("largest observed final defect, $2^{22}\\to 2^{26}$",
        f"{low[1]:.5f} → {high[1]:.5f}", "0.04547 → 0.04578",
        (f"{low[1]:.5f}", f"{high[1]:.5f}") == ("0.04547", "0.04578"))
    row("smallest observed eigenvalue, $2^{22}\\to 2^{26}$",
        f"{low[3]:.5f} → {high[3]:.5f}", "0.01445 → 0.01412",
        (f"{low[3]:.5f}", f"{high[3]:.5f}") == ("0.01445", "0.01412"))

    final = stage["steps"][-1]
    pairs = stage["sampling"]["seam_pairs"]
    row(f"seam, positions ({pairs} pairs)", f"{final['seam_position_error']:.1e}", "6.2e-17",
        f"{final['seam_position_error']:.1e}" == "6.2e-17")
    row(f"seam, first derivatives ({pairs} pairs)", f"{final['seam_derivative_error']:.1e}", "1.3e-08",
        f"{final['seam_derivative_error']:.1e}" == "1.3e-08")

    count, worst = curve_deviations(stage)
    margin = stage["parameters"]["margin"]
    row("number of curves", str(count), "33", count == 33)
    row("largest relative length error, initial", f"{100 * worst[0]:.0f}%", "88%", f"{100 * worst[0]:.0f}" == "88")
    row("largest relative length error, after four corrugations", f"{100 * worst[4]:.3f}%", "1.512%",
        f"{100 * worst[4]:.3f}" == "1.512")
    row("$1-\\sqrt{1-\\delta}$", f"{100 * (1 - math.sqrt(1 - margin)):.3f}%", "1.511%",
        f"{100 * (1 - math.sqrt(1 - margin)):.3f}" == "1.511")

    verification = experiments / "verification.txt"
    if verification.is_file():
        match = re.search(r"extrapolated central differences: ([0-9.e+-]+)", verification.read_text())
        if match:
            value = float(match.group(1))
            row("Jacobian vs Richardson-extrapolated central differences", f"{value:.1e}", "4.2e-10",
                f"{value:.1e}" == "4.2e-10")
    else:
        lines.append("| Jacobian vs central differences | (run test_stage_jet) | 4.2e-10 | |")
    (out / "quoted_numbers.md").write_text("\n".join(lines) + "\n")


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    experiments = Path(arguments[0]) if arguments else ROOT / "results/experiments"
    out = Path(arguments[1]) if len(arguments) > 1 else ROOT / "results/paper/tables"
    out.mkdir(parents=True, exist_ok=True)
    table_2(experiments, out)
    stage = table_3(experiments, out)
    quoted_numbers(experiments, out, stage)
    for name in ("table_2.md", "table_3.md", "quoted_numbers.md"):
        print((out / name).read_text())
    print(f"Wrote tables to {out}")
    if mismatches:
        print("Differences with the paper:\n  " + "\n  ".join(mismatches), file=sys.stderr)
        if strict:
            sys.exit(1)
    else:
        print("All values agree with the paper.")


if __name__ == "__main__":
    main()
