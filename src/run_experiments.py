"""Run all experiments for the report and write figures + numbers.

Usage (from the project root):
    python src/run_experiments.py

Outputs:
    results/figures/*.pdf   figures included in the report
    results/results.json    all numbers in machine-readable form
    results/numbers.tex     LaTeX macros so the report quotes the exact values
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import aqc

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "legend.fontsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
})
C_OPT, C_OTHER, C_LINE = "#1f77b4", "#b0b0b0", "#d62728"

INSTANCES = {
    "toy": (1, 3, 2),                  # small example, used as a sanity check
    "main": (5, 8, 3, 9, 4, 7),        # unique optimum (up to complement)
    "degen": (2, 5, 7, 8, 10, 12),     # two distinct optimal partitions
}
T_MAIN = {"toy": 20.0, "main": 400.0, "degen": 400.0}
T_SHORT = 5.0
T_SCAN = np.array([1, 2, 5, 10, 20, 50, 100, 200, 400, 800], dtype=float)


def n_steps_for(T: float) -> int:
    """Time steps: dt <= 0.025, at least 2000 steps (convergence checked below)."""
    return int(max(2000, np.ceil(T / 0.025)))


def fmt_set(S) -> str:
    return "\\{" + ", ".join(map(str, S)) + "\\}"


def complement(label: str) -> str:
    return "".join("1" if b == "0" else "0" for b in label)


def tex_pair(label: str) -> str:
    """'a and complement(a)' in typewriter font (the two are always tied)."""
    return f"\\texttt{{{label}}} and \\texttt{{{complement(label)}}}"


def sci(x: float, digits: int = 1) -> str:
    """x as m x 10^e for LaTeX, e.g. 7.0\\times10^{-3} (safe in text and math)."""
    m, e = f"{x:.{digits}e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


# ----------------------------------------------------------------------------
def bar_plot(result: aqc.EvolutionResult, fname: str, title: str):
    S, n = result.S, len(result.S)
    labels = aqc.bitstring_labels(n)
    opt = set(aqc.optimal_indices(S))
    p = result.probabilities
    colors = [C_OPT if j in opt else C_OTHER for j in range(len(p))]
    fig, ax = plt.subplots(figsize=(7.2 if n > 3 else 4.0, 3.0))
    ax.bar(range(len(p)), p, color=colors, width=0.8)
    ax.set_xlim(-0.8, len(p) - 0.2)
    ax.set_ylim(0, 1.25 * p.max())  # headroom for the legend
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.set_xlabel("bitstring $x_1x_2\\cdots x_n$")
    if n <= 3:
        ax.set_xticks(range(len(p)), labels, fontfamily="monospace")
    else:
        ax.set_xticks(range(len(p)), labels, rotation=90,
                      fontfamily="monospace", fontsize=5.5)
        for j, tick in enumerate(ax.get_xticklabels()):
            if j in opt:
                tick.set_color(C_OPT)
                tick.set_fontweight("bold")
        # name the two (tied) most probable bitstrings directly above their bars
        top = int(np.argmax(p))
        for j in {top, len(p) - 1 - top}:
            ax.annotate(labels[j], xy=(j, p[j]), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, fontfamily="monospace",
                        color=C_OPT if j in opt else "black")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_OPT),
                       plt.Rectangle((0, 0), 1, 1, color=C_OTHER)],
              labels=["optimal ($F=F_{\\min}$)", "non-optimal"],
              loc="upper center", ncol=2, frameon=False)
    fig.savefig(FIG / fname)
    plt.close(fig)


def spectrum_plot(S, fname: str, n_levels: int = 8):
    s = np.linspace(0, 1, 1201)
    E = aqc.spectrum(S, s, "symmetric", n_levels=n_levels)
    gmin, smin, sg, gap = aqc.minimum_gap(S)
    d = aqc.optimal_pairs(S)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k in range(n_levels):
        ax[0].plot(s, E[:, k], lw=1, color=f"C{k}")
    ax[0].set_xlabel("$s$"); ax[0].set_ylabel("$E_k(s)$")
    ax[0].set_title(f"lowest {n_levels} levels (symmetric sector)")
    ax[0].set_ylim(E[:, 0].min() - 1, E[:, 0].min() + 25)
    rel = E - E[:, [0]]
    for k in range(n_levels):
        ax[1].plot(s, rel[:, k], lw=1, color=f"C{k}",
                   label=f"$E_{k}-E_0$" if 1 <= k <= d + 1 else None)
    ax[1].legend(loc="upper right", frameon=False)
    ax[1].axvline(smin, color=C_LINE, ls="--", lw=0.8)
    ax[1].annotate(f"$\\Delta_{{\\min}}={gmin:.3f}$\n$s={smin:.3f}$",
                   xy=(smin, gmin), xytext=(0.45, 4.0), fontsize=8,
                   arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[1].set_ylim(0, 12)
    ax[1].set_xlabel("$s$"); ax[1].set_ylabel("$E_k(s)-E_0(s)$")
    ax[1].set_title(f"relative to ground ($d={d}$ optimal partition{'s' if d > 1 else ''})")
    fig.suptitle(f"$S={fmt_set(S)}$", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)
    return gmin, smin


def ground_tracking_plot(S, Ts, fname: str):
    """Instantaneous ground-state population during anneals of different T."""
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for T in Ts:
        steps = n_steps_for(T)
        r = aqc.evolve(S, T, steps, record_every=max(1, steps // 400))
        ax.plot(r.t / r.T, r.ground_overlap, label=f"$T={T:g}$")
    _, s_min = aqc.minimum_gap(S)[:2]
    t_min = np.arccos(1 - 2 * s_min) / np.pi  # invert s(t) = (1 - cos(pi t/T))/2
    ax.axvline(t_min, color=C_LINE, ls="--", lw=0.8, label="minimum gap")
    ax.set_xlabel("$t/T$"); ax.set_ylabel("ground-state population")
    ax.set_title(f"$S={fmt_set(S)}$")
    ax.set_ylim(0, 1.02); ax.legend(loc="lower left", ncol=2)
    fig.savefig(FIG / fname)
    plt.close(fig)
    return float(t_min)


def scan_plot(scan: dict, fname: str):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for name, (Ts, ps) in scan.items():
        ax.semilogx(Ts, ps, "o-", ms=3, label=f"$S={fmt_set(INSTANCES[name])}$")
    ax.set_xlabel("anneal time $T$"); ax.set_ylabel("$P_{\\mathrm{success}}$")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3, which="both"); ax.legend(loc="lower right")
    fig.savefig(FIG / fname)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    out = {"instances": {}}
    macros = []

    def macro(name, value):
        macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    finals = {}
    for name, S in INSTANCES.items():
        T = T_MAIN[name]
        steps = n_steps_for(T)
        r = aqc.evolve(S, T, steps, record_every=max(1, steps // 400))
        finals[name] = r
        F = aqc.cost_values(S)
        opt = aqc.optimal_indices(S)
        labels = aqc.bitstring_labels(len(S))
        order = np.argsort(r.probabilities)[::-1]
        top = int(order[0])
        info = {
            "S": S, "C": int(sum(S)), "T": T, "n_steps": steps,
            "F_min": float(F.min()),
            "optimal_bitstrings": [labels[j] for j in opt],
            "n_optimal_pairs": aqc.optimal_pairs(S),
            "P_success": aqc.success_probability(r),
            "most_probable": labels[top],
            "most_probable_P": float(r.probabilities[top]),
            "most_probable_is_optimal": bool(top in opt),
            "P_per_optimal": {labels[j]: float(r.probabilities[j]) for j in opt},
            "top5": [(labels[j], float(r.probabilities[j]), float(F[j])) for j in order[:5]],
            "norm_error": float(abs(np.linalg.norm(r.psi) - 1)),
        }
        out["instances"][name] = info
        bar_plot(r, f"prob_{name}.pdf",
                 f"$S={fmt_set(S)}$, $T={T:g}$, $P_{{\\mathrm{{success}}}}={info['P_success']:.4f}$")

    # Short anneal: is the most probable state still optimal?
    S = INSTANCES["main"]
    r_short = aqc.evolve(S, T_SHORT, n_steps_for(T_SHORT))
    labels = aqc.bitstring_labels(len(S))
    top = int(np.argmax(r_short.probabilities))
    F = aqc.cost_values(S)
    out["short_anneal"] = {
        "T": T_SHORT, "P_success": aqc.success_probability(r_short),
        "most_probable": labels[top], "most_probable_P": float(r_short.probabilities[top]),
        "most_probable_F": float(F[top]),
        "most_probable_is_optimal": bool(top in aqc.optimal_indices(S)),
    }
    bar_plot(r_short, "prob_main_short.pdf",
             f"$S={fmt_set(S)}$, $T={T_SHORT:g}$ (too fast), "
             f"$P_{{\\mathrm{{success}}}}={out['short_anneal']['P_success']:.3f}$")

    out["t_over_T_gap_min_main"] = ground_tracking_plot(
        INSTANCES["main"], (5.0, 20.0, 50.0, 100.0, 400.0), "ground_tracking.pdf")
    macro("TGapMain", f"{out['t_over_T_gap_min_main']:.2f}")

    # Spectra and minimum gaps
    for name in INSTANCES:
        gmin, smin = (spectrum_plot(INSTANCES[name], f"spectrum_{name}.pdf")
                      if name != "toy" else aqc.minimum_gap(INSTANCES[name])[:2])
        out["instances"][name]["gap_min"] = gmin
        out["instances"][name]["s_gap_min"] = smin
        out["instances"][name]["Hf_max_eig"] = float(aqc.final_hamiltonian(INSTANCES[name]).max())

    # Success probability vs anneal time
    scan = {}
    for name, S in INSTANCES.items():
        ps = [aqc.success_probability(aqc.evolve(S, T, n_steps_for(T))) for T in T_SCAN]
        scan[name] = (T_SCAN, np.array(ps))
    out["T_scan"] = {k: {"T": v[0].tolist(), "P_success": v[1].tolist()} for k, v in scan.items()}
    scan_plot(scan, "success_vs_T.pdf")

    # Degenerate instance: how the weight is shared between optimal partitions
    Sd = INSTANCES["degen"]
    lab_d, opt_d = aqc.bitstring_labels(len(Sd)), aqc.optimal_indices(Sd)
    weights = {}
    for T in (200.0, 400.0, 800.0):
        rp = aqc.evolve(Sd, T, n_steps_for(T)).probabilities
        weights[f"{T:g}"] = {lab_d[j]: float(rp[j]) for j in opt_d}
    out["degen_weights_vs_T"] = weights
    rows = ["\\begin{tabular}{l" + "r" * len(opt_d) + "}", "\\toprule",
            "$T$ & " + " & ".join(f"\\texttt{{{lab_d[j]}}}" for j in opt_d) + " \\\\", "\\midrule"]
    for T, w in weights.items():
        rows.append(f"{T} & " + " & ".join(f"{w[lab_d[j]]:.3f}" for j in opt_d) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "results" / "degen_table.tex").write_text(
        "% Auto-generated by src/run_experiments.py\n" + "\n".join(rows) + "\n")

    # Convergence in the number of time steps (main instance, T_MAIN)
    T = T_MAIN["main"]
    conv = []
    ref = aqc.evolve(S, T, 4 * n_steps_for(T)).psi
    for k in (1 / 8, 1 / 4, 1 / 2, 1):
        steps = int(n_steps_for(T) * k)
        psi = aqc.evolve(S, T, steps).psi
        conv.append({"n_steps": steps, "dt": T / steps,
                     "err_vs_4x": float(np.linalg.norm(psi - ref))})
    out["convergence_main"] = conv

    # Degenerate instance: splitting of the two lowest levels, the stricter
    # subspace gap E_d - E_{d-1}, and the instantaneous ground state near s = 1.
    d_deg = aqc.optimal_pairs(Sd)
    s_gd = out["instances"]["degen"]["s_gap_min"]

    def levels_at(s):
        return aqc.spectrum(Sd, [s], "symmetric", n_levels=d_deg + 2)[0]

    split = {f"{s:g}": float(levels_at(s)[1] - levels_at(s)[0]) for s in (0.25, 0.99)}
    strict_at_gap = float(levels_at(s_gd)[d_deg] - levels_at(s_gd)[d_deg - 1])
    strict_late = float(levels_at(0.15)[d_deg] - levels_at(0.15)[d_deg - 1])
    n_d = len(Sd)
    B = aqc.symmetric_basis(n_d)
    Hi_d, Hf_d = aqc.initial_hamiltonian(n_d), aqc.final_hamiltonian(Sd)
    _, V = np.linalg.eigh(B.T @ aqc.hamiltonian(0.99, Hi_d, Hf_d) @ B)
    g = np.abs(B @ V[:, 0]) ** 2
    g_w = {lab_d[j]: float(g[j] / g[opt_d].sum()) for j in opt_d}
    # largest population of E_1 before the minimum gap is reached (T = T_MAIN)
    T = T_MAIN["degen"]
    steps = n_steps_for(T)
    dt = T / steps
    psi = aqc.initial_state(n_d)
    pop1_max = 0.0
    for m in range(steps):
        psi = aqc.step_propagator(
            aqc.hamiltonian(aqc.schedule((m + 0.5) * dt, T), Hi_d, Hf_d), dt) @ psi
        s_now = float(aqc.schedule((m + 1) * dt, T))
        if s_now > s_gd:
            break
        if (m + 1) % 20 == 0:
            _, V = np.linalg.eigh(B.T @ aqc.hamiltonian(s_now, Hi_d, Hf_d) @ B)
            pop1_max = max(pop1_max, float(abs(V[:, 1] @ (B.T @ psi)) ** 2))
    out["degen_levels"] = {"split_E1_E0": split, "strict_gap_at_s_min": strict_at_gap,
                           "strict_gap_at_s_0.15": strict_late,
                           "ground_weights_s_0.99": g_w, "max_pop_E1_before_gap": pop1_max}

    # Convergence table (all four step sizes)
    rows = ["\\begin{tabular}{rrrr}", "\\toprule",
            "$\\Delta t$ & steps & $\\|\\Psi_{\\Delta t}(T)-\\Psi_{\\mathrm{ref}}(T)\\|$"
            " & ratio to previous \\\\", "\\midrule"]
    for i, c in enumerate(conv):
        ratio = f"{conv[i - 1]['err_vs_4x'] / c['err_vs_4x']:.2f}" if i else "--"
        rows.append(f"{c['dt']:.3f} & {c['n_steps']} & {sci(c['err_vs_4x'])} & {ratio} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "results" / "conv_table.tex").write_text(
        "% Auto-generated by src/run_experiments.py\n" + "\n".join(rows) + "\n")

    # ------------------------------------------------------------------ export
    (ROOT / "results" / "results.json").write_text(json.dumps(out, indent=2))

    names = {"toy": "Toy", "main": "Main", "degen": "Degen"}
    for key, tag in names.items():
        i = out["instances"][key]
        macro(f"S{tag}", f"$S={fmt_set(i['S'])}$")
        macro(f"C{tag}", i["C"])
        macro(f"T{tag}", f"{i['T']:g}")
        macro(f"Steps{tag}", i["n_steps"])
        macro(f"Psucc{tag}", f"{i['P_success']:.4f}")
        macro(f"Top{tag}", f"\\texttt{{{i['most_probable']}}}")
        macro(f"TopP{tag}", f"{i['most_probable_P']:.4f}")
        macro(f"TopPair{tag}", tex_pair(i["most_probable"]))
        macro(f"Gap{tag}", f"{i['gap_min']:.3f}")
        macro(f"SGap{tag}", f"{i['s_gap_min']:.3f}")
        macro(f"HfMax{tag}", f"{i['Hf_max_eig']:g}")
        macro(f"Opt{tag}", ", ".join(f"\\texttt{{{b}}}" for b in i["optimal_bitstrings"]))
        macro(f"OptP{tag}", ", ".join(f"\\texttt{{{b}}}: {p:.4f}" for b, p in i["P_per_optimal"].items()))
    sa = out["short_anneal"]
    macro("TShort", f"{sa['T']:g}")
    macro("PsuccShort", f"{sa['P_success']:.3f}")
    macro("TopShort", f"\\texttt{{{sa['most_probable']}}}")
    macro("TopPairShort", tex_pair(sa["most_probable"]))
    macro("TopPShort", f"{sa['most_probable_P']:.3f}")
    macro("TopFShort", f"{sa['most_probable_F']:g}")
    rows = ["\\begin{tabular}{l" + "r" * len(T_SCAN) + "}", "\\toprule",
            "$T$ & " + " & ".join(f"{T:g}" for T in T_SCAN) + " \\\\", "\\midrule"]
    for key in names:
        rows.append(f"${fmt_set(INSTANCES[key])}$ & "
                    + " & ".join(f"{p:.3f}" for p in scan[key][1]) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "results" / "scan_table.tex").write_text(
        "% Auto-generated by src/run_experiments.py\n" + "\n".join(rows) + "\n")
    c = out["convergence_main"]
    macro("ConvCoarse", sci(c[0]["err_vs_4x"]))
    macro("ConvFine", sci(c[-1]["err_vs_4x"]))
    macro("ConvDtCoarse", f"{c[0]['dt']:.3f}")
    macro("ConvDtFine", f"{c[-1]['dt']:.3f}")
    macro("ConvDtRef", f"{T_MAIN['main'] / (4 * n_steps_for(T_MAIN['main'])):.5f}")
    macro("NormErr", sci(max(v["norm_error"] for v in out["instances"].values())))
    dl = out["degen_levels"]
    macro("SplitDegenQuarter", f"{dl['split_E1_E0']['0.25']:.3f}")
    macro("SplitDegenEnd", sci(dl["split_E1_E0"]["0.99"]))
    macro("GapStrictDegen", f"{dl['strict_gap_at_s_min']:.3f}")
    macro("GapStrictDegenLate", f"{dl['strict_gap_at_s_0.15']:.2f}")
    macro("PopEOneDegen", sci(dl["max_pop_E1_before_gap"]))
    macro("GroundWeightsDegen", ", ".join(
        f"\\texttt{{{b}}}: {w:.4f}" for b, w in dl["ground_weights_s_0.99"].items()))
    (ROOT / "results" / "numbers.tex").write_text(
        "% Auto-generated by src/run_experiments.py -- do not edit by hand.\n"
        + "\n".join(macros) + "\n")

    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "top5"}
                      for k, v in out["instances"].items()}, indent=1))
    print("short:", out["short_anneal"])
    print("scan:", {k: np.round(v[1], 3).tolist() for k, v in scan.items()})
    print("convergence:", out["convergence_main"])


if __name__ == "__main__":
    main()
