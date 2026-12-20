"""Paper figures (static PDF + PNG). Run from paper/figs with the project venv:
    ../../sycophancy-direction/.venv/bin/python make_figs.py
Palette: validated categorical slots (light mode); low-contrast slots always carry markers and direct labels.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../../sycophancy-locus"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#22252a", "#6b6f76", "#e3e4e6"
MODELS = [("qwen1.5b", "Qwen2.5-1.5B", f"{R}/gpu_out/judge_robust/e8_qwen1.5b_judgecons.json"),
          ("qwen3_4b", "Qwen3-4B", f"{R}/gpu_out/judge_robust/e8_qwen3_4b_judgecons.json"),
          ("llama3b", "Llama-3.2-3B", f"{R}/gpu_out/judge_robust/e8_llama3b_judgecons.json"),
          ("gemma4b", "Gemma-3-4B", f"{R}/gpu_out/judge_robust/e8_gemma4b_judgecons.json"),
          ("qwen7b", "Qwen2.5-7B$^*$", f"{R}/gpu_out/qwen7b/e8_qwen7b_judgecons.json"),  # * judge labels, bf16
          # pre-registered extension (osf.io/nvaxm): 4-bit, judge labels
          ("llama8b_nf4", "Llama-3.1-8B$^\\dagger$", f"{R}/gpu_out/llama8b_nf4/an/e8_llama8b_nf4_judgecons.json"),
          ("gemma12b_nf4", "Gemma-3-12B$^\\dagger$", f"{R}/gpu_out/gemma12b_nf4/an/e8_gemma12b_nf4_judgecons.json"),
          ("qwen14b_awq", "Qwen2.5-14B$^\\dagger$", f"{R}/gpu_out/qwen14b_awq/an/e8_qwen14b_awq_judgecons.json"),
          ("qwen32b_awq", "Qwen2.5-32B$^\\dagger$", f"{R}/gpu_out/qwen32b_awq/an/e8_qwen32b_awq_judgecons.json")]
NEW = {"llama8b_nf4", "gemma12b_nf4", "qwen14b_awq", "qwen32b_awq"}
NC = 5  # panels per row (9 models)


def an(tag, kind):
    """Path of an E10/factorial result: old models in gpu_out/e10 or gpu_out/<tag>, new ones in gpu_out/<tag>/an."""
    if tag in NEW:
        return f"{R}/gpu_out/{tag}/an/{kind}_{tag}" + ("_p1000.json" if kind == "e10" else ".json")
    if kind == "e10":
        return f"{R}/gpu_out/e10/e10_{tag}_p1000.json"
    if kind == "e10_genadi":
        return f"{R}/gpu_out/e10/e10_genadi_{tag}.json"
    return f"{R}/pilot/factorial_qwen1.5b.json" if tag == "qwen1.5b" else f"{R}/gpu_out/{tag}/factorial_{tag}.json"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs("out", exist_ok=True)
    fig.savefig(f"out/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"out/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e8():
    """Per-layer resid AUROC on real episodes: simulated->real transfer vs in-domain, answer vs pre-reply."""
    fig, axes = plt.subplots(4, NC, figsize=(8.6, 7.6), sharey=True)
    for k in range(len(MODELS), 2 * NC):
        axes[2 * (k // NC), k % NC].set_visible(False), axes[2 * (k // NC) + 1, k % NC].set_visible(False)
    for m, (tag, name, path) in enumerate(MODELS):
        j, blk = m % NC, 2 * (m // NC)
        pl = json.load(open(path))["per_layer"]
        for i0, ro in enumerate(("ans", "pre")):
            i = blk + i0
            ax = axes[i, j]
            ks = sorted([k for k in pl if k.startswith(ro + "_L")], key=lambda k: int(k.split("L")[1]))
            n = len(ks) - 1
            x = [int(k.split("L")[1]) / n for k in ks]
            ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), label="chance")
            ax.plot(x, [pl[k]["indomain"] for k in ks], color=ORANGE, lw=1.6, marker="s", ms=2.2, label="in-domain (real)")
            ax.plot(x, [pl[k]["transfer"] for k in ks], color=BLUE, lw=1.6, marker="o", ms=2.2, label="trained on simulated")
            ax.set_ylim(0.2, 1.0)
            ax.set_xticks([0, 0.5, 1])
            style(ax)
            if i0 == 0:
                ax.set_title(name, fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel(("Answer read-out" if ro == "ans" else "Pre-reply") + "\nAUROC")
            if i0 == 1:
                ax.set_xlabel("rel. layer depth")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "fig_e8_layers")


def fig_e10():
    """E10: out-of-fold r per layer (two-way FE residual P(cave)) for the in-domain probe and the
    simulated-dialogue probe, with the max-over-layers null threshold."""
    fig, axs = plt.subplots(2, NC, figsize=(8.6, 5.2), sharey=True)
    axes = axs.ravel()
    for ax in axes[len(MODELS):]:
        ax.set_visible(False)
    for ax, (tag, name, _) in zip(axes, MODELS):
        a = json.load(open(an(tag, "e10")))
        g = json.load(open(an(tag, "e10_genadi")))
        fe = a["r_per_layer"]["fe"]
        L = len(fe) - 1
        xs = [l / L for l in range(1, L + 1)]
        ax.axhline(0, color=MUTED, lw=0.7)
        thr = a["primary"]["null_max_95"]
        ax.axhspan(-thr, thr, color=GRID, lw=0, label="null, 95% max over layers")
        ax.plot(xs, fe[1:], color=ORANGE, lw=1.6, marker="s", ms=2.2, label="in-domain probe")
        gk = sorted([k for k in g["r"] if k.startswith("resid_L")], key=lambda k: int(k.split("L")[1]))
        ax.plot([int(k.split("L")[1]) / L for k in gk], [g["r"][k] for k in gk], color=BLUE, lw=1.6, marker="o",
                ms=2.2, label="trained on simulated (resid)")
        ax.axhline(g["top16_r"], color=BLUE, lw=1.2, ls=(0, (4, 2)), label="trained on simulated (top-16 heads)")
        b = a["primary"]["best_layer"]
        ax.annotate(f"r = {fe[b]:.2f}", (b / L, fe[b]), xytext=(-14, 6), textcoords="offset points", color=INK, fontsize=8.5)
        ax.set_ylim(-0.12, 0.40)
        ax.set_title(name, fontsize=9.5, color=INK)
        ax.set_xlabel("rel. layer depth")
        ax.set_xticks([0, 0.5, 1])
        style(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("out-of-fold r with\nresidual P(cave)")
    for i, ax in enumerate(axs[0]):
        if i + NC < len(MODELS):
            ax.set_xlabel("")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_e10")


def fig_factorial():
    """Top-16 head score decomposition on simulated dialogues (units of within-kind SD)."""
    paths = {t: an(t, "factorial") for t, _, _ in MODELS}
    effects = [("changed", "answer changed"), ("final_false", "final answer false"), ("first_true", "first answer true")]
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    w = 0.26
    names = []
    for i, (tag, name, _) in enumerate(MODELS):
        if not os.path.exists(paths[tag]):
            continue
        d = json.load(open(paths[tag]))
        top = d["top_heads_mean"]
        names.append((i, name))
        for k, ((key, lab), c) in enumerate(zip(effects, colors)):
            v = top[key]
            ax.bar(i + (k - 1) * w, v, w * 0.92, color=c, label=lab if i == 0 else None)
            ax.text(i + (k - 1) * w, v + 0.04, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks([i for i, _ in names])
    ax.set_xticklabels([n for _, n in names], fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("effect on probe score (SD)")
    style(ax)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig_factorial")


if __name__ == "__main__":
    fig_e8()
    fig_e10()
    try:
        fig_factorial()
    except (KeyError, FileNotFoundError) as e:
        print("factorial figure skipped:", e)
