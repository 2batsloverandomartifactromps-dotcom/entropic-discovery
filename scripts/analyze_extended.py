"""Comprehensive Multi-Domain, Mechanistic Ablation, and 3x3 Frontier Analysis & Figure Generator.

Generates:
- figures/fig1_collapse_discovery_trajectories.png
- figures/fig2_white_noise_vs_world_friction.png
- figures/fig3_sensory_deprivation_compaction.png
- figures/fig4_frontier_3model_generalization.png
- figures/fig5_multidomain_7arm_invariance.png
- figures/fig6_mechanistic_ablations_and_3x3_frontier.png
- runs/comprehensive_report.json
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
import sys
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entropic_exp.envs import make_env
from scripts.analyze_and_plot import (
    ARM_COLORS,
    ARM_LABELS,
    ARM_SHORT,
    ARM_STYLES,
    compute_primary_stats,
    group_chains,
    load_records,
    plot_figure1,
    plot_figure2,
    plot_figure3,
    plot_figure4_frontier,
    set_pub_style,
)


ABLATION_COLORS: dict[str, str] = {
    **ARM_COLORS,
    "placebo_entropy": "#9ca3af",
    "thin_2tick_entropy": "#f59e0b",
    "random_8tick_entropy": "#10b981",
    "score_only_no_ratchet": "#ec4899",
    "binary_1bit_ratchet": "#6366f1",
    "noisy_2ep_ratchet": "#14b8a6",
}


def summarize_dataset(path: str, domain: str) -> dict[str, Any]:
    env = make_env(domain)
    recs = load_records(path)
    if not recs:
        return {}
    by_arm = group_chains(recs)
    return compute_primary_stats(by_arm, env)


def plot_figure5_multidomain(
    domain_files: list[tuple[str, str, str]],
    out_path: str,
) -> dict[str, Any]:
    """3-panel retained active fitness trajectories + 3-domain AST novelty summary across Perishable, Queue, Battery."""
    set_pub_style()
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.2))
    summary: dict[str, Any] = {}

    arm_order = [
        "closed_det",
        "closed_hightemp",
        "greedy_verifier",
        "hightemp_verifier",
        "chaos_drift",
        "entropic_discovery",
        "entropic_anomaly_mem",
    ]
    ast_comparison: dict[str, list[float]] = {d_key: [] for d_key, _, _ in domain_files}

    for idx, (d_key, d_title, fpath) in enumerate(domain_files):
        ax = axes[idx]
        env = make_env(d_key)
        recs = load_records(fpath)
        by_arm = group_chains(recs)
        summary[d_key] = compute_primary_stats(by_arm, env)

        denom = max(1e-6, env.j_oracle - env.j_naive)
        moat_pct = (env.j_linear_moat - env.j_naive) / denom * 100.0
        ax.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2, label=f"Gradient Moat ({moat_pct:.1f}%)")
        ax.axhline(0.0, color="#94a3b8", linestyle="-", linewidth=0.7, alpha=0.5)

        for arm_id in arm_order:
            if arm_id not in by_arm:
                ast_comparison[d_key].append(0.0)
                continue
            seeds_map = by_arm[arm_id]
            max_t = max(len(v) for v in seeds_map.values())
            turns = np.arange(1, max_t + 1)
            act_mat = np.full((len(seeds_map), max_t), np.nan)
            final_asts = []
            for s_i, (_, chain) in enumerate(sorted(seeds_map.items())):
                for r in chain:
                    t_i = int(r["turn"]) - 1
                    if 0 <= t_i < max_t:
                        act_mat[s_i, t_i] = float(r["active_fitness_pct"])
                final_asts.append(float(chain[-1]["cumulative_unique_asts"]))

            ast_comparison[d_key].append(float(np.mean(final_asts)))
            lw = 2.4 if arm_id in ("entropic_discovery", "hightemp_verifier", "entropic_anomaly_mem") else 1.7
            m_act = np.nanmean(act_mat, axis=0)
            s_act = np.nanstd(act_mat, axis=0) / np.sqrt(max(1, len(seeds_map)))
            ax.plot(turns, m_act, label=ARM_SHORT[arm_id], color=ARM_COLORS[arm_id], linestyle=ARM_STYLES[arm_id], linewidth=lw)
            ax.fill_between(turns, m_act - s_act, m_act + s_act, color=ARM_COLORS[arm_id], alpha=0.12)

        ax.set_title(f"{d_title}\n(Retained Active Fitness %)")
        ax.set_xlabel("Optimization Turn (K=5 Compactions)")
        if d_key == "battery":
            ax.set_ylim(-95.0, 92.0)
            ax.text(1.5, -88.0, "Note: closed arms drop to -256% / -300%",
                    fontsize=7.5, color="#475569", ha="left", style="italic")
        if idx == 0:
            ax.set_ylabel("Retained Active Normalized Fitness %")
        ax.legend(loc="lower right", fontsize=7.5)

    # Panel 4: Unique AST Skeletons across all 3 domains
    ax_ast = axes[3]
    x = np.arange(len(arm_order))
    width = 0.26
    d_colors = ["#059669", "#2563eb", "#d97706"]
    for d_i, (d_key, d_title, _) in enumerate(domain_files):
        offset = (d_i - 1.0) * width
        ax_ast.bar(x + offset, ast_comparison[d_key], width=width, color=d_colors[d_i], alpha=0.88, label=d_title.split(" (")[0])
    ax_ast.set_xticks(x)
    ax_ast.set_xticklabels([ARM_SHORT[a] for a in arm_order], rotation=24, ha="right", fontsize=8.5)
    ax_ast.set_title("Cross-Domain Structural Invention\n(Mean Unique AST Skeletons)")
    ax_ast.set_ylabel("Cumulative Unique AST Skeletons")
    ax_ast.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Figure 5 — Domain Invariance Across Market Pricing, Distributed Load-Shedding, and Cyber-Physical Battery Control",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_figure6_ablations_and_3x3_frontier(
    primary_perishable_path: str,
    ablations_perishable_path: str,
    frontier_grid: dict[str, dict[str, str]],
    out_path: str,
) -> dict[str, Any]:
    """3-panel mechanistic figure:
    Panel A: Entropy Causality & Dose-Response (0 ticks vs Shuffled Placebo vs 2-tick vs Random 8-tick vs Peak-Var 8-tick vs Anomaly Mem)
    Panel B: Incentive Spectrum (No Score/No Ratchet vs Score-Only No-Ratchet vs 1-Bit Ratchet vs Noisy 2-Ep Ratchet vs Full Elitist Ratchet)
    Panel C: 3 Domains x 3 Frontier Models Gain of Entropic Discovery (E=1,I=1) over Verifier-Only (E=0,I=1).
    """
    set_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5))

    env_p = make_env("perishable")
    merged_recs = load_records(primary_perishable_path) + load_records(ablations_perishable_path)
    by_arm = group_chains(merged_recs)
    ablation_stats = compute_primary_stats(by_arm, env_p)

    # Panel A: Entropy Dose-Response & Placebo Control (all with I=1)
    e_arms = [
        ("greedy_verifier", "0 Ticks\n(Verifier Only)"),
        ("placebo_entropy", "8 Ticks\nShuffled Placebo"),
        ("thin_2tick_entropy", "2 Ticks\nCausal Random"),
        ("random_8tick_entropy", "8 Ticks\nCausal Random"),
        ("entropic_discovery", "8 Ticks\nPeak-Variance"),
        ("entropic_anomaly_mem", "8 Ticks Peak-Var\n+ Anomaly Mem"),
    ]
    e_present = [(a, lbl) for a, lbl in e_arms if a in by_arm]
    e_means, e_sems, e_asts = [], [], []
    for a, _ in e_present:
        vals = [float(c[-1]["active_fitness_pct"]) for c in by_arm[a].values()]
        asts = [float(c[-1]["cumulative_unique_asts"]) for c in by_arm[a].values()]
        e_means.append(float(np.mean(vals)))
        e_sems.append(float(np.std(vals) / np.sqrt(max(1, len(vals)))))
        e_asts.append(float(np.mean(asts)))

    x1 = np.arange(len(e_present))
    bars1 = ax1.bar(
        x1,
        e_means,
        yerr=e_sems,
        capsize=4,
        color=[ABLATION_COLORS.get(a, "#059669") for a, _ in e_present],
        alpha=0.88,
        width=0.62,
    )
    denom_p = env_p.j_oracle - env_p.j_naive
    moat_p = (env_p.j_linear_moat - env_p.j_naive) / denom_p * 100.0
    ax1.axhline(moat_p, color="#b45309", linestyle=":", linewidth=1.2, label=f"Gradient Moat ({moat_p:.1f}%)")
    for idx_b, rect in enumerate(bars1):
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            max(2.0, rect.get_height() + e_sems[idx_b] + 1.5),
            f"{e_asts[idx_b]:.1f} ASTs",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in e_present], fontsize=8.1, rotation=22, ha="right")
    ax1.set_ylim(0, max(96.0, max(e_means, default=60.0) + 25.0))
    ax1.set_title("A. Extrinsic Input Causality & Dose-Response\n(All with Elitist Ratchet I=1, τ=0.2)")
    ax1.set_ylabel("Turn-60 Retained Active Fitness % (± SEM)")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: Incentive Spectrum (all with 8-tick Peak-Variance Telemetry E=1, tau=0.2)
    i_arms = [
        ("chaos_drift", "No Score\nNo Ratchet"),
        ("score_only_no_ratchet", "Exact Score\nNO Ratchet"),
        ("noisy_2ep_ratchet", "Noisy 2-Ep\n+ Ratchet"),
        ("binary_1bit_ratchet", "1-Bit Ordinal\n+ Ratchet"),
        ("entropic_discovery", "Exact Scalar\n+ Ratchet"),
    ]
    i_present = [(a, lbl) for a, lbl in i_arms if a in by_arm]
    i_act_means, i_act_sems, i_peak_means = [], [], []
    for a, _ in i_present:
        acts = [float(c[-1]["active_fitness_pct"]) for c in by_arm[a].values()]
        peaks = [float(c[-1]["best_fitness_pct"]) for c in by_arm[a].values()]
        i_act_means.append(float(np.mean(acts)))
        i_act_sems.append(float(np.std(acts) / np.sqrt(max(1, len(acts)))))
        i_peak_means.append(float(np.mean(peaks)))

    x2 = np.arange(len(i_present))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, i_peak_means, width=w2, color="#94a3b8", alpha=0.65, label="Peak Ever Visited (%)")
    ax2.bar(
        x2 + w2 / 2,
        i_act_means,
        width=w2,
        yerr=i_act_sems,
        capsize=3,
        color=[ABLATION_COLORS.get(a, "#059669") for a, _ in i_present],
        alpha=0.90,
        label="Turn-60 Retained Active (%)",
    )
    ax2.axhline(moat_p, color="#b45309", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in i_present], fontsize=8.6)
    ax2.set_title("B. Incentive & Ratchet Design Spectrum\n(All with 8-Tick Exogenous Telemetry E=1, τ=0.2)")
    ax2.set_ylabel("Normalized Fitness % (Visited Peak vs. Retained)")
    ax2.legend(loc="upper left", fontsize=8.3)

    # Panel C: 3 Domains x 3 Frontier Models Matrix (Entropic Discovery vs Greedy Verifier)
    domains = [("perishable", "Market\n(Perishable)"), ("queue", "Systems\n(Queue)"), ("battery", "Energy\n(Battery)")]
    models = ["Gemini 4 Neon", "Claude Opus 5.5", "GPT 6.3 Astra"]
    m_colors = ["#2563eb", "#d97706", "#059669"]

    frontier_matrix_out: dict[str, dict[str, Any]] = defaultdict(dict)
    x3 = np.arange(len(domains))
    w3 = 0.25

    for m_i, m_name in enumerate(models):
        ent_vals = []
        grd_vals = []
        for d_key, _ in domains:
            fpath = (frontier_grid.get(d_key) or {}).get(m_name, "")
            recs = load_records(fpath)
            if not recs:
                ent_vals.append(0.0)
                grd_vals.append(0.0)
                continue
            g = group_chains(recs)
            arm_summary_cell: dict[str, Any] = {}
            for aid in ("closed_det", "greedy_verifier", "chaos_drift", "entropic_discovery"):
                if aid in g:
                    acts = [float(c[-1]["active_fitness_pct"]) for c in g[aid].values()]
                    bests = [float(c[-1]["best_fitness_pct"]) for c in g[aid].values()]
                    asts = [float(c[-1]["cumulative_unique_asts"]) for c in g[aid].values()]
                    arm_summary_cell[aid] = {
                        "retained_fitness_mean": round(float(np.mean(acts)), 2),
                        "best_fitness_mean": round(float(np.mean(bests)), 2),
                        "unique_asts_mean": round(float(np.mean(asts)), 2),
                        "n_seeds": len(acts),
                    }
            frontier_matrix_out[d_key][m_name] = arm_summary_cell
            ent_v = arm_summary_cell.get("entropic_discovery", {}).get("retained_fitness_mean", 0.0)
            grd_v = arm_summary_cell.get("greedy_verifier", {}).get("retained_fitness_mean", 0.0)
            ent_vals.append(ent_v)
            grd_vals.append(grd_v)

        offset = (m_i - 1.0) * w3
        # Plot Verifier-Only (light hatched/faded) vs Entropic Discovery (solid)
        ax3.bar(x3 + offset, ent_vals, width=w3 * 0.92, color=m_colors[m_i], alpha=0.90, label=f"{m_name} (E=1,I=1)")
        ax3.bar(x3 + offset, grd_vals, width=w3 * 0.92, color="#1e293b", alpha=0.28, hatch="//",
                label="Verifier-Only (E=0,I=1)" if m_i == 2 else None)

    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in domains], fontsize=9.5)
    ax3.set_ylim(0, 148.0)
    ax3.set_title("C. 3 Domains × 3 Frontier Models\nSolid = Entropic (E=1,I=1) vs. Hatched = Verifier (E=0,I=1)")
    ax3.set_ylabel("Retained Active Normalized Fitness %")
    ax3.legend(loc="upper left", ncol=2, fontsize=7.6)

    fig.suptitle(
        "Figure 6 — Mechanistic Dissection of Extrinsic Input & Incentive Ratchets + 3×3 Cross-Frontier Generalization",
        fontsize=13.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "perishable_13arm_stats": ablation_stats,
        "frontier_3x3_matrix": dict(frontier_matrix_out),
    }


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    p_primary = os.path.join(root, "runs", "primary_7arm_deepseek.jsonl")
    p_queue = os.path.join(root, "runs", "extended", "queue_7arm_deepseek.jsonl")
    p_battery = os.path.join(root, "runs", "extended", "battery_7arm_deepseek.jsonl")
    p_abl = os.path.join(root, "runs", "extended", "perishable_ablations_deepseek.jsonl")

    env_p = make_env("perishable")
    by_arm_p = group_chains(load_records(p_primary))
    title_p = "DeepSeek-V4.1-Flash, Exact Logit Temp τ ∈ {0.2, 1.15}, S=5 × T=60 (2,520 Calls)"
    plot_figure1(by_arm_p, env_p, os.path.join(fig_dir, "fig1_collapse_discovery_trajectories.png"), title_p)
    plot_figure2(by_arm_p, os.path.join(fig_dir, "fig2_white_noise_vs_world_friction.png"), title_p)
    plot_figure3(by_arm_p, os.path.join(fig_dir, "fig3_sensory_deprivation_compaction.png"), title_p)

    frontier_p = [
        ("Gemini 4 Neon", os.path.join(root, "runs", "frontier_neon.jsonl")),
        ("Claude Opus 5.5", os.path.join(root, "runs", "frontier_opus.jsonl")),
        ("GPT 6.3 Astra", os.path.join(root, "runs", "frontier_astra.jsonl")),
    ]
    plot_figure4_frontier(frontier_p, env_p, os.path.join(fig_dir, "fig4_frontier_3model_generalization.png"))

    multidomain_stats = plot_figure5_multidomain(
        [
            ("perishable", "Market Control (PerishableRegimeEnv)", p_primary),
            ("queue", "Distributed Systems (QueueCircuitEnv)", p_queue),
            ("battery", "Cyber-Physical Energy (BatteryGridEnv)", p_battery),
        ],
        os.path.join(fig_dir, "fig5_multidomain_7arm_invariance.png"),
    )

    frontier_grid = {
        "perishable": {
            "Gemini 4 Neon": os.path.join(root, "runs", "frontier_neon.jsonl"),
            "Claude Opus 5.5": os.path.join(root, "runs", "frontier_opus.jsonl"),
            "GPT 6.3 Astra": os.path.join(root, "runs", "frontier_astra.jsonl"),
        },
        "queue": {
            "Gemini 4 Neon": os.path.join(root, "runs", "extended", "frontier_neon_queue.jsonl"),
            "Claude Opus 5.5": os.path.join(root, "runs", "extended", "frontier_opus_queue.jsonl"),
            "GPT 6.3 Astra": os.path.join(root, "runs", "extended", "frontier_astra_queue.jsonl"),
        },
        "battery": {
            "Gemini 4 Neon": os.path.join(root, "runs", "extended", "frontier_neon_battery.jsonl"),
            "Claude Opus 5.5": os.path.join(root, "runs", "extended", "frontier_opus_battery.jsonl"),
            "GPT 6.3 Astra": os.path.join(root, "runs", "extended", "frontier_astra_battery.jsonl"),
        },
    }
    mech_and_3x3 = plot_figure6_ablations_and_3x3_frontier(
        p_primary,
        p_abl,
        frontier_grid,
        os.path.join(fig_dir, "fig6_mechanistic_ablations_and_3x3_frontier.png"),
    )

    comprehensive = {
        "multidomain_7arm": multidomain_stats,
        **mech_and_3x3,
    }
    out_rep = os.path.join(root, "runs", "comprehensive_report.json")
    with open(out_rep, "w", encoding="utf-8") as f:
        json.dump(comprehensive, f, indent=2)
    print("Comprehensive report written to", out_rep)


if __name__ == "__main__":
    main()
