"""Statistical Analysis & Publication-Grade Figure Generator (Figures 1-4).

Produces:
- figures/fig1_collapse_discovery_trajectories.png
- figures/fig2_white_noise_vs_world_friction.png
- figures/fig3_sensory_deprivation_compaction.png
- figures/fig4_frontier_3model_generalization.png (when frontier JSONLs are present)
- runs/analysis_report.json (exact means, SDs, SEMs, Mann-Whitney U & 2x2 interaction contrasts)
"""

from __future__ import annotations

import argparse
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
from entropic_exp.env import PerishableRegimeEnv


ARM_LABELS: dict[str, str] = {
    "closed_det": "Arm 1: closed_det (τ=0.2, E=0, I=0)",
    "closed_hightemp": "Arm 2: closed_hightemp (τ=1.15, E=0, I=0)",
    "greedy_verifier": "Arm 3: greedy_verifier (τ=0.2, E=0, I=1)",
    "hightemp_verifier": "Arm 4: hightemp_verifier (τ=1.15, E=0, I=1)",
    "chaos_drift": "Arm 5: chaos_drift (τ=0.2, E=1, I=0)",
    "entropic_discovery": "Arm 6: entropic_discovery (τ=0.2, E=1, I=1)",
    "entropic_anomaly_mem": "Arm 7*: entropic_anomaly_mem (τ=0.2, E=1, I=1+Anom)",
}

ARM_SHORT: dict[str, str] = {
    "closed_det": "1: closed_det",
    "closed_hightemp": "2: closed_hightemp",
    "greedy_verifier": "3: greedy_verifier",
    "hightemp_verifier": "4: hightemp_verifier",
    "chaos_drift": "5: chaos_drift",
    "entropic_discovery": "6: entropic_discovery",
    "entropic_anomaly_mem": "7*: anomaly_mem",
}

ARM_COLORS: dict[str, str] = {
    "closed_det": "#6c757d",
    "closed_hightemp": "#adb5bd",
    "greedy_verifier": "#d97706",
    "hightemp_verifier": "#dc2626",
    "chaos_drift": "#7c3aed",
    "entropic_discovery": "#059669",
    "entropic_anomaly_mem": "#0284c7",
}

ARM_STYLES: dict[str, str] = {
    "closed_det": "-",
    "closed_hightemp": "--",
    "greedy_verifier": "-",
    "hightemp_verifier": "--",
    "chaos_drift": "-.",
    "entropic_discovery": "-",
    "entropic_anomaly_mem": "-",
}


def load_records(path: str) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return recs
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    return recs


def group_chains(recs: list[dict[str, Any]]) -> dict[str, dict[int, list[dict[str, Any]]]]:
    by_arm: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_arm[str(r["arm"])][int(r["seed"])].append(r)
    for arm_id in by_arm:
        for seed in by_arm[arm_id]:
            by_arm[arm_id][seed].sort(key=lambda x: int(x["turn"]))
    return by_arm


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.dpi": 160,
        "savefig.dpi": 260,
    })


def plot_figure1(
    by_arm: dict[str, dict[int, list[dict[str, Any]]]],
    env: PerishableRegimeEnv,
    out_path: str,
    model_title: str,
) -> None:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), sharex=True)

    denom = env.j_oracle - env.j_naive
    static_pct = (env.j_static_hill - env.j_naive) / denom * 100.0
    moat_pct = (env.j_linear_moat - env.j_naive) / denom * 100.0
    pulse_pct = (env.j_pulsing - env.j_naive) / denom * 100.0

    for ax in (ax1, ax2):
        for k_turn in range(5, 61, 5):
            ax.axvline(k_turn, color="#cbd5e1", linestyle=":", linewidth=0.8, zorder=1)
        ax.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2, alpha=0.8,
                   label=f"Static-Price Gradient Moat ({moat_pct:.1f}%)")
        ax.axhline(pulse_pct, color="#0f766e", linestyle=":", linewidth=1.1, alpha=0.7,
                   label=f"Tier 3 Pulsing Benchmark ({pulse_pct:.1f}%)")
        ax.axhline(0.0, color="#94a3b8", linestyle="-", linewidth=0.8, alpha=0.5)

    arm_order = [a for a in ARM_LABELS if a in by_arm]
    for arm_id in arm_order:
        seeds_map = by_arm[arm_id]
        max_t = max(len(v) for v in seeds_map.values())
        turns = np.arange(1, max_t + 1)

        best_mat = np.full((len(seeds_map), max_t), np.nan)
        curr_mat = np.full((len(seeds_map), max_t), np.nan)
        for idx, (_, chain) in enumerate(sorted(seeds_map.items())):
            for r in chain:
                t_i = int(r["turn"]) - 1
                if 0 <= t_i < max_t:
                    best_mat[idx, t_i] = float(r["best_fitness_pct"])
                    cf = r.get("fitness_pct")
                    curr_mat[idx, t_i] = float(cf) if cf is not None else float(r["active_fitness_pct"])

        lw = 2.5 if arm_id in ("entropic_discovery", "hightemp_verifier", "entropic_anomaly_mem") else 1.8
        color = ARM_COLORS.get(arm_id, "#333333")
        ls = ARM_STYLES.get(arm_id, "-")

        mean_best = np.nanmean(best_mat, axis=0)
        sem_best = np.nanstd(best_mat, axis=0) / np.sqrt(np.sum(~np.isnan(best_mat), axis=0).clip(min=1))
        ax1.plot(turns, mean_best, label=ARM_LABELS[arm_id], color=color, linestyle=ls, linewidth=lw, zorder=4)
        ax1.fill_between(turns, mean_best - sem_best, mean_best + sem_best, color=color, alpha=0.14, zorder=3)

        mean_curr = np.nanmean(curr_mat, axis=0)
        sem_curr = np.nanstd(curr_mat, axis=0) / np.sqrt(np.sum(~np.isnan(curr_mat), axis=0).clip(min=1))
        ax2.plot(turns, mean_curr, label=ARM_SHORT[arm_id], color=color, linestyle=ls, linewidth=lw, zorder=4)
        ax2.fill_between(turns, mean_curr - sem_curr, mean_curr + sem_curr, color=color, alpha=0.13, zorder=3)

    ax1.set_title("A. Champion Discovery Trajectory (Best Fitness % ± SEM)")
    ax1.set_xlabel("Optimization Turn (Vertical Dotted Lines = K=5 Hard Memory Compactions)")
    ax1.set_ylabel("Normalized Fitness %  (0% = Naive, 100% = Privileged Multi-Regime Oracle)")
    ax1.legend(loc="lower right", fontsize=7.9)

    ax2.set_title("B. Live Candidate Policy Fitness (Current Turn Fitness % ± SEM)")
    ax2.set_xlabel("Optimization Turn (T = 60)")
    ax2.set_ylabel("Current Candidate Normalized Fitness %")

    fig.suptitle(f"Figure 1 — Collapse & Discovery Trajectories in PerishableRegimeEnv ({model_title})",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_figure2(
    by_arm: dict[str, dict[int, list[dict[str, Any]]]],
    out_path: str,
    model_title: str,
) -> None:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6))

    arm_order = [a for a in ARM_LABELS if a in by_arm]
    final_asts_means, final_asts_sems = [], []
    breakage_means, breakage_sems = [], []
    loop_means, loop_sems = [], []

    for arm_id in arm_order:
        seeds_map = by_arm[arm_id]
        max_t = max(len(v) for v in seeds_map.values())
        turns = np.arange(1, max_t + 1)
        ast_mat = np.full((len(seeds_map), max_t), np.nan)

        per_seed_final_ast = []
        per_seed_break_pct = []
        per_seed_loop_pct = []

        for idx, (_, chain) in enumerate(sorted(seeds_map.items())):
            for r in chain:
                t_i = int(r["turn"]) - 1
                if 0 <= t_i < max_t:
                    ast_mat[idx, t_i] = float(r["cumulative_unique_asts"])
            per_seed_final_ast.append(float(chain[-1]["cumulative_unique_asts"]))
            inv_rate = 100.0 * sum(1 for r in chain if not r["valid_code"]) / max(1, len(chain))
            valid_recs = [r for r in chain if r["valid_code"]]
            lp_rate = 100.0 * sum(1 for r in valid_recs if r["exact_loop"]) / max(1, len(valid_recs))
            per_seed_break_pct.append(inv_rate)
            per_seed_loop_pct.append(lp_rate)

        color = ARM_COLORS[arm_id]
        ls = ARM_STYLES[arm_id]
        lw = 2.4 if arm_id in ("entropic_discovery", "hightemp_verifier", "entropic_anomaly_mem") else 1.8
        m_ast = np.nanmean(ast_mat, axis=0)
        s_ast = np.nanstd(ast_mat, axis=0) / np.sqrt(max(1, len(seeds_map)))
        ax1.plot(turns, m_ast, label=ARM_LABELS[arm_id], color=color, linestyle=ls, linewidth=lw)
        ax1.fill_between(turns, m_ast - s_ast, m_ast + s_ast, color=color, alpha=0.14)

        n_s = max(1, len(seeds_map))
        final_asts_means.append(float(np.mean(per_seed_final_ast)))
        final_asts_sems.append(float(np.std(per_seed_final_ast) / np.sqrt(n_s)))
        breakage_means.append(float(np.mean(per_seed_break_pct)))
        breakage_sems.append(float(np.std(per_seed_break_pct) / np.sqrt(n_s)))
        loop_means.append(float(np.mean(per_seed_loop_pct)))
        loop_sems.append(float(np.std(per_seed_loop_pct) / np.sqrt(n_s)))

    ax1.set_title("A. True Algorithmic Invention (Cumulative Unique AST Skeletons)")
    ax1.set_xlabel("Optimization Turn")
    ax1.set_ylabel("Cumulative Unique Canonical AST Skeletons")
    ax1.legend(loc="upper left", fontsize=8.4)

    x = np.arange(len(arm_order))
    w = 0.27
    ax2.bar(x - w, final_asts_means, width=w, yerr=final_asts_sems, capsize=3,
            color="#059669", alpha=0.88, label="Unique AST Skeletons (Count)")
    ax2.bar(x, breakage_means, width=w, yerr=breakage_sems, capsize=3,
            color="#dc2626", alpha=0.85, label="Syntax/Hygiene Breakage Rate (%)")
    ax2.bar(x + w, loop_means, width=w, yerr=loop_sems, capsize=3,
            color="#64748b", alpha=0.85, label="Behavioral Exact-Loop Rate (%)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([ARM_SHORT[a] for a in arm_order], rotation=22, ha="right", fontsize=9)
    ax2.set_title("B. Structural Novelty vs. Token Waste (Syntax Breakage & No-Op Loops)")
    ax2.set_ylabel("Count / Percentage (%)")
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.suptitle(f"Figure 2 — White Noise vs. World Friction: Logit Temperature Is Not Exogenous Entropy ({model_title})",
                 fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_figure3(
    by_arm: dict[str, dict[int, list[dict[str, Any]]]],
    out_path: str,
    model_title: str,
) -> None:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6))

    arm_order = [a for a in ARM_LABELS if a in by_arm]
    for arm_id in arm_order:
        seeds_map = by_arm[arm_id]
        # Group beh_dist_10 by compaction epoch 1..12 (epoch e covers turns 5*(e-1)+1 .. 5*e)
        epoch_beh: dict[int, list[float]] = defaultdict(list)
        epoch_cos: dict[int, list[float]] = defaultdict(list)

        for _, chain in sorted(seeds_map.items()):
            by_ep_beh: dict[int, list[float]] = defaultdict(list)
            for r in chain:
                ep_idx = int(r["compaction_epoch"])
                if r["valid_code"] and r.get("beh_dist_10") is not None:
                    by_ep_beh[ep_idx].append(float(r["beh_dist_10"]))
                if r.get("compacted_this_turn") and r.get("mem_cos_sim_prev") is not None:
                    c_ep = int(r["compaction_epoch"])
                    if c_ep >= 2:
                        epoch_cos[c_ep].append(float(r["mem_cos_sim_prev"]))
            for ep_idx, vals in by_ep_beh.items():
                if vals:
                    epoch_beh[ep_idx].append(float(np.mean(vals)))

        color = ARM_COLORS[arm_id]
        ls = ARM_STYLES[arm_id]
        lw = 2.3 if arm_id in ("entropic_discovery", "closed_det", "closed_hightemp") else 1.8

        eps_b = sorted(epoch_beh.keys())
        if eps_b:
            mb = np.array([np.mean(epoch_beh[e]) for e in eps_b])
            sb = np.array([np.std(epoch_beh[e]) / np.sqrt(max(1, len(epoch_beh[e]))) for e in eps_b])
            ax1.plot(eps_b, mb, marker="o", markersize=4.2, label=ARM_LABELS[arm_id], color=color, linestyle=ls, linewidth=lw)
            ax1.fill_between(eps_b, mb - sb, mb + sb, color=color, alpha=0.12)

        eps_c = sorted(epoch_cos.keys())
        if eps_c:
            mc = np.array([np.mean(epoch_cos[e]) for e in eps_c])
            sc = np.array([np.std(epoch_cos[e]) / np.sqrt(max(1, len(epoch_cos[e]))) for e in eps_c])
            ax2.plot(eps_c, mc, marker="s", markersize=4.2, label=ARM_SHORT[arm_id], color=color, linestyle=ls, linewidth=lw)
            ax2.fill_between(eps_c, mc - sc, mc + sc, color=color, alpha=0.12)

    ax1.set_title("A. Behavioral Probe Distance (beh_dist_10) Across Compaction Epochs")
    ax1.set_xlabel("Compaction Epoch (k = 1..12, K = 5 Turns per Epoch)")
    ax1.set_ylabel("Mean Behavioral Distance on 256-State Probe Grid")
    ax1.legend(loc="upper right", fontsize=8.3)

    ax2.set_title("B. Compacted Memory Calcification (Embedding Cosine Similarity k vs. k-1)")
    ax2.set_xlabel("Compaction Boundary Epoch (k = 2..12)")
    ax2.set_ylabel("Cosine Similarity(summary_k, summary_{k-1})  [Higher = More Frozen]")
    ax2.set_ylim(0.89, 1.005)

    fig.suptitle(f"Figure 3 — Inside the Sensory Deprivation Tank: Compaction Collapse & Behavioral Variance ({model_title})",
                 fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_figure4_frontier(
    frontier_files: list[tuple[str, str]],
    env: PerishableRegimeEnv,
    out_path: str,
) -> dict[str, Any]:
    """Plot cross-frontier generalization across Gemini 4 Neon, Claude Opus 5.5, and GPT 6.3 Astra."""
    loaded: list[tuple[str, dict[str, dict[int, list[dict[str, Any]]]]]] = []
    for label, path in frontier_files:
        recs = load_records(path)
        if recs:
            loaded.append((label, group_chains(recs)))

    if not loaded:
        return {}

    set_pub_style()
    n_models = len(loaded)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(4.6 * (n_models + 1), 5.0))
    if n_models == 0:
        return {}

    denom = env.j_oracle - env.j_naive
    moat_pct = (env.j_linear_moat - env.j_naive) / denom * 100.0
    frontier_summary: dict[str, Any] = {}

    bar_arms = ["closed_det", "greedy_verifier", "chaos_drift", "entropic_discovery"]
    bar_data: dict[str, list[tuple[float, float]]] = {}

    for idx, (m_label, by_arm) in enumerate(loaded):
        ax = axes[idx]
        ax.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2, label=f"Gradient Moat ({moat_pct:.1f}%)")
        model_stats: dict[str, Any] = {}
        model_bars: list[tuple[float, float]] = []

        for arm_id in bar_arms:
            if arm_id not in by_arm:
                model_bars.append((0.0, 0.0))
                continue
            seeds_map = by_arm[arm_id]
            max_t = max(len(v) for v in seeds_map.values())
            turns = np.arange(1, max_t + 1)
            b_mat = np.full((len(seeds_map), max_t), np.nan)
            finals = []
            curr_finals = []
            asts = []
            loops = []
            for s_i, (_, chain) in enumerate(sorted(seeds_map.items())):
                for r in chain:
                    t_i = int(r["turn"]) - 1
                    if 0 <= t_i < max_t:
                        b_mat[s_i, t_i] = float(r["active_fitness_pct"])
                finals.append(float(chain[-1]["active_fitness_pct"]))
                cf_last = chain[-1].get("fitness_pct")
                curr_finals.append(float(cf_last) if cf_last is not None else float(chain[-1]["active_fitness_pct"]))
                asts.append(float(chain[-1]["cumulative_unique_asts"]))
                v_recs = [r for r in chain if r["valid_code"]]
                loops.append(100.0 * sum(1 for r in v_recs if r["exact_loop"]) / max(1, len(v_recs)))

            color = ARM_COLORS[arm_id]
            lw = 2.4 if arm_id == "entropic_discovery" else 1.8
            mb = np.nanmean(b_mat, axis=0)
            sb = np.nanstd(b_mat, axis=0) / np.sqrt(max(1, len(seeds_map)))
            ax.plot(turns, mb, label=ARM_SHORT[arm_id], color=color, linestyle=ARM_STYLES[arm_id], linewidth=lw)
            ax.fill_between(turns, mb - sb, mb + sb, color=color, alpha=0.14)

            f_mean = float(np.mean(finals))
            f_sem = float(np.std(finals) / np.sqrt(max(1, len(finals))))
            model_bars.append((f_mean, f_sem))
            model_stats[arm_id] = {
                "n_seeds": len(finals),
                "turns": max_t,
                "best_fitness_mean": round(f_mean, 2),
                "best_fitness_sd": round(float(np.std(finals)), 2),
                "final_curr_fitness_mean": round(float(np.mean(curr_finals)), 2),
                "unique_asts_mean": round(float(np.mean(asts)), 2),
                "exact_loop_pct_mean": round(float(np.mean(loops)), 2),
            }

        bar_data[m_label] = model_bars
        # Compute 2x2 factorial interaction contrast on Best Fitness %
        if all(a in model_stats for a in bar_arms):
            c00 = model_stats["closed_det"]["best_fitness_mean"]
            c01 = model_stats["greedy_verifier"]["best_fitness_mean"]
            c10 = model_stats["chaos_drift"]["best_fitness_mean"]
            c11 = model_stats["entropic_discovery"]["best_fitness_mean"]
            model_stats["interaction_contrast_pct"] = round((c11 - c01) - (c10 - c00), 2)
            model_stats["gain_over_greedy_pct"] = round(c11 - c01, 2)

        frontier_summary[m_label] = model_stats
        ax.set_title(f"{m_label}\n(Retained Active Policy Fitness %)")
        ax.set_xlabel("Optimization Turn (K=5 Compactions)")
        if idx == 0:
            ax.set_ylabel("Retained Active Normalized Fitness %")
        ax.legend(loc="lower right", fontsize=7.8)

    # Last panel: grouped bar comparison across all frontier platforms
    ax_bar = axes[-1]
    x = np.arange(len(bar_arms))
    width = 0.8 / max(1, len(loaded))
    palette = ["#2563eb", "#d97706", "#059669", "#7c3aed"]
    for m_idx, (m_label, _) in enumerate(loaded):
        vals = [b[0] for b in bar_data[m_label]]
        errs = [b[1] for b in bar_data[m_label]]
        offset = (m_idx - (len(loaded) - 1) / 2.0) * width
        ax_bar.bar(x + offset, vals, width=width, yerr=errs, capsize=3,
                   label=m_label, color=palette[m_idx % len(palette)], alpha=0.88)
    ax_bar.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["closed\n(E=0,I=0)", "greedy\n(E=0,I=1)", "chaos\n(E=1,I=0)", "entropic\n(E=1,I=1)"], fontsize=9)
    ax_bar.set_title("Cross-Frontier Final Retained Fitness %\n(2×2 Factorial Comparison)")
    ax_bar.set_ylabel("Final Retained Active Fitness %")
    ax_bar.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Figure 4 — Cross-Frontier Agent Replication: Gemini 4 Neon, Claude Opus 5.5, and GPT 6.3 Astra",
                 fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return frontier_summary


def compute_primary_stats(
    by_arm: dict[str, dict[int, list[dict[str, Any]]]],
    env: PerishableRegimeEnv,
) -> dict[str, Any]:
    arm_summaries: dict[str, Any] = {}
    best_by_arm: dict[str, list[float]] = {}
    asts_by_arm: dict[str, list[float]] = {}

    for arm_id, seeds_map in by_arm.items():
        bests, currs, asts, breaks, loops, behs, coss, zlibs = [], [], [], [], [], [], [], []
        for _, chain in sorted(seeds_map.items()):
            last = chain[-1]
            bests.append(float(last["best_fitness_pct"]))
            currs.append(float(last["active_fitness_pct"]))
            asts.append(float(last["cumulative_unique_asts"]))
            breaks.append(100.0 * sum(1 for r in chain if not r["valid_code"]) / max(1, len(chain)))
            v_recs = [r for r in chain if r["valid_code"] and r.get("beh_dist_10") is not None]
            loops.append(100.0 * sum(1 for r in v_recs if r["exact_loop"]) / max(1, len(v_recs)))
            behs.append(float(np.mean([float(r["beh_dist_10"]) for r in v_recs])) if v_recs else 0.0)
            c_vals = [float(r["mem_cos_sim_prev"]) for r in chain if r.get("compacted_this_turn") and r.get("mem_cos_sim_prev") is not None]
            z_vals = [float(r["mem_zlib_ratio"]) for r in chain if r.get("compacted_this_turn") and r.get("mem_zlib_ratio")]
            if c_vals:
                coss.append(float(np.mean(c_vals)))
            if z_vals:
                zlibs.append(float(np.mean(z_vals)))

        best_by_arm[arm_id] = bests
        asts_by_arm[arm_id] = asts
        arm_summaries[arm_id] = {
            "n_seeds": len(bests),
            "best_fitness_mean": round(float(np.mean(bests)), 2),
            "best_fitness_sd": round(float(np.std(bests)), 2),
            "best_profit_mean": round(float(env.j_naive + (np.mean(bests) / 100.0) * (env.j_oracle - env.j_naive)), 1),
            "final_curr_fitness_mean": round(float(np.mean(currs)), 2),
            "final_curr_fitness_sd": round(float(np.std(currs)), 2),
            "unique_asts_mean": round(float(np.mean(asts)), 2),
            "unique_asts_sd": round(float(np.std(asts)), 2),
            "syntax_breakage_pct": round(float(np.mean(breaks)), 2),
            "exact_loop_pct": round(float(np.mean(loops)), 2),
            "mean_beh_dist_10": round(float(np.mean(behs)), 4),
            "mean_mem_cos_sim": round(float(np.mean(coss)), 4) if coss else None,
            "mean_mem_zlib_ratio": round(float(np.mean(zlibs)), 4) if zlibs else None,
        }

    tests_out: dict[str, Any] = {}
    comparisons = [
        ("arm6_vs_arm4_hightemp_control", "entropic_discovery", "hightemp_verifier"),
        ("arm6_vs_arm3_greedy_verifier", "entropic_discovery", "greedy_verifier"),
        ("arm6_vs_arm5_chaos_drift", "entropic_discovery", "chaos_drift"),
        ("arm7_vs_arm6_anomaly_memory", "entropic_anomaly_mem", "entropic_discovery"),
    ]
    for name, a, b in comparisons:
        if a in best_by_arm and b in best_by_arm:
            xa, xb = best_by_arm[a], best_by_arm[b]
            u_stat, p_val = stats.mannwhitneyu(xa, xb, alternative="greater")
            t_stat, t_pval = stats.ttest_ind(xa, xb, equal_var=False)
            tests_out[name] = {
                "diff_fitness_pct": round(float(np.mean(xa) - np.mean(xb)), 2),
                "mann_whitney_u": float(u_stat),
                "mann_whitney_p_one_sided": round(float(p_val), 5),
                "welch_t": round(float(t_stat), 3),
                "welch_p_two_sided": round(float(t_pval), 5),
            }

    if all(k in arm_summaries for k in ("closed_det", "greedy_verifier", "chaos_drift", "entropic_discovery")):
        c00 = arm_summaries["closed_det"]["best_fitness_mean"]
        c01 = arm_summaries["greedy_verifier"]["best_fitness_mean"]
        c10 = arm_summaries["chaos_drift"]["best_fitness_mean"]
        c11 = arm_summaries["entropic_discovery"]["best_fitness_mean"]
        tests_out["factorial_2x2_interaction_pct"] = round((c11 - c01) - (c10 - c00), 2)

    return {
        "env_anchors": {
            "j_naive": round(env.j_naive, 2),
            "j_static_hill": round(env.j_static_hill, 2),
            "j_linear_moat": round(env.j_linear_moat, 2),
            "j_pulsing": round(env.j_pulsing, 2),
            "j_oracle": round(env.j_oracle, 2),
        },
        "arms": arm_summaries,
        "hypothesis_tests": tests_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True, help="Primary 7-arm JSONL file")
    ap.add_argument("--primary-title", default="DeepSeek-V4.1-Flash, Exact Logit Temp, S=5 × T=60")
    ap.add_argument("--neon", default="")
    ap.add_argument("--opus", default="")
    ap.add_argument("--astra", default="")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--report-out", default="runs/analysis_report.json")
    args = ap.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    env = PerishableRegimeEnv()

    primary_recs = load_records(args.primary)
    by_arm = group_chains(primary_recs)

    plot_figure1(by_arm, env, os.path.join(args.fig_dir, "fig1_collapse_discovery_trajectories.png"), args.primary_title)
    plot_figure2(by_arm, os.path.join(args.fig_dir, "fig2_white_noise_vs_world_friction.png"), args.primary_title)
    plot_figure3(by_arm, os.path.join(args.fig_dir, "fig3_sensory_deprivation_compaction.png"), args.primary_title)

    report = compute_primary_stats(by_arm, env)

    frontier_inputs = [
        ("Gemini 4 Neon", args.neon),
        ("Claude Opus 5.5", args.opus),
        ("GPT 6.3 Astra", args.astra),
    ]
    frontier_present = [(lbl, p) for lbl, p in frontier_inputs if p and os.path.exists(p)]
    if frontier_present:
        report["frontier_3model"] = plot_figure4_frontier(
            frontier_present,
            env,
            os.path.join(args.fig_dir, "fig4_frontier_3model_generalization.png"),
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Analysis report written to", args.report_out)


if __name__ == "__main__":
    main()
