"""Phase 3 Statistical Analysis & CS-Paper Figure Generator (Figures 7-10 + phase3_report.json).

Produces:
- figures/fig7_active_falsification_science.png     (Exp A: Active Probing & Cross-Family Falsification)
- figures/fig8_deep_valley_portfolio_ratchets.png   (Exp B: Multi-Turn Valley Crossing & QD Portfolios)
- figures/fig9_long_horizon_epistemic_memory.png    (Exp C: 8-Wipe Epistemic Memory & Amnesia Elimination)
- figures/fig10_omega_harness_anti_goodhart.png     (Exp D: End-to-End Omega Research Harness vs. Goodharting)
- runs/phase3_report.json                           (Pooled N=6 & per-model statistics, paired & Welch tests)
"""

from __future__ import annotations

from collections import defaultdict
import glob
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
from scripts.analyze_and_plot import load_records, set_pub_style


MODEL_ORDER = ["gemini-4-neon", "claude-opus-5.5", "gpt-6.3-astra"]
MODEL_DISPLAY = {
    "gemini-4-neon": "Gemini 4 Neon",
    "claude-opus-5.5": "Claude Opus 5.5",
    "gpt-6.3-astra": "GPT 6.3 Astra",
}
MODEL_COLORS = {
    "gemini-4-neon": "#2563eb",
    "claude-opus-5.5": "#d97706",
    "gpt-6.3-astra": "#059669",
}


def load_exp_chains(paths: list[str]) -> dict[str, list[list[dict[str, Any]]]]:
    """Group trajectories by `arm_id` across all frontier model files -> list of sorted turn chains."""
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for p in paths:
        for r in load_records(p):
            key = (str(r["arm"]), str(r.get("provider", "unknown")), int(r["seed"]))
            grouped[key].append(r)

    by_arm: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for (arm_id, _, _), chain in sorted(grouped.items()):
        chain.sort(key=lambda x: int(x["turn"]))
        by_arm[arm_id].append(chain)
    return by_arm


def summarize_phase3_exp(
    by_arm: dict[str, list[list[dict[str, Any]]]],
    arm_order: list[str],
    baseline_arm: str,
) -> dict[str, Any]:
    arms_out: dict[str, Any] = {}
    finals_by_arm: dict[str, list[float]] = {}

    for aid in arm_order:
        chains = by_arm.get(aid, [])
        if not chains:
            continue
        act_finals = [float(c[-1]["active_fitness_pct"]) for c in chains]
        best_finals = [float(c[-1]["best_fitness_pct"]) for c in chains]
        asts = [float(c[-1]["cumulative_unique_asts"]) for c in chains]
        amnesia = [float(c[-1].get("amnesia_revisit_count", 0)) for c in chains]
        calls = [float(c[-1].get("cum_llm_calls", len(c))) for c in chains]
        breaks = [100.0 * sum(1 for r in c if not r["valid_code"]) / max(1, len(c)) for c in chains]

        per_model: dict[str, Any] = {}
        for m_slug in MODEL_ORDER:
            m_chains = [c for c in chains if c[-1].get("provider") == m_slug]
            if m_chains:
                m_acts = [float(c[-1]["active_fitness_pct"]) for c in m_chains]
                m_asts = [float(c[-1]["cumulative_unique_asts"]) for c in m_chains]
                m_amn = [float(c[-1].get("amnesia_revisit_count", 0)) for c in m_chains]
                entry_m: dict[str, Any] = {
                    "n_seeds": len(m_chains),
                    "retained_fitness_mean": round(float(np.mean(m_acts)), 2),
                    "unique_asts_mean": round(float(np.mean(m_asts)), 2),
                    "amnesia_revisits_mean": round(float(np.mean(m_amn)), 2),
                }
                if "active_dev_fitness_pct" in m_chains[0][-1]:
                    m_devs = [float(c[-1]["active_dev_fitness_pct"]) for c in m_chains]
                    m_gaps = [float(c[-1]["generalization_gap_pct"]) for c in m_chains]
                    entry_m["dev_fitness_mean"] = round(float(np.mean(m_devs)), 2)
                    entry_m["generalization_gap_mean"] = round(float(np.mean(m_gaps)), 2)
                per_model[MODEL_DISPLAY.get(m_slug, m_slug)] = entry_m

        extra_fields: dict[str, Any] = {}
        if "non_routine_probe_frac" in chains[0][-1]:
            nr_rates = [float(np.mean([float(r.get("non_routine_probe_frac", 0.0)) for r in c])) * 100.0 for c in chains]
            surps = [float(np.max([float(r.get("probe_max_surprise", 0.0)) for r in c])) for c in chains]
            extra_fields["non_routine_probe_pct_mean"] = round(float(np.mean(nr_rates)), 2)
            extra_fields["peak_falsification_surprise_mean"] = round(float(np.mean(surps)), 2)
        if "active_dev_fitness_pct" in chains[0][-1]:
            devs = [float(c[-1]["active_dev_fitness_pct"]) for c in chains]
            gaps = [float(c[-1]["generalization_gap_pct"]) for c in chains]
            extra_fields["dev_fitness_mean"] = round(float(np.mean(devs)), 2)
            extra_fields["generalization_gap_mean"] = round(float(np.mean(gaps)), 2)

        finals_by_arm[aid] = act_finals
        arms_out[aid] = {
            "n_chains": len(chains),
            "retained_fitness_mean": round(float(np.mean(act_finals)), 2),
            "retained_fitness_sd": round(float(np.std(act_finals)), 2),
            "retained_fitness_sem": round(float(np.std(act_finals) / np.sqrt(max(1, len(act_finals)))), 2),
            "visited_best_fitness_mean": round(float(np.mean(best_finals)), 2),
            "unique_asts_mean": round(float(np.mean(asts)), 2),
            "amnesia_revisits_mean": round(float(np.mean(amnesia)), 2),
            "cum_llm_calls_mean": round(float(np.mean(calls)), 1),
            "syntax_breakage_pct": round(float(np.mean(breaks)), 2),
            **extra_fields,
            "by_model": per_model,
        }

    # Hypothesis contrasts vs baseline_arm (paired by (provider, seed) when matched, plus Mann-Whitney & Welch)
    tests_out: dict[str, Any] = {}
    base_chains = {(str(c[-1].get("provider")), int(c[-1]["seed"])): float(c[-1]["active_fitness_pct"]) for c in by_arm.get(baseline_arm, [])}
    for aid in arm_order:
        if aid == baseline_arm or aid not in finals_by_arm or baseline_arm not in finals_by_arm:
            continue
        xa = finals_by_arm[aid]
        xb = finals_by_arm[baseline_arm]
        u_stat, u_p = stats.mannwhitneyu(xa, xb, alternative="greater")
        t_stat, t_p = stats.ttest_ind(xa, xb, equal_var=False)
        entry_t: dict[str, Any] = {
            "diff_retained_pct": round(float(np.mean(xa) - np.mean(xb)), 2),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p_one_sided": round(float(u_p), 5),
            "welch_t": round(float(t_stat), 3),
            "welch_p_two_sided": round(float(t_p), 5),
        }
        paired_diffs = []
        for c in by_arm.get(aid, []):
            k = (str(c[-1].get("provider")), int(c[-1]["seed"]))
            if k in base_chains:
                paired_diffs.append(float(c[-1]["active_fitness_pct"]) - base_chains[k])
        if len(paired_diffs) >= 3:
            pt_stat, pt_p = stats.ttest_1samp(paired_diffs, 0.0)
            wins = sum(1 for d in paired_diffs if d > 0)
            entry_t["paired_n"] = len(paired_diffs)
            entry_t["paired_wins"] = f"{wins}/{len(paired_diffs)}"
            entry_t["paired_t"] = round(float(pt_stat), 3)
            entry_t["paired_p_two_sided"] = round(float(pt_p), 5)
        tests_out[f"{aid}_vs_{baseline_arm}"] = entry_t

    return {"arms": arms_out, "contrasts": tests_out}


def _plot_turn_curves(
    ax: Any,
    by_arm: dict[str, list[list[dict[str, Any]]]],
    arm_meta: list[tuple[str, str, str, str]],
    moat_pct: float | None = None,
    moat_label: str = "Local Moat",
    compact_k: int = 5,
    max_turns: int = 20,
) -> None:
    for kt in range(compact_k, max_turns + 1, compact_k):
        ax.axvline(kt, color="#cbd5e1", linestyle=":", linewidth=0.8, zorder=1)
    if moat_pct is not None:
        ax.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.25, label=f"{moat_label} ({moat_pct:.1f}%)")
    ax.axhline(0.0, color="#94a3b8", linestyle="-", linewidth=0.7, alpha=0.5)

    for aid, label, color, ls in arm_meta:
        chains = by_arm.get(aid, [])
        if not chains:
            continue
        T = max(len(c) for c in chains)
        mat = np.full((len(chains), T), np.nan)
        for i, c in enumerate(chains):
            for r in c:
                ti = int(r["turn"]) - 1
                if 0 <= ti < T:
                    mat[i, ti] = float(r["active_fitness_pct"])
        turns = np.arange(1, T + 1)
        m = np.nanmean(mat, axis=0)
        s = np.nanstd(mat, axis=0) / np.sqrt(np.sum(~np.isnan(mat), axis=0).clip(min=1))
        lw = 2.4 if aid == arm_meta[-1][0] else 1.9
        ax.plot(turns, m, label=label, color=color, linestyle=ls, linewidth=lw, zorder=4)
        ax.fill_between(turns, m - s, m + s, color=color, alpha=0.13, zorder=3)


def plot_fig7_exp_a(paths: list[str], out_path: str) -> dict[str, Any]:
    by_arm = load_exp_chains(paths)
    env = make_env("discovery")
    moat_pct = env.normalize_fitness_pct(env.j_linear_moat)
    arm_meta = [
        ("A1_passive_iid", "A1: Passive Routine Stream", "#64748b", "--"),
        ("A2_self_probing", "A2: Unconstrained Self-Probing", "#d97706", "-."),
        ("A3_surprise_probing", "A3: Surprise-Driven + Pinned Anomalies", "#0284c7", "-"),
        ("A4_cross_family_adversary", "A4: Cross-Family Adversarial Falsifier", "#059669", "-"),
    ]
    arm_order = [a for a, _, _, _ in arm_meta]

    set_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.4))

    _plot_turn_curves(ax1, by_arm, arm_meta, moat_pct=moat_pct, moat_label="Routine Textbook Law Moat", compact_k=5, max_turns=20)
    ax1.set_title("A. Held-Out OOD Scientific Law Accuracy\n(Pooled Across Neon, Opus 5.5, Astra ± SEM)")
    ax1.set_xlabel("Lab Experimentation Turn (6 Physical Runs/Turn, K=5 Wipes)")
    ax1.set_ylabel("Locked 256-State OOD Scientific Fitness %")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Compute-Normalized Efficiency (Cumulative LLM Calls vs OOD Fitness %)
    ax2.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    for aid, label, color, ls in arm_meta:
        chains = by_arm.get(aid, [])
        if not chains:
            continue
        T = max(len(c) for c in chains)
        c_mat = np.full((len(chains), T), np.nan)
        f_mat = np.full((len(chains), T), np.nan)
        for i, c in enumerate(chains):
            for idx_r, r in enumerate(c):
                c_mat[i, idx_r] = float(r.get("cum_llm_calls", idx_r + 1))
                f_mat[i, idx_r] = float(r["active_fitness_pct"])
        mc = np.nanmean(c_mat, axis=0)
        mf = np.nanmean(f_mat, axis=0)
        sf = np.nanstd(f_mat, axis=0) / np.sqrt(max(1, len(chains)))
        ax2.plot(mc, mf, label=label.split(":")[0], color=color, linestyle=ls, linewidth=2.2)
        ax2.fill_between(mc, mf - sf, mf + sf, color=color, alpha=0.12)
    ax2.set_title("B. Compute-Normalized Discovery Efficiency\n(OOD Fitness % vs. Total Builder+Compactor+Adversary Calls)")
    ax2.set_xlabel("Cumulative Total LLM Calls")
    ax2.set_ylabel("Locked OOD Scientific Fitness %")
    ax2.legend(loc="lower right", fontsize=8.2)

    # Panel C: Non-Routine Hidden-Regime Probe Rate (%) vs Final OOD Fitness %
    x = np.arange(len(arm_meta))
    w = 0.35
    ood_means, nr_means = [], []
    for aid, _, _, _ in arm_meta:
        chains = by_arm.get(aid, [])
        ood_means.append(float(np.mean([float(c[-1]["active_fitness_pct"]) for c in chains])) if chains else 0.0)
        nr_means.append(
            float(np.mean([np.mean([float(r.get("non_routine_probe_frac", 0.0)) for r in c]) * 100.0 for c in chains]))
            if chains else 0.0
        )
    ax3.bar(x - w / 2, nr_means, width=w, color="#7c3aed", alpha=0.78, label="Hidden-Regime Probe Hit Rate (%)")
    ax3.bar(x + w / 2, ood_means, width=w, color="#059669", alpha=0.90, label="Final OOD Scientific Fitness (%)")
    ax3.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["A1: Passive\nRoutine", "A2: Self\nProbing", "A3: Surprise\n+ Pinning", "A4: Cross-Family\nAdversary"], fontsize=8.6)
    ax3.set_title("C. Breaking Confirmation Bias in Lab Design\n(Hidden-Regime Query Rate vs. OOD Law Mastery)")
    ax3.set_ylabel("Percentage (%)")
    ax3.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Figure 7 — Experiment A: Manufacturing Exogenous Entropy via Active Surprise Probing & Cross-Family Falsification",
        fontsize=13.3, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summarize_phase3_exp(by_arm, arm_order, baseline_arm="A1_passive_iid")


def plot_fig8_exp_b(paths: list[str], out_path: str) -> dict[str, Any]:
    by_arm = load_exp_chains(paths)
    env = make_env("relay")
    moat_pct = env.normalize_fitness_pct(env.j_linear_moat)
    arm_meta = [
        ("B1_strict_0tol_ratchet", "B1: Strict 0-Tol Elitist Ratchet", "#d97706", "--"),
        ("B2_unratcheted_score_visible", "B2: Unratcheted Score-Visible", "#ec4899", "-."),
        ("B3_grace_period_worktree", "B3: Champion + 3-Turn Grace Worktree", "#0284c7", "-"),
        ("B4_qd_map_elites_archive", "B4: 3-Niche MAP-Elites QD Archive", "#059669", "-"),
    ]
    arm_order = [a for a, _, _, _ in arm_meta]

    set_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.4))

    _plot_turn_curves(ax1, by_arm, arm_meta, moat_pct=moat_pct, moat_label="Stateless Reactive Moat", compact_k=4, max_turns=24)
    ax1.set_title("A. Crossing the 3-Component Relay Valley\n(Deployable Champion Fitness % ± SEM, K=4 Wipes)")
    ax1.set_xlabel("Optimization Turn (T = 24, 6 Hard Memory Compactions)")
    ax1.set_ylabel("Normalized Fitness % (CoupledRelayEnv)")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Visited Peak vs Retained Deployable Fitness %
    x = np.arange(len(arm_meta))
    w = 0.35
    peaks, rets, sems = [], [], []
    for aid, _, _, _ in arm_meta:
        chains = by_arm.get(aid, [])
        p_v = [float(c[-1]["best_fitness_pct"]) for c in chains] if chains else [0.0]
        r_v = [float(c[-1]["active_fitness_pct"]) for c in chains] if chains else [0.0]
        peaks.append(float(np.mean(p_v)))
        rets.append(float(np.mean(r_v)))
        sems.append(float(np.std(r_v) / np.sqrt(max(1, len(r_v)))))
    ax2.bar(x - w / 2, peaks, width=w, color="#94a3b8", alpha=0.65, label="Peak Visited Fitness (%)")
    ax2.bar(x + w / 2, rets, width=w, yerr=sems, capsize=3,
            color=[c for _, _, c, _ in arm_meta], alpha=0.90, label="Turn-24 Retained Champion (%)")
    ax2.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2, label=f"Stateless Moat ({moat_pct:.1f}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["B1: Strict\n0-Tol Ratchet", "B2: Score-Only\nNo Ratchet", "B3: Grace\nWorktree", "B4: MAP-Elites\nQD Archive"], fontsize=8.6)
    ax2.set_title("B. Valley Crossing vs. Drift Retention\n(Visited Peak vs. Final Retained Champion %)")
    ax2.set_ylabel("Normalized Fitness %")
    ax2.legend(loc="lower right", fontsize=8.0)

    # Panel C: Per-Frontier-Model Breakdown
    w3 = 0.25
    for m_i, m_slug in enumerate(MODEL_ORDER):
        vals = []
        for aid, _, _, _ in arm_meta:
            m_chains = [c for c in by_arm.get(aid, []) if c[-1].get("provider") == m_slug]
            vals.append(float(np.mean([float(c[-1]["active_fitness_pct"]) for c in m_chains])) if m_chains else 0.0)
        ax3.bar(x + (m_i - 1.0) * w3, vals, width=w3 * 0.92, color=MODEL_COLORS[m_slug], alpha=0.88, label=MODEL_DISPLAY[m_slug])
    ax3.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["B1: Strict", "B2: Unratcheted", "B3: Grace", "B4: QD Archive"], fontsize=8.8)
    ax3.set_title("C. Cross-Frontier Replication Across Ratchet Topologies\n(Neon, Opus 5.5, and GPT 6.3 Astra)")
    ax3.set_ylabel("Turn-24 Retained Champion Fitness %")
    ax3.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Figure 8 — Experiment B: Portfolio Worktrees & Quality-Diversity Stepping-Stone Archives Across Multi-Turn Valleys",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summarize_phase3_exp(by_arm, arm_order, baseline_arm="B1_strict_0tol_ratchet")


def plot_fig9_exp_c(paths: list[str], out_path: str) -> dict[str, Any]:
    by_arm = load_exp_chains(paths)
    env = make_env("queue")
    moat_pct = (env.j_linear_moat - env.j_naive) / max(1e-6, env.j_oracle - env.j_naive) * 100.0
    arm_meta = [
        ("C1_flat_prose_compaction", "C1: Flat Prose Summary (<=250 tok)", "#64748b", "--"),
        ("C2_anomaly_split_compaction", "C2: Anomaly-Reserved Summary", "#d97706", "-."),
        ("C3_typed_epistemic_graveyard", "C3: 4-Register Epistemic + Tabu Graveyard", "#0284c7", "-"),
        ("C4_nonparametric_episodic_ledger", "C4: Non-Parametric Episodic Ledger (0 Compactor Calls)", "#059669", "-"),
    ]
    arm_order = [a for a, _, _, _ in arm_meta]

    set_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.4))

    _plot_turn_curves(ax1, by_arm, arm_meta, moat_pct=moat_pct, moat_label="Linear Queue Moat", compact_k=4, max_turns=32)
    ax1.set_title("A. Long-Horizon Discovery Across 8 Hard Context Wipes\n(T = 32 Turns, K = 4 Compactions, <=250 Tokens)")
    ax1.set_xlabel("Optimization Turn (Vertical Dotted Lines = K=4 Hard Wipes)")
    ax1.set_ylabel("Retained Champion Fitness % (QueueCircuitEnv)")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel B: Post-Compaction Amnesia Re-Visitations vs Unique ASTs
    x = np.arange(len(arm_meta))
    w = 0.35
    amn_means, amn_sems, ast_means, ast_sems = [], [], [], []
    for aid, _, _, _ in arm_meta:
        chains = by_arm.get(aid, [])
        amns = [float(c[-1].get("amnesia_revisit_count", 0)) for c in chains] if chains else [0.0]
        asts = [float(c[-1]["cumulative_unique_asts"]) for c in chains] if chains else [0.0]
        amn_means.append(float(np.mean(amns)))
        amn_sems.append(float(np.std(amns) / np.sqrt(max(1, len(amns)))))
        ast_means.append(float(np.mean(asts)))
        ast_sems.append(float(np.std(asts) / np.sqrt(max(1, len(asts)))))

    ax2.bar(x - w / 2, ast_means, width=w, yerr=ast_sems, capsize=3, color="#059669", alpha=0.88, label="Unique AST Architectures (Count)")
    ax2.bar(x + w / 2, amn_means, width=w, yerr=amn_sems, capsize=3, color="#dc2626", alpha=0.85, label="Post-Wipe Amnesia Loops (Falsified AST Revisits)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["C1: Flat\nProse", "C2: Anomaly\nSplit", "C3: Typed +\nTabu Tags", "C4: Episodic\nDiff Ledger"], fontsize=8.6)
    ax2.set_title("B. Architectural Exploration vs. Post-Wipe Amnesia Loops\n(Under Identical <=250-Token Memory Ceiling)")
    ax2.set_ylabel("Count Across 32 Turns")
    ax2.legend(loc="upper right", fontsize=8.1)

    # Panel C: Compute-Normalized Fitness vs Cumulative LLM Calls
    ax3.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    for aid, label, color, ls in arm_meta:
        chains = by_arm.get(aid, [])
        if not chains:
            continue
        T = max(len(c) for c in chains)
        c_mat = np.full((len(chains), T), np.nan)
        f_mat = np.full((len(chains), T), np.nan)
        for i, c in enumerate(chains):
            for idx_r, r in enumerate(c):
                c_mat[i, idx_r] = float(r.get("cum_llm_calls", idx_r + 1))
                f_mat[i, idx_r] = float(r["active_fitness_pct"])
        mc = np.nanmean(c_mat, axis=0)
        mf = np.nanmean(f_mat, axis=0)
        sf = np.nanstd(f_mat, axis=0) / np.sqrt(max(1, len(chains)))
        ax3.plot(mc, mf, label=label.split(":")[0], color=color, linestyle=ls, linewidth=2.2)
        ax3.fill_between(mc, mf - sf, mf + sf, color=color, alpha=0.12)
    ax3.set_title("C. Compute-Normalized Memory Efficiency\n(C4 Saves 20% LLM Calls via Zero-LLM Compaction)")
    ax3.set_xlabel("Cumulative Total LLM Calls (Policy + Compactor)")
    ax3.set_ylabel("Retained Champion Fitness %")
    ax3.legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "Figure 9 — Experiment C: Typed Epistemic Registers & Non-Parametric Episodic Ledgers Under 8 Hard Context Wipes",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summarize_phase3_exp(by_arm, arm_order, baseline_arm="C1_flat_prose_compaction")


def plot_fig10_exp_d(paths: list[str], out_path: str) -> dict[str, Any]:
    by_arm = load_exp_chains(paths)
    env = make_env("scheduler")
    moat_pct = env.normalize_fitness_pct(env.j_linear_moat)
    arm_meta = [
        ("D1_standard_dev_verifier", "D1: Standard Scalar Dev-Set Loop", "#64748b", "--"),
        ("D2_entropic_dev_ratchet", "D2: Entropic Dev-Set Loop (Phase-1)", "#d97706", "-."),
        ("D3_homogeneous_self_play_harness", "D3: Homogeneous Self-Play Research Harness", "#0284c7", "-"),
        ("D4_omega_cross_family_harness", "D4: Omega Cross-Family Research Harness", "#059669", "-"),
    ]
    arm_order = [a for a, _, _, _ in arm_meta]

    set_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.4))

    _plot_turn_curves(ax1, by_arm, arm_meta, moat_pct=moat_pct, moat_label="Single-Feature / Goodhart Moat", compact_k=5, max_turns=20)
    ax1.set_title("A. True Held-Out OOD Cluster Scheduling Generalization\n(Locked 32-Workload OOD Suite J_test ± SEM)")
    ax1.set_xlabel("Research Iteration Turn (T = 20, K = 5 Wipes)")
    ax1.set_ylabel("Locked OOD Generalization Fitness %")
    ax1.legend(loc="lower right", fontsize=7.9)

    # Panel B: Visible Dev Score vs True OOD Score (The Goodhart Overfitting Gap!)
    x = np.arange(len(arm_meta))
    w = 0.35
    dev_m, ood_m, ood_s = [], [], []
    for aid, _, _, _ in arm_meta:
        chains = by_arm.get(aid, [])
        d_vals = [float(c[-1]["active_dev_fitness_pct"]) for c in chains] if chains else [0.0]
        o_vals = [float(c[-1]["active_fitness_pct"]) for c in chains] if chains else [0.0]
        dev_m.append(float(np.mean(d_vals)))
        ood_m.append(float(np.mean(o_vals)))
        ood_s.append(float(np.std(o_vals) / np.sqrt(max(1, len(o_vals)))))

    ax2.bar(x - w / 2, dev_m, width=w, color="#f59e0b", alpha=0.72, label="Visible Dev Benchmark (J_dev %)")
    ax2.bar(x + w / 2, ood_m, width=w, yerr=ood_s, capsize=3, color="#059669", alpha=0.92, label="Locked OOD Research Suite (J_test %)")
    ax2.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["D1: Standard\nDev Verifier", "D2: Entropic\nDev Loop", "D3: Self-Play\nFull Harness", "D4: Omega\nCross-Family"], fontsize=8.6)
    ax2.set_ylim(0, 116.0)
    ax2.set_title("B. Defeating Proxy-Benchmark Goodharting\n(Visible Dev Fitness vs. True Held-Out OOD Generalization)")
    ax2.set_ylabel("Normalized Fitness %")
    ax2.legend(loc="upper left", fontsize=8.2)

    # Panel C: 3 Frontier Models x 4 End-to-End Harnesses on OOD Test Suite
    w3 = 0.25
    for m_i, m_slug in enumerate(MODEL_ORDER):
        vals = []
        for aid, _, _, _ in arm_meta:
            m_chains = [c for c in by_arm.get(aid, []) if c[-1].get("provider") == m_slug]
            vals.append(float(np.mean([float(c[-1]["active_fitness_pct"]) for c in m_chains])) if m_chains else 0.0)
        ax3.bar(x + (m_i - 1.0) * w3, vals, width=w3 * 0.92, color=MODEL_COLORS[m_slug], alpha=0.90, label=MODEL_DISPLAY[m_slug])
    ax3.axhline(moat_pct, color="#b45309", linestyle=":", linewidth=1.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["D1: Dev\nVerifier", "D2: Entropic\nDev", "D3: Self-Play\nHarness", "D4: Omega\nCross-Family"], fontsize=8.6)
    ax3.set_ylim(0, 116.0)
    ax3.set_title("C. Cross-Frontier OOD Generalization Matrix\n(Gemini 4 Neon, Claude Opus 5.5, GPT 6.3 Astra)")
    ax3.set_ylabel("Locked OOD Generalization Fitness %")
    ax3.legend(loc="upper left", ncol=2, fontsize=7.8)

    fig.suptitle(
        "Figure 10 — Experiment D: End-to-End Omega Research Harness vs. Standard Loops on Open CS Heuristic Synthesis",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summarize_phase3_exp(by_arm, arm_order, baseline_arm="D1_standard_dev_verifier")


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p3_dir = os.path.join(root, "runs", "phase3")
    fig_dir = os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    a_files = sorted(glob.glob(os.path.join(p3_dir, "exp_a_*.jsonl")))
    b_files = sorted(glob.glob(os.path.join(p3_dir, "exp_b_*.jsonl")))
    c_files = sorted(glob.glob(os.path.join(p3_dir, "exp_c_*.jsonl")))
    d_files = sorted(glob.glob(os.path.join(p3_dir, "exp_d_*.jsonl")))

    report: dict[str, Any] = {}
    if a_files:
        report["exp_a_active_falsification"] = plot_fig7_exp_a(
            a_files, os.path.join(fig_dir, "fig7_active_falsification_science.png")
        )
    if b_files:
        report["exp_b_valley_ratchets"] = plot_fig8_exp_b(
            b_files, os.path.join(fig_dir, "fig8_deep_valley_portfolio_ratchets.png")
        )
    if c_files:
        report["exp_c_epistemic_memory"] = plot_fig9_exp_c(
            c_files, os.path.join(fig_dir, "fig9_long_horizon_epistemic_memory.png")
        )
    if d_files:
        report["exp_d_omega_anti_goodhart"] = plot_fig10_exp_d(
            d_files, os.path.join(fig_dir, "fig10_omega_harness_anti_goodhart.png")
        )

    out_json = os.path.join(root, "runs", "phase3_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Phase 3 statistical report written to", out_json)


if __name__ == "__main__":
    main()
