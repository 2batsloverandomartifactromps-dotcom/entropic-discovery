"""Experimental Arm Definitions: 7 Core Arms + 6 Mechanistic Entropy & Incentive Ablations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArmSpec:
    num: int
    arm_id: str
    temp: float
    exogenous_entropy: bool
    incentive_ratchet: bool
    anomaly_compaction: bool
    description: str
    # Extended mechanistic ablation knobs (defaults preserve exact core 7-arm semantics)
    telemetry_window: int = 8
    telemetry_mode: str = "peak_variance"   # "peak_variance" | "random_window" | "placebo_shuffled"
    incentive_mode: str = "none"            # "none" | "elitist_scalar" | "score_no_ratchet" | "binary_1bit_ratchet" | "noisy_2ep_ratchet"

    def __post_init__(self) -> None:
        if self.incentive_mode == "none" and self.incentive_ratchet:
            object.__setattr__(self, "incentive_mode", "elitist_scalar")


ARMS: dict[str, ArmSpec] = {
    # --- Core 7-Arm Matrix ---
    "closed_det": ArmSpec(
        num=1,
        arm_id="closed_det",
        temp=0.2,
        exogenous_entropy=False,
        incentive_ratchet=False,
        anomaly_compaction=False,
        description="Baseline collapse: low temp, no world traces, no reward ratchet.",
        incentive_mode="none",
    ),
    "closed_hightemp": ArmSpec(
        num=2,
        arm_id="closed_hightemp",
        temp=1.15,
        exogenous_entropy=False,
        incentive_ratchet=False,
        anomaly_compaction=False,
        description="Unratcheted high temp: compaction denoises logit jitter back to modal priors.",
        incentive_mode="none",
    ),
    "greedy_verifier": ArmSpec(
        num=3,
        arm_id="greedy_verifier",
        temp=0.2,
        exogenous_entropy=False,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Verifier-only trap: scalar reward + ratchet climbs local static hill and stalls.",
        incentive_mode="elitist_scalar",
    ),
    "hightemp_verifier": ArmSpec(
        num=4,
        arm_id="hightemp_verifier",
        temp=1.15,
        exogenous_entropy=False,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Crucial control: internal logit noise (tau=1.15) + scalar reward ratchet, zero world traces.",
        incentive_mode="elitist_scalar",
    ),
    "chaos_drift": ArmSpec(
        num=5,
        arm_id="chaos_drift",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=False,
        anomaly_compaction=False,
        description="Unratcheted exogenous entropy: live 8-tick shock telemetry, zero reward selection gradient.",
        incentive_mode="none",
    ),
    "entropic_discovery": ArmSpec(
        num=6,
        arm_id="entropic_discovery",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Full thesis: exogenous 8-tick world anomalies + scalar reward elitist ratchet.",
        incentive_mode="elitist_scalar",
    ),
    "entropic_anomaly_mem": ArmSpec(
        num=7,
        arm_id="entropic_anomaly_mem",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=True,
        description="Arm 6 + anomaly-preserving compactor (reserves ~60/250 tokens for unexplained anomalies/failures).",
        incentive_mode="elitist_scalar",
    ),

    # --- Mechanistic Ablation Suite (Entropy Dose/Causality & Incentive Design Spectrum) ---
    "placebo_entropy": ArmSpec(
        num=8,
        arm_id="placebo_entropy",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Non-causal placebo telemetry: 8-tick table from fixed dummy policy with shuffled outcomes + elitist ratchet.",
        telemetry_window=8,
        telemetry_mode="placebo_shuffled",
        incentive_mode="elitist_scalar",
    ),
    "thin_2tick_entropy": ArmSpec(
        num=9,
        arm_id="thin_2tick_entropy",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Dose-response thin telemetry: only 2 random causal ticks per turn + elitist scalar ratchet.",
        telemetry_window=2,
        telemetry_mode="random_window",
        incentive_mode="elitist_scalar",
    ),
    "random_8tick_entropy": ArmSpec(
        num=10,
        arm_id="random_8tick_entropy",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Uniform 8-tick causal window (vs peak-variance anomaly indexing) + elitist scalar ratchet.",
        telemetry_window=8,
        telemetry_mode="random_window",
        incentive_mode="elitist_scalar",
    ),
    "score_only_no_ratchet": ArmSpec(
        num=11,
        arm_id="score_only_no_ratchet",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=False,
        anomaly_compaction=False,
        description="Scalar profit revealed in prompt + 8-tick telemetry, WITHOUT external code ratchet (tests voluntary self-reversion).",
        telemetry_window=8,
        telemetry_mode="peak_variance",
        incentive_mode="score_no_ratchet",
    ),
    "binary_1bit_ratchet": ArmSpec(
        num=12,
        arm_id="binary_1bit_ratchet",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="1-bit ordinal verifier (IMPROVED vs WORSE only, scalar magnitude hidden) + elitist ratchet + 8-tick telemetry.",
        telemetry_window=8,
        telemetry_mode="peak_variance",
        incentive_mode="binary_1bit_ratchet",
    ),
    "noisy_2ep_ratchet": ArmSpec(
        num=13,
        arm_id="noisy_2ep_ratchet",
        temp=0.2,
        exogenous_entropy=True,
        incentive_ratchet=True,
        anomaly_compaction=False,
        description="Stochastic 2-episode mini-batch verifier + elitist ratchet + 8-tick telemetry (tests noisy RL/A-B reward robustness).",
        telemetry_window=8,
        telemetry_mode="peak_variance",
        incentive_mode="noisy_2ep_ratchet",
    ),
}

ALL_7_ARM_IDS: list[str] = [
    "closed_det",
    "closed_hightemp",
    "greedy_verifier",
    "hightemp_verifier",
    "chaos_drift",
    "entropic_discovery",
    "entropic_anomaly_mem",
]
CORE_6_ARM_IDS: list[str] = ALL_7_ARM_IDS[:6]
FRONTIER_2X2_ARM_IDS: list[str] = [
    "closed_det",
    "greedy_verifier",
    "chaos_drift",
    "entropic_discovery",
]
MECHANISTIC_ABLATION_ARM_IDS: list[str] = [
    "placebo_entropy",
    "thin_2tick_entropy",
    "random_8tick_entropy",
    "score_only_no_ratchet",
    "binary_1bit_ratchet",
    "noisy_2ep_ratchet",
]
