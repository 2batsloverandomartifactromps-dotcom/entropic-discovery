"""Unified Multi-Domain Control & Discovery Environment Registry."""

from __future__ import annotations

from typing import Any
from entropic_exp.env import PerishableRegimeEnv
from entropic_exp.envs.battery_env import BatteryGridEnv
from entropic_exp.envs.discovery_env import SymbolicLawDiscoveryEnv
from entropic_exp.envs.queue_env import QueueCircuitEnv
from entropic_exp.envs.relay_env import CoupledRelayEnv
from entropic_exp.envs.scheduler_env import DynamicDAGSchedulerEnv


SUPPORTED_DOMAINS = (
    "perishable",
    "queue",
    "battery",
    "discovery",
    "relay",
    "scheduler",
)


def make_env(domain: str = "perishable") -> Any:
    if domain == "perishable":
        return PerishableRegimeEnv()
    if domain == "queue":
        return QueueCircuitEnv()
    if domain == "battery":
        return BatteryGridEnv()
    if domain == "discovery":
        return SymbolicLawDiscoveryEnv()
    if domain == "relay":
        return CoupledRelayEnv()
    if domain == "scheduler":
        return DynamicDAGSchedulerEnv()
    raise ValueError(f"Unknown domain '{domain}'. Expected one of {SUPPORTED_DOMAINS}")
