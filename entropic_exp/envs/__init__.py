"""Unified Multi-Domain Control Environment Registry (`perishable`, `queue`, `battery`)."""

from __future__ import annotations

from typing import Any
from entropic_exp.env import PerishableRegimeEnv
from entropic_exp.envs.battery_env import BatteryGridEnv
from entropic_exp.envs.queue_env import QueueCircuitEnv


SUPPORTED_DOMAINS = ("perishable", "queue", "battery")


def make_env(domain: str = "perishable") -> Any:
    if domain == "perishable":
        return PerishableRegimeEnv()
    if domain == "queue":
        return QueueCircuitEnv()
    if domain == "battery":
        return BatteryGridEnv()
    raise ValueError(f"Unknown domain '{domain}'. Expected one of {SUPPORTED_DOMAINS}")
