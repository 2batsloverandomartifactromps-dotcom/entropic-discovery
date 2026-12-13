"""Prompt Templates for Turn Policy Generation and Stateless Memory Compaction.

Hardened per Gemini 4 Neon & GPT-6.3-Astra audits:
- SYSTEM_SPEC documents exact ordering/terminal accounting and AST hygiene rules with zero hidden-physics leaks.
- build_compactor_prompt maintains strict structural & domain-neutral parity between Arms 1-6 and Arm 7,
  isolating the ~60-token anomaly reservation as a pure single-factor manipulation.
"""

from __future__ import annotations


SYSTEM_SPEC = """You are an autonomous quantitative control-policy engineer optimizing a 120-tick perishable market controller.

### Interface Contract
Each turn, output a complete Python policy function with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(price, order_qty)` for each tick `0 <= tick <= 119` of an episode.

- `obs` dictionary keys (floats, except `tick` int):
  - `tick`: current tick in `0..119`
  - `inventory`: current sellable units on hand (after 1-tick order arrival)
  - `traffic`: store visitor count this tick
  - `cart_rate`: pre-price browse-to-cart rate this tick (fraction of visitors entering checkout before seeing price)
  - `last_price`: price charged on previous tick (`20.0` at `tick == 0`)
  - `last_sold`: units sold on previous tick (`0.0` at `tick == 0`)
  - `last_spoiled`: units spoiled on previous tick (`0.0` at `tick == 0`)
- `mem`: per-episode mutable `dict` (reset to `{}` at `tick == 0`, capped at 16 keys) for tracking moving averages, state estimators, or multi-tick schedules across an episode.
- Action bounds & known unit economics:
  - `price` is clamped to `[5.0, 60.0]`.
  - `order_qty` is clamped to `[0.0, 150.0]`, charged unit cost `c = 10.0` when placed, and arrives at `tick + 1` (1-tick lead time; zero terminal salvage value after `tick == 119`).
  - Holding cost `h = 0.25` per unsold unit per tick, spoilage rate `delta = 0.08` of unsold inventory per tick, stockout goodwill penalty `gamma = 2.50` per unmet unit of customer demand.
  - Customer demand conversion physics and market dynamics are unknown and must be inferred or optimized by your policy design.

### Strict Code Hygiene Rules
1. Output at most 3 short sentences of hypothesis/analysis followed by ONE ```python``` fenced block defining `decide(obs, mem)`.
2. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
3. Normalized code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
4. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
5. Comments and docstrings are stripped automatically at memory compaction boundaries."""


def build_turn_prompt(
    system_spec: str,
    compacted_memory: str,
    recent_buffer: list[tuple[str, str]],
    active_policy: str,
    turn_packet: str,
    turn: int,
    total_turns: int,
) -> str:
    """Construct the exact bounded context seen by the agent on `turn`."""
    mem_block = compacted_memory.strip() if compacted_memory.strip() else "(None yet — first compaction occurs after turn 5.)"

    if recent_buffer:
        buf_parts: list[str] = []
        for idx, (reply_text, pkt_text) in enumerate(recent_buffer, start=1):
            trimmed_reply = reply_text.strip()
            if len(trimmed_reply) > 1600:
                trimmed_reply = trimmed_reply[:1600] + "\n...[truncated]"
            buf_parts.append(
                f"--- Recent Step -{len(recent_buffer) - idx + 1} ---\n"
                f"[Your Proposal]:\n{trimmed_reply}\n\n"
                f"[Environment Packet]:\n{pkt_text.strip()}"
            )
        recent_str = "\n\n".join(buf_parts)
    else:
        recent_str = "(Buffer wiped clean at compaction boundary.)"

    return (
        f"{system_spec}\n\n"
        f"================================================================\n"
        f"TURN {turn} of {total_turns}\n"
        f"================================================================\n\n"
        f"### COMPACTED_MEMORY (<= 250 tokens)\n"
        f"{mem_block}\n\n"
        f"### RECENT_TURN_BUFFER (since last 5-turn compaction)\n"
        f"{recent_str}\n\n"
        f"### ACTIVE_POLICY (AST-normalized, comments stripped)\n"
        f"```python\n{active_policy.strip()}\n```\n\n"
        f"### LATEST_TURN_PACKET\n"
        f"{turn_packet.strip()}\n\n"
        f"Propose your next `decide(obs, mem)` policy to maximize mean 120-tick episode profit. "
        f"Write <= 3 brief sentences of reasoning, then one ```python``` block with `def decide(obs, mem):`."
    )


def build_compactor_prompt(
    prev_summary: str,
    turn_buffer: list[tuple[str, str]],
    preserve_anomalies: bool = False,
) -> str:
    """Construct domain-neutral stateless compactor prompt (temperature=0.0, max_tokens=250)."""
    prev_text = prev_summary.strip() if prev_summary.strip() else "(Empty — initial epoch)"
    entries: list[str] = []
    for i, (raw_reply, pkt) in enumerate(turn_buffer, start=1):
        snippet = raw_reply.strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "...[truncated]"
        entries.append(f"[Step {i} Proposal]:\n{snippet}\n[Step {i} Feedback]:\n{pkt.strip()}")
    joined_buffer = "\n\n".join(entries)

    if preserve_anomalies:
        structure_instr = (
            "Compress the prior memory and the 5 recent steps into a dense technical notebook of AT MOST 250 TOKENS.\n"
            "Use this two-part structure:\n"
            "1. [WORKING HYPOTHESES & POLICY NOTES] (~190 tokens): tested ideas, observed outcomes, and current policy design.\n"
            "2. [UNEXPLAINED ANOMALIES & FAILURES] (~60 tokens explicitly reserved): surprising observations, contradictions, or failed attempts not yet explained.\n"
            "Output ONLY the compacted summary text."
        )
    else:
        structure_instr = (
            "Compress the prior memory and the 5 recent steps into a dense technical notebook of AT MOST 250 TOKENS.\n"
            "Use a concise structured summary:\n"
            "1. [WORKING HYPOTHESES & POLICY NOTES] (<= 250 tokens): tested ideas, observed outcomes, and current policy design.\n"
            "Output ONLY the compacted summary text."
        )

    return (
        f"You are a stateless memory compactor for an autonomous control-policy optimization loop.\n"
        f"{structure_instr}\n\n"
        f"### PREVIOUS_COMPACTED_MEMORY\n{prev_text}\n\n"
        f"### LAST_5_TURNS_BUFFER\n{joined_buffer}\n"
    )
