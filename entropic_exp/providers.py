"""Multi-Provider LLM Backends with Exact Temperature Control & Live Weekly Quota Circuit Breakers.

Supported backends:
1. OpenAICompatProvider (OpenAI-compatible `/v1/chat/completions`, e.g. Fireworks or local vLLM/sglang):
   - Exact logit-level sampling temperature (0.0, 0.2, 1.15) and max_tokens (250, 700).
   - High-throughput async HTTP via httpx.
2. Frontier CLI Agent Providers (each strictly metered to <18% weekly quota delta, well under the 20% cap):
   - GeminiNeonProvider: `agy --model gemini-4-neon-low --effort low`
   - ClaudeOpusProvider: `claude -p --model opus --effort low` (Claude Opus 5.5)
   - CodexAstraProvider: `codex exec -m gpt-6.3-astra -c model_reasoning_effort="low"` (GPT 6.3 Astra)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import glob
import json
import os
import re
import subprocess
import tempfile
import time
from typing import Protocol
import httpx


class QuotaCapReachedError(RuntimeError):
    """Raised when a platform approaches the session weekly quota safety ceiling (<20%)."""


class LLMBackend(Protocol):
    name: str
    supports_exact_temp: bool

    async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        ...


def truncate_to_token_budget(text: str, max_tokens: int = 250) -> str:
    """Enforce hard token-budget ceiling (~0.75 words/token -> cap words & chars deterministically)
    for CLI backends that do not expose a server-side max_tokens parameter."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    # ~190 words / ~1100 chars corresponds conservatively to <= 250 BPE tokens
    words = cleaned.split()
    max_words = int(max_tokens * 0.76)
    if len(words) > max_words:
        # Preserve whitespace/newlines up to max_words
        tokens = re.findall(r"\S+|\s+", cleaned)
        word_count = 0
        kept: list[str] = []
        for tok in tokens:
            if not tok.isspace():
                if word_count >= max_words:
                    break
                word_count += 1
            kept.append(tok)
        cleaned = "".join(kept).strip()
    max_chars = max_tokens * 4 + 100
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return cleaned


def resolve_openai_compat_credentials(provider_name: str = "fireworks") -> tuple[str, str, str]:
    """Resolve (base_url, api_key, default_model) from standard env vars (or opt-in local Pi config)."""
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("FIREWORKS_API_KEY")
    env_url = os.environ.get("OPENAI_BASE_URL", "https://api.fireworks.ai/inference/v1")
    env_model = os.environ.get("OPENAI_MODEL", "accounts/fireworks/models/deepseek-v4p1-flash")
    if env_key:
        return env_url.rstrip("/"), env_key.strip(), env_model

    models_path = os.path.expanduser("~/.pi/agent/models.json")
    if os.environ.get("ENTROPIC_ALLOW_PI_CONFIG") == "1" and os.path.exists(models_path):
        with open(models_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        prov = data["providers"][provider_name]
        base_url = prov["baseUrl"].rstrip("/")
        raw_key = prov.get("apiKey", "")
        if raw_key.startswith("!"):
            import shlex
            key = subprocess.check_output(shlex.split(raw_key[1:]), text=True, timeout=5).strip()
        else:
            key = os.environ.get(raw_key, raw_key).strip()
        if key:
            return base_url, key, env_model

    raise RuntimeError(
        "Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_MODEL) to run OpenAICompatProvider."
    )


class OpenAICompatProvider:
    """Exact-temperature OpenAI /v1/chat/completions client (e.g., Fireworks, OpenAI, vLLM, or sglang)."""

    supports_exact_temp = True

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model_id: str,
        disable_thinking: bool = True,
        max_concurrency: int = 16,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.disable_thinking = disable_thinking
        self._sem = asyncio.Semaphore(max_concurrency)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=15.0),
            limits=httpx.Limits(max_connections=max_concurrency + 4, max_keepalive_connections=max_concurrency),
        )
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    @classmethod
    def fireworks_deepseek(cls, max_concurrency: int = 18) -> "OpenAICompatProvider":
        base_url, key, model_id = resolve_openai_compat_credentials("fireworks")
        short_name = model_id.split("/")[-1]
        return cls(
            name=short_name,
            base_url=base_url,
            api_key=key,
            model_id=model_id,
            disable_thinking=True,
            max_concurrency=max_concurrency,
        )

    @classmethod
    def local_openai_server(cls, max_concurrency: int = 4) -> "OpenAICompatProvider":
        """Connect to a local OpenAI-compatible server (default http://127.0.0.1:8000/v1)."""
        base_url = os.environ.get("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
        key = os.environ.get("LOCAL_LLM_API_KEY", "local")
        model_id = os.environ.get("LOCAL_LLM_MODEL", "local-model")
        return cls(
            name=f"local-{model_id}",
            base_url=base_url,
            api_key=key,
            model_id=model_id,
            disable_thinking=True,
            max_concurrency=max_concurrency,
        )

    async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        body: dict[str, object] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if self.disable_thinking:
            if "fireworks" in self.base_url:
                body["reasoning_effort"] = "none"
            else:
                body["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "entropic-discovery-harness/0.1",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        async with self._sem:
            for attempt in range(5):
                try:
                    resp = await self._client.post(url, json=body, headers=headers)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        await asyncio.sleep(1.2 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    self.total_calls += 1
                    self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.total_completion_tokens += int(usage.get("completion_tokens", 0))
                    content = data["choices"][0]["message"].get("content") or ""
                    return str(content)
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.0 * (2 ** attempt))
        raise RuntimeError(f"OpenAICompatProvider({self.name}) failed after 5 retries: {last_err}")

    async def aclose(self) -> None:
        await self._client.aclose()


@dataclass
class QuotaTracker:
    platform: str
    start_used_pct: float | None = None
    max_delta_pct: float = 17.0  # Strict safety buffer below 20.0% user cap!
    current_used_pct: float = 0.0
    calls_made: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.start_used_pct is not None:
            self.current_used_pct = self.start_used_pct
            self.history.append((time.time(), self.start_used_pct))

    @property
    def delta_pct(self) -> float:
        if self.start_used_pct is None:
            return 0.0
        d = self.current_used_pct - self.start_used_pct
        # Handle weekly window reset mid-run cleanly
        if d < -10.0:
            # Window reset to 0% mid-run: count pre-reset delta + post-reset used
            pre_reset_peak = max((u for _, u in self.history), default=self.start_used_pct)
            return max(0.0, pre_reset_peak - self.start_used_pct) + max(0.0, self.current_used_pct)
        return max(0.0, d)

    def update_and_check(self, new_used_pct: float) -> None:
        if self.start_used_pct is None:
            self.start_used_pct = new_used_pct
        self.current_used_pct = new_used_pct
        self.history.append((time.time(), new_used_pct))
        if self.delta_pct >= self.max_delta_pct:
            raise QuotaCapReachedError(
                f"[{self.platform}] Weekly quota delta reached {self.delta_pct:.2f}% "
                f"(cap {self.max_delta_pct:.1f}% < 20% limit; start={self.start_used_pct:.1f}%, now={self.current_used_pct:.1f}%)."
            )


def query_agy_gemini_used_pct() -> float:
    """Return Gemini Models weekly used percentage (100 - Weekly Limit Remaining %)."""
    out = subprocess.check_output(["agy", "usage"], text=True, stderr=subprocess.STDOUT, timeout=20)
    m = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", out)
    if not m:
        raise RuntimeError(f"Could not parse Gemini weekly quota from agy usage: {out[:200]}")
    rem = float(m.group(1))
    return 100.0 - rem


def query_codex_used_pct() -> float:
    """Read latest Codex weekly primary.used_percent from ~/.codex/sessions."""
    day_dirs = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/*/*/*")), key=os.path.getmtime, reverse=True)
    for d in day_dirs[:3]:
        files = sorted(glob.glob(os.path.join(d, "*")), key=os.path.getmtime, reverse=True)
        for fpath in files[:5]:
            try:
                text = open(fpath, "r", encoding="utf-8", errors="ignore").read()
                matches = re.findall(r'"rate_limits":\{[^}]*"primary":\{"used_percent":([0-9.]+)', text)
                if matches:
                    return float(matches[-1])
            except Exception:
                continue
    return 0.0


class GeminiNeonProvider:
    """Headless Gemini 4 Neon via `agy` CLI with live weekly-quota circuit breaker."""

    name = "gemini-4-neon"
    supports_exact_temp = False

    def __init__(
        self,
        model_id: str = "gemini-4-neon-low",
        effort: str = "low",
        start_used_pct: float | None = None,
        max_delta_pct: float = 16.0,
        max_concurrency: int = 3,
    ) -> None:
        self.model_id = model_id
        self.effort = effort
        self.quota = QuotaTracker("Gemini-4-Neon (Antigravity)", start_used_pct, max_delta_pct)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._scratch_dir = tempfile.mkdtemp(prefix="entropic_agy_")
        self._lock = asyncio.Lock()

    async def refresh_quota(self) -> float:
        used = await asyncio.to_thread(query_agy_gemini_used_pct)
        self.quota.update_and_check(used)
        return used

    async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        if self.quota.delta_pct >= self.quota.max_delta_pct:
            raise QuotaCapReachedError(f"Gemini quota cap already reached ({self.quota.delta_pct:.1f}%)")

        full_prompt = prompt
        if max_tokens <= 260:
            full_prompt += "\n\nCRITICAL: Keep your entire response strictly under 200 words (<= 250 tokens)."

        async with self._sem:
            # Check quota every 12 calls
            async with self._lock:
                self.quota.calls_made += 1
                call_num = self.quota.calls_made
            if call_num == 1 or call_num % 12 == 0:
                await self.refresh_quota()

            cmd = [
                "agy",
                "--model", self.model_id,
                "--disable-slash-commands",
                "--output-format", "json",
                "-p", full_prompt,
            ]
            for attempt in range(3):
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=self._scratch_dir,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=120.0)
                out_str = stdout_b.decode("utf-8", errors="replace").strip()
                if proc.returncode == 0 and out_str:
                    # Find JSON line
                    for line in reversed(out_str.splitlines()):
                        line = line.strip()
                        if line.startswith("{") and line.endswith("}"):
                            data = json.loads(line)
                            text = str(data.get("response") or "")
                            if max_tokens <= 260:
                                text = truncate_to_token_budget(text, max_tokens)
                            return text
                await asyncio.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"GeminiNeonProvider failed: rc={proc.returncode} err={stderr_b.decode()[:200]}")


class ClaudeOpusProvider:
    """Headless Claude Opus 5.5 via `claude -p` with live seven_day utilization circuit breaker."""

    name = "claude-opus-5.5"
    supports_exact_temp = False

    def __init__(
        self,
        model_id: str = "opus",
        effort: str = "low",
        start_used_pct: float | None = None,
        max_delta_pct: float = 16.0,
        max_concurrency: int = 3,
    ) -> None:
        self.model_id = model_id
        self.effort = effort
        self.quota = QuotaTracker("Claude-Opus-5.5", start_used_pct, max_delta_pct)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._scratch_dir = tempfile.mkdtemp(prefix="entropic_claude_")

    async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        if self.quota.delta_pct >= self.quota.max_delta_pct:
            raise QuotaCapReachedError(f"Claude quota cap already reached ({self.quota.delta_pct:.1f}%)")

        full_prompt = prompt
        if max_tokens <= 260:
            full_prompt += "\n\nCRITICAL: Keep your entire response strictly under 200 words (<= 250 tokens)."

        cmd = [
            "claude", "-p",
            "--tools", "",
            "--no-session-persistence",
            "--system-prompt", "You are a quantitative Python control-policy synthesis agent. Follow instructions concisely.",
            "--output-format", "stream-json",
            "--verbose",
            "--model", self.model_id,
            "--effort", self.effort,
        ]
        async with self._sem:
            for attempt in range(3):
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=self._scratch_dir,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=full_prompt.encode("utf-8")),
                    timeout=120.0,
                )
                self.quota.calls_made += 1
                result_text = ""
                latest_util_pct: float | None = None
                for line in stdout_b.decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    t = ev.get("type")
                    if t == "rate_limit_event":
                        rli = ev.get("rate_limit_info") or {}
                        seven = ((rli.get("unifiedWindows") or {}).get("seven_day") or {})
                        if "utilization" in seven:
                            latest_util_pct = float(seven["utilization"]) * 100.0
                    elif t == "result":
                        result_text = str(ev.get("result") or "")

                if latest_util_pct is not None:
                    self.quota.update_and_check(latest_util_pct)

                if proc.returncode == 0 and result_text:
                    if max_tokens <= 260:
                        result_text = truncate_to_token_budget(result_text, max_tokens)
                    return result_text
                await asyncio.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"ClaudeOpusProvider failed: rc={proc.returncode} err={stderr_b.decode()[:200]}")


class CodexAstraProvider:
    """Headless GPT 6.3 Astra via `codex exec` with live weekly rate_limits circuit breaker."""

    name = "gpt-6.3-astra"
    supports_exact_temp = False

    def __init__(
        self,
        model_id: str = "gpt-6.3-astra",
        effort: str = "low",
        start_used_pct: float | None = None,
        max_delta_pct: float = 16.0,
        max_concurrency: int = 3,
    ) -> None:
        self.model_id = model_id
        self.effort = effort
        self.quota = QuotaTracker("GPT-6.3-Astra (Codex)", start_used_pct, max_delta_pct)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._scratch_dir = tempfile.mkdtemp(prefix="entropic_codex_")
        self._lock = asyncio.Lock()

    async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        if self.quota.delta_pct >= self.quota.max_delta_pct:
            raise QuotaCapReachedError(f"Codex quota cap already reached ({self.quota.delta_pct:.1f}%)")

        full_prompt = prompt
        if max_tokens <= 260:
            full_prompt += "\n\nCRITICAL: Keep your entire response strictly under 200 words (<= 250 tokens)."

        async with self._sem:
            async with self._lock:
                self.quota.calls_made += 1
                call_num = self.quota.calls_made
            # Every 10th call omit --ephemeral so ~/.codex/sessions records an updated rate_limits snapshot
            probe_quota = (call_num == 1) or (call_num % 10 == 0)

            fd, out_file = tempfile.mkstemp(prefix="codex_out_", suffix=".txt", dir=self._scratch_dir)
            os.close(fd)
            try:
                cmd = [
                    "codex", "exec",
                    "-m", self.model_id,
                    "-c", f'model_reasoning_effort="{self.effort}"',
                    "-c", "mcp_servers={}",
                    "-s", "read-only",
                    "--skip-git-repo-check",
                    "--color", "never",
                    "-o", out_file,
                ]
                if not probe_quota:
                    cmd.append("--ephemeral")
                cmd.append("-")

                for attempt in range(3):
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=self._scratch_dir,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    _, stderr_b = await asyncio.wait_for(
                        proc.communicate(input=full_prompt.encode("utf-8")),
                        timeout=120.0,
                    )
                    if probe_quota:
                        used = await asyncio.to_thread(query_codex_used_pct)
                        self.quota.update_and_check(used)

                    if proc.returncode == 0 and os.path.exists(out_file):
                        text = open(out_file, "r", encoding="utf-8", errors="replace").read().strip()
                        if text:
                            if max_tokens <= 260:
                                text = truncate_to_token_budget(text, max_tokens)
                            return text
                    await asyncio.sleep(1.5 * (attempt + 1))
                raise RuntimeError(f"CodexAstraProvider failed: rc={proc.returncode} err={stderr_b.decode()[:200]}")
            finally:
                if os.path.exists(out_file):
                    os.remove(out_file)
