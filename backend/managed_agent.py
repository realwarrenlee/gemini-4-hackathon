"""Gemini Managed Agent streaming RF optimizer with zero-trust local verification & timeout fallback."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import AsyncGenerator
from typing import Any

from backend.config import (
    GEMINI_MANAGED_AGENT,
    MANAGED_AGENT_TIMEOUT_SECONDS,
    get_genai_client,
    is_gemini_configured,
)
from backend.schemas import OptimizeRequest, OptimizeStepEvent, RouterNode

_STREAM_END = object()


def _build_managed_agent_prompt(req: OptimizeRequest, verifier_source: str) -> str:
    floorplan_json = req.floorplan.model_dump_json(indent=2)
    instruction = (
        req.user_instruction.strip()
        if req.user_instruction and req.user_instruction.strip()
        else "Find the optimal wall-snapped position for a SINGLE main Wi-Fi router maximizing whole-home coverage and priority room signal while passing the 4 deterministic RF & IMDA verification gates."
    )
    return f"""You are DeadZone's autonomous RF engineering Managed Agent running in a remote Linux sandbox.
NEVER guess coordinates or signal strength by eye. You MUST execute Python code using the exact verifier below.

BAND: {req.band_ghz} GHz
USER INSTRUCTION: {instruction}

FLOORPLAN GEOMETRY JSON:
```json
{floorplan_json}
```

COMPACT 4-GATE RF VERIFIER (save as verifier.py and import/run it):
```python
{verifier_source}
```

REQUIRED EXECUTION STEPS IN PYTHON SANDBOX:
1. Baseline Check: Run the verifier with 1 Wi-Fi router at its initial position `constraints.fixed_ont` (tx_power_dbm=20.0, band_ghz={req.band_ghz}). Report the dead-zone RSSI behind any concrete shelter/walls.
2. Single-Router Optimization Loop: Search candidate wall-snapped positions across the home for ONLY ONE Wi-Fi router (never add mesh relays or repeaters; tx_power_dbm <= 23.0 IMDA limit, outside forbidden_zones, <= 0.65m from a wall) to maximize habitable coverage, minimize dead zones, and pass all 4 gates (or achieve the best possible single-router coverage).
3. Final Output: End your response with a single fenced ```json code block containing ONLY 1 router:
```json
{{
  "nodes": [
    {{"id": "router-primary", "label": "Wi-Fi Router", "x": 0.0, "y": 0.0, "is_primary": true, "tx_power_dbm": 20.0, "band_ghz": {req.band_ghz}}}
  ]
}}
```
"""


def _extract_interaction_id(event: Any) -> str | None:
    for attr in ("interaction_id", "id"):
        val = getattr(event, attr, None)
        if isinstance(val, str) and val:
            return val
    interaction = getattr(event, "interaction", None)
    if interaction is not None:
        val = getattr(interaction, "id", None)
        if isinstance(val, str) and val:
            return val
    return None


def _extract_nodes_from_text(text: str, default_band_ghz: float) -> list[RouterNode] | None:
    """Extract the final JSON `nodes` list from Managed Agent markdown output."""
    if not text:
        return None

    # Prefer fenced ```json ... ``` blocks from last to first
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced))

    # Also inspect raw brace-delimited objects containing "nodes"
    if not candidates:
        raw_matches = re.findall(r"(\{[^{}]*\"nodes\"\s*:\s*\[.*?\]\s*\})", text, flags=re.DOTALL)
        candidates.extend(reversed(raw_matches))

    for raw in candidates:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        raw_nodes = payload.get("nodes") if isinstance(payload, dict) else None
        if not isinstance(raw_nodes, list) or not raw_nodes:
            continue
        parsed: list[RouterNode] = []
        valid = True
        for idx, item in enumerate(raw_nodes):
            if not isinstance(item, dict):
                valid = False
                break
            try:
                node_dict = {
                    "id": str(item.get("id") or "router-primary"),
                    "label": str(item.get("label") or "Wi-Fi Router"),
                    "x": float(item["x"]),
                    "y": float(item["y"]),
                    "is_primary": True,
                    "tx_power_dbm": float(item.get("tx_power_dbm", 20.0)),
                    "band_ghz": float(item.get("band_ghz", default_band_ghz)),
                }
                parsed.append(RouterNode.model_validate(node_dict))
            except Exception:
                valid = False
                break
        if valid and parsed:
            # Enforce single-router mode: keep only the primary router
            primary = next((n for n in parsed if n.is_primary), parsed[0])
            primary.is_primary = True
            return [primary]

    return None


async def _yield_local_fallback(
    req: OptimizeRequest,
    start_step: int,
    reason: str,
    interaction_id: str | None = None,
) -> AsyncGenerator[OptimizeStepEvent, None]:
    from backend.rf_engine import optimize_local

    step_num = start_step
    yield OptimizeStepEvent(
        step=step_num,
        phase="fallback",
        message=reason,
        status="info",
        interaction_id=interaction_id,
        engine_used="local_fallback",
    )
    step_num += 1

    local_events = await asyncio.to_thread(optimize_local, req.floorplan, req.band_ghz)
    for ev in local_events:
        yield OptimizeStepEvent(
            step=step_num,
            phase=ev.phase,
            message=ev.message,
            status=ev.status,
            candidate_nodes=ev.candidate_nodes,
            scorecard=ev.scorecard,
            interaction_id=interaction_id or ev.interaction_id,
            engine_used="local_fallback",
        )
        step_num += 1


async def stream_optimize_floorplan(req: OptimizeRequest) -> AsyncGenerator[OptimizeStepEvent, None]:
    """Stream live optimization steps from Gemini Managed Agent with local 5-gate verification."""
    from backend.rf_engine import get_compact_verifier_source, verify_layout

    if not req.use_managed_agent or not is_gemini_configured():
        reason = (
            "Managed Agent disabled by request; running deterministic local RF optimizer."
            if not req.use_managed_agent
            else "Gemini credentials unconfigured; running deterministic local RF optimizer."
        )
        async for ev in _yield_local_fallback(req, start_step=1, reason=reason):
            yield ev
        return

    client = get_genai_client()
    verifier_source = get_compact_verifier_source()
    prompt = _build_managed_agent_prompt(req, verifier_source)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    stop_event = threading.Event()

    def _producer() -> None:
        try:
            kwargs: dict[str, Any] = {
                "agent": GEMINI_MANAGED_AGENT,
                "environment": "remote",
                "input": prompt,
                "stream": True,
                "generation_config": {"thinking_level": "medium"},
            }
            if req.previous_interaction_id:
                kwargs["previous_interaction_id"] = req.previous_interaction_id

            stream = client.interactions.create(**kwargs)
            for event in stream:
                if stop_event.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, ("event", event))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", _STREAM_END))

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()

    step_num = 1
    interaction_id: str | None = req.previous_interaction_id
    accumulated_text: list[str] = []
    thought_buffer: list[str] = []
    deadline = time.monotonic() + max(1, int(MANAGED_AGENT_TIMEOUT_SECONDS))

    yield OptimizeStepEvent(
        step=step_num,
        phase="init",
        message=f"Launching Gemini Managed Agent ({GEMINI_MANAGED_AGENT}) remote Linux sandbox...",
        status="info",
        interaction_id=interaction_id,
        engine_used=GEMINI_MANAGED_AGENT,
    )
    step_num += 1

    stream_failed_reason: str | None = None

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stream_failed_reason = (
                    f"Managed Agent timed out after {MANAGED_AGENT_TIMEOUT_SECONDS}s; "
                    "switching to deterministic local RF optimizer."
                )
                stop_event.set()
                break

            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                stream_failed_reason = (
                    f"Managed Agent timed out after {MANAGED_AGENT_TIMEOUT_SECONDS}s; "
                    "switching to deterministic local RF optimizer."
                )
                stop_event.set()
                break

            if kind == "error":
                stream_failed_reason = (
                    f"Managed Agent remote error ({payload}); "
                    "switching to deterministic local RF optimizer."
                )
                break

            if kind == "done":
                break

            event = payload
            event_type = getattr(event, "event_type", "") or ""
            found_id = _extract_interaction_id(event)
            if found_id:
                interaction_id = found_id

            if event_type == "interaction.created":
                yield OptimizeStepEvent(
                    step=step_num,
                    phase="sandbox_connected",
                    message=f"Remote sandbox session active (interaction: {interaction_id or 'live'}).",
                    status="info",
                    interaction_id=interaction_id,
                    engine_used=GEMINI_MANAGED_AGENT,
                )
                step_num += 1

            elif event_type == "step.start":
                step_obj = getattr(event, "step", None)
                s_type = getattr(step_obj, "type", None) or getattr(event, "step_type", "") or ""
                if s_type == "code_execution_call":
                    yield OptimizeStepEvent(
                        step=step_num,
                        phase="sandbox_exec",
                        message="Managed Agent executing Python RF propagation & 5-gate verifier in remote sandbox...",
                        status="info",
                        interaction_id=interaction_id,
                        engine_used=GEMINI_MANAGED_AGENT,
                    )
                    step_num += 1
                elif s_type == "code_execution_result":
                    yield OptimizeStepEvent(
                        step=step_num,
                        phase="sandbox_result",
                        message="Received deterministic Python verification output from remote sandbox.",
                        status="info",
                        interaction_id=interaction_id,
                        engine_used=GEMINI_MANAGED_AGENT,
                    )
                    step_num += 1

            elif event_type == "step.delta":
                delta = getattr(event, "delta", None)
                d_type = getattr(delta, "type", "") if delta is not None else ""
                if d_type == "text":
                    chunk = getattr(delta, "text", "") or ""
                    if chunk:
                        accumulated_text.append(chunk)
                elif d_type == "thought_summary":
                    chunk = getattr(delta, "text", "") or getattr(delta, "summary", "") or ""
                    if chunk:
                        thought_buffer.append(chunk)
                        if len("".join(thought_buffer)) >= 120 or "\n" in chunk:
                            summary = "".join(thought_buffer).strip()
                            thought_buffer.clear()
                            if summary:
                                yield OptimizeStepEvent(
                                    step=step_num,
                                    phase="agent_reasoning",
                                    message=summary[:240],
                                    status="info",
                                    interaction_id=interaction_id,
                                    engine_used=GEMINI_MANAGED_AGENT,
                                )
                                step_num += 1

            elif event_type == "interaction.completed":
                # Flush any trailing thought summary
                if thought_buffer:
                    summary = "".join(thought_buffer).strip()
                    thought_buffer.clear()
                    if summary:
                        yield OptimizeStepEvent(
                            step=step_num,
                            phase="agent_reasoning",
                            message=summary[:240],
                            status="info",
                            interaction_id=interaction_id,
                            engine_used=GEMINI_MANAGED_AGENT,
                        )
                        step_num += 1
    finally:
        stop_event.set()

    if stream_failed_reason:
        async for ev in _yield_local_fallback(
            req,
            start_step=step_num,
            reason=stream_failed_reason,
            interaction_id=interaction_id,
        ):
            yield ev
        return

    full_text = "".join(accumulated_text)
    agent_nodes = _extract_nodes_from_text(full_text, default_band_ghz=req.band_ghz)

    if not agent_nodes:
        async for ev in _yield_local_fallback(
            req,
            start_step=step_num,
            reason=(
                "Managed Agent finished without a parseable node layout JSON; "
                "running deterministic local RF optimizer."
            ),
            interaction_id=interaction_id,
        ):
            yield ev
        return

    # Zero-trust local verification for exact decimal scorecard parity
    scorecard, _backhaul, _targets = await asyncio.to_thread(
        verify_layout, req.floorplan, agent_nodes, req.band_ghz
    )

    if scorecard.all_passed:
        yield OptimizeStepEvent(
            step=step_num,
            phase="local_parity_verify",
            message=(
                f"Zero-trust local verifier CONFIRMED Managed Agent router placement: "
                f"{scorecard.habitable_coverage_pct:.1f}% habitable coverage, "
                f"avg target {scorecard.avg_target_mbps:.0f} Mbps, all 4 gates PASSED."
            ),
            status="done",
            candidate_nodes=agent_nodes,
            scorecard=scorecard,
            interaction_id=interaction_id,
            engine_used=GEMINI_MANAGED_AGENT,
        )
        return

    # Agent returned nodes, but local zero-trust verification caught a gate failure -> fallback
    failed_gates = ", ".join(f"Gate {g.gate_id} ({g.name})" for g in scorecard.gates if not g.passed)
    yield OptimizeStepEvent(
        step=step_num,
        phase="local_parity_verify",
        message=(
            f"Managed Agent candidate failed zero-trust local verification on {failed_gates}; "
            "falling back to deterministic local RF optimizer."
        ),
        status="fail",
        candidate_nodes=agent_nodes,
        scorecard=scorecard,
        interaction_id=interaction_id,
        engine_used=GEMINI_MANAGED_AGENT,
    )
    step_num += 1

    async for ev in _yield_local_fallback(
        req,
        start_step=step_num,
        reason="Running deterministic local single-router RF optimizer.",
        interaction_id=interaction_id,
    ):
        yield ev
