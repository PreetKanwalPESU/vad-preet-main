"""Ablatable per-incident LLM context re-validation (novel contribution #2).

The original notebook only used the video's static scene context (e.g. "this is a
vehicle depot") once, at the very end, to write prose about the whole video
(`EnhancedSceneSummarizer.create_final_contextual_summary`). That means a false-positive
raised in real time (e.g. a motorcycle flagged as suspicious) is only ever reconsidered
after the video is over, in a report nobody reads until later.

This module makes that same idea run in real time, per flagged incident, and produces a
second, ablatable score (`context_adjusted_score`) so its effect on detection accuracy can
be measured directly instead of just producing better-sounding prose.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import ollama

# Overridable via VAD_REASONING_MODEL (env var / .env) instead of only a code edit --
# "llama3:8b" is this project's intended default, but it has to actually be pulled on
# whichever Ollama server OLLAMA_HOST points at (`ollama pull llama3:8b`), and different
# deployments may have a different model available.
DEFAULT_REASONING_MODEL = os.environ.get("VAD_REASONING_MODEL", "llama3:8b")

VERDICT_MULTIPLIERS = {
    "confirm": 1.0,   # context supports the real-time flag; leave score as-is
    "promote": 1.15,  # context makes it look worse than the real-time system thought
    "demote": 0.4,    # context explains the event away as ordinary for this scene
}


@dataclass
class ContextValidationResult:
    verdict: str  # "confirm", "promote", or "demote"
    rationale: str
    context_adjusted_score: float
    raw_output: str


class ContextValidator:
    """Re-checks a single flagged incident against the video's static scene overview."""

    def __init__(self, model: str | None = None):
        self.model = model or DEFAULT_REASONING_MODEL

    def revalidate(self, scene_overview: str, description: str, real_time_score: float) -> ContextValidationResult:
        prompt = (
            "You are a senior analyst double-checking a real-time surveillance alert using the "
            "known static context of the scene.\n\n"
            f"SCENE CONTEXT (established once, at the start of the video):\n{scene_overview}\n\n"
            f"REAL-TIME FLAGGED EVENT (score {real_time_score:.3f}, 0=normal, 1=highly anomalous):\n{description}\n\n"
            "TASK: Given the scene context, is this flagged event actually unusual for THIS specific "
            "environment, or is it ordinary/expected here?\n"
            "Respond in exactly this format:\n"
            "Verdict: [Confirm / Promote / Demote]\n"
            "Rationale: [one sentence]\n\n"
            "Confirm = context does not change the assessment. "
            "Promote = context makes this look MORE serious than the real-time score suggests. "
            "Demote = context explains this away as routine for this environment (e.g. a vehicle in a vehicle depot)."
        )

        try:
            response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
            raw_output = response["message"]["content"].strip()
        except Exception as e:
            return ContextValidationResult("confirm", f"LLM error, defaulting to Confirm: {e}", real_time_score, str(e))

        verdict = self._parse_verdict(raw_output)
        rationale = self._parse_rationale(raw_output)
        multiplier = VERDICT_MULTIPLIERS[verdict]
        adjusted = max(0.0, min(1.0, real_time_score * multiplier))

        return ContextValidationResult(verdict, rationale, adjusted, raw_output)

    @staticmethod
    def _parse_verdict(raw_output: str) -> str:
        match = re.search(r"Verdict:\s*\[?(\w+)\]?", raw_output, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip().lower()
            if candidate in VERDICT_MULTIPLIERS:
                return candidate
        return "confirm"

    @staticmethod
    def _parse_rationale(raw_output: str) -> str:
        match = re.search(r"Rationale:\s*(.+)", raw_output, re.IGNORECASE)
        return match.group(1).strip() if match else ""
