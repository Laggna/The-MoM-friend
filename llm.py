"""Groq-backed MOM generation with a deterministic local fallback."""

import json
import os
import re
from typing import Any

from config import GROQ_API_KEY, GROQ_MODEL


class MOMGenerator:
    def __init__(self, api_key: str | None = None, model: str = GROQ_MODEL):
        self.api_key = api_key or GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.client = None
        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
                print(f"[OK] Groq enabled: {self.model}")
            except Exception as exc:
                print(f"[WARN] Groq client unavailable: {exc}")

    @property
    def is_available(self):
        return self.client is not None

    def generate_mom(self, transcript_markdown: str) -> str:
        if not transcript_markdown.strip() or "No speech was detected" in transcript_markdown:
            return self._fallback(transcript_markdown)
        if not self.client:
            return self._fallback(transcript_markdown)

        schema = {
            "type": "object",
            "properties": {
                "key_discussion": {"type": "string"},
                "decisions": {"type": "array", "items": {"type": "string"}},
                "action_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string"},
                            "owner": {"type": "string"},
                            "deadline": {"type": "string"},
                        },
                        "required": ["task", "owner", "deadline"],
                        "additionalProperties": False,
                    },
                },
                "deadlines": {"type": "array", "items": {"type": "string"}},
                "open_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["key_discussion", "decisions", "action_items", "deadlines", "open_questions"],
            "additionalProperties": False,
        }
        system = (
            "You are a precise meeting-minutes extractor. Use ONLY facts explicitly present in the transcript. "
            "Do not infer owners, deadlines, decisions, or questions. If a field has no evidence, use an empty list "
            "or the exact string 'Not specified'. Preserve speaker labels such as YOU and SPEAKER_1. "
            "The transcript may contain English, Hindi, or Hinglish."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Extract MOM from this transcript:\n\n{transcript_markdown}"},
                ],
                temperature=0.1,
                max_completion_tokens=1500,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "meeting_minutes",
                    "strict": True,
                    "schema": schema,
                }},
            )
            data = json.loads(response.choices[0].message.content)
            return self._render(data, transcript_markdown)
        except Exception as exc:
            print(f"[WARN] Groq MOM generation failed: {exc}")
            return self._fallback(transcript_markdown)

    @staticmethod
    def _render(data: dict[str, Any], transcript: str) -> str:
        lines = ["# Meeting Minutes", "", "## Key Discussion", data.get("key_discussion") or "Not specified", "", "## Decisions"]
        decisions = data.get("decisions") or []
        lines.extend([f"- {x}" for x in decisions] or ["- Not specified"])
        lines += ["", "## Action Items"]
        actions = data.get("action_items") or []
        if actions:
            for item in actions:
                lines.append(f"- {item.get('task', 'Not specified')} | Owner: {item.get('owner', 'Not specified')} | Deadline: {item.get('deadline', 'Not specified')}")
        else:
            lines.append("- Not specified")
        lines += ["", "## Deadlines"]
        deadlines = data.get("deadlines") or []
        lines.extend([f"- {x}" for x in deadlines] or ["- Not specified"])
        lines += ["", "## Open Questions"]
        questions = data.get("open_questions") or []
        lines.extend([f"- {x}" for x in questions] or ["- Not specified"])
        lines += ["", "---", "", "## Full Transcript", "", transcript.strip(), ""]
        return "\n".join(lines)

    @staticmethod
    def _fallback(transcript: str) -> str:
        # Honest fallback: never pretend heuristic extraction is an LLM result.
        lines = [
            "# Meeting Minutes",
            "",
            "## Key Discussion",
            "Groq is not configured or was unavailable. See the full transcript below.",
            "",
            "## Decisions",
            "- Not specified",
            "",
            "## Action Items",
            "- Not specified",
            "",
            "## Deadlines",
            "- Not specified",
            "",
            "## Open Questions",
            "- Not specified",
            "",
            "---",
            "",
            "## Full Transcript",
            "",
            transcript.strip(),
            "",
        ]
        return "\n".join(lines)
