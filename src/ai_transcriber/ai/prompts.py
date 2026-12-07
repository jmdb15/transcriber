"""Cleanup prompts.

The instruction "do not invent words" is not a guarantee, so the prompt is paired with
a mechanical diff in :mod:`ai.cleanup`. The prompt's job is to make the diff small.
"""

from __future__ import annotations

from enum import StrEnum

SYSTEM_PROMPT = """You are a transcript editor. You receive raw speech-to-text output.

Hard rules:
- Never add facts, names, numbers, dates, amounts, or sentences that are not in the input.
- Never answer questions or add commentary.
- Keep the original order of ideas and the speaker's meaning.
- Keep markers such as [inaudible] exactly as they are.
- Return only the edited transcript text, with no preamble, quotes or markdown fences.
"""


class PromptMode(StrEnum):
    """How much editing the model is allowed to do."""

    RAW = "raw"
    CLEAN_VERBATIM = "clean_verbatim"
    EDITED = "edited"


MODE_INSTRUCTIONS: dict[PromptMode, str] = {
    PromptMode.RAW: "Return the input unchanged.",
    PromptMode.CLEAN_VERBATIM: (
        "Fix punctuation and capitalisation, split into sentences, and remove filler "
        "words (um, uh, you know, like) only when they add no meaning. Do not summarise, "
        "shorten, or rephrase content."
    ),
    PromptMode.EDITED: (
        "Make the text readable: fix punctuation and capitalisation, remove filler and "
        "obvious repetition, and add paragraph breaks. You may merge false starts, but "
        "keep every fact, number and name exactly as spoken. Do not summarise."
    ),
}


def build_messages(text: str, mode: PromptMode) -> list[dict[str, str]]:
    """Chat messages for one cleanup batch."""
    instruction = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS[PromptMode.CLEAN_VERBATIM])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{instruction}\n\nTranscript:\n{text}",
        },
    ]
