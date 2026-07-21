"""Versioned literature prompt loading."""

import re
from pathlib import Path

PROMPT_DIRECTORY = Path(__file__).resolve().parents[2] / "prompts"
VERSION_PATTERN = re.compile(r"^PROMPT_VERSION:\s*(\S+)\s*$", re.MULTILINE)


def load_prompt(filename: str) -> tuple[str, str]:
    """Return prompt text and its mandatory embedded version."""

    content = (PROMPT_DIRECTORY / filename).read_text(encoding="utf-8")
    match = VERSION_PATTERN.search(content)
    if match is None:
        raise ValueError(f"{filename} does not declare PROMPT_VERSION")
    return content, match.group(1)
