"""API client, retry logic, and file I/O utilities."""

import json
import os
import re
import time
from pathlib import Path

import anthropic


def get_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    return anthropic.Anthropic(api_key=api_key)


def call_claude(
    client: anthropic.Anthropic,
    model: str,
    system: str,
    user_message: str,
    max_tokens: int = 8192,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> str:
    """Call Claude API with exponential backoff retry."""
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_message}],
            )
            return response.content[0].text
        except anthropic.RateLimitError:
            wait = retry_delay * (2 ** attempt)
            print(f"  Rate limited, waiting {wait:.0f}s...")
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                wait = retry_delay * (2 ** attempt)
                print(f"  Server error {e.status_code}, retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries")


def extract_json(text: str) -> dict:
    """Extract JSON from Claude response, handling markdown code blocks."""
    text = text.strip()
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try extracting from markdown code block
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    # Try finding the first { ... } or [ ... ] block
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        if start != -1:
            end = text.rfind(end_char)
            if end != -1:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    pass
    raise json.JSONDecodeError("Could not extract JSON from response", text, 0)


def output_exists(output_path: Path) -> bool:
    """Check if output file exists and contains valid JSON."""
    if not output_path.exists():
        return False
    try:
        with open(output_path) as f:
            json.load(f)
        return True
    except (json.JSONDecodeError, IOError):
        return False


def save_json(data: dict, path: Path) -> None:
    """Save data as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    """Load JSON from file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
