"""Measure reusable prompt prefixes with the live tokenizer. Never run generation."""

import argparse
import json
from urllib.request import Request, urlopen

from release import PROFILE, read, validate


def common(left, right):
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        min(len(left), len(right)),
    )


def probe(call, profile):
    props = call("/props")
    if (
        props["model_alias"] != profile["model"]
        or props["default_generation_settings"]["n_ctx"] != profile["contextWindow"]
    ):
        raise ValueError("Wrong model or context window")
    if props["total_slots"] != 1 or not props["modalities"]["vision"]:
        raise ValueError("Unexpected slot count or missing image support")
    rows = [
        {"role": "system", "content": "Synthetic example."},
        {"role": "user", "content": "example " * 3072},
    ]

    def tokens(day):
        prompt = call(
            "/apply-template",
            {
                "model": profile["model"],
                "messages": rows,
                "chat_template_kwargs": {
                    "reasoning_effort": "high",
                    "current_date": day,
                },
            },
        )["prompt"]
        if day not in prompt:
            raise ValueError("Template ignored the date override")
        ids = call(
            "/tokenize", {"content": prompt, "parse_special": True, "add_special": True}
        )["tokens"]
        if not ids:
            raise ValueError("Empty token sequence")
        return prompt, ids

    start, rollover = "2026-12-19", "2026-12-20"
    _, old = tokens(start)
    rows.extend(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "example", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "done"},
        ]
    )
    _, changed = tokens(rollover)
    rows.append(
        {
            "role": "system",
            "content": f"The date has changed. Current date: {rollover} (UTC).",
        }
    )
    prompt, stable = tokens(start)
    if not prompt.index(start) < prompt.index("done") < prompt.index(rollover):
        raise ValueError("Misplaced date change")
    rows.extend(
        [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    )
    _, next_turn = tokens(start)
    if stable[: len(old)] != old or next_turn[: len(stable)] != stable:
        raise ValueError("Tool continuation or follow-up broke prefix reuse")
    return {
        "model": profile["model"],
        "context_tokens": profile["contextWindow"],
        "original_tokens": len(old),
        "changed_header_common_tokens": common(old, changed),
        "pinned_header_common_tokens": common(old, stable),
        "continuation_tokens": len(stable),
        "follow_up_common_tokens": common(stable, next_turn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8085)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Invalid port")

    def call(path, body=None):
        req = Request(
            f"http://127.0.0.1:{args.port}" + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    profile = read(PROFILE)
    validate(profile)
    print(json.dumps(probe(call, profile), indent=2))


if __name__ == "__main__":
    main()
