"""Compare synthetic Muse streams on an isolated, single-slot loopback worker.

Use a fresh private store. This sends synthetic prompts and never executes calls.
The output contains counts and hashes, never model prose or tool arguments.
"""

import argparse
import hashlib
import json
import urllib.request as req

from release import PROFILE, read

model = read(PROFILE)["model"]


def post(port, path, body):
    opener = req.build_opener(req.ProxyHandler({}))
    return opener.open(
        req.Request(
            f"http://127.0.0.1:{port}/" + path,
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        ),
        timeout=120,
    )


def tool_case(port, k):
    fun = "update_text"
    target = 'line one\n```python\nprint("hi")\n```\nend'
    messages = [{"role": "system", "content": "You are editing a test file."}]
    if k == "obsolete":
        messages.extend(
            [
                {"role": "user", "content": "Read the old file."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "former_tool",
                                "arguments": '{"old":true}',
                            },
                        }
                    ],
                },
                {"role": "tool", "content": "done", "tool_call_id": "call_1"},
            ]
        )
    messages.append(
        {
            "role": "user",
            "content": "Call update_text "
            + ("twice in parallel" if k == "parallel" else "once")
            + " with this exact text, including newlines and code fences, no trailing newline:\n"
            + target,
        }
    )
    body = {
        "model": model,
        "messages": messages,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": fun,
                    "description": "Save exact text",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                },
            }
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tool_choice": {"type": "function", "function": {"name": fun}}
        if k == "named"
        else "required"
        if k in ["required", "parallel"]
        else "auto",
        "parallel_tool_calls": k == "parallel",
        "temperature": 0,
        "max_tokens": 512,
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {
            "reasoning_effort": "xhigh",
            "current_date": "2026-12-23",
        },
    }
    with post(port, "apply-template", body) as response:
        prompt = json.load(response)["prompt"]
    with post(
        port,
        "tokenize",
        {"content": prompt, "parse_special": True, "add_special": True},
    ) as response:
        tokens = json.load(response)["tokens"]
    calls = {}
    frags = 0
    usage = {}
    done = False
    with post(port, "v1/chat/completions", body) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                for tc in ch.get("delta", {}).get("tool_calls", []):
                    c = calls.setdefault(tc["index"], ["", ""])
                    f = tc.get("function", {})
                    c[0] += f.get("name", "")
                    c[1] += f.get("arguments", "")
                    frags += bool(f.get("arguments"))
    return {
        "prompt_hash": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "n": len(tokens),
        "done": done,
        "usage": usage,
        "fragments": frags,
        "count": len(calls),
        "valid": bool(calls)
        and all(
            name == fun and json.loads(args) == {"text": target}
            for name, args in calls.values()
        ),
    }


def bench(port, idx, n):
    q = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"Case {idx}."
                + " planet" * n
                + "\nWrite a long detailed guide on making backups, with examples.",
            }
        ],
        "stream": False,
        "temperature": 0,
        "seed": 1,
        "max_tokens": 256,
        "cache_prompt": False,
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {
            "current_date": "2026-12-23",
            "reasoning_effort": "xhigh",
        },
    }
    with post(port, "v1/chat/completions", q) as response:
        data = json.load(response)
    m = data["choices"][0]["message"]
    return {
        "timings": data["timings"],
        "usage": data["usage"],
        "reasoning": bool(m.get("reasoning_content")),
        "sha": hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest(),
    }


def check(report):
    for case, value in report["tools"].items():
        if not (
            value["valid"]
            and value["done"]
            and value["fragments"] > 1
            and value["count"] == (2 if case == "parallel" else 1)
            and value["usage"]["prompt_tokens"] == value["n"]
        ):
            raise ValueError(f"Invalid streamed tool call for {case}")
    for row in report["rows"]:
        t = row["timings"]
        if (
            t["cache_n"] != 0
            or t["predicted_n"] != 256
            or not 0 <= t["draft_n_accepted"] <= t["draft_n"]
            or t["draft_n"] == 0
        ):
            raise ValueError("Unexpected cache, length or speculative counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, required=True, help="Private test server on 127.0.0.1"
    )
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.port in {8080, 8084, 8085, 18000}:
        parser.error("Use an isolated worker port")
    rows = [bench(args.port, i, n) for i, n in enumerate([1024, 4096, 8192] * 2)]
    tools = {
        k: tool_case(args.port, k)
        for k in ("named", "required", "auto", "obsolete", "parallel")
    }
    result = {"rows": rows, "tools": tools}
    print(json.dumps(result, indent=2))
    check(result)


if __name__ == "__main__":
    main()
