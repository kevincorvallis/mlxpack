"""Measure one historical Qwen prompt through an OpenAI-compatible chat endpoint.

Load the model first. Disable thinking, draft heads and lookup drafts in the
server. Use a fresh prompt cache and record the server settings alongside the
receipt. Chat APIs do not share a switch that disables all draft mechanisms.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROMPT = "Write a Python function that returns the first duplicate in a list. Include one test."


def sse(stream):
    """Return complete SSE data fields with their arrival time at the client."""
    lines = []
    for raw in stream:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data = line[5:]
            lines.append(data[1:] if data.startswith(" ") else data)
        elif not line and lines:
            yield time.perf_counter(), "\n".join(lines)
            lines = []
    if lines:
        yield time.perf_counter(), "\n".join(lines)


def measure(endpoint, model, label, api_key):
    payload = {
        "model": model, "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0, "max_tokens": 48, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = Request(endpoint, json.dumps(payload).encode("utf-8"), headers=headers)
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    chunks, texts, reasoning = [], [], []
    usage, finish = {}, None
    done = False
    with urlopen(req, timeout=600) as response:
        headers_s = time.perf_counter() - start
        for received, message in sse(response):
            at = received - start
            if message == "[DONE]":
                done = True
                break
            event = json.loads(message)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("usage") is not None:
                usage.update(event["usage"])
            choices = event.get("choices") or []
            choice = choices[0] if choices else {}
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if text:
                texts.append(text)
            if thought:
                reasoning.append(thought)
            finish = choice.get("finish_reason") or finish
            logprobs = (choice.get("logprobs") or {}).get("content")
            chunks.append({"s": at, "text": text, "reasoning": thought,
                           "logprob_tokens": len(logprobs) if isinstance(logprobs, list) else None,
                           "finish_reason": choice.get("finish_reason"),
                           "usage": event.get("usage")})
        total = time.perf_counter() - start
    if not done or not finish or not texts:
        raise ValueError(f"Incomplete response from {label}: done={done}, finish={finish}")

    output = "".join(texts)
    raw = output.encode("utf-8")
    visible = [c for c in chunks if c["text"].strip()]
    content = [c for c in chunks if c["text"]]
    if not visible:
        raise ValueError("The server returned no visible answer")
    first, last = content[0], content[-1]
    span = last["s"] - first["s"]
    ct = usage.get("completion_tokens")
    counts = [c["logprob_tokens"] for c in content]
    complete_counts = ct is not None and all(c is not None for c in counts) and sum(counts) == ct
    first_tokens = counts[0] if complete_counts else None
    measured = (ct - first_tokens) / span if complete_counts and span > 0 else None
    estimate = (ct - 1) / span if ct and span > 0 and not reasoning else None
    return {
        "label": label, "started_utc": start_utc, "request": payload, "endpoint": endpoint,
        "server_requirements": "Model loaded, draft head and lookup disabled, empty prompt cache.",
        "http_headers_s": headers_s, "total_s": total,
        "first_nonempty_text_s": first["s"], "first_visible_text_s": visible[0]["s"],
        "last_nonempty_text_s": last["s"], "content_events": len(content),
        "first_event_text": first["text"], "first_event_tokens": first_tokens,
        "first_event_token_note": (
            "Count from token logprobs on every text event." if complete_counts else
            "Token counts per event unavailable. SSE text fragments can contain multiple tokens."
        ),
        "server_decode_tps": usage.get("generation_tokens_per_second"),
        "client_steady_decode_tps": measured,
        "client_steady_estimate_tps": estimate,
        "client_steady_estimate_method": "(completion_tokens - 1) / (last text time - first text time). "
            "Assumes the first text event contains one token and all generated tokens become text. "
            "Buffering and hidden tokens affect this estimate.",
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ct,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens",
                                                                       usage.get("cached_tokens")),
        "finish_reason": finish, "usage": usage, "reasoning_text": "".join(reasoning),
        "output": output, "output_utf8_length": len(raw),
        "output_sha256": hashlib.sha256(raw).hexdigest(), "events": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full /v1/chat/completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True, type=Path, help="New receipt path")
    parser.add_argument("--reference", type=Path, help="Compare UTF-8 output against an earlier receipt")
    parser.add_argument("--api-key-env", help="Read a local server's key from this environment variable")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Receipt already exists: {args.out}")
    secret = os.environ[args.api_key_env] if args.api_key_env else None
    try:
        result = measure(args.endpoint, args.model, args.label, secret)
    except HTTPError as exc:
        parser.exit(1, f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}\n")
    if args.reference:
        ref = json.loads(args.reference.read_text())
        result["matches_reference_utf8"] = ref["output"].encode("utf-8") == result["output"].encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({k: result[k] for k in (
        "label", "prompt_tokens", "completion_tokens", "cached_tokens", "first_visible_text_s",
        "total_s", "content_events", "first_event_tokens", "client_steady_decode_tps",
        "client_steady_estimate_tps", "server_decode_tps", "output_sha256")}, indent=2))


if __name__ == "__main__":
    main()
