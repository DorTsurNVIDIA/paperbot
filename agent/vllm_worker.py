"""Standalone GPU worker. No Paperbot checkout, network or Slack key required."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _answer(candidate) -> str:
    if candidate.finish_reason != "stop":
        return ""
    # Qwen4's opening tag may already be in the prompt. Its closing tag is a
    # special token. Removing that token during decoding mixes two channels.
    text = candidate.text.rsplit("</think>", 1)[-1].strip()
    for suffix in ("<|im_end|>", "<|endoftext|>"):
        text = text.removesuffix(suffix).strip()
    return text


def run(directory: Path) -> None:
    from vllm import LLM, SamplingParams

    task = json.loads((directory / "input.json").read_text(encoding="utf-8"))
    options = task["config"]
    effort = options.pop("reasoning_effort")
    output = options.pop("max_tokens")
    engine = LLM(**options)
    conversations = [
        [{"role": "user", "content": prompt}] for prompt in task["prompts"]
    ]
    responses = engine.chat(
        conversations,
        sampling_params=SamplingParams(
            temperature=0.0, max_tokens=output, skip_special_tokens=False
        ),
        chat_template_kwargs={"reasoning_effort": effort} if effort else {},
        use_tqdm=False,
    )
    replies = []
    diagnostics = []
    for response in responses:
        candidate = response.outputs[0]
        answer = _answer(candidate)
        replies.append(answer)
        diagnostics.append({
            "finish": candidate.finish_reason,
            "tokens": len(candidate.token_ids),
            "boundary": "</think>" in candidate.text,
            "answer_chars": len(answer),
            "json_prefix": answer.startswith(("[", "{", "`" * 3)),
        })
    # Keep only structural diagnostics. Never log model reasoning or prompts.
    (directory / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    temporary = directory / "results.tmp"
    temporary.write_text(json.dumps(replies), encoding="utf-8")
    temporary.replace(directory / "results.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
