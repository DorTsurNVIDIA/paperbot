"""Standalone GPU worker. No Paperbot checkout, network or Slack key required."""

from __future__ import annotations

import json
import sys
from pathlib import Path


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
        sampling_params=SamplingParams(temperature=0.0, max_tokens=output),
        chat_template_kwargs={"reasoning_effort": effort} if effort else {},
        use_tqdm=False,
    )
    replies = []
    for response in responses:
        candidate = response.outputs[0]
        if candidate.finish_reason != "stop":
            replies.append("")
            continue
        # Offline vLLM may include the reasoning prefix in the decoded text.
        replies.append(candidate.text.rsplit("</think>", 1)[-1].strip())
    temporary = directory / "results.tmp"
    temporary.write_text(json.dumps(replies), encoding="utf-8")
    temporary.replace(directory / "results.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
