"""Submit one offline inference job per nonempty crawl from a trusted host."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)


def _config() -> dict:
    tp = int(os.getenv("PAPERBOT_TP", "1"))
    context = int(os.getenv("PAPERBOT_CONTEXT", "8192"))
    output = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    if int(os.getenv("PAPERBOT_GPUS", tp)) < tp:
        raise ValueError("PAPERBOT_GPUS must cover PAPERBOT_TP")
    if tp < 1 or not 0 < output < context:
        raise ValueError("Check PAPERBOT_TP, PAPERBOT_CONTEXT and LLM_MAX_TOKENS")
    model = os.environ["LLM_MODEL"]
    if not Path(model).is_absolute():
        raise ValueError("LLM_MODEL must point to a staged model on the worker")
    return {
        "model": model,
        "trust_remote_code": os.getenv("PAPERBOT_TRUST_MODEL_CODE") == "1",
        "tensor_parallel_size": tp,
        "max_model_len": context,
        "max_tokens": output,
        "reasoning_effort": os.getenv("PAPERBOT_REASONING", "low"),
    }


def submit_env() -> dict[str, str]:
    # A nested sbatch must not inherit the CPU allocation's QoS, parallelism
    # settings or the controller's Slack/source credentials.
    return {k: v for k, v in os.environ.items()
            if k in {"PATH", "HOME", "USER", "LOGNAME", "SLURM_CONF", "LD_LIBRARY_PATH"}}


def run_inference(prompts: list[str]) -> list[str]:
    if not prompts:
        return []
    config = _config()
    spool = Path(os.environ["PAPERBOT_SPOOL"]).resolve(strict=True)
    image = os.getenv("PAPERBOT_IMAGE", "")
    launcher = os.getenv("PAPERBOT_WORKER_PYTHON", "python3" if image else "")
    if not image and not Path(launcher).is_absolute():
        raise ValueError("Set PAPERBOT_IMAGE or an absolute PAPERBOT_WORKER_PYTHON")
    with TemporaryDirectory(prefix="score-", dir=spool) as directory:
        work = Path(directory)
        # Only the job-specific input and a standalone worker need to be shared.
        shutil.copyfile(Path(__file__).with_name("vllm_worker.py"), work / "worker.py")
        (work / "input.json").write_text(
            json.dumps({"config": config, "prompts": prompts}), encoding="utf-8"
        )
        batch = Path(__file__).resolve().parents[1] / "deploy" / "worker.sh"
        command = [
            "sbatch", "--wait", "--parsable", "--export=NIL", "--nodes=1",
            "--ntasks=1", "--job-name=paperbot", "--no-requeue",
            f"--gpus-per-node={int(os.getenv('PAPERBOT_GPUS', config['tensor_parallel_size']))}",
            f"--cpus-per-task={int(os.getenv('PAPERBOT_CPUS', '8'))}",
            f"--time={os.getenv('PAPERBOT_WALLTIME', '00:45:00')}",
            f"--deadline=now+{int(os.getenv('PAPERBOT_DEADLINE_HOURS', '6'))}hours",
            f"--chdir={work}", f"--output={work}/worker.log",
        ]
        for name in ("account", "partition", "qos", "constraint", "mem"):
            value = os.getenv("PAPERBOT_" + name.upper())
            if value:
                command.append(f"--{name}={value}")
        command.extend([str(batch), launcher, str(work), image, config["model"]])
        logger.info("Submitting %d papers to Slurm (TP=%d)", len(prompts),
                    config["tensor_parallel_size"])
        job = subprocess.run(command, env=submit_env(), stdout=subprocess.PIPE, text=True)
        job_id = job.stdout.strip()
        logger.info("Slurm job %s finished with status %d", job_id, job.returncode)
        if job.returncode or not (work / "results.json").is_file():
            log = work / "worker.log"
            if log.is_file():
                # Private spool, no worker logs in the Slack-facing process output.
                log.replace(spool / (work.name + ".failed.log"))
            raise RuntimeError(f"Slurm scoring failed ({job_id or 'submission'}), see {spool}")
        diagnostics = work / "diagnostics.json"
        if diagnostics.is_file():
            diagnostics.replace(spool / "last-diagnostics.json")
        rows = json.loads((work / "results.json").read_text(encoding="utf-8"))
        if (not isinstance(rows, list) or len(rows) != len(prompts)
                or not all(isinstance(row, str) for row in rows)):
            raise ValueError("Incomplete or invalid Slurm output, refusing delivery")
        return rows
