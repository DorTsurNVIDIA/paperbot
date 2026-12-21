"""Portable Slurm controller. Invoke from the repository root with python3 -m agent.cluster."""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.slurm import submit_env

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".paperbot"
STATE = HOME / "state"
NEXT = HOME / "next-job"
FILES = ("seen_papers.json", "posted_papers.json", "weekly_digest_state.json")


def _next_slot(now: datetime) -> datetime:
    morning = now.replace(hour=8, minute=0, second=0, microsecond=0)
    return next(t for t in (morning, morning + timedelta(hours=12),
                             morning + timedelta(days=1)) if t > now)


def _load_config() -> None:
    for line in (HOME / "cluster.env").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, value = line.partition("=")
        if not key.startswith(("PAPERBOT_", "LLM_")) and key != "INFERENCE_MAX_PAPERS":
            raise ValueError(f"Unknown cluster setting {key!r}")
        os.environ[key] = value.strip()
    os.environ.update(LLM_PROVIDER="slurm", PAPERBOT_STATE_DIR=str(STATE),
                      PAPERBOT_SPOOL=str(HOME / "spool"), CLEAR_SEEN_PAPERS="false")
    sys.path.insert(0, str(HOME / "packages"))


def _check() -> None:
    for name in FILES:
        if not (STATE / name).is_file():
            raise RuntimeError(f"Missing {name}. Initialize or restore the state directory.")
    for name in ("PAPERBOT_ACCOUNT", "PAPERBOT_CPU_PARTITION", "PAPERBOT_PARTITION"):
        if not os.getenv(name):
            raise ValueError(f"Missing {name}")
    model = Path(os.environ["LLM_MODEL"])
    if not model.is_absolute() or not (model / "config.json").is_file():
        raise ValueError("LLM_MODEL must be an absolute checkpoint directory with config.json")
    if not os.getenv("PAPERBOT_IMAGE") and not os.getenv("PAPERBOT_WORKER_PYTHON"):
        raise ValueError("Set PAPERBOT_IMAGE or PAPERBOT_WORKER_PYTHON")


def _queue(action: str, delay: int = 0) -> str:
    command = [
        "sbatch", "--parsable", "--export=NIL", "--no-requeue",
        "--job-name=paperbot-" + action, "--nodes=1", "--ntasks=1",
        "--cpus-per-task=2", "--mem=4G", "--time=07:00:00",
        "--account=" + os.environ["PAPERBOT_ACCOUNT"],
        "--partition=" + os.environ["PAPERBOT_CPU_PARTITION"],
        f"--chdir={ROOT}", f"--output={HOME}/%x-%j.log",
    ]
    if os.getenv("PAPERBOT_CPU_QOS"):
        command.append("--qos=" + os.environ["PAPERBOT_CPU_QOS"])
    if delay:
        command.append(f"--begin=now+{delay}seconds")
    command.extend([str(ROOT / "deploy/cpu.sh"), action])
    job = subprocess.check_output(command, text=True, env=submit_env()).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError("Unexpected sbatch response")
    print(f"Queued {action} job {job}", flush=True)
    return job


def _schedule() -> None:
    now = datetime.now(timezone.utc)
    slot = _next_slot(now)
    job = _queue("tick", max(1, round((slot - now).total_seconds())))
    tmp = NEXT.with_suffix(".tmp")
    tmp.write_text(job)
    tmp.replace(NEXT)
    print(f"Next eligible run {slot.isoformat()}", flush=True)


def _webhook() -> str:
    path = HOME / "webhook"
    if not path.is_file() or path.stat().st_mode & 0o077:
        raise RuntimeError("Provide a private .paperbot/webhook file (mode 600)")
    value = path.read_text().strip()
    if not value.startswith("https://hooks.slack.com/services/"):
        raise ValueError("Invalid Slack webhook format")
    return value


def _tick() -> None:
    if not NEXT.exists() or NEXT.read_text() != os.getenv("SLURM_JOB_ID"):
        print("Inactive or superseded schedule. Skipping.")
        return
    # Arrange the next attempt before any network or scoring failure.
    _schedule()
    _check()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.environ.update(DRY_RUN="false", SLACK_WEBHOOK_URL=_webhook())
    from agent.main import main as daily
    from agent.weekly_digest import run_weekly_digest

    try:
        daily()
    finally:
        # Idempotent and catches up after a missed Monday slot.
        run_weekly_digest()


def _smoke() -> None:
    """Exercise the real GPU worker without accessing Slack or changing history."""
    from agent.fetch import Paper
    from agent.filter import score_and_filter

    os.environ.update(PAPERBOT_WALLTIME="00:15:00", PAPERBOT_DEADLINE_HOURS="1")
    samples = [
        Paper("draft", "Speculative decoding with a learned draft",
              "A small draft model proposes tokens that a target model verifies "
              "in parallel. We measure acceptance and report 1.6x decoding speedup.",
              [], "", "sample", ""),
        Paper("other", "Flowering dates in alpine meadows",
              "We recorded flowering dates of twenty species over twelve summers.",
              [], "", "sample", ""),
    ]
    outcome = score_and_filter(samples)
    print("Accepted:", [(s.paper.id, s.specdec_score, s.summary) for s in outcome.accepted])
    print("Rejected:", sorted(outcome.rejected_ids))
    if ({s.paper.id for s in outcome.accepted if s.is_specdec} != {"draft"}
            or outcome.rejected_ids != {"other"}):
        print("Failed IDs:", sorted(outcome.failed_ids))
        raise RuntimeError("Score check failed. Review .paperbot/spool/last-diagnostics.json")


def dispatch(action: str) -> None:
    if action == "init":
        if STATE.exists():
            raise RuntimeError("State already exists. Keep it for upgrades.")
        for name in FILES:
            if not (ROOT / name).is_file():
                raise RuntimeError(f"Missing seed file {name}")
        STATE.mkdir(mode=0o700)
        for name in FILES:
            shutil.copyfile(ROOT / name, STATE / name)
        print(f"Seeded {STATE}. No jobs started.")
        return
    if action == "status":
        if NEXT.exists():
            job = NEXT.read_text()
            print(f"Expected CPU job {job}. An empty queue means the chain needs attention.", flush=True)
            subprocess.run(["squeue", "-j", job], check=True)
        else:
            print("Schedule disabled")
        return
    if action == "stop":
        if NEXT.exists():
            job = NEXT.read_text()
            NEXT.unlink()
            subprocess.run(["scancel", "--name=paperbot-tick", job], check=True)
        return
    _load_config()
    if action == "tick":
        _tick()
        return
    _check()
    if action == "start":
        if NEXT.exists():
            raise RuntimeError("Schedule already registered. Check status first.")
        _webhook()
        from agent.dedup import load_seen
        from agent.history import load_posted_papers
        from agent.weekly_digest import _load_state
        load_seen()
        load_posted_papers()
        _load_state()
        _schedule()
    elif action == "smoke":
        _smoke()
    elif action == "audit":
        _queue("inspect")
    elif action == "inspect":
        from agent.backfill import run_backfill
        report = run_backfill(days=1, output_path=HOME / "audit.json")
        print({key: report[key] for key in ("unseen_count", "accepted_count", "rejected_count")})
        if report["failed_ids"] or report["deferred_ids"]:
            raise RuntimeError("Incomplete audit. Review .paperbot/audit.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "smoke", "audit", "start", "stop", "status", "tick", "inspect"])
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    HOME.mkdir(exist_ok=True, mode=0o700)
    if HOME.stat().st_mode & 0o077:
        raise PermissionError("Set .paperbot permissions to 700")
    (HOME / "spool").mkdir(exist_ok=True, mode=0o700)
    if args.action == "status":
        dispatch(args.action)
        return
    with (HOME / "controller.lock").open("a") as lock:
        # Serialize changes to the schedule and delivery state across CPU jobs.
        fcntl.flock(lock, fcntl.LOCK_EX)
        dispatch(args.action)


if __name__ == "__main__":
    main()
