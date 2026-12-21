import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent import cluster, slurm, vllm_worker
from agent.fetch import Paper
from agent.filter import score_and_filter
from agent.main import main


def paper(pid):
    return Paper(pid, pid, "Untrusted abstract", [], "https://example.org", "arxiv", "2026-12-01")


def answer(score):
    return json.dumps([dict(index=0, specdec_score=score, inference_score=2,
                            tags=[], summary="A test summary" if score > 5 else None)])


class ClusterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        env = patch.dict(os.environ, {
            "PATH": os.environ["PATH"], "LLM_PROVIDER": "slurm",
            "PAPERBOT_SPOOL": tmp.name, "PAPERBOT_WORKER_PYTHON": sys.executable,
            "LLM_MODEL": "/models/qwen4", "PAPERBOT_ACCOUNT": "demo",
            "PAPERBOT_CPU_PARTITION": "cpu", "PAPERBOT_PARTITION": "batch",
            "SLACK_WEBHOOK_URL": "private-value", "SLURM_JOB_QOS": "cpu-only",
            "PAPERBOT_GPUS": "4",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)
        dirs = patch.multiple(cluster, HOME=self.base, STATE=self.base / "state",
                              NEXT=self.base / "next-job")
        dirs.start()
        self.addCleanup(dirs.stop)

    def test_one_job_for_all_prompts_with_offline_engine(self):
        def response(text, reason="stop"):
            return SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=reason, token_ids=[1, 2])])
        engine = Mock()
        engine.chat.return_value = [
            response("<think>test</think>" + answer(9)), response(answer(1)),
            response(answer(8), "length"), response("bad json")]
        module = SimpleNamespace(LLM=Mock(return_value=engine), SamplingParams=Mock())

        def sbatch(cmd, env, **kwargs):
            self.assertIn("--gpus-per-node=4", cmd)
            self.assertIn("--export=NIL", cmd)
            self.assertIn("--wait", cmd)
            self.assertNotIn("SLACK_WEBHOOK_URL", env)
            self.assertNotIn("SLURM_JOB_QOS", env)
            directory = Path(cmd[-3])
            task = (directory / "input.json").read_text()
            self.assertNotIn("private-value", task)
            with patch.dict(sys.modules, vllm=module):
                vllm_worker.run(directory)
            return subprocess.CompletedProcess(cmd, 0, "1001")

        with patch("agent.slurm.subprocess.run", side_effect=sbatch) as submit:
            results = score_and_filter([paper(i) for i in "abcd"])
        submit.assert_called_once()
        engine.chat.assert_called_once()
        self.assertEqual(len(engine.chat.call_args.args[0]), 4)
        self.assertEqual([item.paper.id for item in results.accepted], ["a"])
        self.assertEqual(results.rejected_ids, {"b"})
        self.assertEqual(results.failed_ids, {"c", "d"})
        self.assertFalse(module.SamplingParams.call_args.kwargs["skip_special_tokens"])
        diagnostics = (self.base / "last-diagnostics.json").read_text()
        self.assertTrue(json.loads(diagnostics)[0]["boundary"])
        self.assertNotIn("test", diagnostics)
        self.assertEqual(len(list(self.base.iterdir())), 1)

    def test_qwen4_prefill_and_special_end_markers(self):
        for ending in ["<|im_end|>", "<|endoftext|>", ""]:
            output = SimpleNamespace(finish_reason="stop",
                text="private content\n</think>\n" + answer(9) + ending)
            self.assertEqual(vllm_worker._answer(output), answer(9))
        self.assertEqual(vllm_worker._answer(
            SimpleNamespace(finish_reason="length", text=answer(9))), "")

    def test_empty_skips_gpu(self):
        with patch("agent.slurm.subprocess.run") as submit:
            self.assertFalse(score_and_filter([]).accepted)
            submit.assert_not_called()

    def test_job_failure_prevents_delivery_and_writes(self):
        with patch("agent.main.fetch_all", return_value=[paper("a")]), patch(
            "agent.main.load_seen", return_value=set()
        ), patch("agent.main.post_to_slack") as deliver, patch("agent.main.save_seen") as save, patch(
            "agent.slurm.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "1002")
        ):
            with self.assertRaisesRegex(RuntimeError, "Slurm scoring failed"):
                main()
        deliver.assert_not_called()
        save.assert_not_called()

    def test_missing_replies_fail_closed(self):
        def sbatch(cmd, **kwargs):
            (Path(cmd[-3]) / "results.json").write_text("[]")
            return subprocess.CompletedProcess(cmd, 0, "1003")
        with patch("agent.slurm.subprocess.run", side_effect=sbatch):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                slurm.run_inference(["one"])

    def test_dry_run_with_realistic_webhook_never_posts_or_saves(self):
        with patch.dict(os.environ, DRY_RUN="true"), patch(
            "agent.main.fetch_all", return_value=[paper("a")]
        ), patch("agent.main.load_seen", return_value=set()), patch(
            "agent.slurm.run_inference", return_value=[answer(9)]
        ), patch("agent.slack.httpx.Client") as client, patch(
            "agent.main.save_seen"
        ) as save, patch("agent.main.record_posted_papers") as record:
            main()
        client.assert_not_called()
        save.assert_not_called()
        record.assert_not_called()

    def test_schedule_slots_and_successor_before_failure(self):
        for hour, next_hour, day in [(7, 8, 1), (8, 20, 1), (20, 8, 2)]:
            slot = cluster._next_slot(datetime(2026, 12, 1, hour, tzinfo=timezone.utc))
            self.assertEqual((slot.hour, slot.day), (next_hour, day))
        cluster.NEXT.write_text("21")
        with patch.dict(os.environ, SLURM_JOB_ID="21"), patch(
            "agent.cluster.subprocess.check_output", return_value="22;demo\n"
        ) as submit, patch("agent.cluster._check"), patch(
            "agent.cluster._webhook", return_value="socket"
        ), patch("agent.main.main", side_effect=RuntimeError("down")), patch(
            "agent.weekly_digest.run_weekly_digest"
        ) as weekly:
            with self.assertRaisesRegex(RuntimeError, "down"):
                cluster._tick()
            self.assertEqual(cluster.NEXT.read_text(), "22")
            cluster._tick()
            weekly.assert_called_once()
            submit.assert_called_once()
            self.assertNotIn("SLACK_WEBHOOK_URL", submit.call_args.kwargs["env"])

    def test_existing_state_is_preserved(self):
        cluster.STATE.mkdir()
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            cluster.dispatch("init")

    def test_stop_invalidates_successor_and_never_posts(self):
        cluster.NEXT.write_text("34")
        with patch("agent.cluster.subprocess.run") as cancel, patch(
            "agent.cluster._schedule"
        ) as enqueue, patch.dict(os.environ, SLURM_JOB_ID="34"):
            cluster.dispatch("stop")
            cluster._tick()
        cancel.assert_called_once_with(["scancel", "--name=paperbot-tick", "34"], check=True)
        self.assertFalse(cluster.NEXT.exists())
        enqueue.assert_not_called()

    def test_insufficient_gpu_request_rejected_before_submission(self):
        with patch.dict(os.environ, PAPERBOT_TP="8"), patch(
            "agent.slurm.subprocess.run"
        ) as submit:
            with self.assertRaisesRegex(ValueError, "PAPERBOT_GPUS"):
                slurm.run_inference(["paper"])
        submit.assert_not_called()

    def test_group_readable_secret_rejected(self):
        key = self.base / "webhook"
        key.write_text("https://hooks.slack.com/services/example")
        key.chmod(0o644)
        with self.assertRaises(RuntimeError):
            cluster._webhook()
