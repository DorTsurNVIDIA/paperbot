# Scheduled Paperbot on Slurm

The cluster runs the entire pipeline. No public inference endpoint, running laptop, GitHub runner, or long-lived vLLM server is required. Keep the existing GitHub workflows unchanged until the cluster audit succeeds.

## Prepare once per cluster

Use a trusted, reviewed checkout on a shared filesystem accessible to the login, CPU and GPU nodes. The controller needs Linux, Python 3.12 at `/usr/bin/python3`, Slurm clients, outbound HTTPS to paper sources and Slack, and permission to submit jobs from CPU nodes. The shared filesystem must support file locking and atomic rename. Use the same CPU architecture for setup and the CPU partition.

1. Stage a trusted model checkpoint and a compatible vLLM environment on shared storage. For [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), use a build with [vLLM Qwen4 support](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and its tokenizer dependencies. The reference tokenizer executes Python from the checkpoint. Enable `PAPERBOT_TRUST_MODEL_CODE=1` only with reviewed, pinned local files. Use an image built for the cluster architecture.
2. Copy `deploy/cluster.env.example` to a **private path outside the checkout**. Adjust the account, partitions, model and image paths. Use literal values with no shell expansion. For a shared virtualenv instead of Pyxis, omit `PAPERBOT_IMAGE` and set `PAPERBOT_WORKER_PYTHON` to its absolute Python path.
3. From the repository root run the following. The setup command installs CPU dependencies privately and seeds delivery history from the checkout only on first use. It submits no jobs.

```bash
bash deploy/setup.sh /path/to/cluster.env
python3 -m agent.cluster status
```

| Optional setting | Effect |
| --- | --- |
| PAPERBOT_GPUS | GPU reservation per node. Defaults to the tensor parallel size. Set to 4 for a whole-node partition with four GPUs. |
| PAPERBOT_TP | vLLM tensor parallel size, default 1. Start with 1 if weights and cache fit, even if the partition allocates whole nodes. |
| PAPERBOT_CPUS, PAPERBOT_MEM | CPU cores and host RAM for the GPU worker. Allow space for model offload and runtime. |
| PAPERBOT_CPU_QOS, PAPERBOT_QOS, PAPERBOT_CONSTRAINT | CPU QoS, GPU QoS and GPU constraint if required. |
| PAPERBOT_REASONING | Qwen4 reasoning effort. Start with low. Use off for shorter replies, or an empty value to omit this template option for other models. |
| PAPERBOT_CONTEXT, LLM_MAX_TOKENS | Context and response limits, default 8192 and 2048. |
| PAPERBOT_WALLTIME, PAPERBOT_DEADLINE_HOURS | GPU time limit and finish deadline including queue time, default 45 minutes and 6 hours. Keep the deadline shorter than the 7-hour CPU allocation. |

## Validate before enabling delivery

Each of these commands can use GPU time. Neither posts to Slack or writes delivery history.

```bash
python3 -m agent.cluster smoke
python3 -m agent.cluster audit
```

**Smoke** waits for one GPU job with two synthetic abstracts, capped at 15 minutes of runtime. It checks that the speculative decoding paper is accepted and the unrelated paper rejected. **Audit** queues a CPU job that fetches a one-day sample, compares it with the local state, and runs the real scorer only if there are unseen papers. Inspect the job's log and `.paperbot/audit.json`. Verify nonzero scored volume, no failed or deferred papers, plausible scores and faithful summaries. Confirm the report timestamp matches this run.

## Switch the scheduler

1. Stop other production writers. If moving from GitHub Actions, disable the **Daily Papers Agent** and **Weekly Paper Digest** workflows and wait for active runs to finish. Update the three files under `.paperbot/state/` from the latest production state before starting. The cluster maintains its own copy. Avoid using GitHub backfill delivery against stale repository state.
2. Have your approved secret manager provide the Slack incoming webhook as a single line in `.paperbot/webhook` readable only by the owner (0600 or 0400). Keep the checkout private. The worker is submitted with a clean environment, and its inputs contain only prompts and model settings. Jobs run under your user account, so the worker image, filesystem access and model code must be trusted.
3. Enable delivery only after reviewing the audit.

```bash
python3 -m agent.cluster start
python3 -m agent.cluster status
```

The initial CPU job becomes eligible at the next **08:00 or 20:00 UTC** slot. Slurm queues can delay execution. Each CPU job queues its successor before fetching, deduplicating and scoring. Slurm starts at most one GPU job per nonempty crawl. The GPU worker reads one conversation per paper and exits after returning scores. The controller ranks results, posts to Slack, saves the existing retry and delivery state, and checks for a missing recap of the previous ISO week. The recap runs with the first eligible daily job that has history for that week.

## Monitor, recover and move

- Check `python3 -m agent.cluster status`, `sacct -j JOB_ID`, and private `.paperbot/paperbot-*.log` files. Failed worker logs are under `.paperbot/spool/`. Retain logs according to your storage policy.
- A failure after the successor is queued leaves the next run scheduled. If Slurm cancels the pending job or the controller dies before scheduling its successor, check for live jobs first, then run `stop` and `start`. Delivery and state writes are separate operations. Check Slack before replaying a job interrupted during delivery.
- To upgrade or move, run `python3 -m agent.cluster stop` on the old checkout. This waits for any active run to release the lock and cancels the next job. Verify it stopped. Back up and transfer only `.paperbot/state/` to the new private checkout before setup. This directory holds seen IDs, posted history and delivered weeks. Do not transfer the queue marker, Python packages or credentials. Restore the webhook from the secret manager, run setup with the new profile, audit and start. For an in-place upgrade, keep the state directory, pull reviewed changes and run `bash deploy/setup.sh`.
- To change models, update `LLM_MODEL`, reasoning options, runtime and GPU settings in the private profile. Re-run smoke and audit before activating the new configuration. The model must support a chat template and Paperbot's existing JSON rubric.
