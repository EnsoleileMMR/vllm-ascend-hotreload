# Named deployments and reversible trials

This experimental Linux interface is separate from the legacy HTTP benchmark. Use it only in an isolated development service. An installed package alone does not opt a vLLM service into management.

## Comparing a complete Worker edit with a fresh service

See the [Chinese walkthrough and experiment results](RESTART_EQUIVALENCE.zh-CN.md). This is an opt-in policy for development. Keep the editable checkout outside the installed packages and the approval store outside the checkout. Only use trusted code and trusted references.

* Use `plan --worktree DIR --restart-equivalent` to check the complete tracked delta. The adapter locates live methods and module functions from their source identity, Worker objects and reachable references. It swaps each original function's code once and keeps its identity. Temporary call probes are removed before the final inference check. A plan and a restored trial become stale on subsequent source changes.
* Without a cold reference the check is against the running baseline. A changed answer or a changed logits digest causes recovery of the prior state. `matches_target` is null. This policy cannot certify a new intended behavior.
* To change behavior, run an independent `serve --name fresh --boot-worktree DIR --restart-profile ID -- vllm serve ...` using the same release, weights, runtime and arguments. Only the HTTP port may differ. Use `--target fresh boot-check --json` to inspect the changed files on each Worker. `--target fresh restart-reference --request-id sample --json` measures two matching waves on every supported rank. Protect this receipt like a code approval. Its SHA-256 identifier does not authenticate the author.
* Launch the live service with `--workspace DIR --restart-profile ID --restart-ref FILE_OR_DIR`. A private directory can start empty. A plan reports `REFERENCE_REQUIRED` and the expected filename until the operator installs the receipt as `<snapshot>.json`. Use a separate directory for each profile. A change in approval between plan, trial and apply cannot silently select a different target. The full-worktree policy is automatic for worktree proposals in this mode.
* After `trial`, `apply` and `rollback`, run `ascend-hotreload verify-restart --cold cold.json --trial trial.json --apply apply.json --rollback rollback.json --json` for an offline consistency check. This compares the observed probes, scope and resource identities, with no access to a running service.

The reference is a sampled behavioral contract. It does not prove equivalence for untested inputs, hidden state or arbitrary Python dependencies. Only one complete revision may be active. Undo it before switching to a different snapshot. Startup-dependent changes require a fresh service. No running process is restarted automatically.

## Quick start

Use the Python environment that runs vLLM. Install this project there, then pass the complete native invocation after the separator.

```bash
python -m pip install -e .
ascend-hotreload serve --name dev -- vllm serve "$MODEL" --tensor-parallel-size 2
```

Leave the first terminal running. In another terminal with the same UID, environment and local filesystem namespace, inspect the effective profile.

```bash
ascend-hotreload list --json
ascend-hotreload --target dev status --json
ascend-hotreload --target dev sites --prefix runner. --json
```

A `READ_ONLY` snapshot reports the blockers of the current adapter. `API_ONLY` means only API-owned method changes can be coordinated. `READY` means the single-engine adapter is connected. `GROUP_READY` means the local API group has an all-core adapter. Status does not issue a collective. A plan checks actual membership and may still refuse a site, graph or configuration. The following example requires a service where `runner.sample` exists and actually runs during generation. Choose an active site from the inventory.

```bash
ascend-hotreload --target dev plan --kind python --site runner.sample --variant observe --max-level L0 --json
ascend-hotreload --target dev trial --kind python --site runner.sample --variant observe --request-id exp-1 --json
ascend-hotreload --target dev receipt --request-id exp-1 --json
ascend-hotreload --target dev apply --trial exp-1 --expected-revision 0 --request-id pub-1 --json
ascend-hotreload --target dev rollback --to 0 --expected-revision 1 --request-id undo-1 --json
```

Use `trial --plan PLAN_ID` to try a previously returned plan. The sample IDs are scoped to this launch and these exact commands. Retrying the same operation with the same ID returns its receipt. A different operation using that ID returns `REQUEST_CONFLICT`. Retain the ID when the CLI times out. Do not submit another change when recovery is pending.

The list command reads private local control sockets. It returns a deployment name, session, revision and observed topology. Use `--after` with the `next_after` cursor to see more names. A stale or unreachable socket is marked `UNAVAILABLE`. Verify the target explicitly and pass the returned `--session` before issuing a write.

## Editing a Git checkout

For a local development service, the operator may explicitly trust a separate checkout. Start from an installed copy of vLLM and vLLM-Ascend matching its Git HEAD. Do not put the editable checkout on the server import path. The controller checks the method against the loaded installation. It never imports the candidate module to discover what changed.

```bash
ascend-hotreload serve --name dev --workspace /work/vllm-ascend -- \
  vllm serve "$MODEL" --tensor-parallel-size 2

# In a second terminal, edit one supported method or kernel in the enrolled checkout.
cd /work/vllm-ascend
ascend-hotreload --target dev plan --worktree . --max-level L4 --json
ascend-hotreload --target dev trial --worktree . --benchmark 5 --request-id exp-2 --json
ascend-hotreload --target dev apply --trial exp-2 --require-gain --request-id pub-2 --json
```

* Trusting a checkout grants its code the service's privileges. Use a private checkout controlled by a trusted developer. The session signs a frozen method or registered Triton edit with an in-memory key. The child only receives its public key. This opt-in development path cannot replace a preconfigured offline approval store.
* A clean diff is a no-op. By default the working tree must have one changed definition in one tracked file. Use `plan --worktree . --file vllm_ascend/worker/v2/model_runner.py` to select a changed file explicitly when the checkout also contains tests or other edits. This selects **all** changed method bodies within the file. Use the exact repository-relative Git path. For a single method check `source.path`, `source.scope` and `source.excluded_files` before trying the plan. Other files are excluded from the signed candidate. New paths, links, changed HEAD and structural changes are refused.
* On `NO_LIVE_TARGET`, inspect `diagnostics` if present. An `OVERRIDDEN_METHOD` names the callable currently resolved on a subclass. Its base implementation might still be invoked through `super()`. `BASELINE_NOT_VERIFIED` means the current binding could not be matched to the enrolled baseline. The launcher never switches targets based on a hint. The `sites` response can include a module, qualified method and package-relative `source_path` when the running implementation can be identified.
* With `--all-matches`, adjacent model forward edits across one or more selected files share a single signed package. The map binds each definition to an exact set of receivers. Each Worker checks every set against the running model before installation. The combined target list is limited to 128 receivers and 8 KiB of paths. A graph update captures the whole set once and requires each receiver in each bucket. Missed captures identify the shape, number of misses and first missed site. On rejection inspect `failure_at.first_error` in the engine evidence before the final release step.
* If the same method supplies many eligible layer instances, use `--site model.…forward` to scope a single instance. Synchronous instance methods and plain `@staticmethod` definitions preserve the original binding, globals, defaults and signature. A preexisting `__class__` cell for zero-argument `super()` is reused.
* For a managed runner, `sites --prefix runner.` can also list `prepare_inputs`, `_prepare_inputs_impl` and `execute_model` when present. They run on the host. Keep tensor layouts, graph requirements, state transitions and collective order compatible with the running deployment. The V2 Ascend `NPUModelRunner.sample_tokens` adapter checks the installed `runtime_guard_sample_tokens` wrapper. For V2 `execute_model` it verifies both the PyTorch inference context and Ascend `runtime_guard_step`, including wrapper code, globals and each closure link. New closure cells point at the candidate, retaining inference mode and the wave guard. Unsupported wrapper stacks are refused. An eligible method still has to run in the canary.
* A registered kernel decorated with `@triton.jit` is rebuilt as a separate JIT object, preserving the old launcher and cache for restoration. An existing `do_not_specialize` literal list or tuple of argument names is preserved. A same-module helper with a unique chain of direct JIT callers to one registered entry can be edited as well. The adapter checks caller source hashes against the baseline, rebuilds the chain from the helper outwards in private namespaces and reports `rebuilt_chain`. The package must pass the registered launch ABI, numerical and write-guard checks. Dispatches in an unedited sibling cannot establish a hit. Entry-level evidence does not prove an individual instruction survived compiler optimization. Fan-out, indirect or conditional helper calls, cross-module aliases and autotuned families need a dedicated adapter.
* A trial uses the frozen plan even if the user edits the file again. A failed canary never becomes a verified trial. The optional benchmark performs one warmup and 3–15 timed samples in each phase, before the edit, with the candidate, and after restoration. Single-stream measurements report elapsed time, throughput, and TTFT/TPOT only when the first response contains one token. For a supported DP group each sample routes one request to each replica concurrently and divides the total generated tokens by wall time for the whole group (`dp_wave_tokens_s`). The check compares output digests in DP rank order. A positive verdict requires disjoint sample ranges and no more than 5% drift between baseline medians. This conservative heuristic cannot predict production performance. `--require-gain` refuses promotion without a positive verdict.

### Editing repeated model layers

An ambiguous worktree edit returns the number of matched receivers and up to 100 eligible paths. Use `--site` for one path or opt in to all matching model instances.

```bash
ascend-hotreload --target dev plan --worktree . --all-matches --json
# Review spec.targets and use the plan_id from this response.
ascend-hotreload --target dev trial --plan "$PLAN_ID" --request-id layers-1 --json
```

The scope is the sorted list of independent `model.*forward` paths shared by all Workers. A single match follows the ordinary path. A group can contain 2–128 paths totalling at most 8 KiB. Shared aliases are excluded during discovery. The exact set is bound to the signed approval and checked again at prepare. Each layer retains its own receiver. One capture pass must reach every member in every full-graph bucket. Eager canaries must hit every member. Partial installation is restored in reverse order. A group owns its individual slots until undo.

The Worker retains inspectable source for up to 32 simultaneously live signed Python or Triton modules. It can reclaim unreferenced source after a trial, including function cycles under pressure. This does not unload any native libraries or clear process-global JIT caches.

### Optional stock logprob gate

Use a stock vLLM endpoint with the same weights, tokenizer and intended settings. The model label is recorded for provenance. It cannot prove the identity of the checkpoint. Use public token fixtures only. References are included in plans and receipts. Keep the files outside the enrolled checkout.

```bash
printf '%s\n' '[[101,103,109,117,131],[146,158,167,188,190]]' > /tmp/probe-ids.json
ascend-hotreload reference --base-url http://127.0.0.1:8000 --model "$MODEL" \
  --tokens /tmp/probe-ids.json --rounds 3 --atol 0.001 --max-bias 0.0002 --json > /tmp/stock.json
ascend-hotreload --target dev plan --worktree . --logprob-ref /tmp/stock.json --json
ascend-hotreload --target dev trial --plan "$PLAN_ID" --request-id stock-1 --json
```

The tolerances above are examples. Pick them for your workload. The CLI uses the stock `/v1/completions` endpoint with prompt logprobs and returned token IDs. Pass an environment variable name via `--api-key-env` if needed. Only the local client reads this credential. Each of 2–5 stock rounds must agree with the first under the selected bounds. Up to 16 sequences and 512 scored positions fit in one check, subject to a 10 KiB compact reference and the 24 KiB control request limit. Each sequence's first token is unscored.

On each DP replica the measured logprobs of the supplied tokens must satisfy the maximum absolute error and absolute signed mean error bounds. `--max-bias` defaults to `--atol`. The plan pins the reference. A trial checks baseline, candidate and restored baseline. Applying a trial checks the gate again. An invalid baseline prevents installation. A failed candidate is undone under the same admission lock. An unverified restoration leaves the service isolated. A rollback validates the restored version. The existing smoke checks remain mandatory. This gate needs an engine adapter and reliable prompt probabilities. Check `features.prompt_scoring_blocker` for fast KV sharing, disabled logprobs or Ascend fine-grained LM-head TP. These settings block only this optional check. Run the reference command against a stock deployment known to support prompt scoring.

For a private admin PUT, provide this JSON object inline under `verify.logprob_ref` alongside `smoke: true`. The server never opens a caller-provided reference path or URL. A no-op changes no state and runs no verification waves.

### Create an edit checkout from the installed packages

Use `ascend-hotreload init-workspace --dest /work/edits --package vllm_ascend --package vllm --json` once, in the same environment as the server. Omitting both package flags selects only vLLM-Ascend. The destination must be new. The command discovers top-level Python packages without importing them, copies regular Python modules, and creates an independent local Git baseline. Check the source paths and commit in the response. Start the service outside this tree and pass `--workspace /work/edits`. Never put the edit tree on the service's module search path.

### Launch identity and offline receipts

Capture the `session` field returned by `status` once. Add `--session "$SESSION"` immediately after `--target dev` for the rest of the workflow. A relaunched controller returns `STALE_SESSION` before checking receipts or preparing a write. Rediscover, review and re-plan before addressing the replacement.

```bash
ascend-hotreload --target dev --session "$SESSION" receipt --request-id exp-1 --archived --json
```

This explicit offline query only reads an existing local receipt. It never attempts to resume a transaction. A completed record has the outer code `ARCHIVED_RECEIPT` and the original result under `receipt`. Incomplete records return `RECOVERY_REQUIRED`. Retain the private session directory to use this feature after shutdown. Historical evidence says nothing about the live process. On the private HTTP adapter, pass the exact `session` from GET as an optional top-level field on PUT. A stale launch returns HTTP 409, including on a dry run.

### Independent scheduler calibration

If the full result differs, inspect `limit_difference` in the engine receipt.
`TOKENS_CHANGED` counts changed output sequences and records up to eight zero-based
`wave`, `dp` and per-replica `request` positions. `SCORES_OR_RANKS_CHANGED`
means all sampled token digests matched but at least one score or rank differed.
`UNCLASSIFIED` means the per-request evidence was missing or inconsistent.
This diagnostic has no effect on approval. It remains visible when an independently
approved target differs from the original service.

The default scheduler policy compares generated tokens, ranks and top log probabilities exactly. A batch change may change the last two even when tokens agree. To approve an independently reproduced target, launch a fresh, isolated single-engine service with `serve --limits-profile BUILD_ID`, the desired effective limits and no approved pins. Keep all unrelated settings and static capacities fixed. For an 8 to 4 change, start with `--max-num-seqs 8 --max-num-active-seqs 4 --max-num-batched-tokens 2048`. Use an ID specific to the weights, tokenizer, images, plugin build, hardware and workload settings.

```bash
ascend-hotreload --target cold limits-reference --prior-max-num-active-reqs 8 \
  --prior-max-num-scheduled-tokens 2048 --request-id cold-a --json
```

Run this as the first transaction on that cold service. It closes admission, measures the original workload twice on the new limits and returns a receipt without advancing the publication revision. Check the two samples and metadata. On explicit approval, launch the separate original deployment with the same `--limits-profile BUILD_ID`, `--limits-pin APPROVED_SHA256`, and the original effective limit of 8. Plan a regular scheduler change to 4. The exception applies only to a matching fingerprint, configuration transition and candidate output. Rollback must still match the original baseline. Reuse the request ID for a retry. Paired and grouped engines cannot use this exception.

To keep the original engine resident across calibration rounds, opt in once with
`hr serve --limits-profile BUILD_ID --limits-ref DIR -- vllm serve ...`.
Create a dedicated directory outside the edit workspace with mode 0700.
Only put reviewed approvals in it. A user who can write there can authorize output changes.
Keep the independent cold service free of both `--limits-ref` and `--limits-pin`.
Save its full JSON response outside the directory. Review the identity, prior and desired
settings, both observations, and the output digest before publishing.

```bash
# On the independent cold deployment, as its first transaction
ascend-hotreload --target cold limits-reference --prior-max-num-active-reqs 8 \
  --prior-max-num-scheduled-tokens 2048 --prior-long-prefill-token-threshold 0 \
  --request-id cold-7 --json > cold-7.json

# On the original host, after explicit review of cold-7.json
set -eu
test -n "$DIR" && test -d "$DIR" || exit 1
pin=$(python -c 'import json, re, sys; p=json.load(open(sys.argv[1]))["pin"]; print(re.fullmatch("[0-9a-f]{64}",p)[0])' cold-7.json)
install -m 600 cold-7.json "$DIR/$pin.json"
echo '{"settings":{"max_num_seqs":7}}' | hr try --target dev --spec - --benchmark 0 --request-id test-7
```

The example assumes the independent service was started with `--max-num-seqs 8 --max-num-active-seqs 7`.
The directory is consulted only on a changed scheduler result, including a later apply by trial ID.
An exact pin binds the two samples to the profile, model configuration, runtime versions, workload,
limits and output. It cannot independently attest to the weights or the origin of a file.
The receipt must be a single-link, owner-only regular file. Missing or invalid receipts never
approve a difference. The short response reports `reference_status`, the basis of comparison
in `validation`, and observed per-core peaks in `observed.before`, `after`, and `restored` when available.
Move a receipt out of the directory to revoke future approvals. An active publication stays active
until rollback. Retry changed inputs or a changed approval with a **new** request ID.
An explicit `--limits-ref FILE` loads a single pin at startup, just like `--limits-pin`.
Directory removal cannot revoke those startup pins.

### Experimental paired verification

For two independently managed services using Ascend `MooncakeConnectorV1` and distinct `kv_producer` and `kv_consumer` roles, enroll both sides with `serve --name prefill --pd-peer decode` and `serve --name decode --pd-peer prefill`. Supply the full native vLLM commands after their separators. If the peers run on different hosts, supply an absolute path to a securely forwarded peer controller socket on **each** machine. Use private mode-0700 parent directories and the same trusted operator. This grants full management access. The plugin never creates a tunnel or an extra TCP listener.

Use the usual plan, trial, apply and rollback commands on the side to modify. Review `runtime.pair`. Both deployments must have complete matching KV evidence, local all-core management and no pending transfer. One Worker or scheduler change can be active across the pair. This path cannot convert cache formats or change two sides together. Other connectors and unsupported configurations retain their native launch and read-only behavior.

Both services fence their API processes before a transfer. The verification passes route a deterministic prompt through prefill and decode, covering every DP replica. Each decode must report a successful remote receive for the matching request, including a positive number of newly loaded tokens. Silent recomputation cannot pass. Compare output digests, per-route received lengths and phase results in `evidence.engine.pd`. The supervisor never persists the connector handoff. If an engine or the peer can no longer confirm a decision, keep the pair isolated and recover the affected services. There is no time-based automatic release. CPU tests simulate heterogeneous PCP4 and DP4 topologies and the Mooncake callback. Actual transfers and multi-host serving remain unverified.

## Declarative configuration and the private HTTP adapter

Pass a JSON object containing `settings`, `code` or `kernels` to `plan --spec FILE` or `trial --spec FILE`. Up to eight independently reversible changes share an admission interval and one published revision. If a later step fails cleanly, prior steps are undone in reverse order. A compound undo that cannot be verified isolates the instance. Unspecified fields stay unchanged. Repeated desired values return `NOOP`.

For stdin use `plan --spec -`. The 16 KiB limit, duplicate key rejection and finite-number checks also apply to piped specifications. The status spec reports observed topology and a limited set of startup values. Physical cache, startup, parallelism and model identity changes cannot be applied automatically. Check `blocked_settings` for each blocked field. The entire request is rejected if any required adapter is unavailable. The top-level response prioritizes cold deployment, L6, L5 and unsupported L4, in that order.

Use one or more `--file` flags with `--worktree` to select up to eight executable definitions in total. The order follows the files selected, then the declaration order within each file. The controller freezes those edits before locating owners. It rejects the entire selection if a target is missing, ambiguous or duplicated. It also refuses multiple changed JIT definitions in the same module because they may invalidate a shared caller. `--site` can disambiguate only one changed definition. `--all-matches` may expand multiple model forward receivers in the same plan as a unique API target on a single engine. For a batch inspect `source.paths` (unique paths), `source.files` (one record per changed definition), `source.excluded_files` and the ordered `spec.changes`. The engine still checks for overlapping graph ownership during planning.

```json
{
  "settings": {"max_num_active_reqs": 4},
  "code": [{"kind": "python", "target": "runner.sample", "source": "observe"}]
}
```

For HTTP clients add `--enable-reconfigure` **before** the launcher separator. Only this switch creates a separate mode-0600 `admin.sock`. A compatible API process is still required. The default business port has no management endpoints.

```bash
sock="${ASCEND_HOTRELOAD_HOME:-/tmp/ascend-hr-$(id -u)}/dev/admin.sock"
curl --unix-socket "$sock" http://localhost/v1/admin/engine
curl --unix-socket "$sock" -X PUT http://localhost/v1/admin/engine \
  -H 'Content-Type: application/json' \
  -d '{"spec":{"settings":{"max_num_active_reqs":4}},"max_level":"L4","dry_run":true}'
```

The supported subset uses registered variant names or previously approved digests in `source` and `package`. Use a stable `request_id` and `expected_revision` for PUT writes. `verify.smoke` cannot be disabled. POST a complete signed grant to `/v1/admin/engine/packages?kind=...&site=...&sha256=...` with `application/octet-stream` to populate an operator-configured store. Verification binds the existing approval key, profile, site, kind and hash. No arbitrary file paths or unsigned source uploads are accepted. GET reports current settings in scheduler units, active overrides and up to 128 recent successful changes. The `max_num_seqs` and `max_num_batched_tokens` aliases affect live admission and step limits within preallocated capacities.

## What happens

* The launcher owns an exclusive local name lock. It starts the native child and keeps an independent controller. Business traffic reaches the original API port directly. The private directory defaults to `/tmp/ascend-hr-UID/NAME`. Set `ASCEND_HOTRELOAD_HOME` to choose an existing private absolute parent. Only processes trusted as the same user should share this namespace.
* The launcher adds the Worker extension when no conflicting flag or config file is present. With `--config`, `-c` or an explicit `--worker-extension-cls` it leaves the command untouched. The opt-in plugin adds a named RPC to vLLM's WorkerWrapperBase, keeps the participant on the wrapper and delegates to the existing Worker. No user extension methods or initialization hooks are replaced. A missing or conflicting wrapper hook disables this adapter. The launcher preserves selected plugins and optional features. For default discovery a small startup adapter extends the endpoint factory. A managed endpoint adds no HTTP management routes. API processes register their own Unix sockets. Status reads their metadata without running a Worker collective.
* The controller makes a frozen plan bound to the service instance, published revision, selected candidate and effective profile. It checks the live plan again before any write. A limit such as `--max-level L1` refuses an L1 kernel that would also require L2.
* The API adapter owns local admission, a process lock and the EngineCore and Worker phase machine. Each operation uses one closed admission interval. Default `--on-busy refuse` refuses to start a change on a busy instance. Opt-in `--on-busy drain` lets existing streams finish. A canary must execute the changed code and pass the applicable numerical checks.
* While admission is closed, each managed frontend can hold up to 256 new HTTP requests for up to 90 seconds. Set `serve --queue-capacity N --queue-timeout SECONDS` before the separator to change this, or use capacity 0 for immediate refusal. Overflow, timeout and quarantine return 503 with Retry-After. New WebSockets receive close code 1013. Waiting requests contribute to the `admission` counters in status and do not count towards the drain. Keep client and proxy deadlines in mind.
* A successful trial switches A → B → A before reopening admission. Physical worker or scheduler generations advance, while the published revision stays fixed. A publication switches A → B and increments the revision. An undo publishes the previous contents under another revision. A failed restoration or lost confirmation requires recovery. An uncertain decision never counts as a successful rollback.
* Intent and final receipt are saved under the per-launch session directory. The runtime journal records individual decisions. Do not replay a journal into a new process. The current controller does not adopt a running service after a crash.

## Scope of this iteration

The transaction adapter uses the existing approved Python, Triton, native package and scheduler/logic KV mechanisms. See [live runtime](LIVE.md) for the security and verification model. A trial of the observe variant is a path-coverage test. A correctness check alone establishes no performance improvement.

The full transaction adapter currently covers one local API and EngineCore with TP workers. By default only the most recent publication has an undo right. A trial or rejected operation preserves that right. A successful explicit undo consumes it. The restored code remains eligible for a new compatible publication. Use `ASCEND_HOTRELOAD_HISTORY=multi` at launch only for the legacy bounded stack (up to 16 Worker layers). The status includes `rollback_target` and, under the single-parent policy, `rollback_depth`. The `publications` list tracks active ownership, including still-live independent slots. Replacing an already occupied site requires undoing its publication. Put an operation that needs graph recapture before other Worker changes. An enabled prefix cache is cleared only inside the drain window, never by a query. Logical KV allocation does not release physical HBM.

The API-only adapter can coordinate multiple local frontends for API-owned L0 changes. All expected members must be present. It drains ingress, verifies tokens and logprobs per frontend and records a decision before exposing a new revision. It does not run Worker collectives.

### Local DP and multiple API servers

Keep the same native invocation, including DP and TP. For example, a DP2 TP4 service on eight available devices can use the following commands.

```bash
ascend-hotreload serve --name group -- vllm serve "$MODEL" -dp 2 -tp 4
# From another shell
ascend-hotreload --target group status --json
ascend-hotreload --target group plan --kind scheduler --max-num-active-reqs 4 --json
```

For Worker changes and scheduler budgets, the group coordinator first closes **every** registered ingress. One deterministic frontend calls `call_utility_all_async`. It checks the full engine index set, the engine IDs, a fresh call ID and all Worker replies. Every DP replica receives the same explicitly routed verification wave. A missing acknowledgment after a possible write holds the deployment for recovery. Scheduler changes stage writes while drained, compensate a declined installation, and verify peak usage and output on every core.

A group revision can combine Worker changes and scheduler limits. API methods, EngineCore code and KV quotas cannot enter these batches. Local, unpaired engine changes on disjoint resources can build on earlier publications. Every frontend checks the ordered history and the engine leader checks its internal records. Roll back in reverse publication order. Reusing an occupied target, overlapping graph ownership, group API changes and paired deployments still need a prior rollback.

This adapter is experimental. CPU integration covers simultaneous API servers, multiple cores, simulated TP Workers and graph captures. A separate Qwen4-35B-A3B Eager run on two Ascend 950DT devices verified DP2/TP1 update, replay and rollback for a Worker method, a Triton edit and a native HC variant. All 140 sequences in an idle comparison matched. Throughput passed the 2% tolerance, while both tail latency metrics were inconclusive. Another DP2/TP1 run with expert parallelism enabled verified two successive publications and their reverse-order rollback. See the [hardware observations](ARCHITECTURE.zh-CN.md). External or hybrid load balancing, multiple nodes, PP, KV transfer, speculative decoding, LoRA and missing runtime hooks may prevent a group change. PCP and DCP require successful membership, reachability and numerical checks and remain unverified on device. Segmented graphs, compiled code and device queues may restrict particular actions. Keep the original serving configuration. Unsupported operations are refused. L5 and L6 are not automatic.

### P/D format inspection

Use `ascend-hotreload --target NAME kv-format --json` on each node and save the results to separate files. Run `ascend-hotreload pair --prefill p.json --decode d.json --json` anywhere the CLI is installed. This read-only inspection supports differing P/D topologies, including PCP4 and DP4. It inspects Worker metadata on demand. The result never authorizes a write. A match describes the sampled fields only and cannot establish weight identity, connector interoperability or numerical equivalence. A missing Worker or unknown layout results in `KV_UNVERIFIED`. An incompatible role or dtype results in `KV_MISMATCH`.

## Verifying a fresh service

Run `python -m benchmarks.managed_plugin` in an isolated process in the serving image with `VLLM_PLUGINS` unset. This checks the installed vLLM loader, the two utility registrations, the original HTTP routes, the private socket and shutdown. It uses only a metadata fixture for the client. It does not load a model.

Use the following three-phase comparison on **the same devices**, running only one service at a time. Keep the model, port, parallel layout, engine flags, power settings and workload identical. Set a profile label for the exact combination you are measuring. The label is operator-supplied. Run the capture commands from the repository root with the test dependencies installed.

Use `--packed` on all three captures for a separate experiment where each group of `--concurrency` prompts shares one streaming HTTP request. Wait for a complete group before sending the next one. The client records per-prompt hashes in input order, even when choices arrive interleaved. The engine may still change its internal batches. `agreement.stable_native` counts prompts with matching outputs on both native launches. `agreement.managed_mismatch_on_stable_native` counts mismatches on that subset. Any baseline output drift keeps the overall verdict inconclusive.

```bash
capture=(python -m benchmarks.managed_idle capture --model "$SERVED_MODEL" \
  --base-url http://127.0.0.1:8000 --profile "$PROFILE" --concurrency 4)

# With a fresh native vllm serve process
"${capture[@]}" --native --output native-before.json
# After replacing it with a fresh managed deployment named dev
"${capture[@]}" --target dev --output managed.json
# After replacing that deployment with the original native invocation
"${capture[@]}" --native --output native-after.json

python -m benchmarks.managed_idle compare native-before.json managed.json native-after.json \
  --tolerance-pct 2 --drift-pct 3
```

Each phase sends a warmup round and seven measured rounds by default. Streaming completions request token IDs without logprobs. New synthetic inputs are generated each round and repeated across all three phases. An aggregated first chunk, invalid usage, missing tokens, a different managed port, or any prior managed transaction invalidates the sample. The report retains digests and time summaries. It checks output identity, throughput, TTFT and TPOT at p50 and p95. Native drift and the per-round slowdown relative to the two baselines determine `WITHIN_TOLERANCE`, `REGRESSION` or `INCONCLUSIVE`. The thresholds are adjustable screening criteria. A pass cannot prove zero overhead on other models, accelerators or workloads.

### Requests during a fenced trial

Run `python -m benchmarks.managed_traffic --target dev --base-url http://127.0.0.1:8000 --model "$MODEL" --plan "$PLAN_ID" --request-id load-1 --queued 4 --tokens 16 --output load.json` against an isolated service. It waits for an active stream and then for every frontend gate to close. It compares new arrivals to same-size bursts before and after the trial, checks the queue counters, and confirms the final receipt and revision. The trial restores the baseline. A 200 response alone cannot pass this check. Different burst controls give an inconclusive result.

## Upstream ideas

The scope model follows [vLLM RFC 73184](https://github.com/vllm-project/vllm/issues/73184). Design references include [RSInfer planning](https://github.com/open-agent-infra/RSInfer/blob/96e74decdb603de9a6fb595290f4c46247418f84/engine/core/deps/planner.py), [RedRSI candidate evaluation](https://github.com/redai-studio/RedRSI-Serve/blob/3fe886c99e183d4bc37497876c088717d0f8f9e3/redrsi_serve/runtime/hotswap.py), [Ascend method rebinding](https://github.com/grandolantow/vllm-ascend-hotswap/blob/06c0f62bff5695b75687656b4654861ae265a229/orsi_vllm_worker.py) and [SGLang's generation pause and model-update coordination](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tokenizer_manager.py).
