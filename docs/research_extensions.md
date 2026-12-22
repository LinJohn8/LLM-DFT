# Research extension notes

The baseline for this work is commit `000160d63ad5e5a4d11f1155d2df0608812b9cda`.
The defaults are lambda 0.22, beta 0.28, gamma 0.06, threshold 0.85 and
25 rounds. Existing experiments can override them.

Attention uses `W + gamma * (W0 - W) + lambda * Q * (A - W)`, then
clips at `min_attention` and normalizes. Evaluation interpolates each column
using `beta * W[k]`, then clips to [0, 1]. The comparison matrix has diagonal
1 and off-diagonal `-1/(N-1)`. Valence is `C @ M @ W + epsilon`, and
preference is `S @ P + V`.

The engineering feedback matrix normalizes inverse perceived distances across
each row. The paper feedback matrix uses exponential distance inhibition.
Legacy uncertainty uses AI disagreement, confidence and history variation.
Paper-aligned uncertainty normalizes its disagreement, history and ambiguity
weights. For both modes, historical non-full conditions remove direct AI
inputs by passing current evaluation as reference and 1 as confidence. Noise
is Gaussian with per-option scale `noise_scale * (1 + mean(U, axis=1))`.
Stopping occurs at a preference threshold or at the round limit.

The nullable `use_ai_attention`, `use_ai_evaluation` and
`use_ai_uncertainty` fields inherit the historical condition when unset.
`coupling_mode` accepts `dynamic`, `initial` and `uniform`. Only
evaluation's weight input changes. Valence continues to use dynamic attention.
E4's fixed-feedback condition holds the matrix built from each subject's
initial evaluation and uncertainty constant over all rounds. Its feedback-off
condition uses the identity matrix, which preserves previous preference
while removing feedback competition.
The E4 example explicitly lists dynamic, initial and uniform coupling, feedback
off, fixed-initial feedback and noise-off conditions.

The evaluation-only condition already provides the fixed-attention plus
dynamic-AI-evaluation comparison. E4 also includes
dynamic_attention_fixed_evaluation. In that condition, the model is queried
each round so the attention signal can remain dynamic, while the first AI
evaluation matrix is held fixed for the DFT update. The original per-round AI
evaluation is retained as M_t_ai_model in the trajectory and signal records.
The applied fixed reference is M_t_ai. This separates repeated movement toward
one fixed reference from movement toward a changing reference without changing
the evaluation-update equation.
The analysis output adds ai_reference_change_l2, the distance between the first
and last model-produced AI evaluation matrices. The applied M_t_ai field remains
the reference used by the DFT update.

Calibration searches the mean initial deterministic valence perturbation of
the supplied cases. One case gives per-subject calibration. Multiple cases give
a cohort mean calibration. Reachability ranges are sampled estimates, not
proof of the global range. The caller must handle an unmatched result and
retain the resulting parameters for a trajectory.

Set `parameters.target_strength` to compare several nonzero targets in E1.
The optional `cumulative_valence_l2` calibration mode uses `budget_rounds`
fixed mock or replay inputs. Within each pathway, it sums the deterministic
valence differences between pathway-on and pathway-off updates from the
same state at each round. It fits one constant parameter per pathway. If
the DFT decision occurs during the comparison window, subsequent steps
carry a counterfactual-extension flag.

Replay requires a JSONL record for each exact subject, scenario, round, source
and trace key. It does not react to the current state. Signal validation rejects
invalid dimensions, nonfinite values and out-of-range values. The guarded
provider factory only gates calls made through that factory. The old CLI uses
the old provider selection and may use its historical fallback.

The five disabled model entries in `configs/models.example.json` are a
configuration template. The OpenAI-compatible adapter supports unified or
split JSON requests and requires a model ID, endpoint, environment variable and
explicit live authorization. This adapter has not been tested against a live
service. Copy selected model entries into an E6 `provider.models` mapping
with `provider_type` set to `multi`, and supply their model IDs and endpoints.
Set `generation_mode` to `unified_call` or `split_calls`. Split confidence
generation receives the previously generated attention and evaluation signals.
Live adapters receive task context with neutral synthetic subject state. They
do not receive questionnaire-derived profiles, IDs, or DFT state.
An E6 config can set `context_mode: synthetic_state` only when
`data.synthetic: true` is also declared. Artificial Gaussian signal noise is
controlled separately with `simulation.signal_noise_enabled`,
`simulation.signal_noise_distribution` and `simulation.signal_noise_scale`.
Its realization and clipping audit are saved with the signal.
The independent `simulation.ai_signal_scale` parameter shrinks or expands
attention around uniform weights and evaluation and confidence around 0.5.
It is available for E5 sensitivity scans and defaults to 1.0.
Live provider request pacing is process-local, and the current runner executes
one request at a time. A configured `requests_per_minute` limit is applied
before each generic or legacy-adapter API request.

Corrected preprocessing derives stable IDs from source records when IDs are
absent. Identical rows require explicit IDs. It preserves precomputed prior
labels and scores and can reuse recorded normalization statistics. The
original preprocessing function remains available for historical reproduction.
Keyed random streams are available, but are not enabled by the historical CLI.

The JSON configurations in `configs/experiments` provide E0-E6 protocols, and
`python -m dft_ai_sim.cli` exposes list, validate, plan, run, analyze and plot
commands. E5-A through E5-D have independent configurations. Each successful,
failed or cancelled trajectory is saved as an individual JSON checkpoint.
Resume verifies configuration and input hashes, skips completed jobs, and
retries failures or cancellations. Runs record sample and preprocessing audits
and a manifest. E0 writes a historical difference report when supplied a
reference manifest. Without one it reports the missing history fields. The E0
runner uses legacy preprocessing and noise seeding, but exact reproduction
requires the original dataset, configuration, model outputs and environment.

E1 calibration can use mock or replay signals, and keeps the calibrated
parameters fixed during each trajectory. E3 saves mechanical and full-model
evaluation trajectories on the same executed time points. E5 accepts explicit
parameter lists and generated or user-supplied scenario matrices. E6 accepts a
mapping of model specifications and writes independent model directories.
Base noise is keyed by sample, scenario, batch, replicate and round for E1-E6.
Parameter grids accept explicit lists or inclusive `min`, `max` and `step`
specifications. Set `analysis.comparison_round` for a fixed-round comparison
and `analysis.include_extensions` to include recorded counterfactual steps
in that comparison. The decision-time summary always uses actual stops.

Paired comparisons require matching signal trace identities. Mock and replay
identities describe the input protocol, which permits comparisons between
conditions that stop at different rounds. The realized trace also has its own
hash. State-adaptive signals use the realized trace as their identity. The
E6 cross-model comparison pairs shared subjects,
tasks, batches, replicates, conditions and parameter settings while recording
both models' distinct signal trace IDs.

E5-A supports a two-parameter lambda-by-beta grid and a separate
single-parameter sensitivity configuration. Other bounded numeric
`SimulationConfig` parameters can be selected through the same
`parameters` field. Step grids use inclusive `min`, `max` and `step`
values; joint grids are explicit and never expand automatically to every
supported parameter.

## Experiment protocols

### Runtime configuration

E6 has two execution modes. In **live** mode, each trajectory fetches its
current round's AI signal. The Pilot uses task-only input by default.
For synthetic closed-loop work, set data.synthetic to true and set the
provider's context_mode to synthetic_closed_loop and state_source to synthetic.
The request uses dynamic state rounded to three decimal places. The simulation
continues to use its full-precision state.

**Signal Bank and Replay** uses two commands. Capture stores one sequence per
model, subject and scenario, shared across conditions and repeated samples.
Replay uses that sequence to calculate every requested DFT trajectory offline.
The constant-reference variant stores one AI frame per model, subject and
scenario and reuses it for every round of the configured horizon. Use the
temporal variant to retain round-to-round variation.

    python -m dft_ai_sim.cli signals plan --config configs/experiments/research/e6.json
    python -m dft_ai_sim.cli signals capture --config configs/experiments/research/e6.json --execute --allow-live
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6_replay.json --models-file outputs/signal_banks/research_e6.jsonl.replay.json --execute --non-interactive

Use --resume with the original capture destination to continue an interrupted
capture. The capture prints the generated replay models file after every bank
has complete coverage. Use --capture-protocol constant_reference and a separate
--destination for a constant-reference capture. The bank hash is checked before
Replay. Replay output records the execution mode and still includes the full
DFT state.

The capture configuration allows up to 100 simultaneous requests. Each model's
max_concurrency sets its worker count and requests_per_minute sets its pacing
when provided. The ledger batches disk flushes and acknowledges persisted
requests before transport. Unknown usage remains unknown in reports. During
isolated recovery its request reservation is retained as an estimated budget
debit. Consecutive unknown outcomes pause the affected model at
max_consecutive_unknown_per_model. In-flight requests may still finish.

Point provider.models_file at an ignored local copy of the five-slot template.
Claude uses the Anthropic Messages adapter. GPT, Grok and cloud Qwen use the
Chat Completions adapter. DeepSeek uses the same transport with its own options.
For Qwen via Ollama or llama.cpp, use the local template and select the server's
model ID and API path at a literal loopback address. Local state feedback also
requires local_closed_loop and allow_local_state. Local clients disable redirects
and environment proxy settings.

Auto selects declared strict schema, then JSON Object, then declared non-strict
schema, then Prompt JSON. Set supports_schema_constraints only when the model
accepts array and numeric bounds. Claude's native structured format is sent
through output_config.format. The local_grammar option requires a server that
accepts a Chat Completions response_format with type json_object and schema.
Python validates every numeric signal, including the attention sum. The default
strict numeric policy rejects invalid values. Clip-normalize retains the original
values and repair magnitude. Format retries are separately configured and billed.
Unified and split generation are independent protocols. Split confidence receives
the generated attention and evaluation. Transport status is IMPLEMENTED /
MOCK_TESTED / LIVE_VALIDATION_PENDING.

The staged plans use 15 subjects and one seed for Validation, and 100 subjects,
three seeds and one sampling batch for Core Research. Extended Robustness uses
the existing E5 repeated-sampling grid and separate feedback, process-noise,
decision-threshold and signal-strength sweeps. The independent E6 Pilot uses a smaller
budget. The following Live commands require your configured model and endpoint.

    python -m dft_ai_sim.cli config validate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli budget estimate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli signals plan --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli experiments run --config configs/experiments/pilot/e6.json --model model_01 --execute --allow-live
    python -m dft_ai_sim.cli signals capture --config configs/experiments/pilot/e6.json --model model_01 --execute --allow-live
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6_replay.json --execute
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6.json --model model_01 --execute --allow-live --non-interactive
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6.json --model model_01 --execute --allow-live --resume
    python -m dft_ai_sim.cli usage summarize --output outputs --experiment e6 --destination local_reports/usage
    python -m dft_ai_sim.cli archive inspect --output outputs/pilot/e6 --model model_01 --subject SUBJECT_ID --round 1

### Archive and accounting

#### Checkpoints and portability

The research CLI writes a compressed, checksum-chained batch for each committed
round by default. Each batch stores round state, applied signals and terminal
bookkeeping. The loader rebuilds the evaluation and AI history and restores
the legacy NumPy generator where used. Other research runs derive process
noise from the original seed, subject, task, batch, replicate and round. The
journal survives all archive modes and is reclaimed after the trajectory
artifact commits. A damaged final batch is set aside on resume. Damage in an
interior batch, an incompatible job identity or different input bytes stops
recovery. A run predating round checkpoints can rebuild an incomplete
trajectory using its saved request cache.

Configure recovery.checkpoint_interval_rounds to 1, 5 or 10, for example.
An abrupt exit can require recomputing up to that many uncommitted rounds.
Saved replies are reused. recovery.retry_failed controls retries of failed
trajectories. Budget and recovery setting changes are recorded in
run_configuration.json. A different model, task, mathematical setting or
input requires a distinct run directory. Keep the original code and pinned
dependency versions when moving a partially completed run.

The request journal records a reservation before dispatch and a pending event
before transport. A pending event without a durable reply becomes
request_outcome_unknown. The default stop_and_review policy stops when the
affected request is needed. skip_affected_trajectory records the failure and
continues. retry_with_unknown_usage_record retains the unknown occurrence and
allows an explicitly authorized new attempt if the budget permits. A hard
Token limit can still stop the run when prior usage is unknown. The dispatch
marker precedes transport, so it cannot establish whether a vendor received
the request or whether it charged for it.

Copy the entire run while stopped, including the manifests, run ID,
run_configuration.json, round_checkpoints, trajectories, request_usage.jsonl
and artifacts. Copy every referenced bank and its capture ledger and metadata
if capture itself is being resumed. Copy the exact input and normalization
files and any historical reference or replay prerequisites. Files under the
original checkout can be remapped using --old-root. Provide a compatible
local --config for paths outside that checkout. Each computer has its own
.venv, .env and credential provisioning. Coordinate which copy may write.

**Troubleshooting**

| Symptom | Action |
| --- | --- |
| Wrong Python, missing ensurepip, install error or NumPy without trapezoid | Install supported Python with venv support, rerun setup and use the launcher Python. |
| Missing key or endpoint | Enable a configured slot, supply its environment variable and verify HTTPS or literal loopback. |
| JSON mode rejected | Use an explicitly supported mode and validate the setting in a separate Pilot. |
| Low disk space | Free space or move the complete run and dependencies before resuming. |
| Corrupt checkpoint | Inspect the surviving prefix, then resume. Restore an intact copy for interior corruption. |
| Configuration mismatch | Verify the dataset and provider settings and use a new output directory for a different experimental identity. |
| Unknown request | Check provider records and choose an explicit recovery policy. |
| Budget exhausted | Review actual and unknown usage, update the relevant limit and resume with the compatible configuration. |

Each run owns request_usage.jsonl, run_id.json, checkpoint.json and per-seed or
per-model directories where applicable. Full mode writes per-attempt gzip files
under artifacts/llm_requests and per-trajectory AI and DFT round states under
trajectories. Signals-only keeps signal records and extension markers. Minimal
retains accepted responses in the journal for safe recovery and omits exportable
trajectory signals. A crash may leave an unresolved pending attempt. Resume
recovers completed gzip records before dispatching new requests. Required unknown
usage blocks new requests under a token cap.

The fixed capture plan preprocesses the same input and reports the sampled ID
union by seed and batch. A shared task matrix needs the same generation seed.
The supplied questionnaire has duplicate rows and lacks explicit subject IDs.
Its pilot and research templates use duplicate_row_ids=source_order, appending
an occurrence number only to colliding generated IDs. Preserve the input CSV
and its row order across capture and Replay. Supply explicit unique subject IDs
when row order or source files must change.
Each live model bank records task and generation identity, original and validated
values, and request IDs. Replay refuses missing rounds. Use a distinct bank for
each independent capture.

Project usage deduplicates journal events by request ID. Filters include --model,
--experiment, --start and --end. CSV, JSON and Markdown report known cloud and
local Token, estimated and unknown usage, Replay and cache reuse separately.
Known means and round percentiles include recorded known totals. Local throughput
uses end-to-end request time. Cached and reasoning counts are subsets unless the
transport reports disjoint buckets. Optional per-million input, output, cache
read, cache creation and reasoning prices produce estimates by currency. Budget
plans use configured assumptions. Intermediate outputs, test reports and local
model artifacts belong under ignored directories.

Root experiment JSON files are development examples. `pilot/` plans two
subjects and three rounds. `research/` plans 100 subjects, 200 rounds,
three seeds, two sample batches and two replicates. Task matrix seeds
are fixed across the process-noise seeds in these research examples.

| Package | Protocol |
| --- | --- |
| E0 | Original four groups and a matching historical reference |
| E1 | Human only and paired calibrated and uncalibrated single paths |
| E2 | Strict 2×2, eight factorial cells and fixed A/M confidence sensitivity |
| E3 | Analytic, fixed-reference, temporal replay and full DFT evaluation |
| E4 | Dynamic, frozen and uniform evaluation coupling, feedback and noise contrasts |
| E5 | Independently checked task conflict categories and paired parameter grids |
| E6 | Five-model Replay and separate model-specific Live designs |

Research E0 requires a reference with `data_sha256`, `replay_sha256`,
`preprocessing`, `scenarios`, `simulation`, `sampling`, `signal_source_id`,
`signal_trace_id` and `results`, plus the matching experiment configuration.
Use original task matrices, stopping settings, seed and Replay trace. The
proposed E0 plan reports missing history. Historical CLI behavior remains
available through `main.py`.

    python -m dft_ai_sim.cli experiments batch-plan --manifest configs/experiments/research/batch-plan.json
    python -m dft_ai_sim.cli config validate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli budget estimate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli experiments run --config configs/experiments/pilot/e6.json --model model_01 --execute --allow-live

Configure `configs/models.research.example.json` and set its key environment
variables. Replace the placeholder model IDs and endpoints before executing.
Use capability flags to omit unsupported request options. Request settings and
omissions appear in the audit. Temperature and artificial signal noise can
be adjusted independently. Research adapters are implemented and exercised
offline with mock clients. Real endpoint compatibility is pending.

Live `task_only` uses neutral state. `synthetic_closed_loop` sends the current
simulated state from data marked `data.synthetic`. `local_closed_loop` requires
`allow_local_state: true` and a literal loopback IP. The client disables
environment proxies and redirects for this mode. The local backend and its
logging must stay within the permitted data boundary. Subject identifiers
are omitted from the model prompt.

    python -m dft_ai_sim.cli signals plan --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli signals capture --config configs/experiments/pilot/e6.json --execute --allow-live
    python -m dft_ai_sim.cli signals export --output outputs/pilot/e6 --destination outputs/signal_banks/pilot-export.jsonl --condition strict_dual_path
    python -m dft_ai_sim.cli signals inspect --bank outputs/signal_banks/pilot-export.jsonl

Capture supports `constant_reference`, `fixed_temporal_sequence` and
`recorded_live_trace`. Predetermined sequences use fixed initial states or
neutral task-only prompts. Recorded traces identify their source condition,
decision round and extensions. Export saves the provider signal before
artificial noise, scaling and confidence overrides. Using a recorded trace
in another condition is a controlled-input comparison. Configure paths and
source/trace IDs per model in `configs/models.replay.example.json`. Optional
`expected_model_id` verifies model identity. Research Replay checks sampled
subjects and tasks through the full comparison horizon. For random samples,
capture the full eligible pool before running Replay.

    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6_replay.json --execute
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6.json --model model_01 --execute --allow-live
    python -m dft_ai_sim.cli experiments run --config configs/experiments/research/e6.json --model model_01 --execute --allow-live --resume
    python -m dft_ai_sim.cli analyze --output outputs/research/e6_protocol
    python -m dft_ai_sim.cli plot --output outputs/research/e6_protocol

Configure request and token limits before using Live. The default per-round
estimates are 800 input and 200 output for unified calls, and 2200 input and
300 output across three split calls. Adjust these assumptions using Pilot
measurements. Request budgets reserve each attempt before dispatch, with SDK
retries disabled. Strict mode requires an output cap and stops before further
dispatch when usage is unknown. Token reservations use conservative prompt
size assumptions. The estimated maximum can differ from provider usage.
Completed requests and their usage are cached for resume. Stop status and
counts appear in `checkpoint.json` and `budget_actual.json`.

`legacy_all_signals` requests every round. `required_signals_only` skips
requests when all AI mechanisms are off in eligible experiments and marks
reference metrics unavailable. `shared_reference` requires Replay.
`threshold_reached` records an event, `max_rounds_reached` is administrative
censoring and `budget_exhausted` and `provider_failure` are operational stops.

Frozen interaction uses its own evaluation control to account for natural
attention drift. Factorial effects use the eight factorial cells. Interpret
algebraic contributions within the specified condition and weights. Plot
exports include CSV, PNG, SVG and PDF. `plots/strata.csv` identifies partitions.
