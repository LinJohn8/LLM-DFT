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

The generic live adapter and exact endpoint/provider combinations have only
been exercised with a mock client. They require offline provider-specific
integration testing before paid or production use. Historical provider
selection through `main.py` retains its original fallback behavior.
