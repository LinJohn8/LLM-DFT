# LLM_DFT: Human-AI Collaborative Decision Simulation

[Chinese README](readme-zh.md)

## New computer setup

Install Git and Python 3.11 through 3.13. On Linux, install the distribution's
Python venv package if Python cannot bootstrap pip. Setup uses the package
network or a local package cache to install the pinned dependencies.

    git clone https://github.com/LinJohn8/LLM-DFT.git
    cd LLM-DFT
    ./setup.bat
    ./configure_models.bat
    ./start_research.bat

On Linux or macOS, use sh setup.sh, sh start_research.sh setup configure-models,
and sh start_research.sh. Setup creates .venv and preserves existing model
configuration and credentials. Launchers also forward CLI arguments.

### Plan, run and resume

    ./start_research.bat config validate --config configs/experiments/pilot/e6.json
    ./start_research.bat budget estimate --config configs/experiments/pilot/e6.json --model model_01
    ./start_research.bat experiments run --config configs/experiments/examples/mock_capture.json --output outputs/mock-demo --execute --non-interactive
    ./start_research.bat experiments status --output outputs/mock-demo
    ./start_research.bat recovery plan --output outputs/mock-demo
    ./start_research.bat recovery resume --output outputs/mock-demo --execute
    ./start_research.bat usage summarize --output outputs/mock-demo

Pilot and formal Live execution also require --allow-live. The launcher previews
request counts, archive mode, checkpoint interval, storage and Token estimates.
Planning and validation run offline. Use a new output directory for a different
mathematical configuration or model. Resume with the same output directory and
an updated budget after a budget stop. Use analyze or plot with --output to
process actual results.

### Checkpoints and migration

Every archive mode persists active rounds under round_checkpoints/<job_id>/.
Full runs save completed round state and signals in trajectories/ and observable
provider replies under artifacts/llm_requests/. The run-level request_usage.jsonl
records accepted signals, request states and Token usage. Ctrl+C or a .stop_run
file in the run directory requests a stop. Remove the file before resuming.

Stop the source process and copy the entire run directory and any referenced
Signal Bank, data, normalization file and historical reference with identical
bytes. Set credentials on the destination and keep a single writable copy of
the run. Validate with recovery inspect --output RUN. Restore project-relative
paths with recovery resume --output RUN --old-root ORIGINAL_CHECKOUT --execute,
or use --config with a compatible configuration for paths outside the original
checkout. See [recovery and troubleshooting](docs/research_extensions.md#checkpoints-and-portability).

## Research workflow

The research CLI uses the original Decision Field Theory engine. Attention and
evaluation determine instantaneous valence, and feedback carries preference into
the next round. The original four modes remain available through the historical
entry points. See [the experiment protocol](docs/research_extensions.md#experiment-protocols)
for the pilot and research configurations, model settings, signal reuse and budget controls.

    python -m dft_ai_sim.cli experiments batch-plan --manifest configs/experiments/research/batch-plan.json --example-models
    python -m dft_ai_sim.cli budget estimate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli signals plan --config configs/experiments/examples/mock_capture.json
    python -m dft_ai_sim.cli signals capture --config configs/experiments/examples/mock_capture.json --execute
    python -m dft_ai_sim.cli signals validate --bank outputs/signal_banks/mock.jsonl --rounds 3

The historical entry points and four experiment modes remain available. The
following Python modules provide building blocks for future experiments:

- `dft_ai_sim.interventions` computes initial valence perturbations, bounded
  nonzero-target calibration, and the algebraic valence decomposition.
- `dft_ai_sim.mechanical_baseline` provides fixed-reference analytic and
  numerical evaluation updates and separate evaluation alignment metrics.
- `dft_ai_sim.research_providers` validates signals and supports exact-key
  replay, mock, rule-based and guarded existing live provider adapters.
- `dft_ai_sim.research_data` supplies an opt-in corrected preprocessing
  protocol and independently keyed random streams.
- `dft_ai_sim.research_statistics` supplies keyed paired comparisons,
  clustered bootstrap intervals, interaction and threshold summaries.
- `dft_ai_sim.research_plots` plots supplied data and exports the data used.

The research CLI validates JSON configurations, previews resource use, runs
explicitly authorized trajectories, resumes completed work, and analyzes
recorded results. E5 has separate configurations for parameter grids, conflict
tasks, repeated sampling and crossed effects. The existing entry points retain
their historical provider selection, fallback, preprocessing and random-number
behavior. The default maximum number of rounds in `SimulationConfig` is 25.

The registered packages are E0 historical reproduction, E1 intervention
calibration, E2 mechanism ablation and confidence control, E3 mechanical
alignment, E4 path interaction and coupling, E5 robustness, and E6 cross-model
replication. Each package uses the existing DFT simulation engine.

```bash
python -m dft_ai_sim.cli experiments list
python -m dft_ai_sim.cli config validate --config configs/experiments/e1.json
python -m dft_ai_sim.cli experiments plan --config configs/experiments/e1.json
python -m dft_ai_sim.cli experiments run --config configs/experiments/e1.json --execute
python -m dft_ai_sim.cli analyze --output outputs/research/e1
python -m dft_ai_sim.cli plot --output outputs/research/e1
```

Planning and configuration validation do not run simulations or send requests.
Execution requires `--execute`. Live providers additionally require
`--allow-live`. Resume the same configuration with `--resume`. The E1
example uses fixed mock signals. The E5 protocols are configured in
`e5a_parameter_grid.json`, `e5a_single_parameter.json`, `e5b_conflict_tasks.json`,
`e5c_repeated_sampling.json` and `e5d_crossed_effects.json`.

E6 development model slots are in `configs/experiments/e6_cross_llm.example.json`.
The pilot and research configurations read `configs/models.research.example.json`. Set the
selected slots to enabled and replace their model IDs and endpoints, then
select them with `--model`. Store credentials in the matching environment
variables listed in `.env.example`. The example endpoints are placeholders.
Live requests use neutral subject state by default. Real questionnaire-derived
state is rejected for external context. External subject-state context is only
available for datasets explicitly configured as synthetic.

Each trajectory is stored under `trajectories/` with its configuration hash,
input identities, condition, per-round DFT state, validated AI signals,
provider diagnostics and stop reason. The manifest records preprocessing
normalization statistics and sample overlap. Resume skips successful
trajectories and retries failed or cancelled work. Analysis writes subject
tables, paired comparisons, clustered bootstrap intervals, stop-time summaries,
interaction contrasts and available plot data. Plots are exported as PNG, PDF,
SVG and CSV from recorded results.

Run the offline synthetic regression tests from the project root:

```bash
python -m unittest discover -s tests -v
```

### Five-model runtime

The research template assigns model_01 through model_05 to Claude, GPT,
DeepSeek, Grok and Qwen. The wizard stores model IDs, endpoints, generation
settings and declared output capabilities in configs/models.local.json. It
stores credentials in .env. Research configurations referencing the example
template automatically use the local file. --models-file takes priority.
Choose the output mode supported by the selected model and verify it in a
separate Pilot. For local Qwen, start a compatible inference service on literal
loopback first. See configs/models.qwen-local.example.json.

    python -m dft_ai_sim.cli experiments batch-plan --manifest configs/experiments/stages/batch-plan.json
    python -m dft_ai_sim.cli experiments plan --config configs/experiments/pilot/e6.json --model model_01
    python -m dft_ai_sim.cli usage summarize --output outputs --model model_01
    python -m dft_ai_sim.cli archive inspect --output outputs/pilot/e6 --model model_01 --round 1

Full archiving is the default. Use --archive signals_only to retain numeric
signals and metadata, or --archive minimal for the budget journal and recovery
records. Minimal runs cannot export a complete Replay bank.

See [the model notes](docs/research_extensions.md) for formulas, structured
output configuration, Live authorization, archive paths and recovery.

E4 includes a fixed-reference diagnostic in addition to the existing
evaluation-only condition. The evaluation-only condition keeps human attention
at its baseline while AI evaluation changes each round.
The dynamic_attention_fixed_evaluation condition lets AI attention change each
round while the first AI evaluation matrix is held fixed. The original
per-round evaluation remains archived separately, so mechanically implied
movement toward one fixed reference can be compared with movement toward a
changing reference.

This project provides a complete runnable workflow for:
- Reading and preprocessing wellbeing CSV data
- Mapping records to five attributes: `health`, `social`, `achievement`, `emotion`, and `resource`
- Running DFT dynamics with an AI extension
- Recording full logs, including wide tables, long tables, and LLM audit logs
- Saving results, validating constraints, and viewing visualizations

---

## 1. Project Structure

```text
F:\AIWork\LLM_DFT
|- main.py                      # Runs simulations and produces results
|- vis_main.py                  # Opens the visualization viewer
|- README.md
|- readme-zh.md
|- requirements.txt
|- .env.sample
|- data_source/
|  `- Wellbeing_and_lifestyle_data_Kaggle_sorted.csv
|- dft_ai_sim/
|  |- __init__.py
|  |- config.py
|  |- data_processing.py
|  |- mapping.py
|  |- ai_module.py
|  |- dynamics.py
|  |- simulation.py
|  |- io_utils.py
|  |- visualization_viewer.py
|  `- prompts/
|     |- attribute_salience_prompt.md
|     |- option_scores_prompt.md
|     `- confidence_prompt.md
`- outputs/                     # Generated automatically
```

---

## 2. Output Directory Rules

When `main.py` runs:
- The output root directory is fixed as `outputs/`
- Each run automatically creates a new subdirectory: `outputN_model-label`
  - Examples: `output1_rule`, `output2_llm-deepseek`, `output3_llm-minimax_openai`

Key files in each `outputN` directory:

```text
outputN/
|- config_used.json
|- run_profile.txt
|- final_results/final_results.csv
|- trajectory_logs/trajectory_logs.csv
|- trajectory_logs/trajectory_logs_long.csv
|- ai_logs/ai_logs.csv
|- ai_logs/llm_audit_logs.csv
|- validation/step_validation.csv
|- validation/validation_summary.csv
|- analysis/ablation_summary.csv
`- visualization_data/*.csv
```

---

## 3. Environment Setup with uv

Python 3.10+ is recommended.

```bash
uv venv .venv
```

If uv has permission issues with its default cache directory on Windows:

```bash
$env:UV_CACHE_DIR="$PWD\.uv_cache"
```

Install dependencies:

```bash
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Notes:
- The folder picker uses `tkinter`, which is part of the Python standard library.
- Copy `.env.sample` to `.env` and fill in real API keys when needed.

---

## 4. How to Run

### 4.1 Quick Summary

- With no `.env` keys, the project can still run in the default `rule` mode.
- AI keys are required only when using `--ai-mode llm`.
- In `llm` mode, the key selection strategy is:
  - If `DEEPSEEK_API_KEY` exists, use DeepSeek, even if MiniMax is also configured.
  - If DeepSeek is missing and a MiniMax key exists, use MiniMax.
  - If neither exists, the terminal prompts that an AI key is required and stops the LLM run.

### 4.2 Simulation Entry Point: main.py

Rule mode, the default and no key required:

```bash
.\.venv\Scripts\python main.py
```

Explicit rule mode, no key required:

```bash
.\.venv\Scripts\python main.py --ai-mode rule
```

Mechanism decomposition experiments without changing the main DFT equation:

```bash
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode human_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode attention_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode evaluation_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

LLM mode, with provider selected automatically from `.env` keys:

```bash
.\.venv\Scripts\python main.py --ai-mode llm
```

LLM mode, requesting DeepSeek:

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider deepseek
```

Default DeepSeek configuration:
- `DEEPSEEK_MODEL=deepseek-v4-flash`
- `DEEPSEEK_THINKING_TYPE=disabled`, non-thinking mode

LLM mode, requesting MiniMax OpenAI-compatible mode:

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider minimax_openai
```

Notes:
- If `--llm-provider` conflicts with the key priority strategy, the code reselects the provider according to the key strategy and prints a terminal message.
- During execution, the terminal displays a progress bar with completed/total count, speed, and ETA.
- `llm` mode displays heartbeat status, including `running/queued/active_ids`, so you can see which samples are active even if some samples take a long time.
- In `llm` mode, each LLM call prints a status line below the progress bar, such as `success/retry_wait/failed/parse_error`, with a truncated response or error summary.
- Sample-level parallelism is controlled by `NUM_WORKERS`, defaulting to `2`. It can be changed in `.env` or temporarily overridden with `--num-workers`.
- The run supports graceful interruption and saving completed data with `Ctrl+C` or a stop file.

Common full-parameter example:

```bash
.\.venv\Scripts\python main.py \
  --env-file .env \
  --input-csv "F:\AIWork\LLM_DFT\data_source\Wellbeing_and_lifestyle_data_Kaggle_sorted.csv" \
  --max-subjects 200 \
  --num-workers 4 \
  --stop-file .stop_run \
  --max-rounds 25 \
  --decision-threshold 0.85 \
  --prompt-version v1
```

### 4.2.1 Stop Mid-Run and Save: Graceful Stop

Method A: `Ctrl + C`
- Press `Ctrl + C` in the main terminal. The program stops submitting new samples and saves intermediate results for completed samples.

Method B: Stop file, recommended
- Set the following in `.env`, enabled by default:

```text
STOP_SIGNAL_FILE=.stop_run
```

- During execution, open another terminal in the project directory and create the file:

```powershell
Set-Content -Path .stop_run -Value "stop"
```

- The main program detects the file, enters graceful stop, and saves partial results.
- Delete the stop file before the next run:

```powershell
Remove-Item -LiteralPath .stop_run
```

### 4.2.2 LLM Concurrency Waiting

When many sample threads are used, for example `NUM_WORKERS=8`, but the LLM provider allows lower concurrency, for example `5`, configure:

```text
LLM_MAX_CONCURRENCY=5
LLM_RATE_LIMIT_WAIT_SEC=8.0
```

Mechanism:
- LLM requests from the same provider share concurrency tokens and automatically wait in a queue when the limit is reached.
- Errors such as `429`, `rate limit`, `concurrency`, and `too many requests` trigger automatic waiting and retry.
- JSON parsing or format errors produce explicit errors for easier prompt/output debugging.

### 4.3 Visualization Entry Point: vis_main.py

Interactively select a run:

```bash
.\.venv\Scripts\python vis_main.py
```

Specify a run directly:

```bash
.\.venv\Scripts\python vis_main.py --run-folder output2_rule --subject-id 1
```

Viewer interactions:
- The viewer shows the total number of samples and current sample position, for example `Sample Index: 3 / 100`.
- Top mode buttons:
  - `Subject View`: core single-sample mechanism charts
    - Preference Trajectory, with threshold and decision round
    - Attention Shift, stacked area
    - AI Confidence Trace
    - Final Evaluation Heatmap
    - Narrative Decision Path
  - `Global View`: global distribution charts and comparison placeholder
    - Final Choice Distribution
    - Decision Round Distribution
    - Average Attention Shift
    - Rule vs LLM Comparison, shown automatically when paired experiments are detected
- Bottom buttons: `First / Prev / Next / Last / Random`
- Jump inputs:
  - `Sample #` + `Go#`: jump by sample index, `1..N`
  - `subject_id` + `GoID`: jump by subject ID
- Pressing Enter in an input box also triggers the jump.
- Keyboard shortcuts:
  - `Right / D / N`: next sample
  - `Left / A / P`: previous sample
  - `Home / End`: first/last sample
  - `S`: switch to `Subject View`
  - `G`: switch to `Global View`

### 4.3.1 Optional Local Web Front Console

All original command-line usage remains unchanged. For example, the following commands are still the default way to run simulations:

```bash
.\.venv\Scripts\python main.py --ai-mode rule
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider deepseek
.\.venv\Scripts\python vis_main.py
```

If you prefer a browser-based workflow, the project also provides a lightweight local web console under `front/`. It starts a local backend service and opens a browser page. From that page, you can still launch `main.py`, run the 8-condition batch, run extended visualization analysis, and browse generated images.

Recommended front-console launch methods:

```bash
.\start_front.bat
```

or:

```bash
.\.venv\Scripts\python main.py --front
```

or:

```bash
.\.venv\Scripts\python start_front.py
```

The browser opens automatically at:

```text
http://127.0.0.1:8765/
```

Useful variants:

```bash
.\.venv\Scripts\python main.py --front --front-port 8777
.\.venv\Scripts\python main.py --front --front-no-browser
```

The web console can:
- Run a single `main.py` simulation.
- Run the 8-condition low/high conflict x mechanism batch.
- Run `vis_analysis/run_vis_analysis_extended.py`.
- Preview generated PNG figures under `outputs/`.
- List PDF/CSV/JSON/MD/TXT outputs without expanding them on the page.
- Show task status and live command logs.

See `front/README.md` for EXE packaging notes and detailed usage.

### 4.4 Preparing .env, Only Needed for llm

Copy the template:

```bash
copy .env.sample .env
```

For `rule` mode only, `.env` is optional and keys are not required.

---

## 5. Division of Work Between LLM and DFT

The LLM only generates AI signals:
- Attribute salience
- Option score references
- A single AI confidence value `Q_t_ai`, meaning the simulated cautious auditor's trust in the current AI output

DFT updates the dynamic system:
- attention
- evaluation
- uncertainty
- feedback
- noise
- valence
- preference

In short:
- `LLM = AI signal generator`
- `DFT = decision dynamics system`

Core paper-aligned update equations:

- `P_{t+1} = S_t P_t + V_t`
- `V_t = C @ (M_t @ W_t) + epsilon_t`

Notes:
- The current implementation keeps only the single confidence variable `Q_t_ai`; `Cred_t_ai` and `Q_eff_t` are no longer used.
- The `resource` attribute is formed only from `SUFFICIENT_INCOME + AGE_RESOURCE`; `WORK_LIFE_BALANCE_SCORE` is retained as an external outcome variable and does not enter attribute mapping.

---

## 5.1 Where to Edit Prompts

To change how the AI evaluates, edit these three files:

```text
dft_ai_sim/prompts/attribute_salience_prompt.md
dft_ai_sim/prompts/option_scores_prompt.md
dft_ai_sim/prompts/confidence_prompt.md
```

Mapping:
- `attribute_salience_prompt.md`: generates `A_t_ai`, attribute salience
- `option_scores_prompt.md`: generates `M_t_ai`, option score reference
- `confidence_prompt.md`: generates `Q_t_ai`, single trustworthiness confidence score

Loading logic:
- `_load_prompt_template()` in `dft_ai_sim/ai_module.py` reads templates from `dft_ai_sim/prompts/`.
- In LLM mode, each round automatically fills these placeholders:
  - `{subject_profile}`
  - `{options_text}`
  - `{A_t_ai}`
  - `{M_t_ai}`

Notes:
- As long as `--ai-mode llm` is used, edited prompts take effect immediately without changing the core algorithm code.
- `--prompt-version vX` is only a log label for distinguishing experiment batches; it does not automatically switch to another prompt file.

Example after editing a prompt:

```bash
.\.venv\Scripts\python main.py --ai-mode llm --prompt-version v2
```

Recommendations:
- Keep the "JSON only" output constraint to avoid parsing failures.
- If option names are changed, for example away from `Option_A/B/C`, update `option_scores_prompt.md` to match the current scenario's naming style.

---

## 6. Recommended Workflow

1. Run rule mode first, which is the fastest way to start and requires no key:

```bash
.\.venv\Scripts\python main.py --ai-mode rule
```

2. Run LLM mode after preparing `.env` keys:

```bash
copy .env.sample .env
```

Fill in `.env`, then run:

```bash
.\.venv\Scripts\python main.py --ai-mode llm
```

3. Open visualization:

```bash
.\.venv\Scripts\python vis_main.py
```

4. View a specific run, for example `output2_rule`:

```bash
.\.venv\Scripts\python vis_main.py --run-folder output1_rule
```

5. Common failure message:

```text
AI mode is 'llm' but no AI key found...
```

This means `--ai-mode llm` was enabled, but no usable DeepSeek or MiniMax key was found in `.env`.

Useful option:

```bash
If a run fails because values become too large, limit the sample count and rounds:
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 100 --max-rounds 500
```

---

## 7. Sensitivity Analysis

This entry point runs one-parameter-at-a-time scans. It is not automatic parameter optimization.

Scanned parameters:
- `gamma_h`
- `lambda_h`
- `beta_0`
- `decision_threshold`

Run example:

```bash
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --max-subjects 20
```

With a mechanism mode:

```bash
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --experiment-mode full_ai --max-subjects 20
```

Outputs:
- `outputs/outputN_.../analysis/sensitivity/sensitivity_summary.csv`
- Sub-run results for each parameter value:
  - `outputs/outputN_.../analysis/sensitivity/runs/<parameter>_<value>/`

---

## 8. License and Usage Permission

This repository is part of an academic thesis/research project. It is not released as an open-source project.

Unless the author provides written permission, all rights are reserved. You may view, run, and inspect the project for thesis evaluation, peer review, or non-commercial academic reproducibility, but you may not redistribute, sublicense, republish, commercially use, or publish derivative works based on this project.

See [LICENSE](LICENSE) for the full usage notice.
