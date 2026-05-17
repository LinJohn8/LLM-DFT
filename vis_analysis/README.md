# vis_analysis

Independent result analysis module for LLM-DFT experiment outputs.

## Scope

- Reads finished experiment output folders.
- Merges subject-level main metrics.
- Exports summary tables and paper-ready PNG figures.
- Enforces engineer-way analysis only:
  - `feedback_mode = engineering`
  - `uncertainty_mode = paper_aligned`

## Files

- `run_vis_analysis.py`: entry script.
- `analysis_loader.py`: run selection + file loading + merge.
- `analysis_plots.py`: all figure rendering with matplotlib.
- `analysis_utils.py`: constants, normalization, output dir, summary aggregation.

## Run

Interactive mode:

```powershell
.\.venv\Scripts\python vis_analysis\run_vis_analysis.py
```

JSON config mode:

```powershell
.\.venv\Scripts\python vis_analysis\run_vis_analysis.py --config vis_analysis\runs_config.json
```

## JSON config format

```json
[
  {
    "folder": "outputs/output1_llm",
    "scenario_group": "low_conflict",
    "experiment_mode": "human_only"
  },
  {
    "folder": "outputs/output2_llm",
    "scenario_group": "high_conflict",
    "experiment_mode": "full_ai"
  }
]
```

`scenario_group` and `experiment_mode` are optional if the script can infer them from files, but providing them is recommended.

## Required input files per run folder

- `final_results/final_results.csv`
- `analysis/mechanism_metrics.csv`
- `trajectory_logs/trajectory_logs.csv`
- `ai_logs/ai_logs.csv`
- `config_used.json`

Missing files do not crash the run; warnings are written to `warnings.txt`.

## Output

Each execution creates:

- `outputs/vis_analysis/analysis_run_001/`
- `outputs/vis_analysis/analysis_run_002/`
- ...

Main outputs in each run folder:

- `main_results_summary.csv`
- `main_results_subject_level.csv`
- `fig_mechanism_by_mode.png`
- `fig_scenario_comparison.png`
- `fig_decision_round.png`
- `fig_alignment_to_ai.png`
- `fig_prior_group_comparison.png`
- `fig_main_dashboard.png`
- `selected_runs_summary.csv`
- `warnings.txt`

