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

# Re-label prior groups by score threshold (optional)
.\.venv\Scripts\python vis_analysis\run_vis_analysis.py --config vis_analysis\runs_config.json --prior-threshold 0.25

# Force fixed prior labels from a reference CSV (optional)
.\.venv\Scripts\python vis_analysis\run_vis_analysis.py --config vis_analysis\runs_config.json --prior-label-csv data_source\Wellbeing_balanced_100_threshold_0p3095_prior_scores.csv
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
- `confidence_summary.csv`
- `confidence_subject_level.csv`
- `fig_mechanism_by_mode.png`
- `fig_scenario_comparison.png`
- `fig_decision_round.png`
- `fig_alignment_to_ai.png`
- `fig_prior_group_comparison.png`
- `fig_confidence_by_mode.png`
- `fig_main_dashboard.png`
- `selected_runs_summary.csv`
- `warnings.txt`

## Extended v3 Pipeline

For paper-oriented extended outputs (audit + tables + trajectories + diagnostics):

```powershell
.\.venv\Scripts\python vis_analysis\run_vis_analysis_extended.py `
  --input-root outputs\50-50-engineer-way `
  --output-dir outputs\50-50-engineer-way\vis_analysis_extended_v3 `
  --prior-label-csv data_source\Wellbeing_balanced_100_threshold_0p3095_prior_labels_seq_1_100.csv `
  --prior-group-col prior_group_fixed
```

Extended outputs include:

- `csv/main_results_subject_level_extended_v3.csv`
- `csv/main_results_summary_extended_v3.csv`
- `tables/table1_manipulation_check.csv` ... `table4_fixed_prior_group_composition.csv`
- `figures/main_text/`, `figures/appendix/`, `figures/trajectories/`, `figures/confidence/`, `figures/moderation/`, `figures/diagnostics/`, `figures/distributions/`, `figures/heatmaps/`, `figures/effect_sizes/`
- `report/code_logic_audit.md`
- `report/data_quality_check.md`
- `report/figure_plan.md`
- `report/figure_interpretations.md`
- `report/selected_trajectory_subjects.md`
- `report/run_summary.md`

v3 highlights:

- Global color mapping consistency across all figures (`MODE_COLORS`, `SCENARIO_COLORS`, `PRIOR_COLORS`, `OPTION_COLORS`, `ATTRIBUTE_COLORS`).
- Table 1 automatically reports `paired_t` vs `welch_independent_t` logic with matched-subject ratio.
- Figure 6A uses cell-wise representative selection with trajectory availability checks.
- Violin/distribution plots have zero-variance and sparse-group fallback (no crash).
- `final_alignment_to_ai` analyses exclude `human_only` by default.
- Scatter diagnostics generate both pooled and mechanism-valid subsets.
