# 20261205_eqpa_result: packaged EQPA results (2026-12-05)

Every file in this folder is a **copy** of a file elsewhere in the project; the originals were not moved or deleted.
The groups follow the figure numbers of the final report. Terminology matches the report: **EQPA** means v2 (with MLP sharing), and v1 is always named explicitly. A mirror pair is a structural pairing; a mirror tie is a pair with a small logit gap that causes a loss floor.

## Start with these two

- `result.md`: the complete summary of all numbers, in the same section order as the report, with image links pointing to this folder's `figures\`.
- `data\eqpa_results_summary.json`: all CSVs merged into one JSON, keyed by `<group>/<csv file name>`.

## Figures ↔ report

| Folder (same names under `figures\`, `data\csv\`, `plot_scripts\`) | Report | Contents |
| --- | --- | --- |
| `fig01_circuits` | Fig. 1 | QPA / EQPA circuits |
| `fig02_ppl_vs_params` | Fig. 2, Tables III–IV | PPL vs number of parameters, EQPA s = 0.5 |
| `fig03_sharing_sweep` | Fig. 3, Table V | sharing ratio s sweep |
| `fig04_rank_sweep` | Fig. 4 | LoRA rank sweep (s = 0.75) |
| `fig05_depth_sweep` | Fig. 5, Table VI | circuit depth L sweep; `v2-L_report_*` is the version used in the report (completed runs only), `v2-L_fig2_*` also includes truncated runs |
| `fig06_bp_variance` | Fig. 6, Table VII | gradient variance (barren plateau), including `bp_slopes.txt` |
| `fig07_v1_eqpa` | Fig. 7, Table VIII | EQPA v1: GPT-2, Gemma-2-2B, gemma-2b |
| `fig08_mirror_tie` | Fig. 8, Table IX | `eqpa_tie_story` is the figure used in the report; the other two are older explanatory figures |
| `figS1_lr_schedule` | Appendix B (supplementary, no figure in the report) | warm-up + cosine vs linear |

## data\

- `csv\<group>\`: the CSV behind each figure, copied from `results\`.
- `runs_json\<experiment>.json`: one file per experiment, in the format `{"runs": {run name: {summary, epoch_metrics, run_config}}}`, taken unchanged from each run folder. 15 experiments, 264 runs in total:
  - `v1_gpt2`, `v1_gemma-2b`, `v1_gemma-2-2b` (the last one was extracted from a tgz and includes eqpa0 = the \|0⟩ⁿ version)
  - `v2_s0.5_<model>`
  - `sharing_sweep_<model>`, `rank_sweep_<model>`
  - `L_sweep_<model>`: truncated runs have only epoch_metrics, no summary
  - `lr_cos3_<model>`, `lr_cos10_<model>`
- `tables_from_writeup.json`: tables that exist only in result.md or the report, whose raw logs are on Nano4. These include the loss floor, mirror pair counts, the gemma-2b control runs, LR diagnostics, ρ, mapper init, and the paper reproduction.
- `eqpa_results_summary.json`: see above.

## plot_scripts\

These are **copies** of the plotting scripts. They read `results\` and each experiment's `outputs\` through relative paths, so to redraw a figure, run the script from its original location, listed below.

| Group | Original location (under `experiment\`) |
| --- | --- |
| fig01 | `plot_scripts\draw_ansatz_circuits.py` |
| fig02 | `plot_scripts\make_fig2.py` (`--out figures\fig2_main --csv-out results\fig2_main`), `eqpa_fig2\v2_sharing\<model>\tools\plot_fig2_v2.py` |
| fig03 | `eqpa_test\sharing_sweep\tools\plot_sharing_sweep.py` |
| fig04 | `eqpa_test\rank_sweep\tools\plot_rank_sweep.py` |
| fig05 | `eqpa_test\L_sweep\tools\plot_L_sweep_report.py` (report version), `plot_L_sweep.py` (with truncated runs) |
| fig06 | `bp_variance\plot_bp.py` |
| fig07 | `plot_scripts\make_fig2.py`, `eqpa_fig2\v1\gpt2\tools\plot_fig2_left.py`, `eqpa_fig2\v1\gemma-2-2b\tools\plot_fig2_gemma.py` |
| fig08 | `mirror_tie_check\fig2_gemma_check\tools\plot_tie_story.py` (also `plot_tie_explained.py`, `plot_tie_map.py`) |
| figS1 | `eqpa_test\lr_warmup+cosine\<model>\tools\plot_fig2_cosine.py`, `plot_scripts\make_lr_compare.py` |

## code\

Copies of the code, without `data\`, `results\`, `outputs\`, `logs\`, `.venv\`, `*.tgz`, `torchquantum-0.1.7.tar.gz` and `_unused*`. To re-run on Nano4, use the original packages under `experiment\`, because setup.sh needs the torchquantum tar.gz.

| Folder | Contents |
| --- | --- |
| `QPA_authors_original\` | The authors' original code (`CYLphysics/QPA` @ f98604f), do not modify |
| `eqpa_fig2_v1\{gpt2, gemma, gemma-2-2b}\` | EQPA v1. `qpa_src\eqpa_lora.py` is the \|+⟩ⁿ version, `eqpa_zero_lora.py` the \|0⟩ⁿ version, `qpa_lora.py` is QPA |
| `eqpa_fig2_v2_sharing\{gpt2, gemma-2-2b}\` | EQPA (MLP sharing), `qpa_src\eqpa_v2_lora.py` |
| `eqpa_test\{sharing_sweep, rank_sweep, L_sweep, lr_warmup+cosine, s_probe}\` | Packages for the sweeps. `s_probe` is prepared but has not been run |
| `mirror_tie_check\` | `fig2_gemma_check\`: gemma-2b control, `logit_gap.py`, `tie_analysis.py`. `mirror_test\`: `mirror_energy.py` (ρ), `mapper_init.py` |
| `bp_variance\` | `bp_variance.py` (numpy statevector + adjoint gradient), `job_bp.sbatch` |

The core files are consistent across packages: the same file has the same md5 in every package. `eqpa_v2_lora.py` is the same file in v2_sharing and in the sharing / rank / L sweeps; only the `s_probe` version adds the probe.
