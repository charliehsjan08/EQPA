# 20261205_eqpa_result：EQPA 結果打包（2026-12-05）

這個資料夾裡的檔案全部是從 `final project` 其他資料夾**複製**過來的，原檔沒有移動或刪除。
資料夾的分組照期末報告 `qisfp_report.tex` 的圖號排。用語和報告一致：**EQPA** 指 v2（有 MLP sharing），v1 會明確寫出來。mirror pair 指結構上的配對，mirror tie 指 logit gap 小、會造成 loss floor 的 pair。

## 先看這兩個

- `result.md`：完整數據總整理，章節順序 = 報告順序，圖片連結指向本資料夾的 `figures\`。原檔是 `notes\writeup\result.md`，連結指向 `figures\`。
- `data\eqpa_results_summary.json`：所有 CSV 合成一個 JSON，key 是 `<組別>/<csv 檔名>`。

## 圖 ↔ 報告

| 資料夾（`figures\`、`data\csv\`、`plot_scripts\` 同名） | 報告 | 內容 |
| --- | --- | --- |
| `fig01_circuits` | Fig. 1 | QPA / EQPA circuit |
| `fig02_ppl_vs_params` | Fig. 2、Table III–IV | PPL vs 參數數，EQPA s = 0.5 |
| `fig03_sharing_sweep` | Fig. 3、Table V | sharing ratio s sweep |
| `fig04_rank_sweep` | Fig. 4 | LoRA rank sweep（s = 0.75） |
| `fig05_depth_sweep` | Fig. 5、Table VI | circuit depth L sweep；`v2-L_report_*` 是報告用的版本（只放完整跑完的 run），`v2-L_fig2_*` 另外含被截斷的 run |
| `fig06_bp_variance` | Fig. 6、Table VII | gradient variance（barren plateau），含 `bp_slopes.txt` |
| `fig07_v1_eqpa` | Fig. 7、Table VIII | EQPA v1：GPT-2、Gemma-2-2B、gemma-2b |
| `fig08_mirror_tie` | Fig. 8、Table IX | `eqpa_tie_story` 是報告用的圖；另外兩張是舊的說明圖 |
| `figS1_lr_schedule` | Appendix B（補充，報告沒放圖） | warm-up + cosine 對 linear |

## data\

- `csv\<組別>\`：每張圖背後的 CSV，從 `results\` 複製。
- `runs_json\<實驗>.json`：每個實驗一個檔，格式是 `{"runs": {run 名稱: {summary, epoch_metrics, run_config}}}`，內容原封不動取自各 run 資料夾。共 15 個實驗、264 個 run：
  - `v1_gpt2`、`v1_gemma-2b`、`v1_gemma-2-2b`（最後這個是從 tgz 解出來的，含 eqpa0 = \|0⟩ⁿ 版本）
  - `v2_s0.5_<model>`
  - `sharing_sweep_<model>`、`rank_sweep_<model>`
  - `L_sweep_<model>`：被截斷的 run 只有 epoch_metrics，沒有 summary
  - `lr_cos3_<model>`、`lr_cos10_<model>`
- `tables_from_writeup.json`：只存在於 result.md 或報告裡的表，原始 log 在 Nano4 上。包括 loss floor、mirror pair 計數、gemma-2b 對照 run、LR 診斷、ρ、mapper init、論文重現。
- `eqpa_results_summary.json`：見上。

## plot_scripts\

這裡是畫圖 script 的**副本**。它們用相對路徑讀 `results\` 和各實驗的 `outputs\`，所以要重畫時請到原位置執行，原位置寫在下表。

| 組別 | 原位置（`experiment\` 底下） |
| --- | --- |
| fig01 | `plot_scripts\draw_ansatz_circuits.py` |
| fig02 | `plot_scripts\make_fig2.py`（`--out figures\fig2_main --csv-out results\fig2_main`）、`eqpa_fig2\v2_sharing\<model>\tools\plot_fig2_v2.py` |
| fig03 | `eqpa_test\sharing_sweep\tools\plot_sharing_sweep.py` |
| fig04 | `eqpa_test\rank_sweep\tools\plot_rank_sweep.py` |
| fig05 | `eqpa_test\L_sweep\tools\plot_L_sweep_report.py`（報告版）、`plot_L_sweep.py`（含截斷） |
| fig06 | `bp_variance\plot_bp.py` |
| fig07 | `plot_scripts\make_fig2.py`、`eqpa_fig2\v1\gpt2\tools\plot_fig2_left.py`、`eqpa_fig2\v1\gemma-2-2b\tools\plot_fig2_gemma.py` |
| fig08 | `mirror_tie_check\fig2_gemma_check\tools\plot_tie_story.py`（另有 `plot_tie_explained.py`、`plot_tie_map.py`） |
| figS1 | `eqpa_test\lr_warmup+cosine\<model>\tools\plot_fig2_cosine.py`、`plot_scripts\make_lr_compare.py` |

## code\

程式碼的副本。不含 `data\`、`results\`、`outputs\`、`logs\`、`.venv\`、`*.tgz`、`torchquantum-0.1.7.tar.gz` 和 `_unused*`。要在 Nano4 上重跑，請用原本 `experiment\` 底下的 package，因為 setup.sh 需要 torchquantum 的 tar.gz。

| 資料夾 | 內容 |
| --- | --- |
| `QPA_authors_original\` | 作者原始碼（`CYLphysics/QPA` @ f98604f），不要改 |
| `eqpa_fig2_v1\{gpt2, gemma, gemma-2-2b}\` | EQPA v1。`qpa_src\eqpa_lora.py` 是 \|+⟩ⁿ 版本，`eqpa_zero_lora.py` 是 \|0⟩ⁿ 版本，`qpa_lora.py` 是 QPA |
| `eqpa_fig2_v2_sharing\{gpt2, gemma-2-2b}\` | EQPA（MLP sharing），`qpa_src\eqpa_v2_lora.py` |
| `eqpa_test\{sharing_sweep, rank_sweep, L_sweep, lr_warmup+cosine, s_probe}\` | sweep 用的 package。`s_probe` 已準備好，還沒跑 |
| `mirror_tie_check\` | `fig2_gemma_check\`：gemma-2b 對照、`logit_gap.py`、`tie_analysis.py`。`mirror_test\`：`mirror_energy.py`（ρ）、`mapper_init.py` |
| `bp_variance\` | `bp_variance.py`（numpy statevector + adjoint gradient）、`job_bp.sbatch` |

各 package 的核心檔是一致的：同一種檔案在不同 package 裡 md5 相同。`eqpa_v2_lora.py` 在 v2_sharing 和 sharing / rank / L sweep 都是同一份，只有 `s_probe` 版本多了 probe。
