# 學習率（LR）更新

`experiments.py` 可自訂線性衰減與暖身＋餘弦衰減的峰值學習率，以及餘弦排程的暖身比例。

| 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `--learning-rate` | `1e-5` | 兩種排程共用的峰值學習率。 |
| `--lr-schedule` | `linear` | 選擇 `linear` 或 `cosine`。 |
| `--warmup-ratio` | CPT：`0.03`（3%）；IFT：`0.10`（10%） | 暖身步數占預計總優化器更新步數的比例，僅適用於 `cosine`。 |

- **線性衰減（`linear`）**：由指定學習率線性降至零，不使用暖身。
- **餘弦衰減（`cosine`）**：先線性暖身至峰值，再以餘弦曲線降至零；設定 `--warmup-ratio 0` 可停用暖身。

範例：CPT 使用峰值學習率 `2e-5`，並設定 5% 暖身：

```bash
python -u experiments.py --train-mode cpt --train starcoder-python \
    --lr-schedule cosine --learning-rate 2e-5 --warmup-ratio 0.05
```

省略 `--warmup-ratio` 時，CPT 使用 3%、IFT 使用 10%。`--warmup-steps` 僅控制 smoke 測速前的暖身步數，與學習率暖身無關。使用 `--resume` 會恢復原訓練的學習率設定。
