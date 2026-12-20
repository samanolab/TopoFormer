# Table-to-command index

Use the [project installation and local configuration](../README.md#environment-and-installation) for the full model and the [PH-only environment](README.md#ph-extraction-environment) for a single-tile check. The [supplementary tables](../docs/experiments/README.md) contain aggregate results. For the full TopoFormer results in Tables I and IV, the [public CSV verification example](benchmarks/#recompute-table-i) uses the released test predictions. The same directory provides checkpoint checksums and fitted fusion parameters. The [external records](external/) provide these files for the three-class TopoFormer in Table III. Commands marked **archive** use that server's private working directory and scripts. A record listed as **summary** allows inspection only.

## Public commands

Run from the repository root. This example uses DeepHisto at its selected threshold. For CRC set `ds=crc`, `t=180` and `seeds=(12 42 666)`. Set the cache paths in `config.local.json` for the selected dataset and threshold. Keep each training run in a separate directory.

```bash
ds=briancancer
t=200
seeds=(42 123 666)
python prepare_ph.py "$ds" "$t" --config config.local.json
for seed in "${seeds[@]}"; do
    run="runs/$ds/$t/$seed"
    CUDA_VISIBLE_DEVICES=0 python run_topoformer.py train "$ds" "$t" "$seed" "$run"
    CUDA_VISIBLE_DEVICES=0 python run_topoformer.py export "$ds" "$t" "$seed" "$run" --split train val test
    python report.py "$ds" "$t" "$seed" "$run" --split val test
done
files=()
for seed in "${seeds[@]}"; do files+=("runs/$ds/$t/$seed/scores/test/predictions.npz"); done
python -m reproducibility.summarize "${files[@]}"
```

For threshold selection (S3), run the validation analysis at 160, 180 and 200 with separate caches and output directories. Export `--split train val`, run `report.py` with `--split val` and aggregate `scores/val/predictions.npz`. Choose the highest mean validation balanced accuracy before test inference. The summary command checks IDs, labels and class order across the three files and reports the arithmetic mean and sample SD in percent. It expects the NPZ schema written by `report.py`.

Run `python -m reproducibility.overlap` for the internal DeepHisto split audit. The TCGA-UT manifest provides the case and slide counts in S1.

```bash
python - <<'PY'
import csv
from collections import Counter
with open("assets/TCGA_UT_786_sample_manifest.csv", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))
slides = {r["WSI_ID"] for r in rows}
print(len(rows), len(slides), len({"-".join(s.split("-")[:3]) for s in slides}))
print(Counter(r["MappedLabel5to3"] for r in rows))
PY
```

## Study archive

From the private archive root, run the following with the study scoring environment. Use a disposable copy for these commands to preserve the sealed original. The top-level index supersedes the older lists inside the snapshots. For the last row, set `ARCHIVE` to the absolute path of the archive and `OUT` to an empty output directory.

```bash
sha256sum --quiet -c SHA256SUMS
python study/score_archive.py study '**/*.npz' > outputs/individual.csv
python analysis/aggregate.py
export PY="$(command -v python)"
bash analysis/bootstrap.sh
```

| Result | Command or record | Scope |
| --- | --- | --- |
| I, Virchow2, PHG-Net and DINOv3 | **Archive** `python analysis/aggregate.py` | Summarize three runs per model and dataset. Use the two-epoch PHG-Net runs. Keep DINOv3 benchmark and external results separate. |
| I, other comparators | **Summary** `python -m json.tool records/benchmark/final_mean_std.json` | Historical baseline results. |
| II, stain shift and patch shuffle | **Archive** `python analysis/aggregate.py` | Group by dataset, method and perturbation. TopoFormer uses per-image probabilities. For the dual-removal control, the archived CRC summaries can be regrouped directly. DeepHisto requires the corresponding training-run exports. |
| III, full TopoFormer | **Public** [Recompute Table III](external/#recompute-table-iii) | Use all 786 patches per condition and seed. Calculate means and sample SDs over three runs. |
| III baselines and S15, external evaluation | **Archive** `python analysis/aggregate.py` and the paired analysis below | Keep original and Reinhard-normalized images separate. Table III averages patch-level measures over runs. For [S15](../docs/experiments/05-external.md), group by the S1 site codes and average within-case accuracies across cases. Class recall is patch-level. |
| IV, component removals and frozen-CLS control | **Archive** `python analysis/aggregate.py` | Score each removal separately. The frozen-CLS plus GV control uses training-set bootstraps. |
| IV, matched GV comparison and S17 | **Archive** `python matched/paired.py` in a working copy | Pair the same checkpoint with and without GV, using matched labels and input order. The script writes `matched/summary.json`. |
| IV, other component controls | **Summary** `python -m json.tool records/controls/table_rows.json` | Use only the DINOv3 + TopoCTI and DINOv3 + DNFD + TopoCTI rows. Additional branch controls require their original run exports. |
| S2 and S4 | **Summary** [profiling and runtime](../docs/experiments/06-resources.md) | A40, 224 × 224, model-only latency at batch 1, throughput at batch 8. Cached and online end-to-end timings are separate measurements. |
| S3 | **Archive** `python analysis/aggregate.py` and public validation commands above | Three validation runs per threshold. |
| S5 and S7 | **Archive** `bash analysis/bootstrap.sh` | 2,000 within-run patch draws and 10,000 paired draws against Virchow2, respectively. S5 averages the lower and upper bootstrap limits across runs separately. S7 uses Holm correction. Output names use the current supplement numbering. |
| S6 | **Archive** `python analysis/classwise.py` | DeepHisto test confusion matrices and class-wise recall and F1 across three seeds. |
| S8 | **Summary** `python -m json.tool records/sensitivity/summary.json` | Background replacement, blur and shuffling with visual features held fixed. |
| S9 | **Archive** `python analysis/aggregate.py` | Use the no-decoupling, no-adversarial and no-DNFD DeepHisto test outputs. |
| S10 and S13 | **Summary** `python -m json.tool records/controls/table_rows.json` | Decoder A/B and single-level rows. Use the Table I full model for the multiscale reference. |
| S11 and S12 | **Summary** `python -m json.tool records/controls/s2_42.json` and `python -m json.tool records/controls/stain_probe_crc.json` | Repeat for seeds 123 and 666 for S11 and for `briancancer` for S12. |
| S14 | **Summary** `python -m json.tool records/controls/results.json` | Frozen representations, class separation and embedding fidelity. |
| Figure 3, S16 and paired Table III differences | **Archive** `python "$ARCHIVE/analysis/review_stats.py" "$OUT"` | Run from the original study root with an existing empty output directory. Requires the original attribution records and the two models' external predictions. |

For the paired external comparisons, resample cases within institution and diagnosis 10,000 times, retaining all patches and runs for a sampled case in both arms. Compute differences before rounding. Original and normalized results are reported together in [S17](../docs/experiments/01-fusion.md).
