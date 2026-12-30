# FEAT_SemiDense_MatchFormer

**PAI-SG Phase 11 `MatchFormer` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| MatchFormer | `representation.local_feature_matching` | supervised (synthetic homographies) | from_scratch, S budget | pass | 0.995 | 5 / 5 |

## Method

Self and cross attention interleaved inside the encoder. Reference: assuming no motion; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wang et al., MatchFormer: Interleaving attention in transformers for feature matching, ACCV 2022

## Results

Data: KITTI Object images (grey, 128x416, frames 0-2999, every 5th frame is test) and random homographies of them with exact ground truth; 300 test pairs.

Value: share of all co-visible 8x8 cells matched within 3 px.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `fm_matchformer` | 0.995 | 0.044 | 0.244 | 1.676 -> 0.531 | pass |
| 778 | `fm_matchformer_s778` | 0.995 | 0.044 | 0.244 | 1.699 -> 0.529 | pass |
| 779 | `fm_matchformer_s779` | 0.995 | 0.044 | 0.244 | 1.660 -> 0.526 | pass |
| 780 | `fm_matchformer_s780` | 0.995 | 0.044 | 0.244 | 1.688 -> 0.533 | pass |
| 781 | `fm_matchformer_s781` | 0.995 | 0.044 | 0.244 | 1.677 -> 0.531 | pass |

All 5 finished seeds: mean 0.995, range 0.995 - 0.995 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 913457 |
| bs | 8 |
| simple_reference | 0.0438 |
| train_min | 7.9 |
| peak_vram_gb | 1.68 |

</details>

Planar synthetic motion only: this says nothing about real viewpoint change, day/night or indoor benchmarks.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `fm_matchformer_model.pth` (3.7 MB), SHA-256 `add788cc19ef2b7f0f40ff0947139d22a84b039630447bfbbdefc7c8df8a9aed`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_match.py --model matchformer --name fm_matchformer
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
