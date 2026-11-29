# Completed CIFAR-10 experiment index

Both runs below trained Plain-20, Plain-56, ResNet-20 and ResNet-56 to a fixed
budget of 64,000 SGD updates. Each history contains 164 epoch evaluations,
including the final partial epoch. Final metrics use the last checkpoint,
not the checkpoint with the lowest test error.

## Run provenance

| Record | RTX 5080 run | RTX 3060 run |
|---|---|---|
| Result directory | [seed1](seed1/RESULTS.md) | [zhou_seed1_20261115](zhou_seed1_20261115/) |
| Hardware recorded in configs | RTX 5080 Laptop GPU | RTX 3060 Laptop GPU |
| Training entry point | [train_comparison.py](../scripts/train_comparison.py) | [zhou_cifar10_experiment.py](../scripts/zhou_cifar10_experiment.py) |
| Example configuration | [ResNet-20 config](seed1/resnet20/config.json) | [ResNet-20 config](zhou_seed1_20261115/resnet20/config.json) |
| Example complete history | [ResNet-20 history](seed1/resnet20/history.json) | [ResNet-20 history](zhou_seed1_20261115/resnet20/history.json) |
| Random seed | 1 | 1 |
| Training batch size | 128 | 128 |
| Evaluation batch size | 256 for clean train / 128 for test (scripts) | 256 (config) |
| Augmentation implementation | torchvision transforms through data loaders | Batched tensors with a separate CPU generator |
| PyTorch / torchvision | 2.10.0+cu128 / 0.25.0+cu128 | 2.10.0+cu128 / 0.25.0+cu128 |
| NumPy | 2.4.6 | 2.2.6 |

Both use the official 50,000/10,000 train/test splits, training per-pixel RGB
mean subtraction, four-pixel padding, random crops and horizontal flips.
Both use SGD with momentum 0.9, weight decay 0.0001 and learning rate 0.1,
reduced at updates 32,000 and 48,000. Configurations record the same mean-array
SHA-256. Each model directory retains its own `config.json`, `history.json`
and `complete.json`; these are the authoritative run records.

The RTX 5080 records were imported unchanged from commit
`33b1d00d455021339ae3855ba2c960137a22a29e` on `feat/cifar10-comparison`.
They replace the first-epoch validation snapshot previously present in `seed1`
on main. Its recorded training-source commit remains in each config; the
import does not represent a new training run. The RTX 3060 records are retained
unchanged from main commit `c9bb21c2cf89ab606f487c17556f8be69c82cff4`.

## Final errors

All entries are percentages. Training errors are full, unaugmented training-set
evaluations in `eval()` mode, rather than online errors during augmentation.

| Model | RTX 5080 train | RTX 5080 test | RTX 3060 train | RTX 3060 test |
|---|---:|---:|---:|---:|
| Plain-20 | 0.474 | 9.38 | 0.488 | 9.26 |
| Plain-56 | 3.858 | 13.82 | 7.254 | 14.54 |
| ResNet-20 | 0.332 | 8.91 | 0.306 | 8.20 |
| ResNet-56 | 0.014 | 6.80 | 0.010 | 6.88 |

For the RTX 5080 run, see the [summary CSV](seed1/summary.csv),
[completion status](seed1/status.json), and [comparison curves](seed1/comparison.png).
For the RTX 3060 run, see the [training table](zhou_seed1_20261115/final_tables/train_error.md),
[test table](zhou_seed1_20261115/final_tables/test_error.md),
[Plain curves](zhou_seed1_20261115/train_val_pairs_complete/plain20_56_train_val.png)
and [ResNet curves](zhou_seed1_20261115/train_val_pairs_complete/resnet20_56_train_val.png).

Both runs show higher training and test error when Plain depth increases from
20 to 56, and lower errors when ResNet depth increases from 20 to 56. This
supports the degradation and residual-connection findings in these runs.
The implementations, random-number consumption and environments differ, so
the differences between columns cannot be attributed to GPU hardware alone.
Do not pool these seed-1 runs into a multi-seed mean or select the better value
for each model. The planned three-seed baseline remains outstanding.

Only configurations, metrics and figures are published here. Datasets and
checkpoints remain local. ResNet-34 A/B/C structural checks are separate from
these four-model training results.
