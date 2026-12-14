# CIFAR-10 depth and residual connection comparison

This experiment uses the four unchanged model factories from main commit
`db3310f`: Plain-20, Plain-56, ResNet-20 and ResNet-56. Equal-depth pairs
have identical initial state dictionaries with seed 1. Data order and random
augmentation are seeded separately and reset for each model. The original single-seed comparison has been extended to three seeds on the RTX 5080. The RTX 3060 seed 1 runs remain separate. For new experiments, follow the [current commands](../README.md#reproduce-the-main-experiment). The historical settings and checks below describe the original seed 1 implementation.

## Fixed protocol

- Official CIFAR-10 50,000 training images and 10,000 test images.
- Existing repository preprocessing: subtract the training per-pixel RGB mean
  in original 0–255 units, zero-pad 4 pixels, random horizontal flip and 32×32
  crop. Evaluation uses the original image with mean subtraction only.
- Batch size 128, SGD momentum 0.9, weight decay 0.0001, no dropout.
- Exactly 64,000 updates. Learning rate 0.1 for updates 1–32,000, 0.01 for
  32,001–48,000, and 0.001 for 48,001–64,000. Keep the smaller last batch.
- FP32, no AMP or TF32; deterministic PyTorch algorithms. All four models
  use identical settings. Reproducibility is limited to the recorded environment.
- Save the latest checkpoint at each epoch boundary. An interrupted epoch is
  replayed from the previous checkpoint, including optimizer and RNG states.
- Evaluate every epoch on the full unaugmented training and test splits in
  `eval()` mode. Also retain online training loss/error measured with augmentation
  and batch statistics; these are a different metric from clean training error.
- Compare the final fixed-budget checkpoints. Test errors do not control
  hyperparameters, stopping, seeds, or checkpoint selection.

The source is [He et al., section 4.2, Figures 1 and 6, Table 6](https://arxiv.org/pdf/1512.03385).
The paper's schedule was selected on a 45k/5k training/validation split and
used two GPUs. This replication applies that published schedule directly to
the official 50k training set on one GPU, with local PyTorch BN and evaluation
semantics. It does not claim bitwise reproduction of the original Caffe run.
Table 6 reports ResNet-20 test error 8.75% and ResNet-56 6.97%; those are
reference values, never substitutes for local measurements.

## Measurement records

The 5080 seed 1 run used training revision ba7b039 and was archived in 33b1d00. The new runs retained that base checkout plus the [recorded paired trainer](https://github.com/NUEX863/resnet-cifar10-replication/tree/a03ca957b415dd98c24fcb85fcdbf9343d5d0b2e/scripts). The trainer checksum in each configuration identifies those bytes, including original line endings. The paired scripts at the branch tip use repository-relative data and new output locations. The original configuration paths are metadata from the measurement machines.

The seed 2 and 3 scripts reproduce the shuffled sample order and four augmentation random streams for each respective seed. Paired checkpoints contain distinct network, optimizer and loader states. The paced wrapper adds idle time between batches. The reported seeds used the original paired script until ResNet-20 epoch 67, then resumed under the wrapper. Timing includes those pauses. The first seven serial Plain-20 epochs for seed 2 were validation only.

The original test loader reproduced all 12 error counts. The audit files contain checkpoint hashes, joint test counts and per-class errors. We exclude model weights and datasets from version control.

## Interpretation

The primary degradation signal is **higher training error for Plain-56 than
Plain-20**, accompanied by the test comparison. A test-only deterioration is
insufficient to identify optimization degradation. Lower ResNet-56 training
and test errors than ResNet-20 support the residual connection hypothesis in
this run. Report all four measured outcomes even if these inequalities fail.
A single seed supplies an example, not a statistical demonstration. Additional
seeds must be predeclared and all results retained.

## Local verification, 15 November 2026

All four unchanged model definitions passed a GPU forward/backward check;
equal-depth initial state dictionaries matched exactly for seed 1. Parameter
counts are 269,722 at depth 20 and 853,018 at depth 56. A synthetic-input
timing check measured approximately 0.018–0.020 seconds per update at depth
20 and 0.052–0.054 at depth 56. These timings exclude data loading and full
evaluation and are not classification results.

The existing environment has PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128,
NumPy 2.4.6 and Pillow 13.0.0; matplotlib 3.10.8 was added for plotting.
NumPy and Pillow therefore differ from `requirements.txt`; exact actual
versions are recorded in every run configuration.
