# Wide Residual Networks: CIFAR-10 extension

## Scope and responsibility

The implementation provides WRN-16-2, WRN-16-4, WRN-16-6 and WRN-16-8.
The completed extension comprises **k=2, k=4 and k=6**, each with 64,000 updates.
The default queue remains 2, then 4; additional widths require an explicit argument.
Formal training is started by the user. Small synthetic checks are separate from
full CIFAR-10 experiments.

周子旺（2260031698） implemented the WRN pipeline, ran all RTX 3060 experiments and analyzed the results.
李霄汉（2260031896） checked the implementation, configurations and error counts.

## Reference version

The architecture and initialization follow the supplied 12-page BMVC 2016 paper.
The user selected the existing ResNet input preprocessing and optimization recipe:
64,000 updates with ordinary momentum SGD, rather than the original WRN training schedule.
The original 5.37% (WRN-16-4) and 4.81% (WRN-16-8) are background references
under a different preprocessing and optimization recipe, not same-recipe reproduction targets.

The original repository is https://github.com/szagoruyko/wide-residual-networks,
pinned at `ae6d0d0561484172790c7a63c8ce6ade5a5a2914`. Selected original files and
their license are preserved, unmodified, in `references/wrn_original/`.
`manifest.json` records their exact URLs and SHA-256 hashes. The manifest also records the URLs and hashes of reference files consulted during
preparation. Only the relevant upstream model, initialization and license files
are included in this release. The snapshot is a reference, not an executable
dependency of the training pipeline.

## Architecture and initialization

All variants use a fixed 3x3, 16-channel stem and three stages of two B(3,3)
blocks. Stage widths are 16k, 32k and 64k; spatial sizes are 32, 16 and 8.
The first convolution in stages 2 and 3 uses stride 2.

Each block uses BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> addition.
An unchanged-width shortcut carries the raw block input. A changed-width
shortcut is a bias-free Conv1x1 applied to the first BN/ReLU output, sharing
the preactivation with the main branch. It has no additional BN. There is no
post-addition ReLU in the block. The network ends in BN -> ReLU -> AvgPool8 -> FC10.
No dropout modules are present. All convolutions are bias-free.

For these k>1 models, there are 1 stem + 12 main-branch + 3 projection
convolutions. The WRN name uses depth=6N+4, N=2. This differs from the depth
count used for the existing CIFAR-10 ResNet-20/56 models.

| Model | Channels | Trainable parameters |
|---|---|---:|
| WRN-16-2 | 32 / 64 / 128 | 691,674 |
| WRN-16-4 | 64 / 128 / 256 | 2,748,890 |
| WRN-16-6 | 96 / 192 / 384 | 6,172,122 |
| WRN-16-8 | 128 / 256 / 512 | 10,961,370 |

Initialization follows the original Torch model rather than later unrelated
PyTorch defaults: Conv weights use normal He fan-in initialization; BN gamma
is uniform [0,1], beta is zero, epsilon is 1e-5 and momentum is 0.1. FC weights
are uniform [-1/sqrt(fan_in), +1/sqrt(fan_in)] and FC bias is zero.
These are initialization rules, not downloaded pretrained weights. Different
framework random generators do not produce identical initial tensors.

## Preprocessing

Use the same input processing as the existing CIFAR-10 ResNet-20/56 runs:
raw RGB values in 0..255, minus the training pixel mean saved in
`data/cifar10_train_mean.npy` (32x32x3 float32). The mean is calculated from
all 50,000 unaugmented training images in float64, then cast to float32.
Both training and test images subtract this same mean; test images never
contribute to its calculation. No division by 255 or channel standardization
is applied. Existing raw CIFAR-10 files are used directly.

Online training augmentation is zero padding by four pixels, horizontal flip
with probability 0.5, then random 32x32 crop. Test evaluation only subtracts
the mean. The transformation is checked against the actual baseline's
batched augmentation with identical inputs and random states.

No GCN, ZCA, reflection padding or whitened dataset cache is used.
`python -m scripts.prepare_wrn_data` verifies the 50,000/10,000 split and
checks the mean against the raw training images. It creates the mean only
if absent. Training repeats the verification and records file hashes.
The manifest links to historical preprocessing references; those files are not
part of this release or the runtime input processing. Do not resume an earlier GCN/ZCA checkpoint with this recipe.

## Training and reporting

The configuration is `configs/wrn_cifar10.json`. Match the existing ResNet runs:
64,000 parameter updates, batch size 128, ordinary SGD with momentum 0.9,
dampening 0, Nesterov disabled, and weight decay 0.0001 on all trainable
parameters. Use cross entropy on logits. The learning rate for the NEXT update
is determined by the number of already completed updates:

- Completed updates 0-31,999: LR 0.1 (updates 1 through 32,000).
- Completed updates 32,000-47,999: LR 0.01 (updates 32,001 through 48,000).
- Completed updates 48,000-63,999: LR 0.001 (updates 48,001 through 64,000).

The optimizer is not recreated when the learning rate changes; momentum buffers
are preserved. Keep the last 80-image minibatch of every full epoch: 391 updates
cover all 50,000 images. Training ends after 163 full epochs plus 267 batches
(34,176 images) in epoch 164, exactly 64,000 updates. The last partial epoch is
evaluated and recorded as a completed experiment, not as an incomplete run.

Set model seed to 1. An independent CPU data generator is seeded once with 1
and then advances continuously across permutations and augmentation draws,
matching the baseline's data random sequence design. It is not reset each epoch.
Use FP32, no AMP or TF32, and deterministic PyTorch algorithms.

After each full epoch, and after the final partial epoch, evaluate the complete
50,000-image train split and 10,000-image test split without augmentation and
with model.eval(). Evaluation batch size is 256. Separately record the online
augmented training error/loss measured during updates. Record training and
evaluation seconds and peak allocated GPU memory.

The primary score is test error after exactly 64,000 updates, not the minimum
across epochs. Report one seed per width. The existing ResNet-20 (8.20%, 269,722
parameters) and ResNet-56 (6.88%, 853,018 parameters) share the input processing,
optimization settings, update budget and seed. Their block and initialization
designs still differ: the WRN implementation retains its author-style
preactivation and initialization. Consequently this compares model designs;
it does not isolate width as the sole difference between WRN and ResNet.
Among the four WRN variants, width alone changes.

The plotting script reads actual baseline completion files. Curves show both
epoch equivalents (391 updates per full epoch) and parameter-update counts.

## Recovery and outputs

Each model writes config.json, history.json and progress.json under
`results/wrn_resnet_protocol_seed1/wrn16_K/`. Checkpoints are kept under
`checkpoints/wrn_resnet_protocol_seed1/<output-path-hash>/wrn16_K/last.pt`.
The last checkpoint contains model/BN state, optimizer state, current epoch,
batch cursor, permutation, accumulated metrics, CPU/CUDA RNG and augmentation
generator state. Source/config/data/environment hashes are checked on resume.
Do not edit training code or move output paths between stopping and resuming.

Ctrl+C requests a safe stop after the current batch (or current evaluation).
An epoch boundary checkpoint is also saved every epoch. A hard crash/power loss
can lose the work after the last saved checkpoint. To stop at an epoch boundary,
create `results/wrn_resnet_protocol_seed1/STOP_AFTER_EPOCH`, then remove it before resuming.
`--stop-after-epochs N` pauses the queue after N further epochs of the active
model. A paused model does not advance the queue to a new width.
If a process is forcibly terminated, verify that its recorded PID is no longer
running before removing its `RUNNING.lock` file.

The final report includes comparison.csv (completed models only), progress.csv
(including partial runs), summary.json, SUMMARY.md and PNG/SVG figures. The
learning curves use distinct colors and line styles without point markers;
each figure contains at most two widths. Their 0-20% y-axis view is explicitly
labeled, and the full values remain in history.json. The scatter plot uses
points intentionally to compare discrete models, not epoch curves.

Source files for the experiment are independent of earlier ResNet scripts.
No extra Python dependencies are required beyond requirements.txt.

## Validation performed

The checks covered all four model definitions, exact baseline augmentation
parity, configuration parity, learning-rate boundaries and retained momentum.
A tiny synthetic training-loop check covered include-last batches, exact update
stopping, evaluation of a partial final epoch, identical mid-epoch resume and
skipping completed runs. These development checks are separate from the
completed CIFAR-10 measurements published in the result files.
