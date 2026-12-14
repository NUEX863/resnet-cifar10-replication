# Replicating residual learning on CIFAR-10

MIAE01, Group 9. We tested whether adding depth raised training error in plain networks and whether residual shortcuts changed that trend. Our reference is [He et al., CVPR 2016](https://arxiv.org/pdf/1512.03385), Section 4.2, Figures 1 and 6 and Table 6.

## Results on 14 December 2026

Each model received 64,000 SGD updates and 164 full-split evaluations. We report the last checkpoint, including the final partial epoch. All numbers in the table are test errors in percent. The last column is a separate run and does not enter the 5080 mean or sample standard deviation.

| Model | 5080 seed 1 | 5080 seed 2 | 5080 seed 3 | 5080 mean ± SD | 3060 seed 1 |
|---|---:|---:|---:|---:|---:|
| Plain-20 | 9.38 | 8.83 | 9.39 | 9.20 ± 0.32 | 9.26 |
| Plain-56 | 13.82 | 12.85 | 14.76 | 13.81 ± 0.96 | 14.54 |
| ResNet-20 | 8.91 | 8.21 | 8.16 | 8.43 ± 0.42 | 8.20 |
| ResNet-56 | 6.80 | 9.17 | 6.99 | 7.65 ± 1.32 | 6.88 |

Plain-56 had higher training error than Plain-20 in every run. At 56 layers, shortcuts reduced mean test error on the 5080 by 6.16 percentage points. The benefit of increasing ResNet depth varied. ResNet-56 beat ResNet-20 in seeds 1 and 3. In seed 2 it fit the training images better but made 96 additional test mistakes. Reloading all twelve final 5080 checkpoints with the original test loader reproduced every recorded test count.

![Change in test error from ResNet-20 to ResNet-56 over the final 42 evaluations](results/paired5080/figures/delta.png)

[5080 seed 1](results/seed1) / [seed 2](results/paired5080/seed2) / [seed 3](results/paired5080/seed3) / [mean, SD and paired changes](results/paired5080/mean_and_sd.csv) / [test count checks](results/paired5080/audit) / [3060 seed 1](results/zhou_seed1_20261115)

[ResNet-34 shortcut study](results/resnet34_abc_seed1/SUMMARY.md) and [WRN width study](results/wrn_resnet_protocol_seed1/SUMMARY.md) used the 3060 and seed 1. Their results describe a single run per model.

## Verify the records

Run `python scripts/verify_results.py` from the repository root with Python 3.10 or later. This CPU-only check needs no downloads or third-party packages. It recomputes the summary from all three seeds, checks the 3060 records and extensions, and reconciles the paired counts. Expect 22 complete histories and 12 matching 5080 test counts. The underlying checkpoint evaluation requires local weights. Its saved output is under [audit](results/paired5080/audit).

## Reproduce the main experiment

For the original 5080 environment use a CUDA-capable NVIDIA GPU and run the following commands from the project root. The 3060 used Python 3.11.17 and [its pinned packages](requirements.txt).

```sh
conda create -n resnet5080 python=3.11.18 -y
conda activate resnet5080
python -m pip install -r requirements-5080.txt
python -m scripts.prepare_data --data-dir data
python -m scripts.train_comparison --data-dir data --seed 1 --workers 4 --output checkpoints/repeat/seed1 --resume
python -m scripts.train_comparison --data-dir data --seed 2 --workers 4 --output checkpoints/repeat/seed2 --resume
python -m scripts.train_comparison --data-dir data --seed 3 --workers 4 --output checkpoints/repeat/seed3 --resume
```

This downloads the official CIFAR-10 split and trains from random initialization. Each output directory receives per-model config, history and completion JSON, a CSV summary and a comparison plot. The ordinary seed 1 run took about 10.5 hours for four models on the 5080, including evaluations. The commands above use the original trainer for every seed and keep reruns separate from measured results. See the [protocol](docs/EXPERIMENT_PROTOCOL.md) for batch size, learning-rate changes and checkpoint behavior.

For the recorded seeds 2 and 3 we ran two independent models concurrently on one RTX 5080 Laptop GPU. They shared read-only inputs and reproduced four workers’ random streams. We used CUDA graph replay and introduced pauses from ResNet-20 epoch 68 onward. The paired run took about 4 hours 26 minutes including the restart. Time and memory are shared across both seeds. The original and accelerated trainers matched the first two epochs for all four seed 1 models and seven epochs of Plain-20 for seed 2. Full-run bitwise equivalence remains untested.

The [original training sources](https://github.com/NUEX863/resnet-cifar10-replication/tree/a03ca957b415dd98c24fcb85fcdbf9343d5d0b2e/scripts) preserve the exact script bytes used for the recorded runs. For a new paired run on a matching Windows 5080 setup, prepare the data above and run `python -m scripts.pace_paired_5080`. This uses pauses throughout and writes to `checkpoints/paired5080-repeat`. It aggregates the two new seeds with the saved 5080 seed 1. The [measurement protocol](docs/EXPERIMENT_PROTOCOL.md) describes historical paths and versions. No data or weights are included.

## Contributions

- Xiaohan Li (李霄汉, 2260031896) implemented the initial ResNet-20 and training pipeline, ran the RTX 5080 experiments for seeds 1–3, verified results, and presented the paper and main replication.
- Ziwang Zhou (周子旺, 2260031698) prepared the data and matched models, implemented the batched pipeline and extensions, ran every RTX 3060 experiment including checkpoint restarts, and presented the shortcut and width studies.

OpenAI Codex assisted with the parallel runs, scripting, checks, plots, statistics and English writing. Model errors come from the stored experiment records.

## Code provenance

The group extended [5ba56e9](https://github.com/NUEX863/resnet-cifar10-replication/tree/5ba56e9) in [db3310f](https://github.com/NUEX863/resnet-cifar10-replication/commit/db3310f), changing `src/resnet.py` and adding [the license](src/LICENSE.akamaster) for [Idelbayev’s PyTorch reference](https://github.com/akamaster/pytorch_resnet_cifar10). The data pipeline uses `src/data.py` and `scripts/prepare_data.py`. The two original trainers are `scripts/train_comparison.py` and `scripts/zhou_cifar10_experiment.py`. Seed 1 records come from [33b1d00](https://github.com/NUEX863/resnet-cifar10-replication/tree/33b1d00/results/seed1). The added scripts are `train_paired_5080.py`, `pace_paired_5080.py`, `check_final.py` and `verify_results.py` in `scripts/`. See [WRN sources and license](references/wrn_original) for the width study.

## Weekly progress

**2–8 November 2026**

### 周子旺（2260031698）

- Configured GitHub Actions to check that each pull request commit starts with the student ID and full name associated with its author’s GitHub account.
- Added `scripts/prepare_data.py` to download CIFAR-10, check the official splits and compute a per-pixel RGB mean from the training images. Added `src/data.py` to load training batches with random crops and horizontal flips and test batches with a single view. Checked the command-line help and Git exclusions for local data files.

### 李霄汉（2260031896）

- Implemented CIFAR-10 ResNet-20 in `src/resnet.py` with parameter-free Option A shortcuts and 269,722 trainable parameters.
- Verified the model on an RTX 5080 Laptop GPU using eight synthetic 32 × 32 RGB images. The check completed a forward pass, a backward pass and one SGD parameter update.

**9–15 November 2026**

### 周子旺（2260031698）

- On the basis of existing model implementations, a unified implementation of Plain-20, Plain-56, ResNet-20, and ResNet-56 was completed. Plain and ResNet with the same depth share the same learnable layer structure, with residual connections added or omitted to form comparisons. Weight initialization rules were clarified, and an automated random seed setting interface was added to model creation, ensuring that paired models at the same depth start training from identical initial parameters. Checks were completed for model layer counts, parameter quantities, feature dimensions, forward and backward computations, paired initialization, and compatibility with existing ResNet-20 weights.
- Develop independent training and evaluation programs to achieve batch data augmentation, round-by-round error rate recording, training node saving and restoration, and a visualization progress window. On the RTX 3060 Laptop GPU, with a random seed of 1, complete controlled experiments on CIFAR-10 with four models each undergoing 90 epochs and 35,190 parameter updates. After each epoch, evaluate the current model on all 50,000 training images and 10,000 test images. Compile and submit the training configurations, complete 90-epoch records, and six independent result images for the four models, separately presenting comparisons between the training and test sets.

### 李霄汉（2260031896）

- Based on the four models determined by the group, write scripts for model loading, training, evaluation, and batch running, integrate CIFAR-10 data preparation and preprocessing processes, and unify experimental settings such as batch size, optimizer, learning rate adjustment, and random seeds. Implement full evaluation for each round, record the training process, save weights, and restore breakpoints, and write instructions for experimental setup and operation methods.
- Complete forward and backward computation verification of four models on RTX 5080 Laptop GPU, as well as checking the consistency of initial parameters for models at the same depth. Complete the first round of CIFAR-10 training and full evaluation of the training and testing sets for four models, record model configuration, error rate, loss, runtime, and video memory usage, and submit the training code, experimental instructions, and first round records to GitHub.

**Group Conclusion**
- This week, the group conducted a comparative experiment on whether increasing network depth leads to degradation and whether residual connections can improve this phenomenon. The following comparison uses random seed 1 and four models trained for 90 rounds and completed 35190 parameter updates on common nodes. The training error rate is obtained by evaluating all training images with fixed current weights, while the testing error rate is obtained by evaluating all test images.
- After the ordinary network was deepened from 20 layers to 56 layers, the training error rate increased from 2.642% to 11.194%, and the testing error rate increased from 9.540% to 15.580%. The performance of deeper ordinary networks also deteriorates on the training set, and this control experiment reproduced the degradation phenomenon caused by increasing depth.
The following two graphs show the error rates of a regular network on the training and testing sets, respectively. The images show the 82nd to 90th rounds after the first reduction in learning rate. Each image compares two models, and the measured values of the 90th round are marked at the end.
<img width="1728" height="1080" alt="01_plain_train" src="https://github.com/user-attachments/assets/87c59b39-1798-45bb-a7af-44797299a7d9" />
<img width="1728" height="1080" alt="02_plain_test" src="https://github.com/user-attachments/assets/bc5b760c-49a2-4658-9a16-9eee3a9b06c3" />

- After introducing residual connections, the network deepened from 20 layers to 56 layers, reducing the training error rate from 1.974% to 0.440% and the testing error rate from 8.500% to 7.430%. When both layers are 56, the training error rate and testing error rate of ResNet-56 are lower than those of Plain-56. The results of this experiment have verified the improvement effect of residual connections on deep network optimization, which enables increasing depth to bring better training and testing performance.
- The following two graphs show the error rates of the residual network on the training and testing sets, respectively, using the same observation interval from rounds 82-90.
<img width="1728" height="1080" alt="03_resnet_train" src="https://github.com/user-attachments/assets/95c94b81-36a9-4a1f-a190-2c26d450ae54" />
<img width="1728" height="1080" alt="04_resnet_test" src="https://github.com/user-attachments/assets/43042477-88a7-4910-b88e-199c924c1e6e" />
<img width="1728" height="1080" alt="05_depth56_train" src="https://github.com/user-attachments/assets/235c7624-d08b-4f5c-bf48-9fd7fc7c3eb5" />
<img width="1728" height="1080" alt="06_depth56_test" src="https://github.com/user-attachments/assets/c73758d9-1810-45a1-a330-360705bee56a" />

**16–22 November 2026**

**周子旺（2260031698）**

Implemented the ImageNet Plain-34 and ResNet-34 model definitions in `src/resnet_imagenet.py`, following the architecture in Table 1 and the Option A comparison in Figure 4 of the paper. Both models share a 7 × 7 convolutional stem, four stages containing 3, 4, 6 and 3 two-convolution blocks, global average pooling and a 1,000-class classifier. ResNet-34 adds parameter-free shortcuts using identity mapping and spatial subsampling with zero-padded channels at stage transitions. Added explicit weight initialization and a seeded model factory for matching the initial learned parameters of the Plain and ResNet models.

**李霄汉（2260031896）**

Developed the structural checking script `scripts/check_imagenet34.py`. The script includes checks for the 34-layer count, stage layout, convolution settings, intermediate feature dimensions and classifier output shape. It also checks the identity and downsampling behavior of Option A shortcuts, residual addition, paired model initialization, batch-normalization initial states and preservation of the caller's CPU random-generator state. The checks use synthetic inputs and provide a CPU command-line entry point.

**23–29 November 2026**

**周子旺（2260031698）**

Implemented the ResNet-18, ResNet-34, ResNet-50, ResNet-101 and ResNet-152 model family in `src/resnet_family.py`, including BasicBlock and Bottleneck structures, ImageNet and CIFAR-10 input configurations, adaptive global average pooling and seeded model creation. Added scripts for structural and numerical checks, architecture visualization, training-curve plotting and final error-table export. Created an architecture reference covering the 18-, 20-, 34-, 50-, 56-, 101- and 152-layer models, with stage layouts, shortcut choices and parameter counts.

Implemented the CIFAR-10 ResNet-34 A/B/C models in `src/resnet34_shortcuts.py` and the sequential training and evaluation script `scripts/train_resnet34_abc.py`. The implementation matches the main-branch initial parameters and data random seeds across the three models, records Top-1 and Top-5 errors on the full training and test sets, and saves model, optimizer and random-generator states for checkpoint recovery. Added executable checks for shortcut behavior, shared initialization, error-rate calculation and checkpoint recovery, together with the [run instructions](docs/RESNET34_ABC_RUN.md).

Resumed all four RTX 3060 baselines from the epoch 90 checkpoints, completed 64,000 updates per model and started the RTX 3060 ResNet-34 A/B/C comparison.

**李霄汉（2260031896）**

Reviewed the model and training code, including the forward and backward checks, parameter counts and checkpoint recovery. See the [model-family checks](results/resnet_family_checks.json) and [A/B/C checks](results/resnet34_abc_checks.json) from Zhou’s RTX 3060 runs.

Completed the four-model RTX 5080 comparison with seed 1. Retained the configuration, full training and test evaluations and final checkpoints for each model.

**Model configurations**

The CIFAR-10 ResNet-20 and ResNet-56 use three stages with 16, 32 and 64 channels and respectively 3/3/3 and 9/9/9 BasicBlocks. Their shortcuts use spatial subsampling and zero-padded channels at stage transitions. Plain-20 and Plain-56 use the corresponding learned layers without residual addition. The 20-layer models each have 269,722 parameters; the 56-layer models each have 853,018 parameters.

The ResNet-18/34/50/101/152 family uses respectively 2/2/2/2, 3/4/6/3, 3/4/6/3, 3/4/23/3 and 3/8/36/3 blocks. ImageNet mode uses a 7 × 7 stem, initial max pooling and 1,000 output classes; CIFAR-10 mode uses a 3 × 3 stem and 10 output classes. The architecture reference below displays the ImageNet configurations for these five depths and the original three-stage CIFAR-10 configurations for depths 20 and 56.

![ResNet architecture configurations](results/architecture_reference/resnet_architectures.png)

The ResNet-34 A/B/C experiment uses the four-stage CIFAR-10 configuration: 32 × 32 RGB inputs, a 3 × 3 stem with stride 1, 3/4/6/3 BasicBlocks, stage widths of 64/128/256/512, global average pooling and a 10-class classifier. Option A uses parameter-free shortcuts with subsampling and channel zero-padding when dimensions change. Option B uses 1 × 1 convolution and batch normalization at the three dimension-changing shortcuts, and identity mapping elsewhere. Option C uses 1 × 1 convolution and batch normalization at all 16 shortcuts. Their parameter counts are 21,108,298, 21,282,122 and 22,201,290 respectively.

**Training and evaluation settings**

The four-model experiment used CIFAR-10's 50,000 training images and 10,000 test images, seed 1, a training batch size of 128 and SGD with momentum 0.9 and weight decay 0.0001. The learning rate started at 0.1 and decreased to 0.01 and 0.001 after 32,000 and 48,000 updates. Each model completed 64,000 updates, with 164 recorded epoch evaluations; the final epoch ended at the update limit. Training used FP32 arithmetic with TF32 disabled and deterministic execution.

Preprocessing subtracted the per-pixel RGB mean computed from the training set. Training augmentation used four-pixel zero padding, random 32 × 32 crops and horizontal flips. Evaluation used every image in each split without augmentation. Final errors below come from the last fixed-budget checkpoint. The A/B/C configuration uses the same training budget, optimizer settings, preprocessing and seed, and adds Top-5 error alongside Top-1 error. Top-1 counts an image as incorrect when its highest-scoring prediction is wrong; Top-5 counts it as incorrect when the correct class is absent from the five highest-scoring predictions.

**Training curves and final results**

The horizontal axes show epochs and parameter updates. Solid lines represent 20-layer models and dashed lines represent 56-layer models. Blue denotes training error; orange denotes test error, labeled `val` in these figures. The vertical range is 0–20% to show the changes around learning-rate reductions.

![Plain-20 and Plain-56 training and test curves](results/zhou_seed1_20261115/train_val_pairs_complete/plain20_56_train_val.png)

![ResNet-20 and ResNet-56 training and test curves](results/zhou_seed1_20261115/train_val_pairs_complete/resnet20_56_train_val.png)

![Final training error and parameter counts](results/zhou_seed1_20261115/final_tables/train_error.png)

![Final test error and parameter counts](results/zhou_seed1_20261115/final_tables/test_error.png)

The [Plain-20](results/zhou_seed1_20261115/plain20/config.json), [Plain-56](results/zhou_seed1_20261115/plain56/config.json), [ResNet-20](results/zhou_seed1_20261115/resnet20/config.json) and [ResNet-56](results/zhou_seed1_20261115/resnet56/config.json) configurations and their adjacent `history.json` files provide the recorded settings and epoch-level measurements.

**Group conclusion**

At the shared budget of 64,000 updates, increasing the plain network depth from 20 to 56 layers raised training error from 0.488% to 7.254% and test error from 9.260% to 14.540%. This reproduces the degradation phenomenon: the deeper plain network also performed worse on the training set. With residual connections, increasing depth from 20 to 56 layers reduced training error from 0.306% to 0.010% and test error from 8.200% to 6.880%. These results show that residual connections improved optimization and enabled the deeper network to achieve lower training and test errors in this controlled CIFAR-10 run.

**30 November–6 December 2026**

**周子旺（2260031698）**

Developed `scripts/plot_resnet34_abc.py` to compare the completed ResNet-34 A/B/C experiments. The script checks consistency between the saved configurations, epoch histories, final summaries and error counts before producing the figures. Added separate Top-1 and Top-5 panels for the final test errors, with error percentages and incorrect-image counts, and training-process plots showing both epochs and parameter updates. Saved the figures in PNG and SVG formats and compiled the results and conclusions below.

Ran all three ResNet-34 variants on the RTX 3060 through 64,000 updates each and recorded 164 evaluations per run, including the final partial epoch.

**李霄汉（2260031896）**

Reviewed the A/B/C implementations and checked the saved settings, parameter counts and Top-1 and Top-5 percentages against the incorrect-image counts.

**Experiment configuration**

The comparison uses the CIFAR-10 ResNet-34 architecture with 3/4/6/3 BasicBlocks and 64/128/256/512 stage channels. Option A uses parameter-free shortcuts with spatial subsampling and channel zero-padding when dimensions change. Option B uses projection shortcuts at the three dimension-changing blocks and identity shortcuts elsewhere. Option C uses projection shortcuts in all 16 blocks. The models have 21,108,298, 21,282,122 and 22,201,290 parameters respectively.

All three runs use seed 1, matched main-branch initial parameters, matching data random seeds, batch size 128 and SGD with momentum 0.9 and weight decay 0.0001. The learning rate starts at 0.1 and drops to 0.01 and 0.001 after 32,000 and 48,000 updates. Results are taken from the final checkpoint at 64,000 updates, using single-view evaluation on the full test set. The saved [A configuration](results/resnet34_abc_seed1/A/config.json), [B configuration](results/resnet34_abc_seed1/B/config.json) and [C configuration](results/resnet34_abc_seed1/C/config.json) document the settings; their adjacent `history.json` files contain the epoch-level measurements. The [final summary](results/resnet34_abc_seed1/SUMMARY.md) records the completed comparison.

**Final test results**

ResNet-34A achieved a Top-1 error of 6.10% and a Top-5 error of 0.21%, corresponding to 610 and 21 incorrect images out of 10,000. ResNet-34B achieved 5.67% and 0.22%, corresponding to 567 and 22 incorrect images. ResNet-34C achieved 5.55% and 0.16%, corresponding to 555 and 16 incorrect images.

The following figure presents Top-1 and Top-5 errors in separate panels, each with a zero-based vertical axis. Lower values indicate better performance.

![ResNet-34 A/B/C final Top-1 and Top-5 test errors](results/resnet34_abc_seed1/figures/final_test_errors.png)

The training-process figure uses distinct colors and line styles for A, B and C. The lower horizontal axis shows epochs and the upper axis shows parameter updates. Dotted vertical lines mark the learning-rate reductions. The displayed ranges are 0–20% for Top-1 and 0–3% for Top-5; early values above these ranges are outside the view. The curves show the recorded measurements without smoothing or point markers.

![ResNet-34 A/B/C Top-1 and Top-5 test errors during training](results/resnet34_abc_seed1/figures/test_error_curves.png)

**Group conclusion**

In this controlled CIFAR-10 run, projection-shortcut models B and C achieved lower final Top-1 test errors than zero-padding model A. Moving from A to B reduced Top-1 error by 0.43 percentage points, or 43 test images. Model C achieved the lowest final errors on both metrics: compared with A, it reduced Top-1 error by 0.55 percentage points and Top-5 error by 0.05 percentage points, corresponding to 55 and 5 fewer incorrect images.

Compared with B, C used 919,168 additional parameters and reduced Top-1 error by 0.12 percentage points and Top-5 error by 0.06 percentage points. B therefore offers a balance between parameter count and Top-1 performance, while C provides the strongest final accuracy in this run. A and B had nearly identical Top-5 results, differing by one test image. These conclusions describe the measured final-checkpoint results for seed 1 on CIFAR-10.

**Wide Residual Networks extension**

**周子旺（2260031698）**

Implemented the Wide Residual Network model, CIFAR-10 input pipeline, training configuration, checkpoint recovery and result-reporting scripts. Prepared the completed WRN-16-2, WRN-16-4 and WRN-16-6 comparisons using B(3,3) preactivation blocks without dropout. Matched the input preprocessing, optimizer, learning-rate schedule, update budget and random seed to the existing ResNet-20 and ResNet-56 experiments. Compiled the final test-error and parameter-count comparison, generated paired learning-curve figures, and analyzed the accuracy and computational cost of increasing width.

Ran all three WRN variants on the RTX 3060 for 64,000 updates each, saving checkpoints, training histories, runtimes and evaluation results.

**李霄汉（2260031896）**

Reviewed the WRN implementation and experiment configuration, checked the final error counts and consolidated the comparison.

**Extension configuration**

Each WRN uses a 3 × 3, 16-channel stem and three stages containing two residual blocks each. Every block contains two 3 × 3 convolutions with the WRN preactivation ordering. The stage widths are 16k, 32k and 64k: 32/64/128 for k=2, 64/128/256 for k=4, and 96/192/384 for k=6. Projection shortcuts align changing dimensions. The network ends with batch normalization, ReLU, global average pooling and a 10-class classifier. No dropout is used.

The completed models share seed 1, batch size 128, SGD with momentum 0.9 and weight decay 0.0001, with Nesterov disabled. The learning rate is 0.1 for updates 1–32,000, 0.01 for updates 32,001–48,000 and 0.001 for updates 48,001–64,000. Momentum is preserved across learning-rate changes, and the last small batch of each full epoch is retained. Inputs subtract the training-set per-pixel RGB mean; training augmentation uses four-pixel zero padding, random horizontal flips and 32 × 32 crops. Evaluation uses unaugmented images. The primary result is the final checkpoint after exactly 64,000 updates.

The [shared WRN configuration](configs/wrn_cifar10.json), [experiment specification](docs/WRN_EXPERIMENT.md) and [run instructions](docs/WRN_RUN.md) document the implementation. The saved [WRN-16-2](results/wrn_resnet_protocol_seed1/wrn16_2/config.json), [WRN-16-4](results/wrn_resnet_protocol_seed1/wrn16_4/config.json) and [WRN-16-6](results/wrn_resnet_protocol_seed1/wrn16_6/config.json) configurations and adjacent `history.json` files record the completed runs. The [comparison CSV](results/wrn_resnet_protocol_seed1/comparison.csv) and [result summary](results/wrn_resnet_protocol_seed1/SUMMARY.md) contain the final measurements.

**Extension results**

WRN-16-2 achieved a test error of 7.28% with 691,674 parameters, WRN-16-4 achieved 5.74% with 2,748,890 parameters, and WRN-16-6 achieved 5.73% with 6,172,122 parameters. The existing ResNet-20 and ResNet-56 baselines achieved 8.20% and 6.88% with 269,722 and 853,018 parameters respectively. All five results use 64,000 updates and evaluation on the complete 10,000-image test set.

![Completed WRN and ResNet test-error and parameter-count comparison](results/wrn_resnet_protocol_seed1/figures/comparison_table.png)

The paired learning curves compare k=2 with k=4 and k=4 with k=6. Each panel contains two curves with distinct colors and line styles, without point markers. The horizontal axes show parameter updates and epoch equivalents; vertical dotted lines mark learning-rate reductions. The 0–20% vertical range highlights the later training behavior, with full measurements retained in the saved histories.

![Completed WRN width comparisons during training](results/wrn_resnet_protocol_seed1/figures/test_curves_completed.png)

![Parameter count versus final test error for completed models](results/wrn_resnet_protocol_seed1/figures/parameters_vs_error.png)

Recorded training plus evaluation took approximately 56.11 minutes for WRN-16-2, 110.00 minutes for WRN-16-4 and 253.26 minutes for WRN-16-6. These durations exclude initial data loading and checkpoint-writing overhead.

**Extension conclusion**

Increasing the width factor from 2 to 4 reduced final test error by 1.54 percentage points, corresponding to 154 fewer incorrect test images. Increasing it from 4 to 6 reduced error by a further 0.01 percentage points, corresponding to one image, while requiring approximately 2.25 times as many parameters and 2.30 times the recorded training-plus-evaluation time. WRN-16-4 therefore provided a useful balance between accuracy and cost among the completed wider models; WRN-16-6 recorded the lowest test error, with nearly identical accuracy.

Compared with ResNet-56, WRN-16-4 and WRN-16-6 reduced test error by 1.14 and 1.15 percentage points respectively. Together, the shortcut study and width extension show that shortcut design and network width are meaningful design choices for CIFAR-10 classification. These conclusions describe the completed seed-1 experiments. The WRN width comparison holds the block design and training recipe fixed; comparisons with the original ResNet models also involve their respective block and initialization designs.
