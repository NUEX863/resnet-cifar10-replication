# WRN 操作说明

四种配置 `k=2、4、6、8` 均已实现。默认训练队列为 `2 → 4`，不会自动运行 6、8。
正式训练由周子旺在 VS Code 终端启动。预处理已改为与现有 ResNet 相同的逐像素减均值和补零增强。

所有命令在项目根目录的 VS Code PowerShell 终端执行：

```powershell
Set-Location 'D:\02skills\00master_lessons\01MLTools\final-pre\uploadtogithub'
```

## 1. 实验配置

配置文件为 `configs/wrn_cifar10.json`。实际完成的扩展实验为 k=2、4、6，均采用
64,000 次更新、seed=1、batch size=128、普通 SGD，以及与 ResNet 基线相同的输入处理。
模型实现支持的其他宽度不会自动计入实验结果。

## 2. 数据检查（不需要生成 GCN＋ZCA 缓存）

```powershell
.\.venv\python.exe -m scripts.prepare_wrn_data
```

读取已有 CIFAR-10 并验证 `data/cifar10_train_mean.npy`。它是训练集的逐像素均值，
与之前 ResNet 使用的文件相同。只有均值文件缺失时才重新计算；不生成白化图片缓存。
训练入口也会自动验证数据及均值，因此已有文件完整时可以直接执行下面的训练命令。

## 3. 先运行 k=2，再运行 k=4（确认后）

只启动 k=2：

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 2
```

k=2 完成后，单独启动 k=4：

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 4
```

如果决定两者顺序自动执行，可以改用下面一条命令。不要与上面的训练同时运行：

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 2 4 --resume
```

`--resume` 会续接已有断点，也允许尚无断点的下一个模型开始；已经完成的模型会跳过。
四个模型均固定为 64,000 次参数更新：163 个完整轮次，加第 164 轮的 267 个小批次。
程序达到更新次数后停止并评估，不要求最后一轮跑满，也不挑选测试错误率最低的轮次。
初始学习率 0.1；完成 32,000 和 48,000 次更新后依次改为 0.01、0.001。
使用普通 SGD、动量 0.9、权重衰减 0.0001、seed=1；每轮最后不足 128 张的小批次保留。

## 4. 暂停、恢复与耗时判断

按一次 Ctrl+C 请求暂停，等待显示保存完成再关闭终端。
程序会完成当前小批次或当前评估，再保存模型、优化器、数据顺序和随机状态。

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 2 --resume
```

若希望先测量 k=2 的几轮耗时，可以在确认后运行：

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 2 --stop-after-epochs 3 --resume
```

这三轮是真实训练，会保留，恢复时接着下一轮训练。查看
`results/wrn_resnet_protocol_seed1/wrn16_2/progress.json` 中的平均轮次秒数，也可看终端每轮耗时。
平均记录区间时间包含训练与评估，不包含初次数据读取和写入断点的时间；最终区间不足一整轮。
最终是否继续 k=6、8，由前两个模型实际耗时决定。

## 5. 可选 k=6、k=8（另行决定）

```powershell
.\.venv\python.exe -m scripts.train_wrn --widths 6
.\.venv\python.exe -m scripts.train_wrn --widths 8
```

代码已经完整支持以上两种宽度，不需要之后再补模型。若中断后恢复，在对应命令末尾加
`--resume`。不显式填写 `--widths 6` 或 `--widths 8`，默认不会运行它们。

## 6. 查看结果与重新绘图

程序正常完成或安全暂停时会生成汇总，也可以单独重新绘图：

```powershell
.\.venv\python.exe -m scripts.plot_wrn
```

输出位于 `results/wrn_resnet_protocol_seed1/`：

- `comparison.csv`：已完成模型的测试错误率与参数量，包括已有 ResNet-20/56。
- `progress.csv`：所有已有记录的模型最新进度，区分完整和部分结果。
- `SUMMARY.md`：实际错误率和训练、评估耗时。
- `figures/comparison_table.png`：结果表。
- `figures/test_error_comparison.png`：测试错误率柱状图。
- `figures/parameters_vs_error.png`：参数量与测试错误率散点图。
- `figures/test_curves_k2_k4.png`、`test_curves_k6_k8.png`：对应模型已有数据时才生成。

训练前不会预先生成结果图，不会将论文的 5.37% 填成本项目的运行成绩。
预处理、优化器、学习率、更新次数和随机种子已与已有 ResNet 一致。
WRN 仍保留作者的预激活块和初始化规则，因此与 ResNet 比较的是模型设计；四个 WRN 内部只改变宽度。
完整配置、初始化规则与源码版本见 [WRN_EXPERIMENT.md](WRN_EXPERIMENT.md)。

新协议输出到独立目录 `wrn_resnet_protocol_seed1`，不能续接旧版 200 轮方案的断点。
