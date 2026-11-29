# 在 VS Code 运行 ResNet-34 A/B/C

这是 CIFAR-10 上的适配对照。使用三种相同主分支的 ResNet-34，只改变旁路，不与论文 ImageNet 表 3 的精度直接比较。

## 三种方案

- A：尺寸相同时直接传递，尺寸增加时抽样缩小宽高、补零通道；旁路无参数。
- B：尺寸变化时使用 1×1 卷积与 BN，其他旁路直接传递；共 3 个投影旁路。
- C：所有旁路使用 1×1 卷积与 BN；共 16 个投影旁路。

网络采用 3/4/6/3 个普通残差块、64/128/256/512 通道，入口为 3×3、步长 1，无初始最大池化，输出 10 个类别分数。投影后不添加额外 ReLU。

三种模型从相同的主分支参数开始，B/C 的共同投影也使用相同初始参数。C 新增投影使用独立种子，不影响主分支。每个模型重新使用相同的数据随机种子，所以图片顺序和增强选择匹配。

## 训练设置

50,000 张训练图片、10,000 张测试图片。只用训练集计算逐像素均值，保持 RGB 0–255 单位；训练时补边 4 像素、随机翻转和裁剪，评估不增强。

默认每批 128 张，SGD 动量 0.9，权重衰减 0.0001；学习率 0.1，在 32,000 和 48,000 次更新后降为 0.01 和 0.001，每模型训练至 64,000 次更新。使用 FP32，关闭 TF32，启用确定性算法。这是将此前 CIFAR-10 训练设置用于 34 层网络，并非原论文 ImageNet 训练协议。

每轮在完整训练集与测试集计算 Top-1、Top-5 错误率。Top-1 表示最高分预测不等于正确类别；Top-5 表示正确类别不在最高分的五个类别中。两者均以所有样本为分母，越低越好。单视图评估，不按测试精度挑选最佳权重，使用最后的固定预算检查点。

三个模型按 A、B、C 顺序训练，终端每 25 次更新输出进度。仅一个模型同时占用 GPU。运行检查的模拟批次不构成真实训练结果。

## 启动

在 VS Code 的 PowerShell 终端运行：

```powershell
Set-Location 'D:\02skills\00master_lessons\01MLTools\final-pre\uploadtogithub'
.\.venv\python.exe -u -m scripts.train_resnet34_abc
```

现有 CIFAR-10 数据会直接复用，无需再次下载。模型更宽、参数更多，耗时不能沿用 20/56 层小网络的估计。

中断后恢复相同命令配置：

```powershell
.\.venv\python.exe -u -m scripts.train_resnet34_abc --resume
```

每轮评估后保存权重、优化器、数据随机状态和日志。突然关闭终端或 Ctrl+C 会丢弃当前尚未保存的一轮；恢复从最后完整检查点重做这一轮。

如果想完成当前轮再暂停，在另一个终端运行：

```powershell
New-Item -ItemType File -Force 'results/resnet34_abc_seed1/STOP_AFTER_EPOCH'
```

恢复前移除这一个暂停标记：

```powershell
Remove-Item -LiteralPath 'results/resnet34_abc_seed1/STOP_AFTER_EPOCH'
.\.venv\python.exe -u -m scripts.train_resnet34_abc --resume
```

可用 `--max-epochs 1` 先让每种方案各运行一轮，然后使用默认的 `--resume` 继续原预算。不要为了恢复修改 batch-size、seed、steps 或数据路径，否则会拒绝加载不一致的检查点。

## 输出

- `results/resnet34_abc_seed1/A/`、`B/`、`C/`：配置与逐轮完整记录。
- `results/resnet34_abc_seed1/summary.json` 和 `SUMMARY.md`：当前 Top-1/Top-5、参数量、更新次数和完成状态。
- 三种方案全部达到预算后生成 `results/resnet34_abc_seed1/comparison.png`。
- `checkpoints/resnet34_abc/<运行目录标识>/A/last.pt`（B/C 同理）：恢复所需权重与状态。权重留在本机，不上传 GitHub。

同深度的 A/B/C 参数量不同，增加投影不保证每次实验都改善准确率，结论应使用实际测量值。
