# ResNet 论文复现项目

本项目是 MIAE01 Machine Learning Programming and Tools 课程的期末任务 Research Paper Replication。小组选择 He 等人在 CVPR 2016 发表的《Deep Residual Learning for Image Recognition》，复现范围集中在 CIFAR-10 图像分类。ImageNet 和 COCO 的大型实验不在本项目范围内。[论文原文](https://arxiv.org/pdf/1512.03385) · [PyTorch 参考实现](https://github.com/akamaster/pytorch_resnet_cifar10)

## 成员分工与实验进度

- 周子旺（2260031698）负责数据准备、配对模型、批量训练流程、扩展实验代码和结果分析。所有 RTX 3060 Laptop GPU 训练及断点续训均由周子旺完成，包括四个基线模型、ResNet-34 A/B/C 和三种 WRN 宽度。
- 李霄汉（2260031896）完成初版 ResNet-20、训练与恢复流程、RTX 5080 Laptop GPU 三个随机种子的四模型实验、结果整合与核验。两人均参与代码开发。

截至 2026-12-14，共完成 22 组训练，每组 64,000 次更新。5080 的 seed 1 位于 [results/seed1](../results/seed1)，seed 2、3 和统计表位于 [results/paired5080](../results/paired5080)。3060 的 [seed 1](../results/zhou_seed1_20261115) 独立报告，不并入三种子统计。扩展实验均为 3060 单种子结果。

[README](../README.md) 说明了复算命令、启动步骤和来源。原始训练权重、数据和中间断点仅保留在本地。新增测量必须与已发布结果分开保存。

## GitHub 协作约定

| 分支 | 用途 |
| --- | --- |
| `main` | 正式项目版本，通过 Pull Request 审核后合并改动 |
| `feat/data-setup` | 数据下载、环境配置和 README |
| `feat/resnet-training` | 模型实现、训练流程和实验 |

- 每条提交消息的首行使用 `[学号] 全名 - 变更摘要` 格式，填写提交者本人的信息和非空摘要。PR 使用[现有检查工作流](../.github/workflows/check-commits.yml)校验作者与前缀。
- 每周日 23:59 前确保仓库有实质性更新，例如可运行的代码、真实实验记录或反映项目进展的文档。
- 数据集、模型权重、密钥以及任何超过 50 MB 的文件均不得上传。
- 最终版本通过审核后，在对应提交上打 `v1.0` 标签。
