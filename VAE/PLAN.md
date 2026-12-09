# FashionMNIST 卷积条件 VAE 教学项目

## 目标与代码组织

实现可训练、续训、评测和按标签生成图片的卷积 CVAE，完成一次 GPU 训练并检查生成结果。重点用详细中文注释解释张量形状、条件信息、重参数化和损失计算。

核心代码仅分三个文件：

- `model.py`：标签映射、网络定义、重参数化、VAE 损失。
- `train.py`：数据加载、训练与验证、TensorBoard、checkpoint 和续训。
- `evaluate.py`：测试集评测、重建展示、按标签生成。

另提供中文 README、依赖说明和 `.gitignore`。不引入训练框架、文本编码器、分类器或 Web 界面。

## 模型与训练

- 输入为 `[0,1]` 的 `1×28×28` 灰度图；十类标签转为 one-hot，同时输入 Encoder 和 Decoder。
- Encoder 使用两层步长为 2 的卷积，通道数 `1→32→64`，得到 `64×7×7` 特征；展平后拼接标签，经 256 维隐藏层输出 `mu`、`logvar`。
- 潜变量默认 16 维，显式实现 `z = mu + exp(0.5 * logvar) * epsilon`。
- Decoder 将潜变量与标签拼接，经全连接层恢复 `64×7×7` 特征，再用两层转置卷积恢复图像。输出 logits，展示时使用 sigmoid。
- 损失为重建 BCE 加 `beta × KL`，KL 使用对角高斯后验相对标准正态先验的解析形式。
- 默认训练 30 epochs、batch size 128、Adam、学习率 `1e-3`、随机种子 42、FP32、`num_workers=0`；提供命令行参数调整。
- 从官方训练集固定划分 55,000 张训练、5,000 张验证；官方 10,000 张测试集只用于最终评测。验证使用固定随机采样，按完整验证集的平均总损失选择 best。
- 数据缓存在 `data/`，下载过程加锁，避免并行首次运行相互覆盖。
- 设备默认自动选择 CUDA，否则 CPU；支持显式指定 `cpu`、`cuda:0`。当前已检测到约 8GB 的 RTX 4070 Laptop GPU。

## 实验记录、续训与生成接口

- run-id 使用本地时间（含微秒）、`kl` 和 PID；日志写入 `runs/tensorboard/<run-id>/`。
- TensorBoard 每轮记录训练与验证的总损失、重建损失和 KL。另保存固定样本重建、固定潜变量的十类生成网格、参数配置与标签说明。
- checkpoint 位于 `runs/checkpoints/<run-id>/`，每个实验仅保留 `best.pt`、`last.pt`；采用临时文件加原子替换，不累积按 epoch 命名的文件。
- checkpoint 保存网络、优化器、已完成 epoch、global step、最佳验证损失、模型与训练配置、数据划分及随机状态。
- `--resume <last.pt>` 创建新的 run-id，恢复上述状态并记录来源；继承原实验 best，避免不同进程写入同一目录。默认沿用原训练配置，允许调整目标总 epochs、设备和数据加载进程数。
- 续训以完成的 epoch 为边界；中途退出后从最近完成的 epoch 恢复。`--epochs` 始终表示目标总轮数。
- 文本输入仅精确匹配十类标准英文名称及固定中文名称，README 列出完整对照表；未知输入明确报错并展示合法标签。
- 生成时直接采样标准正态潜变量并调用 Decoder；默认输出一张图片，支持数量和 seed 参数。同 seed、同设备可复现结果。
- 测试评测输出总损失、重建损失、KL、真实图与重建图对照，以及每类 8 张的生成网格。

预期命令：

```bash
python train.py
python train.py --resume runs/checkpoints/<run-id>/last.pt --epochs 50
tensorboard --logdir runs/tensorboard

python evaluate.py evaluate --checkpoint runs/checkpoints/<run-id>/best.pt
python evaluate.py generate --checkpoint runs/checkpoints/<run-id>/best.pt \
  --label "连衣裙" --seed 42 --output dress.png
```

## 验证与交付

- 检查网络输出形状、损失有限、梯度可通过重参数化传播，以及固定标签生成接口。
- 小规模验证保存与续训，确认 epoch、优化器和随机状态恢复；检查续训前后的实验目录隔离。
- 并行启动两个短训练，确认日志和 checkpoint 无覆盖，每个实验最终只有两个 `.pt` 文件。
- 检查十类中英文标签、非法标签、CPU 推理及 CUDA 训练。
- 完成默认 30 轮 GPU 训练，使用 best 权重评测测试集，检查 TensorBoard 曲线、重建图与十类生成图。
- README 解释如何阅读 BCE/KL 曲线、为什么生成不需要 Encoder、如何分别固定标签或潜变量观察变化，并记录实际训练结果及局限。验收以流程正确、训练稳定和生成结果可检查为准，如实说明模糊或类别混淆。

