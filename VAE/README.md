# FashionMNIST 卷积条件 VAE

这个小项目用 FashionMNIST 学习条件生成：给 Decoder 一个类别和一个标准正态潜变量，它就会生成一张 28×28 灰度图。代码刻意保持直白，方便把实现与 VAE 公式对照。

## 环境和训练

建议使用 Python 3.10+ 和 PyTorch 2.1+ / torchvision 0.16+。先按照 PyTorch 官方指引安装与本机匹配的 CPU 或 CUDA 版 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
python train.py
```

数据集下载到 `data/`；训练集中使用固定随机划分的 55,000 张训练图和 5,000 张验证图，官方测试集只保留给最终评测。默认训练 30 轮，batch 128，latent dimension 16，Adam 学习率 0.001。设备自动选 CUDA（可用时），也可明确指定：

```bash
python train.py --device cuda:0 --epochs 30 --batch-size 128 --latent-dim 16
python train.py --device cpu --epochs 1 --train-samples 512 --val-samples 128
python train.py --beta 0.5
```

训练目标固定为重建 BCE 加解析 KL。`--beta` 控制 KL 权重，默认为 1；增大它会加强先验约束，但可能牺牲重建细节。

在 VS Code 的「运行和调试」中选择「训练调试（3 epochs × 3 updates）」并按 F5，可逐步调试完整训练路径。该配置关闭 TensorBoard，使用 384 张训练样本和 128 张验证样本；每轮最多训练 3 个 batch（默认 batch size 为 128），总共执行 9 次参数更新。断点可放在 `train.py` 的训练循环、`model.py` 的 `forward` / `reparameterize` 或 `vae_loss` 中。也可以在终端通过环境变量控制：`VAE_EPOCHS`、`VAE_BATCH_SIZE`、`VAE_TRAIN_SAMPLES`、`VAE_VAL_SAMPLES`、`VAE_MAX_TRAIN_BATCHES` 和 `VAE_DISABLE_TENSORBOARD`。命令行参数优先于前四个配置环境变量；`VAE_MAX_TRAIN_BATCHES=0` 表示不限制训练 batch 数。

## 模型怎么工作

Encoder 把图像变成 `64×7×7` 特征，与标签 one-hot 拼接后预测对角高斯分布的 `mu` 与 `logvar` 。重参数化重写随机采样：

```text
z = mu + exp(0.5 * logvar) * epsilon,  epsilon ~ N(0, I)
```

`epsilon` 独立采样，所以可以像普通连续算子那样将梯度从 Decoder 穿过去到 `mu` 和 `logvar`。Decoder 将 `z` 和类别条件拼接，生成像素 logits。训练时先对每张图的 784 个像素 BCE 和 latent 维度 KL 分别求和，再取 batch 均值：

```text
negative_ELBO = reconstruction_BCE + beta * KL(q(z|x,y) || N(0,I))
KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
```

BCE 描述每个像素的重建误差；KL 让每张图片的后验接近标准正态先验，使从先验采样时也有可用的解码。TensorBoard 每轮显示重建、KL 和总损失。重建图上排是真实图、下排是用 `mu` 的稳定重建，生成图为固定潜变量种子下每类 8 张。

## 续训与记录

每次启动创建新 run-id（包含微秒和 PID，例如 `20261209-120000-000000-kl-pid1234`），日志在 `runs/tensorboard/<run-id>/`，checkpoint 在 `runs/checkpoints/<run-id>/`。每次完成 epoch 原子替换 `last.pt`，只有验证总损失改善时替换 `best.pt`，不保留按 epoch 命名的旧文件。

```bash
python train.py --resume runs/checkpoints/<run-id>/last.pt --epochs 50
tensorboard --logdir runs/tensorboard
```

`--epochs` 是目标总轮数，不是额外轮数。续训恢复网络、Adam、epoch、global step、最佳验证结果、划分和随机数状态，并且在新目录继承历史最优模型。可调整目标 epochs、device 和 `num_workers`；其他训练超参数不能中途改变。旧版 KL checkpoint 继续兼容；其他历史训练目标的 checkpoint 不再支持。中断时只保证从最近完成的 epoch 续训。

## 评测和生成

```bash
python evaluate.py evaluate --checkpoint runs/checkpoints/<run-id>/best.pt
python evaluate.py generate --checkpoint runs/checkpoints/<run-id>/best.pt \
  --label "连衣裙" --seed 42 --output dress.png
python evaluate.py generate --checkpoint runs/checkpoints/<run-id>/best.pt \
  --label "Sneaker" --count 8 --seed 42 --output sneakers.png
```

`evaluate` 默认评测全部 10,000 张测试图，输出指标、每类真实图和重建、每类 8 张生成网格。`--max-samples 256` 可用来快速检查命令流程，不代表正式测试集结果。生成只采样 `z ~ N(0,I)` 并调用 Decoder，所以不需要 Encoder 或一张输入图。想观察类别如何影响外观，固定 z 并修改传给 Decoder 的标签；想观察类内多样性，固定标签并重新采样 z。同一设备上使用相同 seed 可重现采样结果。

| ID | English | 中文 |
|---:|---|---|
| 0 | T-shirt/top | T恤/上衣 |
| 1 | Trouser | 裤子 |
| 2 | Pullover | 套头衫 |
| 3 | Dress | 连衣裙 |
| 4 | Coat | 外套 |
| 5 | Sandal | 凉鞋 |
| 6 | Shirt | 衬衫 |
| 7 | Sneaker | 运动鞋 |
| 8 | Bag | 包 |
| 9 | Ankle boot | 短靴 |

文本标签仅接受表格中的精确完整字符串，例如 `T-shirt/top` 需要保留大小写与斜杠。

## 本次运行记录

在 RTX 4070 Laptop GPU 上完成了默认 30 轮训练。最佳权重为 epoch 30，验证集负 ELBO 为 234.28；10,000 张官方测试图上的平均负 ELBO 为 235.22，其中 BCE 重建项 224.19、KL 项 11.03。重建图可以辨认大体轮廓，但细节比较模糊；生成网格中大部分类别可辨，鞋类和上衣类仍有混淆。这与这个简单的第一次实验目标一致：损失稳定、生成流程可用且结果可直观检查，不代表它已达到高保真度。输出保存在 `runs/evaluations/20261209-072628-747119-pid1897378/best/`，TensorBoard 与 checkpoint 保存在对应 run-id 目录。

