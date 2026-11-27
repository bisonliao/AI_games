# Fashion-MNIST 类别条件 DDPM

这是一个尽量直白、完全自包含的扩散模型教学项目。它使用 Fashion-MNIST
训练一个类别条件 DDPM（Denoising Diffusion Probabilistic Model，去噪扩散概率
模型），输入一个数据集官方类别名，从高斯噪声逐步生成对应类别的 28×28 灰度图。

项目不依赖 Hydra、Diffusers 或父目录中的任何代码。网络、前向加噪、训练损失、
反向采样、Classifier-Free Guidance（CFG）和 EMA 都直接使用 PyTorch 实现，适合
逐行阅读和设置断点。

## 原理概览

训练样本包含干净图片 `x₀` 和类别标签 `y`。每次训练更新时：

1. 为 batch 中每张图片独立采样扩散时间步 `t`。
2. 采样标准高斯噪声 `ε`。
3. 使用闭式公式直接构造该时间步的含噪图片：

   ```text
   xₜ = sqrt(alpha_barₜ) * x₀ + sqrt(1 - alpha_barₜ) * ε
   ```

4. 条件 U-Net 接收 `xₜ`、`t` 和类别 `y`，预测加入的噪声 `ε`。
5. 使用预测噪声与真实噪声之间的均方误差训练模型。

推理时没有干净图片。模型从标准高斯噪声开始，默认执行 300 次反向扩散，最终
得到一张 `[-1, 1]` 范围的生成图片。CFG 将有条件和无条件噪声预测组合起来，
增强生成结果与类别的一致性。

## 文件结构

```text
image_diffusion/
├── config.py        # 所有超参数和路径配置
├── model.py         # 条件 U-Net、DDPM 数学和 EMA
├── main.py          # 数据、训练、checkpoint、TensorBoard 和推理入口
├── requirements.txt # 已验证的 Python 依赖版本
├── README.md
└── .gitignore       # 忽略数据集、checkpoint、生成图片和缓存
```

运行后还会产生以下目录，它们不会提交到 Git：

```text
image_diffusion/data/       # TorchVision 自动下载的 Fashion-MNIST
image_diffusion/outputs/    # checkpoint、CSV 指标和生成图片
../runs/                    # TensorBoard 日志，位置可在 config.py 修改
```

## 环境要求

- Python 3.11（其他受当前 PyTorch 支持的 Python 3 版本通常也可使用）
- 推荐使用支持 CUDA 的 NVIDIA GPU
- 默认配置已在 8GB RTX 4070 Laptop GPU 上验证
- CPU 也能运行，但完整训练和采样会明显更慢

安装依赖：

```bash
cd image_diffusion
pip install -r requirements.txt
```

如果需要特定 CUDA 版本，建议先按照
[PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)安装匹配的
`torch` 和 `torchvision`，再安装其余依赖。

## 训练

以下命令既可以在仓库根目录运行，也可以在 `image_diffusion/` 目录运行。README
中的示例假设当前位于仓库根目录。

首次训练会自动下载 Fashion-MNIST：

```bash
python image_diffusion/main.py train
```

默认设置包括：

- 50 epochs，batch size 128
- 300 个扩散时间步，cosine beta schedule
- 小型条件 U-Net，约 943 万参数
- AdamW，学习率 `2e-4`
- CUDA AMP 混合精度与梯度裁剪
- EMA 参数用于生成图片
- 10% 类别条件丢弃，用于训练 CFG 的无条件分支

为了快速检查训练链路，可限制全局优化步数：

```bash
python image_diffusion/main.py train --max-steps 1500
```

checkpoint 固定保存在：

```text
image_diffusion/outputs/latest.pt
```

它包含普通模型、EMA 模型、优化器、AMP GradScaler、训练进度、随机数状态、配置
和 TensorBoard 目录。断点续训：

```bash
python image_diffusion/main.py train \
  --resume image_diffusion/outputs/latest.pt
```

若在 `image_diffusion/` 目录运行，对应命令为：

```bash
python main.py train --resume outputs/latest.pt
```

## TensorBoard

训练会记录以下主要指标：

- 每个优化步骤和每个 epoch 的噪声预测 MSE
- 梯度范数、学习率、AMP scale 和 EMA decay
- CUDA 已分配、保留和峰值显存
- 十个类别的 EMA 生成预览
- 完整配置、模型参数量和类别顺序

TensorBoard 根目录由 `config.py` 中的 `tensorboard_dir` 配置，默认位于仓库根目录
的 `runs/`。每次全新训练创建独立的 `image_diffusion_<时间戳>_<进程号>` 子目录；
断点续训会继续使用 checkpoint 中记录的原目录。

在仓库根目录启动：

```bash
tensorboard --logdir runs --port 6006
```

然后访问 <http://localhost:6006>。

## 按类别生成图片

推理使用 EMA 模型。类别名必须精确匹配 Fashion-MNIST 官方英文名称，不执行
大小写转换、翻译或别名映射。

生成 16 张运动鞋：

```bash
python image_diffusion/main.py sample \
  --prompt Sneaker \
  --num-images 16
```

包含空格的类别需要加引号：

```bash
python image_diffusion/main.py sample \
  --prompt "Ankle boot" \
  --num-images 16
```

十个类别各生成 4 张：

```bash
python image_diffusion/main.py sample \
  --all-classes \
  --num-images 4
```

额外保存第一张图片的若干去噪阶段：

```bash
python image_diffusion/main.py sample \
  --prompt Sneaker \
  --num-images 4 \
  --save-trajectory
```

官方类别词及其顺序为：

```text
T-shirt/top
Trouser
Pullover
Dress
Coat
Sandal
Shirt
Sneaker
Bag
Ankle boot
```

运行以下命令也能查看可用类别和全部推理参数：

```bash
python image_diffusion/main.py sample --help
```

## 主要配置

所有配置集中在 `config.py` 的 `Config` dataclass 中。常用字段包括：

| 字段 | 默认值 | 含义 |
| --- | ---: | --- |
| `diffusion_steps` | 300 | 训练噪声阶段数和推理去噪步数 |
| `epochs` | 50 | 默认训练轮数 |
| `batch_size` | 128 | 单卡训练 batch size |
| `base_channels` | 64 | U-Net 基础通道数 |
| `learning_rate` | 2e-4 | AdamW 学习率 |
| `condition_dropout` | 0.1 | CFG 无条件训练概率 |
| `guidance_scale` | 3.0 | 默认 CFG 引导强度 |
| `ema_decay` | 0.9999 | EMA 目标衰减率，训练初期自动 warm-up |
| `tensorboard_dir` | `../runs` | TensorBoard 根目录 |

`--guidance-scale 0` 表示只使用无条件分支；数值越大通常越强调类别一致性，但过大
可能降低生成多样性。

## 输出文件

```text
outputs/latest.pt                    # 可续训 checkpoint
outputs/metrics.csv                  # 每个 epoch 的平均噪声 MSE
outputs/samples/epoch_*.png          # 训练期间十类预览
outputs/generated/<class>.png        # 指定类别生成结果
outputs/generated/*_trajectory.png   # 可选去噪过程图
```

checkpoint 和数据集体积较大，默认被 `.gitignore` 排除。GitHub 仓库只需提交源代码、
README、requirements 和 `.gitignore`。

