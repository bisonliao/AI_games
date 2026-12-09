# CVAE 原理与常见疑问

## CVAE 在做什么

条件变分自编码器（CVAE）学习在给定条件时生成数据。本项目的条件是 FashionMNIST 类别标签：Encoder 和 Decoder 都接收标签，使潜变量表示图像在类别内部的变化。

Encoder 根据训练图像和标签，输出潜变量条件分布的均值与对数方差：

$$
q_{\phi}(z\mid x,y)=\mathcal{N}\!\left(\mu_{\phi}(x,y),\operatorname{diag}(\sigma_{\phi}^{2}(x,y))\right)
$$

训练时从这个分布采样潜变量。由于均值和方差由输入决定，采出的潜变量一般不服从标准正态。重参数化把随机性放进独立噪声中，让梯度可以传回 Encoder：

$$
z=\mu_{\phi}(x,y)+\sigma_{\phi}(x,y)\odot\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I)
$$

Decoder 根据潜变量和标签预测图像分布：

$$
p_{\theta}(x\mid z,y)
$$

训练目标是让重建准确，同时让 Encoder 输出的分布接近标准正态先验：

$$
\mathcal{L}=\mathcal{L}_{\mathrm{recon}}+\beta\,D_{\mathrm{KL}}\!\left(q_{\phi}(z\mid x,y)\,\|\,p(z)\right),\qquad p(z)=\mathcal{N}(0,I)
$$

本项目的重建项是像素 BCE；KL 项有解析形式：

$$
D_{\mathrm{KL}}\!\left(q_{\phi}\,\|\,\mathcal{N}(0,I)\right)
=-\frac{1}{2}\sum_j\left(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\right)
$$

## 为什么生成时可以从标准正态采样

标准正态先验不是推理阶段才引入的，它从训练开始就在目标函数中。训练时 Decoder 使用 Encoder 产生的潜变量学习重建，KL 项则鼓励这些条件分布靠近先验。生成时按模型的生成过程先采潜变量，再结合类别交给 Decoder：

$$
z\sim p(z)=\mathcal{N}(0,I),\qquad x\sim p_{\theta}(x\mid z,y)
$$

Encoder 输出的分布不保证严格等于标准正态；KL 是重建与先验匹配之间的权衡。因此实际生成仍可能模糊或类别混淆。更精确地说，训练目标逐样本约束条件后验与先验的差异，并不保证所有 Encoder 输出混合后的总体分布严格等于先验。

## 为什么训练时需要 Encoder

训练数据给出了图像和类别，却没有给出每张图对应的潜变量。Encoder 学习根据图像和类别找到有助于重建的潜变量分布，从而让训练样本与潜空间位置建立联系。若只把互不相关的随机潜变量和训练图像配对，潜变量就不携带对应图像的信息，Decoder 难以学会用它表达同类图像之间的差异。

Encoder 是 VAE 训练时近似推断潜变量的工具，不是生成时的必需组件。VAE 用它近似“给定观测图像后，哪些潜变量可能生成该图”，以便优化模型；生成时没有待解释的输入图像，直接从先验采样即可。其他生成模型也可以不使用 Encoder，但通常会采用不同的训练目标或推断方法。

## 代码中的随机数生成器

代码里的 `torch.randn` 按默认设置采样均值为零、方差为一的正态随机数；形状只决定采样多少个数以及如何排列。传给它的 `generator` 是 PyTorch 随机数生成器状态，用于控制随机数序列和复现结果，不会设置或改变分布参数。本项目在评测生成时用命令行 seed 创建它，在训练过程记录生成图时使用固定 seed。
