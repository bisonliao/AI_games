"""卷积条件 VAE：尽量把公式与代码一一对应，便于阅读和修改。"""

import torch
from torch import nn
from torch.nn import functional as F


# 顺序就是 FashionMNIST 的数字标签，不做模糊匹配或自然语言理解。
ENGLISH_LABELS = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
CHINESE_LABELS = (
    "T恤/上衣", "裤子", "套头衫", "连衣裙", "外套",
    "凉鞋", "衬衫", "运动鞋", "包", "短靴",
)
LABEL_TO_ID = {
    name: index
    for names in (ENGLISH_LABELS, CHINESE_LABELS)
    for index, name in enumerate(names)
}


def label_to_id(text: str) -> int:
    """只接受对照表中的完整名称，包括大小写和标点。"""
    if text not in LABEL_TO_ID:
        choices = "、".join(
            f"{english}（{chinese}）"
            for english, chinese in zip(ENGLISH_LABELS, CHINESE_LABELS)
        )
        raise ValueError(f"未知标签 {text!r}。合法标签：{choices}")
    return LABEL_TO_ID[text]


class ConditionalVAE(nn.Module):
    """q(z|x,y) 学习如何编码；p(x|z,y) 学习如何根据类别生成。"""

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim 必须大于 0")
        self.latent_dim = latent_dim
        self.num_classes = len(ENGLISH_LABELS)

        self.encoder_conv = nn.Sequential(
            # [B, 1, 28, 28] -> [B, 32, 14, 14] -> [B, 64, 7, 7]
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # one-hot 标签与图像特征拼接，让近似后验也知道类别 y。
        self.encoder_fc = nn.Sequential(
            nn.Linear(64 * 7 * 7 + self.num_classes, 256), nn.ReLU(),
        )
        self.mu_head = nn.Linear(256, latent_dim)
        self.logvar_head = nn.Linear(256, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + self.num_classes, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            # [B, 64, 7, 7] -> [B, 32, 14, 14] -> [B, 1, 28, 28]
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            # 此处不加 sigmoid，训练时用更稳定的 BCEWithLogits。
        )

    def one_hot(self, labels: torch.Tensor) -> torch.Tensor:
        return F.one_hot(labels, num_classes=self.num_classes).float()

    def encode(self, images: torch.Tensor, labels: torch.Tensor):
        features = self.encoder_conv(images)
        hidden = self.encoder_fc(torch.cat((features, self.one_hot(labels)), dim=1))
        # 对角高斯 q(z|x,y) = N(mu, diag(exp(logvar)))。
        # 网络输出 log(方差)，避免直接预测可能为负的方差。
        return self.mu_head(hidden), self.logvar_head(hidden)

    @staticmethod
    def reparameterize(mu, logvar, generator=None):
        # epsilon 与参数无关；随机采样后，梯度仍能沿 mu/std 回传。
        # std = sqrt(var) = exp(0.5 * logvar)。不要误写成 exp(logvar)。
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn(std.shape, device=std.device, dtype=std.dtype, generator=generator)
        return mu + std * epsilon

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder_fc(torch.cat((z, self.one_hot(labels)), dim=1))
        return self.decoder_conv(hidden.reshape(-1, 64, 7, 7))

    def forward(
        self, images, labels, *, sample=True, generator=None,
    ):
        mu, logvar = self.encode(images, labels)
        # 训练/ELBO 评测时采样；可视化重建时取均值，便于稳定比较。
        z = self.reparameterize(mu, logvar, generator) if sample else mu
        return self.decode(z, labels), mu, logvar

    def generate(self, labels: torch.Tensor, *, generator=None) -> torch.Tensor:
        # 生成阶段从先验 p(z)=N(0,I) 直接抽潜变量，因此不需要输入图片或 Encoder。
        # torch.randn 的数值默认就是均值 0、标准差 1 的标准正态随机数；这里的
        # shape 只决定抽多少个数、如何排列，不负责设置分布参数。每一行是一个
        # latent_dim 维 z，和 labels 中同一行的类别条件配对；各维独立采样。
        # generator 是 PyTorch 的随机数生成器（RNG）状态，不是模型的一部分，
        # 也不会改变分布的均值/标准差。传入它可以让采样使用独立随机数序列，
        # 并通过固定 seed 复现结果；不传则使用 PyTorch 当前的全局随机数状态。
        # 本项目的调用方：evaluate.py 用 --seed 创建 generator；train.py 为
        # TensorBoard 固定生成图使用 seed=2026。创建 generator 时要与 labels
        # 所在设备一致，例如 CUDA labels 要配 torch.Generator(device=device)。
        z = torch.randn(
            len(labels), self.latent_dim, device=labels.device, generator=generator,
        )
        return self.decode(z, labels).sigmoid()


def vae_loss(
    logits,
    images,
    mu,
    logvar,
    beta: float = 1.0,
):
    """返回 batch 平均总损失、重建 BCE 和解析 KL。

    这里的 BCE 不是因为“像素是二分类标签”，也不是随意选的距离函数；
    它是对 Decoder 所假设的像素概率模型计算负对数似然。具体采用什么
    重建损失，取决于我们假设 p(x|z,y) 是什么分布。
    """
    # Decoder 对每个像素输出一个 logit。把像素看成条件独立的 Bernoulli
    # 随机变量时，sigmoid(logit) 就是该像素取值为 1（白色）的概率 p_i。
    # 一张图的条件似然因此是各像素 Bernoulli 似然的乘积；取负对数后，
    # 乘积变成逐像素 BCE 之和。这正是负 ELBO 中的重建负对数似然
    # -log p(x|z,y)，而非把 BCE 当成“适用于二分类的距离”硬套到图像上。
    #
    # FashionMNIST 是 [0,1] 灰度图，并非严格的 0/1 二值图。这里直接把
    # 灰度强度当成 BCE 的软目标，是 MNIST 类 VAE 常用的简化做法；严格说，
    # 它是对 Bernoulli 像素模型的近似。若先把像素二值化，Bernoulli 假设
    # 更直接；若要把连续灰度值建模得更严谨，可考虑连续 Bernoulli 等模型。
    #
    # 用 BCEWithLogits 而不是先 sigmoid 再算 BCE：它在内部以数值稳定的
    # 方式合并 sigmoid 和 BCE。reduction="none" 先保留每个像素的损失，
    # flatten(1).sum(1) 对每张图的 784 个像素求和（对应独立像素对数似然
    # 的求和），最后 mean() 才对 batch 求平均，与下面按 latent 维求和的
    # KL 使用一致的“每张图先求和、再对 batch 平均”尺度。
    reconstruction = F.binary_cross_entropy_with_logits(
        logits, images, reduction="none",
    ).flatten(1).sum(1).mean()

    # MSE 当然也可以用，但那代表另一种概率假设：若 p(x|z,y) 是固定方差
    # 的高斯分布，则其负对数似然与平方误差成正比（还差一个常数项）。
    # 所以 BCE 和 MSE 的差别不只是“哪个距离更直观”，而是 Bernoulli 与
    # Gaussian 像素模型的选择；实际效果取决于数据和建模设定，没有普遍更好。

    # KL(q(z|x,y) || N(0,I)) 有解析解，无需额外采样估计。
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
    return {
        "loss": reconstruction + beta * kl,
        "reconstruction": reconstruction,
        "kl": kl,
    }
