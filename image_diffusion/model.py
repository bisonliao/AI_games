"""条件 U-Net 与完整 DDPM 数学实现。

本文件只依赖 PyTorch，不引用 D3IL 的任何模块。实现思路与 D3IL 的扩散策略一致：

1. 预先计算 alpha、累计 alpha 和后验分布系数；
2. 训练时为 batch 中每张图独立随机抽取 t，并直接构造 x_t；
3. 网络监督目标是本次加入的标准高斯噪声；
4. 推理时从纯噪声开始，按 T-1 ... 0 逐步进行后验采样。
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """把整数扩散时间步编码为连续向量，公式与 Transformer 位置编码相同。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError("时间编码维度必须是大于等于 4 的偶数")
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # timesteps: [B]。先转 float，避免整数乘法截断。
        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10_000) * torch.arange(
                half_dim, device=timesteps.device, dtype=torch.float32
            ) / (half_dim - 1)
        )
        angles = timesteps.float()[:, None] * frequencies[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ResidualBlock(nn.Module):
    """带 FiLM 条件注入的二维残差块。

    时间编码与类别编码相加形成 ``condition``。该向量被投影成 scale 和 shift，
    逐通道调制图像特征，使同一 U-Net 能处理不同噪声阶段和不同服装类别。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.condition_projection = nn.Linear(condition_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

        # 让残差分支初始接近 0，训练开始时网络更稳定。
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        hidden = self.conv1(F.silu(self.norm1(x)))

        # [B, 2C] -> 两个 [B, C, 1, 1]，广播到空间维度。
        scale, shift = self.condition_projection(condition).chunk(2, dim=1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]

        hidden = self.norm2(hidden) * (1.0 + scale) + shift
        hidden = self.conv2(self.dropout(F.silu(hidden)))
        return residual + hidden


class SpatialSelfAttention(nn.Module):
    """在 7x7 特征图上使用的轻量多头自注意力。"""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("注意力通道数必须能被 head 数整除")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(
            batch, 3, self.num_heads, self.head_dim, height * width
        )
        query, key, value = qkv.unbind(dim=1)

        # attention[b, head, query_pixel, key_pixel]
        attention = torch.einsum("bhdn,bhdm->bhnm", query, key)
        attention = (attention / math.sqrt(self.head_dim)).softmax(dim=-1)
        hidden = torch.einsum("bhnm,bhdm->bhdn", attention, value)
        hidden = hidden.reshape(batch, channels, height, width)
        return x + self.projection(hidden)


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # kernel=4、stride=2：28 -> 14，14 -> 7。
        self.conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class ConditionalUNet(nn.Module):
    """为 28x28 灰度图设计的类别条件 U-Net。"""

    def __init__(
        self,
        image_channels: int = 1,
        base_channels: int = 64,
        channel_multipliers: tuple[int, int, int] = (1, 2, 4),
        num_classes: int = 10,
        condition_dim: int = 256,
        num_res_blocks: int = 2,
        attention_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_res_blocks != 2:
            raise ValueError("本教学实现固定每层两个残差块，以保持结构直观")
        if len(channel_multipliers) != 3:
            raise ValueError("当前 U-Net 固定为 28、14、7 三个分辨率层级")

        c1, c2, c3 = (
            base_channels * multiplier for multiplier in channel_multipliers
        )
        if any(channels % 8 != 0 for channels in (c1, c2, c3)):
            raise ValueError("各层通道数必须能被 GroupNorm 的 8 个组整除")
        self.num_classes = num_classes
        self.null_class_id = num_classes

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(condition_dim),
            nn.Linear(condition_dim, condition_dim * 4),
            nn.SiLU(),
            nn.Linear(condition_dim * 4, condition_dim),
        )
        # 额外一个 embedding 对应“无类别条件”，用于 CFG。
        self.class_embedding = nn.Embedding(num_classes + 1, condition_dim)

        self.input_conv = nn.Conv2d(image_channels, c1, 3, padding=1)

        self.encoder_28 = nn.ModuleList(
            [
                ResidualBlock(c1, c1, condition_dim, dropout),
                ResidualBlock(c1, c1, condition_dim, dropout),
            ]
        )
        self.down_28_to_14 = Downsample(c1, c2)
        self.encoder_14 = nn.ModuleList(
            [
                ResidualBlock(c2, c2, condition_dim, dropout),
                ResidualBlock(c2, c2, condition_dim, dropout),
            ]
        )
        self.down_14_to_7 = Downsample(c2, c3)
        self.encoder_7 = nn.ModuleList(
            [
                ResidualBlock(c3, c3, condition_dim, dropout),
                ResidualBlock(c3, c3, condition_dim, dropout),
            ]
        )
        self.low_resolution_attention = SpatialSelfAttention(c3, attention_heads)

        self.middle_block1 = ResidualBlock(c3, c3, condition_dim, dropout)
        self.middle_attention = SpatialSelfAttention(c3, attention_heads)
        self.middle_block2 = ResidualBlock(c3, c3, condition_dim, dropout)

        self.up_7_to_14 = Upsample(c3, c2)
        self.decoder_14 = nn.ModuleList(
            [
                ResidualBlock(c2 + c2, c2, condition_dim, dropout),
                ResidualBlock(c2, c2, condition_dim, dropout),
            ]
        )
        self.up_14_to_28 = Upsample(c2, c1)
        self.decoder_28 = nn.ModuleList(
            [
                ResidualBlock(c1 + c1, c1, condition_dim, dropout),
                ResidualBlock(c1, c1, condition_dim, dropout),
            ]
        )

        self.output_norm = nn.GroupNorm(8, c1)
        self.output_conv = nn.Conv2d(c1, image_channels, 3, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    @staticmethod
    def _run_blocks(
        blocks: Iterable[ResidualBlock],
        x: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        for block in blocks:
            x = block(x, condition)
        return x

    def forward(
        self,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """预测 ``noisy_images`` 中的噪声，输出形状与输入完全相同。"""

        if noisy_images.ndim != 4:
            raise ValueError("图像张量必须是 [B, C, H, W]")
        if timesteps.shape != labels.shape or timesteps.ndim != 1:
            raise ValueError("timesteps 和 labels 都必须是形状 [B] 的向量")

        condition = self.time_embedding(timesteps) + self.class_embedding(labels)

        hidden = self.input_conv(noisy_images)
        hidden = self._run_blocks(self.encoder_28, hidden, condition)
        skip_28 = hidden

        hidden = self.down_28_to_14(hidden)
        hidden = self._run_blocks(self.encoder_14, hidden, condition)
        skip_14 = hidden

        hidden = self.down_14_to_7(hidden)
        hidden = self._run_blocks(self.encoder_7, hidden, condition)
        hidden = self.low_resolution_attention(hidden)

        hidden = self.middle_block1(hidden, condition)
        hidden = self.middle_attention(hidden)
        hidden = self.middle_block2(hidden, condition)

        hidden = self.up_7_to_14(hidden)
        hidden = torch.cat([hidden, skip_14], dim=1)
        hidden = self._run_blocks(self.decoder_14, hidden, condition)

        hidden = self.up_14_to_28(hidden)
        hidden = torch.cat([hidden, skip_28], dim=1)
        hidden = self._run_blocks(self.decoder_28, hidden, condition)

        return self.output_conv(F.silu(self.output_norm(hidden)))


def _extract(coefficients: torch.Tensor, timesteps: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """为 batch 中每个样本抽取其时间步系数，并扩展成可广播形状。"""

    batch_size = timesteps.shape[0]
    values = coefficients.gather(0, timesteps)
    return values.reshape(batch_size, *((1,) * (len(shape) - 1)))


def cosine_beta_schedule(
    timesteps: int,
    schedule_s: float = 0.008,
) -> torch.Tensor:
    """Nichol & Dhariwal cosine 噪声调度，与 D3IL 使用的公式一致。"""

    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    cumulative_alpha = torch.cos(
        ((x / timesteps) + schedule_s) / (1.0 + schedule_s) * math.pi * 0.5
    ).square()
    cumulative_alpha = cumulative_alpha / cumulative_alpha[0]
    betas = 1.0 - cumulative_alpha[1:] / cumulative_alpha[:-1]
    return betas.clamp(0.0, 0.999).float()


class GaussianDiffusion(nn.Module):
    """DDPM 的前向加噪、训练损失和反向采样过程。"""

    def __init__(self, timesteps: int = 300, schedule_s: float = 0.008) -> None:
        super().__init__()
        self.timesteps = timesteps

        betas = cosine_beta_schedule(timesteps, schedule_s)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=alphas.dtype), alphas_cumprod[:-1]], dim=0
        )

        # 前向闭式采样 q(x_t | x_0) 所需系数。
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt()
        )
        self.register_buffer("sqrt_recip_alphas_cumprod", (1.0 / alphas_cumprod).sqrt())
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", (1.0 / alphas_cumprod - 1.0).sqrt()
        )

        # 后验 q(x_{t-1} | x_t, x_0) 所需系数。
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped",
            posterior_variance.clamp(min=1e-20).log(),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev)
            * alphas.sqrt()
            / (1.0 - alphas_cumprod),
        )

    def q_sample(
        self,
        clean_images: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """直接构造任意时间步的 x_t，不需要逐步执行前向扩散。"""

        if noise is None:
            noise = torch.randn_like(clean_images)
        clean_coefficient = _extract(
            self.sqrt_alphas_cumprod, timesteps, clean_images.shape
        )
        noise_coefficient = _extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, clean_images.shape
        )
        return clean_coefficient * clean_images + noise_coefficient * noise

    def training_loss(
        self,
        model: ConditionalUNet,
        clean_images: torch.Tensor,
        labels: torch.Tensor,
        condition_dropout: float,
    ) -> torch.Tensor:
        """构造一个 batch 的噪声监督样本并返回均方误差。"""

        batch_size = clean_images.shape[0]
        timesteps = torch.randint(
            0, self.timesteps, (batch_size,), device=clean_images.device
        )
        noise = torch.randn_like(clean_images)
        noisy_images = self.q_sample(clean_images, timesteps, noise)

        # 随机把一部分标签替换为 null，使同一网络同时学到有条件和无条件预测。
        if condition_dropout > 0.0:
            drop_mask = torch.rand(batch_size, device=labels.device) < condition_dropout
            labels = labels.clone()
            labels[drop_mask] = model.null_class_id

        predicted_noise = model(noisy_images, timesteps, labels)
        return F.mse_loss(predicted_noise, noise)

    def predict_clean_from_noise(
        self,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        predicted_noise: torch.Tensor,
    ) -> torch.Tensor:
        """根据 x_t 和预测噪声反推出当前对 x_0 的估计。"""

        return (
            _extract(self.sqrt_recip_alphas_cumprod, timesteps, noisy_images.shape)
            * noisy_images
            - _extract(
                self.sqrt_recipm1_alphas_cumprod, timesteps, noisy_images.shape
            )
            * predicted_noise
        )

    def q_posterior(
        self,
        clean_prediction: torch.Tensor,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算反向一步所需的后验均值与对数方差。"""

        posterior_mean = (
            _extract(self.posterior_mean_coef1, timesteps, noisy_images.shape)
            * clean_prediction
            + _extract(self.posterior_mean_coef2, timesteps, noisy_images.shape)
            * noisy_images
        )
        posterior_log_variance = _extract(
            self.posterior_log_variance_clipped, timesteps, noisy_images.shape
        )
        return posterior_mean, posterior_log_variance

    def p_mean_variance(
        self,
        model: ConditionalUNet,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        guidance_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """使用 CFG 预测噪声，再得到 p(x_{t-1}|x_t) 的参数。"""

        # 把有条件/无条件样本拼成一个 batch，只进行一次 U-Net forward。
        null_labels = torch.full_like(labels, model.null_class_id)
        combined_images = torch.cat([noisy_images, noisy_images], dim=0)
        combined_timesteps = torch.cat([timesteps, timesteps], dim=0)
        combined_labels = torch.cat([null_labels, labels], dim=0)
        noise_unconditional, noise_conditional = model(
            combined_images, combined_timesteps, combined_labels
        ).chunk(2, dim=0)
        predicted_noise = noise_unconditional + guidance_scale * (
            noise_conditional - noise_unconditional
        )

        clean_prediction = self.predict_clean_from_noise(
            noisy_images, timesteps, predicted_noise
        ).clamp(-1.0, 1.0)
        posterior_mean, posterior_log_variance = self.q_posterior(
            clean_prediction, noisy_images, timesteps
        )
        return posterior_mean, posterior_log_variance, clean_prediction

    def p_sample(
        self,
        model: ConditionalUNet,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """从 x_t 采样 x_{t-1}；当 t=0 时不再添加随机噪声。"""

        mean, log_variance, _ = self.p_mean_variance(
            model, noisy_images, timesteps, labels, guidance_scale
        )
        fresh_noise = torch.randn_like(noisy_images)
        nonzero_mask = (timesteps != 0).float().reshape(
            noisy_images.shape[0], *((1,) * (noisy_images.ndim - 1))
        )
        return mean + nonzero_mask * (0.5 * log_variance).exp() * fresh_noise

    @torch.no_grad()
    def sample(
        self,
        model: ConditionalUNet,
        labels: torch.Tensor,
        image_shape: tuple[int, int, int],
        guidance_scale: float,
        return_trajectory: bool = False,
        trajectory_frames: int = 10,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """从纯噪声生成图像，可选返回若干等间隔的中间去噪结果。"""

        model.eval()
        batch_size = labels.shape[0]
        images = torch.randn(
            (batch_size, *image_shape), device=labels.device, dtype=torch.float32
        )

        trajectory: list[torch.Tensor] = []
        capture_steps: set[int] = set()
        if return_trajectory:
            if trajectory_frames < 2:
                raise ValueError("trajectory_frames 至少为 2")
            trajectory.append(images.detach().cpu())
            capture_steps = set(
                torch.linspace(
                    self.timesteps - 1,
                    0,
                    steps=trajectory_frames - 1,
                ).round().long().tolist()
            )

        for step in reversed(range(self.timesteps)):
            timesteps = torch.full(
                (batch_size,), step, device=labels.device, dtype=torch.long
            )
            images = self.p_sample(
                model, images, timesteps, labels, guidance_scale
            )
            if return_trajectory and step in capture_steps:
                trajectory.append(images.detach().cpu())

        images = images.clamp(-1.0, 1.0)
        if return_trajectory:
            return images, trajectory
        return images


class ExponentialMovingAverage:
    """维护一份平滑参数副本；采样使用它，训练模型本身继续正常更新。

    固定使用 0.9999 会让训练初期的 EMA 长时间停留在随机初始化附近。这里采用
    常见的 warm-up：刚开始让 EMA 快速跟随，更新次数增加后逐渐逼近目标 decay。
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.num_updates = 0
        self.last_decay = 0.0
        self.averaged_model = copy.deepcopy(model).eval()
        self.averaged_model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        warmup_decay = (1.0 + self.num_updates) / (10.0 + self.num_updates)
        effective_decay = min(self.decay, warmup_decay)
        self.last_decay = effective_decay

        model_parameters = dict(model.named_parameters())
        for name, averaged_parameter in self.averaged_model.named_parameters():
            source = model_parameters[name]
            averaged_parameter.mul_(effective_decay).add_(
                source, alpha=1.0 - effective_decay
            )

        # 当前模型没有随训练变化的 buffer，但同步它们可避免以后扩展时踩坑。
        model_buffers = dict(model.named_buffers())
        for name, averaged_buffer in self.averaged_model.named_buffers():
            averaged_buffer.copy_(model_buffers[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.averaged_model.state_dict()

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        num_updates: int = 0,
    ) -> None:
        self.averaged_model.load_state_dict(state_dict)
        self.num_updates = num_updates
        warmup_decay = (1.0 + num_updates) / (10.0 + num_updates)
        self.last_decay = min(self.decay, warmup_decay)

