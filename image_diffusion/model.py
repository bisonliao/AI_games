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
    """把整数时间步编码为连续向量，公式与 Transformer 位置编码相同。

    原理：用多组不同频率的 sin/cos 表示同一个 t，类似用多个不同精度的“时钟”
    共同标记位置。特点是编码本身没有可训练参数，且相邻时间步的表示平滑变化。
    价值：让 U-Net 知道当前噪声有多强，从而在早期做粗粒度去噪、后期恢复细节。
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError("时间编码维度必须是大于等于 4 的偶数")
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # timesteps: [B]。指数间隔的 frequencies 同时覆盖慢变化和快变化频率。
        # 先把 t 转 float，避免整数运算截断 sin/cos 的连续相位。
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

    原理：卷积分支学习对输入特征的“修正量”，最后与 shortcut 相加，而不是从头
    重建整份特征。shortcut 为梯度提供直接通路，使深层网络更容易优化。

    特点：GroupNorm 不依赖 batch 统计量，适合扩散模型常见的小 batch；SiLU 平滑，
    Dropout 抑制过拟合。输入输出通道不同时，用 1x1 卷积对齐 shortcut。

    时间编码与类别编码相加形成 ``condition``。该向量被投影成 scale 和 shift，
    通过 FiLM 逐通道调制归一化特征。它让同一组卷积参数能随时间步和服装类别
    改变处理方式，而不必为每个条件准备一套网络。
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
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1) #HW尺寸不变的卷积
        self.condition_projection = nn.Linear(condition_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1) #HW尺寸不变的卷积
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

        # 第二个卷积零初始化后，模块初始近似 shortcut（恒等映射），再逐渐学会
        # 有用的修正量，避免随机残差在训练开始时破坏已有特征。
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # 输入的物理意义与尺寸：
        #   x: [B, C_in, H, W]，是 B 张含噪 Fashion-MNIST 图片在当前 U-Net
        #      层的空间特征，不一定还是可直接观看的灰度图。例如编码器三层常见为
        #      [B,64,28,28]、[B,128,14,14]、[B,256,7,7]。
        #   condition: [B,256]，每张图一个全局条件向量，由“当前扩散时间步嵌入”
        #      与“服装类别嵌入”相加得到。例如它同时表达：这张图目标是 Sneaker，
        #      并且当前处在噪声很强的第 250 步。它没有 H、W，不表示像素位置。

        # shortcut 保留原特征；若 C_in != C_out，1x1 卷积只对齐通道数，H、W 不变。
        residual = self.skip(x)
        # GroupNorm -> SiLU -> 3x3 卷积提取局部纹理，并把通道变为 C_out：
        # [B,C_in,H,W] -> [B,C_out,H,W]。
        hidden = self.conv1(F.silu(self.norm1(x)))

        # FiLM 条件注入的完整尺寸变化：
        #   [B,256] --Linear--> [B,2*C_out]
        #            --chunk--> scale [B,C_out] + shift [B,C_out]
        # Linear 学习“某个类别、某个时间步应该怎样调节每个特征通道”。前一半是
        # 乘法强度 scale，后一半是加法偏置 shift。这里的 2 表示两组参数，不是
        # 图片的二维空间维度。
        scale, shift = self.condition_projection(condition).chunk(2, dim=1)

        # [B,C_out] -> [B,C_out,1,1] 只是插入两个长度为 1 的 H、W 轴，参数值
        # 没有被复制或学习成一张特征图。随后 PyTorch 广播为 [B,C_out,H,W]：
        # 同一张图、同一通道的所有像素共享一个 scale/shift，不同图片和通道则不同。
        # 例如 Sneaker 条件可以整体增强“鞋底/轮廓”相关通道，抑制“衣袖”相关通道；
        # 像素具体位于哪里仍由 hidden 的二维空间结构和卷积/注意力负责。
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]

        # 先把 hidden 按通道标准化，再做 (1+scale)*hidden+shift。
        # 写成 1+scale 可让 scale=0 时保持原归一化特征，训练初期更稳定。
        hidden = self.norm2(hidden) * (1.0 + scale) + shift
        # 第二次非线性、Dropout 和卷积产生“修正量”，最后加回 shortcut。
        # 输出尺寸为 [B,C_out,H,W]，空间分辨率在残差块内部始终不变。
        hidden = self.conv2(self.dropout(F.silu(hidden)))
        return residual + hidden


class SpatialSelfAttention(nn.Module):
    """在 7x7 特征图上使用的轻量多头空间自注意力。

    它与 NLP 自注意力本质相同，只是 token 的来源不同：

    - NLP 输入通常是 ``[B, N, C]``：N 个单词，每个单词用 C 维向量表示；
    - 此处输入是 ``[B, C, H, W]``：H×W 个空间位置，每个位置用 C 个通道表示；
    - 计算注意力前把 H、W 展平为 ``N=H×W``，计算后再还原成二维网格。

    这里 7x7 网格中的一个“位置”不是原图的单个灰度像素，而是经过卷积和两次
    降采样后的特征单元，已经概括了原图的一片区域。Query 与 Key 的相似度决定
    每个区域应从其他区域的 Value 中读取多少信息。因此卷积负责局部模式，注意力
    可一步连接远距离区域，有利于保持鞋头/鞋跟、左右衣袖等整体结构一致。

    多个 head 能并行学习不同关系；注意力成本随像素数平方增长，因此只放在 7x7
    低分辨率层，以较小显存获得全局感受野。输出使用残差连接并零初始化投影，
    让模块从近似恒等映射开始，保持训练稳定。
    """

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("注意力通道数必须能被 head 数整除")
        self.num_heads = num_heads
        # 把 C 个通道平均分给多个 head。以 C=256、head=4 为例，每个 head
        # 使用 64 维子空间，可分别学习轮廓、对称性、部件搭配等不同关系。
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(8, channels)
        # 1x1 卷积等价于对每个空间位置的 C 维向量应用同一个 Linear(C,3C)：
        # 不混合相邻位置，只为该位置一次性生成 Query、Key、Value 三组向量。
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        # 多个 head 拼回 C 个通道后，再用 1x1 卷积融合各 head 的信息。
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        # 零初始化使注意力分支初始输出为 0，整个模块初始近似 x -> x；训练稳定后
        # 再逐渐学会使用全局关系。
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]。在本项目的典型调用中为 [B,256,7,7]：
        # B 张图片，每张图有 7×7=49 个空间 token，每个 token 是 256 维特征。
        batch, channels, height, width = x.shape

        # GroupNorm 不改变尺寸；qkv 的 1x1 卷积把通道 C 扩为 3C：
        # [B,C,H,W] -> [B,3C,H,W]，分别存放所有位置的 Q、K、V。
        qkv = self.qkv(self.norm(x))

        # 把二维网格 H×W 展平为长度 N 的“序列”，同时拆出 Q/K/V 和多个 head：
        # [B,3C,H,W] -> [B,3,heads,head_dim,N]
        # 其中 C=heads*head_dim，N=H*W。以默认值为例：
        # [B,768,7,7] -> [B,3,4,64,49]。
        # 展平只改变张量视图，固定顺序通常是逐行排列：(0,0),(0,1),...,(6,6)；
        # 空间位置没有丢失，计算结束后会按同一顺序还原。
        qkv = qkv.reshape(
            batch, 3, self.num_heads, self.head_dim, height * width
        )
        # 每个张量形状均为 [B,heads,head_dim,N]，默认是 [B,4,64,49]。
        query, key, value = qkv.unbind(dim=1)

        # 对每个 head，计算任意两个空间 token 的 Q·K 相似度：
        #   query [B,h,d,N] × key [B,h,d,N]
        #       -> attention [B,h,N,N]
        # 默认得到 [B,4,49,49]。attention[b,h,n,m] 表示：第 n 个查询位置
        # 应该关注第 m 个位置多少。它包括远距离位置，而不是只看相邻像素。
        attention = torch.einsum("bhdn,bhdm->bhnm", query, key)

        # 除以 sqrt(head_dim) 防止维度较大时点积过大、softmax 饱和；沿最后一个
        # 维度 m 做 softmax 后，每个查询位置对全部 49 个位置的权重之和为 1。
        attention = (attention / math.sqrt(self.head_dim)).softmax(dim=-1)

        # 用注意力权重对所有位置的 Value 加权求和：
        #   attention [B,h,N,N] × value [B,h,d,N]
        #       -> hidden [B,h,d,N]
        # 因而输出位置 n 不再只含自身信息，而是按相关性汇总了整张图的特征。
        hidden = torch.einsum("bhnm,bhdm->bhdn", attention, value)

        # 拼回所有 head，并按原展平顺序恢复二维网格：
        # [B,h,d,N] -> [B,C,H,W]，默认 [B,4,64,49] -> [B,256,7,7]。
        hidden = hidden.reshape(batch, channels, height, width)

        # projection 融合各 head，残差加回原 x。模块输入输出尺寸完全相同；
        # 注意力只更新每个位置“包含什么信息”，不改变 7x7 的空间布局。
        return x + self.projection(hidden)


class Downsample(nn.Module):
    """用可学习的步幅卷积把宽高减半并增加通道数。

    空间分辨率降低会扩大后续神经元的感受野，把局部笔画逐步压缩成服装轮廓等
    高层语义；增加通道则为这些抽象特征提供更多表示容量。
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # kernel=4、stride=2：28 -> 14，14 -> 7。
        self.conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """先最近邻放大，再用卷积融合邻域并调整通道数。

    它把低分辨率语义逐步还原到像素空间。相比转置卷积，“插值 + 普通卷积”更
    直观，也较少产生棋盘格伪影；真正的细节还会由 U-Net 跳跃连接补充。
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class ConditionalUNet(nn.Module):
    """为 28x28 灰度图设计的类别条件 U-Net 噪声预测器。

    如果忽略神经网络内部细节，可以把整个类理解成一个黑盒函数：

    ``(noisy_images, timesteps, labels) -> predicted_noise``

    - ``noisy_images``：当前扩散阶段的含噪图片，形状 ``[B,C,H,W]``；
    - ``timesteps``：batch 中每张图片所处的噪声阶段，形状 ``[B]``；
    - ``labels``：希望生成的 Fashion-MNIST 类别编号，形状 ``[B]``；
    - ``predicted_noise``：网络估计每张含噪图片中包含的高斯噪声，形状与
      ``noisy_images`` 完全相同，也是 ``[B,C,H,W]``。

    这个类只负责“看图、看时间步、看类别，然后预测噪声”。它不负责给干净图片
    加噪，也不负责从纯噪声循环300次生成最终图片；训练样本构造、损失计算以及
    反向扩散采样由 ``GaussianDiffusion`` 负责。两者结合才构成完整的 DDPM。

    U-Net 呈对称的 U 形：编码器通过 28→14→7 的降采样扩大感受野、提炼语义；
    中间层用残差块和注意力处理全局结构；解码器再逐级上采样恢复空间分辨率。
    同分辨率的 skip connection 把编码器细节直接交给解码器，避免压缩过程中丢失
    边缘和纹理。这种“全局语义 + 局部细节”结构很适合逐像素噪声预测。

    时间嵌入说明当前噪声强度，类别嵌入说明要生成哪种服装；二者相加后通过 FiLM
    注入所有残差块。网络输出与图片同形状，但含义是每个像素的噪声估计，不是
    最终图片；DDPM 再利用该噪声估计计算下一步的含噪图片。
    """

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
        # 类别 embedding 是可学习查找表。额外的 null 类别表示“不给类别信息”，
        # 让同一个网络同时具备有条件和无条件预测能力，供 CFG 在推理时组合。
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
        """执行黑盒映射 ``(含噪图片, 时间步, 类别) -> 同尺寸预测噪声``。

        以默认 Fashion-MNIST batch 为例：
        ``[128,1,28,28] + [128] + [128] -> [128,1,28,28]``。
        """

        if noisy_images.ndim != 4:
            raise ValueError("图像张量必须是 [B, C, H, W]")
        if timesteps.shape != labels.shape or timesteps.ndim != 1:
            raise ValueError("timesteps 和 labels 都必须是形状 [B] 的向量")

        # 两种全局条件投影到相同空间后相加，得到每张图独有的 condition。
        condition = self.time_embedding(timesteps) + self.class_embedding(labels)

        # 编码器：分辨率越低、通道越多，表示从局部像素逐渐转向整体语义。
        hidden = self.input_conv(noisy_images)
        hidden = self._run_blocks(self.encoder_28, hidden, condition)
        # 保存高分辨率细节，稍后跳连到对应的解码器层。
        skip_28 = hidden

        hidden = self.down_28_to_14(hidden)
        hidden = self._run_blocks(self.encoder_14, hidden, condition)
        skip_14 = hidden

        hidden = self.down_14_to_7(hidden)
        hidden = self._run_blocks(self.encoder_7, hidden, condition)
        hidden = self.low_resolution_attention(hidden)

        # 瓶颈层：在最便宜的 7x7 尺度整合全局位置关系。
        hidden = self.middle_block1(hidden, condition)
        hidden = self.middle_attention(hidden)
        hidden = self.middle_block2(hidden, condition)

        # 解码器：上采样结果与同尺度 skip 在通道维拼接，兼顾“我看见了什么”
        # （低分辨率语义）和“它具体在哪里”（高分辨率细节）。
        hidden = self.up_7_to_14(hidden)
        hidden = torch.cat([hidden, skip_14], dim=1)
        hidden = self._run_blocks(self.decoder_14, hidden, condition)

        hidden = self.up_14_to_28(hidden)
        hidden = torch.cat([hidden, skip_28], dim=1)
        hidden = self._run_blocks(self.decoder_28, hidden, condition)

        # 最后一层回到单通道；不加 sigmoid/tanh，因为高斯噪声没有固定值域。
        return self.output_conv(F.silu(self.output_norm(hidden)))


def _extract(coefficients: torch.Tensor, timesteps: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """为 batch 中每个样本抽取对应时间步系数，并扩展成可广播形状。

    batch 内每张图可以具有不同 t；该函数一次性完成逐样本查表，并把 `[B]` 变成
    `[B,1,1,1]`，随后即可与整张 `[B,C,H,W]` 图片逐元素运算。
    """

    batch_size = timesteps.shape[0]
    values = coefficients.gather(0, timesteps)
    return values.reshape(batch_size, *((1,) * (len(shape) - 1)))


def cosine_beta_schedule(
    timesteps: int,
    schedule_s: float = 0.008,
) -> torch.Tensor:
    """Nichol & Dhariwal cosine 噪声调度，与 D3IL 使用的公式一致。

    beta 决定每一步加入多少噪声。cosine 调度让有效信号随时间平滑衰减，前期不会
    过快破坏图片细节，通常比简单线性调度更适合较少扩散步数的小图像任务。
    """

    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    cumulative_alpha = torch.cos(
        ((x / timesteps) + schedule_s) / (1.0 + schedule_s) * math.pi * 0.5
    ).square()
    cumulative_alpha = cumulative_alpha / cumulative_alpha[0]
    betas = 1.0 - cumulative_alpha[1:] / cumulative_alpha[:-1]
    return betas.clamp(0.0, 0.999).float()


class GaussianDiffusion(nn.Module):
    """DDPM 的固定概率过程：负责前向加噪、训练目标和反向采样。

    它本身不是神经网络预测器，也没有可学习参数；真正学习的是传入的 U-Net。
    本类把噪声调度推导出的系数注册为 buffer，使其随模型移动 CPU/CUDA、写入
    state_dict，但不会参与梯度更新。集中保存这些公式也保证训练与推理严格一致。
    """

    def __init__(self, timesteps: int = 300, schedule_s: float = 0.008) -> None:
        super().__init__()
        self.timesteps = timesteps

        betas = cosine_beta_schedule(timesteps, schedule_s)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=alphas.dtype), alphas_cumprod[:-1]], dim=0
        )

        # 前向闭式采样 q(x_t | x_0) 所需系数。累计 alpha 表示从第 0 步到 t
        # 还保留了多少原图信号，因此可一步直达任意 t，不必真的循环加噪。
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

        # 后验 q(x_{t-1} | x_t, x_0) 所需系数。推理不知道真实 x_0，会用 U-Net
        # 预测噪声后反推的 x_0 估计代替它，从而逐步得到噪声更少的 x_{t-1}。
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
        """直接构造任意时间步的 x_t，不需要逐步执行前向扩散。

        高斯噪声具有可合并性，因此多次递推加噪的边缘分布可化成“原图系数 × x_0
        + 噪声系数 × epsilon”。这使 batch 中每张图能独立、并行地训练任意 t。
        """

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
        """构造一个 batch 的噪声监督样本并返回均方误差。

        噪声由程序自己生成，所以天然知道监督标签；随机丢弃部分类别条件，则让
        同一 U-Net 学会 CFG 所需的有条件与无条件两种噪声预测。
        """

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
        """把前向加噪公式移项，根据 x_t 和预测噪声反推出 x_0 估计。"""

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
        """计算反向一步所需的高斯后验均值与对数方差。

        均值决定下一步主要向哪里移动，方差保留合理随机性；使用对数方差可避免
        极小浮点数带来的数值问题。
        """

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
        """使用 CFG 预测噪声，再得到 p(x_{t-1}|x_t) 的参数。

        CFG 是 Classifier-Free Guidance（无分类器引导）的缩写。“Classifier-Free”
        表示不需要额外训练一个图片分类器；“Guidance”表示利用条件信息引导生成。
        它用“有类别预测 - 无类别预测”作为类别方向，再按 guidance_scale 放大，
        通常能提高生成类别的一致性，但引导过强会牺牲图片多样性。

        虽然最终任务一定给出类别 label，但无条件预测并不是最终生成目标，而是 CFG
        的内部参照系。它回答“如果不指定服装类别，这张 x_t 通常应怎样去噪”；有
        条件预测回答“如果要求 Trouser，应怎样去噪”。两者之差可近似看作 label
        带来的方向，放大该方向就能让生成结果更明确地符合指定类别。

        若不需要 CFG，理论上可以只计算一次有条件预测；这样更快，但类别一致性
        通常较弱。本项目为保证输入类别与生成图片相符，选择额外计算无条件分支。
        """

        # labels: [B]，内容是真实类别编号，例如 Trouser=1。
        # null_labels: [B]，所有值都是 model.null_class_id=10，表示“不提供类别”。
        # 这个 null embedding 在训练时通过 condition_dropout 得到训练：约 10% 样本
        # 会把真实 label 换成 null，所以模型确实学过无条件噪声预测，并非临时猜测。
        null_labels = torch.full_like(labels, model.null_class_id)

        # 同一批 x_t 和 t 复制两份，然后严格按照“无条件在前、有条件在后”拼接：
        #   combined_images:    [2B,C,H,W] = [x_t, x_t]
        #   combined_timesteps: [2B]       = [t, t]
        #   combined_labels:    [2B]       = [null, real_label]
        # 两份图片和时间步完全相同，只有 label 不同，因此输出差异来自类别条件。
        combined_images = torch.cat([noisy_images, noisy_images], dim=0)
        combined_timesteps = torch.cat([timesteps, timesteps], dim=0)
        combined_labels = torch.cat([null_labels, labels], dim=0)

        # model 输出 [2B,C,H,W]，顺序与输入 batch 一一对应：
        #   前 B 个输入使用 null_labels -> 前 B 个输出是 noise_unconditional；
        #   后 B 个输入使用真实 labels -> 后 B 个输出是 noise_conditional。
        # chunk(2, dim=0) 正是沿 batch 维切成“前半、后半”，所以这两个变量没有
        # 搞反。如果上面的 combined_labels 改成 [labels, null_labels]，这里才需要
        # 相应交换变量顺序。
        #
        # 把两组样本合并后只调用一次 U-Net，与分别调用两次数学等价，但 GPU 更
        # 擅长处理大 batch，通常效率更高。
        noise_unconditional, noise_conditional = model(
            combined_images, combined_timesteps, combined_labels
        ).chunk(2, dim=0)

        # CFG 组合公式：
        #   eps = eps_uncond + w * (eps_cond - eps_uncond)
        #                  基线          label 带来的方向
        # w=0：纯无条件生成；w=1：严格等于有条件预测 eps_cond；w>1：越过有条件
        # 预测，进一步强调 Trouser 等指定类别。本项目默认 w=3，以类别一致性为主。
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
        """从后验高斯分布采样 x_{t-1}；当 t=0 时直接返回均值。

        中间步骤保留少量随机性，使同一类别能生成不同款式；最终一步方差理论上
        为零，不再加噪可得到稳定的干净图片。
        """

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
        """从纯噪声开始，按 T-1 到 0 链式生成图像。

        每一步的输出都是下一步输入，因此推理必须完整迭代；可选轨迹只保存少量
        等间隔快照，便于观察轮廓如何从噪声中逐渐形成，又不会大量占用内存。
        """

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

    原理：对历次模型参数做指数加权平均，相当于低通滤波，削弱单个 mini-batch
    带来的参数抖动。EMA 不参与反向传播，训练用原模型，生成时切换到平滑副本，
    通常能得到更稳定、质量更好的样本。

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

