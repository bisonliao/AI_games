"""Fashion-MNIST 条件 DDPM 的集中配置。

这里故意不用 Hydra、YAML 或命令行覆盖系统。阅读代码时，从这个文件就能看到
完整的默认实验设置。数据和 checkpoint 位于 ``image_diffusion/`` 内，TensorBoard
按项目惯例默认写到仓库根目录的 ``runs/``。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent

# Fashion-MNIST 官方类别顺序。推理命令只接受这些精确字符串，不做别名、翻译
# 或大小写转换；字符串在列表中的位置就是数据集使用的类别编号。
CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


@dataclass(frozen=True)
class Config:
    """默认训练配置，针对 8GB 单卡和 Fashion-MNIST 进行取舍。"""

    # 数据与输出均位于本小项目内部。
    data_dir: Path = PROJECT_DIR / "data"
    output_dir: Path = PROJECT_DIR / "outputs"
    # 修改这个字段即可把 TensorBoard 日志整体迁移到其他目录。
    tensorboard_dir: Path = PROJECT_DIR.parent / "runs"

    # 数据规格。
    image_size: int = 28
    image_channels: int = 1
    num_classes: int = len(CLASS_NAMES)

    # 条件 U-Net。28 -> 14 -> 7，只在最低分辨率使用注意力。
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    time_embedding_dim: int = 256
    attention_heads: int = 4
    dropout: float = 0.1

    # DDPM：cosine 调度、预测噪声、300 次反向采样。
    diffusion_steps: int = 300
    cosine_schedule_s: float = 0.008
    condition_dropout: float = 0.1
    guidance_scale: float = 3.0

    # 优化设置。
    epochs: int = 50
    batch_size: int = 128
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    ema_decay: float = 0.9999

    # DataLoader 与运行设置。
    num_workers: int = 4
    seed: int = 42
    # CUDA 自动混合精度：卷积等使用 FP16 加速/省显存，敏感计算保留 FP32。
    use_amp: bool = True

    # 训练监控：每隔若干轮生成每类一张图片。
    sample_every_epochs: int = 5
    preview_images_per_class: int = 1

    def to_dict(self) -> dict[str, Any]:
        """生成适合写入 checkpoint 的普通字典。"""

        result = asdict(self)
        result["data_dir"] = str(self.data_dir)
        result["output_dir"] = str(self.output_dir)
        result["tensorboard_dir"] = str(self.tensorboard_dir)
        return result

    @property
    def null_class_id(self) -> int:
        """Classifier-free guidance 使用的无条件类别编号。"""

        return self.num_classes

    @property
    def checkpoint_path(self) -> Path:
        return self.output_dir / "latest.pt"

