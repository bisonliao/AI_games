"""Fashion-MNIST 类别条件 DDPM 的训练与推理入口。

常用命令：

    python image_diffusion/main.py train
    python image_diffusion/main.py train --max-steps 1500
    python image_diffusion/main.py train --resume image_diffusion/outputs/latest.pt
    python image_diffusion/main.py sample --prompt Sneaker --num-images 16
    python image_diffusion/main.py sample --prompt "Ankle boot" --save-trajectory
    python image_diffusion/main.py sample --all-classes --num-images 4

类别词必须精确使用 Fashion-MNIST 官方英文名称，可运行 ``sample --help`` 查看。
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from config import CLASS_NAMES, Config
from model import ConditionalUNet, ExponentialMovingAverage, GaussianDiffusion


def set_seed(seed: int) -> None:
    """固定主要随机源，便于复现实验和采样结果。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("警告：未检测到 CUDA，将使用 CPU（完整训练会非常慢）。")
    return torch.device("cpu")


def build_model(config: Config, device: torch.device) -> ConditionalUNet:
    model = ConditionalUNet(
        image_channels=config.image_channels,
        base_channels=config.base_channels,
        channel_multipliers=config.channel_multipliers,
        num_classes=config.num_classes,
        condition_dim=config.time_embedding_dim,
        num_res_blocks=config.num_res_blocks,
        attention_heads=config.attention_heads,
        dropout=config.dropout,
    )
    return model.to(device)


def build_diffusion(config: Config, device: torch.device) -> GaussianDiffusion:
    return GaussianDiffusion(
        timesteps=config.diffusion_steps,
        schedule_s=config.cosine_schedule_s,
    ).to(device)


def build_dataloader(config: Config, device: torch.device) -> DataLoader:
    """Fashion-MNIST 原图是 [0,1]，模型使用对称的 [-1,1] 范围。"""

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )
    dataset = FashionMNIST(
        root=str(config.data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    use_workers = config.num_workers > 0
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=use_workers,
        prefetch_factor=2 if use_workers else None,
        drop_last=False,
    )


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """把模型使用的 [-1,1] 图像还原为保存 PNG 所需的 [0,1]。"""

    return ((images.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """先写临时文件再原子替换，避免中断留下半个 checkpoint。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # checkpoint 使用 map_location=cuda 加载时，CPU RNG ByteTensor 也可能被
    # 搬到 GPU；默认 CPU generator 只接受 CPU ByteTensor。
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def save_checkpoint(
    path: Path,
    config: Config,
    model: ConditionalUNet,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    next_epoch: int,
    global_step: int,
    tensorboard_log_dir: Path,
) -> None:
    payload = {
        "format_version": 2,
        "config": config.to_dict(),
        "model": model.state_dict(),
        "ema_model": ema.state_dict(),
        "ema_num_updates": ema.num_updates,
        "optimizer": optimizer.state_dict(),
        "grad_scaler": grad_scaler.state_dict(),
        "next_epoch": next_epoch,
        "global_step": global_step,
        "tensorboard_log_dir": str(tensorboard_log_dir),
        "rng_state": rng_state(),
        "class_names": CLASS_NAMES,
    }
    atomic_torch_save(payload, path)


def load_training_checkpoint(
    path: Path,
    model: ConditionalUNet,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, int, Path | None]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if tuple(checkpoint.get("class_names", ())) != CLASS_NAMES:
        raise ValueError("checkpoint 的 Fashion-MNIST 类别顺序与当前代码不一致")
    model.load_state_dict(checkpoint["model"])
    # 老 checkpoint 没有单独保存计数时，global_step 就是 EMA 更新次数。
    ema.load_state_dict(
        checkpoint["ema_model"],
        int(checkpoint.get("ema_num_updates", checkpoint["global_step"])),
    )
    optimizer.load_state_dict(checkpoint["optimizer"])
    grad_scaler.load_state_dict(checkpoint["grad_scaler"])
    restore_rng_state(checkpoint.get("rng_state"))
    tensorboard_log_dir = checkpoint.get("tensorboard_log_dir")
    return (
        int(checkpoint["next_epoch"]),
        int(checkpoint["global_step"]),
        Path(tensorboard_log_dir) if tensorboard_log_dir else None,
    )


def new_tensorboard_log_dir(config: Config) -> Path:
    """为一次全新训练创建唯一目录，时间使用项目约定的 Asia/Shanghai。"""

    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    return config.tensorboard_dir / f"image_diffusion_{timestamp}_{os.getpid()}"


def write_tensorboard_metadata(
    writer: SummaryWriter,
    config: Config,
    parameter_count: int,
) -> None:
    """把配置和固定元信息写成文本，打开 TensorBoard 即可查看。"""

    config_lines = [f"- **{key}**: `{value}`" for key, value in config.to_dict().items()]
    writer.add_text("run/config", "\n".join(config_lines), 0)
    writer.add_text("run/class_names", "  \n".join(CLASS_NAMES), 0)
    writer.add_scalar("run/model_parameters", parameter_count, 0)


def backfill_epoch_metrics(writer: SummaryWriter, metrics_path: Path) -> None:
    """旧 checkpoint 首次启用 TensorBoard 时，导入已有 CSV 的 epoch loss。"""

    if not metrics_path.is_file():
        return
    with metrics_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            writer.add_scalar(
                "train/noise_mse_epoch",
                float(row["mean_noise_mse"]),
                int(row["global_step"]),
            )


def append_metrics(path: Path, epoch: int, global_step: int, loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if needs_header:
            writer.writerow(["epoch", "global_step", "mean_noise_mse"])
        writer.writerow([epoch, global_step, f"{loss:.8f}"])


@torch.no_grad()
def save_all_class_preview(
    path: Path,
    config: Config,
    model: ConditionalUNet,
    diffusion: GaussianDiffusion,
    device: torch.device,
    images_per_class: int,
) -> torch.Tensor:
    """按官方类别顺序逐行保存预览；每行对应一个类别。"""

    labels = torch.arange(config.num_classes, device=device).repeat_interleave(
        images_per_class
    )
    generated = diffusion.sample(
        model,
        labels,
        (config.image_channels, config.image_size, config.image_size),
        config.guidance_scale,
    )
    assert isinstance(generated, torch.Tensor)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview_images = denormalize(generated)
    save_image(preview_images, path, nrow=images_per_class, padding=2)
    return preview_images


def train(args: argparse.Namespace) -> None:
    config = Config()
    device = resolve_device()
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    dataloader = build_dataloader(config, device)
    model = build_model(config, device)
    diffusion = build_diffusion(config, device)
    ema = ExponentialMovingAverage(model, config.ema_decay)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    # AMP = Automatic Mixed Precision（自动混合精度）。模型参数仍主要保存为 FP32，
    # 但训练前向时，PyTorch 会自动让适合的卷积/矩阵乘法使用 FP16，并让对精度
    # 敏感的操作继续使用 FP32。这样通常能利用 NVIDIA Tensor Core 提速，同时
    # 显著减少激活张量占用的显存；这里仅在配置启用且设备为 CUDA 时使用 AMP。
    amp_enabled = config.use_amp and device.type == "cuda"

    # FP16 能表示的最小非零数比 FP32 大，反向传播中的微小梯度可能变成 0（下溢）。
    # GradScaler 会先把 loss 放大再反向传播，使梯度落入 FP16 可表示范围；更新参数
    # 前再恢复真实尺度。若发现 inf/NaN，它会跳过本次更新并自动调小缩放倍数。
    # enabled=False 时该对象退化为普通 FP32 流程，因此训练代码无需写两套分支。
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    global_step = 0
    tensorboard_log_dir: Path | None = None
    if args.resume is not None:
        resume_path = args.resume.resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"checkpoint 不存在：{resume_path}")
        start_epoch, global_step, tensorboard_log_dir = load_training_checkpoint(
            resume_path, model, ema, optimizer, grad_scaler, device
        )
        print(f"已恢复 checkpoint：epoch={start_epoch}, global_step={global_step}")

    metrics_path = config.output_dir / "metrics.csv"
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"设备：{device} | 参数量：{parameter_count / 1e6:.2f}M | "
        f"batch={config.batch_size} | diffusion_steps={config.diffusion_steps}"
    )

    inherited_tensorboard_dir = tensorboard_log_dir is not None
    if tensorboard_log_dir is None:
        tensorboard_log_dir = new_tensorboard_log_dir(config)
    writer = SummaryWriter(
        log_dir=str(tensorboard_log_dir),
        purge_step=(global_step + 1 if inherited_tensorboard_dir else None),
        flush_secs=30,
    )
    print(f"TensorBoard 日志：{tensorboard_log_dir}")

    try:
        if not inherited_tensorboard_dir:
            write_tensorboard_metadata(writer, config, parameter_count)
            if args.resume is not None:
                # 当前已有的 checkpoint 产生于 TensorBoard 功能加入之前。
                backfill_epoch_metrics(writer, metrics_path)

        if args.max_steps is not None and global_step >= args.max_steps:
            # 即使没有继续优化，也把新建的 TensorBoard 目录写回旧 checkpoint，
            # 后续 resume 就会稳定复用同一路径。
            save_checkpoint(
                config.checkpoint_path,
                config,
                model,
                ema,
                optimizer,
                grad_scaler,
                start_epoch,
                global_step,
                tensorboard_log_dir,
            )
            print("当前 global_step 已达到 --max-steps，无需继续训练。")
            return

        stopped_early = False
        for epoch in range(start_epoch, config.epochs):
            model.train()
            loss_sum = 0.0
            sample_count = 0
            progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.epochs}")

            for images, labels in progress:
                if args.max_steps is not None and global_step >= args.max_steps:
                    stopped_early = True
                    break

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                # autocast 只包围前向计算和 loss：它按算子自动选择 FP16/FP32，
                # 无需手工把模型或图片调用 .half()。离开上下文后再进行缩放反传。
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    loss = diffusion.training_loss(
                        model, images, labels, config.condition_dropout
                    )

                # 1. 放大 loss 后反传，避免 FP16 小梯度下溢。
                grad_scaler.scale(loss).backward()
                # 2. 梯度裁剪必须看真实梯度，所以先除掉 GradScaler 的放大倍数。
                grad_scaler.unscale_(optimizer)
                gradient_norm = clip_grad_norm_(
                    model.parameters(), config.gradient_clip_norm
                )
                # 3. 若梯度有限则执行 optimizer.step()，否则安全跳过该次参数更新。
                grad_scaler.step(optimizer)
                # 4. 根据本次是否溢出，动态调整下一步使用的 loss 缩放倍数。
                grad_scaler.update()
                ema.update(model)

                batch_size = images.shape[0]
                loss_value = loss.detach().item()
                loss_sum += loss_value * batch_size
                sample_count += batch_size
                global_step += 1

                writer.add_scalar("train/noise_mse_step", loss_value, global_step)
                writer.add_scalar(
                    "train/gradient_norm", gradient_norm.item(), global_step
                )
                writer.add_scalar(
                    "train/learning_rate",
                    optimizer.param_groups[0]["lr"],
                    global_step,
                )
                writer.add_scalar("train/amp_scale", grad_scaler.get_scale(), global_step)
                writer.add_scalar("train/ema_decay", ema.last_decay, global_step)
                if device.type == "cuda" and global_step % 10 == 0:
                    mib = 1024**2
                    writer.add_scalar(
                        "system/gpu_memory_allocated_mib",
                        torch.cuda.memory_allocated(device) / mib,
                        global_step,
                    )
                    writer.add_scalar(
                        "system/gpu_memory_reserved_mib",
                        torch.cuda.memory_reserved(device) / mib,
                        global_step,
                    )
                    writer.add_scalar(
                        "system/gpu_peak_memory_allocated_mib",
                        torch.cuda.max_memory_allocated(device) / mib,
                        global_step,
                    )
                progress.set_postfix(loss=f"{loss_value:.4f}", step=global_step)

            if sample_count == 0:
                break

            mean_loss = loss_sum / sample_count
            append_metrics(metrics_path, epoch + 1, global_step, mean_loss)
            writer.add_scalar("train/noise_mse_epoch", mean_loss, global_step)
            writer.add_scalar("train/epoch", epoch + 1, global_step)
            print(f"Epoch {epoch + 1}: mean noise MSE = {mean_loss:.6f}")

            # 若在 epoch 中途被 max_steps 截断，恢复时从当前 epoch 重新开始；
            # global_step 不会倒退，只会再次看到一部分随机打乱后的数据。
            next_epoch = epoch if stopped_early else epoch + 1
            save_checkpoint(
                config.checkpoint_path,
                config,
                model,
                ema,
                optimizer,
                grad_scaler,
                next_epoch,
                global_step,
                tensorboard_log_dir,
            )

            should_preview = (
                (epoch + 1) % config.sample_every_epochs == 0
                or epoch + 1 == config.epochs
                or stopped_early
            )
            if should_preview:
                preview_path = (
                    config.output_dir / "samples" / f"epoch_{epoch + 1:03d}.png"
                )
                # 预览采样会消耗随机数。fork_rng 在退出时恢复训练 RNG，避免
                # 是否生成预览影响后续 t、噪声和 DataLoader shuffle。
                cuda_devices = (
                    [
                        device.index
                        if device.index is not None
                        else torch.cuda.current_device()
                    ]
                    if device.type == "cuda"
                    else []
                )
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.manual_seed(config.seed + epoch + 1)
                    preview_images = save_all_class_preview(
                        preview_path,
                        config,
                        ema.averaged_model,
                        diffusion,
                        device,
                        config.preview_images_per_class,
                    )
                preview_grid = make_grid(
                    preview_images,
                    nrow=config.preview_images_per_class,
                    padding=2,
                )
                writer.add_image("samples/all_classes", preview_grid, global_step)
                print(f"已保存十类预览：{preview_path}")

            writer.flush()
            if stopped_early:
                print(
                    f"已在 global_step={global_step} 停止；可使用 --resume "
                    f"{config.checkpoint_path} 继续训练。"
                )
                break
    finally:
        writer.flush()
        writer.close()


def load_ema_for_sampling(
    checkpoint_path: Path,
    config: Config,
    device: torch.device,
) -> tuple[ConditionalUNet, GaussianDiffusion]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"checkpoint 不存在：{checkpoint_path}\n请先运行 train 命令。"
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if tuple(checkpoint.get("class_names", ())) != CLASS_NAMES:
        raise ValueError("checkpoint 的类别顺序与当前代码不一致")

    saved_config = checkpoint.get("config", {})
    architecture_keys = (
        "image_channels",
        "base_channels",
        "channel_multipliers",
        "num_classes",
        "time_embedding_dim",
        "attention_heads",
        "diffusion_steps",
        "cosine_schedule_s",
    )
    current_config = config.to_dict()
    for key in architecture_keys:
        if key in saved_config and saved_config[key] != current_config[key]:
            raise ValueError(
                f"checkpoint 配置不兼容：{key}={saved_config[key]!r}，"
                f"当前代码为 {current_config[key]!r}"
            )

    model = build_model(config, device)
    model.load_state_dict(checkpoint["ema_model"])
    model.eval()
    diffusion = build_diffusion(config, device)
    return model, diffusion


def safe_filename(prompt: str) -> str:
    """只用于输出文件名；不会改变传给模型的官方类别。"""

    return prompt.replace("/", "-").replace(" ", "_")


@torch.no_grad()
def sample_images(args: argparse.Namespace) -> None:
    config = Config()
    device = resolve_device()
    set_seed(args.seed)
    model, diffusion = load_ema_for_sampling(
        args.checkpoint.resolve(), config, device
    )

    if args.all_classes:
        labels = torch.arange(config.num_classes, device=device).repeat_interleave(
            args.num_images
        )
        default_name = "all_classes.png"
        nrow = args.num_images
    else:
        # argparse choices 已保证字符串精确属于官方类别列表。
        class_id = CLASS_NAMES.index(args.prompt)
        labels = torch.full(
            (args.num_images,), class_id, device=device, dtype=torch.long
        )
        default_name = f"{safe_filename(args.prompt)}.png"
        nrow = min(args.num_images, 8)

    result = diffusion.sample(
        model,
        labels,
        (config.image_channels, config.image_size, config.image_size),
        args.guidance_scale,
        return_trajectory=args.save_trajectory,
    )
    if args.save_trajectory:
        generated, trajectory = result
    else:
        assert isinstance(result, torch.Tensor)
        generated = result
        trajectory = None

    output_path = (
        args.output.resolve()
        if args.output is not None
        else (config.output_dir / "generated" / default_name)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(denormalize(generated), output_path, nrow=nrow, padding=2)
    print(f"已保存生成图片：{output_path}")

    if trajectory is not None:
        # 为保持图示清楚，只展示 batch 中第一张图的去噪过程。
        frames = torch.stack([frame[0] for frame in trajectory], dim=0)
        trajectory_path = output_path.with_name(
            output_path.stem + "_trajectory" + output_path.suffix
        )
        save_image(
            denormalize(frames),
            trajectory_path,
            nrow=len(trajectory),
            padding=2,
        )
        print(f"已保存去噪轨迹：{trajectory_path}")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("必须大于或等于 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    config = Config()
    parser = argparse.ArgumentParser(
        description="自包含的 Fashion-MNIST 类别条件 DDPM"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="下载数据并训练 DDPM")
    train_parser.add_argument(
        "--resume",
        type=Path,
        help="从指定 latest.pt 恢复模型、EMA、优化器和训练步数",
    )
    train_parser.add_argument(
        "--max-steps",
        type=positive_int,
        help="达到该 global step 后保存并退出，适合短收敛验证",
    )
    sample_parser = subparsers.add_parser("sample", help="使用 EMA 模型生成图片")
    prompt_group = sample_parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument(
        "--prompt",
        choices=CLASS_NAMES,
        help="必须精确使用 Fashion-MNIST 官方英文类别名",
    )
    prompt_group.add_argument(
        "--all-classes",
        action="store_true",
        help="按官方顺序生成全部十类图片",
    )
    sample_parser.add_argument(
        "--num-images",
        type=positive_int,
        default=16,
        help="单类别图片数；--all-classes 时表示每个类别的图片数",
    )
    sample_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.checkpoint_path,
        help=f"默认：{config.checkpoint_path}",
    )
    sample_parser.add_argument(
        "--guidance-scale",
        type=nonnegative_float,
        default=config.guidance_scale,
        help="classifier-free guidance 强度，默认 3.0",
    )
    sample_parser.add_argument("--seed", type=int, default=config.seed)
    sample_parser.add_argument("--output", type=Path, help="自定义输出 PNG 路径")
    sample_parser.add_argument(
        "--save-trajectory",
        action="store_true",
        help="额外保存第一张图片的若干去噪阶段",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 直接根据命令调用对应函数，不把函数对象藏进 argparse 的 args 中。
    # 这样从入口往下读，就能立即看出 train 和 sample 分别走哪条路径。
    if args.command == "train":
        train(args)
    elif args.command == "sample":
        sample_images(args)


if __name__ == "__main__":
    main()

