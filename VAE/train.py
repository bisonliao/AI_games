"""训练入口：python train.py；所有关键步骤直接展开，不依赖训练框架。"""

import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import make_grid

from model import ConditionalVAE, ENGLISH_LABELS, CHINESE_LABELS, vae_loss


DEFAULTS = dict(
    epochs=30, batch_size=128, latent_dim=16, lr=1e-3, beta=1.0,
    seed=42, num_workers=0, train_samples=55000, val_samples=5000,
)
CHECKPOINT_FORMAT_VERSION = 4


def env_int(name: str, default: int) -> int:
    """读取训练调试环境变量；为空时使用默认值，并对格式错误给出明确提示。"""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值为 {value!r}") from error


def env_flag(name: str, default: bool = False) -> bool:
    """环境变量中的 1/true/yes/on 表示开启，0/false/no/off 表示关闭。"""
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"环境变量 {name} 必须是布尔值，当前值为 {value!r}")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("本示例仅支持 auto、cpu 或 cuda[:编号]")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"不存在 GPU {device.index}")
    return device


def load_fashion(data_dir: str, *, train: bool):
    """并行进程共享数据，但下载/解压必须串行，防止读到不完整文件。"""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".fashion-mnist.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # 优先使用官方 HTTPS 镜像；torchvision 负责文件 MD5 校验与解压。
        class FashionMNIST(datasets.FashionMNIST):
            mirrors = [
                "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                *datasets.FashionMNIST.mirrors,
            ]

        dataset = FashionMNIST(root=str(root), train=train, download=True, transform=transforms.ToTensor())
    # 返回基类实例，使 num_workers>0 时也可以 pickle 数据集。
    return datasets.FashionMNIST(root=str(root), train=train, transform=transforms.ToTensor())


def metric_names():
    return ("loss", "reconstruction", "kl")


def uses_unsupported_objective(checkpoint) -> bool:
    """旧 KL checkpoint 没有 objective 字段；其他历史目标不再支持。"""
    objective = checkpoint.get("config", {}).get("regularizer")
    return objective not in (None, "kl")


def evaluate_loader(
    model,
    loader,
    device,
    beta=1.0,
    seed=12345,
):
    """对所有样本加权平均；固定 epsilon，减少 best 选择时的采样噪声。"""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = {name: 0.0 for name in metric_names()}
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, mu, logvar = model(images, labels, generator=generator)
            losses = vae_loss(logits, images, mu, logvar, beta)
            for key in totals:
                totals[key] += losses[key].item() * len(images)
            count += len(images)
    if count == 0:
        raise ValueError("评测数据集为空")
    return {key: value / count for key, value in totals.items()}


def atomic_save(state, path: Path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def capture_rng(train_generator):
    # 此项目只用 PyTorch 产生随机数；DataLoader 使用独立的 shuffle 生成器。
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": train_generator.get_state(),
    }


def restore_rng(state, train_generator):
    torch.set_rng_state(state["cpu"])
    train_generator.set_state(state["loader"])
    if torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="从 best.pt 或 last.pt 继续，创建新的实验目录")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda:0")
    # None 能区分“未指定”和“显式指定”，续训时不会意外覆盖原配置。
    for name, default in DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=type(default), default=None,
        )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    device = resolve_device(args.device)
    # 多线程对这个小网络未必更快，限制 CPU 线程也便于并行实验。
    torch.set_num_threads(4)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if checkpoint and uses_unsupported_objective(checkpoint):
        raise ValueError(
            "该 checkpoint 使用已移除的训练目标，不能续训；"
            "请使用 KL checkpoint 或新建 KL 实验"
        )
    # 先铺默认值再覆盖 checkpoint，使新增配置也能兼容旧版 KL checkpoint。
    config = dict(DEFAULTS)
    if checkpoint:
        config.update({key: value for key, value in checkpoint["config"].items() if key in DEFAULTS})
    env_config = {
        "epochs": "VAE_EPOCHS",
        "batch_size": "VAE_BATCH_SIZE",
        "train_samples": "VAE_TRAIN_SAMPLES",
        "val_samples": "VAE_VAL_SAMPLES",
    }
    # 命令行参数优先于环境变量；续训默认继承 checkpoint 配置，避免环境变量
    # 在不经意间改变已保存实验的训练设置。
    if not checkpoint:
        for key, env_name in env_config.items():
            if getattr(args, key) is None and os.environ.get(env_name) is not None:
                config[key] = env_int(env_name, config[key])
    for key in DEFAULTS:
        value = getattr(args, key)
        if value is not None:
            if checkpoint and key not in ("epochs", "num_workers") and value != config[key]:
                raise ValueError(f"续训不能修改 {key}，请新建实验")
            config[key] = value
    for key in ("epochs", "batch_size", "latent_dim", "train_samples", "val_samples"):
        if config[key] <= 0:
            raise ValueError(f"{key} 必须大于 0")
    if config["train_samples"] > 55000 or config["val_samples"] > 5000:
        raise ValueError("train_samples/val_samples 不能超过 55000/5000")
    if config["num_workers"] < 0:
        raise ValueError("num_workers 必须非负")
    if config["beta"] < 0 or not math.isfinite(config["beta"]):
        raise ValueError("beta 必须是有限非负数")
    if config["lr"] <= 0 or not math.isfinite(config["lr"]):
        raise ValueError("lr 必须是有限正数")
    max_train_batches = env_int("VAE_MAX_TRAIN_BATCHES", 0)
    if max_train_batches < 0:
        raise ValueError("VAE_MAX_TRAIN_BATCHES 必须为 0（不限制）或正整数")
    tensorboard_enabled = not env_flag("VAE_DISABLE_TENSORBOARD")
    start_epoch = checkpoint["epoch"] + 1 if checkpoint else 1
    if config["epochs"] < start_epoch:
        raise ValueError(f"目标总 epochs 必须至少为 {start_epoch}（不是额外训练轮数）")

    torch.manual_seed(config["seed"])
    # 固定算法，便于同一设备下对比连续训练与断点续训。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dataset = load_fashion(args.data_dir, train=True)
    if checkpoint:
        train_indices = checkpoint["train_indices"]
        val_indices = checkpoint["val_indices"]
    else:
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config["seed"]))
        train_indices = indices[:55000][:config["train_samples"]]
        val_indices = indices[55000:][:config["val_samples"]]
    train_set, val_set = Subset(dataset, train_indices.tolist()), Subset(dataset, val_indices.tolist())
    train_generator = torch.Generator().manual_seed(config["seed"])
    loader_options = dict(
        batch_size=config["batch_size"], num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, generator=train_generator, **loader_options)
    val_loader = DataLoader(
        val_set, shuffle=False, generator=torch.Generator().manual_seed(0), **loader_options,
    )
    model = ConditionalVAE(config["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    best_loss, best_epoch, global_step = float("inf"), 0, 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_loss, best_epoch = checkpoint["best_loss"], checkpoint["best_epoch"]
        global_step = checkpoint["global_step"]

    # 微秒 + PID：并行实验不覆盖。
    run_id = (
        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        + f"-kl-pid{os.getpid()}"
    )
    runs_dir = Path(args.runs_dir)
    log_dir = runs_dir / "tensorboard" / run_id
    checkpoint_dir = runs_dir / "checkpoints" / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    if checkpoint:
        # 新实验继承历史最优权重，而不是把并非最优的 last.pt 冒充 best.pt。
        best_source = args.resume if checkpoint["epoch"] == best_epoch else args.resume.parent / "best.pt"
        best_state = torch.load(best_source, map_location="cpu", weights_only=True)
        if best_state["run_id"] != checkpoint["run_id"] or best_state["epoch"] != best_epoch:
            raise ValueError("续训所需的历史 best.pt 与 checkpoint 不匹配")
        # best 的模型/优化器状态仍来自历史最优 epoch，但将它归档到新 run。
        # 如果只做文件复制，best.pt 会保留旧 run-id；新 run 再次续训时，
        # 它便会和新的 last.pt 元数据冲突。
        best_state = dict(best_state)
        best_state.update(
            run_id=run_id,
            parent_checkpoint=str(args.resume.resolve()),
            config=config,
        )
        atomic_save(best_state, checkpoint_dir / "best.pt")
    writer = SummaryWriter(str(log_dir), flush_secs=10) if tensorboard_enabled else None
    metadata = dict(
        run_id=run_id, config=config, device=str(device),
        parent_checkpoint=str(args.resume.resolve()) if args.resume else None,
        data_dir=str(Path(args.data_dir).resolve()),
    )
    if writer is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        writer.add_text("config", json.dumps(metadata, ensure_ascii=False, indent=2), global_step)
        writer.add_text("labels", "\n\n".join(f"{i}: {en} / {cn}" for i, (en, cn) in enumerate(zip(ENGLISH_LABELS, CHINESE_LABELS))), global_step)
        fixed_images = torch.stack([val_set[i][0] for i in range(min(16, len(val_set)))]).to(device)
        fixed_labels = torch.tensor([val_set[i][1] for i in range(len(fixed_images))], device=device)
        grid_labels = torch.arange(10, device=device).repeat_interleave(8)
    if checkpoint:
        # 模型初始化会消耗随机数，必须在所有准备工作之后恢复。
        restore_rng(checkpoint["rng"], train_generator)
    log_description = str(log_dir) if writer is not None else "disabled (VAE_DISABLE_TENSORBOARD=1)"
    print(f"run-id: {run_id}\ndevice: {device}\nlogs: {log_description}\ncheckpoints: {checkpoint_dir}", flush=True)

    try:
        for epoch in range(start_epoch, config["epochs"] + 1):
            model.train()
            totals = {name: 0.0 for name in metric_names()}
            count = 0
            for batch_index, (images, labels) in enumerate(train_loader):
                if max_train_batches and batch_index >= max_train_batches:
                    break
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits, mu, logvar = model(images, labels)
                losses = vae_loss(logits, images, mu, logvar, config["beta"])
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError("损失出现 NaN/Inf，请检查参数")
                losses["loss"].backward()
                optimizer.step()
                for key in totals:
                    totals[key] += losses[key].item() * len(images)
                count += len(images)
                global_step += 1
            train_metrics = {key: value / count for key, value in totals.items()}
            val_metrics = evaluate_loader(
                model, val_loader, device, config["beta"],
            )
            if not all(torch.isfinite(torch.tensor(value)) for value in val_metrics.values()):
                raise FloatingPointError("验证损失出现 NaN/Inf")
            if writer is not None:
                for key in totals:
                    writer.add_scalar(f"train/{key}", train_metrics[key], global_step)
                    writer.add_scalar(f"validation/{key}", val_metrics[key], global_step)
                writer.add_scalar("progress/epoch", epoch, global_step)
                with torch.no_grad():
                    # 用encoder-decoder完整的pipeline生成图片，它携带了原图信息，相对容易
                    reconstructed, _, _ = model(fixed_images, fixed_labels, sample=False)
                    # 上排真实图、下排均值重建；10 类生成图每行一个类别。
                    comparison = torch.cat((fixed_images, reconstructed.sigmoid()))
                    writer.add_image("images/reconstruction", make_grid(comparison, nrow=len(fixed_images)), global_step)


                    generator = torch.Generator(device=device).manual_seed(2026)
                    #只用了decoder
                    generated = model.generate(grid_labels, generator=generator) 
                    writer.add_image("images/generated_10_classes", make_grid(generated, nrow=8), global_step)

            improved = val_metrics["loss"] < best_loss
            if improved:
                best_loss, best_epoch = val_metrics["loss"], epoch
            state = dict(
                format_version=CHECKPOINT_FORMAT_VERSION, run_id=run_id,
                parent_checkpoint=metadata["parent_checkpoint"],
                config=config, epoch=epoch, global_step=global_step,
                best_loss=best_loss, best_epoch=best_epoch,
                model=model.state_dict(), optimizer=optimizer.state_dict(),
                train_indices=train_indices, val_indices=val_indices,
                rng=capture_rng(train_generator), train_metrics=train_metrics, val_metrics=val_metrics,
            )
            if improved:
                atomic_save(state, checkpoint_dir / "best.pt")
            atomic_save(state, checkpoint_dir / "last.pt")
            if writer is not None:
                writer.flush()
            print(
                f"epoch {epoch:02d}/{config['epochs']} | train {train_metrics['loss']:.3f} | "
                f"val {val_metrics['loss']:.3f} = recon {val_metrics['reconstruction']:.3f} "
                f"+ {config['beta']:g} * KL {val_metrics['kl']:.3f} "
                f"| best epoch {best_epoch}", flush=True,
            )
        if writer is not None:
            (log_dir / "summary.json").write_text(json.dumps(dict(
                best_epoch=best_epoch, best_validation_loss=best_loss,
                last_epoch=epoch, train=train_metrics, validation=val_metrics,
            ), indent=2), encoding="utf-8")
    except KeyboardInterrupt:
        print("\n训练已中断；请使用最近完整 epoch 的 last.pt 续训。", flush=True)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
