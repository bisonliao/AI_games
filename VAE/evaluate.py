"""测试集评测与精确标签生成；推理阶段不需要训练优化器。"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image

from model import ConditionalVAE, ENGLISH_LABELS, CHINESE_LABELS, label_to_id
from train import (
    DEFAULTS, evaluate_loader, load_fashion, resolve_device,
    uses_unsupported_objective,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="测试集损失、重建图和十类生成图")
    generate = commands.add_parser("generate", help="精确匹配中英文标签，直接调用 Decoder")
    for command in (evaluate, generate):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--device", default="auto")
        command.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--data-dir", default="data")
    evaluate.add_argument("--output-dir", type=Path, help="默认 runs/evaluations/<run-id>/<checkpoint名>/")
    evaluate.add_argument("--batch-size", type=int, default=128)
    evaluate.add_argument("--max-samples", type=int, help="仅供快速检查；默认使用全部 10000 张测试图片")
    generate.add_argument("--label", required=True, help="例如 Dress 或 连衣裙；大小写必须完全匹配")
    generate.add_argument("--count", type=int, default=1)
    generate.add_argument("--output", type=Path, default=Path("generated.png"))
    args = parser.parse_args()
    if args.command == "generate":
        # 在加载权重之前检查输入，错误标签直接给出清晰提示。
        try:
            class_id = label_to_id(args.label)
        except ValueError as error:
            parser.error(str(error))
        if args.count <= 0:
            parser.error("--count 必须大于 0")
    elif args.batch_size <= 0 or (args.max_samples is not None and args.max_samples <= 0):
        parser.error("--batch-size / --max-samples 必须大于 0")

    torch.set_num_threads(4)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if uses_unsupported_objective(checkpoint):
        raise ValueError(
            "该 checkpoint 使用已移除的训练目标；请使用 KL checkpoint"
        )
    # 早期 KL checkpoint 没有后来新增的配置项，先铺默认值保持兼容。
    config = dict(DEFAULTS)
    config.update({key: value for key, value in checkpoint["config"].items() if key in DEFAULTS})
    model = ConditionalVAE(config["latent_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        if args.command == "generate":
            labels = torch.full((args.count,), class_id, dtype=torch.long, device=device)
            generated = model.generate(labels, generator=generator)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            # 单张生成不额外补边，直接得到 28×28 PNG；多张则输出网格。
            save_image(generated[0] if args.count == 1 else generated, args.output, nrow=8)
            print(f"{args.label} -> {args.output} (seed={args.seed}, device={device})")
            return

        test_set = load_fashion(args.data_dir, train=False)
        if args.max_samples is not None:
            test_set = Subset(test_set, range(min(args.max_samples, len(test_set))))
        loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        metrics = evaluate_loader(model, loader, device, config["beta"], args.seed)
        output_dir = args.output_dir or (
            args.checkpoint.parent.parent.parent / "evaluations" / checkpoint["run_id"] / args.checkpoint.stem
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        report = dict(
            checkpoint=str(args.checkpoint.resolve()), epoch=checkpoint["epoch"],
            test_samples=len(test_set), beta=config["beta"],
            seed=args.seed, device=str(device), **metrics,
        )
        (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        # 选择每类一个真实样本，从左到右按数字标签排列，便于对照。
        examples = {}
        for image, label in test_set:
            examples.setdefault(label, image)
            if len(examples) == 10:
                break
        ordered = sorted(examples)
        images = torch.stack([examples[label] for label in ordered]).to(device)
        labels = torch.tensor(ordered, device=device)
        logits, _, _ = model(images, labels, sample=False)
        save_image(torch.cat((images, logits.sigmoid())), output_dir / "reconstruction.png", nrow=len(images))
        grid_labels = torch.arange(10, device=device).repeat_interleave(8)
        generated = model.generate(grid_labels, generator=generator)
        save_image(generated, output_dir / "generated_10_classes.png", nrow=8)
        (output_dir / "labels.txt").write_text(
            "生成网格从上到下，每行一个类别、8 个独立潜变量样本。\n"
            + "\n".join(f"{i}: {en} / {cn}" for i, (en, cn) in enumerate(zip(ENGLISH_LABELS, CHINESE_LABELS)))
            + "\n重建图：第一行真实图，第二行使用 mu 解码的重建图。列标签："
            + ", ".join(map(str, ordered)) + "\n", encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"评测图片与指标：{output_dir}")


if __name__ == "__main__":
    main()
