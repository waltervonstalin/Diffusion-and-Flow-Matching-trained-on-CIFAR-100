import argparse
from pathlib import Path

import torch
import yaml

from scripts import build_algorithm
from src.dataset import build_dataloaders
from src.trainer import Trainer
from src.unet import build_unet
from src.utils import load_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="Path to a trusted training checkpoint")
    parser.add_argument("--max-steps", type=int, help="Total optimizer steps, including resumed steps")
    parser.add_argument("--device", help="Override runtime.device")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.resume:
        config["output"]["resume_from_checkpoint"] = args.resume
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.device:
        config["runtime"]["device"] = args.device
    set_seed(config["experiment"]["seed"])
    device = torch.device(config["runtime"]["device"])
    name, algorithm = build_algorithm(config, device)
    print("Loading CIFAR-100 (first run may download the dataset)...", flush=True)
    train_loader, val_loader, split = build_dataloaders(config)
    print(f"Train: {len(train_loader.dataset)}, validation: {len(val_loader.dataset)}", flush=True)
    model = build_unet(config).to(device)
    trainer = Trainer(config, model, algorithm, train_loader)
    run_dir = Path(config["output"]["save_dir"]) / config["experiment"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_resume" if config["output"]["resume_from_checkpoint"] else ""
    with (run_dir / f"config{suffix}.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    torch.save(split, run_dir / f"split_indices{suffix}.pt")
    print(f"Training {name} on {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    trainer.train()


if __name__ == "__main__":
    main()
