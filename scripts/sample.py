import argparse
import json
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from scripts import build_algorithm
from src.unet import build_unet
from src.utils import load_config, save_image_grid, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", help="Use a new or empty directory")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--class-id", type=int, help="Omit to cycle through all classes")
    parser.add_argument("--device")
    parser.add_argument("--no-ema", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    config = load_config(args.config)
    sampling = config["sampling"]
    for key in ("num_samples", "batch_size", "num_steps", "seed"):
        value = getattr(args, key)
        if value is not None:
            sampling[key] = value
    if min(sampling[k] for k in ("num_samples", "batch_size", "num_steps")) < 1:
        raise ValueError("Sample count, batch size and step count must be positive")
    device = torch.device(args.device or config["runtime"]["device"])
    set_seed(sampling["seed"])
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    trained = state["config"]
    for key in ("diffusion", "flow_matching"):
        if trained.get(key) != config.get(key):
            raise ValueError("Checkpoint algorithm or schedule differs from the sampling config")
    data = trained["dataset"]
    name, algorithm = build_algorithm(trained, device)
    model = build_unet(trained).to(device)
    weight_key = "ema" if sampling["use_ema"] and not args.no_ema else "model"
    sampling["use_ema"] = weight_key == "ema"
    if state[weight_key] is None:
        raise ValueError("Checkpoint has no EMA weights; use --no-ema")
    model.load_state_dict(state[weight_key])
    model.eval()
    if args.class_id is not None and (
        not data["conditional"] or not 0 <= args.class_id < data["num_classes"]
    ):
        raise ValueError("--class-id requires a conditional model and a valid class ID")
    output = Path(args.output_dir or (
        Path(config["output"]["save_dir"]) / config["experiment"]["name"] / "samples"
    ))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new --output-dir to avoid mixing samples: {output}")
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, preview = [], []
    generation_seconds = 0.0
    for start in range(0, sampling["num_samples"], sampling["batch_size"]):
        count = min(sampling["batch_size"], sampling["num_samples"] - start)
        labels = None
        if data["conditional"]:
            labels = torch.arange(start, start + count, device=device) % data["num_classes"]
            if args.class_id is not None:
                labels.fill_(args.class_id)
        options = dict(sampler=sampling["sampler"], num_steps=sampling["num_steps"], device=device)
        if name == "diffusion":
            options["eta"] = sampling["eta"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        images = algorithm.sample(
            model, shape=(count, data["channels"], data["image_size"], data["image_size"]),
            labels=labels, **options,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        generation_seconds += time.perf_counter() - begin
        images = images.detach().float().cpu()
        if not torch.isfinite(images).all():
            raise RuntimeError("Sampling produced non-finite pixels")
        for offset, image in enumerate(images):
            filename = f"{start + offset:06d}.png"
            save_image((image.clamp(-1, 1) + 1) / 2, image_dir / filename)
            rows.append({"file": f"images/{filename}",
                         "label": int(labels[offset]) if labels is not None else None})
            if len(preview) < 64:
                preview.append(image)
        print(f"Generated {start + count}/{sampling['num_samples']}", flush=True)
    save_image_grid(torch.stack(preview), output / "preview.png")
    metadata = {
        "algorithm": name, "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": state["step"], "weights": weight_key,
        "sampling": sampling, "class_id": args.class_id,
        "nfe_per_image": sampling["num_steps"],
        "generation_seconds": generation_seconds, "device": str(device),
        "image_size": data["image_size"], "samples": rows,
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved samples to {output}", flush=True)


if __name__ == "__main__":
    main()
