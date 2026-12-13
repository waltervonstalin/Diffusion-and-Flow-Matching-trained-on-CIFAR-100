import argparse
import json
from importlib.metadata import version
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR100
from torchvision.transforms.functional import pil_to_tensor

from src.dataset import stratified_split
from src.utils import load_config, set_seed


class GeneratedImages(Dataset):
    def __init__(self, folder, manifest):
        self.folder = Path(folder)
        self.rows = manifest["samples"]
        self.image_size = manifest["image_size"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.folder / self.rows[index]["file"]) as image:
            if image.size != (self.image_size, self.image_size):
                raise ValueError("Generated image resolution does not match the manifest")
            return pil_to_tensor(image.convert("RGB"))  # uint8 [C,H,W], 0..255


class RealImages(Dataset):
    def __init__(self, config, split):
        data = config["dataset"]
        self.source = CIFAR100(data["root"], train=split == "validation", download=data["download"])
        if split == "validation":
            _, self.indices = stratified_split(
                self.source.targets, data["validation_size"], data["split_seed"]
            )
        else:
            self.indices = list(range(len(self.source)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, _ = self.source[self.indices[index]]
        return pil_to_tensor(image)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples-dir", required=True, help="Directory containing manifest.json")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--kid", action="store_true")
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--output", help="Default: samples directory / metrics_<split>.json")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    seed = config["experiment"]["seed"]
    set_seed(seed)
    folder = Path(args.samples_dir)
    with (folder / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest["class_id"] is not None:
        raise ValueError("Overall CIFAR-100 FID requires all-class samples; omit --class-id when sampling")
    fake = GeneratedImages(folder, manifest)
    real = RealImages(config, args.split)
    if len(fake) < 2:
        raise ValueError("FID requires at least two generated images")
    if args.kid and not 2 <= args.kid_subset_size <= min(len(fake), len(real)):
        raise ValueError("KID subset size must be between 2 and the smaller dataset size")
    if len(fake) < 1000:
        print("Small sample set: use this only to check the pipeline, not for final conclusions.", flush=True)
    from torch_fidelity import calculate_metrics

    print(f"Evaluating {len(fake)} generated images against {len(real)} {args.split} images", flush=True)
    metrics = calculate_metrics(
        input1=fake, input2=real, cuda=not args.cpu and config["runtime"]["device"].startswith("cuda"),
        batch_size=args.batch_size, fid=True, kid=args.kid, isc=False, save_cpu_ram=True,
        kid_subset_size=args.kid_subset_size, rng_seed=seed, verbose=True,
    )
    result = {"metrics": metrics, "reference": f"cifar100-{args.split}",
              "real_count": len(real), "generated_count": len(fake),
              "split_seed": config["dataset"]["split_seed"],
              "seed": seed, "kid_subset_size": args.kid_subset_size if args.kid else None,
              "torch_fidelity_version": version("torch-fidelity"),
              "generation": {k: v for k, v in manifest.items() if k != "samples"}}
    output = Path(args.output) if args.output else folder / f"metrics_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Saved metrics to {output}", flush=True)


if __name__ == "__main__":
    main()
