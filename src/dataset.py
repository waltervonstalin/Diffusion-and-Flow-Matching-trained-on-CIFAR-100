import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def build_transforms(random_horizontal_flip=False):
    operations = []
    
    if random_horizontal_flip:
        operations.append(transforms.RandomHorizontalFlip())
        
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    
    return transforms.Compose(operations)

def stratified_split(targets, validation_size, seed):
    targets = torch.as_tensor(targets, dtype=torch.long)
    classes = torch.unique(targets)
    num_classes = len(classes)
    
    if not 0 < validation_size < len(targets):
        raise ValueError("validation_size must be between 0 and length of targets.")
    
    if validation_size % num_classes != 0:
        raise ValueError("validation_size must be divisible by the number of classes.")
    
    val_per_class = validation_size // num_classes
    generator = torch.Generator().manual_seed(seed)
    
    train_indices = []
    val_indices = []
    
    for cls in classes:
        indices = torch.where(targets == cls)[0]
        
        if val_per_class >= len(indices):
            raise ValueError(f"Not enough samples in class {cls} to allocate {val_per_class} validation samples.")
        
        order = torch.randperm(len(indices), generator=generator)
        indices = indices[order]
        
        val_indices.extend(indices[:val_per_class].tolist())
        train_indices.extend(indices[val_per_class:].tolist())
        
    return train_indices, val_indices

def build_dataloaders(config):
    data_config = config['dataset']
    train_config = config['training']
    
    if data_config["name"].lower() != "cifar100":
        raise ValueError("Currently only CIFAR-100 dataset is supported.")
    
    if data_config["image_size"] != 32 or data_config["channels"] != 3:
        raise ValueError("CIFAR-100 images must be 32x32 with 3 channels.")
    
    if data_config["num_classes"] != 100:
        raise ValueError("CIFAR-100 dataset must have 100 classes.")
    
    if data_config["normalization"] != "minus_one_to_one":
        raise ValueError("CIFAR-100 dataset must be normalized to [-1, 1].")
    
    train_transforms = build_transforms(random_horizontal_flip=data_config["random_flip"])
    val_transforms = build_transforms(random_horizontal_flip=False)
    
    train_source = datasets.CIFAR100(root=data_config["root"], train=True, download=data_config["download"], transform=train_transforms)
    val_source = datasets.CIFAR100(root=data_config["root"], train=True, download=False, transform=val_transforms)
    
    train_indices, val_indices = stratified_split(targets=train_source.targets, validation_size=data_config["validation_size"], seed=data_config["split_seed"])
    
    train_dataset = Subset(train_source, train_indices)
    val_dataset = Subset(val_source, val_indices)
    
    loader_generator = torch.Generator().manual_seed(config["experiment"]["seed"])
    
    train_loader = DataLoader(train_dataset, batch_size=train_config["batch_size"], shuffle=True, num_workers=data_config["num_workers"],drop_last=False, generator=loader_generator)
    val_loader = DataLoader(val_dataset, batch_size=train_config["batch_size"], shuffle=False, num_workers=data_config["num_workers"], drop_last=False)
    
    split_indices = {
        "train": train_indices,
        "validation": val_indices,}
    
    return train_loader, val_loader, split_indices

def build_test_loader(config):
    test_dataset = datasets.CIFAR100(
        root=config["dataset"]["root"],
        train=False,                    
        download=config["dataset"]["download"],
        transform=build_transforms(
            random_horizontal_flip=False
        ),
    )

    return DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["num_workers"],
        drop_last=False,
    )