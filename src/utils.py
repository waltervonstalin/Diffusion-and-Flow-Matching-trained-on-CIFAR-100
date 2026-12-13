# the common functions for sampling and training

import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.utils import save_image

def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)
    
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
def save_image_grid(images, path, nrow=8):
    # save the images
    # images: [B,3,H,W] range from [-1,1]
    # path: the storage path
    # nrow: the number of pictures in one row
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    images = images.detach().float().cpu()
    images = (images.clamp(-1,1)+1)/2
    save_image(images,str(path),nrow=nrow)
    