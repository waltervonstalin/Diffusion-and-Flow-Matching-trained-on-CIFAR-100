# share the same setting with U-net: model(x_t, t, labels) -> velocity
# t = 0 is the standard Gaussian noise, t = 1 is the data distribution
# training x_t = (1-t) * noise + t*images the target velocity is [images - noise]
# sampling start from the standard Gaussian noise and use Euler to solve ODE

import torch
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

class FlowMatching():
    def __init__(self, path = "linear", coupling = "independent", time_distribution = "uniform", time_min = 0.0, time_max = 1.0):
        super().__init__()
        if (path, coupling, time_distribution, time_min, time_max) != ("linear", "independent", "uniform", 0., 1.):
            raise ValueError("Supported flow: linear path, independent coupling, uniform time on [0,1]")
        self.path = path
        self.coupling = coupling
        self.time_distribution = time_distribution
        self.time_min = float(time_min)
        self.time_max = float(time_max)
        
    def sample_time(self, batch_size, device, generator=None):
        # independent sampling t of each picture, output is the float32 tensor of shape [B]
        if not isinstance(batch_size, Integral) or batch_size <= 0:
            raise ValueError("Value Error: batch_size must be a positive integer.")
        return torch.rand(batch_size, device=device, generator=generator)
    
    def interpolate(self, images, noise, t):
        # images: [B, C, H, W], noise: [B, C, H, W], t: [B]
        # output: [B, C, H, W]
        time_image = t.to(dtype=images.dtype)[:, None, None, None]
        x_t = (1.0 - time_image) * noise + time_image * images
        target_velocity = images - noise
        return x_t, target_velocity
    
    def training_loss(self, model, images, labels=None, *, noise=None, t=None):
        # computing the scalar MSE Loss
        # images should be in the range of [-1, 1] and from dataset.py
        if noise is None:
            noise = torch.randn_like(images)
        if t is None:
            t = self.sample_time(images.shape[0], images.device)
        x_t, target_velocity = self.interpolate(images, noise, t)
        prediction = model(x_t, t, labels)
        loss = F.mse_loss(prediction.float(), target_velocity.float())
        return loss
    
    @torch.no_grad()
    def sample(self, model, shape=None, labels=None, *, num_steps=50, sampler="euler", device=None, seed=None,
               initial_noise=None, clamp=False):
        # Return [B,C,H,W]; only clamp=True guarantees the range [-1,1].
        # shape: [B, C, H, W]
        # labels: [B], torch.long
        # num_steps Euler NFE=N
        # seed: local random seed
        # initial_noise: if not None, use it as the initial noise, otherwise use the standard Gaussian noise
        # clamp: if True, clamp the output to [-1, 1]
        if sampler not in ["euler"]:
            raise ValueError(f"Setting Error: sampler must be 'euler', but got {sampler}.")
        if seed is not None and initial_noise is not None:
            raise ValueError("Setting Error: seed and initial_noise cannot be used together.")
        
        parameter = next(model.parameters(),None)
        if device is None:
            device = parameter.device if parameter is not None else torch.device("cpu")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if parameter is not None and parameter.device != device:
            raise ValueError(f"model is on {parameter.device}, but device is {device}.")
        dtype = parameter.dtype if parameter is not None else torch.float32
        
        if initial_noise is not None:
            if not isinstance(initial_noise, torch.Tensor):
                raise ValueError("Value Error: initial_noise must be a torch.Tensor.")
            if initial_noise.device != device:
                raise ValueError(f"Setting Error: initial_noise is on {initial_noise.device}, but device is {device}.")
            if initial_noise.dtype != dtype:
                raise ValueError(f"Setting Error: initial_noise is of dtype {initial_noise.dtype}, but model parameters are of dtype {dtype}.")
            x = initial_noise.to(device=device, dtype=dtype).clone()
        else:
            if shape is None or len(shape) != 4 or any(not isinstance(s, Integral) or s <= 0 for s in shape):
                raise ValueError("Value Error: shape must be a list of 4 positive integers.")
            generator = None
            if seed is not None:
                generator = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn(tuple(shape),device=device, dtype=dtype, generator=generator)
            
        if labels is not None:
            if not isinstance(labels, torch.Tensor):
                raise ValueError("Value Error: labels must be a torch.Tensor.")
            labels = labels.to(device=device)
            
        dt = 1.0/num_steps
        was_training = model.training
        model.eval()
        try:
            for step in range(num_steps):
                t = torch.full((x.shape[0],),step/num_steps, device=device, dtype=torch.float32)
                v1 = model(x, t, labels)
                x = x + v1 * dt
            return x.clamp(-1.0, 1.0) if clamp else x
        finally:
            model.train(was_training)
            
def build_flow_matching(config):
    # read the flow matching settings from yaml file.
    settings = config.get("flow_matching", {})
    allowed = {"path", "coupling", "time_distribution", "time_min", "time_max"}
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"Setting Error: Unknown flow_matching settings: {unknown}")
    return FlowMatching(**settings)

