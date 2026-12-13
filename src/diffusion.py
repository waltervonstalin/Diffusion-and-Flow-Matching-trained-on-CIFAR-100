# Diffusion Model Implementation
# Cifar-100 dataset using the epilson to predict and training. DDPM/DDIM to sampling
# Only to realize linear beta schedule, epsilon prediction functions

import torch
from torch import nn
from torch.nn import functional as F 

from numbers import Integral

class Diffusion(nn.Module):
    def __init__(self, num_timesteps=1000, beta_schedule="linear", beta_start=0.0001, beta_end=0.02,
                 prediction_type="epsilon", variance_type="fixed_small"):
        
        super().__init__()
        
        if (beta_schedule, prediction_type, variance_type) != ("linear", "epsilon", "fixed_small"):
            raise ValueError("Supported diffusion settings: linear, epsilon, fixed_small")
        if num_timesteps < 2 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Expected T >= 2 and 0 < beta_start <= beta_end < 1")
        self.num_timesteps = int(num_timesteps)
        self.prediction_type = prediction_type
        self.variance_type = variance_type
        self.beta_schedule = beta_schedule
        
        betas = torch.cat([
            torch.zeros(1, dtype=torch.float64), torch.linspace(beta_start,beta_end,num_timesteps,dtype=torch.float64),
        ])
        alphas = 1.0-betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        previous = torch.cat([torch.ones(1,dtype=torch.float64), alpha_bars[:-1]])
        denominator = (1.0 - alpha_bars).clamp_min(1e-20)
        
        posterior_variance = betas * (1.0-previous)/denominator
        mean_coef_clean = betas*previous.sqrt()/denominator
        mean_coef_noisy = (1.0-previous)*alphas.sqrt()/denominator
        
        posterior_variance[0]=0.0
        mean_coef_clean[0]=1.0
        mean_coef_noisy[0]=0.0
        
        for name, table in {
            "betas": betas,
            "alphas": alphas,
            "alpha_bars": alpha_bars,
            "posterior_variance": posterior_variance,
            "mean_coef_clean": mean_coef_clean,
            "mean_coef_noisy": mean_coef_noisy,
        }.items():
            self.register_buffer(name,table.float())
            
    def _check_k(self, k, images, minimum=0):
        if not isinstance(k, torch.Tensor) or k.shape != (images.shape[0],):
            raise ValueError("Value Error:K must have shape [B]")
        if k.dtype != torch.long or k.device != images.device:
            raise ValueError("Value Error: K must be torch.long on the same devices as images")
        if self.betas.device != images.device:
            raise ValueError("Device Error: Images and beta are not on the same device")
        if ((k<minimum)|(k>self.num_timesteps)).any().item():
            raise ValueError(f"Steps Error: K must between {minimum} and {self.num_timesteps}") 
    
    @staticmethod
    def _extract(table, k ,images):
        return table[k].to(dtype=images.dtype)[:,None, None, None]
    
    def sample_time(self, batch_size, device, generator=None):
        # return integer time of [B], range(1...T) including T
        if not isinstance(batch_size,Integral) or batch_size<1:
            raise ValueError("Value Error: batch_size must be a positive integer")
        return torch.randint(1, self.num_timesteps+1,(batch_size,), device=device, generator=generator)
    
    def add_noise(self, images, k, noise=None):
        # adding noise to the images
        if noise is None:
            noise = torch.randn_like(images)
        if noise.shape != images.shape or noise.dtype != images.dtype or noise.device != images.device:
            raise ValueError("Error: noise must match images in shape,dtype and device")
        alpha_bar = self._extract(self.alpha_bars, k, images)
        return alpha_bar.sqrt()*images + (1.0-alpha_bar).sqrt()*noise
    
    def training_loss(self, model, images, labels=None, *, noise=None, k=None):
        # return the epsilon prediction MSE, the traning images is defined to [-1,1]
        # noise/k is used to verified or testing
        
        if k is None:
            k = self.sample_time(images.shape[0], images.device)
        self._check_k(k, images, minimum=1)
        if noise is None:
            noise = torch.randn_like(images)
        noisy_images = self.add_noise(images, k, noise)
        time = k.float()/self.num_timesteps
        prediction = model(noisy_images, time, labels)
        if prediction.shape != images.shape:
            raise ValueError("Output Error: Model output must have the same shape as images")
        return F.mse_loss(prediction.float(), noise.float())
    
    def predict_clean(self, noisy_images, k, predicted_noise, clip_denoised=False):
        # predict the x_0 estimation from epsilon
        self._check_k(k, noisy_images, minimum=1)
        alpha_bar = self._extract(self.alpha_bars, k, noisy_images)
        clean = (noisy_images - (1.0-alpha_bar).sqrt() * predicted_noise)/alpha_bar.sqrt()
        return clean.clamp(-1.0,1.0) if clip_denoised else clean
    
    @torch.no_grad()
    def sample(self, model, shape=None, labels=None, *, sampler="ddim", num_steps=None, eta=0.0,
               device=None, seed=None, initial_noise=None, clip_denoised=True, clamp=False):
        # generate images from standard Gaussian Noise return tensor[B,C,H,W]
        # sampler="ddpm", must finished T steps. nums_steps must be None or T
        # sampler="ddim", support steps from 1...T  eta=0 is updated
        # eta: determined the random range of DDIM. range is [0,1]. for ddpm set eta=0
        # seed: local generator 
        # initial_noise: provide the same starting point
        # clip_denoised: regularized the predicted clean images for each steps, default True.
        # clamp: determined the output clamp to range [-1,1], default False
        # NFE=num_steps
        
        if sampler not in ("ddim","ddpm"):
            raise ValueError("Setting Error: Sampler must be ddim or ddpm")
        if not 0.0<=eta<=1.0:
            raise ValueError("Value Error: eta must between 0 and 1")
        if sampler == "ddpm" and eta != 0.0:
            raise ValueError("Value Error: for ddpm sampler please set the eta=0")
        
        if num_steps is None:
            num_steps = self.num_timesteps if sampler == "ddpm" else min(50, self.num_timesteps)
        
        if isinstance(num_steps, bool) or not isinstance(num_steps, Integral)or not 1<=num_steps<=self.num_timesteps:
            raise ValueError("Value Error: nums_steps must be an integer between 1 and T")
        if sampler == "ddpm" and num_steps !=  self.num_timesteps:
            raise ValueError("Sampler Error: ddpm needs all T steps, use ddim for fewer steps")
        if initial_noise is not None and seed is not None:
            raise ValueError("Setting Error: cannot use both seed and initial_noise. use either")
        
        parameter = next(model.parameters(), None)
        device = torch.device(device if device is not None else(
            parameter.device if parameter is not None else self.betas.device
        ))
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self.betas.device != device or (parameter is not None and parameter.device != device):
            raise ValueError("Setting Error: model and diffusion are not on the same device")
        
        # keep the sampling status as float32, used the autocast for mixed precision
        if parameter is not None and parameter.dtype != torch.float32:
            raise ValueError("Precision Error: keep model weights float32; use autocast for mixed precision")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(seed)
        
        if initial_noise is not None:
            x = initial_noise.to(device=device, dtype=torch.float32).clone()
        else:
            x = torch.randn(tuple(shape), device=device, generator=generator)
        
        if labels is not None:
            if not isinstance(labels, torch.Tensor):
                raise ValueError("Value Error: labels must be a tensor")
            labels = labels.to(device)
            
        # T->...->0 we have N space
        times = torch.linspace(self.num_timesteps, 0 , num_steps+1).round().long().tolist()
        was_training = model.training
        model.eval()
        try:
            for current, previous in zip(times[:-1],times[1:]):
                k = torch.full((x.shape[0],), current, device=device, dtype=torch.long)
                predicted_noise = model(x, k.float()/self.num_timesteps, labels).float()
                if predicted_noise.shape != x.shape:
                    raise ValueError("Value Error: model output must match the sampling shape")
                clean = self.predict_clean(x, k, predicted_noise, clip_denoised)
                
                if sampler == "ddpm":
                    mean = (self.mean_coef_clean[current]*clean + self.mean_coef_noisy[current]*x)
                    if current>1:
                        noise = torch.randn(x.shape, device=device, generator=generator)
                        x = mean+self.posterior_variance[current].sqrt()*noise
                    else:
                        x = mean # not add noise at the last step
                else:
                    a_current = self.alpha_bars[current]
                    a_previous = self.alpha_bars[previous]
                    if clip_denoised:
                        predicted_noise = (x-a_current.sqrt()*clean)/(1.0-a_current).sqrt()
                    sigma = eta*((1.0-a_previous)/(1.0-a_current)*(1.0-a_current/a_previous)).clamp_min(0).sqrt()
                    direction = (1.0-a_previous-sigma.square()).clamp_min(0).sqrt()
                    x = a_previous.sqrt()*clean+direction*predicted_noise
                    if eta>0 and previous>0:
                        x = x+sigma*torch.randn(x.shape, device=device, generator=generator)
            return x.clamp(-1,1) if clamp else x
        finally:
            model.train(was_training)

def build_diffusion(config):
    # read the experiment settings from diffusion.yaml
    settings = config.get("diffusion",{})
    allowed = {
        "num_timesteps", "beta_schedule", "beta_start", "beta_end", "prediction_type", "variance_type"
    }
    unknown = set(settings)-allowed
    if unknown:
        raise ValueError(f"Setting Error: unsupported diffusion settings{sorted(unknown)}")
    return Diffusion(**settings)


        