"""the unet for cifar-100
    x: [B, 3, 32, 32] 
    t: [B] floating time from [0,1]
    labels: [B] tensor.torch.long from 0 to 99
    prediction: [B, 3, 32, 32]
        Diffusion: noise prediction
        Flow matching: velocity prediction
    initial characterize gram: 32*32*64 → 16*16*128 → 8*8*128 → 4*4*128
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def _group_norm(channels):
    # group norm with maximum 32 groups and ensure the groups can be divided by the channels
    groups = min(32, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class TimeEmbedding(nn.Module):
    def __init__(self, dim, time_scale=1000.0):
        super().__init__()
        if dim < 4:
            raise ValueError("Time embedding dimension must be >= 4")
        half = dim // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half).float() / (half - 1)
        )
        self.register_buffer("frequencies", frequencies)
        self.dim = dim
        self.time_scale = time_scale
    
    def forward(self, t):
        # [B, 1] × [1, dim//2]
        angles = t.float()[:, None] * self.time_scale * self.frequencies[None]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return F.pad(embedding, (0, self.dim % 2))
    
class ResBlock(nn.Module):
    # ResBlock with group normalization and time embedding. Keep the H and W the same.
    
    def __init__(self, in_channels, out_channels, condition_dim, dropout=0.1):
        super().__init__()
        
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.condition_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, out_channels * 2)
        )
        
        self.norm2 = _group_norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        self.skip = (nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1))
        
    def forward(self, x, condition):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.condition_projection(condition).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)
    
class AttentionBlock(nn.Module):
    # Attention block with group normalization. Keep the H and W the same.
    
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.projection = nn.Conv2d(channels, channels, 1)
        self.num_heads = num_heads
        
    def forward(self, x):
        # x: [B, C, H, W] batch, channel, height, width
        B, C, H, W = x.shape
        h = self.norm(x)
        #qkv: [B, 3, num_heads, C // num_heads, H * W]
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = [tensor.transpose(-2, -1) for tensor in qkv.unbind(dim=1)]
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        h = h.transpose(-2, -1).reshape(B, C, H, W)
        return x + self.projection(h)
    
class Downsample(nn.Module):
    # Downsample by a factor of 2 using strided convolution.
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)
    
class Upsample(nn.Module):
    # Upsample by a factor of 2 using nearest neighbor interpolation followed by a convolution.
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)

class _Stage(nn.Module):
    # A stage of the UNet, consisting of multiple ResBlocks and an optional AttentionBlock.
    
    def __init__(self, in_channels, out_channels, condition_dim, num_blocks, dropout, attention, num_heads):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResBlock(in_channels if i == 0 else out_channels, out_channels, condition_dim, dropout)
            for i in range(num_blocks)
        ])
        self.attention = AttentionBlock(out_channels, num_heads) if attention else nn.Identity()
        
    def forward(self, x, condition):
        for block in self.blocks:
            x = block(x, condition)
        return self.attention(x)

class UNet(nn.Module): 
    # the input and output are both [B, 3, 32, 32], the time embedding is [B, 256]

    def __init__(self, in_channels=3, base_channels=64, channel_mult=(1,2,2,2), num_res_blocks=2, attention_resolutions=(16,),
                 num_attention_heads=4, dropout=0.1, time_embedding_dim=256, num_classes=100,
                 conditional=True, image_size=32):
        super().__init__()
        
        if not channel_mult or base_channels < 1 or any(m < 1 for m in channel_mult):
            raise ValueError("Invalid channel multiplier or base channels"  )
        if num_res_blocks < 1:
            raise ValueError("Number of residual blocks must be >= 1")
        if image_size % (2 ** (len(channel_mult) -1)) != 0:
            raise ValueError("Image size must be divisible by 2^len(channel_mult)")
        if not 0 <= dropout < 1 or (conditional and num_classes < 1):
            raise ValueError("Invalid dropout or number of classes")
        
        self.in_channels = in_channels
        self.image_size = image_size
        self.conditional = conditional
        self.time_embedding = TimeEmbedding(time_embedding_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim)
        )
        self.class_embedding = (
            nn.Embedding(num_classes, time_embedding_dim) if conditional else None
        )
        # channel_mult: (1, 2, 2, 2) for 32x32 images, resulting in channels: [64, 128, 128, 128]
        channels = [base_channels * m for m in channel_mult]
        resolutions = [image_size // (2 ** i) for i in range(len(channels))]
        if not set(attention_resolutions).issubset(set(resolutions)):
            raise ValueError("Attention resolutions must be a subset of the available resolutions")
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = base_channels
        
        for i, out_channels in enumerate(channels):
            self.encoders.append(_Stage(
                in_channels=current,
                out_channels=out_channels,
                condition_dim=time_embedding_dim,
                num_blocks=num_res_blocks,
                dropout=dropout,
                attention=resolutions[i] in attention_resolutions,
                num_heads=num_attention_heads
            ))
            current = out_channels
            if i < len(channels) - 1:
                self.downsamples.append(Downsample(current))
        self.middle = nn.ModuleList([
            ResBlock(current, current, time_embedding_dim, dropout),
            ResBlock(current, current, time_embedding_dim, dropout),
        ])
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        # the decoder mirrors the encoder, and channels is the sum of the encoder channels and the skip connection channels
        for i in reversed(range(len(channels))):
            out_channels = channels[i]
            self.decoders.append(_Stage(
                in_channels=current + out_channels,
                out_channels=out_channels,
                condition_dim=time_embedding_dim,
                num_blocks=num_res_blocks,
                dropout=dropout,
                attention=resolutions[i] in attention_resolutions,
                num_heads=num_attention_heads
            ))
            current = out_channels
            if i > 0:
                self.upsamples.append(Upsample(current))
        
        self.output  = nn.Sequential(
            _group_norm(current), nn.SiLU(), nn.Conv2d(current, in_channels, 3, padding=1)
        )
        
    def forward(self, x, t, labels=None):
        # x: [B, 3, 32, 32], t: [B], labels: [B]
        if x.ndim != 4:
            raise ValueError("x must have shape [B, C, H, W]")
        
        B, C, H, W = x.shape
        
        if C != self.in_channels or H != self.image_size or W != self.image_size:
            raise ValueError("Input image shape does not match the model")
        if t.ndim != 1 or t.shape[0] != B:
            raise ValueError("t must have shape [B]")
        if not t.is_floating_point():
            raise ValueError("t must be a floating-point tensor")
        if t.device != x.device:
            raise ValueError("t and x must be on the same device")
        # time embedding
        condition = self.time_mlp(self.time_embedding(t))
        if self.conditional:
            if labels is None or labels.shape != (x.shape[0],):
                raise ValueError("Labels must be provided for conditional models and have the same batch size as input" )
            if labels.dtype != torch.long or labels.device != x.device:
                raise ValueError("Labels must be of type torch.long and on the same device as input")
            condition = condition + self.class_embedding(labels)
        elif labels is not None:
            raise ValueError("Labels should not be provided for unconditional models")
        
        # encoder
        h = self.input_conv(x)
        skips = []
        for i, stage in enumerate(self.encoders):
            h = stage(h, condition)
            skips.append(h)
            if i < len(self.downsamples):
                h = self.downsamples[i](h)
        for block in self.middle:
            h = block(h, condition)
        # decoder
        for i,stage in enumerate(self.decoders):
            skip = skips.pop()
            h = stage(torch.cat([h, skip], dim=1), condition)
            if i < len(self.upsamples):
                h = self.upsamples[i](h)
        return self.output(h)
    
def build_unet(config):
    # build a UNet model from a configuration dictionary
    model = config["model"]
    data = config["dataset"]
    if model.get("architecture", "unet") != "unet":
        raise ValueError("Only 'unet' architecture is supported")
    return UNet(
        in_channels = data["channels"],
        base_channels = model["base_channels"],
        channel_mult = tuple(model["channel_multiplier"]),
        num_res_blocks = model["num_res_blocks"],
        attention_resolutions = tuple(model["attention_resolutions"]),
        num_attention_heads = model["num_attention_heads"],
        dropout = model["dropout"],
        time_embedding_dim = model["time_embedding_dim"],
        num_classes = data["num_classes"],
        conditional = data["conditional"],
        image_size = data["image_size"],
    )
    
def smoke_test():
    # a simple test to check if the UNet model can process a random input
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = UNet(base_channels=16, time_embedding_dim=64).to(device)
    x = torch.randn(2, 3, 32, 32, device=device)
    t = torch.tensor([0.25, 0.75], device=device)
    labels = torch.tensor([0, 99], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        prediction = model(x, t, labels)
        assert prediction.shape == x.shape
        assert torch.isfinite(prediction).all()
        assert not torch.allclose(prediction, model(x, t, labels.flip(0)))

    model.train()
    loss = model(x, t, labels).square().mean()
    loss.backward()
    embedding_grad = model.class_embedding.weight.grad
    assert embedding_grad is not None and torch.isfinite(embedding_grad).all()
    assert embedding_grad.abs().sum() > 0
    print(f"U-Net smoke test passed: device={device}, output={tuple(prediction.shape)}")
    
if __name__ == "__main__":
    smoke_test()