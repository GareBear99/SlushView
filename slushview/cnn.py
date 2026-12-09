"""SlushView CNN stage (PyTorch, CPU-trainable): front -> 8-view tile.

This is the bridge between the numpy proof MLP (32px, PSNR 18.86) and
the pool latent-diffusion model (config.py): a UNet that predicts all
8 azimuths (colour+normal) in one pass, so views are consistent by
construction. Same runner contract. It is also the CPU student shape:
few M params, dynamic-int8 quantizable, cache-first local route.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
    def forward(self, x):
        x = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(x)))

class SlushViewCNN(nn.Module):
    """front (3,H,W) -> views (8*6,H,W): 8 azimuths x (colour+normal)."""
    def __init__(self, base=48, views=8):
        super().__init__()
        self.views = views
        self.e1 = Block(3, base)            # 96
        self.e2 = Block(base, base*2)       # 48
        self.e3 = Block(base*2, base*4)     # 24
        self.e4 = Block(base*4, base*8)     # 12
        self.mid = Block(base*8, base*8)    # 6 after pool in forward
        self.d4 = Block(base*8 + base*8, base*4)
        self.d3 = Block(base*4 + base*4, base*2)
        self.d2 = Block(base*2 + base*2, base)
        self.d1 = Block(base + base, base)
        self.out = nn.Conv2d(base, views*6, 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.fill_(2.0)        # sigmoid -> white-ish start
    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        m = self.mid(F.avg_pool2d(e4, 2))
        d = self.d4(torch.cat([F.interpolate(m, size=e4.shape[-2:],
                                             mode="bilinear", align_corners=False), e4], 1))
        d = self.d3(torch.cat([F.interpolate(d, size=e3.shape[-2:],
                                             mode="bilinear", align_corners=False), e3], 1))
        d = self.d2(torch.cat([F.interpolate(d, size=e2.shape[-2:],
                                             mode="bilinear", align_corners=False), e2], 1))
        d = self.d1(torch.cat([F.interpolate(d, size=e1.shape[-2:],
                                             mode="bilinear", align_corners=False), e1], 1))
        return torch.sigmoid(self.out(d))

    def predict_views(self, front_np):
        """front HxWx3 float -> {azimuth: (colour, normal)} numpy."""
        from .render2 import AZIMUTHS
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(front_np).permute(2, 0, 1)[None].float()
            y = self(x)[0].numpy()
        out = {}
        for i, az in enumerate(AZIMUTHS):
            out[az] = (y[i*6:i*6+3].transpose(1, 2, 0),
                       y[i*6+3:i*6+6].transpose(1, 2, 0))
        return out

def count_params(m):
    return sum(p.numel() for p in m.parameters())
