"""Super-resolução Real-ESRGAN (realesr-general-x4v3, arquitetura SRVGGNetCompact) sem dependência do basicsr.
Pesos: github.com/xinntao/Real-ESRGAN releases v0.2.5.0
"""
import os, torch, torch.nn as nn, torch.nn.functional as F, numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))

class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

class Upscaler:
    """denoise: 0 = só o modelo wdn (mais suave), 1 = só o modelo x4v3 (mais detalhe)."""
    def __init__(self, denoise=0.5):
        a = torch.load(os.path.join(HERE, "models", "realesr-general-x4v3.pth"), map_location="cpu")
        b = torch.load(os.path.join(HERE, "models", "realesr-general-wdn-x4v3.pth"), map_location="cpu")
        ka = "params" if "params" in a else list(a.keys())[0]
        kb = "params" if "params" in b else list(b.keys())[0]
        sd = {k: denoise * a[ka][k] + (1 - denoise) * b[kb][k] for k in a[ka]}
        self.net = SRVGGNetCompact()
        self.net.load_state_dict(sd, strict=True)
        self.net = self.net.cuda().half().eval()

    @torch.no_grad()
    def __call__(self, bgr):
        """bgr uint8 HxWx3 -> bgr uint8 (4H)x(4W)x3"""
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).cuda().half().permute(2, 0, 1).unsqueeze(0) / 255.0
        y = self.net(x).clamp_(0, 1)
        y = (y[0].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
        return y[:, :, ::-1]

def upscale_to(up, crop, size, blend=0.65):
    """aumenta o recorte com IA e reduz ao tamanho final; mistura com bicúbico p/ manter textura natural."""
    sr = cv2.resize(up(crop), size, interpolation=cv2.INTER_AREA)
    if blend >= 1: return sr
    bi = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(sr, blend, bi, 1 - blend, 0)
