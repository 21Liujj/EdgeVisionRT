"""RTMDet-Ins-tiny network and post-processing in plain PyTorch/NumPy.

An equivalent re-implementation (not the mmdet code) of CSPNeXt + CSPNeXtPAFPN +
RTMDetInsSepBNHead, loading the official OpenMMLab checkpoint with strict=True.
Correctness must be established against ground truth, not assumed from loading.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rtmdet_boxes import (MEAN, STD, SIZE, STRIDES, OUTPUT_NAMES, _NoTimer, _nms,
                           letterbox_canvas, preprocess, decode_boxes, to_source_box)


class ConvModule(nn.Module):
    def __init__(self, c_in, c_out, k, s=1, p=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)  # mmcv SyncBN default eps=1e-5 (not YOLOX's 1e-3)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.depthwise_conv = ConvModule(c_in, c_in, k, 1, k // 2, groups=c_in)
        self.pointwise_conv = ConvModule(c_in, c_out, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class Block(nn.Module):
    def __init__(self, channels, add_identity):
        super().__init__()
        self.conv1 = ConvModule(channels, channels, 3, 1, 1)
        self.conv2 = DepthwiseSeparable(channels, channels, 5)
        self.add_identity = add_identity

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return x * F.hardsigmoid(self.fc(F.adaptive_avg_pool2d(x, 1)))


class CSPLayer(nn.Module):
    def __init__(self, c_in, c_out, blocks, add_identity, attention):
        super().__init__()
        mid = int(c_out * 0.5)
        self.main_conv = ConvModule(c_in, mid, 1)
        self.short_conv = ConvModule(c_in, mid, 1)
        self.final_conv = ConvModule(2 * mid, c_out, 1)
        self.blocks = nn.Sequential(*[Block(mid, add_identity) for _ in range(blocks)])
        self.attention = ChannelAttention(2 * mid) if attention else None

    def forward(self, x):
        out = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), 1)
        if self.attention is not None:
            out = self.attention(out)
        return self.final_conv(out)


class SPPBottleneck(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = ConvModule(c_in, c_in // 2, 1)
        self.conv2 = ConvModule(c_in // 2 * 4, c_out, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [F.max_pool2d(x, k, 1, k // 2) for k in (5, 9, 13)], 1))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        widen, deepen = 0.375, 0.167
        arch = [(64, 128, 3, True, False), (128, 256, 6, True, False), (256, 512, 6, True, False),
                (512, 1024, 3, False, True)]
        base = int(arch[0][0] * widen)
        self.stem = nn.Sequential(ConvModule(3, base // 2, 3, 2, 1), ConvModule(base // 2, base // 2, 3, 1, 1),
                                  ConvModule(base // 2, base, 3, 1, 1))
        for n, (c_in, c_out, blocks, identity, spp) in enumerate(arch, 1):
            c_in, c_out = int(c_in * widen), int(c_out * widen)
            layers = [ConvModule(c_in, c_out, 3, 2, 1)]
            if spp:
                layers.append(SPPBottleneck(c_out, c_out))
            layers.append(CSPLayer(c_out, c_out, max(round(blocks * deepen), 1), identity, True))
            setattr(self, f'stage{n}', nn.Sequential(*layers))

    def forward(self, x):
        x = self.stage1(self.stem(x))
        c3 = self.stage2(x)
        c4 = self.stage3(c3)
        return c3, c4, self.stage4(c4)


class Neck(nn.Module):
    def __init__(self, channels=(96, 192, 384), out=96):
        super().__init__()
        self.reduce_layers = nn.ModuleList(ConvModule(channels[i], channels[i - 1], 1) for i in (2, 1))
        self.top_down_blocks = nn.ModuleList(CSPLayer(channels[i - 1] * 2, channels[i - 1], 1, False, False)
                                             for i in (2, 1))
        self.downsamples = nn.ModuleList(ConvModule(channels[i], channels[i], 3, 2, 1) for i in (0, 1))
        self.bottom_up_blocks = nn.ModuleList(CSPLayer(channels[i] * 2, channels[i + 1], 1, False, False)
                                              for i in (0, 1))
        self.out_convs = nn.ModuleList(ConvModule(c, out, 3, 1, 1) for c in channels)

    def forward(self, inputs):
        inner = [inputs[2]]
        for n, idx in enumerate((2, 1)):
            high = self.reduce_layers[n](inner[0])
            inner[0] = high
            up = F.interpolate(high, scale_factor=2.0, mode='nearest')
            inner.insert(0, self.top_down_blocks[n](torch.cat([up, inputs[idx - 1]], 1)))
        outs = [inner[0]]
        for idx in (0, 1):
            down = self.downsamples[idx](outs[-1])
            outs.append(self.bottom_up_blocks[idx](torch.cat([down, inner[idx + 1]], 1)))
        return [conv(x) for conv, x in zip(self.out_convs, outs)]


class MaskFeat(nn.Module):
    def __init__(self, channels=96, prototypes=8):
        super().__init__()
        self.fusion_conv = nn.Conv2d(3 * channels, channels, 1)
        self.stacked_convs = nn.Sequential(*[ConvModule(channels, channels, 3, 1, 1) for _ in range(4)])
        self.projection = nn.Conv2d(channels, prototypes, 1)

    def forward(self, features):
        size = features[0].shape[-2:]
        fused = [features[0]] + [F.interpolate(f, size=size, mode='bilinear', align_corners=False)
                                 for f in features[1:]]
        return self.projection(self.stacked_convs(self.fusion_conv(torch.cat(fused, 1))))


class Head(nn.Module):
    def __init__(self, channels=96, classes=80):
        super().__init__()

        def tower():
            return nn.ModuleList(nn.ModuleList(ConvModule(channels, channels, 3, 1, 1) for _ in range(2))
                                 for _ in STRIDES)
        self.cls_convs, self.reg_convs, self.kernel_convs = tower(), tower(), tower()
        for level in (1, 2):  # share_conv=True: convolutions shared, batch norms per level
            for i in range(2):
                self.cls_convs[level][i].conv = self.cls_convs[0][i].conv
                self.reg_convs[level][i].conv = self.reg_convs[0][i].conv
        self.rtm_cls = nn.ModuleList(nn.Conv2d(channels, classes, 1) for _ in STRIDES)
        self.rtm_reg = nn.ModuleList(nn.Conv2d(channels, 4, 1) for _ in STRIDES)
        self.rtm_kernel = nn.ModuleList(nn.Conv2d(channels, 169, 1) for _ in STRIDES)
        self.mask_head = MaskFeat(channels)

    def forward(self, features):
        cls, reg, kernel = [], [], []
        for level, (x, stride) in enumerate(zip(features, STRIDES)):
            c, r, k = x, x, x
            for layer in self.cls_convs[level]:
                c = layer(c)
            for layer in self.kernel_convs[level]:
                k = layer(k)
            for layer in self.reg_convs[level]:
                r = layer(r)
            cls.append(self.rtm_cls[level](c))
            reg.append(F.relu(self.rtm_reg[level](r)) * stride)
            kernel.append(self.rtm_kernel[level](k))
        return cls, reg, kernel, self.mask_head(features)


class RTMDetIns(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.bbox_head = Head()

    def forward(self, x):
        cls, reg, kernel, mask_feat = self.bbox_head(self.neck(self.backbone(x)))
        return (*cls, *reg, *kernel, mask_feat)


def load(checkpoint):
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = {k: v for k, v in data['state_dict'].items() if not k.startswith('data_preprocessor.')}
    model = RTMDetIns()
    model.load_state_dict(state, strict=True)
    return model.eval()


def decode_masks(mask_feat, detections, meta, timer=None, grid=None):
    """Dynamic 3-layer convolution per instance; returns full-resolution boolean masks.
    grid: optional precomputed (2,H,W) source coordinates; None rebuilds it per call (E0)."""
    import cv2
    timer = timer or _NoTimer()
    if not detections:
        return []
    with timer('mask_grid'):
        feat = torch.from_numpy(np.asarray(mask_feat, np.float32))[0]
        _, h, w = feat.shape
        if grid is None:
            ys, xs = torch.meshgrid(torch.arange(h) * 8, torch.arange(w) * 8, indexing='ij')
            grid = torch.stack([xs, ys]).float()
    masks = []
    for det in detections:
        with timer('mask_conv'):
            px, py, stride = det['prior']
            relative = (torch.tensor([px, py], dtype=torch.float32)[:, None, None] - grid) / (stride * 8)
            x = torch.cat([relative, feat])[None]
            params = torch.from_numpy(np.asarray(det['kernel'], np.float32))
            w1, w2, w3, b1, b2, b3 = torch.split(params, [80, 64, 8, 8, 8, 1])
            x = F.relu(F.conv2d(x, w1.view(8, 10, 1, 1), b1))
            x = F.relu(F.conv2d(x, w2.view(8, 8, 1, 1), b2))
            x = F.conv2d(x, w3.view(1, 8, 1, 1), b3)
        with timer('interpolate'):
            x = F.interpolate(x, scale_factor=8, mode='bilinear', align_corners=False)
            probability = x[0, 0, :meta['new_h'], :meta['new_w']].sigmoid().numpy()
        with timer('inverse_map'):
            full = cv2.resize(probability, (meta['width'], meta['height']), interpolation=cv2.INTER_LINEAR)
            masks.append(full > 0.5)
    return masks
