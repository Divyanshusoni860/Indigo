"""
DeepIR-style deep image retargeting -- unofficial PyTorch re-implementation (v2).

Paper: Lin, Zhou, Chen. "DeepIR: A Deep Semantics Driven Framework for Image
Retargeting", arXiv:1811.07793. No official code was released, so this follows
the paper's Algorithm 1:

  1. VGG-19 features of the original image at 4 levels (relu1_1 .. relu4_1).
  2. Top level (4): shrink the feature map to the target width with
     Uniform Re-Sampling (UrS).
  3. For L = 4, 3, 2 (going down one level each time):
       a. feature deconvolution  -> F_R'  (L-BFGS, Eq. 6)
       b. UrS of the original features at that level -> F_R''
       c. two nearest-neighbour fields (retargeted -> original):
          phi'  from F_R'  (PatchMatch search, refined around the coarser level)
          phi'' from F_R'' (exact: UrS keeps whole columns, so the match is known)
       d. fuse them: phi = a*phi' + (1-a)*phi''  (Eq. 7)
       e. F_R = F_O warped by phi
  4. The level-1 NNF is a pixel mapping; the output is built by patch voting
     from the ORIGINAL image (no training, VGG is only a feature extractor).

v2 changes (v1 gave blurry output with scattered wrong-coloured specks):
  * v1 ran PatchMatch with a free, image-wide random search at every level and
    averaged two unrelated fields -> incoherent NNF -> the voting step averaged
    pixels from unrelated places (= blur + specks).  Now the search at each level
    is a *refinement* of the upsampled coarser NNF, restricted to +-window pixels
    and regularised towards it (--window, --smooth), exactly the coarse-to-fine
    behaviour of the paper's Fig. 1.
  * phi'' is computed exactly from the UrS column indices instead of searched.
  * optional small median filter on the NNF (--median) removes outliers.
  * voting radius is now a CLI option; default 1 (3x3) is sharper than the
    paper's 5x5 (--vote-radius 2 reproduces the paper).

Things the paper does not pin down (my choices, all tunable from the CLI):
  alphas (0.5/0.6/0.7), patch size, PatchMatch iterations, L-BFGS iterations,
  search window, and initialising the deconvolution from the UrS-resized features.

Only width shrinking (0 < ratio < 1) is implemented; use --axis h for height.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image


# --------------------------------------------------------------------------- #
# VGG-19 feature pyramid
# --------------------------------------------------------------------------- #
class VGGLevels(nn.Module):
    """Levels 1..4 = relu1_1, relu2_1, relu3_1, relu4_1 of VGG-19."""

    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            try:
                vgg = torchvision.models.vgg19(
                    weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
            except AttributeError:  # very old torchvision
                vgg = torchvision.models.vgg19(pretrained=True)
        else:  # only for smoke tests without internet
            try:
                vgg = torchvision.models.vgg19(weights=None)
            except TypeError:
                vgg = torchvision.models.vgg19(pretrained=False)
        feats = vgg.features.eval()
        for m in feats.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        # segs[k] maps level k  ->  level k+1   (segs[0]: image -> level 1)
        self.segs = nn.ModuleList(
            [feats[0:2], feats[2:7], feats[7:12], feats[12:21]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encode(self, rgb):
        """rgb: (1,3,H,W) in [0,1] -> list of 4 tensors (C,h,w)."""
        x = (rgb - self.mean) / self.std
        out = []
        for s in self.segs:
            x = s(x)
            out.append(x[0])
        return out

    def step(self, level, f):
        """CNN_{level-1}^{level}: features of level-1 -> features of level (level=2..4)."""
        return self.segs[level - 1](f)


# --------------------------------------------------------------------------- #
# Uniform re-sampling (Section 3.2)
# --------------------------------------------------------------------------- #
def urs(f, w_target):
    """Remove columns of f (C,h,w) to reach w_target, uniformly in the
    cumulative obscurity map. Returns (resized features, kept column indices)."""
    C, h, w = f.shape
    k = w - w_target
    if k <= 0:
        return f, torch.arange(w, device=f.device)
    m = f.sum(0)                           # importance map m(i,j)      (Eq. 1)
    u = -m.sum(0)                          # obscurity of each column   (Eq. 2)
    u = (u - u.min()) / (u.max() - u.min() + 1e-8)   # min-max normalisation
    s = torch.cumsum(u, 0)                 # cumulative obscurity       (Eq. 3)
    tau = s[-1] / k
    pts = (torch.arange(1, k + 1, device=f.device, dtype=f.dtype) - 0.5) * tau
    j = torch.searchsorted(s, pts, right=True).clamp(max=w - 1)   # bin of each sample (Eq. 4)
    remove = torch.zeros(w, dtype=torch.bool, device=f.device)
    remove[j] = True
    missing = k - int(remove.sum())
    if missing > 0:                        # several samples fell in one wide bin
        cand = torch.where(remove, torch.full_like(u, -1.0), u)
        remove[torch.topk(cand, missing).indices] = True
    keep = torch.nonzero(~remove).squeeze(1)                       # sorted ascending
    return f[:, :, keep], keep                                     # Eq. 5


def colmap(H, keep):
    """Exact NNF induced by UrS: retargeted (y, k) -> original (y, keep[k])."""
    W = keep.numel()
    y = torch.arange(H, device=keep.device)[:, None].expand(H, W)
    x = keep[None, :].expand(H, W)
    return torch.stack([y, x]).long()


# --------------------------------------------------------------------------- #
# Feature deconvolution (Eq. 6)
# --------------------------------------------------------------------------- #
def deconv(vgg, level, target, init, max_iter):
    """Find level-1 features x with CNN(x) ~= target (level features)."""
    x = init.clone()[None].requires_grad_(True)
    tgt = target[None]
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-10, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (vgg.step(level, x) - tgt).pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return x.detach()[0]


# --------------------------------------------------------------------------- #
# Nearest-neighbour field refinement (vectorised PatchMatch for the GPU)
# --------------------------------------------------------------------------- #
def upsample_nnf(prev, device):
    """NNF of level l+1 -> initial NNF of level l (grid x2, coordinates x2)."""
    up = prev.repeat_interleave(2, 1).repeat_interleave(2, 2) * 2
    up[0] += (torch.arange(up.shape[1], device=device) % 2)[:, None]
    up[1] += (torch.arange(up.shape[2], device=device) % 2)[None, :]
    return up


def _shift_nnf(nnf, dy, dx):
    """nnf evaluated at p+(dy,dx) for every p (border replicated)."""
    _, H, W = nnf.shape
    py, px = abs(dy), abs(dx)
    pad = F.pad(nnf[None].float(), (px, px, py, py), mode="replicate")[0].long()
    return pad[:, py + dy: py + dy + H, px + dx: px + dx + W]


@torch.no_grad()
def patchmatch(fq, fo, init, patch=3, iters=5, window=3, smooth=0.02):
    """Refine `init` (2,Hq,Wq): for every position of the query features fq
    (C,Hq,Wq) look for a better matching patch centre in fo (C,Ho,Wo), but only
    within +-window pixels of init, and penalise distance from init
    (smooth * squared pixel distance). Returns (2,Hq,Wq) long, (y,x)."""
    dev = fq.device
    C, Hq, Wq = fq.shape
    _, Ho, Wo = fo.shape
    r = patch // 2
    scale = fo.pow(2).mean().sqrt() + 1e-8             # make the cost scale-free
    fq, fo = fq / scale, fo / scale
    fq_p = F.pad(fq[None], (r, r, r, r), mode="replicate")[0].permute(1, 2, 0).contiguous()
    fo_p = F.pad(fo[None], (r, r, r, r), mode="replicate")[0].permute(1, 2, 0).contiguous()
    Wp = Wo + 2 * r
    fo_flat = fo_p.reshape(-1, C)                       # (Hp*Wp, C)
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    init = init.clone()
    lo, hi = init - window, init + window

    def clamp(c):
        c = torch.max(torch.min(c, hi), lo)             # stay near the coarse estimate
        return torch.stack([c[0].clamp(0, Ho - 1), c[1].clamp(0, Wo - 1)])

    def cost(cand):
        cy, cx = cand[0].reshape(-1), cand[1].reshape(-1)
        tot = torch.zeros(cy.numel(), device=dev)
        for dy, dx in offs:
            q = fq_p[r + dy: r + dy + Hq, r + dx: r + dx + Wq].reshape(-1, C)
            idx = (cy + r + dy) * Wp + (cx + r + dx)
            tot += (q - fo_flat.index_select(0, idx)).pow(2).sum(1)
        tot = tot / (len(offs) * C)
        if smooth > 0:
            tot = tot + smooth * (cand - init).float().pow(2).sum(0).reshape(-1)
        return tot.view(Hq, Wq)

    state = {"nnf": clamp(init)}
    state["best"] = cost(state["nnf"])

    def try_(cand):
        cand = clamp(cand)
        d = cost(cand)
        better = d < state["best"]
        state["nnf"] = torch.where(better[None], cand, state["nnf"])
        state["best"] = torch.where(better, d, state["best"])

    steps = [s for s in (16, 8, 4, 2, 1) if s < max(Hq, Wq)]
    for _ in range(iters):
        for s in steps:                                  # propagation (jump flooding)
            for dy, dx in ((s, 0), (-s, 0), (0, s), (0, -s)):
                shift = torch.tensor([dy, dx], device=dev).view(2, 1, 1)
                try_(_shift_nnf(state["nnf"], dy, dx) - shift)
        rad = max(window, 1)                             # random search, small radius
        while rad >= 1:
            noise = torch.randint(-rad, rad + 1, (2, Hq, Wq), device=dev)
            try_(state["nnf"] + noise)
            rad //= 2
    return state["nnf"]


def median_nnf(nnf, k=3):
    """k x k median filter on the coordinates: removes isolated bad matches."""
    r = k // 2
    x = F.pad(nnf[None].float(), (r, r, r, r), mode="replicate")
    patches = F.unfold(x, k).view(2, k * k, -1)
    med = patches.median(dim=1).values
    return med.view(2, *nnf.shape[1:]).round().long()


def warp(f, nnf):
    return f[:, nnf[0], nnf[1]]


# --------------------------------------------------------------------------- #
# Final image: patch voting from the original image
# --------------------------------------------------------------------------- #
def vote(img, nnf, radius=1):
    C, H, W = img.shape
    _, Hq, Wq = nnf.shape
    if radius == 0:
        return img[:, nnf[0].clamp(0, H - 1), nnf[1].clamp(0, W - 1)]
    pad = F.pad(nnf[None].float(), (radius,) * 4, mode="replicate")[0].long()
    acc = torch.zeros(C, Hq, Wq, device=img.device)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            # patch centred at q=p+d matched to phi(q); pixel p <-> phi(q)-d
            sy = (pad[0, radius + dy: radius + dy + Hq, radius + dx: radius + dx + Wq] - dy).clamp(0, H - 1)
            sx = (pad[1, radius + dy: radius + dy + Hq, radius + dx: radius + dx + Wq] - dx).clamp(0, W - 1)
            acc += img[:, sy, sx]
    return acc / float((2 * radius + 1) ** 2)


# --------------------------------------------------------------------------- #
# Full pipeline (Algorithm 1)
# --------------------------------------------------------------------------- #
def deepir(rgb, ratio, vgg, alphas=(0.5, 0.6, 0.7), lbfgs_iters=40, pm_iters=5,
           patch=3, window=3, smooth=0.02, median=3, vote_radius=1, log=print):
    """rgb: (3,H,W) float in [0,1], H and W multiples of 8. Returns (3,H,Wt)."""
    dev = rgb.device
    _, H, W = rgb.shape
    Wt = max(8, int(round(ratio * W / 8)) * 8)
    log(f"retargeting width {W} -> {Wt}  (effective ratio {Wt / W:.3f})")
    with torch.no_grad():
        fo = vgg.encode(rgb[None])                       # fo[0..3] = levels 1..4
    wt = [Wt // (2 ** l) for l in range(4)]              # target width per level

    with torch.no_grad():
        f_r, keep4 = urs(fo[3], wt[3])                   # F_R^4
    prev = colmap(fo[3].shape[1], keep4)                 # exact NNF at level 4
    for L in (4, 3, 2):
        t0 = time.time()
        i = L - 2                                        # list index of level L-1
        with torch.no_grad():
            f_rpp, keep = urs(fo[i], wt[i])              # F_R''^{L-1}
        f_rp = deconv(vgg, L, f_r, f_rpp, lbfgs_iters)   # F_R'^{L-1}
        Ho = fo[i].shape[1]
        with torch.no_grad():
            init = upsample_nnf(prev, dev)               # coarse estimate
            phi2 = colmap(Ho, keep)                      # phi'' (exact)
            phi1 = patchmatch(f_rp, fo[i], init, patch, pm_iters, window, smooth)  # phi'
            a = alphas[i]                                # alpha^{L-1}
            nnf = (a * phi1.float() + (1 - a) * phi2.float()).round().long()   # Eq. 7
            if median > 1:
                nnf = median_nnf(nnf, median)
            f_r = warp(fo[i], nnf)                       # F_R^{L-1}
        prev = nnf
        log(f"  level {L - 1}: feat {tuple(f_rpp.shape)}  alpha={a}  ({time.time() - t0:.1f}s)")
    with torch.no_grad():
        return vote(rgb, prev, vote_radius)


# --------------------------------------------------------------------------- #
# I/O helpers + CLI
# --------------------------------------------------------------------------- #
def load_image(path, max_size):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(1.0, max_size / max(w, h))
    if s < 1:
        img = img.resize((max(8, round(w * s)), max(8, round(h * s))), Image.LANCZOS)
    w, h = img.size
    w8, h8 = max(8, w // 8 * 8), max(8, h // 8 * 8)      # VGG pools 3x -> need /8
    l, t = (w - w8) // 2, (h - h8) // 2
    img = img.crop((l, t, l + w8, t + h8))
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0


def to_pil(t):
    a = (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def main():
    ap = argparse.ArgumentParser(description="DeepIR deep image retargeting (PyTorch)")
    ap.add_argument("input")
    ap.add_argument("-r", "--ratio", type=float, default=0.7, help="target size / original size, 0<r<1")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--axis", choices=["w", "h"], default="w", help="shrink width (default) or height")
    ap.add_argument("--max-size", type=int, default=512, help="longest side before processing (GTX 1650: 512-640)")
    ap.add_argument("--alphas", type=float, nargs=3, default=[0.5, 0.6, 0.7], metavar=("A1", "A2", "A3"),
                    help="NNF fusion weights alpha^1..alpha^3 (higher = trust deconvolved features more)")
    ap.add_argument("--lbfgs-iters", type=int, default=40)
    ap.add_argument("--pm-iters", type=int, default=5)
    ap.add_argument("--patch", type=int, default=3)
    ap.add_argument("--window", type=int, default=3,
                    help="NNF search window (feature pixels) around the coarser level's estimate")
    ap.add_argument("--smooth", type=float, default=0.02, help="penalty pulling the NNF towards the coarse estimate")
    ap.add_argument("--median", type=int, default=3, help="median filter size on the NNF (0/1 = off)")
    ap.add_argument("--vote-radius", type=int, default=1,
                    help="final patch voting radius: 0 sharpest/jagged, 1 default (3x3), 2 = paper (5x5, blurrier)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-weights", action="store_true", help="debug only: skip the VGG download")
    args = ap.parse_args()
    assert 0 < args.ratio < 1, "only shrinking is implemented (0 < ratio < 1)"

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    vgg = VGGLevels(pretrained=not args.random_weights).to(dev)

    rgb = load_image(args.input, args.max_size)
    if args.axis == "h":
        rgb = rgb.transpose(1, 2)
    rgb = rgb.to(dev)

    t0 = time.time()
    out = deepir(rgb, args.ratio, vgg, args.alphas, args.lbfgs_iters, args.pm_iters, args.patch,
                 args.window, args.smooth, args.median, args.vote_radius)
    print(f"done in {time.time() - t0:.1f}s")

    _, H, W = rgb.shape
    base = F.interpolate(rgb[None], size=(H, out.shape[2]), mode="bicubic", align_corners=False)[0]
    if args.axis == "h":
        rgb, out, base = rgb.transpose(1, 2), out.transpose(1, 2), base.transpose(1, 2)

    stem = Path(args.input).stem
    out_path = Path(args.output) if args.output else Path(f"{stem}_deepir.png")
    to_pil(out).save(out_path)

    # side-by-side: original | plain bicubic resize | DeepIR
    imgs = [to_pil(rgb), to_pil(base), to_pil(out)]
    gap = 10
    canvas = Image.new("RGB", (sum(i.width for i in imgs) + gap * 2, max(i.height for i in imgs)), "white")
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    cmp_path = out_path.with_name(out_path.stem + "_compare.png")
    canvas.save(cmp_path)
    print(f"saved {out_path} and {cmp_path}")


if __name__ == "__main__":
    main()