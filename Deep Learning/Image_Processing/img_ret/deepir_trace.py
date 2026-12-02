"""
deepir_trace.py -- run DeepIR and explain, step by step, how the code executed
the paper's Algorithm 1 (arXiv:1811.07793).

It runs the *real* pipeline from deepir.py (through an observer hook, so the result
is identical to `python deepir.py`) and produces

  * a live console log: every line of Algorithm 1 as it runs, with the paper
    equation, the function that implements it, shapes, numbers and timings
  * deepir_trace.log   : the same log as a text file
  * deepir_report.html : a self-contained report (formulas, per-step logs, tables,
                         figures, quality metrics FRR/FD of Eq. 8-9, and a list of
                         where this code differs from the paper)
  * retargeted.png, original.png, baseline_bicubic.png

Usage (same options as deepir.py, plus --out-dir):
    python deepir_trace.py photo.jpg --ratio 0.6
    python deepir_trace.py photo.jpg --ratio 0.6 --out-dir my_trace --vote-radius 2

Needs the packages of requirements.txt; `matplotlib` is optional (figures are
skipped without it).  The report loads MathJax from a CDN to typeset formulas
(plain-text formulas are shown as well, so it still reads offline).
"""
import base64
import html
import inspect
import io
import sys
import time
from pathlib import Path

import numpy as np

# Windows consoles are often cp1252: never crash on a special character
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False

# --------------------------------------------------------------------------- #
# Static text: paper formulas, Algorithm 1, deviations
# --------------------------------------------------------------------------- #
ALGO_LINES = [
    (1, "Input: one RGB image O, target aspect ratio eps"),
    (2, "Output: pixel mapping Phi_{r->o} and retargeted image R"),
    (4, "{F_O^L} (L=1..4) <- feed O to VGG-19"),
    (5, "F_R''^4 <- resize F_O^4 by UrS and eps"),
    (6, "F_R^4 <- F_R''^4"),
    (8, "for L = 4 to 2 do"),
    (9, "F_R'^{L-1} <- solve Eq. (6)   [feature deconvolution, L-BFGS]"),
    (10, "F_R''^{L-1} <- resize F_O^{L-1} by UrS and eps"),
    (11, "phi_{r'->o}^{L-1} <- NNF mapping F_R'^{L-1} to F_O^{L-1}"),
    (12, "phi_{r''->o}^{L-1} <- NNF mapping F_R''^{L-1} to F_O^{L-1}"),
    (13, "phi_{r->o}^{L-1} <- fuse the two NNFs by Eq. (7)"),
    (14, "F_R^{L-1} <- F_O^{L-1}(phi_{r->o}^{L-1})"),
    (15, "end for"),
    (16, "Phi_{r->o} <- phi_{r->o}^1"),
    (17, "R <- 1/n * sum_{x in N(p)} O(Phi_{r->o}(x))"),
]

TEX = {
    "eps": r"\epsilon=\frac{W_t}{W}",
    "vgg": r"\{F_O^L\}_{L=1}^{4},\qquad F_O^L\in\mathbb R^{h_O^L\times w_O^L\times c_O^L}\ \ (\text{relu1\_1 \ldots relu4\_1 of VGG-19})",
    "eq1": r"m_O^L(i,j)=\sum_{c=1}^{c_O^L}F_O^L(i,j,c)",
    "eq2": r"u_O^{L,w}(j)=-\sum_{i=1}^{h_O^L}m_O^L(i,j),\qquad \hat u=\frac{u-\min u}{\max u-\min u}",
    "eq3": r"s_O^{L,w}(j)=\begin{cases}\hat u_O^{L,w}(1), & j=1\\ s_O^{L,w}(j-1)+\hat u_O^{L,w}(j), & j>1\end{cases}",
    "eq4": r"\tau=\frac{s_O^{L,w}(w_O^L)}{w_O^L-\epsilon w_O^L},\qquad "
           r"\mathcal R=\{\,j \mid s(j-1)\le r\tau< s(j),\ r\in\{1,\dots,w_O^L-\epsilon w_O^L\}\}",
    "eq5": r"\mathcal P=\mathcal A-\mathcal R,\qquad F_R^L(i,k,c)=F_O^L(i,p(k),c),\ \ p=\operatorname{sort}(\mathcal P)",
    "eq6": r"\ell_{F_{R'}^{L-1}}=\big\|\,\mathrm{CNN}_{L-1}^{L}\big(F_{R'}^{L-1}\big)-F_R^{L}\,\big\|",
    "eq7": r"\phi^{L-1}_{r\to o}=\alpha^{L-1}\,\phi^{L-1}_{r'\to o}+\big(1-\alpha^{L-1}\big)\,\phi^{L-1}_{r''\to o}",
    "warp": r"F_R^{L-1}=F_O^{L-1}\big(\phi^{L-1}_{r\to o}\big)",
    "vote": r"R=\frac1n\sum_{x\in N(p)}O\big(\Phi_{r\to o}(x)\big),\qquad n=(2\rho+1)^2\ \ (\text{paper: }5\times5)",
    "eq8": r"\mathrm{FRR}=\frac14\sum_{L=1}^{4}\frac{\sum_{i,j,c}F_R^L(i,j,c)}{\sum_{i,j,c}F_O^L(i,j,c)}",
    "eq9": r"\mathrm{FD}=\frac14\sum_{L=1}^{4}\sum_{i,j,c}\big\|F_O^L(\phi^L_{r\to o})(i,j,c)-F_R^L(i,j,c)\big\|^2",
}

DEVIATIONS = [
    ("phi'' (line 12)",
     "Computed exactly from the UrS column indices instead of running an NNF search. UrS keeps whole "
     "columns, so the best match of F_R'' column k is original column p(k) with zero error (the trace "
     "prints this check)."),
    ("phi' (line 11)",
     "PatchMatch is run as a *refinement* of the up-sampled coarser NNF, restricted to +-window "
     "pixels and regularised towards it (--window, --smooth). Version 1 searched the whole image at "
     "every level and produced incoherent matches (blur and stray colour specks)."),
    ("PatchMatch",
     "A vectorised GPU variant (jump-flood propagation + small random search), not the classic "
     "sequential scan; patch size 3x3 (--patch), 5 iterations (--pm-iters)."),
    ("NNF median filter",
     "A small median filter on the fused NNF (--median 3) removes isolated bad matches. Not in the paper."),
    ("Voting (line 17)",
     "Default radius 1 (3x3 patches) because it kept edges sharper in my tests; the paper uses 5x5 "
     "(--vote-radius 2)."),
    ("UrS sampling",
     "Samples are taken at (r-0.5)*tau instead of r*tau, and if several samples fall into one wide bin "
     "extra columns are removed so exactly w-w_t columns go (the 'top-up' count is printed)."),
    ("alpha (Eq. 7)",
     "The paper studies alpha in Fig. 8 but I did not find a single stated default in the part I read; "
     "defaults 0.5/0.6/0.7 are my choice (--alphas)."),
    ("Deconvolution (Eq. 6)",
     "L-BFGS (as in the paper) on the squared norm, initialised from F_R'' (my choice), 40 iterations "
     "(--lbfgs-iters)."),
    ("Scope / inputs",
     "Only shrinking (0<ratio<1), width by default (--axis h for height). The image is down-sized to "
     "--max-size and cropped to multiples of 8."),
]


# --------------------------------------------------------------------------- #
# Figure helpers (numpy in -> base64 PNG out; no torch, so they are unit-testable)
# --------------------------------------------------------------------------- #
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def pil_to_b64(im, max_w=520):
    if im.width > max_w:
        im = im.resize((max_w, max(1, round(im.height * max_w / im.width))))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def fig_importance(rgb_hwc, ms):
    """Importance maps m^L (Eq. 1) of the four levels next to the image."""
    _style()
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.4))
    axes[0].imshow(np.clip(rgb_hwc, 0, 1))
    axes[0].set_title("image O")
    for l, (ax, m) in enumerate(zip(axes[1:], ms), 1):
        ax.imshow(m, cmap="magma", aspect="auto")
        ax.set_title(f"m^{l}  ({m.shape[1]}x{m.shape[0]})")
    for ax in axes:
        ax.axis("off")
    return fig


def fig_urs(col_imp, u_hat, s, pts, removed, tau, k):
    """The three curves behind UrS (Eq. 1-4); removed columns in red."""
    _style()
    w = len(u_hat)
    x = np.arange(w)
    col = np.where(removed, "#d9534f", "#4a7fb5")
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.5))
    ax[0].bar(x, col_imp, color=col, width=1.0)
    ax[0].set_title("column importance  sum_i m(i,j)   (Eq. 1)")
    ax[1].bar(x, u_hat, color=col, width=1.0)
    ax[1].set_title("normalised obscurity  u^(j)   (Eq. 2)")
    ax[2].plot(x, s, color="k", lw=1)
    if len(pts):
        ax[2].hlines(pts, 0, w - 1, colors="#d9534f", lw=0.4, alpha=0.6)
    ax[2].set_title(f"cumulative s(j) (Eq. 3) + {k} sample lines r*tau")
    for a in ax:
        a.set_xlabel("column j")
    fig.suptitle(f"tau = {tau:.4f}   |   red = removed columns ({k} of {w})", fontsize=8, y=1.04)
    return fig


def fig_deconv(history):
    _style()
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    ax.semilogy(np.arange(len(history)), np.maximum(history, 1e-12), marker="o", ms=2, lw=1)
    ax.set_xlabel("L-BFGS closure evaluation")
    ax.set_ylabel("loss  ||CNN(x) - F_R||^2")
    ax.set_title("feature deconvolution (Eq. 6)")
    return fig


def fig_nnf(nnf, Wo):
    """Source-x map, vertical shift and the column mapping curve of an NNF."""
    _style()
    _, H, Wq = nnf.shape
    y = np.arange(H)[:, None]
    dy = nnf[0] - y
    lim = max(1, np.percentile(np.abs(dy), 99))
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.6))
    im = ax[0].imshow(nnf[1], cmap="viridis", aspect="auto")
    ax[0].set_title("source column  phi_x(p)")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    im = ax[1].imshow(dy, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
    ax[1].set_title("vertical shift  phi_y(p) - y   (should be ~0)")
    fig.colorbar(im, ax=ax[1], fraction=0.04)
    xs = np.arange(Wq)
    ax[2].plot(xs, np.median(nnf[1], axis=0), color="k", lw=1.2, label="DeepIR (row median)")
    ax[2].plot(xs, xs * (Wo - 1) / max(Wq - 1, 1), "--", color="#d9534f", lw=1, label="uniform scaling")
    ax[2].set_xlabel("retargeted column k")
    ax[2].set_ylabel("source column")
    ax[2].set_title("column mapping")
    ax[2].legend(frameon=False)
    return fig


# --------------------------------------------------------------------------- #
# HTML report
# --------------------------------------------------------------------------- #
CSS = """
:root{--bg:#ffffff;--fg:#1d2330;--mut:#5d6677;--card:#f5f7fa;--line:#dde2ea;--acc:#2f5fb3;--code:#eef1f6}
@media (prefers-color-scheme:dark){:root{--bg:#14171d;--fg:#e6e9ef;--mut:#9aa3b2;--card:#1c2029;--line:#2c3240;--acc:#8fb1ee;--code:#222733}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 16px 60px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:34px 0 10px;padding-top:10px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:0}
.sub{color:var(--mut);margin:0 0 18px}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600}
details{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:10px 0;padding:0}
summary{cursor:pointer;padding:10px 14px;list-style:none}
summary::-webkit-details-marker{display:none}
summary .tag{display:inline-block;font:12px/1 ui-monospace,Consolas,monospace;background:var(--acc);color:var(--bg);border-radius:4px;padding:3px 6px;margin-right:8px}
summary .t{color:var(--mut);float:right;font-size:12.5px}
.body{padding:2px 16px 14px}
.paper{color:var(--mut);font-size:13px;margin:2px 0 8px}
.formula{overflow-x:auto;margin:6px 0}
pre{background:var(--code);border-radius:6px;padding:10px 12px;overflow-x:auto;font:12.5px/1.45 ui-monospace,Consolas,monospace;margin:8px 0}
code{font:12.5px ui-monospace,Consolas,monospace;background:var(--code);padding:1px 5px;border-radius:4px}
.txt{font:12.5px ui-monospace,Consolas,monospace;color:var(--mut)}
.figs{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}
figure{margin:0;flex:1 1 auto;max-width:100%} figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{font-size:12px;color:var(--mut);margin-top:3px}
.gal figure{flex:0 1 240px}
.ok{color:#2e8b57}.bad{color:#c0392b}
.note{background:var(--card);border-left:3px solid var(--acc);padding:8px 12px;margin:10px 0;border-radius:0 6px 6px 0;font-size:14px}
"""

MATHJAX = ("<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]}};</script>"
           "<script async src=\"https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js\"></script>")


def _kv_table(rows):
    if not rows:
        return ""
    out = ["<table><tbody>"]
    for k, v in rows:
        out.append(f"<tr><th style='width:38%'>{html.escape(str(k))}</th><td>{v}</td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


def render_html(tr, path):
    """tr: object with .meta, .sections, .gallery_main, .coverage_rows, .timing_rows"""
    p = []
    p.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             "<meta name='viewport' content='width=device-width,initial-scale=1'>"
             "<title>DeepIR execution report</title><style>" + CSS + "</style>" + MATHJAX + "</head><body><main>")
    p.append("<h1>DeepIR execution report</h1>")
    p.append("<p class='sub'>How this code executed Algorithm 1 of <i>DeepIR: A Deep Semantics Driven Framework "
             "for Image Retargeting</i> (Lin, Zhou, Chen, arXiv:1811.07793), step by step.</p>")

    # run summary
    p.append("<h2>Run summary</h2>")
    p.append(_kv_table([(k, html.escape(str(v))) for k, v in tr.meta]))
    if tr.gallery_main:
        p.append("<div class='figs gal'>")
        for cap, b in tr.gallery_main:
            p.append(f"<figure><img alt='{html.escape(cap)}' src='data:image/png;base64,{b}'>"
                     f"<figcaption>{html.escape(cap)}</figcaption></figure>")
        p.append("</div>")

    # coverage
    p.append("<h2>Algorithm 1 &rarr; code: what ran</h2>")
    p.append("<table><thead><tr><th>line</th><th>paper</th><th>runs</th><th>implemented by</th></tr></thead><tbody>")
    for ln, txt, runs, code in tr.coverage_rows:
        p.append(f"<tr><td>{ln}</td><td class='txt'>{html.escape(txt)}</td><td>{runs}&times;</td>"
                 f"<td class='txt'>{html.escape(code)}</td></tr>")
    p.append("</tbody></table>")
    p.append("<table><thead><tr><th>step</th><th>algorithm line(s)</th><th>time</th></tr></thead><tbody>")
    for title, algo, dt in tr.timing_rows:
        p.append(f"<tr><td>{html.escape(title)}</td><td>{html.escape(algo)}</td><td>{dt:.2f}s</td></tr>")
    p.append("</tbody></table>")

    # sections, grouped
    last_group = None
    for sec in tr.sections:
        if sec["group"] != last_group:
            p.append(f"<h2>{html.escape(sec['group'])}</h2>")
            last_group = sec["group"]
        p.append("<details open><summary>"
                 f"<span class='tag'>{html.escape(sec['algo'])}</span><b>{html.escape(sec['title'])}</b>"
                 f"<span class='t'>{sec['time']:.2f}s</span></summary><div class='body'>")
        p.append(f"<div class='paper'>{html.escape(sec['paper'])}</div>")
        for t in sec["tex"]:
            p.append(f"<div class='formula'>\\[{html.escape(t)}\\]</div>")
        p.append(f"<div class='txt'>{html.escape(sec['txt'])}</div>")
        if sec["explain"]:
            p.append(f"<div class='note'>{html.escape(sec['explain'])}</div>")
        p.append(f"<div class='txt'>code: {html.escape(sec['code'])}</div>")
        if sec["stats"]:
            p.append(_kv_table([(k, html.escape(str(v))) for k, v in sec["stats"]]))
        if sec["log"]:
            p.append("<pre>" + html.escape("\n".join(sec["log"])) + "</pre>")
        for fg in sec["figs"]:
            if fg["kind"] == "single":
                p.append(f"<div class='figs'><figure><img alt='' src='data:image/png;base64,{fg['b64']}'>"
                         f"<figcaption>{html.escape(fg['caption'])}</figcaption></figure></div>")
            else:
                p.append("<div class='figs gal'>")
                for cap, b in fg["items"]:
                    p.append(f"<figure><img alt='' src='data:image/png;base64,{b}'>"
                             f"<figcaption>{html.escape(cap)}</figcaption></figure>")
                p.append("</div>")
        p.append("</div></details>")

    p.append("<h2>Where this code differs from the paper</h2><table><tbody>")
    for k, v in DEVIATIONS:
        p.append(f"<tr><th style='width:22%'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>")
    p.append("</tbody></table>")
    p.append("<p class='sub'>Generated by deepir_trace.py</p></main></body></html>")
    Path(path).write_text("".join(p), encoding="utf-8")


# --------------------------------------------------------------------------- #
# The tracer (observer for deepir.deepir)
# --------------------------------------------------------------------------- #
def where(*fns):
    out = []
    for fn in fns:
        try:
            _, line = inspect.getsourcelines(fn)
            out.append(f"{Path(inspect.getsourcefile(fn)).name}:{line} {fn.__name__}()")
        except Exception:
            out.append(getattr(fn, "__name__", str(fn)))
    return "  |  ".join(out)


def run_trace(args):
    """Entry point used by main(); imports torch lazily so the helpers above stay light."""
    import torch
    import torch.nn.functional as F
    import deepir as D

    def np_(t):
        return t.detach().float().cpu().numpy()

    def prop_nnf(Hq, Wq, Ho, Wo, dev):
        ys = torch.arange(Hq, device=dev).float() * (Ho - 1) / max(Hq - 1, 1)
        xs = torch.arange(Wq, device=dev).float() * (Wo - 1) / max(Wq - 1, 1)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([yy, xx]).round().long()

    def nnf_to_image(rgb, nnf, level):
        """Render the image implied by the level-`level` NNF (like Fig. 4 of the paper)."""
        s = 2 ** (level - 1)
        _, Hq, Wq = nnf.shape
        H, W = rgb.shape[1:]
        up = nnf.repeat_interleave(s, 1).repeat_interleave(s, 2) * s
        up[0] += (torch.arange(Hq * s, device=nnf.device) % s)[:, None]
        up[1] += (torch.arange(Wq * s, device=nnf.device) % s)[None, :]
        return rgb[:, up[0].clamp(0, H - 1), up[1].clamp(0, W - 1)]

    def nnf_diag(nnf, Wo):
        H, Wq = nnf.shape[1:]
        y = torch.arange(H, device=nnf.device)[:, None]
        x = nnf[1]
        xcurve = x.float().median(dim=0).values
        used = int(torch.unique(x).numel())
        return {
            "mean_dy": float((nnf[0] - y).abs().float().mean()),
            "max_dy": float((nnf[0] - y).abs().max()),
            "mono_viol": float((x[:, 1:] < x[:, :-1]).float().mean()) if Wq > 1 else 0.0,
            "used": used, "Wo": Wo,
            "slope": float((xcurve[-1] - xcurve[0]) / max(Wq - 1, 1)),
            "uniform_slope": (Wo - 1) / max(Wq - 1, 1),
        }

    class Tracer:
        def __init__(self, vgg, out_dir, axis_h, patch):
            self.vgg, self.axis_h, self.patch = vgg, axis_h, patch
            self.out = Path(out_dir)
            self.out.mkdir(parents=True, exist_ok=True)
            self.logf = open(self.out / "deepir_trace.log", "w", encoding="utf-8")
            self.sections, self.cur = [], None
            self.nnfs, self.progress = {}, []
            self.fo = self.rgb = self.dev = None
            self.meta, self.gallery_main = [], []
            self.t_mark = time.perf_counter()

        # ---- plumbing -------------------------------------------------- #
        def _sync(self):
            if self.dev is not None and self.dev.type == "cuda":
                torch.cuda.synchronize()

        def lap(self):
            self._sync()
            return time.perf_counter() - self.t_mark

        def mark(self):
            self._sync()
            self.t_mark = time.perf_counter()

        def emit(self, s="", section=False):
            print(s)
            self.logf.write(s + "\n")
            if section and self.cur is not None:
                self.cur["log"].append(s)

        def say(self, s=""):
            self.emit(s, section=True)

        def kv(self, k, v):
            self.cur["stats"].append((k, v))

        def disp(self, t):
            return D.to_pil(t.transpose(1, 2) if self.axis_h else t)

        def begin(self, group, title, algo, lines, paper, tex, txt, fns, explain, dt):
            sec = dict(group=group, title=title, algo=algo, lines=lines, paper=paper, tex=tex, txt=txt,
                       code=where(*fns), explain=explain, time=dt, log=[], stats=[], figs=[])
            self.sections.append(sec)
            self.cur = sec
            bar = "=" * 78
            self.emit("")
            self.emit(bar)
            self.emit(f"[{algo}]  {title}    ({dt:.2f}s)")
            self.emit(f"  paper  : {paper}")
            self.emit(f"  formula: {txt}")
            self.emit(f"  code   : {sec['code']}")
            self.emit(bar)

        def add_fig(self, caption, fig):
            if HAVE_MPL and fig is not None:
                self.cur["figs"].append({"kind": "single", "caption": caption, "b64": fig_to_b64(fig)})

        def add_gallery(self, items):
            self.cur["figs"].append({"kind": "gallery",
                                     "items": [(c, pil_to_b64(im)) for c, im in items]})

        def __call__(self, ev, **k):
            with torch.no_grad():
                dt = self.lap()
                getattr(self, "on_" + ev)(dt=dt, **k)
            self.mark()

        # ---- Alg.1 lines 1-2 ------------------------------------------- #
        def on_start(self, rgb, ratio, Wt, wt, dt):
            self.rgb, self.dev, self.ratio, self.Wt, self.wt = rgb, rgb.device, ratio, Wt, wt
            _, H, W = rgb.shape
            self.H, self.W = H, W
            self.begin("Setup", "Input image and target size", "Alg.1 lines 1-2", [1, 2],
                       "Sec. 3: input = RGB image O and target aspect ratio eps; output = pixel mapping Phi and image R",
                       [TEX["eps"]],
                       "eps = W_t / W ;  W_t = 8 * round(ratio * W / 8)   (three VGG pools need multiples of 8)",
                       [D.deepir, D.load_image],
                       "The image is shrunk to at most --max-size on its long side and cropped to multiples of 8. "
                       "The requested ratio is rounded so that every VGG level has an integer width.", dt)
            self.say(f"input O          : {W} x {H} px (W x H)"
                     + ("   [processed transposed because --axis h]" if self.axis_h else ""))
            self.say(f"requested ratio  : {ratio}")
            self.say(f"target width W_t : {Wt}   ->  effective eps = {Wt / W:.4f}")
            chans = [64, 128, 256, 512]
            self.say("per-level geometry (VGG-19 relu1_1 .. relu4_1):")
            for l in range(4):
                wl = W // 2 ** l
                self.say(f"  level {l + 1}: C={chans[l]:3d}  h={H // 2 ** l:4d}  w={wl:4d}  ->  target w={wt[l]:4d}"
                         f"  (UrS removes k={wl - wt[l]} columns)")
                self.kv(f"level {l + 1}", f"C={chans[l]}, {H // 2 ** l} x {wl}  ->  width {wt[l]} (remove {wl - wt[l]})")

        # ---- line 4 ----------------------------------------------------- #
        def on_features(self, fo, dt):
            self.fo = fo
            self.begin("Preprocessing", "Deep feature pyramid of the original image", "Alg.1 line 4", [4],
                       "Sec. 3.1: pre-trained VGG-19 gives {F_O^L}, L=1..4 (higher layers are too small to reconstruct from)",
                       [TEX["vgg"], TEX["eq1"]],
                       "F_O^L = VGG19[:relu_L_1](O) ;  importance m^L(i,j) = sum_c F_O^L(i,j,c)   (Eq. 1)",
                       [D.VGGLevels.encode],
                       "The image is normalised with ImageNet mean/std and pushed through VGG-19; the four activations "
                       "are kept. Eq. 1 turns each feature map into an importance map: stronger activation = more "
                       "semantically significant region (the assumption behind UrS).", dt)
            ms = []
            for l, f in enumerate(fo, 1):
                C, h, w = f.shape
                zero = float((f == 0).float().mean()) * 100
                self.say(f"  F_O^{l}: shape ({C:3d},{h:4d},{w:4d})  mean={float(f.mean()):7.3f}  "
                         f"max={float(f.max()):8.2f}  exact zeros={zero:5.1f}% (ReLU sparsity)")
                self.kv(f"F_O^{l}", f"shape ({C},{h},{w}), mean {float(f.mean()):.3f}, ReLU zeros {zero:.1f}%")
                ms.append(np_(f.sum(0)))
            if HAVE_MPL:
                self.add_fig("importance maps m^L (Eq. 1): bright = strong semantic activation",
                             fig_importance(np.transpose(np_(self.rgb), (1, 2, 0)), ms))

        # ---- lines 5-6 and 10: uniform re-sampling ------------------------ #
        def on_urs(self, level, loop_L, f_o, f_out, keep, dt):
            C, h, w = f_o.shape
            wt_ = f_out.shape[2]
            k = w - wt_
            m = f_o.sum(0)
            u = -m.sum(0)
            un = (u - u.min()) / (u.max() - u.min() + 1e-8)
            s = torch.cumsum(un, 0)
            tau = float(s[-1]) / max(k, 1)
            if k > 0:
                pts = (torch.arange(1, k + 1, device=f_o.device, dtype=f_o.dtype) - 0.5) * tau
                j = torch.searchsorted(s, pts, right=True).clamp(max=w - 1)
                n_unique = int(torch.unique(j).numel())
            else:
                pts, n_unique = f_o.new_zeros(0), 0
            removed = torch.ones(w, dtype=torch.bool, device=f_o.device)
            removed[keep] = False
            ok_count = int(removed.sum()) == k
            ok_eq5 = bool(torch.equal(f_out, f_o[:, :, keep]))
            if loop_L is None:
                group, algo, lines = "Preprocessing", "Alg.1 lines 5-6", [5, 6]
                title = "UrS of F_O^4  ->  F_R''^4 = F_R^4"
                extra = ""
            else:
                group = f"Reconstruction loop, L = {loop_L}  (level {loop_L} -> level {level})"
                algo, lines = "Alg.1 line 10", [10]
                title = f"UrS of F_O^{level}  ->  F_R''^{level}"
                extra = (" (The code runs this before line 9 because the deconvolution below is initialised "
                         "from F_R''; the result is the same.)")
            self.begin(group, title, algo, lines,
                       "Sec. 3.2 Uniform Re-Sampling: uniformly remove columns in the cumulative obscurity map",
                       [TEX["eq1"], TEX["eq2"], TEX["eq3"], TEX["eq4"], TEX["eq5"]],
                       "m=sum_c F; u=-sum_i m; u^=minmax(u); s=cumsum(u^); tau=s(w)/k; remove column j if "
                       "s(j-1) <= (r-0.5)*tau < s(j); keep the rest in order",
                       [D.urs],
                       "Columns that carry little feature energy get a wide bin in the cumulative obscurity curve, so "
                       "the uniformly spaced sample lines hit them most often; important columns have (almost) zero "
                       "width and are never removed. Removing whole columns keeps rows intact, which is what "
                       "preserves the semantic structure." + extra, dt)
            self.say(f"  F_O: ({C},{h},{w})  ->  F_R'': ({C},{h},{wt_})   remove k = {k} of {w} columns")
            self.say(f"  tau = s(w)/k = {float(s[-1]):.4f} / {k} = {tau:.5f}")
            if k > 0:
                self.say(f"  sample lines falling in distinct bins: {n_unique} of {k};  "
                         f"top-up columns added: {k - n_unique}")
                rem_idx = torch.nonzero(removed).squeeze(1)
                self.say(f"  removed columns (first 12): {rem_idx[:12].tolist()}")
                rm, km = float(un[removed].mean()), float(un[~removed].mean())
                self.say(f"  mean obscurity of removed columns {rm:.3f}  vs kept columns {km:.3f}   "
                         f"({'removed are the more obscure ones' if rm > km else 'check importance map'})")
                self.kv("obscurity removed / kept", f"{rm:.3f} / {km:.3f}")
                self.kv("top-up columns", str(k - n_unique))
            self.say(f"  check removed-count == w - w_t : {'OK' if ok_count else 'FAILED'}")
            self.say(f"  check Eq. 5  F_R'' == F_O[:, :, keep] : {'OK' if ok_eq5 else 'FAILED'}")
            self.kv("columns removed", f"{k} of {w}  (tau = {tau:.5f})")
            self.kv("checks", "removed-count OK, Eq. 5 OK" if ok_count and ok_eq5 else "FAILED - see log")
            if HAVE_MPL and k > 0:
                self.add_fig("UrS curves: red = removed columns", fig_urs(
                    np_(m.sum(0)), np_(un), np_(s), np_(pts), removed.cpu().numpy(), tau, k))

        # ---- exact NNF at the top level ---------------------------------- #
        def on_nnf_top(self, nnf, dt):
            self.nnfs[4] = nnf
            self.progress.append(("O(phi^4): level-4 mapping (8x coarse)",
                                  self.disp(nnf_to_image(self.rgb, nnf, 4))))
            d = nnf_diag(nnf, self.fo[3].shape[2])
            self.say("  phi^4 is exact: retargeted column k  <->  original column keep[k]  (line 6: F_R^4 <- F_R''^4)")
            self.say(f"  distinct source columns used: {d['used']} of {d['Wo']};  vertical shift = 0 by construction")

        # ---- line 9 ------------------------------------------------------ #
        def on_deconv(self, level, loop_L, target, init, out, history, dt):
            group = f"Reconstruction loop, L = {loop_L}  (level {loop_L} -> level {level})"
            self.begin(group, f"Feature deconvolution  ->  F_R'^{level}", "Alg.1 line 9", [9],
                       "Sec. 3.3, Eq. 6 (as in Deep Image Analogy): find lower-level features whose CNN response "
                       "reproduces the retargeted features of the level above; solved by L-BFGS",
                       [TEX["eq6"]],
                       f"minimise ||CNN_{level}^{loop_L}(x) - F_R^{loop_L}||^2 over x (shape of F_R''^{level}); "
                       "start x = F_R''",
                       [D.deconv, D.VGGLevels.step],
                       "F_R^L (target) is semantically right but low resolution; F_R'' (UrS of the original) has the "
                       "right size. The optimiser bends F_R'' until the CNN layer above maps it onto the target, "
                       "so F_R' carries the high-level structure at this level's resolution. "
                       "(The code minimises the squared norm: same minimiser as Eq. 6.)", dt)
            loss0, lossN = history[0], history[-1]
            tnorm = float(target.pow(2).sum().sqrt())
            rel_change = float((out - init).norm() / (init.norm() + 1e-12))
            neg = float((out < 0).float().mean()) * 100
            self.say(f"  target F_R^{loop_L}: {tuple(target.shape)}   x = F_R'^{level}: {tuple(out.shape)}")
            self.say(f"  L-BFGS closure evaluations: {len(history)}")
            self.say(f"  loss  start {loss0:.4g}  ->  end {lossN:.4g}   "
                     f"(x{lossN / (loss0 + 1e-12):.3f} of start; relative residual sqrt(loss)/||target|| = "
                     f"{lossN ** 0.5 / (tnorm + 1e-12):.3f})")
            self.say(f"  F_R' differs from its initialisation F_R'' by {rel_change * 100:.1f}% (relative L2)")
            self.say(f"  negative entries in F_R' (unconstrained x): {neg:.1f}%")
            self.kv("loss start -> end", f"{loss0:.4g} -> {lossN:.4g}")
            self.kv("closure evaluations", len(history))
            self.kv("change vs F_R''", f"{rel_change * 100:.1f}%")
            if HAVE_MPL and len(history) > 1:
                self.add_fig("L-BFGS loss", fig_deconv(history))

        # ---- lines 11-12 ------------------------------------------------- #
        def on_nnf12(self, level, loop_L, init, phi1, phi2, f_rp, f_rpp, history, dt):
            fo_l = self.fo[level - 1]
            scale = fo_l.pow(2).mean().sqrt() + 1e-8

            def err(fq, nnf):  # mean squared feature error of the centre pixel, scale-free
                return float((fq - fo_l[:, nnf[0], nnf[1]]).pow(2).mean() / scale ** 2)

            group = f"Reconstruction loop, L = {loop_L}  (level {loop_L} -> level {level})"
            self.begin(group, f"Nearest-neighbour fields phi' and phi'' at level {level}", "Alg.1 lines 11-12", [11, 12],
                       "Sec. 3.3: phi' maps F_R' -> F_O, phi'' maps F_R'' -> F_O (coarse-to-fine NNF search, as in Deep Image Analogy)",
                       [r"\phi^{L-1}_{r'\to o}:\ F_{R'}^{L-1}\to F_O^{L-1},\qquad \phi^{L-1}_{r''\to o}:\ F_{R''}^{L-1}\to F_O^{L-1}"],
                       "phi'(p) = argmin_q patch-distance(F_R'(p), F_O(q)) within +-window of the up-sampled previous NNF; "
                       "phi''(y,k) = (y, keep[k]) exactly",
                       [D.patchmatch, D.upsample_nnf, D.colmap],
                       "phi' says where the semantically-corrected features want to come from; phi'' says where "
                       "plain UrS takes columns from. phi' starts from the NNF of the level above (x2) and is only "
                       "refined locally; phi'' needs no search because UrS keeps whole columns.", dt)
            e_init, e1, e2_rpp, e2_rp = err(f_rp, init), err(f_rp, phi1), err(f_rpp, phi2), err(f_rp, phi2)
            d12 = (phi1 - phi2).abs().float()
            moved = float((phi1 != init).any(0).float().mean()) * 100
            self.say(f"  query grid {tuple(f_rp.shape[1:])}  ->  original grid {tuple(fo_l.shape[1:])};  "
                     f"{self.patch}x{self.patch} patches")
            self.say("  PatchMatch iterations  (cost = patch distance + smoothness penalty):")
            for hrow in history:
                self.say(f"    iter {hrow['iter']}:  mean cost {hrow['mean_cost']:.5f}   "
                         f"moved from init: {hrow['frac_moved'] * 100:5.1f}%")
            self.say(f"  feature error of F_R' under init   : {e_init:.5f}")
            self.say(f"  feature error of F_R' under phi'   : {e1:.5f}   (after refinement)")
            self.say(f"  feature error of F_R'' under phi'' : {e2_rpp:.2e}   (exactness check, should be ~0)")
            self.say(f"  feature error of F_R' under phi''  : {e2_rp:.5f}   (how well plain UrS explains F_R')")
            self.say(f"  |phi' - phi''|: mean {float(d12.mean()):.2f} px, max {float(d12.max()):.0f} px, "
                     f"identical at {float((d12.sum(0) == 0).float().mean()) * 100:.1f}% of positions")
            self.say(f"  phi' differs from the coarse estimate at {moved:.1f}% of positions")
            self.kv("error F_R' under init -> phi'", f"{e_init:.5f} -> {e1:.5f}")
            self.kv("exactness of phi''", f"{e2_rpp:.2e}")
            self.kv("mean |phi' - phi''|", f"{float(d12.mean()):.2f} px")

        # ---- line 13 ------------------------------------------------------ #
        def on_fuse(self, level, loop_L, alpha, phi1, phi2, fused, nnf, dt):
            Wo = self.fo[level - 1].shape[2]
            group = f"Reconstruction loop, L = {loop_L}  (level {loop_L} -> level {level})"
            self.begin(group, f"Step-by-step NNF fusion  ->  phi^{level}", "Alg.1 line 13", [13],
                       "Sec. 3.3, Eq. 7: weighted sum of the two NNFs (high-level phi' and low-level phi'')",
                       [TEX["eq7"]],
                       f"phi^{level} = {alpha} * phi' + {1 - alpha:.2f} * phi''  (rounded to integer coordinates), "
                       "then median filter",
                       [D.deepir, D.median_nnf],
                       "alpha trades semantic content (large alpha: follow phi') against smoothness (small alpha: follow "
                       "phi''). Because both fields are close to each other the weighted coordinate average stays a "
                       "coherent mapping. The median filter is an addition of this code.", dt)
            changed = float((fused != nnf).any(0).float().mean()) * 100
            dfp2 = (fused - phi2).abs().float().mean()
            d = nnf_diag(nnf, Wo)
            self.nnfs[level] = nnf
            self.say(f"  alpha^{level} = {alpha}")
            self.say(f"  mean |phi - phi''| = {float(dfp2):.2f} px;  median filter changed {changed:.1f}% of positions")
            self.say(f"  columns: slope of source-x per output column {d['slope']:.3f}  (uniform scaling would be "
                     f"{d['uniform_slope']:.3f})")
            self.say(f"  distinct source columns referenced: {d['used']} of {d['Wo']}  "
                     f"({d['used'] / d['Wo'] * 100:.0f}%)")
            self.say(f"  mean vertical shift |phi_y - y| = {d['mean_dy']:.3f} px (max {d['max_dy']:.0f});  "
                     f"horizontal fold-overs (x decreasing to the right) at {d['mono_viol'] * 100:.2f}% of positions")
            self.kv("alpha", alpha)
            self.kv("median filter changed", f"{changed:.1f}%")
            self.kv("mean vertical shift", f"{d['mean_dy']:.3f} px")
            self.kv("fold-overs", f"{d['mono_viol'] * 100:.2f}%  (0% = coherent, left-to-right order preserved)")
            self.progress.append((f"O(phi^{level}): image implied by level-{level} NNF",
                                  self.disp(nnf_to_image(self.rgb, nnf, level))))
            if HAVE_MPL:
                self.add_fig(f"phi^{level}", fig_nnf(nnf.cpu().numpy(), Wo))

        # ---- line 14 ------------------------------------------------------ #
        def on_warp(self, level, loop_L, f_r, dt):
            group = f"Reconstruction loop, L = {loop_L}  (level {loop_L} -> level {level})"
            F_O = self.fo[level - 1]
            self.begin(group, f"Warp original features  ->  F_R^{level}", "Alg.1 line 14", [14],
                       "Sec. 3.3: F_R^{L-1} is obtained by warping F_O^{L-1} with phi^{L-1}",
                       [TEX["warp"]], f"F_R^{level}(p) = F_O^{level}(phi^{level}(p))",
                       [D.warp],
                       "The warped features become the 'target' F_R^L of the next iteration (line 9). This is how the "
                       "result of one level constrains the next one.", dt)
            ratio_sum = float(f_r.sum() / F_O.sum())
            self.say(f"  F_R^{level}: {tuple(f_r.shape)}   sum(F_R)/sum(F_O) = {ratio_sum:.4f}  "
                     f"(width ratio is {f_r.shape[2] / F_O.shape[2]:.3f})")
            self.kv("feature remain ratio at this level", f"{ratio_sum:.4f}")
            if loop_L == 2:
                self.say("  -> loop finished (line 15)")

        # ---- lines 16-17 + evaluation -------------------------------------- #
        def on_final(self, nnf, out, vote_radius, dt):
            n = (2 * vote_radius + 1) ** 2
            self.begin("Output", "Pixel mapping and patch voting", "Alg.1 lines 16-17", [16, 17],
                       "Sec. 3.3: the lowest-level NNF is taken as the pixel mapping; R averages the original pixels "
                       "that the overlapping patches vote for",
                       [r"\Phi_{r\to o}=\phi^{1}_{r\to o}", TEX["vote"]],
                       f"Phi = phi^1 ;  R(p) = (1/{n}) * sum over the {2 * vote_radius + 1}x{2 * vote_radius + 1} "
                       "neighbours x of O(Phi(x) - (x - p))",
                       [D.vote],
                       "Every pixel p is covered by several overlapping patches; each one proposes the original pixel "
                       "its match points to (shifted by the offset of p inside the patch). Averaging the proposals "
                       "gives R. With a coherent NNF all proposals agree and the result is sharp; a larger radius "
                       "(paper: 5x5) smooths more.", dt)
            self.nnfs[1] = nnf
            Hh, Wt = out.shape[1:]
            self.say(f"  Phi: {tuple(nnf.shape)}   voting radius {vote_radius} -> n = {n}")
            self.say(f"  R: {Wt} x {Hh} px  (W x H)")
            self.progress.append(("R: final retargeted image", self.disp(out)))
            self.kv("output size", f"{Wt} x {Hh}")
            self.kv("voting", f"{2 * vote_radius + 1}x{2 * vote_radius + 1}, n = {n}")
            self.add_gallery(self.progress)
            self.evaluate(out)

        def evaluate(self, out):
            fo, dev = self.fo, self.dev
            H, Wt = out.shape[1:]
            base = F.interpolate(self.rgb[None], size=(H, Wt), mode="bicubic", align_corners=False)[0].clamp(0, 1)
            fr, fb = self.vgg.encode(out[None]), self.vgg.encode(base[None])
            rows = []
            for L in range(1, 5):
                F_O, F_R, F_B = fo[L - 1], fr[L - 1], fb[L - 1]
                nn = self.nnfs[L]
                pn = prop_nnf(F_B.shape[1], F_B.shape[2], F_O.shape[1], F_O.shape[2], dev)
                rows.append(dict(
                    L=L,
                    frr=float(F_R.sum() / F_O.sum()), frr_b=float(F_B.sum() / F_O.sum()),
                    fd=float((F_O[:, nn[0], nn[1]] - F_R).pow(2).sum()),
                    fd_b=float((F_O[:, pn[0], pn[1]] - F_B).pow(2).sum()),
                    n=F_R.numel()))
            self.begin("Evaluation", "Quality metrics of the paper: FRR and FD", "Paper Sec. 4.2", [],
                       "Eq. 8-9: feature remain ratio (larger is better) and feature dissimilarity (smaller is better)",
                       [TEX["eq8"], TEX["eq9"]],
                       "features of the retargeted image R are recomputed with VGG-19 and compared with F_O",
                       [D.VGGLevels.encode],
                       "Baseline = plain bicubic resize to the same size (its FD uses the proportional pixel mapping). "
                       "The paper reports FRR 0.5307 and FD 5.3349 for DeepIR (RetargetMe, eps=0.5); the absolute "
                       "numbers here depend on image size, so compare DeepIR with the baseline, not with the paper.",
                       0.0)
            self.say(f"  {'level':>5} | {'FRR deepir':>10} {'FRR bicubic':>11} | {'FD deepir':>12} {'FD bicubic':>12}")
            for r in rows:
                self.say(f"  {r['L']:>5} | {r['frr']:10.4f} {r['frr_b']:11.4f} | {r['fd']:12.2f} {r['fd_b']:12.2f}")
            frr = sum(r["frr"] for r in rows) / 4
            frr_b = sum(r["frr_b"] for r in rows) / 4
            fd = sum(r["fd"] for r in rows) / 4
            fd_b = sum(r["fd_b"] for r in rows) / 4
            fdm = sum(r["fd"] / r["n"] for r in rows) / 4
            fdm_b = sum(r["fd_b"] / r["n"] for r in rows) / 4
            self.say(f"  mean  | {frr:10.4f} {frr_b:11.4f} | {fd:12.2f} {fd_b:12.2f}")
            self.say(f"  FD per feature element (size independent): deepir {fdm:.5f}   bicubic {fdm_b:.5f}")
            self.kv("FRR  deepir / bicubic", f"{frr:.4f} / {frr_b:.4f}   ({'higher is better'})")
            self.kv("FD   deepir / bicubic", f"{fd:.2f} / {fd_b:.2f}   ({'lower is better'})")
            self.kv("FD per element", f"{fdm:.5f} / {fdm_b:.5f}")
            pics = [("original O", self.disp(self.rgb), "original.png"),
                    ("plain bicubic resize", self.disp(base), "baseline_bicubic.png"),
                    ("DeepIR result R", self.disp(out), "retargeted.png")]
            for _, im, name in pics:
                im.save(self.out / name)
            self.gallery_main = [(cap, pil_to_b64(im, 360)) for cap, im, _ in pics]

        # ---- final tables ---------------------------------------------------- #
        def finish(self, total):
            counts = {}
            for s in self.sections:
                for ln in s["lines"]:
                    counts[ln] = counts.get(ln, 0) + 1
            code_of = {1: D.deepir, 2: D.deepir, 4: D.VGGLevels.encode, 5: D.urs, 6: D.colmap, 8: D.deepir,
                       9: D.deconv, 10: D.urs, 11: D.patchmatch, 12: D.colmap, 13: D.deepir, 14: D.warp,
                       15: D.deepir, 16: D.deepir, 17: D.vote}
            self.coverage_rows = []
            self.emit("")
            self.emit("=" * 78)
            self.emit("SUMMARY - Algorithm 1 line coverage")
            self.emit("=" * 78)
            for ln, txt in ALGO_LINES:
                runs = counts.get(ln, 3 if ln in (8, 15) else 1)
                where_ = where(code_of[ln])
                self.coverage_rows.append((ln, txt, runs, where_))
                self.emit(f"  line {ln:>2}  x{runs}   {txt:<62s} {where_}")
            self.timing_rows = [(s["title"], s["algo"], s["time"]) for s in self.sections if s["time"] > 0]
            self.emit("")
            self.emit("timing per step:")
            for title, algo, dt in self.timing_rows:
                self.emit(f"  {dt:7.2f}s  {algo:<20s} {title}")
            self.emit(f"  {total:7.2f}s  total (including tracing overhead)")

    # ------------------------------------------------------------------ #
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    vgg = D.VGGLevels(pretrained=not args.random_weights).to(dev)
    rgb = D.load_image(args.input, args.max_size)
    if args.axis == "h":
        rgb = rgb.transpose(1, 2)
    rgb = rgb.to(dev)

    tr = Tracer(vgg, args.out_dir, args.axis == "h", args.patch)
    t0 = time.time()
    D.deepir(rgb, args.ratio, vgg, args.alphas, args.lbfgs_iters, args.pm_iters, args.patch,
             args.window, args.smooth, args.median, args.vote_radius, log=lambda s: None, hook=tr)
    total = time.time() - t0
    tr.finish(total)
    tr.meta = [("input", args.input), ("device", str(dev)), ("command-line", " ".join(sys.argv[1:])),
               ("ratio requested / effective", f"{args.ratio} / {tr.Wt / tr.W:.4f}"),
               ("alphas", str(args.alphas)), ("L-BFGS iterations", args.lbfgs_iters),
               ("PatchMatch iterations / patch / window / smooth",
                f"{args.pm_iters} / {args.patch} / {args.window} / {args.smooth}"),
               ("median filter / vote radius", f"{args.median} / {args.vote_radius}"),
               ("total time", f"{total:.1f}s")]
    render_html(tr, Path(args.out_dir) / "deepir_report.html")
    tr.logf.close()
    print(f"\nreport : {Path(args.out_dir) / 'deepir_report.html'}")
    print(f"log    : {Path(args.out_dir) / 'deepir_trace.log'}")
    print(f"images : {Path(args.out_dir) / 'retargeted.png'} (+ original.png, baseline_bicubic.png)")
    if not HAVE_MPL:
        print("note: matplotlib is not installed, so the report has no plots (pip install matplotlib)")


def main():
    import deepir as D
    ap = D.build_parser("DeepIR with a step-by-step execution trace of the paper's Algorithm 1")
    ap.add_argument("--out-dir", default="deepir_trace", help="folder for the report, log and images")
    args = ap.parse_args()
    assert 0 < args.ratio < 1, "only shrinking is implemented (0 < ratio < 1)"
    run_trace(args)


if __name__ == "__main__":
    main()
