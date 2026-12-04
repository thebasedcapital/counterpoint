"""Generate 4 publication-grade vector PDF figures (and 150-DPI PNG previews)
for the Counterpoint paper from verified repository data (`runs/*.json` & `README.md`),
styled to match Apple ML Research's arXiv craft (`arXiv:2603.08001`).

Outputs in `paper/figures/`:
  1. fig1_architecture.pdf (+ preview_fig1_architecture.png)          [label: fig:arch]
  2. fig2_m4_trace_and_dial.pdf (+ preview_fig2_m4_trace_and_dial.png) [label: fig:m4]
  3. fig3_scaling_and_loopcd.pdf (+ preview_fig3_scaling_and_loopcd.png) [label: fig:scaling]
  4. fig4_kv_and_2m_sparse.pdf (+ preview_fig4_kv_and_2m_sparse.png)   [label: fig:kv2m]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path("/home/dell/Projects/counterpoint")
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Apple ML Research (`arXiv:2603.08001`) Palette & Neutrals
BG = "#FFFFFF"
DARK = "#1D1D1F"       # Apple near-black headings
FG = "#333333"         # `fgcolor` — axes spines & primary labels
TEXTGRAY = "#6E6E73"   # `textgray` — muted baselines, subtitles, notes
HAIRLINE = "#BBBBBB"   # `0.6pt` whisper-thin panel separator
GRID = "#E0E0E0"       # `0.5pt` ultra-light grid
BG_GRAY = "#EEEEEE"    # `bgcolor` — Apple hero neutral
SLATE_BG = "#F4F5F7"   # subtle interior tint

# Apple ML Research Accents
BLUE = "#007AFF"       # System Blue — LOCAL (GDN), Single-Op, Base v7
EMERALD = "#1E8E3E"    # Apple Emerald — COMMIT, Instruct v7, Sparse GLOBAL, LoopCD
AMBER = "#D97706"      # Warm Amber — GLOBAL (4-Bank MQA), Instruct v6
VIOLET = "#AF52DE"     # Apple Violet — REFINE (SwiGLU)
TEAL = "#00A3A3"       # Apple Teal — CUDA-Graph INT4 / Secondary
CORAL = "#D93829"      # Apple Coral — Fixed Transformer / Dense OOM / GPT-2

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": FG,
    "axes.linewidth": 0.65,
    "axes.labelcolor": FG,
    "axes.titlecolor": DARK,
    "xtick.color": FG,
    "ytick.color": FG,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "text.color": FG,
    "font.family": "sans-serif",
    "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"],
    "font.monospace": ["Adwaita Mono", "DejaVu Sans Mono"],
    "font.size": 9.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})


def _save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"preview_{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05, facecolor=BG)
    fig.savefig(png_path, format="png", dpi=150, bbox_inches="tight", pad_inches=0.05, facecolor=BG)
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


def _add_panel_divider(fig: plt.Figure, x_fig: float, y0: float = 0.06, y1: float = 0.94) -> None:
    """Whisper-thin vertical hairline (`0.6pt`) separating multi-panel figures (2603.08001 style)."""
    fig.add_artist(Line2D([x_fig, x_fig], [y0, y1], transform=fig.transFigure,
                          color=HAIRLINE, linewidth=0.65, linestyle="-"))


def _pill_badge(ax: plt.Axes, x: float, y: float, text: str, *,
                ha: str = "left", va: str = "top", fontsize: float = 8.0,
                ec: str = "#555555", fc: str = "#FFFFFF", color: str = DARK) -> None:
    """Clean white corner pill badge (`ec=#555555, lw=0.65`, matching 2603.08001 Figs 3/4/10)."""
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fontsize, fontweight="bold", color=color,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=fc, edgecolor=ec, linewidth=0.65),
        zorder=6,
    )


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#CCCCCC",
    lw: float = 0.75,
    r: float = 0.7,
    alpha: float = 1.0,
    ls: str = "-",
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#D1D5DB",
    accent: str | None = None,
    tint_bg: str | None = None,
    tint_alpha: float = 0.12,
    lw: float = 0.75,
    r: float = 0.8,
    zorder: int = 2,
) -> None:
    """Crisp flat Apple-ML card (`2603.08001` style): hairline stroke + pastel wash, zero heavy box clutter."""
    _box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, zorder=zorder)
    if tint_bg is not None:
        _box(ax, x + 0.15, y + 0.15, w - 0.3, h - 0.3,
             fc=tint_bg, ec="none", alpha=tint_alpha, r=max(r - 0.15, 0.2), zorder=zorder)
    if accent is not None:
        bar_w = min(0.55, w * 0.045)
        _box(ax, x + 0.25, y + 0.28, bar_w, h - 0.56,
             fc=accent, ec="none", r=0.26, zorder=zorder + 1)


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = FG,
    lw: float = 0.95,
    rad: float = 0.0,
    ls: str = "-",
    ms: float = 9.5,
    zorder: int = 3,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=ms / 10.0 * 1.08,
        zorder=zorder,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: Architecture Comparison (Fixed Transformer vs Counterpoint VM)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig = plt.figure(figsize=(12.8, 6.0), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 60)
    ax.axis("off")

    # Whisper-thin vertical hairline dividing Panel (a) and Panel (b) — zero heavy outer frames!
    ax.plot([39.6, 39.6], [2.2, 58.2], color=HAIRLINE, linewidth=0.65, zorder=1)

    # =========================================================================
    # Panel (a): Standard Fixed L-Layer Transformer (Left ~30%)
    # =========================================================================
    ax.text(19.6, 57.2, "(a) Standard Fixed $L$-Layer Transformer", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color=DARK)
    ax.text(19.6, 54.5, "Static $L$-layer depth & $L$ separate KV caches per token",
            ha="center", va="center", fontsize=8.0, color=TEXTGRAY)

    # Bottom real tokens matching Page 1
    _card(ax, 2.4, 3.6, 15.2, 5.4, fc="#FFFFFF", ec="#D1D5DB", accent=TEXTGRAY, lw=0.75, r=0.7, zorder=3)
    ax.text(10.3, 7.2, "Easy syntax", ha="center", va="center", fontsize=7.5, color=TEXTGRAY, zorder=4)
    ax.text(10.3, 4.9, "):", ha="center", va="center", fontsize=9.0, fontweight="bold",
            family="monospace", color=DARK, zorder=4)

    _card(ax, 21.6, 3.6, 15.2, 5.4, fc="#FFFFFF", ec="#D1D5DB", accent=TEXTGRAY, lw=0.75, r=0.7, zorder=3)
    ax.text(29.5, 7.2, "Hard semantic", ha="center", va="center", fontsize=7.5, color=TEXTGRAY, zorder=4)
    ax.text(29.5, 4.9, "TypeError", ha="center", va="center", fontsize=8.6, fontweight="bold",
            family="monospace", color=DARK, zorder=4)

    # Rigid stack of L layers with translucent coral KV blocks
    layer_y = [12.4, 21.8, 34.4]
    layer_meta = [
        ("Layer 1", "Attn + FFN", r"KV$_1$"),
        ("Layer 2", "Attn + FFN", r"KV$_2$"),
        ("Layer $L$", "Attn + FFN", r"KV$_L$"),
    ]
    for ly, (ltitle, lsub, kv_lbl) in zip(layer_y, layer_meta):
        _card(ax, 2.4, ly, 34.4, 6.0, fc="#FFFFFF", ec="#D1D5DB", accent=CORAL, lw=0.75, r=0.8, zorder=3)
        ax.text(13.2, ly + 3.85, ltitle, ha="center", va="center", fontsize=8.7, fontweight="bold", color=DARK, zorder=4)
        ax.text(13.2, ly + 1.75, lsub, ha="center", va="center", fontsize=7.5, color=TEXTGRAY, zorder=4)

        # Pastel coral KV cache block with 0.75pt stroke
        _box(ax, 24.4, ly + 1.25, 10.6, 3.5, fc=CORAL, ec="none", alpha=0.14, r=0.55, zorder=3)
        _box(ax, 24.4, ly + 1.25, 10.6, 3.5, fc="none", ec=CORAL, lw=0.75, r=0.55, zorder=4)
        ax.text(29.7, ly + 3.0, kv_lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color=CORAL, zorder=5)

    ax.text(13.2, 31.2, r"$\vdots$", ha="center", va="center", fontsize=13.5, color=TEXTGRAY, zorder=4)
    ax.text(29.7, 31.2, r"$\vdots$", ha="center", va="center", fontsize=13.5, color=CORAL, zorder=4)

    # Vertical connectors forcing both tokens through all L layers
    _arrow(ax, (10.0, 9.1), (10.0, 12.3), color=CORAL, lw=1.05, zorder=4)
    _arrow(ax, (29.2, 9.1), (18.4, 12.3), color=CORAL, lw=1.05, rad=0.16, zorder=4)
    for tx in (10.0, 18.4):
        _arrow(ax, (tx, 18.5), (tx, 21.7), color=CORAL, lw=1.05, zorder=4)
        _arrow(ax, (tx, 27.9), (tx, 29.8), color=CORAL, lw=1.05, zorder=4)
        _arrow(ax, (tx, 32.4), (tx, 34.3), color=CORAL, lw=1.05, zorder=4)
        _arrow(ax, (tx, 40.5), (tx, 43.9), color=CORAL, lw=1.05, zorder=4)

    # Top KV / FLOP summary card
    _card(ax, 2.4, 44.1, 34.4, 5.8, fc="#FFFFFF", ec=CORAL, tint_bg=CORAL, tint_alpha=0.09, lw=0.8, r=0.8, zorder=3)
    ax.text(19.6, 48.0, "Fixed $L$-Layer Compute", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=DARK, zorder=4)
    ax.text(19.6, 45.7, "12–37 KB/tok KV  (24–72 GB @ 2M)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=CORAL, zorder=4)

    # =========================================================================
    # Panel (b): Counterpoint Continuous-ODE Neural VM (Right ~70%)
    # =========================================================================
    ax.text(83.8, 57.2, "(b) Counterpoint Continuous-ODE Neural Virtual Machine",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color=DARK)
    ax.text(83.8, 54.5,
            "1 weight-tied 4-op core · arbitrary test-time ticks $K \\in [6, 32]$ · 1,024 B/tok persistent KV",
            ha="center", va="center", fontsize=8.0, color=TEXTGRAY)

    # --- Column 1: Continuous-ODE Clock & Token State Register ---
    _card(ax, 42.2, 37.8, 17.8, 12.2, fc="#FFFFFF", ec=BLUE, tint_bg=BLUE, tint_alpha=0.06, lw=0.75, r=0.85, zorder=3)
    ax.text(51.4, 48.1, "Continuous-ODE Clock", ha="center", va="center", fontsize=8.4, fontweight="bold", color=DARK, zorder=4)
    ax.text(51.4, 45.1, r"$s_t = \frac{t+0.5}{K} \in [0, 1]$", ha="center", va="center", fontsize=8.6, color=BLUE, zorder=4)
    ax.text(51.4, 42.1, r"Fourier $\phi(s_t)$,  $\Delta s = 16/K$", ha="center", va="center", fontsize=7.7, color=TEXTGRAY, zorder=4)
    _box(ax, 44.2, 38.8, 14.2, 2.1, fc=BLUE, ec="none", alpha=0.12, r=0.45, zorder=4)
    _box(ax, 44.2, 38.8, 14.2, 2.1, fc="none", ec=BLUE, lw=0.65, r=0.45, zorder=5)
    ax.text(51.3, 39.85, "elastic price dial $p$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=BLUE, zorder=6)

    _card(ax, 42.2, 21.8, 17.8, 12.4, fc="#FFFFFF", ec=BLUE, tint_bg=BLUE, tint_alpha=0.06, lw=0.75, r=0.85, zorder=3)
    ax.text(51.4, 32.3, "Token State Register", ha="center", va="center", fontsize=8.4, fontweight="bold", color=DARK, zorder=4)
    ax.text(51.4, 29.6, r"State $h_t \in \mathbb{R}^d$,  initial $h_0$", ha="center", va="center", fontsize=7.8, color=TEXTGRAY, zorder=4)
    ax.text(51.4, 27.1, r"residual $\Delta_t = h_t - h_0$", ha="center", va="center", fontsize=7.7, color=TEXTGRAY, zorder=4)
    _box(ax, 44.0, 22.8, 14.6, 2.6, fc=BLUE, ec="none", alpha=0.12, r=0.45, zorder=4)
    _box(ax, 44.0, 22.8, 14.6, 2.6, fc="none", ec=BLUE, lw=0.7, r=0.45, zorder=5)
    ax.text(51.3, 24.1, r"MoLo $h_0$ reinjection", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE, zorder=6)

    # --- Column 2: Centerpiece Causal Instruction Scheduler ---
    sched_x, sched_y, sched_w, sched_h = 64.4, 28.8, 22.4, 18.8
    _card(ax, sched_x, sched_y, sched_w, sched_h, fc="#FFFFFF", ec=DARK, lw=0.85, r=0.9, zorder=3)
    _box(ax, sched_x + 0.08, sched_y + sched_h - 4.4, sched_w - 0.16, 4.32,
         fc=DARK, ec=DARK, lw=0.4, r=0.8, zorder=4)
    ax.text(sched_x + sched_w / 2, sched_y + sched_h - 2.2, "Causal Instruction Scheduler",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#FFFFFF", zorder=5)

    ax.text(sched_x + sched_w / 2, sched_y + 11.9, r"$O(1)$ stateful causal controller",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=DARK, zorder=4)
    ax.text(sched_x + sched_w / 2, sched_y + 9.25, r"reads $h_t,\, h_t{-}h_0,\, \phi(s_t),\, p$",
            ha="center", va="center", fontsize=7.7, color=TEXTGRAY, zorder=4)
    ax.text(sched_x + sched_w / 2, sched_y + 6.8, "hard 1-of-4 forward dispatch",
            ha="center", va="center", fontsize=7.6, color=TEXTGRAY, zorder=4)
    ax.text(sched_x + sched_w / 2, sched_y + 4.45, "ST counterfactual credit",
            ha="center", va="center", fontsize=7.6, color=TEXTGRAY, zorder=4)
    _box(ax, sched_x + 1.6, sched_y + 1.05, sched_w - 3.2, 2.3,
         fc=SLATE_BG, ec="#D1D5DB", lw=0.65, r=0.45, zorder=4)
    ax.text(sched_x + sched_w / 2, sched_y + 2.2, r"selects  $\in \{\mathsf{L},\,\mathsf{G},\,\mathsf{R},\,\mathsf{C}\}$",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=DARK, zorder=5)

    _arrow(ax, (60.1, 43.8), (64.3, 40.6), color=BLUE, lw=1.05, rad=-0.12, zorder=4)
    _arrow(ax, (60.1, 29.4), (64.3, 33.8), color=BLUE, lw=1.05, rad=0.14, zorder=4)

    # --- Column 3: Four Apple-Accent Operator Cards ---
    ops = [
        (44.2, "L", "LOCAL · Gated DeltaNet", "Signed Householder · $O(1)$ state", BLUE, 0.14),
        (36.6, "G", "GLOBAL · 4-Bank MQA + Sinks", "1,024 B/tok KV · 3-level AABB", AMBER, 0.05),
        (29.0, "R", "REFINE · SwiGLU FFN", "10,240-wide semantic · 0 KV", VIOLET, -0.05),
        (21.2, "C", "COMMIT · Clock-Blind Halt", "Hardware early exit · skips ticks", EMERALD, -0.15),
    ]
    op_x, op_w, op_h = 92.0, 31.2, 6.2
    for oy, code, title, sub, col, rad in ops:
        _card(ax, op_x, oy, op_w, op_h, fc="#FFFFFF", ec=col, tint_bg=col, tint_alpha=0.10, lw=0.8, r=0.8, zorder=3)
        _box(ax, op_x + 1.5, oy + 1.35, 3.5, 3.5, fc=col, ec="none", r=0.65, zorder=4)
        ax.text(op_x + 3.25, oy + 3.1, code, ha="center", va="center",
                fontsize=9.2, fontweight="bold", family="monospace", color="#FFFFFF", zorder=5)
        ax.text(op_x + 6.0, oy + 4.2, title, ha="left", va="center",
                fontsize=8.1, fontweight="bold", color=DARK, zorder=4)
        ax.text(op_x + 6.0, oy + 1.85, sub, ha="left", va="center",
                fontsize=7.4, color=TEXTGRAY, zorder=4)

        _arrow(ax, (sched_x + sched_w + 0.1, sched_y + 8.8), (op_x - 0.15, oy + op_h / 2),
               color=col, lw=1.1, rad=rad, zorder=4)

    # --- COMMIT Exit Card ---
    _card(ax, op_x, 14.8, op_w, 3.4, fc="#FFFFFF", ec=EMERALD, tint_bg=EMERALD, tint_alpha=0.12, lw=0.8, r=0.65, zorder=3)
    ax.text(op_x + op_w / 2, 16.5, r"Halted / Final $h_K$  $\rightarrow$  RMSNorm + LM Head",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=EMERALD, zorder=4)
    _arrow(ax, (op_x + op_w / 2, 21.1), (op_x + op_w / 2, 18.35), color=EMERALD, lw=1.15, zorder=4)

    # --- Continuous-ODE Update Box & Smooth Loopback ---
    ode_x, ode_y, ode_w, ode_h = 64.4, 15.6, 22.4, 6.0
    _card(ax, ode_x, ode_y, ode_w, ode_h, fc="#FFFFFF", ec=BLUE, tint_bg=BLUE, tint_alpha=0.07, accent=BLUE, lw=0.8, r=0.8, zorder=3)
    ax.text(ode_x + ode_w / 2 + 0.25, ode_y + 4.15, "Continuous-ODE Update",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=DARK, zorder=4)
    ax.text(ode_x + ode_w / 2 + 0.25, ode_y + 1.8, r"$h_{t+1} = h_t + \Delta s \cdot \Delta h_t$",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=BLUE, zorder=4)

    bus_x = 125.0
    for oy, col in [(47.3, BLUE), (39.7, AMBER), (32.1, VIOLET)]:
        ax.add_patch(FancyArrowPatch(
            (op_x + op_w + 0.1, oy), (bus_x, oy - 1.2),
            connectionstyle="arc3,rad=-0.22",
            arrowstyle="-", color=col, linewidth=1.0, zorder=3,
        ))
    ax.plot([bus_x, bus_x], [46.1, 13.0], color=FG, lw=0.95, solid_capstyle="round", zorder=3)
    _arrow(ax, (bus_x, 13.0), (ode_x + ode_w / 2, ode_y - 0.1), color=FG, lw=1.05, rad=-0.05, zorder=4)
    ax.text(105.0, 13.5, r"active tokens loop  $t = 0, \dots, K{-}1$",
            ha="center", va="center", fontsize=7.4, color=TEXTGRAY, style="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none"), zorder=5)

    _arrow(ax, (ode_x - 0.1, ode_y + 3.1), (60.1, 24.6), color=BLUE, lw=1.15, rad=-0.22, zorder=4)

    # =========================================================================
    # Signature Bottom Strip inside Panel (b): Live M4 Trace (Page 1 tokens)
    # =========================================================================
    strip_x, strip_y, strip_w, strip_h = 42.2, 2.4, 83.2, 8.2
    ax.plot([strip_x, strip_x + strip_w], [strip_y + strip_h, strip_y + strip_h],
            color=HAIRLINE, linewidth=0.65, zorder=2)
    ax.text(strip_x, strip_y + 6.9, "Live Apple M4 INT4 Execution Trace",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color=DARK, zorder=4)
    ax.text(strip_x + strip_w, strip_y + 6.9, "Ticks 1 → 16", ha="right", va="center",
            fontsize=7.3, fontweight="bold", color=TEXTGRAY, zorder=4)

    tile_cmap = {"L": BLUE, "G": AMBER, "R": VIOLET, "C": EMERALD, "·": "#F1F3F5"}
    trace_rows = [
        ("):",        "RLLLLGC·········", "5.06 ms  (early halt, 2.0× faster)", True,  strip_y + 4.35),
        ("TypeError", "RLLLLRGLRLGGRGLR", "10.03 ms (full 16 ticks)",         False, strip_y + 1.65),
    ]
    for tok_lbl, tr_str, lat_lbl, is_early, ry in trace_rows:
        if is_early:
            _box(ax, strip_x, ry - 0.95, strip_w, 1.9, fc=EMERALD, ec="none", alpha=0.09, r=0.45, zorder=2)
            _box(ax, strip_x, ry - 0.95, strip_w, 1.9, fc="none", ec=EMERALD, alpha=0.45, lw=0.65, r=0.45, zorder=3)
        ax.text(strip_x + 0.8, ry, tok_lbl, ha="left", va="center", fontsize=8.0, fontweight="bold",
                family="monospace", color=(EMERALD if is_early else DARK), zorder=4)
        for ti, ch in enumerate(tr_str):
            bx = 54.4 + ti * 2.48
            fc = tile_cmap[ch]
            _box(ax, bx, ry - 0.72, 2.08, 1.44, fc=fc,
                 ec=("none" if ch != "·" else "#D1D5DB"), lw=0.5, r=0.3,
                 alpha=(0.95 if ch != "·" else 0.85), zorder=4)
            if ch != "·":
                ax.text(bx + 1.04, ry, ch, ha="center", va="center", fontsize=6.4,
                        fontweight="bold", family="monospace", color="#FFFFFF", zorder=5)
        ax.text(95.2, ry, lat_lbl, ha="left", va="center", fontsize=7.6,
                fontweight=("bold" if is_early else "normal"),
                family="monospace", color=(EMERALD if is_early else TEXTGRAY), zorder=4)

    _save_both(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Apple M4 Real Per-Token Trace + Compute-Price Dial
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    tr = json.loads((ROOT / "runs/m4_trace_full96.json").read_text())
    recs = tr["records"]

    # Curated 12 real tokens from `runs/m4_trace_full96.json` (`def is_prime` body)
    pick = [23, 27, 28, 29, 32, 39, 42, 47, 48, 50, 57, 64]
    rows = [recs[i] for i in pick]
    full_ms = [r["ms"] for r in rows if r["active_ops"] == 16]
    early_ms = [r["ms"] for r in rows if r["active_ops"] < 16]
    speedup_x = (sum(full_ms) / len(full_ms)) / (sum(early_ms) / len(early_ms))

    fig = plt.figure(figsize=(12.4, 4.9), facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.20, 1.0], wspace=0.24)
    _add_panel_divider(fig, 0.528, 0.08, 0.94)

    # ---- Panel (a): Real 16-tick L/G/R/C opcode tiles ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.8, 100)
    ax.axis("off")

    ax.set_title(
        f"(a) Real M4 INT4 16-Tick Trace (Syntax Halts {speedup_x:.2f}× Faster)",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    # Delicate hairline legend pills
    leg = [
        ("L  LOCAL (GDN)", BLUE, 1.0, 22.5),
        ("G  GLOBAL (4-Bank)", AMBER, 25.0, 26.5),
        ("R  REFINE (SwiGLU)", VIOLET, 53.0, 25.5),
        ("C  COMMIT", EMERALD, 80.0, 19.0),
    ]
    for ltxt, lcol, lx, lw in leg:
        _box(ax, lx, 91.5, lw, 6.0, fc="#FFFFFF", ec=lcol, lw=0.75, r=0.8)
        ax.text(lx + lw / 2, 94.5, ltxt, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=lcol)

    ax.text(1.5, 86.5, "Token", ha="left", va="center", fontsize=8.1, fontweight="bold", color=TEXTGRAY)
    ax.text(22.0, 86.5, "Ticks  1", ha="left", va="center", fontsize=8.1, fontweight="bold", color=TEXTGRAY)
    _arrow(ax, (34.5, 86.5), (76.0, 86.5), color=TEXTGRAY, lw=0.85)
    ax.text(79.5, 86.5, "16", ha="right", va="center", fontsize=8.1, fontweight="bold", color=TEXTGRAY)
    ax.text(98.5, 86.5, "Latency", ha="right", va="center", fontsize=8.1, fontweight="bold", color=TEXTGRAY)

    op_cmap = {"L": BLUE, "G": AMBER, "R": VIOLET, "C": EMERALD, "·": "#F1F3F5"}
    y0 = 80.0
    dy = 6.75
    for idx_r, r in enumerate(rows):
        ry = y0 - idx_r * dy
        early = r["active_ops"] < 16
        if early:
            _box(ax, 0.5, ry - 2.8, 99.0, 5.6, fc=EMERALD, ec="none", alpha=0.09, r=0.7, zorder=1)
            _box(ax, 0.5, ry - 2.8, 99.0, 5.6, fc="none", ec=EMERALD, alpha=0.42, lw=0.65, r=0.7, zorder=2)

        tok_disp = repr(r["token"])[1:-1].strip()
        if r["token"] == "\n":
            tok_disp = r"\n"
        elif r["token"] == '")':
            tok_disp = '")'
        ax.text(1.8, ry, tok_disp, ha="left", va="center",
                fontsize=8.4, fontweight="bold", family="monospace",
                color=(EMERALD if early else DARK), zorder=3)

        tr_s = r["trace"]
        for t_i, ch in enumerate(tr_s[:16]):
            bx = 22.0 + t_i * 3.62
            fc = op_cmap.get(ch, "#F1F3F5")
            _box(ax, bx, ry - 2.1, 3.12, 4.2,
                 fc=fc, ec=("none" if ch != "·" else "#D1D5DB"),
                 lw=0.5, r=0.5, alpha=(0.94 if ch != "·" else 0.85), zorder=2)
            if ch != "·":
                ax.text(bx + 1.56, ry, ch, ha="center", va="center",
                        fontsize=7.2, fontweight="bold", family="monospace",
                        color="#FFFFFF", zorder=3)

        lat_txt = f"{r['ms']:.2f} ms"
        ax.text(98.5, ry, lat_txt, ha="right", va="center",
                fontsize=8.1, fontweight=("bold" if early else "normal"),
                family="monospace", color=(EMERALD if early else TEXTGRAY), zorder=3)

    ax.text(
        50.0, -0.8,
        "Syntax tokens halt at 5–6 ticks (4.4–5.2 ms) vs full 16-tick semantic tokens (9.8–12.6 ms)",
        ha="center", va="center", fontsize=7.8, color=TEXTGRAY, style="italic",
    )

    # ---- Panel (b): Throughput vs compute_price dial & low-K regimes ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title(
        "(b) Apple M4 Throughput vs. Dispatch & Compute Dial",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    cats = ["$K{=}16$\n$p{=}0.00$", "$K{=}16$\n$p{=}0.05$", "$K{=}12$\n+LoopCD", "$K{=}8$\n+LoopCD"]
    single_op = [104.3, 160.1, 133.9, 187.2]
    zero_sync = [99.1, 99.4, 128.7, 179.7]
    rtx_bf16 = [68.2, 68.2, 90.0, 130.4]

    x = np.arange(len(cats))
    w = 0.26

    b1 = ax2.bar(x - w, single_op, width=w, color=BLUE, edgecolor=FG, linewidth=0.6,
                 label="M4 Single-Op INT4 (97.3 MB)", zorder=3)
    b2 = ax2.bar(x, zero_sync, width=w, color=TEXTGRAY, edgecolor=FG, linewidth=0.6,
                 alpha=0.82, label="M4 Zero-Sync Masked INT4", zorder=3)
    b3 = ax2.bar(x + w, rtx_bf16, width=w, color=AMBER, edgecolor=FG, linewidth=0.6,
                 alpha=0.88, label="RTX 4000 CUDA-Graph BF16", zorder=3)

    for bars, col in [(b1, BLUE), (b2, TEXTGRAY), (b3, AMBER)]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 3.0, f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                color=(DARK if col != TEXTGRAY else TEXTGRAY),
            )

    ax2.axvspan(-0.48, 1.48, color=BLUE, alpha=0.045, zorder=0)
    ax2.axvline(1.5, color=HAIRLINE, linestyle="--", linewidth=0.8, zorder=2)

    ax2.annotate(
        "+53.5% live\n(104.3 → 160.1)",
        xy=(1 - w, 169.0), xytext=(0.28, 206.0),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=BLUE, lw=0.7),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.95, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )
    _pill_badge(ax2, 0.02, 0.96, "Elastic Compute Price (p)",
                ha="left", va="top", fontsize=7.6, ec="#555555", fc="#FFFFFF", color=BLUE)
    ax2.text(
        1.14, 114.5, "flat\n(+0.3%)",
        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=TEXTGRAY,
        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85),
    )

    ax2.set_ylabel("Decode Throughput (tok/s) ↑", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.2)
    ax2.set_ylim(0, 268)
    ax2.grid(True, axis="y", color=GRID, linestyle="-", linewidth=0.5, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF",
               edgecolor="#555555", framealpha=0.95).get_frame().set_linewidth(0.65)

    _save_both(fig, "fig2_m4_trace_and_dial")


# ---------------------------------------------------------------------------
# Figure 3: Scaling (v6 vs v7 across OOD K) + Training-Free LoopCD Rescue
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    audit = json.loads((ROOT / "runs/audit_v6_vs_v7.json").read_text())
    qdata = json.loads((ROOT / "runs/exp_loopcd_quant.json").read_text())
    cgdata = json.loads((ROOT / "runs/exp_int4_cudagraph.json").read_text())

    ks = [6, 12, 16, 20, 32]
    x = np.arange(len(ks))

    models = [
        ("hf_base_v6", "Base-105M", TEXTGRAY, ":"),
        ("hf_instruct_v6", "SFT-105M (+28M SFT)", AMBER, "--"),
        ("hf_base_v7", "Base-500M", BLUE, "-"),
        ("hf_instruct_v7", "SFT-500M (+50.5M SFT)", EMERALD, "-"),
    ]
    markers = {"hf_base_v6": "o", "hf_instruct_v6": "s", "hf_base_v7": "o", "hf_instruct_v7": "s"}

    fig = plt.figure(figsize=(12.4, 5.4), facecolor=BG)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.25)
    _add_panel_divider(fig, 0.515, 0.08, 0.94)

    # ---- Panel (a): Stacked PPL & Top-1 Accuracy across OOD K in {6,12,16,20,32} ----
    gs_a = outer[0, 0].subgridspec(2, 1, hspace=0.14)
    ax_ppl = fig.add_subplot(gs_a[0, 0])
    ax_acc = fig.add_subplot(gs_a[1, 0], sharex=ax_ppl)

    ax_ppl.set_title(
        "(a) Pretraining Scaling (105M to 500M) & 2× OOD Depth",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    for key, label, col, ls in models:
        d = audit[key]["depth_and_loopcd"]
        ppls = [d[f"K={k}_stock"]["ppl"] for k in ks]
        accs = [d[f"K={k}_stock"]["acc_pct"] for k in ks]
        mk = markers[key]
        lw = 1.45 if "v6" in key else 2.1
        ax_ppl.plot(x, ppls, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=5.6,
                    markeredgecolor="#222222", markeredgewidth=0.6, label=label, zorder=4)
        ax_acc.plot(x, accs, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=5.6,
                    markeredgecolor="#222222", markeredgewidth=0.6, zorder=4)

    # Subtle pastel OOD region (K > 16) + crisp 4-spine 0.65pt frame (`2603.08001` style)
    for ax_sub in (ax_ppl, ax_acc):
        ax_sub.axvspan(2.35, 4.35, color=EMERALD, alpha=0.07, zorder=0)
        ax_sub.axvline(2.35, color=EMERALD, linestyle=":", linewidth=0.9, zorder=1)
        ax_sub.grid(True, color=GRID, linestyle="-", linewidth=0.5, zorder=1)
        for sp in ax_sub.spines.values():
            sp.set_linewidth(0.65)
            sp.set_color(FG)

    ax_ppl.text(3.35, 8.2, "OOD Depth ($K > 16$)", ha="center", va="center",
                fontsize=7.8, fontweight="bold", color=EMERALD)
    ax_ppl.annotate(
        "14.22 PPL (K=16)",
        xy=(2, 14.22), xytext=(0.95, 7.2),
        fontsize=7.7, fontweight="bold", color=EMERALD,
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=0.9),
    )
    ax_acc.annotate(
        "55.3% Acc (K=20)",
        xy=(3, 55.26), xytext=(1.95, 58.6),
        fontsize=7.7, fontweight="bold", color=EMERALD,
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=0.9),
    )

    ax_ppl.set_ylabel("5-Domain Mean PPL ↓", fontsize=8.8, fontweight="bold")
    ax_ppl.set_ylim(3, 68)
    plt.setp(ax_ppl.get_xticklabels(), visible=False)
    ax_ppl.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="#FFFFFF",
                  edgecolor="#555555", framealpha=0.95, ncol=1).get_frame().set_linewidth(0.65)

    ax_acc.set_ylabel("Top-1 Accuracy (%) ↑", fontsize=8.8, fontweight="bold")
    ax_acc.set_xlabel("Test-Time Continuous-ODE Ticks ($K$)", fontsize=9.0, fontweight="bold")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([f"K={k}" for k in ks], fontsize=8.4)
    ax_acc.set_ylim(29, 63)

    # ---- Panel (b): Training-Free LoopCD Rescue (INT4 & K=12 vs K=16) ----
    gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.42)
    ax_q = fig.add_subplot(gs_b[0, 0])
    ax_k = fig.add_subplot(gs_b[1, 0])

    ax_q.set_title(
        "(b) Training-Free LoopCD: 55 MB INT4 & Compute Recovery",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    q_labels = ["Stock BF16\n(271 MiB)", "Stock INT4\n(55 MB VM)", "INT4 + LoopCD\n(CUDA-Graph)", "INT4 + LoopCD\n(Post-Norm)"]
    q_ppls = [
        cgdata["bf16"]["runs"]["K=16_lcd=0.0"]["ppl"],
        cgdata["int4"]["runs"]["K=16_lcd=0.0"]["ppl"],
        cgdata["int4"]["runs"]["K=16_lcd=0.35"]["ppl"],
        qdata["hf_instruct_v6"]["quant_rescue"]["int4"]["K=16"]["best_postnorm"]["ppl"],
    ]
    q_accs = [
        cgdata["bf16"]["runs"]["K=16_lcd=0.0"]["acc_pct"],
        cgdata["int4"]["runs"]["K=16_lcd=0.0"]["acc_pct"],
        cgdata["int4"]["runs"]["K=16_lcd=0.35"]["acc_pct"],
        qdata["hf_instruct_v6"]["quant_rescue"]["int4"]["K=16"]["best_postnorm"]["acc"] * 100.0,
    ]
    q_cols = [TEXTGRAY, AMBER, TEAL, EMERALD]
    xq = np.arange(len(q_labels))
    bars_q = ax_q.bar(xq, q_ppls, width=0.52, color=q_cols, edgecolor=FG, linewidth=0.6, zorder=3)
    ax_q.axhline(q_ppls[0], color=TEXTGRAY, linestyle="--", linewidth=0.9, zorder=2)

    for bar, ppl, acc in zip(bars_q, q_ppls, q_accs):
        ax_q.text(
            bar.get_x() + bar.get_width() / 2, ppl + 0.14,
            f"{ppl:.2f}\n({acc:.1f}%)", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color=DARK,
        )

    _pill_badge(ax_q, 0.02, 0.95, "SFT-105M (K=16): INT4 + LoopCD beats Stock BF16",
                ha="left", va="top", fontsize=7.2, ec="#555555", fc="#FFFFFF", color=EMERALD)

    ax_q.set_ylabel("Perplexity ↓ (Acc %)", fontsize=8.4, fontweight="bold")
    ax_q.set_xticks(xq)
    ax_q.set_xticklabels(q_labels, fontsize=7.5)
    ax_q.set_ylim(23.5, 28.2)
    ax_q.grid(True, axis="y", color=GRID, linestyle="-", linewidth=0.5, zorder=1)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)

    k_groups = ["Base-105M", "Base-500M", "SFT-105M"]
    k16_stock = [
        audit["hf_base_v6"]["depth_and_loopcd"]["K=16_stock"]["ppl"],
        audit["hf_base_v7"]["depth_and_loopcd"]["K=16_stock"]["ppl"],
        audit["hf_instruct_v6"]["depth_and_loopcd"]["K=16_stock"]["ppl"],
    ]
    k16_acc = [
        audit["hf_base_v6"]["depth_and_loopcd"]["K=16_stock"]["acc_pct"],
        audit["hf_base_v7"]["depth_and_loopcd"]["K=16_stock"]["acc_pct"],
        audit["hf_instruct_v6"]["depth_and_loopcd"]["K=16_stock"]["acc_pct"],
    ]
    k12_lcd = [
        audit["hf_base_v6"]["depth_and_loopcd"]["K=12_lcd_adap50"]["ppl"],
        audit["hf_base_v7"]["depth_and_loopcd"]["K=12_lcd_adap50"]["ppl"],
        audit["hf_instruct_v6"]["depth_and_loopcd"]["K=12_lcd_adap50"]["ppl"],
    ]
    k12_acc = [
        audit["hf_base_v6"]["depth_and_loopcd"]["K=12_lcd_adap50"]["acc_pct"],
        audit["hf_base_v7"]["depth_and_loopcd"]["K=12_lcd_adap50"]["acc_pct"],
        audit["hf_instruct_v6"]["depth_and_loopcd"]["K=12_lcd_adap50"]["acc_pct"],
    ]

    xk = np.arange(len(k_groups))
    wk = 0.34
    bk1 = ax_k.bar(xk - wk / 2, k16_stock, width=wk, color=TEXTGRAY, edgecolor=FG, linewidth=0.6,
                   alpha=0.82, label="Stock K=16 (1.0× FLOPs)", zorder=3)
    bk2 = ax_k.bar(xk + wk / 2, k12_lcd, width=wk, color=BLUE, edgecolor=FG, linewidth=0.6,
                   label="K=12 + LoopCD (0.75× FLOPs)", zorder=3)

    for bar, ppl, acc in zip(bk1, k16_stock, k16_acc):
        ax_k.text(bar.get_x() + bar.get_width() / 2, ppl + 0.6, f"{ppl:.2f}\n({acc:.1f}%)",
                  ha="center", va="bottom", fontsize=7.1, color=TEXTGRAY, fontweight="bold")
    for bar, ppl, acc in zip(bk2, k12_lcd, k12_acc):
        ax_k.text(bar.get_x() + bar.get_width() / 2, ppl + 0.6, f"{ppl:.2f}\n({acc:.1f}%)",
                  ha="center", va="bottom", fontsize=7.1, color=BLUE, fontweight="bold")

    ax_k.set_ylabel("Perplexity ↓ (Acc %)", fontsize=8.4, fontweight="bold")
    ax_k.set_xticks(xk)
    ax_k.set_xticklabels(k_groups, fontsize=8.2, fontweight="bold")
    ax_k.set_ylim(0, 45.5)
    ax_k.grid(True, axis="y", color=GRID, linestyle="-", linewidth=0.5, zorder=1)
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="#FFFFFF",
                edgecolor="#555555", framealpha=0.95, ncol=2).get_frame().set_linewidth(0.65)

    _save_both(fig, "fig3_scaling_and_loopcd")


# ---------------------------------------------------------------------------
# Figure 4: Log-Scale KV Cache @ 2M Tokens + 3-Level AABB Sparse Latency/Recall
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    vs_tfm = json.loads((ROOT / "runs/bench_vs_transformers.json").read_text())
    sp2m = json.loads((ROOT / "runs/exp_sparse_global_4m.json").read_text())

    fig = plt.figure(figsize=(12.4, 4.7), facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25)
    _add_panel_divider(fig, 0.502, 0.08, 0.94)

    # ---- Panel (a): Log-scale KV memory (GB) at 2M tokens ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title(
        "(a) KV Cache Footprint at 2M Tokens (Log Scale)",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    order = [
        ("Counterpoint-135M-Max (4-Bank MQA + AABB)", "Counterpoint\n135M (4-Bank)", EMERALD),
        ("Qwen2.5-0.5B (24L GQA 14Q/2KV)", "Qwen2.5\n0.5B", BLUE),
        ("SmolLM2-135M (30L GQA 9Q/3KV)", "SmolLM2\n135M", AMBER),
        ("Llama-3.2-1B (16L GQA 32Q/8KV)", "Llama-3.2\n1B", VIOLET),
        ("GPT-2 Small (124M, MHA)", "GPT-2\n124M", CORAL),
    ]
    kv_map = {r["name"]: (r["kv_2m_gib"], r["kv_ratio_vs_cp"]) for r in vs_tfm}
    labels = [lbl for _, lbl, _ in order]
    vals = [kv_map[k][0] for k, _, _ in order]
    ratios = [kv_map[k][1] for k, _, _ in order]
    cols = [c for _, _, c in order]

    y_pos = np.arange(len(order))
    bars = ax1.barh(y_pos, vals, color=cols, height=0.55, edgecolor=FG, linewidth=0.6, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 320.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.2, fontweight="bold")
    ax1.invert_yaxis()

    ax1.axvline(8.0, color=EMERALD, linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(8.9, 0.44, "8 GB RTX 4000\nVRAM Limit", color=EMERALD, fontsize=7.7,
             fontweight="bold", va="center", ha="left")

    for bar, v, r in zip(bars, vals, ratios):
        if v < 5.0:
            txt = f" {v:.2f} GB  (1× · Fits 8 GB)"
            ax1.text(v * 1.12, bar.get_y() + bar.get_height() / 2, txt,
                     va="center", ha="left", fontsize=7.9, fontweight="bold", color=EMERALD,
                     bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92), zorder=5)
        else:
            r_str = f"{r:.1f}" if abs(r - round(r)) > 1e-6 else f"{r:.0f}"
            txt = f" {v:.0f} GB  ({r_str}× · OOM)"
            ax1.text(v * 1.12, bar.get_y() + bar.get_height() / 2, txt,
                     va="center", ha="left", fontsize=7.9, fontweight="bold", color=DARK, zorder=5)

    ax1.set_xlabel("KV Cache Memory at 2,097,152 Tokens (GB, BF16, log) ↓", fontsize=8.8, fontweight="bold")
    ax1.grid(True, axis="x", which="both", color=GRID, linestyle="-", linewidth=0.45, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel (b): Decode tick latency & 100% (3/3) needle recall at 32K..2M ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title(
        "(b) Decode Latency & 3/3 Needle Recall (32K to 2M Tokens)",
        fontsize=10.0, fontweight="bold", pad=10, loc="left", color=DARK,
    )

    target_lens = [32768, 262144, 1048576, 2097152]
    x_lbls = ["32K", "256K", "1M", "2M"]
    sp_map = {r["seq_len"]: r for r in sp2m}
    sp_ms = [sp_map[n]["sparse_ms_per_tick"] for n in target_lens]
    recalls = [sp_map[n]["needle_recall"] for n in target_lens]
    dn_ms = [sp_map[n]["dense_ms_per_tick"] for n in target_lens]

    xi = np.arange(len(target_lens))
    valid_dn = [(i, v) for i, v in enumerate(dn_ms) if isinstance(v, (int, float))]
    ax2.plot([i for i, _ in valid_dn], [v for _, v in valid_dn],
             "s-", color=CORAL, linewidth=2.0, markersize=6.4,
             markeredgecolor="#222222", markeredgewidth=0.6,
             label="Dense 4-Bank MQA (OOM ≥ 1M)", zorder=3)
    ax2.plot([1, 2, 3], [valid_dn[-1][1], 23.0, 23.0],
             linestyle="--", color=CORAL, linewidth=1.25, alpha=0.65, zorder=2)
    ax2.text(-0.08, valid_dn[0][1] + 1.55, f"{valid_dn[0][1]:.2f} ms", ha="center", va="bottom",
             fontsize=7.9, fontweight="bold", color=CORAL)
    ax2.text(1, valid_dn[1][1] + 0.9, f"{valid_dn[1][1]:.1f} ms", ha="center", va="bottom",
             fontsize=7.9, fontweight="bold", color=CORAL)
    for i in (2, 3):
        ax2.scatter([i], [23.0], marker="X", s=90, color=CORAL, edgecolors="#222222", linewidths=0.5, zorder=4)
        ax2.text(i, 24.3, "OOM", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=CORAL)

    ax2.plot(xi, sp_ms, "o-", color=EMERALD, linewidth=2.3, markersize=6.8,
             markeredgecolor="#222222", markeredgewidth=0.6,
             label="3-Level AABB Sparse GLOBAL", zorder=4)
    speedups = [sp_map[n]["speedup_vs_dense"] for n in target_lens]
    pos_x = [0.54, 1.04, 2.02, 3.00]
    pos_y = [1.85, 5.30, 2.05, 2.05]
    for i, (ms, rec, spd) in enumerate(zip(sp_ms, recalls, speedups)):
        if isinstance(spd, (int, float)):
            tag = f"{ms:.3f} ms ({spd:.1f}×)\n100% ({rec})"
        else:
            tag = f"{ms:.3f} ms\n100% ({rec})"
        ax2.annotate(
            tag,
            xy=(i, ms), xytext=(pos_x[i], pos_y[i]),
            ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=EMERALD,
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=EMERALD, lw=0.65),
            arrowprops=dict(arrowstyle="-", color=EMERALD, lw=0.75),
            zorder=5,
        )

    _pill_badge(ax2, 0.98, 0.96, "Single 8 GB RTX 4000",
                ha="right", va="top", fontsize=7.3, ec="#555555", fc="#FFFFFF", color=DARK)

    ax2.set_xlabel("Context Length (Tokens)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("GLOBAL Attention Latency (ms / tick) ↓", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(xi)
    ax2.set_xticklabels(x_lbls, fontsize=8.6, fontweight="bold")
    ax2.set_xlim(-0.4, 3.48)
    ax2.set_ylim(0, 28.5)
    ax2.grid(True, color=GRID, linestyle="-", linewidth=0.5, zorder=1)
    for sp in ax2.spines.values():
        sp.set_linewidth(0.65)
        sp.set_color(FG)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF",
               edgecolor="#555555", framealpha=0.95).get_frame().set_linewidth(0.65)

    _save_both(fig, "fig4_kv_and_2m_sparse")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
