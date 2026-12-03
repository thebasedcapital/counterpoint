"""Generate an iPhone-scroll-optimized 4:5 (1200x1500) hero visual for X/Twitter.

Built for 0.5-second thumb-stop legibility on mobile X feeds (~375pt iPhone width):
  1. Bold hook header: 0 Fixed Layers · 1 Shared Continuous-ODE Neural VM (101-187 tok/s on M4)
  2. Visual "Standard LLM vs Counterpoint VM" contrast strip (shows WHY this isn't a Transformer
     at a single glance — no generic code demo clutter!)
  3. 12 real per-token 16-tick opcode traces from Apple M4 (`runs/m4_trace_full96.json`):
       heavy semantic tokens (`isinstance`, `TypeError`, `range`) -> full 16/16 ticks (~10.7 ms)
       trivial syntax tokens (`):`, `\\n`, `")`, `:`) -> hardware COMMIT early exit at 5-6 ticks (~5.0 ms!)
  4. 3 giant high-impact bottom stat pills (`97.3 MB`, `2M ctx / 2 GB`, `+53.5% live`)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path("/home/dell/Projects/counterpoint")
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

BG = "#090d13"
CARD = "#111720"
CARD_HI = "#17202e"
BORDER = "#293548"
FG = "#f0f6fc"
MUTED = "#8b98a9"
DIM = "#4b5563"
CYAN = "#38bdf8"     # LOCAL (GDN)
AMBER = "#fbbf24"    # GLOBAL (4-Bank MQA)
VIOLET = "#c084fc"   # REFINE (SwiGLU)
GREEN = "#4ade80"    # COMMIT (Early Exit)
RED_SOFT = "#f87171"
SKIP = "#1a2230"


def main() -> None:
    tr = json.loads((ROOT / "runs/m4_trace_full96.json").read_text())
    recs = tr["records"]

    # Curated 12 real tokens from `m4_trace_full96.json`
    pick = [23, 27, 28, 29, 32, 39, 42, 47, 48, 50, 57, 64]
    rows = [recs[i] for i in pick if i < len(recs)]
    full_ms = [r["ms"] for r in rows if r["active_ops"] == 16]
    early_ms = [r["ms"] for r in rows if r["active_ops"] < 16]
    speedup_x = (sum(full_ms) / len(full_ms)) / (sum(early_ms) / len(early_ms))

    # 1200 x 1500 px (exact 4:5 X portrait hero!)
    fig = plt.figure(figsize=(8.0, 10.0), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 125)
    ax.axis("off")

    # Outer frame
    ax.add_patch(mpatches.FancyBboxPatch(
        (2.0, 2.0), 96.0, 121.0,
        boxstyle="round,pad=0.3,rounding_size=2.2",
        facecolor=CARD, edgecolor=BORDER, linewidth=1.8,
    ))

    # ── 1. HEADER (y = 106.8 .. 121.0) ───────────────────────────────────────
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.0, 106.8), 92.0, 14.0,
        boxstyle="round,pad=0.3,rounding_size=1.6",
        facecolor=CARD_HI, edgecolor=CYAN, linewidth=1.6,
    ))
    ax.text(6.8, 116.6, "COUNTERPOINT-135M", color=FG, fontsize=22.5, fontweight="bold",
            family="DejaVu Sans", va="center")
    ax.text(6.8, 110.6, "0 Fixed Layers  ·  1 Shared Continuous-ODE Neural VM",
            color=CYAN, fontsize=11.3, fontweight="bold", family="DejaVu Sans", va="center")

    # Right-side M4 speed badge (vertically centered in header)
    ax.add_patch(mpatches.FancyBboxPatch(
        (71.8, 109.6), 22.0, 8.4,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor="#0d2b1c", edgecolor=GREEN, linewidth=1.5,
    ))
    ax.text(82.8, 115.2, "101–187 tok/s", color=GREEN, fontsize=13.0, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="center")
    ax.text(82.8, 111.5, "Apple M4 · INT4 MLX", color="#a7f3d0", fontsize=8.4, fontweight="bold",
            family="DejaVu Sans", va="center", ha="center")

    # ── 2. VISUAL CONTRAST STRIP: TRANSFORMER vs COUNTERPOINT (y = 85.2..104.2) ─
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.0, 85.2), 92.0, 19.0,
        boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor=BG, edgecolor=BORDER, linewidth=1.3,
    ))
    ax.text(6.6, 101.4, "WHY THIS ISN'T A TRANSFORMER  (EVERY TOKEN WRITES ITS OWN GRAPH)",
            color=MUTED, fontsize=9.8, fontweight="bold", family="DejaVu Sans Mono", va="center")

    # Row A: Standard Transformer (rigid fixed stack)
    y_std = 95.8
    ax.text(6.6, y_std, "Standard LLM", color=RED_SOFT, fontsize=10.6, fontweight="bold",
            family="DejaVu Sans", va="center")
    for i in range(12):
        bx = 26.2 + i * 3.15
        lbl = "A" if i % 2 == 0 else "F"
        ax.add_patch(mpatches.FancyBboxPatch(
            (bx, y_std - 1.25), 2.65, 2.5,
            boxstyle="round,pad=0.02,rounding_size=0.35",
            facecolor="#242b36", edgecolor="#3b4556", linewidth=0.9,
        ))
        ax.text(bx + 1.325, y_std, lbl, color="#9ca3af", fontsize=8.8, fontweight="bold",
                family="DejaVu Sans Mono", va="center", ha="center")
    ax.text(66.0, y_std, "Fixed layers on EVERY token", color="#fca5a5", fontsize=9.5,
            fontweight="bold", family="DejaVu Sans", va="center")

    # Subtle divider line
    ax.plot([6.6, 93.4], [92.4, 92.4], color="#1f2937", linewidth=1.0)

    # Row B: Counterpoint VM (dynamic per-token op stream + early halt)
    y_cp = 89.0
    ax.text(6.6, y_cp, "Counterpoint", color=GREEN, fontsize=10.6, fontweight="bold",
            family="DejaVu Sans", va="center")
    demo_ops = ["R", "L", "L", "L", "L", "G", "C", "·", "·", "·", "·", "·"]
    op_cmap = {"L": CYAN, "G": AMBER, "R": VIOLET, "C": GREEN, "·": SKIP}
    for i, ch in enumerate(demo_ops):
        bx = 26.2 + i * 3.15
        fc = op_cmap[ch]
        ax.add_patch(mpatches.FancyBboxPatch(
            (bx, y_cp - 1.25), 2.65, 2.5,
            boxstyle="round,pad=0.02,rounding_size=0.35",
            facecolor=fc, edgecolor=("none" if ch != "·" else "#2a3545"),
            linewidth=0.7, alpha=(0.98 if ch != "·" else 0.7),
        ))
        if ch != "·":
            ax.text(bx + 1.325, y_cp, ch, color="#090d12", fontsize=8.8, fontweight="bold",
                    family="DejaVu Sans Mono", va="center", ha="center")
    ax.text(66.0, y_cp, "1 shared 61 MB core · halts ⚡", color=GREEN, fontsize=9.5,
            fontweight="bold", family="DejaVu Sans", va="center")

    # ── 3. MAIN HERO: 12 REAL M4 PER-TOKEN EXECUTION TRACES (y = 18.8..82.8) ──
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.0, 18.8), 92.0, 63.8,
        boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor=BG, edgecolor=BORDER, linewidth=1.3,
    ))
    ax.text(6.6, 79.4, "LIVE APPLE M4 OPCODE TRACE", color=AMBER, fontsize=11.0,
            fontweight="bold", family="DejaVu Sans Mono", va="center")

    # Right-aligned real speedup callout pill in trace header
    ax.add_patch(mpatches.FancyBboxPatch(
        (56.2, 77.6), 37.6, 3.6,
        boxstyle="round,pad=0.1,rounding_size=0.7",
        facecolor="#0d261a", edgecolor="#238636", linewidth=1.1,
    ))
    ax.text(75.0, 79.4, f"SYNTAX HALTS {speedup_x:.1f}× FASTER ON HARDWARE ⚡",
            color=GREEN, fontsize=8.8, fontweight="bold", family="DejaVu Sans Mono",
            va="center", ha="center")

    # Big legible Legend Pills
    pills = [
        ("L  GDN", CYAN, 6.6, 14.4),
        ("G  4-Bank MQA", AMBER, 22.5, 22.8),
        ("R  SwiGLU", VIOLET, 46.8, 18.0),
        ("C  COMMIT", GREEN, 66.3, 17.6),
        ("·  Skip", MUTED, 85.2, 8.6),
    ]
    for ltxt, lcol, lx, lw in pills:
        ax.add_patch(mpatches.FancyBboxPatch(
            (lx, 72.8), lw, 3.3,
            boxstyle="round,pad=0.1,rounding_size=0.6",
            facecolor=CARD, edgecolor=lcol, linewidth=1.1,
        ))
        ax.text(lx + lw / 2, 74.45, ltxt, color=lcol, fontsize=9.2, fontweight="bold",
                family="DejaVu Sans Mono", va="center", ha="center")

    # Column Headers (span TICK 1 -> 16 aligned exactly with tiles x=24.8..75.8)
    ax.text(6.6, 69.6, "TOKEN", color=MUTED, fontsize=9.2, fontweight="bold", family="DejaVu Sans Mono", va="center")
    ax.text(24.8, 69.6, "TICK 1", color=MUTED, fontsize=9.2, fontweight="bold", family="DejaVu Sans Mono", va="center")
    ax.annotate("", xy=(72.2, 69.6), xytext=(33.2, 69.6),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    ax.text(75.8, 69.6, "16", color=MUTED, fontsize=9.2, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="right")
    ax.text(85.8, 69.6, "WALL TIME", color=MUTED, fontsize=9.2, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="center")

    y_row = 65.4
    row_step = 4.05

    for r in rows:
        tok_disp = repr(r["token"])[1:-1].strip()
        if r["token"] == "\n":
            tok_disp = "\\n"
        if len(tok_disp) > 10:
            tok_disp = tok_disp[:10]
        early = r["active_ops"] < 16

        if early:
            ax.add_patch(mpatches.FancyBboxPatch(
                (5.4, y_row - 1.68), 89.2, 3.36,
                boxstyle="round,pad=0.05,rounding_size=0.6",
                facecolor="#0d261a", edgecolor="#238636", linewidth=0.95, alpha=0.88,
            ))

        ax.text(6.6, y_row, tok_disp, color=(GREEN if early else FG),
                fontsize=12.4, fontweight="bold", family="DejaVu Sans Mono", va="center")

        tr_s = r["trace"]
        for t_i, ch in enumerate(tr_s[:16]):
            bx = 24.8 + t_i * 3.22
            fc = op_cmap.get(ch, SKIP)
            ax.add_patch(mpatches.FancyBboxPatch(
                (bx, y_row - 1.28), 2.74, 2.56,
                boxstyle="round,pad=0.02,rounding_size=0.38",
                facecolor=fc, edgecolor=("none" if ch != "·" else "#2a3545"),
                linewidth=0.65, alpha=(0.98 if ch != "·" else 0.72),
            ))
            if ch != "·":
                ax.text(bx + 1.37, y_row, ch, color="#090d12", fontsize=9.8, fontweight="bold",
                        family="DejaVu Sans Mono", va="center", ha="center")

        lat_str = f"{r['ms']:.1f}ms"
        if early:
            ax.text(85.8, y_row, f"{lat_str} ⚡", color=GREEN, fontsize=11.6, fontweight="bold",
                    family="DejaVu Sans Mono", va="center", ha="center")
        else:
            ax.text(85.8, y_row, lat_str, color=MUTED, fontsize=11.2, fontweight="bold",
                    family="DejaVu Sans Mono", va="center", ha="center")

        y_row -= row_step

    # ── 4. BOTTOM 3 GIANT STAT PILLS (y = 4.0 .. 16.4) ───────────────────────
    bottom_cards = [
        (4.0,  29.2, "INT4 FOOTPRINT",     "97.3 MB",      "61 MB VM · 0.06s MLX load", CYAN),
        (35.4, 29.2, "4-BANK SPARSE KV",   "2M ctx / 2 GB", "1,024 B/tok · 100% recall", AMBER),
        (66.8, 29.2, "COMPUTE-PRICE DIAL", "+53.5% live",  "104 → 160 tok/s no retrain", GREEN),
    ]
    for cx, cw, lbl, big, sub, accent in bottom_cards:
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx, 4.0), cw, 12.4,
            boxstyle="round,pad=0.25,rounding_size=1.3",
            facecolor=CARD_HI, edgecolor=BORDER, linewidth=1.3,
        ))
        ax.text(cx + cw / 2, 13.9, lbl, color=MUTED, fontsize=9.0, fontweight="bold",
                family="DejaVu Sans", va="center", ha="center")
        ax.text(cx + cw / 2, 9.7, big, color=accent, fontsize=16.0, fontweight="bold",
                family="DejaVu Sans Mono", va="center", ha="center")
        ax.text(cx + cw / 2, 5.9, sub, color=FG, fontsize=9.0,
                family="DejaVu Sans", va="center", ha="center")

    out_path = ASSETS / "counterpoint_m4_hero_mobile.png"
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.0f} KB) · early-exit speedup={speedup_x:.2f}x")


if __name__ == "__main__":
    main()
