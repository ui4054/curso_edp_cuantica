"""Build IBM Quantum-style pedagogical GIFs for 1D Heat spectral diagonalization.

Generates two crisp 1000x520 px animated GIFs in the same directory:
1. diagonalizacion_paso_a_paso_ibm.gif (6 frames, ~2200 ms/frame, loop=0)
2. diagonalizacion_qft_espectro_ibm.gif (10 frames, ~550 ms/frame, loop=0)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import numpy as np
from PIL import Image


# --- Exact canvas & IBM Quantum Learning Light-Theme Palette ---
WIDTH_PX = 1000
HEIGHT_PX = 520
DPI = 100

C_BG = "#FFFFFF"
C_CARD = "#F8FAFC"
C_CARD_ALT = "#F1F5F9"
C_BORDER = "#CBD5E1"
C_BORDER_SOFT = "#E2E8F0"
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_MUTED = "#64748B"
C_BLUE = "#3B82F6"
C_BLUE_DARK = "#1D4ED8"
C_BLUE_BG = "#EFF6FF"
C_PURPLE = "#7C3AED"
C_PURPLE_BG = "#F5F3FF"
C_AMBER = "#F59E0B"
C_AMBER_DARK = "#B45309"
C_AMBER_BG = "#FFFBEB"
C_EMERALD = "#10B981"
C_EMERALD_DARK = "#047857"
C_EMERALD_BG = "#ECFDF5"

FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

# --- Physical & Spectral Model: 4-node 1D Heat (alpha / dx^2 = 2.5) ---
ALPHA_DX2 = 2.5
L_PER = ALPHA_DX2 * np.array([
    [-2.0,  1.0,  0.0,  1.0],
    [ 1.0, -2.0,  1.0,  0.0],
    [ 0.0,  1.0, -2.0,  1.0],
    [ 1.0,  0.0,  1.0, -2.0],
])
LAMBDA_PER = np.array([-10.0 * np.sin(np.pi * k / 4.0) ** 2 for k in range(4)])
LAMBDA_DIR = np.array([-10.0 * np.sin(np.pi * m / 10.0) ** 2 for m in range(1, 5)])

# Initial spatial temperature profile (symmetric -> real positive DFT modes)
U0 = np.array([1.0, 0.3, 0.0, 0.3], dtype=float)
J_IDX = np.arange(4)
K_IDX = np.arange(4)[:, None]
QFT_DAG = 0.5 * np.exp(-2j * np.pi * K_IDX * J_IDX / 4.0)
QFT_MAT = QFT_DAG.conj().T
C0 = np.real_if_close(QFT_DAG @ U0).astype(float)  # [0.8, 0.5, 0.2, 0.5]


def new_canvas() -> tuple[plt.Figure, plt.Axes]:
    """Create an exact 1000x520 pixel-coordinate canvas."""
    fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI, facecolor=C_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=C_BG)
    ax.set_xlim(0, WIDTH_PX)
    ax.set_ylim(0, HEIGHT_PX)
    ax.axis("off")
    return fig, ax


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Render matplotlib figure into a sharp 1000x520 PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if img.size != (WIDTH_PX, HEIGHT_PX):
        img = img.resize((WIDTH_PX, HEIGHT_PX), Image.Resampling.LANCZOS)
    return img


def save_gif(frames: Sequence[Image.Image], path: Path, duration_ms: int) -> None:
    """Quantize cleanly without dither noise and write animated GIF."""
    quantized = [
        frame.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for frame in frames
    ]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = C_CARD,
    edgecolor: str = C_BORDER,
    lw: float = 1.4,
    radius: float = 12.0,
    zorder: int = 1,
) -> None:
    """Draw a rounded card container in pixel coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)


def draw_pill(
    ax: plt.Axes,
    cx: float,
    cy: float,
    text: str,
    bg: str,
    fg: str,
    edge: str | None = None,
    fontsize: float = 10.0,
    pad_x: float = 14.0,
    h: float = 24.0,
    zorder: int = 5,
    bold: bool = True,
    fontfamily: str = FONT_SANS,
) -> float:
    """Draw a crisp rounded badge centered at (cx, cy) and return its width."""
    char_w = 0.80 if fontfamily == FONT_MONO else 0.74
    est_w = max(56.0, len(text) * fontsize * char_w + pad_x * 2.0)
    patch = FancyBboxPatch(
        (cx - est_w / 2.0, cy - h / 2.0),
        est_w,
        h,
        boxstyle=f"round,pad=0,rounding_size={h / 2.0}",
        facecolor=bg,
        edgecolor=edge or bg,
        linewidth=1.3,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        fontfamily=fontfamily,
        color=fg,
        zorder=zorder + 1,
    )
    return est_w


def draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_SLATE,
    lw: float = 2.0,
    mutation: float = 14.0,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    """Draw a clean vector arrow between two pixel coordinates."""
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=mutation,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_step_header(
    ax: plt.Axes,
    step_idx: int,
    title: str,
    subtitle: str,
    badge_text: str,
    badge_bg: str,
    badge_fg: str,
    pill_text_fg: str | None = None,
) -> None:
    """Render shared IBM Quantum Learning header + non-overlapping 6-step tracker."""
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=badge_fg, edgecolor="none", zorder=10))

    # Row 1 (y=493): Left badge + full-width Title (no collision on right!)
    draw_pill(
        ax, 70.0, 493.0, badge_text,
        bg=badge_bg, fg=pill_text_fg or badge_fg, edge=badge_fg,
        fontsize=9.2, pad_x=12.0, h=23.0, zorder=10,
    )
    ax.text(132.0, 493.0, title, ha="left", va="center",
            fontsize=15.5, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Row 2 (y=464): Subtitle on left + 6-step progress strip on right
    ax.text(24.0, 464.0, subtitle, ha="left", va="center",
            fontsize=9.4, fontfamily=FONT_SANS, color=C_SLATE)

    labels = ["0: L4", "1: V†", "2: Λ", "3: f(Λ)", "4: V", "Resumen"]
    start_x = 638.0
    pill_w = 53.0
    gap = 4.0
    for i, lbl in enumerate(labels):
        px = start_x + i * (pill_w + gap)
        py = 454.0
        if i == step_idx:
            bg, fg, ed = badge_fg, "#FFFFFF", badge_fg
        elif i < step_idx:
            bg, fg, ed = C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD
        else:
            bg, fg, ed = C_CARD_ALT, C_MUTED, C_BORDER_SOFT
        patch = FancyBboxPatch(
            (px, py),
            pill_w,
            20.0,
            boxstyle="round,pad=0,rounding_size=6",
            facecolor=bg,
            edgecolor=ed,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(patch)
        ax.text(
            px + pill_w / 2.0,
            py + 10.0,
            lbl,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold" if i == step_idx else "normal",
            fontfamily=FONT_SANS,
            color=fg,
            zorder=6,
        )

    ax.plot([24.0, 976.0], [447.0, 447.0], color=C_BORDER_SOFT, lw=1.2)


def draw_sandwich_footer(ax: plt.Axes, active_part: int) -> None:
    """Draw persistent spectral sandwich equation strip at bottom (y=8..38)."""
    draw_card(ax, 24.0, 8.0, 952.0, 30.0, facecolor=C_CARD_ALT, edgecolor=C_BORDER_SOFT, lw=1.0, radius=8.0)

    if active_part == 5:
        segments = [
            ("|u(t)⟩ =", C_NAVY, False, 74.0),
            ("V", C_EMERALD_DARK, True, 34.0),
            ("·", C_MUTED, False, 16.0),
            ("f(Λ)", C_BLUE_DARK, True, 52.0),
            ("·", C_MUTED, False, 16.0),
            ("V†", C_PURPLE, True, 38.0),
            ("|u₀⟩", C_NAVY, False, 42.0),
            ("≡", C_SLATE, False, 24.0),
            ("QFT† · D(Λ) · QFT |u₀⟩", C_BLUE_DARK, True, 212.0),
        ]
    else:
        mid_lbl = "Λ = V† L V" if active_part == 2 else "f(Λ)"
        mid_col = C_AMBER_DARK if active_part == 2 else C_BLUE_DARK
        segments = [
            ("|u(t)⟩ =", C_NAVY, False, 76.0),
            ("V (o QFT†)", C_EMERALD_DARK, active_part == 4, 108.0),
            ("·", C_MUTED, False, 18.0),
            (mid_lbl, mid_col, active_part in (2, 3), 102.0 if active_part == 2 else 58.0),
            ("·", C_MUTED, False, 18.0),
            ("V† (o QFT)", C_PURPLE, active_part == 1, 108.0),
            ("|u₀⟩", C_NAVY, active_part == 0, 48.0),
        ]

    total_w = sum(s[3] for s in segments) + 8.0 * (len(segments) - 1)
    cursor_x = 500.0 - total_w / 2.0
    for txt, col, is_act, seg_w in segments:
        cx = cursor_x + seg_w / 2.0
        if is_act:
            ax.add_patch(
                FancyBboxPatch(
                    (cursor_x, 12.0),
                    seg_w,
                    22.0,
                    boxstyle="round,pad=0,rounding_size=6",
                    facecolor="#FFFFFF",
                    edgecolor=col,
                    linewidth=1.5,
                    zorder=4,
                )
            )
        ax.text(
            cx,
            23.0,
            txt,
            ha="center",
            va="center",
            fontsize=10.2,
            fontweight="bold" if is_act else "normal",
            fontfamily=FONT_SANS,
            color=col,
            zorder=5,
        )
        cursor_x += seg_w + 8.0


def draw_matrix_grid(
    ax: plt.Axes,
    x0: float,
    y0: float,
    cell: float,
    mat: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    is_diagonal_mode: bool = False,
) -> None:
    """Draw a crisp 4x4 numeric heatmap grid with exact cell annotations."""
    n = 4
    gap = 4.0
    for c in range(n):
        cx = x0 + c * (cell + gap) + cell / 2.0
        ax.text(cx, y0 + n * (cell + gap) + 12.0, col_labels[c], ha="center", va="center",
                fontsize=10.0, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    for r in range(n):
        ry = y0 + (n - 1 - r) * (cell + gap) + cell / 2.0
        ax.text(x0 - 12.0, ry, row_labels[r], ha="right", va="center",
                fontsize=10.0, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)

    for r in range(n):
        for c in range(n):
            val = float(mat[r, c])
            cx = x0 + c * (cell + gap)
            cy = y0 + (n - 1 - r) * (cell + gap)

            if is_diagonal_mode:
                if r == c:
                    if abs(val) < 1e-9:
                        bg, ed, fg = C_AMBER_BG, C_AMBER, C_AMBER_DARK
                    elif abs(val + 5.0) < 1e-9:
                        bg, ed, fg = C_BLUE_BG, C_BLUE, C_BLUE_DARK
                    else:
                        bg, ed, fg = C_PURPLE_BG, C_PURPLE, C_PURPLE
                    lw = 2.0
                else:
                    bg, ed, fg = "#FFFFFF", C_BORDER_SOFT, "#94A3B8"
                    lw = 1.0
            else:
                if r == c:
                    bg, ed, fg = "#DBEAFE", C_BLUE, C_NAVY
                    lw = 1.8
                elif abs(val) > 1e-9:
                    bg, ed, fg = C_AMBER_BG, C_AMBER, C_AMBER_DARK
                    lw = 1.8
                else:
                    bg, ed, fg = "#FFFFFF", C_BORDER_SOFT, "#94A3B8"
                    lw = 1.0

            is_periodic_corner = (not is_diagonal_mode) and ((r == 0 and c == 3) or (r == 3 and c == 0))
            ls = "--" if is_periodic_corner else "-"
            patch = FancyBboxPatch(
                (cx, cy),
                cell,
                cell,
                boxstyle="round,pad=0,rounding_size=7",
                facecolor=bg,
                edgecolor=ed,
                linewidth=lw,
                linestyle=ls,
                zorder=3,
            )
            ax.add_patch(patch)

            if abs(val) < 1e-9:
                txt = "0.0" if (is_diagonal_mode and r == c) else "0"
            else:
                txt = f"{val:+.1f}" if (not is_diagonal_mode and val > 0) else f"{val:.1f}"
            ax.text(
                cx + cell / 2.0,
                cy + cell / 2.0,
                txt,
                ha="center",
                va="center",
                fontsize=12.0 if (r == c or abs(val) > 1e-9) else 10.5,
                fontweight="bold" if (r == c or abs(val) > 1e-9) else "normal",
                fontfamily=FONT_MONO,
                color=fg,
                zorder=4,
            )


def draw_circuit_block(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    in_label: str,
    gate_label: str,
    gate_sub: str,
    out_label: str,
    gate_bg: str,
    gate_fg: str,
    gate_edge: str,
    in_color: str = C_NAVY,
    out_color: str = C_NAVY,
) -> None:
    """Draw a clean 2-qubit IBM Quantum circuit transformation diagram."""
    y_q0 = y + h * 0.66
    y_q1 = y + h * 0.34
    wire_x0 = x + 64.0
    wire_x1 = x + w - 64.0

    ax.text(x + 16.0, y_q0, "q₀:", ha="left", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.text(x + 16.0, y_q1, "q₁:", ha="left", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)

    ax.plot([wire_x0, wire_x1], [y_q0, y_q0], color=C_NAVY, lw=2.0, zorder=2)
    ax.plot([wire_x0, wire_x1], [y_q1, y_q1], color=C_NAVY, lw=2.0, zorder=2)

    draw_pill(ax, wire_x0 + 38.0, (y_q0 + y_q1) / 2.0, in_label, bg="#FFFFFF", fg=in_color, edge=in_color, fontsize=10.5, pad_x=12.0, h=32.0, zorder=4)

    gx = x + w * 0.36
    gw = w * 0.28
    gy = y_q1 - 24.0
    gh = (y_q0 - y_q1) + 48.0
    draw_card(ax, gx, gy, gw, gh, facecolor=gate_bg, edgecolor=gate_edge, lw=2.2, radius=10.0, zorder=5)
    ax.text(gx + gw / 2.0, (y_q0 + y_q1) / 2.0 + 10.0, gate_label, ha="center", va="center",
            fontsize=13.5, fontweight="bold", fontfamily=FONT_SANS, color=gate_fg, zorder=6)
    ax.text(gx + gw / 2.0, (y_q0 + y_q1) / 2.0 - 13.0, gate_sub, ha="center", va="center",
            fontsize=9.2, fontfamily=FONT_MONO, color=C_SLATE, zorder=6)

    draw_pill(ax, wire_x1 - 38.0, (y_q0 + y_q1) / 2.0, out_label, bg="#FFFFFF", fg=out_color, edge=out_color, fontsize=10.5, pad_x=12.0, h=32.0, zorder=4)


def draw_bar_chart(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    values: Sequence[float],
    labels: Sequence[str],
    colors: Sequence[str],
    y_max: float,
    title: str,
    title_fontsize: float = 10.2,
    ghost_values: Sequence[float] | None = None,
) -> None:
    """Draw a clean vector bar chart inside pixel box (x, y, w, h)."""
    ax.text(x + w / 2.0, y + h - 10.0, title, ha="center", va="center",
            fontsize=title_fontsize, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    base_y = y + 32.0
    plot_h = h - 62.0
    ax.plot([x + 16.0, x + w - 14.0], [base_y, base_y], color=C_SLATE, lw=1.3, zorder=3)

    n = len(values)
    slot = (w - 40.0) / n
    bar_w = min(46.0, slot * 0.58)
    for i, val in enumerate(values):
        bx = x + 20.0 + i * slot + (slot - bar_w) / 2.0
        if ghost_values is not None:
            gh = max(2.0, (ghost_values[i] / y_max) * plot_h)
            ax.add_patch(
                FancyBboxPatch(
                    (bx, base_y),
                    bar_w,
                    gh,
                    boxstyle="round,pad=0,rounding_size=4",
                    facecolor="none",
                    edgecolor=C_MUTED,
                    linewidth=1.3,
                    linestyle="--",
                    zorder=3,
                )
            )
        bh = max(2.0, (val / y_max) * plot_h)
        ax.add_patch(
            FancyBboxPatch(
                (bx, base_y),
                bar_w,
                bh,
                boxstyle="round,pad=0,rounding_size=5",
                facecolor=colors[i],
                edgecolor="none",
                alpha=0.92,
                zorder=4,
            )
        )
        ax.text(
            bx + bar_w / 2.0, base_y + bh + 9.0, f"{val:.2f}",
            ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=6,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.6),
        )
        ax.text(bx + bar_w / 2.0, base_y - 14.0, labels[i], ha="center", va="center",
                fontsize=9.4, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)


# ==============================================================================
# GIF 1: 6-FRAME STEP-BY-STEP DIAGONALIZATION (diagonalizacion_paso_a_paso_ibm.gif)
# ==============================================================================

def frame_step0() -> Image.Image:
    """Frame 1: Paso 0 - Matriz acoplada L_4 (Base física)."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 0,
        "Paso 0: Matriz acoplada L₄ (Base física)",
        "En el espacio físico (x₀..x₃), el Laplaciano acopla nodos vecinos con α/Δx² = 2.5.",
        "PASO 0", C_AMBER_BG, C_AMBER_DARK,
    )

    # Left Card: Heatmap of L_4
    draw_card(ax, 24.0, 48.0, 456.0, 390.0)
    ax.text(252.0, 416.0, "Operador Discreto L₄ (Periódico, α/Δx² = 2.5)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_matrix_grid(ax, 128.0, 128.0, 55.0, L_PER, ["x₀", "x₁", "x₂", "x₃"], ["x₀", "x₁", "x₂", "x₃"], is_diagonal_mode=False)

    draw_pill(ax, 144.0, 86.0, "Diagonal: -5.0", bg="#DBEAFE", fg=C_BLUE_DARK, edge=C_BLUE, fontsize=8.8, pad_x=10.0, h=22.0)
    draw_pill(ax, 342.0, 86.0, "Vecinos: +2.5", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.8, pad_x=10.0, h=22.0)
    ax.text(252.0, 60.0, "Esquinas punteadas: acoplamiento periódico x₀ ↔ x₃",
            ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    # Right Card: Initial temperature profile + Periodic vs Dirichlet eigenvalues
    draw_card(ax, 496.0, 48.0, 480.0, 390.0)
    draw_bar_chart(
        ax, 512.0, 226.0, 448.0, 200.0,
        U0, ["x₀", "x₁", "x₂", "x₃"],
        [C_BLUE, C_BLUE, C_BLUE, C_BLUE],
        y_max=1.18,
        title="Perfil inicial |u₀⟩ = [1.00, 0.30, 0.00, 0.30]ᵀ",
        title_fontsize=10.6,
    )

    draw_card(ax, 514.0, 62.0, 444.0, 152.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(736.0, 196.0, "Espectro exacto de L₄ (α/Δx² = 2.5)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    ax.text(528.0, 168.0, "Periódica (QFT):", ha="left", va="center", fontsize=9.0, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
    ax.text(642.0, 168.0, "λ_k = -10 sin²(πk/4) = {0, -5, -10, -5}",
            ha="left", va="center", fontsize=8.3, fontfamily=FONT_MONO, color=C_NAVY)

    ax.text(528.0, 140.0, "Dirichlet (DST):", ha="left", va="center", fontsize=9.0, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    ax.text(642.0, 140.0, "λ_m ≈ {-0.96, -3.45, -6.55, -9.05}",
            ha="left", va="center", fontsize=8.3, fontfamily=FONT_MONO, color=C_NAVY)

    ax.text(736.0, 96.0, "Problema: las entradas fuera de diagonal (+2.5)\nimpiden evaluar f(L) entrada por entrada.",
            ha="center", va="center", fontsize=9.0, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)

    draw_sandwich_footer(ax, active_part=0)
    return fig_to_pil(fig)


def frame_step1() -> Image.Image:
    """Frame 2: Paso 1 - Cambio a Base Propia V† (o QFT)."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 1,
        "Paso 1: Cambio a Base Propia V† (o QFT)",
        "Proyectamos |u₀⟩ sobre los autovectores ortogonales v_k para obtener modos c_k.",
        "PASO 1", C_PURPLE_BG, C_PURPLE,
    )

    draw_card(ax, 24.0, 48.0, 506.0, 390.0)
    ax.text(277.0, 414.0, "Transformación unitaria a la base modal",
            ha="center", va="center", fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 42.0, 200.0, 470.0, 188.0, facecolor="#FFFFFF", edgecolor=C_PURPLE, lw=1.4, radius=10.0)
    draw_circuit_block(
        ax, 42.0, 200.0, 470.0, 188.0,
        in_label="|u₀⟩", gate_label="V† / QFT", gate_sub="Cambio de base", out_label="|c⟩",
        gate_bg=C_PURPLE_BG, gate_fg=C_PURPLE, gate_edge=C_PURPLE,
        in_color=C_BLUE_DARK, out_color=C_PURPLE,
    )

    draw_card(ax, 42.0, 64.0, 470.0, 120.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(277.0, 164.0, "Proyección modal (Producto interno)", ha="center", va="center",
            fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(277.0, 134.0, "c_k = ⟨v_k | u₀⟩ = ½ Σ_{j=0}^{3} u₀(x_j) · exp(-i 2π k j / 4)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)
    ax.text(277.0, 92.0, "En caso periódico, V† coincide exactamente con la QFT\nde 2 qubits (solo requiere O(n²) compuertas).",
            ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    draw_card(ax, 546.0, 48.0, 430.0, 390.0)
    draw_bar_chart(
        ax, 560.0, 154.0, 402.0, 264.0,
        C0, ["k=0\n(DC)", "k=1\n(Suave)", "k=2\n(Osc.)", "k=3\n(Suave)"],
        [C_AMBER, C_BLUE, C_PURPLE, C_BLUE],
        y_max=1.0,
        title="Amplitudes espectrales c_k = ⟨v_k|u₀⟩",
        title_fontsize=10.6,
    )
    draw_card(ax, 564.0, 64.0, 394.0, 74.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(761.0, 114.0, "Conservación de norma (Parseval):", ha="center", va="center",
            fontsize=9.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(761.0, 86.0, "Σ|u₀|² = 1.18  =  0.8² + 0.5² + 0.2² + 0.5² = Σ|c_k|²",
            ha="center", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_EMERALD_DARK)

    draw_sandwich_footer(ax, active_part=1)
    return fig_to_pil(fig)


def frame_step2() -> Image.Image:
    """Frame 3: Paso 2 - Matriz Diagonal Λ = V† L V."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 2,
        "Paso 2: Matriz Diagonal Λ = V† L V",
        "En la base propia, todas las interacciones fuera de la diagonal se anulan exactamente.",
        "PASO 2", C_BLUE_BG, C_BLUE_DARK,
    )

    draw_card(ax, 24.0, 48.0, 456.0, 390.0)
    ax.text(252.0, 416.0, "Operador Diagonal Λ = diag(λ₀, λ₁, λ₂, λ₃)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_matrix_grid(ax, 128.0, 128.0, 55.0, np.diag(LAMBDA_PER), ["k=0", "k=1", "k=2", "k=3"], ["k=0", "k=1", "k=2", "k=3"], is_diagonal_mode=True)

    draw_pill(ax, 252.0, 78.0, "12 ceros fuera de diagonal → Modos desacoplados",
              bg=C_EMERALD_BG, fg=C_EMERALD_DARK, edge=C_EMERALD, fontsize=9.0, pad_x=14.0, h=26.0)

    draw_card(ax, 496.0, 48.0, 480.0, 390.0)
    ax.text(736.0, 414.0, "Comparación de autovalores: Periódico vs Dirichlet",
            ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    def lam_to_x(lam: float) -> float:
        return 548.0 + ((lam + 11.0) / 11.5) * 398.0

    y_per = 326.0
    ax.text(520.0, y_per + 34.0, "Periódica (L_per, base QFT)", ha="left", va="center",
            fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
    ax.plot([540.0, 956.0], [y_per, y_per], color=C_BORDER, lw=2.0, zorder=2)
    for val, lbl in ((0.0, "λ₀=0"), (-5.0, "λ₁,₃=-5"), (-10.0, "λ₂=-10")):
        px = lam_to_x(val)
        ax.scatter([px], [y_per], s=110, color=C_BLUE, edgecolors="#FFFFFF", linewidth=1.5, zorder=5)
        ax.text(px, y_per - 22.0, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    y_dir = 218.0
    ax.text(520.0, y_dir + 34.0, "Dirichlet (L_dir, fronteras fijas u=0)", ha="left", va="center",
            fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    ax.plot([540.0, 956.0], [y_dir, y_dir], color=C_BORDER, lw=2.0, zorder=2)
    for idx, val in enumerate(LAMBDA_DIR, start=1):
        px = lam_to_x(val)
        ax.scatter([px], [y_dir], s=95, color=C_EMERALD, edgecolors="#FFFFFF", linewidth=1.5, zorder=5)
        ax.text(px, y_dir - 22.0, f"{val:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
        ax.text(px, y_dir + 15.0, f"m={idx}", ha="center", va="center", fontsize=8.0, fontfamily=FONT_MONO, color=C_SLATE)

    draw_card(ax, 516.0, 64.0, 440.0, 102.0, facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.4, radius=10.0)
    ax.text(736.0, 142.0, "Resultado clave de la diagonalización", ha="center", va="center",
            fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
    ax.text(736.0, 114.0, "du/dt = L u   →   dc_k / dt = λ_k c_k  (4 EDOs escalares)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(736.0, 84.0, "Cada modo evoluciona solo, sin consultar a los demás modos.",
            ha="center", va="center", fontsize=9.1, fontfamily=FONT_SANS, color=C_SLATE)

    draw_sandwich_footer(ax, active_part=2)
    return fig_to_pil(fig)


def frame_step3() -> Image.Image:
    """Frame 4: Paso 3 - Evolución Escalar Independiente f(Λ)."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 3,
        "Paso 3: Evolución Escalar Independiente f(Λ)",
        "Aplicar f(L) se reduce a evaluar la función escalar f(λ_k) en 4 canales paralelos.",
        "PASO 3", C_BLUE_BG, C_BLUE_DARK,
    )

    draw_card(ax, 24.0, 48.0, 536.0, 390.0)
    ax.text(292.0, 416.0, "4 canales escalares desacoplados (sin cruces)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    channel_specs = [
        ("k=0", "c₀ = 0.80", "λ₀ = 0.0", "f(λ₀)", C_AMBER, C_AMBER_BG, C_AMBER_DARK, "Modo equilibrio"),
        ("k=1", "c₁ = 0.50", "λ₁ = -5.0", "f(λ₁)", C_BLUE, C_BLUE_BG, C_BLUE_DARK, "Onda lenta"),
        ("k=2", "c₂ = 0.20", "λ₂ = -10.0", "f(λ₂)", C_PURPLE, C_PURPLE_BG, C_PURPLE, "Oscilación rápida"),
        ("k=3", "c₃ = 0.50", "λ₃ = -5.0", "f(λ₃)", C_BLUE, C_BLUE_BG, C_BLUE_DARK, "Onda lenta"),
    ]
    for i, (k_lbl, c_lbl, l_lbl, f_lbl, col, bg, dark, desc) in enumerate(channel_specs):
        cy = 344.0 - i * 80.0
        ax.plot([132.0, 398.0], [cy, cy], color=col, lw=2.4, zorder=2)
        draw_pill(ax, 84.0, cy, c_lbl, bg="#FFFFFF", fg=C_NAVY, edge=col, fontsize=9.2, pad_x=10.0, h=28.0, zorder=4)

        draw_card(ax, 206.0, cy - 22.0, 138.0, 44.0, facecolor=bg, edgecolor=col, lw=1.8, radius=8.0, zorder=5)
        ax.text(275.0, cy + 7.0, f_lbl, ha="center", va="center", fontsize=10.8, fontweight="bold", fontfamily=FONT_MONO, color=dark, zorder=6)
        ax.text(275.0, cy - 11.0, l_lbl, ha="center", va="center", fontsize=8.5, fontfamily=FONT_MONO, color=C_SLATE, zorder=6)

        draw_arrow(ax, 346.0, cy, 394.0, cy, color=col, lw=2.2, zorder=4)
        draw_pill(ax, 472.0, cy, f"{k_lbl}: {desc}", bg="#FFFFFF", fg=dark, edge=C_BORDER, fontsize=8.4, pad_x=10.0, h=26.0, zorder=4, bold=False)

    ax.text(292.0, 64.0, "Sin acoplamiento entre filas → D(Λ) diagonal en circuito cuántico.",
            ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

    draw_card(ax, 576.0, 48.0, 400.0, 390.0)
    ax.text(776.0, 416.0, "Tres usos de f(Λ) según la EDP",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    regimes = [
        ("1. Schrödinger (Unitario)", "f(λ_k) = exp(i λ_k t)",
         "Rotación pura de fase en compuertas R_Z / D(Λ).\nPreserva |c_k(t)| = |c_k(0)| (sin pérdida).",
         C_BLUE, C_BLUE_BG, C_BLUE_DARK),
        ("2. Difusión / Calor (Disipativo)", "f(λ_k) = exp(λ_k t)",
         "Decaimiento exponencial real (λ_k ≤ 0).\nAltas frecuencias (λ₂=-10) se apagan primero.",
         C_EMERALD, C_EMERALD_BG, C_EMERALD_DARK),
        ("3. Solver Lineal HHL (A u = b)", "f(λ_k) = λ_k⁻¹  (λ_k ≠ 0)",
         "Invierte cada autovalor en la base propia.\nResuelve Laplace/Poisson estacionario.",
         C_AMBER, C_AMBER_BG, C_AMBER_DARK),
    ]
    for i, (r_title, r_eq, r_desc, col, bg, dark) in enumerate(regimes):
        ry = 290.0 - i * 114.0
        draw_card(ax, 594.0, ry, 364.0, 98.0, facecolor=bg, edgecolor=col, lw=1.6, radius=10.0)
        ax.text(610.0, ry + 78.0, r_title, ha="left", va="center", fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=dark)
        ax.text(610.0, ry + 54.0, r_eq, ha="left", va="center", fontsize=10.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
        ax.text(610.0, ry + 23.0, r_desc, ha="left", va="center", fontsize=8.5, fontfamily=FONT_SANS, color=C_SLATE)

    draw_sandwich_footer(ax, active_part=3)
    return fig_to_pil(fig)


def frame_step4() -> Image.Image:
    """Frame 5: Paso 4 - Regreso a Base Física V (o QFT†)."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 4,
        "Paso 4: Regreso a Base Física V (o QFT†)",
        "La transformada inversa recompone los modos evolucionados en la temperatura |u(t)⟩.",
        "PASO 4", C_EMERALD_BG, C_EMERALD_DARK,
    )

    draw_card(ax, 24.0, 48.0, 506.0, 390.0)
    ax.text(277.0, 414.0, "Reconstrucción al espacio físico",
            ha="center", va="center", fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 42.0, 200.0, 470.0, 188.0, facecolor="#FFFFFF", edgecolor=C_EMERALD, lw=1.4, radius=10.0)
    draw_circuit_block(
        ax, 42.0, 200.0, 470.0, 188.0,
        in_label="|c(t)⟩", gate_label="V / QFT†", gate_sub="Inversa unitaria", out_label="|u(t)⟩",
        gate_bg=C_EMERALD_BG, gate_fg=C_EMERALD_DARK, gate_edge=C_EMERALD,
        in_color=C_BLUE_DARK, out_color=C_EMERALD_DARK,
    )

    draw_card(ax, 42.0, 64.0, 470.0, 120.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(277.0, 164.0, "Superposición modal reconstruida (t = 0.20)", ha="center", va="center",
            fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(277.0, 134.0, "u(x_j, t) = Σ_{k=0}^{3} c_k · exp(λ_k t) · v_k(x_j)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
    ax.text(277.0, 92.0, "El modo k=0 (λ₀=0) fija el equilibrio promedio ū = 0.40\nal que convergen todos los nodos.",
            ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    t_eval = 0.20
    c_t = C0 * np.exp(LAMBDA_PER * t_eval)
    u_t = np.real_if_close(QFT_MAT @ c_t).astype(float)

    draw_card(ax, 546.0, 48.0, 430.0, 390.0)
    draw_bar_chart(
        ax, 560.0, 154.0, 402.0, 264.0,
        u_t, ["x₀", "x₁", "x₂", "x₃"],
        [C_EMERALD, C_EMERALD, C_EMERALD, C_EMERALD],
        y_max=1.18,
        title="Temperatura: |u₀⟩ (punteado) → |u(0.20)⟩",
        title_fontsize=10.4,
        ghost_values=U0,
    )
    base_y = 154.0 + 32.0
    plot_h = 264.0 - 62.0
    eq_y = base_y + (0.40 / 1.18) * plot_h
    ax.plot([578.0, 948.0], [eq_y, eq_y], color=C_AMBER_DARK, lw=1.6, ls=":", zorder=5)
    # Place equilibrium tag cleanly above x2 (the lowest bar, 0.23) so zero overlap!
    ax.text(808.0, eq_y + 11.0, "ū = 0.40", ha="center", va="center",
            fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_AMBER_DARK, zorder=7,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=1.0))

    draw_card(ax, 564.0, 64.0, 394.0, 74.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(761.0, 114.0, "Difusión térmica exacta observada:", ha="center", va="center",
            fontsize=9.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(761.0, 86.0, "u(0.20) = [0.60, 0.39, 0.23, 0.39]ᵀ  (media = 0.40)",
            ha="center", va="center", fontsize=8.8, fontfamily=FONT_MONO, color=C_EMERALD_DARK)

    draw_sandwich_footer(ax, active_part=4)
    return fig_to_pil(fig)


def frame_step5() -> Image.Image:
    """Frame 6: Resumen IBM Quantum - El Sándwich Espectral."""
    fig, ax = new_canvas()
    draw_step_header(
        ax, 5,
        "Resumen IBM Quantum: El Sándwich Espectral",
        "Equivalencia 1-a-1 entre Álgebra Lineal clásica y Circuito Cuántico en Qiskit.",
        "RESUMEN", C_NAVY, C_NAVY, pill_text_fg="#FFFFFF",
    )

    draw_card(ax, 24.0, 250.0, 952.0, 188.0, facecolor=C_CARD, edgecolor=C_BORDER)
    ax.text(46.0, 414.0, "1. Álgebra Lineal Clásica:   u(t)  =  V · f(Λ) · V† · u₀",
            ha="left", va="center", fontsize=12.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Shifted slightly right so q0/q1 labels on bottom card have ample breathing room
    boxes_x = [88.0, 266.0, 444.0, 622.0, 800.0]
    boxes_w = [132.0, 134.0, 134.0, 134.0, 132.0]
    cls_items = [
        ("u₀", "Vector físico", "#FFFFFF", C_NAVY, C_BORDER),
        ("V†", "A base propia", C_PURPLE_BG, C_PURPLE, C_PURPLE),
        ("f(Λ)", "Escalar diagonal", C_BLUE_BG, C_BLUE_DARK, C_BLUE),
        ("V", "A base física", C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD),
        ("u(t)", "Solución final", "#FFFFFF", C_EMERALD_DARK, C_EMERALD),
    ]
    for i, ((t_main, t_sub, bg, fg, ed), bx, bw) in enumerate(zip(cls_items, boxes_x, boxes_w)):
        draw_card(ax, bx, 282.0, bw, 94.0, facecolor=bg, edgecolor=ed, lw=1.8, radius=10.0, zorder=4)
        ax.text(bx + bw / 2.0, 340.0, t_main, ha="center", va="center", fontsize=14.0, fontweight="bold", fontfamily=FONT_MONO, color=fg, zorder=5)
        ax.text(bx + bw / 2.0, 306.0, t_sub, ha="center", va="center", fontsize=9.2, fontfamily=FONT_SANS, color=C_SLATE, zorder=5)
        if i < 4:
            draw_arrow(ax, bx + bw + 4.0, 329.0, boxes_x[i + 1] - 4.0, 329.0, color=C_SLATE, lw=2.0, zorder=4)

    for idx in (1, 2, 3):
        cx = boxes_x[idx] + boxes_w[idx] / 2.0
        ax.plot([cx, cx], [234.0, 280.0], color=C_MUTED, lw=1.5, ls="--", zorder=2)

    draw_card(ax, 24.0, 48.0, 952.0, 188.0, facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.6)
    ax.text(46.0, 212.0, "2. Circuito Cuántico (Qiskit):   |u₀⟩ ─[ V† / QFT ]─[ D(Λ) ]─[ V / QFT† ]─ |u(t)⟩",
            ha="left", va="center", fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)

    yq0, yq1 = 152.0, 102.0
    ax.text(44.0, yq0, "q₀:", ha="left", va="center", fontsize=10.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.text(44.0, yq1, "q₁:", ha="left", va="center", fontsize=10.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.plot([76.0, 950.0], [yq0, yq0], color=C_NAVY, lw=2.0, zorder=2)
    ax.plot([76.0, 950.0], [yq1, yq1], color=C_NAVY, lw=2.0, zorder=2)

    q_items = [
        ("|u₀⟩", "Estado inicial", "#FFFFFF", C_NAVY, C_NAVY),
        ("V† / QFT", "QFTGate()", C_PURPLE_BG, C_PURPLE, C_PURPLE),
        ("D(Λ)", "DiagonalGate", C_BLUE_BG, C_BLUE_DARK, C_BLUE),
        ("V / QFT†", "QFTGate().inv", C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD),
        ("|u(t)⟩", "Estado final", C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD),
    ]
    for (q_main, q_sub, bg, fg, ed), bx, bw in zip(q_items, boxes_x, boxes_w):
        draw_card(ax, bx, 80.0, bw, 94.0, facecolor=bg, edgecolor=ed, lw=2.0, radius=10.0, zorder=5)
        ax.text(bx + bw / 2.0, 138.0, q_main, ha="center", va="center", fontsize=12.0, fontweight="bold", fontfamily=FONT_MONO, color=fg, zorder=6)
        ax.text(bx + bw / 2.0, 104.0, q_sub, ha="center", va="center", fontsize=8.8, fontfamily=FONT_MONO, color=C_SLATE, zorder=6)

    draw_sandwich_footer(ax, active_part=5)
    return fig_to_pil(fig)


def build_step_by_step_gif(out_path: Path) -> None:
    """Generate the 6-frame step-by-step spectral diagonalization GIF."""
    frames = [
        frame_step0(),
        frame_step1(),
        frame_step2(),
        frame_step3(),
        frame_step4(),
        frame_step5(),
    ]
    save_gif(frames, out_path, duration_ms=2200)


# ==============================================================================
# GIF 2: 10-FRAME QFT REAL-TIME EVOLUTION (diagonalizacion_qft_espectro_ibm.gif)
# ==============================================================================

def frame_qft_evolution(step: int, n_steps: int = 10) -> Image.Image:
    """Render one frame of the 10-step periodic 1D Heat + QFT evolution."""
    fig, ax = new_canvas()
    t = step * 0.05  # t_0=0.00 .. t_9=0.45

    # Header bar
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=C_BLUE, edgecolor="none", zorder=10))
    draw_pill(ax, 88.0, 492.0, "QFT ESPECTRAL", bg=C_PURPLE_BG, fg=C_PURPLE, edge=C_PURPLE, fontsize=8.6, pad_x=15.0, h=23.0)
    ax.text(168.0, 492.0, "Evolución Sincronizada Calor 1D Periódico (N = 4 nodos)",
            ha="left", va="center", fontsize=13.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_pill(ax, 896.0, 492.0, f"t_{step} = {t:.2f} ({step + 1}/{n_steps})",
              bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=9.2, pad_x=12.0, h=24.0)

    ax.text(24.0, 464.0, "Circuito cuántico QFT · Fases unitarias exp(i λ_k t) · Decaimiento modal |c_k(t)| · Difusión u(x, t)",
            ha="left", va="center", fontsize=9.4, fontfamily=FONT_SANS, color=C_SLATE)
    bar_x0, bar_w = 748.0, 228.0
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), bar_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.0, zorder=2))
    fill_w = max(14.0, bar_w * ((step + 1) / n_steps))
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), fill_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_BLUE, edgecolor="none", zorder=3))
    ax.plot([24.0, 976.0], [449.0, 449.0], color=C_BORDER_SOFT, lw=1.2)

    # ------------------------------------------------------------------
    # LEFT PANEL (x=20..326, y=20..440): 2-Qubit IBM Quantum Circuit
    # ------------------------------------------------------------------
    draw_card(ax, 20.0, 20.0, 306.0, 420.0)
    ax.text(173.0, 418.0, "1. Circuito Cuántico (2 Qubits)", ha="center", va="center",
            fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 34.0, 208.0, 278.0, 192.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    yq0, yq1 = 336.0, 274.0
    ax.text(44.0, yq0, "q₀", ha="left", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.text(44.0, yq1, "q₁", ha="left", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.plot([68.0, 298.0], [yq0, yq0], color=C_NAVY, lw=1.8, zorder=2)
    ax.plot([68.0, 298.0], [yq1, yq1], color=C_NAVY, lw=1.8, zorder=2)

    draw_pill(ax, 74.0, 232.0, "|u₀⟩", bg=C_CARD_ALT, fg=C_NAVY, edge=C_BORDER, fontsize=8.8, pad_x=8.0, h=22.0)
    draw_pill(ax, 266.0, 232.0, f"|u(t_{step})⟩", bg=C_EMERALD_BG, fg=C_EMERALD_DARK, edge=C_EMERALD, fontsize=8.4, pad_x=10.0, h=22.0)

    gates = [
        (82.0, 52.0, "QFT", "V†", C_PURPLE_BG, C_PURPLE, C_PURPLE, step == 0),
        (146.0, 62.0, f"D(t_{step})", "e^{iΛt}", C_BLUE_BG, C_BLUE_DARK, C_BLUE, True),
        (220.0, 52.0, "QFT†", "V", C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD, step == n_steps - 1),
    ]
    for gx, gw, g_lbl, g_sub, bg, fg, ed, is_active in gates:
        draw_card(
            ax, gx, yq1 - 18.0, gw, (yq0 - yq1) + 36.0,
            facecolor=bg, edgecolor=ed, lw=2.4 if is_active else 1.5, radius=8.0, zorder=5,
        )
        ax.text(gx + gw / 2.0, (yq0 + yq1) / 2.0 + 9.0, g_lbl, ha="center", va="center",
                fontsize=10.5, fontweight="bold", fontfamily=FONT_MONO, color=fg, zorder=6)
        ax.text(gx + gw / 2.0, (yq0 + yq1) / 2.0 - 11.0, g_sub, ha="center", va="center",
                fontsize=8.3, fontfamily=FONT_MONO, color=C_SLATE, zorder=6)

    stage_names = ["1. QFT", "2. D(t_k)", "3. QFT†"]
    for s_idx, s_lbl in enumerate(stage_names):
        sx = 44.0 + s_idx * 88.0
        active_s = (s_idx == 0 and step == 0) or (s_idx == 1 and 0 < step < n_steps - 1) or (s_idx == 2 and step == n_steps - 1)
        s_bg = C_BLUE if (active_s and s_idx == 1) else (C_PURPLE if (active_s and s_idx == 0) else (C_EMERALD if active_s else C_CARD_ALT))
        s_fg = "#FFFFFF" if active_s else C_MUTED
        patch = FancyBboxPatch((sx, 174.0), 82.0, 22.0, boxstyle="round,pad=0,rounding_size=6",
                               facecolor=s_bg, edgecolor=C_BORDER_SOFT, lw=1.0, zorder=4)
        ax.add_patch(patch)
        ax.text(sx + 41.0, 185.0, s_lbl, ha="center", va="center", fontsize=8.4,
                fontweight="bold" if active_s else "normal", fontfamily=FONT_SANS, color=s_fg, zorder=5)

    draw_card(ax, 34.0, 34.0, 278.0, 126.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(173.0, 140.0, "Sándwich Espectral QFT", ha="center", va="center",
            fontsize=10.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(173.0, 114.0, "|u(t)⟩ = QFT† · D(t) · QFT |u₀⟩", ha="center", va="center",
            fontsize=9.0, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)
    ax.text(173.0, 84.0, "θ_k = λ_k·t  |  |c_k(t)| = |c_k| e^{λ_k t}",
            ha="center", va="center", fontsize=8.3, fontfamily=FONT_SANS, color=C_SLATE)
    ax.text(173.0, 54.0, f"Modo k=0 (λ₀=0) invariante: c₀ = {C0[0]:.2f}",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)

    # ------------------------------------------------------------------
    # CENTER PANEL (x=340..660, y=20..440): Unit Circle + Decay Bars
    # ------------------------------------------------------------------
    draw_card(ax, 340.0, 20.0, 320.0, 420.0)
    ax.text(500.0, 418.0, "2. Fases e^{iλ_k t} y Modos |c_k(t)|", ha="center", va="center",
            fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 354.0, 198.0, 292.0, 202.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    cx_uc, cy_uc, r_uc = 452.0, 296.0, 70.0
    ax.add_patch(Circle((cx_uc, cy_uc), r_uc, facecolor=C_CARD, edgecolor=C_BORDER, lw=1.5, zorder=2))
    ax.plot([cx_uc - r_uc - 10, cx_uc + r_uc + 10], [cy_uc, cy_uc], color=C_BORDER, lw=1.0, ls="--", zorder=2)
    ax.plot([cx_uc, cx_uc], [cy_uc - r_uc - 10, cy_uc + r_uc + 10], color=C_BORDER, lw=1.0, ls="--", zorder=2)
    ax.text(cx_uc + r_uc + 13, cy_uc, "Re", ha="left", va="center", fontsize=8.0, fontfamily=FONT_MONO, color=C_MUTED)
    ax.text(cx_uc, cy_uc + r_uc + 12, "Im", ha="center", va="bottom", fontsize=8.0, fontfamily=FONT_MONO, color=C_MUTED)

    phasors = [
        (0, 0.0, C_AMBER, "k=0 (0)"),
        (1, -5.0, C_BLUE, "k=1,3 (-5t)"),
        (2, -10.0, C_PURPLE, "k=2 (-10t)"),
    ]
    for mode_idx, lam, col, _ in phasors:
        angle = lam * t
        px = cx_uc + r_uc * np.cos(angle)
        py = cy_uc + r_uc * np.sin(angle)
        if abs(angle) > 0.05:
            theta1_deg = np.degrees(angle)
            ax.add_patch(Wedge((cx_uc, cy_uc), r_uc * (0.35 + 0.14 * mode_idx), theta1_deg, 0.0,
                               width=2.0, facecolor=col, edgecolor="none", alpha=0.35, zorder=3))
        ax.plot([cx_uc, px], [cy_uc, py], color=col, lw=2.3, zorder=4)
        ax.scatter([px], [py], s=70, color=col, edgecolors="#FFFFFF", linewidth=1.3, zorder=5)

    ax.text(596.0, 378.0, "Rotación unitaria", ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    for idx, (mode_idx, lam, col, leg_txt) in enumerate(phasors):
        ly = 348.0 - idx * 38.0
        deg_val = (np.degrees(lam * t)) % 360.0
        if deg_val > 180.0:
            deg_val -= 360.0
        ax.scatter([556.0], [ly + 6.0], s=46, color=col, zorder=5)
        ax.text(566.0, ly + 6.0, leg_txt, ha="left", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
        ax.text(566.0, ly - 9.0, f"θ = {deg_val:+.0f}°", ha="left", va="center", fontsize=7.8, fontfamily=FONT_MONO, color=col)

    c_t = C0 * np.exp(LAMBDA_PER * t)
    draw_card(ax, 354.0, 34.0, 292.0, 152.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    draw_bar_chart(
        ax, 358.0, 36.0, 284.0, 146.0,
        c_t, ["k=0", "k=1", "k=2", "k=3"],
        [C_AMBER, C_BLUE, C_PURPLE, C_BLUE],
        y_max=1.0,
        title="Decaimiento |c_k(t)| = |c_k(0)| e^{λ_k t}",
        title_fontsize=9.2,
        ghost_values=C0,
    )

    # ------------------------------------------------------------------
    # RIGHT PANEL (x=674..980, y=20..440): Spatial Temperature Curve u(x,t)
    # ------------------------------------------------------------------
    draw_card(ax, 674.0, 20.0, 306.0, 420.0)
    ax.text(827.0, 418.0, "3. Temperatura Espacial u(x, t)", ha="center", va="center",
            fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 688.0, 86.0, 278.0, 314.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

    px0, px1 = 724.0, 944.0
    py0, py1 = 130.0, 356.0
    u_max = 1.15

    def u_to_py(uval: float) -> float:
        return py0 + (uval / u_max) * (py1 - py0)

    xs_px = np.linspace(px0, px1, 4)

    for ytick in (0.0, 0.4, 0.8, 1.0):
        gy = u_to_py(ytick)
        ax.plot([px0 - 8.0, px1 + 8.0], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(px0 - 12.0, gy, f"{ytick:.1f}", ha="right", va="center", fontsize=8.3, fontfamily=FONT_MONO, color=C_MUTED)

    # Top legend inside right plot so it NEVER touches data labels
    ax.plot([806.0, 832.0], [382.0, 382.0], color=C_EMERALD, lw=2.0, ls="--", zorder=4)
    ax.text(838.0, 382.0, "Equilibrio ū = 0.40", ha="left", va="center",
            fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK, zorder=4)
    ax.plot([706.0, 730.0], [382.0, 382.0], color=C_BORDER, lw=2.0, ls=":", zorder=4)
    ax.text(736.0, 382.0, "u₀", ha="left", va="center",
            fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=C_MUTED, zorder=4)

    eq_py = u_to_py(0.40)
    ax.plot([px0 - 6.0, px1 + 8.0], [eq_py, eq_py], color=C_EMERALD, lw=1.8, ls="--", zorder=3)

    u0_py = [u_to_py(v) for v in U0]
    ax.plot(xs_px, u0_py, color=C_BORDER, lw=1.8, ls=":", marker="o", markersize=5, zorder=3)

    u_t = np.real_if_close(QFT_MAT @ c_t).astype(float)
    ut_py = [u_to_py(v) for v in u_t]

    poly_x = np.concatenate([[xs_px[0]], xs_px, [xs_px[-1]]])
    poly_y = np.concatenate([[py0], ut_py, [py0]])
    ax.fill(poly_x, poly_y, facecolor=C_BLUE_BG, alpha=0.85, zorder=3)
    ax.plot(xs_px, ut_py, color=C_BLUE, lw=3.0, zorder=5)
    ax.scatter(xs_px, ut_py, s=95, color=C_BLUE_DARK, edgecolors="#FFFFFF", linewidth=1.6, zorder=6)

    for j, (xp, yp, uval) in enumerate(zip(xs_px, ut_py, u_t)):
        ax.text(xp, py0 - 18.0, f"x{j}", ha="center", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
        ax.text(
            xp, yp + 17.0, f"{uval:.2f}", ha="center", va="center",
            fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=7,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.6),
        )

    spread = float(np.max(u_t) - np.min(u_t))
    draw_card(ax, 688.0, 34.0, 278.0, 42.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=8.0)
    ax.text(827.0, 55.0, f"Amplitud máx−mín: {spread:.2f} | Media: {np.mean(u_t):.2f}",
            ha="center", va="center", fontsize=8.3, fontweight="bold", fontfamily=FONT_MONO,
            color=C_EMERALD_DARK if spread < 0.15 else C_BLUE_DARK)

    return fig_to_pil(fig)


def build_qft_evolution_gif(out_path: Path) -> None:
    """Generate the 10-frame real-time QFT spectral evolution GIF."""
    n_steps = 10
    frames = [frame_qft_evolution(step, n_steps=n_steps) for step in range(n_steps)]
    save_gif(frames, out_path, duration_ms=550)


# ==============================================================================
# GIF 3: 6-FRAME LAPLACIAN ORIGIN (origen_laplaciano_calor_ibm.gif)
# ==============================================================================

M_DIR = np.array([
    [-2.0,  1.0,  0.0,  0.0],
    [ 1.0, -2.0,  1.0,  0.0],
    [ 0.0,  1.0, -2.0,  1.0],
    [ 0.0,  0.0,  1.0, -2.0],
])
L_DIR = ALPHA_DX2 * M_DIR


def draw_origin_header(
    ax: plt.Axes,
    step_idx: int,
    title: str,
    subtitle: str,
    badge_text: str,
    badge_bg: str,
    badge_fg: str,
    pill_text_fg: str | None = None,
) -> None:
    """Render header + 6-step tracker for the Laplacian origin animation."""
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=badge_fg, edgecolor="none", zorder=10))
    draw_pill(
        ax, 72.0, 493.0, badge_text,
        bg=badge_bg, fg=pill_text_fg or badge_fg, edge=badge_fg,
        fontsize=9.2, pad_x=12.0, h=23.0, zorder=10,
    )
    ax.text(136.0, 493.0, title, ha="left", va="center",
            fontsize=15.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(24.0, 464.0, subtitle, ha="left", va="center",
            fontsize=9.3, fontfamily=FONT_SANS, color=C_SLATE)

    labels = ["1: u(x)", "2: x₁", "3: x₂", "4: x₃", "5: x₄", "6: L·u"]
    start_x = 644.0
    pill_w = 52.0
    gap = 4.0
    for i, lbl in enumerate(labels):
        px = start_x + i * (pill_w + gap)
        py = 454.0
        if i == step_idx:
            bg, fg, ed = badge_fg, "#FFFFFF", badge_fg
        elif i < step_idx:
            bg, fg, ed = C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD
        else:
            bg, fg, ed = C_CARD_ALT, C_MUTED, C_BORDER_SOFT
        patch = FancyBboxPatch(
            (px, py), pill_w, 20.0,
            boxstyle="round,pad=0,rounding_size=6",
            facecolor=bg, edgecolor=ed, linewidth=1.0, zorder=5,
        )
        ax.add_patch(patch)
        ax.text(
            px + pill_w / 2.0, py + 10.0, lbl,
            ha="center", va="center", fontsize=8.0,
            fontweight="bold" if i == step_idx else "normal",
            fontfamily=FONT_SANS, color=fg, zorder=6,
        )
    ax.plot([24.0, 976.0], [447.0, 447.0], color=C_BORDER_SOFT, lw=1.2)


def draw_origin_footer(ax: plt.Axes, text: str, accent: str = C_NAVY) -> None:
    """Draw bottom summary banner for the Laplacian origin animation."""
    draw_card(ax, 24.0, 8.0, 952.0, 30.0, facecolor=C_CARD_ALT, edgecolor=C_BORDER_SOFT, lw=1.0, radius=8.0)
    ax.text(500.0, 23.0, text, ha="center", va="center",
            fontsize=10.0, fontweight="bold", fontfamily=FONT_SANS, color=accent, zorder=5)


def draw_progressive_matrix(
    ax: plt.Axes,
    x0: float,
    y0: float,
    cell: float,
    filled_rows: int,
    active_row: int | None,
    scaled: bool = False,
) -> None:
    """Draw 4x4 Dirichlet matrix M (or L = 2.5*M) filled up to filled_rows."""
    n = 4
    gap = 5.0
    row_lbls = ["u₁", "u₂", "u₃", "u₄"]
    col_lbls = ["u₁", "u₂", "u₃", "u₄"]
    for c in range(n):
        cx = x0 + c * (cell + gap) + cell / 2.0
        ax.text(cx, y0 + n * (cell + gap) + 12.0, col_lbls[c], ha="center", va="center",
                fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    for r in range(n):
        ry = y0 + (n - 1 - r) * (cell + gap) + cell / 2.0
        is_act = (active_row == r)
        ax.text(x0 - 12.0, ry, row_lbls[r], ha="right", va="center",
                fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO,
                color=C_PURPLE if is_act else C_SLATE)

    # Highlight frame around active row
    if active_row is not None:
        ry_act = y0 + (n - 1 - active_row) * (cell + gap)
        row_w = n * cell + (n - 1) * gap
        ax.add_patch(
            FancyBboxPatch(
                (x0 - 5.0, ry_act - 4.0), row_w + 10.0, cell + 8.0,
                boxstyle="round,pad=0,rounding_size=8",
                facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, linewidth=2.0, zorder=2,
            )
        )

    mat = L_DIR if scaled else M_DIR
    for r in range(n):
        for c in range(n):
            cx = x0 + c * (cell + gap)
            cy = y0 + (n - 1 - r) * (cell + gap)
            is_filled = (r < filled_rows)
            is_act = (active_row == r)

            if not is_filled:
                bg, ed, fg, txt = C_CARD_ALT, C_BORDER_SOFT, C_MUTED, "?"
                lw = 1.0
            else:
                val = float(mat[r, c])
                if r == c:
                    bg = "#DBEAFE" if not is_act else C_AMBER_BG
                    ed = C_BLUE if not is_act else C_AMBER
                    fg = C_NAVY if not is_act else C_AMBER_DARK
                    lw = 2.0 if is_act else 1.6
                    txt = f"{val:.1f}" if scaled else f"{int(val)}"
                elif abs(val) > 1e-9:
                    bg = C_AMBER_BG if scaled else C_EMERALD_BG
                    ed = C_AMBER if scaled else C_EMERALD
                    fg = C_AMBER_DARK if scaled else C_EMERALD_DARK
                    lw = 2.0 if is_act else 1.5
                    txt = f"{val:+.1f}" if scaled else f"{int(val):+d}"
                else:
                    bg, ed, fg = "#FFFFFF", C_BORDER_SOFT, "#94A3B8"
                    lw = 1.0
                    txt = "0"

            ax.add_patch(
                FancyBboxPatch(
                    (cx, cy), cell, cell,
                    boxstyle="round,pad=0,rounding_size=7",
                    facecolor=bg, edgecolor=ed, linewidth=lw, zorder=3,
                )
            )
            ax.text(
                cx + cell / 2.0, cy + cell / 2.0, txt,
                ha="center", va="center",
                fontsize=11.8 if (is_filled and (r == c or abs(mat[r, c]) > 1e-9)) else 10.2,
                fontweight="bold" if is_filled else "normal",
                fontfamily=FONT_MONO, color=fg, zorder=4,
            )


def frame_origin_0() -> Image.Image:
    """Frame 1: Barra continua u(x,t), curvatura y partición en 4 nodos interiores."""
    fig, ax = new_canvas()
    draw_origin_header(
        ax, 0,
        "Paso 1: Barra Continua y Curvatura ∂²u/∂x²",
        "La ecuación del calor ∂u/∂t = α ∂²u/∂x² enfría los picos (curvatura negativa) sobre [0, 1].",
        "ORIGEN 1", C_BLUE_BG, C_BLUE_DARK,
    )

    # Left Card: Continuous curve + 1D discretized bar
    draw_card(ax, 24.0, 48.0, 526.0, 390.0)
    ax.text(287.0, 416.0, "Perfil continuo u(x, t) y malla Δx = 0.2",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 42.0, 140.0, 490.0, 256.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    px0, px1 = 84.0, 496.0
    py0, py1 = 178.0, 364.0
    x_cont = np.linspace(0.0, 1.0, 160)
    u_cont = np.sin(np.pi * x_cont) + 0.25 * np.sin(2.0 * np.pi * x_cont)
    u_max = 1.25

    def map_x(xv: float) -> float:
        return px0 + xv * (px1 - px0)

    def map_u(uv: float) -> float:
        return py0 + (uv / u_max) * (py1 - py0)

    xs_px = [map_x(xv) for xv in x_cont]
    ys_px = [map_u(uv) for uv in u_cont]
    ax.plot([px0 - 10.0, px1 + 10.0], [py0, py0], color=C_SLATE, lw=1.4, zorder=2)
    ax.fill(np.concatenate([[px0], xs_px, [px1]]), np.concatenate([[py0], ys_px, [py0]]),
            facecolor=C_BLUE_BG, alpha=0.85, zorder=2)
    ax.plot(xs_px, ys_px, color=C_BLUE, lw=2.8, zorder=4)

    # Peak curvature annotation near x = 0.38 (placed cleanly inside shaded region)
    xp_pk = 0.38
    up_pk = float(np.sin(np.pi * xp_pk) + 0.25 * np.sin(2.0 * np.pi * xp_pk))
    pk_px, pk_py = map_x(xp_pk), map_u(up_pk)
    draw_arrow(ax, pk_px, pk_py - 8.0, pk_px, pk_py - 54.0, color=C_AMBER_DARK, lw=2.4, mutation=15.0, zorder=6)
    draw_pill(ax, pk_px + 20.0, pk_py - 74.0, "∂²u/∂x² < 0 ⇒ ∂u/∂t < 0",
              bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.4, pad_x=10.0, h=22.0, zorder=7)
    ax.text(pk_px + 20.0, pk_py - 94.0, "(el pico se enfría)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK, zorder=7)

    # 6 discrete sample points x_0..x_5
    x_nodes = np.linspace(0.0, 1.0, 6)
    u_nodes = np.sin(np.pi * x_nodes) + 0.25 * np.sin(2.0 * np.pi * x_nodes)
    u_nodes[0] = 0.0
    u_nodes[-1] = 0.0
    for j, (xn, un) in enumerate(zip(x_nodes, u_nodes)):
        nx, ny = map_x(xn), map_u(un)
        ax.plot([nx, nx], [py0, ny], color=C_BORDER, lw=1.1, ls="--", zorder=3)
        is_bnd = (j == 0 or j == 5)
        ax.scatter([nx], [ny], s=72 if is_bnd else 88,
                   color=C_MUTED if is_bnd else C_BLUE_DARK,
                   edgecolors="#FFFFFF", linewidth=1.4, zorder=5)
        lbl = f"u{j}=0" if is_bnd else f"x{j}"
        ax.text(nx, py0 - 15.0, lbl, ha="center", va="center",
                fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO,
                color=C_MUTED if is_bnd else C_NAVY)

    # 1D Physical Bar Strip at bottom of left card
    draw_card(ax, 42.0, 62.0, 490.0, 64.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(287.0, 112.0, "Barra 1D con fronteras fijas (u₀ = 0, u₅ = 0) y 4 nodos interiores",
            ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.plot([px0, px1], [82.0, 82.0], color=C_BLUE, lw=4.5, zorder=2)
    for j, xn in enumerate(x_nodes):
        nx = map_x(xn)
        is_bnd = (j == 0 or j == 5)
        ax.scatter([nx], [82.0], s=110,
                   color=C_SLATE if is_bnd else C_BLUE,
                   marker="s" if is_bnd else "o",
                   edgecolors="#FFFFFF", linewidth=1.5, zorder=4)
        ax.text(nx, 68.0, f"{xn:.1f}", ha="center", va="center", fontsize=8.0, fontfamily=FONT_MONO, color=C_SLATE)

    # Right Card: Physical intuition + Taylor formula
    draw_card(ax, 566.0, 48.0, 410.0, 390.0)
    ax.text(771.0, 416.0, "¿Qué mide el Laplaciano ∂²u/∂x²?",
            ha="center", va="center", fontsize=11.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 584.0, 290.0, 374.0, 106.0, facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.5, radius=10.0)
    ax.text(600.0, 376.0, "1. Curvatura en un pico (∂²u/∂x² < 0)", ha="left", va="center",
            fontsize=10.0, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)
    ax.text(600.0, 346.0, "El nodo es más caliente que el promedio\nde sus vecinos → cede calor y ∂u/∂t < 0.",
            ha="left", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(600.0, 308.0, "En un valle (∂²u/∂x² > 0): absorbe calor (∂u/∂t > 0).",
            ha="left", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

    draw_card(ax, 584.0, 148.0, 374.0, 126.0, facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.5, radius=10.0)
    ax.text(771.0, 254.0, "2. Aproximación por Serie de Taylor", ha="center", va="center",
            fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
    ax.text(771.0, 218.0, "∂²u/∂x² ≈ (u_{j-1} - 2u_j + u_{j+1}) / Δx²",
            ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(771.0, 178.0, "Al sumar u(x_j+Δx) + u(x_j-Δx), las derivadas\nimpares se cancelan y emerge el esténcil (+1, -2, +1).",
            ha="center", va="center", fontsize=8.6, fontfamily=FONT_SANS, color=C_SLATE)

    draw_card(ax, 584.0, 62.0, 374.0, 72.0, facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=1.4, radius=10.0)
    ax.text(771.0, 110.0, "Parámetros de nuestro caso (N = 4)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
    ax.text(771.0, 82.0, "Δx = 0.20  |  α = 0.10  ⇒  α / Δx² = 2.5",
            ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    draw_origin_footer(ax, "∂u/∂t = α ∂²u/∂x²   →   4 nodos interiores x₁..x₄ con fronteras fijas u₀ = u₅ = 0", C_BLUE_DARK)
    return fig_to_pil(fig)


def frame_origin_stencil(node_j: int) -> Image.Image:
    """Frames 2..5: Stencil (+1, -2, +1) sliding over interior node j in {1,2,3,4}."""
    fig, ax = new_canvas()
    step_idx = node_j  # 1..4
    x_pos = node_j * 0.2
    draw_origin_header(
        ax, step_idx,
        f"Paso {node_j + 1}: Esténcil de Taylor en Nodo {node_j} (x_{node_j} = {x_pos:.1f})",
        f"Centramos (+1, -2, +1) en u_{node_j} para obtener la fila {node_j} de la matriz Laplaciana.",
        f"NODO {node_j}", C_PURPLE_BG, C_PURPLE,
    )

    # Left Card: Sliding stencil on 6-node 1D bar + explicit equation
    draw_card(ax, 24.0, 48.0, 514.0, 390.0)
    ax.text(281.0, 416.0, f"Esténcil (+1, -2, +1) centrado en u_{node_j}",
            ha="center", va="center", fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 42.0, 212.0, 478.0, 184.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

    # 6 nodes across x=80..480
    node_xs = np.linspace(82.0, 480.0, 6)
    ny = 294.0
    ax.plot([node_xs[0], node_xs[-1]], [ny, ny], color=C_BORDER, lw=3.0, zorder=2)

    # Stencil highlight window covering [node_j-1, node_j, node_j+1]
    wx0 = node_xs[node_j - 1] - 30.0
    wx1 = node_xs[node_j + 1] + 30.0
    draw_card(ax, wx0, 232.0, wx1 - wx0, 146.0, facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=2.0, radius=12.0, zorder=2)
    ax.text((wx0 + wx1) / 2.0, 362.0, "Esténcil activo", ha="center", va="center",
            fontsize=9.0, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE, zorder=4)

    for k in range(6):
        nx = node_xs[k]
        is_bnd = (k == 0 or k == 5)
        is_center = (k == node_j)
        is_neighbor = (k == node_j - 1 or k == node_j + 1)

        if is_center:
            col, mk, sz = C_AMBER, "o", 220
        elif is_neighbor:
            col, mk, sz = (C_SLATE if is_bnd else C_EMERALD), ("s" if is_bnd else "o"), 180
        else:
            col, mk, sz = (C_MUTED if is_bnd else C_BLUE), ("s" if is_bnd else "o"), 120

        ax.scatter([nx], [ny], s=sz, color=col, marker=mk, edgecolors="#FFFFFF", linewidth=1.8, zorder=5)
        node_lbl = f"u{k}=0" if is_bnd else f"u{k}"
        ax.text(nx, ny - 26.0, node_lbl, ha="center", va="center",
                fontsize=9.2, fontweight="bold", fontfamily=FONT_MONO,
                color=C_NAVY if (is_center or is_neighbor) else C_MUTED, zorder=6)

        # Weight pill above stencil nodes
        if is_center:
            draw_pill(ax, nx, ny + 32.0, "-2", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=10.5, pad_x=10.0, h=24.0, zorder=6, fontfamily=FONT_MONO)
        elif is_neighbor:
            txt_w = "+1 (0)" if is_bnd else "+1"
            draw_pill(ax, nx, ny + 32.0, txt_w, bg="#FFFFFF" if is_bnd else C_EMERALD_BG,
                      fg=C_MUTED if is_bnd else C_EMERALD_DARK,
                      edge=C_BORDER if is_bnd else C_EMERALD, fontsize=9.5, pad_x=8.0, h=24.0, zorder=6, fontfamily=FONT_MONO)

    # Bottom equation card inside left panel
    draw_card(ax, 42.0, 62.0, 478.0, 134.0, facecolor="#FFFFFF", edgecolor=C_PURPLE, lw=1.4, radius=10.0)
    raw_eq = f"du_{node_j}/dt = (α/Δx²) · (u_{node_j-1} - 2 u_{node_j} + u_{node_j+1})"
    ax.text(281.0, 174.0, raw_eq, ha="center", va="center",
            fontsize=10.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    if node_j == 1:
        bnd_note = "Como u₀ = 0 (frontera fija):  -2 u₁ + 1 u₂"
        row_vec = "Fila 1 de M:  [-2,  +1,   0,   0]"
    elif node_j == 2:
        bnd_note = "Ambos vecinos interiores:  +1 u₁ - 2 u₂ + 1 u₃"
        row_vec = "Fila 2 de M:  [+1,  -2,  +1,   0]"
    elif node_j == 3:
        bnd_note = "Ambos vecinos interiores:  +1 u₂ - 2 u₃ + 1 u₄"
        row_vec = "Fila 3 de M:  [ 0,  +1,  -2,  +1]"
    else:
        bnd_note = "Como u₅ = 0 (frontera fija):  +1 u₃ - 2 u₄"
        row_vec = "Fila 4 de M:  [ 0,   0,  +1,  -2]"

    ax.text(281.0, 134.0, bnd_note, ha="center", va="center",
            fontsize=9.4, fontfamily=FONT_SANS, color=C_SLATE)
    draw_pill(ax, 281.0, 90.0, row_vec, bg=C_PURPLE_BG, fg=C_PURPLE, edge=C_PURPLE,
              fontsize=9.6, pad_x=14.0, h=28.0, fontfamily=FONT_MONO)

    # Right Card: Progressive matrix fill
    draw_card(ax, 554.0, 48.0, 422.0, 390.0)
    ax.text(765.0, 416.0, "Ensamblaje de M (L = 2.5 · M)",
            ha="center", va="center", fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_progressive_matrix(ax, 650.0, 126.0, 56.0, filled_rows=node_j, active_row=node_j - 1, scaled=False)

    ax.text(765.0, 82.0, f"Fila {node_j} completada ({node_j}/4 filas listas).",
            ha="center", va="center", fontsize=9.5, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
    ax.text(765.0, 62.0, "Los ceros indican nodos que no son vecinos directos.",
            ha="center", va="center", fontsize=8.6, fontfamily=FONT_SANS, color=C_SLATE)

    draw_origin_footer(ax, f"Esténcil (+1, -2, +1) en x_{node_j}  →  llena la Fila {node_j} de la matriz tridiagonal M", C_PURPLE)
    return fig_to_pil(fig)


def frame_origin_5() -> Image.Image:
    """Frame 6: Complete L = 2.5*tridiag(1,-2,1), ODE du/dt = L u, and 2-qubit mapping."""
    fig, ax = new_canvas()
    draw_origin_header(
        ax, 5,
        "Paso 6: Laplaciano Completo L y Mapeo a 2 Qubits",
        "Las 4 ecuaciones forman L = 2.5·tridiag(1, -2, 1) para el registro cuántico de 2 qubits.",
        "FINAL", C_EMERALD_BG, C_EMERALD_DARK,
    )

    # Left Card: Complete scaled 4x4 matrix L
    draw_card(ax, 24.0, 48.0, 456.0, 390.0)
    ax.text(252.0, 416.0, "Matriz Laplaciana L = 2.5 · tridiag(1, -2, 1)",
            ha="center", va="center", fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_progressive_matrix(ax, 132.0, 128.0, 55.0, filled_rows=4, active_row=None, scaled=True)

    draw_pill(ax, 146.0, 86.0, "Diagonal: -5.0", bg="#DBEAFE", fg=C_BLUE_DARK, edge=C_BLUE, fontsize=8.8, pad_x=10.0, h=22.0)
    draw_pill(ax, 344.0, 86.0, "Vecinos: +2.5", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.8, pad_x=10.0, h=22.0)
    ax.text(252.0, 60.0, "Hermítica (L = L†) y definida negativa (λ_m < 0).",
            ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

    # Right Card: ODE System + 2-qubit amplitude mapping
    draw_card(ax, 496.0, 48.0, 480.0, 390.0)
    ax.text(736.0, 416.0, "Sistema matricial y codificación cuántica (N = 4)",
            ha="center", va="center", fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Top sub-card: du/dt = L u
    draw_card(ax, 514.0, 266.0, 444.0, 130.0, facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.5, radius=10.0)
    ax.text(736.0, 376.0, "Sistema de 4 EDOs acopladas", ha="center", va="center",
            fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
    ax.text(736.0, 336.0, "du/dt  =  L · u     con   u(t) = [u₁, u₂, u₃, u₄]ᵀ",
            ha="center", va="center", fontsize=10.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(736.0, 294.0, "Solución: u(t) = exp(L t) u(0) = V · exp(Λ t) · V† u(0)",
            ha="center", va="center", fontsize=7.9, fontfamily=FONT_MONO, color=C_SLATE)

    # Bottom sub-card: 2-qubit mapping
    draw_card(ax, 514.0, 62.0, 444.0, 188.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.6, radius=10.0)
    ax.text(736.0, 230.0, "Mapeo directo a 2 Qubits (N = 2² = 4 estados)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

    ket_rows = [
        ("|00⟩", "↔", "u₁ (x₁ = 0.2)", C_BLUE_DARK),
        ("|01⟩", "↔", "u₂ (x₂ = 0.4)", C_PURPLE),
        ("|10⟩", "↔", "u₃ (x₃ = 0.6)", C_PURPLE),
        ("|11⟩", "↔", "u₄ (x₄ = 0.8)", C_BLUE_DARK),
    ]
    for i, (ket, arr_s, node_txt, col) in enumerate(ket_rows):
        row_y = 194.0 - i * 28.0
        col_x = 618.0 if i < 2 else 854.0
        ry_grid = 192.0 - (i % 2) * 34.0
        draw_pill(ax, col_x - 54.0, ry_grid, ket, bg="#FFFFFF", fg=col, edge=col,
                  fontsize=9.6, pad_x=10.0, h=24.0, fontfamily=FONT_MONO)
        ax.text(col_x - 12.0, ry_grid, arr_s, ha="center", va="center", fontsize=10.0, fontfamily=FONT_SANS, color=C_SLATE)
        ax.text(col_x + 4.0, ry_grid, node_txt, ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    draw_card(ax, 532.0, 74.0, 408.0, 56.0, facecolor="#FFFFFF", edgecolor=C_EMERALD, lw=1.2, radius=8.0)
    ax.text(736.0, 111.0, "|u(t)⟩  =  (1 / ||u||) Σ_{j=1}^{4} u_j(t) |j-1⟩", ha="center", va="center",
            fontsize=9.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(736.0, 88.0, "Siguiente paso: diagonalizar L = V Λ V† (o con QFT en caso periódico).",
            ha="center", va="center", fontsize=8.2, fontfamily=FONT_SANS, color=C_EMERALD_DARK)

    draw_origin_footer(ax, "L = 2.5 · tridiag(1, -2, 1)  |  du/dt = L u  |  4 nodos codificados en 2 qubits", C_EMERALD_DARK)
    return fig_to_pil(fig)


def build_laplacian_origin_gif(out_path: Path) -> None:
    """Generate the 6-frame Laplacian origin & stencil GIF."""
    frames = [
        frame_origin_0(),
        frame_origin_stencil(1),
        frame_origin_stencil(2),
        frame_origin_stencil(3),
        frame_origin_stencil(4),
        frame_origin_5(),
    ]
    save_gif(frames, out_path, duration_ms=2200)


# ==============================================================================
# GIF 4: 14-FRAME SINE MODES & NODES SIMULATION (modos_seno_y_nodos_calor_ibm.gif)
# ==============================================================================

SINE_ALPHA = 0.1
SINE_COEFFS = (1.0, 0.6, 0.45)


def frame_sine_modes(step: int, n_steps: int = 14) -> Image.Image:
    """Render one frame of the 14-frame sine-mode decay + discrete sampling GIF."""
    fig, ax = new_canvas()
    t = 0.30 * (step / (n_steps - 1))  # t in [0.00, 0.30]

    # Header bar
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=C_BLUE, edgecolor="none", zorder=10))
    draw_pill(ax, 82.0, 492.0, "MODOS SENO", bg=C_PURPLE_BG, fg=C_PURPLE, edge=C_PURPLE, fontsize=8.6, pad_x=15.0, h=23.0)
    ax.text(156.0, 492.0, "Modos Propios Seno, Nodos Estacionarios y Muestreo u₁..u₄",
            ha="left", va="center", fontsize=13.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_pill(ax, 902.0, 492.0, f"t = {t:.2f} ({step + 1}/{n_steps})",
              bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=9.2, pad_x=12.0, h=24.0)

    ax.text(24.0, 464.0, "u_n(x, t) = c_n sin(nπx) exp(-α(nπ)² t)   |   α = 0.10   |   c = (1.00, 0.60, 0.45)",
            ha="left", va="center", fontsize=9.2, fontfamily=FONT_SANS, color=C_SLATE)
    bar_x0, bar_w = 748.0, 228.0
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), bar_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.0, zorder=2))
    fill_w = max(14.0, bar_w * ((step + 1) / n_steps))
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), fill_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_EMERALD, edgecolor="none", zorder=3))
    ax.plot([24.0, 976.0], [449.0, 449.0], color=C_BORDER_SOFT, lw=1.2)

    # ------------------------------------------------------------------
    # LEFT PANEL (x=20..526, y=18..440): 3 Sine Modes + Stationary Nodes
    # ------------------------------------------------------------------
    draw_card(ax, 20.0, 18.0, 506.0, 422.0)
    ax.text(273.0, 420.0, "1. Evolución de Modos Seno y Nodos Estacionarios",
            ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    mode_specs = [
        (1, SINE_COEFFS[0], C_BLUE, C_BLUE_BG, C_BLUE_DARK, [], "0 nodos int."),
        (2, SINE_COEFFS[1], C_PURPLE, C_PURPLE_BG, C_PURPLE, [0.5], "1 nodo int. (0.50)"),
        (3, SINE_COEFFS[2], C_AMBER, C_AMBER_BG, C_AMBER_DARK, [1.0 / 3.0, 2.0 / 3.0], "2 nodos int. (0.33, 0.67)"),
    ]
    x_grid = np.linspace(0.0, 1.0, 180)
    y_tops = [398.0, 280.0, 162.0]
    card_h = 106.0

    for (n_mode, c_n, col, bg, dark, int_nodes, node_txt), y_top in zip(mode_specs, y_tops):
        cy_bot = y_top - card_h
        draw_card(ax, 32.0, cy_bot, 482.0, card_h, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

        # Plot box inside left side of sub-card
        mx0, mx1 = 54.0, 304.0
        my_mid = cy_bot + card_h * 0.50
        amp_scale = 38.0  # pixel half-height for amplitude 1.0

        def mx(xv: float) -> float:
            return mx0 + xv * (mx1 - mx0)

        def my(yv: float) -> float:
            return my_mid + yv * amp_scale

        # Zero axis line
        ax.plot([mx0 - 6.0, mx1 + 6.0], [my_mid, my_mid], color=C_BORDER, lw=1.1, ls="-", zorder=2)

        # Ghost initial curve t=0
        y0_curve = c_n * np.sin(n_mode * np.pi * x_grid)
        ax.plot([mx(xv) for xv in x_grid], [my(yv) for yv in y0_curve],
                color=C_BORDER, lw=1.4, ls=":", zorder=2)

        # Active decayed curve at t
        decay = float(np.exp(-SINE_ALPHA * (n_mode * np.pi) ** 2 * t))
        yt_curve = y0_curve * decay
        xs_m = [mx(xv) for xv in x_grid]
        ys_m = [my(yv) for yv in yt_curve]
        ax.fill_between(xs_m, my_mid, ys_m, color=bg, alpha=0.85, zorder=2)
        ax.plot(xs_m, ys_m, color=col, lw=2.4, zorder=4)

        # Fixed boundary nodes (x=0, x=1)
        for bx_val, blbl in ((0.0, "0"), (1.0, "1")):
            bxp = mx(bx_val)
            ax.scatter([bxp], [my_mid], s=44, color=C_SLATE, marker="s", edgecolors="#FFFFFF", linewidth=1.0, zorder=5)
            if n_mode == 3:
                ax.text(bxp, my_mid - 14.0, f"x={blbl}", ha="center", va="center", fontsize=7.6, fontfamily=FONT_MONO, color=C_MUTED)

        # Stationary interior nodes (zero-crossings fixed for all t)
        for xn in int_nodes:
            xnp = mx(xn)
            ax.plot([xnp, xnp], [cy_bot + 10.0, y_top - 10.0], color=col, lw=1.0, ls="--", alpha=0.55, zorder=3)
            ax.scatter([xnp], [my_mid], s=66, color="#FFFFFF", edgecolors=dark, linewidth=2.0, zorder=6)
            ax.text(
                xnp, my_mid + (16.0 if n_mode == 2 else -17.0), f"{xn:.2f}",
                ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=dark, zorder=7,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.85, pad=0.5),
            )

        # Right side of mode sub-card: title, decay progress bar, node badge
        rx0 = 318.0
        rw = 180.0
        ax.text(rx0, y_top - 18.0, f"Modo n={n_mode} (c{n_mode}={c_n:.2f}, μ={n_mode*n_mode}π²)",
                ha="left", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=dark)

        # Decay bar
        bar_y = y_top - 48.0
        ax.add_patch(FancyBboxPatch((rx0, bar_y), rw, 13.0, boxstyle="round,pad=0,rounding_size=5",
                                    facecolor=C_CARD_ALT, edgecolor=C_BORDER_SOFT, lw=1.0, zorder=3))
        ax.add_patch(FancyBboxPatch((rx0, bar_y), max(6.0, rw * decay), 13.0, boxstyle="round,pad=0,rounding_size=5",
                                    facecolor=col, edgecolor="none", zorder=4))
        ax.text(rx0, bar_y - 13.0, f"e^(-αμ_{n_mode}t) = {decay * 100:5.1f}%",
                ha="left", va="center", fontsize=8.3, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

        draw_pill(ax, rx0 + rw / 2.0, cy_bot + 18.0, node_txt, bg=bg, fg=dark, edge=col,
                  fontsize=8.0, pad_x=8.0, h=20.0, zorder=5)

    ax.text(273.0, 34.0, "Nodos fijos (=0 para todo t) y decaimiento más rápido a mayor n.",
            ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    # ------------------------------------------------------------------
    # RIGHT PANEL (x=540..980, y=18..440): Superposition & u1..u4 Sampling
    # ------------------------------------------------------------------
    draw_card(ax, 540.0, 18.0, 440.0, 422.0)
    ax.text(760.0, 420.0, "2. Superposición u(x,t) y Nodos Discretos (u₁..u₄)",
            ha="center", va="center", fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 554.0, 130.0, 412.0, 270.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

    # Plot coordinates
    px0, px1 = 594.0, 944.0
    py0, py1 = 166.0, 354.0
    u_max = 1.75

    def sx(xv: float) -> float:
        return px0 + xv * (px1 - px0)

    def su(uv: float) -> float:
        return py0 + (uv / u_max) * (py1 - py0)

    # Grid lines
    for ytick in (0.0, 0.5, 1.0, 1.5):
        gy = su(ytick)
        ax.plot([px0 - 6.0, px1 + 6.0], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(px0 - 10.0, gy, f"{ytick:.1f}", ha="right", va="center", fontsize=8.2, fontfamily=FONT_MONO, color=C_MUTED)

    # Legend strip at top of right plot
    ax.plot([570.0, 592.0], [382.0, 382.0], color=C_BORDER, lw=2.0, ls=":", zorder=4)
    ax.text(597.0, 382.0, "u(x,0)", ha="left", va="center", fontsize=8.2, fontfamily=FONT_MONO, color=C_MUTED)
    ax.plot([662.0, 686.0], [382.0, 382.0], color=C_EMERALD, lw=2.6, zorder=4)
    ax.text(691.0, 382.0, "u(x,t)=Σu_n", ha="left", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
    ax.scatter([798.0], [382.0], s=48, color=C_EMERALD_DARK, zorder=5)
    ax.text(808.0, 382.0, "Nodos u₁..u₄ (2 qubits)", ha="left", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Continuous superposition u(x, 0) and u(x, t)
    def eval_u(x_arr: np.ndarray, time_val: float) -> np.ndarray:
        total = np.zeros_like(x_arr, dtype=float)
        for n_m, c_m in zip((1, 2, 3), SINE_COEFFS):
            total += c_m * np.sin(n_m * np.pi * x_arr) * np.exp(-SINE_ALPHA * (n_m * np.pi) ** 2 * time_val)
        return total

    u0_cont = eval_u(x_grid, 0.0)
    ut_cont = eval_u(x_grid, t)
    xs_r = [sx(xv) for xv in x_grid]
    ys_r0 = [su(uv) for uv in u0_cont]
    ys_rt = [su(uv) for uv in ut_cont]

    ax.plot(xs_r, ys_r0, color=C_BORDER, lw=1.8, ls=":", zorder=3)
    ax.fill(np.concatenate([[px0], xs_r, [px1]]), np.concatenate([[py0], ys_rt, [py0]]),
            facecolor=C_EMERALD_BG, alpha=0.85, zorder=3)
    ax.plot(xs_r, ys_rt, color=C_EMERALD, lw=2.8, zorder=4)

    # Discrete sample nodes x_0..x_5
    x_samp = np.linspace(0.0, 1.0, 6)
    u_samp = eval_u(x_samp, t)
    u_samp[0] = 0.0
    u_samp[-1] = 0.0

    for j, (xs_val, us_val) in enumerate(zip(x_samp, u_samp)):
        nxp = sx(xs_val)
        nyp = su(us_val)
        is_bnd = (j == 0 or j == 5)
        if not is_bnd:
            ax.plot([nxp, nxp], [py0, nyp], color=C_EMERALD_DARK, lw=1.6, ls="--", zorder=5)
            ax.scatter([nxp], [nyp], s=92, color=C_EMERALD_DARK, edgecolors="#FFFFFF", linewidth=1.6, zorder=6)
            ax.text(
                nxp, nyp + 16.0, f"{us_val:.2f}", ha="center", va="center",
                fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=7,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.85, pad=0.6),
            )
            ax.text(nxp, py0 - 17.0, f"u{j} ({xs_val:.1f})", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
        else:
            ax.scatter([nxp], [py0], s=60, color=C_SLATE, marker="s", edgecolors="#FFFFFF", linewidth=1.2, zorder=6)
            ax.text(nxp, py0 - 17.0, f"u{j}=0", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_MUTED)

    # Bottom sub-card: Discrete 2-qubit state vector u(t) in R^4
    draw_card(ax, 554.0, 32.0, 412.0, 86.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.5, radius=10.0)
    ax.text(760.0, 100.0, "Vector discreto muestreado (espacio de 2 qubits, ℝ⁴)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    ax.text(
        760.0, 74.0,
        f"u(t) = [{u_samp[1]:.2f},  {u_samp[2]:.2f},  {u_samp[3]:.2f},  {u_samp[4]:.2f}]ᵀ",
        ha="center", va="center", fontsize=10.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY,
    )
    ax.text(760.0, 48.0, "|u(t)⟩ ∝ u₁|00⟩ + u₂|01⟩ + u₃|10⟩ + u₄|11⟩",
            ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)

    return fig_to_pil(fig)


def build_sine_modes_gif(out_path: Path) -> None:
    """Generate the 14-frame sine modes & discrete sampling GIF."""
    n_steps = 14
    frames = [frame_sine_modes(step, n_steps=n_steps) for step in range(n_steps)]
    save_gif(frames, out_path, duration_ms=450)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    gif1 = out_dir / "diagonalizacion_paso_a_paso_ibm.gif"
    gif2 = out_dir / "diagonalizacion_qft_espectro_ibm.gif"
    gif3 = out_dir / "origen_laplaciano_calor_ibm.gif"
    gif4 = out_dir / "modos_seno_y_nodos_calor_ibm.gif"

    build_step_by_step_gif(gif1)
    build_qft_evolution_gif(gif2)
    build_laplacian_origin_gif(gif3)
    build_sine_modes_gif(gif4)

    for p in (gif1, gif2, gif3, gif4):
        with Image.open(p) as im:
            print(
                f"{p} | is_animated={getattr(im, 'is_animated', False)} "
                f"| n_frames={getattr(im, 'n_frames', 1)} | size={im.size} | bytes={p.stat().st_size}"
            )


if __name__ == "__main__":
    main()
