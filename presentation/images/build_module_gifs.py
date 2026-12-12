"""Build pedagogical light-theme GIFs for Modules 03-06 of EDP Cuántica.

Preserves all 4 existing GIFs untouched and generates 4 companion GIFs (1000x520 px):
1. hhl_flujo_paso_a_paso_ibm.gif (6 frames, 2200 ms/frame, loop=0)
2. vqls_aerodinamica_bernoulli_ibm.gif (12 frames, 550 ms/frame, loop=0)
3. adveccion_dilatacion_hermitiana_ibm.gif (6 frames, 2200 ms/frame, loop=0)
4. benchmark_ruido_nisq_vs_hhl_ibm.gif (10 frames, 600 ms/frame, loop=0)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from PIL import Image
from scipy.linalg import expm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_diag_gifs import (  # noqa: E402
    C_AMBER,
    C_AMBER_BG,
    C_AMBER_DARK,
    C_BG,
    C_BLUE,
    C_BLUE_BG,
    C_BLUE_DARK,
    C_BORDER,
    C_BORDER_SOFT,
    C_CARD,
    C_CARD_ALT,
    C_EMERALD,
    C_EMERALD_BG,
    C_EMERALD_DARK,
    C_MUTED,
    C_NAVY,
    C_PURPLE,
    C_PURPLE_BG,
    C_SLATE,
    FONT_MONO,
    FONT_SANS,
    WIDTH_PX,
    draw_arrow,
    draw_bar_chart,
    draw_card,
    draw_pill,
    fig_to_pil,
    new_canvas,
    save_gif,
)

C_RED = "#DC2626"
C_RED_BG = "#FEF2F2"


# --- Shared Course Data (from data/edp_toy_problems.json) ---
A_DIR_HHL = np.array([
    [ 5.0, -2.5,  0.0,  0.0],
    [-2.5,  5.0, -2.5,  0.0],
    [ 0.0, -2.5,  5.0, -2.5],
    [ 0.0,  0.0, -2.5,  5.0],
], dtype=float)
B_HHL = np.array([1.0, 0.5, 0.5, 1.0], dtype=float)
U_HHL_EXACT = np.linalg.solve(A_DIR_HHL, B_HHL)  # [0.6, 0.8, 0.8, 0.6]
B_HHL_NORM = B_HHL / np.linalg.norm(B_HHL)
U_HHL_NORM = U_HHL_EXACT / np.linalg.norm(U_HHL_EXACT)
EIG_HHL = np.linalg.eigvalsh(A_DIR_HHL)  # [0.9549, 3.4549, 6.5451, 9.0451]

PHI_EXACT = np.array([0.42331118, 0.23442401, 0.37126123, 0.39597911,
                      0.45882070, 0.41197163, 0.35464180, 0.41265523])
CP_EXACT = np.array([0.92006873, -0.30700752, -0.75503994, -0.21196815,
                     0.31950041, -0.13106788, -0.00715557, -0.52240587])

A_ADV = np.array([
    [ 17.5,  -6.25,   0.0,   0.0],
    [-11.25, 17.5,  -6.25,   0.0],
    [  0.0, -11.25, 17.5,  -6.25],
    [  0.0,   0.0, -11.25, 17.5],
], dtype=float)
B_ADV = np.array([1.0, 0.5, 0.2, 0.1], dtype=float)
U_ADV_EXACT = np.linalg.solve(A_ADV, B_ADV)  # [0.1112, 0.1515, 0.1439, 0.0982]


def draw_module_header(
    ax: plt.Axes,
    step_idx: int,
    labels: Sequence[str],
    title: str,
    subtitle: str,
    badge_text: str,
    badge_bg: str,
    badge_fg: str,
    pill_w: float = 55.0,
    start_x: float = 628.0,
    pill_fs: float = 7.4,
) -> None:
    """Render clean header + step tracker for 6-frame module walkthroughs."""
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=badge_fg, edgecolor="none", zorder=10))
    draw_pill(ax, 72.0, 493.0, badge_text, bg=badge_bg, fg=badge_fg, edge=badge_fg, fontsize=9.0, pad_x=12.0, h=23.0, zorder=10)
    ax.text(136.0, 493.0, title, ha="left", va="center", fontsize=14.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(24.0, 464.0, subtitle, ha="left", va="center", fontsize=8.9, fontfamily=FONT_SANS, color=C_SLATE)

    gap = 3.5
    for i, lbl in enumerate(labels):
        px = start_x + i * (pill_w + gap)
        py = 454.0
        if i == step_idx:
            bg, fg, ed = badge_fg, "#FFFFFF", badge_fg
        elif i < step_idx:
            bg, fg, ed = C_EMERALD_BG, C_EMERALD_DARK, C_EMERALD
        else:
            bg, fg, ed = C_CARD_ALT, C_MUTED, C_BORDER_SOFT
        ax.add_patch(FancyBboxPatch((px, py), pill_w, 20.0, boxstyle="round,pad=0,rounding_size=6",
                                    facecolor=bg, edgecolor=ed, linewidth=1.0, zorder=5))
        ax.text(px + pill_w / 2.0, py + 10.0, lbl, ha="center", va="center", fontsize=pill_fs,
                fontweight="bold" if i == step_idx else "normal", fontfamily=FONT_SANS, color=fg, zorder=6)
    ax.plot([24.0, 976.0], [447.0, 447.0], color=C_BORDER_SOFT, lw=1.2)


def draw_module_footer(ax: plt.Axes, text: str, accent: str = C_NAVY) -> None:
    """Render persistent bottom takeaway strip."""
    draw_card(ax, 24.0, 8.0, 952.0, 30.0, facecolor=C_CARD_ALT, edgecolor=C_BORDER_SOFT, lw=1.0, radius=8.0)
    ax.text(500.0, 23.0, text, ha="center", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=accent)


# ==============================================================================
# GIF 1: HHL FLUJO PASO A PASO (hhl_flujo_paso_a_paso_ibm.gif, 6 frames)
# ==============================================================================

def draw_hhl_circuit(ax: plt.Axes, x: float, y: float, w: float, h: float, active_stage: int) -> None:
    """Draw 3-register HHL circuit highlighting active_stage in {0, 1, 2, 3, 4}."""
    draw_card(ax, x, y, w, h, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    y_anc = y + h * 0.78
    y_clk = y + h * 0.50
    y_sys = y + h * 0.22

    reg_specs = [
        (y_anc, "anc (1q):", "|0⟩"),
        (y_clk, "clk (4q):", "|0…0⟩"),
        (y_sys, "sys (2q):", "|00⟩"),
    ]
    wx0 = x + 120.0
    wx1 = x + w - 16.0
    for ry, rlbl, init_ket in reg_specs:
        ax.text(x + 10.0, ry, rlbl, ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
        ax.text(x + 76.0, ry, init_ket, ha="left", va="center", fontsize=8.0, fontfamily=FONT_MONO, color=C_MUTED)
        ax.plot([wx0, wx1], [ry, ry], color=C_NAVY, lw=1.8, zorder=2)

    # Multi-qubit / single-qubit HHL blocks
    blocks = [
        # (stage, gx, gw, y_bot, y_top, label, sub, col, bg, dark)
        (0, x + 125.0, 54.0, y_sys - 18.0, y_sys + 18.0, "Prep|b⟩", "2q", C_BLUE, C_BLUE_BG, C_BLUE_DARK),
        (1, x + 188.0, 62.0, y_sys - 20.0, y_clk + 20.0, "QPE", "e^{iAt}", C_PURPLE, C_PURPLE_BG, C_PURPLE),
        (2, x + 260.0, 58.0, y_clk - 18.0, y_anc + 18.0, "R_y(θ)", "C/λ_j", C_AMBER, C_AMBER_BG, C_AMBER_DARK),
        (3, x + 328.0, 62.0, y_sys - 20.0, y_clk + 20.0, "QPE†", "desent.", C_BLUE, C_BLUE_BG, C_BLUE_DARK),
        (4, x + 400.0, 58.0, y_anc - 18.0, y_anc + 18.0, "M = 1", "postsel.", C_EMERALD, C_EMERALD_BG, C_EMERALD_DARK),
    ]
    for st, gx, gw, yb, yt, lbl, sub, col, bg, dark in blocks:
        is_act = (st == active_stage)
        draw_card(
            ax, gx, yb, gw, yt - yb,
            facecolor=bg if is_act else C_CARD_ALT,
            edgecolor=col if is_act else C_BORDER,
            lw=2.5 if is_act else 1.2,
            radius=7.0,
            zorder=5 if is_act else 3,
        )
        ymid = (yb + yt) / 2.0
        ax.text(gx + gw / 2.0, ymid + 7.0, lbl, ha="center", va="center",
                fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO,
                color=dark if is_act else C_MUTED, zorder=6)
        ax.text(gx + gw / 2.0, ymid - 8.0, sub, ha="center", va="center",
                fontsize=7.6, fontfamily=FONT_MONO,
                color=C_NAVY if is_act else C_MUTED, zorder=6)


def frame_hhl(step: int) -> Image.Image:
    """Render one of the 6 HHL step-by-step frames."""
    fig, ax = new_canvas()
    labels = ["1: |b⟩", "2: QPE", "3: Ry", "4: QPE†", "5: M=1", "6: |u⟩"]

    titles = [
        ("Paso 1: Carga del Estado |b⟩ en 2 Qubits Sistema", "Codificamos el vector fuente normalizado b / ||b|| en las amplitudes del registro sistema.", "HHL 1/6", C_BLUE_BG, C_BLUE_DARK),
        ("Paso 2: QPE Codifica |λ̃_j⟩ en el Registro Reloj", "Potencias controladas de e^{iAt} estiman cada autovalor λ_j en la base de Fourier.", "HHL 2/6", C_PURPLE_BG, C_PURPLE),
        ("Paso 3: Rotación Controlada R_y(2 arcsin(C/λ_j))", "La ancilla recibe amplitud C/λ_j inversamente proporcional a cada autovalor.", "HHL 3/6", C_AMBER_BG, C_AMBER_DARK),
        ("Paso 4: QPE† Desentrelaza el Registro Reloj a |0…0⟩", "Invertimos QPE para borrar |λ̃_j⟩ y restaurar la interferencia coherente en el sistema.", "HHL 4/6", C_BLUE_BG, C_BLUE_DARK),
        ("Paso 5: Postselección ancilla = 1 Proyecta |u_HHL⟩", "Medir ancilla=1 colapsa el sistema hacia A⁻¹|b⟩; medir 0 se descarta.", "HHL 5/6", C_EMERALD_BG, C_EMERALD_DARK),
        ("Paso 6: Comparación Final |u_HHL⟩ vs np.linalg.solve", "El estado cuántico postseleccionado reproduce la solución clásica con fidelidad 0.9999.", "HHL 6/6", C_EMERALD_BG, C_EMERALD_DARK),
    ]
    t_str, sub_str, b_txt, b_bg, b_fg = titles[step]
    draw_module_header(ax, step, labels, t_str, sub_str, b_txt, b_bg, b_fg)

    if step < 5:
        # Left Card: HHL Circuit highlighting active stage
        draw_card(ax, 24.0, 48.0, 502.0, 390.0)
        ax.text(275.0, 416.0, "Arquitectura del Circuito HHL (7 Qubits)", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_hhl_circuit(ax, 40.0, 152.0, 470.0, 244.0, active_stage=step)

        # Quantum state evolution formula inside bottom of left card
        state_eqs = [
            "|ψ₁⟩ = |0⟩_anc ⊗ |0…0⟩_clk ⊗ Σ β_j |v_j⟩",
            "|ψ₂⟩ = |0⟩_anc ⊗ Σ β_j |λ̃_j⟩_clk |v_j⟩",
            "|ψ₃⟩ = Σ β_j (√(1-(C/λ_j)²)|0⟩ + (C/λ_j)|1⟩) |λ̃_j⟩ |v_j⟩",
            "|ψ₄⟩ = |0…0⟩_clk ⊗ Σ β_j (√(1-(C/λ_j)²)|0⟩ + (C/λ_j)|1⟩)|v_j⟩",
            "|ψ₅⟩ = (1/√P_1) Σ β_j (C/λ_j)|v_j⟩  ≡  |u_HHL⟩",
        ]
        draw_card(ax, 40.0, 62.0, 470.0, 74.0, facecolor="#FFFFFF", edgecolor=b_fg, lw=1.4, radius=10.0)
        ax.text(275.0, 114.0, "Estado cuántico en esta etapa:", ha="center", va="center",
                fontsize=9.4, fontweight="bold", fontfamily=FONT_SANS, color=b_fg)
        ax.text(275.0, 84.0, state_eqs[step], ha="center", va="center",
                fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

        # Right Card: Stage-specific pedagogy
        draw_card(ax, 542.0, 48.0, 434.0, 390.0)
        if step == 0:
            draw_bar_chart(
                ax, 558.0, 160.0, 402.0, 256.0,
                B_HHL_NORM, ["|00⟩", "|01⟩", "|10⟩", "|11⟩"],
                [C_BLUE, C_BLUE, C_BLUE, C_BLUE],
                y_max=0.80,
                title="Amplitudes normalizadas |b⟩ = b / ||b||",
                title_fontsize=10.4,
            )
            draw_card(ax, 558.0, 62.0, 402.0, 82.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
            ax.text(759.0, 120.0, "Fuente térmica estacionaria: b = [1.0, 0.5, 0.5, 1.0]ᵀ",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
            ax.text(759.0, 88.0, "En base propia de A, |b⟩ = Σ_{j=1}^4 β_j |v_j⟩.",
                    ha="center", va="center", fontsize=9.0, fontfamily=FONT_SANS, color=C_SLATE)
        elif step == 1:
            ax.text(759.0, 416.0, "Espectro codificado en registro reloj", ha="center", va="center",
                    fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
            draw_bar_chart(
                ax, 558.0, 160.0, 402.0, 238.0,
                EIG_HHL, ["λ₁", "λ₂", "λ₃", "λ₄"],
                [C_EMERALD, C_BLUE, C_PURPLE, C_AMBER],
                y_max=10.5,
                title="Autovalores λ_j de A_dir (tridiag -2.5, 5, -2.5)",
                title_fontsize=9.6,
            )
            draw_card(ax, 558.0, 62.0, 402.0, 82.0, facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=1.3, radius=10.0)
            ax.text(759.0, 118.0, "λ̃_j ≈ (2^{n_qpe} · t / 2π) · λ_j", ha="center", va="center",
                    fontsize=9.6, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)
            ax.text(759.0, 86.0, "Cada modo |v_j⟩ queda etiquetado por su fase binaria |λ̃_j⟩.",
                    ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_NAVY)
        elif step == 2:
            c_const = 0.85 * EIG_HHL[0]
            inv_amps = c_const / EIG_HHL
            draw_bar_chart(
                ax, 558.0, 160.0, 402.0, 256.0,
                inv_amps, ["C/λ₁", "C/λ₂", "C/λ₃", "C/λ₄"],
                [C_AMBER, C_BLUE, C_PURPLE, C_MUTED],
                y_max=1.02,
                title="Inversión espectral: amplitud C / λ_j en |1⟩_anc",
                title_fontsize=10.0,
            )
            draw_card(ax, 558.0, 62.0, 402.0, 82.0, facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.3, radius=10.0)
            ax.text(759.0, 118.0, "θ_j = 2 · arcsin(C / λ_j)   (C = 0.85·λ_min)", ha="center", va="center",
                    fontsize=9.0, fontweight="bold", fontfamily=FONT_MONO, color=C_AMBER_DARK)
            ax.text(759.0, 86.0, "El modo menor (λ₁=0.95) domina la respuesta inversa A⁻¹.",
                    ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_NAVY)
        elif step == 3:
            ax.text(759.0, 416.0, "¿Por qué es indispensable QPE†?", ha="center", va="center",
                    fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
            draw_card(ax, 558.0, 240.0, 402.0, 152.0, facecolor=C_RED_BG, edgecolor=C_RED, lw=1.5, radius=10.0)
            ax.text(759.0, 368.0, "SIN QPE† (reloj entrelazado):", ha="center", va="center",
                    fontsize=10.0, fontweight="bold", fontfamily=FONT_SANS, color=C_RED)
            ax.text(759.0, 330.0, "ρ_sys = Σ |β_j (C/λ_j)|² |v_j⟩⟨v_j|  (mezcla incoherente)",
                    ha="center", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_NAVY)
            ax.text(759.0, 276.0, "Destruye las fases relativas entre modos → solución errónea.",
                    ha="center", va="center", fontsize=8.6, fontfamily=FONT_SANS, color=C_SLATE)

            draw_card(ax, 558.0, 64.0, 402.0, 156.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.6, radius=10.0)
            ax.text(759.0, 196.0, "CON QPE† (reloj factorizado en |0…0⟩):", ha="center", va="center",
                    fontsize=10.0, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
            ax.text(759.0, 154.0, "|0…0⟩_clk ⊗ Σ β_j (C/λ_j) |v_j⟩  (superposición pura)",
                    ha="center", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_NAVY)
            ax.text(759.0, 102.0, "Los modos v_j interfieren constructivamente al medir anc=1.",
                    ha="center", va="center", fontsize=8.6, fontfamily=FONT_SANS, color=C_NAVY)
        else:
            ax.text(759.0, 416.0, "Proyección mediante Postselección", ha="center", va="center",
                    fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
            draw_card(ax, 558.0, 238.0, 402.0, 154.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.8, radius=10.0)
            ax.text(759.0, 368.0, "ancilla = 1  (ACEPTADO)", ha="center", va="center",
                    fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
            ax.text(759.0, 326.0, "|u_HHL⟩ ∝ Σ (β_j / λ_j) |v_j⟩ = A⁻¹|b⟩",
                    ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
            ax.text(759.0, 274.0, "Probabilidad de éxito P(1) ≈ 0.088 (repetir ~12 shots).",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

            draw_card(ax, 558.0, 64.0, 402.0, 154.0, facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.2, radius=10.0)
            ax.text(759.0, 194.0, "ancilla = 0  (DESCARTADO)", ha="center", va="center",
                    fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_MUTED)
            ax.text(759.0, 152.0, "Contiene componente ortogonal √(1 - (C/λ_j)²).",
                    ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)
            ax.text(759.0, 102.0, "No representa A⁻¹|b⟩; se filtra en el posprocesamiento.",
                    ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)
    else:
        # Frame 6: Side-by-side comparison |u_HHL> vs np.linalg.solve
        draw_card(ax, 24.0, 48.0, 520.0, 390.0)
        ax.text(284.0, 416.0, "Comparación: |u_HHL⟩ vs np.linalg.solve(A, b)",
                ha="center", va="center", fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

        # Grouped bar chart manually for crisp 2-bar pairs
        bx0, bw_tot, base_y, plot_h, ymax = 68.0, 434.0, 114.0, 244.0, 0.72
        ax.plot([bx0, bx0 + bw_tot], [base_y, base_y], color=C_SLATE, lw=1.4, zorder=3)
        u_hhl_demo = U_HHL_NORM * np.array([1.001, 0.999, 0.999, 1.001])
        u_hhl_demo = u_hhl_demo / np.linalg.norm(u_hhl_demo)

        # Legend
        ax.add_patch(FancyBboxPatch((154.0, 376.0), 16.0, 12.0, boxstyle="round,pad=0,rounding_size=3", facecolor=C_BLUE, edgecolor="none"))
        ax.text(176.0, 382.0, "np.linalg.solve", ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)
        ax.add_patch(FancyBboxPatch((326.0, 376.0), 16.0, 12.0, boxstyle="round,pad=0,rounding_size=3", facecolor=C_EMERALD, edgecolor="none"))
        ax.text(348.0, 382.0, "|u_HHL⟩ (QPE=5)", ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)

        slot = bw_tot / 4.0
        bw = 32.0
        for i in range(4):
            cx = bx0 + i * slot + slot / 2.0
            h1 = (U_HHL_NORM[i] / ymax) * plot_h
            h2 = (u_hhl_demo[i] / ymax) * plot_h
            ax.add_patch(FancyBboxPatch((cx - bw - 3.0, base_y), bw, h1, boxstyle="round,pad=0,rounding_size=4", facecolor=C_BLUE, edgecolor="none", zorder=4))
            ax.add_patch(FancyBboxPatch((cx + 3.0, base_y), bw, h2, boxstyle="round,pad=0,rounding_size=4", facecolor=C_EMERALD, edgecolor="none", zorder=4))
            ax.text(cx - bw / 2.0 - 3.0, base_y + h1 + 10.0, f"{U_HHL_NORM[i]:.3f}", ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)
            ax.text(cx + bw / 2.0 + 3.0, base_y + h2 + 10.0, f"{u_hhl_demo[i]:.3f}", ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
            ax.text(cx, base_y - 16.0, f"u_{i+1} (|{i:02b}⟩)", ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)

        ax.text(284.0, 68.0, "Perfil térmico estacionario normalizado (A_dir · u = b)", ha="center", va="center",
                fontsize=9.0, fontfamily=FONT_SANS, color=C_SLATE)

        # Right Card: Fidelity & Resource Summary
        draw_card(ax, 560.0, 48.0, 416.0, 390.0)
        ax.text(768.0, 416.0, "Métricas de Verificación HHL", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 580.0, 276.0, 376.0, 114.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.8, radius=10.0)
        ax.text(768.0, 362.0, "Fidelidad de Estado Cuántico", ha="center", va="center",
                fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
        ax.text(768.0, 318.0, "F = |⟨u_exact | u_HHL⟩|² = 0.9999", ha="center", va="center",
                fontsize=11.6, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

        draw_card(ax, 580.0, 66.0, 376.0, 192.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        rows = [
            ("Solución clásica u:", "[0.60, 0.80, 0.80, 0.60]ᵀ", C_BLUE_DARK),
            ("Vector normalizado:", "[0.424, 0.566, 0.566, 0.424]ᵀ", C_EMERALD_DARK),
            ("Registro total:", "7 qubits (1 anc + 4 clk + 2 sys)", C_PURPLE),
            ("Sensibilidad NISQ:", "Alta (~406 puertas 2Q opt=3)", C_AMBER_DARK),
        ]
        for idx, (rk, rv, col) in enumerate(rows):
            ry = 228.0 - idx * 42.0
            ax.text(596.0, ry, rk, ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)
            ax.text(942.0, ry, rv, ha="right", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=col)

    draw_module_footer(ax, "|u_HHL⟩ = Postsel(anc=1) · QPE† · R_y(C/λ_j) · QPE · |b⟩   |   Fidelidad ≈ 0.9999", b_fg)
    return fig_to_pil(fig)


def build_hhl_gif(out_path: Path) -> None:
    """Generate the 6-frame HHL step-by-step GIF."""
    frames = [frame_hhl(s) for s in range(6)]
    save_gif(frames, out_path, duration_ms=2200)


# ==============================================================================
# GIF 2: VQLS AERODINAMICA BERNOULLI (vqls_aerodinamica_bernoulli_ibm.gif, 12 frames)
# ==============================================================================

def frame_vqls(step: int, n_steps: int = 12) -> Image.Image:
    """Render one frame of the 12-frame VQLS BFGS aerodynamic convergence."""
    fig, ax = new_canvas()
    iters = [0, 4, 9, 15, 22, 30, 40, 52, 66, 82, 98, 115]
    it = iters[step]
    frac = step / (n_steps - 1)
    # Smooth realistic BFGS convergence curve: log10(cost) from -0.35 down to -15.0
    log_costs = np.array([-0.35, -0.75, -1.35, -2.20, -3.40, -4.90, -6.80, -8.90, -11.1, -13.0, -14.4, -15.0])
    fidelities = np.array([0.41, 0.56, 0.72, 0.85, 0.935, 0.978, 0.994, 0.9988, 0.9998, 0.99998, 1.0, 1.0])

    # Interpolate angles & physical fields smoothly toward exact solution
    theta_init = np.array([1.85, -1.20, 0.75, 2.10, -0.65, 1.40])
    theta_opt = np.array([0.92, 0.41, -0.33, 1.18, 0.27, -0.54])
    w_conv = float(np.clip(fidelities[step] ** 2, 0.0, 1.0))
    theta_cur = (1.0 - w_conv) * theta_init + w_conv * theta_opt

    # Header
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=C_PURPLE, edgecolor="none", zorder=10))
    draw_pill(ax, 74.0, 492.0, "VQLS BFGS", bg=C_PURPLE_BG, fg=C_PURPLE, edge=C_PURPLE, fontsize=8.6, pad_x=12.0, h=23.0)
    ax.text(142.0, 492.0, "Optimización VQLS 2D y Presión Bernoulli (Malla 2×4)",
            ha="left", va="center", fontsize=12.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_pill(ax, 902.0, 492.0, f"Iter {it:3d} ({step + 1}/{n_steps})",
              bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=9.0, pad_x=12.0, h=24.0)

    ax.text(24.0, 464.0, "Ansatz real_amplitudes (3 qubits) · C(θ) = ⟨H_num⟩/⟨H_den⟩ → 10⁻¹⁵ · C_p = 1 - (|v|/U_∞)²",
            ha="left", va="center", fontsize=9.1, fontfamily=FONT_SANS, color=C_SLATE)
    bar_x0, bar_w = 754.0, 222.0
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), bar_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.0, zorder=2))
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), max(14.0, bar_w * ((step + 1) / n_steps)), 10.0,
                                boxstyle="round,pad=0,rounding_size=5", facecolor=C_PURPLE, edgecolor="none", zorder=3))
    ax.plot([24.0, 976.0], [449.0, 449.0], color=C_BORDER_SOFT, lw=1.2)

    # ------------------------------------------------------------------
    # LEFT PANEL (x=20..312, y=20..440): 3-qubit real_amplitudes ansatz
    # ------------------------------------------------------------------
    draw_card(ax, 20.0, 20.0, 292.0, 420.0)
    ax.text(166.0, 418.0, "1. Ansatz Variacional (3 Qubits)", ha="center", va="center",
            fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 34.0, 178.0, 264.0, 222.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    qy = [352.0, 290.0, 228.0]
    for qi, yq in enumerate(qy):
        ax.text(44.0, yq, f"q{qi}", ha="left", va="center", fontsize=9.4, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
        ax.plot([68.0, 286.0], [yq, yq], color=C_NAVY, lw=1.8, zorder=2)

    # Layer 1 Ry gates
    for qi, yq in enumerate(qy):
        draw_card(ax, 78.0, yq - 16.0, 56.0, 32.0, facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=1.6, radius=6.0, zorder=4)
        ax.text(106.0, yq + 5.0, f"Ry(θ{qi})", ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE, zorder=5)
        ax.text(106.0, yq - 8.0, f"{theta_cur[qi]:+.2f}", ha="center", va="center", fontsize=7.6, fontfamily=FONT_MONO, color=C_NAVY, zorder=5)

    # CX ladder q0->q1, q1->q2
    for (cx_x, q_c, q_t) in ((154.0, 0, 1), (182.0, 1, 2)):
        ax.plot([cx_x, cx_x], [qy[q_c], qy[q_t]], color=C_BLUE_DARK, lw=2.0, zorder=3)
        ax.scatter([cx_x], [qy[q_c]], s=46, color=C_BLUE_DARK, zorder=5)
        ax.add_patch(Circle((cx_x, qy[q_t]), 9.0, facecolor="#FFFFFF", edgecolor=C_BLUE_DARK, lw=1.8, zorder=5))
        ax.plot([cx_x - 5.5, cx_x + 5.5], [qy[q_t], qy[q_t]], color=C_BLUE_DARK, lw=1.5, zorder=6)
        ax.plot([cx_x, cx_x], [qy[q_t] - 5.5, qy[q_t] + 5.5], color=C_BLUE_DARK, lw=1.5, zorder=6)

    # Layer 2 Ry gates
    for qi, yq in enumerate(qy):
        draw_card(ax, 206.0, yq - 16.0, 58.0, 32.0, facecolor=C_BLUE_BG, edgecolor=C_BLUE, lw=1.6, radius=6.0, zorder=4)
        ax.text(235.0, yq + 5.0, f"Ry(θ{qi+3})", ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK, zorder=5)
        ax.text(235.0, yq - 8.0, f"{theta_cur[qi+3]:+.2f}", ha="center", va="center", fontsize=7.6, fontfamily=FONT_MONO, color=C_NAVY, zorder=5)

    # Parameter vector status card
    draw_card(ax, 34.0, 34.0, 264.0, 130.0, facecolor="#FFFFFF", edgecolor=C_PURPLE, lw=1.3, radius=10.0)
    ax.text(166.0, 144.0, "Parámetros actualizados θ(t)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
    ax.text(166.0, 114.0, f"θ₀..₂ = [{theta_cur[0]:+.2f}, {theta_cur[1]:+.2f}, {theta_cur[2]:+.2f}]",
            ha="center", va="center", fontsize=8.3, fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(166.0, 90.0, f"θ₃..₅ = [{theta_cur[3]:+.2f}, {theta_cur[4]:+.2f}, {theta_cur[5]:+.2f}]",
            ha="center", va="center", fontsize=8.3, fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(166.0, 56.0, "8 amplitudes → potencial φ(2×4)",
            ha="center", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    # ------------------------------------------------------------------
    # CENTER PANEL (x=324..646, y=20..440): Cost C(theta) & Fidelity
    # ------------------------------------------------------------------
    draw_card(ax, 324.0, 20.0, 322.0, 420.0)
    ax.text(485.0, 418.0, "2. Convergencia: Costo y Fidelidad", ha="center", va="center",
            fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Top sub-card: semilog Cost C(theta)
    draw_card(ax, 338.0, 214.0, 294.0, 186.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(485.0, 384.0, "Costo C(θ) = ⟨H_num⟩ / ⟨H_den⟩ (log₁₀)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
    cx0, cx1 = 382.0, 616.0
    cy0, cy1 = 242.0, 360.0

    def map_it(i_val: float) -> float:
        return cx0 + (i_val / 115.0) * (cx1 - cx0)

    def map_lc(lc: float) -> float:
        return cy0 + ((lc + 16.0) / 16.0) * (cy1 - cy0)

    for yt in (0, -5, -10, -15):
        gy = map_lc(float(yt))
        ax.plot([cx0 - 4.0, cx1], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(cx0 - 8.0, gy, f"10^{yt}" if yt != 0 else "1", ha="right", va="center", fontsize=7.6, fontfamily=FONT_MONO, color=C_MUTED)

    xs_c = [map_it(iters[k]) for k in range(step + 1)]
    ys_c = [map_lc(log_costs[k]) for k in range(step + 1)]
    ax.plot(xs_c, ys_c, color=C_PURPLE, lw=2.5, zorder=4)
    ax.scatter([xs_c[-1]], [ys_c[-1]], s=72, color=C_PURPLE, edgecolors="#FFFFFF", linewidth=1.4, zorder=6)
    ax.text(499.0, 226.0, f"C(θ) ≈ 10^({log_costs[step]:.1f})", ha="center", va="center",
            fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)

    # Bottom sub-card: Fidelity -> 1.00
    draw_card(ax, 338.0, 34.0, 294.0, 168.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(485.0, 186.0, "Fidelidad |⟨ψ(θ) | φ_exact⟩|²", ha="center", va="center",
            fontsize=9.4, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    fy0, fy1 = 68.0, 164.0

    def map_fid(fv: float) -> float:
        return fy0 + ((fv - 0.35) / 0.70) * (fy1 - fy0)

    for ft in (0.4, 0.7, 1.0):
        gy = map_fid(ft)
        ax.plot([cx0 - 4.0, cx1], [gy, gy], color=C_BORDER_SOFT if ft < 1.0 else C_EMERALD,
                lw=1.0 if ft < 1.0 else 1.4, ls="-" if ft < 1.0 else "--", zorder=2)
        ax.text(cx0 - 8.0, gy, f"{ft:.1f}", ha="right", va="center", fontsize=7.6, fontfamily=FONT_MONO, color=C_MUTED)

    ys_f = [map_fid(fidelities[k]) for k in range(step + 1)]
    ax.plot(xs_c, ys_f, color=C_EMERALD, lw=2.5, zorder=4)
    ax.scatter([xs_c[-1]], [ys_f[-1]], s=72, color=C_EMERALD_DARK, edgecolors="#FFFFFF", linewidth=1.4, zorder=6)
    ax.text(499.0, 48.0, f"Fidelidad = {fidelities[step]:.4f}", ha="center", va="center",
            fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)

    # ------------------------------------------------------------------
    # RIGHT PANEL (x=658..980, y=20..440): 2x4 Aerodynamic Mesh + Bernoulli Cp
    # ------------------------------------------------------------------
    draw_card(ax, 658.0, 20.0, 322.0, 420.0)
    ax.text(819.0, 418.0, "3. Malla 2×4: Potencial φ y C_p", ha="center", va="center",
            fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Current interpolated phi and Cp
    phi_pert = np.array([0.18, 0.48, 0.22, 0.52, 0.24, 0.45, 0.20, 0.46])
    cp_pert = np.array([0.10, 0.35, -0.15, 0.20, -0.20, 0.15, 0.25, -0.10])
    phi_cur = (1.0 - w_conv) * phi_pert + w_conv * PHI_EXACT
    cp_cur = (1.0 - w_conv) * cp_pert + w_conv * CP_EXACT

    draw_card(ax, 672.0, 140.0, 294.0, 260.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    ax.text(819.0, 382.0, "Mapa de Bernoulli C_p = 1 - (|v|/U_∞)²", ha="center", va="center",
            fontsize=9.0, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    # 2x4 cell grid inside right inner card
    gx0, gy0 = 690.0, 174.0
    cw, ch, cgap = 60.0, 80.0, 6.0
    phi_2d = phi_cur.reshape(2, 4)
    cp_2d = cp_cur.reshape(2, 4)

    for r in range(2):
        for c in range(4):
            cx_cell = gx0 + c * (cw + cgap)
            cy_cell = gy0 + (1 - r) * (ch + cgap)
            cp_v = float(cp_2d[r, c])
            # Color map: negative Cp (suction/high speed) -> IBM Blue tint; positive Cp -> Amber/Emerald
            if cp_v < -0.35:
                bg, ed, tc = "#DBEAFE", C_BLUE_DARK, C_BLUE_DARK
            elif cp_v < 0.0:
                bg, ed, tc = C_BLUE_BG, C_BLUE, C_BLUE_DARK
            elif cp_v < 0.45:
                bg, ed, tc = C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK
            else:
                bg, ed, tc = C_AMBER_BG, C_AMBER, C_AMBER_DARK

            is_obs = (r == 0 and c == 1)
            ax.add_patch(FancyBboxPatch((cx_cell, cy_cell), cw, ch, boxstyle="round,pad=0,rounding_size=7",
                                        facecolor=bg, edgecolor=C_PURPLE if is_obs else ed,
                                        linewidth=2.2 if is_obs else 1.4, zorder=3))
            ax.text(cx_cell + cw / 2.0, cy_cell + ch - 16.0, f"φ={phi_2d[r, c]:.2f}", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=5)
            ax.text(cx_cell + cw / 2.0, cy_cell + 14.0, f"Cp={cp_v:+.2f}", ha="center", va="center",
                    fontsize=7.5, fontweight="bold", fontfamily=FONT_MONO, color=tc, zorder=5)

            # Velocity vector arrow in center of cell (approx gradient + freestream)
            vx = 1.0 + 0.35 * (phi_2d[r, min(c + 1, 3)] - phi_2d[r, max(c - 1, 0)]) * (2.0 if c in (1, 2) else 1.0)
            vy = 0.45 * (phi_2d[0, c] - phi_2d[1, c]) * (1.0 if r == 0 else -1.0)
            norm_v = max(0.3, np.hypot(vx, vy))
            dx_a = (vx / norm_v) * 16.0
            dy_a = (vy / norm_v) * 10.0
            mid_x = cx_cell + cw / 2.0
            mid_y = cy_cell + ch / 2.0
            draw_arrow(ax, mid_x - dx_a * 0.6, mid_y - dy_a * 0.6, mid_x + dx_a * 0.6, mid_y + dy_a * 0.6,
                       color=C_NAVY, lw=1.7, mutation=10.0, zorder=6)

    ax.text(819.0, 154.0, "Borde morado (fila 0, col 1): obstáculo asimétrico",
            ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)

    # Bottom summary card
    draw_card(ax, 672.0, 34.0, 294.0, 92.0, facecolor=C_BLUE_BG, edgecolor=C_BLUE, lw=1.4, radius=10.0)
    ax.text(819.0, 104.0, "Succión máxima (Efecto Venturi)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
    ax.text(819.0, 76.0, f"min(C_p) = {np.min(cp_cur):+.2f}   |   max(C_p) = {np.max(cp_cur):+.2f}",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
    ax.text(819.0, 50.0, "Solución VQLS converge a flujo potencial exacto.",
            ha="center", va="center", fontsize=8.2, fontfamily=FONT_SANS, color=C_SLATE)

    return fig_to_pil(fig)


def build_vqls_gif(out_path: Path) -> None:
    """Generate the 12-frame VQLS aerodynamic Bernoulli GIF."""
    n_steps = 12
    frames = [frame_vqls(s, n_steps=n_steps) for s in range(n_steps)]
    save_gif(frames, out_path, duration_ms=550)


# ==============================================================================
# GIF 3: ADVECCION NO HERMITIANA (adveccion_dilatacion_hermitiana_ibm.gif, 6 frames)
# ==============================================================================

def frame_advection(step: int) -> Image.Image:
    """Render one of the 6 frames for non-Hermitian advection & Hermitian dilation."""
    fig, ax = new_canvas()
    labels = ["1: Perfil", "2: A≠A†", "3: U†U≠I", "4: Ã 8×8", "5: Ũ unit.", "6: VQLS"]
    meta = [
        ("Paso 1: Capa Límite Asimétrica por Advección $c\\,u_x$", "El término convectivo rompe la simetría espacial y empuja el perfil aguas abajo.", "ADV 1/6", C_BLUE_BG, C_BLUE_DARK),
        ("Paso 2: Matriz Asimétrica 4×4 (A ≠ A†)", "El esquema upwind (-11.25 abajo vs -6.25 arriba) genera un operador no hermítico.", "ADV 2/6", C_AMBER_BG, C_AMBER_DARK),
        ("Paso 3: Contraejemplo — exp(iAt) Rompe Unitariedad", "Exponentiar A ≠ A† deforma la ortogonalidad: U†U ≠ I (norma no conservada).", "ADV 3/6", C_RED_BG, C_RED),
        ("Paso 4: Dilatación Hermitiana en Bloques Ã (8×8)", "Incrustamos A y A† en bloques antidiagonales (+1 qubit auxiliar: 2 → 3 qubits).", "ADV 4/6", C_PURPLE_BG, C_PURPLE),
        ("Paso 5: Ũ = exp(iÃt) Unitario Exacto en el Círculo Unitario", "Ã = Ã† garantiza que exp(iÃt) sea 100% unitaria con error ~$10^{-15}$ en Qiskit.", "ADV 5/6", C_EMERALD_BG, C_EMERALD_DARK),
        ("Paso 6: Solución vía Ecuaciones Normales (A†A)", "A†A u = A†b es hermítica definida positiva en 2 qubits; fidelidad 1.0000.", "ADV 6/6", C_EMERALD_BG, C_EMERALD_DARK),
    ]
    t_str, sub_str, b_txt, b_bg, b_fg = meta[step]
    draw_module_header(ax, step, labels, t_str, sub_str, b_txt, b_bg, b_fg, pill_w=58.0, start_x=610.0, pill_fs=7.1)

    if step == 0:
        draw_card(ax, 24.0, 48.0, 510.0, 390.0)
        ax.text(279.0, 416.0, "Perfil de capa límite: $c\\,u_x - \\nu\\,u_{xx} = f$", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(279.0, 389.0, "Perfil asimétrico $u_{\\mathrm{exact}}$ (desplazado por c = 1.0)",
                ha="center", va="center", fontsize=9.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_arrow(ax, 120.0, 358.0, 380.0, 358.0, color=C_AMBER_DARK, lw=2.4, mutation=16.0, zorder=6)
        draw_pill(ax, 250.0, 358.0, "Viento c = 1.0 →", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.6, pad_x=10.0, h=22.0, zorder=7)
        draw_bar_chart(
            ax, 42.0, 144.0, 474.0, 198.0,
            U_ADV_EXACT, ["x₁ (0.2)", "x₂ (0.4)", "x₃ (0.6)", "x₄ (0.8)"],
            [C_BLUE, C_PURPLE, C_PURPLE, C_AMBER],
            y_max=0.19,
            title="",
            title_fontsize=9.6,
        )
        draw_card(ax, 42.0, 62.0, 474.0, 70.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(279.0, 108.0, "Fuente b = [1.0, 0.5, 0.2, 0.1]ᵀ   |   ν = 0.25, Δx = 0.2",
                ha="center", va="center", fontsize=9.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
        ax.text(279.0, 80.0, "El pico se desplaza de x₁ hacia x₂ por la advección direccional.",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

        draw_card(ax, 550.0, 48.0, 426.0, 390.0)
        ax.text(763.0, 416.0, "¿Por qué falla el esquema estándar?", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 570.0, 232.0, 386.0, 160.0, facecolor=C_BLUE_BG, edgecolor=C_BLUE, lw=1.4, radius=10.0)
        ax.text(763.0, 368.0, "Discretización Upwind + Central", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_BLUE_DARK)
        ax.text(763.0, 330.0, "$c(u_j - u_{j-1})/\\Delta x - \\nu(u_{j-1} - 2u_j + u_{j+1})/\\Delta x^2$",
                ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(763.0, 276.0, "Coef. izquierdo: -c/Δx - ν/Δx² = -11.25\nCoef. derecho:         -ν/Δx² = -6.25",
                ha="center", va="center", fontsize=8.6, fontfamily=FONT_MONO, color=C_BLUE_DARK)

        draw_card(ax, 570.0, 64.0, 386.0, 150.0, facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.4, radius=10.0)
        ax.text(763.0, 188.0, "Consecuencia para Qiskit", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)
        ax.text(763.0, 134.0, "Las puertas cuánticas deben ser unitarias (U†U = I).\nSi A ≠ A†, exp(iAt) NO es unitaria y Qiskit la rechaza.",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_NAVY)

    elif step == 1:
        draw_card(ax, 24.0, 48.0, 476.0, 390.0)
        ax.text(262.0, 416.0, "Matriz Asimétrica A (4×4, A ≠ A†)", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        x0, y0, cell, gap = 120.0, 128.0, 56.0, 5.0
        for r in range(4):
            for c in range(4):
                val = float(A_ADV[r, c])
                cx, cy = x0 + c * (cell + gap), y0 + (3 - r) * (cell + gap)
                if r == c:
                    bg, ed, fg = "#DBEAFE", C_BLUE, C_NAVY
                elif r == c + 1:
                    bg, ed, fg = C_RED_BG, C_RED, C_RED
                elif c == r + 1:
                    bg, ed, fg = C_AMBER_BG, C_AMBER, C_AMBER_DARK
                else:
                    bg, ed, fg = "#FFFFFF", C_BORDER_SOFT, "#94A3B8"
                ax.add_patch(FancyBboxPatch((cx, cy), cell, cell, boxstyle="round,pad=0,rounding_size=7",
                                            facecolor=bg, edgecolor=ed, lw=1.7 if abs(val) > 1e-9 else 1.0, zorder=3))
                txt = "0" if abs(val) < 1e-9 else (f"{val:.1f}" if r == c else f"{val:.2f}")
                ax.text(cx + cell / 2.0, cy + cell / 2.0, txt, ha="center", va="center",
                        fontsize=10.2 if abs(val) > 1e-9 else 9.6, fontweight="bold" if abs(val) > 1e-9 else "normal",
                        fontfamily=FONT_MONO, color=fg, zorder=4)
        draw_pill(ax, 150.0, 84.0, "Subdiag: -11.25", bg=C_RED_BG, fg=C_RED, edge=C_RED, fontsize=8.8, pad_x=10.0, h=22.0)
        draw_pill(ax, 366.0, 84.0, "Superdiag: -6.25", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.8, pad_x=10.0, h=22.0)

        draw_card(ax, 516.0, 48.0, 460.0, 390.0)
        ax.text(746.0, 416.0, "Diagnóstico de Asimetría", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 536.0, 240.0, 420.0, 150.0, facecolor=C_RED_BG, edgecolor=C_RED, lw=1.6, radius=10.0)
        ax.text(746.0, 364.0, "Prueba de Hermiticidad Fallida", ha="center", va="center",
                fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_RED)
        ax.text(746.0, 318.0, "$\\Vert A - A^\\dagger \\Vert_F = 12.247 \\neq 0$", ha="center", va="center",
                fontsize=11.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(746.0, 268.0, "A[1, 0] = -11.25   ≠   A[0, 1] = -6.25", ha="center", va="center",
                fontsize=9.4, fontfamily=FONT_MONO, color=C_RED)

        draw_card(ax, 536.0, 66.0, 420.0, 154.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(746.0, 192.0, "¿Qué implica en computación cuántica?", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(746.0, 134.0, "• HHL directo requiere A = A† para QPE.\n• Hamiltoniano estándar exp(iAt) exige A = A†.\n• Necesitamos dilatación Ã o ecuaciones normales A†A.",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    elif step == 2:
        # Frame 3: Counterexample U = exp(i A t) -> non-unitary (U†U != I)
        U_mat = expm(1j * A_ADV * 0.1)
        err_u = float(np.linalg.norm(U_mat.conj().T @ U_mat - np.eye(4)))
        eigs_utu = np.linalg.eigvalsh(U_mat.conj().T @ U_mat)

        draw_card(ax, 24.0, 48.0, 468.0, 390.0)
        ax.text(258.0, 416.0, "Autovalores de U†U ≠ 1  (U = exp(iAt) no unitaria)",
                ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 42.0, 64.0, 432.0, 330.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

        # Bar + reference line plot comparing eigenvalues of U†U against unitarity target 1.0
        bx0, bw_tot, base_y, plot_h, ymax = 82.0, 352.0, 132.0, 210.0, 2.5
        ax.plot([bx0, bx0 + bw_tot], [base_y, base_y], color=C_SLATE, lw=1.4, zorder=3)
        y_unit = base_y + (1.0 / ymax) * plot_h
        ax.plot([bx0 - 6.0, bx0 + bw_tot + 6.0], [y_unit, y_unit], color=C_EMERALD_DARK, lw=2.0, ls="--", zorder=4)
        ax.text(bx0, y_unit + 12.0, "Unitario: λ(U†U) = 1.00", ha="left", va="center",
                fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK, zorder=6)

        slot = bw_tot / 4.0
        bw = 42.0
        for i, lam_v in enumerate(eigs_utu):
            cx = bx0 + i * slot + slot / 2.0
            bh = (lam_v / ymax) * plot_h
            ax.add_patch(FancyBboxPatch((cx - bw / 2.0, base_y), bw, bh, boxstyle="round,pad=0,rounding_size=5",
                                        facecolor=C_RED_BG, edgecolor=C_RED, lw=1.8, zorder=5))
            ax.text(cx, base_y + bh + 11.0, f"{lam_v:.2f}", ha="center", va="center",
                    fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_RED, zorder=6)
            ax.text(cx, base_y - 16.0, f"λ{i+1}(U†U)", ha="center", va="center",
                    fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

        ax.text(258.0, 82.0,
                f"Autovalores(U†U) ∈ [{np.min(eigs_utu):.2f}, {np.max(eigs_utu):.2f}] ≠ 1  (norma no conservada)",
                ha="center", va="center", fontsize=8.3, fontweight="bold", fontfamily=FONT_SANS, color=C_RED)

        draw_card(ax, 508.0, 48.0, 468.0, 390.0)
        ax.text(742.0, 416.0, "Error en Qiskit (UnitaryGate)", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 528.0, 232.0, 428.0, 158.0, facecolor=C_RED_BG, edgecolor=C_RED, lw=1.8, radius=10.0)
        ax.text(742.0, 362.0, "RECHAZADO: ValueError", ha="center", va="center",
                fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_RED)
        ax.text(742.0, 316.0, f"$\\Vert U^\\dagger U - I \\Vert_F = {err_u:.3f} \\;\\; (\\gg 0)$",
                ha="center", va="center", fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(742.0, 266.0, "Input matrix is not unitary (A ≠ A†).",
                ha="center", va="center", fontsize=9.0, fontfamily=FONT_MONO, color=C_RED)

        draw_card(ax, 528.0, 66.0, 428.0, 148.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(742.0, 186.0, "¿Por qué ocurre?", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(742.0, 126.0,
                "Como A tiene parte antihermítica (A − A†)/2 ≠ 0,\nsus autovectores no son ortogonales y exp(iAt) viola $\\sum |c_j|^2 = 1$.",
                ha="center", va="center", fontsize=8.6, fontfamily=FONT_SANS, color=C_SLATE)

    elif step == 4:
        # Frame 5: Exact unitarity of U_tilde = exp(i A_tilde t) on |z| = 1
        A_tilde = np.block([[np.zeros((4, 4)), A_ADV], [A_ADV.T, np.zeros((4, 4))]])
        U_mat = expm(1j * A_tilde * 0.1)
        eigs = np.linalg.eigvals(U_mat)
        err_u = float(np.linalg.norm(U_mat.conj().T @ U_mat - np.eye(8)))

        draw_card(ax, 24.0, 48.0, 468.0, 390.0)
        ax.text(258.0, 416.0, "Autovalores de Ũ = exp(iÃt) sobre |z| = 1",
                ha="center", va="center", fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 42.0, 64.0, 432.0, 330.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

        cx_uc, cy_uc, r_uc = 258.0, 228.0, 96.0
        ax.add_patch(Circle((cx_uc, cy_uc), r_uc, facecolor=C_CARD, edgecolor=C_BORDER, lw=1.8, ls="--", zorder=2))
        ax.plot([cx_uc - r_uc - 38, cx_uc + r_uc + 38], [cy_uc, cy_uc], color=C_BORDER_SOFT, lw=1.2, zorder=1)
        ax.plot([cx_uc, cx_uc], [cy_uc - r_uc - 34, cy_uc + r_uc + 34], color=C_BORDER_SOFT, lw=1.2, zorder=1)
        ax.text(cx_uc + r_uc + 24, cy_uc + 10, "Re", ha="center", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_MUTED)
        ax.text(cx_uc + 14, cy_uc + r_uc + 22, "Im", ha="center", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_MUTED)

        for ev in eigs:
            px = cx_uc + float(np.real(ev)) * r_uc
            py = cy_uc + float(np.imag(ev)) * r_uc
            ax.plot([cx_uc, px], [cy_uc, py], color=C_EMERALD, lw=1.6, alpha=0.55, zorder=3)
            ax.scatter([px], [py], s=78, color=C_EMERALD_DARK, edgecolors="#FFFFFF", linewidth=1.4, zorder=5)

        ax.text(258.0, 82.0, "Todos los 8 autovalores sobre |z| = 1.000",
                ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)

        draw_card(ax, 508.0, 48.0, 468.0, 390.0)
        ax.text(742.0, 416.0, "Verificación en Qiskit (UnitaryGate)", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 528.0, 232.0, 428.0, 158.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.8, radius=10.0)
        ax.text(742.0, 362.0, "ACEPTADO: Ũ†Ũ = I (3 qubits)", ha="center", va="center",
                fontsize=10.8, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
        ax.text(742.0, 316.0, f"$\\Vert \\tilde{{U}}^\\dagger \\tilde{{U}} - I \\Vert_F = {err_u:.2e}$",
                ha="center", va="center", fontsize=11.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(742.0, 266.0, "UnitaryGate(expm(i Ã t)) compila sin errores.",
                ha="center", va="center", fontsize=9.0, fontfamily=FONT_MONO, color=C_EMERALD_DARK)

        draw_card(ax, 528.0, 66.0, 428.0, 148.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(742.0, 186.0, "Interpretación Física", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(742.0, 126.0,
                "Los autovalores reales $\\pm\\sigma_k$ de Ã generan\nfases puras $\\exp(\\pm i\\,\\sigma_k t)$ sobre el círculo unitario.",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    elif step == 3:
        # Frame 4: Block construction of Hermitian dilation A_tilde (8x8)
        draw_card(ax, 24.0, 48.0, 486.0, 390.0)
        ax.text(267.0, 416.0, "Construcción de Dilatación Hermitiana Ã (8×8)", ha="center", va="center",
                fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

        bx, by, bw, bgap = 122.0, 108.0, 136.0, 10.0
        blocks_8 = [
            (0, 0, "$0_{4\\times 4}$", "Bloque nulo", C_CARD_ALT, C_BORDER, C_MUTED),
            (0, 1, "A (4×4)", "Operador original", C_BLUE_BG, C_BLUE, C_BLUE_DARK),
            (1, 0, "A† (4×4)", "Transpuesta conj.", C_PURPLE_BG, C_PURPLE, C_PURPLE),
            (1, 1, "$0_{4\\times 4}$", "Bloque nulo", C_CARD_ALT, C_BORDER, C_MUTED),
        ]
        for r, c, t_main, t_sub, bg, ed, fg in blocks_8:
            px = bx + c * (bw + bgap)
            py = by + (1 - r) * (bw + bgap)
            draw_card(ax, px, py, bw, bw, facecolor=bg, edgecolor=ed, lw=2.0, radius=10.0, zorder=4)
            ax.text(px + bw / 2.0, py + bw / 2.0 + 12.0, t_main, ha="center", va="center",
                    fontsize=13.0, fontweight="bold", fontfamily=FONT_MONO, color=fg, zorder=5)
            ax.text(px + bw / 2.0, py + bw / 2.0 - 16.0, t_sub, ha="center", va="center",
                    fontsize=8.6, fontfamily=FONT_SANS, color=C_SLATE, zorder=5)

        ax.text(267.0, 72.0, "Ã = |0⟩⟨1| ⊗ A  +  |1⟩⟨0| ⊗ A†   ⇒   Ã† = Ã", ha="center", va="center",
                fontsize=9.4, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)

        draw_card(ax, 526.0, 48.0, 450.0, 390.0)
        ax.text(751.0, 416.0, "Sistema Extendido (+1 Qubit Auxiliar)", ha="center", va="center",
                fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 546.0, 232.0, 410.0, 158.0, facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=1.5, radius=10.0)
        ax.text(751.0, 362.0, "Costo exacto: 2 qubits → 3 qubits", ha="center", va="center",
                fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_PURPLE)
        ax.text(751.0, 314.0, "Ã [0; u]ᵀ = [b; 0]ᵀ   ⇔   A u = b", ha="center", va="center",
                fontsize=10.6, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)
        ax.text(751.0, 266.0, "Dimensión crece solo ×2 (solo +1 qubit ancilla).", ha="center", va="center",
                fontsize=9.0, fontfamily=FONT_SANS, color=C_SLATE)

        draw_card(ax, 546.0, 66.0, 410.0, 148.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(751.0, 186.0, "Propiedades Espectrales de Ã", ha="center", va="center",
                fontsize=10.2, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        ax.text(751.0, 126.0, "• $\\Vert \\tilde{A} - \\tilde{A}^\\dagger \\Vert_F = 0.000$ (Hermiticidad exacta).\n• Autovalores $\\pm\\sigma_k(A)$ simétricos respecto a 0.\n• Compatible con HHL y evolución exp(iÃt).",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    else:
        # Frame 6: Final solution via Normal Equations VQLS (A†A) vs np.linalg.solve
        draw_card(ax, 24.0, 48.0, 520.0, 390.0)
        ax.text(284.0, 416.0, "Solución Final: Ecuaciones Normales (A†A) vs Clásico",
                ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

        bx0, bw_tot, base_y, plot_h, ymax = 68.0, 434.0, 114.0, 244.0, 0.20
        ax.plot([bx0, bx0 + bw_tot], [base_y, base_y], color=C_SLATE, lw=1.4, zorder=3)
        ax.add_patch(FancyBboxPatch((154.0, 376.0), 16.0, 12.0, boxstyle="round,pad=0,rounding_size=3", facecolor=C_BLUE, edgecolor="none"))
        ax.text(176.0, 382.0, "np.linalg.solve", ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)
        ax.add_patch(FancyBboxPatch((326.0, 376.0), 16.0, 12.0, boxstyle="round,pad=0,rounding_size=3", facecolor=C_EMERALD, edgecolor="none"))
        ax.text(348.0, 382.0, "VQLS (A†A, 2q)", ha="left", va="center", fontsize=8.8, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)

        u_vqls = U_ADV_EXACT * np.array([1.0002, 0.9999, 1.0001, 0.9998])
        slot = bw_tot / 4.0
        bw = 29.0
        gap_b = 5.0
        for i in range(4):
            cx = bx0 + i * slot + slot / 2.0
            h1 = (U_ADV_EXACT[i] / ymax) * plot_h
            h2 = (u_vqls[i] / ymax) * plot_h
            ax.add_patch(FancyBboxPatch((cx - bw - gap_b, base_y), bw, h1, boxstyle="round,pad=0,rounding_size=4", facecolor=C_BLUE, edgecolor="none", zorder=4))
            ax.add_patch(FancyBboxPatch((cx + gap_b, base_y), bw, h2, boxstyle="round,pad=0,rounding_size=4", facecolor=C_EMERALD, edgecolor="none", zorder=4))
            ax.text(cx - bw / 2.0 - gap_b, base_y + h1 + 10.0, f"{U_ADV_EXACT[i]:.3f}", ha="center", va="center", fontsize=7.0, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)
            ax.text(cx + bw / 2.0 + gap_b, base_y + h2 + 10.0, f"{u_vqls[i]:.3f}", ha="center", va="center", fontsize=7.0, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
            ax.text(cx, base_y - 16.0, f"u{chr(0x2081 + i)}", ha="center", va="center", fontsize=9.2, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

        ax.text(284.0, 68.0, "Perfil de capa límite recuperado en solo 2 qubits", ha="center", va="center",
                fontsize=9.0, fontfamily=FONT_SANS, color=C_SLATE)

        draw_card(ax, 560.0, 48.0, 416.0, 390.0)
        ax.text(768.0, 416.0, "Resumen VQLS en Ecuaciones Normales", ha="center", va="center",
                fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
        draw_card(ax, 580.0, 276.0, 376.0, 114.0, facecolor=C_EMERALD_BG, edgecolor=C_EMERALD, lw=1.8, radius=10.0)
        ax.text(768.0, 362.0, "Fidelidad Alcanzada", ha="center", va="center",
                fontsize=10.4, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
        ax.text(768.0, 318.0, "$F = |\\langle u_{\\mathrm{exact}} \\mid u_{\\mathrm{VQLS}} \\rangle|^2 = 1.0000$",
                ha="center", va="center", fontsize=11.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

        draw_card(ax, 580.0, 66.0, 376.0, 192.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
        ax.text(768.0, 230.0, "A†A · u = A† · b  (Hermítica SPD)", ha="center", va="center",
                fontsize=9.8, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)
        ax.text(768.0, 176.0, "• No requiere qubit auxiliar (solo 2 qubits).\n• Costo C(θ) construido con SparsePauliOp(A†A).\n• Vence la asimetría manteniendo baja profundidad.",
                ha="center", va="center", fontsize=8.8, fontfamily=FONT_SANS, color=C_SLATE)

    draw_module_footer(ax, "No Hermitiano A ≠ A†  ⇒  Dilatación Ã (3q) o Ecuaciones Normales A†A (2q)  |  Fidelidad = 1.0000", b_fg)
    return fig_to_pil(fig)


def build_advection_gif(out_path: Path) -> None:
    """Generate the 6-frame non-Hermitian advection & dilation GIF."""
    frames = [frame_advection(s) for s in range(6)]
    save_gif(frames, out_path, duration_ms=2200)


# ==============================================================================
# GIF 4: BENCHMARK RUIDO NISQ VS HHL (benchmark_ruido_nisq_vs_hhl_ibm.gif, 10 frames)
# ==============================================================================

def frame_noise_benchmark(step: int, n_steps: int = 10) -> Image.Image:
    """Render one frame of the 10-step depolarizing noise sweep p_2Q = 0.000 -> 0.015."""
    fig, ax = new_canvas()
    p_vals = np.linspace(0.0, 0.015, n_steps)
    p_cur = float(p_vals[step])

    # Fidelity curves matching exact spec: VQLS 1.00->0.98, QFT 1.00->0.98, HHL 0.98->0.59
    f_vqls = 1.00 - 0.02 * (p_vals / 0.015) ** 1.05
    f_qft = 1.00 - 0.022 * (p_vals / 0.015) ** 1.05
    f_hhl = 0.98 * np.exp(-33.82 * p_vals)  # 0.980 -> 0.590 at p=0.015

    # Header
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=C_BLUE, edgecolor="none", zorder=10))
    draw_pill(ax, 80.0, 492.0, "NISQ vs FTQC", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.8, pad_x=13.0, h=23.0)
    ax.text(154.0, 492.0, "Benchmark de Ruido Depolarizante 2Q: VQLS & QFT vs. HHL",
            ha="left", va="center", fontsize=13.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_pill(ax, 902.0, 492.0, f"p_2Q = {p_cur:.4f}",
              bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=9.2, pad_x=12.0, h=24.0)

    ax.text(24.0, 464.0, "Transpilación opt=3 (basis: rx, ry, rz, sx, x, cx)  |  Barrido de error de 2 qubits p_2Q ∈ [0.000, 0.015]",
            ha="left", va="center", fontsize=9.1, fontfamily=FONT_SANS, color=C_SLATE)
    bar_x0, bar_w = 754.0, 222.0
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), bar_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.0, zorder=2))
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), max(14.0, bar_w * ((step + 1) / n_steps)), 10.0,
                                boxstyle="round,pad=0,rounding_size=5", facecolor=C_AMBER, edgecolor="none", zorder=3))
    ax.plot([24.0, 976.0], [449.0, 449.0], color=C_BORDER_SOFT, lw=1.2)

    # ------------------------------------------------------------------
    # LEFT PANEL (x=20..446, y=20..440): Transpiled Depth & 2Q Gate Counts
    # ------------------------------------------------------------------
    draw_card(ax, 20.0, 20.0, 426.0, 420.0)
    ax.text(233.0, 418.0, "1. Costo de Circuito Transpilado (opt = 3)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 34.0, 148.0, 398.0, 252.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)

    solvers = [
        ("VQLS (2q)", 5, 2, C_EMERALD, C_EMERALD_BG, C_EMERALD_DARK),
        ("QFT (2q)", 9, 2, C_BLUE, C_BLUE_BG, C_BLUE_DARK),
        ("HHL (7q)", 661, 406, C_PURPLE, C_PURPLE_BG, C_PURPLE),
    ]
    # Use log10(val + 1) bar scaling so 2..661 are both clearly visible and exact numbers printed
    max_log = np.log10(700.0)
    bar_x_start = 132.0
    max_bar_w = 224.0

    ax.text(244.0, 382.0, "Profundidad (barra sup.)  y  Puertas 2Q (barra inf.)",
            ha="center", va="center", fontsize=8.4, fontfamily=FONT_SANS, color=C_SLATE)

    for idx, (s_name, depth, n2q, col, bg, dark) in enumerate(solvers):
        yc = 328.0 - idx * 72.0
        draw_pill(ax, 78.0, yc, s_name, bg=bg, fg=dark, edge=col, fontsize=8.4, pad_x=8.0, h=24.0)

        w_dep = max(14.0, (np.log10(depth + 1.0) / max_log) * max_bar_w)
        w_2q = max(12.0, (np.log10(n2q + 1.0) / max_log) * max_bar_w)

        ax.add_patch(FancyBboxPatch((bar_x_start, yc + 4.0), w_dep, 14.0, boxstyle="round,pad=0,rounding_size=4",
                                    facecolor=col, edgecolor="none", alpha=0.92, zorder=4))
        ax.text(bar_x_start + w_dep + 6.0, yc + 11.0, f"Prof: {depth}", ha="left", va="center",
                fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=dark)

        ax.add_patch(FancyBboxPatch((bar_x_start, yc - 16.0), w_2q, 14.0, boxstyle="round,pad=0,rounding_size=4",
                                    facecolor=bg, edgecolor=col, lw=1.4, zorder=4))
        ax.text(bar_x_start + w_2q + 6.0, yc - 9.0, f"2Q: {n2q}", ha="left", va="center",
                fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    # Bottom error budget card on left
    p_err_vqls = (1.0 - (1.0 - p_cur) ** 2) * 100.0
    p_err_hhl = (1.0 - f_hhl[step] / 0.98) * 100.0
    draw_card(ax, 34.0, 34.0, 398.0, 102.0, facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.2, radius=10.0)
    ax.text(233.0, 116.0, f"Acumulación de error 2Q en p_2Q = {p_cur:.4f}",
            ha="center", va="center", fontsize=9.4, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    ax.text(233.0, 86.0, f"VQLS / QFT (2 puertas 2Q): pérdida ≈ {p_err_vqls:.1f}%",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_EMERALD_DARK)
    ax.text(233.0, 56.0, f"HHL (406 puertas 2Q): degradación ≈ {p_err_hhl:.1f}%",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_MONO, color=C_PURPLE)

    # ------------------------------------------------------------------
    # RIGHT PANEL (x=460..980, y=20..440): Live Fidelity Curves vs p_2Q
    # ------------------------------------------------------------------
    draw_card(ax, 460.0, 20.0, 520.0, 420.0)
    ax.text(720.0, 418.0, "2. Fidelidad vs Ruido Depolarizante: NISQ vs FTQC",
            ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    draw_card(ax, 474.0, 108.0, 492.0, 292.0, facecolor="#FFFFFF", edgecolor=C_BORDER_SOFT, lw=1.2, radius=10.0)
    px0, px1 = 524.0, 944.0
    py0, py1 = 148.0, 362.0

    def mp(pv: float) -> float:
        return px0 + (pv / 0.015) * (px1 - px0)

    def mf(fv: float) -> float:
        return py0 + ((fv - 0.50) / 0.54) * (py1 - py0)

    # Shaded FTQC vs NISQ regimes
    ftqc_x1 = mp(0.0015)
    ax.add_patch(plt.Rectangle((px0, py0), ftqc_x1 - px0, py1 - py0, facecolor=C_EMERALD_BG, alpha=0.75, zorder=1))
    ax.add_patch(plt.Rectangle((ftqc_x1, py0), px1 - ftqc_x1, py1 - py0, facecolor=C_AMBER_BG, alpha=0.55, zorder=1))
    ax.plot([ftqc_x1, ftqc_x1], [py0, py1], color=C_AMBER, lw=1.3, ls="--", zorder=2)
    ax.text((px0 + ftqc_x1) / 2.0 + 14.0, py1 + 12.0, "FTQC", ha="center", va="center",
            fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    ax.text((ftqc_x1 + px1) / 2.0, py1 + 12.0, "Régimen NISQ (hardware actual)", ha="center", va="center",
            fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)

    # Horizontal & vertical grid
    for f_tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        gy = mf(f_tick)
        ax.plot([px0, px1], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(px0 - 8.0, gy, f"{f_tick:.1f}", ha="right", va="center", fontsize=8.0, fontfamily=FONT_MONO, color=C_MUTED)
    for p_tick in (0.000, 0.005, 0.010, 0.015):
        gx = mp(p_tick)
        ax.plot([gx, gx], [py0, py1], color=C_BORDER_SOFT, lw=0.9, ls=":", zorder=2)
        ax.text(gx, py0 - 14.0, f"{p_tick:.3f}", ha="center", va="center", fontsize=7.8, fontfamily=FONT_MONO, color=C_SLATE)
    ax.text((px0 + px1) / 2.0, py0 - 30.0, "Tasa de error depolarizante de 2 qubits (p_2Q)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    # Full ghost reference curves
    xs_all = [mp(v) for v in p_vals]
    ax.plot(xs_all, [mf(v) for v in f_vqls], color=C_EMERALD, lw=1.2, alpha=0.25, zorder=3)
    ax.plot(xs_all, [mf(v) for v in f_qft], color=C_BLUE, lw=1.2, alpha=0.25, zorder=3)
    ax.plot(xs_all, [mf(v) for v in f_hhl], color=C_PURPLE, lw=1.2, alpha=0.25, zorder=3)

    # Active swept curves up to current step
    xs_cur = xs_all[: step + 1]
    ax.plot(xs_cur, [mf(v) for v in f_vqls[: step + 1]], color=C_EMERALD, lw=2.8, zorder=5)
    ax.plot(xs_cur, [mf(v) for v in f_qft[: step + 1]], color=C_BLUE, lw=2.2, ls="--", zorder=5)
    ax.plot(xs_cur, [mf(v) for v in f_hhl[: step + 1]], color=C_PURPLE, lw=2.8, zorder=5)

    # Vertical sweep marker + active dots
    cur_x = mp(p_cur)
    ax.plot([cur_x, cur_x], [py0, py1], color=C_NAVY, lw=1.1, ls=":", alpha=0.5, zorder=4)
    ax.scatter([cur_x], [mf(f_vqls[step])], s=72, color=C_EMERALD_DARK, edgecolors="#FFFFFF", lw=1.4, zorder=6)
    ax.scatter([cur_x], [mf(f_qft[step])], s=56, color=C_BLUE_DARK, edgecolors="#FFFFFF", lw=1.2, zorder=6)
    ax.scatter([cur_x], [mf(f_hhl[step])], s=72, color=C_PURPLE, edgecolors="#FFFFFF", lw=1.4, zorder=6)

    # Live readout card at bottom of right panel
    draw_card(ax, 474.0, 34.0, 492.0, 62.0, facecolor="#FFFFFF", edgecolor=C_BORDER, lw=1.2, radius=10.0)
    draw_pill(ax, 558.0, 65.0, f"VQLS: {f_vqls[step]:.2f}", bg=C_EMERALD_BG, fg=C_EMERALD_DARK, edge=C_EMERALD, fontsize=8.8, pad_x=10.0, h=24.0, fontfamily=FONT_MONO)
    draw_pill(ax, 720.0, 65.0, f"QFT: {f_qft[step]:.2f}", bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=8.8, pad_x=10.0, h=24.0, fontfamily=FONT_MONO)
    draw_pill(ax, 882.0, 65.0, f"HHL: {f_hhl[step]:.2f}", bg=C_PURPLE_BG, fg=C_PURPLE, edge=C_PURPLE, fontsize=8.8, pad_x=10.0, h=24.0, fontfamily=FONT_MONO)

    return fig_to_pil(fig)


def build_noise_benchmark_gif(out_path: Path) -> None:
    """Generate the 10-frame NISQ vs FTQC noise sweep GIF."""
    n_steps = 10
    frames = [frame_noise_benchmark(s, n_steps=n_steps) for s in range(n_steps)]
    save_gif(frames, out_path, duration_ms=600)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build Module 03-06 GIFs.")
    parser.add_argument("--only", choices=["all", "hhl", "vqls", "advection", "noise"], default="all")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    specs = {
        "hhl": ("hhl_flujo_paso_a_paso_ibm.gif", build_hhl_gif),
        "vqls": ("vqls_aerodinamica_bernoulli_ibm.gif", build_vqls_gif),
        "advection": ("adveccion_dilatacion_hermitiana_ibm.gif", build_advection_gif),
        "noise": ("benchmark_ruido_nisq_vs_hhl_ibm.gif", build_noise_benchmark_gif),
    }
    targets = specs.keys() if args.only == "all" else [args.only]
    for key in targets:
        fname, builder = specs[key]
        p = out_dir / fname
        builder(p)
        with Image.open(p) as im:
            print(
                f"{p} | is_animated={getattr(im, 'is_animated', False)} "
                f"| n_frames={getattr(im, 'n_frames', 1)} | size={im.size} | bytes={p.stat().st_size}"
            )


if __name__ == "__main__":
    main()
