"""Build 4 physical-object + synchronized PDE animated GIFs (1000x520 px, 14 frames).

Preserves all 8 existing GIFs completely untouched and generates:
1. fisica_tubo_calor_transitorio.gif
2. fisica_tubo_calor_fuente_poisson.gif
3. fisica_tunel_viento_potencial.gif
4. fisica_viento_adveccion_difusion.gif
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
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
    draw_card,
    draw_pill,
    fig_to_pil,
    new_canvas,
    save_gif,
)

C_RED = "#DC2626"
C_RED_BG = "#FEF2F2"

N_FRAMES = 14
DURATION_MS = 420


def draw_physics_header(
    ax: plt.Axes,
    badge_text: str,
    badge_bg: str,
    badge_fg: str,
    title: str,
    subtitle: str,
    right_pill_text: str,
    right_pill_bg: str,
    right_pill_fg: str,
    right_pill_edge: str,
    step: int,
    bar_color: str,
) -> None:
    """Render clean editorial top banner with live status pill and time bar."""
    ax.add_patch(plt.Rectangle((0, 514), WIDTH_PX, 6, facecolor=bar_color, edgecolor="none", zorder=10))
    draw_pill(ax, 84.0, 492.0, badge_text, bg=badge_bg, fg=badge_fg, edge=badge_fg, fontsize=8.6, pad_x=13.0, h=23.0, zorder=10)
    ax.text(162.0, 492.0, title, ha="left", va="center", fontsize=13.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)
    draw_pill(ax, 886.0, 492.0, right_pill_text, bg=right_pill_bg, fg=right_pill_fg, edge=right_pill_edge,
              fontsize=9.0, pad_x=12.0, h=24.0, zorder=10, fontfamily=FONT_MONO)

    ax.text(24.0, 464.0, subtitle, ha="left", va="center", fontsize=9.2, fontfamily=FONT_SANS, color=C_SLATE)
    bar_x0, bar_w = 754.0, 222.0
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), bar_w, 10.0, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=C_CARD_ALT, edgecolor=C_BORDER, lw=1.0, zorder=2))
    ax.add_patch(FancyBboxPatch((bar_x0, 459.0), max(14.0, bar_w * ((step + 1) / N_FRAMES)), 10.0,
                                boxstyle="round,pad=0,rounding_size=5", facecolor=bar_color, edgecolor="none", zorder=3))
    ax.plot([24.0, 976.0], [449.0, 449.0], color=C_BORDER_SOFT, lw=1.2)


def draw_metallic_rod(
    ax: plt.Axes,
    x_bar0: float,
    x_bar1: float,
    y_bot: float,
    y_top: float,
    temp_profile: np.ndarray,
    cmap_name: str = "coolwarm",
    vmin: float = 0.0,
    vmax: float = 100.0,
    left_ice: bool = True,
    right_ice: bool = True,
) -> None:
    """Render a shaded 3D cylindrical metallic tube colored by temp_profile, with ice baths."""
    nx = len(temp_profile)
    ny = 36
    # Cylindrical shading profile (bright specular highlight near upper-middle)
    y_norm = np.linspace(-1.0, 1.0, ny)[:, None]
    sheen = 0.18 * np.exp(-((y_norm - 0.35) / 0.32) ** 2) - 0.14 * (y_norm ** 2)

    cmap = matplotlib.colormaps[cmap_name]
    norm_t = np.clip((temp_profile[None, :] - vmin) / max(1e-9, vmax - vmin), 0.0, 1.0)
    rgba = cmap(norm_t)  # (1, nx, 4)
    rgb = np.repeat(rgba[:, :, :3], ny, axis=0)
    rgb_shaded = np.clip(rgb + sheen[:, :, None], 0.0, 1.0)

    ax.imshow(rgb_shaded, extent=[x_bar0, x_bar1, y_bot, y_top], aspect="auto", origin="lower", zorder=3)
    ax.add_patch(plt.Rectangle((x_bar0, y_bot), x_bar1 - x_bar0, y_top - y_bot,
                               facecolor="none", edgecolor=C_NAVY, lw=1.8, zorder=5))

    # Left & Right blue ice-bath blocks
    ice_cmap = LinearSegmentedColormap.from_list("ice", ["#BFDBFE", "#60A5FA"])
    ice_grad = np.linspace(0.0, 1.0, 20)[:, None] * np.ones((1, 10))
    for is_on, ix0, ix1 in ((left_ice, x_bar0 - 82.0, x_bar0), (right_ice, x_bar1, x_bar1 + 82.0)):
        if not is_on:
            continue
        ax.imshow(ice_cmap(ice_grad), extent=[ix0, ix1, y_bot - 12.0, y_top + 12.0], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((ix0, y_bot - 12.0), ix1 - ix0, (y_top - y_bot) + 24.0,
                                    boxstyle="round,pad=0,rounding_size=6", facecolor="none",
                                    edgecolor=C_BLUE_DARK, lw=1.8, zorder=5))
        ax.text((ix0 + ix1) / 2.0, (y_bot + y_top) / 2.0, "Hielo\n0 °C", ha="center", va="center",
                fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY, zorder=6)


def draw_colorbar_strip(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    cmap_name: str,
    lbl_min: str,
    lbl_max: str,
    title: str,
) -> None:
    """Draw a compact horizontal or vertical temperature/pressure colorbar."""
    grad = np.linspace(0.0, 1.0, 100)[None, :]
    ax.imshow(matplotlib.colormaps[cmap_name](grad), extent=[x, x + w, y, y + h], aspect="auto", zorder=4)
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor="none", edgecolor=C_BORDER, lw=1.0, zorder=5))
    ax.text(x - 6.0, y + h / 2.0, lbl_min, ha="right", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.text(x + w + 6.0, y + h / 2.0, lbl_max, ha="left", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
    ax.text(x + w / 2.0, y + h + 9.0, title, ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)


# ==============================================================================
# GIF 1: TRANSITORY HEAT TUBE (fisica_tubo_calor_transitorio.gif)
# ==============================================================================

def frame_heat_transient(step: int) -> Image.Image:
    """Render one frame of the transient 1D metallic cooling tube + curve."""
    fig, ax = new_canvas()
    t = 0.80 * (step / (N_FRAMES - 1))  # t in [0.00, 0.80]
    alpha = 0.1

    # Sharp initial hot center peak u(x,0) projected onto 12 sine modes with u(0)=u(1)=0
    x_arr = np.linspace(0.0, 1.0, 180)
    u0_raw = 100.0 * np.exp(-42.0 * (x_arr - 0.5) ** 2)
    u0_raw -= u0_raw[0]  # zero boundaries
    modes = np.arange(1, 13)[:, None]
    coeffs = np.array([2.0 * np.trapezoid(u0_raw * np.sin(m * np.pi * x_arr), x_arr) for m in range(1, 13)])

    def eval_u(xs: np.ndarray, tv: float) -> np.ndarray:
        decays = np.exp(-alpha * (np.arange(1, 13) * np.pi) ** 2 * tv)
        return np.sum((coeffs * decays)[:, None] * np.sin(modes * np.pi * xs[None, :]), axis=0)

    u0_curve = eval_u(x_arr, 0.0)
    ut_curve = np.maximum(0.0, eval_u(x_arr, t))
    t_peak = float(np.max(ut_curve))

    draw_physics_header(
        ax,
        badge_text="CALOR 1D", badge_bg=C_RED_BG, badge_fg=C_RED,
        title="Difusión en Tubo Metálico:  ∂u/∂t = α ∂²u/∂x²",
        subtitle="El pulso caliente central se aplana mientras el calor fluye hacia los baños fríos (0 °C).",
        right_pill_text=f"t={t:.2f} | Tmax={t_peak:4.0f}°C",
        right_pill_bg=C_AMBER_BG, right_pill_fg=C_AMBER_DARK, right_pill_edge=C_AMBER,
        step=step, bar_color=C_RED,
    )

    # Upper Card: Metallic Tube + Ice Baths + Heat Flux Arrows
    draw_card(ax, 24.0, 260.0, 952.0, 180.0)
    ax.text(500.0, 422.0, "Objeto Físico: Barra Metálica 1D con Extremos en Hielo (u₀ = u₅ = 0 °C)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    x_bar0, x_bar1 = 154.0, 846.0
    draw_metallic_rod(ax, x_bar0, x_bar1, 326.0, 384.0, ut_curve, cmap_name="coolwarm", vmin=0.0, vmax=100.0)

    # Animated outward heat flux arrows (proportional to local gradient)
    grad = np.gradient(ut_curve, x_arr)
    for x_loc in (0.18, 0.34, 0.66, 0.82):
        idx = int(x_loc * (len(x_arr) - 1))
        flux = -grad[idx]  # positive -> right, negative -> left
        arrow_len = float(np.clip(abs(flux) * 0.16, 10.0, 48.0))
        if abs(flux) > 12.0:
            xp = x_bar0 + x_loc * (x_bar1 - x_bar0)
            sgn = 1.0 if flux > 0 else -1.0
            draw_arrow(ax, xp - sgn * arrow_len * 0.4, 300.0, xp + sgn * arrow_len * 0.6, 300.0,
                       color=C_RED if t_peak > 40 else C_BLUE_DARK, lw=2.2, mutation=13.0, zorder=6)
    ax.text(500.0, 300.0, "Flujo de calor  q = -α ∂u/∂x", ha="center", va="center",
            fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    draw_colorbar_strip(ax, 400.0, 272.0, 200.0, 10.0, "coolwarm", "0 °C", "100 °C", "")

    # Lower Card: Synchronized Temperature Profile u(x, t) + 4 Discrete Nodes
    draw_card(ax, 24.0, 20.0, 952.0, 228.0)
    ax.text(500.0, 232.0, "Perfil Sincronizado u(x, t) y Nodos Discretos (x₁..x₄)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    py0, py1 = 58.0, 206.0
    u_lim = 115.0

    def map_x(xv: float) -> float:
        return x_bar0 + xv * (x_bar1 - x_bar0)

    def map_u(uv: float) -> float:
        return py0 + (uv / u_lim) * (py1 - py0)

    for ytick in (0.0, 50.0, 100.0):
        gy = map_u(ytick)
        ax.plot([x_bar0 - 8.0, x_bar1 + 8.0], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(x_bar0 - 14.0, gy, f"{int(ytick)}°", ha="right", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_MUTED)

    xs_px = [map_x(xv) for xv in x_arr]
    ax.plot(xs_px, [map_u(uv) for uv in u0_curve], color=C_BORDER, lw=1.8, ls=":", zorder=3)
    ys_px = [map_u(uv) for uv in ut_curve]
    ax.fill(np.concatenate([[x_bar0], xs_px, [x_bar1]]), np.concatenate([[py0], ys_px, [py0]]),
            facecolor="#FEE2E2" if t_peak > 45 else C_BLUE_BG, alpha=0.75, zorder=3)
    ax.plot(xs_px, ys_px, color=C_RED if t_peak > 45 else C_BLUE, lw=2.8, zorder=4)

    # Mark 6 grid nodes aligned vertically with the rod above!
    x_nodes = np.linspace(0.0, 1.0, 6)
    u_nodes = np.maximum(0.0, eval_u(x_nodes, t))
    u_nodes[0], u_nodes[-1] = 0.0, 0.0
    for j, (xn, un) in enumerate(zip(x_nodes, u_nodes)):
        nx, ny = map_x(xn), map_u(un)
        is_bnd = (j == 0 or j == 5)
        if not is_bnd:
            ax.plot([nx, nx], [py0, ny], color=C_NAVY, lw=1.2, ls="--", alpha=0.5, zorder=4)
            ax.scatter([nx], [ny], s=74, color=C_NAVY, edgecolors="#FFFFFF", lw=1.5, zorder=6)
            ax.text(nx, ny + 14.0, f"{un:.0f}°", ha="center", va="center", fontsize=8.4, fontweight="bold",
                    fontfamily=FONT_MONO, color=C_NAVY, zorder=7,
                    bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.5))
            ax.text(nx, py0 - 16.0, f"x{j}={xn:.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
        else:
            ax.scatter([nx], [py0], s=60, color=C_BLUE_DARK, marker="s", edgecolors="#FFFFFF", lw=1.2, zorder=6)
            ax.text(nx, py0 - 16.0, f"x{j}={xn:.0f} (0°)", ha="center", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)

    # Legend inside lower card right
    ax.plot([736.0, 760.0], [198.0, 198.0], color=C_BORDER, lw=2.0, ls=":")
    ax.text(766.0, 198.0, "u(x,0)", ha="left", va="center", fontsize=8.2, fontfamily=FONT_MONO, color=C_MUTED)
    ax.plot([736.0, 760.0], [178.0, 178.0], color=C_RED if t_peak > 45 else C_BLUE, lw=2.6)
    ax.text(766.0, 178.0, "u(x,t)", ha="left", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY)

    return fig_to_pil(fig)


def build_heat_transient_gif(out_path: Path) -> None:
    """Generate the 14-frame transient cooling rod GIF."""
    frames = [frame_heat_transient(s) for s in range(N_FRAMES)]
    save_gif(frames, out_path, duration_ms=DURATION_MS)


# ==============================================================================
# GIF 2: HEATED TUBE -> POISSON EQUILIBRIUM (fisica_tubo_calor_fuente_poisson.gif)
# ==============================================================================

def frame_heat_source_poisson(step: int) -> Image.Image:
    """Render one frame of a cold tube warming under continuous source f(x) to A u = b."""
    fig, ax = new_canvas()
    # Continuous high-res FD grid (N=60) solving u_t = alpha u_xx + f(x) with f(x) matching b=[1,0.5,0.5,1]
    t = 3.40 * (step / (N_FRAMES - 1))
    n_grid = 61
    x_arr = np.linspace(0.0, 1.0, n_grid)
    dx_g = x_arr[1] - x_arr[0]
    n_int = n_grid - 2
    A_g = (0.1 / dx_g ** 2) * (2.0 * np.eye(n_int) - np.eye(n_int, k=1) - np.eye(n_int, k=-1))
    x_src_pts = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    f_src_pts = np.array([0.5, 1.0, 0.5, 0.5, 1.0, 0.5])
    f_int = np.interp(x_arr[1:-1], x_src_pts, f_src_pts)

    u_eq_int = np.linalg.solve(A_g, f_int)
    u_t_int = (np.eye(n_int) - expm(-A_g * t)) @ u_eq_int
    du_dt_int = f_int - A_g @ u_t_int
    max_dudt = float(np.max(np.abs(du_dt_int)))

    u_eq = np.concatenate([[0.0], u_eq_int, [0.0]]) * 100.0
    ut_curve = np.concatenate([[0.0], u_t_int, [0.0]]) * 100.0
    is_steady = (step >= N_FRAMES - 2) or (max_dudt < 0.05)

    draw_physics_header(
        ax,
        badge_text="POISSON", badge_bg=C_EMERALD_BG if is_steady else C_AMBER_BG,
        badge_fg=C_EMERALD_DARK if is_steady else C_AMBER_DARK,
        title="∂u/∂t = α ∂²u/∂x² + f(x)   →   Equilibrio: A u = b",
        subtitle="Con fuente térmica continua f(x), el tubo se calienta hasta estabilizarse (∂u/∂t → 0).",
        right_pill_text="Régimen Estacionario" if is_steady else f"max|∂u/∂t| = {max_dudt:.2f}",
        right_pill_bg=C_EMERALD_BG if is_steady else C_RED_BG,
        right_pill_fg=C_EMERALD_DARK if is_steady else C_RED,
        right_pill_edge=C_EMERALD if is_steady else C_RED,
        step=step, bar_color=C_EMERALD if is_steady else C_AMBER,
    )

    # Upper Card: Metallic Tube + Ice Ends + Glowing Heating Coils Underneath
    draw_card(ax, 24.0, 260.0, 952.0, 180.0)
    ax.text(500.0, 422.0, "Objeto Físico: Tubo Metálico Calentado por Fuente Continua f(x)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    x_bar0, x_bar1 = 154.0, 846.0
    draw_metallic_rod(ax, x_bar0, x_bar1, 338.0, 394.0, ut_curve, cmap_name="coolwarm", vmin=0.0, vmax=82.0)

    # Glowing heating coil / flame source elements beneath the rod at x=0.2, 0.4, 0.6, 0.8
    pulse = 0.85 + 0.15 * np.sin(step * 1.1)
    coil_specs = [(0.2, 1.0), (0.4, 0.5), (0.6, 0.5), (0.8, 1.0)]
    for x_loc, strength in coil_specs:
        cx = x_bar0 + x_loc * (x_bar1 - x_bar0)
        coil_w = 54.0
        col_c = C_RED if strength > 0.7 else C_AMBER
        bg_c = "#FEE2E2" if strength > 0.7 else C_AMBER_BG
        draw_card(ax, cx - coil_w / 2.0, 286.0, coil_w, 22.0, facecolor=bg_c, edgecolor=col_c, lw=1.6 * pulse, radius=6.0, zorder=4)
        ax.text(cx, 297.0, f"f={strength:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=5)
        draw_arrow(ax, cx, 310.0, cx, 334.0, color=col_c, lw=2.2 if strength > 0.7 else 1.5, mutation=12.0, zorder=6)

    ax.text(500.0, 272.0, "Inyección continua de calor f(x) a lo largo del tubo", ha="center", va="center",
            fontsize=8.2, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK)

    # Lower Card: Live Curve Rising to Stationary Poisson Equilibrium
    draw_card(ax, 24.0, 20.0, 952.0, 228.0)
    ax.text(500.0, 232.0, "Evolución hacia la Solución Estacionaria de Poisson (A u = b)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    py0, py1 = 58.0, 206.0
    u_lim = 105.0

    def map_x(xv: float) -> float:
        return x_bar0 + xv * (x_bar1 - x_bar0)

    def map_u(uv: float) -> float:
        return py0 + (uv / u_lim) * (py1 - py0)

    for ytick in (0.0, 40.0, 80.0):
        gy = map_u(ytick)
        ax.plot([x_bar0 - 8.0, x_bar1 + 8.0], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(x_bar0 - 14.0, gy, f"{int(ytick)}°", ha="right", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_MUTED)

    xs_px = [map_x(xv) for xv in x_arr]
    ax.plot(xs_px, [map_u(uv) for uv in u_eq], color=C_EMERALD_DARK, lw=2.0, ls="--", zorder=3)
    ys_px = [map_u(uv) for uv in ut_curve]
    ax.fill(np.concatenate([[x_bar0], xs_px, [x_bar1]]), np.concatenate([[py0], ys_px, [py0]]),
            facecolor=C_AMBER_BG if not is_steady else C_EMERALD_BG, alpha=0.80, zorder=3)
    ax.plot(xs_px, ys_px, color=C_RED if not is_steady else C_EMERALD_DARK, lw=2.8, zorder=4)

    # Mark discrete nodes x_1..x_4
    x_nodes = np.linspace(0.0, 1.0, 6)
    u_nodes = np.interp(x_nodes, x_arr, ut_curve)
    for j, (xn, un) in enumerate(zip(x_nodes, u_nodes)):
        nx, ny = map_x(xn), map_u(un)
        is_bnd = (j == 0 or j == 5)
        if not is_bnd:
            ax.scatter([nx], [ny], s=74, color=C_NAVY, edgecolors="#FFFFFF", lw=1.5, zorder=6)
            ax.text(nx, ny + 15.0, f"{un:.0f}°", ha="center", va="center", fontsize=8.4, fontweight="bold",
                    fontfamily=FONT_MONO, color=C_NAVY, zorder=7,
                    bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.85, pad=0.5))
            ax.text(nx, py0 - 16.0, f"x{j}={xn:.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)
        else:
            ax.scatter([nx], [py0], s=60, color=C_BLUE_DARK, marker="s", edgecolors="#FFFFFF", lw=1.2, zorder=6)
            ax.text(nx, py0 - 16.0, f"x{j}={xn:.0f} (0°)", ha="center", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_BLUE_DARK)

    ax.plot([712.0, 738.0], [198.0, 198.0], color=C_EMERALD_DARK, lw=2.0, ls="--")
    ax.text(744.0, 198.0, "Equilibrio A u = b", ha="left", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_SANS, color=C_EMERALD_DARK)
    ax.plot([712.0, 738.0], [178.0, 178.0], color=C_RED if not is_steady else C_EMERALD_DARK, lw=2.6)
    ax.text(744.0, 178.0, "u(x, t) actual", ha="left", va="center", fontsize=8.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    return fig_to_pil(fig)


def build_heat_source_poisson_gif(out_path: Path) -> None:
    """Generate the 14-frame heated tube to Poisson steady-state GIF."""
    frames = [frame_heat_source_poisson(s) for s in range(N_FRAMES)]
    save_gif(frames, out_path, duration_ms=DURATION_MS)


# ==============================================================================
# GIF 3: 2D WIND TUNNEL POTENTIAL FLOW (fisica_tunel_viento_potencial.gif)
# ==============================================================================

def _advect_streamline_particles(r_cyl: float = 0.42) -> np.ndarray:
    """Precompute periodic particle positions along potential-flow streamlines."""
    y_starts = np.array([-0.80, -0.56, -0.32, -0.11, 0.11, 0.32, 0.56, 0.80])
    x_min, x_max = -2.25, 2.25
    dt = 0.045
    all_trajs = []

    def vel(x: float, y: float) -> tuple[float, float]:
        r2 = x * x + y * y
        r2_eff = max(r2, (r_cyl * 1.02) ** 2)
        c = (r_cyl ** 2) / (r2_eff ** 2)
        vx = 1.0 - c * (x * x - y * y)
        vy = -2.0 * c * x * y
        return vx, vy

    for y0 in y_starts:
        pts = []
        x, y = x_min, y0
        while x <= x_max:
            pts.append((x, y))
            vx1, vy1 = vel(x, y)
            vx2, vy2 = vel(x + 0.5 * dt * vx1, y + 0.5 * dt * vy1)
            vx3, vy3 = vel(x + 0.5 * dt * vx2, y + 0.5 * dt * vy2)
            vx4, vy4 = vel(x + dt * vx3, y + dt * vy3)
            x += (dt / 6.0) * (vx1 + 2 * vx2 + 2 * vx3 + vx4)
            y += (dt / 6.0) * (vy1 + 2 * vy2 + 2 * vy3 + vy4)
        all_trajs.append(np.array(pts))
    return all_trajs


_TUNNEL_TRAJS = _advect_streamline_particles(r_cyl=0.42)


def frame_wind_tunnel(step: int) -> Image.Image:
    """Render one frame of the 2D wind tunnel with Bernoulli Cp map + streamlines + tracers."""
    fig, ax = new_canvas()

    draw_physics_header(
        ax,
        badge_text="TÚNEL 2D", badge_bg=C_BLUE_BG, badge_fg=C_BLUE_DARK,
        title="Flujo Potencial:  ∇²φ = 0,   v = ∇φ,   C_p = 1 - (|v|/U_∞)²",
        subtitle="El fluido acelera sobre el obstáculo (C_p < 0, azul) y frena en el estancamiento (C_p ≈ +1, rojo).",
        right_pill_text="U_∞ = 1.0  |  ∇·v = 0",
        right_pill_bg=C_PURPLE_BG, right_pill_fg=C_PURPLE, right_pill_edge=C_PURPLE,
        step=step, bar_color=C_BLUE,
    )

    draw_card(ax, 24.0, 20.0, 952.0, 420.0)
    ax.text(500.0, 420.0, "Túnel de Viento 2D: Líneas de Corriente y Mapa de Presión de Bernoulli (C_p)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    # Tunnel domain mapped into (tx0..tx1, ty0..ty1)
    tx0, tx1 = 76.0, 924.0
    ty0, ty1 = 68.0, 396.0
    xlim = (-2.25, 2.25)
    ylim = (-1.05, 1.05)
    r_cyl = 0.42

    def wx(x_val: float | np.ndarray) -> float | np.ndarray:
        return tx0 + ((x_val - xlim[0]) / (xlim[1] - xlim[0])) * (tx1 - tx0)

    def wy(y_val: float | np.ndarray) -> float | np.ndarray:
        return ty0 + ((y_val - ylim[0]) / (ylim[1] - ylim[0])) * (ty1 - ty0)

    # Compute analytical Cp field on fine 2D grid
    gx = np.linspace(xlim[0], xlim[1], 240)
    gy = np.linspace(ylim[0], ylim[1], 120)
    XX, YY = np.meshgrid(gx, gy)
    RR2 = XX ** 2 + YY ** 2
    RR2_safe = np.maximum(RR2, 1e-6)
    VX = 1.0 - (r_cyl ** 2) * (XX ** 2 - YY ** 2) / (RR2_safe ** 2)
    VY = -2.0 * (r_cyl ** 2) * XX * YY / (RR2_safe ** 2)
    CP = 1.0 - (VX ** 2 + VY ** 2)
    CP[RR2 < r_cyl ** 2] = 0.0
    CP_clipped = np.clip(CP, -2.0, 1.0)

    ax.imshow(CP_clipped, extent=[tx0, tx1, ty0, ty1], origin="lower", cmap="RdBu_r", vmin=-2.0, vmax=1.0, aspect="auto", zorder=2)

    # Tunnel top and bottom solid walls
    ax.plot([tx0, tx1], [ty1, ty1], color=C_NAVY, lw=3.0, zorder=5)
    ax.plot([tx0, tx1], [ty0, ty0], color=C_NAVY, lw=3.0, zorder=5)
    ax.plot([tx0, tx0], [ty0, ty1], color=C_BORDER, lw=1.2, ls="--", zorder=3)
    ax.plot([tx1, tx1], [ty0, ty1], color=C_BORDER, lw=1.2, ls="--", zorder=3)

    # Streamlines
    for traj in _TUNNEL_TRAJS:
        ax.plot(wx(traj[:, 0]), wy(traj[:, 1]), color=C_NAVY, lw=1.1, alpha=0.42, zorder=3)

    # Animated particles along streamlines (4 equally-spaced particles per streamline moving smoothly)
    n_per_line = 4
    for traj in _TUNNEL_TRAJS:
        m = len(traj)
        stride = m / n_per_line
        phase_shift = (step / N_FRAMES) * stride
        for k in range(n_per_line):
            idx_f = (k * stride + phase_shift) % (m - 1)
            i0 = int(idx_f)
            frac = idx_f - i0
            pt = (1.0 - frac) * traj[i0] + frac * traj[i0 + 1]
            ax.scatter([wx(pt[0])], [wy(pt[1])], s=38, color="#FFFFFF", edgecolors=C_NAVY, lw=1.3, zorder=6)

    # Solid cylinder obstacle (rendered cleanly with matching pixel aspect ratio -> ellipse in pixel coords = circle in physical coords!)
    theta_c = np.linspace(0, 2 * np.pi, 100)
    cyl_poly = np.column_stack([wx(r_cyl * np.cos(theta_c)), wy(r_cyl * np.sin(theta_c))])
    ax.add_patch(Polygon(cyl_poly, closed=True, facecolor="#334155", edgecolor=C_NAVY, lw=2.2, zorder=7))
    ax.text(wx(0.0), wy(0.0), "Obstáculo", ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color="#FFFFFF", zorder=8)

    # Incoming freestream arrows on left
    for y_in in (-0.56, 0.0, 0.56):
        draw_arrow(ax, tx0 + 10.0, wy(y_in), tx0 + 52.0, wy(y_in), color=C_NAVY, lw=2.0, mutation=12.0, zorder=6)
    ax.text(tx0 + 30.0, wy(0.84), "U_∞ →", ha="center", va="center", fontsize=9.0, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY,
            bbox=dict(facecolor="#FFFFFF", edgecolor=C_BORDER, alpha=0.90, boxstyle="round,pad=0.25"), zorder=8)

    # Physical callouts
    draw_pill(ax, wx(-1.02), wy(0.0), "Estancamiento (C_p ≈ +1)", bg=C_RED_BG, fg=C_RED, edge=C_RED, fontsize=7.8, pad_x=11.0, h=20.0, zorder=8)
    draw_pill(ax, wx(0.0), wy(0.68), "Aceleración (|v| máx, C_p < 0)", bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=7.8, pad_x=11.0, h=20.0, zorder=8)

    # Bottom colorbar + explanation (zero overlap!)
    draw_colorbar_strip(ax, 174.0, 34.0, 170.0, 11.0, "RdBu_r", "-2.0 (succión)", "+1.0 (estanc.)", "")
    ax.text(924.0, 39.0, "Partículas más separadas ⇒ mayor |v| ⇒ menor presión C_p",
            ha="right", va="center", fontsize=8.3, fontweight="bold", fontfamily=FONT_SANS, color=C_SLATE)

    return fig_to_pil(fig)


def build_wind_tunnel_gif(out_path: Path) -> None:
    """Generate the 14-frame 2D wind tunnel potential flow GIF."""
    frames = [frame_wind_tunnel(s) for s in range(N_FRAMES)]
    save_gif(frames, out_path, duration_ms=DURATION_MS)


# ==============================================================================
# GIF 4: ADVECTION-DIFFUSION WIND PLUME (fisica_viento_adveccion_difusion.gif)
# ==============================================================================

def frame_advection_wind(step: int) -> Image.Image:
    """Render one frame of wind advection c*u_x + diffusion nu*u_xx carrying a thermal plume."""
    fig, ax = new_canvas()
    c_wind = 1.0
    nu = 0.25
    t = 0.45 * (step / (N_FRAMES - 1))  # x_center moves from 0.22 to 0.67

    x_arr = np.linspace(0.0, 1.0, 200)
    x0_c = 0.22
    sig0 = 0.055
    sig_t = np.sqrt(sig0 ** 2 + 2.0 * (nu * 0.04) * t)  # scaled visual diffusion matching domain [0,1]

    def eval_pulse(xs: np.ndarray, tv: float) -> np.ndarray:
        xc = x0_c + c_wind * tv
        st = np.sqrt(sig0 ** 2 + 2.0 * (nu * 0.04) * tv)
        return (sig0 / st) * np.exp(-((xs - xc) ** 2) / (2.0 * st ** 2))

    u0_curve = eval_pulse(x_arr, 0.0)
    ut_curve = eval_pulse(x_arr, t)
    xc_cur = x0_c + c_wind * t

    draw_physics_header(
        ax,
        badge_text="ADVECCIÓN", badge_bg=C_PURPLE_BG, badge_fg=C_PURPLE,
        title="∂u/∂t + c ∂u/∂x = ν ∂²u/∂x²   (Arrastre c  vs  Difusión ν)",
        subtitle="El viento (c = 1.0) arrastra el pulso aguas abajo mientras la viscosidad (ν = 0.25) lo ensancha.",
        right_pill_text=f"t={t:.2f} | x_pico={xc_cur:.2f}",
        right_pill_bg=C_PURPLE_BG, right_pill_fg=C_PURPLE, right_pill_edge=C_PURPLE,
        step=step, bar_color=C_PURPLE,
    )

    # Upper Card: Aerodynamic Channel over Flat Plate with Drifting Thermal Plume
    draw_card(ax, 24.0, 260.0, 952.0, 180.0)
    ax.text(500.0, 422.0, "Objeto Físico: Canal de Flujo sobre Placa Plana (Capa Límite 1D)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    x_ch0, x_ch1 = 148.0, 852.0
    y_ch0, y_ch1 = 294.0, 396.0

    # 2D plume concentration inside channel: u(x,t) * vertical boundary-layer profile
    ny_ch = 40
    y_ch_grid = np.linspace(0.0, 1.0, ny_ch)[:, None]
    plume_2d = ut_curve[None, :] * np.exp(-((y_ch_grid - 0.38) / (0.28 + 0.35 * t)) ** 2)
    ax.imshow(plume_2d, extent=[x_ch0, x_ch1, y_ch0, y_ch1], origin="lower",
              cmap="inferno", vmin=0.0, vmax=1.0, aspect="auto", alpha=0.92, zorder=2)

    # Flat plate bottom + channel top
    ax.add_patch(plt.Rectangle((x_ch0, y_ch0 - 12.0), x_ch1 - x_ch0, 12.0, facecolor="#475569", edgecolor=C_NAVY, lw=1.4, zorder=4))
    ax.text(500.0, y_ch0 - 6.0, "Placa Aerodinámica", ha="center", va="center", fontsize=7.6, fontweight="bold", fontfamily=FONT_SANS, color="#FFFFFF", zorder=5)
    ax.plot([x_ch0, x_ch1], [y_ch1, y_ch1], color=C_NAVY, lw=1.5, zorder=4)

    # Animated wind arrows moving left -> right inside upper channel
    for k in range(5):
        frac_a = ((k / 5.0) + (step / N_FRAMES) * 0.65) % 1.0
        ax_x0 = x_ch0 + 20.0 + frac_a * (x_ch1 - x_ch0 - 80.0)
        draw_arrow(ax, ax_x0, y_ch1 - 18.0, ax_x0 + 44.0, y_ch1 - 18.0, color="#FFFFFF", lw=2.0, mutation=12.0, zorder=6)

    # Origin x0 marker + Upwind / Downwind labels
    x0_px = x_ch0 + x0_c * (x_ch1 - x_ch0)
    ax.plot([x0_px, x0_px], [y_ch0, y_ch1], color="#CBD5E1", lw=1.4, ls="--", zorder=5)
    draw_pill(ax, 84.0, 345.0, "Upwind ←", bg=C_BLUE_BG, fg=C_BLUE_DARK, edge=C_BLUE, fontsize=8.2, pad_x=13.0, h=23.0)
    draw_pill(ax, 916.0, 345.0, "Downwind →", bg=C_AMBER_BG, fg=C_AMBER_DARK, edge=C_AMBER, fontsize=8.2, pad_x=13.0, h=23.0)

    # Lower Card: Synchronized Drifting & Flattening Asymmetric Curve
    draw_card(ax, 24.0, 20.0, 952.0, 228.0)
    ax.text(500.0, 232.0, "Pulso u(x, t) Arrastrado Aguas Abajo → Asimetría Direccional (A ≠ A†)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily=FONT_SANS, color=C_NAVY)

    py0, py1 = 58.0, 204.0
    u_lim = 1.18

    def map_x(xv: float) -> float:
        return x_ch0 + xv * (x_ch1 - x_ch0)

    def map_u(uv: float) -> float:
        return py0 + (uv / u_lim) * (py1 - py0)

    for ytick in (0.0, 0.5, 1.0):
        gy = map_u(ytick)
        ax.plot([x_ch0 - 8.0, x_ch1 + 8.0], [gy, gy], color=C_BORDER_SOFT, lw=1.0, zorder=2)
        ax.text(x_ch0 - 14.0, gy, f"{ytick:.1f}", ha="right", va="center", fontsize=8.4, fontfamily=FONT_MONO, color=C_MUTED)

    xs_px = [map_x(xv) for xv in x_arr]
    ax.plot(xs_px, [map_u(uv) for uv in u0_curve], color=C_BORDER, lw=1.8, ls=":", zorder=3)
    ys_px = [map_u(uv) for uv in ut_curve]
    ax.fill(np.concatenate([[x_ch0], xs_px, [x_ch1]]), np.concatenate([[py0], ys_px, [py0]]),
            facecolor=C_PURPLE_BG, alpha=0.85, zorder=3)
    ax.plot(xs_px, ys_px, color=C_PURPLE, lw=2.8, zorder=4)

    # Horizontal drift arrow from x0_c to xc_cur
    if xc_cur - x0_c > 0.04:
        y_drift = map_u(0.95)
        draw_arrow(ax, map_x(x0_c), y_drift, map_x(xc_cur), y_drift, color=C_AMBER_DARK, lw=2.2, mutation=14.0, zorder=6)
        ax.text((map_x(x0_c) + map_x(xc_cur)) / 2.0, y_drift + 13.0, f"c·t = {c_wind * t:.2f}",
                ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily=FONT_MONO, color=C_AMBER_DARK)

    # Mark discrete nodes x1..x4
    for j in range(6):
        xn = j * 0.2
        nx = map_x(xn)
        un = float(eval_pulse(np.array([xn]), t)[0])
        ny = map_u(un)
        ax.scatter([nx], [ny], s=56, color=C_NAVY if 0 < j < 5 else C_MUTED, edgecolors="#FFFFFF", lw=1.3, zorder=6)
        ax.text(nx, py0 - 16.0, f"x{j}={xn:.1f}", ha="center", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_SLATE)

    draw_card(ax, 728.0, 148.0, 224.0, 62.0, facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.2, radius=8.0, zorder=5)
    ax.text(840.0, 190.0, "Transporte direccional", ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily=FONT_SANS, color=C_AMBER_DARK, zorder=6)
    ax.text(840.0, 166.0, "Upwind mira atrás ⇒ A ≠ A†", ha="center", va="center", fontsize=8.2, fontweight="bold", fontfamily=FONT_MONO, color=C_NAVY, zorder=6)

    return fig_to_pil(fig)


def build_advection_wind_gif(out_path: Path) -> None:
    """Generate the 14-frame wind advection-diffusion plume GIF."""
    frames = [frame_advection_wind(s) for s in range(N_FRAMES)]
    save_gif(frames, out_path, duration_ms=DURATION_MS)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    specs = [
        ("fisica_tubo_calor_transitorio.gif", build_heat_transient_gif),
        ("fisica_tubo_calor_fuente_poisson.gif", build_heat_source_poisson_gif),
        ("fisica_tunel_viento_potencial.gif", build_wind_tunnel_gif),
        ("fisica_viento_adveccion_difusion.gif", build_advection_wind_gif),
    ]
    for fname, builder in specs:
        p = out_dir / fname
        builder(p)
        with Image.open(p) as im:
            print(
                f"{p} | is_animated={getattr(im, 'is_animated', False)} "
                f"| n_frames={getattr(im, 'n_frames', 1)} | size={im.size} | bytes={p.stat().st_size}"
            )


if __name__ == "__main__":
    main()
