"""
Вычислительные эксперименты, численная проверка свойств (assert)
и генерация четырёх графиков для проекта по Варианту 2.
"""

import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

import geometry_core as gc


# Единый редакционный стиль графиков (по требованиям оформления)
BG_COLOR = "#FAF9F6"
INK_COLOR = "#111111"
GRID_COLOR = "#DCDAD3"
COBALT = "#0044FF"
ORANGE = "#FF4500"
MUTED = "#5C5B57"
TEAL_SOFT = "#1E7F6B"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = INK_COLOR
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["xtick.color"] = INK_COLOR
plt.rcParams["ytick.color"] = INK_COLOR
plt.rcParams["text.color"] = INK_COLOR


def verify_base_tasks():
    """Проверяет базовые расчёты на исходных точках и свойства векторного произведения."""
    A = (1.0, 2.0)
    B = (5.0, 1.0)
    C = (3.0, 6.0)
    D = (0.0, 4.0)
    quad = [A, B, C, D]

    ab = gc.vec_sub(B, A)
    ac = gc.vec_sub(C, A)
    ad = gc.vec_sub(D, A)

    cross_ab_ac = gc.cross_product_2d(ab, ac)
    cross_ac_ad = gc.cross_product_2d(ac, ad)

    s_abc = gc.triangle_area_signed(A, B, C)
    s_acd = gc.triangle_area_signed(A, C, D)
    s_total_tri = s_abc + s_acd
    s_shoelace = gc.polygon_area_signed(quad)
    s_shifted = gc.polygon_area_shifted(quad)
    orient = gc.polygon_orientation(quad)
    convex = gc.is_convex(quad)

    # Проверка 3D свойств: перпендикулярность и |a x b| = |a|*|b|*sin(phi)
    ab_3d = (ab[0], ab[1], 0.0)
    ac_3d = (ac[0], ac[1], 0.0)
    n_vec = gc.cross_product_3d(ab_3d, ac_3d)
    assert math.isclose(gc.dot_product(n_vec, ab_3d), 0.0, abs_tol=1e-12)
    assert math.isclose(gc.dot_product(n_vec, ac_3d), 0.0, abs_tol=1e-12)

    len_ab = gc.vec_length(ab_3d)
    len_ac = gc.vec_length(ac_3d)
    cos_phi = gc.dot_product(ab_3d, ac_3d) / (len_ab * len_ac)
    sin_phi = math.sqrt(1.0 - cos_phi * cos_phi)
    assert math.isclose(gc.vec_length(n_vec), len_ab * len_ac * sin_phi, rel_tol=1e-12)

    # Проверка точных численных ответов
    assert math.isclose(cross_ab_ac, 18.0, abs_tol=1e-12)
    assert math.isclose(cross_ac_ad, 8.0, abs_tol=1e-12)
    assert math.isclose(s_abc, 9.0, abs_tol=1e-12)
    assert math.isclose(s_acd, 4.0, abs_tol=1e-12)
    assert math.isclose(s_total_tri, 13.0, abs_tol=1e-12)
    assert math.isclose(s_shoelace, 13.0, abs_tol=1e-12)
    assert math.isclose(s_shifted, 13.0, abs_tol=1e-12)
    assert orient == "CCW"
    assert convex is True

    # Проверка антисимметричности при обратном порядке вершин (CW)
    quad_rev = [A, D, C, B]
    assert math.isclose(gc.polygon_area_shifted(quad_rev), -13.0, abs_tol=1e-12)
    assert gc.polygon_orientation(quad_rev) == "CW"

    return {
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "ab": ab,
        "ac": ac,
        "ad": ad,
        "cross_ab_ac": cross_ab_ac,
        "cross_ac_ad": cross_ac_ad,
        "s_abc": s_abc,
        "s_acd": s_acd,
        "s_total": s_shoelace,
        "orientation": orient,
        "is_convex": convex,
    }


def verify_experiment_1():
    """Эксперимент 1: сдвиг вершины C = (3, y_C) вниз в невыпуклую и самопересекающуюся зоны."""
    A = (1.0, 2.0)
    B = (5.0, 1.0)
    D = (0.0, 4.0)

    test_ys = [6.0, 2.2, 1.8, 1.5, 0.8]
    rows = []
    for yc in test_ys:
        C = (3.0, yc)
        pts = [A, B, C, D]
        s_shoelace = gc.polygon_area_shifted(pts)
        # Разбиение по диагонали BD: треугольники ABD и BCD
        s_abd = gc.triangle_area_signed(A, B, D)
        s_bcd = gc.triangle_area_signed(B, C, D)
        s_naive_abs = abs(s_abd) + abs(s_bcd)
        convex = gc.is_convex(pts)
        orient = gc.polygon_orientation(pts)
        rows.append(
            {
                "y_c": yc,
                "s_shoelace": s_shoelace,
                "s_abd": s_abd,
                "s_bcd": s_bcd,
                "s_naive_abs": s_naive_abs,
                "is_convex": convex,
                "orientation": orient,
            }
        )

    # Проверяем ключевые точки аналитически: S(y_C) = (5 * y_C - 4) / 2
    assert math.isclose(rows[0]["s_shoelace"], 13.0, abs_tol=1e-12)
    assert rows[0]["is_convex"] is True

    # y_C = 2.2: C на диагонали BD, вырождается в треугольник ABD с площадью 3.5
    assert math.isclose(rows[1]["s_shoelace"], 3.5, abs_tol=1e-12)
    assert math.isclose(rows[1]["s_bcd"], 0.0, abs_tol=1e-12)

    # y_C = 1.8: невыпуклый (вогнутый) четырёхугольник, шнуровка даёт 2.5, а сумма модулей ошибается (4.5)
    assert math.isclose(rows[2]["s_shoelace"], 2.5, abs_tol=1e-12)
    assert math.isclose(rows[2]["s_naive_abs"], 4.5, abs_tol=1e-12)
    assert rows[2]["is_convex"] is False

    # y_C = 0.8: самопересекающаяся «бабочка», ориентированная площадь равна 0
    assert math.isclose(rows[4]["s_shoelace"], 0.0, abs_tol=1e-12)
    assert rows[4]["orientation"] == "DEGENERATE"

    return rows


def verify_experiment_2():
    """
    Эксперимент 2: почти коллинеарные точки A=(1,2), B=(5,1), C_eps=(3, 1.5 + eps).
    Сравнивает потерю точности на обычных координатах и при геодезическом сдвиге M = 10^7.
    """
    A0 = (1.0, 2.0)
    B0 = (5.0, 1.0)
    M = 1e7  # Типичный порядок UTM-координат в метрах (10 000 км)

    eps_list = [10.0 ** (-k) for k in range(1, 16)]
    table = []
    for eps in eps_list:
        C0 = (3.0, 1.5 + eps)
        true_area = 2.0 * eps

        # 1. Обычная формула без сдвига
        s_plain = abs(gc.polygon_area_signed([A0, B0, C0]))
        err_plain = abs(s_plain - true_area) / true_area

        # 2. Геодезические координаты со сдвигом M = 10^7, обычная формула
        Am = (A0[0] + M, A0[1] + M)
        Bm = (B0[0] + M, B0[1] + M)
        Cm = (C0[0] + M, C0[1] + M)
        s_utm_plain = abs(gc.polygon_area_signed([Am, Bm, Cm]))
        err_utm_plain = abs(s_utm_plain - true_area) / true_area

        # 3. Те же геодезические координаты, но устойчивая центрированная формула
        s_utm_shifted = abs(gc.polygon_area_shifted([Am, Bm, Cm]))
        err_utm_shifted = abs(s_utm_shifted - true_area) / true_area

        # Нормированный sin(phi) для диагностики вырождения
        u = gc.vec_sub(B0, A0)
        v = gc.vec_sub(C0, A0)
        sin_phi = abs(gc.cross_product_2d(u, v)) / (gc.vec_length(u) * gc.vec_length(v))

        table.append(
            {
                "eps": eps,
                "true_area": true_area,
                "s_plain": s_plain,
                "s_utm_plain": s_utm_plain,
                "s_utm_shifted": s_utm_shifted,
                "err_plain": err_plain,
                "err_utm_plain": err_utm_plain,
                "err_utm_shifted": err_utm_shifted,
                "sin_phi": sin_phi,
            }
        )

    # При eps = 1e-4 в UTM-координатах обычная формула уже сильно ошибается (> 10%),
    # а центрированная формула сохраняет ошибку менее 1e-4%.
    row_1e4 = [r for r in table if math.isclose(r["eps"], 1e-4)][0]
    assert row_1e4["err_utm_plain"] > 0.1
    assert row_1e4["err_utm_shifted"] < 1e-5

    return table


def style_axes(ax):
    ax.set_facecolor(BG_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle="-", zorder=0)
    ax.spines["top"].set_color(GRID_COLOR)
    ax.spines["right"].set_color(GRID_COLOR)
    ax.spines["left"].set_color(INK_COLOR)
    ax.spines["bottom"].set_color(INK_COLOR)


def plot_fig1_quadrilateral(out_path):
    """График 1: Четырёхугольник ABCD, диагонали AC, BD и разбиение на треугольники."""
    A = (1.0, 2.0)
    B = (5.0, 1.0)
    C = (3.0, 6.0)
    D = (0.0, 4.0)

    fig, ax = plt.subplots(figsize=(7.6, 6.0), dpi=300)
    fig.patch.set_facecolor(BG_COLOR)
    style_axes(ax)

    # Заливка треугольников ABC и ACD
    poly_abc = Polygon([A, B, C], closed=True, facecolor=COBALT, alpha=0.14, edgecolor="none", zorder=1)
    poly_acd = Polygon([A, C, D], closed=True, facecolor=ORANGE, alpha=0.14, edgecolor="none", zorder=1)
    ax.add_patch(poly_abc)
    ax.add_patch(poly_acd)

    # Контур четырёхугольника
    xs = [A[0], B[0], C[0], D[0], A[0]]
    ys = [A[1], B[1], C[1], D[1], A[1]]
    ax.plot(xs, ys, color=INK_COLOR, linewidth=2.2, zorder=3, label="Контур участка ABCD")

    # Диагональ AC (основное разбиение) и BD (вспомогательная)
    ax.plot([A[0], C[0]], [A[1], C[1]], color=COBALT, linewidth=2.0, linestyle="--", zorder=3, label="Диагональ AC (разбиение)")
    ax.plot([B[0], D[0]], [B[1], D[1]], color=MUTED, linewidth=1.3, linestyle=":", zorder=2, label="Диагональ BD")

    # Вершины и подписи
    pts = [("A", A, (-12, -16)), ("B", B, (10, -14)), ("C", C, (10, 6)), ("D", D, (-28, 8))]
    for name, (x, y), offset in pts:
        ax.scatter([x], [y], color=INK_COLOR, s=55, zorder=5)
        ax.annotate(
            f"{name}({int(x)}, {int(y)})",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_COLOR, edgecolor=GRID_COLOR, linewidth=0.8),
            zorder=6,
        )

    # Подписи площадей внутри треугольников (в центрах масс)
    cx_abc = (A[0] + B[0] + C[0]) / 3.0
    cy_abc = (A[1] + B[1] + C[1]) / 3.0
    ax.text(
        cx_abc + 0.15,
        cy_abc - 0.1,
        "△ABC\nS = 9.0",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=COBALT,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_COLOR, edgecolor=COBALT, linewidth=1.0),
        zorder=6,
    )

    cx_acd = (A[0] + C[0] + D[0]) / 3.0
    cy_acd = (A[1] + C[1] + D[1]) / 3.0
    ax.text(
        cx_acd - 0.05,
        cy_acd + 0.05,
        "△ACD\nS = 4.0",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=ORANGE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_COLOR, edgecolor=ORANGE, linewidth=1.0),
        zorder=6,
    )

    # Плашка с итогом
    ax.text(
        0.97,
        0.95,
        "Итоговая площадь: S(ABCD) = 9.0 + 4.0 = 13.0\nОбход: против часовой (CCW), выпуклый",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="square,pad=0.45", facecolor=BG_COLOR, edgecolor=INK_COLOR, linewidth=1.0),
        zorder=7,
    )

    ax.set_xlim(-1.0, 6.2)
    ax.set_ylim(0.0, 7.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Координата x", fontsize=11)
    ax.set_ylabel("Координата y", fontsize=11)
    ax.set_title("Разбиение четырёхугольника ABCD на треугольники и диагонали", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor=BG_COLOR)
    plt.close(fig)


def plot_fig2_vectors_3d(out_path):
    """График 2: Слева 2D-векторы и направление обхода, справа 3D-векторные произведения."""
    A = (1.0, 2.0)
    B = (5.0, 1.0)
    C = (3.0, 6.0)
    D = (0.0, 4.0)

    fig = plt.figure(figsize=(11.2, 5.2), dpi=300)
    fig.patch.set_facecolor(BG_COLOR)

    # --- Левый подграфик: 2D ---
    ax1 = fig.add_subplot(1, 2, 1)
    style_axes(ax1)

    poly = Polygon([A, B, C, D], closed=True, facecolor=COBALT, alpha=0.07, edgecolor=GRID_COLOR, linewidth=1.2)
    ax1.add_patch(poly)

    # Векторы из вершины A
    vectors = [
        (B, COBALT, "AB = (4, -1)"),
        (C, INK_COLOR, "AC = (2, 4)"),
        (D, ORANGE, "AD = (-1, 2)"),
    ]
    for target, color, label in vectors:
        arr = FancyArrowPatch(
            A,
            target,
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.3,
            color=color,
            zorder=4,
            label=label,
        )
        ax1.add_patch(arr)

    # Дуги ориентации от AB к AC и от AC к AD
    arc1 = FancyArrowPatch((2.6, 1.6), (2.2, 3.0), connectionstyle="arc3,rad=0.35", arrowstyle="-|>,head_length=6,head_width=3.5", color=COBALT, linewidth=1.6, zorder=5)
    ax1.add_patch(arc1)
    ax1.text(2.65, 2.35, "AB × AC = +18", fontsize=9.5, fontweight="bold", color=COBALT, bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_COLOR, edgecolor=COBALT, linewidth=0.8))

    arc2 = FancyArrowPatch((1.7, 3.4), (0.65, 2.95), connectionstyle="arc3,rad=0.35", arrowstyle="-|>,head_length=6,head_width=3.5", color=ORANGE, linewidth=1.6, zorder=5)
    ax1.add_patch(arc2)
    ax1.text(0.45, 4.85, "AC × AD = +8", fontsize=9.5, fontweight="bold", color=ORANGE, bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_COLOR, edgecolor=ORANGE, linewidth=0.8))

    for name, (x, y), off in [("A", A, (-14, -14)), ("B", B, (6, -6)), ("C", C, (6, 4)), ("D", D, (-16, 4))]:
        ax1.scatter([x], [y], color=INK_COLOR, s=42, zorder=6)
        ax1.annotate(name, xy=(x, y), xytext=off, textcoords="offset points", fontsize=10.5, fontweight="bold")

    ax1.set_xlim(-0.8, 5.8)
    ax1.set_ylim(0.2, 6.8)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("x", fontsize=10.5)
    ax1.set_ylabel("y", fontsize=10.5)
    ax1.set_title("2D: векторы из A и положительный поворот (CCW)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR)

    # --- Правый подграфик: 3D ---
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor(BG_COLOR)

    # Сетка плоскости z = 0
    xx, yy = np.meshgrid(np.linspace(-0.5, 5.5, 7), np.linspace(0.5, 6.5, 7))
    zz = np.zeros_like(xx)
    ax2.plot_surface(xx, yy, zz, color=GRID_COLOR, alpha=0.25, edgecolor=GRID_COLOR, linewidth=0.4)

    # Четырёхугольник в плоскости z = 0
    qx = [A[0], B[0], C[0], D[0], A[0]]
    qy = [A[1], B[1], C[1], D[1], A[1]]
    qz = [0, 0, 0, 0, 0]
    ax2.plot(qx, qy, qz, color=INK_COLOR, linewidth=1.8)

    # Векторы AB, AC, AD в плоскости z = 0
    for target, color in [(B, COBALT), (C, INK_COLOR), (D, ORANGE)]:
        dx, dy = target[0] - A[0], target[1] - A[1]
        ax2.quiver(A[0], A[1], 0, dx, dy, 0, color=color, arrow_length_ratio=0.14, linewidth=2.0)

    # Векторные произведения вдоль оси +Oz (масштабируем z для наглядности, но подписываем реальные 18 и 8)
    ax2.quiver(A[0], A[1], 0, 0, 0, 18.0, color=COBALT, arrow_length_ratio=0.1, linewidth=2.8)
    ax2.quiver(A[0] + 0.15, A[1] + 0.15, 0, 0, 0, 8.0, color=ORANGE, arrow_length_ratio=0.18, linewidth=2.8)

    ax2.text(A[0] + 0.25, A[1], 18.4, "AB × AC = (0, 0, +18)", color=COBALT, fontsize=9.2, fontweight="bold")
    ax2.text(A[0] + 0.45, A[1] + 0.35, 8.6, "AC × AD = (0, 0, +8)", color=ORANGE, fontsize=9.2, fontweight="bold")
    ax2.text(B[0] + 0.15, B[1] + 0.1, 0.8, "B", fontsize=9.5, fontweight="bold")
    ax2.text(C[0], C[1], 0.6, "C", fontsize=9.5, fontweight="bold")
    ax2.text(D[0], D[1], 0.6, "D", fontsize=9.5, fontweight="bold")

    ax2.set_xlim(-0.5, 5.5)
    ax2.set_ylim(0.5, 6.5)
    ax2.set_zlim(0, 21)
    ax2.set_xlabel("x", fontsize=9.5)
    ax2.set_ylabel("y", fontsize=9.5)
    ax2.set_zlabel("z (величина AB × AC)", fontsize=9.5)
    ax2.set_title("3D: векторные произведения направлены вверх (+Oz)", fontsize=11, fontweight="bold", pad=10)
    ax2.view_init(elev=22, azim=-48)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor=BG_COLOR)
    plt.close(fig)


def plot_fig3_nonconvex_experiment(out_path):
    """График 3: Эксперимент 1 — зависимость площади от y_C и 3 схемы формы участка."""
    A = (1.0, 2.0)
    B = (5.0, 1.0)
    D = (0.0, 4.0)

    ys = np.linspace(0.5, 6.4, 250)
    areas = [gc.polygon_area_shifted([A, B, (3.0, float(y)), D]) for y in ys]

    fig = plt.figure(figsize=(11.4, 5.4), dpi=300)
    fig.patch.set_facecolor(BG_COLOR)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.65, 1.0], hspace=0.42, wspace=0.26)

    # Левый большой график
    ax = fig.add_subplot(gs[:, 0])
    style_axes(ax)

    # Цветные зоны по y_C
    ax.axvspan(0.5, 1.5, color=ORANGE, alpha=0.10, label="Самопересечение (y_C < 1.5)")
    ax.axvspan(1.5, 2.2, color=TEAL_SOFT, alpha=0.12, label="Невыпуклый участок (1.5 < y_C < 2.2)")
    ax.axvspan(2.2, 6.4, color=COBALT, alpha=0.07, label="Выпуклый участок (y_C > 2.2)")

    ax.axhline(0.0, color=INK_COLOR, linewidth=1.0, linestyle="-")
    ax.axvline(1.5, color=ORANGE, linewidth=1.2, linestyle="--")
    ax.axvline(2.2, color=TEAL_SOFT, linewidth=1.2, linestyle="--")

    ax.plot(ys, areas, color=INK_COLOR, linewidth=2.4, zorder=4, label="Формула шнуровки: S(y_C) = 2.5·y_C − 2")

    # Особые точки
    key_pts = [
        (6.0, 13.0, "Исходная (6.0; 13.0)", (-82, -36), COBALT),
        (2.2, 3.5, "C на BD (2.2; 3.5)", (14, 14), TEAL_SOFT),
        (1.8, 2.5, "Невыпуклый (1.8; 2.5)", (22, -24), TEAL_SOFT),
        (0.8, 0.0, "Бабочка S=0 (0.8; 0)", (14, -22), ORANGE),
    ]
    for xk, yk, lbl, off, col in key_pts:
        ax.scatter([xk], [yk], color=col, s=60, zorder=6, edgecolor=BG_COLOR, linewidth=1.0)
        ax.annotate(
            lbl,
            xy=(xk, yk),
            xytext=off,
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9),
            bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_COLOR, edgecolor=col, linewidth=0.8),
            zorder=7,
        )

    ax.set_xlim(0.5, 6.4)
    ax.set_ylim(-1.4, 14.5)
    ax.set_xlabel("Координата y_C вершины C = (3, y_C)", fontsize=10.5)
    ax.set_ylabel("Ориентированная площадь S", fontsize=10.5)
    ax.set_title("Эксперимент 1: влияние сдвига точки C на площадь участка", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR)

    # Правые 3 мини-схемы фигур
    cases = [
        (6.0, "y_C = 6.0: Выпуклый (S = 13.0)", COBALT),
        (2.2, "y_C = 2.2: C на диагонали BD (S = 3.5)", TEAL_SOFT),
        (1.8, "y_C = 1.8: Невыпуклый (S = 2.5, ошибка модулей: 4.5)", ORANGE),
    ]
    for idx, (yc_val, title_txt, col) in enumerate(cases):
        ax_sub = fig.add_subplot(gs[idx, 1])
        style_axes(ax_sub)
        C_pt = (3.0, yc_val)
        pts = [A, B, C_pt, D]
        poly = Polygon(pts, closed=True, facecolor=col, alpha=0.18, edgecolor=col, linewidth=1.8, zorder=3)
        ax_sub.add_patch(poly)
        ax_sub.plot([B[0], D[0]], [B[1], D[1]], color=MUTED, linewidth=1.0, linestyle=":", zorder=2)

        for name, (px, py) in [("A", A), ("B", B), ("C", C_pt), ("D", D)]:
            pt_col = col if name == "C" else INK_COLOR
            ax_sub.scatter([px], [py], color=pt_col, s=32, zorder=5)
            dx = 6 if name in ("B", "C") else -12
            dy = 5 if name in ("B", "C", "D") else -11
            ax_sub.annotate(name, xy=(px, py), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold", color=pt_col)

        ax_sub.set_xlim(-0.8, 5.8)
        ax_sub.set_ylim(0.0, 6.9)
        ax_sub.set_title(title_txt, fontsize=9.2, fontweight="bold", pad=4, color=INK_COLOR)
        ax_sub.tick_params(labelsize=8)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor=BG_COLOR)
    plt.close(fig)


def plot_fig4_collinearity_precision(table, out_path):
    """График 4: Эксперимент 2 — относительная ошибка площади для почти коллинеарных точек."""
    eps = [r["eps"] for r in table]
    err_plain = [max(r["err_plain"], 1e-16) for r in table]
    err_utm_plain = [max(r["err_utm_plain"], 1e-16) for r in table]
    err_utm_shifted = [max(r["err_utm_shifted"], 1e-16) for r in table]

    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=300)
    fig.patch.set_facecolor(BG_COLOR)
    style_axes(ax)

    ax.loglog(eps, err_utm_plain, marker="o", linewidth=2.3, color=ORANGE, label="Обычная шнуровка (UTM-сдвиг M = 10⁷)")
    ax.loglog(eps, err_utm_shifted, marker="s", linewidth=2.3, color=COBALT, label="Устойчивая шнуровка со сдвигом к P₀ (M = 10⁷)")
    ax.loglog(eps, err_plain, marker="^", linewidth=1.8, linestyle="--", color=INK_COLOR, label="Обычная шнуровка (малые координаты A, B, C)")

    ax.axhline(1.0, color=ORANGE, linewidth=1.1, linestyle=":", zorder=2)
    ax.text(0.98, 2.6, "Порог 100% ошибки (результат потерян)", transform=ax.get_yaxis_transform(), ha="right", fontsize=8.8, color=ORANGE, fontweight="bold")

    ax.axhline(1e-2, color=MUTED, linewidth=0.9, linestyle=":", zorder=2)
    ax.text(0.98, 1.8e-2, "Порог 1% ошибки", transform=ax.get_yaxis_transform(), ha="right", fontsize=8.5, color=MUTED)

    ax.annotate(
        "Обычная формула теряет точность\nуже при ε ~ 10⁻³ (произведения ~10¹⁴)",
        xy=(1e-3, table[2]["err_utm_plain"]),
        xytext=(2e-4, 2.2e1),
        fontsize=9,
        color=ORANGE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_COLOR, edgecolor=ORANGE, linewidth=0.9),
    )

    ax.annotate(
        "Сдвиг к P₀ сохраняет точность\nвплоть до предела хранения float64",
        xy=(1e-5, max(table[4]["err_utm_shifted"], 1e-16)),
        xytext=(3e-6, 1e-11),
        fontsize=9,
        color=COBALT,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_COLOR, edgecolor=COBALT, linewidth=0.9),
    )

    ax.invert_xaxis()
    ax.set_ylim(3e-17, 5e2)
    ax.set_xlabel("Отклонение ε от прямой AB (уменьшается слева направо)", fontsize=10.5)
    ax.set_ylabel("Относительная ошибка |S_выч − S_ист| / S_ист", fontsize=10.5)
    ax.set_title("Эксперимент 2: численная точность при сближении точек к одной прямой", fontsize=11.8, fontweight="bold", pad=12)
    ax.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor=BG_COLOR)
    plt.close(fig)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    base_res = verify_base_tasks()
    exp1_res = verify_experiment_1()
    exp2_res = verify_experiment_2()

    plot_fig1_quadrilateral(os.path.join(fig_dir, "fig1_quadrilateral.png"))
    plot_fig2_vectors_3d(os.path.join(fig_dir, "fig2_vectors_3d.png"))
    plot_fig3_nonconvex_experiment(os.path.join(fig_dir, "fig3_nonconvex_experiment.png"))
    plot_fig4_collinearity_precision(exp2_res, os.path.join(fig_dir, "fig4_collinearity_precision.png"))

    results = {
        "base": base_res,
        "experiment_1": exp1_res,
        "experiment_2": exp2_res,
    }
    out_json = os.path.join(base_dir, "results_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("ALL ASSERTS PASSED")
    print(f"Base area S(ABCD) = {base_res['s_total']}, orientation = {base_res['orientation']}, convex = {base_res['is_convex']}")
    print("Experiment 1 summary:")
    for r in exp1_res:
        print(f"  y_C={r['y_c']:.1f}: S_shoelace={r['s_shoelace']:.2f}, S_naive_abs={r['s_naive_abs']:.2f}, convex={r['is_convex']}, orient={r['orientation']}")
    print("Experiment 2 selected rows:")
    for r in exp2_res:
        if r["eps"] in (1e-1, 1e-3, 1e-6, 1e-8, 1e-10, 1e-15):
            print(f"  eps={r['eps']:.0e}: true={r['true_area']:.2e}, err_utm_plain={r['err_utm_plain']:.3e}, err_utm_shifted={r['err_utm_shifted']:.3e}, sin_phi={r['sin_phi']:.3e}")


if __name__ == "__main__":
    main()
