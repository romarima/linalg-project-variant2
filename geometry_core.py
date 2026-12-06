"""
Базовый геометрический модуль для вычисления площади, ориентации
и проверки вырождения многоугольников на плоскости.

Все операции реализованы вручную через координаты (без готовых функций
линейной алгебры вроде np.cross, np.dot или np.linalg).
"""

import math


def vec_sub(p2, p1):
    """Возвращает вектор из точки p1 в точку p2 (p2 - p1)."""
    if len(p1) != len(p2):
        raise ValueError("Точки должны иметь одинаковую размерность.")
    return tuple(c2 - c1 for c1, c2 in zip(p1, p2))


def dot_product(a, b):
    """Вычисляет скалярное произведение двух векторов (2D или 3D)."""
    if len(a) != len(b):
        raise ValueError("Векторы должны иметь одинаковую размерность.")
    return sum(x * y for x, y in zip(a, b))


def cross_product_3d(a, b):
    """Вычисляет векторное произведение двух трехмерных векторов."""
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Для 3D векторного произведения нужны векторы длины 3.")
    ax, ay, az = a
    bx, by, bz = b
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


def cross_product_2d(a, b):
    """
    Вычисляет z-компоненту векторного произведения двух плоских векторов
    (a_x * b_y - a_y * b_x), как если бы они лежали в плоскости z = 0.
    """
    return a[0] * b[1] - a[1] * b[0]


def vec_length(a):
    """Вычисляет евклидову длину вектора через скалярное произведение."""
    return math.sqrt(dot_product(a, a))


def triangle_area_signed(a, b, c):
    """
    Вычисляет ориентированную площадь треугольника ABC.
    Знак '+' соответствует обходу против часовой стрелки, '-' — по часовой.
    """
    ab = vec_sub(b, a)
    ac = vec_sub(c, a)
    return 0.5 * cross_product_2d(ab, ac)


def polygon_area_signed(points):
    """
    Вычисляет ориентированную площадь простого многоугольника
    классической формулой шнуровки относительно начала координат (0, 0).
    """
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        p_curr = points[i]
        p_next = points[(i + 1) % n]
        total += cross_product_2d(p_curr, p_next)
    return 0.5 * total


def polygon_area_shifted(points):
    """
    Численно устойчивая формула шнуровки: перед вычислением все вершины
    сдвигаются относительно первой вершины points[0], чтобы избежать
    потери точности при больших координатах (например, в картографии).
    """
    n = len(points)
    if n < 3:
        return 0.0
    p0 = points[0]
    shifted = [vec_sub(p, p0) for p in points]
    return polygon_area_signed(shifted)


def polygon_orientation(points, tol=1e-12):
    """
    Определяет направление обхода вершин многоугольника:
    'CCW' — против часовой стрелки,
    'CW' — по часовой стрелке,
    'DEGENERATE' — вырожденный (нулевая площадь).
    """
    area = polygon_area_shifted(points)
    if area > tol:
        return "CCW"
    if area < -tol:
        return "CW"
    return "DEGENERATE"


def is_convex(points, tol=1e-12):
    """
    Проверяет, является ли простой многоугольник выпуклым:
    знаки векторных произведений всех соседних ребер должны совпадать.
    """
    n = len(points)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        p0 = points[i]
        p1 = points[(i + 1) % n]
        p2 = points[(i + 2) % n]
        u = vec_sub(p1, p0)
        v = vec_sub(p2, p1)
        cp = cross_product_2d(u, v)
        if math.fabs(cp) <= tol:
            continue
        curr_sign = 1 if cp > 0 else -1
        if sign == 0:
            sign = curr_sign
        elif sign != curr_sign:
            return False
    return sign != 0


def is_collinear_normalized(a, b, c, tol=1e-6):
    """
    Проверяет, лежат ли три точки почти на одной прямой, используя
    безразмерный критерий: |sin(phi)| = |u x v| / (|u| * |v|) < tol.
    Такой критерий не зависит от масштаба координат.
    """
    u = vec_sub(b, a)
    v = vec_sub(c, a)
    len_u = vec_length(u)
    len_v = vec_length(v)
    if len_u == 0.0 or len_v == 0.0:
        return True
    sin_phi = math.fabs(cross_product_2d(u, v)) / (len_u * len_v)
    return sin_phi < tol
