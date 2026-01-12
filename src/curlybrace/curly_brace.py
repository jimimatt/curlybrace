from __future__ import annotations

from math import acos, pi, sqrt
from typing import NamedTuple, overload

import matplotlib.patches as mpatches
import matplotlib.path as mpath


def compute_support_point(
    origin: tuple[float, float], directional_vec: tuple[float, float], distance: float
) -> tuple[float, float]:
    return origin[0] + distance * directional_vec[0], origin[1] + distance * directional_vec[1]


def get_height(
    left_edge: tuple[float, float], right_edge: tuple[float, float], h_to_w_ratio: float = 1.0 / 12
) -> float:
    w = sqrt((right_edge[0] - left_edge[0]) ** 2 + (right_edge[1] - left_edge[1]) ** 2)
    h = w * h_to_w_ratio
    return h


def get_normed_perpendicular_vector(
    left_edge: tuple[float, float], right_edge: tuple[float, float]
) -> tuple[float, float]:
    directional_vec = right_edge[0] - left_edge[0], right_edge[1] - left_edge[1]
    directional_vec_magnitude = sqrt(directional_vec[0] ** 2 + directional_vec[1] ** 2)
    directional_vec = (directional_vec[0] / directional_vec_magnitude, directional_vec[1] / directional_vec_magnitude)
    perpendicular_vec = directional_vec[1], -directional_vec[0]
    perpencicular_vec_magnitude = sqrt(perpendicular_vec[0] ** 2 + perpendicular_vec[1] ** 2)
    perpendicular_vec = (
        perpendicular_vec[0] / perpencicular_vec_magnitude,
        perpendicular_vec[1] / perpencicular_vec_magnitude,
    )
    return perpendicular_vec


def get_pivot(
    left_edge: tuple[float, float], right_edge: tuple[float, float], directional_vec: tuple[float, float], height: float
) -> tuple[float, float]:
    half_point = 0.5 * (left_edge[0] + right_edge[0]), 0.5 * (left_edge[1] + right_edge[1])
    return compute_support_point(half_point, directional_vec, height)


class CurlyBracePathPatchResult(NamedTuple):
    path_patch: mpatches.PathPatch
    left_verts: list[tuple[float, float]]
    right_verts: list[tuple[float, float]]
    pivot: tuple[float, float]
    angle: float


@overload
def get_curly_brace_pathpatch(
    left_edge: tuple[float, float], right_edge: tuple[float, float]
) -> CurlyBracePathPatchResult: ...


@overload
def get_curly_brace_pathpatch(
    left_edge: tuple[float, float], right_edge: tuple[float, float], pivot: tuple[float, float]
) -> CurlyBracePathPatchResult: ...


@overload
def get_curly_brace_pathpatch(
    left_edge: tuple[float, float],
    right_edge: tuple[float, float],
    pivot: tuple[float, float] | None = None,
    h_to_w_ratio: float | None = None,
) -> CurlyBracePathPatchResult: ...


def get_curly_brace_pathpatch(
    left_edge: tuple[float, float],
    right_edge: tuple[float, float],
    pivot: tuple[float, float] | None = None,
    h_to_w_ratio: float | None = None,
) -> CurlyBracePathPatchResult:
    directional_vec = (right_edge[0] - left_edge[0], right_edge[1] - left_edge[1])
    directional_vec_magnitude = sqrt(directional_vec[0] ** 2 + directional_vec[1] ** 2)
    directional_vec = (directional_vec[0] / directional_vec_magnitude, directional_vec[1] / directional_vec_magnitude)

    normed_perpendicular_vec = get_normed_perpendicular_vector(left_edge, right_edge)

    if pivot is None:
        if h_to_w_ratio is None:
            h_to_w_ratio = 1.0 / 12
        height = get_height(left_edge, right_edge, h_to_w_ratio)
        pivot_proj = 0.5 * (left_edge[0] + right_edge[0]), 0.5 * (left_edge[1] + right_edge[1])
        pivot = compute_support_point(pivot_proj, normed_perpendicular_vec, height)
    else:
        # compute d for hesse normal form of the line through pivot with normed_perpendicular_vec
        d = pivot[0] * normed_perpendicular_vec[0] + pivot[1] * normed_perpendicular_vec[1]

        # note: n_vec is perpendicular to the perpendicular for the straight line from left edge to right edge
        # thus -> n_vec = directional_vec and n_vec * directional_vec = 1 (they are both normed)
        height = d - (left_edge[0] * directional_vec[0] + left_edge[1] * directional_vec[1])
        pivot_proj = (pivot[0] - height * normed_perpendicular_vec[0], pivot[1] - height * normed_perpendicular_vec[1])

    l_verts = [left_edge, compute_support_point(left_edge, normed_perpendicular_vec, height), pivot_proj, pivot]
    r_verts = [pivot, pivot_proj, compute_support_point(right_edge, normed_perpendicular_vec, height), right_edge]
    l_path = mpath.Path(l_verts, [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4])
    r_path = mpath.Path(r_verts, [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4])

    compound = mpath.Path.make_compound_path(l_path, r_path)
    compound_patch = mpatches.PathPatch(compound, facecolor='none', lw=2)

    angle = acos(directional_vec[0])

    return CurlyBracePathPatchResult(compound_patch, l_verts, r_verts, pivot, angle)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ref_pivot = (2, 0.5)
    left_edge = (0, 0)
    right_edge = (6, 6)

    curly_brace_path, l_verts, r_verts, pivot, angle = get_curly_brace_pathpatch(left_edge, right_edge)
    print(f"Pivot: {pivot}, Angle: {angle}, ({angle * 180 / pi:.2f} deg)")

    fig, ax = plt.subplots()
    ax.add_patch(curly_brace_path)
    ax.scatter(*zip(*l_verts, strict=True), c='red', marker='o')
    ax.scatter(*zip(*r_verts, strict=True), c='red', marker='o')
    ax.set_aspect('equal', 'box')
    plt.title('Curly Brace als Compound-Path')
    plt.show()
