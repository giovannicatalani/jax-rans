"""Where points lie: in which cells, inside which surfaces, nearest to which
point of a wall. Arrays in, arrays out; nothing here knows about grids.

``mesh/overset.py`` and ``mesh/sharedwalls.py`` ask these questions.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

ON_FACE = 1e-9
"""Tolerance on ``0 <= xi <= 1``, in a cell's own coordinates."""

BOXES = 50_000
"""Boxes searched at once by ``containing`` (bounds memory)."""

CANDIDATES = 12
"""Faces tried per point by ``nearest_on_quads``, those of nearest centre."""


# --- In cells -------------------------------------------------------------------------


def containing(points: np.ndarray, boxes: np.ndarray, beyond: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of a point of ``points (n, d)`` and a hexahedron of ``boxes
    (m, 2^d, d)`` that contains it: ``(point, box, weights (pairs, 2^d))``.
    Corners in ``itertools.product((0, 1), repeat=d)`` order. Exhaustive: the
    points in the ball round each box are all tried. With ``beyond`` also the
    points up to that many cells outside, with the weights of the nearest point."""
    corners = boxes.shape[1]
    out = [(np.zeros(0, int), np.zeros(0, int), np.zeros((0, corners)))]
    if len(points) and len(boxes):
        # Only where the two sets meet: grids overlap over a small part of each.
        low, high = boxes.min(axis=1), boxes.max(axis=1)
        slack = (1e-6 + beyond) * (high - low)
        low, high = low - slack, high + slack
        kept = np.flatnonzero(np.all((high >= points.min(axis=0)) & (low <= points.max(axis=0)), axis=1))
        near = np.flatnonzero(np.all((points >= low[kept].min(axis=0, initial=np.inf))
                                     & (points <= high[kept].max(axis=0, initial=-np.inf)), axis=1))
        if kept.size and near.size:
            tree = cKDTree(points[near])
            for part in np.array_split(kept, len(kept) // BOXES + 1):
                middle = boxes[part].mean(axis=1)
                radius = np.linalg.norm(boxes[part] - middle[:, None], axis=2).max(axis=1) * (1.0 + 1e-6 + 2.0 * beyond)
                found = tree.query_ball_point(middle, radius)
                which = np.repeat(part, [len(v) for v in found])
                if not which.size:
                    continue
                who = near[np.concatenate([np.asarray(v, dtype=int) for v in found])]
                keep = np.all((points[who] >= low[which]) & (points[who] <= high[which]), axis=1)
                who, which = who[keep], which[keep]
                inside, w = multilinear_weights(points[who], boxes[which], beyond=beyond)
                out.append((who[inside], which[inside], w[inside]))
    return tuple(np.concatenate(v) for v in zip(*out))


def multilinear_weights(p: np.ndarray, corners: np.ndarray, iterations: int = 20,
                        beyond: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Whether ``p (n, d)`` lies in each hexahedron ``corners (n, 2^d, d)``, and
    the weights ``N_k(xi)`` there, ``(n, 2^d)``: Newton on ``x(xi) = p`` from
    the centre."""
    dim = p.shape[1]
    bits = np.array(list(product((0, 1), repeat=dim)), dtype=float)              # (2^d, d)

    def factors(xi):
        return np.where(bits == 1.0, xi[:, None, :], 1.0 - xi[:, None, :])        # (n, 2^d, d)

    origin = corners[:, :1]
    x, target = corners - origin, p - origin[:, 0]                               # local: less round-off
    size = np.abs(x).max(axis=(1, 2)) + 1e-300
    xi, left = np.full(p.shape, 0.5), np.arange(len(p))                          # left: not converged yet
    for _ in range(iterations):
        y, h = x[left], size[left, None, None]
        f = factors(xi[left])
        r = np.einsum("nk,nkd->nd", f.prod(axis=2), y) - target[left]
        slopes = np.stack([np.prod(np.delete(f, a, axis=2), axis=2) * (2.0 * bits[:, a] - 1.0)
                           for a in range(dim)], axis=2)                         # dN_k / dxi_a
        jacobian = np.einsum("nka,nkd->nda", slopes, y)
        singular = np.abs(np.linalg.det(jacobian / h)) < 1e-14
        jacobian[singular] = np.eye(dim) * h[singular]
        new = np.clip(xi[left] - np.linalg.solve(jacobian, r[..., None])[..., 0], -1.0, 2.0)
        moved = np.abs(new - xi[left]).max(axis=1) > 1e-12
        xi[left] = new
        left = left[moved]
        if not left.size:
            break
    solved = np.linalg.norm(np.einsum("nk,nkd->nd", factors(xi).prod(axis=2), x) - target, axis=1) < 1e-10 * size
    inside = solved & np.all((xi >= -ON_FACE - beyond) & (xi <= 1.0 + ON_FACE + beyond), axis=1)
    return inside, factors(np.clip(xi, 0.0, 1.0)).prod(axis=2)


# --- Inside surfaces ------------------------------------------------------------------


def winding_number(points: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """How often a surface turns round each point ``(n, d)``: 1 inside a
    closed one, 0 outside, a fraction if it is open (Jacobson et al., ACM
    Trans. Graph. 32(4), 2013). ``simplices (m, d, d)``: segments ``a -> b``,
    the angles they subtend over ``2 pi``; or triangles, the solid angles over
    ``4 pi``."""
    if simplices.shape[1] == 2:
        p, q = (simplices[:, k] - points[:, None] for k in range(2))
        angle = np.arctan2(p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0], np.sum(p * q, axis=2))
        return np.abs(angle.sum(axis=1)) / (2.0 * np.pi)
    return np.abs(solid_angles(points, simplices).sum(axis=1)) / (4.0 * np.pi)


def clustered_winding(points: np.ndarray, triangles: np.ndarray, weight: np.ndarray, leaf: int = 16,
                      far: float = 3.0) -> np.ndarray:
    """``sum_t weight_t omega_t / 4 pi`` at each point, ``omega`` the solid
    angle of triangle ``t``, positive seen from behind. A cluster further than
    ``far`` times its radius counts as its dipole ``A . r / |r|^3``; a nearer
    one is halved, down to ``leaf`` triangles, which are summed exactly."""
    out = np.zeros(len(points))
    mid = triangles.mean(axis=1)
    area = 0.5 * np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    stack = [(np.arange(len(triangles)), np.arange(len(points)))]
    while stack:
        c, asked = stack.pop()
        if not len(asked) or not len(c):
            continue
        x = mid[c].mean(axis=0)
        radius = np.linalg.norm(triangles[c] - x, axis=2).max()
        r = x - points[asked]
        d = np.einsum("nd,nd->n", r, r)
        away = d > (far * radius) ** 2
        out[asked[away]] += r[away] @ (weight[c, None] * area[c]).sum(axis=0) / (d[away] * np.sqrt(d[away]))
        near = asked[~away]
        if len(c) > leaf:
            c = c[np.argsort(mid[c, np.argmax(np.ptp(mid[c], axis=0))], kind="stable")]
            stack += [(c[:len(c) // 2], near), (c[len(c) // 2:], near)]
            continue
        for part in np.array_split(near, len(near) * len(c) // 2_000_000 + 1):
            out[part] += solid_angles(points[part], triangles[c]) @ weight[c]
    return out / (4.0 * np.pi)


def solid_angles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """``(n, m)``: van Oosterom and Strackee, IEEE Trans. Biomed. Eng. 30, 1983,

        tan(omega / 2) = a.(b x c) / (|a||b||c| + (a.b)|c| + (b.c)|a| + (c.a)|b|)."""
    a, b, c = (triangles[:, k] - points[:, None] for k in range(3))
    dot = lambda u, v: np.einsum("nmi,nmi->nm", u, v)  # noqa: E731
    la, lb, lc = np.sqrt(dot(a, a)), np.sqrt(dot(b, b)), np.sqrt(dot(c, c))
    return 2.0 * np.arctan2(dot(a, np.cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)


# --- On walls -------------------------------------------------------------------------


def nearest_on_quads(points: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest point ``(m, 3)`` of the bilinear faces ``quads (n, 4, 3)``,
    and its face. The face is found on its two triangles, the point on the
    face itself, the surface cells and donors see: on a twisted face the two
    differ by more than the first cell's height."""
    tree = cKDTree(quads.mean(axis=1))
    k = min(CANDIDATES, len(quads))
    out, which = np.empty(points.shape), np.empty(len(points), dtype=int)
    for part in np.array_split(np.arange(len(points)), len(points) // 50_000 + 1):
        near = tree.query(points[part], k, workers=-1)[1].reshape(len(part), k)
        p, row = points[part], np.arange(len(part))
        best, face = np.full(len(part), np.inf), np.zeros(len(part), dtype=int)
        for corners in ([0, 1, 2], [0, 2, 3]):
            t = quads[near][:, :, corners]
            d = np.linalg.norm(nearest_on_triangles(p[:, None], t[:, :, 0], t[:, :, 1], t[:, :, 2]) - p[:, None], axis=2)
            j = np.argmin(d, axis=1)
            face = np.where(d[row, j] < best, near[row, j], face)
            best = np.minimum(best, d[row, j])
        out[part], which[part] = nearest_on_bilinear(p, quads[face]), face
    return out, which


def nearest_on_bilinear(p: np.ndarray, quads: np.ndarray, iterations: int = 8) -> np.ndarray:
    """The nearest point ``(m, 3)`` to ``p`` on each face ``quads (m, 4, 3)``: Gauss-Newton in its coordinates."""
    a, b, c, d = np.moveaxis(quads, 1, 0)
    e, f, g = b - a, d - a, a - b + c - d                          # a + u e + v f + u v g
    dot = lambda x, y: np.sum(x * y, axis=1)  # noqa: E731
    u, v = np.full(len(p), 0.5), np.full(len(p), 0.5)
    at = lambda u, v: a + u[:, None] * e + v[:, None] * f + (u * v)[:, None] * g  # noqa: E731
    for _ in range(iterations):
        r, su, sv = p - at(u, v), e + v[:, None] * g, f + u[:, None] * g
        uu, vv, uv, ru, rv = dot(su, su), dot(sv, sv), dot(su, sv), dot(r, su), dot(r, sv)
        det = np.maximum(uu * vv - uv * uv, 1e-300)
        u = np.clip(u + (vv * ru - uv * rv) / det, 0.0, 1.0)
        v = np.clip(v + (uu * rv - uv * ru) / det, 0.0, 1.0)
    return at(u, v)


def nearest_on_triangles(p, a, b, c) -> np.ndarray:
    """The nearest point of each triangle ``a b c`` to ``p``, all ``(..., 3)``
    broadcast (Ericson, *Real-Time Collision Detection*, 2005, 5.1.5)."""
    dot = lambda u, v: np.sum(u * v, axis=-1)  # noqa: E731
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.maximum(dot(n, n), 1e-300)
    ap = p - a
    v, w = dot(np.cross(ap, ac), n) / nn, dot(np.cross(ab, ap), n) / nn
    inside = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    out = a + v[..., None] * ab + w[..., None] * ac
    best = np.where(inside, 0.0, np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        edge = e - s
        t = np.clip(dot(p - s, edge) / np.maximum(dot(edge, edge), 1e-300), 0.0, 1.0)
        x = s + t[..., None] * edge
        d = dot(p - x, p - x)
        closer = ~inside & (d < best)
        best = np.where(closer, d, best)
        out = np.where(closer[..., None], x, out)
    return out
