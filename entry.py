"""Branch and bend. Run with python entry.py city.json network.json.

Build a tree over population peaks, anneal topology and geometry together,
then price extensions from points along the entire network. A second, more local search can
trade a branch for a bend or slide a junction without rebuilding the graph.
All coordinates and lengths are in km. Population weights sum to one.
"""

import heapq
import json
import math
import sys

import networkx as nx
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def goals(peaks, x, population):
    """Service priorities inferred from demand, with no rail map.

    Concentrated cities can support more intensive service. Blend the share
    in dense neighborhoods with the population in the central 10 km.
    Allow radial branches mainly when many peaks have small catchments.
    """
    tree = cKDTree(x)
    load = np.array([population[i].sum() for i in tree.query_ball_point(x, 1.5)])
    density = load / (math.pi * 1.5**2)
    urban = np.average(np.clip((density - 2100) / 3000, 0, 1), weights=population)
    core = population[np.linalg.norm(x, axis=1) < 10].sum() / population.sum()
    reach = np.clip(0.04 + 0.78 * urban + 0.32 * core, 0.60, 0.76)

    residents = (cdist(peaks, x) < 2.5) @ population
    fringe = np.maximum(0, 1 - residents / 40000).mean()
    exposure = np.clip(0.90 * (fringe - 0.10), 0.0, 0.225)
    stretch = 1.334 + 0.335 * exposure
    return reach, stretch, exposure


def make_grid(x, w):
    # Three km bins, with two km padding around the input box.
    bin_x, bin_y = ((x + 32) / 3).astype(int).T
    bins = 22 * bin_x + bin_y
    cells = np.c_[x, w][bins.argsort()]
    grid = np.r_[0, np.bincount(bins, minlength=22 * 22).cumsum()]
    return cells, grid


@njit
def d2(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    x, y = x - a[0], y - a[1]
    t = min(1.0, max(0.0, (x * dx + y * dy) / max(1e-20, dx * dx + dy * dy)))
    return (x - t * dx) ** 2 + (y - t * dy) ** 2


@njit
def hits(paths, x):
    # A two meter margin inside the service radius absorbs sampling error.
    out = np.zeros((len(paths), len(x)), np.bool_)
    for i, path in enumerate(paths):
        for j, (u, v) in enumerate(x):
            for k in range(len(path) - 1):
                if d2(u, v, path[k], path[k + 1]) <= 0.998**2:
                    out[i, j] = True
                    break
    return out


@njit
def stats(p, edges, m, n, inv, central):
    # Nonterminals come last. In the distance update, eliminate those
    # first and retain only paths between the remaining vertices.
    size = len(inv)
    d = np.full((n, n), 1e6)
    deg = np.zeros(n, np.int64)
    nbr = np.empty((n, n), np.int64)
    total = 0.0
    invalid = (1e7, 1e7, 1e7, 1e7)
    for i in range(m):
        a, b = edges[i]
        length = math.hypot(p[a, 0] - p[b, 0], p[a, 1] - p[b, 1])
        if a == b or length < 0.27 or d[a, b] < 1e6:
            return invalid
        total += length
        d[a, b] = d[b, a] = length
        nbr[a, deg[a]], nbr[b, deg[b]] = b, a
        deg[a] += 1
        deg[b] += 1
    for v in range(n):
        for j in range(deg[v]):
            u = nbr[v, j]
            for k in range(j):
                t = nbr[v, k]
                dot = (p[u, 0] - p[v, 0]) * (p[t, 0] - p[v, 0]) + (p[u, 1] - p[v, 1]) * (
                    p[t, 1] - p[v, 1]
                )
                if dot > 0.88 * d[v, u] * d[v, t]:
                    return invalid
    # There are no nonterminal leaves during the backbone search.
    # Charge every bridge conservatively using one iterative DFS.
    parent = np.full(n, -1, np.int64)
    low = np.zeros(n, np.int64)
    index = np.zeros(n, np.int64)
    index[0] = low[0] = 1
    count, i, cut = 1, 0, 0.0
    while i >= 0:
        if deg[i]:
            deg[i] -= 1
            j = nbr[i, deg[i]]
            if index[j] == 0:
                count += 1
                index[j] = low[j] = count
                parent[j] = i
                i = j
            elif j != parent[i]:
                low[i] = min(low[i], index[j])
        else:
            j = parent[i]
            if j >= 0:
                if low[i] > index[j]:
                    cut += d[i, j]
                low[j] = min(low[i], low[j])
            i = j
    if count != n:
        return invalid
    for k in range(n - 1, -1, -1):
        limit = max(k, size)
        for i in range(limit):
            via = d[i, k]
            if via >= 1e5 or i == k:
                continue
            for j in range(limit):
                d[i, j] = min(d[i, j], via + d[k, j])
    detour, core = 0.0, 0.0
    for i in range(size):
        for j in range(i):
            ratio = d[i, j] * inv[i, j]
            detour += ratio
            core += ratio * central[i, j]
    return total, cut, detour * 2 / (size * (size - 1)), core


@njit
def cover(counts, cells, grid, a, b, delta):
    # Local spatial bins store the cell ids as ranges in a sorted array.
    v = 0.0
    left = max(0, int((min(a[0], b[0]) + 31) / 3))
    right = min(21, int((max(a[0], b[0]) + 33) / 3))
    bottom = max(0, int((min(a[1], b[1]) + 31) / 3))
    top = min(21, int((max(a[1], b[1]) + 33) / 3))
    for r in range(left, right + 1):
        for j in range(grid[22 * r + bottom], grid[22 * r + top + 1]):
            if d2(cells[j, 0], cells[j, 1], a, b) <= 0.998**2:
                if counts[j] == 0:
                    v += cells[j, 2]
                counts[j] += delta
                if counts[j] == 0:
                    v -= cells[j, 2]
    return v


@njit
def objective(measures, pop, reach, stretch, cap, price, softness):
    total, cut, detour, core = measures
    deficit = max(0.0, reach - pop)
    # Estimate the length still to be built. Smooth the constraints early
    # so the search can exchange cycles without paying the full penalty.
    over = max(0.0, cut - cap * (total + 0.75 * price * deficit))
    gap = max(0.0, detour - stretch)
    focus = max(0.0, core - stretch)
    return (
        total
        + price * deficit
        + 2.7 * over**2 / (over + softness * 55)
        + 860 * gap**2 / (gap + softness * 0.15)
        + 530 * focus**2 / (focus + softness * 0.15)
        + 12 * (detour + core)
    )


@njit
def propose(p, n, edges, m, fixed, temp, remove, add):
    # Stage replacements without changing the current graph. A moved junction
    # gets a new id. Obsolete vertices are compacted on acceptance.
    mode = np.random.random()
    i = np.random.randint(m)
    flip = np.random.randint(2)
    a, b = edges[i, flip], edges[i, 1 - flip]
    remove[0] = i
    if mode < 0.082:
        # Exchange opposite edges in a quadrilateral.
        j = np.random.randint(m)
        for _ in range(4):
            pick = np.random.randint(m)
            if (p[edges[pick, 0], 0] - p[a, 0]) ** 2 + (p[edges[pick, 0], 1] - p[a, 1]) ** 2 < (
                p[edges[j, 0], 0] - p[a, 0]
            ) ** 2 + (p[edges[j, 0], 1] - p[a, 1]) ** 2:
                j = pick
        c, d = edges[j]
        if c == a or d == a or c == b or d == b:
            return 0, 0, 0
        remove[1] = j
        add[0, 0], add[0, 1] = a, c
        add[1, 0], add[1, 1] = b, d
        return 2, 2, 0
    if mode < 0.145:
        return 1, 0, 0
    if mode < 0.218:
        a = np.random.randint(n)
        b = np.random.randint(n)
        for _ in range(6):
            c = np.random.randint(n)
            if c != a and (
                b == a
                or (
                    (p[c, 0] - p[a, 0]) ** 2 + (p[c, 1] - p[a, 1]) ** 2
                    < (p[b, 0] - p[a, 0]) ** 2 + (p[b, 1] - p[a, 1]) ** 2
                )
            ):
                b = c
        if a == b:
            return 0, 0, 0
        add[0, 0], add[0, 1] = a, b
        return 0, 1, 0
    if mode < 0.415:
        # Retarget an endpoint, often by sliding through one junction.
        c = np.random.randint(n)
        if np.random.random() < 0.74:
            at = a if np.random.random() < 0.75 else b
            c = -1
            options = 0
            for j in range(m):
                if j != i and (edges[j, 0] == at or edges[j, 1] == at):
                    options += 1
                    if np.random.randint(options) == 0:
                        c = edges[j, 0] + edges[j, 1] - at
            if c < 0:
                return 0, 0, 0
        if c == b or c == a:
            return 0, 0, 0
        add[0, 0], add[0, 1] = c, b
        return 1, 1, 0
    if mode < 0.495:
        # Split a neighboring edge to shorten a connector.
        j = np.random.randint(m)
        for _ in range(6):
            k = np.random.randint(m)
            if d2(p[a, 0], p[a, 1], p[edges[k, 0]], p[edges[k, 1]]) < d2(
                p[a, 0], p[a, 1], p[edges[j, 0]], p[edges[j, 1]]
            ):
                j = k
        u, v = edges[j]
        if u == a or v == a or u == b or v == b:
            return 0, 0, 0
        f = np.random.uniform(0.16, 0.84)
        for k in range(2):
            p[n, k] = (1 - f) * p[u, k] + f * p[v, k]
        remove[1] = j
        add[0, 0], add[0, 1] = u, n
        add[1, 0], add[1, 1] = n, v
        add[2, 0], add[2, 1] = a, n
        return 2, 3, 1
    if mode < 0.655:
        # Split the edge, optionally joining a second line to the new node.
        j2, c, options = -1, -1, 0
        if np.random.random() < 0.7:
            for j in range(m):
                if j != i and (edges[j, 0] == a or edges[j, 1] == a):
                    options += 1
                    if np.random.randint(options) == 0:
                        j2 = j
                        c = edges[j, 0] + edges[j, 1] - a
        f = 0.12 + 0.60 * np.random.random()
        if c >= 0:
            for k in range(2):
                p[n, k] = (1 - f) * p[a, k] + f * 0.5 * (p[b, k] + p[c, k])
            remove[1] = j2
            add[2, 0], add[2, 1] = n, c
        else:
            offset = 0.55 * np.random.standard_normal()
            length = max(0.3, math.hypot(p[a, 0] - p[b, 0], p[a, 1] - p[b, 1]))
            for k in range(2):
                p[n, k] = (
                    (1 - f) * p[a, k]
                    + f * p[b, k]
                    + (1 - 2 * k) * offset * (p[a, 1 - k] - p[b, 1 - k]) / length
                )
        add[0, 0], add[0, 1] = a, n
        add[1, 0], add[1, 1] = n, b
        return 1 + int(c >= 0), 2 + int(c >= 0), 1
    if n == fixed:
        return 0, 0, 0
    a = np.random.randint(fixed, n)
    nr = 0
    for j in range(m):
        if edges[j, 0] == a or edges[j, 1] == a:
            remove[nr] = j
            add[nr, 0], add[nr, 1] = n, edges[j, 0] + edges[j, 1] - a
            nr += 1
    if mode < 0.79:
        # Collapse a bend or fuse a junction into a neighbor.
        j = np.random.randint(nr)
        v = add[j, 1]
        add[j, 1] = add[nr - 1, 1]
        for k in range(nr - 1):
            add[k, 0] = v
        return nr, nr - 1, 0
    scale = 0.02 + (min(1.0, temp) + 0.32) * np.random.random() ** 2
    for k in range(2):
        p[n, k] = p[a, k] + scale * np.random.standard_normal()
    return nr, nr, 1


@njit
def relax(
    p, n, edges, m, inv, central, cells, grid, reach, stretch, cap, price, steps, seed, start
):
    np.random.seed(seed)
    size = len(inv)
    counts = np.zeros(len(cells), np.int64)
    pop = 0.0
    for idx in range(m):
        a, b = edges[idx]
        pop += cover(counts, cells, grid, p[a], p[b], 1)
    met = stats(p, edges, m, n, inv, central)
    accepted = met
    best = objective(met, pop, reach, stretch, cap, price, 1.0e-6) + 0.035 * n
    answer = p[:n].copy(), edges[:m].copy()
    trial = edges.copy()
    remove = np.empty(len(p), np.int64)
    add = np.empty((len(p), 2), np.int64)
    degree = np.zeros(len(p), np.int64)
    for i in range(m):
        degree[edges[i, 0]] += 1
        degree[edges[i, 1]] += 1
    idx = np.empty(len(p), np.int64)
    mask = np.zeros(len(edges), np.bool_)
    for step in range(steps):
        temperature = start * (0.012 / start) ** (step / steps) ** 1.4
        nr, na, extra = propose(p, n, edges, m, size, temperature, remove, add)
        if nr + na == 0 or n + extra >= len(p) or m + na - nr >= len(edges):
            continue
        if extra and (abs(p[n, 0]) > 30.4 or abs(p[n, 1]) > 30.4):
            continue
        # Preserve terminal ids and compact any vacated junctions.
        deg = degree.copy()
        for j in range(nr):
            i = remove[j]
            deg[edges[i, 0]] -= 1
            deg[edges[i, 1]] -= 1
        for j in range(na):
            deg[add[j, 0]] += 1
            deg[add[j, 1]] += 1
        nn = 0
        valid = True
        for j in range(n + extra):
            if (deg[j] == 0 and j < size) or (j >= size and deg[j] == 1):
                valid = False
                break
            idx[j] = nn
            nn += int(deg[j] > 0)
        if not valid:
            continue
        q = np.empty_like(p)
        for j in range(n + extra):
            if deg[j]:
                q[idx[j], 0], q[idx[j], 1] = p[j, 0], p[j, 1]
        for j in range(nr):
            mask[remove[j]] = True
        mm = 0
        for j in range(m):
            if not mask[j]:
                trial[mm, 0], trial[mm, 1] = idx[edges[j, 0]], idx[edges[j, 1]]
                mm += 1
        for j in range(nr):
            mask[remove[j]] = False
        for j in range(na):
            trial[mm, 0], trial[mm, 1] = idx[add[j, 0]], idx[add[j, 1]]
            mm += 1
        for k in range(mm - na, mm):
            a, b = trial[k]
            for v in range(nn):
                if v != a and v != b and d2(q[v, 0], q[v, 1], q[a], q[b]) < 0.19**2:
                    valid = False
                    break
            if not valid:
                break
        if extra and valid:
            for k in range(mm - na):
                a, b = trial[k]
                if d2(q[nn - 1, 0], q[nn - 1, 1], q[a], q[b]) < 0.19**2:
                    valid = False
                    break
        if not valid:
            continue
        met = stats(q, trial, mm, nn, inv, central)
        if met[0] > 1.0e6:
            continue
        gain = 0.0
        for j in range(nr):
            i = remove[j]
            gain += cover(counts, cells, grid, p[edges[i, 0]], p[edges[i, 1]], -1)
        for j in range(na):
            gain += cover(counts, cells, grid, p[add[j, 0]], p[add[j, 1]], 1)
        softness = max(1.0e-6, 1 - 1.12 * step / steps) ** 2
        current = objective(accepted, pop, reach, stretch, cap, price, softness) + 0.035 * n
        value = objective(met, pop + gain, reach, stretch, cap, price, softness) + 0.035 * nn
        if value < current or np.random.random() < math.exp((current - value) / temperature):
            degree[:] = 0
            for j in range(n + extra):
                if deg[j]:
                    degree[idx[j]] = deg[j]
            n, m, p, edges, trial = nn, mm, q, trial, edges
            accepted, pop = met, pop + gain
            current = objective(met, pop, reach, stretch, cap, price, 1.0e-6) + 0.035 * n
            if current < best:
                best = current
                answer = p[:n].copy(), edges[:m].copy()
        else:
            for j in range(na):
                cover(counts, cells, grid, p[add[j, 0]], p[add[j, 1]], -1)
            for j in range(nr):
                i = remove[j]
                cover(counts, cells, grid, p[edges[i, 0]], p[edges[i, 1]], 1)
    return answer


def backbone(p, cells, grid, targets, price, seed):
    dist = cdist(p, p)
    inv = 1 / (dist + np.eye(len(p)))
    # Hedge against a subset concentrated near the center and high peaks.
    importance = np.exp(-np.linalg.norm(p, axis=1) / 15) / (1 + np.arange(len(p)) / 35)
    joint = np.outer(importance, importance)
    joint /= np.tril(joint, -1).sum()
    tree = minimum_spanning_tree(dist).tocoo()
    n, m = len(p), len(tree.row)
    vertices = np.zeros((200, 2))
    edges = np.zeros((240, 2), np.int64)
    vertices[:n], edges[:m] = p, np.c_[tree.row, tree.col]
    coords, links = relax(
        vertices, n, edges, m, inv, joint, cells, grid, *targets, price, 300000, seed, 1.16
    )
    return {"nodes": coords.tolist(), "links": links.tolist(), "peaks": list(range(n))}


@njit
def clear_branch(a, b, u, v, points, edges):
    # Start at u when u == v. Otherwise split the segment from u to v.
    dx, dy = b[0] - a[0], b[1] - a[1]
    for i, j in edges:
        if d2(b[0], b[1], points[i], points[j]) < 0.20**2:
            return False
        for k in (i, j):
            point = points[k]
            if k != u and k != v and d2(point[0], point[1], a, b) < 0.18**2:
                return False
            at_fork = u == v and (i == u or j == u) and k != u
            if at_fork or (u != v and (k == u or k == v)):
                px, py = point[0] - a[0], point[1] - a[1]
                if px * dx + py * dy > 0.91 * math.sqrt((px * px + py * py) * (dx * dx + dy * dy)):
                    return False
    return True


@njit
def best_ray(a, x, w, remaining):
    # Optimize the endpoint along each bearing by visiting disk entries in order.
    delta = x - a
    ids = np.where((delta[:, 0] ** 2 + delta[:, 1] ** 2 < 7.0**2) & (w > 0.0))[0]
    near = delta[ids]
    n = len(ids)
    dx = np.empty(n * 3 + 64)
    dy = np.empty_like(dx)
    m = 0
    for i in range(64):
        t = i * (math.pi / 32)
        dx[m], dy[m] = math.cos(t), math.sin(t)
        m += 1
    for u, v in near:
        r = math.sqrt(u * u + v * v)
        c = math.sqrt(max(0.0, r * r - 0.997**2))
        if r > 0.997 and r < 4.5:
            dx[m], dy[m] = u / r, v / r
            dx[m + 1], dy[m + 1] = (u * c + v * 0.997) / r**2, (v * c - u * 0.997) / r**2
            dx[m + 2], dy[m + 2] = (u * c - v * 0.997) / r**2, (v * c + u * 0.997) / r**2
            m += 3
    best, bx, by = 0.0, 0.0, 0.0
    lengths, loads = np.empty(n), np.empty(n)
    for k in range(m):
        tx, ty = dx[k], dy[k]
        count = 0
        for j in range(n):
            u, v = near[j, 0], near[j, 1]
            f = u * tx + v * ty
            if f <= 0:
                continue
            h2 = 0.998**2 - (u * ty - v * tx) ** 2
            if h2 < 0:
                continue
            length = max(0.60, f - math.sqrt(h2) + 0.0001)
            if length > 6 or abs(a[0] + tx * length) > 30.45 or abs(a[1] + ty * length) > 30.45:
                continue
            l = count
            while l > 0 and lengths[l - 1] > length:
                lengths[l], loads[l] = lengths[l - 1], loads[l - 1]
                l -= 1
            lengths[l], loads[l] = length, w[ids[j]]
            count += 1
        pop = 0.0
        for l in range(count):
            pop += loads[l]
            q = min(pop, remaining) / (lengths[l] + 0.14)
            if q > best:
                best, bx, by = q, lengths[l] * tx, lengths[l] * ty
    return best, bx, by


def extend(net, x, w, target):
    # Scores in this lazy queue are upper bounds as demand is served.
    nodes = [np.array(p) for p in net["nodes"]]
    edges = [tuple(e) for e in net["links"]]
    paths = np.array(nodes)[np.asarray(edges)]
    weight = w * (~hits(paths, x).any(axis=0))
    queue = []

    def offer(idx):
        a, b = edges[idx]
        d = np.linalg.norm(nodes[b] - nodes[a])
        for k in range(max(1, int(d / 0.36))):
            heapq.heappush(queue, (-1.0, idx, k / max(1, int(d / 0.36)), -1, None))
        heapq.heappush(queue, (-1.0, idx, 1.0, -1, None))

    for i in range(len(edges)):
        offer(i)
    step = 0
    while queue and step < 420:
        need = weight.sum() + target - 1
        if need <= 0.0:
            break
        _neg, i, f, when, vec = heapq.heappop(queue)
        if edges[i] is None:
            continue
        a, b = edges[i]
        p = nodes[a] + (nodes[b] - nodes[a]) * f
        if when != step:
            gain, dx, dy = best_ray(p, x, weight, need)
            if gain > 0:
                heapq.heappush(queue, (-gain, i, f, step, (dx, dy)))
            continue
        q = p + vec
        ends = (a, a) if f == 0 else (b, b) if f == 1 else (a, b)
        if not clear_branch(p, q, *ends, np.asarray(nodes), np.array([e for e in edges if e])):
            continue
        if f == 0 or f == 1:
            u = a if f == 0 else b
        else:
            u = len(nodes)
            nodes.append(p)
            edges[i] = None
            edges.extend([(a, u), (u, b)])
            offer(len(edges) - 2)
            offer(len(edges) - 1)
        edges.append((u, len(nodes)))
        nodes.append(q)
        offer(len(edges) - 1)
        weight[hits(np.array([[p, q]]), x)[0]] = 0
        step += 1
    return {
        "nodes": np.array(nodes).tolist(),
        "links": [list(e) for e in edges if e],
        "peaks": net["peaks"],
    }


def traffic(p, e, n):
    # Keep one path per terminal pair. Its cost after edits bounds the cost
    # of the new shortest path from above.
    a, b = e.T
    length = np.linalg.norm(p[a] - p[b], axis=1)
    graph = csr_matrix((length, (a, b)), shape=(len(p), len(p)))
    _dist, pred = dijkstra(graph + graph.T, indices=np.arange(n), return_predecessors=True)
    load = np.zeros((len(p), len(p)))
    inv = 2 / (cdist(p[:n], p[:n]) + np.eye(n)) / (n * (n - 1))
    for i in range(n):
        for j in range(i):
            u = j
            while u != i:
                v = pred[i, u]
                load[u, v] += inv[i, j]
                u = v
    return load[a, b] + load[b, a]


def vulnerable(edges, load):
    # A bridge that carries any peak pairs is exactly a vulnerable link.
    graph = nx.Graph()
    graph.add_edges_from(edges)
    bridges = {tuple(sorted(edge)) for edge in nx.bridges(graph)}
    return np.array(
        [flow > 0 and (min(a, b), max(a, b)) in bridges for flow, (a, b) in zip(load, edges)], float
    )


@njit
def allowed(p, edges, m, mask, added, na, moving):
    for i in range(na):
        u, v = added[i]
        a, b = p[u], p[v]
        for j in range(m + i):
            if j < m:
                if mask[j]:
                    continue
                c, d = edges[j]
            else:
                c, d = added[j - m]
            if u == c or u == d or v == c or v == d:
                if u == c or u == d:
                    start, end = a, b
                    f = p[c + d - u]
                else:
                    start, end = b, a
                    f = p[c + d - v]
                x, y = end[0] - start[0], end[1] - start[1]
                g, h = f[0] - start[0], f[1] - start[1]
                if x * g + y * h > 0.91 * math.sqrt((x * x + y * y) * (g * g + h * h)):
                    return False
            else:
                if d2(p[c, 0], p[c, 1], a, b) < 0.16**2 or d2(p[d, 0], p[d, 1], a, b) < 0.16**2:
                    return False
                if u == moving and d2(a[0], a[1], p[c], p[d]) < 0.16**2:
                    return False
    return True


@njit
def tune(
    p, n, edges, m, flow, risk, fixed, cells, grid, target, limit, cap, price, steps, seed, heat
):
    np.random.seed(seed)
    counts = np.zeros(len(cells), np.int64)
    lengths = np.zeros(len(edges))
    pop, total, stretch = 0.0, 0.0, 0.0
    for i in range(m):
        u, v = edges[i]
        a, b = p[u], p[v]
        pop += cover(counts, cells, grid, a, b, 1)
        lengths[i] = math.hypot(a[0] - b[0], a[1] - b[1])
        total += lengths[i]
        stretch += flow[i] * lengths[i]
    # Allowed moves preserve the load on each surviving path. Collapse
    # only free bends or unneeded branch tips, never a fixed terminal.
    limit = max(stretch, limit)
    cut = lengths @ risk
    cap = max(cap, cut / total)
    split = np.zeros(len(edges))
    answer = p[:n].copy(), edges[:m].copy()
    best = total + price * max(0.0, target - pop) + 0.02 * n
    value = best
    remove = np.zeros(len(edges), np.int64)
    add = np.zeros((len(edges), 2), np.int64)
    weight = np.zeros(len(edges))
    lens = np.zeros(len(edges))
    mask = np.zeros(len(edges), np.bool_)
    for step in range(steps):
        temp = heat * (0.015 ** (step / steps))
        mode = np.random.random()
        if mode < 0.26 or n == fixed:
            if n >= len(p) - 1 or m >= len(edges) - 1:
                continue
            i = np.random.randint(m)
            u, v = edges[i]
            if lengths[i] < 0.63:
                continue
            f = 0.16 + 0.68 * np.random.random()
            offset = 0.34 * np.random.standard_normal()
            for k in range(2):
                p[n, k] = (
                    p[u, k] * (1 - f)
                    + p[v, k] * f
                    + (1 - 2 * k) * offset * (p[u, 1 - k] - p[v, 1 - k]) / lengths[i]
                )
            nr, na, old = 1, 2, -1
            remove[0] = i
            add[0, 0], add[0, 1], add[1, 0], add[1, 1] = n, u, n, v
            weight[0], weight[1] = flow[i], flow[i]
            split[0], split[1] = risk[i], risk[i]
        else:
            old = np.random.randint(fixed, n)
            nr = 0
            for i in range(m):
                if edges[i, 0] == old or edges[i, 1] == old:
                    remove[nr] = i
                    add[nr, 0], add[nr, 1] = n, edges[i, 0] + edges[i, 1] - old
                    weight[nr] = flow[i]
                    split[nr] = risk[i]
                    nr += 1
            na = nr
            if mode < 0.41 and nr <= 2:
                if nr == 2:
                    add[0, 0] = add[1, 1]
                na = nr - 1
            else:
                scale = 0.009 + (0.32 + temp) * np.random.random() ** 2
                for k in range(2):
                    p[n, k] = p[old, k] + scale * np.random.standard_normal()
        moving = na == nr or old == -1
        if moving and (abs(p[n, 0]) > 30.4 or abs(p[n, 1]) > 30.4):
            continue
        delta, direct, gain, exposure = 0.0, 0.0, 0.0, 0.0
        valid = True
        for j in range(na):
            a, b = p[add[j, 0]], p[add[j, 1]]
            length = math.hypot(a[0] - b[0], a[1] - b[1])
            if length < 0.28:
                valid = False
                break
            lens[j] = length
            delta += length
            direct += weight[j] * length
            exposure += split[j] * length
        if not valid:
            continue
        for j in range(nr):
            i = remove[j]
            mask[i] = True
            delta -= lengths[i]
            direct -= flow[i] * lengths[i]
            exposure -= risk[i] * lengths[i]
            gain += cover(counts, cells, grid, p[edges[i, 0]], p[edges[i, 1]], -1)
        for j in range(na):
            gain += cover(counts, cells, grid, p[add[j, 0]], p[add[j, 1]], 1)
        nn = n + int(moving) - int(old >= 0)
        new = (
            total
            + delta
            + price * max(0.0, target - pop - gain)
            + 1050 * max(0.0, stretch + direct - limit)
            + 1.9 * max(0.0, cut + exposure - cap * (total + delta))
            + 0.02 * nn
        )
        if (new <= value or np.random.random() < math.exp((value - new) / temp)) and allowed(
            p, edges, m, mask, add, na, n
        ):
            if moving and old >= 0:
                p[old, 0], p[old, 1] = p[n, 0], p[n, 1]
            mm = 0
            for j in range(m):
                if mask[j]:
                    continue
                for k in range(2):
                    a = edges[j, k]
                    edges[mm, k] = old if not moving and a == n - 1 else a
                flow[mm], lengths[mm] = flow[j], lengths[j]
                risk[mm] = risk[j]
                mm += 1
            for j in range(na):
                for k in range(2):
                    a = add[j, k]
                    edges[mm, k] = old if old >= 0 and a == (n if moving else n - 1) else a
                flow[mm], lengths[mm] = weight[j], lens[j]
                risk[mm] = split[j]
                mm += 1
            if not moving:
                p[old, 0], p[old, 1] = p[n - 1, 0], p[n - 1, 1]
            pop, total, stretch = pop + gain, total + delta, stretch + direct
            cut += exposure
            m, n, value = mm, nn, new
            if value < best:
                best = value
                answer = p[:n].copy(), edges[:m].copy()
        else:
            for j in range(na):
                cover(counts, cells, grid, p[add[j, 0]], p[add[j, 1]], -1)
            for j in range(nr):
                i = remove[j]
                cover(counts, cells, grid, p[edges[i, 0]], p[edges[i, 1]], 1)
        for j in range(nr):
            mask[remove[j]] = False
    return answer


def refine(net, cells, grid, reach, limit, cap, price, steps, seed, heat):
    coords = np.array(net["nodes"])
    links = np.array(net["links"])
    fixed = len(net["peaks"])
    n, m = len(coords), len(links)
    p, e, load = np.zeros((n + 250, 2)), np.zeros((m + 250, 2), np.int64), np.zeros(m + 250)
    p[:n], e[:m], load[:m] = coords, links, traffic(coords, links, fixed)
    risk = np.zeros_like(load)
    risk[:m] = vulnerable(links, load[:m])
    coords, links = tune(
        p, n, e, m, load, risk, fixed, cells, grid, reach, limit, cap, price, steps, seed, heat
    )
    return {"nodes": coords.tolist(), "links": links.tolist(), "peaks": net["peaks"]}


def rank(net, x, w, targets):
    # An edge with no peak traffic cannot be a bridge between terminals.
    # Any bridge that strands a subset also separates the full set.
    reach, stretch, cap = targets
    p = np.asarray(net["nodes"])
    e = np.asarray(net["links"])
    load = traffic(p, e, len(net["peaks"]))
    sizes = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    cut = sizes @ vulnerable(e, load)
    total = sizes.sum()
    deficit = reach - w[hits(p[e], x).any(axis=0)].sum()
    return (
        total
        + 4 * max(0.0, cut - total * (cap + 0.013))
        + 1100 * max(0.0, sizes @ load - stretch - 0.016)
        + 3000 * max(0.0, deficit)
    )


def design(city):
    peaks = np.asarray(city["peaks"], float)
    people = np.asarray(city["people"], float)
    x, population = people[:, :2].copy(), people[:, 2].copy()
    targets = goals(peaks, x, population)
    reach, stretch, cap = targets
    w = population / population.sum()
    cells, grid = make_grid(x, w)
    # Effective number of populated cells scales the cost of buying reach.
    scale = np.clip(1 / (w @ w) / 1500, 0.59, 1.55)
    # Different prices encourage different topologies. Compare them only
    # after the cost of serving the remaining population is known.
    pool = []
    prices = (185.0, 270.0, 355.0, 220.0, 300.0, 165.0, 245.0, 415.0)
    for trial, price in enumerate(prices):
        base = backbone(peaks, cells, grid, targets, price * scale, 1787 + trial)
        net = extend(base, x, w, reach)
        pool.append((rank(net, x, w, targets), trial, net))
    pool.sort()
    best, _, winner = pool[0]
    for _, _, net in pool[:5]:
        # First let expensive branches disappear, then protect reach.
        for stage, (price, heat) in enumerate(((515.0, 0.135), (1020.0, 0.057))):
            net = refine(
                net,
                cells,
                grid,
                reach,
                stretch + 0.014,
                cap + 0.009,
                price * scale,
                265000,
                183 + stage,
                heat,
            )
            net = extend(net, x, w, reach)
            cost = rank(net, x, w, targets)
            if cost < best:
                best, winner = cost, net
    # Finish with a cool pass and keep the earlier solution in reserve.
    net = refine(
        winner, cells, grid, reach, stretch + 0.014, cap + 0.009, 1175.0 * scale, 260000, 211, 0.026
    )
    net = extend(net, x, w, reach)
    return net if rank(net, x, w, targets) < best else winner


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        solution = design(json.load(source))
    with open(sys.argv[2], "w") as sink:
        json.dump(solution, sink, separators=(",", ":"))
