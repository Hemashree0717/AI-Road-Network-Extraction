"""Pixel-space road skeleton and graph utilities for RoadVision AI.
All coordinates and lengths are pixels unless georeferencing is supplied separately.
"""
from collections import deque
import cv2
import numpy as np


def skeletonize_mask(mask):
    binary = np.asarray(mask) > 127
    try:
        from skimage.morphology import skeletonize
        return skeletonize(binary).astype(np.uint8)
    except Exception:
        # Morphological skeleton fallback.
        img = binary.astype(np.uint8) * 255
        skel = np.zeros_like(img)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while cv2.countNonZero(img):
            eroded = cv2.erode(img, kernel)
            opened = cv2.dilate(eroded, kernel)
            skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
            img = eroded
        return (skel > 0).astype(np.uint8)


def _neighbors(y, x, h, w):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w:
                yield yy, xx


def build_pixel_graph(mask, max_pixels=180000):
    """Compress a skeleton into junction/end nodes and traced edges."""
    sk = skeletonize_mask(mask)
    h, w = sk.shape
    ys, xs = np.nonzero(sk)
    if len(xs) > max_pixels:
        scale = (max_pixels / len(xs)) ** 0.5
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        sk = cv2.resize(sk, (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = sk.shape
    coords = set(zip(*np.nonzero(sk)))
    degree = {}
    for y, x in coords:
        degree[(y, x)] = sum((ny, nx) in coords for ny, nx in _neighbors(y, x, h, w))

    # Cluster adjacent junction pixels into one graph node; endpoints remain individual nodes.
    special = {p for p, d in degree.items() if d != 2}
    clusters, seen = [], set()
    for p in special:
        if p in seen:
            continue
        q, group = [p], []
        seen.add(p)
        while q:
            cur = q.pop()
            group.append(cur)
            for n in _neighbors(*cur, h, w):
                if n in special and n not in seen:
                    seen.add(n); q.append(n)
        clusters.append(group)

    node_id = {}
    nodes = []
    for group in clusters:
        cy = float(np.mean([p[0] for p in group])); cx = float(np.mean([p[1] for p in group]))
        nid = len(nodes)
        kind = "intersection" if max(degree[p] for p in group) >= 3 else "dead_end" if any(degree[p] <= 1 for p in group) else "junction"
        nodes.append({"id": nid, "x": round(cx, 2), "y": round(cy, 2), "type": kind})
        for p in group: node_id[p] = nid

    visited = set(); edges = []
    for group in clusters:
        for start in group:
            sid = node_id[start]
            for nxt in _neighbors(*start, h, w):
                if nxt not in coords or (start, nxt) in visited or (nxt, start) in visited:
                    continue
                path = [start, nxt]; visited.add((start, nxt)); prev, cur = start, nxt
                target = node_id.get(cur)
                guard = 0
                while target is None and guard < h * w:
                    options = [p for p in _neighbors(*cur, h, w) if p in coords and p != prev]
                    if not options: break
                    nn = options[0]
                    if (cur, nn) in visited or (nn, cur) in visited: break
                    visited.add((cur, nn)); path.append(nn); prev, cur = cur, nn
                    target = node_id.get(cur); guard += 1
                if target is not None and target != sid:
                    length = sum(float(np.hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])) for i in range(len(path)-1))
                    edges.append({"id": len(edges), "source": sid, "target": target, "length_pixels": round(length, 2), "coordinates": [[int(x), int(y)] for y, x in path]})

    # Connected components in the binary road mask identify disconnected regions.
    n, labels = cv2.connectedComponents((np.asarray(mask) > 127).astype(np.uint8), 8)
    dead_ends = sum(n.get("type") == "dead_end" for n in nodes)
    intersections = sum(n.get("type") == "intersection" for n in nodes)
    return {
        "image_width": int(w), "image_height": int(h), "nodes": nodes, "edges": edges,
        "node_count": len(nodes), "edge_count": len(edges),
        "intersection_count": intersections, "dead_end_count": dead_ends,
        "disconnected_road_regions": max(0, int(n) - 1),
        "note": "Graph coordinates and edge lengths are image pixels, not geographic coordinates. Small junction clusters are approximated from the skeleton."
    }


def density_grid(mask, rows=5, cols=5):
    binary = (np.asarray(mask) > 127).astype(np.uint8)
    h, w = binary.shape
    cells = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r*h//rows, (r+1)*h//rows
            x0, x1 = c*w//cols, (c+1)*w//cols
            cell = binary[y0:y1, x0:x1]
            pct = float(cell.mean()*100) if cell.size else 0.0
            cells.append({"row": r, "column": c, "x": x0, "y": y0, "width": x1-x0, "height": y1-y0,
                          "road_density_percent": round(pct, 2), "low_density": pct < 2.0})
    return {"rows": rows, "columns": cols, "cells": cells,
            "lowest_density_cells": sorted(cells, key=lambda z: z["road_density_percent"])[:5],
            "note": "Grid density is the percentage of road-mask pixels in each image cell."}
