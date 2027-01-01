"""Synthetic cavity boundaries shared by geometry and solver tests."""

import trimesh


def touching_cavities() -> trimesh.Trimesh:
    """Two square bipyramids share both tips but no edge or interior air."""
    vertices = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.2)]
    faces = []
    ring = [(0.25, -0.75), (1.75, -0.75), (1.75, 0.75), (0.25, 0.75)]
    for side in (1, -1):
        start = len(vertices)
        vertices.extend((side * x, side * y, 0.6) for x, y in ring)
        for i in range(4):
            a, b = start + i, start + (i + 1) % 4
            faces.extend([(0, a, b), (1, b, a)])
    return trimesh.Trimesh(vertices, faces, process=False)
