"""Canonical mesh order, so prepared CAD bytes do not depend on the machine."""
import numpy as np


def split_solids(mesh):
    """Return the connected solids with solid, face and vertex order fixed by geometry."""
    import trimesh

    solids = []
    for part in mesh.split(only_watertight=False):
        # Adding zero folds -0.0 into 0.0. Vertex ids are lexicographic ranks.
        vertices, ids = np.unique(part.triangles.reshape(-1, 3) + 0.0, axis=0, return_inverse=True)
        faces = ids.reshape(-1, 3)
        # Start each triangle at its smallest vertex without changing the winding.
        faces = faces[np.arange(len(faces))[:, None], (faces.argmin(1)[:, None] + np.arange(3)) % 3]
        faces = faces[np.lexsort(faces.T[::-1])]
        solids.append(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
    return sorted(solids, key=lambda solid: (len(solid.faces), solid.triangles.tobytes()))
