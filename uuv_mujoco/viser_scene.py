"""Mesh compaction and the original scene constructor for existing clients."""

import numpy as np

from .station_session import LiveView as PoolScene  # Re-export the same scene lifecycle.


def compact_mesh(vertices, faces):
    """Cluster one visual mesh in 2 mm cells, preserving separate parts and colors."""
    keys = np.rint(vertices / .002).astype(np.int32)
    _, indices, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    indices = indices.reshape(-1)
    centers = np.column_stack([np.bincount(indices, weights=axis) / counts for axis in vertices.T])
    triangles = indices[faces]
    i, j, k = triangles.T
    triangles = triangles[(i != j) & (i != k) & (j != k)]
    if not len(triangles):
        return vertices, faces
    # Front and back faces use the same double-sided material.
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    return centers.astype(vertices.dtype), triangles[np.sort(first)].astype(faces.dtype)
