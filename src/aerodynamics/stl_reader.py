import numpy as np
import trimesh
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class PanelMesh:
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray
    face_centers: np.ndarray
    face_areas: np.ndarray
    n_faces: int


class STLReader:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._mesh: Optional[trimesh.Trimesh] = None
        self._panel_mesh: Optional[PanelMesh] = None

    def load(self) -> PanelMesh:
        self._mesh = trimesh.load(self.filepath)
        if isinstance(self._mesh, trimesh.Scene):
            self._mesh = self._mesh.dump(concatenate=True)

        vertices = np.array(self._mesh.vertices)
        faces = np.array(self._mesh.faces)
        face_normals = np.array(self._mesh.face_normals)
        face_centers = self._compute_face_centers(vertices, faces)
        face_areas = self._compute_face_areas(vertices, faces)

        self._panel_mesh = PanelMesh(
            vertices=vertices,
            faces=faces,
            face_normals=face_normals,
            face_centers=face_centers,
            face_areas=face_areas,
            n_faces=len(faces)
        )
        return self._panel_mesh

    def _compute_face_centers(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        face_centers = np.zeros((len(faces), 3))
        for i, face in enumerate(faces):
            v0, v1, v2 = vertices[face]
            face_centers[i] = (v0 + v1 + v2) / 3.0
        return face_centers

    def _compute_face_areas(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        areas = np.zeros(len(faces))
        for i, face in enumerate(faces):
            v0, v1, v2 = vertices[face]
            edge1 = v1 - v0
            edge2 = v2 - v0
            cross = np.cross(edge1, edge2)
            areas[i] = np.linalg.norm(cross) / 2.0
        return areas

    @property
    def panel_mesh(self) -> Optional[PanelMesh]:
        return self._panel_mesh

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._mesh is None:
            raise ValueError("Mesh not loaded. Call load() first.")
        return self._mesh.bounds