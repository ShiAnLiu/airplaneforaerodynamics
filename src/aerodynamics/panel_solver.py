import numpy as np
from numba import jit
from typing import Optional, Tuple
from dataclasses import dataclass

from .stl_reader import PanelMesh


@dataclass
class SolverResult:
    panel_strengths: np.ndarray
    normal_velocities: np.ndarray
    pressure_coefficients: np.ndarray
    lift_coefficient: float
    drag_coefficient: float


class PanelSolver:
    def __init__(self, panel_mesh: PanelMesh):
        self.panel_mesh = panel_mesh
        self._influence_matrix: Optional[np.ndarray] = None
        self._rhs: Optional[np.ndarray] = None

    def solve(self, velocity: Tuple[float, float, float] = (1.0, 0.0, 0.0),
              density: float = 1.225) -> SolverResult:
        n = self.panel_mesh.n_faces
        vertices = self.panel_mesh.vertices
        faces = self.panel_mesh.faces
        face_centers = self.panel_mesh.face_centers
        face_normals = self.panel_mesh.face_normals
        face_areas = self.panel_mesh.face_areas

        velocity = np.array(velocity)
        v_mag = np.linalg.norm(velocity)
        if v_mag > 0:
            v_hat = velocity / v_mag
        else:
            v_hat = np.array([1.0, 0.0, 0.0])

        if self._influence_matrix is None:
            self._influence_matrix = self._build_influence_matrix(
                vertices, faces, face_centers, face_normals, n
            )

        self._rhs = np.zeros(n)
        for i in range(n):
            self._rhs[i] = -np.dot(v_hat, face_normals[i]) * v_mag

        panel_strengths = np.linalg.solve(self._influence_matrix, self._rhs)

        normal_velocities = np.zeros(n)
        for i in range(n):
            induced_v = self._compute_induced_velocity(
                i, panel_strengths, vertices, faces, face_centers, face_normals, n
            )
            normal_velocities[i] = np.dot(induced_v + velocity, face_normals[i])

        pressure_coefficients = np.zeros(n)
        for i in range(n):
            v_local_sq = normal_velocities[i] ** 2
            pressure_coefficients[i] = 1.0 - (v_local_sq / (v_mag ** 2 + 1e-10))

        drag_coefficient = self._compute_drag_coefficient(
            pressure_coefficients, face_normals, face_areas, v_hat
        )
        lift_coefficient = self._compute_lift_coefficient(
            pressure_coefficients, face_normals, face_areas, v_hat
        )

        return SolverResult(
            panel_strengths=panel_strengths,
            normal_velocities=normal_velocities,
            pressure_coefficients=pressure_coefficients,
            lift_coefficient=lift_coefficient,
            drag_coefficient=drag_coefficient
        )

    def _build_influence_matrix(self, vertices: np.ndarray, faces: np.ndarray,
                                face_centers: np.ndarray, face_normals: np.ndarray,
                                n: int) -> np.ndarray:
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i, j] = 0.5
                else:
                    r = face_centers[j] - face_centers[i]
                    r_norm = np.linalg.norm(r)
                    if r_norm < 1e-10:
                        matrix[i, j] = 0.5
                    else:
                        face_area_j = self._compute_face_area(vertices, faces[j])
                        matrix[i, j] = self._doublet_influence(r, face_normals[j], face_area_j)
        return matrix

    @staticmethod
    @jit(nopython=True)
    def _doublet_influence(r: np.ndarray, normal: np.ndarray, area: float) -> float:
        r_norm = np.linalg.norm(r)
        if r_norm < 1e-10:
            return 0.5
        coef = 1.0 / (4.0 * np.pi * r_norm ** 3)
        return coef * np.dot(r, normal) * area

    @staticmethod
    @jit(nopython=True)
    def _compute_face_area(vertices: np.ndarray, face: np.ndarray) -> float:
        v0, v1, v2 = vertices[face]
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross = np.cross(edge1, edge2)
        return np.linalg.norm(cross) / 2.0

    def _compute_induced_velocity(self, i: int, strengths: np.ndarray,
                                  vertices: np.ndarray, faces: np.ndarray,
                                  face_centers: np.ndarray, face_normals: np.ndarray,
                                  n: int) -> np.ndarray:
        velocity = np.zeros(3)
        for j in range(n):
            if i == j:
                continue
            r = face_centers[j] - face_centers[i]
            r_norm = np.linalg.norm(r)
            if r_norm < 1e-10:
                continue
            face_area_j = self._compute_face_area(vertices, faces[j])
            strength = strengths[j]
            coef = strength * face_area_j / (4.0 * np.pi * r_norm ** 3)
            velocity += coef * np.cross(r, face_normals[j])
        return velocity

    @staticmethod
    def _compute_drag_coefficient(cp: np.ndarray, normals: np.ndarray,
                                  areas: np.ndarray, v_hat: np.ndarray) -> float:
        drag = 0.0
        for i in range(len(cp)):
            drag += cp[i] * np.dot(normals[i], v_hat) * areas[i]
        return -drag

    @staticmethod
    def _compute_lift_coefficient(cp: np.ndarray, normals: np.ndarray,
                                  areas: np.ndarray, v_hat: np.ndarray) -> float:
        lift_direction = np.array([0.0, 1.0, 0.0])
        lift = 0.0
        for i in range(len(cp)):
            lift += cp[i] * np.dot(normals[i], lift_direction) * areas[i]
        return -lift

    def update_geometry(self, panel_mesh: PanelMesh):
        self.panel_mesh = panel_mesh
        self._influence_matrix = None
        self._rhs = None