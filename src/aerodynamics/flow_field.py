import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from .stl_reader import PanelMesh
from .panel_solver import SolverResult


@dataclass
class FlowFieldPoint:
    position: np.ndarray
    velocity: np.ndarray
    pressure: float
    pressure_coefficient: float


class FlowField:
    def __init__(self, panel_mesh: PanelMesh, solver_result: SolverResult):
        self.panel_mesh = panel_mesh
        self.solver_result = solver_result
        self._velocity_field: Optional[np.ndarray] = None
        self._pressure_field: Optional[np.ndarray] = None

    def compute_velocity_field(self, x_range: Tuple[float, float],
                               y_range: Tuple[float, float],
                               z_range: Tuple[float, float],
                               resolution: int = 50) -> np.ndarray:
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        z = np.linspace(z_range[0], z_range[1], resolution)
        xv, yv, zv = np.meshgrid(x, y, z)

        velocity_field = np.zeros((*xv.shape, 3))
        return velocity_field

    def compute_streamlines(self, seed_points: np.ndarray,
                           velocity: Tuple[float, float, float],
                           steps: int = 100,
                           step_size: float = 0.1) -> np.ndarray:
        streamlines = []
        for seed in seed_points:
            streamline = self._trace_streamline(seed, velocity, steps, step_size)
            streamlines.append(streamline)
        return np.array(streamlines)

    def _trace_streamline(self, start_point: np.ndarray,
                         velocity: Tuple[float, float, float],
                         steps: int,
                         step_size: float) -> np.ndarray:
        streamline = [start_point.copy()]
        current = start_point.copy()
        v = np.array(velocity) / (np.linalg.norm(velocity) + 1e-10)

        for _ in range(steps):
            next_point = current + v * step_size
            streamline.append(next_point.copy())
            current = next_point
        return np.array(streamline)

    def compute_pressure_slice(self, axis: str = 'xy',
                               position: float = 0.0,
                               resolution: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        bounds = self.panel_mesh.vertices
        x_min, y_min, z_min = bounds.min(axis=0)
        x_max, y_max, z_max = bounds.max(axis=0)

        if axis == 'xy':
            x = np.linspace(x_min, x_max, resolution)
            y = np.linspace(y_min, y_max, resolution)
            xx, yy = np.meshgrid(x, y)
            zz = np.full_like(xx, position)
        elif axis == 'xz':
            x = np.linspace(x_min, x_max, resolution)
            z = np.linspace(z_min, z_max, resolution)
            xx, zz = np.meshgrid(x, z)
            yy = np.full_like(xx, position)
        else:
            y = np.linspace(y_min, y_max, resolution)
            z = np.linspace(z_min, z_max, resolution)
            yy, zz = np.meshgrid(y, z)
            xx = np.full_like(yy, position)

        pressure = np.zeros_like(xx)
        return xx, yy if axis == 'xy' else (xx if axis == 'xz' else None), pressure

    @staticmethod
    def compute_cp_from_velocity(velocity_magnitude: float,
                                  freestream_velocity: float) -> float:
        return 1.0 - (velocity_magnitude / (freestream_velocity + 1e-10)) ** 2

    @staticmethod
    def compute_pressure_from_cp(cp: float,
                                 density: float = 1.225,
                                 velocity: float = 50.0) -> float:
        return 0.5 * density * velocity ** 2 * (1.0 - cp)