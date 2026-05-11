import numpy as np
import pyvista as pv
from pyvista import _vtk
from typing import Optional, Tuple, List
from dataclasses import dataclass

from .stl_reader import PanelMesh
from .panel_solver import SolverResult


@dataclass
class VisualizerConfig:
    title: str = "Airplane Aerodynamics CFD"
    window_size: Tuple[int, int] = (1280, 720)
    show_axes: bool = True
    show_grid: bool = True
    cmap_pressure: str = "RdBu_r"
    cmap_velocity: str = "viridis"


class AerodynamicsVisualizer:
    def __init__(self, panel_mesh: PanelMesh,
                 config: Optional[VisualizerConfig] = None):
        self.panel_mesh = panel_mesh
        self.config = config or VisualizerConfig()
        self._plotter: Optional[pv.Plotter] = None
        self._mesh_actor: Optional[_vtk.vtkActor] = None
        self._streamline_actors: List = []
        self._slice_actors: List = []
        self._current_cp: Optional[np.ndarray] = None
        self._current_velocity: Tuple[float, float, float] = (50.0, 0.0, 0.0)
        self._current_aoa: float = 0.0
        self._current_sideslip: float = 0.0
        self._visualization_mode: str = "pressure"
        self._auto_update = True

    def setup_plotter(self):
        self._plotter = pv.Plotter(window_size=self.config.window_size,
                                    title=self.config.title)
        if self.config.show_axes:
            self._plotter.add_axes()
        if self.config.show_grid:
            self._plotter.show_grid()

    def create_mesh_actor(self, cp: Optional[np.ndarray] = None):
        vertices = self.panel_mesh.vertices
        faces = self.panel_mesh.faces

        cells = np.hstack([[3] + list(f) for f in faces])
        points = pv.PolyData(vertices, cells)

        if cp is not None:
            self._current_cp = cp
            self._mesh_actor = self._plotter.add_mesh(
                points,
                scalars=cp,
                cmap=self.config.cmap_pressure,
                show_edges=True,
                edge_color="gray",
                smooth_shading=True
            )
        else:
            self._mesh_actor = self._plotter.add_mesh(
                points,
                color="lightblue",
                show_edges=True,
                edge_color="gray",
                smooth_shading=True
            )

    def update_pressure(self, cp: np.ndarray):
        self._current_cp = cp
        if self._mesh_actor is not None and self._plotter is not None:
            points = self._mesh_actor.GetMapper().GetInput()
            vtk_arr = _vtk.numpy_to_vtk(cp, deep=True)
            points.GetPointData().SetScalars(vtk_arr)
            points.Modified()
            self._plotter.render()

    def add_streamlines(self, velocity: Tuple[float, float, float],
                       num_lines: int = 20,
                       seed_offset: float = 2.0):
        self._clear_streamlines()

        bounds = self.panel_mesh.vertices
        x_min, y_min, z_min = bounds.min(axis=0)
        x_max, y_max, z_max = bounds.max(axis=0)

        y_coords = np.linspace(y_min + 0.1 * (y_max - y_min),
                               y_max - 0.1 * (y_max - y_min),
                               num_lines)
        z_coords = np.linspace(z_min + 0.1 * (z_max - z_min),
                               z_max - 0.1 * (z_max - z_min),
                               num_lines)

        for y in y_coords:
            for z in z_coords:
                seed_point = np.array([x_min - seed_offset, y, z])
                line = self._trace_streamline(seed_point, velocity, steps=50, step=0.2)
                if line is not None and len(line) > 1:
                    pline = pv.lines_from_points(line)
                    actor = self._plotter.add_mesh(pline, color="darkblue",
                                                   line_width=1, opacity=0.6)
                    self._streamline_actors.append(actor)

    def _trace_streamline(self, start: np.ndarray,
                          velocity: Tuple[float, float, float],
                          steps: int, step: float) -> Optional[np.ndarray]:
        v = np.array(velocity) / (np.linalg.norm(velocity) + 1e-10)
        points = [start.copy()]

        bounds = self.panel_mesh.vertices
        x_max = bounds[:, 0].max()

        current = start.copy()
        for _ in range(steps):
            next_p = current + v * step
            if next_p[0] > x_max + 1.0:
                break
            current = next_p
            points.append(current.copy())

        return np.array(points) if len(points) > 1 else None

    def _clear_streamlines(self):
        for actor in self._streamline_actors:
            if actor in self._plotter.renderer.actors:
                self._plotter.remove_actor(actor)
        self._streamline_actors.clear()

    def add_particles(self, velocity: Tuple[float, float, float],
                     num_particles: int = 100,
                     seed_offset: float = 2.0):
        bounds = self.panel_mesh.vertices
        x_min, y_min, z_min = bounds.min(axis=0)
        x_max, y_max, z_max = bounds.max(axis=0)

        positions = np.random.uniform(
            low=[x_min - seed_offset, y_min, z_min],
            high=[x_min - 0.5, y_max, z_max],
            size=(num_particles, 3)
        )

        point_cloud = pv.PolyData(positions)
        self._particle_actor = self._plotter.add_mesh(
            point_cloud,
            color="red",
            point_size=5.0,
            render_points_as_spheres=True
        )
        self._particle_positions = positions.copy()
        self._particle_velocity = np.array(velocity)

    def update_particles(self, dt: float = 0.01):
        if not hasattr(self, '_particle_positions'):
            return

        bounds = self.panel_mesh.vertices
        x_min = bounds[:, 0].min()

        self._particle_positions += self._particle_velocity * dt

        mask = self._particle_positions[:, 0] < x_min - 3.0
        self._particle_positions[mask] = np.random.uniform(
            low=[x_min - 2.5, bounds[:, 1].min(), bounds[:, 2].min()],
            high=[x_min - 1.0, bounds[:, 1].max(), bounds[:, 2].max()],
            size=(mask.sum(), 3)
        )

        point_cloud = pv.PolyData(self._particle_positions)
        self._plotter.update_coordinates(point_cloud.points, render=False)

    def add_pressure_slice(self, axis: str = 'xy', position: float = 0.0):
        self._clear_slices()

        bounds = self.panel_mesh.vertices
        x_min, y_min, z_min = bounds.min(axis=0)
        x_max, y_max, z_max = bounds.max(axis=0)

        if axis == 'xy':
            xx = np.linspace(x_min - 1, x_max + 1, 50)
            yy = np.linspace(y_min - 1, y_max + 1, 50)
            X, Y = np.meshgrid(xx, yy)
            Z = np.full_like(X, position)
            plane = pv.StructuredGrid(X, Y, Z)
        elif axis == 'xz':
            xx = np.linspace(x_min - 1, x_max + 1, 50)
            zz = np.linspace(z_min - 1, z_max + 1, 50)
            X, Z = np.meshgrid(xx, zz)
            Y = np.full_like(X, position)
            plane = pv.StructuredGrid(X, Y, Z)
        else:
            yy = np.linspace(y_min - 1, y_max + 1, 50)
            zz = np.linspace(z_min - 1, z_max + 1, 50)
            Y, Z = np.meshgrid(yy, zz)
            X = np.full_like(Y, position)
            plane = pv.StructuredGrid(X, Y, Z)

        pressure_data = np.random.random(plane.n_points)
        plane["pressure"] = pressure_data

        actor = self._plotter.add_mesh(
            plane,
            scalars="pressure",
            cmap=self.config.cmap_pressure,
            opacity=0.5,
            show_edges=False
        )
        self._slice_actors.append(actor)

    def _clear_slices(self):
        for actor in self._slice_actors:
            if actor in self._plotter.renderer.actors:
                self._plotter.remove_actor(actor)
        self._slice_actors.clear()

    def set_visualization_mode(self, mode: str):
        self._visualization_mode = mode

    def create_slider_widgets(self,
                              velocity_range: Tuple[float, float] = (10.0, 200.0),
                              aoa_range: Tuple[float, float] = (-20.0, 20.0),
                              sideslip_range: Tuple[float, float] = (-15.0, 15.0)):
        self._plotter.add_slider_widget(
            callback=self._on_velocity_change,
            rng=velocity_range,
            value=50.0,
            title="Velocity (m/s)"
        )
        self._plotter.add_slider_widget(
            callback=self._on_aoa_change,
            rng=aoa_range,
            value=0.0,
            title="Angle of Attack (deg)"
        )
        self._plotter.add_slider_widget(
            callback=self._on_sideslip_change,
            rng=sideslip_range,
            value=0.0,
            title="Sideslip Angle (deg)"
        )

    def _on_velocity_change(self, value: float):
        self._current_velocity = (value, 0.0, 0.0)
        if self._auto_update:
            self._trigger_update()

    def _on_aoa_change(self, value: float):
        self._current_aoa = np.radians(value)
        if self._auto_update:
            self._trigger_update()

    def _on_sideslip_change(self, value: float):
        self._current_sideslip = np.radians(value)
        if self._auto_update:
            self._trigger_update()

    def _trigger_update(self):
        if self._update_callback:
            self._update_callback(self._current_velocity,
                                 self._current_aoa,
                                 self._current_sideslip)

    def set_update_callback(self, callback):
        self._update_callback = callback

    def show(self):
        if self._plotter is None:
            self.setup_plotter()
        self._plotter.show()

    def render(self):
        if self._plotter is not None:
            self._plotter.render()

    @property
    def plotter(self) -> Optional[pv.Plotter]:
        return self._plotter