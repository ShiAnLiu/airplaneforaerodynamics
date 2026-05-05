import pytest
import numpy as np
import sys
import trimesh

sys.path.insert(0, r"C:\Users\时灰\Desktop\登登编程\airplaneforaerodynamics\src")

from aerodynamics.stl_reader import STLReader
from aerodynamics.panel_solver import PanelSolver, SolverResult
from aerodynamics.flow_field import FlowField


def create_simple_mesh():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.1, 0.0],
        [1.0, 0.1, 0.0],
        [1.0, 0.1, 1.0],
        [0.0, 0.1, 1.0],
    ], dtype=np.float64)

    faces = [
        [0, 1, 4], [1, 5, 4],
        [1, 2, 5], [2, 6, 5],
        [2, 3, 6], [3, 7, 6],
        [3, 0, 7], [0, 4, 7],
        [4, 5, 6], [4, 6, 7],
    ]

    return trimesh.Trimesh(vertices=vertices, faces=faces)


class TestSTLReader:
    def test_load_mesh(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()
        expected_faces = 10

        assert panel_mesh.n_faces == expected_faces
        assert panel_mesh.vertices.shape[1] == 3
        assert panel_mesh.face_centers.shape[1] == 3
        assert panel_mesh.face_areas.shape[0] == len(faces)

    def test_get_bounds(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        reader.load()

        min_bound, max_bound = reader.get_bounds()
        assert min_bound.shape == (3,)
        assert max_bound.shape == (3,)


class TestPanelSolver:
    def test_solver_initialization(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()

        solver = PanelSolver(panel_mesh)
        assert solver.panel_mesh is not None
        assert solver.panel_mesh.n_faces == panel_mesh.n_faces

    def test_solve_returns_result(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()

        solver = PanelSolver(panel_mesh)
        result = solver.solve(velocity=(50.0, 0.0, 0.0))

        assert isinstance(result, SolverResult)
        assert result.panel_strengths.shape[0] == panel_mesh.n_faces
        assert result.normal_velocities.shape[0] == panel_mesh.n_faces
        assert result.pressure_coefficients.shape[0] == panel_mesh.n_faces

    def test_solve_with_different_velocities(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()

        solver = PanelSolver(panel_mesh)

        result1 = solver.solve(velocity=(50.0, 0.0, 0.0))
        result2 = solver.solve(velocity=(100.0, 0.0, 0.0))

        assert not np.allclose(result1.panel_strengths, result2.panel_strengths)

    def test_pressure_coefficient_range(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()

        solver = PanelSolver(panel_mesh)
        result = solver.solve(velocity=(50.0, 0.0, 0.0))

        cp_min = result.pressure_coefficients.min()
        cp_max = result.pressure_coefficients.max()
        assert cp_min <= cp_max


class TestFlowField:
    def test_flow_field_initialization(self, tmp_path):
        mesh = create_simple_mesh()
        stl_path = tmp_path / "test.stl"
        mesh.export(str(stl_path))

        reader = STLReader(str(stl_path))
        panel_mesh = reader.load()

        solver = PanelSolver(panel_mesh)
        solver_result = solver.solve(velocity=(50.0, 0.0, 0.0))

        flow_field = FlowField(panel_mesh, solver_result)
        assert flow_field.panel_mesh is not None
        assert flow_field.solver_result is not None

    def test_compute_cp_from_velocity(self):
        cp = FlowField.compute_cp_from_velocity(50.0, 50.0)
        assert abs(cp) < 1e-6

        cp_high = FlowField.compute_cp_from_velocity(100.0, 50.0)
        assert cp_high < 0

    def test_compute_pressure_from_cp(self):
        pressure = FlowField.compute_pressure_from_cp(0.0, 1.225, 50.0)
        assert pressure > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])