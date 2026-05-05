import argparse
import sys
import numpy as np

from .stl_reader import STLReader
from .panel_solver import PanelSolver
from .visualizer import AerodynamicsVisualizer, VisualizerConfig


def main(stl_path: str = None):
    if stl_path is None:
        import trimesh
        chord = 2.0
        span = 3.0
        thickness = 0.1

        vertices = np.array([
            [0.0, 0.0, -span/2],
            [chord, 0.0, -span/2],
            [chord, 0.0, span/2],
            [0.0, 0.0, span/2],
            [0.0, thickness, -span/2],
            [chord, thickness, -span/2],
            [chord, thickness, span/2],
            [0.0, thickness, span/2],
        ], dtype=np.float64)

        faces = [
            [0, 1, 4], [1, 5, 4],
            [1, 2, 5], [2, 6, 5],
            [2, 3, 6], [3, 7, 6],
            [3, 0, 7], [0, 4, 7],
            [4, 5, 6], [4, 6, 7],
        ]

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.fix_normals()
        mesh.merge_vertices()

        stl_path = "wing.stl"
        mesh.export(stl_path)
        print(f"Created sample wing STL: {stl_path}")

    reader = STLReader(stl_path)
    panel_mesh = reader.load()
    print(f"Loaded mesh with {panel_mesh.n_faces} panels")

    solver = PanelSolver(panel_mesh)

    config = VisualizerConfig(
        title="Airplane Aerodynamics CFD",
        window_size=(1280, 720)
    )

    visualizer = AerodynamicsVisualizer(panel_mesh, config)
    visualizer.setup_plotter()

    velocity = (50.0, 0.0, 0.0)
    result = solver.solve(velocity=velocity)

    print(f"Lift Coefficient (CL): {result.lift_coefficient:.4f}")
    print(f"Drag Coefficient (CD): {result.drag_coefficient:.4f}")

    visualizer.create_mesh_actor(cp=result.pressure_coefficients)

    def update_callback(velocity, aoa, sideslip):
        v_mag = np.linalg.norm(velocity)
        aoa_rad = aoa
        v_rotated = np.array([
            v_mag * np.cos(aoa) * np.cos(sideslip),
            v_mag * np.sin(aoa),
            v_mag * np.cos(aoa) * np.sin(sideslip)
        ])
        result = solver.solve(velocity=v_rotated)
        visualizer.update_pressure(result.pressure_coefficients)

        print(f"V: {v_mag:.0f} m/s | AoA: {np.degrees(aoa):.1f} deg | "
              f"CL: {result.lift_coefficient:.3f} | CD: {result.drag_coefficient:.3f}")

    visualizer.set_update_callback(update_callback)
    visualizer.create_slider_widgets()

    visualizer.add_streamlines(velocity, num_lines=15)
    visualizer.add_particles(velocity, num_particles=100)

    visualizer.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Airplane Aerodynamics CFD Visualization")
    parser.add_argument("stl_file", nargs="?", help="Path to STL file")
    args = parser.parse_args()

    main(stl_path=args.stl_file)