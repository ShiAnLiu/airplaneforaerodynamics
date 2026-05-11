import sys
import json
import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from aerodynamics.stl_reader import STLReader
from aerodynamics.panel_solver import PanelSolver

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

_current_mesh = None
_current_solver = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/load_mesh', methods=['POST'])
def load_mesh():
    global _current_mesh, _current_solver

    if 'file' not in request.files:
        if request.json and 'vertices' in request.json:
            data = request.json
            vertices = np.array(data['vertices'])
            faces = np.array(data['faces'])

            from aerodynamics.stl_reader import PanelMesh
            face_normals = np.zeros_like(faces, dtype=np.float64)
            face_centers = np.zeros((len(faces), 3), dtype=np.float64)
            face_areas = np.zeros(len(faces), dtype=np.float64)

            for i, face in enumerate(faces):
                v0, v1, v2 = vertices[face]
                edge1 = v1 - v0
                edge2 = v2 - v0
                cross = np.cross(edge1, edge2)
                face_normals[i] = cross / (np.linalg.norm(cross) + 1e-10)
                face_centers[i] = (v0 + v1 + v2) / 3.0
                face_areas[i] = np.linalg.norm(cross) / 2.0

            _current_mesh = PanelMesh(
                vertices=vertices,
                faces=faces,
                face_normals=face_normals,
                face_centers=face_centers,
                face_areas=face_areas,
                n_faces=len(faces)
            )
            _current_solver = PanelSolver(_current_mesh)

            return jsonify({
                'success': True,
                'n_faces': _current_mesh.n_faces,
                'vertices': vertices.tolist(),
                'faces': faces.tolist(),
                'face_normals': face_normals.tolist(),
                'face_centers': face_centers.tolist()
            })

        return jsonify({'success': False, 'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
    file.save(filepath)

    try:
        reader = STLReader(filepath)
        _current_mesh = reader.load()
        _current_solver = PanelSolver(_current_mesh)

        return jsonify({
            'success': True,
            'n_faces': _current_mesh.n_faces,
            'vertices': _current_mesh.vertices.tolist(),
            'faces': _current_mesh.faces.tolist(),
            'face_normals': _current_mesh.face_normals.tolist(),
            'face_centers': _current_mesh.face_centers.tolist()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/solve', methods=['POST'])
def solve():
    global _current_solver

    if _current_solver is None:
        return jsonify({'success': False, 'error': 'No mesh loaded'}), 400

    data = request.json or {}
    velocity = data.get('velocity', [1.0, 0.0, 0.0])
    density = data.get('density', 1.225)

    try:
        result = _current_solver.solve(velocity=velocity, density=density)

        return jsonify({
            'success': True,
            'pressure_coefficients': result.pressure_coefficients.tolist(),
            'lift_coefficient': float(result.lift_coefficient),
            'drag_coefficient': float(result.drag_coefficient),
            'normal_velocities': result.normal_velocities.tolist()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/create_sample_mesh', methods=['POST'])
def create_sample_mesh():
    global _current_mesh, _current_solver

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
        [0, 1, 4],
        [1, 5, 4],
        [1, 2, 5],
        [2, 6, 5],
        [2, 3, 6],
        [3, 7, 6],
        [3, 0, 7],
        [0, 4, 7],
        [4, 5, 6],
        [4, 6, 7],
    ]

    from aerodynamics.stl_reader import PanelMesh
    face_normals = np.zeros((len(faces), 3), dtype=np.float64)
    face_centers = np.zeros((len(faces), 3), dtype=np.float64)
    face_areas = np.zeros(len(faces), dtype=np.float64)

    for i, face in enumerate(faces):
        v0, v1, v2 = vertices[face]
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross = np.cross(edge1, edge2)
        face_normals[i] = cross / (np.linalg.norm(cross) + 1e-10)
        face_centers[i] = (v0 + v1 + v2) / 3.0
        face_areas[i] = np.linalg.norm(cross) / 2.0

    _current_mesh = PanelMesh(
        vertices=vertices,
        faces=np.array(faces),
        face_normals=face_normals,
        face_centers=face_centers,
        face_areas=face_areas,
        n_faces=len(faces)
    )
    _current_solver = PanelSolver(_current_mesh)

    return jsonify({
        'success': True,
        'n_faces': _current_mesh.n_faces,
        'vertices': vertices.tolist(),
        'faces': faces,
        'face_normals': face_normals.tolist(),
        'face_centers': face_centers.tolist()
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)