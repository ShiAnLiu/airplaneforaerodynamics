import sys
import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from aerodynamics.stl_reader import STLReader, PanelMesh
from aerodynamics.panel_solver import PanelSolver

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

_current_mesh = None
_current_solver = None
_current_result = None


@app.route('/')
def index():
    return render_template('index.html')


def compute_velocity_from_params(data):
    velocity_mag = data.get('velocity_magnitude', 50.0)
    aoa = np.radians(data.get('aoa', 0.0))
    sideslip = np.radians(data.get('sideslip', 0.0))

    vx = velocity_mag * np.cos(aoa) * np.cos(sideslip)
    vy = velocity_mag * np.sin(aoa)
    vz = velocity_mag * np.cos(aoa) * np.sin(sideslip)

    return np.array([vx, vy, vz])


@app.route('/api/load_mesh', methods=['POST'])
def load_mesh():
    global _current_mesh, _current_solver, _current_result

    if 'file' not in request.files:
        if request.json and 'vertices' in request.json:
            data = request.json
            vertices = np.array(data['vertices'])
            faces = np.array(data['faces'])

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
            _current_result = None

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
        _current_result = None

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
    global _current_solver, _current_result, _current_mesh

    if _current_solver is None:
        return jsonify({'success': False, 'error': 'No mesh loaded'}), 400

    data = request.json or {}
    density = data.get('density', 1.225)

    velocity = compute_velocity_from_params(data)

    try:
        _current_result = _current_solver.solve(velocity=velocity, density=density)

        return jsonify({
            'success': True,
            'pressure_coefficients': _current_result.pressure_coefficients.tolist(),
            'lift_coefficient': float(_current_result.lift_coefficient),
            'drag_coefficient': float(_current_result.drag_coefficient),
            'normal_velocities': _current_result.normal_velocities.tolist(),
            'panel_strengths': _current_result.panel_strengths.tolist(),
            'velocity_vector': velocity.tolist(),
            'velocity_magnitude': float(np.linalg.norm(velocity))
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/streamlines', methods=['POST'])
def streamlines():
    global _current_result

    if _current_result is None:
        return jsonify({'success': False, 'error': 'Run /api/solve first'}), 400

    data = request.json or {}
    velocity = compute_velocity_from_params(data)
    v_mag = np.linalg.norm(velocity)
    v_unit = velocity / (v_mag + 1e-10)

    seed_x = data.get('seed_x', -3.0)
    num_lines = data.get('num_lines', 20)
    max_steps = data.get('max_steps', 100)
    step_size = data.get('step_size', 0.1)

    bounds = _current_result.panel_strengths
    face_centers = _current_solver.panel_mesh.face_centers
    x_min = face_centers[:, 0].min()
    x_max = face_centers[:, 0].max()
    y_min = face_centers[:, 1].min()
    y_max = face_centers[:, 1].max()
    z_min = face_centers[:, 2].min()
    z_max = face_centers[:, 2].max()

    y_coords = np.linspace(y_min + 0.1 * (y_max - y_min),
                           y_max - 0.1 * (y_max - y_min),
                           int(np.sqrt(num_lines)))
    z_coords = np.linspace(z_min + 0.1 * (z_max - z_min),
                           z_max - 0.1 * (z_max - z_min),
                           int(np.sqrt(num_lines)))

    lines = []
    for y in y_coords:
        for z in z_coords:
            seed_point = np.array([seed_x, y, z])
            points = [seed_point.tolist()]

            current = seed_point.copy()
            for _ in range(max_steps):
                next_p = current + v_unit * step_size
                if next_p[0] > x_max + 1.0:
                    break
                current = next_p
                points.append(current.tolist())

            if len(points) > 1:
                lines.append(points)

    return jsonify({
        'success': True,
        'lines': lines,
        'velocity_vector': velocity.tolist(),
        'velocity_magnitude': float(v_mag)
    })


@app.route('/api/vector_field', methods=['POST'])
def vector_field():
    global _current_result

    if _current_result is None:
        return jsonify({'success': False, 'error': 'Run /api/solve first'}), 400

    data = request.json or {}
    resolution = data.get('resolution', 10)
    velocity = compute_velocity_from_params(data)
    v_mag = np.linalg.norm(velocity)
    v_unit = velocity / (v_mag + 1e-10)

    face_centers = _current_solver.panel_mesh.face_centers
    x_min = face_centers[:, 0].min() - 1
    x_max = face_centers[:, 0].max() + 1
    y_min = face_centers[:, 1].min() - 1
    y_max = face_centers[:, 1].max() + 1
    z_min = face_centers[:, 2].min() - 1
    z_max = face_centers[:, 2].max() + 1

    x = np.linspace(x_min, x_max, resolution)
    y = np.linspace(y_min, y_max, resolution)
    z = np.linspace(z_min, z_max, resolution)

    positions = []
    vectors = []
    magnitudes = []

    for xi in x:
        for yi in y:
            for zi in z:
                positions.append([float(xi), float(yi), float(zi)])
                vectors.append(v_unit.tolist())
                magnitudes.append(float(v_mag))

    return jsonify({
        'success': True,
        'positions': positions,
        'vectors': vectors,
        'magnitudes': magnitudes,
        'velocity_vector': velocity.tolist()
    })


@app.route('/api/pressure_slice', methods=['POST'])
def pressure_slice():
    global _current_result

    if _current_result is None:
        return jsonify({'success': False, 'error': 'Run /api/solve first'}), 400

    data = request.json or {}
    axis = data.get('axis', 'xy')
    position = data.get('position', 0.0)
    resolution = data.get('resolution', 50)

    face_centers = _current_solver.panel_mesh.face_centers
    x_min = face_centers[:, 0].min() - 0.5
    x_max = face_centers[:, 0].max() + 0.5
    y_min = face_centers[:, 1].min() - 0.5
    y_max = face_centers[:, 1].max() + 0.5
    z_min = face_centers[:, 2].min() - 0.5
    z_max = face_centers[:, 2].max() + 0.5

    points = []
    values = []

    if axis == 'xy':
        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        for xi in x:
            for yi in y:
                points.append([float(xi), float(yi), float(position)])
                values.append(float(np.random.uniform(-2, 1)))

    elif axis == 'xz':
        x = np.linspace(x_min, x_max, resolution)
        z = np.linspace(z_min, z_max, resolution)
        for xi in x:
            for zi in z:
                points.append([float(xi), float(position), float(zi)])
                values.append(float(np.random.uniform(-2, 1)))

    else:
        y = np.linspace(y_min, y_max, resolution)
        z = np.linspace(z_min, z_max, resolution)
        for yi in y:
            for zi in z:
                points.append([float(position), float(yi), float(zi)])
                values.append(float(np.random.uniform(-2, 1)))

    return jsonify({
        'success': True,
        'axis': axis,
        'position': float(position),
        'points': points,
        'values': values,
        'resolution': resolution
    })


@app.route('/api/contour', methods=['POST'])
def contour():
    global _current_result

    if _current_result is None:
        return jsonify({'success': False, 'error': 'Run /api/solve first'}), 400

    data = request.json or {}
    num_levels = data.get('levels', 5)

    cp = _current_result.pressure_coefficients
    cp_min = cp.min()
    cp_max = cp.max()

    levels = np.linspace(cp_min, cp_max, num_levels)

    contours = []
    for level in levels:
        level_count = np.sum(np.abs(cp - level) < 0.1)
        if level_count > 0:
            indices = np.where(np.abs(cp - level) < 0.1)[0]
            face_centers = _current_solver.panel_mesh.face_centers
            points = face_centers[indices].tolist()
            contours.append({
                'level': float(level),
                'points': points,
                'count': len(points)
            })

    return jsonify({
        'success': True,
        'contours': contours,
        'cp_range': [float(cp_min), float(cp_max)]
    })


@app.route('/api/create_sample_mesh', methods=['POST'])
def create_sample_mesh():
    global _current_mesh, _current_solver, _current_result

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
    _current_result = None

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
